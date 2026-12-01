"""Étape `dense` (plan §4.2 n° 6) : reconstruction dense en pleine résolution, limitée à l'objet.

1. Images non distordues (pycolmap) à partir de `sparse/` : caméras sténopé, dans `dense/`.
2. Chaque vue est recadrée sur la boîte de son masque objet (+ marge), avec sa propre caméra : PatchMatch ne
   calcule que l'objet (synthétique : ≈ 5 % de l'image), ce qui garde la pleine résolution sous 6 Go.
   Les vues sans masque sont écartées. Vues sources : celles qui partagent le plus de points `sparse/`.
3. COLMAP PatchMatch, photométrique puis géométrique. Les wheels pycolmap n'ont pas CUDA : binaire COLMAP de
   même version (`<magasin>/colmap/bin/colmap`, ou `SNAP2CAD_COLMAP`), dans son propre processus (VRAM mesurée
   par nvidia-smi, aucun contexte CUDA ici).
4. Fusion limitée aux masques → `dense/fused.ply` : mm et repère monde si `scale.json` existe, sinon unités
   `sparse/`. Attributs (plan §5.2) : couleur, normale, `source` (0 = mesuré), `confidence`, `n_views`,
   `tri_angle_deg` (plus grand angle entre les rayons des vues qui voient le point).
"""

from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterable
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pycolmap
from PIL import Image

from snap2cad import device
from snap2cad.models import models_dir
from snap2cad.project import Project, source_hash
from snap2cad.project.ply import read_ply, write_ply

STEP = "dense"
PARAMS: dict[str, Any] = {
    "margin": 0.15,  # marge du recadrage, × plus grand côté de la boîte du masque (non distordu)
    "min_mask_px": 500,  # en dessous : vue écartée
    "patch_match": {"window_radius": 5, "num_iterations": 5, "filter_min_num_consistent": 2},
    "fusion": {
        "min_num_pixels": 3,
        "max_reproj_error": 2.0,
        "max_depth_error": 0.01,
        "max_normal_error": 10.0,
    },
}
# Réglages par profil mémoire (plan §3.3), mesurés dans docs/benchmarks/M5-dense.md.
PROFILES: dict[str, dict[str, Any]] = {
    "full": {"max_image_size": 3200, "num_src_images": 20, "num_samples": 15},
    "degraded": {"max_image_size": 2400, "num_src_images": 10, "num_samples": 15},
}


def colmap_bin() -> Path:
    if env := os.environ.get("SNAP2CAD_COLMAP"):
        return Path(env)
    p = models_dir() / "colmap" / "bin" / ("colmap.exe" if sys.platform == "win32" else "colmap")
    if not p.is_file():
        raise FileNotFoundError(f"COLMAP (CUDA) introuvable : {p} (ou variable SNAP2CAD_COLMAP)")
    return p


@functools.cache
def colmap_version(exe: Path) -> str:
    """« 3.11.1 » d'après la première ligne de `colmap help` (« COLMAP 3.11.1 -- … »)."""
    out = subprocess.run([str(exe), "help"], capture_output=True, text=True, timeout=60, check=True).stdout
    return out.split()[1]


def mask_crop(mask: np.ndarray, cam: pycolmap.Camera, und: pycolmap.Camera, margin: float):
    """Boîte (x0, y0, x1, y1) du masque `mask` (image distordue, caméra `cam`) dans l'image non distordue
    (caméra sténopé `und`), élargie de `margin` × son plus grand côté, et masque non distordu recadré."""
    Ku = und.calibration_matrix()
    px = np.argwhere(mask)[:, ::-1] + 0.5  # convention COLMAP : centre du pixel 0 en 0,5
    xy = np.asarray(cam.cam_from_img(px.astype(np.float64))) @ Ku[:2, :2].T + Ku[:2, 2]
    lo, hi = xy.min(0) - 0.5, xy.max(0) + 0.5  # bords des pixels, pas leurs centres
    m = margin * (hi - lo).max()
    x0, y0 = np.clip(np.floor(lo - m), 0, None).astype(int)
    x1, y1 = np.minimum(np.ceil(hi + m), [und.width, und.height]).astype(int)
    # Masque recadré : centre de chaque pixel non distordu → pixel de l'image d'origine, au plus proche.
    v, u = np.mgrid[y0:y1, x0:x1] + 0.5
    n = (np.c_[u.ravel(), v.ravel()] - Ku[:2, 2]) / np.diag(Ku)[:2]
    src = np.floor(np.asarray(cam.img_from_cam(n))).astype(int)
    h, w = mask.shape
    ok = (src[:, 0] >= 0) & (src[:, 0] < w) & (src[:, 1] >= 0) & (src[:, 1] < h)
    out = np.zeros(len(n), bool)
    out[ok] = mask[src[ok, 1], src[ok, 0]]
    return (int(x0), int(y0), int(x1), int(y1)), out.reshape(v.shape)


def sources(
    tracks: Iterable[set[int]], ids: list[int], n: int, axes: dict[int, np.ndarray]
) -> tuple[dict[int, list[int]], list[int]]:
    """Pour chaque vue, les `n` vues (parmi `ids`) qui partagent le plus de points 3D (`tracks` : vues de
    chaque point) avec elle. Une vue qui n'en partage aucun (objet sombre, peu de points `sparse`) prend les
    `n` vues d'axe optique (`axes`, monde) le plus proche : une liste vide fait planter COLMAP (#130).
    Retourne (sources, vues sources par la pose)."""
    keep, shared = set(ids), Counter()
    for t in tracks:
        seen = sorted(t & keep)
        for i, a in enumerate(seen):
            for b in seen[i + 1 :]:
                shared[a, b] += 1
    score = lambda a, b: shared[min(a, b), max(a, b)]
    src = {a: sorted((b for b in ids if b != a and score(a, b)), key=lambda b: -score(a, b))[:n] for a in ids}
    by_pose = [a for a in ids if not src[a]]
    for a in by_pose:
        src[a] = sorted((b for b in ids if b != a), key=lambda b: -axes[a] @ axes[b])[:n]
    return src, by_pose


def read_vis(path: Path) -> list[np.ndarray]:
    """`fused.ply.vis` de COLMAP : uint64 N, puis par point uint32 n et n indices d'image (ordre du modèle)."""
    a = np.fromfile(path, np.uint32, offset=8)
    vis, i = [], 0
    while i < len(a):
        n = int(a[i])
        vis.append(a[i + 1 : i + 1 + n])
        i += n + 1
    return vis


def tri_angle_deg(
    xyz: np.ndarray, vis: list[np.ndarray], centers: np.ndarray, chunk: int = 4096
) -> np.ndarray:
    """Plus grand angle (°) entre les rayons point → caméra des vues qui voient chaque point."""
    out = np.zeros(len(xyz), np.float32)
    for s in range(0, len(xyz), chunk):
        v = vis[s : s + chunk]
        idx = np.full((len(v), max(map(len, v))), -1)
        for k, row in enumerate(v):
            idx[k, : len(row)] = row
        r = centers[idx] - xyz[s : s + chunk, None]
        r /= np.linalg.norm(r, axis=2, keepdims=True)
        r[idx < 0] = np.nan
        cos = np.einsum("nid,njd->nij", r, r)
        out[s : s + chunk] = np.degrees(np.arccos(np.clip(np.nan_to_num(cos, nan=1.0).min((1, 2)), -1, 1)))
    return out


def in_view(rec: pycolmap.Reconstruction, image_id: int, X: np.ndarray) -> bool:
    im = rec.images[image_id]
    cam = rec.cameras[im.camera_id]
    Xc = im.cam_from_world * X
    if Xc[2] <= 0:
        return False
    u, v = np.asarray(cam.img_from_cam((Xc[:2] / Xc[2])[None]))[0]
    return bool(0 <= u < cam.width and 0 <= v < cam.height)


def confidence(n_views: np.ndarray, tri: np.ndarray) -> np.ndarray:
    # shortcut: critère de couverture du plan §4.4 (≥ 3 vues, ≥ 15°) en [0, 1], à remplacer par le σ_mvs
    # étalonné de l'étape `uncertainty` (plan §4.5), qui part de `n_views` et `tri_angle_deg`.
    return (np.minimum(n_views / 3, 1) * np.minimum(tri / 15, 1)).astype(np.float32)


def run_colmap(exe: Path, args: list[str], log: Path) -> tuple[float, float | None]:
    """Lance `colmap <args>` ; retourne (durée en s, pic de VRAM ajoutée en Mo selon nvidia-smi)."""
    base = device.nvidia_memory_mb()
    peak = base[1] if base else None
    t0 = time.perf_counter()
    with open(log, "a", encoding="utf-8") as f:
        proc = subprocess.Popen([str(exe), *args], stdout=f, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            if peak is not None and (m := device.nvidia_memory_mb()):
                peak = max(peak, m[1])
            time.sleep(0.2)
    if proc.returncode:
        tail = "\n".join(log.read_text("utf-8", errors="replace").splitlines()[-15:])
        raise RuntimeError(f"COLMAP {args[0]} a échoué (code {proc.returncode}) :\n{tail}")
    return time.perf_counter() - t0, (peak - base[1]) if base and peak is not None else None


def finalize(d: Path, rec: pycolmap.Reconstruction, scale_json: Path) -> tuple[np.ndarray, np.ndarray, str]:
    """`fused_colmap.ply` (+ `.vis`) → `fused.ply` aux attributs du plan §5.2, en mm et repère monde si
    `scale_json` existe. Retourne (vues par point, angle de triangulation, unités)."""
    raw = d / "fused_colmap.ply"
    pts = read_ply(raw)
    vis = read_vis(Path(f"{raw}.vis"))
    if len(vis) != len(pts):
        raise RuntimeError(f"fused.ply.vis : {len(vis)} points pour {len(pts)} dans fused.ply")
    xyz = np.c_[pts["x"], pts["y"], pts["z"]].astype(np.float64)
    nrm = np.c_[pts["nx"], pts["ny"], pts["nz"]].astype(np.float64)
    # Indices de .vis : ordre des vues du modèle COLMAP (identifiants croissants), toutes vues confondues.
    order = sorted(rec.reg_image_ids())
    centers = np.array([rec.images[i].projection_center() for i in order])
    # Contrôle de cet ordre : un tirage de points doit se projeter dans le recadrage des vues qui les voient.
    sample = np.random.default_rng(0).choice(len(xyz), min(200, len(xyz)), replace=False)
    seen = [in_view(rec, order[j], xyz[i]) for i in sample for j in vis[i]]
    if seen and np.mean(seen) < 0.95:
        raise RuntimeError(
            f"fused.ply.vis : ordre des vues inattendu ({np.mean(seen):.0%} des points dans leurs vues)"
        )
    n_views = np.array([len(v) for v in vis])
    tri = tri_angle_deg(xyz, vis, centers) if len(xyz) else np.zeros(0, np.float32)
    units = "sparse"
    if scale_json.is_file():
        W = np.asarray(json.loads(scale_json.read_text("utf-8"))["world_from_sparse"])
        xyz = xyz @ W[:3, :3].T + W[:3, 3]
        nrm = nrm @ (W[:3, :3] / np.cbrt(np.linalg.det(W[:3, :3]))).T
        units = "mm"
    write_ply(
        d / "fused.ply",
        xyz,
        red=pts["red"],
        green=pts["green"],
        blue=pts["blue"],
        nx=nrm[:, 0].astype(np.float32),
        ny=nrm[:, 1].astype(np.float32),
        nz=nrm[:, 2].astype(np.float32),
        source=np.zeros(len(xyz), np.uint8),
        confidence=confidence(n_views, tri),
        n_views=np.minimum(n_views, 255).astype(np.uint8),
        tri_angle_deg=tri,
    )
    raw.unlink()
    Path(f"{raw}.vis").unlink()

    return n_views, tri, units


def run(project: Project, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """`params` : surcharge de PARAMS, `profile` ("full" | "degraded", par défaut selon la carte) et
    `settings` (surcharge partielle des réglages du profil)."""
    root = project.root
    mem = device.nvidia_memory_mb()
    if mem is None:
        # shortcut: pas de GPU NVIDIA → pas de dense ; OpenMVS (Mac, plan §4.2) à brancher avec le portage Mac.
        raise RuntimeError("Reconstruction dense : GPU NVIDIA requis (nvidia-smi introuvable)")
    p = {**PARAMS, "profile": device.profile_for(mem[0] / 1024, "cuda"), **(params or {})}
    if p["profile"] not in PROFILES:
        raise RuntimeError(f"GPU non pris en charge pour la reconstruction dense ({mem[0]:.0f} Mo)")
    p["settings"] = {**PROFILES[p["profile"]], **p.get("settings", {})}  # surcharge partielle (mesures)
    exe = colmap_bin()
    versions = {
        "snap2cad": version("snap2cad"),
        "code": source_hash(__name__),
        "pycolmap": pycolmap.__version__,
        "colmap": colmap_version(exe),
    }
    has_scale = (root / "scale.json").is_file()
    inputs = ["images", "sparse", "masks/object", *(["scale.json"] if has_scale else [])]
    key = project.inputs_hash(inputs, p, versions)
    if not project.needs_run(STEP, key):
        return project.data["steps"][STEP]

    t0 = time.perf_counter()
    d = root / "dense"
    shutil.rmtree(d, ignore_errors=True)
    s = p["settings"]
    pycolmap.undistort_images(str(d), str(root / "sparse"), str(root / "images"))
    t_undistort = time.perf_counter() - t0

    # Recadrage sur l'objet : une caméra par vue, points 2D décalés d'autant.
    orig = pycolmap.Reconstruction(root / "sparse")
    rec = pycolmap.Reconstruction(d / "sparse")
    (d / "masks").mkdir()
    ids, skipped, px_full, px_crop = [], [], 0, 0
    cid = max(rec.cameras) + 1
    for iid in sorted(rec.reg_image_ids()):
        im = rec.images[iid]
        f = root / "masks/object" / f"{Path(im.name).stem}.png"
        mask = np.asarray(Image.open(f)) > 0 if f.is_file() else None
        if mask is None or mask.sum() < p["min_mask_px"]:
            skipped.append(im.name)
            continue
        und = rec.cameras[im.camera_id]
        (x0, y0, x1, y1), m = mask_crop(mask, orig.cameras[orig.images[iid].camera_id], und, p["margin"])
        img = Image.open(d / "images" / im.name)
        px_full += img.width * img.height
        img.crop((x0, y0, x1, y1)).save(d / "images" / im.name, quality=100, subsampling=0)
        Image.fromarray(m.astype(np.uint8) * 255).save(d / "masks" / f"{im.name}.png")
        px_crop += (x1 - x0) * (y1 - y0)
        fx, fy, cx, cy = und.params
        rec.add_camera(
            pycolmap.Camera(
                model="PINHOLE",
                width=x1 - x0,
                height=y1 - y0,
                params=[fx, fy, cx - x0, cy - y0],
                camera_id=cid,
            )
        )
        im.reset_camera_ptr()
        im.camera_id = cid
        for pt in im.points2D:
            pt.xy = pt.xy - [x0, y0]
        ids.append(iid)
        cid += 1
    if len(ids) < 2:
        raise RuntimeError(f"Reconstruction dense : moins de 2 vues avec un masque objet ({len(ids)})")
    rec.write(d / "sparse")
    tracks = ({e.image_id for e in pt.track.elements} for pt in rec.points3D.values())
    axes = {i: rec.images[i].cam_from_world.rotation.matrix()[2] for i in ids}  # axe optique, monde
    src, by_pose = sources(tracks, ids, s["num_src_images"], axes)
    name = lambda i: rec.images[i].name
    cfg = "".join(f"{name(i)}\n{', '.join(map(name, src[i]))}\n" for i in ids)
    (d / "stereo/patch-match.cfg").write_text(cfg, "utf-8")
    (d / "stereo/fusion.cfg").write_text("".join(f"{name(i)}\n" for i in ids), "utf-8")

    pm = {
        **p["patch_match"],
        "max_image_size": s["max_image_size"],
        "num_samples": s["num_samples"],
        "geom_consistency": 1,
        "gpu_index": 0,
    }
    log = d / "colmap.log"
    t_pm, vram = run_colmap(
        exe,
        [
            "patch_match_stereo",
            "--workspace_path",
            str(d),
            "--workspace_format",
            "COLMAP",
            *(a for k, v in pm.items() for a in (f"--PatchMatchStereo.{k}", str(v))),
        ],
        log,
    )
    raw = d / "fused_colmap.ply"
    t_fu, _ = run_colmap(
        exe,
        [
            "stereo_fusion",
            "--workspace_path",
            str(d),
            "--input_type",
            "geometric",
            "--output_path",
            str(raw),
            "--StereoFusion.mask_path",
            str(d / "masks"),
            *(a for k, v in p["fusion"].items() for a in (f"--StereoFusion.{k}", str(v))),
        ],
        log,
    )

    n_views, tri, units = finalize(d, rec, root / "scale.json")

    checks = []
    if skipped:
        checks.append(
            {
                "level": "warning",
                "code": "views_without_object",
                "images": skipped,
                "message": "Objet absent du masque sur certaines photos : vues écartées du dense.",
            }
        )
    if by_pose:
        checks.append(
            {
                "level": "warning",
                "code": "views_without_shared_points",
                "images": [name(i) for i in by_pose],
                "message": "Aucun point commun avec les autres photos : vues voisines choisies par la pose.",
            }
        )
    project.record(
        STEP,
        key,
        p,
        ["dense/fused.ply"],
        code_version=f"snap2cad {versions['snap2cad']} + COLMAP {versions['colmap']}",
        device=f"GPU NVIDIA {mem[0]:.0f} Mo",
        duration_s=round(time.perf_counter() - t0, 2),
        peak_vram_mb=round(vram) if vram is not None else None,
        result={
            "units": units,
            "n_points": len(n_views),
            "n_views": len(ids),
            "crop_fraction": round(px_crop / px_full, 4),
            "n_views_median": float(np.median(n_views)) if len(n_views) else 0.0,
            "tri_angle_median_deg": round(float(np.median(tri)), 2) if len(n_views) else 0.0,
            "time_s": {
                "undistort": round(t_undistort, 1),
                "patch_match": round(t_pm, 1),
                "fusion": round(t_fu, 1),
            },
            "checks": checks,
        },
    )
    return project.data["steps"][STEP]
