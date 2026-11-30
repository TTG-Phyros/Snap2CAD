"""Étape `ba` (plan §4.2 n° 4) : suivis de points en haute résolution, puis ajustement de faisceaux pycolmap.

Points ALIKED + SuperPoint suivis par le tracker VGGSfM dans des images T×T cadrées comme celles de VGGT
(`poses_init`), ramenés en pixels pleine résolution. Départ : poses et profondeurs VGGT, focale EXIF (sinon
VGGT). Une caméra par objectif. Filtrage des observations par erreur de reprojection entre deux ajustements.
Si les poses dérivent loin de VGGT (vues peu reliées), nouvel ajustement avec les centres VGGT en a priori.
Sorties : `sparse/` (COLMAP binaire, pixels pleine résolution, unités VGGT), `ba_report.json`, `ba_tracks.npz`
(cache des suivis).
"""

from __future__ import annotations

import json
import shutil
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pycolmap
import torch
from PIL import Image
from vggt.dependency.track_predict import predict_tracks
from vggt.utils.geometry import unproject_depth_map_to_point_map

from snap2cad import device
from snap2cad.models import manifest, tracks
from snap2cad.project import Project, source_hash
from snap2cad.steps.poses_init import SIZE

STEP = "ba"
PARAMS: dict[str, Any] = {
    "track_resolution": 1024,  # côté des images du tracker (VGGT : 1024)
    "max_query_pts": 4096,
    "query_frame_num": 8,
    "max_points_num": 4096,  # points suivis par lot (VGGT : 163840, déborde de 6 Go)
    "fine_tracking": True,
    "track_seed": 0,  # graine du tirage des points de requête du tracker (`torch.randperm`) : suivis reproductibles
    "vis_thresh": 0.2,
    "camera_model": "SIMPLE_RADIAL",  # ou RADIAL
    # Smartphone : point principal à quelques px du centre ; libre, il dérive (MobileBrick : 0,37° → 0,52°).
    # À libérer pour des images recadrées ou rectifiées (DTU : décalé de 23 px, 0,66° → 0,17°).
    "refine_principal_point": False,
    # Rejet avant ajustement, en pixels de l'image du tracker (VGGT : 8). 1° d'erreur de pose VGGT ≈ 13 px ici :
    # à 8, le synthétique (VGGT ≈ 1,2°) perdait 80 % des observations et `ba` divergeait (#97).
    "init_error_px": 64.0,
    "filter_px": [4.0, 2.0, 1.0],  # seuils successifs entre ajustements, en pixels de l'image du tracker
    "min_observations": 50,  # en dessous : vue mal contrainte (avertissement)
    # Contrôles de cohérence (synthétique, #97) : écart de rotation à VGGT, P90 sur les vues ≤ 2,7° sur les séries
    # justes, ≥ 3,6° sur les séries fausses ; focale libre vs EXIF ≤ 4,7 % sur les séries justes.
    "max_vggt_gap_deg": 3.0,
    "max_focal_gap": 0.05,
    # Repli si l'ajustement dérive (P90 des écarts à VGGT au-delà de `max_vggt_gap_deg` ou `max_center_gap`) :
    # a priori de position sur les centres VGGT, écart type en fraction de la distance caméra-scène (0 : sans repli).
    # Synthétique (#100) : 0,5 % ramène les séries qui dérivent de 12–30 mm à 3–5 mm ; appliqué partout, il tire
    # aussi les séries justes vers les centres VGGT (faux de 5 à 16 mm) : Logitech__noref 3,7 → 8,4 mm.
    "prior_sigma": 0.005,
    # Écart des centres à VGGT (P90, fraction de la distance caméra-scène) : ≤ 8,3 % sur les séries justes, 12,7 %
    # pour `Caddy__incomplete` (groupes de vues mal raccordés, rotations justes).
    "max_center_gap": 0.10,
}
TRACK_PARAMS = (
    "track_resolution",
    "max_query_pts",
    "query_frame_num",
    "max_points_num",
    "fine_tracking",
    "track_seed",
)
TRACKS = "ba_tracks.npz"  # cache des suivis, à la racine du projet


def tracker_frames(paths: list[Path], affine: np.ndarray, hv: int, t: int) -> tuple[np.ndarray, np.ndarray]:
    """Images T×T cadrées comme VGGT (518 de large, complément centré jusqu'au carré), et leur
    transformation (S, 4) = (sx, sy, tx, ty) : u_T = sx·u + tx, v_T = sy·v + ty (coordonnées continues)."""
    k, pad = t / SIZE, (SIZE - hv) // 2
    out, aff = [], []
    for p, (sx, sy, tx, ty) in zip(paths, affine, strict=True):
        a = (k * sx, k * sy, k * tx, k * (ty + pad))
        with Image.open(p) as im:
            im = im.convert("RGB").transform(
                (t, t),
                Image.Transform.AFFINE,
                (1 / a[0], 0, -a[2] / a[0], 0, 1 / a[1], -a[3] / a[1]),
                Image.Resampling.BICUBIC,
                fillcolor=(255, 255, 255),
            )
        out.append(np.asarray(im))
        aff.append(a)
    return np.stack(out), np.asarray(aff)


def predict(
    root: Path,
    names: list[str],
    pred: dict[str, np.ndarray],
    hv: int,
    tp: dict[str, Any],
    info: device.DeviceInfo,
) -> tuple[np.ndarray, ...]:
    """Suivis VGGSfM dans les images du tracker : (xy (S, P, 2), vis (S, P), xyz, rgb, aff, pic VRAM en Mo)."""
    # Profondeur et confiance VGGT complétées jusqu'au carré, comme les images du tracker.
    pad = ((0, 0), ((SIZE - hv) // 2, SIZE - hv - (SIZE - hv) // 2), (0, 0))
    points = unproject_depth_map_to_point_map(pred["depth"][..., None], pred["extrinsic"], pred["intrinsic"])
    points = np.pad(points, (*pad, (0, 0)))
    conf = np.pad(pred["depth_conf"], pad)
    frames, aff = tracker_frames(
        [root / "images" / n for n in names], pred["affine"], hv, tp["track_resolution"]
    )
    images = torch.from_numpy(frames).to(info.device).permute(0, 3, 1, 2).float().div(255)
    device.reset_peak_memory(info)
    torch.manual_seed(tp["track_seed"])  # tous les périphériques (CPU, CUDA, MPS)
    with tracks.offline(), torch.no_grad(), device.autocast(info):
        xy, vis, _, xyz, rgb = predict_tracks(
            images,
            conf=conf,
            points_3d=points,
            max_query_pts=tp["max_query_pts"],
            query_frame_num=tp["query_frame_num"],
            max_points_num=tp["max_points_num"],
            keypoint_extractor="aliked+sp",
            fine_tracking=tp["fine_tracking"],
        )
    peak = device.peak_memory_mb(info)
    del images
    torch.cuda.empty_cache()
    return xy, vis, xyz, rgb, aff, peak


def to_full_res(xy: np.ndarray, aff: np.ndarray) -> np.ndarray:
    """Suivis (S, P, 2) du tracker (centre du pixel 0 en 0) → pixels pleine résolution, convention COLMAP
    (centre du pixel 0 en 0,5)."""
    s, t = aff[:, None, :2], aff[:, None, 2:]
    return (xy + 0.5 - t) / s


def build(
    names: list[str],
    cams: list[pycolmap.Camera],
    cam_of: list[int],
    extr: np.ndarray,
    xy: np.ndarray,
    mask: np.ndarray,
    xyz: np.ndarray,
    rgb: np.ndarray,
) -> tuple[pycolmap.Reconstruction, dict[int, int]]:
    """Reconstruction COLMAP : image i = id i+1, point 2D j de chaque image = suivi j. Retourne aussi
    {suivi j : id du point 3D} pour les suivis vus au moins deux fois."""
    rec = pycolmap.Reconstruction()
    for c in cams:
        rec.add_camera(c)
    for i, name in enumerate(names):
        pose = pycolmap.Rigid3d(pycolmap.Rotation3d(extr[i, :, :3]), extr[i, :, 3])
        rec.add_image(
            pycolmap.Image(
                name=name,
                keypoints=xy[i].astype(np.float64),
                cam_from_world=pose,
                camera_id=cam_of[i],
                id=i + 1,
            )
        )
        rec.register_image(i + 1)
    ids = {}
    for j in np.flatnonzero(mask.sum(0) >= 2):
        track = pycolmap.Track([pycolmap.TrackElement(i + 1, j) for i in np.flatnonzero(mask[:, j])])
        ids[int(j)] = rec.add_point3D(xyz[j].astype(np.float64), track, rgb[j])
    return rec, ids


def errors(rec: pycolmap.Reconstruction, ids: dict[int, int], xy: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Erreur de reprojection (S, P) en pixels pleine résolution ; NaN hors observations."""
    err = np.full(mask.shape, np.nan)
    js = np.fromiter(ids, int)
    pts = np.array([rec.points3D[ids[j]].xyz for j in js]).reshape(-1, 3)
    for i in range(len(mask)):
        img = rec.images[i + 1]
        obs = mask[i, js]
        pc = pts[obs] @ img.cam_from_world.matrix()[:, :3].T + img.cam_from_world.matrix()[:, 3]
        uv = np.asarray(rec.cameras[img.camera_id].img_from_cam(pc), np.float64).reshape(-1, 2)
        e = np.linalg.norm(uv - xy[i, js[obs]], axis=1)
        err[i, js[obs]] = np.where(pc[:, 2] > 0, e, np.inf)
    return err


def adjust(
    rec: pycolmap.Reconstruction,
    refine_principal_point: bool = False,
    refine_focal_length: bool = True,
    priors: dict[int, np.ndarray] | None = None,
    sigma: float = 0.0,
    constant: list[int] | tuple[int, ...] = (),
) -> None:
    """Ajustement robuste (Cauchy). Avec `priors` {id d'image : centre} : a priori de position isotrope d'écart
    type `sigma` (pycolmap recale d'abord la reconstruction sur ces centres par similitude), poses des images
    `constant` figées."""
    opts = pycolmap.BundleAdjustmentOptions()
    opts.refine_principal_point = refine_principal_point
    opts.refine_focal_length = refine_focal_length
    opts.loss_function_type = pycolmap.LossFunctionType.CAUCHY
    if not priors:
        pycolmap.bundle_adjustment(rec, opts)
        return
    config = pycolmap.BundleAdjustmentConfig()
    for i in rec.reg_image_ids():
        config.add_image(i)
    for i in constant:
        config.set_constant_cam_pose(i)
    cov = np.eye(3) * sigma**2
    pp = {
        i: pycolmap.PosePrior(c, cov, pycolmap.PosePriorCoordinateSystem.CARTESIAN) for i, c in priors.items()
    }
    pycolmap.create_pose_prior_bundle_adjuster(
        opts, pycolmap.PosePriorBundleAdjustmentOptions(), config, pp, rec
    ).solve()


def centers(extr: np.ndarray) -> np.ndarray:
    """Centres de caméra (S, 3) de poses monde → caméra (S, 3|4, 4)."""
    return -np.einsum("sji,sj->si", extr[:, :3, :3], extr[:, :3, 3])


def center_gap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Écart (S,) entre deux jeux de centres (S, 3), au changement de repère près : similitude a → b
    (Umeyama), puis |s·R·aᵢ + t − bᵢ| dans les unités de b."""
    da, db = a - a.mean(0), b - b.mean(0)
    u, d, vt = np.linalg.svd(db.T @ da)
    e = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    s = np.trace(np.diag(d) @ e) / (da**2).sum()
    return np.linalg.norm(s * da @ (u @ e @ vt).T - db, axis=1)


def rotation_gap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Écart de rotation (degrés) par vue entre deux jeux de poses (S, 3|4, 4) monde → caméra, au changement de
    repère près : Q = argmax Σ tr(Qᵀ·Raᵢᵀ·Rbᵢ), puis angle de (Raᵢ·Q)·Rbᵢᵀ."""
    ra, rb = a[:, :3, :3], b[:, :3, :3]
    u, _, vt = np.linalg.svd(np.einsum("nji,njk->ik", ra, rb))
    q = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    cos = (np.einsum("nij,nij->n", ra @ q, rb) - 1) / 2
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def stats(e: np.ndarray) -> dict[str, float]:
    e = e[np.isfinite(e)]
    return {k: round(float(f(e)), 3) for k, f in (("median", np.median), ("mean", np.mean))} | {
        "p90": round(float(np.percentile(e, 90)), 3)
    }


def run(
    project: Project, info: device.DeviceInfo | None = None, params: dict[str, Any] | None = None
) -> dict[str, Any]:
    p = {**PARAMS, **(params or {})}
    root = project.root
    if p["camera_model"] not in ("SIMPLE_RADIAL", "RADIAL"):
        raise ValueError(f"Modèle de caméra non prévu : {p['camera_model']} (SIMPLE_RADIAL ou RADIAL)")
    shas = [manifest()[m]["files"][0]["sha256"] for m in tracks.MODELS]
    versions = {
        "snap2cad": version("snap2cad"),
        "code": source_hash(__name__),
        "vggt": version("vggt"),
        "pycolmap": pycolmap.__version__,
    }
    key = project.inputs_hash(
        ["images", "exif.json", "vggt/predictions.npz"], p, {**versions, "models": shas}
    )
    if not project.needs_run(STEP, key):
        return project.data["steps"][STEP]

    info = info or device.detect()
    if info.profile == "unsupported":
        raise RuntimeError(f"GPU non pris en charge pour le suivi de points : {info.name}")
    t0 = time.perf_counter()
    with np.load(root / "vggt/predictions.npz") as d:
        pred = {
            k: d[k] for k in ("names", "extrinsic", "intrinsic", "K_full", "affine", "depth", "depth_conf")
        }
    names = [str(n) for n in pred["names"]]
    exif = {Path(e["file"]).name: e for e in json.loads((root / "exif.json").read_text("utf-8"))["images"]}
    s, hv = pred["depth"].shape[:2]

    # Suivis en cache (≈ 4 min par série) : l'ajustement seul se relance quand ses paramètres changent.
    tp = {k: p[k] for k in TRACK_PARAMS}
    tkey = project.inputs_hash(
        ["images", "vggt/predictions.npz"],
        tp,
        {"vggt": versions["vggt"], "models": shas, "code": source_hash(tracks.__name__)},
    )
    cache, peak, cached = root / TRACKS, None, None
    if cache.is_file():
        with np.load(cache) as d:
            if str(d["key"]) == tkey:
                cached = [d[k] for k in ("xy", "vis", "xyz", "rgb", "aff")]
    if cached:
        xy_t, vis, xyz, rgb, aff = cached
    else:
        xy_t, vis, xyz, rgb, aff, peak = predict(root, names, pred, hv, tp, info)
        np.savez_compressed(cache, key=tkey, xy=xy_t, vis=vis, xyz=xyz, rgb=rgb, aff=aff)
    t_tracks = time.perf_counter() - t0
    t = p["track_resolution"]
    xy = to_full_res(xy_t.astype(np.float64), aff)

    # Une caméra par objectif et taille d'image ; focale EXIF, sinon médiane VGGT du groupe.
    groups: dict[tuple[Any, ...], list[int]] = {}
    for i, n in enumerate(names):
        e = exif[n]
        groups.setdefault((e["lens_model"], e["focal_35mm"], e["width"], e["height"]), []).append(i)
    # Départ avec la focale VGGT : la seule cohérente avec ses poses et ses points (la focale EXIF, juste mais
    # jusqu'à 15 % plus courte sur le synthétique, donnait 30 à 200 px d'erreur initiale et vidait le rejet).
    cams, cam_of, cam_info, f_exif = [], [0] * s, [], {}
    for cid, idx in enumerate(groups.values(), 1):
        e = exif[names[idx[0]]]
        f = float(np.median(pred["K_full"][idx][:, [0, 1], [0, 1]]))
        if e["K"]["source"] == "exif_35mm":
            f_exif[cid] = e["K"]["fx"]
        extra = [0.0] * (1 if p["camera_model"] == "SIMPLE_RADIAL" else 2)
        cx, cy = e["width"] / 2, e["height"] / 2
        cams.append(pycolmap.Camera(model=p["camera_model"], width=e["width"], height=e["height"],
                                    params=[f, cx, cy, *extra], camera_id=cid))  # fmt: skip
        for i in idx:
            cam_of[i] = cid
        cam_info.append({"id": cid, "images": [names[i] for i in idx], "focal_vggt": round(f, 2),
                         "focal_exif": round(f_exif[cid], 2) if cid in f_exif else None})  # fmt: skip
    # Focale EXIF (juste sur le synthétique) figée après le 1er ajustement ; libre, elle restait 1 à 2,4 % trop longue.
    use_exif = len(f_exif) == len(cams)

    # Rejet initial avec les poses VGGT, puis ajustements successifs avec filtrage.
    scale = np.array([max(exif[n]["width"], exif[n]["height"]) / t for n in names])[:, None]
    extr0 = pred["extrinsic"].astype(np.float64)
    mask0 = vis > p["vis_thresh"]
    rec, ids = build(names, cams, cam_of, extr0, xy, mask0, xyz, rgb)
    err0 = errors(rec, ids, xy, mask0)
    mask0 &= np.nan_to_num(err0, nan=np.inf) < p["init_error_px"] * scale
    c_vggt = centers(extr0)
    dist = float(np.median(np.linalg.norm(c_vggt - np.median(xyz, 0), axis=1)))

    def solve(
        sigma: float,
    ) -> tuple[pycolmap.Reconstruction, dict[int, int], np.ndarray, list[dict[str, Any]]]:
        """Ajustements successifs avec filtrage depuis les poses VGGT ; `sigma` > 0 : a priori de position sur les
        centres VGGT et poses VGGT figées pour les vues sous `min_observations`."""
        rec, ids = build(names, cams, cam_of, extr0, xy, mask0, xyz, rgb)
        err, mask = err0, mask0.copy()
        priors = {i + 1: c for i, c in enumerate(c_vggt)} if sigma else None
        rounds = [{"threshold_px": None, "observations": int(mask.sum()), "before": stats(err)}]
        for r, thr in enumerate([None, *p["filter_px"]]):
            if thr is not None:
                mask &= np.nan_to_num(err, nan=np.inf) < thr * scale
            extr = np.stack([rec.images[i + 1].cam_from_world.matrix() for i in range(s)])
            xyz_now = xyz.astype(np.float64).copy()
            for j, pid in ids.items():
                xyz_now[j] = rec.points3D[pid].xyz
            cams_now = [rec.cameras[c] for c in sorted(rec.cameras)]
            if r == 1 and use_exif:
                for c in cams_now:
                    c.focal_length = f_exif[c.camera_id]
            hold = []
            if priors and r:  # repère des a priori = repère VGGT
                hold = np.flatnonzero(mask[:, mask.sum(0) >= 2].sum(1) < p["min_observations"])
                extr[hold] = extr0[hold]
            rec, ids = build(names, cams_now, cam_of, extr, xy, mask, xyz_now, rgb)
            adjust(
                rec, p["refine_principal_point"], r == 0 or not use_exif, priors, sigma, [i + 1 for i in hold]
            )
            err = errors(rec, ids, xy, mask)
            rounds.append(
                {"threshold_px": thr, "observations": int(np.isfinite(err).sum()), "after": stats(err)}
            )
            if r == 0 and not sigma:  # focale estimée sans l'EXIF : contrôle de cohérence
                for c in cam_info:
                    c["focal_free"] = round(float(rec.cameras[c["id"]].focal_length), 2)
        return rec, ids, err, rounds

    def gaps(rec: pycolmap.Reconstruction) -> tuple[np.ndarray, np.ndarray]:
        """Écarts à VGGT par vue : rotation (degrés), centre (fraction de la distance caméra-scène)."""
        extr = np.stack([rec.images[i + 1].cam_from_world.matrix() for i in range(s)])
        return rotation_gap(extr, extr0), center_gap(centers(extr), c_vggt) / dist

    rec, ids, err, rounds = solve(0.0)
    gap, cgap = gaps(rec)
    # Vues ou groupes de vues peu reliés (#100) : l'ajustement dérive loin de VGGT (≈ 1°, ≈ 2 % près). Repli :
    # centres VGGT en a priori, qui retiennent ces vues sans tirer les séries bien reliées.
    drift = {"rotation_p90_deg": round(float(np.percentile(gap, 90)), 2),
             "center_p90": round(float(np.percentile(cgap, 90)), 4)}  # fmt: skip
    fallback = bool(p["prior_sigma"]) and (
        drift["rotation_p90_deg"] > p["max_vggt_gap_deg"] or drift["center_p90"] > p["max_center_gap"]
    )
    if fallback:
        rec, ids, err, rounds = solve(p["prior_sigma"] * dist)
        gap, cgap = gaps(rec)

    shutil.rmtree(root / "sparse", ignore_errors=True)
    (root / "sparse").mkdir()
    rec.write(root / "sparse")
    obs = np.isfinite(err).sum(1)
    per_image = [
        {
            "name": n,
            "observations": int(o),
            "reproj_median_px": round(float(np.nanmedian(e)), 3) if o else None,
            "vggt_gap_deg": round(float(g), 2),
            "vggt_center_gap": round(float(cg), 4),
        }
        for n, o, e, g, cg in zip(names, obs, err, gap, cgap, strict=True)
    ]
    for c in cam_info:
        c["params"] = [round(float(v), 6) for v in rec.cameras[c["id"]].params]
    checks = []
    if weak := [r["name"] for r in per_image if r["observations"] < p["min_observations"]]:
        checks.append({"level": "warning", "code": "weak_views", "images": weak,
                       "message": "Peu de points suivis sur certaines photos : poses peu fiables."})  # fmt: skip
    if np.percentile(gap, 90) > p["max_vggt_gap_deg"]:
        checks.append({"level": "warning", "code": "pose_drift",
                       "images": [r["name"] for r in per_image if r["vggt_gap_deg"] > p["max_vggt_gap_deg"]],
                       "message": "Poses ajustées en désaccord avec l'estimation initiale : poses probablement "
                                  "fausses (ajouter des photos entre ces vues)."})  # fmt: skip
    if bad := [c["id"] for c in cam_info if c["focal_exif"] and
               abs(c["focal_free"] / c["focal_exif"] - 1) > p["max_focal_gap"]]:  # fmt: skip
        checks.append({"level": "warning", "code": "focal_mismatch", "cameras": bad,
                       "message": "Focale estimée et focale EXIF en désaccord : poses peu fiables, ou photo "
                                  "recadrée (zoom numérique)."})  # fmt: skip
    if fallback:
        checks.append({"level": "warning", "code": "pose_priors", **drift,
                       "message": "Photos mal reliées entre elles : poses retenues par l'estimation initiale, "
                                  "précision réduite (ajouter des photos entre les vues)."})  # fmt: skip
    report = {
        "camera_model": p["camera_model"],
        "cameras": cam_info,
        "n_images": s,
        "n_tracks": int(xy.shape[1]),
        "n_points": len(ids),
        "n_observations": int(obs.sum()),
        "mean_track_length": round(float(obs.sum() / max(len(ids), 1)), 2),
        "reproj_px": stats(err),
        "vggt_gap_deg": stats(gap),
        "vggt_center_gap": stats(cgap),
        "drift_without_priors": drift,
        "pose_priors": fallback,
        "rounds": rounds,
        "images": per_image,
        "checks": checks,
        "time_s": {"tracks": round(t_tracks, 1), "ba": round(time.perf_counter() - t0 - t_tracks, 1)},
    }
    (root / "ba_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf-8")
    outputs = [*(f"sparse/{f}" for f in ("cameras.bin", "images.bin", "points3D.bin")), "ba_report.json"]
    project.record(
        STEP,
        key,
        p,
        outputs,
        code_version=f"snap2cad {versions['snap2cad']} + pycolmap {versions['pycolmap']}",
        device=info.name,
        duration_s=round(time.perf_counter() - t0, 2),
        peak_vram_mb=round(peak) if peak else None,
        result={"reproj_px": report["reproj_px"], "n_points": len(ids), "checks": checks},
    )
    return project.data["steps"][STEP]
