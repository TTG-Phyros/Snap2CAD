"""Jalon M5, #56 : erreur de forme du nuage `dense` sur DTU (précision, complétude) et MobileBrick (F-score).

Usage : uv run --project worker python -u -m tools.eval.dense_accuracy [scène ...] [--dtu-baselines] [--no-save]
Scènes : dtu:1, mobilebrick:aston, ... ; par défaut DTU 1 et 6 et 5 séquences MobileBrick.
Projets de travail `datasets/_eval/dense_acc/<scène>__<méthode>.s2c`, copiés depuis `datasets/_eval/<scène>.s2c`
(20 vues, `sparse/` de `ba`, voir tools/eval/poses.py) :
- `snap2cad` : `sparse/` de `ba` (VGGT + suivis + ajustement de faisceaux), puis `dense` ;
- `colmap` (DTU) : notre référence COLMAP seule, SfM COLMAP par défaut (SIFT, appariement exhaustif, mapper)
  sur les mêmes images, puis le même `dense`.
Masques : DTU sans masque (masque plein, protocole officiel : `ObsMask` filtre la précision) ; MobileBrick,
masques objet du jeu (isole le dense du détourage). Profil `degraded` forcé.
Pas de pièce ni de carte : le nuage (unités `sparse/`) est aligné sur la vérité terrain par une similitude
d'Umeyama sur les centres des caméras. Seule la forme est mesurée, pas l'échelle (M4).
DTU : portage de `PointCompareMain.m` / `ComputeStat_web.m` (sous-échantillonnage 0,2 mm, `ObsMask`, plan du
sol, distances < 20 mm). `--dtu-baselines` : mêmes mesures sur les nuages furu, tola et camp fournis avec DTU.
MobileBrick : `evaluations/evaluate_3d.py` du dépôt officiel (ICP à 20 mm gardé si fitness > 0,99, nuage limité
au volume de visibilité, 100 000 points tirés de chaque côté, chanfrein = somme des deux moyennes).
Résultats ajoutés dans docs/benchmarks/dense_accuracy.json.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
import pycolmap
import scipy.io
from PIL import Image

from snap2cad.project import Project
from snap2cad.project.ply import read_ply
from snap2cad.steps import dense
from tools.eval import datasets, metrics
from tools.eval.dense import EVAL, ROOT

DTU = ROOT / "datasets/dtu/SampleSet/MVS Data"
MOBILEBRICK = ROOT / "datasets/mobilebrick/test"
WORK = EVAL / "dense_acc"
OUT = ROOT / "docs/benchmarks/dense_accuracy.json"
# Les 5 premières séquences du split test par ordre alphabétique (pas de choix sur les résultats).
SCENES = ["dtu:1", "dtu:6", *(f"mobilebrick:{s}" for s in ("aston", "audi", "beetles", "big_ben", "boat"))]
THRESHOLDS_MM = (0.5, 1.0, 2.5, 5.0)
N_SAMPLES = 100_000
# MobileBrick (Li et al., CVPR 2023), tableau 2 : moyenne sur les 18 séquences de test, toutes les vues.
PUBLISHED = {
    "source": "MobileBrick, Li et al., CVPR 2023 (arXiv 2303.01932v2), tableau 2",
    "COLMAP": {"chamfer_mm": 5.26, "f1_2.5": 71.08, "f1_5": 88.71},
    "NeuS": {"chamfer_mm": 4.74, "f1_2.5": 73.74, "f1_5": 89.30},
}


def colmap_sfm(root: Path) -> float:
    """Notre référence COLMAP seule : SfM par défaut sur `images/` → `sparse/` (plus grand modèle)."""
    exe, w = dense.colmap_bin(), root / "colmap"
    shutil.rmtree(w, ignore_errors=True)
    (w / "sparse").mkdir(parents=True)
    db, log, t = str(w / "database.db"), w / "colmap.log", 0.0
    for args in (
        ["feature_extractor", "--database_path", db, "--image_path", str(root / "images")]
        + ["--ImageReader.single_camera", "1"],
        ["exhaustive_matcher", "--database_path", db],
        [
            "mapper",
            "--database_path",
            db,
            "--image_path",
            str(root / "images"),
            "--output_path",
            str(w / "sparse"),
        ],
    ):
        t += dense.run_colmap(exe, args, log)[0]
    models = [pycolmap.Reconstruction(m) for m in (w / "sparse").iterdir()]
    if not models:
        raise RuntimeError("COLMAP mapper : aucun modèle")
    best = max(models, key=lambda r: r.num_reg_images())
    (root / "sparse").mkdir()
    best.write(root / "sparse")
    return t


def prepare(spec: str, method: str) -> tuple[Project, float | None]:
    kind, arg = spec.split(":")
    name = f"dtu_scan{arg}" if kind == "dtu" else f"mobilebrick_{arg}"
    src, root = EVAL / f"{name}.s2c", WORK / f"{name}__{method}.s2c"
    for sub in ("images", "gt"):
        if not (root / sub).is_dir():
            shutil.copytree(src / sub, root / sub)
    masks = root / "masks/object"
    if not masks.is_dir():
        masks.mkdir(parents=True)
        for im in (root / "images").iterdir():
            if kind == "dtu":
                Image.new("L", Image.open(im).size, 255).save(masks / f"{im.stem}.png")
            else:
                Image.open(MOBILEBRICK / arg / "mask" / f"{im.stem}.png").convert("L").save(
                    masks / f"{im.stem}.png"
                )
    t_sfm = None
    if not (root / "sparse").is_dir():
        if method == "snap2cad":
            shutil.copytree(src / "sparse", root / "sparse")
        else:
            t_sfm = round(colmap_sfm(root), 1)
    return Project(root), t_sfm


def aligned_cloud(root: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """`dense/fused.ply` (unités `sparse/`) → repère et mm de la vérité terrain, par les centres des caméras."""
    gt = datasets.read_gt(root)
    rec = pycolmap.Reconstruction(root / "sparse")
    by_name = {im.name: im for im in rec.images.values()}
    names = [n for n in gt["names"] if n in by_name]
    est = np.stack([by_name[n].cam_from_world.matrix() for n in names])
    ref = gt["extrinsic"][[list(gt["names"]).index(n) for n in names]]
    ce, cg = metrics.camera_centers(est), metrics.camera_centers(ref)
    s, R, t = metrics.umeyama(ce, cg)
    pts = read_ply(root / "dense/fused.ply")
    xyz = s * np.c_[pts["x"], pts["y"], pts["z"]].astype(np.float64) @ R.T + t
    res = np.linalg.norm(s * ce @ R.T + t - cg, axis=1)
    return xyz, {"n_views_aligned": len(names), "center_residual_mm_median": round(float(np.median(res)), 3)}


def dtu_eval(xyz: np.ndarray, scan: int) -> dict[str, Any]:
    stl = np.asarray(o3d.io.read_point_cloud(str(DTU / f"Points/stl/stl{scan:03d}_total.ply")).points)
    m = scipy.io.loadmat(DTU / f"ObsMask/ObsMask{scan}_10.mat")
    plane = scipy.io.loadmat(DTU / f"ObsMask/Plane{scan}.mat")["P"].ravel()
    return metrics.dtu_scores(xyz, stl, m["ObsMask"], m["BB"].astype(float), float(m["Res"].item()), plane)


def mobilebrick_eval(xyz: np.ndarray, seq: str) -> dict[str, Any]:
    mesh = o3d.io.read_triangle_mesh(str(MOBILEBRICK / seq / "mesh/gt_mesh.ply"))
    mesh.scale(1000.0, center=np.zeros(3))  # m → mm
    pred = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    icp = o3d.pipelines.registration.registration_icp(
        pred,
        o3d.geometry.PointCloud(mesh.vertices),
        20.0,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=10),
    )
    if icp.fitness > 0.99:
        xyz = xyz @ icp.transformation[:3, :3].T + icp.transformation[:3, 3]
    vis = np.load(MOBILEBRICK / seq / "visibility_mask.npy", allow_pickle=True).item()
    keep = xyz[metrics.visible(xyz / 1000.0, vis)]
    rng = np.random.default_rng(0)
    pred_s = keep[rng.permutation(len(keep))[:N_SAMPLES]]
    o3d.utility.random.seed(0)
    gt_s = np.asarray(mesh.sample_points_poisson_disk(N_SAMPLES).points)
    s = metrics.fscores(pred_s, gt_s, THRESHOLDS_MM)
    return {
        "icp_fitness": round(icp.fitness, 4),
        "icp_applied": icp.fitness > 0.99,
        "n_pred_visible": len(keep),
        "chamfer_mm": round(s["chamfer"], 3),
        **{
            f"{k}_{t:g}": round(100 * s[f"{t:g}"][k], 2)
            for t in THRESHOLDS_MM
            for k in ("precision", "recall", "f1")
        },
    }


def dtu_baselines() -> list[dict[str, Any]]:
    """Nuages des méthodes évaluées dans l'article DTU (fournis avec le SampleSet), pour contrôler le portage."""
    rows = []
    for scan in (1, 6):
        for m in ("furu", "tola", "camp"):
            pts = np.asarray(o3d.io.read_point_cloud(str(DTU / f"Points/{m}/{m}{scan:03d}_l3.ply")).points)
            rows.append({"method": m, "scan": scan, "n_points": len(pts), **dtu_eval(pts, scan)})
            print(f"{m} scan{scan} : {json.dumps(rows[-1])}", flush=True)
    return rows


def mean(rows: list[dict[str, Any]], key: str) -> float | None:
    v = [r[key] for r in rows if r.get(key) is not None]
    return round(float(np.mean(v)), 3) if v else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="*")
    ap.add_argument("--dtu-baselines", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("SNAP2CAD_MODELS", str(ROOT / "models"))
    scenes = a.scenes or SCENES
    runs = [
        (s, m) for s in scenes for m in (("snap2cad", "colmap") if s.startswith("dtu") else ("snap2cad",))
    ]
    rows = []
    for k, (spec, method) in enumerate(runs, 1):
        row: dict[str, Any] = {"scene": spec, "method": method}
        try:
            project, t_sfm = prepare(spec, method)
            r = dense.run(project, {"profile": "degraded"})
            xyz, al = aligned_cloud(project.root)
            arg = spec.split(":")[1]
            score = dtu_eval(xyz, int(arg)) if spec.startswith("dtu") else mobilebrick_eval(xyz, arg)
            row |= {
                "sfm_s": t_sfm,
                "dense_s": r["duration_s"],
                "peak_vram_mb": r["peak_vram_mb"],
                "n_points": r["result"]["n_points"],
                **al,
                **score,
            }
        except RuntimeError as e:
            row["error"] = str(e).splitlines()[0]
        rows.append(row)
        bar = "#" * round(20 * k / len(runs))
        print(
            f"[{bar:-<20}] {k}/{len(runs)} {spec} {method} : {json.dumps(row, ensure_ascii=False)}",
            flush=True,
        )

    summary: dict[str, Any] = {}
    for method in ("snap2cad", "colmap"):
        d = [r for r in rows if r["scene"].startswith("dtu") and r["method"] == method and "error" not in r]
        if d:
            summary[f"dtu_{method}"] = {
                k: mean(d, k) for k in ("accuracy_mm", "completeness_mm", "overall_mm")
            } | {"n": len(d)}
    mb = [r for r in rows if r["scene"].startswith("mobilebrick") and "error" not in r]
    if mb:
        summary["mobilebrick_snap2cad"] = {
            k: mean(mb, k) for k in ("chamfer_mm", *(f"f1_{t:g}" for t in THRESHOLDS_MM))
        } | {"n": len(mb)}
    print("résumé :", json.dumps(summary, ensure_ascii=False))
    baselines = dtu_baselines() if a.dtu_baselines else None
    if a.no_save:
        return
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True, cwd=ROOT
    ).stdout.strip()
    entry = {
        "date": time.strftime("%Y-%m-%d"),
        "commit": commit,
        "method": "dense.run (profil degraded) sur 20 vues ; nuage aligné par Umeyama sur les centres des "
        "caméras ; DTU : portage du code officiel (0,2 mm, ObsMask, plan du sol, < 20 mm) ; MobileBrick : "
        "evaluate_3d.py officiel (ICP, volume de visibilité, 100 000 points, seuils en mm)",
        "dense_params": dense.PARAMS,
        "published_mobilebrick": PUBLISHED,
        "summary": summary,
        "scenes": rows,
        **({"dtu_baselines": baselines} if baselines else {}),
    }
    data = json.loads(OUT.read_text("utf-8")) if OUT.exists() else []
    OUT.write_text(json.dumps([*data, entry], indent=2, ensure_ascii=False) + "\n", "utf-8")


if __name__ == "__main__":
    main()
