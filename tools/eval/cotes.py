"""Jalon M5, critère de cote (#57) : hors-tout du mesh comparé à celui du modèle, sur le synthétique.

Usage : uv run --project worker python -u -m tools.eval.cotes [série ...] [--no-save]
Projets `datasets/_eval/synth_*.s2c`. Un projet sans `mesh.ply` passe d'abord par `dense` puis `mesh` (profil
choisi selon la carte) ; un projet qui en a un est mesuré tel quel (réglages de `dense` consignés).
Cote : hors-tout (`scene.json`, `overall_mm`) dans le repère de l'objet, mesuré sur les seuls sommets `mesuré`
(`source` = 0, plan §2 : jamais de cote sur une zone générée). Le mesh est amené dans le repère monde de la série
**sans échelle** (déplacement d'Umeyama sur les centres des caméras, puis ICP rigide point-à-plan sur le mesh de
vérité terrain) : l'erreur d'échelle du projet reste dans la cote. Diagnostics : erreur une fois l'échelle des
caméras retirée, et hors-tout du modèle réduit à sa partie reconstruite (parties manquantes).
Résultats ajoutés dans docs/benchmarks/cotes.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time

import numpy as np
import open3d as o3d
import pycolmap
import trimesh
from scipy.spatial import cKDTree

from snap2cad.project import Project
from snap2cad.project.ply import read_ply
from snap2cad.steps import dense, mesh
from tools.eval.datasets import read_gt
from tools.eval.dense import EVAL, ROOT
from tools.eval.metrics import camera_centers, rigid, umeyama

OUT = ROOT / "docs/benchmarks/cotes.json"
AXES = ("x", "y", "z")  # repère objet ; z vertical (pose sur la table)


def measure(pr: Project, series: str) -> dict:
    root = pr.root
    scene = json.loads((ROOT / "datasets/synth" / series / "scene.json").read_text("utf-8"))
    O = np.asarray(scene["object"]["object_to_world_mm"])
    gt_overall = np.asarray(scene["object"]["overall_mm"])
    tm = trimesh.load(ROOT / "datasets/synth" / series / "mesh.ply", process=False)
    gv = np.asarray(tm.vertices)
    # Contrôle du repère objet : le hors-tout du modèle doit redonner `overall_mm`.
    assert np.allclose(np.ptp((gv - O[:3, 3]) @ O[:3, :3], 0), gt_overall, atol=0.01), "repère objet"

    gt = read_gt(root)
    rec = pycolmap.Reconstruction(root / "sparse")
    by_name = {im.name: im for im in rec.images.values()}
    est = np.stack([by_name[str(n)].cam_from_world.matrix() for n in gt["names"]])
    W = np.asarray(json.loads((root / "scale.json").read_text("utf-8"))["world_from_sparse"])
    c_proj = camera_centers(est) @ W[:3, :3].T + W[:3, 3]
    c_gt = camera_centers(gt["extrinsic"]) * float(gt["geometry_to_mm"])
    R, t = rigid(c_proj, c_gt)
    scale_ratio = umeyama(c_proj, c_gt)[0]  # > 1 : le projet est trop petit

    vp = read_ply(root / "mesh.ply")
    v = np.c_[vp["x"], vp["y"], vp["z"]].astype(np.float64)
    meas = vp["source"] == 0
    x = v[meas] @ R.T + t
    tgt = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(gv), o3d.utility.Vector3iVector(tm.faces))
    tgt = tgt.sample_points_uniformly(200000)
    tgt.estimate_normals()
    icp = o3d.pipelines.registration.registration_icp(
        o3d.geometry.PointCloud(o3d.utility.Vector3dVector(x)),
        tgt,
        2.0,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
    )
    T = icp.transformation
    x = x @ T[:3, :3].T + T[:3, 3]
    obj = (x - O[:3, 3]) @ O[:3, :3]
    got = np.ptp(obj, 0)
    # Diagnostic : hors-tout du modèle réduit à sa partie reconstruite (surface à moins de 3 mm d'un sommet mesuré).
    gs = np.asarray(tgt.points)
    near = cKDTree(x).query(gs, distance_upper_bound=3.0)[0] < np.inf
    covered = np.ptp((gs[near] - O[:3, 3]) @ O[:3, :3], 0)
    d = json.loads((root / "project.json").read_text("utf-8"))["steps"]["dense"]["params"]
    return {
        "series": series,
        "dense": {"profile": d["profile"], **d["settings"]},
        "n_measured": int(meas.sum()),
        "measured_fraction": round(float(meas.mean()), 4),
        "scale_ratio_cameras": round(float(scale_ratio), 5),
        "icp_fitness": round(float(icp.fitness), 3),
        "cotes": [
            {
                "axis": a,
                "gt_mm": round(float(g), 3),
                "mesh_mm": round(float(m), 3),
                "error_mm": round(float(m - g), 3),
                "error_scale_removed_mm": round(float(m * scale_ratio - g), 3),
                "gt_covered_mm": round(float(c), 3),
            }
            for a, g, m, c in zip(AXES, gt_overall, got, covered, strict=True)
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("series", nargs="*")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    series = a.series or sorted(p.name[6:-4] for p in EVAL.glob("synth_*.s2c") if (p / "mesh.ply").is_file())
    rows = []
    for k, s in enumerate(series, 1):
        pr = Project(EVAL / f"synth_{s}.s2c")
        if not (pr.root / "mesh.ply").is_file():
            t0 = time.perf_counter()
            dense.run(pr)
            mesh.run(pr)
            print(f"[{k}/{len(series)}] {s} : dense et mesh en {time.perf_counter() - t0:.0f} s", flush=True)
        row = measure(pr, s)
        rows.append(row)
        print(f"[{k}/{len(series)}] {s} : {json.dumps(row, ensure_ascii=False)}", flush=True)
    err = np.abs([c["error_mm"] for r in rows for c in r["cotes"]])
    summary = {
        "n_series": len(rows),
        "n_cotes": len(err),
        "p50_mm": round(float(np.percentile(err, 50)), 3),
        "p90_mm": round(float(np.percentile(err, 90)), 3),
        "max_mm": round(float(err.max()), 3),
    }
    print(f"résumé : {json.dumps(summary, ensure_ascii=False)}", flush=True)
    if a.no_save:
        return
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True, cwd=ROOT
    ).stdout.strip()
    entry = {
        "date": time.strftime("%Y-%m-%d"),
        "commit": commit,
        "method": "hors-tout des sommets mesurés dans le repère objet ; mesh recalé sans échelle (déplacement "
        "d'Umeyama sur les centres des caméras, puis ICP rigide point-à-plan) ; erreur = mesh − modèle",
        "summary": summary,
        "series": rows,
    }
    data = json.loads(OUT.read_text("utf-8")) if OUT.exists() else []
    OUT.write_text(json.dumps([*data, entry], indent=2, ensure_ascii=False) + "\n", "utf-8")


if __name__ == "__main__":
    main()
