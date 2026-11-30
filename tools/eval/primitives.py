"""Jalon M5, primitives de l'étape `mesh` (#53) : écart à la vérité terrain des sommets comblés.

Usage : uv run --project worker python -u -m tools.eval.primitives [série ...] [--no-save]
Projets `datasets/_eval/synth_*.s2c` (sortie `dense` déjà calculée). Pour chaque série : mesh sans primitives,
puis `mesh.fit_primitives` sur ce même mesh, ce qui donne chaque sommet comblé avant (membrane Poisson) et après
(projeté sur sa primitive). Vérité terrain : `datasets/synth/<série>/mesh.ply` (mm, repère monde de la série),
amenée dans le repère du projet par Umeyama sur les centres des caméras (`sparse` puis `world_from_sparse`),
puis ICP point-à-plan des sommets mesurés sur ce mesh. Écarts = distance à la surface de vérité terrain, en mm.
Résultats ajoutés dans docs/benchmarks/primitives.json.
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

from snap2cad.project import Project
from snap2cad.project.ply import read_faces, read_ply
from snap2cad.steps import mesh
from tools.eval.datasets import read_gt
from tools.eval.dense import EVAL, ROOT
from tools.eval.metrics import camera_centers, umeyama

OUT = ROOT / "docs/benchmarks/primitives.json"
SERIES = [
    "Cole_Hardware_Hammer_Black__noir",
    "Shurtape_Gaffers_Tape_Silver_2_x_60_yd__noir",
    "Pony_C_Clamp_1440__base",  # texturé : non-régression
]


def gt_in_project(root, series: str) -> trimesh.Trimesh:
    """Mesh de vérité terrain dans le repère du projet (mm) : similitude sur les centres des caméras."""
    gt = read_gt(root)
    rec = pycolmap.Reconstruction(root / "sparse")
    by_name = {im.name: im for im in rec.images.values()}
    est = np.stack([by_name[str(n)].cam_from_world.matrix() for n in gt["names"]])
    W = np.asarray(json.loads((root / "scale.json").read_text("utf-8"))["world_from_sparse"])
    c = camera_centers(est) @ W[:3, :3].T + W[:3, 3]
    s, R, t = umeyama(camera_centers(gt["extrinsic"]), c)
    tm = trimesh.load(ROOT / "datasets/synth" / series / "mesh.ply", process=False)
    tm.vertices = s * tm.vertices @ R.T + t
    return tm


def stats(d: np.ndarray) -> dict[str, float | int]:
    if not len(d):
        return {"n": 0}
    return {"n": len(d), **{f"p{q}": round(float(np.percentile(d, q)), 3) for q in (50, 90)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("series", nargs="*")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    rows, series = [], a.series or SERIES
    for k, s in enumerate(series, 1):
        pr = Project(EVAL / f"synth_{s}.s2c")
        mesh.run(pr, {"fit_primitives": False})
        root = pr.root
        vp = read_ply(root / "mesh.ply")
        v = np.c_[vp["x"], vp["y"], vp["z"]].astype(np.float64)
        f = read_faces(root / "mesh.ply")
        far = vp["source"] == 1
        cp = read_ply(root / "dense/fused.ply")
        xyz = np.c_[cp["x"], cp["y"], cp["z"]].astype(np.float64)
        nrm = np.c_[cp["nx"], cp["ny"], cp["nz"]].astype(np.float64)
        spacing = pr.data["steps"]["mesh"]["result"]["cloud_spacing"]
        t0 = time.perf_counter()
        v2, fitted, prims = mesh.fit_primitives(v, f, far, xyz, nrm, spacing, mesh.PARAMS)
        t_fit = time.perf_counter() - t0

        gt = gt_in_project(root, s)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(np.asarray(gt.vertices, np.float32), np.asarray(gt.faces, np.uint32))
        meas = ~far
        before = scene.compute_distance(v[meas].astype(np.float32)).numpy()
        # ICP rigide des sommets mesurés sur la vérité terrain : retire l'erreur de pose résiduelle.
        src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(v[meas]))
        tgt = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(gt.vertices), o3d.utility.Vector3iVector(gt.faces)
        )
        tgt = tgt.sample_points_uniformly(200000)
        tgt.estimate_normals()
        icp = o3d.pipelines.registration.registration_icp(
            src, tgt, 2.0, np.eye(4), o3d.pipelines.registration.TransformationEstimationPointToPlane()
        )
        T = icp.transformation

        def dist(x: np.ndarray, scene=scene, T=T) -> np.ndarray:
            return scene.compute_distance((x @ T[:3, :3].T + T[:3, 3]).astype(np.float32)).numpy()

        row = {
            "series": s,
            "n_vertices": len(v),
            "cloud_spacing": spacing,
            "fit_s": round(t_fit, 2),
            "generated_fraction": round(float(far.mean()), 4),
            "fitted_fraction": round(float(fitted.mean()), 4),
            "fitted_of_generated": round(float(fitted[far].mean()), 4) if far.any() else None,
            "measured_before_icp_mm": stats(before),
            "measured_mm": stats(dist(v[meas])),
            "fitted_before_mm": stats(dist(v[fitted])),  # mêmes sommets, membrane Poisson
            "fitted_after_mm": stats(dist(v2[fitted])),  # projetés sur la primitive
            "generated_left_mm": stats(dist(v[far & ~fitted])),
            "primitives": [
                {x: p[x] for x in ("kind", "radius", "sigma", "n_support", "n_vertices") if x in p}
                for p in prims
            ],
        }
        rows.append(row)
        print(f"[{k}/{len(series)}] {s} : {json.dumps(row, ensure_ascii=False)}", flush=True)
        mesh.run(pr)  # projet laissé dans l'état par défaut (primitives comprises)
    if a.no_save:
        return
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True, cwd=ROOT
    ).stdout.strip()
    entry = {
        "date": time.strftime("%Y-%m-%d"),
        "commit": commit,
        "method": "mesh sans primitives puis mesh.fit_primitives sur le même mesh ; vérité terrain recalée par "
        "Umeyama sur les centres des caméras puis ICP point-à-plan des sommets mesurés ; distance à la surface",
        "params": mesh.PARAMS,
        "series": rows,
    }
    data = json.loads(OUT.read_text("utf-8")) if OUT.exists() else []
    OUT.write_text(json.dumps([*data, entry], indent=2, ensure_ascii=False) + "\n", "utf-8")


if __name__ == "__main__":
    main()
