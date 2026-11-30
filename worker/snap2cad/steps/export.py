"""Étape `export` (plan §4.2 n° 13) : `mesh.ply` → `exports/` (STL, OBJ, PLY, GLB, STEP facetté) et `report.json`.

- STL, OBJ, PLY : en mm (unités du mesh après `scale`), couleurs de sommets dans OBJ et GLB. Le PLY est la copie
  de `mesh.ply`, avec tous ses attributs (`source`, `confidence`…).
- GLB : en mètres, unité imposée par glTF 2.0 ; un logiciel qui suit la norme l'ouvre à la bonne taille.
- STEP facetté (OCP) : une face plane par triangle. Chaque sommet et chaque arête du mesh n'existent qu'une fois,
  partagés par les triangles voisins : la coque est cousue par construction, sans `BRepBuilderAPI_Sewing`.
  Solide si le mesh est fermé. Le STEP coûte ≈ 1 Ko par triangle : au-delà de `step_max_triangles`, le mesh est
  simplifié (quadriques, Open3D) pour ce seul format, et l'écart au mesh complet est mesuré.
- `report.json` : échelle et son σ, σ par sommet (M7) et couverture (M6) à venir, avertissements de toutes les
  étapes.
"""

from __future__ import annotations

import json
import shutil
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
import trimesh
from OCP.BRep import BRep_Builder
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeVertex
from OCP.gp import gp_Dir, gp_Pln, gp_Pnt
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TopoDS import TopoDS_Shape, TopoDS_Shell, TopoDS_Solid, TopoDS_Wire

from snap2cad.project import Project, source_hash
from snap2cad.project.ply import read_faces, read_ply

STEP = "export"
PARAMS: dict[str, Any] = {
    "step_max_triangles": 20000,  # STEP au-delà : mesh simplifié pour ce format (≈ 1 Ko par triangle)
}
FORMATS = ("stl", "obj", "ply", "glb", "step")


def clean(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Retire les triangles dégénérés (aire nulle : pas de plan pour une face STEP) et les sommets orphelins."""
    area2 = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    f = f[area2 > 1e-12 * max(float(np.ptp(v, 0).max()) ** 2, 1e-12)]
    used, f = np.unique(f, return_inverse=True)
    return v[used], f.reshape(-1, 3)


def simplify(v: np.ndarray, f: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f))
    m = m.simplify_quadric_decimation(n)
    return np.asarray(m.vertices), np.asarray(m.triangles)


def step_shape(v: np.ndarray, f: np.ndarray, solid: bool) -> TopoDS_Shape:
    """Coque OCP d'un mesh (triangles orientés vers l'extérieur) : sommets et arêtes partagés entre voisins."""
    B = BRep_Builder()
    V = [BRepBuilderAPI_MakeVertex(gp_Pnt(*p)).Vertex() for p in v.tolist()]
    he = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)  # demi-arêtes dans le sens du triangle
    s = np.sort(he, 1)
    ue, inv = np.unique(s, axis=0, return_inverse=True)
    E = [BRepBuilderAPI_MakeEdge(V[a], V[b]).Edge() for a, b in ue.tolist()]
    rev = (he[:, 0] != s[:, 0]).reshape(-1, 3).tolist()
    inv = inv.reshape(-1, 3).tolist()
    nrm = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    shell = TopoDS_Shell()
    B.MakeShell(shell)
    for k, (i0, n) in enumerate(zip(f[:, 0].tolist(), nrm.tolist())):
        w = TopoDS_Wire()
        B.MakeWire(w)
        for j in range(3):
            e = E[inv[k][j]]
            B.Add(w, e.Reversed() if rev[k][j] else e)
        # Plan de normale celle du triangle : le fil, parcouru dans le sens du triangle, borde la face par l'intérieur.
        B.Add(shell, BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(*v[i0]), gp_Dir(*n)), w).Face())
    if not solid:
        return shell
    shell.Closed(True)
    out = TopoDS_Solid()
    B.MakeSolid(out)
    B.Add(out, shell)
    return out


def write_step(shape: TopoDS_Shape, path: Path) -> None:
    w = STEPControl_Writer()
    Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")  # unité des coordonnées OCP
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    Interface_Static.SetIVal_s(
        "write.surfacecurve.mode", 0
    )  # sans courbes 2D des arêtes : fichier 2 × plus petit
    w.Transfer(shape, STEPControl_AsIs)
    if w.Write(str(path)) != IFSelect_RetDone:
        raise RuntimeError(f"Export STEP : échec de l'écriture de {path}")


def surface_dist(v: np.ndarray, f: np.ndarray, queries: np.ndarray) -> np.ndarray:
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(v.astype(np.float32), f.astype(np.uint32))
    return scene.compute_distance(queries.astype(np.float32)).numpy()


def warnings(project: Project, units: str | None) -> list[dict[str, Any]]:
    """Avertissements des étapes (`checks` de leurs résultats, contrôles de `scale.json`) et de l'export."""
    out = [
        {"step": name, **c}
        for name, s in project.data["steps"].items()
        if name != STEP
        for c in s.get("result", {}).get("checks", [])
        if isinstance(c, dict) and c.get("level") in ("warning", "error")
    ]
    scale_json = project.root / "scale.json"
    if scale_json.is_file():
        checks = json.loads(scale_json.read_text("utf-8"))["checks"]
        out += [
            {
                "step": "scale",
                "level": "warning",
                "code": f"scale_{name}",
                "message": f"Échelle : contrôle {name} hors limite ({c['value']} pour {c['limit']}).",
            }
            for name, c in checks.items()
            if not c["ok"]
        ]
    if units != "mm":
        out.append(
            {
                "step": STEP,
                "level": "warning",
                "code": "not_to_scale",
                "message": "Exports sans échelle (étape scale absente) : unités arbitraires, pas des mm.",
            }
        )
    return out


def run(project: Project, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """`params` : surcharge de PARAMS."""
    root = project.root
    p = {**PARAMS, **(params or {})}
    versions = {
        "snap2cad": version("snap2cad"),
        "code": source_hash(__name__),
        "ocp": version("cadquery-ocp"),
    }
    units = project.data["steps"].get("mesh", {}).get("result", {}).get("units")
    warn = warnings(project, units)
    inputs = ["mesh.ply"] + (["scale.json"] if (root / "scale.json").is_file() else [])
    key = project.inputs_hash(inputs, {**p, "units": units, "warnings": warn}, versions)
    if not project.needs_run(STEP, key):
        return project.data["steps"][STEP]

    t0 = time.perf_counter()
    pts = read_ply(root / "mesh.ply")
    v = np.c_[pts["x"], pts["y"], pts["z"]].astype(np.float64)
    f = read_faces(root / "mesh.ply").astype(np.int64)
    if not len(f):
        raise RuntimeError("Export : mesh.ply sans triangles")
    colors = np.c_[pts["red"], pts["green"], pts["blue"], np.full(len(v), 255)].astype(np.uint8)
    tm = trimesh.Trimesh(v, f, vertex_colors=colors, process=False)

    out = root / "exports"
    out.mkdir(exist_ok=True)
    files = {fmt: out / f"{root.stem}.{fmt}" for fmt in FORMATS}
    times: dict[str, float] = {}
    t = time.perf_counter()
    tm.export(files["stl"])
    tm.export(files["obj"])
    shutil.copyfile(root / "mesh.ply", files["ply"])
    glb = tm.copy()
    if units == "mm":
        glb.apply_scale(1e-3)
    glb.export(files["glb"])
    times["mesh_formats"] = round(time.perf_counter() - t, 2)

    t = time.perf_counter()
    sv, sf = (v, f) if len(f) <= p["step_max_triangles"] else simplify(v, f, p["step_max_triangles"])
    sv, sf = clean(sv, sf)
    solid = bool(trimesh.Trimesh(sv, sf, process=False).is_watertight)
    write_step(step_shape(sv, sf, solid), files["step"])
    times["step"] = round(time.perf_counter() - t, 2)
    dist = surface_dist(sv, sf, v) if len(sf) < len(f) else np.zeros(1)

    lo, hi = v.min(0), v.max(0)
    scale = json.loads((root / "scale.json").read_text("utf-8")) if (root / "scale.json").is_file() else None
    mesh_res = project.data["steps"].get("mesh", {}).get("result", {})
    report = {
        "units": units,
        "scale": scale
        and {
            "reference": scale["reference"],
            "mm_per_unit": scale["mm_per_unit"],
            "checks_ok": scale["checks_ok"],
        },
        "sigma": {
            "scale_rel": scale and scale["sigma_rel"],  # σ relatif de l'échelle
            "per_vertex_mm": None,  # étape uncertainty (M7)
        },
        "coverage": None,  # étape coverage (M6)
        "mesh": {
            "n_vertices": len(v),
            "n_triangles": len(f),
            "watertight": bool(tm.is_watertight),
            "generated_fraction": mesh_res.get("generated_fraction"),
            "bbox_min": lo.round(4).tolist(),
            "bbox_max": hi.round(4).tolist(),
            "size": (hi - lo).round(4).tolist(),
        },
        "exports": {
            fmt: {"file": path.relative_to(root).as_posix(), "bytes": path.stat().st_size}
            for fmt, path in files.items()
        },
        "export_units": {fmt: ("m" if fmt == "glb" else "mm") if units == "mm" else units for fmt in FORMATS},
        "step": {
            "n_triangles": len(sf),
            "solid": solid,
            # Écart des sommets du mesh complet à la surface du STEP simplifié (unités du mesh).
            "dist_to_mesh": {f"p{q}": round(float(np.percentile(dist, q)), 4) for q in (50, 90, 99)},
        },
        "warnings": warn,
    }
    (root / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf-8")
    project.record(
        STEP,
        key,
        p,
        [*(path.relative_to(root).as_posix() for path in files.values()), "report.json"],
        code_version=f"snap2cad {versions['snap2cad']} + OCP {versions['ocp']} + trimesh {trimesh.__version__}",
        device="CPU",
        duration_s=round(time.perf_counter() - t0, 2),
        result={
            "units": units,
            "times_s": times,
            "bytes": report["exports"],
            "step": report["step"],
            "n_warnings": len(warn),
        },
    )
    return project.data["steps"][STEP]
