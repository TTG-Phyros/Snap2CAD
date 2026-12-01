"""Étape `coverage` (plan §4.2 n° 7, §4.4) : quelles caméras voient chaque partie de la surface.

1. Mesh grossier : Poisson à faible profondeur sur `dense/fused.ply`, sans retrait des sommets de faible
   densité. Les zones sans données sont refermées par une membrane : ce sont elles qu'on cherche (#59).
   Repère monde de `scale` (table en z = 0) : la face de contact est ajoutée au nuage (empreinte de l'objet
   sur la table, normales vers le bas). Sans elle, la membrane du dessous forme une cuvette sous la table,
   dont les flancs inclinés paraissent vus par les caméras basses. Ce qui reste sous la table est retiré.
2. Échantillonnage uniforme de la surface : `samples_per_mm2` (1 point/mm²) en mm, plafonné à `max_samples`
   pour les grands objets (sans `scale.json`, unités `sparse/` : `max_samples`).
3. Pour chaque échantillon et chaque caméra de `sparse/` : la caméra le voit si l'échantillon se projette
   dans l'image, avec une incidence < `max_incidence_deg`, et si le rayon échantillon → caméra (Open3D
   `RaycastingScene`) ne recoupe pas le mesh. Puis le plus grand angle de triangulation entre ces caméras.
Sortie `coverage/samples.npz` : points, normales, aire par échantillon, nombre de caméras, angle de
triangulation. Couverture (≥ 3 caméras, ≥ 15°), `coverage.json` et `coverage.ply` : #60.
"""

from __future__ import annotations

import json
import time
from importlib.metadata import version
from typing import Any

import numpy as np
import open3d as o3d
import pycolmap

from snap2cad.project import Project, source_hash
from snap2cad.project.ply import read_ply
from snap2cad.steps.dense import tri_angle_deg
from snap2cad.steps.mesh import PARAMS as MESH_PARAMS
from snap2cad.steps.mesh import mesh_cloud

STEP = "coverage"
PARAMS: dict[str, Any] = {
    "depth": 7,  # profondeur de l'octree Poisson du mesh grossier
    "samples_per_mm2": 1.0,
    "max_samples": 200_000,
    "max_incidence_deg": 75.0,
    "offset": 1e-3,  # départ du rayon au-dessus de la surface, × diagonale de la boîte du mesh
    "footprint_cell_mm": 2.0,  # grille de l'empreinte sur la table (face de contact)
}


def footprint(xyz: np.ndarray, cell: float) -> np.ndarray:
    """Points de la face de contact : projection du nuage sur la table (z = 0), grille d'occupation fermée
    puis remplie (les trous de l'empreinte sous l'objet ne sont pas vus d'en haut), un point par case."""
    from scipy import ndimage

    lo = xyz[:, :2].min(0) - 2 * cell
    ij = np.floor((xyz[:, :2] - lo) / cell).astype(int)
    occ = np.zeros(ij.max(0) + 3, bool)
    occ[ij[:, 0], ij[:, 1]] = True
    occ = ndimage.binary_fill_holes(ndimage.binary_closing(occ, iterations=2))
    return np.c_[(np.argwhere(occ) + 0.5) * cell + lo, np.zeros(int(occ.sum()))]


def coarse_mesh(xyz: np.ndarray, normals: np.ndarray, depth: int) -> o3d.geometry.TriangleMesh:
    """Poisson sans retrait de densité ni bouchage : surface fermée sur les zones sans données."""
    v, f = mesh_cloud(xyz, normals, {**MESH_PARAMS, "depth": depth, "density_quantile": 0.0, "closed": False})
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f))
    m.compute_triangle_normals()
    return m


def cameras(rec: pycolmap.Reconstruction, W: np.ndarray | None) -> list[dict[str, Any]]:
    """Caméras recalées : centre (repère du nuage), monde → caméra (repère `sparse/`), caméra COLMAP."""
    out = []
    for i in sorted(rec.reg_image_ids()):
        im = rec.images[i]
        c = im.projection_center()
        out.append(
            {
                "name": im.name,
                "center": W[:3, :3] @ c + W[:3, 3] if W is not None else c,
                "cam_from_world": im.cam_from_world.matrix(),
                "camera": rec.cameras[im.camera_id],
            }
        )
    return out


def in_image(cam: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Points `X` (repère `sparse/`) devant la caméra et projetés dans l'image (distorsion comprise)."""
    Xc = X @ cam["cam_from_world"][:, :3].T + cam["cam_from_world"][:, 3]
    ok = Xc[:, 2] > 0
    out = np.zeros(len(X), bool)
    if ok.any():
        uv = np.asarray(cam["camera"].img_from_cam(Xc[ok, :2] / Xc[ok, 2:]))
        c = cam["camera"]
        out[ok] = (uv[:, 0] >= 0) & (uv[:, 0] < c.width) & (uv[:, 1] >= 0) & (uv[:, 1] < c.height)
    return out


def visibility(
    mesh: o3d.geometry.TriangleMesh,
    pts: np.ndarray,
    nrm: np.ndarray,
    cams: list[dict[str, Any]],
    sparse_from_world: np.ndarray | None,
    max_incidence_deg: float,
    offset: float,
) -> np.ndarray:
    """(N échantillons, M caméras) : la caméra voit l'échantillon (image, incidence, pas d'occultation)."""
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    Xs = pts if sparse_from_world is None else pts @ sparse_from_world[:3, :3].T + sparse_from_world[:3, 3]
    cos_max = np.cos(np.radians(max_incidence_deg))
    vis = np.zeros((len(pts), len(cams)), bool)
    for j, cam in enumerate(cams):
        d = cam["center"] - pts
        dist = np.linalg.norm(d, axis=1)
        d /= dist[:, None]
        cand = np.flatnonzero(np.einsum("ij,ij->i", d, nrm) > cos_max)
        cand = cand[in_image(cam, Xs[cand])]
        if not len(cand):
            continue
        rays = np.c_[pts[cand] + offset * nrm[cand], d[cand]].astype(np.float32)
        t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()  # inf si aucun triangle touché
        vis[cand, j] = t >= dist[cand] - offset
    return vis


def max_tri_angle(pts: np.ndarray, vis: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Plus grand angle (°) entre les rayons vers les caméras qui voient chaque échantillon (0 si < 2)."""
    out = np.zeros(len(pts), np.float32)
    two = np.flatnonzero(vis.sum(1) >= 2)
    if len(two):
        out[two] = tri_angle_deg(pts[two], [np.flatnonzero(r) for r in vis[two]], centers)
    return out


def run(project: Project, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """`params` : surcharge de PARAMS."""
    root = project.root
    p = {**PARAMS, **(params or {})}
    versions = {
        "snap2cad": version("snap2cad"),
        "code": source_hash(__name__),
        "open3d": o3d.__version__,
        "pycolmap": pycolmap.__version__,
    }
    has_scale = (root / "scale.json").is_file()
    key = project.inputs_hash(
        ["dense/fused.ply", "sparse", *(["scale.json"] if has_scale else [])], p, versions
    )
    if not project.needs_run(STEP, key):
        return project.data["steps"][STEP]

    t0 = time.perf_counter()
    pts = read_ply(root / "dense/fused.ply")
    xyz = np.c_[pts["x"], pts["y"], pts["z"]].astype(np.float64)
    if len(xyz) < 100:
        raise RuntimeError(f"Couverture : nuage dense trop petit ({len(xyz)} points)")
    nrm = np.c_[pts["nx"], pts["ny"], pts["nz"]].astype(np.float64)
    # `dense` écrit le nuage en mm et repère monde si `scale.json` existait : mêmes unités ici.
    units = (
        project.data["steps"].get("dense", {}).get("result", {}).get("units", "mm" if has_scale else "sparse")
    )
    sc = json.loads((root / "scale.json").read_text("utf-8")) if units == "mm" else {}
    W = np.asarray(sc["world_from_sparse"]) if sc else None
    n_contact = 0
    if sc.get("world_frame") == "table_z_up":
        base = footprint(xyz, p["footprint_cell_mm"])
        xyz, nrm, n_contact = np.r_[xyz, base], np.r_[nrm, np.tile([0.0, 0, -1], (len(base), 1))], len(base)
    mesh = coarse_mesh(xyz, nrm, p["depth"])
    if n_contact:  # rien sous la table : Poisson y ferme encore une poche, retirée
        mesh.remove_vertices_by_mask(np.asarray(mesh.vertices)[:, 2] < -p["footprint_cell_mm"])
    if not len(mesh.triangles):
        raise RuntimeError("Couverture : mesh grossier vide")
    area = mesh.get_surface_area()
    n = int(min(p["max_samples"], area * p["samples_per_mm2"])) if units == "mm" else p["max_samples"]
    pcd = mesh.sample_points_uniformly(max(n, 1), use_triangle_normal=True)
    sp, sn = np.asarray(pcd.points), np.asarray(pcd.normals)
    t_mesh = time.perf_counter() - t0

    cams = cameras(pycolmap.Reconstruction(root / "sparse"), W)
    diag = float(np.linalg.norm(mesh.get_max_bound() - mesh.get_min_bound()))
    vis = visibility(
        mesh,
        sp,
        sn,
        cams,
        np.linalg.inv(W) if W is not None else None,
        p["max_incidence_deg"],
        p["offset"] * diag,
    )
    centers = np.array([c["center"] for c in cams])
    tri = max_tri_angle(sp, vis, centers)
    n_views = vis.sum(1)

    (root / "coverage").mkdir(exist_ok=True)
    np.savez_compressed(
        root / "coverage/samples.npz",
        points=sp.astype(np.float32),
        normals=sn.astype(np.float32),
        area=np.float64(area / len(sp)),  # aire par échantillon (unités du nuage²)
        n_views=n_views.astype(np.uint16),
        tri_angle_deg=tri,
        cameras=np.array([c["name"] for c in cams]),
    )
    project.record(
        STEP,
        key,
        p,
        ["coverage/samples.npz"],
        code_version=f"snap2cad {versions['snap2cad']} + Open3D {versions['open3d']}",
        device="CPU",
        duration_s=round(time.perf_counter() - t0, 2),
        result={
            "units": units,
            "n_contact_points": n_contact,  # face de contact ajoutée (empreinte sur la table)
            "n_triangles": len(mesh.triangles),
            "area": round(area, 2),
            "n_samples": len(sp),
            "n_cameras": len(cams),
            "n_pairs": int(vis.size),  # couples échantillon × caméra, avant les filtres image et incidence
            "n_views_median": float(np.median(n_views)),
            "tri_angle_median_deg": round(float(np.median(tri)), 2),
            "time_s": {
                "mesh_and_samples": round(t_mesh, 1),
                "rays": round(time.perf_counter() - t0 - t_mesh, 1),
            },
        },
    )
    return project.data["steps"][STEP]
