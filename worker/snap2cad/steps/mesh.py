"""Étape `mesh` (plan §4.2 n° 10) : maillage du nuage dense étiqueté → `mesh.ply`.

1. Poisson criblé (Open3D) sur `dense/fused.ply`, avec les normales de la fusion COLMAP.
2. Nettoyage : les sommets de faible densité Poisson sont retirés (sans cela, Poisson tend une membrane
   jusqu'au cadre de l'octree autour d'un objet vu d'un seul côté), puis les petites composantes connexes et
   les arêtes non-manifold. Les zones sans données restent des trous. Fermeture optionnelle (`closed`) : les
   trous d'au plus `max_hole_edges` arêtes sont bouchés en éventail ; les plus grands (dessous de l'objet
   posé sur la table) restent ouverts, avec un avertissement : c'est le rôle de `complete` et des primitives.
   Avant le bouchage, l'orientation est corrigée : Poisson laisse quelques régions retournées. Les faces sont
   rendues cohérentes entre voisines, puis chaque composante est tournée vers l'extérieur d'après les
   normales du nuage (vote par face).
3. Attributs par sommet (plan §5.2) repris du point du nuage le plus proche : couleur, `source`, `confidence`,
   `n_views`, `tri_angle_deg`. Un sommet à plus de `max_dist_spacing` × l'espacement médian du nuage n'est
   pas mesuré (bouchage de trou par Poisson) : `source` = 1 (généré), `confidence` = 0.
"""

from __future__ import annotations

import time
from importlib.metadata import version
from typing import Any

import numpy as np
import open3d as o3d
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

from snap2cad.project import Project, source_hash
from snap2cad.project.ply import read_ply, write_ply

STEP = "mesh"
PARAMS: dict[str, Any] = {
    "depth": 10,  # profondeur de l'octree Poisson
    "closed": False,  # True : petits trous bouchés (sommets ajoutés `généré`)
    "max_hole_edges": 100,  # fermeture : trous de bord plus long laissés ouverts
    "density_quantile": 0.02,  # part des sommets de plus faible densité Poisson retirés
    "min_component": 0.02,  # composantes de moins de cette part des triangles de la plus grande : retirées
    "max_dist_spacing": 3.0,  # au-delà (× espacement médian du nuage) : sommet `généré`
}
ATTRS = ("red", "green", "blue", "source", "confidence", "n_views", "tri_angle_deg")


def nearest(points: np.ndarray, queries: np.ndarray, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Plus proches voisins dans `points` : (indices (Q, k), distances (Q, k))."""
    nns = o3d.core.nns.NearestNeighborSearch(o3d.core.Tensor(points, o3d.core.float64))
    nns.knn_index()
    idx, d2 = nns.knn_search(o3d.core.Tensor(queries, o3d.core.float64), k)
    return idx.numpy(), np.sqrt(d2.numpy())


def fill_holes(v: np.ndarray, f: np.ndarray, max_edges: int) -> tuple[np.ndarray, np.ndarray]:
    """Bouche chaque trou d'au plus `max_edges` arêtes par un éventail autour du barycentre de sa boucle.
    Éventail : correct pour un petit trou ; un grand trou non convexe donnerait des faces qui se croisent."""
    n = len(v)
    e = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2).astype(np.int64)
    s = np.sort(e, 1)
    _, inv, cnt = np.unique(s[:, 0] * n + s[:, 1], return_inverse=True, return_counts=True)
    bord = e[cnt[inv] == 1].tolist()  # arêtes d'un seul triangle, orientées comme lui
    adj: dict[int, list[int]] = {}
    for i, (a, b) in enumerate(bord):
        adj.setdefault(a, []).append(i)
        adj.setdefault(b, []).append(i)
    # Boucles parcourues sans exiger le sens (faces non orientables, rares) ; sinon dans le sens des faces.
    used = [False] * len(bord)
    loops: list[list[int]] = []
    for start in list(adj):
        verts, pos = [start], {start: 0}
        edges: list[int] = []
        while adj.get(verts[-1]):
            out = adj[verts[-1]]  # de préférence l'arête qui part du sommet : boucle dans le sens des faces
            i = out.pop(next((j for j, i in enumerate(out) if bord[i][0] == verts[-1] and not used[i]), -1))
            if used[i]:
                continue
            used[i] = True
            a, b = bord[i]
            y = b if a == verts[-1] else a
            if y in pos:  # boucle fermée, détachée : un sommet pincé donne deux boucles simples
                k = pos[y]
                loops.append(edges[k:] + [i])
                for x in verts[k + 1 :]:
                    del pos[x]
                del verts[k + 1 :], edges[k:]
            else:
                pos[y] = len(verts)
                verts.append(y)
                edges.append(i)
    loops = [lp for lp in loops if len(lp) <= max_edges]
    if not loops:
        return v, f
    centers = np.array([v[list({x for i in lp for x in bord[i]})].mean(0) for lp in loops])
    fan = [(bord[i][1], bord[i][0], n + k) for k, lp in enumerate(loops) for i in lp]
    return np.r_[v, centers], np.r_[f, np.array(fan)].astype(np.int32)


def orient(f: np.ndarray, v: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Faces `f` réorientées : cohérentes entre voisines (parcours en largeur du graphe des faces), puis chaque
    composante tournée vers `ref`, normales de référence par sommet (celles du nuage). Retourne aussi le masque
    des faces à garder : une région non orientable (cycle impair, que Poisson produit parfois) laisse des
    arêtes en conflit, dont les deux faces sont à retirer."""
    m = len(f)
    e = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2).astype(np.int64)
    s = np.sort(e, 1)
    o = np.argsort(s[:, 0] * len(v) + s[:, 1], kind="stable")
    k = (s[:, 0] * len(v) + s[:, 1])[o]
    a, b = o[:-1][k[1:] == k[:-1]], o[1:][k[1:] == k[:-1]]  # demi-arêtes d'une même arête
    fa, fb, opp = a // 3, b // 3, e[a, 0] == e[b, 0]  # même sens : orientations opposées
    n_comp, lab = connected_components(coo_matrix((np.ones(len(fa)), (fa, fb)), shape=(m, m)), directed=False)
    # Racine virtuelle m reliée à une face par composante : un seul parcours pour tout le mesh.
    first = np.unique(lab, return_index=True)[1]
    u = np.r_[fa, np.full(n_comp, m)]
    w = np.r_[fb, first]
    par = np.r_[opp, np.zeros(n_comp, bool)]
    order, pred = breadth_first_order(
        coo_matrix((np.ones(len(u)), (u, w)), shape=(m + 1, m + 1)), m, directed=False
    )
    # Parité de l'arête (parent, face), retrouvée par clé triée dans les deux sens.
    keys = np.r_[u * (m + 1) + w, w * (m + 1) + u]
    srt = np.argsort(keys)
    node = order[1:]
    q = pred[node].astype(np.int64) * (m + 1) + node  # pred en int32 : débordement au-delà de 46 k faces
    hit = srt[np.searchsorted(keys, q, sorter=srt)]
    assert (keys[hit] == q).all()
    acc = np.zeros(m + 1, bool)
    acc[node] = np.r_[par, par][hit]
    anc = np.full(m + 1, -1)
    anc[node] = pred[node]
    while (has := anc >= 0).any():  # sauts de pointeurs : parité cumulée jusqu'à la racine
        acc[has] ^= acc[anc[has]]
        anc[has] = anc[anc[has]]
    g = np.where(acc[:m, None], f[:, ::-1], f)
    nrm = np.cross(v[g[:, 1]] - v[g[:, 0]], v[g[:, 2]] - v[g[:, 0]])
    vote = np.bincount(lab, np.sign(np.sum(nrm * ref[g].sum(1), 1)), n_comp)
    keep = np.ones(m, bool)
    keep[np.r_[fa, fb][np.tile(opp ^ acc[fa] ^ acc[fb], 2)]] = False
    return np.where((vote < 0)[lab, None], g[:, ::-1], g).astype(np.int32), keep


def mesh_cloud(xyz: np.ndarray, normals: np.ndarray, p: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Poisson et nettoyage : (sommets (N, 3), triangles (M, 3))."""
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    pcd.normals = o3d.utility.Vector3dVector(normals)
    m, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=p["depth"])
    m.remove_vertices_by_mask(np.asarray(dens) < np.quantile(dens, p["density_quantile"]))
    cl, n_tri, _ = m.cluster_connected_triangles()
    cl, n_tri = np.asarray(cl), np.asarray(n_tri)
    if len(n_tri):
        m.remove_triangles_by_mask(n_tri[cl] < p["min_component"] * n_tri.max())
    # Le Poisson d'Open3D laisse quelques arêtes à plus de 2 triangles (≈ 200 sur 1 M) : inexportables.
    m.remove_non_manifold_edges()
    # Orientation avant le bouchage : un éventail suit le sens de ses voisines, qui doit déjà être cohérent.
    v = np.asarray(m.vertices)
    f, keep = orient(np.asarray(m.triangles, np.int32), v, normals[nearest(xyz, v)[0][:, 0]])
    m.triangles = o3d.utility.Vector3iVector(f)
    m.remove_triangles_by_mask(~keep)
    m.remove_unreferenced_vertices()
    v, f = np.asarray(m.vertices), np.asarray(m.triangles, np.int32)
    return fill_holes(v, f, p["max_hole_edges"]) if p["closed"] else (v, f)


def run(project: Project, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """`params` : surcharge de PARAMS."""
    root = project.root
    p = {**PARAMS, **(params or {})}
    versions = {"snap2cad": version("snap2cad"), "code": source_hash(__name__), "open3d": o3d.__version__}
    key = project.inputs_hash(["dense/fused.ply"], p, versions)
    if not project.needs_run(STEP, key):
        return project.data["steps"][STEP]

    t0 = time.perf_counter()
    pts = read_ply(root / "dense/fused.ply")
    xyz = np.c_[pts["x"], pts["y"], pts["z"]].astype(np.float64)
    if len(xyz) < 100:
        raise RuntimeError(f"Maillage : nuage dense trop petit ({len(xyz)} points)")
    verts, tris = mesh_cloud(xyz, np.c_[pts["nx"], pts["ny"], pts["nz"]].astype(np.float64), p)
    if not len(tris):
        raise RuntimeError("Maillage : aucune surface après nettoyage")

    spacing = float(np.median(nearest(xyz, xyz, 2)[1][:, 1]))
    idx, dist = nearest(xyz, verts)
    idx, dist = idx[:, 0], dist[:, 0]
    attrs = {a: pts[a][idx] for a in ATTRS}
    far = dist > p["max_dist_spacing"] * spacing
    attrs["source"] = np.where(far, 1, attrs["source"]).astype(np.uint8)
    attrs["confidence"] = np.where(far, 0, attrs["confidence"]).astype(np.float32)
    write_ply(root / "mesh.ply", verts, tris, **attrs)

    units = project.data["steps"].get("dense", {}).get("result", {}).get("units")
    tm = trimesh.Trimesh(verts, tris, process=False)
    watertight = bool(tm.is_watertight)
    checks = []
    if p["closed"] and not watertight:
        checks.append(
            {
                "level": "warning",
                "code": "mesh_open",
                "message": "Mesh non fermé : des trous trop grands pour être bouchés restent (zones non vues).",
            }
        )
    project.record(
        STEP,
        key,
        p,
        ["mesh.ply"],
        code_version=f"snap2cad {versions['snap2cad']} + Open3D {versions['open3d']}",
        device="CPU",
        duration_s=round(time.perf_counter() - t0, 2),
        result={
            "units": units,
            "n_vertices": len(verts),
            "n_triangles": len(tris),
            "watertight": watertight,
            "winding_consistent": bool(tm.is_winding_consistent),
            "cloud_spacing": round(spacing, 4),
            # Écart sommets → nuage, en unités du nuage (mm après `scale`).
            "dist_to_cloud": {
                q: round(float(np.percentile(dist, v)), 4) for q, v in (("p50", 50), ("p90", 90))
            },
            "generated_fraction": round(float(far.mean()), 4),
            "checks": checks,
        },
    )
    return project.data["steps"][STEP]
