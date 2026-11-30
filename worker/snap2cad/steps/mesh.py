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
4. Primitives (`fit_primitives`, #53) : chaque zone connexe de sommets `généré` (grande face noire sans texture,
   où PatchMatch ne trouve rien) est bordée de points mesurés. Plans et cylindres y sont ajustés par RANSAC ; les
   sommets de la zone proches d'une primitive y sont projetés et deviennent `source` = 2 (mesuré-ajusté, sous-type
   de mesuré). σ dédié : écart quadratique moyen des points d'appui à la primitive, par primitive dans le résultat.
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

from snap2cad.geometry import primitives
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
    # Primitives sur les zones `généré` (longueurs en espacements médians du nuage) :
    "fit_primitives": False,  # désactivé tant que le gain n'est pas mesuré sur grandes faces (#53, bloqué par #130)
    "min_region": 50,  # zones de moins de sommets : laissées `généré`
    "support_k": 8,  # points d'appui : les k plus proches du nuage pour chaque sommet de la zone
    "max_primitives": 3,  # par zone (un trou peut couvrir plusieurs faces)
    "min_support": 30,  # inliers minimum d'une primitive
    "min_coverage": 0.8,  # part des points d'appui expliquée par les primitives de la zone, sinon forme libre
    "fit_tol_spacing": 2.0,  # tolérance RANSAC
    "max_offset_spacing": 15.0,  # sommet plus loin de la primitive : laissé `généré`
    "max_radius_spacing": 2000.0,  # cylindre de rayon plus grand : écarté (c'est un plan)
    "max_gap_spacing": 10.0,  # cylindre : vide angulaire maximal entre inliers (longueur d'arc), hors grand vide
    "max_open_deg": 150.0,  # secteur sans point d'appui maximal vu d'un sommet comblé (180 : enveloppe)
    "max_ring_points": 500,  # points d'appui tirés par primitive pour ce test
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


def ok_arc(prim: dict[str, Any], x: np.ndarray, spacing: float, p: dict[str, Any]) -> bool:
    """Cylindre plausible : rayon borné (sinon c'est un plan) et inliers sans vide angulaire hors du grand vide
    (un cylindre tangent à deux faces d'une arête n'a d'inliers que sur deux bandes)."""
    if prim["radius"] >= p["max_radius_spacing"] * spacing:
        return False
    gaps = primitives.arc_gaps(prim, x)[1]
    return len(gaps) < 2 or gaps[1] * prim["radius"] <= p["max_gap_spacing"] * spacing


def fit_primitives(
    v: np.ndarray,
    f: np.ndarray,
    far: np.ndarray,
    xyz: np.ndarray,
    nrm: np.ndarray,
    spacing: float,
    p: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Zones de sommets `far` : primitives ajustées sur les points du nuage qui les bordent, sommets projetés.
    Retourne (sommets, masque des sommets ajustés, primitives retenues avec leur σ)."""
    v, fitted, out = v.copy(), np.zeros(len(v), bool), []
    e = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    e = e[far[e[:, 0]] & far[e[:, 1]]]
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v),) * 2))
    tol, max_off = p["fit_tol_spacing"] * spacing, p["max_offset_spacing"] * spacing
    rng = np.random.default_rng(0)
    regions = np.unique(lab[far], return_counts=True)
    for r in regions[0][regions[1] >= p["min_region"]]:
        idx = np.flatnonzero(far & (lab == r))
        nb = nearest(xyz, v[idx], p["support_k"])[0]
        sup = np.unique(nb)
        left, prims = np.ones(len(sup), bool), []
        owner = np.full(len(sup), -1)  # primitive de chaque point d'appui
        for _ in range(p["max_primitives"]):
            cands = [
                primitives.ransac(k, xyz[sup[left]], nrm[sup[left]], tol, rng=rng)
                for k in ("plane", "cylinder")
            ]
            cands = [
                (pr, m)
                for pr, m in cands
                if pr is not None
                and m.sum() >= p["min_support"]
                and (pr["kind"] == "plane" or ok_arc(pr, xyz[sup[left][m]], spacing, p))
            ]
            if not cands:
                break
            # Un plan est un cylindre de rayon infini : le cylindre doit faire nettement mieux.
            pr, m = max(cands, key=lambda c: c[1].sum() * (1.0 if c[0]["kind"] == "plane" else 1 / 1.1))
            pts = sup[left][m]
            sigma = float(np.sqrt(np.mean(primitives.distance(pr, xyz[pts]) ** 2)))
            owner[np.flatnonzero(left)[m]] = len(prims)
            start = primitives.arc_gaps(pr, xyz[pts])[0] if pr["kind"] == "cylinder" else 0.0
            ring = (
                pts
                if len(pts) <= p["max_ring_points"]
                else rng.choice(pts, p["max_ring_points"], replace=False)
            )
            prims.append((pr, sigma, len(pts), primitives.uv(pr, xyz[ring], start), start))
            left[np.flatnonzero(left)[m]] = False
        # Forme libre (sphère, poignée) : des primitives s'y ajustent par morceaux sans tout expliquer.
        if not prims or (~left).mean() < p["min_coverage"]:
            continue
        # Chaque sommet suit la primitive qui porte la majorité de ses points d'appui : pas d'extrapolation
        # d'une face sur sa voisine.
        votes = owner[np.searchsorted(sup, nb)]
        counts = np.stack([(votes == j).sum(1) for j in range(len(prims))])
        best = counts.argmax(0)
        dist = np.abs(np.stack([primitives.distance(pr, v[idx]) for pr, *_ in prims]))
        ok = (2 * counts.max(0) > nb.shape[1]) & (dist[best, np.arange(len(idx))] <= max_off)
        for j, (pr, sigma, n_sup, ring, start) in enumerate(prims):
            sel = idx[ok & (best == j)]
            # Interpolation seulement : les points d'appui de sa primitive doivent cerner le sommet.
            if len(sel):
                sel = sel[primitives.enclosed(primitives.uv(pr, v[sel], start), ring, p["max_open_deg"])]
            if not len(sel):
                continue
            v[sel] = primitives.project(pr, v[sel])
            fitted[sel] = True
            out.append(
                {
                    **{k: np.round(x, 6).tolist() if isinstance(x, np.ndarray) else x for k, x in pr.items()},
                    "sigma": round(sigma, 4),  # σ dédié (unités du nuage)
                    "n_support": n_sup,
                    "n_vertices": len(sel),
                }
            )
    return v, fitted, out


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
    fitted, prims = np.zeros(len(verts), bool), []
    if p["fit_primitives"]:
        nrm = np.c_[pts["nx"], pts["ny"], pts["nz"]].astype(np.float64)
        verts, fitted, prims = fit_primitives(verts, tris, far, xyz, nrm, spacing, p)
        attrs["source"][fitted] = 2  # mesuré-ajusté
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
            "generated_fraction": round(float((far & ~fitted).mean()), 4),
            "fitted_fraction": round(float(fitted.mean()), 4),  # sommets mesuré-ajusté (primitives)
            "primitives": prims,
            "checks": checks,
        },
    )
    return project.data["steps"][STEP]
