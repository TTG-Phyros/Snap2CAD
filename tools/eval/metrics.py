"""Métriques du plan §9.4 : erreur de rotation des poses (alignement avec échelle), erreur de forme d'un nuage."""

from __future__ import annotations

import numpy as np


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Similitude (s, R, t) minimisant Σ‖dst − (s·R·src + t)‖² (Umeyama 1991)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, d, vt = np.linalg.svd(b.T @ a / len(src))
    e = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    R = u @ e @ vt
    s = float(np.trace(np.diag(d) @ e) / (a**2).sum(1).mean())
    return s, R, md - s * R @ ms


def rigid(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Déplacement (R, t) d'Umeyama sans échelle : garde l'erreur d'échelle de `src` (mesure des cotes)."""
    _, R, _ = umeyama(src, dst)
    return R, dst.mean(0) - R @ src.mean(0)


def camera_centers(extrinsic: np.ndarray) -> np.ndarray:
    R, t = extrinsic[:, :3, :3], extrinsic[:, :3, 3]
    return -np.einsum("nji,nj->ni", R, t)


def pose_errors(est: np.ndarray, gt: np.ndarray) -> dict[str, np.ndarray]:
    """`est`, `gt` : (N, 3, 4) monde → caméra (OpenCV). Alignement par les centres des caméras.

    Retourne l'erreur de rotation (degrés) et de position (unités de `gt`) par vue.
    """
    s, Ra, ta = umeyama(camera_centers(est), camera_centers(gt))
    R_al = est[:, :3, :3] @ Ra.T  # rotation monde gt → caméra estimée
    cos = (np.einsum("nij,nij->n", R_al, gt[:, :3, :3]) - 1) / 2  # trace(R_al·R_gtᵀ)
    rot = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    centers = s * camera_centers(est) @ Ra.T + ta
    return {"rotation_deg": rot, "center": np.linalg.norm(centers - camera_centers(gt), axis=1)}


# --- Erreur de forme d'un nuage dense (plan §9.4, #56) ---


def reduce_points(pts: np.ndarray, dst: float, seed: int = 0) -> np.ndarray:
    """Sous-échantillonnage du code officiel DTU (`reducePts_haa.m`) : dans un ordre aléatoire, chaque point
    encore gardé écarte ses voisins à moins de `dst`."""
    from scipy.spatial import cKDTree

    keep = np.ones(len(pts), bool)
    order = np.random.default_rng(seed).permutation(len(pts))
    for i, nb in zip(order, cKDTree(pts).query_ball_point(pts[order], dst, workers=-1), strict=True):
        if keep[i]:
            keep[nb] = False
            keep[i] = True
    return pts[keep]


def dtu_scores(
    pred: np.ndarray,
    stl: np.ndarray,
    obs_mask: np.ndarray,
    bb: np.ndarray,
    res: float,
    plane: np.ndarray,
    dst: float = 0.2,
    max_dist: float = 20.0,
) -> dict[str, float]:
    """Précision et complétude DTU en mm (`PointCompareMain.m` + `ComputeStat_web.m`).

    Précision : distance nuage → vérité terrain des points dans `obs_mask` ; complétude : distance vérité
    terrain → nuage des points au-dessus du plan du sol ; distances ≥ `max_dist` écartées des deux côtés.
    """
    from scipy.spatial import cKDTree

    q = reduce_points(pred, dst)
    d_data = cKDTree(stl).query(q, distance_upper_bound=60.0, workers=-1)[0]
    d_stl = cKDTree(q).query(stl, distance_upper_bound=60.0, workers=-1)[0]
    v = np.round((q - bb[0]) / res).astype(int)  # MATLAB : +1 puis indices à partir de 1
    inb = np.all((v >= 0) & (v < obs_mask.shape), axis=1)
    in_mask = np.zeros(len(q), bool)
    in_mask[inb] = obs_mask[tuple(v[inb].T)] > 0
    acc = d_data[in_mask]
    acc = acc[acc < max_dist]
    comp = d_stl[stl @ plane[:3] + plane[3] > 0]
    comp = comp[comp < max_dist]
    out = {
        "accuracy_mm": float(acc.mean()) if len(acc) else None,
        "completeness_mm": float(comp.mean()) if len(comp) else None,
        "accuracy_median_mm": float(np.median(acc)) if len(acc) else None,
        "completeness_median_mm": float(np.median(comp)) if len(comp) else None,
        "n_pred_reduced": len(q),
        "n_pred_in_mask": len(acc),
    }
    out["overall_mm"] = (
        (out["accuracy_mm"] + out["completeness_mm"]) / 2
        if None not in (out["accuracy_mm"], out["completeness_mm"])
        else None
    )
    return out


def visible(pts: np.ndarray, vis: dict) -> np.ndarray:
    """Points dans le volume de visibilité MobileBrick (`visibility_mask.npy`, même unité que `pts`) : voxel le
    plus proche, comme `grid_sample(mode="nearest", align_corners=True)` du script officiel."""
    v = np.round((pts - vis["min_pts"]) / vis["voxel_size"]).astype(int)
    vol = np.asarray(vis["mask"]).reshape(vis["resolutions"])
    inb = np.all((v >= 0) & (v < vol.shape), axis=1)
    out = np.zeros(len(pts), bool)
    out[inb] = vol[tuple(v[inb].T)]
    return out


def fscores(pred: np.ndarray, gt: np.ndarray, thresholds: tuple[float, ...]) -> dict[str, float]:
    """Précision, rappel, F1 par seuil et chanfrein (somme des deux moyennes), protocole MobileBrick."""
    from scipy.spatial import cKDTree

    d_p = cKDTree(gt).query(pred, workers=-1)[0]
    d_g = cKDTree(pred).query(gt, workers=-1)[0]
    out = {"chamfer": float(d_p.mean() + d_g.mean())}
    for t in thresholds:
        p, r = float(np.mean(d_p < t)), float(np.mean(d_g < t))
        out[f"{t:g}"] = {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}
    return out
