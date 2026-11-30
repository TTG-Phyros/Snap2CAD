"""Plans et cylindres ajustés par RANSAC sur un nuage orienté, puis par moindres carrés sur les inliers.

Primitive : `{"kind": "plane", "normal": n, "d": d}` (n·x + d = 0) ou
`{"kind": "cylinder", "axis": a, "center": c, "radius": r}` (axe passant par c, de direction a unitaire).
"""

from __future__ import annotations

from typing import Any

import numpy as np

Primitive = dict[str, Any]


def distance(prim: Primitive, x: np.ndarray) -> np.ndarray:
    """Distance signée (positive du côté de la normale du plan, hors du cylindre)."""
    if prim["kind"] == "plane":
        return x @ prim["normal"] + prim["d"]
    r = x - prim["center"]
    return np.linalg.norm(r - np.outer(r @ prim["axis"], prim["axis"]), axis=1) - prim["radius"]


def normal_at(prim: Primitive, x: np.ndarray) -> np.ndarray:
    if prim["kind"] == "plane":
        return np.broadcast_to(prim["normal"], x.shape)
    r = x - prim["center"]
    r = r - np.outer(r @ prim["axis"], prim["axis"])
    return r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)


def project(prim: Primitive, x: np.ndarray) -> np.ndarray:
    return x - distance(prim, x)[:, None] * normal_at(prim, x)


def fit_plane(x: np.ndarray) -> Primitive:
    c = x.mean(0)
    n = np.linalg.svd(x - c, full_matrices=False)[2][-1]
    return {"kind": "plane", "normal": n, "d": -float(n @ c)}


def fit_cylinder(x: np.ndarray, nrm: np.ndarray) -> Primitive | None:
    """Axe : direction la plus orthogonale aux normales ; section : cercle algébrique (Kåsa) dans le plan
    orthogonal à l'axe."""
    a = np.linalg.svd(nrm, full_matrices=False)[2][-1]
    u = np.linalg.svd(np.eye(3) - np.outer(a, a))[0][:, :2]  # base du plan orthogonal à l'axe
    p = x @ u
    A = np.c_[2 * p, np.ones(len(p))]
    sol, *_ = np.linalg.lstsq(A, (p**2).sum(1), rcond=None)
    r2 = sol[2] + sol[:2] @ sol[:2]
    if not np.isfinite(r2) or r2 <= 0:
        return None
    return {"kind": "cylinder", "axis": a, "center": u @ sol[:2], "radius": float(np.sqrt(r2))}


def _minimal(kind: str, x: np.ndarray, nrm: np.ndarray) -> Primitive | None:
    if kind == "plane":  # 3 points
        n = np.cross(x[1] - x[0], x[2] - x[0])
        if (k := np.linalg.norm(n)) < 1e-12:
            return None
        n /= k
        return {"kind": "plane", "normal": n, "d": -float(n @ x[0])}
    # 2 points orientés : axe ⟂ aux deux normales, centre à l'intersection des droites normales projetées.
    a = np.cross(nrm[0], nrm[1])
    if (k := np.linalg.norm(a)) < 1e-6:
        return None
    a /= k
    P = np.eye(3) - np.outer(a, a)
    p0, p1, n0, n1 = P @ x[0], P @ x[1], P @ nrm[0], P @ nrm[1]
    t, *_ = np.linalg.lstsq(np.c_[n0, -n1], p1 - p0, rcond=None)  # p0 + t0 n0 = p1 + t1 n1
    c = p0 + t[0] * n0
    r = 0.5 * (np.linalg.norm(p0 - c) + np.linalg.norm(p1 - c))
    return {"kind": "cylinder", "axis": a, "center": c, "radius": float(r)}


def ransac(
    kind: str,
    x: np.ndarray,
    nrm: np.ndarray,
    tol: float,
    max_angle_deg: float = 30.0,
    iters: int = 300,
    rng: np.random.Generator | None = None,
) -> tuple[Primitive | None, np.ndarray]:
    """Meilleure primitive `kind` : inliers à moins de `tol` et dont la normale s'écarte de moins de
    `max_angle_deg` (au signe près) de celle de la primitive. Retourne (primitive, masque des inliers)."""
    rng = rng or np.random.default_rng(0)
    cos = np.cos(np.radians(max_angle_deg))
    k = 3 if kind == "plane" else 2
    best: tuple[Primitive | None, np.ndarray] = (None, np.zeros(len(x), bool))
    if len(x) < k + 1:
        return best

    def inliers(prim: Primitive) -> np.ndarray:
        return (np.abs(distance(prim, x)) < tol) & (np.abs((normal_at(prim, x) * nrm).sum(1)) > cos)

    for _ in range(iters):
        i = rng.choice(len(x), k, replace=False)
        prim = _minimal(kind, x[i], nrm[i])
        if prim is not None and (m := inliers(prim)).sum() > best[1].sum():
            best = (prim, m)
    prim, m = best
    for _ in range(2):  # moindres carrés sur les inliers, puis inliers recalculés
        if prim is None or m.sum() < k + 1:
            break
        prim = fit_plane(x[m]) if kind == "plane" else fit_cylinder(x[m], nrm[m])
        if prim is None:
            break
        m = inliers(prim)
    return (prim, m) if prim is not None else best


def _basis(n: np.ndarray) -> np.ndarray:
    """Deux vecteurs (3, 2) orthonormés, orthogonaux à `n`."""
    return np.linalg.svd(np.eye(3) - np.outer(n, n))[0][:, :2]


def arc_gaps(prim: Primitive, x: np.ndarray) -> tuple[float, np.ndarray]:
    """Cylindre : angle de départ de l'arc occupé par `x` (après le plus grand vide) et écarts angulaires
    entre points voisins, du plus grand au plus petit."""
    u = _basis(prim["axis"])
    r = x - prim["center"]
    t = np.sort(np.arctan2(r @ u[:, 1], r @ u[:, 0]))
    g = np.diff(np.r_[t, t[0] + 2 * np.pi])
    k = int(g.argmax())
    return float(t[(k + 1) % len(t)]), np.sort(g)[::-1]


def uv(prim: Primitive, x: np.ndarray, start: float = 0.0) -> np.ndarray:
    """Coordonnées 2D sur la primitive (plan : dans le plan ; cylindre : (r·θ depuis `start`, z)), en longueur."""
    if prim["kind"] == "plane":
        return x @ _basis(prim["normal"])
    u = _basis(prim["axis"])
    r = x - prim["center"]
    th = (np.arctan2(r @ u[:, 1], r @ u[:, 0]) - start) % (2 * np.pi)
    return np.c_[prim["radius"] * th, r @ prim["axis"]]


def enclosed(q: np.ndarray, pts: np.ndarray, max_gap_deg: float, chunk: int = 2048) -> np.ndarray:
    """Points 2D `q` entourés par `pts` : vus depuis q, les points ne laissent pas de secteur vide de plus de
    `max_gap_deg` (180° : enveloppe convexe ; moins : q doit être cerné, pas seulement sous une corde)."""
    out = np.zeros(len(q), bool)
    for s in range(0, len(q), chunk):
        d = pts[None] - q[s : s + chunk, None]
        a = np.sort(np.arctan2(d[..., 1], d[..., 0]), 1)
        gaps = np.diff(np.c_[a, a[:, :1] + 2 * np.pi], axis=1)
        out[s : s + chunk] = gaps.max(1) <= np.radians(max_gap_deg)
    return out
