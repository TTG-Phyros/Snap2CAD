import numpy as np
import pytest
import trimesh

from snap2cad.geometry import primitives
from snap2cad.steps import mesh

P = {**mesh.PARAMS}


def holed(tm, hole, bulge=1.0, n=60000, seed=0):
    """Mesh dense `tm`, nuage orienté échantillonné hors de `hole(points)`. Les sommets sans données sont
    décalés de `bulge` le long de leur normale (membrane Poisson). Retourne (v, f, far, xyz, nrm, spacing, v0)."""
    pts, fi = trimesh.sample.sample_surface_even(tm, n, seed=seed)
    keep = ~hole(pts)
    xyz, nrm = pts[keep], tm.face_normals[fi[keep]]
    spacing = float(np.median(mesh.nearest(xyz, xyz, 2)[1][:, 1]))
    v0 = np.asarray(tm.vertices)
    far = mesh.nearest(xyz, v0)[1][:, 0] > P["max_dist_spacing"] * spacing
    v = v0 + bulge * far[:, None] * tm.vertex_normals
    return v, np.asarray(tm.faces), far, xyz, nrm, spacing, v0


def fine(tm, edge):
    v, f = trimesh.remesh.subdivide_to_size(tm.vertices, tm.faces, edge)
    return trimesh.Trimesh(v, f)


def test_ransac_plane_and_cylinder():
    rng = np.random.default_rng(1)
    t = rng.uniform(0, 2 * np.pi, 500)
    z = rng.uniform(-5, 5, 500)
    x = np.c_[3 * np.cos(t), 3 * np.sin(t), z] + rng.normal(scale=0.01, size=(500, 3))
    n = np.c_[np.cos(t), np.sin(t), np.zeros(500)]
    cyl, m = primitives.ransac("cylinder", x, n, 0.05)
    assert m.mean() > 0.95 and abs(cyl["radius"] - 3) < 0.01 and abs(abs(cyl["axis"][2]) - 1) < 1e-3
    pl, m = primitives.ransac("plane", x, n, 0.05)
    assert m.mean() < 0.2  # un cylindre n'est pas un plan
    flat = np.c_[x[:, :2], np.zeros(500)]
    pl, m = primitives.ransac("plane", flat, np.tile([0, 0, 1.0], (500, 1)), 0.05)
    assert m.all() and abs(abs(pl["normal"][2]) - 1) < 1e-6
    np.testing.assert_allclose(primitives.project(cyl, np.array([[6.0, 0, 1]])), [[3, 0, 1]], atol=0.02)


def test_box_face_hole_snaps_back_to_plane():
    tm = fine(trimesh.creation.box((40, 30, 20)), 0.5)
    v, f, far, xyz, nrm, spacing, v0 = holed(tm, lambda q: (q[:, 2] > 9.9) & (np.hypot(q[:, 0], q[:, 1]) < 6))
    assert far.sum() > 100
    v2, fitted, prims = mesh.fit_primitives(v, f, far, xyz, nrm, spacing, P)
    assert fitted[far].mean() > 0.95 and not fitted[~far].any()
    assert [p["kind"] for p in prims] == ["plane"] and prims[0]["sigma"] < 0.01
    np.testing.assert_allclose(v2[fitted], v0[fitted], atol=1e-3)  # membrane ramenée sur la face


def test_box_edge_hole_two_planes():
    """Trou à cheval sur une arête : deux plans, chaque sommet sur sa face, sans extrapolation."""
    tm = fine(trimesh.creation.box((40, 30, 20)), 0.5)
    v, f, far, xyz, nrm, spacing, v0 = holed(
        tm, lambda q: (q[:, 2] > 4) & (q[:, 0] > 14) & (np.abs(q[:, 1]) < 6), bulge=0.5
    )
    v2, fitted, prims = mesh.fit_primitives(v, f, far, xyz, nrm, spacing, P)
    assert sorted(p["kind"] for p in prims) == ["plane", "plane"]
    assert fitted[far].mean() > 0.7  # près de l'arête, sommets mal cernés : laissés `généré`
    assert np.abs(v2[fitted] - v0[fitted]).max() < 0.05


def test_cylinder_wall_hole():
    tm = fine(trimesh.creation.cylinder(radius=15, height=40, sections=256), 0.5)
    v, f, far, xyz, nrm, spacing, _ = holed(
        tm, lambda q: (np.abs(q[:, 2]) < 6) & (q[:, 0] > 10) & (np.abs(q[:, 1]) < 6), bulge=0.8
    )
    v2, fitted, prims = mesh.fit_primitives(v, f, far, xyz, nrm, spacing, P)
    assert [p["kind"] for p in prims] == ["cylinder"] and abs(prims[0]["radius"] - 15) < 0.05
    assert fitted[far].mean() > 0.95
    np.testing.assert_allclose(np.hypot(v2[fitted, 0], v2[fitted, 1]), 15, atol=0.05)


def test_sphere_hole_not_filled_wrongly():
    """Forme libre : un sommet comblé reste sur la vraie surface, à la tolérance d'ajustement près ; le fond du
    trou, loin des données, n'est pas extrapolé."""
    tm = trimesh.creation.icosphere(6, radius=20)
    v, f, far, xyz, nrm, spacing, v0 = holed(tm, lambda q: q[:, 2] > 16, bulge=1.0)
    v2, fitted, _ = mesh.fit_primitives(v, f, far, xyz, nrm, spacing, P)
    err = np.abs(np.linalg.norm(v2[fitted], axis=1) - 20)
    assert fitted.sum() < 0.5 * far.sum() and (err < P["fit_tol_spacing"] * spacing).all()
    assert not fitted[v0[:, 2] > 19].any()


@pytest.mark.parametrize("fit", [False, True])
def test_mesh_reports_primitives(tmp_path, fit):
    from test_mesh import sphere_cloud

    from snap2cad.project import Project
    from snap2cad.project.ply import read_ply

    (tmp_path / "dense").mkdir()
    sphere_cloud(tmp_path)
    r = mesh.run(Project(tmp_path), {"depth": 7, "fit_primitives": fit})["result"]
    src = read_ply(tmp_path / "mesh.ply")["source"]
    assert r["fitted_fraction"] == pytest.approx((src == 2).mean(), abs=1e-4)
    assert r["generated_fraction"] == pytest.approx((src == 1).mean(), abs=1e-4)
    assert (r["fitted_fraction"] > 0) == fit == bool(r["primitives"])
