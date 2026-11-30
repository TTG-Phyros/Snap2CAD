import numpy as np
import pytest
import trimesh

from snap2cad.project import Project
from snap2cad.project.ply import read_faces, read_ply, write_ply
from snap2cad.steps import mesh

R = 20.0  # mm


def sphere_cloud(tmp_path, n=20000):
    """Sphère de rayon R sans sa calotte z > 0,8 R (trou), plus un petit amas parasite écarté."""
    rng = np.random.default_rng(0)
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    u = u[u[:, 2] < 0.8]
    blob = rng.normal(scale=0.5, size=(200, 3)) + [3 * R, 0, 0]
    xyz = np.r_[R * u, blob]
    nrm = np.r_[u, rng.normal(size=(200, 3))]
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    f = lambda a: a.astype(np.float32)
    write_ply(
        tmp_path / "dense/fused.ply",
        xyz,
        red=np.full(len(xyz), 200, np.uint8),
        green=np.zeros(len(xyz), np.uint8),
        blue=np.zeros(len(xyz), np.uint8),
        nx=f(nrm[:, 0]),
        ny=f(nrm[:, 1]),
        nz=f(nrm[:, 2]),
        source=np.zeros(len(xyz), np.uint8),
        confidence=f((xyz[:, 0] - xyz[:, 0].min()) / np.ptp(xyz[:, 0])),  # croît avec x : report vérifiable
        n_views=np.full(len(xyz), 4, np.uint8),
        tri_angle_deg=np.full(len(xyz), 30, np.float32),
    )
    return xyz


def test_ply_faces_round_trip(tmp_path):
    v = np.eye(3, dtype=np.float32)
    write_ply(tmp_path / "t.ply", v, np.array([[0, 1, 2]]), confidence=np.ones(3, np.float32))
    np.testing.assert_array_equal(read_faces(tmp_path / "t.ply"), [[0, 1, 2]])
    np.testing.assert_array_equal(read_ply(tmp_path / "t.ply")["confidence"], 1)
    assert len(trimesh.load(tmp_path / "t.ply").faces) == 1


@pytest.mark.parametrize("closed", [False, True])
def test_mesh_sphere(tmp_path, closed):
    (tmp_path / "dense").mkdir()
    xyz = sphere_cloud(tmp_path)
    params = {"depth": 7, "closed": closed, "max_hole_edges": 1000}
    r = mesh.run(Project(tmp_path), params)
    v = read_ply(tmp_path / "mesh.ply")
    pos = np.c_[v["x"], v["y"], v["z"]]
    tm = trimesh.load(tmp_path / "mesh.ply", process=False)
    assert len(tm.faces) == r["result"]["n_triangles"] and len(pos) == r["result"]["n_vertices"]

    assert np.linalg.norm(pos, axis=1).max() < 1.5 * R  # amas parasite retiré
    measured = v["source"] == 0
    np.testing.assert_allclose(np.median(np.linalg.norm(pos[measured], axis=1)), R, rtol=0.01)
    assert tm.is_watertight == r["result"]["watertight"] == closed
    assert not r["result"]["checks"]
    assert r["result"]["winding_consistent"]
    assert not (pos[:, 2] > 0.9 * R).any()  # calotte sans données : pas de membrane Poisson
    if closed:  # centre de l'éventail qui bouche la calotte
        assert v["source"][-1] == 1 and v["confidence"][-1] == 0
    # Attributs repris du point le plus proche : la confiance suit x comme dans le nuage.
    expected = (pos[measured, 0] - xyz[:, 0].min()) / np.ptp(xyz[:, 0])
    np.testing.assert_allclose(v["confidence"][measured], expected, atol=0.02)
    assert (v["red"] == 200).all() and (v["n_views"] == 4).all()

    assert mesh.run(Project(tmp_path), params) == r  # cache : pas de nouveau calcul


def test_mesh_big_hole_stays_open(tmp_path):
    (tmp_path / "dense").mkdir()
    sphere_cloud(tmp_path)
    r = mesh.run(Project(tmp_path), {"depth": 7, "closed": True, "max_hole_edges": 10})
    assert not r["result"]["watertight"]
    assert [c["code"] for c in r["result"]["checks"]] == ["mesh_open"]


def test_fill_holes_cube():
    tm = trimesh.creation.box()
    v, f = np.asarray(tm.vertices), np.asarray(tm.faces)
    v2, f2 = mesh.fill_holes(v, f[[0, 1, 2, 5, 7, 9, 10, 11]], 100)  # haut et bas ôtés : 2 trous
    assert len(v2) == len(v) + 2
    filled = trimesh.Trimesh(v2, f2, process=False)
    assert filled.is_watertight and filled.is_winding_consistent
    np.testing.assert_allclose(filled.volume, tm.volume)


def test_fill_holes_pinched_vertex():
    """Deux trous qui ne se touchent qu'en un sommet : deux éventails, sans arête à 4 triangles."""
    tm = trimesh.creation.icosphere(1)
    f = np.asarray(tm.faces)
    i = 0
    j = next(k for k, t in enumerate(f) if len(set(t) & set(f[i])) == 1)
    v2, f2 = mesh.fill_holes(np.asarray(tm.vertices), np.delete(f, [i, j], 0), 100)
    assert len(v2) == len(tm.vertices) + 2
    assert trimesh.Trimesh(v2, f2, process=False).is_watertight


def test_orient_flipped_faces_and_component():
    """Faces retournées au hasard sur une sphère, plus une seconde sphère entièrement retournée."""
    a = trimesh.creation.icosphere(2)
    b = trimesh.creation.icosphere(2).apply_translation([5, 0, 0])
    v = np.r_[a.vertices, b.vertices]
    f = np.r_[a.faces, b.faces[:, ::-1] + len(a.vertices)]
    flip = np.random.default_rng(0).random(len(f)) < 0.3
    f[flip] = f[flip][:, ::-1]
    ref = v - np.where(v[:, :1] > 2.5, [5, 0, 0], 0)  # normales sortantes de chaque sphère
    g, keep = mesh.orient(f, v, ref)
    assert keep.all()
    tm = trimesh.Trimesh(v, g, process=False)
    assert tm.is_winding_consistent
    np.testing.assert_allclose([s.volume for s in tm.split()], 2 * [a.volume])  # deux volumes positifs


def test_orient_moebius_drops_conflict():
    """Ruban de Möbius : non orientable, les faces de l'arête en conflit sont retirées, le reste est cohérent."""
    n = 12
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    w = np.r_[-1, 1][:, None]  # demi-largeur, avec un demi-tour sur le tour complet
    pts = np.stack(
        [(3 + w * np.cos(t / 2)) * np.cos(t), (3 + w * np.cos(t / 2)) * np.sin(t), w * np.sin(t / 2)], -1
    )
    v = pts.reshape(-1, 3)  # sommets i (bord -1) et n + i (bord +1)
    f = []
    for i in range(n):
        j = (i + 1) % n
        a, b = (n + j, j) if j == 0 else (j, n + j)  # recollement retourné à la fermeture
        f += [[i, a, n + i], [n + i, a, b]]
    f = np.array(f)
    g, keep = mesh.orient(f, v, np.zeros_like(v))
    assert 0 < (~keep).sum() <= 2
    assert trimesh.Trimesh(v, g[keep], process=False).is_winding_consistent
