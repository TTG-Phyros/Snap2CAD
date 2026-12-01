import numpy as np
import open3d as o3d
import pycolmap

from snap2cad.steps import coverage


def look_at(center, f=1000.0, size=1000):
    """Caméra sténopé en `center`, regard vers l'origine."""
    c = np.asarray(center, float)
    z = -c / np.linalg.norm(c)
    up = [0, 0, 1] if abs(z[2]) < 0.9 else [0, 1, 0]
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    cam = pycolmap.Camera(model="PINHOLE", width=size, height=size, params=[f, f, size / 2, size / 2])
    return {"name": "", "center": c, "cam_from_world": np.c_[R, -R @ c], "camera": cam}


def sphere(r=50.0):
    m = o3d.geometry.TriangleMesh.create_sphere(r, resolution=60)
    m.compute_triangle_normals()
    return m


def test_visibility_incidence_occlusion_and_image():
    cams = [look_at([0, 0, 300]), look_at([0, 0, 300], f=100.0, size=10)]  # 2e : champ étroit
    pts = np.array([[0, 0, 50.0], [0, 0, -50], [50, 0, 0], [0, 0, -50], [30, 0, 40]])
    nrm = np.array([[0, 0, 1.0], [0, 0, -1], [1, 0, 0], [0, 0, 1], [0.6, 0, 0.8]])
    vis = coverage.visibility(sphere(), pts, nrm, cams, None, 75.0, 0.1)
    # pôle nord vu ; pôle sud de dos ; équateur rasant (90°) ; pôle sud tourné vers la caméra mais caché par
    # la sphère ; (30, 0, 40) vu par la 1re caméra, hors du champ de la 2e.
    np.testing.assert_array_equal(vis[:, 0], [True, False, False, False, True])
    np.testing.assert_array_equal(vis[:, 1], [True, False, False, False, False])


def test_visibility_in_sparse_frame():
    """Caméras en repère `sparse/`, échantillons en repère monde (mm) : `sparse_from_world` fait le lien."""
    W = np.eye(4)
    W[:3, :3] *= 250.0  # monde = 250 × sparse, puis translation
    W[:3, 3] = [10, -20, 5]
    cam = look_at([0, 0, 1.2])  # repère sparse
    cam["center"] = W[:3, :3] @ cam["center"] + W[:3, 3]
    m = sphere(50.0).translate([10, -20, 5])
    pts, nrm = np.array([[10, -20, 55.0]]), np.array([[0, 0, 1.0]])
    assert coverage.visibility(m, pts, nrm, [cam], np.linalg.inv(W), 75.0, 0.1)[0, 0]


def test_max_tri_angle():
    pts = np.zeros((3, 3))
    centers = np.array([[100.0, 0, 0], [0, 100, 0], [-100, 0, 0]])
    vis = np.array([[1, 1, 0], [1, 1, 1], [1, 0, 0]], bool)
    np.testing.assert_allclose(coverage.max_tri_angle(pts, vis, centers), [90, 180, 0], atol=1e-4)


def test_coarse_mesh_closes_unseen_cap():
    """Calotte z > 30 absente du nuage : la membrane Poisson la referme, elle sera échantillonnée."""
    rng = np.random.default_rng(0)
    n = rng.normal(size=(20000, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    keep = n[:, 2] * 50 < 30
    m = coverage.coarse_mesh(50 * n[keep], n[keep], 6)
    z = np.asarray(m.sample_points_uniformly(5000).points)[:, 2]
    assert z.max() > 35


def test_footprint_fills_ring_on_table():
    """Anneau vu d'en haut (rayon 20 à 40 mm) : l'empreinte couvre le disque, trou central compris, à z = 0."""
    rng = np.random.default_rng(0)
    a, r = rng.uniform(0, 2 * np.pi, 40000), np.sqrt(rng.uniform(20**2, 40**2, 40000))
    xyz = np.c_[r * np.cos(a), r * np.sin(a), rng.uniform(0, 10, 40000)]
    base = coverage.footprint(xyz, 2.0)
    assert np.all(base[:, 2] == 0)
    rb = np.linalg.norm(base[:, :2], axis=1)
    assert rb.max() < 43 and rb.min() < 3  # pas au-delà de l'objet, trou central rempli
    assert abs(len(base) * 4.0 - np.pi * 40**2) / (np.pi * 40**2) < 0.1  # aire ≈ disque de 40 mm
