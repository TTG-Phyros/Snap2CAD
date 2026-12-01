import json
import os
from pathlib import Path

import numpy as np
import pycolmap
import pytest

from snap2cad.project import Project
from snap2cad.project.ply import read_ply, write_ply
from snap2cad.steps import dense

ROOT = Path(__file__).resolve().parents[2]


def test_ply_round_trip(tmp_path):
    xyz = np.random.default_rng(0).normal(size=(5, 3)).astype(np.float32)
    write_ply(
        tmp_path / "a.ply",
        xyz,
        red=np.arange(5, dtype=np.uint8),
        confidence=np.linspace(0, 1, 5, dtype=np.float32),
    )
    v = read_ply(tmp_path / "a.ply")
    np.testing.assert_array_equal(np.c_[v["x"], v["y"], v["z"]], xyz)
    np.testing.assert_array_equal(v["red"], np.arange(5))
    np.testing.assert_allclose(v["confidence"], np.linspace(0, 1, 5), rtol=1e-6)


def test_mask_crop_follows_distortion():
    w, h = 600, 400
    cam = pycolmap.Camera(model="SIMPLE_RADIAL", width=w, height=h, params=[500.0, w / 2, h / 2, 0.1])
    und = pycolmap.Camera(model="PINHOLE", width=w, height=h, params=[500.0, 500.0, w / 2, h / 2])
    mask = np.zeros((h, w), bool)
    mask[300:350, 450:550] = True  # coin de l'image : la distorsion y déplace le masque de plusieurs pixels
    (x0, y0, x1, y1), m = dense.mask_crop(mask, cam, und, margin=0.1)
    assert m.shape == (y1 - y0, x1 - x0)
    # Centre du masque non distordu = centre d'origine passé par `undistort` (à 1 px près).
    c = np.argwhere(m).mean(0)[::-1] + [x0, y0] + 0.5
    xy = np.asarray(cam.cam_from_img(np.array([[500.0, 325.0]])))[0] * 500 + [w / 2, h / 2]
    np.testing.assert_allclose(c, xy, atol=1.0)
    assert abs(m.sum() / mask.sum() - 1) < 0.2  # aire conservée (k1 = 0,1 l'agrandit un peu)
    assert not m[0].any() and not m[:, 0].any()  # marge autour du masque


def test_mask_crop_identity_without_distortion():
    cam = pycolmap.Camera(model="SIMPLE_RADIAL", width=200, height=100, params=[100.0, 100, 50, 0.0])
    und = pycolmap.Camera(model="PINHOLE", width=200, height=100, params=[100.0, 100, 100, 50])
    mask = np.zeros((100, 200), bool)
    mask[40:60, 10:30] = True
    (x0, y0, x1, y1), m = dense.mask_crop(mask, cam, und, margin=0.5)
    assert (x0, y0, x1, y1) == (0, 30, 40, 70)  # bord gauche de l'image : marge rognée
    np.testing.assert_array_equal(m, mask[y0:y1, x0:x1])


def test_sources_rank_by_shared_points():
    tracks = [{1, 2}] * 5 + [{1, 3}] * 2 + [{2, 3, 4}] * 3 + [{1, 9}] * 10  # vue 9 écartée
    axes = dict.fromkeys([1, 2, 3, 4], np.array([0.0, 0, 1]))
    src, by_pose = dense.sources(tracks, [1, 2, 3, 4], n=2, axes=axes)
    assert src == {1: [2, 3], 2: [1, 3], 3: [2, 4], 4: [2, 3]}  # égalité : ordre de `ids`
    assert by_pose == []


def test_sources_by_pose_without_shared_points():
    """#130 : une vue sans point commun prend les vues d'axe le plus proche, jamais une liste vide."""
    deg = lambda a: np.array([np.sin(np.radians(a)), 0, np.cos(np.radians(a))])
    axes = {1: deg(0), 2: deg(20), 3: deg(90), 4: deg(-30)}
    src, by_pose = dense.sources([{1, 2}] * 3 + [{2, 3}], [1, 2, 3, 4], n=2, axes=axes)
    assert by_pose == [4]
    assert src[4] == [1, 2]  # 30° puis 50°, la vue 3 (120°) écartée
    assert src[1] == [2] and all(src.values())


def test_read_vis(tmp_path):
    f = tmp_path / "fused.ply.vis"
    with open(f, "wb") as fh:
        np.array([2], np.uint64).tofile(fh)
        np.array([2, 0, 3, 3, 1, 2, 4], np.uint32).tofile(fh)
    vis = dense.read_vis(f)
    assert [v.tolist() for v in vis] == [[0, 3], [1, 2, 4]]


def test_tri_angle_and_confidence():
    centers = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [1.0, 1.0, 0]])
    xyz = np.zeros((3, 3))
    vis = [np.array([0, 1]), np.array([3]), np.array([0, 3, 2])]
    tri = dense.tri_angle_deg(xyz, vis, centers, chunk=2)  # deux lots, de largeurs différentes
    np.testing.assert_allclose(tri, [90, 0, 90], atol=1e-4)
    np.testing.assert_allclose(
        dense.confidence(np.array([1, 3, 6]), np.array([30.0, 15, 7.5])), [1 / 3, 1, 0.5]
    )


SYNTH = ROOT / "datasets/_eval/synth_Pony_C_Clamp_1440__base.s2c"


@pytest.mark.gpu
@pytest.mark.skipif(not SYNTH.is_dir(), reason="jeu synthétique absent")
def test_dense_synth_points_on_object():
    """Bout en bout (l'étape contrôle elle-même l'ordre des vues de `fused.ply.vis`) : nuage en mm, sur l'objet
    (au-dessus de la table, près de l'origine du repère monde) et aux attributs du plan §5.2."""
    os.environ.setdefault("SNAP2CAD_MODELS", str(ROOT / "models"))
    r = dense.run(Project(SYNTH))
    assert r["result"]["units"] == "mm" and r["result"]["n_points"] > 10_000
    v = read_ply(SYNTH / "dense/fused.ply")
    assert {"source", "confidence", "n_views", "tri_angle_deg", "nx"} <= set(v.dtype.names)
    assert (v["n_views"] >= 2).all() and np.median(v["tri_angle_deg"]) > 5
    gt = json.loads(
        (SYNTH.parents[1] / "synth" / SYNTH.name[len("synth_") : -4] / "scene.json").read_text("utf-8")
    )
    assert np.percentile(v["z"], 5) > -2.0  # table à z = 0 : masques objet seulement
    assert np.percentile(np.hypot(v["x"], v["y"]), 95) < 2 * max(gt["object"]["overall_mm"])
