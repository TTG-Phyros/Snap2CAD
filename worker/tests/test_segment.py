import json
import os
from types import SimpleNamespace

import numpy as np
import pycolmap
import pytest
import torch
from PIL import Image

from snap2cad import device
from snap2cad.project import Project
from snap2cad.steps import segment

INFO = device.DeviceInfo(torch.device("cpu"), torch.float32, "fake", 6.0, "degraded")


class FakePredictor:
    """Objet = moitié haute de chaque photo, référence jamais trouvée ; masques en 30×40 (≠ photos)."""

    image_size = 1024

    def __init__(self):
        self.clicks = []

    def init_state(self, path, **_):
        self.n = len(os.listdir(path))
        return {}

    def reset_state(self, state):
        self.clicks = []

    def add_new_points_or_box(
        self, state, i, obj_id, points=None, labels=None, box=None, normalize_coords=True
    ):
        assert not normalize_coords
        if box is not None:
            self.clicks.append((i, obj_id, "box", box.tolist()))
        else:
            self.clicks.append((i, obj_id, points.tolist(), labels.tolist()))

    def propagate_in_video(self, state, start_frame_idx, reverse):
        for i in range(start_frame_idx, -1, -1) if reverse else range(start_frame_idx, self.n):
            logits = torch.full((2, 1, 30, 40), -1.0)
            logits[0, :, :15] = 1.0
            yield i, [1, 2], logits


def make_project(root):
    (root / "images").mkdir()
    images = []
    for name, dt, status in [
        ("a.jpg", "2026:01:01 10:00:02.5", "ok"),
        ("b.jpg", "2026:01:01 10:00:02.45", "ok"),  # même seconde, fraction plus petite : en premier
        ("c.jpg", None, "warning"),  # sans heure : à la fin
        ("d.jpg", "2026:01:01 09:00:00", "rejected"),
    ]:
        if status != "rejected":
            Image.new("RGB", (80, 60)).save(root / "images" / name)
        images.append({"source": f"input/{name}", "status": status, "datetime": dt, "file": f"images/{name}"})
        images[-1].update(width=80, height=60)
    (root / "exif.json").write_text(json.dumps({"images": images}), "utf-8")
    return Project(root)


def click(image, x, y, positive=True):
    return {"image": image, "x": x, "y": y, "positive": positive}


def test_run_orders_by_exif_and_writes_masks(tmp_path, monkeypatch):
    fake = FakePredictor()
    loads = []
    monkeypatch.setattr(segment.sam_model, "load", lambda name, info: loads.append(name) or fake)
    # BiRefNet : objet en haut (comme SAM) sur les deux premières photos, en bas sur la troisième (c.jpg).
    calls = []

    def salient(net, rgb, info):
        calls.append(1)
        p = np.zeros(rgb.shape[:2])
        (p[:30] if len(calls) % 3 else p[30:])[:] = 1.0
        return p

    monkeypatch.setattr(segment.birefnet, "load", lambda name, info: None)
    monkeypatch.setattr(segment.birefnet, "predict", salient)
    clicks = {
        "object": [click("b.jpg", 40, 30), click("b.jpg", 20, 50, False)],
        "reference": [click("a.jpg", 8, 6)],
    }

    rec = segment.run(make_project(tmp_path), INFO, {"clicks": clicks})
    assert loads == ["sam2.1-hiera-base-plus"]  # profil 6 Go
    assert rec["result"]["order"] == ["b.jpg", "a.jpg", "c.jpg"]
    assert [(i, obj, lab) for i, obj, _, lab in fake.clicks] == [
        (0, 1, [1, 0]),
        (2, 1, [0, 0.5, 1, 1]),
        (1, 2, [1]),
    ]
    np.testing.assert_allclose(fake.clicks[0][2], [[0.5, 0.5], [0.25, 50 / 60]], rtol=1e-6)  # normalisés
    np.testing.assert_allclose(fake.clicks[2][2], [[0.1, 0.1]], rtol=1e-6)
    # BiRefNet d'accord sur la photo cliquée, pas sur c.jpg : sa boîte y devient une invite (normalisée).
    assert rec["result"]["salient"] == {"agree": 1.0, "prompts": {"c.jpg": [0.0, 30.0, 80.0, 60.0]}}
    assert fake.clicks[1][2] == "box"  # boîte normalisée par la taille de la photo
    m = np.asarray(Image.open(tmp_path / "masks/object/c.png"))
    assert m.shape == (60, 80) and m[:30].min() == 255 and m[30:].max() == 0  # remis à la taille de la photo
    assert not np.asarray(Image.open(tmp_path / "masks/reference/a.png")).any()
    assert rec["result"]["area_ratio"]["object"] == [0.5] * 3
    assert [c["code"] for c in rec["result"]["checks"]] == ["reference_few_views"]

    segment.run(Project(tmp_path), INFO, {"clicks": clicks})
    assert loads == ["sam2.1-hiera-base-plus"]  # deuxième appel servi par le cache


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"clicks": {}}, "objet"),
        ({"clicks": {"object": [click("d.jpg", 1, 1)]}}, "absente"),  # photo écartée par l'import
        ({"clicks": {"table": [click("a.jpg", 1, 1)]}}, "Cible inconnue"),
        ({"clicks": {"object": [click("a.jpg", 1, 1)]}, "reference_type": "coin5"}, "Référence inconnue"),
    ],
)
def test_invalid_params_refused(tmp_path, params, message):
    with pytest.raises(ValueError, match=message):
        segment.run(make_project(tmp_path), INFO, params)


def test_guided_3d_finds_lost_view_and_box():
    """Caméra fixe (sténopé f = 100, 200 × 100 px), objet à z = 2 m, table derrière. Photo 0 cliquée,
    masque juste ; photo 1 perdue (masque sur la table) ; photo 2 juste mais non cliquée."""
    rng = np.random.default_rng(0)
    obj = np.c_[rng.uniform(-0.4, 0.4, 60), rng.uniform(-0.2, 0.2, 60), np.full(60, 2.0)]
    table = np.c_[rng.uniform(-1.8, 1.8, 200), rng.uniform(-0.9, 0.9, 200), np.full(200, 4.0)]
    table = table[(np.abs(table[:, 0]) > 1.2) | (np.abs(table[:, 1]) > 0.6)]  # hors de l'objet à l'image
    X = np.r_[obj, table]
    uv = X[:, :2] / X[:, 2:] * 100 + [100, 50]
    good = np.zeros((100, 200), bool)
    good[38:63, 78:123] = True  # projection de l'objet : x ∈ [80, 120], y ∈ [40, 60]
    wrong = np.zeros((100, 200), bool)
    wrong[:, :40] = True

    tracks = object.__new__(segment.Tracks)
    tracks.xyz = dict(enumerate(X))
    tracks.obs = {i: (np.arange(len(X)), uv) for i in range(3)}
    tracks.images = {i: SimpleNamespace(cam_from_world=pycolmap.Rigid3d()) for i in range(3)}
    cam = pycolmap.Camera(model="SIMPLE_PINHOLE", width=200, height=100, params=[100.0, 100.0, 50.0])
    tracks.cameras = dict.fromkeys(range(3), cam)

    ids, judged = segment.lost_views(tracks, {0: good, 1: wrong, 2: good}, {0}, segment.PARAMS)
    assert set(ids) == set(range(60))  # points de l'objet seuls
    assert judged == {1: 0.0, 2: 1.0}  # photo 1 perdue
    box = tracks.box(1, ids, (100, 200))
    np.testing.assert_allclose(box, [80, 40, 120, 60], atol=1.5)
    # Référence cachée par l'objet (masque `hidden` sur ses projections) : photo non jugée.
    hidden = {0: np.zeros_like(good), 1: good, 2: np.zeros_like(good)}
    _, judged = segment.lost_views(tracks, {0: good, 1: wrong, 2: good}, {0}, segment.PARAMS, hidden)
    assert judged == {2: 1.0}


def fake_tracks(X, poses):
    """`Tracks` sans `sparse/` : sténopé f = 100 (80 × 60 px), une pose par photo, observations = projections."""
    tracks = object.__new__(segment.Tracks)
    tracks.xyz = dict(enumerate(X))
    tracks.images = {i: SimpleNamespace(cam_from_world=pose) for i, pose in enumerate(poses)}
    cam = pycolmap.Camera(model="SIMPLE_PINHOLE", width=80, height=60, params=[100.0, 40.0, 30.0])
    tracks.cameras = dict.fromkeys(range(len(poses)), cam)
    ids = np.arange(len(X))
    tracks.obs = {i: (ids, tracks.project(i, ids)) for i in range(len(poses))}
    return tracks


def test_extend_box_adds_part_without_points():
    """Points `ba` sur le bas de l'objet seulement (haut noir, uni) : la boîte reprojetée est élargie vers le haut
    d'autant que le masque des photos fiables déborde de ces points."""
    rng = np.random.default_rng(0)
    X = np.c_[rng.uniform(-0.2, 0.2, 40), rng.uniform(0.0, 0.2, 40), np.full(40, 2.0)]  # y ∈ [30, 40] px
    tracks = fake_tracks(X, [pycolmap.Rigid3d()] * 3)
    ids = np.arange(len(X))
    mask = np.zeros((60, 80), bool)
    mask[10:40, 30:50] = True  # objet : 2 fois plus haut que ses points
    box = tracks.box(1, ids, (60, 80))
    ext = segment.extend_box(tracks, 1, ids, {0: mask, 2: mask}, {0, 2}, (60, 80))
    assert ext[1] < box[1] - 15 and abs(ext[1] - 10) < 1.5  # haut retrouvé
    np.testing.assert_allclose([ext[0], ext[2], ext[3]], [30, 50, 40], atol=1.5)  # côtés et bas : masque
    assert segment.extend_box(tracks, 1, ids, {}, set(), (60, 80)) == box  # sans photo fiable : inchangée


class BoxPredictor(FakePredictor):
    """Comme FakePredictor, mais une boîte posée sur une photo y devient le masque de l'objet."""

    def propagate_in_video(self, state, start_frame_idx, reverse):
        boxes = {i: b for i, obj, kind, b in self.clicks if kind == "box" and obj == 1}
        for i, ids, logits in super().propagate_in_video(state, start_frame_idx, reverse):
            if i in boxes:
                x0, y0, x1, y1 = np.round(np.array(boxes[i]) * [40, 30, 40, 30]).astype(int)
                logits[0] = -1.0
                logits[0, :, y0:y1, x0:x1] = 1.0
            yield i, ids, logits


@pytest.mark.parametrize("predictor", [FakePredictor, BoxPredictor])
def test_guided_3d_relaunch_kept_only_if_view_agrees(tmp_path, monkeypatch, predictor):
    """Objet en haut des photos 0 et 1, en bas de la photo 2 (caméra décalée) ; SAM le voit toujours en haut. La boîte
    reprojetée sur la photo 2 est gardée si SAM la suit, annulée sinon (#105)."""
    rng = np.random.default_rng(0)
    X = np.c_[rng.uniform(-0.3, 0.3, 40), rng.uniform(-0.25, -0.05, 40), np.full(40, 2.0)]  # y ∈ [17, 28] px
    shifted = pycolmap.Rigid3d(pycolmap.Rotation3d(), [0.0, 0.6, 0.0])  # photo 2 : y ∈ [47, 58] px
    tracks = fake_tracks(X, [pycolmap.Rigid3d(), pycolmap.Rigid3d(), shifted])
    monkeypatch.setattr(segment.pycolmap, "Reconstruction", lambda path: None)
    monkeypatch.setattr(segment, "Tracks", lambda rec, frames: tracks)
    monkeypatch.setattr(segment.sam_model, "load", lambda name, info: predictor())
    judged, lost_views = [], segment.lost_views
    monkeypatch.setattr(
        segment, "lost_views", lambda *a: judged.append(len(a) > 4 and a[4] is not None) or lost_views(*a)
    )
    project = make_project(tmp_path)
    (tmp_path / "sparse").mkdir()

    clicks = {"object": [click("b.jpg", 40, 10)], "reference": [click("a.jpg", 8, 6)]}  # référence jamais vue
    params = {"clicks": clicks, "salient_rounds": 0}
    res = segment.run(project, INFO, params)["result"]
    kept, undone = res["guided_3d"]["object"], res["guided_3d_undone"]["object"]
    assert len(kept | undone) == 1 and (kept if predictor is BoxPredictor else undone).keys() == {"c.jpg"}
    np.testing.assert_allclose(
        (kept | undone)["c.jpg"], [0, 30, 80, 60], atol=2
    )  # élargie comme le masque fiable
    m = np.asarray(Image.open(tmp_path / "masks/object/c.png")) > 0
    assert m[45:].all() if predictor is BoxPredictor else not m[30:].any()
    # Référence jugée (cachée ou non par l'objet) seulement une fois l'objet fini : masques définitifs.
    assert judged == sorted(judged) and judged[0] is False and judged[-1] is True


def test_salient_relaunches_partial_sam_mask(tmp_path, monkeypatch):
    """SAM ne prend que la moitié haute, BiRefNet toute la photo c.jpg : IoU 0,5, pas sous salient_lost, mais le masque
    SAM est dans celui de BiRefNet (SAM partiel) : c.jpg est relancée avec la boîte BiRefNet (#105)."""
    fake = FakePredictor()
    monkeypatch.setattr(segment.sam_model, "load", lambda name, info: fake)
    calls = []

    def salient(net, rgb, info):
        calls.append(1)
        p = np.zeros(rgb.shape[:2])
        (p[:30] if len(calls) % 3 else p)[:] = 1.0  # d'accord avec SAM sur b.jpg et a.jpg
        return p

    monkeypatch.setattr(segment.birefnet, "load", lambda name, info: None)
    monkeypatch.setattr(segment.birefnet, "predict", salient)
    clicks = {"object": [click("b.jpg", 40, 10)], "reference": [click("a.jpg", 8, 6)]}
    res = segment.run(make_project(tmp_path), INFO, {"clicks": clicks})["result"]
    assert res["salient"]["prompts"] == {"c.jpg": [0.0, 0.0, 80.0, 60.0]}
