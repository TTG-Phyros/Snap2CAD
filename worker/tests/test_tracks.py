import socket
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from snap2cad.models import manifest, tracks

ALIKED_URL = "https://github.com/Shiaoming/ALIKED/raw/main/models/aliked-n16.pth"


def test_offline_serves_manifest_urls_and_refuses_others(tmp_path, monkeypatch):
    monkeypatch.setenv("SNAP2CAD_MODELS", str(tmp_path))
    assert manifest()["aliked-n16"]["files"][0]["url"] == ALIKED_URL  # adresse codée dans LightGlue
    (tmp_path / "aliked-n16").mkdir()
    torch.save({"w": torch.ones(2)}, tmp_path / "aliked-n16/model.pth")
    with tracks.offline():
        assert torch.hub.load_state_dict_from_url(ALIKED_URL, map_location="cpu")["w"].sum() == 2
        with pytest.raises(RuntimeError, match="hors ligne"):
            torch.hub.load_state_dict_from_url("https://example.com/other.pth")
        with pytest.raises(RuntimeError, match="non embarqué"):
            torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14")
    assert torch.hub.load_state_dict_from_url is not tracks._load_state_dict  # restauré à la sortie


SYNTH = Path(__file__).resolve().parents[2] / "datasets/synth/Cole_Hardware_Mug_Classic_Blue__base"


@pytest.mark.gpu
@pytest.mark.skipif(not SYNTH.is_dir(), reason="jeu synthétique absent")
def test_predict_tracks_without_network(monkeypatch):
    from vggt.dependency.track_predict import predict_tracks

    def no_network(*_, **__):
        raise AssertionError("accès réseau")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    files = sorted((SYNTH / "images").glob("*.*"))[::8][:6]
    images = torch.stack(
        [torch.from_numpy(np.asarray(Image.open(f).convert("RGB").resize((518, 518)))) for f in files]
    )
    images = images.permute(0, 3, 1, 2).float().cuda() / 255
    n = len(files)  # conf et points 3D viennent de VGGT dans le pipeline ; valeurs factices ici
    with tracks.offline(), torch.inference_mode():
        out = predict_tracks(
            images,
            conf=np.ones((n, 518, 518), np.float32),
            points_3d=np.zeros((n, 518, 518, 3), np.float32),
            max_query_pts=256,
            query_frame_num=2,
            fine_tracking=False,
        )
    tracks_xy, vis = out[0], out[1]
    assert tracks_xy.shape[0] == len(files) and tracks_xy.shape[-1] == 2
    assert np.isfinite(tracks_xy).all() and (vis > 0.5).mean() > 0.2


CADDY = Path(__file__).resolve().parents[2] / "datasets/_eval/synth_Markings_Desk_Caddy__noir.s2c"


@pytest.mark.gpu
@pytest.mark.skipif(not (CADDY / "vggt/predictions.npz").is_file(), reason="projet d'évaluation absent")
def test_ba_tracks_reproducible():
    """Même graine : suivis identiques (#113) ; autre graine : autres points de requête."""
    from snap2cad import device
    from snap2cad.steps import ba

    with np.load(CADDY / "vggt/predictions.npz") as d:
        pred = {k: d[k][:4] for k in ("names", "extrinsic", "intrinsic", "affine", "depth", "depth_conf")}
    names = [str(n) for n in pred["names"]]
    tp = {**{k: ba.PARAMS[k] for k in ba.TRACK_PARAMS}, "max_query_pts": 256, "query_frame_num": 2}
    info = device.detect()
    run = lambda seed: ba.predict(
        CADDY, names, pred, pred["depth"].shape[1], {**tp, "track_seed": seed}, info
    )
    a, b, c = run(0), run(0), run(1)
    for x, y in zip(a[:4], b[:4], strict=True):  # xy, vis, xyz, rgb
        np.testing.assert_array_equal(x, y)
    assert a[0].shape != c[0].shape or not np.array_equal(a[0], c[0])
