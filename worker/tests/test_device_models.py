import pytest

from snap2cad import device, models


@pytest.mark.parametrize(
    ("gib", "kind", "profile"),
    [
        (7.99, "cuda", "full"),
        (6.0, "cuda", "degraded"),
        (4.0, "cuda", "unsupported"),
        (64.0, "cpu", "unsupported"),
    ],
)
def test_profile_for(gib, kind, profile):
    assert device.profile_for(gib, kind) == profile


def test_manifest_well_formed():
    for m in models.manifest().values():
        for f in m["files"]:
            assert f["url"].startswith("https://") and len(f["sha256"]) == 64 and f["size"] > 0


def test_verify_reports_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("SNAP2CAD_MODELS", str(tmp_path))
    assert models.models_dir() == tmp_path
    assert all(p.startswith("manquant") for p in models.verify("vggt-1b"))


@pytest.mark.gpu
def test_vggt_bf16_runs():
    import torch

    from snap2cad.models import vggt

    info = device.detect()
    model = vggt.load(info)
    with torch.no_grad(), device.autocast(info):
        out = model(torch.rand(2, 3, 294, 518, device=info.device))
    assert out["pose_enc"].shape == (1, 2, 9) and torch.isfinite(out["depth"]).all()


@pytest.mark.gpu
def test_cuda_memory_capped_below_free():
    import torch

    info = device.detect()
    _, total = torch.cuda.mem_get_info()
    assert info.budget_mb is not None and 0 < info.budget_mb < total / 2**20
    assert device.detect().budget_mb == info.budget_mb  # mesuré une seule fois par processus
    with pytest.raises(torch.OutOfMemoryError):  # au-delà du plafond : erreur, pas de débordement
        torch.empty(int((info.budget_mb + 64) * 2**20), dtype=torch.uint8, device=info.device)


@pytest.mark.parametrize(
    ("used", "budget"), [(None, 5130 - 256), (754, 5130 - 256), (2254, 6144 - 2254 - 256)]
)
def test_cap_takes_smaller_of_cuda_free_and_card_occupancy(monkeypatch, used, budget):
    import torch

    fractions = []
    monkeypatch.setattr(device, "_budget_mb", None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (5130 * 2**20, 6144 * 2**20))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", fractions.append)
    monkeypatch.setattr(device, "used_by_all_mb", lambda: used)
    assert device.cap_cuda_memory() == budget  # sous WDDM, CUDA ne voit pas les autres processus (#119)
    assert fractions == [budget / 6144]


@pytest.mark.gpu
def test_cap_lowered_by_other_process():
    import subprocess
    import sys

    cap = [sys.executable, "-c", "from snap2cad import device; print(device.cap_cuda_memory())"]
    before = float(subprocess.run(cap, capture_output=True, text=True, check=True).stdout)
    hold = "import torch; x = torch.empty(1500 * 2**20, dtype=torch.uint8, device='cuda'); print('ok', flush=True); input()"
    with subprocess.Popen(
        [sys.executable, "-c", hold], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as h:
        assert h.stdout.readline().strip() == "ok"
        after = float(subprocess.run(cap, capture_output=True, text=True, check=True).stdout)
        h.stdin.close()
    # 1,5 Go tenus ailleurs ; jusqu'à ~260 Mo absorbés par la réserve WDDM que CUDA décomptait déjà
    assert before - after > 1000
