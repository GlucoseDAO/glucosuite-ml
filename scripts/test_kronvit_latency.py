"""Tests for kronvit_latency.py: the two CPU paths agree, the scan order alternates, and a bad export is refused.

They need kron-fm (pinned in the script) and skip without it, as in the dev environment. Run them with:
uv run --no-project --python 3.12 --with "kron-fm @ git+https://github.com/antonkulaga/kron-fm@2a72a358dd525bdbe70eb3f9127b7e773f312d69" \
  --with onnx==1.23.2 --with onnxruntime==1.31.1 --with huggingface_hub --with pytest pytest scripts/test_kronvit_latency.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("kron_core")
torch = pytest.importorskip("torch")

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("kronvit_latency", HERE / "kronvit_latency.py")
kl = importlib.util.module_from_spec(spec)
sys.modules["kronvit_latency"] = kl
spec.loader.exec_module(kl)


def tiny(layers: int = 2) -> "kl.KronViT":
    torch.manual_seed(0)
    return kl.KronViT(layers, 64, 2, 96).eval()


def pixels() -> "torch.Tensor":
    return torch.rand(1, 3, kl.SIDE, kl.SIDE, generator=torch.Generator().manual_seed(1))


def test_chunked_reads_the_same_as_step_by_step():
    model, x = tiny(), pixels()
    with torch.no_grad():
        plain = kl.Graph(model, 0)(x)
        for chunk in (4, 8):
            assert float((kl.Graph(model, chunk)(x) - plain).abs().max()) < kl.TOL


def test_the_second_layer_reads_the_patches_backwards():
    """Read forward only, the first patch's state never hears of the last patch (the scan and its short convolution
    are causal); with the second layer reversed, it does. Read the first patch's state as the last layer's MLP gets
    it."""
    model, x = tiny(), pixels()
    graph = kl.Graph(model, 0)
    seen = {}
    model.blocks[-1].mlp.register_forward_hook(lambda mod, inp, out: seen.__setitem__("h", inp[0]))
    y = x.clone()
    y[..., -kl.PATCH:, -kl.PATCH:] += 0.5            # change only the last patch (bottom right, last in raster order)
    with torch.no_grad():
        graph(x)
        first_a = seen["h"][0, 0].clone()
        graph(y)
        first_b = seen["h"][0, 0].clone()
    assert float((first_a - first_b).abs().max()) > 1e-6


def test_main_refuses_an_export_off_the_torch_scan(tmp_path, monkeypatch):
    monkeypatch.setattr(kl, "TOL", -1.0)             # any difference, even zero, is now too large
    monkeypatch.setattr(sys, "argv", ["kronvit_latency.py", "--out", str(tmp_path), "--layers", "1", "--width",
                                      "64", "--heads", "2", "--ff", "96", "--chunks", "0", "--runs", "1"])
    with pytest.raises(SystemExit, match="differs from the PyTorch scan"):
        kl.main()
    assert not (tmp_path / "latency.json").exists()


@pytest.mark.parametrize("stem", ["linear", "conv"])
@pytest.mark.parametrize("patch", [16, 32])
def test_every_stem_cuts_the_face_into_the_patches_it_says(stem, patch):
    torch.manual_seed(0)
    model = kl.KronViT(1, 64, 2, 96, patch, stem).eval()
    with torch.no_grad():
        tokens = model.embed(pixels()).flatten(2).transpose(1, 2)
        age = kl.Graph(model, 0)(pixels())
    assert tokens.shape == (1, (kl.SIDE // patch) ** 2, 64) == model.pos.shape
    assert age.shape == (1, 1)
