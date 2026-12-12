import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")
from rppg_gate_onnx import FS, N, band_bins, build, numpy_gate  # noqa: E402
from rppg_quality import spectrum  # noqa: E402

QUALITY = {"fitted_on_everyone": {"mean": [0.4, 1.0, 12.0, 0.0], "scale": [0.15, 0.7, 15.0, 0.002],
                                  "coef": [0.2, 1.7, -0.25, -0.05], "intercept": 1.6}}


def pulses():
    rng = np.random.default_rng(4)
    t = np.arange(N) / FS
    yield np.sin(2 * np.pi * 1.2 * t) + 0.1 * rng.normal(size=N)  # clean, 72 bpm
    yield np.sin(2 * np.pi * 1.0 * t) + 3.0 * rng.normal(size=N)  # mostly noise
    yield np.concatenate([np.sin(2 * np.pi * 1.0 * t[:450]), np.sin(2 * np.pi * 1.7 * t[450:])])  # rate jumps
    yield 0.5 * np.sin(2 * np.pi * 0.3 * t) + np.sin(2 * np.pi * 1.4 * t)  # slow drift under the pulse


def test_band_bins_are_the_bins_the_numpy_gate_keeps():
    bpm, _ = spectrum(np.random.default_rng(0).normal(size=N), FS)
    assert np.allclose(np.fft.rfftfreq(int(1e5 / 30), 1 / FS)[band_bins()] * 60, bpm)


def test_the_graph_gives_the_numpy_gates_heart_rate_and_quality():
    gate = build(QUALITY)
    for x in pulses():
        hr, q = gate(torch.tensor(x[None], dtype=torch.float32))
        hr_np, q_np = numpy_gate(x, QUALITY)
        assert abs(float(hr) - hr_np) < 0.01 and abs(float(q) - q_np) < 1e-4


def test_tied_qualities_is_the_numpy_gate_without_a_tie_and_widens_with_one(monkeypatch):
    import rppg_gate_onnx
    for x in pulses():
        _, q_np = numpy_gate(x, QUALITY)
        assert rppg_gate_onnx.tied_qualities(x, QUALITY) == pytest.approx([q_np])
    monkeypatch.setattr(rppg_gate_onnx, "TIE", 0.5)  # every bin above half the peak counts as tied
    x = next(pulses())
    alt = rppg_gate_onnx.tied_qualities(x, QUALITY)
    assert len(alt) > 1 and min(abs(v - numpy_gate(x, QUALITY)[1]) for v in alt) < 1e-12
