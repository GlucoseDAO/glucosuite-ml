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


READOUT = {**QUALITY, "readout": {"low": 40.0, "tilt": 1.0, "harmonic": 1.0}}


def pulses():
    rng = np.random.default_rng(4)
    t = np.arange(N) / FS
    yield np.sin(2 * np.pi * 1.2 * t) + 0.1 * rng.normal(size=N)  # clean, 72 bpm
    yield np.sin(2 * np.pi * 1.0 * t) + 3.0 * rng.normal(size=N)  # mostly noise
    yield np.concatenate([np.sin(2 * np.pi * 1.0 * t[:450]), np.sin(2 * np.pi * 1.7 * t[450:])])  # rate jumps
    yield 0.5 * np.sin(2 * np.pi * 0.3 * t) + np.sin(2 * np.pi * 1.4 * t)  # slow drift under the pulse
    yield np.sin(2 * np.pi * 1.6 * t) + 0.5 * np.sin(2 * np.pi * 3.2 * t) + 1.3 * np.sin(2 * np.pi * 0.85 * t)  # 96 bpm under 51


def test_band_bins_are_the_bins_the_numpy_gate_keeps():
    bpm, _ = spectrum(np.random.default_rng(0).normal(size=N), FS)
    assert np.allclose(np.fft.rfftfreq(int(1e5 / 30), 1 / FS)[band_bins()] * 60, bpm)


@pytest.mark.parametrize("quality", [QUALITY, READOUT])
def test_the_graph_gives_the_numpy_gates_heart_rate_and_quality(quality):
    gate = build(quality)
    for x in pulses():
        hr, q = gate(torch.tensor(x[None], dtype=torch.float32))
        hr_np, q_np = numpy_gate(x, quality)
        assert abs(float(hr) - hr_np) < 0.01 and abs(float(q) - q_np) < 1e-4


def test_the_readout_in_the_graph_finds_the_pulse_under_a_slower_wave():
    x = torch.tensor(list(pulses())[-1][None], dtype=torch.float32)
    assert abs(float(build(QUALITY)(x)[0]) - 51) < 2 and abs(float(build(READOUT)(x)[0]) - 96) < 2


def test_tied_qualities_is_the_numpy_gate_without_a_tie_and_widens_with_one(monkeypatch):
    import rppg_gate_onnx
    for x in pulses():
        _, q_np = numpy_gate(x, QUALITY)
        assert rppg_gate_onnx.tied_qualities(x, QUALITY) == pytest.approx([q_np])
    monkeypatch.setattr(rppg_gate_onnx, "TIE", 0.5)  # every bin above half the peak counts as tied
    x = next(pulses())
    alt = rppg_gate_onnx.tied_qualities(x, QUALITY)
    assert len(alt) > 1 and min(abs(v - numpy_gate(x, QUALITY)[1]) for v in alt) < 1e-12


def test_two_neighbours_that_tie_for_a_halfs_peak_are_both_allowed():
    """Two rates one bin apart, as high as each other to 1e-6: float32 may credit either with the harmonic, which moves
    that half's rate by a bin (0.54 bpm; seen on MCD-rPPG's 8706_before, window 3)."""
    import rppg_ensemble
    bpm = np.arange(0, 361, 0.54)
    q = np.exp(-((bpm - 58.0) / 4) ** 2)[None] + 0.5 * np.exp(-((bpm - 116.0) / 4) ** 2)[None]
    k = int(np.argmax(q[0]))
    q[0, k + 1] = q[0, k] * bpm[k] / bpm[k + 1] * (1 - 1e-6)  # equal once multiplied by the rate
    q[0, k - 1] = q[0, k] * 0.9
    b, strict = rppg_ensemble.weighted(bpm, q, 40, 1, 1)
    _, loose = rppg_ensemble.weighted(bpm, q, 40, 1, 1, slack=1e-5)
    from rppg_gate_onnx import could_win
    assert b[could_win(strict[0], strict[0])].tolist() == [bpm[k]]
    assert b[could_win(strict[0], loose[0])].tolist() == [bpm[k], bpm[k + 1]]
    q[0, k + 40] = 3.0  # a clear winner elsewhere: the tie no longer matters
    strict, loose = (rppg_ensemble.weighted(bpm, q, 40, 1, 1, slack=v)[1][0] for v in (0.0, 1e-5))
    assert b[could_win(strict, loose)].tolist() == [bpm[k + 40]]
