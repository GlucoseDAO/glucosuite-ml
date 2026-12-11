"""Tests for finger_hr_export: the graph finds beats at known rates under the app's rule, and its ONNX copy agrees."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
torch = pytest.importorskip("torch")
pytest.importorskip("scipy")
pytest.importorskip("polars")
import finger_hr_export as fx  # noqa: E402


def red(bpm: float, seconds: float = 10, noise: float = 0.05, seed: int = 0) -> np.ndarray:
    """A camera's red mean under a fingertip: near saturation, dipping with each beat, drifting, noisy."""
    t = np.arange(int(seconds * fx.FS)) / fx.FS
    f = bpm / 60
    rng = np.random.default_rng(seed)
    pulse = np.sin(2 * np.pi * f * t) + 0.4 * np.sin(4 * np.pi * f * t + 0.7)
    return 240 - 1.5 * pulse - 2 * t / seconds + noise * rng.standard_normal(len(t))


def run(net, x):
    with torch.no_grad():
        beat, feats, hr = net.parts(torch.tensor(x, dtype=torch.float32)[None, None, :])
    return beat[0].numpy(), feats[0].numpy(), float(hr[0])


@pytest.mark.parametrize("bpm", [48, 66, 90, 125, 165])
@pytest.mark.parametrize("seconds", [10, 30])
def test_app_rule_on_the_graph_counts_beats_at_known_rates(bpm, seconds):
    net = fx.FingerHR().eval()
    beat, _, hr = run(net, red(bpm, seconds))
    assert abs(hr - bpm) <= 1
    assert abs(fx.app_bpm(beat) - bpm) <= 2.5
    expected = bpm / 60 * seconds
    assert abs(len(fx.app_events(beat)) - expected) <= 2


def test_clear_pulse_scores_clearer_than_noise():
    net = fx.FingerHR().eval()
    _, clear, _ = run(net, red(75))
    _, noisy, _ = run(net, 240 + np.random.default_rng(2).standard_normal(300))
    assert clear[0] > noisy[0]  # power share near the peak
    assert clear[1] < noisy[1]  # spectral entropy


def test_onnx_matches_torch_for_any_length(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    net = fx.FingerHR().eval()
    net.w.copy_(torch.tensor([1.0, -1.0, 0.2])); net.b.fill_(0.1)
    path = tmp_path / "m.onnx"
    torch.onnx.export(net, (torch.zeros(1, 1, 300),), str(path), input_names=["ppg"], output_names=["beat", "quality"],
                      dynamic_axes={"ppg": {2: "T"}, "beat": {1: "T"}}, opset_version=17, dynamo=False)
    sess = ort.InferenceSession(str(path))
    for seconds in (10, 45):
        x = red(80, seconds).astype(np.float32)[None, None, :]
        b_o, q_o = sess.run(None, {"ppg": x})
        with torch.no_grad():
            b_t, q_t = net(torch.tensor(x))
        assert b_o.shape == (1, x.shape[-1])
        assert np.abs(b_o - b_t.numpy()).max() < 1e-3
        assert abs(float(q_o[0]) - float(q_t[0])) < 1e-4
