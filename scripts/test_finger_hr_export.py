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


def example(net, path, samples: int):
    """Write `net` to `path` through the repository's shared exporter, with the sample axis free to vary.

    The example is a real pulse rather than silence: the quality head divides by the spread of the signal, and
    a flat input makes the module and the file disagree over a nothing.
    """
    pytest.importorskip("onnxscript")
    from onnx_export import export
    x = torch.tensor(red(80, samples / fx.FS), dtype=torch.float32)[None, None, :]
    return export(net, x, path, input_names=["ppg"], output_names=["beat", "quality"], dynamic={"ppg": {2: "T"}})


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
    example(net, path, 300)
    sess = ort.InferenceSession(str(path))
    for seconds in (10, 45):
        x = red(80, seconds).astype(np.float32)[None, None, :]
        b_o, q_o = sess.run(None, {"ppg": x})
        with torch.no_grad():
            b_t, q_t = net(torch.tensor(x))
        assert b_o.shape == (1, x.shape[-1])
        assert np.abs(b_o - b_t.numpy()).max() < 1e-3
        assert abs(float(q_o[0]) - float(q_t[0])) < 1e-4


def fitted():
    """The plain graph with a hand-set quality model: a clear peak (share up, entropy down) scores high."""
    net = fx.FingerHR().eval()
    with torch.no_grad():
        net.w.copy_(torch.tensor([4.0, -4.0, 0.0])); net.b.copy_(torch.tensor(0.0))
        net.mu.copy_(torch.tensor([0.4, 0.85, 0.0])); net.sd.copy_(torch.tensor([0.1, 0.05, 1.0]))
    return net


def test_steadiest_on_ten_seconds_is_the_plain_graph():
    net = fitted()
    x = torch.tensor(red(80), dtype=torch.float32)[None, None, :]
    with torch.no_grad():
        b1, q1 = net(x)
        b2, q2 = fx.Steadiest(net)(x)
    assert torch.allclose(b1, b2, atol=1e-5) and torch.allclose(q1, q2, atol=1e-6)


def test_steadiest_window_survives_a_bad_start():
    """20 s of slow waves and noise, then 20 s of a clean 75 bpm pulse: the whole recording scores low, the steadiest
    window high, and the app's beats fall only in the clean part, at 75 bpm."""
    net = fitted()
    rng = np.random.default_rng(3)
    t = np.arange(600) / fx.FS
    bad = 240 + 25 * np.sin(2 * np.pi * 0.3 * t) + 8 * rng.standard_normal(600)
    x = np.concatenate([bad, red(75, seconds=20, seed=4)]).astype(np.float32)[None, None, :]
    with torch.no_grad():
        _, q_whole = net(torch.tensor(x))
        beat, q_best = fx.Steadiest(net)(torch.tensor(x))
    assert float(q_best[0]) > 0.7 > float(q_whole[0])
    ev = fx.app_events(beat[0].numpy())
    # the chosen window may reach up to 2 s into the bad part (its edge beats are still a pulse), never further
    assert beat.shape[-1] == x.shape[-1] and len(ev) >= 8 and ev.min() >= 540 and ev.max() - ev.min() <= 300
    assert abs(60 * fx.FS / np.mean(np.diff(ev)) - 75) < 3


def test_steadiest_onnx_matches_torch_for_any_length(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    m = fx.Steadiest(fitted()).eval()
    path = tmp_path / "s.onnx"
    example(m, path, 600)
    sess = ort.InferenceSession(str(path))
    for n in (300, 451, 1200):
        x = np.concatenate([red(70, seconds=n / fx.FS, seed=n)]).astype(np.float32)[None, None, :]
        bo, qo = sess.run(None, {"ppg": x})
        with torch.no_grad():
            bt, qt = m(torch.tensor(x))
        assert bo.shape == (1, n) and np.abs(bo - bt.numpy()).max() < 1e-3 and abs(float(qo[0]) - float(qt[0])) < 1e-4
