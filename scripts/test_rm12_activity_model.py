"""rm12_activity_model: the model's contract (raw window in, class probabilities out) and its scaling."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import rm12_activity_model as am  # noqa: E402


def test_the_model_takes_raw_windows_and_returns_probabilities_per_class():
    model = am.build_model().eval()
    x = torch.randn(3, am.WINDOW, 6) * 5 + torch.tensor([0, 0, 9.81, 0, 0, 0])
    p = model(x)
    assert p.shape == (3, len(am.CLASSES))
    assert torch.allclose(p.sum(1), torch.ones(3), atol=1e-5)


def test_the_scaling_is_inside_the_model():
    model = am.build_model().eval()
    assert model.scale.tolist() == pytest.approx([9.81, 9.81, 9.81, 1, 1, 1])


def test_training_learns_a_separable_toy_problem():
    rng = np.random.default_rng(0)
    n = 240
    y = np.arange(n) % 2  # two classes: still (0, eating label) and shaking (1)
    x = rng.normal(0, 0.05, (n, am.WINDOW, 6)).astype(np.float32)
    x[:, :, 2] += 9.81
    t = np.arange(am.WINDOW) / am.RATE
    x[y == 1, :, 0] += (6 * np.sin(2 * np.pi * 2 * t)).astype(np.float32)
    model = am.train(x[:200], y[:200], epochs=60)  # one batch an epoch here: 60 steps
    acc = (am.predict(model, x[200:]).argmax(1) == y[200:]).mean()
    assert acc > 0.9


def test_an_accelerometer_only_model_takes_three_channels():
    model = am.build_model(3).eval()
    p = model(torch.randn(2, am.WINDOW, 3) + torch.tensor([0, 0, 9.81]))
    assert p.shape == (2, len(am.CLASSES)) and model.scale.tolist() == pytest.approx([9.81] * 3)
