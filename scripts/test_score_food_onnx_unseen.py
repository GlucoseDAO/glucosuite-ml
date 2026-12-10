"""score_food_onnx_unseen.py: the summary of errors, on numbers whose answer is known."""
import numpy as np
import pytest


def test_summarise():
    from score_food_onnx_unseen import summarise
    truth = np.array([10.0, 20.0, 30.0, 40.0])
    pred = truth * 2
    s = summarise(pred, truth)
    assert s["mae"] == pytest.approx(25.0) and s["bias"] == pytest.approx(25.0)
    assert s["median_ratio"] == pytest.approx(2.0)
    assert s["own_mean_guess_mae"] == pytest.approx(10.0)  # mean 25: errors 15, 5, 5, 15
    assert s["lo"] <= s["mae"] <= s["hi"]


def test_prepare_follows_the_sidecar(tmp_path):
    from PIL import Image
    from score_food_onnx_unseen import DINO_PREP, prepare
    path = tmp_path / "plate.png"
    Image.new("RGB", (640, 480), (200, 100, 50)).save(path)
    pe = {"resize": 336, "crop": 336, "interpolation": "bilinear"}
    for prep in (DINO_PREP, pe):
        x = prepare(path, prep)
        assert x.shape == (3, prep["crop"], prep["crop"])
        assert np.allclose(x[:, 0, 0], np.array([200, 100, 50]) / 255.0, atol=1e-6)
