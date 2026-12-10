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
