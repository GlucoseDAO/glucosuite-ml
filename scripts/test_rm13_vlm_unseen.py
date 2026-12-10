"""rm13_vlm_unseen: the spend read from a cached answer, and the summary of errors."""
from __future__ import annotations

import numpy as np
import pytest

import rm13_vlm_unseen as vu


def test_cost_is_read_from_the_usage_line_and_missing_is_zero():
    text = '{"carbs_g": 40}\nUSAGE {"prompt_tokens": 900, "completion_tokens": 50, "cost": 0.00031}\n'
    assert vu.cost(text) == pytest.approx(0.00031)
    assert vu.cost('{"carbs_g": 40}') == 0.0
    assert vu.cost("USAGE not json") == 0.0


def test_summary_of_a_constant_over_estimate():
    truth = np.array([10.0, 20.0, 30.0, 40.0])
    s = vu.summarise(truth * 2, truth, draws=200)
    assert s["mae"] == pytest.approx(25.0) and s["bias"] == pytest.approx(25.0)
    assert s["median_ratio"] == pytest.approx(2.0)
    assert s["own_mean_guess_mae"] == pytest.approx(10.0)
    assert s["lo"] <= s["mae"] <= s["hi"]
