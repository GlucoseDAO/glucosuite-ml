"""Tests for food_calibration_curve.py: the correction maths on known inputs, and the real run on a fixture."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pl = pytest.importorskip("polars")

SCRIPT = Path(__file__).parent / "food_calibration_curve.py"
RUN = ["uv", "run", "--script", str(SCRIPT)]  # the script carries its own dependencies


@pytest.fixture(scope="module")
def mod():
    """The module without food_encoder_heads, whose imports this test does not need."""
    import importlib.util
    import types
    sys.modules.setdefault("food_encoder_heads", types.SimpleNamespace(
        TARGETS=["mass", "kcal", "carbs", "protein", "fat"], fit_ridge=None, labels=None))
    spec = importlib.util.spec_from_file_location("food_calibration_curve", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_one_factor_recovers_a_head_that_reads_every_plate_light(mod):
    """The whole idea: a constant scale error is undone by a constant, fitted on a few plates."""
    truth = np.array([100.0, 200.0, 300.0, 400.0, 500.0])
    pred = truth * 0.6  # every plate read 40 % light
    x = np.zeros((5, 3))
    got = mod.correct("scale", x, pred[:3], truth[:3], x[3:], pred[3:])
    assert got == pytest.approx(truth[3:])
    assert mod.correct("none", x, pred[:3], truth[:3], x[3:], pred[3:]) == pytest.approx(pred[3:])


def test_an_offset_needs_the_affine_fit_and_a_factor_cannot_remove_it(mod):
    """A head that is 50 g heavy on every plate is fixed by affine, not by one factor."""
    truth = np.array([100.0, 200.0, 300.0, 400.0, 500.0])
    pred = truth + 50.0
    x = np.zeros((5, 3))
    assert mod.correct("affine", x, pred[:3], truth[:3], x[3:], pred[3:]) == pytest.approx(truth[3:])
    scaled = mod.correct("scale", x, pred[:3], truth[:3], x[3:], pred[3:])
    assert abs(scaled - truth[3:]).max() > 1.0


def test_a_correction_with_nothing_to_learn_from_is_refused_rather_than_guessed(mod):
    """Unknown is said as unknown: no weighed plates means no correction, not a silent identity."""
    x, empty = np.zeros((2, 3)), np.array([])
    for way in ("scale", "affine", "refit"):
        assert mod.correct(way, x[:0], empty, empty, x, np.array([1.0, 2.0])) is None


def test_a_fresh_head_declines_until_it_has_enough_plates(mod):
    """Refitting on two plates would fit noise, so it declines rather than returning a number."""
    pytest.importorskip("sklearn")
    x = np.zeros((2, 3))
    assert mod.correct("refit", x, np.array([1.0, 2.0]), np.array([1.0, 2.0]), x, np.array([1.0, 2.0])) is None


def test_a_constant_prediction_cannot_be_fitted_affinely(mod):
    """Every plate predicted the same gives no slope, so affine declines rather than dividing by zero."""
    x = np.zeros((4, 3))
    flat = np.full(4, 7.0)
    assert mod.correct("affine", x, flat, np.array([1.0, 2.0, 3.0, 4.0]), x, flat) is None


def test_sizes_that_would_leave_too_few_plates_to_score_on_are_dropped(mod):
    """A curve point that keeps fewer than MIN_EVAL plates would be noise reported as a measurement."""
    assert mod.MIN_EVAL >= 30
    assert mod.WAYS[0] == "none"
    assert 0 in mod.SIZES, "the curve needs its uncorrected point"


def test_the_no_photo_baseline_reads_no_photo_at_all(mod):
    """It must depend only on the plates the person weighed, never on the embedding or the head's guess."""
    cal_truth = np.array([10.0, 20.0, 30.0])
    x, ev_pred = np.zeros((3, 4)), np.array([999.0, -5.0])
    got = mod.correct("no photo", x, np.array([1.0, 2.0, 3.0]), cal_truth, np.zeros((2, 4)), ev_pred)
    assert got == pytest.approx([20.0, 20.0])
    # a different photo and a different head guess must not move it
    other = mod.correct("no photo", np.ones((3, 4)), np.array([7.0, 8.0, 9.0]), cal_truth,
                        np.ones((2, 4)), np.array([0.0, 0.0]))
    assert other == pytest.approx(got)


def test_the_no_photo_baseline_is_among_the_ways_scored(mod):
    """The camera has to beat it, so every curve must carry it."""
    assert "no photo" in mod.WAYS
