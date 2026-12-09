"""rm8_wrist_arms.py on the real BIG IDEAs cases (BIGIDEAS_CASES: the folder build_bigideas_cases.py wrote)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pl = pytest.importorskip("polars")
CASES = Path(os.environ.get("BIGIDEAS_CASES", "/nonexistent"))
real = pytest.mark.skipif(not (CASES / "grid.parquet").exists(), reason="BIGIDEAS_CASES unset or missing: not tested")


@real
def test_features_never_read_after_the_origin():
    from rm8_wrist_arms import features
    grid, origins = pl.read_parquet(CASES / "grid.parquet"), pl.read_parquet(CASES / "origins.parquet")
    picked = origins.filter(pl.col("person").is_in(["001", "007"])).gather_every(25)
    before = features(grid, picked)
    for o in picked.iter_rows(named=True):
        later = (pl.col("person") == o["person"]) & (pl.col("t") > o["t"])
        spoiled = grid.with_columns([pl.when(later).then(pl.lit(-999.0)).otherwise(pl.col(c)).alias(c)
                                     for c in ("glucose", "carbs_g", "hr", "rmssd_ms", "beats", "eda", "temp", "acc_mean", "acc_sd")])
        one = picked.filter((pl.col("person") == o["person"]) & (pl.col("t") == o["t"]))
        got, want = features(spoiled, one), before.filter((pl.col("person") == o["person"]) & (pl.col("t") == o["t"]))
        np.testing.assert_array_equal(got.drop("person", "t").to_numpy(), want.drop("person", "t").to_numpy())


@real
def test_glucose_features_are_the_grid_values():
    from rm8_wrist_arms import features
    grid, origins = pl.read_parquet(CASES / "grid.parquet"), pl.read_parquet(CASES / "origins.parquet")
    o = origins.filter(pl.col("person") == "003").row(40, named=True)
    f = features(grid, origins.filter((pl.col("person") == "003") & (pl.col("t") == o["t"]))).row(0, named=True)
    g = grid.filter(pl.col("person") == "003").sort("t")
    at = lambda minutes: g.filter(pl.col("t") == o["t"] - np.timedelta64(minutes, "m"))["glucose"][0]
    assert f["g_now"] == o["glucose"] == at(0)
    assert f["g_d30"] == pytest.approx(at(0) - at(30))
    last2h = g.filter((pl.col("t") > o["t"] - np.timedelta64(120, "m")) & (pl.col("t") <= o["t"]))
    assert f["g_carbs120"] == pytest.approx(last2h["carbs_g"].fill_null(0).sum())
    hr = last2h.tail(6)["hr"].drop_nulls()
    assert np.isnan(f["w_hr_30"]) if hr.is_empty() else f["w_hr_30"] == pytest.approx(hr.mean())
    assert f["w_beat_share_120"] == pytest.approx(last2h["beats"].is_not_null().mean())


def test_the_bootstrap_difference_of_an_arm_with_itself_is_zero_and_signs_follow():
    from rm8_wrist_arms import bootstrap_difference
    rng = np.random.default_rng(1)
    truth = 100 + rng.normal(0, 10, 300)
    f = pl.DataFrame({"person": np.repeat(list("abcdef"), 50), "truth": truth, "a": truth + 5, "b": truth + 10})
    assert bootstrap_difference(f, "a", "a") == (0.0, 0.0, 0.0)
    d, lo, hi = bootstrap_difference(f, "a", "b")
    assert d < 0 and lo <= d <= hi < 0


def test_ridge_recovers_a_linear_relation_shrinks_to_the_mean_and_survives_missing_values():
    from rm8_wrist_arms import ridge_fit_predict
    rng = np.random.default_rng(3)
    x = rng.normal(size=(400, 3))
    y = 2 * x[:, 0] - x[:, 2] + 5
    test = rng.normal(size=(50, 3))
    np.testing.assert_allclose(ridge_fit_predict(x, y, test, 1e-9), 2 * test[:, 0] - test[:, 2] + 5, atol=1e-6)
    np.testing.assert_allclose(ridge_fit_predict(x, y, test, 1e12), y.mean(), atol=1e-3)
    x[::7, 1] = np.nan
    test[::3, 1] = np.nan
    assert np.isfinite(ridge_fit_predict(x, y, test, 10.0)).all()
