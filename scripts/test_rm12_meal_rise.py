"""rm12_meal_rise: pairwise concordance, the case filter, and the two settings on CGMacros."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import rm12_meal_rise as mr

MEALS = Path(os.environ.get("CGMACROS_MEALS", "/nonexistent"))
real = pytest.mark.skipif(not MEALS.exists(), reason="CGMACROS_MEALS unset or missing: not tested")


def test_concordance_of_the_truth_is_one_and_of_its_reverse_zero():
    truth = np.array([10.0, 40.0, 25.0, 60.0])
    assert mr.concordance(truth, truth) == 1.0
    assert mr.concordance(truth, -truth) == 0.0


def test_concordance_counts_a_guessed_tie_as_half_and_skips_true_ties():
    truth = np.array([10.0, 20.0, 20.0])
    # pairs with different truth: (0,1), (0,2); the guess ties (0,1) and orders (0,2) right
    assert mr.concordance(truth, np.array([5.0, 5.0, 9.0])) == pytest.approx(0.75)
    assert mr.concordance(np.array([3.0, 3.0]), np.array([1.0, 2.0])) is None


def test_concordance_of_a_constant_guess_is_one_half():
    truth = np.array([1.0, 5.0, 3.0, 9.0])
    assert mr.concordance(truth, np.zeros(4)) == 0.5


def frame(rows):
    base = dict(subject=1, meal=0, dexcom_rise=10.0, photo_exists=True, next_meal_min=None, group="healthy",
                carbs=50.0, protein=10.0, fat=5.0, fiber=2.0)
    return pl.DataFrame([{**base, **r} for r in rows], schema_overrides={"next_meal_min": pl.Int64})


def test_cases_keep_only_clean_meals():
    meals = frame([dict(meal=1), dict(meal=2, dexcom_rise=None), dict(meal=3, photo_exists=False),
                   dict(meal=4, next_meal_min=90), dict(meal=5, next_meal_min=120), dict(meal=6, group="T2D")])
    kept = mr.cases(meals, "dexcom_rise")
    assert kept["meal"].to_list() == [1, 5, 6]
    assert kept["group_code"].to_list() == [0, 0, 2]


def test_a_meal_three_people_ate_is_standard_and_free_scoring_leaves_it_out():
    rows = [dict(subject=p, meal=k, carbs=66.0 if k == 0 else 10.0 * p + k, dexcom_rise=float(10 * k + p))
            for p in (1, 2, 3) for k in range(4)]
    kept = mr.cases(frame(rows), "dexcom_rise")
    assert kept.filter(pl.col("standard"))["meal"].to_list() == [0, 0, 0]  # the 66 g meal, one per person
    guesses = {("new user", "truth"): kept["dexcom_rise"].to_numpy().astype(float)}
    every = {r["person"]: r["meals"] for r in mr.score(kept, "dexcom_rise", guesses, "all")}
    free = {r["person"]: r["meals"] for r in mr.score(kept, "dexcom_rise", guesses, "free")}
    assert every == {1: 4, 2: 4, 3: 4} and free == {1: 3, 2: 3, 3: 3}


@real
def test_on_cgmacros_each_setting_scores_people_and_the_oracle_ranks_better_than_a_constant():
    data = mr.cases(pl.read_parquet(MEALS), "dexcom_rise")
    guesses = mr.predict(data, "dexcom_rise", 5, 0)
    scores = pl.DataFrame(mr.score(data, "dexcom_rise", guesses))
    assert set(scores["setting"]) == {"new user", "known user"}
    for setting, part in scores.group_by("setting"):
        counts = part.group_by("method").len()["len"]
        assert counts.n_unique() == 1 and counts[0] <= data["subject"].n_unique()
    new = scores.filter(pl.col("setting") == "new user")
    median = new.filter(pl.col("method") == "median")["concordance"].drop_nulls()
    assert (median == 0.5).all()  # one value for all of a person's meals: every pair a guessed tie
    oracle = new.filter(pl.col("method") == "macros (oracle)")["concordance"].drop_nulls().mean()
    assert oracle > 0.5
    known = scores.filter((pl.col("setting") == "known user") & (pl.col("method") == "median"))
    # in the known-user setting only each person's second half is scored
    assert (known["meals"] <= data.group_by("subject").len()["len"].max()).all()
