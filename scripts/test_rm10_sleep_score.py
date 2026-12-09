"""rm10_sleep_score.py: its agreement measures and the Cole-Kripke rule, on derived cases and the real epochs
(DREAMT_EPOCHS: the file build_dreamt_epochs.py wrote)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pl = pytest.importorskip("polars")
import rm10_sleep_score as score

EPOCHS = Path(os.environ.get("DREAMT_EPOCHS", "/nonexistent"))
real = pytest.mark.skipif(not EPOCHS.exists(), reason="DREAMT_EPOCHS unset or missing: not tested")


def test_kappa_is_one_for_a_perfect_guess_and_zero_for_a_constant():
    truth = np.array(["a", "b", "a", "c", "b", "a"])
    assert score.kappa(truth, truth) == pytest.approx(1.0)
    assert score.kappa(truth, np.full(len(truth), "a")) == pytest.approx(0.0)


def test_macro_f1_averages_the_classes_present():
    truth = np.array(["a", "a", "b", "b"])
    guess = np.array(["a", "a", "a", "b"])
    # a: hit 2, 2 true, 3 guessed -> 0.8; b: hit 1, 2 true, 1 guessed -> 2/3
    assert score.macro_f1(truth, guess, ["a", "b", "c"]) == pytest.approx((0.8 + 2 / 3) / 2)


def night(counts: list[float]) -> pl.DataFrame:
    n = len(counts)
    return pl.DataFrame(dict(sid=["S"] * n, epoch=list(range(100, 100 + n)), acc_counts=counts))


def test_cole_kripke_sums_a_minute_and_weights_its_neighbours():
    counts = [0.0] * 20
    counts[10], counts[11] = 3.0, 4.0  # one minute, minute 5, holds 7
    out = score.cole_kripke_score(night(counts))
    # minute m sees minutes m-4 .. m+2, weights 404 598 326 441 1408 508 350: minute 5 is at offset 0 for
    # minute 5 (1408), offset +2 for minute 3 (350), offset -4 for minute 9 (404)
    assert out[10] == out[11] == pytest.approx(7 * 1408)
    assert out[6] == pytest.approx(7 * 350)
    assert out[18] == pytest.approx(7 * 404)
    assert out[19] == out[18]  # epochs 18 and 19 are both minute 9
    assert out[0] == 0 and out[4] == 0 and out[5] == 0  # minute 2 sees minutes -2 .. 4, not 5


def test_cole_kripke_keeps_people_apart():
    one = night([5.0] * 10)
    two = night([0.0] * 10).with_columns(pl.lit("T").alias("sid"))
    out = score.cole_kripke_score(pl.concat([one, two]))
    assert np.all(out[10:] == 0) and np.all(out[:10] > 0)


@real
def test_features_keep_every_epoch_and_never_mix_people():
    epochs = pl.read_parquet(EPOCHS)
    table = score.features(epochs)
    assert table.height == epochs.height
    first = table.filter(pl.col("sid") == table["sid"][0])
    own = first["hr"].median()
    assert (first["hr_dev"] + own - first["hr"]).abs().max() < 1e-9


@real
def test_majority_is_level_with_chance_on_the_real_epochs():
    pytest.importorskip("lightgbm")
    pytest.importorskip("sklearn")
    epochs = pl.read_parquet(EPOCHS)
    people = epochs["sid"].unique().sort()[:12]
    scores = pl.DataFrame(list(score.run(epochs.filter(pl.col("sid").is_in(people.to_list())), folds=3, seed=0)))
    majority = scores.filter(pl.col("method") == "majority")
    assert majority["kappa"].abs().max() < 1e-9
    assert set(scores["method"]) == {"majority", "features", "cole-kripke"}
    assert scores.filter(pl.col("method") == "cole-kripke")["task"].unique().to_list() == ["2"]
