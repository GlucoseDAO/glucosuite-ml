"""sleep_paired_compare.py: the per-person comparison, on written cases and on the real score tables
(DREAMT_SCORES, a comma-separated list of scores.csv files)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

pl = pytest.importorskip("polars")
import sleep_paired_compare as compare

FILES = [Path(p) for p in os.environ.get("DREAMT_SCORES", "").split(",") if p]
real = pytest.mark.skipif(not (FILES and all(f.exists() for f in FILES)),
                          reason="DREAMT_SCORES unset or missing: not tested")


def table(rows: list[tuple[str, str, str, float]]) -> pl.DataFrame:
    """person, task, method, kappa; accuracy and macro F1 follow the kappa so one number drives the case."""
    return pl.DataFrame([dict(person=p, task=t, method=m, epochs=100, accuracy=k, kappa=k, macro_f1=k)
                         for p, t, m, k in rows])


def test_the_difference_is_taken_person_by_person_and_not_between_the_means():
    scores = table([("A", "2", "ours", 0.9), ("B", "2", "ours", 0.1),
                    ("A", "2", "theirs", 0.8), ("B", "2", "theirs", 0.2)])
    out = compare.paired(scores, "theirs", draws=200, seed=0)
    row = out.filter(pl.col("metric") == "kappa").row(0, named=True)
    assert row["difference"] == pytest.approx(0.0)
    assert row["ahead_in"] == 1 and row["people"] == 2


def test_a_method_ahead_in_every_person_is_ahead_with_an_interval_above_zero():
    rows = [(f"P{i}", "2", "ours", 0.5 + i / 100) for i in range(20)]
    rows += [(f"P{i}", "2", "theirs", 0.4 + i / 100) for i in range(20)]
    out = compare.paired(table(rows), "theirs", draws=2000, seed=0)
    row = out.filter(pl.col("metric") == "kappa").row(0, named=True)
    assert row["difference"] == pytest.approx(0.1)
    assert row["lo"] > 0 and row["ahead_in"] == 20


def test_only_the_people_both_methods_scored_are_compared():
    scores = table([("A", "2", "ours", 0.9), ("B", "2", "ours", 0.9), ("C", "2", "ours", 0.0),
                    ("A", "2", "theirs", 0.5), ("B", "2", "theirs", 0.5)])
    out = compare.paired(scores, "theirs", draws=200, seed=0)
    row = out.filter(pl.col("metric") == "kappa").row(0, named=True)
    assert row["people"] == 2  # C is not in the reference run, so C is not in the comparison
    assert row["difference"] == pytest.approx(0.4)


def test_each_task_is_compared_on_its_own():
    scores = table([("A", "2", "ours", 0.9), ("A", "3", "ours", 0.1),
                    ("A", "2", "theirs", 0.5), ("A", "3", "theirs", 0.5)])
    out = compare.paired(scores, "theirs", draws=200, seed=0)
    by_task = {r["task"]: r["difference"] for r in out.filter(pl.col("metric") == "kappa").to_dicts()}
    assert by_task["2"] == pytest.approx(0.4)
    assert by_task["3"] == pytest.approx(-0.4)


def test_a_reference_that_is_not_in_the_scores_stops_the_run_and_says_what_is_there():
    """Naming the methods present is the whole value of the message: the usual cause is a typo."""
    with pytest.raises(SystemExit, match=r"cole-kripke.*\['ours'\]"):
        compare.paired(table([("A", "2", "ours", 0.9)]), "cole-kripke")


def test_every_metric_is_reported():
    out = compare.paired(table([("A", "2", "ours", 0.9), ("A", "2", "theirs", 0.5)]), "theirs", draws=100)
    assert sorted(out["metric"].to_list()) == sorted(compare.METRICS)


@real
def test_the_real_tables_compare_on_the_people_the_reference_scored():
    scores = pl.concat([pl.read_csv(f) for f in FILES], how="vertical_relaxed")
    out = compare.paired(scores, "cole-kripke", draws=500, seed=0)
    sleep_wake = out.filter(pl.col("task") == "2")
    assert set(sleep_wake["method"]) >= {"asleep", "features", "majority"}
    assert sleep_wake["people"].min() > 50
    for row in sleep_wake.filter(pl.col("metric") == "kappa").to_dicts():
        assert row["lo"] <= row["difference"] <= row["hi"]
