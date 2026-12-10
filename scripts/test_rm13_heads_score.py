"""rm13_heads_score: the dish check that keeps a head on the food table's dishes."""
from __future__ import annotations

import pytest

import rm13_heads_score as hs


def test_check_passes_the_same_dishes_and_truths():
    hs.check(type("P", (), {"name": "h"})(), {("n5k", "n5k_test", "carbs"): {"a": (5.0, 10.0)}}, {"n5k_test": {"a": 10.2, "b": 3.0}})


def test_check_refuses_a_dish_the_test_lacks_or_a_different_truth():
    head = type("P", (), {"name": "h"})()
    with pytest.raises(SystemExit):
        hs.check(head, {("n5k", "n5k_test", "carbs"): {"zz": (5.0, 10.0)}}, {"n5k_test": {"a": 10.0}})
    with pytest.raises(SystemExit):
        hs.check(head, {("n5k", "n5k_test", "carbs"): {"a": (5.0, 10.0)}}, {"n5k_test": {"a": 12.0}})


def test_targets_other_than_the_tests_measure_are_not_checked():
    hs.check(type("P", (), {"name": "h"})(), {("n5k", "n5k_test", "mass"): {"zz": (5.0, 10.0)}}, {"n5k_test": {"a": 10.0}})


def test_interval_holds_the_mean():
    mae, lo, hi = hs.interval([1.0, 2.0, 6.0, 3.0], 500)
    assert mae == pytest.approx(3.0) and lo <= mae <= hi
