"""Tests of food_hidden_ingredients on Nutrition5k's own metadata (skipped where the data area is absent)."""
import csv
import os
from pathlib import Path

import pytest

import food_hidden_ingredients as fh

META = Path(os.environ.get("N5K_META_DIR", "/nonexistent"))
need = pytest.mark.skipif(not META.exists(), reason="set N5K_META_DIR to Nutrition5k's metadata folder")


def rows():
    for f in sorted(META.glob("dish_metadata_cafe*.csv")):
        yield from (r for r in csv.reader(open(f)) if r)


@need
def test_every_hidden_name_is_a_nutrition5k_ingredient():
    known = {r["ingr"] for r in csv.DictReader(open(META / "ingredients_metadata.csv"))}
    assert set(fh.KIND) <= known


@need
def test_parts_sum_to_the_dish_totals_and_hidden_is_a_part_of_them():
    checked = 0
    for r in rows():
        d = fh.parse_dish(r)
        if not d.parts:
            continue
        if d.kcal > 0:  # the second cafe's lines carry 0 in their header totals
            assert sum(p.kcal for p in d.parts) == pytest.approx(d.kcal, rel=1e-3, abs=0.5)
        h = fh.hidden_totals(d)
        assert 0 <= h["kcal"] <= sum(p.kcal for p in d.parts) + 1e-9
        assert h["n_hidden"] == sum(p.name in fh.KIND for p in d.parts)
        checked += 1
    assert checked > 4000


@need
def test_a_dish_with_oil_counts_it_as_hidden():
    for r in rows():
        d = fh.parse_dish(r)
        oil = [p for p in d.parts if p.name == "olive oil"]
        if oil:
            assert fh.hidden_totals(d)["fat"] >= sum(p.fat for p in oil)
            return
    pytest.fail("no dish with olive oil found")


def test_a_line_with_a_broken_ingredient_group_is_refused():
    with pytest.raises(ValueError):
        fh.parse_dish(["dish_x", "10", "5", "1", "1", "1", "ingr_1", "salt", "1.0"])


def test_a_dish_with_no_ingredients_has_nothing_hidden():
    d = fh.parse_dish(["dish_x", "0", "0", "0", "0", "0"])
    assert d.parts == () and fh.hidden_totals(d)["kcal"] == 0
