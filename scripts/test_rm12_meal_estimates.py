"""rm12_meal_estimates: pricing an ingredient list with the food table."""
from __future__ import annotations

import csv

import pytest

import rm12_meal_estimates as me


def test_price_sums_known_foods_and_counts_the_rest():
    foods = {"white rice": {"carbs": 0.28, "kcal": 1.3}, "chicken": {"carbs": 0.0, "kcal": 1.65}}
    out, missed = me.price([("white ricee", 200), ("chicken", 100), ("zzz", 50)], foods, list(foods))  # close spelling matched
    assert out["est_carbs"] == pytest.approx(56.0)
    assert out["est_kcal"] == pytest.approx(200 * 1.3 + 165)
    assert out["est_grams"] == 350  # every listed gram counts, matched or not
    assert missed == 1


def test_main_writes_one_row_per_listed_meal_and_refuses_none(tmp_path, monkeypatch):
    (tmp_path / "meta").mkdir()
    (tmp_path / "answers").mkdir()
    with (tmp_path / "meta" / "ingredients_metadata.csv").open("w", newline="") as h:
        csv.writer(h).writerows([["ingr", "id", "cal/g", "fat(g)", "carb(g)", "protein(g)"], ["bread", 1, 2.6, 0.03, 0.5, 0.09]])
    (tmp_path / "estimates.csv").write_text("dish,subject,meal\ncgm_001_0001,1,1\ncgm_001_0002,1,2\n")
    out = tmp_path / "est.csv"
    monkeypatch.setattr("sys.argv", ["x", "--food", str(tmp_path), "--name", "m", "--out", str(out)])
    with pytest.raises(SystemExit):
        me.main()
    (tmp_path / "answers" / "cgm_001_0001.m-free.txt").write_text('{"ingredients": [{"name": "bread", "grams": 60}]} }')
    me.main()
    rows = list(csv.DictReader(out.open()))
    assert [(r["subject"], r["meal"], float(r["est_carbs"])) for r in rows] == [("1", "1", 30.0)]
