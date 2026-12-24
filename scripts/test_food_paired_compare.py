"""Tests for food_paired_compare.py: real predictions where FOOD_UNSEEN_DIR names their folder, and edge files."""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from food_paired_compare import compare, load  # noqa: E402


def _write(folder: Path, header: list[str], rows: list[list]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return folder


def _check_relations(rows: list[dict]) -> None:
    by_target: dict[str, dict[str, dict]] = {}
    for row in rows:
        by_target.setdefault(row["target"], {})[row["model"]] = row
    for models in by_target.values():
        ref = models["<ref>"]
        assert ref["diff_vs_ref"] == pytest.approx(0.0, abs=1e-9)
        for row in models.values():
            assert row["diff_vs_ref"] == pytest.approx(row["mae"] - ref["mae"])
            assert row["diff_vs_guess"] == pytest.approx(row["mae"] - row["guess_mae"])
            assert row["ref_lo"] <= row["diff_vs_ref"] + 1e-9 <= row["ref_hi"] + 2e-9
            assert row["guess_lo"] <= row["diff_vs_guess"] + 1e-9 <= row["guess_hi"] + 2e-9


def test_edges(tmp_path: Path) -> None:
    header = ["id", "carbs", "pred_carbs"]
    ref = _write(tmp_path / "a", header, [["m1", 10, 12], ["m2", 20, 20], ["m3", 30, ""], ["m4", 40, "x"]])
    other = _write(tmp_path / "b", header, [["m1", 10, 10], ["m2", 20, 26], ["m3", 30, 31]])
    rows = compare(ref, {"b": other}, ("carbs", "mass"), draws=200, seed=0)
    assert {r["target"] for r in rows} == {"carbs"}  # mass is in neither file
    assert all(r["n"] == 2 and r["dropped"] == 2 for r in rows)
    got = {r["model"]: r for r in rows}
    assert got["<ref>"]["mae"] == pytest.approx(1.0)  # |12-10|, |20-20|
    assert got["b"]["mae"] == pytest.approx(3.0)
    assert got["<ref>"]["guess_mae"] == pytest.approx(5.0)  # mean 15
    _check_relations(rows)


def test_truth_mismatch_is_dropped(tmp_path: Path) -> None:
    header = ["id", "carbs", "pred_carbs"]
    ref = _write(tmp_path / "a", header, [["m1", 10, 12], ["m2", 20, 20]])
    other = _write(tmp_path / "b", header, [["m1", 11, 12], ["m2", 20, 21]])
    rows = compare(ref, {"b": other}, ("carbs",), draws=100, seed=0)
    assert all(r["n"] == 1 for r in rows)


def test_old_dfood_headers(tmp_path: Path) -> None:
    folder = _write(tmp_path / "d", ["Image ID", "Carbohydrate (g)", "pred_carbs"], [[1, 5.0, 6.0]])
    assert load(folder / "predictions.csv", ("carbs",)) == {"carbs": {"1": (5.0, 6.0)}}


REAL = os.environ.get("FOOD_UNSEEN_DIR")


@pytest.mark.skipif(not REAL, reason="FOOD_UNSEEN_DIR not set (the benchmark folder holding food-unseen-*)")
def test_real_acetada() -> None:
    root = Path(REAL)
    folders = sorted(p for p in root.glob("food-unseen-acetada-*") if (p / "predictions.csv").exists())
    if len(folders) < 2:
        pytest.skip("fewer than two ACETADA prediction folders")
    rows = compare(folders[0], {p.name: p for p in folders[1:]}, ("carbs", "mass", "kcal"), draws=300, seed=0)
    assert {r["target"] for r in rows} == {"carbs", "mass", "kcal"}
    _check_relations(rows)


def test_only_keeps_the_meals_whose_id_holds_the_text(tmp_path):
    """A set with two parts in one file is read a part at a time."""
    for name, preds in (("a", {"fruit/1": 10.0, "fruit/2": 10.0, "meal/1": 10.0}),
                        ("b", {"fruit/1": 20.0, "fruit/2": 20.0, "meal/1": 11.0})):
        folder = tmp_path / name
        folder.mkdir()
        rows = "".join(f"{i},20,{p}\n" for i, p in preds.items())
        (folder / "predictions.csv").write_text("id,carbs,pred_carbs\n" + rows)
    whole = {r["model"]: r for r in compare(tmp_path / "a", {"b": tmp_path / "b"}, ("carbs",), 200, 0)}
    fruit = {r["model"]: r for r in compare(tmp_path / "a", {"b": tmp_path / "b"}, ("carbs",), 200, 0,
                                            only="fruit/")}
    assert whole["b"]["n"] == 3 and fruit["b"]["n"] == 2
    # on the fruit alone b is exactly right and a is 10 g out; the meal it nearly gets right is left out
    assert fruit["b"]["mae"] == 0.0 and fruit["<ref>"]["mae"] == 10.0


def test_an_id_listed_twice_is_left_out(tmp_path: Path) -> None:
    header = ["id", "carbs", "pred_carbs"]
    a = _write(tmp_path / "a", header, [["m1", 10, 12], ["m2", 20, 20], ["m2", 40, 20]])
    rows = compare(a, {}, ("carbs",), draws=50, seed=0)
    assert rows[0]["n"] == 1 and rows[0]["mae"] == pytest.approx(2.0)


def test_two_views_of_one_meal_are_read_as_the_mean_of_their_answers(tmp_path):
    """Two photos of one dish, no model built to take two: the app can only average what each photo says."""
    from food_paired_compare import load_views

    a = _write(tmp_path / "front", ["id", "carbs", "pred_carbs"], [["m1", 20, 10], ["m2", 30, 40]])
    b = _write(tmp_path / "side", ["id", "carbs", "pred_carbs"], [["m1", 20, 30], ["m2", 30, 36]])
    got = load_views([a, b], ("carbs",))["carbs"]
    assert got["m1"] == (20.0, 20.0) and got["m2"] == (30.0, 38.0)
    # and averaging here helps, which is the whole question: 10 and 6 out alone, 0 and 8 out together
    one = load_views([a], ("carbs",))["carbs"]
    assert one["m1"] == (20.0, 10.0)


def test_a_meal_only_one_view_saw_is_left_out(tmp_path):
    from food_paired_compare import load_views

    a = _write(tmp_path / "front2", ["id", "carbs", "pred_carbs"], [["m1", 20, 10], ["m2", 30, 40]])
    b = _write(tmp_path / "side2", ["id", "carbs", "pred_carbs"], [["m1", 20, 30]])
    assert set(load_views([a, b], ("carbs",))["carbs"]) == {"m1"}


def test_views_that_disagree_about_the_answer_are_dropped_not_averaged(tmp_path):
    """One of the two files is then of another meal; averaging them would hide that."""
    from food_paired_compare import load_views

    a = _write(tmp_path / "front3", ["id", "carbs", "pred_carbs"], [["m1", 20, 10]])
    b = _write(tmp_path / "side3", ["id", "carbs", "pred_carbs"], [["m1", 55, 30]])
    assert load_views([a, b], ("carbs",))["carbs"]["m1"] == (None, None)


def test_compare_takes_several_views_as_one_model(tmp_path):
    a = _write(tmp_path / "f4", ["id", "carbs", "pred_carbs"], [["m1", 20, 10], ["m2", 30, 40], ["m3", 10, 9]])
    b = _write(tmp_path / "s4", ["id", "carbs", "pred_carbs"], [["m1", 20, 30], ["m2", 30, 36], ["m3", 10, 13]])
    rows = compare([a], {"both": [a, b]}, ("carbs",), draws=200, seed=0)
    both = next(r for r in rows if r["model"] == "both")
    one = next(r for r in rows if r["model"] == "<ref>")
    assert both["n"] == 3 and one["mae"] == pytest.approx((10 + 10 + 1) / 3)
    assert both["mae"] == pytest.approx((0 + 8 + 1) / 3)
    assert both["diff_vs_ref"] == pytest.approx(both["mae"] - one["mae"])


def test_group_resamples_whole_portions(tmp_path):
    """Ten portions, each photographed ten times, where a portion's photos all err alike: resampling photos one by
    one counts 100 independent answers and gives too narrow an interval; resampling portions counts ten."""
    import random as _random

    rng = _random.Random(1)
    rows_a, rows_b = [], []
    for p in range(10):
        shift = rng.uniform(-20, 20)  # this portion's own difference between the two models
        for k in range(10):
            truth = 100 + p
            rows_a.append([f"bowl{p:03d}({k})", truth, truth + 30])
            rows_b.append([f"bowl{p:03d}({k})", truth, truth + 30 + shift + rng.uniform(-1, 1)])
    a = _write(tmp_path / "ga", ["id", "mass", "pred_mass"], rows_a)
    b = _write(tmp_path / "gb", ["id", "mass", "pred_mass"], rows_b)
    flat = next(r for r in compare(a, {"b": b}, ("mass",), 1000, 0) if r["model"] == "b")
    grouped = next(r for r in compare(a, {"b": b}, ("mass",), 1000, 0, group=r"^([a-z_]+\d{3})")
                   if r["model"] == "b")
    assert flat["groups"] == 100 and grouped["groups"] == 10
    assert grouped["diff_vs_ref"] == pytest.approx(flat["diff_vs_ref"])
    assert grouped["ref_hi"] - grouped["ref_lo"] > 2 * (flat["ref_hi"] - flat["ref_lo"])
    _check_relations(compare(a, {"b": b}, ("mass",), 300, 0, group=r"^([a-z_]+\d{3})"))


def test_group_that_does_not_match_an_id_refuses(tmp_path):
    a = _write(tmp_path / "gc", ["id", "mass", "pred_mass"], [["bowl001(1)", 10, 12], ["Odd-1", 10, 12]])
    with pytest.raises(SystemExit, match="does not match"):
        compare(a, {}, ("mass",), 50, 0, group=r"^([a-z_]+\d{3})")
