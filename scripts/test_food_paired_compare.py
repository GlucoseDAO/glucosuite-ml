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
