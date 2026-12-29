"""food_summary_table: the interval, the pricing, and the rows against the two scorers that wrote the earlier numbers."""
from __future__ import annotations

import json
import os
import statistics
from pathlib import Path

import pytest

import food_summary_table as summary

FOOD = Path(os.environ.get("FOOD_DIR", "/nonexistent"))
real = pytest.mark.skipif(not (FOOD / "fpb" / "test60").exists(), reason="FOOD_DIR unset or missing: not tested")


def test_interval_is_the_mean_absolute_error_and_holds_it():
    errors = [-3.0, 1.0, 4.0, -10.0, 2.5]
    mae, low, high = summary.interval(errors, 500)
    assert mae == pytest.approx(statistics.fmean(abs(e) for e in errors))
    assert min(map(abs, errors)) <= low <= mae <= high <= max(map(abs, errors))


def test_interval_of_one_repeated_error_collapses():
    assert summary.interval([-2.0] * 7, 200) == (2.0, 2.0, 2.0)


def test_priced_sums_known_foods_and_counts_unknown_as_zero():
    foods = {"white rice": {"carbs": 0.28}, "chicken breast": {"carbs": 0.0}}
    names = list(foods)
    assert summary.priced([("white rice", 100), ("chicken breast", 200)], foods, names) == pytest.approx(28.0)
    assert summary.priced([("white ricee", 100)], foods, names) == pytest.approx(28.0)  # close spelling matched
    assert summary.priced([("zzz unknown", 100)], foods, names) == 0.0
    assert summary.priced([], foods, names) == 0.0


def test_build_refuses_without_the_nutritionverse_table(tmp_path):
    with pytest.raises(SystemExit):
        summary.build(tmp_path, 10)


def mae(cell: str) -> float:
    return float(cell.split(" ")[0])


@real
def test_rows_match_the_scorers_that_wrote_the_earlier_numbers():
    rows = {r["model"]: r for r in summary.build(FOOD, 50)}
    fpb = {r["model"]: r for r in json.loads((FOOD / "fpb" / "test60" / "fpb_summary.json").read_text())}
    assert mae(rows["Codex"]["FPB"]) == pytest.approx(fpb["codex"]["direct_plate_grams_mae"], abs=0.05)
    assert mae(rows["Qwen3-VL 4B, table"]["FPB"]) == pytest.approx(fpb["qwen3-vl-4b"]["list_plate_grams_mae"], abs=0.05)
    assert mae(rows["mean guess"]["FPB"]) == pytest.approx(fpb["always the mean plate"]["direct_plate_grams_mae"], abs=0.05)
    for test, sub in (("N5k", "nutrition5k"), ("NV", "nutritionverse-real/test60")):
        extra = {(r["model"], r["way"]): r for r in json.loads((FOOD / sub / "ingredients" / "summary_extra.json").read_text())}
        assert mae(rows["Qwen3-VL 4B, table"][test]) == pytest.approx(extra["qwen3-vl-4b", "ingredients, free"]["carbs_mae_g"], abs=0.05)
        assert mae(rows["Qwen3-VL 4B, direct"][test]) == pytest.approx(extra["qwen3-vl-4b", "direct answer"]["carbs_mae_g"], abs=0.05)
        assert mae(rows["2B LoRA on N5k + NV"][test]) == pytest.approx(extra["qwen3-vl-2b-ftmix-rp1.1", "ingredients, free"]["carbs_mae_g"], abs=0.05)


@real
def test_predictions_written_for_the_paired_comparison_give_each_rows_own_error(tmp_path):
    import csv
    written = summary.write_predictions(FOOD, tmp_path)
    rows = {summary.slug(r["model"]): r for r in summary.build(FOOD, 50)}
    assert written and all(p.parent.name in rows for p in written)
    for path in written:
        test, label = path.parent.parent.name, path.parent.name
        target = "mass" if test == "FPB" else "carbs"
        pairs = [(float(r[target]), float(r[f"pred_{target}"])) for r in csv.DictReader(path.open())
                 if r[f"pred_{target}"] != ""]
        assert mae(rows[label][test]) == pytest.approx(statistics.fmean(abs(p - t) for t, p in pairs), abs=0.05)
