"""Tests for anymodel_error_fill: the error written into a packaged model's anymodel.json from the files beside it."""
from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import anymodel_error_fill as fill  # noqa: E402

LAYOUT = tomllib.loads(fill.LAYOUT.read_text())
CGM = """== all meals (n=1352)
  guess the mean                     MAE  27.6 [26.4, 29.2]  median err  26.5
  finetune-small-mm-all-v1 (+ MM-Food 82k) MAE  33.1 [31.6, 34.9]  median err  32.8  bias  -17.1  Spearman 0.04
  Qwen4-35B-A3B                      MAE  29.7 [28.2, 31.6]  median err  24.0  bias  -14.3  Spearman 0.33
== self-chosen meals (n=516)
  guess the mean                     MAE  29.4 [26.4, 33.0]  median err  20.0
  finetune-small-mm-all-v1 (+ MM-Food 82k) MAE  26.4 [23.4, 30.2]  median err  18.9  bias   -5.2  Spearman 0.35
  Qwen4-35B-A3B                      MAE  27.3 [24.2, 30.9]  median err  19.0  bias   -1.1  Spearman 0.41
"""
FOOD_VALUES = [{"name": n, "unit": u, "low": 0, "high": h} for n, u, h in
               (("mass_g", "g", 5000), ("kcal", "kcal", 10000), ("carbs_g", "g", 1000),
                ("protein_g", "g", 1000), ("fat_g", "g", 1000))]


def nutrient(mae, guess):
    return {"n": 3280, "mae": mae, "lo": mae - 0.5, "hi": mae + 0.5, "own_mean_guess_mae": guess}


def food_dir(tmp_path: Path) -> Path:
    d = tmp_path / "food"
    d.mkdir()
    (d / "anymodel.json").write_text(json.dumps({
        "file": "food_nutrition.onnx", "task": "food-estimate",
        "output": {"kind": "values", "tensor": "nutrition", "values": FOOD_VALUES}}))
    (d / "scores_dfood_tj_never_seen.json").write_text(json.dumps({
        "photos": 3280, "carbs": nutrient(17.3, 27.7), "fat": nutrient(8.1, 9.9),
        "protein": nutrient(6.2, 8.8), "kcal": nutrient(103.9, 170.0)}))
    return d


def face_dir(tmp_path: Path) -> Path:
    d = tmp_path / "face"
    d.mkdir()
    (d / "anymodel.json").write_text(json.dumps({
        "file": "faceage.onnx", "task": "face-age",
        "output": {"kind": "values", "tensor": "age_years",
                   "values": [{"name": "face_age", "unit": "years", "low": 0, "high": 100}]}}))
    (d / "scores.json").write_text(json.dumps({"faces": 4, "onnx_as_app": {"n": 4, "mae": [4.68, 4.49, 4.89]}}))
    (d / "appa_test.csv").write_text("id,age,onnx_app\n1,10,12\n2,20,21\n3,40,38\n4,70,66\n")
    return d


def test_the_dataset_file_gives_every_nutrient_it_measured_and_nothing_else(tmp_path):
    found, where = fill.errors_for(food_dir(tmp_path), LAYOUT, {}, None)
    assert set(found) == {"carbs_g", "fat_g", "protein_g", "kcal"}
    assert set(where.values()) == {"dfood-tj"}
    assert found["carbs_g"] == {"mae": 17.3, "low": 16.8, "high": 17.8, "guess": 27.7,
                                "on": "DFood-TJ: 3,280 photos of Chinese dishes, never trained on"}


def test_the_phone_photo_run_replaces_the_dataset_number_for_carbohydrates(tmp_path):
    d = food_dir(tmp_path)
    (tmp_path / "scores.txt").write_text(CGM)
    found, where = fill.errors_for(d, LAYOUT, {"cgmacros": tmp_path / "scores.txt"}, "finetune-small-mm-all-v1")
    assert where == {"carbs_g": "cgmacros", "fat_g": "dfood-tj", "protein_g": "dfood-tj", "kcal": "dfood-tj"}
    assert found["carbs_g"] == {"mae": 33.1, "low": 31.6, "high": 34.9, "guess": 27.6,
                                "on": "CGMacros: 1,352 weighed phone photos of ordinary people's own meals, "
                                      "never trained on"}
    # the number that replaced the dataset one is the worse one, which is the point of replacing it
    assert found["carbs_g"]["mae"] > 17.3


def test_the_face_error_comes_with_the_guess_computed_from_the_table_beside_it(tmp_path):
    found, _ = fill.errors_for(face_dir(tmp_path), LAYOUT, {}, None)
    ages = [10, 20, 40, 70]
    mean = sum(ages) / len(ages)
    assert found["face_age"]["mae"] == 4.68 and found["face_age"]["high"] == 4.89
    assert found["face_age"]["guess"] == round(sum(abs(a - mean) for a in ages) / len(ages), 3)
    assert found["face_age"]["on"] == "APPA-REAL test faces, run as the app runs it: 4 faces"


def test_nothing_is_written_without_write(tmp_path, monkeypatch, capsys):
    d = food_dir(tmp_path)
    before = (d / "anymodel.json").read_text()
    monkeypatch.setattr(sys, "argv", ["fill", "--dir", str(d)])
    fill.main()
    assert (d / "anymodel.json").read_text() == before
    assert "nothing written" in capsys.readouterr().out


def test_write_keeps_the_rest_of_the_manifest_and_leaves_the_unmeasured_value_bare(tmp_path, monkeypatch):
    d = food_dir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["fill", "--dir", str(d), "--write"])
    fill.main()
    got = json.loads((d / "anymodel.json").read_text())
    assert got["file"] == "food_nutrition.onnx" and got["output"]["tensor"] == "nutrition"
    assert [v["name"] for v in got["output"]["values"]] == [v["name"] for v in FOOD_VALUES]
    bare = [v["name"] for v in got["output"]["values"] if "error" not in v]
    assert bare == ["mass_g"]
    assert got["output"]["values"][1]["error"]["mae"] == 103.9


def test_writing_twice_refuses_unless_replace_is_asked_for(tmp_path, monkeypatch):
    d = food_dir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["fill", "--dir", str(d), "--write"])
    fill.main()
    with pytest.raises(ValueError, match="already carries"):
        fill.main()
    monkeypatch.setattr(sys, "argv", ["fill", "--dir", str(d), "--write", "--replace"])
    fill.main()
    assert json.loads((d / "anymodel.json").read_text())["output"]["values"][2]["error"]["mae"] == 17.3


def test_a_scores_file_that_lives_elsewhere_must_be_given(tmp_path, monkeypatch):
    d = food_dir(tmp_path)
    (tmp_path / "scores.txt").write_text(CGM)
    monkeypatch.setattr(sys, "argv", ["fill", "--dir", str(d), "--source",
                                      f"cgmacros={tmp_path / 'scores.txt'}"])
    with pytest.raises(SystemExit, match="--label"):
        fill.main()


def test_a_path_the_scores_file_does_not_have_is_refused(tmp_path):
    d = food_dir(tmp_path)
    scores = json.loads((d / "scores_dfood_tj_never_seen.json").read_text())
    del scores["carbs"]["own_mean_guess_mae"]
    (d / "scores_dfood_tj_never_seen.json").write_text(json.dumps(scores))
    with pytest.raises(KeyError, match="own_mean_guess_mae"):
        fill.errors_for(d, LAYOUT, {}, None)


def test_a_missing_table_for_the_guess_is_said_and_not_skipped(tmp_path):
    d = face_dir(tmp_path)
    (d / "appa_test.csv").unlink()
    with pytest.raises(FileNotFoundError, match="appa_test.csv"):
        fill.errors_for(d, LAYOUT, {}, None)


def test_at_reads_a_list_by_index_and_refuses_what_is_not_a_number():
    block = {"mae": [4.68, 4.49, 4.89], "name": "appa"}
    assert fill.at(block, "mae.1") == 4.49
    for bad in ("mae.9", "name", "mae.x", "nope"):
        with pytest.raises(KeyError):
            fill.at(block, bad)


def test_words_fills_counts_with_their_thousands():
    assert fill.words("{photos} photos, {a.b} each", {"photos": 3280, "a": {"b": 1.5}}) == "3,280 photos, 1.5 each"


def n5k_dir(tmp_path: Path) -> Path:
    d = tmp_path / "n5k"
    d.mkdir()
    (d / "anymodel.json").write_text(json.dumps({
        "file": "f.onnx", "task": "food-estimate", "output": {"kind": "values", "values": FOOD_VALUES}}))
    (d / "scores.json").write_text(json.dumps({
        "mass": {"mae": 29.0, "mean_guess_mae": 117.8}, "kcal": {"mae": 56.3, "mean_guess_mae": 173.9},
        "carbs": {"mae": 5.7, "mean_guess_mae": 13.3}, "protein": {"mae": 4.5, "mean_guess_mae": 15.1},
        "fat": {"mae": 5.1, "mean_guess_mae": 11.7},
        "test": "Nutrition5k, 60 held-out dishes (overhead photo)"}))
    return d


def test_a_held_out_run_is_shown_in_the_words_its_own_file_uses(tmp_path):
    found, where = fill.errors_for(n5k_dir(tmp_path), LAYOUT, {}, None)
    assert set(where.values()) == {"nutrition5k-heldout"}
    assert found["mass_g"] == {"mae": 29.0, "guess": 117.8, "on": "Nutrition5k, 60 held-out dishes (overhead photo)"}
    assert "low" not in found["carbs_g"]  # that run kept no interval, and none is invented


def test_two_runs_write_a_file_of_one_name_and_each_source_reads_only_its_own(tmp_path):
    """The face-age scores.json and the held-out food one are both `scores.json`: neither may read the other."""
    found, where = fill.errors_for(face_dir(tmp_path), LAYOUT, {}, None)
    assert where == {"face_age": "appa-real"}
    found, where = fill.errors_for(n5k_dir(tmp_path), LAYOUT, {}, None)
    assert "face_age" not in found and set(where.values()) == {"nutrition5k-heldout"}
