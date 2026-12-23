"""Tests for food_finetuned_package: reading the runner's CGMacros scores.txt, on its real line format."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from food_finetuned_package import cgm_lines  # noqa: E402

TXT = """== all meals (n=1352)
  guess the mean                     MAE  27.6 [26.4, 29.2]  median err  26.5
  finetune-small-mm-all-v1 (+ MM-Food 82k) MAE  33.1 [31.6, 34.9]  median err  32.8  bias  -17.1  Spearman 0.04
  Qwen4-35B-A3B                      MAE  29.7 [28.2, 31.6]  median err  24.0  bias  -14.3  Spearman 0.33
  DeepSeek V4.1 Flash                MAE  32.2 [30.7, 34.2]  median err  24.0  bias   -9.0  Spearman 0.32
== self-chosen meals (n=516)
  guess the mean                     MAE  29.4 [26.4, 33.0]  median err  20.0
  finetune-small-mm-all-v1 (+ MM-Food 82k) MAE  26.4 [23.4, 30.2]  median err  18.9  bias   -5.2  Spearman 0.35
  Qwen4-35B-A3B                      MAE  27.3 [24.2, 30.9]  median err  19.0  bias   -1.1  Spearman 0.41
"""


def test_reads_each_section_and_row():
    c = cgm_lines(TXT, "finetune-small-mm-all-v1")
    assert c["all meals"]["n"] == 1352 and c["self-chosen meals"]["n"] == 516
    assert c["all meals"]["model"] == {"mae": 33.1, "lo": 31.6, "hi": 34.9}
    assert c["all meals"]["guess"]["mae"] == 27.6 and c["all meals"]["qwen4"]["hi"] == 31.6
    assert c["self-chosen meals"]["model"]["mae"] == 26.4 and c["self-chosen meals"]["qwen4"]["lo"] == 24.2


def test_refuses_a_label_that_is_not_there():
    with pytest.raises(SystemExit, match="lacks \\['model'\\]"):
        cgm_lines(TXT, "finetune-small-recipes-v1")


def test_refuses_a_missing_section():
    with pytest.raises(SystemExit, match="self-chosen meals"):
        cgm_lines(TXT.split("== self-chosen")[0], "finetune-small-mm-all-v1")


def test_a_label_matches_only_its_own_row_not_a_longer_one():
    two = TXT.replace("  DeepSeek V4.1 Flash", "  finetune-small-mm-v1 (+ MM-Food)    ", 1) + \
        "  finetune-small-mm-v1 (+ MM-Food)  MAE  26.6 [23.5, 30.2]  median err  19.0\n"
    assert cgm_lines(two, "finetune-small-mm-all-v1")["all meals"]["model"]["mae"] == 33.1
    assert cgm_lines(two, "finetune-small-mm-v1")["all meals"]["model"]["mae"] == 32.2
    with pytest.raises(SystemExit, match="lacks"):
        cgm_lines(two, "finetune-small-mm")


def test_refuses_two_rows_for_one_model():
    dup = TXT.replace("  DeepSeek V4.1 Flash               ", "  finetune-small-mm-all-v1 (again)  ", 1)
    with pytest.raises(SystemExit, match="two rows"):
        cgm_lines(dup, "finetune-small-mm-all-v1")


# the shape score_food_onnx_unseen.py writes: per target the miss, its interval and what guessing the set's mean misses by
DFOOD = {"photos": 3280,
         "carbs": {"n": 3280, "mae": 17.04, "lo": 16.5, "hi": 17.6, "own_mean_guess_mae": 19.3},
         "fat": {"n": 3280, "mae": 8.1, "lo": 7.8, "hi": 8.4, "own_mean_guess_mae": 9.9},
         "protein": {"n": 3280, "mae": 7.0, "lo": 6.7, "hi": 7.3, "own_mean_guess_mae": 8.8},
         "kcal": {"n": 3280, "mae": 141.0, "lo": 136.0, "hi": 146.0, "own_mean_guess_mae": 170.0}}


def test_each_answer_carries_the_error_of_the_set_it_was_measured_on():
    from food_finetuned_package import errors

    e = errors(DFOOD, cgm_lines(TXT, "finetune-small-mm-all-v1"))
    assert set(e) == {"carbs_g", "fat_g", "protein_g", "kcal"}
    # carbohydrates: the phone-photo run, kept whole, and it is the row where the model loses to guessing
    assert e["carbs_g"] == {"mae": 33.1, "low": 31.6, "high": 34.9, "guess": 27.6,
                            "on": "CGMacros: 1352 weighed phone photos of ordinary people's own meals, "
                                  "never trained on"}
    assert e["carbs_g"]["mae"] > e["carbs_g"]["guess"]
    assert e["fat_g"] == {"mae": 8.1, "low": 7.8, "high": 8.4, "guess": 9.9,
                          "on": "DFood-TJ: 3,280 photos of Chinese dishes, never trained on"}
    assert e["kcal"]["mae"] == DFOOD["kcal"]["mae"] and e["protein_g"]["guess"] == 8.8


def test_weight_carries_no_error_because_neither_set_weighed_it():
    import anymodel_error as ae
    from food_finetuned_package import OUTPUTS, errors

    values = ae.attach([{"name": n, "unit": u, "low": 0, "high": h} for n, u, h in OUTPUTS],
                       errors(DFOOD, cgm_lines(TXT, "finetune-small-mm-all-v1")))
    bare = [v["name"] for v in values if "error" not in v]
    assert bare == ["mass_g"]
    assert [v["name"] for v in values] == [n for n, _, _ in OUTPUTS]
