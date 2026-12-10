"""food_encoder_heads.py: the labels it reads (Nutrition5k's per-ingredient rows, NutritionVerse ids, FPB grams) and,
with FOOD_DIR set, that every embedded photo of the real folders gets its label."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

pl = pytest.importorskip("polars")
pytest.importorskip("sklearn")
FOOD = Path(os.environ.get("FOOD_DIR", "/nonexistent"))
real = pytest.mark.skipif(not (FOOD / "nutrition5k/meta").is_dir(), reason="FOOD_DIR unset or missing: not tested")


def test_n5k_meta_sums_repeated_ingredients(tmp_path):
    from food_encoder_heads import n5k_meta
    meta = tmp_path / "nutrition5k" / "meta"
    meta.mkdir(parents=True)
    row = ["dish_1", "300.5", "193", "12.4", "28.2", "18.6",
           "ingr_1", "rice", "50", "65", "0.1", "14", "1.3",
           "ingr_2", "garlic", "2", "3", "0", "0.7", "0.1",
           "ingr_1", "rice", "10", "13", "0", "2.8", "0.3"]
    (meta / "dish_metadata_cafe1.csv").write_text(",".join(row) + "\n")
    got = n5k_meta(tmp_path)["dish_1"]
    assert (got["kcal"], got["mass"], got["fat"], got["carbs"], got["protein"]) == (300.5, 193.0, 12.4, 28.2, 18.6)
    assert got["parts"] == {"rice": 60.0, "garlic": 2.0}


def test_interval_holds_the_mean():
    import numpy as np
    from food_encoder_heads import interval
    e = np.array([1.0, -2.0, 3.0, -4.0, 5.0] * 10)
    lo, hi = interval(e)
    assert lo <= np.abs(e).mean() <= hi


@real
def test_every_photo_gets_its_label():
    from food_encoder_embed import photos
    from food_encoder_heads import labels
    sets = pl.DataFrame([{"set": s, "id": i} for s, i, _ in photos(FOOD)])
    lab = labels(FOOD, sets)
    assert lab.height == sets.height
    for s in ("n5k_train", "nv_train", "n5k_test", "nv_test"):
        part = lab.filter(pl.col("set") == s)
        assert part["carbs"].null_count() == 0 and part["mass"].null_count() == 0, s
    for s in ("fpb_train", "fpb_test"):
        part = lab.filter(pl.col("set") == s)
        assert part["mass"].null_count() == 0 and part["carbs"].null_count() == part.height, s
    assert lab.filter(pl.col("set") == "nv_train")["group"].n_unique() == 165


@real
def test_omnifood_split_is_fixed_and_labelled():
    from food_encoder_embed import omni_labels, omni_split, photos
    train, test = omni_split(FOOD)
    assert omni_split(FOOD) == (train, test) and len(test) == 60 and not set(train) & set(test)
    labs = omni_labels(FOOD)
    assert all(d in labs for d in train + test)
    assert all(0 < labs[d]["mass"] < 5000 and labs[d]["kcal"] < labs[d]["mass"] * 9.5 for d in test)  # kcal, not kJ
    from food_encoder_heads import labels
    sets = pl.DataFrame([{"set": s, "id": i} for s, i, _ in photos(FOOD, True) if s.startswith("omni")][:500])
    lab = labels(FOOD, sets)
    assert lab["carbs"].null_count() == 0 and (lab.filter(pl.col("set") == "omni_train")["group"].n_unique() * 2 == 
           lab.filter(pl.col("set") == "omni_train").height)
