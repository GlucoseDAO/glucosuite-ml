"""food_encoder_heads.py: the labels it reads (Nutrition5k's per-ingredient rows, NutritionVerse ids, FPB grams) and,
with FOOD_DIR set, that every embedded photo of the real folders gets its label."""
from __future__ import annotations

import csv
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


def truths(root: Path, body: str) -> Path:
    path = root / "truths.csv"
    path.write_text(body)
    return path


def emb_build(root: Path, name: str, rows: list[tuple[str, str]], width: int = 2, manifest: dict | None = None):
    import json as _json
    folder = root / name
    folder.mkdir(parents=True)
    table = pl.DataFrame({"set": [s for s, _ in rows], "id": [i for _, i in rows],
                          **{f"emb_{k}": [float(k)] * len(rows) for k in range(width)}})
    table.write_parquet(folder / "embeddings.parquet")
    (folder / "manifest.json").write_text(_json.dumps(manifest or {"model": "m", "revision": None,
                                                                   "pooling": "cls+mean", "dim": width,
                                                                   "precision": "float32"}))
    return folder / "embeddings.parquet"


def test_extra_truths_keep_an_empty_cell_as_a_target_that_set_does_not_give(tmp_path):
    from food_encoder_heads import extra_truths
    got = extra_truths(truths(tmp_path, "set,id,carbs,mass\ndanish_plain,d/1,19.3,\ndanish_plain,d/2,2.8,280\n"))
    assert got[("danish_plain", "d/1")] == {"carbs": 19.3, "mass": None}
    assert got[("danish_plain", "d/2")]["mass"] == 280.0


def test_an_extra_set_may_not_call_itself_training(tmp_path):
    from food_encoder_heads import extra_truths
    with pytest.raises(SystemExit, match="never trained on"):
        extra_truths(truths(tmp_path, "set,id,carbs\ndanish_train,d/1,19.3\n"))


def test_extra_truths_naming_no_target_are_refused(tmp_path):
    from food_encoder_heads import extra_truths
    with pytest.raises(SystemExit, match="names no target"):
        extra_truths(truths(tmp_path, "set,id,sweetness\ndanish_plain,d/1,3\n"))


def test_two_builds_of_one_model_are_read_as_one_table(tmp_path):
    from food_encoder_heads import read_embeddings
    a = emb_build(tmp_path, "a", [("n5k_train", "d1"), ("n5k_test", "t1")])
    b = emb_build(tmp_path, "b", [("danish_plain", "p/1"), ("danish_ref", "p/1")])
    table = read_embeddings([a, b])
    assert sorted(table["set"].unique()) == ["danish_plain", "danish_ref", "n5k_test", "n5k_train"]
    assert len(table) == 4


def test_builds_of_different_models_are_not_mixed(tmp_path):
    from food_encoder_heads import read_embeddings
    a = emb_build(tmp_path, "a", [("n5k_train", "d1")])
    b = emb_build(tmp_path, "b", [("danish_plain", "p/1")],
                  manifest={"model": "other", "revision": None, "pooling": "cls+mean", "dim": 2,
                            "precision": "float32"})
    with pytest.raises(SystemExit, match="do not mix builds"):
        read_embeddings([a, b])


def test_a_photo_in_two_builds_is_refused(tmp_path):
    from food_encoder_heads import read_embeddings
    a = emb_build(tmp_path, "a", [("n5k_test", "t1")])
    b = emb_build(tmp_path, "b", [("n5k_test", "t1")])
    with pytest.raises(SystemExit, match="more than one"):
        read_embeddings([a, b])


def test_an_extra_set_gets_its_truths_as_its_labels(tmp_path):
    from food_encoder_heads import labels
    sets = pl.DataFrame({"set": ["danish_plain", "danish_ref"], "id": ["p/1", "p/1"]})
    extra = {("danish_plain", "p/1"): {"carbs": 19.3, "mass": None},
             ("danish_ref", "p/1"): {"carbs": 19.3, "mass": None}}
    got = labels(tmp_path, sets, extra)
    assert got["carbs"].to_list() == [19.3, 19.3]
    assert got["mass"].to_list() == [None, None]
    assert got["group"].to_list() == ["p/1", "p/1"]


def test_each_pool_and_test_is_written_again_as_one_row_per_dish(tmp_path):
    from food_encoder_heads import write_views
    preds = [
        {"pool": "all", "test": "danish_plain", "dish": "d/1", "target": "carbs", "pred": 20.0, "truth": 19.3},
        {"pool": "all", "test": "danish_plain", "dish": "d/1", "target": "mass", "pred": 300.0, "truth": 280.0},
        {"pool": "all", "test": "danish_ref", "dish": "d/1", "target": "carbs", "pred": 18.0, "truth": 19.3},
        {"pool": "n5k", "test": "danish_plain", "dish": "d/1", "target": "carbs", "pred": 25.0, "truth": 19.3},
        {"pool": "n5k", "test": "n5k_test", "dish": "x", "target": "carbs_from_parts", "pred": 9.0, "truth": 8.0},
    ]
    written = write_views(preds, tmp_path)
    assert sorted(str(p.relative_to(tmp_path)) for p in written) == [
        "all/danish_plain/predictions.csv", "all/danish_ref/predictions.csv", "n5k/danish_plain/predictions.csv"]
    rows = list(csv.DictReader((tmp_path / "all/danish_plain/predictions.csv").open()))
    assert rows == [{"id": "d/1", "mass": "280.0", "pred_mass": "300.0", "carbs": "19.3", "pred_carbs": "20.0"}]


def test_the_two_views_written_this_way_can_be_compared_meal_by_meal(tmp_path):
    """The whole point of the view files: food_paired_compare.py reads them with nothing in between."""
    import importlib.util
    from food_encoder_heads import write_views
    preds = []
    for dish, plain, ref in (("d/1", 25.0, 20.0), ("d/2", 40.0, 35.0), ("d/3", 10.0, 12.0)):
        truth = {"d/1": 19.3, "d/2": 38.0, "d/3": 11.0}[dish]
        preds.append({"pool": "all", "test": "plain", "dish": dish, "target": "carbs", "pred": plain, "truth": truth})
        preds.append({"pool": "all", "test": "ref", "dish": dish, "target": "carbs", "pred": ref, "truth": truth})
    write_views(preds, tmp_path)
    spec = importlib.util.spec_from_file_location("cmp", Path(__file__).with_name("food_paired_compare.py"))
    cmp_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cmp_mod)
    rows = cmp_mod.compare(tmp_path / "all/plain", {"ref": tmp_path / "all/ref"}, ("carbs",), draws=200, seed=0)
    by_name = {r["model"]: r for r in rows}
    assert by_name["<ref>"]["n"] == 3
    # the reference-object view is nearer the truth on two dishes of three, so its error is the lower one
    assert by_name["ref"]["mae"] < by_name["<ref>"]["mae"]
