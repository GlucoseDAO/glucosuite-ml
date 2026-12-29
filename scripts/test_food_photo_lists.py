"""food_photo_lists: each set's truths and groups on small folders built here, the recipe draw against the run's
own split, and OmniFood8K against the split the fine-tunes were scored on (real data, skipped without FOOD_DIR)."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import pytest

pl = pytest.importorskip("polars")
from PIL import Image  # noqa: E402

import food_photo_lists as fl  # noqa: E402

FOOD = Path(os.environ.get("FOOD_DIR", "/nonexistent"))


def photo(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 4)).save(path)
    return path


def read(out: Path) -> list[dict]:
    return list(csv.DictReader((out / "list.csv").open()))


def test_mensa_sums_a_plates_items_and_leaves_plain_water_out(tmp_path):
    (tmp_path / "labels_flat.csv").write_text(
        "image,food,portion\n001.jpg,Soup,266\n001.jpg,Water,338\n001.jpg,Bread,58\n002.jpg,water ,200\n"
        "002.jpg,Watermelon,150\n002.jpg,Pear juice,200\n")
    for i in ("001", "002"):
        photo(tmp_path / "GT_Mensa_2025" / "resized_images" / f"{i}.jpg")
    rows, manifest = fl.mensa(tmp_path)
    fl.write(tmp_path / "out", rows, manifest)
    got = {r["id"]: float(r["mass"]) for r in read(tmp_path / "out")}
    assert got == {"001": 266 + 58, "002": 150 + 200}
    assert manifest["dropped"] == {"items of plain water left out of the plate's mass": 2}


def test_simplefood45_groups_an_items_photos_and_keeps_mass_and_kcal(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "metadata.csv").write_text(
        "file_name,label,weight_g,volume_ml,energy_kcal\na1.jpg,bagel,98.0,299,258.7\na2.jpg,bagel,98.0,299,258.7\n"
        "b1.jpg,bagel,105.0,310,277.2\nc1.jpg,pizza,,,\n")
    for n in ("a1", "a2", "b1", "c1"):
        photo(tmp_path / "data" / f"{n}.jpg")
    rows, manifest = fl.simplefood45(tmp_path)
    fl.write(tmp_path / "out", rows, manifest)
    got = read(tmp_path / "out")
    assert [r["group"] for r in got] == ["bagel_105g", "bagel_98g", "bagel_98g"]
    assert [r["id"] for r in got] == ["bagel_105g/b1", "bagel_98g/a1", "bagel_98g/a2"]
    assert [float(r["kcal"]) for r in got] == [277.2, 258.7, 258.7] and "carbs" not in got[0]
    assert json.loads((tmp_path / "out" / "manifest.json").read_text())["groups"] == 2
    assert manifest["dropped"] == {"photos with no weight": 1}


def test_nutriconv_reads_its_semicolon_table(tmp_path):
    (tmp_path / "labels.csv").write_text("0;0;Porridge_BABY_;50\n7;2;Apple_;125.5\n")
    for i in (0, 7):
        photo(tmp_path / "images" / f"{i}.jpg")
    rows, _ = fl.nutriconv(tmp_path)
    assert [(r["id"], r["mass"], r["food"], r["path"].name) for r in rows] == [
        ("nc000", 50.0, "Porridge_BABY", "0.jpg"), ("nc007", 125.5, "Apple", "7.jpg")]


def test_write_refuses_a_missing_photo_and_an_id_listed_twice(tmp_path):
    p = photo(tmp_path / "a.jpg")
    with pytest.raises(SystemExit, match="missing"):
        fl.write(tmp_path / "o1", [{"id": "a", "path": tmp_path / "b.jpg", "group": "a", "mass": 1}], {})
    with pytest.raises(SystemExit, match="twice"):
        fl.write(tmp_path / "o2", [{"id": "a", "path": p, "group": "a", "mass": 1}] * 2, {})


def test_cgmacros_keeps_logged_meals_and_self_chosen_drops_the_shared_study_meals(tmp_path):
    food, meals = tmp_path / "food", tmp_path / "meals.parquet"
    table = [(s, m, c, 10.0, 5.0, 2.0) for s, m, c in
             [(1, 0, 66.0), (2, 0, 66.0), (3, 0, 66.0), (1, 1, 40.0), (2, 1, None), (3, 1, 25.0)]]
    pl.DataFrame(table, schema=["subject", "meal", "carbs", "protein", "fat", "fiber"], orient="row").with_columns(
        kcal=pl.col("carbs") * 4).write_parquet(meals)
    (food / "cgmacros").mkdir(parents=True)
    names = [f"cgm_{s:03d}_{m:04d}" for s, m, *_ in table]
    (food / "cgmacros" / "estimates.csv").write_text("dish,subject,meal\n" + "".join(f"{n},0,0\n" for n in names))
    for n in names:
        photo(food / "cgmacros" / "img" / n / "rgb.png")
    every, m_all = fl.cgmacros(food, meals, self_chosen=False)
    mine, m_self = fl.cgmacros(food, meals, self_chosen=True)
    assert {r["id"] for r in every} == set(names) - {"cgm_002_0001"}
    assert {r["id"] for r in mine} == {"cgm_001_0001", "cgm_003_0001"}
    assert m_all["dropped"] == {"no logged carbs": 1} and sum(m_self["dropped"].values()) == 4
    assert {r["id"]: r["carbs"] for r in every}["cgm_001_0001"] == 40.0 and every[0]["group"].startswith("cgm_")


def recipe_folder(root: Path, name: str, n: int) -> Path:
    folder = root / name
    rows = [{"id": f"{name[:2]}{i}", "mass": "", "kcal": 100 + i, "carbs": i, "protein": 1, "fat": 2,
             "dish": "x", "source": "s", "url": "u"} for i in range(n)]
    for r in rows:
        photo(folder / "img" / f"{r['id']}.jpg")
    with open(folder / "labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return folder


def test_recipes_draws_only_what_the_run_held_back_and_never_a_fitted_or_dropped_photo(tmp_path):
    from finetune_food_encoder import held_back, mm_food
    fc, dh = recipe_folder(tmp_path, "foodcom", 200), recipe_folder(tmp_path, "datahive", 120)
    extras = [f"foodcom={fc}", f"datahive={dh}"]
    manifest = tmp_path / "run" / "manifest.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps({"extra": extras, "drop": ["fo3"], "seed": 7}))
    rows, info = fl.recipes(extras, ["fo3"], manifest, per_set=8, seed=0)
    frame, _ = mm_food(fc, "foodcom", frozenset({"fo3"}))
    held = {g.split("/", 1)[1] for _, g in held_back(frame["set"].to_list(), frame["group"].to_list(), 0.1, 7)}
    drawn_fc = {r["id"] for r in rows if r["id"].startswith("fo")}
    assert len(drawn_fc) == 8 and drawn_fc <= held and "fo3" not in drawn_fc
    assert info["check"]["foodcom"] == {"photos": 199, "held_back": 20, "fitted": 179, "drawn": 8,
                                        "drawn_and_fitted_or_dropped": 0}
    assert info["check"]["datahive"]["held_back"] == 12
    assert {r["id"]: r["carbs"] for r in rows}[sorted(drawn_fc)[0]] == float(sorted(drawn_fc)[0][2:])
    again, _ = fl.recipes(extras[::-1], ["fo3"], manifest, per_set=8, seed=0)
    assert [r["id"] for r in again] == [r["id"] for r in rows]


def test_recipes_refuses_folders_the_run_did_not_train_with(tmp_path):
    fc = recipe_folder(tmp_path, "foodcom", 20)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"extra": [f"foodcom={fc}"], "drop": [], "seed": 7}))
    with pytest.raises(SystemExit, match="differ"):
        fl.recipes([f"foodcom={fc}"], ["fo1"], manifest, per_set=2, seed=0)


@pytest.mark.skipif(not (FOOD / "omnifood8k").is_dir(), reason="FOOD_DIR unset or missing: not tested")
def test_omnifood_is_the_fine_tunes_test_split_and_its_ingredient_sum_is_not_a_plate_mass(tmp_path):
    pytest.importorskip("fastexcel")  # OmniFood8K's sheet is .xlsx
    from food_encoder_embed import omni_split
    rows, manifest = fl.omnifood(FOOD)
    assert sorted(int(r["id"]) for r in rows) == omni_split(FOOD)[1] and len(rows) == 60
    assert all("mass" not in r and r["ingredient_mass"] > 0 and r["carbs"] >= 0 for r in rows)
    fl.write(tmp_path / "out", rows, manifest)
    assert "mass" not in read(tmp_path / "out")[0]
