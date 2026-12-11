import csv
import json

import polars as pl

from fetch_recipe_photos import check, datahive_labels, datahive_rows, foodcom_rows


def nutrients(kcal, carbs, protein, fat):
    return json.dumps({"ENERC_KCAL": {"quantity": kcal}, "CHOCDF": {"quantity": carbs},
                       "PROCNT": {"quantity": protein}, "FAT": {"quantity": fat}})


def test_check_reasons_and_edges():
    ok = {"kcal": 300.0, "carbs": 30.0, "protein": 10.0, "fat": 12.0}
    assert check(ok) is None
    assert check({**ok, "kcal": 20.0}) is None and check({**ok, "kcal": 2500.0}) is None
    assert check({**ok, "kcal": 19.9}) == "kcal per serving out of range"
    assert check({**ok, "fat": -1.0}) == "negative fat"
    assert check({**ok, "carbs": None}) == "no carbs"
    assert check({**ok, "protein": float("nan")}) == "no protein"


def test_datahive_divides_by_servings():
    totals = (1200.0, 120.0, 40.0, 48.0)
    row = {"servings": "4", "total_nutrients": nutrients(*totals), "total_weight_g": "1000"}
    lab, bad = datahive_labels(row)
    assert bad is None
    assert [lab[k] * 4 for k in ("kcal", "carbs", "protein", "fat")] == list(totals)
    assert lab["mass"] * 4 == 1000.0
    assert datahive_labels({**row, "servings": "21"}) == (None, "servings missing or over 20")
    assert datahive_labels({**row, "servings": ""}) == (None, "servings missing or over 20")
    assert datahive_labels({**row, "total_nutrients": "{}"}) == (None, "nutrients unreadable")
    assert datahive_labels({**row, "total_weight_g": ""})[0]["mass"] is None


def test_datahive_rows_counts_every_left_out_row(tmp_path):
    p = tmp_path / "t.csv"
    rows = [
        {"recipe_name": "a", "source": "x", "image_url": "http://a", "servings": "2",
         "total_nutrients": nutrients(800, 80, 30, 20), "total_weight_g": "600"},
        {"recipe_name": "b", "source": "x", "image_url": "http://a", "servings": "2",
         "total_nutrients": nutrients(800, 80, 30, 20), "total_weight_g": "600"},
        {"recipe_name": "c", "source": "x", "image_url": "", "servings": "2",
         "total_nutrients": nutrients(800, 80, 30, 20), "total_weight_g": "600"},
        {"recipe_name": "d", "source": "x", "image_url": "http://d", "servings": "1",
         "total_nutrients": nutrients(5000, 80, 30, 20), "total_weight_g": "600"},
    ]
    with p.open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out, why = datahive_rows(p)
    assert [r["dish"] for r in out] == ["a"]
    assert len(out) + sum(why.values()) == len(rows)
    assert why == {"photo repeated": 1, "no photo": 1, "kcal per serving out of range": 1}


def test_foodcom_rows_keep_per_serving_values(tmp_path):
    p = tmp_path / "r.parquet"
    rows = [
        {"RecipeId": 38.0, "Name": "a", "Images": ["http://a.jpg", "http://b.jpg"], "RecipeServings": 4.0,
         "Calories": 170.9, "CarbohydrateContent": 37.1, "ProteinContent": 3.2, "FatContent": 2.5},
        {"RecipeId": 39.0, "Name": "b", "Images": [], "RecipeServings": 4.0,
         "Calories": 170.9, "CarbohydrateContent": 37.1, "ProteinContent": 3.2, "FatContent": 2.5},
        {"RecipeId": 40.0, "Name": "c", "Images": ["http://c.jpg"], "RecipeServings": None,
         "Calories": 170.9, "CarbohydrateContent": 37.1, "ProteinContent": 3.2, "FatContent": 2.5},
        {"RecipeId": 41.0, "Name": "d", "Images": ["http://d.jpg"], "RecipeServings": 2.0,
         "Calories": 170.9, "CarbohydrateContent": -1.0, "ProteinContent": 3.2, "FatContent": 2.5},
    ]
    pl.DataFrame(rows).write_parquet(p)
    out, why = foodcom_rows(p)
    assert [(r["id"], r["url"], r["carbs"], r["mass"]) for r in out] == [("fc38", "http://a.jpg", 37.1, None)]
    assert len(out) + sum(why.values()) == len(rows)
    assert why == {"no photo": 1, "servings missing or over 20": 1, "negative carbs": 1}
