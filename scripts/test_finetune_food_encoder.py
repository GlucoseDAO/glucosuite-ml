"""finetune_food_encoder.py: the dish split and the target scaling, on inputs whose answer is known."""
import numpy as np
import pytest

pytest.importorskip("polars")


def test_split_keeps_whole_dishes_and_is_fixed():
    from finetune_food_encoder import split_groups
    groups = [f"d{i // 3}" for i in range(60)]  # 20 dishes, 3 photos each
    held = split_groups(groups, 0.1, 7)
    assert held == split_groups(groups, 0.1, 7) and len(held) == 2 and held <= set(groups)
    photos_held = [g for g in groups if g in held]
    assert len(photos_held) == 6  # every photo of a held dish goes with it


def test_target_scale_ignores_unknown_values():
    from finetune_food_encoder import target_scale
    y = np.array([[100.0, np.nan], [300.0, 10.0], [np.nan, 30.0]])
    mu, sd = target_scale(y)
    assert mu[0] == pytest.approx(np.log1p([100, 300]).mean()) and mu[1] == pytest.approx(np.log1p([10, 30]).mean())
    assert (sd > 0).all()
    const = target_scale(np.array([[5.0], [5.0]]))[1]
    assert const[0] == 1.0  # a constant column is not divided by zero


def test_mm_food_reads_fetchers_output_and_refuses_a_missing_photo(tmp_path):
    """A folder written by fetch_mm_food_photos.py's own label and shrink code, read back as training rows."""
    import csv
    import io

    from PIL import Image

    from fetch_mm_food_photos import parse_labels, shrink
    from finetune_food_encoder import mm_food
    row = {"portion_size": '["chicken:300g"]',
           "nutritional_profile": '{"fat_g":25.0,"protein_g":30.0,"calories_kcal":400,"carbohydrate_g":15.0}'}
    lab = parse_labels(row)
    (tmp_path / "img").mkdir()
    buf = io.BytesIO()
    Image.new("RGB", (800, 600)).save(buf, "PNG")
    (tmp_path / "img" / "17.jpg").write_bytes(shrink(buf.getvalue()))
    with (tmp_path / "labels.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "mass", "kcal", "carbs", "protein", "fat", "dish", "food_type", "url"])
        w.writerow([17, lab["mass"], lab["kcal"], lab["carbs"], lab["protein"], lab["fat"], "Fried Chicken", "Restaurant food", "u"])
        w.writerow([18, "", 100, 20, 1, 0, "Rice", "Homemade food", "u"])
    with pytest.raises(SystemExit, match="1 photos missing"):
        mm_food(tmp_path)
    (tmp_path / "img" / "18.jpg").write_bytes((tmp_path / "img" / "17.jpg").read_bytes())
    frame, path = mm_food(tmp_path)
    assert frame["set"].to_list() == ["mm_train"] * 2 and frame["group"].to_list() == ["mm/17", "mm/18"]
    first = frame.row(0, named=True)
    assert {k: first[k] for k in ("mass", "kcal", "carbs", "protein", "fat")} == lab
    assert frame["mass"][1] is None and set(path) == {("mm_train", "17"), ("mm_train", "18")}


def test_mm_food_names_a_recipe_folder_and_drops_near_duplicates(tmp_path):
    """A recipe folder (fetch_recipe_photos.py's shape) under its own set name, a near-duplicate id left out, and an id
    to drop the folder does not hold refused rather than ignored."""
    from PIL import Image

    from finetune_food_encoder import mm_food
    (tmp_path / "img").mkdir()
    rows = [("fc1", "", 170.9, 37.1, 3.2, 2.5), ("fc2", "", 500, 60, 20, 18), ("fc3", "", 90, 10, 2, 4)]
    for r in rows:
        Image.new("RGB", (64, 64)).save(tmp_path / "img" / f"{r[0]}.jpg")
    (tmp_path / "labels.csv").write_text("id,mass,kcal,carbs,protein,fat,dish,source,url\n"
                                         + "".join(",".join(map(str, r)) + ",d,food.com,u\n" for r in rows))
    frame, path = mm_food(tmp_path, "foodcom", frozenset({"fc2"}))
    kept = [r[0] for r in rows if r[0] != "fc2"]
    assert frame["id"].to_list() == kept
    assert set(frame["set"]) == {"foodcom_train"} and frame["group"].to_list() == [f"foodcom/{i}" for i in kept]
    assert set(path) == {("foodcom_train", i) for i in kept} and all(p.is_file() for p in path.values())
    assert frame["mass"].null_count() == len(kept)
    with pytest.raises(SystemExit, match="ids to drop not in labels.csv"):
        mm_food(tmp_path, "foodcom", frozenset({"fc9"}))
