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


def test_mm_food_keeps_a_plates_views_in_one_group(tmp_path):
    """Several photos of one rendered scene share a group, so the split cannot put one view in the fit set and
    another in the held-back set, which would let the model see the plate it is judged on."""
    from PIL import Image

    from finetune_food_encoder import mm_food
    (tmp_path / "img").mkdir()
    rows = [("s0_v0", "s0"), ("s0_v1", "s0"), ("s1_v0", "s1")]
    for i, _ in rows:
        Image.new("RGB", (64, 64)).save(tmp_path / "img" / f"{i}.jpg")
    (tmp_path / "labels.csv").write_text("id,group,mass,kcal,carbs,protein,fat\n"
                                         + "".join(f"{i},{g},100,200,10,5,3\n" for i, g in rows))
    frame, _ = mm_food(tmp_path, "nvsynth")
    assert frame["group"].to_list() == ["nvsynth/s0", "nvsynth/s0", "nvsynth/s1"]


def test_a_dataset_added_does_not_move_another_datasets_held_back_dishes(tmp_path):
    """The point of splitting each dataset on its own: a run with rendered photos added and the real-only run it is
    compared with must fit on the same real dishes, or the comparison measures the split as well as the data."""
    from finetune_food_encoder import held_back
    real_sets = ["n5k_train"] * 60
    real_groups = [f"d{i // 3}" for i in range(60)]  # 20 real dishes, 3 photos each
    alone = held_back(real_sets, real_groups, 0.1, 7)
    added_sets = real_sets + ["nvsynth_train"] * 120
    added_groups = real_groups + [f"s{i // 12}" for i in range(120)]
    both = held_back(added_sets, added_groups, 0.1, 7)
    assert {g for s, g in both if s == "n5k_train"} == {g for s, g in alone}
    assert len({g for s, g in both if s == "nvsynth_train"}) == 1  # a tenth of 10 scenes
    assert all(s in {"n5k_train", "nvsynth_train"} for s, _ in both)


def test_held_back_tells_apart_two_datasets_with_the_same_dish_name(tmp_path):
    """Two datasets may both name a dish `d0`; held_back keys on the pair, so holding one back does not hold the
    other's back with it."""
    from finetune_food_encoder import held_back
    sets = ["a_train"] * 30 + ["b_train"] * 30
    groups = [f"d{i % 10}" for i in range(30)] + [f"d{i % 10}" for i in range(30)]
    held = held_back(sets, groups, 0.1, 7)
    assert len(held) == 2 and len({s for s, _ in held}) == 2


def test_only_keeps_the_named_training_sets_and_refuses_a_name_with_no_photos():
    """`--only` is how a model is fitted on one source alone, to see what it carries to food of another kind. A
    misspelled name must stop the run: silently training on everything would answer a different question."""
    import polars as pl

    from finetune_food_encoder import keep_only
    train = pl.DataFrame({"set": ["n5k_train"] * 3 + ["nvsynth_train"] * 2,
                          "id": list("abcde"), "group": list("abcde")})
    kept = keep_only(train, ["nvsynth_train"])
    assert kept["id"].to_list() == ["d", "e"] and set(kept["set"]) == {"nvsynth_train"}
    assert keep_only(train, ["nvsynth_train", "n5k_train"]).height == 5
    with pytest.raises(SystemExit, match="names no training set here"):
        keep_only(train, ["nvsynth-train"])


def test_the_sets_scored_are_test_photos_and_never_a_left_out_training_split():
    """A run fitted with `--only` leaves other datasets' training splits untrained. Those are not held-back sets:
    scoring them put a hundred thousand photos through the processor one at a time, eight hours after the fitting
    had finished, and would have filled `scores.json` with numbers that read like a held-back result."""
    from finetune_food_encoder import test_sets
    everything = ["n5k_train", "n5k_test", "nv_train", "nv_test", "nvsynth_train", "omni_test"]
    assert test_sets(everything, ["nvsynth_train"]) == ["n5k_test", "nv_test", "omni_test"]
    assert test_sets(everything, ["n5k_train", "nv_train", "nvsynth_train"]) == ["n5k_test", "nv_test", "omni_test"]


def test_a_test_set_the_run_trained_on_is_not_scored_as_held_back():
    """Were a set ever both trained on and scored, its number would be the model's memory, not its reach."""
    from finetune_food_encoder import test_sets
    assert test_sets(["n5k_test", "nv_test"], ["n5k_test"]) == ["nv_test"]
