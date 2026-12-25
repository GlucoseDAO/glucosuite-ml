"""food_nvsynth_pack.py: the weight a scan's name carries, the per-gram table, and a scene's summed label."""
import csv

import pytest


def test_a_scans_name_gives_its_food_and_its_weight():
    from food_nvsynth_pack import scan_weight
    assert scan_weight("id_104_chocolate_granola_bar_35g") == ("chocolate_granola_bar", 35.0)
    assert scan_weight("id_39_costco_california_sushi_roll_1_27g") == ("costco_california_sushi_roll_1", 27.0)
    assert scan_weight("id_13_salad_beef_strip_1g") == ("salad_beef_strip", 1.0)
    assert scan_weight("id_7_lasagna_120.5g") == ("lasagna", 120.5)


def test_a_scan_whose_name_carries_no_weight_is_refused():
    """Skipping it would leave the scene's weight lower than the picture shows, with nothing to say so."""
    from food_nvsynth_pack import Refused, scan_weight
    for bad in ("plate", "id_13_salad_beef_strip", "salad_beef_strip_12g"):
        with pytest.raises(Refused, match="does not carry its weight"):
            scan_weight(bad)


def _table(tmp_path, rows):
    """A dish table in NutritionVerse-Real's shape: per dish, up to two items with weight and nutrients."""
    cols = ["dish_id"]
    for i in (1, 2):
        cols += [f"food_item_type_{i}", f"food_weight_g_{i}", f"calories(kCal)_{i}", f"fat(g)_{i}",
                 f"carbohydrates(g)_{i}", f"protein(g)_{i}"]
    path = tmp_path / "dishes.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow(r + [""] * (len(cols) - len(r)))
    return path


def test_per_gram_is_the_row_divided_by_its_weight():
    """Computed from the fixture at run time, not copied: 92.04 kcal in 156 g is 0.59 kcal a gram."""
    import pathlib
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        path = _table(pathlib.Path(d), [[1, "red-apple", 156.0, 92.04, 0.312, 21.9336, 0.4212],
                                        [2, "red-apple", 78.0, 46.02, 0.156, 10.9668, 0.2106,
                                         "carrot", 9.0, 3.69, 0.0216, 0.8622, 0.0837]])
        from food_nvsynth_pack import per_gram
        table = per_gram(path)
    assert table["red-apple"]["kcal"] == pytest.approx(92.04 / 156)
    assert table["carrot"]["protein"] == pytest.approx(0.0837 / 9)
    assert set(table) == {"red-apple", "carrot"}


def test_a_food_with_two_different_figures_per_gram_is_refused():
    """The real table is exactly consistent. If that ever stopped, a per-gram figure would depend on which row was
    read first, so the tool refuses the table instead of picking one."""
    import pathlib
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        path = _table(pathlib.Path(d), [[1, "red-apple", 100.0, 59.0, 0.2, 14.0, 0.3],
                                        [2, "red-apple", 100.0, 70.0, 0.2, 14.0, 0.3]])
        from food_nvsynth_pack import Refused, per_gram
        with pytest.raises(Refused, match="two different figures per gram"):
            per_gram(path)


def test_a_later_scan_of_one_product_uses_the_first_scans_figures():
    from food_nvsynth_pack import Refused, food_row
    table = {"costco-california-sushi-roll-1": {"kcal": 1.5}, "carrot": {"kcal": 0.41}}
    assert food_row("costco_california_sushi_roll_3", table)["kcal"] == 1.5
    assert food_row("costco_california_sushi_roll_1", table)["kcal"] == 1.5
    assert food_row("carrot", table)["kcal"] == 0.41
    with pytest.raises(Refused, match="no nutrients for the scanned food"):
        food_row("durian", table)


def test_a_scenes_label_is_its_objects_grams_and_those_grams_worth_of_nutrients():
    from food_nvsynth_pack import scene_label
    table = {"carrot": {"kcal": 0.41, "carbs": 0.096, "protein": 0.0093, "fat": 0.0024},
             "red-apple": {"kcal": 0.59, "carbs": 0.1406, "protein": 0.0027, "fat": 0.002}}
    objects = {"UNLABELLED": {"class": "UNLABELLED", "model_label": "UNLABELLED"},
               "plate": {"class": "plate", "model_label": "plate"},
               "a": {"class": "carrot", "model_label": "id_1_carrot_50g"},
               "b": {"class": "red-apple", "model_label": "id_2_red_apple_156g"}}
    got = scene_label(objects, {**table, "red-apple": table["red-apple"]})
    assert got["mass"] == 206.0  # the plate is not food and is left out
    assert got["kcal"] == pytest.approx(50 * 0.41 + 156 * 0.59)
    assert got["protein"] == pytest.approx(50 * 0.0093 + 156 * 0.0027)


def test_an_empty_plate_is_refused_rather_than_labelled_zero():
    """A zero-gram training row would teach the model that a plate of food weighs nothing."""
    from food_nvsynth_pack import Refused, scene_label
    with pytest.raises(Refused, match="no food on the plate"):
        scene_label({"plate": {"class": "plate", "model_label": "plate"}}, {})


def test_views_of_one_scene_are_grouped_by_scene_in_number_order():
    from food_nvsynth_pack import scene_views
    split = {"images": [{"file_name": "foodverse/scene288/3_rgb.png"},
                        {"file_name": "foodverse/scene288/12_rgb.png"},
                        {"file_name": "foodverse/scene7/4_rgb.png"}]}
    got = scene_views(split)
    assert got == {7: [4], 288: [3, 12]}  # 3 before 12: by number, so --views takes the same four every run
    assert list(got) == [7, 288]  # a stable order, so a run packs the same photos twice


def test_a_photo_named_in_an_unknown_shape_is_refused():
    from food_nvsynth_pack import Refused, scene_views
    with pytest.raises(Refused, match="unknown shape"):
        scene_views({"images": [{"file_name": "scene_288/0288_viewport_3.png"}]})


def _photo(folder, name, size=(4, 4), colour=(0, 0, 0)):
    from PIL import Image
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    Image.new("RGB", size, colour).save(path)
    return path


def test_a_photos_scene_is_its_folder_and_the_file_prefix_is_ignored(tmp_path):
    """The archives name most photos with a number that is not their folder's: scene_3570/1835_viewport_1.png."""
    from food_nvsynth_pack import photo_index
    a, b = tmp_path / "images-1", tmp_path / "images-2"
    want = {(0, 1): _photo(a / "scene_0000", "0000_viewport_1.png"),
            (0, 12): _photo(a / "scene_0000", "0000_viewport_12.png"),
            (3570, 1): _photo(b / "scene_3570", "1835_viewport_1.png")}
    _photo(b / "scene_3570", "notes.png")  # not a viewpoint, and not indexed
    got = photo_index([a, b])
    assert {(s, v): p for s, views in got.items() for v, p in views.items()} == want


def test_two_photos_of_one_scene_and_viewpoint_are_refused(tmp_path):
    """Picking one of them silently would pin a label to a photo nobody chose."""
    from food_nvsynth_pack import Refused, photo_index
    a, b = tmp_path / "images-1", tmp_path / "images-2"
    _photo(a / "scene_0007", "0007_viewport_2.png")
    _photo(b / "scene_0007", "4412_viewport_2.png")
    with pytest.raises(Refused, match="two photos for scene 7 viewpoint 2"):
        photo_index([a, b])


def _mask(folder, name, boxes):
    """A mask picture with one colour per object, each filling the box it is given."""
    from PIL import Image, ImageDraw
    folder.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (40, 40), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    for i, (x, y, w, h) in enumerate(boxes):
        draw.rectangle([x, y, x + w - 1, y + h - 1], fill=(40 + 30 * i, 10 * i, 200 - 20 * i))
    img.save(folder / name)


def _split(boxes):
    return {"images": [{"id": "1", "file_name": "foodverse/scene5/2_rgb.png"}],
            "annotations": [{"image_id": "1", "bbox": list(b)} for b in boxes]}


def test_the_scene_mapping_passes_when_the_masks_hold_the_objects_the_split_names(tmp_path):
    from food_nvsynth_pack import mapping_checked
    boxes = [(2.0, 3.0, 10.0, 8.0), (20.0, 15.0, 12.0, 9.0)]
    _mask(tmp_path / "masks" / "scene_0005", "3319_viewport_2.png", boxes)
    index = {5: {2: tmp_path / "photos" / "scene_0005" / "3319_viewport_2.png"}}
    assert mapping_checked(tmp_path / "masks", _split(boxes), index, picks=1, seed=1) == len(boxes)


def test_a_photo_whose_mask_does_not_hold_the_objects_is_refused(tmp_path):
    """This is the fault the check exists for: a folder taken for a scene whose food is somewhere else."""
    from food_nvsynth_pack import Refused, mapping_checked
    _mask(tmp_path / "masks" / "scene_0005", "3319_viewport_2.png", [(2.0, 3.0, 10.0, 8.0)])
    index = {5: {2: tmp_path / "photos" / "scene_0005" / "3319_viewport_2.png"}}
    elsewhere = _split([(25.0, 26.0, 10.0, 8.0)])
    with pytest.raises(Refused, match="is not the scene its label would come from"):
        mapping_checked(tmp_path / "masks", elsewhere, index, picks=1, seed=1)


def test_max_mass_keeps_plates_up_to_the_limit_and_refuses_a_limit_of_zero():
    from food_nvsynth_pack import Refused, within_mass
    plates = [{"mass": m} for m in (63.0, 299.9, 300.0, 300.1, 812.0)]
    assert [within_mass(p, 300) for p in plates] == [True, True, True, False, False]
    assert all(within_mass(p, None) for p in plates)
    with pytest.raises(Refused, match="above 0"):
        within_mass(plates[0], 0)
