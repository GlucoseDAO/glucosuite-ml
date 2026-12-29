"""score_food_onnx_unseen.py: the summary of errors, on numbers whose answer is known."""
import numpy as np
import pytest


def test_summarise():
    from score_food_onnx_unseen import summarise
    truth = np.array([10.0, 20.0, 30.0, 40.0])
    pred = truth * 2
    s = summarise(pred, truth)
    assert s["mae"] == pytest.approx(25.0) and s["bias"] == pytest.approx(25.0)
    assert s["median_ratio"] == pytest.approx(2.0)
    assert s["own_mean_guess_mae"] == pytest.approx(10.0)  # mean 25: errors 15, 5, 5, 15
    assert s["lo"] <= s["mae"] <= s["hi"]


def test_prepare_follows_the_sidecar(tmp_path):
    from PIL import Image
    from score_food_onnx_unseen import DINO_PREP, prepare
    path = tmp_path / "plate.png"
    Image.new("RGB", (640, 480), (200, 100, 50)).save(path)
    pe = {"resize": 336, "crop": 336, "interpolation": "bilinear"}
    for prep in (DINO_PREP, pe):
        x = prepare(path, prep)
        assert x.shape == (3, prep["crop"], prep["crop"])
        assert np.allclose(x[:, 0, 0], np.array([200, 100, 50]) / 255.0, atol=1e-6)


def _acetada(tmp_path, items):
    """A one-meal ACETADA table in the release's own column names, with a photo on disk."""
    import csv
    from PIL import Image
    (tmp_path / "ACETADA/3001").mkdir(parents=True)
    Image.new("RGB", (64, 48)).save(tmp_path / "ACETADA/3001/before.jpg")
    row = {"participant_id": 3001, "before_filepath": "ACETADA/3001/before.jpg"}
    for i, (served, eaten, carbs, kcal) in enumerate(items, start=1):
        row |= {f"food_item_{i}_before_portion_g": served, f"food_item_{i}_consumed_g": eaten,
                f"food_item_{i}_carbs_g": carbs, f"food_item_{i}_energy_kcal": kcal,
                f"food_item_{i}_fat_g": 0.0, f"food_item_{i}_protein_g": 0.0}
    for i in range(len(items) + 1, 16):
        for k in ("before_portion_g", "consumed_g", "carbs_g", "energy_kcal", "fat_g", "protein_g"):
            row[f"food_item_{i}_{k}"] = ""
    with open(tmp_path / "ACETADA-HF-dataset.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)


def test_acetada_scales_eaten_nutrients_to_the_served_plate_and_leaves_water_out_of_mass(tmp_path):
    from score_food_onnx_unseen import load_acetada
    # noodles: 300 g served, 200 g eaten with 30 g carbs -> 45 g carbs served; water: 250 g, no energy
    _acetada(tmp_path, [(300.0, 200.0, 30.0, 400.0), (250.0, 240.0, 0.0, 0.0)])
    rows, counts = load_acetada(tmp_path)
    assert len(rows) == 1 and counts == {}
    r = rows[0]
    assert r["carbs"] == pytest.approx(45.0) and r["kcal"] == pytest.approx(600.0) and r["mass"] == pytest.approx(300.0)


def test_acetada_drops_a_meal_whose_item_has_nothing_eaten_and_counts_it(tmp_path):
    from score_food_onnx_unseen import load_acetada
    _acetada(tmp_path, [(300.0, 0.0, 0.0, 0.0), (100.0, 100.0, 10.0, 50.0)])
    rows, counts = load_acetada(tmp_path)
    assert rows == [] and counts == {"meals dropped: an item with nothing eaten, so no density": 1}


def test_a_dataset_is_exported_as_the_two_files_the_frozen_head_path_reads(tmp_path):
    import csv

    from score_food_onnx_unseen import export_list, load_acetada
    _acetada(tmp_path, [(300.0, 200.0, 30.0, 400.0)])
    rows, _ = load_acetada(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    export_list(rows, "acetada_before", out)
    photos = list(csv.DictReader((out / "photos.csv").open()))
    truths = list(csv.DictReader((out / "truths.csv").open()))
    assert photos == [{"set": "acetada_before", "id": "3001/before",
                       "path": str(tmp_path / "ACETADA/3001/before.jpg")}]
    assert truths[0]["set"] == "acetada_before" and truths[0]["id"] == "3001/before"
    assert float(truths[0]["carbs"]) == pytest.approx(45.0) and float(truths[0]["mass"]) == pytest.approx(300.0)


def test_an_exported_set_may_not_call_itself_training(tmp_path):
    from score_food_onnx_unseen import export_list
    with pytest.raises(SystemExit, match="would make it training data"):
        export_list([], "acetada_train", tmp_path)


def test_the_exported_photos_and_truths_share_their_ids(tmp_path):
    """The heads match a photo to its truth by (set, id); a mismatch would silently drop every row."""
    import csv

    from score_food_onnx_unseen import export_list, load_acetada
    _acetada(tmp_path, [(300.0, 200.0, 30.0, 400.0)])
    rows, _ = load_acetada(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    export_list(rows, "acetada_before", out)
    ids = [{(r["set"], r["id"]) for r in csv.DictReader((out / name).open())}
           for name in ("photos.csv", "truths.csv")]
    assert ids[0] == ids[1] and ids[0]


def test_a_truth_the_table_does_not_give_is_written_as_an_empty_cell(tmp_path):
    """A loader yields NaN where a nutrient is missing; written as "nan" it would read as a number to some tools."""
    import csv
    import math

    from score_food_onnx_unseen import export_list
    out = tmp_path / "out"
    out.mkdir()
    export_list([{"id": "p/1", "path": tmp_path / "a.jpg", "mass": 300.0, "carbs": math.nan}],
                "acetada_before", out)
    row = next(csv.DictReader((out / "truths.csv").open()))
    assert row["carbs"] == "" and float(row["mass"]) == 300.0


def test_two_acetada_meals_pointing_at_one_photo_are_both_dropped_and_counted(tmp_path):
    """One photo cannot be two plates, and the release holds two such pairs; keeping either would score a
    photo against a truth that is not its own."""
    import csv

    from PIL import Image

    from score_food_onnx_unseen import load_acetada
    (tmp_path / "ACETADA/3001").mkdir(parents=True)
    for name in ("shared", "own"):
        Image.new("RGB", (8, 8)).save(tmp_path / f"ACETADA/3001/{name}.jpg")
    rows = []
    for photo, served in (("shared", 300.0), ("shared", 700.0), ("own", 200.0)):
        row = {"participant_id": 3001, "before_filepath": f"ACETADA/3001/{photo}.jpg",
               "food_item_1_before_portion_g": served, "food_item_1_consumed_g": served,
               "food_item_1_carbs_g": 10.0, "food_item_1_energy_kcal": 100.0,
               "food_item_1_fat_g": 0.0, "food_item_1_protein_g": 0.0}
        for i in range(2, 16):
            for k in ("before_portion_g", "consumed_g", "carbs_g", "energy_kcal", "fat_g", "protein_g"):
                row[f"food_item_{i}_{k}"] = ""
        rows.append(row)
    with open(tmp_path / "ACETADA-HF-dataset.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    kept, counts = load_acetada(tmp_path)
    assert [r["id"] for r in kept] == ["3001/own"]
    assert counts == {"meals dropped: two meals share one before photo, so one of them is wrong": 2}


def test_danish_reads_either_view_and_leaves_unweighed_mass_unknown(tmp_path):
    import math

    import score_food_onnx_unseen as su
    for n in ("1.jpeg", "1r.jpeg", "2.jpeg", "2r.jpeg", "3r.jpeg"):
        (tmp_path / n).write_bytes(b"x")
    (tmp_path / "pairs.csv").write_text(
        "set,part,number,id,plain,ref,carbs_g,mass_g,name\n"
        f"d,composite meals,1,d/c/1,{tmp_path/'1.jpeg'},{tmp_path/'1r.jpeg'},19.3,,\n"
        f"d,fruit,2,d/f/2,{tmp_path/'2.jpeg'},{tmp_path/'2r.jpeg'},12.0,150,apple\n"
        f"d,fruit,3,d/f/3,{tmp_path/'3.jpeg'},{tmp_path/'3r.jpeg'},9.0,90,pear\n")
    plain, plain_counts = su.LOADERS["danish-carbs"][0](tmp_path)
    ref, ref_counts = su.LOADERS["danish-carbs-ref"][0](tmp_path)
    assert [r["id"] for r in plain] == ["d/c/1", "d/f/2"] and plain_counts == {"dishes dropped: plain photo missing": 1}
    assert [r["id"] for r in ref] == ["d/c/1", "d/f/2", "d/f/3"] and ref_counts == {}
    assert [r["path"].name for r in ref] == ["1r.jpeg", "2r.jpeg", "3r.jpeg"]
    assert [r["carbs"] for r in ref] == [19.3, 12.0, 9.0]
    assert math.isnan(ref[0]["mass"]) and [r["mass"] for r in ref[1:]] == [150.0, 90.0]


def test_ecustfd_pairs_the_two_views_sums_a_mix_and_counts_what_it_drops():
    from score_food_onnx_unseen import ecustfd_rows
    weights = [("apple001", 244.5), ("mix001", 219.0), ("mix001", 197.9), ("egg002", 62.0)]
    names = ["apple001T(1).JPG", "apple001S(1).JPG", "apple001T(2).JPG",  # pair 2 has no side view
             "mix001S(1).JPG", "mix001T(1).JPG", "egg002s(3).JPG", "egg002T(3).JPG",  # a lower-case view letter
             "pear009T(1).JPG", "pear009S(1).JPG",  # a portion the sheet does not weigh
             "README.md"]
    top, counts = ecustfd_rows(weights, names, "T")
    side, side_counts = ecustfd_rows(weights, names, "S")
    assert [r["id"] for r in top] == [r["id"] for r in side] == ["apple001(1)", "egg002(3)", "mix001(1)"]
    assert [r["name"] for r in top] == ["apple001T(1).JPG", "egg002T(3).JPG", "mix001T(1).JPG"]
    assert [r["name"] for r in side] == ["apple001S(1).JPG", "egg002s(3).JPG", "mix001S(1).JPG"]
    assert [r["mass"] for r in top] == [244.5, 62.0, 219.0 + 197.9]
    assert counts == side_counts == {"dropped: pairs lacking their other view": 1,
                                     "dropped: pairs whose portion is not weighed": 1,
                                     "dropped: photos whose name does not parse": 1}


def test_ecustfd_real_views_share_every_id_and_weigh_every_pair():
    import os
    from pathlib import Path

    from score_food_onnx_unseen import load_ecustfd
    folder = Path(os.environ.get("FOOD_DIR", "/nonexistent")) / "ecustfd/master/ECUSTFD-resized--master"
    if not (folder / "density.xls").is_file():
        pytest.skip("set FOOD_DIR to the data area food/ holding ECUSTFD")
    top, _ = load_ecustfd(folder, "T")
    side, _ = load_ecustfd(folder, "S")
    assert top and [r["id"] for r in top] == [r["id"] for r in side]
    assert all(t["mass"] == s["mass"] > 0 for t, s in zip(top, side))
    assert all(t["path"].is_file() and s["path"].is_file() and t["path"] != s["path"] for t, s in zip(top, side))


def test_packed_folder_scores_one_photo_per_group_and_counts_what_it_drops(tmp_path):
    import csv
    from PIL import Image
    from score_food_onnx_unseen import load_packed_first_view

    (tmp_path / "img").mkdir()
    rows = [("s1_v03", "s1", 63), ("s1_v01", "s1", 63), ("s2_v02", "s2", 100), ("s3_v01", "s3", 7),
            ("s4_v01", "", 9)]
    for rid, _, _ in rows:
        if rid != "s3_v01":  # its photo is missing
            Image.new("RGB", (8, 8)).save(tmp_path / "img" / f"{rid}.jpg")
    with open(tmp_path / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "group", "mass", "kcal", "carbs", "protein", "fat"])
        for rid, g, m in rows:
            w.writerow([rid, g, m, m * 2, m / 2, 1, ""])
    got, counts = load_packed_first_view(tmp_path)
    assert [r["id"] for r in got] == ["s1_v01", "s2_v02"]
    assert [r["mass"] for r in got] == [63.0, 100.0] and got[0]["carbs"] == 31.5
    assert np.isnan(got[0]["fat"])
    assert got[0]["path"] == tmp_path / "img" / "s1_v01.jpg"
    assert counts == {"dropped: rows whose photo is missing": 1, "dropped: rows with no group": 1}


def test_photo_list_reads_its_truths_and_leaves_an_empty_cell_unknown(tmp_path):
    from score_food_onnx_unseen import LOADERS
    (tmp_path / "list.csv").write_text("id,path,group,mass,carbs\na,/x/a.jpg,g1,120.5,\nb,/x/b.jpg,g1,,30\n")
    rows, counts = LOADERS["photo-list"][0](tmp_path)
    assert [r["id"] for r in rows] == ["a", "b"] and rows[0]["group"] == "g1" and str(rows[1]["path"]) == "/x/b.jpg"
    assert rows[0]["mass"] == 120.5 and np.isnan(rows[0]["carbs"]) and np.isnan(rows[1]["mass"])
    assert "kcal" not in rows[0] and counts == {}
