"""Tests for food_ingredient_model.py: the vocabulary file, the label mask, the scores; real data where FOOD_DIR is set."""
from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import food_ingredient_model as m  # noqa: E402
from food_hidden_ingredients import KIND  # noqa: E402


def test_vocab_file_is_canonical_and_complete() -> None:
    names, maps = m.load_vocab()
    assert names == sorted(set(names))
    assert {"foodseg103", "fr2022", "acetada"} <= set(maps)
    for mapping in maps.values():
        assert all(isinstance(v, list) for v in mapping.values())
    # the hidden names the vocabulary reaches are all in the hidden list's spelling
    reached = {n for mp in maps.values() for v in mp.values() for n in v}
    assert reached <= set(names)
    assert reached & set(KIND), "no source label reaches a hidden ingredient"


def test_vocab_refuses_unknown_name(tmp_path: Path) -> None:
    bad = tmp_path / "v.toml"
    bad.write_text('[extra]\nnames = ["rice"]\n[acetada]\n"sushi" = ["rice", "unicorn"]\n')
    with pytest.raises(SystemExit, match="not canonical"):
        m.load_vocab(bad)


def test_targets_mask_and_unmapped() -> None:
    names = ["butter", "rice", "salmon"]
    maps = {"acetada": {"sushi": ["rice", "salmon"], "water": []}, "foodseg103": {"rice": ["rice"]}}
    rows = [
        {"set": "acetada_test", "labels": ["sushi", "water", "mystery"]},
        {"set": "foodseg103_train", "labels": ["rice"]},
        {"set": "n5k_train", "labels": ["butter", "not-a-name"]},
    ]
    y, mask, unmapped = m.targets(rows, names, maps)
    assert y.tolist() == [[0, 1, 1], [0, 1, 0], [1, 0, 0]]
    # a set says nothing about names none of its labels reach; Nutrition5k covers all
    assert mask.tolist() == [[0, 1, 1], [0, 1, 0], [1, 1, 1]]
    assert unmapped == Counter({"mystery": 1, "n5k:not-a-name": 1})


def test_mean_ap_and_hidden_score() -> None:
    pytest.importorskip("sklearn")
    y = np.array([[1, 0], [0, 1], [1, 1], [0, 0], [1, 0], [0, 1]], np.float32)
    mask = np.ones_like(y)
    perfect, n = m.mean_ap(y, y.copy(), mask, min_count=2)
    assert (perfect, n) == (1.0, 2)
    flat, _ = m.mean_ap(y, np.full_like(y, 0.3), mask, min_count=2)
    assert flat == pytest.approx(0.5)  # a constant score's AP is the share of positives
    _, none = m.mean_ap(y, y, mask, min_count=4)
    assert none == 0
    p = np.array([[0.5, 0.5, 0.9]])
    assert m.hidden_score(p, np.array([True, True, False]))[0] == pytest.approx(0.75)


FOOD = os.environ.get("FOOD_DIR")


@pytest.mark.skipif(not FOOD, reason="FOOD_DIR not set (the data area's food folder)")
def test_real_labels_cover_acetada() -> None:
    food = Path(FOOD)
    rows, dropped = m.acetada_rows(food)
    n5k = m.n5k_rows(food)
    assert {r["set"] for r in n5k} == {"n5k_train", "n5k_test"}
    assert not {r["id"] for r in n5k if r["set"] == "n5k_train"} & {r["id"] for r in n5k if r["set"] == "n5k_test"}
    names, maps = m.load_vocab(n5k_names={lab for r in n5k for lab in r["labels"]})
    y, mask, unmapped = m.targets(rows, names, maps)
    assert not unmapped, f"ACETADA item names missing from the vocabulary file: {list(unmapped)[:10]}"
    assert len(rows) + sum(dropped.values()) > 0
    assert (y.sum(1) > 0).mean() > 0.9  # nearly every meal names something edible


def test_read_emb_drops_dishes_with_no_ingredient(tmp_path: Path) -> None:
    np.save(tmp_path / "embeddings.npy", np.arange(8, dtype=np.float32).reshape(4, 2))
    (tmp_path / "index.csv").write_text(
        "row,set,id,labels\n0,n5k_train,d0,rice|plate only\n1,n5k_train,d1,deprecated\n"
        "2,acetada_test,m0,\n3,fr2022_train,f0,rice\n")
    rows, x = m.read_emb(tmp_path)
    assert [r["id"] for r in rows] == ["d0", "m0", "f0"]
    assert rows[0]["labels"] == ["rice"]
    assert x.tolist() == [[0, 1], [4, 5], [6, 7]]  # each row keeps its own embedding


def test_read_emb_drops_training_copies_of_test_photos(tmp_path: Path) -> None:
    np.save(tmp_path / "embeddings.npy", np.zeros((5, 2), np.float32))
    (tmp_path / "index.csv").write_text(
        "row,set,id,labels\n0,fr2022_train,train-0/7,rice\n1,fr2022_train,train-0/8,rice\n"
        "2,fr2022_test,validation-0/7,rice\n3,foodseg103_train,train-0/7,rice\n"
        "4,foodseg103_test,validation-0/7,rice\n")
    rows, _ = m.read_emb(tmp_path)
    # id 7 is a Food Recognition test photo: its training copy goes. FoodSeg103's ids are row numbers per split, so
    # its train row 7 is another photo than its test row 7, and stays
    assert [(r["set"], r["id"]) for r in rows] == [
        ("fr2022_train", "train-0/8"), ("fr2022_test", "validation-0/7"), ("foodseg103_train", "train-0/7"),
        ("foodseg103_test", "validation-0/7")]


def test_read_emb_drops_a_photo_listed_twice(tmp_path: Path) -> None:
    np.save(tmp_path / "embeddings.npy", np.zeros((3, 2), np.float32))
    (tmp_path / "index.csv").write_text(
        "row,set,id,labels\n0,acetada_test,p1/a,sushi\n1,acetada_test,p1/a,pasta\n2,acetada_test,p1/b,pasta\n")
    rows, x = m.read_emb(tmp_path)
    assert [r["id"] for r in rows] == ["p1/b"] and x.shape == (1, 2)
