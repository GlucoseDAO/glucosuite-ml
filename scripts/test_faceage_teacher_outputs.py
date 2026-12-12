"""Tests for faceage_teacher_outputs.merge_labels: faces from several prepared dirs, taken once, dropped by id."""
from pathlib import Path

import polars as pl
import pytest

from faceage_teacher_outputs import merge_labels


def write(d: Path, rows: list[tuple]) -> Path:
    d.mkdir()
    pl.DataFrame(rows, schema=["id", "source", "age", "group", "split"], orient="row").write_csv(d / "labels.csv")
    return d


def test_union_first_dir_wins_and_drop(tmp_path):
    a = write(tmp_path / "a", [("x", "s", 30.0, "g", "train"), ("y", "s", 40.0, "g", "held")])
    b = write(tmp_path / "b", [("y", "s", 40.0, "g", "held"), ("z", "t", 50.0, "g", "train")])
    out = merge_labels([a, b], drop={"z"})
    ids_a, ids_b = set(pl.read_csv(a / "labels.csv")["id"]), set(pl.read_csv(b / "labels.csv")["id"])
    assert set(out["id"]) == (ids_a | ids_b) - {"z"}
    assert out["id"].to_list() == sorted(out["id"].to_list())
    assert out.filter(pl.col("id") == "y")["train_dir"].item() == str(a)
    assert out["id"].n_unique() == out.height


def test_refuses_conflicting_age(tmp_path):
    a = write(tmp_path / "a", [("x", "s", 30.0, "g", "train")])
    b = write(tmp_path / "b", [("x", "s", 31.0, "g", "train")])
    with pytest.raises(SystemExit, match="different ages"):
        merge_labels([a, b], drop=set())


def test_refuses_unknown_drop_id(tmp_path):
    a = write(tmp_path / "a", [("x", "s", 30.0, "g", "train")])
    with pytest.raises(SystemExit, match="no --train dir"):
        merge_labels([a], drop={"nope"})
