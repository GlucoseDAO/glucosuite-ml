"""rm10_sleepnet_finetune.py: the pieces that decide what the model is fitted on and how it is scored, on
written cases and on the real windows (DREAMT_WINDOWS, DREAMT_EPOCHS). The fitting itself is not tested here:
it needs a card and the published weights."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pl = pytest.importorskip("polars")
import rm10_sleepnet_finetune as ft

WINDOWS = Path(os.environ.get("DREAMT_WINDOWS", "/nonexistent"))
EPOCHS = Path(os.environ.get("DREAMT_EPOCHS", "/nonexistent"))
real = pytest.mark.skipif(not (WINDOWS.exists() and EPOCHS.exists()),
                          reason="DREAMT_WINDOWS or DREAMT_EPOCHS unset or missing: not tested")


def test_a_night_is_cut_into_whole_pieces_with_a_short_last_one():
    assert ft.chunks(10, 4) == [(0, 4), (4, 8), (8, 10)]
    assert ft.chunks(8, 4) == [(0, 4), (4, 8)]
    assert ft.chunks(3, 10) == [(0, 3)]


def test_cutting_a_night_loses_no_epoch_and_repeats_none():
    covered = [i for a, b in ft.chunks(1037, 120) for i in range(a, b)]
    assert covered == list(range(1037))


def test_a_chunk_size_below_one_stops_the_run():
    with pytest.raises(SystemExit, match="--chunk"):
        ft.chunks(10, 0)


def truth(epochs: list[int], stages: list[str]) -> pl.DataFrame:
    return pl.DataFrame(dict(epoch=epochs, stage=stages))


def test_only_the_windows_with_a_stage_are_kept_and_the_order_holds():
    x = np.arange(5 * 3 * 2, dtype=np.float32).reshape(5, 3, 2)
    index = np.array([0, 1, 2, 3, 4])
    kept, y = ft.labelled(x, index, truth([0, 2, 4], ["W", "N2", "R"]))
    assert kept.shape == (3, 3, 2)
    assert np.array_equal(kept, x[[0, 2, 4]])
    assert y.tolist() == [ft.STAGES.index(s) for s in ("W", "N2", "R")]


def test_each_window_gets_its_own_epochs_stage_whatever_order_the_labels_arrive_in():
    """The stage is looked up by epoch. A label table sorted some other way must not shift the answers."""
    x = np.zeros((5, 3, 2), dtype=np.float32)
    index = np.array([0, 1, 2, 3, 4])
    _, y = ft.labelled(x, index, truth([4, 0, 2], ["R", "W", "N2"]))
    assert y.tolist() == [ft.STAGES.index(s) for s in ("W", "N2", "R")]


def test_a_night_with_no_labelled_epoch_gives_nothing_rather_than_a_guess():
    x = np.zeros((3, 3, 2), dtype=np.float32)
    kept, y = ft.labelled(x, np.array([0, 1, 2]), truth([99], ["W"]))
    assert kept.shape == (0, 3, 2) and y.shape == (0,)


def test_the_windows_are_matched_by_their_epoch_and_not_by_their_row():
    x = np.arange(4 * 3 * 2, dtype=np.float32).reshape(4, 3, 2)
    index = np.array([10, 11, 12, 13])  # a recording whose labelled epochs start at 10
    kept, y = ft.labelled(x, index, truth([11, 13], ["N1", "N3"]))
    assert np.array_equal(kept, x[[1, 3]])
    assert y.tolist() == [ft.STAGES.index("N1"), ft.STAGES.index("N3")]


def test_every_person_is_held_back_exactly_once():
    people = [f"S{i:03d}" for i in range(23)]
    held = ft.folds_by_person(people, 5, 0)
    assert len(held) == 5
    assert sorted(p for fold in held for p in fold) == people
    assert len({p for fold in held for p in fold}) == len(people)


def test_the_folds_are_the_same_for_one_seed_and_differ_for_another():
    people = [f"S{i:03d}" for i in range(20)]
    assert ft.folds_by_person(people, 4, 0) == ft.folds_by_person(people, 4, 0)
    assert ft.folds_by_person(people, 4, 0) != ft.folds_by_person(people, 4, 1)


def test_a_perfect_five_stage_answer_scores_one_on_every_task():
    y = np.array([ft.STAGES.index(s) for s in ("W", "N1", "N2", "N3", "R")])
    rows = ft.stage_rows("S999", y, y)
    assert {row["task"] for row in rows} == {"2", "3", "4"}
    assert all(row["accuracy"] == 1.0 and round(row["kappa"], 9) == 1.0 for row in rows)


def test_the_tasks_are_coarser_views_of_one_answer():
    """Calling deep sleep light is wrong on the four-class task and right on the other two."""
    y = np.array([ft.STAGES.index("N3")])
    guess = np.array([ft.STAGES.index("N2")])
    by_task = {row["task"]: row["accuracy"] for row in ft.stage_rows("S999", y, guess)}
    assert by_task["2"] == 1.0 and by_task["3"] == 1.0 and by_task["4"] == 0.0


def test_one_person_with_windows_in_two_places_stops_the_run(tmp_path):
    for part in ("part00", "part01"):
        folder = tmp_path / part / "S002" / "out" / "S002"
        folder.mkdir(parents=True)
        (folder / "data2model.npy").write_bytes(b"")
    with pytest.raises(SystemExit, match="S002"):
        ft.person_folders(tmp_path)


@real
def test_a_real_person_lines_up_window_for_window_with_their_labels():
    epochs = pl.read_parquet(EPOCHS)
    folders = ft.person_folders(WINDOWS)
    sid = sorted(set(folders) & set(epochs["sid"].unique().to_list()))[0]
    x, index = ft.windows(folders[sid])
    assert x.ndim == 3 and x.shape[1] == 3 and x.shape[2] == 900
    assert index.tolist() == list(range(len(index)))  # the pipeline writes one window per epoch, in order
    kept, y = ft.labelled(x, index, epochs.filter(pl.col("sid") == sid).select("epoch", "stage"))
    assert 0 < len(y) <= len(index)
    assert set(y.tolist()) <= set(range(len(ft.STAGES)))


def test_the_watched_people_come_out_of_the_fitting_and_are_stable_for_a_seed():
    rest = [f"S{i:03d}" for i in range(40)]
    watched = ft.watched_people(rest, 12, 0)
    assert len(watched) == 12 and len(set(watched)) == 12
    assert set(watched) <= set(rest)
    assert ft.watched_people(rest, 12, 0) == watched
    assert ft.watched_people(rest, 12, 1) != watched


def test_watching_nobody_is_allowed_and_watching_everybody_is_not():
    rest = [f"S{i:03d}" for i in range(10)]
    assert ft.watched_people(rest, 0, 0) == []
    for wanted in (10, 11):
        with pytest.raises(SystemExit, match="nothing to fit on"):
            ft.watched_people(rest, wanted, 0)
