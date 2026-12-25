"""rm10_asleep_score.py: the conversion into the accelerometer file, the lining-up of the pipeline's epochs with
ours, and the scoring, on written cases and on the real release (DREAMT_SRC, DREAMT_EPOCHS)."""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

pl = pytest.importorskip("polars")
import rm10_asleep_score as asleep

SRC = Path(os.environ.get("DREAMT_SRC", "/nonexistent"))
EPOCHS = Path(os.environ.get("DREAMT_EPOCHS", "/nonexistent"))
real = pytest.mark.skipif(not (SRC.exists() and EPOCHS.exists()),
                          reason="DREAMT_SRC or DREAMT_EPOCHS unset or missing: not tested")


def recording(tmp_path: Path, seconds: list[float], acc: list[tuple[float, float, float]]) -> Path:
    path = tmp_path / "S999_whole_df.csv"
    pl.DataFrame(dict(TIMESTAMP=seconds, ACC_X=[a[0] for a in acc], ACC_Y=[a[1] for a in acc],
                      ACC_Z=[a[2] for a in acc], Sleep_Stage=["W"] * len(acc))).write_csv(path)
    return path


def test_acceleration_turns_the_e4_units_into_g_and_counts_from_the_start(tmp_path):
    frame = asleep.acceleration(recording(tmp_path, [0.0, 0.5, 1.0], [(64, 0, 0), (0, 32, 0), (0, 0, -64)]))
    assert frame.columns == ["time", "x", "y", "z"]
    assert frame["x"].to_list() == [1.0, 0.0, 0.0]
    assert frame["y"].to_list() == [0.0, 0.5, 0.0]
    assert frame["z"].to_list() == [0.0, 0.0, -1.0]
    assert frame["time"].to_list() == [asleep.START,
                                       asleep.START.replace(microsecond=500_000),
                                       asleep.START.replace(second=1)]


def test_acceleration_keeps_every_sample(tmp_path):
    seconds = [i / 64 for i in range(640)]
    frame = asleep.acceleration(recording(tmp_path, seconds, [(1, 2, 3)] * 640))
    assert frame.height == 640
    assert (frame["time"].max() - frame["time"].min()).total_seconds() == pytest.approx(639 / 64, abs=1e-6)


def predictions(tmp_path: Path, start: datetime, rows: list[tuple[str, str]]) -> Path:
    path = tmp_path / "predictions.csv"
    times = [start.replace(microsecond=0) for _ in rows]
    frame = pl.DataFrame(dict(time=times, sleep_wake=[r[0] for r in rows], sleep_stage=[r[1] for r in rows]))
    frame = frame.with_columns(
        (pl.col("time") + pl.duration(seconds=pl.int_range(pl.len()) * asleep.EPOCH_S)).alias("time"))
    frame.write_csv(path)
    return path


def test_predicted_epochs_number_from_the_recordings_start(tmp_path):
    frame = asleep.predicted_epochs(predictions(tmp_path, asleep.START,
                                                [("wake", "wake"), ("sleep", "NREM"), ("sleep", "REM")]))
    assert frame["epoch"].to_list() == [0, 1, 2]
    assert frame["sleep_stage"].to_list() == ["wake", "NREM", "REM"]


def test_predicted_epochs_count_the_clock_and_not_the_rows(tmp_path):
    """A file whose first prediction is not the recording's first epoch still lands on the right epochs."""
    later = asleep.START.replace(minute=30)  # 60 epochs in
    frame = asleep.predicted_epochs(predictions(tmp_path, later, [("wake", "wake"), ("sleep", "NREM")]))
    assert frame["epoch"].to_list() == [60, 61]


def truth(stages: list[str], first: int = 0) -> pl.DataFrame:
    return pl.DataFrame(dict(epoch=list(range(first, first + len(stages))), stage=stages))


def guesses(pairs: list[tuple[str, str]], first: int = 0) -> pl.DataFrame:
    return pl.DataFrame(dict(epoch=list(range(first, first + len(pairs))),
                             sleep_wake=[p[0] for p in pairs], sleep_stage=[p[1] for p in pairs]))


def test_a_perfect_guess_scores_one_on_both_tasks():
    rows, not_worn = asleep.person_rows(
        truth(["W", "N2", "N3", "R"]),
        guesses([("wake", "wake"), ("sleep", "NREM"), ("sleep", "NREM"), ("sleep", "REM")]), "S999")
    assert not_worn == 0
    assert {row["task"]: round(row["kappa"], 9) for row in rows} == {"2": 1.0, "3": 1.0}
    assert all(row["accuracy"] == 1.0 and row["epochs"] == 4 and row["method"] == "asleep" for row in rows)


def test_calling_the_whole_night_wake_scores_zero_kappa_and_the_waking_share():
    rows, _ = asleep.person_rows(truth(["W", "N2", "N2", "R"]), guesses([("wake", "wake")] * 4), "S999")
    by_task = {row["task"]: row for row in rows}
    assert by_task["2"]["accuracy"] == pytest.approx(0.25)
    assert by_task["2"]["kappa"] == pytest.approx(0.0)
    assert by_task["3"]["accuracy"] == pytest.approx(0.25)


def test_only_the_epochs_both_sides_hold_are_scored():
    rows, _ = asleep.person_rows(truth(["W", "N2", "N2"], first=10),
                                 guesses([("wake", "wake")] * 2, first=11), "S999")
    assert {row["epochs"] for row in rows} == {2}
    assert {row["task"]: row["accuracy"] for row in rows}["2"] == pytest.approx(0.0)


def test_an_epoch_the_pipeline_calls_not_worn_is_counted_and_never_scored():
    """It refused to read that epoch; calling it wake would credit the model for a refusal."""
    rows, not_worn = asleep.person_rows(
        truth(["W", "N2", "N2", "N2"]),
        guesses([("wake", "wake"), ("non_wear", "non_wear"), ("non_wear", "non_wear"), ("sleep", "NREM")]), "S999")
    assert not_worn == 2
    assert {row["epochs"] for row in rows} == {2}
    assert {row["task"]: row["accuracy"] for row in rows} == {"2": 1.0, "3": 1.0}


def test_a_night_the_pipeline_refuses_entirely_gives_no_score_at_all():
    rows, not_worn = asleep.person_rows(truth(["W", "N2"]), guesses([("non_wear", "non_wear")] * 2), "S999")
    assert rows == [] and not_worn == 2


def test_a_label_the_pipeline_is_not_known_to_write_is_refused():
    with pytest.raises(ValueError, match="dozing"):
        asleep.person_rows(truth(["W", "N2"]), guesses([("wake", "wake"), ("dozing", "dozing")]), "S999")


def test_the_activity_models_share_is_read_from_its_own_file(tmp_path):
    assert asleep.sleep_fraction(tmp_path) is None
    np.save(tmp_path / "ssl_sleep.npy", np.array([0.0, 2.0, 3.0, 3.0]))
    assert asleep.sleep_fraction(tmp_path) == pytest.approx(0.5)


def test_people_are_kept_in_the_epochs_order_and_an_unknown_one_stops_the_run():
    epochs = pl.DataFrame(dict(sid=["S004", "S002", "S003"], epoch=[0, 0, 0], stage=["W"] * 3))
    assert asleep.people_of(epochs, None) == ["S002", "S003", "S004"]
    assert asleep.people_of(epochs, ["S004", "S002"]) == ["S002", "S004"]
    with pytest.raises(SystemExit, match="S099"):
        asleep.people_of(epochs, ["S002", "S099"])


def part(root: Path, name: str, people: list[str], fractions: dict | None = None) -> None:
    folder = root / name
    folder.mkdir(parents=True)
    pl.DataFrame([dict(person=p, task=t, method="asleep", epochs=10, accuracy=0.5, kappa=0.1, macro_f1=0.2)
                  for p in people for t in ("2", "3")]).write_csv(folder / "scores.csv")
    if fractions is not None:
        (folder / "run.json").write_text(json.dumps(dict(
            ssl_sleep_fraction=fractions, epochs_called_not_worn={p: 1 for p in people},
            failed={f"{name}-refused": "the pipeline exited 1"})))


def test_the_parts_of_a_split_run_are_read_back_as_one(tmp_path):
    part(tmp_path, "b", ["S004"], {"S004": 0.4})
    part(tmp_path, "a", ["S002", "S003"], {"S002": 0.1, "S003": 0.2})
    scores, fractions, unworn, failed = asleep.gather(tmp_path)
    assert scores["person"].to_list() == ["S002", "S002", "S003", "S003", "S004", "S004"]
    assert fractions == {"S002": 0.1, "S003": 0.2, "S004": 0.4}
    assert unworn == {"S002": 1, "S003": 1, "S004": 1}
    assert failed == {"a-refused": "the pipeline exited 1", "b-refused": "the pipeline exited 1"}


def test_a_person_scored_in_two_parts_stops_the_merge(tmp_path):
    part(tmp_path, "a", ["S002", "S003"])
    part(tmp_path, "b", ["S003"])
    with pytest.raises(SystemExit, match="S003"):
        asleep.gather(tmp_path)


def test_merging_a_folder_with_no_part_run_stops(tmp_path):
    with pytest.raises(SystemExit, match="no part run"):
        asleep.gather(tmp_path)


@real
def test_a_real_recording_converts_to_a_file_of_the_right_length_and_scale():
    epochs = pl.read_parquet(EPOCHS)
    sid = epochs["sid"].unique().sort()[0]
    frame = asleep.acceleration(SRC / "data_64Hz" / f"{sid}_whole_df.csv")
    seconds = (frame["time"].max() - frame["time"].min()).total_seconds()
    assert frame.height == pytest.approx(seconds * 64, rel=0.01)
    magnitude = (frame["x"] ** 2 + frame["y"] ** 2 + frame["z"] ** 2).sqrt()
    assert 0.8 < magnitude.median() < 1.2  # a wrist at rest reads one g


def installation(tmp_path: Path) -> Path:
    """A folder shaped like the pipeline's own virtual environment, with nothing in it that runs."""
    (tmp_path / "bin").mkdir()
    binary = tmp_path / "bin" / "get_sleep"
    binary.write_text("")
    (tmp_path / "lib" / "python3.10" / "site-packages" / "asleep").mkdir(parents=True)
    return binary


def test_torch_is_pointed_at_the_installations_own_weights_and_not_the_home_folder(tmp_path):
    """A shared home cache is what two array tasks raced over; this is the fix for it."""
    binary = installation(tmp_path)
    asleep.point_torch_at_the_package(binary, download=False)
    home = Path(asleep.environment(binary)["TORCH_HOME"])
    assert (home / "hub").resolve() == asleep.hub_cache(binary).resolve()
    assert tmp_path in home.parents or home.parent == tmp_path


def test_pointing_torch_twice_is_harmless(tmp_path):
    binary = installation(tmp_path)
    asleep.point_torch_at_the_package(binary, download=False)
    asleep.point_torch_at_the_package(binary, download=False)
    assert (Path(asleep.environment(binary)["TORCH_HOME"]) / "hub").is_symlink()


def test_an_installation_without_the_package_is_refused(tmp_path):
    (tmp_path / "bin").mkdir()
    with pytest.raises(SystemExit, match="no asleep package"):
        asleep.hub_cache(tmp_path / "bin" / "get_sleep")


def test_the_windows_are_deleted_unless_something_will_train_on_them():
    assert "data2model.npy" in asleep.clear_away(keep_windows=False)
    assert "data2model.npy" not in asleep.clear_away(keep_windows=True)
    assert "raw.csv" in asleep.clear_away(keep_windows=True)  # nothing reads the parsed csv again either way
