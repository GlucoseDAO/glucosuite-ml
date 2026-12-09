"""build_sleep_accel_epochs.py: epochs from files in the release's layout, values computed from the fixture, and the
real release when SLEEP_ACCEL_DIR is set."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pl = pytest.importorskip("polars")
REAL = Path(os.environ.get("SLEEP_ACCEL_DIR", "/nonexistent"))
real = pytest.mark.skipif(not (REAL / "labels").is_dir(), reason="SLEEP_ACCEL_DIR unset or missing: not tested")


def release(root: Path, sid: str = "42", codes=(0, 1, 2, 3, 4, 5, -1, 2), motion_epochs=None, steps=True) -> Path:
    for d in ("labels", "motion", "heart_rate", "steps"):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / "labels" / f"{sid}_labeled_sleep.txt").write_text("".join(f"{30 * k} {c}\n" for k, c in enumerate(codes)))
    rng = np.random.default_rng(1)
    t = np.arange(-60, 30 * len(codes), 0.02)  # 50 Hz, starting before the labels
    if motion_epochs is not None:
        t = t[np.isin(t // 30, motion_epochs)]
    xyz = rng.normal(0, 0.05, (len(t), 3)) + [0, 0, -1]
    (root / "motion" / f"{sid}_acceleration.txt").write_text("".join(f"{a} {x} {y} {z}\n" for a, (x, y, z) in zip(t, xyz)))
    hr_t = np.arange(-20, 30 * len(codes), 7.0)
    (root / "heart_rate" / f"{sid}_heartrate.txt").write_text("".join(f"{a},{60 + a % 11}\n" for a in hr_t))
    if steps:
        (root / "steps" / f"{sid}_steps.txt").write_text("-600,5\n0,7\n")
    return root


def test_stages_features_and_drops(tmp_path):
    from build_sleep_accel_epochs import epochs
    src = release(tmp_path)
    out, counts = epochs(src, "42")
    assert out["stage"].to_list() == ["W", "N1", "N2", "N3", "N3", "R", "N2"]  # -1 dropped, 3 and 4 both N3
    assert out["epoch"].to_list() == [0, 1, 2, 3, 4, 5, 7]
    assert counts["unscored_or_other"] == 1 and counts["epochs"] == 7
    motion = pl.read_csv(src / "motion" / "42_acceleration.txt", separator=" ", has_header=False, new_columns=["t", "x", "y", "z"])
    first = motion.filter((pl.col("t") >= 0) & (pl.col("t") < 30))
    mag = np.sqrt(first["x"].to_numpy() ** 2 + first["y"].to_numpy() ** 2 + first["z"].to_numpy() ** 2)
    row = out.row(0, named=True)
    assert row["samples"] == len(mag)
    assert row["enmo"] == pytest.approx(np.clip(mag - 1, 0, None).mean())
    assert row["acc_sd"] == pytest.approx(mag.std(ddof=1))
    hr = pl.read_csv(src / "heart_rate" / "42_heartrate.txt", has_header=False, new_columns=["t", "hr"])
    assert row["hr"] == pytest.approx(hr.filter((pl.col("t") >= 0) & (pl.col("t") < 30))["hr"].mean())
    assert out["eda"].null_count() == out.height and out["temp"].null_count() == out.height
    assert out.columns[:11] == ["sid", "epoch", "hours", "stage", "enmo", "acc_sd", "acc_counts", "hr", "hr_sd", "eda", "temp"]


def test_steps_come_from_the_bin_the_epoch_starts_in_and_end_with_it(tmp_path):
    from build_sleep_accel_epochs import epochs
    out, _ = epochs(release(tmp_path, codes=[0] * 25), "42")
    by_epoch = dict(zip(out["epoch"].to_list(), out["steps_10min"].to_list()))
    assert by_epoch[0] == 7 and by_epoch[19] == 7  # bin [0, 600) s
    assert by_epoch[20] is None  # after the last bin: unknown, not zero


def test_an_epoch_without_motion_keeps_its_stage_with_null_movement(tmp_path):
    from build_sleep_accel_epochs import epochs
    out, counts = epochs(release(tmp_path, codes=[0, 2, 2], motion_epochs=[0, 2], steps=False), "42")
    gap = out.filter(pl.col("epoch") == 1).row(0, named=True)
    assert gap["stage"] == "N2" and gap["samples"] == 0 and gap["enmo"] is None
    assert counts["no_motion"] == 1
    assert out["steps_10min"].null_count() == out.height


def test_a_malformed_row_is_refused(tmp_path):
    from build_sleep_accel_epochs import epochs
    src = release(tmp_path)
    (src / "labels" / "42_labeled_sleep.txt").write_text("0 0\n30\n")
    with pytest.raises(SystemExit):
        epochs(src, "42")


@real
def test_real_release_one_subject():
    from build_sleep_accel_epochs import epochs
    sid = sorted(p.name.split("_")[0] for p in (REAL / "labels").glob("*_labeled_sleep.txt"))[0]
    out, counts = epochs(REAL, sid)
    labels = pl.read_csv(REAL / "labels" / f"{sid}_labeled_sleep.txt", separator=" ", has_header=False, new_columns=["t", "c"])
    assert out.height == labels.filter(pl.col("c").is_in([0, 1, 2, 3, 4, 5])).height
    assert set(out["stage"].unique()) <= {"W", "N1", "N2", "N3", "R"}
    assert out["enmo"].drop_nulls().median() < 0.05  # a sleeping wrist barely moves: the units are g
    assert out["hr"].drop_nulls().is_between(30, 200).all()
