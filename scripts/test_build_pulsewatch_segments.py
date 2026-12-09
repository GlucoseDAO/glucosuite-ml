"""build_pulsewatch_segments.py on subject 002 of the real release (PULSEWATCH_DIR: its Synapse folder)."""
from __future__ import annotations

import csv
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

pl = pytest.importorskip("polars")
SRC = Path(os.environ.get("PULSEWATCH_DIR", "/nonexistent"))
SCRIPT = Path(__file__).with_name("build_pulsewatch_segments.py")
pytestmark = pytest.mark.skipif(not (SRC / "03_Labels").is_dir(), reason="PULSEWATCH_DIR unset or missing: not tested")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("pw") / "out"
    subprocess.run([sys.executable, str(SCRIPT), "--src", str(SRC), "--out", str(out), "--subjects", "002,035,407", "--workers", "1"],
                   check=True, capture_output=True)
    return pl.read_parquet(out / "segments.parquet")


@pytest.mark.parametrize("subject,column,trial", [("002", 0, "01_Clinical_Trial"), ("035", 1, "01_Clinical_Trial"),
                                                   ("407", 1, "02_AF_Trial")])
def test_every_kept_segment_is_its_raw_file_with_its_label(built, subject, column, trial):
    # 002 writes one number per line; 035 three columns (time, PPG, 0); 407 four (time, PPG, n, time)
    # a label file's name is not always its subject (the file named 035 holds 029's keys): read them all
    from build_pulsewatch_segments import labels
    raw_labels = {k: v for k, v in labels(SRC / "03_Labels")[0].items() if k.startswith(subject + "_")}
    mine = built.filter(pl.col("subject") == subject)
    kept = {k for k, v in raw_labels.items() if v in (0, 1, 2)}
    assert set(mine["key"]) <= kept and len(mine) > 0.99 * len(kept)
    assert all(raw_labels[k] == v for k, v in zip(mine["key"], mine["label"]))
    sample = dict(zip(mine["key"][:5].to_list(), mine["ppg"][:5].to_list()))
    with tarfile.open(SRC / trial / f"{subject}_final.tar") as tar:
        for member in tar.getmembers():
            key = Path(member.name).stem
            if key in sample:
                lines = [line.split() for line in tar.extractfile(member).read().splitlines() if line.strip()]
                raw = np.array([line[column] for line in lines], dtype=np.float64).astype(np.float32)
                np.testing.assert_array_equal(np.array(sample.pop(key), dtype=np.float32), raw)
    assert not sample


def test_an_unknown_layout_is_refused():
    from build_pulsewatch_segments import ppg_values
    assert ppg_values(b"1 2\n" * 1500) is None and ppg_values(b"1\n" * 1499) is None
    assert ppg_values(b"5 7 0\n" * 1500).tolist() == [7.0] * 1500
    assert ppg_values(b"5 7 80 5\n" * 1500).tolist() == [7.0] * 1500 and ppg_values(b"1 2 3 4 5\n" * 1500) is None


def test_conflicting_labels_are_dropped_and_negative_codes_never_kept(tmp_path):
    from build_pulsewatch_segments import labels
    (tmp_path / "a.csv").write_text("table_file_name,final_AF_GT_20230921\nx,0.0\ny,1.0\nz,-3.0\n")
    (tmp_path / "b.csv").write_text("table_file_name,final_AF_GT_20230921\nx,2.0\ny,1.0\n")
    got, notes = labels(tmp_path)
    assert got == {"y": 1, "z": -3} and notes["conflicting labels"] == 1
