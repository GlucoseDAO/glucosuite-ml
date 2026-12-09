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
    subprocess.run([sys.executable, str(SCRIPT), "--src", str(SRC), "--out", str(out), "--subjects", "002", "--workers", "1"],
                   check=True, capture_output=True)
    return pl.read_parquet(out / "segments.parquet")


def test_every_kept_segment_is_its_raw_file_with_its_label(built):
    raw_labels = {r["table_file_name"]: int(float(r["final_AF_GT_20230921"]))
                  for r in csv.DictReader((SRC / "03_Labels" / "002_final_attemp_4_1_Dong.csv").open()) if r["final_AF_GT_20230921"]}
    assert set(built["key"]) == {k for k, v in raw_labels.items() if v in (0, 1, 2)}
    assert all(raw_labels[k] == v for k, v in zip(built["key"], built["label"]))
    sample = dict(zip(built["key"][:5].to_list(), built["ppg"][:5].to_list()))
    with tarfile.open(SRC / "01_Clinical_Trial" / "002_final.tar") as tar:
        for member in tar.getmembers():
            key = Path(member.name).stem
            if key in sample:
                raw = np.array(tar.extractfile(member).read().split(), dtype=np.float64).astype(np.float32)
                np.testing.assert_array_equal(np.array(sample.pop(key), dtype=np.float32), raw)
    assert not sample


def test_conflicting_labels_are_dropped_and_negative_codes_never_kept(tmp_path):
    from build_pulsewatch_segments import labels
    (tmp_path / "a.csv").write_text("table_file_name,final_AF_GT_20230921\nx,0.0\ny,1.0\nz,-3.0\n")
    (tmp_path / "b.csv").write_text("table_file_name,final_AF_GT_20230921\nx,2.0\ny,1.0\n")
    got, notes = labels(tmp_path)
    assert got == {"y": 1, "z": -3} and notes["conflicting labels"] == 1
