"""build_dreamt_epochs.py on a real slice of DREAMT (DREAMT_DIR: the release), expected values from the raw rows."""
from __future__ import annotations

import csv
import math
import os
from collections import Counter
from pathlib import Path

import pytest

pl = pytest.importorskip("polars")
SRC = Path(os.environ.get("DREAMT_DIR", "/nonexistent"))
pytestmark = pytest.mark.skipif(not (SRC / "data_64Hz").is_dir(), reason="DREAMT_DIR unset or missing: not tested")


@pytest.fixture(scope="module")
def sliced(tmp_path_factory):
    # 30 minutes of S002 from the 5th hour (its preparation lasts about 2.5 h), where preparation has ended and stages change
    path = tmp_path_factory.mktemp("dreamt") / "S002_whole_df.csv"
    with (SRC / "data_64Hz" / "S002_whole_df.csv").open() as src, path.open("w") as dst:
        for i, line in enumerate(src):
            if i == 0 or 64 * 14400 < i <= 64 * 16200:
                dst.write(line)
    rows = list(csv.DictReader(path.open()))
    return path, rows


def test_stage_and_movement_of_each_epoch_come_from_its_own_samples(sliced):
    from build_dreamt_epochs import STAGES, epochs
    path, rows = sliced
    got, counts = epochs(path, "S002")
    by_epoch: dict[int, list] = {}
    for r in rows:
        by_epoch.setdefault(int(float(r["TIMESTAMP"]) // 30), []).append(r)
    expected = {}
    for k, rs in by_epoch.items():
        votes = Counter(r["Sleep_Stage"] for r in rs).most_common()
        top = sorted(s for s, n in votes if n == votes[0][1])[0]
        if top in STAGES:
            mags = [math.sqrt(sum(float(r[a]) ** 2 for a in ("ACC_X", "ACC_Y", "ACC_Z"))) / 64 for r in rs]
            expected[k] = (top, sum(max(m - 1, 0) for m in mags) / len(mags))
    assert set(got["epoch"].to_list()) == set(expected)
    for row in got.iter_rows(named=True):
        stage, enmo = expected[row["epoch"]]
        assert row["stage"] == stage and row["enmo"] == pytest.approx(enmo, rel=1e-9, abs=1e-12)
    assert sum(counts[s] for s in STAGES) == got.height
    assert len({row["stage"] for row in got.iter_rows(named=True)}) > 1
