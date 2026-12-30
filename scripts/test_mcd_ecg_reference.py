"""Tests for mcd_ecg_reference: R peaks under a tall T wave and drift, leads that disagree, and unknown left out."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
pytest.importorskip("scipy")
import mcd_ecg_reference as m  # noqa: E402

FS = 500.0


def ecg(bpm: float, t_wave: float = 0.6, seed: int = 0) -> np.ndarray:
    """30 s of a sharp R (12 ms wide), a broad T wave 0.25 s later, breathing drift and noise."""
    t = np.arange(int(30 * FS)) / FS
    beats = np.arange(0.3, 30, 60 / bpm)
    x = sum(np.exp(-((t - b) / 0.012) ** 2) + t_wave * np.exp(-((t - b - 0.25) / 0.05) ** 2) for b in beats)
    return x + 0.5 * np.sin(2 * np.pi * 0.25 * t) + np.random.default_rng(seed).normal(0, 0.02, len(t))


@pytest.mark.parametrize("bpm", [48, 75, 100, 140])
def test_rate_counts_r_peaks_not_t_waves(bpm):
    assert abs(m.lead_rate(ecg(bpm, t_wave=1.2), FS) - bpm) < 1


def test_recording_is_unknown_when_leads_disagree_or_are_flat():
    good, flat = ecg(80), np.zeros(int(30 * FS))
    assert abs(m.recording_rate(np.array([good] * 7 + [flat] * 5), FS) - 80) < 1
    assert np.isnan(m.recording_rate(np.array([good] * 5 + [flat] * 7), FS))
    assert np.isnan(m.recording_rate(np.array([ecg(b) for b in (50, 60, 70, 80, 90, 100)]), FS))
    assert np.isnan(m.recording_rate(np.array([flat] * 12), FS))


def test_file_marks_far_windows_and_leaves_unknown_ones_out(tmp_path):
    (tmp_path / "ecg").mkdir()
    for name, bpm in (("1_after", 85), ("2_after", None)):
        lead = np.zeros(int(30 * FS)) if bpm is None else ecg(bpm)
        (tmp_path / "ecg" / f"{name}.json").write_text(json.dumps(
            {"frequency": 500, "data": [{"title": str(k), "values": lead.tolist()} for k in range(3)]}))
    with (tmp_path / "w.csv").open("w", newline="") as f:
        csv.writer(f).writerows([["person", "step", "window", "hr_truth"], [1, "after", 0, 88], [1, "after", 1, 30],
                                 [2, "after", 0, 80], [3, "after", 0, 80]])
    r = subprocess.run([sys.executable, str(Path(m.__file__)), "--mcd", str(tmp_path), "--windows", str(tmp_path / "w.csv"),
                        "--out", str(tmp_path / "o.csv")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    with (tmp_path / "o.csv").open() as f:
        assert [(x["person"], x["window"], x["ok"]) for x in csv.DictReader(f)] == [("1", "0", "1"), ("1", "1", "0")]
    assert json.loads(r.stdout) == {"recordings": 3, "ecg_missing": 1, "ecg_rate_unknown": 1, "windows": 4,
                                    "windows_checked": 2, "windows_confirmed": 1}


def test_two_ecgs_in_one_file_count_only_when_they_agree(tmp_path):
    def doc(bpm):
        return json.dumps({"frequency": 500, "data": [{"title": str(k), "values": ecg(bpm).tolist()} for k in range(3)]})
    for name, rates, want in (("same", (70, 76), 73), ("apart", (70, 95), None), ("one", (70,), 70)):
        path = tmp_path / f"{name}.json"
        path.write_text("".join(map(doc, rates)))
        got = m.ecg_rate(path)
        assert np.isnan(got) if want is None else abs(got - want) < 1
