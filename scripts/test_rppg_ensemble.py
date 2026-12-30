"""Tests for rppg_ensemble: the readout against a slow wave, the harmonic's place, the ensembles, and the split."""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
pytest.importorskip("scipy")
import rppg_ensemble as e  # noqa: E402
from score_rppg_ubfc import heart_rate  # noqa: E402

FS, N = 30.0, 900
T = np.arange(N) / FS


def wave(bpm: float, size: float = 1.0) -> np.ndarray:
    return size * np.sin(2 * np.pi * bpm / 60 * T)


def test_plain_readout_is_the_scorers_own():
    rng = np.random.default_rng(0)
    x = np.array([wave(b) + rng.normal(0, 2, N) for b in rng.uniform(45, 150, 40)])
    got = e.peak(*e.weighted(*e.spectra(x, FS), **e.PLAIN))
    assert np.allclose(got, [heart_rate(w, FS) for w in x])


def test_tuning_finds_the_pulse_under_a_larger_slow_wave():
    truth = np.linspace(70, 120, 30)
    x = np.array([wave(b) + wave(36, 1.4) for b in truth])
    bpm, q = e.spectra(x, FS)
    assert np.abs(e.peak(*e.weighted(bpm, q, **e.PLAIN)) - truth).min() > 25  # the slow wave wins every window
    best, tried = e.tune(bpm, q, truth)
    assert np.abs(e.peak(*e.weighted(bpm, q, **best)) - truth).max() < 2
    assert len(tried) == len(e.settings()) and min(t["mae"] for t in tried) == next(
        t["mae"] for t in tried if all(t[k] == best[k] for k in best))


def test_tuning_changes_nothing_when_nothing_helps():
    truth = np.linspace(60, 120, 20)
    bpm, q = e.spectra(np.array([wave(b) for b in truth]), FS)
    best, tried = e.tune(bpm, q, e.peak(*e.weighted(bpm, q, **e.PLAIN)))
    assert best == e.PLAIN and tried[0]["mae"] == 0


def test_harmonic_picks_the_wave_that_has_one():
    x = (wave(100, 1.0) + wave(200, 0.8) + wave(55, 1.1))[None]
    bpm, q = e.spectra(x, FS)
    assert abs(e.peak(*e.weighted(bpm, q, 30, 0, 0))[0] - 55) < 2
    assert abs(e.peak(*e.weighted(bpm, q, 30, 0, 1))[0] - 100) < 2


def test_harmonic_does_not_answer_half_the_pulse():
    x = (wave(110, 1.0) + wave(55, 0.45))[None]  # a small wave at half the pulse
    bpm, q = e.spectra(x, FS)
    assert abs(e.peak(*e.weighted(bpm, q, 30, 0, 1))[0] - 110) < 2


def test_ensembles_of_one_clear_and_one_lost_model():
    clear, lost = wave(90)[None], (wave(50) + wave(130, 0.95))[None]
    bpm, qa = e.spectra(clear, FS)
    _, qb = e.spectra(lost, FS)
    got = {k: v[0] for k, v in e.ensembles(bpm, qa, qb, e.PLAIN, e.PLAIN).items()}
    assert abs(got["clearer"] - 90) < 1 and abs(got["summed spectra"] - 90) < 1
    assert abs(got["higher"] - 90) < 1 and abs(got["lower"] - 50) < 1 and abs(got["mean"] - 70) < 1


def test_alike_counts_each_window_once():
    a, b = np.array([0.0, 1, 20, -30]), np.array([2.0, 30, 1, -31])
    s = e.alike(a, b)
    assert [s[k] for k in ("both_within_5", "only_first", "only_second", "neither")] == [0.25] * 4
    assert s["agree_with_each_other_within_5"] == 0.5 and s["mae_where_they_agree"] == 15
    assert s["mae_if_the_better_were_known"] == np.mean([0, 1, 1, 30])


def write_run(d: Path, rates: dict, truth: dict) -> Path:
    (d / "pulse").mkdir(parents=True)
    rows = []
    for p, bpm in rates.items():
        x = np.array([wave(bpm)], np.float32)
        np.savez(d / "pulse" / f"{p}_before.npz", model=x, truth=x, hz=FS)
        rows.append([p, "before", 0, heart_rate(x[0], FS), truth[p]])
    with (d / "windows.csv").open("w", newline="") as f:
        csv.writer(f).writerows([["person", "step", "window", "hr_model", "hr_truth"], *rows])
    return d


def test_a_person_in_both_splits_is_refused_and_a_clean_split_runs(tmp_path):
    truth = {str(p): 60.0 + 3 * p for p in range(12)}
    first, last = ({k: v for k, v in truth.items() if (int(k) < 6) == f} for f in (True, False))
    ta, tb = write_run(tmp_path / "ta", first, truth), write_run(tmp_path / "tb", first, truth)
    a, b = write_run(tmp_path / "a", last, truth), write_run(tmp_path / "b", {k: v - 9 for k, v in last.items()}, truth)

    def run(out, *test):
        return subprocess.run([sys.executable, str(Path(e.__file__)), "--tune", str(ta), str(tb), "--test", *map(str, test),
                               "--names", "A", "B", "--draws", "50", "--out", str(tmp_path / out)], capture_output=True, text=True)
    bad = run("o1", ta, tb)
    assert bad.returncode and "both the tune and the test" in bad.stderr
    good = run("o2", a, b)
    assert good.returncode == 0, good.stderr
    import json
    s = json.loads((tmp_path / "o2" / "scores.json").read_text())["all_windows"]["estimates"]
    assert s["A, plain"]["mae"][0] < 1 and abs(s["B, plain"]["bias"] + 9) < 1
    assert abs(s["A, plain"]["mae_minus"]["B, plain"][0] + 9) < 1
