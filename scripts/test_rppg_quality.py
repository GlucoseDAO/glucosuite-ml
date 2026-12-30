import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
pytest.importorskip("sklearn")
from rppg_quality import features, kept_scores, load, person_folds, slowed  # noqa: E402

FS = 30.0


def pulse(bpm: float, noise: float, seed: int = 0, seconds: float = 30.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS)) / FS
    return np.sin(2 * np.pi * bpm / 60 * t) + noise * rng.normal(size=len(t))


def test_a_clean_pulse_scores_clear_and_steady_and_noise_does_not():
    clean, noisy = features(pulse(72, 0.1), FS), features(pulse(72, 5.0), FS)
    assert abs(clean["hr"] - 72) < 1.5 and clean["half_gap"] < 3
    assert clean["snr"] > 0.6 > noisy["snr"] and clean["peak_ratio"] > 10 > noisy["peak_ratio"]


def test_a_rate_that_changes_mid_window_shows_as_a_half_gap():
    x = np.concatenate([pulse(60, 0.05)[:450], pulse(100, 0.05)[450:]])
    assert features(x, FS)["half_gap"] > 30


def test_a_flat_window_gives_the_worst_features_not_nan():
    f = features(np.zeros(900), FS)
    assert f["snr"] == 0.0 and f["half_gap"] == 120.0


def test_folds_keep_each_person_in_one_fold_and_use_all_folds():
    person = np.repeat([f"p{i}" for i in range(23)], 7)
    folds = person_folds(person)
    assert all(len(set(folds[person == p])) == 1 for p in set(person))
    assert set(folds) == set(range(5))


def test_kept_scores_keep_the_best_scored_share_and_bound_the_point():
    rng = np.random.default_rng(1)
    person = np.repeat(np.arange(40).astype(str), 10)
    err = rng.exponential(8, len(person))
    score = -err + rng.normal(0, 1, len(err))  # a score that tracks the error
    all_, half = kept_scores(score, err, person, 1.0, draws=300), kept_scores(score, err, person, 0.5, draws=300)
    assert all_["windows"] == len(err) and abs(half["share_kept"] - 0.5) < 0.01
    assert half["mae_bpm"][0] < all_["mae_bpm"][0]
    for k in ("mae_bpm", "within_5", "over_10"):
        assert half[k][1] <= half[k][0] <= half[k][2]
    assert np.isclose(all_["mae_bpm"][0], err.mean(), atol=1e-3)


def test_kept_scores_at_a_fixed_cut_keep_what_reaches_it():
    score, err = np.array([0.1, 0.7, 0.9, 0.69]), np.array([40.0, 2.0, 4.0, 40.0])
    k = kept_scores(score, err, np.array(list("abcd")), 1.0, draws=50, cut=0.7)
    assert k["windows"] == 2 and k["share_kept"] == 0.5 and k["mae_bpm"][0] == 3 and k["within_5"][0] == 1


def test_slowed_windows_carry_the_slowed_truth_and_show_an_overtone_taken_for_the_pulse():
    t = np.arange(900) / FS
    xs = [np.sin(2 * np.pi * 70 / 60 * t) + size * np.sin(2 * np.pi * 140 / 60 * t) for size in (0.3, 0.8)]
    xs.append(pulse(120, 0.1))  # 84 bpm when slowed: not a slow heart, left out
    truth = np.array([70.0, 70.0, 120.0])
    kept = slowed(xs, truth, FS, {"low": 40.0, "tilt": 1.0, "harmonic": 1.0})
    assert kept["windows"] == 2 and kept["truth_bpm"] == [49.0, 49.0]
    assert kept["readout"]["within_5"] == kept["highest_peak"]["within_5"] == 1
    tilted = slowed(xs, truth, FS, {"low": 40.0, "tilt": 1.0, "harmonic": 0.0})  # no credit for the overtone: it wins
    assert tilted["readout"]["read_at_1.5_times_or_more"] == 0.5


def test_a_window_is_scored_on_the_rate_the_gate_answers_not_the_scorers(tmp_path):
    x = (pulse(75, 0.1) + 2 * np.sin(2 * np.pi * 33 / 60 * np.arange(900) / FS)).astype(np.float32)  # a 33 bpm sway on top
    (tmp_path / "pulse").mkdir()
    np.savez(tmp_path / "pulse" / "1_before.npz", model=x[None], hz=FS)
    (tmp_path / "windows.csv").write_text("person,step,window,frames,frames_without_face,hr_model,hr_truth\n1,before,0,900,0,33,75\n")
    rows, _, _ = load(tmp_path, {"low": 45.0, "tilt": 0.0, "harmonic": 0.0})
    plain, _, _ = load(tmp_path, None)
    assert abs(rows[0]["hr_model"] - 75) < 2 and plain[0]["hr_model"] == plain[0]["hr"] >= 42
