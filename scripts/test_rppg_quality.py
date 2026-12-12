import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
pytest.importorskip("sklearn")
from rppg_quality import features, kept_scores, person_folds  # noqa: E402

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
