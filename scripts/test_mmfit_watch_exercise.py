"""Tests for mmfit_watch_exercise: the grid, window labels and the repetition counter, on MM-Fit's row formats."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from mmfit_watch_exercise import CLASSES, HZ, WIN, count_reps, on_grid, read_labels, window_labels, windows  # noqa: E402


def imu_rows(t_s, xyz, frame_hz=30.0):
    """MM-Fit rows `frame, ms, x, y, z` for times t_s."""
    return np.column_stack([np.floor(t_s * frame_hz), t_s * 1000.0, xyz])


def test_on_grid_puts_both_sensors_on_one_clock_and_keeps_the_frame_number():
    rng = np.random.default_rng(0)
    ta = np.cumsum(rng.uniform(0.008, 0.012, 3000)) + 100.0
    tg = np.cumsum(rng.uniform(0.008, 0.012, 3000)) + 100.5
    acc = imu_rows(ta, np.column_stack([np.sin(ta), np.cos(ta), ta]))
    gyr = imu_rows(tg, np.column_stack([2 * tg, -tg, np.zeros_like(tg)]))
    acc = np.vstack([acc[:10], acc[9:10], acc[10:]])  # a repeated timestamp, as the watch writes sometimes
    t, frame, x = on_grid(acc, gyr)
    assert t[0] >= tg[0] and t[-1] <= min(ta[-1], tg[-1])
    assert np.allclose(np.diff(t), 1 / HZ)
    assert np.allclose(x[0], np.sin(t), atol=1e-3) and np.allclose(x[2], t, atol=1e-3)
    assert np.allclose(x[3], 2 * t, atol=1e-3)
    assert np.allclose(frame, t * 30.0, atol=1.0)


def test_on_grid_refuses_sensors_that_barely_overlap():
    t = np.arange(0, 10, 0.01)
    acc = imu_rows(t, np.zeros((len(t), 3)))
    gyr = imu_rows(t + 8.0, np.zeros((len(t), 3)))
    with pytest.raises(ValueError, match="overlap only"):
        on_grid(acc, gyr)


def test_window_labels_follow_the_set_the_centre_falls_in(tmp_path):
    lab = tmp_path / "w99_labels.csv"
    lab.write_text("300,600,10,squats\n900,1200,9,pushups\n")
    sets = read_labels(lab)
    assert sets == [(300, 600, 10, "squats"), (900, 1200, 9, "pushups")]
    frame = np.arange(0, 1500 * 50 / 30) * 30 / 50  # 50 Hz grid of a 30 fps frame count
    x = np.zeros((6, len(frame)))
    st = windows(x, 1.0)
    y = window_labels(frame, sets, st)
    centre = frame[st + WIN // 2]
    want = np.where((centre >= 300) & (centre <= 600), CLASSES.index("squats"),
                    np.where((centre >= 900) & (centre <= 1200), CLASSES.index("pushups"), 0))
    assert np.array_equal(y, want) and {0, CLASSES.index("squats"), CLASSES.index("pushups")} == set(y.tolist())


def test_read_labels_refuses_an_unknown_exercise(tmp_path):
    lab = tmp_path / "w99_labels.csv"
    lab.write_text("1,2,10,burpees\n")
    with pytest.raises(ValueError, match="burpees"):
        read_labels(lab)


@pytest.mark.parametrize("reps,period,second", [(10, 2.5, 0.3), (12, 1.2, 0.3), (8, 3.5, 0.3), (10, 3.0, 0.9)])
def test_count_reps_recovers_the_number_of_cycles(reps, period, second):
    """`second` is the bump at twice the rate (down and up of a squat); at 0.9 it makes a lower peak at half the period."""
    rng = np.random.default_rng(reps)
    t = np.arange(0, reps * period, 1 / HZ)
    axis = np.array([0.6, 0.0, 0.8])
    wave = np.sin(2 * np.pi * t / period) + second * np.sin(4 * np.pi * t / period)
    acc = axis[:, None] * wave[None, :] * 3 + np.array([0, 9.8, 0])[:, None] + rng.normal(0, 0.2, (3, len(t)))
    got, p = count_reps(acc)
    assert abs(p - period) < 0.1 and round(got) == reps


@pytest.mark.parametrize("seconds", [0.2, 0.5, 1.0, 1.9])
def test_count_reps_says_unknown_for_a_set_too_short(seconds):
    rng = np.random.default_rng(1)
    got, p = count_reps(rng.normal(0, 1, (3, int(seconds * HZ))))
    assert np.isnan(got) and np.isnan(p)


@pytest.mark.filterwarnings("error")
def test_count_reps_says_unknown_for_a_still_watch():
    got, p = count_reps(np.tile(np.array([[0.0], [9.8], [0.0]]), (1, int(20 * HZ))))
    assert np.isnan(got) and np.isnan(p)
