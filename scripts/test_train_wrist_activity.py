"""train_wrist_activity.py: the person split, the cap and the features, on data whose answer is known."""
import numpy as np
import pytest

pytest.importorskip("polars")


def test_split_holds_out_whole_people_and_is_fixed_by_the_seed():
    from train_wrist_activity import split_people
    people = np.repeat([f"P{i:03d}" for i in range(1, 21)], 5)
    a, b = split_people(people, 7, 0.2), split_people(people, 7, 0.2)
    assert a == b and len(a) == 4 and a <= set(people)
    assert split_people(people, 8, 0.2) != a


def test_cap_limits_each_person_and_label():
    from train_wrist_activity import cap_per_person
    y = np.array([0] * 10 + [1] * 2 + [0] * 3)
    p = np.array(["A"] * 12 + ["B"] * 3)
    keep = cap_per_person(y, p, 4, 0)
    kept = list(zip(p[keep], y[keep]))
    assert kept.count(("A", 0)) == 4 and kept.count(("A", 1)) == 2 and kept.count(("B", 0)) == 3
    assert len(set(keep)) == len(keep)


def test_features_see_movement_and_its_rhythm():
    from train_wrist_activity import features
    t = np.arange(250) / 25
    still = np.zeros((1, 250, 3)); still[..., 2] = 1.0  # lying still: gravity only
    shake = still.copy(); shake[..., 2] += 0.5 * np.sin(2 * np.pi * 2 * t)  # a 2 Hz swing along gravity
    f = features(np.concatenate([still, shake]))
    assert f.shape == (2, 25)
    assert f[0, 6] == pytest.approx(0, abs=1e-6) and f[1, 6] > 0.3  # z's sd
    assert f[1, -3] > 10 * f[1, -1]  # the magnitude's power sits in 1-3 Hz, not 6-12 Hz
