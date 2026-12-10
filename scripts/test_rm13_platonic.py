"""rm13_platonic: the orthonormal map, the neighbour mean and the mutual k-NN, on known cases."""
from __future__ import annotations

import numpy as np
import pytest

import rm13_platonic as pj


def test_the_map_recovers_a_rotation_into_a_wider_space():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 6))
    q, _ = np.linalg.qr(rng.normal(size=(9, 9)))
    w_true = q[:6]  # orthonormal rows, 6 -> 9
    w = pj.orthonormal_map(x, x @ w_true)
    assert np.allclose(w @ w.T, np.eye(6), atol=1e-8)
    assert np.allclose(x @ w, x @ w_true, atol=1e-6)


def test_knn_mean_takes_the_nearest_items_values():
    bank = np.array([[1.0, 0], [0.9, 0.1], [0, 1.0], [0.1, 0.9]])
    values = np.array([10.0, 20.0, 100.0, 200.0])
    assert pj.knn_mean(np.array([[1.0, 0.05]]), bank, values, k=2)[0] == pytest.approx(15.0)


def test_mutual_knn_is_one_for_the_same_space_and_near_chance_for_unrelated():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(300, 8))
    assert pj.mutual_knn(a, a @ np.linalg.qr(rng.normal(size=(8, 8)))[0], k=5) == pytest.approx(1.0)
    assert pj.mutual_knn(a, rng.normal(size=(300, 8)), k=5) < 0.1
