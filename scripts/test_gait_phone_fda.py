"""gait_phone_fda.py: heel strikes, passes, matching and step times, on inputs whose answer is known."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from gait_phone_fda import NAME, match, passes, random_rotation, step_times, strikes  # noqa: E402


def test_strikes_are_rising_edges_only():
    c = np.array([0, 0, 1, 1, 0, 1, 0, 0, 1])
    assert strikes(c).tolist() == [2, 5, 8]
    assert strikes(np.zeros(10)).size == 0 and strikes(np.ones(10)).size == 0  # a foot already down is no strike


def test_passes_split_on_long_gaps_and_drop_single_strikes():
    ev = np.array([100, 160, 220, 600, 650, 1200])
    assert passes(ev) == [(100, 220), (600, 650)]  # 1200 alone is no pass
    assert passes(np.array([])) == []


def test_match_is_one_to_one_within_tolerance():
    pairs = match(np.array([10, 12, 50, 90]), np.array([11, 48, 70]))
    assert sorted(pairs) == [(12, 11), (50, 48)] or sorted(pairs) == [(10, 11), (50, 48)]
    assert len({f for f, _ in pairs}) == len(pairs) == len({t for _, t in pairs})
    assert match(np.array([0]), np.array([6])) == []  # 60 ms is outside 50 ms


def test_step_times_stay_within_a_pass():
    ev = np.array([100, 150, 200, 600, 660])
    st = step_times(ev, [(100, 200), (600, 660)])
    assert np.allclose(sorted(st), [0.5, 0.5, 0.6])  # the 400-frame gap between passes is not a step


def test_rotation_keeps_lengths():
    r = random_rotation(np.random.default_rng(1))
    v = np.random.default_rng(2).normal(size=(50, 3)).astype(np.float32)
    assert np.allclose(np.linalg.norm(v @ r.T, axis=1), np.linalg.norm(v, axis=1), atol=1e-5)
    assert np.isclose(np.linalg.det(r), 1.0, atol=1e-5)


def test_file_names_give_the_android_place():
    m = NAME.match("S001_iOSback_ANDROIDthigh_135deg_curve.csv")
    assert m.groups() == ("S001", "back", "thigh", "135", "curve")
    assert NAME.match("SYNAPSE_METADATA_MANIFEST.tsv") is None


def test_export_graph_computes_the_training_features():
    """The ONNX wrapper's in-graph features equal features() on the same raw values."""
    torch = pytest.importorskip("torch")
    from gait_phone_fda import Steps, features
    rng = np.random.default_rng(3)
    acc = rng.normal(0, 3, (200, 3)).astype(np.float32) + np.array([0, 9.81, 0], np.float32)
    gyr = rng.normal(0, 1, (200, 3)).astype(np.float32)
    seen = {}

    class Spy(torch.nn.Module):
        def forward(self, x):
            seen["x"] = x
            return x[:, :1]
    Steps(Spy())(torch.tensor(np.concatenate([acc, gyr], 1).T[None]))
    assert np.allclose(seen["x"][0].numpy(), features(acc, gyr), atol=1e-5)
