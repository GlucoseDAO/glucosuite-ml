import pytest

from rppg_face_package import QUALITY_MIN, manifest

STATE = [f"s{i}" for i in range(3)]
IN = [("arg_0.1", [1, 1, 36, 36, 3])] + [(k, [1]) for k in STATE] + [("dt", [1])]
OUT = [("pulse", [1, 1])] + [(f"o{i}", [1]) for i in range(3)]


def test_state_outputs_feed_state_inputs_in_order_and_names_match_the_graph():
    m = manifest(IN, OUT, STATE, None)
    st = m["input"]["state"]
    assert st["inputs"] == STATE and st["outputs"] == ["o0", "o1", "o2"]
    assert m["input"]["tensor"] == "arg_0.1" and m["input"]["time_step_tensor"] == "dt"
    assert m["output"]["tensor"] == "pulse" and m["quality"]["min"] == QUALITY_MIN
    assert m["reference"] is None  # said, never filled in


def test_a_graph_whose_state_does_not_line_up_refuses():
    with pytest.raises(ValueError):
        manifest(IN, OUT, list(reversed(STATE)), None)
    with pytest.raises(ValueError):
        manifest(IN, OUT[:-1], STATE, None)


def test_notes_give_the_scores_on_other_people_when_there_are_some():
    from rppg_face_package import QUALITY_MIN, notes
    q = {"people": 400, "auroc": {"gate_cross_validated": 0.86}, "gate": {"1.0": "tune"}}
    assert notes(q)["kept"] == {"1.0": "tune"} and "400 people" in notes(q)["scored_on"]
    q |= {"readout": {"low": 40}, "test": {"people": 200, "auroc": 0.87, "gate": {"1.0": "test"}, f"gate_at_{QUALITY_MIN}": "cut"}}
    n = notes(q)
    assert (n["auroc"], n["kept"], n["kept_at_the_apps_cut"]) == (0.87, {"1.0": "test"}, "cut")
    assert "200 people" in n["scored_on"] and "400 other people" in n["scored_on"]


def test_the_manifests_clock_rule_is_the_one_the_model_was_scored_with():
    """The rule as the manifest words it, followed on a 24 fps camera with uneven steps and on a 60 fps one, gives the
    ticks of the scorer's own clock."""
    import numpy as np
    pytest.importorskip("scipy")
    pytest.importorskip("cv2")
    from score_rppg_zoo_mcd import on_clock
    c = manifest(IN, OUT, STATE, None)["input"]["clock"]
    rng = np.random.default_rng(0)
    for steps in (rng.choice([0.031, 0.047, 0.048], 300), np.full(300, 1 / 60)):
        times = 7.0 + np.cumsum(steps)
        ran, n = [], 0
        for k, t in enumerate(times):
            while times[0] + (n - c["due"]) / c["hz"] <= t:
                ran.append((n, k))
                n += 1
        assert ran == list(on_clock(times, ((k, k) for k in range(len(times))), c["hz"]))
        assert abs(len(ran) - (times[-1] - times[0]) * 30) <= 2
