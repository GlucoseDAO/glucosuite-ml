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
