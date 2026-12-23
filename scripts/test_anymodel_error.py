"""Tests for anymodel_error: the measured-error object a packaging script writes, and what it refuses."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import anymodel_error as ae  # noqa: E402

ON = "DFood-TJ, 3,280 dish photos it never trained on"


def test_a_whole_error_keeps_every_number_and_tidies_the_words():
    got = ae.measured(17.04321, "  DFood-TJ,\n  3,280 dish photos it never trained on ", 15.9, 18.1, guess=19.3)
    assert got == {"mae": 17.043, "low": 15.9, "high": 18.1, "guess": 19.3, "on": ON}
    assert json.loads(json.dumps(got)) == got


def test_the_smallest_error_is_the_miss_and_where_it_was_measured():
    assert ae.measured(5.1, "APPA-REAL test faces, 1,978 photos") == {
        "mae": 5.1, "on": "APPA-REAL test faces, 1,978 photos"}


@pytest.mark.parametrize("kwargs, says", [
    ({"mae": float("nan")}, "says nothing"),
    ({"mae": -1.0}, "never negative"),
    ({"mae": 5.0, "low": 4.0}, "both ends"),
    ({"mae": 5.0, "high": 6.0}, "both ends"),
    ({"mae": 5.0, "low": 6.0, "high": 7.0}, "does not hold the error"),
    ({"mae": 5.0, "low": 3.0, "high": 4.0}, "does not hold the error"),
    ({"mae": 5.0, "guess": -2.0}, "never negative"),
])
def test_an_error_a_reader_could_not_trust_is_refused(kwargs, says):
    with pytest.raises(ValueError, match=says):
        ae.measured(on=ON, **kwargs)


@pytest.mark.parametrize("on", ["", "   ", "ACETADA", "\n\n"])
def test_an_error_with_no_test_set_named_is_refused(on):
    with pytest.raises(ValueError, match="measured on"):
        ae.measured(5.0, on)


def values():
    return [{"name": "carbs_g", "unit": "g", "low": 0, "high": 1000},
            {"name": "mass_g", "unit": "g", "low": 0, "high": 5000}]


def test_attach_puts_each_error_under_its_own_value_and_leaves_the_rest_bare():
    err = ae.measured(17.0, ON)
    got = ae.attach(values(), {"carbs_g": err})
    assert [v["name"] for v in got] == ["carbs_g", "mass_g"]
    assert got[0]["error"] == err and "error" not in got[1]
    assert got[0]["unit"] == "g" and got[0]["high"] == 1000


def test_attach_does_not_touch_what_it_was_given():
    original = values()
    ae.attach(original, {"mass_g": ae.measured(55.4, ON)})
    assert original == values()


def test_attach_refuses_an_error_for_a_value_the_model_does_not_have():
    with pytest.raises(ValueError, match="fibre_g"):
        ae.attach(values(), {"fibre_g": ae.measured(2.0, ON)})


def test_attach_refuses_two_values_of_one_name():
    same = values() + [{"name": "carbs_g", "unit": "g"}]
    with pytest.raises(ValueError, match="share a name"):
        ae.attach(same, {"carbs_g": ae.measured(17.0, ON)})


def test_attach_refuses_to_overwrite_an_error_already_there():
    already = values()
    already[0]["error"] = ae.measured(1.0, ON)
    with pytest.raises(ValueError, match="already carries"):
        ae.attach(already, {"carbs_g": ae.measured(17.0, ON)})
