# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""The measured error a packaging script writes beside each output value of `anymodel.json`.

A page or an app that runs a model has its answer and nothing to judge it by: 113 g of pepper looks as sure as
65 g. This module holds the one shape that says how far out the answer usually is, so every packaging script
writes the same thing and a reader needs no table of models:

    "values": [{"name": "carbs_g", "unit": "g", "low": 0, "high": 1000,
                "error": {"mae": 17.0, "low": 15.9, "high": 18.1, "guess": 19.3,
                          "on": "DFood-TJ, 3,280 dish photos it never trained on"}}]

`mae` is the mean absolute error in the value's own unit, `low` and `high` its 95 % interval over the test photos,
`guess` the same error for guessing that test set's own mean (so a reader can see a model that beats nothing), and
`on` says in plain words which data it was measured on. Only `mae` and `on` are required; a number is always in the
value's unit, never a percentage.

Nothing here knows any model: the caller passes numbers it read from that model's own scores file.
"""
from __future__ import annotations

import math


def measured(mae: float, on: str, low: float | None = None, high: float | None = None,
             guess: float | None = None) -> dict:
    """One `error` object, checked. Refuses what a reader could not trust rather than writing it."""
    def finite(name: str, value: float) -> float:
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{name} is {value}, which says nothing")
        if value < 0:
            raise ValueError(f"{name} is {value}: an absolute error is never negative")
        return round(value, 3)

    out = {"mae": finite("mae", mae)}
    if (low is None) != (high is None):
        raise ValueError("an interval needs both ends: give low and high, or neither")
    if low is not None:
        out["low"], out["high"] = finite("low", low), finite("high", high)
        if not out["low"] <= out["mae"] <= out["high"]:
            raise ValueError(f"the interval [{out['low']}, {out['high']}] does not hold the error {out['mae']}")
    if guess is not None:
        out["guess"] = finite("guess", guess)
    text = " ".join(str(on).split())
    if len(text) < 10:
        raise ValueError(f"on={on!r} does not say what it was measured on")
    out["on"] = text
    return out


def attach(values: list[dict], errors: dict[str, dict]) -> list[dict]:
    """Copy of `values` with each error under its value's `name`. Refuses a name no value carries, and a value
    given two errors; a value with no error keeps none, since silence is honest and a borrowed number is not."""
    names = [v["name"] for v in values]
    if len(set(names)) != len(names):
        raise ValueError(f"two output values share a name: {names}")
    unknown = sorted(set(errors) - set(names))
    if unknown:
        raise ValueError(f"no output value is called {unknown}; the values are {names}")
    out = []
    for v in values:
        v = dict(v)
        if v["name"] in errors:
            if "error" in v:
                raise ValueError(f"{v['name']} already carries an error")
            v["error"] = errors[v["name"]]
        out.append(v)
    return out
