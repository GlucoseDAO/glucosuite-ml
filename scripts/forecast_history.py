#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "polars>=1.0"]
# ///
"""The forecast history rule, shared by everything that reads a benchmark set.

A person's rows become a five-minute array, the array is prepared by the masked-history rule of
`docs/model-contract.md`, and the steps that may serve as forecast origins are picked from it. The
scorer (`benchmark_heldout.py`) and the case cutter (`build_forecast_cases.py`) both import these,
so an origin cut by one is an origin the other would have cut: a second copy of the rule would
quietly let the two disagree, and the disagreement would look like a model result.

Nothing here reads a model or a file. It is importable on its own, with no onnxruntime.
"""
from __future__ import annotations

import numpy as np
import polars as pl

STEP_MINUTES = 5
HORIZONS = (30, 60, 90, 120, 240, 360, 600)
CHANNELS = ("glucose_mgdl", "basal_u_per_h", "bolus_u", "carbs_g")


def origin_clock(first_time) -> np.datetime64:
    """The person's first row, to the minute, in a unit polars takes (it refuses minute-unit datetimes)."""
    return np.datetime64(first_time.replace(second=0, microsecond=0), "m").astype("datetime64[s]")


def grid(person: pl.DataFrame) -> np.ndarray:
    """Rows to a (steps, 4) float32 array on a five-minute grid, NaN where the table has nothing."""
    minutes = (person["time"].dt.epoch("s").to_numpy() // 60).astype(np.int64)
    slot = np.rint((minutes - minutes[0]) / STEP_MINUTES).astype(np.int64)
    data = np.full((int(slot[-1]) + 1, 4), np.nan, dtype=np.float32)
    data[slot] = person.select(CHANNELS).to_numpy()
    return data


def masked_history(raw: np.ndarray, bridge: int, carry: int) -> tuple[np.ndarray, np.ndarray]:
    """The rule of `MaskedForecastHistory`: returns the prepared array and each step's stretch start
    (-1 before the first reading). Causal, so one pass serves every origin."""
    steps = len(raw)
    out = np.full((steps, 4), np.nan, dtype=np.float32)
    start_of = np.full(steps, -1, dtype=np.int64)
    glucose = np.where(np.isfinite(raw[:, 0]) & (raw[:, 0] > 0), raw[:, 0], np.nan)
    start, last = -1, -1
    basal, basal_at = np.nan, -carry - 1
    logged = [False, False]
    for i in range(steps):
        if np.isfinite(glucose[i]):
            if start < 0 or i - last - 1 > bridge:
                start = i
                basal, basal_at = np.nan, -carry - 1
                logged = [False, False]
            last = i
        if start < 0:
            continue
        start_of[i] = start
        out[i, 0] = glucose[i]
        if np.isfinite(raw[i, 1]):
            basal, basal_at = raw[i, 1], i
        if i - basal_at <= carry:
            out[i, 1] = basal
        for c in (2, 3):
            value = raw[i, c]
            if np.isfinite(value) and value > 0:
                logged[c - 2] = True
            if logged[c - 2]:
                out[i, c] = value if np.isfinite(value) else 0.0
    return out, start_of


def origins(prepared: np.ndarray, start_of: np.ndarray, chunk: int, stride: int, warm: int, horizon: int) -> np.ndarray:
    """Steps that end a stream chunk of their stretch, hold a reading, and have `warm` steps behind."""
    index = np.arange(len(prepared))
    since = index - start_of + 1
    keep = (start_of >= 0) & (since % chunk == 0) & (since % stride == 0) & (since >= warm)
    keep &= np.isfinite(prepared[:, 0]) & (index + horizon < len(prepared))
    return index[keep]
