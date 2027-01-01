"""What the three standby-pilot scorers share: person splits, the bootstrap over people, the sequence models
(KronLSTM, GRU) and a training loop that survives a requeue.

Imported by standby_pulse_forecast.py, standby_illness_alert.py and standby_glucose_hr.py, which run as uv scripts
from this folder (Python puts a script's own folder on its path). Only numpy is needed to import it; torch and
kron-fm are imported when a network is built, so the splits and the bootstrap are usable and tested without them.

KronLSTM here is kron-fm's `kron_core.blocks.KronLSTMBlock` (NX-AI's KronLSTM layer in kron-fm's residual block,
the block `krontime.glucose.KronLSTMForecaster` stacks), read in time order with a linear embedding in front and the
last step's state read out. It is trained from scratch in every script: kron-fm's glucose forecaster's checkpoints
were trained on MetaboNet, which contains HUPA-UCM, so they are never loaded here. Its CUDA kernels need a GPU.
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------- splits and intervals

def person_folds(people: Sequence[str], k: int, seed: int, strata: dict[str, int] | None = None) -> dict[str, int]:
    """Person -> fold in 0..k-1, seeded; with `strata` (person -> class) each class is dealt round the folds in turn,
    so the few people with an event spread evenly."""
    rng = np.random.default_rng(seed)
    people = sorted(set(people))
    groups: dict[int, list[str]] = {}
    for p in people:
        groups.setdefault((strata or {}).get(p, 0), []).append(p)
    out, offset = {}, 0
    for cls in sorted(groups):
        order = [groups[cls][i] for i in rng.permutation(len(groups[cls]))]
        for i, p in enumerate(order):
            out[p] = (i + offset) % k
        offset += len(order)
    return out


def person_split(people: Sequence[str], seed: int, fractions: tuple[float, float, float] = (0.7, 0.1, 0.2)
                 ) -> dict[str, str]:
    """Person -> "train", "val" or "test", seeded, by the given fractions of people."""
    people = sorted(set(people))
    order = [people[i] for i in np.random.default_rng(seed).permutation(len(people))]
    n_train = int(round(fractions[0] * len(order)))
    n_val = int(round(fractions[1] * len(order)))
    return {p: ("train" if i < n_train else "val" if i < n_train + n_val else "test") for i, p in enumerate(order)}


def bootstrap(n_people: int, stat: Callable[[np.ndarray], float], n: int = 2000, seed: int = 0
              ) -> tuple[float, float, float]:
    """The statistic on every person, and its 95 % interval from `n` resamples of the people with replacement.

    `stat` takes an index array into the people (repeats allowed) and returns one number; a resample where it is
    undefined (NaN) is dropped, and if most are, the interval is NaN (unknown, never a number that looks measured).
    """
    point = float(stat(np.arange(n_people)))
    rng = np.random.default_rng(seed)
    draws = np.array([stat(rng.integers(0, n_people, n_people)) for _ in range(n)], dtype=float)
    draws = draws[np.isfinite(draws)]
    if len(draws) < n / 2:
        return point, float("nan"), float("nan")
    return point, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def verdict(lo: float, hi: float, better_when: str = "lower") -> str:
    """Plain words for a difference's interval (model minus control): better, worse, or could not tell."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "unknown"
    if lo <= 0 <= hi:
        return "could not tell"
    below = hi < 0
    return "better" if below == (better_when == "lower") else "worse"


# ---------------------------------------------------------------- sequence models

def sequence_net(kind: str, in_dim: int, out_dim: int, d_model: int = 128, layers: int = 2, dropout: float = 0.1):
    """(B, T, in_dim) with NaN-free inputs -> (B, out_dim), read from the last step. kind: kronlstm or gru."""
    import torch
    from torch import nn

    if kind == "gru":
        class GRUNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Linear(in_dim, d_model)
                self.rnn = nn.GRU(d_model, d_model, layers, batch_first=True, dropout=dropout if layers > 1 else 0)
                self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, out_dim))

            def forward(self, x):
                h, _ = self.rnn(self.embed(x))
                return self.head(h[:, -1])
        return GRUNet()
    if kind != "kronlstm":
        raise ValueError(f"unknown sequence model {kind!r}")
    from kron_core.blocks import KronLSTMBlock

    class KronNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Linear(in_dim, d_model)
            self.blocks = nn.ModuleList([KronLSTMBlock(d_model, max(1, d_model // 32), 2 * d_model, dropout, i)
                                         for i in range(layers)])
            self.norm = nn.RMSNorm(d_model)
            self.head = nn.Linear(d_model, out_dim)

        def forward(self, x):
            h = self.embed(x)
            for b in self.blocks:
                h = b(h, None)
            return self.head(self.norm(h)[:, -1])
    return KronNet()


def fit(model, batch: Callable[[np.random.Generator], tuple], loss: Callable, steps: int, lr: float,
        checkpoint: Path, seed: int = 0, every: int = 250, log: Callable[[str], None] = print,
        accum: int = 1) -> None:
    """Train for `steps` optimiser steps with AdamW and a cosine schedule (5 % warm-up), saving to `checkpoint`
    every `every` steps and resuming from it when it exists, so a requeued job carries on where it stopped.

    `batch(rng)` returns tensors already on the model's device; its generator is seeded by `seed` and the step, so a
    resumed run draws the same batches it would have drawn. With `accum` above 1 each optimiser step sums the
    gradients of `accum` such batches (each loss divided by `accum`), so a batch too large for the card's memory is
    taken in parts: the KronLSTM backward over 2,016 steps ran out of an 11 GB 2080 Ti at 128 windows at once.
    """
    import torch
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    start = 0
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start = state["step"]
        log(f"resumed from {checkpoint} at step {start}")
    model.train()
    running = []
    for step in range(start, steps):
        rng = np.random.default_rng([seed, step])
        opt.zero_grad(set_to_none=True)
        value = 0.0
        for _ in range(accum):
            *inputs, target = batch(rng)
            part = loss(model(*inputs), target) / accum
            part.backward()
            value = value + part.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running.append(float(value))
        if (step + 1) % every == 0 or step + 1 == steps:
            log(f"step {step + 1}/{steps} loss {np.mean(running):.4f}")
            running = []
            tmp = checkpoint.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": step + 1}, tmp)
            os.replace(tmp, checkpoint)
    model.eval()


def predict(model, make: Callable[[np.ndarray], tuple], n: int, batch: int = 512) -> np.ndarray:
    """Run `model` over items 0..n-1 in batches; `make(index array)` returns the model's inputs on its device."""
    import torch
    out = []
    model.eval()
    with torch.inference_mode():
        for s in range(0, n, batch):
            out.append(model(*make(np.arange(s, min(n, s + batch)))).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0,))


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, default=str))


# ---------------------------------------------------------------- minutes to bins

def minute_bins(path: Path, width: int) -> dict:
    """A person's minute parquet (standby_build.py) -> arrays on a gap-free grid of `width`-minute bins.

    `hr`: the mean over the bin's minutes that have heart rate (NaN if none); `hr_minutes`: how many;
    `steps`: the bin's steps, counting a minute that has heart rate but no step row as 0 steps (Fitbit and Apple
    exports leave zero-step minutes out) and NaN when no minute of the bin has either (the watch was off);
    `start`: the first bin's start (numpy datetime64), `hours`: each bin's local clock hour (fractional).
    """
    import polars as pl
    d = pl.read_parquet(path)
    if d.height == 0:
        return {"start": None, "hr": np.zeros(0, np.float32), "hr_minutes": np.zeros(0, np.int16),
                "steps": np.zeros(0, np.float32), "hours": np.zeros(0, np.float32)}
    d = d.with_columns(pl.col("minute").dt.truncate(f"{width}m").alias("bin"),
                       (pl.col("steps").is_not_null() | pl.col("hr").is_not_null()).alias("known"),
                       pl.when(pl.col("steps").is_not_null()).then(pl.col("steps"))
                       .when(pl.col("hr").is_not_null()).then(0.0).otherwise(None).alias("st"))
    b = d.group_by("bin").agg(pl.col("hr").mean().alias("hr"), pl.col("hr").is_not_null().sum().alias("hr_minutes"),
                              pl.col("st").sum().alias("steps"), pl.col("known").any().alias("known"))
    start, end = b["bin"].min(), b["bin"].max()
    grid = pl.DataFrame({"bin": pl.datetime_range(start, end, f"{width}m", eager=True)}).with_columns(
        pl.col("bin").cast(b["bin"].dtype))
    g = grid.join(b, on="bin", how="left")
    known = g["known"].fill_null(False).to_numpy()
    steps = g["steps"].cast(pl.Float32).to_numpy().copy()
    steps[~known] = np.nan
    return {"start": np.datetime64(start), "hr": g["hr"].cast(pl.Float32).fill_null(float("nan")).to_numpy(),
            "hr_minutes": g["hr_minutes"].fill_null(0).cast(pl.Int16).to_numpy(), "steps": steps,
            "hours": (g["bin"].dt.hour() + g["bin"].dt.minute() / 60).cast(pl.Float32).to_numpy()}


# ---------------------------------------------------------------- NormWear-2, a frozen outside model

#: NormWear-2 (Luo et al. 2026, arXiv 2605.15465; Apache 2.0), pinned to the Hub revision read on 2027-01-01. Its code
#: comes with the weights (`trust_remote_code`), so the revision is pinned and nothing of it is copied here.
NORMWEAR_REPO = "mosaic-laboratory/normwear2"
NORMWEAR_REVISION = "3d1281c9994140056edfbbdedab57f2e6493dfaa"
#: How NormWear-2 reads a series, from its config and code: channels of any sampling rate, no rate given, cut into
#: patches of 16 samples, at most 256 patches (4,096 samples); no missing values (a NaN reaches its first
#: convolution); `get_embedding` takes the values as given, while `predict` z-scores each window itself.
NORMWEAR_PATCH = 16
NORMWEAR_MAX_SAMPLES = 4096


def load_normwear(device: str):
    """The pinned NormWear-2, in eval mode on `device`. Needs `transformers` (below 5) in the calling script."""
    from transformers import AutoModel
    model = AutoModel.from_pretrained(NORMWEAR_REPO, trust_remote_code=True, revision=NORMWEAR_REVISION)
    return model.eval().to(device)


def fill_gaps(x: np.ndarray) -> np.ndarray:
    """A 1-D series with NaN gaps -> the same series, gaps linearly interpolated (ends held), for a model that
    cannot read a missing value. All NaN stays all NaN: the caller decides what that means."""
    ok = np.isfinite(x)
    if ok.all() or not ok.any():
        return x.copy()
    i = np.arange(len(x))
    return np.interp(i, i[ok], x[ok]).astype(x.dtype)
