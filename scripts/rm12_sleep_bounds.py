# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0", "lightgbm>=4.5", "scikit-learn>=1.5"]
# ///
"""Sleep onset and final wake from the wrist, against PSG, scored by person (RM12, Astra's idea 6).

    uv run --script scripts/rm12_sleep_bounds.py --epochs EPOCHS.parquet --out OUT_DIR [--folds 5] [--seed 0]

EPOCHS has DREAMT's epoch schema (`build_dreamt_epochs.py`): sid, epoch (30 s index), stage W/N1/N2/N3/R, and the
wrist features enmo, acc_sd, acc_counts, hr, hr_sd, eda, temp (a column may be all null: a watch has no eda).

What the user would see is two times a night, so they are scored directly; an epoch-level kappa does not measure
them. Truth, from PSG: onset is the first epoch scored as any sleep stage; final wake is the end of the last one.

Methods, each fitted on the training people of the same person-grouped folds:
- `latency`: no wrist data. Onset is the record's start plus the training people's median sleep latency; final
  wake is the record's end minus their median time awake after the last sleep. It measures how much the lab's
  fixed lights-out and lights-on give away; a wrist method that does not beat it learned the protocol.
- `cole-kripke`: the Cole-Kripke rule of `rm10_sleep_score.py`, its scale P chosen on the training people.
- `features`: LightGBM on the features of `rm10_sleep_score.py` without the hours since lights out, which a watch
  at home does not know. Same fixed settings: 300 trees, 31 leaves, learning rate 0.05.

The epoch guesses become two times by one rule, written before any scoring: onset is the first epoch of the first
run of at least 20 consecutive sleep guesses (10 minutes); final wake is the end of the last such run. A night with
no such run has no onset and no final wake: it is counted, never filled in.

Per person: absolute error of onset and of final wake in minutes, the error of total sleep time (minutes, signed),
and sleep/wake kappa. Summary: means over people with 95 % bootstrap intervals over people; the median absolute
error too, since one bad night can carry a mean. Written to OUT_DIR: `scores.csv`, `summary.csv`, `run.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from rm10_sleep_score import CK_GRID, FEATURES, cole_kripke_score, features, kappa  # noqa: E402

RUN = 20  # epochs of sustained sleep that open or close the night: 10 minutes
EPOCH_MIN = 0.5


def bounds(sleep: np.ndarray, run: int = RUN) -> tuple[int | None, int | None]:
    """First epoch of the first run of `run` sleep epochs, and the end (exclusive) of the last such run."""
    onset = end = None
    length = 0
    for i, asleep in enumerate(sleep):
        length = length + 1 if asleep else 0
        if length == run and onset is None:
            onset = i - run + 1
        if length >= run:
            end = i + 1
    return onset, end


def truth_bounds(sleep: np.ndarray) -> tuple[int | None, int | None]:
    """PSG: the first sleep epoch, and the end of the last one."""
    idx = np.flatnonzero(sleep)
    return (int(idx[0]), int(idx[-1]) + 1) if idx.size else (None, None)


def guesses(epochs: pl.DataFrame, folds: int, seed: int) -> tuple[pl.DataFrame, dict[str, np.ndarray], dict]:
    """Out-of-fold sleep guesses per epoch for the wrist methods, and the latency control's per-person times."""
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold

    table = features(epochs)
    people = table["sid"].to_numpy()
    columns = [c for c in table.columns if c in FEATURES or c.endswith(("_m5", "_m21", "_dev"))]
    x = table.select(columns).to_numpy().astype(np.float32)
    y = (table["stage"] != "W").to_numpy()
    ck = cole_kripke_score(table)
    out = {"cole-kripke": np.zeros(len(y), bool), "features": np.zeros(len(y), bool)}
    latency: dict[str, tuple[float, float]] = {}
    position = table.with_columns(i=pl.int_range(pl.len()).over("sid"), n=pl.len().over("sid"))["i", "n"].to_numpy()
    for train, test in GroupKFold(n_splits=folds).split(x, y, people):
        model = lgb.LGBMClassifier(n_estimators=300, num_leaves=31, learning_rate=0.05, random_state=seed, verbose=-1,
                                   n_jobs=len(os.sched_getaffinity(0)))
        model.fit(x[train], y[train])
        out["features"][test] = model.predict(x[test])
        accuracy = [np.mean((ck[train] * p < 1) == y[train]) for p in CK_GRID]
        out["cole-kripke"][test] = ck[test] * CK_GRID[int(np.argmax(accuracy))] < 1
        starts, tails = [], []
        for person in np.unique(people[train]):
            mine = people == person
            onset, end = truth_bounds(y[mine])
            if onset is not None:
                starts.append(onset)
                tails.append(mine.sum() - end)
        for person in np.unique(people[test]):
            latency[person] = (float(np.median(starts)), float(np.median(tails)))
    return table, out, latency


def score(table: pl.DataFrame, out: dict[str, np.ndarray], latency: dict) -> list[dict]:
    people = table["sid"].to_numpy()
    y = (table["stage"] != "W").to_numpy()
    rows = []
    for person in np.unique(people):
        mine = people == person
        n = int(mine.sum())
        t_on, t_end = truth_bounds(y[mine])
        if t_on is None:
            continue
        start, tail = latency[person]
        candidates = {"latency": (round(start), n - round(tail), None)}
        for method, guess in out.items():
            onset, end = bounds(guess[mine])
            candidates[method] = (onset, end, guess[mine])
        for method, (onset, end, guess) in candidates.items():
            row = dict(person=person, method=method, epochs=n, found=onset is not None,
                       onset_err_min=None if onset is None else abs(onset - t_on) * EPOCH_MIN,
                       wake_err_min=None if end is None else abs(end - t_end) * EPOCH_MIN,
                       tst_err_min=None if guess is None else (int(guess.sum()) - int(y[mine].sum())) * EPOCH_MIN,
                       kappa=None if guess is None else kappa(y[mine], guess))
            rows.append(row)
    return rows


def summarise(scores: pl.DataFrame, draws: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for (method,), part in sorted(scores.group_by("method"), key=lambda g: g[0]):
        row = dict(method=method, people=part.height, found=int(part["found"].sum()))
        for metric in ("onset_err_min", "wake_err_min", "tst_err_min", "kappa"):
            values = part[metric].drop_nulls().to_numpy().astype(float)
            if values.size == 0:
                continue
            boot = values[rng.integers(0, values.size, (draws, values.size))].mean(1)
            row.update({metric: float(values.mean()), f"{metric}_lo": float(np.percentile(boot, 2.5)),
                        f"{metric}_hi": float(np.percentile(boot, 97.5))})
            if metric.endswith("_err_min") and metric != "tst_err_min":
                row[metric.replace("_err_min", "_median_min")] = float(np.median(values))
        rows.append(row)
    return pl.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--epochs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--draws", type=int, default=5000)
    args = parser.parse_args()
    epochs = pl.read_parquet(args.epochs)
    missing = [c for c in ("sid", "epoch", "stage", *FEATURES) if c not in epochs.columns]
    if missing:
        sys.exit(f"{args.epochs}: no column {', '.join(missing)}; refusing")
    table, out, latency = guesses(epochs, args.folds, args.seed)
    scores = pl.DataFrame(score(table, out, latency))
    args.out.mkdir(parents=True, exist_ok=True)
    scores.write_csv(args.out / "scores.csv")
    summary = summarise(scores, args.draws, args.seed)
    summary.write_csv(args.out / "summary.csv")
    (args.out / "run.json").write_text(json.dumps(dict(epochs=args.epochs.name, folds=args.folds, seed=args.seed,
                                                       draws=args.draws, run_epochs=RUN), indent=2) + "\n")
    with pl.Config(tbl_rows=50, tbl_cols=30, tbl_width_chars=300, float_precision=1):
        print(summary)


if __name__ == "__main__":
    main()
