# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0", "lightgbm>=4.5", "scikit-learn>=1.5"]
# ///
"""Sleep stages from the wrist on DREAMT's epochs: the controls and a plain feature model, scored by person (RM10).

    uv run --script scripts/rm10_sleep_score.py --epochs EPOCHS.parquet --out OUT_DIR [--folds 5] [--seed 0]

EPOCHS is what `build_dreamt_epochs.py` wrote (sid, epoch, stage W/N1/N2/N3/R, wrist features per 30 s epoch).
Three tasks: `2` sleep against wake, `3` wake / NREM / REM, `4` wake / light (N1, N2) / deep (N3) / REM.

- `majority`: the training people's commonest class, every epoch;
- `cole-kripke`: the Cole-Kripke rule on per-minute movement counts (the two epochs of a minute summed; weights
  404, 598, 326, 441, 1408, 508, 350 over minutes -4..+2; sleep where the weighted sum times P is under 1). The
  counts are not the original device's, so P is chosen on the training people of each fold (a grid of 41 values,
  log-spaced) for the best sleep/wake accuracy. Task 2 only: the rule knows no stages;
- `features`: LightGBM on the epoch's features (enmo, acc_sd, acc_counts, hr, hr_sd, eda, temp), their centred
  rolling means over 5 and 21 epochs, each feature's deviation from the person's own night median, and the
  hours since lights out. Offline staging, as a sleep report is: the rolling windows see the epochs after.
  Fixed settings, written here before any scoring: 300 trees, 31 leaves, learning rate 0.05, seed.

Every method is fitted on the same folds, grouped by person (GroupKFold), so no person is in their own training
data. Per person: accuracy, Cohen's kappa, macro F1; reported as the mean over people with a 95 % bootstrap
interval over people. Written to OUT_DIR: `scores.csv` (person, task, method, metrics), `summary.csv`,
`run.json`. Only aggregates leave the cluster: DREAMT's licence forbids sharing the records.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

FEATURES = ("enmo", "acc_sd", "acc_counts", "hr", "hr_sd", "eda", "temp")
TASKS = {
    "2": {"W": "wake", "N1": "sleep", "N2": "sleep", "N3": "sleep", "R": "sleep"},
    "3": {"W": "wake", "N1": "nrem", "N2": "nrem", "N3": "nrem", "R": "rem"},
    "4": {"W": "wake", "N1": "light", "N2": "light", "N3": "deep", "R": "rem"},
}
CK_WEIGHTS = np.array([404, 598, 326, 441, 1408, 508, 350], dtype=float)  # minutes -4 .. +2
CK_GRID = np.logspace(-7, -1, 41)


def features(epochs: pl.DataFrame) -> pl.DataFrame:
    """The feature table, one row per epoch, in the input's order (sorted by sid, epoch)."""
    frame = epochs.sort("sid", "epoch")
    extra = []
    for name in FEATURES:
        for width in (5, 21):
            extra.append(pl.col(name).rolling_mean(width, center=True, min_samples=1).over("sid").alias(f"{name}_m{width}"))
        extra.append((pl.col(name) - pl.col(name).median().over("sid")).alias(f"{name}_dev"))
    return frame.with_columns(extra)


def cole_kripke_score(epochs: pl.DataFrame) -> np.ndarray:
    """The rule's weighted sum before the scale P, per epoch (the two epochs of a minute share their minute's)."""
    out = np.full(epochs.height, np.nan)
    start = 0
    for (_, ), person in epochs.group_by("sid", maintain_order=True):
        counts = np.nan_to_num(person["acc_counts"].to_numpy(), nan=0.0)
        minute = (person["epoch"].to_numpy() - person["epoch"].to_numpy()[0]) // 2
        per_minute = np.bincount(minute, weights=counts)
        padded = np.concatenate([np.zeros(4), per_minute, np.zeros(2)])
        summed = np.array([padded[m:m + 7] @ CK_WEIGHTS for m in range(len(per_minute))])
        out[start:start + person.height] = summed[minute]
        start += person.height
    return out


def kappa(truth: np.ndarray, guess: np.ndarray) -> float:
    labels = np.union1d(truth, guess)
    observed = np.mean(truth == guess)
    expected = sum(np.mean(truth == label) * np.mean(guess == label) for label in labels)
    return float((observed - expected) / (1 - expected)) if expected < 1 else 0.0


def macro_f1(truth: np.ndarray, guess: np.ndarray, labels: list[str]) -> float:
    scores = []
    for label in labels:
        hit = np.sum((truth == label) & (guess == label))
        positive, predicted = np.sum(truth == label), np.sum(guess == label)
        if positive == 0:
            continue
        scores.append(2 * hit / (positive + predicted) if positive + predicted else 0.0)
    return float(np.mean(scores))


def run(epochs: pl.DataFrame, folds: int, seed: int) -> pl.DataFrame:
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold

    table = features(epochs)
    people = table["sid"].to_numpy()
    columns = [c for c in table.columns if c in FEATURES or c.endswith(("_m5", "_m21", "_dev"))] + ["hours"]
    x = table.select(columns).to_numpy().astype(np.float32)
    ck = cole_kripke_score(table)
    guesses: dict[tuple[str, str], np.ndarray] = {}
    for task, mapping in TASKS.items():
        y = table["stage"].replace_strict(mapping).to_numpy()
        labels = sorted(set(mapping.values()))
        for method in ("majority", "features") + (("cole-kripke",) if task == "2" else ()):
            guesses[(task, method)] = np.empty(len(y), dtype=object)
        for train, test in GroupKFold(n_splits=folds).split(x, y, people):
            values, counts = np.unique(y[train], return_counts=True)
            guesses[(task, "majority")][test] = values[np.argmax(counts)]
            model = lgb.LGBMClassifier(n_estimators=300, num_leaves=31, learning_rate=0.05, random_state=seed, verbose=-1,
                                   n_jobs=len(os.sched_getaffinity(0)))
            model.fit(x[train], y[train])
            guesses[(task, "features")][test] = model.predict(x[test])
            if task == "2":
                accuracy = [np.mean(np.where(ck[train] * p < 1, "sleep", "wake") == y[train]) for p in CK_GRID]
                p = CK_GRID[int(np.argmax(accuracy))]
                guesses[(task, "cole-kripke")][test] = np.where(ck[test] * p < 1, "sleep", "wake")
        for method in [m for t, m in guesses if t == task]:
            guess = guesses[(task, method)]
            for person in np.unique(people):
                mine = people == person
                yield_row = dict(person=person, task=task, method=method, epochs=int(mine.sum()),
                                 accuracy=float(np.mean(y[mine] == guess[mine])), kappa=kappa(y[mine], guess[mine]),
                                 macro_f1=macro_f1(y[mine], guess[mine], labels))
                yield yield_row


def summarise(scores: pl.DataFrame, draws: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for (task, method), part in sorted(scores.group_by("task", "method"), key=lambda g: g[0]):
        row = dict(task=task, method=method, people=part.height)
        picks = rng.integers(0, part.height, (draws, part.height))
        for metric in ("accuracy", "kappa", "macro_f1"):
            values = part[metric].to_numpy()
            boot = values[picks].mean(1)
            row.update({metric: float(values.mean()), f"{metric}_lo": float(np.percentile(boot, 2.5)),
                        f"{metric}_hi": float(np.percentile(boot, 97.5))})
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
    scores = pl.DataFrame(list(run(pl.read_parquet(args.epochs), args.folds, args.seed)))
    args.out.mkdir(parents=True, exist_ok=True)
    scores.write_csv(args.out / "scores.csv")
    summary = summarise(scores, args.draws, args.seed)
    summary.write_csv(args.out / "summary.csv")
    (args.out / "run.json").write_text(json.dumps(dict(epochs=args.epochs.name, folds=args.folds, seed=args.seed,
                                                       draws=args.draws, features=list(FEATURES)), indent=2) + "\n")
    with pl.Config(tbl_rows=50, tbl_cols=20, tbl_width_chars=250, float_precision=3):
        print(summary)


if __name__ == "__main__":
    main()
