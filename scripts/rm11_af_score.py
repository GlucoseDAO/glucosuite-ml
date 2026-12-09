# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0", "lightgbm>=4.5", "scikit-learn>=1.5"]
# ///
"""Atrial fibrillation from a watch's PPG by beat irregularity, scored by subject on PulseWatch (RM11).

    uv run --script scripts/rm11_af_score.py --features FEATURES.parquet --out OUT_DIR [--folds 5] [--seed 0]

FEATURES is what the builder's beat finder wrote: one row per 30 s segment, subject, label (0 normal, 1 AF,
2 PAC/PVC), and the beat features (beats, usable_share, mean_rr_ms, rmssd_ms, nrmssd, cv, pnn50, tpr, shannon),
null where no beats were usable. The task is AF against everything else (normal and PAC/PVC together).

- `majority`: never AF (AUROC 0.5 by definition, sensitivity 0);
- `nrmssd`, `shannon`, `tpr`: one feature's value as the score, nothing fitted;
- `features`: LightGBM on all the features, fitted on the training subjects. Settings fixed here before scoring:
  300 trees, 31 leaves, learning rate 0.05, seed.

Folds are StratifiedGroupKFold by subject: AF sits in a few subjects, nearly all of whose segments are AF, so a
split by segment would score subjects the model has seen. A segment with no usable beats has no answer: its share
is reported per class (`coverage`), and the scores are read on the answered segments. Each method's threshold for
sensitivity and specificity is the one that maximises Youden's J on the training subjects of each fold. Intervals:
95 % bootstrap over subjects (the segments of a drawn subject go together). Written to OUT_DIR: `summary.csv`,
`run.json`. Only aggregates leave the cluster.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

FEATURES = ("beats", "usable_share", "mean_rr_ms", "rmssd_ms", "nrmssd", "cv", "pnn50", "tpr", "shannon")
SINGLE = ("nrmssd", "shannon", "tpr")


def auroc(truth: np.ndarray, score: np.ndarray) -> float:
    """The probability a positive outscores a negative, ties counted half (Mann-Whitney)."""
    positive, negative = truth == 1, truth == 0
    if not positive.any() or not negative.any():
        return float("nan")
    values, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])
    ranks = (first + (counts - 1) / 2 + 1)[inverse]
    n_pos, n_neg = positive.sum(), negative.sum()
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def youden_threshold(truth: np.ndarray, score: np.ndarray) -> float:
    """The cut (score >= cut is AF) that maximises sensitivity + specificity - 1."""
    cuts = np.unique(np.quantile(score, np.linspace(0, 1, 201)))
    positive, negative = truth == 1, truth == 0
    best, best_j = cuts[0], -np.inf
    for cut in cuts:
        flag = score >= cut
        j = flag[positive].mean() + (~flag[negative]).mean() - 1
        if j > best_j:
            best, best_j = cut, j
    return float(best)


def out_of_fold(table: pl.DataFrame, folds: int, seed: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per method: each answered segment's score and AF call, from a model or cut fitted without its subject."""
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedGroupKFold

    y = (table["label"] == 1).to_numpy().astype(int)
    groups = table["subject"].to_numpy()
    x = table.select(FEATURES).to_numpy().astype(np.float32)
    raw = {name: table[name].to_numpy().astype(float) for name in SINGLE}
    out = {m: (np.full(len(y), np.nan), np.zeros(len(y), dtype=bool)) for m in ("majority", *SINGLE, "features")}
    for train, test in StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed).split(x, y, groups):
        out["majority"][0][test] = 0.0
        for name in SINGLE:
            cut = youden_threshold(y[train], raw[name][train])
            out[name][0][test] = raw[name][test]
            out[name][1][test] = raw[name][test] >= cut
        model = lgb.LGBMClassifier(n_estimators=300, num_leaves=31, learning_rate=0.05, random_state=seed, verbose=-1,
                                   n_jobs=len(os.sched_getaffinity(0)))
        model.fit(x[train], y[train])
        fitted = model.predict_proba(x[train])[:, 1]
        cut = youden_threshold(y[train], fitted)
        score = model.predict_proba(x[test])[:, 1]
        out["features"][0][test] = score
        out["features"][1][test] = score >= cut
    return out


def summarise(table: pl.DataFrame, calls: dict, draws: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    y = (table["label"] == 1).to_numpy().astype(int)
    subjects = table["subject"].to_numpy()
    names = np.unique(subjects)
    index = {name: np.flatnonzero(subjects == name) for name in names}
    picks = rng.integers(0, len(names), (draws, len(names)))
    rows = []
    for method, (score, flag) in calls.items():
        def measures(where):
            return (auroc(y[where], score[where]), flag[where][y[where] == 1].mean(), (~flag[where])[y[where] == 0].mean())
        point = measures(np.arange(len(y)))
        boot = np.array([measures(np.concatenate([index[names[i]] for i in draw])) for draw in picks])
        row = dict(method=method, segments=len(y), subjects=len(names), af_segments=int(y.sum()),
                   af_subjects=int(len({s for s, v in zip(subjects, y) if v})))
        for k, name in enumerate(("auroc", "sensitivity", "specificity")):
            row.update({name: float(point[k]), f"{name}_lo": float(np.nanpercentile(boot[:, k], 2.5)),
                        f"{name}_hi": float(np.nanpercentile(boot[:, k], 97.5))})
        pac = table["label"].to_numpy() == 2
        row["pac_called_af"] = float(flag[pac].mean()) if pac.any() else None  # no PAC/PVC: unknown
        rows.append(row)
    return pl.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()
    every = pl.read_parquet(args.features)
    coverage = (every.group_by("label").agg(pl.len().alias("segments"),
                                            pl.col("nrmssd").is_not_null().mean().alias("coverage")).sort("label"))
    table = every.drop_nulls(list(FEATURES))
    summary = summarise(table, out_of_fold(table, args.folds, args.seed), args.draws, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    summary.write_csv(args.out / "summary.csv")
    coverage.write_csv(args.out / "coverage.csv")
    (args.out / "run.json").write_text(json.dumps(dict(features=args.features.name, folds=args.folds, seed=args.seed,
                                                       draws=args.draws, answered=table.height, all=every.height),
                                                  indent=2) + "\n")
    with pl.Config(tbl_rows=20, tbl_cols=30, tbl_width_chars=250, float_precision=3):
        print(coverage)
        print(summary)


if __name__ == "__main__":
    main()
