# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "fastexcel", "numpy>=2.0", "scikit-learn>=1.10"]
# ///
"""How many weighed plates from a new kitchen it takes to fix a food model's gram scale (RM13).

The owner asked on 2026-12-23 whether a model should correct mass estimation, after our models did badly on real
meals. A correction that reads only the same photo cannot help, because it is fitted on what the first model
already saw. What it can fix is the scale: a head trained on one kitchen reads another kitchen's plates as the
wrong size by roughly a constant factor, not at random, so a few weighed plates from the new kitchen should
recover most of the loss. `food_heads_lodo.py` already reports that factor; this measures what fixing it buys.

One dataset is left out, heads are trained on the others, and then N plates of the left-out dataset are revealed
with their true weights. Four corrections are fitted on those N plates alone and scored on the rest of the
dataset, which the correction never saw:

  none      the head as it stands, the number we ship today;
  scale     one factor, the median of truth over prediction, so a model reading every plate 30 % light is fixed;
  affine    a factor and an offset, fitted by least squares;
  refit     a fresh ridge head on the N plates alone, which needs far more of them to pay off;
  no photo  the mean of the N revealed plates, repeated for every later plate, reading no photo at all.

"no photo" is the baseline that decides whether the camera earns its place (glucowatch/gluco-astra, 2026-12-23).
Somebody who weighs five meals can simply assume their next meal is like those five. A corrected model has to beat
that, not merely beat guessing the whole set's mean, which is a baseline nobody could compute without already
knowing every plate to come.

**What the person has to supply.** Each correction is fitted on the true value of the target on the N plates. For
mass that is a kitchen scale, which anybody has. For carbs it is not: no scale weighs carbohydrate, so a carbs run
here is an upper bound on what correcting could ever buy, not a thing a user could do.

N runs over --sizes, each drawn --draws times at random, and the result is the median over draws with the 10th and
90th percentiles, because which N plates you happen to weigh matters when N is small. Guessing the left-out
dataset's own mean is reported as the floor any correction must beat.

    uv run --script scripts/food_calibration_curve.py --food FOOD_DIR --emb EMB.parquet --out DIR [--target mass]

Writes `curve.csv` (one row per left-out dataset, target, way and N), `scales.csv` (the fitted factor per draw)
and `manifest.json`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from food_encoder_heads import TARGETS, fit_ridge, labels  # noqa: E402

SIZES = (0, 5, 10, 20, 50, 100)
WAYS = ("none", "scale", "affine", "refit", "no photo")
MIN_EVAL = 30  # a left-out dataset must keep at least this many plates to score on after N are revealed


def dataset_of(s: str) -> str:
    return s.split("_")[0]


def correct(way: str, cal_x: np.ndarray, cal_pred: np.ndarray, cal_truth: np.ndarray,
            ev_x: np.ndarray, ev_pred: np.ndarray) -> np.ndarray | None:
    """The corrected prediction for the evaluation plates, or None where this way cannot be fitted."""
    if way == "none":
        return ev_pred
    if len(cal_truth) == 0:
        return None
    if way == "scale":
        usable = cal_pred > 1e-6
        if not usable.any():
            return None
        return ev_pred * float(np.median(cal_truth[usable] / cal_pred[usable]))
    if way == "affine":
        if len(cal_truth) < 2 or np.ptp(cal_pred) < 1e-9:
            return None
        a, b = np.polyfit(cal_pred, cal_truth, 1)
        return a * ev_pred + b
    if way == "no photo":
        # the plates the person weighed are all they know; assume the next plate is like those
        return np.full(len(ev_pred), float(cal_truth.mean()))
    if way == "refit":
        from sklearn.linear_model import Ridge
        if len(cal_truth) < 5:
            return None
        return Ridge(alpha=1e3).fit(cal_x, cal_truth).predict(ev_x)
    raise ValueError(way)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--food", type=Path, required=True)
    ap.add_argument("--emb", type=Path, required=True, help="an embeddings.parquet")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target", default="mass", choices=TARGETS)
    ap.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    emb = pl.read_parquet(args.emb)
    lab = labels(args.food, emb)
    x_all = emb.select(pl.selectors.starts_with("emb_")).to_numpy().astype(np.float64)
    target = args.target
    has = lab[target].is_not_null().to_numpy()
    ds = np.array([dataset_of(s) for s in lab["set"].to_list()])
    groups = lab["group"].to_numpy()
    datasets = sorted({d for d in ds[has]})
    if len(datasets) < 2:
        print(f"only {len(datasets)} dataset carries {target}: nothing to leave out", file=sys.stderr)
        return 3

    rows, scale_rows = [], []
    for left in datasets:
        tr = has & (ds != left)
        ev_all = has & (ds == left)
        if tr.sum() == 0 or ev_all.sum() < MIN_EVAL:
            print(f"{left}: {int(ev_all.sum())} plates with {target}, under {MIN_EVAL}: skipped", file=sys.stderr)
            continue
        y_tr = lab[target].to_numpy()[tr]
        head, alpha = fit_ridge(x_all[tr], y_tr, groups[tr])

        # one row per dish of the left-out dataset: a dish shot from several views is scored once, on the mean
        gl = groups[ev_all]
        yl = lab[target].to_numpy()[ev_all]
        xl = x_all[ev_all]
        pl_pred = head.predict(xl)
        dishes = sorted(set(gl.tolist()))
        idx = {g: np.flatnonzero(gl == g) for g in dishes}
        pred = np.array([pl_pred[idx[g]].mean() for g in dishes])
        truth = np.array([yl[idx[g]][0] for g in dishes])
        x_dish = np.stack([xl[idx[g]].mean(axis=0) for g in dishes])

        own_mean = float(truth.mean())
        rows.append({"left_out": left, "target": target, "way": "its own mean", "n_weighed": 0,
                     "mae": float(np.abs(own_mean - truth).mean()), "lo": None, "hi": None,
                     "dishes_scored": len(dishes), "draws": 1})
        rows.append({"left_out": left, "target": target, "way": "the training sets' mean", "n_weighed": 0,
                     "mae": float(np.abs(y_tr.mean() - truth).mean()), "lo": None, "hi": None,
                     "dishes_scored": len(dishes), "draws": 1})

        rng = np.random.default_rng(args.seed)
        for n in args.sizes:
            if n and len(dishes) - n < MIN_EVAL:
                continue
            got: dict[str, list[float]] = {w: [] for w in WAYS}
            draws = 1 if n == 0 else args.draws
            for d in range(draws):
                if n == 0:
                    cal = np.zeros(len(dishes), bool)
                else:
                    cal = np.zeros(len(dishes), bool)
                    cal[rng.choice(len(dishes), n, replace=False)] = True
                ev = ~cal
                for w in WAYS:
                    out = correct(w, x_dish[cal], pred[cal], truth[cal], x_dish[ev], pred[ev])
                    if out is None:
                        continue
                    got[w].append(float(np.abs(out - truth[ev]).mean()))
                    if w == "scale" and n:
                        usable = pred[cal] > 1e-6
                        if usable.any():
                            scale_rows.append({"left_out": left, "target": target, "n_weighed": n, "draw": d,
                                               "factor": float(np.median(truth[cal][usable] / pred[cal][usable]))})
            for w in WAYS:
                if not got[w]:
                    continue
                v = np.array(got[w])
                rows.append({"left_out": left, "target": target, "way": w, "n_weighed": n,
                             "mae": float(np.median(v)),
                             "lo": float(np.percentile(v, 10)), "hi": float(np.percentile(v, 90)),
                             "dishes_scored": len(dishes) - n, "draws": len(v)})
        print(f"{left}: {len(dishes)} dishes, ridge alpha {alpha}", file=sys.stderr)

    if not rows:
        print("no dataset had enough plates to leave out", file=sys.stderr)
        return 3
    args.out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(args.out / "curve.csv")
    pl.DataFrame(scale_rows if scale_rows else [{"left_out": "", "target": "", "n_weighed": 0, "draw": 0,
                                                 "factor": 0.0}]).write_csv(args.out / "scales.csv")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            cwd=Path(__file__).parent).stdout.strip()
    (args.out / "manifest.json").write_text(json.dumps(
        {"emb": str(args.emb), "food": str(args.food), "target": target, "sizes": args.sizes,
         "draws": args.draws, "seed": args.seed, "datasets": datasets,
         "code": f"scripts/food_calibration_curve.py at {commit}"}, indent=1) + "\n")
    out = pl.DataFrame(rows)
    print(out.filter(pl.col("way").is_in(["none", "scale", "affine", "no photo", "its own mean"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
