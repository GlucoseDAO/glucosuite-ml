# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "polars>=1.20", "scikit-learn>=1.6", "torch>=2.9.1", "einops>=0.8",
#                 "kron-fm @ git+https://github.com/antonkulaga/kron-fm@2a72a358dd525bdbe70eb3f9127b7e773f312d69"]
# ///
"""Does a Fitbit's heart rate and steps improve a 30-minute glucose forecast on people never trained on? (HUPA-UCM;
the standby-pilot brief's question 3.)

    uv run --script scripts/standby_glucose_hr.py run --data STANDBY_DIR --out OUT [--models ...] [--folds 5] [--seeds 1]
    uv run --script scripts/standby_glucose_hr.py score --out OUT

Input: `standby_build.py hupa`'s 5-minute grid (STANDBY_DIR/hupa/*.parquet): raw sensor glucose only (the authors'
Preprocessed glucose and heart rate are linear interpolations and are never read), raw Fitbit heart rate and steps,
and the pump's basal, boluses and logged carbohydrates.

A forecast is made at every 5-minute step that holds a real glucose reading, with 24 hours of history before it,
and is scored only where a real reading lies 30 minutes later: interpolated values are never targets. The history
a model reads holds only what was observed up to that moment; a missing reading stays missing, with a flag.

People, not readings, are split: `--folds` folds of people (seeded); every person is scored by models that never
saw them. Models (`--models`, each with and without heart rate and steps where it has inputs to add):
- `last-value`: the last glucose reading carried forward (the control for every model);
- `gbm`: gradient boosting (scikit-learn) on glucose lags, insulin and carbohydrate sums, the clock, and, with
  `-hr`, heart-rate and step summaries of the last 15 min to 24 h;
- `gru`, `kronlstm`: a GRU or kron-fm's KronLSTM block over the 288 five-minute steps of the last 24 h, trained from
  scratch (never a MetaboNet-pretrained checkpoint: MetaboNet includes HUPA-UCM); with `--seeds` above 1 the
  seeds' forecasts are averaged.

`score` writes `scores.json` and prints: each model's 30-minute RMSE and MAE (mg/dL) over people, each held-out
person's RMSE, and the paired difference with heart rate and steps minus without, with a 95 % interval from 2,000
bootstrap resamples of people.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import standby_common as sc  # noqa: E402

STEP_MIN = 5
HORIZON = 6          # 30 minutes
HISTORY = 288        # 24 hours
G_CENTRE, G_SCALE = 140.0, 50.0
BASE_FEATURES = ["glucose", "glucose_given", "basal", "bolus", "carbs", "clock_sin", "clock_cos"]
HR_FEATURES = ["hr", "hr_given", "steps", "steps_given"]


def load_person(path: Path) -> dict:
    """One person's parquet -> arrays on a gap-free 5-minute grid (a missing step is NaN, never filled)."""
    d = pl.read_parquet(path).sort("time")
    full = pl.DataFrame({"time": pl.datetime_range(d["time"].min(), d["time"].max(), "5m", eager=True)})
    d = full.join(d, on="time", how="left")
    hours = (d["time"].dt.hour() + d["time"].dt.minute() / 60).to_numpy().astype(np.float32)
    return {"person": path.stem, "time": d["time"].to_numpy(),
            **{c: d[c].cast(pl.Float32).to_numpy() for c in ("glucose", "basal", "bolus", "carbs", "hr", "steps")},
            "hours": hours}


def origins(p: dict) -> np.ndarray:
    """Steps with a real reading now and a real reading 30 minutes later, after 24 h of history."""
    g = p["glucose"]
    i = np.arange(HISTORY, len(g) - HORIZON)
    return i[np.isfinite(g[i]) & np.isfinite(g[i + HORIZON])]


def step_features(p: dict, with_hr: bool) -> np.ndarray:
    """(T, F) inputs per 5-minute step, NaN-free: each value in its own units' scale, a flag where it can be missing."""
    g = p["glucose"]
    cols = [np.nan_to_num((g - G_CENTRE) / G_SCALE), np.isfinite(g).astype(np.float32),
            np.nan_to_num(p["basal"]), np.nan_to_num(p["bolus"]) / 5, np.nan_to_num(p["carbs"]) / 30,
            np.sin(2 * np.pi * p["hours"] / 24), np.cos(2 * np.pi * p["hours"] / 24)]
    if with_hr:
        hr, st = p["hr"], p["steps"]
        cols += [np.nan_to_num((hr - 75) / 15), np.isfinite(hr).astype(np.float32),
                 np.nan_to_num(np.log1p(np.maximum(st, 0))) / 3, np.isfinite(st).astype(np.float32)]
    return np.stack(cols, 1).astype(np.float32)


def _last_real(x: np.ndarray, idx: np.ndarray, back: int, tol: int = 1) -> np.ndarray:
    """The reading `back` steps before each index, or the nearest one within `tol` steps; NaN if none."""
    out = np.full(len(idx), np.nan, np.float32)
    for off in [0] + [s for t in range(1, tol + 1) for s in (t, -t)]:
        j = idx - back + off
        ok = (j >= 0) & (j <= idx) & np.isnan(out)
        out[ok] = x[j[ok]]
    return out


def _window_sum(x: np.ndarray, idx: np.ndarray, n: int) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x))])
    return (c[idx + 1] - c[np.maximum(idx + 1 - n, 0)]).astype(np.float32)


def _window_mean(x: np.ndarray, idx: np.ndarray, n: int) -> np.ndarray:
    v = np.nan_to_num(x)
    k = np.isfinite(x).astype(np.float64)
    cv, ck = np.concatenate([[0.0], np.cumsum(v)]), np.concatenate([[0.0], np.cumsum(k)])
    lo = np.maximum(idx + 1 - n, 0)
    cnt = ck[idx + 1] - ck[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, (cv[idx + 1] - cv[lo]) / cnt, np.nan).astype(np.float32)


def tabular_features(p: dict, idx: np.ndarray, with_hr: bool) -> np.ndarray:
    g = p["glucose"]
    now = g[idx]
    cols = [now]
    for back in (3, 6, 9, 12, 18, 24):
        cols.append(now - _last_real(g, idx, back))
    for n in (12, 24, 48):
        cols += [_window_sum(p["bolus"], idx, n), _window_sum(p["carbs"], idx, n)]
    cols += [np.nan_to_num(p["basal"][idx]), np.sin(2 * np.pi * p["hours"][idx] / 24),
             np.cos(2 * np.pi * p["hours"][idx] / 24)]
    if with_hr:
        hr, st = p["hr"], p["steps"]
        h3, h12, h288 = _window_mean(hr, idx, 3), _window_mean(hr, idx, 12), _window_mean(hr, idx, 288)
        h12_before = _window_mean(hr, np.maximum(idx - 12, 0), 12)
        cols += [h3, h12, h12 - h12_before, h3 - h288, _window_sum(st, idx, 3), _window_sum(st, idx, 12),
                 _window_sum(st, idx, 36), _window_mean(np.isfinite(hr).astype(np.float32), idx, 12)]
    return np.stack(cols, 1).astype(np.float32)


def run_gbm(people: dict, folds: dict, with_hr: bool, seed: int) -> dict[str, np.ndarray]:
    from sklearn.ensemble import HistGradientBoostingRegressor
    preds = {}
    for f in sorted(set(folds.values())):
        train = [p for p in people if folds[p] != f]
        xs, ys, ws = [], [], []
        for p in train:
            idx = people[p]["origins"]
            xs.append(tabular_features(people[p], idx, with_hr))
            ys.append(people[p]["glucose"][idx + HORIZON] - people[p]["glucose"][idx])
            ws.append(np.full(len(idx), 1.0 / max(1, len(idx))))  # every person weighs the same
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                          early_stopping=True, random_state=seed)
        m.fit(np.concatenate(xs), np.concatenate(ys), sample_weight=np.concatenate(ws))
        for p in people:
            if folds[p] == f:
                idx = people[p]["origins"]
                preds[p] = people[p]["glucose"][idx] + m.predict(tabular_features(people[p], idx, with_hr))
    return preds


def run_sequence(kind: str, people: dict, folds: dict, with_hr: bool, seeds: int, steps: int, ckpt_dir: Path,
                 log, batch_size: int = 128) -> dict[str, np.ndarray]:
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats = {p: torch.from_numpy(step_features(people[p], with_hr)).to(dev) for p in people}
    gl = {p: people[p]["glucose"] for p in people}
    preds = {p: np.zeros(len(people[p]["origins"])) for p in people}
    offs = torch.arange(-HISTORY + 1, 1, device=dev)

    def windows(p, idx):
        return feats[p][torch.as_tensor(idx, device=dev)[:, None] + offs]

    for f in sorted(set(folds.values())):
        train = [p for p in people if folds[p] != f and len(people[p]["origins"])]
        test = [p for p in people if folds[p] == f]
        for s in range(seeds):
            torch.manual_seed(1000 * f + s)
            model = sc.sequence_net(kind, feats[train[0]].shape[1], 1, d_model=128, layers=2).to(dev)

            def batch(rng, train=train):
                who = rng.choice(len(train), batch_size)
                xs, ys = [], []
                for k in np.unique(who):
                    p = train[k]
                    idx = rng.choice(people[p]["origins"], int((who == k).sum()))
                    xs.append(windows(p, idx))
                    ys.append((gl[p][idx + HORIZON] - gl[p][idx]) / G_SCALE)
                return torch.cat(xs), torch.as_tensor(np.concatenate(ys), dtype=torch.float32, device=dev)

            def loss(out, y):
                return torch.nn.functional.huber_loss(out[:, 0], y, delta=0.5)

            ckpt = ckpt_dir / f"{kind}{'-hr' if with_hr else ''}-fold{f}-seed{s}.pt"
            sc.fit(model, batch, loss, steps, 1e-3, ckpt, seed=1000 * f + s, every=500, log=log)
            for p in test:
                idx = people[p]["origins"]
                if len(idx) == 0:
                    continue
                out = sc.predict(model, lambda j, p=p, idx=idx: (windows(p, idx[j]),), len(idx))[:, 0]
                preds[p] += (gl[p][idx] + out * G_SCALE) / seeds
    return preds


def cmd_run(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)
    files = sorted((Path(a.data) / "hupa").glob("HUPA*.parquet"))
    if not files:
        raise SystemExit(f"{a.data}/hupa: no HUPA*.parquet; run standby_build.py hupa first")
    people = {}
    for f in files:
        p = load_person(f)
        p["origins"] = origins(p)
        if len(p["origins"]) == 0:
            print(f"{p['person']}: no forecast origin (no raw glucose 30 min apart after 24 h): left out", flush=True)
            continue
        people[p["person"]] = p
    folds = sc.person_folds(list(people), a.folds, a.seed)
    sc.write_json(out / "folds.json", folds)
    log = lambda s: print(s, flush=True)  # noqa: E731
    for name in a.models.split(","):
        path = out / f"pred-{name}.parquet"
        if path.is_file():
            log(f"{name}: already scored, kept")
            continue
        base, with_hr = name.removesuffix("-hr"), name.endswith("-hr")
        log(f"== {name}")
        if base == "last-value":
            preds = {p: people[p]["glucose"][people[p]["origins"]] for p in people}
        elif base == "gbm":
            preds = run_gbm(people, folds, with_hr, a.seed)
        else:
            preds = run_sequence(base, people, folds, with_hr, a.seeds, a.steps, out / "checkpoints", log, a.batch)
        rows = []
        for p in people:
            idx = people[p]["origins"]
            rows.append(pl.DataFrame({"person": p, "time": people[p]["time"][idx],
                                      "glucose_now": people[p]["glucose"][idx],
                                      "truth": people[p]["glucose"][idx + HORIZON],
                                      "pred": np.asarray(preds[p], dtype=np.float64)}))
        pl.concat(rows).write_parquet(path)
    sc.write_json(out / "run.json", {"models": a.models, "folds": a.folds, "seeds": a.seeds, "steps": a.steps,
                                     "batch": a.batch,
                                     "people": len(people), "origins": {p: int(len(people[p]["origins"]))
                                                                        for p in people}})


def per_person(pred: pl.DataFrame) -> pl.DataFrame:
    return (pred.with_columns((pl.col("pred") - pl.col("truth")).alias("e"))
            .group_by("person").agg((pl.col("e") ** 2).mean().sqrt().alias("rmse"), pl.col("e").abs().mean()
                                    .alias("mae"), pl.len().alias("n")).sort("person"))


def score(out: Path, n_boot: int = 2000) -> dict:
    preds = {f.stem.removeprefix("pred-"): pl.read_parquet(f) for f in sorted(out.glob("pred-*.parquet"))}
    if "last-value" not in preds:
        raise SystemExit("the control, last-value, has not been run")
    pp = {m: per_person(d) for m, d in preds.items()}
    people = pp["last-value"]["person"].to_list()
    for m, d in pp.items():
        if d["person"].to_list() != people:
            raise SystemExit(f"{m}: scored on other people than the control")
    res = {"models": {}, "with_minus_without": {}, "per_person": {}, "origins": int(pp["last-value"]["n"].sum()),
           "people": len(people), "control": "last-value (the last glucose reading carried forward)"}
    lv = pp["last-value"]["rmse"].to_numpy()
    for m, d in pp.items():
        r = d["rmse"].to_numpy()
        res["models"][m] = {"rmse_mean_over_people": float(r.mean()), "mae_mean_over_people": float(d["mae"].mean()),
                            "minus_control": sc.bootstrap(len(people), lambda i, r=r: float((r[i] - lv[i]).mean()),
                                                          n_boot)}
        res["per_person"][m] = dict(zip(people, map(float, r)))
    for m in pp:
        if m.endswith("-hr") and m.removesuffix("-hr") in pp:
            a_, b_ = pp[m]["rmse"].to_numpy(), pp[m.removesuffix("-hr")]["rmse"].to_numpy()
            pt, lo, hi = sc.bootstrap(len(people), lambda i: float((a_[i] - b_[i]).mean()), n_boot)
            res["with_minus_without"][m.removesuffix("-hr")] = {"rmse_difference": [pt, lo, hi],
                                                                "verdict": sc.verdict(lo, hi),
                                                                "people_better": int((a_ < b_).sum())}
    res["n_by_person"] = dict(zip(people, map(int, pp["last-value"]["n"].to_list())))
    sc.write_json(out / "scores.json", res)
    return res


def cmd_score(a) -> None:
    res = score(Path(a.out))
    print(f"{res['people']} people, {res['origins']} forecasts scored on real readings; control: {res['control']}")
    for m, v in res["models"].items():
        pt, lo, hi = v["minus_control"]
        print(f"  {m:18s} RMSE {v['rmse_mean_over_people']:.1f}  MAE {v['mae_mean_over_people']:.1f}  "
              f"minus control {pt:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    for m, v in res["with_minus_without"].items():
        pt, lo, hi = v["rmse_difference"]
        print(f"  {m}: with minus without HR and steps {pt:+.2f} [{lo:+.2f}, {hi:+.2f}] mg/dL: {v['verdict']}; "
              f"better in {v['people_better']} of {res['people']} people")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--models", default="last-value,gbm,gbm-hr,gru,gru-hr,kronlstm,kronlstm-hr")
    r.add_argument("--folds", type=int, default=5)
    r.add_argument("--seeds", type=int, default=1)
    r.add_argument("--steps", type=int, default=2000)
    r.add_argument("--batch", type=int, default=128)
    r.add_argument("--seed", type=int, default=7)
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    a = p.parse_args()
    {"run": cmd_run, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
