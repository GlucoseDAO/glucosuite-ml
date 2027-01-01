# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "polars>=1.20", "scikit-learn>=1.6", "torch>=2.9.1", "einops>=0.8",
#                 "kron-fm @ git+https://github.com/antonkulaga/kron-fm@2a72a358dd525bdbe70eb3f9127b7e773f312d69",
#                 "transformers>=4.56,<5", "safetensors>=0.4"]
# ///
"""Next-hour pulse from a wrist band's minute heart rate, on people never trained on (the standby-pilot brief's
question 1), against the same hour on previous days.

    uv run --script scripts/standby_pulse_forecast.py run --data STANDBY_DIR --out OUT [--models ...]
    uv run --script scripts/standby_pulse_forecast.py score --out OUT

Input: `standby_build.py stanford`'s minutes. Training, validation and test people are drawn from Stanford Phase 2's
Fitbit wearers (70/10/20 % of people, seeded); Stanford Phase 1's people are a second test set from another study.
Each person's whole record is read.

At the start of every clock hour after a person's first 7 days, each method forecasts that hour's mean heart rate.
A forecast is scored only where the hour holds at least 30 minutes of heart rate (the truth); hours with less are
counted as gaps that prevent checking a forecast, never scored as zero or as distress.
Methods (`--models`):
- `same-hour` (the control the brief names): the mean of the same clock hour on the previous 7 days, over the
  days where that hour holds at least 30 minutes; unavailable when none does;
- `last-hour`: the mean of the last hour (at least 15 minutes of heart rate), unavailable otherwise;
- `gbm`: gradient boosting on the last three hours, the last 15 minutes, the same hour on each of the last 7 days,
  the week's level and low, steps, and the clock;
- `gru`, `kronlstm`: a GRU or kron-fm's KronLSTM block over the last 7 days in 5-minute steps (2,016 steps: heart
  rate relative to the week's mean, whether it was measured, steps, the clock), trained from scratch; each step's
  128 windows are taken in `--accum` parts of 32 so the KronLSTM backward fits one 11 GB card.
- `normwear2`: NormWear-2 (Apache 2.0, pinned Hub revision), zero-shot with its own forecaster over the last 7
  days of 5-minute heart rate and steps; not trained here.
Test forecasts are capped at `--cap` per person (a seeded sample), the same hours for every method.

`score` compares each method with the control on the hours where the control exists, per person first and then
averaged over people, with a 95 % interval from 2,000 bootstrap resamples of people, and counts the gaps.
"""
from __future__ import annotations

import argparse
import multiprocessing  # spawn: a forked polars process can deadlock on its thread pool
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import standby_common as sc  # noqa: E402

WIDTH = 5
PER_HOUR = 60 // WIDTH
WEEK = 7 * 24
WINDOW = WEEK * PER_HOUR  # 2,016 five-minute steps
MIN_TRUTH, MIN_LAST = 30, 15
NORMWEAR_STEP = 16   # NormWear-2 forecasts in rounds of one 16-sample patch; 12 five-minute steps fit in one


def load(path: Path) -> dict | None:
    b = sc.minute_bins(path, WIDTH)
    if b["start"] is None:
        return None
    start_minute = int((b["start"].astype("datetime64[m]").astype(np.int64)) % 60)
    off = ((60 - start_minute) % 60) // WIDTH          # first bin that starts a clock hour
    n_hours = (len(b["hr"]) - off) // PER_HOUR
    if n_hours <= WEEK + 1:
        return None
    sl = slice(off, off + n_hours * PER_HOUR)
    hr = b["hr"][sl].reshape(n_hours, PER_HOUR)
    mins = b["hr_minutes"][sl].reshape(n_hours, PER_HOUR).astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        hour_mean = np.nansum(hr * mins, 1) / mins.sum(1)
    st = b["steps"][sl].reshape(n_hours, PER_HOUR)
    hour0 = b["start"].astype("datetime64[h]") + np.timedelta64(1 if off else 0, "h")
    return {"hr": b["hr"][sl], "hr_minutes": b["hr_minutes"][sl].astype(np.float32), "steps": b["steps"][sl],
            "hours": b["hours"][sl], "hour_mean": hour_mean.astype(np.float32), "hour_minutes": mins.sum(1),
            "hour_steps": np.where(np.isnan(st).all(1), np.nan, np.nansum(st, 1)).astype(np.float32),
            "hour0": hour0, "n_hours": n_hours}


def hour_value(p: dict, h: np.ndarray, need: int) -> np.ndarray:
    ok = (h >= 0) & (p["hour_minutes"][np.maximum(h, 0)] >= need)
    return np.where(ok, p["hour_mean"][np.maximum(h, 0)], np.nan).astype(np.float32)


def same_hour(p: dict, h: np.ndarray) -> np.ndarray:
    v = np.stack([hour_value(p, h - 24 * k, MIN_TRUTH) for k in range(1, 8)], 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # an hour with no earlier day: NaN, said as unavailable
        return np.nanmean(v, 1)


def gaps(p: dict) -> dict:
    """Counts over every hour after the first week: why an hour could not be forecast or checked."""
    h = np.arange(WEEK, p["n_hours"])
    truth = p["hour_minutes"][h] >= MIN_TRUTH
    sh = np.isfinite(same_hour(p, h))
    last = np.isfinite(hour_value(p, h - 1, MIN_LAST))
    day = np.array([p["hour_minutes"][max(0, x - 24):x].sum() > 0 for x in h])
    return {"hours": int(len(h)), "no_truth": int((~truth).sum()), "scorable": int(truth.sum()),
            "scorable_without_same_hour": int((truth & ~sh).sum()),
            "scorable_without_last_hour": int((truth & ~last).sum()),
            "scorable_with_no_heart_rate_in_24h": int((truth & ~day).sum())}


def eligible(p: dict) -> np.ndarray:
    h = np.arange(WEEK, p["n_hours"])
    return h[p["hour_minutes"][h] >= MIN_TRUTH]


def gbm_features(p: dict, h: np.ndarray) -> np.ndarray:
    cols = [hour_value(p, h - k, MIN_LAST) for k in (1, 2, 3)]
    b = h * PER_HOUR
    last15 = np.stack([p["hr"][b - k] for k in (1, 2, 3)], 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cols.append(np.nanmean(last15, 1))
        days = np.stack([hour_value(p, h - 24 * k, MIN_TRUTH) for k in range(1, 8)], 1)
        cols += list(days.T) + [np.nanmean(days, 1)]
        week = np.stack([hour_value(p, h - k, MIN_TRUTH) for k in range(1, WEEK + 1)], 1)
        cols += [np.nanmean(week, 1), np.nanpercentile(week, 10, axis=1)]
    cols += [p["hour_steps"][h - 1], np.nansum(np.stack([p["steps"][b - k] for k in (1, 2, 3)], 1), 1),
             p["hour_steps"][h - 24], p["hour_minutes"][h - 1]]
    hod = ((p["hour0"] + h.astype("timedelta64[h]")).astype(np.int64) % 24).astype(np.float32)
    dow = (((p["hour0"] + h.astype("timedelta64[h]")).astype("datetime64[D]").astype(np.int64) + 3) % 7).astype(np.float32)
    cols += [np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24), np.sin(2 * np.pi * dow / 7),
             np.cos(2 * np.pi * dow / 7)]
    return np.stack(cols, 1).astype(np.float32)


def step_features(p: dict) -> np.ndarray:
    hr = p["hr"]
    return np.stack([np.nan_to_num(hr), np.isfinite(hr).astype(np.float32), p["hr_minutes"] / 5,
                     np.nan_to_num(np.log1p(np.maximum(p["steps"], 0))) / 3, np.isfinite(p["steps"]).astype(np.float32),
                     np.sin(2 * np.pi * p["hours"] / 24), np.cos(2 * np.pi * p["hours"] / 24)], 1).astype(np.float32)


def load_all(data: Path, workers: int) -> dict:
    people = pl.read_parquet(data / "people.parquet")
    sel = people.filter(((pl.col("set") == "stanford-phase2") & (pl.col("device") == "Fitbit"))
                        | (pl.col("set") == "stanford-phase1"))
    paths = [data / "minutes" / s / f"{p}.parquet" for s, p in sel.select("set", "person").iter_rows()]
    keys = [f"{s}/{p}" for s, p in sel.select("set", "person").iter_rows()]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        loaded = list(ex.map(load, paths, chunksize=4))
    return {k: v for k, v in zip(keys, loaded) if v is not None}


def cmd_run(a) -> None:
    out = Path(a.out)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    log = lambda s: print(s, flush=True)  # noqa: E731
    people = load_all(Path(a.data), a.workers or len(os.sched_getaffinity(0)))
    p2 = [k for k in people if k.startswith("stanford-phase2/")]
    split = sc.person_split(p2, a.seed)
    split.update({k: "test-phase1" for k in people if k.startswith("stanford-phase1/")})
    rng = np.random.default_rng(a.seed)
    test_hours = {}
    for k in sorted(people):
        if split[k].startswith("test"):
            h = eligible(people[k])
            test_hours[k] = np.sort(rng.choice(h, min(a.cap, len(h)), replace=False)) if len(h) else h
    sc.write_json(out / "split.json", split)
    sc.write_json(out / "gaps.json", {k: gaps(people[k]) for k in sorted(test_hours)})
    log(f"{len(people)} people: " + ", ".join(f"{s} {sum(v == s for v in split.values())}"
                                               for s in ("train", "val", "test", "test-phase1")))
    train = [k for k in people if split[k] == "train" and len(eligible(people[k]))]
    truth = {k: people[k]["hour_mean"][h] for k, h in test_hours.items()}
    for name in a.models.split(","):
        path = out / f"pred-{name}.parquet"
        if path.is_file():
            log(f"{name}: kept")
            continue
        log(f"== {name}")
        if name == "same-hour":
            preds = {k: same_hour(people[k], h) for k, h in test_hours.items()}
        elif name == "last-hour":
            preds = {k: hour_value(people[k], h - 1, MIN_LAST) for k, h in test_hours.items()}
        elif name == "gbm":
            from sklearn.ensemble import HistGradientBoostingRegressor
            xs, ys, ws = [], [], []
            for k in train:
                h = eligible(people[k])
                h = rng.choice(h, min(len(h), 2000), replace=False)
                xs.append(gbm_features(people[k], h))
                ys.append(people[k]["hour_mean"][h])
                ws.append(np.full(len(h), 1.0 / len(h)))
            m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=500, learning_rate=0.05,
                                              max_leaf_nodes=63, early_stopping=True, random_state=a.seed)
            m.fit(np.concatenate(xs), np.concatenate(ys), sample_weight=np.concatenate(ws))
            preds = {k: m.predict(gbm_features(people[k], h)) if len(h) else np.zeros(0)
                     for k, h in test_hours.items()}
        elif name == "normwear2":
            preds = run_normwear(people, test_hours, log)
        else:
            preds = run_sequence(name, people, train, test_hours, a, out / "checkpoints", log)
        pl.concat([pl.DataFrame({"key": k, "hour": (people[k]["hour0"] + h.astype("timedelta64[h]")).astype("datetime64[us]"),
                                 "truth": truth[k].astype(np.float64), "pred": np.asarray(preds[k], np.float64)})
                   for k, h in test_hours.items() if len(h)]).write_parquet(path)


def run_sequence(kind, people, train, test_hours, a, ckpt_dir, log) -> dict:
    import torch
    dev = torch.device("cuda")
    feats = {k: torch.from_numpy(step_features(people[k])) for k in people}
    offs = torch.arange(-WINDOW, 0)

    def windows(k, h):
        x = feats[k][torch.as_tensor(h * PER_HOUR)[:, None] + offs].to(dev, non_blocking=True)
        hr, given = x[..., 0], x[..., 1]
        n = given.sum(1).clamp(min=1)
        mu = torch.where(given.sum(1) > 0, (hr * given).sum(1) / n, torch.full_like(n, 75.0))
        x = x.clone()
        x[..., 0] = torch.where(given > 0, (hr - mu[:, None]) / 15, torch.zeros_like(hr))
        return x, mu

    elig = {k: eligible(people[k]) for k in train}
    torch.manual_seed(a.seed)
    model = sc.sequence_net(kind, 7, 1, d_model=128, layers=2).to(dev)

    def batch(rng):
        who = rng.choice(len(train), a.batch // a.accum)
        xs, mus, ys = [], [], []
        for j in np.unique(who):
            k = train[j]
            h = rng.choice(elig[k], int((who == j).sum()))
            x, mu = windows(k, h)
            xs.append(x)
            mus.append(mu)
            ys.append(torch.as_tensor(people[k]["hour_mean"][h], device=dev))
        x, mu, y = torch.cat(xs), torch.cat(mus), torch.cat(ys)
        return x, (y - mu) / 15

    def loss(o, y):
        return (o[:, 0] - y).abs().mean()

    sc.fit(model, batch, loss, a.steps, a.lr, ckpt_dir / f"{kind}.pt", seed=a.seed, every=500, log=log,
           accum=a.accum)
    preds = {}
    for k, h in test_hours.items():
        if not len(h):
            preds[k] = np.zeros(0)
            continue
        mus = windows(k, h)[1].cpu().numpy()
        o = sc.predict(model, lambda j, k=k, h=h: (windows(k, h[j])[0],), len(h), batch=64)[:, 0]
        preds[k] = mus + 15 * o
    return preds


def run_normwear(people: dict, test_hours: dict, log) -> dict:
    """NormWear-2 zero-shot: its own forecaster (`predict`, which z-scores each window) reads the last 7 days of
    5-minute heart rate and steps (2,016 samples of two channels, under its 4,096-sample limit) and forecasts the
    next 12 five-minute steps; their mean is the next hour's forecast. Heart-rate gaps are interpolated and missing
    steps are 0, since the model cannot read a missing value; a window with no heart rate at all gets no forecast."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = sc.load_normwear(dev)
    preds = {}
    for n, (k, h) in enumerate(test_hours.items()):
        p = people[k]
        out = np.full(len(h), np.nan)
        xs, rows = [], []
        for i, x in enumerate(h):
            hr = p["hr"][x * PER_HOUR - WINDOW:x * PER_HOUR]
            if not np.isfinite(hr).any():
                continue
            st = np.nan_to_num(np.log1p(np.maximum(p["steps"][x * PER_HOUR - WINDOW:x * PER_HOUR], 0)))
            xs.append(np.stack([sc.fill_gaps(hr), st], 1))
            rows.append(i)
        with torch.inference_mode():
            for s in range(0, len(xs), 128):
                batch = torch.from_numpy(np.stack(xs[s:s + 128]).astype(np.float32)).to(dev)
                f = model.predict(batch, PER_HOUR, max_pred_length=NORMWEAR_STEP)[:, :, 0].float().cpu().numpy()
                out[rows[s:s + 128]] = f.mean(1)
        preds[k] = out
        if (n + 1) % 50 == 0:
            log(f"  NormWear-2 forecast {n + 1}/{len(test_hours)} people")
    return preds


def score(out: Path, n_boot: int = 2000) -> dict:
    preds = {f.stem.removeprefix("pred-"): pl.read_parquet(f) for f in sorted(out.glob("pred-*.parquet"))}
    if "same-hour" not in preds:
        raise SystemExit("the control, same-hour, has not been run")
    ctrl = preds["same-hour"].rename({"pred": "control"})
    res = {"control": "same-hour (mean of the same clock hour on the previous 7 days)", "sets": {}}
    gaps_ = __import__("json").loads((out / "gaps.json").read_text())
    for test_set, prefix in (("Stanford Phase 2, held-out people", "stanford-phase2/"),
                             ("Stanford Phase 1, another study", "stanford-phase1/")):
        g = {k: v for k, v in gaps_.items() if k.startswith(prefix)}
        tot = {f: sum(v[f] for v in g.values()) for f in next(iter(g.values()))} if g else {}
        entry = {"gaps": tot, "models": {}}
        c = ctrl.filter(pl.col("key").str.starts_with(prefix))
        for m, d in preds.items():
            j = (c.join(d.select("key", "hour", "pred"), on=["key", "hour"]).filter(pl.col("control").is_not_nan())
                 .with_columns((pl.col("pred") - pl.col("truth")).abs().alias("e"),
                               (pl.col("control") - pl.col("truth")).abs().alias("ec")))
            avail = j.filter(pl.col("pred").is_not_nan())
            per = (avail.group_by("key").agg(pl.col("e").mean(), pl.col("ec").mean(), pl.len().alias("n"))
                   .sort("key"))
            e, ec = per["e"].to_numpy(), per["ec"].to_numpy()
            diff = sc.bootstrap(len(e), lambda i: float((e[i] - ec[i]).mean()), n_boot) if len(e) else [np.nan] * 3
            entry["models"][m] = {"people": int(len(e)), "hours": int(avail.height),
                                  "coverage_of_control_hours": float(avail.height / max(1, j.height)),
                                  "mae": float(e.mean()) if len(e) else None,
                                  "control_mae_same_hours": float(ec.mean()) if len(e) else None,
                                  "minus_control": list(diff),
                                  "verdict": "control" if m == "same-hour" else sc.verdict(diff[1], diff[2])}
        res["sets"][test_set] = entry
    sc.write_json(out / "scores.json", res)
    return res


def cmd_score(a) -> None:
    res = score(Path(a.out))
    for name, s in res["sets"].items():
        print(f"== {name}; control: {res['control']}; gaps: {s['gaps']}")
        for m, v in s["models"].items():
            pt, lo, hi = v["minus_control"]
            print(f"  {m:10s} people {v['people']:4d} hours {v['hours']:7d} MAE {v['mae']:.2f} bpm (control "
                  f"{v['control_mae_same_hours']:.2f}) minus control {pt:+.2f} [{lo:+.2f}, {hi:+.2f}] {v['verdict']}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--models", default="same-hour,last-hour,gbm,gru,kronlstm")
    r.add_argument("--cap", type=int, default=1500)
    r.add_argument("--steps", type=int, default=6000)
    r.add_argument("--batch", type=int, default=128, help="windows per optimiser step")
    r.add_argument("--accum", type=int, default=4,
                   help="parts each step's batch is taken in (gradients summed), so 2,016-step windows fit 11 GB")
    r.add_argument("--lr", type=float, default=1e-3)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--workers", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    a = p.parse_args()
    {"run": cmd_run, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
