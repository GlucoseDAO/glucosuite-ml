# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "polars>=1.20", "scikit-learn>=1.6", "torch>=2.9.1", "einops>=0.8",
#                 "kron-fm @ git+https://github.com/antonkulaga/kron-fm@2a72a358dd525bdbe70eb3f9127b7e773f312d69",
#                 "transformers>=4.56,<5", "safetensors>=0.4"]
# ///
"""Do resting pulse, pulse spread and activity change days before an illness starts, seen by a wrist band? (the
standby-pilot brief's question 2), against a personal resting-pulse baseline rule.

    uv run --script scripts/standby_illness_alert.py run --data STANDBY_DIR --out OUT [--methods ...]
    uv run --script scripts/standby_illness_alert.py score --out OUT

Input: `standby_build.py stanford`'s minutes and events. Scored people: every Fitbit wearer of Stanford Phase 2 and
every person of Phase 1 (32 COVID-19 and 15 other illnesses there, 49 COVID-19 in Phase 2's Fitbit wearers). Apple
Watch wearers of Phase 2 are scored apart, as evidence only (the app never supports that watch). An event's day is
its symptom onset where the person gave one, else its positive test. Every day of every person is read.

Each day gets, from the minutes: wear (minutes with heart rate), resting pulse (the mean heart rate over minutes
with no steps in that minute and the 10 before it), night resting pulse (the same, 00:00 to 06:00), the spread of
resting pulse (its standard deviation: the release has no beat intervals, so this is not HRV) and steps.
**A day with under 10 hours of heart rate or under 60 resting minutes has too little data**: it gets no score, it
never counts as a normal day, it is never prompted on, and it is counted apart. A score also needs 14 days with
enough data among the 28 before it (the personal baseline).

Methods (`--methods`), each giving one score per day with enough data:
- `chance`: a random score, the floor: at a given number of false prompts, how many events prompts at random catch;
- `resting-pulse-rule` (the control): the resting pulse's z-score against the person's own previous 28 days,
  averaged over the last 3 days with enough data;
- `pulse-up-steps-down-rule`: that, minus half the same z-score of steps (the brief's "lower activity and higher
  resting pulse");
- `gbm`: gradient boosting on the day's z-scores (resting pulse, night resting pulse, spread, steps, wear) and their
  3- and 7-day means;
- `gru`, `kronlstm`: a GRU or kron-fm's KronLSTM block over the last 28 days hour by hour (672 steps: mean and
  resting pulse relative to the first 21 days, steps, how much was measured), trained from scratch;
- `normwear2`: NormWear-2 (Apache 2.0, pinned Hub revision), frozen, embeds each scored day's minute heart rate and
  steps (two channels of 1,440 samples, each z-scored against the person's own previous 28 days, heart-rate gaps
  within the day interpolated); a logistic regression on 64 principal components of the day's embedding, its 3-day
  mean and its difference from the person's previous 28 days is fitted in each fold.
Trained methods learn "within 7 days before to 3 days after an event's day" against days far from any event.

People are split into 5 folds (seeded, people with an event dealt evenly); each fold is scored by methods fitted on
80 % of the other folds' people, with the prompt threshold set on the remaining 20 % to give a target number of
false prompts per person-month (`--targets`). After a prompt, no other prompt for 7 days. Scored on the held-out
fold: an event is caught when a prompt falls from 7 days before to 3 days after its day (notice = days before its
day); a false prompt is one more than 21 days before or 28 days after every event of that person; person-months
count days with enough data outside those spans. Events with no day of enough data in their span are missed for
want of data, said apart from events the method missed.

`score` reports, per method and target: events caught (and caught a day or more ahead of the event's day), missed,
missed for want of data (and why), median notice, false prompts per person-month, and the difference from the control in the share caught with a 95 % interval from 2,000
bootstrap resamples of people.
"""
from __future__ import annotations

import argparse
import multiprocessing  # spawn: a forked polars process can deadlock on its thread pool
import os
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import standby_common as sc  # noqa: E402

MIN_WEAR, MIN_REST = 600, 60            # minutes of heart rate, resting minutes, for a day with enough data
BASELINE, MIN_BASELINE = 28, 14
CATCH = (-7, 3)                          # days relative to the event's day
QUIET = (-21, 28)                        # outside this a prompt is false
TRAIN_POS, TRAIN_IGNORE = (-7, 3), (-21, 28)
REFRACTORY = 7
WINDOW_DAYS = 28
DAY_FEATURES = ["rhr", "rhr_night", "rest_sd", "steps", "wear"]


# ---------------------------------------------------------------- days and hours of a person

def minute_grid(path: Path) -> tuple | None:
    """A person's minutes -> (first day, days, heart rate, steps) on a gap-free minute grid from midnight of the first
    day; NaN where the watch recorded nothing, and 0 steps in a minute with heart rate and no step row."""
    d = pl.read_parquet(path).sort("minute")
    if d.height == 0:
        return None
    t0 = d["minute"].min().replace(hour=0, minute=0)
    idx = ((d["minute"] - t0).dt.total_minutes()).to_numpy()
    n_days = int(idx.max() // 1440) + 1
    n = n_days * 1440
    hr = np.full(n, np.nan, np.float32)
    hr[idx] = d["hr"].fill_null(float("nan")).to_numpy()
    st = np.full(n, np.nan, np.float32)
    st[idx] = d["steps"].fill_null(float("nan")).to_numpy()
    st = np.where(np.isnan(st) & np.isfinite(hr), 0.0, st)        # heart rate and no step row: 0 steps
    return t0, n_days, hr, st


def person_days(path: Path) -> dict | None:
    grid = minute_grid(path)
    if grid is None:
        return None
    t0, n_days, hr, st = grid
    n = n_days * 1440
    still = (st == 0).astype(np.int32)
    run = np.convolve(still, np.ones(11, np.int32), mode="full")[:n]   # this minute and the 10 before
    rest = (run == 11) & np.isfinite(hr)
    hr_d, st_d, rest_d = hr.reshape(n_days, 1440), st.reshape(n_days, 1440), rest.reshape(n_days, 1440)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # a day with nothing: NaN, counted as too little data
        rest_hr = np.where(rest_d, hr_d, np.nan)
        night = rest_hr[:, :360]
        days = {"wear": np.isfinite(hr_d).sum(1).astype(np.float32),
                "rest_minutes": rest_d.sum(1).astype(np.float32),
                "rhr": np.nanmean(rest_hr, 1), "rest_sd": np.nanstd(rest_hr, 1),
                "rhr_night": np.where(np.isfinite(night).sum(1) >= 30, np.nanmean(night, 1), np.nan),
                "steps": np.where(np.isfinite(st_d).any(1), np.nansum(st_d, 1), np.nan)}
        days["enough"] = (days["wear"] >= MIN_WEAR) & (days["rest_minutes"] >= MIN_REST)
        hr_h = hr.reshape(n_days * 24, 60)
        rest_h = np.where(rest.reshape(n_days * 24, 60), hr_h, np.nan)
        st_h = st.reshape(n_days * 24, 60)
        hours = np.stack([np.nanmean(hr_h, 1), np.where(np.isfinite(rest_h).sum(1) >= 10, np.nanmean(rest_h, 1), np.nan),
                          np.where(np.isfinite(st_h).any(1), np.nansum(st_h, 1), np.nan),
                          np.isfinite(hr_h).sum(1) / 60.0], 1).astype(np.float32)
    days = {k: v.astype(np.float32) if v.dtype != bool else v for k, v in days.items()}
    return {"day0": np.datetime64(t0.date()), "n_days": n_days, "days": days, "hours": hours}


def zscores(p: dict) -> dict:
    """Each day's z-score of every day feature against the person's previous 28 days with enough data (>= 14)."""
    n, ok = p["n_days"], p["days"]["enough"]
    out = {f: np.full(n, np.nan, np.float32) for f in DAY_FEATURES}
    out["baseline_days"] = np.zeros(n, np.int16)
    for d in range(n):
        lo = max(0, d - BASELINE)
        sel = np.flatnonzero(ok[lo:d]) + lo
        out["baseline_days"][d] = len(sel)
        if not ok[d] or len(sel) < MIN_BASELINE:
            continue
        for f in DAY_FEATURES:
            v = p["days"][f][sel]
            v = v[np.isfinite(v)]
            if len(v) >= MIN_BASELINE and np.isfinite(p["days"][f][d]):
                floor = {"rhr": 1.0, "rhr_night": 1.0, "rest_sd": 0.5, "steps": 500.0, "wear": 30.0}[f]
                out[f][d] = (p["days"][f][d] - v.mean()) / max(v.std(), floor)
    return out


def trailing_mean(x: np.ndarray, ok: np.ndarray, k: int) -> np.ndarray:
    """Mean of x over the last k days (today included) where ok and finite; NaN unless today is ok."""
    out = np.full(len(x), np.nan, np.float32)
    for d in np.flatnonzero(ok):
        v = x[max(0, d - k + 1):d + 1][ok[max(0, d - k + 1):d + 1]]
        v = v[np.isfinite(v)]
        if len(v):
            out[d] = v.mean()
    return out


def scored_days(p: dict) -> np.ndarray:
    """Days that get a score: enough data, and a baseline of >= 14 such days."""
    return np.flatnonzero(np.isfinite(p["z"]["rhr"]))


def rule_scores(p: dict, name: str) -> np.ndarray:
    ok = np.isfinite(p["z"]["rhr"])
    s = trailing_mean(p["z"]["rhr"], ok, 3)
    if name == "pulse-up-steps-down-rule":
        steps = trailing_mean(p["z"]["steps"], ok, 3)
        s = s - 0.5 * np.nan_to_num(steps)
    return s


def day_table(p: dict) -> np.ndarray:
    ok = np.isfinite(p["z"]["rhr"])
    cols = []
    for f in DAY_FEATURES:
        cols += [p["z"][f], trailing_mean(p["z"][f], ok, 3), trailing_mean(p["z"][f], ok, 7)]
    frac = np.array([p["days"]["enough"][max(0, d - 6):d + 1].mean() for d in range(p["n_days"])], np.float32)
    cols += [frac, p["days"]["rhr"] - np.nanmedian(p["days"]["rhr"][p["days"]["enough"]])]
    return np.stack(cols, 1).astype(np.float32)


def labels(p: dict, anchors: list[int]) -> np.ndarray:
    """Per day: 1 near an event's day, 0 far from every event, -1 ignored in training."""
    y = np.zeros(p["n_days"], np.int8)
    for a in anchors:
        lo, hi = max(0, a + TRAIN_IGNORE[0]), min(p["n_days"], a + TRAIN_IGNORE[1] + 1)
        y[lo:hi] = np.where(y[lo:hi] == 1, 1, -1)
        lo, hi = max(0, a + TRAIN_POS[0]), min(p["n_days"], a + TRAIN_POS[1] + 1)
        y[lo:hi] = 1
    return y


# ---------------------------------------------------------------- prompts and their scoring

def prompts(days: np.ndarray, score: np.ndarray, thr: float) -> list[int]:
    out, last = [], -10 ** 9
    for d, s in zip(days, score):
        if np.isfinite(s) and s >= thr and d - last >= REFRACTORY:
            out.append(int(d))
            last = d
    return out


def judge(p: dict, anchors: list[int], days: np.ndarray, score: np.ndarray, thr: float) -> dict:
    """Prompts of one person at one threshold -> events caught (with notice), missed, missed for want of data,
    false prompts and the person-months they are counted over."""
    pr = prompts(days, score, thr)
    quiet = np.ones(p["n_days"], bool)
    for a in anchors:
        quiet[max(0, a + QUIET[0]):max(0, min(p["n_days"], a + QUIET[1] + 1))] = False
    scored = np.zeros(p["n_days"], bool)
    scored[days[np.isfinite(score)]] = True
    ev = []
    for a in anchors:
        lo, hi = a + CATCH[0], a + CATCH[1]
        hits = [d for d in pr if lo <= d <= hi]
        span = slice(max(0, lo), max(0, min(p["n_days"], hi + 1)))
        has_data = scored[span].any()
        e = {"caught": bool(hits), "notice": (a - hits[0]) if hits else None, "data": bool(has_data)}
        if not has_data:
            if hi < 0 or lo >= p["n_days"]:
                e["why"] = "outside the record"
            elif "days" in p and p["days"]["enough"][span].any():
                e["why"] = "too early in the record for a 28-day baseline"
            else:
                e["why"] = "too little watch data around it"
        ev.append(e)
    return {"events": ev, "false": sum(1 for d in pr if quiet[d]),
            "months": float((scored & quiet).sum() / 30.44)}


def threshold_for(people: list, target: float) -> float:
    """The lowest threshold whose false prompts per person-month over `people` are at most `target`."""
    allscores = np.concatenate([s[np.isfinite(s)] for _, _, d, s in people]) if people else np.zeros(0)
    if len(allscores) == 0:
        return float("inf")
    cands = np.unique(np.quantile(allscores, np.linspace(0.5, 1.0, 401)))
    best = float(cands[-1]) + 1e-6
    for thr in cands[::-1]:
        res = [judge(p, a, d, s, thr) for p, a, d, s in people]
        months = sum(r["months"] for r in res)
        if months and sum(r["false"] for r in res) / months <= target:
            best = float(thr)
        else:
            break
    return best


# ---------------------------------------------------------------- loading

def load_one(args):
    key, path = args
    p = person_days(path)
    if p is None:
        return key, None
    p["z"] = zscores(p)
    return key, p


def load_all(data: Path, out: Path, workers: int) -> tuple[dict, dict, dict]:
    cache = out / "people.pkl"
    people_t = pl.read_parquet(data / "people.parquet")
    events = pl.read_parquet(data / "events.parquet")
    if cache.is_file():
        people = pickle.loads(cache.read_bytes())
    else:
        sel = people_t.filter(pl.col("set").is_in(["stanford-phase1", "stanford-phase2"]))
        jobs = [(f"{s}/{p}", data / "minutes" / s / f"{p}.parquet") for s, p in sel.select("set", "person").iter_rows()]
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            people = {k: v for k, v in ex.map(load_one, jobs, chunksize=4) if v is not None}
        cache.write_bytes(pickle.dumps(people))
    device = {f"{s}/{p}": d for s, p, d in people_t.select("set", "person", "device").iter_rows()}
    anchors: dict[str, list[int]] = {k: [] for k in people}
    undated = []
    for s, person, anchor in events.select("set", "person", "anchor").iter_rows():
        k = f"{s}/{person}"
        if k not in people:
            continue
        if anchor is None:           # the paper's table gives neither an onset nor a test date
            undated.append(k)
            continue
        anchors[k].append(int((np.datetime64(anchor, "D") - people[k]["day0"]) // np.timedelta64(1, "D")))
    if undated:
        print(f"{len(undated)} event(s) with no date left out: {', '.join(undated)}", flush=True)
    return people, anchors, device


# ---------------------------------------------------------------- methods

def chance_scorer(people: dict, seed: int):
    """A score drawn at random for every scored day: the floor any method must clear at the same false prompts."""
    def score(k):
        rng = np.random.default_rng([seed, *k.encode()])
        return rng.random(len(scored_days(people[k]))).astype(np.float32)
    return score


def fit_gbm(people: dict, anchors: dict, keys: list[str], seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier
    xs, ys = [], []
    for k in keys:
        p = people[k]
        days = scored_days(p)
        y = labels(p, anchors[k])[days]
        keep = y >= 0
        xs.append(p["table"][days][keep])
        ys.append(y[keep])
    x, y = np.concatenate(xs), np.concatenate(ys)
    w = np.where(y == 1, 0.5 / max(1, y.sum()), 0.5 / max(1, (y == 0).sum()))
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                       random_state=seed)
    m.fit(x, y, sample_weight=w * len(y))
    def score(k):
        days = scored_days(people[k])
        return m.predict_proba(people[k]["table"][days])[:, 1] if len(days) else np.zeros(0, np.float32)
    return score


def normwear_inputs(hr: np.ndarray, st: np.ndarray, enough: np.ndarray, days: np.ndarray) -> np.ndarray:
    """(N, 2, 1440): each day's minute heart rate and log steps, as NormWear-2 reads them (two channels of 1,440
    samples, 90 of its 16-sample patches), each z-scored against the person's own days with enough data among the
    28 before it, so a day's raised pulse stays visible; heart-rate gaps inside the day are interpolated (the model
    cannot read a missing value; a day with enough data has at least 10 hours of it) and missing steps are 0."""
    n_days = len(enough)
    hr_d, st_d = hr.reshape(n_days, 1440), np.log1p(np.maximum(st, 0)).reshape(n_days, 1440)
    out = np.zeros((len(days), 2, 1440), np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i, d in enumerate(days):
            base = np.flatnonzero(enough[max(0, d - BASELINE):d]) + max(0, d - BASELINE)
            mu, sd = np.nanmean(hr_d[base]), max(float(np.nanstd(hr_d[base])), 1.0)
            smu, ssd = np.nanmean(st_d[base]), max(float(np.nanstd(st_d[base])), 0.1)
            out[i, 0] = (sc.fill_gaps(hr_d[d]) - mu) / sd
            out[i, 1] = (np.nan_to_num(st_d[d], nan=smu) - smu) / ssd
    return out


def normwear_embeddings(people: dict, keys: list[str], data: Path, out: Path, log) -> dict:
    """Person -> (N, 1536) NormWear-2 embeddings (its mean over patches, per channel) of every scored day, frozen;
    cached in OUT/normwear2-embeddings.pkl so a requeued job does not embed again."""
    cache = out / "normwear2-embeddings.pkl"
    emb = pickle.loads(cache.read_bytes()) if cache.is_file() else {}
    todo = [k for k in keys if k not in emb]
    if not todo:
        return emb
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = sc.load_normwear(dev)
    for n, k in enumerate(todo):
        days = scored_days(people[k])
        if len(days):
            set_, person = k.split("/")
            _, _, hr, st = minute_grid(data / "minutes" / set_ / f"{person}.parquet")
            x = normwear_inputs(hr, st, people[k]["days"]["enough"], days)
            parts = []
            with torch.inference_mode():
                for s in range(0, len(x), 64):
                    parts.append(model.normwear.get_embedding(torch.from_numpy(x[s:s + 64]).to(dev)).float().cpu()
                                 .numpy().astype(np.float16))
            emb[k] = np.concatenate(parts)
        else:
            emb[k] = np.zeros((0, 1536), np.float16)
        if (n + 1) % 100 == 0 or n + 1 == len(todo):
            log(f"  NormWear-2 embedded {n + 1}/{len(todo)} people")
            tmp = cache.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps(emb))
            os.replace(tmp, cache)
    return emb


def normwear_table(p: dict, e: np.ndarray) -> np.ndarray:
    """A scored day's embedding, its mean over the last 3 days, and its difference from the mean of the person's
    scored days in the 28 before (none: no difference)."""
    days = scored_days(p)
    e = e.astype(np.float32)
    c = np.concatenate([np.zeros((1, e.shape[1]), np.float32), np.cumsum(e, 0)])
    lo3 = np.searchsorted(days, days - 2)
    lo28, hi28 = np.searchsorted(days, days - BASELINE), np.searchsorted(days, days)
    idx = np.arange(len(days))
    mean3 = (c[idx + 1] - c[lo3]) / (idx + 1 - lo3)[:, None]
    n28 = (hi28 - lo28)[:, None]
    prior = np.where(n28 > 0, (c[hi28] - c[lo28]) / np.maximum(n28, 1), e)
    return np.concatenate([e, mean3, e - prior], 1)


def fit_normwear(people: dict, anchors: dict, keys: list[str], emb: dict, seed: int):
    """A small head on frozen NormWear-2 embeddings: standardise, 64 principal components, logistic regression with
    the two classes weighted equally."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    xs, ys = [], []
    for k in keys:
        p = people[k]
        if not len(emb.get(k, ())):
            continue
        y = labels(p, anchors[k])[scored_days(p)]
        keep = y >= 0
        xs.append(normwear_table(p, emb[k])[keep])
        ys.append(y[keep])
    m = make_pipeline(StandardScaler(), PCA(64, random_state=seed),
                      LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))
    m.fit(np.concatenate(xs), np.concatenate(ys))

    def score(k):
        if not len(emb.get(k, ())):
            return np.zeros(0, np.float32)
        return m.predict_proba(normwear_table(people[k], emb[k]))[:, 1]
    return score


def hour_windows(p: dict, days: np.ndarray):
    """(N, 672, 7) hour-by-hour inputs of the 28 days ending with each day, relative to their first 21 days."""
    h = p["hours"]
    pad = np.full((WINDOW_DAYS * 24, h.shape[1]), np.nan, np.float32)
    pad[:, 3] = 0
    hh = np.concatenate([pad, h])
    ends = (days + 1) * 24 + WINDOW_DAYS * 24
    w = np.stack([hh[e - WINDOW_DAYS * 24:e] for e in ends])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        base = np.nanmean(w[:, :21 * 24, 0], 1, keepdims=True)
    base = np.where(np.isfinite(base), base, 75.0)
    x = np.stack([np.nan_to_num((w[..., 0] - base) / 10), np.isfinite(w[..., 0]),
                  np.nan_to_num((w[..., 1] - base) / 10), np.isfinite(w[..., 1]),
                  np.nan_to_num(np.log1p(np.maximum(w[..., 2], 0)) / 5), np.isfinite(w[..., 2]), w[..., 3]], -1)
    return x.astype(np.float32)


def fit_sequence(kind: str, people: dict, anchors: dict, keys: list[str], a, ckpt: Path, log):
    import torch
    dev = torch.device("cuda")
    pos, neg = [], []
    for k in keys:
        p = people[k]
        days = scored_days(p)
        y = labels(p, anchors[k])[days]
        pos += [(k, d) for d in days[y == 1]]
        neg += [(k, d) for d in days[y == 0]]
    torch.manual_seed(a.seed)
    model = sc.sequence_net(kind, 7, 1, d_model=128, layers=2).to(dev)

    def batch(rng):
        half = a.batch // 2
        pick = [pos[i] for i in rng.integers(0, len(pos), half)] + [neg[i] for i in rng.integers(0, len(neg), half)]
        x = np.concatenate([hour_windows(people[k], np.array([d])) for k, d in pick])
        y = np.r_[np.ones(half), np.zeros(half)].astype(np.float32)
        return torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)

    def loss(o, y):
        return torch.nn.functional.binary_cross_entropy_with_logits(o[:, 0], y)

    sc.fit(model, batch, loss, a.steps, a.lr, ckpt, seed=a.seed, every=250, log=log)

    def score(k):
        days = scored_days(people[k])
        if not len(days):
            return np.zeros(0, np.float32)
        x = hour_windows(people[k], days)
        return sc.predict(model, lambda j: (torch.from_numpy(x[j]).to(dev),), len(days), batch=256)[:, 0]
    return score


def cmd_run(a) -> None:
    out = Path(a.out)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    log = lambda s: print(s, flush=True)  # noqa: E731
    people, anchors, device = load_all(Path(a.data), out, a.workers or len(os.sched_getaffinity(0)))
    for p in people.values():
        p["table"] = day_table(p)
    fitbit = sorted(k for k in people if device.get(k) == "Fitbit")
    apple = sorted(k for k in people if device.get(k) == "NonFitbit")
    folds = sc.person_folds(fitbit, 5, a.seed, strata={k: int(bool(anchors[k])) for k in fitbit})
    sc.write_json(out / "folds.json", folds)
    log(f"Fitbit people {len(fitbit)} (with an event {sum(bool(anchors[k]) for k in fitbit)}, events "
        f"{sum(len(anchors[k]) for k in fitbit)}); Apple Watch people {len(apple)}")
    targets = [float(t) for t in a.targets.split(",")]
    emb = normwear_embeddings(people, fitbit, Path(a.data), out, log) if "normwear2" in a.methods.split(",") else {}
    for method in a.methods.split(","):
        path = out / f"judged-{method}.parquet"
        if path.is_file():
            log(f"{method}: kept")
            continue
        log(f"== {method}")
        rows = []
        for f in range(5):
            rest = [k for k in fitbit if folds[k] != f]
            test = [k for k in fitbit if folds[k] == f]
            split = sc.person_split(rest, a.seed + f, (0.8, 0.2, 0.0))
            fit_keys = [k for k in rest if split[k] == "train"]
            cal = [k for k in rest if split[k] != "train"]
            if method == "chance":
                scorer = chance_scorer(people, a.seed)
            elif method.endswith("-rule"):
                scorer = lambda k, m=method: rule_scores(people[k], m)[scored_days(people[k])]  # noqa: E731
            elif method == "gbm":
                scorer = fit_gbm(people, anchors, fit_keys, a.seed)
            elif method == "normwear2":
                scorer = fit_normwear(people, anchors, fit_keys, emb, a.seed)
            else:
                scorer = fit_sequence(method, people, anchors, fit_keys, a, out / "checkpoints" / f"{method}-fold{f}.pt",
                                      log)
            cal_s = [(people[k], anchors[k], scored_days(people[k]), scorer(k)) for k in cal]
            test_s = {k: (people[k], anchors[k], scored_days(people[k]), scorer(k)) for k in test}
            extra = {}
            if f == 0 and method in ("chance", "resting-pulse-rule", "pulse-up-steps-down-rule", "gbm"):
                extra = {k: (people[k], anchors[k], scored_days(people[k]), scorer(k)) for k in apple}
            for t in targets:
                thr = threshold_for(cal_s, t)
                for group, items in (("Fitbit", test_s), ("Apple Watch (evidence only)", extra)):
                    for k, (p, an, days, s) in items.items():
                        r = judge(p, an, days, s, thr)
                        rows.append({"method": method, "target": t, "fold": f, "group": group, "person": k,
                                     "threshold": thr, "false": r["false"], "months": r["months"],
                                     "events": len(an), "caught": sum(e["caught"] for e in r["events"]),
                                     "no_data": sum(not e["data"] for e in r["events"]),
                                     "no_data_why": [e["why"] for e in r["events"] if not e["data"]],
                                     "notice": [e["notice"] for e in r["events"] if e["caught"]],
                                     "days": p["n_days"], "days_too_little": int((~p["days"]["enough"]).sum()),
                                     "days_no_baseline": int(p["days"]["enough"].sum() - len(days))})
            log(f"  fold {f} done")
        pl.DataFrame(rows).write_parquet(path)


def score(out: Path, n_boot: int = 2000) -> dict:
    judged = {f.stem.removeprefix("judged-"): pl.read_parquet(f) for f in sorted(out.glob("judged-*.parquet"))}
    ctrl_name = "resting-pulse-rule"
    if ctrl_name not in judged:
        raise SystemExit("the control, resting-pulse-rule, has not been run")
    res = {"control": "resting-pulse-rule (resting-pulse z-score against the person's own previous 28 days, "
                      "3-day mean)", "groups": {}}
    for group in ("Fitbit", "Apple Watch (evidence only)"):
        g_res = {}
        for m, d in judged.items():
            for t in sorted(d["target"].unique().to_list()):
                x = d.filter((pl.col("group") == group) & (pl.col("target") == t)).sort("person")
                if x.height == 0:
                    continue
                c = judged[ctrl_name].filter((pl.col("group") == group) & (pl.col("target") == t)).sort("person")
                ev, ca, nd = x["events"].to_numpy(), x["caught"].to_numpy(), x["no_data"].to_numpy()
                fa, mo = x["false"].to_numpy(), x["months"].to_numpy()
                cca = c["caught"].to_numpy() if c["person"].to_list() == x["person"].to_list() else None

                def share(i, ca=ca):
                    e = ev[i].sum()
                    return ca[i].sum() / e if e else np.nan
                notice = [n for ns in x["notice"].to_list() for n in ns]
                ahead = np.array([sum(n >= 1 for n in ns) for ns in x["notice"].to_list()])
                c_ahead = (np.array([sum(n >= 1 for n in ns) for ns in c["notice"].to_list()])
                           if cca is not None else None)
                entry = {"people": x.height, "person_months": float(mo.sum()), "events": int(ev.sum()),
                         "caught": int(ca.sum()), "missed_by_method": int(ev.sum() - ca.sum() - nd.sum()),
                         "missed_for_want_of_data": int(nd.sum()),
                         "want_of_data_why": dict(__import__("collections").Counter(
                             w for ws in x["no_data_why"].to_list() for w in ws)),
                         "share_caught": list(sc.bootstrap(x.height, share, n_boot)),
                         "false_per_person_month": list(sc.bootstrap(
                             x.height, lambda i: fa[i].sum() / mo[i].sum() if mo[i].sum() else np.nan, n_boot)),
                         "median_notice_days": float(np.median(notice)) if notice else None,
                         "notice_days": sorted(notice),
                         "days": int(x["days"].sum()), "days_too_little_data": int(x["days_too_little"].sum()),
                         "days_without_baseline": int(x["days_no_baseline"].sum())}
                entry["caught_a_day_ahead"] = int(ahead.sum())
                entry["share_caught_a_day_ahead"] = list(sc.bootstrap(
                    x.height, lambda i: ahead[i].sum() / ev[i].sum() if ev[i].sum() else np.nan, n_boot))
                if cca is not None and m != ctrl_name:
                    d2 = sc.bootstrap(x.height, lambda i: (ahead[i].sum() - c_ahead[i].sum()) / ev[i].sum()
                                      if ev[i].sum() else np.nan, n_boot)
                    entry["caught_a_day_ahead_minus_control"] = list(d2)
                    entry["verdict_a_day_ahead"] = sc.verdict(d2[1], d2[2], better_when="higher")
                    diff = sc.bootstrap(x.height, lambda i: (ca[i].sum() - cca[i].sum()) / ev[i].sum()
                                        if ev[i].sum() else np.nan, n_boot)
                    entry["caught_minus_control"] = list(diff)
                    entry["verdict"] = sc.verdict(diff[1], diff[2], better_when="higher")
                g_res.setdefault(str(t), {})[m] = entry
        res["groups"][group] = g_res
    sc.write_json(out / "scores.json", res)
    return res


def cmd_score(a) -> None:
    res = score(Path(a.out))
    print(f"control: {res['control']}")
    for group, by_t in res["groups"].items():
        for t, ms in by_t.items():
            print(f"== {group}, target {t} false prompts per person-month")
            for m, v in ms.items():
                s, fpm = v["share_caught"], v["false_per_person_month"]
                extra = ""
                if "caught_minus_control" in v:
                    d = v["caught_minus_control"]
                    extra = f" minus control {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}] {v['verdict']}"
                ah = v["share_caught_a_day_ahead"]
                if "caught_a_day_ahead_minus_control" in v:
                    d2 = v["caught_a_day_ahead_minus_control"]
                    extra += f"; a day ahead minus control {d2[0]:+.2f} [{d2[1]:+.2f}, {d2[2]:+.2f}] {v['verdict_a_day_ahead']}"
                print(f"  {m:26s} caught {v['caught']}/{v['events']} ({s[0]:.2f} [{s[1]:.2f}, {s[2]:.2f}]), a day or "
                      f"more ahead {v['caught_a_day_ahead']} ({ah[0]:.2f} [{ah[1]:.2f}, {ah[2]:.2f}]) "
                      f"no data {v['missed_for_want_of_data']} notice {v['median_notice_days']} d, false "
                      f"{fpm[0]:.2f} [{fpm[1]:.2f}, {fpm[2]:.2f}] per person-month{extra}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--methods", default="chance,resting-pulse-rule,pulse-up-steps-down-rule,gbm,gru,kronlstm")
    r.add_argument("--targets", default="0.25,0.5,1.0")
    r.add_argument("--steps", type=int, default=3000)
    r.add_argument("--batch", type=int, default=64)
    r.add_argument("--lr", type=float, default=5e-4)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--workers", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    a = p.parse_args()
    {"run": cmd_run, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
