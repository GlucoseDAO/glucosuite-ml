"""The standby-pilot scorers on real data: splits, intervals, the 5-minute and hourly bins, the daily features and
their personal baseline, prompts and their judging, and HUPA-UCM's forecast origins.

Real data are the builds of standby_build.py in the folder STANDBY_DIR names; tests that need them skip when it
is unset or absent. Nothing here needs torch: the networks are exercised by the jobs.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pl = pytest.importorskip("polars")
import standby_common as sc  # noqa: E402
import standby_glucose_hr as q3  # noqa: E402
import standby_illness_alert as q2  # noqa: E402
import standby_pulse_forecast as q1  # noqa: E402

DATA = Path(os.environ.get("STANDBY_DIR", "/nonexistent"))
need_min = pytest.mark.skipif(not (DATA / "people.parquet").is_file(), reason="standby minutes not built")
need_hupa = pytest.mark.skipif(not (DATA / "hupa").is_dir(), reason="standby HUPA grid not built")
PERSON = DATA / "minutes" / "stanford-phase1" / "AJWW3IY.parquet"     # a COVID-19 case with months of Fitbit data


# ---------------------------------------------------------------- common

def test_folds_cover_everyone_once_and_spread_the_people_with_an_event():
    people = [f"p{i}" for i in range(103)]
    strata = {p: int(i % 10 == 0) for i, p in enumerate(people)}    # 11 with an event
    f = sc.person_folds(people, 5, 7, strata)
    assert set(f) == set(people) and set(f.values()) == set(range(5))
    per_fold = [sum(strata[p] for p in people if f[p] == k) for k in range(5)]
    assert max(per_fold) - min(per_fold) <= 1
    assert f == sc.person_folds(list(reversed(people)), 5, 7, strata)   # order of the input does not matter


def test_split_fractions_and_disjointness():
    s = sc.person_split([f"p{i}" for i in range(200)], 3)
    counts = {k: sum(v == k for v in s.values()) for k in ("train", "val", "test")}
    assert counts == {"train": 140, "val": 20, "test": 40}


def test_bootstrap_interval_holds_the_point_and_unknown_stays_unknown():
    rng = np.random.default_rng(0)
    x = rng.normal(1.0, 1.0, 60)
    pt, lo, hi = sc.bootstrap(len(x), lambda i: float(x[i].mean()), 500)
    assert lo < pt < hi and pt == pytest.approx(x.mean())
    assert hi - lo == pytest.approx(2 * 1.96 * x.std() / np.sqrt(len(x)), rel=0.35)
    pt, lo, hi = sc.bootstrap(10, lambda i: float("nan"), 100)
    assert np.isnan(lo) and np.isnan(hi)
    assert sc.verdict(-2, -1) == "better" and sc.verdict(-1, 1) == "could not tell"
    assert sc.verdict(1, 2, "higher") == "better" and sc.verdict(float("nan"), 1) == "unknown"


@need_min
def test_five_minute_bins_are_the_minutes_they_hold():
    d = pl.read_parquet(PERSON)
    b = sc.minute_bins(PERSON, 5)
    d = d.with_columns(pl.col("minute").dt.truncate("5m").alias("b"))
    t0 = d["b"].min()
    d = d.with_columns(((pl.col("b") - t0).dt.total_minutes() // 5).alias("k"))
    direct = d.group_by("k").agg(pl.col("hr").mean(), pl.col("hr").is_not_null().sum().alias("n")).sort("k")
    k, hr, n = direct["k"].to_numpy(), direct["hr"].to_numpy(), direct["n"].to_numpy()
    assert np.array_equal(b["hr_minutes"][k], n)
    ok = np.isfinite(hr.astype(float))
    assert np.allclose(b["hr"][k[ok]], hr[ok], atol=1e-3)
    empty = np.setdiff1d(np.arange(len(b["hr"])), k)
    assert np.isnan(b["hr"][empty]).all() and np.isnan(b["steps"][empty]).all()   # no reading: missing, never 0


# ---------------------------------------------------------------- question 1

@need_min
def test_hourly_truth_and_the_same_hour_control():
    p = q1.load(PERSON)
    h = q1.eligible(p)
    assert len(h) and (p["hour_minutes"][h] >= q1.MIN_TRUTH).all() and (h >= q1.WEEK).all()
    # an hour's mean is its minutes' mean
    for x in h[:: max(1, len(h) // 50)]:
        hr = p["hr"][x * 12:(x + 1) * 12]
        m = p["hr_minutes"][x * 12:(x + 1) * 12]
        assert p["hour_mean"][x] == pytest.approx(np.nansum(hr * m) / m.sum(), abs=1e-3)
    # the control averages the same hour on the previous 7 days that have >= 30 minutes, nothing else
    sh = q1.same_hour(p, h)
    for x, v in list(zip(h, sh))[:: max(1, len(h) // 50)]:
        prev = [p["hour_mean"][x - 24 * k] for k in range(1, 8) if p["hour_minutes"][x - 24 * k] >= 30]
        assert (np.isnan(v) and not prev) or v == pytest.approx(np.mean(prev), abs=1e-3)
    g = q1.gaps(p)
    assert g["scorable"] + g["no_truth"] == g["hours"] and g["scorable"] == len(h)


@need_min
def test_pulse_features_read_only_the_past():
    p = q1.load(PERSON)
    h = q1.eligible(p)[100:110]
    before = q1.gbm_features(p, h)
    p2 = dict(p)
    p2["hour_mean"], p2["hr"] = p["hour_mean"].copy(), p["hr"].copy()
    p2["steps"], p2["hour_steps"] = p["steps"].copy(), p["hour_steps"].copy()
    first = h[0]
    p2["hour_mean"][first:] += 50
    p2["hr"][first * 12:] += 50
    p2["hour_steps"][first:] += 1000
    p2["steps"][first * 12:] += 1000
    after = q1.gbm_features(p2, h[:1])
    assert np.allclose(np.nan_to_num(before[:1], nan=-1), np.nan_to_num(after, nan=-1))


# ---------------------------------------------------------------- question 2

@need_min
def test_daily_resting_pulse_and_the_too_little_data_days():
    p = q2.person_days(PERSON)
    d = pl.read_parquet(PERSON).sort("minute")
    day = int(np.flatnonzero(p["days"]["enough"])[5])
    date = (p["day0"] + np.timedelta64(day, "D")).astype(object)
    full = pl.DataFrame({"minute": pl.datetime_range(pl.datetime(date.year, date.month, date.day) - pl.duration(minutes=10),
                                                     pl.datetime(date.year, date.month, date.day, 23, 59), "1m",
                                                     eager=True)}).join(d, on="minute", how="left")
    st = np.where(full["steps"].is_null().to_numpy() & full["hr"].is_not_null().to_numpy(), 0.0,
                  full["steps"].fill_null(np.nan).to_numpy())
    hr = full["hr"].fill_null(np.nan).to_numpy()
    rest = np.array([np.all(st[i - 10:i + 1] == 0) for i in range(10, len(st))]) & np.isfinite(hr[10:])
    assert p["days"]["rhr"][day] == pytest.approx(np.nanmean(hr[10:][rest]), abs=1e-3)
    assert p["days"]["rest_minutes"][day] == rest.sum()
    bad = ~p["days"]["enough"]
    assert ((p["days"]["wear"][bad] < q2.MIN_WEAR) | (p["days"]["rest_minutes"][bad] < q2.MIN_REST)).all()


@need_min
def test_the_personal_baseline_reads_only_earlier_days_and_skips_thin_days():
    p = q2.person_days(PERSON)
    z = q2.zscores(p)
    scored = np.flatnonzero(np.isfinite(z["rhr"]))
    assert len(scored) and p["days"]["enough"][scored].all() and (z["baseline_days"][scored] >= q2.MIN_BASELINE).all()
    d = int(scored[len(scored) // 2])
    p2 = {**p, "days": {k: v.copy() for k, v in p["days"].items()}}
    p2["days"]["rhr"][d + 1:] += 30   # the future changes; today's z must not
    assert q2.zscores(p2)["rhr"][d] == pytest.approx(z["rhr"][d])
    p2["days"]["rhr"][d - 1] += 30    # yesterday changes; today's z must
    assert q2.zscores(p2)["rhr"][d] != pytest.approx(z["rhr"][d])


def _person(n_days: int) -> dict:
    return {"n_days": n_days}


def test_prompts_respect_the_refractory_week_and_judging_counts_notice_and_false_prompts():
    days = np.arange(0, 100)
    score = np.zeros(100)
    score[[10, 12, 18, 50, 53]] = 5
    assert q2.prompts(days, score, 1.0) == [10, 18, 50]
    # event on day 55: prompt 50 is 5 days early (caught); 10 and 18 are more than 21 days before: false
    r = q2.judge(_person(100), [55], days, score, 1.0)
    assert r["events"] == [{"caught": True, "notice": 5, "data": True}] and r["false"] == 2
    quiet_days = sum(1 for d in days if not (55 - 21 <= d <= 55 + 28))
    assert r["months"] == pytest.approx(quiet_days / 30.44)
    # an event with no scored day in its span is missed for want of data, not by the method
    sc_nan = score.copy()
    sc_nan[80:] = np.nan
    r = q2.judge(_person(100), [90], days, sc_nan, 1.0)
    assert r["events"][0] == {"caught": False, "notice": None, "data": False, "why": "too little watch data around it"}
    r = q2.judge(_person(100), [-30], days, score, 1.0)
    assert r["events"][0]["why"] == "outside the record"


def test_threshold_keeps_false_prompts_at_or_under_the_target():
    rng = np.random.default_rng(1)
    people = [(_person(300), [], np.arange(300), rng.normal(0, 1, 300)) for _ in range(20)]
    for target in (0.25, 1.0):
        thr = q2.threshold_for(people, target)
        res = [q2.judge(p, a, d, s, thr) for p, a, d, s in people]
        assert sum(r["false"] for r in res) / sum(r["months"] for r in res) <= target
    assert q2.threshold_for(people, 0.25) >= q2.threshold_for(people, 1.0)


def test_training_labels_mark_the_days_near_an_event_and_ignore_the_rest_of_its_span():
    y = q2.labels(_person(120), [60])
    assert (y[53:64] == 1).all() and (y[39:53] == -1).all() and (y[64:89] == -1).all()
    assert (y[:39] == 0).all() and (y[89:] == 0).all()


# ---------------------------------------------------------------- question 3

@need_hupa
def test_glucose_origins_and_targets_are_real_readings_30_minutes_apart():
    p = q3.load_person(DATA / "hupa" / "HUPA0002P.parquet")
    idx = q3.origins(p)
    assert len(idx) > 100
    assert np.isfinite(p["glucose"][idx]).all() and np.isfinite(p["glucose"][idx + q3.HORIZON]).all()
    assert (idx >= q3.HISTORY).all()
    times = p["time"]
    assert ((times[idx + q3.HORIZON] - times[idx]) == np.timedelta64(30, "m")).all()


@need_hupa
def test_glucose_inputs_keep_missing_readings_missing():
    p = q3.load_person(DATA / "hupa" / "HUPA0002P.parquet")
    x = q3.step_features(p, True)
    assert np.isfinite(x).all()
    assert np.array_equal(x[:, 1] > 0, np.isfinite(p["glucose"]))
    assert np.array_equal(x[:, 8] > 0, np.isfinite(p["hr"]))
    assert (x[~np.isfinite(p["glucose"]), 0] == 0).all()
    idx = q3.origins(p)
    t = q3.tabular_features(p, idx, False)
    g = p["glucose"]
    real = np.isfinite(g[idx - 6])
    assert np.allclose(t[real, 2], (g[idx] - g[idx - 6])[real])   # the 30-minute change, where that reading exists
    assert q3.tabular_features(p, idx, True).shape[1] == t.shape[1] + 8


def test_accumulated_halves_take_the_same_step_as_the_whole_batch(tmp_path):
    torch = pytest.importorskip("torch")
    x = torch.randn(8, 3, generator=torch.Generator().manual_seed(0))
    y = x @ torch.tensor([1.0, -2.0, 0.5]) + 0.3

    def run(accum):
        calls = iter(range(100))

        def batch(rng):
            if accum == 1:
                return x, y
            i = next(calls) % 2
            return x[4 * i:4 * i + 4], y[4 * i:4 * i + 4]
        torch.manual_seed(0)
        model = torch.nn.Linear(3, 1)
        grads = []
        model.weight.register_hook(lambda g: grads.append(g.clone()))
        logged = []
        sc.fit(model, batch, lambda o, t: ((o[:, 0] - t) ** 2).mean(), 1, 0.1, tmp_path / f"a{accum}.pt",
               log=logged.append, accum=accum)
        # Adam's first step hides a gradient's scale, so the summed gradient and the logged loss are compared
        return sum(grads), float(logged[-1].split("loss ")[1])
    (g1, l1), (g2, l2) = run(1), run(2)
    assert torch.allclose(g1, g2, atol=1e-6) and l1 == pytest.approx(l2, abs=1e-4)


# ---------------------------------------------------------------- NormWear-2's inputs

def test_gaps_are_interpolated_and_an_empty_series_stays_empty():
    x = np.array([np.nan, 1.0, np.nan, np.nan, 4.0, np.nan], np.float32)
    assert sc.fill_gaps(x).tolist() == [1.0, 1.0, 2.0, 3.0, 4.0, 4.0]
    assert np.isnan(sc.fill_gaps(np.full(4, np.nan, np.float32))).all()


@need_min
def test_normwear_days_are_z_scored_against_the_persons_previous_28_days():
    p = q2.person_days(PERSON)
    p["z"] = q2.zscores(p)
    _, n_days, hr, st = q2.minute_grid(PERSON)
    days = q2.scored_days(p)[:5]
    x = q2.normwear_inputs(hr, st, p["days"]["enough"], days)
    assert x.shape == (5, 2, 1440) and np.isfinite(x).all()
    d = int(days[0])
    hr_d = hr.reshape(n_days, 1440)
    base = [b for b in range(max(0, d - 28), d) if p["days"]["enough"][b]]
    mu, sd = np.nanmean(hr_d[base]), max(np.nanstd(hr_d[base]), 1.0)
    seen = np.isfinite(hr_d[d])
    assert np.allclose(x[0, 0][seen], (hr_d[d][seen] - mu) / sd, atol=1e-4)   # real minutes keep their value


def test_the_normwear_head_reads_a_day_its_3_day_mean_and_its_change_from_the_28_before():
    p = {"z": {"rhr": np.array([np.nan, 0, 0, np.nan, 0, 0] + [0] * 40, np.float32)}}
    days = q2.scored_days(p)
    rng = np.random.default_rng(0)
    e = rng.normal(size=(len(days), 4)).astype(np.float16)
    t = q2.normwear_table(p, e)
    ef = e.astype(np.float32)
    for i, d in enumerate(days):
        last3 = [j for j, b in enumerate(days) if d - 2 <= b <= d]
        prior = [j for j, b in enumerate(days) if d - 28 <= b < d]
        assert np.allclose(t[i, 4:8], ef[last3].mean(0), atol=1e-5)
        want = ef[i] - ef[prior].mean(0) if prior else np.zeros(4)
        assert np.allclose(t[i, 8:], want, atol=1e-5)
