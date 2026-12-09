# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0"]
# ///
"""CGMacros meals as cases: the photo, what was eaten, the watch before it, and the glucose rise after it (RM12).

    uv run --script scripts/build_cgmacros_meals.py --src CGMACROS_DIR --out OUT_DIR [--people 1,2]

CGMACROS_DIR is the unzipped `CGMacros/` folder of the PhysioNet release (cgmacros 1.0.0, CC BY-NC-SA 4.0): per
participant `CGMacros-00N/CGMacros-00N.csv`, one row per minute (Libre Pro and Dexcom G6 glucose in mg/dL, the Fitbit
Sense's heart rate, METs x 10 and activity calories, and on a meal's row its type, macros, share eaten and photo),
its `photos/`, and `bio.csv` (age, BMI, HbA1c). Every clock is shifted by the release; the time of day is kept.

One row per meal (a row with a `Meal Type`), for each sensor apart (`libre`, `dexcom`):

- `<s>_base`: mean glucose over the 15 minutes up to the meal; `<s>_peak`: the highest in the 120 minutes after;
  `<s>_rise` = peak - base (mg/dL); `<s>_iauc`: the area above base over those 120 minutes (mg/dL x min, the
  trapezoid on the minute grid, below-base parts counted 0); `<s>_cover`: the share of those 135 minutes with a
  reading. A window under 80 % covered gives null values. The release's Libre column has a value every minute
  although the sensor reads every 15 minutes, so it is the release's interpolation, not 135 readings: said in the
  manifest.
- what the watch knew before the meal (the minutes before it, the meal's own minute not among them): `hr_pre30`, `mets_pre30`, `mets_pre120` (means; METs as the release gives
  them, x 10), `intensity_pre120` (Fitbit's intensity level, in the files that carry it instead of METs),
  `act_kcal_pre120` and `steps_pre120` (sums); and after it, `mets_post120` and `intensity_post120`, which a
  prediction made at the photo must not use (named `post` for that reason). The files differ in which of these
  columns they carry (column names are trimmed first); a feature whose column a file lacks is null, never another's
  value, and each participant's columns are in the manifest;
- `next_meal_min`: minutes to the next meal when under 120, else null: such a rise is not this meal's alone;
- `photo`: the meal-start photo's path under CGMACROS_DIR, `photo_exists`; the meal's `carbs`, `protein`, `fat`,
  `fiber`, `kcal`, `share_eaten` (labels for a photo model; never inputs to one meant to run from the photo);
- from `bio.csv`: `age`, `bmi`, `hba1c`, and `group` by HbA1c (ADA: under 5.7 % healthy, to 6.4 % prediabetes,
  6.5 % and above T2D; null without an HbA1c).

Written to OUT_DIR (new, never one a run reads): `meals.parquet` and `manifest.json`. The licence is non-commercial
and share-alike: research here, never a model we publish trained on it without reading it again.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import polars as pl

PRE, POST, MIN_COVER = 15, 120, 0.8
SENSORS = {"libre": "Libre GL", "dexcom": "Dexcom GL"}
# the participants' files differ: METs (x 10) in most, Fitbit's Intensity level in eleven, Steps instead of activity
# calories in one, no Amount Consumed in two. Each feature reads its own column and is null where a file lacks it;
# none stands in for another, since their scales differ
ACTIVITY = {"hr": "HR", "mets": "METs", "intensity": "Intensity", "act": "Calories (Activity)", "steps": "Steps"}


def group(hba1c: float | None) -> str | None:
    if hba1c is None or np.isnan(hba1c):
        return None
    return "healthy" if hba1c < 5.7 else ("prediabetes" if hba1c < 6.5 else "T2D")


def response(minutes: np.ndarray, glucose: np.ndarray, t0: int) -> dict:
    """Base, peak, rise, iAUC and coverage of one sensor around a meal at minute t0 (minutes on a 1-min grid)."""
    pre = glucose[(minutes > t0 - PRE) & (minutes <= t0)]
    post_mask = (minutes > t0) & (minutes <= t0 + POST)
    post_t, post = minutes[post_mask], glucose[post_mask]
    have_pre, have_post = pre[~np.isnan(pre)], ~np.isnan(post)
    cover = (len(have_pre) + int(have_post.sum())) / (PRE + POST)
    out = {"base": None, "peak": None, "rise": None, "iauc": None, "cover": cover}
    if cover < MIN_COVER or not len(have_pre) or not have_post.any():
        return out
    base = float(have_pre.mean())
    peak = float(post[have_post].max())
    above = np.clip(post[have_post] - base, 0, None)
    x = post_t[have_post] - t0
    iauc = float(np.sum((above[1:] + above[:-1]) / 2 * np.diff(x))) if len(x) > 1 else 0.0
    out.update(base=base, peak=peak, rise=peak - base, iauc=iauc)
    return out


def window_mean(minutes: np.ndarray, values: np.ndarray, start: int, end: int) -> float | None:
    """Mean over minutes in [start, end), nulls left out; None when none is there."""
    v = values[(minutes >= start) & (minutes < end)]
    v = v[~np.isnan(v)]
    return float(v.mean()) if len(v) else None


def window_sum(minutes: np.ndarray, values: np.ndarray, start: int, end: int) -> float | None:
    """Sum over minutes in [start, end); None when no minute there has a value (unknown, not 0)."""
    v = values[(minutes >= start) & (minutes < end)]
    v = v[~np.isnan(v)]
    return float(v.sum()) if len(v) else None


def meals(path: Path, subject: int, bio: dict) -> tuple[list[dict], dict]:
    df = pl.read_csv(path, infer_schema_length=None)
    df = df.rename({c: c.strip().lstrip("\ufeff") for c in df.columns})
    missing = sorted({"Timestamp", "Meal Type", *SENSORS.values()} - set(df.columns))
    if missing:
        raise SystemExit(f"{path}: no {missing}")
    df = df.with_columns(pl.col("Timestamp").str.to_datetime("%Y-%m-%d %H:%M:%S").alias("ts")).sort("ts")
    col = lambda name: df[name].cast(pl.Float64).to_numpy() if name in df.columns else np.full(df.height, np.nan)
    t = ((df["ts"] - df["ts"][0]).dt.total_minutes()).to_numpy().astype(np.int64)
    num = {k: col(c) for k, c in {**SENSORS, **ACTIVITY}.items()}
    layout = sorted(c for c in ACTIVITY.values() if c in df.columns) + (["Amount Consumed"] if "Amount Consumed" in df.columns else [])
    rows_meal = df.with_row_index("i").filter(pl.col("Meal Type").is_not_null())
    starts = t[rows_meal["i"].to_numpy()]
    out, flags = [], {"meals": rows_meal.height, "photo_missing": 0, "columns": layout}
    for k, row in enumerate(rows_meal.iter_rows(named=True)):
        t0 = int(starts[k])
        later = starts[starts > t0]
        nxt = int(later.min() - t0) if len(later) else None
        photo = row.get("Image path")
        exists = bool(photo) and (path.parent / photo).exists()
        flags["photo_missing"] += int(not exists)
        case = {"subject": subject, "meal": k, "time_of_day_h": row["ts"].hour + row["ts"].minute / 60,
                "meal_type": row["Meal Type"], "kcal": row["Calories"], "carbs": row["Carbs"], "protein": row["Protein"],
                "fat": row["Fat"], "fiber": row["Fiber"], "share_eaten": row.get("Amount Consumed"),
                "photo": f"{path.parent.name}/{photo}" if photo else None, "photo_exists": exists,
                "next_meal_min": nxt if nxt is not None and nxt < POST else None,
                "hr_pre30": window_mean(t, num["hr"], t0 - 30, t0), "mets_pre30": window_mean(t, num["mets"], t0 - 30, t0),
                "mets_pre120": window_mean(t, num["mets"], t0 - 120, t0),
                "intensity_pre120": window_mean(t, num["intensity"], t0 - 120, t0),
                "act_kcal_pre120": window_sum(t, num["act"], t0 - 120, t0), "steps_pre120": window_sum(t, num["steps"], t0 - 120, t0),
                "mets_post120": window_mean(t, num["mets"], t0 + 1, t0 + POST + 1),
                "intensity_post120": window_mean(t, num["intensity"], t0 + 1, t0 + POST + 1), **bio}
        for name in SENSORS:
            case.update({f"{name}_{key}": value for key, value in response(t, num[name], t0).items()})
        out.append(case)
    return out, flags


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--people", default="")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    files = sorted(args.src.glob("CGMacros-*/CGMacros-*.csv"))
    if not files:
        raise SystemExit(f"no CGMacros-*/CGMacros-*.csv under {args.src}")
    bio_table = pl.read_csv(args.src / "bio.csv", infer_schema_length=None)
    bio = {int(r["subject"]): {"age": r["Age"], "bmi": r["BMI"], "hba1c": r["A1c PDL (Lab)"], "group": group(r["A1c PDL (Lab)"])}
           for r in bio_table.iter_rows(named=True)}
    wanted = {int(p) for p in args.people.split(",")} if args.people else None
    rows, per = [], {}
    for f in files:
        subject = int(f.stem.split("-")[1])
        if wanted is not None and subject not in wanted:
            continue
        if subject not in bio:
            raise SystemExit(f"subject {subject} has no row in bio.csv")
        got, per[subject] = meals(f, subject, bio[subject])
        rows += got
        print(f"{subject}: {per[subject]}", flush=True)
    table = pl.DataFrame(rows, infer_schema_length=None)
    args.out.mkdir(parents=True, exist_ok=True)
    table.write_parquet(args.out / "meals.parquet")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    usable = {s: int(table[f"{s}_rise"].count()) for s in SENSORS}
    (args.out / "manifest.json").write_text(json.dumps({
        "source": str(args.src), "licence": "CC BY-NC-SA 4.0 (PhysioNet cgmacros 1.0.0): research; read again before publishing a model trained on it",
        "code": f"scripts/build_cgmacros_meals.py at {commit}", "window_min": {"pre": PRE, "post": POST, "min_cover": MIN_COVER},
        "note": "the release's Libre column has a value every minute; the sensor reads every 15 min, so those are the release's interpolation",
        "participants": len(per), "meals": table.height, "with_rise": usable,
        "followed_by_a_meal_within_120_min": int(table["next_meal_min"].count()),
        "groups": table.group_by("group").agg(pl.col("subject").n_unique().alias("people"), pl.len().alias("meals")).sort("group").to_dicts(),
        "per_participant": per}, indent=1, default=str) + "\n")
    print(json.dumps(usable))


if __name__ == "__main__":
    main()
