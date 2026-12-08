# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20"]
# ///
"""Cut BIG IDEAs glycemic-wearable into a 5-minute grid of glucose and wrist features, with forecast origins (RM8).

    uv run --script scripts/build_bigideas_cases.py --src BIG_IDEAS_DIR --out OUT_DIR [--people 001,002]

BIG_IDEAS_DIR is the unpacked PhysioNet release (`big-ideas-glycemic-wearable-1.1.3`: one folder per person with
Dexcom, Empatica E4 and food-log CSVs; ODC-By). Read where it lies; OUT_DIR is a new versioned folder, never one a
run reads. Written:

- `grid.parquet`: one row per person and 5-minute bin [t, t+5 min), from the first to the last Dexcom reading.
  `glucose` is the last Dexcom EGV reading in the bin; `carbs_g` the food log's total carbs of meals begun in it;
  from the wrist, `hr` (60 / mean beat interval), `rmssd_ms` (successive beat intervals inside the bin, only pairs
  of beats the E4 recorded back to back), `beats`, `eda`, `temp`, `acc_mean` and `acc_sd` (magnitude of the 32 Hz
  accelerometer). Nothing is filled: a bin with no reading stays null.
- `origins.parquet`: every full hour with a glucose reading and at least 24 h of the person's record before it,
  with `truth_30` to `truth_120` (glucose at +30 to +120 min, null where missing). The scorer reads the history
  from the grid up to and including the origin's bin, never after.
- `manifest.json`: source, licence, the code's commit, counts per person, and two checks of the clocks.

The Dexcom, food-log and E4 times are taken as one local clock: the release gives no time zone. The manifest
says how far that is checked: the glucose rise after logged meals (food log against Dexcom) and the hour of the
lowest heart rate (E4 against the day).
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import polars as pl

BIN = "5m"


def read_glucose(path: Path) -> pl.DataFrame:
    df = pl.read_csv(path, infer_schema_length=0)
    time_col = next(c for c in df.columns if c.startswith("Timestamp"))
    return (df.filter(pl.col("Event Type") == "EGV")
            .select(pl.col(time_col).str.to_datetime("%Y-%m-%d %H:%M:%S").alias("t"),
                    pl.col("Glucose Value (mg/dL)").cast(pl.Float64, strict=False).alias("glucose"))
            .drop_nulls().sort("t"))


def read_signal(path: Path, cols: list[str]) -> pl.LazyFrame:
    lf = pl.scan_csv(path, infer_schema_length=0)
    names = lf.collect_schema().names()
    rename = {n: n.strip().lstrip("﻿") for n in names}
    lf = lf.rename(rename)
    return lf.select(pl.col("datetime").str.to_datetime(strict=False).alias("t"),
                     *[pl.col(c).cast(pl.Float64, strict=False) for c in cols]).drop_nulls("t")


def wrist(folder: Path, pid: str) -> pl.DataFrame:
    ibi = (read_signal(folder / f"IBI_{pid}.csv", ["ibi"]).sort("t")
           .with_columns(gap=(pl.col("t") - pl.col("t").shift(1)).dt.total_microseconds() / 1e6,
                         prev=pl.col("ibi").shift(1))
           # back to back: the time since the previous beat equals this beat's interval (within 50 ms)
           .with_columns(sq=pl.when((pl.col("gap") - pl.col("ibi")).abs() < 0.05)
                         .then(((pl.col("ibi") - pl.col("prev")) * 1000) ** 2))
           .group_by_dynamic("t", every=BIN, closed="left")
           .agg(hr=60 / pl.col("ibi").mean(), rmssd_ms=pl.col("sq").mean().sqrt(), beats=pl.len()))
    eda = read_signal(folder / f"EDA_{pid}.csv", ["eda"]).sort("t").group_by_dynamic("t", every=BIN).agg(eda=pl.col("eda").mean())
    temp = read_signal(folder / f"TEMP_{pid}.csv", ["temp"]).sort("t").group_by_dynamic("t", every=BIN).agg(temp=pl.col("temp").mean())
    acc = (read_signal(folder / f"ACC_{pid}.csv", ["acc_x", "acc_y", "acc_z"]).sort("t")
           .with_columns(mag=(pl.col("acc_x") ** 2 + pl.col("acc_y") ** 2 + pl.col("acc_z") ** 2).sqrt())
           .group_by_dynamic("t", every=BIN).agg(acc_mean=pl.col("mag").mean(), acc_sd=pl.col("mag").std()))
    out = ibi.collect()
    for part in (eda, temp, acc):
        out = out.join(part.collect(), on="t", how="full", coalesce=True)
    return out.sort("t")


# Release 1.1.3's food log of person 003 has no header and 11 columns; read against its calories, the 9th is total
# carbs (gumdrops: 130 kcal, 33 g). Any other layout without a header is refused.
HEADERLESS_11 = ["date", "time", "time_begin", "logged_food", "amount", "unit", "searched_food", "calorie", "total_carb",
                 "sugar", "protein"]
HEADERLESS_READ: list[str] = []


def meals(path: Path) -> pl.DataFrame:
    df = pl.read_csv(path, infer_schema_length=0)
    if "time_begin" not in df.columns:
        if len(df.columns) != len(HEADERLESS_11):
            raise SystemExit(f"{path}: no header and {len(df.columns)} columns, a layout this script does not know")
        df = pl.read_csv(path, infer_schema_length=0, has_header=False, new_columns=HEADERLESS_11)
        HEADERLESS_READ.append(path.name)
        print(f"{path.name}: no header; read as {', '.join(HEADERLESS_11)}", flush=True)
    return (df.select(pl.col("time_begin").str.to_datetime(strict=False).alias("t"),
                      pl.col("total_carb").cast(pl.Float64, strict=False).alias("carbs_g"))
            .drop_nulls("t").fill_null(0.0))


def person_grid(folder: Path, pid: str) -> pl.DataFrame:
    g = read_glucose(folder / f"Dexcom_{pid}.csv")
    start, end = g["t"].min(), g["t"].max()
    grid = pl.DataFrame({"t": pl.datetime_range(start.replace(second=0, microsecond=0, minute=start.minute - start.minute % 5),
                                                end, "5m", eager=True)})
    glucose = g.sort("t").group_by_dynamic("t", every=BIN).agg(pl.col("glucose").last())
    carbs = meals(folder / f"Food_Log_{pid}.csv").sort("t").group_by_dynamic("t", every=BIN).agg(pl.col("carbs_g").sum())
    out = grid.join(glucose, on="t", how="left").join(carbs, on="t", how="left").join(wrist(folder, pid), on="t", how="left")
    return out.with_columns(pl.lit(pid).alias("person")).select("person", pl.exclude("person"))


def origins(grid: pl.DataFrame) -> pl.DataFrame:
    parts = []
    for (pid,), g in grid.group_by("person", maintain_order=True):
        first = g.filter(pl.col("glucose").is_not_null())["t"].min()
        lookup = g.select("t", "glucose")
        o = g.filter((pl.col("t").dt.minute() == 0) & pl.col("glucose").is_not_null()
                     & (pl.col("t") >= first + pl.duration(hours=24))).select("person", "t", "glucose")
        for h in (30, 60, 90, 120):
            o = o.join(lookup.rename({"glucose": f"truth_{h}"}).with_columns(pl.col("t") - pl.duration(minutes=h)), on="t", how="left")
        parts.append(o)
    return pl.concat(parts)


def checks(grid: pl.DataFrame) -> dict:
    """The clocks: glucose 60 min after a logged meal of 30 g or more against all other bins; hour of the lowest heart rate."""
    g = grid.sort("person", "t").with_columns(rise=pl.col("glucose").shift(-12).over("person") - pl.col("glucose"))
    after = g.filter(pl.col("carbs_g") >= 30)["rise"].drop_nulls()
    other = g.filter(pl.col("carbs_g").is_null())["rise"].drop_nulls()
    hourly = g.group_by(pl.col("t").dt.hour().alias("hour")).agg(pl.col("hr").mean()).drop_nulls().sort("hr")
    return {"meal_rise_60min_mg_dl": {"after_meals_30g": round(after.mean(), 1) if len(after) else None, "meals": len(after),
                                     "other_bins": round(other.mean(), 2) if len(other) else None},
            "lowest_mean_hr_hours": hourly["hour"].head(3).to_list()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--people", default="", help="comma-separated ids (default: every folder)")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    people = args.people.split(",") if args.people else sorted(p.name for p in args.src.iterdir() if p.is_dir() and p.name.isdigit())
    grids = []
    for pid in people:
        grids.append(person_grid(args.src / pid, pid))
        print(f"{pid}: {grids[-1].height} bins", flush=True)
    grid = pl.concat(grids, how="diagonal_relaxed")
    orig = origins(grid)
    args.out.mkdir(parents=True, exist_ok=True)
    grid.write_parquet(args.out / "grid.parquet")
    orig.write_parquet(args.out / "origins.parquet")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    per = grid.group_by("person").agg(bins=pl.len(), glucose=pl.col("glucose").count(), beats=pl.col("beats").sum(),
                                      eda=pl.col("eda").count(), meals=pl.col("carbs_g").count()).sort("person")
    manifest = {"source": str(args.src), "release": args.src.name, "licence": "ODC-By 1.0 (LICENSE.txt of the release)",
                "code": f"scripts/build_bigideas_cases.py at {commit}", "bin": "5 min, [t, t+5 min)",
                "clock": "Dexcom, food log and E4 taken as one local clock; the release names no time zone",
                "food_logs_without_header": {"files": HEADERLESS_READ, "read_as": HEADERLESS_11},
                "people": per.to_dicts(), "origins": orig.height,
                "origins_with_truth_120": orig["truth_120"].count(), "checks": checks(grid)}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str) + "\n")
    print(json.dumps({k: manifest[k] for k in ("origins", "origins_with_truth_120", "checks")}, indent=1))


if __name__ == "__main__":
    main()
