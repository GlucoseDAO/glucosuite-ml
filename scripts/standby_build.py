# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0", "python-calamine>=0.11"]
# ///
"""Build the standby-pilot inputs: minute heart rate and steps per person, dated illness events, and HUPA-UCM's
5-minute glucose with raw heart rate and steps.

    uv run --script scripts/standby_build.py stanford --out OUT --raw RAW [--sets stanford-phase1,stanford-phase2]
    uv run --script scripts/standby_build.py hupa --out OUT --raw RAW

RAW is the folder the datasets were downloaded to (or set STANDBY_RAW).

The datasets, their archives and their event tables are named in `scripts/standby_datasets.toml`.

`stanford` reads each person's files straight out of the release's zip (nothing is unpacked) and writes
`OUT/minutes/<set>/<person>.parquet`: one row per minute holding any reading, with `hr` (the mean of that minute's
heart-rate readings, bpm), `hr_n` (how many), `steps` (that minute's steps) and, where the release has sleep,
`asleep`. A minute without a reading is absent, never zero: the scorers read absence as missing data. Heart rates
outside 30 to 220 bpm are dropped and counted. Every day of every person is kept: nothing is cut to recent weeks.
`OUT/events.parquet` holds the dated illnesses of the papers' tables (symptom onset where given, the positive test
date always where given), `OUT/people.parquet` one row per person (set, device, days covered, minutes with heart
rate, events).

`hupa` writes `OUT/hupa/<person>.parquet` on a 5-minute grid over the span of the authors' Preprocessed file:
`glucose` is a raw sensor reading inside that 5 minutes (FreeStyle Libre history and scans, or the Medtronic
pump's sensor where that is what the authors used), NaN where there is none; `hr` and `hr_n` come from the raw
Fitbit heart files, `steps` from the raw Fitbit step files (NaN where the person has none that day); `basal`,
`bolus` and `carbs` come from Preprocessed. The authors' Preprocessed glucose and heart rate are interpolated, so
they are never used as values; Preprocessed glucose is only used to pick which raw glucose source the authors took
for each person (the one closest to it), and that choice is written to `OUT/hupa/sources.json`.

Each command writes `manifest.json` beside its output with the counts and every dropped-value reason, aggregated.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import multiprocessing  # spawn: a forked polars process can deadlock on its thread pool
import os
import re
import sys
import tomllib
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
DATASETS = HERE / "standby_datasets.toml"
#: The folder the datasets were downloaded to (their paths in standby_datasets.toml are relative to it): `--raw`, or
#: the STANDBY_RAW environment variable. No default: a wrong folder would only show up as missing files.
RAW_DEFAULT = Path(os.environ["STANDBY_RAW"]) if os.environ.get("STANDBY_RAW") else None
HR_MIN, HR_MAX = 30.0, 220.0


def datasets() -> dict:
    return tomllib.loads(DATASETS.read_text())["sets"]


# ---------------------------------------------------------------- Stanford: minutes per person

def parse_datetime(col: pl.Expr) -> pl.Expr:
    """Export times: "2027-05-19 00:00:14", with ".000" on some rows, or "2025-02-23 9:58:00 am" in some Apple
    Health exports (12-hour clock)."""
    text = col.str.strip_chars().str.to_uppercase()
    return (pl.when(text.str.ends_with("AM") | text.str.ends_with("PM"))
            .then(text.str.to_datetime("%Y-%m-%d %I:%M:%S %p", strict=False))
            .otherwise(text.str.slice(0, 19).str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False)))


def minute_hr(df: pl.DataFrame, reasons: Counter) -> pl.DataFrame:
    """Rows of (datetime string, heart rate) -> one row per minute: mean hr and count. Implausible rates are counted."""
    d = df.select(parse_datetime(pl.col("datetime")).alias("t"),
                  pl.col("heartrate").cast(pl.Float64, strict=False).alias("hr"))
    bad_t = d["t"].null_count()
    d = d.drop_nulls()
    out_of_range = d.filter((pl.col("hr") < HR_MIN) | (pl.col("hr") > HR_MAX)).height
    reasons["heart-rate row with an unreadable time"] += bad_t
    reasons[f"heart rate outside {HR_MIN:.0f}-{HR_MAX:.0f} bpm"] += out_of_range
    d = d.filter(pl.col("hr").is_between(HR_MIN, HR_MAX)).unique(["t", "hr"])
    return (d.group_by(pl.col("t").dt.truncate("1m").alias("minute"))
            .agg(pl.col("hr").mean().cast(pl.Float32), pl.len().cast(pl.Int16).alias("hr_n")))


def minute_steps(df: pl.DataFrame, reasons: Counter) -> pl.DataFrame:
    d = df.select(parse_datetime(pl.col("datetime")).alias("t"),
                  pl.col("steps").cast(pl.Float64, strict=False).alias("steps"))
    reasons["step row with an unreadable time or count"] += d.null_count().sum_horizontal().item()
    d = d.drop_nulls().filter(pl.col("steps") >= 0).unique(["t"])
    return d.group_by(pl.col("t").dt.truncate("1m").alias("minute")).agg(pl.col("steps").sum().cast(pl.Float32))


def minute_sleep(df: pl.DataFrame) -> pl.DataFrame:
    """Sleep stages (start, duration in s, stage) -> minutes with asleep True/False."""
    rows = []
    for t, dur, stage in df.select("datetime", "stage_duration", "stage").iter_rows():
        start = dt.datetime.strptime(t[:19], "%Y-%m-%d %H:%M:%S").replace(second=0)  # some rows carry ".000"
        asleep = str(stage).lower() not in ("wake", "awake", "restless")
        for k in range(max(1, int(round(float(dur) / 60)))):
            rows.append((start + dt.timedelta(minutes=k), asleep))
    if not rows:
        return pl.DataFrame(schema={"minute": pl.Datetime("us"), "asleep": pl.Boolean})
    d = pl.DataFrame(rows, schema={"minute": pl.Datetime("us"), "asleep": pl.Boolean}, orient="row")
    return d.group_by("minute").agg(pl.col("asleep").any())


def join_minutes(hr: pl.DataFrame, steps: pl.DataFrame, sleep: pl.DataFrame | None) -> pl.DataFrame:
    hr = hr.with_columns(pl.col("minute").cast(pl.Datetime("us")))
    steps = steps.with_columns(pl.col("minute").cast(pl.Datetime("us")))
    out = hr.join(steps, on="minute", how="full", coalesce=True)
    if sleep is not None and sleep.height:
        out = out.join(sleep.with_columns(pl.col("minute").cast(pl.Datetime("us"))), on="minute", how="full",
                       coalesce=True)
    return out.sort("minute")


def read_member(z: zipfile.ZipFile, name: str) -> pl.DataFrame | None:
    """One CSV of the zip, all columns as text; None for an empty file (the release has some)."""
    data = z.read(name)
    if not data.strip():
        return None
    try:
        return pl.read_csv(io.BytesIO(data), infer_schema=False)
    except pl.exceptions.NoDataError:
        return None


def stanford_members(archive: Path, layout: str) -> dict[str, dict]:
    """Person -> {device, hr: [members], steps: [...], sleep: [...]} from the zip's names."""
    people: dict[str, dict] = {}
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if n.endswith(".csv") and "__MACOSX" not in n]
    for n in names:
        base = n.rsplit("/", 1)[-1]
        if layout == "phase2":
            m = re.fullmatch(r"(P\d+)Orig_(Fitbit|NonFitbit)_(HR|ST)\.csv", base) or \
                re.fullmatch(r"Orig_(Fitbit|NonFitbit)_(HR|ST)\.csv", base)
            if m is None:
                continue
            person = n.split("/")[-2]
            device, kind = m.groups()[-2:]
            kind = {"HR": "hr", "ST": "steps"}[kind]
        else:
            m = re.fullmatch(r"([A-Z0-9]+?)(?:_\d)?_(hr|steps|sleep)(?:_longterm)?\.csv", base)
            if m is None:
                continue
            person, kind = m.groups()
            device = "Fitbit"
        p = people.setdefault(person, {"device": device, "hr": [], "steps": [], "sleep": []})
        p[kind].append(n)
    return people


def watch_rows(df: pl.DataFrame, reasons: Counter) -> pl.DataFrame:
    """An export naming a device per row (Apple Health): keep the watch's rows when there are any, so a phone's
    steps are not added to the watch's. An Apple step row spans seconds to minutes and is put in its start minute."""
    if "device" not in df.columns:
        return df
    watch = df.filter(pl.col("device").str.to_lowercase().str.contains("watch"))
    if watch.height:
        reasons["row from a device other than the watch, dropped"] += df.height - watch.height
        return watch
    return df


def build_person_safe(args: tuple) -> dict:
    """build_person, with a failure reported by reason in the manifest rather than ending the whole build."""
    try:
        return build_person(args)
    except Exception as e:  # noqa: BLE001: every failure is listed by person in the manifest
        return {"set": args[1], "person": args[2], "failed": f"{type(e).__name__}: {str(e)[:200]}", "reasons": {}}


def build_person(args: tuple) -> dict:
    archive, set_id, person, members, out_dir = args
    reasons: Counter = Counter()
    with zipfile.ZipFile(archive) as z:
        parts = {k: [read_member(z, n) for n in members[k]] for k in ("hr", "steps", "sleep")}
    for k, v in parts.items():
        reasons[f"empty {k} file"] += sum(x is None for x in v)
        parts[k] = [x for x in v if x is not None and x.height]
    hr_parts, st_parts, sl_parts = parts["hr"], parts["steps"], parts["sleep"]
    device_name = members["device"]
    if hr_parts and "device" in hr_parts[0].columns:
        counts = Counter(v for part in hr_parts for v in part["device"].to_list() if v)
        if counts:
            device_name = f"{members['device']}: {counts.most_common(1)[0][0]}"
    empty_hr = pl.DataFrame(schema={"minute": pl.Datetime("us"), "hr": pl.Float32, "hr_n": pl.Int16})
    empty_st = pl.DataFrame(schema={"minute": pl.Datetime("us"), "steps": pl.Float32})
    hr_parts = [watch_rows(p, reasons) for p in hr_parts]
    hr = (minute_hr(pl.concat([p.select("datetime", "heartrate") for p in hr_parts]), reasons)
          if hr_parts else empty_hr)
    if hr.height:
        # the same minute read from a short-term and a long-term file: keep the better-sampled one
        hr = hr.sort("hr_n", descending=True).unique("minute", keep="first")
    st_parts = [watch_rows(p.rename({"start_datetime": "datetime"}) if "start_datetime" in p.columns else p, reasons)
                for p in st_parts]
    st = minute_steps(pl.concat([p.select("datetime", "steps") for p in st_parts]), reasons) if st_parts else empty_st
    sl = minute_sleep(pl.concat(sl_parts)) if sl_parts else None
    m = join_minutes(hr, st, sl)
    path = out_dir / f"{person}.parquet"
    m.write_parquet(path)
    days = m["minute"].dt.date().n_unique() if m.height else 0
    return {"set": set_id, "person": person, "device": members["device"], "device_name": device_name,
            "first": m["minute"].min(), "last": m["minute"].max(), "days_with_data": days,
            "hr_minutes": int(m["hr"].is_not_null().sum()) if m.height else 0,
            "step_minutes": int(m["steps"].is_not_null().sum()) if m.height else 0,
            "has_sleep": sl is not None, "reasons": dict(reasons)}


DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def sheet_rows(path: Path, sheet: str) -> list[list]:
    """One sheet's rows. python-calamine 0.12 deprecates its merged-cell default, and 0.11 lacks the argument."""
    from python_calamine import CalamineWorkbook
    try:
        wb = CalamineWorkbook.from_path(str(path), load_merged_cells=False)
    except TypeError:
        wb = CalamineWorkbook.from_path(str(path))
    return wb.get_sheet_by_name(sheet).to_python()


def phase1_events(path: Path, sheet: str) -> pl.DataFrame:
    rows = sheet_rows(path, sheet)
    head = next(i for i, r in enumerate(rows) if r and r[0] == "ParticipantID")
    out = []
    for r in rows[head + 1:]:
        if not r or not r[0]:
            continue
        onsets = sorted(DATE_RE.findall(str(r[2] or "")))
        tests = sorted(DATE_RE.findall(str(r[3] or "")))
        out.append({"set": "stanford-phase1", "person": str(r[0]).strip(),
                    "kind": "COVID-19" if str(r[1]).strip() == "COVID-19" else "other illness",
                    "label": str(r[1]).strip(),
                    "onset": dt.date.fromisoformat(onsets[0]) if onsets else None,
                    "test_date": dt.date.fromisoformat(tests[0]) if tests else None})
    return pl.DataFrame(out, schema={"set": pl.String, "person": pl.String, "kind": pl.String, "label": pl.String,
                                     "onset": pl.Date, "test_date": pl.Date})


def phase2_events(path: Path, sheet: str) -> pl.DataFrame:
    rows = sheet_rows(path, sheet)
    out = []
    for r in rows[1:]:
        if not r or not r[0]:
            continue

        def day(v):
            m = DATE_RE.search(str(v or ""))
            return dt.date.fromisoformat(m.group(1)) if m else None
        out.append({"set": "stanford-phase2", "person": str(r[0]).strip(), "kind": "COVID-19",
                    "label": f"COVID-19 ({r[3]}, {r[4]})", "onset": day(r[2]), "test_date": day(r[1])})
    return pl.DataFrame(out, schema={"set": pl.String, "person": pl.String, "kind": pl.String, "label": pl.String,
                                     "onset": pl.Date, "test_date": pl.Date})


def events_table(raw: Path, sets: dict, chosen: list[str]) -> pl.DataFrame:
    parts = []
    for s in chosen:
        meta = sets[s]
        fn = phase1_events if meta["layout"] == "phase1" else phase2_events
        parts.append(fn(raw / meta["events_file"], meta["events_sheet"]))
    ev = pl.concat(parts)
    # the date an alert is judged against: symptom onset where the person gave one, else the positive test
    return ev.with_columns(pl.coalesce("onset", "test_date").alias("anchor"),
                           pl.when(pl.col("onset").is_not_null()).then(pl.lit("symptom onset"))
                           .otherwise(pl.lit("test date")).alias("anchor_kind"))


def cmd_stanford(a) -> None:
    sets = datasets()
    chosen = a.sets.split(",")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    workers = a.workers or len(os.sched_getaffinity(0))
    rows, reasons, failed = [], Counter(), []
    for s in chosen:
        meta = sets[s]
        archive = a.raw / meta["archive"]
        if not archive.is_file():
            raise SystemExit(f"{archive}: missing; fetch it from {meta['download']}")
        people = stanford_members(archive, meta["layout"])
        if a.only:
            people = {k: v for k, v in people.items() if k in set(a.only.split(","))}
        d = out / "minutes" / s
        d.mkdir(parents=True, exist_ok=True)
        jobs = [(archive, s, p, m, d) for p, m in sorted(people.items())]
        print(f"{s}: {len(jobs)} people, {workers} workers", flush=True)
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            for i, r in enumerate(ex.map(build_person_safe, jobs, chunksize=1)):
                reasons.update(r.pop("reasons"))
                if "failed" in r:
                    failed.append(r)
                    print(f"  FAILED {r['set']}/{r['person']}: {r['failed']}", flush=True)
                    continue
                rows.append(r)
                if (i + 1) % 100 == 0:
                    print(f"  {i + 1}/{len(jobs)}", flush=True)
    ev = events_table(a.raw, sets, chosen)
    ppl = pl.DataFrame(rows)
    n_ev = ev.group_by("set", "person").len("events")
    ppl = ppl.join(n_ev, on=["set", "person"], how="left").with_columns(pl.col("events").fill_null(0))
    missing = ev.join(ppl, on=["set", "person"], how="anti")
    ev = ev.join(ppl.select("set", "person", "device"), on=["set", "person"], how="left")
    ev.write_parquet(out / "events.parquet")
    ppl.write_parquet(out / "people.parquet")
    manifest = {"what": "standby-pilot minutes and events", "sets": chosen, "people": ppl.height,
                "people_by_device": dict(Counter(f"{r['set']} {r['device']}" for r in rows)),
                "events": ev.height, "events_without_wearable_files": missing.height,
                "events_by_anchor": dict(Counter(ev["anchor_kind"].to_list())),
                "dropped": dict(sorted(reasons.items())), "failed_people": failed, "code": code_commit()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    print(json.dumps(manifest, indent=1, default=str))


# ---------------------------------------------------------------- HUPA-UCM: raw glucose, raw Fitbit, 5-minute grid

TIME_FORMATS = ("%Y/%m/%d %H:%M", "%d/%m/%y %H:%M", "%d/%m/%Y %H:%M", "%d-%m-%Y %H:%M", "%Y-%m-%dT%H:%M:%S",
                "%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M")


def parse_time(s: str) -> dt.datetime | None:
    s = (s or "").strip()
    for f in TIME_FORMATS:
        try:
            return dt.datetime.strptime(s, f)
        except ValueError:
            pass
    return None


def parse_number(s: str | None) -> float | None:
    s = (s or "").strip().replace(",", ".")
    try:
        v = float(s)
    except ValueError:
        return None
    return v if np.isfinite(v) else None


def export_rows(path: Path) -> list[dict]:
    """A glucose export (Libre, Medtronic CareLink, Dexcom; ; , or tab separated, any line ending) -> dict rows
    under its last header line that names glucose and a time."""
    b = path.read_bytes()
    try:
        text = b.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = b.decode("latin-1")
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    rows, header, sep = [], None, ";"
    for ln in lines:
        low = ln.lower()
        if ("glucosa" in low or "sensor glucose" in low) and any(k in low for k in ("hora", "time", "sello", "marca temporal")):
            sep = max(";,\t", key=ln.count)
            header = [h.strip().strip('"').lstrip("﻿") for h in next(csv.reader([ln], delimiter=sep))]
            continue
        if header is None or not ln.strip():
            continue
        rows.append(dict(zip(header, next(csv.reader([ln], delimiter=sep)))))
    return rows


def _key(row: dict, *needles: str) -> str | None:
    for k in row:
        if any(n in k.lower() for n in needles):
            return k
    return None


def glucose_readings(path: Path) -> list[tuple[dt.datetime, float, str]]:
    """Every raw glucose reading of one export, with its source: libre (history and scans), medtronic, dexcom."""
    rows = export_rows(path)
    if not rows:
        return []
    r0, out = rows[0], []
    if _key(r0, "sensor glucose"):
        g = _key(r0, "sensor glucose")
        for r in rows:
            v = parse_number(r.get(g))
            t = parse_time(f"{(r.get('Date') or '').strip()} {(r.get('Time') or '').strip()}")
            if v and t:
                out.append((t, v, "medtronic"))
    elif _key(r0, "marca temporal"):
        tk, gk = _key(r0, "marca temporal"), _key(r0, "nivel de glucosa")
        for r in rows:
            v, t = parse_number(r.get(gk)), parse_time(r.get(tk) or "")
            if v and t:
                out.append((t, v, "dexcom"))
    else:
        tk = _key(r0, "hora", "sello de tiempo")
        keys = [k for k in (_key(r0, "histórico glucosa", "historial de glucosa"),
                            _key(r0, "glucosa leída", "escaneo de glucosa")) if k]
        for r in rows:
            t = parse_time(r.get(tk) or "")
            if t is None:
                continue
            for k in keys:
                v = parse_number(r.get(k))
                if v:
                    out.append((t, v, "libre"))
    return out


def fitbit_day_files(person_dir: Path, kind: str) -> pl.DataFrame:
    """Raw per-day Fitbit files (`<person>_heart_<date>.csv`: Time,Heart Rate; `_steps_`: dateTime,value) -> (t, value)."""
    parts = []
    for f in sorted((person_dir / "fitbit").glob(f"*_{kind}_????-??-??.csv")):
        day = re.search(r"(\d{4}-\d{2}-\d{2})\.csv$", f.name).group(1)
        d = pl.read_csv(f, infer_schema=False)
        if d.height == 0:
            continue
        tcol, vcol = d.columns[0], d.columns[1]
        parts.append(d.select((pl.lit(day + " ") + pl.col(tcol)).str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False)
                              .alias("t"), pl.col(vcol).cast(pl.Float64, strict=False).alias("v")).drop_nulls())
    if not parts:
        return pl.DataFrame(schema={"t": pl.Datetime("us"), "v": pl.Float64})
    return pl.concat(parts).with_columns(pl.col("t").cast(pl.Datetime("us")))


def choose_source(readings: pl.DataFrame, pre: pl.DataFrame) -> tuple[str | None, dict]:
    """The raw glucose source closest to the authors' interpolated series (median |difference| in the same 5 min)."""
    j = (readings.with_columns(pl.col("t").dt.truncate("5m").alias("time"))
         .join(pre.select("time", pl.col("glucose").alias("pre")), on="time", how="inner")
         .with_columns((pl.col("g") - pl.col("pre")).abs().alias("d")))
    stats = {r["src"]: {"matched": r["n"], "median_abs_diff": round(r["med"], 2)}
             for r in j.group_by("src").agg(pl.len().alias("n"), pl.col("d").median().alias("med")).iter_rows(named=True)}
    usable = {k: v for k, v in stats.items() if v["matched"] >= 50}
    if not usable:
        return None, stats
    return min(usable, key=lambda k: usable[k]["median_abs_diff"]), stats


def build_hupa_person(person_dir: Path, pre_path: Path, reasons: Counter) -> tuple[pl.DataFrame, dict]:
    pre = (pl.read_csv(pre_path, separator=";")
           .with_columns(pl.col("time").str.to_datetime("%Y-%m-%dT%H:%M:%S").cast(pl.Datetime("us"))))
    readings = []
    for f in sorted(person_dir.glob("*/*.csv")):
        if any(s in f.parent.name for s in ("free_style", "dexcom", "medtronic")):
            readings += glucose_readings(f)
    rd = pl.DataFrame(readings, schema={"t": pl.Datetime("us"), "g": pl.Float64, "src": pl.String}, orient="row")
    src, stats = choose_source(rd, pre)
    grid = pre.select("time", pl.col("basal_rate").alias("basal"), pl.col("bolus_volume_delivered").alias("bolus"),
                      pl.col("carb_input").alias("carbs"))
    if src is None:
        reasons["person with no raw glucose source matching Preprocessed"] += 1
        glu = pl.DataFrame(schema={"time": pl.Datetime("us"), "glucose": pl.Float64})
    else:
        g = rd.filter((pl.col("src") == src) & pl.col("g").is_between(20, 600))
        reasons["raw glucose outside 20-600 mg/dL"] += rd.filter((pl.col("src") == src) & ~pl.col("g").is_between(20, 600)).height
        glu = g.group_by(pl.col("t").dt.truncate("5m").alias("time")).agg(pl.col("g").mean().alias("glucose"))
    hr = fitbit_day_files(person_dir, "heart").filter(pl.col("v").is_between(HR_MIN, HR_MAX))
    hr5 = hr.group_by(pl.col("t").dt.truncate("5m").alias("time")).agg(pl.col("v").mean().alias("hr"),
                                                                        pl.len().alias("hr_n"))
    st = fitbit_day_files(person_dir, "steps")
    step_days = set(st["t"].dt.date().unique().to_list())
    st5 = st.group_by(pl.col("t").dt.truncate("5m").alias("time")).agg(pl.col("v").sum().alias("steps"))
    out = (grid.join(glu, on="time", how="left").join(hr5, on="time", how="left").join(st5, on="time", how="left")
           .with_columns(pl.col("hr_n").fill_null(0),
                         # a day with a step file and no steps in these 5 min is 0 steps; a day without one is unknown
                         pl.when(pl.col("time").dt.date().is_in(list(step_days)))
                         .then(pl.col("steps").fill_null(0.0)).otherwise(None).alias("steps"))
           .sort("time"))
    info = {"source": src, "sources": stats, "bins": out.height,
            "glucose_bins": int(out["glucose"].is_not_null().sum()), "hr_bins": int((out["hr_n"] > 0).sum()),
            "step_bins": int(out["steps"].is_not_null().sum()),
            "preprocessed_glucose_bins": int(pre["glucose"].is_not_null().sum())}
    return out, info


def cmd_hupa(a) -> None:
    meta = datasets()["hupa-ucm"]
    root = a.raw / meta["root"]
    if not root.is_dir():
        raise SystemExit(f"{root}: missing; fetch {meta['download']} and unzip it there")
    out = Path(a.out) / "hupa"
    out.mkdir(parents=True, exist_ok=True)
    reasons, infos = Counter(), {}
    for pre in sorted((root / "Preprocessed").glob("HUPA*.csv")):
        person = pre.stem
        if a.only and person not in a.only.split(","):
            continue
        d, info = build_hupa_person(root / "Raw_Data" / person, pre, reasons)
        d.write_parquet(out / f"{person}.parquet")
        infos[person] = info
        print(person, json.dumps({k: v for k, v in info.items() if k != "sources"}), flush=True)
    (out / "sources.json").write_text(json.dumps(infos, indent=1))
    manifest = {"what": "HUPA-UCM 5-minute grid, raw glucose and raw Fitbit", "people": len(infos),
                "source_by_person": {k: v["source"] for k, v in infos.items()},
                "dropped": dict(sorted(reasons.items())), "code": code_commit()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))


def code_commit() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stanford")
    s.add_argument("--sets", default="stanford-phase1,stanford-phase2")
    s.add_argument("--workers", type=int, default=0)
    h = sub.add_parser("hupa")
    for q in (s, h):
        q.add_argument("--out", required=True)
        q.add_argument("--raw", type=Path, default=RAW_DEFAULT, required=RAW_DEFAULT is None,
                       help="the datasets' download folder (default: $STANDBY_RAW)")
        q.add_argument("--only", default="", help="comma-separated people (a test)")
    a = p.parse_args()
    {"stanford": cmd_stanford, "hupa": cmd_hupa}[a.cmd](a)


if __name__ == "__main__":
    main()
