#!/usr/bin/env python3
"""Workshop scoring: every forecast file in a folder against the glucose that followed.

    python scripts/workshop_score.py FOLDER --nightscout https://example.org --token READ_TOKEN
    python scripts/workshop_score.py FOLDER --entries entries.json

Reads forecasts-*.csv as scripts/workshop_forecast.py writes them (name, origin, minutes, mgdl) and
scores each forecast whose time has come: the reading nearest that time, at most 2.5 minutes away.
Prints mean absolute error (mg/dL) and MARD (per cent of the true value) per name and horizon, and
adds "last value" on the same forecasts so everyone sees what repeating the present would score.
Only Python 3.11 or later is needed. Nothing is uploaded.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import os
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from workshop_forecast import parse_entries, read_nightscout

TOLERANCE = timedelta(seconds=150)
BASELINE = "last value"


def nearest(readings: list[tuple[datetime, float]], at: datetime) -> float | None:
    times = [time for time, _ in readings]
    index = bisect.bisect_left(times, at)
    best = min((i for i in (index - 1, index) if 0 <= i < len(readings)),
               key=lambda i: abs(times[i] - at), default=None)
    return readings[best][1] if best is not None and abs(times[best] - at) <= TOLERANCE else None


def load(folder: Path) -> list[tuple[str, datetime, int, float]]:
    rows = []
    for path in sorted(folder.glob("*.csv")):
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                try:
                    origin = datetime.fromisoformat(row["origin"])
                    value, minutes = float(row["mgdl"]), int(row["minutes"])
                except (KeyError, TypeError, ValueError):
                    continue
                if origin.tzinfo is None:
                    origin = origin.replace(tzinfo=timezone.utc)
                rows.append((row["name"].strip() or path.stem, origin, minutes, value))
    latest = {(name, origin, minutes): value for name, origin, minutes, value in rows}  # a repeat replaces
    return [(*key, value) for key, value in latest.items()]


def score(forecasts, readings) -> dict[tuple[str, int], dict]:
    table = defaultdict(lambda: dict(n=0, abs=0.0, ape=0.0))
    for name, origin, minutes, value in forecasts:
        truth = nearest(readings, origin + timedelta(minutes=minutes))
        if truth is None or not 20 <= value <= 600:
            continue
        present = nearest(readings, origin)
        for who, guess in ((name, value), (BASELINE, present)):
            if guess is None:
                continue
            if who == BASELINE and (BASELINE, origin, minutes) in table.setdefault("seen", set()):
                continue
            if who == BASELINE:
                table["seen"].add((BASELINE, origin, minutes))
            cell = table[(who, minutes)]
            cell["n"] += 1
            cell["abs"] += abs(guess - truth)
            cell["ape"] += abs(guess - truth) / truth
    table.pop("seen", None)
    return {key: dict(n=c["n"], mae=c["abs"] / c["n"], mard=100 * c["ape"] / c["n"]) for key, c in table.items() if c["n"]}


def render(result: dict[tuple[str, int], dict]) -> str:
    horizons = sorted({minutes for _, minutes in result})
    names = sorted({name for name, _ in result},
                   key=lambda n: (sum(result[(n, m)]["mard"] for m in horizons if (n, m) in result)
                                  / max(1, sum((n, m) in result for m in horizons))))
    width = max(len(n) for n in names) if names else 4
    lines = ["name".ljust(width) + "".join(f"   +{m} min: n  MAE  MARD%".rjust(28) for m in horizons)]
    for name in names:
        cells = [f"{c['n']:>4} {c['mae']:>6.1f} {c['mard']:>6.1f}".rjust(28) if (c := result.get((name, m))) else " " * 28
                 for m in horizons]
        lines.append(name.ljust(width) + "".join(cells))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", type=Path, help="Folder with forecasts-*.csv files")
    parser.add_argument("--nightscout", default=os.environ.get("NIGHTSCOUT_URL"))
    parser.add_argument("--token", default=os.environ.get("NIGHTSCOUT_TOKEN", ""))
    parser.add_argument("--entries", type=Path, help="Nightscout entries JSON instead of a live site")
    parser.add_argument("--hours", type=float, default=12, help="How far back to read the live site")
    args = parser.parse_args()
    if args.entries:
        readings = parse_entries(json.loads(args.entries.read_text()))
    elif args.nightscout:
        readings = read_nightscout(args.nightscout, args.token, args.hours)
    else:
        raise SystemExit("Pass --entries or --nightscout")
    result = score(load(args.folder), readings)
    print(render(result) if result else "No forecast has a reading at its time yet.")


if __name__ == "__main__":
    main()
