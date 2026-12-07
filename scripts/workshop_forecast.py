#!/usr/bin/env python3
"""Workshop starter: read the live glucose, forecast it, write the forecast down.

    python scripts/workshop_forecast.py --name ada --nightscout https://example.org --token READ_TOKEN

Needs only Python 3.11 or later, nothing to install. Each run reads the last six hours from a
Nightscout site, calls `forecast` below, and appends one line per horizon to forecasts-NAME.csv.
Change `forecast`; leave the rest. `scripts/workshop_score.py` scores the file once the forecast
times have passed. The glucose is a person's health data: keep it on your laptop, publish none of it.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HORIZONS = (30, 60, 120)  # minutes ahead


def forecast(readings: list[tuple[datetime, float]]) -> dict[int, float]:
    """`readings` are (time, mg/dL), oldest first, the last one at most a few minutes old.
    Return mg/dL for each horizon. This one repeats the last value: beat it."""
    latest = readings[-1][1]
    return {minutes: latest for minutes in HORIZONS}


def read_nightscout(base: str, token: str = "", hours: float = 6) -> list[tuple[datetime, float]]:
    since = int((datetime.now(timezone.utc).timestamp() - hours * 3600) * 1000)
    params = {"count": 1000, "find[date][$gte]": since} | ({"token": token} if token else {})
    url = base.rstrip("/") + "/api/v1/entries/sgv.json?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": "glucowatch-workshop"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return parse_entries(json.load(response))


def parse_entries(rows: list[dict]) -> list[tuple[datetime, float]]:
    points = {int(row["date"]): float(row["sgv"]) for row in rows
              if row.get("date") and row.get("sgv") and 20 <= float(row["sgv"]) <= 600}
    return [(datetime.fromtimestamp(ms / 1000, timezone.utc), value) for ms, value in sorted(points.items())]


def append(path: Path, name: str, origin: datetime, values: dict[int, float]) -> None:
    new = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(["name", "origin", "minutes", "mgdl"])
        for minutes, value in sorted(values.items()):
            writer.writerow([name, origin.isoformat(timespec="seconds"), minutes, round(float(value), 1)])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--name", required=True, help="Your name on the score table")
    parser.add_argument("--nightscout", default=os.environ.get("NIGHTSCOUT_URL"), help="Site address")
    parser.add_argument("--token", default=os.environ.get("NIGHTSCOUT_TOKEN", ""), help="Read-only token")
    parser.add_argument("--out", type=Path, help="Forecast file (default forecasts-NAME.csv)")
    args = parser.parse_args()
    if not args.nightscout:
        raise SystemExit("Pass --nightscout or set NIGHTSCOUT_URL")
    readings = read_nightscout(args.nightscout, args.token)
    if not readings:
        raise SystemExit("The site returned no glucose readings for the last six hours")
    origin, latest = readings[-1]
    values = forecast(readings)
    append(args.out or Path(f"forecasts-{args.name}.csv"), args.name, origin, values)
    print(f"{origin:%H:%M} UTC, glucose {latest:.0f} mg/dL ->", ", ".join(f"+{m} min: {v:.0f}" for m, v in sorted(values.items())))


if __name__ == "__main__":
    main()
