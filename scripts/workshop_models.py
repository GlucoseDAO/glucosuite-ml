#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "onnxruntime>=1.22", "polars>=1.0"]
# ///
"""Workshop: GlucoseDAO's two public models forecast the live glucose into the same CSV form.

    uv run scripts/workshop_models.py --nightscout https://example.org --token READ_TOKEN --out FOLDER

Reads the last three days of glucose from a Nightscout site, feeds KronLSTM R.80 and Timestral R.81
glucose only (no insulin, no meals, nothing announced), and appends each model's forecast to
FOLDER/forecasts-MODEL.csv, where scripts/workshop_score.py finds it beside the participants'.
The bundles are downloaded once from Hugging Face at pinned commits into data/output/, which git
ignores. Run it every few minutes during the day, or with --every 300 to keep it running.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np

from benchmark_heldout import STEP_MINUTES, Stream, Window, load, masked_history
from workshop_forecast import HORIZONS, append, parse_entries, read_nightscout

ROOT = Path(__file__).resolve().parents[1]
BUNDLES = {
    "KronLSTM R.80": ("GlucoseDao/WHAT_IF_FORECAST-KronLSTM-R.80-10h-planned_bolus-physio_consistency",
                      "dce2aea195aedd6cd750d813ca3506a1e35ecdc6", ("history.onnx", "decode.onnx", "onnx_meta.json")),
    "Timestral R.81": ("GlucoseDao/WHAT_IF_FORECAST-Timestral_28M-R.81-2h-announced_meals-physio_consistency",
                       "13bded1cc868e8e64009c36c0340fd1dd851ce8f", ("model.onnx", "onnx_meta.json")),
}
HOURS = 72


def bundle(name: str, cache: Path) -> Path:
    repo, commit, files = BUNDLES[name]
    folder = cache / repo.split("/")[1] / commit
    folder.mkdir(parents=True, exist_ok=True)
    for file in files:
        target = folder / file
        if not target.exists():
            request = urllib.request.Request(f"https://huggingface.co/{repo}/resolve/{commit}/{file}",
                                             headers={"User-Agent": "glucowatch-workshop"})
            with urllib.request.urlopen(request, timeout=600) as response:
                temporary = target.with_suffix(target.suffix + ".part")
                temporary.write_bytes(response.read())
                temporary.replace(target)
    return folder


def glucose_grid(readings) -> np.ndarray:
    """Readings to a (steps, 4) array ending at the latest one: glucose on a five-minute grid, the
    reading nearest each step within half a step, and the three therapy channels missing."""
    origin = readings[-1][0]
    steps = HOURS * 60 // STEP_MINUTES
    raw = np.full((steps, 4), np.nan, dtype=np.float32)
    for at, value in readings:
        behind = (origin - at).total_seconds() / 60 / STEP_MINUTES
        slot = steps - 1 - round(behind)
        if 0 <= slot < steps and abs(behind - round(behind)) <= 0.5:
            raw[slot, 0] = value
    return raw


def forecasts(models: dict, readings) -> dict[str, dict[int, float]]:
    raw = glucose_grid(readings)
    result = {}
    for name, model in models.items():
        bridge = model.meta.get("history_bridge_steps") or model.meta.get("history_rule", {}).get("history_bridge_steps", 288)
        carry = model.meta.get("history_basal_carry_steps") or model.meta.get("history_rule", {}).get("history_basal_carry_steps", 24)
        prepared, start_of = masked_history(raw, bridge, carry)
        origin = len(raw) - 1
        output = model.run(prepared, start_of, np.array([origin]))[origin]
        values = {m: float(output[m // STEP_MINUTES - 1]) for m in HORIZONS if m // STEP_MINUTES <= model.horizon}
        if all(np.isfinite(v) and 20 <= v <= 600 for v in values.values()):
            result[name] = values
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--nightscout", default=os.environ.get("NIGHTSCOUT_URL"))
    parser.add_argument("--token", default=os.environ.get("NIGHTSCOUT_TOKEN", ""))
    parser.add_argument("--entries", type=Path, help="Nightscout entries JSON instead of a live site")
    parser.add_argument("--out", type=Path, required=True, help="Folder the forecast files go to")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/output/prediction/workshop")
    parser.add_argument("--bundle", type=Path, action="append", help="Already downloaded bundle folder (repeatable)")
    parser.add_argument("--every", type=int, help="Repeat every N seconds")
    args = parser.parse_args()
    if not (args.entries or args.nightscout):
        raise SystemExit("Pass --entries or --nightscout")
    folders = {json.loads((b / "onnx_meta.json").read_text())["family_kind"]: b for b in args.bundle or []}
    kinds = {"KronLSTM R.80": "kronlstm", "Timestral R.81": "timestral"}
    models = {name: load(folders.get(kinds[name]) or bundle(name, args.cache), threads=2) for name in BUNDLES}
    args.out.mkdir(parents=True, exist_ok=True)
    last = None
    while True:
        readings = (parse_entries(json.loads(args.entries.read_text())) if args.entries
                    else read_nightscout(args.nightscout, args.token, HOURS))
        if readings and readings[-1][0] != last:
            last = readings[-1][0]
            for name, values in forecasts(models, readings).items():
                append(args.out / f"forecasts-{name.replace(' ', '-')}.csv", name, last, values)
                print(f"{last:%H:%M} UTC {name}:", ", ".join(f"+{m} min: {v:.0f}" for m, v in sorted(values.items())), flush=True)
        if not args.every:
            break
        time.sleep(args.every)


if __name__ == "__main__":
    main()
