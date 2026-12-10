# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0"]
# ///
"""Capture-24 as 10 s windows of wrist acceleration at 25 Hz, one label each, for the wrist activity model.

    uv run --script scripts/build_capture24_windows.py --capture24 DIR --out OUT_DIR [--workers 4]

Capture-24 (Chan et al. 2024, CC BY 4.0): 151 people wearing an Axivity AX3 on the wrist for about a day, 100 Hz
x, y, z in g, each row annotated by camera with a compendium activity (`P001.csv.gz` ..., `annotation-label-
dictionary.csv`, `metadata.csv`). Labels:
- `eating`: an annotation naming compendium code 13030 or 13035 (eating sitting, eating standing);
- `unclear` and dropped: an annotation saying "with or without eating", and 9100 (family gathering "sitting eating
  relaxing talking"), since calling them eating or not would both be guesses;
- otherwise the annotation's `label:WillettsSpecific2018` class (sleep, sitting, standing, walking, bicycling,
  vehicle, household-chores, manual-work, sports, mixed-activity).
Capture-24 has no drinking annotation, so drinking is not a class.

Each 10 s window (1,000 rows) keeps only if every row has the same label and no value is missing; it is averaged
over blocks of 4 rows to 25 Hz (250 x 3), the rate a Wear OS watch reports. Written to OUT_DIR (new): `windows/
PNNN.npz` (x float16 [n, 250, 3] in g, label int8, start as ISO-8601 text), `index.parquet` (person, age band, sex,
windows per label), `labels.json` (the label order), and `manifest.json` with what was dropped, by reason.
"""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

WINDOW = 1000  # rows at 100 Hz
BLOCK = 4  # 100 Hz -> 25 Hz
EATING = re.compile(r"\b1303[05]\b")
UNCLEAR = re.compile(r"with or without eating|\b9100\b")


def label_map(dictionary: Path) -> tuple[dict[str, str], list[str]]:
    d = pl.read_csv(dictionary)
    out = {}
    for a, w in zip(d["annotation"], d["label:WillettsSpecific2018"]):
        out[a] = "unclear" if UNCLEAR.search(a) else "eating" if EATING.search(a) else w
    labels = sorted({v for v in out.values() if v != "unclear"})
    return out, labels


def person_windows(path: Path, mapping: dict[str, str], labels: list[str]):
    df = pl.read_csv(path, schema_overrides={"time": pl.Utf8, "annotation": pl.Utf8})
    lab = df["annotation"].replace_strict(mapping, default=None).to_list()
    xyz = df.select("x", "y", "z").to_numpy().astype(np.float32)
    times = df["time"].to_list()
    index = {l: k for k, l in enumerate(labels)}
    xs, ys, starts, dropped = [], [], [], {"mixed or unlabelled": 0, "unclear eating": 0, "missing values": 0}
    for s in range(0, len(df) - WINDOW + 1, WINDOW):
        w = lab[s:s + WINDOW]
        first = w[0]
        if first is None or any(v != first for v in w):
            dropped["mixed or unlabelled"] += 1
            continue
        if first == "unclear":
            dropped["unclear eating"] += 1
            continue
        block = xyz[s:s + WINDOW]
        if not np.isfinite(block).all():
            dropped["missing values"] += 1
            continue
        xs.append(block.reshape(WINDOW // BLOCK, BLOCK, 3).mean(1))
        ys.append(index[first])
        starts.append(times[s])
    x = np.stack(xs).astype(np.float16) if xs else np.zeros((0, WINDOW // BLOCK, 3), np.float16)
    return x, np.array(ys, dtype=np.int8), np.array(starts), dropped


def one(args):
    path, mapping, labels, out = args
    x, y, starts, dropped = person_windows(path, mapping, labels)
    np.savez_compressed(out / "windows" / f"{path.name.split('.')[0]}.npz", x=x, label=y, start=starts)
    return path.name.split(".")[0], np.bincount(y, minlength=len(labels)).tolist(), dropped


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--capture24", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    mapping, labels = label_map(args.capture24 / "annotation-label-dictionary.csv")
    people = sorted(args.capture24.glob("P[0-9][0-9][0-9].csv.gz"))
    if not people:
        raise SystemExit(f"no PNNN.csv.gz under {args.capture24}")
    (args.out / "windows").mkdir(parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(one, [(p, mapping, labels, args.out) for p in people]))
    meta = pl.read_csv(args.capture24 / "metadata.csv")
    counts = pl.DataFrame({"pid": [r[0] for r in results], **{l: [r[1][k] for r in results] for k, l in enumerate(labels)}})
    counts.join(meta, on="pid", how="left").sort("pid").write_parquet(args.out / "index.parquet")
    dropped = {}
    for _, _, d in results:
        for k, v in d.items():
            dropped[k] = dropped.get(k, 0) + v
    (args.out / "labels.json").write_text(json.dumps(labels) + "\n")
    (args.out / "manifest.json").write_text(json.dumps({
        "source": str(args.capture24), "people": len(results), "window_s": 10, "rate_hz": 100 // BLOCK,
        "windows_by_label": {l: int(counts[l].sum()) for l in labels}, "dropped": dropped,
        "eating": "compendium 13030 or 13035; 'with or without eating' and 9100 dropped as unclear"}, indent=1) + "\n")
    print(json.dumps({l: int(counts[l].sum()) for l in labels}), json.dumps(dropped))


if __name__ == "__main__":
    main()
