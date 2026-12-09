# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0"]
# ///
"""PulseWatch's adjudicated 30-second watch PPG segments with their rhythm labels, for an AF detector's test (RM11).

    uv run --script scripts/build_pulsewatch_segments.py --src PULSEWATCH_SYNAPSE_DIR --out OUT_DIR [--subjects 002,003] [--workers 4]

PULSEWATCH_SYNAPSE_DIR holds the release as the authors shared it: `01_Clinical_Trial/` and `02_AF_Trial/` (one tar
of text files per subject), `03_Labels/` (one CSV per subject, `table_file_name`, `final_AF_GT_20230921`). Terms:
shared by the authors on request, no data licence (code MIT), so treated as restricted: read where it lies, OUT_DIR
stays on the cluster, nothing committed, only aggregates reported.

A labelled segment is the tar member `<table_file_name>.txt`: 1,500 samples of the watch's PPG at 50 Hz (30 s), one
number per line for the first subjects, three columns (time in ms, PPG, 0) from subject 035 on, four (time, PPG, a
small integer, time) in the AF trial's 4xx subjects, where almost all AF labels are. Labels,
as the authors' code reads them: 0 normal sinus rhythm, 1 AF, 2 PAC or PVC; the negative codes are not documented
in the release, so those segments are left out and counted by code. A segment given two different labels (918 of
394,019 keys, mostly 0 against 2, from several adjudicators' files; none involves AF) is left out and counted. A labelled segment the tars do not hold, or one
that is not 1,500 numbers, is left out and counted. Written: `segments.parquet` (subject, key, label, ppg as 1,500
float32) and `manifest.json`.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import tarfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl

SAMPLES = 1500
KEPT = {0, 1, 2}


def labels(folder: Path) -> tuple[dict[str, int], Counter]:
    """key -> label for every labelled segment; a key given two different labels is dropped and counted."""
    seen: dict[str, set[int]] = {}
    for f in sorted(folder.glob("*.csv")):
        for row in csv.DictReader(f.open()):
            value = row.get("final_AF_GT_20230921", "")
            if value not in ("", None):
                seen.setdefault(row["table_file_name"], set()).add(int(float(value)))
    out, notes = {}, Counter()
    for key, values in seen.items():
        if len(values) > 1:
            notes["conflicting labels"] += 1
        else:
            out[key] = values.pop()
    return out, notes


def ppg_values(text: bytes) -> np.ndarray | None:
    """The PPG of a segment file: one number per line (the first subjects), or the second of three columns (time in ms,
    PPG, 0; from subject 035 on) or of four (time, PPG, a small integer, time; the AF trial's 4xx subjects). None
    for any other layout or length."""
    lines = [line.split() for line in text.splitlines() if line.strip()]
    widths = {len(line) for line in lines}
    if len(lines) != SAMPLES or widths not in ({1}, {3}, {4}):
        return None
    values = np.array([line[0] if len(line) == 1 else line[1] for line in lines], dtype=np.float64)
    return values if np.isfinite(values).all() else None


def read_tar(item) -> tuple[list[dict], Counter]:
    path, wanted = item
    rows, notes = [], Counter()
    with tarfile.open(path, mode="r|*") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".txt"):
                continue
            key = Path(member.name).stem
            if key not in wanted:
                continue
            values = ppg_values(tar.extractfile(member).read())
            if values is None:
                notes["not 1500 finite samples in a known layout"] += 1
                continue
            rows.append({"subject": key[:3], "key": key, "label": wanted[key], "ppg": values.astype(np.float32)})
    return rows, notes


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--subjects", default="")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    all_labels, notes = labels(args.src / "03_Labels")
    codes = Counter(all_labels.values())
    kept = {k: v for k, v in all_labels.items() if v in KEPT}
    by_subject: dict[str, dict[str, int]] = {}
    for key, label in kept.items():
        by_subject.setdefault(key[:3], {})[key] = label
    wanted_subjects = set(args.subjects.split(",")) if args.subjects else set(by_subject)
    tars = sorted(p for trial in ("01_Clinical_Trial", "02_AF_Trial") for p in (args.src / trial).glob("*_final.tar")
                  if p.name[:3] in by_subject and p.name[:3] in wanted_subjects)
    rows = []
    with Pool(args.workers) as pool:
        for part, part_notes in pool.imap_unordered(read_tar, [(p, by_subject[p.name[:3]]) for p in tars]):
            rows += part
            notes.update(part_notes)
            print(f"{part[0]['subject'] if part else '?'}: {len(part)} segments", flush=True)
    wanted_keys = sum(len(by_subject[s]) for s in wanted_subjects if s in by_subject)
    notes["labelled but not in the tars"] = wanted_keys - len(rows) - notes["not 1500 finite samples in a known layout"]
    table = pl.DataFrame(rows, schema={"subject": pl.Utf8, "key": pl.Utf8, "label": pl.Int8,
                                       "ppg": pl.Array(pl.Float32, SAMPLES)}).sort("subject", "key")
    args.out.mkdir(parents=True, exist_ok=True)
    table.write_parquet(args.out / "segments.parquet")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    manifest = {"source": str(args.src), "terms": "shared by the authors on request; no data licence (code MIT): restricted, research only",
                "code": f"scripts/build_pulsewatch_segments.py at {commit}", "sample_rate_hz": 50, "seconds": 30,
                "labels": {"0": "normal sinus rhythm", "1": "AF", "2": "PAC or PVC"},
                "label_codes_in_release": {str(k): v for k, v in sorted(codes.items())},
                "segments": table.height, "subjects": table["subject"].n_unique(),
                "by_label": {str(k): v for k, v in sorted(Counter(table["label"].to_list()).items())},
                "left_out": dict(sorted(notes.items()))}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({k: manifest[k] for k in ("segments", "subjects", "by_label", "left_out")}))


if __name__ == "__main__":
    main()
