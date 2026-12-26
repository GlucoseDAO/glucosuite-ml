#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "onnxruntime>=1.22", "polars>=1.0"]
# ///
"""Score the current forecast bundles on a private benchmark set, the way the phone would feed them.

    uv run scripts/benchmark_heldout.py --set DIR/confirm_new.parquet --bundle R80_DIR --bundle R81_DIR --out DIR

The set comes from scripts/build_benchmark_set.py. Each bundle folder holds a `kronlstm` stream
bundle (history.onnx, decode.onnx, onnx_meta.json) or a `timestral` one (model.onnx, onnx_meta.json),
already downloaded. History is prepared by the masked-history rule of docs/model-contract.md, the
future is withheld (no announced meal, no planned dose: what the app sends today), and every model
is scored on the same origins, beside a last-value baseline. Nothing is fitted and nothing is
uploaded; results are per person and stay in --out.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import onnxruntime as ort
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

from forecast_history import HORIZONS, STEP_MINUTES, grid, masked_history, origin_clock, origins

BASELINE = "last value"


class Stream:
    def __init__(self, folder: Path, threads: int):
        self.meta = json.loads((folder / "onnx_meta.json").read_text())
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = threads
        self.history = ort.InferenceSession(str(folder / "history.onnx"), options, providers=["CPUExecutionProvider"])
        self.decode = ort.InferenceSession(str(folder / "decode.onnx"), options, providers=["CPUExecutionProvider"])
        self.chunk, self.tail = self.meta["chunk_steps"], self.meta["tail_steps"]
        self.horizon = self.meta["horizon_steps"]
        self.memory = {m["name"]: tuple(m["shape_after_batch"]) for m in self.meta["memory"]}
        self.outputs = [name + "_next" for name in self.memory]

    def run(self, prepared: np.ndarray, start_of: np.ndarray, wanted: np.ndarray) -> dict[int, np.ndarray]:
        """One pass over each stretch. The memory has read every step up to an origin when it is
        decoded; a chunk that ends at an origin is padded with steps marked not valid, as on the phone."""
        result = {}
        future = np.full((1, self.horizon, 4), np.nan, dtype=np.float32)
        for start in np.unique(start_of[wanted]) if len(wanted) else []:
            memory = {name: np.zeros((1, *shape), dtype=np.float32) for name, shape in self.memory.items()}
            at = int(start)
            for origin in np.sort(wanted[start_of[wanted] == start]).tolist():
                while at <= origin:
                    count = min(self.chunk, origin - at + 1)
                    history = np.full((1, self.chunk, 4), np.nan, dtype=np.float32)
                    history[0, :count] = prepared[at:at + count]
                    valid = np.arange(self.chunk)[None] < count
                    memory = dict(zip(self.memory, self.history.run(self.outputs, {"history": history, "valid": valid, **memory})))
                    at += count
                tail = np.full((1, self.tail), np.nan, dtype=np.float32)
                seen = prepared[max(int(start), origin - self.tail + 1):origin + 1, 0]
                tail[0, self.tail - len(seen):] = seen
                result[origin] = self.decode.run(None, {"glucose_tail": tail, "future": future, **memory})[0][0]
        return result


class Window:
    def __init__(self, folder: Path, threads: int):
        self.meta = json.loads((folder / "onnx_meta.json").read_text())
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = threads
        self.session = ort.InferenceSession(str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"])
        self.steps, self.horizon = self.meta["input_steps"], self.meta["horizon_steps"]
        self.names = [item["name"] for item in self.meta["inputs"]]

    def run(self, prepared: np.ndarray, start_of: np.ndarray, wanted: np.ndarray, batch: int = 16) -> dict[int, np.ndarray]:
        result = {}
        for first in range(0, len(wanted), batch):
            group = wanted[first:first + batch]
            history = np.full((len(group), self.steps, 4), np.nan, dtype=np.float32)
            for row, origin in enumerate(group):
                begin = max(int(start_of[origin]), int(origin) - self.steps + 1)
                history[row, self.steps - (origin - begin + 1):] = prepared[begin:origin + 1]
            future = np.full((len(group), self.horizon, 4), np.nan, dtype=np.float32)
            output = self.session.run(None, {self.names[0]: history, self.names[1]: future})[0]
            result.update({int(o): output[row] for row, o in enumerate(group)})
        return result


def load(folder: Path, threads: int):
    kind = json.loads((folder / "onnx_meta.json").read_text())["family_kind"]
    if kind == "kronlstm":
        return Stream(folder, threads)
    if kind == "timestral":
        return Window(folder, threads)
    raise SystemExit(f"{folder.name}: family {kind} is not run by this script")


def score(truth: np.ndarray, forecasts: dict[int, np.ndarray], horizon_steps: int) -> list[dict]:
    rows = []
    for minutes in HORIZONS:
        step = minutes // STEP_MINUTES
        if step > horizon_steps:
            continue
        pairs = [(forecast[step - 1], truth[origin + step]) for origin, forecast in forecasts.items()
                 if np.isfinite(truth[origin + step])]
        if not pairs:
            continue
        predicted, actual = np.array(pairs, dtype=np.float64).T
        error = predicted - actual
        rows.append(dict(minutes=minutes, n=len(pairs), abs_sum=float(np.abs(error).sum()),
                         sq_sum=float((error ** 2).sum()), ape_sum=float((np.abs(error) / actual).sum()),
                         invalid=int((~np.isfinite(predicted)).sum())))
    return rows


STATE: dict = {}


def start_worker(bundles, threads, stride, warm, keep=False):
    STATE.update(models=[(Path(b).parent.name[:48] + "@" + Path(b).name[:8], load(Path(b), threads)) for b in bundles],
                 stride=stride, warm=warm, keep=keep)


def predictions_frame(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows).sort("subject_id", "model", "time", "minutes")


def forecast_rows(subject: str, name: str, first, forecasts: dict[int, np.ndarray], horizon_steps: int) -> list[dict]:
    """One row per origin and horizon: the forecast itself, for a later model to read (--predictions)."""
    return [dict(subject_id=subject, model=name, time=first + np.timedelta64(int(origin) * STEP_MINUTES, "m"), minutes=minutes,
                 forecast=float(forecast[minutes // STEP_MINUTES - 1]))
            for origin, forecast in forecasts.items() for minutes in HORIZONS if minutes // STEP_MINUTES <= horizon_steps]


def given_origins(person: pl.DataFrame, targets: pl.DataFrame, prepared: np.ndarray, start_of: np.ndarray):
    """Origins and answers from a targets table (`time`, `target_30` ...): the truth array holds only
    those answers, so nothing hidden in the table is read."""
    first = int(person["time"].dt.epoch("s")[0]) // 60
    slot = np.rint((targets["time"].dt.epoch("s").to_numpy() // 60 - first) / STEP_MINUTES).astype(np.int64)
    longest = max(HORIZONS) // STEP_MINUTES
    truth = np.full(len(prepared) + longest + 1, np.nan, dtype=np.float32)
    usable = (slot >= 0) & (slot < len(prepared))
    usable[usable] &= (start_of[slot[usable]] >= 0) & np.isfinite(prepared[slot[usable], 0])
    for name in targets.columns:
        if name.startswith("target_"):
            truth[slot[usable] + int(name.removeprefix("target_")) // STEP_MINUTES] = targets[name].to_numpy()[usable]
    return slot[usable], truth, int((~usable).sum())


def run_person(item) -> tuple[list[dict], list[dict]]:
    subject, cohort, person, targets = item
    raw = grid(person)
    models = STATE["models"]
    rule = next((m.meta for _, m in models), {})
    bridge = rule.get("history_bridge_steps") or rule.get("history_rule", {}).get("history_bridge_steps", 288)
    carry = rule.get("history_basal_carry_steps") or rule.get("history_rule", {}).get("history_basal_carry_steps", 24)
    prepared, start_of = masked_history(raw, bridge, carry)
    chunk = next((m.chunk for _, m in models if isinstance(m, Stream)), 12)
    longest = max(HORIZONS) // STEP_MINUTES
    if targets is None:
        wanted, truth, dropped = origins(prepared, start_of, chunk, STATE["stride"], STATE["warm"], longest), prepared[:, 0], 0
    else:
        wanted, truth, dropped = given_origins(person, targets, prepared, start_of)
    rows, kept = [], []
    began = time.time()
    first = origin_clock(person["time"][0])
    for name, model in models:
        forecasts = model.run(prepared, start_of, wanted)
        for row in score(truth, forecasts, model.horizon):
            rows.append(dict(subject_id=subject, cohort=cohort, model=name, **row))
        if STATE.get("keep"):
            kept += forecast_rows(subject, name, first, forecasts, model.horizon)
    last = {int(o): np.full(longest, prepared[o, 0]) for o in wanted}
    for row in score(truth, last, longest):
        rows.append(dict(subject_id=subject, cohort=cohort, model=BASELINE, **row))
    print(f"{cohort} person done: {len(wanted)} origins, {dropped} given origins unusable, {len(raw)} steps, "
          f"{time.time() - began:.0f} s", flush=True)
    return rows, kept


def summarise(rows: pl.DataFrame) -> pl.DataFrame:
    person = rows.with_columns(mae=pl.col("abs_sum") / pl.col("n"), mard=100 * pl.col("ape_sum") / pl.col("n"))
    return (person.group_by("model", "minutes")
            .agg(people=pl.col("subject_id").n_unique(), origins=pl.col("n").sum(), invalid=pl.col("invalid").sum(),
                 mae_pooled=pl.col("abs_sum").sum() / pl.col("n").sum(),
                 rmse_pooled=(pl.col("sq_sum").sum() / pl.col("n").sum()).sqrt(),
                 mard_pooled=100 * pl.col("ape_sum").sum() / pl.col("n").sum(),
                 mae_person_mean=pl.col("mae").mean(), mard_person_mean=pl.col("mard").mean())
            .sort("minutes", "model"))


def read_set(set_path: Path, targets_path: Path | None) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
    """The people's rows, and the answers per person when a targets table is given.

    Two kinds of targets table are read. One cut by `build_forecast_cases.py` already names the
    people of a built set (`subject_id`, `time`), and the set is read as it stands. One in the
    MetaboNet layout (`id`, `source_file`, `date`) comes with the raw table instead, which is
    converted here the way `build_benchmark_set.py` converts it.
    """
    if targets_path is None:
        return pl.read_parquet(set_path), {}
    targets = pl.read_parquet(targets_path)
    if {"subject_id", "time"} <= set(targets.columns):
        frame = pl.read_parquet(set_path)
    else:
        from build_benchmark_set import COLUMNS
        subject = pl.col("source_file") + pl.lit(":") + pl.col("id").cast(pl.Utf8)
        frame = (pl.scan_parquet(set_path)
                 .select(subject.alias("subject_id"), pl.col("source_file").alias("cohort"), pl.col("date").alias("time"),
                         *(expr.cast(pl.Float32).alias(name) for name, expr in COLUMNS.items()))
                 .sort("subject_id", "time").collect())
        targets = targets.with_columns(subject.alias("subject_id"), pl.col("date").alias("time"))
    return frame, {key[0]: group for key, group in targets.group_by("subject_id")}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--set", type=Path, required=True, help="One role's Parquet file of a benchmark set, "
                        "or with --targets a table in the MetaboNet layout")
    parser.add_argument("--targets", type=Path, help="Origins and answers (id, source_file, date, target_30 ...): "
                        "score these instead of origins cut from the set")
    parser.add_argument("--bundle", type=Path, action="append", required=True, help="A downloaded bundle folder")
    parser.add_argument("--out", type=Path, required=True, help="Private results folder")
    parser.add_argument("--stride-steps", type=int, default=72, help="Steps between origins in a stretch (72 = 6 h)")
    parser.add_argument("--warm-steps", type=int, default=288, help="Steps of a stretch before its first origin")
    parser.add_argument("--people", type=int, help="Only the first N people, for a trial")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1, help="ONNX Runtime threads per worker")
    parser.add_argument("--predictions", action="store_true", help="Also write each model's forecast per origin and "
                        "horizon to predictions.parquet (subject_id, model, time, minutes, forecast)")
    args = parser.parse_args()

    frame, answers = read_set(args.set, args.targets)
    people = [(key[0], group["cohort"][0], group, answers.get(key[0]))
              for key, group in frame.group_by("subject_id", maintain_order=True) if not args.targets or key[0] in answers]
    people = people[:args.people] if args.people else people
    began = time.time()
    with Pool(args.workers, start_worker, (args.bundle, args.threads, args.stride_steps, args.warm_steps, args.predictions)) as pool:
        parts = list(pool.imap_unordered(run_person, people))
    rows = [row for part, _ in parts for row in part]
    table = pl.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.predictions:
        predictions_frame([row for _, kept in parts for row in kept]).write_parquet(args.out / "predictions.parquet")
    table.write_csv(args.out / "by_person.csv")
    summary = summarise(table)
    summary.write_csv(args.out / "summary.csv")
    (args.out / "run.json").write_text(json.dumps(dict(
        set=args.set.name, targets=args.targets.name if args.targets else None, people=len(people), bundles=[b.parent.name + "@" + b.name for b in args.bundle],
        stride_steps=args.stride_steps, warm_steps=args.warm_steps, future="withheld",
        onnxruntime=ort.__version__, seconds=round(time.time() - began)), indent=2) + "\n")
    with pl.Config(tbl_rows=100, tbl_cols=12, tbl_width_chars=200):
        print(summary)


if __name__ == "__main__":
    main()
