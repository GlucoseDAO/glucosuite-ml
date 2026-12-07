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
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import onnxruntime as ort
import polars as pl

STEP_MINUTES = 5
HORIZONS = (30, 60, 90, 120, 240, 360, 600)
CHANNELS = ("glucose_mgdl", "basal_u_per_h", "bolus_u", "carbs_g")
BASELINE = "last value"


def grid(person: pl.DataFrame) -> np.ndarray:
    """Rows to a (steps, 4) float32 array on a five-minute grid, NaN where the table has nothing."""
    minutes = (person["time"].dt.epoch("s").to_numpy() // 60).astype(np.int64)
    slot = np.rint((minutes - minutes[0]) / STEP_MINUTES).astype(np.int64)
    data = np.full((int(slot[-1]) + 1, 4), np.nan, dtype=np.float32)
    data[slot] = person.select(CHANNELS).to_numpy()
    return data


def masked_history(raw: np.ndarray, bridge: int, carry: int) -> tuple[np.ndarray, np.ndarray]:
    """The rule of `MaskedForecastHistory`: returns the prepared array and each step's stretch start
    (-1 before the first reading). Causal, so one pass serves every origin."""
    steps = len(raw)
    out = np.full((steps, 4), np.nan, dtype=np.float32)
    start_of = np.full(steps, -1, dtype=np.int64)
    glucose = np.where(np.isfinite(raw[:, 0]) & (raw[:, 0] > 0), raw[:, 0], np.nan)
    start, last = -1, -1
    basal, basal_at = np.nan, -carry - 1
    logged = [False, False]
    for i in range(steps):
        if np.isfinite(glucose[i]):
            if start < 0 or i - last - 1 > bridge:
                start = i
                basal, basal_at = np.nan, -carry - 1
                logged = [False, False]
            last = i
        if start < 0:
            continue
        start_of[i] = start
        out[i, 0] = glucose[i]
        if np.isfinite(raw[i, 1]):
            basal, basal_at = raw[i, 1], i
        if i - basal_at <= carry:
            out[i, 1] = basal
        for c in (2, 3):
            value = raw[i, c]
            if np.isfinite(value) and value > 0:
                logged[c - 2] = True
            if logged[c - 2]:
                out[i, c] = value if np.isfinite(value) else 0.0
    return out, start_of


def origins(prepared: np.ndarray, start_of: np.ndarray, chunk: int, stride: int, warm: int, horizon: int) -> np.ndarray:
    """Steps that end a stream chunk of their stretch, hold a reading, and have `warm` steps behind."""
    index = np.arange(len(prepared))
    since = index - start_of + 1
    keep = (start_of >= 0) & (since % chunk == 0) & (since % stride == 0) & (since >= warm)
    keep &= np.isfinite(prepared[:, 0]) & (index + horizon < len(prepared))
    return index[keep]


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
        result, wanted_set = {}, set(wanted.tolist())
        future = np.full((1, self.horizon, 4), np.nan, dtype=np.float32)
        valid = np.ones((1, self.chunk), dtype=bool)
        for start in np.unique(start_of[wanted]) if len(wanted) else []:
            end = int(wanted[start_of[wanted] == start].max())
            memory = {name: np.zeros((1, *shape), dtype=np.float32) for name, shape in self.memory.items()}
            for at in range(int(start), end + 1, self.chunk):
                feed = {"history": prepared[None, at:at + self.chunk], "valid": valid, **memory}
                memory = dict(zip(self.memory, self.history.run(self.outputs, feed)))
                origin = at + self.chunk - 1
                if origin in wanted_set:
                    tail = prepared[None, origin - self.tail + 1:origin + 1, 0]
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


def start_worker(bundles, threads, stride, warm):
    STATE.update(models=[(Path(b).parent.name[:48] + "@" + Path(b).name[:8], load(Path(b), threads)) for b in bundles],
                 stride=stride, warm=warm)


def run_person(item) -> list[dict]:
    subject, cohort, person = item
    raw = grid(person)
    models = STATE["models"]
    rule = next((m.meta for _, m in models), {})
    bridge = rule.get("history_bridge_steps") or rule.get("history_rule", {}).get("history_bridge_steps", 288)
    carry = rule.get("history_basal_carry_steps") or rule.get("history_rule", {}).get("history_basal_carry_steps", 24)
    prepared, start_of = masked_history(raw, bridge, carry)
    chunk = next((m.chunk for _, m in models if isinstance(m, Stream)), 12)
    longest = max(HORIZONS) // STEP_MINUTES
    wanted = origins(prepared, start_of, chunk, STATE["stride"], STATE["warm"], longest)
    truth = prepared[:, 0]
    rows = []
    began = time.time()
    for name, model in models:
        for row in score(truth, model.run(prepared, start_of, wanted), model.horizon):
            rows.append(dict(subject_id=subject, cohort=cohort, model=name, **row))
    last = {int(o): np.full(longest, truth[o]) for o in wanted}
    for row in score(truth, last, longest):
        rows.append(dict(subject_id=subject, cohort=cohort, model=BASELINE, **row))
    print(f"{cohort} person done: {len(wanted)} origins, {len(raw)} steps, {time.time() - began:.0f} s", flush=True)
    return rows


def summarise(rows: pl.DataFrame) -> pl.DataFrame:
    person = rows.with_columns(mae=pl.col("abs_sum") / pl.col("n"), mard=100 * pl.col("ape_sum") / pl.col("n"))
    return (person.group_by("model", "minutes")
            .agg(people=pl.col("subject_id").n_unique(), origins=pl.col("n").sum(), invalid=pl.col("invalid").sum(),
                 mae_pooled=pl.col("abs_sum").sum() / pl.col("n").sum(),
                 rmse_pooled=(pl.col("sq_sum").sum() / pl.col("n").sum()).sqrt(),
                 mard_pooled=100 * pl.col("ape_sum").sum() / pl.col("n").sum(),
                 mae_person_mean=pl.col("mae").mean(), mard_person_mean=pl.col("mard").mean())
            .sort("minutes", "model"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--set", type=Path, required=True, help="One role's Parquet file of a benchmark set")
    parser.add_argument("--bundle", type=Path, action="append", required=True, help="A downloaded bundle folder")
    parser.add_argument("--out", type=Path, required=True, help="Private results folder")
    parser.add_argument("--stride-steps", type=int, default=72, help="Steps between origins in a stretch (72 = 6 h)")
    parser.add_argument("--warm-steps", type=int, default=288, help="Steps of a stretch before its first origin")
    parser.add_argument("--people", type=int, help="Only the first N people, for a trial")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1, help="ONNX Runtime threads per worker")
    args = parser.parse_args()

    frame = pl.read_parquet(args.set)
    people = [(key[0], group["cohort"][0], group) for key, group in frame.group_by("subject_id", maintain_order=True)]
    people = people[:args.people] if args.people else people
    began = time.time()
    with Pool(args.workers, start_worker, (args.bundle, args.threads, args.stride_steps, args.warm_steps)) as pool:
        rows = [row for part in pool.imap_unordered(run_person, people) for row in part]
    table = pl.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    table.write_csv(args.out / "by_person.csv")
    summary = summarise(table)
    summary.write_csv(args.out / "summary.csv")
    (args.out / "run.json").write_text(json.dumps(dict(
        set=args.set.name, people=len(people), bundles=[b.parent.name + "@" + b.name for b in args.bundle],
        stride_steps=args.stride_steps, warm_steps=args.warm_steps, future="withheld",
        onnxruntime=ort.__version__, seconds=round(time.time() - began)), indent=2) + "\n")
    with pl.Config(tbl_rows=100, tbl_cols=12, tbl_width_chars=200):
        print(summary)


if __name__ == "__main__":
    main()
