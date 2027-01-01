# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["open-rppg==0.1.1", "jax[cpu]>=0.4.30,<0.5", "keras>=3.5,<3.12", "setuptools<81", "onnxruntime",
#                 "numpy>=1.26,<2", "scipy", "opencv-python-headless", "mediapipe==0.10.18"]
# ///
"""Heart rate from a phone's face video with each model of the open-rppg zoo, scored on MCD-rPPG as ME-rPPG was.

    uv run --script scripts/score_rppg_zoo_mcd.py boxes --mcd MCD_DIR --people 200 --out BOX_DIR [--workers 8]
    uv run --script scripts/score_rppg_zoo_mcd.py score --model NAME --boxes BOX_DIR --mcd MCD_DIR --out OUT_DIR [--workers 8]
    uv run --script scripts/score_rppg_zoo_mcd.py score --model ME-rPPG --me-rppg ME_RPPG_DIR --boxes BOX_DIR ... --save-pulse
    uv run --script scripts/score_rppg_zoo_mcd.py table OUT_DIR... --control CONTROL_DIR --out TABLE.csv

open-rppg 0.1.1 (Kegang Wang, MIT, https://github.com/KegangWangCCNU/open-rppg, on PyPI with its weights inside)
carries 15 weight files: eight architectures, each trained on PURE (`.pure`) or on RLAP (`.rlap`), FacePhys on RLAP
only. None was trained on MCD-rPPG, so every score here is on a dataset the model never saw.

`boxes` finds the face once per video, as `score_rppg_mcd.py` does with MediaPipe's face mesh (the box of its
landmarks, the last box kept on a frame with no face), and keeps only the boxes: `<person>_<step>.npz` with `box`
[frames, 4] (y0, y1, x0, x1; -1 before the first face) and `found` [frames]. The people are `score_rppg_mcd.py`'s:
`--people N` by seed 7, so 200 gives the same 200 as its run with pulse kept.

`score` reads each video again, crops each frame by its box, and gives the uint8 crop with the frame's wall-clock
time to the zoo's own `rppg.Model(NAME).update_face`, which resizes it to the model's input, puts frames on the
model's 30 Hz clock and runs it in its chunks. The raw pulse (`Model.bvp(raw=True)`: summed back for the models
that predict its change, TSCAN and EfficientPhys) is cut into 30 s windows against the fingertip PPG by
`score_rppg_mcd.cut_windows`, and scored by its summaries, so the numbers are comparable with ME-rPPG's on the same
people. The zoo's own face finder (BlazeFace) and its band-pass are not used: the face crop is the control's.

`table` puts the runs' scores.json beside the control's in one CSV, best mean error first.

Written to OUT_DIR: `windows.csv`, then `scores.json` (with the weight file's sha256 as the package holds it).
Safe to restart (the cluster's requeue partition preempts and starts a job again from the top): `boxes` reuses each
video's finished box file and writes `boxes.json` last; `score` writes both files whole, by rename, at its end. A
folder whose last file (`boxes.json`, `scores.json`) exists is a finished run and is left as it is; anything less is
a preempted run's and is redone or completed, never appended to.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from score_rppg_mcd import WINDOW_S, cut_windows, face_boxes_detector, pick, recording, rise  # noqa: E402
from score_rppg_ubfc import crop, face_boxes, summarise  # noqa: E402

MODELS = ["FacePhys.rlap", "ME-flow.rlap", "ME-flow.pure", "PhysMamba.pure", "PhysMamba.rlap", "RhythmMamba.rlap",
          "RhythmMamba.pure", "PhysFormer.pure", "PhysFormer.rlap", "TSCAN.rlap", "TSCAN.pure", "PhysNet.rlap",
          "PhysNet.pure", "EfficientPhys.pure", "EfficientPhys.rlap"]
WEIGHT_FILE = {"ME-flow.rlap": "ME.rlap", "ME-flow.pure": "ME.pure", "PhysNet.rlap": "physnet.rlap",
               "PhysNet.pure": "physnet.pure"}


FINDER_MESH, FINDER_ULTRA = "MediaPipe face mesh 0.10.18", "UltraFace {}"
ONNX_FLOW = "ME-flow.onnx"  # ME-flow as me_flow_onnx.py exports it, each frame with its own time step as in the app
OURS = "ME-rPPG"  # the model in our app's package: not in the zoo, run on the same boxes for a like-for-like pulse


def weight_name(model: str) -> str:
    """The weight file a zoo model name loads (`ME-flow.rlap` loads `ME.rlap.weights.h5`)."""
    if model not in MODELS:
        raise ValueError(f"{model!r} is not one of the zoo's models: {', '.join(MODELS)}")
    return f"{WEIGHT_FILE.get(model, model)}.weights.h5"


def video_path(mcd: Path, pid: str, step: str) -> Path:
    return mcd / "video" / f"{pid}_IriunWebcam_{step}.avi"


def box_info(video: Path, box: np.ndarray, fnd: np.ndarray) -> dict:
    lead = int(np.argmax(box[:, 0] >= 0)) if (box[:, 0] >= 0).any() else len(box)
    return {"video": video.name, "frames": int(len(box)), "before_first_face": lead, "without_face": int((~fnd).sum())}


def find_boxes(video: Path, out: Path, detector: Path | None = None) -> dict:
    """The face box of every frame of one video into `out` (npz); frames before the first face get -1. A file left
    by an earlier, preempted run is reused: it is written whole under a temporary name and only then renamed."""
    if out.is_file():
        d = np.load(out)
        return {**box_info(video, d["box"], d["found"]), "reused": True}
    boxes, found = [], []
    frames = (face_boxes_detector(video, detector, every_frame=True) if detector else face_boxes(video, every_frame=True))
    for _, box, f in frames:
        boxes.append((-1, -1, -1, -1) if box is None else box)
        found.append(f)
    box = np.array(boxes, np.int32).reshape(-1, 4)
    fnd = np.array(found, bool)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part.npz")
    np.savez_compressed(tmp, box=box, found=fnd)
    tmp.replace(out)
    return {**box_info(video, box, fnd), "reused": False}


def crops_from_boxes(video: Path, box: np.ndarray):
    """Yield (frame index, uint8 RGB crop) for each frame that has a box; frames past the boxes' end are dropped."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    k = 0
    while k < len(box):
        ok, frame = cap.read()
        if not ok:
            break
        if box[k, 0] >= 0:
            yield k, np.ascontiguousarray(crop(frame[:, :, ::-1], tuple(int(v) for v in box[k])))
        k += 1
    cap.release()


_MODEL = None


def on_clock(times: np.ndarray, crops, hz: float):
    """(tick number, crop) pairs on an even clock that starts at the first crop: open-rppg's own rule
    (`Model.update_face_resized`). A frame fills every tick due by 0.3 of a tick after its time, so a slow camera's
    frames repeat and a fast one's are dropped."""
    tick, t0 = 0, None
    for k, img in crops:
        if k >= len(times):
            break
        t0 = times[k] if t0 is None else t0
        while (tick - 0.3) / hz <= times[k] - t0:
            yield tick, img
            tick += 1


class MeRppg:
    """ME-rPPG, or a file with its contract (crop first, then the memory, the time step last; the pulse first, then the
    next memory), on one thread, giving the pulse `score_rppg_mcd.pulse_timed` gives."""

    clock_hz = 0.0  # 0: each frame as it comes, with its own time step; else the frames on an even clock

    def __init__(self, folder: Path, clock_hz: float = 0.0):
        import onnxruntime as ort
        self.clock_hz = clock_hz
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(folder / "model.onnx"), opts)
        names = [i.name for i in self.session.get_inputs()]
        self.crop, self.step = names[0], names[-1]
        self.state = {k: np.array(v, dtype=np.float32) for k, v in json.loads((folder / "state.json").read_text()).items()}
        if names[1:-1] != list(self.state):
            raise ValueError(f"{folder}: the file's inputs are not the crop, state.json's tensors in order and the time step")

    def pulse(self, times: np.ndarray, crops) -> tuple[np.ndarray, np.ndarray]:
        """The pulse of (frame index, uint8 crop) pairs, each given the time since the frame before it, and the frames' times."""
        import cv2
        if self.clock_hz:
            crops = iter(crops)
            first = next(crops, None)
            if first is None or first[0] >= len(times):
                return np.array([]), np.array([])
            crops = on_clock(times, itertools.chain([first], crops), self.clock_hz)
            length = int((times[-1] - times[first[0]]) * self.clock_hz) + 2
            times = times[first[0]] + np.arange(length) / self.clock_hz
        steps = np.diff(times, prepend=times[0] - np.median(np.diff(times)))
        state, out, kept = self.state, [], []
        for k, img in crops:
            if k >= len(times):
                break
            x = cv2.resize(img.astype("float32") / 255, (36, 36), interpolation=cv2.INTER_AREA)
            got = self.session.run(None, {self.crop: x[None, None], self.step: np.array([steps[k]], np.float32), **state})
            out.append(float(np.asarray(got[0]).ravel()[0]))
            kept.append(times[k])
            state = dict(zip(self.state, got[1:]))
        return np.array(out), np.array(kept)


def load_model(name: str, me_rppg: Path | None = None, clock_hz: float = 0.0):
    """One model per worker process, its threads cut to one, its first state kept to start each video afresh."""
    global _MODEL
    if name in (OURS, ONNX_FLOW):
        _MODEL = MeRppg(me_rppg, clock_hz)
        return
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    import rppg
    m = rppg.Model(name)
    m.face_resampling_threads = m.face_detection_threads = 1
    _MODEL = (m, m.state)


def zoo_pulse(times: np.ndarray, crops) -> tuple[np.ndarray, np.ndarray]:
    """The loaded zoo model's raw pulse for (frame index, crop) pairs at `times`, and the time of each sample: the zoo
    puts frame n of its 30 Hz clock at the first frame's time plus n / 30 s."""
    m, state0 = _MODEL
    m.state = state0  # a stateful model (ME, FacePhys) must not carry the last video into this one
    t0 = None
    with m:
        for k, img in crops:
            if k >= len(times):
                break
            t0 = times[k] if t0 is None else t0
            m.update_face(img, ts=float(times[k]))
    if t0 is None or not m.has_signal:
        return np.array([]), np.array([])
    bvp, _ = m.bvp(raw=True)
    bvp = np.asarray(bvp, float)
    return bvp, t0 + np.arange(len(bvp)) / m.fps


def score_video(mcd: Path, boxes: Path, pid: str, step: str, pulse_dir: Path | None = None) -> tuple[list[dict], float]:
    """One video's windows, and the worker's peak memory so far in GB (its high-water mark, which the job's memory
    must hold once per worker)."""
    import resource
    frame_t, ppg, ppg_t, bad = recording(mcd, pid, step)
    d = np.load(boxes / f"{pid}_{step}.npz")
    missed = int((~d["found"] & (d["box"][:, 0] >= 0)).sum())
    crops = crops_from_boxes(video_path(mcd, pid, step), d["box"])
    bvp, kept = _MODEL.pulse(frame_t, crops) if isinstance(_MODEL, MeRppg) else zoo_pulse(frame_t, crops)
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20  # ru_maxrss is in kB on Linux
    return cut_windows(pid, step, bvp, kept, missed, ppg, ppg_t, bad, pulse_dir), peak_gb


def memory_limit_gb(env: dict) -> float | None:
    """The job's memory in GB as SLURM states it (--mem, or --mem-per-cpu times the cores), None outside a job."""
    if env.get("SLURM_MEM_PER_NODE"):
        return int(env["SLURM_MEM_PER_NODE"]) / 1024
    if env.get("SLURM_MEM_PER_CPU") and env.get("SLURM_CPUS_PER_TASK"):
        return int(env["SLURM_MEM_PER_CPU"]) * int(env["SLURM_CPUS_PER_TASK"]) / 1024
    return None


def fit_workers(asked: int, limit_gb: float | None, gb_per_worker: float) -> int:
    """As many workers as asked, cut so that each has `gb_per_worker` of the job's memory (a jax model on the CPU
    holds a few GB, the Mamba models more: PhysMamba.pure with 16 workers in 48 GB was killed for memory). Refuses
    when the memory cannot hold even one."""
    if limit_gb is None:
        return asked
    fit = int(limit_gb // gb_per_worker)
    if fit < 1:
        raise SystemExit(f"the job's {limit_gb:.0f} GB cannot hold one worker of {gb_per_worker} GB: ask for more memory")
    return min(asked, fit)


def scores_of(rows: list[dict], name: str, extra: dict) -> dict:
    who = np.array([r["person"] for r in rows])
    s = {"model": name, **extra, "window_s": WINDOW_S,
         "heart_rate_bpm": summarise(np.array([r["hr_model"] for r in rows]), np.array([r["hr_truth"] for r in rows]), who),
         "rise_after_squats": rise(rows)}
    for step in ("before", "after"):
        sel = [r for r in rows if r["step"] == step]
        if sel:
            s[f"heart_rate_bpm_{step}"] = summarise(np.array([r["hr_model"] for r in sel]),
                                                    np.array([r["hr_truth"] for r in sel]),
                                                    np.array([r["person"] for r in sel]))
    return s


def within(rows: list[dict], bpm: float = 5.0) -> float:
    return float(np.mean([abs(r["hr_model"] - r["hr_truth"]) <= bpm for r in rows]))


def table(runs: list[Path], control: Path) -> list[dict]:
    """One row per run and one for the control, each scored on the people they share, best mean error first."""
    def load(d: Path):
        with (d / "windows.csv").open() as f:
            rows = [{**r, "hr_model": float(r["hr_model"]), "hr_truth": float(r["hr_truth"])} for r in csv.DictReader(f)]
        return json.loads((d / "scores.json").read_text())["model"], rows
    loaded = [load(d) for d in [control, *runs]]
    shared = set.intersection(*[{(r["person"], r["step"], r["window"]) for r in rows} for _, rows in loaded])
    out = []
    for k, (name, rows) in enumerate(loaded):
        rows = [r for r in rows if (r["person"], r["step"], r["window"]) in shared]
        s = scores_of(rows, name, {})
        h, ri = s["heart_rate_bpm"], s["rise_after_squats"]
        out.append({"model": name, "control": k == 0, "windows": h["windows"], "people": h["people"],
                    "mae": round(h["mae"], 2), "rmse": round(h["rmse"], 2), "pearson": round(h["pearson"], 3),
                    "bias": round(h["bias"], 2), "within_5_bpm": round(within(rows), 3),
                    "guess_mae": round(h["guess_mae"], 2), "rise_spearman": round(ri.get("spearman", float("nan")), 3),
                    "rise_share_rose": ri.get("share_model_rose_when_truth_rose")})
    return sorted(out, key=lambda r: r["mae"])


def write_rows(path: Path, rows: list[dict]):
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def pool(workers: int, init=None, initargs=()):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    return ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=init, initargs=initargs)


def finished(out: Path, marker: str) -> bool:
    """True when `out` already holds a finished run (its `marker` file, written last): a restart then leaves it as it
    is, since a run another reads is never written over. Anything else in `out` is a preempted run's and is redone."""
    if (out / marker).is_file():
        print(f"{out / marker} exists: this run finished before, nothing to do", flush=True)
        return True
    return False


def write_atomic(path: Path, text: str):
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(text)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("boxes", help="find the face box of every frame once")
    b.add_argument("--mcd", type=Path, required=True)
    b.add_argument("--people", type=int, default=0)
    b.add_argument("--detector", type=Path, help="an UltraFace ONNX file with box decoding (the app's face finder) "
                   "instead of MediaPipe's face mesh")
    b.add_argument("--rest", action="store_true", help="everyone the draw of --people leaves out, instead of the drawn")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--workers", type=int, default=1)
    s = sub.add_parser("score", help="score one zoo model on the boxed videos")
    s.add_argument("--model", required=True, choices=[*MODELS, OURS, ONNX_FLOW])
    s.add_argument("--me-rppg", type=Path, help=f"the folder with model.onnx and state.json, needed for {OURS} and {ONNX_FLOW}")
    s.add_argument("--clock-hz", type=float, default=0.0, help="put an ONNX model's frames on an even clock of this rate, "
                   "as open-rppg does at 30 for its own models (default: each frame with its own time step)")
    s.add_argument("--save-pulse", action="store_true", help="also write each video's window signals to OUT/pulse/")
    s.add_argument("--boxes", type=Path, required=True)
    s.add_argument("--mcd", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--gb-per-worker", type=float, default=4.0,
                   help="memory each worker needs; fewer workers are run when the job's memory holds fewer")
    s.add_argument("--limit", type=int, default=0, help="only the first N videos (a smoke test)")
    t = sub.add_parser("table", help="the runs beside the control, on the windows all share")
    t.add_argument("runs", type=Path, nargs="+")
    t.add_argument("--control", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.cmd == "boxes":
        if finished(args.out, "boxes.json"):
            return
        todo, recs, have = pick(args.mcd, args.people, args.rest)
        with pool(args.workers) as p:
            futs = [p.submit(find_boxes, video_path(args.mcd, pid, st), args.out / f"{pid}_{st}.npz", args.detector) for pid, st in todo]
            info = []
            for k, f in enumerate(futs):
                info.append(f.result())
                if k % 20 == 0:
                    print(f"{k + 1}/{len(todo)} videos", flush=True)
        write_atomic(args.out / "boxes.json", json.dumps({"people_seed7": args.people, "rest": args.rest, "face_finder":
                                                          FINDER_ULTRA.format(args.detector.name) if args.detector else FINDER_MESH,
                                                          "videos": len(todo),
                                                          "videos_missing": len(recs) - len(have), "per_video": info}, indent=1) + "\n")
    elif args.cmd == "score":
        if finished(args.out, "scores.json"):
            return
        meta = json.loads((args.boxes / "boxes.json").read_text())
        todo = sorted(tuple(Path(v["video"]).stem.replace("_IriunWebcam", "").split("_")) for v in meta["per_video"])
        if args.limit:
            todo = todo[:args.limit]
        if (args.model in (OURS, ONNX_FLOW)) != (args.me_rppg is not None):
            raise SystemExit(f"--me-rppg goes with --model {OURS} or {ONNX_FLOW}, and only with them")
        if args.clock_hz and not args.me_rppg:
            raise SystemExit("--clock-hz is for the ONNX models: the package's own models always run on its 30 Hz clock")
        import importlib.util
        wpath = (args.me_rppg / "model.onnx" if args.me_rppg else
                 Path(importlib.util.find_spec("rppg").origin).parent / "weights" / weight_name(args.model))
        pulse_dir = args.out / "pulse" if args.save_pulse else None
        from concurrent.futures.process import BrokenProcessPool
        limit = memory_limit_gb(os.environ)
        workers = fit_workers(args.workers, limit, args.gb_per_worker)
        if workers < args.workers:
            print(f"{args.model}: {workers} workers, not {args.workers}: the job's {limit:.0f} GB holds {workers} of "
                  f"{args.gb_per_worker} GB", flush=True)
        rows, peak, done = [], 0.0, 0
        with pool(workers, load_model, (args.model, args.me_rppg, args.clock_hz)) as p:
            futs = [p.submit(score_video, args.mcd, args.boxes, pid, st, pulse_dir) for pid, st in todo]
            try:
                for k, f in enumerate(futs):
                    part, gb = f.result()
                    rows += part
                    peak, done = max(peak, gb), k + 1
                    if k % 20 == 0:
                        print(f"{k + 1}/{len(todo)} videos, worker peak {peak:.1f} GB", flush=True)
            except BrokenProcessPool:
                raise SystemExit(f"{args.model}: a worker died without a word after {done} of {len(todo)} videos "
                                 f"({workers} workers, {args.gb_per_worker} GB each, the job's memory "
                                 f"{'unknown' if limit is None else f'{limit:.0f} GB'}, worker peak seen "
                                 f"{peak:.1f} GB). Most often the memory killer: give each worker more "
                                 f"(--gb-per-worker) or the job more --mem. Nothing was written; a rerun starts over.")
        if not rows:
            raise SystemExit("no windows scored")
        extra = {"package": "ME-rPPG at bec0855" if args.model == OURS else "open-rppg 0.1.1", "weights": wpath.name,
                 "weights_sha256": hashlib.sha256(wpath.read_bytes()).hexdigest(),
                 "face_finder": meta.get("face_finder", FINDER_MESH),  # boxes made before the choice existed are the mesh's
                 "dataset": "MCD-rPPG, phone camera (IriunWebcam, right side), fingertip PPG truth", "videos": len(todo),
                 "clock_hz": args.clock_hz or (None if args.me_rppg else 30.0), "workers": workers, "worker_peak_rss_gb": round(peak, 2),
                 "frames_without_face": int(sum({(r["person"], r["step"]): r["frames_without_face"] for r in rows}.values()))}
        sc = scores_of(rows, args.model, extra)
        args.out.mkdir(parents=True, exist_ok=True)
        write_rows(args.out / "windows.csv", rows)  # whole, replacing any a preempted run left; scores.json last
        write_atomic(args.out / "scores.json", json.dumps(sc, indent=1) + "\n")
        print(json.dumps(sc, indent=1))
    else:
        rows = table(args.runs, args.control)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        for r in rows:
            print(r)


if __name__ == "__main__":
    main()
