# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["onnxruntime", "numpy>=1.26,<2", "scipy", "opencv-python-headless", "mediapipe==0.10.18"]
# ///
"""Heart rate from a phone's face video with ME-rPPG, scored on MCD-rPPG, a dataset it never trained on.

    uv run --script scripts/score_rppg_mcd.py --model ME_RPPG_DIR --mcd MCD_DIR --out OUT_DIR [--people 100] [--workers 8]

MCD-rPPG (Egorov et al. 2025, CC BY 4.0, https://huggingface.co/datasets/kyegorov/mcd_rppg): 600 people filmed for
3 minutes at rest and again after 15 squats, by three cameras at once; here only the phone (`IriunWebcam`, a phone used
as a webcam, from the right side). Truth is the fingertip PPG at 100 Hz (`ppg/<id>_<step>.PW`: value, wall-clock time),
matched to the video by the wall-clock time of every frame (`meta/<id>_IriunWebcam_<step>.txt`); the release's own
`ppg_sync/` is not used. `db.csv` lists the recordings.

The face crop and the model are `score_rppg_ubfc.py`'s (ME-rPPG at bec0855, MIT), fed each frame's real time step.
The model's pulse is put on a 30 Hz grid by the frames' times, then cut into 30 s windows, as is the PPG. Per window,
heart rate is the Welch peak between 30 and 180 bpm of each. Reported, as in the UBFC scorer: mean absolute error,
root mean square error, Pearson r and bias over windows, beside guessing the mean of everyone else's windows; and how
well the model sees the rise after squats: per person, the after-minus-before change of the mean heart rate, model
against truth (Spearman, and the share where both say it rose). `--people N` takes N people by seed 7, both recordings
each; frames without a face found are counted per video.

Written to OUT_DIR (new): `windows.csv`, `scores.json`; with `--save-pulse`, `pulse/<id>_<step>.npz` too (the model's
pulse and the fingertip PPG of each window on the 30 Hz grid, for a quality check built afterwards). Phone camera, at a side angle, in a lab: not a selfie in a
kitchen; said in the scores.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from score_rppg_ubfc import face_crops, heart_rate, summarise  # noqa: E402

WINDOW_S, GRID_HZ = 30.0, 30.0


def clock(path: Path, column: int) -> tuple[np.ndarray, np.ndarray, int]:
    """(values, seconds since midnight, lines skipped) from a file of `<value> <date> <time>` or `<index> <date> <time>`
    lines. A line whose time does not parse is skipped and counted: the release has one with two readings glued
    together (`14:13:38.50305:19.096786`)."""
    vals, secs, bad = [], [], 0
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            t = datetime.fromisoformat(f"{parts[1]} {parts[2]}")  # a time on a whole second is printed without its fraction
            v = float(parts[column])
        except ValueError:
            bad += 1
            continue
        vals.append(v)
        secs.append(t.hour * 3600 + t.minute * 60 + t.second + t.microsecond / 1e6)
    return np.array(vals), np.array(secs), bad


def on_grid(t: np.ndarray, x: np.ndarray, start: float, end: float, hz: float = GRID_HZ) -> np.ndarray:
    """x sampled at times t, linearly interpolated onto a uniform grid from start to end."""
    grid = np.arange(start, end, 1 / hz)
    return np.interp(grid, t, x)


FACE_MIN_SCORE = 0.7


def best_box(scores: np.ndarray, boxes: np.ndarray, h: int, w: int, min_score: float = FACE_MIN_SCORE):
    """UltraFace's most confident face as (y0, y1, x0, x1) pixels inside an h x w frame, or None below MIN_SCORE.
    `scores` [1, K, 2] (background, face) and `boxes` [1, K, 4] (x0, y0, x1, y1 as shares of the frame)."""
    face = scores[0, :, 1]
    k = int(np.argmax(face))
    if face[k] < min_score:
        return None
    if np.abs(boxes[0, k] - 0.5).max() > 1.0:
        raise ValueError(f"box {boxes[0, k].round(3).tolist()} is far outside the frame: this detector gives undecoded "
                         "offsets (UltraFace's `_simplified` export does); use the export with its box decoding")
    x0, y0, x1, y1 = np.clip(boxes[0, k], 0.0, 1.0)
    box = (round(y0 * h), round(y1 * h), round(x0 * w), round(x1 * w))
    return box if box[1] > box[0] and box[3] > box[2] else None


def face_boxes_detector(video: Path, detector: Path, every_frame: bool = False):
    """Yield (RGB uint8 frame, box, found) per frame from the first face found on, the face found by an UltraFace ONNX
    file: the frame resized to 320 x 240, (x - 127) / 128, the most confident face at 0.7 or more; with none, the last
    box is kept, as the MediaPipe path does. With `every_frame`, the frames before the first face too, with box None."""
    import cv2
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(detector), opts)
    cap = cv2.VideoCapture(str(video))
    box = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = frame[:, :, ::-1]
        h, w = rgb.shape[:2]
        x = (cv2.resize(rgb, (320, 240)).astype(np.float32) - 127.0) / 128.0
        scores, boxes = sess.run(None, {"input": x.transpose(2, 0, 1)[None]})
        found_box = best_box(scores, boxes, h, w)
        if found_box is not None:
            box = found_box
        if box is None and not every_frame:
            continue
        yield rgb, box, found_box is not None
    cap.release()


def face_crops_detector(video: Path, detector: Path):
    """Yield (36x36x3 float32 RGB crop, found) per frame, UltraFace's box as given, resized with area averaging."""
    import cv2
    for rgb, (y0, y1, x0, x1), found in face_boxes_detector(video, detector):
        img = rgb[y0:y1, x0:x1].astype("float32") / 255
        yield cv2.resize(img, (36, 36), interpolation=cv2.INTER_AREA), found


def pulse_timed(model_dir: Path, video: Path, times: np.ndarray, detector: Path | None = None):
    """ME-rPPG's pulse per frame, each frame given its own time step; returns (pulse, frame times kept, missed)."""
    import onnxruntime as ort
    session = ort.InferenceSession(str(model_dir / "model.onnx"))
    state = {k: np.array(v, dtype=np.float32) for k, v in json.loads((model_dir / "state.json").read_text()).items()}
    names = list(state)
    out, kept, missed = [], [], 0
    steps = np.diff(times, prepend=times[0] - np.median(np.diff(times)))
    crops = face_crops(video) if detector is None else face_crops_detector(video, detector)
    for k, (img, found) in enumerate(crops):
        if k >= len(times):
            break
        missed += not found
        result = session.run(None, {"arg_0.1": img[None, None], "onnx::Mul_37": np.array([steps[k]], dtype=np.float32), **state})
        out.append(float(np.asarray(result[0]).ravel()[0]))
        kept.append(times[k])
        state = dict(zip(names, result[1:]))
    return np.array(out), np.array(kept), missed


def save_pulse(folder: Path, pid: str, step: str, model: list[np.ndarray], truth: list[np.ndarray]) -> Path:
    """One video's windows as `<pid>_<step>.npz`: `model` and `truth` [windows, samples] on the 30 Hz grid, in order."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{pid}_{step}.npz"
    n = int(WINDOW_S * GRID_HZ)
    np.savez_compressed(path, model=np.array([x[:n] for x in model], np.float32).reshape(-1, n),
                        truth=np.array([g[:n] for g in truth], np.float32).reshape(-1, n), hz=GRID_HZ)
    return path


def windows(model_dir: Path, mcd: Path, pid: str, step: str, pulse_dir: Path | None = None,
            detector: Path | None = None) -> list[dict]:
    frame_t, ppg, ppg_t, bad = recording(mcd, pid, step)
    bvp, kept, missed = pulse_timed(model_dir, mcd / "video" / f"{pid}_IriunWebcam_{step}.avi", frame_t, detector)
    return cut_windows(pid, step, bvp, kept, missed, ppg, ppg_t, bad, pulse_dir)


def recording(mcd: Path, pid: str, step: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """One phone recording's frame times, fingertip PPG and its times, and the time lines skipped in both files."""
    _, frame_t, bad_meta = clock(mcd / "meta" / f"{pid}_IriunWebcam_{step}.txt", 0)
    ppg, ppg_t, bad_ppg = clock(mcd / "ppg" / f"{pid}_{step}.PW", 0)
    return frame_t, ppg, ppg_t, bad_meta + bad_ppg


def cut_windows(pid: str, step: str, bvp: np.ndarray, kept: np.ndarray, missed: int, ppg: np.ndarray,
                ppg_t: np.ndarray, bad_time_lines: int, pulse_dir: Path | None = None) -> list[dict]:
    """A model's pulse at times `kept` and the fingertip PPG, both put on the 30 Hz grid over the time they share and
    cut into whole 30 s windows; each window's heart rate is the Welch peak of each."""
    if len(kept) < 2:
        return []
    start, end = max(kept[0], ppg_t[0]), min(kept[-1], ppg_t[-1])
    rows, xs, gs = [], [], []
    for k in range(int((end - start) // WINDOW_S)):
        a = start + k * WINDOW_S
        x = on_grid(kept, bvp, a, a + WINDOW_S)
        g = on_grid(ppg_t, ppg, a, a + WINDOW_S)
        rows.append({"person": pid, "step": step, "window": k, "frames": len(kept), "frames_without_face": missed,
                     "bad_time_lines": bad_time_lines,
                     "hr_model": heart_rate(x, GRID_HZ), "hr_truth": heart_rate(g, GRID_HZ)})
        xs.append(x)
        gs.append(g)
    if pulse_dir is not None:
        save_pulse(pulse_dir, pid, step, xs, gs)
    return rows


def pick(mcd: Path, n_people: int = 0, rest: bool = False) -> tuple[list[tuple[str, str]], list, list]:
    """The phone recordings to score, (person, step) in order: every person whose video is on disk, or `n_people` of
    them drawn by seed 7, both steps each; with `rest`, everyone the draw leaves out instead (people to tune on when
    the drawn ones are the test). Also every phone recording db.csv lists and those on disk."""
    if rest and not n_people:
        raise ValueError("rest needs a number of people drawn: it is everyone the draw leaves out")
    with (mcd / "db.csv").open() as f:
        recs = sorted({(r["patient_id"], r["step"]) for r in csv.DictReader(f) if r["camera"] == "IriunWebcam"})
    have = [(p, s) for p, s in recs if (mcd / "video" / f"{p}_IriunWebcam_{s}.avi").is_file()]
    if len(have) < len(recs):
        print(f"{len(recs) - len(have)} of {len(recs)} phone videos not downloaded: scored without them", flush=True)
    people = sorted({p for p, _ in have})
    if n_people:
        drawn = set(random.Random(7).sample(people, min(n_people, len(people))))
        people = [p for p in people if (p in drawn) != rest]
    todo = [(p, s) for p, s in have if p in set(people)]
    if not todo:
        raise SystemExit(f"no phone videos under {mcd}/video")
    return todo, recs, have


def rise(rows: list[dict]) -> dict:
    """Per person with both recordings: after-minus-before mean heart rate, model against truth."""
    from scipy.stats import spearmanr
    by: dict = {}
    for r in rows:
        by.setdefault(r["person"], {}).setdefault(r["step"], []).append((r["hr_model"], r["hr_truth"]))
    d = [(np.mean([m for m, _ in s["after"]]) - np.mean([m for m, _ in s["before"]]),
          np.mean([t for _, t in s["after"]]) - np.mean([t for _, t in s["before"]]))
         for s in by.values() if "after" in s and "before" in s]
    if len(d) < 3:
        return {"people": len(d)}
    m, t = np.array(d).T
    return {"people": len(d), "spearman": float(spearmanr(m, t)[0]), "truth_mean_rise_bpm": float(t.mean()),
            "model_mean_rise_bpm": float(m.mean()), "share_model_rose_when_truth_rose": float(np.mean(m[t > 0] > 0)) if (t > 0).any() else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", type=Path, required=True, help="ME-rPPG folder: model.onnx, state.json")
    parser.add_argument("--mcd", type=Path, required=True, help="MCD-rPPG folder: db.csv, video/, meta/, ppg/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--people", type=int, default=0, help="this many people by seed 7 (0: all)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--save-pulse", action="store_true", help="also write each video's window signals to OUT/pulse/")
    parser.add_argument("--detector", type=Path, help="an UltraFace ONNX file with box decoding (version-RFB-320.onnx, "
                        "not the _simplified one) to find the face instead of MediaPipe's face mesh")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    todo, recs, have = pick(args.mcd, args.people)
    from concurrent.futures import ProcessPoolExecutor
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        pulse_dir = args.out / "pulse" if args.save_pulse else None
        for k, part in enumerate(pool.map(windows, [args.model] * len(todo), [args.mcd] * len(todo),
                                          [p for p, _ in todo], [s for _, s in todo], [pulse_dir] * len(todo),
                                          [args.detector] * len(todo))):
            rows += part
            if k % 20 == 0:
                print(f"{k + 1}/{len(todo)} videos", flush=True)
    who = np.array([r["person"] for r in rows])
    scores = {"model": "ME-rPPG at bec0855",
              "face_finder": f"UltraFace {args.detector.name}" if args.detector else "MediaPipe face mesh 0.10.18", "dataset": "MCD-rPPG, phone camera (IriunWebcam, right side), fingertip PPG truth",
              "window_s": WINDOW_S, "videos": len(todo), "videos_missing": len(recs) - len(have),
              "frames_without_face": int(sum({(r["person"], r["step"]): r["frames_without_face"] for r in rows}.values())),
              "bad_time_lines": int(sum({(r["person"], r["step"]): r["bad_time_lines"] for r in rows}.values())),
              "heart_rate_bpm": summarise(np.array([r["hr_model"] for r in rows]), np.array([r["hr_truth"] for r in rows]), who),
              "rise_after_squats": rise(rows)}
    for step in ("before", "after"):
        sel = [r for r in rows if r["step"] == step]
        scores[f"heart_rate_bpm_{step}"] = summarise(np.array([r["hr_model"] for r in sel]), np.array([r["hr_truth"] for r in sel]),
                                                     np.array([r["person"] for r in sel]))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "windows.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (args.out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    print(json.dumps(scores, indent=1))


if __name__ == "__main__":
    main()
