# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy>=1.26,<2", "polars>=1.0", "imageio[ffmpeg]", "opencv-python-headless", "onnxruntime", "scipy"]
# ///
"""A fingertip video made from a recorded fingertip, for testing a heart-rate model through a video upload.

    uv run --script scripts/finger_hr_video.py make REFERENCE.csv OUT.mp4 [--crf 4]
    uv run --script scripts/finger_hr_video.py check OUT.mp4 MODEL.onnx

`make` turns a recording of per-frame colour means (t_ns, red_mean, green_mean, blue_mean; the finger-heart-rate
model's reference.csv) into a 30 fps H.264 video (yuv420p, 160 x 120) whose frames have those means. The pulse is
smaller than one 8-bit step (about 0.7 of a step in red), so each frame's fraction is kept spatially: the top rows
are one step brighter, the rest one step darker, in the share that gives the recorded mean. Flat bands survive the
codec far better than pixel noise. H.264 keeps brightness at full precision and colour at less, so a pulse this
small survives when the three colours move together, as they do on a fingertip; a red-only pulse is lost.

`check` decodes the video the way an app would (mean red of each frame), runs the model, and prints the beats, the
heart rate and the quality, to compare with the reference's expected output.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

W, H, FPS = 160, 120, 30


def banded(value: float) -> np.ndarray:
    lo = int(np.floor(value))
    k = int(round((value - lo) * H))
    col = np.full(H, lo, dtype=np.int16)
    col[:k] += 1
    return np.clip(col, 0, 255).astype(np.uint8)


def make(ref: str, out: str, crf: int) -> None:
    import imageio.v2 as iio
    import polars as pl
    d = pl.read_csv(ref)
    rgb = np.stack([d[c].to_numpy() for c in ("red_mean", "green_mean", "blue_mean")], axis=1)
    w = iio.get_writer(out, fps=FPS, codec="libx264", quality=None, pixelformat="yuv420p",
                       ffmpeg_params=["-crf", str(crf), "-preset", "slow"], macro_block_size=8)
    for r, g, b in rgb:
        frame = np.empty((H, W, 3), np.uint8)
        for i, v in enumerate((r, g, b)):
            frame[:, :, i] = banded(float(v))[:, None]
        w.append_data(frame)
    w.close()
    print(f"{out}: {len(rgb)} frames at {FPS} fps, {W}x{H}")


def red_means(path: str) -> np.ndarray:
    import cv2
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.append(frame[:, :, 2].mean())  # OpenCV gives BGR
    return np.array(out)


def check(video: str, model: str) -> dict:
    import onnxruntime as ort
    from scipy.signal import find_peaks
    red = red_means(video).astype(np.float32)[None, None, :]
    beat, quality = ort.InferenceSession(model).run(None, {"ppg": red})
    beats, _ = find_peaks(beat[0], height=0.5, distance=10)
    bpm = float(60 * FPS / np.mean(np.diff(beats))) if len(beats) >= 2 else float("nan")
    return {"frames": int(red.shape[-1]), "beats": int(len(beats)), "bpm": round(bpm, 1),
            "quality": round(float(quality[0]), 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("ref"); m.add_argument("out"); m.add_argument("--crf", type=int, default=4)
    c = sub.add_parser("check"); c.add_argument("video"); c.add_argument("model")
    a = ap.parse_args()
    if a.cmd == "make":
        make(a.ref, a.out, a.crf)
    else:
        print(json.dumps(check(a.video, a.model)))


if __name__ == "__main__":
    sys.exit(main())
