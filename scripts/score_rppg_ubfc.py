# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["onnxruntime", "numpy>=1.26,<2", "scipy", "opencv-python-headless", "mediapipe==0.10.18"]
# ///
"""Heart rate and HRV from face video with ME-rPPG, scored on UBFC-rPPG, a dataset it never trained on.

    uv run --script scripts/score_rppg_ubfc.py --model ME_RPPG_DIR --ubfc UBFC_DIR --out OUT_DIR

ME-rPPG (Wang et al. 2025, MIT, https://github.com/KegangWangCCNU/ME-rPPG , trained on RLAP) streams a face video
one frame at a time: a 36 x 36 RGB crop of the face, the time step, and its state from the previous frame, giving one
sample of the pulse wave. The crop is made as the authors' `main.py` makes it (MediaPipe face mesh box, area resize,
RGB in [0, 1]); a frame where no face is found reuses the last box, and the count is reported.

UBFC-rPPG (Bobbia et al. 2019, dataset 2: 42 people, a Logitech C920 webcam at 30 fps, a CMS50E fingertip pulse
oximeter as truth; `subjectN/vid.avi` and `subjectN/ground_truth.txt`, whose first line is the oximeter's pulse wave
and third its time stamps in seconds). Each video is cut into 30 s windows (no overlap). Per window:
- heart rate: the Welch peak between 30 and 180 bpm of the model's pulse and, the same way, of the oximeter's pulse;
- HRV: RMSSD of the beat-to-beat intervals from peaks of each pulse (band-passed 0.7-3 Hz), intervals outside
  300-1500 ms or differing from the window's median by more than 30 % dropped.
Reported: mean absolute error, root mean square error and Pearson r over windows, with the error of guessing the
mean of all other people's windows (leave one person out) beside it, and the same per person.

Written to OUT_DIR (new): `windows.csv`, `scores.json`. Webcam, not a phone: a phone camera's result needs MMPD.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

WINDOW_S = 30.0


def band(x: np.ndarray, fs: float) -> np.ndarray:
    from scipy.signal import butter, filtfilt
    b, a = butter(2, [0.7 / (fs / 2), 3.0 / (fs / 2)], btype="band")
    return filtfilt(b, a, x - x.mean())


def heart_rate(x: np.ndarray, fs: float) -> float:
    from scipy.signal import welch
    p, q = welch(x, fs, nfft=int(1e5 / fs), nperseg=min(len(x) - 1, 256))
    keep = (p > 30 / 60) & (p < 180 / 60)
    return float(p[keep][np.argmax(q[keep])] * 60)


def rmssd(x: np.ndarray, fs: float) -> float | None:
    from scipy.signal import find_peaks
    y = band(x, fs)
    peaks, _ = find_peaks(y, distance=int(fs * 60 / 180))
    ibi = np.diff(peaks) / fs * 1000
    ibi = ibi[(ibi > 300) & (ibi < 1500)]
    if len(ibi) < 10:
        return None
    ibi = ibi[np.abs(ibi - np.median(ibi)) <= 0.3 * np.median(ibi)]
    d = np.diff(ibi)
    return float(np.sqrt(np.mean(d ** 2))) if len(d) >= 8 else None


def face_boxes(video: Path, every_frame: bool = False):
    """Yield (RGB uint8 frame, box, found) per frame from the first face found on: box is (y0, y1, x0, x1) in pixels,
    the extent of one face mesh's landmarks, as ME-rPPG's main.py finds it; a frame with no face keeps the last box.
    With `every_frame`, the frames before the first face are yielded too, with box None."""
    import cv2
    import mediapipe as mp
    cap = cv2.VideoCapture(str(video))
    box = None
    with mp.solutions.face_mesh.FaceMesh(max_num_faces=1, static_image_mode=False) as fm:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = frame[:, :, ::-1]
            res = fm.process(np.ascontiguousarray(rgb))
            found = bool(res.multi_face_landmarks)
            if found:
                lm = res.multi_face_landmarks[0].landmark
                xs = [p.x for p in lm if p.x > 0]
                ys = [p.y for p in lm if p.y > 0]
                h, w = frame.shape[:2]
                box = (round(min(ys) * h), round(max(ys) * h), round(min(xs) * w), round(max(xs) * w))
            if box is None and not every_frame:
                continue
            yield rgb, box, found
    cap.release()


def crop(rgb: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """The box's pixels of an RGB frame, a box edge above or left of the frame clipped to it."""
    y0, y1, x0, x1 = box
    return rgb[max(y0, 0):y1, max(x0, 0):x1]


def face_crops(video: Path):
    """Yield (36x36x3 float32 RGB crop, found) per frame, as ME-rPPG's main.py crops (with one face mesh)."""
    import cv2
    for rgb, box, found in face_boxes(video):
        img = crop(rgb, box).astype("float32") / 255
        yield cv2.resize(img, (36, 36), interpolation=cv2.INTER_AREA), found


def pulse(model_dir: Path, video: Path, fs: float):
    import onnxruntime as ort
    session = ort.InferenceSession(str(model_dir / "model.onnx"))
    state = {k: np.array(v, dtype=np.float32) for k, v in json.loads((model_dir / "state.json").read_text()).items()}
    names = list(state)
    out, missed = [], 0
    for img, found in face_crops(video):
        missed += not found
        result = session.run(None, {"arg_0.1": img[None, None], "onnx::Mul_37": np.array([1 / fs], dtype=np.float32), **state})
        out.append(float(np.asarray(result[0]).ravel()[0]))
        state = dict(zip(names, result[1:]))
    return np.array(out), missed


def summarise(pred: np.ndarray, truth: np.ndarray, people: np.ndarray) -> dict:
    guess = np.array([truth[people != p].mean() for p in people])  # the mean of everyone else's windows
    err = pred - truth
    return {"windows": int(len(err)), "people": int(len(set(people))), "mae": float(np.abs(err).mean()),
            "rmse": float(np.sqrt((err ** 2).mean())), "pearson": float(np.corrcoef(pred, truth)[0, 1]),
            "bias": float(err.mean()), "guess_mae": float(np.abs(guess - truth).mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", type=Path, required=True, help="ME-rPPG folder: model.onnx, state.json")
    parser.add_argument("--ubfc", type=Path, required=True, help="UBFC-rPPG dataset 2: subject*/vid.avi, ground_truth.txt")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    subjects = sorted({p.parent for p in args.ubfc.rglob("vid.avi")}, key=lambda d: int("".join(c for c in d.name if c.isdigit()) or 0))
    if not subjects:
        raise SystemExit(f"no subject*/vid.avi under {args.ubfc}")
    rows, skipped = [], {}
    for d in subjects:
        lines = (d / "ground_truth.txt").read_text().split("\n")
        ppg = np.array([float(v) for v in lines[0].split()])
        t = np.array([float(v) for v in lines[2].split()])
        fs = 30.0
        bvp, missed = pulse(args.model, d / "vid.avi", fs)
        gt_fs = (len(t) - 1) / (t[-1] - t[0])
        n = int(min(len(bvp) / fs, (t[-1] - t[0])) // WINDOW_S)
        if n == 0:
            skipped["shorter than one window"] = skipped.get("shorter than one window", 0) + 1
            continue
        for k in range(n):
            a, b = k * WINDOW_S, (k + 1) * WINDOW_S
            x = bvp[int(a * fs):int(b * fs)]
            g = ppg[(t - t[0] >= a) & (t - t[0] < b)]
            rows.append({"person": d.name, "window": k, "frames_without_face": missed,
                         "hr_model": heart_rate(x, fs), "hr_truth": heart_rate(g, gt_fs),
                         "rmssd_model": rmssd(x, fs), "rmssd_truth": rmssd(g, gt_fs)})
        print(d.name, n, "windows", f"{missed} frames without a face", flush=True)
    people = np.array([r["person"] for r in rows])
    scores = {"model": "ME-rPPG at bec0855", "dataset": "UBFC-rPPG dataset 2 (webcam, CMS50E oximeter)", "window_s": WINDOW_S,
              "skipped": skipped,
              "heart_rate_bpm": summarise(np.array([r["hr_model"] for r in rows]), np.array([r["hr_truth"] for r in rows]), people)}
    both = [r for r in rows if r["rmssd_model"] is not None and r["rmssd_truth"] is not None]
    scores["hrv_rmssd_ms"] = summarise(np.array([r["rmssd_model"] for r in both]), np.array([r["rmssd_truth"] for r in both]),
                                       np.array([r["person"] for r in both]))
    scores["hrv_rmssd_ms"]["windows_without_rmssd"] = len(rows) - len(both)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "windows.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (args.out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    print(json.dumps(scores, indent=1))


if __name__ == "__main__":
    main()
