# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy>=1.26,<2", "scipy", "onnx", "onnxruntime"]
# ///
"""Package the MM-Fit watch exercise model for the Hub and the app's Any model contract.

    uv run --script scripts/mmfit_watch_package.py --run RUN_DIR --mmfit MMFIT_DIR --out OUT_DIR

RUN_DIR is a run of `mmfit_watch_exercise.py` (its `exercise_watch.onnx`, input `imu` [N, 6, 250]; `scores.json`).
The graph is wrapped so its input is `window` [N, 250, 6] (samples first, as the app's `window` input kind and the
watch activity model take it); its output stays `probs` [N, 11]. The wrapped graph is checked against the original on
the reference window.

The reference window is the 5 s of `--ref-exercise` (default squats) in the middle of the first such set of
`--ref-workout` (default 05, a person the model never trained on; the model is sure of most windows, this one less so), from the same wrist the run used, on the 50 Hz grid
the training used; written as `reference.csv` (columns ax, ay, az, gx, gy, gz) with the wrapped graph's output in
`reference.json`. The run must have scored that workout as unseen, or this refuses.

Written to OUT_DIR (new): `exercise.onnx`, `anymodel.json`, `classes.json`, `reference.csv`, `reference.json`,
`scores.json` (the run's, as it was), `README.md` (the card).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from mmfit_watch_exercise import CLASSES, HZ, WIN, load  # noqa: E402

CHANNELS = (("ax", "m/s2"), ("ay", "m/s2"), ("az", "m/s2"), ("gx", "rad/s"), ("gy", "rad/s"), ("gz", "rad/s"))


def samples_first(src: Path, dst: Path) -> None:
    """Rewrite a graph taking `imu` [N, 6, T] into one taking `window` [N, T, 6], by a Transpose in front."""
    import onnx
    from onnx import helper
    m = onnx.load(str(src))
    g = m.graph
    (old,) = [i for i in g.input if i.name == "imu"]
    dims = old.type.tensor_type.shape.dim
    t = dims[2].dim_value
    new = helper.make_tensor_value_info("window", old.type.tensor_type.elem_type, [dims[0].dim_param or "n", t, 6])
    g.node.insert(0, helper.make_node("Transpose", ["window"], ["imu"], perm=[0, 2, 1], name="samples_first"))
    g.input.remove(old)
    g.input.insert(0, new)
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))


def reference_window(mmfit: Path, workout: str, wrist: str, exercise: str) -> tuple[np.ndarray, int]:
    """[WIN, 6] from the middle of the first `exercise` set of `workout`, and that set's repetitions."""
    _, frame, x, sets = load(mmfit, workout, wrist)
    for s, e, reps, ex in sets:
        if ex == exercise:
            idx = np.flatnonzero((frame >= s) & (frame <= e))
            if len(idx) < WIN:
                raise SystemExit(f"the first {exercise} set of w{workout} is shorter than {WIN / HZ:.0f} s")
            mid = idx[len(idx) // 2] - WIN // 2
            return x[:, mid:mid + WIN].T.copy(), reps
    raise SystemExit(f"w{workout} has no {exercise} set")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--mmfit", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ref-workout", default="05")
    ap.add_argument("--ref-exercise", default="squats", choices=CLASSES[1:])
    args = ap.parse_args()
    scores = json.loads((args.run / "scores.json").read_text())
    if args.ref_workout not in scores["test_workouts_unseen_people"]:
        raise SystemExit(f"w{args.ref_workout} was not an unseen test workout in {args.run}")
    if scores["classes"] != list(CLASSES):
        raise SystemExit(f"{args.run}: classes differ from this script's: {scores['classes']}")
    args.out.mkdir(parents=True, exist_ok=False)

    import onnxruntime as ort
    samples_first(args.run / "exercise_watch.onnx", args.out / "exercise.onnx")
    ref, reps = reference_window(args.mmfit, args.ref_workout, scores["wrist"], args.ref_exercise)
    new = ort.InferenceSession(str(args.out / "exercise.onnx")).run(None, {"window": ref[None].astype(np.float32)})[0][0]
    old = ort.InferenceSession(str(args.run / "exercise_watch.onnx")).run(
        None, {"imu": ref.T[None].astype(np.float32)})[0][0]
    gap = float(np.abs(new - old).max())
    if gap > 1e-6:
        raise SystemExit(f"the wrapped graph differs from the run's by {gap}")

    with open(args.out / "reference.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow([c for c, _ in CHANNELS])
        wr.writerows([[f"{v:.6f}" for v in row] for row in ref])
    (args.out / "reference.json").write_text(json.dumps({
        "recording": "reference.csv", "samples": WIN, "rate_hz": int(HZ), "order": list(CLASSES),
        "expected": [round(float(p), 4) for p in new], "tolerance": [0.01] * len(CLASSES),
        "truth": args.ref_exercise,
        "source": f"MM-Fit workout {args.ref_workout} ({'left' if scores['wrist'] == 'l' else 'right'} wrist), "
                  f"a person the model never trained on; the middle 5 s of a set of {reps}"}, indent=1))
    (args.out / "classes.json").write_text(json.dumps(list(CLASSES)))
    (args.out / "anymodel.json").write_text(json.dumps({
        "file": "exercise.onnx", "task": "exercise", "licence": "CC-BY-4.0",
        "input": {"kind": "window", "tensor": "window", "samples": WIN, "rate_hz": int(HZ),
                  "channels": [{"name": n, "unit": u} for n, u in CHANNELS]},
        "output": {"kind": "values", "tensor": "probs",
                   "values": [{"name": c, "unit": "1", "low": 0, "high": 1} for c in CLASSES]}}, indent=2))
    shutil.copy(args.run / "scores.json", args.out / "scores.json")
    (args.out / "README.md").write_text(card(scores, new, args.ref_exercise, reps))
    print(f"packaged in {args.out}; reference reads {CLASSES[int(new.argmax())]} {new.max():.3f}; graph gap {gap:.1e}")


def card(s: dict, ref_probs: np.ndarray, ref_ex: str, ref_reps: int) -> str:
    e, r = s["exercise"], s["reps"]
    wrist = "left" if s["wrist"] == "l" else "right"
    people = "\n".join(f"| {w} | {p['accuracy'] * 100:.1f} % | {p['macro_f1']:.2f} |" for w, p in e["per_person"].items())
    names = ", ".join(f"`{c}`" for c in CLASSES)
    return f"""---
license: cc-by-4.0
library_name: onnx
tags:
- wearable
- smartwatch
- wear-os
- exercise-recognition
- fitness
- accelerometer
- gyroscope
- glucosuite
- glucosedao
- on-device
- onnx
- movement
---

# Which gym exercise you are doing, from a Wear OS watch

> **Not yet checked in the app.** The GlucoSuite app cannot run this model yet: it has no input for a fixed window of watch or phone motion sensors. That input is planned; this card will say when the app check has passed.

A small model (300 KB) that looks at **5 seconds of a watch's motion sensors** and says which of ten gym exercises
the wearer is doing, or that they are resting: {names}.

Made by GlucoseDAO's glucosuite-ml for the GlucoSuite apps. Research code, not a medical device. It names the exercise;
it does **not** count repetitions (see "What it cannot do").

## What goes in, what comes out

- **Input** `window`: float32, shape `[N, {WIN}, 6]`. N windows, each {WIN} samples (5 s at {HZ:.0f} Hz), each sample
  `ax, ay, az, gx, gy, gz`:
  - `ax, ay, az`: the accelerometer in m/s², gravity included (Android `TYPE_ACCELEROMETER`);
  - `gx, gy, gz`: the gyroscope in rad/s (Android `TYPE_GYROSCOPE`).
  Feed raw values; the scaling is inside the model. Trained on the **{wrist} wrist**.
- **Output** `probs`: float32, shape `[N, 11]`, one probability per class, in the order of `classes.json`.

If your watch samples faster than {HZ:.0f} Hz, resample to {HZ:.0f} Hz by the sensor timestamps (the training did that).

## Run it in Python

```python
import json, numpy as np, onnxruntime as ort
from huggingface_hub import hf_hub_download

repo = "GlucoseDao/watch-exercise-mmfit"
sess = ort.InferenceSession(hf_hub_download(repo, "exercise.onnx"))
classes = json.load(open(hf_hub_download(repo, "classes.json")))
window = np.loadtxt(hf_hub_download(repo, "reference.csv"), delimiter=",", skiprows=1, dtype=np.float32)[None]
probs = sess.run(["probs"], {{"window": window}})[0][0]
print(classes[int(probs.argmax())], probs.max().round(3))   # the reference: {ref_ex}, {ref_probs.max():.3f}
```

`reference.csv` is 5 s of {ref_ex} (the middle of a set of {ref_reps}) by a person the model never trained on;
`reference.json` holds the output to expect.

## How good it is

Data: [MM-Fit](https://mmfit.github.io/) (Strömbäck, Huang and Radu, 2020): home workouts by 10 people wearing a Mobvoi
TicWatch Pro (Wear OS) on each wrist. Trained on 16 workouts by 5 people; scored on **5 other people it never saw**
(workouts 00, 05, 12, 13, 20, the paper's cross-subject set), 5 s windows every 2.5 s.

| | Right answer | Balanced score (macro F1, 1.0 perfect) |
|---|---|---|
| this model | {e['accuracy'] * 100:.1f} % | {e['macro_f1']:.2f} |
| always answering "{e['guess_commonest']['class']}" | {e['guess_commonest']['accuracy'] * 100:.1f} % | {e['guess_commonest']['macro_f1']:.2f} |

Per person never seen:

| Workout | Right answer | Macro F1 |
|---|---|---|
{people}

Easiest: push-ups, jumping jacks, shoulder press. Hardest: squats (sometimes taken for lateral raises), tricep
extensions (sometimes taken for sit-ups).

How it was scored: each 5 s window gets the label of the set its middle falls in, or `rest` between sets. "Right
answer" is the share of windows where the most likely class is the label; macro F1 averages, over the 11 classes, how
well each class is both found and not over-called, so a model that only says `rest` scores near 0.

## Architecture and training

- A 1D convolutional network: the six channels are scaled by the training set's mean and spread (stored in the
  graph), then four blocks of convolution (kernel 5; 32, 64, 64, 128 filters), batch norm, ReLU and halving, then
  the average over time, dropout 0.3 and one linear layer to 11 classes, softmax. About 75,000 weights.
- Training: {s['train_windows']:,} windows (5 s, every 1 s) from MM-Fit's training workouts, AdamW (learning rate
  0.002, weight decay 0.001), 30 epochs, batch 128, classes weighted by how rare they are (rest is most of the time),
  each window's size scaled by a random 0.9 to 1.1 so a watch with another calibration is less of a surprise.
- Sensors: accelerometer and gyroscope put on one 50 Hz time grid by their own timestamps; the watch recorded at
  100 Hz.
- Dataset: [MM-Fit](https://mmfit.github.io/), [paper](https://doi.org/10.1145/3432701),
  [code](https://github.com/KDMStromback/mm-fit); only the {wrist}-wrist watch was used.

## What it cannot do

- **Count repetitions.** A simple counter on the same data was off by {r['mae']:.1f} reps per set, while just guessing
  10 was off by {r['guess_10']['mae']:.2f}, because everyone in MM-Fit was asked for 10. It is not included.
- Exercises outside the ten are forced into one of them or `rest`.
- Five unseen people in one study, at home, are a small test; a gym, other watches or other ways of doing an
  exercise may score lower.

## Licence and sources

The model: CC BY 4.0. MM-Fit's code is MIT; its data names no licence, which GlucoseDAO takes as open. Code:
[glucosuite-ml](https://github.com/GlucoseDAO/glucosuite-ml), `scripts/mmfit_watch_exercise.py` and
`scripts/mmfit_watch_package.py`.
"""


if __name__ == "__main__":
    main()
