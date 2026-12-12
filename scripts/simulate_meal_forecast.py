# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy>=1.26,<2", "pillow", "onnxruntime>=1.18", "huggingface_hub>=0.24"]
# ///
"""Does a meal logged from a food photo move the KronLSTM R.80 glucose forecast, and by which route?

    uv run --script scripts/simulate_meal_forecast.py --out OUT_DIR PHOTO [PHOTO ...]

Each photo goes through GlucoseDao/food-photo-nutrition-finetuned exactly as its `anymodel.json` says (short side
256 bilinear, centre 224, RGB 0..1), giving its carbs. Then GlucoseDao/WHAT_IF_FORECAST-KronLSTM-R.80 forecasts from
one synthetic 12-hour record (glucose 125 mg/dL with a slow 20 mg/dL wave, basal 0.8 U/h, two earlier meals with
their boluses, every channel logged) three ways, as its ONNX.md describes the inputs:

- **none:** no meal; the future carbs withheld (NaN). GlucoWatch sends exactly this while the meal is newer than the
  last glucose reading: its predictor keeps only treatments at or before that reading, and passes no announcements.
- **history:** the meal in the history's last step, at the next reading's origin (glucose not yet moved), the future
  withheld: what GlucoWatch sends once the next reading arrives.
- **announced:** the meal announced in the future's first step, the carbs channel zero elsewhere: the route R.80
  was trained to answer (its card: about +45 mg/dL at two hours for 60 g).

Writes `OUT_DIR/meals.csv` (photo, carbs, the three forecasts' change from none at 30, 60 and 120 minutes) and
`OUT_DIR/meals.json` (the same, with the repository commits the two models were read at). The record is synthetic, so
the numbers say how each route moves the forecast, not how accurate it is.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

FOOD = "GlucoseDao/food-photo-nutrition-finetuned"
KRON = "GlucoseDao/WHAT_IF_FORECAST-KronLSTM-R.80-10h-planned_bolus-physio_consistency"
STEP_MIN, CHUNK, TAIL, HORIZON = 5, 12, 12, 120
AT = {"30 min": 5, "60 min": 11, "120 min": 23}  # forecast index of each lead time (5 min is index 0)


def food_input(path: Path) -> np.ndarray:
    """The photo as the manifest prepares it: [1, 3, 224, 224] float32, RGB 0..1."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    k = 256 / min(w, h)
    im = im.resize((round(w * k), round(h * k)), Image.BILINEAR)
    w, h = im.size
    left, top = (w - 224) // 2, (h - 224) // 2
    a = np.asarray(im.crop((left, top, left + 224, top + 224)), np.float32) / 255.0
    return a.transpose(2, 0, 1)[None]


def record(hours: int = 12) -> np.ndarray:
    """One synthetic record [T, 4] (glucose, basal, bolus, carbs), every channel logged from the start."""
    t = np.arange(hours * 60 // STEP_MIN)
    x = np.zeros((len(t), 4), np.float32)
    x[:, 0] = 125 + 20 * np.sin(2 * np.pi * t / 72)
    x[:, 1] = 0.8
    for at, carbs, bolus in ((24, 50.0, 5.0), (84, 70.0, 7.0)):  # two earlier meals, 10 h and 5 h before the origin
        x[at, 3], x[at, 2] = carbs, bolus
    return x


def forecast(history_sess, decode_sess, rec: np.ndarray, future: np.ndarray) -> np.ndarray:
    """Read REC into a fresh memory in chunks of 12 (a short first chunk padded), then decode 120 steps."""
    names = [i.name for i in history_sess.get_inputs()][2:]
    shapes = {i.name: [1, *i.shape[1:]] for i in history_sess.get_inputs()[2:]}
    memory = {n: np.zeros(shapes[n], np.float32) for n in names}
    pad = (-len(rec)) % CHUNK
    padded = np.concatenate([np.full((pad, 4), np.nan, np.float32), rec])
    valid = np.concatenate([np.zeros(pad, bool), np.ones(len(rec), bool)])
    for a in range(0, len(padded), CHUNK):
        out = history_sess.run(None, {"history": padded[None, a:a + CHUNK], "valid": valid[None, a:a + CHUNK], **memory})
        memory = dict(zip(names, out))
    tail = rec[-TAIL:, 0][None].astype(np.float32)
    return decode_sess.run(None, {"glucose_tail": tail, "future": future[None].astype(np.float32), **memory})[0][0]


def routes(history_sess, decode_sess, carbs: float) -> dict[str, np.ndarray]:
    base = record()
    nothing = np.full((HORIZON, 4), np.nan, np.float32)
    # the next reading's origin: one more step, glucose carried (the meal has not moved it yet)
    later = np.concatenate([base, base[-1:]])
    with_meal = later.copy()
    with_meal[-1, 3] = carbs
    announced = nothing.copy()
    announced[:, 3] = 0.0
    announced[0, 3] = carbs
    return {"none": forecast(history_sess, decode_sess, later, nothing),
            "history": forecast(history_sess, decode_sess, with_meal, nothing),
            "announced": forecast(history_sess, decode_sess, later, announced)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("photos", type=Path, nargs="+")
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} is not empty: write a new version")
    missing = [p for p in a.photos if not p.is_file()]
    if missing:
        raise SystemExit(f"no such photo: {missing[0]}")
    import onnxruntime as ort
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    shas = {r: api.model_info(r).sha for r in (FOOD, KRON)}
    food_dir = Path(snapshot_download(FOOD, revision=shas[FOOD], allow_patterns=["*.onnx", "anymodel.json"]))
    kron_dir = Path(snapshot_download(KRON, revision=shas[KRON], allow_patterns=["*.onnx", "onnx_meta.json"]))
    manifest = json.loads((food_dir / "anymodel.json").read_text())
    if (manifest["input"]["resize_short"], manifest["input"]["crop"]) != (256, 224):
        raise SystemExit(f"the food model's manifest changed: {manifest['input']}")
    names = [v["name"] for v in manifest["output"]["values"]]
    food = ort.InferenceSession(str(food_dir / manifest["file"]))
    hist = ort.InferenceSession(str(kron_dir / "history.onnx"))
    dec = ort.InferenceSession(str(kron_dir / "decode.onnx"))
    rows = []
    for p in a.photos:
        out = food.run(None, {manifest["input"]["tensor"]: food_input(p)})[0][0]
        carbs = float(out[names.index("carbs_g")])
        r = routes(hist, dec, carbs)
        row = {"photo": p.name, "carbs_g": round(carbs, 1)}
        for route in ("history", "announced"):
            for label, k in AT.items():
                row[f"{route} {label}"] = round(float(r[route][k] - r["none"][k]), 1)
        rows.append(row)
        print(row, flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "meals.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (a.out / "meals.json").write_text(json.dumps({"models": shas, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
