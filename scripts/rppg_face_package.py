# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy>=1.26,<2", "onnxruntime>=1.18"]
# ///
"""Pack the selfie heart-rate model for GlucoWatch's `face_video` input (glucowatch RM27): ME-rPPG, its start state,
the face finder and the quality gate, with one manifest.

    uv run --script scripts/rppg_face_package.py --merppg DIR --detector FILE --gate DIR --quality DIR --out OUT_DIR
        [--reference DIR]

- `--merppg`: ME-rPPG's folder at bec0855 (`model.onnx`, `state.json`, `LICENSE`; MIT).
- `--detector`: UltraFace RFB-320's full export with its weights taken out of the inputs (MIT, dffdddd), beside its
  `LICENSE`. A detector giving undecoded box offsets (the `_simplified` export) is refused, as score_rppg_mcd does.
- `--gate`: an `rppg_gate_onnx.py` output whose `check.json` passed; `--quality` the `rppg_quality.py` output it was
  built from (its scores go into the manifest's notes: those on people it was not fitted on when it has them, `--test`,
  else the cross-validated ones).
- `--reference`: a folder with `face.mp4` (a consenting person's 30 s or longer selfie) and `truth.json`
  (`{"heart_rate_bpm": ..., "how": ...}`). Without it the package is written with `"reference": null` and says so:
  the app's check (RM27's done-when) needs one, and no MCD-rPPG or UBFC face may be shown.

Writes OUT_DIR (new): `model.onnx`, `state.json`, `face_detector.onnx`, `rppg_gate.onnx`, `anymodel.json`, the two
licences, and `check.json` (every graph's inputs and outputs against what the manifest names).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

QUALITY_MIN = 0.7  # as the fingertip model; on 200 people the gate was not fitted on: 61 % kept, 2.7 bpm, 192/200
RATE_HZ, SECONDS, CROP = 30, 30, 36


def io(path: Path) -> tuple[list, list]:
    import onnxruntime as ort
    s = ort.InferenceSession(str(path))
    return ([(i.name, i.shape) for i in s.get_inputs()], [(o.name, o.shape) for o in s.get_outputs()])


def manifest(model_in: list, model_out: list, state_keys: list[str], reference: dict | None) -> dict:
    """The manifest for ME-rPPG's graph: input 0 the crop, inputs 1..n the state, the last input the time step;
    output 0 the pulse, outputs 1..n the next state, fed back to inputs 1..n in order."""
    names = [n for n, _ in model_in]
    if names[0] != "arg_0.1" or names[1:-1] != state_keys or len(model_out) != len(state_keys) + 1:
        raise ValueError("ME-rPPG's graph does not have the crop, the state in state.json's order and the time step "
                         f"as inputs, and the pulse plus the state as outputs: {names[:3]}..{names[-2:]}")
    return {
        "file": "model.onnx",
        "task": "heart-rate-face",
        "licence": "MIT",
        "input": {
            "kind": "face_video",
            "camera": "front",
            "tensor": names[0],
            "shape": [1, 1, CROP, CROP, 3],
            "crop_px": CROP,
            "colour": "RGB floats in 0..1",
            "resize": "area",
            "rate_hz": RATE_HZ,
            "seconds": SECONDS,
            "time_step_tensor": names[-1],
            "time_step_unit": f"seconds since the previous tick, shape [1]: always 1/{RATE_HZ}",
            "clock": {
                "hz": RATE_HZ,
                "start": "the first frame with a face",
                "due": 0.3,
                "rule": "tick n is due at start + (n - 0.3) / hz; each frame runs the model once for every tick due by the "
                        "frame's own time and not yet run, so a slow camera's frame repeats and a fast one's is dropped",
            },
            "state": {"file": "state.json", "inputs": names[1:-1], "outputs": [n for n, _ in model_out[1:]]},
            "detector": {
                "file": "face_detector.onnx",
                "tensor": "input",
                "shape": [1, 3, 240, 320],
                "colour": "RGB, (x - 127) / 128",
                "scores": "scores",
                "boxes": "boxes",
                "box": "x0, y0, x1, y1 as shares of the frame; clip to 0..1; the crop is the box as given",
                "min_score": 0.7,
                "no_face": "keep the last box; count the frame as without a face",
            },
        },
        "output": {"kind": "series", "tensor": model_out[0][0], "per": "frame"},
        "post": {
            "file": "rppg_gate.onnx",
            "tensor": "pulse",
            "shape": [1, 900],
            "resample": f"the last {SECONDS} s of output: tick n's pulse is at start + n / {RATE_HZ} s, so {RATE_HZ * SECONDS} ticks "
                        "in a row are the input as they are",
            "heart_rate": "heart_rate",
            "quality": "quality",
        },
        "quality": {"tensor": "quality", "min": QUALITY_MIN},
        "reference": reference,
    }


def notes(q: dict) -> dict:
    """What the manifest says of the gate's scores, from its `quality.json`."""
    t = q.get("test")
    if t is None:
        return {"scored_on": f"MCD-rPPG, {q['people']} people, phone camera, fingertip PPG truth; the pulse model never "
                             "trained on it, the gate cross-validated by person",
                "auroc": q["auroc"]["gate_cross_validated"], "kept": q["gate"]}
    return {"scored_on": f"MCD-rPPG, {t['people']} people, phone camera, fingertip PPG truth; the pulse model never trained "
                         f"on it, the gate and the readout fitted on {q['people']} other people of it",
            "readout": q.get("readout"), "auroc": t["auroc"], "kept": t["gate"],
            "kept_at_the_apps_cut": t[f"gate_at_{QUALITY_MIN}"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for a in ("--merppg", "--gate", "--quality", "--out"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--detector", type=Path, required=True)
    ap.add_argument("--reference", type=Path)
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} is not empty: write a new version")
    gate_check = json.loads((a.gate / "check.json").read_text())
    if gate_check["max_heart_rate_diff_bpm"] > 0.01 or gate_check["max_quality_diff"] > 1e-4:
        raise SystemExit(f"{a.gate}/check.json did not pass: {gate_check}")
    import numpy as np
    import onnxruntime as ort
    det = ort.InferenceSession(str(a.detector))
    _, boxes = det.run(None, {"input": np.zeros((1, 3, 240, 320), np.float32)})
    if np.abs(boxes - 0.5).max() > 1.0:
        raise SystemExit(f"{a.detector} gives undecoded box offsets: use the export with its box decoding")
    state_keys = list(json.loads((a.merppg / "state.json").read_text()))
    model_in, model_out = io(a.merppg / "model.onnx")
    reference = None
    if a.reference is not None:
        truth = json.loads((a.reference / "truth.json").read_text())
        reference = {"file": "reference/face.mp4", **truth}
    m = manifest(model_in, model_out, state_keys, reference)
    q = json.loads((a.quality / "quality.json").read_text())
    m["notes"] = notes(q)
    a.out.mkdir(parents=True)
    shutil.copy(a.merppg / "model.onnx", a.out / "model.onnx")
    shutil.copy(a.merppg / "state.json", a.out / "state.json")
    shutil.copy(a.merppg / "LICENSE", a.out / "LICENSE-ME-rPPG")
    shutil.copy(a.detector, a.out / "face_detector.onnx")
    shutil.copy(a.detector.parent / "LICENSE", a.out / "LICENSE-UltraFace")
    shutil.copy(a.gate / "rppg_gate.onnx", a.out / "rppg_gate.onnx")
    if a.reference is not None:
        (a.out / "reference").mkdir()
        shutil.copy(a.reference / "face.mp4", a.out / "reference" / "face.mp4")
    (a.out / "anymodel.json").write_text(json.dumps(m, indent=2) + "\n")
    sizes = {p.name: p.stat().st_size for p in sorted(a.out.rglob("*")) if p.is_file()}
    check = {"model_inputs": len(model_in), "model_outputs": len(model_out), "state_tensors": len(state_keys),
             "gate_check": gate_check, "bytes": sizes, "total_mb": round(sum(sizes.values()) / 1e6, 1),
             "reference": "present" if reference else "missing: the app's check needs one"}
    (a.out / "check.json").write_text(json.dumps(check, indent=1) + "\n")
    print(json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
