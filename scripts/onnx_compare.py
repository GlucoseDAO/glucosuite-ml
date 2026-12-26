# /// script
# requires-python = ">=3.11"
# dependencies = ["onnx", "onnxruntime", "numpy>=2.0"]
# ///
"""Do two ONNX files answer the same? Run both on the same inputs and say where they differ.

    uv run --script scripts/onnx_compare.py OLD.onnx NEW.onnx [--size n=4,t=1000] [--inputs real.npz] [--seed 7]

Every move of an export onto `scripts/onnx_export.py` asks the same question: the exporter changed, so is the
model that came out still the model we published? `onnx_export.export()` answers it against the module in
memory, which is the right check while exporting. This answers it against the file we published last time,
which is the check a person actually wants to read: the published file and the new one, on the same input,
agreeing to a stated number.

It is written as a tool rather than a few lines in a session because five models have now moved and each one
needed it (face-age, food, fingertip heart rate, KronViT, phone gait).

What it reports, as JSON on standard output:

* `same_signature`: do the two files take and return the same names, in the same order?
* `same_weights`: do the two files hold the same stored numbers? This is what tells a model that was trained
  differently from a graph that was merely written differently, and it is usually the first thing to read.
* `opset`: each file's ai.onnx opset, which a move from the TorchScript exporter usually raises from 17 to 18.
* `per_output`: for each output, the worst absolute and worst relative difference, and the share of values
  that are bit-identical. A relative difference needs the absolute one beside it: a model answering in
  kilocalories differs by a ten-thousandth and means nothing, while the same gap on a probability is large.
* `verdict`: `same` when every output is within the tolerance, `differs` otherwise. Exit 1 on `differs`, so a
  job script can stop on it.

Inputs come from one of two places. `--inputs` reads a `.npz` whose keys are the graph's input names: real
data, which is what to use when there is any. Without it, each input is filled with the same pseudo-random
numbers in both files, from `--seed`; a random input still tells you whether the weights and the graph match,
since both files see the same numbers. An axis the graph leaves free has no size of its own, so `--size`
gives one per axis name (`n=4,t=1000`); an unnamed free axis falls back to `--free-size`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ELEM_TYPE = {1: np.float32, 2: np.uint8, 3: np.int8, 4: np.uint16, 5: np.int16, 6: np.int32, 7: np.int64,
             9: bool, 10: np.float16, 11: np.float64, 12: np.uint32, 13: np.uint64}


def parse_sizes(text: str | None) -> dict[str, int]:
    """`"n=4,t=1000"` as a mapping. An empty or missing text is no sizes at all."""
    if not text:
        return {}
    sizes = {}
    for part in text.split(","):
        if not part.strip():
            continue
        name, _, value = part.partition("=")
        if not _ or not value.strip().lstrip("-").isdigit():
            raise ValueError(f"--size wants name=number pairs, got {part!r}")
        sizes[name.strip()] = int(value)
    return sizes


def signature(model: Any) -> dict[str, list[str]]:
    """The graph's input and output names, in the order the file lists them."""
    return {"inputs": [i.name for i in model.graph.input], "outputs": [o.name for o in model.graph.output]}


def opset(model: Any) -> int | None:
    """The file's ai.onnx opset, or None where the file names none."""
    written = {d.domain: d.version for d in model.opset_import}
    return written.get("", written.get("ai.onnx"))


def input_shape(value_info: Any, sizes: dict[str, int], free: int) -> tuple[list[int], Any]:
    """One input's concrete shape and dtype: a free axis takes its name's size, else `free`."""
    tensor = value_info.type.tensor_type
    shape = []
    for axis in tensor.shape.dim:
        if axis.HasField("dim_value"):
            shape.append(int(axis.dim_value))
        else:
            shape.append(int(sizes.get(axis.dim_param, free)))
    return shape, ELEM_TYPE.get(tensor.elem_type, np.float32)


def make_inputs(model: Any, sizes: dict[str, int], free: int, seed: int) -> dict[str, np.ndarray]:
    """One pseudo-random array per graph input, from `seed`, so two files see the same numbers."""
    rng = np.random.default_rng(seed)
    made = {}
    for value_info in model.graph.input:
        shape, dtype = input_shape(value_info, sizes, free)
        if np.issubdtype(dtype, np.floating):
            made[value_info.name] = rng.standard_normal(shape).astype(dtype)
        elif dtype is bool:
            made[value_info.name] = rng.integers(0, 2, shape).astype(bool)
        else:
            made[value_info.name] = rng.integers(0, 2, shape).astype(dtype)
    return made


def weights(model: Any) -> dict[str, np.ndarray]:
    """The graph's stored tensors by name, as arrays."""
    from onnx import numpy_helper

    return {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}


def same_weights(old: Any, new: Any, atol: float = 0.0) -> dict[str, Any]:
    """Do the two files hold the same numbers, whatever shape their graphs take?

    This is the question that separates a model that was trained differently from a graph that was written
    differently. Two exporters name and fold tensors their own way, so names are compared only when the two
    sets of names match; otherwise the tensors are matched by shape and sorted contents, which is enough to
    say the same numbers are present. `verdict` is `same`, `differs` or `cannot_tell`.
    """
    old_w, new_w = weights(old), weights(new)
    if not old_w or not new_w:
        return {"verdict": "cannot_tell", "why": "one of the files stores no tensors of its own",
                "counts": [len(old_w), len(new_w)]}
    if set(old_w) == set(new_w):
        worst = max((float(np.abs(old_w[k].astype(np.float64) - new_w[k].astype(np.float64)).max(initial=0.0))
                     if old_w[k].shape == new_w[k].shape else float("inf")) for k in old_w)
        return {"verdict": "same" if worst <= atol else "differs", "matched_by": "name",
                "max_abs_diff": worst, "tensors": len(old_w)}

    def fingerprint(store):
        return sorted((tuple(v.shape), float(v.astype(np.float64).sum()), float(np.abs(v).astype(np.float64).max(initial=0.0)))
                      for v in store.values() if np.issubdtype(v.dtype, np.number))

    old_f, new_f = fingerprint(old_w), fingerprint(new_w)
    if len(old_f) != len(new_f):
        return {"verdict": "cannot_tell", "why": "the two graphs store a different number of tensors",
                "counts": [len(old_f), len(new_f)]}
    worst = max((max(abs(a[1] - b[1]), abs(a[2] - b[2])) if a[0] == b[0] else float("inf"))
                for a, b in zip(old_f, new_f))
    return {"verdict": "same" if worst <= max(atol, 1e-3) else "differs", "matched_by": "shape and contents",
            "max_abs_diff": worst, "tensors": len(old_f)}


def differences(old: np.ndarray, new: np.ndarray) -> dict[str, float]:
    """The worst absolute and relative gap between two answers, and the share that match bit for bit."""
    a, b = np.asarray(old, dtype=np.float64), np.asarray(new, dtype=np.float64)
    gap = np.abs(a - b)
    return {"max_abs_diff": float(gap.max(initial=0.0)),
            "max_rel_diff": float((gap / np.maximum(np.abs(a), 1e-12)).max(initial=0.0)),
            "identical_share": float(np.mean(np.asarray(old) == np.asarray(new))) if a.size else 1.0}


def compare(old_path: Path | str, new_path: Path | str, *, sizes: dict[str, int] | None = None,
            free: int = 2, seed: int = 7, atol: float = 1e-4, rtol: float = 1e-4,
            inputs: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
    """Run both files on the same inputs and report where they differ. Raises on a signature mismatch."""
    import onnx
    import onnxruntime as ort

    old_path, new_path = Path(old_path), Path(new_path)
    old_model, new_model = onnx.load(str(old_path)), onnx.load(str(new_path))
    old_sig, new_sig = signature(old_model), signature(new_model)
    if old_sig != new_sig:
        raise ValueError(f"the two files do not take and return the same things: {old_path.name} has {old_sig}, "
                         f"{new_path.name} has {new_sig}; there is nothing to compare")
    if inputs is None:
        inputs = make_inputs(old_model, sizes or {}, free, seed)

    answers = []
    for path in (old_path, new_path):
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        answers.append(session.run(None, {k: v for k, v in inputs.items()}))
    per_output = {name: differences(a, b)
                  for name, a, b in zip(old_sig["outputs"], answers[0], answers[1])}
    worst = max((d["max_abs_diff"] for d in per_output.values()), default=0.0)
    allowed = all(np.allclose(a, b, atol=atol, rtol=rtol) for a, b in zip(answers[0], answers[1]))
    return {"old": old_path.name, "new": new_path.name, "same_signature": True,
            "same_weights": same_weights(old_model, new_model),
            "opset": {"old": opset(old_model), "new": opset(new_model)},
            "bytes": {"old": old_path.stat().st_size, "new": new_path.stat().st_size},
            "input_shapes": {k: list(v.shape) for k, v in inputs.items()},
            "per_output": per_output, "max_abs_diff": worst,
            "tolerance": {"atol": atol, "rtol": rtol},
            "verdict": "same" if allowed else "differs"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old", type=Path, help="the file we published last time")
    ap.add_argument("new", type=Path, help="the file the new code wrote")
    ap.add_argument("--size", help="a size per free axis name, e.g. n=4,t=1000")
    ap.add_argument("--free-size", type=int, default=2, help="the size of a free axis --size does not name")
    ap.add_argument("--inputs", type=Path, help="a .npz of real inputs, keyed by the graph's input names")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--atol", type=float, default=1e-4)
    ap.add_argument("--rtol", type=float, default=1e-4)
    a = ap.parse_args()

    real = None
    if a.inputs:
        with np.load(a.inputs) as handle:
            real = {k: handle[k] for k in handle.files}
    report = compare(a.old, a.new, sizes=parse_sizes(a.size), free=a.free_size, seed=a.seed,
                     atol=a.atol, rtol=a.rtol, inputs=real)
    print(json.dumps(report, indent=1))
    if report["verdict"] != "same":
        sys.exit(1)


if __name__ == "__main__":
    main()
