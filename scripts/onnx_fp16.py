# /// script
# requires-python = ">=3.11"
# dependencies = ["onnx==1.23.2", "onnxruntime==1.31.1", "onnxconverter-common==1.16.0", "numpy>=2.0", "pillow"]
# ///
"""Halve an ONNX model's size by storing its weights in float16, its inputs and outputs left float32.

    uv run --script scripts/onnx_fp16.py --model IN.onnx --out OUT.onnx [--photos A.png B.jpg ...] [--mode weights|all]

The app's cap on a model file is 200 MiB (glucowatch's picker); a float16 copy of a float32 graph is about half.
``--mode weights`` (the default) stores every float32 weight of at least ``--min-elements`` values as float16 and puts
a Cast back to float32 in front of its users, so the arithmetic stays float32: nothing can overflow, and the phone's
runtime needs no float16 kernels. ``--mode all`` also runs the arithmetic in float16 (onnxconverter-common,
``keep_io_types``), with the ops named by ``--block`` kept float32; it fails on graphs that already cast to float32
(the DINOv2 food model's patch embedding). Either way the graph's input and output tensors stay float32, so nothing
in the app's manifest changes.

The copy is checked against the original on every photo given (prepared as the app does: short side to the input's
side x 256/224, bilinear without antialiasing, centre crop, 0..1) and on ``--random`` uniform inputs. It refuses an
output that is not finite (DINOv3 ViT-L gave NaN in float16, RUN_LOG) and writes ``fp16_check.json``: sizes, the
largest absolute and relative difference per output column, and both outputs per photo. Whether the difference
matters is the task's call: run the task's own check on the copy (``food_onnx_app_check.py`` for the food models).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def app_prepare(path: Path, side: int) -> np.ndarray:
    """The phone app's preparation, as food_onnx_app_check.py emulates it, without torch: bilinear, no antialias."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    short = round(side * 256 / 224)
    s = short / min(w, h)
    nw, nh = round(w * s), round(h * s)
    a = np.asarray(im, dtype=np.float32) / 255.0
    ys = (np.arange(nh) + 0.5) * h / nh - 0.5
    xs = (np.arange(nw) + 0.5) * w / nw - 0.5
    y0 = np.clip(np.floor(ys).astype(int), 0, h - 1); y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, w - 1); x1 = np.clip(x0 + 1, 0, w - 1)
    wy = np.clip(ys - np.floor(ys), 0, 1)[:, None, None]; wx = np.clip(xs - np.floor(xs), 0, 1)[None, :, None]
    top = a[y0][:, x0] * (1 - wx) + a[y0][:, x1] * wx
    bot = a[y1][:, x0] * (1 - wx) + a[y1][:, x1] * wx
    r = top * (1 - wy) + bot * wy
    t, l = (nh - side) // 2, (nw - side) // 2
    return r[t:t + side, l:l + side].transpose(2, 0, 1)[None].astype(np.float32)


def weights_to_float16(model, min_elements: int):
    """Every float32 initializer of at least ``min_elements`` values stored float16, read through a Cast to float32."""
    import onnx
    from onnx import helper, numpy_helper
    g = model.graph
    casts, kept, halved = [], [], 0
    rename = {}
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        if init.data_type != onnx.TensorProto.FLOAT or arr.size < min_elements:
            kept.append(init)
            continue
        if not np.isfinite(arr.astype(np.float16)).all():
            raise SystemExit(f"weight {init.name} overflows float16 (largest {np.abs(arr).max():.3g})")
        half = numpy_helper.from_array(arr.astype(np.float16), init.name + "__fp16")
        kept.append(half)
        casts.append(helper.make_node("Cast", [half.name], [init.name], to=onnx.TensorProto.FLOAT,
                                      name=init.name + "__to_fp32"))
        rename[init.name] = half.name
        halved += 1
    del g.initializer[:]
    g.initializer.extend(kept)
    # graph inputs that merely mirror an initializer (old exporters) would shadow the Cast's output
    keep_inputs = [i for i in g.input if i.name not in rename]
    del g.input[:]
    g.input.extend(keep_inputs)
    nodes = casts + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    onnx.checker.check_model(model)
    return model, halved


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--photos", type=Path, nargs="*", default=[])
    ap.add_argument("--random", type=int, default=4)
    ap.add_argument("--mode", default="weights", choices=("weights", "all"))
    ap.add_argument("--min-elements", type=int, default=1024, help="smaller weights (biases, norms) stay float32")
    ap.add_argument("--block", nargs="*", default=[], help="--mode all: op types kept float32")
    args = ap.parse_args()
    import onnx
    import onnxruntime as ort

    model = onnx.load(str(args.model))
    if args.mode == "all":
        from onnxconverter_common import float16
        half = float16.convert_float_to_float16(model, keep_io_types=True, op_block_list=args.block or None)
        halved = None
    else:
        half, halved = weights_to_float16(model, args.min_elements)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(half, str(args.out))

    a = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    inp = a.get_inputs()[0]
    shape = [1 if not isinstance(d, int) else d for d in inp.shape]
    feeds = [(p.name, app_prepare(p, shape[-1])) for p in args.photos]
    rng = np.random.default_rng(0)
    feeds += [(f"random_{i}", rng.random(shape, dtype=np.float32)) for i in range(args.random)]
    if not feeds:
        raise SystemExit("nothing to check the copy on: give --photos or --random")
    rows, worst_abs, worst_rel = [], None, None
    for name, x in feeds:
        ya = a.run(None, {inp.name: x})[0].astype(np.float64).ravel()
        yb = b.run(None, {inp.name: x})[0].astype(np.float64).ravel()
        if not np.isfinite(yb).all():
            raise SystemExit(f"{name}: the float16 copy gives a value that is not finite: {yb.tolist()}")
        d = np.abs(ya - yb)
        rel = d / np.maximum(np.abs(ya), 1e-6)
        worst_abs = d if worst_abs is None else np.maximum(worst_abs, d)
        worst_rel = rel if worst_rel is None else np.maximum(worst_rel, rel)
        rows.append({"input": name, "fp32": ya.round(4).tolist(), "fp16": yb.round(4).tolist()})
    report = {"model": args.model.name, "out": args.out.name, "mode": args.mode, "block": args.block,
              "weights_halved": halved,
              "mib_fp32": round(args.model.stat().st_size / 2**20, 1), "mib_fp16": round(args.out.stat().st_size / 2**20, 1),
              "max_abs_diff": worst_abs.round(4).tolist(), "max_rel_diff": worst_rel.round(5).tolist(), "inputs": rows}
    (args.out.parent / "fp16_check.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "inputs"}, indent=1))


if __name__ == "__main__":
    main()
