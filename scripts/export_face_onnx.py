# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "onnx>=1.17", "onnxruntime>=1.20", "pillow>=11"]
# ///
"""Wrap an EmotiEffLib face-expression ONNX for the GlucoWatch app: RGB in [0, 1] in, probabilities out.

    uv run --script scripts/export_face_onnx.py --model enet_b0_8_va_mtl.onnx --out DIR [--check FACE.png ...]

The authors' model takes a normalised image and gives 8 logits (anger, contempt, disgust, fear, happiness, neutral,
sadness, surprise), the `_mtl` ones then valence and arousal. The wrapper adds the authors' normalisation (mean and sd
by model, as `rm12_face_expression.prep_settings`) at the input, named `pixels` [N, 3, S, S], and at the output, named
`expression` [N, 10] (or [N, 8]), a softmax over the 8 logits followed by valence and arousal unchanged. Nothing is
retrained. With --check, each photo is run through both (the authors' preparation then softmax, and the wrapper on
[0, 1] pixels) and the largest difference must stay under 1e-4, or nothing is written. Writes DIR/face_expression.onnx.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from rm12_face_expression import prep_settings  # noqa: E402


def wrap(model_path: Path):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    inner = onnx.load(str(model_path))
    size, mean, sd = prep_settings(model_path.stem)
    g = inner.graph
    old_in = g.input[0].name
    old_out = g.output[0].name
    n_out = g.output[0].type.tensor_type.shape.dim[1].dim_value or (10 if "_mtl" in model_path.stem else 8)
    pre = [
        numpy_helper.from_array(np.asarray(mean, np.float32).reshape(1, 3, 1, 1), "wrap_mean"),
        numpy_helper.from_array(np.asarray(sd, np.float32).reshape(1, 3, 1, 1), "wrap_sd"),
    ]
    nodes = [helper.make_node("Sub", ["pixels", "wrap_mean"], ["wrap_centred"]),
             helper.make_node("Div", ["wrap_centred", "wrap_sd"], [old_in])]
    post_init = []
    post = []
    if n_out > 8:
        post_init = [numpy_helper.from_array(np.array([0], np.int64), "wrap_s0"),
                     numpy_helper.from_array(np.array([8], np.int64), "wrap_s8"),
                     numpy_helper.from_array(np.array([n_out], np.int64), "wrap_end"),
                     numpy_helper.from_array(np.array([1], np.int64), "wrap_ax")]
        post = [helper.make_node("Slice", [old_out, "wrap_s0", "wrap_s8", "wrap_ax"], ["wrap_logits"]),
                helper.make_node("Slice", [old_out, "wrap_s8", "wrap_end", "wrap_ax"], ["wrap_va"]),
                helper.make_node("Softmax", ["wrap_logits"], ["wrap_probs"], axis=1),
                helper.make_node("Concat", ["wrap_probs", "wrap_va"], ["expression"], axis=1)]
    else:
        post = [helper.make_node("Softmax", [old_out], ["expression"], axis=1)]
    new_in = helper.make_tensor_value_info("pixels", TensorProto.FLOAT, ["N", 3, size, size])
    new_out = helper.make_tensor_value_info("expression", TensorProto.FLOAT, ["N", n_out])
    graph = helper.make_graph(nodes + list(g.node) + post, "face_expression", [new_in], [new_out],
                              initializer=pre + list(g.initializer) + post_init, value_info=list(g.value_info))
    model = helper.make_model(graph, opset_imports=inner.opset_import, ir_version=inner.ir_version)
    onnx.checker.check_model(model)
    return model, size, mean, sd, n_out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    import onnx
    import onnxruntime as ort
    from PIL import Image

    model, size, mean, sd, n_out = wrap(args.model)
    inner = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    outer = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    worst = 0.0
    for photo in args.check:
        x01 = np.asarray(Image.open(photo).convert("RGB").resize((size, size), Image.BILINEAR), np.float32) / 255.0
        x01 = x01.transpose(2, 0, 1)[None]
        xn = (x01 - np.asarray(mean, np.float32).reshape(1, 3, 1, 1)) / np.asarray(sd, np.float32).reshape(1, 3, 1, 1)
        ref = inner.run(None, {inner.get_inputs()[0].name: xn.astype(np.float32)})[0][0]
        e = np.exp(ref[:8] - ref[:8].max())
        ref = np.concatenate([e / e.sum(), ref[8:]])
        got = outer.run(None, {"pixels": x01})[0][0]
        worst = max(worst, float(np.abs(ref - got).max()))
    if args.check and worst > 1e-4:
        raise SystemExit(f"the wrapper differs from the authors' pipeline by {worst:.2e}; nothing written")
    args.out.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.out / "face_expression.onnx"))
    print(f"written {args.out / 'face_expression.onnx'}: input pixels [N,3,{size},{size}] in [0,1], output expression "
          f"[N,{n_out}]; checked on {len(args.check)} photos, largest difference {worst:.2e}")


if __name__ == "__main__":
    main()
