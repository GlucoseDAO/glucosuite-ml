"""export_face_onnx: the wrapper equals the authors' normalisation, the model, then a softmax over the 8 logits."""
from __future__ import annotations

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

import export_face_onnx as ef  # noqa: E402
from rm12_face_expression import prep_settings  # noqa: E402


def tiny_model(path, n_out=10):
    rng = np.random.default_rng(0)
    w = rng.normal(size=(n_out, 3)).astype(np.float32)
    g = helper.make_graph(
        [helper.make_node("GlobalAveragePool", ["input"], ["p"]), helper.make_node("Flatten", ["p"], ["f"]),
         helper.make_node("Gemm", ["f", "w"], ["out"], transB=1)],
        "tiny", [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", 3, 224, 224])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, ["N", n_out])], initializer=[numpy_helper.from_array(w, "w")])
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), str(path))


def test_wrapped_model_matches_the_authors_pipeline(tmp_path):
    path = tmp_path / "enet_b0_8_va_mtl.onnx"
    tiny_model(path)
    model, size, mean, sd, n_out = ef.wrap(path)
    x01 = np.random.default_rng(1).random((2, 3, size, size), dtype=np.float32)
    xn = (x01 - np.reshape(mean, (1, 3, 1, 1))) / np.reshape(sd, (1, 3, 1, 1))
    ref = ort.InferenceSession(str(path)).run(None, {"input": xn.astype(np.float32)})[0]
    e = np.exp(ref[:, :8] - ref[:, :8].max(1, keepdims=True))
    want = np.concatenate([e / e.sum(1, keepdims=True), ref[:, 8:]], axis=1)
    got = ort.InferenceSession(model.SerializeToString()).run(None, {"pixels": x01})[0]
    assert n_out == 10 and got.shape == (2, 10)
    assert got == pytest.approx(want, abs=1e-5)
    assert got[:, :8].sum(1) == pytest.approx(1.0, abs=1e-5)
    assert prep_settings(path.stem)[0] == 224
