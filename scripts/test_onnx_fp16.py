"""Tests for onnx_fp16.py's weight-only float16 storage: a real ONNX graph built here, run before and after."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

spec = importlib.util.spec_from_file_location("onnx_fp16", Path(__file__).parent / "onnx_fp16.py")
of = importlib.util.module_from_spec(spec)
sys.modules["onnx_fp16"] = of
spec.loader.exec_module(of)


def graph(weight: np.ndarray, bias: np.ndarray):
    """y = x @ W + b, W large enough to be halved, b small enough to stay float32."""
    nodes = [helper.make_node("MatMul", ["x", "W"], ["h"]), helper.make_node("Add", ["h", "b"], ["y"])]
    g = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, weight.shape[0]])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, weight.shape[1]])],
                          [numpy_helper.from_array(weight, "W"), numpy_helper.from_array(bias, "b")])
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)


def run(model, x):
    return ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]


def test_large_weights_are_halved_small_ones_kept_and_the_output_moves_only_by_rounding():
    rng = np.random.default_rng(0)
    w, b = rng.standard_normal((64, 32)).astype(np.float32), rng.standard_normal(32).astype(np.float32)
    x = rng.standard_normal((1, 64)).astype(np.float32)
    before = run(graph(w, b), x)
    half, n = of.weights_to_float16(graph(w, b), min_elements=1024)
    assert n == 1
    kinds = {i.name: i.data_type for i in half.graph.initializer}
    assert kinds == {"W__fp16": TensorProto.FLOAT16, "b": TensorProto.FLOAT}
    after = run(half, x)
    exact = x.astype(np.float64) @ w.astype(np.float16).astype(np.float64) + b
    np.testing.assert_allclose(after, exact, rtol=1e-4, atol=1e-4)     # what float16 storage alone gives
    assert 0 < float(np.abs(after - before).max()) < 0.05


def test_a_weight_float16_cannot_hold_is_refused():
    w = np.full((64, 32), 1e6, dtype=np.float32)
    with pytest.raises(SystemExit, match="overflows float16"):
        of.weights_to_float16(graph(w, np.zeros(32, np.float32)), min_elements=1024)
