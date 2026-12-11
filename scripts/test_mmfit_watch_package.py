"""Tests for mmfit_watch_package: the samples-first wrap of the graph, and the reference window's refusals."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from mmfit_watch_package import reference_window, samples_first  # noqa: E402


def test_samples_first_gives_the_same_output_on_the_transposed_input(tmp_path):
    # onnx is not in the dev group (adding it would make `uv sync` remove packages other work uses); run this with
    # `uv run --with onnx pytest`. The packager itself also refuses when the wrapped graph differs from the original.
    onnx = pytest.importorskip("onnx", reason="needs onnx: uv run --with onnx pytest")
    import onnxruntime as ort
    from onnx import TensorProto, helper
    w = np.random.default_rng(0).normal(size=(6, 3)).astype(np.float32)
    g = helper.make_graph(
        [helper.make_node("ReduceMean", ["imu"], ["m"], axes=[2], keepdims=0),
         helper.make_node("MatMul", ["m", "w"], ["probs"])],
        "toy", [helper.make_tensor_value_info("imu", TensorProto.FLOAT, ["n", 6, 250])],
        [helper.make_tensor_value_info("probs", TensorProto.FLOAT, ["n", 3])],
        [helper.make_tensor("w", TensorProto.FLOAT, w.shape, w.ravel())])
    src, dst = tmp_path / "a.onnx", tmp_path / "b.onnx"
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)]), str(src))
    samples_first(src, dst)
    x = np.random.default_rng(1).normal(size=(2, 250, 6)).astype(np.float32)
    x[:, :, 0] += np.arange(250)  # a channel that differs along time, so a wrong axis shows
    got = ort.InferenceSession(str(dst)).run(None, {"window": x})[0]
    want = ort.InferenceSession(str(src)).run(None, {"imu": x.transpose(0, 2, 1).copy()})[0]
    assert np.allclose(got, want, atol=1e-5) and np.allclose(want, x.mean(axis=1) @ w, atol=1e-4)
    (inp,) = onnx.load(str(dst)).graph.input
    assert inp.name == "window" and [d.dim_value for d in inp.type.tensor_type.shape.dim][1:] == [250, 6]


def write_workout(root, w, sets, seconds=120):
    d = root / f"w{w}"
    d.mkdir()
    t = np.arange(0, seconds, 0.01) + 1000.0
    rows = np.column_stack([np.floor((t - 1000) * 30), t * 1000, np.sin(t), np.cos(t), t])
    np.save(d / f"w{w}_sw_l_acc.npy", rows)
    np.save(d / f"w{w}_sw_l_gyr.npy", rows)
    (d / f"w{w}_labels.csv").write_text("".join(f"{s},{e},{r},{x}\n" for s, e, r, x in sets))


def test_reference_window_is_the_middle_of_the_first_set(tmp_path):
    write_workout(tmp_path, "05", [(300, 900, 10, "pushups"), (1500, 2400, 10, "squats"), (3000, 3300, 9, "squats")])
    win, reps = reference_window(tmp_path, "05", "l", "squats")
    assert win.shape == (250, 6) and reps == 10
    assert abs(win[125, 2] - (1000 + (1500 + 2400) / 2 / 30)) < 0.05  # column az holds the time itself


def test_reference_window_refuses_a_missing_or_short_set(tmp_path):
    write_workout(tmp_path, "05", [(300, 360, 10, "squats")])
    with pytest.raises(SystemExit, match="shorter than 5 s"):
        reference_window(tmp_path, "05", "l", "squats")
    with pytest.raises(SystemExit, match="no lunges set"):
        reference_window(tmp_path, "05", "l", "lunges")
