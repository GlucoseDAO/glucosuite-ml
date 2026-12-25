"""Tests for onnx_export: the written file answers as the module does, and a file that does not is refused.

These run the real exporter on real little modules; nothing is mocked. They need torch, onnx and onnxscript, so
the plain `uv run pytest` skips them; the full run is
`uv run --with torch --with onnx --with onnxscript --with onnxruntime pytest scripts/test_onnx_export.py`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxscript")
pytest.importorskip("onnxruntime")
import onnx_export as ox  # noqa: E402


class Chain(torch.nn.Module):
    """A food model's shape in miniature: normalisation, a small network, the inverse of the target scaling."""

    def __init__(self, out: int = 5):
        super().__init__()
        torch.manual_seed(0)
        self.net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, stride=2), torch.nn.GELU(),
                                       torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(8, out))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pixels):
        return torch.clamp(torch.exp(self.net((pixels - self.mean) / self.std)) - 1.0, min=0.0)


class Noisy(torch.nn.Module):
    """A module whose answer changes every call: the graph can only freeze one of them, so the check must refuse."""

    def forward(self, x):
        return x.mean(dim=(1, 2, 3), keepdim=True).squeeze(-1).squeeze(-1) + torch.randn(x.shape[0], 1) * 100


class Pair(torch.nn.Module):
    """Two inputs in, two outputs out, to check the names and the order are kept."""

    def forward(self, a, b):
        return a + b, a * 2


def test_file_answers_as_the_module_does(tmp_path):
    m, x = Chain(), torch.rand(1, 3, 64, 64)
    report = ox.export(m, x, tmp_path / "m.onnx", input_names=["pixels"], output_names=["nutrition"],
                       dynamic={"pixels": {0: "n"}})
    assert report["opset"] == ox.OPSET
    assert report["max_abs_diff"] < 1e-4
    assert report["checked_batches"] == [1, 3]  # the example, and a second batch size through the dynamic axis
    assert report["bytes"] == (tmp_path / "m.onnx").stat().st_size

    import onnxruntime as ort
    session = ort.InferenceSession(str(tmp_path / "m.onnx"))
    other = torch.rand(4, 3, 64, 64)  # a batch neither the export nor the check saw
    with torch.inference_mode():
        want = m(other).numpy()
    got = session.run(None, {"pixels": other.numpy()})[0]
    assert got.shape == want.shape == (4, 5)
    assert np.abs(got - want).max() < 1e-4


def test_answers_in_the_hundreds_are_judged_in_relative_terms(tmp_path):
    """A food model answers in grams and kilocalories. Two graphs adding float32 up differently are out by far
    more than 1e-4 there, and the file is still the right one: the fine-tuned DINOv2-small model was out by
    2.75e-4 (job 7014265). What must be refused is a difference that matters beside the answer's own size.
    """
    class Big(Chain):
        def forward(self, pixels):
            return super().forward(pixels) * 400.0 + 500.0  # kilocalories, not a fraction

    report = ox.export(Big(), torch.rand(1, 3, 64, 64), tmp_path / "big.onnx",
                       input_names=["pixels"], output_names=["nutrition"], dynamic={"pixels": {0: "n"}})
    assert report["max_rel_diff"] < 1e-5

    kcal, drifted = np.array([500.0, 120.0]), np.array([500.000275, 120.000275])  # the real model's own gap
    assert ox.agrees(drifted, kcal, atol=1e-4, rtol=1e-4)[0]
    assert not ox.agrees(drifted, kcal, atol=1e-4, rtol=0.0)[0]  # the rule before this run: a good file refused
    assert not ox.agrees(np.array([0.0, 0.0]), kcal, atol=1e-4, rtol=1e-4)[0]  # a relative rule alone, zeroed out
    assert not ox.agrees(np.array([np.nan, 1.0]), np.array([np.nan, 1.0]), atol=1.0, rtol=1.0)[0]
    ok, worst, rel = ox.agrees(drifted, kcal, atol=1e-4, rtol=1e-4)
    assert ok and worst == pytest.approx(2.75e-4) and rel == pytest.approx(2.75e-4 / 120.0, rel=1e-3)


class Heavy(torch.nn.Module):
    """Weights big enough that the exporter would rather keep them in a file of their own: about 8 MB."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.fc = torch.nn.Sequential(torch.nn.Linear(1000, 1000), torch.nn.GELU(), torch.nn.Linear(1000, 1000))

    def forward(self, x):
        return self.fc(x)


def test_the_weights_stay_in_the_one_file_a_phone_can_load(tmp_path):
    """The exporter puts the weights beside the graph unless told not to, and a published model must be one
    file: 88 MB of a food model's weights went into a `.onnx.data` file on the first real run (job 7014265).
    """
    out = tmp_path / "one"
    report = ox.export(Heavy(), torch.rand(2, 1000), out / "heavy.onnx", input_names=["x"], output_names=["y"],
                       dynamic={"x": {0: "n"}})
    assert report["self_contained"]
    assert sorted(q.name for q in out.iterdir()) == ["heavy.onnx"]
    assert report["bytes"] > 8_000_000  # the weights are in it, not merely referenced

    import onnxruntime as ort  # the file alone, moved away from everything the export left
    moved = tmp_path / "moved.onnx"
    moved.write_bytes((out / "heavy.onnx").read_bytes())
    assert ort.InferenceSession(str(moved)).run(None, {"x": torch.rand(3, 1000).numpy()})[0].shape == (3, 1000)


def test_weights_beside_the_file_are_allowed_only_when_asked_for(tmp_path):
    split = tmp_path / "split"
    report = ox.export(Heavy(), torch.rand(2, 1000), split / "heavy.onnx", input_names=["x"], output_names=["y"],
                       dynamic={"x": {0: "n"}}, external_data=True)
    assert report["self_contained"] is False
    assert sorted(q.name for q in split.iterdir()) == ["heavy.onnx", "heavy.onnx.data"]
    assert report["bytes"] < 1_000_000  # the graph alone


def test_a_file_that_disagrees_with_the_module_is_refused(tmp_path):
    with pytest.raises(ValueError, match="disagree"):
        ox.export(Noisy(), torch.rand(2, 3, 8, 8), tmp_path / "noisy.onnx",
                  input_names=["x"], output_names=["y"], dynamic={"x": {0: "n"}})
    assert (tmp_path / "noisy.onnx").exists()  # written anyway, so the refusal can be looked at


def test_an_opset_the_exporter_cannot_give_is_refused_rather_than_renamed(tmp_path):
    """Asking for 17 makes the exporter down-convert; whatever it does, the report never claims an opset the file
    does not carry."""
    import onnx
    try:
        report = ox.export(Chain(), torch.rand(1, 3, 64, 64), tmp_path / "m17.onnx",
                           input_names=["pixels"], output_names=["nutrition"], opset=17)
    except ValueError as e:
        assert "opset 17" in str(e)
        return
    written = {d.domain: d.version for d in onnx.load(str(tmp_path / "m17.onnx")).opset_import}
    assert report["opset"] == 17 == written.get("", written.get("ai.onnx"))


def test_two_inputs_and_two_outputs_keep_their_names_and_order(tmp_path):
    a, b = torch.rand(2, 3), torch.rand(2, 3)
    ox.export(Pair(), (a, b), tmp_path / "pair.onnx", input_names=["a", "b"], output_names=["sum", "twice"],
              dynamic={"a": {0: "n"}, "b": {0: "n"}})
    import onnxruntime as ort
    session = ort.InferenceSession(str(tmp_path / "pair.onnx"))
    assert [i.name for i in session.get_inputs()] == ["a", "b"]
    assert [o.name for o in session.get_outputs()] == ["sum", "twice"]
    got_sum, got_twice = session.run(None, {"a": a.numpy(), "b": b.numpy()})
    assert np.abs(got_sum - (a + b).numpy()).max() < 1e-6
    assert np.abs(got_twice - (a * 2).numpy()).max() < 1e-6


def test_a_wrong_number_of_example_tensors_is_refused(tmp_path):
    with pytest.raises(ValueError, match="example tensors"):
        ox.export(Pair(), torch.rand(2, 3), tmp_path / "x.onnx", input_names=["a", "b"], output_names=["sum", "twice"])


def test_a_dynamic_axis_on_an_input_that_does_not_exist_is_refused(tmp_path):
    with pytest.raises(ValueError, match="not in input_names"):
        ox.export(Chain(), torch.rand(1, 3, 64, 64), tmp_path / "x.onnx", input_names=["pixels"],
                  output_names=["nutrition"], dynamic={"pixel": {0: "n"}})


def test_an_axis_label_used_twice_ties_the_two_inputs_together(tmp_path):
    """Two inputs sharing the label `n` carry one and the same axis in the graph, as `dynamic_axes` tied them.

    Read from the graph, not from a run: a graph with two separate axes still runs when both are given the same
    size, so running it proves nothing. It does not prove the tying either, measured 2026-12-24: where the module
    itself forces the two batch sizes equal (`a + b` here), torch.export unifies the axes whether or not we hand
    it one `Dim`, and this test passes with the tying taken out. It holds the written graph's contract: both
    inputs carry one named axis, whatever a later exporter does.
    """
    import onnx
    a, b = torch.rand(2, 3), torch.rand(2, 3)
    ox.export(Pair(), (a, b), tmp_path / "tied.onnx", input_names=["a", "b"], output_names=["sum", "twice"],
              dynamic={"a": {0: "n"}, "b": {0: "n"}})
    graph = onnx.load(str(tmp_path / "tied.onnx")).graph
    axis = {i.name: i.type.tensor_type.shape.dim[0].dim_param for i in graph.input}
    assert axis["a"] and axis["a"] == axis["b"], f"the two batch axes are not the same one: {axis}"

    import onnxruntime as ort
    session = ort.InferenceSession(str(tmp_path / "tied.onnx"))
    got = session.run(None, {"a": torch.rand(5, 3).numpy(), "b": torch.rand(5, 3).numpy()})
    assert got[0].shape == (5, 3)


def test_a_module_with_no_dynamic_axis_is_checked_on_the_example_alone(tmp_path):
    report = ox.export(Chain(), torch.rand(2, 3, 64, 64), tmp_path / "fixed.onnx",
                       input_names=["pixels"], output_names=["nutrition"])
    assert report["checked_batches"] == [2]


def test_an_axis_the_graph_pinned_is_named_rather_than_left_to_onnxruntime(tmp_path):
    """The failure this guards: MiVOLO's face-age export (job 7033893, 25 December) wrote a graph whose batch
    axis was a constant 1, though the call asked it to vary. Before the guard, the first sign was onnxruntime
    refusing the second batch with "Got: 3 Expected: 1", which names neither the axis nor the asking.

    Exported with no dynamic axis at all, so the written graph really does pin the batch, then asked the
    question the guard asks: a real file, a real graph, nothing mocked.
    """
    import onnx
    path = tmp_path / "pinned.onnx"
    ox.export(Chain(), torch.rand(2, 3, 64, 64), path, input_names=["pixels"], output_names=["nutrition"])
    said = ox._axes_that_did_not_vary(onnx.load(str(path)), {"pixels": {0: "n"}})
    assert len(said) == 1
    assert "pixels axis 0" in said[0] and "n" in said[0] and "fixed at 2" in said[0]


def test_an_axis_that_does_vary_draws_no_complaint(tmp_path):
    """The other side of the guard: a graph that really varies must pass it, or every export would be refused."""
    import onnx
    path = tmp_path / "varies.onnx"
    ox.export(Chain(), torch.rand(2, 3, 64, 64), path, input_names=["pixels"], output_names=["nutrition"],
              dynamic={"pixels": {0: "n"}})
    assert ox._axes_that_did_not_vary(onnx.load(str(path)), {"pixels": {0: "n"}}) == []


def test_an_axis_beyond_the_written_graph_is_said_as_that(tmp_path):
    """A rank that does not match is a different fault from a pinned axis, and says so rather than crashing."""
    import onnx
    path = tmp_path / "rank.onnx"
    ox.export(Chain(), torch.rand(2, 3, 64, 64), path, input_names=["pixels"], output_names=["nutrition"])
    said = ox._axes_that_did_not_vary(onnx.load(str(path)), {"pixels": {9: "nowhere"}})
    assert len(said) == 1 and "4 axes" in said[0] and "axis 9" in said[0]


class ReadsTheBatchAsANumber(torch.nn.Module):
    """A miniature of what pinned MiVOLO's face-age graph: a shape read out as a Python integer.

    `faceage_export_mivolo.py` rewrites `fold` as a transposed convolution and reads shapes with `int()` to keep
    the weights constant; one of those reads turns the batch into a constant too. Here it is in three lines.
    """

    def forward(self, pixels):
        n = int(pixels.shape[0])
        return pixels.reshape(n, -1).sum(1, keepdim=True)


def test_export_refuses_a_module_that_turns_a_varying_axis_into_a_number(tmp_path):
    """End to end: the refusal comes from export() itself, naming the input and the axis, before any caller sees
    a dimension mismatch from onnxruntime."""
    with pytest.raises(ValueError) as e:
        ox.export(ReadsTheBatchAsANumber(), torch.rand(2, 3, 4, 4), tmp_path / "pinned_by_module.onnx",
                  input_names=["pixels"], output_names=["total"], dynamic={"pixels": {0: "n"}})
    assert "pixels axis 0" in str(e.value) and "fixed at 2" in str(e.value)
    assert (tmp_path / "pinned_by_module.onnx").exists(), "the refused file is kept, for looking at"


class OverTime(torch.nn.Module):
    """A signal model: the varying axis is the length, not the batch, as the fingertip heart-rate graph is."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.f = torch.nn.Conv1d(1, 4, 5, padding=2)

    def forward(self, signal):
        return self.f(signal).mean(1)


def test_a_model_that_varies_in_time_is_checked_at_a_second_length(tmp_path):
    """Before this, a model with no varying batch axis was checked at the one size its example had, so the file
    could refuse every other length and the export would still pass."""
    report = ox.export(OverTime(), torch.rand(1, 1, 600), tmp_path / "time.onnx",
                       input_names=["signal"], output_names=["level"], dynamic={"signal": {2: "T"}})
    assert report["checked_shapes"] == [[[1, 1, 600]], [[1, 1, 601]]]


def test_two_inputs_sharing_a_label_are_varied_together(tmp_path):
    """The second size keeps the tie the graph keeps: one size per label, not per input."""
    class Pair(torch.nn.Module):
        def forward(self, left, right):
            return (left + right).sum(1)

    report = ox.export(Pair(), (torch.rand(2, 7), torch.rand(2, 7)), tmp_path / "pair.onnx",
                       input_names=["left", "right"], output_names=["total"],
                       dynamic={"left": {0: "n"}, "right": {0: "n"}}, check_batch=5)
    assert report["checked_shapes"] == [[[2, 7], [2, 7]], [[5, 7], [5, 7]]]


def test_the_second_size_can_be_turned_off(tmp_path):
    """A model that only accepts certain sizes keeps the escape hatch it had: check_batch=0 checks the example
    alone, and the report says so rather than implying a second size was tried."""
    report = ox.export(OverTime(), torch.rand(1, 1, 600), tmp_path / "once.onnx",
                       input_names=["signal"], output_names=["level"], dynamic={"signal": {2: "T"}},
                       check_batch=0)
    assert report["checked_shapes"] == [[[1, 1, 600]]]
