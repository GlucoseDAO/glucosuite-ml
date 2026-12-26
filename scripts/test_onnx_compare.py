"""Tests for `onnx_compare.py`: two exported files run on the same input and compared.

Every test here builds its ONNX files from a real torch module through the repository's own exporter, so the
comparison runs on the same kind of file the moves produce, not on a hand-built graph.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import onnx_compare as oc  # noqa: E402

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from onnx_export import export as export_onnx  # noqa: E402


class Scale(torch.nn.Module):
    """y = x * factor, so two files differ by exactly the factor they were built with."""

    def __init__(self, factor: float = 1.0):
        super().__init__()
        self.factor = torch.nn.Parameter(torch.tensor(factor))

    def forward(self, values):
        return values * self.factor


class TwoIn(torch.nn.Module):
    def forward(self, left, right):
        return left + right, left - right


def written(tmp_path: Path, name: str, factor: float = 1.0) -> Path:
    path = tmp_path / name
    export_onnx(Scale(factor), torch.rand(2, 3), path, input_names=["values"], output_names=["scaled"],
                dynamic={"values": {0: "n"}})
    return path


def test_parse_sizes_reads_pairs():
    assert oc.parse_sizes("n=4,t=1000") == {"n": 4, "t": 1000}
    assert oc.parse_sizes("") == {} and oc.parse_sizes(None) == {}


def test_parse_sizes_refuses_what_is_not_a_pair():
    with pytest.raises(ValueError):
        oc.parse_sizes("n")
    with pytest.raises(ValueError):
        oc.parse_sizes("n=many")


def test_the_same_model_exported_twice_is_called_the_same(tmp_path):
    report = oc.compare(written(tmp_path, "old.onnx"), written(tmp_path, "new.onnx"))
    assert report["verdict"] == "same"
    assert report["max_abs_diff"] == 0.0
    assert report["per_output"]["scaled"]["identical_share"] == 1.0


def test_a_model_whose_weights_moved_is_called_different(tmp_path):
    report = oc.compare(written(tmp_path, "old.onnx", 1.0), written(tmp_path, "new.onnx", 1.5))
    assert report["verdict"] == "differs"
    assert report["per_output"]["scaled"]["max_abs_diff"] > 0.1


def test_a_difference_too_small_to_matter_still_counts_as_the_same(tmp_path):
    """Float32 adds up differently in two graphs; a millionth is not a changed model."""
    # Not the Scale module: the exporter folds its one scalar into the graph and optimises a multiply by
    # something very close to 1 away altogether, so both files come out answering identically and the test
    # would prove nothing. A linear layer keeps its weights as stored tensors, where a nudge survives.
    torch.manual_seed(0)
    base = torch.nn.Linear(3, 2)
    nudged = torch.nn.Linear(3, 2)
    nudged.load_state_dict({k: v + 1e-6 for k, v in base.state_dict().items()})
    paths = []
    for name, module in (("old.onnx", base), ("new.onnx", nudged)):
        path = tmp_path / name
        export_onnx(module, torch.rand(2, 3), path, input_names=["input"], output_names=["out"],
                    dynamic={"input": {0: "n"}})
        paths.append(path)
    report = oc.compare(*paths)
    assert report["verdict"] == "same"
    assert 0.0 < report["max_abs_diff"] < 1e-4
    assert report["same_weights"]["verdict"] == "differs", "the weights really did move"


def test_both_files_see_the_very_same_numbers(tmp_path):
    """The point of the tool: a different input in each file would compare nothing."""
    old, new = written(tmp_path, "old.onnx", 1.0), written(tmp_path, "new.onnx", 1.0)
    import onnx
    made = oc.make_inputs(onnx.load(str(old)), {"n": 5}, 2, seed=3)
    again = oc.make_inputs(onnx.load(str(new)), {"n": 5}, 2, seed=3)
    assert set(made) == {"values"}
    assert made["values"].shape == (5, 3)
    assert np.array_equal(made["values"], again["values"])


def test_a_free_axis_takes_the_size_it_is_given(tmp_path):
    report = oc.compare(written(tmp_path, "old.onnx"), written(tmp_path, "new.onnx"), sizes={"n": 7})
    assert report["input_shapes"]["values"] == [7, 3]


def test_a_free_axis_nobody_named_falls_back(tmp_path):
    report = oc.compare(written(tmp_path, "old.onnx"), written(tmp_path, "new.onnx"), free=9)
    assert report["input_shapes"]["values"] == [9, 3]


def test_two_files_that_take_different_things_are_refused(tmp_path):
    one = written(tmp_path, "one.onnx")
    other = tmp_path / "other.onnx"
    export_onnx(TwoIn(), (torch.rand(2, 3), torch.rand(2, 3)), other, input_names=["left", "right"],
                output_names=["sum", "difference"])
    with pytest.raises(ValueError, match="nothing to compare"):
        oc.compare(one, other)


def test_every_output_is_reported_on_its_own(tmp_path):
    paths = []
    for name in ("old.onnx", "new.onnx"):
        path = tmp_path / name
        export_onnx(TwoIn(), (torch.rand(2, 3), torch.rand(2, 3)), path, input_names=["left", "right"],
                    output_names=["sum", "difference"])
        paths.append(path)
    report = oc.compare(*paths)
    assert set(report["per_output"]) == {"sum", "difference"}


def test_real_inputs_are_used_in_place_of_random_ones(tmp_path):
    old, new = written(tmp_path, "old.onnx", 1.0), written(tmp_path, "new.onnx", 2.0)
    real = {"values": np.zeros((4, 3), dtype=np.float32)}
    report = oc.compare(old, new, inputs=real)
    assert report["input_shapes"]["values"] == [4, 3]
    assert report["verdict"] == "same", "doubling zero is still zero: the given input really was used"


def test_the_opset_of_each_file_is_reported(tmp_path):
    report = oc.compare(written(tmp_path, "old.onnx"), written(tmp_path, "new.onnx"))
    assert report["opset"] == {"old": 18, "new": 18}


def test_the_same_weights_are_reported_as_the_same(tmp_path):
    torch.manual_seed(0)
    layer = torch.nn.Linear(3, 2)
    paths = []
    for name in ("old.onnx", "new.onnx"):
        path = tmp_path / name
        export_onnx(layer, torch.rand(2, 3), path, input_names=["input"], output_names=["out"])
        paths.append(path)
    assert oc.compare(*paths)["same_weights"]["verdict"] == "same"


def test_weights_cannot_be_told_apart_when_a_file_stores_none(tmp_path):
    """A graph whose only constant was folded inline stores nothing, and the tool says so rather than guessing."""
    report = oc.compare(written(tmp_path, "old.onnx"), written(tmp_path, "new.onnx"))
    assert report["same_weights"]["verdict"] == "cannot_tell"
