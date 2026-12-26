# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.5", "onnx", "onnxruntime", "onnxscript", "numpy>=2.0"]
# ///
"""Export a torch module to one ONNX file with the torch.export exporter, and check the file before returning it.

Every export in this repository goes through `export()` here, rather than calling `torch.onnx.export` itself:

* The TorchScript exporter (`dynamo=False`) is deprecated and warns since PyTorch 2.9; the torch.export one is
  what stays. The deprecation warning in a script we touch is a blocker (CLAUDE.md §5).
* An export that runs is not an export that is right. `export()` runs the written file through onnxruntime and
  compares it with the module itself, on the example and on a second batch of another size where a batch axis is
  declared dynamic, and refuses the file when they differ by more than `atol`. A silent mismatch between the
  weights we trained and the file we publish is the one failure a card cannot show.
* The exporter splits the weights into a `.onnx.data` file beside the graph unless told not to. What we publish
  is one file, which a phone or a browser loads on its own, so `export()` asks for one and refuses a file whose
  weights ended up beside it. The app's Hugging Face import leaves those files out altogether (glucowatch's
  lead, 2026-12-24), so a split model reaches a phone as a graph with no weights and will not open at all.
* The exporter may hand back a different opset than the one asked for (asking for 17 makes it down-convert, and
  the down-conversion can fail quietly). `export()` reads the opset back out of the written file and refuses it
  when it is not the one asked for, so "opset 17" in a model card is never a guess.
* An axis asked to vary can come out pinned to a number, and the file then works at the example's size and
  refuses every other one. `export()` reads the written graph's own input shapes and names the pinned axis,
  rather than leaving it to surface as a dimension mismatch from onnxruntime with no hint of its cause.
  It then runs the file at a second size on every axis asked to vary, not only on the batch: a model whose
  varying axis is the length of a signal was checked at one length before.

Opset 18 is the default: it is what the torch.export exporter emits without down-converting, and the models we
publish already run at 18 in the app (face-age-mivolo) and in the browser page.

    from onnx_export import export
    report = export(chain, torch.rand(1, 3, 224, 224), out / "model.onnx",
                    input_names=["pixels"], output_names=["nutrition"], dynamic={"pixels": {0: "n"}})

`report` is a plain dict (`opset`, `bytes`, `max_abs_diff`, `checked_batches`), ready to write into a manifest.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

OPSET = 18


def _outputs(value: Any) -> list[np.ndarray]:
    """A module's return, as a flat list of arrays, whatever shape the module returns it in."""
    if isinstance(value, torch.Tensor):
        value = [value]
    elif isinstance(value, Mapping):
        value = [value[k] for k in sorted(value)]
    return [v.detach().cpu().numpy() for v in value]


def agrees(got: np.ndarray, want: np.ndarray, atol: float, rtol: float) -> tuple[bool, float, float]:
    """Do the file's answers and the module's agree? Returns (yes or no, worst absolute, worst relative).

    Allowed where every value is within `atol + rtol * |want|`, numpy's rule. Both parts are needed: a food
    model answers in the hundreds, where float32 added up in two graphs differs by a few ten-thousandths and
    means nothing, while a relative rule alone would let a wrong zero through. A NaN agrees with nothing.
    """
    want, got = np.asarray(want, dtype=np.float64), np.asarray(got, dtype=np.float64)
    diff = np.abs(got - want)
    rel = diff / np.maximum(np.abs(want), 1e-12)
    ok = bool((diff <= atol + rtol * np.abs(want)).all())
    return ok, float(diff.max(initial=0.0)), float(rel.max(initial=0.0))


def _dynamic_shapes(dynamic: Mapping[str, Mapping[int, str]] | None,
                    input_names: Sequence[str]) -> dict[str, dict[int, Any]] | None:
    """`{"pixels": {0: "n"}}` as the torch.export exporter wants it, one `Dim` per named axis.

    One `Dim` object per name, so two inputs sharing an axis name are tied together, as `dynamic_axes` tied them.
    """
    if not dynamic:
        return None
    unknown = sorted(set(dynamic) - set(input_names))
    if unknown:
        raise ValueError(f"dynamic names an input that is not in input_names: {unknown}")
    dims: dict[str, Any] = {}
    out: dict[str, dict[int, Any]] = {}
    for name in input_names:
        axes = dynamic.get(name) or {}
        out[name] = {int(axis): dims.setdefault(label, torch.export.Dim(label)) for axis, label in axes.items()}
    return out


def _axes_that_did_not_vary(model: Any, dynamic: Mapping[str, Mapping[int, str]] | None) -> list[str]:
    """Which axes asked to vary came out pinned to a number in the written graph, as sentences.

    The exporter can quietly turn a size into a constant: a module that reads an axis as a Python integer, or a
    `Dim` the tracer decided could only ever be what the example had. The file then loads and answers correctly
    at the example's size and refuses every other size, which onnxruntime reports as a dimension mismatch far
    from its cause. Asking the graph what it actually declares turns that into one sentence naming the axis.
    """
    if not dynamic:
        return []
    shapes = {i.name: i.type.tensor_type.shape.dim for i in model.graph.input}
    said = []
    for name in sorted(dynamic):
        dims = shapes.get(name)
        if dims is None:
            said.append(f"input {name} is not in the written graph, so its varying axes cannot be checked")
            continue
        for axis, label in sorted((dynamic.get(name) or {}).items()):
            if axis >= len(dims):
                said.append(f"input {name} has {len(dims)} axes in the written graph, so axis {axis} ({label}) "
                            f"is not there")
            elif not dims[axis].dim_param:
                said.append(f"input {name} axis {axis}, asked to vary as {label}, is fixed at "
                            f"{dims[axis].dim_value} in the written graph")
    return said


def _second_size(args: Sequence[torch.Tensor], dynamic: Mapping[str, Mapping[int, str]] | None,
                 input_names: Sequence[str], check_batch: int) -> tuple[torch.Tensor, ...] | None:
    """A second set of inputs, every axis asked to vary at a different size. None where there is nothing to vary.

    A model whose varying axis is not the batch used to go unchecked at its only varying axis: the fingertip
    heart-rate graph takes any number of samples, and the export checked the one length the example had. Each
    label gets one size, so two inputs sharing a label stay tied as the graph ties them. Axis 0 takes
    `check_batch`, the caller's batch size; any other axis takes one more than the example, which is a
    different length without demanding that the model accept a much longer one.
    """
    if not dynamic or not check_batch:
        return None
    sizes: dict[str, int] = {}
    for name, axes in sorted(dynamic.items()):
        if name not in input_names:
            continue
        a = args[list(input_names).index(name)]
        for axis, label in sorted(axes.items()):
            want = check_batch if axis == 0 else int(a.shape[axis]) + 1
            sizes[label] = min(sizes[label], want) if label in sizes else want
    if not sizes:
        return None
    second, moved = [], False
    for name, a in zip(input_names, args):
        shape = list(a.shape)
        for axis, label in (dynamic.get(name) or {}).items():
            if shape[axis] != sizes[label]:
                shape[axis], moved = sizes[label], True
        second.append(torch.rand(*shape, dtype=a.dtype) if shape != list(a.shape) else a)
    return tuple(second) if moved else None


def export(module: torch.nn.Module, example: torch.Tensor | Sequence[torch.Tensor], path: Path | str, *,
           input_names: Sequence[str], output_names: Sequence[str],
           dynamic: Mapping[str, Mapping[int, str]] | None = None,
           opset: int = OPSET, atol: float = 1e-4, rtol: float = 1e-4, check_batch: int = 3,
           external_data: bool = False) -> dict[str, Any]:
    """Write `module` to `path` as ONNX and check the written file against the module. Returns a report.

    `example` is one input tensor, or the tuple of them in the order of `input_names`. `dynamic` names the axes
    that vary, `{"pixels": {0: "n"}}`, as `dynamic_axes` did. **Each name in `input_names` must be the name of
    the module's own `forward` parameter**, because `dynamic` is passed on as torch.export's `dynamic_shapes`,
    which matches on the parameter names and not on the names the ONNX file will carry. Give a name that is
    not a parameter and the export stops with a message about top-level keys, naming the parameters it wanted.

    An example of zeros makes the check below nearly worthless: a model answers much the same everywhere on
    silence, so a graph that is wrong on real input still agrees with the module on zeros. Hand it real data
    where there is any (`gait_phone_fda.py` exports from a recorded walk, `finger_hr_export.py` from a pulse). Raises `ValueError` when the file's opset is not
    `opset`, or when onnxruntime's answers differ from the module's by more than `atol + rtol * |answer|`; the
    file is still written, so a refused export can be looked at.

    One file by default. The torch.export exporter puts the weights in a `.onnx.data` file beside the graph
    unless told otherwise, and 88 MB of a food model's weights left that way (measured 2026-12-24) would publish
    a model no phone or browser can load on its own. `external_data=True` allows the split, for a model over the
    2 GB a single protobuf holds.

    The tolerance has both parts on purpose. A food model answers in grams and kilocalories, so its numbers run
    into the hundreds, and float32 adds up differently in two graphs: the fine-tuned DINOv2-small model differs
    by 2.75e-4 in absolute terms and by about a millionth in relative terms (measured 2026-12-24). An absolute
    tolerance alone would refuse that good file, and a relative one alone would let a wrong zero through.
    """
    import onnx
    import onnxruntime as ort

    path = Path(path)
    args = (example,) if isinstance(example, torch.Tensor) else tuple(example)
    if len(args) != len(input_names):
        raise ValueError(f"{len(args)} example tensors for {len(input_names)} input names")
    module = module.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(module, args, str(path), input_names=list(input_names), output_names=list(output_names),
                          dynamic_shapes=_dynamic_shapes(dynamic, input_names), opset_version=opset, dynamo=True,
                          external_data=external_data)
    beside = sorted(q.name for q in path.parent.glob(path.name + "*") if q != path)
    if beside and not external_data:
        raise ValueError(f"{path.name}: the exporter put the weights beside the file ({', '.join(beside)}); "
                         f"what we publish is one file a phone or a browser can load on its own")

    model = onnx.load(str(path), load_external_data=False)
    written = {d.domain: d.version for d in model.opset_import}
    got = written.get("", written.get("ai.onnx"))
    if got != opset:
        raise ValueError(f"{path.name}: asked for opset {opset}, the file says {got}; "
                         f"the exporter could not convert the graph to that opset")
    fixed = _axes_that_did_not_vary(model, dynamic)
    if fixed:
        raise ValueError(f"{path.name}: {'; '.join(fixed)}. The graph pinned an axis that was asked to vary, so "
                         f"the file takes one input size only. Give an example tensor with more than one along "
                         f"that axis, or find what in the module turned the size into a constant")

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    batches = [args]
    second = _second_size(args, dynamic, input_names, check_batch)
    if second is not None:
        batches.append(second)
    worst, worst_rel, allowed = 0.0, 0.0, True
    for batch in batches:
        with torch.inference_mode():
            want = _outputs(module(*batch))
        got_out = session.run(None, {n: a.detach().cpu().numpy() for n, a in zip(input_names, batch)})
        if len(got_out) != len(want):
            raise ValueError(f"{path.name}: the file returns {len(got_out)} outputs, the module {len(want)}")
        for name, a, b in zip(output_names, got_out, want):
            if a.shape != b.shape:
                raise ValueError(f"{path.name}: output {name} has shape {a.shape} in the file, {b.shape} in the module")
            ok, d, rel = agrees(a, b, atol, rtol)
            allowed, worst, worst_rel = allowed and ok, max(worst, d), max(worst_rel, rel)
    if not allowed:
        raise ValueError(f"{path.name}: the exported file and the module disagree, worst {worst:.3g} in absolute "
                         f"terms and {worst_rel:.3g} relative, over the tolerance {atol:.3g} + {rtol:.3g} of the "
                         f"answer; it was written anyway, for looking at")
    return {"opset": opset, "bytes": path.stat().st_size, "max_abs_diff": worst, "max_rel_diff": worst_rel,
            "checked_batches": [int(b[0].shape[0]) for b in batches], "self_contained": not external_data,
            "checked_shapes": [[list(t.shape) for t in b] for b in batches]}
