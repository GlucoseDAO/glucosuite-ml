"""Tests for me_flow_onnx: the exported step against the package's own model, on moving colours and odd image sizes."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
for need in ("rppg", "torch", "h5py", "onnxruntime"):
    pytest.importorskip(need)
import importlib.util  # noqa: E402

import me_flow_onnx as m  # noqa: E402

WEIGHTS = Path(importlib.util.find_spec("rppg").origin).parent / "weights" / "ME.rlap.weights.h5"


def crops(n: int = 40) -> np.ndarray:
    rng = np.random.default_rng(0)
    face = rng.uniform(0.2, 0.8, (36, 36, 3))
    beat = 0.01 * np.sin(2 * np.pi * 1.2 * np.arange(n) / 30)
    return np.clip(face[None] + beat[:, None, None, None] + rng.normal(0, 0.005, (n, 36, 36, 3)), 0, 1).astype(np.float32)


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    d = tmp_path_factory.mktemp("flow")
    want, start = m.package_pulse(WEIGHTS, crops(), "float32")
    state = m.flat_state(start)
    m.export(m.build(m.read_weights(WEIGHTS)), state, d / "model.onnx")
    (d / "state.json").write_text(json.dumps({f"state_{k}": x.tolist() for k, x in enumerate(state)}))
    return d, want, state


def test_the_file_gives_the_packages_pulse(exported):
    d, want, state = exported
    got = m.onnx_pulse(d / "model.onnx", state, crops())
    assert want.std() > 0 and np.abs(got - want).max() < m.TOLERANCE * want.std()


def test_the_time_step_and_the_memory_both_matter(exported):
    d, want, state = exported
    assert np.abs(m.onnx_pulse(d / "model.onnx", state, crops(), step=1 / 10) - want).max() > 0.01 * want.std()
    assert np.abs(m.onnx_pulse(d / "model.onnx", [np.zeros_like(s) for s in state], crops()) - want).max() > 0.01 * want.std()


def test_the_scorer_and_the_apps_manifest_take_the_file(exported):
    from rppg_face_package import io, manifest
    from score_rppg_zoo_mcd import MeRppg
    d, want, _ = exported
    frames = [(k, np.round(c * 255).astype(np.uint8)) for k, c in enumerate(crops())]
    pulse, kept = MeRppg(d).pulse(np.arange(40) / 30, iter(frames))
    assert len(pulse) == len(kept) == 40 and np.corrcoef(pulse, want)[0, 1] > 0.99
    inputs, outputs = io(d / "model.onnx")
    state = [n for n, _ in inputs[1:-1]]
    made = manifest([("arg_0.1", inputs[0][1]), *inputs[1:]], outputs, state, None)
    assert made["input"]["state"]["outputs"] == [f"next_{k}" for k in range(len(state))]


def test_on_the_even_clock_an_uneven_video_gives_the_packages_own_pulse(exported):
    """24 frames a second with steps of 31 to 48 ms, as MCD-rPPG's phone: the file on the 30 Hz clock against the
    package fed the same frames and times (the package in half precision, so not to the last digit)."""
    import score_rppg_zoo_mcd as z
    d, _, _ = exported
    rng = np.random.default_rng(1)
    times = 100 + np.cumsum(rng.choice([0.031, 0.047, 0.048], 240))
    beat = 3 * np.sin(2 * np.pi * 1.2 * times)
    face = rng.integers(60, 180, (36, 36, 3))
    frames = [(k, np.clip(face + beat[k], 0, 255).astype(np.uint8)) for k in range(5, 240)]  # no face in the first five
    z.load_model("ME-flow.rlap")
    want, want_t = z.zoo_pulse(times, iter(frames))
    got, got_t = z.MeRppg(d, 30.0).pulse(times, iter(frames))
    assert len(got) == len(want) and np.allclose(got_t, want_t) and np.corrcoef(got, want)[0, 1] > 0.999
    free, _ = z.MeRppg(d).pulse(times, iter(frames))
    assert len(free) == len(frames) < len(got)
    empty = z.MeRppg(d, 30.0).pulse(times, iter([]))
    assert len(empty[0]) == len(empty[1]) == 0
