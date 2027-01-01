"""Tests for score_rppg_zoo_mcd: the boxes kept per frame, the crops cut from them, the zoo model run on them (state
not carried between videos), the window cutting it shares with score_rppg_mcd, and the table on shared windows.

The zoo model test loads open-rppg's real ME-flow.rlap; it runs inside the script's own environment
(`uv run --script scripts/score_rppg_zoo_mcd.py` pins it), so it is skipped where `rppg` is not installed."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
cv2 = pytest.importorskip("cv2")
from score_rppg_mcd import GRID_HZ, WINDOW_S, cut_windows  # noqa: E402
import score_rppg_zoo_mcd as z  # noqa: E402


def write_video(path: Path, frames: list[np.ndarray], fps: float = 30.0) -> Path:
    """A lossless AVI (FFV1), so the pixels read back are the pixels written; opencv's raw fourcc 0 does not
    round-trip them here."""
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), fps, (w, h))
    for f in frames:
        vw.write(f[:, :, ::-1].copy())
    vw.release()
    return path


def test_weight_name_maps_every_zoo_model_and_refuses_others():
    assert z.weight_name("ME-flow.rlap") == "ME.rlap.weights.h5"
    assert z.weight_name("PhysNet.pure") == "physnet.pure.weights.h5"
    assert z.weight_name("TSCAN.rlap") == "TSCAN.rlap.weights.h5"
    assert len({z.weight_name(m) for m in z.MODELS}) == len(z.MODELS) == 15  # one weight file each, none shared
    with pytest.raises(ValueError, match="not one of"):
        z.weight_name("ME-chunk.rlap")


def test_find_boxes_of_a_video_without_a_face_keeps_every_frame_unboxed(tmp_path):
    pytest.importorskip("mediapipe")
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (48, 64, 3), dtype=np.uint8) for _ in range(12)]
    info = z.find_boxes(write_video(tmp_path / "v.avi", frames), tmp_path / "b" / "v.npz")
    d = np.load(tmp_path / "b" / "v.npz")
    assert info["frames"] == len(d["box"]) == len(frames) and info["before_first_face"] == len(frames)
    assert (d["box"] == -1).all() and not d["found"].any() and info["without_face"] == len(frames)


def test_crops_from_boxes_cut_each_frame_by_its_own_box_and_skip_unboxed(tmp_path):
    rng = np.random.default_rng(1)
    frames = [rng.integers(0, 255, (48, 64, 3), dtype=np.uint8) for _ in range(6)]
    video = write_video(tmp_path / "v.avi", frames)
    box = np.array([[-1, -1, -1, -1], [2, 20, 3, 30], [2, 20, 3, 30], [5, 40, 10, 60], [5, 40, 10, 60], [0, 48, 0, 64]],
                   np.int32)
    got = list(z.crops_from_boxes(video, box))
    assert [k for k, _ in got] == [1, 2, 3, 4, 5]
    for k, img in got:
        y0, y1, x0, x1 = box[k]
        assert img.dtype == np.uint8 and np.array_equal(img, frames[k][y0:y1, x0:x1])
    assert [k for k, _ in z.crops_from_boxes(video, box[:3])] == [1, 2]  # frames past the boxes are dropped


def test_cut_windows_finds_the_same_rate_in_a_pulse_and_a_ppg_on_different_clocks():
    rng = np.random.default_rng(2)
    t_model = 100.0 + np.cumsum(rng.uniform(0.028, 0.038, 4000))  # uneven frames
    t_ppg = 100.5 + np.arange(0, 125, 0.01)  # 100 Hz, starting later
    hz = 1.3  # 78 bpm
    rows = cut_windows("7", "before", np.sin(2 * np.pi * hz * t_model), t_model, 3,
                       np.sin(2 * np.pi * hz * t_ppg + 1.0), t_ppg, 0)
    shared = min(t_model[-1], t_ppg[-1]) - max(t_model[0], t_ppg[0])
    assert len(rows) == int(shared // WINDOW_S) and [r["window"] for r in rows] == list(range(len(rows)))
    for r in rows:
        assert abs(r["hr_model"] - 78) < 1 and abs(r["hr_truth"] - 78) < 1 and r["frames_without_face"] == 3


def test_cut_windows_of_too_short_a_pulse_gives_none():
    assert cut_windows("7", "after", np.array([0.1]), np.array([1.0]), 0, np.zeros(10), np.arange(10.0), 0) == []


def write_run(d: Path, model: str, rows: list[tuple]) -> Path:
    d.mkdir(parents=True)
    with (d / "windows.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["person", "step", "window", "hr_model", "hr_truth"])
        w.writerows(rows)
    (d / "scores.json").write_text(json.dumps({"model": model}))
    return d


def test_table_scores_every_run_on_the_windows_all_share_best_first(tmp_path):
    base = [(p, s, k, None, 60 + 10 * (s == "after") + int(p)) for p in ("1", "2", "3") for s in ("before", "after")
            for k in range(2)]
    ctrl = write_run(tmp_path / "c", "ME-rPPG", [(p, s, k, t + 4, t) for p, s, k, _, t in base])
    good = write_run(tmp_path / "g", "Good", [(p, s, k, t + 1, t) for p, s, k, _, t in base if (p, k) != ("3", 1)])
    bad = write_run(tmp_path / "b", "Bad", [(p, s, k, t - 9, t) for p, s, k, _, t in base])
    rows = z.table([bad, good], ctrl)
    assert [r["model"] for r in rows] == ["Good", "ME-rPPG", "Bad"]
    assert {r["windows"] for r in rows} == {len(base) - 2}  # person 3's second windows lack in Good: out of all three
    by = {r["model"]: r for r in rows}
    assert by["Good"]["mae"] == 1 and by["Bad"]["bias"] == -9 and by["ME-rPPG"]["control"] and not by["Good"]["control"]
    assert by["Good"]["within_5_bpm"] == 1 and by["Bad"]["within_5_bpm"] == 0


def test_zoo_pulse_starts_each_video_afresh_and_times_its_samples():
    """A stateful zoo model (ME) given the same frames twice must give the same pulse twice: state carried over from
    the first video would change the second. Samples run on the zoo's 30 Hz clock from the first frame's time."""
    pytest.importorskip("rppg")
    z.load_model("ME-flow.rlap")
    rng = np.random.default_rng(3)
    n = 300
    times = 5000.0 + np.cumsum(rng.uniform(0.030, 0.037, n))
    green = (120 + 6 * np.sin(2 * np.pi * 1.2 * (times - times[0]))).astype(np.uint8)
    face = [np.dstack([np.full((60, 50), 170, np.uint8), np.full((60, 50), g, np.uint8), np.full((60, 50), 110, np.uint8)])
            for g in green]
    p1, t1 = z.zoo_pulse(times, enumerate(face))
    p2, t2 = z.zoo_pulse(times, enumerate(face))
    assert len(p1) > 0 and np.array_equal(p1, p2) and np.array_equal(t1, t2)
    assert t1[0] == times[0] and np.allclose(np.diff(t1), 1 / 30)
    assert abs(len(p1) - (times[-1] - times[0]) * 30) <= 2  # frames put on the 30 Hz clock, filled or skipped
    empty = z.zoo_pulse(times, iter([]))
    assert len(empty[0]) == 0 and len(empty[1]) == 0


def test_find_boxes_after_a_preemption_reuses_a_finished_file_and_ignores_a_half_written_one(tmp_path):
    """The requeue partition restarts a job from the top: a video boxed before is not boxed again, and a temporary
    file a killed run left behind is neither read nor taken for a finished one."""
    pytest.importorskip("mediapipe")
    rng = np.random.default_rng(4)
    video = write_video(tmp_path / "v.avi", [rng.integers(0, 255, (48, 64, 3), dtype=np.uint8) for _ in range(5)])
    out = tmp_path / "b" / "1_before.npz"
    out.parent.mkdir()
    (out.parent / "1_before.part.npz").write_bytes(b"cut short")
    first = z.find_boxes(video, out)
    assert first["reused"] is False and out.is_file() and not (out.parent / "1_before.part.npz").exists()
    stamp = out.stat().st_mtime_ns
    again = z.find_boxes(video, out)
    assert again["reused"] is True and out.stat().st_mtime_ns == stamp
    assert {k: v for k, v in again.items() if k != "reused"} == {k: v for k, v in first.items() if k != "reused"}


def test_finished_is_told_by_the_file_written_last_only(tmp_path):
    assert not z.finished(tmp_path / "none", "scores.json")
    (tmp_path / "windows.csv").write_text("person\n1\n")  # a preempted run got this far: redone, not skipped
    assert not z.finished(tmp_path, "scores.json")
    z.write_atomic(tmp_path / "scores.json", "{}\n")
    assert z.finished(tmp_path, "scores.json") and not (tmp_path / "scores.json.part").exists()


def test_write_rows_replaces_a_preempted_runs_file_whole(tmp_path):
    path = tmp_path / "windows.csv"
    path.write_text("person,step\n1,before\n1,before\n")
    z.write_rows(path, [{"person": "2", "step": "after"}])
    with path.open() as f:
        assert list(csv.DictReader(f)) == [{"person": "2", "step": "after"}]


def test_memory_limit_reads_either_way_slurm_states_it():
    assert z.memory_limit_gb({"SLURM_MEM_PER_NODE": "49152"}) == 48
    assert z.memory_limit_gb({"SLURM_MEM_PER_CPU": "4096", "SLURM_CPUS_PER_TASK": "16"}) == 64
    assert z.memory_limit_gb({}) is None


def test_fit_workers_gives_each_worker_its_memory_and_refuses_when_none_fits():
    """16 workers of 4 GB in 48 GB was what killed PhysMamba.pure (job 7061331_3): 12 fit, never more than asked."""
    assert z.fit_workers(16, 48, 4) == 12
    assert z.fit_workers(16, 200, 10) == 16
    assert z.fit_workers(8, None, 4) == 8  # outside a job nothing is known, so nothing is cut
    with pytest.raises(SystemExit, match="cannot hold one worker"):
        z.fit_workers(4, 3, 4)


def test_our_model_starts_each_video_afresh_and_keeps_the_frames_own_times():
    """A stand-in session whose output is the step it was given plus its state: a state carried over from the first
    video, or a step taken from the wrong frame, would change the second pulse."""
    class Session:
        def run(self, _, feed):
            return [np.array([feed["onnx::Mul_37"][0] + feed["s"][0]]), feed["s"] + 1]

    m = object.__new__(z.MeRppg)
    m.session, m.state = Session(), {"s": np.zeros(1, np.float32)}
    m.crop, m.step = "arg_0.1", "onnx::Mul_37"
    times = np.array([10.0, 10.1, 10.3, 10.6, 11.0])
    frames = [(k, np.zeros((40, 40, 3), np.uint8)) for k in (1, 2, 3, 4, 5)]  # no face in frame 0; frame 5 has no time
    p1, t1 = m.pulse(times, iter(frames))
    p2, _ = m.pulse(times, iter(frames))
    assert np.array_equal(p1, p2) and np.array_equal(t1, times[1:])
    assert np.allclose(p1, np.diff(times) + np.arange(4), atol=1e-6)


def test_find_boxes_with_a_detector_keeps_its_boxes_and_the_frames_before_the_first_face(tmp_path, monkeypatch):
    """A stand-in detector that sees a face from frame 2 on, loses it at frame 4: every frame keeps its place."""
    class Session:
        def __init__(self, *_):
            self.n = -1

        def run(self, *_):
            self.n += 1
            seen = self.n in (2, 3, 5)
            return [np.array([[[0.1, 0.9 if seen else 0.2]]]), np.array([[[0.25, 0.5, 0.75, 1.0]]])]
    import onnxruntime
    monkeypatch.setattr(onnxruntime, "InferenceSession", Session)
    video = write_video(tmp_path / "v.avi", [np.full((48, 64, 3), 90, np.uint8)] * 6)
    info = z.find_boxes(video, tmp_path / "v.npz", tmp_path / "ultra.onnx")
    d = np.load(tmp_path / "v.npz")
    assert info["frames"] == 6 and info["before_first_face"] == 2 and d["found"].tolist() == [False, False, True, True, False, True]
    assert (d["box"][:2] == -1).all() and (d["box"][2:] == [24, 48, 16, 48]).all()
