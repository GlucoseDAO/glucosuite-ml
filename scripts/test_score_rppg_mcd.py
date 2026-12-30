"""Tests for score_rppg_mcd: the wall-clock readers, the grid, and the rise after squats, on MCD-rPPG's line formats."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from score_rppg_mcd import GRID_HZ, WINDOW_S, best_box, clock, on_grid, pick, rise, save_pulse  # noqa: E402


def test_clock_reads_both_mcd_formats(tmp_path):
    """`<frame> <date> <time>` (meta) and `<value>   <date> <time>` (ppg/*.PW, CRLF), as in the release.
    A time on a whole second is printed without its fraction (subject 1414, `after`)."""
    meta = tmp_path / "meta.txt"
    meta.write_text("1  2023-11-13 14:18:09.874189\n2  2023-11-13 14:18:09.921058\n3  2023-11-13 14:18:10\n\n")
    pw = tmp_path / "x.PW"
    pw.write_bytes(b"104   2023-11-13 14:18:09.873186\r\n105   2023-11-13 14:18:10.873186\r\n")
    idx, t, bad = clock(meta, 0)
    assert bad == 0
    assert idx.tolist() == [1, 2, 3] and np.isclose(t[1] - t[0], 0.046869) and np.isclose(t[2] - t[0], 0.125811)
    v, s, _ = clock(pw, 0)
    assert v.tolist() == [104, 105] and np.isclose(s[0], 14 * 3600 + 18 * 60 + 9.873186) and np.isclose(s[1] - s[0], 1.0)



def test_clock_skips_and_counts_a_glued_time(tmp_path):
    """The release has a line with two readings glued together (`ppg/*.PW`, job 6824621); it is skipped and counted,
    and the lines around it keep their own values and times."""
    pw = tmp_path / "x.PW"
    pw.write_bytes(b"104   2023-10-26 14:13:38.40305\r\n105   2023-10-26 14:13:38.50305:19.096786\r\n"
                   b"106   2023-10-26 14:13:38.60305\r\n")
    v, s, bad = clock(pw, 0)
    assert bad == 1 and v.tolist() == [104, 106] and np.isclose(s[1] - s[0], 0.2)


def test_on_grid_recovers_a_sine_from_uneven_frames():
    rng = np.random.default_rng(1)
    t = np.cumsum(rng.uniform(0.03, 0.05, 2000))
    x = np.sin(2 * np.pi * 1.2 * t)
    g = on_grid(t, x, 10.0, 40.0)
    grid = np.arange(10.0, 40.0, 1 / 30)
    assert len(g) == len(grid) and np.abs(g - np.sin(2 * np.pi * 1.2 * grid)).max() < 0.05


def test_rise_pairs_each_persons_before_and_after():
    rows = []
    for k, (b, a, mb, ma) in enumerate([(70, 95, 72, 90), (80, 100, 79, 104), (65, 75, 70, 66), (90, 120, 88, 118)]):
        rows += [{"person": str(k), "step": "before", "hr_model": mb, "hr_truth": b},
                 {"person": str(k), "step": "after", "hr_model": ma, "hr_truth": a}]
    rows.append({"person": "9", "step": "before", "hr_model": 60, "hr_truth": 60})  # no after: left out
    r = rise(rows)
    assert r["people"] == 4 and np.isclose(r["truth_mean_rise_bpm"], np.mean([25, 20, 10, 30]))
    assert r["share_model_rose_when_truth_rose"] == 0.75 and np.isclose(r["spearman"], 0.8)


def test_save_pulse_keeps_each_window_in_order(tmp_path):
    n = int(WINDOW_S * GRID_HZ)
    model = [np.full(n, float(k)) for k in range(3)]
    truth = [np.arange(n, dtype=float) + k for k in range(3)]
    path = save_pulse(tmp_path / "pulse", "1176", "after", model, truth)
    d = np.load(path)
    assert path.name == "1176_after.npz" and d["model"].shape == (3, n) and float(d["hz"]) == GRID_HZ
    assert np.array_equal(d["model"][:, 0], [0, 1, 2]) and np.allclose(d["truth"][2], truth[2])


def test_save_pulse_of_a_video_without_windows(tmp_path):
    d = np.load(save_pulse(tmp_path, "9", "before", [], []))
    assert d["model"].shape == (0, int(WINDOW_S * GRID_HZ))


def test_best_box_takes_the_most_confident_face_clipped_to_the_frame():
    scores = np.array([[[0.9, 0.1], [0.2, 0.8], [0.05, 0.95]]], np.float32)
    boxes = np.array([[[0.0, 0.0, 1.0, 1.0], [0.1, 0.1, 0.5, 0.5], [0.25, -0.1, 0.75, 0.6]]], np.float32)
    assert best_box(scores, boxes, 480, 640) == (0, 288, 160, 480)  # the 0.95 face, its top clipped to the frame
    assert best_box(scores, boxes, 480, 640, min_score=0.99) is None
    flat = np.array([[[0.4, 0.4, 0.4, 0.9]]], np.float32)
    assert best_box(np.array([[[0.0, 1.0]]], np.float32), flat, 480, 640) is None  # zero width: no box


def test_best_box_refuses_undecoded_offsets():
    """UltraFace's `_simplified` export gives raw offsets (seen: x1 at 1.85, y1 at -0.59), which once dropped 90 % of
    frames without a word."""
    raw = np.array([[[-0.239, 1.85, -0.589, 0.785]]], np.float32)
    with pytest.raises(ValueError, match="undecoded"):
        best_box(np.array([[[0.0, 1.0]]], np.float32), raw, 480, 640)


def test_pick_rest_is_everyone_the_draw_leaves_out(tmp_path):
    import csv
    (tmp_path / "video").mkdir()
    with (tmp_path / "db.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patient_id", "step", "camera"])
        for p in range(100, 130):
            for step in ("before", "after"):
                w.writerow([p, step, "IriunWebcam"])
                (tmp_path / "video" / f"{p}_IriunWebcam_{step}.avi").touch()
    drawn, rest, everyone = (pick(tmp_path, *a)[0] for a in ((10,), (10, True), ()))
    assert len({p for p, _ in drawn}) == 10 and not {p for p, _ in drawn} & {p for p, _ in rest}
    assert sorted(drawn + rest) == sorted(everyone)
    with pytest.raises(ValueError, match="rest needs"):
        pick(tmp_path, 0, True)
