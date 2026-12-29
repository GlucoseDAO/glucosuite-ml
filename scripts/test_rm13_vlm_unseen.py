"""rm13_vlm_unseen: the spend read from a cached answer, and the summary of errors."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import csv
from collections import Counter

import numpy as np
import pytest

import rm13_vlm_unseen as vu


def test_cost_is_read_from_the_usage_line_and_missing_is_zero():
    text = '{"carbs_g": 40}\nUSAGE {"prompt_tokens": 900, "completion_tokens": 50, "cost": 0.00031}\n'
    assert vu.cost(text) == pytest.approx(0.00031)
    assert vu.cost('{"carbs_g": 40}') == 0.0
    assert vu.cost("USAGE not json") == 0.0


def test_summary_of_a_constant_over_estimate():
    truth = np.array([10.0, 20.0, 30.0, 40.0])
    s = vu.summarise(truth * 2, truth, draws=200)
    assert s["mae"] == pytest.approx(25.0) and s["bias"] == pytest.approx(25.0)
    assert s["median_ratio"] == pytest.approx(2.0)
    assert s["own_mean_guess_mae"] == pytest.approx(10.0)
    assert s["lo"] <= s["mae"] <= s["hi"]


# The unpacked ACETADA release (the folder holding ACETADA-HF-dataset.csv); the test is skipped without it.
ACETADA = Path(os.environ.get("ACETADA_DIR", "/nonexistent"))


@pytest.mark.skipif(not (ACETADA / "ACETADA-HF-dataset.csv").is_file(), reason="ACETADA_DIR not set")
def test_acetada_rows_are_the_onnx_scorers_and_predictions_pair_up(tmp_path, monkeypatch):
    """Cached answers only (no network): the truths written are the ONNX scorer's loader's, the ids are its ids, and
    an answer with no number for a target is an empty cell, not a zero."""
    from score_food_onnx_unseen import load_acetada
    rows, _ = load_acetada(ACETADA)
    rows = rows[:3]
    model = "test/cached-only"
    cache = tmp_path / "cache"
    cache.mkdir()
    name = vu.safe(f"or:{model}")
    for k, r in enumerate(rows):
        reply = {"carbs_g": 10 + k, "mass_g": 100, "kcal": 200, "protein_g": 5, "fat_g": 3}
        if k == 2:
            del reply["mass_g"]
        (cache / f"{vu.safe(str(r['id']))}.{name}.txt").write_text(json.dumps(reply) + "\n")
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["x", "--dataset", "acetada", "--root", str(ACETADA), "--model", model,
                                      "--cache", str(cache), "--out", str(out), "--limit", "3"])
    vu.main()
    with open(out / "predictions.csv", newline="") as f:
        pred = list(csv.DictReader(f))
    assert [p["id"] for p in pred] == [r["id"] for r in rows]
    for t in ("mass", "kcal", "carbs", "protein", "fat"):
        assert np.allclose([float(p[t]) for p in pred], [r[t] for r in rows])
    assert [p["pred_carbs"] for p in pred] == ["10", "11", "12"]
    assert [p["pred_mass"] for p in pred] == ["100", "100", ""]
    scores = json.loads((out / "scores.json").read_text())
    assert scores["answered"] == 3 and scores["failed_calls"] == 0
    assert scores["mass"]["no_number"] == 1 and scores["carbs"]["no_number"] == 0


def test_draw_keeps_k_per_group_and_the_same_ids_in_either_view():
    top = [{"id": f"apple{p:03d}({k})", "path": f"T{p}{k}", "mass": p} for p in range(1, 6) for k in range(1, 5)]
    side = [{**r, "path": "S" + r["path"][1:]} for r in reversed(top)]  # other photos, other order, same ids
    a = vu.choose(top, per_group=2, group=r"^([a-z_]+\d{3})", seed=0)
    b = vu.choose(side, per_group=2, group=r"^([a-z_]+\d{3})", seed=0)
    assert [r["id"] for r in a] == [r["id"] for r in b]
    per = Counter(r["id"].split("(")[0] for r in a)
    assert set(per) == {f"apple{p:03d}" for p in range(1, 6)} and set(per.values()) == {2}
    assert [r["id"] for r in a] == sorted(r["id"] for r in a)
    assert a != vu.choose(top, per_group=2, group=r"^([a-z_]+\d{3})", seed=1)


def test_draw_takes_a_rows_own_group_first_then_a_sample_of_n():
    rows = [{"id": f"r{i:02d}", "group": f"g{i % 3}"} for i in range(30)]
    one = vu.choose(rows, per_group=1)
    assert sorted(r["group"] for r in one) == ["g0", "g1", "g2"]
    some = vu.choose(rows, sample=7, seed=3)
    assert len(some) == 7 and len({r["id"] for r in some}) == 7 and some == vu.choose(rows, sample=7, seed=3)
    assert vu.choose(rows, sample=100) == sorted(rows, key=lambda r: r["id"])  # more than there are: all


def test_cached_only_asks_nothing_and_counts_the_photos_with_no_answer(tmp_path, monkeypatch):
    (tmp_path / "list.csv").write_text("id,path,group,carbs\na,/x/a.jpg,a,10\nb,/x/b.jpg,b,30\nc,/x/c.jpg,c,50\n")
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / f"a.{vu.safe('or:t/m')}.txt").write_text('{"carbs_g": 12}\n')
    asked = []
    monkeypatch.setattr(vu, "openrouter", lambda *a: asked.append(a) or '{"carbs_g": 1}')
    monkeypatch.setattr(vu, "openrouter_key", lambda: "k")
    monkeypatch.setattr(sys, "argv", ["x", "--dataset", "photo-list", "--root", str(tmp_path), "--model", "t/m",
                                      "--cache", str(cache), "--out", str(tmp_path / "out"), "--cached-only"])
    vu.main()
    scores = json.loads((tmp_path / "out" / "scores.json").read_text())
    assert asked == [] and scores["answered"] == 1 and scores["not_cached"] == 2
    assert scores["carbs"]["photos"] == 1 and scores["carbs"]["mae"] == pytest.approx(2.0)
    assert sorted(p.name for p in cache.iterdir()) == [f"a.{vu.safe('or:t/m')}.txt"]
