"""build_cgmacros_meals.py: the glucose response around a meal on known curves, the case table from files in the
release's layout, and the real release when CGMACROS_DIR is set."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pl = pytest.importorskip("polars")
REAL = Path(os.environ.get("CGMACROS_DIR", "/nonexistent"))
real = pytest.mark.skipif(not (REAL / "bio.csv").is_file(), reason="CGMACROS_DIR unset or missing: not tested")


def test_response_on_a_triangle():
    from build_cgmacros_meals import response
    t = np.arange(0, 400)
    g = np.full(len(t), 100.0)
    rise = (t > 100) & (t <= 160)
    g[rise] = 100 + (t[rise] - 100)  # up to 160 at minute 160
    fall = (t > 160) & (t <= 220)
    g[fall] = 160 - (t[fall] - 160)
    r = response(t, g, 100)
    assert r["base"] == pytest.approx(100) and r["peak"] == pytest.approx(160) and r["rise"] == pytest.approx(60)
    assert r["iauc"] == pytest.approx(60 * 120 / 2, rel=0.01)  # a triangle 120 min wide and 60 high
    assert r["cover"] == pytest.approx(1.0)


def test_response_refuses_thin_windows_and_ignores_below_base():
    from build_cgmacros_meals import response
    t = np.arange(0, 400)
    g = np.full(len(t), 100.0)
    g[(t > 100) & (t <= 220)] = 80.0  # a fall: no area above base
    assert response(t, g, 100)["iauc"] == 0.0
    holes = g.copy()
    holes[(t > 100) & (t <= 160)] = np.nan  # 60 of 135 minutes missing
    r = response(t, holes, 100)
    assert r["cover"] < 0.8 and r["rise"] is None


def test_group_by_hba1c():
    from build_cgmacros_meals import group
    assert [group(5.6), group(5.7), group(6.4), group(6.5), group(None), group(float("nan"))] == \
        ["healthy", "prediabetes", "prediabetes", "T2D", None, None]


def release(root: Path) -> Path:
    sub = root / "CGMacros-007"
    (sub / "photos").mkdir(parents=True)
    (sub / "photos" / "a.jpg").write_bytes(b"")
    minutes = np.arange(0, 600)
    glucose = 90 + 40 * np.exp(-((minutes - 200) / 30.0) ** 2)  # a meal at 150, peak 40 above at 200
    rows = ["Unnamed: 0,Timestamp,Libre GL,Dexcom GL,HR,Calories (Activity),METs,Meal Type,Calories,Carbs,Protein,Fat,Fiber,Amount Consumed ,Image path"]
    for m in minutes:
        ts = f"2020-05-01 {8 + m // 60:02d}:{m % 60:02d}:00"
        dex = "" if m % 5 else f"{glucose[m]:.1f}"
        meal = {150: "Lunch,500,60,20,10,5,100,photos/a.jpg", 200: "Snacks,100,20,0,0,0,100,photos/missing.jpg"}.get(m, ",,,,,,,")
        rows.append(f"{m},{ts},{glucose[m]:.3f},{dex},70,1.0,{12 if m < 150 else 30},{meal}")
    (sub / "CGMacros-007.csv").write_text("\n".join(rows) + "\n")
    (root / "bio.csv").write_text("subject,Age,Gender,BMI,A1c PDL (Lab)\n7,50,F,28.0,6.0\n")
    return root


def test_cases_from_the_release_layout(tmp_path):
    from build_cgmacros_meals import meals
    src = release(tmp_path)
    rows, flags = meals(src / "CGMacros-007" / "CGMacros-007.csv", 7, {"age": 50, "bmi": 28.0, "hba1c": 6.0, "group": "prediabetes"})
    assert [r["meal_type"] for r in rows] == ["Lunch", "Snacks"]
    lunch = rows[0]
    raw = pl.read_csv(src / "CGMacros-007" / "CGMacros-007.csv")
    libre = raw["Libre GL"].to_numpy()
    base = libre[136:151].mean()
    assert lunch["libre_base"] == pytest.approx(base)
    assert lunch["libre_rise"] == pytest.approx(libre[151:271].max() - base)
    assert lunch["dexcom_cover"] == pytest.approx(27 / 135) and lunch["dexcom_rise"] is None  # every fifth minute only
    assert lunch["next_meal_min"] == 50 and rows[1]["next_meal_min"] is None
    assert lunch["mets_pre30"] == pytest.approx(12) and lunch["mets_post120"] == pytest.approx(30)
    assert lunch["photo_exists"] and not rows[1]["photo_exists"] and flags["photo_missing"] == 1
    assert lunch["carbs"] == 60 and lunch["group"] == "prediabetes"


def test_another_layout_gives_nulls_never_another_columns_values(tmp_path):
    from build_cgmacros_meals import meals
    src = release(tmp_path)
    f = src / "CGMacros-007" / "CGMacros-007.csv"
    raw = pl.read_csv(f).rename({"METs": "Intensity", "Libre GL": "Libre GL "}).drop("Amount Consumed ", "Calories (Activity)")
    raw.write_csv(f)
    rows, flags = meals(f, 7, {})
    lunch = rows[0]
    assert lunch["mets_pre30"] is None and lunch["intensity_pre120"] == pytest.approx(12)
    assert lunch["share_eaten"] is None and lunch["act_kcal_pre120"] is None
    assert lunch["libre_rise"] is not None  # a trimmed name is still found
    assert "METs" not in flags["columns"] and "Intensity" in flags["columns"]


@real
def test_real_release_every_participant():
    from build_cgmacros_meals import meals
    files = sorted(REAL.glob("CGMacros-*/CGMacros-*.csv"))
    total = 0
    for f in files:
        rows, flags = meals(f, int(f.stem.split("-")[1]), {})
        raw = pl.read_csv(f, infer_schema_length=None)
        meal_col = next(c for c in raw.columns if c.strip() == "Meal Type")
        assert len(rows) == raw[meal_col].count(), f
        rises = [r["libre_rise"] for r in rows if r["libre_rise"] is not None]
        assert all(-80 < r < 300 for r in rises), f
        total += len(rows)
    assert total > 0
