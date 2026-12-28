"""Tests for food_menustat.py on the real MenuStat table (MENUSTAT_CSV names it) and edge inputs."""
from __future__ import annotations

import os
import statistics
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from food_menustat import chain_bootstrap, controls, cost, load, parse, sample, score  # noqa: E402

TABLE = Path(os.environ.get("MENUSTAT_CSV", "data/output/menustat-historical.csv"))
real = pytest.mark.skipif(not TABLE.exists(), reason=f"no MenuStat table at {TABLE}")


@pytest.fixture(scope="module")
def items() -> list[dict]:
    return load(TABLE)


@real
def test_load_keeps_one_item_per_chain_and_name(items: list[dict]) -> None:
    keys = [(r["chain"], r["item"].lower()) for r in items]
    assert len(keys) == len(set(keys))
    assert all(r["carbs"] is not None and r["kcal"] is not None for r in items)
    assert {r["year"] for r in items} <= {"2017", "2018"}


@real
def test_sample_is_seeded_stratified_and_a_subset(items: list[dict]) -> None:
    a, b, c = sample(items, 50, 7), sample(items, 50, 7), sample(items, 50, 8)
    assert [r["id"] for r in a] == [r["id"] for r in b]
    assert [r["id"] for r in a] != [r["id"] for r in c]
    counts: dict[str, int] = {}
    for r in a:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    sizes = {cat: sum(r["category"] == cat for r in items) for cat in {r["category"] for r in items}}
    assert counts == {cat: min(50, n) for cat, n in sizes.items()}
    assert {r["id"] for r in a} <= {r["id"] for r in items}


@real
def test_controls_leave_the_items_own_chain_out(items: list[dict]) -> None:
    chosen = [dict(r) for r in sample(items, 3, 7)][:6]
    controls(items, chosen)
    for row in chosen:
        others = [r for r in items if r["chain"] != row["chain"]]
        assert row["median_all_carbs"] == statistics.median(r["carbs"] for r in others)
        assert row["median_category_kcal"] == statistics.median(
            r["kcal"] for r in others if r["category"] == row["category"])


@real
def test_score_relations_on_real_items(items: list[dict]) -> None:
    chosen = [dict(r) for r in sample(items, 20, 7)]
    controls(items, chosen)
    for row in chosen:  # an estimator that is the category median plus 5 g: its difference is known per item
        row["pred_fake_carbs"] = row["median_category_carbs"] + 5
        row["pred_fake_kcal"] = None
    rows = {(r["target"], r["estimator"]): r for r in score(chosen, ["median_category", "fake"], 200, 0)}
    ref = rows[("carbs", "median_category")]
    assert ref["diff_vs_median_category"] == pytest.approx(0.0)
    fake = rows[("carbs", "fake")]
    expected = statistics.fmean(abs(r["median_category_carbs"] + 5 - r["carbs"]) -
                                abs(r["median_category_carbs"] - r["carbs"]) for r in chosen)
    assert fake["diff_vs_median_category"] == pytest.approx(expected)
    assert fake["mae"] - ref["mae"] == pytest.approx(expected)
    assert fake["mae_lo"] <= fake["mae"] <= fake["mae_hi"]
    assert fake["median_ae"] == pytest.approx(statistics.median(abs(r["median_category_carbs"] + 5 - r["carbs"]) for r in chosen))
    assert rows[("kcal", "fake")]["n"] == 0


def test_chain_bootstrap_edges() -> None:
    rows = [{"chain": "a", "v": 1.0}, {"chain": "a", "v": 3.0}, {"chain": "b", "v": None}]
    mean, lo, hi, n = chain_bootstrap(rows, lambda r: r["v"], 100, 0)
    assert (mean, lo, hi, n) == (2.0, 2.0, 2.0, 2)
    assert chain_bootstrap([], lambda r: 1.0, 10, 0)[3] == 0


def test_parse_and_cost() -> None:
    text = 'thinking {"x": 1}\n{"carbs_g": 41, "kcal": "lots", "mass_g": 300}\nUSAGE {"cost": 0.0012}\n'
    assert parse(text) == {"carbs": 41.0, "kcal": None}
    assert parse("no json here") is None
    assert parse('{"carbs_g": true, "kcal": 10}') == {"carbs": None, "kcal": 10.0}
    assert cost(text) == pytest.approx(0.0012)
    assert cost("no usage") == 0.0


def test_controls_never_see_the_items_own_chain() -> None:
    """On the real table a chain rarely moves a median of thousands, so the leave-one-chain-out rule is checked here."""
    items = [{"chain": "a", "category": "x", "carbs": 100.0, "kcal": 900.0},
             {"chain": "a", "category": "y", "carbs": 90.0, "kcal": 800.0},
             {"chain": "b", "category": "x", "carbs": 10.0, "kcal": 100.0},
             {"chain": "b", "category": "y", "carbs": 20.0, "kcal": 200.0},
             {"chain": "c", "category": "x", "carbs": 30.0, "kcal": 300.0}]
    chosen = [dict(items[0]), dict(items[3])]
    controls(items, chosen)
    assert chosen[0]["median_category_carbs"] == 20.0 and chosen[0]["median_all_kcal"] == 200.0
    assert chosen[1]["median_category_carbs"] == 90.0 and chosen[1]["median_all_carbs"] == 90.0
