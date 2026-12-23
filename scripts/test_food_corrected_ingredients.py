"""Tests for food_corrected_ingredients.py: the real code path on a built fixture, expected values computed here."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pl = pytest.importorskip("polars")

sys.path.insert(0, str(Path(__file__).parent))
import food_corrected_ingredients as mod  # noqa: E402

SCRIPT = Path(__file__).parent / "food_corrected_ingredients.py"
# the script carries its own dependencies in its uv header, so it runs even where this venv has no scikit-learn
RUN = ["uv", "run", "--script", str(SCRIPT)]

DIM = 8
N_TRAIN = 60
N_TEST = 12
# three ingredients: two common enough to be modelled, one rare so a corrected list must fall back
COMMON = ["rice", "olive oil"]
RARE = "saffron"
CARB_PER_G = {"rice": 0.8, "olive oil": 0.0, RARE: 0.5}


def build(tmp: Path) -> tuple[Path, Path]:
    """A food folder and an embeddings folder whose dishes are a known function of their embeddings."""
    rng = np.random.default_rng(7)
    food = tmp / "food"
    (food / "nutrition5k" / "meta").mkdir(parents=True)
    rows, emb_rows = [], []
    for split, n in (("n5k_train", N_TRAIN), ("n5k_test", N_TEST)):
        for i in range(n):
            dish = f"dish_{split}_{i}"
            x = rng.normal(size=DIM)
            parts = {"rice": abs(x[0]) * 40 + 10}
            if x[1] > 0:
                parts["olive oil"] = abs(x[1]) * 5 + 1
            if i % 20 == 0:  # rare: 3 training dishes, under MIN_DISHES, so it never gets a head
                parts[RARE] = 2.0
            carbs = sum(g * CARB_PER_G[n_] for n_, g in parts.items())
            flat = []
            for j, (name, g) in enumerate(parts.items()):
                flat += [f"ingr_{j}", name, f"{g}", "0", "0", f"{g * CARB_PER_G[name]}", "0"]
            # dish id, total kcal, mass, fat, carbs, protein, then seven fields per ingredient
            rows.append(([dish, "0", "0", "0", f"{carbs}", "0"] + flat, split))
            emb_rows.append({"set": split, "id": dish, **{f"emb_{k}": float(x[k]) for k in range(DIM)}})
    with (food / "nutrition5k" / "meta" / "dish_metadata_cafe1.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        for row, _ in rows:
            w.writerow(row)
    with (food / "nutrition5k" / "meta" / "ingredients_metadata.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, ["ingr", "carb(g)"])
        w.writeheader()
        for name, c in CARB_PER_G.items():
            w.writerow({"ingr": name, "carb(g)": c})
    emb = tmp / "emb"
    emb.mkdir()
    pl.DataFrame(emb_rows).write_parquet(emb / "embeddings.parquet")
    return food, emb


def run(tmp: Path, out: Path) -> int:
    food, emb = build(tmp)
    return subprocess.run(RUN + ["--emb", str(emb), "--food", str(food), "--out", str(out),
                                 "--draws", "200"]).returncode


@pytest.fixture(scope="module")
def result(tmp_path_factory) -> tuple[Path, pl.DataFrame, pl.DataFrame, dict]:
    tmp = tmp_path_factory.mktemp("cor")
    out = tmp / "out"
    assert run(tmp, out) == 0
    return (out, pl.read_csv(out / "ladder.csv"), pl.read_csv(out / "per_dish.csv"),
            json.loads((out / "manifest.json").read_text()))


def test_n5k_meta_sums_a_repeated_ingredient(tmp_path):
    """Two rows of the same ingredient in one dish add up rather than overwrite."""
    meta_dir = tmp_path / "nutrition5k" / "meta"
    meta_dir.mkdir(parents=True)
    (meta_dir / "dish_metadata_cafe1.csv").write_text(
        "d1,0,0,0,12.5,0,i0,rice,30,0,0,24,0,i1,rice,20,0,0,16,0\n")
    meta = mod.n5k_meta(tmp_path)
    assert meta["d1"]["parts"] == {"rice": 50.0}
    assert meta["d1"]["carbs"] == 12.5


def test_every_way_is_scored_on_the_same_dishes(result):
    _, ladder, per_dish, _ = result
    assert set(ladder["way"]) == {"direct", "model_list", "fixed_list", "fixed_list_hidden", "mean_guess"}
    assert set(ladder["n"].to_list()) == {N_TEST}
    assert per_dish.height == N_TEST
    assert per_dish["dish"].n_unique() == N_TEST


def test_the_mae_of_each_way_is_the_mean_of_its_own_per_dish_errors(result):
    """The ladder's numbers are recomputed here from per_dish.csv, not read back from the same place."""
    _, ladder, per_dish, _ = result
    truth = per_dish["truth"].to_numpy()
    for way in ("direct", "model_list", "fixed_list", "fixed_list_hidden"):
        want = float(np.abs(per_dish[way].to_numpy() - truth).mean())
        got = ladder.filter(pl.col("way") == way)["mae"][0]
        assert got == pytest.approx(want, rel=1e-9), way


def test_the_interval_brackets_the_error_and_the_bias_keeps_its_sign(result):
    _, ladder, per_dish, _ = result
    truth = per_dish["truth"].to_numpy()
    for row in ladder.iter_rows(named=True):
        assert row["lo"] <= row["mae"] <= row["hi"], row["way"]
        if row["way"] != "mean_guess":
            want = float((per_dist := per_dish[row["way"]].to_numpy() - truth).mean())
            assert row["bias"] == pytest.approx(want, rel=1e-9)
            assert np.abs(per_dist).mean() == pytest.approx(row["mae"], rel=1e-9)


def test_correcting_a_list_the_model_already_had_right_changes_nothing(result):
    """Where the model named exactly the true ingredients, correcting them must leave the carbs untouched.

    This is the invariant, not a direction. Correcting the list can make a dish worse: an ingredient the model
    never learned comes back priced at its training mean, and that guess can overshoot. The run measures which
    way it goes on real dishes; it is not assumed here.
    """
    _, _, per_dish, _ = result
    same = per_dish.filter(pl.col("true_parts") == pl.col("guessed_parts"))
    agreed = 0
    for row in same.iter_rows(named=True):
        if row["model_list"] == pytest.approx(row["fixed_list"], rel=1e-9):
            agreed += 1
    assert agreed > 0, "no test dish had the model's list already right, so the invariant went unchecked"


def test_a_missed_carb_ingredient_is_priced_once_the_list_is_fixed(result):
    """A dish whose true list the model did not match must price differently once the list is corrected."""
    _, _, per_dish, _ = result
    differing = per_dish.filter(pl.col("true_parts") != pl.col("guessed_parts"))
    assert differing.height > 0, "the fixture gave the model a perfect list everywhere: nothing to correct"
    changed = [r for r in differing.iter_rows(named=True)
               if r["model_list"] != pytest.approx(r["fixed_list"], rel=1e-9)]
    assert changed, "correcting a wrong list left every dish's carbs unchanged"


def test_the_rare_ingredient_falls_back_to_its_training_mean_and_is_counted(result):
    """saffron appears in too few training dishes to get a gram head, so a corrected list prices it by the mean."""
    _, _, per_dish, manifest = result
    assert manifest["ingredients_modelled"] == len(COMMON)
    expected = sum(1 for i in range(N_TEST) if i % 20 == 0)
    assert manifest["gram_fallbacks_to_training_mean"] == expected
    assert expected > 0


def test_correcting_only_the_hidden_ingredients_leaves_the_visible_ones_alone(result):
    """The hidden-only way must not quietly correct a visible ingredient as well.

    saffron is visible and the model never learned it, so a full correction adds it and a hidden-only correction
    must not. If the two ways agree on every dish, the hidden-only way is correcting everything.
    """
    _, _, per_dish, _ = result
    assert "olive oil" in mod.HIDDEN and "rice" not in mod.HIDDEN and RARE not in mod.HIDDEN
    differ = [r for r in per_dish.iter_rows(named=True)
              if r["fixed_list"] != pytest.approx(r["fixed_list_hidden"], rel=1e-9)]
    assert differ, "every dish priced the same both ways: the hidden-only way is correcting visible items too"


def test_embeddings_without_the_nutrition5k_split_are_refused(tmp_path):
    """Unknown is said as unknown: no split means no run, not a silent empty result."""
    food, emb = build(tmp_path)
    df = pl.read_parquet(emb / "embeddings.parquet").with_columns(pl.lit("fpb_train").alias("set"))
    df.write_parquet(emb / "embeddings.parquet")
    r = subprocess.run(RUN + ["--emb", str(emb), "--food", str(food), "--out", str(tmp_path / "o")],
                       capture_output=True, text=True)
    assert r.returncode == 3
    assert "no Nutrition5k train/test split" in r.stderr
    assert not (tmp_path / "o").exists()


def test_a_dish_missing_from_the_metadata_stops_the_run(tmp_path):
    """A photo with no weighed truth is refused rather than dropped quietly."""
    food, emb = build(tmp_path)
    df = pl.read_parquet(emb / "embeddings.parquet")
    extra = df.head(1).with_columns(pl.lit("dish_not_in_metadata").alias("id"), pl.lit("n5k_test").alias("set"))
    pl.concat([df, extra]).write_parquet(emb / "embeddings.parquet")
    r = subprocess.run(RUN + ["--emb", str(emb), "--food", str(food), "--out", str(tmp_path / "o")],
                       capture_output=True, text=True)
    assert r.returncode == 3
    assert "not in Nutrition5k's metadata" in r.stderr
