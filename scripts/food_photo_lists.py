# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "fastexcel", "numpy>=2.0"]
# ///
"""Write a food test set as one photo list (`list.csv`), which `score_food_onnx_unseen.py --dataset photo-list` and
`rm13_vlm_unseen.py --dataset photo-list` read, so an exported model and a hosted model score the same photos
against the same truths.

    uv run --script scripts/food_photo_lists.py SET [options] --out DIR

`list.csv` has `id`, `path` (absolute), `group` (the dish or item a photo shows: several photos of one item share
it, for `food_paired_compare.py --group` and for drawing a few photos per item), and one column per truth it has
of `mass`, `kcal`, `carbs`, `protein`, `fat` (an empty cell is unknown). Beside it, `manifest.json`: the set, its
source, what each truth is, and every row dropped with why, counted.

Sets:

- `cgmacros --food DIR --meals PARQUET [--self-chosen]`: the CGMacros meal photos `food_photo_eval.py` laid out
  (`DIR/cgmacros/estimates.csv` names them, `img/<id>/rgb.png`), with the participants' logged carbs, kcal, protein
  and fat (`build_cgmacros_meals.py`'s `meals.parquet`). Logged, not weighed. `--self-chosen` keeps the meals whose
  logged macros no three people share (the standard study meals are the ones three or more logged alike), as the
  earlier CGMacros scorer split them.
- `omnifood --food DIR`: OmniFood8K's 60 test dishes, the ones `food_encoder_embed.omni_split` draws (seed 7) and
  the fine-tuned models score as `omni_test`, view `camera_0`. Its "Total Weight" is the sum of the raw ingredients'
  weights (checked: it equals the ingredient columns' sum), not the weight of the cooked plate, so it is written
  as `ingredient_mass` and is not a `mass` truth; kcal (from kJ), carbs, protein and fat are.
- `simplefood45 --folder DIR`: SimpleFood45 (`data/metadata.csv`), 513 phone photos of single foods, weighed; mass
  and kcal. An item is the label with its weight (the card shares those values across an item's photos); the id
  starts with it (`bagel_98g/20230927_102352`), so `food_paired_compare.py --group '^([^/]+)/'` resamples items.
- `mensa --folder DIR`: the Italian canteen set (`labels_flat.csv`, `GT_Mensa_2025/resized_images/`), 200 photos;
  the plate's mass is the sum of its weighed items with plain water left out (a photo model does not weigh a glass
  of water; ACETADA's loader leaves zero-energy drinks out the same way). Mass only.
- `nutriconv --folder DIR`: NutriConv (EFSA PANCAKE, `labels.csv` `index;class;name;grams`, `images/<index>.jpg`),
  single foods, weighed. Mass only.
- `recipes --extra NAME=DIR ... --drop ID ... --manifest FILE --per-set N`: the recipe photos a fine-tune held back
  (`finetune_food_encoder.held_back`, a tenth of each folder's dishes, the run's seed), read through the same
  `mm_food` the training read, with the run's own `--extra` and `--drop` checked against its `manifest.json`
  (refused when they differ), then N drawn per folder with `--seed`. Every drawn id is checked to be held back and
  not among the run's fitted photos. Per-serving recipe arithmetic, not a weighed plate; mass only where the folder
  gives it (datahive does, Food.com does not).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

TRUTHS = ("mass", "kcal", "carbs", "protein", "fat")


def write(out: Path, rows: list[dict], manifest: dict) -> Path:
    """`list.csv` (rows in id order) and `manifest.json`; refuses an id listed twice and a photo that is missing."""
    ids = Counter(r["id"] for r in rows)
    twice = sorted(i for i, n in ids.items() if n > 1)
    if twice:
        raise SystemExit(f"ids listed twice: {twice[:5]}")
    missing = [r["path"] for r in rows if not Path(r["path"]).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} photos missing, first {missing[:3]}")
    extra = sorted({k for r in rows for k in r} - {"id", "path", "group", *TRUTHS})
    cols = ["id", "path", "group", *[t for t in TRUTHS if any(t in r for r in rows)], *extra]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "list.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in sorted(rows, key=lambda r: r["id"]):
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in cols} | {"path": str(r["path"])})
    (out / "manifest.json").write_text(json.dumps({**manifest, "photos": len(rows),
                                                    "groups": len({r["group"] for r in rows})}, indent=1) + "\n")
    return out / "list.csv"


def cgmacros(food: Path, meals: Path, self_chosen: bool) -> tuple[list[dict], dict]:
    table = pl.read_parquet(meals)
    profile = pl.concat_str([pl.col(c).cast(pl.String).fill_null("") for c in ("carbs", "protein", "fat", "fiber")],
                            separator="|")
    table = table.with_columns(standard=pl.col("subject").n_unique().over(profile) >= 3)
    truth = {f"cgm_{r['subject']:03d}_{r['meal']:04d}": r for r in table.iter_rows(named=True)}
    rows, dropped = [], Counter()
    for r in csv.DictReader((food / "cgmacros" / "estimates.csv").open()):
        d = r["dish"]
        t = truth.get(d)
        if t is None or t["carbs"] is None:
            dropped["no logged carbs"] += 1
            continue
        if self_chosen and t["standard"]:
            dropped["a standard study meal (three or more people logged the same macros)"] += 1
            continue
        rows.append({"id": d, "path": food / "cgmacros" / "img" / d / "rgb.png", "group": f"cgm_{t['subject']:03d}",
                     **{k: t[k] for k in ("kcal", "carbs", "protein", "fat")}})
    return rows, {"set": "CGMacros meal photos" + (", self-chosen meals" if self_chosen else ""),
                  "truth": "logged by the participants, not weighed", "dropped": dict(sorted(dropped.items()))}


def omnifood(food: Path) -> tuple[list[dict], dict]:
    from food_encoder_embed import OMNI, OMNI_TEST_VIEW, omni_labels, omni_split
    labels = omni_labels(food)
    _, test = omni_split(food)
    rows = [{"id": str(d), "path": food / OMNI / "8036" / str(d) / f"{OMNI_TEST_VIEW}.jpg", "group": str(d),
             "ingredient_mass": labels[d]["mass"], **{k: labels[d][k] for k in ("kcal", "carbs", "protein", "fat")}}
            for d in test]
    return rows, {"set": "OmniFood8K, the 60 test dishes of food_encoder_embed.omni_split (seed 7), camera_0",
                  "truth": "weighed raw ingredients; ingredient_mass is their sum, not the cooked plate, so not a mass truth"}


def simplefood45(folder: Path) -> tuple[list[dict], dict]:
    meta = pl.read_csv(folder / "data" / "metadata.csv")
    rows, dropped = [], Counter()
    for r in meta.iter_rows(named=True):
        if r["weight_g"] is None:
            dropped["photos with no weight"] += 1
            continue
        group = f"{r['label']}_{r['weight_g']:g}g"
        rows.append({"id": f"{group}/{Path(r['file_name']).stem}", "path": folder / "data" / r["file_name"],
                     "group": group, "mass": r["weight_g"], "kcal": r["energy_kcal"]})
    return rows, {"set": "SimpleFood45", "truth": "weighed single foods; kcal from the card",
                  "dropped": dict(dropped)}


def plain_water(name: str) -> bool:
    return name.strip().lower() == "water"


def mensa(folder: Path) -> tuple[list[dict], dict]:
    grams: dict[str, float] = {}
    water = Counter()
    for r in csv.DictReader((folder / "labels_flat.csv").open()):
        if plain_water(r["food"]):
            water["items of plain water left out of the plate's mass"] += 1
            continue
        grams[r["image"]] = grams.get(r["image"], 0.0) + float(r["portion"])
    images = folder / "GT_Mensa_2025" / "resized_images"
    rows = [{"id": Path(i).stem, "path": images / i, "group": Path(i).stem, "mass": g} for i, g in grams.items()]
    return rows, {"set": "Mensa-870 (Marchetti et al. 2026)", "truth": "weighed items summed per photo",
                  "dropped": dict(water)}


def nutriconv(folder: Path) -> tuple[list[dict], dict]:
    rows = []
    for line in (folder / "labels.csv").read_text().splitlines():
        if not line.strip():
            continue
        index, _cls, name, grams = line.split(";")
        rows.append({"id": f"nc{int(index):03d}", "path": folder / "images" / f"{int(index)}.jpg",
                     "group": f"nc{int(index):03d}", "mass": float(grams), "food": name.strip("_ ")})
    return rows, {"set": "NutriConv (EFSA PANCAKE)", "truth": "weighed single foods"}


def recipes(extras: list[str], drop: list[str], manifest: Path, per_set: int, seed: int) -> tuple[list[dict], dict]:
    from finetune_food_encoder import held_back, mm_food
    run = json.loads(manifest.read_text())
    if sorted(run.get("extra", [])) != sorted(extras) or sorted(run.get("drop", [])) != sorted(drop):
        raise SystemExit(f"--extra/--drop differ from the run's manifest: {run.get('extra')} {run.get('drop')}")
    train_seed = int(run["seed"])
    rows, check = [], {}
    for spec in sorted(extras):
        name, _, folder = spec.partition("=")
        folder = Path(folder)
        ids = set(pl.read_csv(folder / "labels.csv", columns=["id"], schema_overrides={"id": pl.Utf8})["id"])
        frame, path = mm_food(folder, name, frozenset(drop) & ids)
        held = held_back(frame["set"].to_list(), frame["group"].to_list(), 0.1, train_seed)
        held_groups = {g for _, g in held}
        fitted = {i for i, g in zip(frame["id"], frame["group"]) if g not in held_groups}
        pool = sorted(i for i, g in zip(frame["id"], frame["group"]) if g in held_groups)
        drawn = sorted(random.Random(seed).sample(pool, min(per_set, len(pool))))
        overlap = sorted(set(drawn) & (fitted | set(drop)))
        if overlap:
            raise SystemExit(f"{name}: drawn ids the run fitted on or dropped: {overlap[:5]}")
        labels = {r["id"]: r for r in pl.read_csv(folder / "labels.csv", schema_overrides={"id": pl.Utf8}).iter_rows(named=True)}
        for i in drawn:
            rows.append({"id": i, "path": path[(f"{name}_train", i)], "group": f"{name}/{i}",
                         **{t: labels[i].get(t) for t in TRUTHS}})
        check[name] = {"photos": frame.height, "held_back": len(pool), "fitted": len(fitted), "drawn": len(drawn),
                       "drawn_and_fitted_or_dropped": len(overlap)}
    return rows, {"set": "recipe photos held back by " + str(manifest.parent.name),
                  "truth": "per-serving recipe arithmetic, not a weighed plate", "train_seed": train_seed,
                  "draw_seed": seed, "per_set": per_set, "check": check}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("set", choices=["cgmacros", "omnifood", "simplefood45", "mensa", "nutriconv", "recipes"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--food", type=Path)
    parser.add_argument("--meals", type=Path)
    parser.add_argument("--self-chosen", action="store_true")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--extra", action="append", default=[], metavar="NAME=DIR")
    parser.add_argument("--drop", action="append", default=[], metavar="ID")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--per-set", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if (args.out / "list.csv").exists():
        raise SystemExit(f"{args.out}/list.csv exists: write a new version, never over one a run reads")
    need = {"cgmacros": ("food", "meals"), "omnifood": ("food",), "simplefood45": ("folder",), "mensa": ("folder",),
            "nutriconv": ("folder",), "recipes": ("manifest",)}[args.set]
    absent = [n for n in need if getattr(args, n) is None]
    if absent:
        parser.error(f"{args.set} needs --{' --'.join(absent)}")
    rows, manifest = {
        "cgmacros": lambda: cgmacros(args.food, args.meals, args.self_chosen),
        "omnifood": lambda: omnifood(args.food),
        "simplefood45": lambda: simplefood45(args.folder),
        "mensa": lambda: mensa(args.folder),
        "nutriconv": lambda: nutriconv(args.folder),
        "recipes": lambda: recipes(args.extra, args.drop, args.manifest, args.per_set, args.seed),
    }[args.set]()
    print(write(args.out, rows, manifest))
    print(json.dumps(json.loads((args.out / "manifest.json").read_text()), indent=1))


if __name__ == "__main__":
    main()
