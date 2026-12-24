# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=10.4"]
# ///
"""NutritionVerse-Synth's rendered scenes packed as training photos with their weight and nutrients.

    uv run --script scripts/food_nvsynth_pack.py --food FOOD_DIR --out DIR [--views 4] [--scenes N]

FOOD_DIR is the data area's `food/` folder, with `nutritionverse-synth/` fetched and unpacked
(`food_datasets.py fetch nutritionverse-synth`). The output folder is in MM-Food's shape, so the fine-tune reads it
with `--extra nvsynth=DIR` and nothing else changes: `img/<id>.jpg` and a `labels.csv` of
`id,group,mass,kcal,carbs,protein,fat`. The `group` column is the rendered scene, so a plate's several views stay
on one side of the split.

**Where the labels come from, and what is assumed.** A rendered scene is a plate with scanned foods placed on it.
Its own metadata names each object by the scan it came from, and the scan's name carries the weight that was
measured before it was scanned: `id_104_chocolate_granola_bar_35g` is 35 g of that granola bar. The nutrients of a
gram of each food are read from NutritionVerse-Real's dish table, the same group's real photos of the same 105
foods, where every item row gives a weight and its nutrients. That table is exactly consistent: a food's kcal per
gram is the same in every row it appears in, and this tool refuses the table if that ever stops being true, since
then a per-gram figure would depend on which row was read. A scene's label is the sum over its objects of the
object's grams times its food's per-gram figures.

Two assumptions, stated because they are assumptions and not measurements:

- A scan numbered past the first (`costco_california_sushi_roll_3`) takes the per-gram figures of the first scan of
  that food, the only one the real table lists. They are different physical rolls of one product.
- The plate itself is not food and is left out, as are unlabelled parts of the scene.

The photos are the four viewpoints per scene that the dataset's own split files name, shrunk to a 512 px short side
as the other photo folders here are. `--scenes N` packs the first N scenes by id, for a trial run.

The dataset is CC BY-NC-SA 4.0, non-commercial and share-alike: a model trained on it is not ours to publish for
the app without the owner's word (`scripts/food_datasets.toml`).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

TARGETS = ("mass", "kcal", "carbs", "protein", "fat")
#: the real table's column per target, where the item's own weight is `mass`
COLUMN = {"kcal": "calories(kCal)", "carbs": "carbohydrates(g)", "protein": "protein(g)", "fat": "fat(g)"}
SCAN = re.compile(r"^id_\d+_(?P<food>.+?)_(?P<grams>\d+(?:\.\d+)?)g$")
NOT_FOOD = ("UNLABELLED", "plate")


class Refused(SystemExit):
    """Something the tool will not guess at: said out loud, never worked around."""


def scan_weight(model_label: str) -> tuple[str, float]:
    """The food and the grams a scan's name carries, e.g. `id_104_chocolate_granola_bar_35g` -> granola bar, 35 g.

    A name this does not fit is refused rather than skipped: a scene silently short of one object would carry a
    weight lower than the picture shows, and nothing downstream could tell.
    """
    m = SCAN.match(model_label)
    if not m:
        raise Refused(f"a scan's name does not carry its weight: {model_label!r}")
    return m.group("food"), float(m.group("grams"))


def per_gram(dish_table: Path) -> dict[str, dict[str, float]]:
    """Nutrients of one gram of each food, read from NutritionVerse-Real's dish table.

    Every item row gives a food, its weight and its nutrients, so a gram's worth is the row divided by the weight.
    The table is consistent to the last digit, and a food whose per-gram figures differ between rows by more than a
    thousandth is refused: the figure would then depend on which row happened to be read first.
    """
    seen: dict[str, dict[str, float]] = {}
    with dish_table.open() as f:
        for row in csv.DictReader(f):
            i = 1
            while row.get(f"food_item_type_{i}"):
                food, weight = row[f"food_item_type_{i}"].strip(), float(row[f"food_weight_g_{i}"] or 0)
                if food and weight > 0:
                    one = {t: float(row[f"{COLUMN[t]}_{i}"]) / weight for t in COLUMN}
                    old = seen.setdefault(food, one)
                    off = [t for t in COLUMN if abs(old[t] - one[t]) > 1e-3 * max(abs(old[t]), 1e-9)]
                    if off:
                        raise Refused(f"{dish_table}: {food} gives two different figures per gram for {off}; "
                                      "the per-gram table cannot be read from this file")
                i += 1
    if not seen:
        raise Refused(f"{dish_table}: no food item rows")
    return seen


def food_row(food: str, table: dict[str, dict[str, float]]) -> dict[str, float]:
    """The per-gram figures of a scanned food, by its name in the rendered scenes.

    The scenes write a name with underscores (`costco_california_sushi_roll_3`), the table with hyphens and the
    first scan's number (`costco-california-sushi-roll-1`). A later scan of one product falls back to the first,
    which is the assumption the module docstring states; a food in neither form is refused.
    """
    plain = food.replace("_", "-")
    if plain in table:
        return table[plain]
    first = re.sub(r"-\d+$", "-1", plain)
    if first in table:
        return table[first]
    raise Refused(f"no nutrients for the scanned food {food!r} (tried {plain!r} and {first!r})")


def scene_label(objects: dict, table: dict[str, dict[str, float]]) -> dict[str, float]:
    """A rendered scene's weight and nutrients: its objects' grams, and those grams' worth of each nutrient."""
    out = {t: 0.0 for t in TARGETS}
    for name, obj in sorted(objects.items()):
        if obj.get("class") in NOT_FOOD or obj.get("model_label") in NOT_FOOD:
            continue
        food, grams = scan_weight(obj["model_label"])
        one = food_row(food, table)
        out["mass"] += grams
        for t in COLUMN:
            out[t] += grams * one[t]
    if out["mass"] <= 0:
        raise Refused("a scene with no food on the plate")
    return out


def scene_views(split: dict) -> dict[str, list[str]]:
    """Scene id to its image paths, as the dataset's own split file lists them (`foodverse/scene288/3_rgb.png`)."""
    out: dict[str, list[str]] = {}
    for im in split["images"]:
        scene = Path(im["file_name"]).parent.name
        out.setdefault(scene, []).append(im["file_name"])
    return {s: sorted(v) for s, v in sorted(out.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--food", type=Path, required=True, help="the data area's food/ folder")
    parser.add_argument("--out", type=Path, required=True, help="the folder to write, in MM-Food's shape")
    parser.add_argument("--split", default="train", choices=("train", "val", "test"),
                        help="which of the dataset's own splits to pack (default its training scenes)")
    parser.add_argument("--views", type=int, default=4, help="at most this many viewpoints per scene")
    parser.add_argument("--scenes", type=int, help="pack only the first N scenes by id, for a trial run")
    parser.add_argument("--short", type=int, default=512, help="shrink each photo to this short side")
    args = parser.parse_args()

    from fetch_mm_food_photos import shrink
    root = args.food / "nutritionverse-synth"
    split_file = next(root.glob(f"**/splits/{args.split}.json"), None)
    if split_file is None:
        raise Refused(f"no splits/{args.split}.json under {root}: fetch and unpack the set first "
                      f"(food_datasets.py fetch --root {args.food} nutritionverse-synth)")
    meta_root = next((p for p in root.glob("**/metadata/scene_0000") if p.is_dir()), None)
    if meta_root is None:
        raise Refused(f"no metadata/scene_0000 under {root}: the masks-and-metadata part is missing")
    meta_root = meta_root.parent
    photo_root = next((p.parent for p in root.glob("**/foodverse") if p.is_dir()), None)
    if photo_root is None:
        raise Refused(f"no foodverse/ folder of rendered photos under {root}: the image parts are missing")
    table = per_gram(args.food / "nutritionverse-real/data/nutritionverse_dish_metadata3.csv")
    views = scene_views(json.loads(split_file.read_text()))
    if args.scenes:
        views = dict(sorted(views.items(), key=lambda kv: int(re.sub(r"\D", "", kv[0])))[: args.scenes])
    (args.out / "img").mkdir(parents=True, exist_ok=True)

    rows, missing = [], []
    for scene, files in views.items():
        number = int(re.sub(r"\D", "", scene))
        meta = meta_root / f"scene_{number:04d}" / f"{number:04d}_metadata.json"
        if not meta.is_file():
            missing.append(str(meta))
            continue
        label = scene_label(json.loads(meta.read_text()), table)
        for path in files[: args.views]:
            src = photo_root / path
            if not src.is_file():
                missing.append(path)
                continue
            ident = f"{scene}_{Path(path).stem}"
            (args.out / "img" / f"{ident}.jpg").write_bytes(shrink(src.read_bytes(), args.short))
            rows.append({"id": ident, "group": scene, **{t: round(label[t], 4) for t in TARGETS}})
    if not rows:
        raise Refused(f"nothing packed: {len(missing)} scenes or photos were not found, first {missing[:3]}")
    with (args.out / "labels.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, ["id", "group", *TARGETS])
        w.writeheader()
        w.writerows(rows)
    report = {"photos": len(rows), "scenes": len({r["group"] for r in rows}), "split": args.split,
              "views_per_scene": args.views, "short_side": args.short, "not_found": len(missing),
              "mean_mass_g": round(sum(r["mass"] for r in rows) / len(rows), 1),
              "nutrients_from": "nutritionverse-real/data/nutritionverse_dish_metadata3.csv, per gram",
              "licence": "CC BY-NC-SA 4.0 (non-commercial, share-alike)"}
    (args.out / "manifest.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report), flush=True)
    if missing:
        print(f"{len(missing)} scenes or photos not found, first {missing[:3]}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
