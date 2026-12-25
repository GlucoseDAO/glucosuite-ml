# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=10.4", "numpy>=2.0"]
# ///
"""NutritionVerse-Synth's rendered scenes packed as training photos with their weight and nutrients.

    uv run --script scripts/food_nvsynth_pack.py --food FOOD_DIR --out DIR [--views 4] [--scenes N] [--max-mass G]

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

**Which photo a label belongs to.** The split files name a photo `foodverse/scene3570/1_rgb.png`, and no such path
exists in the archives, which hold `scene_3570/1835_viewport_1.png` instead. The folder is the scene, in four
digits; the number the file name starts with is the render job's own counter, and in most scenes it is a different
number from the folder's. Since a label is pinned to a photo by its folder alone, `--check N` tests that pinning
on N photos before anything is packed: every object's bounding box in the dataset's own mask for that scene and
viewpoint must be where the split file's annotations say it is. A wrong folder or viewpoint moves the food and the
check refuses. Over 12 photos the boxes all matched, while a different scene's mask matched only the plate, which
sits in the same place in every scene.

The dataset is CC BY-NC-SA 4.0, non-commercial and share-alike: a model trained on it is not ours to publish for
the app without the owner's word (`scripts/food_datasets.toml`).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

TARGETS = ("mass", "kcal", "carbs", "protein", "fat")
#: the real table's column per target, where the item's own weight is `mass`
COLUMN = {"kcal": "calories(kCal)", "carbs": "carbohydrates(g)", "protein": "protein(g)", "fat": "fat(g)"}
SCAN = re.compile(r"^id_\d+_(?P<food>.+?)_(?P<grams>\d+(?:\.\d+)?)g$")
NOT_FOOD = ("UNLABELLED", "plate")
#: how a split file names a rendered photo, and how the archives name the same photo on disk
SPLIT_PHOTO = re.compile(r"^foodverse/scene(?P<scene>\d+)/(?P<view>\d+)_rgb\.png$")
DISK_PHOTO = re.compile(r"^\d+_viewport_(?P<view>\d+)\.png$")
#: pixels a box may be out by and still count as the same object, for the mapping check
BOX_SLACK = 3.0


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


def within_mass(label: dict[str, float], max_mass: float | None) -> bool:
    """Whether a scene is packed under `--max-mass`: its plate weighs at most MAX_MASS grams (no limit when None)."""
    if max_mass is not None and max_mass <= 0:
        raise Refused(f"--max-mass {max_mass}: give a weight in grams above 0")
    return max_mass is None or label["mass"] <= max_mass


def scene_views(split: dict) -> dict[int, list[int]]:
    """Scene number to its viewpoint numbers, read from the names the dataset's own split file uses.

    A split file names a photo `foodverse/scene288/3_rgb.png`: scene 288 seen from viewpoint 3. No such path is on
    disk anywhere (see `photo_index`), so the name is read for its two numbers and nothing else. Viewpoints come
    back in number order, so `--views 4` takes the same four every run.
    """
    out: dict[int, list[int]] = {}
    for im in split["images"]:
        m = SPLIT_PHOTO.match(im["file_name"])
        if not m:
            raise Refused(f"a split file names a photo in an unknown shape: {im['file_name']!r}")
        out.setdefault(int(m.group("scene")), []).append(int(m.group("view")))
    return {s: sorted(v) for s, v in sorted(out.items())}


def photo_roots(root: Path) -> list[Path]:
    """The unpacked folders of rendered photos, which the dataset ships as two halves."""
    found = sorted(p for p in root.iterdir() if p.is_dir() and "images" in p.name)
    if not found:
        raise Refused(f"no unpacked folder of rendered photos under {root}: the image parts are missing or still "
                      f"zipped (food_datasets.py fetch --root {root.parent} nutritionverse-synth)")
    return found


def photo_index(roots: list[Path]) -> dict[int, dict[int, Path]]:
    """Scene number and viewpoint number to the rendered photo on disk.

    The archives hold `scene_3570/1835_viewport_1.png`. The folder, in four digits, is the scene; the number the
    file name starts with is the render job's own counter, which matches the folder in some scenes and not in
    others, so it is read for nothing. That the folder really is the scene the split file means, and the viewport
    really is its viewpoint, is not assumed here: `mapping_checked` tests it against the dataset's own masks before
    a run packs anything. Two photos of one scene and viewpoint are refused rather than ordered arbitrarily.
    """
    out: dict[int, dict[int, Path]] = {}
    for top in roots:
        for folder in sorted(top.glob("scene_[0-9]*")):
            scene = int(re.sub(r"\D", "", folder.name))
            for photo in sorted(folder.glob("*_viewport_*.png")):
                m = DISK_PHOTO.match(photo.name)
                if not m:
                    continue
                view = int(m.group("view"))
                seen = out.setdefault(scene, {})
                if view in seen:
                    raise Refused(f"two photos for scene {scene} viewpoint {view}: {seen[view]} and {photo}")
                seen[view] = photo
    if not out:
        raise Refused(f"no rendered photos under {', '.join(str(r) for r in roots)}")
    return out


def mask_boxes(mask: Path) -> list[tuple[float, float, float, float]]:
    """Every object's bounding box in a mask picture, one box per colour, as `x, y, width, height`."""
    import numpy as np
    from PIL import Image

    arr = np.array(Image.open(mask).convert("RGB"))
    out = []
    for colour in np.unique(arr.reshape(-1, 3), axis=0):
        ys, xs = np.where(np.all(arr == colour, axis=-1))
        out.append((float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)))
    return out


def mapping_checked(masks: Path, split: dict, index: dict[int, dict[int, Path]], picks: int, seed: int) -> int:
    """Test what a photo's folder and file stand for, against the dataset's own masks. Refuses a mismatch.

    A label is pinned to a photo by its folder's number alone, and the file names argue against that: in most
    scenes the file's own number is a different one. So for a few photos the split file names, every object's
    bounding box in that scene and viewpoint's mask is looked for among the boxes of the mask the folder holds. A
    wrong folder or a wrong viewpoint moves the food, and the boxes stop matching; the plate, which sits in the
    same place in every scene, matches either way, which is why every box must match and not merely one.

    Returns the number of boxes checked. Nothing is packed until this passes.
    """
    boxes_by_image: dict[str, list[list[float]]] = {}
    for a in split["annotations"]:
        box = a["bbox"] if isinstance(a["bbox"], list) else json.loads(a["bbox"])
        boxes_by_image.setdefault(str(a["image_id"]), []).append([float(v) for v in box])
    named = {str(im["id"]): im["file_name"] for im in split["images"]}
    usable = sorted(i for i in named if boxes_by_image.get(i))
    if not usable:
        raise Refused("the split file carries no object boxes, so the scene mapping cannot be checked")
    chosen = random.Random(seed).sample(usable, min(picks, len(usable)))
    checked = 0
    for image_id in chosen:
        m = SPLIT_PHOTO.match(named[image_id])
        scene, view = int(m.group("scene")), int(m.group("view"))
        photo = index.get(scene, {}).get(view)
        if photo is None:
            raise Refused(f"the split file names scene {scene} viewpoint {view}, which is on no disk here")
        mask = masks / f"scene_{scene:04d}" / photo.name
        if not mask.is_file():
            raise Refused(f"no mask for scene {scene} viewpoint {view} at {mask}")
        disk = mask_boxes(mask)
        for want in boxes_by_image[image_id]:
            if not any(all(abs(w - d) <= BOX_SLACK for w, d in zip(want, box)) for box in disk):
                raise Refused(f"scene {scene} viewpoint {view}: the mask in {mask.parent.name} does not hold the "
                              f"object at {want}, so a photo's folder is not the scene its label would come from")
            checked += 1
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--food", type=Path, required=True, help="the data area's food/ folder")
    parser.add_argument("--out", type=Path, required=True, help="the folder to write, in MM-Food's shape")
    parser.add_argument("--split", default="train", choices=("train", "val", "test"),
                        help="which of the dataset's own splits to pack (default its training scenes)")
    parser.add_argument("--views", type=int, default=4, help="at most this many viewpoints per scene")
    parser.add_argument("--scenes", type=int, help="pack only the first N scenes by id, for a trial run")
    parser.add_argument("--short", type=int, default=512, help="shrink each photo to this short side")
    parser.add_argument("--check", type=int, default=8,
                        help="check the scene mapping on this many photos against the masks before packing")
    parser.add_argument("--seed", type=int, default=11, help="which photos the mapping check picks")
    parser.add_argument("--max-mass", type=float, default=None,
                        help="pack only the plates weighing at most this many grams, to train on the weights real "
                             "test dishes have; the plates left out are counted in the manifest")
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
    mask_root = next((p for p in root.glob("**/instance_segmentation/scene_0000") if p.is_dir()), None)
    if mask_root is None and args.check:
        raise Refused(f"no instance_segmentation/scene_0000 under {root}, so the scene mapping cannot be checked")
    table = per_gram(args.food / "nutritionverse-real/data/nutritionverse_dish_metadata3.csv")
    split = json.loads(split_file.read_text())
    views = scene_views(split)
    index = photo_index(photo_roots(root))
    boxes = mapping_checked(mask_root.parent, split, index, args.check, args.seed) if args.check else 0
    if args.scenes:
        views = dict(sorted(views.items())[: args.scenes])
    (args.out / "img").mkdir(parents=True, exist_ok=True)

    rows, missing, heavier = [], [], 0
    for scene, view_numbers in views.items():
        meta = meta_root / f"scene_{scene:04d}" / f"{scene:04d}_metadata.json"
        if not meta.is_file():
            missing.append(str(meta))
            continue
        label = scene_label(json.loads(meta.read_text()), table)
        if not within_mass(label, args.max_mass):
            heavier += 1
            continue
        for view in view_numbers[: args.views]:
            src = index.get(scene, {}).get(view)
            if src is None:
                missing.append(f"scene {scene} viewpoint {view}")
                continue
            ident = f"scene{scene:04d}_view{view:02d}"
            (args.out / "img" / f"{ident}.jpg").write_bytes(shrink(src.read_bytes(), args.short))
            rows.append({"id": ident, "group": f"scene{scene:04d}", **{t: round(label[t], 4) for t in TARGETS}})
    if not rows:
        raise Refused(f"nothing packed: {len(missing)} scenes or photos were not found, first {missing[:3]}")
    with (args.out / "labels.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, ["id", "group", *TARGETS])
        w.writeheader()
        w.writerows(rows)
    report = {"photos": len(rows), "scenes": len({r["group"] for r in rows}), "split": args.split,
              "views_per_scene": args.views, "short_side": args.short, "not_found": len(missing),
              "max_mass_g": args.max_mass, "scenes_heavier_left_out": heavier,
              "mean_mass_g": round(sum(r["mass"] for r in rows) / len(rows), 1),
              "nutrients_from": "nutritionverse-real/data/nutritionverse_dish_metadata3.csv, per gram",
              "mapping_check": {"photos": args.check, "object_boxes_matched": boxes, "seed": args.seed},
              "licence": "CC BY-NC-SA 4.0 (non-commercial, share-alike)"}
    (args.out / "manifest.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report), flush=True)
    if missing:
        print(f"{len(missing)} scenes or photos not found, first {missing[:3]}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
