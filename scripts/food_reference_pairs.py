# /// script
# requires-python = ">=3.11"
# dependencies = ["openpyxl>=3.1", "pillow>=10.0", "pillow-heif>=0.18"]
# ///
"""Pair the two photos of each dish in a set shot plain and with a reference object, and join the hand truths.

    uv run --script scripts/food_reference_pairs.py build --root FOOD_DIR [--set danish-carbs]
        [--out data/output/reference_pairs] [--no-convert]

FOOD_DIR is the data area's `food/` folder. What the tool reads is in two files it never guesses from:
`scripts/food_datasets.toml` says where each set lies, and `scripts/food_reference_pairs.toml` says where its
photos, its spreadsheet and its columns are inside that folder.

It writes `pairs.csv`: one row per dish that has both photos, with the dish's number, the part it belongs to, the
path of each photo, and whatever truths the sheet gives (carbohydrate in grams, weight in grams, the food's name).
Dishes with only one photo, and dishes with no truth, are left out of the file and counted in `report.json`, which
also names every file whose name had to be repaired to be read.

Photo names in these sets are typed by hand and are not consistent: `No. 12.jpeg`, `No. 12 - with ref.jpeg`,
`No. 35 with ref..jpg`, `No. 34..jpg`, and one file whose number is split as `No. 1 2- with ref.jpeg`. The reader
takes the digits before the reference marker as the number and says in the report which names it repaired.

Some photos are HEIC, which the image libraries we use do not read. `build` writes a JPEG beside the manifest for
each of those and points the manifest at it; the originals are never touched. `--no-convert` skips that and leaves
the HEIC paths in the manifest.

This tool only prepares the comparison. Scoring the two views against each other is
`scripts/food_paired_compare.py`, which takes one predictions file per view.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

LAYOUT = Path(__file__).with_name("food_reference_pairs.toml")
SETS = Path(__file__).with_name("food_datasets.toml")
PHOTO = (".jpg", ".jpeg", ".png", ".heic", ".heif")
HEIC = (".heic", ".heif")
# "with ref", "with reference", "withref", however the spaces, dashes and dots around it fell.
MARKER = re.compile(r"with\s*ref")


@dataclass(frozen=True)
class Part:
    name: str
    images: str
    sheet: str
    number: str
    carbs: str = ""
    mass: str = ""
    label: str = ""


@dataclass(frozen=True)
class Shot:
    """One set photographed twice."""
    id: str
    root: str
    book: str
    part: list[Part] = field(default_factory=list)


def load_layout(path: Path = LAYOUT) -> list[Shot]:
    """Read the layout file; every problem is collected and raised together."""
    raw = tomllib.loads(path.read_text())["set"]
    problems, out, seen = [], [], set()
    for i, s in enumerate(raw):
        where = s.get("id", f"entry {i + 1}")
        if not s.get("part"):
            problems.append(f"{where}: no part")
            continue
        if where in seen:
            problems.append(f"{where}: id used twice")
        seen.add(where)
        parts, names = [], set()
        for p in s["part"]:
            missing = [k for k in ("name", "images", "sheet", "number") if not p.get(k)]
            if missing:
                problems.append(f"{where}: a part is missing {missing}")
                continue
            if not (p.get("carbs") or p.get("mass")):
                problems.append(f"{where}/{p['name']}: a part with neither carbs nor mass has nothing to compare")
            if p["name"] in names:
                problems.append(f"{where}: part name {p['name']!r} used twice")
            names.add(p["name"])
            parts.append(Part(**{k: p.get(k, "") for k in ("name", "images", "sheet", "number", "carbs", "mass",
                                                           "label")}))
        for key in ("root", "book"):
            value = s.get(key, "")
            if Path(value).is_absolute() or ".." in Path(value).parts:
                problems.append(f"{where}: {key} must stay inside the set's folder")
        out.append(Shot(id=where, root=s.get("root", ""), book=s.get("book", ""), part=parts))
    if problems:
        raise ValueError("the reference-pair layout is not valid:\n  " + "\n  ".join(problems))
    return out


def read_name(stem: str) -> tuple[int | None, bool, bool]:
    """A photo's file name without its extension, as (dish number, shot with a reference object, name repaired).

    The number is None when the name holds no digits before the reference marker. "Repaired" says the digits were
    not one clean run, so the name needed mending: the reader's answer for it is a guess worth printing.
    """
    text = stem.lower()
    found = MARKER.search(text)
    with_ref = found is not None
    head = text[:found.start()] if found else text
    digits = re.findall(r"\d+", head)
    if not digits:
        return None, with_ref, False
    number = int("".join(digits))
    # One clean run of digits, nothing but separators around it: the name was written as intended.
    clean = len(digits) == 1
    return number, with_ref, not clean


def pair_up(names: list[str]) -> tuple[dict[int, dict[str, str]], list[str], list[str]]:
    """Group photo file names by dish number.

    Returns the dishes that have both views, the names that could not be read or were doubled, and the names whose
    dish has only one view.
    """
    seen: dict[int, dict[str, str]] = {}
    bad: list[str] = []
    for name in sorted(names):
        if not name.lower().endswith(PHOTO):
            continue
        number, with_ref, _ = read_name(Path(name).stem)
        if number is None:
            bad.append(name)
            continue
        view = "ref" if with_ref else "plain"
        if view in seen.setdefault(number, {}):
            bad.append(name)
            continue
        seen[number][view] = name
    both = {n: v for n, v in sorted(seen.items()) if len(v) == 2}
    lonely = [v for n, views in sorted(seen.items()) if len(views) == 1 for v in views.values()]
    return both, bad, lonely


def number_of(value: object) -> float | None:
    """A spreadsheet cell as a number, or None when it is empty or not one."""
    if value is None:
        return None
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def read_truths(book: Path, part: Part) -> dict[int, dict[str, object]]:
    """The sheet's rows as dish number to its truths; a row with no number, or no truth at all, is left out."""
    from openpyxl import load_workbook

    wb = load_workbook(book, data_only=True, read_only=True)
    if part.sheet not in wb.sheetnames:
        raise ValueError(f"{book} has no sheet {part.sheet!r}; it has {wb.sheetnames}")
    rows = wb[part.sheet].iter_rows(values_only=True)
    header = [str(c).strip() if c is not None else "" for c in next(rows)]
    wanted = {"number": part.number, "carbs": part.carbs, "mass": part.mass, "label": part.label}
    where = {}
    for key, column in wanted.items():
        if not column:
            continue
        if column.strip() not in header:
            raise ValueError(f"{book}, sheet {part.sheet!r}: no column {column!r}; it has {header}")
        where[key] = header.index(column.strip())
    out: dict[int, dict[str, object]] = {}
    for row in rows:
        number = number_of(row[where["number"]]) if where["number"] < len(row) else None
        if number is None:
            continue
        got: dict[str, object] = {}
        for key in ("carbs", "mass"):
            if key in where and where[key] < len(row):
                value = number_of(row[where[key]])
                if value is not None:
                    got[key] = value
        if "label" in where and where["label"] < len(row) and row[where["label"]] is not None:
            got["label"] = str(row[where["label"]]).strip()
        if not any(k in got for k in ("carbs", "mass")):
            continue
        out[int(number)] = got
    return out


def as_jpeg(src: Path, dest: Path) -> Path:
    """Write a HEIC photo out as JPEG, once; the original is left alone."""
    if dest.exists():
        return dest
    import pillow_heif
    from PIL import Image

    pillow_heif.register_heif_opener()
    dest.parent.mkdir(parents=True, exist_ok=True)
    from photo_read import upright

    with Image.open(src) as im:
        upright(im).save(dest, "JPEG", quality=95)  # turned now, so the JPEG needs no tag of its own
    return dest


def dataset_dir(set_id: str, root: Path) -> Path:
    """The set's folder under the food root, from the dataset list."""
    sets = tomllib.loads(SETS.read_text())["dataset"]
    for d in sets:
        if d.get("id") == set_id:
            return root / d["dir"]
    raise ValueError(f"{SETS.name} lists no set {set_id!r}")


def build(shot: Shot, root: Path, out: Path, convert: bool) -> dict:
    """Write the pair manifest for one set and return the report."""
    base = dataset_dir(shot.id, root) / shot.root
    book = base / shot.book
    if not book.exists():
        raise FileNotFoundError(f"{book} is not there; fetch the set with food_datasets.py first")
    out.mkdir(parents=True, exist_ok=True)
    rows, report = [], {"set": shot.id, "parts": []}
    for part in shot.part:
        folder = base / part.images
        if not folder.is_dir():
            raise FileNotFoundError(f"{folder} is not there")
        names = [p.name for p in folder.iterdir() if p.is_file()]
        both, bad, lonely = pair_up(names)
        repaired = sorted(n for n in names if n.lower().endswith(PHOTO) and read_name(Path(n).stem)[2])
        truths = read_truths(book, part)
        kept, no_truth = 0, []
        for number, views in both.items():
            if number not in truths:
                no_truth.append(number)
                continue
            paths = {}
            for view, name in views.items():
                src = folder / name
                if convert and src.suffix.lower() in HEIC:
                    src = as_jpeg(src, out / "jpeg" / part.name.replace(" ", "_") / f"{number}_{view}.jpg")
                paths[view] = str(src)
            got = truths[number]
            rows.append({"set": shot.id, "part": part.name, "number": number,
                         "id": f"{shot.id}/{part.name.replace(' ', '-')}/{number}",
                         "plain": paths["plain"], "ref": paths["ref"],
                         "carbs_g": got.get("carbs", ""), "mass_g": got.get("mass", ""),
                         "name": got.get("label", "")})
            kept += 1
        report["parts"].append({"part": part.name, "photos": len(names), "pairs": len(both), "kept": kept,
                                "unreadable names": sorted(bad), "photos without a partner": sorted(lonely),
                                "pairs with no truth": sorted(no_truth), "names repaired": repaired})
    fields = ["set", "part", "number", "id", "plain", "ref", "carbs_g", "mass_g", "name"]
    with (out / "pairs.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_views(shot.id, rows, out)
    report["rows"] = len(rows)
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def write_views(set_id: str, rows: list[dict], out: Path) -> tuple[Path, Path]:
    """The manifest again as the two files the encoder and the heads read: one view is one set of photos.

    `photos.csv` is `set,id,path` for `food_encoder_embed.py --photos`, and `truths.csv` is `set,id,carbs,mass`
    for `food_encoder_heads.py --extra`. The same dish keeps one id in both views, so the two can be paired.
    """
    photos, truths = [], []
    for r in rows:
        for view in ("plain", "ref"):
            name = f"{set_id}_{view}"
            photos.append({"set": name, "id": r["id"], "path": r[view]})
            truths.append({"set": name, "id": r["id"], "carbs": r["carbs_g"], "mass": r["mass_g"]})
    for path, fields, body in ((out / "photos.csv", ["set", "id", "path"], photos),
                               (out / "truths.csv", ["set", "id", "carbs", "mass"], truths)):
        with path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(body)
    return out / "photos.csv", out / "truths.csv"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the pair manifest")
    b.add_argument("--root", type=Path, required=True, help="the data area's food/ folder")
    b.add_argument("--set", dest="set_id", default="", help="one set's id; all of them by default")
    b.add_argument("--out", type=Path, default=Path("data/output/reference_pairs"))
    b.add_argument("--no-convert", action="store_true", help="leave HEIC photos as they are")
    args = ap.parse_args()

    shots = load_layout()
    if args.set_id:
        shots = [s for s in shots if s.id == args.set_id]
        if not shots:
            print(f"no set {args.set_id!r} in {LAYOUT.name}", file=sys.stderr)
            return 2
    for shot in shots:
        out = args.out / shot.id
        report = build(shot, args.root, out, convert=not args.no_convert)
        print(json.dumps(report, indent=1))
        print(f"{report['rows']} pairs -> {out / 'pairs.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
