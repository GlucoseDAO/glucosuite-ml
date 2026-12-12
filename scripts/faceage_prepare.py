# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy>=1.26,<2", "polars>=1.0", "pillow", "pyarrow"]
# ///
"""Face-age training photos from several open sets, in one shape: `img/<id>.jpg` (short side 256) and `labels.csv`.

    uv run --script scripts/faceage_prepare.py --raw RAW_DIR --out OUT_DIR

RAW_DIR holds the sets as downloaded:
- `utkface/` (Hub copy nu-delta/utkface: parquet with image bytes and age; aligned 200 x 200 faces). No identities:
  held out by a hash of the file name;
- `agedb/train/` (Hub copy marcelohaps/agedb: `metadata.csv` with identity and age). Held out by identity;
- `lagenda/` (Hub copy uaebn/lagenda: `lagenda_annotation.csv`, face boxes in full photos, ages; the copy holds
  9,999 of the 67,159 photos). Faces cut with 40 % margin each side, like APPA-REAL's crops; held out by photo;
- `fgnet/jpg.zip` (FG-NET: `<person>A<age>[a-z].JPG`, 1,002 faces of 82 people). Held out by person.

A tenth of each set (by those groups, seed 7) is `held` for checking progress, the rest `train`. With `--sets ...,imdbwiki,appa_train` also IMDB-WIKI's face
crops (filtered, capped per year of age) and APPA-REAL's train split; APPA-REAL's valid and test splits are never read
here.
With `b3fd` B3FD (Bias-balanced cleaned IMDB, WIKI and CACD, `b3fd/B3FD/<person>/<file>` 256 x 256 aligned faces and
`b3fd/B3FD_metadata/B3FD_age.csv`, 375,592 faces; ages from birth date and photo year): held out by person, capped
per year of age; it replaces `imdbwiki`, whose photos it re-cleans, so the two are never combined. With `afad` the
Asian Face Age Dataset (`afad/AFAD-Full/<age>/<111|112>/<id>-<n>.jpg`, 165,501 faces aged 15 to 72): faces under 80
px left out, held out by the id before the dash, capped per year of age. FairFace is not read: it gives age in bins
of ten years, not an age.

`labels.csv`: id, source, age (years), group, split.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import polars as pl
from PIL import Image

SHORT = 256


def held(group: str, seed: int = 7) -> bool:
    return int(hashlib.sha1(f"{seed}:{group}".encode()).hexdigest(), 16) % 10 == 0


def save(img: Image.Image, path: Path) -> None:
    img = img.convert("RGB")
    w, h = img.size
    s = SHORT / min(w, h)
    if s < 1:
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.BILINEAR)
    img.save(path, quality=92)


def utk(raw: Path, out: Path, rows: list, skipped: Counter) -> None:
    for part in sorted((raw / "utkface" / "data").glob("*.parquet")):
        t = pl.read_parquet(part, columns=["image", "file_name", "age"])
        for r in t.iter_rows(named=True):
            age = r["age"]
            if age is None or not 0 <= age <= 100:
                skipped["utk age"] += 1
                continue
            rid = "utk_" + re.sub(r"[^A-Za-z0-9]", "_", Path(r["file_name"]).stem)
            save(Image.open(io.BytesIO(r["image"]["bytes"])), out / "img" / f"{rid}.jpg")
            rows.append({"id": rid, "source": "utk", "age": float(age), "group": rid})


def agedb(raw: Path, out: Path, rows: list, skipped: Counter) -> None:
    base = raw / "agedb" / "train"
    for r in pl.read_csv(base / "metadata.csv").iter_rows(named=True):
        p = base / r["file_name"]
        if not p.exists():
            skipped["agedb missing"] += 1
            continue
        rid = f"agedb_{r['image_id']}"
        save(Image.open(p), out / "img" / f"{rid}.jpg")
        rows.append({"id": rid, "source": "agedb", "age": float(r["age"]), "group": f"agedb_{r['identity']}"})


def lagenda(raw: Path, out: Path, rows: list, skipped: Counter) -> None:
    base = raw / "lagenda"
    ann = pl.read_csv(base / "lagenda_annotation.csv").filter((pl.col("age") >= 0) & (pl.col("face_x0") >= 0))
    for name, g in ann.group_by("img_name"):
        p = base / name[0]
        if not p.exists():
            skipped["lagenda photo not in the copy"] += g.height
            continue
        img = Image.open(p).convert("RGB")
        W, H = img.size
        for k, r in enumerate(g.iter_rows(named=True)):
            x0, y0, x1, y1 = r["face_x0"], r["face_y0"], r["face_x1"], r["face_y1"]
            w, h = x1 - x0, y1 - y0
            if min(w, h) < 32:
                skipped["lagenda face under 32 px"] += 1
                continue
            m = 0.4
            box = (max(0, int(x0 - m * w)), max(0, int(y0 - m * h)), min(W, int(x1 + m * w)), min(H, int(y1 + m * h)))
            rid = f"lag_{Path(name[0]).stem}_{k}"
            save(img.crop(box), out / "img" / f"{rid}.jpg")
            rows.append({"id": rid, "source": "lagenda", "age": float(r["age"]), "group": f"lag_{Path(name[0]).stem}"})


def fgnet(raw: Path, out: Path, rows: list, skipped: Counter) -> None:
    with zipfile.ZipFile(raw / "fgnet" / "jpg.zip") as z:
        for n in z.namelist():
            m = re.match(r"(?:.*/)?(\d{3})A(\d{2})[a-zA-Z]?\.jpe?g$", n, re.IGNORECASE)
            if not m:
                if not n.endswith("/"):
                    skipped["fgnet name not person-age"] += 1
                continue
            rid = f"fgnet_{Path(n).stem}"
            save(Image.open(io.BytesIO(z.read(n))), out / "img" / f"{rid}.jpg")
            rows.append({"id": rid, "source": "fgnet", "age": float(int(m.group(2))), "group": f"fgnet_{m.group(1)}"})


def imdbwiki(raw: Path, out: Path, rows: list, skipped: Counter, per_year: int = 2500, seed: int = 7) -> None:
    """IMDB-WIKI's face crops (Hub copy systemk-ai/imdb-wiki, config `face`): ages from birth date and photo year, so
    noisy. Kept: one face found (no second face score), face score at least 3, age 1 to 100; then at most `per_year`
    faces per year of age, so the many 25-to-40-year-olds do not swamp the rest. Held out by person name."""
    import numpy as np
    parts = sorted((raw / "imdb-wiki" / "face").glob("*.parquet"))
    cols = ["full_path", "name", "age", "face_score", "second_face_score", "face_image"]
    t = pl.concat([pl.read_parquet(p, columns=cols[:-1]).with_columns(pl.lit(str(p)).alias("part"),
                                                                      pl.int_range(pl.len()).alias("row"))
                   for p in parts])
    n0 = t.height
    t = t.filter(pl.col("second_face_score").is_null() & (pl.col("face_score") >= 3) & pl.col("age").is_between(1, 100))
    skipped["imdb-wiki second face, low face score or age out of range"] += n0 - t.height
    rng = np.random.default_rng(seed)
    t = t.with_columns(pl.Series("r", rng.random(t.height))).sort("r")
    keep = t.with_columns(pl.col("r").rank().over("age").alias("k")).filter(pl.col("k") <= per_year)
    skipped["imdb-wiki over the per-year cap"] += t.height - keep.height
    for part, g in keep.group_by("part"):
        rows_wanted = set(g["row"].to_list())
        imgs = pl.read_parquet(part[0], columns=["face_image"]).with_row_index("row").filter(pl.col("row").is_in(rows_wanted))
        by_row = dict(zip(imgs["row"].to_list(), imgs["face_image"].to_list()))
        for r in g.iter_rows(named=True):
            im = by_row.get(r["row"])
            if not im or not im.get("bytes"):
                skipped["imdb-wiki image missing"] += 1
                continue
            rid = "imdb_" + hashlib.sha1(r["full_path"].encode()).hexdigest()[:16]
            save(Image.open(io.BytesIO(im["bytes"])), out / "img" / f"{rid}.jpg")
            rows.append({"id": rid, "source": "imdbwiki", "age": float(r["age"]), "group": f"imdb_{r['name']}"})


def capped(cands: list, per_year: int, seed: int = 7) -> list:
    """At most per_year candidates (dicts with an `age`) per whole year of age, a seeded random choice."""
    import random
    rng = random.Random(seed)
    by_age: dict = {}
    for c in cands:
        by_age.setdefault(int(c["age"]), []).append(c)
    out = []
    for age in sorted(by_age):
        g = by_age[age]
        rng.shuffle(g)
        out += g[:per_year]
    return out


def b3fd(raw: Path, out: Path, rows: list, skipped: Counter, per_year: int = 4000) -> None:
    base = raw / "b3fd"
    meta = pl.read_csv(base / "B3FD_metadata" / "B3FD_age.csv", separator=" ", has_header=False,
                       new_columns=["path", "age"])
    cands = [{"path": p, "age": float(a)} for p, a in meta.iter_rows() if 1 <= a <= 100]
    skipped["b3fd age out of range"] += meta.height - len(cands)
    keep = capped(cands, per_year)
    skipped["b3fd over the per-year cap"] += len(cands) - len(keep)
    for c in keep:
        p = base / "B3FD" / c["path"]
        if not p.exists():
            skipped["b3fd missing"] += 1
            continue
        rid = "b3fd_" + hashlib.sha1(c["path"].encode()).hexdigest()[:16]
        save(Image.open(p), out / "img" / f"{rid}.jpg")
        rows.append({"id": rid, "source": "b3fd", "age": c["age"], "group": "b3fd_" + c["path"].split("/")[0]})


def afad(raw: Path, out: Path, rows: list, skipped: Counter, per_year: int = 3000, min_side: int = 80,
         ages: tuple | None = None) -> None:
    """ages: read only these age folders (a test's shortcut; every face's header is opened for its size)."""
    base = raw / "afad" / "AFAD-Full"
    cands = []
    paths = base.glob("*/*/*.jpg") if ages is None else [p for a in ages for p in base.glob(f"{a}/*/*.jpg")]
    for p in paths:
        age = p.parent.parent.name
        if not age.isdigit() or p.parent.name not in ("111", "112"):
            skipped["afad path not age/gender/file"] += 1
            continue
        with Image.open(p) as im:  # reads the header only
            if min(im.size) < min_side:
                skipped["afad face under 80 px"] += 1
                continue
        cands.append({"path": p, "age": float(age)})
    cands.sort(key=lambda c: str(c["path"]))
    keep = capped(cands, per_year)  # after the size filter, so every year keeps its full quota
    skipped["afad over the per-year cap"] += len(cands) - len(keep)
    for c in keep:
        img = Image.open(c["path"])
        rel = str(c["path"].relative_to(base))
        rid = "afad_" + hashlib.sha1(rel.encode()).hexdigest()[:16]
        save(img, out / "img" / f"{rid}.jpg")
        rows.append({"id": rid, "source": "afad", "age": c["age"], "group": "afad_" + c["path"].stem.split("-")[0]})


def appa_train(raw: Path, out: Path, rows: list, skipped: Counter) -> None:
    """APPA-REAL's train split only (its face crops, real age). Its valid split stays out, to choose the crop and to
    check; its test split is the never-seen test. Held out by photo."""
    base = raw / "appa-real" / "appa-real-release"
    for r in pl.read_csv(base / "gt_avg_train.csv").iter_rows(named=True):
        p = base / "train" / f"{r['file_name']}_face.jpg"
        if not p.exists():
            skipped["appa train crop missing"] += 1
            continue
        rid = "appa_" + Path(r["file_name"]).stem
        save(Image.open(p), out / "img" / f"{rid}.jpg")
        rows.append({"id": rid, "source": "appa_train", "age": float(r["real_age"]), "group": rid})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sets", default="utk,agedb,lagenda,fgnet")
    a = ap.parse_args()
    (a.out / "img").mkdir(parents=True, exist_ok=False)
    rows, skipped = [], Counter()
    sets = a.sets.split(",")
    if {"imdbwiki", "b3fd"} <= set(sets):
        raise SystemExit("imdbwiki and b3fd hold the same photos (B3FD re-cleans IMDB-WIKI): choose one")
    for s in sets:
        n0 = len(rows)
        {"utk": utk, "agedb": agedb, "lagenda": lagenda, "fgnet": fgnet, "imdbwiki": imdbwiki, "appa_train": appa_train,
         "b3fd": b3fd, "afad": afad}[s](a.raw, a.out, rows, skipped)
        print(f"{s}: {len(rows) - n0} faces", file=sys.stderr)
    d = pl.DataFrame(rows).with_columns(
        pl.col("group").map_elements(lambda g: "held" if held(g) else "train", return_dtype=pl.String).alias("split"))
    d.sort("id").write_csv(a.out / "labels.csv")
    print(d.group_by("source", "split").agg(pl.len(), pl.col("age").mean().round(1)).sort("source", "split"))
    if skipped:
        print("skipped:", dict(sorted(skipped.items())), file=sys.stderr)


if __name__ == "__main__":
    main()
