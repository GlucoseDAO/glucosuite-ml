# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy>=1.26,<2", "pillow", "imagehash==4.3.1", "torch==2.2.2", "facenet-pytorch==2.6.0", "polars>=1.0"]
# ///
"""Which face-age training photos show the same picture, or the same person, as APPA-REAL's valid and test faces.

    uv run --script scripts/faceage_overlap.py --train TRAIN_DIR --appa APPA_RELEASE --out OUT_DIR [--workers 8]

TRAIN_DIR is a prepared set (`faceage_prepare.py`: `img/<id>.jpg`, `labels.csv` with id, source, age, group, split);
APPA_RELEASE is APPA-REAL's `appa-real-release/` (its `valid/` and `test/` `*_face.jpg` crops). Every training photo is
compared with every one of those 3,478 faces in two ways:

- **Same picture:** perceptual hash (pHash, 64 bits) within `--phash-max` bits (default 6), which survives resizing
  and recompression.
- **Same person:** a face embedding (facenet-pytorch's InceptionResnetV1 trained on VGGFace2, MIT; the centre 80 % of
  each crop, 160 px) and the cosine similarity of the nearest APPA face. The threshold is not guessed: among the training
  set's AgeDB photos, whose `group` is the person, it is the similarity that the nearest of as many *different*
  people as there are APPA faces reaches for only 1 face in 1,000 (`--false-match`, default 0.001); the share of
  same-person AgeDB pairs above it is reported beside.
  A pair at cosine 0.92 or more counts as the same picture too (a copy cropped differently).

Written to OUT_DIR (new): `overlap.csv` (every training photo matched either way: id, source, nearest APPA file and
split, pHash bits, cosine, kind), `drop_same_picture.txt` and `drop_same_person.txt` (training ids, one per line; the
second includes the first), `summary.json` (counts by source and split, the threshold and its calibration), `embeddings.npz` (the
embeddings and pHashes of both sets, to recalibrate without reading the photos again).
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SAME_PICTURE_COSINE = 0.92


def phash_bits(path: Path) -> np.ndarray:
    """The 64-bit pHash of an image as a bool array."""
    import imagehash
    from PIL import Image
    return imagehash.phash(Image.open(path).convert("L")).hash.flatten().astype(bool)


def nearest_phash(train: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each training hash [N, 64], the index of the nearest reference hash [M, 64] and the bits apart."""
    if len(ref) == 0:
        raise ValueError("no reference hashes")
    t, r = train.astype(np.uint8), ref.astype(np.uint8)
    out_i, out_d = np.empty(len(t), np.int64), np.empty(len(t), np.int64)
    for a in range(0, len(t), 4096):
        d = (t[a:a + 4096, None, :] != r[None, :, :]).sum(axis=2)
        out_i[a:a + 4096], out_d[a:a + 4096] = d.argmin(axis=1), d.min(axis=1)
    return out_i, out_d


def nearest_cosine(train: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each training embedding [N, D] (unit length), the index of the most similar reference and the cosine."""
    if len(ref) == 0:
        raise ValueError("no reference embeddings")
    out_i, out_c = np.empty(len(train), np.int64), np.empty(len(train), np.float32)
    for a in range(0, len(train), 8192):
        s = train[a:a + 8192] @ ref.T
        out_i[a:a + 8192], out_c[a:a + 8192] = s.argmax(axis=1), s.max(axis=1)
    return out_i, out_c


def calibrate(emb: np.ndarray, person: np.ndarray, false_match: float, refs: int, seed: int = 7) -> dict:
    """The cosine that the nearest of `refs` different people reaches for only `false_match` of faces, and the share of
    same-person pairs above it.

    Each training face is matched against all `refs` reference faces and the nearest is kept, so the threshold must
    hold for the nearest of `refs` strangers, not for one pair: a per-pair rate of 1 in 1,000 against 3,478 references
    flags nearly every face (job 6825876 flagged 40 %). For each face, `refs` faces are drawn at random from the
    others and those of the same person are masked out. Refuses when there are too few people, faces or same-person
    pairs to say."""
    rng = np.random.default_rng(seed)
    people = np.unique(person)
    if len(people) < 20:
        raise ValueError(f"only {len(people)} people to calibrate on")
    if len(emb) * false_match < 5:
        raise ValueError(f"only {len(emb)} faces: too few to place a threshold at {false_match} of faces")
    nearest = np.empty(len(emb), np.float32)
    for a in range(0, len(emb), 256):
        pool = rng.integers(0, len(emb), refs)
        sims = emb[a:a + 256] @ emb[pool].T
        sims[person[a:a + 256, None] == person[None, pool]] = -np.inf
        nearest[a:a + 256] = sims.max(axis=1)
    by = {}
    for i, p in enumerate(person):
        by.setdefault(p, []).append(i)
    same = [np.dot(emb[g[i]], emb[g[j]]) for g in by.values() if len(g) > 1
            for i, j in zip(rng.integers(0, len(g), 20), rng.integers(0, len(g), 20)) if i != j]
    if len(same) < 100:
        raise ValueError(f"only {len(same)} same-person pairs to calibrate on")
    thr = float(np.quantile(nearest, 1 - false_match))
    return {"threshold": thr, "false_match_per_face": false_match, "references": refs, "faces": len(emb),
            "same_pairs": len(same), "same_person_above": float(np.mean(np.array(same) >= thr))}


def face_crop(im) -> np.ndarray:
    """A pre-cropped face as facenet takes it: the centre 80 %, 160 px, uint8 [160, 160, 3]."""
    from PIL import Image
    im = im.convert("RGB")
    w, h = im.size
    m = 0.1
    return np.asarray(im.crop((int(w * m), int(h * m), int(w * (1 - m)), int(h * (1 - m)))).resize((160, 160), Image.BILINEAR))


def read_faces(paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    """(pHash bits [N, 64], face crops [N, 160, 160, 3]), each file read once. Run in the worker pool: reading many
    small files from the shared disk one at a time was what made the embedding slow (job 6825876, 17 faces a second)."""
    import imagehash
    from PIL import Image
    bits, crops = [], []
    for p in paths:
        with Image.open(p) as im:
            im.load()
            bits.append(imagehash.phash(im.convert("L")).hash.flatten().astype(bool))
            crops.append(face_crop(im))
    return np.array(bits).reshape(-1, 64), np.array(crops, np.uint8).reshape(-1, 160, 160, 3)


def facenet():
    from facenet_pytorch import InceptionResnetV1
    return InceptionResnetV1(pretrained="vggface2").eval()


def embed_crops(net, crops: np.ndarray, batch: int = 64) -> np.ndarray:
    """Unit-length embeddings of face crops [N, 160, 160, 3], facenet's (x - 127.5) / 128."""
    import torch
    out = []
    with torch.inference_mode():
        for a in range(0, len(crops), batch):
            x = (crops[a:a + batch].astype(np.float32) - 127.5) / 128.0
            e = net(torch.from_numpy(x).permute(0, 3, 1, 2)).numpy()
            out.append(e / np.linalg.norm(e, axis=1, keepdims=True))
    return np.concatenate(out) if out else np.zeros((0, 512), np.float32)


def chunks(xs: list, n: int) -> list[list]:
    k = max(1, -(-len(xs) // n))
    return [xs[i:i + k] for i in range(0, len(xs), k)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--appa", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--phash-max", type=int, default=6)
    ap.add_argument("--false-match", type=float, default=0.001)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    import polars as pl
    labels = pl.read_csv(a.train / "labels.csv")
    paths = [a.train / "img" / f"{i}.jpg" for i in labels["id"]]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} training photos missing, e.g. {missing[0]}")
    ref = [(s, p) for s in ("valid", "test") for p in sorted((a.appa / s).glob("*_face.jpg"))]
    if len(ref) < 3000:
        raise SystemExit(f"only {len(ref)} APPA-REAL valid and test crops under {a.appa}")
    a.out.mkdir(parents=True, exist_ok=False)
    import torch
    torch.set_num_threads(a.workers)
    net = facenet()
    th, te = [], []
    with ProcessPoolExecutor(a.workers) as pool:
        for k, (bits, crops) in enumerate(pool.map(read_faces, [paths[i:i + 256] for i in range(0, len(paths), 256)])):
            th.append(bits)
            te.append(embed_crops(net, crops))
            if k % 40 == 0:
                print(f"{min((k + 1) * 256, len(paths))}/{len(paths)} faces read and embedded", flush=True)
    th, te = np.concatenate(th), np.concatenate(te)
    rh, rc = read_faces([p for _, p in ref])
    re_ = embed_crops(net, rc)
    hi, hd = nearest_phash(th, rh)
    ci, cc = nearest_cosine(te, re_)
    agedb = (labels["source"] == "agedb").to_numpy()
    np.savez_compressed(a.out / "embeddings.npz", train=te, appa=re_, train_phash=th, appa_phash=rh)
    cal = calibrate(te[agedb], labels["group"].to_numpy()[agedb], a.false_match, len(re_))
    thr = cal["threshold"]
    picture = (hd <= a.phash_max) | (cc >= SAME_PICTURE_COSINE)
    person = picture | (cc >= thr)
    src, ids = labels["source"].to_list(), labels["id"].to_list()
    with (a.out / "overlap.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "appa_file", "appa_split", "phash_bits", "cosine", "kind"])
        for k in np.flatnonzero(person):
            j = hi[k] if hd[k] <= a.phash_max else ci[k]
            w.writerow([ids[k], src[k], ref[j][1].name, ref[j][0], int(hd[k]), f"{cc[k]:.3f}",
                        "same picture" if picture[k] else "same person"])
    (a.out / "drop_same_picture.txt").write_text("".join(f"{ids[k]}\n" for k in np.flatnonzero(picture)))
    (a.out / "drop_same_person.txt").write_text("".join(f"{ids[k]}\n" for k in np.flatnonzero(person)))
    by = {}
    for k in range(len(ids)):
        d = by.setdefault(src[k], {"photos": 0, "same_picture": 0, "same_person": 0})
        d["photos"] += 1
        d["same_picture"] += int(picture[k])
        d["same_person"] += int(person[k])
    summary = {"train": str(a.train), "appa_faces": {"valid": sum(s == "valid" for s, _ in ref),
                                                     "test": sum(s == "test" for s, _ in ref)},
               "phash_max_bits": a.phash_max, "same_picture_cosine": SAME_PICTURE_COSINE, "calibration": cal,
               "by_source": by, "same_picture": int(picture.sum()), "same_person": int(person.sum())}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
