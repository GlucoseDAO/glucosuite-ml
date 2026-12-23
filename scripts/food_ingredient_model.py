# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.5", "torchvision", "transformers>=4.57", "pillow", "numpy>=2.0", "pyarrow>=15",
#                 "scikit-learn>=1.5"]
# ///
"""Which ingredients are in a food photo, and which of them a photo usually cannot show (oil, butter, sauce, sugar).

    uv run --script scripts/food_ingredient_model.py embed --food FOOD_DIR --out EMB_DIR [--model ID]
    uv run --script scripts/food_ingredient_model.py train --emb EMB_DIR --out RUN_DIR
    uv run --script scripts/food_ingredient_model.py score --emb EMB_DIR --run RUN_DIR

One vocabulary for every set: Nutrition5k's ingredient names, plus a few more, and each set's own labels mapped onto
it by the data file `food_ingredient_vocab.toml` beside this script (a dish maps to its usual parts; a drink maps to
nothing). Whether a name is usually hidden is `food_hidden_ingredients.KIND`, the same list the Nutrition5k hidden
labels were made with.

Photos, under FOOD_DIR (the data area's `food/`):

| Set | Role | Labels |
|---|---|---|
| FoodSeg103 (`foodseg103/data/*.parquet`) | train; its validation split, own test | `classes_on_image`, by `id2label.json` |
| Food Recognition 2022 (`food-recognition-2022/data/*.parquet`) | train; its validation split, own test | `name_label`, split at `;` |
| Nutrition5k (`nutrition5k/img/<dish>/rgb.png`) | train (`finetune/train.jsonl`); its 60 test dishes (`estimates.csv`), own test | `nutrition5k/hidden-v1/hidden_labels.csv` |
| ACETADA (`acetada/.../ACETADA-HF-dataset.csv`, before photos) | never trained on: the test that decides | item names of items served (`_before_portion_g` > 0) |

`embed` runs a frozen encoder once over every photo (DINOv2 or DINOv3 through transformers: the class token and the
mean of the patch tokens after any register tokens, side by side; short side 256, centre 224) and writes
`embeddings.npy`, `index.csv` (row, set, id) and `manifest.json`.

`train` fits a small head (one hidden layer) on the training rows with a binary cross-entropy per name, and keeps
the epoch with the lowest loss on a held-back tenth of the training photos (seed 7). A name counts
for a photo only where that photo's set can name it at all (a name no label of FoodSeg103 maps to is unknown, not
absent, on a FoodSeg103 photo). Writes `head.pt`, `vocab.json` (names and which are hidden), `history.json`.

`score` reports, on each own test and on ACETADA, the mean average precision over names seen at least five times in
that test, against the same for the guess (each name's share of the training photos, the same for every photo); and
on ACETADA, how well the summed chance of any hidden name tells meals with a sauce, fat or sweetener item from meals
without (area under the ROC curve; 0.5 is chance). Writes `scores.json` and `acetada_predictions.csv`.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import tomllib
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from food_hidden_ingredients import KIND  # noqa: E402

VOCAB_FILE = Path(__file__).with_name("food_ingredient_vocab.toml")
ACETADA_CSV = "acetada/ACETADA-release/ACETADA-release/ACETADA-HF-dataset.csv"
ACETADA_ITEMS = 15
MIN_TEST_COUNT = 5
# Sets whose ids name the image itself, the same across splits. FoodSeg103's id is a row number within each split,
# so its train and test ids repeat without being the same photo (near-copies between its splits: about 2 %).
SHARED_IMAGE_IDS = {"fr2022"}
NOT_FOOD = {"", "deprecated", "plate only"}  # Nutrition5k entries that name no ingredient
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


# ---------------------------------------------------------------- vocabulary

def load_vocab(path: Path = VOCAB_FILE, n5k_names: set[str] | None = None) -> tuple[list[str], dict[str, dict]]:
    """The sorted canonical names and the per-source label maps. Refuses a map value that is not a canonical name."""
    data = tomllib.loads(path.read_text())
    canon = set(data.get("extra", {}).get("names", [])) | set(data.get("n5k", {}).get("names", []))
    if n5k_names is not None:
        canon |= n5k_names
    maps = {k: v for k, v in data.items() if k not in ("extra", "n5k")}
    bad = sorted({f"{src}:{label}->{name}" for src, m in maps.items() for label, names in m.items()
                  for name in names if name not in canon})
    if bad:
        raise SystemExit(f"{path.name}: {len(bad)} mapped names are not canonical, e.g. {bad[:5]}")
    return sorted(canon), maps


def map_labels(labels: list[str], mapping: dict[str, list[str]], unmapped: Counter) -> set[str]:
    out: set[str] = set()
    for label in labels:
        if label not in mapping:
            unmapped[label] += 1
            continue
        out.update(mapping[label])
    return out


def coverage(mapping: dict[str, list[str]]) -> set[str]:
    """Names a set can say anything about: the names any of its labels map to."""
    return {n for names in mapping.values() for n in names}


# ---------------------------------------------------------------- photos and labels

def n5k_rows(food: Path) -> list[dict]:
    """Nutrition5k dishes with a photo and an ingredient list: train (finetune/train.jsonl) and test (estimates.csv)."""
    parts: dict[str, set[str]] = {}
    with open(food / "nutrition5k/hidden-v1/hidden_labels.csv", newline="") as f:
        for r in csv.DictReader(f):
            if float(r["grams"]) > 0 and r["ingredient"] not in NOT_FOOD:
                parts.setdefault(r["dish"], set()).add(r["ingredient"])
    train = [json.loads(line)["dish"] for line in open(food / "nutrition5k/finetune/train.jsonl")]
    with open(food / "nutrition5k/estimates.csv", newline="") as f:
        test = sorted({r["dish"] for r in csv.DictReader(f)})
    if set(train) & set(test):
        raise SystemExit("nutrition5k: a test dish is in train.jsonl")
    rows = []
    for split, dishes in (("n5k_train", train), ("n5k_test", test)):
        for d in dishes:
            photo = food / "nutrition5k/img" / d / "rgb.png"
            if d in parts and photo.is_file():
                rows.append({"set": split, "id": d, "path": photo, "labels": sorted(parts[d])})
    return rows


def parquet_rows(food: Path, name: str) -> list[dict]:
    """FoodSeg103 or Food Recognition 2022 photos, kept as bytes, with their own labels."""
    import pyarrow.parquet as pq
    folder = food / ("foodseg103" if name == "foodseg103" else "food-recognition-2022") / "data"
    id2label = json.loads((food / "foodseg103/id2label.json").read_text()) if name == "foodseg103" else None
    rows = []
    for path in sorted(folder.glob("*.parquet")):
        split = "train" if path.name.startswith("train") else "test" if path.name.startswith("validation") else None
        if split is None:
            continue  # Food Recognition 2022's own test split has no labels on the Hub copy
        cols = ["image", "classes_on_image", "id"] if id2label else ["image", "image_id", "name_label"]
        for r in pq.read_table(path, columns=cols).to_pylist():
            if id2label:
                labels = [id2label[str(c)] for c in r["classes_on_image"] if id2label[str(c)] != "background"]
                rid = r["id"]
            else:
                labels = [x.strip() for x in (r["name_label"] or "").split(";") if x.strip()]
                rid = r["image_id"]
            rows.append({"set": f"{name}_{split}", "id": f"{path.stem}/{rid}", "bytes": r["image"]["bytes"],
                         "labels": labels})
    return rows


def acetada_rows(food: Path) -> tuple[list[dict], Counter]:
    """ACETADA meals with a before photo; labels are the names of the items served."""
    path = food / ACETADA_CSV
    rows, dropped = [], Counter()
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            photo = path.parent / str(r["before_filepath"])
            if not photo.is_file():
                dropped["before photo missing"] += 1
                continue
            names = []
            for i in range(1, ACETADA_ITEMS + 1):
                name = (r.get(f"food_item_{i}_name") or "").strip().lower()
                served = r.get(f"food_item_{i}_before_portion_g") or ""
                if name and served and float(served) > 0:
                    names.append(name)
            if not names:
                dropped["no item served"] += 1
                continue
            rows.append({"set": "acetada_test", "id": f"{r['participant_id']}/{photo.stem}", "path": photo,
                         "labels": names})
    # Two pairs of meals in the release share one before photo with different plates; nothing says which row is
    # right, so all four go (as score_food_onnx_unseen.py does, 23f1f2a).
    shared = {p for p, n in Counter(str(x["path"]) for x in rows).items() if n > 1}
    if shared:
        dropped["two meals share one before photo"] += sum(str(x["path"]) in shared for x in rows)
        rows = [x for x in rows if str(x["path"]) not in shared]
    return rows, dropped


def source(set_name: str) -> str:
    return set_name.rsplit("_", 1)[0]


def all_rows(food: Path) -> tuple[list[dict], dict[str, int]]:
    rows = n5k_rows(food) + parquet_rows(food, "foodseg103") + parquet_rows(food, "fr2022")
    ace, dropped = acetada_rows(food)
    return rows + ace, {f"acetada meals dropped: {k}": v for k, v in sorted(dropped.items())}


def targets(rows: list[dict], names: list[str], maps: dict[str, dict]) -> tuple[np.ndarray, np.ndarray, Counter]:
    """Multi-hot labels and a mask of the names each photo's set can speak to. Nutrition5k labels are canonical."""
    index = {n: i for i, n in enumerate(names)}
    y = np.zeros((len(rows), len(names)), np.float32)
    mask = np.zeros_like(y)
    unmapped: Counter = Counter()
    cover = {src: np.isin(names, sorted(coverage(m))) for src, m in maps.items()}
    cover["n5k"] = np.ones(len(names), bool)
    for i, r in enumerate(rows):
        src = source(r["set"])
        got = set(r["labels"]) if src == "n5k" else map_labels(r["labels"], maps[src], unmapped)
        for n in got:
            if n not in index:
                unmapped[f"n5k:{n}"] += 1
                continue
            y[i, index[n]] = 1
        mask[i] = cover[src]
    return y, mask, unmapped


# ---------------------------------------------------------------- embed

def embed(args) -> None:
    import torch
    from PIL import Image
    from torchvision import transforms
    from transformers import AutoModel

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    rows, notes = all_rows(Path(args.food))
    prep = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(224),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(args.model, dtype=torch.float16 if device == "cuda" else torch.float32)
    model.eval().to(device)
    first_patch = 1 + getattr(model.config, "num_register_tokens", 0)
    feats = []
    with torch.no_grad():
        for start in range(0, len(rows), args.batch):
            batch = rows[start:start + args.batch]
            ims = [Image.open(io.BytesIO(r["bytes"]) if "bytes" in r else r["path"]).convert("RGB") for r in batch]
            x = torch.stack([prep(im) for im in ims]).to(device, model.dtype)
            h = model(pixel_values=x).last_hidden_state.float()
            feats.append(torch.cat([h[:, 0], h[:, first_patch:].mean(1)], 1).cpu().numpy())
            if start // args.batch % 200 == 0:
                print(f"{start + len(batch)}/{len(rows)}", flush=True)
    np.save(out / "embeddings.npy", np.concatenate(feats).astype(np.float32))
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "set", "id", "labels"])
        for i, r in enumerate(rows):
            w.writerow([i, r["set"], r["id"], "|".join(r["labels"])])
    counts = Counter(r["set"] for r in rows)
    (out / "manifest.json").write_text(json.dumps(
        {"model": args.model, "device": device, "pooling": "class token + patch mean (registers left out)",
         "counts": dict(sorted(counts.items())), **notes}, indent=1))
    print(json.dumps(dict(sorted(counts.items())) | notes))


def read_emb(emb: Path) -> tuple[list[dict], np.ndarray]:
    """The photos and their embeddings, cleaned as they are read, so an index written before a rule reads the same as
    one written after:

    - Nutrition5k entries that name no ingredient are dropped from the labels, and a dish left with none is dropped;
    - a photo listed more than once in one set is dropped every time (two ACETADA meals that share a photo);
    - a Food Recognition 2022 training photo whose image id is also one of its test photos' is dropped (the Hub copy of Food
      Recognition 2022 holds every one of its validation photos in its training split too). The count is printed.
    """
    with open(emb / "index.csv", newline="") as f:
        table = list(csv.DictReader(f))
    test_ids = {(source(r["set"]), r["id"].rsplit("/", 1)[-1]) for r in table if r["set"].endswith("_test")}
    repeated = {k for k, n in Counter((r["set"], r["id"]) for r in table).items() if n > 1}
    rows, keep, dropped = [], [], Counter()
    for r in table:
        labels = r["labels"].split("|") if r["labels"] else []
        src = source(r["set"])
        if src == "n5k":
            labels = [lab for lab in labels if lab not in NOT_FOOD]
            if not labels:
                dropped["n5k dish with no ingredient"] += 1
                continue
        if (r["set"], r["id"]) in repeated:
            dropped[f"{r['set']} photo listed more than once"] += 1
            continue
        if src in SHARED_IMAGE_IDS and r["set"].endswith("_train") and (src, r["id"].rsplit("/", 1)[-1]) in test_ids:
            dropped[f"{src} training photo that is also a test photo"] += 1
            continue
        rows.append({"set": r["set"], "id": r["id"], "labels": labels})
        keep.append(int(r["row"]))
    for reason, n in sorted(dropped.items()):
        print(f"dropped {n}: {reason}", file=sys.stderr)
    return rows, np.load(emb / "embeddings.npy")[np.array(keep, dtype=int)]


# ---------------------------------------------------------------- head

def make_head(dim: int, n: int):
    import torch.nn as nn
    return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1024), nn.GELU(), nn.Dropout(0.2), nn.Linear(1024, n))


def train(args) -> None:
    import torch
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    emb = Path(args.emb)
    rows, x_all = read_emb(emb)
    n5k = {lab for r in rows if source(r["set"]) == "n5k" for lab in r["labels"]}
    names, maps = load_vocab(Path(args.vocab), n5k)
    y, mask, unmapped = targets(rows, names, maps)
    train_idx = np.array([i for i, r in enumerate(rows) if r["set"].endswith("_train")])
    rng = np.random.default_rng(7)
    rng.shuffle(train_idx)
    n_val = len(train_idx) // 10
    val_idx, fit_idx = train_idx[:n_val], train_idx[n_val:]
    torch.manual_seed(7)
    head = make_head(x_all.shape[1], len(names))
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.05)
    X, Y, M = (torch.from_numpy(a) for a in (x_all, y, mask))
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none")

    def loss_on(idx, train_mode):
        head.train(train_mode)
        logits = head(X[idx])
        m = M[idx]
        return (loss_fn(logits, Y[idx]) * m).sum() / m.sum()

    history, best = [], (math.inf, None)
    for epoch in range(args.epochs):
        perm = torch.from_numpy(rng.permutation(fit_idx))
        for b in range(0, len(perm), args.batch):
            opt.zero_grad()
            loss = loss_on(perm[b:b + args.batch], True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            val = float(loss_on(torch.from_numpy(val_idx), False))
        history.append({"epoch": epoch + 1, "train_last": float(loss.detach()), "val": val})
        print(history[-1], flush=True)
        if val < best[0]:
            best = (val, {k: v.clone() for k, v in head.state_dict().items()})
    torch.save(best[1], out / "head.pt")  # the epoch with the lowest loss on the held-back tenth of training photos
    prior = (y[train_idx] * mask[train_idx]).sum(0) / np.maximum(mask[train_idx].sum(0), 1)
    (out / "vocab.json").write_text(json.dumps(
        {"names": names, "hidden": {n: KIND[n] for n in names if n in KIND}, "prior": prior.round(6).tolist(),
         "dim": int(x_all.shape[1]), "emb": str(emb), "vocab_file": str(Path(args.vocab).name)}, indent=1))
    (out / "history.json").write_text(json.dumps(
        {"history": history, "kept_epoch": min(history, key=lambda h: h["val"])["epoch"], "train_rows": int(len(fit_idx)), "val_rows": int(len(val_idx)),
         "unmapped_labels": dict(unmapped.most_common())}, indent=1))
    if unmapped:
        print(f"labels with no entry in the vocabulary file: {len(unmapped)} kinds, "
              f"{sum(unmapped.values())} times; listed in history.json", file=sys.stderr)


# ---------------------------------------------------------------- score

def mean_ap(y: np.ndarray, p: np.ndarray, mask: np.ndarray, min_count: int) -> tuple[float, int]:
    """Mean over names with at least min_count positives (among photos whose set covers the name) of the AP."""
    from sklearn.metrics import average_precision_score
    aps = []
    for j in range(y.shape[1]):
        keep = mask[:, j] > 0
        if y[keep, j].sum() >= min_count and y[keep, j].sum() < keep.sum():
            aps.append(average_precision_score(y[keep, j], p[keep, j]))
    return (float(np.mean(aps)) if aps else math.nan), len(aps)


def hidden_score(p: np.ndarray, hidden_cols: np.ndarray) -> np.ndarray:
    """Chance that at least one hidden name is present, the names taken as independent."""
    return 1 - np.prod(1 - p[:, hidden_cols], axis=1)


def score(args) -> None:
    import torch
    from sklearn.metrics import roc_auc_score
    run, emb = Path(args.run), Path(args.emb)
    meta = json.loads((run / "vocab.json").read_text())
    names = meta["names"]
    _, maps = load_vocab(Path(args.vocab), set(names))
    rows, x_all = read_emb(emb)
    y, mask, unmapped = targets(rows, names, maps)
    head = make_head(meta["dim"], len(names))
    head.load_state_dict(torch.load(run / "head.pt", weights_only=True))
    head.eval()
    with torch.no_grad():
        p = torch.sigmoid(head(torch.from_numpy(x_all))).numpy()
    prior = np.array(meta["prior"], np.float32)
    hidden_cols = np.array([n in meta["hidden"] for n in names])
    result = {"min_count": MIN_TEST_COUNT}
    for test in sorted({r["set"] for r in rows if r["set"].endswith("_test")}):
        idx = np.array([i for i, r in enumerate(rows) if r["set"] == test])
        model_map, n_names = mean_ap(y[idx], p[idx], mask[idx], MIN_TEST_COUNT)
        guess_map, _ = mean_ap(y[idx], np.broadcast_to(prior, p[idx].shape), mask[idx], MIN_TEST_COUNT)
        entry = {"photos": int(len(idx)), "names_scored": n_names, "map": model_map, "guess_map": guess_map}
        truth = y[idx][:, hidden_cols].max(1)
        if 0 < truth.sum() < len(truth):
            entry["hidden_auroc"] = float(roc_auc_score(truth, hidden_score(p[idx], hidden_cols)))
            entry["hidden_meals"] = int(truth.sum())
        result[test] = entry
    acetada = [i for i, r in enumerate(rows) if r["set"] == "acetada_test"]
    with open(run / "acetada_predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "true_names", "top5", "hidden_chance", "hidden_true"])
        for i in acetada:
            top = np.argsort(-p[i])[:5]
            w.writerow([rows[i]["id"], "|".join(n for n, v in zip(names, y[i]) if v),
                        "|".join(f"{names[j]}:{p[i, j]:.2f}" for j in top),
                        f"{hidden_score(p[i:i + 1], hidden_cols)[0]:.3f}", int(y[i][hidden_cols].max())])
    result["unmapped_test_labels"] = dict(unmapped.most_common(30))
    (run / "scores.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "unmapped_test_labels"}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--food", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--model", default="facebook/dinov2-base")
    e.add_argument("--batch", type=int, default=32)
    t = sub.add_parser("train")
    t.add_argument("--emb", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--vocab", default=str(VOCAB_FILE))
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--batch", type=int, default=256)
    s = sub.add_parser("score")
    s.add_argument("--emb", required=True)
    s.add_argument("--run", required=True)
    s.add_argument("--vocab", default=str(VOCAB_FILE))
    args = parser.parse_args()
    {"embed": embed, "train": train, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
