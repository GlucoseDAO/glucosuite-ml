# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.5", "torchvision", "transformers>=4.57", "timm>=1.0.20", "einops", "open-clip-torch", "pillow", "polars>=1.20", "fastexcel", "numpy>=2.0", "sentencepiece", "protobuf"]
# ///
"""Frozen image-encoder embeddings of the food photos, training sets and the three tests, for trained heads (RM13).

    uv run --script scripts/food_encoder_embed.py --food FOOD_DIR --out OUT_DIR --model facebook/dinov2-base

FOOD_DIR is the food data folder: `nutrition5k/` (its `finetune/train.jsonl`, `train_nv.jsonl`, `train_fpb.jsonl`
name the training photos relative to it, none of them a test dish) and the three tests, `nutrition5k/`,
`nutritionverse-real/test60/` and `fpb/test60/`, each with `estimates.csv` naming its 60 dishes and the photo at
`img/<dish>/rgb.png`. With --omnifood, OmniFood8K (`omnifood8k/0-OminiFood8k/`, CC BY-NC 4.0) too: 60 test dishes
drawn with seed 7 from those with a folder and a labelled row (`8k-result.xlsx`), one view each (`camera_0`), and two views of every other dish for
training (`camera_0`, `camera_3`). Every photo is passed once through the encoder in eval mode, half precision on the GPU, in
batches of 16, with the model's own processor; the embedding by family:

- DINOv2 / DINOv3: the class token and the mean of the patch tokens of the last layer, side by side;
- SigLIP / SigLIP2: the pooled image feature (`get_image_features`);
- I-JEPA and any other: the mean of the last layer's tokens (I-JEPA has no class token).

A model id starting `timm/` loads through timm with its own preprocessing (DINOv3, whose Meta copy is gated, is
published there under the same DINOv3 licence); its embedding is the class token and the mean of the patch tokens
after the model's prefix tokens (DINOv3 has four register tokens besides the class token).

TIPSv2 (Google) and C-RADIO (NVIDIA) run their repository's own code; that needs `--trust-remote-code` and
`--revision`, the commit whose `.py` files were read (the owner allowed outside code, 2026-12-10; desk #159). Both
take pixels in [0, 1] with no normalisation, square: TIPSv2 at 448 px (its card), RADIO at its preferred
resolution; the embedding is the class (TIPSv2) or summary (RADIO) token and the mean of the patch features.
`--precision float32` for a model that overflows half precision.

`--photos FILE` embeds the photos a CSV names as well (columns `set`, `id`, `path`), and `--skip-builtin` embeds
only those: that is how a set is added to a build already done, with the same model and the same settings, its
parquet then read beside the first by `food_encoder_heads.py --emb A --emb B`. A set name ending `_train` is
refused in such a list, since it would silently join the training pool.

Written to OUT_DIR (new): `embeddings.parquet` with `set` (n5k_train, nv_train, fpb_train, n5k_test, nv_test,
fpb_test), `id` (the jsonl's `dish`, or the test dish) and `emb_*`; `manifest.json` with the counts, the pooling and
the device. A photo that is missing is refused.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import polars as pl

TRAIN = {"n5k_train": "train.jsonl", "nv_train": "train_nv.jsonl", "fpb_train": "train_fpb.jsonl"}
OMNI = "omnifood8k/0-OminiFood8k"
OMNI_TRAIN_VIEWS = ("camera_0", "camera_3")
OMNI_TEST_VIEW = "camera_0"


def omni_labels(food: Path) -> dict[int, dict[str, float]]:
    """OmniFood8K's dish totals by id (`8k-result.xlsx`): mass g, kcal (its energy is kJ, / 4.184), carbs, protein, fat
    in g; rows without totals are left out."""
    sheet = pl.read_excel(food / OMNI / "8k-result.xlsx", columns=["ID", "Total Weight", "Total Energy", "Total Protein",
                                                                    "Total Fat", "Total Carbohydrates"])
    out = {}
    for i, mass, kj, protein, fat, carbs in sheet.iter_rows():
        if None not in (i, mass, kj, protein, fat, carbs):
            out[int(i)] = {"mass": float(mass), "kcal": float(kj) / 4.184, "carbs": float(carbs), "protein": float(protein),
                           "fat": float(fat)}
    return out


def omni_split(food: Path) -> tuple[list[int], list[int]]:
    """OmniFood8K's dish ids with a folder and a labelled row: 60 test dishes drawn with seed 7, the rest training."""
    import random
    root = food / OMNI
    folders = {int(p.name) for p in (root / "8036").iterdir() if p.name.isdigit()}
    ids = sorted(folders & set(omni_labels(food)))
    test = sorted(random.Random(7).sample(ids, 60))
    return [i for i in ids if i not in set(test)], test
TESTS = {"n5k_test": "nutrition5k", "nv_test": "nutritionverse-real/test60", "fpb_test": "fpb/test60"}


def listed(path: Path) -> list[tuple[str, str, Path]]:
    """(set, id, path) read from a photo list: a CSV with the columns `set`, `id` and `path`, in its own order.

    A set name ending `_train` would join the training pool, so it is refused here; a list is photos to score.
    """
    out, seen = [], set()
    rows = list(csv.DictReader(path.open()))
    missing = [c for c in ("set", "id", "path") if not rows or c not in rows[0]]
    if missing:
        raise SystemExit(f"{path} has no column {missing}")
    for r in rows:
        key = (r["set"], r["id"])
        if r["set"].endswith("_train"):
            raise SystemExit(f"{path}: set {r['set']!r} ends in _train, which would make it training data")
        if key in seen:
            raise SystemExit(f"{path}: {r['set']}/{r['id']} listed twice")
        seen.add(key)
        out.append((r["set"], r["id"], Path(r["path"])))
    return out


def photos(food: Path, omni: bool = False, listing: Path | None = None,
           builtin: bool = True) -> list[tuple[str, str, Path]]:
    """(set, id, path) of every training and test photo, in a fixed order; refuses a missing one. With omni, OmniFood8K
    too: two views of each training dish (id `<dish>/<view>`), one view of each of its 60 test dishes. With a
    listing, the photos that file names as well, or alone where builtin is false."""
    out = []
    if not builtin:
        if listing is None:
            raise SystemExit("--skip-builtin needs --photos: there would be nothing to embed")
        out = listed(listing)
        missing = [str(p) for _, _, p in out if not p.is_file()]
        if missing:
            raise SystemExit(f"{len(missing)} photos missing, first {missing[:3]}")
        return out
    base = food / "nutrition5k"
    for name, jsonl in TRAIN.items():
        for line in (base / "finetune" / jsonl).open():
            row = json.loads(line)
            out.append((name, row["dish"], base / row["photo"]))
    for name, folder in TESTS.items():
        dishes = sorted({r["dish"] for r in csv.DictReader((food / folder / "estimates.csv").open())})
        out += [(name, d, food / folder / "img" / d / "rgb.png") for d in dishes]
    if omni:
        train, test = omni_split(food)
        base = food / OMNI / "8036"
        out += [("omni_train", f"{d}/{v}", base / str(d) / f"{v}.jpg") for d in train for v in OMNI_TRAIN_VIEWS]
        out += [("omni_test", str(d), base / str(d) / f"{OMNI_TEST_VIEW}.jpg") for d in test]
    if listing is not None:
        out += listed(listing)
    missing = [str(p) for _, _, p in out if not p.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} photos missing, first {missing[:3]}")
    return out


def pooling(model_id: str) -> str:
    name = model_id.lower()
    if "dinov2" in name or "dinov3" in name:
        return "cls+mean"
    if "siglip" in name:
        return "image_features"
    return "mean"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--food", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--omnifood", action="store_true", help="add OmniFood8K (training views and a 60-dish test)")
    parser.add_argument("--photos", type=Path, help="a CSV of photos to embed as well: columns set, id, path")
    parser.add_argument("--skip-builtin", action="store_true",
                        help="embed only what --photos names, for adding a set to a build that is already done")
    parser.add_argument("--precision", choices=["float16", "float32"], default="float16",
                        help="float32 for a model whose activations overflow half precision (DINOv3 ViT-L)")
    parser.add_argument("--revision", help="a pinned commit; required with --trust-remote-code")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="run the model repository's own code (TIPSv2, C-RADIO), read first at --revision")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    if args.trust_remote_code and not args.revision:
        raise SystemExit("--trust-remote-code needs --revision: the commit whose code was read")
    todo = photos(args.food, args.omnifood, args.photos, builtin=not args.skip_builtin)
    import torch
    from photo_read import open_upright
    from transformers import AutoImageProcessor, AutoModel
    if not torch.cuda.is_available():
        raise SystemExit("no GPU visible: set CUDA_VISIBLE_DEVICES to a free card")
    how = pooling(args.model)
    dtype = getattr(torch, args.precision)
    use_timm = args.model.startswith("timm/")
    remote = "tipsv2" if "tipsv2" in args.model.lower() else "radio" if "radio" in args.model.lower() else None
    if remote and not args.trust_remote_code:
        raise SystemExit(f"{args.model} runs its repository's code: read it, then pass --trust-remote-code --revision")
    if remote:
        from torchvision.transforms import functional as tvf
        model = AutoModel.from_pretrained(args.model, trust_remote_code=True, revision=args.revision).eval().to("cuda", dtype)
        side = 448 if remote == "tipsv2" else int(model.preferred_resolution[0])  # TIPSv2's card: 448; RADIO's own
        how = f"{remote}: class/summary token + mean patch, {side} px, inputs in [0, 1]"
    elif use_timm:
        import timm
        model = timm.create_model("hf-hub:" + args.model, pretrained=True).eval().to("cuda", dtype)
        transform = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
        prefix = model.num_prefix_tokens
        how = f"timm cls+mean after {prefix} prefix tokens"
    else:
        processor = AutoImageProcessor.from_pretrained(args.model)
        model = AutoModel.from_pretrained(args.model, dtype=dtype).eval().to("cuda")
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(todo), args.batch):
            # upright, as a phone owner sees the photo: 94 of the 238 Danish home-meal photos carry a turn
            images = [open_upright(p) for _, _, p in todo[start:start + args.batch]]
            if remote:
                pixels = torch.stack([tvf.to_tensor(tvf.resize(im, [side, side])) for im in images]).to("cuda", dtype)
                if remote == "tipsv2":
                    o = model.encode_image(pixels)
                    v = torch.cat([o.cls_token[:, 0], o.patch_tokens.mean(1)], dim=1)
                else:
                    summary, spatial = model(pixels)
                    v = torch.cat([summary, spatial.mean(1)], dim=1)
            elif use_timm:
                pixels = torch.stack([transform(im) for im in images]).to("cuda", dtype)
                h = model.forward_features(pixels)
                v = torch.cat([h[:, 0], h[:, prefix:].mean(1)], dim=1)
            else:
                pixels = processor(images=images, return_tensors="pt")["pixel_values"].to("cuda", dtype)
            if use_timm or remote:
                pass
            elif how == "image_features":
                v = model.get_image_features(pixel_values=pixels)
                v = v if isinstance(v, torch.Tensor) else v.pooler_output  # newer transformers return an output object
            else:
                h = model(pixel_values=pixels).last_hidden_state
                v = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1) if how == "cls+mean" else h.mean(1)
            vectors.append(v.float().cpu().numpy())
            if start % 800 == 0:
                print(f"{start}/{len(todo)}", flush=True)
    emb = np.concatenate(vectors)
    if not np.isfinite(emb).all():
        raise SystemExit("non-finite embeddings: half precision overflowed for this model")
    table = pl.DataFrame({"set": [s for s, _, _ in todo], "id": [i for _, i, _ in todo]}).hstack(
        pl.DataFrame(emb, schema=[f"emb_{i}" for i in range(emb.shape[1])]))
    args.out.mkdir(parents=True, exist_ok=True)
    table.write_parquet(args.out / "embeddings.parquet")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    (args.out / "manifest.json").write_text(json.dumps({
        "model": args.model, "revision": args.revision, "photos": str(args.photos) if args.photos else None,
        "builtin_sets": not args.skip_builtin, "remote_code": bool(remote), "pooling": how,
        "dim": int(emb.shape[1]), "precision": args.precision, "batch": args.batch,
        "counts": table.group_by("set").len().sort("set").to_dicts(), "food": str(args.food),
        "code": f"scripts/food_encoder_embed.py at {commit}", "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0)}, indent=1) + "\n")
    print(json.dumps(table.group_by("set").len().sort("set").to_dicts()))


if __name__ == "__main__":
    main()
