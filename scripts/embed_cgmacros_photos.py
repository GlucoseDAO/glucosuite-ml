# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.5", "transformers>=4.57", "pillow", "polars>=1.20", "numpy>=2.0"]
# ///
"""Image embeddings of the CGMacros meal photos, one row per meal, for ranking meals by their glucose rise (RM12).

    uv run --script scripts/embed_cgmacros_photos.py --meals CASES/meals.parquet --src CGMACROS_DIR --out OUT_DIR \
        [--model facebook/dinov2-base]

CASES is a `build_cgmacros_meals.py` build; CGMACROS_DIR the unzipped `CGMacros/` folder its `photo` paths are
relative to. Each meal whose start photo exists is passed once through the model (DINOv2, Apache-2.0; its own
processor: resize, centre crop, normalise), in eval mode at full precision; the embedding is the class token of the
last layer, `emb_0` ... `emb_<d-1>`. A meal without a photo gets no row and is counted in the manifest; a photo the
cases say exists but which is not there is refused. One image at a time, in the cases' order, so the numbers do not
depend on a batch.

Written to OUT_DIR (new, never one a run reads): `embeddings.parquet` (subject, meal, emb_*) and `manifest.json`.
The photos are CC BY-NC-SA 4.0 (PhysioNet cgmacros 1.0.0): the embeddings stay on the cluster with them.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import polars as pl


def photos(meals: pl.DataFrame, src: Path) -> tuple[list[tuple[int, int, Path]], int]:
    """(subject, meal, path) of every meal with a start photo, in the cases' order, and the count without one."""
    rows, without = [], 0
    for subject, meal, photo, exists in meals.select("subject", "meal", "photo", "photo_exists").iter_rows():
        if not exists or not photo:
            without += 1
            continue
        path = src / photo
        if not path.is_file():
            raise SystemExit(f"{path}: the cases say this photo exists, and it is not there")
        rows.append((subject, meal, path))
    return rows, without


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--meals", type=Path, required=True)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="facebook/dinov2-base")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    todo, without = photos(pl.read_parquet(args.meals), args.src)
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel
    if not torch.cuda.is_available():
        raise SystemExit("no GPU visible: set CUDA_VISIBLE_DEVICES to a free card")
    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).eval().to("cuda")
    vectors = []
    with torch.inference_mode():
        for k, (_, _, path) in enumerate(todo):
            inputs = processor(images=Image.open(path).convert("RGB"), return_tensors="pt").to("cuda")
            vectors.append(model(**inputs).last_hidden_state[0, 0].float().cpu().numpy())
            if k % 200 == 0:
                print(f"{k}/{len(todo)}", flush=True)
    emb = np.stack(vectors)
    table = pl.DataFrame({"subject": [s for s, _, _ in todo], "meal": [m for _, m, _ in todo]}).hstack(
        pl.DataFrame(emb, schema=[f"emb_{i}" for i in range(emb.shape[1])]))
    args.out.mkdir(parents=True, exist_ok=True)
    table.write_parquet(args.out / "embeddings.parquet")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    (args.out / "manifest.json").write_text(json.dumps({
        "meals": str(args.meals), "photos_from": str(args.src), "model": args.model, "token": "class token, last layer",
        "dim": int(emb.shape[1]), "rows": table.height, "meals_without_photo": without, "people": table["subject"].n_unique(),
        "licence": "photos CC BY-NC-SA 4.0 (cgmacros 1.0.0); model Apache-2.0", "code": f"scripts/embed_cgmacros_photos.py at {commit}",
        "torch": torch.__version__, "device": torch.cuda.get_device_name(0)}, indent=1) + "\n")
    print(f"{table.height} embeddings of dimension {emb.shape[1]}; {without} meals without a photo")


if __name__ == "__main__":
    main()
