# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0", "scikit-learn>=1.10", "torch>=2.5", "transformers>=4.57", "safetensors"]
# ///
"""Food nutrition through a Platonic JEPA: photo embeddings tied to a text JEPA by one orthonormal map (RM13).

    uv run --script scripts/rm13_platonic.py --food FOOD_DIR --emb EMB.parquet --captions CAPTIONS.csv --out OUT_DIR

The method of Balestriero and LeCun (arXiv 2610.39302, 2611.41696) as they apply it: the text side is their LeJEPA text
encoder (`galilai-group/platonic-jepa-wiki-bert-l`, the last-layer [CLS] of input cut to 64 tokens, centred by its
`mean.safetensors`), the image side a frozen encoder's embedding, and the two are joined by one linear map with
orthonormal rows fitted on paired examples, no encoder retrained. Here the pairs are the training photos and their
nutrition captions (`food-captions-v1`, one per photo: grams, ingredients, macros).

Prediction for a test photo: map it into the text space and take the K = 10 nearest training captions by cosine;
its prediction is the mean of their photos' labels. The test photos' own captions are never read.

Controls on the same training photos and test dishes:
- `image-knn`: the 10 nearest training photos in the image space itself (does the text side add anything);
- `ridge`: `food_encoder_heads.py`'s ridge head.
Pools as the heads: `n5k` (Nutrition5k training photos only) and `all` (every training photo with that label).
Scored as the food table: carbs on Nutrition5k and NutritionVerse, plate mass on FPB; MAE with a 95 % bootstrap over
dishes, and each method minus ridge, paired. Also the alignment the paper reports, mutual 10-NN between the mapped
photos and their captions on the Nutrition5k test (chance 10/N).
Written to OUT_DIR: `summary.csv`, `run.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from food_encoder_heads import fit_ridge, labels  # noqa: E402

MODEL = "galilai-group/platonic-jepa-wiki-bert-l"
K = 10
SCORED = {"n5k_test": "carbs", "nv_test": "carbs", "fpb_test": "mass"}


def text_embeddings(captions: list[str], device: str, batch: int = 64) -> np.ndarray:
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, add_pooling_layer=False).eval().to(device)
    mean = next(iter(load_file(hf_hub_download(MODEL, "mean.safetensors")).values())).float().to(device)
    out = []
    with torch.inference_mode():
        for i in range(0, len(captions), batch):
            enc = tok(captions[i:i + batch], return_tensors="pt", truncation=True, max_length=64, padding=True).to(device)
            out.append((model(**enc).last_hidden_state[:, 0] - mean).cpu().numpy())
    return np.concatenate(out)


def orthonormal_map(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """W with orthonormal rows (x.shape[1] <= y.shape[1]) minimising |x W - y|: the Procrustes solution."""
    u, _, vt = np.linalg.svd(x.T @ y, full_matrices=False)
    return u @ vt


def unit(a: np.ndarray) -> np.ndarray:
    return a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-12)


def knn_mean(query: np.ndarray, bank: np.ndarray, values: np.ndarray, k: int = K) -> np.ndarray:
    sims = unit(query) @ unit(bank).T
    idx = np.argpartition(-sims, k, axis=1)[:, :k]
    return values[idx].mean(1)


def mutual_knn(a: np.ndarray, b: np.ndarray, k: int = K) -> float:
    """Huh et al.'s mutual k-NN: the mean overlap of each item's k neighbours in the two spaces."""
    def nn(z):
        s = unit(z) @ unit(z).T
        np.fill_diagonal(s, -np.inf)
        return np.argpartition(-s, k, axis=1)[:, :k]
    na, nb = nn(a), nn(b)
    return float(np.mean([len(set(na[i]) & set(nb[i])) / k for i in range(len(a))]))


def bootstrap(v: np.ndarray, draws: int = 5000, seed: int = 7) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (draws, len(v)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--food", type=Path, required=True)
    parser.add_argument("--emb", type=Path, required=True)
    parser.add_argument("--captions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    from sklearn.preprocessing import StandardScaler

    emb = pl.read_parquet(args.emb)
    lab = labels(args.food, emb)
    caps = pl.read_csv(args.captions)
    joined = lab.join(caps, left_on=["set", "id"], right_on=["set", "id"], how="left")
    if joined["caption"].null_count() and joined.filter(pl.col("set").str.ends_with("_train"))["caption"].null_count():
        raise SystemExit("some training photos have no caption; refusing (the map would be fitted on fewer pairs than said)")
    sets, groups = lab["set"].to_numpy(), lab["group"].to_numpy()
    train = np.char.endswith(sets.astype(str), "_train")
    x = emb.select(pl.selectors.starts_with("emb_")).to_numpy().astype(np.float64)
    x = StandardScaler(with_std=False).fit(x[train]).transform(x)
    t_train = text_embeddings(joined.filter(pl.Series(train))["caption"].to_list(), args.device).astype(np.float64)
    t_mean = t_train.mean(0)
    t_train -= t_mean
    rows, align = [], {}
    for pool in ("n5k", "all"):
        in_pool = train & ((sets == "n5k_train") if pool == "n5k" else True)
        tp = t_train[in_pool[train]]
        w = orthonormal_map(unit(x[in_pool]), unit(tp))
        for test, target in SCORED.items():
            te = (sets == test) & lab[target].is_not_null().to_numpy()
            ok = in_pool & lab[target].is_not_null().to_numpy()
            y_bank = lab[target].to_numpy()[ok].astype(float)
            truth = lab[target].to_numpy()[te].astype(float)
            bank_t = t_train[ok[train]]
            preds = {
                "platonic": knn_mean(x[te] @ w, bank_t, y_bank),
                "image-knn": knn_mean(x[te], x[ok], y_bank),
                "ridge": np.clip(fit_ridge(x[ok], y_bank, groups[ok])[0].predict(x[te]), 0, None),
            }
            err = {m: np.abs(p - truth) for m, p in preds.items()}
            for m, e in err.items():
                lo, hi = bootstrap(e)
                d = e - err["ridge"]
                dlo, dhi = bootstrap(d)
                rows.append(dict(pool=pool, test=test, target=target, method=m, dishes=len(truth), mae=float(e.mean()),
                                 lo=lo, hi=hi, minus_ridge=float(d.mean()), minus_ridge_lo=dlo, minus_ridge_hi=dhi))
        te = sets == "n5k_test"
        cap_te = joined.filter(pl.Series(te))["caption"].to_list()
        if all(isinstance(c, str) for c in cap_te):
            t_te = text_embeddings(cap_te, args.device).astype(np.float64) - t_mean
            align[pool] = dict(mutual_10nn=mutual_knn(x[te] @ w, t_te), chance=K / te.sum())
    args.out.mkdir(parents=True, exist_ok=True)
    summary = pl.DataFrame(rows)
    summary.write_csv(args.out / "summary.csv")
    (args.out / "run.json").write_text(json.dumps(dict(model=MODEL, emb=str(args.emb), captions=str(args.captions), k=K,
                                                       alignment_n5k_test=align), indent=2) + "\n")
    with pl.Config(tbl_rows=40, tbl_width_chars=220, float_precision=1):
        print(summary)
    print(json.dumps(align, indent=2))


if __name__ == "__main__":
    main()
