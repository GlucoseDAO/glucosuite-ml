# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.5", "torchvision", "transformers>=4.57", "pillow", "polars>=1.20", "fastexcel", "numpy>=2.0",
#                 "onnx", "onnxruntime", "onnxscript"]
# ///
"""Fine-tune a DINOv2 (or DINOv3, `--model facebook/dinov3-vits16-pretrain-lvd1689m`) food model end to end on four food datasets and export it as one ONNX file (RM13, step 2).

    uv run --script scripts/finetune_food_encoder.py --food FOOD_DIR --out OUT_DIR [--model facebook/dinov2-small]

The frozen-encoder heads did not carry to food they never saw (DFood-TJ, CGMacros' phone photos), so here the
encoder itself trains. Photos and labels are `food_encoder_embed.photos(omni=True)` and `food_encoder_heads.labels`:
every training photo of Nutrition5k, NutritionVerse, the Food Portion Benchmark (weight only) and OmniFood8K, and with
`--mmfood` a sample of MM-Food-100K (`fetch_mm_food_photos.py`; a big model's estimates, one group per photo), with
`--extra NAME=DIR` recipe photos in the same shape (`fetch_recipe_photos.py`; per-serving labels) or rendered scenes
(`food_nvsynth_pack.py`, whose `group` column keeps a plate's views together), and `--drop ID`
leaving out a photo that nearly duplicates a never-seen test set. `--only SET` trains on the named training sets
alone, for a model fitted on one source of food and then judged on another. Each
of the five outputs (mass g, kcal, carbs, protein, fat g) is learned on the log scale, log1p of the value, centred
and scaled by the training photos', with a Huber loss counted only where that photo has that label. A tenth of the
dishes of each training dataset (by group, seed 7, each dataset split on its own so adding one does not move
another's held-back dishes) is held back to report progress; the datasets' own test photos are scored
once, at the end, never used to choose anything. A training split this run left out, under `--only`, is not
scored here: it is another run's training data, and `scores.json` would read as if it were a held-back set. Training: AdamW, encoder at `--lr` and head at 20 times that,
cosine decay, `--epochs`, mixed precision (float16 autocast, the 2080 Ti has no bfloat16), random resized crops of
224 px (scale 0.5 to 1) and flips; evaluation and export use DINOv2's own preparation (short side 256, centre 224).

Written to OUT_DIR (new): `food_nutrition_dinov2_finetuned.onnx` (input `pixels` [N, 3, 224, 224] RGB in [0, 1],
output `nutrition` [N, 5] in grams and kcal, never below 0; normalisation inside; written by `onnx_export.export`,
which checks the file against the model and gives opset 18, where earlier runs of this script gave opset 17),
`preprocess.json`, `model.pt`,
`history.json` (loss per epoch), `scores.json` (per test set and output: mean absolute error of the exported file),
`manifest.json`. Scoring on sets it never saw is `score_food_onnx_unseen.py`'s, run afterwards.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from food_encoder_embed import photos  # noqa: E402
from food_encoder_heads import TARGETS, labels  # noqa: E402

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
PREP = {"resize": 256, "crop": 224, "interpolation": "bicubic", "mean": MEAN, "std": STD}


def mm_food(folder: Path, name: str = "mm", drop: frozenset[str] = frozenset()
            ) -> tuple[pl.DataFrame, dict[tuple[str, str], Path]]:
    """A photo folder in MM-Food's shape (`img/<id>.jpg`, `labels.csv`), as `fetch_mm_food_photos.py` or
    `fetch_recipe_photos.py` write it, as training rows (set `<name>_train`) and their paths. Ids
    in `drop` (near-duplicates of a never-seen test set) are left out; refuses a photo listed and missing, and an id to
    drop the folder does not hold, so a typo cannot leave a duplicate in. Labels there are estimates, not weighed food.

    A `group` column, where the folder has one, names the dish each photo shows, so several photos of one plate stay
    on one side of the split (`food_nvsynth_pack.py` writes the rendered scene's id there). With no such column every
    photo is its own group, which is right for a folder of unrelated photos and wrong for several views of one dish.
    """
    t = pl.read_csv(folder / "labels.csv",
                    schema_overrides={"id": pl.Utf8, "group": pl.Utf8, **{c: pl.Float64 for c in TARGETS}})
    absent = sorted(drop - set(t["id"]))
    if absent:
        raise SystemExit(f"{folder}: ids to drop not in labels.csv: {absent}")
    t = t.filter(~pl.col("id").is_in(sorted(drop)))
    if t.is_empty():
        raise SystemExit(f"{folder}/labels.csv has no photos")
    key = f"{name}_train"
    path = {(key, i): folder / "img" / f"{i}.jpg" for i in t["id"]}
    missing = [str(p) for p in path.values() if not p.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} photos missing in {folder}, first {missing[:3]}")
    dish = pl.col("group") if "group" in t.columns else pl.col("id")
    frame = t.select(pl.lit(key).alias("set"), "id", (f"{name}/" + dish).alias("group"), *TARGETS)
    return frame, path


def split_groups(groups: list[str], frac: float, seed: int) -> set[str]:
    """A fixed share of groups (dishes), never a share of photos, so no dish sits on both sides."""
    uniq = np.array(sorted(set(groups)))
    return set(np.random.default_rng(seed).permutation(uniq)[: int(round(len(uniq) * frac))])


def keep_only(train: pl.DataFrame, only: list[str]) -> pl.DataFrame:
    """The training rows of the named sets alone, for a run fitted on one source of food.

    A name no training set here carries is refused rather than quietly dropped: a typo would otherwise train the
    model on a different set of photos than the run's own command line says.
    """
    absent = sorted(set(only) - set(train["set"]))
    if absent:
        raise SystemExit(f"--only names no training set here: {absent}; this run has {sorted(set(train['set']))}")
    return train.filter(pl.col("set").is_in(sorted(set(only))))


def test_sets(all_sets: list[str], trained: list[str]) -> list[str]:
    """The sets to score the exported file on: each dataset's own test photos, never a training split.

    A training split of a dataset this run left out is not a test set. It is the training data of some other run,
    it is large, and the scoring here reads one photo at a time on the processor: on a run fitted with `--only`,
    scoring every left-out training split took over eight hours of a card's time after the fitting had finished
    (job 7018139, 2026-12-24), for numbers nobody asked for. What a model carries to food it never saw is measured
    by `score_food_onnx_unseen.py` on a dataset outside this run altogether.
    """
    return sorted({s for s in all_sets if not s.endswith("_train")} - set(trained))


def held_back(sets: list[str], groups: list[str], frac: float, seed: int) -> set[tuple[str, str]]:
    """The dishes held back to report progress, each dataset split on its own.

    Splitting every dataset together would let a dataset added to a run move which dishes of the others are held
    back, and then a run with more data and the run it is compared with no longer fit on the same real dishes. Here
    the held-back dishes of a dataset depend on that dataset and the seed alone.
    """
    out: set[tuple[str, str]] = set()
    for s in sorted(set(sets)):
        own = [g for t, g in zip(sets, groups, strict=True) if t == s]
        out |= {(s, g) for g in split_groups(own, frac, seed)}
    return out


def target_scale(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and sd of log1p(y) per column over the known values (NaN where unknown)."""
    z = np.log1p(np.clip(y, 0, None))
    mu, sd = np.nanmean(z, 0), np.nanstd(z, 0)
    return mu, np.where(sd > 0, sd, 1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--food", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="facebook/dinov2-small")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mmfood", type=Path,
                        help="also train on this MM-Food-100K sample (fetch_mm_food_photos.py's folder; big-model labels)")
    parser.add_argument("--extra", action="append", default=[], metavar="NAME=DIR",
                        help="also train on this folder in MM-Food's shape (recipe photos, fetch_recipe_photos.py); repeatable")
    parser.add_argument("--drop", action="append", default=[], metavar="ID",
                        help="leave this photo id out of the --extra folders (a near-duplicate of a never-seen set); repeatable")
    parser.add_argument("--only", action="append", default=[], metavar="SET",
                        help="train on these training sets alone (by their `set` name, e.g. nvsynth_train), the "
                             "others loaded but not trained on; the test photos are scored as always. Repeatable. "
                             "For a model fitted on one source alone, to see what it carries to food of another kind")
    parser.add_argument("--export-only", action="store_true",
                        help="skip training: export and score the model.pt already in OUT_DIR (a run whose export failed)")
    args = parser.parse_args()
    if args.export_only:
        if not (args.out / "model.pt").is_file() or (args.out / "food_nutrition_dinov2_finetuned.onnx").exists():
            raise SystemExit(f"--export-only needs {args.out}/model.pt and no exported file yet")
    elif args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: write a new version, never over one a run reads")
    import torch
    from PIL import Image
    from torchvision import transforms as T
    from transformers import AutoModel
    if not torch.cuda.is_available() and not args.export_only:
        raise SystemExit("no GPU visible: set CUDA_VISIBLE_DEVICES to a free card")
    torch.manual_seed(args.seed)
    items = photos(args.food, omni=True)
    lab = labels(args.food, pl.DataFrame({"set": [s for s, _, _ in items], "id": [i for _, i, _ in items]}))
    path = {(s, i): p for s, i, p in items}
    if args.mmfood:
        mm, mm_path = mm_food(args.mmfood)
        lab = pl.concat([lab, mm.select(lab.columns).cast(lab.schema)])
        path.update(mm_path)
    drop, dropped = frozenset(args.drop), set()
    for spec in args.extra:
        name, sep, folder = spec.partition("=")
        if not sep or not name or f"{name}_train" in set(lab["set"]):
            raise SystemExit(f"--extra {spec!r}: give NAME=DIR with a NAME no other set uses")
        ids = set(pl.read_csv(Path(folder) / "labels.csv", columns=["id"], schema_overrides={"id": pl.Utf8})["id"])
        ex, ex_path = mm_food(Path(folder), name, drop & ids)
        dropped |= drop & ids
        lab = pl.concat([lab, ex.select(lab.columns).cast(lab.schema)])
        path.update(ex_path)
        print(f"--extra {name}: {ex.height} photos, left out {sorted(drop & ids)}", flush=True)
    if drop - dropped:
        raise SystemExit(f"--drop ids in no --extra folder: {sorted(drop - dropped)}")
    train = lab.filter(pl.col("set").str.ends_with("_train"))
    if args.only:
        train = keep_only(train, args.only)
        print(f"--only: training on {sorted(set(train['set']))}, {train.height} photos", flush=True)
    held = held_back(train["set"].to_list(), train["group"].to_list(), 0.1, args.seed)
    pair = pl.col("set") + "\x00" + pl.col("group")
    keys = sorted(f"{s}\x00{g}" for s, g in held)
    fit, val = train.filter(~pair.is_in(keys)), train.filter(pair.is_in(keys))
    y_fit = fit.select(TARGETS).to_numpy().astype(np.float64)
    mu, sd = target_scale(y_fit)
    print(f"fit {fit.height} photos, val {val.height}, labelled per output {dict(zip(TARGETS, (~np.isnan(y_fit)).sum(0).tolist()))}", flush=True)

    norm = T.Normalize(MEAN, STD)
    aug = T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0), interpolation=T.InterpolationMode.BICUBIC),
                     T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.1), T.ToTensor()])
    plain = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor()])

    class Photos(torch.utils.data.Dataset):
        def __init__(self, frame, tf):
            self.keys = list(zip(frame["set"], frame["id"]))
            z = (np.log1p(np.clip(frame.select(TARGETS).to_numpy().astype(np.float64), 0, None)) - mu) / sd
            self.y = torch.tensor(np.nan_to_num(z), dtype=torch.float32)
            self.known = torch.tensor(~np.isnan(z))
            self.tf = tf

        def __len__(self):
            return len(self.keys)

        def __getitem__(self, k):
            return self.tf(Image.open(path[self.keys[k]]).convert("RGB")), self.y[k], self.known[k]

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = AutoModel.from_pretrained(args.model, dtype=torch.float32)
            self.head = torch.nn.Linear(2 * self.enc.config.hidden_size, len(TARGETS))
            # DINOv3 puts register tokens after the class token; they are no patches, so the mean leaves them out.
            self.first_patch = 1 + getattr(self.enc.config, "num_register_tokens", 0)

        def forward(self, x):  # x already normalised
            h = self.enc(pixel_values=x).last_hidden_state
            return self.head(torch.cat([h[:, 0], h[:, self.first_patch:].mean(1)], dim=1))

    net = Net()
    if args.export_only:
        net.load_state_dict(torch.load(args.out / "model.pt", map_location="cpu", weights_only=True))
    else:
        net = net.cuda()
    loader = torch.utils.data.DataLoader(Photos(fit, aug), batch_size=args.batch, shuffle=True, num_workers=args.workers,
                                         drop_last=True, pin_memory=True, multiprocessing_context="fork")
    val_loader = torch.utils.data.DataLoader(Photos(val, plain), batch_size=96, num_workers=args.workers,
                                             multiprocessing_context="fork")  # Python 3.14 defaults to forkserver: Photos is local
    opt = torch.optim.AdamW([{"params": net.enc.parameters(), "lr": args.lr},
                             {"params": net.head.parameters(), "lr": 20 * args.lr}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, 20 * args.lr], total_steps=args.epochs * len(loader),
                                                pct_start=0.1, anneal_strategy="cos")
    scaler = torch.amp.GradScaler()

    def masked(pred, y, known):
        loss = torch.nn.functional.huber_loss(pred, y, reduction="none", delta=1.0)
        return (loss * known).sum() / known.sum().clamp(min=1)

    history = json.loads((args.out / "history.json").read_text()) if (args.out / "history.json").is_file() else []
    for epoch in range(0 if args.export_only else args.epochs):
        net.train()
        total, n = 0.0, 0
        for x, y, known in loader:
            x, y, known = norm(x).cuda(non_blocking=True), y.cuda(), known.cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                pred = net(x)
            loss = masked(pred.float(), y, known)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total, n = total + float(loss.detach()) * len(x), n + len(x)
        net.eval()
        vtot, vn = 0.0, 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            for x, y, known in val_loader:
                vtot += float(masked(net(norm(x).cuda()).float(), y.cuda(), known.cuda())) * len(x)
                vn += len(x)
        history.append({"epoch": epoch + 1, "train_loss": total / n, "val_loss": vtot / vn})
        print(json.dumps(history[-1]), flush=True)

    class Chain(torch.nn.Module):
        """Pixels in [0, 1] -> grams and kcal: normalisation, the network, and the inverse of the target scaling."""
        def __init__(self):
            super().__init__()
            # a fresh CPU copy: on CUDA, transformers may swap in device-only kernels (GELU) that export cannot run
            self.net = Net().eval()
            self.net.load_state_dict({k: v.float().cpu() for k, v in net.state_dict().items()})
            self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
            self.register_buffer("mu", torch.tensor(mu, dtype=torch.float32))
            self.register_buffer("sd", torch.tensor(sd, dtype=torch.float32))

        def forward(self, pixels):
            z = self.net((pixels - self.mean) / self.std)
            return torch.clamp(torch.exp(z * self.sd + self.mu) - 1.0, min=0.0)  # expm1 has no ONNX opset 17 operator

    args.out.mkdir(parents=True, exist_ok=True)
    if not args.export_only:
        torch.save(net.state_dict(), args.out / "model.pt")
        (args.out / "history.json").write_text(json.dumps(history, indent=1) + "\n")
    chain = Chain().eval()
    onnx_path = args.out / "food_nutrition_dinov2_finetuned.onnx"
    from onnx_export import export as export_onnx  # the torch.export exporter, with the file checked against the model
    export_report = export_onnx(chain, torch.rand(1, 3, 224, 224), onnx_path,
                                input_names=["pixels"], output_names=["nutrition"], dynamic={"pixels": {0: "n"}})
    (args.out / "preprocess.json").write_text(json.dumps({**PREP, "range": "RGB in [0, 1], NCHW; normalisation is in the graph"}, indent=1) + "\n")
    import onnxruntime as ort
    from export_food_onnx import prepare
    session = ort.InferenceSession(str(onnx_path))
    scores = {}
    for name in test_sets(lab["set"].to_list(), train["set"].to_list()):
        part = lab.filter(pl.col("set") == name)
        pred = np.concatenate([session.run(None, {"pixels": prepare(path[(s, i)], PREP)[None]})[0]
                               for s, i in zip(part["set"], part["id"])])
        truth = part.select(TARGETS).to_numpy().astype(np.float64)
        scores[name] = {t: {"mae": float(np.nanmean(np.abs(pred[:, k] - truth[:, k]))), "n": int((~np.isnan(truth[:, k])).sum())}
                        for k, t in enumerate(TARGETS) if (~np.isnan(truth[:, k])).any()}
    (args.out / "history.json").write_text(json.dumps(history, indent=1) + "\n")
    (args.out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    (args.out / "manifest.json").write_text(json.dumps({**{a: (str(v) if isinstance(v, Path) else v) for a, v in vars(args).items()},
                                                        "held_back_groups": len(held), "fit_photos": fit.height,
                                                        "trained_on": sorted(set(train["set"])),
                                                        "left_out_training_sets": sorted(
                                                            {s for s in lab["set"] if s.endswith("_train")} - set(train["set"])),
                                                        "code": f"scripts/finetune_food_encoder.py at {commit}",
                                                        "torch": torch.__version__, "onnx_export": export_report}, indent=1) + "\n")
    print(json.dumps({s: {t: round(v["mae"], 1) for t, v in d.items()} for s, d in scores.items()}))


if __name__ == "__main__":
    main()
