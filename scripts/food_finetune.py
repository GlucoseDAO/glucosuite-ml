# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.5", "torchvision", "transformers>=4.57", "accelerate", "peft>=0.13", "pillow", "huggingface_hub", "num2words"]
# ///
"""Teach a small vision model to list a plate's ingredients and their grams (RM15), for the food table to turn into carbs.

    uv run --script scripts/food_finetune.py prepare --out DIR [--train 0]
    uv run --script scripts/food_finetune.py nutritionverse --out DIR --src NV_SRC --test NV_TESTDIR
    uv run --script scripts/food_finetune.py fpb --out DIR --src FPB/FPB_Dataset/RGB --test FPB_TESTDIR [--fpb-photos 3000]
    uv run --script scripts/food_finetune.py train --out DIR --model Qwen/Qwen3-VL-2B-Instruct --run RUN [--epochs 2] [--data train.jsonl,train_nv.jsonl]
    uv run --script scripts/food_finetune.py answer --out DIR --test TESTDIR --model ... --run RUN --name NAME

DIR is the Nutrition5k folder `food_photo_eval.py` filled. `prepare` downloads the overhead photo of every dish in
Nutrition5k's train split (--train limits it) and writes `finetune/train.jsonl`: each dish's photo and, as the
answer to learn, its weighed ingredients with their grams in the JSON `food_ingredients_table.py` asks for. The
60 test dishes are in the test split, so they are never trained on.

`nutritionverse` adds dishes from other kitchens: every photo of every NutritionVerse-Real dish (NV_SRC, the
unpacked Kaggle set) that is not in the 60-dish test folder NV_TESTDIR, shrunk to 640 px into `img_nv/`, with the
dish's weighed items as the answer (hyphens in names read as spaces), to `finetune/train_nv.jsonl`. A dish has about
four photos from different angles, so one pass shows each dish about four times. The carbs per gram of the
foods in those dishes go to `finetune/nv_table.csv`, for `food_ingredients_table.py --extra-table`.

`fpb` adds Food Portion Benchmark photos (its train and val splits; grams only, no nutrition): every photo whose
items are all weighed and none of whose classes is on the FPB test plates (TESTDIR's `truth_items.csv`), so that
test stays foods the model never saw; all with several items, then single-food photos up to --fpb-photos, seed 7;
to `finetune/train_fpb.jsonl`.

`train` reads the files --data names, one line one step (default `train.jsonl`), and fits LoRA adapters on the language model (the vision encoder stays frozen) at half precision, one dish a
step with gradients summed over 8, only the answer's tokens in the loss. It saves the adapters and the optimiser to
`finetune/<RUN>/` every 200 steps and resumes from there, so a preempted job (GPUrequeue) loses at most that.

`answer` writes the tuned model's answers for a test folder as `answers/<dish>.<NAME>-free.txt`, greedy, with
--repetition-penalty if given (off domain the first tuned model repeated names until the token cap); then
`food_ingredients_table.py --score NAME` scores them beside the untuned model: carbs, carb share and mass apart.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from food_ingredients_table import FREE  # noqa: E402  the question the untuned model was asked
from food_photo_eval import BUCKET, overhead  # noqa: E402

SAVE_EVERY = 200
ACCUMULATE = 8


def weighed(meta: Path) -> dict[str, list[tuple[str, float]]]:
    """Each dish's ingredients and grams, from the metadata tables (after six totals, seven columns an ingredient)."""
    out = {}
    for name in ("dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv"):
        for row in csv.reader((meta / name).open()):
            items = []
            for i in range(6, len(row) - 6, 7):
                grams = float(row[i + 2])
                if grams >= 1:
                    items.append((row[i + 1].strip(), round(grams)))
            if items:
                out[row[0]] = items
    return out


def prepare(args):
    meta, images = args.out / "meta", args.out / "img"
    dishes = weighed(meta)
    split = meta / "rgb_train_ids.txt"
    if not split.exists():
        split.write_bytes(urllib.request.urlopen(f"{BUCKET}/dish_ids/splits/rgb_train_ids.txt", timeout=120).read())
    pool = sorted(set(split.read_text().split()) & overhead(meta) & set(dishes))
    if args.train:
        pool = random.Random(7).sample(pool, min(args.train, len(pool)))
    folder = args.out / "finetune"
    folder.mkdir(exist_ok=True)
    kept = 0
    with (folder / "train.jsonl").open("w") as handle:
        for i, dish in enumerate(pool):
            photo = images / dish / "rgb.png"
            if not photo.exists():
                photo.parent.mkdir(parents=True, exist_ok=True)
                try:
                    photo.write_bytes(urllib.request.urlopen(f"{BUCKET}/imagery/realsense_overhead/{dish}/rgb.png", timeout=120).read())
                except Exception as error:
                    print(f"skip {dish}: {error}", flush=True)
                    continue
            answer = json.dumps({"ingredients": [{"name": n, "grams": g} for n, g in dishes[dish]]})
            handle.write(json.dumps({"dish": dish, "photo": str(photo.relative_to(args.out)), "answer": answer}) + "\n")
            kept += 1
            if i % 250 == 0:
                print(f"{i}/{len(pool)} {dish}", flush=True)
    print(f"{kept} train dishes in {folder / 'train.jsonl'}")


def nutritionverse(args):
    import re
    from PIL import Image
    test = {row["dish"] for row in csv.DictReader((args.test / "estimates.csv").open())}
    photos = {}
    for p in sorted((args.src / "nutritionverse-manual/nutritionverse-manual/images").glob("*.jpg")):
        m = re.match(r"dish_(\d+)_", p.name)
        if m:
            photos.setdefault("dish_" + m.group(1), []).append(p)
    kept = dishes = 0
    per_gram: dict[str, list[float]] = {}  # name -> [carbs, grams] over the training dishes only
    with (args.out / "finetune" / "train_nv.jsonl").open("w") as handle:
        for r in csv.DictReader((args.src / "nutritionverse_dish_metadata3.csv").open(encoding="utf-8")):
            dish = "dish_" + r["dish_id"].removeprefix("dish_")
            if dish in test or dish not in photos:
                continue
            # An item weighed in pieces is listed once a piece: summed under one name, since a repeated name
            # is what the first tuned model looped on.
            grams, i = {}, 1
            while r.get(f"food_item_type_{i}"):
                name = r[f"food_item_type_{i}"].replace("-", " ").strip()
                grams[name] = grams.get(name, 0.0) + float(r[f"food_weight_g_{i}"] or 0)
                weighed = per_gram.setdefault(name.lower(), [0.0, 0.0])
                weighed[0] += float(r[f"carbohydrates(g)_{i}"] or 0)
                weighed[1] += float(r[f"food_weight_g_{i}"] or 0)
                i += 1
            items = [{"name": n, "grams": round(g)} for n, g in grams.items() if g >= 1]
            if not items:
                continue
            answer = json.dumps({"ingredients": items})
            dishes += 1
            for n, src in enumerate(photos[dish]):
                photo = args.out / "img_nv" / dish / f"{n}.png"
                if not photo.exists():
                    photo.parent.mkdir(parents=True, exist_ok=True)
                    image = Image.open(src).convert("RGB")
                    image.thumbnail((640, 640))
                    image.save(photo)
                handle.write(json.dumps({"dish": f"nv-{dish}-{n}", "photo": str(photo.relative_to(args.out)), "answer": answer}) + "\n")
                kept += 1
    with (args.out / "finetune" / "nv_table.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "carbs_per_g"])
        writer.writerows((n, round(c / g, 5)) for n, (c, g) in sorted(per_gram.items()) if g > 0)
    print(f"{kept} photos of {dishes} NutritionVerse-Real dishes in {args.out / 'finetune' / 'train_nv.jsonl'}; "
          f"{len(per_gram)} of its foods, carbs per gram from the same dishes, in nv_table.csv")


def fpb(args):
    """Food Portion Benchmark photos for training (grams only: it holds no nutrition), none with a test class."""
    import re
    from huggingface_hub import hf_hub_download
    from PIL import Image
    names = re.search(r"names: \[(.*)\]", (args.src / "data.yaml").read_text()).group(1).replace("'", "").split(", ")
    held = {r["class"] for r in csv.DictReader((args.test / "truth_items.csv").open())}
    multi, single = [], []
    for split in ("train", "val"):
        for f in sorted((args.src / split / "labels").iterdir()):
            rows = [line.split() for line in f.read_text().splitlines() if line.strip()]
            if not rows or not all(len(r) > 5 and float(r[5]) > 0 for r in rows) or any(names[int(r[0])] in held for r in rows):
                continue
            grams: dict[str, float] = {}
            for r in rows:
                name = names[int(r[0])].replace("_", " ")
                grams[name] = grams.get(name, 0.0) + float(r[5])
            (multi if len(rows) > 1 else single).append((split, f.stem, grams))
    rng = random.Random(7)
    pool = multi + rng.sample(single, max(0, min(len(single), args.fpb_photos - len(multi))))
    kept = 0
    with (args.out / "finetune" / "train_fpb.jsonl").open("w") as handle:
        for split, stem, grams in pool:
            photo = args.out / "img_fpb" / f"{stem}.png"
            if not photo.exists():
                photo.parent.mkdir(parents=True, exist_ok=True)
                try:
                    src = hf_hub_download("issai/Food_Portion_Benchmark", f"FPB_Dataset/RGB/{split}/images/{stem}.jpg", repo_type="dataset")
                except Exception as error:
                    print(f"skip {stem}: {error}", flush=True)
                    continue
                image = Image.open(src).convert("RGB")
                image.thumbnail((640, 640))
                image.save(photo)
            answer = json.dumps({"ingredients": [{"name": n, "grams": round(g)} for n, g in grams.items() if g >= 1]})
            handle.write(json.dumps({"dish": f"fpb-{stem}", "photo": str(photo.relative_to(args.out)), "answer": answer}) + "\n")
            kept += 1
    print(f"{kept} Food Portion Benchmark photos ({len(multi)} with several items) in {args.out / 'finetune' / 'train_fpb.jsonl'}; "
          f"left out: every photo holding one of the test's {len(held)} classes")


def load(model_id: str):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16  # Turing emulates bf16, slowly
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype, device_map="cuda")
    return processor, model, dtype


def encode(processor, image, answer: str | None):
    user = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": FREE}]}]
    prompt = processor.apply_chat_template(user, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
    if answer is None:
        return prompt
    whole = processor.apply_chat_template(user + [{"role": "assistant", "content": [{"type": "text", "text": answer}]}],
                                          tokenize=True, return_dict=True, return_tensors="pt")
    labels = whole["input_ids"].clone()
    labels[:, : prompt["input_ids"].shape[1]] = -100
    whole["labels"] = labels
    return whole


def train(args):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from PIL import Image

    rows = [json.loads(line) for name in args.data.split(",") for line in (args.out / "finetune" / name).open()]
    run = args.out / "finetune" / args.run
    run.mkdir(parents=True, exist_ok=True)
    processor, model, dtype = load(args.model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    state = run / "state.pt"
    if (run / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, run, is_trainable=True)
    else:
        config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                            target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
        model = get_peft_model(model, config)
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    total = args.epochs * len(rows)
    if args.max_steps:
        total = min(total, args.max_steps)
    step = 0
    if state.exists():
        saved = torch.load(state, map_location="cuda", weights_only=False)
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        step = saved["step"]
        print(f"resumed at step {step} of {total}", flush=True)
    order = [i for epoch in range(args.epochs) for i in random.Random(epoch).sample(range(len(rows)), len(rows))]
    model.train()
    losses, start = [], time.time()
    while step < total:
        row = rows[order[step]]
        image = Image.open(args.out / row["photo"]).convert("RGB")
        batch = encode(processor, image, row["answer"]).to(model.device)
        if "pixel_values" in batch:
            batch["pixel_values"] = batch["pixel_values"].to(dtype)
        # A linear warm-up over the first 100 steps, then a linear decay to zero.
        lr = args.lr * min(1.0, (step + 1) / 100) * max(0.0, 1 - step / total)
        for group in optimizer.param_groups:
            group["lr"] = lr
        with torch.autocast("cuda", dtype=dtype):
            loss = model(**batch).loss / ACCUMULATE
        scaler.scale(loss).backward()
        losses.append(loss.item() * ACCUMULATE)
        step += 1
        if step % ACCUMULATE == 0 or step == total:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        if step % 50 == 0:
            print(f"step {step}/{total} loss {sum(losses[-50:]) / len(losses[-50:]):.3f} {(time.time() - start) / len(losses):.2f}s a step, "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB at most", flush=True)
        if step % SAVE_EVERY == 0 or step == total:
            model.save_pretrained(run)
            torch.save({"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "step": step}, state)
    (run / "done.json").write_text(json.dumps({"model": args.model, "steps": step, "dishes": len(rows), "data": args.data, "epochs": args.epochs, "lr": args.lr}) + "\n")
    print(f"done: {step} steps, adapters in {run}")


def answer(args):
    import torch
    from peft import PeftModel
    from PIL import Image

    processor, model, dtype = load(args.model)
    model = PeftModel.from_pretrained(model, args.out / "finetune" / args.run).eval()
    test = sorted({row["dish"] for row in csv.DictReader((args.test / "estimates.csv").open())})
    for dish in test:
        path = args.test / "answers" / f"{dish}.{args.name}-free.txt"
        if path.exists():
            continue
        image = Image.open(args.test / "img" / dish / "rgb.png").convert("RGB")
        inputs = encode(processor, image, None).to(model.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=512, do_sample=False, repetition_penalty=args.repetition_penalty)
        text = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        path.write_text(text + "\n")
        print(f"{dish} {text.strip()[:100]!r}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["prepare", "nutritionverse", "fpb", "train", "answer"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=0, help="prepare: at most this many train dishes (0: all)")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--run", default="qwen3-vl-2b-lora")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-steps", type=int, default=0, help="train: stop after this many steps (a smoke test)")
    parser.add_argument("--test", type=Path, help="answer: the test folder; nutritionverse: its 60-dish test folder, left out")
    parser.add_argument("--src", type=Path, help="nutritionverse: the unpacked Kaggle set; fpb: FPB_Dataset/RGB with its labels")
    parser.add_argument("--fpb-photos", type=int, default=3000, help="fpb: every photo with several items, then single ones up to this")
    parser.add_argument("--data", default="train.jsonl", help="train: comma-separated files in finetune/")
    parser.add_argument("--name", help="answer: the name the answers are filed under")
    parser.add_argument("--repetition-penalty", type=float, default=1.0,
                        help="answer: >1 lowers every token already written (1.0: off); a tuned model can loop off its domain")
    args = parser.parse_args()
    {"prepare": prepare, "nutritionverse": nutritionverse, "fpb": fpb, "train": train, "answer": answer}[args.step](args)


if __name__ == "__main__":
    main()
