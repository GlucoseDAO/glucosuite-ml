# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.5", "torchvision", "transformers>=4.57", "accelerate", "bitsandbytes", "pillow", "num2words"]
# ///
"""Ask a small open vision-language model, one that could run on a phone, for the carbohydrates of food photos.

    uv run --script scripts/food_photo_vlm.py --out DIR --model Qwen/Qwen3-VL-2B-Instruct --name qwen3-vl-2b

DIR is the folder `food_photo_eval.py` filled: its photos in `img/<dish>/rgb.png` and its answers in
`answers/`. Only the dishes its `estimates.csv` names (the test dishes) are asked, as
`food_ingredients_table.py` does; without that file it refuses, and --all-photos asks every photo in `img/`
on purpose (a folder of 2,816 photos took 7 h when only 60 were scored). Each answer is written as `answers/<dish>.<name>.txt`, so `food_photo_eval.py --estimators NAME`
scores it beside Claude and Codex. An answer already there is not asked again. The model runs at half
precision on a GPU (--bits 8 or 4 for a model too big for the card); a phone would run a 4-bit copy, which this
does not measure. --max-new-tokens gives a model that reasons before it answers room to finish.

A model too big for one card is spread over several with --cards N, which uses the first N cards the job can
see (`CUDA_VISIBLE_DEVICES` picks them; on the 2080 Ti nodes a card holds 11 GB, so a 32B model in 4 bits needs
three). The budget per card is what that card has free at load time, less a gigabyte of headroom for the
activations. If the weights still do not fit, transformers would quietly put the rest in host memory or on
disk, and the run would crawl for hours while looking healthy: the load is refused instead, naming the layers
that landed off the cards.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from food_photo_eval import PROMPT  # noqa: E402  the same question Claude and Codex were asked


HEADROOM_BYTES = 1 << 30  # a gigabyte a card, left for the activations of one photo
OFF_THE_CARDS = ("cpu", "disk", "meta")


def placement(cards: int, free_bytes: list[int], headroom: int = HEADROOM_BYTES):
    """Where the weights may go: the device map and the budget per card, from what each card has free now.

    One card keeps the plain `"cuda"` map and no budget, as before. Several cards ask transformers to spread
    the weights, each card offered what it has free less the headroom. A card with no room to speak of is
    refused by name rather than offered a few megabytes, which would push the rest of the model into host
    memory."""
    if cards < 1:
        raise SystemExit(f"--cards {cards}: at least one card is needed")
    if cards > len(free_bytes):
        raise SystemExit(f"--cards {cards}, but this job can see {len(free_bytes)} card(s): "
                         "CUDA_VISIBLE_DEVICES decides which, and the job asks for them")
    if cards == 1:
        return "cuda", None
    budget = {}
    for card in range(cards):
        room = free_bytes[card] - headroom
        if room < headroom:  # less than a gigabyte for weights: the card is busy or too small
            raise SystemExit(f"card {card} has {free_bytes[card] / 2**30:.1f} GB free, too little to hold a share "
                             f"of the weights once {headroom / 2**30:.0f} GB of headroom is kept; "
                             "wait for the card, or ask for other cards with CUDA_VISIBLE_DEVICES")
        budget[card] = f"{room // 2**20}MiB"
    return "auto", budget


def refuse_offload(device_map) -> None:
    """Refuse a load whose weights did not all fit on the cards.

    transformers answers a budget it cannot meet by putting layers in host memory or on disk. The run then
    works and takes hours per photo, which reads as a slow model rather than a wrong setup, so it is stopped
    here with the layers named."""
    if not isinstance(device_map, dict):
        return
    off = sorted(name for name, where in device_map.items() if str(where).lower() in OFF_THE_CARDS)
    if off:
        raise SystemExit(f"{len(off)} layer(s) did not fit on the cards and were put in host memory or on disk, "
                         f"first {off[:3]}: ask for more cards (--cards), or fewer bits (--bits 4)")


def load_model(model_id: str, bits: int, cards: int = 1):
    """The model and its dtype: half precision, or weights in 8 or 4 bits (bitsandbytes) for one too big for the card."""
    import torch
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16  # Turing emulates bf16, slowly
    quant = None
    if bits == 8:
        quant = BitsAndBytesConfig(load_in_8bit=True)
    elif bits == 4:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
    free = [torch.cuda.mem_get_info(card)[0] for card in range(torch.cuda.device_count())]
    device_map, budget = placement(cards, free)
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype, device_map=device_map,
                                                        max_memory=budget, quantization_config=quant)
    refuse_offload(getattr(model, "hf_device_map", None))
    if cards > 1:
        print(f"the weights sit on {len(set(model.hf_device_map.values()))} card(s)", flush=True)
    return model.eval(), dtype


def photos_to_ask(out: Path, all_photos: bool = False) -> list[str]:
    """The dishes to ask: those `estimates.csv` names, or with all_photos every dish in `img/` with a photo.

    A dish `estimates.csv` names without a photo is refused, as is a folder without `estimates.csv` unless
    all_photos: asking a different set from the one scored must never happen silently."""
    photos = {p.name for p in (out / "img").iterdir() if (p / "rgb.png").exists()}
    if all_photos:
        return sorted(photos)
    names = out / "estimates.csv"
    if not names.exists():
        raise SystemExit(f"{names} not found: it names the test dishes; pass --all-photos to ask every photo in img/")
    test = {row["dish"] for row in csv.DictReader(names.open())}
    missing = sorted(test - photos)
    if missing:
        raise SystemExit(f"{len(missing)} dishes in {names} have no img/<dish>/rgb.png, first {missing[:3]}")
    return sorted(test)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--bits", type=int, choices=[16, 8, 4], default=16)
    parser.add_argument("--cards", type=int, default=1,
                        help="how many of the job's cards to spread the weights over (a 32B model in 4 bits needs three 2080 Ti)")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--all-photos", action="store_true", help="ask every photo in img/, not only the dishes estimates.csv names")
    args = parser.parse_args()
    dishes = photos_to_ask(args.out, args.all_photos)
    todo = [d for d in dishes if not (args.out / "answers" / f"{d}.{args.name}.txt").exists()]
    print(f"{args.name}: {len(dishes)} photos, {len(todo)} to ask", flush=True)
    if not todo:
        return
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(args.model)
    model, dtype = load_model(args.model, args.bits, args.cards)
    question = PROMPT.format(where="")
    for dish in todo:
        image = Image.open(args.out / "img" / dish / "rgb.png").convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": question}]}]
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                               return_dict=True, return_tensors="pt").to(model.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
        start = time.time()
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        text = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        (args.out / "answers" / f"{dish}.{args.name}.txt").write_text(text + "\n")
        print(f"{dish} {time.time() - start:.1f}s {text.strip()[:120]!r}", flush=True)


if __name__ == "__main__":
    main()
