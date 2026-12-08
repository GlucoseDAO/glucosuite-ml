# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.5", "torchvision", "transformers>=4.57", "accelerate", "pillow", "num2words"]
# ///
"""Ask a small open vision-language model, one that could run on a phone, for the carbohydrates of food photos.

    uv run --script scripts/food_photo_vlm.py --out DIR --model Qwen/Qwen3-VL-2B-Instruct --name qwen3-vl-2b

DIR is the folder `food_photo_eval.py` filled: its photos in `img/<dish>/rgb.png` and its answers in
`answers/`. Each answer is written as `answers/<dish>.<name>.txt`, so `food_photo_eval.py --estimators NAME`
scores it beside Claude and Codex. An answer already there is not asked again. The model runs at half
precision on a GPU; a phone would run a 4-bit copy, which this does not measure.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, str(Path(__file__).parent))
from food_photo_eval import PROMPT  # noqa: E402  the same question Claude and Codex were asked


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    dishes = sorted(p.name for p in (args.out / "img").iterdir() if (p / "rgb.png").exists())
    todo = [d for d in dishes if not (args.out / "answers" / f"{d}.{args.name}.txt").exists()]
    print(f"{args.name}: {len(dishes)} photos, {len(todo)} to ask", flush=True)
    if not todo:
        return
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16  # Turing emulates bf16, slowly
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=dtype, device_map="cuda").eval()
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
            out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        text = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        (args.out / "answers" / f"{dish}.{args.name}.txt").write_text(text + "\n")
        print(f"{dish} {time.time() - start:.1f}s {text.strip()[:120]!r}", flush=True)


if __name__ == "__main__":
    main()
