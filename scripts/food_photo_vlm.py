# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.5", "torchvision", "transformers>=4.57", "accelerate", "bitsandbytes", "pillow", "num2words"]
# ///
"""Ask a small open vision-language model, one that could run on a phone, for the carbohydrates of food photos.

    uv run --script scripts/food_photo_vlm.py --out DIR --model Qwen/Qwen3-VL-2B-Instruct --name qwen3-vl-2b

DIR is the folder `food_photo_eval.py` filled: its photos in `img/<dish>/rgb.png` and its answers in
`answers/`. Each answer is written as `answers/<dish>.<name>.txt`, so `food_photo_eval.py --estimators NAME`
scores it beside Claude and Codex. An answer already there is not asked again. The model runs at half
precision on a GPU (--bits 8 or 4 for a model too big for the card); a phone would run a 4-bit copy, which this
does not measure. --max-new-tokens gives a model that reasons before it answers room to finish.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor

sys.path.insert(0, str(Path(__file__).parent))
from food_photo_eval import PROMPT  # noqa: E402  the same question Claude and Codex were asked


def load_model(model_id: str, bits: int):
    """The model and its dtype: half precision, or weights in 8 or 4 bits (bitsandbytes) for one too big for the card."""
    import torch
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16  # Turing emulates bf16, slowly
    quant = None
    if bits == 8:
        quant = BitsAndBytesConfig(load_in_8bit=True)
    elif bits == 4:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype, device_map="cuda", quantization_config=quant)
    return model.eval(), dtype


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--bits", type=int, choices=[16, 8, 4], default=16)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    dishes = sorted(p.name for p in (args.out / "img").iterdir() if (p / "rgb.png").exists())
    todo = [d for d in dishes if not (args.out / "answers" / f"{d}.{args.name}.txt").exists()]
    print(f"{args.name}: {len(dishes)} photos, {len(todo)} to ask", flush=True)
    if not todo:
        return
    processor = AutoProcessor.from_pretrained(args.model)
    model, dtype = load_model(args.model, args.bits)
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
