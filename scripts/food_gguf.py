# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface_hub>=1.0"]
# ///
"""Ask a vision model published only as GGUF (llama.cpp) the food questions, as it is.

    uv run --script scripts/food_gguf.py --out DIR --cli PATH/llama-mtmd-cli --repo Doses-AI/boba-0.8b-food-GGUF \
        --model sift-f16.gguf --mmproj sift-mmproj-f16.gguf --name boba-0.8b

DIR is a test folder as `food_photo_eval.py` lays it out. Each photo gets the two questions the other models
got: the direct one (`answers/<dish>.<NAME>.txt`, scored by `food_photo_eval.py`) and the ingredient list
(`answers/<dish>.<NAME>-free.txt`, scored by `food_ingredients_table.py --score NAME`). Greedy, one photo at
a time; llama-mtmd-cli runs on the CPU unless it was built with a GPU backend.
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from food_ingredients_table import FREE  # noqa: E402
from food_photo_eval import PROMPT  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mmproj", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download
    model = hf_hub_download(args.repo, args.model)
    mmproj = hf_hub_download(args.repo, args.mmproj)
    threads = str(len(os.sched_getaffinity(0)))
    test = sorted({row["dish"] for row in csv.DictReader((args.out / "estimates.csv").open())})
    questions = {f"{args.name}.txt": PROMPT.format(where=""), f"{args.name}-free.txt": FREE}
    for dish in test:
        for suffix, question in questions.items():
            path = args.out / "answers" / f"{dish}.{suffix}"
            if path.exists():
                continue
            start = time.time()
            run = subprocess.run([str(args.cli), "-m", model, "--mmproj", mmproj, "--image", str(args.out / "img" / dish / "rgb.png"),
                                  "-p", question, "-n", str(args.max_new_tokens), "--temp", "0", "--seed", "42",
                                  "-t", threads, "--jinja", "--no-warmup"],
                                 capture_output=True, text=True, timeout=1800)
            path.write_text(run.stdout + ("\n" + run.stderr[-2000:] if run.returncode else ""))
            print(f"{dish} {suffix} {time.time() - start:.0f}s rc={run.returncode} {run.stdout.strip()[:100]!r}", flush=True)


if __name__ == "__main__":
    main()
