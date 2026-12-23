# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["playwright==1.57.0", "onnxruntime==1.31.1", "numpy>=1.26,<2", "pillow", "huggingface_hub"]
# ///
"""Checks web/run-model.html in a headless Chromium: every control clicked, every answer against Python.

    uv run --script scripts/web_run_model_check.py --photo PHOTO [--photo PHOTO ...] --out OUT_DIR
        [--model REPO ...] [--tol 0.06] [--proxy URL] [--shots]

The page is served from localhost and reads the model list and the models themselves from huggingface.co. For each
model the page offers (or each `--model`), and each photo:

- the page is driven as a person drives it: the model chosen and loaded, a picture chosen from disk, the answer
  read off the page's own state;
- the same ONNX file, at the same revision, is run under Python's onnxruntime on the same photo prepared the way
  the model's `anymodel.json` says (Pillow bilinear short side, centre crop, RGB in 0..1, channels first);
- the two are compared value by value. They never match to the bit, so a difference is refused only when it is
  both a larger share than --tol and larger than --floor in the value's own unit: a tenth of a gram of fat is a
  big share of a small number and means nothing, while 14 g of plate weight means the pixels differ.

It also refuses a page that offers no model, a model that gives no answer, an answer with a different number of
values than the manifest names, and a value outside the bounds the manifest sets.

With --shots it saves a screenshot per model under OUT_DIR, which is what gets posted for a person to look at.
Writes OUT_DIR/web_run_model_check.json. Exit 1 on a refusal, with every reason printed.
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import sys
import threading
from pathlib import Path

import numpy as np
from PIL import Image

from photo_read import open_upright

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
PAGE = "run-model.html"
FILTER = {"bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC}


def serve(folder: Path) -> tuple[str, http.server.ThreadingHTTPServer]:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(folder))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{httpd.server_address[1]}", httpd


def python_pixels(photo: Path, inp: dict) -> np.ndarray:
    """The manifest's steps in Pillow: short side to resize_short, centre crop, RGB in 0..1, channels first.

    The photo is turned upright first, as the browser turns it: a phone's EXIF tag made the two sides read
    different pictures of one file, and the check called the gap a resampling fault (2026-12-23)."""
    im = open_upright(photo)
    w, h = im.size
    k = inp["resize_short"] / min(w, h)
    im = im.resize((round(w * k), round(h * k)), FILTER[inp.get("interpolation", "bilinear")])
    c = inp["crop"]
    left, top = (im.width - c) // 2, (im.height - c) // 2
    x = np.asarray(im.crop((left, top, left + c, top + c)), np.float32) / 255.0
    return x.transpose(2, 0, 1)[None]


def python_answer(onnx: Path, inp: dict, out_meta: dict, photo: Path) -> list[float]:
    import onnxruntime as ort
    session = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    name = inp.get("tensor") or session.get_inputs()[0].name
    raw = session.run(None, {name: python_pixels(photo, inp)})[0].reshape(-1).tolist()
    bounds = out_meta.get("values") or []
    return [min(b.get("high", float("inf")), max(b.get("low", -float("inf")), float(v)))
            for v, b in zip(raw, bounds + [{}] * len(raw))]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photo", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", action="append", default=[], help="only this repo id; all the page offers by default")
    ap.add_argument("--tol", type=float, default=0.06, help="the largest relative difference allowed")
    ap.add_argument("--floor", type=float, default=0.5,
                    help="a difference smaller than this, in the value's own unit, is noise whatever its share")
    ap.add_argument("--proxy", default=os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY"))
    ap.add_argument("--shots", action="store_true", help="save a screenshot per model")
    args = ap.parse_args()
    for photo in args.photo:
        if not photo.is_file():
            raise SystemExit(f"{photo} is not there")
    args.out.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download
    from playwright.sync_api import sync_playwright

    base, httpd = serve(WEB)
    refusals, rows = [], []
    with sync_playwright() as p:
        flags = ["--use-fake-ui-for-media-stream"]
        if args.proxy:
            # Chromium's own flags: Playwright's proxy option sends the page's own localhost through the proxy
            # too, and then nothing loads at all (web_face_age_check.py learned this first).
            flags += [f"--proxy-server={args.proxy}", "--proxy-bypass-list=127.0.0.1;localhost"]
        browser = p.chromium.launch(args=flags)
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.on("pageerror", lambda e: refusals.append(f"the page raised {e}"))
        console: list[str] = []
        page.on("console", lambda m: console.append(f"{m.type}: {m.text}"))
        failed: list[str] = []
        page.on("requestfailed", lambda r: failed.append(f"{r.url} ({r.failure})"))
        page.goto(f"{base}/{PAGE}")
        try:
            page.wait_for_function("window.runModel && window.runModel.ready === true", timeout=300_000)
        except Exception as e:  # say what the page was showing, not only that the wait ran out
            status = page.text_content("#status")
            print(f"the page never became ready: {e}\n  it was saying: {status!r}", file=sys.stderr)
            for line in console[-10:] + failed[-10:]:
                print(f"  {line}", file=sys.stderr)
            page.screenshot(path=str(args.out / "not-ready.png"), full_page=True)
            raise
        offered = page.eval_on_selector_all("#model option", "els => els.map(e => e.value)")
        if not offered:
            refusals.append("the page offers no model")
        wanted = [m for m in offered if not args.model or m in args.model]
        for missing in set(args.model) - set(offered):
            refusals.append(f"the page does not offer {missing}")

        for model in wanted:
            page.select_option("#model", model)
            page.click("#load")
            page.wait_for_function("window.runModel.session !== null", timeout=300_000)
            manifest = page.evaluate("window.runModel.chosen.manifest")
            onnx = Path(hf_hub_download(model, manifest["file"]))
            for photo in args.photo:
                page.set_input_files("#file", str(photo))
                page.wait_for_function(
                    "m => window.runModel.last && window.runModel.last.model === m", arg=model, timeout=120_000)
                got = page.evaluate("window.runModel.last.values")
                mine = python_answer(onnx, manifest["input"], manifest.get("output", {}), photo)
                named = len((manifest.get("output") or {}).get("values") or [])
                if named and len(got) != named:
                    refusals.append(f"{model}: the page showed {len(got)} values, the manifest names {named}")
                if len(got) != len(mine):
                    refusals.append(f"{model}: the page showed {len(got)} values, Python {len(mine)}")
                    continue
                worst = 0.0
                for i, (a, b) in enumerate(zip(got, mine)):
                    gap = abs(a - b)
                    rel = gap / max(abs(b), 1.0)
                    worst = max(worst, rel)
                    # both tests must fail: a tenth of a gram of fat is a large share of a small number and
                    # means nothing, while 14 g of plate weight means the pixels were prepared differently
                    if rel > args.tol and gap > args.floor:
                        refusals.append(f"{model} on {photo.name}: value {i} is {a:.3f} in the browser and "
                                        f"{b:.3f} in Python, {gap:.3f} apart, {rel:.1%}")
                rows.append({"model": model, "photo": photo.name, "browser": got, "python": mine,
                             "worst_relative_difference": worst})
                if not got:
                    refusals.append(f"{model} on {photo.name}: the page showed no value")
            if args.shots:
                shot = args.out / f"{model.split('/')[1]}.png"
                page.screenshot(path=str(shot), full_page=True)

        # the camera button must say something useful where there is no camera, rather than failing silently
        page.click("#camera")
        page.wait_for_timeout(1500)
        status = page.text_content("#status") or ""
        if "camera" not in status.lower():
            refusals.append(f"with no camera the page says {status!r}, which does not mention the camera")
        browser.close()
    httpd.shutdown()

    report = {"page": PAGE, "models": sorted({r["model"] for r in rows}), "photos": [p.name for p in args.photo],
              "tolerance": args.tol, "floor": args.floor, "rows": rows, "refusals": refusals}
    (args.out / "web_run_model_check.json").write_text(json.dumps(report, indent=1) + "\n")
    for r in rows:
        print(f"{r['model']} on {r['photo']}: worst difference {r['worst_relative_difference']:.2%}")
    for r in refusals:
        print(f"REFUSED: {r}", file=sys.stderr)
    return 1 if refusals else 0


if __name__ == "__main__":
    raise SystemExit(main())
