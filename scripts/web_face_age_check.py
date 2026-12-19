# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["playwright==1.57.0", "onnxruntime==1.31.1", "numpy>=1.26,<2", "pillow", "huggingface_hub"]
# ///
"""Checks web/face-age.html in a headless Chromium against the Python path the models were scored with.

    uv run --script scripts/web_face_age_check.py --appa APPA_DIR --out OUT_DIR [--faces 12] [--proxy URL]

APPA_DIR is APPA-REAL as released (`test/*.jpg_face.jpg`, `test/*.jpg`, `gt_avg_test.csv`). The page is served from
localhost, reads the model list and the models from huggingface.co, and runs them with onnxruntime-web (WebAssembly in
a headless browser). For each face-age model the page finds:

- the same face crops through the page's preparation (canvas resize, centre crop) and through Python's
  (`faceage_package_dinov3.app_pixels`: Pillow bilinear, centre crop), each run by its own onnxruntime on the same
  ONNX file at the same commit; the largest difference in years is reported, and refused above --tol;
- the whole camera path once: a full APPA-REAL photo (not a face crop) played as the browser's camera, the page's face
  finder, every model reading each frame; each model's median reported beside its Python age of the dataset's face
  crop; refused if a model gives no reading, if the big number is not the average of the models' medians, or if the
  line over time stays empty.

Writes OUT_DIR/web_check.json. Exit 1 on a refusal, with every reason printed.
"""
from __future__ import annotations

import argparse
import csv
import functools
import http.server
import json
import os
import sys
import threading
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
PAGE = "face-age.html"  # under web/; --page names another, as the break check does


def app_pixels(img: Image.Image, resize_short: int, crop: int) -> np.ndarray:
    """What GlucoPhone feeds an `image` model (as faceage_package_dinov3.app_pixels): short side to resize_short
    (bilinear), centre crop x crop, RGB in [0, 1], channels first."""
    w, h = img.size
    s = resize_short / min(w, h)
    img = img.convert("RGB").resize((max(resize_short, round(w * s)), max(resize_short, round(h * s))),
                                    Image.BILINEAR)
    w, h = img.size
    left, top = (w - crop) // 2, (h - crop) // 2
    img = img.crop((left, top, left + crop, top + crop))
    return (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]


def write_y4m(photo: Path, path: Path, width: int = 1280, height: int = 720, frames: int = 20) -> None:
    """The photo, letterboxed into a camera frame, as a YUV4MPEG2 file Chromium plays as its fake camera."""
    img = Image.open(photo).convert("RGB")
    k = min(width / img.width, height / img.height)  # fills the frame's height, as a face before a laptop does
    img = img.resize((round(img.width * k), round(img.height * k)), Image.BILINEAR)
    frame = Image.new("RGB", (width, height))
    frame.paste(img, ((width - img.width) // 2, (height - img.height) // 2))
    y, u, v = frame.convert("YCbCr").split()
    # Pillow's YCbCr is full range; Chromium reads the file as limited range (16..235, 16..240): squeeze it
    y = np.asarray(y, dtype=np.float32) * 219 / 255 + 16
    u, v = (np.asarray(c.resize((width // 2, height // 2), Image.BILINEAR), dtype=np.float32) for c in (u, v))
    u, v = ((c - 128) * 224 / 255 + 128 for c in (u, v))
    body = b"".join(np.clip(np.rint(c), 0, 255).astype(np.uint8).tobytes() for c in (y, u, v))
    with path.open("wb") as f:
        f.write(f"YUV4MPEG2 W{width} H{height} F10:1 Ip A1:1 C420jpeg\n".encode())
        for _ in range(frames):
            f.write(b"FRAME\n" + body)


def serve(directory: Path) -> tuple[http.server.ThreadingHTTPServer, int]:
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

    handler = functools.partial(Quiet, directory=str(directory))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--appa", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--faces", type=int, default=12)
    ap.add_argument("--tol", type=float, default=1.5, help="years, page against Python, per face")
    ap.add_argument("--page", default=PAGE, help="a page under web/")
    ap.add_argument("--proxy", default=os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY"))
    a = ap.parse_args()

    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from playwright.sync_api import sync_playwright

    test = a.appa / "test"
    rows = list(csv.DictReader((a.appa / "gt_avg_test.csv").open()))
    rows = [r for r in rows if (test / f"{r['file_name']}_face.jpg").exists() and (test / r["file_name"]).exists()]
    if len(rows) < a.faces:
        sys.exit(f"refused: {len(rows)} APPA-REAL test faces under {test}, {a.faces} asked")
    rows = rows[:: max(1, len(rows) // a.faces)][: a.faces]
    a.out.mkdir(parents=True, exist_ok=True)

    problems: list[str] = []
    report: dict = {"page": f"web/{a.page}", "faces": len(rows), "tol_years": a.tol, "models": {}}
    srv, port = serve(WEB)
    # the faces go to the page from the same server, by a link in a scratch folder under web/ that is removed after
    scratch = WEB / ".check"
    scratch.mkdir(exist_ok=True)
    try:
        for r in rows:
            link = scratch / f"{r['file_name']}_face.jpg"
            if not link.exists():
                link.symlink_to(test / f"{r['file_name']}_face.jpg")
        cam = a.out / "camera.y4m"
        write_y4m(test / rows[0]["file_name"], cam)
        args = ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
                f"--use-file-for-fake-video-capture={cam}"]
        with sync_playwright() as p:
            if a.proxy:  # Chromium's own flags: Playwright's proxy option sent the page's localhost through the proxy
                args += [f"--proxy-server={a.proxy}", "--proxy-bypass-list=127.0.0.1;localhost"]
            browser = p.chromium.launch(args=args)
            ctx = browser.new_context(permissions=["camera"])
            page = ctx.new_page()
            logs: list[str] = []
            page.on("console", lambda m: logs.append(f"{m.type}: {m.text}"))
            page.on("response", lambda r: r.status >= 400 and logs.append(f"error: {r.status} {r.url}"))
            page.goto(f"http://127.0.0.1:{port}/{a.page}")
            try:  # the module waits on its imports from the CDN before it defines the hook
                page.wait_for_function("() => window.faceAge", timeout=120_000)
            except Exception:
                sys.exit("refused: the page never started; its console:\n" + "\n".join(logs))
            models = page.evaluate("() => window.faceAge.ready")
            report["models_found"] = models
            if not models:
                problems.append("the page found no face-age model on the Hub")
            for mid in models:
                provider = page.evaluate("(id) => window.faceAge.provider(id)", mid)
                m = page.evaluate("(id) => { const m = window.faceAge.state.models.find(m => m.id === id);"
                                  " return {sha: m.sha, manifest: m.manifest}; }", mid)
                inp = m["manifest"]["input"]
                onnx = hf_hub_download(mid, m["manifest"]["file"], revision=m["sha"])
                sess = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
                per = []
                for r in rows:
                    name = f"{r['file_name']}_face.jpg"
                    web = page.evaluate("([u, id]) => window.faceAge.ageOfSquare(u, id)", [f".check/{name}", mid])
                    x = app_pixels(Image.open(test / name), inp["resize_short"], inp["crop"])
                    py = float(sess.run(None, {sess.get_inputs()[0].name: x})[0].ravel()[0])
                    per.append({"file": r["file_name"], "real_age": float(r["real_age"]), "python": round(py, 2),
                                "page": round(web, 2), "diff": round(web - py, 2)})
                worst = max(abs(q["diff"]) for q in per)
                if worst > a.tol:
                    problems.append(f"{mid}: page and Python differ by {worst:.2f} years on one face (tol {a.tol})")
                report["models"][mid] = {
                    "sha": m["sha"], "provider": provider, "worst_diff_years": worst,
                    "mean_abs_diff_years": round(float(np.mean([abs(q["diff"]) for q in per])), 3), "faces": per}
            # the camera: every model reads each frame; wait for 5 readings of each, then read what the page shows
            page.click("#start")
            try:
                page.wait_for_function("(ids) => ids.every(id => window.faceAge.readings(id).length >= 5)",
                                       arg=models, timeout=180_000)
            except Exception:
                problems.append(f"fewer than 5 camera readings of each model in 3 min; status: "
                                f"{page.text_content('#status')!r}; console: {logs[-5:]}")
            shown = page.text_content("#age")
            status = page.text_content("#status")
            trend = page.evaluate("() => window.faceAge.state.trend.length")
            each = {}
            for mid in models:
                readings = page.evaluate("(id) => window.faceAge.readings(id)", mid)
                cam_age = float(np.median(readings)) if readings else None
                if cam_age is None:
                    problems.append(f"{mid}: no camera reading ({status})")
                each[mid] = cam_age
                report["models"][mid]["camera"] = {
                    "photo": rows[0]["file_name"], "real_age": float(rows[0]["real_age"]),
                    "python_on_face_crop": report["models"][mid]["faces"][0]["python"], "page_median": cam_age,
                    "readings": [round(v, 2) for v in readings]}
            page.click("#stop")
            known = [v for v in each.values() if v is not None]
            avg = float(np.mean(known)) if known else None
            # the big number is the average of the models' medians, rounded
            if avg is not None and shown != str(round(avg)) and abs(float(shown) - avg) > 1:
                problems.append(f"the page shows {shown} as the average; the models' medians average {avg:.2f}")
            if trend < 2:
                problems.append(f"the line over time has {trend} points after the readings")
            report["camera"] = {"shown_average": shown, "models_average": avg, "trend_points": trend,
                                "status": status}
            report["console_errors"] = [l for l in logs if l.startswith("error")]
            browser.close()
    finally:
        srv.shutdown()
        for f in scratch.iterdir():
            f.unlink()
        scratch.rmdir()
        (a.out / "camera.y4m").unlink(missing_ok=True)
    report["problems"] = problems
    (a.out / "web_check.json").write_text(json.dumps(report, indent=1))
    summary = {mid: {k: v[k] for k in ("provider", "worst_diff_years", "mean_abs_diff_years")} |
               {"camera": v.get("camera", {}).get("page_median"),
                "crop_python": v.get("camera", {}).get("python_on_face_crop")}
               for mid, v in report["models"].items()} | {"camera": report.get("camera")}
    print(json.dumps(summary, indent=1))
    for pr in problems:
        print("refused:", pr, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
