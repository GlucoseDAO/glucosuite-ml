# /// script
# requires-python = ">=3.11"
# dependencies = ["av>=13", "pillow>=11", "requests>=2.32"]
# ///
"""One still frame per side camera of each Nutrition5k dish, without downloading the 192 GB of video.

    uv run --script scripts/food_n5k_side_frames.py --dishes N5K_DIR/img --out OUT_DIR [--workers 8]

Nutrition5k filmed every dish from the side with up to four cameras (A to D) as raw H.264 streams of about 40 MB
each (`imagery/side_angles/dish_ID/camera_X.h264` in the dataset's public bucket, CC BY 4.0). A raw stream starts
with a key frame, so the first few hundred kilobytes decode to a whole picture: this tool asks the server for the
first `--bytes` of each stream (an HTTP range request), decodes its first frame and keeps it as a JPEG. If that
many bytes do not hold a whole frame, it asks again for twice as many, up to `--max-bytes`.

`--dishes` is a folder whose subfolders are the dishes to fetch (`dish_ID`, as the overhead photos are kept), or a
text file with one dish id a line. `--rotate` turns every frame; it is off by default, since the rig's cameras are
not turned alike (in a sample, camera C showed the plate upside down and camera B upright).

Written to OUT_DIR: `dish_ID/camera_X.jpg` and `manifest.csv` (dish, camera, status, bytes, path), where status is
`ok`, `missing` (the bucket has no such stream: not every dish has all four cameras), `empty` (the stream is there
but holds no bytes, which the server answers with 416), `undecodable` (no whole frame
in `--max-bytes`) or `error: <kind>` (the request failed; run again to retry it). A run again skips every pair the
manifest already holds as `ok`, `missing` or `empty` and retries the rest. `photos.csv` (set `n5k_side`, id
`dish_ID/camera_X`, path) lists the frames for `food_encoder_embed.py --photos`.
"""
from __future__ import annotations

import argparse
import csv
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET = "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset/imagery/side_angles"
CAMERAS = ("A", "B", "C", "D")
FIELDS = ["dish", "camera", "status", "bytes", "path"]
DONE = {"ok", "missing", "empty"}


def stream_url(dish: str, camera: str) -> str:
    return f"{BUCKET}/{dish}/camera_{camera}.h264"


def first_frame(data: bytes, rotate: int = 0):
    """The first whole picture a raw H.264 stream's opening bytes decode to, as an RGB PIL image; None if none."""
    import av

    try:
        with av.open(io.BytesIO(data), format="h264") as box:
            for frame in box.decode(video=0):
                image = frame.to_image().convert("RGB")
                return image.rotate(rotate, expand=True) if rotate else image
    except av.error.FFmpegError:
        return None
    return None


def fetch_one(get, dish: str, camera: str, out: Path, first: int, most: int, rotate: int) -> dict:
    """Fetch, decode and keep one camera's frame. GET is `get(url, last_byte) -> (status_code, bytes)`."""
    row = {"dish": dish, "camera": camera, "status": "", "bytes": 0, "path": ""}
    size = first
    while True:
        try:
            code, data = get(stream_url(dish, camera), size - 1)
        except Exception as exc:  # the network's failure is recorded and retried by the next run, never dropped
            row["status"] = f"error: {type(exc).__name__}"
            return row
        if code == 404:
            row["status"] = "missing"
            return row
        if code == 416:  # the server holds the stream but it has no bytes to give: an empty video
            row["status"] = "empty"
            return row
        if code not in (200, 206):
            row["status"] = f"error: http {code}"
            return row
        row["bytes"] = len(data)
        image = first_frame(data, rotate)
        if image is not None:
            path = out / dish / f"camera_{camera}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            image.save(path, quality=92)
            row["status"], row["path"] = "ok", str(path)
            return row
        if code == 200 or size >= most:  # the whole stream came back, or the cap was reached: no frame in it
            row["status"] = "undecodable"
            return row
        size = min(size * 2, most)


def read_manifest(path: Path) -> dict[tuple[str, str], dict]:
    if not path.is_file():
        return {}
    with path.open(newline="") as fh:
        return {(r["dish"], r["camera"]): r for r in csv.DictReader(fh)}


def write_outputs(out: Path, rows: dict[tuple[str, str], dict]) -> None:
    ordered = [rows[k] for k in sorted(rows)]
    with (out / "manifest.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(ordered)
    with (out / "photos.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["set", "id", "path"])
        w.writeheader()
        for r in ordered:
            if r["status"] == "ok":
                w.writerow({"set": "n5k_side", "id": f"{r['dish']}/camera_{r['camera']}", "path": r["path"]})


def dish_list(source: Path) -> list[str]:
    if source.is_dir():
        dishes = [p.name for p in source.iterdir() if p.is_dir() and p.name.startswith("dish_")]
    else:
        dishes = [line.strip() for line in source.read_text().splitlines() if line.strip()]
    if not dishes:
        raise SystemExit(f"no dish in {source}")
    return sorted(set(dishes))


def http_get(url: str, last: int) -> tuple[int, bytes]:
    import requests  # reads http_proxy/https_proxy from the environment

    r = requests.get(url, headers={"Range": f"bytes=0-{last}"}, timeout=60)
    return r.status_code, r.content


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dishes", type=Path, required=True, help="folder of dish_ID subfolders, or a list file")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cameras", default=",".join(CAMERAS))
    parser.add_argument("--bytes", type=int, default=600_000, help="first request's size")
    parser.add_argument("--max-bytes", type=int, default=4_800_000)
    parser.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(args.out / "manifest.csv")
    todo = [(d, c) for d in dish_list(args.dishes) for c in args.cameras.split(",")
            if rows.get((d, c), {}).get("status") not in DONE]
    print(f"{len(todo)} streams to fetch, {len(rows)} in the manifest already", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(fetch_one, http_get, d, c, args.out, args.bytes, args.max_bytes, args.rotate)
                for d, c in todo]
        for k, job in enumerate(jobs, 1):
            r = job.result()
            rows[(r["dish"], r["camera"])] = r
            if k % 500 == 0:
                write_outputs(args.out, rows)
                print(f"{k}/{len(todo)}", flush=True)
    write_outputs(args.out, rows)
    counts: dict[str, int] = {}
    for r in rows.values():
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print({k: counts[k] for k in sorted(counts)})


if __name__ == "__main__":
    main()
