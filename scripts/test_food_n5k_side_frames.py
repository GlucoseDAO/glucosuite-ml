import csv
import io

import pytest

av = pytest.importorskip("av")
np = pytest.importorskip("numpy")


def h264(frames: int = 3, width: int = 64, height: int = 48) -> bytes:
    """A real raw H.264 stream, its frames grey levels 0, 80, 160."""
    buf = io.BytesIO()
    box = av.open(buf, "w", format="h264")
    stream = box.add_stream("libx264", rate=5)
    stream.codec_context.width, stream.codec_context.height, stream.codec_context.pix_fmt = width, height, "yuv420p"
    for k in range(frames):
        for packet in stream.encode(av.VideoFrame.from_ndarray(np.full((height, width, 3), k * 80, np.uint8),
                                                               format="rgb24")):
            box.mux(packet)
    for packet in stream.encode():
        box.mux(packet)
    box.close()
    return buf.getvalue()


def server(stream: bytes, code_for_whole: int = 206):
    """A GET that serves the opening bytes asked for, as the bucket does, and records each request's size."""
    asked = []

    def get(url, last):
        asked.append(last + 1)
        part = stream[:last + 1]
        return (200 if len(part) == len(stream) else code_for_whole), part
    return get, asked


def test_the_first_frame_of_a_stream_is_kept_and_its_bytes_counted(tmp_path):
    from food_n5k_side_frames import fetch_one
    stream = h264()
    get, asked = server(stream)
    row = fetch_one(get, "dish_1", "C", tmp_path, first=len(stream) * 4, most=len(stream) * 8, rotate=0)
    assert row["status"] == "ok" and row["bytes"] == len(stream) and asked == [len(stream) * 4]
    from PIL import Image
    image = Image.open(row["path"])
    assert image.size == (64, 48) and np.asarray(image.convert("L")).max() < 20  # the first frame, the black one


def test_too_few_bytes_are_asked_for_again_doubled_until_a_frame_decodes(tmp_path):
    from food_n5k_side_frames import fetch_one
    stream = h264()
    get, asked = server(stream)
    row = fetch_one(get, "dish_1", "A", tmp_path, first=16, most=len(stream) * 8, rotate=0)
    assert row["status"] == "ok"
    assert asked == [16 * 2 ** k for k in range(len(asked))] and asked[-2] < len(stream)


def test_a_stream_with_no_whole_frame_under_the_cap_is_undecodable(tmp_path):
    from food_n5k_side_frames import fetch_one
    get, asked = server(h264())
    row = fetch_one(get, "dish_1", "A", tmp_path, first=8, most=32, rotate=0)
    assert row["status"] == "undecodable" and asked == [8, 16, 32] and row["path"] == ""


def test_missing_streams_and_failed_requests_are_told_apart(tmp_path):
    from food_n5k_side_frames import fetch_one

    def gone(url, last):
        return 404, b""

    def refused(url, last):
        return 403, b""

    def broken(url, last):
        raise ConnectionError("proxy down")

    def empty(url, last):
        return 416, b""
    rows = [fetch_one(g, "dish_1", "B", tmp_path, 100, 200, 0) for g in (gone, refused, broken, empty)]
    assert [r["status"] for r in rows] == ["missing", "error: http 403", "error: ConnectionError", "empty"]


def test_a_second_run_keeps_ok_and_missing_and_lists_only_ok_frames(tmp_path):
    from food_n5k_side_frames import DONE, read_manifest, write_outputs
    rows = {("dish_2", "A"): {"dish": "dish_2", "camera": "A", "status": "ok", "bytes": 9, "path": "p2"},
            ("dish_1", "B"): {"dish": "dish_1", "camera": "B", "status": "missing", "bytes": 0, "path": ""},
            ("dish_1", "A"): {"dish": "dish_1", "camera": "A", "status": "error: http 503", "bytes": 0, "path": ""}}
    write_outputs(tmp_path, rows)
    again = read_manifest(tmp_path / "manifest.csv")
    assert set(again) == set(rows)
    assert {k for k, r in again.items() if r["status"] not in DONE} == {("dish_1", "A")}
    with (tmp_path / "photos.csv").open(newline="") as fh:
        assert list(csv.DictReader(fh)) == [{"set": "n5k_side", "id": "dish_2/camera_A", "path": "p2"}]
