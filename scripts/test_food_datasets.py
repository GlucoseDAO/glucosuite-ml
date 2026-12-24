"""Tests of food_datasets: the real list, downloads from a local web server, the disk state and the document."""
import hashlib
import http.server
import json
import threading
from functools import partial

import pytest
import requests

import food_datasets as fd


def test_the_real_list_is_valid_and_ids_and_dirs_are_unique():
    sets = fd.load()
    assert len({d.id for d in sets}) == len(sets) == len({d.dir for d in sets})


def test_a_broken_list_is_refused_with_every_problem(tmp_path):
    good = {k: "x" for k in fd.REQUIRED} | {"labels": "masks", "route": "manual", "role": "candidate",
                                             "url": "https://a", "dir": "a", "id": "a"}

    def entry(d):
        return "[[dataset]]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in d.items())

    p = tmp_path / "l.toml"
    p.write_text(entry(good) + entry(good | {"labels": "guessed", "dir": "/abs"}) + entry({"id": "c"}))
    with pytest.raises(ValueError) as e:
        fd.load(p)
    msg = str(e.value)
    assert "id used twice" in msg and "'guessed'" in msg and "under the food root" in msg and "c: missing" in msg
    p.write_text(entry(good))
    assert [d.id for d in fd.load(p)] == ["a"]


@pytest.fixture
def server(tmp_path):
    served = tmp_path / "served"
    served.mkdir()
    handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(served))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield served, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_download_checks_size_and_md5_and_restarts_when_the_range_is_ignored(server, tmp_path, monkeypatch):
    monkeypatch.delenv("http_proxy", raising=False)
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    served, base = server
    body = bytes(range(256)) * 5000
    (served / "a.bin").write_bytes(body)
    out = tmp_path / "out"
    out.mkdir()
    s = requests.Session()
    s.trust_env = False
    good = hashlib.md5(body).hexdigest()
    # A part file left by an earlier run; this server ignores Range, so the download starts again.
    (out / "a.bin.part").write_bytes(b"junk")
    r = fd.download(s, f"{base}/a.bin", out / "a.bin", checksum=good)
    assert (out / "a.bin").read_bytes() == body and r == {"file": "a.bin", "bytes": len(body), "md5": good}
    with pytest.raises(fd.Refused, match="md5"):
        fd.download(s, f"{base}/a.bin", out / "b.bin", checksum="0" * 32)
    assert not (out / "b.bin").exists() and not (out / "b.bin.part").exists()
    with pytest.raises(fd.Refused, match="expected"):
        fd.download(s, f"{base}/a.bin", out / "c.bin", size=len(body) + 1)
    with pytest.raises(fd.Refused, match="404"):
        fd.download(s, f"{base}/missing.bin", out / "d.bin")


def test_routes_this_tool_does_not_take_are_refused_with_the_page(tmp_path):
    d = next(x for x in fd.load() if x.route == "manual")
    with pytest.raises(fd.Refused, match="open https?://"):
        fd.fetch(d, tmp_path)
    assert not (tmp_path / d.dir).exists()


def test_status_tells_fetched_from_on_disk_from_missing(tmp_path):
    sets = fd.load()[:3]
    (tmp_path / sets[0].dir).mkdir(parents=True)
    (tmp_path / sets[0].dir / "x").write_bytes(b"12345")
    (tmp_path / sets[0].dir / fd.RECORD).write_text(json.dumps({"fetched": "2026-12-23T10:00:00+00:00"}))
    (tmp_path / sets[1].dir).mkdir(parents=True)
    (tmp_path / sets[1].dir / "y").write_bytes(b"1")
    got = [fd.status(d, tmp_path)["state"] for d in sets]
    assert got == ["fetched", "on disk", "not on disk"]
    assert fd.status(sets[0], tmp_path)["when"] == "2026-12-23"


def test_the_document_has_every_set_once_in_well_formed_tables(tmp_path):
    sets = fd.load()
    text = fd.render(sets, {d.id: fd.status(d, tmp_path) for d in sets})
    rows = [ln for ln in text.splitlines() if ln.startswith("| [")]
    assert len(rows) == len(sets)
    assert all(ln.count(" | ") == 7 for ln in rows)
    for d in sets:
        assert sum(f"[{d.name}]({d.url})" in r for r in rows) == 1
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("| Dataset |"):
            assert lines[i - 1] == ""


def test_a_zip_is_unpacked_once_and_a_member_escaping_its_folder_is_refused(tmp_path):
    import zipfile

    good = tmp_path / "set.zip"
    with zipfile.ZipFile(good, "w") as z:
        z.writestr("img/a.jpg", b"jpeg")
        z.writestr("labels.csv", b"id,grams\na,12\n")
    out = fd.unpack(good)
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == [
        ".unpacked", "img/a.jpg", "labels.csv"]
    (out / "labels.csv").write_text("edited")
    assert fd.unpack(good) == out and (out / "labels.csv").read_text() == "edited"  # not unpacked twice
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../escape.txt", b"x")
    with pytest.raises(fd.Refused, match="outside"):
        fd.unpack(bad)
    assert not (tmp_path / "escape.txt").exists()
    plain = tmp_path / "notes.txt"
    plain.write_text("not a zip")
    assert fd.unpack(plain) is None


def test_a_listed_sha256_must_match_the_fetched_file(tmp_path):
    from dataclasses import replace

    body = b"weighed meals"
    (tmp_path / "set.zip").write_bytes(body)
    good = hashlib.sha256(body).hexdigest()
    ds = replace(fd.load()[0], sha256={"set.zip": good})
    files = [{"file": "set.zip", "bytes": len(body)}]
    fd.check_sha256(ds, tmp_path, files)
    assert files[0]["sha256"] == good
    with pytest.raises(fd.Refused, match="another sha256"):
        fd.check_sha256(replace(ds, sha256={"set.zip": "0" * 64}), tmp_path, [{"file": "set.zip"}])
    with pytest.raises(fd.Refused, match="not fetched"):
        fd.check_sha256(replace(ds, sha256={"other.zip": good}), tmp_path, files)


def _kaggle_set(ref):
    real = next(x for x in fd.load() if x.route == "kaggle")
    from dataclasses import replace
    return replace(real, ref=ref, dir="kaggle-test")


def _fake_cli(tmp_path, body: str) -> str:
    """A stand-in for the kaggle CLI: a small Python program given the same arguments."""
    prog = tmp_path / "fake_kaggle.py"
    prog.write_text(body)
    import sys
    return f"{sys.executable} {prog}"


def test_kaggle_parts_are_downloaded_unpacked_and_recorded(tmp_path, monkeypatch):
    cli = _fake_cli(tmp_path, '''
import sys, zipfile, pathlib
args = sys.argv[1:]
slug, dest = args[args.index("-d") + 1], pathlib.Path(args[args.index("-p") + 1])
with zipfile.ZipFile(dest / (slug.split("/")[1] + ".zip"), "w") as z:
    z.writestr("scene_0000/0000_viewport_1.png", slug)
''')
    monkeypatch.setenv("KAGGLE_CLI", cli)
    monkeypatch.setenv("KAGGLE_API_TOKEN", "x")
    ds = _kaggle_set(["owner/part-a", "owner/part-b"])
    rec = fd.fetch(ds, tmp_path)
    assert {f["file"] for f in rec["files"]} == {"part-a.zip", "part-b.zip"}
    for part in ("part-a", "part-b"):
        got = (tmp_path / "kaggle-test" / part / "scene_0000" / "0000_viewport_1.png").read_text()
        assert got == f"owner/{part}"
    assert all(f["bytes"] == (tmp_path / "kaggle-test" / f["file"]).stat().st_size for f in rec["files"])
    assert json.loads((tmp_path / "kaggle-test" / fd.RECORD).read_text())["ref"] == ["owner/part-a", "owner/part-b"]


def test_kaggle_without_a_token_or_with_a_failing_cli_is_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(fd.Refused, match="no Kaggle token"):
        fd.fetch(_kaggle_set("owner/part-a"), tmp_path)
    monkeypatch.setenv("KAGGLE_API_TOKEN", "x")
    monkeypatch.setenv("KAGGLE_CLI", _fake_cli(tmp_path, 'import sys; print("403 Forbidden", file=sys.stderr); sys.exit(1)'))
    with pytest.raises(fd.Refused, match="exited 1: 403 Forbidden"):
        fd.fetch(_kaggle_set("owner/part-a"), tmp_path)
    monkeypatch.setenv("KAGGLE_CLI", _fake_cli(tmp_path, 'pass'))
    with pytest.raises(fd.Refused, match="no readable zip"):
        fd.fetch(_kaggle_set("owner/part-a"), tmp_path)


def test_a_kaggle_ref_must_be_a_slug_or_a_list_of_slugs(tmp_path):
    text = fd.LIST.read_text()
    bad = text.replace('ref = "nutritionverse/nutritionverse-real"', 'ref = []', 1)
    p = tmp_path / "list.toml"
    p.write_text(bad)
    with pytest.raises(ValueError, match="route kaggle needs ref"):
        fd.load(p)
