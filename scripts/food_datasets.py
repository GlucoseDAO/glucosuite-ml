# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface_hub>=0.34", "requests>=2.32", "gdown>=5.2"]
# ///
"""The food datasets we know of: check the list, fetch an open one, say what is on disk, write the document.

    uv run --script scripts/food_datasets.py check
    uv run --script scripts/food_datasets.py status --root FOOD_DIR
    uv run --script scripts/food_datasets.py fetch --root FOOD_DIR ID [ID ...]
    uv run --script scripts/food_datasets.py doc --root FOOD_DIR [--out docs/food/FOOD_DATASETS.md]

The list is `scripts/food_datasets.toml` (its header names the fields); facts are edited there, never in the
document, which `doc` writes from it. FOOD_DIR is the data area's `food/` folder; each set lies in its `dir`.

`fetch` takes the set's route:
- hf: the Hub dataset repo, every file, then each file's size checked against the Hub's own listing;
- url: each URL streamed to the set's folder, resumed where a part file was left, its size checked against the
  server's Content-Length when the server gives one;
- zenodo: the record's files from Zenodo's API, each checked against the md5 Zenodo lists;
- gdrive: a shared Google Drive folder (gdown), e.g. a file the owner fetched by hand and put there; the list's
  `sha256` (file name to hash, as the original source lists it) is then checked, so a hand copy is verified;
  a zip fetched by url or zenodo is then unpacked beside itself, once (members that would land outside refused);
- kaggle: each dataset slug in `ref` (one, or a list for a set Kaggle splits in parts) through the kaggle CLI,
  which reads the token in `KAGGLE_API_TOKEN` or `~/.kaggle/access_token`; the CLI is run as `KAGGLE_CLI` names it,
  by default `uvx --python 3.12 --with six --from kaggle kaggle` (Python 3.14 or a missing `six` breaks it). Kaggle
  lists no checksum, so each zip is checked to open as a zip, then unpacked as below. With no token: refused, with
  the page to open;
- physionet, manual, none: refused, with the page to open. The repository's rule: a refused scripted
  download goes to `fetch_with_browser.py` next, and the page goes to the owner to try by hand.

A fetched set gets `.fetched.json` in its folder: when, the route, the reference, each file with its size (and md5
when the source gave one). `status` reads those and measures each folder; a folder with files but no record is
"on disk, not fetched by this tool", and an empty or missing one "not on disk".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tomllib
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

LIST = Path(__file__).with_name("food_datasets.toml")
LABELS = ("weighed-item", "weighed-plate", "logged", "estimated", "per-serving", "masks", "boxes", "classes", "table")
ROUTES = ("hf", "url", "zenodo", "gdrive", "kaggle", "physionet", "manual", "none")
ROLES = ("train", "test", "never-seen-test", "candidate", "not-used")
REQUIRED = ("id", "name", "url", "labels", "nutrients", "photos", "setting", "cuisine", "licence", "route", "ref",
            "dir", "role", "used", "blocker")
RECORD = ".fetched.json"
CHUNK = 1 << 20


class Refused(Exception):
    """A set this tool will not fetch, with the reason and the page for a person."""


@dataclass(frozen=True)
class Dataset:
    id: str
    name: str
    url: str
    labels: str
    nutrients: str
    photos: str
    setting: str
    cuisine: str
    licence: str
    route: str
    ref: str | list[str]
    dir: str
    role: str
    used: str
    blocker: str
    paper: str = ""
    sha256: dict[str, str] | None = None  # file name -> its sha256 as the source lists it, checked after a fetch


def load(path: Path = LIST) -> list[Dataset]:
    """Read and validate the list; every problem is collected and raised together."""
    raw = tomllib.loads(path.read_text())["dataset"]
    problems, out, seen_id, seen_dir = [], [], set(), set()
    for i, d in enumerate(raw):
        where = d.get("id", f"entry {i + 1}")
        missing = [k for k in REQUIRED if k not in d]
        unknown = sorted(set(d) - set(REQUIRED) - {"paper", "sha256"})
        if missing or unknown:
            problems.append(f"{where}: missing {missing}, unknown {unknown}")
            continue
        for key, allowed in (("labels", LABELS), ("route", ROUTES), ("role", ROLES)):
            if d[key] not in allowed:
                problems.append(f"{where}: {key} {d[key]!r} is not one of {allowed}")
        for key in ("url", "paper"):
            if d.get(key) and not d[key].startswith(("https://", "http://")):
                problems.append(f"{where}: {key} is not a web address")
        if d["route"] == "url" and not (isinstance(d["ref"], list) and d["ref"]):
            problems.append(f"{where}: route url needs ref as a list of URLs")
        if "sha256" in d and not (isinstance(d["sha256"], dict) and all(
                isinstance(v, str) and len(v) == 64 for v in d["sha256"].values())):
            problems.append(f"{where}: sha256 must map file names to 64-character hashes")
        if d["route"] == "kaggle" and not (isinstance(d["ref"], str) or (
                isinstance(d["ref"], list) and d["ref"] and all(isinstance(r, str) for r in d["ref"]))):
            problems.append(f"{where}: route kaggle needs ref as a slug or a list of slugs")
        elif d["route"] not in ("url", "kaggle") and not isinstance(d["ref"], str):
            problems.append(f"{where}: ref must be one string for route {d['route']}")
        if d["id"] in seen_id:
            problems.append(f"{where}: id used twice")
        if d["dir"] in seen_dir:
            problems.append(f"{where}: dir {d['dir']} used twice")
        if Path(d["dir"]).is_absolute() or ".." in Path(d["dir"]).parts:
            problems.append(f"{where}: dir must be a folder under the food root")
        seen_id.add(d["id"])
        seen_dir.add(d["dir"])
        out.append(Dataset(**d))
    if problems:
        raise ValueError("the dataset list is not valid:\n  " + "\n  ".join(problems))
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def download(session, url: str, dest: Path, size: int | None = None, checksum: str | None = None) -> dict:
    """Stream URL to dest through a part file, resuming it; refuse a size or md5 that does not match."""
    if dest.exists() and (size is None or dest.stat().st_size == size) and (checksum is None or md5(dest) == checksum):
        return {"file": dest.name, "bytes": dest.stat().st_size, **({"md5": checksum} if checksum else {})}
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    with session.get(url, stream=True, timeout=60, headers=headers, allow_redirects=True) as r:
        if have and r.status_code == 200:  # the server ignored the range: start again
            have = 0
        elif r.status_code not in (200, 206):
            raise Refused(f"{url}: HTTP {r.status_code}")
        total = r.headers.get("Content-Length")
        expected = size if size is not None else (have + int(total) if total else None)
        with open(part, "ab" if have else "wb") as f:
            for block in r.iter_content(CHUNK):
                f.write(block)
    got = part.stat().st_size
    if expected is not None and got != expected:
        raise Refused(f"{url}: got {got} bytes, expected {expected}; the part file is kept to resume")
    if checksum and md5(part) != checksum:
        part.unlink()
        raise Refused(f"{url}: md5 differs from the source's; the file was deleted")
    part.rename(dest)
    return {"file": dest.name, "bytes": got, **({"md5": checksum} if checksum else {})}


def file_name(url: str, i: int) -> str:
    tail = url.rstrip("/").split("/")[-1].split("?")[0]
    return tail if "." in tail else f"file-{i}"


def unpack(archive: Path) -> Path | None:
    """Unpack a zip beside itself into a folder named after it, once; refuse a member that would land outside."""
    if not zipfile.is_zipfile(archive):
        return None
    out = archive.with_suffix("")
    done = out / ".unpacked"
    if done.exists():
        return out
    with zipfile.ZipFile(archive) as z:
        for m in z.namelist():
            target = (out / m).resolve()
            if not target.is_relative_to(out.resolve()):
                raise Refused(f"{archive.name}: member {m!r} would land outside {out.name}")
        z.extractall(out)
    done.write_text(f"{len(z.namelist())} members\n")
    return out


KAGGLE_CLI = "uvx --python 3.12 --with six --from kaggle kaggle"


def kaggle_token() -> bool:
    return bool(os.environ.get("KAGGLE_API_TOKEN")) or (Path.home() / ".kaggle" / "access_token").is_file()


def kaggle_download(slug: str, dest: Path) -> dict:
    """One Kaggle dataset as the zip the CLI writes, `<name>.zip` in dest; refused when no zip comes back."""
    cli = shlex.split(os.environ.get("KAGGLE_CLI", KAGGLE_CLI))
    done = subprocess.run([*cli, "datasets", "download", "-d", slug, "-p", str(dest)], capture_output=True,
                          text=True)
    archive = dest / f"{slug.rsplit('/', 1)[-1]}.zip"
    if done.returncode != 0:
        tail = (done.stderr or done.stdout).strip().splitlines()[-1:] or ["no output"]
        raise Refused(f"kaggle {slug}: the CLI exited {done.returncode}: {tail[0]}")
    if not zipfile.is_zipfile(archive):
        raise Refused(f"kaggle {slug}: no readable zip {archive.name} after the download")
    return {"file": archive.name, "bytes": archive.stat().st_size}


def check_sha256(ds: Dataset, dest: Path, files: list[dict]) -> None:
    """Every file the list gives a sha256 for must be fetched and match; the match is written into its entry."""
    for name, want in (ds.sha256 or {}).items():
        p = dest / name
        entry = next((f for f in files if f["file"] == name), None)
        if entry is None or not p.is_file():
            raise Refused(f"{ds.id}: {name} named in the list's sha256 was not fetched")
        if sha256(p) != want:
            raise Refused(f"{ds.id}: {name} has another sha256 than the source lists; not used")
        entry["sha256"] = want


def fetch(ds: Dataset, root: Path) -> dict:
    """Fetch one set into root/dir and write its record. Raises Refused for a route this tool does not take."""
    import requests

    dest = root / ds.dir
    if ds.route in ("physionet", "manual", "none") or (ds.route == "kaggle" and not kaggle_token()):
        why = ds.blocker or ("no Kaggle token in KAGGLE_API_TOKEN or ~/.kaggle/access_token"
                             if ds.route == "kaggle" else "")
        raise Refused(f"{ds.id}: route {ds.route}; open {ds.ref if ds.route != 'kaggle' else ds.url}"
                      + (f" ({why})" if why else ""))
    dest.mkdir(parents=True, exist_ok=True)
    files: list[dict] = []
    if ds.route == "hf":
        from huggingface_hub import HfApi, snapshot_download

        snapshot_download(ds.ref, repo_type="dataset", local_dir=dest, max_workers=4)
        info = HfApi().dataset_info(ds.ref, files_metadata=True)
        for s in info.siblings:
            p = dest / s.rfilename
            if not p.exists() or (s.size is not None and p.stat().st_size != s.size):
                raise Refused(f"{ds.id}: {s.rfilename} is missing or its size differs from the Hub's")
            files.append({"file": s.rfilename, "bytes": p.stat().st_size})
        revision = info.sha
    elif ds.route == "url":
        with requests.Session() as session:
            for i, u in enumerate(ds.ref):
                files.append(download(session, u, dest / file_name(u, i)))
        revision = ""
    elif ds.route == "gdrive":
        import gdown

        got = gdown.download_folder(ds.ref, output=str(dest), quiet=True, resume=True)
        if not got:
            raise Refused(f"{ds.id}: Google Drive gave no files for {ds.ref}")
        files = [{"file": Path(p).relative_to(dest).as_posix(), "bytes": Path(p).stat().st_size} for p in got]
        revision = ""
    elif ds.route == "kaggle":
        files = [kaggle_download(slug, dest) for slug in ([ds.ref] if isinstance(ds.ref, str) else ds.ref)]
        revision = ""
    else:  # zenodo
        with requests.Session() as session:
            rec = session.get(f"https://zenodo.org/api/records/{ds.ref}", timeout=60)
            rec.raise_for_status()
            for f in rec.json()["files"]:
                algo, _, value = f["checksum"].partition(":")
                files.append(download(session, f["links"]["self"], dest / f["key"], size=f["size"],
                                      checksum=value if algo == "md5" else None))
        revision = str(ds.ref)
    check_sha256(ds, dest, files)
    if ds.route in ("url", "zenodo", "gdrive", "kaggle"):
        for f in files:
            if (folder := unpack(dest / f["file"])) is not None:
                f["unpacked"] = folder.name
    record = {"id": ds.id, "fetched": datetime.now(timezone.utc).isoformat(timespec="seconds"), "route": ds.route,
              "ref": ds.ref, "revision": revision, "files": sorted(files, key=lambda f: f["file"])}
    (dest / RECORD).write_text(json.dumps(record, indent=1) + "\n")
    return record


def folder_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and ".cache" not in p.parts)


def status(ds: Dataset, root: Path) -> dict:
    """What lies on disk for one set: 'fetched' (with the record), 'on disk' (no record) or 'not on disk'."""
    dest = root / ds.dir
    rec = dest / RECORD
    if rec.exists():
        r = json.loads(rec.read_text())
        return {"state": "fetched", "when": r["fetched"][:10], "bytes": folder_bytes(dest)}
    if dest.is_dir() and any(dest.iterdir()):
        return {"state": "on disk", "when": "", "bytes": folder_bytes(dest)}
    return {"state": "not on disk", "when": "", "bytes": 0}


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1000 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return ""


GROUPS = (
    ("Weighed portions (grams from a scale)", ("weighed-item", "weighed-plate")),
    ("Logged or estimated nutrients (no scale per photo)", ("logged", "estimated", "per-serving")),
    ("Ingredient outlines, boxes or dish names only", ("masks", "boxes", "classes")),
    ("Food tables", ("table",)),
)


def cell(text: str) -> str:
    return text.replace("|", "/").replace("\n", " ") or "–"


def render(sets: list[Dataset], states: dict[str, dict]) -> str:
    """The document, from the list and the disk state. Rows in each group sorted by role, then name."""
    order = {r: i for i, r in enumerate(ROLES)}
    lines = [
        "# Food datasets",
        "",
        "Written by `uv run --script scripts/food_datasets.py doc`; edit `scripts/food_datasets.toml`, never this file.",
        "Every food dataset we found: what it holds, its licence, whether it is on the cluster, and what blocks it.",
        "Asked by the owner on 2026-12-23: \"keep a document somewherre on all dataasets that we found, downloaded,",
        "their properties and blcokers if we failed to do stuff\".",
        "",
        "\"On disk\" was measured when this file was written. \"Weighed\" means a scale gave the grams; any other",
        "label is someone's estimate or a recipe's arithmetic, which did not teach our models portion size.",
    ]
    for title, kinds in GROUPS:
        rows = sorted((d for d in sets if d.labels in kinds), key=lambda d: (order[d.role], d.name.lower()))
        if not rows:
            continue
        lines += ["", f"## {title}", "",
                  "| Dataset | Labels | Photos | Setting | Licence | On disk | Our use | Blocker |",
                  "|---|---|---|---|---|---|---|---|"]
        for d in rows:
            s = states[d.id]
            disk = s["state"] if not s["bytes"] else f"{s['state']}, {human(s['bytes'])}"
            name = f"[{d.name}]({d.url})" + (f" ([paper]({d.paper}))" if d.paper and d.paper != d.url else "")
            use = d.role + (f": {d.used}" if d.used else "")
            lines.append(f"| {cell(name)} | {cell(d.labels + ': ' + d.nutrients)} | {cell(d.photos)} | "
                         f"{cell(d.setting + ', ' + d.cuisine)} | {cell(d.licence)} | {cell(disk)} | {cell(use)} | "
                         f"{cell(d.blocker)} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    for name in ("status", "fetch", "doc"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, required=True, help="the data area's food/ folder")
        if name == "fetch":
            p.add_argument("ids", nargs="+")
        if name == "doc":
            p.add_argument("--out", type=Path, default=Path(__file__).parent.parent / "docs/food/FOOD_DATASETS.md")
    a = ap.parse_args()
    try:
        sets = load()
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    if a.cmd == "check":
        print(f"{len(sets)} datasets, the list is valid")
        return 0
    by_id = {d.id: d for d in sets}
    if a.cmd == "status":
        for d in sets:
            s = status(d, a.root)
            print(f"{d.id:24} {s['state']:12} {human(s['bytes']) if s['bytes'] else '':>9} {s['when']}")
        return 0
    if a.cmd == "doc":
        a.out.write_text(render(sets, {d.id: status(d, a.root) for d in sets}))
        print(f"wrote {a.out}")
        return 0
    unknown = [i for i in a.ids if i not in by_id]
    if unknown:
        print(f"refused: not in the list: {unknown}", file=sys.stderr)
        return 2
    failed = 0
    for i in a.ids:
        try:
            r = fetch(by_id[i], a.root)
            print(f"{i}: fetched {len(r['files'])} files, {human(sum(f['bytes'] for f in r['files']))}")
        except Refused as e:
            failed += 1
            print(f"refused: {e}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
