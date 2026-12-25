# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.20", "numpy>=2.0"]
# ///
"""Oxford's `asleep` pipeline on DREAMT's wrist recordings, scored against the same epochs as our controls (RM10).

    uv run --script scripts/rm10_asleep_score.py --src DREAMT_DIR --epochs EPOCHS.parquet --out OUT_DIR \
        [--work WORK_DIR] [--env ENV_DIR] [--people S002,S003] [--asleep-version 0.5.1]
    uv run --script scripts/rm10_asleep_score.py --merge PARTS_DIR --out OUT_DIR

DREAMT_DIR is the PhysioNet release (`dreamt-2.2.0`), EPOCHS is what `build_dreamt_epochs.py` wrote. Per person,
this writes the recording as the accelerometer file `asleep` reads (time, x, y, z in g), runs the published
pipeline on it, and lines its 30-second predictions up with our labelled epochs by their index from the
recording's start.

`asleep` (OxWearables) is outside code: it loads a pickled sleep-window model and fetches weights over the
network at run time, so it runs in an environment of its own, pinned by version, and never in ours. Anton allowed
it for this comparison on 2026-12-10 (desk question 159, https://github.com/longevity-genie/desk/issues/159).
Its licence is Oxford's Academic Use Licence, not an open-source one. Anton decided on 2026-12-25 that this holds
nothing up: the model is run, fine-tuned where that answers a question, and its numbers reported like any
other's (D7). Publishing anything built on it is a separate step, raised when there is something to publish.

Two stages, and this records both, because they fail differently: a self-supervised activity model picks the
blocks of the recording that look like sleep, then SleepNet stages the epochs inside them. Everything outside a
picked block is wake by construction, so `ssl_sleep_fraction` in `run.json` says how much of each night the first
stage kept.

An epoch the pipeline calls `non_wear` is not an answer of wake or sleep but a refusal to give one, so it is left
out of the score and counted in `epochs_called_not_worn`; a person it refuses entirely is counted as a failure,
never as a score of zero.

Scored on the two tasks `asleep` can answer, in the schema `rm10_sleep_score.py` writes, so the two runs'
`scores.csv` can be read together: `2` sleep against wake, `3` wake / NREM / REM. Per person: accuracy, Cohen's
kappa, macro F1. The control is our own run of 2026-12-09 (`results/dreamt-sleep-v1`, code `4480660`): majority,
Cole-Kripke on wrist counts, and LightGBM on wrist features, on these same epochs and people. No model is
fitted here, so there are no folds: the pipeline is used as published.

DREAMT's licence (PhysioNet Restricted Health Data License 1.5.0) keeps the records and the working files on the
cluster; only aggregates are reported.

The E4 writes acceleration in units of 1/64 g, which this divides out. DREAMT shifts every clock to zero, so a
clock time has to be invented for the file: the predictions do not depend on it (`asleep` reads the hour of day
only for the daily summaries, which are not used here), and the default stands for a lights-out at 22:00.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from rm10_sleep_score import kappa, macro_f1, summarise

E4_UNITS_PER_G = 64.0
EPOCH_S = 30
START = datetime(2020, 1, 1, 22, 0, 0)
TASKS = {
    "2": ({"W": "wake", "N1": "sleep", "N2": "sleep", "N3": "sleep", "R": "sleep"},
          {"wake": "wake", "sleep": "sleep"}, "sleep_wake"),
    "3": ({"W": "wake", "N1": "nrem", "N2": "nrem", "N3": "nrem", "R": "rem"},
          {"wake": "wake", "NREM": "nrem", "REM": "rem"}, "sleep_stage"),
}
METHOD = "asleep"


def acceleration(whole_df: Path, start: datetime = START) -> pl.DataFrame:
    """The recording as the accelerometer file `asleep` reads: time, x, y, z in g, one row per 64 Hz sample."""
    frame = pl.read_csv(whole_df, columns=["TIMESTAMP", "ACC_X", "ACC_Y", "ACC_Z"])
    return frame.select(
        (pl.lit(start) + pl.duration(nanoseconds=(pl.col("TIMESTAMP") * 1e9).round().cast(pl.Int64))).alias("time"),
        *[(pl.col(f"ACC_{axis}") / E4_UNITS_PER_G).alias(axis.lower()) for axis in ("X", "Y", "Z")])


def predicted_epochs(predictions: Path, start: datetime = START) -> pl.DataFrame:
    """`asleep`'s per-30-second predictions, with the epoch index our own epochs are numbered by."""
    frame = pl.read_csv(predictions, try_parse_dates=True)
    offset = ((pl.col("time") - pl.lit(start)).dt.total_seconds() // EPOCH_S).cast(pl.Int64)
    return frame.select(offset.alias("epoch"), "sleep_wake", "sleep_stage").sort("epoch")


def person_rows(truth: pl.DataFrame, predicted: pl.DataFrame, sid: str) -> tuple[list[dict], int]:
    """One row per task for this person, and how many epochs the pipeline called not worn.

    Scored over the epochs that are both labelled and predicted. An epoch `asleep` did not predict (its
    recording is cut to whole 30-second windows, and a labelled epoch can fall past the last one) is left out of
    that person's score, and counted in the manifest; never guessed at. So is an epoch it called `non_wear`,
    which is not an answer of wake or sleep but a refusal to give one: scoring it as wake would credit the
    pipeline for a night it declined to read, and scoring it as sleep would do the opposite.
    """
    both = truth.join(predicted, on="epoch", how="inner").sort("epoch")
    worn = both.filter(pl.col("sleep_wake") != "non_wear")
    not_worn = both.height - worn.height
    both = worn
    if both.height == 0:  # a night it declined to read at all: no score, not a score of zero
        return [], not_worn
    rows = []
    for task, (stage_to_truth, theirs_to_truth, column) in TASKS.items():
        y = np.array(both["stage"].replace_strict(stage_to_truth).to_list())
        guess = np.array(both[column].replace_strict(theirs_to_truth, default=None).to_list())
        if np.any(guess == None):  # noqa: E711 - a label the pipeline's own documentation does not list
            unknown = sorted({v for v, g in zip(both[column].to_list(), guess) if g is None})
            raise ValueError(f"{sid}: {column} holds labels this does not know: {unknown}")
        labels = sorted(set(stage_to_truth.values()))
        rows.append(dict(person=sid, task=task, method=METHOD, epochs=int(both.height),
                         accuracy=float(np.mean(y == guess)), kappa=kappa(y, guess),
                         macro_f1=macro_f1(y, guess, labels)))
    return rows, not_worn


def asleep_command(env: Path, version: str) -> Path:
    """The pipeline's own `get_sleep`, in a virtual environment of its own, built once and kept.

    The outside code never enters ours: it needs Python 3.10 and an old scikit-learn, and it writes its weights
    (230 MB over the network on first use) into its own package folder, so the environment is reused for every
    person rather than built per run.
    """
    binary = env / "bin" / "get_sleep"
    fresh = not binary.exists()
    if fresh:
        subprocess.run(["uv", "venv", "--quiet", "--python", "3.10", str(env)], check=True)
        subprocess.run(["uv", "pip", "install", "--quiet", "--python", str(env / "bin" / "python"),
                        f"asleep=={version}"], check=True)
    point_torch_at_the_package(binary, download=fresh)
    return binary


def hub_cache(binary: Path) -> Path:
    """The weights folder inside the pipeline's own package, which it fills and reads by itself."""
    env = binary.parent.parent
    found = sorted(env.glob("lib/python*/site-packages/asleep"))
    if not found:
        raise SystemExit(f"no asleep package under {env}")
    return found[0] / "torch_hub_cache"


def point_torch_at_the_package(binary: Path, download: bool) -> None:
    """Make torch's own default cache this installation's package folder, and fill it once.

    The pipeline keeps its weights in its package folder, but torch, where the pipeline does not say otherwise,
    caches in the home folder instead, which every task of a job array shares. Two tasks that unpacked the same
    repository there at the same moment left each other a half-written folder and the second died (job 7029882,
    S004 and S006). Torch reads `TORCH_HOME/hub`, so that path is made a link to the package folder: both ways
    in then lead to one warm cache, filled before any person is run.
    """
    home = binary.parent.parent / "torch"
    home.mkdir(exist_ok=True)
    link = home / "hub"
    if not link.is_symlink():
        link.symlink_to(hub_cache(binary))
    if download:
        subprocess.run([str(binary), "--download-models"], check=True, env=environment(binary))


def environment(binary: Path) -> dict[str, str]:
    """The pipeline's own environment, with torch pointed at the weights this installation already holds."""
    return {**os.environ, "TORCH_HOME": str(binary.parent.parent / "torch")}


def run_asleep(frame: pl.DataFrame, sid: str, work: Path, binary: Path) -> Path:
    """Run the published pipeline on one person; the folder it wrote."""
    work.mkdir(parents=True, exist_ok=True)
    source = work / f"{sid}.csv"
    frame.write_csv(source)
    out = work / "out"
    subprocess.run([str(binary), str(source), "--outdir", str(out), "--pytorch_device", "cpu"],
                   check=True, cwd=work, env=environment(binary))
    source.unlink()
    return out / sid


def clear_away(keep_windows: bool) -> tuple[str, ...]:
    """The pipeline's bulky leftovers to delete per person once the scoring has read what it needs.

    The parsed recording is about 100 MB a person and the windows about 25 MB, so a hundred people fill some
    12 GB with files nothing reads again. The windows (`data2model.npy`, the 30 Hz accelerometer the model
    sees) are the exception when something will train on them: they are what the pipeline's own preprocessing
    produced, and rebuilding them means running the whole pipeline again.
    """
    return ("raw.csv",) if keep_windows else ("raw.csv", "data2model.npy")


def sleep_fraction(folder: Path) -> float | None:
    """The share of the recording the first stage, the activity model, called sleep; None if it left no file."""
    path = folder / "ssl_sleep.npy"
    if not path.exists():
        return None
    labels = np.load(path)
    return float(np.mean(labels == 3))


def gather(parts: Path) -> tuple[pl.DataFrame, dict[str, float | None], dict[str, int], dict[str, str]]:
    """Every part run's people, read from the `scores.csv` and `run.json` its folder holds, in one table.

    A run of a hundred people takes hours on one core, so the people are split over a job array, a folder each;
    this puts the parts back together. A person scored in two parts is an error, not a silent choice between
    them: the parts are meant to be disjoint.
    """
    folders = sorted(p.parent for p in parts.glob("*/scores.csv"))
    if not folders:
        raise SystemExit(f"no part run under {parts}: looked for */scores.csv")
    scores = pl.concat([pl.read_csv(f / "scores.csv") for f in folders])
    twice = scores.group_by("person", "task").len().filter(pl.col("len") > 1)["person"].unique().sort().to_list()
    if twice:
        raise SystemExit(f"scored in more than one part: {', '.join(twice)}")
    fractions: dict[str, float | None] = {}
    unworn: dict[str, int] = {}
    failed: dict[str, str] = {}
    for folder in folders:
        manifest = folder / "run.json"
        if manifest.exists():
            written = json.loads(manifest.read_text())
            fractions.update(written.get("ssl_sleep_fraction", {}))
            unworn.update(written.get("epochs_called_not_worn", {}))
            failed.update(written.get("failed", {}))
    return scores.sort("person", "task"), fractions, unworn, failed


def people_of(epochs: pl.DataFrame, wanted: list[str] | None) -> list[str]:
    known = epochs["sid"].unique().sort().to_list()
    if wanted is None:
        return known
    missing = sorted(set(wanted) - set(known))
    if missing:
        raise SystemExit(f"not in the epochs: {', '.join(missing)}")
    return [sid for sid in known if sid in set(wanted)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--src", type=Path, help="the dreamt-2.2.0 release")
    parser.add_argument("--epochs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--merge", type=Path, metavar="PARTS",
                        help="score nobody; read the part runs under PARTS (a folder each) and summarise them")
    parser.add_argument("--work", type=Path, help="where the pipeline's files go; OUT_DIR/work by default")
    parser.add_argument("--people", help="comma-separated participant ids; all of them by default")
    parser.add_argument("--asleep-version", default="0.5.1")
    parser.add_argument("--env", type=Path, help="the pipeline's own environment, built once; WORK/asleep-env by default")
    parser.add_argument("--keep-windows", action="store_true",
                        help="keep each person's 30 Hz windows (about 100 MB each), for training on later")
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.merge:
        scores, fractions, unworn, failed = gather(args.merge)
        rows = scores.to_dicts()
    else:
        if not (args.src and args.epochs):
            parser.error("--src and --epochs are needed unless --merge is given")
        rows, fractions, unworn, failed = run_everyone(args)
    if not rows:
        raise SystemExit("no person was scored")
    scores = pl.DataFrame(rows)
    scores.write_csv(args.out / "scores.csv")
    summary = summarise(scores, args.draws, args.seed)
    summary.write_csv(args.out / "summary.csv")
    (args.out / "run.json").write_text(json.dumps(dict(
        asleep_version=args.asleep_version, epochs=args.epochs.name if args.epochs else None,
        people=len(set(scores["person"])), failed=failed, merged_from=str(args.merge) if args.merge else None,
        start_clock=START.isoformat(), draws=args.draws, seed=args.seed,
        ssl_sleep_fraction={sid: value for sid, value in sorted(fractions.items())},
        epochs_called_not_worn={sid: value for sid, value in sorted(unworn.items())}), indent=2) + "\n")
    with pl.Config(tbl_rows=50, tbl_cols=20, tbl_width_chars=250, float_precision=3):
        print(summary)


def run_everyone(args) -> tuple[list[dict], dict[str, float | None], dict[str, int], dict[str, str]]:
    """Every person asked for, through the pipeline: the score rows, the activity model's share, the epochs it
    called not worn, and the failures."""
    epochs = pl.read_parquet(args.epochs)
    people = people_of(epochs, args.people.split(",") if args.people else None)
    work = args.work or args.out / "work"
    binary = asleep_command(args.env or work / "asleep-env", args.asleep_version)

    rows: list[dict] = []
    fractions: dict[str, float | None] = {}
    unworn: dict[str, int] = {}
    failed: dict[str, str] = {}
    for sid in people:
        whole_df = args.src / "data_64Hz" / f"{sid}_whole_df.csv"
        if not whole_df.exists():
            failed[sid] = "no recording in the release"
            continue
        try:
            folder = run_asleep(acceleration(whole_df), sid, work / sid, binary)
        except subprocess.CalledProcessError as error:
            failed[sid] = f"the pipeline exited {error.returncode}"
            continue
        predicted = predicted_epochs(folder / "predictions.csv")
        mine, unworn[sid] = person_rows(epochs.filter(pl.col("sid") == sid).select("epoch", "stage"), predicted, sid)
        rows.extend(mine)
        fractions[sid] = sleep_fraction(folder)
        for big in clear_away(args.keep_windows):
            (folder / big).unlink(missing_ok=True)
        if not mine:
            failed[sid] = "the pipeline called every labelled epoch not worn"
        print(f"{sid}: {mine[0]['epochs'] if mine else 0} epochs scored, {unworn[sid]} called not worn, "
              f"the activity model called {fractions[sid]:.1%} of the night sleep", flush=True)
    return rows, fractions, unworn, failed


if __name__ == "__main__":
    main()
