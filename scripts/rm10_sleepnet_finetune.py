# /// script
# requires-python = ">=3.10,<3.11"
# dependencies = ["asleep==0.5.1", "polars>=1.20", "numpy>=1.24,<2"]
# ///
"""Oxford's SleepNet fine-tuned on DREAMT's wrist recordings, scored like our own controls (RM10).

    uv run --script scripts/rm10_sleepnet_finetune.py --windows WORK_DIR --epochs EPOCHS.parquet --out OUT_DIR \
        [--folds 5] [--only-fold 0] [--chunk 120] [--batch 2] [--rounds 8] [--lr 1e-4] [--seed 0]

WORK_DIR holds what `rm10_asleep_score.py --keep-windows` left: per person, the 30 Hz windows the pipeline's own
preprocessing produced (`data2model.npy`, one 30-second window of three axes per row) and their times. EPOCHS is
what `build_dreamt_epochs.py` wrote. Training on the pipeline's own windows is the point: the published weights
and the fine-tuned ones then see the same pixels, so the gap between them is the fitting and nothing else.

The published model already predicts five stages, which is DREAMT's own set, so one run answers all three tasks
our controls answer: `2` sleep against wake, `3` wake / NREM / REM, `4` wake / light / deep / REM. It is fitted
on folds grouped by person, so no person is in their own training data, and written in `rm10_sleep_score.py`'s
schema as the method `sleepnet-finetuned`. The folds are not the control's own: the comparison is made person
by person, and every person is held back once on either side, which is what that needs.

How many rounds to fit for is not guessed: each fold keeps a few of its training people out of the fitting and
out of the test alike, measures the model on them after every round, and keeps the round that read them best.

A night is too long for one card: a thousand windows through a ResNet before the recurrent layer sees anything.
So nights are cut into chunks of `--chunk` epochs, an hour by default, at fitting and at prediction alike. The
model reads a chunk in both directions, so a chunk is its whole context: cutting changes what it can know, and
the published model is not re-scored here to match. Its numbers come from the run that used it as published.

This loads outside code as a library, pinned to one version, in an environment of its own (D6, D7).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl

from rm10_sleep_score import kappa, macro_f1, summarise

STAGES = ("W", "N1", "N2", "N3", "R")  # the five the published head writes, in its own order
TASKS = {
    "2": {"W": "wake", "N1": "sleep", "N2": "sleep", "N3": "sleep", "R": "sleep"},
    "3": {"W": "wake", "N1": "nrem", "N2": "nrem", "N3": "nrem", "R": "rem"},
    "4": {"W": "wake", "N1": "light", "N2": "light", "N3": "deep", "R": "rem"},
}
METHOD = "sleepnet-finetuned"
PUBLISHED = ("https://github.com/OxWearables/asleep/releases/download/0.4.9/sleepnet_apr_16_2024.mdl")


def person_folders(work: Path) -> dict[str, Path]:
    """Each person's folder of windows under the scoring run's working area, by participant id."""
    found = {}
    for path in sorted(work.glob("*/*/out/*/data2model.npy")):
        sid = path.parent.name
        if sid in found:
            raise SystemExit(f"{sid} has windows in two places: {found[sid]} and {path.parent}")
        found[sid] = path.parent
    return found


def windows(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """One person's windows and the epoch each one covers, counted from the recording's start."""
    x = np.load(folder / "data2model.npy")
    times = np.load(folder / "times.npy")
    seconds = (times - times[0]).astype("timedelta64[s]").astype(np.int64)
    return x.astype(np.float32), seconds // 30


def labelled(x: np.ndarray, index: np.ndarray, truth: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The windows that carry a stage, and their stage as a number, in time order.

    An epoch with no stage (the preparation before lights out, or a majority that is not a stage) is left out
    rather than filled in: the model is fitted and judged on the lab's own answers, never on a guess at them.
    """
    stage = dict(zip(truth["epoch"].to_list(), truth["stage"].to_list()))
    keep = np.array([i for i, epoch in enumerate(index) if int(epoch) in stage])
    if keep.size == 0:
        return np.empty((0, *x.shape[1:]), dtype=np.float32), np.empty(0, dtype=np.int64)
    y = np.array([STAGES.index(stage[int(index[i])]) for i in keep], dtype=np.int64)
    return x[keep], y


def chunks(length: int, size: int) -> list[tuple[int, int]]:
    """A night cut into pieces of `size` epochs, the last one short rather than padded or dropped."""
    if size < 1:
        raise SystemExit("--chunk must be at least 1")
    return [(start, min(start + size, length)) for start in range(0, length, size)]


def folds_by_person(people: list[str], folds: int, seed: int) -> list[list[str]]:
    """The people split into folds, each person in one fold, the same split for every method of this run."""
    order = sorted(people)
    rng = np.random.default_rng(seed)
    rng.shuffle(order)
    return [sorted(order[i::folds]) for i in range(folds)]


def watched_people(rest: list[str], wanted: int, seed: int) -> list[str]:
    """The people kept out of the fitting to choose the round by, drawn from the fold's training people.

    They are in neither the fitting nor the test, so choosing the round cannot borrow from the people the
    result is read off. Asking for more than there are, or for all of them, is refused rather than quietly
    leaving nothing to fit on.
    """
    if wanted <= 0:
        return []
    if wanted >= len(rest):
        raise SystemExit(f"--watch {wanted} leaves nothing to fit on: the fold has {len(rest)} people")
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(sorted(rest), size=wanted, replace=False).tolist())


def stage_rows(sid: str, truth: np.ndarray, guess: np.ndarray) -> list[dict]:
    """One row per task for this person, from the five-stage answer, in the controls' own schema."""
    rows = []
    for task, mapping in TASKS.items():
        y = np.array([mapping[STAGES[i]] for i in truth])
        g = np.array([mapping[STAGES[i]] for i in guess])
        rows.append(dict(person=sid, task=task, method=METHOD, epochs=int(len(y)),
                         accuracy=float(np.mean(y == g)), kappa=kappa(y, g),
                         macro_f1=macro_f1(y, g, sorted(set(mapping.values())))))
    return rows


def published_model(classes: int, device: str):
    """The published SleepNet, its weights fetched by the pipeline's own loader into its own cache."""
    import torch
    from asleep.models import CNNLSTM, weight_init

    model = CNNLSTM(num_classes=classes, model_device=device, lstm_nn_size=1024, lstm_layer=2,
                    dropout_p=0, bidrectional=True)
    weight_init(model)
    state = torch.hub.load_state_dict_from_url(PUBLISHED, progress=False, map_location=torch.device(device))
    model.load_state_dict(state)
    return model.to(device, dtype=torch.float)


def forward(model, pieces: list[np.ndarray], device: str):
    """The model's logits for a batch of chunks, one row per epoch, in the order the chunks were given."""
    import torch

    x = torch.from_numpy(np.concatenate(pieces)).to(device, dtype=torch.float)
    lengths = torch.tensor([len(piece) for piece in pieces], dtype=torch.long)
    return model(x, lengths)


def fit(model, train: list[tuple[np.ndarray, np.ndarray]], check: list[tuple[np.ndarray, np.ndarray]],
        rounds: int, batch: int, lr: float, seed: int, device: str, log=print) -> int:
    """Fit on the training chunks and keep the round that reads the watched people best; that round's number.

    Plain cross-entropy, no class weights, as the control model has none. How many rounds to fit is not a thing
    to guess: `check` holds people kept out of the fitting and out of the test alike, and after every round the
    model is measured on them. The weights that come back are the best of those rounds, not the last. With no
    watched people the last round is kept, which is only for a run that is measuring its own speed.
    """
    import copy

    import torch

    torch.manual_seed(seed)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    loss_of = torch.nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    best, best_round, best_state = -2.0, rounds, None
    model.train()
    for round_number in range(rounds):
        order = rng.permutation(len(train))
        total, seen, started = 0.0, 0, time.time()
        for at in range(0, len(order), batch):
            picked = [train[i] for i in order[at:at + batch]]
            optimiser.zero_grad()
            logits = forward(model, [piece for piece, _ in picked], device)
            y = torch.from_numpy(np.concatenate([label for _, label in picked])).to(device)
            loss = loss_of(logits, y)
            loss.backward()
            optimiser.step()
            total += float(loss.item()) * len(y)
            seen += len(y)
        agreement = watch(model, check, batch, device) if check else None
        log(f"  round {round_number + 1}/{rounds}: loss {total / max(seen, 1):.4f}, "
            f"{'watched kappa %.3f, ' % agreement if agreement is not None else ''}"
            f"{time.time() - started:.0f} s", flush=True)
        if agreement is not None and agreement > best:
            best, best_round, best_state = agreement, round_number + 1, copy.deepcopy(model.state_dict())
        model.train()
    if best_state is not None:
        model.load_state_dict(best_state)
        log(f"  kept round {best_round}, watched kappa {best:.3f}", flush=True)
    return best_round


def watch(model, check: list[tuple[np.ndarray, np.ndarray]], batch: int, device: str) -> float:
    """How well the model reads the watched people now, as kappa over the five stages it predicts."""
    truth = np.concatenate([label for _, label in check])
    guess = predict(model, [piece for piece, _ in check], batch, device)
    return kappa(truth, guess)


def predict(model, pieces: list[np.ndarray], batch: int, device: str) -> np.ndarray:
    """The fitted model's stage for every epoch of these chunks, in order."""
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for at in range(0, len(pieces), batch):
            logits = forward(model, pieces[at:at + batch], device)
            out.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(out) if out else np.empty(0, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--epochs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--only-fold", type=int, help="fit one fold and score it, for a first measurement")
    parser.add_argument("--chunk", type=int, default=120)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--watch", type=int, default=12,
                        help="people kept out of the fitting to choose the round by; 0 keeps the last round")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample-people", type=int, metavar="N",
                        help="use only the first N people, to measure what a fold costs before asking for five")
    parser.add_argument("--draws", type=int, default=5000)
    args = parser.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    epochs = pl.read_parquet(args.epochs)
    folders = person_folders(args.windows)
    people = sorted(set(folders) & set(epochs["sid"].unique().to_list()))
    if args.sample_people:
        people = people[:args.sample_people]
    if not people:
        raise SystemExit(f"no person has both windows under {args.windows} and labels in {args.epochs}")
    print(f"{len(people)} people, device {device}", flush=True)

    held = folds_by_person(people, args.folds, args.seed)
    prepared = {}
    for sid in people:
        x, index = windows(folders[sid])
        prepared[sid] = labelled(x, index, epochs.filter(pl.col("sid") == sid).select("epoch", "stage"))

    rows, done, kept_rounds = [], [], {}
    for fold, test_people in enumerate(held):
        if args.only_fold is not None and fold != args.only_fold:
            continue
        rest = [sid for sid in people if sid not in set(test_people)]
        watched = watched_people(rest, args.watch, args.seed + fold)
        pieces_of = {sid: [(prepared[sid][0][a:b], prepared[sid][1][a:b])
                           for a, b in chunks(len(prepared[sid][1]), args.chunk)] for sid in rest}
        train_pieces = [piece for sid in rest if sid not in set(watched) for piece in pieces_of[sid]]
        check_pieces = [piece for sid in watched for piece in pieces_of[sid]]
        print(f"fold {fold}: {len(train_pieces)} chunks from {len(rest) - len(watched)} people fitted, "
              f"{len(watched)} watched, {len(test_people)} held back", flush=True)
        model = published_model(len(STAGES), device)
        kept_rounds[str(fold)] = fit(model, train_pieces, check_pieces, args.rounds, args.batch, args.lr,
                                     args.seed + fold, device)
        for sid in test_people:
            x, y = prepared[sid]
            pieces = [x[a:b] for a, b in chunks(len(y), args.chunk)]
            rows.extend(stage_rows(sid, y, predict(model, pieces, args.batch, device)))
        done.append(fold)

    scores = pl.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    scores.write_csv(args.out / "scores.csv")
    summary = summarise(scores, args.draws, args.seed)
    summary.write_csv(args.out / "summary.csv")
    (args.out / "run.json").write_text(json.dumps(dict(
        method=METHOD, published_weights=PUBLISHED, people=len(set(scores["person"])),
        people_offered=len(people), folds=args.folds,
        folds_fitted=done, rounds_kept=kept_rounds, watch=args.watch, chunk=args.chunk, batch=args.batch,
        rounds=args.rounds, lr=args.lr, seed=args.seed,
        device=device, cores=len(os.sched_getaffinity(0))), indent=2) + "\n")
    with pl.Config(tbl_rows=50, tbl_cols=20, tbl_width_chars=250, float_precision=3):
        print(summary)


if __name__ == "__main__":
    main()
