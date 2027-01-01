# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy>=1.26,<2", "scipy>=1.11"]
# ///
"""Two face-video pulse models side by side: how alike their errors are, a better readout for each, and their ensembles.

    uv run --script scripts/rppg_ensemble.py --tune RUN_A RUN_B --test RUN_A RUN_B --names ME-rPPG ME-flow --out OUT_DIR

Each RUN is a `score_rppg_zoo_mcd.py score --save-pulse` folder: `windows.csv` and `pulse/<person>_<step>.npz`, the
model's pulse in 30 s windows on the 30 Hz grid. The tune and the test runs must share no person; that is checked.

**Readout.** The scorers take the highest Welch peak between 30 and 180 bpm. A slow wave of movement or light often
stands above the pulse, so a readout here has three settings, chosen on the tune people alone, for each model by
itself: the lowest rate it may answer (`low`), a tilt that multiplies the power by frequency to that power (`tilt`; it
undoes the 1/f slope of slow drift), and how much of the power at twice the rate is added (`harmonic`, to a peak only and
never more than its own power; a pulse has a harmonic, a sway mostly does not). The setting with the lowest mean absolute error on the tune people is kept. The
plain readout is one of the settings, so tuning can also choose to change nothing.

**Ensembles** of the two models' answers, each on the plain and on the tuned readout: their mean, the higher, the
lower, the one whose peak stands out more, and the peak of their summed spectra (each scaled to sum to one). Which of
them to use is chosen on the tune people too (`chosen` in the scores); every one is reported.

Every score is on the test people, on the windows both runs share, beside guessing the tune people's mean rate; a
difference between two estimates is paired by window, its 95 % interval from resampling people.

`--reference FILE` takes a CSV of `person,step,window,ok` (1 where a second sensor confirms the fingertip's rate):
every score is then given a second time on the confirmed windows alone, with the settings left as they were.

Writes `OUT_DIR/scores.json` and `OUT_DIR/windows.csv` (each test window's rates).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

LOW_BPM, HIGH_BPM = 30.0, 180.0
GRID = {"low": (30.0, 40.0, 45.0), "tilt": (0.0, 0.5, 1.0, 1.5, 2.0), "harmonic": (0.0, 0.5, 1.0)}
PLAIN = {"low": LOW_BPM, "tilt": 0.0, "harmonic": 0.0}
APART_BPM = 12.0


def load_run(run: Path) -> dict:
    """{(person, step, window): (pulse [samples], model rate as scored, fingertip rate)} and the pulse's sampling rate."""
    with (run / "windows.csv").open() as f:
        table = list(csv.DictReader(f))
    pulses, out, hz = {}, {}, None
    for r in table:
        video = (r["person"], r["step"])
        if video not in pulses:
            path = run / "pulse" / f"{video[0]}_{video[1]}.npz"
            if not path.is_file():
                raise SystemExit(f"{path} is missing: {run} was not scored with --save-pulse, or not to its end")
            with np.load(path) as z:
                pulses[video], hz = z["model"], float(z["hz"])
        out[(*video, int(r["window"]))] = (pulses[video][int(r["window"])], float(r["hr_model"]), float(r["hr_truth"]))
    return {"windows": out, "hz": hz}


def spectra(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """(bpm, power [windows, bpm]) from 0 to twice the highest rate, by the scorers' own Welch settings."""
    from scipy.signal import welch
    f, q = welch(x, fs, nfft=int(1e5 / fs), nperseg=min(x.shape[-1] - 1, 256), axis=-1)
    keep = f * 60 <= 2 * HIGH_BPM + 1
    return f[keep] * 60, q[:, keep]


def weighted(bpm: np.ndarray, q: np.ndarray, low: float, tilt: float, harmonic: float,
             slack: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(bpm, the readout's score of each rate) over the rates it may answer. With `slack`, a rate that is lower than its
    neighbour by no more than that share counts as a peak too: what float32 may make of a tie."""
    keep = (bpm > low) & (bpm < HIGH_BPM)
    i = np.flatnonzero(keep)
    s = q[:, i] * bpm[i] ** tilt
    if harmonic:
        j = np.clip(2 * i, 0, len(bpm) - 1)  # bpm runs from 0 in even steps, so twice the index is twice the rate
        # only a peak has a harmonic (not the side of a slow wave that lies at half the pulse), and it counts for no more
        # than the peak itself (else a small bump at half the pulse would be given the pulse's power)
        top = np.zeros(s.shape, bool)
        top[:, 1:-1] = (s[:, 1:-1] >= s[:, :-2] * (1 - slack)) & (s[:, 1:-1] >= s[:, 2:] * (1 - slack))
        s = s + harmonic * top * np.minimum(q[:, j] * bpm[j] ** tilt, s)
    return bpm[i], s


def peak(bpm: np.ndarray, s: np.ndarray) -> np.ndarray:
    return bpm[np.argmax(s, axis=1)]


def lead(bpm: np.ndarray, s: np.ndarray) -> np.ndarray:
    """How many times the highest peak stands over the highest score more than 12 bpm away from it."""
    top = s.max(axis=1)
    far = np.abs(bpm[None] - peak(bpm, s)[:, None]) > APART_BPM
    return top / np.maximum(np.where(far, s, 0).max(axis=1), 1e-30)


def settings() -> list[dict]:
    return [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]


def tune(bpm: np.ndarray, q: np.ndarray, truth: np.ndarray) -> tuple[dict, list[dict]]:
    """The setting with the lowest mean absolute error, the plainest one on a tie, and every setting's error."""
    tried = [{**s, "mae": float(np.abs(peak(*weighted(bpm, q, **s)) - truth).mean())} for s in settings()]
    best = min(tried, key=lambda t: t["mae"])
    return {k: best[k] for k in GRID}, tried


def share(s: np.ndarray) -> np.ndarray:
    return s / np.maximum(s.sum(axis=1, keepdims=True), 1e-30)


def ensembles(bpm: np.ndarray, qa: np.ndarray, qb: np.ndarray, set_a: dict, set_b: dict) -> dict[str, np.ndarray]:
    ba, sa = weighted(bpm, qa, **set_a)
    bb, sb = weighted(bpm, qb, **set_b)
    a, b = peak(ba, sa), peak(bb, sb)
    low = max(set_a["low"], set_b["low"])
    both = share(sa[:, ba > low]) + share(sb[:, bb > low])
    return {"mean": (a + b) / 2, "higher": np.maximum(a, b), "lower": np.minimum(a, b),
            "clearer": np.where(lead(ba, sa) >= lead(bb, sb), a, b), "summed spectra": peak(ba[ba > low], both)}


def estimates(bpm: np.ndarray, qa: np.ndarray, qb: np.ndarray, tuned_a: dict, tuned_b: dict, names: list[str]) -> dict:
    out = {}
    for label, sa, sb in (("plain", PLAIN, PLAIN), ("tuned", tuned_a, tuned_b)):
        out[f"{names[0]}, {label}"] = peak(*weighted(bpm, qa, **sa))
        out[f"{names[1]}, {label}"] = peak(*weighted(bpm, qb, **sb))
        out |= {f"{k}, {label}": v for k, v in ensembles(bpm, qa, qb, sa, sb).items()}
    return out


def by_person(person: np.ndarray, draws: int, seed: int = 7) -> list[np.ndarray]:
    """Bootstrap draws of window indices: people drawn with replacement, a person's windows together."""
    people = np.unique(person)
    rows = {p: np.flatnonzero(person == p) for p in people}
    rng = np.random.default_rng(seed)
    return [np.concatenate([rows[p] for p in rng.choice(people, len(people))]) for _ in range(draws)]


def interval(x: np.ndarray, draws: list[np.ndarray]) -> list[float]:
    """Mean of x with its 95 % interval."""
    lo, hi = np.percentile([x[i].mean() for i in draws], [2.5, 97.5])
    return [round(float(v), 3) for v in (x.mean(), lo, hi)]


def alike(ea: np.ndarray, eb: np.ndarray) -> dict:
    """How alike two models' errors are (bpm, signed)."""
    from scipy.stats import spearmanr
    ga, gb = np.abs(ea) <= 5, np.abs(eb) <= 5
    agree = np.abs(ea - eb) <= 5
    return {"error_pearson": float(np.corrcoef(ea, eb)[0, 1]), "absolute_error_spearman": float(spearmanr(abs(ea), abs(eb))[0]),
            "both_within_5": float((ga & gb).mean()), "only_first": float((ga & ~gb).mean()),
            "only_second": float((~ga & gb).mean()), "neither": float((~ga & ~gb).mean()),
            "agree_with_each_other_within_5": float(agree.mean()),
            "mae_where_they_agree": float(np.abs(ea[agree]).mean()) if agree.any() else None,
            "mae_where_they_do_not": float(np.abs(ea[~agree]).mean()) if (~agree).any() else None,
            "mae_if_the_better_were_known": float(np.minimum(abs(ea), abs(eb)).mean())}


def score(est: dict[str, np.ndarray], truth: np.ndarray, person: np.ndarray, guess: float, against: list[str],
          draws: int) -> dict:
    d = by_person(person, draws)
    out = {}
    for name, x in {**est, "guess": np.full(len(truth), guess)}.items():
        e = np.abs(x - truth)
        out[name] = {"mae": interval(e, d), "median_error": float(np.median(e)), "within_5": interval((e <= 5) * 1.0, d),
                     "over_10": float((e > 10).mean()), "bias": float((x - truth).mean()),
                     "pearson": float(np.corrcoef(x, truth)[0, 1]) if np.ptp(x) > 0 else None,
                     "mae_minus": {c: interval(e - np.abs(est[c] - truth), d) for c in against if c != name}}
    return out


def paired(run_a: Path, run_b: Path) -> dict:
    """Both runs' windows in one order: keys, person, truth, and each model's spectra."""
    a, b = load_run(run_a), load_run(run_b)
    keys = sorted(set(a["windows"]) & set(b["windows"]))
    if not keys:
        raise SystemExit(f"{run_a} and {run_b} share no window")
    if a["hz"] != b["hz"]:
        raise SystemExit(f"{run_a} is at {a['hz']} Hz and {run_b} at {b['hz']} Hz")
    ta, tb = (np.array([r["windows"][k][2] for k in keys]) for r in (a, b))
    if np.abs(ta - tb).max() > 0.01:
        raise SystemExit(f"{run_a} and {run_b} give different fingertip rates for the same window")
    bpm, qa = spectra(np.array([a["windows"][k][0] for k in keys], float), a["hz"])
    _, qb = spectra(np.array([b["windows"][k][0] for k in keys], float), b["hz"])
    return {"keys": keys, "person": np.array([k[0] for k in keys]), "truth": ta, "bpm": bpm, "qa": qa, "qb": qb,
            "scored": [np.array([r["windows"][k][1] for k in keys]) for r in (a, b)],
            "dropped": [len(a["windows"]) - len(keys), len(b["windows"]) - len(keys)]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tune", type=Path, nargs=2, required=True, metavar=("RUN_A", "RUN_B"))
    ap.add_argument("--test", type=Path, nargs=2, required=True, metavar=("RUN_A", "RUN_B"))
    ap.add_argument("--names", nargs=2, required=True, metavar=("A", "B"))
    ap.add_argument("--reference", type=Path, help="CSV of person,step,window,ok: windows a second sensor confirms")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} is not empty: write a new version")
    tu, te = paired(*a.tune), paired(*a.test)
    shared = set(tu["person"]) & set(te["person"])
    if shared:
        raise SystemExit(f"{len(shared)} people are in both the tune and the test runs, e.g. {sorted(shared)[0]}")
    for name, q, scored in zip(a.names, (te["qa"], te["qb"]), te["scored"]):
        off = np.abs(peak(*weighted(te["bpm"], q, **PLAIN)) - scored)
        if (off > 0.5).mean() > 0.01:
            raise SystemExit(f"{name}: the plain readout differs from the scored rate on {(off > 0.5).sum()} windows")
    set_a, tried_a = tune(tu["bpm"], tu["qa"], tu["truth"])
    set_b, tried_b = tune(tu["bpm"], tu["qb"], tu["truth"])
    on_tune = {k: float(np.abs(v - tu["truth"]).mean())
               for k, v in estimates(tu["bpm"], tu["qa"], tu["qb"], set_a, set_b, a.names).items()}
    chosen = min(on_tune, key=on_tune.get)
    est = estimates(te["bpm"], te["qa"], te["qb"], set_a, set_b, a.names)
    against = [f"{a.names[0]}, plain", f"{a.names[1]}, plain", f"{a.names[1]}, tuned"]
    guess = float(tu["truth"].mean())

    def report(sel: np.ndarray) -> dict:
        e = {k: v[sel] for k, v in est.items()}
        t = te["truth"][sel]
        return {"windows": int(sel.sum()), "people": int(len(np.unique(te["person"][sel]))),
                "alike": {r: alike(e[f"{a.names[0]}, {r}"] - t, e[f"{a.names[1]}, {r}"] - t) for r in ("plain", "tuned")},
                "estimates": score(e, t, te["person"][sel], guess, against, a.draws)}

    result = {"tune": [str(p) for p in a.tune], "test": [str(p) for p in a.test], "windows_in_one_run_only": te["dropped"],
              "tune_windows": len(tu["keys"]), "tune_people": int(len(np.unique(tu["person"]))),
              "readout": {a.names[0]: set_a, a.names[1]: set_b}, "chosen": chosen, "mae_on_tune": on_tune,
              "all_windows": report(np.ones(len(te["truth"]), bool))}
    if a.reference:
        with a.reference.open() as f:
            ok = {(r["person"], r["step"], int(r["window"])): r["ok"] == "1" for r in csv.DictReader(f)}
        known = np.array([k in ok for k in te["keys"]])
        result["reference"] = {"file": str(a.reference), "windows_checked": int(known.sum()),
                               "windows_unchecked": int((~known).sum())}
        result["confirmed_windows"] = report(np.array([ok.get(k, False) for k in te["keys"]]))
    result["every_setting_on_tune"] = {a.names[0]: tried_a, a.names[1]: tried_b}
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "windows.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["person", "step", "window", "hr_truth", *est])
        for i, k in enumerate(te["keys"]):
            w.writerow([*k, f"{te['truth'][i]:.2f}", *(f"{v[i]:.2f}" for v in est.values())])
    (a.out / "scores.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "every_setting_on_tune"}, indent=1))


if __name__ == "__main__":
    main()
