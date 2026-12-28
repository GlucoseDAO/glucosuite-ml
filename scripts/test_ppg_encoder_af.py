"""ppg_encoder_af.py: the two encoders' preparations, the probe's split and readings, and the real encoders on real
PulseWatch segments where the cluster holds them."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pl = pytest.importorskip("polars")
pytest.importorskip("scipy")
import ppg_encoder_af as enc  # noqa: E402

DATA = Path(os.environ.get("GLUCOWATCH_DATA", "/nonexistent"))  # the account's large-file area
SEGMENTS = DATA / "benchmark/pulsewatch-segments-v3/segments.parquet"
CODE = {"papagei-s": DATA / "vendor/papagei-foundation-model", "anyppg": DATA / "vendor/AnyPPG"}
WEIGHTS = {"papagei-s": DATA / "papagei-s-v1/papagei_s.pt", "anyppg": DATA / "vendor/AnyPPG/load_anyppg/anyppg_ckpt.pth"}


def pulse(n: int, hz: float, seconds: int = 30, rate: int = 50, seed: int = 0) -> np.ndarray:
    """n segments of a pulse at `hz` with a harmonic, a slow drift and noise, at `rate`."""
    rng = np.random.default_rng(seed)
    t = np.arange(seconds * rate) / rate
    one = np.sin(2 * np.pi * hz * t) + 0.3 * np.sin(4 * np.pi * hz * t) + 2 * np.sin(2 * np.pi * 0.05 * t)
    return np.stack([one + 0.05 * rng.normal(size=t.size) + 100 * k for k in range(n)]).astype(np.float32)


def peak_hz(window: np.ndarray, rate: int = 125) -> float:
    spectrum = np.abs(np.fft.rfft(window * np.hanning(window.size)))
    return float(np.fft.rfftfreq(window.size, 1 / rate)[np.argmax(spectrum)])


@pytest.mark.parametrize("name", ["papagei-s", "anyppg"])
def test_a_segment_becomes_three_standardised_125_hz_windows_that_keep_the_pulse(name):
    ppg = pulse(4, 1.3)
    windows, flat = enc.PREPARE[name](ppg)
    assert windows.shape == (12, 1250) and windows.dtype == np.float32 and flat == 0
    # z-scored before resampling (PaPaGei) or after (AnyPPG): the mean is near 0 and the spread near 1 either way
    assert np.allclose(windows.mean(axis=1), 0, atol=0.05)
    assert np.allclose(windows.std(axis=1), 1, atol=0.1)
    # the pulse frequency survives the filter and the resampling, and an offset of 3,000 units changes nothing
    assert all(abs(peak_hz(w) - 1.3) <= 0.1 for w in windows)
    shifted, _ = enc.PREPARE[name](ppg[:1] + 3000)
    assert np.allclose(windows[:3], shifted, atol=1e-3)


def test_the_drift_below_half_a_hertz_is_taken_out_by_both_filters():
    ppg = pulse(1, 1.3)
    for name in enc.PREPARE:
        windows, _ = enc.PREPARE[name](ppg)
        spectrum = np.abs(np.fft.rfft(windows[0]))
        freqs = np.fft.rfftfreq(1250, 1 / 125)
        assert spectrum[(freqs > 0) & (freqs < 0.2)].max() < 0.1 * spectrum.max()


def test_a_flat_segment_is_fed_as_zeros_and_counted():
    ppg = np.vstack([np.full((1, 1500), 7.0, dtype=np.float32), pulse(1, 1.0)])
    for name in enc.PREPARE:
        windows, flat = enc.PREPARE[name](ppg)
        assert flat == 3
        assert np.all(np.isfinite(windows))
        assert np.allclose(windows[:3], 0, atol=1e-6)


def test_the_ratio_to_125_hz_is_reduced():
    assert enc.ratio(50) == (5, 2)
    assert enc.ratio(125) == (1, 1)
    assert enc.ratio(64) == (125, 64)


def test_trial_is_the_first_digit():
    assert list(enc.trial(["002", "315", "401"])) == ["0xx", "3xx", "4xx"]


def test_the_probe_finds_a_separable_case_by_subject_and_never_scores_a_seen_subject():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(1)
    subjects = np.repeat(np.arange(20), 30)
    y = (subjects < 6).astype(int)
    x = rng.normal(size=(len(y), 8)).astype(np.float32)
    x[:, 0] += 3 * y
    score, flag = enc.probe_out_of_fold(x, y, subjects, folds=5, seed=0)
    assert np.isfinite(score).all()
    assert enc.rm11.auroc(y, score) > 0.95
    assert flag[y == 1].mean() > 0.9 and (~flag[y == 0]).mean() > 0.9
    # with the label moved to a column nobody sees, the probe falls to chance
    noise, _ = enc.probe_out_of_fold(rng.normal(size=x.shape).astype(np.float32), y, subjects, folds=5, seed=0)
    assert 0.25 < enc.rm11.auroc(y, noise) < 0.75


def test_paired_difference_is_zero_against_itself_and_signed():
    table = pl.DataFrame({"subject": np.repeat(["001", "002", "003", "004"], 10),
                          "label": np.tile([0] * 7 + [1] * 3, 4)})
    y = (table["label"] == 1).to_numpy()
    good = y + np.linspace(0, 0.5, 40)
    weak = np.linspace(0, 1, 40)
    calls = {"shannon": (good, None), "same": (good.copy(), None), "weak": (weak, None)}
    out = {r["method"]: r for r in enc.paired(table, calls, "shannon", draws=200, seed=0).iter_rows(named=True)}
    assert out["same"]["auroc_minus_reference"] == 0 and out["same"]["lo"] == 0 == out["same"]["hi"]
    expected = enc.rm11.auroc(y.astype(int), weak) - enc.rm11.auroc(y.astype(int), good)
    assert out["weak"]["auroc_minus_reference"] == pytest.approx(expected)
    assert out["weak"]["hi"] < 0


def test_within_trial_skips_a_trial_with_one_class():
    table = pl.DataFrame({"subject": ["001", "002", "401", "402"], "label": [0, 0, 1, 0]})
    rows = enc.within_trial(table, {"m": (np.array([0.1, 0.2, 0.9, 0.3]), None)}, "all")
    assert [(r["trial"], r["auroc"]) for r in rows] == [("4xx", 1.0)]


def test_a_wrong_weight_file_is_refused(tmp_path):
    fake = tmp_path / "w.pt"
    fake.write_bytes(b"not the weights")
    assert enc.weight_digest(fake, "md5") != enc.ENCODERS["papagei-s"]["digest"][1]
    if CODE["anyppg"].exists():
        with pytest.raises(SystemExit, match="weights"):
            enc.load_encoder("anyppg", CODE["anyppg"], fake, "cpu")


@pytest.mark.parametrize("name", ["papagei-s", "anyppg"])
def test_the_real_encoder_embeds_real_watch_segments(name):
    """On the cluster (GLUCOWATCH_DATA set): the pinned code and weights, five real PulseWatch segments, 512 finite numbers each, the mean
    of the segment's three windows, and the same answer when run again."""
    torch = pytest.importorskip("torch")
    if not (SEGMENTS.exists() and CODE[name].exists() and WEIGHTS[name].exists()):
        pytest.skip("cluster data not here")
    ppg = np.stack(pl.read_parquet(SEGMENTS, n_rows=5)["ppg"].to_numpy()).astype(np.float32)
    encoder = enc.load_encoder(name, CODE[name], WEIGHTS[name], "cpu")
    emb, flat = enc.embed_segments(ppg, name, encoder, "cpu", batch=2)
    assert emb.shape == (5, 512) and np.isfinite(emb).all()
    windows, _ = enc.PREPARE[name](ppg[:1])
    with torch.inference_mode():
        each = encoder(torch.from_numpy(windows).unsqueeze(1)).numpy()
    assert np.allclose(emb[0], each.mean(axis=0), atol=1e-4)
    again, _ = enc.embed_segments(ppg, name, encoder, "cpu", batch=5)
    assert np.allclose(emb, again, atol=1e-4)
    assert not np.allclose(emb[0], emb[1])
