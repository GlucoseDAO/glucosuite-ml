"""score_voice_strain_voiced.py: VOICED's info files and the AUROC with its interval, on inputs whose answer is known."""
import numpy as np
import pytest

pytest.importorskip("sklearn")


def test_info_reads_voiced_layout(tmp_path):
    from score_voice_strain_voiced import info
    p = tmp_path / "voice001-info.txt"
    p.write_text("ID:\tvoice001\n\t\nAge:\t32\nGender:\tm\nDiagnosis:\thyperkinetic dysphonia\nVoice Handicap Index (VHI) Score:\t15\n")
    d = info(p)
    assert d["Diagnosis"] == "hyperkinetic dysphonia" and d["Age"] == "32" and d["Voice Handicap Index (VHI) Score"] == "15"


def test_auroc_interval_brackets_the_estimate():
    from score_voice_strain_voiced import auroc_ci
    y = np.array([0] * 30 + [1] * 30)
    perfect = auroc_ci(y, y + 0.0)
    assert perfect["auroc"] == 1.0 and perfect["lo"] == 1.0
    noisy = auroc_ci(y, y + np.random.default_rng(0).normal(0, 1.0, 60))
    assert 0.5 < noisy["auroc"] < 1.0 and noisy["lo"] <= noisy["auroc"] <= noisy["hi"]
    assert (noisy["n_disordered"], noisy["n_healthy"]) == (30, 30)
