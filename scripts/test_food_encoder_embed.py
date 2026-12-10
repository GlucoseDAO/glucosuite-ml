"""food_encoder_embed.py: the photo list (training sets and tests, a missing photo refused) and the pooling choice."""
from __future__ import annotations

import json
from pathlib import Path

import pytest


def food(root: Path, drop: str | None = None) -> Path:
    base = root / "nutrition5k"
    (base / "finetune").mkdir(parents=True)
    for name, ids in {"train.jsonl": ["d1"], "train_nv.jsonl": ["nv-a-0"], "train_fpb.jsonl": ["fpb-x"]}.items():
        with (base / "finetune" / name).open("w") as f:
            for i in ids:
                (base / "imgs" / i).mkdir(parents=True)
                (base / "imgs" / i / "p.png").write_bytes(b"")
                f.write(json.dumps({"dish": i, "photo": f"imgs/{i}/p.png"}) + "\n")
    for folder in ("nutrition5k", "nutritionverse-real/test60", "fpb/test60"):
        (root / folder).mkdir(parents=True, exist_ok=True)
        (root / folder / "estimates.csv").write_text("dish,estimator\nt2,a\nt1,a\nt1,b\n")
        for d in ("t1", "t2"):
            (root / folder / "img" / d).mkdir(parents=True, exist_ok=True)
            if not (drop == folder and d == "t2"):
                (root / folder / "img" / d / "rgb.png").write_bytes(b"")
    return root


def test_every_set_once_tests_sorted(tmp_path):
    from food_encoder_embed import photos
    got = photos(food(tmp_path))
    assert [(s, i) for s, i, _ in got] == [("n5k_train", "d1"), ("nv_train", "nv-a-0"), ("fpb_train", "fpb-x"),
                                          ("n5k_test", "t1"), ("n5k_test", "t2"), ("nv_test", "t1"), ("nv_test", "t2"),
                                          ("fpb_test", "t1"), ("fpb_test", "t2")]


def test_a_missing_photo_is_refused(tmp_path):
    from food_encoder_embed import photos
    with pytest.raises(SystemExit, match="1 photos missing"):
        photos(food(tmp_path, drop="fpb/test60"))


def test_pooling_by_family():
    from food_encoder_embed import pooling
    assert pooling("facebook/dinov2-base") == "cls+mean"
    assert pooling("google/siglip2-base-patch16-224") == "image_features"
    assert pooling("facebook/ijepa_vith14_1k") == "mean"


def test_remote_code_needs_a_pinned_revision(tmp_path, monkeypatch):
    import sys
    from food_encoder_embed import main
    monkeypatch.setattr(sys, "argv", ["x", "--food", str(food(tmp_path)), "--out", str(tmp_path / "out"),
                                      "--model", "google/tipsv2-l14", "--trust-remote-code"])
    with pytest.raises(SystemExit, match="needs --revision"):
        main()
