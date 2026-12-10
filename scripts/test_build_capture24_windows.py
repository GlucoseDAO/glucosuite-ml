"""build_capture24_windows.py on a small file in Capture-24's own layout, with windows whose answer is known."""
import gzip

import numpy as np
import pytest

pl = pytest.importorskip("polars")

SIT = "home activity;miscellaneous;sitting;9060 sitting reading;MET 1.3"
EAT = "leisure;eating;13030 eating sitting indoor/outdoor;MET 1.5"
UNCLEAR = "home activity;miscellaneous;sitting;9030 sitting desk work (with or without eating at the same time);MET 1.5"


@pytest.fixture
def capture(tmp_path):
    (tmp_path / "annotation-label-dictionary.csv").write_text(
        "annotation,label:WillettsSpecific2018\n"
        f'"{SIT}",sitting\n"{EAT}",sitting\n"{UNCLEAR}",sitting\n')
    (tmp_path / "metadata.csv").write_text("pid,age,sex\nP001,38-52,F\n")
    # windows: sitting, eating, a window mixing both, unclear, eating with a missing value, then 300 spare rows
    plan = [SIT] * 1000 + [EAT] * 1000 + [SIT] * 500 + [EAT] * 500 + [UNCLEAR] * 1000 + [EAT] * 1000 + [SIT] * 300
    n = len(plan)
    rng = np.random.default_rng(0)
    xyz = rng.normal(size=(n, 3)).astype(np.float32)
    lines = ["time,x,y,z,annotation"]
    for i in range(n):
        x = "" if i == 4500 else f"{xyz[i, 0]:.6f}"
        lines.append(f'2016-11-13 02:18:{i // 100:02d}.{i % 100:02d}0000,{x},{xyz[i, 1]:.6f},{xyz[i, 2]:.6f},"{plan[i]}"')
    with gzip.open(tmp_path / "P001.csv.gz", "wt") as f:
        f.write("\n".join(lines) + "\n")
    return tmp_path, xyz


def test_windows_keep_only_pure_labels_and_average_to_25_hz(capture, tmp_path_factory):
    from build_capture24_windows import label_map, person_windows
    src, xyz = capture
    mapping, labels = label_map(src / "annotation-label-dictionary.csv")
    assert "eating" in labels and "unclear" not in labels
    x, y, starts, dropped = person_windows(src / "P001.csv.gz", mapping, labels)
    assert [labels[k] for k in y] == ["sitting", "eating"]  # the mixed, unclear and gappy windows are gone
    assert dropped == {"mixed or unlabelled": 1, "unclear eating": 1, "missing values": 1}
    assert x.shape == (2, 250, 3)
    assert np.allclose(x[1].astype(np.float32), xyz[1000:2000].reshape(250, 4, 3).mean(1), atol=2e-3)
    assert starts[1].startswith("2016-11-13 02:18:10")
