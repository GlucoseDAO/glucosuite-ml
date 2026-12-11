"""gait_reference_pair.py: reading WISDM rows and resampling onto one 100 Hz clock, with answers known."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from gait_reference_pair import read_wisdm, resample  # noqa: E402


def test_read_keeps_one_subject_and_activity_in_time_order(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("1644,A,300,1,2,3;\n1644,B,200,9,9,9;\n1600,A,100,9,9,9;\n1644,A,100,4,5,6;\n")
    rows = read_wisdm(p, 1644)
    assert rows[:, 0].tolist() == [100, 300] and rows[0, 1:].tolist() == [4, 5, 6]
    with pytest.raises(SystemExit):
        read_wisdm(p, 1700)


def test_resample_starts_at_the_later_sensor_and_interpolates_linearly():
    acc = np.array([[0, 0, 0, 0], [40e6, 4, 8, 12]], float)  # 0 to 40 ms
    gyr = np.array([[10e6, 1, 1, 1], [50e6, 1, 1, 1]], float)  # 10 to 50 ms
    x, t0 = resample(acc, gyr)
    assert t0 == 10_000_000 and x.shape == (6, 4)  # 10, 20, 30, 40 ms
    assert np.allclose(x[0], [1, 2, 3, 4]) and np.allclose(x[2], [3, 6, 9, 12]) and np.allclose(x[3:], 1)
    with pytest.raises(SystemExit):
        resample(acc, np.array([[50e6, 1, 1, 1], [60e6, 1, 1, 1]]))
