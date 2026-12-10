"""rm13_heads_curve: the subsample keeps whole groups and the asked share of each source."""
from __future__ import annotations

import numpy as np

import rm13_heads_curve as hc


def test_subsample_keeps_whole_groups_and_the_share_of_each_source():
    groups = np.array(["a", "a", "b", "c", "c", "c", "d", "x", "y", "z", "w"])
    sets = np.array(["nv_train"] * 7 + ["n5k_train"] * 4)
    keep = hc.subsample(groups, sets, 0.5, 0)
    kept = set(groups[keep])
    for g in np.unique(groups):
        assert keep[groups == g].all() or not keep[groups == g].any()  # a group is kept whole or not at all
    assert len(kept & {"a", "b", "c", "d"}) == 2 and len(kept & {"x", "y", "z", "w"}) == 2


def test_the_whole_share_keeps_everything():
    groups = np.array(["a", "b", "c"])
    assert hc.subsample(groups, np.array(["s"] * 3), 1.0, 0).all()
