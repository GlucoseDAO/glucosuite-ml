"""rm13_leave_one_out: every split of the food tests maps to one whole source."""
from __future__ import annotations

import rm13_leave_one_out as lo
from food_encoder_heads import TESTS


def test_every_test_and_training_split_has_a_source():
    for test in TESTS:
        assert test in lo.SOURCE
        assert test.replace("_test", "_train") in lo.SOURCE
        assert lo.SOURCE[test] == lo.SOURCE[test.replace("_test", "_train")]
