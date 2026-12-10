"""food_heads_lodo.py: which dataset a photo set belongs to."""


def test_dataset_of():
    from food_heads_lodo import dataset_of
    assert [dataset_of(s) for s in ("n5k_train", "n5k_test", "nv_train", "fpb_test", "omni_train")] == ["n5k", "n5k", "nv", "fpb", "omni"]
