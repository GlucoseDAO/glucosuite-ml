import pytest

np = pytest.importorskip("numpy")
pl = pytest.importorskip("polars")
pytest.importorskip("sklearn")


def plates(n: int, seed: int, cameras=("A", "B")):
    """Dishes whose mass is footprint plus height: the overhead view sees only the footprint, a side view only the
    height, each with a little noise, so only a head reading both views can know the mass."""
    rng = np.random.default_rng(seed)
    area, height = rng.uniform(50, 150, n), rng.uniform(20, 120, n)
    mass = area + height
    over = {f"dish_{k}": np.r_[area[k], rng.normal(0, 1, 3)] for k in range(n)}
    side = {f"dish_{k}/camera_{c}": np.r_[height[k] + rng.normal(0, 1), rng.normal(0, 1, 3)]
            for k in range(n) for c in cameras}
    truth = {f"dish_{k}": {"mass": float(mass[k]), "carbs": None} for k in range(n)}
    return over, side, truth


def table(parts: dict[str, dict[str, np.ndarray]]) -> pl.DataFrame:
    rows = [{"set": s, "id": i, **{f"emb_{j}": float(v) for j, v in enumerate(vec)}}
            for s, d in parts.items() for i, vec in d.items()]
    return pl.DataFrame(rows)


def test_a_dish_with_no_side_frame_or_no_truth_has_no_row():
    from food_two_view import n5k_rows
    over, side, truth = plates(6, 1)
    del side["dish_0/camera_A"], side["dish_0/camera_B"]
    del truth["dish_1"]
    rows = n5k_rows(table({"n5k_train": over, "n5k_side": side}), "n5k_train", truth)
    assert {r["group"] for r in rows} == {f"dish_{k}" for k in range(2, 6)}
    assert sorted(r["id"] for r in rows) == sorted(f"dish_{k}/camera_{c}" for k in range(2, 6) for c in "AB")
    assert all(np.array_equal(r["top"], over[r["group"]]) and np.array_equal(r["side"], side[r["id"]]) for r in rows)


def test_the_head_that_reads_both_views_finds_what_neither_view_holds_alone():
    from food_two_view import fit_and_score, n5k_rows, pair_rows, summarise
    over, side, truth = plates(200, 2)
    t_over, t_side, t_truth = plates(60, 3)  # two shots of each test portion, as ECUSTFD takes several
    shot = {"A": 1, "B": 2}
    emb = table({"n5k_train": over, "n5k_side": side,
                 "pair_top": {f"p{d.split('_')[1]}({shot[c]})": t_over[d] for d in t_over for c in "AB"},
                 "pair_side": {f"p{i.split('/')[0].split('_')[1]}({shot[i[-1]]})": v for i, v in t_side.items()}})
    train = n5k_rows(emb, "n5k_train", truth)
    pairs = pair_rows(emb, "pair_top", "pair_side",
                      {f"p{d.split('_')[1]}({k})": t_truth[d] for d in t_truth for k in (1, 2)})
    assert len(pairs) == 120
    lines = {(x["head"], x["target"]): x for x in summarise(fit_and_score(train, {"pairs": pairs}))}
    assert set(lines) == {(h, "mass") for h in ("overhead", "side", "two_sides", "both")}  # no carbs truth, no line
    both, over_only = lines[("both", "mass")], lines[("overhead", "mass")]
    assert both["mae"] < 0.2 * min(lines[(h, "mass")]["mae"] for h in ("overhead", "side", "two_sides"))
    assert both["diff_hi"] < 0 and over_only["diff_vs_overhead"] is None
    assert both["groups"] == 60 and both["n"] == 120


def test_the_interval_resamples_whole_groups_not_rows():
    from food_two_view import clustered_interval
    values = np.r_[np.zeros(50), np.ones(50)]
    by_row = clustered_interval(values, [f"g{k}" for k in range(100)])
    two_groups = clustered_interval(values, ["a"] * 50 + ["b"] * 50)
    assert by_row[1] - by_row[0] < 0.3
    assert two_groups == (0.0, 1.0)  # two groups: a resample is all a, all b, or both


def test_a_portion_with_one_side_photo_has_no_row_and_the_second_side_is_another_photo():
    from food_two_view import with_second_side
    rows = [{"id": i, "group": i.split("(")[0], "side": np.array([float(k)])}
            for k, i in enumerate(["a(1)", "a(2)", "a(3)", "b(1)"])]
    out = with_second_side(rows)
    assert [r["id"] for r in out] == ["a(1)", "a(2)", "a(3)"]
    assert [float(r["side2"][0]) for r in out] == [1.0, 2.0, 0.0]
