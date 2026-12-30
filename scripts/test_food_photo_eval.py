"""The OpenRouter estimator's pieces that need no network: the cached file name, the key, the answer."""
import food_photo_eval as fpe

# The text an OpenRouter call cached for a Nutrition5k dish (qwen/qwen4-35b-a3b, 2026-12-10), usage line included.
RECORDED = ('{"carbs_g": 32, "mass_g": 310, "fat_g": 14, "protein_g": 21, "kcal": 340, '
            '"items": ["rice", "chicken", "broccoli"]}\n'
            'USAGE {"prompt_tokens": 612, "completion_tokens": 431, "cost": 0.00017}\n')


def test_safe_names_have_no_path_separators():
    for name in ("or:qwen/qwen4-35b-a3b", "or:moonshotai/kimi-k3.1-pro:batch", "claude-sonnet"):
        assert "/" not in fpe.safe(name) and ":" not in fpe.safe(name)
    assert fpe.safe("claude-sonnet") == "claude-sonnet"  # the existing caches keep their names
    assert fpe.safe("or:a/b") != fpe.safe("or:a_c")


def test_key_from_environment(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    assert fpe.openrouter_key() == "sk-test"


def test_recorded_answer_parses_past_the_usage_line():
    got = fpe.answer(RECORDED)
    assert {k: got[k] for k in fpe.FIELDS} == {"kcal": 340, "mass_g": 310, "fat_g": 14, "carbs_g": 32, "protein_g": 21}
    assert got["items"] == ["rice", "chicken", "broccoli"]


def test_cut_off_answer_is_unknown_not_zero():
    assert fpe.answer('\nUSAGE {"prompt_tokens": 314, "completion_tokens": 6000, "cost": 0.004}\n') is None


# Two answers for one dish: the first carries every field, the second carbohydrates only, as the fine-tuned
# small models do. Truth is the dish's measured values.
CARBS_ONLY = {"dish": "dish_1", "estimator": "carbs-only", "true_carbs_g": 30.0, "true_mass_g": 200.0,
              "true_kcal": 250.0, "true_fat_g": 5.0, "true_protein_g": 10.0,
              "est_carbs_g": 20.0, "est_mass_g": None, "est_kcal": None, "est_fat_g": None, "est_protein_g": None}
FULL = {**CARBS_ONLY, "estimator": "full", "est_carbs_g": 35.0, "est_mass_g": 150.0, "est_kcal": 300.0,
        "est_fat_g": 4.0, "est_protein_g": 9.0}


def test_an_estimator_without_mass_or_calories_is_scored_on_carbohydrates():
    row = fpe.summary_row("carbs-only", [CARBS_ONLY])
    assert row["carbs_mae_g"] == 10.0 and row["dishes"] == 1
    assert row["mass_g_mae"] is None and row["mass_g_dishes"] == 0
    assert row["kcal_mae"] is None and row["kcal_dishes"] == 0


def test_mass_and_calories_are_scored_over_the_answers_that_carry_them():
    row = fpe.summary_row("mixed", [CARBS_ONLY, FULL])
    assert row["dishes"] == 2
    assert row["mass_g_mae"] == 50.0 and row["mass_g_dishes"] == 1  # 150 against 200, the other answer absent
    assert row["kcal_mae"] == 50.0 and row["kcal_dishes"] == 1


def test_the_mean_of_several_answers_skips_the_ones_without_the_field():
    assert fpe.mean_present([CARBS_ONLY, FULL], "carbs_g") == 27.5
    assert fpe.mean_present([CARBS_ONLY, FULL], "mass_g") == 150.0  # not 75: the absent answer is no zero
    assert fpe.mean_present([CARBS_ONLY], "kcal") is None
