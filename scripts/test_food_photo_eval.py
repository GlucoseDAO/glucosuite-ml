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
