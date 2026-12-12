"""ridge_fit: the probe's fit, on features whose true linear relation to age is known."""
import numpy as np
import pytest

from faceage_probe import ridge_fit, ridge_predict


def make(n, d=12, noise=0.5, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(3.0, 2.0, (n, d))
    w = np.linspace(-2, 2, d)
    return x, x @ w + 40 + rng.normal(0, noise, n)


def test_recovers_a_linear_age_and_predicts_unseen_rows():
    x, y = make(2000)
    xv, yv = make(500, seed=1)
    xt, yt = make(500, seed=2)
    fit = ridge_fit(x, y, xv, yv)
    err = np.abs(ridge_predict(fit, xt) - yt).mean()
    # the noise is N(0, 0.5): its mean absolute value is 0.5 * sqrt(2/pi) ~ 0.40
    assert err < 0.45
    assert fit["valid_mae"][fit["lambda"]] == min(fit["valid_mae"].values())


def test_strength_is_chosen_on_validation_rows():
    # few rows, many useless features: a strong penalty must win on fresh rows
    rng = np.random.default_rng(3)
    x, xv = rng.normal(size=(60, 50)), rng.normal(size=(400, 50))
    y, yv = 40 + x[:, 0] + rng.normal(0, 3, 60), 40 + xv[:, 0] + rng.normal(0, 3, 400)
    fit = ridge_fit(x, y, xv, yv)
    assert fit["lambda"] >= 10.0
    assert fit["valid_mae"][fit["lambda"]] < fit["valid_mae"][1e-2]


def test_refuses_empty_input():
    x, y = make(10)
    with pytest.raises(ValueError):
        ridge_fit(x[:0], y[:0], x, y)


def test_refuses_non_finite_features():
    # a float16 overflow gave NaN features once; the fit must refuse, not pick the first strength
    x, y = make(200)
    xv, yv = make(50, seed=1)
    x[3, 2] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        ridge_fit(x, y, xv, yv)
