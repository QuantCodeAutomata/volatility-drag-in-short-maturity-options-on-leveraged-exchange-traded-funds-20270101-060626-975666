"""Smile polynomial, constant-volatility formulas and drag expansions."""

from math import exp, sqrt

import numpy as np
import pytest
from scipy.stats import norm

from src import approximation as ap
from src import blackscholes, fourier
from src.models import PARAMETER_SETS

SETS = list(PARAMETER_SETS.values())


def test_smile_polynomial_uses_factorial_scaling() -> None:
    value = ap.smile_polynomial({(0, 0): 1.0, (2, 0): 4.0, (1, 1): 3.0}, 2.0, 0.5)
    assert value == pytest.approx(1.0 + 4.0 * 4.0 / 2.0 + 3.0 * 2.0 * 0.5)


def test_black_formula_and_implied_volatility_round_trip() -> None:
    price = blackscholes.black_price(100.0, 110.0, 0.02, 0.25, 0.3)
    assert blackscholes.implied_volatility(price, 100.0, 110.0, 0.02, 0.25) == pytest.approx(0.3)


def test_down_and_out_tends_to_the_european_price_for_a_remote_barrier() -> None:
    european = blackscholes.european_call(100, 100, 0.02, 0.05, 0.4, 0.25)
    barrier = blackscholes.down_and_out_call(100, 100, 1e-3, 0.02, 0.05, 0.4, 0.25)
    assert barrier == pytest.approx(european, rel=1e-12)
    assert blackscholes.down_and_out_call(100, 100, 90, 0.02, 0.05, 0.4, 0.25) < european


def test_lookback_is_smooth_across_zero_carry() -> None:
    values = [blackscholes.lookback_call(100, 0.02, b, 0.4, 0.25) for b in (-1e-6, 0.0, 1e-6)]
    assert values[1] == pytest.approx(0.5 * (values[0] + values[2]), rel=1e-9)
    # Mean of the maximum of exp(s W_u - s^2 u / 2) over [0, tau], w = s sqrt(tau).
    w = 0.4 * sqrt(0.25)
    mean_maximum = (2 + w**2 / 2) * norm.cdf(w / 2) + w * norm.pdf(w / 2)
    assert values[1] == pytest.approx(100 * exp(-0.02 * 0.25) * (mean_maximum - 1), rel=1e-7)


def test_lookback_exceeds_european() -> None:
    assert blackscholes.lookback_call(100, 0.02, 0.05, 0.4, 0.25) > blackscholes.european_call(
        100, 100, 0.02, 0.05, 0.4, 0.25)


@pytest.mark.parametrize("params", SETS, ids=lambda p: p.name)
@pytest.mark.parametrize("payoff", ap.PAYOFFS)
def test_unit_leverage_has_no_drag(params, payoff: str) -> None:
    letf = ap.approximate_price(params, 1.0, "L", payoff, 1.0 / 12.0)
    benchmark = ap.approximate_price(params, 1.0, "ND", payoff, 1.0 / 12.0)
    assert ap.percentage_drag(letf, benchmark) == pytest.approx(0.0, abs=1e-8)


def test_relative_error_decays_at_third_order() -> None:
    params = PARAMETER_SETS["H-I"]
    errors = [
        abs(ap.approximate_price(params, 3.0, "L", ap.EUROPEAN, tau)
            / fourier.european_prices(params, 3.0, "L", tau, [100.0])[0] - 1)
        for tau in (1.0 / 12.0, 1.0 / 24.0)
    ]
    assert 6.0 < errors[0] / errors[1] < 10.0


@pytest.mark.parametrize("params", SETS, ids=lambda p: p.name)
def test_drag_expansions_imply_the_published_orderings(params) -> None:
    tau = 1.0 / 12.0
    european = (ap.european_drag_expansion(params, -1.0, tau)
                - ap.european_drag_expansion(params, 3.0, tau))
    lookback = (ap.lookback_drag_expansion(params, -1.0, tau)
                - ap.lookback_drag_expansion(params, 3.0, tau))
    assert european == pytest.approx(ap.european_ordering_term(params, tau), rel=1e-10)
    assert lookback == pytest.approx(ap.lookback_ordering_term(params, tau), rel=1e-10)
    assert european > 0 > lookback


def test_leading_lookback_drag_is_half_the_european_drag() -> None:
    params = PARAMETER_SETS["SS-I"]
    ratio = ap.lookback_drag_expansion(params, 3.0, 1e-9) / ap.european_drag_expansion(
        params, 3.0, 1e-9)
    assert ratio == pytest.approx(0.5, abs=1e-3)


def test_approximate_drag_ordering_and_inverse_dominance() -> None:
    params = PARAMETER_SETS["H-I"]
    drags = {
        alpha: ap.percentage_drag(
            ap.approximate_price(params, alpha, "L", ap.EUROPEAN, 1.0 / 12.0),
            ap.approximate_price(params, alpha, "ND", ap.EUROPEAN, 1.0 / 12.0))
        for alpha in (3.0, 2.0, -1.0, -2.0)
    }
    assert np.all(np.array(list(drags.values())) > 0)
    assert drags[-2.0] == max(drags.values())
    assert drags[-1.0] > drags[3.0]


def test_unknown_labels_are_rejected() -> None:
    params = PARAMETER_SETS["H-I"]
    with pytest.raises(ValueError):
        ap.approximate_inputs(params, 3.0, "X", 0.1)
    with pytest.raises(ValueError):
        ap.constant_volatility_price("XX", 0.02, 0.02, 0.2, 0.1)
