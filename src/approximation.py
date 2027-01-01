"""Analytical approximations: the smile polynomial P_5^X with the multiplier
G^[3] (Theorem 3.7, eq. 6.1) and the short-maturity drag expansions of
Section 5.
"""

from math import factorial, pi, sqrt

import numpy as np

from src import blackscholes, closed_forms, config, multiplier
from src.models import HESTON, STEIN_STEIN, ModelParams, carry_coefficient

EUROPEAN, DOWN_AND_OUT, LOOKBACK = "EU", "DO", "LB"
PAYOFFS = (EUROPEAN, DOWN_AND_OUT, LOOKBACK)


def _coefficient_arguments(params: ModelParams, alpha: float) -> tuple:
    return (params.model, abs(alpha), float(np.sign(alpha)) * params.rho,
            carry_coefficient(alpha), params.x0, params.level, params.drift, params.xi)


def iv_coefficients(params: ModelParams, alpha: float) -> dict[str, dict]:
    """The twelve closed-form coefficients at v0 for processes "L" and "ND"."""
    return closed_forms.coefficients(*_coefficient_arguments(params, alpha))


def smile_polynomial(coefficients: dict, z: np.ndarray | float, tau: float) -> np.ndarray | float:
    """P_5(tau, z) = sum_{i + 2j <= 5} sigma_{z^i tau^j} z^i tau^j / (i! j!)."""
    return sum(value * z**i * tau**j / (factorial(i) * factorial(j))
               for (i, j), value in coefficients.items())


def approximate_inputs(
    params: ModelParams, alpha: float, process: str, tau: float, strike: float = config.STRIKE
) -> tuple[float, float]:
    """Volatility and carry plugged into the constant-volatility formulas (eq. 6.1).

    For "L": (P_5^L(tau, log(K / (l e^{r tau}))), r); for "ND":
    (P_5^ND(tau, log(K / (l H^[3]))), G^[3] / tau).
    """
    if process == "L":
        log_growth = params.rate * tau
    elif process == "ND":
        log_growth = multiplier.approximate_log_multiplier(params, alpha, tau)
    else:
        raise ValueError(f"unknown process {process!r}")
    z = np.log(strike / config.SPOT) - log_growth
    vol = float(smile_polynomial(iv_coefficients(params, alpha)[process], z, tau))
    if vol <= 0:
        raise ValueError(f"non-positive smile polynomial: {params.name}, alpha={alpha}, tau={tau}")
    return vol, log_growth / tau


def constant_volatility_price(payoff: str, rate: float, carry: float, vol: float, tau: float) -> float:
    """B^P for the contracts of Section 6 (l = K = 100, B = 90)."""
    if payoff == EUROPEAN:
        return blackscholes.european_call(config.SPOT, config.STRIKE, rate, carry, vol, tau)
    if payoff == DOWN_AND_OUT:
        return blackscholes.down_and_out_call(
            config.SPOT, config.STRIKE, config.BARRIER, rate, carry, vol, tau)
    if payoff == LOOKBACK:
        if config.STRIKE != config.SPOT:
            raise ValueError("the lookback formula requires K = l")
        return blackscholes.lookback_call(config.SPOT, rate, carry, vol, tau)
    raise ValueError(f"unknown payoff {payoff!r}")


def approximate_price(
    params: ModelParams, alpha: float, process: str, payoff: str, tau: float
) -> float:
    """C_app^{P,X} of eq. (6.1)."""
    vol, carry = approximate_inputs(params, alpha, process, tau)
    return constant_volatility_price(payoff, params.rate, carry, vol, tau)


def percentage_drag(price_letf: float, price_benchmark: float) -> float:
    """D = 100 (1 - C^L / C^ND), eq. (5.1)."""
    return 100.0 * (1.0 - price_letf / price_benchmark)


def _loading_terms(params: ModelParams) -> tuple[float, float]:
    """phi(v0) and the product rho xi(v0) phi'(v0)."""
    if params.model == STEIN_STEIN:
        return params.v0, params.rho * params.xi
    if params.model == HESTON:
        return sqrt(params.v0), params.rho * params.xi / 2
    return sqrt(params.v0), params.rho * params.xi * params.v0 / 2


def european_drag_expansion(params: ModelParams, alpha: float, tau: float) -> float:
    """Two-term expansion (5.5) of the European (and down-and-out) drag."""
    c = carry_coefficient(alpha)
    phi, _ = _loading_terms(params)
    sigma0 = abs(alpha) * phi
    coefficients = iv_coefficients(params, alpha)["L"]
    delta_tau = closed_forms.carry_differences(*_coefficient_arguments(params, alpha))[(0, 1)]
    lambda_term = c * phi**2 / 2 + c * phi**2 / sigma0**2 * (
        (2 * params.rate + c * phi**2) / 2 - pi / 2 * (params.rate + c * phi**2))
    first = sqrt(pi / 8) * abs(alpha - 1) * phi * sqrt(tau)
    second = ((delta_tau - c * phi**2 * coefficients[(1, 0)]) / sigma0 + lambda_term) * tau
    return 100.0 * (first + second)


def lookback_drag_expansion(params: ModelParams, alpha: float, tau: float) -> float:
    """Two-term expansion (5.7) of the fixed-strike lookback drag."""
    c = carry_coefficient(alpha)
    phi, skew = _loading_terms(params)
    lambda_term = (0.5 - pi / 16) * c * phi**2 + c / alpha**2 * (
        (1 / 3 - pi / 8) * params.rate + (1 / 6 - pi / 8) * c * phi**2)
    first = sqrt(pi / 32) * abs(alpha - 1) * phi * sqrt(tau)
    second = ((alpha - 1) / 2 * (1 / 6 - pi / 16) * skew + lambda_term) * tau
    return 100.0 * (first + second)


def european_ordering_term(params: ModelParams, tau: float) -> float:
    """Order-tau term of D^Eu(-1) - D^Eu(3), eq. (5.6), in percentage points."""
    phi, skew = _loading_terms(params)
    return 100.0 * (-skew - phi**2 - (pi - 2) / 3 * params.rate) * tau


def lookback_ordering_term(params: ModelParams, tau: float) -> float:
    """Order-tau term of D^LB(-1) - D^LB(3), eq. (5.8), in percentage points."""
    phi, skew = _loading_terms(params)
    bracket = (1 - pi / 8) * phi**2 + (3 * pi - 8) / 36 * params.rate - (3 * pi - 8) / 24 * skew
    return -100.0 * bracket * tau


def lookback_plugin_ordering_term(params: ModelParams, tau: float) -> float:
    """Order-tau term of the plug-in difference D_app^LB(-1) - D_app^LB(3), eq. (A.9)."""
    phi, skew = _loading_terms(params)
    bracket = (1 - pi / 8) * phi**2 + (3 * pi - 8) / 36 * params.rate + skew
    return -100.0 * bracket * tau
