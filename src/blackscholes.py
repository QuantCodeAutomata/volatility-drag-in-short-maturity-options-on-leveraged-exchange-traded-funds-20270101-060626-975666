"""Constant-volatility prices of the three payoffs with a general carry ``b``.

All prices are for a call with strike K on a fund at level ``spot`` whose forward
is ``spot * exp(b tau)``, discounted at ``rate``.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from src import config


def black_price(forward: float, strike: float, rate: float, tau: float, vol: float) -> float:
    """C^B(F, K, r, tau, s) = K e^{-r tau} B(log(K/F), s sqrt(tau))."""
    w = vol * np.sqrt(tau)
    z = np.log(strike / forward)
    d1 = -z / w + w / 2
    return float(strike * np.exp(-rate * tau) * (np.exp(-z) * norm.cdf(d1) - norm.cdf(d1 - w)))


def implied_volatility(price: float, forward: float, strike: float, rate: float, tau: float) -> float:
    """Invert :func:`black_price` for the volatility by Brent's method."""
    low, high = config.IMPLIED_VOL_BOUNDS
    value_low = black_price(forward, strike, rate, tau, low) - price
    value_high = black_price(forward, strike, rate, tau, high) - price
    if value_low > 0 or value_high < 0:
        raise ValueError(f"price {price} is outside the Black range for tau={tau}")
    return float(brentq(lambda s: black_price(forward, strike, rate, tau, s) - price,
                        low, high, xtol=1e-14, rtol=8.9e-16))


def european_call(spot: float, strike: float, rate: float, carry: float, vol: float, tau: float) -> float:
    """European call B^Eu with carry ``carry``."""
    return black_price(spot * np.exp(carry * tau), strike, rate, tau, vol)


def down_and_out_call(
    spot: float, strike: float, barrier: float, rate: float, carry: float, vol: float, tau: float
) -> float:
    """Zero-rebate down-and-out call of Rubinstein and Reiner (1991), B <= min(K, S).

    Custom implementation of the continuously monitored formula with carry b.
    """
    if not 0 < barrier <= min(strike, spot):
        raise ValueError("the formula requires 0 < barrier <= min(strike, spot)")
    w = vol * np.sqrt(tau)
    mu = (carry - vol * vol / 2) / (vol * vol)
    growth = np.exp((carry - rate) * tau)
    discount = np.exp(-rate * tau)
    x1 = np.log(spot / strike) / w + (1 + mu) * w
    y1 = np.log(barrier**2 / (spot * strike)) / w + (1 + mu) * w
    vanilla = spot * growth * norm.cdf(x1) - strike * discount * norm.cdf(x1 - w)
    ratio = barrier / spot
    reflected = (spot * growth * ratio ** (2 * (mu + 1)) * norm.cdf(y1)
                 - strike * discount * ratio ** (2 * mu) * norm.cdf(y1 - w))
    return float(vanilla - reflected)


def _lookback_carry_term(carry: float, vol: float, tau: float) -> float:
    """s^2 / (2b) (e^{b tau} N(d1) - N(-d2)), analytic in b."""
    w = vol * np.sqrt(tau)
    d1 = (carry + vol * vol / 2) * np.sqrt(tau) / vol
    d2 = (carry - vol * vol / 2) * np.sqrt(tau) / vol
    return vol * vol / (2 * carry) * (np.exp(carry * tau) * norm.cdf(d1) - norm.cdf(-d2))


def lookback_call(spot: float, rate: float, carry: float, vol: float, tau: float) -> float:
    """Spot-at-the-money fixed-strike lookback call B^LB (Conze and Viswanathan, 1991).

    Near b = 0, where the formula is 0/0, the smooth carry term is interpolated
    linearly between +/- LOOKBACK_CARRY_STEP.
    """
    step = config.LOOKBACK_CARRY_STEP
    if abs(carry) < step:
        up = _lookback_carry_term(step, vol, tau)
        down = _lookback_carry_term(-step, vol, tau)
        carry_term = (up + down) / 2 + carry * (up - down) / (2 * step)
    else:
        carry_term = _lookback_carry_term(carry, vol, tau)
    d1 = (carry + vol * vol / 2) * np.sqrt(tau) / vol
    d2 = (carry - vol * vol / 2) * np.sqrt(tau) / vol
    value = np.exp(carry * tau) * norm.cdf(d1) - norm.cdf(d2) + carry_term
    return float(spot * np.exp(-rate * tau) * value)
