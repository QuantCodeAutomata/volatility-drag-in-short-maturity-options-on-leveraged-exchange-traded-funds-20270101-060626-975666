"""Closed-form coefficients of Propositions 3.10, 3.12 and Appendix C.

Arguments: ``m`` = |alpha|, ``q`` = sgn(alpha) rho, ``c`` = c_alpha, ``x`` the
volatility coordinate phi(v) (v for Stein-Stein, sqrt(v) otherwise).  ``level``
is a or kappa, ``drift`` is theta or omega.  Only rational operations are used,
so the functions accept floats as well as SymPy fraction-field elements.
Keys (i, j) denote the factorial-scaled coefficient sigma_{z^i tau^j}; carry
differences Delta are ND minus L.
"""

from typing import Any

from src.models import HESTON, STEIN_STEIN, THREE_HALVES

Coefficients = dict[tuple[int, int], Any]


def _stein_stein_heston_common(m: Any, q: Any, c: Any, u: Any, xt: Any) -> tuple[Coefficients, Coefficients]:
    """Spatial coefficients and first-order carry differences of Proposition 3.10."""
    q2, q4 = q**2, q**4
    spatial = {
        (0, 0): m * u,
        (1, 0): q * xt / (2 * u),
        (2, 0): xt**2 * (2 - 5 * q2) / (6 * m * u**3),
        (3, 0): q * xt**3 * (8 * q2 - 5) / (2 * m**2 * u**5),
        (4, 0): -(xt**4) * (967 * q4 - 824 * q2 + 82) / (30 * m**3 * u**7),
        (5, 0): q * xt**5 * (2201 * q4 - 2377 * q2 + 491) / (6 * m**4 * u**9),
    }
    delta = {
        (0, 1): c * q * xt * u,
        (1, 1): c * xt**2 * (4 - 5 * q2) / (6 * m * u),
        (2, 1): c * q * xt**3 * (23 * q2 - 18) / (6 * m**2 * u**3),
        (3, 1): -c * xt**4 * (302 * q4 - 293 * q2 + 36) / (10 * m**3 * u**5),
    }
    return spatial, delta


def _stein_stein(m: Any, q: Any, c: Any, v: Any, a: Any, th: Any, xi: Any) -> tuple:
    """Stein-Stein: Proposition 3.10(i) and Appendix C."""
    q2, q4 = q**2, q**4
    spatial, delta = _stein_stein_heston_common(m, q, c, v, xi)
    maturity = {
        (0, 1): m * xi**2 * (2 + q2) / (24 * v) + q * xi * m**2 * v / 4 + a * m * (th - v) / 2,
        (1, 1): q * xi / (48 * v**3)
        * (4 * a * v**2 - 12 * a * th * v - 2 * m * q * xi * v**2 + (2 - 9 * q2) * xi**2),
        (2, 1): xi**2 / (1440 * m * v**5) * (
            120 * a * th * v * (14 * q2 - 5) - 120 * a * v**2 * (7 * q2 - 2)
            + 60 * m * q * xi * v**2 * (7 * q2 - 2) + (1883 * q4 - 1336 * q2 + 128) * xi**2),
        (3, 1): q * xi**3 / (960 * m**2 * v**7) * (
            120 * a * th * v * (43 - 73 * q2) + 48 * a * v**2 * (98 * q2 - 53)
            + 24 * m * q * xi * v**2 * (53 - 98 * q2) - (12761 * q4 - 13324 * q2 + 2912) * xi**2),
        (0, 2): m / (960 * v**3) * (
            80 * a**2 * v**2 * (th - v) * (th - 5 * v) + 80 * a * m * q * xi * v**3 * (3 * th - 5 * v)
            + 40 * a * xi**2 * v * ((q2 - 4) * th + (2 - 3 * q2) * v)
            + 80 * m**2 * xi**2 * v**4 * (2 * q2 - 1) + 20 * m * q * xi**3 * v**2 * (3 * q2 - 2)
            + (59 * q4 - 188 * q2 + 84) * xi**4),
        (1, 2): q * xi / (1920 * v**5) * (
            80 * a**2 * v**2 * (3 * th**2 + 2 * th * v - 3 * v**2)
            + 80 * a * m * q * xi * v**3 * (3 * v - th)
            + 8 * a * xi**2 * v * (15 * (3 * q2 + 4) * th + (59 * q2 - 94) * v)
            + 80 * m**2 * xi**2 * v**4 * (1 - 2 * q2) + 4 * m * q * xi**3 * v**2 * (94 - 59 * q2)
            - (225 * q4 - 1436 * q2 + 908) * xi**4),
    }
    delta[(0, 2)] = c * xi / (12 * m * v) * (
        4 * a * m * q * v * (3 * th - 5 * v) + 4 * c * xi * v**2 * (4 - 3 * q2)
        + 2 * m**2 * xi * v**2 * (9 * q2 + 4) + m * q * xi**2 * (6 - 5 * q2))
    delta[(1, 2)] = c * xi**2 / (120 * m**2 * v**3) * (
        20 * a * m * v * (2 * (2 * q2 - 1) * th + (3 * q2 - 4) * v)
        + 20 * c * q * xi * v**2 * (21 * q2 - 20) + 10 * m**2 * q * xi * v**2 * (8 - 11 * q2)
        + m * xi**2 * (329 * q4 - 326 * q2 + 32))
    return spatial, maturity, delta


def _heston(m: Any, q: Any, c: Any, x: Any, k: Any, th: Any, xi: Any) -> tuple:
    """Heston (x = sqrt(v)): Proposition 3.10(ii) and Appendix C."""
    q2, q4, v = q**2, q**4, x**2
    spatial, delta = _stein_stein_heston_common(m, q, c, x, xi / 2)
    maturity = {
        (0, 1): m / (96 * x) * (24 * k * (th - v) + 12 * m * q * xi * v + (q2 - 4) * xi**2),
        (1, 1): -q * xi / (384 * x**3)
        * (40 * k * th - 8 * k * v + 4 * m * q * xi * v + (9 * q2 - 12) * xi**2),
        (2, 1): xi**2 / (23040 * m * x**5) * (
            240 * k * th * (23 * q2 - 8) - 240 * k * v * (7 * q2 - 2)
            + 120 * m * q * xi * v * (7 * q2 - 2) + (1883 * q4 - 2716 * q2 + 608) * xi**2),
        (3, 1): -q * xi**3 / (30720 * m**2 * x**7) * (
            192 * k * th * (151 * q2 - 88) - 96 * k * v * (98 * q2 - 53)
            + 48 * m * q * xi * v * (98 * q2 - 53) + (12761 * q4 - 20572 * q2 + 7136) * xi**2),
        (0, 2): m / (15360 * x**3) * (
            320 * k**2 * (5 * v**2 - 2 * th * v - 3 * th**2) + 320 * k * m * q * xi * v * (th - 5 * v)
            + 80 * k * xi**2 * ((8 - 5 * q2) * th + (4 - 3 * q2) * v)
            + 320 * m**2 * xi**2 * v**2 * (2 * q2 - 1) + 40 * m * q * xi**3 * v * (3 * q2 - 4)
            + (59 * q4 - 88 * q2 - 16) * xi**4),
        (1, 2): q * xi / (61440 * x**5) * (
            320 * k**2 * (21 * th**2 - 10 * th * v - 3 * v**2)
            + 320 * k * m * q * xi * v * (5 * th + 3 * v)
            + 16 * k * xi**2 * ((329 * q2 - 392) * th + (59 * q2 - 44) * v)
            + 320 * m**2 * xi**2 * v**2 * (1 - 2 * q2) + 8 * m * q * xi**3 * v * (44 - 59 * q2)
            - (225 * q4 - 120 * q2 - 240) * xi**4),
    }
    delta[(0, 2)] = c * xi / (96 * m * x) * (
        8 * k * m * q * (th - 5 * v) + 8 * c * xi * v * (4 - 3 * q2)
        + 4 * m**2 * xi * v * (9 * q2 + 4) + m * q * xi**2 * (4 - 5 * q2))
    delta[(1, 2)] = c * xi**2 / (1920 * m**2 * x**3) * (
        40 * k * m * ((13 * q2 - 8) * th + (3 * q2 - 4) * v) + 40 * c * q * xi * v * (21 * q2 - 20)
        + 20 * m**2 * q * xi * v * (8 - 11 * q2) + m * xi**2 * (329 * q4 - 456 * q2 + 112))
    return spatial, maturity, delta


def _three_halves(m: Any, q: Any, c: Any, x: Any, k: Any, om: Any, xi: Any) -> tuple:
    """3/2 model (x = sqrt(v)): Proposition 3.12 and Appendix C."""
    q2, q4, v = q**2, q**4, x**2
    mix = 2 * k - m * q * xi
    spatial = {
        (0, 0): m * x,
        (1, 0): q * xi * x / 4,
        (2, 0): x * xi**2 * (2 - q2) / (24 * m),
        (3, 0): 0 * x,
        (4, 0): x * xi**4 * (17 * q4 - 32 * q2 + 14) / (480 * m**3),
        (5, 0): -5 * q * x * xi**5 * (1 - q2) ** 2 / (64 * m**4),
    }
    delta = {
        (0, 1): c * q * xi * x**3 / 2,
        (1, 1): c * x**3 * xi**2 * (4 - q2) / (24 * m),
        (2, 1): c * q * x**3 * xi**3 * (2 - q2) / (48 * m**2),
        (3, 1): 3 * c * x**3 * xi**4 * (1 - q2) ** 2 / (40 * m**3),
        (0, 2): c * x**3 * xi / (96 * m) * (
            8 * m * q * (9 * om - 13 * k * v) + 8 * c * xi * v * (4 - 3 * q2)
            + 4 * m**2 * xi * v * (21 * q2 + 4) + m * q * xi**2 * v * (3 * q2 - 4)),
        (1, 2): c * x**3 * xi**2 / (1920 * m**2) * (
            120 * m * om * (4 - q2) + 120 * k * m * v * (q2 - 8) - 120 * c * q**3 * xi * v
            + 60 * m**2 * q * xi * v * (16 - q2) + m * xi**2 * v * (221 * q4 - 132 * q2 + 16)),
    }
    maturity = {
        (0, 1): m * x / 96 * (24 * (om - k * v) + 12 * m * q * xi * v - (7 * q2 + 4) * xi**2 * v),
        (1, 1): q * xi * x / 384
        * (24 * om - 56 * k * v + 28 * m * q * xi * v - (9 * q2 + 16) * xi**2 * v),
        (2, 1): x * xi**2 / (23040 * m) * (
            240 * om * (2 - q2) + 120 * mix * v * (q2 - 8) + (467 * q4 - 932 * q2 - 256) * xi**2 * v),
        (3, 1): q * x**3 * xi**3 / (10240 * m**2) * (
            48 * mix * (4 * q2 - 7) - (83 * q4 - 320 * q2 + 352) * xi**2),
        (0, 2): m * x / 15360 * (
            1600 * om**2 - 2880 * om * mix * v + 4160 * k * (k - m * q * xi) * v**2
            + 320 * m**2 * xi**2 * v**2 * (4 * q2 - 1) - 240 * om * xi**2 * v * (7 * q2 + 4)
            + 40 * mix * xi**2 * v**2 * (45 * q2 - 8) + (491 * q4 + 184 * q2 - 208) * xi**4 * v**2),
        (1, 2): q * x * xi / 61440 * (
            1600 * om**2 - 6720 * om * mix * v + 14400 * k * (k - m * q * xi) * v**2
            + 640 * m**2 * xi**2 * v**2 * (7 * q2 - 2) - 240 * om * xi**2 * v * (9 * q2 + 16)
            + 8 * mix * xi**2 * v**2 * (491 * q2 + 92) - (225 * q4 - 2368 * q2 + 944) * xi**4 * v**2),
    }
    return spatial, maturity, delta


def coefficients(
    model: str, m: Any, q: Any, c: Any, x: Any, level: Any, drift: Any, xi: Any
) -> dict[str, Coefficients]:
    """The twelve coefficients of the LETF ("L") and no-drag benchmark ("ND")."""
    builders = {STEIN_STEIN: _stein_stein, HESTON: _heston, THREE_HALVES: _three_halves}
    spatial, maturity, delta = builders[model](m, q, c, x, level, drift, xi)
    letf = {**spatial, **maturity}
    benchmark = {key: value + delta[key] if key in delta else value for key, value in letf.items()}
    return {"L": letf, "ND": benchmark}


def carry_differences(
    model: str, m: Any, q: Any, c: Any, x: Any, level: Any, drift: Any, xi: Any
) -> Coefficients:
    """Carry differences Delta_{z^i tau^j}, j >= 1."""
    builders = {STEIN_STEIN: _stein_stein, HESTON: _heston, THREE_HALVES: _three_halves}
    return builders[model](m, q, c, x, level, drift, xi)[2]


def multiplier_terms(
    model: str, m: Any, q: Any, c: Any, x: Any, level: Any, drift: Any, xi: Any
) -> tuple[Any, Any]:
    """nu and nu_2 of the benchmark multiplier (Propositions 3.10 and 3.12)."""
    alpha_rho = m * q
    if model == STEIN_STEIN:
        v, a, th = x, level, drift
        nu = c * (2 * a * v * (th - v) + 2 * alpha_rho * xi * v**2 + xi**2)
        nu2 = 2 * c * (
            a**2 * (th - v) * (th - 2 * v) + a * alpha_rho * xi * v * (3 * th - 4 * v) - a * xi**2
            + 2 * (c + alpha_rho**2) * xi**2 * v**2 + alpha_rho * xi**3)
        return nu, nu2
    v, k_alpha = x**2, level - alpha_rho * xi
    if model == HESTON:
        nu = c * (level * drift - k_alpha * v)
        nu2 = c * (-level * k_alpha * drift + (k_alpha**2 + c * xi**2) * v)
        return nu, nu2
    nu = c * v * (drift - k_alpha * v)
    nu2 = c * v * (drift**2 - 3 * k_alpha * drift * v
                   + (2 * k_alpha**2 - k_alpha * xi**2 + c * xi**2) * v**2)
    return nu, nu2
