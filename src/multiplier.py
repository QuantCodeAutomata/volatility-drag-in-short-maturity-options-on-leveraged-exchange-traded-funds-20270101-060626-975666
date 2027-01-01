"""Exact no-drag forward multipliers (Appendix B), their third-order approximation
(eq. 3.20, Proposition 3.6) and the admissibility criteria of Table D.7.

The multipliers and the characteristic functions share one transform,
``E^(a)[exp(lambda * int_0^tau phi(v_s)^2 ds)]``, where under the measure (a)
the factor drift is ``beta + a rho xi phi``.  The multiplier is the case
``a = alpha``, ``lambda = c_alpha`` (times ``exp(r tau)``); complex ``a`` and
``lambda`` give the characteristic function of the log fund level.
"""

from functools import lru_cache
from math import atan, inf, pi, sqrt

import mpmath as mp
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from src import closed_forms, config
from src.models import HESTON, STEIN_STEIN, THREE_HALVES, ModelParams, carry_coefficient


def stein_stein_riccati(
    k: np.ndarray, lam: np.ndarray, level_drift: float, xi: float, taus: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate the system (B.3) for arrays of ``k`` and ``lam``.

    ``level_drift`` is a * theta.  Returns ``f, g, h`` (h without the rate term)
    with shape ``(len(taus), len(k))``; ``taus`` must be increasing.
    """
    k, lam = np.broadcast_arrays(np.atleast_1d(k), np.atleast_1d(lam))
    n = k.size
    xi2 = xi * xi
    dtype = np.result_type(k.dtype, lam.dtype, float)

    def rhs(_: float, y: np.ndarray) -> np.ndarray:
        f, g = y[:n], y[n : 2 * n]
        return np.concatenate([
            2 * xi2 * f * f - 2 * k * f + lam,
            (2 * xi2 * f - k) * g + 2 * level_drift * f,
            level_drift * g + xi2 * f + 0.5 * xi2 * g * g,
        ])

    solution = solve_ivp(
        rhs, (0.0, float(taus[-1])), np.zeros(3 * n, dtype=dtype), t_eval=taus,
        method="DOP853", rtol=config.RICCATI_RTOL, atol=config.RICCATI_ATOL,
    )
    if not solution.success:
        raise RuntimeError(f"Riccati integration failed: {solution.message}")
    y = solution.y.T
    return y[:, :n], y[:, n : 2 * n], y[:, 2 * n :]


def heston_riccati(
    k: np.ndarray, lam: np.ndarray, level_drift: float, xi: float, taus: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form solution of the system (B.4), Proposition B.5.

    ``level_drift`` is kappa * theta.  Returns ``f, h`` (h without the rate term)
    with shape ``(len(taus), len(k))``.  Covers gamma != 0 and the double-root
    case Delta_H = 0.  The exponential form with Re(gamma) >= 0 keeps the complex
    logarithm on its principal branch.
    """
    k, lam = np.broadcast_arrays(np.atleast_1d(k), np.atleast_1d(lam))
    k, lam = k.astype(complex), lam.astype(complex)
    tau = np.asarray(taus, dtype=float)[:, None]
    xi2 = xi * xi
    gamma = np.sqrt(k * k - 2 * xi2 * lam)
    double_root = np.abs(gamma) < 1e-10
    safe_gamma = np.where(double_root, 1.0, gamma)
    ratio = (k - safe_gamma) / (k + safe_gamma)
    decay = np.exp(-safe_gamma * tau)
    f = (k - safe_gamma) / xi2 * (1 - decay) / (1 - ratio * decay)
    h = level_drift / xi2 * (
        (k - safe_gamma) * tau - 2 * np.log((1 - ratio * decay) / (1 - ratio)))
    f = np.where(double_root, k * k * tau / (xi2 * (2 + k * tau)), f)
    h = np.where(double_root, level_drift / xi2 * (k * tau - 2 * np.log1p(k * tau / 2)), h)
    return f, h


def heston_riccati_integrated(
    k: float, lam: float, level_drift: float, xi: float, taus: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``f, h`` of the system (B.4) by numerical integration, a check of Proposition B.5."""
    def rhs(_: float, y: np.ndarray) -> list[float]:
        return [xi * xi * y[0] ** 2 / 2 - k * y[0] + lam, level_drift * y[0]]

    solution = solve_ivp(rhs, (0.0, float(taus[-1])), [0.0, 0.0], t_eval=taus, method="DOP853",
                         rtol=config.RICCATI_RTOL, atol=config.RICCATI_ATOL)
    if not solution.success:
        raise RuntimeError(f"Riccati integration failed: {solution.message}")
    return solution.y[0], solution.y[1]


def three_halves_log_transform(
    k: complex, lam: complex, omega: float, xi: float, v: float, tau: float
) -> mp.mpf | mp.mpc:
    """Log of the Kummer representation (Proposition B.6) at mpmath precision.

    Uses Kummer's transformation e^{-Z} M(b+p, b, Z) = M(-p, b, -Z).
    """
    k, lam = mp.mpmathify(k), mp.mpmathify(lam)
    half = k + mp.mpf(xi) ** 2 / 2
    root = mp.sqrt(half**2 - 2 * mp.mpf(xi) ** 2 * lam)
    p = (half - root) / mp.mpf(xi) ** 2
    b = 1 + 2 * root / mp.mpf(xi) ** 2
    z = 2 * mp.mpf(omega) / (mp.mpf(xi) ** 2 * v * mp.expm1(mp.mpf(omega) * tau))
    kummer = mp.hyp1f1(-p, b, -z, maxprec=config.KUMMER_MAX_PRECISION, maxterms=10**7)
    return mp.loggamma(b + p) - mp.loggamma(b) - p * mp.log(z) + mp.log(kummer)


def log_transform(
    params: ModelParams, a: np.ndarray, lam: np.ndarray, taus: np.ndarray, v: float | None = None
) -> np.ndarray:
    """log E^(a)[exp(lam int phi^2)] for arrays ``a``, ``lam`` and maturities ``taus``.

    Returns a complex array of shape ``(len(taus), len(a))``.  The logarithm is
    determined modulo 2 pi i, which does not affect its exponential.
    """
    v = params.v0 if v is None else v
    a, lam = np.broadcast_arrays(np.atleast_1d(a), np.atleast_1d(lam))
    taus = np.atleast_1d(np.asarray(taus, dtype=float))
    k = params.level - a * params.rho * params.xi
    if params.model == STEIN_STEIN:
        f, g, h = stein_stein_riccati(k, lam, params.level * params.drift, params.xi, taus)
        return (f * v * v + g * v + h).astype(complex)
    if params.model == HESTON:
        f, h = heston_riccati(k, lam, params.level * params.drift, params.xi, taus)
        return f * v + h
    if params.model == THREE_HALVES:
        return np.array([
            [
                complex(three_halves_log_transform(
                    complex(ki), complex(li), params.drift, params.xi, v, tau))
                for ki, li in zip(k, lam)
            ]
            for tau in taus
        ])
    raise ValueError(f"unknown model {params.model!r}")


def k_tilde(params: ModelParams, gamma: float) -> float:
    """k_gamma (Stein-Stein, Heston) or k_gamma + xi^2 / 2 (3/2), Table D.7."""
    shift = params.xi**2 / 2 if params.model == THREE_HALVES else 0.0
    return params.k_alpha(gamma) + shift


def discriminant(params: ModelParams, gamma: float) -> float:
    """Model discriminant Delta(gamma) = k_tilde^2 - 2 xi^2 c_gamma."""
    return k_tilde(params, gamma) ** 2 - 2 * params.xi**2 * carry_coefficient(gamma)


def explosion_time(params: ModelParams, gamma: float) -> float:
    """Explosion time T*(gamma) of the multiplier with leverage ``gamma``, in years."""
    delta = discriminant(params, gamma)
    if delta >= 0:
        return inf
    if params.model == THREE_HALVES:
        # Either zero or infinite (Appendix B).
        return 0.0
    root = sqrt(-delta)
    time = (pi / 2 + atan(params.k_alpha(gamma) / root)) / root
    return 2 * time if params.model == HESTON else time


def exact_log_multiplier(
    params: ModelParams, alpha: float, taus: np.ndarray, v: float | None = None
) -> np.ndarray:
    """G(tau, v) = log H of the no-drag benchmark for an array of maturities."""
    taus = np.atleast_1d(np.asarray(taus, dtype=float))
    if taus.max() >= explosion_time(params, alpha):
        raise ValueError(f"maturity beyond the explosion time for alpha={alpha}")
    order = np.argsort(taus)
    values = np.empty_like(taus)
    values[order] = log_transform(
        params, np.array([alpha]), np.array([carry_coefficient(alpha)]), taus[order], v
    )[:, 0].real
    return params.rate * taus + values


def multiplier_coefficients(
    params: ModelParams, alpha: float, v: float | None = None
) -> tuple[float, float, float]:
    """(b, nu, nu_2) of eq. (3.20) at the factor value ``v``."""
    v = params.v0 if v is None else v
    x = v if params.model == STEIN_STEIN else sqrt(v)
    c = carry_coefficient(alpha)
    nu, nu2 = closed_forms.multiplier_terms(
        params.model, abs(alpha), np.sign(alpha) * params.rho, c, x,
        params.level, params.drift, params.xi)
    return params.rate + c * x * x, float(nu), float(nu2)


def approximate_log_multiplier(
    params: ModelParams, alpha: float, tau: np.ndarray | float, v: float | None = None
) -> np.ndarray | float:
    """G^[3] = b tau + nu tau^2 / 2 + nu_2 tau^3 / 6."""
    b, nu, nu2 = multiplier_coefficients(params, alpha, v)
    return b * tau + nu * tau**2 / 2 + nu2 * tau**3 / 6


@lru_cache(maxsize=None)
def _riccati_derivatives(model: str) -> list:
    """Third and fourth maturity derivatives of (f, g, h) as functions of the state."""
    f, g, h, k, lam, ld, xi = sp.symbols("f g h k lam ld xi")
    if model == STEIN_STEIN:
        state = (f, g, h)
        field = (2 * xi**2 * f**2 - 2 * k * f + lam, (2 * xi**2 * f - k) * g + 2 * ld * f,
                 ld * g + xi**2 * f + xi**2 * g**2 / 2)
    else:
        state = (f, h)
        field = (xi**2 * f**2 / 2 - k * f + lam, ld * f)
    derivatives = [list(field)]
    for _ in range(3):
        derivatives.append([
            sum(sp.diff(d, y) * dy for y, dy in zip(state, field)) for d in derivatives[-1]
        ])
    return [sp.lambdify((*state, k, lam, ld, xi), d, "numpy") for d in derivatives[2:]]


def multiplier_derivative(
    params: ModelParams, alpha: float, taus: np.ndarray, order: int, v: float | None = None
) -> np.ndarray:
    """d^order G / d tau^order of the exact multiplier, ``order`` 3 or 4."""
    if order not in (3, 4):
        raise ValueError("order must be 3 or 4")
    v = params.v0 if v is None else v
    taus = np.atleast_1d(np.asarray(taus, dtype=float))
    c = carry_coefficient(alpha)
    if params.model == THREE_HALVES:
        k = params.k_alpha(alpha)

        def log_h(t: mp.mpf) -> mp.mpf:
            return three_halves_log_transform(k, c, params.drift, params.xi, v, t)

        with mp.workdps(config.DERIVATIVE_DPS):
            return np.array([float(mp.re(mp.diff(log_h, mp.mpf(t), order))) for t in taus])
    k = params.k_alpha(alpha)
    level_drift = params.level * params.drift
    function = _riccati_derivatives(params.model)[order - 3]
    if params.model == STEIN_STEIN:
        f, g, h = (y[:, 0] for y in stein_stein_riccati(
            np.array([k]), np.array([c]), level_drift, params.xi, taus))
        df, dg, dh = function(f, g, h, k, c, level_drift, params.xi)
        return np.asarray(df * v * v + dg * v + dh, dtype=float) * np.ones_like(taus)
    f, h = (y[:, 0].real for y in heston_riccati(
        np.array([k]), np.array([c]), level_drift, params.xi, taus))
    df, dh = function(f, h, k, c, level_drift, params.xi)
    return np.asarray(df * v + dh, dtype=float) * np.ones_like(taus)


def pde_residual(
    params: ModelParams, alpha: float, tau: float, v: float, step: float = 1e-4
) -> float:
    """Finite-difference residual of G_tau = b + (beta + alpha rho phi xi) G_v
    + xi(v)^2 (G_vv + G_v^2) / 2 (eq. 3.6) for the exact multiplier."""
    h_v = step * v
    taus = np.array([tau - step * tau, tau, tau + step * tau])
    down, mid, up = (exact_log_multiplier(params, alpha, taus, v + s * h_v) for s in (-1, 0, 1))
    g_tau = (mid[2] - mid[0]) / (2 * step * tau)
    g_v = (up[1] - down[1]) / (2 * h_v)
    g_vv = (up[1] - 2 * mid[1] + down[1]) / h_v**2
    if params.model == STEIN_STEIN:
        phi, beta, xi = v, params.level * (params.drift - v), params.xi
    elif params.model == HESTON:
        phi, beta, xi = sqrt(v), params.level * (params.drift - v), params.xi * sqrt(v)
    else:
        phi, beta, xi = sqrt(v), v * (params.drift - params.level * v), params.xi * v**1.5
    carry = params.rate + carry_coefficient(alpha) * phi * phi
    return float(g_tau - carry - (beta + alpha * params.rho * phi * xi) * g_v
                 - xi * xi * (g_vv + g_v * g_v) / 2)
