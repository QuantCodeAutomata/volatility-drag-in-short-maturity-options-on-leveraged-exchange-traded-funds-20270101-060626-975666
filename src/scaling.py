"""Leverage scaling of the limiting smile (Theorem 4.1, Corollary 4.2).

The limiting smile solves the reduced equation (3.19); with d = x / q it becomes
the eikonal equation (A.5), s^2 d_x^2 - 2 c d_x d_v + xi^2 d_v^2 = 1 with
s = |alpha| phi and c = alpha rho phi xi, solved here along its characteristics.
"""

from math import factorial, sqrt

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import root

from src import closed_forms, config, fourier
from src.blackscholes import implied_volatility
from src.models import HESTON, STEIN_STEIN, ModelParams, carry_coefficient

SPATIAL_ORDERS = tuple(range(6))


def factor_functions(params: ModelParams, v: float) -> tuple[float, float, float, float]:
    """phi, phi', xi(v) and xi'(v) of the model in the factor coordinate v."""
    if params.model == STEIN_STEIN:
        return v, 1.0, params.xi, 0.0
    root_v = sqrt(v)
    if params.model == HESTON:
        return root_v, 0.5 / root_v, params.xi * root_v, 0.5 * params.xi / root_v
    return root_v, 0.5 / root_v, params.xi * v * root_v, 1.5 * params.xi * root_v


def spatial_coefficients(params: ModelParams, alpha: float, v: float) -> np.ndarray:
    """sigma_{x^n}, n = 0..5, of the leverage-alpha smile at factor level v
    (Propositions 3.10 and 3.12)."""
    phi = factor_functions(params, v)[0]
    letf = closed_forms.coefficients(
        params.model, abs(alpha), np.sign(alpha) * params.rho, carry_coefficient(alpha), phi,
        params.level, params.drift, params.xi)["L"]
    return np.array([letf[(n, 0)] for n in SPATIAL_ORDERS], dtype=float)


def symbolic_scaling_residuals(model: str) -> list[sp.Expr]:
    """sigma_n(m, sgn rho) - sgn^n m^{1-n} sigma_n(1, rho) of eq. (4.2) for both
    signs of alpha and n = 0..5; every entry must simplify to zero."""
    m, x, level, drift, xi = sp.symbols("m x level drift xi", positive=True)
    rho = sp.Symbol("rho", real=True)
    residuals = []
    for sign in (1, -1):
        scaled = closed_forms.coefficients(model, m, sign * rho, 0, x, level, drift, xi)["L"]
        unit = closed_forms.coefficients(model, 1, rho, 0, x, level, drift, xi)["L"]
        residuals += [
            sp.simplify(scaled[(n, 0)] - sp.Integer(sign) ** n * m ** (1 - n) * unit[(n, 0)])
            for n in SPATIAL_ORDERS]
    return residuals


def taylor_smile(params: ModelParams, alpha: float, x: float, v: float) -> float:
    """Degree-five Taylor polynomial of the limiting smile in moneyness."""
    return float(sum(c * x**n / factorial(n)
                     for n, c in enumerate(spatial_coefficients(params, alpha, v))))


def _characteristic(params: ModelParams, alpha: float, v_start: float, d_end: float,
                    p_start: float) -> np.ndarray:
    """(x, v) reached at eikonal value ``d_end`` from (0, v_start).

    Hamilton's equations of (A.5) with H = (s^2 p^2 - 2 c p w + xi^2 w^2) / 2 = 1/2;
    H is homogeneous of degree two, so the curve parameter equals d.
    """
    def rhs(_: float, state: np.ndarray) -> list[float]:
        x, v, p, w = state
        phi, dphi, xi, dxi = factor_functions(params, v)
        s2, c = (alpha * phi) ** 2, alpha * params.rho * phi * xi
        d_s2 = 2 * alpha**2 * phi * dphi
        d_c = alpha * params.rho * (dphi * xi + phi * dxi)
        return [s2 * p - c * w, -c * p + xi**2 * w, 0.0,
                -0.5 * (d_s2 * p * p - 2 * d_c * p * w + 2 * xi * dxi * w * w)]

    solution = solve_ivp(rhs, (0.0, d_end), [0.0, v_start, p_start, 0.0], method="DOP853",
                         rtol=config.EIKONAL_RTOL, atol=config.EIKONAL_ATOL)
    if not solution.success:
        raise RuntimeError(f"characteristic integration failed: {solution.message}")
    return solution.y[:2, -1]


def eikonal_smile(params: ModelParams, alpha: float, x: float, v: float) -> float:
    """q_alpha(x, v) = x / d(x, v) by shooting the characteristic through (x, v)."""
    if x == 0.0:
        return abs(alpha) * factor_functions(params, v)[0]
    scale = abs(alpha) * factor_functions(params, v)[0]

    def miss(unknowns: np.ndarray) -> np.ndarray:
        v_start, d_end = unknowns
        phi = factor_functions(params, v_start)[0]
        end = _characteristic(params, alpha, v_start, d_end, 1.0 / (abs(alpha) * phi))
        return np.array([(end[0] - x) / abs(x), (end[1] - v) / v])

    solution = root(miss, np.array([v, x / scale]), method="hybr", tol=config.EIKONAL_ROOT_TOL)
    residual = np.max(np.abs(miss(solution.x)))
    if residual > config.EIKONAL_MAX_MISS:
        raise RuntimeError(
            f"shooting failed for {params.name}, alpha={alpha}, x={x}, v={v}: miss {residual:.1e}")
    return float(x / solution.x[1])


def reduced_equation_residual(params: ModelParams, alpha: float, x: float, v: float) -> float:
    """Right-hand side of eq. (3.19) at the eikonal solution, relative to sigma^4 / 2,
    with central differences for the derivatives."""
    step_x, step_v = config.EIKONAL_DIFFERENCE_STEP * abs(x), config.EIKONAL_DIFFERENCE_STEP * v
    q = eikonal_smile(params, alpha, x, v)
    q_x = (eikonal_smile(params, alpha, x + step_x, v)
           - eikonal_smile(params, alpha, x - step_x, v)) / (2 * step_x)
    q_v = (eikonal_smile(params, alpha, x, v + step_v)
           - eikonal_smile(params, alpha, x, v - step_v)) / (2 * step_v)
    phi, _, xi, _ = factor_functions(params, v)
    shear = q - x * q_x
    right = (-0.5 * q**4 + 0.5 * alpha**2 * phi**2 * shear**2 + 0.5 * xi**2 * x**2 * q_v**2
             + alpha * params.rho * phi * xi * x * shear * q_v)
    return float(right / (0.5 * q**4))


def exact_implied_volatilities(
    params: ModelParams, alpha: float, tau: float, moneyness: np.ndarray, nodes: int | None = None
) -> np.ndarray:
    """IVs of exact Fourier calls on the leverage-alpha fund (alpha = 1: the
    underlying) at x = log(K / (l e^{r tau}))."""
    forward = config.SPOT * np.exp(params.rate * tau)
    strikes = forward * np.exp(np.asarray(moneyness, dtype=float))
    prices = fourier.european_prices(params, alpha, "L", tau, strikes, nodes)
    return np.array([implied_volatility(price, forward, strike, params.rate, tau)
                     for price, strike in zip(prices, strikes)])


def correction_slope(params: ModelParams, alpha: float) -> float:
    """Coefficient of tau in eq. (4.3): |alpha| (alpha - 1) rho xi phi phi' / 4."""
    phi, dphi, xi, _ = factor_functions(params, params.v0)
    return float(0.25 * abs(alpha) * (alpha - 1.0) * params.rho * xi * phi * dphi)


def scaling_residuals(
    params: ModelParams, alphas: tuple[float, ...], tau: float, units: tuple[float, ...],
    nodes: int | None = None,
) -> dict[float, dict[str, np.ndarray]]:
    """Residuals of eq. (4.3) and of the log-moneyness shift at x = u phi(v0) sqrt(tau)
    for every leverage; the underlying smile is priced once at all needed points.

    ``scaled``: sigma^alpha(x) - |alpha| sigma^1(x / alpha);
    ``shifted``: sigma^alpha(x) - |alpha| sigma^1(x / alpha + (alpha - 1) phi^2 tau / 2).
    """
    phi = factor_functions(params, params.v0)[0]
    x = np.asarray(units, dtype=float) * phi * np.sqrt(tau)
    points = np.concatenate(
        [np.concatenate([x / a, x / a + 0.5 * (a - 1.0) * phi**2 * tau]) for a in alphas])
    underlying = exact_implied_volatilities(params, 1.0, tau, points, nodes).reshape(
        len(alphas), 2, len(x))
    residuals = {}
    for (unshifted, shifted), alpha in zip(underlying, alphas):
        letf = exact_implied_volatilities(params, alpha, tau, x, nodes)
        residuals[alpha] = {"x": x, "letf_iv": letf,
                            "scaled": letf - abs(alpha) * unshifted,
                            "shifted": letf - abs(alpha) * shifted}
    return residuals
