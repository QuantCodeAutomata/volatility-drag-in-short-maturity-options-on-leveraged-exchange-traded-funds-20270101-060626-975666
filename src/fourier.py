"""Exact European prices by Fourier inversion (reference values of Section 6).

The fund level X is L (process "L") or the no-drag benchmark L~ (process "ND"),
    log X_tau = log l + r tau + alpha J - drag I,
with J = int phi dW^1, I = int phi^2 du and drag = alpha^2 / 2 for L, alpha / 2
for L~.  A change of measure turns E[exp(iz(alpha J - drag I))] into
E^(a)[exp(lambda I)] with a = i z alpha and lambda = a^2 / 2 - i z drag, which is
the transform of src/multiplier.py (Heston closed form, Stein-Stein Riccati
system, 3/2 Kummer function).
"""

import numpy as np

from src import config, multiplier
from src.models import ModelParams

PROCESSES = ("L", "ND")


def log_forward(params: ModelParams, alpha: float, process: str, taus: np.ndarray) -> np.ndarray:
    """log(E[X_tau] / l): r tau for L and the exact multiplier G for L~."""
    taus = np.atleast_1d(np.asarray(taus, dtype=float))
    if process == "L":
        return params.rate * taus
    if process == "ND":
        return multiplier.exact_log_multiplier(params, alpha, taus)
    raise ValueError(f"unknown process {process!r}")


def characteristic_function(
    params: ModelParams, alpha: float, process: str, z: np.ndarray, tau: float
) -> np.ndarray:
    """E[exp(i z log(X_tau / F))] for complex ``z``, with F the forward of X."""
    z = np.atleast_1d(np.asarray(z, dtype=complex))
    drag = alpha**2 / 2 if process == "L" else alpha / 2
    a = 1j * z * alpha
    lam = a * a / 2 - 1j * z * drag
    shift = params.rate * tau - log_forward(params, alpha, process, np.array([tau]))[0]
    exponent = multiplier.log_transform(params, a, lam, np.array([tau]))[0]
    return np.exp(exponent + 1j * z * shift)


def _truncation_limit(params: ModelParams, alpha: float, process: str, tau: float) -> float:
    """Smallest probed frequency beyond which the integrand is negligible."""
    probes = config.FOURIER_FIRST_PROBE * 2.0 ** np.arange(config.FOURIER_MAX_DOUBLINGS)
    for u in probes:
        values = characteristic_function(
            params, alpha, process, np.array([u, 1.25 * u]) - 0.5j, tau)
        if np.max(np.abs(values)) < config.FOURIER_TAIL_TOLERANCE:
            return float(u)
    raise RuntimeError(f"characteristic function does not decay: {params.name}, alpha={alpha}")


def quadrature_nodes(limit: float, nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss-Legendre rule on [0, limit] with panels doubling in length."""
    edges = [0.0, config.FOURIER_FIRST_PANEL]
    while edges[-1] < limit:
        edges.append(min(2 * edges[-1], limit))
    x, w = np.polynomial.legendre.leggauss(nodes)
    low, high = np.array(edges[:-1]), np.array(edges[1:])
    u = (low + high)[:, None] / 2 + (high - low)[:, None] / 2 * x
    weights = (high - low)[:, None] / 2 * w
    return u.ravel(), weights.ravel()


def european_prices(
    params: ModelParams, alpha: float, process: str, tau: float, strikes: np.ndarray,
    nodes: int | None = None,
) -> np.ndarray:
    """Exact call prices by the Lewis (2001) single-integral inversion

    C = e^{-r tau} [F - sqrt(F K) / pi int_0^inf Re(e^{iuk} phi(u - i/2)) / (u^2 + 1/4) du],
    k = log(F / K), with phi the characteristic function of log(X_tau / F).
    """
    strikes = np.atleast_1d(np.asarray(strikes, dtype=float))
    if tau <= 0 or np.any(strikes <= 0):
        raise ValueError("tau and strikes must be positive")
    nodes = config.FOURIER_NODES if nodes is None else nodes
    u, weights = quadrature_nodes(_truncation_limit(params, alpha, process, tau), nodes)
    phi = characteristic_function(params, alpha, process, u - 0.5j, tau)
    forward = config.SPOT * np.exp(log_forward(params, alpha, process, np.array([tau]))[0])
    k = np.log(forward / strikes)
    integrand = np.real(np.exp(1j * np.outer(k, u)) * phi) / (u * u + 0.25)
    integral = integrand @ weights
    prices = np.exp(-params.rate * tau) * (forward - np.sqrt(forward * strikes) * integral / np.pi)
    return prices
