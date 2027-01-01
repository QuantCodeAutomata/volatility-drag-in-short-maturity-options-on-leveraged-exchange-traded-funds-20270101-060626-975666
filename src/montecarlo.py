"""Monte Carlo engine of Section 6.1.

The factor is simulated by Euler (Stein-Stein) or by the drift-implicit
square-root scheme of Alfonsi (2005) on sqrt(v) (Heston) and 1/sqrt(v) (3/2).
The log fund level is advanced with the same Brownian increments for every
leverage ratio,
    log L_t = log l + r t + alpha J_t - alpha^2 I_t / 2,  log L~_t = log L_t + c_alpha I_t.
Brownian-bridge monitoring of each step samples the running maximum and
multiplies the probability of staying above the barrier into the survival
weight.  Only first and second moments of the discounted payoffs are kept.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple

import numpy as np
from numba import njit

from data.generate_synthetic import bridge_exponentials, brownian_increments
from src import config
from src.approximation import PAYOFFS
from src.models import HESTON, STEIN_STEIN, THREE_HALVES, ModelParams

_MODEL_CODES = {STEIN_STEIN: 0, HESTON: 1, THREE_HALVES: 2}


def factor_scheme_constants(params: ModelParams) -> tuple[float, float, float]:
    """(constant drift, mean reversion, diffusion) of the simulated variable y.

    Stein-Stein: y = v, dy = (a theta - a y) dt + xi dW.
    Heston: y = sqrt(v), dy = (c / y - kappa y / 2) dt + xi / 2 dW,
    c = (4 kappa theta - xi^2) / 8.
    3/2: y = 1 / sqrt(v), dy = (c / y - omega y / 2) dt - xi / 2 dW,
    c = (4 kappa + 3 xi^2) / 8.
    """
    if params.model == STEIN_STEIN:
        return params.level * params.drift, params.level, params.xi
    if params.model == HESTON:
        constant = (4 * params.level * params.drift - params.xi**2) / 8
        if constant <= 0:
            raise ValueError("the drift-implicit scheme requires 4 kappa theta > xi^2")
        return constant, params.level / 2, params.xi / 2
    return (4 * params.level + 3 * params.xi**2) / 8, params.drift / 2, -params.xi / 2


@njit(nogil=True)
def _simulate_paths(
    model: int, y0: float, constant: float, reversion: float, diffusion: float,
    rho: float, rate: float, dt: float, alphas: np.ndarray, snapshots: np.ndarray,
    barrier: float, dw_factor: np.ndarray, dw_perp: np.ndarray, e_max: np.ndarray,
    terminal: np.ndarray, maximum: np.ndarray, survival: np.ndarray,
) -> None:
    """Fill log(X_T / l), its running maximum and the barrier survival probability
    at every snapshot step; ``barrier`` is log(B / l) < 0.

    Output arrays have shape (snapshots, leverages, 2, paths), index 2: L, L~.
    """
    n_paths, n_steps = dw_factor.shape
    n_alpha = alphas.size
    perp = np.sqrt(1.0 - rho * rho)
    denominator = 1.0 + reversion * dt
    x = np.empty((n_alpha, 2))
    high = np.empty((n_alpha, 2))
    alive = np.empty((n_alpha, 2))
    for path in range(n_paths):
        x[:] = 0.0
        high[:] = 0.0
        alive[:] = 1.0
        y = y0
        jumps = 0.0
        integral = 0.0
        snapshot = 0
        for step in range(n_steps):
            phi = y if model < 2 else 1.0 / y
            dw2 = dw_factor[path, step]
            jumps += phi * (rho * dw2 + perp * dw_perp[path, step])
            integral += phi * phi * dt
            drift_rate = rate * (step + 1) * dt
            for a in range(n_alpha):
                alpha = alphas[a]
                variance = (alpha * phi) ** 2 * dt
                up = 2.0 * variance * e_max[path, step]
                letf = drift_rate + alpha * jumps - 0.5 * alpha * alpha * integral
                benchmark = letf + 0.5 * alpha * (alpha - 1.0) * integral
                for process in range(2):
                    new = letf if process == 0 else benchmark
                    old = x[a, process]
                    peak = 0.5 * (old + new + np.sqrt((new - old) ** 2 + up))
                    if peak > high[a, process]:
                        high[a, process] = peak
                    if new <= barrier:
                        alive[a, process] = 0.0
                    elif alive[a, process] > 0.0:
                        exponent = 2.0 * (old - barrier) * (new - barrier)
                        # exp(-40) is below the resolution of a double next to one.
                        if exponent < 40.0 * variance:
                            alive[a, process] *= 1.0 - np.exp(-exponent / variance)
                    x[a, process] = new
            if model == 0:
                y += (constant - reversion * y) * dt + diffusion * dw2
            else:
                shifted = y + diffusion * dw2
                y = (shifted + np.sqrt(shifted * shifted + 4.0 * denominator * constant * dt)) / (
                    2.0 * denominator)
            if step + 1 == snapshots[snapshot]:
                for a in range(n_alpha):
                    for process in range(2):
                        terminal[snapshot, a, process, path] = x[a, process]
                        maximum[snapshot, a, process, path] = high[a, process]
                        survival[snapshot, a, process, path] = alive[a, process]
                snapshot += 1
                if snapshot == snapshots.size:
                    break


def path_payoffs(
    params: ModelParams, alphas: np.ndarray, dt: float, snapshots: np.ndarray,
    dw_factor: np.ndarray, dw_perp: np.ndarray, e_max: np.ndarray,
) -> np.ndarray:
    """Discounted payoffs of given shocks.

    Returns shape (snapshots, leverages, payoffs, 2, paths) with payoffs in the
    order of ``PAYOFFS`` and processes L, L~.
    """
    alphas = np.asarray(alphas, dtype=float)
    snapshots = np.asarray(snapshots, dtype=np.int64)
    if np.any(np.diff(snapshots) <= 0) or snapshots[-1] > dw_factor.shape[1]:
        raise ValueError("snapshots must increase and fit in the simulated steps")
    shape = (snapshots.size, alphas.size, 2, dw_factor.shape[0])
    terminal, maximum, survival = np.empty(shape), np.empty(shape), np.empty(shape)
    y0 = params.v0 if params.model == STEIN_STEIN else (
        np.sqrt(params.v0) if params.model == HESTON else 1.0 / np.sqrt(params.v0))
    _simulate_paths(
        _MODEL_CODES[params.model], y0, *factor_scheme_constants(params), params.rho,
        params.rate, dt, alphas, snapshots, np.log(config.BARRIER / config.SPOT),
        dw_factor, dw_perp, e_max, terminal, maximum, survival)
    level = config.SPOT * np.exp(terminal)
    european = np.maximum(level - config.STRIKE, 0.0)
    lookback = np.maximum(config.SPOT * np.exp(maximum) - config.STRIKE, 0.0)
    payoffs = np.stack([european, european * survival, lookback], axis=2)
    discount = np.exp(-params.rate * snapshots * dt)
    return payoffs * discount[:, None, None, None, None]


def _batch_moments(job: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Sums and cross-product sums of the payoff vectors of one batch.

    The vector is (L, L~) on the simulated grid, followed by (L, L~) on the grid
    with twice the step when the job is coupled.
    """
    params, alphas, dt, snapshots, batch_paths, key, coupled = job
    n_steps = int(snapshots[-1])
    dims = 4 if coupled else 2
    shape = (len(snapshots), len(alphas), len(PAYOFFS), dims)
    sums, cross = np.zeros(shape), np.zeros((*shape, dims))
    for start in range(0, batch_paths, config.MC_CHUNK_PATHS):
        n = min(config.MC_CHUNK_PATHS, batch_paths - start)
        chunk_key = (*key, start)
        dw_factor, dw_perp = brownian_increments(chunk_key, n, n_steps, dt)
        e_max = bridge_exponentials(chunk_key, n, n_steps)
        values = path_payoffs(params, alphas, dt, snapshots, dw_factor, dw_perp, e_max)
        if coupled:
            coarse = path_payoffs(
                params, alphas, 2 * dt, snapshots // 2,
                dw_factor[:, ::2] + dw_factor[:, 1::2], dw_perp[:, ::2] + dw_perp[:, 1::2],
                bridge_exponentials((*chunk_key, 2), n, n_steps // 2))
            values = np.concatenate([values, coarse], axis=3)
        sums += values.sum(axis=-1)
        cross += values @ np.swapaxes(values, -1, -2)
    return sums, cross


def simulate_moments(
    params: ModelParams, alphas: tuple[float, ...], dt: float, maturities: tuple[float, ...],
    n_paths: int, n_batches: int, seed_key: tuple[int, ...], coupled: bool = False,
    workers: int = config.MC_WORKERS,
) -> dict:
    """Simulate ``n_paths`` paths in ``n_batches`` batches.

    With ``coupled`` the step ``dt`` is the fine step and every coarse increment
    is the sum of two fine ones, with independent bridge uniforms.  Returns
    ``count`` (paths per batch), ``sums`` of shape (batches, maturities,
    leverages, payoffs, D) and ``cross`` of shape (..., D, D), D = 2 or 4.
    """
    snapshots = np.rint(np.asarray(maturities) / dt).astype(np.int64)
    if not np.allclose(snapshots * dt, maturities):
        raise ValueError("every maturity must be a multiple of dt")
    if coupled and np.any(snapshots % 2):
        raise ValueError("coupled grids require an even number of fine steps")
    if n_paths % n_batches:
        raise ValueError("n_paths must be a multiple of n_batches")
    batch_paths = n_paths // n_batches
    jobs = [(params, tuple(alphas), dt, snapshots, batch_paths, (*seed_key, batch), coupled)
            for batch in range(n_batches)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(_batch_moments, jobs))
    else:
        results = [_batch_moments(job) for job in jobs]
    return {
        "count": batch_paths,
        "sums": np.stack([sums for sums, _ in results]),
        "cross": np.stack([cross for _, cross in results]),
    }


def _pooled(moments: dict) -> tuple[int, np.ndarray, np.ndarray]:
    """Total count, means and covariance matrix of the payoff vector."""
    count = moments["count"] * moments["sums"].shape[0]
    mean = moments["sums"].sum(axis=0) / count
    second = moments["cross"].sum(axis=0) / count
    covariance = second - mean[..., :, None] * mean[..., None, :]
    return count, mean, covariance


def price_estimates(moments: dict) -> dict[str, np.ndarray]:
    """Prices of shape (maturities, leverages, payoffs, D) with two standard errors:
    ``se_batch`` from the batch means and ``se_pooled`` from all paths."""
    count, mean, covariance = _pooled(moments)
    batches = moments["sums"].shape[0]
    batch_means = moments["sums"] / moments["count"]
    se_batch = batch_means.std(axis=0, ddof=1) / np.sqrt(batches) if batches > 1 else (
        np.full(mean.shape, np.nan))
    variance = np.maximum(np.diagonal(covariance, axis1=-2, axis2=-1), 0.0)
    return {"price": mean, "se_batch": se_batch, "se_pooled": np.sqrt(variance / count)}


def _drag_weights(mean: np.ndarray) -> np.ndarray:
    """Coefficients w with g = -100 (X - R Y) / mean(Y) = w . (X, Y)."""
    x, y = mean[..., 0], mean[..., 1]
    return np.stack([-100.0 / y, 100.0 * x / y**2], axis=-1)


def drag_estimates(moments: dict) -> dict[str, np.ndarray]:
    """Percentage drags on shared paths with delta-method standard errors,
    SE = 100 / (sqrt(N) mean(Y)) sd(X - R Y).  Shape (maturities, leverages, payoffs)."""
    count, mean, covariance = _pooled(moments)
    weights = _drag_weights(mean[..., :2])
    variance = np.einsum("...i,...ij,...j->...", weights, covariance[..., :2, :2], weights)
    return {"drag": 100.0 * (1.0 - mean[..., 0] / mean[..., 1]),
            "se": np.sqrt(np.maximum(variance, 0.0) / count)}


def coupled_drag_differences(moments: dict) -> dict[str, np.ndarray]:
    """Coarse-minus-fine drag differences with paired delta-method standard errors
    sd(g^c - g^f) / sqrt(N).  Moment components: (L, L~) fine, (L, L~) coarse."""
    if moments["sums"].shape[-1] != 4:
        raise ValueError("coupled moments are required")
    count, mean, covariance = _pooled(moments)
    fine = 100.0 * (1.0 - mean[..., 0] / mean[..., 1])
    coarse = 100.0 * (1.0 - mean[..., 2] / mean[..., 3])
    weights = np.concatenate(
        [-_drag_weights(mean[..., :2]), _drag_weights(mean[..., 2:])], axis=-1)
    variance = np.einsum("...i,...ij,...j->...", weights, covariance, weights)
    return {"difference": coarse - fine, "se": np.sqrt(np.maximum(variance, 0.0) / count),
            "fine": fine, "coarse": coarse}


def seed_key(tag: int, params: ModelParams, grid: int = 0) -> tuple[int, ...]:
    """Key of the shock stream of an experiment, parameter set and grid pair."""
    index = config.PARAMETER_SET_NAMES.index(astuple(params)[0])
    return (config.SEED, tag, index, grid)
