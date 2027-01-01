"""Synthetic shocks of the Monte Carlo experiments (Section 6.1).

Every block of paths is identified by an integer key, so that results do not
depend on the order in which blocks are simulated.
"""

import numpy as np


def _generator(key: tuple[int, ...]) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(key))


def brownian_increments(
    key: tuple[int, ...], n_paths: int, n_steps: int, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """Independent increments of the factor motion W^2 and of W^perp over steps ``dt``.

    Returns two arrays of shape (n_paths, n_steps).
    """
    if n_paths < 1 or n_steps < 1 or dt <= 0:
        raise ValueError("n_paths, n_steps and dt must be positive")
    rng = _generator((*key, 0))
    scale = np.sqrt(dt)
    dw_factor = rng.standard_normal((n_paths, n_steps)) * scale
    dw_perp = rng.standard_normal((n_paths, n_steps)) * scale
    return dw_factor, dw_perp


def bridge_exponentials(key: tuple[int, ...], n_paths: int, n_steps: int) -> np.ndarray:
    """E = -log(U) for the bridge maximum of every step, U uniform.

    Returns an array of shape (n_paths, n_steps).
    """
    if n_paths < 1 or n_steps < 1:
        raise ValueError("n_paths and n_steps must be positive")
    return _generator((*key, 1)).standard_exponential((n_paths, n_steps))
