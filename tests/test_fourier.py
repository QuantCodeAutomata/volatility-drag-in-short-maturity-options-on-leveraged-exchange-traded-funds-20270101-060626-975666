"""Fourier reference prices: martingale property, bounds and quadrature accuracy."""

import numpy as np
import pytest

from src import fourier
from src.models import PARAMETER_SETS

NAMES = ["SS-I", "H-II", "3/2-I"]


@pytest.mark.parametrize("process", fourier.PROCESSES)
@pytest.mark.parametrize("name", NAMES)
def test_characteristic_function_is_normalised_and_martingale(name: str, process: str) -> None:
    params = PARAMETER_SETS[name]
    values = fourier.characteristic_function(
        params, 3.0, process, np.array([0.0, -1j]), 1.0 / 12.0)
    np.testing.assert_allclose(values, [1.0, 1.0], atol=1e-10)


@pytest.mark.parametrize("name", NAMES)
def test_prices_respect_no_arbitrage_shape(name: str) -> None:
    params = PARAMETER_SETS[name]
    strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    prices = fourier.european_prices(params, -2.0, "L", 0.25, strikes)
    assert np.all(np.diff(prices) < 0)
    assert np.all(np.diff(prices, 2) > 0)
    assert np.all(prices >= np.maximum(100.0 - strikes * np.exp(-params.rate * 0.25), 0.0))


@pytest.mark.parametrize("name", NAMES)
def test_quadrature_has_converged(name: str) -> None:
    params = PARAMETER_SETS[name]
    coarse = fourier.european_prices(params, 3.0, "ND", 1.0 / 24.0, [100.0])
    fine = fourier.european_prices(params, 3.0, "ND", 1.0 / 24.0, [100.0], nodes=64)
    np.testing.assert_allclose(coarse, fine, rtol=1e-9)


def test_invalid_inputs_are_rejected() -> None:
    with pytest.raises(ValueError):
        fourier.european_prices(PARAMETER_SETS["H-I"], 3.0, "L", 0.0, [100.0])
    with pytest.raises(ValueError):
        fourier.log_forward(PARAMETER_SETS["H-I"], 3.0, "X", np.array([0.1]))
