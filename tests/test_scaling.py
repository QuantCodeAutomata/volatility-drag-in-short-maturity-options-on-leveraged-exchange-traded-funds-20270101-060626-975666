"""Leverage scaling of the limiting smile (Theorem 4.1, Corollary 4.2)."""

import numpy as np
import pytest

from src import scaling
from src.models import HESTON, PARAMETER_SETS, STEIN_STEIN, THREE_HALVES


@pytest.mark.parametrize("model", [STEIN_STEIN, HESTON, THREE_HALVES])
def test_symbolic_scaling_identity_holds_for_both_signs(model: str) -> None:
    residuals = scaling.symbolic_scaling_residuals(model)
    assert len(residuals) == 12
    assert all(residual == 0 for residual in residuals)


def test_odd_derivatives_flip_sign_for_inverse_leverage() -> None:
    params = PARAMETER_SETS["H-I"]
    unit = scaling.spatial_coefficients(params, 1.0, params.v0)
    inverse = scaling.spatial_coefficients(params, -2.0, params.v0)
    orders = np.arange(6)
    np.testing.assert_allclose(inverse, 2.0 * (-2.0) ** (-orders) * unit, rtol=1e-13)
    assert np.sign(inverse[1]) == -np.sign(unit[1])


@pytest.mark.parametrize("name", ["SS-I", "3/2-I"])
def test_eikonal_smile_scales_and_matches_the_taylor_coefficients(name: str) -> None:
    params = PARAMETER_SETS[name]
    x, v = 0.02, params.v0
    leveraged = scaling.eikonal_smile(params, -2.0, x, v)
    scaled = 2.0 * scaling.eikonal_smile(params, 1.0, -x / 2.0, v)
    assert leveraged == pytest.approx(scaled, abs=1e-10)
    assert leveraged == pytest.approx(scaling.taylor_smile(params, -2.0, x, v), abs=1e-7)
    assert abs(scaling.reduced_equation_residual(params, -2.0, x, v)) < 1e-6


def test_eikonal_smile_at_the_money_is_the_local_volatility() -> None:
    params = PARAMETER_SETS["H-I"]
    assert scaling.eikonal_smile(params, -2.0, 0.0, 0.09) == pytest.approx(0.6)


@pytest.mark.parametrize("alpha", [2.0, -1.0])
def test_maturity_correction_has_the_predicted_slope(alpha: float) -> None:
    params = PARAMETER_SETS["H-I"]
    tau = 1.0 / 1008.0
    residual = scaling.scaling_residuals(params, (alpha,), tau, (0.0,))[alpha]
    predicted = scaling.correction_slope(params, alpha)
    assert np.sign(predicted) == (-1.0 if alpha > 1 else 1.0)
    assert residual["scaled"][0] / tau == pytest.approx(predicted, rel=0.05)
    assert abs(residual["shifted"][0]) < 0.1 * abs(residual["scaled"][0])
