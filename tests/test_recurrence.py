"""Recurrence (3.15) against the published closed forms and limiting cases."""

import pytest

from src import verification
from src.models import HESTON, PARAMETER_SETS, STEIN_STEIN, THREE_HALVES
from src.recurrence import COEFFICIENT_INDICES, scaled_coefficients, solve_recurrence


def test_there_are_twelve_coefficients_of_weight_at_most_five() -> None:
    assert len(COEFFICIENT_INDICES) == 12
    assert all(i + 2 * j <= 5 for i, j in COEFFICIENT_INDICES)


@pytest.mark.parametrize("model", [STEIN_STEIN, HESTON, THREE_HALVES])
def test_recurrence_reproduces_closed_forms(model: str) -> None:
    differences = verification.closed_form_differences(model)
    assert [key for key, value in differences.items() if value != 0] == []


@pytest.mark.parametrize("phi_sign", [1, -1])
def test_general_low_order_formulas(phi_sign: int) -> None:
    differences = verification.general_formula_differences(phi_sign)
    assert [key for key, value in differences.items() if value != 0] == []


def test_constant_volatility_has_a_flat_smile() -> None:
    sym = verification.model_field()
    flat = {**sym, "level": sym["level"] * 0, "xi": sym["xi"] * 0}
    inputs = verification.model_inputs(STEIN_STEIN, flat, benchmark=False)
    coefficients = scaled_coefficients(solve_recurrence(inputs))
    assert coefficients[(0, 0)] == sym["m"] * sym["x"]
    assert all(value == 0 for key, value in coefficients.items() if key != (0, 0))


@pytest.mark.parametrize("name", list(PARAMETER_SETS))
@pytest.mark.parametrize("alpha", [-2.0, -1.0, 1.0, 2.0, 3.0])
def test_numerical_agreement_at_parameter_sets(name: str, alpha: float) -> None:
    assert verification.largest_numerical_gap(PARAMETER_SETS[name], alpha) < 1e-12


def test_stein_stein_sign_convention_for_negative_volatility() -> None:
    params = PARAMETER_SETS["SS-I"]
    assert verification.largest_numerical_gap(params, 3.0, -params.v0) < 1e-12
