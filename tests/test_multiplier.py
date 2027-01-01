"""Exact multipliers (Appendix B), their approximation and admissibility."""

from math import inf, log

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from src import multiplier
from src.models import PARAMETER_SETS, carry_coefficient

SETS = list(PARAMETER_SETS.values())


@pytest.mark.parametrize("alpha", [3.0, -2.0])
@pytest.mark.parametrize("name", ["H-I", "H-II"])
def test_heston_closed_form_matches_riccati_integration(name: str, alpha: float) -> None:
    params = PARAMETER_SETS[name]
    k, c = params.k_alpha(alpha), carry_coefficient(alpha)
    taus = np.array([0.1, 0.5, 1.0])
    solution = solve_ivp(
        lambda _, y: [0.5 * params.xi**2 * y[0] ** 2 - k * y[0] + c,
                      params.level * params.drift * y[0]],
        (0, 1.0), [0.0, 0.0], t_eval=taus, method="DOP853", rtol=1e-12, atol=1e-14)
    f, h = multiplier.heston_riccati(
        np.array([k]), np.array([c]), params.level * params.drift, params.xi, taus)
    np.testing.assert_allclose(f[:, 0].real, solution.y[0], rtol=1e-9)
    np.testing.assert_allclose(h[:, 0].real, solution.y[1], rtol=1e-9)


def test_heston_double_root_branch_is_continuous() -> None:
    k, xi, taus = 1.5, 0.5, np.array([0.25, 1.0])
    lam = k**2 / (2 * xi**2)
    exact = multiplier.heston_riccati(np.array([k]), np.array([lam]), 0.1, xi, taus)
    near = multiplier.heston_riccati(np.array([k]), np.array([lam * (1 - 1e-7)]), 0.1, xi, taus)
    for a, b in zip(exact, near):
        np.testing.assert_allclose(a, b, rtol=1e-5)


@pytest.mark.parametrize("params", SETS, ids=lambda p: p.name)
def test_multiplier_tends_to_one_at_zero_maturity(params) -> None:
    values = multiplier.exact_log_multiplier(params, 3.0, np.array([1e-6]))
    assert abs(values[0]) < 1e-5


@pytest.mark.parametrize("name", ["SS-I", "H-I", "3/2-I"])
def test_multiplier_solves_the_forward_equation(name: str) -> None:
    params = PARAMETER_SETS[name]
    assert abs(multiplier.pde_residual(params, 3.0, 0.1, params.v0)) < 1e-5


@pytest.mark.parametrize("name", ["SS-I", "H-I", "3/2-I"])
def test_third_order_approximation_error_is_fourth_order(name: str) -> None:
    params = PARAMETER_SETS[name]
    taus = np.array([0.02, 0.01])
    error = np.abs(multiplier.exact_log_multiplier(params, -2.0, taus)
                   - multiplier.approximate_log_multiplier(params, -2.0, taus))
    assert log(error[0] / error[1], 2) == pytest.approx(4.0, abs=0.4)


def test_no_carry_without_leverage() -> None:
    params = PARAMETER_SETS["H-I"]
    taus = np.array([0.25])
    assert multiplier.exact_log_multiplier(params, 1.0, taus)[0] == pytest.approx(
        params.rate * 0.25, abs=1e-14)


def test_published_explosion_times_of_the_squared_multiplier() -> None:
    # Table D.7, leverage 2 alpha = -4.
    assert round(multiplier.explosion_time(PARAMETER_SETS["SS-II"], -4.0), 2) == 1.24
    assert round(multiplier.explosion_time(PARAMETER_SETS["H-I"], -4.0), 2) == 4.31
    assert round(multiplier.explosion_time(PARAMETER_SETS["H-II"], -4.0), 2) == 2.03
    assert multiplier.explosion_time(PARAMETER_SETS["SS-I"], 6.0) == inf


def test_riccati_solution_blows_up_at_the_explosion_time() -> None:
    params = PARAMETER_SETS["SS-II"]
    horizon = multiplier.explosion_time(params, -4.0)
    f, _, _ = multiplier.stein_stein_riccati(
        np.array([params.k_alpha(-4.0)]), np.array([carry_coefficient(-4.0)]),
        params.level * params.drift, params.xi, np.array([0.5 * horizon, 0.999 * horizon]))
    assert f[1, 0] > 100 * f[0, 0]


def test_maturity_beyond_explosion_is_rejected() -> None:
    with pytest.raises(ValueError):
        multiplier.exact_log_multiplier(PARAMETER_SETS["SS-II"], -4.0, np.array([2.0]))
