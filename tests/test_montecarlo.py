"""Monte Carlo engine: exact cases, shared increments and error estimators."""

import numpy as np
import pytest

from data.generate_synthetic import bridge_exponentials, brownian_increments
from src import approximation as ap
from src import fourier, montecarlo
from src.models import PARAMETER_SETS, STEIN_STEIN, ModelParams

DT = 1.0 / 2016.0
TAUS = (1.0 / 24.0, 1.0 / 12.0)
ALPHAS = (3.0, 1.0, -2.0)


def _run(params: ModelParams, paths: int = 20000, workers: int = 1, coupled: bool = False) -> dict:
    return montecarlo.simulate_moments(
        params, ALPHAS, DT, TAUS, paths, 2, (7, 0), coupled=coupled, workers=workers)


def test_synthetic_increments_are_reproducible_with_the_right_variance() -> None:
    first = brownian_increments((1, 2), 4000, 50, DT)
    second = brownian_increments((1, 2), 4000, 50, DT)
    np.testing.assert_array_equal(first[0], second[0])
    assert first[0].var() == pytest.approx(DT, rel=0.02)
    assert abs(np.corrcoef(first[0].ravel(), first[1].ravel())[0, 1]) < 0.02
    e_max = bridge_exponentials((1, 2), 4000, 50)
    assert e_max.mean() == pytest.approx(1.0, rel=0.02)


def test_bridge_monitoring_is_exact_for_constant_volatility() -> None:
    constant = ModelParams("flat", STEIN_STEIN, 0.0, 0.0, 0.0, 0.0, 0.2)
    estimates = montecarlo.price_estimates(_run(constant, paths=100000))
    for i, tau in enumerate(TAUS):
        for j, alpha in enumerate(ALPHAS):
            for p, payoff in enumerate(ap.PAYOFFS):
                exact = ap.constant_volatility_price(
                    payoff, constant.rate, constant.rate, abs(alpha) * 0.2, tau)
                gap = estimates["price"][i, j, p, 0] - exact
                assert abs(gap) < 4.0 * estimates["se_pooled"][i, j, p, 0]


@pytest.mark.parametrize("name", ["SS-I", "H-I", "3/2-I"])
def test_european_prices_agree_with_fourier_values(name: str) -> None:
    params = PARAMETER_SETS[name]
    estimates = montecarlo.price_estimates(_run(params, paths=40000))
    for i, tau in enumerate(TAUS):
        for j, alpha in enumerate(ALPHAS):
            for d, process in enumerate(fourier.PROCESSES):
                exact = fourier.european_prices(params, alpha, process, tau, [100.0])[0]
                gap = estimates["price"][i, j, 0, d] - exact
                assert abs(gap) < 4.0 * estimates["se_pooled"][i, j, 0, d]


def test_unit_leverage_paths_coincide_with_the_benchmark() -> None:
    result = montecarlo.drag_estimates(_run(PARAMETER_SETS["H-I"]))
    np.testing.assert_allclose(result["drag"][:, 1], 0.0, atol=1e-12)
    np.testing.assert_allclose(result["se"][:, 1], 0.0, atol=1e-6)
    assert np.all(result["drag"][:, [0, 2]] > 0)


def test_results_do_not_depend_on_the_number_of_workers() -> None:
    single = _run(PARAMETER_SETS["SS-I"], paths=4000)
    parallel = _run(PARAMETER_SETS["SS-I"], paths=4000, workers=2)
    np.testing.assert_allclose(single["sums"], parallel["sums"], rtol=1e-14)


def test_drag_standard_error_matches_the_delta_method_on_paths() -> None:
    params = PARAMETER_SETS["H-I"]
    n = 3000
    shocks = brownian_increments((3,), n, 84, DT)
    values = montecarlo.path_payoffs(
        params, np.array([3.0]), DT, np.array([84]), *shocks, bridge_exponentials((3,), n, 84))
    x, y = values[0, 0, 0, 0], values[0, 0, 0, 1]
    moments = {"count": n, "sums": values.sum(axis=-1)[None],
               "cross": (values @ np.swapaxes(values, -1, -2))[None]}
    expected = 100.0 / (np.sqrt(n) * y.mean()) * np.std(x - x.mean() / y.mean() * y)
    assert montecarlo.drag_estimates(moments)["se"][0, 0, 0] == pytest.approx(expected, rel=1e-8)


def test_coupled_grids_share_the_brownian_path() -> None:
    params = PARAMETER_SETS["H-I"]
    coupled = _run(params, paths=4000, coupled=True)
    fine = _run(params, paths=4000)
    np.testing.assert_allclose(coupled["sums"][..., :2], fine["sums"], rtol=1e-14)
    result = montecarlo.coupled_drag_differences(coupled)
    independent = np.sqrt(2) * montecarlo.drag_estimates(fine)["se"]
    assert np.all(result["se"][:, [0, 2]] < 0.5 * independent[:, [0, 2]])


def test_invalid_grids_are_rejected() -> None:
    params = PARAMETER_SETS["H-I"]
    with pytest.raises(ValueError):
        montecarlo.simulate_moments(params, ALPHAS, 0.03, TAUS, 100, 2, (0,))
    with pytest.raises(ValueError):
        montecarlo.coupled_drag_differences(_run(params, paths=100))
    with pytest.raises(ValueError):
        brownian_increments((0,), 0, 5, DT)
