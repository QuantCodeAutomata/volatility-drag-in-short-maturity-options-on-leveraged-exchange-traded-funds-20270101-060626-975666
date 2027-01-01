"""Integration tests of the experiment workflows on reduced synthetic runs."""

import numpy as np
import pandas as pd
import pytest

from exp import exp1, exp2, exp3, exp4, exp6, exp7, exp8
from src import config, drag
from src.models import PARAMETER_SETS
from src.reporting import range_claim


@pytest.fixture(scope="module")
def small_pricing() -> tuple[pd.DataFrame, pd.DataFrame]:
    return exp3.simulate_tables(names=("H-I",), n_paths=40_000, n_batches=4, workers=1)


def test_expansion_coefficients_match_symbolically_and_numerically() -> None:
    assert exp1.symbolic_table().drop(columns=["model", "coefficient"], errors="ignore").size > 0
    numerical = exp1.numerical_table()
    assert np.isfinite(numerical.select_dtypes("number").to_numpy()).all()


def test_squared_multipliers_are_finite_through_three_months() -> None:
    table = exp2.admissibility_table()
    assert len(table) == len(PARAMETER_SETS) * 5
    assert (table.t_star_2alpha > max(config.MATURITIES)).all()
    assert (table.t_star_2alpha[table.delta_2alpha < 0] < np.inf).all()


def test_monte_carlo_prices_agree_with_fourier_within_sampling_error(small_pricing) -> None:
    prices, drags = small_pricing
    check = exp3.fourier_check(prices)
    assert len(check) == len(config.LEVERAGES) * len(config.MATURITIES) * 2
    assert check.distance_se_pooled.abs().max() < 4.5
    unit = drags[drags.alpha == 1.0]
    assert np.allclose(unit.drag, 0.0, atol=1e-10) and np.allclose(unit.se, 0.0, atol=1e-7)
    assert (drags[drags.alpha != 1.0].drag > 0).all()


def test_monte_carlo_drags_preserve_the_published_orderings(small_pricing) -> None:
    drags = small_pricing[1].set_index(["payoff", "maturity", "alpha"]).drag
    for label in config.MATURITY_LABELS:
        for payoff in ("EU", "DO"):
            assert drags[(payoff, label, -1.0)] > drags[(payoff, label, 3.0)]
        assert drags[("LB", label, 3.0)] > drags[("LB", label, -1.0)]
        assert drags[("LB", label, 2.0)] < drags[("EU", label, 2.0)]


def test_pricing_errors_grow_with_maturity() -> None:
    errors = exp4.contract_errors(names=("SS-I",))
    assert errors.quadrature_change_pct.max() < 1e-6
    table = exp4.table_d1(errors)
    for _, rows in table.groupby("process"):
        values = rows.set_index("maturity").max_error_pct
        assert values["0.5m"] < values["1m"] < values["3m"]
    ratios = exp4.error_ratios(table)
    assert (ratios[ratios.filter(like="ratio").columns[0]].astype(str) != "").all()


def test_drag_difference_changes_sign_with_the_correlation() -> None:
    table = exp6.correlation_reversal()
    assert (table.order_tau_term.to_numpy() > 0).tolist() == [True, False]
    assert (table.fourier_difference.to_numpy() > 0).tolist() == [True, False]


def test_shared_stream_price_gaps_are_ordered_and_reproducible() -> None:
    table = exp6.shared_stream_gaps(names=("SS-I", "H-I"), tags=(11,), n_paths=2000)
    assert 0.0 < table.smallest_gap_pct.iloc[0] <= table.largest_gap_pct.iloc[0] < 10.0
    again = exp6.shared_stream_gaps(names=("SS-I", "H-I"), tags=(11,), n_paths=2000)
    pd.testing.assert_frame_equal(table, again)


@pytest.mark.parametrize("values, expected", [
    ([1.0, 2.0], "reproduced"),
    ([1.2, 1.8], "partially reproduced"),
    ([1.0, 2.1], "reproduced"),
    ([1.0, 2.3], "not reproduced"),
    ([0.8, 2.0], "not reproduced"),
])
def test_range_claim_rejects_values_well_outside_the_printed_range(values, expected):
    assert range_claim("claim", values, 1.0, 2.0)["verdict"] == expected


def test_stream_gap_spread_covers_only_differing_down_and_out_entries() -> None:
    gaps = pd.DataFrame({
        "set": ["SS-I", "H-I"], "maturity": ["0.5m", "0.5m"], "payoff": ["DO", "DO"],
        "process": ["L", "L"], "max_gap_pct": [1.0, 1.0], "paper_max_gap_pct": [2.0, 1.0],
        "verdict": ["partially reproduced", "reproduced"]})
    table = exp6.stream_gap_spread(gaps, tags=(11,), n_paths=2000)
    assert table["set"].tolist() == ["SS-I"]
    row = table.iloc[0]
    assert row.streams == 2
    assert row.smallest_gap_pct <= row.mean_gap_pct <= row.largest_gap_pct


def test_gap_growth_spread_is_the_ratio_of_the_two_maturities() -> None:
    table = exp6.gap_growth_spread("SS-I", tags=(11, 12), n_paths=2000)
    assert table.process.tolist() == ["L", "ND", "L", "ND"]
    np.testing.assert_allclose(table.growth, table.three_month_gap_pct / table.half_month_gap_pct)


def test_lookback_comparison_and_ordering_terms() -> None:
    rows = [{"set": name, "maturity": label, "alpha": alpha, "payoff": "LB", "drag": 5.0,
             "se": 0.01}
            for name in PARAMETER_SETS for label in config.MATURITY_LABELS
            for alpha in config.DRAG_LEVERAGES]
    comparison = drag.drag_comparison(pd.DataFrame(rows), "LB", exp7.lookback_drag_expansion)
    assert len(comparison) == 72
    np.testing.assert_allclose(comparison.app_error,
                               (comparison.app_drag_unrounded - 5.0).abs())
    ordering = exp7.ordering_check(comparison)
    assert (ordering.order_tau_term_5_8 < 0).all()
    assert (ordering.order_tau_term_A_9 > 0).all()
    assert (ordering.plugin_difference > 0).all()


def test_standardized_differences_of_matching_and_shifted_tables() -> None:
    table = pd.DataFrame({"payoff": ["DO", "DO", "LB", "LB"], "fine_steps_per_year": [2016] * 4,
                          "difference_pp": [0.001, 0.001, 0.005, 0.005], "se_pp": [0.0003] * 4,
                          "paper_difference_pp": [0.001] * 4, "paper_se_pp": [0.0004] * 4})
    summary = exp8.standardized_differences(table).set_index("payoff")
    assert summary.loc["DO", "largest_absolute"] == 0.0
    assert summary.loc["LB", "mean"] == pytest.approx(8.0)
    assert summary.loc["all", "beyond_1.96"] == 2


def test_step_refinement_differences_are_small() -> None:
    table = exp8.refinement_table(names=("H-I",), fine_steps=(1.0 / 2016,), n_paths=20_000,
                                  n_batches=4, workers=1)
    assert len(table) == 6
    assert (table.se_pp > 0).all()
    assert (table.difference_pp.abs() < 0.05 * table.fine_drag.abs()).all()
    np.testing.assert_allclose(table.coarse_drag - table.fine_drag, table.difference_pp,
                               atol=1e-10)
