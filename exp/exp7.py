"""Experiment 7: percentage volatility drag of fixed-strike lookback calls
(Proposition 5.5, Corollary 5.6, Section 6.3, Tables D.2 and D.5).

Monte Carlo drags and prices are those saved by ``python -m exp.exp3``.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, drag, paper_values
from src.approximation import (EUROPEAN, LOOKBACK, lookback_drag_expansion, lookback_ordering_term,
                               lookback_plugin_ordering_term)
from src.models import HESTON, PARAMETER_SETS, STEIN_STEIN, ModelParams
from src.reporting import (RESULTS_DIR, claim, load_table, range_claim, save_table, verdict,
                           verdict_counts, worst)

# Half-units of the last printed digits.
_ROUNDING = {2: 5e-3, 4: 5e-5}


def leading_price_error(params: ModelParams, tau: float) -> float:
    """Leading relative price error sqrt(pi/32) |rho xi phi' / phi| sqrt(tau) of the
    constant-volatility lookback price, eq. (A.8), in percent."""
    if params.model == STEIN_STEIN:
        ratio = params.xi / params.v0
    elif params.model == HESTON:
        ratio = params.xi / (2 * np.sqrt(params.v0))
    else:
        ratio = params.xi * np.sqrt(params.v0) / 2
    return float(100.0 * np.sqrt(np.pi / 32) * abs(params.rho) * ratio * np.sqrt(tau))


def ordering_check(comparison: pd.DataFrame) -> pd.DataFrame:
    """D(-1) - D(3) for Monte Carlo and the plug-in next to the order-tau terms of
    eqs. (5.8) and (A.9)."""
    measured = drag.ordering_table(comparison, "mc_drag")
    plugin = drag.ordering_table(comparison, "app_drag_unrounded")
    records = []
    for name, params in PARAMETER_SETS.items():
        for label, tau in zip(config.MATURITY_LABELS, config.MATURITIES):
            records.append({
                "set": name, "maturity": label,
                "mc_difference": measured[(name, label)],
                "order_tau_term_5_8": lookback_ordering_term(params, tau),
                "plugin_difference": plugin[(name, label)],
                "order_tau_term_A_9": lookback_plugin_ordering_term(params, tau),
                "coefficient_100tau_A_9": lookback_plugin_ordering_term(params, tau) / (100 * tau),
                "leading_price_error_pct": leading_price_error(params, tau),
            })
    return pd.DataFrame(records)


def error_summary(comparison: pd.DataFrame) -> pd.DataFrame:
    """Largest errors and cases in which (5.7) is closer, against this run's Monte
    Carlo drags and against the paper's printed values."""
    records = []
    for source, frame in (("this run", comparison),
                          ("printed", drag.with_printed_values(comparison))):
        for label in config.MATURITY_LABELS:
            selected = frame[frame.maturity == label]
            records.append({
                "monte_carlo": source, "maturity": label,
                "max_app_error_pp": selected.app_error.max(),
                "max_two_term_error_pp": selected.two_term_error.max(),
                **drag.closer_counts(selected),
            })
    return pd.DataFrame(records)


def halving_table(comparison: pd.DataFrame, mc_drags: pd.DataFrame) -> pd.DataFrame:
    """Ratio of the lookback to the European Monte Carlo drag per maturity (the
    leading terms of eqs. (5.5) and (5.7) give one half)."""
    index = ["set", "maturity", "alpha"]
    european = mc_drags[mc_drags.payoff == EUROPEAN].set_index(index).drag
    lookback = comparison.set_index(index).mc_drag
    ratio = lookback / european.loc[lookback.index]
    return (ratio.groupby("maturity", sort=False).agg(["min", "median", "max"])
            .add_suffix("_ratio").reset_index())


def _value_claim(
    name: str, value: float, paper: float, digits: int = 4, se: float = 0.0, paper_se: float = 0.0
) -> dict:
    return claim(name, f"{paper:.{digits}f}", f"{value:.{digits}f}",
                 verdict(value, paper, se, paper_se, _ROUNDING[digits]))


def _count_claim(name: str, count: int, paper: int, total: int) -> dict:
    return claim(name, f"{paper} of {total}", f"{count} of {total}", count == paper)


def claims_table(
    comparison: pd.DataFrame, ordering: pd.DataFrame, summary: pd.DataFrame,
    halving: pd.DataFrame, gaps: pd.DataFrame, changes: pd.DataFrame,
) -> list[dict]:
    """Statements of Sections 5.4 and 6.3 next to the replication."""
    rows = summary[summary.monte_carlo == "this run"].set_index("maturity")
    ratios = halving.set_index("maturity")
    drags = comparison.set_index(["set", "maturity", "alpha"])
    claims = [claim(
        "Median lookback / European drag ratio at half a month", "one half at leading order",
        f"{ratios.median_ratio['0.5m']:.3f}",
        verdict(ratios.median_ratio["0.5m"], 0.5))]
    claims.append(_value_claim("SS-I 1m lookback Monte Carlo drag, alpha = 3 (%)",
                               drags.mc_drag[("SS-I", "1m", 3.0)], 3.9458))
    claims.append(_count_claim("Entries with D(3) > D(-1), Monte Carlo",
                               int((ordering.mc_difference < 0).sum()), len(ordering),
                               len(ordering)))
    for name, leveraged, inverse in (("SS-I", 7.3256, 6.8192), ("3/2-II", 7.7253, 7.6251)):
        for alpha, paper in ((3.0, leveraged), (-1.0, inverse)):
            claims.append(_value_claim(f"{name} 3m lookback drag, alpha = {alpha:g} (%)",
                                       drags.mc_drag[(name, "3m", alpha)], paper))

    month = ordering[ordering.maturity == "1m"]
    claims.append(range_claim("Order-tau term of (5.8) at one month (pp)",
                              month.order_tau_term_5_8, -0.53, -0.26, digits=2))
    claims.append(range_claim("Monte Carlo D(-1) - D(3) at one month (pp)",
                              month.mc_difference, -0.36, -0.16, digits=2))
    worst_set = ordering.set_index(["set", "maturity"]).loc[("3/2-II", "3m")]
    claims.append(_value_claim("3/2-II 3m order-tau term of (5.8) (pp)",
                               worst_set.order_tau_term_5_8, -1.32, 2))
    ses = [drags.mc_se[("3/2-II", "3m", alpha)] for alpha in (-1.0, 3.0)]
    printed_ses = [drags.paper_mc_se[("3/2-II", "3m", alpha)] for alpha in (-1.0, 3.0)]
    claims.append(_value_claim(
        "3/2-II 3m Monte Carlo D(-1) - D(3) (pp)", worst_set.mc_difference, -0.1002,
        se=float(np.hypot(*ses)), paper_se=float(np.hypot(*printed_ses))))

    claims.append(_count_claim("Cases with the two-term expansion (5.7) closer",
                               int(rows.two_term_closer.sum()), 71, int(rows.cases.sum())))
    for label, two_term, plugin in zip(
            config.MATURITY_LABELS, (0.18, 0.51, 2.58), (0.85, 1.78, 6.79)):
        claims.append(_value_claim(f"{label} maximum error of (5.7) (pp)",
                                   rows.max_two_term_error_pp[label], two_term, 2))
        claims.append(_value_claim(f"{label} maximum plug-in error (pp)",
                                   rows.max_app_error_pp[label], plugin, 2))

    claims.append(range_claim("100 tau coefficient of (A.9)", ordering.coefficient_100tau_A_9,
                              0.0869, 0.2141))
    claims.append(_count_claim("Entries with a larger plug-in drag at alpha = -1",
                               int((ordering.plugin_difference > 0).sum()), len(ordering),
                               len(ordering)))
    for label, bounds in zip(config.MATURITY_LABELS, ((3.6, 6.0), (5.1, 8.5), (8.8, 14.7))):
        claims.append(range_claim(
            f"Leading plug-in price error of (A.8) at {label} (%)",
            ordering[ordering.maturity == label].leading_price_error_pct, *bounds, digits=1))
    three = gaps[gaps.maturity == "3m"].max_gap_pct
    claims.append(range_claim("Table D.2 three-month lookback price gaps (%)", three,
                              7.6146, 19.8040))
    claims.append(range_claim("Lookback gap growth from half a month to three months",
                              drag.gap_growth(gaps, LOOKBACK), 1.76, 3.02, digits=2))
    largest = changes.max_change_pct.max()
    claims.append(claim(
        "Largest change of three-month lookback plug-in prices with exact inputs (%)",
        "at most 2.3", f"{largest:.2f}", bool(largest <= 2.3 + 0.05)))
    for title, verdicts in (("Table D.5 Monte Carlo drags", comparison.mc_verdict),
                            ("Table D.5 plug-in drags", comparison.app_verdict),
                            ("Table D.2 lookback price gaps", gaps.verdict)):
        counts = verdict_counts(verdicts)
        claims.append(claim(
            f"{title}, entry by entry", f"{len(verdicts)} entries",
            ", ".join(f"{count} {name}" for name, count in counts.items()), worst(verdicts)))
    return claims


def plot_drags(comparison: pd.DataFrame) -> None:
    """Approximation errors of both estimators against maturity."""
    figure, axis = plt.subplots(figsize=(7, 4.5))
    positions = {label: k for k, label in enumerate(config.MATURITY_LABELS)}
    for column, label, offset, marker in (("app_error", "plug-in (6.1)", -0.1, "o"),
                                          ("two_term_error", "two-term (5.7)", 0.1, "x")):
        axis.scatter(comparison.maturity.map(positions) + offset, comparison[column],
                     s=18, marker=marker, label=label)
    axis.set_yscale("log")
    axis.set_xticks(range(len(positions)), list(positions))
    axis.set_xlabel("maturity")
    axis.set_ylabel("absolute drag error against Monte Carlo (pp)")
    axis.set_title("Lookback drag: approximation errors over sets and leverages")
    axis.legend()
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "exp7_lookback_errors.png", dpi=150)
    plt.close(figure)


def main() -> None:
    """Build the lookback drag comparison and save it with the claims."""
    mc_drags, mc_prices = load_table("exp3_mc_drags"), load_table("exp3_mc_prices")
    comparison = save_table(
        drag.drag_comparison(mc_drags, LOOKBACK, lookback_drag_expansion), "exp7_drag_lookback")
    gaps = save_table(drag.price_gap_table(mc_prices, (LOOKBACK,)), "exp7_price_gaps")
    ordering = save_table(ordering_check(comparison), "exp7_ordering")
    summary = save_table(error_summary(comparison), "exp7_error_summary")
    halving = save_table(halving_table(comparison, mc_drags), "exp7_halving")
    changes = save_table(drag.exact_input_changes(LOOKBACK, config.MATURITIES[-1]),
                         "exp7_exact_input_changes")
    claims = claims_table(comparison, ordering, summary, halving, gaps, changes)
    print(save_table(claims, "exp7_claims").to_string(index=False))
    plot_drags(comparison)


if __name__ == "__main__":
    main()
