"""Percentage drags and plug-in price gaps compared with Monte Carlo
(Sections 5 and 6.3, Tables D.2-D.5).
"""

from typing import Callable

import numpy as np
import pandas as pd

from src import config, fourier, paper_values
from src.approximation import (DOWN_AND_OUT, EUROPEAN, LOOKBACK, PAYOFFS, approximate_price,
                               constant_volatility_price, european_drag_expansion,
                               lookback_drag_expansion, percentage_drag)
from src.blackscholes import implied_volatility
from src.models import PARAMETER_SETS, ModelParams
from src.reporting import verdict

# Half-unit of the last printed digit of the paper's tables.
_ROUNDING_4 = 5e-5
_PRICE_DECIMALS = 4


def plugin_drag(
    params: ModelParams, alpha: float, payoff: str, tau: float, rounded: bool = False
) -> float:
    """D_app^P of eq. (6.1); ``rounded`` rounds both prices to four decimals,
    the convention of the printed App. values (Section 6.3)."""
    prices = [approximate_price(params, alpha, process, payoff, tau) for process in ("L", "ND")]
    if rounded:
        prices = [round(price, _PRICE_DECIMALS) for price in prices]
    return percentage_drag(*prices)


def drag_comparison(
    mc_drags: pd.DataFrame, payoff: str, expansion: Callable[[ModelParams, float, float], float],
) -> pd.DataFrame:
    """Monte Carlo, plug-in and two-term drags next to Table D.3, D.4 or D.5.

    ``mc_drags`` has columns set, alpha, maturity, payoff, drag, se.
    """
    printed = {"EU": paper_values.TABLE_D3, "DO": paper_values.TABLE_D4,
               "LB": paper_values.TABLE_D5}[payoff]
    indexed = mc_drags[mc_drags.payoff == payoff].set_index(["set", "maturity", "alpha"])
    records = []
    for name, params in PARAMETER_SETS.items():
        for m, (label, tau) in enumerate(zip(config.MATURITY_LABELS, config.MATURITIES)):
            for column, alpha in enumerate(paper_values.DRAG_ORDER):
                mc = indexed.loc[(name, label, alpha)]
                paper_mc, paper_se, paper_app = printed[name][m][column]
                app = plugin_drag(params, alpha, payoff, tau, rounded=True)
                unrounded = plugin_drag(params, alpha, payoff, tau)
                two_term = expansion(params, alpha, tau)
                records.append({
                    "set": name, "maturity": label, "alpha": alpha,
                    "mc_drag": mc.drag, "mc_se": mc.se,
                    "paper_mc_drag": paper_mc, "paper_mc_se": paper_se,
                    "mc_verdict": verdict(mc.drag, paper_mc, mc.se, paper_se, _ROUNDING_4),
                    "app_drag": app, "paper_app_drag": paper_app,
                    "app_verdict": verdict(app, paper_app, rounding=_ROUNDING_4),
                    "app_drag_unrounded": unrounded, "two_term_drag": two_term,
                    "app_error": abs(unrounded - mc.drag),
                    "two_term_error": abs(two_term - mc.drag),
                })
    return pd.DataFrame(records)


def with_printed_values(comparison: pd.DataFrame) -> pd.DataFrame:
    """The comparison with both errors measured against the paper's printed Monte
    Carlo drags and with its printed plug-in drags, to separate formula
    differences from Monte Carlo sampling noise."""
    printed = comparison.copy()
    printed["app_error"] = (printed.paper_app_drag - printed.paper_mc_drag).abs()
    printed["two_term_error"] = (printed.two_term_drag - printed.paper_mc_drag).abs()
    return printed


def closer_counts(comparison: pd.DataFrame) -> dict[str, int]:
    """Cases in which the two-term expansion is closer to Monte Carlo."""
    closer = comparison.two_term_error < comparison.app_error
    return {"two_term_closer": int(closer.sum()),
            "two_term_closer_positive_leverage": int(closer[comparison.alpha > 0].sum()),
            "two_term_closer_inverse": int(closer[comparison.alpha < 0].sum()),
            "cases": len(comparison)}


def ordering_table(comparison: pd.DataFrame, column: str) -> pd.Series:
    """D(-1) - D(3) of ``column`` for every (set, maturity)."""
    wide = comparison.pivot(index=["set", "maturity"], columns="alpha", values=column)
    return wide[-1.0] - wide[3.0]


def price_gap_table(mc_prices: pd.DataFrame, payoffs: tuple[str, ...]) -> pd.DataFrame:
    """Largest |C_app - C_MC| / C_MC over leverage ratios, in percent (Table D.2).

    ``mc_prices`` has columns set, alpha, maturity, payoff, process, price,
    se_pooled.  The gap is graded against the confidence interval implied by the
    relative standard error of the Monte Carlo price at the worst leverage, taken
    for both this run and the paper's.
    """
    indexed = mc_prices.set_index(["set", "maturity", "payoff", "process", "alpha"])
    records = []
    for name, params in PARAMETER_SETS.items():
        for m, (label, tau) in enumerate(zip(config.MATURITY_LABELS, config.MATURITIES)):
            for payoff in payoffs:
                for p, process in enumerate(("L", "ND")):
                    gaps = {}
                    for alpha in config.LEVERAGES:
                        mc = indexed.price[(name, label, payoff, process, alpha)]
                        app = approximate_price(params, alpha, process, payoff, tau)
                        gaps[alpha] = 100.0 * abs(app - mc) / mc
                    worst_alpha = max(gaps, key=gaps.get)
                    worst = indexed.loc[(name, label, payoff, process, worst_alpha)]
                    relative_se = 100.0 * worst.se_pooled / worst.price
                    paper = paper_values.TABLE_D2[name][m][2 * PAYOFFS.index(payoff) + p]
                    records.append({
                        "set": name, "maturity": label, "payoff": payoff, "process": process,
                        "max_gap_pct": gaps[worst_alpha], "alpha_of_max": worst_alpha,
                        "mc_relative_se_pct": relative_se, "paper_max_gap_pct": paper,
                        "verdict": verdict(gaps[worst_alpha], paper, relative_se, relative_se,
                                           _ROUNDING_4),
                    })
    return pd.DataFrame(records)


def gap_growth(gaps: pd.DataFrame, payoff: str) -> pd.Series:
    """Ratio of the three-month to the half-month price gap for every set and process."""
    wide = gaps[gaps.payoff == payoff].pivot(
        index=["set", "process"], columns="maturity", values="max_gap_pct")
    return wide["3m"] / wide["0.5m"]


def stream_statistics(mc_prices: pd.DataFrame, mc_drags: pd.DataFrame) -> dict[str, float]:
    """Quantities of Sections 6.2 and 6.3 that depend on the Monte Carlo draw."""
    european = drag_comparison(mc_drags, EUROPEAN, european_drag_expansion)
    barrier = closer_counts(drag_comparison(mc_drags, DOWN_AND_OUT, european_drag_expansion))
    lookback = closer_counts(drag_comparison(mc_drags, LOOKBACK, lookback_drag_expansion))
    others = european[european["set"] != "3/2-II"]
    three_month = others[others.maturity == "3m"].groupby("set").app_error.max()
    record = {
        "eu_error_half_month_max_pp": others[others.maturity == "0.5m"].app_error.max(),
        "eu_error_three_month_min_pp": three_month.min(),
        "eu_error_three_month_max_pp": three_month.max(),
        "do_two_term_closer": barrier["two_term_closer"],
        "do_two_term_closer_positive": barrier["two_term_closer_positive_leverage"],
        "do_two_term_closer_inverse": barrier["two_term_closer_inverse"],
        "lb_two_term_closer": lookback["two_term_closer"],
    }
    gaps = price_gap_table(mc_prices, PAYOFFS)
    ranges = {f"eu_gap_{label}": gaps[(gaps.payoff == EUROPEAN) & (gaps.maturity == label)].max_gap_pct
              for label in config.MATURITY_LABELS}
    ranges["do_gap_3m"] = gaps[(gaps.payoff == DOWN_AND_OUT) & (gaps.maturity == "3m")].max_gap_pct
    ranges["do_gap_growth"] = gap_growth(gaps, DOWN_AND_OUT)
    for name, values in ranges.items():
        record[f"{name}_min"], record[f"{name}_max"] = values.min(), values.max()
    record["do_gap_entries_not_reproduced"] = int(
        (gaps[gaps.payoff == DOWN_AND_OUT].verdict != "reproduced").sum())
    return record


def exact_input_price(
    params: ModelParams, alpha: float, process: str, payoff: str, tau: float
) -> float:
    """B^P of eq. (6.1) with the exact Fourier forward and at-the-money implied
    volatility in place of their short-maturity approximations (Section 6.2)."""
    log_growth = fourier.log_forward(params, alpha, process, np.array([tau]))[0]
    forward = config.SPOT * np.exp(log_growth)
    price = fourier.european_prices(params, alpha, process, tau, np.array([config.STRIKE]))[0]
    vol = implied_volatility(price, forward, config.STRIKE, params.rate, tau)
    return constant_volatility_price(payoff, params.rate, log_growth / tau, vol, tau)


def exact_input_changes(payoff: str, tau: float) -> pd.DataFrame:
    """Largest relative change of the plug-in price over leverage ratios, in
    percent, when exact inputs replace the approximate ones."""
    records = []
    for name, params in PARAMETER_SETS.items():
        for process in fourier.PROCESSES:
            changes = {}
            for alpha in config.LEVERAGES:
                plugin = approximate_price(params, alpha, process, payoff, tau)
                exact = exact_input_price(params, alpha, process, payoff, tau)
                changes[alpha] = 100.0 * abs(exact - plugin) / plugin
            worst_alpha = max(changes, key=changes.get)
            records.append({"set": name, "process": process, "payoff": payoff,
                            "max_change_pct": changes[worst_alpha], "alpha_of_max": worst_alpha})
    return pd.DataFrame(records)
