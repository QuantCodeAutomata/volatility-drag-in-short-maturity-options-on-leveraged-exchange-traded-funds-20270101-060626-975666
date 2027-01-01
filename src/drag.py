"""Percentage drags and plug-in price gaps compared with Monte Carlo
(Sections 5 and 6.3, Tables D.2-D.5).
"""

from typing import Callable

import numpy as np
import pandas as pd

from src import config, paper_values
from src.approximation import PAYOFFS, approximate_price, percentage_drag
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
