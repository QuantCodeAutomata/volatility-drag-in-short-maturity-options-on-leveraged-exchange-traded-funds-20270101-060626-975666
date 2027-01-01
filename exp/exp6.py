"""Experiment 6: percentage volatility drag of European and down-and-out calls
(Sections 5 and 6.3, Tables D.2-D.4).

Monte Carlo drags and prices are those saved by ``python -m exp.exp3``; the
half-month price gaps are also simulated with one stream for all parameter sets.
"""

from dataclasses import replace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, drag, fourier, montecarlo
from src.approximation import (DOWN_AND_OUT, EUROPEAN, PAYOFFS, european_drag_expansion,
                               european_ordering_term, percentage_drag)
from src.models import PARAMETER_SETS, ModelParams
from src.reporting import (RESULTS_DIR, claim, load_table, range_claim, save_table, verdict,
                           verdict_counts, worst)

PAYOFF_NAMES = {EUROPEAN: "European", DOWN_AND_OUT: "down-and-out"}
# Half-units of the last printed digits.
_ROUNDING = {1: 5e-2, 2: 5e-3, 3: 5e-4, 4: 5e-5}


def fourier_drag(params: ModelParams, alpha: float, tau: float) -> float:
    """Exact European percentage drag from Fourier prices of L and L~."""
    strike = np.array([config.STRIKE])
    letf, benchmark = (fourier.european_prices(params, alpha, process, tau, strike)[0]
                       for process in fourier.PROCESSES)
    return percentage_drag(letf, benchmark)


def ordering_check(comparisons: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """D(-1) - D(3): Monte Carlo of both payoffs, order-tau term of eq. (5.6) and
    the exact Fourier value of the European drag."""
    wide = {payoff: frame.set_index(["set", "maturity", "alpha"]).mc_drag
            for payoff, frame in comparisons.items()}
    records = []
    for name, params in PARAMETER_SETS.items():
        for label, tau in zip(config.MATURITY_LABELS, config.MATURITIES):
            row = {"set": name, "maturity": label}
            for payoff, values in wide.items():
                row[f"mc_difference_{payoff}"] = (
                    values.loc[(name, label, -1.0)] - values.loc[(name, label, 3.0)])
            row["order_tau_term"] = european_ordering_term(params, tau)
            row["fourier_difference"] = (
                fourier_drag(params, -1.0, tau) - fourier_drag(params, 3.0, tau))
            records.append(row)
    return pd.DataFrame(records)


def correlation_reversal() -> pd.DataFrame:
    """H-I at one month with rho = -0.70 and rho = -0.10: order-tau term of
    eq. (5.6) next to the exact Fourier difference D(-1) - D(3)."""
    tau = config.MATURITIES[config.MATURITY_LABELS.index("1m")]
    records = []
    for rho in (PARAMETER_SETS["H-I"].rho, config.REVERSAL_RHO):
        params = replace(PARAMETER_SETS["H-I"], rho=rho)
        records.append({
            "rho": rho, "order_tau_term": european_ordering_term(params, tau),
            "fourier_difference": fourier_drag(params, -1.0, tau) - fourier_drag(params, 3.0, tau),
        })
    return pd.DataFrame(records)


def knockout_gap(comparisons: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Largest |D^DO - D^Eu| of the Monte Carlo drags per maturity (Corollary 5.4)."""
    index = ["set", "maturity", "alpha"]
    gap = (comparisons[DOWN_AND_OUT].set_index(index).mc_drag
           - comparisons[EUROPEAN].set_index(index).mc_drag).abs()
    return gap.groupby("maturity", sort=False).max().rename("max_abs_gap_pp").reset_index()


def error_summary(comparisons: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Largest plug-in and two-term errors and the number of cases in which the
    two-term expansion is closer, against this run's Monte Carlo drags and against
    the paper's printed Monte Carlo and plug-in values."""
    records = []
    for payoff, comparison in comparisons.items():
        for source, frame in (("this run", comparison),
                              ("printed", drag.with_printed_values(comparison))):
            for label in config.MATURITY_LABELS:
                selected = frame[frame.maturity == label]
                records.append({
                    "payoff": payoff, "monte_carlo": source, "maturity": label,
                    "max_app_error_pp": selected.app_error.max(),
                    "max_two_term_error_pp": selected.two_term_error.max(),
                    **drag.closer_counts(selected),
                })
    return pd.DataFrame(records)


def with_exact_drags(comparison: pd.DataFrame) -> pd.DataFrame:
    """The European comparison with the plug-in error measured against the exact
    Fourier drags, which carry no sampling noise."""
    taus = dict(zip(config.MATURITY_LABELS, config.MATURITIES))
    errors = [abs(row.app_drag_unrounded
                  - fourier_drag(PARAMETER_SETS[row.set], row.alpha, taus[row.maturity]))
              for row in comparison.itertuples()]
    return comparison.assign(app_error=errors)


def error_by_set(comparisons: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Largest plug-in drag error of every set and maturity, against this run's
    Monte Carlo drags, the paper's printed values and, for the European payoff,
    the exact Fourier drags."""
    frames = []
    for payoff, comparison in comparisons.items():
        sources = [("this run", comparison), ("printed", drag.with_printed_values(comparison))]
        if payoff == EUROPEAN:
            sources.append(("exact Fourier", with_exact_drags(comparison)))
        for source, frame in sources:
            maxima = frame.groupby(["set", "maturity"], sort=False).app_error.max()
            frames.append(maxima.rename("max_app_error_pp").reset_index()
                          .assign(payoff=payoff, reference=source))
    columns = ["payoff", "reference", "set", "maturity", "max_app_error_pp"]
    return pd.concat(frames, ignore_index=True)[columns]


def _value_claim(name: str, value: float, paper: float, digits: int = 4) -> dict:
    return claim(name, f"{paper:.{digits}f}", f"{value:.{digits}f}",
                 verdict(value, paper, rounding=_ROUNDING[digits]))


def _count_claim(name: str, count: int, paper: int, total: int) -> dict:
    return claim(name, f"{paper} of {total}", f"{count} of {total}", count == paper)


def _error_claims(comparisons: dict[str, pd.DataFrame], summary: pd.DataFrame) -> list[dict]:
    """Section 6.3 statements on approximation errors."""
    european, barrier = comparisons[EUROPEAN], comparisons[DOWN_AND_OUT]
    three = european[european.maturity == "3m"]
    maxima = three.groupby("set").app_error.max()
    claims = [
        range_claim("European 3m maximum plug-in drag error, sets other than 3/2-II (pp)",
                    maxima.drop("3/2-II"), 0.1092, 0.6726),
        _value_claim("European 3m maximum plug-in drag error, 3/2-II (pp)",
                     maxima["3/2-II"], 3.4074),
    ]
    half = european[european.maturity == "0.5m"]
    for label, mask, bound in (("sets other than 3/2-II", half.set != "3/2-II", 0.013),
                               ("3/2-II", half.set == "3/2-II", 0.024)):
        value = half[mask].app_error.max()
        claims.append(claim(
            f"European half-month plug-in drag error, {label} (pp)", f"at most {bound:.3f}",
            f"{value:.4f}", bool(value <= bound + _ROUNDING[3])))
    claims.append(range_claim(
        "Down-and-out 3m maximum plug-in drag error per set (pp)",
        barrier[barrier.maturity == "3m"].groupby("set").app_error.max(), 1.4430, 4.6403))

    rows = summary[(summary.payoff == DOWN_AND_OUT)
                   & (summary.monte_carlo == "this run")].set_index("maturity")
    claims += [
        _count_claim("Down-and-out cases with the two-term expansion (5.5) closer",
                     int(rows.two_term_closer.sum()), 42, 72),
        _count_claim("... positive leverage", int(rows.two_term_closer_positive_leverage.sum()),
                     35, 36),
        _count_claim("... inverse leverage", int(rows.two_term_closer_inverse.sum()), 7, 36),
    ]
    for label, two_term, plugin in zip(
            config.MATURITY_LABELS, (0.36, 1.35, 5.62), (0.45, 1.33, 4.64)):
        claims.append(_value_claim(f"Down-and-out {label} maximum error of (5.5) (pp)",
                                   rows.max_two_term_error_pp[label], two_term, 2))
        claims.append(_value_claim(f"Down-and-out {label} maximum plug-in error (pp)",
                                   rows.max_app_error_pp[label], plugin, 2))
    return claims


def _ordering_claims(
    comparisons: dict[str, pd.DataFrame], ordering: pd.DataFrame, reversal: pd.DataFrame,
) -> list[dict]:
    """Section 5.3 and 6.3 statements on the ordering of leverage ratios."""
    claims = []
    for payoff, name in PAYOFF_NAMES.items():
        values = ordering[f"mc_difference_{payoff}"]
        claims.append(_count_claim(f"Entries with D(-1) > D(3), {name}, Monte Carlo",
                                   int((values > 0).sum()), len(values), len(values)))
    barrier = comparisons[DOWN_AND_OUT].set_index(["set", "maturity", "alpha"]).mc_drag
    for name, inverse, leveraged in (("SS-I", 14.0406, 11.7531), ("H-I", 13.4873, 11.2035),
                                     ("3/2-I", 13.2235, 11.5416)):
        claims.append(_value_claim(f"{name} 3m down-and-out drag, alpha = -1 (%)",
                                   barrier[(name, "3m", -1.0)], inverse))
        claims.append(_value_claim(f"{name} 3m down-and-out drag, alpha = 3 (%)",
                                   barrier[(name, "3m", 3.0)], leveraged))

    for payoff, name in PAYOFF_NAMES.items():
        frame = comparisons[payoff]
        largest = frame.loc[frame.groupby(["set", "maturity"]).mc_drag.idxmax()].alpha
        claims.append(_count_claim(f"Entries in which alpha = -2 has the largest drag, {name}",
                                   int((largest == -2.0).sum()), len(largest), len(largest)))
    european = comparisons[EUROPEAN]
    for label, bounds in (("0.5m", (7.90, 11.39)), ("3m", (20.12, 30.73))):
        values = european[(european.maturity == label) & (european.alpha == -2.0)].mc_drag
        claims.append(range_claim(f"European {label} drag at alpha = -2 (%)", values,
                                  *bounds, digits=2))

    month = ordering[ordering.maturity == "1m"]
    claims.append(range_claim("Order-tau term of (5.6) at one month (pp)",
                              month.order_tau_term, 0.54, 1.47, digits=2))
    claims.append(range_claim("Exact Fourier D(-1) - D(3) at one month (pp)",
                              month.fourier_difference, 0.61, 1.51, digits=2))
    reversed_row = reversal.iloc[1]
    claims.append(_value_claim("H-I, rho = -0.10, order-tau term at one month (pp)",
                               reversed_row.order_tau_term, -0.2301))
    claims.append(_value_claim("H-I, rho = -0.10, exact Fourier difference at one month (pp)",
                               reversed_row.fourier_difference, -0.2279))
    return claims


def _price_gap_claims(gaps: pd.DataFrame, changes: pd.DataFrame) -> list[dict]:
    """Section 6.2 statements on the price gaps of Table D.2."""
    european = gaps[gaps.payoff == EUROPEAN]
    claims = [
        range_claim(f"Table D.2 European price gaps at {label} (%)",
                    european[european.maturity == label].max_gap_pct, *bounds)
        for label, bounds in zip(config.MATURITY_LABELS, (
            (0.2582, 0.3177), (0.2329, 0.4316), (0.2357, 2.4090)))
    ]
    barrier = gaps[(gaps.payoff == DOWN_AND_OUT) & (gaps.maturity == "3m")].max_gap_pct
    claims.append(range_claim("Table D.2 three-month down-and-out price gaps (%)",
                              barrier, 2.7225, 10.1835))
    claims.append(range_claim("Down-and-out gap growth from half a month to three months",
                              drag.gap_growth(gaps, DOWN_AND_OUT), 1.75, 5.13, digits=2))
    largest = changes.max_change_pct.max()
    claims.append(claim(
        "Largest change of three-month down-and-out plug-in prices with exact inputs (%)",
        "at most 2.5", f"{largest:.2f}", bool(largest <= 2.5 + _ROUNDING[1])))
    return claims


def table_claims(comparisons: dict[str, pd.DataFrame], gaps: pd.DataFrame) -> list[dict]:
    """Entry-by-entry verdicts of Tables D.2 (European, down-and-out), D.3 and D.4."""
    claims = []
    frames = [("Table D.3 Monte Carlo drags", comparisons[EUROPEAN].mc_verdict),
              ("Table D.3 plug-in drags", comparisons[EUROPEAN].app_verdict),
              ("Table D.4 Monte Carlo drags", comparisons[DOWN_AND_OUT].mc_verdict),
              ("Table D.4 plug-in drags", comparisons[DOWN_AND_OUT].app_verdict)]
    frames += [(f"Table D.2 {PAYOFF_NAMES[payoff]} price gaps", gaps[gaps.payoff == payoff].verdict)
               for payoff in PAYOFF_NAMES]
    for title, verdicts in frames:
        counts = verdict_counts(verdicts)
        claims.append(claim(
            f"{title}, entry by entry", f"{len(verdicts)} entries",
            ", ".join(f"{count} {name}" for name, count in counts.items()), worst(verdicts)))
    return claims


def plot_drags(comparisons: dict[str, pd.DataFrame]) -> None:
    """Approximation and two-term drags against Monte Carlo."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 5))
    for axis, (payoff, frame) in zip(axes, comparisons.items()):
        axis.scatter(frame.mc_drag, frame.app_drag_unrounded, s=16, label="plug-in (6.1)")
        axis.scatter(frame.mc_drag, frame.two_term_drag, s=16, marker="x",
                     label="two-term (5.5)")
        limit = [0.0, 1.05 * frame[["mc_drag", "two_term_drag", "app_drag_unrounded"]].max().max()]
        axis.plot(limit, limit, "k:", linewidth=1)
        axis.set_title(f"{PAYOFF_NAMES[payoff]} calls")
        axis.set_xlabel("Monte Carlo drag (%)")
        axis.set_ylabel("approximate drag (%)")
        axis.legend()
    figure.suptitle("Percentage volatility drag over six sets, four leverages, three maturities")
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "exp6_drag_accuracy.png", dpi=150)
    plt.close(figure)


def largest_gap(params: ModelParams, prices: np.ndarray, payoff: str, process: str,
                tau: float) -> float:
    """Table D.2 entry: largest relative price gap over the leverage ratios (%),
    from Monte Carlo prices of shape (leverages, payoffs, processes)."""
    column = prices[:, PAYOFFS.index(payoff), fourier.PROCESSES.index(process)]
    return max(
        100.0 * abs(drag.approximate_price(params, alpha, process, payoff, tau) / price - 1.0)
        for alpha, price in zip(config.LEVERAGES, column))


def stream_gap_spread(
    gaps: pd.DataFrame,
    tags: tuple[int, ...] = config.MC_STREAM_TAGS,
    n_paths: int = config.MC_PATHS,
) -> pd.DataFrame:
    """Range over further random streams of each down-and-out entry of Table D.2
    that differs from the paper in the main run."""
    missed = gaps[(gaps.payoff == DOWN_AND_OUT) & (gaps.verdict != "reproduced")]
    taus = dict(zip(config.MATURITY_LABELS, config.MATURITIES))
    rows = []
    for name, entries in missed.groupby("set", sort=False):
        params = PARAMETER_SETS[name]
        prices = []
        for tag in tags:
            moments = montecarlo.simulate_moments(
                params, config.LEVERAGES, config.MC_DT, config.MATURITIES, n_paths,
                config.MC_BATCHES, montecarlo.seed_key(tag, params))
            prices.append(montecarlo.price_estimates(moments)["price"])
        for entry in entries.itertuples():
            t = config.MATURITY_LABELS.index(entry.maturity)
            values = [entry.max_gap_pct] + [
                largest_gap(params, stream[t], entry.payoff, entry.process, taus[entry.maturity])
                for stream in prices]
            rows.append({
                "set": name, "maturity": entry.maturity, "process": entry.process,
                "streams": len(values), "main_gap_pct": entry.max_gap_pct,
                "smallest_gap_pct": min(values), "mean_gap_pct": np.mean(values),
                "largest_gap_pct": max(values), "standard_deviation": np.std(values, ddof=1),
                "paper_gap_pct": entry.paper_max_gap_pct})
    return pd.DataFrame(rows)


def gap_growth_spread(
    name: str,
    tags: tuple[int, ...] = config.MC_GROWTH_STREAM_TAGS,
    n_paths: int = config.MC_PATHS,
) -> pd.DataFrame:
    """Down-and-out gap growth from half a month to three months of one parameter
    set over independent random streams."""
    params = PARAMETER_SETS[name]
    taus = (config.MATURITIES[0], config.MATURITIES[-1])
    rows = []
    for tag in tags:
        moments = montecarlo.simulate_moments(
            params, config.LEVERAGES, config.MC_DT, taus, n_paths, config.MC_BATCHES,
            montecarlo.seed_key(tag, params))
        prices = montecarlo.price_estimates(moments)["price"]
        for process in fourier.PROCESSES:
            short, long = (largest_gap(params, prices[t], DOWN_AND_OUT, process, tau)
                           for t, tau in enumerate(taus))
            rows.append({"set": name, "stream": tag, "process": process,
                         "half_month_gap_pct": short, "three_month_gap_pct": long,
                         "growth": long / short})
    return pd.DataFrame(rows)


def shared_stream_gaps(
    names: tuple[str, ...] = config.PARAMETER_SET_NAMES,
    tags: tuple[int, ...] = config.MC_STREAM_TAGS,
    n_paths: int = config.MC_PATHS,
) -> pd.DataFrame:
    """Range over sets and processes of the half-month European price gaps of
    Table D.2 when every parameter set uses the same random stream."""
    tau = config.MATURITIES[0]
    rows = []
    for tag in tags:
        key = montecarlo.seed_key(tag, PARAMETER_SETS[config.PARAMETER_SET_NAMES[0]])
        gaps = []
        for name in names:
            params = PARAMETER_SETS[name]
            moments = montecarlo.simulate_moments(
                params, config.LEVERAGES, config.MC_DT, (tau,), n_paths, config.MC_BATCHES, key)
            prices = montecarlo.price_estimates(moments)["price"][0]
            gaps += [largest_gap(params, prices, EUROPEAN, process, tau)
                     for process in fourier.PROCESSES]
        rows.append({"stream": tag, "smallest_gap_pct": min(gaps), "largest_gap_pct": max(gaps),
                     "paper_smallest_gap_pct": 0.2582, "paper_largest_gap_pct": 0.3177})
    return pd.DataFrame(rows)


def main() -> None:
    """Build the drag comparisons of both payoffs and save them with the claims."""
    mc_drags, mc_prices = load_table("exp3_mc_drags"), load_table("exp3_mc_prices")
    comparisons = {
        payoff: drag.drag_comparison(mc_drags, payoff, european_drag_expansion)
        for payoff in PAYOFF_NAMES}
    save_table(comparisons[EUROPEAN], "exp6_drag_european")
    save_table(comparisons[DOWN_AND_OUT], "exp6_drag_down_and_out")
    gaps = save_table(drag.price_gap_table(mc_prices, tuple(PAYOFF_NAMES)), "exp6_price_gaps")
    ordering = save_table(ordering_check(comparisons), "exp6_ordering")
    reversal = save_table(correlation_reversal(), "exp6_correlation_reversal")
    summary = save_table(error_summary(comparisons), "exp6_error_summary")
    save_table(error_by_set(comparisons), "exp6_error_by_set")
    print(save_table(knockout_gap(comparisons), "exp6_knockout_gap").to_string(index=False))
    changes = save_table(drag.exact_input_changes(DOWN_AND_OUT, config.MATURITIES[-1]),
                         "exp6_exact_input_changes")
    claims = (_error_claims(comparisons, summary)
              + _ordering_claims(comparisons, ordering, reversal)
              + _price_gap_claims(gaps, changes)
              + table_claims(comparisons, gaps))
    print(save_table(claims, "exp6_claims").to_string(index=False))
    plot_drags(comparisons)
    print(save_table(shared_stream_gaps(), "exp6_shared_stream").to_string(index=False))
    print(save_table(stream_gap_spread(gaps), "exp6_stream_gap_spread").to_string(index=False))
    slowest = drag.gap_growth(gaps, DOWN_AND_OUT).idxmin()[0]
    print(save_table(gap_growth_spread(slowest), "exp6_gap_growth_spread").to_string(index=False))


if __name__ == "__main__":
    main()
