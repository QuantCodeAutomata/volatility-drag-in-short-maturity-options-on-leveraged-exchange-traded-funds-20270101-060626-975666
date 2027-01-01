"""Experiment 4: European pricing accuracy of P_5^X + G^[3] against exact Fourier
prices and the O(tau^3) relative error rate of Theorem 3.7 (Table D.1).
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, fourier, paper_values
from src.approximation import EUROPEAN, approximate_price
from src.models import PARAMETER_SETS
from src.reporting import RESULTS_DIR, range_claim, save_table, verdict, verdict_counts, claim, worst

PROCESSES = fourier.PROCESSES
# Half-units of the last printed digits of Table D.1.
_ERROR_ROUNDING = 5e-5
_RATIO_ROUNDING = 5e-3
# Printed ranges of Section 6.2: maximum errors (%) per maturity and error ratios.
_ERROR_RANGES = ((0.0004, 0.0126), (0.0037, 0.1065), (0.1253, 2.6553))
_RATIO_RANGES = {"1m/0.5m": (7.58, 8.44), "3m/1m": (20.49, 33.59)}


def contract_errors(names: tuple[str, ...] = config.PARAMETER_SET_NAMES) -> pd.DataFrame:
    """Exact and approximate price of every (set, maturity, process, leverage),
    with the change of the exact price when the quadrature order is doubled."""
    records = []
    strike = np.array([config.STRIKE])
    for name in names:
        params = PARAMETER_SETS[name]
        for label, tau in zip(config.MATURITY_LABELS, config.MATURITIES):
            for process in PROCESSES:
                for alpha in config.LEVERAGES:
                    exact = fourier.european_prices(params, alpha, process, tau, strike)[0]
                    refined = fourier.european_prices(
                        params, alpha, process, tau, strike, nodes=2 * config.FOURIER_NODES)[0]
                    approximate = approximate_price(params, alpha, process, EUROPEAN, tau)
                    records.append({
                        "set": name, "maturity": label, "process": process, "alpha": alpha,
                        "fourier_price": exact, "approximate_price": approximate,
                        "relative_error_pct": 100.0 * abs(approximate - exact) / exact,
                        "quadrature_change_pct": 100.0 * abs(refined - exact) / exact,
                    })
    return pd.DataFrame(records)


def table_d1(errors: pd.DataFrame) -> pd.DataFrame:
    """Maximum relative error over leverage ratios next to the printed values."""
    maxima = errors.groupby(["set", "maturity", "process"]).relative_error_pct.max()
    records = []
    for name in errors.set.unique():
        for m, label in enumerate(config.MATURITY_LABELS):
            for p, process in enumerate(PROCESSES):
                value = maxima.loc[(name, label, process)]
                paper = paper_values.TABLE_D1[name][m][p]
                records.append({
                    "set": name, "maturity": label, "process": process,
                    "max_error_pct": value, "paper_max_error_pct": paper,
                    "verdict": verdict(value, paper, rounding=_ERROR_ROUNDING),
                })
    return pd.DataFrame(records)


def error_ratios(table: pd.DataFrame) -> pd.DataFrame:
    """Error ratios 1m/0.5m (2^3 = 8) and 3m/1m (3^3 = 27) next to Table D.1."""
    values = table.set_index(["set", "process", "maturity"]).max_error_pct
    records = []
    for name in table.set.unique():
        for process_index, process in enumerate(PROCESSES):
            for r, (label, low, high) in enumerate((("1m/0.5m", "0.5m", "1m"), ("3m/1m", "1m", "3m"))):
                ratio = values.loc[(name, process, high)] / values.loc[(name, process, low)]
                paper = paper_values.TABLE_D1_RATIOS[name][r][process_index]
                records.append({
                    "set": name, "process": process, "ratio": label,
                    "value": ratio, "paper_value": paper,
                    "verdict": verdict(ratio, paper, rounding=_RATIO_ROUNDING),
                })
    return pd.DataFrame(records)


def claims_table(table: pd.DataFrame, ratios: pd.DataFrame) -> list[dict]:
    """Section 6.2 statements next to the replication."""
    claims = []
    for label, bounds in zip(config.MATURITY_LABELS, _ERROR_RANGES):
        values = table[table.maturity == label].max_error_pct
        claims.append(range_claim(f"Maximum relative price error at {label} (%)", values, *bounds))
    for label, bounds in _RATIO_RANGES.items():
        values = ratios[ratios.ratio == label].value
        claims.append(range_claim(f"Error ratios {label}", values, *bounds, digits=2))
    for title, frame in (("Table D.1 maximum errors", table), ("Table D.1 error ratios", ratios)):
        counts = verdict_counts(frame.verdict)
        claims.append(claim(
            f"{title}, entry by entry", f"{len(frame)} entries",
            ", ".join(f"{count} {name}" for name, count in counts.items()), worst(frame.verdict)))
    return claims


def plot_errors(table: pd.DataFrame) -> None:
    """Log-log plot of the maximum errors against maturity with a tau^3 guide."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    taus = np.array(config.MATURITIES)
    for axis, process, title in zip(axes, PROCESSES, ("LETF", "no-drag benchmark")):
        for name, group in table[table.process == process].groupby("set", sort=False):
            axis.loglog(taus, group.max_error_pct, marker="o", label=name)
        axis.loglog(taus, 1e-3 * (taus / taus[0]) ** 3, "k--", label=r"slope $\tau^3$")
        axis.set_title(title)
        axis.set_xlabel(r"maturity $\tau$ (years)")
    axes[0].set_ylabel("maximum relative price error (%)")
    axes[0].legend(fontsize=8)
    figure.suptitle(r"European prices: $P_5^X + G^{[3]}$ against exact Fourier values")
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "exp4_error_rate.png", dpi=150)
    plt.close(figure)


def main() -> None:
    """Compute Table D.1 and save it with the comparison."""
    errors = save_table(contract_errors(), "exp4_contract_errors")
    table = save_table(table_d1(errors), "exp4_table_d1")
    ratios = save_table(error_ratios(table), "exp4_error_ratios")
    print(save_table(claims_table(table, ratios), "exp4_claims").to_string(index=False))
    plot_errors(table)
    print(f"largest quadrature change {errors.quadrature_change_pct.max():.2e} %")


if __name__ == "__main__":
    main()
