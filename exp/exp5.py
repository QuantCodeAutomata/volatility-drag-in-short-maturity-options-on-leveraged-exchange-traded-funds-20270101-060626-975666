"""Experiment 5: leverage scaling of the zero-maturity implied volatility smile
and the first-order maturity correction (Theorem 4.1, Corollary 4.2).
"""

import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, scaling
from src.models import HESTON, PARAMETER_SETS, STEIN_STEIN, THREE_HALVES
from src.reporting import RESULTS_DIR, claim, save_table

# Largest spatial-coefficient scaling defect counted as exact (relative).
_EXACT_TOLERANCE = 1e-12
# Largest |q_alpha - |alpha| q_1(x / alpha)| of the eikonal solutions counted as equal.
_SOLVER_TOLERANCE = 1e-8


def coefficient_scaling_table() -> pd.DataFrame:
    """Both sides of eq. (4.2) for every set, leverage and derivative order."""
    records = []
    for name, params in PARAMETER_SETS.items():
        unit = scaling.spatial_coefficients(params, 1.0, params.v0)
        for alpha in config.DRAG_LEVERAGES:
            scaled = scaling.spatial_coefficients(params, alpha, params.v0)
            for n in scaling.SPATIAL_ORDERS:
                predicted = abs(alpha) * alpha**-n * unit[n]
                records.append({
                    "set": name, "alpha": alpha, "order": n, "coefficient": scaled[n],
                    "scaled_leverage_one": predicted,
                    "relative_defect": abs(scaled[n] - predicted) / max(abs(predicted), 1.0)})
    return pd.DataFrame(records)


def eikonal_table() -> pd.DataFrame:
    """Limiting smiles solved from eq. (A.5): q_alpha against |alpha| q_1(x/alpha),
    the Taylor polynomial of the closed-form coefficients and eq. (3.19)."""
    records = []
    for name, params in PARAMETER_SETS.items():
        for multiple in config.EIKONAL_FACTOR_MULTIPLES:
            v = multiple * params.v0
            for alpha in config.DRAG_LEVERAGES:
                for x in config.EIKONAL_MONEYNESS:
                    q = scaling.eikonal_smile(params, alpha, x, v)
                    scaled = abs(alpha) * scaling.eikonal_smile(params, 1.0, x / alpha, v)
                    records.append({
                        "set": name, "v_over_v0": multiple, "alpha": alpha, "x": x,
                        "q_alpha": q, "scaled_q_one": scaled, "scaling_defect": q - scaled,
                        "taylor_defect": q - scaling.taylor_smile(params, alpha, x, v),
                        "equation_residual": scaling.reduced_equation_residual(params, alpha, x, v)})
        print(f"eikonal {name} done", flush=True)
    return pd.DataFrame(records)


def residual_table() -> pd.DataFrame:
    """Finite-maturity residuals of eq. (4.3) from exact Fourier prices."""
    records = []
    for name, params in PARAMETER_SETS.items():
        start = time.time()
        for tau in config.SCALING_MATURITIES:
            residuals = scaling.scaling_residuals(
                params, config.DRAG_LEVERAGES, tau, config.SCALING_MONEYNESS_UNITS)
            for alpha, values in residuals.items():
                predicted = scaling.correction_slope(params, alpha)
                for k, unit in enumerate(config.SCALING_MONEYNESS_UNITS):
                    records.append({
                        "set": name, "alpha": alpha, "tau_years": tau, "moneyness_unit": unit,
                        "letf_iv": values["letf_iv"][k], "residual": values["scaled"][k],
                        "residual_over_tau": values["scaled"][k] / tau,
                        "predicted_over_tau": predicted,
                        "remainder": values["scaled"][k] - predicted * tau,
                        "shifted_residual": values["shifted"][k]})
        print(f"residuals {name}: {time.time() - start:.0f} s", flush=True)
    return pd.DataFrame(records)


def _order(taus: np.ndarray, errors: np.ndarray) -> float:
    """Least-squares slope of log error against log maturity."""
    return float(np.polyfit(np.log(taus), np.log(errors), 1)[0])


def convergence_table(residuals: pd.DataFrame) -> pd.DataFrame:
    """Per set and leverage: regression of R / tau on the predicted constant, its
    relative error and the observed orders of the remainders."""
    records = []
    for (name, alpha), rows in residuals.groupby(["set", "alpha"], sort=False):
        by_tau = rows.groupby("tau_years")
        largest = by_tau[["remainder", "shifted_residual"]].agg(lambda s: s.abs().max())
        shortest = rows[rows.tau_years == rows.tau_years.min()]
        predicted = shortest.predicted_over_tau.iloc[0]
        records.append({
            "set": name, "alpha": alpha, "predicted_over_tau": predicted,
            "mean_r_over_tau_shortest": shortest.residual_over_tau.mean(),
            "max_relative_error_shortest":
                (shortest.residual_over_tau / predicted - 1.0).abs().max(),
            "remainder_order": _order(largest.index.to_numpy(), largest.remainder.to_numpy()),
            "shifted_order": _order(largest.index.to_numpy(), largest.shifted_residual.to_numpy()),
        })
    return pd.DataFrame(records)


def regression_table(residuals: pd.DataFrame) -> pd.DataFrame:
    """Per maturity: slope of R / tau on the predicted constant over all sets,
    leverages and moneyness points, and the share of residuals with the predicted sign."""
    records = []
    for tau, rows in residuals.groupby("tau_years"):
        x, y = rows.predicted_over_tau, rows.residual_over_tau
        leveraged, inverse = rows[rows.alpha > 1], rows[rows.alpha < 0]
        records.append({
            "tau_years": tau,
            "regression_slope": float(x @ y / (x @ x)),
            "max_abs_deviation": float((y - x).abs().max()),
            "share_negative_leveraged": float((leveraged.residual < 0).mean()),
            "share_positive_inverse": float((inverse.residual > 0).mean()),
            "max_abs_shifted_residual": float(rows.shifted_residual.abs().max())})
    return pd.DataFrame(records)


def claims_table(
    coefficients: pd.DataFrame, symbolic_zero: int, symbolic_total: int, eikonal: pd.DataFrame,
    convergence: pd.DataFrame, regression: pd.DataFrame,
) -> list[dict]:
    """The statements of Section 4 next to the replication."""
    defect = coefficients.relative_defect.max()
    gap = eikonal.scaling_defect.abs().max()
    shortest = regression.iloc[0]
    return [
        claim("Symbolic identity (4.2), n = 0..5, three models, both signs of alpha",
              "exact", f"{symbolic_zero} of {symbolic_total} residuals simplify to zero",
              symbolic_zero == symbolic_total),
        claim("Largest relative defect of (4.2) over the Table 1 sets", "0", f"{defect:.1e}",
              bool(defect < _EXACT_TOLERANCE)),
        claim("Largest |q_alpha(x) - |alpha| q_1(x/alpha)| from eq. (A.5), Theorem 4.1", "0",
              f"{gap:.1e}", bool(gap < _SOLVER_TOLERANCE)),
        claim("Largest |R/tau / predicted - 1| at the shortest maturity, eq. (4.3)",
              "tends to 0", f"{convergence.max_relative_error_shortest.max():.4f}",
              bool(convergence.max_relative_error_shortest.max() < 0.1)),
        claim("Regression slope of R/tau on the predicted constant at the shortest maturity",
              "1", f"{shortest.regression_slope:.4f}",
              bool(abs(shortest.regression_slope - 1.0) < 0.1)),
        claim("Order of R - predicted tau in eq. (4.3)", "1.5 or higher",
              f"{convergence.remainder_order.min():.2f} to {convergence.remainder_order.max():.2f}",
              bool(convergence.remainder_order.min() > 1.4)),
        claim("Residual negative for alpha > 1 at the shortest maturity", "all",
              f"{shortest.share_negative_leveraged:.0%}",
              bool(shortest.share_negative_leveraged == 1.0)),
        claim("Residual positive for alpha < 0 at the shortest maturity", "all",
              f"{shortest.share_positive_inverse:.0%}",
              bool(shortest.share_positive_inverse == 1.0)),
        claim("Order of the log-moneyness-shift residual", "1.5 or higher",
              f"{convergence.shifted_order.min():.2f} to {convergence.shifted_order.max():.2f}",
              bool(convergence.shifted_order.min() > 1.4)),
    ]


def plot_residuals(residuals: pd.DataFrame) -> None:
    """R / tau at x = 0 against maturity with the constants of eq. (4.3)."""
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    atm = residuals[residuals.moneyness_unit == 0.0]
    for axis, name in zip(axes, config.SET_I_NAMES):
        for alpha, rows in atm[atm["set"] == name].groupby("alpha", sort=False):
            line, = axis.plot(rows.tau_years, rows.residual_over_tau, marker="o",
                              label=f"$\\alpha = {alpha:g}$")
            axis.axhline(rows.predicted_over_tau.iloc[0], color=line.get_color(),
                         linestyle="--", linewidth=0.8)
        axis.set_xscale("log")
        axis.set_title(f"{name}: $x = 0$ (dashed: eq. (4.3))")
        axis.set_xlabel("maturity (years)")
        axis.set_ylabel(r"$R(\tau, 0) / \tau$")
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "exp5_scaling_residuals.png", dpi=150)
    plt.close(figure)


def main() -> None:
    """Run the three checks of Section 4 and save the tables."""
    residuals = [r for model in (STEIN_STEIN, HESTON, THREE_HALVES)
                 for r in scaling.symbolic_scaling_residuals(model)]
    coefficients = save_table(coefficient_scaling_table(), "exp5_coefficient_scaling")
    eikonal = save_table(eikonal_table(), "exp5_eikonal")
    finite = save_table(residual_table(), "exp5_residuals")
    convergence = save_table(convergence_table(finite), "exp5_convergence")
    regression = save_table(regression_table(finite), "exp5_regression")
    claims = claims_table(coefficients, sum(r == 0 for r in residuals), len(residuals), eikonal,
                          convergence, regression)
    print(save_table(claims, "exp5_claims").to_string(index=False))
    plot_residuals(finite)


if __name__ == "__main__":
    main()
