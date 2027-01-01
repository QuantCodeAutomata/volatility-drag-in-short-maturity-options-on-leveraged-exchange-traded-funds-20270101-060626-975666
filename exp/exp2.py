"""Experiment 2: exact no-drag forward multipliers (Appendix B), the third-order
approximation of Proposition 3.6 and the admissibility Table D.7.
"""

import time
from math import inf

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, multiplier, paper_values
from src.models import HESTON, PARAMETER_SETS, ModelParams, carry_coefficient
from src.reporting import RESULTS_DIR, claim, save_table, verdict, worst

matplotlib.use("Agg")


def admissibility_table() -> pd.DataFrame:
    """Table D.7: k_tilde, discriminants and explosion times of the squared multiplier."""
    records = []
    for name, params in PARAMETER_SETS.items():
        for alpha, printed in zip(paper_values.D7_ORDER, paper_values.TABLE_D7[name]):
            k = multiplier.k_tilde(params, alpha)
            delta = multiplier.discriminant(params, alpha)
            delta2 = multiplier.discriminant(params, 2 * alpha)
            t_star = multiplier.explosion_time(params, 2 * alpha)
            paper_k, paper_delta, paper_delta2, paper_t = printed
            paper_t = inf if paper_t is None else paper_t
            status = [verdict(k, paper_k, rounding=5e-5), verdict(delta, paper_delta, rounding=5e-5),
                      verdict(delta2, paper_delta2, rounding=5e-5)]
            exact = (np.isclose(k, paper_k, rtol=0, atol=5e-5)
                     and np.isclose(delta, paper_delta, rtol=0, atol=5e-5)
                     and np.isclose(delta2, paper_delta2, rtol=0, atol=5e-5)
                     and (t_star == paper_t or abs(t_star - paper_t) <= 5e-3))
            status.append(verdict(t_star, paper_t, rounding=5e-3) if np.isfinite(paper_t)
                          else ("reproduced" if t_star == paper_t else "not reproduced"))
            records.append({
                "set": name, "alpha": alpha, "c_alpha": carry_coefficient(alpha),
                "k_tilde": k, "delta_alpha": delta, "delta_2alpha": delta2,
                "t_star_2alpha": t_star, "paper_k_tilde": paper_k, "paper_delta_alpha": paper_delta,
                "paper_delta_2alpha": paper_delta2, "paper_t_star_2alpha": paper_t,
                "matches_to_printed_digits": bool(exact), "verdict": worst(status),
            })
    return pd.DataFrame(records)


def approximation_table() -> pd.DataFrame:
    """Exact multiplier, G^[3] and the bound M0 tau^4 / 24 of Proposition 3.6,
    with M0 the largest fourth maturity derivative over [0, tau_max]."""
    taus = np.array(config.ERROR_TAUS)
    records = []
    for name, params in PARAMETER_SETS.items():
        for factor in config.ERROR_STATE_MULTIPLES:
            v = factor * params.v0
            for alpha in config.DRAG_LEVERAGES:
                exact = multiplier.exact_log_multiplier(params, alpha, taus, v)
                approx = multiplier.approximate_log_multiplier(params, alpha, taus, v)
                grid = np.linspace(config.DERIVATIVE_FIRST_TAU, taus.max(), config.DERIVATIVE_POINTS)
                bound = np.abs(multiplier.multiplier_derivative(params, alpha, grid, 4, v)).max()
                error = np.abs(exact - approx)
                for tau, g, g3, err in zip(taus, exact, approx, error):
                    records.append({
                        "set": name, "v_over_v0": factor, "alpha": alpha, "tau": tau,
                        "multiplier": np.exp(g), "log_multiplier": g, "third_order": g3,
                        "abs_error": err, "bound": bound * tau**4 / 24,
                    })
    return pd.DataFrame(records)


def error_orders(errors: pd.DataFrame) -> pd.DataFrame:
    """Observed order log(e(tau1)/e(tau2)) / log(tau1/tau2) between the two smallest maturities."""
    records = []
    for key, group in errors.groupby(["set", "v_over_v0", "alpha"], sort=False):
        group = group.sort_values("tau")
        (t1, e1), (t2, e2) = group[["tau", "abs_error"]].to_numpy()[:2]
        records.append({"set": key[0], "v_over_v0": key[1], "alpha": key[2],
                        "observed_order": np.log(e2 / e1) / np.log(t2 / t1),
                        "bound_holds": bool((group.abs_error <= group.bound * (1 + 1e-6)).all())})
    return pd.DataFrame(records)


def validation_table() -> pd.DataFrame:
    """Internal checks: forward-equation residual and H(0) = 1 for every set and leverage."""
    records = []
    for name, params in PARAMETER_SETS.items():
        for alpha in config.LEVERAGES:
            residuals = [abs(multiplier.pde_residual(params, alpha, tau, params.v0))
                         for tau in config.MATURITIES]
            records.append({
                "set": name, "alpha": alpha, "max_pde_residual": max(residuals),
                "log_multiplier_at_small_tau": float(multiplier.exact_log_multiplier(
                    params, alpha, np.array([config.ZERO_MATURITY_PROBE]))[0]),
                "heston_closed_form_gap": _heston_gap(params, alpha),
            })
    return pd.DataFrame(records)


def _heston_gap(params: ModelParams, alpha: float) -> float:
    """Largest difference between the closed form of Proposition B.5 and the
    integration of system (B.4); NaN for other models."""
    if params.model != HESTON:
        return np.nan
    k, c = params.k_alpha(alpha), carry_coefficient(alpha)
    level_drift = params.level * params.drift
    taus = np.array(config.MATURITIES)
    closed = multiplier.heston_riccati(np.array([k]), np.array([c]), level_drift, params.xi, taus)
    integrated = multiplier.heston_riccati_integrated(k, c, level_drift, params.xi, taus)
    return float(max(np.abs(a[:, 0] - b).max() for a, b in zip(closed, integrated)))


def plot_errors(errors: pd.DataFrame) -> None:
    """Log-log plot of |G - G^[3]| at v0 and alpha = 3 against tau."""
    figure, axis = plt.subplots(figsize=(7, 5))
    selected = errors[(errors.alpha == 3.0) & (errors.v_over_v0 == 1.0)]
    for name, group in selected.groupby("set", sort=False):
        axis.loglog(group.tau, group.abs_error, marker="o", label=name)
    taus = np.array(sorted(selected.tau.unique()))
    reference = selected.abs_error.min() * (taus / taus.min()) ** 4
    axis.loglog(taus, reference, "k--", label=r"slope $\tau^4$")
    axis.set_xlabel(r"maturity $\tau$ (years)")
    axis.set_ylabel(r"$|G - G^{[3]}|$")
    axis.set_title(r"Third-order multiplier error, $\alpha = 3$, $v = v_0$")
    axis.legend()
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "exp2_multiplier_error.png", dpi=150)
    plt.close(figure)


def main() -> None:
    """Run the multiplier experiment and save tables, claims and the error plot."""
    start = time.time()
    table = save_table(admissibility_table(), "exp2_table_d7")
    errors = save_table(approximation_table(), "exp2_multiplier_errors")
    orders = save_table(error_orders(errors), "exp2_error_orders")
    checks = save_table(validation_table(), "exp2_validation")
    plot_errors(errors)
    finite = table[np.isfinite(table.t_star_2alpha)]
    listed = ", ".join(f"{r.set} alpha={r.alpha:g}: {r.t_star_2alpha:.2f}" for r in finite.itertuples())
    claims = [
        claim("Table D.7 entries (k_tilde, Delta(alpha), Delta(2 alpha), T*(2 alpha))",
              "30 rows as printed",
              f"{table.matches_to_printed_digits.sum()} of {len(table)} rows match to the printed digits",
              worst(table.verdict)),
        claim("Finite explosion times T*(2 alpha), years",
              "SS-II alpha=-2: 1.24; H-I alpha=-2: 4.31; H-II alpha=-2: 2.03", listed,
              len(finite) == 3),
        claim("T*(2 alpha) exceeds 1.24 years in every case", "yes",
              f"smallest T*(2 alpha) = {table.t_star_2alpha.min():.4f}",
              bool(table.t_star_2alpha.min() > 1.235)),
        claim("|G - G^[3]| <= M0 tau^4 / 24 (Prop. 3.6)", "holds",
              f"bound holds in {orders.bound_holds.sum()} of {len(orders)} cases", orders.bound_holds.all()),
        claim("Multiplier error is O(tau^4)", "order 4",
              f"observed order {orders.observed_order.min():.3f} to {orders.observed_order.max():.3f}",
              bool((orders.observed_order - 4).abs().max() < 0.4)),
        claim("Heston closed forms (Prop. B.5) equal the integration of (B.4)", "identity",
              f"largest difference {checks.heston_closed_form_gap.max():.1e}",
              bool(checks.heston_closed_form_gap.max() < 1e-9)),
        claim("Exact multiplier solves the forward equation (3.6)", "identity",
              f"largest finite-difference residual {checks.max_pde_residual.max():.1e}",
              bool(checks.max_pde_residual.max() < 1e-5)),
    ]
    print(save_table(claims, "exp2_claims").to_string(index=False))
    print(f"elapsed {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
