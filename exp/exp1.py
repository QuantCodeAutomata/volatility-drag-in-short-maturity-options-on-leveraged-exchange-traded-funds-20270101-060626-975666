"""Experiment 1: symbolic and numerical verification of the short-maturity
implied-volatility expansion coefficients through the triangular recurrence
(Propositions 3.5, 3.10, 3.12, eqs. (3.16)-(3.18), (3.24)-(3.26), Appendix C).
"""

import time

import pandas as pd

from src import config, verification
from src.models import HESTON, PARAMETER_SETS, STEIN_STEIN, THREE_HALVES
from src.reporting import claim, save_table

MODELS = (STEIN_STEIN, HESTON, THREE_HALVES)
# Floating-point tolerance of the numerical comparison (not specified in the paper).
NUMERICAL_TOLERANCE = 1e-9


def symbolic_table() -> pd.DataFrame:
    """One row per symbolic difference between the recurrence and a published formula."""
    groups = {f"closed forms: {model}": verification.closed_form_differences(model)
              for model in MODELS}
    for sign in (1, -1):
        groups[f"general formulas, phi sign {sign:+d}"] = (
            verification.general_formula_differences(sign))
    return pd.DataFrame([
        {"group": group, "item": item, "difference_is_zero": bool(difference == 0)}
        for group, differences in groups.items() for item, difference in differences.items()
    ])


def numerical_table() -> pd.DataFrame:
    """Largest relative gap at every Table 1 parameter set and leverage ratio;
    Stein-Stein is also evaluated at -v0 (Remark 3.11)."""
    records = []
    for name, params in PARAMETER_SETS.items():
        points = [params.x0, -params.x0] if params.model == STEIN_STEIN else [params.x0]
        for x in points:
            for alpha in config.LEVERAGES:
                records.append({
                    "set": name, "alpha": alpha, "phi_v0": x,
                    "max_relative_gap": verification.largest_numerical_gap(params, alpha, x),
                })
    return pd.DataFrame(records)


def main() -> None:
    """Run both verifications and save the tables."""
    start = time.time()
    symbolic = save_table(symbolic_table(), "exp1_symbolic")
    numerical = save_table(numerical_table(), "exp1_numerical")
    general = symbolic.group.str.startswith("general")
    largest = numerical.max_relative_gap.max()
    claims = [
        claim("Recurrence equals the closed forms of Props. 3.10, 3.12 and Appendix C",
              "identity", f"{symbolic[~general].difference_is_zero.sum()} of {(~general).sum()} "
              "differences simplify to zero", symbolic[~general].difference_is_zero.all()),
        claim("Recurrence equals eqs. (3.16)-(3.18) and (3.24)-(3.26)",
              "identity", f"{symbolic[general].difference_is_zero.sum()} of {general.sum()} "
              "differences simplify to zero", symbolic[general].difference_is_zero.all()),
        claim("Numerical agreement at the Table 1 sets", "machine precision",
              f"largest relative gap {largest:.1e} over {len(numerical)} points",
              bool(largest < NUMERICAL_TOLERANCE)),
    ]
    print(save_table(claims, "exp1_claims").to_string(index=False))
    print(f"elapsed {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
