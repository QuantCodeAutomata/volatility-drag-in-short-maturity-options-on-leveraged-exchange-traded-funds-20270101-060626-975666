"""Experiment 8: coupled-grid sensitivity of Monte Carlo drags to the time step
(Section 6.3, Table D.6).

Each coarse Brownian increment is the sum of two fine ones and the two grids use
independent Brownian-bridge uniforms.
"""

import argparse
import resource
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, montecarlo, paper_values
from src.approximation import DOWN_AND_OUT, LOOKBACK, PAYOFFS
from src.models import PARAMETER_SETS
from src.reporting import (RESULTS_DIR, claim, load_table, save_table, verdict, verdict_counts,
                           worst)

# Seed tag of the coupled-grid run (the pricing run uses another one).
SEED_TAG = 1
CHECKED_PAYOFFS = (DOWN_AND_OUT, LOOKBACK)
# Largest absolute differences stated in Section 6.3, keyed by (payoff, fine steps per year).
_STATED_BOUNDS = {("LB", 2016): 0.0014, ("DO", 2016): 0.0157, ("LB", 4032): 0.0012,
                  ("DO", 4032): 0.0021}
_ROUNDING = 5e-5


def refinement_table(
    names: tuple[str, ...] = config.SET_I_NAMES,
    fine_steps: tuple[float, ...] = config.REFINEMENT_FINE_STEPS,
    n_paths: int = config.REFINEMENT_PATHS,
    n_batches: int = config.REFINEMENT_BATCHES,
    workers: int = config.MC_WORKERS,
) -> pd.DataFrame:
    """Coarse-minus-fine drag differences with paired delta-method standard errors
    for every set, grid pair, maturity and payoff, next to Table D.6."""
    records = []
    for grid, dt in enumerate(fine_steps):
        fine_per_year = int(round(1.0 / dt))
        for name in names:
            params = PARAMETER_SETS[name]
            start = time.time()
            moments = montecarlo.simulate_moments(
                params, (config.REFINEMENT_LEVERAGE,), dt, config.MATURITIES, n_paths, n_batches,
                montecarlo.seed_key(SEED_TAG, params, grid), coupled=True, workers=workers)
            result = montecarlo.coupled_drag_differences(moments)
            for m, label in enumerate(config.MATURITY_LABELS):
                for payoff in CHECKED_PAYOFFS:
                    p = PAYOFFS.index(payoff)
                    difference, se = result["difference"][m, 0, p], result["se"][m, 0, p]
                    paper, paper_se = paper_values.TABLE_D6[(name, payoff, fine_per_year)][m]
                    records.append({
                        "set": name, "payoff": payoff, "coarse_steps_per_year": fine_per_year // 2,
                        "fine_steps_per_year": fine_per_year, "maturity": label,
                        "fine_drag": result["fine"][m, 0, p],
                        "coarse_drag": result["coarse"][m, 0, p],
                        "difference_pp": difference, "se_pp": se,
                        "paper_difference_pp": paper, "paper_se_pp": paper_se,
                        "verdict": verdict(difference, paper, se, paper_se, _ROUNDING),
                        "se_verdict": verdict(se, paper_se, rounding=_ROUNDING),
                    })
            print(f"{name}, fine 1/{fine_per_year}: {time.time() - start:.0f} s", flush=True)
    return pd.DataFrame(records)


def entries_to_recheck(table: pd.DataFrame) -> pd.DataFrame:
    """Entries that miss Table D.6 or exceed a difference stated in Section 6.3."""
    bounds = np.array([_STATED_BOUNDS[key] for key
                       in zip(table.payoff, table.fine_steps_per_year)])
    missed = ((table.verdict == "not reproduced")
              | (table.difference_pp.abs() > bounds + _ROUNDING))
    return table[missed]


def stream_table(
    entries: pd.DataFrame,
    tags: tuple[int, ...] = config.REFINEMENT_STREAM_TAGS,
    n_paths: int = config.REFINEMENT_PATHS,
    n_batches: int = config.REFINEMENT_BATCHES,
    workers: int = config.MC_WORKERS,
) -> pd.DataFrame:
    """Differences of the given entries under other random streams."""
    records = []
    for entry in entries.itertuples():
        params = PARAMETER_SETS[entry.set]
        dt = 1.0 / entry.fine_steps_per_year
        grid = config.REFINEMENT_FINE_STEPS.index(dt)
        m = config.MATURITY_LABELS.index(entry.maturity)
        for tag in tags:
            moments = montecarlo.simulate_moments(
                params, (config.REFINEMENT_LEVERAGE,), dt, (config.MATURITIES[m],), n_paths,
                n_batches, montecarlo.seed_key(tag, params, grid), coupled=True, workers=workers)
            result = montecarlo.coupled_drag_differences(moments)
            p = PAYOFFS.index(entry.payoff)
            records.append({
                "set": entry.set, "payoff": entry.payoff,
                "fine_steps_per_year": entry.fine_steps_per_year, "maturity": entry.maturity,
                "seed_tag": tag, "difference_pp": result["difference"][0, 0, p],
                "se_pp": result["se"][0, 0, p], "paper_difference_pp": entry.paper_difference_pp,
            })
    return pd.DataFrame(records)


def claims_table(table: pd.DataFrame, plugin_errors: dict[str, float]) -> list[dict]:
    """Section 6.3 statements next to the replication; ``plugin_errors`` holds the
    largest three-month plug-in drag error of each payoff."""
    claims = []
    for (payoff, fine), bound in _STATED_BOUNDS.items():
        rows = table[(table.payoff == payoff) & (table.fine_steps_per_year == fine)]
        largest = rows.difference_pp.abs().max()
        claims.append(claim(
            f"Largest |coarse - fine| drag difference, {payoff}, 1/{fine // 2} against 1/{fine} (pp)",
            f"at most {bound:.4f}", f"{largest:.4f}", bool(largest <= bound + _ROUNDING)))
    for payoff in CHECKED_PAYOFFS:
        largest = table[table.payoff == payoff].difference_pp.abs().max()
        ratio = plugin_errors[payoff] / largest
        claims.append(claim(
            f"Three-month plug-in error over the largest refinement difference, {payoff}",
            "at least 100", f"{ratio:.0f}", bool(ratio >= 100)))
    for column, title in (("verdict", "differences"), ("se_verdict", "standard errors")):
        counts = verdict_counts(table[column])
        claims.append(claim(
            f"Table D.6 {title}, entry by entry", f"{len(table)} entries",
            ", ".join(f"{count} {name}" for name, count in counts.items()), worst(table[column])))
    return claims


def plot_differences(table: pd.DataFrame) -> None:
    """Differences with 95% intervals next to the printed values."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for axis, payoff, title in zip(axes, CHECKED_PAYOFFS, ("down-and-out", "lookback")):
        rows = table[table.payoff == payoff].reset_index(drop=True)
        positions = np.arange(len(rows))
        axis.errorbar(positions - 0.1, rows.difference_pp, 1.96 * rows.se_pp, fmt="o",
                      label="replication")
        axis.errorbar(positions + 0.1, rows.paper_difference_pp, 1.96 * rows.paper_se_pp, fmt="x",
                      label="Table D.6")
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_title(f"{title} calls, $\\alpha = 3$")
        axis.set_xlabel("entry (grid pair, set, maturity)")
        axis.set_ylabel("coarse minus fine drag (pp)")
        axis.legend()
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "exp8_refinement.png", dpi=150)
    plt.close(figure)


def standardized_differences(table: pd.DataFrame) -> pd.DataFrame:
    """Distance of each entry from Table D.6 in combined standard errors,
    summarized by payoff and fine grid. Independent streams of the same
    estimator give a mean near 0, a spread near 1 and 5% beyond 1.96."""
    z = ((table.difference_pp - table.paper_difference_pp)
         / np.hypot(table.se_pp, table.paper_se_pp))
    groups = [(payoff, str(fine), values) for (payoff, fine), values
              in z.groupby([table.payoff, table.fine_steps_per_year])]
    groups.append(("all", "all", z))
    return pd.DataFrame([
        {"payoff": payoff, "fine_steps_per_year": fine, "entries": len(values),
         "mean": values.mean(), "standard_deviation": values.std(),
         "beyond_1.96": int((values.abs() > 1.96).sum()), "largest_absolute": values.abs().max()}
        for payoff, fine, values in groups])


def main() -> None:
    """Run the coupled grids; ``--paths`` changes the number of paths per grid pair."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--paths", type=int, default=config.REFINEMENT_PATHS)
    n_paths = parser.parse_args().paths
    plugin_errors = {
        DOWN_AND_OUT: load_table("exp6_drag_down_and_out").query("maturity == '3m'").app_error.max(),
        LOOKBACK: load_table("exp7_drag_lookback").query("maturity == '3m'").app_error.max()}
    start = time.time()
    table = save_table(refinement_table(n_paths=n_paths), "exp8_table_d6")
    print(save_table(claims_table(table, plugin_errors), "exp8_claims").to_string(index=False))
    print(save_table(standardized_differences(table), "exp8_standardized").to_string(index=False))
    missed = entries_to_recheck(table)
    if len(missed):
        streams = save_table(stream_table(missed, n_paths=n_paths), "exp8_random_streams")
        print(streams.to_string(index=False))
    plot_differences(table)
    peak = max(resource.getrusage(who).ru_maxrss
               for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    print(f"elapsed {time.time() - start:.0f} s, largest process {peak / 1024:.0f} MiB")


if __name__ == "__main__":
    main()
