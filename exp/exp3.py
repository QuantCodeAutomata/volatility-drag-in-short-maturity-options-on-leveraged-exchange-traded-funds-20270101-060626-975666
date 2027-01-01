"""Experiment 3: Monte Carlo pricing of European, down-and-out and lookback calls
on the LETF and the no-drag benchmark (Section 6.1), checked against exact
Fourier prices for the European payoff.
"""

import resource
import time

import numpy as np
import pandas as pd

from src import config, drag, fourier, montecarlo, paper_values
from src.approximation import EUROPEAN, PAYOFFS
from src.models import PARAMETER_SETS
from src.reporting import claim, save_table, verdict, worst

# Seed tag of the pricing run (the coupled-grid run uses another one).
SEED_TAG = 0


def simulate_tables(
    names: tuple[str, ...] = config.PARAMETER_SET_NAMES,
    n_paths: int = config.MC_PATHS,
    n_batches: int = config.MC_BATCHES,
    dt: float = config.MC_DT,
    workers: int = config.MC_WORKERS,
    seed_tag: int = SEED_TAG,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Price and drag tables of every parameter set, leverage, maturity and payoff.

    Prices carry the batch-mean and the pooled standard error; drags carry the
    delta-method standard error on shared paths.
    """
    prices, drags = [], []
    for name in names:
        params = PARAMETER_SETS[name]
        start = time.time()
        moments = montecarlo.simulate_moments(
            params, config.LEVERAGES, dt, config.MATURITIES, n_paths, n_batches,
            montecarlo.seed_key(seed_tag, params), workers=workers)
        estimates = montecarlo.price_estimates(moments)
        ratios = montecarlo.drag_estimates(moments)
        for m, label in enumerate(config.MATURITY_LABELS):
            for a, alpha in enumerate(config.LEVERAGES):
                for p, payoff in enumerate(PAYOFFS):
                    key = {"set": name, "alpha": alpha, "maturity": label, "payoff": payoff}
                    for j, process in enumerate(fourier.PROCESSES):
                        price = estimates["price"][m, a, p, j]
                        prices.append({
                            **key, "process": process, "price": price,
                            "se_batch": estimates["se_batch"][m, a, p, j],
                            "se_pooled": estimates["se_pooled"][m, a, p, j],
                            "relative_se_pct": 100 * estimates["se_batch"][m, a, p, j] / price,
                        })
                    drags.append({**key, "drag": ratios["drag"][m, a, p], "se": ratios["se"][m, a, p]})
        print(f"{name}: {n_paths} paths in {time.time() - start:.0f} s", flush=True)
    return pd.DataFrame(prices), pd.DataFrame(drags)


def fourier_check(prices: pd.DataFrame) -> pd.DataFrame:
    """Distance of every European Monte Carlo price from the exact value, in
    standard errors (batch means and pooled)."""
    records = []
    european = prices[prices.payoff == EUROPEAN]
    taus = dict(zip(config.MATURITY_LABELS, config.MATURITIES))
    for row in european.itertuples():
        exact = fourier.european_prices(
            PARAMETER_SETS[row.set], row.alpha, row.process, taus[row.maturity],
            np.array([config.STRIKE]))[0]
        records.append({
            "set": row.set, "alpha": row.alpha, "maturity": row.maturity,
            "process": row.process, "mc_price": row.price, "fourier_price": exact,
            "se_batch": row.se_batch, "se_pooled": row.se_pooled,
            "distance_se_batch": (row.price - exact) / row.se_batch,
            "distance_se_pooled": (row.price - exact) / row.se_pooled,
        })
    return pd.DataFrame(records)


def stream_summary(tag: int, check: pd.DataFrame) -> dict:
    """Agreement with the Fourier prices of the run drawn with seed tag ``tag``."""
    distance = check.distance_se_pooled
    return {
        "seed_tag": tag, "contracts": len(check),
        "within_bound": int((distance.abs() <= config.FOURIER_AGREEMENT_SE).sum()),
        "largest_distance_se": distance.abs().max(), "mean_distance_se": distance.mean(),
    }


def claims_table(prices: pd.DataFrame, drags: pd.DataFrame, check: pd.DataFrame) -> list[dict]:
    """Section 6.1 statements next to the replication."""
    limit = config.FOURIER_AGREEMENT_SE
    claims = []
    for column, label in (("distance_se_pooled", "pooled"), ("distance_se_batch", "batch-mean")):
        distance = check[column].abs()
        claims.append(claim(
            f"European prices within {limit} standard errors of Fourier ({label} standard error)",
            f"all {len(check)} contracts",
            f"{(distance <= limit).sum()} of {len(check)}; largest {distance.max():.2f}",
            bool((distance <= limit).all())))
    relative = {"pooled": 100 * prices.se_pooled / prices.price,
                "batch-mean": prices.relative_se_pct}
    for payoff, bound in zip(PAYOFFS, (0.24, 0.32, 0.14)):
        for label, errors in relative.items():
            largest = errors[prices.payoff == payoff].max()
            claims.append(claim(
                f"Largest relative standard error, {payoff}, {label} (%)",
                f"at most {bound:.2f}", f"{largest:.3f}",
                verdict(largest, bound, rounding=0.005) if largest > bound else "reproduced"))
    indexed = drags.set_index(["set", "alpha", "maturity", "payoff"])
    for alpha, paper in ((3.0, 11.9478), (-1.0, 13.9005)):
        row = indexed.loc[("SS-I", alpha, "3m", EUROPEAN)]
        paper_se = paper_values.TABLE_D3["SS-I"][2][paper_values.DRAG_ORDER.index(alpha)][1]
        claims.append(claim(
            f"SS-I three-month European drag, alpha = {alpha:g} (%)",
            f"{paper:.4f} (SE {paper_se:.3f})", f"{row.drag:.4f} (SE {row.se:.3f})",
            worst([verdict(row.drag, paper, row.se, paper_se, 5e-5),
                   verdict(row.se, paper_se, rounding=5e-4)])))
    return claims


def main() -> None:
    """Run the full Monte Carlo experiment and save aggregate tables."""
    start = time.time()
    prices, drags = simulate_tables()
    save_table(prices, "exp3_mc_prices")
    save_table(drags, "exp3_mc_drags")
    check = save_table(fourier_check(prices), "exp3_fourier_check")
    streams = [{**stream_summary(SEED_TAG, check), **drag.stream_statistics(prices, drags)}]
    for tag in config.MC_STREAM_TAGS:
        other_prices, other_drags = simulate_tables(seed_tag=tag)
        streams.append({**stream_summary(tag, fourier_check(other_prices)),
                        **drag.stream_statistics(other_prices, other_drags)})
    print(save_table(streams, "exp3_random_streams").to_string(index=False))
    print(save_table(claims_table(prices, drags, check), "exp3_claims").to_string(index=False))
    peak = max(resource.getrusage(who).ru_maxrss
               for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    print(f"elapsed {time.time() - start:.0f} s, largest process {peak / 1024:.0f} MiB")


if __name__ == "__main__":
    main()
