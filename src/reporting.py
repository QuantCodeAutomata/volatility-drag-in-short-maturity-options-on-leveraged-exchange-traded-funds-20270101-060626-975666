"""Saving aggregate result tables and grading them against the paper."""

from pathlib import Path

import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
REPRODUCED = "reproduced"
PARTIAL = "partially reproduced"
NOT_REPRODUCED = "not reproduced"
# Two-sided 95% normal quantile used for Monte Carlo confidence intervals.
_Z_95 = 1.96


def verdict(
    value: float, paper: float, se: float = 0.0, paper_se: float = 0.0, rounding: float = 0.0
) -> str:
    """Grade ``value`` against the printed value ``paper``.

    Reproduced: inside the 95% interval of the combined standard errors, within
    the rounding half-unit of the printed number, or within 10% with the same
    sign.  Not reproduced: opposite sign or more than 50% apart.
    """
    gap = abs(value - paper)
    if not np.isfinite(value):
        return NOT_REPRODUCED
    interval = _Z_95 * float(np.hypot(se, paper_se))
    if gap <= max(interval, rounding):
        return REPRODUCED
    if value * paper < 0 or gap > 0.5 * abs(paper):
        return NOT_REPRODUCED
    return REPRODUCED if gap <= 0.1 * abs(paper) else PARTIAL


def save_table(records: list[dict] | pd.DataFrame, name: str) -> pd.DataFrame:
    """Write an aggregate table to ``results/<name>.csv`` and return it."""
    table = pd.DataFrame(records)
    if table.empty:
        raise ValueError(f"table {name} is empty")
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / f"{name}.csv", index=False, float_format="%.10g")
    return table


def load_table(name: str) -> pd.DataFrame:
    """Read a table written by :func:`save_table`."""
    path = RESULTS_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run the experiment that writes it first")
    return pd.read_csv(path)


def verdict_counts(verdicts: pd.Series) -> dict[str, int]:
    """Number of entries per verdict."""
    return {name: int((verdicts == name).sum()) for name in (REPRODUCED, PARTIAL, NOT_REPRODUCED)}


def worst(verdicts: list[str] | pd.Series) -> str:
    """The least favourable verdict of a collection."""
    names = list(verdicts)
    if not names:
        raise ValueError("no verdicts to combine")
    for name in (NOT_REPRODUCED, PARTIAL):
        if name in names:
            return name
    return REPRODUCED


def claim(name: str, paper: str, replication: str, status: str | bool) -> dict:
    """One row of a claim table; a boolean ``status`` grades a yes/no statement."""
    if isinstance(status, (bool, np.bool_)):
        status = REPRODUCED if status else NOT_REPRODUCED
    return {"claim": name, "paper": paper, "replication": replication, "verdict": status}


def range_claim(
    name: str, values: np.ndarray | pd.Series, paper_low: float, paper_high: float,
    digits: int = 4, unit: str = "",
) -> dict:
    """Claim that ``values`` span the printed range [paper_low, paper_high].

    A value more than 10% outside the range is not reproduced; otherwise the two
    end points are graded with :func:`verdict`.
    """
    low, high = float(np.min(values)), float(np.max(values))
    rounding = 0.5 * 10.0**-digits
    status = worst([verdict(low, paper_low, rounding=rounding),
                    verdict(high, paper_high, rounding=rounding)])
    if low < paper_low - 0.1 * abs(paper_low) or high > paper_high + 0.1 * abs(paper_high):
        status = NOT_REPRODUCED
    return claim(name, f"{paper_low:.{digits}f} to {paper_high:.{digits}f}{unit}",
                 f"{low:.{digits}f} to {high:.{digits}f}{unit}", status)
