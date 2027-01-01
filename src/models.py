"""Stochastic volatility models of Section 3.6 and the Table 1 parameter sets.

Each model is also expressed in the working coordinate ``x = phi(v)`` (x = v for
Stein-Stein, x = sqrt(v) for Heston and 3/2), in which the return loading is x.
"""

from dataclasses import dataclass
from math import sqrt

from src import config

STEIN_STEIN = "stein_stein"
HESTON = "heston"
THREE_HALVES = "three_halves"


@dataclass(frozen=True)
class ModelParams:
    """One parameter set.  ``level`` is a (Stein-Stein), kappa (Heston, 3/2);
    ``drift`` is theta (Stein-Stein, Heston) or omega (3/2)."""

    name: str
    model: str
    level: float
    drift: float
    xi: float
    rho: float
    v0: float
    rate: float = config.RATE

    @property
    def x0(self) -> float:
        """Initial volatility coordinate phi(v0)."""
        return self.v0 if self.model == STEIN_STEIN else sqrt(self.v0)

    def k_alpha(self, alpha: float) -> float:
        """k_alpha = a (or kappa) - alpha rho xi (Appendix B)."""
        return self.level - alpha * self.rho * self.xi


def carry_coefficient(alpha: float) -> float:
    """c_alpha = alpha (alpha - 1) / 2."""
    return alpha * (alpha - 1.0) / 2.0


_SETS = (
    ("SS-I", STEIN_STEIN, config.SS_I_A, config.SS_I_THETA, config.SS_I_XI, config.SS_I_RHO, config.SS_I_V0),
    ("SS-II", STEIN_STEIN, config.SS_II_A, config.SS_II_THETA, config.SS_II_XI, config.SS_II_RHO, config.SS_II_V0),
    ("H-I", HESTON, config.H_I_KAPPA, config.H_I_THETA, config.H_I_XI, config.H_I_RHO, config.H_I_V0),
    ("H-II", HESTON, config.H_II_KAPPA, config.H_II_THETA, config.H_II_XI, config.H_II_RHO, config.H_II_V0),
    ("3/2-I", THREE_HALVES, config.TH_I_KAPPA, config.TH_I_OMEGA, config.TH_I_XI, config.TH_I_RHO, config.TH_I_V0),
    ("3/2-II", THREE_HALVES, config.TH_II_KAPPA, config.TH_II_OMEGA, config.TH_II_XI, config.TH_II_RHO, config.TH_II_V0),
)
PARAMETER_SETS: dict[str, ModelParams] = {row[0]: ModelParams(*row) for row in _SETS}
