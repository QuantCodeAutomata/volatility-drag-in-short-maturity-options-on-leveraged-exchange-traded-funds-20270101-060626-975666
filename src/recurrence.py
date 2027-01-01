"""Implied-volatility PDE operator (Theorem 3.4, eq. 3.12) and the triangular
recurrence (eq. 3.15) for the twelve short-maturity coefficients p_ij.

A truncated series in (z, tau) is a dict {(i, j): coefficient} of z^i tau^j with
parabolic weight i + 2j.  Coefficients are elements of a SymPy fraction field in
which ``dv`` is the derivation with respect to the factor coordinate.
"""

from dataclasses import dataclass
from math import factorial
from typing import Any, Callable

from sympy.polys.domains import QQ
from sympy.polys.fields import field

Series = dict[tuple[int, int], Any]

MAX_WEIGHT = 5
COEFFICIENT_INDICES = tuple(
    (i, j) for n in range(MAX_WEIGHT + 1) for j in range(n // 2 + 1) for i in (n - 2 * j,)
)


@dataclass
class FactorInputs:
    """Inputs of the operator at a factor state, all fraction-field elements.

    ``phi``, ``beta``, ``xi``: return loading, factor drift and vol-of-vol;
    ``alpha2`` = alpha^2; ``alpha_rho`` = alpha * rho; ``b_v`` and ``nu_v``:
    factor derivatives of the carry and of nu = D b; ``s`` = |alpha phi|.
    """

    phi: Any
    beta: Any
    xi: Any
    alpha2: Any
    alpha_rho: Any
    b_v: Any
    nu_v: Any
    s: Any
    dv: Callable[[Any], Any]


def _add(*terms: tuple[Any, Series]) -> Series:
    """Linear combination of series given as (factor, series) pairs."""
    out: Series = {}
    for factor, series in terms:
        for key, value in series.items():
            term = factor * value
            out[key] = out[key] + term if key in out else term
    return {k: v for k, v in out.items() if v != 0}


def _mul(a: Series, b: Series, max_weight: int) -> Series:
    """Product of two series truncated at parabolic weight ``max_weight``."""
    out: Series = {}
    for (i1, j1), u in a.items():
        for (i2, j2), w in b.items():
            i, j = i1 + i2, j1 + j2
            if i + 2 * j > max_weight:
                continue
            term = u * w
            out[(i, j)] = out[(i, j)] + term if (i, j) in out else term
    return out


def _shift(a: Series, di: int, dj: int, max_weight: int) -> Series:
    """Multiply a series by z^di tau^dj and truncate."""
    return {
        (i + di, j + dj): v
        for (i, j), v in a.items()
        if i + di + 2 * (j + dj) <= max_weight
    }


def _dz(a: Series) -> Series:
    return {(i - 1, j): i * v for (i, j), v in a.items() if i > 0}


def _dtau(a: Series) -> Series:
    return {(i, j - 1): j * v for (i, j), v in a.items() if j > 0}


def _dv(a: Series, dv: Callable[[Any], Any]) -> Series:
    return {k: dv(v) for k, v in a.items()}


def iv_operator(sigma: Series, inp: FactorInputs, max_weight: int) -> Series:
    """S[sigma] of eq. (3.12) truncated at parabolic weight ``max_weight``."""
    n = max_weight
    xi2 = inp.xi * inp.xi
    c0 = inp.alpha_rho * inp.phi * inp.xi
    one = inp.phi / inp.phi
    # G_v = tau b_v + tau^2 nu_v / 2 in A and Q (Proposition 3.5).
    a_series = {
        (0, 0): inp.alpha2 * inp.phi * inp.phi,
        (0, 1): 2 * c0 * inp.b_v,
        (0, 2): c0 * inp.nu_v + xi2 * inp.b_v * inp.b_v,
    }
    q_series = {(0, 0): c0, (0, 1): xi2 * inp.b_v, (0, 2): xi2 * inp.nu_v / 2}

    def mul(*factors: Series) -> Series:
        out = factors[0]
        for f in factors[1:]:
            out = _mul(out, f, n)
        return out

    def z_(series: Series, power: int = 1) -> Series:
        return _shift(series, power, 0, n)

    def t_(series: Series, power: int = 1) -> Series:
        return _shift(series, 0, power, n)

    s_z, s_t = _dz(sigma), _dtau(sigma)
    s_v = _dv(sigma, inp.dv)
    s_vv = _dv(s_v, inp.dv)
    s_zz = _dz(s_z)
    s_zv = _dz(s_v)
    s2 = mul(sigma, sigma)
    s3 = mul(s2, sigma)
    s4 = mul(s2, s2)
    quarter = one / 4
    half = one / 2

    bracket_a = _add(
        (1, s2),
        (-2, z_(mul(sigma, s_z))),
        (1, z_(mul(s_z, s_z), 2)),
        (-quarter, t_(mul(s4, s_z, s_z), 2)),
        (1, t_(mul(s3, s_zz))),
    )
    bracket_xi = _add(
        (1, z_(mul(s_v, s_v), 2)),
        (-quarter, t_(mul(s4, s_v, s_v), 2)),
        (1, t_(mul(s3, s_vv))),
    )
    bracket_q = _add(
        (-1, z_(mul(sigma, s_v))),
        (-half, t_(mul(s3, s_v))),
        (1, z_(mul(s_z, s_v), 2)),
        (-quarter, t_(mul(s4, s_z, s_v), 2)),
        (1, t_(mul(s3, s_zv))),
    )
    return _add(
        (-1, t_(mul(s3, s_t))),
        (-half, s4),
        (half, mul(a_series, bracket_a)),
        (inp.beta, t_(mul(s3, s_v))),
        (half * xi2, bracket_xi),
        (-1, mul(q_series, bracket_q)),
    )


def solve_recurrence(inp: FactorInputs, max_weight: int = MAX_WEIGHT) -> Series:
    """Ordinary polynomial coefficients p_ij, i + 2j <= max_weight (eq. 3.15)."""
    s = inp.s
    s3, s5 = s**3, s**5
    p: Series = {(0, 0): s}
    for n in range(1, max_weight + 1):
        residual = iv_operator(p, inp, n)
        new: Series = {}
        for j in range(n // 2 + 1):
            i = n - 2 * j
            rhs = residual.get((i, j), s * 0)
            if j > 0:
                rhs = rhs + s5 * (i + 2) * (i + 1) * new[(i + 2, j - 1)] / 2
            new[(i, j)] = rhs / ((i + j + 1) * s3)
        p.update(new)
    return p


def scaled_coefficients(p: Series) -> Series:
    """Factorial-scaled coefficients sigma_{z^i tau^j} = i! j! p_ij."""
    return {(i, j): factorial(i) * factorial(j) * v for (i, j), v in p.items()}


def jet_inputs(order: int, phi_sign: int, benchmark: bool) -> tuple[FactorInputs, dict]:
    """Operator inputs for general (phi, beta, xi, b) represented by jets.

    ``phi_k`` etc. denote k-th factor derivatives; ``m`` = |alpha| and
    ``q`` = sgn(alpha) rho, so alpha rho = m q.  ``phi_sign`` is the sign of phi.
    Without ``benchmark`` the carry is constant (the LETF, b = r).
    """
    names = ["m", "q"]
    for base in ("phi", "beta", "xi", "b", "nu"):
        names += [f"{base}{k}" for k in range(order + 1)]
    fld, *gens = field(names, QQ)
    sym = dict(zip(names, gens))
    chain = [
        (sym[f"{base}{k}"], sym[f"{base}{k + 1}"])
        for base in ("phi", "beta", "xi", "b", "nu")
        for k in range(order)
    ]

    def dv(f: Any) -> Any:
        total = f * 0
        for gen, nxt in chain:
            df = f.diff(gen)
            if df != 0:
                total += df * nxt
        return total

    zero = fld(0)
    inp = FactorInputs(
        phi=sym["phi0"], beta=sym["beta0"], xi=sym["xi0"],
        alpha2=sym["m"] ** 2, alpha_rho=sym["m"] * sym["q"],
        b_v=sym["b1"] if benchmark else zero,
        nu_v=sym["nu1"] if benchmark else zero,
        s=phi_sign * sym["m"] * sym["phi0"], dv=dv,
    )
    return inp, sym
