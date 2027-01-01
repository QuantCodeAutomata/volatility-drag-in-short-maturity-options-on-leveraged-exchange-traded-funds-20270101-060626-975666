"""Symbolic solution of the recurrence for the three models and comparison with
the published closed forms (Propositions 3.5, 3.10, 3.12, Appendix C).

Coefficients are solved in the volatility coordinate x = phi(v), where the
return loading is x, the drift and vol-of-vol follow from Ito's formula and the
benchmark carry is r + c x^2.  The symbols are m = |alpha|, q = sgn(alpha) rho
(so alpha rho = m q) and c = c_alpha.
"""

from functools import lru_cache
from typing import Any, Callable

import numpy as np
import sympy as sp
from sympy.polys.domains import QQ
from sympy.polys.fields import field

from src import closed_forms
from src.models import (HESTON, STEIN_STEIN, THREE_HALVES, ModelParams,
                        carry_coefficient)
from src.recurrence import FactorInputs, jet_inputs, scaled_coefficients, solve_recurrence

SYMBOL_NAMES = ("m", "q", "c", "x", "level", "drift", "xi", "r")


def _model_dynamics(model: str, x: Any, level: Any, drift: Any, xi: Any) -> tuple[Any, Any]:
    """Drift and diffusion of the coordinate x = phi(v)."""
    if model == STEIN_STEIN:
        return level * (drift - x), xi
    if model == HESTON:
        # Includes the Ito term -xi^2 / (8 x) (Section 3.6).
        return (4 * level * drift - xi**2) / (8 * x) - level * x / 2, xi / 2
    if model == THREE_HALVES:
        # v = x^2 with dv = v(omega - kappa v) dt + xi v^{3/2} dW.
        return x * (drift - level * x**2) / 2 - xi**2 * x**3 / 8, xi * x**2 / 2
    raise ValueError(f"unknown model {model!r}")


def model_field() -> dict[str, Any]:
    """Fraction-field generators used for the model coefficients."""
    _, *gens = field(list(SYMBOL_NAMES), QQ)
    return dict(zip(SYMBOL_NAMES, gens))


def model_inputs(
    model: str, sym: dict[str, Any], benchmark: bool, phi_sign: int = 1
) -> FactorInputs:
    """Operator inputs of a model for the LETF or the no-drag benchmark;
    ``phi_sign`` is the sign of x = phi(v), so that s = |alpha x|."""
    m, q, c, x = sym["m"], sym["q"], sym["c"], sym["x"]
    beta, xi = _model_dynamics(model, x, sym["level"], sym["drift"], sym["xi"])
    zero = x * 0

    def dv(f: Any) -> Any:
        return f.diff(x)

    b_v, nu_v = zero, zero
    if benchmark:
        b = sym["r"] + c * x**2
        nu = (beta + m * q * x * xi) * dv(b) + xi**2 * dv(dv(b)) / 2
        b_v, nu_v = dv(b), dv(nu)
    return FactorInputs(
        phi=x, beta=beta, xi=xi, alpha2=m**2, alpha_rho=m * q,
        b_v=b_v, nu_v=nu_v, s=phi_sign * m * x, dv=dv,
    )


@lru_cache(maxsize=None)
def model_coefficients(model: str, phi_sign: int = 1) -> dict[str, dict]:
    """Recurrence output sigma_{z^i tau^j} for "L" and "ND" of one model."""
    sym = model_field()
    return {
        process: scaled_coefficients(
            solve_recurrence(model_inputs(model, sym, process == "ND", phi_sign)))
        for process in ("L", "ND")
    }


@lru_cache(maxsize=None)
def _compiled_coefficients(model: str, phi_sign: int) -> dict[str, dict[tuple, Callable]]:
    symbols = [sp.Symbol(name) for name in SYMBOL_NAMES]
    return {
        process: {key: sp.lambdify(symbols, value.as_expr(), "math") for key, value in solved.items()}
        for process, solved in model_coefficients(model, phi_sign).items()
    }


def recurrence_values(params: ModelParams, alpha: float, x: float | None = None) -> dict[str, dict]:
    """Recurrence output evaluated in floating point at a parameter set and at the
    coordinate ``x`` (default phi(v0)); ``x`` may be negative for Stein-Stein."""
    x = params.x0 if x is None else x
    values = {"m": abs(alpha), "q": float(np.sign(alpha)) * params.rho,
              "c": carry_coefficient(alpha), "x": x, "level": params.level,
              "drift": params.drift, "xi": params.xi, "r": params.rate}
    arguments = [values[name] for name in SYMBOL_NAMES]
    compiled = _compiled_coefficients(params.model, 1 if x > 0 else -1)
    return {process: {key: function(*arguments) for key, function in functions.items()}
            for process, functions in compiled.items()}


def closed_form_values(params: ModelParams, alpha: float, x: float | None = None) -> dict[str, dict]:
    """Published closed forms at the same point.  For Stein-Stein with x < 0 they
    are evaluated at (-v, -theta) (Remark 3.11)."""
    x = params.x0 if x is None else x
    drift = params.drift
    if x < 0:
        if params.model != STEIN_STEIN:
            raise ValueError("a negative coordinate is defined for Stein-Stein only")
        x, drift = -x, -drift
    return closed_forms.coefficients(
        params.model, abs(alpha), float(np.sign(alpha)) * params.rho,
        carry_coefficient(alpha), x, params.level, drift, params.xi)


def largest_numerical_gap(params: ModelParams, alpha: float, x: float | None = None) -> float:
    """Largest |recurrence - closed form| / max(1, |closed form|) over all coefficients."""
    solved, published = recurrence_values(params, alpha, x), closed_form_values(params, alpha, x)
    return max(
        abs(solved[process][key] - value) / max(1.0, abs(value))
        for process in published for key, value in published[process].items()
    )


def multiplier_terms_from_definition(model: str) -> tuple[Any, Any, dict[str, Any]]:
    """nu = D b and nu_2 = D nu + xi^2 (b')^2 (eq. 3.20)."""
    sym = model_field()
    m, q, c, x = sym["m"], sym["q"], sym["c"], sym["x"]
    beta, xi = _model_dynamics(model, x, sym["level"], sym["drift"], sym["xi"])

    def generator(f: Any) -> Any:
        return (beta + m * q * x * xi) * f.diff(x) + xi**2 * f.diff(x).diff(x) / 2

    b = sym["r"] + c * x**2
    nu = generator(b)
    return nu, generator(nu) + xi**2 * b.diff(x) ** 2, sym


def closed_form_differences(model: str) -> dict[str, Any]:
    """Recurrence minus closed form for every coefficient; all should be zero."""
    sym = model_field()
    published = closed_forms.coefficients(
        model, sym["m"], sym["q"], sym["c"], sym["x"], sym["level"], sym["drift"], sym["xi"]
    )
    solved = model_coefficients(model)
    differences = {}
    for process in ("L", "ND"):
        for key, value in published[process].items():
            differences[f"{process} sigma{key}"] = solved[process][key] - value
    delta = closed_forms.carry_differences(
        model, sym["m"], sym["q"], sym["c"], sym["x"], sym["level"], sym["drift"], sym["xi"]
    )
    for key, value in delta.items():
        differences[f"Delta{key}"] = solved["ND"][key] - solved["L"][key] - value
    nu, nu2 = closed_forms.multiplier_terms(
        model, sym["m"], sym["q"], sym["c"], sym["x"], sym["level"], sym["drift"], sym["xi"]
    )
    nu_def, nu2_def, _ = multiplier_terms_from_definition(model)
    differences["nu"] = nu_def - nu
    differences["nu2"] = nu2_def - nu2
    return differences


def general_formula_differences(phi_sign: int) -> dict[str, Any]:
    """Recurrence minus eqs. (3.16)-(3.18), (3.24)-(3.26) for general coefficients."""
    order = 4
    letf_inp, sym = jet_inputs(order, phi_sign, benchmark=False)
    nd_inp, _ = jet_inputs(order, phi_sign, benchmark=True)
    dv = letf_inp.dv
    letf = scaled_coefficients(solve_recurrence(letf_inp, max_weight=3))
    bench = scaled_coefficients(solve_recurrence(nd_inp, max_weight=3))
    m, q = sym["m"], sym["q"]
    phi, beta, xi, b1 = sym["phi0"], sym["beta0"], sym["xi0"], sym["b1"]
    c0 = m * q * phi * xi
    s0, sz, szz, szzz = letf[(0, 0)], letf[(1, 0)], letf[(2, 0)], letf[(3, 0)]
    out = {
        "eq3.16 sigma_0": s0 - phi_sign * m * phi,
        "eq3.16 sigma_z": sz - c0 * dv(s0) / (2 * s0**2),
        "eq3.16 sigma_zz": szz - (
            xi**2 * dv(s0) ** 2 / (3 * s0**3) - c0**2 * dv(s0) ** 2 / (2 * s0**5)
            + 2 * c0 * dv(sz) / (3 * s0**2)),
    }
    for label, coeffs, b_v in (("L", letf, b1 * 0), ("ND", bench, b1)):
        st = coeffs[(0, 1)]
        out[f"eq3.17 sigma_tau {label}"] = st - (
            s0**2 * szz / 4 + beta * dv(s0) / 2 + xi**2 * dv(dv(s0)) / 4
            + c0 * (dv(s0) / 4 - dv(sz) / 2 + b_v / (2 * s0)))
        out[f"eq3.18 sigma_ztau {label}"] = coeffs[(1, 1)] - (
            s0 * sz * szz / 2 + s0**2 * szzz / 6 - 3 * st * sz / s0
            + beta * (sz * dv(s0) / s0 + dv(sz) / 3)
            + xi**2 * (sz * dv(dv(s0)) / (2 * s0) + dv(dv(sz)) / 6 + b_v * dv(s0) / (3 * s0**2))
            + c0 * ((st * dv(s0) + s0 * dv(st)) / (3 * s0**3) - sz * dv(sz) / s0
                    + sz * dv(s0) / (2 * s0) + dv(sz) / 6 - dv(szz) / 3))
    for i in range(4):
        out[f"carry independence p_{i}0"] = bench[(i, 0)] - letf[(i, 0)]
    delta_tau = bench[(0, 1)] - letf[(0, 1)]
    delta_xtau = bench[(1, 1)] - letf[(1, 1)]
    out["eq3.24 Delta_tau"] = delta_tau - c0 * b1 / (2 * s0)
    out["eq3.24 Delta_xtau"] = delta_xtau - (
        c0 * dv(s0 * delta_tau) / (3 * s0**3) - 3 * sz * delta_tau / s0
        + xi**2 * b1 * dv(s0) / (3 * s0**2))
    return {**out, **_simplified_carry_differences(sym, dv, delta_tau, delta_xtau, phi_sign)}


def _simplified_carry_differences(
    sym: dict, dv: Any, delta_tau: Any, delta_xtau: Any, phi_sign: int
) -> dict[str, Any]:
    """Simplified carry differences (3.25)-(3.26), stated for phi > 0."""
    if phi_sign != 1:
        return {}
    m, q, xi, b1 = sym["m"], sym["q"], sym["xi0"], sym["b1"]
    phi, phi1, xi1 = sym["phi0"], sym["phi1"], sym["xi1"]
    product_derivative = phi1 * xi * b1 + phi * xi1 * b1 + phi * xi * sym["b2"]
    return {
        "eq3.25 Delta_tau": delta_tau - q * xi * b1 / 2,
        "eq3.26 Delta_xtau": delta_xtau - xi / (12 * m * phi**2)
        * (2 * q**2 * product_derivative + (4 - 9 * q**2) * xi * phi1 * b1),
    }
