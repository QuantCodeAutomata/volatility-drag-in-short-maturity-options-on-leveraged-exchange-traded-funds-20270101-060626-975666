"""Experiment parameters (paper Lee & Park, "Volatility Drag in Short-Maturity
Options on Leveraged Exchange-Traded Funds", arXiv:2612.49610)."""

# ---------------------------------------------------------------------------
# Market and contract inputs (all experiments)
# ---------------------------------------------------------------------------
# Risk-free rate, per year (Table 1).
RATE = 0.02
# LETF initial level and strike, price units (Section 6).
SPOT = 100.0
STRIKE = 100.0
# Down-and-out barrier, price units (Section 6).
BARRIER = 90.0
# Maturities in years: half a month, one month, three months (Section 6).
MATURITIES = (1.0 / 24.0, 1.0 / 12.0, 3.0 / 12.0)
# Maturity labels used in result tables.
MATURITY_LABELS = ("0.5m", "1m", "3m")
# Leverage ratios, dimensionless (Section 6).
LEVERAGES = (3.0, 2.0, 1.0, -1.0, -2.0)
# Leverage ratios with non-zero volatility drag (Section 5).
DRAG_LEVERAGES = (3.0, 2.0, -1.0, -2.0)

# ---------------------------------------------------------------------------
# Table 1 parameter sets: parameters and initial factor value v0.
# Stein-Stein: mean reversion a (1/year), long-run volatility theta, vol-of-vol xi.
# Heston: mean reversion kappa (1/year), long-run variance theta, vol-of-vol xi.
# 3/2: omega (1/year), kappa, vol-of-vol xi.  rho: correlation.
# ---------------------------------------------------------------------------
# Stein-Stein set I (Table 1).
SS_I_A, SS_I_THETA, SS_I_XI, SS_I_RHO, SS_I_V0 = 2.0, 0.20, 0.20, -0.70, 0.20
# Stein-Stein set II (Table 1).
SS_II_A, SS_II_THETA, SS_II_XI, SS_II_RHO, SS_II_V0 = 1.5, 0.22, 0.35, -0.75, 0.28
# Heston set I (Table 1).
H_I_KAPPA, H_I_THETA, H_I_XI, H_I_RHO, H_I_V0 = 2.5, 0.040, 0.40, -0.70, 0.0400
# Heston set II (Table 1).
H_II_KAPPA, H_II_THETA, H_II_XI, H_II_RHO, H_II_V0 = 2.5, 0.055, 0.50, -0.75, 0.0784
# 3/2 set I (Table 1).
TH_I_OMEGA, TH_I_KAPPA, TH_I_XI, TH_I_RHO, TH_I_V0 = 1.2, 30.0, 8.0, -0.70, 0.0400
# 3/2 set II (Table 1).
TH_II_OMEGA, TH_II_KAPPA, TH_II_XI, TH_II_RHO, TH_II_V0 = 1.5, 30.0, 10.0, -0.75, 0.0625
# Names of the parameter sets in table order (Table 1).
PARAMETER_SET_NAMES = ("SS-I", "SS-II", "H-I", "H-II", "3/2-I", "3/2-II")
# Parameter sets I, used by the step-refinement check (Table D.6).
SET_I_NAMES = ("SS-I", "H-I", "3/2-I")

# ---------------------------------------------------------------------------
# Exact multipliers and characteristic functions (Appendix B, Section 6.1)
# ---------------------------------------------------------------------------
# Relative and absolute tolerances of the Riccati integrator (not specified in the paper).
RICCATI_RTOL = 1e-13
RICCATI_ATOL = 1e-16
# Maximum working precision in bits of the Kummer function (not specified in the paper).
KUMMER_MAX_PRECISION = 20000
# Decimal digits used to differentiate the 3/2 multiplier (not specified in the paper).
DERIVATIVE_DPS = 50

# ---------------------------------------------------------------------------
# Fourier inversion (Section 6; the scheme is not specified in the paper)
# ---------------------------------------------------------------------------
# Gauss-Legendre nodes per panel.
FOURIER_NODES = 32
# Length of the first quadrature panel, in frequency units.
FOURIER_FIRST_PANEL = 1.0
# First frequency probed for truncation and number of doublings allowed.
FOURIER_FIRST_PROBE = 32.0
FOURIER_MAX_DOUBLINGS = 14
# Modulus of the characteristic function below which the integral is truncated.
FOURIER_TAIL_TOLERANCE = 1e-16
# Search interval of implied volatilities, per square-root year.
IMPLIED_VOL_BOUNDS = (1e-4, 10.0)
# Half-width of the carry interval interpolated in the lookback formula, per year.
LOOKBACK_CARRY_STEP = 1e-5

# ---------------------------------------------------------------------------
# Monte Carlo (Section 6.1)
# ---------------------------------------------------------------------------
# Number of paths (Section 6.1).
MC_PATHS = 1_000_000
# Number of batches (Section 6.1).
MC_BATCHES = 10
# Time step in years (Section 6.1).
MC_DT = 1.0 / 2016.0
# Paths simulated at once, a memory setting (not specified in the paper).
MC_CHUNK_PATHS = 5000
# Worker processes, a speed setting (not specified in the paper).
MC_WORKERS = 4
# Random seed (not specified in the paper).
SEED = 20261231
# Largest |Monte Carlo - Fourier| distance in standard errors reported in the paper (Section 6.1).
FOURIER_AGREEMENT_SE = 2.13

# Seed tags of further independent runs that measure how the Monte Carlo statements
# of Section 6 vary between random streams (not specified in the paper). They
# also drive the half-month check of Table D.2 with one stream for all sets.
MC_STREAM_TAGS = (11, 12, 13, 14, 15)

# Seed tags of the independent runs for the spread of the down-and-out gap growth
# of Table D.2 (not specified in the paper).
MC_GROWTH_STREAM_TAGS = tuple(range(11, 31))

# ---------------------------------------------------------------------------
# Drag ordering (Section 6.3)
# ---------------------------------------------------------------------------
# Correlation of the sign-reversal check of eq. (5.6) in H-I (Section 6.3).
REVERSAL_RHO = -0.10

# ---------------------------------------------------------------------------
# Coupled-grid step refinement (Table D.6)
# ---------------------------------------------------------------------------
# Paths per grid pair (Section 6.3).
REFINEMENT_PATHS = 4_000_000
# Batches per grid pair, a memory and scheduling setting (not specified in the paper).
REFINEMENT_BATCHES = 40
# Fine steps of the two grid pairs; the coarse step is twice the fine one (Table D.6).
REFINEMENT_FINE_STEPS = (1.0 / 2016.0, 1.0 / 4032.0)
# Leverage ratio of the check (Table D.6).
REFINEMENT_LEVERAGE = 3.0
# Seed tags of further independent runs of the entries that miss Table D.6 or a
# stated bound, to measure their variation between streams (not specified in the paper).
REFINEMENT_STREAM_TAGS = (21, 22, 23, 24)

# ---------------------------------------------------------------------------
# Third-order multiplier error (Proposition 3.6); grids are not specified in the paper
# ---------------------------------------------------------------------------
# Maturities in years at which |G - G^[3]| is measured, up to the three-month horizon.
ERROR_TAUS = (1.0 / 192.0, 1.0 / 96.0, 1.0 / 48.0, 1.0 / 24.0, 1.0 / 12.0, 1.0 / 4.0)
# Factor values as multiples of v0.
ERROR_STATE_MULTIPLES = (0.5, 1.0, 1.5)
# First maturity and number of points of the grid on which M0 = sup |d^4 G / d tau^4| is taken.
DERIVATIVE_FIRST_TAU = 1e-6
DERIVATIVE_POINTS = 11
# Maturity in years used to check H(0, v) = 1.
ZERO_MATURITY_PROBE = 1e-8

# ---------------------------------------------------------------------------
# Leverage scaling of the zero-maturity smile (Section 4; the paper reports no
# numerical experiment for it, so the grids below are not specified in the paper)
# ---------------------------------------------------------------------------
# Maturities in years of the finite-maturity check of eq. (4.3).
SCALING_MATURITIES = (1.0 / 1008.0, 1.0 / 252.0, 1.0 / 48.0, 1.0 / 24.0, 1.0 / 12.0)
# Log-moneyness x in units of phi(v0) sqrt(tau), the parabolic region of Corollary 4.2.
SCALING_MONEYNESS_UNITS = (-1.0, -0.5, 0.0, 0.5, 1.0)
# Log-moneyness points of the eikonal solution of eq. (3.19), dimensionless.
EIKONAL_MONEYNESS = (-0.05, -0.02, -0.01, 0.01, 0.02, 0.05)
# Factor levels of the eikonal solution as multiples of v0.
EIKONAL_FACTOR_MULTIPLES = (0.8, 1.0, 1.25)
# Relative and absolute tolerances of the characteristic integrator.
EIKONAL_RTOL = 1e-13
EIKONAL_ATOL = 1e-15
# Relative tolerance of the shooting root finder and largest accepted relative miss.
EIKONAL_ROOT_TOL = 1e-13
EIKONAL_MAX_MISS = 1e-9
# Relative step of the central differences in the residual of eq. (3.19).
EIKONAL_DIFFERENCE_STEP = 1e-3
