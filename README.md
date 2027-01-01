# Volatility Drag in Short-Maturity Options on Leveraged Exchange-Traded Funds

Replication of Juhyep Lee and Hyungbin Park, "Volatility Drag in Short-Maturity
Options on Leveraged Exchange-Traded Funds", arXiv:2612.49610v1 [q-fin.PR], 2026.

The paper derives a short-maturity expansion of the implied volatility of options
on leveraged ETFs under stochastic volatility (Stein-Stein, Heston, 3/2) and uses
it to measure the percentage volatility drag of European, down-and-out and
lookback calls. The study uses model parameters only; no market data is needed.
Results, deviations from the paper and items not reproduced are in
[`results/RESULTS.md`](results/RESULTS.md).

## Experiments

| Module | Content | Paper reference |
|---|---|---|
| `exp.exp1` | Symbolic and numerical check of the triangular recurrence against the closed-form coefficients | eq. (3.15)-(3.18), (3.24)-(3.26), Props. 3.10, 3.12, Appendix C |
| `exp.exp2` | Exact no-drag multipliers, third-order error and admissibility | Appendix B, Prop. 3.6, Table D.7 |
| `exp.exp3` | Monte Carlo prices and drags, Fourier validation | Section 6.1 |
| `exp.exp4` | Pricing error of P5 + G[3] against exact Fourier prices | Theorem 3.7, Table D.1 |
| `exp.exp5` | Leverage scaling of the smile and maturity correction | Theorem 4.1, Corollary 4.2 |
| `exp.exp6` | European and down-and-out drag | Section 5, Tables D.2-D.4 |
| `exp.exp7` | Lookback drag | Props. 5.5, Corollary 5.6, Tables D.2, D.5 |
| `exp.exp8` | Coupled-grid time-step refinement | Table D.6 |

## Setup

Python 3.12.

```bash
pip install -r requirements.txt
```

## Running

Run from the repository root.

```bash
python -m pytest
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
python -m exp.exp5
python -m exp.exp6
python -m exp.exp7
python -m exp.exp8
```

`./reproduce.sh` runs the same commands in this order. The order matters: `exp6`
and `exp7` read the Monte Carlo tables written by `exp3`, and `exp8` reads the
error tables written by `exp6` and `exp7`. All experiments run the paper's full
configuration (10^6 paths per parameter set, 4x10^6 paths per grid pair); the
Monte Carlo experiments use four worker processes. The run writes aggregate
tables (`.csv`) and figures (`.png`) to `results/`.

## Layout

- `src/` model definitions, closed forms, recurrence, multipliers, Fourier
  inversion, Monte Carlo engine, approximations; parameters in `src/config.py`
  and the values printed in the paper in `src/paper_values.py`
- `data/generate_synthetic.py` Brownian increments and bridge draws
- `exp/` one script per experiment
- `tests/` unit and experiment tests
