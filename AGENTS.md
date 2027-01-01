# Guide to the repository

Replication of Lee and Park, "Volatility Drag in Short-Maturity Options on
Leveraged Exchange-Traded Funds" (arXiv:2612.49610). See `README.md` for the
experiments and `results/RESULTS.md` for the findings.

## Layout

- `src/` flat library modules; `config.py` holds every parameter,
  `paper_values.py` the numbers printed in the paper
- `data/generate_synthetic.py` the only source of random numbers
- `exp/exp1.py` ... `exp/exp8.py` experiment scripts
- `tests/` pytest suite
- `results/` aggregate tables and `.png` figures

## Commands

```bash
pip install -r requirements.txt
python -m pytest
python -m pytest -m "not market_data"   # same suite: no test needs market data
python -m exp.exp1        # likewise exp2 ... exp8
./reproduce.sh            # tests and all experiments in order
```

The experiment commands run the paper's full configuration; there is no reduced
mode. `exp6` and `exp7` need the tables of `exp3`, and `exp8` needs those of
`exp6` and `exp7`.

## Conventions

- Parameters only in `src/config.py`, each with its source.
- No market data and no API keys are used.
- Random streams are keyed by seed, experiment tag, parameter set, grid, batch
  and chunk, so results do not depend on the number of worker processes. The
  chunk size `MC_CHUNK_PATHS` is part of the stream definition.
- Tests live in `tests/` and run on small synthetic inputs.
- Code that prepares data goes in `data/`; an API key, if one is ever needed,
  belongs in an uncommitted `.env`.
- A rerun overwrites the files in `results/`; the numbers and verdicts in
  `results/RESULTS.md` must then be checked against the new files and updated by
  hand.
