#!/usr/bin/env bash
# Run the tests and every experiment from the repository root.  The order matters:
# exp6 and exp7 read the Monte Carlo tables of exp3, exp8 reads those of exp6 and exp7.
set -euo pipefail
cd "$(dirname "$0")"

python -m pytest
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
python -m exp.exp5
python -m exp.exp6
python -m exp.exp7
python -m exp.exp8
