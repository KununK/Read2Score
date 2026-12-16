#!/usr/bin/env bash
# Offline aggregation. Requires all verified archives, the four reader arms and PTA fold outputs.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="/tmp/r2s-phase6-mpl"
export PYTHONDONTWRITEBYTECODE=1
py=experiments/math500_control/.venv/bin/python
phase6_run() { local action="$1"; shift; "$py" -B -u "experiments/phase6/$action.py" "$@"; }
"$py" -B -c "import json; assert json.load(open('data/phase6/hal/validation.json'))['all_source_sha256_verified']"
if [ "$#" -gt 0 ]; then
    phase6_run evaluate6 "$@"
    phase6_run stats6 "$@"
fi
phase6_run difficulty6
phase6_run runtime6
phase6_run runtime_extra
phase6_run runtime_ci
phase6_run stats6 assemble
phase6_run figures6
phase6_run recheck6 --workers 8
phase6_run report6
phase6_run audit6
python3 -B experiments/phase6/protect.py after
