#!/usr/bin/env bash
# Foreground terminal runner. Ctrl+C requests checkpoint-safe pause, never SIGKILL.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${NT409_PYTHON:=python}"
: "${NT409_RUN_ROOT:=results/rebuild_20261123_mqt_v3}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
"$NT409_PYTHON" scripts/rebuild_preflight.py --root "$NT409_RUN_ROOT"
"$NT409_PYTHON" scripts/rebuild_recover_artifacts.py --root "$NT409_RUN_ROOT"
"$NT409_PYTHON" -u scripts/rebuild.py run --root "$NT409_RUN_ROOT" --stage pilot --target 1000000 --jobs 2
"$NT409_PYTHON" scripts/rebuild.py status --root "$NT409_RUN_ROOT"
