#!/usr/bin/env bash
set -euo pipefail
# Run from restored repo. Requires network + CPython3.12/venv and pip.
cd "$(dirname "$0")/.."
: "${NT409_PYTHON:=python3.12}"
: "${NT409_ENV:=$PWD/.venv}"
if [[ -e "$NT409_ENV" ]]; then echo 'Refuse existing environment path' >&2; exit 1; fi
"$NT409_PYTHON" -m venv "$NT409_ENV"
"$NT409_ENV/bin/python" -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
"$NT409_ENV/bin/python" -m pip install -r results_summary/release_20261118/fresh_environment_freeze.txt
"$NT409_ENV/bin/python" -m pip check
# Verified freeze is a record of this platform; other OS/Python may need compatible wheels.
