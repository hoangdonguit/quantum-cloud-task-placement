#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
python_bin="${NT409_PYTHON:-/home/xuandong/miniforge3/envs/nt409-v2/bin/python}"
run_root="${NT409_CAMPAIGN_ROOT:-$repo/results/extensions_20261204_v3}"
cd "$repo"
exec "$python_bin" scripts/extension_v3/control.py "status" --root "$run_root"
