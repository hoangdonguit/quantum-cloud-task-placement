#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
python_bin="${NT409_PYTHON:-/home/xuandong/miniforge3/envs/nt409-v2/bin/python}"
run_root="${NT409_CAMPAIGN_ROOT:-$repo/results/extensions_20261204_v3}"
cd "$repo"
if [[ -f "$run_root/AUDIT_POINTER.json" ]]; then
  auditor="$repo/results_summary/extension_v3_audit_20261205_v1/audit_status.py"
  if "$python_bin" "$auditor" --root "$run_root" --is-complete; then
    echo "Campaign train/evaluation and saved-data audit are complete. No launch needed. Run status.sh for audited results."
    exit 0
  fi
fi
exec "$python_bin" scripts/extension_v3/control.py "launch" --root "$run_root"
