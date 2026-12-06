#!/usr/bin/env bash
# Execute individual lines as needed; launch is idempotent while controller is live.
cd /home/xuandong/3_Quantum/Doan/quantum-cloud-task-placement
# Start/resume:
/home/xuandong/miniforge3/envs/nt409-v2/bin/python scripts/extension_v4/manage.py launch
# Status:
/home/xuandong/miniforge3/envs/nt409-v2/bin/python scripts/extension_v4/manage.py status
# Safe stop (run separately only when stopping):
# /home/xuandong/miniforge3/envs/nt409-v2/bin/python scripts/extension_v4/manage.py stop
