# Pilot acceptance — completed27runs

All27runs completed1Msteps:27million training steps. No training rerun required by the artifact audit.

2700validation CSVs/270000rows checked;81milestone models hashed, loaded and each replayed on one validation workload. Recorded full100-workload reload checks from27workers all agree with latest checkpoint pointers.81parameter sets contain no NaN/Inf.

Validation means over3training seeds; each seed uses the same100validation workloads. These are budget-screening results, not final efficacy or evidence against SelectedBaseline.

| Case | Algorithm |100k|300k|1M|
|---|---|---:|---:|---:|
|base|DDQN3|0.605514|0.633728|0.645557|
|base|DQN|0.627076|0.642988|0.638711|
|base|PPO|0.581674|0.596851|0.602286|
|rate_r0.5|DDQN3|0.433217|0.442525|0.450885|
|rate_r0.5|DQN|0.424908|0.443385|0.454227|
|rate_r0.5|PPO|0.416368|0.419994|0.429122|
|tasks_t600|DDQN3|0.470636|0.547791|0.539830|
|tasks_t600|DQN|0.586034|0.543901|0.554383|
|tasks_t600|PPO|0.436295|0.437586|0.510521|

The preregistered common-budget rule selects1M. This does not mean1M is individually best for every group. DQN/tasks600 is higher at100k; DDQN3/tasks600 is higher at300k. Learning is nonmonotonic, not an artifact-integrity failure. Keep these outcomes; do not rerun to remove negative results.

Proceed with the unchanged full design:324tuning jobs,630main jobs,720auxiliary jobs. Tuning selects gamma/lr/etc using validation only; no current hyperparameter winner or final score exists.

No confirmation policy calls occurred in this audit. No source/config/protocol or historical result was rewritten.

Recheck command: `python scripts/audit_rebuild_pilot.py --root results/rebuild_20261123_mqt_v3 --out <new-audit-directory>`; do not rerun merely to duplicate valid evidence.
