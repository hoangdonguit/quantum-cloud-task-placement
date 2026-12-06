# High-load v4: rate 1 task/s, 600 tasks/episode

Separate exploratory extension after v3 results. All six cells and 10 seeds, fixed 500,096 steps. Same training seeds and circuit-group pools as v3, arrival changed. This is not blind new-circuit confirmation. No architecture or reward changes. Local bids are shared-parameter local actors with centralized critic and uniform centralized arbiter, not MAPPO.

## Question
Does higher arrival load change the FIFO/SJF, downtime adaptation and local/global/categorical contrasts? Add one previously unmeasured condition, not more samples selected to reverse a negative result.

## Design and deadline
60 trajectories, same seed grid 5400-5409. Milestones49152/250112/500096 on same trajectory. Final budget fixed from timing before scoring, not chosen after inspecting confirmation. Validation selects heuristic separately in FIFO/SJF/downtime.500paired workloads,3random-policy repeats averaged first. New Holm families1queue/1adaptation/2cooperative/8baseline, distinct from v3 and historical main. CI95% crossed seed/workload bootstrap5000, unadjusted. Practical absolute delta threshold0.005 both signs.

Six workers with one BLAS/Torch thread each. Six-hour deadline begins on actual run launch; training cutoff4.4h, leaving1.6h for evaluation/analysis. If insufficient, preserve checkpoints/raw and label partial. Resume uses same original deadline; never silently reset time. Probe6x4096steps completed and15unit tests passed. Validation-only episode timing0.24-0.33s. Estimated4-5.5h, not guaranteed.

## Operations
Use scripts/extension_v4/manage.py launch/status/stop with nt409-v2 Python. Controller.log records errors; CURRENT.json records actual per-phase progress. The inherited internal STATUS.md has a v3 hardcoded denominator180; do not use it for this60-model study. manage.py status reports the correct denominator60. Stop is checkpoint-safe; wait for controller exit before shutdown. Old campaign and DOCX/PDF remain untouched.

## Review gate
RESULTS_CHECK.json indicates computed output pending independent review, not release approval. Audit full grid, checkpoint hashes, paired fingerprints and statistics before incorporating into report. Negative/unresolved results remain in output.

## Resource revision before scoring
The1M plan was stopped during baseline validation because extrapolated training6.32h plus evaluation1.42h exceeded six hours. This new root uses fresh coherent60-model cohort at500096steps. No confirmation scoring from cancelled plan. Approx3.16htrain+1.42hevaluation compute, plus overhead. This differs in budget from v3, so do not isolate the causal effect of arrival rate by direct v3/v4 score comparison. Within-cohort comparisons remain paired and budget-matched.
