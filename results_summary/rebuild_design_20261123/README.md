# Corpus/replay/state screening — 2026-11-23

Development validation only. No final confirmation or historical test evaluation.
Do not compare these scores directly with the historical report or the synthetic v2 pilot.

Rebuild tables: `python scripts/summarize_rebuild_design.py`.
The script verifies COMPLETE hashes, 12 replay trials × 6 checkpoints × 20 workloads,
unique keys, workload pairing and identical capacity-pair outcomes at 10k steps.
The chosen endpoint is 60k, not the best point on each curve.

`replay_summary.csv`: mean and sample SD over three training-seed means;
each seed mean uses the same 20 fixed validation workloads.
No p-value, confidence interval or equivalence/superiority claim is attached to this screen.
`state_seed_means.csv`: DQN55 vs58 dimensions, buffer50k, same three seeds/hp/workloads.
`corpus_heuristic_means.csv`: ten workloads per dataset/case, four untuned diagnostic
heuristics. This does not replace tuning SelectedBaseline.

Decision: MQT remains primary; retain50k replay. The synthetic four-template corpus is
supplementary/engineering data. The58-dimensional adapter passed engineering checks but
scored lower than55 at the matched60k endpoint; it remains a candidate, not a demonstrated
performance improvement. The full600-slot/node observation is not the default.
Large replay buffers are not universally better;50k is a defensible default here, not a
proven global optimum. DQN50k has a slightly higher mean but higher training-seed SD in
this screen; do not claim universal stability.

The FIFO fixture compares identical action sequences: internal completions can change
queue-count observations without changing start/finish/reward when last-free times match.
This does not establish policy equivalence or a fully observed finite-precision MDP.

The MQT training pool has45236 rows but444 unique numeric feature signatures; source CSV
multiplicity is retained. Feature signatures are not proof of physical/QASM circuit identity.
Synthetic/MQT evaluations use different circuit groups and cannot be pooled into one score.
No new claim of hardware accuracy or untouched broad confirmation is made.

Sources and hashes: MANIFEST.json, DESIGN_SELECTION.json, original raw PROTOCOL/COMPLETE
files. First panel input hashes were recorded after the run and explicitly marked as an
addendum; subsequent replay trials and compact trial recorded hashes before training.
No historical result/checkpoint/protocol was rewritten. No staging or commit was performed.

Replay background: Fedus etal., ICML2020,
https://proceedings.mlr.press/v119/fedus20a.html (capacity effects depend on algorithm;
this paper does not establish scheduler-specific capacity50k).
