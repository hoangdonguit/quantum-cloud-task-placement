# Reduced extension results

One case (rate0.5/tasks60), five training seeds, 100 paired historical workloads. Previously exposed groups: retrospective exploratory evidence, not independent confirmation.

Tests use five training-seed mean differences, conditional on the workload panel. Crossed bootstrap resamples seed/workload axes of paired differences, 5000 draws; 95% CIs unadjusted. Holm families are queue1, MARL2, baseline4; not the historical Holm63. Not rejecting H0 is not equivalence. No superiority/general robustness claim from a mean alone.

Queue contrast compares separately trained PPO agents under different disciplines. Downtime is frozen FIFO PPO, with frozen and validation-retuned controls. Retuned controls are not zero-shot. MARL has shared local actors and centralized arbitration/critic; global-bid control shares the arbiter. Categorical differs in action factorization, parameter count and entropy dimension. All policies use deterministic evaluation as locked; bid arbitration was stochastic during training. Interpret fallback fractions explicitly.

Seed SD and SD of workload means are distinct. Heuristic training SD is absent, not zero-filled. These tables do not establish hardware validity or prospective test generalization. No additional training or model selection was performed.
