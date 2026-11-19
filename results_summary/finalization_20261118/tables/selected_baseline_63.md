| case | algo | baseline | m | lambda | baseline_score | score_mean | diff | p_holm_seed_conditional | label |
|---|---|---|---|---|---|---|---|---|---|
| base | PPO | GreedyScoreTuned_m3.0_l0.0 | 3.0 | 0.0 | 0.762967 | 0.754120 | -0.008847 | 0.105413 | Chưa bác bỏ H0 |
| base | DQN | GreedyScoreTuned_m3.0_l0.0 | 3.0 | 0.0 | 0.762967 | 0.762462 | -0.000505 | 1.000000 | Chưa bác bỏ H0 |
| base | DDQN3 | GreedyScoreTuned_m3.0_l0.0 | 3.0 | 0.0 | 0.762967 | 0.759137 | -0.003830 | 0.453035 | Chưa bác bỏ H0 |
| interaction_overload | PPO | HybridFidelityQueue |  |  | -0.594252 | -0.617424 | -0.023172 | 1.000000 | Chưa bác bỏ H0 |
| interaction_overload | DQN | HybridFidelityQueue |  |  | -0.594252 | -0.609728 | -0.015477 | 1.000000 | Chưa bác bỏ H0 |
| interaction_overload | DDQN3 | HybridFidelityQueue |  |  | -0.594252 | -0.588081 | 0.006171 | 1.000000 | Chưa bác bỏ H0 |
| interaction_wide_busy | PPO | HybridEfficiencyRatio |  |  | -1.426325 | -1.397654 | 0.028671 | 1.000000 | Chưa bác bỏ H0 |
| interaction_wide_busy | DQN | HybridEfficiencyRatio |  |  | -1.426325 | -1.566873 | -0.140548 | 0.000408 | Thua |
| interaction_wide_busy | DDQN3 | HybridEfficiencyRatio |  |  | -1.426325 | -1.541774 | -0.115449 | 0.000378 | Thua |
| nodes_n10 | PPO | GreedyScoreTuned_m2.0_l0.25 | 2.0 | 0.25 | 0.818438 | 0.793651 | -0.024788 | 0.000378 | Thua |
| nodes_n10 | DQN | GreedyScoreTuned_m2.0_l0.25 | 2.0 | 0.25 | 0.818438 | 0.805982 | -0.012457 | 0.177796 | Chưa bác bỏ H0 |
| nodes_n10 | DDQN3 | GreedyScoreTuned_m2.0_l0.25 | 2.0 | 0.25 | 0.818438 | 0.804367 | -0.014072 | 0.032876 | Thua |
| nodes_n3 | PPO | HybridEfficiencyRatio |  |  | 0.588362 | 0.583637 | -0.004725 | 0.017231 | Thua |
| nodes_n3 | DQN | HybridEfficiencyRatio |  |  | 0.588362 | 0.591530 | 0.003168 | 1.000000 | Chưa bác bỏ H0 |
| nodes_n3 | DDQN3 | HybridEfficiencyRatio |  |  | 0.588362 | 0.582348 | -0.006013 | 0.289798 | Chưa bác bỏ H0 |
| rate_r0.05 | PPO | GreedyScoreTuned_m1.5_l2.0 | 1.5 | 2.0 | 0.901403 | 0.894326 | -0.007077 | 0.270235 | Chưa bác bỏ H0 |
| rate_r0.05 | DQN | GreedyScoreTuned_m1.5_l2.0 | 1.5 | 2.0 | 0.901403 | 0.895536 | -0.005867 | 0.189629 | Chưa bác bỏ H0 |
| rate_r0.05 | DDQN3 | GreedyScoreTuned_m1.5_l2.0 | 1.5 | 2.0 | 0.901403 | 0.897221 | -0.004182 | 0.520441 | Chưa bác bỏ H0 |
| rate_r0.1 | PPO | GreedyScoreTuned_m2.0_l2.0 | 2.0 | 2.0 | 0.864384 | 0.855768 | -0.008616 | 0.001863 | Thua |
| rate_r0.1 | DQN | GreedyScoreTuned_m2.0_l2.0 | 2.0 | 2.0 | 0.864384 | 0.859212 | -0.005172 | 0.520441 | Chưa bác bỏ H0 |
| rate_r0.1 | DDQN3 | GreedyScoreTuned_m2.0_l2.0 | 2.0 | 2.0 | 0.864384 | 0.858806 | -0.005578 | 0.137761 | Chưa bác bỏ H0 |
| rate_r0.5 | PPO | GreedyScoreTuned_m1.0_l2.0 | 1.0 | 2.0 | 0.572367 | 0.563058 | -0.009309 | 0.017231 | Thua |
| rate_r0.5 | DQN | GreedyScoreTuned_m1.0_l2.0 | 1.0 | 2.0 | 0.572367 | 0.579788 | 0.007421 | 0.002099 | Thắng |
| rate_r0.5 | DDQN3 | GreedyScoreTuned_m1.0_l2.0 | 1.0 | 2.0 | 0.572367 | 0.580219 | 0.007852 | 0.011485 | Thắng |
| rate_r1.0 | PPO | GreedyScoreTuned_m1.0_l2.0 | 1.0 | 2.0 | 0.486907 | 0.472098 | -0.014809 | 0.270235 | Chưa bác bỏ H0 |
| rate_r1.0 | DQN | GreedyScoreTuned_m1.0_l2.0 | 1.0 | 2.0 | 0.486907 | 0.489196 | 0.002289 | 1.000000 | Chưa bác bỏ H0 |
| rate_r1.0 | DDQN3 | GreedyScoreTuned_m1.0_l2.0 | 1.0 | 2.0 | 0.486907 | 0.487472 | 0.000566 | 1.000000 | Chưa bác bỏ H0 |
| reward_legacy | PPO | GreedyScoreTuned_m1.0_l0.5 | 1.0 | 0.5 | 0.780957 | 0.784213 | 0.003255 | 1.000000 | Chưa bác bỏ H0 |
| reward_legacy | DQN | GreedyScoreTuned_m1.0_l0.5 | 1.0 | 0.5 | 0.780957 | 0.796514 | 0.015557 | 0.042653 | Thắng |
| reward_legacy | DDQN3 | GreedyScoreTuned_m1.0_l0.5 | 1.0 | 0.5 | 0.780957 | 0.788108 | 0.007151 | 0.108571 | Chưa bác bỏ H0 |
| reward_linear | PPO | GreedyScoreTuned_m3.0_l0.5 | 3.0 | 0.5 | 0.794792 | 0.785016 | -0.009776 | 0.270235 | Chưa bác bỏ H0 |
| reward_linear | DQN | GreedyScoreTuned_m3.0_l0.5 | 3.0 | 0.5 | 0.794792 | 0.794856 | 0.000064 | 1.000000 | Chưa bác bỏ H0 |
| reward_linear | DDQN3 | GreedyScoreTuned_m3.0_l0.5 | 3.0 | 0.5 | 0.794792 | 0.790715 | -0.004077 | 0.297092 | Chưa bác bỏ H0 |
| steps_s20k | PPO | GreedyScoreTuned_m3.0_l0.0 | 3.0 | 0.0 | 0.762967 | 0.736723 | -0.026244 | 0.000924 | Thua |
| steps_s20k | DQN | GreedyScoreTuned_m3.0_l0.0 | 3.0 | 0.0 | 0.762967 | 0.756466 | -0.006501 | 0.664721 | Chưa bác bỏ H0 |
| steps_s20k | DDQN3 | GreedyScoreTuned_m3.0_l0.0 | 3.0 | 0.0 | 0.762967 | 0.757448 | -0.005519 | 0.064623 | Chưa bác bỏ H0 |
| steps_s300k | PPO | GreedyScoreTuned_m3.0_l0.0 | 3.0 | 0.0 | 0.762967 | 0.756126 | -0.006841 | 0.520441 | Chưa bác bỏ H0 |
| steps_s300k | DQN | GreedyScoreTuned_m3.0_l0.0 | 3.0 | 0.0 | 0.762967 | 0.764881 | 0.001914 | 1.000000 | Chưa bác bỏ H0 |
| steps_s300k | DDQN3 | GreedyScoreTuned_m3.0_l0.0 | 3.0 | 0.0 | 0.762967 | 0.763034 | 0.000067 | 1.000000 | Chưa bác bỏ H0 |
| steps_s50k | PPO | GreedyScoreTuned_m3.0_l0.0 | 3.0 | 0.0 | 0.762967 | 0.745719 | -0.017248 | 0.030404 | Thua |
| steps_s50k | DQN | GreedyScoreTuned_m3.0_l0.0 | 3.0 | 0.0 | 0.762967 | 0.763514 | 0.000547 | 1.000000 | Chưa bác bỏ H0 |
| steps_s50k | DDQN3 | GreedyScoreTuned_m3.0_l0.0 | 3.0 | 0.0 | 0.762967 | 0.760811 | -0.002156 | 0.270235 | Chưa bác bỏ H0 |
| tasks_t120 | PPO | GreedyScoreTuned_m6.0_l0.5 | 6.0 | 0.5 | 0.744909 | 0.722255 | -0.022654 | 0.001028 | Thua |
| tasks_t120 | DQN | GreedyScoreTuned_m6.0_l0.5 | 6.0 | 0.5 | 0.744909 | 0.744841 | -0.000068 | 1.000000 | Chưa bác bỏ H0 |
| tasks_t120 | DDQN3 | GreedyScoreTuned_m6.0_l0.5 | 6.0 | 0.5 | 0.744909 | 0.735006 | -0.009904 | 0.311451 | Chưa bác bỏ H0 |
| tasks_t20 | PPO | GreedyScore |  |  | 0.811140 | 0.805122 | -0.006018 | 0.011485 | Thua |
| tasks_t20 | DQN | GreedyScore |  |  | 0.811140 | 0.798305 | -0.012835 | 0.005754 | Thua |
| tasks_t20 | DDQN3 | GreedyScore |  |  | 0.811140 | 0.799343 | -0.011797 | 0.029338 | Thua |
| tasks_t300 | PPO | GreedyScoreTuned_m6.0_l0.0 | 6.0 | 0.0 | 0.740647 | 0.701153 | -0.039494 | 0.000000 | Thua |
| tasks_t300 | DQN | GreedyScoreTuned_m6.0_l0.0 | 6.0 | 0.0 | 0.740647 | 0.727532 | -0.013114 | 0.034732 | Thua |
| tasks_t300 | DDQN3 | GreedyScoreTuned_m6.0_l0.0 | 6.0 | 0.0 | 0.740647 | 0.714212 | -0.026435 | 0.019341 | Thua |
| tasks_t600 | PPO | GreedyScoreTuned_m6.0_l0.0 | 6.0 | 0.0 | 0.734643 | 0.695591 | -0.039052 | 0.000000 | Thua |
| tasks_t600 | DQN | GreedyScoreTuned_m6.0_l0.0 | 6.0 | 0.0 | 0.734643 | 0.704626 | -0.030017 | 0.015899 | Thua |
| tasks_t600 | DDQN3 | GreedyScoreTuned_m6.0_l0.0 | 6.0 | 0.0 | 0.734643 | 0.704709 | -0.029934 | 0.001521 | Thua |
| width_w07 | PPO | GreedyScore |  |  | 0.984128 | 0.980275 | -0.003853 | 0.520441 | Chưa bác bỏ H0 |
| width_w07 | DQN | GreedyScore |  |  | 0.984128 | 0.978784 | -0.005343 | 1.000000 | Chưa bác bỏ H0 |
| width_w07 | DDQN3 | GreedyScore |  |  | 0.984128 | 0.974822 | -0.009306 | 0.270235 | Chưa bác bỏ H0 |
| width_w16 | PPO | GreedyScoreTuned_m2.0_l0.0 | 2.0 | 0.0 | 0.930590 | 0.923771 | -0.006819 | 0.289798 | Chưa bác bỏ H0 |
| width_w16 | DQN | GreedyScoreTuned_m2.0_l0.0 | 2.0 | 0.0 | 0.930590 | 0.923113 | -0.007477 | 0.062018 | Chưa bác bỏ H0 |
| width_w16 | DDQN3 | GreedyScoreTuned_m2.0_l0.0 | 2.0 | 0.0 | 0.930590 | 0.924663 | -0.005927 | 0.068076 | Chưa bác bỏ H0 |
| width_w50 | PPO | GreedyScoreTuned_m1.5_l1.0 | 1.5 | 1.0 | -0.725642 | -0.744181 | -0.018539 | 0.011069 | Thua |
| width_w50 | DQN | GreedyScoreTuned_m1.5_l1.0 | 1.5 | 1.0 | -0.725642 | -0.743500 | -0.017858 | 0.008178 | Thua |
| width_w50 | DDQN3 | GreedyScoreTuned_m1.5_l1.0 | 1.5 | 1.0 | -0.725642 | -0.738893 | -0.013251 | 0.003211 | Thua |