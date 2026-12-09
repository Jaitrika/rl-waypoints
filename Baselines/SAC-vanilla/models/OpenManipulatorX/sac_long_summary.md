# SAC (vanilla) on the OM-X, trained until it learns

Low-level actions every step (100 steps per episode), rlwp's environments.
Original hyperparameters. Stop rule: every 500 episodes the policy mean is evaluated on 50 episodes;
a run stops at 50% or after 20000 episodes. Budget / final evaluations: 100 episodes, seed 1000+s.
Queue: omp_tools/run_baselines_queue.sh, code 008805f. Updated 2026-12-09 15:59:45.

| task | rlwp: episodes, eval success | SAC (vanilla) run | episodes trained | eval at rlwp's budget | learned (eval >= 50%) at episode | best periodic eval (episode) | last periodic eval | final eval, 100 episodes |
|---|---|---|---|---|---|---|---|---|
| Lift | 399, 94% | sac_long_lift_s0 | 398 | - | not yet | - | - | - |
|  |  | sac_long_lift_s1 | 411 | 0% | not yet | - | - | - |
|  |  | sac_long_lift_s2 | 403 | 0% | not yet | - | - | - |
| Stack (rel env) | 799, 100% | sac_long_stack_s0 | 416 | - | not yet | - | - | - |
|  |  | sac_long_stack_s1 | 417 | - | not yet | - | - | - |
|  |  | sac_long_stack_s2 | 413 | - | not yet | - | - | - |

