# SAC (vanilla) on the OM-X, trained until it learns

Low-level actions every step (100 steps per episode), rlwp's environments.
Original hyperparameters. Stop rule: every 500 episodes the policy mean is evaluated on 50 episodes;
a run stops at 50% or after 20000 episodes. Budget / final evaluations: 100 episodes, seed 1000+s.
Queue: omp_tools/run_baselines_queue.sh, code 008805f. Updated 2026-12-10 10:08:06.

| task | rlwp: episodes, eval success | SAC (vanilla) run | episodes trained | eval at rlwp's budget | learned (eval >= 50%) at episode | best periodic eval (episode) | last periodic eval | final eval, 100 episodes |
|---|---|---|---|---|---|---|---|---|
| Lift | 399, 94% | sac_long_lift_s0 | 8500 | 0% | **8500** | 82% (8500) | 82% | 81%, reward 71.6 |
|  |  | sac_long_lift_s1 | 12060 | 0% | not yet | 0% (500) | 0% | - |
|  |  | sac_long_lift_s2 | 11999 | 0% | not yet | 0% (500) | 0% | - |
| Stack (rel env) | 799, 100% | sac_long_stack_s0 | 10983 | 0% | not yet | 0% (500) | 0% | - |
|  |  | sac_long_stack_s1 | 10968 | 0% | not yet | 0% (500) | 0% | - |
|  |  | sac_long_stack_s2 | 10890 | 0% | not yet | 2% (8000) | 0% | - |
| NutAssembly | 699, 88% | sac_long_nut_s0 | 5599 | 0% | not yet | 0% (500) | 0% | - |
|  |  | sac_long_nut_s1 | 5239 | 0% | not yet | 0% (500) | 0% | - |
|  |  | sac_long_nut_s2 | 3110 | 0% | not yet | 0% (500) | 0% | - |
| PickPlace (can) | 999, 49% | sac_long_pickplace_s0 | 253 | - | not yet | - | - | - |

