# SAC (vanilla) on the OM-X, trained until it learns

Low-level actions every step (100 steps per episode), rlwp's environments.
Original hyperparameters. Stop rule: every 500 episodes the policy mean is evaluated on 50 episodes;
a run stops at 50% or after 20000 episodes (or is stopped early: omp_tools/finish_early.sh). Budget / final
evaluations: 100 episodes, seed 1000+s. Queue: omp_tools/run_baselines_queue.sh. Updated 2026-12-10 11:06:02.

| task | rlwp: episodes, eval success | SAC (vanilla) run | episodes trained | eval at rlwp's budget | learned (eval >= 50%) at episode | best periodic eval (episode) | last periodic eval | final eval, 100 episodes |
|---|---|---|---|---|---|---|---|---|
| Lift | 399, 94% | sac_long_lift_s0 | 8500 | 0% | **8500** | 82% (8500) | 82% | 81%, reward 71.6 |
|  |  | sac_long_lift_s1 | 12590 | 0% | not yet | 0% (500) | 0% | - |
|  |  | sac_long_lift_s2 | 12517 | 0% | not yet | 0% (500) | 0% | - |
| Stack (rel env) | 799, 100% | sac_long_stack_s0 | 11415 | 0% | not yet | 0% (500) | 0% | - |
|  |  | sac_long_stack_s1 | 11402 | 0% | no, stopped early at 11402 | 0% (500) | 0% | 0%, reward 2.8 |
|  |  | sac_long_stack_s2 | 11321 | 0% | not yet | 2% (8000) | 0% | - |
| NutAssembly | 699, 88% | sac_long_nut_s0 | 6084 | 0% | not yet | 0% (500) | 0% | - |
|  |  | sac_long_nut_s1 | 5726 | 0% | not yet | 0% (500) | 0% | - |
|  |  | sac_long_nut_s2 | 3613 | 0% | not yet | 0% (500) | 0% | - |
| PickPlace (can) | 999, 49% | sac_long_pickplace_s0 | 847 | - | not yet | 0% (500) | 0% | - |
|  |  | sac_long_pickplace_s1 | 605 | - | not yet | 0% (500) | 0% | - |
|  |  | sac_long_pickplace_s2 | 61 | - | not yet | - | - | - |
| Door | 599, 100% | sac_long_door_s0 | 72 | - | not yet | - | - | - |
|  |  | sac_long_door_s1 | 69 | - | not yet | - | - | - |
|  |  | sac_long_door_s2 | 69 | - | not yet | - | - | - |

