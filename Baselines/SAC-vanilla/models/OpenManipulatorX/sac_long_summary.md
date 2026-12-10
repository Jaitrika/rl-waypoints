# SAC (vanilla) on the OM-X, trained until it learns

Low-level actions every step (100 steps per episode), rlwp's environments.
Original hyperparameters. Stop rule: every 500 episodes the policy mean is evaluated on 50 episodes;
a run stops at 50% or after 20000 episodes. Budget / final evaluations: 100 episodes, seed 1000+s.
Queue: omp_tools/run_baselines_queue.sh, code 008805f. Updated 2026-12-10 09:46:25.

| task | rlwp: episodes, eval success | SAC (vanilla) run | episodes trained | eval at rlwp's budget | learned (eval >= 50%) at episode | best periodic eval (episode) | last periodic eval | final eval, 100 episodes |
|---|---|---|---|---|---|---|---|---|
| Lift | 399, 94% | sac_long_lift_s0 | 8500 | 0% | **8500** | 82% (8500) | 82% | 81%, reward 71.6 |
|  |  | sac_long_lift_s1 | 11868 | 0% | not yet | 0% (500) | 0% | - |
|  |  | sac_long_lift_s2 | 11793 | 0% | not yet | 0% (500) | 0% | - |
| Stack (rel env) | 799, 100% | sac_long_stack_s0 | 10779 | 0% | not yet | 0% (500) | 0% | - |
|  |  | sac_long_stack_s1 | 10763 | 0% | not yet | 0% (500) | 0% | - |
|  |  | sac_long_stack_s2 | 10686 | 0% | not yet | 2% (8000) | 0% | - |
| NutAssembly | 699, 88% | sac_long_nut_s0 | 5431 | 0% | not yet | 0% (500) | 0% | - |
|  |  | sac_long_nut_s1 | 5034 | 0% | not yet | 0% (500) | 0% | - |
|  |  | sac_long_nut_s2 | 2927 | 0% | not yet | 0% (500) | 0% | - |

