# PPO (vanilla) on the OM-X, trained until it learns

Low-level actions every step (100 steps per episode), rlwp's environments.
Original hyperparameters. Stop rule: every 500 episodes the policy mean is evaluated on 50 episodes;
a run stops at 50% or after 20000 episodes. Budget / final evaluations: 100 episodes, seed 1000+s.
Queue: omp_tools/run_baselines_queue.sh, code 008805f. Updated 2026-12-10 04:40:44.

| task | rlwp: episodes, eval success | PPO (vanilla) run | episodes trained | eval at rlwp's budget | learned (eval >= 50%) at episode | best periodic eval (episode) | last periodic eval | final eval, 100 episodes |
|---|---|---|---|---|---|---|---|---|
| Lift | 399, 94% | ppo_long_lift_s0 | 14233 | 0% | not yet | 0% (500) | 0% | - |
|  |  | ppo_long_lift_s1 | 14475 | 0% | not yet | 2% (6500) | 0% | - |
|  |  | ppo_long_lift_s2 | 9500 | 0% | **9500** | 52% (9500) | 52% | 60%, reward 60.3 |
| Stack (rel env) | 799, 100% | ppo_long_stack_s0 | 12330 | 0% | not yet | 0% (500) | 0% | - |
|  |  | ppo_long_stack_s1 | 11872 | 0% | not yet | 0% (500) | 0% | - |
|  |  | ppo_long_stack_s2 | 11636 | 0% | not yet | 0% (500) | 0% | - |

