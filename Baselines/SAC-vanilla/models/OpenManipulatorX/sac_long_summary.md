# SAC (vanilla) on the OM-X, trained until it learns

Low-level actions every step (100 steps per episode), original hyperparameters, rlwp's environments. Stop rule:
every 500 episodes the policy mean is evaluated on 50 episodes; stop at 50% or after 20000 episodes.
The evaluation at rlwp's budget and the final one: 100 episodes, seed 1000+s. Code: c88025f. Updated 2026-12-09 15:16:05.

| task | rlwp: episodes, eval success | SAC (vanilla) run | episodes trained | eval at rlwp's budget | learned (eval >= 50%) at episode | best periodic eval (episode) | last periodic eval | final eval, 100 episodes |
|---|---|---|---|---|---|---|---|---|
| Lift | 399, 94% | sac_long_lift_s0 | 5 | 0% | not yet | 0% (3) | 0% | - |
|  |  | sac_long_lift_s1 | 16 | - | not yet | - | - | - |
|  |  | sac_long_lift_s2 | 17 | - | not yet | - | - | - |
| Stack (rel env) | 799, 100% | sac_long_stack_s0 | 4 | 0% | not yet | 0% (3) | 0% | - |
|  |  | sac_long_stack_s1 | 15 | - | not yet | - | - | - |
|  |  | sac_long_stack_s2 | 13 | - | not yet | - | - | - |
| NutAssembly | 699, 88% | sac_long_nut_s0 | 14 | - | not yet | - | - | - |
|  |  | sac_long_nut_s1 | 13 | - | not yet | - | - | - |
|  |  | sac_long_nut_s2 | 13 | - | not yet | - | - | - |
| PickPlace (can) | 999, 49% | sac_long_pickplace_s0 | 16 | - | not yet | - | - | - |
|  |  | sac_long_pickplace_s1 | 14 | - | not yet | - | - | - |
|  |  | sac_long_pickplace_s2 | 13 | - | not yet | - | - | - |
| Door | 599, 100% | sac_long_door_s0 | 16 | - | not yet | - | - | - |
|  |  | sac_long_door_s1 | 17 | - | not yet | - | - | - |
|  |  | sac_long_door_s2 | 15 | - | not yet | - | - | - |

