# Results: omx_door

| run | train episodes | late-train reward | late-train success | eval episodes | eval reward | eval success |
|---|---|---|---|---|---|---|
| OpenManipulatorX/Door/without_latch/omx_door_s0 | 599 | 60.17 | 100% | 100 | 60.16 ± 0.12 | 100% |
| OpenManipulatorX/Door/without_latch/omx_door_s1 | 599 | 60.15 | 100% | 100 | 60.00 ± 0.51 | 100% |
| OpenManipulatorX/Door/without_latch/omx_door_s2 | 599 | 60.08 | 100% | 100 | 60.02 ± 0.48 | 100% |
| **mean over 3 seeds** | | | | | 60.06 ± 0.07 | 100% ± 0% |

(late-train = last 50 training episodes, i.e. the final waypoint's bandit)

(evaluation with 20 optimiser restarts)
