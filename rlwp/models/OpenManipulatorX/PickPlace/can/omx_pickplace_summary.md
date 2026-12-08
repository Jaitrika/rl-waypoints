# Results: omx_pickplace

| run | train episodes | late-train reward | late-train success | eval episodes | eval reward | eval success |
|---|---|---|---|---|---|---|
| OpenManipulatorX/PickPlace/can/omx_pickplace_s0 | 999 | 36.10 | 0% | 100 | 35.46 ± 3.18 | 0% |
| OpenManipulatorX/PickPlace/can/omx_pickplace_s1 | 999 | 116.57 | 48% | 100 | 144.75 ± 81.08 | 66% |
| OpenManipulatorX/PickPlace/can/omx_pickplace_s2 | 999 | 115.68 | 84% | 100 | 115.07 ± 39.98 | 82% |
| **mean over 3 seeds** | | | | | 98.43 ± 46.14 | 49% ± 35% |

(late-train = last 50 training episodes, i.e. the final waypoint's bandit)

(evaluation with 20 optimiser restarts)
