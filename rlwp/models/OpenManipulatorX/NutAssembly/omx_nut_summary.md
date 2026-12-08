# Results: omx_nut

| run | train episodes | late-train reward | late-train success | eval episodes | eval reward | eval success |
|---|---|---|---|---|---|---|
| OpenManipulatorX/NutAssembly/omx_nut_s0 | 699 | 176.91 | 82% | 100 | 214.23 ± 204.74 | 78% |
| OpenManipulatorX/NutAssembly/omx_nut_s1 | 699 | 715.35 | 92% | 100 | 669.67 ± 246.54 | 96% |
| OpenManipulatorX/NutAssembly/omx_nut_s2 | 699 | 716.07 | 94% | 100 | 680.90 ± 261.43 | 91% |
| **mean over 3 seeds** | | | | | 521.60 ± 217.39 | 88% ± 8% |

(late-train = last 50 training episodes, i.e. the final waypoint's bandit)

(evaluation with 20 optimiser restarts)
