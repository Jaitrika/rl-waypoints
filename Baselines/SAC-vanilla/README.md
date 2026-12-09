Based on this repository:
https://github.com/pranz24/pytorch-soft-actor-critic

Files to tune:
Change "main.py" based on your environment.
No need to change any other files.

## OpenMANIPULATOR-X (`--task`)

`main.py --task <rlwp task config>` (Lift_omx, Stack_omx_rel, NutAssembly_omx, PickPlace_omx with `--object can`,
Door_omx) trains this baseline (PPO / SAC in the paper: low-level actions every step) on the OM-X, in rlwp's environment
(robot, controller, env_kwargs, turn phase; `../omx_vanilla.py`). The action is the original one ([dx, dy, dz, gripper]
in [-1, 1], 5 cm per step at most on the OM-X), episodes are rlwp's 100 steps. With `--task` only: a seed, the episode's
last step ends the return, success is logged, a checkpoint + 100-episode evaluation at rlwp's episode budget
(`--budget_episode`, eval_data_budget.pkl), periodic evaluations of the policy mean with a stop rule
(`--eval_every`, `--stop_success`) and a final 100-episode evaluation (eval_data.pkl). Without `--task` nothing changes.
All tasks, 3 seeds, both methods, git push: `omp_tools/train_vanilla_long.sh`.
