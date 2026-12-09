Based on this repository:
https://github.com/nikhilbarhate99/PPO-PyTorch

Files to tune:
Change "main.py" based on your environment.
No need to change any other files.

## OpenMANIPULATOR-X (`--task`)

`main.py` / `eval.py --task <rlwp task config>` run this baseline (PPO-wp in the paper) on the OM-X tasks of
`rlwp/cfg/task/` (Lift_omx, Stack_omx_rel, NutAssembly_omx, PickPlace_omx with `--object can`, Door_omx). Without
`--task` the scripts behave exactly as before (Panda).

    cd Baselines/PPO-waypoints
    python main.py --task Stack_omx_rel --run_num ppowp_stack_rel_s0 --seed 0      # rlwp's episode budget (799)
    python eval.py --task Stack_omx_rel --run_num ppowp_stack_rel_s0 --seed 1000   # 100 episodes, policy mean

What `--task` takes from rlwp (`omx.py`), so both methods face the same task: the environment (robot, controller,
env_kwargs), the turn phase of object-relative configs, rlwp's per-step controller (10 * error, gripper phase,
lift_first) and the waypoint bounds (workspace box + reach ring). The policy's tanh output is mapped onto that box
(the original adds it to the start position in metres, +-1 m, beyond the OM-X's reach). Other changes, only with
`--task`: 2 waypoints and rlwp's episode count by default, a seed, the return ends at each episode's last waypoint,
success is logged, and evaluation uses the policy mean (`--stochastic` for the original sampling). PPO and its
hyperparameters are unchanged. All tasks, 3 seeds, comparison and git push: `omp_tools/train_ppowp_detached.sh`.
