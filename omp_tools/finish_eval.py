#!/usr/bin/env python3
"""
Early finish of a vanilla PPO / SAC run of omp_tools/run_baselines_queue.sh (after its training process was stopped):
loads the run's last checkpoint (`models`, saved after every episode), runs the same final evaluation as a normal
finish (100 episodes, policy mean, numpy seed 1000 + seed -> eval_data.pkl) and marks data.pkl with stopped_early_at.

    ../.venv/bin/python omp_tools/finish_eval.py --method sac --task Stack_omx_rel --run sac_long_stack_s0 --seed 0

Run from the repository root; PickPlace needs --object can.
"""
import argparse
import os
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["ppo", "sac"], required=True)
    ap.add_argument("--task", required=True, help="rlwp task config, e.g. Stack_omx_rel")
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--object", default=None)
    ap.add_argument("--episodes", type=int, default=100)
    args = ap.parse_args()

    base = os.path.join(REPO, "Baselines", "PPO-vanilla" if args.method == "ppo" else "SAC-vanilla")
    sys.path.insert(0, base)
    sys.path.append(os.path.join(REPO, "Baselines"))
    os.chdir(base)
    import omx_vanilla as omx
    torch.set_num_threads(1)

    cfg = omx.load_task(args.task)
    save_name = omx.save_dir(cfg, args.run, args.object)
    data = pickle.load(open(save_name + "/data.pkl", "rb"))
    env = omx.make_env(cfg, args.object)
    obs = env.reset()
    state_dim = 3 + len(omx.get_objs(cfg["name"], obs, args.object))

    if args.method == "ppo":
        from PPO import PPO  # PPO-vanilla/PPO.py, main.py's hyperparameters
        agent = PPO(state_dim, 4, 0.0003, 0.001, 0.99, 80, 0.2, True, 0.1)
        agent.load(save_name + "/models")

        def act(state):
            with torch.no_grad():
                return agent.policy_old.actor(torch.FloatTensor(state)).cpu().numpy().flatten()
    else:
        try:
            import gymnasium as gym
        except ImportError:
            import gym
        from sac import SAC  # SAC-vanilla/sac.py, main.py's defaults
        hp = SimpleNamespace(gamma=0.99, tau=0.005, alpha=0.1, policy="Gaussian", target_update_interval=1,
                             cuda=False, hidden_size=256, lr=0.0003)
        agent = SAC(state_dim, gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float64), hp)
        agent.load_checkpoint(save_name + "/models", evaluate=True)

        def act(state):
            with torch.no_grad():
                return agent.policy.sample(torch.FloatTensor(state).unsqueeze(0))[2].cpu().numpy()[0]

    n = len(data["reward"])
    print("%s: stopped early after %d episodes; final evaluation of the last checkpoint" % (args.run, n), flush=True)
    a = SimpleNamespace(final_eval=args.episodes, seed=args.seed)
    omx.final_eval(save_name, env, cfg, act, a, args.object)
    data["stopped_early_at"] = n
    pickle.dump(data, open(save_name + "/data.pkl", "wb"))


if __name__ == "__main__":
    main()
