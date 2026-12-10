"""Reproduction harness: evaluate one (method, task) cell with the authors' own
eval script, after fixing the global RNG seeds. Does not modify any model or
eval logic; it only seeds, runs the script, and converts the pickle it writes
into results/<method>_<task>.csv.

Usage: python repro/run_one.py <method> <task> [--seed 0] [--out results]
"""
import argparse
import csv
import os
import pickle
import random
import runpy
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_EVAL = 100

# Door variants: (run_num suffix for baselines, latch flag)
DOOR = {"Door-simple": ("without_latch", False), "Door-latch": ("with_latch", True)}
BASE_DIRS = {"SAC": "SAC-vanilla", "PPO": "PPO-vanilla", "SAC-wp": "SAC-waypoints", "PPO-wp": "PPO-waypoints"}
# Extra args per method, copied from each Baselines/<dir>/run.sh eval lines.
# SAC-waypoints' run.sh passes no --num_wp (script default 3); PPO run.sh files pass --num_wp 2.
BASE_EXTRA = {"SAC": [], "SAC-wp": [], "PPO": ["--num_wp", "2"], "PPO-wp": ["--num_wp", "2"]}
RESULT_FILE = {"SAC": "eval_reward.pkl", "SAC-wp": "eval_reward.pkl",
               "PPO": "eval_rewards.pkl", "PPO-wp": "eval_rewards.pkl"}


def spec(method, task):
    """Return (cwd, script, argv, result_pkl_path relative to cwd)."""
    obj = None
    if task.startswith("PickPlace"):
        obj = task.split("-")[1] if "-" in task else "bread"
    if method == "Ours":
        # Checkpoint folder under rlwp/models/<task>/; default "test" = the shipped weights.
        run = os.environ.get("OURS_RUN_NAME", "test")
        cwd = os.path.join(REPO, "rlwp")
        argv = ["main.py", "test=True", "render=False", f"run_name={run}",
                "hydra.run.dir=" + os.path.join(REPO, "repro", "hydra_out")]
        if task in DOOR:
            sub, latch = DOOR[task]
            argv += ["task=Door", f"task.env.use_latch={latch}"]
            res = f"models/Door/{sub}/{run}/eval_data.pkl"
        elif obj:
            argv += ["task=PickPlace", f"object={obj}"]
            res = f"models/PickPlace/{obj}/{run}/eval_data.pkl"
        else:
            argv += [f"task={task}"]
            res = f"models/{task}/{run}/eval_data.pkl"
        return cwd, "main.py", argv, res

    cwd = os.path.join(REPO, "Baselines", BASE_DIRS[method])
    extra = BASE_EXTRA[method]
    if task in DOOR:
        sub, latch = DOOR[task]
        run_num = f"{sub}_test"
        argv = ["eval_door.py", "--env", "Door", "--num_eval", str(N_EVAL), "--run_num", run_num] + extra
        if latch:
            argv.append("--use_latch")
        res = f"models/Door/{run_num}/{RESULT_FILE[method]}"
        return cwd, "eval_door.py", argv, res
    argv = ["eval.py", "--env", "PickPlace" if obj else task, "--num_eval", str(N_EVAL), "--run_num", "test"] + extra
    if obj:
        argv += ["--object", obj]
        res = f"models/PickPlace/{obj}/test/{RESULT_FILE[method]}"
    else:
        res = f"models/{task}/test/{RESULT_FILE[method]}"
    return cwd, "eval.py", argv, res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("method")
    p.add_argument("task")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=os.path.join(REPO, "results"))
    a = p.parse_args()
    a.out = os.path.abspath(a.out)  # resolve before chdir into the method's directory

    cwd, script, argv, res = spec(a.method, a.task)
    res_path = os.path.join(cwd, res)
    if os.path.exists(res_path):
        os.remove(res_path)  # never reuse a stale/shipped result

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    os.chdir(cwd)
    sys.path.insert(0, cwd)
    sys.argv = argv
    print(f"[repro] method={a.method} task={a.task} seed={a.seed} cwd={cwd} argv={argv}", flush=True)
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit:
        pass  # the authors' eval scripts end with exit()

    with open(res_path, "rb") as f:
        data = pickle.load(f)
    eps, rews = list(data["episode"]), [float(r) for r in data["reward"]]
    if len(rews) != N_EVAL:
        raise RuntimeError(f"expected {N_EVAL} episodes, got {len(rews)}")

    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, f"{a.method}_{a.task}.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "reward"])
        w.writerows(zip(eps, rews))
    print(f"[repro] wrote {out} n={len(rews)} mean={np.mean(rews):.4f}", flush=True)


if __name__ == "__main__":
    main()
