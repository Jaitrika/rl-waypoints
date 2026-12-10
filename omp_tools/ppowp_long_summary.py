#!/usr/bin/env python3
"""
Progress / result table of the long baseline runs (PPO-wp: omp_tools/train_ppowp_long.sh; vanilla PPO / SAC:
omp_tools/train_vanilla_long.sh with --models Baselines/<PPO|SAC>-vanilla/... --name <ppo|sac>_long): per run, episodes trained, whether and
when it reached the success threshold in its periodic evaluations, its best evaluation, and the final 100-episode
evaluation (eval.py), next to rlwp's episode budget and success.

    ../.venv/bin/python omp_tools/ppowp_long_summary.py [--name ppowp_long] [--out table.md]
"""
import argparse
import glob
import os
import pickle

import numpy as np

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PPO = os.path.join(REPO, "Baselines", "PPO-waypoints", "models", "OpenManipulatorX")
TASKS = [("Lift", "lift", "Lift", 399, "94%"), ("Stack (rel env)", "stack", "Stack", 799, "100%"),
         ("NutAssembly", "nut", "NutAssembly", 699, "88%"), ("PickPlace (can)", "pickplace", "PickPlace/can", 999, "49%"),
         ("Door", "door", "Door/without_latch", 599, "100%")]


def load(p):
    try:
        return pickle.load(open(p, "rb"))
    except Exception:  # missing, or being written right now
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="ppowp_long")
    ap.add_argument("--out")
    ap.add_argument("--threshold", default="50%")
    ap.add_argument("--models", default=PPO, help="models/OpenManipulatorX directory of the baseline")
    ap.add_argument("--label", default="PPO-wp", help="method name in the table header")
    args = ap.parse_args()
    lines = ["| task | rlwp: episodes, eval success | %s run | episodes trained | eval at rlwp's budget | learned (eval >= %s) "
             "at episode | best periodic eval (episode) | last periodic eval | final eval, 100 episodes |" % (args.label, args.threshold),
             "|---|---|---|---|---|---|---|---|---|"]
    for label, key, mdir, rl_ep, rl_sr in TASKS:
        dirs = sorted(glob.glob(os.path.join(args.models, mdir, "%s_%s_s[0-9]*" % (args.name, key))))
        for i, d in enumerate(dirs):
            tr, ev, evb = load(d + "/data.pkl"), load(d + "/eval_data.pkl"), load(d + "/eval_data_budget.pkl")
            budget = "%.0f%%" % (100 * np.mean(evb["success"])) if evb else "-"
            n = len(tr["reward"]) if tr else 0
            learned = tr.get("learned_at") if tr else None
            best = "%.0f%% (%d)" % (100 * tr["best_eval_success"], tr["best_eval_episode"]) if tr and "best_eval_success" in tr else "-"
            last = "%.0f%%" % (100 * tr["eval_success"][-1]) if tr and tr.get("eval_success") else "-"
            final = "%.0f%%, reward %.1f" % (100 * np.mean(ev["success"]), np.mean(ev["reward"])) if ev else "-"
            lines.append("| %s | %s | %s | %d | %s | %s | %s | %s | %s |" % (
                label if i == 0 else "", "%d, %s" % (rl_ep, rl_sr) if i == 0 else "", os.path.basename(d), n, budget,
                "**%d**" % learned if learned else
                ("no, stopped early at %d" % tr["stopped_early_at"]) if tr and tr.get("stopped_early_at") else
                ("no" if ev else "not yet"), best, last, final))
    txt = "\n".join(lines) + "\n"
    if args.out:
        open(args.out, "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
