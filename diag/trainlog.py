"""Check 3: summarise the "Ours" training logs (rlwp/models/**/data.pkl) shipped in the tree.

Each entry is one training rollout's full-episode shaped reward (train.py: save_data['reward'].append(episode_reward)).
The log runs on across the waypoint-1 phase (50-step episodes) and the waypoint-2 phase (100-step episodes);
the 'episode' counter restarts at 0 for phase 2 (i_episode % epoch_wp). Only phase 2 is comparable to eval.
Usage: python diag/trainlog.py
"""
import csv
import os
import pickle
import sys

import numpy as np
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "repro"))
import analyze as A  # noqa: E402

PATH = {"Lift": "Lift/test", "Stack": "Stack/test", "NutAssembly": "NutAssembly/test", "PickPlace": "PickPlace/bread/test",
        "Door-simple": "Door/without_latch/test", "Door-latch": "Door/with_latch/test"}
CFG = {"Door-simple": "Door", "Door-latch": "Door"}

print("| Task | Phase | n | mean (all) | mean last 20 | mean last 50 | max | mean, ep ≥ averaging_noise_epoch (n) | Paper | Eval seeds 0–7(8): mean (min–max) |")
print("|---|---|---|---|---|---|---|---|---|---|")
for t, p in PATH.items():
    d = pickle.load(open(os.path.join(REPO, "rlwp/models", p, "data.pkl"), "rb"))
    ep, r = np.array(d["episode"]), np.array(d["reward"], float)
    b = [i for i in range(1, len(ep)) if ep[i] < ep[i - 1]][0]
    c = yaml.safe_load(open(os.path.join(REPO, "rlwp/cfg/task", CFG.get(t, t) + ".yaml")))["task"]
    ev = [A.load(A.seed_dir(s), "Ours", t).mean() for s in range(20) if A.load(A.seed_dir(s), "Ours", t) is not None]
    evs = f"{np.mean(ev):.2f} ({min(ev):.2f}–{max(ev):.2f})"
    for name, rr, ee in [("wp1 (50 steps)", r[:b], ep[:b]), ("wp2 (100 steps)", r[b:], ep[b:])]:
        nf = rr[ee >= c["averaging_noise_epoch"]]
        nfs = f"{nf.mean():.2f} ({len(nf)})" if len(nf) else "— (0)"
        print(f"| {t} | {name} | {len(rr)} | {rr.mean():.2f} | {rr[-20:].mean():.2f} | {rr[-50:].mean():.2f} | {rr.max():.2f} | {nfs} | "
              f"{A.paper(t, 'Ours')[0]:.2f} | {evs if name.startswith('wp2') else '—'} |")
    if t == "PickPlace":
        print(f"|  | (wp2 raw rewards: {np.round(r[b:], 2).tolist()}; config epoch_wp={c['epoch_wp']} so a full log would have {2 * c['epoch_wp'] - 1} entries, this one has {len(r)}) |||||||||")
