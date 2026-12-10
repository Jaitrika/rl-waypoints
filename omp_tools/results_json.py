#!/usr/bin/env python3
"""
Collects the OM-X training / evaluation results (rlwp and, once trained, the PPO-wp baseline) into one JSON file for
plots: per run group, the per-seed evaluation numbers and the training curves (rolling mean over the seeds' episodes).

    ../.venv/bin/python omp_tools/results_json.py --out results.json

Reads rlwp/models/OpenManipulatorX/<task>/<name>_s<seed>/{data,eval_data}.pkl and
Baselines/{PPO,SAC}-waypoints/models/OpenManipulatorX/<task>/<name>_s<seed>/{data,eval_data}.pkl (same file layout).
"""
import argparse
import glob
import json
import os
import pickle

import numpy as np

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RLWP = os.path.join(REPO, "rlwp", "models", "OpenManipulatorX")
PPO = os.path.join(REPO, "Baselines", "PPO-waypoints", "models", "OpenManipulatorX")
SACWP = os.path.join(REPO, "Baselines", "SAC-waypoints", "models", "OpenManipulatorX")
PPOV = os.path.join(REPO, "Baselines", "PPO-vanilla", "models", "OpenManipulatorX")
SACV = os.path.join(REPO, "Baselines", "SAC-vanilla", "models", "OpenManipulatorX")

# (group id, method, task label, models dir, run name, episodes per waypoint, note)
GROUPS = [
    ("lift_v2", "rlwp", "Lift", RLWP + "/Lift", "omx_lift_v2", 200, "Lift_omx, current model"),
    ("lift_v1", "rlwp", "Lift", RLWP + "/Lift", "omx_lift", 200, "Lift_omx, first version"),
    ("stack_rel", "rlwp", "Stack", RLWP + "/Stack", "omx_stack_rel", 400, "Stack_omx_rel, object-relative waypoints"),
    ("stack_v4", "rlwp", "Stack", RLWP + "/Stack", "omx_stack_v4", 400, "Stack_omx, absolute waypoints, ring landing area"),
    ("stack_v3", "rlwp", "Stack", RLWP + "/Stack", "omx_stack_v3", 300, "Stack_omx_v3"),
    ("stack_v1", "rlwp", "Stack", RLWP + "/Stack", "omx_stack", 300, "first OM-X Stack"),
    ("nut", "rlwp", "NutAssembly", RLWP + "/NutAssembly", "omx_nut", 350, "NutAssembly_omx"),
    ("pickplace", "rlwp", "PickPlace (can)", RLWP + "/PickPlace/can", "omx_pickplace", 500, "PickPlace_omx, can"),
    ("door", "rlwp", "Door", RLWP + "/Door/without_latch", "omx_door", 300, "Door_omx, no latch"),
    ("ppo_lift", "ppo-wp", "Lift", PPO + "/Lift", "ppowp_lift", None, "PPO-wp baseline, Lift_omx"),
    ("ppo_stack_rel", "ppo-wp", "Stack", PPO + "/Stack", "ppowp_stack_rel", None, "PPO-wp baseline, Stack_omx_rel env"),
    ("ppo_nut", "ppo-wp", "NutAssembly", PPO + "/NutAssembly", "ppowp_nut", None, "PPO-wp baseline, NutAssembly_omx"),
    ("ppo_pickplace", "ppo-wp", "PickPlace (can)", PPO + "/PickPlace/can", "ppowp_pickplace", None, "PPO-wp baseline, PickPlace_omx, can"),
    ("ppo_door", "ppo-wp", "Door", PPO + "/Door/without_latch", "ppowp_door", None, "PPO-wp baseline, Door_omx, no latch"),
    ("sacwp_lift", "sac-wp", "Lift", SACWP + "/Lift", "sacwp_lift", None, "SAC-wp baseline, Lift_omx"),
    ("sacwp_stack_rel", "sac-wp", "Stack", SACWP + "/Stack", "sacwp_stack_rel", None, "SAC-wp baseline, Stack_omx_rel env"),
]
# vanilla PPO / SAC (omp_tools/train_vanilla_long.sh): the checkpoint + evaluation at rlwp's episode budget, taken from
# the long until-learned runs (data_budget.pkl / eval_data_budget.pkl)
_VTASKS = [("lift", "Lift", "Lift"), ("stack", "Stack", "Stack"), ("nut", "NutAssembly", "NutAssembly"),
           ("pickplace", "PickPlace (can)", "PickPlace/can"), ("door", "Door", "Door/without_latch")]
for _m, _root, _lab in (("ppo", PPOV, "PPO (vanilla)"), ("sac", SACV, "SAC (vanilla)")):
    for _k, _task, _dir in _VTASKS:
        GROUPS.append(("%sv_%s" % (_m, _k), _m, _task, _root + "/" + _dir, "%s_long_%s" % (_m, _k), None,
                       "%s baseline at rlwp's episode budget" % _lab))
FILES = {g[0]: ("data_budget.pkl", "eval_data_budget.pkl") for g in GROUPS if g[1] in ("ppo", "sac")}
LABELS = {"rlwp": "rlwp", "ppo-wp": "PPO-wp", "sac-wp": "SAC-wp", "ppo": "PPO (vanilla)", "sac": "SAC (vanilla)"}
# rlwp run vs the baselines on the same task config (comparison table)
PAIRS = [("Lift", "Lift_omx", "lift_v2", "ppo_lift", "sacwp_lift", "ppov_lift", "sacv_lift"),
         ("Stack", "Stack_omx_rel", "stack_rel", "ppo_stack_rel", "sacwp_stack_rel", "ppov_stack", "sacv_stack"),
         ("NutAssembly", "NutAssembly_omx", "nut", "ppo_nut", "ppov_nut", "sacv_nut"),
         ("PickPlace (can)", "PickPlace_omx", "pickplace", "ppo_pickplace", "ppov_pickplace", "sacv_pickplace"),
         ("Door", "Door_omx", "door", "ppo_door", "ppov_door", "sacv_door"),
]


def rolling(x, w):
    x = np.asarray(x, dtype=float)
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty(len(x))
    for i in range(len(x)):
        a = max(0, i - w + 1)
        out[i] = (c[i + 1] - c[a]) / (i + 1 - a)
    return out


def load(p):
    return pickle.load(open(p, "rb")) if os.path.exists(p) else None


def write_compare(groups, path):
    by = {g["id"]: g for g in groups}

    def cells(g):
        if g is None:
            return ["-"] * 5
        ev = [s for s in g["seeds"] if "eval_success" in s]
        ts = g.get("train_success", {}).get("mean")
        return [str(g["seeds"][0].get("train_episodes", "-")),
                " / ".join("%.0f%%" % (100 * s["eval_success"]) for s in ev) or "-",
                "**%.0f%% ± %.0f%%**" % (100 * g["eval_success_mean"], 100 * g["eval_success_sd"]) if ev else "-",
                "%.2f ± %.2f" % (g["eval_reward_mean"], g["eval_reward_sd"]) if ev else "-",
                "%.0f%%" % (100 * ts[-1]) if ts else "-"]

    lines = ["# rlwp vs the baselines on the OpenMANIPULATOR-X (simulation)", "",
             "Same task config (environment, controller), same number of training episodes, 3 seeds each, evaluation over "
             "100 episodes with seeds 1000-1002. rlwp: 20 optimiser restarts; baselines: the policy mean. PPO-wp and SAC-wp "
             "also have rlwp's waypoint bounds; vanilla PPO / SAC act every step (100 steps), numbers from their long runs' checkpoint "
             "at this episode count. '-' = not trained yet.", "",
             "| task | config | method | train episodes | eval success per seed | eval success (mean ± sd over seeds) "
             "| eval reward (mean ± sd over seeds) | train success, last 25 episodes |", "|---|---|---|---|---|---|---|---|"]
    meth = {g[0]: g[1] for g in GROUPS}
    for task, cfg, *ids in PAIRS:
        for j, gid in enumerate(ids):
            label = "rlwp (%s)" % by[gid]["name"] if j == 0 and gid in by else LABELS[meth[gid]]
            lines.append("| %s | %s | %s | %s |" % (task if j == 0 else "", cfg if j == 0 else "", label,
                                                    " | ".join(cells(by.get(gid)))))
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=25, help="rolling window (episodes) of the training curves")
    ap.add_argument("--every", type=int, default=2, help="keep every n-th episode of the curves")
    ap.add_argument("--compare-md", help="also write the rlwp vs PPO-wp comparison table (markdown) here")
    ap.add_argument("--page", help="also write the results page (omp_tools/results_page.html with the data inlined) here")
    args = ap.parse_args()

    out = []
    for gid, method, task, mdir, name, epoch_wp, note in GROUPS:
        dirs = sorted(glob.glob(os.path.join(mdir, name + "_s[0-9]*")))
        seeds = []
        for d in dirs:
            ftr, fev = FILES.get(gid, ("data.pkl", "eval_data.pkl"))
            tr, ev = load(d + "/" + ftr), load(d + "/" + fev)
            if tr is None and ev is None:
                continue
            s = {"seed": os.path.basename(d)}
            if tr:
                s["train_episodes"] = len(tr["reward"])
                s["train_reward"] = rolling(tr["reward"], args.window)
                s["train_success"] = rolling(np.array(tr.get("success", [0] * len(tr["reward"])), float), args.window)
            if ev:
                s["eval_reward"] = float(np.mean(ev["reward"]))
                s["eval_reward_sd"] = float(np.std(ev["reward"]))
                s["eval_success"] = float(np.mean(ev.get("success", [np.nan])))
                s["eval_episodes"] = len(ev["reward"])
            seeds.append(s)
        if not seeds:
            continue
        g = {"id": gid, "method": method, "task": task, "name": name, "epoch_wp": epoch_wp, "note": note,
             "seeds": [{k: v for k, v in s.items() if not k.startswith("train_r") and not k.startswith("train_s")} for s in seeds]}
        curves = [s for s in seeds if "train_reward" in s]
        if curves:
            n = min(len(s["train_reward"]) for s in curves)
            idx = list(range(0, n, args.every))
            if idx[-1] != n - 1:
                idx.append(n - 1)
            for key in ("train_reward", "train_success"):
                m = np.array([s[key][:n] for s in curves])
                g[key] = {"episode": [i + 1 for i in idx], "mean": [round(float(v), 3) for v in m.mean(0)[idx]],
                          "min": [round(float(v), 3) for v in m.min(0)[idx]], "max": [round(float(v), 3) for v in m.max(0)[idx]]}
        evs = [s for s in seeds if "eval_success" in s]
        if evs:
            g["eval_success_mean"] = float(np.mean([s["eval_success"] for s in evs]))
            g["eval_success_sd"] = float(np.std([s["eval_success"] for s in evs]))
            g["eval_reward_mean"] = float(np.mean([s["eval_reward"] for s in evs]))
            g["eval_reward_sd"] = float(np.std([s["eval_reward"] for s in evs]))
        out.append(g)
    json.dump(out, open(args.out, "w"), separators=(",", ":"))
    if args.compare_md:
        write_compare(out, args.compare_md)
    if args.page:  # Stack generalization maps from train_rel_detached.sh (rlwp/logs is not in git: empty if missing)
        maps = {}
        for k in ("relative", "v4"):
            f = os.path.join(REPO, "rlwp", "logs", "omx_stack_rel", "map_%s.json" % k)
            if os.path.exists(f):
                d = json.load(open(f))
                maps[k] = {"other": d["other"], "area": d["trained_area"], "results": d["results"], "run": d["run"]}
        page = open(os.path.join(REPO, "omp_tools", "results_page.html")).read()
        page = page.replace("__RESULTS__", json.dumps(out, separators=(",", ":"))).replace("__MAPS__", json.dumps(maps, separators=(",", ":")))
        open(args.page, "w").write(page)
    for g in out:
        print("%-14s %-7s %-16s seeds %d  eval success %s" % (g["id"], g["method"], g["task"], len(g["seeds"]),
              "%.0f%%" % (100 * g["eval_success_mean"]) if "eval_success_mean" in g else "-"))


if __name__ == "__main__":
    main()
