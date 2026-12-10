"""Regenerate every results table in REPRODUCTION_REPORT.md / DIAGNOSIS.md from the CSVs.

Status rule:
  MATCH            |ours - paper| <= 2 * sqrt(SE_ours^2 + SE_paper^2)  (within ~2 combined SE)
  MATCH (rounding) fails the rule above only because the paper reports a 2-decimal value with
                   SE printed as 0; our mean rounded to 2 decimals equals the paper's mean.
  DIFFERS          otherwise.
  NOT REPRODUCED   CSV missing.

Usage: python repro/analyze.py            (all sections)
       python repro/analyze.py <section>  (main | seeds | supp | mujoco | pooled | hist | spread)
"""
import csv
import math
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METHODS = ["SAC", "PPO", "SAC-wp", "PPO-wp", "Ours"]
BASELINES = METHODS[:4]
TASKS = ["Lift", "Stack", "NutAssembly", "PickPlace", "Door-simple", "Door-latch"]
SEED_DIRS = [(0, "results"), (1, "results_seed1"), (2, "results_seed2")]
PAPER = {  # mean, SE  (paper Table I)
    "Lift": [(44.31, 2.06), (17.58, 0.34), (0.46, 0.02), (0.22, 0.06), (68.83, 0.02)],
    "Stack": [(12.20, 0.42), (3.04, 0.19), (0.01, 0.0), (0.86, 0.09), (70.37, 3.56)],
    "NutAssembly": [(9.51, 0.14), (8.54, 0.33), (0.10, 0.01), (0.74, 0.09), (190.14, 11.7)],
    "PickPlace": [(6.69, 0.24), (1.37, 0.10), (1.11, 0.17), (0.24, 0.05), (89.24, 2.87)],
    "Door-simple": [(9.78, 0.23), (4.58, 0.20), (0.01, 0.0), (1.67, 2.59), (63.01, 2.19)],
    "Door-latch": [(15.89, 0.17), (6.64, 0.26), (0.14, 0.01), (0.29, 0.03), (48.70, 2.58)],
}


def paper(t, m):
    return PAPER[t][METHODS.index(m)]


def load(d, m, t):
    p = os.path.join(REPO, d, f"{m}_{t}.csv")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return np.array([float(r["reward"]) for r in csv.DictReader(f)])


def stats(x):
    return x.mean(), x.std(ddof=1) / math.sqrt(len(x)), len(x)


def zscore(m, se, pm, pse):
    return (m - pm) / max(math.sqrt(se ** 2 + pse ** 2), 1e-12)


def status(m, se, pm, pse):
    z = zscore(m, se, pm, pse)
    if abs(z) <= 2:
        return "MATCH", z
    if pse == 0 and round(m, 2) == round(pm, 2):
        return "MATCH (rounding)", z
    return "DIFFERS", z


def section_main():
    print("## main: paper Table I vs ours (seed 0, mujoco 2.3.7)")
    print("| Task | Method | Paper (mean ± SE) | Ours (mean ± SE) | z | Status |")
    print("|---|---|---|---|---|---|")
    counts = {}
    for t in TASKS:
        for m in METHODS:
            pm, pse = paper(t, m)
            x = load("results", m, t)
            if x is None:
                st, ours, zs = "NOT REPRODUCED", "—", "—"
            else:
                mu, se, n = stats(x)
                assert n == 100, (m, t, n)
                st, z = status(mu, se, pm, pse)
                ours, zs = f"{mu:.2f} ± {se:.2f}", f"{z:+.1f}"
            counts[(m == "Ours", st)] = counts.get((m == "Ours", st), 0) + 1
            print(f"| {t} | {m} | {pm:.2f} ± {pse:.2f} | {ours} | {zs} | {st} |")
    for (is_ours, st), c in sorted(counts.items()):
        print(f"  count {'Ours' if is_ours else 'baselines'} {st}: {c}")


def section_seeds():
    print("## seeds: Ours across seeds 0/1/2 (mujoco 2.3.7); aggregate = mean of seed means ± SD across seed means")
    print("| Task | Paper (mean ± SE) | seed 0 | seed 1 | seed 2 | Seeds 0–2: mean ± SD across seeds | Range of means |")
    print("|---|---|---|---|---|---|---|")
    for t in TASKS:
        pm, pse = paper(t, "Ours")
        cells, means = [], []
        for _, d in SEED_DIRS:
            x = load(d, "Ours", t)
            if x is None:
                cells.append("missing")
                continue
            mu, se, _ = stats(x)
            means.append(mu)
            cells.append(f"{mu:.2f} ± {se:.2f}")
        agg = f"{np.mean(means):.2f} ± {np.std(means, ddof=1):.2f}" if len(means) > 1 else "—"
        rng = f"{min(means):.2f}–{max(means):.2f}" if means else "—"
        print(f"| {t} | {pm:.2f} ± {pse:.2f} | " + " | ".join(cells) + f" | {agg} | {rng} |")
    print("\n  ordering check, Ours vs best baseline per seed:")
    for t in TASKS:
        best = max(BASELINES, key=lambda m: load("results", m, t).mean())
        bmean = load("results", best, t).mean()
        om = [load(d, "Ours", t).mean() for _, d in SEED_DIRS]
        print(f"  {t}: best baseline {best} {bmean:.2f}; Ours seeds {', '.join(f'{v:.2f}' for v in om)}; "
              f"Ours > best baseline in {sum(v > bmean for v in om)}/3 seeds")


def section_supp():
    print("## supp: baselines on each PickPlace object (seed 0)")
    print("| Method | bread | can | milk |")
    print("|---|---|---|---|")
    for m in BASELINES:
        cells = []
        for t in ["PickPlace", "PickPlace-can", "PickPlace-milk"]:
            mu, se, _ = stats(load("results", m, t))
            cells.append(f"{mu:.2f} ± {se:.2f}")
        print(f"| {m} | " + " | ".join(cells) + " |")


def section_mujoco():
    print("## mujoco: Ours seed 0, mujoco 2.3.7 vs 3.3.7")
    print("| Task | Paper | mujoco 2.3.7 | mujoco 3.3.7 | Δ (3.3.7 − 2.3.7) | Δ / combined SE |")
    print("|---|---|---|---|---|---|")
    for t in TASKS:
        a, b = load("results", "Ours", t), load("results_mj337", "Ours", t)
        (ma, sa, _), (mb, sb, _) = stats(a), stats(b)
        pm, pse = paper(t, "Ours")
        d = mb - ma
        print(f"| {t} | {pm:.2f} ± {pse:.2f} | {ma:.2f} ± {sa:.2f} | {mb:.2f} ± {sb:.2f} | {d:+.2f} | {d / math.sqrt(sa**2 + sb**2):+.1f} |")


def pooled(d, m):
    """Authors' pre-cleanup eval_rewards.py protocol: pool milk, can, bread (n=300), SE = np.std(ddof=0)/sqrt(300)."""
    parts = [load(d, m, t) for t in ["PickPlace-milk", "PickPlace-can", "PickPlace"]]
    if any(p is None for p in parts):
        return None
    x = np.concatenate(parts)
    return x.mean(), x.std() / math.sqrt(len(x)), len(x)


def section_pooled():
    print("## pooled: PickPlace, bread only vs pooled bread+can+milk (authors' eval_rewards.py protocol), seed 0")
    print("| Method | Paper PickPlace | bread only | z (bread) | pooled, n=300 | z (pooled) | Status (pooled) |")
    print("|---|---|---|---|---|---|---|")
    for m, d in [(b, "results") for b in BASELINES] + [("Ours", "results_hist_test")]:
        pm, pse = paper("PickPlace", m)
        b = load(d, m, "PickPlace")
        p = pooled(d, m)
        if b is None or p is None:
            print(f"| {m} | {pm:.2f} ± {pse:.2f} | — | — | — | — | NOT RUN |")
            continue
        bm, bs, _ = stats(b)
        st, zp = status(p[0], p[1], pm, pse)
        label = m if d == "results" else f"{m} (pre-cleanup `test` weights)"
        print(f"| {label} | {pm:.2f} ± {pse:.2f} | {bm:.2f} ± {bs:.2f} | {zscore(bm, bs, pm, pse):+.1f} | "
              f"{p[0]:.2f} ± {p[1]:.2f} | {zp:+.1f} | {st} |")


def section_hist():
    print("## hist: Ours, shipped rlwp/models/*/test vs pre-cleanup ours/models/*/test weights (shipped eval.py, seed 0)")
    print("| Task | Paper (mean ± SE) | shipped weights | z | pre-cleanup `test` weights | z | Status (pre-cleanup) |")
    print("|---|---|---|---|---|---|---|")
    for t in TASKS:
        pm, pse = paper(t, "Ours")
        a = load("results", "Ours", t)
        b = load("results_hist_test", "Ours", t)
        ma, sa, _ = stats(a)
        if b is None:
            print(f"| {t} | {pm:.2f} ± {pse:.2f} | {ma:.2f} ± {sa:.2f} | {zscore(ma, sa, pm, pse):+.1f} | — | — | NOT RUN |")
            continue
        mb, sb, _ = stats(b)
        st, zb = status(mb, sb, pm, pse)
        print(f"| {t} | {pm:.2f} ± {pse:.2f} | {ma:.2f} ± {sa:.2f} | {zscore(ma, sa, pm, pse):+.1f} | {mb:.2f} ± {sb:.2f} | {zb:+.1f} | {st} |")
    p = pooled("results_hist_test", "Ours")
    if p:
        pm, pse = paper("PickPlace", "Ours")
        st, z = status(p[0], p[1], pm, pse)
        print(f"| PickPlace pooled bread+can+milk (n=300, ddof=0) | {pm:.2f} ± {pse:.2f} | — | — | {p[0]:.2f} ± {p[1]:.2f} | {z:+.1f} | {st} |")


def section_spread():
    print("## spread: paper-implied per-episode std (SE*sqrt(100)) vs ours (seed 0)")
    print("| Task | Method | Paper mean ± SE | implied std | our std | our min | our max |")
    print("|---|---|---|---|---|---|---|")
    for t in TASKS:
        for m in METHODS:
            pm, pse = paper(t, m)
            x = load("results", m, t)
            print(f"| {t} | {m} | {pm:.2f} ± {pse:.2f} | {pse * 10:.2f} | {x.std(ddof=1):.2f} | {x.min():.2f} | {x.max():.2f} |")


def seed_dir(s):
    return "results" if s == 0 else f"results_seed{s}"


def section_seeds_all():
    print("## seeds_all: Ours with the shipped weights, every seed run so far (harness, mujoco 2.3.7)")
    print("| Task | Paper (mean ± SE) | seeds run | per-seed means | mean ± SD across seeds | min–max of seed means | seeds with mean within 2 combined SE of paper |")
    print("|---|---|---|---|---|---|---|")
    for t in TASKS:
        pm, pse = paper(t, "Ours")
        got = []
        for s in range(0, 20):
            x = load(seed_dir(s), "Ours", t)
            if x is not None:
                mu, se, _ = stats(x)
                got.append((s, mu, se))
        means = [g[1] for g in got]
        within = [s for s, mu, se in got if abs(zscore(mu, se, pm, pse)) <= 2]
        print(f"| {t} | {pm:.2f} ± {pse:.2f} | {','.join(str(g[0]) for g in got)} | "
              f"{', '.join(f'{m:.1f}' for m in means)} | {np.mean(means):.2f} ± {np.std(means, ddof=1):.2f} | "
              f"{min(means):.2f}–{max(means):.2f} | {len(within)}/{len(got)} {within if within else ''} |")


def section_hist_seeds():
    print("## hist_seeds: pre-cleanup ours/models/*/test weights, seeds 0/1/2 (shipped eval.py)")
    print("| Task | Paper (mean ± SE) | seed 0 | seed 1 | seed 2 | mean ± SD across seeds | shipped weights, seeds 0–2 mean ± SD |")
    print("|---|---|---|---|---|---|---|")
    dirs = ["results_hist_test", "results_hist_test_seed1", "results_hist_test_seed2"]
    for t in TASKS + ["PickPlace pooled"]:
        pt = "PickPlace" if t == "PickPlace pooled" else t
        pm, pse = paper(pt, "Ours")
        cells, means = [], []
        for d in dirs:
            r = pooled(d, "Ours") if t == "PickPlace pooled" else (lambda x: stats(x) if x is not None else None)(load(d, "Ours", t))
            if r is None:
                cells.append("—")
                continue
            means.append(r[0])
            cells.append(f"{r[0]:.2f} ± {r[1]:.2f}")
        agg = f"{np.mean(means):.2f} ± {np.std(means, ddof=1):.2f}" if len(means) > 1 else "—"
        if t == "PickPlace pooled":
            ship = "— (no can/milk weights shipped)"
        else:
            sm = [load(d, "Ours", t).mean() for _, d in SEED_DIRS]
            ship = f"{np.mean(sm):.2f} ± {np.std(sm, ddof=1):.2f}"
        print(f"| {t} | {pm:.2f} ± {pse:.2f} | " + " | ".join(cells) + f" | {agg} | {ship} |")


def section_check2():
    import pickle
    print("## check2: authors' README command (unseeded, run directly) vs harness (seeded), shipped weights")
    print("| Task | How run | runs | run means | mean of means ± SD |")
    print("|---|---|---|---|---|")
    groups = {
        "Lift": (["diag/readme_Lift_eval_data.pkl"], None),
        "Door-latch": (["diag/readme_Door-latch_eval_data.pkl"] + [f"diag/readme_Door-latch_rd{r}_eval_data.pkl" for r in range(1, 5)], None),
    }
    for t, (files, _) in groups.items():
        rm = []
        for f in files:
            p = os.path.join(REPO, f)
            if os.path.exists(p):
                x = np.array(pickle.load(open(p, "rb"))["reward"], float)
                assert len(x) == 100, (f, len(x))
                rm.append(x.mean())
        hm = [load(seed_dir(s), "Ours", t).mean() for s in range(20) if load(seed_dir(s), "Ours", t) is not None]
        for label, vals in [("README command, unseeded", rm), ("harness, seeds " + ",".join(str(s) for s in range(20) if load(seed_dir(s), "Ours", t) is not None), hm)]:
            sd = f" ± {np.std(vals, ddof=1):.2f}" if len(vals) > 1 else " (1 run)"
            print(f"| {t} | {label} | {len(vals)} | {', '.join(f'{v:.2f}' for v in vals)} | {np.mean(vals):.2f}{sd} |")


def section_scipy():
    print("## scipy: Ours Lift seed 0, scipy 1.15.3 vs 1.10.1 (all else identical)")
    a, b = load("results", "Ours", "Lift"), load("results_scipy110", "Ours", "Lift")
    (ma, sa, _), (mb, sb, _) = stats(a), stats(b)
    d = np.abs(a - b)
    print("| scipy | mean ± SE | Δ vs 1.15.3 | episodes differing (>1e-6) | max per-episode |Δ| |")
    print("|---|---|---|---|---|")
    print(f"| 1.15.3 | {ma:.2f} ± {sa:.2f} | — | — | — |")
    print(f"| 1.10.1 | {mb:.2f} ± {sb:.2f} | {mb - ma:+.2f} ({(mb - ma) / math.hypot(sa, sb):+.2f} combined SE) | {(d > 1e-6).sum()}/100 | {d.max():.2f} |")


SECTIONS = {"scipy": section_scipy, "main": section_main, "seeds": section_seeds, "supp": section_supp, "mujoco": section_mujoco,
            "pooled": section_pooled, "hist": section_hist, "spread": section_spread,
            "seeds_all": section_seeds_all, "hist_seeds": section_hist_seeds, "check2": section_check2}

if __name__ == "__main__":
    for name in (sys.argv[1:] or SECTIONS):
        SECTIONS[name]()
        print()
