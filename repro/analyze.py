"""Summarise results/*.csv against paper Table I.

Status rule (MATCH): |ours - paper| <= 2 * sqrt(SE_ours^2 + SE_paper^2),
i.e. within ~2 combined standard errors. Otherwise DIFFERS.
Missing CSV -> NOT REPRODUCED.
"""
import csv
import math
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METHODS = ["SAC", "PPO", "SAC-wp", "PPO-wp", "Ours"]
TASKS = ["Lift", "Stack", "NutAssembly", "PickPlace", "Door-simple", "Door-latch"]
PAPER = {  # mean, SE  (paper Table I)
    "Lift": [(44.31, 2.06), (17.58, 0.34), (0.46, 0.02), (0.22, 0.06), (68.83, 0.02)],
    "Stack": [(12.20, 0.42), (3.04, 0.19), (0.01, 0.0), (0.86, 0.09), (70.37, 3.56)],
    "NutAssembly": [(9.51, 0.14), (8.54, 0.33), (0.10, 0.01), (0.74, 0.09), (190.14, 11.7)],
    "PickPlace": [(6.69, 0.24), (1.37, 0.10), (1.11, 0.17), (0.24, 0.05), (89.24, 2.87)],
    "Door-simple": [(9.78, 0.23), (4.58, 0.20), (0.01, 0.0), (1.67, 2.59), (63.01, 2.19)],
    "Door-latch": [(15.89, 0.17), (6.64, 0.26), (0.14, 0.01), (0.29, 0.03), (48.70, 2.58)],
}


def load(d, m, t):
    p = os.path.join(d, f"{m}_{t}.csv")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return np.array([float(r["reward"]) for r in csv.DictReader(f)])


def stats(x):
    return x.mean(), x.std(ddof=1) / math.sqrt(len(x)), len(x)


def status(m, se, pm, pse):
    tol = 2 * math.sqrt(se ** 2 + pse ** 2)
    return ("MATCH" if abs(m - pm) <= tol else "DIFFERS"), (m - pm) / max(math.sqrt(se ** 2 + pse ** 2), 1e-12)


def main():
    res = os.path.join(REPO, "results")
    rows = []
    for t in TASKS:
        for i, m in enumerate(METHODS):
            pm, pse = PAPER[t][i]
            x = load(res, m, t)
            if x is None:
                rows.append((t, m, pm, pse, None, None, None, "NOT REPRODUCED", None))
                continue
            mu, se, n = stats(x)
            st, z = status(mu, se, pm, pse)
            rows.append((t, m, pm, pse, mu, se, n, st, z))
    print("| Task | Method | Paper (mean ± SE) | Ours (mean ± SE) | n | z | Status |")
    print("|---|---|---|---|---|---|---|")
    for t, m, pm, pse, mu, se, n, st, z in rows:
        ours = "—" if mu is None else f"{mu:.2f} ± {se:.2f}"
        zs = "—" if z is None else f"{z:+.1f}"
        print(f"| {t} | {m} | {pm:.2f} ± {pse:.2f} | {ours} | {n or '—'} | {zs} | {st} |")

    print("\nSUPPLEMENTARY")
    for m in METHODS[:4]:
        for t in ["PickPlace", "PickPlace-can", "PickPlace-milk"]:
            x = load(res, m, t)
            if x is not None:
                mu, se, n = stats(x)
                print(f"| {m} | {t} | {mu:.2f} ± {se:.2f} | {n} |")

    print("\nMUJOCO")
    alt = os.path.join(REPO, "results_mj337")
    for t in TASKS:
        a, b = load(res, "Ours", t), load(alt, "Ours", t)
        if a is None or b is None:
            print(f"| {t} | missing |")
            continue
        (ma, sa, _), (mb, sb, _) = stats(a), stats(b)
        pm, pse = PAPER[t][4]
        d = mb - ma
        print(f"| {t} | {pm:.2f} ± {pse:.2f} | {ma:.2f} ± {sa:.2f} | {mb:.2f} ± {sb:.2f} | {d:+.2f} | {d / math.sqrt(sa**2 + sb**2):+.1f} |")


def seeds():
    print("\nSEEDS (Ours)")
    for t in TASKS:
        pm, pse = PAPER[t][4]
        cells, means = [], []
        for s, d in [(0, "results"), (1, "results_seed1"), (2, "results_seed2")]:
            x = load(os.path.join(REPO, d), "Ours", t)
            if x is None:
                cells.append("missing")
                continue
            mu, se, _ = stats(x)
            means.append(mu)
            cells.append(f"{mu:.2f} ± {se:.2f}")
        rng = f"{min(means):.2f}–{max(means):.2f}" if means else "—"
        print(f"| {t} | {pm:.2f} ± {pse:.2f} | " + " | ".join(cells) + f" | {rng} |")


if __name__ == "__main__":
    seeds()
    main()
