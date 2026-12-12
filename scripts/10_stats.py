# -*- coding: utf-8 -*-
"""Effect sizes with bootstrap CIs for the key contrasts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
rng = np.random.default_rng(20261211)


def boot(d, n=10000):
    d = np.asarray(d, dtype=float)
    means = np.array([rng.choice(d, size=len(d), replace=True).mean() for _ in range(n)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return float(d.mean()), float(lo), float(hi), float(max(p, 1.0 / n))


def paired(df, x, y, budget, key="draw", **filters):
    sub = df.copy()
    for k, v in filters.items():
        sub = sub[sub[k] == v]
    sub = sub[sub["budget"] == budget]
    piv = sub.pivot_table(index=key, columns="strategy", values="gap_closed")
    return boot((piv[x] - piv[y]).dropna())


def main():
    p0 = pd.read_csv(OUT / "p0_runs.csv")
    p1 = pd.read_csv(OUT / "p1_runs.csv")
    p2 = pd.read_csv(OUT / "p2_kappa_runs.csv")

    base = p0[(p0.sigma == 0.6) & (p0.a == 1.0) & (p0.b == 1.0) & (~p0.kappa_flat)]
    rows = []

    for B in (0.25, 0.75):
        rows.append(("unit_gap", B, "2024 random", *paired(base, "cheapest", "size", B)))
        rows.append(("index_degree", B, "2024 random", *paired(base, "index", "degree", B)))

    # unit cost vs total cost: p1 totalcost against p0 cheapest, same draws 0..19
    tc = p1[(p1.strategy == "totalcost") & (p1.budget == 0.75)].set_index("shock")["gap_closed"]
    ch = base[(base.strategy == "cheapest") & (base.budget == 0.75)].set_index("draw")["gap_closed"]
    tc.index = [int(s.split("_r")[1]) for s in tc.index]
    d = (ch.reindex(tc.index) - tc).dropna()
    rows.append(("unit_total", 0.75, "2024 random", *boot(d)))

    # 2019
    b19 = p1[(p1.year == 2019) & (p1.sigma == 0.6) & (p1.kappa_scale == 1.0) & (p1.partial)]
    for B in (0.25, 0.75):
        rows.append(("unit_gap", B, "2019 random", *paired(b19, "cheapest", "size", B, key="shock")))

    # multi shock: 5 seeds, unpaired
    multi = p1[(p1.shock == "24_multi") & (p1.partial)]
    for B, x, y in ((0.25, "cheapest", "index"), (0.75, "cheapest", "size")):
        sub = multi[multi.budget == B]
        d = sub[sub.strategy == x].gap_closed.to_numpy() - sub[sub.strategy == y].gap_closed.to_numpy()
        rows.append(("multi", B, "2024 multi", *boot(d)))

    # placebo: advantage (unit - size) baseline minus homogeneous, at 75%
    base75 = base[base.budget == 0.75].pivot_table(index="draw", columns="strategy", values="gap_closed")
    flat75 = p0[(p0.kappa_flat) & (p0.budget == 0.75)].pivot_table(index="draw", columns="strategy", values="gap_closed")
    adv = (base75["cheapest"] - base75["size"]) - (flat75["cheapest"] - flat75["size"])
    rows.append(("placebo", 0.75, "2024 random", *boot(adv.dropna())))

    # kappa shuffle / noise at 75%
    for cond in ("noise", "shuffle"):
        sub = p2[(p2.cond == cond) & (p2.budget == 0.75)]
        piv = sub.pivot_table(index="draw", columns="strategy", values="gap_closed")
        rows.append((f"kappa_{cond}", 0.75, "2024 random", *boot((piv["cheapest"] - piv["size"]).dropna())))

    print(f"{'contrast':14s} {'budget':>6s} {'sample':>14s} {'mean':>7s} {'lo':>7s} {'hi':>7s} {'p':>8s}")
    for r in rows:
        print(f"{r[0]:14s} {r[1]:6.2f} {r[2]:>14s} {r[3]:7.2f} {r[4]:7.2f} {r[5]:7.2f} {r[6]:8.4f}")

    pd.DataFrame(rows, columns=["contrast", "budget", "sample", "mean", "lo", "hi", "p"]).to_csv(
        OUT / "stats_contrasts.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()