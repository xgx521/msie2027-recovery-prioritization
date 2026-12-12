# -*- coding: utf-8 -*-
"""Summarise the reviewer-response experiments."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def ci(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def main():
    p0 = pd.read_csv(OUT / "p0_runs.csv")
    p1 = pd.read_csv(OUT / "p1_runs.csv")
    base = p0[(p0.sigma == 0.6) & (p0.a == 1.0) & (p0.b == 1.0) & (~p0.kappa_flat)]

    print("=" * 70)
    print("1. LP benchmark")
    lp = pd.read_csv(OUT / "lp_benchmark.csv")
    for B in (0.25, 0.75):
        s = lp[lp.budget == B]
        print(f"budget {B:.0%}: LP {s.lp_gap.mean():.1f} | cheapest {s.cheapest_gap.mean():.1f} "
              f"| size {s.size_gap.mean():.1f} | index {s.index_gap.mean():.1f} "
              f"| gap {np.mean(s.lp_gap - s.cheapest_gap):.1f} "
              f"| efficiency {100*s.cheapest_gap.mean()/s.lp_gap.mean():.1f}%")

    print("=" * 70)
    print("2. cumulative loss (p0)")
    print(base.pivot_table(index="strategy", columns="budget", values="mean_loss",
                           aggfunc="mean").round(2).to_string())

    print("=" * 70)
    print("3. partial shocks")
    ps = pd.read_csv(OUT / "partial_shocks.csv")
    print(ps.pivot_table(index=["severity", "strategy"], columns="budget",
                         values="gap_closed").round(1).to_string())
    print(ps.groupby("severity").loss.first().round(2).to_string())

    print("=" * 70)
    print("4. reps")
    rr = pd.read_csv(OUT / "extra_reps_random.csv")
    allr = pd.concat([base[["draw", "strategy", "budget", "gap_closed"]], rr], ignore_index=True)
    print("random n draws:", allr.draw.nunique())
    print(allr.pivot_table(index="strategy", columns="budget", values="gap_closed",
                           aggfunc="mean").round(1).to_string())
    rm = pd.read_csv(OUT / "extra_reps_multi.csv")
    m5 = p1[(p1.shock == "24_multi") & (p1.partial)][["seed", "strategy", "budget", "gap_closed"]]
    allm = pd.concat([m5, rm], ignore_index=True)
    print("multi n seeds:", allm.seed.nunique())
    print(allm.pivot_table(index="strategy", columns="budget", values="gap_closed",
                           aggfunc="mean").round(1).to_string())

    print("=" * 70)
    print("5. carryover / cost power / rate noise")
    for name, label in (("carry", "no carryover"), ("power", "cost power"),
                        ("noise", "rate noise 0.3")):
        df = pd.read_csv(OUT / f"extra_{name}.csv")
        print("\n", label)
        print(df.pivot_table(index="strategy", columns="budget", values="gap_closed",
                             aggfunc="mean").round(1).to_string())
        if name == "power":
            print(df.pivot_table(index=["gamma", "strategy"], columns="budget",
                                 values="gap_closed").round(1).to_string())


if __name__ == "__main__":
    main()