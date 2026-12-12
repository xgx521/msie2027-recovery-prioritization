# -*- coding: utf-8 -*-
"""Compare recovery strategies under different budgets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import io_icio
from recovery import initial_shock, run_recovery

STRATS = [
    ("random", "Random"),
    ("cheapest", "Cheapest first"),
    ("size", "Largest gap"),
    ("degree", "Supply centrality"),
    ("index", "Index gap/cost"),
    ("greedy", "Systemic greedy"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--scenario", default="single", choices=["single", "multi", "random"])
    ap.add_argument("--budgets", default="0.25,0.5,0.75")
    ap.add_argument("--T", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261211)
    args = ap.parse_args()

    icio = io_icio.load(ROOT / "data" / f"{args.year}_SML.csv", year=args.year)
    labels = list(icio.labels)
    industries = [s for _, s in (io_icio.split_label(l) for l in labels)]
    idx = {lab: i for i, lab in enumerate(labels)}
    A = icio.A()
    x0 = icio.x
    y0 = float(x0.sum())

    if args.scenario == "single":
        pairs = [("CHN_C26", 1.0)]
    elif args.scenario == "multi":
        pairs = [("CHN_C26", 0.5), ("TWN_C26", 0.5), ("DEU_C29", 0.5)]
    else:
        rng = np.random.default_rng(args.seed)
        pick = rng.choice(len(labels), size=int(round(0.05 * len(labels))), replace=False)
        pairs = [(labels[i], 1.0) for i in pick]

    shock_idx = [idx[l] for l, _ in pairs]
    severity = [s for _, s in pairs]
    x_shock = initial_shock(A, icio.f, x0, shock_idx, severity)
    shock_loss = 100 * (y0 - x_shock.sum()) / y0
    print(f"scenario={args.scenario} units={len(pairs)} initial loss={shock_loss:.2f}%")

    budgets = [float(b) for b in args.budgets.split(",")]
    rows = []
    curves = {}
    need = None
    for B in budgets:
        for key, name in STRATS:
            res = run_recovery(A, icio.f, x0, labels, industries, x_shock,
                               budget_frac=B, strategy=key, T=args.T,
                               seed=args.seed)
            need = res["need"]
            rows.append({
                "scenario": args.scenario, "budget_frac_of_need": B, "strategy": key,
                "mean_loss_pct": 100 * res["lambda"],
                "t95": res["t95"],
                "final_loss_pct": 100 * res["final_loss"],
                "spend_musd": res["spend"],
                "spend_frac_of_need": res["spend"] / max(res["need"], 1e-9),
                "repaired_units": res["repaired"],
            })
            curves[(B, key)] = res["curve"] / y0 * 100
            print(f"  B={B:<5.0%} {name:20s} mean_loss={100*res['lambda']:6.3f}%  "
                  f"t95={res['t95']:2d}  gap_closed={100*res['gap_closed']:5.1f}%  "
                  f"spend={100*res['spend']/max(res['need'],1e-9):5.1f}% of need")
    print(f"total restoration need: {need/1e6:,.1f} trillion USD")

    df = pd.DataFrame(rows)
    out = ROOT / "outputs" / f"recovery_summary_{args.scenario}_{args.year}.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, len(budgets), figsize=(4.6 * len(budgets), 4.2), sharey=True)
    if len(budgets) == 1:
        axes = [axes]
    colors = ["#9AA7B4", "#6C93B8", "#3C6E9F", "#1F4E79", "#C0504D", "#E2A03F"]
    for ax, B in zip(axes, budgets):
        t = np.arange(1, args.T + 1)
        for (key, name), color in zip(STRATS, colors):
            ax.plot(t, curves[(B, key)], label=name, color=color, linewidth=1.6)
        ax.axhline(100 - shock_loss, color="#B0BAC5", linewidth=0.8, linestyle=":")
        ax.set_title(f"Budget = {B:.0%} of restoration need", fontsize=9.5, loc="left")
        ax.set_xlabel("Period (month)")
        ax.set_xticks(range(1, args.T + 1, 2))
        ax.grid(alpha=0.25, linewidth=0.6)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel("World output (% of baseline)")
    axes[0].set_ylim(100 - shock_loss - 0.8, 100.3)
    axes[-1].legend(frameon=False, fontsize=8, loc="lower right")

    fig.suptitle(f"Recovery paths after a {args.scenario} shock, {args.year} "
                 f"(initial loss {shock_loss:.2f}%)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    png = ROOT / "outputs" / f"fig3_recovery_{args.scenario}_{args.year}.png"
    fig.savefig(png, dpi=300)
    plt.close(fig)
    print("saved:", out)
    print("saved:", png)


if __name__ == "__main__":
    main()