# -*- coding: utf-8 -*-
"""Multi-unit and random shock scenarios on the ICIO network."""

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
from model import fixed_point


def scenario_pairs(name: str, labels, industries, severity: float):
    idx = {lab: i for i, lab in enumerate(labels)}
    if name == "A_single":
        return [("CHN_C26", 1.0)]
    if name == "B_multi":
        return [("CHN_C26", 0.5), ("TWN_C26", 0.5), ("DEU_C29", 0.5)]
    if name == "D_industry":
        return [(lab, severity) for lab, ind in zip(labels, industries) if ind == "C26"]
    raise ValueError(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--mc", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261211)
    args = ap.parse_args()

    icio = io_icio.load(ROOT / "data" / f"{args.year}_SML.csv", year=args.year)
    labels = np.array(icio.labels)
    industries = np.array([s for _, s in (io_icio.split_label(l) for l in labels)])
    countries = np.array([c for c, _ in (io_icio.split_label(l) for l in labels)])
    A = icio.A()
    x0 = icio.x
    y0 = float(x0.sum())
    idx = {lab: i for i, lab in enumerate(labels)}

    rows = []
    store = {}

    def run(name, pairs):
        c = x0.copy()
        for lab, sev in pairs:
            c[idx[lab]] *= (1.0 - sev)
        x1, it, _ = fixed_point(A, icio.f, c)
        loss = x0 - x1
        rows.append({
            "scenario": name,
            "units_shocked": len(pairs),
            "loss_pct": 100.0 * loss.sum() / y0,
            "loss_musd": float(loss.sum()),
            "iterations": it,
        })
        df = pd.DataFrame({"country": countries, "industry": industries, "loss": loss})
        cty = df.groupby("country", as_index=False)["loss"].sum().sort_values("loss", ascending=False)
        cty["share"] = cty["loss"] / max(loss.sum(), 1e-12)
        cty.to_csv(ROOT / "outputs" / f"loss_by_country_{name}_{args.year}.csv", index=False, encoding="utf-8-sig")
        store[name] = (loss, cty)
        top = cty.head(5)
        print(f"{name:14s} units={len(pairs):4d} loss={100*loss.sum()/y0:6.3f}%  "
              f"top: " + ", ".join(f"{r.country} {100*r.share:.1f}%" for _, r in top.iterrows()))

    run("A_single", scenario_pairs("A_single", labels, industries, 0.0))
    run("B_multi", scenario_pairs("B_multi", labels, industries, 0.0))
    run("D_industry", scenario_pairs("D_industry", labels, industries, 0.3))

    rng = np.random.default_rng(args.seed)
    n = len(labels)
    k = int(round(0.05 * n))
    mc_loss = []
    for rep in range(args.mc):
        pick = rng.choice(n, size=k, replace=False)
        c = x0.copy()
        c[pick] = 0.0
        x1, _, _ = fixed_point(A, icio.f, c)
        mc_loss.append(100.0 * (x0 - x1).sum() / y0)

    mc_loss = np.asarray(mc_loss)
    rows.append({
        "scenario": "C_random5_mean",
        "units_shocked": k,
        "loss_pct": float(mc_loss.mean()),
        "loss_musd": float(mc_loss.mean() / 100 * y0),
        "iterations": 0,
    })
    print(f"C_random5      units={k:4d} mean={mc_loss.mean():6.3f}%  "
          f"p5={np.percentile(mc_loss,5):.3f}%  p95={np.percentile(mc_loss,95):.3f}%  n={args.mc}")

    summary = pd.DataFrame(rows)
    summary.to_csv(ROOT / "outputs" / f"multi_shock_summary_{args.year}.csv", index=False, encoding="utf-8-sig")
    np.savetxt(ROOT / "outputs" / f"random5_losses_{args.year}.csv", mc_loss, delimiter=",",
               header="loss_pct", comments="")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    names = ["A_single", "B_multi", "D_industry", "C_random5_mean"]
    pretty = ["A  single\nCHN_C26", "B  multi\nCHN+TWN+DEU", "D  industry\nC26 30%", "C  random 5%\n(mean)"]
    vals = [float(summary.loc[summary.scenario == n, "loss_pct"].iloc[0]) for n in names]
    bars = ax.bar(range(len(names)), vals, color=["#1F4E79", "#3C6E9F", "#6C93B8", "#9AA7B4"], width=0.62)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(pretty, fontsize=8.5)
    ax.set_ylabel("Global output loss (%)")
    ax.set_title(f"(a) Scenario comparison, {args.year}", fontsize=10, loc="left")
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}%", ha="center", fontsize=8.5)

    ax = axes[1]
    ax.hist(mc_loss, bins=18, color="#3C6E9F", alpha=0.85, edgecolor="white", linewidth=0.6)
    ax.axvline(mc_loss.mean(), color="#1F4E79", linewidth=1.6, linestyle="--",
               label=f"mean {mc_loss.mean():.2f}%")
    ax.set_xlabel("Global output loss (%)")
    ax.set_ylabel("Frequency")
    ax.set_title(f"(b) Random 5% shock, {args.mc} draws", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    png = ROOT / "outputs" / f"fig2_multi_shock_{args.year}.png"
    fig.savefig(png, dpi=300)
    plt.close(fig)
    print("saved:", png)


if __name__ == "__main__":
    main()