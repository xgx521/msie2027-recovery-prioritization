# -*- coding: utf-8 -*-
"""Run a single-unit shutdown and plot the resulting output-loss distribution."""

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
from model import fixed_point, shock_capacity


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--label", default="CHN_C26")
    ap.add_argument("--severity", type=float, default=1.0)
    args = ap.parse_args()

    icio = io_icio.load(ROOT / "data" / f"{args.year}_SML.csv", year=args.year)
    labels = np.array(icio.labels)
    if args.label not in set(labels):
        raise SystemExit(f"unknown label: {args.label}")

    A = icio.A()
    x0 = icio.x
    idx = int(np.where(labels == args.label)[0][0])
    capacity = shock_capacity(x0, [idx], args.severity)
    x1, iters, change = fixed_point(A, icio.f, capacity)

    loss = x0 - x1
    total_loss = float(loss.sum())
    y0 = float(x0.sum())
    y1 = float(x1.sum())

    df = pd.DataFrame({
        "unit": labels,
        "country": [c for c, _ in (io_icio.split_label(lab) for lab in labels)],
        "industry": [s for _, s in (io_icio.split_label(lab) for lab in labels)],
        "x0": x0,
        "x1": x1,
        "loss": loss,
        "loss_pct_of_unit": np.divide(loss, x0, out=np.zeros_like(loss), where=x0 > 0),
    }).sort_values("loss", ascending=False)

    cty = df.groupby("country", as_index=False).agg(x0=("x0", "sum"), loss=("loss", "sum"))
    cty["loss_pct_of_country_output"] = cty["loss"] / cty["x0"].replace(0, np.nan)
    cty["share_of_total_loss"] = cty["loss"] / total_loss if total_loss else 0.0
    cty = cty.sort_values("loss", ascending=False)

    stem = f"single_shock_{args.label}_{args.year}"
    df.to_csv(ROOT / "outputs" / f"loss_by_unit_{stem}.csv", index=False, encoding="utf-8-sig")
    cty.to_csv(ROOT / "outputs" / f"loss_by_country_{stem}.csv", index=False, encoding="utf-8-sig")

    top = df[df["unit"] != args.label].head(20)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.15, 1]})

    ax = axes[0]
    ypos = np.arange(len(top))[::-1]
    ax.barh(ypos, top["loss"].to_numpy() / 1e3, color="#1F4E79", height=0.72)
    ax.set_yticks(ypos)
    ax.set_yticklabels(top["unit"], fontsize=8.5)
    ax.set_xlabel("Output loss (billion USD)")
    ax.set_title("(a) Top 20 downstream units (excluding the shocked unit)", fontsize=10, loc="left")
    ax.grid(axis="x", alpha=0.25, linewidth=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax = axes[1]
    order = np.argsort(-loss)
    cum = np.cumsum(loss[order]) / total_loss if total_loss else np.zeros(len(loss))
    share = np.arange(1, len(loss) + 1) / len(loss) * 100
    ax.plot(share, cum * 100, color="#1F4E79", linewidth=2)
    ax.plot([0, 100], [0, 100], color="#9AA7B4", linewidth=1, linestyle="--")
    ax.set_xscale("log")
    ax.set_xlim(0.02, 100)
    ax.set_ylim(0, 101)
    ax.set_xlabel("Share of affected units (%, log scale)")
    ax.set_ylabel("Cumulative share of total loss (%)")
    ax.set_title("(b) Concentration of losses", fontsize=10, loc="left")
    ax.grid(alpha=0.25, linewidth=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    marks = []
    for pct in (0.1, 1, 10):
        k = max(int(len(loss) * pct / 100), 1)
        marks.append(f"top {pct:g}% units: {cum[k-1]*100:.0f}% of loss")
    ax.text(0.03, 0.06, "\n".join(marks), transform=ax.transAxes, fontsize=8.2,
            color="#3A4654", va="bottom", linespacing=1.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D5DEE8", linewidth=0.6))

    fig.suptitle(
        f"Full shutdown of {args.label} ({args.year}): global output loss {100*(y0-y1)/y0:.2f}%",
        fontsize=12, x=0.01, ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    png = ROOT / "outputs" / f"fig1_{stem}.png"
    fig.savefig(png, dpi=300)
    plt.close(fig)

    print(f"shock: {args.label} severity={args.severity}")
    print(f"iterations={iters} change={change:.2e}")
    print(f"world output: {y0:,.0f} -> {y1:,.0f}  loss {100*(y0-y1)/y0:.4f}%")
    print("top 10 units:")
    for _, r in df.head(10).iterrows():
        print(f"  {r.unit:12s} {r.loss:12,.0f}  {100*r.loss_pct_of_unit:6.2f}% of unit")
    print("top 10 countries:")
    for _, r in cty.head(10).iterrows():
        print(f"  {r.country:6s} {r.loss:12,.0f}  {100*r.share_of_total_loss:6.2f}% of loss")
    print(f"saved: {png}")


if __name__ == "__main__":
    main()