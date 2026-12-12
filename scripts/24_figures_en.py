# -*- coding: utf-8 -*-
"""English versions of the four minimal figures."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 8
plt.rcParams["axes.titlesize"] = 8.5
plt.rcParams["axes.labelsize"] = 8
plt.rcParams["xtick.labelsize"] = 7
plt.rcParams["ytick.labelsize"] = 7
plt.rcParams["xtick.direction"] = "in"
plt.rcParams["ytick.direction"] = "in"
plt.rcParams["xtick.major.width"] = 0.6
plt.rcParams["ytick.major.width"] = 0.6
plt.rcParams["axes.linewidth"] = 0.6
plt.rcParams["legend.fontsize"] = 7

RED, BLUE, BLACK, GRAY = "#d02623", "#2072aa", "#222222", "#777777"
SCOL = {"cheapest": BLUE, "index": "#339a39", "size": RED, "random": "#e17927", "degree": "#623f88"}
STRATS = ["cheapest", "index", "size", "random", "degree"]
LAB = {"cheapest": "Unit cost", "index": "Index", "size": "Largest gap", "random": "Random", "degree": "Degree"}


def box(ax):
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.6)
        s.set_color("#333333")
    ax.grid(False)
    ax.tick_params(width=0.6, length=3)


def ci(x):
    return 1.96 * np.std(x, ddof=1) / np.sqrt(len(x))


def fig1():
    d = pd.read_csv(OUT / "loss_by_unit_single_shock_CHN_C26_2024.csv")
    d = d[d.unit != "CHN_C26"].sort_values("loss", ascending=False)
    top = d.head(15).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12.4 / 2.54, 4.4 / 2.54),
                             gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    y = np.arange(len(top))
    ax.hlines(y, 0, top.loss / 1000, color=GRAY, lw=0.7)
    ax.scatter(top.loss / 1000, y, color=BLACK, s=10, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(top.unit, fontsize=6.4)
    ax.set_xlabel("Output loss (USD billion)")
    ax.set_title("(a) Top 15 downstream losses", loc="left")
    box(ax)

    ax = axes[1]
    loss = d.loss.to_numpy()
    cum = np.cumsum(loss) / loss.sum() * 100
    share = np.arange(1, len(loss) + 1) / len(loss) * 100
    ax.plot(share, cum, color=BLACK, lw=0.9)
    for q in (0.1, 1, 10):
        idx = max(int(np.searchsorted(share, q)) - 1, 0)
        ax.axvline(q, color=RED, ls="--", lw=0.7)
        ax.annotate(f"{cum[idx]:.1f}%", xy=(q, cum[idx]), xytext=(4, -10),
                    textcoords="offset points", fontsize=6.2, color=RED)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 100)
    ax.set_xticks([0.1, 1, 10, 100])
    ax.set_xticklabels(["0.1", "1", "10", "100"])
    ax.set_xlabel("Cumulative share of units (%, log scale)")
    ax.set_ylabel("Cumulative loss share (%)")
    ax.set_title("(b) Loss concentration", loc="left")
    ax.set_ylim(0, 102)
    box(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_en.png", dpi=300)
    plt.close(fig)


def fig2():
    p0 = pd.read_csv(OUT / "p0_runs.csv")
    b = p0[(p0.sigma == 0.6) & (p0.a == 1.0) & (p0.b == 1.0) & (~p0.kappa_flat)]
    fig, axes = plt.subplots(1, 2, figsize=(12.4 / 2.54, 4.2 / 2.54), sharey=True)
    for ax, B, title in ((axes[0], 0.25, "(a) 25% budget"), (axes[1], 0.75, "(b) 75% budget")):
        for k, s in enumerate(STRATS):
            x = b[(b.strategy == s) & (b.budget == B)].gap_closed.to_numpy()
            color = SCOL[s]
            ax.errorbar(x.mean(), k, xerr=ci(x), fmt="o", ms=3.4, capsize=2.2,
                        color=color, mfc=color, mec=color, lw=0.9, elinewidth=1.0)
        ax.set_yticks(range(len(STRATS)))
        ax.set_yticklabels([LAB[s] for s in STRATS])
        for tick, s in zip(ax.get_yticklabels(), STRATS):
            tick.set_color(SCOL[s])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Gap closed (%)")
        ax.set_title(title, loc="left")
        box(ax)
    handles = [Line2D([0], [0], marker="o", ls="", color=SCOL[s], label=LAB[s], markersize=4)
               for s in STRATS]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT / "fig2_en.png", dpi=300)
    plt.close(fig)


def fig3():
    p0 = pd.read_csv(OUT / "p0_runs.csv")
    p1 = pd.read_csv(OUT / "p1_runs.csv")
    base = p0[(p0.sigma == 0.6) & (p0.a == 1.0) & (p0.b == 1.0) & (~p0.kappa_flat)]
    rr = pd.read_csv(OUT / "extra_reps_random.csv")
    allr = pd.concat([base[["strategy", "budget", "gap_closed"]], rr], ignore_index=True)
    multi = pd.concat([p1[(p1.shock == "24_multi") & (p1.partial)][["strategy", "budget", "gap_closed"]],
                       pd.read_csv(OUT / "extra_reps_multi.csv")], ignore_index=True)
    carry = pd.read_csv(OUT / "extra_carry.csv")
    noise = pd.read_csv(OUT / "extra_noise.csv")
    pw = pd.read_csv(OUT / "extra_power.csv")
    ps = pd.read_csv(OUT / "partial_shocks.csv")

    def v(df):
        return [df[(df.strategy == s) & (df.budget == 0.75)].gap_closed.mean() for s in STRATS]

    panels = [("Baseline", v(base)), ("50 draws", v(allr)), ("20 multi", v(multi)),
              ("No carryover", v(carry)), ("Noise 30%", v(noise)),
              ("Concave", v(pw[pw.gamma == 0.5])), ("Convex", v(pw[pw.gamma == 1.5])),
              ("Partial shock", v(ps[ps.severity == 0.5]))]
    fig, axes = plt.subplots(2, 4, figsize=(12.4 / 2.54, 6.2 / 2.54), sharex=True, sharey=True)
    for ax, (name, vals) in zip(axes.ravel(), panels):
        for k, val in enumerate(vals):
            color = SCOL[STRATS[k]]
            ax.plot([val], [k], "o", ms=3.0, color=color, mfc=color, mec=color, mew=0.9)
        ax.set_yticks(range(len(STRATS)))
        ax.set_yticklabels([LAB[s] for s in STRATS])
        if ax in axes[:, 0]:
            for tick, s in zip(ax.get_yticklabels(), STRATS):
                tick.set_color(SCOL[s])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_title(name, loc="left", fontsize=7.2)
        box(ax)
    for ax in axes[1]:
        ax.set_xlabel("Gap closed (%)")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_en.png", dpi=300)
    plt.close(fig)


def fig4():
    p0 = pd.read_csv(OUT / "p0_runs.csv")
    groups = [("Homogeneous", p0[p0.kappa_flat]), ("Baseline", p0[(p0.sigma == 0.6) & (~p0.kappa_flat)]),
              ("High dispersion", p0[p0.sigma == 1.0])]
    fig, ax = plt.subplots(figsize=(12.4 / 2.54, 3.8 / 2.54))
    data, positions, colors = [], [], []
    centers = []
    pos = 1
    for name, df in groups:
        centers.append((pos + pos + 0.7) / 2)
        for s in ("cheapest", "size"):
            x = df[(df.strategy == s) & (df.budget == 0.75)].gap_closed.to_numpy()
            data.append(x)
            positions.append(pos)
            colors.append(SCOL[s])
            pos += 1
        pos += 1.2
    bp = ax.boxplot(data, positions=positions, widths=0.55, patch_artist=True,
                    showfliers=False, medianprops=dict(color="white", lw=0.8),
                    whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor("white")
        patch.set_edgecolor(color)
        patch.set_linewidth(0.9)
    for med, color in zip(bp["medians"], colors):
        med.set_color(color)
    rng = np.random.default_rng(3)
    for x, p, color in zip(data, positions, colors):
        ax.scatter(p + rng.uniform(-0.14, 0.14, len(x)), x, s=2.5, color=GRAY, alpha=0.55, zorder=3)
    ax.set_xticks(centers)
    ax.set_xticklabels([g[0] for g in groups], fontsize=7)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor="white", edgecolor=SCOL["cheapest"], label="Unit cost"),
               Patch(facecolor="white", edgecolor=SCOL["size"], label="Largest gap")]
    ax.legend(handles=handles, frameon=False, loc="upper left", fontsize=7)
    ax.set_ylabel("Gap closed (%)")
    ax.set_ylim(50, 95)
    ax.set_xlim(0.2, pos - 0.6)
    handles = [Patch(facecolor="white", edgecolor=SCOL["cheapest"], label="Unit cost"),
               Patch(facecolor="white", edgecolor=SCOL["size"], label="Largest gap")]
    ax.legend(handles=handles, frameon=False, loc="upper left", fontsize=7)
    box(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_en.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    print("English figures saved")