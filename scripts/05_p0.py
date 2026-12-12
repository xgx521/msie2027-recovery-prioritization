# -*- coding: utf-8 -*-
"""P0 experiments, sharded across processes (the sandbox blocks named pipes).

Usage:
  python 05_p0.py --prepare
  python 05_p0.py --shard 0 --nshards 6
  python 05_p0.py --merge
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy import sparse

import io_icio
from model import fixed_point
from recovery import run_recovery

CACHE = ROOT / "data" / "cache_2024.npz"
SHOCKS = ROOT / "data" / "shocks_p0.npz"
STRATS = ["random", "cheapest", "size", "degree", "index"]
GRID = [0.0, 0.5, 1.0, 1.5, 2.0]


def build_cache():
    icio = io_icio.load(ROOT / "data" / "2024_SML.csv", year=2024)
    A = icio.A()
    inds = [s for _, s in (io_icio.split_label(l) for l in icio.labels)]
    np.savez(CACHE, data=A.data, indices=A.indices, indptr=A.indptr,
             shape=np.array(A.shape), f=icio.f, x=icio.x,
             industries=np.array(inds))
    print("cache saved:", CACHE)


def load_cache():
    d = np.load(CACHE, allow_pickle=True)
    shape = tuple(int(v) for v in d["shape"])
    A = sparse.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=shape)
    return A, d["f"], d["x"], [str(s) for s in d["industries"]]


def make_shock(x0, A, f, seed, frac=0.05):
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(x0), size=int(round(frac * len(x0))), replace=False)
    c = x0.copy()
    c[pick] = 0.0
    xs, _, _ = fixed_point(A, f, c)
    return xs


def build_tasks(mode, draws, grid_draws, placebo_draws):
    tasks = []
    if mode in ("all", "h2"):
        for i in range(draws):
            for s in STRATS:
                for B in (0.25, 0.75):
                    tasks.append(dict(draw=i, strategy=s, budget=B, sigma=0.6,
                                      a=1.0, b=1.0, kappa_flat=False))
    if mode in ("all", "grid"):
        for i in range(grid_draws):
            for a in GRID:
                for b in GRID:
                    tasks.append(dict(draw=i, strategy="index", budget=0.5,
                                      sigma=0.6, a=a, b=b, kappa_flat=False))
    if mode in ("all", "placebo"):
        for i in range(placebo_draws):
            for s in ("cheapest", "size"):
                for B in (0.25, 0.75):
                    tasks.append(dict(draw=i, strategy=s, budget=B, sigma=0.0,
                                      a=1.0, b=1.0, kappa_flat=True))
                    tasks.append(dict(draw=i, strategy=s, budget=B, sigma=1.0,
                                      a=1.0, b=1.0, kappa_flat=False))
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["all", "h2", "grid", "placebo"])
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--grid-draws", type=int, default=5)
    ap.add_argument("--placebo-draws", type=int, default=10)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    if args.prepare:
        if not CACHE.exists():
            build_cache()
        A, f, x0, _ = load_cache()
        n = max(args.draws, args.grid_draws, args.placebo_draws)
        print(f"preparing {n} shocks ...")
        shocks = np.array([make_shock(x0, A, f, 1000 + i) for i in range(n)])
        np.savez(SHOCKS, shocks=shocks)
        print("saved:", SHOCKS, shocks.shape)
        return

    if args.merge:
        parts = sorted(ROOT.glob("outputs/p0_shard_*.csv"))
        df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        df = df.drop_duplicates(subset=["draw", "strategy", "budget", "sigma", "a", "b"])
        out = ROOT / "outputs" / "p0_runs.csv"
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print("merged", len(parts), "shards ->", out, "rows", len(df))
        return

    assert args.shard is not None
    A, f, x0, inds = load_cache()
    shocks = np.load(SHOCKS)["shocks"]
    tasks = build_tasks(args.mode, args.draws, args.grid_draws, args.placebo_draws)
    mine = tasks[args.shard::args.nshards]
    print(f"shard {args.shard}/{args.nshards}: {len(mine)} of {len(tasks)} tasks", flush=True)

    rows = []
    for k, t in enumerate(mine, 1):
        r = run_recovery(A, f, x0, [], inds, shocks[t["draw"]],
                         budget_frac=t["budget"], strategy=t["strategy"], T=12,
                         sigma=t["sigma"], a=t["a"], b=t["b"],
                         kappa_flat=t["kappa_flat"])
        row = dict(t)
        row.update(mean_loss=100 * r["lambda"], gap_closed=100 * r["gap_closed"],
                   spend_frac=r["spend"] / max(r["need"], 1e-9), t95=r["t95"])
        rows.append(row)
        if k % 10 == 0:
            print(f"  {k}/{len(mine)}", flush=True)

    out = ROOT / "outputs" / f"p0_shard_{args.shard}.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print("saved:", out)


if __name__ == "__main__":
    main()