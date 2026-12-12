# -*- coding: utf-8 -*-
"""Extra reviewer-response experiments: reps, carryover, cost power, rate noise."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy import sparse

from model import fixed_point
from recovery import run_recovery

CACHE = ROOT / "data" / "cache_2024.npz"
S20 = ROOT / "data" / "shocks_p0.npz"
S50 = ROOT / "data" / "shocks_50.npz"
SM = ROOT / "data" / "shocks_multi.npz"
STRATS = ["random", "cheapest", "size", "degree", "index"]
MODES = ["reps_random", "reps_multi", "carry", "power", "noise"]


def load_cache():
    d = np.load(CACHE, allow_pickle=True)
    shape = tuple(int(v) for v in d["shape"])
    A = sparse.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=shape)
    return A, d["f"], d["x"], [str(s) for s in d["industries"]]


def make_shock(A, f, x0, seed, frac=0.05):
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(x0), size=int(round(frac * len(x0))), replace=False)
    c = x0.copy()
    c[pick] = 0.0
    xs, _, _ = fixed_point(A, f, c)
    return xs


def prepare():
    if S50.exists():
        print("exists", S50)
        return
    A, f, x0, _ = load_cache()
    old = np.load(S20)["shocks"]
    print("building 30 new shocks ...", flush=True)
    new = np.array([make_shock(A, f, x0, 1000 + i) for i in range(20, 50)])
    np.savez(S50, shocks=np.vstack([old, new]))
    print("saved", S50)


def build_tasks(mode):
    tasks = []
    if mode == "reps_random":
        for i in range(20, 50):
            for s in STRATS:
                for B in (0.25, 0.75):
                    tasks.append(dict(draw=i, strategy=s, budget=B))
    elif mode == "reps_multi":
        for seed in range(5, 20):
            for s in STRATS:
                for B in (0.25, 0.75):
                    tasks.append(dict(seed=seed, strategy=s, budget=B))
    elif mode == "carry":
        for i in range(20):
            for s in STRATS:
                for B in (0.25, 0.75):
                    tasks.append(dict(draw=i, strategy=s, budget=B))
    elif mode == "power":
        for gamma in (0.5, 1.5):
            for i in range(10):
                for s in STRATS:
                    for B in (0.25, 0.75):
                        tasks.append(dict(draw=i, gamma=gamma, strategy=s, budget=B))
    elif mode == "noise":
        for i in range(20):
            for s in STRATS:
                for B in (0.25, 0.75):
                    tasks.append(dict(draw=i, strategy=s, budget=B))
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--mode", choices=MODES)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    if args.prepare:
        prepare()
        return

    if args.merge:
        parts = sorted(ROOT.glob(f"outputs/x_{args.mode}_*.csv"))
        df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        out = ROOT / "outputs" / f"extra_{args.mode}.csv"
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print("merged", out, len(df))
        return

    A, f, x0, inds = load_cache()
    tasks = build_tasks(args.mode)
    mine = tasks[args.shard::args.nshards]
    print(f"{args.mode} shard {args.shard}/{args.nshards}: {len(mine)}/{len(tasks)}", flush=True)
    shocks50 = np.load(S50)["shocks"] if args.mode == "reps_random" else None
    multi = np.load(SM)["shock"] if args.mode == "reps_multi" else None
    shocks20 = np.load(S20)["shocks"] if args.mode in ("carry", "power", "noise") else None

    rows = []
    for k, t in enumerate(mine, 1):
        if args.mode == "reps_random":
            xs = shocks50[t["draw"]]
            kw = dict(seed=20261211)
        elif args.mode == "reps_multi":
            xs = multi
            kw = dict(seed=20261211 + t["seed"])
        elif args.mode == "carry":
            xs = shocks20[t["draw"]]
            kw = dict(seed=20261211, carryover=False)
        elif args.mode == "power":
            xs = shocks20[t["draw"]]
            kw = dict(seed=20261211, cost_power=t["gamma"])
        else:
            xs = shocks20[t["draw"]]
            kw = dict(seed=20261211, rate_noise=0.3)
        r = run_recovery(A, f, x0, [], inds, xs, budget_frac=t["budget"],
                         strategy=t["strategy"], T=12, sigma=0.6, **kw)
        row = dict(t)
        row.update(gap_closed=100 * r["gap_closed"], mean_loss=100 * r["lambda"])
        rows.append(row)
        if k % 10 == 0:
            print(f"  {k}/{len(mine)}", flush=True)
    out = ROOT / "outputs" / f"x_{args.mode}_{args.shard}.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print("saved", out)


if __name__ == "__main__":
    main()