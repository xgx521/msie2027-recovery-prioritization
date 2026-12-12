# -*- coding: utf-8 -*-
"""Cost-calibration robustness: kappa noise and kappa rank shuffle."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy import sparse

from recovery import run_recovery

CACHE = ROOT / "data" / "cache_2024.npz"
SHOCKS = ROOT / "data" / "shocks_p0.npz"
STRATS = ["random", "cheapest", "size", "degree", "index"]


def load_cache():
    d = np.load(CACHE, allow_pickle=True)
    shape = tuple(int(v) for v in d["shape"])
    A = sparse.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=shape)
    return A, d["f"], d["x"], [str(s) for s in d["industries"]]


def build_tasks(draws=10):
    tasks = []
    for cond in ("noise", "shuffle"):
        for i in range(draws):
            for s in STRATS:
                for B in (0.25, 0.75):
                    tasks.append(dict(cond=cond, draw=i, strategy=s, budget=B))
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--draws", type=int, default=10)
    args = ap.parse_args()

    if args.merge:
        parts = sorted(ROOT.glob("outputs/p2_shard_*.csv"))
        df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        df = df.drop_duplicates(subset=["cond", "draw", "strategy", "budget"])
        out = ROOT / "outputs" / "p2_kappa_runs.csv"
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print("merged ->", out, "rows", len(df))
        return

    assert args.shard is not None
    A, f, x0, inds = load_cache()
    shocks = np.load(SHOCKS)["shocks"]
    tasks = build_tasks(args.draws)
    mine = tasks[args.shard::args.nshards]
    print(f"shard {args.shard}/{args.nshards}: {len(mine)} of {len(tasks)}", flush=True)
    rows = []
    for k, t in enumerate(mine, 1):
        r = run_recovery(A, f, x0, [], inds, shocks[t["draw"]],
                         budget_frac=t["budget"], strategy=t["strategy"], T=12,
                         sigma=0.6, seed=20261211,
                         kappa_noise=0.5 if t["cond"] == "noise" else 0.0,
                         kappa_shuffle=(t["cond"] == "shuffle"))
        row = dict(t)
        row.update(gap_closed=100 * r["gap_closed"], mean_loss=100 * r["lambda"])
        rows.append(row)
        if k % 10 == 0:
            print(f"  {k}/{len(mine)}", flush=True)
    out = ROOT / "outputs" / f"p2_shard_{args.shard}.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print("saved:", out)


if __name__ == "__main__":
    main()