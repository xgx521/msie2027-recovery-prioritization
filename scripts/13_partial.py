# -*- coding: utf-8 -*-
"""Partial single-point shocks (30/50/70%) and recovery comparison."""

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
SEVERITIES = [0.3, 0.5, 0.7]
STRATS = ["random", "cheapest", "size", "degree", "index"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=3)
    args = ap.parse_args()

    d = np.load(CACHE, allow_pickle=True)
    shape = tuple(int(v) for v in d["shape"])
    A = sparse.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=shape)
    f = d["f"]
    x0 = d["x"]
    inds = [str(s) for s in d["industries"]]

    labels = io_icio.load(ROOT / "data" / "2024_SML.csv", year=2024).labels
    idx = labels.index("CHN_C26")

    sev = SEVERITIES[args.shard::args.nshards]
    rows = []
    for s in sev:
        c = x0.copy()
        c[idx] *= (1.0 - s)
        xs, _, _ = fixed_point(A, f, c)
        loss = 100 * (x0.sum() - xs.sum()) / x0.sum()
        print("severity", s, "loss %.2f%%" % loss, flush=True)
        for strat in STRATS:
            for B in (0.25, 0.75):
                r = run_recovery(A, f, x0, [], inds, xs, budget_frac=B,
                                 strategy=strat, T=12, sigma=0.6, seed=20261211)
                rows.append(dict(severity=s, loss=loss, strategy=strat, budget=B,
                                 gap_closed=100 * r["gap_closed"],
                                 mean_loss=100 * r["lambda"]))
    out = ROOT / "outputs" / f"partial_shard_{args.shard}.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print("saved", out)


if __name__ == "__main__":
    main()