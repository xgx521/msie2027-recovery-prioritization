# -*- coding: utf-8 -*-
"""LP upper bound benchmark on a 960-node aggregation, vs heuristics."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

from recovery import KAPPA, run_recovery

CACHE = ROOT / "data" / "cache_2024.npz"
SHOCKS = ROOT / "data" / "shocks_p0.npz"

GROUPS = [
    ("A01", ["A01", "A02", "A03"]),
    ("B", ["B05", "B06", "B07", "B08", "B09"]),
    ("C10T18", ["C10T12", "C13T15", "C16", "C17_18", "C18"]),
    ("C19T23", ["C19", "C20", "C21", "C22", "C23"]),
    ("C24T25", ["C24A", "C24B", "C25"]),
    ("C26T28", ["C26", "C27", "C28"]),
    ("C29T33", ["C29", "C301", "C302T309", "C31T33"]),
    ("DE", ["D", "E"]),
    ("F", ["F"]),
    ("GT", ["G", "H49", "H50", "H51", "H52", "H53", "I", "J58T60", "J61", "J62_63",
            "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T"]),
]


def build_network():
    d = np.load(CACHE, allow_pickle=True)
    shape = tuple(int(v) for v in d["shape"])
    A = sparse.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=shape)
    f = d["f"]
    x0 = d["x"]
    inds = [str(s) for s in d["industries"]]
    n = len(x0)
    ncty = n // 50
    block = inds[:50]
    gid = {}
    for gi, (_, members) in enumerate(GROUPS):
        for m in members:
            gid[m] = gi
    assert all(s in gid for s in block), [s for s in block if s not in gid]
    g10 = np.array([gid[s] for s in block])

    rows, cols = [], []
    for c in range(ncty):
        for s in range(50):
            rows.append(c * 50 + s)
            cols.append(c * 10 + int(g10[s]))
    S = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, ncty * 10))

    Z = A.multiply(x0[None, :])
    Z2 = (S.T @ Z @ S).tocsr()
    f2 = S.T @ f
    x02 = S.T @ x0
    keep = x02 > 1e-9
    Z2 = Z2[keep][:, keep]
    f2 = f2[keep]
    x02 = x02[keep]
    A2 = Z2.multiply(1.0 / x02[None, :]).tocsr()

    kappa_sec = np.array([KAPPA.get(s, 0.10) for s in block])
    w = np.array([x0[c * 50:(c + 1) * 50].sum() for c in range(ncty)])
    kappa_g = np.zeros(10)
    for g in range(10):
        num = sum(w[c] * kappa_sec[s] for c in range(ncty) for s in range(50) if g10[s] == g)
        den = sum(w[c] for c in range(ncty) for s in range(50) if g10[s] == g)
        kappa_g[g] = num / den
    kappa2 = np.array([kappa_g[g] for g in np.tile(np.arange(10), ncty)])[keep]
    return A2, f2, x02, kappa2, S, keep, ncty


def solve_lp(A, f, x0, c, gap, rate, B, time_limit=120):
    n = len(x0)
    I = sparse.identity(n, format="csr")
    Z = sparse.csr_matrix((n, n))
    C1 = sparse.hstack([I, -I], format="csr")
    C2 = sparse.hstack([I - A, Z], format="csr")
    C3 = sparse.hstack([sparse.csr_matrix((1, n)), sparse.csr_matrix(rate.reshape(1, -1))], format="csr")
    A_ub = sparse.vstack([C1, C2, C3], format="csr")
    b_ub = np.concatenate([c, f, [B]])
    obj = np.concatenate([-np.ones(n), np.zeros(n)])
    bounds = [(0, None)] * n + [(0, gap[i]) for i in range(n)]
    res = linprog(obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs",
                  options={"time_limit": time_limit})
    if not res.success:
        return None, res.status
    return res.x[:n], 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--draws", type=int, default=20)
    args = ap.parse_args()

    if args.merge:
        parts = sorted(ROOT.glob("outputs/p3_shard_*.csv"))
        df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        df = df.drop_duplicates(subset=["draw", "budget"])
        out = ROOT / "outputs" / "lp_benchmark.csv"
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print("merged ->", out, "rows", len(df))
        return

    A2, f2, x02, kappa2, S, keep, ncty = build_network()
    shocks = np.load(SHOCKS)["shocks"]
    print("aggregated nodes", len(x02), "edges", A2.nnz, flush=True)

    draws = list(range(args.draws))[args.shard::args.nshards]
    rows = []
    for draw in draws:
        xs2 = (S.T @ shocks[draw])[keep]
        gap = np.maximum(x02 - xs2, 0.0)
        rng = np.random.default_rng(20261211 + draw)
        rate = kappa2 * np.exp(rng.normal(0.0, 0.6, len(x02)))
        need = float((rate * gap).sum())
        for budget in (0.25, 0.75):
            B = budget * need
            t0 = time.time()
            xlp, status = solve_lp(A2, f2, x02, xs2, gap, rate, B)
            dt = time.time() - t0
            row = dict(draw=draw, budget=budget, lp_gap=np.nan, lp_status=status,
                       lp_time=round(dt, 1))
            if xlp is not None:
                row["lp_gap"] = 100 * (1 - (x02.sum() - xlp.sum()) / (x02.sum() - xs2.sum()))
            for strat in ("cheapest", "size", "index"):
                r = run_recovery(A2, f2, x02, [], ["GT"] * len(x02), xs2,
                                 budget_frac=budget, strategy=strat, T=12,
                                 sigma=0.6, seed=20261211 + draw,
                                 kappa_array=kappa2, rate_override=rate)
                row[strat + "_gap"] = 100 * r["gap_closed"]
                row[strat + "_loss"] = 100 * r["lambda"]
            rows.append(row)
            print(f"draw {draw} B {budget}: lp {row['lp_gap']:.1f} ({dt:.1f}s) "
                  f"cheapest {row['cheapest_gap']:.1f} size {row['size_gap']:.1f}", flush=True)
    out = ROOT / "outputs" / f"p3_shard_{args.shard}.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print("saved", out)


if __name__ == "__main__":
    main()