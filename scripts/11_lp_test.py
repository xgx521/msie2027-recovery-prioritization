# -*- coding: utf-8 -*-
"""Feasibility test: static LP upper bound on a 960-node aggregation."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from recovery import KAPPA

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


def main():
    d = np.load(CACHE, allow_pickle=True)
    shape = tuple(int(v) for v in d["shape"])
    A = sparse.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=shape)
    f = d["f"]
    x0 = d["x"]
    inds = [str(s) for s in d["industries"]]
    n = len(x0)
    ncty = n // 50
    print("nodes", n, "countries", ncty)

    # industry -> group
    sec_index = {s: i for i, s in enumerate(sorted(set(inds)))}
    # build sector order from the first country block
    block = inds[:50]
    sec_pos = {s: i for i, s in enumerate(block)}
    gid = {}
    for gi, (name, members) in enumerate(GROUPS):
        for m in members:
            gid[m] = gi
    missing = [s for s in block if s not in gid]
    print("unmapped sectors:", missing)
    g10 = np.array([gid[s] for s in block])
    print("group sizes:", np.bincount(g10, minlength=10))

    # aggregation matrix S: 4800 x 960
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
    A2 = Z2.multiply(1.0 / x02[None, :]).tocsr()
    print("aggregated", A2.shape, "nnz", A2.nnz, "max colsum", A2.sum(axis=0).max())

    # group kappa (output-weighted within group across countries)
    kappa_sec = np.array([KAPPA.get(s, 0.10) for s in block])
    w = np.array([x0[c * 50:(c + 1) * 50].sum() for c in range(ncty)])
    kappa_g = np.zeros(10)
    for g in range(10):
        num = sum(w[c] * kappa_sec[s] for c in range(ncty) for s in range(50) if g10[s] == g)
        den = sum(w[c] for c in range(ncty) for s in range(50) if g10[s] == g)
        kappa_g[g] = num / den
    print("kappa groups", np.round(kappa_g, 3))

    shocks = np.load(SHOCKS)["shocks"]
    xs = shocks[0]
    xs2 = S.T @ xs
    c = xs2.copy()
    gap = np.maximum(x02 - xs2, 0.0)
    rate = np.array([kappa_g[g] for g in np.tile(np.arange(10), ncty)])
    need = float((rate * gap).sum())
    B = 0.25 * need
    print("need", need, "B", B, "gap sum", gap.sum())

    n2 = len(x02)
    I = sparse.identity(n2, format="csr")
    Z = sparse.csr_matrix((n2, n2))
    # capacity: x - r <= c
    C1 = sparse.hstack([I, -I], format="csr")
    # Leontief: x - A x <= f
    C2 = sparse.hstack([I - A2, Z], format="csr")
    # budget: sum r <= B
    C3 = sparse.hstack([sparse.csr_matrix((1, n2)), sparse.csr_matrix(rate.reshape(1, -1))], format="csr")
    A_ub = sparse.vstack([C1, C2, C3], format="csr")
    b_ub = np.concatenate([c, f2, [B]])
    obj = np.concatenate([-np.ones(n2), np.zeros(n2)])
    bounds = [(0, None)] * n2 + [(0, gap[i]) for i in range(n2)]

    print("LP", A_ub.shape, "nnz", A_ub.nnz)
    t0 = time.time()
    res = linprog(obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    dt = time.time() - t0
    print("status", res.status, res.message, "time %.2fs" % dt)
    if res.success:
        x = res.x[:n2]
        print("LP output", x.sum(), "vs shock output", c.sum(), "vs x0", x02.sum())
        print("gap closed", 100 * (1 - (x02.sum() - x.sum()) / (x02.sum() - c.sum())))


if __name__ == "__main__":
    main()