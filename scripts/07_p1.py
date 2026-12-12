# -*- coding: utf-8 -*-
"""P1 robustness experiments (2019 repeat, multi-shock, total-cost, kappa, full repair)."""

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

C24 = ROOT / "data" / "cache_2024.npz"
C19 = ROOT / "data" / "cache_2019.npz"
S19 = ROOT / "data" / "shocks_2019.npz"
SM = ROOT / "data" / "shocks_multi.npz"
S24 = ROOT / "data" / "shocks_p0.npz"

STRATS = ["random", "cheapest", "size", "degree", "index"]
_YCACHE = {}
_SHOCKS = {}


def build_cache(year, path):
    icio = io_icio.load(ROOT / "data" / f"{year}_SML.csv", year=year)
    A = icio.A()
    inds = [s for _, s in (io_icio.split_label(l) for l in icio.labels)]
    np.savez(path, data=A.data, indices=A.indices, indptr=A.indptr,
             shape=np.array(A.shape), f=icio.f, x=icio.x,
             industries=np.array(inds))
    print("cache saved:", path)


def load_cache(path):
    d = np.load(path, allow_pickle=True)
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


def prepare():
    if not C19.exists():
        build_cache(2019, C19)
    A19, f19, x19, _ = load_cache(C19)
    print("preparing 20 shocks for 2019 ...")
    np.savez(S19, shocks=np.array([make_shock(x19, A19, f19, 1000 + i) for i in range(20)]))

    A24, f24, x24, _ = load_cache(C24)
    labels = io_icio.load(ROOT / "data" / "2024_SML.csv", year=2024).labels
    idx = {lab: i for i, lab in enumerate(labels)}
    c = x24.copy()
    for lab, sev in (("CHN_C26", 0.5), ("TWN_C26", 0.5), ("DEU_C29", 0.5)):
        c[idx[lab]] *= (1.0 - sev)
    xs, _, _ = fixed_point(A24, f24, c)
    np.savez(SM, shock=xs)
    print("prepared multi shock")


def _labels_2024():
    return io_icio.load(ROOT / "data" / "2024_SML.csv", year=2024).labels


def get_year(year):
    if year not in _YCACHE:
        _YCACHE[year] = load_cache(C19 if year == 2019 else C24)
    return _YCACHE[year]


def get_shocks():
    if "19" not in _SHOCKS:
        _SHOCKS["19"] = np.load(S19)["shocks"]
        _SHOCKS["24"] = np.load(S24)["shocks"]
        _SHOCKS["multi"] = np.load(SM)["shock"]
    return _SHOCKS


def build_tasks():
    tasks = []
    for i in range(20):
        for s in STRATS:
            for B in (0.25, 0.75):
                tasks.append(dict(year=2019, shock=f"19_r{i}", strategy=s, budget=B,
                                  sigma=0.6, kappa_scale=1.0, partial=True,
                                  seed=20261211, a=1.0, b=1.0))
    for s in STRATS:
        for B in (0.25, 0.75):
            for k in range(5):
                tasks.append(dict(year=2024, shock="24_multi", strategy=s, budget=B,
                                  sigma=0.6, kappa_scale=1.0, partial=True,
                                  seed=20261211 + k, a=1.0, b=1.0))
    for i in range(20):
        for B in (0.25, 0.75):
            tasks.append(dict(year=2024, shock=f"24_r{i}", strategy="totalcost", budget=B,
                              sigma=0.6, kappa_scale=1.0, partial=True,
                              seed=20261211, a=1.0, b=1.0))
    for i in range(8):
        for ks in (0.5, 1.5):
            for s in STRATS:
                for B in (0.25, 0.75):
                    tasks.append(dict(year=2024, shock=f"24_r{i}", strategy=s, budget=B,
                                      sigma=0.6, kappa_scale=ks, partial=True,
                                      seed=20261211, a=1.0, b=1.0))
    for i in range(5):
        for s in STRATS:
            for B in (0.25, 0.75):
                tasks.append(dict(year=2024, shock=f"24_r{i}", strategy=s, budget=B,
                                  sigma=0.6, kappa_scale=1.0, partial=False,
                                  seed=20261211, a=1.0, b=1.0))
    return tasks


def run_task(t):
    A, f, x0, inds = get_year(t["year"])
    sh = get_shocks()
    shock = sh["19"][int(t["shock"].split("_r")[1])] if t["year"] == 2019 else (
        sh["multi"] if t["shock"] == "24_multi" else sh["24"][int(t["shock"].split("_r")[1])])
    r = run_recovery(A, f, x0, [], inds, shock,
                     budget_frac=t["budget"], strategy=t["strategy"], T=12,
                     sigma=t["sigma"], seed=t["seed"], a=t["a"], b=t["b"],
                     kappa_scale=t["kappa_scale"], partial=t["partial"])
    row = dict(t)
    row.update(mean_loss=100 * r["lambda"], gap_closed=100 * r["gap_closed"],
               spend_frac=r["spend"] / max(r["need"], 1e-9), t95=r["t95"])
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    if args.prepare:
        prepare()
        return

    if args.merge:
        parts = sorted(ROOT.glob("outputs/p1_shard_*.csv"))
        df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        df = df.drop_duplicates(subset=["year", "shock", "strategy", "budget",
                                        "sigma", "kappa_scale", "partial", "seed"])
        out = ROOT / "outputs" / "p1_runs.csv"
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print("merged", len(parts), "shards ->", out, "rows", len(df))
        return

    assert args.shard is not None
    tasks = build_tasks()
    mine = tasks[args.shard::args.nshards]
    print(f"shard {args.shard}/{args.nshards}: {len(mine)} of {len(tasks)} tasks", flush=True)
    rows = []
    for k, t in enumerate(mine, 1):
        rows.append(run_task(t))
        if k % 10 == 0:
            print(f"  {k}/{len(mine)}", flush=True)
    out = ROOT / "outputs" / f"p1_shard_{args.shard}.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print("saved:", out)


if __name__ == "__main__":
    main()