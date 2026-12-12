# -*- coding: utf-8 -*-
"""Budget-constrained recovery experiments with partial repair.

Each period a spending cap B/T is available (unspent cap carries over).
A unit i has a remaining output gap and a cost rate per unit of gap,
rate_i = kappa_s * exp(eps_i). Repairing is done in proportion to the
money spent, so large units can be restored over several periods.
"""

from __future__ import annotations

import numpy as np

from model import fixed_point

# Cost of restoring one unit of lost output, by industry (fraction of lost output).
KAPPA = {
    "A01": 0.05, "A02": 0.05, "A03": 0.05,
    "B05": 0.10, "B06": 0.10, "B07": 0.10, "B08": 0.10, "B09": 0.10,
    "C10T12": 0.08, "C13T15": 0.08, "C16": 0.10, "C17_18": 0.12, "C19": 0.20,
    "C20": 0.20, "C21": 0.15, "C22": 0.12, "C23": 0.15, "C24A": 0.20,
    "C24B": 0.20, "C25": 0.15, "C26": 0.25, "C27": 0.20, "C28": 0.20,
    "C29": 0.25, "C301": 0.25, "C302T309": 0.25, "C31T33": 0.15,
    "D": 0.30, "E": 0.25, "F": 0.30,
    "G": 0.05, "H49": 0.10, "H50": 0.10, "H51": 0.10, "H52": 0.08, "H53": 0.08,
    "I": 0.08, "J58T60": 0.05, "J61": 0.08, "J62_63": 0.05, "K": 0.03,
    "L": 0.05, "M": 0.05, "N": 0.05, "O": 0.03, "P": 0.05, "Q": 0.08,
    "R": 0.05, "S": 0.05, "T": 0.0,
}


def initial_shock(A, f, x0, idx, severity):
    c = x0.copy()
    for i, sev in zip(idx, severity):
        c[i] *= (1.0 - sev)
    x_shock, it, _ = fixed_point(A, f, c)
    return x_shock


def run_recovery(A, f, x0, labels, industries, x_shock, budget_frac,
                 strategy="greedy", T=12, sigma=0.6, seed=20261211,
                 a=1.0, b=1.0, c_power=0.5, kappa_flat=False,
                 kappa_scale=1.0, partial=True,
                 kappa_noise=0.0, kappa_shuffle=False, kappa_array=None,
                 rate_override=None, carryover=True, cost_power=1.0,
                 rate_noise=0.0):
    n = len(x0)
    y0 = float(x0.sum())
    shock_loss = y0 - float(x_shock.sum())
    gap0 = x0 - x_shock

    rng = np.random.default_rng(seed)
    if kappa_array is not None:
        kappa = np.asarray(kappa_array, dtype=float)
    elif kappa_flat:
        kappa = np.full(n, 0.15)
    else:
        kappa = np.array([KAPPA.get(ind, 0.1) for ind in industries])
    kappa = kappa * kappa_scale
    if kappa_noise > 0:
        kappa = kappa * np.exp(rng.normal(0.0, kappa_noise, n))
    if kappa_shuffle:
        kappa = rng.permutation(kappa)
    if rate_override is not None:
        rate = np.asarray(rate_override, dtype=float)
    else:
        rate = kappa * np.exp(rng.normal(0.0, sigma, n))
    rate_obs = rate if rate_noise <= 0 else rate * np.exp(rng.normal(0.0, rate_noise, n))
    supply = np.asarray(A.sum(axis=1)).ravel()

    need = float((rate * gap0 ** cost_power).sum())
    total_budget = budget_frac * need
    cap = total_budget / T
    available = 0.0
    spend = 0.0

    c = x_shock.copy()
    curve = []

    for _ in range(T):
        available = available + cap if carryover else cap
        x, _, _ = fixed_point(A, f, c)
        curve.append(float(x.sum()))

        rem = x0 - c
        cand = np.where(rem > 1e-6)[0]
        if len(cand) == 0 or available <= 1e-9:
            continue

        if strategy == "random":
            order = rng.permutation(cand)
        elif strategy == "size":
            order = cand[np.argsort(-rem[cand])]
        elif strategy == "degree":
            order = cand[np.argsort(-supply[cand])]
        elif strategy == "cheapest":
            order = cand[np.argsort(rate_obs[cand])]
        elif strategy == "totalcost":
            order = cand[np.argsort(rate_obs[cand] * rem[cand])]
        elif strategy == "index":
            score = (rem[cand] ** a) / np.maximum(rate_obs[cand], 1e-12) ** b
            order = cand[np.argsort(-score)]
        elif strategy == "greedy":
            score = (supply[cand] ** c_power) * rem[cand] / np.maximum(rate_obs[cand], 1e-12)
            order = cand[np.argsort(-score)]
        else:
            raise ValueError(strategy)

        for i in order:
            if available <= 1e-9:
                break
            full_cost = rate[i] * rem[i] ** cost_power
            if full_cost <= available:
                c[i] = x0[i]
                available -= full_cost
                spend += full_cost
            elif partial:
                frac = (available / full_cost) ** (1.0 / cost_power) if cost_power != 1.0 else available / full_cost
                c[i] += frac * rem[i]
                spend += available
                available = 0.0
            else:
                continue

    curve = np.asarray(curve)
    lam = float(np.mean((y0 - curve) / y0))
    target = 0.05 * shock_loss
    t95 = T + 1
    hit = np.where((y0 - curve) <= target)[0]
    if len(hit):
        t95 = int(hit[0] + 1)
    return {
        "curve": curve,
        "lambda": lam,
        "t95": t95,
        "spend": spend,
        "repaired": int((c > x_shock + 1e-9).sum()),
        "final_loss": float((y0 - curve[-1]) / y0),
        "budget": total_budget,
        "need": need,
        "gap_closed": float(1.0 - (y0 - curve[-1]) / shock_loss) if shock_loss > 0 else 1.0,
    }