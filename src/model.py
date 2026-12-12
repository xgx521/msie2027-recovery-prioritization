# -*- coding: utf-8 -*-
"""Propagation and recovery primitives for the ICIO supply-chain model."""

from __future__ import annotations

import numpy as np


def fixed_point(A, f, capacity, tol: float = 1e-6, max_iter: int = 3000):
    """Greatest fixed point of x = min(capacity, A x + f).

    Starts from the capacity vector, so the sequence is monotone decreasing.
    Returns (x, iterations, last_change).
    """
    x = capacity.copy()
    change = np.inf
    it = 0
    for it in range(1, max_iter + 1):
        x_new = np.minimum(capacity, A @ x + f)
        change = float(np.max(np.abs(x_new - x)))
        x = x_new
        if change < tol:
            break
    return x, it, change


def shock_capacity(x0: np.ndarray, idx, severity: float = 1.0) -> np.ndarray:
    """Reduce capacity of the selected units by `severity` (1.0 = full stop)."""
    c = x0.copy()
    c[np.asarray(idx)] *= (1.0 - severity)
    return c