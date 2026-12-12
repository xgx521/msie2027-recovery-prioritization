# -*- coding: utf-8 -*-
"""Read OECD ICIO 2026 SML CSV files into labeled arrays.

The SML file is one wide matrix per year:
  - 4,800 unit rows (96 economies x 50 industries) + TLS, VA, OUT rows
  - 4,800 intermediate-use columns + 96*6 final-demand columns + OUT column
  - values in current USD million
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

N_UNITS = 96 * 50
N_FD_COLS = 96 * 6

# 50 ISIC Rev.4 activities used by the 2026 edition (some codes contain "_").
INDUSTRIES = [
    "A01", "A02", "A03", "B05", "B06", "B07", "B08", "B09",
    "C10T12", "C13T15", "C16", "C17_18", "C19", "C20", "C21", "C22",
    "C23", "C24A", "C24B", "C25", "C26", "C27", "C28", "C29",
    "C301", "C302T309", "C31T33", "D", "E", "F", "G",
    "H49", "H50", "H51", "H52", "H53", "I",
    "J58T60", "J61", "J62_63", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
]
_INDUSTRIES_BY_LEN = sorted(INDUSTRIES, key=len, reverse=True)


@dataclass
class Icio:
    year: int
    labels: list
    Z: sparse.csr_matrix
    f: np.ndarray
    x: np.ndarray
    va: np.ndarray
    tls: np.ndarray

    @property
    def n(self) -> int:
        return self.Z.shape[0]

    @property
    def countries(self) -> list:
        return sorted({c for c, _ in (split_label(lab) for lab in self.labels)})

    @property
    def industries(self) -> list:
        return sorted({s for _, s in (split_label(lab) for lab in self.labels)})

    def A(self) -> sparse.csr_matrix:
        """Technical coefficient matrix, zero columns where output is zero."""
        inv = np.zeros_like(self.x)
        nz = self.x > 0
        inv[nz] = 1.0 / self.x[nz]
        return (self.Z @ sparse.diags(inv)).tocsr()

    def row_error(self) -> np.ndarray:
        s = np.asarray(self.Z.sum(axis=1)).ravel() + self.f
        return np.abs(s - self.x) / np.maximum(np.abs(self.x), 1.0)

    def col_error(self) -> np.ndarray:
        s = np.asarray(self.Z.sum(axis=0)).ravel() + self.va + self.tls
        return np.abs(s - self.x) / np.maximum(np.abs(self.x), 1.0)


def load(path, year: int | None = None) -> Icio:
    path = Path(path)
    if year is None:
        year = int(path.stem.split("_")[0])
    df = pd.read_csv(path, index_col=0, low_memory=False)
    if df.shape[0] < N_UNITS + 3 or df.shape[1] < N_UNITS + N_FD_COLS + 1:
        raise ValueError(f"unexpected table shape {df.shape}")

    labels = [str(s) for s in df.index[:N_UNITS]]
    cols = [str(s) for s in df.columns[:N_UNITS]]
    if labels != cols:
        raise ValueError("row and column unit labels differ")

    Z = sparse.csr_matrix(df.iloc[:N_UNITS, :N_UNITS].to_numpy(np.float64))
    f = df.iloc[:N_UNITS, N_UNITS:N_UNITS + N_FD_COLS].to_numpy(np.float64).sum(axis=1)
    x = df.iloc[:N_UNITS, -1].to_numpy(np.float64)
    va = df.loc["VA"].to_numpy(np.float64)[:N_UNITS]
    tls = df.loc["TLS"].to_numpy(np.float64)[:N_UNITS]
    return Icio(year, labels, Z, f, x, va, tls)


def split_label(label: str) -> tuple:
    """Split "COUNTRY_INDUSTRY" where country codes may contain "_" (e.g. S8_X)."""
    for ind in _INDUSTRIES_BY_LEN:
        suffix = "_" + ind
        if label.endswith(suffix):
            return label[:-len(suffix)], ind
    raise ValueError(f"cannot parse unit label: {label}")


def summary(icio: Icio) -> dict:
    re = icio.row_error()
    ce = icio.col_error()
    out = icio.x
    return {
        "year": icio.year,
        "units": icio.n,
        "edges": int(icio.Z.nnz),
        "density_pct": 100.0 * icio.Z.nnz / (icio.n * icio.n),
        "world_output_musd": float(out.sum()),
        "zero_output_units": int((out == 0).sum()),
        "row_err_median": float(np.median(re)),
        "row_err_p99": float(np.percentile(re, 99)),
        "row_err_max": float(re.max()),
        "row_err_gt_1e3": int((re > 1e-3).sum()),
        "col_err_median": float(np.median(ce)),
        "col_err_p99": float(np.percentile(ce, 99)),
        "col_err_max": float(ce.max()),
        "col_err_gt_1e3": int((ce > 1e-3).sum()),
    }