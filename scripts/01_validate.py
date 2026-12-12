# -*- coding: utf-8 -*-
"""Validate the 2024 ICIO table and print network statistics."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

import io_icio

YEAR = 2024


def main() -> None:
    path = ROOT / "data" / f"{YEAR}_SML.csv"
    icio = io_icio.load(path, year=YEAR)
    s = io_icio.summary(icio)

    lines = []
    lines.append(f"ICIO {YEAR} SML validation")
    lines.append("=" * 60)
    for k, v in s.items():
        if isinstance(v, float):
            lines.append(f"{k:22s} {v:,.6g}")
        else:
            lines.append(f"{k:22s} {v:,}")

    countries = icio.countries
    industries = icio.industries
    lines.append(f"{'countries':22s} {len(countries):,}")
    lines.append(f"{'industries':22s} {len(industries):,}")

    x = icio.x
    order = np.argsort(-x)[:10]
    lines.append("")
    lines.append("Top 10 units by output (million USD):")
    for i in order:
        lines.append(f"  {icio.labels[i]:12s} {x[i]:12,.0f}")

    cty = {}
    for i, lab in enumerate(icio.labels):
        c, _ = io_icio.split_label(lab)
        cty[c] = cty.get(c, 0.0) + x[i]
    lines.append("")
    lines.append("Top 10 economies by output (million USD):")
    for c, v in sorted(cty.items(), key=lambda kv: -kv[1])[:10]:
        lines.append(f"  {c:6s} {v:14,.0f}")

    sec = {}
    for i, lab in enumerate(icio.labels):
        _, sname = io_icio.split_label(lab)
        sec[sname] = sec.get(sname, 0.0) + x[i]
    lines.append("")
    lines.append("Top 10 industries by output (million USD):")
    for c, v in sorted(sec.items(), key=lambda kv: -kv[1])[:10]:
        lines.append(f"  {c:8s} {v:14,.0f}")

    text = "\n".join(lines)
    print(text)
    out = ROOT / "outputs" / f"validation_{YEAR}.txt"
    out.write_text(text + "\n", encoding="utf-8")
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()