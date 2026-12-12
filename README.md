# MSIE 2027 reproducibility package

**Paper:** Cascade Disruption and Recovery Prioritization in Global Supply Chains: A Cost–Resilience Trade-off

**Authors:** Guangxun XU, Jichao LI, Minghao LI, Jianbin SUN

This repository contains the code, processed simulation outputs and figure scripts needed to reproduce the tables and figures in the manuscript.

## 1. What is included

```
src/                 core model code (ICIO parsing, cascade, recovery)
scripts/             experiment and figure scripts
outputs/             processed CSV results and the four English figures
README.md            this file
DATA.md              data source, expected files and field notes
requirements.txt     Python dependencies
LICENSE              MIT for code, CC BY 4.0 for documentation
CITATION.cff         citation metadata
```

The raw OECD ICIO tables are **not** included. They are subject to OECD terms of use and must be downloaded separately; see `DATA.md`.

## 2. Environment

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

## 3. Data

Download the OECD Inter-Country Input–Output (ICIO) tables, 2026 edition, and place the 2024 and 2019 SML files at:

```
data/2024_SML.csv
data/2019_SML.csv
```

Then rebuild the cached arrays:

```bash
python scripts/01_validate.py
```

`01_validate.py` checks the row and column identities, writes `data/cache_2024.npz` and `data/cache_2019.npz`, and prints the network statistics reported in Section 3.1.

## 4. Run order

```bash
python scripts/01_validate.py
python scripts/02_single_shock.py
python scripts/03_multi_shock.py
python scripts/04_recovery.py
python scripts/05_p0.py
python scripts/07_p1.py
python scripts/09_kappa.py
python scripts/10_stats.py
python scripts/12_lp_benchmark.py
python scripts/13_partial.py
python scripts/14_extra.py
python scripts/15_summary.py
python scripts/24_figures_en.py
```

Some steps write shard files and can be parallelised; `05_p0.py` and `07_p1.py` accept `--merge` after the shards finish.

## 5. Output-to-table/figure map

| Manuscript item | Source |
|---|---|
| Table 1 | `outputs/p0_runs.csv` |
| Table 2 | `outputs/p1_runs.csv`, `outputs/extra_*.csv`, `outputs/p2_kappa_runs.csv` |
| Table 3 | `outputs/lp_benchmark.csv` |
| Figure 1 | `outputs/loss_by_unit_single_shock_CHN_C26_2024.csv` |
| Figure 2 | `outputs/p0_runs.csv` |
| Figure 3 | `outputs/p0_runs.csv` (`kappa_flat`, `sigma` columns) |
| Figure 4 | `outputs/extra_*.csv`, `outputs/partial_shocks.csv` |

## 6. Parameters and seeds

- Recovery horizon: 12 periods.
- Budget: 25%, 50%, 75% of total repair need.
- Cost dispersion: sigma = 0.6 (baseline), 0 (homogeneous), 1.0 (high dispersion).
- Sector cost coefficient: 0.03–0.30, ten groups.
- Random seed: 20261211.
- Main random-shock sample: 20 draws; extension: 50 draws.
- Multi-point sample: 20 cost-noise seeds.

## 7. License

Code is released under the MIT License. Documentation and processed results are released under CC BY 4.0. The OECD ICIO source data remain under OECD terms and are not redistributed.

## 8. Citation

If you use this package, please cite the paper and the repository DOI recorded in `CITATION.cff`.