# `ch-audit`: Donor-Level Null Benchmarking & Power Design for Paired Single-Cell CH Cohorts

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25470447.svg)](https://doi.org/10.5281/zenodo.25470447)

Open, reusable Python package (`https://github.com/Jie-Wang001X/ch-audit`, current local release `v0.1.1`; prior `v0.1.0` Zenodo DOI: `10.5281/zenodo.25470447`; concept DOI: `10.5281/zenodo.25470446`) extracted from the accompanying *HemaSphere* study:
*"Empirical Power Atlas, Null Benchmarks, and Design Rules for Paired Single-Cell Clonal Hematopoiesis Cohorts"*.

## Installation

```bash
cd toolkit
pip install -e .
```

## Quick Start

### Python API

```python
from ch_audit import (
    enumerate_signflips,
    within_donor_perm_null,
    empirical_power_atlas,
    donor_vs_cell_tradeoff,
    clone_fraction_skew_penalty,
)

# mut_mats, wt_mats: lists of K donor arrays, each shape (G_genes, n_cells_donor_k)
sf_summary, sf_dist = enumerate_signflips(mut_mats, wt_mats)         # exact 2^K - 2 flips (K<=12)
wd_summary, wd_dist = within_donor_perm_null(mut_mats, wt_mats)      # pure H0 within-donor perm + 3 methods
power_df = empirical_power_atlas(between_donor_sds, pi1=0.05)        # K x delta nominal & BH-FDR power
tradeoff_df = donor_vs_cell_tradeoff(mut_mats, wt_mats)              # donor count vs cells/donor saturation
skew_df = clone_fraction_skew_penalty(mut_mats, wt_mats)             # VAF / clone-fraction skew penalty
```

### Command Line

```bash
# Exact two-sided sign-flip p-value floor table (K=3..12)
ch-audit floor --k-min 3 --k-max 12

# Empirical K x delta power atlas directly from any pilot paired-DE CSV
ch-audit power --de-csv results/de_oxford_flow_DNMT3A_intrinsic.csv --sd-col sd --pi1 0.05 --out power_atlas.csv

# Heuristic check for extreme pseudobulk library-size skew (>=80x at K<=6)
ch-audit check-skew --k 4 --libs 503886 7881594 2852507 13493127 46460937 69445789 23372329 28686276
```

## Worked Example & Tests

```bash
PYTHONPATH=. python examples/demo_pilot_audit.py
PYTHONPATH=. python -m unittest discover -s tests -v
```

## Changelog

- **v0.1.1 (2026-12-22)**: Fixed `nct_power()` so large `|ncp|` values no longer return `1.0` when `t_c` is also large (now uses exact `scipy.stats.nct` with an overflow-free 512-point chi-square/normal quadrature fallback). Updated `check_library_skew()` heuristic default from `20x` to `80x` (calibrated against Oxford DNMT3A/SF3B1 vs TET2). Added regression unit tests. Note: `donor_vs_cell_tradeoff()` and `clone_fraction_skew_penalty()` operate on the scale of the input matrices; pass pseudobulk-scale data or use cell-subsampling scripts for `log2(CPM_pb + 1)` power modeling.

## Citation

Permanently archived via Zenodo: **`doi:10.5281/zenodo.25470447`** (`v0.1.0`) / concept DOI **`10.5281/zenodo.25470446`**. Push and tag `v0.1.1` on GitHub to mint the `v0.1.1` version DOI under the same concept DOI. See `CITATION.cff`.
