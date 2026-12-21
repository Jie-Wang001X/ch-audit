# `ch-audit`: Donor-Level Null Benchmarking & Power Design for Paired Single-Cell CH Cohorts

Open, reusable Python package extracted from the accompanying *HemaSphere* study:
*"Cell-Level Differential Expression Hits Are Indistinguishable From Donor-Level Sign-Flip Null Distributions Across Paired Single-Cell Clonal Hematopoiesis Cohorts"*.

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

# Screen pseudobulk library-size skew for limma-voom small-K inflation risk
ch-audit check-skew --k 4 --libs 503886 7881594 2852507 13493127 46460937 69445789 23372329 28686276
```

## Worked Example & Tests

```bash
PYTHONPATH=. python examples/demo_pilot_audit.py
PYTHONPATH=. python -m unittest discover -s tests -v
```

## Publishing to GitHub + Zenodo (2-minute DOI minting)

`LICENSE` (MIT), `CITATION.cff`, `.zenodo.json`, and `.github/workflows/ci.yml` are pre-configured. After pushing `toolkit/` to a public GitHub repository, enable the repository in Zenodo and create a GitHub release `v0.1.0` to mint a permanent DOI.
