"""Runnable worked example for ch-audit using a synthetic CH-like pilot dataset."""
import numpy as np
from ch_audit import (
    enumerate_signflips,
    within_donor_perm_null,
    empirical_power_atlas,
    donor_vs_cell_tradeoff,
    clone_fraction_skew_penalty,
)

rng = np.random.default_rng(42)
K, G = 6, 200
mut_mats, wt_mats = [], []
for n_m, n_w in [(30, 300), (60, 120), (150, 90), (45, 250), (100, 100), (80, 150)]:
    u_d = rng.normal(0.0, 0.7, size=(G, 1))
    mut_mats.append(u_d + rng.normal(0.0, 2.5, size=(G, n_m)))
    wt_mats.append(u_d + rng.normal(0.0, 2.5, size=(G, n_w)))

sf_sum, _ = enumerate_signflips(mut_mats, wt_mats)
wd_sum, _ = within_donor_perm_null(mut_mats, wt_mats, n_reps=15, seed=0)
sds = np.column_stack([m.mean(1) - w.mean(1) for m, w in zip(mut_mats, wt_mats)]).std(1, ddof=1)
atlas = empirical_power_atlas(sds, k_grid=(6, 10, 15, 20), delta_grid=(0.3, 0.5, 1.0))
print("Sign-flip summary:", sf_sum)
print("Pure-zero within-donor perm:", wd_sum)
print("\nPower atlas sample:\n", atlas.head(8).to_string(index=False))
