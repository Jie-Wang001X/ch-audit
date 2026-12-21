"""Unit tests for ch_audit using Python stdlib unittest (zero extra test dependencies)."""
import unittest
import numpy as np
from ch_audit import (
    enumerate_signflips,
    within_donor_perm_null,
    empirical_power_atlas,
    donor_vs_cell_tradeoff,
    clone_fraction_skew_penalty,
    check_library_skew,
)


def _make_synthetic_cohort(k=4, g=60, n_cells=30, donor_sd=0.8, delta=0.0, seed=0):
    rng = np.random.default_rng(seed)
    mut_mats, wt_mats = [], []
    for _ in range(k):
        u_d = rng.normal(0.0, donor_sd, size=(g, 1))
        w = u_d + rng.normal(0.0, 1.0, size=(g, n_cells))
        m = u_d + delta + rng.normal(0.0, 1.0, size=(g, n_cells))
        mut_mats.append(m)
        wt_mats.append(w)
    return mut_mats, wt_mats


class TestChAudit(unittest.TestCase):
    def test_exact_signflip_counts_and_floor(self):
        m, w = _make_synthetic_cohort(k=4, g=50, n_cells=25, seed=1)
        summary, df = enumerate_signflips(m, w)
        self.assertEqual(summary["mode"], "exact")
        self.assertEqual(summary["n_flips_evaluated"], 7)
        self.assertAlmostEqual(summary["exact_p_min"], 0.125, places=12)
        self.assertEqual(len(df), 7)

    def test_within_donor_perm_null_calibration(self):
        m, w = _make_synthetic_cohort(k=5, g=100, n_cells=30, delta=0.0, seed=2)
        summary, df = within_donor_perm_null(m, w, n_reps=10, seed=3)
        self.assertEqual(len(df), 10)
        self.assertTrue(0.0 <= summary["pb_t_p05_mean_pct"] <= 15.0)

    def test_power_atlas_monotonic(self):
        sds = np.full(200, 0.5)
        atlas = empirical_power_atlas(sds, k_grid=(6, 12, 24), delta_grid=(0.2, 0.5))
        sub = atlas[atlas["delta_log2FC"] == 0.5].sort_values("K")
        self.assertTrue(sub["power_nom05"].is_monotonic_increasing)

    def test_tradeoff_and_skew(self):
        m, w = _make_synthetic_cohort(k=6, g=80, n_cells=40, seed=4)
        tc = donor_vs_cell_tradeoff(m, w, k_grid=(6, 12), n_cells_grid=(25, 100, 500), delta=0.5)
        sk = clone_fraction_skew_penalty(m, w, n_total_per_donor=200, k_grid=(6, 12), fractions=(0.1, 0.5), delta=0.5)
        self.assertEqual(len(tc), 6)
        self.assertEqual(len(sk), 4)
        self.assertTrue((tc["pct_of_asymptotic_power"] > 0).all())
        self.assertTrue((sk["power_nom05"] > 0).all())

    def test_check_library_skew_flag(self):
        r_hi = check_library_skew([5e5, 6.9e7, 8e6, 2.8e7], k_donors=4)
        self.assertTrue(r_hi["voom_smallK_risk_flag"])
        self.assertGreater(r_hi["max_min_ratio"], 100.0)
        r_lo = check_library_skew([1e7, 1.5e7, 2e7, 1.8e7], k_donors=4)
        self.assertFalse(r_lo["voom_smallK_risk_flag"])

    def test_signflip_monte_carlo_fallback(self):
        m, w = _make_synthetic_cohort(k=13, g=20, n_cells=15, seed=9)
        summary, df = enumerate_signflips(m, w, max_exact_k=12, n_mc=12, seed=9)
        self.assertEqual(summary["mode"], "monte_carlo")
        self.assertEqual(len(df), 12)


if __name__ == "__main__":
    unittest.main()
