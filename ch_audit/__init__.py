"""ch_audit: Donor-level null benchmarking & power design for paired single-cell CH studies."""
from .core import (
    enumerate_signflips,
    within_donor_perm_null,
    empirical_power_atlas,
    donor_vs_cell_tradeoff,
    clone_fraction_skew_penalty,
    check_library_skew,
    welch_p_vec,
    donor_fe_ols_p_vec,
    paired_t_p_vec,
)

__version__ = "0.1.1"
__all__ = [
    "enumerate_signflips",
    "within_donor_perm_null",
    "empirical_power_atlas",
    "donor_vs_cell_tradeoff",
    "clone_fraction_skew_penalty",
    "check_library_skew",
    "welch_p_vec",
    "donor_fe_ols_p_vec",
    "paired_t_p_vec",
]
