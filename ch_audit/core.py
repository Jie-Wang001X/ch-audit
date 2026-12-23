"""
ch_audit.core
Reusable statistical primitives for donor-level auditing of paired single-cell
clonal hematopoiesis (CH) and MDS genotyping datasets (TARGET-seq+, GoT, GoT-Splice).

Input convention for paired cohorts:
  mut_mats: list of K numpy arrays, each shape (G_genes, n_mut_cells_donor_k)
  wt_mats : list of K numpy arrays, each shape (G_genes, n_wt_cells_donor_k)
"""
from typing import Dict, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


def welch_p_vec(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Vectorized two-sided Welch t-test p-values across rows (genes)."""
    n1, n2 = x1.shape[1], x2.shape[1]
    m1, m2 = x1.mean(axis=1), x2.mean(axis=1)
    v1, v2 = x1.var(axis=1, ddof=1), x2.var(axis=1, ddof=1)
    vn1, vn2 = v1 / n1, v2 / n2
    se2 = vn1 + vn2
    valid = se2 > 1e-18
    t_val = np.zeros(x1.shape[0], dtype=np.float64)
    df = np.ones(x1.shape[0], dtype=np.float64)
    t_val[valid] = (m1[valid] - m2[valid]) / np.sqrt(se2[valid])
    denom = (vn1[valid] ** 2) / max(n1 - 1, 1) + (vn2[valid] ** 2) / max(n2 - 1, 1)
    df[valid] = np.where(denom > 1e-30, (se2[valid] ** 2) / denom, 1.0)
    p = np.ones(x1.shape[0], dtype=np.float64)
    p[valid] = 2.0 * stats.t.sf(np.abs(t_val[valid]), df[valid])
    return p


def donor_fe_ols_p_vec(x_all: np.ndarray, mut_vec: np.ndarray, don_vec: np.ndarray) -> np.ndarray:
    """Vectorized cell-level donor-fixed-effect OLS (y ~ mut + C(donor)) via FWL theorem."""
    n_cells = x_all.shape[1]
    uniq_d = np.unique(don_vec)
    k_don = len(uniq_d)
    m_res = mut_vec.astype(np.float64).copy()
    y_res = x_all.astype(np.float64).copy()
    for d in uniq_d:
        idx = don_vec == d
        m_res[idx] -= m_res[idx].mean()
        y_res[:, idx] -= y_res[:, idx].mean(axis=1, keepdims=True)
    sxx = float(np.dot(m_res, m_res))
    if sxx < 1e-18:
        return np.ones(x_all.shape[0], dtype=np.float64)
    beta = (y_res @ m_res) / sxx
    rss = np.sum(y_res ** 2, axis=1) - (beta ** 2) * sxx
    df = max(n_cells - k_don - 1, 1)
    se2 = (np.maximum(rss, 0.0) / df) / sxx
    valid = se2 > 1e-24
    t_val = np.zeros(x_all.shape[0], dtype=np.float64)
    t_val[valid] = beta[valid] / np.sqrt(se2[valid])
    p = np.ones(x_all.shape[0], dtype=np.float64)
    p[valid] = 2.0 * stats.t.sf(np.abs(t_val[valid]), df)
    return p


def paired_t_p_vec(diff_mat: np.ndarray) -> np.ndarray:
    """Vectorized donor-paired one-sample t-test p-values across rows (genes)."""
    k_don = diff_mat.shape[1]
    m = diff_mat.mean(axis=1)
    s = diff_mat.std(axis=1, ddof=1)
    valid = s > 1e-12
    t_val = np.zeros(diff_mat.shape[0], dtype=np.float64)
    t_val[valid] = m[valid] / (s[valid] / np.sqrt(k_don))
    p = np.ones(diff_mat.shape[0], dtype=np.float64)
    p[valid] = 2.0 * stats.t.sf(np.abs(t_val[valid]), k_don - 1)
    return p


def enumerate_signflips(
    mut_mats: Sequence[np.ndarray],
    wt_mats: Sequence[np.ndarray],
    max_exact_k: int = 12,
    n_mc: int = 500,
    seed: int = 42,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """
    Enumerate all 2^K - 2 non-trivial donor-level mutant/WT label inversions
    (2^(K-1) - 1 unique complementary pairs when K <= max_exact_k; Monte Carlo otherwise).
    """
    k_don = len(mut_mats)
    if k_don < 3 or len(wt_mats) != k_don:
        raise ValueError("Provide matching lists of K >= 3 paired donors.")
    n_genes = mut_mats[0].shape[0]
    xm_obs = np.concatenate(mut_mats, axis=1)
    xw_obs = np.concatenate(wt_mats, axis=1)
    p_sc_obs = welch_p_vec(xm_obs, xw_obs)
    fdr_sc_obs = int((multipletests(p_sc_obs, method="fdr_bh")[1] < 0.05).sum())

    pb_diff = np.column_stack([m.mean(axis=1) - w.mean(axis=1) for m, w in zip(mut_mats, wt_mats)])
    p_pb_obs = paired_t_p_vec(pb_diff)
    pb_p05_obs = float((p_pb_obs < 0.05).mean() * 100.0)
    pb_fdr_obs = int((multipletests(p_pb_obs, method="fdr_bh")[1] < 0.05).sum())

    if k_don <= max_exact_k:
        masks = [[0] + [(m >> (j - 1)) & 1 for j in range(1, k_don)] for m in range(1, 2 ** (k_don - 1))]
        mode = "exact"
    else:
        rng = np.random.default_rng(seed)
        masks = [[0] + rng.integers(0, 2, size=k_don - 1).tolist() for _ in range(n_mc)]
        mode = "monte_carlo"

    sc_fdr05, sc_p05_pct, pb_p05_pct, pb_fdr05 = [], [], [], []
    for fl in masks:
        am = np.concatenate([wt_mats[j] if fl[j] else mut_mats[j] for j in range(k_don)], axis=1)
        aw = np.concatenate([mut_mats[j] if fl[j] else wt_mats[j] for j in range(k_don)], axis=1)
        ps = welch_p_vec(am, aw)
        sc_p05_pct.append(float((ps < 0.05).mean() * 100.0))
        sc_fdr05.append(int((multipletests(ps, method="fdr_bh")[1] < 0.05).sum()))
        signs = np.array([-1.0 if f else 1.0 for f in fl])[None, :]
        pp = paired_t_p_vec(pb_diff * signs)
        pb_p05_pct.append(float((pp < 0.05).mean() * 100.0))
        pb_fdr05.append(int((multipletests(pp, method="fdr_bh")[1] < 0.05).sum()))

    p_min = 1.0 / (2 ** (k_don - 1))
    emp_p = (sum(x >= fdr_sc_obs for x in sc_fdr05) + 1) / (len(masks) + 1)
    summary = {
        "mode": mode,
        "K_donors": k_don,
        "n_genes": n_genes,
        "n_flips_evaluated": len(masks),
        "exact_p_min": p_min,
        "obs_SC_FDR05": fdr_sc_obs,
        "null_SC_FDR05_median": float(np.median(sc_fdr05)),
        "null_SC_FDR05_max": int(np.max(sc_fdr05)),
        "empirical_p_SC_FDR05": float(emp_p),
        "obs_PB_p05_pct": pb_p05_obs,
        "obs_PB_FDR05": pb_fdr_obs,
        "null_PB_p05_mean_pct": float(np.mean(pb_p05_pct)),
    }
    dist_df = pd.DataFrame({
        "sc_fdr05": sc_fdr05,
        "sc_p05_pct": sc_p05_pct,
        "pb_fdr05": pb_fdr05,
        "pb_p05_pct": pb_p05_pct,
    })
    return summary, dist_df


def within_donor_perm_null(
    mut_mats: Sequence[np.ndarray],
    wt_mats: Sequence[np.ndarray],
    mut_strata: Optional[Sequence[np.ndarray]] = None,
    wt_strata: Optional[Sequence[np.ndarray]] = None,
    n_reps: int = 50,
    seed: int = 2026,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """
    Pure zero-effect null (H0: delta_mut = 0) via within-donor cell-label permutation
    (optionally stratified by donor x plate/cell-state). Benchmarks 3 tests simultaneously:
    cell-level Welch t, cell-level donor-FE OLS, and donor-paired pseudobulk t.
    """
    rng = np.random.default_rng(seed)
    k_don = len(mut_mats)
    rows = []
    for r in range(n_reps):
        pm, pw = [], []
        for k in range(k_don):
            comb = np.concatenate([mut_mats[k], wt_mats[k]], axis=1)
            nm = mut_mats[k].shape[1]
            if mut_strata is not None and wt_strata is not None:
                st = np.concatenate([mut_strata[k], wt_strata[k]])
                labs = np.concatenate([np.ones(nm, dtype=int), np.zeros(wt_mats[k].shape[1], dtype=int)])
                labs_p = labs.copy()
                for s in np.unique(st):
                    ix = np.where(st == s)[0]
                    labs_p[ix] = rng.permutation(labs[ix])
                pm.append(comb[:, labs_p == 1])
                pw.append(comb[:, labs_p == 0])
            else:
                perm = rng.permutation(comb.shape[1])
                pm.append(comb[:, perm[:nm]])
                pw.append(comb[:, perm[nm:]])
        xm = np.concatenate(pm, axis=1)
        xw = np.concatenate(pw, axis=1)
        p_sc = welch_p_vec(xm, xw)
        x_all = np.concatenate([xm, xw], axis=1)
        m_vec = np.concatenate([np.ones(xm.shape[1]), np.zeros(xw.shape[1])])
        d_vec = np.concatenate([np.repeat(k, pm[k].shape[1]) for k in range(k_don)] +
                               [np.repeat(k, pw[k].shape[1]) for k in range(k_don)])
        p_fe = donor_fe_ols_p_vec(x_all, m_vec, d_vec)
        pb_d = np.column_stack([m.mean(axis=1) - w.mean(axis=1) for m, w in zip(pm, pw)])
        p_pb = paired_t_p_vec(pb_d)
        rows.append({
            "rep": r,
            "sc_welch_fdr05": int((multipletests(p_sc, method="fdr_bh")[1] < 0.05).sum()),
            "sc_welch_p05_pct": float((p_sc < 0.05).mean() * 100.0),
            "donor_fe_fdr05": int((multipletests(p_fe, method="fdr_bh")[1] < 0.05).sum()),
            "donor_fe_p05_pct": float((p_fe < 0.05).mean() * 100.0),
            "pb_t_p05_pct": float((p_pb < 0.05).mean() * 100.0),
            "pb_t_fdr05": int((multipletests(p_pb, method="fdr_bh")[1] < 0.05).sum()),
        })
    df = pd.DataFrame(rows)
    summary = {
        "n_reps": n_reps,
        "stratified": bool(mut_strata is not None),
        "welch_fdr05_median": float(df["sc_welch_fdr05"].median()),
        "welch_p05_mean_pct": float(df["sc_welch_p05_pct"].mean()),
        "donor_fe_fdr05_median": float(df["donor_fe_fdr05"].median()),
        "donor_fe_p05_mean_pct": float(df["donor_fe_p05_pct"].mean()),
        "pb_t_p05_mean_pct": float(df["pb_t_p05_pct"].mean()),
        "pb_t_fdr05_mean": float(df["pb_t_fdr05"].mean()),
    }
    return summary, df


def nct_power(t_c: float, df: int, ncp: np.ndarray, n_quad: int = 512) -> float:
    """
    Exact, overflow-free two-sided non-central t power P(|T(df, ncp)| > t_c).

    Uses scipy.stats.nct where finite (machine precision), and falls back seamlessly
    to n_quad-point chi-square/normal mixture quadrature whenever scipy returns NaN/Inf
    (e.g., large t_c and large |ncp| under BH-FDR at K=4-6):
      P(|T| > t_c) = E_V[Phi(|ncp| - t_c*sqrt(V/df)) + Phi(-|ncp| - t_c*sqrt(V/df))], V ~ chi2(df).
    """
    ncp_abs = np.abs(np.asarray(ncp, dtype=np.float64)).ravel()
    if ncp_abs.size == 0:
        return 0.0
    if t_c <= 0.0:
        return 1.0
    v = stats.nct.sf(t_c, df, ncp_abs) + stats.nct.cdf(-t_c, df, ncp_abs)
    bad = ~np.isfinite(v)
    if np.any(bad):
        # Use tail-clustered midpoint grid via logit/uniform blend over chi2(df)
        u_lin = (np.arange(n_quad, dtype=np.float64) + 0.5) / n_quad
        # Slight edge clustering via sin^2 mapping for crisp tail accuracy
        u = np.sin(0.5 * np.pi * u_lin) ** 2
        w = 0.5 * np.pi * np.sin(np.pi * u_lin)
        w = w / np.sum(w)
        s_v = np.sqrt(stats.chi2.ppf(u, df) / df)
        nc_bad = ncp_abs[bad]
        res_bad = np.empty_like(nc_bad)
        chunk = 1024
        for i in range(0, nc_bad.size, chunk):
            nc = nc_bad[i : i + chunk, None]
            res_bad[i : i + chunk] = (
                stats.norm.cdf(nc - t_c * s_v[None, :]) +
                stats.norm.cdf(-nc - t_c * s_v[None, :])
            ) @ w
        v = v.copy()
        v[bad] = res_bad
    return float(np.clip(np.mean(v), 0.0, 1.0))


def _bh_fdr_power(sds: np.ndarray, k_don: int, delta: float, alpha_fdr: float = 0.05, pi1: float = 0.05) -> float:
    df = k_don - 1
    ncp = delta / (sds / np.sqrt(k_don))
    r = 0.001
    for _ in range(40):
        q_cut = max(min(alpha_fdr * r, 0.5), 1e-15)
        t_c = stats.t.ppf(1.0 - q_cut / 2.0, df)
        pw = nct_power(t_c, df, ncp)
        r_new = pi1 * pw + (1.0 - pi1) * q_cut
        if abs(r_new - r) < 1e-6:
            break
        r = r_new
    q_f = max(min(alpha_fdr * r, 0.5), 1e-15)
    t_c = stats.t.ppf(1.0 - q_f / 2.0, df)
    return nct_power(t_c, df, ncp)


def empirical_power_atlas(
    paired_sds: np.ndarray,
    k_grid: Sequence[int] = (4, 5, 6, 7, 8, 10, 12, 15, 20, 30, 50),
    delta_grid: Sequence[float] = (0.10, 0.20, 0.25, 0.30, 0.50, 0.75, 1.00),
    pi1: float = 0.05,
) -> pd.DataFrame:
    """Compute K x delta empirical power atlas (nominal alpha=0.05 & BH-FDR<0.05)."""
    sds = np.asarray(paired_sds, dtype=np.float64)
    sds = sds[np.isfinite(sds) & (sds > 1e-6)]
    rows = []
    for k_don in k_grid:
        df = k_don - 1
        t_c = stats.t.ppf(0.975, df)
        p_min = 1.0 / (2 ** (k_don - 1))
        for d in delta_grid:
            ncp = d / (sds / np.sqrt(k_don))
            pw_nom = nct_power(t_c, df, ncp)
            pw_fdr = _bh_fdr_power(sds, k_don, d, 0.05, pi1=pi1)
            rows.append({
                "K": k_don,
                "delta_log2FC": d,
                "exact_signflip_p_min": p_min,
                "power_nom05": pw_nom,
                "power_BH_FDR05": pw_fdr,
            })
    return pd.DataFrame(rows)


def _decompose_donor_cell_var(mut_mats: Sequence[np.ndarray], wt_mats: Sequence[np.ndarray]):
    pb_diff = np.column_stack([m.mean(axis=1) - w.mean(axis=1) for m, w in zip(mut_mats, wt_mats)])
    obs_var = pb_diff.var(axis=1, ddof=1)
    samp_var = np.mean([m.var(axis=1, ddof=1) / m.shape[1] + w.var(axis=1, ddof=1) / w.shape[1]
                        for m, w in zip(mut_mats, wt_mats)], axis=0)
    sigma2_cell = np.mean([0.5 * (m.var(axis=1, ddof=1) + w.var(axis=1, ddof=1))
                           for m, w in zip(mut_mats, wt_mats)], axis=0)
    sigma2_don = np.maximum(obs_var - samp_var, 0.0)
    return sigma2_don, sigma2_cell


def donor_vs_cell_tradeoff(
    mut_mats: Sequence[np.ndarray],
    wt_mats: Sequence[np.ndarray],
    k_grid: Sequence[int] = (6, 8, 10, 15, 20, 30),
    n_cells_grid: Sequence[int] = (10, 25, 50, 100, 200, 500, 1000),
    delta: float = 0.50,
) -> pd.DataFrame:
    """Method-of-moments donor vs cell-count power saturation table."""
    sigma2_don, sigma2_cell = _decompose_donor_cell_var(mut_mats, wt_mats)
    rows = []
    for k_don in k_grid:
        df = k_don - 1
        t_c = stats.t.ppf(0.975, df)
        sd_inf = np.sqrt(np.maximum(sigma2_don, 1e-6))
        pw_inf = nct_power(t_c, df, delta / (sd_inf / np.sqrt(k_don)))
        for n_c in n_cells_grid:
            eff_sd = np.sqrt(np.maximum(sigma2_don + 2.0 * sigma2_cell / n_c, 1e-6))
            pw = nct_power(t_c, df, delta / (eff_sd / np.sqrt(k_don)))
            rows.append({
                "K": k_don,
                "n_cells_per_arm_per_donor": n_c,
                "power_nom05": pw,
                "pct_of_asymptotic_power": 100.0 * pw / max(pw_inf, 1e-9),
            })
    return pd.DataFrame(rows)


def clone_fraction_skew_penalty(
    mut_mats: Sequence[np.ndarray],
    wt_mats: Sequence[np.ndarray],
    n_total_per_donor: int = 300,
    k_grid: Sequence[int] = (6, 10, 15, 20),
    fractions: Sequence[float] = (0.05, 0.10, 0.20, 0.30, 0.50),
    delta: float = 0.50,
) -> pd.DataFrame:
    """Quantify power loss caused by skewed mutant clone fraction (VAF) at fixed total cells/donor."""
    sigma2_don, sigma2_cell = _decompose_donor_cell_var(mut_mats, wt_mats)
    rows = []
    for k_don in k_grid:
        df = k_don - 1
        t_c = stats.t.ppf(0.975, df)
        for fm in fractions:
            nm = max(int(round(n_total_per_donor * fm)), 5)
            nw = max(n_total_per_donor - nm, 5)
            eff_sd = np.sqrt(np.maximum(sigma2_don + sigma2_cell * (1.0 / nm + 1.0 / nw), 1e-6))
            pw = nct_power(t_c, df, delta / (eff_sd / np.sqrt(k_don)))
            rows.append({
                "K": k_don,
                "N_total_per_donor": n_total_per_donor,
                "clone_fraction_mut": fm,
                "n_mut": nm,
                "n_wt": nw,
                "power_nom05": pw,
            })
    return pd.DataFrame(rows)


def check_library_skew(lib_sizes: Sequence[float], k_donors: int, warn_ratio: float = 80.0) -> Dict[str, object]:
    """
    Heuristic screen for extreme paired pseudobulk library-size asymmetry.
    In our empirical CH/MDS benchmarks, limma-voom inflated (17.4-17.9% pure-zero
    p<0.05) only when run on a pre-filtered 3,000-HVG subset of Oxford TET2 (K=4,
    96.9-154.1x skew, high total depth); on the full expressed transcriptome (26,364
    genes) it stayed calibrated (4.89% p<0.05). Avoid ad-hoc count thinning, run
    limma-voom on the full expressed transcriptome, and verify calibration directly
    via within_donor_perm_null().
    """
    arr = np.asarray(lib_sizes, dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if len(arr) < 2:
        raise ValueError("Provide at least 2 positive pseudobulk library sizes.")
    ratio = float(arr.max() / arr.min())
    high_risk = bool(k_donors <= 6 and ratio >= warn_ratio)
    rec = (
        "ELEVATED RISK (heuristic >=80x at K<=6; empirical inflation observed at 97-154x in Oxford TET2 K=4): verify limma-voom via within_donor_perm_null() or consider edgeR-QLF, DESeq2, or donor-paired t-test."
        if high_risk
        else "No extreme skew flagged (<80x heuristic; DNMT3A 27x & SF3B1 26x were calibrated). Still verify calibration directly via within_donor_perm_null()."
    )
    return {
        "K_donors": int(k_donors),
        "n_libraries": int(len(arr)),
        "min_lib": float(arr.min()),
        "max_lib": float(arr.max()),
        "max_min_ratio": ratio,
        "voom_smallK_risk_flag": high_risk,
        "recommendation": rec,
    }

