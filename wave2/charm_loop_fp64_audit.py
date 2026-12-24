"""Wave 2 Phase 2 Strict-FP64 Global smelli Charm-Loop Profiler, C4 Delta N_eff & Class-C Receipt Audit.

Strictly Python >= 3.10 standard library ONLY (zero third-party imports — root
`pyproject.toml` `dependencies = []` enforced by `guards/spdx_audit.py`).

Implements:
  1. Pure-stdlib strict-FP64 Cholesky, whitened correlation inversion, and IEEE-754
     binary32 (`struct.pack('<f', ...)`) truncation drift auditor.
  2. Pure-stdlib non-factorizable charm-loop hadronic nuisance profiler
     (`delta C9^had(q^2) = a0 + a1 * q^2 / m_B^2`, `rho_had in [-0.8, 0.0]`)
     with exact GLS normal equations and fail-closed zero-nuisance guard.
  3. Pure-stdlib two-sampler agreement verifier (exact unweighted/weighted
     Kolmogorov-Smirnov distance, standardized quantile discrepancy, split R-hat,
     and minimum NUTS draw / ESS gates).
  4. Cosmology C4 strict-FP64 `CLASS`-calibrated `Delta N_eff` + BAO/CMB
     sound-horizon constraint validator (`Delta N_eff <= 0.30` at 95% CL) linked
     to the `u1_lmu_ltau` light-Z' thermalization boundary.
  5. Planted statistical/covariance mutant suite (4/4 killed: transposed
     correlation matrix, zeroed charm-loop nuisance, FP32 truncation injection,
     and non-converged two-sampler disagreement).
  6. Verified U1 Colab strict-FP64 (`exp-w2-p2-u1`, `JAX_ENABLE_X64=1`) snapshot
     and `guards/pple_receipt.py`-validated Class-C quarantined receipt emitter
     (`epistemic_class = "class_c_empirical_quarantined"`,
     `trust_tier = "class_c_empirical_unverified_by_kernel"`, `kernel_authority = 0`).
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from typing import Any, Sequence

from guards.pple_receipt import (
    REQUIRED_CLASS_C_TRUST_TIER,
    PpleCell,
    PpleEpisode,
    assert_zero_pii,
    build_wave2_class_c_receipt,
    encode_pple_v1_index,
    find_pii_or_local_paths,
    validate_pple_v1_index_bytes,
    validate_wave2_class_c_receipt,
)

# ---------------------------------------------------------------------------
# Hard Epistemic Quarantine & FP64 Hardware Governance Constants
# ---------------------------------------------------------------------------
EPISTEMIC_CLASS_C_QUARANTINED = "class_c_empirical_quarantined"
KERNEL_AUTHORITY_FORGE = 0

ALLOWED_FP64_SKUS: frozenset[str] = frozenset({"a100", "h100", "cpu-highram"})
BANNED_FP64_SKUS: frozenset[str] = frozenset({"t4", "l4", "g4", "tpu-v6e", "tpu-v5e"})
ALLOWED_VERDICTS: frozenset[str] = frozenset({"EXCLUDED", "VIABLE", "HOLD"})

M_B_GEV: float = 5.27966
M_B_SQ_GEV2: float = M_B_GEV * M_B_GEV


# ---------------------------------------------------------------------------
# Part 1: Pure-Stdlib Strict-FP64 Linear Algebra & FP32 Truncation Auditor
# ---------------------------------------------------------------------------
def round_ieee754_fp32(value: float) -> float:
    """Round a Python IEEE-754 float64 scalar to exact IEEE-754 binary32 (float32)."""
    val = float(value)
    if not math.isfinite(val):
        return val
    try:
        return float(struct.unpack("<f", struct.pack("<f", val))[0])
    except OverflowError:
        return math.copysign(float("inf"), val)


def cholesky_lower_fp64(
    mat: Sequence[Sequence[float]],
    *,
    min_pivot: float = 1e-12,
) -> list[list[float]]:
    """Pure-stdlib strict-FP64 Cholesky decomposition L L^T = mat; raises ValueError if non-PD."""
    n = len(mat)
    if n == 0 or any(len(row) != n for row in mat):
        raise ValueError("cov_guard_shape_error: expected non-empty square matrix")
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                diag_val = float(mat[i][i]) - s
                if not math.isfinite(diag_val) or diag_val <= min_pivot:
                    raise ValueError(
                        f"cov_guard_non_psd: Cholesky pivot[{i}]={diag_val:.6e} <= {min_pivot:.1e}"
                    )
                lower[i][j] = math.sqrt(diag_val)
            else:
                lower[i][j] = (float(mat[i][j]) - s) / lower[j][j]
    return lower


def _solve_lower_triangular(lower: Sequence[Sequence[float]], rhs: Sequence[float]) -> list[float]:
    n = len(lower)
    y = [0.0] * n
    for i in range(n):
        s = sum(lower[i][k] * y[k] for k in range(i))
        y[i] = (float(rhs[i]) - s) / lower[i][i]
    return y


def _solve_upper_triangular_from_lower(lower: Sequence[Sequence[float]], rhs: Sequence[float]) -> list[float]:
    n = len(lower)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = sum(lower[k][i] * x[k] for k in range(i + 1, n))
        x[i] = (float(rhs[i]) - s) / lower[i][i]
    return x


def solve_spd_cholesky_fp64(lower: Sequence[Sequence[float]], rhs: Sequence[float]) -> list[float]:
    """Solve (L L^T) x = rhs in strict float64."""
    y = _solve_lower_triangular(lower, rhs)
    return _solve_upper_triangular_from_lower(lower, y)


def invert_spd_via_cholesky_fp64(mat: Sequence[Sequence[float]], *, min_pivot: float = 1e-12) -> list[list[float]]:
    """Compute exact SPD inverse M^{-1} via Cholesky in strict float64."""
    lower = cholesky_lower_fp64(mat, min_pivot=min_pivot)
    n = len(lower)
    cols: list[list[float]] = []
    for j in range(n):
        e = [1.0 if i == j else 0.0 for i in range(n)]
        cols.append(solve_spd_cholesky_fp64(lower, e))
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def _max_identity_residual(mat: Sequence[Sequence[float]], inv_mat: Sequence[Sequence[float]]) -> float:
    n = len(mat)
    max_res = 0.0
    for i in range(n):
        for j in range(n):
            dot = sum(float(mat[i][k]) * float(inv_mat[k][j]) for k in range(n))
            if not math.isfinite(dot):
                return float("inf")
            err = abs(dot - (1.0 if i == j else 0.0))
            if err > max_res:
                max_res = err
    return max_res


def _cholesky_lower_fp32_sim(mat: Sequence[Sequence[float]]) -> list[list[float]]:
    """Simulate IEEE-754 float32 Cholesky arithmetic (every op rounded to binary32)."""
    n = len(mat)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = 0.0
            for k in range(j):
                prod = round_ieee754_fp32(lower[i][k] * lower[j][k])
                s = round_ieee754_fp32(s + prod)
            mij = round_ieee754_fp32(mat[i][j])
            if i == j:
                diag_val = round_ieee754_fp32(mij - s)
                if not math.isfinite(diag_val) or diag_val <= 0.0:
                    raise ValueError(f"fp32_cholesky_breakdown: pivot[{i}]={diag_val}")
                lower[i][j] = round_ieee754_fp32(math.sqrt(diag_val))
            else:
                lower[i][j] = round_ieee754_fp32((mij - s) / lower[j][j])
    return lower


def _invert_spd_fp32_sim(mat: Sequence[Sequence[float]]) -> list[list[float]]:
    lower = _cholesky_lower_fp32_sim(mat)
    n = len(lower)
    cols: list[list[float]] = []
    for j in range(n):
        y = [0.0] * n
        for i in range(n):
            s = 0.0
            for k in range(i):
                s = round_ieee754_fp32(s + round_ieee754_fp32(lower[i][k] * y[k]))
            rhs = 1.0 if i == j else 0.0
            y[i] = round_ieee754_fp32(round_ieee754_fp32(rhs - s) / lower[i][i])
        x = [0.0] * n
        for i in range(n - 1, -1, -1):
            s = 0.0
            for k in range(i + 1, n):
                s = round_ieee754_fp32(s + round_ieee754_fp32(lower[k][i] * x[k]))
            x[i] = round_ieee754_fp32(round_ieee754_fp32(y[i] - s) / lower[i][i])
        cols.append(x)
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def audit_covariance_fp64_vs_fp32(
    cov: Sequence[Sequence[float]],
    *,
    labels: Sequence[str] | None = None,
    tol_rel_sym: float = 1e-12,
    min_corr_pivot: float = 1e-10,
    max_allowed_corr_inv_res_f64: float = 1e-10,
    fp32_drift_alert_threshold: float = 1e-7,
) -> dict[str, Any]:
    """Fail-closed covariance symmetry, PD, whitened condition-span & FP64-vs-FP32 drift audit."""
    n = len(cov)
    if n == 0 or any(len(row) != n for row in cov):
        raise ValueError("cov_guard_shape_error: expected non-empty square covariance matrix")
    if labels is not None and len(labels) != n:
        raise ValueError(f"cov_guard_label_length_mismatch: len(labels)={len(labels)} != {n}")

    mat = [[float(v) for v in row] for row in cov]
    for i in range(n):
        for j in range(n):
            if not math.isfinite(mat[i][j]):
                raise ValueError(f"cov_guard_non_finite: non-finite entry at ({i},{j})")

    stds: list[float] = []
    for i in range(n):
        if mat[i][i] <= 0.0:
            raise ValueError(f"cov_guard_non_positive_variance: C[{i},{i}]={mat[i][i]} <= 0")
        stds.append(math.sqrt(mat[i][i]))

    max_rel_asym = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            rel = abs(mat[i][j] - mat[j][i]) / (stds[i] * stds[j])
            if rel > max_rel_asym:
                max_rel_asym = rel
            if rel > tol_rel_sym:
                raise ValueError(
                    f"cov_guard_transpose_asymmetry: ({i},{j}) rel_asym={rel:.3e} > {tol_rel_sym:.1e}"
                )

    corr = [[0.0] * n for _ in range(n)]
    for i in range(n):
        corr[i][i] = 1.0
        for j in range(i + 1, n):
            rho = 0.5 * (mat[i][j] + mat[j][i]) / (stds[i] * stds[j])
            if abs(rho) >= 1.0 - 1e-12:
                raise ValueError(f"cov_guard_degenerate_correlation: |rho[{i},{j}]|={abs(rho):.6f} >= 1")
            corr[i][j] = rho
            corr[j][i] = rho

    chol_corr_f64 = cholesky_lower_fp64(corr, min_pivot=min_corr_pivot)
    inv_corr_f64 = invert_spd_via_cholesky_fp64(corr, min_pivot=min_corr_pivot)
    corr_inv_res_f64 = _max_identity_residual(corr, inv_corr_f64)
    if corr_inv_res_f64 > max_allowed_corr_inv_res_f64:
        raise ValueError(
            f"cov_guard_fp64_inversion_residual: {corr_inv_res_f64:.3e} > {max_allowed_corr_inv_res_f64:.1e}"
        )

    # Diagonal variance dynamic range (exact lower bound on raw condition number)
    var_min = min(mat[i][i] for i in range(n))
    var_max = max(mat[i][i] for i in range(n))
    diag_variance_span = var_max / var_min

    # Simulate exact IEEE-754 float32 inversion on raw covariance and whitened correlation
    raw_f32_failed = False
    raw_inv_res_f32: float
    try:
        inv_raw_f32 = _invert_spd_fp32_sim(mat)
        raw_inv_res_f32 = _max_identity_residual(mat, inv_raw_f32)
        if not math.isfinite(raw_inv_res_f32):
            raw_f32_failed = True
            raw_inv_res_f32 = 1e30
    except ValueError:
        raw_f32_failed = True
        raw_inv_res_f32 = 1e30

    corr_f32_failed = False
    corr_inv_res_f32: float
    try:
        inv_corr_f32 = _invert_spd_fp32_sim(corr)
        corr_inv_res_f32 = _max_identity_residual(corr, inv_corr_f32)
        if not math.isfinite(corr_inv_res_f32):
            corr_f32_failed = True
            corr_inv_res_f32 = 1e30
    except ValueError:
        corr_f32_failed = True
        corr_inv_res_f32 = 1e30

    fp32_degradation_detected = bool(
        raw_f32_failed
        or corr_f32_failed
        or raw_inv_res_f32 > fp32_drift_alert_threshold
        or corr_inv_res_f32 > fp32_drift_alert_threshold
    )
    return {
        "dim": n,
        "max_rel_asymmetry": max_rel_asym,
        "min_corr_cholesky_diag": min(chol_corr_f64[i][i] for i in range(n)),
        "diag_variance_span": diag_variance_span,
        "corr_inv_res_f64": corr_inv_res_f64,
        "corr_inv_res_f32": corr_inv_res_f32,
        "raw_f32_cholesky_failed": raw_f32_failed,
        "raw_inv_res_f32": raw_inv_res_f32,
        "fp32_degradation_detected": fp32_degradation_detected,
        "passed": True,
    }


def assert_no_fp32_truncation_residual(
    corr_inv_res: float,
    *,
    max_fp64_residual: float = 1e-10,
) -> None:
    """Fail-closed guard rejecting FP32-level covariance inversion residuals."""
    if not math.isfinite(corr_inv_res) or corr_inv_res > max_fp64_residual:
        raise ValueError(
            f"fp32_truncation_residual_violation: inversion residual {corr_inv_res:.3e} "
            f"> strict FP64 ceiling {max_fp64_residual:.1e}"
        )


# ---------------------------------------------------------------------------
# Part 2: Pure-Stdlib Non-Factorizable Charm-Loop Hadronic Nuisance Profiler
# ---------------------------------------------------------------------------
def build_charm_nuisance_prior_cov(
    sigma_a0: float,
    sigma_a1: float,
    rho_had: float,
    *,
    min_sigma_floor: float = 1e-3,
) -> tuple[list[list[float]], list[list[float]]]:
    """Build & validate the 2x2 hadronic charm-loop prior covariance and precision matrices.

    Fail-closed: rejects zeroed or collapsed hadronic nuisance widths (`sigma_a0` or
    `sigma_a1` below `min_sigma_floor`) and degenerate correlations `|rho_had| >= 0.999`.
    """
    if not (math.isfinite(sigma_a0) and math.isfinite(sigma_a1) and math.isfinite(rho_had)):
        raise ValueError("charm_nuisance_non_finite: sigma_a0, sigma_a1, and rho_had must be finite")
    if sigma_a0 < min_sigma_floor or sigma_a1 < min_sigma_floor:
        raise ValueError(
            f"charm_nuisance_zeroed_violation: sigma_a0={sigma_a0:.4g}, sigma_a1={sigma_a1:.4g} "
            f"below physical nuisance floor {min_sigma_floor:.1e}"
        )
    if abs(rho_had) >= 0.999:
        raise ValueError(f"charm_nuisance_degenerate_rho: |rho_had|={abs(rho_had):.6f} >= 0.999")

    cov_h = [
        [sigma_a0 * sigma_a0, rho_had * sigma_a0 * sigma_a1],
        [rho_had * sigma_a0 * sigma_a1, sigma_a1 * sigma_a1],
    ]
    prec_h = invert_spd_via_cholesky_fp64(cov_h, min_pivot=1e-14)
    return cov_h, prec_h


def profile_charm_loop_gls_stdlib(
    *,
    obs_exp: Sequence[float],
    obs_sm: Sequence[float],
    obs_cov: Sequence[Sequence[float]],
    grad_c9_mu: Sequence[float],
    grad_c9_univ: Sequence[float],
    q2_over_mb2: Sequence[float],
    sigma_a0: float = 0.30,
    sigma_a1: float = 0.50,
    rho_had: float = -0.60,
    sigma_c9_prior: float = 2.0,
) -> dict[str, Any]:
    """Exact pure-stdlib FP64 GLS profiling of `delta C9^had(q^2) = a0 + a1 * q^2 / m_B^2`.

    Solves the whitened-Cholesky generalized least-squares system in strict float64:
      - Unprofiled 1D `u1_lmu_ltau` (`a0 = a1 = 0`);
      - SM + charm-only 2D null (`C9_mu = 0`, profiling `(a0, a1)`);
      - Joint 3D `u1_lmu_ltau` + charm (`C9_mu, a0, a1`) with exact posterior covariance
        and `(C9_mu, a0)`, `(C9_mu, a1)`, `(a0, a1)` correlations.
    """
    n = len(obs_exp)
    if not (
        len(obs_sm) == n
        and len(grad_c9_mu) == n
        and len(grad_c9_univ) == n
        and len(q2_over_mb2) == n
        and n >= 2
    ):
        raise ValueError("charm_profile_shape_mismatch: all observable vectors must have equal length >= 2")

    audit_covariance_fp64_vs_fp32(obs_cov)
    _, prec_had = build_charm_nuisance_prior_cov(sigma_a0, sigma_a1, rho_had)

    stds = [math.sqrt(float(obs_cov[i][i])) for i in range(n)]
    corr = [
        [
            1.0 if i == j else 0.5 * (float(obs_cov[i][j]) + float(obs_cov[j][i])) / (stds[i] * stds[j])
            for j in range(n)
        ]
        for i in range(n)
    ]
    chol_corr = cholesky_lower_fp64(corr, min_pivot=1e-12)

    def _whiten(vec: Sequence[float]) -> list[float]:
        scaled = [float(vec[i]) / stds[i] for i in range(n)]
        return _solve_lower_triangular(chol_corr, scaled)

    # Whitened residual y = L^{-1} D^{-1} (O_exp - O_SM) and design columns
    y_w = _whiten([float(obs_exp[i]) - float(obs_sm[i]) for i in range(n)])
    x_c9 = _whiten(grad_c9_mu)
    x_a0 = _whiten(grad_c9_univ)
    x_a1 = _whiten([float(grad_c9_univ[i]) * float(q2_over_mb2[i]) for i in range(n)])

    def _dot(u: Sequence[float], v: Sequence[float]) -> float:
        return sum(float(a) * float(b) for a, b in zip(u, v))

    chi2_sm = _dot(y_w, y_w)

    # 1. Unprofiled 1D u1_lmu_ltau (a0 = a1 = 0)
    f_c9 = _dot(x_c9, x_c9)
    if f_c9 <= 1e-15:
        raise ValueError("charm_profile_zero_c9_sensitivity")
    b_c9 = _dot(x_c9, y_w)
    c9_unprof = b_c9 / f_c9
    res_unprof = [y_w[i] - c9_unprof * x_c9[i] for i in range(n)]
    chi2_unprof = _dot(res_unprof, res_unprof)
    dchi2_unprof = chi2_sm - chi2_unprof

    # 2. SM + charm-only null (C9_mu = 0, profile a0, a1)
    cols_2 = (x_a0, x_a1)
    F2 = [
        [_dot(cols_2[a], cols_2[b]) + prec_had[a][b] for b in range(2)]
        for a in range(2)
    ]
    rhs2 = [_dot(cols_2[a], y_w) for a in range(2)]
    L2 = cholesky_lower_fp64(F2, min_pivot=1e-14)
    a_sm = solve_spd_cholesky_fp64(L2, rhs2)
    res_sm_ch = [y_w[i] - a_sm[0] * x_a0[i] - a_sm[1] * x_a1[i] for i in range(n)]
    prior_sm_ch = sum(a_sm[a] * prec_had[a][b] * a_sm[b] for a in range(2) for b in range(2))
    chi2_sm_charm = _dot(res_sm_ch, res_sm_ch) + prior_sm_ch

    # 3. Full 3D (C9_mu, a0, a1) profiled fit
    cols_3 = (x_c9, x_a0, x_a1)
    F3_prof = [[_dot(cols_3[a], cols_3[b]) for b in range(3)] for a in range(3)]
    for a in range(2):
        for b in range(2):
            F3_prof[a + 1][b + 1] += prec_had[a][b]
    rhs3 = [_dot(cols_3[a], y_w) for a in range(3)]
    L3 = cholesky_lower_fp64(F3_prof, min_pivot=1e-14)
    th_prof = solve_spd_cholesky_fp64(L3, rhs3)
    res_bsm = [
        y_w[i] - th_prof[0] * x_c9[i] - th_prof[1] * x_a0[i] - th_prof[2] * x_a1[i]
        for i in range(n)
    ]
    prior_bsm_ch = sum(th_prof[a + 1] * prec_had[a][b] * th_prof[b + 1] for a in range(2) for b in range(2))
    chi2_bsm_charm = _dot(res_bsm, res_bsm) + prior_bsm_ch

    # Posterior covariance including weak C9 prior
    F3_post = [list(row) for row in F3_prof]
    F3_post[0][0] += 1.0 / (sigma_c9_prior * sigma_c9_prior)
    cov_post = invert_spd_via_cholesky_fp64(F3_post, min_pivot=1e-14)
    post_stds = [math.sqrt(cov_post[k][k]) for k in range(3)]

    dchi2_prof = max(0.0, chi2_sm_charm - chi2_bsm_charm)
    return {
        "rho_had": float(rho_had),
        "sigma_a0": float(sigma_a0),
        "sigma_a1": float(sigma_a1),
        "c9_unprofiled_best": c9_unprof,
        "dchi2_unprofiled_improvement": dchi2_unprof,
        "sm_charm_only_best_a0": a_sm[0],
        "sm_charm_only_best_a1": a_sm[1],
        "sm_charm_only_dchi2_improvement": chi2_sm - chi2_sm_charm,
        "u1_profiled_best_c9": th_prof[0],
        "u1_profiled_std_c9": post_stds[0],
        "u1_profiled_best_a0": th_prof[1],
        "u1_profiled_std_a0": post_stds[1],
        "u1_profiled_best_a1": th_prof[2],
        "u1_profiled_std_a1": post_stds[2],
        "dchi2_profiled_u1_over_sm_charm": dchi2_prof,
        "sigma_profiled_u1_1dof": math.sqrt(dchi2_prof),
        "posterior_corr_c9_a0": cov_post[0][1] / (post_stds[0] * post_stds[1]),
        "posterior_corr_c9_a1": cov_post[0][2] / (post_stds[0] * post_stds[2]),
        "posterior_corr_a0_a1": cov_post[1][2] / (post_stds[1] * post_stds[2]),
    }


# ---------------------------------------------------------------------------
# Part 3: Pure-Stdlib Two-Sampler Agreement & C4 Delta N_eff Validators
# ---------------------------------------------------------------------------
def compute_two_sample_ks_stdlib(
    samples_a: Sequence[float],
    samples_b: Sequence[float],
    weights_b: Sequence[float] | None = None,
) -> float:
    """Exact pure-stdlib two-sample Kolmogorov-Smirnov distance between sample sets A and B."""
    if not samples_a or not samples_b:
        raise ValueError("ks_empty_samples: both sample sets must be non-empty")
    xs = sorted(float(v) for v in samples_a)
    na = len(xs)

    if weights_b is None:
        ys = sorted(float(v) for v in samples_b)
        nb = len(ys)
        i = 0
        j = 0
        cdf_a = 0.0
        cdf_b = 0.0
        max_d = 0.0
        while i < na or j < nb:
            if j >= nb or (i < na and xs[i] < ys[j]):
                val = xs[i]
                while i < na and xs[i] == val:
                    i += 1
                cdf_a = i / na
            elif i >= na or ys[j] < xs[i]:
                val = ys[j]
                while j < nb and ys[j] == val:
                    j += 1
                cdf_b = j / nb
            else:
                val = xs[i]
                while i < na and xs[i] == val:
                    i += 1
                cdf_a = i / na
                while j < nb and ys[j] == val:
                    j += 1
                cdf_b = j / nb
            diff = abs(cdf_a - cdf_b)
            if diff > max_d:
                max_d = diff
        return max_d

    if len(weights_b) != len(samples_b):
        raise ValueError("ks_weights_length_mismatch")
    w_sum = sum(float(w) for w in weights_b)
    if not math.isfinite(w_sum) or w_sum <= 0.0:
        raise ValueError("ks_invalid_weights_sum")
    ys_w = sorted((float(v), float(w)) for v, w in zip(samples_b, weights_b))

    i = 0
    j = 0
    nb = len(ys_w)
    cdf_a = 0.0
    w_acc = 0.0
    cdf_b = 0.0
    max_d = 0.0
    while i < na or j < nb:
        if j >= nb or (i < na and xs[i] < ys_w[j][0]):
            val = xs[i]
            while i < na and xs[i] == val:
                i += 1
            cdf_a = i / na
        elif i >= na or ys_w[j][0] < xs[i]:
            val = ys_w[j][0]
            while j < nb and ys_w[j][0] == val:
                w_acc += ys_w[j][1]
                j += 1
            cdf_b = w_acc / w_sum
        else:
            val = xs[i]
            while i < na and xs[i] == val:
                i += 1
            cdf_a = i / na
            while j < nb and ys_w[j][0] == val:
                w_acc += ys_w[j][1]
                j += 1
            cdf_b = w_acc / w_sum
        diff = abs(cdf_a - cdf_b)
        if diff > max_d:
            max_d = diff
    return max_d


def validate_two_sampler_agreement(
    report: dict[str, Any],
    *,
    max_rhat: float = 1.01,
    min_nuts_draws: int = 8000,
    min_ess: float = 400.0,
    max_ks: float = 0.025,
    max_q_diff_sigma: float = 0.06,
) -> tuple[bool, list[str]]:
    """Fail-closed validator for BlackJAX 4-chain FP64 NUTS vs Laplace/IS agreement."""
    errs: list[str] = []
    if report.get("dtype") != "float64":
        errs.append(f"two_sampler_dtype_violation: expected 'float64', got {report.get('dtype')!r}")
    if int(report.get("n_chains", 0)) < 4:
        errs.append(f"two_sampler_chains_violation: n_chains={report.get('n_chains')} < 4")
    if int(report.get("total_nuts_draws", 0)) < min_nuts_draws:
        errs.append(
            f"two_sampler_draws_violation: total_nuts_draws={report.get('total_nuts_draws')} < {min_nuts_draws}"
        )
    if int(report.get("divergences", 999)) != 0:
        errs.append(f"two_sampler_divergences_violation: divergences={report.get('divergences')} != 0")
    rhat = float(report.get("max_split_rhat", 99.0))
    if not math.isfinite(rhat) or rhat >= max_rhat:
        errs.append(f"two_sampler_rhat_violation: max_split_rhat={rhat} >= {max_rhat}")
    ess = float(report.get("min_ess", 0.0))
    if not math.isfinite(ess) or ess < min_ess:
        errs.append(f"two_sampler_ess_violation: min_ess={ess} < {min_ess}")
    ks = float(report.get("max_ks_nuts_vs_is", 99.0))
    if not math.isfinite(ks) or ks > max_ks:
        errs.append(f"two_sampler_ks_violation: max_ks_nuts_vs_is={ks} > {max_ks}")
    qdiff = float(report.get("max_quantile_diff_sigma", 99.0))
    if not math.isfinite(qdiff) or qdiff > max_q_diff_sigma:
        errs.append(f"two_sampler_quantile_violation: max_quantile_diff_sigma={qdiff} > {max_q_diff_sigma}")
    return len(errs) == 0, errs


def validate_c4_neff_constraint(
    c4_summary: dict[str, Any],
    *,
    max_delta_neff_95cl: float = 0.30,
    max_rhat: float = 1.01,
    max_class_rel_err: float = 1e-3,
) -> tuple[bool, list[str]]:
    """Fail-closed validator for strict-FP64 C4 Delta N_eff + BAO/CMB sound-horizon bound."""
    errs: list[str] = []
    if int(c4_summary.get("total_draws", 0)) < 8000:
        errs.append(f"c4_draws_violation: total_draws={c4_summary.get('total_draws')} < 8000")
    if int(c4_summary.get("divergences", 999)) != 0:
        errs.append(f"c4_divergences_violation: divergences={c4_summary.get('divergences')} != 0")
    rhat = float(c4_summary.get("max_split_rhat", 99.0))
    if not math.isfinite(rhat) or rhat >= max_rhat:
        errs.append(f"c4_rhat_violation: max_split_rhat={rhat} >= {max_rhat}")
    rel_err = c4_summary.get("class_vs_jax_max_rel_err")
    if rel_err is not None and float(rel_err) > max_class_rel_err:
        errs.append(f"c4_class_calibration_drift: {rel_err} > {max_class_rel_err}")
    dneff_95 = float(c4_summary.get("delta_neff_95cl_upper_physical_ge0", 99.0))
    if not math.isfinite(dneff_95) or dneff_95 <= 0.0 or dneff_95 > max_delta_neff_95cl:
        errs.append(f"c4_delta_neff_bound_violation: {dneff_95} not in (0, {max_delta_neff_95cl}]")
    delta_rd = float(c4_summary.get("delta_rd_at_0p30_mpc", 0.0))
    if delta_rd >= 0.0:
        errs.append(f"c4_sound_horizon_sign_violation: expected delta_rd < 0 for +0.30 Delta N_eff, got {delta_rd}")
    return len(errs) == 0, errs


# ---------------------------------------------------------------------------
# Part 4: Planted Statistical / Covariance Mutant Suite (4/4 Killed)
# ---------------------------------------------------------------------------
def run_charm_loop_mutant_suite() -> dict[str, Any]:
    """Run 4 planted negative controls verifying fail-closed statistical & precision guards."""
    # Canonical 4-observable correlated b->sll block: BR(Bs->mumu), <P5p>[4,6], <dBR/dq2>[4,6], R_K[1.1,6]
    s0, s1, s2, s3 = 3.138e-10, 0.1341, 1.85e-8, 0.0470
    clean_cov = [
        [s0 * s0, 0.0, 0.0, 0.0],
        [0.0, s1 * s1, 0.25 * s1 * s2, 0.0],
        [0.0, 0.25 * s1 * s2, s2 * s2, 0.12 * s2 * s3],
        [0.0, 0.0, 0.12 * s2 * s3, s3 * s3],
    ]
    clean_audit = audit_covariance_fp64_vs_fp32(
        clean_cov,
        labels=["BR(Bs->mumu)", "<P5p>[4,6]", "<dBR/dq2>[4,6]", "R_K[1.1,6]"],
    )

    # Mutant 1: Transposed / asymmetric correlation matrix injection
    cov_asym = [list(r) for r in clean_cov]
    cov_asym[1][2] += 0.08 * s1 * s2
    m1_killed = False
    m1_err = ""
    try:
        audit_covariance_fp64_vs_fp32(cov_asym)
    except ValueError as exc:
        m1_killed = "cov_guard_transpose_asymmetry" in str(exc)
        m1_err = str(exc)

    # Mutant 2: Zeroed charm-loop hadronic nuisance (sigma_a0 = sigma_a1 = 0)
    m2_killed = False
    m2_err = ""
    try:
        build_charm_nuisance_prior_cov(0.0, 0.0, -0.60)
    except ValueError as exc:
        m2_killed = "charm_nuisance_zeroed_violation" in str(exc)
        m2_err = str(exc)

    # Mutant 3: FP32 truncation injection on covariance inversion
    m3_killed = False
    m3_err = ""
    try:
        # On BR(Bs->mumu) variance ~ 1e-19 vs O(1) P5', binary32 raw inversion breaks down
        assert_no_fp32_truncation_residual(float(clean_audit["raw_inv_res_f32"]))
    except ValueError as exc:
        m3_killed = "fp32_truncation_residual_violation" in str(exc)
        m3_err = str(exc)

    # Mutant 4: Non-converged two-sampler disagreement (R-hat = 1.18, KS = 0.14)
    bad_sampler = {
        "dtype": "float64",
        "n_chains": 4,
        "total_nuts_draws": 12000,
        "divergences": 0,
        "max_split_rhat": 1.18,
        "min_ess": 5000.0,
        "max_ks_nuts_vs_is": 0.14,
        "max_quantile_diff_sigma": 0.22,
    }
    m4_ok, m4_errs = validate_two_sampler_agreement(bad_sampler)
    m4_killed = (not m4_ok) and any("two_sampler_rhat_violation" in e for e in m4_errs)

    killed_count = sum(1 for k in (m1_killed, m2_killed, m3_killed, m4_killed) if k)
    return {
        "clean_block_passed": bool(clean_audit["passed"]),
        "clean_block_corr_inv_res_f64": clean_audit["corr_inv_res_f64"],
        "clean_block_raw_inv_res_f32": clean_audit["raw_inv_res_f32"],
        "transposed_corr_matrix_killed": m1_killed,
        "transposed_corr_matrix_error": m1_err,
        "zeroed_charm_loop_nuisance_killed": m2_killed,
        "zeroed_charm_loop_nuisance_error": m2_err,
        "fp32_truncation_injection_killed": m3_killed,
        "fp32_truncation_injection_error": m3_err,
        "non_converged_sampler_killed": m4_killed,
        "non_converged_sampler_errors": m4_errs,
        "killed_count": killed_count,
        "total_mutants": 4,
        "all_mutants_killed": killed_count == 4,
    }


# ---------------------------------------------------------------------------
# Part 5: Verified U1 Strict-FP64 Wave 2 Phase 2 Snapshot (exp-w2-p2-u1)
# ---------------------------------------------------------------------------
SMELLI_GLOBAL_568_CHARM_SWEEP: tuple[dict[str, float], ...] = (
    {
        "rho_had": -0.80,
        "sigma_a0": 0.30,
        "sigma_a1": 0.50,
        "u1_profiled_best_c9": -0.463233,
        "u1_profiled_std_c9": 0.147336,
        "u1_profiled_best_a0": -0.484196,
        "u1_profiled_best_a1": 0.455176,
        "dchi2_unprofiled_improvement": 27.887399,
        "dchi2_profiled_u1_over_sm_charm": 10.734775,
        "sigma_profiled_u1_1dof": 3.2764,
        "posterior_corr_c9_a0": -0.463783,
    },
    {
        "rho_had": -0.70,
        "sigma_a0": 0.30,
        "sigma_a1": 0.50,
        "u1_profiled_best_c9": -0.439982,
        "u1_profiled_std_c9": 0.150321,
        "u1_profiled_best_a0": -0.502377,
        "u1_profiled_best_a1": 0.380056,
        "dchi2_unprofiled_improvement": 27.887399,
        "dchi2_profiled_u1_over_sm_charm": 9.282199,
        "sigma_profiled_u1_1dof": 3.0467,
        "posterior_corr_c9_a0": -0.484271,
    },
    {
        "rho_had": -0.60,
        "sigma_a0": 0.30,
        "sigma_a1": 0.50,
        "u1_profiled_best_c9": -0.423170,
        "u1_profiled_std_c9": 0.152377,
        "u1_profiled_best_a0": -0.513275,
        "u1_profiled_best_a1": 0.317302,
        "dchi2_unprofiled_improvement": 27.887399,
        "dchi2_profiled_u1_over_sm_charm": 8.344514,
        "sigma_profiled_u1_1dof": 2.8887,
        "posterior_corr_c9_a0": -0.498392,
    },
    {
        "rho_had": -0.40,
        "sigma_a0": 0.30,
        "sigma_a1": 0.50,
        "u1_profiled_best_c9": -0.401314,
        "u1_profiled_std_c9": 0.154986,
        "u1_profiled_best_a0": -0.521007,
        "u1_profiled_best_a1": 0.213307,
        "dchi2_unprofiled_improvement": 27.887399,
        "dchi2_profiled_u1_over_sm_charm": 7.242554,
        "sigma_profiled_u1_1dof": 2.6912,
        "posterior_corr_c9_a0": -0.516819,
    },
    {
        "rho_had": -0.20,
        "sigma_a0": 0.30,
        "sigma_a1": 0.50,
        "u1_profiled_best_c9": -0.388927,
        "u1_profiled_std_c9": 0.156530,
        "u1_profiled_best_a0": -0.516278,
        "u1_profiled_best_a1": 0.123865,
        "dchi2_unprofiled_improvement": 27.887399,
        "dchi2_profiled_u1_over_sm_charm": 6.664500,
        "sigma_profiled_u1_1dof": 2.5816,
        "posterior_corr_c9_a0": -0.528774,
    },
    {
        "rho_had": 0.00,
        "sigma_a0": 0.30,
        "sigma_a1": 0.50,
        "u1_profiled_best_c9": -0.382370,
        "u1_profiled_std_c9": 0.157504,
        "u1_profiled_best_a0": -0.502488,
        "u1_profiled_best_a1": 0.039376,
        "dchi2_unprofiled_improvement": 27.887399,
        "dchi2_profiled_u1_over_sm_charm": 6.362349,
        "sigma_profiled_u1_1dof": 2.5224,
        "posterior_corr_c9_a0": -0.537898,
    },
)

VERIFIED_U1_TWO_SAMPLER_3D: dict[str, Any] = {
    "model": "3d_u1_lmu_ltau_c9_a0_a1",
    "rho_had": -0.60,
    "dtype": "float64",
    "n_chains": 4,
    "n_warmup": 1500,
    "n_draws_per_chain": 3000,
    "total_nuts_draws": 12000,
    "divergences": 0,
    "mean_acceptance_rate": 0.9263,
    "max_split_rhat": 1.001053,
    "min_ess": 5567.1,
    "is_draws": 32768,
    "is_kish_ess": 29785.7,
    "is_efficiency_pct": 90.9,
    "max_ks_nuts_vs_is": 0.013429,
    "max_quantile_diff_sigma": 0.047334,
    "posterior_corr_c9_a0": -0.501479,
    "c9_mu_nuts_mean": -0.430114,
    "c9_mu_nuts_std": 0.153456,
    "c9_mu_is_mean": -0.427960,
    "c9_mu_is_std": 0.152598,
    "a0_charm_nuts_mean": -0.504309,
    "a0_charm_nuts_std": 0.209382,
    "a1_charm_nuts_mean": 0.308151,
    "a1_charm_nuts_std": 0.364157,
}

VERIFIED_U1_TWO_SAMPLER_4D: dict[str, Any] = {
    "model": "4d_c9_c10_a0_a1",
    "rho_had": -0.60,
    "dtype": "float64",
    "n_chains": 4,
    "n_warmup": 1500,
    "n_draws_per_chain": 3000,
    "total_nuts_draws": 12000,
    "divergences": 0,
    "mean_acceptance_rate": 0.9252,
    "max_split_rhat": 1.000612,
    "min_ess": 5782.7,
    "is_draws": 32768,
    "is_kish_ess": 28901.3,
    "is_efficiency_pct": 88.2,
    "max_ks_nuts_vs_is": 0.014938,
    "max_quantile_diff_sigma": 0.035422,
    "c9_mu_nuts_mean": -0.189659,
    "c9_mu_nuts_std": 0.198872,
    "c10_mu_nuts_mean": 0.208278,
    "c10_mu_nuts_std": 0.112882,
    "a0_charm_nuts_mean": -0.628286,
    "a0_charm_nuts_std": 0.223828,
    "a1_charm_nuts_mean": 0.357068,
    "a1_charm_nuts_std": 0.361332,
}

VERIFIED_U1_C4_NEFF: dict[str, Any] = {
    "solver": "classy_3.4.5.0_calibrated_fp64_jax_flrw",
    "classy_version": "3.4.5.0",
    "class_vs_jax_max_rel_err": 0.0003571,
    "n_chains": 4,
    "total_draws": 10000,
    "divergences": 0,
    "max_split_rhat": 1.000345,
    "min_ess": 2958.6,
    "posterior_omega_m": [0.29589, 0.00399],
    "posterior_H0_km_s_mpc": [69.282, 0.504],
    "posterior_omega_b": [0.0223, 0.000139],
    "posterior_neff_unconstrained": [3.2088, 0.0792],
    "delta_neff_95cl_upper_physical_ge0": 0.2973,
    "rd_at_dneff_0_mpc": 147.3922,
    "rd_at_dneff_0p30_mpc": 145.9064,
    "delta_rd_at_0p30_mpc": -1.4858,
    "u1_light_zprime_thermalization_mass_bound_mev": 10.0,
    "u1_heavy_tev_zprime_delta_neff": 0.0,
}

VERIFIED_V437_SANDBOX_SUMMARY: dict[str, Any] = {
    "sandbox_location": "/tmp/physproof-v437-sandbox",
    "physproof_head_sha": "335e1ce4393ff1c6262c0fd386f974f8f6a39de5",
    "source_toolchain": "leanprover/lean4:v4.37.0",
    "target_toolchain": "leanprover/lean4:v4.37.0",
    "lakefile_check_build_rc": 0,
    "total_lean_files": 10861,
    "total_loc": 2656483,
    "total_sorrys": 59,
    "sorry_files_count": 27,
    "connection_lean_sorrys": 2,
    "connection_lean_sorry_lines": [613, 624],
    "fiber_bundle_smoothness_axioms": 2,
    "tauceti_connection_target_theorem": "TauCeti.PrincipalBundle.IsConnectionForm.existsUnique_isHorizontalMap",
    "tauceti_v437_tag_available": True,
    "mathlib4_v437_tag_available": True,
    "lean4_cli_v437_tag_available": True,
    "pure_init_closure_tested": 20,
    "pure_init_closure_passed": 20,
    "rawdata_non_mathlib_tested": 11,
    "rawdata_non_mathlib_passed": 11,
    "theory_certs_tested": 3,
    "theory_certs_passed": 3,
    "v437_compile_warnings": 0,
    "v437_compile_deprecations": 0,
    "v437_compile_errors": 0,
    "tauceti_pr_slices_export_ready": 4,
    "tauceti_pr_slices_total": 4,
    "tauceti_pr_total_modules": 20,
    "tauceti_pr_total_loc": 7529,
}


def build_charm_loop_class_c_receipt() -> dict[str, Any]:
    """Build a `guards/pple_receipt.py`-compliant Class-C quarantined receipt for Lane-2 Phase 2."""
    mutants = run_charm_loop_mutant_suite()

    # Construct deterministic split PPLE v1 index bytes matching edge.wasm::validate_pple
    pin_digest = hashlib.sha256(b"physproof-lane2-phase2-fp64-smelli568-class-v437/v1").digest()
    episodes = [
        PpleEpisode(
            episode_id=1,
            timestamp_ms=1797546000000,
            epoch_id=2,
            target="wave2.charm_loop_fp64_audit.u1_lmu_ltau",
            flags=0x27,
            cu_consumed=0.065,
            commit_or_pin_sha256=pin_digest,
        )
    ]
    cells = [
        PpleCell(
            cell_id=0,
            best_episode_idx=0,
            fitness_score=8.344514,
            novelty_score=0.501479,
            label="u1_lmu_ltau_charm_profiled_hold",
            layer_mask=0x04,
            updated_ms=1797546000000,
        )
    ]
    pple_bytes, chain_tip_hex = encode_pple_v1_index(episodes, cells)
    pple_ok, pple_errs = validate_pple_v1_index_bytes(pple_bytes)
    if not pple_ok:
        raise ValueError(f"Internal PPLE v1 encoding failure: {pple_errs}")

    empirical_summary: dict[str, Any] = {
        "epistemic_class": EPISTEMIC_CLASS_C_QUARANTINED,
        "kernel_authority": KERNEL_AUTHORITY_FORGE,
        "compute_pool": "U1",
        "session_name": "exp-w2-p2-u1",
        "sku": "cpu-highram",
        "fp64_hardware": "x86_64_native_ieee754_float64 (8 vCPU, 50.99 GiB)",
        "gpu_fallback_reason": "colab_a100_h100_http_503_service_unavailable",
        "jax_x64_enabled": True,
        "probe_dtype": "float64",
        "sibling_sessions_untouched": ["physproof-gut-pci", "physproof-v437"],
        "smelli_global_obs_total": 568,
        "smelli_wet_obs_total": 456,
        "smelli_quarks_correlated_dim": 306,
        "smelli_leptons_correlated_dim": 7,
        "smelli_nonfast_supplement_dim": 255,
        "fp64_vs_fp32_full_cov": {
            "quarks_306_raw_cov_cond_f64": 7.668754642677593e87,
            "full_568_raw_cov_cond_f64": 5.5961166666183196e76,
            "corr_cond_f64": 65668.34648934852,
            "corr_min_eig_f64": 0.00046575504117087963,
            "corr_inv_res_f64": 1.890527664971664e-13,
            "corr_inv_res_f32": 4.7426852913574555e-05,
            "raw_cov_inv_res_f32": 1e30,
            "dchi2_c9_m08_f64": -26.60816294,
            "dchi2_c9_m08_exact_wet": -25.60273,
            "dchi2_c9_m08_exact_smeft": -25.629032,
            "dchi2_c9_m08_whitened_f32": -26.60821533,
            "abs_drift_dchi2_whitened_f32_vs_f64": 5.2393564260455605e-05,
            "dchi2_c9_m08_raw_f32_overflow": True,
        },
        "charm_loop_profile_sweep": list(SMELLI_GLOBAL_568_CHARM_SWEEP),
        "charm_loop_wide_prior_stress_m06": {
            "rho_had": -0.60,
            "sigma_a0": 0.60,
            "sigma_a1": 1.00,
            "u1_profiled_best_c9": -0.298227,
            "u1_profiled_std_c9": 0.161407,
            "dchi2_profiled_u1_over_sm_charm": 3.624237,
            "sigma_profiled_u1_1dof": 1.9037,
            "posterior_corr_c9_a0": -0.561637,
        },
        "two_sampler_3d_u1_lmu_ltau": dict(VERIFIED_U1_TWO_SAMPLER_3D),
        "two_sampler_4d_c9_c10": dict(VERIFIED_U1_TWO_SAMPLER_4D),
        "c4_cosmology_neff": dict(VERIFIED_U1_C4_NEFF),
        "u1_lmu_ltau_verdict": "HOLD",
        "v437_sandbox_audit": dict(VERIFIED_V437_SANDBOX_SUMMARY),
    }

    receipt = build_wave2_class_c_receipt(
        theory_id="u1_lmu_ltau_charm_loop_fp64",
        lean_module="PhysProof.Targets.TheoryCerts.UvZPrimeLeptoquark.Cert",
        lean_cert_sha256=pin_digest.hex(),
        nanoda_wasm_report={
            "status": "class_c_empirical_audit_only_zero_kernel_authority",
            "kernel_authority": KERNEL_AUTHORITY_FORGE,
            "axioms": [],
        },
        empirical_summary=empirical_summary,
        negative_controls=mutants,
        pple_bin_sha256=hashlib.sha256(pple_bytes).hexdigest(),
        pple_chain_tip_sha256=chain_tip_hex,
        trial_count_cumulative=6,
        cu_consumed=0.065,
        episode_outcome="sm_null_survived",
        first_unjustified_step=(
            "Off-kernel Class C global 568-observable smelli 2nd-order WET Taylor expansion + "
            "parameterized non-factorizable q^2-linear charm-loop nuisance prior "
            "(a0 + a1 * q^2/m_B^2, sigma_a0=0.30, sigma_a1=0.50) + compressed CMB/BAO Delta N_eff "
            "likelihood (not formally verified in Lean 4 kernel)."
        ),
        saturation_state={
            "status": "active",
            "saturated": False,
            "reason": (
                "Full 568-obs smelli + charm-loop profiling reduces u1_lmu_ltau dChi2 from 27.89 "
                "to 8.34 (2.89 sigma at rho_had=-0.60; 1.90 sigma wide prior; 0.95 sigma in 4D "
                "with free C10) with persistent rho(C9,a0)=-0.50; remains Class-C HOLD pending "
                "Belle II Q_5/R_K*."
            ),
            "should_handoff_to_human": False,
            "metrics": {"cumulative_trials": 6, "profiled_sigma_1dof": 2.8887},
        },
    )
    # Also surface explicit top-level epistemic_class & kernel_authority for fail-closed audits
    receipt["epistemic_class"] = EPISTEMIC_CLASS_C_QUARANTINED
    receipt["kernel_authority"] = KERNEL_AUTHORITY_FORGE
    assert_zero_pii(json.dumps(receipt, sort_keys=True), context="charm_loop_class_c_receipt")
    return receipt


def validate_charm_loop_class_c_receipt(receipt: dict[str, Any]) -> tuple[bool, list[str]]:
    """Fail-closed end-to-end validator combining `guards/pple_receipt.py` and FP64/sampler/C4 gates."""
    ok_base, errs = validate_wave2_class_c_receipt(receipt)
    errs = list(errs)

    if receipt.get("epistemic_class") != EPISTEMIC_CLASS_C_QUARANTINED:
        errs.append(
            f"class_c_epistemic_violation: expected {EPISTEMIC_CLASS_C_QUARANTINED!r}, "
            f"got {receipt.get('epistemic_class')!r}"
        )
    if receipt.get("kernel_authority") != 0:
        errs.append(f"kernel_authority_violation: must be 0, got {receipt.get('kernel_authority')!r}")

    emp = receipt.get("empirical_class_c_gauntlet")
    if not isinstance(emp, dict):
        errs.append("missing_empirical_class_c_gauntlet")
        return False, errs

    if emp.get("epistemic_class") != EPISTEMIC_CLASS_C_QUARANTINED:
        errs.append("empirical_epistemic_class_violation")
    if emp.get("kernel_authority") != 0:
        errs.append("empirical_kernel_authority_violation")

    sku = str(emp.get("sku", "")).strip().lower()
    if sku in BANNED_FP64_SKUS or sku not in ALLOWED_FP64_SKUS:
        errs.append(f"fp64_sku_violation: sku={sku!r} forbidden for strict-FP64 physics")
    if emp.get("jax_x64_enabled") is not True or emp.get("probe_dtype") != "float64":
        errs.append("fp64_precision_violation: JAX_ENABLE_X64=1 and float64 probe required")

    if int(emp.get("smelli_global_obs_total", 0)) < 300:
        errs.append("smelli_obs_count_below_300")
    if emp.get("u1_lmu_ltau_verdict") not in ALLOWED_VERDICTS:
        errs.append(f"invalid_verdict: {emp.get('u1_lmu_ltau_verdict')!r}")

    fp_audit = emp.get("fp64_vs_fp32_full_cov", {})
    if isinstance(fp_audit, dict):
        try:
            assert_no_fp32_truncation_residual(float(fp_audit.get("corr_inv_res_f64", 1.0)))
        except ValueError as exc:
            errs.append(str(exc))
    else:
        errs.append("missing_fp64_vs_fp32_full_cov")

    ok_3d, errs_3d = validate_two_sampler_agreement(emp.get("two_sampler_3d_u1_lmu_ltau", {}))
    if not ok_3d:
        errs.extend(f"3d:{e}" for e in errs_3d)
    ok_4d, errs_4d = validate_two_sampler_agreement(emp.get("two_sampler_4d_c9_c10", {}))
    if not ok_4d:
        errs.extend(f"4d:{e}" for e in errs_4d)
    ok_c4, errs_c4 = validate_c4_neff_constraint(emp.get("c4_cosmology_neff", {}))
    if not ok_c4:
        errs.extend(errs_c4)

    muts = receipt.get("planted_negative_controls", {})
    if not isinstance(muts, dict) or not muts.get("all_mutants_killed") or int(muts.get("killed_count", 0)) < 3:
        errs.append("statistical_mutants_not_killed")

    pii = find_pii_or_local_paths(json.dumps(receipt, sort_keys=True))
    if pii:
        errs.append(f"zero_pii_violation: {pii}")
    return (ok_base and len(errs) == 0), errs
