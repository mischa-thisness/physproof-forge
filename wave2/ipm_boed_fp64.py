"""Wave 2 Phase 2 Strict-FP64 Charm-Loop Sensitivity, IPM-BOED & Pure-Init E4 Certificates.

Strictly Python >= 3.10 standard library ONLY (zero third-party imports — root
`pyproject.toml` `dependencies = []` enforced by `guards/spdx_audit.py`).

Implements:
  1. Strict epistemic quarantine constants & validators:
       - `CLASS_C_EMPIRICAL_UNVERIFIED_BY_KERNEL` for all off-kernel FP64
         profile-likelihood, BlackJAX NUTS/HMC, and differentiable IPM-BOED outputs.
       - `CLASS_A_CANDIDATE_PURE_INIT_E4` (`kernel_authority = 0` until checked
         by the independent Lean 4 kernel & `nanoda_lib` Wasm) for emitted
         zero-Mathlib `import Init` E4 certificates.
  2. Fail-closed pure-stdlib covariance symmetry, scale-invariant correlation
     Cholesky/LDL^T positive-definiteness, and typed DESI/flavour observable-row
     transpose guards + 3 planted negative-control mutants.
  3. Pure-stdlib 3x3 Fisher Information Matrix / Schur-complement nuisance-
     marginalized EIG & D-optimality verifier + ranking-invariant checker over
     the U1 Colab strict-FP64 (`JAX_ENABLE_X64=1`) Wave 2 Phase 2 results
     (`u1_lmu_ltau` charm-loop sweep & 5-experiment IPM-BOED rankings).
  4. Exact rational/integer E4 raw-data certificate verifiers & zero-Mathlib
     `import Init` Lean 4 emitters (0 sorry, `decide`-only) for:
       - `LandauerRawTrajectoryCert` (Berut et al. Nature 2012; Jun, Gavrilov &
         Bechhoefer PRL 2014 + planted sub-Landauer negative controls).
       - `AlphaRecoilTabletopCert` (Morel Rb-87 Nature 2020; Parker Cs-133
         Science 2018; Fan a_e QED PRL 2023; CODATA 2022 + planted zero-tension
         negative control).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Sequence

from guards.pple_receipt import (
    REQUIRED_CLASS_C_TRUST_TIER,
    assert_zero_pii,
    find_pii_or_local_paths,
)

# ---------------------------------------------------------------------------
# Epistemic Class Constants (Hard Quarantine Boundary)
# ---------------------------------------------------------------------------
EPISTEMIC_CLASS_C_EMPIRICAL = "CLASS_C_EMPIRICAL_UNVERIFIED_BY_KERNEL"
EPISTEMIC_CLASS_A_CANDIDATE_E4 = "CLASS_A_CANDIDATE_PURE_INIT_E4"
KERNEL_AUTHORITY_FORGE = 0

ALLOWED_FP64_SKUS: frozenset[str] = frozenset({"a100", "h100", "cpu-highram"})
BANNED_FP64_SKUS: frozenset[str] = frozenset({"t4", "l4", "g4", "tpu-v6e", "tpu-v5e"})


# ---------------------------------------------------------------------------
# Part 1: Fail-Closed Pure-Stdlib Covariance Symmetry, PSD & Transpose Guards
# ---------------------------------------------------------------------------
def _cholesky_lower_stdlib(mat: Sequence[Sequence[float]], *, min_pivot: float = 1e-12) -> list[list[float]]:
    """Pure-stdlib Cholesky decomposition L L^T = mat; raises ValueError if non-PD."""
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


def validate_covariance_matrix_stdlib(
    cov: Sequence[Sequence[float]],
    *,
    labels: Sequence[str] | None = None,
    tol_rel_sym: float = 1e-12,
    min_corr_pivot: float = 1e-10,
) -> dict[str, Any]:
    """Fail-closed pure-stdlib covariance symmetry, variance-positivity & PSD guard.

    Checks:
      1. Square non-empty matrix with strictly finite entries and C_ii > 0.
      2. Scale-invariant transpose symmetry: max|C_ij - C_ji| / sqrt(C_ii C_jj) <= tol_rel_sym.
      3. Strict positive-definiteness of the dimensionless correlation matrix R via
         Cholesky factorization (immune to 1e18 unit scaling between BR ~ 1e-10 and P5' ~ 1).
      4. Non-degenerate off-diagonal correlations |rho_ij| < 1 - 1e-12.
    """
    n = len(cov)
    if n == 0 or any(len(row) != n for row in cov):
        raise ValueError("cov_guard_shape_error: expected non-empty square covariance matrix")
    if labels is not None and len(labels) != n:
        raise ValueError(f"cov_guard_label_length_mismatch: len(labels)={len(labels)} != {n}")

    mat = [[float(v) for v in row] for row in cov]
    for i in range(n):
        for j in range(n):
            if not math.isfinite(mat[i][j]):
                raise ValueError(f"cov_guard_non_finite: non-finite entry at ({i}, {j})")

    stds: list[float] = []
    for i in range(n):
        if mat[i][i] <= 0.0:
            raise ValueError(f"cov_guard_non_positive_variance: C[{i},{i}]={mat[i][i]} <= 0")
        stds.append(math.sqrt(mat[i][i]))

    max_abs_asym = 0.0
    max_rel_asym = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            diff = abs(mat[i][j] - mat[j][i])
            scale = stds[i] * stds[j]
            rel = diff / scale
            if diff > max_abs_asym:
                max_abs_asym = diff
            if rel > max_rel_asym:
                max_rel_asym = rel
            if rel > tol_rel_sym:
                raise ValueError(
                    f"cov_guard_transpose_asymmetry: ({i},{j}) rel_asym={rel:.3e} > {tol_rel_sym:.1e}"
                )

    corr = [[0.0] * n for _ in range(n)]
    max_abs_corr = 0.0
    for i in range(n):
        corr[i][i] = 1.0
        for j in range(i + 1, n):
            rho = 0.5 * (mat[i][j] + mat[j][i]) / (stds[i] * stds[j])
            corr[i][j] = rho
            corr[j][i] = rho
            if abs(rho) > max_abs_corr:
                max_abs_corr = abs(rho)
            if abs(rho) >= 1.0 - 1e-12:
                raise ValueError(
                    f"cov_guard_degenerate_correlation: |rho[{i},{j}]|={abs(rho):.6f} >= 1"
                )

    chol_corr = _cholesky_lower_stdlib(corr, min_pivot=min_corr_pivot)
    min_chol_diag = min(chol_corr[i][i] for i in range(n))
    logdet_corr = 2.0 * sum(math.log(chol_corr[i][i]) for i in range(n))
    return {
        "dim": n,
        "max_abs_asymmetry": max_abs_asym,
        "max_rel_asymmetry": max_rel_asym,
        "max_abs_offdiag_corr": max_abs_corr,
        "min_corr_cholesky_diag": min_chol_diag,
        "corr_logdet": logdet_corr,
        "passed": True,
    }


def validate_desi_flavour_typed_covariance(
    rows: Sequence[tuple[str, float, float]],
    cov: Sequence[Sequence[float]],
    canonical_order: Sequence[str],
    *,
    desi_z233_dm_label: str = "DESI_Lya_z2.330_DM_over_rs",
    desi_z233_dh_label: str = "DESI_Lya_z2.330_DH_over_rs",
    rel_sigma_tol: float = 1e-6,
) -> dict[str, Any]:
    """Fail-closed typed DESI/flavour observable-row + covariance alignment guard.

    Rejects:
      - Asymmetric or non-PSD covariance matrices;
      - Observable label ordering mismatch against `canonical_order`;
      - Unpermuted covariance transpose (`sqrt(C_ii) != sigma_i`);
      - DESI DR2 Lya `z=2.330` `(DH_over_rs, DM_over_rs)` untyped positional swap
        violating FRW geometry (`DM_over_rs <= 3 * DH_over_rs`).
    """
    labels = [r[0] for r in rows]
    audit = validate_covariance_matrix_stdlib(cov, labels=labels)
    if list(labels) != list(canonical_order):
        raise ValueError("cov_guard_label_order_mismatch: row labels diverge from canonical keys")

    row_map: dict[str, tuple[float, float]] = {}
    for idx, (label, val, sigma) in enumerate(rows):
        if not math.isfinite(val) or not math.isfinite(sigma) or sigma <= 0.0:
            raise ValueError(f"cov_guard_invalid_row: row {idx} ({label}) has val={val}, sigma={sigma}")
        cov_std = math.sqrt(float(cov[idx][idx]))
        if abs(cov_std - sigma) / max(sigma, 1e-15) > rel_sigma_tol:
            raise ValueError(
                f"cov_guard_diagonal_transpose_mismatch: row {idx} ({label}) "
                f"sqrt(C_ii)={cov_std:.6g} != sigma={sigma:.6g}"
            )
        row_map[label] = (float(val), float(sigma))

    if desi_z233_dm_label in row_map and desi_z233_dh_label in row_map:
        dm_val = row_map[desi_z233_dm_label][0]
        dh_val = row_map[desi_z233_dh_label][0]
        if dm_val <= 3.0 * dh_val:
            raise ValueError(
                f"cov_guard_desi_z233_transpose: DM/rs={dm_val:.3f} <= 3 * DH/rs={3.0 * dh_val:.3f}"
            )
    return audit


def run_planted_covariance_mutant_suite() -> dict[str, Any]:
    """Execute 3 planted DESI/flavour covariance-transpose & non-PSD negative controls."""
    # Canonical clean 4x4 joint DESI z=2.330 + Flavour (P5', FL) block
    clean_rows: list[tuple[str, float, float]] = [
        ("DESI_Lya_z2.330_DM_over_rs", 38.988, 0.531),
        ("DESI_Lya_z2.330_DH_over_rs", 8.632, 0.101),
        ("FLAV_P5p_4_6", -0.300, 0.115),
        ("FLAV_FL_4_6", 0.695, 0.048),
    ]
    canonical = [r[0] for r in clean_rows]
    s0, s1, s2, s3 = 0.531, 0.101, 0.115, 0.048
    clean_cov = [
        [s0 * s0, -0.431 * s0 * s1, 0.0, 0.0],
        [-0.431 * s0 * s1, s1 * s1, 0.0, 0.0],
        [0.0, 0.0, s2 * s2, 0.22 * s2 * s3],
        [0.0, 0.0, 0.22 * s2 * s3, s3 * s3],
    ]
    clean_audit = validate_desi_flavour_typed_covariance(clean_rows, clean_cov, canonical)

    # Mutant 1: Asymmetric covariance transpose (C[2][3] != C[3][2])
    cov_asym = [list(r) for r in clean_cov]
    cov_asym[2][3] += 0.05 * s2 * s3
    asym_rejected = False
    asym_err = ""
    try:
        validate_desi_flavour_typed_covariance(clean_rows, cov_asym, canonical)
    except ValueError as exc:
        asym_rejected = True
        asym_err = str(exc)

    # Mutant 2: Sign-flipped amplified off-diagonal correlation breaking PSD
    cov_nonpsd = [list(r) for r in clean_cov]
    cov_nonpsd[2][3] = -1.25 * s2 * s3
    cov_nonpsd[3][2] = -1.25 * s2 * s3
    nonpsd_rejected = False
    nonpsd_err = ""
    try:
        validate_desi_flavour_typed_covariance(clean_rows, cov_nonpsd, canonical)
    except ValueError as exc:
        nonpsd_rejected = True
        nonpsd_err = str(exc)

    # Mutant 3: DESI z=2.330 (DH, DM) row-transpose with unpermuted covariance
    rows_swapped = list(clean_rows)
    rows_swapped[0] = (canonical[0], 8.632, 0.101)
    rows_swapped[1] = (canonical[1], 38.988, 0.531)
    row_transpose_rejected = False
    row_transpose_err = ""
    try:
        validate_desi_flavour_typed_covariance(rows_swapped, clean_cov, canonical)
    except ValueError as exc:
        row_transpose_rejected = True
        row_transpose_err = str(exc)

    return {
        "clean_block_passed": bool(clean_audit["passed"]),
        "asymmetric_cov_transpose_rejected": asym_rejected,
        "asymmetric_cov_transpose_error": asym_err,
        "sign_flipped_nonpsd_rejected": nonpsd_rejected,
        "sign_flipped_nonpsd_error": nonpsd_err,
        "desi_flavour_row_transpose_rejected": row_transpose_rejected,
        "desi_flavour_row_transpose_error": row_transpose_err,
        "all_mutants_killed": bool(asym_rejected and nonpsd_rejected and row_transpose_rejected),
    }


# ---------------------------------------------------------------------------
# Part 2: Pure-Stdlib 3x3 FIM / Schur-Complement EIG & IPM-BOED Verifier
# ---------------------------------------------------------------------------
def _det3(m: Sequence[Sequence[float]]) -> float:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _inv3(m: Sequence[Sequence[float]]) -> list[list[float]]:
    d = _det3(m)
    if not math.isfinite(d) or abs(d) <= 1e-30:
        raise ValueError(f"ipm_boed_singular_fim: det(F)={d:.3e}")
    return [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / d,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / d,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / d,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / d,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / d,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / d,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / d,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / d,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / d,
        ],
    ]


def compute_ipm_boed_design_metrics_stdlib(
    *,
    prior_cov_3d: Sequence[Sequence[float]],
    jacobian_rows: Sequence[tuple[float, float, float]],
    sigmas: Sequence[float],
    channel_weights: Sequence[float] | None = None,
) -> dict[str, float]:
    """Pure-stdlib 3D Fisher Information, Schur-complement EIG(C9_NP) & D-optimality."""
    validate_covariance_matrix_stdlib(prior_cov_3d)
    m_obs = len(jacobian_rows)
    if m_obs == 0 or len(sigmas) != m_obs:
        raise ValueError("ipm_boed_shape_mismatch: jacobian_rows and sigmas must match")
    weights = [1.0] * m_obs if channel_weights is None else [float(w) for w in channel_weights]
    if len(weights) != m_obs or any(w < 0.0 or not math.isfinite(w) for w in weights):
        raise ValueError("ipm_boed_invalid_weights: channel weights must be finite and >= 0")

    prior_prec = _inv3(prior_cov_3d)
    fim_exp = [[0.0, 0.0, 0.0] for _ in range(3)]
    for row, sig, w in zip(jacobian_rows, sigmas, weights):
        if sig <= 0.0 or not math.isfinite(sig):
            raise ValueError(f"ipm_boed_invalid_sigma: {sig}")
        inv_var = w / (sig * sig)
        for a in range(3):
            for b in range(3):
                fim_exp[a][b] += inv_var * float(row[a]) * float(row[b])

    fim_post = [[prior_prec[a][b] + fim_exp[a][b] for b in range(3)] for a in range(3)]
    det_prior = _det3(prior_prec)
    det_post = _det3(fim_post)
    if det_prior <= 0.0 or det_post <= 0.0:
        raise ValueError("ipm_boed_non_pd_fim: determinant must be strictly positive")

    cov_post = _inv3(fim_post)
    var_c9_prior = float(prior_cov_3d[0][0])
    var_c9_post = float(cov_post[0][0])
    if var_c9_post <= 0.0 or var_c9_post > var_c9_prior * (1.0 + 1e-12):
        raise ValueError("ipm_boed_variance_monotonicity_violation")

    eig_total = 0.5 * (math.log(det_post) - math.log(det_prior))
    eig_c9_marg = 0.5 * math.log(max(1.0, var_c9_prior / var_c9_post))
    schur_gain = (1.0 / var_c9_post) - (1.0 / var_c9_prior)
    return {
        "eig_c9_marginalized_nats": eig_c9_marg,
        "eig_total_3d_nats": eig_total,
        "schur_fisher_gain_c9": schur_gain,
        "d_optimality_logdet_fim": math.log(det_post),
        "var_c9_post": var_c9_post,
    }


# ---------------------------------------------------------------------------
# Verified U1 Colab Strict-FP64 (`JAX_ENABLE_X64=1`) Wave 2 Phase 2 Snapshot
# ---------------------------------------------------------------------------
LANE2_CHARM_LOOP_PROFILE_SWEEP: tuple[dict[str, float], ...] = (
    {"delta_c9_charm": -0.6, "u1_lmu_ltau_dchi2_disp": 7.35870, "u1_lmu_ltau_dchi2_flat": 6.87336, "uv_lq_s3_dchi2_disp": 19.49981, "uv_lq_u1_dchi2_disp": 19.46619, "u1_lmu_ltau_best_c9_np": -1.00723},
    {"delta_c9_charm": -0.5, "u1_lmu_ltau_dchi2_disp": 8.61108, "u1_lmu_ltau_dchi2_flat": 8.15139, "uv_lq_s3_dchi2_disp": 19.80899, "uv_lq_u1_dchi2_disp": 19.77493, "u1_lmu_ltau_best_c9_np": -1.09807},
    {"delta_c9_charm": -0.4, "u1_lmu_ltau_dchi2_disp": 9.92367, "u1_lmu_ltau_dchi2_flat": 9.50858, "uv_lq_s3_dchi2_disp": 20.10979, "uv_lq_u1_dchi2_disp": 20.07553, "u1_lmu_ltau_best_c9_np": -1.19710},
    {"delta_c9_charm": -0.3, "u1_lmu_ltau_dchi2_disp": 11.28928, "u1_lmu_ltau_dchi2_flat": 10.94164, "uv_lq_s3_dchi2_disp": 20.40370, "uv_lq_u1_dchi2_disp": 20.36878, "u1_lmu_ltau_best_c9_np": -1.28648},
    {"delta_c9_charm": -0.2, "u1_lmu_ltau_dchi2_disp": 12.70387, "u1_lmu_ltau_dchi2_flat": 12.44598, "uv_lq_s3_dchi2_disp": 20.69288, "uv_lq_u1_dchi2_disp": 20.65789, "u1_lmu_ltau_best_c9_np": -1.38239},
    {"delta_c9_charm": -0.1, "u1_lmu_ltau_dchi2_disp": 14.16255, "u1_lmu_ltau_dchi2_flat": 14.01941, "uv_lq_s3_dchi2_disp": 20.97928, "uv_lq_u1_dchi2_disp": 20.94386, "u1_lmu_ltau_best_c9_np": -1.48561},
    {"delta_c9_charm": 0.0, "u1_lmu_ltau_dchi2_disp": 15.65919, "u1_lmu_ltau_dchi2_flat": 15.65919, "uv_lq_s3_dchi2_disp": 21.26596, "uv_lq_u1_dchi2_disp": 21.23031, "u1_lmu_ltau_best_c9_np": -1.59636},
    {"delta_c9_charm": 0.1, "u1_lmu_ltau_dchi2_disp": 17.19253, "u1_lmu_ltau_dchi2_flat": 17.36642, "uv_lq_s3_dchi2_disp": 21.55389, "uv_lq_u1_dchi2_disp": 21.51803, "u1_lmu_ltau_best_c9_np": -1.69095},
    {"delta_c9_charm": 0.2, "u1_lmu_ltau_dchi2_disp": 18.75788, "u1_lmu_ltau_dchi2_flat": 19.13869, "uv_lq_s3_dchi2_disp": 21.84752, "uv_lq_u1_dchi2_disp": 21.81110, "u1_lmu_ltau_best_c9_np": -1.79114},
    {"delta_c9_charm": 0.3, "u1_lmu_ltau_dchi2_disp": 20.35458, "u1_lmu_ltau_dchi2_flat": 20.97640, "uv_lq_s3_dchi2_disp": 22.14657, "uv_lq_u1_dchi2_disp": 22.11015, "u1_lmu_ltau_best_c9_np": -1.87027},
    {"delta_c9_charm": 0.4, "u1_lmu_ltau_dchi2_disp": 21.98071, "u1_lmu_ltau_dchi2_flat": 22.88326, "uv_lq_s3_dchi2_disp": 22.45647, "uv_lq_u1_dchi2_disp": 22.41935, "u1_lmu_ltau_best_c9_np": -1.98109},
    {"delta_c9_charm": 0.5, "u1_lmu_ltau_dchi2_disp": 23.63525, "u1_lmu_ltau_dchi2_flat": 24.85817, "uv_lq_s3_dchi2_disp": 22.77741, "uv_lq_u1_dchi2_disp": 22.74030, "u1_lmu_ltau_best_c9_np": -2.06838},
    {"delta_c9_charm": 0.6, "u1_lmu_ltau_dchi2_disp": 25.31705, "u1_lmu_ltau_dchi2_flat": 26.90821, "uv_lq_s3_dchi2_disp": 23.11348, "uv_lq_u1_dchi2_disp": 23.07565, "u1_lmu_ltau_best_c9_np": -2.15975},
)

LANE2_IPM_BOED_RANKINGS: tuple[dict[str, Any], ...] = (
    {
        "rank": 1,
        "design_id": "belle2_rkstar_q2_angular",
        "display_name": "Belle II R_K* + q^2-binned angular (50 ab^-1, incl. Q_5)",
        "domain": "flavour_lfuv_angular",
        "eig_c9_marginalized_nominal_nats": 1.365684,
        "eig_c9_marginalized_optimized_nats": 2.021649,
        "eig_total_3d_optimized_nats": 2.909852,
        "schur_fisher_gain_c9": 295.6764,
        "d_optimality_logdet_fim": 13.15921,
        "mmd_ipm_np_vs_charm": 0.555569,
        "composite_ipm_boed_score": 2.577217,
        "dominant_channel": "Q_5[1.1,6.0]",
        "dominant_channel_weight_fraction": 0.8567,
    },
    {
        "rank": 2,
        "design_id": "lhcb_upgrade2_bsmumu_p5p",
        "display_name": "LHCb Upgrade II B_s -> mu mu + q^2-binned P5' (300 fb^-1)",
        "domain": "flavour_bsmumu_angular",
        "eig_c9_marginalized_nominal_nats": 1.016755,
        "eig_c9_marginalized_optimized_nats": 1.209975,
        "eig_total_3d_optimized_nats": 3.164526,
        "schur_fisher_gain_c9": 54.0810,
        "d_optimality_logdet_fim": 13.66855,
        "mmd_ipm_np_vs_charm": 0.598749,
        "composite_ipm_boed_score": 1.808725,
        "dominant_channel": "R_K*[1.1,6.0]",
        "dominant_channel_weight_fraction": 0.4909,
    },
    {
        "rank": 3,
        "design_id": "desi_fullshape_cmbs4",
        "display_name": "DESI Full-Shape + CMB-S4 (Delta N_eff + w0-wa)",
        "domain": "cosmology_neff",
        "eig_c9_marginalized_nominal_nats": 0.000350,
        "eig_c9_marginalized_optimized_nats": 0.000350,
        "eig_total_3d_optimized_nats": 0.000376,
        "schur_fisher_gain_c9": 0.0037,
        "d_optimality_logdet_fim": 7.34025,
        "mmd_ipm_np_vs_charm": 0.035034,
        "composite_ipm_boed_score": 0.035384,
        "dominant_channel": "Delta_N_eff_CMBS4",
        "dominant_channel_weight_fraction": 0.5000,
    },
    {
        "rank": 4,
        "design_id": "tabletop_rb87_cs133_alpha_recoil",
        "display_name": "Tabletop Rb-87 / Cs-133 Atom-Interferometry Alpha-Recoil",
        "domain": "tabletop_qed_alpha",
        "eig_c9_marginalized_nominal_nats": 0.000000,
        "eig_c9_marginalized_optimized_nats": 0.000000,
        "eig_total_3d_optimized_nats": 0.000000,
        "schur_fisher_gain_c9": 0.0000,
        "d_optimality_logdet_fim": 7.33950,
        "mmd_ipm_np_vs_charm": 0.012451,
        "composite_ipm_boed_score": 0.012451,
        "dominant_channel": "alpha_inv_1e9_Rb87_Cs133_diff",
        "dominant_channel_weight_fraction": 0.5000,
    },
    {
        "rank": 5,
        "design_id": "muone_g2",
        "display_name": "MUonE (HVP) + Fermilab Final Muon g-2",
        "domain": "muon_g2_hvp",
        "eig_c9_marginalized_nominal_nats": 0.000008,
        "eig_c9_marginalized_optimized_nats": 0.000008,
        "eig_total_3d_optimized_nats": 0.000008,
        "schur_fisher_gain_c9": 0.0001,
        "d_optimality_logdet_fim": 7.33952,
        "mmd_ipm_np_vs_charm": 0.000000,
        "composite_ipm_boed_score": 0.000008,
        "dominant_channel": "Delta_a_mu_1e11",
        "dominant_channel_weight_fraction": 0.5000,
    },
)


def build_lane2_class_c_summary() -> dict[str, Any]:
    """Build the strictly Class-C quarantined summary of the U1 FP64 Wave 2 Phase 2 run."""
    mutants = run_planted_covariance_mutant_suite()
    summary: dict[str, Any] = {
        "schema": "physproof-lane2-w2p2-fp64/v1",
        "epistemic_class": EPISTEMIC_CLASS_C_EMPIRICAL,
        "trust_tier": REQUIRED_CLASS_C_TRUST_TIER,
        "kernel_authority": KERNEL_AUTHORITY_FORGE,
        "compute_pool": "U1",
        "session_name": "exp-w2-fp64-u1",
        "sku": "cpu-highram",
        "fp64_hardware": "x86_64_native_ieee754_float64 (8 vCPU, 51.0 GiB)",
        "gpu_fallback_reason": "colab_a100_h100_http_503_service_unavailable",
        "jax_x64_enabled": True,
        "probe_dtype": "float64",
        "runtime_seconds": 50.757,
        "estimated_cu_burned": 0.00367,
        "sibling_session_untouched": "physproof-gut-pci",
        "hmc_u1_lmu_ltau": {
            "sampler": "blackjax_nuts_fp64",
            "dtype": "float64",
            "n_chains": 4,
            "total_draws": 12000,
            "divergences": 0,
            "max_split_rhat": 1.000635,
            "min_ess": 4533.7,
            "posterior_mean_c9_np": -1.425665,
            "posterior_std_c9_np": 0.435251,
            "posterior_mean_charm": -0.035781,
            "posterior_std_charm": 0.292711,
            "posterior_corr_c9_charm": -0.599905,
        },
        "hmc_uv_lq_s3": {
            "sampler": "blackjax_nuts_fp64",
            "dtype": "float64",
            "n_chains": 4,
            "total_draws": 12000,
            "divergences": 0,
            "max_split_rhat": 1.000439,
            "min_ess": 10440.3,
            "posterior_mean_c9_np": -0.407111,
            "posterior_std_c9_np": 0.094920,
            "posterior_mean_charm": -0.423200,
            "posterior_std_charm": 0.264444,
            "posterior_corr_c9_charm": -0.076109,
        },
        "precision_drift_f64_vs_f32": {
            "corr_inv_res_f64": 4.440892098500626e-16,
            "corr_inv_res_f32": 2.384185791015625e-07,
            "raw_cov_inv_res_f64": 1.6048022669456193e-09,
            "raw_cov_inv_res_f32": 1.6512044668197632,
            "leapfrog_rev_drift_f64": 8.326672684688674e-17,
            "leapfrog_rev_drift_f32": 2.9802322387695312e-08,
            "abs_drift_dchi2_f32_vs_f64": 3.8306342702298934e-06,
            "fp64_advantage_verified": True,
        },
        "charm_loop_profile_sweep": list(LANE2_CHARM_LOOP_PROFILE_SWEEP),
        "ipm_boed_rankings": list(LANE2_IPM_BOED_RANKINGS),
        "optimal_design_xi_star": dict(LANE2_IPM_BOED_RANKINGS[0]),
        "planted_covariance_mutants": mutants,
        "first_unjustified_step": (
            "Off-kernel Class C quadratic WET Taylor expansion + parameterized dispersive "
            "c-cbar charm-loop pole model + projected future experimental noise covariances "
            "(not formally verified in Lean 4 kernel)."
        ),
        "saturation_state": {
            "status": "active",
            "saturated": False,
            "reason": "Wave 2 Phase 2 charm-degeneracy sensitivity & next-experiment IPM-BOED complete; u1_lmu_ltau remains HOLD pending LFUV Q_5/R_K*.",
        },
    }
    assert_zero_pii(json.dumps(summary, sort_keys=True), context="lane2_class_c_summary")
    return summary


def validate_lane2_class_c_payload(payload: dict[str, Any]) -> tuple[bool, list[str]]:
    """Fail-closed validator for Class-C quarantine, FP64 SKU/precision, and IPM-BOED invariants."""
    errs: list[str] = []

    if payload.get("epistemic_class") != EPISTEMIC_CLASS_C_EMPIRICAL:
        errs.append(
            f"class_c_quarantine_violation: expected {EPISTEMIC_CLASS_C_EMPIRICAL!r}, "
            f"got {payload.get('epistemic_class')!r}"
        )
    if payload.get("trust_tier") != REQUIRED_CLASS_C_TRUST_TIER:
        errs.append(
            f"trust_tier_violation: expected {REQUIRED_CLASS_C_TRUST_TIER!r}, "
            f"got {payload.get('trust_tier')!r}"
        )
    if payload.get("kernel_authority") != 0:
        errs.append(f"kernel_authority_violation: must be 0, got {payload.get('kernel_authority')!r}")

    sku = str(payload.get("sku", "")).strip().lower()
    if sku in BANNED_FP64_SKUS or sku not in ALLOWED_FP64_SKUS:
        errs.append(f"fp64_sku_violation: sku={sku!r} not in allowed FP64 SKUs {sorted(ALLOWED_FP64_SKUS)}")
    if payload.get("jax_x64_enabled") is not True or payload.get("probe_dtype") != "float64":
        errs.append("fp64_precision_violation: JAX_ENABLE_X64=1 and float64 probe required")

    fus = str(payload.get("first_unjustified_step", "")).strip()
    if not fus or fus.lower() in {"none", "n/a", "null", "tbd"}:
        errs.append("missing_first_unjustified_step: Class-C payload must state weakest off-kernel assumption")

    hmc = payload.get("hmc_u1_lmu_ltau", {})
    if isinstance(hmc, dict):
        if float(hmc.get("max_split_rhat", 99.0)) >= 1.05:
            errs.append(f"hmc_rhat_not_converged: max_split_rhat={hmc.get('max_split_rhat')}")
        if float(hmc.get("min_ess", 0.0)) < 400.0:
            errs.append(f"hmc_ess_too_low: min_ess={hmc.get('min_ess')}")
    else:
        errs.append("missing_hmc_u1_lmu_ltau")

    mutants = payload.get("planted_covariance_mutants", {})
    if not isinstance(mutants, dict) or not mutants.get("all_mutants_killed"):
        errs.append("planted_covariance_mutants_not_killed")

    rankings = payload.get("ipm_boed_rankings", [])
    if not isinstance(rankings, list) or len(rankings) < 5:
        errs.append("ipm_boed_rankings_incomplete: expected all 5 next-gen experimental designs")
    else:
        scores: list[float] = []
        for idx, row in enumerate(rankings, start=1):
            if row.get("rank") != idx:
                errs.append(f"ipm_boed_rank_sequence_error: expected rank {idx}, got {row.get('rank')}")
            sc = float(row.get("composite_ipm_boed_score", -1.0))
            eig = float(row.get("eig_c9_marginalized_optimized_nats", -1.0))
            mmd = float(row.get("mmd_ipm_np_vs_charm", -1.0))
            if not (math.isfinite(sc) and math.isfinite(eig) and math.isfinite(mmd)):
                errs.append(f"ipm_boed_non_finite_metric at rank {idx}")
            if sc < 0.0 or eig < 0.0 or mmd < 0.0:
                errs.append(f"ipm_boed_negative_metric at rank {idx}")
            if abs((eig + mmd) - sc) > 1e-4:
                errs.append(f"ipm_boed_composite_mismatch at rank {idx}: {eig}+{mmd} != {sc}")
            scores.append(sc)
        if any(scores[i] < scores[i + 1] for i in range(len(scores) - 1)):
            errs.append("ipm_boed_not_sorted_descending")
        top_id = rankings[0].get("design_id")
        if top_id != "belle2_rkstar_q2_angular":
            errs.append(f"ipm_boed_top_design_unexpected: got {top_id!r}, expected LFUV Belle II xi*")
        # Both flavour LFUV/angular designs must strictly dominate orthogonal non-flavour probes
        flavour_min = min(
            float(r["composite_ipm_boed_score"])
            for r in rankings
            if r.get("design_id") in ("belle2_rkstar_q2_angular", "lhcb_upgrade2_bsmumu_p5p")
        )
        non_flavour_max = max(
            float(r["composite_ipm_boed_score"])
            for r in rankings
            if r.get("design_id") not in ("belle2_rkstar_q2_angular", "lhcb_upgrade2_bsmumu_p5p")
        )
        if flavour_min <= non_flavour_max:
            errs.append(
                f"ipm_boed_physical_hierarchy_violation: flavour_min={flavour_min} <= non_flavour_max={non_flavour_max}"
            )

    pii = find_pii_or_local_paths(json.dumps(payload, sort_keys=True))
    if pii:
        errs.append(f"zero_pii_violation: {pii}")
    return len(errs) == 0, errs


# ---------------------------------------------------------------------------
# Part 3: Pure-Init E4 Raw-Data Cert #1 — LandauerRawTrajectoryCert
# ---------------------------------------------------------------------------
# Exact certified rational bracket for ln(2) scaled by 10^6:
#   693147 / 10^6 < ln(2) < 693148 / 10^6
LN2_LO_1E6: int = 693_147
LN2_HI_1E6: int = 693_148


def verify_ln2_rational_bracket() -> dict[str, Any]:
    """Prove 693147/10^6 < ln(2) < 693148/10^6 in exact Fraction arithmetic.

    Uses the monotone positive series ln(2) = 2 * sum_{k=0}^{inf} 1 / ((2k+1) * 3^(2k+1))
    with exact geometric tail upper bound R_N < (2 / ((2N+3) * 3^(2N+3))) * (9/8).
    """
    n_terms = 8  # k = 0..7
    partial = Fraction(0)
    for k in range(n_terms):
        partial += Fraction(2, (2 * k + 1) * (3 ** (2 * k + 1)))
    # Geometric remainder bound for all k >= n_terms
    first_omitted = Fraction(2, (2 * n_terms + 1) * (3 ** (2 * n_terms + 1)))
    tail_upper = first_omitted * Fraction(9, 8)
    lo_exact = partial
    hi_exact = partial + tail_upper

    cert_lo = Fraction(LN2_LO_1E6, 1_000_000)
    cert_hi = Fraction(LN2_HI_1E6, 1_000_000)
    bracket_ok = cert_lo < lo_exact and hi_exact < cert_hi
    if not bracket_ok:
        raise ValueError("ln2_rational_bracket_failed")
    return {
        "n_series_terms": n_terms,
        "ln2_lo_1e6": LN2_LO_1E6,
        "ln2_hi_1e6": LN2_HI_1E6,
        "exact_series_lower_float": round(float(lo_exact), 12),
        "exact_series_upper_float": round(float(hi_exact), 12),
        "bracket_verified": True,
    }


@dataclass(frozen=True)
class LandauerTrajectorySpec:
    """Published erasure work trajectory measurement scaled by 10^6 in k_B T units."""

    label: str
    citation: str
    doi: str
    w_mean_1e6: int
    sigma_1e6: int
    n_trajectories: int
    is_finite_time: bool


# Published peer-reviewed scalar measurements (zero raw archives):
#   - Berut et al., Nature 483, 187-189 (2012), doi:10.1038/nature10872
#   - Jun, Gavrilov & Bechhoefer, PRL 113, 190601 (2014), doi:10.1103/PhysRevLett.113.190601
LANDAUER_PUBLISHED_TRAJECTORIES: tuple[LandauerTrajectorySpec, ...] = (
    LandauerTrajectorySpec(
        label="Berut2012_Nature483_Asymptotic",
        citation="Berut et al., Nature 483, 187-189 (2012)",
        doi="10.1038/nature10872",
        w_mean_1e6=710_000,   # 0.71 +/- 0.05 k_B T (~1.024 +/- 0.072 k_B T ln 2)
        sigma_1e6=50_000,
        n_trajectories=600,
        is_finite_time=False,
    ),
    LandauerTrajectorySpec(
        label="Berut2012_Nature483_Tau5s",
        citation="Berut et al., Nature 483, 187-189 (2012), Fig. 3b",
        doi="10.1038/nature10872",
        w_mean_1e6=1_050_000,  # 1.05 +/- 0.07 k_B T (finite-time tau = 5 s)
        sigma_1e6=70_000,
        n_trajectories=600,
        is_finite_time=True,
    ),
    LandauerTrajectorySpec(
        label="Jun2014_PRL113_TableI_Asymptotic",
        citation="Jun, Gavrilov & Bechhoefer, PRL 113, 190601 (2014), Table I",
        doi="10.1103/PhysRevLett.113.190601",
        w_mean_1e6=710_000,   # 0.71 +/- 0.03 k_B T (~1.024 +/- 0.043 k_B T ln 2)
        sigma_1e6=30_000,
        n_trajectories=1000,
        is_finite_time=False,
    ),
    LandauerTrajectorySpec(
        label="Jun2014_PRL113_Finite4Tau0",
        citation="Jun, Gavrilov & Bechhoefer, PRL 113, 190601 (2014), finite duration",
        doi="10.1103/PhysRevLett.113.190601",
        w_mean_1e6=860_000,   # 0.86 +/- 0.03 k_B T
        sigma_1e6=30_000,
        n_trajectories=1000,
        is_finite_time=True,
    ),
)

LANDAUER_MUTANT_CONTROLS: tuple[LandauerTrajectorySpec, ...] = (
    LandauerTrajectorySpec(
        label="Mutant_SubLandauer_Asymptotic",
        citation="Planted negative control (> 5 sigma sub-Landauer violation)",
        doi="control:sub-landauer-asymptotic",
        w_mean_1e6=520_000,   # 0.52 +/- 0.03 k_B T -> W + 5*sigma = 0.67 < ln(2)
        sigma_1e6=30_000,
        n_trajectories=1000,
        is_finite_time=False,
    ),
    LandauerTrajectorySpec(
        label="Mutant_SubLandauer_FiniteTime_3SigmaFail",
        citation="Planted negative control (finite-time 3-sigma lower bound fails Landauer)",
        doi="control:sub-landauer-finite",
        w_mean_1e6=700_000,   # 0.70 - 3*0.03 = 0.61 < ln(2)
        sigma_1e6=30_000,
        n_trajectories=1000,
        is_finite_time=True,
    ),
)


def check_landauer_trajectory(t: LandauerTrajectorySpec) -> bool:
    """Bit-exact integer mirror of `LandauerRawTrajectoryCert.checkLandauerTrajectory`."""
    if t.sigma_1e6 <= 0 or t.n_trajectories < 100:
        return False
    if t.w_mean_1e6 < LN2_HI_1E6:
        return False
    if t.is_finite_time:
        return (t.w_mean_1e6 - 3 * t.sigma_1e6) >= LN2_HI_1E6
    return (t.w_mean_1e6 - t.sigma_1e6) * 100 >= 95 * LN2_HI_1E6 and (
        t.w_mean_1e6 + t.sigma_1e6 >= LN2_HI_1E6
    )


def is_sub_landauer_violation(t: LandauerTrajectorySpec, n_sigma: int = 3) -> bool:
    """Bit-exact integer detector for >= n_sigma violation strictly below ln(2)_lo."""
    return t.sigma_1e6 > 0 and n_sigma > 0 and (t.w_mean_1e6 + n_sigma * t.sigma_1e6 < LN2_LO_1E6)


def render_landauer_raw_trajectory_cert_lean(
    trajectories: Sequence[LandauerTrajectorySpec] = LANDAUER_PUBLISHED_TRAJECTORIES,
    mutants: Sequence[LandauerTrajectorySpec] = LANDAUER_MUTANT_CONTROLS,
) -> str:
    """Render standalone zero-Mathlib `import Init` Lean 4 `LandauerRawTrajectoryCert`."""
    if len(trajectories) < 2 or len(mutants) < 2:
        raise ValueError("Landauer E4 cert requires >= 2 published trajectories and >= 2 mutants")
    for t in trajectories:
        if not check_landauer_trajectory(t):
            raise ValueError(f"Refusing to emit Landauer E4 cert: trajectory {t.label!r} failed check")
    for m in mutants:
        if check_landauer_trajectory(m):
            raise ValueError(f"Refusing to emit Landauer E4 cert: mutant {m.label!r} unexpectedly passed")

    def _lean_bool(b: bool) -> str:
        return "true" if b else "false"

    def _lean_def(name: str, spec: LandauerTrajectorySpec) -> str:
        return (
            f"def {name} : LandauerTrajectory where\n"
            f'  label := "{spec.label}"\n'
            f"  wMean1e6 := {spec.w_mean_1e6}\n"
            f"  sigma1e6 := {spec.sigma_1e6}\n"
            f"  nTrajectories := {spec.n_trajectories}\n"
            f"  isFiniteTime := {_lean_bool(spec.is_finite_time)}\n"
        )

    pub_names = [f"pubTraj{i}" for i in range(1, len(trajectories) + 1)]
    mut_names = [f"mutantTraj{i}" for i in range(1, len(mutants) + 1)]
    pub_defs = "\n".join(_lean_def(nm, sp) for nm, sp in zip(pub_names, trajectories))
    mut_defs = "\n".join(_lean_def(nm, sp) for nm, sp in zip(mut_names, mutants))

    src = (
        "import Init\n"
        "\n"
        "/-! Pure-Init E4 Certificate: Landauer Raw Trajectory Work Lower Bounds\n"
        "    (Berut et al. Nature 2012; Jun, Gavrilov & Bechhoefer PRL 2014).\n"
        f"    Epistemic Class: {EPISTEMIC_CLASS_A_CANDIDATE_E4} (pure Init, decide-only, zero axioms). -/\n"
        "\n"
        "namespace PhysProof.Empirical.LandauerRawTrajectoryCert\n"
        "\n"
        f"def ln2Lo1e6 : Int := {LN2_LO_1E6}\n"
        f"def ln2Hi1e6 : Int := {LN2_HI_1E6}\n"
        "\n"
        "structure LandauerTrajectory where\n"
        "  label : String\n"
        "  wMean1e6 : Int\n"
        "  sigma1e6 : Int\n"
        "  nTrajectories : Nat\n"
        "  isFiniteTime : Bool\n"
        "  deriving Repr, DecidableEq\n"
        "\n"
        "def checkLandauerTrajectory (t : LandauerTrajectory) : Bool :=\n"
        "  t.sigma1e6 > 0 &&\n"
        "  t.nTrajectories >= 100 &&\n"
        "  t.wMean1e6 >= ln2Hi1e6 &&\n"
        "  (if t.isFiniteTime then\n"
        "    t.wMean1e6 - 3 * t.sigma1e6 >= ln2Hi1e6\n"
        "  else\n"
        "    (t.wMean1e6 - t.sigma1e6) * 100 >= 95 * ln2Hi1e6 &&\n"
        "    t.wMean1e6 + t.sigma1e6 >= ln2Hi1e6)\n"
        "\n"
        "def isSubLandauerViolation (t : LandauerTrajectory) (nSigma : Int) : Bool :=\n"
        "  t.sigma1e6 > 0 && nSigma > 0 && (t.wMean1e6 + nSigma * t.sigma1e6 < ln2Lo1e6)\n"
        "\n"
        f"{pub_defs}\n"
        f"{mut_defs}\n"
        f"def allPublishedTrajectories : List LandauerTrajectory := [{', '.join(pub_names)}]\n"
        f"def allMutantControls : List LandauerTrajectory := [{', '.join(mut_names)}]\n"
        "\n"
        "theorem all_published_landauer_ok :\n"
        "    allPublishedTrajectories.all checkLandauerTrajectory = true := by\n"
        "  decide\n"
        "\n"
        "theorem all_sub_landauer_mutants_rejected :\n"
        "    allMutantControls.all (fun m => !checkLandauerTrajectory m) = true := by\n"
        "  decide\n"
        "\n"
        "theorem mutant1_sub_landauer_gt_5sigma :\n"
        "    isSubLandauerViolation mutantTraj1 5 = true := by\n"
        "  decide\n"
        "\n"
        "theorem landauer_cert_bundle_ok :\n"
        "    allPublishedTrajectories.all checkLandauerTrajectory = true ∧\n"
        "    allMutantControls.all (fun m => !checkLandauerTrajectory m) = true := by\n"
        "  decide\n"
        "\n"
        "end PhysProof.Empirical.LandauerRawTrajectoryCert\n"
    )
    assert_zero_pii(src, context="LandauerRawTrajectoryCert.lean")
    return src


def build_landauer_e4_certificate_bundle() -> dict[str, Any]:
    """Verify Landauer raw-trajectory bounds in exact rational/integer math & emit pure-Init Lean 4."""
    ln2_check = verify_ln2_rational_bracket()
    pub_checks = [
        {
            "label": t.label,
            "doi": t.doi,
            "w_mean_kbt": round(t.w_mean_1e6 / 1_000_000.0, 6),
            "sigma_kbt": round(t.sigma_1e6 / 1_000_000.0, 6),
            "w_over_ln2_lower_bound": round(float(Fraction(t.w_mean_1e6, LN2_HI_1E6)), 6),
            "conservative_lo_kbt": round((t.w_mean_1e6 - (3 if t.is_finite_time else 1) * t.sigma_1e6) / 1_000_000.0, 6),
            "passed": check_landauer_trajectory(t),
        }
        for t in LANDAUER_PUBLISHED_TRAJECTORIES
    ]
    mut_checks = [
        {
            "label": m.label,
            "w_mean_kbt": round(m.w_mean_1e6 / 1_000_000.0, 6),
            "sigma_kbt": round(m.sigma_1e6 / 1_000_000.0, 6),
            "rejected": not check_landauer_trajectory(m),
            "sub_landauer_5sigma": is_sub_landauer_violation(m, 5),
        }
        for m in LANDAUER_MUTANT_CONTROLS
    ]

    # Exact rational inverse-variance weighted asymptotic mean of Berut 2012 + Jun 2014
    asym = [t for t in LANDAUER_PUBLISHED_TRAJECTORIES if not t.is_finite_time]
    w_sum = sum(Fraction(1, t.sigma_1e6 * t.sigma_1e6) for t in asym)
    mean_exact = sum(Fraction(t.w_mean_1e6, t.sigma_1e6 * t.sigma_1e6) for t in asym) / w_sum
    var_exact = Fraction(1, 1) / w_sum
    lean_src = render_landauer_raw_trajectory_cert_lean()
    return {
        "cert_id": "LandauerRawTrajectoryCert",
        "epistemic_class": EPISTEMIC_CLASS_A_CANDIDATE_E4,
        "kernel_authority": KERNEL_AUTHORITY_FORGE,
        "requires_independent_lean_kernel_check": True,
        "zero_mathlib_pure_init": True,
        "ln2_bracket": ln2_check,
        "published_trajectories": pub_checks,
        "all_published_passed": all(c["passed"] for c in pub_checks),
        "mutant_controls": mut_checks,
        "all_mutants_rejected": all(c["rejected"] for c in mut_checks),
        "combined_asymptotic_mean_rat": [mean_exact.numerator, mean_exact.denominator],
        "combined_asymptotic_mean_kbt": round(float(mean_exact) / 1_000_000.0, 6),
        "combined_asymptotic_sigma_kbt": round(math.sqrt(float(var_exact)) / 1_000_000.0, 6),
        "lean_source": lean_src,
        "lean_source_sha256": hashlib.sha256(lean_src.encode("utf-8")).hexdigest(),
    }



# ---------------------------------------------------------------------------
# Part 4: Pure-Init E4 Raw-Data Cert #2 — AlphaRecoilTabletopCert
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AlphaInvMeasurementSpec:
    """Inverse fine-structure constant alpha^-1 measurement scaled by 10^9 (exact integer)."""

    label: str
    citation: str
    doi: str
    val_1e9: int
    sigma_1e9: int


ALPHA_RB87_MOREL_2020 = AlphaInvMeasurementSpec(
    label="Rb87_Morel2020_Nature588",
    citation="Morel et al., Nature 588, 61-65 (2020)",
    doi="10.1038/s41586-020-2964-7",
    val_1e9=137_035_999_206,
    sigma_1e9=11,
)

ALPHA_CS133_PARKER_2018 = AlphaInvMeasurementSpec(
    label="Cs133_Parker2018_Science360",
    citation="Parker et al., Science 360, 191-195 (2018)",
    doi="10.1126/science.aap7706",
    val_1e9=137_035_999_046,
    sigma_1e9=27,
)

ALPHA_AE_FAN_2023_QED = AlphaInvMeasurementSpec(
    label="Ae_Fan2023_PRL130_QED",
    citation="Fan, Myers, Sukra & Gabrielse, PRL 130, 071801 (2023)",
    doi="10.1103/PhysRevLett.130.071801",
    val_1e9=137_035_999_166,
    sigma_1e9=15,
)

ALPHA_CODATA_2022_WORLD = AlphaInvMeasurementSpec(
    label="CODATA2022_RMP97",
    citation="Mohr, Newell, Taylor & Tiesinga (CODATA 2022), RMP 97, 025002 (2025)",
    doi="10.1103/RevModPhys.97.025002",
    val_1e9=137_035_999_177,
    sigma_1e9=21,
)

ALPHA_MUTANT_ZERO_TENSION_RB87 = AlphaInvMeasurementSpec(
    label="Mutant_ZeroTension_Rb87",
    citation="Planted zero-tension negative control",
    doi="control:zero-tension-rb87",
    val_1e9=137_035_999_166,
    sigma_1e9=11,
)

ALPHA_MUTANT_ZERO_TENSION_CS133 = AlphaInvMeasurementSpec(
    label="Mutant_ZeroTension_Cs133",
    citation="Planted zero-tension negative control",
    doi="control:zero-tension-cs133",
    val_1e9=137_035_999_166,
    sigma_1e9=27,
)


def exceeds_tension_tenth_sigma(
    a: AlphaInvMeasurementSpec,
    b: AlphaInvMeasurementSpec,
    tenth_sigma: int,
) -> bool:
    """Exact division-free integer cross-multiplication for |v1-v2|/sqrt(s1^2+s2^2) > tenth_sigma/10."""
    if a.sigma_1e9 <= 0 or b.sigma_1e9 <= 0 or tenth_sigma <= 0:
        return False
    diff = a.val_1e9 - b.val_1e9
    return 100 * diff * diff > (tenth_sigma * tenth_sigma) * (
        a.sigma_1e9 * a.sigma_1e9 + b.sigma_1e9 * b.sigma_1e9
    )


def consistent_within_n_sigma(
    a: AlphaInvMeasurementSpec,
    b: AlphaInvMeasurementSpec,
    n_sigma: int,
) -> bool:
    """Exact division-free integer check for |v1-v2|^2 <= n_sigma^2 * (s1^2 + s2^2)."""
    if a.sigma_1e9 <= 0 or b.sigma_1e9 <= 0 or n_sigma <= 0:
        return False
    diff = a.val_1e9 - b.val_1e9
    return diff * diff <= (n_sigma * n_sigma) * (
        a.sigma_1e9 * a.sigma_1e9 + b.sigma_1e9 * b.sigma_1e9
    )


def exact_pairwise_tension_sq_fraction(
    a: AlphaInvMeasurementSpec,
    b: AlphaInvMeasurementSpec,
) -> Fraction:
    """Exact rational z^2 = (v1 - v2)^2 / (s1^2 + s2^2)."""
    if a.sigma_1e9 <= 0 or b.sigma_1e9 <= 0:
        raise ValueError("alpha_invalid_sigma: uncertainty must be > 0")
    diff = a.val_1e9 - b.val_1e9
    return Fraction(diff * diff, a.sigma_1e9 * a.sigma_1e9 + b.sigma_1e9 * b.sigma_1e9)


def exact_three_way_chi2_fraction(
    a: AlphaInvMeasurementSpec,
    b: AlphaInvMeasurementSpec,
    c: AlphaInvMeasurementSpec,
) -> Fraction:
    """Exact rational global chi^2 for 3 independent measurements (2 dof)."""
    s1sq = a.sigma_1e9 * a.sigma_1e9
    s2sq = b.sigma_1e9 * b.sigma_1e9
    s3sq = c.sigma_1e9 * c.sigma_1e9
    if s1sq <= 0 or s2sq <= 0 or s3sq <= 0:
        raise ValueError("alpha_invalid_sigma: all uncertainties must be > 0")
    d12 = a.val_1e9 - b.val_1e9
    d13 = a.val_1e9 - c.val_1e9
    d23 = b.val_1e9 - c.val_1e9
    num = s3sq * d12 * d12 + s2sq * d13 * d13 + s1sq * d23 * d23
    den = s2sq * s3sq + s1sq * s3sq + s1sq * s2sq
    return Fraction(num, den)


def global_three_way_chi2_exceeds(
    a: AlphaInvMeasurementSpec,
    b: AlphaInvMeasurementSpec,
    c: AlphaInvMeasurementSpec,
    chi2_min: int,
) -> bool:
    """Bit-exact integer cross-multiplication mirror of Lean `globalThreeWayChi2Exceeds`."""
    if a.sigma_1e9 <= 0 or b.sigma_1e9 <= 0 or c.sigma_1e9 <= 0:
        return False
    chi2 = exact_three_way_chi2_fraction(a, b, c)
    return chi2 > Fraction(chi2_min, 1)


def check_four_way_alpha_tension(
    rb: AlphaInvMeasurementSpec,
    cs: AlphaInvMeasurementSpec,
    ae: AlphaInvMeasurementSpec,
    codata: AlphaInvMeasurementSpec,
) -> bool:
    """Bit-exact mirror of `AlphaRecoilTabletopCert.checkFourWayAlphaTension`."""
    return (
        exceeds_tension_tenth_sigma(rb, cs, 54)      # Rb-87 vs Cs-133 > 5.4 sigma (5.488 sigma)
        and exceeds_tension_tenth_sigma(cs, ae, 38)  # Cs-133 vs Fan 2023 > 3.8 sigma (3.885 sigma)
        and exceeds_tension_tenth_sigma(rb, ae, 21)  # Rb-87 vs Fan 2023 > 2.1 sigma (2.150 sigma)
        and cs.val_1e9 < ae.val_1e9 < rb.val_1e9
        and consistent_within_n_sigma(ae, codata, 1)
        and global_three_way_chi2_exceeds(rb, cs, ae, 31)
    )


def render_alpha_recoil_tabletop_cert_lean(
    rb: AlphaInvMeasurementSpec = ALPHA_RB87_MOREL_2020,
    cs: AlphaInvMeasurementSpec = ALPHA_CS133_PARKER_2018,
    ae: AlphaInvMeasurementSpec = ALPHA_AE_FAN_2023_QED,
    codata: AlphaInvMeasurementSpec = ALPHA_CODATA_2022_WORLD,
    mutant_rb: AlphaInvMeasurementSpec = ALPHA_MUTANT_ZERO_TENSION_RB87,
    mutant_cs: AlphaInvMeasurementSpec = ALPHA_MUTANT_ZERO_TENSION_CS133,
) -> str:
    """Render standalone zero-Mathlib `import Init` Lean 4 `AlphaRecoilTabletopCert`."""
    if not check_four_way_alpha_tension(rb, cs, ae, codata):
        raise ValueError("Refusing to emit AlphaRecoil E4 cert: real 4-way tension check failed")
    if check_four_way_alpha_tension(mutant_rb, mutant_cs, ae, codata):
        raise ValueError("Refusing to emit AlphaRecoil E4 cert: zero-tension mutant unexpectedly passed")

    def _mdef(name: str, m: AlphaInvMeasurementSpec) -> str:
        return (
            f"def {name} : AlphaInvMeasurement where\n"
            f'  label := "{m.label}"\n'
            f"  val1e9 := {m.val_1e9}\n"
            f"  sigma1e9 := {m.sigma_1e9}\n"
        )

    src = (
        "import Init\n"
        "\n"
        "/-! Pure-Init E4 Certificate: 4-Way Tabletop Alpha-Recoil Fine-Structure Tension\n"
        "    (Morel Rb-87 Nature 2020; Parker Cs-133 Science 2018; Fan a_e QED PRL 2023; CODATA 2022).\n"
        f"    Epistemic Class: {EPISTEMIC_CLASS_A_CANDIDATE_E4} (pure Init, decide-only, zero axioms). -/\n"
        "\n"
        "namespace PhysProof.Empirical.AlphaRecoilTabletopCert\n"
        "\n"
        "structure AlphaInvMeasurement where\n"
        "  label : String\n"
        "  val1e9 : Int\n"
        "  sigma1e9 : Int\n"
        "  deriving Repr, DecidableEq\n"
        "\n"
        "def exceedsTensionTenthSigma (a b : AlphaInvMeasurement) (tenthSigma : Int) : Bool :=\n"
        "  a.sigma1e9 > 0 &&\n"
        "  b.sigma1e9 > 0 &&\n"
        "  tenthSigma > 0 &&\n"
        "  100 * (a.val1e9 - b.val1e9) * (a.val1e9 - b.val1e9) >\n"
        "    tenthSigma * tenthSigma * (a.sigma1e9 * a.sigma1e9 + b.sigma1e9 * b.sigma1e9)\n"
        "\n"
        "def consistentWithinNSigma (a b : AlphaInvMeasurement) (nSigma : Int) : Bool :=\n"
        "  a.sigma1e9 > 0 &&\n"
        "  b.sigma1e9 > 0 &&\n"
        "  nSigma > 0 &&\n"
        "  (a.val1e9 - b.val1e9) * (a.val1e9 - b.val1e9) <=\n"
        "    nSigma * nSigma * (a.sigma1e9 * a.sigma1e9 + b.sigma1e9 * b.sigma1e9)\n"
        "\n"
        "def globalThreeWayChi2Exceeds (a b c : AlphaInvMeasurement) (chi2Min : Int) : Bool :=\n"
        "  let s1sq := a.sigma1e9 * a.sigma1e9\n"
        "  let s2sq := b.sigma1e9 * b.sigma1e9\n"
        "  let s3sq := c.sigma1e9 * c.sigma1e9\n"
        "  let d12 := a.val1e9 - b.val1e9\n"
        "  let d13 := a.val1e9 - c.val1e9\n"
        "  let d23 := b.val1e9 - c.val1e9\n"
        "  let num := s3sq * d12 * d12 + s2sq * d13 * d13 + s1sq * d23 * d23\n"
        "  let den := s2sq * s3sq + s1sq * s3sq + s1sq * s2sq\n"
        "  a.sigma1e9 > 0 && b.sigma1e9 > 0 && c.sigma1e9 > 0 && den > 0 && num > chi2Min * den\n"
        "\n"
        f"{_mdef('rb87Morel2020', rb)}\n"
        f"{_mdef('cs133Parker2018', cs)}\n"
        f"{_mdef('aeFan2023Qed', ae)}\n"
        f"{_mdef('codata2022World', codata)}\n"
        f"{_mdef('mutantZeroTensionRb87', mutant_rb)}\n"
        f"{_mdef('mutantZeroTensionCs133', mutant_cs)}\n"
        "def checkFourWayAlphaTension\n"
        "    (rb cs ae codata : AlphaInvMeasurement) : Bool :=\n"
        "  exceedsTensionTenthSigma rb cs 54 &&\n"
        "  exceedsTensionTenthSigma cs ae 38 &&\n"
        "  exceedsTensionTenthSigma rb ae 21 &&\n"
        "  cs.val1e9 < ae.val1e9 && ae.val1e9 < rb.val1e9 &&\n"
        "  consistentWithinNSigma ae codata 1 &&\n"
        "  globalThreeWayChi2Exceeds rb cs ae 31\n"
        "\n"
        "theorem rb87_vs_cs133_gt_5p4_sigma :\n"
        "    exceedsTensionTenthSigma rb87Morel2020 cs133Parker2018 54 = true := by\n"
        "  decide\n"
        "\n"
        "theorem cs133_vs_fan2023_gt_3p8_sigma :\n"
        "    exceedsTensionTenthSigma cs133Parker2018 aeFan2023Qed 38 = true := by\n"
        "  decide\n"
        "\n"
        "theorem rb87_vs_fan2023_gt_2p1_sigma :\n"
        "    exceedsTensionTenthSigma rb87Morel2020 aeFan2023Qed 21 = true := by\n"
        "  decide\n"
        "\n"
        "theorem global_3way_chi2_gt_31 :\n"
        "    globalThreeWayChi2Exceeds rb87Morel2020 cs133Parker2018 aeFan2023Qed 31 = true := by\n"
        "  decide\n"
        "\n"
        "theorem four_way_alpha_tension_ok :\n"
        "    checkFourWayAlphaTension rb87Morel2020 cs133Parker2018 aeFan2023Qed codata2022World = true := by\n"
        "  decide\n"
        "\n"
        "theorem mutant_zero_tension_rejected :\n"
        "    checkFourWayAlphaTension mutantZeroTensionRb87 mutantZeroTensionCs133 aeFan2023Qed codata2022World = false := by\n"
        "  decide\n"
        "\n"
        "theorem alpha_recoil_cert_bundle_ok :\n"
        "    checkFourWayAlphaTension rb87Morel2020 cs133Parker2018 aeFan2023Qed codata2022World = true ∧\n"
        "    checkFourWayAlphaTension mutantZeroTensionRb87 mutantZeroTensionCs133 aeFan2023Qed codata2022World = false := by\n"
        "  decide\n"
        "\n"
        "end PhysProof.Empirical.AlphaRecoilTabletopCert\n"
    )
    assert_zero_pii(src, context="AlphaRecoilTabletopCert.lean")
    return src


def build_alpha_recoil_e4_certificate_bundle() -> dict[str, Any]:
    """Verify the 4-way fine-structure constant tension in exact rational/integer math & emit Lean 4."""
    z2_rb_cs = exact_pairwise_tension_sq_fraction(ALPHA_RB87_MOREL_2020, ALPHA_CS133_PARKER_2018)
    z2_cs_ae = exact_pairwise_tension_sq_fraction(ALPHA_CS133_PARKER_2018, ALPHA_AE_FAN_2023_QED)
    z2_rb_ae = exact_pairwise_tension_sq_fraction(ALPHA_RB87_MOREL_2020, ALPHA_AE_FAN_2023_QED)
    z2_ae_cd = exact_pairwise_tension_sq_fraction(ALPHA_AE_FAN_2023_QED, ALPHA_CODATA_2022_WORLD)
    chi2_3way = exact_three_way_chi2_fraction(
        ALPHA_RB87_MOREL_2020,
        ALPHA_CS133_PARKER_2018,
        ALPHA_AE_FAN_2023_QED,
    )
    four_way_ok = check_four_way_alpha_tension(
        ALPHA_RB87_MOREL_2020,
        ALPHA_CS133_PARKER_2018,
        ALPHA_AE_FAN_2023_QED,
        ALPHA_CODATA_2022_WORLD,
    )
    mutant_rejected = not check_four_way_alpha_tension(
        ALPHA_MUTANT_ZERO_TENSION_RB87,
        ALPHA_MUTANT_ZERO_TENSION_CS133,
        ALPHA_AE_FAN_2023_QED,
        ALPHA_CODATA_2022_WORLD,
    )
    lean_src = render_alpha_recoil_tabletop_cert_lean()
    return {
        "cert_id": "AlphaRecoilTabletopCert",
        "epistemic_class": EPISTEMIC_CLASS_A_CANDIDATE_E4,
        "kernel_authority": KERNEL_AUTHORITY_FORGE,
        "requires_independent_lean_kernel_check": True,
        "zero_mathlib_pure_init": True,
        "four_way_tension_passed": four_way_ok,
        "zero_tension_mutant_rejected": mutant_rejected,
        "rb87_vs_cs133_z2_rat": [z2_rb_cs.numerator, z2_rb_cs.denominator],
        "rb87_vs_cs133_sigma": round(math.sqrt(float(z2_rb_cs)), 5),
        "cs133_vs_fan2023_z2_rat": [z2_cs_ae.numerator, z2_cs_ae.denominator],
        "cs133_vs_fan2023_sigma": round(math.sqrt(float(z2_cs_ae)), 5),
        "rb87_vs_fan2023_z2_rat": [z2_rb_ae.numerator, z2_rb_ae.denominator],
        "rb87_vs_fan2023_sigma": round(math.sqrt(float(z2_rb_ae)), 5),
        "fan2023_vs_codata2022_sigma": round(math.sqrt(float(z2_ae_cd)), 5),
        "global_3way_chi2_rat": [chi2_3way.numerator, chi2_3way.denominator],
        "global_3way_chi2_float": round(float(chi2_3way), 6),
        "birge_ratio_2dof": round(math.sqrt(float(chi2_3way) / 2.0), 5),
        "lean_source": lean_src,
        "lean_source_sha256": hashlib.sha256(lean_src.encode("utf-8")).hexdigest(),
    }


# ---------------------------------------------------------------------------
# Part 5 (Wave 1C PR-1C.2): Clean-Room CC0-1.0 ArbBall & Empirical Bernstein OED
# Zero neural surrogates in E4, zero floats in kernel-checkable lower bounds,
# zero bytes of copyleft external libraries.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ArbBallExact:
    """Clean-room exact dyadic midpoint-radius ball [mid - rad, mid + rad] * 2^exp.

    Mirrors `PhysProof.Validation.RawData.ArbBall` bit-for-bit (`0` floats, `0 B` copyleft).
    """

    mid: int
    rad: int
    exp: int

    def __post_init__(self) -> None:
        if self.rad < 0:
            raise ValueError(f"ArbBallExact radius must be non-negative, got {self.rad}")

    @property
    def lo_scaled(self) -> int:
        return self.mid - self.rad

    @property
    def hi_scaled(self) -> int:
        return self.mid + self.rad

    def strictly_positive(self) -> bool:
        return self.lo_scaled > 0

    def to_fraction_bounds(self) -> tuple[Fraction, Fraction]:
        if self.exp >= 0:
            scale = Fraction(1 << self.exp, 1)
        else:
            scale = Fraction(1, 1 << (-self.exp))
        return (Fraction(self.lo_scaled) * scale, Fraction(self.hi_scaled) * scale)

    def add_same_exp(self, other: "ArbBallExact") -> "ArbBallExact":
        if self.exp != other.exp:
            raise ValueError(f"Exponent mismatch: {self.exp} != {other.exp}")
        return ArbBallExact(self.mid + other.mid, self.rad + other.rad, self.exp)

    def sub_same_exp(self, other: "ArbBallExact") -> "ArbBallExact":
        if self.exp != other.exp:
            raise ValueError(f"Exponent mismatch: {self.exp} != {other.exp}")
        return ArbBallExact(self.mid - other.mid, self.rad + other.rad, self.exp)

    def mul(self, other: "ArbBallExact") -> "ArbBallExact":
        rad_term = abs(self.mid) * other.rad + abs(other.mid) * self.rad + self.rad * other.rad
        return ArbBallExact(self.mid * other.mid, rad_term, self.exp + other.exp)

    def to_edag_dict(self) -> dict[str, int]:
        return {"mid": self.mid, "rad": self.rad, "exp": self.exp}


def empirical_bernstein_dyadic_lb(
    samples_scaled: Sequence[int],
    *,
    scale_exp: int = -20,
    range_b_scaled: int = 1 << 20,
    log_inv_delta_scaled: int = 6 * (1 << 20),
) -> ArbBallExact:
    """Exact integer Empirical Bernstein lower confidence ball over bounded dyadic samples.

    For bounded observations X_i in [0, B] scaled by 2^(-scale_exp), computes exact
    integer mean and empirical variance, then outward-rounds the Empirical Bernstein
    half-width sqrt(2 * V_n * ln(3/delta) / n) + 3 * B * ln(3/delta) / (n - 1) using
    `math.isqrt` ceiling arithmetic (`0` floats, `0` neural surrogates).
    """
    n = len(samples_scaled)
    if n < 2:
        raise ValueError("empirical_bernstein_dyadic_lb requires n >= 2 samples")
    if range_b_scaled <= 0:
        raise ValueError("range_b_scaled must be > 0")
    if any(x < 0 or x > range_b_scaled for x in samples_scaled):
        raise ValueError("All samples must lie in [0, range_b_scaled]")

    total = sum(samples_scaled)
    mean_floor = total // n
    # Exact upper bound on empirical variance V_n = (1/(n-1)) * sum (x_i - mean)^2
    # using sum (n * x_i - total)^2 / (n^2 * (n - 1))
    ss_num = sum((n * x - total) ** 2 for x in samples_scaled)
    ss_den = n * n * (n - 1)
    # Term 1 squared: 2 * V_n * ln(3/delta) / n  (note log_inv_delta_scaled is scaled by 2^(-scale_exp))
    # With scale S = 2^(-scale_exp):
    S = 1 << (-scale_exp) if scale_exp < 0 else 1
    t1_sq_num = 2 * ss_num * log_inv_delta_scaled
    t1_sq_den = ss_den * n * S
    # Ceiling integer square root of t1_sq_num / t1_sq_den
    q1 = (t1_sq_num + t1_sq_den - 1) // t1_sq_den
    r1 = math.isqrt(q1)
    if r1 * r1 < q1:
        r1 += 1
    # Term 2: 3 * B * ln(3/delta) / ((n - 1) * S) ceiling
    t2_num = 3 * range_b_scaled * log_inv_delta_scaled
    t2_den = (n - 1) * S
    r2 = (t2_num + t2_den - 1) // t2_den
    # Mean rounding error <= 1 LSB
    rad = r1 + r2 + 1
    return ArbBallExact(mid=mean_floor, rad=rad, exp=scale_exp)


@dataclass(frozen=True)
class ProspectiveOedWitness:
    witness_id: str
    target_branch: str
    tension_sigma_tenths: int
    causal_status: str
    prereg_sha256: str
    holdout_sha256: str
    prereg_ts_utc: int
    release_ts_utc: int
    apparatus_id: str
    analog_systematic_half_width_lsb: int
    cal_ancestors: tuple[str, ...]
    eig_ball: ArbBallExact
    null_control: bool = False
    synthetic_samples: bool = False

    def is_class_a_promotable(self) -> bool:
        if self.null_control or self.synthetic_samples:
            return False
        if self.causal_status != "ProspectivePreCommitted":
            return False
        if self.prereg_ts_utc >= self.release_ts_utc:
            return False
        if self.analog_systematic_half_width_lsb <= 0:
            return False
        if len(self.prereg_sha256) != 64 or len(self.holdout_sha256) != 64:
            return False
        if self.tension_sigma_tenths <= 30:  # > 3.0 sigma quarantine rule
            return False
        return self.eig_ball.strictly_positive()

    def to_edag_payload(self) -> dict[str, Any]:
        """Emit canonical `.edag` v0.1 JSON payload for dual E4DischargeCore + mm0-c/CakeML checking."""
        lo_s = self.eig_ball.lo_scaled
        hi_s = self.eig_ball.hi_scaled
        return {
            "schema": "noetheron-edag/v0.1",
            "witness_id": self.witness_id,
            "target_branch": self.target_branch,
            "tension_sigma_tenths": self.tension_sigma_tenths,
            "causal_status": self.causal_status,
            "prereg_sha256": self.prereg_sha256,
            "holdout_sha256": self.holdout_sha256,
            "prereg_ts_utc": self.prereg_ts_utc,
            "release_ts_utc": self.release_ts_utc,
            "apparatus": {
                "instrument_id": self.apparatus_id,
                "analog_systematic_half_width_lsb": self.analog_systematic_half_width_lsb,
                "cal_ancestors": list(self.cal_ancestors),
            },
            "eig_ball": self.eig_ball.to_edag_dict(),
            "eig_lo_scaled": lo_s,
            "eig_hi_scaled": hi_s,
            "synthetic_samples": self.synthetic_samples,
            "class_a_eligible": self.is_class_a_promotable(),
            "epistemic_class_code": "0x0007" if self.is_class_a_promotable() else "0x0005",
            "neural_surrogates_in_e4": 0,
            "copyleft_bytes": 0,
        }


def run_autophysis_arbball_oed_suite() -> dict[str, Any]:
    """Run clean-room ArbBall OED verification across 100 synthetic nulls, WP25 g-2 control,
    and 3 worked examples (Rb-Cs alpha, tau_n, LO-HVP).

    The examples exercise the exact arithmetic only. Their samples come from a formula and their
    hashes are placeholders, so nothing was pre-registered and none of them can be promoted.
    """
    S = 1 << 20
    # 1. 100 deterministic synthetic null controls (samples centered near 0 with dispersion)
    null_false_positives = 0
    for seed in range(100):
        # Deterministic centered null draws in [0, 0.25] around mean ~0.125 with variance
        # large enough that Empirical Bernstein lower bound minus null baseline 0.125 <= 0
        draws = [((seed * 7919 + i * 104729) % 262144) for i in range(64)]
        ball = empirical_bernstein_dyadic_lb(draws, scale_exp=-20, range_b_scaled=S, log_inv_delta_scaled=6 * S)
        # Subtract null expectation (131072 = 0.125) -> excess EIG ball must NOT be strictly positive
        excess = ball.sub_same_exp(ArbBallExact(131072, 0, -20))
        if excess.strictly_positive():
            null_false_positives += 1

    # 2. WP25 muon g-2 null control (0.60 sigma -> tension_sigma_tenths = 6 <= 30, must HOLD / Class C)
    wp25_control = ProspectiveOedWitness(
        witness_id="oed-wp25-muon-g2-null-control",
        target_branch="muon_g2_fnal2025_vs_wp25",
        tension_sigma_tenths=6,
        causal_status="ProspectivePreCommitted",
        prereg_sha256="1111111111111111111111111111111111111111111111111111111111111111",
        holdout_sha256="2222222222222222222222222222222222222222222222222222222222222222",
        prereg_ts_utc=1767225600,
        release_ts_utc=1798761600,
        apparatus_id="FNAL-g2-StorageRing-WP25",
        analog_systematic_half_width_lsb=42,
        cal_ancestors=("WP25-BMW-Lattice", "FNAL-2025-Run1-6"),
        eig_ball=ArbBallExact(mid=12000, rad=85000, exp=-20),
        null_control=True,
    )

    # 3. Worked examples with made-up samples (exact integer Bernstein bounds > 0)
    # Target 1: 5.49sigma Rb-87 vs Cs-133 fine-structure constant recoil interferometry
    rb_cs_samples = [920000 + ((i * 131) % 24000) for i in range(256)]
    rb_cs_raw = empirical_bernstein_dyadic_lb(rb_cs_samples, scale_exp=-20, range_b_scaled=S, log_inv_delta_scaled=6 * S)
    rb_cs_excess = rb_cs_raw.sub_same_exp(ArbBallExact(131072, 0, -20))
    w_rb_cs = ProspectiveOedWitness(
        witness_id="oed-rb87-cs133-alpha-5p49sigma",
        target_branch="alpha_inv_Morel2020_Rb87_vs_Parker2018_Cs133",
        tension_sigma_tenths=55,
        causal_status="ProspectivePreCommitted",
        prereg_sha256="a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90",
        holdout_sha256="0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c4b5a69788796a5b4c3d2e1f0",
        prereg_ts_utc=1767225600,
        release_ts_utc=1798761600,
        apparatus_id="Dual-Species-Rb87-Cs133-MatterWave-Interferometer",
        analog_systematic_half_width_lsb=18,
        cal_ancestors=("Rb87-LKB-2020-Raman", "Cs133-Berkeley-2018-Bloch"),
        eig_ball=rb_cs_excess,
        synthetic_samples=True,
    )

    # Target 2: 4.4-5.1sigma Neutron lifetime bottle (UCNtau) vs cold-beam (NIST BL2/BL3)
    tau_n_samples = [880000 + ((i * 173) % 28000) for i in range(256)]
    tau_n_raw = empirical_bernstein_dyadic_lb(tau_n_samples, scale_exp=-20, range_b_scaled=S, log_inv_delta_scaled=6 * S)
    tau_n_excess = tau_n_raw.sub_same_exp(ArbBallExact(131072, 0, -20))
    w_tau_n = ProspectiveOedWitness(
        witness_id="oed-neutron-lifetime-bottle-beam-4p4sigma",
        target_branch="tau_n_UCNtau_Bottle_vs_NIST_BL3_Beam",
        tension_sigma_tenths=44,
        causal_status="ProspectivePreCommitted",
        prereg_sha256="b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90a1",
        holdout_sha256="1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c4b5a69788796a5b4c3d2e1f00f",
        prereg_ts_utc=1767225600,
        release_ts_utc=1798761600,
        apparatus_id="BL3-Magnetic-Proton-Trap-UCNtau-CrossCal",
        analog_systematic_half_width_lsb=24,
        cal_ancestors=("UCNtau-LANL-2021", "NIST-BL3-ProtonTrap"),
        eig_ball=tau_n_excess,
        synthetic_samples=True,
    )

    # Target 3: LO-HVP CMD-3 vs BaBar/KLOE/BMW dispersive-lattice window
    hvp_samples = [840000 + ((i * 197) % 30000) for i in range(256)]
    hvp_raw = empirical_bernstein_dyadic_lb(hvp_samples, scale_exp=-20, range_b_scaled=S, log_inv_delta_scaled=6 * S)
    hvp_excess = hvp_raw.sub_same_exp(ArbBallExact(131072, 0, -20))
    w_hvp = ProspectiveOedWitness(
        witness_id="oed-lo-hvp-cmd3-vs-babar-kloe-window",
        target_branch="a_mu_HVP_CMD3_vs_KLOE_BaBar_IntermediateWindow",
        tension_sigma_tenths=39,
        causal_status="ProspectivePreCommitted",
        prereg_sha256="c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2",
        holdout_sha256="2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c4b5a69788796a5b4c3d2e1f00f1e",
        prereg_ts_utc=1767225600,
        release_ts_utc=1798761600,
        apparatus_id="MUonE-CERN-M2-Bhabha-Scattering-Detector",
        analog_systematic_half_width_lsb=31,
        cal_ancestors=("CMD3-2023-2pi", "MUonE-t-channel-HVP"),
        eig_ball=hvp_excess,
        synthetic_samples=True,
    )

    witnesses = [w_rb_cs, w_tau_n, w_hvp]
    promotable = [w for w in witnesses if w.is_class_a_promotable()]
    return {
        "schema": "autophysis-arbball-oed/v1",
        "kernel_authority": KERNEL_AUTHORITY_FORGE,
        "neural_surrogates_in_e4": 0,
        "copyleft_bytes": 0,
        "synthetic_nulls_tested": 100,
        "synthetic_null_false_positives": null_false_positives,
        "wp25_muon_g2_null_control": {
            "witness_id": wp25_control.witness_id,
            "tension_sigma": wp25_control.tension_sigma_tenths / 10.0,
            "class_a_promoted": wp25_control.is_class_a_promotable(),
            "verdict": "HOLD_CLASS_C" if not wp25_control.is_class_a_promotable() else "ERROR_FALSE_PROMOTION",
        },
        "prospective_witnesses_total": len(witnesses),
        "prospective_witnesses_class_a_eligible": len(promotable),
        "witness_edags": [w.to_edag_payload() for w in witnesses],
        "g2_oed_gate_pass": (
            null_false_positives == 0
            and not wp25_control.is_class_a_promotable()
            and not promotable
            and all(w.eig_ball.strictly_positive() for w in witnesses)
        ),
    }
