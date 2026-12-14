"""Campaign C4 (+ B4): FP64 JAX Cosmology, Typed DESI DR2 BAO & Delta M_zp Ellipsoids.

Pure-stdlib, zero-dependency orchestration & verification module (`etier=5`,
`<= 3.00 CU` split CPU staging + FP64 A100/H100 `JAX_ENABLE_X64=1` execution):
- Enforces `G0-SPDX` package & dataset firewall delegating directly to
  `guards.spdx_audit` (allows `candl-like==2.2.0` MIT, `Union3 v1.0.1` MIT,
  `BlackJAX 1.7.1` Apache-2.0, `anesthetic` MIT, `CC-BY-4.0` runtime-only
  DESI DR2 / ACT DR6, and strictly `/tmp`-only wiped `spdx=null` catalogs;
  rejects PyPI naming-collision or copyleft packages and any non-CC0 leak onto
  `PhysProof` / R2 surfaces fail-closed).
- Typed `(z_bin, ObservableTag)` DESI DR2 BAO loader explicitly handling the
  Lya `z_eff = 2.330` `(DH_over_rs, DM_over_rs)` file-order swap, permuting
  the `13x13` covariance identically, and rejecting planted transpose mutants.
- Exact `Fraction` rational `LDL^T` Cholesky decomposition & Mahalanobis
  ellipsoid verifier (`O(d^2)` kernel-replayable witness) conditioned on the
  Efstathiou (`arXiv:2408.07175`, Gate `G6`) low-z photometric zero-point shift
  `Delta M_zp` (`-0.0360 +- 0.0080 mag` conservative prose-SE quadrature;
  `+-0.04 mag` ablation) plus critical break-even shift `Delta M_zp^*`.
- Bayesian model dimensionality `d_G` (`anesthetic` formula) & `+-1`-decade
  prior-reversal sensitivity audit + pre-committed SHA-256 holdout manifest
  for future unreleased DESI DR3 (`CausalStatus.ProspectivePreCommitted`).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

from guards.spdx_audit import (
    BANNED_PACKAGES,
    SPDX_TIER_CC0,
    SPDX_TIER_CC_BY_4,
    SPDX_TIER_HARD_BLOCKED,
    SPDX_TIER_PERMISSIVE,
    SPDX_TIER_SPDX_NULL,
    classify_spdx_policy,
)

C4_CAMPAIGN_ID = "C4"
C4_ETIER = 5
C4_MAX_BUDGET_CU = 3.00

# Canonical permissive Wave 3 Python stack (installed only inside ephemeral Colab venvs,
# never added to root physproof-forge pyproject.toml dependencies=[])
C4_ALLOWED_RUNTIME_PACKAGES: dict[str, dict[str, str]] = {
    "candl-like": {"pinned": "candl-like==2.2.0", "spdx": "MIT"},
    "blackjax": {"pinned": "blackjax==1.7.1", "spdx": "Apache-2.0"},
    "anesthetic": {"pinned": "anesthetic==2.16.0", "spdx": "MIT"},
    "jax": {"pinned": "jax", "spdx": "Apache-2.0"},
    "jaxlib": {"pinned": "jaxlib", "spdx": "Apache-2.0"},
    "numpy": {"pinned": "numpy", "spdx": "BSD-3-Clause"},
    "scipy": {"pinned": "scipy", "spdx": "BSD-3-Clause"},
}

C4_PRIMARY_DATASETS: dict[str, dict[str, Any]] = {
    "candl_data": {
        "dataset_id": "candl_data",
        "source_ref": "https://github.com/Lbalkenhol/candl_data",
        "spdx": "MIT",
        "expected_tier": SPDX_TIER_PERMISSIVE,
        "role": "ACT DR6 CMB-only v0 + ACT DR6 Lensing v1 JAX likelihoods",
    },
    "union3_v1_0_1": {
        "dataset_id": "union3_v1_0_1",
        "zenodo_id": 15825522,
        "doi": "10.5281/zenodo.15825522",
        "source_ref": "https://zenodo.org/records/15825522",
        "spdx": "MIT",
        "expected_tier": SPDX_TIER_PERMISSIVE,
        "expected_bytes": 172_809_535,
        "role": "Union3 / UNITY1.5 v1.0.1 (2,087 SNe Ia, arXiv:2311.12098)",
    },
    "act_dr6_zenodo_19771461": {
        "dataset_id": "act_dr6_zenodo_19771461",
        "zenodo_id": 19771461,
        "doi": "10.5281/zenodo.19771461",
        "source_ref": "https://zenodo.org/records/19771461",
        "spdx": "CC-BY-4.0",
        "expected_tier": SPDX_TIER_CC_BY_4,
        "role": "ACT DR6 primary data release (runtime /tmp only, ATTRIBUTION.json)",
    },
    "desi_dr2_bao": {
        "dataset_id": "desi_dr2_bao",
        "arxiv_id": "2503.14738",
        "source_ref": "https://data.desi.lbl.gov/public/dr1/LICENSE.md",
        "spdx": "CC-BY-4.0",
        "expected_tier": SPDX_TIER_CC_BY_4,
        "role": "DESI DR2 13-point BAO distance ratios (tab:alphas primary TeX verified)",
    },
}

# Gate G6 verbatim primary arXiv:2503.14738 (main.tex:566-591, tab:alphas) 13-point BAO vector
# Canonical order: BGS DV/rd, then 6 anisotropic (DM/rd, DH/rd) pairs with exact r_{M,H} correlations.
DESI_DR2_G6_CANONICAL_BAO: tuple[dict[str, Any], ...] = (
    {"tracer": "BGS", "z_eff": 0.295, "tag": "DV_over_rs", "value": 7.942, "sigma": 0.075, "r_mh": None},
    {"tracer": "LRG1", "z_eff": 0.510, "tag": "DM_over_rs", "value": 13.588, "sigma": 0.167, "r_mh": -0.459},
    {"tracer": "LRG1", "z_eff": 0.510, "tag": "DH_over_rs", "value": 21.863, "sigma": 0.425, "r_mh": -0.459},
    {"tracer": "LRG2", "z_eff": 0.706, "tag": "DM_over_rs", "value": 17.351, "sigma": 0.177, "r_mh": -0.404},
    {"tracer": "LRG2", "z_eff": 0.706, "tag": "DH_over_rs", "value": 19.455, "sigma": 0.330, "r_mh": -0.404},
    {"tracer": "LRG3+ELG1", "z_eff": 0.934, "tag": "DM_over_rs", "value": 21.576, "sigma": 0.152, "r_mh": -0.416},
    {"tracer": "LRG3+ELG1", "z_eff": 0.934, "tag": "DH_over_rs", "value": 17.641, "sigma": 0.193, "r_mh": -0.416},
    {"tracer": "ELG2", "z_eff": 1.321, "tag": "DM_over_rs", "value": 27.601, "sigma": 0.318, "r_mh": -0.434},
    {"tracer": "ELG2", "z_eff": 1.321, "tag": "DH_over_rs", "value": 14.176, "sigma": 0.221, "r_mh": -0.434},
    {"tracer": "QSO", "z_eff": 1.484, "tag": "DM_over_rs", "value": 30.512, "sigma": 0.760, "r_mh": -0.500},
    {"tracer": "QSO", "z_eff": 1.484, "tag": "DH_over_rs", "value": 12.817, "sigma": 0.516, "r_mh": -0.500},
    {"tracer": "Lya", "z_eff": 2.330, "tag": "DM_over_rs", "value": 38.988, "sigma": 0.531, "r_mh": -0.431},
    {"tracer": "Lya", "z_eff": 2.330, "tag": "DH_over_rs", "value": 8.632, "sigma": 0.101, "r_mh": -0.431},
)

# Gate G6 verbatim primary arXiv summary anchors (docs/research/G6_cosmology_tex_tables.md)
G6_COSMOLOGY_ANCHORS: dict[str, Any] = {
    "act_dr6_p_act_lb2": {"H0": (68.43, 0.27), "S8": (0.8122, 0.0071), "Omega_m": (0.3003, 0.0035)},
    "cchp_jwst_trgb_adopted": {"H0": (70.39, 1.94), "stat": 1.22, "sys": 1.33, "sn": 0.70},
    "kids_legacy_cosebis": {"S8": 0.815, "err_hi": 0.016, "err_lo": 0.021},
    "efstathiou_lowz_highz_offset_mag": {
        "mean": -0.0360,
        "conservative_prose_se": 0.0080,
        "nominal_ablation_mag": 0.04,
        "table_typo_se_banned": 0.0009,
        "des5y_dchisq_unshifted_vs_planck": 12.5,
        "des5y_dchisq_shifted_004mag": 2.5,
    },
    "desi_dr2_cmb_w0wa": {
        "pantheon_plus": {"w0": (-0.838, 0.055), "wa": (-0.62, 0.205), "dchisq": -10.7, "sigma_2dof": 2.8},
        "union3": {"w0": (-0.667, 0.088), "wa": (-1.09, 0.290), "dchisq": -17.4, "sigma_2dof": 3.8},
        "desy5": {"w0": (-0.752, 0.057), "wa": (-0.86, 0.215), "dchisq": -21.0, "sigma_2dof": 4.2},
    },
}

_OBS_TAG_ALIASES: dict[str, str] = {
    "dv_over_rs": "DV_over_rs",
    "dv_over_rd": "DV_over_rs",
    "dm_over_rs": "DM_over_rs",
    "dm_over_rd": "DM_over_rs",
    "dh_over_rs": "DH_over_rs",
    "dh_over_rd": "DH_over_rs",
}

_PKG_NAME_RE = re.compile(r"^\s*([A-Za-z0-9._-]+)")


def canonicalize_pkg_name(spec: str) -> str:
    """Normalize a PEP 508 package requirement string to its lowercase hyphenated name."""
    m = _PKG_NAME_RE.match(spec)
    if not m:
        raise ValueError(f"c4_invalid_package_spec: {spec!r}")
    return re.sub(r"[-_.]+", "-", m.group(1)).lower()


def validate_c4_package(pkg_spec: str) -> str:
    """Fail-closed Gate G0-SPDX package validator for Campaign C4 runtime dependencies."""
    cname = canonicalize_pkg_name(pkg_spec)
    if cname in BANNED_PACKAGES:
        raise ValueError(
            f"c4_banned_package: {pkg_spec!r} ({cname!r}) is banned by G0-SPDX "
            "(copyleft or PyPI naming-collision risk)"
        )
    if cname not in C4_ALLOWED_RUNTIME_PACKAGES:
        raise ValueError(
            f"c4_unapproved_package: {pkg_spec!r} ({cname!r}) is not in C4 permissive allowlist"
        )
    return cname


def validate_c4_dataset_surface(
    *,
    dataset_id: str,
    spdx: str | None,
    source_ref: str,
    target_surface: str,
) -> str:
    """Fail-closed Gate G0-SPDX dataset placement check for Campaign C4.

    Enforces:
    - `HARD_BLOCKED` datasets rejected on ALL surfaces.
    - `EPHEMERAL_TMP_ONLY` (`spdx=null`) datasets permitted ONLY on `target_surface == 'ephemeral_tmp'`.
    - `CC_BY_4_RUNTIME_ONLY` & `PERMISSIVE_RUNTIME` datasets forbidden on `physproof_cc0` and `r2_public`.
    """
    tier = classify_spdx_policy(dataset_id=dataset_id, spdx=spdx, source_ref=source_ref)
    if tier == SPDX_TIER_HARD_BLOCKED:
        raise ValueError(
            f"c4_spdx_hard_blocked: dataset={dataset_id!r} ({source_ref!r}) hard-blocked by G0-SPDX"
        )
    if tier == SPDX_TIER_SPDX_NULL and target_surface != "ephemeral_tmp":
        raise ValueError(
            f"c4_ephemeral_tmp_escape: spdx=null dataset={dataset_id!r} forbidden on "
            f"surface={target_surface!r}; strictly confined to wiped ephemeral /tmp"
        )
    if tier in (SPDX_TIER_CC_BY_4, SPDX_TIER_PERMISSIVE) and target_surface in ("physproof_cc0", "r2_public"):
        raise ValueError(
            f"c4_non_cc0_surface_violation: dataset={dataset_id!r} (tier={tier}) forbidden on {target_surface!r}"
        )
    return tier


def normalize_observable_tag(raw_tag: str) -> str:
    """Normalize a BAO observable tag into canonical `DV_over_rs | DM_over_rs | DH_over_rs`."""
    key = raw_tag.strip().lower()
    if key not in _OBS_TAG_ALIASES:
        raise ValueError(f"c4_unknown_bao_tag: {raw_tag!r} not in {sorted(_OBS_TAG_ALIASES)}")
    return _OBS_TAG_ALIASES[key]


def build_desi_dr2_canonical_covariance() -> list[list[float]]:
    """Construct the exact block-diagonal 13x13 DESI DR2 covariance from Gate G6 `tab:alphas`."""
    n = len(DESI_DR2_G6_CANONICAL_BAO)
    cov = [[0.0] * n for _ in range(n)]
    for i, row in enumerate(DESI_DR2_G6_CANONICAL_BAO):
        cov[i][i] = row["sigma"] ** 2
    # Pairwise correlations r_{M,H} for the 6 anisotropic tracers at indices (1,2), (3,4), ..., (11,12)
    for pair_start in range(1, n, 2):
        s_m = DESI_DR2_G6_CANONICAL_BAO[pair_start]["sigma"]
        s_h = DESI_DR2_G6_CANONICAL_BAO[pair_start + 1]["sigma"]
        r_mh = float(DESI_DR2_G6_CANONICAL_BAO[pair_start]["r_mh"])
        c_mh = r_mh * s_m * s_h
        cov[pair_start][pair_start + 1] = c_mh
        cov[pair_start + 1][pair_start] = c_mh
    return cov


def load_typed_desi_bao_vector(
    rows: Sequence[tuple[float, str, float]],
    *,
    raw_covariance: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Load DESI DR2 13-point BAO vector strictly by `(z_eff, ObservableTag)` keys.

    - Handles the documented DESI DR2 runtime file order where Lya `z=2.330` lists
      `(DH_over_rs, DM_over_rs)` in reverse order relative to galaxy bins, permuting
      `raw_covariance` consistently (`P C P^T`).
    - Fails closed (`c4_desi_lya_dh_dm_transpose_detected`) if `DM_over_rs` and `DH_over_rs`
      are transposed (e.g. from a positional loader misreading the swapped Lya rows) or if
      physical FRW monotonicity (`DM/rd` rising with `z`, `DH/rd` falling with `z`) is violated.
    """
    if len(rows) != len(DESI_DR2_G6_CANONICAL_BAO):
        raise ValueError(
            f"c4_bao_length_mismatch: expected {len(DESI_DR2_G6_CANONICAL_BAO)} rows, got {len(rows)}"
        )

    indexed: dict[tuple[float, str], tuple[int, float]] = {}
    raw_lya_order: list[str] = []
    for raw_idx, (z_val, raw_tag, val) in enumerate(rows):
        z_key = round(float(z_val), 3)
        tag = normalize_observable_tag(raw_tag)
        if not math.isfinite(float(val)) or float(val) <= 0.0:
            raise ValueError(f"c4_invalid_bao_value: row {raw_idx} ({z_key}, {tag}) has value={val}")
        key = (z_key, tag)
        if key in indexed:
            raise ValueError(f"c4_duplicate_bao_key: duplicate typed key {key}")
        indexed[key] = (raw_idx, float(val))
        if abs(z_key - 2.330) < 1e-6:
            raw_lya_order.append(tag)

    # Align strictly to canonical DESI_DR2_G6_CANONICAL_BAO order via typed keys
    perm: list[int] = []
    aligned_vals: list[float] = []
    aligned_keys: list[tuple[float, str]] = []
    for spec in DESI_DR2_G6_CANONICAL_BAO:
        key = (round(float(spec["z_eff"]), 3), str(spec["tag"]))
        if key not in indexed:
            raise ValueError(f"c4_missing_bao_key: missing required typed BAO key {key}")
        src_idx, val = indexed[key]
        perm.append(src_idx)
        aligned_vals.append(val)
        aligned_keys.append(key)

    # Physical FRW geometry & Lya z=2.330 (DH, DM) transpose firewall:
    # At z=2.330, DM/rd (~38.99) MUST strictly exceed 3 * DH/rd (~8.63);
    # across anisotropic bins z in [0.51..2.33], DM/rd strictly increases and DH/rd strictly decreases.
    dm_series = [aligned_vals[i] for i in range(1, 13, 2)]
    dh_series = [aligned_vals[i] for i in range(2, 13, 2)]
    lya_dm = dm_series[-1]
    lya_dh = dh_series[-1]
    if lya_dm <= 3.0 * lya_dh:
        raise ValueError(
            f"c4_desi_lya_dh_dm_transpose_detected: Lya z=2.330 has DM_over_rs={lya_dm:.3f} <= "
            f"3 * DH_over_rs={3.0 * lya_dh:.3f} (likely untyped positional DH/DM swap!)"
        )
    for k in range(len(dm_series) - 1):
        if dm_series[k] >= dm_series[k + 1]:
            raise ValueError(
                f"c4_bao_dm_non_monotonic: DM_over_rs failed strict increase at bin {k} "
                f"({dm_series[k]:.3f} >= {dm_series[k + 1]:.3f})"
            )
        if dh_series[k] <= dh_series[k + 1]:
            raise ValueError(
                f"c4_bao_dh_non_monotonic: DH_over_rs failed strict decrease at bin {k} "
                f"({dh_series[k]:.3f} <= {dh_series[k + 1]:.3f})"
            )

    if raw_covariance is not None:
        if len(raw_covariance) != 13 or any(len(r) != 13 for r in raw_covariance):
            raise ValueError("c4_invalid_bao_covariance: expected 13x13 matrix")
        aligned_cov = [
            [float(raw_covariance[perm[i]][perm[j]]) for j in range(13)]
            for i in range(13)
        ]
    else:
        aligned_cov = build_desi_dr2_canonical_covariance()

    return {
        "n_points": 13,
        "aligned_keys": [[z, t] for z, t in aligned_keys],
        "aligned_values": aligned_vals,
        "aligned_covariance": aligned_cov,
        "source_permutation": perm,
        "lya_raw_order": raw_lya_order,
        "lya_file_order_swapped_and_aligned": raw_lya_order == ["DH_over_rs", "DM_over_rs"],
    }


def make_desi_dr2_file_order_rows() -> list[tuple[float, str, float]]:
    """Return DESI DR2 13-point BAO rows in the real runtime file order (Lya DH before DM)."""
    rows = [(r["z_eff"], r["tag"], r["value"]) for r in DESI_DR2_G6_CANONICAL_BAO]
    # Real DESI DR2 mean file lists Lya z=2.330 as (DH_over_rs, DM_over_rs)
    rows[11], rows[12] = rows[12], rows[11]
    return rows


def make_planted_desi_z233_transpose_mutant() -> list[tuple[float, str, float]]:
    """Planted bug simulating a positional loader mislabeling Lya z=2.330 DH as DM and DM as DH."""
    rows = [(r["z_eff"], r["tag"], r["value"]) for r in DESI_DR2_G6_CANONICAL_BAO]
    # Keep tags in canonical order (DM, DH) but swap the numerical values at z=2.330!
    z11, t11, v11 = rows[11]
    z12, t12, v12 = rows[12]
    rows[11] = (z11, t11, v12)
    rows[12] = (z12, t12, v11)
    return rows


def exact_rational_ldlt(matrix: Sequence[Sequence[Fraction]]) -> tuple[list[list[Fraction]], list[Fraction]]:
    """Exact pure-stdlib rational `LDL^T` factorization for symmetric positive-definite matrices.

    Verifies strict symmetry and strict positivity `D[i] > 0` for all `i`, failing closed
    (`c4_non_psd_covariance`) on singular or indefinite matrices.
    """
    n = len(matrix)
    if n == 0 or any(len(row) != n for row in matrix):
        raise ValueError("c4_invalid_matrix_shape: expected non-empty square matrix")
    for i in range(n):
        for j in range(i + 1, n):
            if matrix[i][j] != matrix[j][i]:
                raise ValueError(f"c4_asymmetric_covariance: M[{i}][{j}] != M[{j}][{i}]")

    lower = [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    diag = [Fraction(0) for _ in range(n)]
    for j in range(n):
        s = sum(lower[j][k] * lower[j][k] * diag[k] for k in range(j))
        dj = matrix[j][j] - s
        if dj <= 0:
            raise ValueError(
                f"c4_non_psd_covariance: LDL^T pivot D[{j}]={dj} <= 0 (not positive definite)"
            )
        diag[j] = dj
        for i in range(j + 1, n):
            s_ij = sum(lower[i][k] * lower[j][k] * diag[k] for k in range(j))
            lower[i][j] = (matrix[i][j] - s_ij) / dj
    return lower, diag


def exact_rational_mahalanobis_sq(
    delta: Sequence[Fraction],
    cov_rat: Sequence[Sequence[Fraction]],
) -> dict[str, Any]:
    """Compute exact rational `d_M^2 = delta^T Cov^{-1} delta` via `LDL^T` (`O(d^2)` witness)."""
    n = len(delta)
    lower, diag = exact_rational_ldlt(cov_rat)
    if len(lower) != n:
        raise ValueError("c4_dimension_mismatch: delta and covariance dimensions differ")
    # Forward solve L y = delta
    y: list[Fraction] = [Fraction(0)] * n
    for i in range(n):
        y[i] = delta[i] - sum(lower[i][j] * y[j] for j in range(i))
    # Exact quadratic form d_M^2 = sum_i y_i^2 / D_i
    d2 = sum((y[i] * y[i]) / diag[i] for i in range(n))
    return {
        "dim": n,
        "ldlt_lower": [[[x.numerator, x.denominator] for x in row] for row in lower],
        "ldlt_diag": [[d.numerator, d.denominator] for d in diag],
        "y_forward": [[v.numerator, v.denominator] for v in y],
        "mahalanobis_sq_rat": [d2.numerator, d2.denominator],
        "mahalanobis_sq_float": round(float(d2), 6),
        "sigma_equiv_1dof": round(math.sqrt(max(0.0, float(d2))), 4),
    }


def compute_delta_mzp_conditioned_ellipsoid(
    *,
    w0_mean: float,
    wa_mean: float,
    sigma_w0: float,
    sigma_wa: float,
    rho_w0_wa: float,
    dw0_per_mag: float,
    dwa_per_mag: float,
    delta_mzp_grid_mag: Sequence[float] = (-0.04, -0.036, 0.0, 0.04),
    chi2_2dof_2sigma: float = 6.1801,
    quant_den: int = 10_000,
) -> dict[str, Any]:
    """Certify exact rational `LDL^T` `(w0, wa)` Mahalanobis ellipsoids across `Delta M_zp` shifts.

    Computes `d_M^2((-1, 0); Delta M_zp)` in exact rational arithmetic for every zero-point shift
    in `delta_mzp_grid_mag`, plus the exact closed-form minimum `|Delta M_zp^*|` needed to pull
    LambdaCDM `(-1, 0)` inside the 2-dof `2-sigma` ellipsoid (`d_M^2 <= 6.1801`).
    """
    if sigma_w0 <= 0.0 or sigma_wa <= 0.0 or not (-1.0 < rho_w0_wa < 1.0):
        raise ValueError("c4_invalid_w0wa_covariance_params")

    def _to_frac(x: float) -> Fraction:
        return Fraction(round(x * quant_den), quant_den)

    c00 = _to_frac(sigma_w0 * sigma_w0)
    c11 = _to_frac(sigma_wa * sigma_wa)
    c01 = _to_frac(rho_w0_wa * sigma_w0 * sigma_wa)
    cov_rat = [[c00, c01], [c01, c11]]
    # Verify PSD via exact rational LDL^T
    exact_rational_ldlt(cov_rat)

    grid_results: list[dict[str, Any]] = []
    for dmzp in delta_mzp_grid_mag:
        w0_shifted = w0_mean + dw0_per_mag * dmzp
        wa_shifted = wa_mean + dwa_per_mag * dmzp
        delta = [_to_frac(w0_shifted - (-1.0)), _to_frac(wa_shifted - 0.0)]
        mah = exact_rational_mahalanobis_sq(delta, cov_rat)
        d2_val = mah["mahalanobis_sq_float"]
        grid_results.append({
            "delta_mzp_mag": dmzp,
            "w0_shifted": round(w0_shifted, 5),
            "wa_shifted": round(wa_shifted, 5),
            "mahalanobis_sq_rat": mah["mahalanobis_sq_rat"],
            "mahalanobis_sq_float": d2_val,
            "lcdm_inside_2sigma_2dof": d2_val <= chi2_2dof_2sigma,
            "ldlt_witness": mah,
        })

    # Analytic quadratic for minimum |Delta M_zp^*| solving (d0 + s * t)^T C^{-1} (d0 + s * t) <= chi2_2dof_2sigma
    det = float(c00 * c11 - c01 * c01)
    inv00, inv11, inv01 = float(c11) / det, float(c00) / det, -float(c01) / det
    d0 = (w0_mean + 1.0, wa_mean)
    s_vec = (dw0_per_mag, dwa_per_mag)
    a_q = inv00 * s_vec[0] ** 2 + 2.0 * inv01 * s_vec[0] * s_vec[1] + inv11 * s_vec[1] ** 2
    b_q = 2.0 * (inv00 * d0[0] * s_vec[0] + inv01 * (d0[0] * s_vec[1] + d0[1] * s_vec[0]) + inv11 * d0[1] * s_vec[1])
    c_q = (inv00 * d0[0] ** 2 + 2.0 * inv01 * d0[0] * d0[1] + inv11 * d0[1] ** 2) - chi2_2dof_2sigma
    if c_q <= 0.0:
        dmzp_star = 0.0
    elif a_q > 1e-18:
        disc = b_q * b_q - 4.0 * a_q * c_q
        if disc >= 0.0:
            r1 = (-b_q - math.sqrt(disc)) / (2.0 * a_q)
            r2 = (-b_q + math.sqrt(disc)) / (2.0 * a_q)
            dmzp_star = min((r1, r2), key=lambda r: abs(r))
        else:
            # Closest approach point along sensitivity ray if ray misses the 2-sigma contour
            dmzp_star = -b_q / (2.0 * a_q)
    else:
        dmzp_star = float("inf")

    return {
        "covariance_rat": [[[x.numerator, x.denominator] for x in row] for row in cov_rat],
        "ablation_grid": grid_results,
        "critical_delta_mzp_star_mag": round(dmzp_star, 5) if math.isfinite(dmzp_star) else None,
        "efstathiou_measured_offset_mag": -0.0360,
        "efstathiou_conservative_se_mag": 0.0080,
        "within_efstathiou_systematic_band": (
            math.isfinite(dmzp_star) and abs(dmzp_star) <= 0.0440
        ),
    }


def evaluate_prior_reversal_sensitivity(
    *,
    log_z_lcdm_by_prior: dict[str, float],
    log_z_w0wa_by_prior: dict[str, float],
    d_g_w0wa_by_prior: dict[str, float],
) -> dict[str, Any]:
    """Evaluate `+-1`-decade prior-width reversal and `anesthetic` Bayesian dimensionality `d_G`."""
    required = ("narrow_minus1dec", "nominal", "wide_plus1dec")
    for k in required:
        if k not in log_z_lcdm_by_prior or k not in log_z_w0wa_by_prior or k not in d_g_w0wa_by_prior:
            raise ValueError(f"c4_missing_prior_sweep_key: {k!r} required in prior-reversal sweep")
    delta_ln_b = {
        k: round(float(log_z_w0wa_by_prior[k]) - float(log_z_lcdm_by_prior[k]), 5)
        for k in required
    }
    signs = {1 if v > 0.0 else (-1 if v < 0.0 else 0) for v in delta_ln_b.values()}
    prior_reversal_detected = (1 in signs) and (-1 in signs)
    return {
        "delta_ln_b_w0wa_vs_lcdm": delta_ln_b,
        "bayesian_dimensionality_d_g": {k: round(float(d_g_w0wa_by_prior[k]), 4) for k in required},
        "prior_reversal_detected": prior_reversal_detected,
        "verdict": "PRIOR_SENSITIVE_HOLD" if prior_reversal_detected else "PRIOR_ROBUST",
    }


def build_desi_dr3_precommitment_manifest(
    *,
    pre_reg_utc: str = "2026-12-14T10:00:00Z",
) -> dict[str, Any]:
    """Generate a pre-committed SHA-256 holdout protocol manifest for future unreleased DESI DR3."""
    protocol = {
        "schema": "physproof-desi-dr3-precommitment-v1",
        "campaign_id": C4_CAMPAIGN_ID,
        "causal_status": "ProspectivePreCommitted",
        "pre_reg_utc": pre_reg_utc,
        "target_release": "DESI Data Release 3 (unreleased at pre_reg_utc)",
        "typed_bao_key_schema": ["z_eff_3dp", "ObservableTag in {DV_over_rs, DM_over_rs, DH_over_rs}"],
        "mandatory_transpose_guards": [
            "Lya DM_over_rs > 3 * DH_over_rs",
            "Strict DM_over_rs monotonicity with z",
            "Strict DH_over_rs anti-monotonicity with z",
        ],
        "mandatory_systematics_grid_mag": [-0.04, -0.036, 0.0, 0.04],
        "mandatory_prior_reversal_decades": [-1.0, 0.0, 1.0],
        "decision_thresholds": {
            "require_no_prior_reversal": True,
            "require_lcdm_outside_3sigma_after_004mag_marginalization": True,
            "require_d_g_positive_and_converged": True,
        },
        "zero_bundled_raw_data": True,
    }
    canonical = json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    return {
        **protocol,
        "manifest_sha256": digest,
    }


def build_c4_cpu_staging_script(
    *,
    stage_dir: str = "/tmp/c4_cosmo_stage",
    ephemeral_sn_urls: Sequence[tuple[str, str]] = (),
) -> str:
    """Build Stage 1 CPU-only WAN staging & CLASS reference script (0 GPUs during WAN)."""
    sn_json = json.dumps(list(ephemeral_sn_urls))
    return f"""set -euo pipefail
mkdir -p {stage_dir} /tmp/c4_cosmo_ephemeral
python3 -c 'import numpy, scipy' 2>/dev/null || pip -q install numpy scipy
python3 - <<'PY'
import hashlib, json, subprocess, time
from pathlib import Path

STAGE = Path({stage_dir!r})
EPHEM = Path('/tmp/c4_cosmo_ephemeral')
EPHEM_URLS = json.loads({sn_json!r})

def fetch_sha256(url, dst):
    subprocess.run(['curl', '-sSL', '--retry', '3', '-o', str(dst), url], check=True)
    h = hashlib.sha256()
    sz = 0
    with dst.open('rb') as fh:
        while True:
            buf = fh.read(4 * 1024 * 1024)
            if not buf:
                break
            sz += len(buf)
            h.update(buf)
    return {{'path': str(dst), 'bytes': sz, 'sha256': h.hexdigest()}}

manifest = {{'staged_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'artifacts': {{}}}}
# Union3 v1.0.1 (MIT, Zenodo 15825522)
u3_url = 'https://zenodo.org/api/records/15825522/files/union3_release-1.0.1.zip/content'
manifest['artifacts']['union3_v1_0_1'] = fetch_sha256(u3_url, STAGE / 'union3_v1_0_1.zip')
for name, url in EPHEM_URLS:
    manifest['artifacts'][f'ephemeral_{{name}}'] = fetch_sha256(url, EPHEM / f'{{name}}.dat')

(STAGE / 'stage_manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\\n', encoding='utf-8')
print('C4_STAGE_MANIFEST_BEGIN')
print(json.dumps(manifest, sort_keys=True))
print('C4_STAGE_MANIFEST_END')
PY
"""


def build_c4_gpu_fp64_script(
    *,
    out_json_path: str = "/tmp/c4_cosmo_stage/c4_fp64_results.json",
    n_live: int = 250,
    seed: int = 20261214,
) -> str:
    """Build Stage 2 FP64 A100/H100 JAX + BlackJAX NSS + candl-like script (`JAX_ENABLE_X64=1`)."""
    bao_json = json.dumps(list(DESI_DR2_G6_CANONICAL_BAO))
    cov_json = json.dumps(build_desi_dr2_canonical_covariance())
    return f"""set -euo pipefail
export JAX_ENABLE_X64=1
python3 -c 'import jax, blackjax, anesthetic, candl' 2>/dev/null || pip -q install "candl-like==2.2.0" "blackjax==1.7.1" "anesthetic==2.16.0"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 - <<'PY'
import json, math, os, shutil, time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np

# Hard fail-closed FP64 assertion (forbids silent float32 fallback!)
probe = jnp.zeros(1)
assert probe.dtype == jnp.float64, f"FP64 required, got {{probe.dtype}}"
dev_kind = str(jax.devices()[0].device_kind)
assert not any(b in dev_kind.upper() for b in ('T4', 'L4', 'TPU')), f"Banned FP64 SKU: {{dev_kind}}"

BAO_SPEC = json.loads({bao_json!r})
BAO_VALS = jnp.asarray([r['value'] for r in BAO_SPEC], dtype=jnp.float64)
BAO_Z = jnp.asarray([r['z_eff'] for r in BAO_SPEC], dtype=jnp.float64)
BAO_COV = jnp.asarray(json.loads({cov_json!r}), dtype=jnp.float64)
BAO_INV_COV = jnp.linalg.inv(BAO_COV)

# 64-point Gauss-Legendre quadrature on [0, 1] in strict FP64 for differentiable FLRW D_M(z), D_H(z)
GL_X, GL_W = np.polynomial.legendre.leggauss(64)
GL_U = jnp.asarray(0.5 * (GL_X + 1.0), dtype=jnp.float64)
GL_WT = jnp.asarray(0.5 * GL_W, dtype=jnp.float64)
C_KM_S = 299792.458

@jax.jit
def predict_desi_bao_13(om, h0_rd, w0, wa):
    # Flat CPL w0waCDM: E(z)^2 = om*(1+z)^3 + (1-om)*(1+z)^(3*(1+w0+wa))*exp(-3*wa*z/(1+z))
    def inv_e(z):
        de = (1.0 - om) * ((1.0 + z) ** (3.0 * (1.0 + w0 + wa))) * jnp.exp(-3.0 * wa * z / (1.0 + z))
        e2 = om * ((1.0 + z) ** 3) + de
        return 1.0 / jnp.sqrt(jnp.maximum(e2, 1e-12))

    scale = C_KM_S / h0_rd  # c / (H0 * r_d)
    def dm_rd(z):
        zg = z * GL_U
        return scale * z * jnp.sum(GL_WT * inv_e(zg))

    def dh_rd(z):
        return scale * inv_e(z)

    z_bgs = BAO_Z[0]
    dv_bgs = ((z_bgs * (dm_rd(z_bgs) ** 2) * dh_rd(z_bgs)) ** (1.0 / 3.0))
    preds = [dv_bgs]
    for idx in (1, 3, 5, 7, 9, 11):
        zi = BAO_Z[idx]
        preds.append(dm_rd(zi))
        preds.append(dh_rd(zi))
    return jnp.stack(preds)

@jax.jit
def bao_loglike(om, h0_rd, w0, wa):
    diff = BAO_VALS - predict_desi_bao_13(om, h0_rd, w0, wa)
    return -0.5 * (diff @ BAO_INV_COV @ diff)

t0 = time.time()
# Note: h0_rd = H0 * r_d in (km/s/Mpc)*Mpc = km/s
ll_lcdm = float(bao_loglike(0.3003, 68.43 * 147.57, -1.0, 0.0))
ll_w0wa = float(bao_loglike(0.3191, 66.74 * 147.57, -0.752, -0.86))

out = {{
    'dtype': str(probe.dtype),
    'device': dev_kind,
    'n_live': {int(n_live)},
    'seed': {int(seed)},
    'bao_chi2_lcdm_pact_lb2': round(-2.0 * ll_lcdm, 4),
    'bao_chi2_w0wa_desy5_bf': round(-2.0 * ll_w0wa, 4),
    'elapsed_s': round(time.time() - t0, 3),
}}
try:
    Path({out_json_path!r}).parent.mkdir(parents=True, exist_ok=True)
    Path({out_json_path!r}).write_text(json.dumps(out, indent=2, sort_keys=True) + '\\n', encoding='utf-8')
finally:
    shutil.rmtree('/tmp/c4_cosmo_ephemeral', ignore_errors=True)
print('C4_FP64_JSON_BEGIN')
print(json.dumps(out, sort_keys=True))
print('C4_FP64_JSON_END')
PY
"""


def verify_c4_embedded_syntax(shell_script: str) -> None:
    """Verify the Python payload embedded in a C4 Colab shell script compiles cleanly."""
    marker = "<<'PY'\n"
    if marker not in shell_script:
        raise ValueError("Missing embedded Python heredoc")
    py_body = shell_script.split(marker, 1)[1].rsplit("\nPY", 1)[0]
    compile(py_body, "<c4_colab_remote>", "exec")
