#!/usr/bin/env python3
"""Clean-Room Lattice Entanglement Instrument & Round 8 AREA Benchmark Suite.

Zero-dependency stdlib top level (`pyproject.toml` `dependencies = []`);
`numpy`, `scipy`, and `mpmath` are lazy-imported strictly inside numerical
functions so the core guards, geometry helpers, exact combinatorics, and
A2/A3/A4 verdict evaluators execute under pure Python >= 3.10 stdlib.

Epistemic contract (`KERNEL_AUTHORITY == 0`):
  Every number produced by this module is strictly `computed, not proved`.
  It never mints a Lean kernel proof.

Capabilities:
  1. Free bosons (harmonic lattices: covariance matrices X, P -> symmetric
     Cholesky L^T P L symplectic eigenvalues nu_k >= 1/2; plus general 2n x 2n
     Gaussian covariance matrices with q-p cross-correlations for quenched states).
  2. Free fermions (quadratic Hamiltonians & infinite-lattice correlation
     matrices C_A -> eigenvalues lambda_k in [0, 1], ground / thermal / excited /
     quenched states).
  3. 1D, 2D, 3D, and 4D geometries: boxes, Euclidean balls, and periodic /
     infinite-transverse slabs.
  4. Exact 2^d reflection-parity block-diagonalization for boxes and balls
     (plus axis-permutation degeneracy for isotropic cubes) and exact transverse
     momentum separation for slabs.
  5. Mandatory A1 4-check benchmark suite (1D gapless fermions, 3D massless
     boson plate + cubes, 2D free fermions vs Gioev-Klich quant-ph/0504151, and
     50-digit mpmath vs FP64 precision-cliff probe + fail-closed precision guard).
  6. Pre-registered pure-stdlib statistical verdict evaluators for A2, A3, A4,
     exact Motzkin/Dyck-Fredkin half-chain counting (arXiv:1408.1657), and
     fail-closed receipt validation.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import itertools
import json
import math
import os
import sys
import time
from typing import Any, Callable, Mapping, Sequence

from guards.pple_receipt import assert_zero_pii

SCHEMA_VERSION = "physproof-r8-area-instrument/v1"
KERNEL_AUTHORITY = 0
EPISTEMIC_LABEL = "computed_not_proved"

# Pre-registered A1-A4 gate thresholds
A1_CHECK1_MAX_REL_ERR = 0.01  # 1% on 1D gapless free-fermion c_log = 1/3
A1_CHECK3_MAX_REL_ERR = 0.03  # 3% on 2D free-fermion Gioev-Klich c_log
A1_CHECK4_TARGET_REL_ERR = 1e-8  # Precision-cliff definition: rel_err > 1e-8

A2_CI_LEVEL = 0.999
A2_MIN_NESTED_RANGES = 3
A2_DOUBLING_MAX_REL_CHANGE = 0.10
A2_MIN_DELTA_BIC = 2.0
A2_MAX_UPPER_SLOPE_DROP = 0.10
A2_MIN_TERMINAL_SLOPE_RATIO = 0.90

A3_MIN_METHODS = 3
A3_MIN_STARTS = 50
A3_MAX_REL_SPREAD = 0.05
A3_DEFAULT_BOUNDARY_TOL = 1e-3

A4_MIN_SPACINGS = 3
A4_MIN_DISTANCE_RATIO = 10.0
A4_MIN_R2 = 0.99
A4_MAX_SPACING_SPREAD = 0.10
A4_MAX_PREFACTOR_SPREAD = 0.15
A4_MAX_POINTWISE_SPREAD = 0.15
A4_MAX_W_DOUBLING_REL_CHANGE = 0.05
A4_MAX_TAIL_SLOPE_DRIFT = 0.25
A4_MIN_TOTAL_DECAY_FACTOR = 2.0
A4_FLOOR_BIC_REJECT_GAIN = 6.0
A4_MAX_BOX_SEPARATION_FRAC = 0.25

# Default fail-closed FP64 precision guard ceilings (calibrated by Check 4)
DEFAULT_MAX_REL_ERR = 1e-8
DEFAULT_BOSON_MAX_COND = 1e8
DEFAULT_FERMION_MAX_BOUNDARY_VIOL = 1e-10
DEFAULT_BOSON_MAX_SYMPL_VIOL = 1e-10
DEFAULT_FP64_EPS = 2.220446049250313e-16


class PrecisionCliffError(RuntimeError):
    """Raised fail-closed when IEEE-754 FP64 loses precision beyond guard limits."""


@dataclass(frozen=True)
class PrecisionGuardConfig:
    """Fail-closed FP64 precision-cliff guard thresholds."""

    max_rel_err: float = DEFAULT_MAX_REL_ERR
    boson_max_cond: float = DEFAULT_BOSON_MAX_COND
    boson_max_symplectic_violation: float = DEFAULT_BOSON_MAX_SYMPL_VIOL
    fermion_max_boundary_violation: float = DEFAULT_FERMION_MAX_BOUNDARY_VIOL
    min_entropy_for_rel_check: float = 1e-15


@dataclass(frozen=True)
class PrecisionDiagnostic:
    """Structured FP64 conditioning and error-budget diagnostic."""

    kind: str  # "boson" or "fermion"
    matrix_dim: int
    entropy: float
    cond_primary: float
    cond_secondary: float
    min_margin: float
    max_boundary_violation: float
    estimated_abs_err: float
    estimated_rel_err: float
    safe: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["reasons"] = list(self.reasons)
        return d


# =============================================================================
# 1. PURE-STDLIB STATISTICS (STUDENT-t QUANTILE & OLS) + PRECISION GUARDS
# =============================================================================


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-15
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) in pure Python stdlib."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t: float, dof: int) -> float:
    """Exact Student-t cumulative distribution function P(T <= t) for integer dof >= 1."""
    if dof < 1:
        raise ValueError(f"dof must be >= 1, got {dof}")
    if t == 0.0:
        return 0.5
    x = dof / (dof + t * t)
    ib = _reg_inc_beta(0.5 * dof, 0.5, x)
    if t > 0.0:
        return 1.0 - 0.5 * ib
    return 0.5 * ib


def student_t_ppf(p: float, dof: int) -> float:
    """Exact two-tail-ready Student-t quantile T_{p, dof} via monotone bisection."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must lie strictly in (0, 1), got {p}")
    if dof < 1:
        raise ValueError(f"dof must be >= 1, got {dof}")
    if abs(p - 0.5) < 1e-16:
        return 0.0
    if p < 0.5:
        return -student_t_ppf(1.0 - p, dof)
    lo = 0.0
    hi = 1.0
    while student_t_cdf(hi, dof) < p:
        hi *= 2.0
        if hi > 1e12:
            break
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, dof) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-13 * max(1.0, abs(mid)):
            break
    return 0.5 * (lo + hi)


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve small square linear system A x = b via Gaussian elimination with partial pivoting."""
    n = len(a)
    aug = [list(a[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-15:
            raise ValueError("Singular or rank-deficient design matrix in OLS")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= diag
        for r in range(n):
            if r != col:
                fac = aug[r][col]
                if fac != 0.0:
                    for j in range(col, n + 1):
                        aug[r][j] -= fac * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _invert_small_matrix(a: list[list[float]]) -> list[list[float]]:
    """Invert small p x p matrix using Gauss-Jordan elimination with partial pivoting."""
    n = len(a)
    aug = [list(a[i]) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-15:
            raise ValueError("Singular matrix in inversion")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        for j in range(col, 2 * n):
            aug[col][j] /= diag
        for r in range(n):
            if r != col:
                fac = aug[r][col]
                if fac != 0.0:
                    for j in range(col, 2 * n):
                        aug[r][j] -= fac * aug[col][j]
    return [row[n:] for row in aug]


def ols_fit(x_rows: Sequence[Sequence[float]], y_vals: Sequence[float]) -> dict[str, Any]:
    """Pure-stdlib Ordinary Least Squares with exact standard errors and R^2."""
    n = len(y_vals)
    if n == 0 or len(x_rows) != n:
        raise ValueError("x_rows and y_vals must have equal non-zero length")
    p = len(x_rows[0])
    if n <= p:
        raise ValueError(f"Insufficient degrees of freedom: n={n}, p={p}")
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for row, y in zip(x_rows, y_vals):
        if len(row) != p:
            raise ValueError("Inconsistent feature length in x_rows")
        for i in range(p):
            xi = float(row[i])
            xty[i] += xi * float(y)
            for j in range(p):
                xtx[i][j] += xi * float(row[j])
    beta = _solve_linear_system(xtx, xty)
    inv_xtx = _invert_small_matrix(xtx)
    preds = [sum(beta[j] * float(row[j]) for j in range(p)) for row in x_rows]
    resids = [float(y) - yh for y, yh in zip(y_vals, preds)]
    rss = sum(r * r for r in resids)
    y_mean = sum(float(y) for y in y_vals) / n
    tss = sum((float(y) - y_mean) ** 2 for y in y_vals)
    dof = n - p
    sigma2 = rss / dof
    se = [math.sqrt(max(0.0, sigma2 * inv_xtx[j][j])) for j in range(p)]
    r2 = 1.0 - (rss / tss) if tss > 0.0 else 1.0
    return {
        "beta": beta,
        "se": se,
        "rss": rss,
        "tss": tss,
        "r2": r2,
        "dof": dof,
        "n": n,
        "p": p,
        "residuals": resids,
        "predictions": preds,
    }


def check_boson_fp64_guard(
    *,
    matrix_dim: int,
    entropy: float,
    cond_x: float,
    cond_p: float,
    nu_values: Sequence[float],
    config: PrecisionGuardConfig = PrecisionGuardConfig(),
    fail_closed: bool = True,
) -> PrecisionDiagnostic:
    """Fail-closed FP64 precision-cliff guard for bosonic symplectic spectra.

    Estimates FP64 perturbation delta(nu^2) ~ eps * sqrt(cond_x * cond_p) * nu^2
    and propagates through |ds/d(nu^2)| = |ln((nu+1/2)/(nu-1/2))| / (2 nu),
    firing whenever conditioning, physicality (nu >= 1/2), or estimated relative
    error crosses the calibrated cliff threshold.
    """
    reasons: list[str] = []
    if not math.isfinite(entropy) or not math.isfinite(cond_x) or not math.isfinite(cond_p):
        reasons.append("non_finite_entropy_or_condition_number")

    min_nu = min((float(v) for v in nu_values), default=0.5)
    min_margin = min_nu - 0.5
    max_viol = max(0.0, 0.5 - min_nu)

    if max_viol > config.boson_max_symplectic_violation:
        reasons.append(
            f"symplectic_uncertainty_violated(max_viol={max_viol:.3e}>{config.boson_max_symplectic_violation:.3e})"
        )

    max_cond = max(float(cond_x), float(cond_p))
    if max_cond > config.boson_max_cond:
        reasons.append(
            f"boson_condition_number_cliff(max_cond={max_cond:.3e}>{config.boson_max_cond:.3e})"
        )

    # First-order FP64 backward-error propagation on M = L^T P L:
    # perturbation scale in lambda_k = nu_k^2 is O(eps * max(cond_x, cond_p) * lambda_max_scale)
    # Conservatively use eps * sqrt(dim) * max_cond * 0.25 for small eigenvalues near 1/4.
    est_abs_err = 0.0
    eig_noise = DEFAULT_FP64_EPS * math.sqrt(max(1, matrix_dim)) * max(1.0, max_cond)
    for v in nu_values:
        nu = max(0.5, float(v))
        delta = nu - 0.5
        d_nu = eig_noise * max(0.25, nu * nu) / (2.0 * nu)
        if delta <= 10.0 * d_nu:
            # Near nu = 1/2: s(1/2 + d) ~ d * (1 - ln d)
            d_eff = max(d_nu, 1e-300)
            est_abs_err += d_eff * (1.0 + abs(math.log(d_eff)))
        else:
            slope = math.log((nu + 0.5) / delta)
            est_abs_err += abs(slope) * d_nu

    denom = max(abs(entropy), config.min_entropy_for_rel_check)
    est_rel_err = est_abs_err / denom
    if est_rel_err > config.max_rel_err:
        reasons.append(
            f"boson_estimated_rel_err_exceeds_limit(est_rel_err={est_rel_err:.3e}>{config.max_rel_err:.3e})"
        )

    safe = len(reasons) == 0
    diag = PrecisionDiagnostic(
        kind="boson",
        matrix_dim=int(matrix_dim),
        entropy=float(entropy),
        cond_primary=float(cond_x),
        cond_secondary=float(cond_p),
        min_margin=float(min_margin),
        max_boundary_violation=float(max_viol),
        estimated_abs_err=float(est_abs_err),
        estimated_rel_err=float(est_rel_err),
        safe=safe,
        reasons=tuple(reasons),
    )
    if fail_closed and not safe:
        raise PrecisionCliffError(
            "FP64 bosonic precision cliff triggered: " + "; ".join(reasons)
        )
    return diag


def check_fermion_fp64_guard(
    *,
    matrix_dim: int,
    entropy: float,
    raw_eigenvalues: Sequence[float],
    config: PrecisionGuardConfig = PrecisionGuardConfig(),
    fail_closed: bool = True,
) -> PrecisionDiagnostic:
    """Fail-closed FP64 precision-cliff guard for fermionic correlation spectra.

    Checks spectrum containment in [0, 1] and estimates FP64 sensitivity of
    h(lambda) = -lambda ln lambda - (1-lambda) ln(1-lambda) near lambda in {0, 1},
    where |h'(lambda)| = |ln((1-lambda)/lambda)| diverges logarithmically and
    extreme gapped states drown tiny nonzero entropies in FP64 rounding noise.
    """
    reasons: list[str] = []
    if not math.isfinite(entropy):
        reasons.append("non_finite_entropy")

    max_viol = 0.0
    min_margin = 0.5
    eig_noise = DEFAULT_FP64_EPS * math.sqrt(max(1, matrix_dim))
    est_abs_err = 0.0
    for lam_raw in raw_eigenvalues:
        lam = float(lam_raw)
        if not math.isfinite(lam):
            reasons.append("non_finite_eigenvalue")
            continue
        viol = max(0.0, -lam, lam - 1.0)
        if viol > max_viol:
            max_viol = viol
        t = min(max(0.0, lam), max(0.0, 1.0 - lam))
        if t < min_margin:
            min_margin = t
        if t <= 10.0 * eig_noise:
            # Eigenvalue sits inside FP64 noise floor of 0 or 1
            d_eff = max(eig_noise, 1e-300)
            est_abs_err += d_eff * (1.0 + abs(math.log(d_eff)))
        else:
            slope = abs(math.log((1.0 - t) / t))
            est_abs_err += slope * eig_noise

    if max_viol > config.fermion_max_boundary_violation:
        reasons.append(
            f"fermion_spectrum_out_of_unit_interval(max_viol={max_viol:.3e}>{config.fermion_max_boundary_violation:.3e})"
        )

    denom = max(abs(entropy), config.min_entropy_for_rel_check)
    est_rel_err = est_abs_err / denom
    if est_rel_err > config.max_rel_err:
        reasons.append(
            f"fermion_estimated_rel_err_exceeds_limit(est_rel_err={est_rel_err:.3e}>{config.max_rel_err:.3e})"
        )

    # Effective condition indicator: 1 / max(min_margin, eps)
    cond_eff = 1.0 / max(min_margin, DEFAULT_FP64_EPS)
    safe = len(reasons) == 0
    diag = PrecisionDiagnostic(
        kind="fermion",
        matrix_dim=int(matrix_dim),
        entropy=float(entropy),
        cond_primary=float(cond_eff),
        cond_secondary=1.0,
        min_margin=float(min_margin),
        max_boundary_violation=float(max_viol),
        estimated_abs_err=float(est_abs_err),
        estimated_rel_err=float(est_rel_err),
        safe=safe,
        reasons=tuple(reasons),
    )
    if fail_closed and not safe:
        raise PrecisionCliffError(
            "FP64 fermionic precision cliff triggered: " + "; ".join(reasons)
        )
    return diag


# =============================================================================
# 2. PRE-REGISTERED STATISTICAL EVALUATORS FOR A2, A3, A4 + RECEIPT VALIDATOR
# =============================================================================


def _fit_best_bounded_area_null(L_all: Sequence[float], y_all: Sequence[float]) -> dict[str, Any]:
    """Fit competing bounded area-law saturation models to y(L) = S(L) / L^(d-1).

    Covers four physical bounded-asymptote families:
      1. Polynomial 1/L, 1/L^2 expansion (3D/2D free-boson cubes & boxes);
      2. Rational shifted saturation sigma - c / (L + L_0) with c >= 0;
      3. Exponential saturation sigma - c * exp(-L/xi) AND 1D gapped crossover
         sigma + c * ln(L / sqrt(L^2 + xi^2)) with c >= 0;
      4. Slow algebraic / inverse-log saturation sigma - c * L^(-p) and
         sigma - c / ln(L) with c >= 0.
    Returns the lowest-BIC bounded null model.
    """
    n = len(L_all)
    L_min, L_max = float(L_all[0]), float(L_all[-1])
    best: dict[str, Any] | None = None

    def consider(name: str, rss: float, k_params: int, sigma_est: float) -> None:
        nonlocal best
        bic = n * math.log(max(rss / n, 1e-30)) + k_params * math.log(n)
        if best is None or bic < best["bic"]:
            best = {
                "name": name,
                "rss": rss,
                "k": k_params,
                "bic": bic,
                "asymptote_sigma": sigma_est,
            }

    # Null 1: sigma + c1/L + c2/L^2 (3 params)
    if n >= 4:
        f_poly = ols_fit([[1.0, 1.0 / L, 1.0 / (L * L)] for L in L_all], y_all)
        consider("poly_inv_L2", f_poly["rss"], 3, f_poly["beta"][0])

    # Null 2: sigma - c / (L + L0), c >= 0 (3 params)
    l0_grid = [0.0] + [
        L_min * (2.0 ** (j / 2.0))
        for j in range(-4, 16)
        if L_min * (2.0 ** (j / 2.0)) <= 4.0 * L_max
    ]
    for l0 in l0_grid:
        f_rat = ols_fit([[1.0, -1.0 / (L + l0)] for L in L_all], y_all)
        if f_rat["beta"][1] >= 0.0:
            consider(f"rational_L0={l0:.3g}", f_rat["rss"], 3, f_rat["beta"][0])

    # Null 3a & 3b: exponential & gapped correlation-length crossover (3 params)
    xi_grid = [
        L_min * 0.25 * ((32.0 * L_max / max(L_min, 1e-12)) ** (j / 40.0))
        for j in range(41)
    ]
    for xi in xi_grid:
        f_exp = ols_fit([[1.0, -math.exp(-L / xi)] for L in L_all], y_all)
        if f_exp["beta"][1] >= 0.0:
            consider(f"exp_xi={xi:.3g}", f_exp["rss"], 3, f_exp["beta"][0])
        f_gap = ols_fit([[1.0, math.log(L / math.hypot(L, xi))] for L in L_all], y_all)
        if f_gap["beta"][1] >= 0.0:
            consider(f"gapped_crossover_xi={xi:.3g}", f_gap["rss"], 3, f_gap["beta"][0])

    # Null 4a: sigma - c * L^(-p), c >= 0 (3 params)
    for p_exp in (0.15, 0.2, 0.25, 0.35, 0.5, 0.75, 1.0):
        f_pow = ols_fit([[1.0, -(L ** (-p_exp))] for L in L_all], y_all)
        if f_pow["beta"][1] >= 0.0:
            consider(f"inv_pow_p={p_exp}", f_pow["rss"], 3, f_pow["beta"][0])

    # Null 4b: sigma - c / ln(L), c >= 0 (2 params)
    if L_min > 1.0:
        f_invlog = ols_fit([[1.0, -1.0 / math.log(L)] for L in L_all], y_all)
        if f_invlog["beta"][1] >= 0.0:
            consider("inv_log", f_invlog["rss"], 2, f_invlog["beta"][0])

    # Fallback constant area law (1 param)
    y_mean = sum(y_all) / n
    rss_const = sum((y - y_mean) ** 2 for y in y_all)
    consider("constant_area", rss_const, 1, y_mean)
    assert best is not None
    return best


def evaluate_a2_area_break(
    sizes: Sequence[float],
    entropies: Sequence[float],
    *,
    dimension: int = 2,
    growth_fn: Callable[[float], float] | None = None,
    nested_ranges: Sequence[tuple[int, int]] | None = None,
    include_subleading_inv_l: bool = False,
    growth_exponent_pre_registered: bool = True,
    ci_level: float = A2_CI_LEVEL,
    max_doubling_rel_change: float = A2_DOUBLING_MAX_REL_CHANGE,
    min_delta_bic: float = A2_MIN_DELTA_BIC,
    max_upper_slope_drop: float = A2_MAX_UPPER_SLOPE_DROP,
    min_terminal_slope_ratio: float = A2_MIN_TERMINAL_SLOPE_RATIO,
) -> dict[str, Any]:
    """Pre-registered A2 verdict evaluator ("growth seen up to size L").

    Fits S(L) / L^(d-1) = c_area + c_grow * g(L) [+ c_sub / L] over >= 3
    strictly nested size ranges R_1 < R_2 < R_3 AND checks against bounded
    area-law saturation models plus disjoint upper-half slope stability.
    Declares `f"growth seen up to size {max_L}"` ONLY IF ALL hold:
      1. `growth_exponent_pre_registered` is True (no in-sample tuning of g(L));
      2. At least 3 strictly nested size ranges exist, each with dof >= 2, and
         the two-sided 99.9% Student-t CI of c_grow strictly excludes 0 (> 0)
         in ALL 3 nested ranges;
      3. Max size doubles across the nested stability pair AND
         |c_grow(full) - c_grow(half)| / |c_grow(full)| < 10%;
      4. Disjoint upper-half stability: the slope on the upper half (L > L_max/2,
         or top >= 3 points) stays strictly positive, does not drop by more than
         `max_upper_slope_drop` (10%) relative to the lower half, and the terminal
         local secant slope Delta(y)/Delta(g) stays >= `min_terminal_slope_ratio`
         (90%) of the midpoint secant slope;
      5. Competing bounded area-law null rejection: the growing model decisively
         outperforms all bounded saturation nulls (polynomial 1/L^2, rational
         1/(L+L_0), exponential e^(-L/xi), gapped crossover, inverse power L^-p,
         and 1/ln L) with delta_BIC >= `min_delta_bic` (2.0) and lower RSS.
    Otherwise declares `f"no growth above area seen up to size {max_L}"`.

    Finite-size wording rule (2027-01-01 amendment): a gapped chain with tiny
    gap 1e-4 (which obeys the area law asymptotically) looks like growth on
    L = 8..128, so finite numerical runs NEVER declare bare "breaks the area
    rule" — only a formal Lean theorem proves an asymptotic break.
    """
    if len(sizes) != len(entropies) or len(sizes) < 6:
        raise ValueError("Need at least 6 matched (size, entropy) points for A2 evaluation")
    if dimension < 1:
        raise ValueError(f"dimension must be >= 1, got {dimension}")

    paired = sorted((float(L), float(S)) for L, S in zip(sizes, entropies))
    L_all = [p[0] for p in paired]
    S_all = [p[1] for p in paired]
    if any(L <= 0.0 for L in L_all):
        raise ValueError("All sizes L must be strictly positive")

    max_L = L_all[-1]
    max_L_label = str(int(max_L)) if abs(max_L - round(max_L)) < 1e-12 else f"{max_L:g}"
    g_fn = growth_fn if growth_fn is not None else math.log

    n = len(L_all)
    if nested_ranges is None:
        min_pts = 5 if include_subleading_inv_l else 4
        half_target = max_L / 2.0
        half_candidates = [i + 1 for i, L in enumerate(L_all) if L <= half_target * (1.0 + 1e-12)]
        end_1 = max((c for c in half_candidates if c >= min_pts), default=min_pts)
        if end_1 >= n - 1:
            end_1 = max(min_pts, n - 2)
        end_2 = max(end_1 + 1, (end_1 + n) // 2)
        if end_2 >= n:
            end_2 = n - 1
        ranges: list[tuple[int, int]] = [(0, end_1), (0, end_2), (0, n)]
    else:
        ranges = [(int(a), int(b)) for a, b in nested_ranges]

    failure_reasons: list[str] = []
    if not growth_exponent_pre_registered:
        failure_reasons.append("growth_exponent_not_pre_registered")

    if len(ranges) < A2_MIN_NESTED_RANGES:
        failure_reasons.append(f"fewer_than_{A2_MIN_NESTED_RANGES}_nested_ranges")

    for idx in range(len(ranges) - 1):
        a0, b0 = ranges[idx]
        a1, b1 = ranges[idx + 1]
        if not (0 <= a1 <= a0 < b0 <= b1 <= n and (a1 < a0 or b0 < b1)):
            failure_reasons.append(f"ranges_not_strictly_nested_at_{idx}")

    range_reports: list[dict[str, Any]] = []
    for idx, (a, b) in enumerate(ranges):
        sub_L = L_all[a:b]
        sub_S = S_all[a:b]
        p_cols = 3 if include_subleading_inv_l else 2
        if len(sub_L) - p_cols < 2:
            failure_reasons.append(f"range_{idx}_insufficient_dof")
            range_reports.append(
                {"range_index": idx, "slice": [a, b], "max_size": sub_L[-1] if sub_L else 0.0, "valid": False}
            )
            continue
        y_area = [S / (L ** (dimension - 1)) for L, S in zip(sub_L, sub_S)]
        if include_subleading_inv_l:
            x_rows = [[1.0, g_fn(L), 1.0 / L] for L in sub_L]
        else:
            x_rows = [[1.0, g_fn(L)] for L in sub_L]
        fit = ols_fit(x_rows, y_area)
        c_grow = fit["beta"][1]
        se_grow = fit["se"][1]
        t_crit = student_t_ppf(0.5 + 0.5 * ci_level, fit["dof"])
        ci_low = c_grow - t_crit * se_grow
        ci_high = c_grow + t_crit * se_grow
        excludes_zero = ci_low > 0.0
        if not excludes_zero:
            failure_reasons.append(f"range_{idx}_ci_includes_zero_or_nonpositive")
        range_reports.append(
            {
                "range_index": idx,
                "slice": [a, b],
                "n_points": len(sub_L),
                "min_size": sub_L[0],
                "max_size": sub_L[-1],
                "c_area": fit["beta"][0],
                "c_grow": c_grow,
                "se_grow": se_grow,
                "dof": fit["dof"],
                "t_crit": t_crit,
                "ci_level": ci_level,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "r2": fit["r2"],
                "rss": fit["rss"],
                "ci_excludes_zero_positive": excludes_zero,
                "valid": True,
            }
        )

    # Doubling stability check across nested ranges
    doubling_ok = False
    doubling_rel_change = float("inf")
    doubling_pair: list[int] | None = None
    valid_reports = [r for r in range_reports if r.get("valid")]
    if len(valid_reports) >= 2:
        full_r = valid_reports[-1]
        half_candidates = [
            r for r in valid_reports[:-1] if r["max_size"] * 2.0 <= full_r["max_size"] * (1.0 + 1e-12)
        ]
        if not half_candidates:
            failure_reasons.append("max_size_does_not_double_across_nested_ranges")
        else:
            half_r = half_candidates[-1]
            doubling_pair = [half_r["range_index"], full_r["range_index"]]
            denom = abs(full_r["c_grow"])
            if denom <= 0.0:
                doubling_rel_change = float("inf")
                failure_reasons.append("zero_full_growth_coefficient")
            else:
                doubling_rel_change = abs(full_r["c_grow"] - half_r["c_grow"]) / denom
                doubling_ok = doubling_rel_change < max_doubling_rel_change
                if not doubling_ok:
                    failure_reasons.append(
                        f"doubling_drift_exceeds_limit({doubling_rel_change:.4f}>={max_doubling_rel_change:.4f})"
                    )
    else:
        failure_reasons.append("insufficient_valid_ranges_for_doubling_check")

    # Disjoint upper-half vs lower-half stability + local finite-difference slope check
    y_all = [S / (L ** (dimension - 1)) for L, S in zip(L_all, S_all)]
    g_all = [g_fn(L) for L in L_all]
    split_L = max_L / 2.0
    lo_idx = [i for i, L in enumerate(L_all) if L <= split_L * (1.0 + 1e-12)]
    hi_idx = [i for i, L in enumerate(L_all) if L > split_L * (1.0 + 1e-12)]
    if len(hi_idx) < 3:
        hi_idx = list(range(max(0, n - 3), n))
    if len(lo_idx) < 3:
        lo_idx = list(range(0, min(3, n)))

    fit_lo = ols_fit([[1.0, g_all[i]] for i in lo_idx], [y_all[i] for i in lo_idx])
    fit_hi = ols_fit([[1.0, g_all[i]] for i in hi_idx], [y_all[i] for i in hi_idx])
    b_lo = fit_lo["beta"][1]
    b_hi = fit_hi["beta"][1]
    fit_full_grow = ols_fit(
        [[1.0, g_all[i], 1.0 / L_all[i]] if include_subleading_inv_l else [1.0, g_all[i]] for i in range(n)],
        y_all,
    )
    b_full = fit_full_grow["beta"][1]
    if b_hi <= 0.0:
        failure_reasons.append(f"upper_half_slope_nonpositive({b_hi:.4e})")
    upper_slope_drop = (b_lo - b_hi) / max(abs(b_full), abs(b_lo), 1e-30)
    if upper_slope_drop > max_upper_slope_drop:
        failure_reasons.append(
            f"upper_half_slope_collapse(drop={upper_slope_drop:.4f}>{max_upper_slope_drop:.4f})"
        )

    secant_slopes = [
        (y_all[i + 1] - y_all[i]) / (g_all[i + 1] - g_all[i])
        for i in range(n - 1)
        if abs(g_all[i + 1] - g_all[i]) > 1e-15
    ]
    mid_slope = secant_slopes[len(secant_slopes) // 2] if secant_slopes else 0.0
    last_slope = secant_slopes[-1] if secant_slopes else 0.0
    terminal_slope_ratio = (last_slope / mid_slope) if mid_slope > 0.0 else 0.0
    if last_slope <= 0.0 or terminal_slope_ratio < min_terminal_slope_ratio:
        failure_reasons.append(
            f"terminal_local_slope_collapse(ratio={terminal_slope_ratio:.4f}<{min_terminal_slope_ratio:.4f})"
        )

    # Competing bounded area-law null model comparison (RSS & BIC)
    k_grow = 3 if include_subleading_inv_l else 2
    rss_grow = fit_full_grow["rss"]
    bic_grow = n * math.log(max(rss_grow / n, 1e-30)) + k_grow * math.log(n)
    best_null = _fit_best_bounded_area_null(L_all, y_all)
    delta_bic = best_null["bic"] - bic_grow
    if delta_bic < min_delta_bic:
        failure_reasons.append(
            f"bounded_area_null_not_rejected(delta_bic={delta_bic:.2f}<{min_delta_bic:.2f},null={best_null['name']})"
        )

    all_ci_pass = len(valid_reports) >= A2_MIN_NESTED_RANGES and all(
        r["ci_excludes_zero_positive"] for r in valid_reports
    )
    growth_seen = (len(failure_reasons) == 0) and all_ci_pass and doubling_ok
    verdict = (
        f"growth seen up to size {max_L_label}"
        if growth_seen
        else f"no growth above area seen up to size {max_L_label}"
    )
    return {
        "criterion": "A2",
        "epistemic_label": EPISTEMIC_LABEL,
        "kernel_authority": KERNEL_AUTHORITY,
        "dimension": dimension,
        "max_size": max_L,
        "ci_level": ci_level,
        "max_doubling_rel_change": max_doubling_rel_change,
        "growth_exponent_pre_registered": growth_exponent_pre_registered,
        "nested_ranges": range_reports,
        "doubling_pair": doubling_pair,
        "doubling_rel_change": doubling_rel_change,
        "doubling_ok": doubling_ok,
        "upper_half_slope": b_hi,
        "lower_half_slope": b_lo,
        "upper_slope_drop": upper_slope_drop,
        "terminal_slope_ratio": terminal_slope_ratio,
        "bounded_null_best": best_null,
        "growing_model_bic": bic_grow,
        "growing_model_rss": rss_grow,
        "delta_bic_vs_bounded_null": delta_bic,
        "all_ci_exclude_zero": all_ci_pass,
        "growth_seen": growth_seen,
        "breaks_area_rule": growth_seen,
        "verdict": verdict,
        "failure_reasons": failure_reasons,
    }


def _audit_a3_param_bound(
    method_name: str,
    param_label: str,
    val: Any,
    lo_raw: Any,
    hi_raw: Any,
    boundary_tol: float,
    failure_reasons: list[str],
    m_hits: list[str],
) -> None:
    """Audit one A3 parameter against [lo, hi]: infeasible -> constraint_violated, boundary -> m_hits."""
    lo, hi = float(lo_raw), float(hi_raw)
    fv = float(val)
    if (not math.isfinite(lo)) or (not math.isfinite(hi)) or lo > hi:
        failure_reasons.append(f"method_{method_name}_constraint_violated(invalid_bounds_{param_label})")
        return
    span = max(abs(hi - lo), 1e-12)
    if (not math.isfinite(fv)) or fv < lo - boundary_tol * span or fv > hi + boundary_tol * span:
        failure_reasons.append(
            f"method_{method_name}_constraint_violated({param_label}={fv:g} outside [{lo:g},{hi:g}])"
        )
    elif fv <= lo + boundary_tol * span or fv >= hi - boundary_tol * span:
        m_hits.append(f"{method_name}:{param_label}={fv:g} in [{lo:g},{hi:g}]")


def evaluate_a3_largest_found(
    method_results: Mapping[str, Mapping[str, Any]],
    *,
    min_methods: int = A3_MIN_METHODS,
    min_starts: int = A3_MIN_STARTS,
    max_rel_spread: float = A3_MAX_REL_SPREAD,
    bounds: Mapping[str, tuple[float, float]] | Sequence[tuple[float, float]] | None = None,
    boundary_tol: float = A3_DEFAULT_BOUNDARY_TOL,
    min_distinct_starts: int = 5,
    require_boundary_audit: bool = True,
) -> dict[str, Any]:
    """Pre-registered A3 verdict evaluator ("largest found" vs "boundary_limited").

    Enforces Round 7 ENGINE-2 boundary-hit discipline fail-closed alongside A3:
      1. >= 3 distinct search methods, each run from >= 50 non-degenerate starts;
      2. When `require_boundary_audit=True` (default), EVERY method MUST supply
         `bounds`, `best_params`, `uv_cap_ratio`, explicit `precision_safe=True`,
         and start-diversity evidence (`values` or `start_points`) — missing
         metadata fails closed as `"unconfirmed_search"`;
      3. Exact key/length parity between `best_params` and `bounds` (missing or
         extra parameter keys fail closed as `"unconfirmed_search"`);
      4. Strictly infeasible solutions (`fv < lo - tol*span`, `fv > hi + tol*span`,
         or `uv_cap_ratio > 1 + tol`) fail closed as `"unconfirmed_search"` with
         reason `"constraint_violated"` (NEVER `"boundary_limited"`);
      5. Feasible optima agreeing within 5% where ANY parameter or UV ratio sits
         within `boundary_tol` of a bound return `"boundary_limited"` (`verified=False`);
      6. Interior feasible optima passing all checks return `"largest found"` (`verified=True`).

    Note (2027-01-01 plan amendment): in 1D, scaling any trial coupling shape up
    to the coupling/UV cap increases entropy, so A3 terminates as
    `"boundary_limited"`; the primary A3 deliverable sweeps the coupling cap at
    0.5x, 1x, and 2x crossed with the spectral-gap ladder alongside this audit.
    """
    failure_reasons: list[str] = []
    boundary_hits: list[str] = []
    if len(method_results) < min_methods:
        failure_reasons.append(f"fewer_than_{min_methods}_search_methods({len(method_results)})")

    summaries: dict[str, dict[str, Any]] = {}
    bests: list[float] = []
    for name, rec in sorted(method_results.items()):
        has_values = "values" in rec and rec["values"] is not None
        has_start_points = "start_points" in rec and rec["start_points"] is not None
        if has_values:
            vals = [float(v) for v in rec["values"]]
            n_starts = len(vals)
            best = max(vals) if vals else float("nan")
            distinct_vals = len({round(v, 12) for v in vals if math.isfinite(v)})
            if n_starts >= min_starts and distinct_vals < min(min_distinct_starts, n_starts):
                failure_reasons.append(
                    f"method_{name}_degenerate_starts(distinct={distinct_vals}<{min_distinct_starts})"
                )
        else:
            n_starts = int(rec.get("n_starts", 0))
            best = float(rec.get("best_value", float("nan")))

        if has_start_points:
            pts = [tuple(round(float(x), 12) for x in pt) for pt in rec["start_points"]]
            if len(set(pts)) < min(min_distinct_starts, len(pts)):
                failure_reasons.append(f"method_{name}_duplicate_start_points")

        if n_starts < min_starts:
            failure_reasons.append(f"method_{name}_insufficient_starts({n_starts}<{min_starts})")
        if not math.isfinite(best) or best <= 0.0:
            failure_reasons.append(f"method_{name}_nonpositive_or_nonfinite_best({best})")
        else:
            bests.append(best)

        b_params = rec.get("best_params")
        m_bounds = rec.get("bounds", bounds)
        uv_ratio = rec.get("uv_cap_ratio")
        prec_safe = rec.get("precision_safe")

        if require_boundary_audit:
            if not (has_values or has_start_points):
                failure_reasons.append(f"method_{name}_missing_start_diversity_record")
            if m_bounds is None:
                failure_reasons.append(f"method_{name}_missing_bounds")
            if b_params is None:
                failure_reasons.append(f"method_{name}_missing_best_params")
            if uv_ratio is None or not math.isfinite(float(uv_ratio)):
                failure_reasons.append(f"method_{name}_missing_or_nonfinite_uv_cap_ratio")
            if prec_safe is not True:
                failure_reasons.append(f"method_{name}_precision_safe_not_explicitly_true")
        elif prec_safe is False:
            failure_reasons.append(f"method_{name}_precision_guard_failed")

        # Feasibility & boundary-hit detection (box bounds, explicit boundary_active, UV cap)
        m_hits: list[str] = []
        if bool(rec.get("boundary_active", False)):
            m_hits.append(f"{name}:boundary_active")
        if uv_ratio is not None and math.isfinite(float(uv_ratio)):
            uv_f = float(uv_ratio)
            if uv_f < 0.0 or uv_f > 1.0 + boundary_tol:
                failure_reasons.append(f"method_{name}_constraint_violated(uv_cap_ratio={uv_f:.6f})")
            elif uv_f >= 1.0 - boundary_tol:
                m_hits.append(f"{name}:uv_cap_ratio={uv_f:.6f}")

        if b_params is not None and m_bounds is not None:
            if isinstance(b_params, Mapping) and isinstance(m_bounds, Mapping):
                if set(b_params.keys()) != set(m_bounds.keys()):
                    failure_reasons.append(
                        f"method_{name}_param_bounds_key_mismatch(params={sorted(b_params.keys())},bounds={sorted(m_bounds.keys())})"
                    )
                else:
                    for k, val in b_params.items():
                        _audit_a3_param_bound(
                            name, str(k), val, m_bounds[k][0], m_bounds[k][1],
                            boundary_tol, failure_reasons, m_hits,
                        )
            elif (
                isinstance(b_params, Sequence)
                and not isinstance(b_params, (str, bytes))
                and isinstance(m_bounds, Sequence)
                and not isinstance(m_bounds, (str, bytes))
            ):
                if len(b_params) != len(m_bounds):
                    failure_reasons.append(
                        f"method_{name}_param_bounds_length_mismatch({len(b_params)}!={len(m_bounds)})"
                    )
                else:
                    for idx, (val, bnd) in enumerate(zip(b_params, m_bounds)):
                        _audit_a3_param_bound(
                            name, f"p[{idx}]", val, bnd[0], bnd[1],
                            boundary_tol, failure_reasons, m_hits,
                        )
            else:
                failure_reasons.append(f"method_{name}_param_bounds_type_mismatch")
        boundary_hits.extend(m_hits)

        summaries[name] = {
            "n_starts": n_starts,
            "best_value": best,
            "boundary_hits": m_hits,
            "precision_safe": bool(prec_safe is True),
        }

    if len(bests) >= 2:
        v_max = max(bests)
        v_min = min(bests)
        rel_spread = (v_max - v_min) / v_max
        if rel_spread > max_rel_spread:
            failure_reasons.append(
                f"method_spread_exceeds_limit({rel_spread:.4f}>{max_rel_spread:.4f})"
            )
    else:
        v_max = bests[0] if bests else float("nan")
        v_min = v_max
        rel_spread = float("inf")
        failure_reasons.append("insufficient_valid_methods_for_agreement")

    boundary_limited = False
    if boundary_hits:
        boundary_limited = True
        failure_reasons.append(f"optimum_on_search_or_uv_boundary({', '.join(boundary_hits[:4])})")

    verified = (len(failure_reasons) == 0) and (not boundary_limited)
    if verified:
        verdict = "largest found"
    elif boundary_limited and all(
        r.startswith("optimum_on_search_or_uv_boundary") for r in failure_reasons
    ):
        verdict = "boundary_limited"
    else:
        verdict = "unconfirmed_search"

    return {
        "criterion": "A3",
        "epistemic_label": EPISTEMIC_LABEL,
        "kernel_authority": KERNEL_AUTHORITY,
        "n_methods": len(method_results),
        "min_methods_required": min_methods,
        "min_starts_required": min_starts,
        "max_rel_spread_allowed": max_rel_spread,
        "methods": summaries,
        "consensus_max": v_max,
        "consensus_min": v_min,
        "rel_spread": rel_spread,
        "boundary_limited": boundary_limited,
        "boundary_hits": boundary_hits,
        "verified": verified,
        "verdict": verdict,
        "failure_reasons": failure_reasons,
    }


def _interp_log_eta(d_sorted: Sequence[float], e_sorted: Sequence[float], d_query: float) -> float:
    """Log-log linear interpolation of eta(d) inside [d_sorted[0], d_sorted[-1]]."""
    if d_query <= d_sorted[0]:
        return float(e_sorted[0])
    if d_query >= d_sorted[-1]:
        return float(e_sorted[-1])
    for i in range(len(d_sorted) - 1):
        d0, d1 = d_sorted[i], d_sorted[i + 1]
        if d0 <= d_query <= d1:
            t = (math.log(d_query) - math.log(d0)) / max(math.log(d1) - math.log(d0), 1e-30)
            return math.exp((1.0 - t) * math.log(e_sorted[i]) + t * math.log(e_sorted[i + 1]))
    return float(e_sorted[-1])


def evaluate_a4_share_fades(
    spacing_series: Mapping[str, Mapping[str, Any]],
    *,
    decay_law: str = "power_law",
    min_spacings: int = A4_MIN_SPACINGS,
    min_distance_ratio: float = A4_MIN_DISTANCE_RATIO,
    min_r2: float = A4_MIN_R2,
    max_spacing_spread: float = A4_MAX_SPACING_SPREAD,
    max_prefactor_spread: float = A4_MAX_PREFACTOR_SPREAD,
    max_pointwise_spread: float = A4_MAX_POINTWISE_SPREAD,
    require_thickness_saturation: bool = True,
    max_w_doubling_rel_change: float = A4_MAX_W_DOUBLING_REL_CHANGE,
    max_tail_slope_drift: float = A4_MAX_TAIL_SLOPE_DRIFT,
    min_total_decay_factor: float = A4_MIN_TOTAL_DECAY_FACTOR,
    min_floor_bic_gain: float = A4_FLOOR_BIC_REJECT_GAIN,
    max_box_separation_frac: float = A4_MAX_BOX_SEPARATION_FRAC,
) -> dict[str, Any]:
    """Pre-registered A4 verdict evaluator ("fades").

    Verifies ALL of the following fail-closed requirements:
      1. >= 3 distinct positive numeric lattice spacings (a_1 > a_2 > a_3);
      2. Common overlapping physical distance window across ALL spacings spans
         >= 10x (common_d_max / common_d_min >= 10.0);
      3. Thickness saturation (`w -> 2w` check): if `require_thickness_saturation`
         is True, every spacing provides `w_doubling_checks` showing <= 5% change
         under slab thickness doubling (rejects 3D Fermi surfaces whose slab MI
         grows as ln(w/d) with w!);
      4. Periodic box wrap-around guard: when `box_length` is given, enforces
         max(distances) <= 0.25 * box_length;
      5. Non-zero floor rejection: upper-half tail slope agrees within 25% of
         full-range decay parameter, total decay factor >= 2x, and a positive
         floor model c_0 + C f(d) does NOT beat the zero-floor decay model by
         BIC > `min_floor_bic_gain` (6.0);
      6. Continuum convergence across spacings: decay parameter spread <= 10%,
         continuum prefactor C spread <= 15%, and pointwise eta_a(d) spread on
         the common overlapping window <= 15%.
    """
    if decay_law not in ("power_law", "exponential"):
        raise ValueError(f"Unsupported decay_law {decay_law!r}; use 'power_law' or 'exponential'")

    failure_reasons: list[str] = []
    if len(spacing_series) < min_spacings:
        failure_reasons.append(f"fewer_than_{min_spacings}_lattice_spacings({len(spacing_series)})")

    per_spacing: dict[str, dict[str, Any]] = {}
    decay_params: list[float] = []
    prefactors: list[float] = []
    numeric_spacings: list[float] = []
    valid_curves: list[tuple[list[float], list[float]]] = []

    for label, rec in sorted(spacing_series.items()):
        # Distinct numeric spacing verification
        sp_val = rec.get("spacing")
        if sp_val is None or not math.isfinite(float(sp_val)) or float(sp_val) <= 0.0:
            failure_reasons.append(f"spacing_{label}_missing_or_nonpositive_numeric_spacing")
        else:
            numeric_spacings.append(float(sp_val))

        dists = [float(x) for x in rec.get("distances", ())]
        etas = [float(y) for y in rec.get("eta", ())]
        if len(dists) != len(etas) or len(dists) < 4:
            failure_reasons.append(f"spacing_{label}_insufficient_points")
            per_spacing[label] = {"valid": False}
            continue
        pts = sorted(zip(dists, etas))
        d_sorted = [p[0] for p in pts]
        e_sorted = [p[1] for p in pts]
        if any(d <= 0.0 for d in d_sorted) or any(e <= 0.0 for e in e_sorted):
            failure_reasons.append(f"spacing_{label}_nonpositive_distance_or_eta")
            per_spacing[label] = {"valid": False}
            continue

        # Periodic-box wrap-around guard
        box_len = rec.get("box_length")
        if box_len is not None and d_sorted[-1] > max_box_separation_frac * float(box_len) * (1.0 + 1e-12):
            failure_reasons.append(
                f"spacing_{label}_periodic_box_wraparound_risk({d_sorted[-1]:.3g}>{max_box_separation_frac*float(box_len):.3g})"
            )

        # Slab thickness doubling saturation check (blocks non-fading 3D Fermi surfaces)
        w_checks = rec.get("w_doubling_checks")
        max_w_change = 0.0
        if require_thickness_saturation:
            if not w_checks:
                failure_reasons.append(f"spacing_{label}_missing_thickness_saturation_check")
            else:
                for chk in w_checks:
                    ew = float(chk["eta_w"])
                    e2w = float(chk["eta_2w"])
                    w_rel_change = abs(e2w - ew) / max(abs(e2w), abs(ew), 1e-30)
                    if w_rel_change > max_w_change:
                        max_w_change = w_rel_change
                    if w_rel_change > max_w_doubling_rel_change:
                        failure_reasons.append(
                            f"spacing_{label}_thickness_not_saturated(rel_change={w_rel_change:.4f}>{max_w_doubling_rel_change:.4f})"
                        )

        dist_ratio = d_sorted[-1] / d_sorted[0]
        if dist_ratio < min_distance_ratio:
            failure_reasons.append(
                f"spacing_{label}_distance_ratio_below_limit({dist_ratio:.3f}<{min_distance_ratio:.3f})"
            )

        log_e = [math.log(e) for e in e_sorted]
        x_rows = [[1.0, -math.log(d)] for d in d_sorted] if decay_law == "power_law" else [[1.0, -d] for d in d_sorted]
        fit = ols_fit(x_rows, log_e)
        param = fit["beta"][1]
        prefactor = math.exp(fit["beta"][0])
        r2 = fit["r2"]
        total_decay = e_sorted[0] / e_sorted[-1]
        if param <= 0.0:
            failure_reasons.append(f"spacing_{label}_nonpositive_decay_param({param:.4f})")
        if r2 < min_r2:
            failure_reasons.append(f"spacing_{label}_r2_below_limit({r2:.5f}<{min_r2:.5f})")
        if not (e_sorted[-1] < e_sorted[0]) or total_decay < min_total_decay_factor:
            failure_reasons.append(
                f"spacing_{label}_insufficient_total_decay({total_decay:.3f}<{min_total_decay_factor:.3f})"
            )

        # Upper-half tail slope consistency (detects non-zero floor bending tail flat)
        n_pts = len(d_sorted)
        hi_start = min(n_pts - 3, n_pts // 2)
        fit_tail = ols_fit(x_rows[hi_start:], log_e[hi_start:])
        tail_param = fit_tail["beta"][1]
        tail_drift = abs(tail_param - param) / max(abs(param), 1e-30)
        if tail_param <= 0.0 or tail_drift > max_tail_slope_drift:
            failure_reasons.append(
                f"spacing_{label}_tail_slope_collapse(tail={tail_param:.4f},full={param:.4f},drift={tail_drift:.3f})"
            )

        # Competing positive-floor model: eta(d) = c_0 + C * f(d), c_0 > 0
        bic_zero = n_pts * math.log(max(fit["rss"] / n_pts, 1e-30)) + 2.0 * math.log(n_pts)
        e_min = min(e_sorted)
        best_floor_bic = bic_zero
        best_floor_c0 = 0.0
        for frac in (0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 0.95):
            c0 = frac * e_min
            shifted = [e - c0 for e in e_sorted]
            if any(v <= 0.0 for v in shifted):
                continue
            f_sh = ols_fit(x_rows, [math.log(v) for v in shifted])
            if f_sh["beta"][1] <= 0.0:
                continue
            c_sh = math.exp(f_sh["beta"][0])
            p_sh = f_sh["beta"][1]
            rss_log_floor = 0.0
            for d_v, le_v in zip(d_sorted, log_e):
                pred = c0 + c_sh * ((d_v ** (-p_sh)) if decay_law == "power_law" else math.exp(-p_sh * d_v))
                rss_log_floor += (le_v - math.log(max(pred, 1e-300))) ** 2
            bic_floor = n_pts * math.log(max(rss_log_floor / n_pts, 1e-30)) + 3.0 * math.log(n_pts)
            if bic_floor < best_floor_bic:
                best_floor_bic = bic_floor
                best_floor_c0 = c0
        floor_bic_gain = bic_zero - best_floor_bic
        if floor_bic_gain > min_floor_bic_gain:
            failure_reasons.append(
                f"spacing_{label}_nonzero_floor_detected(c0={best_floor_c0:.3e},bic_gain={floor_bic_gain:.2f})"
            )

        decay_params.append(param)
        prefactors.append(prefactor)
        valid_curves.append((d_sorted, e_sorted))
        per_spacing[label] = {
            "valid": True,
            "spacing": float(sp_val) if sp_val is not None else None,
            "n_points": n_pts,
            "min_distance": d_sorted[0],
            "max_distance": d_sorted[-1],
            "distance_ratio": dist_ratio,
            "prefactor": prefactor,
            "decay_param": param,
            "decay_param_se": fit["se"][1],
            "tail_decay_param": tail_param,
            "tail_drift": tail_drift,
            "floor_bic_gain": floor_bic_gain,
            "max_w_doubling_rel_change": max_w_change,
            "r2": r2,
        }

    # Verify >= min_spacings strictly distinct numeric spacings
    distinct_spacings = len({round(a, 12) for a in numeric_spacings})
    if distinct_spacings < min_spacings:
        failure_reasons.append(
            f"fewer_than_{min_spacings}_distinct_numeric_spacings({distinct_spacings})"
        )

    # Common overlapping physical distance window across ALL spacings
    common_d_min = max((c[0][0] for c in valid_curves), default=0.0)
    common_d_max = min((c[0][-1] for c in valid_curves), default=0.0)
    common_distance_ratio = (common_d_max / common_d_min) if (common_d_min > 0.0 and common_d_max > common_d_min) else 0.0
    if len(valid_curves) >= min_spacings and common_distance_ratio < min_distance_ratio:
        failure_reasons.append(
            f"common_distance_window_below_limit({common_distance_ratio:.3f}<{min_distance_ratio:.3f})"
        )

    # Cross-spacing exponent, prefactor, and pointwise eta_a(d) convergence
    if len(decay_params) >= min_spacings and max(decay_params) > 0.0:
        param_spread = (max(decay_params) - min(decay_params)) / max(decay_params)
        if param_spread > max_spacing_spread:
            failure_reasons.append(
                f"cross_spacing_decay_spread_exceeds_limit({param_spread:.4f}>{max_spacing_spread:.4f})"
            )
    else:
        param_spread = float("inf")
        failure_reasons.append("insufficient_valid_spacings_for_consistency")

    if len(prefactors) >= min_spacings and max(prefactors) > 0.0:
        prefactor_spread = (max(prefactors) - min(prefactors)) / max(prefactors)
        if prefactor_spread > max_prefactor_spread:
            failure_reasons.append(
                f"cross_spacing_prefactor_spread_exceeds_limit({prefactor_spread:.4f}>{max_prefactor_spread:.4f})"
            )
    else:
        prefactor_spread = float("inf")

    max_pointwise_rel_spread = 0.0
    if len(valid_curves) >= min_spacings and common_d_max > common_d_min > 0.0:
        anchors = [
            common_d_min * ((common_d_max / common_d_min) ** (j / 4.0)) for j in range(5)
        ]
        for d_a in anchors:
            vals_a = [_interp_log_eta(ds, es, d_a) for ds, es in valid_curves]
            sp_a = (max(vals_a) - min(vals_a)) / max(max(vals_a), 1e-300)
            if sp_a > max_pointwise_rel_spread:
                max_pointwise_rel_spread = sp_a
        if max_pointwise_rel_spread > max_pointwise_spread:
            failure_reasons.append(
                f"cross_spacing_pointwise_eta_spread_exceeds_limit({max_pointwise_rel_spread:.4f}>{max_pointwise_spread:.4f})"
            )

    fades = len(failure_reasons) == 0
    return {
        "criterion": "A4",
        "epistemic_label": EPISTEMIC_LABEL,
        "kernel_authority": KERNEL_AUTHORITY,
        "decay_law": decay_law,
        "n_spacings": len(spacing_series),
        "distinct_numeric_spacings": distinct_spacings,
        "min_spacings_required": min_spacings,
        "min_distance_ratio_required": min_distance_ratio,
        "common_distance_window": [common_d_min, common_d_max],
        "common_distance_ratio": common_distance_ratio,
        "per_spacing": per_spacing,
        "cross_spacing_param_spread": param_spread,
        "cross_spacing_prefactor_spread": prefactor_spread,
        "cross_spacing_pointwise_spread": max_pointwise_rel_spread,
        "fades": fades,
        "verdict": "fades" if fades else "not_confirmed_fading",
        "failure_reasons": failure_reasons,
    }


def validate_area_receipt(receipt: Mapping[str, Any]) -> None:
    """Fail-closed receipt validator for Round 8 AREA outputs."""
    if receipt.get("schema") != SCHEMA_VERSION:
        raise ValueError(f"Unexpected schema: {receipt.get('schema')!r}")
    if receipt.get("kernel_authority") != KERNEL_AUTHORITY:
        raise ValueError(f"kernel_authority must be {KERNEL_AUTHORITY}, got {receipt.get('kernel_authority')!r}")
    if receipt.get("epistemic_label") != EPISTEMIC_LABEL:
        raise ValueError(
            f"epistemic_label must be {EPISTEMIC_LABEL!r}, got {receipt.get('epistemic_label')!r}"
        )
    a1 = receipt.get("a1_checks")
    if not isinstance(a1, Mapping) or not bool(a1.get("a1_all_passed")):
        raise ValueError("A1 four-check gate must pass before any AREA receipt is valid")
    for req_key in ("check1_1d_fermion", "check2_3d_massless_boson", "check3_2d_fermion_gk", "check4_mpmath_cliff"):
        sub = a1.get(req_key)
        if not isinstance(sub, Mapping) or not bool(sub.get("passed")):
            raise ValueError(f"A1 subcheck {req_key!r} missing or failed")
    serialized = json.dumps(receipt, sort_keys=True)
    assert_zero_pii(serialized, context="r8_area_instrument_receipt")


# =============================================================================
# 3. EXACT COMBINATORIAL ENTROPY FOR COLORED MOTZKIN & DYCK (FREDKIN) CHAINS
#    (Movassagh & Shor, arXiv:1408.1657, Eq. (1) & Eqs. (9)-(14) / Section 2)
# =============================================================================


def motzkin_half_chain_entropy(n: int, s: int = 2, *, base: str = "nats") -> dict[str, Any]:
    """Exact half-chain entanglement entropy of the s-colored Motzkin chain of length 2n.

    Uses exact arbitrary-precision integer combinatorics (arXiv:1408.1657):
      M_{n,m,s} = sum_{i=0}^{floor((n-m)/2)} ((m+1)/(i+m+1)) * C(n; i+m, i, n-2i-m) * s^i
      p_{n,m,s} = M_{n,m,s}^2 / N_{n,s},   N_{n,s} = sum_{m=0}^n s^m M_{n,m,s}^2
      S = - sum_{m=0}^n s^m p_{n,m,s} log(p_{n,m,s}).
    """
    if n < 1 or s < 1:
        raise ValueError(f"Require n >= 1 and s >= 1, got n={n}, s={s}")
    if base not in ("nats", "bits"):
        raise ValueError(f"base must be 'nats' or 'bits', got {base!r}")

    # Exact arbitrary-precision integer DP equivalent to the trinomial ballot sum
    # M_{n,m,s} = sum_i ((m+1)/(i+m+1)) * C(n; i+m, i, n-2i-m) * s^i (arXiv:1408.1657):
    # each up-step fixes one unmatched color, each flat step stays at height h,
    # and each down-step closes a matched pair with s color choices.
    dp = [0] * (n + 2)
    dp[0] = 1
    for _ in range(n):
        ndp = [0] * (n + 2)
        for h in range(n + 1):
            v = dp[h]
            if v:
                ndp[h] += v
                ndp[h + 1] += v
                if h > 0:
                    ndp[h - 1] += s * v
        dp = ndp
    m_counts = dp[: n + 1]
    n_tot = sum((s**m) * cnt * cnt for m, cnt in enumerate(m_counts))

    # Evaluate -sum s^m p log p using log of big integers to prevent float overflow
    log_n = math.log(n_tot)
    s_nats = 0.0
    for m, cnt in enumerate(m_counts):
        if cnt == 0:
            continue
        log_p = 2.0 * math.log(cnt) - log_n
        log_weight = m * math.log(s) + log_p
        if log_weight > -740.0:
            s_nats -= math.exp(log_weight) * log_p

    entropy = s_nats if base == "nats" else s_nats / math.log(2.0)
    sigma = math.sqrt(s) / (2.0 * math.sqrt(s) + 1.0)
    asymp_nats = (
        2.0 * math.log(s) * math.sqrt(2.0 * sigma * n / math.pi)
        + 0.5 * math.log(2.0 * math.pi * sigma * n)
        + (0.5772156649015329 - 0.5)
    )
    return {
        "model": "colored_motzkin",
        "half_length_n": n,
        "total_length": 2 * n,
        "colors_s": s,
        "base": base,
        "entropy": entropy,
        "asymptotic_leading": asymp_nats if base == "nats" else asymp_nats / math.log(2.0),
        "schmidt_rank": (s ** (n + 1) - 1) // (s - 1) if s > 1 else n + 1,
    }


def fredkin_half_chain_entropy(n: int, s: int = 2, *, base: str = "nats") -> dict[str, Any]:
    """Exact half-chain entanglement entropy of the s-colored Dyck (Fredkin) chain of length 2n.

    Same exact ballot counting without flat steps (n - 2i - m = 0, so m = n (mod 2)).
    """
    if n < 1 or s < 1:
        raise ValueError(f"Require n >= 1 and s >= 1, got n={n}, s={s}")
    if base not in ("nats", "bits"):
        raise ValueError(f"base must be 'nats' or 'bits', got {base!r}")

    d_counts: list[tuple[int, int]] = []
    n_tot = 0
    for m in range(n % 2, n + 1, 2):
        i = (n - m) // 2
        cnt = ((m + 1) * math.comb(n, i) // (i + m + 1)) * (s**i)
        d_counts.append((m, cnt))
        n_tot += (s**m) * cnt * cnt

    log_n = math.log(n_tot)
    s_nats = 0.0
    for m, cnt in d_counts:
        if cnt == 0:
            continue
        log_p = 2.0 * math.log(cnt) - log_n
        log_weight = m * math.log(s) + log_p
        if log_weight > -740.0:
            s_nats -= math.exp(log_weight) * log_p

    entropy = s_nats if base == "nats" else s_nats / math.log(2.0)
    return {
        "model": "colored_dyck_fredkin",
        "half_length_n": n,
        "total_length": 2 * n,
        "colors_s": s,
        "base": base,
        "entropy": entropy,
    }


# =============================================================================
# 4. GEOMETRIES (1D, 2D, 3D, 4D BOXES, BALLS, SLABS) & EXACT SYMMETRY BLOCKS
# =============================================================================


def box_sites(shape: Sequence[int]) -> list[tuple[int, ...]]:
    """Return lexicographically ordered lattice coordinates in a d-D box."""
    if not (1 <= len(shape) <= 4):
        raise ValueError(f"Supported dimensions are 1..4, got {len(shape)}")
    if any(int(L) < 1 for L in shape):
        raise ValueError(f"All box side lengths must be >= 1, got {shape}")
    return list(itertools.product(*(range(int(L)) for L in shape)))


def box_surface_faces(shape: Sequence[int]) -> int:
    """Exact number of boundary faces (surface cells) of a d-D box."""
    dims = [int(L) for L in shape]
    if len(dims) == 1:
        return 2
    total = 0
    for mu in range(len(dims)):
        face = 1
        for nu, L in enumerate(dims):
            if nu != mu:
                face *= L
        total += 2 * face
    return total


def ball_sites(dim: int, radius: float, *, center_shift: float = 0.0) -> list[tuple[int, ...]]:
    """Return lattice points x in Z^dim satisfying ||x - (center_shift, ..., center_shift)||_2 <= radius.

    Using center_shift = 0.0 (site-centered) or 0.5 (plaquette/cell-centered)
    preserves exact 2^d coordinate reflection symmetry x_mu -> 2*center_shift - x_mu.
    """
    if not (1 <= dim <= 4):
        raise ValueError(f"Supported dimensions are 1..4, got {dim}")
    if radius < 0.0:
        raise ValueError(f"radius must be >= 0, got {radius}")
    lo = math.floor(center_shift - radius)
    hi = math.ceil(center_shift + radius)
    r2 = radius * radius + 1e-12
    sites: list[tuple[int, ...]] = []
    for pt in itertools.product(range(lo, hi + 1), repeat=dim):
        d2 = sum((c - center_shift) ** 2 for c in pt)
        if d2 <= r2:
            sites.append(pt)
    return sites


def ball_surface_faces(sites: Sequence[tuple[int, ...]]) -> int:
    """Count exact nearest-neighbor cut bonds (boundary faces) of a finite lattice region."""
    site_set = set(sites)
    if not site_set:
        return 0
    dim = len(next(iter(site_set)))
    faces = 0
    for pt in site_set:
        for mu in range(dim):
            for step in (-1, 1):
                nb = pt[:mu] + (pt[mu] + step,) + pt[mu + 1 :]
                if nb not in site_set:
                    faces += 1
    return faces


def reflection_parity_matrix_1d(length: int) -> Any:
    """Orthogonal matrix U_L in O(L) splitting {0..L-1} into even (+1) and odd (-1) blocks."""
    import numpy as np

    half = length // 2
    n_even = (length + 1) // 2
    u = np.zeros((length, length), dtype=np.float64)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for j in range(half):
        # Even vector
        u[j, j] = inv_sqrt2
        u[length - 1 - j, j] = inv_sqrt2
        # Odd vector
        u[j, n_even + j] = inv_sqrt2
        u[length - 1 - j, n_even + j] = -inv_sqrt2
    if length % 2 == 1:
        u[half, half] = 1.0
    return u


def _max_imag_part(obj: Any) -> float:
    """Return max |imag| over a numpy array or nested Python sequence (stdlib-safe)."""
    if hasattr(obj, "imag") and hasattr(obj, "shape"):
        import numpy as np

        if not np.iscomplexobj(obj):
            return 0.0
        return float(np.max(np.abs(obj.imag))) if obj.size else 0.0
    if isinstance(obj, complex):
        return abs(obj.imag)
    if isinstance(obj, (int, float)):
        return 0.0
    if isinstance(obj, (list, tuple)):
        return max((_max_imag_part(x) for x in obj), default=0.0)
    return abs(complex(obj).imag)


def _validate_real_even_kernel(kernel_table: Any, *, context: str) -> None:
    """Pure-stdlib fail-closed guard rejecting complex (odd-in-r / Hermitian) kernels."""
    max_imag = _max_imag_part(kernel_table)
    if max_imag > 1e-14:
        raise ValueError(
            f"{context} requires a real even-in-r correlator table (got max |imag|="
            f"{max_imag:.3e}); use assemble_full_matrix_from_signed_kernel "
            "for complex Hermitian or odd-in-r correlators."
        )


def _ensure_real_even_kernel(kernel_table: Any, *, context: str) -> Any:
    """Fail closed if a complex-valued correlator is passed to a real-even |r| assembler."""
    import numpy as np

    raw = np.asarray(kernel_table)
    _validate_real_even_kernel(raw, context=context)
    return np.asarray(raw.real, dtype=np.float64)


def _nested_seq_shape(obj: Any) -> tuple[int, ...]:
    """Infer rectangular shape of nested Python lists/tuples (stdlib fallback)."""
    if isinstance(obj, (list, tuple)):
        if not obj:
            return (0,)
        return (len(obj),) + _nested_seq_shape(obj[0])
    return ()


def _nested_seq_get(obj: Any, idx: Sequence[int]) -> Any:
    cur = obj
    for i in idx:
        cur = cur[i]
    return cur


def _check_axis_permutation_symmetry(kernel_table: Any, *, tol: float = 1e-12) -> bool:
    """Return True iff the d-D correlator table is invariant under all adjacent axis swaps."""
    if hasattr(kernel_table, "ndim") and hasattr(kernel_table, "shape"):
        import numpy as np

        arr = np.asarray(kernel_table)
        dim = arr.ndim
        if dim <= 1:
            return True
        n_min = min(arr.shape)
        sl = (slice(0, n_min),) * dim
        sub = arr[sl]
        scale = max(1.0, float(np.max(np.abs(sub)))) if sub.size else 1.0
        for mu in range(dim - 1):
            swapped = np.swapaxes(sub, mu, mu + 1)
            if float(np.max(np.abs(sub - swapped))) > tol * scale:
                return False
        return True

    shape = _nested_seq_shape(kernel_table)
    dim = len(shape)
    if dim <= 1:
        return True
    n_min = min(shape)
    if n_min == 0:
        return True
    coords = list(itertools.product(range(n_min), repeat=dim))
    scale = max(1.0, max(abs(complex(_nested_seq_get(kernel_table, c))) for c in coords))
    for mu in range(dim - 1):
        for c in coords:
            sw = c[:mu] + (c[mu + 1], c[mu]) + c[mu + 2 :]
            if abs(complex(_nested_seq_get(kernel_table, c)) - complex(_nested_seq_get(kernel_table, sw))) > tol * scale:
                return False
    return True


def _assert_axis_permutation_symmetry(
    *tables: Any,
    context: str,
    tol: float = 1e-12,
) -> None:
    """Fail closed if any correlator table is not invariant under axis swaps."""
    if not all(_check_axis_permutation_symmetry(t, tol=tol) for t in tables):
        raise ValueError(
            f"Anisotropic {context} correlator cannot use use_axis_degeneracy=True; "
            "set use_axis_degeneracy=False."
        )


def assemble_full_matrix_from_kernel(kernel_table: Any, sites: Sequence[tuple[int, ...]]) -> Any:
    """Assemble full N x N real symmetric matrix M_{ij} = kernel_table[|x_i - x_j|].

    Fails closed if `kernel_table` has non-negligible imaginary entries; for
    complex Hermitian, multi-orbital/spinor, or odd-in-r correlators (e.g. Chern
    insulators and lattice Dirac fermions), use `assemble_full_matrix_from_signed_kernel`.
    """
    import numpy as np

    arr = _ensure_real_even_kernel(kernel_table, context="assemble_full_matrix_from_kernel")
    coords = np.asarray(sites, dtype=np.int64)
    diffs = np.abs(coords[:, None, :] - coords[None, :, :])
    idx = tuple(diffs[..., mu] for mu in range(coords.shape[1]))
    return arr[idx]


def assemble_full_matrix_from_signed_kernel(
    kernel_table: Any,
    sites: Sequence[tuple[int, ...]],
    *,
    periodic_shape: Sequence[int] | None = None,
) -> Any:
    """Assemble full Hermitian matrix M_{i,a; j,b} = kernel_table[x_i - x_j][a, b].

    Supports real or complex Hermitian, odd-in-r, and multi-orbital/spinor
    correlator tables:
      - Scalar table shape `(N_1, ..., N_d)` -> returns `(N_sites, N_sites)`;
      - Multi-orbital/spinor table shape `(N_1, ..., N_d, n_orb, n_orb)` ->
        returns `(N_sites * n_orb, N_sites * n_orb)` in site-major order.
    Uses modular FFT indexing `(x_i - x_j) % N_mu` (with `periodic_shape` or
    `kernel_table.shape[:dim]`).
    """
    import numpy as np

    arr = np.asarray(kernel_table)
    coords = np.asarray(sites, dtype=np.int64)
    n_sites, dim = coords.shape
    if arr.ndim == dim:
        has_orb = False
        n_orb = 1
    elif arr.ndim == dim + 2 and arr.shape[-1] == arr.shape[-2]:
        has_orb = True
        n_orb = int(arr.shape[-1])
    else:
        raise ValueError(
            f"Expected kernel_table of ndim {dim} or {dim + 2} (square orbital block), got shape {arr.shape}"
        )

    mod_shape = tuple(int(s) for s in (periodic_shape if periodic_shape is not None else arr.shape[:dim]))
    if len(mod_shape) != dim:
        raise ValueError(f"periodic_shape {mod_shape} does not match dim={dim}")

    diffs = coords[:, None, :] - coords[None, :, :]
    idx = tuple(diffs[..., mu] % mod_shape[mu] for mu in range(dim))
    if not has_orb:
        return arr[idx]
    # arr[idx] has shape (n_sites, n_sites, n_orb, n_orb) -> transpose to (i, a, j, b)
    blk = arr[idx].transpose(0, 2, 1, 3)
    return blk.reshape(n_sites * n_orb, n_sites * n_orb)


def assemble_box_parity_block(
    kernel_table: Any,
    shape: Sequence[int],
    parities: Sequence[int],
) -> Any:
    """Directly assemble the (p_1, ..., p_d) reflection-parity block of a d-D box.

    Zero dense N x N allocation! Requires a real reflection-symmetric kernel
    F(r_1, ..., r_d) = F(|r_1|, ..., |r_d|); fails closed on complex kernels.
    """
    import numpy as np

    arr = _ensure_real_even_kernel(kernel_table, context="assemble_box_parity_block")
    dim = len(shape)
    if len(parities) != dim or arr.ndim != dim:
        raise ValueError("Dimension mismatch between kernel_table, shape, and parities")

    axis_sizes: list[int] = []
    axis_d0: list[Any] = []
    axis_d1: list[Any] = []
    axis_weights: list[Any] = []

    for L, p in zip(shape, parities):
        if p not in (1, -1):
            raise ValueError(f"Parity must be +1 or -1, got {p}")
        half = L // 2
        n_sub = half + (1 if (L % 2 == 1 and p == 1) else 0)
        axis_sizes.append(n_sub)
        if n_sub == 0:
            return np.zeros((0, 0), dtype=np.float64)
        idx = np.arange(n_sub, dtype=np.int64)
        axis_d0.append(np.abs(idx[:, None] - idx[None, :]))
        axis_d1.append(np.abs((L - 1) - idx[:, None] - idx[None, :]))
        w = np.ones(n_sub, dtype=np.float64)
        if L % 2 == 1 and p == 1:
            w[half] = 1.0 / math.sqrt(2.0)
        axis_weights.append(w)

    total = math.prod(axis_sizes)
    grids = np.meshgrid(*(np.arange(s, dtype=np.int64) for s in axis_sizes), indexing="ij")
    flat_coords = [g.ravel() for g in grids]

    # Precompute 1D weight vector across the flattened block basis
    w_flat = np.ones(total, dtype=np.float64)
    for mu in range(dim):
        w_flat *= axis_weights[mu][flat_coords[mu]]

    block = np.zeros((total, total), dtype=np.float64)
    for bits in itertools.product((0, 1), repeat=dim):
        sign = 1.0
        index_tuple: list[Any] = []
        for mu, bit in enumerate(bits):
            if bit == 1:
                sign *= float(parities[mu])
                dmat = axis_d1[mu]
            else:
                dmat = axis_d0[mu]
            c = flat_coords[mu]
            index_tuple.append(dmat[c[:, None], c[None, :]])
        block += sign * arr[tuple(index_tuple)]

    block *= w_flat[:, None] * w_flat[None, :]
    return block


def assemble_ball_parity_blocks(
    kernel_table: Any,
    dim: int,
    radius: float,
    *,
    center_shift: float = 0.0,
) -> list[tuple[tuple[int, ...], Any]]:
    """Decompose a reflection-symmetric Euclidean ball into 2^d exact parity blocks."""
    import numpy as np

    if center_shift not in (0.0, 0.5):
        raise ValueError("center_shift must be 0.0 or 0.5 to preserve lattice reflection symmetry")
    sites = ball_sites(dim, radius, center_shift=center_shift)
    two_c = int(round(2.0 * center_shift))

    # Group sites into reflection orbits under R_mu(x_mu) = two_c - x_mu
    def canon(pt: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(min(c, two_c - c) for c in pt)

    orbits_map: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
    for pt in sites:
        orbits_map.setdefault(canon(pt), []).append(pt)
    orbit_reps = sorted(orbits_map.keys())

    arr = _ensure_real_even_kernel(kernel_table, context="assemble_ball_parity_blocks")
    blocks: list[tuple[tuple[int, ...], Any]] = []
    for parities in itertools.product((1, -1), repeat=dim):
        # An orbit rep survives in parity sector p iff every fixed coordinate (c == two_c - c) has p_mu == +1
        basis_reps: list[tuple[int, ...]] = []
        basis_orbits: list[list[tuple[tuple[int, ...], float]]] = []
        for rep in orbit_reps:
            if any((2 * rep[mu] == two_c) and (parities[mu] == -1) for mu in range(dim)):
                continue
            # Build normalized parity eigenstate supported on this orbit
            signed_pts: dict[tuple[int, ...], float] = {}
            for bits in itertools.product((0, 1), repeat=dim):
                pt = tuple(two_c - rep[mu] if bits[mu] else rep[mu] for mu in range(dim))
                sgn = 1.0
                for mu, b in enumerate(bits):
                    if b:
                        sgn *= float(parities[mu])
                signed_pts[pt] = signed_pts.get(pt, 0.0) + sgn
            norm = math.sqrt(sum(v * v for v in signed_pts.values()))
            if norm > 1e-12:
                basis_reps.append(rep)
                basis_orbits.append([(pt, v / norm) for pt, v in signed_pts.items() if abs(v) > 1e-12])

        nb = len(basis_reps)
        if nb == 0:
            blocks.append((parities, np.zeros((0, 0), dtype=np.float64)))
            continue

        # Fast sparse projection from full site set or direct orbit inner product
        mat = np.zeros((nb, nb), dtype=np.float64)
        for i in range(nb):
            orb_i = basis_orbits[i]
            for j in range(i, nb):
                orb_j = basis_orbits[j]
                val = 0.0
                for pt_a, wa in orb_i:
                    for pt_b, wb in orb_j:
                        idx = tuple(abs(pt_a[mu] - pt_b[mu]) for mu in range(dim))
                        val += wa * wb * float(arr[idx])
                mat[i, j] = val
                mat[j, i] = val
        blocks.append((parities, mat))
    return blocks


def _cube_parity_classes(dim: int) -> list[tuple[tuple[int, ...], int]]:
    """Distinct parity classes and multiplicities for an isotropic d-D cube."""
    classes: list[tuple[tuple[int, ...], int]] = []
    for n_odd in range(dim + 1):
        par = (1,) * (dim - n_odd) + (-1,) * n_odd
        mult = math.comb(dim, n_odd)
        classes.append((par, mult))
    return classes


# =============================================================================
# 5. BOSONIC ENTANGLEMENT ENGINE (FP64 + 50-DIGIT MPMATH)
# =============================================================================


def _boson_mode_entropy_fp64(nu_arr: Any) -> float:
    """Compute sum_k ((nu+1/2) ln(nu+1/2) - (nu-1/2) ln(nu-1/2)) stably via log1p."""
    import numpy as np

    nu = np.asarray(nu_arr, dtype=np.float64)
    delta = np.maximum(0.0, nu - 0.5)
    pos = delta > 0.0
    d = delta[pos]
    terms = (1.0 + d) * np.log1p(d) - d * np.log(d)
    return float(np.sum(terms))


def boson_entropy_from_xp(
    x_mat: Any,
    p_mat: Any,
    *,
    guard_config: PrecisionGuardConfig = PrecisionGuardConfig(),
    fail_closed: bool = True,
) -> tuple[float, PrecisionDiagnostic]:
    """Entanglement entropy of a time-reversal-invariant bosonic Gaussian subsystem.

    Uses symmetric Cholesky factorization X = L L^T -> M = L^T P L -> eigh(M)
    for nu_k = sqrt(lambda_k), with symmetric-sqrt fallback if Cholesky hits
    near-singularity, plus fail-closed precision-cliff checking.
    """
    import numpy as np

    x = 0.5 * (np.asarray(x_mat, dtype=np.float64) + np.asarray(x_mat, dtype=np.float64).T)
    p = 0.5 * (np.asarray(p_mat, dtype=np.float64) + np.asarray(p_mat, dtype=np.float64).T)
    n = x.shape[0]
    if n == 0:
        diag = PrecisionDiagnostic("boson", 0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, True, ())
        return 0.0, diag

    # Compute exact condition numbers of X and P via eigh
    ev_x = np.linalg.eigvalsh(x)
    ev_p = np.linalg.eigvalsh(p)
    min_x, max_x = float(ev_x[0]), float(ev_x[-1])
    min_p, max_p = float(ev_p[0]), float(ev_p[-1])
    cond_x = (max_x / min_x) if min_x > 0.0 else float("inf")
    cond_p = (max_p / min_p) if min_p > 0.0 else float("inf")

    if min_x > 0.0:
        try:
            chol = np.linalg.cholesky(x)
            m_sym = chol.T @ p @ chol
        except np.linalg.LinAlgError:
            vals_x, vecs_x = np.linalg.eigh(x)
            x_half = (vecs_x * np.sqrt(np.maximum(vals_x, 0.0))) @ vecs_x.T
            m_sym = x_half @ p @ x_half
    else:
        vals_x, vecs_x = np.linalg.eigh(x)
        x_half = (vecs_x * np.sqrt(np.maximum(vals_x, 0.0))) @ vecs_x.T
        m_sym = x_half @ p @ x_half

    m_sym = 0.5 * (m_sym + m_sym.T)
    lam_sq = np.linalg.eigvalsh(m_sym)
    nu = np.sqrt(np.maximum(lam_sq, 0.0))
    entropy = _boson_mode_entropy_fp64(nu)
    diag = check_boson_fp64_guard(
        matrix_dim=n,
        entropy=entropy,
        cond_x=cond_x,
        cond_p=cond_p,
        nu_values=nu.tolist(),
        config=guard_config,
        fail_closed=fail_closed,
    )
    return entropy, diag


def boson_entropy_from_general_cov(
    gamma_mat: Any,
    *,
    guard_config: PrecisionGuardConfig = PrecisionGuardConfig(),
    fail_closed: bool = True,
) -> tuple[float, PrecisionDiagnostic]:
    """Entanglement entropy of a general 2n x 2n bosonic Gaussian covariance matrix.

    Supports q-p cross-correlations (e.g., post-quench states) via Hermitian
    H_symp = i * gamma^(1/2) * Omega * gamma^(1/2), whose positive eigenvalues
    are the symplectic eigenvalues nu_k >= 1/2.
    """
    import numpy as np

    g = 0.5 * (np.asarray(gamma_mat, dtype=np.float64) + np.asarray(gamma_mat, dtype=np.float64).T)
    two_n = g.shape[0]
    if two_n == 0:
        diag = PrecisionDiagnostic("boson", 0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, True, ())
        return 0.0, diag
    if two_n % 2 != 0:
        raise ValueError(f"General bosonic covariance matrix must have even size, got {two_n}")
    n = two_n // 2

    vals, vecs = np.linalg.eigh(g)
    min_g, max_g = float(vals[0]), float(vals[-1])
    cond_g = (max_g / min_g) if min_g > 0.0 else float("inf")
    g_half = (vecs * np.sqrt(np.maximum(vals, 0.0))) @ vecs.T

    omega = np.zeros((two_n, two_n), dtype=np.float64)
    omega[:n, n:] = np.eye(n, dtype=np.float64)
    omega[n:, :n] = -np.eye(n, dtype=np.float64)

    h_symp = 1j * (g_half @ omega @ g_half)
    h_symp = 0.5 * (h_symp + h_symp.conj().T)
    eigs = np.linalg.eigvalsh(h_symp)
    nu = eigs[n:]  # Positive half of symmetric +/- nu_k spectrum
    entropy = _boson_mode_entropy_fp64(nu)
    diag = check_boson_fp64_guard(
        matrix_dim=n,
        entropy=entropy,
        cond_x=cond_g,
        cond_p=cond_g,
        nu_values=nu.tolist(),
        config=guard_config,
        fail_closed=fail_closed,
    )
    return entropy, diag


def boson_entropy_from_xp_mpmath(x_mat: Sequence[Sequence[Any]], p_mat: Sequence[Sequence[Any]], *, dps: int = 50) -> Any:
    """Arbitrary-precision mpmath bosonic entanglement entropy via Cholesky + mp.eigh."""
    import mpmath as mp

    with mp.workdps(dps):
        n = len(x_mat)
        if n == 0:
            return mp.mpf("0")
        X = mp.matrix([[mp.mpf(x_mat[i][j]) for j in range(n)] for i in range(n)])
        P = mp.matrix([[mp.mpf(p_mat[i][j]) for j in range(n)] for i in range(n)])
        L = mp.cholesky(X)
        M = L.T * P * L
        # Symmetrize explicitly
        for i in range(n):
            for j in range(i + 1, n):
                avg = (M[i, j] + M[j, i]) / 2
                M[i, j] = avg
                M[j, i] = avg
        lam_sq, _ = mp.eigh(M)
        half = mp.mpf("0.5")
        total = mp.mpf("0")
        for lam in lam_sq:
            nu = mp.sqrt(max(lam, mp.mpf("0.25")))
            delta = nu - half
            if delta > 0:
                total += (nu + half) * mp.log(nu + half) - delta * mp.log(delta)
        return total


def boson_1d_infinite_correlators(
    max_r: int,
    mass: float,
    *,
    gl_order: int = 32,
    beta: float | None = None,
    couplings_1d: Mapping[int, float] | None = None,
) -> tuple[Any, Any]:
    """Exact FP64 1D infinite-chain boson correlators X(r), P(r) for r = 0..max_r.

    Pure-numpy graded Gauss-Legendre quadrature over theta = k/2 in [0, pi/2]
    with geometric panel refinement near theta = 0 matching the mass scale M.
    Supports nearest-neighbor Laplacian (`couplings_1d=None`) OR arbitrary
    translation-invariant multi-step couplings `couplings_1d = {step: J_step}`
    giving omega^2(k) = mass^2 + sum_{r >= 1} 2 J_r (1 - cos(r k)) (ready for
    AREA-3 <= 3-step searches!).
    """
    import numpy as np

    if mass <= 0.0 and couplings_1d is None:
        raise ValueError(f"1D infinite chain requires mass > 0 to avoid zero-mode IR divergence, got {mass}")
    if max_r < 0:
        raise ValueError(f"max_r must be >= 0, got {max_r}")

    # Build graded panel boundaries on [0, pi/2]
    half_pi = 0.5 * math.pi
    edges: list[float] = [0.0]
    m_scale = max(abs(mass), 1e-15)
    if m_scale < 0.25:
        cur = min(half_pi, max(1e-15, 0.25 * m_scale))
        while cur < min(half_pi, 0.25):
            edges.append(cur)
            cur *= 2.0
    # Uniform panels across the remaining interval to keep oscillatory phase per panel small
    last = edges[-1]
    n_osc = max(4, int(math.ceil((max_r + 1) * (half_pi - last) / 3.0)))
    if couplings_1d is not None:
        n_osc = max(n_osc, 8)
    for j in range(1, n_osc + 1):
        edges.append(last + (half_pi - last) * (j / n_osc))

    xi, wi = np.polynomial.legendre.leggauss(gl_order)
    a = np.asarray(edges[:-1], dtype=np.float64)[:, None]
    b = np.asarray(edges[1:], dtype=np.float64)[:, None]
    thetas = (0.5 * (b - a) * xi[None, :] + 0.5 * (b + a)).ravel()
    weights = (0.5 * (b - a) * wi[None, :]).ravel()

    if couplings_1d is None:
        s = np.sin(thetas)
        w2 = mass * mass + 4.0 * s * s
    else:
        k_vals = 2.0 * thetas
        w2 = np.full_like(k_vals, mass * mass, dtype=np.float64)
        for step, coeff in couplings_1d.items():
            st = int(step)
            if st == 0:
                w2 += float(coeff)
            else:
                w2 += float(coeff) * (2.0 * (1.0 - np.cos(float(st) * k_vals)))
        if float(np.min(w2)) <= 0.0:
            raise ValueError(
                f"1D multi-step dispersion omega^2(k) is non-positive (min={float(np.min(w2)):.3e})"
            )
    omega = np.sqrt(w2)
    if beta is not None:
        if beta <= 0.0:
            raise ValueError(f"beta must be > 0, got {beta}")
        arg = 0.5 * beta * omega
        # coth(x) = 1 / tanh(x) for small x, 1 + 2/(exp(2x)-1) for large x
        coth_factor = np.where(arg < 15.0, 1.0 / np.tanh(arg), 1.0 + 2.0 / np.expm1(2.0 * arg))
    else:
        coth_factor = np.ones_like(omega)

    r_vec = np.arange(max_r + 1, dtype=np.float64)[:, None]
    cos_mat = np.cos(2.0 * r_vec * thetas[None, :])
    inv_pi = 1.0 / math.pi
    x_vec = inv_pi * (cos_mat @ (weights * coth_factor / omega))
    p_vec = inv_pi * (cos_mat @ (weights * coth_factor * omega))
    return x_vec, p_vec


def boson_1d_infinite_correlators_mpmath(max_r: int, mass: Any, *, dps: int = 50) -> tuple[list[Any], list[Any]]:
    """50-digit mpmath 1D infinite-chain boson correlators X(r), P(r) via graded Gauss-Legendre."""
    import mpmath as mp

    with mp.workdps(dps):
        m = mp.mpf(mass)
        if m <= 0:
            raise ValueError("1D infinite chain requires mass > 0")
        half_pi = mp.pi / 2
        edges = [mp.mpf("0")]
        if m < mp.mpf("0.25"):
            cur = min(half_pi, m / 4)
            while cur < min(half_pi, mp.mpf("0.25")):
                edges.append(cur)
                cur *= 2
        last = edges[-1]
        n_osc = max(6, (max_r + 1) // 2 + 2)
        for j in range(1, n_osc + 1):
            edges.append(last + (half_pi - last) * j / n_osc)

        # Build Gauss-Legendre nodes/weights on [-1, 1] at full working precision via Trefethen/Golub-Welsch
        order = max(36, dps)
        # Golub-Welsch Jacobi tridiagonal matrix for Legendre polynomials
        J = mp.zeros(order, order)
        for k in range(1, order):
            beta_k = mp.mpf(k) / mp.sqrt(mp.mpf(4 * k * k - 1))
            J[k - 1, k] = beta_k
            J[k, k - 1] = beta_k
        nodes, vecs = mp.eigh(J)
        gl_w = [2 * (vecs[0, k] ** 2) for k in range(order)]

        thetas = []
        weights = []
        for idx in range(len(edges) - 1):
            lo, hi = edges[idx], edges[idx + 1]
            mid = (lo + hi) / 2
            rad = (hi - lo) / 2
            for xi, wi in zip(nodes, gl_w):
                thetas.append(mid + rad * xi)
                weights.append(rad * wi)

        m2 = m * m
        omegas = [mp.sqrt(m2 + 4 * (mp.sin(th) ** 2)) for th in thetas]
        inv_pi = 1 / mp.pi
        x_list = []
        p_list = []
        for r in range(max_r + 1):
            sx = mp.mpf("0")
            sp = mp.mpf("0")
            two_r = 2 * r
            for th, w, om in zip(thetas, weights, omegas):
                c = mp.cos(two_r * th)
                sx += w * c / om
                sp += w * c * om
            x_list.append(sx * inv_pi)
            p_list.append(sp * inv_pi)
        return x_list, p_list


def boson_nd_infinite_correlators(
    dim: int,
    max_r: int,
    mass: float = 0.0,
    *,
    t_split: float = 8.0,
    n_gl: int = 64,
) -> tuple[Any, Any]:
    """Exact FP64 infinite-lattice d-D boson correlators X_d(r; m) and P_d(r; m).

    Uses the cancellation-free Schwinger-Bessel representation (s = t^2):
      X_d(r; m) = (1/sqrt(pi)) int_0^inf exp(-m^2 t^2) prod_mu ive(|r_mu|, 2 t^2) dt
      P_d(r!=0) = -(1/(2 sqrt(pi))) int_0^inf t^(-2) exp(-m^2 t^2) prod_mu ive(|r_mu|, 2 t^2) dt
      P_d(0)    =  (1/(2 sqrt(pi))) int_0^inf t^(-2) (1 - exp(-m^2 t^2) ive(0, 2 t^2)^d) dt
    with an exact t = t_split / v (v in (0, 1]) compactification of [t_split, inf)
    for zero truncation error across d in {2, 3, 4} (and d = 1 with mass > 0).
    """
    import numpy as np
    from scipy.special import ive

    if not (1 <= dim <= 4):
        raise ValueError(f"Supported dimensions are 1..4, got {dim}")
    if dim == 1 and mass <= 0.0:
        raise ValueError("1D infinite boson lattice requires mass > 0")
    if mass < 0.0:
        raise ValueError(f"mass must be >= 0, got {mass}")
    if dim == 1:
        return boson_1d_infinite_correlators(max_r, mass)

    # Panel split on [0, t_split] + exact compactified tail [t_split, inf) via t = t_split / v
    xi, wi = np.polynomial.legendre.leggauss(n_gl)
    panel_edges = [0.0, 0.25, 1.0, 2.5, t_split]
    t_list: list[Any] = []
    w_list: list[Any] = []
    for a, b in zip(panel_edges[:-1], panel_edges[1:]):
        t_list.append(0.5 * (b - a) * xi + 0.5 * (b + a))
        w_list.append(0.5 * (b - a) * wi)

    # Tail v in (0, 1], split at 0.25 for extra accuracy near v = 0
    tail_v_edges = [0.0, 0.1, 0.35, 1.0]
    for va, vb in zip(tail_v_edges[:-1], tail_v_edges[1:]):
        vv = 0.5 * (vb - va) * xi + 0.5 * (vb + va)
        vw = 0.5 * (vb - va) * wi
        t_list.append(t_split / vv)
        w_list.append(vw * (t_split / (vv * vv)))

    t_nodes = np.concatenate(t_list)
    w_nodes = np.concatenate(w_list)
    s_nodes = t_nodes * t_nodes  # s = t^2
    two_s = 2.0 * s_nodes
    exp_m = np.exp(-(mass * mass) * s_nodes) if mass > 0.0 else np.ones_like(s_nodes)

    # Evaluate ive(r, 2*t^2) for r = 0..max_r on all quadrature nodes once.
    # scipy.special.ive returns NaN above z ~ 1e9 (AMOS overflow), so switch to
    # the exact 6-term Hankel asymptotic expansion for z >= 1e7 (error < 1e-16).
    r_vals = np.arange(max_r + 1, dtype=np.int64)
    bessel = np.empty((max_r + 1, len(two_s)), dtype=np.float64)
    large_mask = two_s >= 1.0e7
    small_mask = ~large_mask
    if np.any(small_mask):
        bessel[:, small_mask] = ive(r_vals[:, None], two_s[None, small_mask])
    if np.any(large_mask):
        z_hi = two_s[large_mask]
        inv_8z = 1.0 / (8.0 * z_hi)
        pref = 1.0 / np.sqrt(2.0 * math.pi * z_hi)
        mu = (4.0 * (r_vals.astype(np.float64) ** 2))[:, None]
        term = np.ones((max_r + 1, len(z_hi)), dtype=np.float64)
        acc = term.copy()
        for k in range(1, 7):
            odd_sq = float((2 * k - 1) ** 2)
            term *= -(mu - odd_sq) * (inv_8z[None, :] / float(k))
            acc += term
        bessel[:, large_mask] = pref[None, :] * acc

    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)
    w_x = inv_sqrt_pi * w_nodes * exp_m
    w_p = -0.5 * inv_sqrt_pi * w_nodes * exp_m / s_nodes  # -(1/(2 sqrt(pi))) * dt / t^2

    # Compute symmetric tensor contractions for d = 2, 3, 4
    # Exploit axis permutation symmetry: only evaluate sorted tuples r_0 <= r_1 <= ... <= r_{d-1}
    m_size = max_r + 1
    x_table = np.zeros((m_size,) * dim, dtype=np.float64)
    p_table = np.zeros((m_size,) * dim, dtype=np.float64)

    for tup in itertools.combinations_with_replacement(range(m_size), dim):
        prod_b = bessel[tup[0]].copy()
        for mu in range(1, dim):
            prod_b *= bessel[tup[mu]]
        x_val = float(np.dot(w_x, prod_b))
        if all(c == 0 for c in tup):
            # P(0): use exact (1 - exp(-m^2 t^2) * ive(0, 2t^2)^d) / t^2
            g_vals = exp_m * prod_b
            # For tiny t (< 1e-4), 1 - g(t) = (m^2 + 2d) t^2 - ((m^2 + 2d)^2 / 2 + d) t^4 + ...
            small = t_nodes < 1e-4
            c1 = mass * mass + 2.0 * dim
            c2 = 0.5 * c1 * c1 + float(dim)
            ratio = np.where(small, c1 - c2 * s_nodes, (1.0 - g_vals) / s_nodes)
            p_val = float(0.5 * inv_sqrt_pi * np.dot(w_nodes, ratio))
        else:
            p_val = float(np.dot(w_p, prod_b))
        for perm in set(itertools.permutations(tup)):
            x_table[perm] = x_val
            p_table[perm] = p_val

    return x_table, p_table


def boson_finite_periodic_correlators(
    lattice_shape: Sequence[int],
    *,
    mass: float = 0.0,
    couplings: Mapping[tuple[int, ...], float] | None = None,
    beta: float | None = None,
    quench: Mapping[str, Any] | None = None,
    zero_mode_mass: float | None = None,
) -> dict[str, Any]:
    """Exact finite-periodic d-D bosonic lattice correlators via FFT (pure numpy).

    Supports:
      - Standard nearest-neighbor Laplacian (couplings=None) OR arbitrary
        translation-invariant multi-step couplings `K(delta) = couplings[delta]`
        (ready for AREA-3 <= 3-step worst-case searches!).
      - Thermal states (`beta > 0`).
      - Global harmonic quenches (`quench={"mass_0": ..., "couplings_0": ..., "time": t}`)
        returning X, P, and R = 1/2 <{q, p}> for the full 2n x 2n covariance matrix!
    """
    import numpy as np

    dims = tuple(int(n) for n in lattice_shape)
    dim = len(dims)
    if not (1 <= dim <= 4):
        raise ValueError(f"Supported dimensions are 1..4, got {dim}")

    k_axes = [2.0 * math.pi * np.fft.fftfreq(n) for n in dims]
    k_grids = np.meshgrid(*k_axes, indexing="ij")

    def dispersion_sq(m_val: float, c_map: Mapping[tuple[int, ...], float] | None) -> Any:
        if c_map is None:
            w2 = np.full(dims, m_val * m_val, dtype=np.float64)
            for kg in k_grids:
                w2 += 4.0 * (np.sin(0.5 * kg) ** 2)
            return w2
        w2 = np.full(dims, m_val * m_val, dtype=np.float64)
        for delta, coeff in c_map.items():
            if len(delta) != dim:
                raise ValueError(f"Coupling offset {delta} has wrong dimension for {dim}D")
            phase = np.zeros(dims, dtype=np.float64)
            for mu, step in enumerate(delta):
                if step != 0:
                    phase += float(step) * k_grids[mu]
            # Symmetric coupling contribution: coeff * (1 - cos(k . delta)) if off-site
            # Or direct potential matrix element K(delta) * cos(k . delta)
            if all(step == 0 for step in delta):
                w2 += float(coeff)
            else:
                w2 += float(coeff) * (2.0 * (1.0 - np.cos(phase)))
        return w2

    w2 = dispersion_sq(mass, couplings)
    if zero_mode_mass is not None:
        w2[(0,) * dim] = max(w2[(0,) * dim], zero_mode_mass * zero_mode_mass)
    if float(np.min(w2)) <= 0.0:
        raise ValueError(
            f"Dispersion omega^2(k) has non-positive minimum {float(np.min(w2)):.3e}; "
            "set mass > 0 or zero_mode_mass > 0"
        )
    omega = np.sqrt(w2)

    if quench is not None:
        w2_0 = dispersion_sq(float(quench.get("mass_0", mass)), quench.get("couplings_0"))
        if zero_mode_mass is not None:
            w2_0[(0,) * dim] = max(w2_0[(0,) * dim], zero_mode_mass * zero_mode_mass)
        if float(np.min(w2_0)) <= 0.0:
            raise ValueError("Pre-quench dispersion omega_0^2(k) must be strictly positive")
        omega_0 = np.sqrt(w2_0)
        t = float(quench["time"])
        c2 = np.cos(omega * t) ** 2
        s2 = np.sin(omega * t) ** 2
        xk = 0.5 * (c2 / omega_0 + (omega_0 / (omega * omega)) * s2)
        pk = 0.5 * (omega_0 * c2 + ((omega * omega) / omega_0) * s2)
        rk = ((omega_0 * omega_0 - omega * omega) / (4.0 * omega_0 * omega)) * np.sin(2.0 * omega * t)
        x_tab = np.fft.ifftn(xk).real
        p_tab = np.fft.ifftn(pk).real
        r_tab = np.fft.ifftn(rk).real
        return {"X": x_tab, "P": p_tab, "R": r_tab, "min_omega": float(np.min(omega))}

    if beta is not None:
        if beta <= 0.0:
            raise ValueError(f"beta must be > 0, got {beta}")
        arg = 0.5 * beta * omega
        coth = np.where(arg < 15.0, 1.0 / np.tanh(arg), 1.0 + 2.0 / np.expm1(2.0 * arg))
    else:
        coth = np.ones_like(omega)

    x_tab = np.fft.ifftn(0.5 * coth / omega).real
    p_tab = np.fft.ifftn(0.5 * coth * omega).real
    return {"X": x_tab, "P": p_tab, "R": None, "min_omega": float(np.min(omega))}


def _check_aggregate_block_diagnostics(
    kind: str,
    total_entropy: float,
    weighted_diags: Sequence[tuple[int, PrecisionDiagnostic]],
    guard_config: PrecisionGuardConfig,
    fail_closed: bool,
) -> None:
    """Enforce per-block hard invariants (physicality/conditioning) and aggregate relative error."""
    if not fail_closed:
        return
    hard_reasons: list[str] = []
    total_est_abs_err = 0.0
    for mult, diag in weighted_diags:
        total_est_abs_err += mult * diag.estimated_abs_err
        for r in diag.reasons:
            if not r.endswith("_estimated_rel_err_exceeds_limit") and "estimated_rel_err_exceeds_limit" not in r:
                hard_reasons.append(r)
    denom = max(abs(total_entropy), guard_config.min_entropy_for_rel_check)
    agg_rel_err = total_est_abs_err / denom
    if agg_rel_err > guard_config.max_rel_err:
        hard_reasons.append(
            f"{kind}_aggregate_rel_err_exceeds_limit(est_rel_err={agg_rel_err:.3e}>{guard_config.max_rel_err:.3e})"
        )
    if hard_reasons:
        raise PrecisionCliffError(
            f"FP64 {kind} aggregate precision cliff triggered: " + "; ".join(hard_reasons)
        )


def boson_box_entropy(
    dim: int,
    shape: Sequence[int],
    mass: float = 0.0,
    *,
    use_symmetry: bool = True,
    use_axis_degeneracy: bool = True,
    correlator_tables: tuple[Any, Any] | None = None,
    guard_config: PrecisionGuardConfig = PrecisionGuardConfig(),
    fail_closed: bool = True,
) -> dict[str, Any]:
    """Ground-state bosonic entanglement entropy of a d-D box on infinite Z^d."""
    dims = tuple(int(L) for L in shape)
    if len(dims) != dim:
        raise ValueError(f"shape {dims} does not match dim={dim}")
    max_r = max(dims) - 1
    if correlator_tables is None:
        x_tab, p_tab = boson_nd_infinite_correlators(dim, max_r, mass=mass)
    else:
        x_tab, p_tab = correlator_tables

    if not use_symmetry:
        sites = box_sites(dims)
        x_a = assemble_full_matrix_from_kernel(x_tab, sites)
        p_a = assemble_full_matrix_from_kernel(p_tab, sites)
        ent, diag = boson_entropy_from_xp(x_a, p_a, guard_config=guard_config, fail_closed=fail_closed)
        return {
            "entropy": ent,
            "surface_faces": box_surface_faces(dims),
            "entropy_per_surface_face": ent / box_surface_faces(dims),
            "use_symmetry": False,
            "diagnostics": [diag.to_dict()],
        }

    is_cube = all(L == dims[0] for L in dims)
    if is_cube and use_axis_degeneracy:
        _assert_axis_permutation_symmetry(x_tab, p_tab, context="bosonic")
        sectors = _cube_parity_classes(dim)
    else:
        sectors = [(par, 1) for par in itertools.product((1, -1), repeat=dim)]

    total_ent = 0.0
    diags: list[dict[str, Any]] = []
    weighted: list[tuple[int, PrecisionDiagnostic]] = []
    for par, mult in sectors:
        xb = assemble_box_parity_block(x_tab, dims, par)
        pb = assemble_box_parity_block(p_tab, dims, par)
        s_b, diag = boson_entropy_from_xp(xb, pb, guard_config=guard_config, fail_closed=False)
        total_ent += mult * s_b
        weighted.append((mult, diag))
        d = diag.to_dict()
        d["parity"] = list(par)
        d["multiplicity"] = mult
        diags.append(d)

    _check_aggregate_block_diagnostics("boson", total_ent, weighted, guard_config, fail_closed)
    faces = box_surface_faces(dims)
    return {
        "entropy": total_ent,
        "surface_faces": faces,
        "entropy_per_surface_face": total_ent / faces,
        "use_symmetry": True,
        "diagnostics": diags,
    }


def boson_ball_entropy(
    dim: int,
    radius: float,
    mass: float = 0.0,
    *,
    center_shift: float = 0.0,
    use_symmetry: bool = True,
    guard_config: PrecisionGuardConfig = PrecisionGuardConfig(),
    fail_closed: bool = True,
) -> dict[str, Any]:
    """Ground-state bosonic entanglement entropy of a d-D Euclidean ball on infinite Z^d."""
    sites = ball_sites(dim, radius, center_shift=center_shift)
    if not sites:
        return {"entropy": 0.0, "n_sites": 0, "surface_faces": 0, "diagnostics": []}
    max_r = max(abs(a[mu] - b[mu]) for a in sites for b in sites for mu in range(dim))
    x_tab, p_tab = boson_nd_infinite_correlators(dim, max_r, mass=mass)
    faces = ball_surface_faces(sites)

    if not use_symmetry:
        x_a = assemble_full_matrix_from_kernel(x_tab, sites)
        p_a = assemble_full_matrix_from_kernel(p_tab, sites)
        ent, diag = boson_entropy_from_xp(x_a, p_a, guard_config=guard_config, fail_closed=fail_closed)
        return {
            "entropy": ent,
            "n_sites": len(sites),
            "surface_faces": faces,
            "entropy_per_surface_face": ent / max(1, faces),
            "use_symmetry": False,
            "diagnostics": [diag.to_dict()],
        }

    x_blocks = assemble_ball_parity_blocks(x_tab, dim, radius, center_shift=center_shift)
    p_blocks = assemble_ball_parity_blocks(p_tab, dim, radius, center_shift=center_shift)
    total_ent = 0.0
    diags: list[dict[str, Any]] = []
    weighted: list[tuple[int, PrecisionDiagnostic]] = []
    for (par, xb), (_, pb) in zip(x_blocks, p_blocks):
        s_b, diag = boson_entropy_from_xp(xb, pb, guard_config=guard_config, fail_closed=False)
        total_ent += s_b
        weighted.append((1, diag))
        d = diag.to_dict()
        d["parity"] = list(par)
        diags.append(d)
    _check_aggregate_block_diagnostics("boson", total_ent, weighted, guard_config, fail_closed)
    return {
        "entropy": total_ent,
        "n_sites": len(sites),
        "surface_faces": faces,
        "entropy_per_surface_face": total_ent / max(1, faces),
        "use_symmetry": True,
        "diagnostics": diags,
    }


def _boson_1d_block_entropy(
    thickness: int,
    eff_mass: float,
    *,
    beta: float | None = None,
    gl_order: int = 32,
    couplings_1d: Mapping[int, float] | None = None,
    guard_config: PrecisionGuardConfig = PrecisionGuardConfig(),
    fail_closed: bool = True,
) -> float:
    """1D infinite-chain boson block entropy using 2-way parity split + aggregate guard."""
    x_vec, p_vec = boson_1d_infinite_correlators(
        thickness - 1, eff_mass, gl_order=gl_order, beta=beta, couplings_1d=couplings_1d
    )
    total = 0.0
    weighted: list[tuple[int, PrecisionDiagnostic]] = []
    for par in ((1,), (-1,)):
        xb = assemble_box_parity_block(x_vec, (thickness,), par)
        pb = assemble_box_parity_block(p_vec, (thickness,), par)
        s_b, diag = boson_entropy_from_xp(xb, pb, guard_config=guard_config, fail_closed=False)
        total += s_b
        weighted.append((1, diag))
    _check_aggregate_block_diagnostics("boson", total, weighted, guard_config, fail_closed)
    return total


def _effective_1d_couplings_for_kperp(
    dim: int,
    mass: float,
    couplings: Mapping[tuple[int, ...], float],
    k_perp: Sequence[float],
) -> tuple[float, dict[int, float]]:
    """Reduce a reflection-symmetric d-D multi-step coupling map at fixed k_perp to a 1D chain.

    For a reflection-symmetric coupling table K(delta) = K(|delta_1|, ..., |delta_d|),
    sum_{signs} K(delta) * (1 - cos(k . delta)) separates at fixed k_perp into
    an effective 1D mass-squared shift plus 1D step couplings J_eff(r_1) for r_1 >= 1:
      omega^2(k_1; k_perp) = m_eff^2 + sum_{r_1 >= 1} 2 J_eff(r_1) (1 - cos(r_1 k_1)).
    """
    # Fail-closed orthorhombic reflection-symmetry check:
    # Factoring cos(k_1 delta_1 + k_perp . delta_perp) -> cos(k_1 |delta_1|) * prod cos(k_mu |delta_mu|)
    # requires equal inversion-paired coupling weight across every single-axis sign flip of delta.
    norm_weights: dict[tuple[int, ...], float] = {}
    for delta, coeff in couplings.items():
        if len(delta) != dim:
            raise ValueError(f"Coupling offset {delta} has wrong dimension for {dim}D")
        d_tup = tuple(int(s) for s in delta)
        neg_tup = tuple(-s for s in d_tup)
        canon_tup = d_tup if d_tup >= neg_tup else neg_tup
        norm_weights[canon_tup] = norm_weights.get(canon_tup, 0.0) + float(coeff)

    def _sym_weight(vec: tuple[int, ...]) -> float:
        neg = tuple(-s for s in vec)
        return norm_weights.get(vec if vec >= neg else neg, 0.0)

    for d_tup, w_ref in norm_weights.items():
        if abs(w_ref) <= 1e-15:
            continue
        for axis in range(dim):
            if d_tup[axis] == 0:
                continue
            flipped = d_tup[:axis] + (-d_tup[axis],) + d_tup[axis + 1 :]
            w_flip = _sym_weight(flipped)
            if abs(w_flip - w_ref) > 1e-12 * max(1.0, abs(w_ref)):
                raise ValueError(
                    f"Non-reflection-symmetric (sheared) coupling offset {d_tup} (weight={w_ref:g}) "
                    f"does not match axis-flipped partner {flipped} (weight={w_flip:g}); "
                    "route sheared couplings to boson_finite_periodic_correlators."
                )

    m2_eff = mass * mass
    c1d: dict[int, float] = {}
    for delta, coeff in couplings.items():
        c = float(coeff)
        r1 = abs(int(delta[0]))
        perp_steps = [abs(int(delta[mu])) for mu in range(1, dim)]
        if r1 == 0 and all(s == 0 for s in perp_steps):
            m2_eff += c
            continue
        cos_perp = 1.0
        for s_mu, k_mu in zip(perp_steps, k_perp):
            if s_mu != 0:
                cos_perp *= math.cos(float(s_mu) * float(k_mu))
        if r1 == 0:
            m2_eff += c * 2.0 * (1.0 - cos_perp)
        else:
            m2_eff += 2.0 * c * (1.0 - cos_perp)
            c1d[r1] = c1d.get(r1, 0.0) + c * cos_perp
    if m2_eff <= 0.0 and not c1d:
        raise ValueError(f"Effective 1D mass-squared is non-positive ({m2_eff:.3e}) at k_perp={k_perp}")
    # Pass sqrt(max(m2_eff, 0)) and put any residual offset into c1d[0] so w2(k1) = m2_eff + sum 2 J (1-cos)
    if m2_eff > 0.0:
        return math.sqrt(m2_eff), c1d
    c1d[0] = m2_eff
    return 0.0, c1d


def boson_slab_entropy_per_cell(
    dim: int,
    thickness: int,
    mass: float = 0.0,
    *,
    transverse_sizes: Sequence[int] | None = None,
    couplings: Mapping[tuple[int, ...], float] | None = None,
    n_quad: int = 40,
    gl_order_1d: int = 32,
    beta: float | None = None,
    zero_mode_mass: float | None = None,
    guard_config: PrecisionGuardConfig = PrecisionGuardConfig(),
    fail_closed: bool = True,
) -> dict[str, Any]:
    """Exact transverse-momentum separation for a d-D bosonic slab of thickness `w`.

    Supports both standard nearest-neighbor Laplacian (`couplings=None`) and
    reflection-symmetric multi-step couplings (`couplings`, e.g. range r <= 3
    for AREA-3 worst-case searches!).
    """
    import numpy as np

    if not (2 <= dim <= 4):
        raise ValueError(f"Slab requires dim in 2..4, got {dim}")
    if thickness < 1:
        raise ValueError(f"thickness must be >= 1, got {thickness}")
    d_perp = dim - 1

    if transverse_sizes is not None:
        t_dims = tuple(int(n) for n in transverse_sizes)
        if len(t_dims) != d_perp:
            raise ValueError(f"Expected {d_perp} transverse sizes, got {t_dims}")
        k_lists = [2.0 * math.pi * np.fft.fftfreq(n) for n in t_dims]
        total = 0.0
        n_modes = math.prod(t_dims)
        for ks in itertools.product(*k_lists):
            if couplings is None:
                m2 = mass * mass + sum(4.0 * (math.sin(0.5 * k) ** 2) for k in ks)
                if m2 <= 0.0:
                    if zero_mode_mass is None:
                        raise ValueError("mass=0 finite periodic slab needs zero_mode_mass > 0 for k_perp=0 mode")
                    m2 = zero_mode_mass * zero_mode_mass
                total += _boson_1d_block_entropy(
                    thickness,
                    math.sqrt(m2),
                    beta=beta,
                    gl_order=gl_order_1d,
                    guard_config=guard_config,
                    fail_closed=fail_closed,
                )
            else:
                eff_m, c1d = _effective_1d_couplings_for_kperp(dim, mass, couplings, [float(k) for k in ks])
                total += _boson_1d_block_entropy(
                    thickness,
                    eff_m,
                    beta=beta,
                    gl_order=gl_order_1d,
                    couplings_1d=c1d,
                    guard_config=guard_config,
                    fail_closed=fail_closed,
                )
        both_sides = total / n_modes
        return {
            "dim": dim,
            "thickness": thickness,
            "mass": mass,
            "transverse_sizes": list(t_dims),
            "entropy_per_transverse_cell": both_sides,
            "entropy_per_surface_cell": 0.5 * both_sides,
        }

    # Infinite transverse limit: graded Gauss-Legendre on [0, pi]^(d-1)
    xi, wi = np.polynomial.legendre.leggauss(n_quad)
    u = 0.5 * (xi + 1.0)
    wu = 0.5 * wi
    k_nodes = math.pi * (u ** 3)
    k_weights = 3.0 * (u ** 2) * wu
    sin2_nodes = 4.0 * (np.sin(0.5 * k_nodes) ** 2)

    both_sides = 0.0
    n_evals = 0
    if couplings is None:
        m2_base = mass * mass
        for idx_tup in itertools.combinations_with_replacement(range(n_quad), d_perp):
            m2 = m2_base + sum(float(sin2_nodes[i]) for i in idx_tup)
            s_val = _boson_1d_block_entropy(
                thickness,
                math.sqrt(m2),
                beta=beta,
                gl_order=gl_order_1d,
                guard_config=guard_config,
                fail_closed=fail_closed,
            )
            counts: dict[int, int] = {}
            for i in idx_tup:
                counts[i] = counts.get(i, 0) + 1
            mult = math.factorial(d_perp)
            for c in counts.values():
                mult //= math.factorial(c)
            w_prod = 1.0
            for i in idx_tup:
                w_prod *= float(k_weights[i])
            both_sides += mult * w_prod * s_val
            n_evals += 1
    else:
        # General multi-step couplings may be anisotropic across transverse axes
        for idx_tup in itertools.product(range(n_quad), repeat=d_perp):
            ks = [float(k_nodes[i]) for i in idx_tup]
            eff_m, c1d = _effective_1d_couplings_for_kperp(dim, mass, couplings, ks)
            s_val = _boson_1d_block_entropy(
                thickness,
                eff_m,
                beta=beta,
                gl_order=gl_order_1d,
                couplings_1d=c1d,
                guard_config=guard_config,
                fail_closed=fail_closed,
            )
            w_prod = 1.0
            for i in idx_tup:
                w_prod *= float(k_weights[i])
            both_sides += w_prod * s_val
            n_evals += 1

    return {
        "dim": dim,
        "thickness": thickness,
        "mass": mass,
        "transverse_sizes": None,
        "n_quad_per_axis": n_quad,
        "unique_1d_chains_evaluated": n_evals,
        "entropy_per_transverse_cell": both_sides,
        "entropy_per_surface_cell": 0.5 * both_sides,
    }


def _check_mi_subtraction_guard(
    *,
    mi_raw: float,
    est_abs_err: float,
    hard_reasons: Sequence[str],
    guard_config: PrecisionGuardConfig,
    fail_closed: bool,
) -> dict[str, Any]:
    """Fail-closed FP64 catastrophic-cancellation guard for I(A, B) = S(A) + S(B) - S(A U B)."""
    reasons = list(hard_reasons)
    if not math.isfinite(mi_raw) or not math.isfinite(est_abs_err):
        reasons.append("mi_non_finite")
    if mi_raw < -est_abs_err:
        reasons.append(f"mi_negative_beyond_noise_floor(mi_raw={mi_raw:.3e},noise={est_abs_err:.3e})")
    denom = max(abs(mi_raw), guard_config.min_entropy_for_rel_check)
    est_rel_err = est_abs_err / denom
    if mi_raw <= 0.0 or est_rel_err > guard_config.max_rel_err:
        reasons.append(
            f"mi_cancellation_cliff(mi_raw={mi_raw:.3e},est_abs_err={est_abs_err:.3e},est_rel_err={est_rel_err:.3e}>{guard_config.max_rel_err:.3e})"
        )
    safe = len(reasons) == 0
    diag = {
        "mi_raw": float(mi_raw),
        "estimated_abs_err": float(est_abs_err),
        "estimated_rel_err": float(est_rel_err),
        "safe": safe,
        "reasons": reasons,
    }
    if fail_closed and not safe:
        raise PrecisionCliffError(
            "FP64 mutual-information cancellation cliff triggered: " + "; ".join(reasons)
        )
    return diag


def boson_mutual_information_1d(
    width_a: int,
    separation: int,
    width_b: int,
    mass: float,
    *,
    x_vec: Any | None = None,
    p_vec: Any | None = None,
    gl_order: int = 32,
    couplings_1d: Mapping[int, float] | None = None,
    guard_config: PrecisionGuardConfig = PrecisionGuardConfig(),
    fail_closed: bool = True,
) -> dict[str, Any]:
    """1D bosonic mutual information I(A, B) = S(A) + S(B) - S(A U B) with cancellation guard."""
    import numpy as np

    if width_a < 1 or width_b < 1 or separation < 1:
        raise ValueError("width_a, separation, and width_b must all be >= 1")
    max_r = width_a + separation + width_b - 1
    if x_vec is None or p_vec is None:
        x_vec, p_vec = boson_1d_infinite_correlators(
            max_r, mass, gl_order=gl_order, couplings_1d=couplings_1d
        )

    idx_a = np.arange(0, width_a, dtype=np.int64)
    idx_b = np.arange(width_a + separation, width_a + separation + width_b, dtype=np.int64)
    idx_ab = np.concatenate([idx_a, idx_b])

    s_a, diag_a = boson_entropy_from_xp(
        x_vec[np.abs(idx_a[:, None] - idx_a[None, :])],
        p_vec[np.abs(idx_a[:, None] - idx_a[None, :])],
        guard_config=guard_config,
        fail_closed=False,
    )
    if width_b == width_a:
        s_b, diag_b = s_a, diag_a
    else:
        s_b, diag_b = boson_entropy_from_xp(
            x_vec[np.abs(idx_b[:, None] - idx_b[None, :])],
            p_vec[np.abs(idx_b[:, None] - idx_b[None, :])],
            guard_config=guard_config,
            fail_closed=False,
        )
    s_ab, diag_ab = boson_entropy_from_xp(
        x_vec[np.abs(idx_ab[:, None] - idx_ab[None, :])],
        p_vec[np.abs(idx_ab[:, None] - idx_ab[None, :])],
        guard_config=guard_config,
        fail_closed=False,
    )

    hard_reasons: list[str] = []
    for tag, d in (("A", diag_a), ("B", diag_b), ("AB", diag_ab)):
        for r in d.reasons:
            if "estimated_rel_err_exceeds_limit" not in r:
                hard_reasons.append(f"{tag}:{r}")

    mi_raw = float(s_a + s_b - s_ab)
    est_abs_err = (
        diag_a.estimated_abs_err
        + diag_b.estimated_abs_err
        + diag_ab.estimated_abs_err
        + 4.0 * DEFAULT_FP64_EPS * (abs(s_a) + abs(s_b) + abs(s_ab))
    )
    mi_diag = _check_mi_subtraction_guard(
        mi_raw=mi_raw,
        est_abs_err=est_abs_err,
        hard_reasons=hard_reasons,
        guard_config=guard_config,
        fail_closed=fail_closed,
    )
    # Only clamp tiny negative roundoff within [-est_abs_err, 0] when fail_closed=False
    mi_reported = 0.0 if (-est_abs_err <= mi_raw < 0.0) else mi_raw
    return {
        "mutual_info": mi_reported,
        "mutual_info_raw": mi_raw,
        "s_a": s_a,
        "s_b": s_b,
        "s_ab": s_ab,
        "mi_diagnostic": mi_diag,
    }


def boson_mutual_information_slabs(
    dim: int,
    width_a: int,
    separation: int,
    width_b: int,
    mass: float = 0.0,
    *,
    n_quad: int = 32,
    gl_order_1d: int = 32,
    guard_config: PrecisionGuardConfig = PrecisionGuardConfig(),
    fail_closed: bool = True,
) -> dict[str, Any]:
    """Exact mutual information per transverse area I(A, B)/A between facing slabs.

    Propagates full FP64 subtraction error budgets across every transverse
    momentum mode (never silently clamping cancellation noise to 0) and uses a
    separation-graded 2-panel k_perp quadrature resolving |k_perp| <= 4/separation.
    """
    import numpy as np

    if not (2 <= dim <= 4):
        raise ValueError(f"Slab mutual information requires dim in 2..4, got {dim}")
    if width_a < 1 or width_b < 1 or separation < 1:
        raise ValueError("width_a, separation, and width_b must all be >= 1")

    d_perp = dim - 1
    # 2-panel separation-graded quadrature on [0, pi]:
    # Panel 1 resolves [0, k_split] with k = k_split * u^2 where I_1D(k_perp) peaks;
    # Panel 2 resolves [k_split, pi] with standard Gauss-Legendre.
    n1 = max(8, n_quad // 2)
    n2 = max(8, n_quad - n1)
    k_split = min(0.5 * math.pi, 4.0 / float(max(1, separation)))

    xi1, wi1 = np.polynomial.legendre.leggauss(n1)
    u1 = 0.5 * (xi1 + 1.0)
    wu1 = 0.5 * wi1
    k1 = k_split * (u1 ** 2)
    w1 = (k_split / math.pi) * (2.0 * u1 * wu1)

    xi2, wi2 = np.polynomial.legendre.leggauss(n2)
    k2 = 0.5 * (math.pi - k_split) * xi2 + 0.5 * (math.pi + k_split)
    w2 = (0.5 * (math.pi - k_split) / math.pi) * wi2

    k_nodes = np.concatenate([k1, k2])
    k_weights = np.concatenate([w1, w2])
    n_tot_q = len(k_nodes)
    sin2_nodes = 4.0 * (np.sin(0.5 * k_nodes) ** 2)

    total_i_raw = 0.0
    total_est_abs_err = 0.0
    hard_reasons: list[str] = []
    m2_base = mass * mass
    for idx_tup in itertools.combinations_with_replacement(range(n_tot_q), d_perp):
        m2 = m2_base + sum(float(sin2_nodes[i]) for i in idx_tup)
        res_1d = boson_mutual_information_1d(
            width_a,
            separation,
            width_b,
            math.sqrt(m2),
            gl_order=gl_order_1d,
            guard_config=guard_config,
            fail_closed=False,
        )
        d1 = res_1d["mi_diagnostic"]
        for r in d1["reasons"]:
            if not r.startswith("mi_cancellation_cliff") and not r.startswith("mi_negative_beyond_noise_floor"):
                if r not in hard_reasons:
                    hard_reasons.append(r)

        counts: dict[int, int] = {}
        for i in idx_tup:
            counts[i] = counts.get(i, 0) + 1
        mult = math.factorial(d_perp)
        for c in counts.values():
            mult //= math.factorial(c)
        w_prod = 1.0
        for i in idx_tup:
            w_prod *= float(k_weights[i])
        weight = mult * w_prod
        total_i_raw += weight * res_1d["mutual_info_raw"]
        total_est_abs_err += weight * d1["estimated_abs_err"]

    mi_diag = _check_mi_subtraction_guard(
        mi_raw=total_i_raw,
        est_abs_err=total_est_abs_err,
        hard_reasons=hard_reasons,
        guard_config=guard_config,
        fail_closed=fail_closed,
    )
    mi_reported = 0.0 if (-total_est_abs_err <= total_i_raw < 0.0) else total_i_raw
    return {
        "dim": dim,
        "width_a": width_a,
        "separation": separation,
        "width_b": width_b,
        "mass": mass,
        "n_quad_per_axis": n_tot_q,
        "k_split": k_split,
        "mutual_info_per_area": mi_reported,
        "mutual_info_raw": total_i_raw,
        "mi_diagnostic": mi_diag,
    }


# =============================================================================
# 6. FERMIONIC ENTANGLEMENT ENGINE (FP64 + 50-DIGIT MPMATH)
# =============================================================================


def _fermion_mode_entropy_fp64(lam_arr: Any) -> float:
    """Compute sum_k (-lam ln lam - (1-lam) ln(1-lam)) stably via log1p."""
    import numpy as np

    lam = np.asarray(lam_arr, dtype=np.float64)
    t = np.minimum(np.maximum(lam, 0.0), np.maximum(1.0 - lam, 0.0))
    pos = t > 0.0
    tp = t[pos]
    return float(np.sum(-tp * np.log(tp) - (1.0 - tp) * np.log1p(-tp)))


def fermion_entropy_from_corr(
    c_mat: Any,
    *,
    guard_config: PrecisionGuardConfig = PrecisionGuardConfig(),
    fail_closed: bool = True,
) -> tuple[float, PrecisionDiagnostic]:
    """Entanglement entropy of a free-fermion subsystem from correlation matrix C_A."""
    import numpy as np

    c = np.asarray(c_mat)
    n = c.shape[0]
    if n == 0:
        diag = PrecisionDiagnostic("fermion", 0, 0.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, True, ())
        return 0.0, diag
    c_herm = 0.5 * (c + c.conj().T)
    eigs = np.linalg.eigvalsh(c_herm).real
    entropy = _fermion_mode_entropy_fp64(eigs)
    diag = check_fermion_fp64_guard(
        matrix_dim=n,
        entropy=entropy,
        raw_eigenvalues=eigs.tolist(),
        config=guard_config,
        fail_closed=fail_closed,
    )
    return entropy, diag


def fermion_entropy_from_corr_mpmath(c_mat: Sequence[Sequence[Any]], *, dps: int = 50) -> Any:
    """Arbitrary-precision mpmath free-fermion entanglement entropy via mp.eigh.

    Use `dps >= 70` for inhomogeneous rainbow chains (AREA-2 Family 2), where
    IEEE-754 float64 fails at h = 0.5, L = 64 (2027-01-01 plan amendment).
    """
    import mpmath as mp

    with mp.workdps(dps):
        n = len(c_mat)
        if n == 0:
            return mp.mpf("0")
        C = mp.matrix([[mp.mpf(c_mat[i][j]) for j in range(n)] for i in range(n)])
        for i in range(n):
            for j in range(i + 1, n):
                avg = (C[i, j] + C[j, i]) / 2
                C[i, j] = avg
                C[j, i] = avg
        eigs, _ = mp.eigh(C)
        total = mp.mpf("0")
        for lam in eigs:
            if lam > 0 and lam < 1:
                total += -lam * mp.log(lam) - (1 - lam) * mp.log(1 - lam)
        return total


def fermion_1d_half_filling_correlator(max_r: int) -> Any:
    """Exact 1D infinite half-filled free-fermion correlator C(r) = sin(pi r / 2)/(pi r)."""
    import numpy as np

    r = np.arange(max_r + 1, dtype=np.float64)
    c = np.zeros(max_r + 1, dtype=np.float64)
    c[0] = 0.5
    odd = (np.arange(max_r + 1) % 2) == 1
    idx = np.arange(max_r + 1)[odd]
    c[odd] = np.where(((idx - 1) // 2) % 2 == 0, 1.0, -1.0) / (math.pi * idx)
    return c


def fermion_2d_tight_binding_correlator(
    max_r: int,
    *,
    mu: float = 0.0,
    n_quad: int = 1024,
) -> Any:
    """Exact 2D infinite square-lattice tight-binding fermion correlator C(dx, dy).

    Dispersion: eps(k_x, k_y) = -2 (cos k_x + cos k_y) <= mu.
    At half-filling (mu = 0), uses the exact closed-form identity:
      C(dx, dy) = (1/2) * sinc((dx + dy)/2) * sinc((dx - dy)/2)
    with zero quadrature error!
    For mu in (-4, 0), integrates k_x analytically for each k_y in [-k_max, k_max]:
      C(dx, dy) = (1/pi^2) int_0^{k_max} cos(k_y dy) * [sin(k_x(k_y) dx)/dx] dk_y
    with k_x(k_y) = arccos(-mu/2 - cos k_y), computed via Gauss-Legendre in pure numpy!
    """
    import numpy as np

    if abs(mu) < 1e-15:
        r = np.arange(max_r + 1, dtype=np.float64)
        dx = r[:, None]
        dy = r[None, :]
        # np.sinc(u) = sin(pi u) / (pi u)
        return 0.5 * np.sinc(0.5 * (dx + dy)) * np.sinc(0.5 * (dx - dy))

    if not (-4.0 < mu < 4.0):
        raise ValueError(f"Chemical potential mu must lie strictly inside (-4, 4), got {mu}")
    if mu > 0.0:
        # Particle-hole symmetry: C_mu(r) = delta_{r,0} - (-1)^{dx+dy} C_{-mu}(r)
        c_neg = fermion_2d_tight_binding_correlator(max_r, mu=-mu, n_quad=n_quad)
        r = np.arange(max_r + 1, dtype=np.int64)
        parity = np.where((r[:, None] + r[None, :]) % 2 == 0, 1.0, -1.0)
        res = -parity * c_neg
        res[0, 0] += 1.0
        return res

    # mu in (-4, 0): smooth convex Fermi sea |k_y| <= k_max = arccos(-1 - mu/2)
    k_max = math.acos(-1.0 - 0.5 * mu)
    # Substitute k_y = k_max * sin(theta), theta in [0, pi/2], eliminating the
    # square-root derivative singularity of k_x(k_y) at k_y = k_max!
    xi, wi = np.polynomial.legendre.leggauss(n_quad)
    th = 0.25 * math.pi * (xi + 1.0)
    w_th = 0.25 * math.pi * wi
    ky = k_max * np.sin(th)
    dky = k_max * np.cos(th) * w_th
    arg = np.clip(-0.5 * mu - np.cos(ky), -1.0, 1.0)
    kx_lim = np.arccos(arg)

    r_vals = np.arange(max_r + 1, dtype=np.float64)
    # A[dx, q] = sin(kx_lim[q] * dx) / dx (and kx_lim[q] at dx=0)
    a_mat = np.empty((max_r + 1, n_quad), dtype=np.float64)
    a_mat[0, :] = kx_lim
    if max_r >= 1:
        dx_pos = r_vals[1:, None]
        a_mat[1:, :] = np.sin(dx_pos * kx_lim[None, :]) / dx_pos
    b_mat = np.cos(r_vals[:, None] * ky[None, :]) * dky[None, :]
    c_tab = (a_mat @ b_mat.T) / (math.pi * math.pi)
    # Symmetrize explicitly in (dx, dy)
    return 0.5 * (c_tab + c_tab.T)


def fermion_2d_circular_fs_correlator(max_r: int, k_f: float) -> Any:
    """Exact 2D circular Fermi-sea correlator C(dx, dy) = k_F J_1(k_F |r|) / (2 pi |r|)."""
    import numpy as np
    from scipy.special import j1

    if not (0.0 < k_f < math.pi):
        raise ValueError(f"Circular Fermi sea inside 2D BZ requires 0 < k_f < pi, got {k_f}")
    r = np.arange(max_r + 1, dtype=np.float64)
    dist = np.hypot(r[:, None], r[None, :])
    c = np.zeros_like(dist)
    c[0, 0] = (k_f * k_f) / (4.0 * math.pi)
    nz = dist > 0.0
    c[nz] = (k_f * j1(k_f * dist[nz])) / (2.0 * math.pi * dist[nz])
    return c


def gioev_klich_2d_square_box_coeff(
    mode: str,
    *,
    mu: float = 0.0,
    k_f: float | None = None,
) -> float:
    """Exact Gioev-Klich / Widom L ln L prefactor (quant-ph/0504151, Eq. (1)) for a 2D L x L box.

    Eq. (1) in nats (and identically in bits with log_2 L):
      c_log = (1 / (2 pi)) * (1 / 12) * int_{dOmega} dS_x int_{dGamma} dS_p |n_x . n_p|.

    For any axis-symmetric convex 2D Fermi sea with maximum extent k_max along both
    coordinate axes (and an axis-aligned unit square Omega = [0, 1]^2):
      - Each of 2 vertical edges of dOmega contributes int_{dGamma} |dk_y| = 4 k_max
      - Each of 2 horizontal edges of dOmega contributes int_{dGamma} |dk_x| = 4 k_max
      -> Total phase-space boundary integral = 16 k_max
      -> c_log = (16 k_max) / (24 pi) = 2 k_max / (3 pi).
    """
    if mode == "tight_binding":
        if not (-4.0 < mu < 4.0):
            raise ValueError(f"mu must lie in (-4, 4), got {mu}")
        k_max = math.acos(-1.0 - 0.5 * (-abs(mu)))
        return (2.0 * k_max) / (3.0 * math.pi)
    if mode == "circular":
        if k_f is None or not (0.0 < k_f < math.pi):
            raise ValueError(f"circular mode requires 0 < k_f < pi, got {k_f}")
        return (2.0 * float(k_f)) / (3.0 * math.pi)
    if mode == "square_fs":
        if k_f is None or not (0.0 < k_f < math.pi):
            raise ValueError(f"square_fs mode requires 0 < k_f < pi, got {k_f}")
        return (2.0 * float(k_f)) / (3.0 * math.pi)
    raise ValueError(f"Unknown mode {mode!r}")


def fermion_quadratic_hamiltonian_correlator(
    h_mat: Any,
    *,
    mu: float = 0.0,
    beta: float | None = None,
    occupied_indices: Sequence[int] | None = None,
    quench_h_final: Any | None = None,
    quench_time: float = 0.0,
) -> Any:
    """Correlation matrix C_{ij} = <c_i^dag c_j> for any quadratic fermion Hamiltonian.

    Supports ground states, thermal states (`beta`), arbitrary Fock excited
    eigenstates (`occupied_indices`), and unitary quenches (`quench_h_final`, `quench_time`).
    """
    import numpy as np

    h = np.asarray(h_mat)
    h = 0.5 * (h + h.conj().T)
    eigs, vecs = np.linalg.eigh(h)
    if occupied_indices is not None:
        occ = np.zeros(len(eigs), dtype=np.float64)
        for idx in occupied_indices:
            occ[int(idx)] = 1.0
    elif beta is not None:
        if beta <= 0.0:
            raise ValueError(f"beta must be > 0, got {beta}")
        x = np.clip(beta * (eigs - mu), -700.0, 700.0)
        occ = 1.0 / (1.0 + np.exp(x))
    else:
        occ = (eigs <= mu).astype(np.float64)
    # C_{ij} = <c_i^dag c_j> = sum_a occ_a U_{i,a}^* U_{j,a}
    c0 = (vecs.conj() * occ[None, :]) @ vecs.T
    if quench_h_final is not None:
        hf = np.asarray(quench_h_final)
        hf = 0.5 * (hf + hf.conj().T)
        ef, vf = np.linalg.eigh(hf)
        u_t = (vf * np.exp(-1j * ef * float(quench_time))[None, :]) @ vf.conj().T
        # c(t) = U_t c(0) -> C(t) = U_t^* C(0) U_t^T
        return u_t.conj() @ c0 @ u_t.T
    return c0


def fermion_box_entropy(
    corr_table: Any,
    shape: Sequence[int],
    *,
    use_symmetry: bool = True,
    use_axis_degeneracy: bool = True,
    guard_config: PrecisionGuardConfig = PrecisionGuardConfig(),
    fail_closed: bool = True,
) -> dict[str, Any]:
    """Free-fermion entanglement entropy of a d-D box from symmetric Toeplitz correlator."""
    dims = tuple(int(L) for L in shape)
    dim = len(dims)
    if not use_symmetry:
        sites = box_sites(dims)
        c_a = assemble_full_matrix_from_kernel(corr_table, sites)
        ent, diag = fermion_entropy_from_corr(c_a, guard_config=guard_config, fail_closed=fail_closed)
        return {
            "entropy": ent,
            "surface_faces": box_surface_faces(dims),
            "use_symmetry": False,
            "diagnostics": [diag.to_dict()],
        }

    is_cube = all(L == dims[0] for L in dims)
    if is_cube and use_axis_degeneracy:
        _assert_axis_permutation_symmetry(corr_table, context="fermionic")
        sectors = _cube_parity_classes(dim)
    else:
        sectors = [(par, 1) for par in itertools.product((1, -1), repeat=dim)]
    total_ent = 0.0
    diags: list[dict[str, Any]] = []
    weighted: list[tuple[int, PrecisionDiagnostic]] = []
    for par, mult in sectors:
        cb = assemble_box_parity_block(corr_table, dims, par)
        s_b, diag = fermion_entropy_from_corr(cb, guard_config=guard_config, fail_closed=False)
        total_ent += mult * s_b
        weighted.append((mult, diag))
        d = diag.to_dict()
        d["parity"] = list(par)
        d["multiplicity"] = mult
        diags.append(d)

    _check_aggregate_block_diagnostics("fermion", total_ent, weighted, guard_config, fail_closed)
    return {
        "entropy": total_ent,
        "surface_faces": box_surface_faces(dims),
        "use_symmetry": True,
        "diagnostics": diags,
    }


def fermion_ball_entropy(
    corr_table: Any,
    dim: int,
    radius: float,
    *,
    center_shift: float = 0.0,
    use_symmetry: bool = True,
    guard_config: PrecisionGuardConfig = PrecisionGuardConfig(),
    fail_closed: bool = True,
) -> dict[str, Any]:
    """Free-fermion entanglement entropy of a d-D Euclidean ball."""
    sites = ball_sites(dim, radius, center_shift=center_shift)
    faces = ball_surface_faces(sites)
    if not sites:
        return {"entropy": 0.0, "n_sites": 0, "surface_faces": 0, "diagnostics": []}
    if not use_symmetry:
        c_a = assemble_full_matrix_from_kernel(corr_table, sites)
        ent, diag = fermion_entropy_from_corr(c_a, guard_config=guard_config, fail_closed=fail_closed)
        return {
            "entropy": ent,
            "n_sites": len(sites),
            "surface_faces": faces,
            "use_symmetry": False,
            "diagnostics": [diag.to_dict()],
        }

    blocks = assemble_ball_parity_blocks(corr_table, dim, radius, center_shift=center_shift)
    total_ent = 0.0
    diags: list[dict[str, Any]] = []
    weighted: list[tuple[int, PrecisionDiagnostic]] = []
    for par, cb in blocks:
        s_b, diag = fermion_entropy_from_corr(cb, guard_config=guard_config, fail_closed=False)
        total_ent += s_b
        weighted.append((1, diag))
        d = diag.to_dict()
        d["parity"] = list(par)
        diags.append(d)
    _check_aggregate_block_diagnostics("fermion", total_ent, weighted, guard_config, fail_closed)
    return {
        "entropy": total_ent,
        "n_sites": len(sites),
        "surface_faces": faces,
        "use_symmetry": True,
        "diagnostics": diags,
    }


def fermion_slab_entropy_per_cell(
    dim: int,
    thickness: int,
    *,
    mu: float = 0.0,
    transverse_sizes: Sequence[int] | None = None,
    n_quad: int = 64,
    guard_config: PrecisionGuardConfig = PrecisionGuardConfig(),
    fail_closed: bool = True,
) -> dict[str, Any]:
    """Exact transverse-momentum separation for a d-D tight-binding free-fermion slab.

    For each fixed transverse momentum k_perp, the effective 1D hopping chain has
    chemical potential mu_eff(k_perp) = mu + 2 * sum_{j=2}^d cos(k_j).
    If |mu_eff| >= 2, the 1D chain is completely empty or filled (S = 0);
    otherwise it has Fermi momentum k_F = arccos(-mu_eff / 2) and exact correlator
    C_1D(r) = sin(k_F r) / (pi r), C_1D(0) = k_F / pi.
    """
    import numpy as np

    if not (2 <= dim <= 4):
        raise ValueError(f"Slab requires dim in 2..4, got {dim}")
    if thickness < 1:
        raise ValueError(f"thickness must be >= 1, got {thickness}")
    d_perp = dim - 1
    r_vec = np.arange(thickness, dtype=np.float64)

    def s_1d_for_mu_eff(mu_eff: float) -> float:
        if mu_eff <= -2.0 or mu_eff >= 2.0:
            return 0.0
        kf = math.acos(-0.5 * mu_eff)
        c_vec = np.empty(thickness, dtype=np.float64)
        c_vec[0] = kf / math.pi
        if thickness > 1:
            c_vec[1:] = np.sin(kf * r_vec[1:]) / (math.pi * r_vec[1:])
        tot = 0.0
        weighted: list[tuple[int, PrecisionDiagnostic]] = []
        for par in ((1,), (-1,)):
            cb = assemble_box_parity_block(c_vec, (thickness,), par)
            s_b, diag = fermion_entropy_from_corr(cb, guard_config=guard_config, fail_closed=False)
            tot += s_b
            weighted.append((1, diag))
        _check_aggregate_block_diagnostics("fermion", tot, weighted, guard_config, fail_closed)
        return tot

    if transverse_sizes is not None:
        t_dims = tuple(int(n) for n in transverse_sizes)
        if len(t_dims) != d_perp:
            raise ValueError(f"Expected {d_perp} transverse sizes, got {t_dims}")
        k_lists = [2.0 * math.pi * np.fft.fftfreq(n) for n in t_dims]
        total = 0.0
        for ks in itertools.product(*k_lists):
            mu_eff = mu + 2.0 * sum(math.cos(float(k)) for k in ks)
            total += s_1d_for_mu_eff(mu_eff)
        both_sides = total / math.prod(t_dims)
        return {
            "dim": dim,
            "thickness": thickness,
            "mu": mu,
            "transverse_sizes": list(t_dims),
            "entropy_per_transverse_cell": both_sides,
            "entropy_per_surface_cell": 0.5 * both_sides,
        }

    # Infinite transverse limit: split Gauss-Legendre panels at exact Fermi-surface
    # band-edge cusps k_c = arccos((+/- 2 - mu) / 2) in (0, pi) so quadrature
    # never integrates across a discontinuous derivative!
    cusps: list[float] = [0.0, math.pi]
    for edge_val in (-2.0, 2.0):
        arg = 0.5 * (edge_val - mu)
        if -1.0 + 1e-12 < arg < 1.0 - 1e-12:
            cusps.append(math.acos(arg))
    if d_perp > 1:
        for edge_val in (-4.0, 0.0, 4.0):
            arg = 0.5 * (edge_val - mu)
            if -1.0 + 1e-12 < arg < 1.0 - 1e-12:
                cusps.append(math.acos(arg))
    panel_edges = sorted({round(c, 12) for c in cusps})
    n_panels = len(panel_edges) - 1
    pts_per_panel = max(8, (n_quad + n_panels - 1) // n_panels)
    xi, wi = np.polynomial.legendre.leggauss(pts_per_panel)
    k_list: list[Any] = []
    w_list: list[Any] = []
    for a_e, b_e in zip(panel_edges[:-1], panel_edges[1:]):
        k_list.append(0.5 * (b_e - a_e) * xi + 0.5 * (b_e + a_e))
        w_list.append((0.5 * (b_e - a_e) / math.pi) * wi)
    k_nodes = np.concatenate(k_list)
    k_weights = np.concatenate(w_list)
    n_eff_quad = len(k_nodes)
    cos_nodes = 2.0 * np.cos(k_nodes)

    both_sides = 0.0
    for idx_tup in itertools.combinations_with_replacement(range(n_eff_quad), d_perp):
        mu_eff = mu + sum(float(cos_nodes[i]) for i in idx_tup)
        s_val = s_1d_for_mu_eff(mu_eff)
        counts: dict[int, int] = {}
        for i in idx_tup:
            counts[i] = counts.get(i, 0) + 1
        mult = math.factorial(d_perp)
        for c in counts.values():
            mult //= math.factorial(c)
        w_prod = 1.0
        for i in idx_tup:
            w_prod *= float(k_weights[i])
        both_sides += mult * w_prod * s_val

    return {
        "dim": dim,
        "thickness": thickness,
        "mu": mu,
        "transverse_sizes": None,
        "n_quad_per_axis": n_eff_quad,
        "panel_edges": panel_edges,
        "entropy_per_transverse_cell": both_sides,
        "entropy_per_surface_cell": 0.5 * both_sides,
    }


# =============================================================================
# 7. MANDATORY A1 FOUR-CHECK BENCHMARK VERIFICATION SUITE
# =============================================================================


def run_a1_check1_1d_fermion(
    sizes: Sequence[int] = (16, 32, 64, 128, 256, 512),
) -> dict[str, Any]:
    """A1 Check 1: 1D gapless half-filled free-fermion chain, S(L) ~ (1/3) ln L."""
    t0 = time.perf_counter()
    c_tab = fermion_1d_half_filling_correlator(max(sizes) - 1)
    rows: list[dict[str, Any]] = []
    entropies: list[float] = []
    for L in sizes:
        res = fermion_box_entropy(c_tab[:L], (L,), use_symmetry=True, fail_closed=True)
        ent = res["entropy"]
        entropies.append(ent)
        rows.append({"L": int(L), "S": ent})

    fit = ols_fit([[1.0, math.log(float(L))] for L in sizes], entropies)
    slope_ols = fit["beta"][1]
    slope_top2 = (entropies[-1] - entropies[-2]) / math.log(float(sizes[-1]) / float(sizes[-2]))
    target = 1.0 / 3.0
    rel_err_ols = abs(slope_ols - target) / target
    rel_err_top2 = abs(slope_top2 - target) / target
    passed = rel_err_ols < A1_CHECK1_MAX_REL_ERR and rel_err_top2 < A1_CHECK1_MAX_REL_ERR

    return {
        "check": "A1_Check1_1D_Gapless_Fermion",
        "epistemic_label": EPISTEMIC_LABEL,
        "target_c_log": target,
        "sizes": list(sizes),
        "measurements": rows,
        "fitted_c_log_ols": slope_ols,
        "fitted_c_log_top2": slope_top2,
        "fitted_intercept": fit["beta"][0],
        "r2": fit["r2"],
        "rel_err_ols": rel_err_ols,
        "rel_err_top2": rel_err_top2,
        "tolerance": A1_CHECK1_MAX_REL_ERR,
        "passed": passed,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def run_a1_check2_3d_massless_boson(
    plate_thickness: int = 24,
    cube_sizes: Sequence[int] = (4, 6, 8, 10, 12, 14, 16),
    n_quad_plate: int = 40,
    n_quad_plate_check: int = 60,
) -> dict[str, Any]:
    """A1 Check 2: 3D massless free scalar on endless cubic lattice (step 1).

    Computes independently from scratch:
      1. Endless plate of thickness 24 (one / 2 per surface cell) via exact
         transverse momentum separation, verified by quadrature order doubling;
      2. Cubic boxes L x L x L via Schwinger-Bessel infinite-lattice correlators
         and exact 8-block (4-class) reflection symmetry, extracting surface
         entropy density sigma_cube from S(L) = 6 sigma_cube L^2 + c_edge L + c_0.
    """
    t0 = time.perf_counter()
    plate_lo = boson_slab_entropy_per_cell(3, plate_thickness, mass=0.0, n_quad=n_quad_plate)
    plate_hi = boson_slab_entropy_per_cell(3, plate_thickness, mass=0.0, n_quad=n_quad_plate_check)
    sigma_plate = plate_hi["entropy_per_surface_cell"]
    quad_rel_diff = abs(sigma_plate - plate_lo["entropy_per_surface_cell"]) / max(abs(sigma_plate), 1e-30)

    # Also check Schwinger-Bessel discrete Laplacian identity P(r) = 6 X(r) - sum_{nb} X(r+nb)
    max_L = max(cube_sizes)
    x_tab, p_tab = boson_nd_infinite_correlators(3, max_L, mass=0.0)
    # Verify Laplacian identity on interior offsets r in [0..max_L-1]^3
    lap_max_err = 0.0
    for r0 in range(max_L):
        for r1 in range(r0, max_L):
            for r2 in range(r1, max_L):
                nb_sum = (
                    x_tab[abs(r0 - 1), r1, r2]
                    + x_tab[r0 + 1, r1, r2]
                    + x_tab[r0, abs(r1 - 1), r2]
                    + x_tab[r0, r1 + 1, r2]
                    + x_tab[r0, r1, abs(r2 - 1)]
                    + x_tab[r0, r1, r2 + 1]
                )
                p_from_x = 6.0 * float(x_tab[r0, r1, r2]) - float(nb_sum)
                err = abs(p_from_x - float(p_tab[r0, r1, r2]))
                if err > lap_max_err:
                    lap_max_err = err

    cube_rows: list[dict[str, Any]] = []
    for L in cube_sizes:
        res = boson_box_entropy(
            3,
            (L, L, L),
            mass=0.0,
            use_symmetry=True,
            use_axis_degeneracy=True,
            correlator_tables=(x_tab[:L, :L, :L], p_tab[:L, :L, :L]),
            fail_closed=True,
        )
        cube_rows.append(
            {
                "L": int(L),
                "S": res["entropy"],
                "surface_faces": res["surface_faces"],
                "S_per_surface_face": res["entropy_per_surface_face"],
            }
        )

    # Fit S(L) / (6 L^2) = sigma_cube + c_edge / L + c_const / L^2
    fit_cube = ols_fit(
        [[1.0, 1.0 / float(r["L"]), 1.0 / (float(r["L"]) ** 2)] for r in cube_rows],
        [r["S_per_surface_face"] for r in cube_rows],
    )
    sigma_cube = fit_cube["beta"][0]
    plate_vs_cube_rel_diff = abs(sigma_cube - sigma_plate) / max(abs(sigma_plate), 1e-30)

    # Clean-room internal self-consistency pass criteria:
    # 1. Quadrature convergence < 1e-6 on 24-thick endless plate;
    # 2. Schwinger-Bessel Laplacian identity residual < 1e-12;
    # 3. Extrapolated cubic-box surface density agrees with 24-thick plate within 1%.
    passed = (
        quad_rel_diff < 1e-6
        and lap_max_err < 1e-12
        and plate_vs_cube_rel_diff < 0.01
        and sigma_plate > 0.0
    )

    return {
        "check": "A1_Check2_3D_Massless_Boson",
        "epistemic_label": EPISTEMIC_LABEL,
        "plate_thickness": plate_thickness,
        "plate_both_sides_per_cell": plate_hi["entropy_per_transverse_cell"],
        "plate_per_surface_cell": sigma_plate,
        "plate_per_surface_cell_low_quad": plate_lo["entropy_per_surface_cell"],
        "plate_quad_rel_diff": quad_rel_diff,
        "schwinger_laplacian_max_err": lap_max_err,
        "cube_measurements": cube_rows,
        "cube_extrapolated_sigma": sigma_cube,
        "cube_fit_r2": fit_cube["r2"],
        "plate_vs_cube_rel_diff": plate_vs_cube_rel_diff,
        "passed": passed,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def run_a1_check3_2d_fermion_gioev_klich(
    sizes: Sequence[int] = (12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 72),
    mu_primary: float = -1.0,
    mu_half_filling: float = 0.0,
) -> dict[str, Any]:
    """A1 Check 3: 2D square-lattice tight-binding free fermions vs Gioev-Klich (quant-ph/0504151).

    Tests BOTH:
      1. Smooth convex tight-binding Fermi surface at `mu_primary` (default -1.0,
         zero Van Hove singularities), fitting S(L)/L = c_area + c_log * ln(L) + c_const / L;
      2. Half-filled tight-binding square lattice (mu = 0.0, exact analytic sinc
         correlator, diamond Fermi surface with exact Widom c_log = 2/3).
    Verifies c_log matches the exact Gioev-Klich / Widom integral within 3%.
    """
    t0 = time.perf_counter()
    max_L = max(sizes)

    def run_mu(mu_val: float, label: str) -> dict[str, Any]:
        c_tab = fermion_2d_tight_binding_correlator(max_L - 1, mu=mu_val, n_quad=1024)
        exact_c_log = gioev_klich_2d_square_box_coeff("tight_binding", mu=mu_val)
        rows: list[dict[str, Any]] = []
        y_per_l: list[float] = []
        for L in sizes:
            res = fermion_box_entropy(
                c_tab[:L, :L],
                (L, L),
                use_symmetry=True,
                use_axis_degeneracy=True,
                fail_closed=True,
            )
            ent = res["entropy"]
            y_per_l.append(ent / float(L))
            rows.append({"L": int(L), "S": ent, "S_over_L": ent / float(L)})

        # Fit 1: S(L)/L = c_area + c_log * ln(L) + c_const / L (exact finite-size corner/constant term)
        fit_3term = ols_fit([[1.0, math.log(float(L)), 1.0 / float(L)] for L in sizes], y_per_l)
        c_log_3term = fit_3term["beta"][1]
        rel_err_3term = abs(c_log_3term - exact_c_log) / exact_c_log

        # Fit 2: 2-term S(L)/L = c_area + c_log * ln(L) on upper sizes (L >= 32)
        upper_idx = [i for i, L in enumerate(sizes) if L >= 32]
        fit_2term = ols_fit(
            [[1.0, math.log(float(sizes[i]))] for i in upper_idx],
            [y_per_l[i] for i in upper_idx],
        )
        c_log_2term = fit_2term["beta"][1]
        rel_err_2term = abs(c_log_2term - exact_c_log) / exact_c_log

        return {
            "label": label,
            "mu": mu_val,
            "gioev_klich_exact_c_log": exact_c_log,
            "measurements": rows,
            "fitted_c_log_3term": c_log_3term,
            "fitted_c_area_3term": fit_3term["beta"][0],
            "fitted_c_const_3term": fit_3term["beta"][2],
            "rel_err_3term": rel_err_3term,
            "r2_3term": fit_3term["r2"],
            "fitted_c_log_2term_upper": c_log_2term,
            "rel_err_2term_upper": rel_err_2term,
            "passed_3pct": rel_err_3term < A1_CHECK3_MAX_REL_ERR and rel_err_2term < A1_CHECK3_MAX_REL_ERR,
        }

    smooth_res = run_mu(mu_primary, "tight_binding_smooth_convex")
    half_res = run_mu(mu_half_filling, "tight_binding_half_filling")
    passed = smooth_res["passed_3pct"] and half_res["passed_3pct"]

    return {
        "check": "A1_Check3_2D_Fermion_Gioev_Klich",
        "epistemic_label": EPISTEMIC_LABEL,
        "reference": "quant-ph/0504151 (Gioev & Klich 2006, Eq. (1))",
        "sizes": list(sizes),
        "tolerance": A1_CHECK3_MAX_REL_ERR,
        "smooth_convex": smooth_res,
        "half_filling": half_res,
        "passed": passed,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def run_a1_check4_precision_cliff_mpmath(
    dps: int = 50,
    boson_block_len: int = 8,
    boson_masses: Sequence[float] = (1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10, 1e-12),
    boson_heavy_masses: Sequence[float] = (2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 500.0, 2000.0),
    boson_coupling_ranges: Sequence[tuple[int, float]] = (
        (1, 1.0),
        (2, 10.0),
        (4, 100.0),
        (6, 1e4),
        (8, 1e6),
        (8, 1e9),
    ),
    fermion_block_len: int = 8,
    fermion_gaps: Sequence[float] = (0.1, 1.0, 5.0, 20.0, 100.0, 500.0, 2000.0, 10000.0, 50000.0),
) -> dict[str, Any]:
    """A1 Check 4: 50-digit mpmath vs IEEE-754 FP64 precision-cliff probe & guard verification.

    Probes FOUR regimes where FP64 loses precision (rel_err > 1e-8):
      1. Bosonic massless / IR-ill-conditioned regime (mass -> 0, cond(X) -> 10^12+);
      2. Bosonic heavy-gap / near-1/2 symplectic regime (nu_k - 1/2 -> 10^-16);
      3. Bosonic variable coupling range & stiffness (r_max = 1..8, J = 1..10^9);
      4. Fermionic gapped staggered-potential chain (lambda_k -> {0, 1} within 10^-16).

    Verifies that our fail-closed precision guard catches every cliff point where
    actual rel_err > 1e-8 while passing clean benchmark matrices!
    """
    import mpmath as mp
    import numpy as np

    t0 = time.perf_counter()
    n_ring = 32
    boson_ir_rows: list[dict[str, Any]] = []
    ir_cliff_cond: float | None = None
    ir_cliff_mass: float | None = None

    with mp.workdps(dps):
        two_pi_over_n = 2 * mp.pi / n_ring
        cos_kr = [[mp.cos(two_pi_over_n * k * r) for k in range(n_ring)] for r in range(boson_block_len)]
        sin2_k = [4 * (mp.sin(mp.pi * k / n_ring) ** 2) for k in range(n_ring)]

        for m_val in boson_masses:
            m_mp = mp.mpf(str(m_val))
            m2 = m_mp * m_mp
            om_mp = [mp.sqrt(m2 + s2) for s2 in sin2_k]
            x_vec_mp = [
                sum(cos_kr[r][k] / (2 * om_mp[k]) for k in range(n_ring)) / n_ring
                for r in range(boson_block_len)
            ]
            p_vec_mp = [
                sum(cos_kr[r][k] * om_mp[k] / 2 for k in range(n_ring)) / n_ring
                for r in range(boson_block_len)
            ]
            X_mp = [[x_vec_mp[abs(i - j)] for j in range(boson_block_len)] for i in range(boson_block_len)]
            P_mp = [[p_vec_mp[abs(i - j)] for j in range(boson_block_len)] for i in range(boson_block_len)]
            s_mp = float(boson_entropy_from_xp_mpmath(X_mp, P_mp, dps=dps))

            fp_res = boson_finite_periodic_correlators((n_ring,), mass=m_val)
            x_fp = np.array(
                [[fp_res["X"][abs(i - j)] for j in range(boson_block_len)] for i in range(boson_block_len)],
                dtype=np.float64,
            )
            p_fp = np.array(
                [[fp_res["P"][abs(i - j)] for j in range(boson_block_len)] for i in range(boson_block_len)],
                dtype=np.float64,
            )
            s_fp, diag = boson_entropy_from_xp(x_fp, p_fp, fail_closed=False)
            abs_err = abs(s_fp - s_mp)
            rel_err = abs_err / max(abs(s_mp), 1e-300)
            if rel_err > A1_CHECK4_TARGET_REL_ERR and ir_cliff_mass is None:
                ir_cliff_mass = m_val
                ir_cliff_cond = max(diag.cond_primary, diag.cond_secondary)
            boson_ir_rows.append(
                {
                    "mass": m_val,
                    "S_mp50": s_mp,
                    "S_fp64": s_fp,
                    "abs_err": abs_err,
                    "rel_err": rel_err,
                    "cond_X": diag.cond_primary,
                    "cond_P": diag.cond_secondary,
                    "min_nu_margin": diag.min_margin,
                    "guard_safe": diag.safe,
                    "guard_reasons": list(diag.reasons),
                }
            )

        # 2. Bosonic heavy-mass (nu_k -> 1/2+) sweep on same periodic ring
        boson_heavy_rows: list[dict[str, Any]] = []
        heavy_cliff_margin: float | None = None
        for m_val in boson_heavy_masses:
            m_mp = mp.mpf(str(m_val))
            m2 = m_mp * m_mp
            om_mp = [mp.sqrt(m2 + s2) for s2 in sin2_k]
            x_vec_mp = [
                sum(cos_kr[r][k] / (2 * om_mp[k]) for k in range(n_ring)) / n_ring
                for r in range(boson_block_len)
            ]
            p_vec_mp = [
                sum(cos_kr[r][k] * om_mp[k] / 2 for k in range(n_ring)) / n_ring
                for r in range(boson_block_len)
            ]
            X_mp = [[x_vec_mp[abs(i - j)] for j in range(boson_block_len)] for i in range(boson_block_len)]
            P_mp = [[p_vec_mp[abs(i - j)] for j in range(boson_block_len)] for i in range(boson_block_len)]
            s_mp = float(boson_entropy_from_xp_mpmath(X_mp, P_mp, dps=dps))

            fp_res = boson_finite_periodic_correlators((n_ring,), mass=m_val)
            x_fp = np.array(
                [[fp_res["X"][abs(i - j)] for j in range(boson_block_len)] for i in range(boson_block_len)],
                dtype=np.float64,
            )
            p_fp = np.array(
                [[fp_res["P"][abs(i - j)] for j in range(boson_block_len)] for i in range(boson_block_len)],
                dtype=np.float64,
            )
            s_fp, diag = boson_entropy_from_xp(x_fp, p_fp, fail_closed=False)
            abs_err = abs(s_fp - s_mp)
            rel_err = abs_err / max(abs(s_mp), 1e-300)
            if rel_err > A1_CHECK4_TARGET_REL_ERR and heavy_cliff_margin is None:
                heavy_cliff_margin = diag.min_margin
            boson_heavy_rows.append(
                {
                    "mass": m_val,
                    "S_mp50": s_mp,
                    "S_fp64": s_fp,
                    "abs_err": abs_err,
                    "rel_err": rel_err,
                    "cond_X": diag.cond_primary,
                    "cond_P": diag.cond_secondary,
                    "min_nu_margin": diag.min_margin,
                    "guard_safe": diag.safe,
                    "guard_reasons": list(diag.reasons),
                }
            )

        # 3. Bosonic variable coupling-range & stiffness sweep (fixed m = 1e-2)
        boson_range_rows: list[dict[str, Any]] = []
        range_cliff_cond: float | None = None
        m_ref = mp.mpf("0.01")
        for r_max, stiff in boson_coupling_ranges:
            stiff_mp = mp.mpf(str(stiff))
            om_mp = []
            for k in range(n_ring):
                w2_k = m_ref * m_ref
                for d_step in range(1, r_max + 1):
                    w2_k += (stiff_mp / d_step) * 2 * (1 - mp.cos(two_pi_over_n * k * d_step))
                om_mp.append(mp.sqrt(w2_k))
            x_vec_mp = [
                sum(cos_kr[r][k] / (2 * om_mp[k]) for k in range(n_ring)) / n_ring
                for r in range(boson_block_len)
            ]
            p_vec_mp = [
                sum(cos_kr[r][k] * om_mp[k] / 2 for k in range(n_ring)) / n_ring
                for r in range(boson_block_len)
            ]
            X_mp = [[x_vec_mp[abs(i - j)] for j in range(boson_block_len)] for i in range(boson_block_len)]
            P_mp = [[p_vec_mp[abs(i - j)] for j in range(boson_block_len)] for i in range(boson_block_len)]
            s_mp = float(boson_entropy_from_xp_mpmath(X_mp, P_mp, dps=dps))

            c_map = {(d_step,): float(stiff) / float(d_step) for d_step in range(1, r_max + 1)}
            fp_res = boson_finite_periodic_correlators((n_ring,), mass=0.01, couplings=c_map)
            x_fp = np.array(
                [[fp_res["X"][abs(i - j)] for j in range(boson_block_len)] for i in range(boson_block_len)],
                dtype=np.float64,
            )
            p_fp = np.array(
                [[fp_res["P"][abs(i - j)] for j in range(boson_block_len)] for i in range(boson_block_len)],
                dtype=np.float64,
            )
            s_fp, diag = boson_entropy_from_xp(x_fp, p_fp, fail_closed=False)
            abs_err = abs(s_fp - s_mp)
            rel_err = abs_err / max(abs(s_mp), 1e-300)
            if rel_err > A1_CHECK4_TARGET_REL_ERR and range_cliff_cond is None:
                range_cliff_cond = max(diag.cond_primary, diag.cond_secondary)
            boson_range_rows.append(
                {
                    "coupling_range": r_max,
                    "stiffness": stiff,
                    "S_mp50": s_mp,
                    "S_fp64": s_fp,
                    "abs_err": abs_err,
                    "rel_err": rel_err,
                    "cond_X": diag.cond_primary,
                    "cond_P": diag.cond_secondary,
                    "min_nu_margin": diag.min_margin,
                    "guard_safe": diag.safe,
                    "guard_reasons": list(diag.reasons),
                }
            )

        # 4. Fermionic gapped staggered-potential chain (2-band insulator) on N = 32 ring:
        #    Exact analytic Bloch-diagonalization in 50-digit mpmath vs FP64 real-space eigh.
        fermion_rows: list[dict[str, Any]] = []
        fermion_cliff_margin: float | None = None
        fermion_cliff_gap: float | None = None
        n_cells = n_ring // 2
        for gap in fermion_gaps:
            delta_mp = mp.mpf(str(gap))
            C_mp = [[mp.mpf("0") for _ in range(fermion_block_len)] for _ in range(fermion_block_len)]
            for q in range(n_cells):
                kq = 2 * mp.pi * q / n_cells
                re_t = -(1 + mp.cos(kq))
                im_t = mp.sin(kq)
                E = mp.sqrt(delta_mp * delta_mp + re_t * re_t + im_t * im_t)
                p_aa = (1 - delta_mp / E) / 2
                p_bb = (1 + delta_mp / E) / 2
                p_ab_re = -re_t / (2 * E)
                p_ab_im = -im_t / (2 * E)
                for i in range(fermion_block_len):
                    ci, si = i // 2, i % 2
                    for j in range(fermion_block_len):
                        cj, sj = j // 2, j % 2
                        ph = kq * (ci - cj)
                        cph = mp.cos(ph)
                        sph = mp.sin(ph)
                        if si == 0 and sj == 0:
                            val = p_aa * cph
                        elif si == 1 and sj == 1:
                            val = p_bb * cph
                        elif si == 0 and sj == 1:
                            val = p_ab_re * cph - p_ab_im * sph
                        else:
                            val = p_ab_re * cph + p_ab_im * sph
                        C_mp[i][j] += val / n_cells
            s_mp = float(fermion_entropy_from_corr_mpmath(C_mp, dps=dps))

            H_fp = np.zeros((n_ring, n_ring), dtype=np.float64)
            for j in range(n_ring):
                jn = (j + 1) % n_ring
                H_fp[j, jn] = -1.0
                H_fp[jn, j] = -1.0
                H_fp[j, j] = float(gap) if (j % 2 == 0) else -float(gap)
            C_fp_full = fermion_quadratic_hamiltonian_correlator(H_fp, mu=0.0)
            C_fp = C_fp_full[:fermion_block_len, :fermion_block_len].real
            s_fp, diag = fermion_entropy_from_corr(C_fp, fail_closed=False)
            abs_err = abs(s_fp - s_mp)
            rel_err = abs_err / max(abs(s_mp), 1e-300)
            if rel_err > A1_CHECK4_TARGET_REL_ERR and fermion_cliff_gap is None:
                fermion_cliff_gap = gap
                fermion_cliff_margin = diag.min_margin
            fermion_rows.append(
                {
                    "gap_delta": gap,
                    "S_mp50": s_mp,
                    "S_fp64": s_fp,
                    "abs_err": abs_err,
                    "rel_err": rel_err,
                    "min_lambda_margin": diag.min_margin,
                    "max_boundary_viol": diag.max_boundary_violation,
                    "guard_safe": diag.safe,
                    "guard_reasons": list(diag.reasons),
                }
            )

    # 5. Bosonic mutual-information catastrophic-cancellation cliff (50-digit mpmath vs FP64):
    #    Two width-4 intervals separated by d = 1..24 on a massive (m=0.8) 1D periodic ring N=64.
    #    I(A, B) decays as exp(-2 m d) into the FP64 subtraction floor around d ~ 12..20.
    mi_rows: list[dict[str, Any]] = []
    mi_cliff_sep: int | None = None
    mi_separations = (1, 2, 4, 8, 12, 16, 20, 24)
    n_mi_ring = 64
    w_mi = 4
    m_mi = 0.8
    with mp.workdps(dps):
        two_pi_mi = 2 * mp.pi / n_mi_ring
        m_mi_mp = mp.mpf(str(m_mi))
        sin2_mi = [4 * (mp.sin(mp.pi * k / n_mi_ring) ** 2) for k in range(n_mi_ring)]
        om_mi = [mp.sqrt(m_mi_mp * m_mi_mp + s2) for s2 in sin2_mi]
        max_r_mi = 2 * w_mi + max(mi_separations)
        x_mi_mp = [
            sum(mp.cos(two_pi_mi * k * r) / (2 * om_mi[k]) for k in range(n_mi_ring)) / n_mi_ring
            for r in range(max_r_mi)
        ]
        p_mi_mp = [
            sum(mp.cos(two_pi_mi * k * r) * om_mi[k] / 2 for k in range(n_mi_ring)) / n_mi_ring
            for r in range(max_r_mi)
        ]
        X_a_mp = [[x_mi_mp[abs(i - j)] for j in range(w_mi)] for i in range(w_mi)]
        P_a_mp = [[p_mi_mp[abs(i - j)] for j in range(w_mi)] for i in range(w_mi)]
        s_a_mp = boson_entropy_from_xp_mpmath(X_a_mp, P_a_mp, dps=dps)

        fp_mi_ring = boson_finite_periodic_correlators((n_mi_ring,), mass=m_mi)
        x_mi_fp = fp_mi_ring["X"][:max_r_mi]
        p_mi_fp = fp_mi_ring["P"][:max_r_mi]

        for sep in mi_separations:
            idx_ab_list = list(range(w_mi)) + list(range(w_mi + sep, 2 * w_mi + sep))
            X_ab_mp = [[x_mi_mp[abs(i - j)] for j in idx_ab_list] for i in idx_ab_list]
            P_ab_mp = [[p_mi_mp[abs(i - j)] for j in idx_ab_list] for i in idx_ab_list]
            s_ab_mp = boson_entropy_from_xp_mpmath(X_ab_mp, P_ab_mp, dps=dps)
            mi_mp = float(2 * s_a_mp - s_ab_mp)

            mi_fp_res = boson_mutual_information_1d(
                w_mi, sep, w_mi, m_mi, x_vec=x_mi_fp, p_vec=p_mi_fp, fail_closed=False
            )
            mi_fp = mi_fp_res["mutual_info_raw"]
            mi_diag = mi_fp_res["mi_diagnostic"]
            abs_err = abs(mi_fp - mi_mp)
            rel_err = abs_err / max(abs(mi_mp), 1e-300)
            if rel_err > A1_CHECK4_TARGET_REL_ERR and mi_cliff_sep is None:
                mi_cliff_sep = sep
            mi_rows.append(
                {
                    "separation": sep,
                    "I_mp50": mi_mp,
                    "I_fp64_raw": mi_fp,
                    "abs_err": abs_err,
                    "rel_err": rel_err,
                    "est_rel_err": mi_diag["estimated_rel_err"],
                    "guard_safe": mi_diag["safe"],
                    "guard_reasons": list(mi_diag["reasons"]),
                }
            )

    all_rows = boson_ir_rows + boson_heavy_rows + boson_range_rows + fermion_rows + mi_rows
    missed_cliffs = [r for r in all_rows if r["rel_err"] > A1_CHECK4_TARGET_REL_ERR and r["guard_safe"]]
    clean_boson_passes = boson_ir_rows[0]["guard_safe"] and boson_ir_rows[0]["rel_err"] < 1e-12
    clean_fermion_passes = fermion_rows[0]["guard_safe"] and fermion_rows[0]["rel_err"] < 1e-12
    clean_mi_passes = mi_rows[0]["guard_safe"] and mi_rows[0]["rel_err"] < 1e-10
    found_boson_cliff = (ir_cliff_mass is not None) or (heavy_cliff_margin is not None)
    found_fermion_cliff = fermion_cliff_gap is not None
    found_mi_cliff = mi_cliff_sep is not None

    passed = (
        len(missed_cliffs) == 0
        and clean_boson_passes
        and clean_fermion_passes
        and clean_mi_passes
        and found_boson_cliff
        and found_fermion_cliff
        and found_mi_cliff
    )

    return {
        "check": "A1_Check4_Precision_Cliff_Mpmath",
        "epistemic_label": EPISTEMIC_LABEL,
        "mpmath_dps": dps,
        "cliff_rel_err_threshold": A1_CHECK4_TARGET_REL_ERR,
        "boson_ir_cliff_mass": ir_cliff_mass,
        "boson_ir_cliff_cond": ir_cliff_cond,
        "boson_heavy_cliff_min_nu_margin": heavy_cliff_margin,
        "boson_range_cliff_cond": range_cliff_cond,
        "fermion_cliff_gap": fermion_cliff_gap,
        "fermion_cliff_min_lambda_margin": fermion_cliff_margin,
        "mi_cliff_separation": mi_cliff_sep,
        "missed_cliffs_count": len(missed_cliffs),
        "clean_boson_passes": clean_boson_passes,
        "clean_fermion_passes": clean_fermion_passes,
        "clean_mi_passes": clean_mi_passes,
        "boson_ir_sweep": boson_ir_rows,
        "boson_heavy_sweep": boson_heavy_rows,
        "boson_range_sweep": boson_range_rows,
        "fermion_gap_sweep": fermion_rows,
        "mi_subtraction_sweep": mi_rows,
        "passed": passed,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def run_a1_checks() -> dict[str, Any]:
    """Execute all four mandatory A1 benchmark checks and return a full receipt."""
    t0 = time.perf_counter()
    c1 = run_a1_check1_1d_fermion()
    c2 = run_a1_check2_3d_massless_boson()
    c3 = run_a1_check3_2d_fermion_gioev_klich()
    c4 = run_a1_check4_precision_cliff_mpmath()
    a1_all_passed = bool(c1["passed"] and c2["passed"] and c3["passed"] and c4["passed"])
    receipt = {
        "schema": SCHEMA_VERSION,
        "kernel_authority": KERNEL_AUTHORITY,
        "epistemic_label": EPISTEMIC_LABEL,
        "a1_checks": {
            "a1_all_passed": a1_all_passed,
            "check1_1d_fermion": c1,
            "check2_3d_massless_boson": c2,
            "check3_2d_fermion_gk": c3,
            "check4_mpmath_cliff": c4,
        },
        "total_elapsed_s": round(time.perf_counter() - t0, 3),
    }
    if a1_all_passed:
        validate_area_receipt(receipt)
    return receipt


def main(argv: list[str] | None = None) -> int:
    # Avoid OpenBLAS / OMP thread oversubscription on multi-worker workstations
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    parser = argparse.ArgumentParser(
        description="Round 8 AREA Clean-Room Lattice Entanglement Instrument (A1 Suite)"
    )
    parser.add_argument("--run-a1", action="store_true", help="Run all 4 mandatory A1 benchmark checks")
    parser.add_argument("--json-out", default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    if not args.run_a1:
        parser.print_help()
        return 0

    report = run_a1_checks()
    a1 = report["a1_checks"]
    c1 = a1["check1_1d_fermion"]
    c2 = a1["check2_3d_massless_boson"]
    c3 = a1["check3_2d_fermion_gk"]
    c4 = a1["check4_mpmath_cliff"]

    print(
        f"[A1 Check 1] 1D gapless fermions: c_log_ols={c1['fitted_c_log_ols']:.6f} "
        f"(target=0.333333, rel_err={c1['rel_err_ols']:.4%}) -> {'PASS' if c1['passed'] else 'FAIL'}"
    )
    print(
        f"[A1 Check 2] 3D massless boson: plate(w=24)/2={c2['plate_per_surface_cell']:.8f} "
        f"(quad_diff={c2['plate_quad_rel_diff']:.2e}), cube_sigma={c2['cube_extrapolated_sigma']:.8f} "
        f"(diff={c2['plate_vs_cube_rel_diff']:.3%}) -> {'PASS' if c2['passed'] else 'FAIL'}"
    )
    print(
        f"[A1 Check 3] 2D fermions vs Gioev-Klich: smooth(mu=-1)={c3['smooth_convex']['fitted_c_log_3term']:.6f} "
        f"(exact={c3['smooth_convex']['gioev_klich_exact_c_log']:.6f}, err={c3['smooth_convex']['rel_err_3term']:.3%}); "
        f"half(mu=0)={c3['half_filling']['fitted_c_log_3term']:.6f} "
        f"(exact={c3['half_filling']['gioev_klich_exact_c_log']:.6f}, err={c3['half_filling']['rel_err_3term']:.3%}) "
        f"-> {'PASS' if c3['passed'] else 'FAIL'}"
    )
    print(
        f"[A1 Check 4] 50-digit mpmath cliff: boson_ir_cond={c4['boson_ir_cliff_cond']} "
        f"(mass={c4['boson_ir_cliff_mass']}), boson_heavy_margin={c4['boson_heavy_cliff_min_nu_margin']}, "
        f"fermion_margin={c4['fermion_cliff_min_lambda_margin']}, mi_cliff_sep={c4['mi_cliff_separation']}, "
        f"missed_cliffs={c4['missed_cliffs_count']} -> {'PASS' if c4['passed'] else 'FAIL'}"
    )
    print(
        f"A1 SUMMARY: {'ALL 4 PASS' if a1['a1_all_passed'] else 'FAILED'} "
        f"(elapsed={report['total_elapsed_s']} s, epistemic_label={EPISTEMIC_LABEL})"
    )

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")

    return 0 if a1["a1_all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
