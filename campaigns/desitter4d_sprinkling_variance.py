#!/usr/bin/env python3
"""GPU-5: Single-Set Variance & Smearing Scaling of 4D Benincasa-Dowker Operator & Action
in Curved 4D Flat-Slice de Sitter Spacetime (for CHAIN-6).

Pure Python >= 3.10 standard library at module top level (`pyproject.toml` `dependencies = []`,
`KERNEL_AUTHORITY == 0`, zero PII / zero live account balances). All GPU execution routes
strictly through `campaigns.r6_gpu_queue.R6GpuQueue` (`PaidSession`, `U1 -> U2 -> U3`,
strictly `H100 -> A100` for FP64, single `U1|U2|U3` telemetry stream, pilot-first `<= 10 CU`
`GO` gate, structured receipts with `epistemic_label == "computed_not_proved"`).

Geometry & exact calibration match `PhysProof/Foundations/Pregeometry/DeSitterFourDimensionalCurvatureLimit.lean`:
  - Flat-slice 4D de Sitter metric `g_{mu nu}(y) = (H * t)^{-2} eta_{mu nu}` on `t < 0` (`H = 1`, `R = 12 H^2 = 12`);
  - Causal diamond `D = I^+(p) cap I^-(x_tip)` with `p = (-2, 0)`, `x_tip = (-1, 0)`, exact 4D volume
    `V_D = (4 pi / (3 H^4)) (log(1 + sigma) - sigma / (1 + sigma))`, `sigma = 1/8`;
  - Exact unsmeared CHAIN-6 calibration expectations of `B_rho^{(4)}(1)(x_tip)` at `rho = 10^3..10^6`:
    `-4.0578, -5.1911, -5.6685, -5.8694 -> -6.0`;
  - Exact Sorkin / Benincasa-Dowker / Belenchia-Benincasa-Dowker epsilon-smearing (`arXiv:1001.2725`,
    `arXiv:1510.04656`) with `eps = (l / l_k)^4 = rho_k / rho in (0, 1]` satisfying the exact identity
    `E[B_{rho, eps}^{(4)}(phi)(x)] = E[B_{eps * rho, 1}^{(4)}(phi)(x)]`.

Every numerical output is strictly labelled **"computed, not proved"** (`kernel_authority == 0`).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Iterable, Sequence

from campaigns.colab_runner import normalize_sku
from campaigns.paid_session import exit_on_sigterm
from campaigns.r6_gpu_queue import (
    KERNEL_AUTHORITY,
    PRECISION_FP64,
    R6_FP64_ALLOWED_SKUS,
    R6_LANE_CEILINGS_CU,
    R6_MAX_CU_PER_SESSION,
    R6_MAX_MINUTES_PER_SESSION,
    R6_PILOT_MAX_CU,
    PilotRegistration,
    R6GpuQueue,
    R6JobReceipt,
    R6JobSpec,
    R6SpendLedger,
    compute_canonical_sha256,
    compute_file_sha256,
)
from guards.pple_receipt import assert_zero_pii, find_pii_or_local_paths

# ---------------------------------------------------------------------------
# GPU-5 Constants & Fail-Closed Limits
# ---------------------------------------------------------------------------
SCHEMA_GPU5_RESULT = "physproof-gpu5-desitter4d-variance/v1"
SCHEMA_GPU5_SUMMARY = "physproof-gpu5-desitter4d-summary/v1"

GPU5_LANE: str = "GPU-5"
GPU5_LANE_CEILING_CU: float = R6_LANE_CEILINGS_CU[GPU5_LANE]  # 500.0 CU
GPU5_PILOT_MAX_CU: float = R6_PILOT_MAX_CU  # 10.0 CU
GPU5_REQUIRED_PRECISION: str = PRECISION_FP64
GPU5_ALLOWED_SKUS: frozenset[str] = R6_FP64_ALLOWED_SKUS  # {"h100", "a100"}
GPU5_REQUIRED_EPISTEMIC_LABEL: str = "computed_not_proved"
GPU5_EPISTEMIC_BANNER: str = "computed, not proved"
GPU5_MAX_DOTS_SUPPORTED: int = 1_000_000

# Canonical CHAIN-6 4D de Sitter flat-slice diamond parameters
DEFAULT_H: float = 1.0
DEFAULT_P0: float = -2.0
DEFAULT_X0: float = -1.0

# Compact interior cylinder K = {t in [-1.45, -1.25], ||x|| <= 0.12} strictly inside D
# (margin >= 0.13 to every boundary of D; matches CHAIN-6 Theorem 9 pure-bulk action)
INTERIOR_K_T_LO: float = -1.45
INTERIOR_K_T_HI: float = -1.25
INTERIOR_K_RADIUS: float = 0.12

# Reference CHAIN-6 exact calibration densities & 3-decimal targets (-4.058..-5.869 -> -6.0)
CHAIN6_CALIBRATION_RHOS: tuple[float, ...] = (1e3, 1e4, 1e5, 1e6)
CHAIN6_CALIBRATION_TARGETS_3DP: dict[float, float] = {
    1e3: -4.058,
    1e4: -5.191,
    1e5: -5.668,
    1e6: -5.869,
}

# Fixed epsilon smearing grid (including unsmeared eps = 1.0)
DEFAULT_EPSILON_GRID: tuple[float, ...] = (
    1.0,
    0.5,
    0.3,
    0.2,
    0.1,
    0.05,
    0.03,
    0.01,
    3e-3,
    1e-3,
    3e-4,
    1e-4,
    3e-5,
    1e-5,
)

# Power-law smearing exponents alpha for eps(rho) = min(1, (rho / rho_anchor)^(-alpha))
DEFAULT_ALPHA_GRID: tuple[float, ...] = (
    0.0,
    0.20,
    1.0 / 3.0,
    0.40,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.90,
    1.00,
)

# Fixed effective non-locality densities rho_k = eps * rho (matching CHAIN-6 calibration!)
DEFAULT_FIXED_RHO_K_GRID: tuple[float, ...] = (1e3, 3e3, 1e4, 3e4, 1e5, 1e6)

GPU5_PREREG_PATH: str = "docs/research/2026-12-30_gpu5_desitter4d_pilot_prereg.md"
GPU5_PREREG_COMMIT: str = "97037c0"
GPU5_PILOT_METRIC_NAME: str = "pilot_checks_passed"
GPU5_PILOT_COMPARISON_OP: str = ">="
GPU5_PILOT_THRESHOLD: float = 5.0

PILOT_MAX_Z_CALIBRATION: float = 3.5
PILOT_MAX_REL_ERR_SMEARED_ANCHOR: float = 0.15
PILOT_MAX_PROJECTED_PROD_CU: float = 250.0


class Gpu5ConfigError(ValueError):
    """Fail-closed validation error for GPU-5 job configuration or pilot verdict."""


# ---------------------------------------------------------------------------
# Pure-Stdlib 4D Flat-Slice de Sitter Geometry & Exact Analytical Expectations
# ---------------------------------------------------------------------------
def desitter4_diamond_volume(
    H: float,
    y: tuple[float, float, float, float],
    x: tuple[float, float, float, float],
) -> float:
    """Exact 4D de Sitter causal diamond volume `deSitter4DiamondVolume H y x`."""
    if H <= 0.0:
        raise ValueError(f"Hubble parameter H must be positive, got {H}")
    dt = x[0] - y[0]
    dx = x[1] - y[1]
    dy = x[2] - y[2]
    dz = x[3] - y[3]
    s2 = dt * dt - (dx * dx + dy * dy + dz * dz)
    if dt <= 0.0 or s2 <= 0.0:
        return 0.0
    if y[0] >= 0.0 or x[0] >= 0.0:
        raise ValueError("Flat-slice de Sitter conformal times must satisfy t < 0")
    sigma = s2 / (4.0 * y[0] * x[0])
    return (4.0 * math.pi / (3.0 * (H ** 4))) * (math.log1p(sigma) - sigma / (1.0 + sigma))


def desitter4_upright_volume(
    H: float = DEFAULT_H,
    p0: float = DEFAULT_P0,
    x0: float = DEFAULT_X0,
) -> float:
    """Exact 4D de Sitter volume of upright diamond `openInterval (p0, 0) (x0, 0)`."""
    if not (p0 < x0 < 0.0):
        raise ValueError(f"Require p0 < x0 < 0, got p0={p0}, x0={x0}")
    return desitter4_diamond_volume(H, (p0, 0.0, 0.0, 0.0), (x0, 0.0, 0.0, 0.0))


def desitter4_interior_cylinder_volume(
    H: float = DEFAULT_H,
    t_lo: float = INTERIOR_K_T_LO,
    t_hi: float = INTERIOR_K_T_HI,
    radius: float = INTERIOR_K_RADIUS,
    p0: float = DEFAULT_P0,
    x0: float = DEFAULT_X0,
) -> float:
    """Exact 4D de Sitter volume of compact interior cylinder `K = [t_lo, t_hi] x B(0, radius)`."""
    if H <= 0.0 or radius <= 0.0 or not (p0 < t_lo < t_hi < x0 < 0.0):
        raise ValueError("Invalid interior cylinder parameters")
    margin = min(t_lo - p0, x0 - t_hi) - radius
    if margin <= 0.0:
        raise ValueError(f"Interior cylinder K is not strictly inside D (margin={margin:.6f})")
    ball3 = (4.0 * math.pi / 3.0) * (radius ** 3)
    t_int = (1.0 / (3.0 * (H ** 4))) * (1.0 / ((-t_hi) ** 3) - 1.0 / ((-t_lo) ** 3))
    return ball3 * t_int


def desitter4_time_cdf_antideriv(t: float, a: float) -> float:
    """Exact antiderivative `F_a(t) = int (t - a)^3 / t^4 dt` for `t < 0`."""
    return math.log(-t) + 3.0 * a / t - 1.5 * (a * a) / (t * t) + (a * a * a) / (3.0 * t * t * t)


def invert_desitter4_time_cdf(
    u: float,
    p0: float = DEFAULT_P0,
    x0: float = DEFAULT_X0,
) -> float:
    """Invert the exact marginal conformal-time CDF on `openInterval (p0, 0) (x0, 0)` to `< 1e-15`."""
    if not (0.0 <= u <= 1.0):
        raise ValueError(f"u must lie in [0, 1], got {u}")
    tm = 0.5 * (p0 + x0)
    f_lo_p0 = desitter4_time_cdf_antideriv(p0, p0)
    f_lo_tm = desitter4_time_cdf_antideriv(tm, p0)
    f_hi_x0 = desitter4_time_cdf_antideriv(x0, x0)
    f_hi_tm = desitter4_time_cdf_antideriv(tm, x0)
    w_lo = f_lo_tm - f_lo_p0
    w_hi = f_hi_tm - f_hi_x0
    w_tot = w_lo + w_hi
    target_w = u * w_tot

    if target_w <= w_lo:
        # Lower half: F_{p0}(t) - F_{p0}(p0) = target_w, t in [p0, tm], F' = (t - p0)^3 / t^4 >= 0
        lo, hi = p0, tm
        frac = max(0.0, min(1.0, target_w / max(w_lo, 1e-300)))
        t = p0 + (tm - p0) * (frac ** 0.25)
        for _ in range(24):
            val = (desitter4_time_cdf_antideriv(t, p0) - f_lo_p0) - target_w
            if abs(val) <= 1e-15 * w_tot:
                break
            if val < 0.0:
                lo = t
            else:
                hi = t
            deriv = ((t - p0) ** 3) / (t ** 4)
            t_new = t - val / deriv if deriv > 1e-300 else 0.5 * (lo + hi)
            if not (lo < t_new < hi):
                t_new = 0.5 * (lo + hi)
            t = t_new
        return t

    # Upper half: F_{x0}(tm) - F_{x0}(t) = target_w - w_lo, t in [tm, x0], d/dt = (x0 - t)^3 / t^4 >= 0
    rem = target_w - w_lo
    lo, hi = tm, x0
    frac = max(0.0, min(1.0, (w_hi - rem) / max(w_hi, 1e-300)))
    t = x0 - (x0 - tm) * (frac ** 0.25)
    for _ in range(24):
        val = (f_hi_tm - desitter4_time_cdf_antideriv(t, x0)) - rem
        if abs(val) <= 1e-15 * w_tot:
            break
        if val < 0.0:
            lo = t
        else:
            hi = t
        deriv = ((x0 - t) ** 3) / (t ** 4)
        t_new = t - val / deriv if deriv > 1e-300 else 0.5 * (lo + hi)
        if not (lo < t_new < hi):
            t_new = 0.5 * (lo + hi)
        t = t_new
    return t


def _sample_poisson(lam: float, rng: random.Random) -> int:
    """Exact pure-stdlib Poisson(lam) sampler (Knuth for small lam, Atkinson PTRS for large lam)."""
    if lam <= 0.0:
        return 0
    if lam < 30.0:
        l_exp = math.exp(-lam)
        k = 0
        p = 1.0
        while p > l_exp:
            k += 1
            p *= rng.random()
        return k - 1
    # Hormann's PTRS (transformed rejection) algorithm, exact for all lam >= 30
    slam = math.sqrt(lam)
    loglam = math.log(lam)
    b = 0.931 + 2.53 * slam
    a = -0.059 + 0.02483 * b
    invalpha = 1.1239 + 1.1328 / (b - 3.4)
    vr = 0.9277 - 3.6224 / (b - 2.0)
    while True:
        u = rng.random() - 0.5
        v = rng.random()
        us = 0.5 - abs(u)
        k = int(math.floor((2.0 * a / us + b) * u + lam + 0.43))
        if us >= 0.07 and v <= vr:
            return k
        if k < 0 or (us < 0.013 and v > us):
            continue
        if math.log(v) + math.log(invalpha) - math.log(a / (us * us) + b) <= (
            -lam + k * loglam - math.lgamma(k + 1)
        ):
            return k


def sample_desitter4_poisson_sprinkling(
    rho: float,
    rng: random.Random,
    *,
    H: float = DEFAULT_H,
    p0: float = DEFAULT_P0,
    x0: float = DEFAULT_X0,
    fixed_n: int | None = None,
) -> list[tuple[float, float, float, float]]:
    """Sample a time-sorted exact Poisson sprinkling into 4D de Sitter diamond `openInterval(p, x)`."""
    if rho <= 0.0:
        raise ValueError(f"Sprinkling density rho must be positive, got {rho}")
    v_tot = desitter4_upright_volume(H=H, p0=p0, x0=x0)
    n_pts = int(fixed_n) if fixed_n is not None else _sample_poisson(rho * v_tot, rng)
    pts: list[tuple[float, float, float, float]] = []
    for _ in range(n_pts):
        t = invert_desitter4_time_cdf(rng.random(), p0=p0, x0=x0)
        r_max = min(t - p0, x0 - t)
        r = r_max * (rng.random() ** (1.0 / 3.0))
        cos_th = 2.0 * rng.random() - 1.0
        sin_th = math.sqrt(max(0.0, 1.0 - cos_th * cos_th))
        phi = 2.0 * math.pi * rng.random()
        pts.append((t, r * sin_th * math.cos(phi), r * sin_th * math.sin(phi), r * cos_th))
    pts.sort(key=lambda pt: pt[0])
    return pts


# Pure-stdlib Gauss-Legendre nodes/weights cache (no numpy/scipy needed)
_GL_CACHE: dict[int, tuple[tuple[float, ...], tuple[float, ...]]] = {}


def gauss_legendre_nodes_weights(n: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compute n-point Gauss-Legendre quadrature nodes and weights on [-1, 1] in pure stdlib FP64."""
    if n in _GL_CACHE:
        return _GL_CACHE[n]
    xs = [0.0] * n
    ws = [0.0] * n
    m = (n + 1) // 2
    for i in range(m):
        z = math.cos(math.pi * (i + 0.75) / (n + 0.5))
        for _ in range(30):
            p1 = 1.0
            p2 = 0.0
            for j in range(1, n + 1):
                p3 = p2
                p2 = p1
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j
            pp = n * (z * p1 - p2) / (z * z - 1.0)
            dz = p1 / pp
            z -= dz
            if abs(dz) < 1e-16:
                break
        xs[i] = -z
        xs[n - 1 - i] = z
        w = 2.0 / ((1.0 - z * z) * pp * pp)
        ws[i] = w
        ws[n - 1 - i] = w
    pair = (tuple(xs), tuple(ws))
    _GL_CACHE[n] = pair
    return pair


def exact_expected_bd4_const_one_and_layers(
    rho: float,
    *,
    H: float = DEFAULT_H,
    p0: float = DEFAULT_P0,
    x0: float = DEFAULT_X0,
    order: int = 64,
) -> dict[str, Any]:
    """Exact Gauss-Legendre expectation of `B_rho^{(4)}(1)(x_tip)` and layer counts `E[N_0..N_3]`."""
    if rho <= 0.0 or H <= 0.0 or not (p0 < x0 < 0.0):
        raise ValueError("Invalid parameters for exact 4D de Sitter expectation")
    L = x0 - p0
    gl_x, gl_w = gauss_legendre_nodes_weights(order)
    v_edges = [0.0, L * 1e-5, L * 1e-4, L * 1e-3, L * 1e-2, L * 0.1, L]
    vol_pref = 4.0 * math.pi / (3.0 * (H ** 4))
    h4 = H ** 4
    nk = [0.0, 0.0, 0.0, 0.0]
    kern_int = 0.0

    for iv in range(len(v_edges) - 1):
        va, vb = v_edges[iv], v_edges[iv + 1]
        vhalf = 0.5 * (vb - va)
        vmid = 0.5 * (vb + va)
        for gx, gw in zip(gl_x, gl_w):
            v = vmid + vhalf * gx
            wv = vhalf * gw
            u_char = min(v, 5.0 * (H * H * x0 * x0) / (math.sqrt(rho) * max(v, 1e-14)))
            raw_edges = [
                0.0,
                min(v, u_char * 0.1),
                min(v, u_char),
                min(v, u_char * 5.0),
                min(v, u_char * 30.0),
                v,
            ]
            u_edges = sorted(set(raw_edges))
            for iu in range(len(u_edges) - 1):
                ua, ub = u_edges[iu], u_edges[iu + 1]
                if ub <= ua:
                    continue
                uhalf = 0.5 * (ub - ua)
                umid = 0.5 * (ub + ua)
                acc_k = 0.0
                a0 = a1 = a2 = a3 = 0.0
                for ux, uw in zip(gl_x, gl_w):
                    u = umid + uhalf * ux
                    t = x0 - 0.5 * (u + v)
                    sig = (u * v) / (4.0 * t * x0)
                    vol = vol_pref * (math.log1p(sig) - sig / (1.0 + sig))
                    xi = rho * vol
                    if xi > 700.0:
                        continue
                    ex = math.exp(-xi)
                    dv_du = (0.5 * math.pi) * ((v - u) ** 2) / (h4 * (t ** 4))
                    w_dv = uw * dv_du * ex
                    acc_k += w_dv * (1.0 - 9.0 * xi + 8.0 * xi * xi - (4.0 / 3.0) * xi * xi * xi)
                    a0 += w_dv
                    a1 += w_dv * xi
                    a2 += w_dv * (0.5 * xi * xi)
                    a3 += w_dv * ((1.0 / 6.0) * xi * xi * xi)
                scale = wv * uhalf
                kern_int += scale * acc_k
                nk[0] += scale * rho * a0
                nk[1] += scale * rho * a1
                nk[2] += scale * rho * a2
                nk[3] += scale * rho * a3

    mean_op = (4.0 * math.sqrt(rho) / math.sqrt(6.0)) * (rho * kern_int - 1.0)
    return {
        "rho": rho,
        "H": H,
        "p0": p0,
        "x0": x0,
        "expected_n": rho * desitter4_upright_volume(H=H, p0=p0, x0=x0),
        "expected_bd4_const_one": mean_op,
        "expected_layer_counts": nk,
        "continuum_limit": -6.0 * H * H,
    }


def exact_expected_bd4_const_one(
    rho: float,
    *,
    H: float = DEFAULT_H,
    p0: float = DEFAULT_P0,
    x0: float = DEFAULT_X0,
    order: int = 64,
) -> float:
    """Return exact `E[B_rho^{(4)}(1)(x_tip)]` on the flat-slice 4D de Sitter diamond."""
    return float(
        exact_expected_bd4_const_one_and_layers(rho, H=H, p0=p0, x0=x0, order=order)[
            "expected_bd4_const_one"
        ]
    )


# ---------------------------------------------------------------------------
# Exact Sorkin / Benincasa-Dowker / Belenchia 4D Smearing Kernel f_4(n, eps)
# ---------------------------------------------------------------------------
def f4_smear_weight(n: int, eps: float) -> float:
    """Exact overflow/underflow-safe 4D smeared layer weight `f_4(n, eps)` (`arXiv:1510.04656`).

    Satisfies:
      - `eps == 1.0`: `f_4(0,1)=1, f_4(1,1)=-9, f_4(2,1)=16, f_4(3,1)=-8, f_4(n>=4,1)=0`;
      - For any `eps in (0, 1]` and `n ~ Poisson(lam)`:
        `E[f_4(n, eps)] = (1 - 9 xi + 8 xi^2 - (4/3) xi^3) exp(-xi)` with `xi = eps * lam`.
    """
    if n < 0:
        return 0.0
    if not (0.0 < eps <= 1.0):
        raise ValueError(f"Smearing parameter eps must lie in (0, 1], got {eps}")
    if eps >= 1.0:
        if n == 0:
            return 1.0
        if n == 1:
            return -9.0
        if n == 2:
            return 16.0
        if n == 3:
            return -8.0
        return 0.0
    log1m = math.log1p(-eps)
    # Rapid exponential decay: if n*eps > 80 and n*log1p(-eps) < -75, |f_4| < 1e-22
    if n * eps > 80.0 and n * log1m < -75.0:
        return 0.0
    log_eps = math.log(eps)
    t0 = math.exp(n * log1m)
    t1 = 0.0 if n < 1 else -9.0 * math.exp(math.log(n) + log_eps + (n - 1) * log1m)
    t2 = (
        0.0
        if n < 2
        else 8.0 * math.exp(math.log(n) + math.log(n - 1) + 2.0 * log_eps + (n - 2) * log1m)
    )
    t3 = (
        0.0
        if n < 3
        else -(4.0 / 3.0)
        * math.exp(
            math.log(n)
            + math.log(n - 1)
            + math.log(n - 2)
            + 3.0 * log_eps
            + (n - 3) * log1m
        )
    )
    return t0 + t1 + t2 + t3


def eval_bd4_tip_operator(
    out_degrees: Sequence[int],
    field_vals: Sequence[float] | None,
    phi_x: float,
    rho: float,
    eps: float,
) -> float:
    """Evaluate `B_{rho, eps}^{(4)}(phi)(x_tip)` from exact out-degrees `n(y_i, x_tip)`."""
    if len(out_degrees) == 0:
        return (4.0 * math.sqrt(eps * rho) / math.sqrt(6.0)) * (-phi_x)
    # Compensated summation (Neumaier) in FP64 to minimize cancellation error
    total = 0.0
    comp = 0.0
    if field_vals is None:
        # Constant field phi = phi_x: aggregate by exact integer n first for extra accuracy
        counts: dict[int, int] = {}
        for n in out_degrees:
            counts[n] = counts.get(n, 0) + 1
        for n, c in counts.items():
            term = c * phi_x * f4_smear_weight(n, eps)
            t = total + term
            comp += (total - t) + term if abs(total) >= abs(term) else (term - t) + total
            total = t
    else:
        for n, fv in zip(out_degrees, field_vals):
            term = fv * f4_smear_weight(n, eps)
            t = total + term
            comp += (total - t) + term if abs(total) >= abs(term) else (term - t) + total
            total = t
    weighted_sum = total + comp
    pref = 4.0 * math.sqrt(eps * rho) / math.sqrt(6.0)
    return pref * (-phi_x + eps * weighted_sum)


def eval_bd4_action_from_histogram(
    n_elements: int,
    interval_hist: Sequence[int] | dict[int, int],
    rho: float,
    eps: float,
) -> tuple[float, float]:
    """Return `(S_BD_eps, I_EH_eps)` from an exact interval-cardinality histogram `N_n(C)`."""
    total = 0.0
    comp = 0.0
    items = interval_hist.items() if isinstance(interval_hist, dict) else enumerate(interval_hist)
    for n, cnt in items:
        if cnt == 0:
            continue
        w = f4_smear_weight(n, eps)
        if w == 0.0:
            continue
        term = float(cnt) * w
        t = total + term
        comp += (total - t) + term if abs(total) >= abs(term) else (term - t) + total
        total = t
    weighted = total + comp
    s_bd = (4.0 * math.sqrt(eps) / math.sqrt(6.0)) * (float(n_elements) - eps * weighted)
    i_eh = (2.0 / math.sqrt(rho)) * s_bd
    return s_bd, i_eh


def eval_interior_action_from_histogram(
    n_interior: int,
    interior_hist: Sequence[int] | dict[int, int],
    rho: float,
    eps: float,
    v_k: float,
) -> tuple[float, float]:
    """Return `(I_EH_K, R_est_K = I_EH_K / V_K)` for compact interior region `K`."""
    _, i_eh_k = eval_bd4_action_from_histogram(n_interior, interior_hist, rho, eps)
    return i_eh_k, (i_eh_k / v_k if v_k > 0.0 else float("nan"))


def safe_chernoff_rho_vol_cutoff(max_n_cut: int) -> float:
    """Conservative Poisson upper threshold `lam_safe` so `P(Poisson(lam_safe) <= max_n_cut) < 1e-24`."""
    if max_n_cut < 0:
        raise ValueError(f"max_n_cut must be >= 0, got {max_n_cut}")
    return float(max_n_cut) + 11.0 * math.sqrt(float(max(max_n_cut, 1))) + 65.0


# ---------------------------------------------------------------------------
# Pure-Python Stdlib Bit-Parallel Causal Interval Counter (Reference Oracle)
# ---------------------------------------------------------------------------
def is_in_interior_cylinder(
    pt: tuple[float, float, float, float],
    *,
    t_lo: float = INTERIOR_K_T_LO,
    t_hi: float = INTERIOR_K_T_HI,
    radius: float = INTERIOR_K_RADIUS,
) -> bool:
    t, x, y, z = pt
    return (t_lo <= t <= t_hi) and (x * x + y * y + z * z <= radius * radius)


def bitparallel_count_intervals_stdlib(
    points: Sequence[tuple[float, float, float, float]],
    interior_mask: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Exact bit-parallel causal interval counter using Python `int.bit_count()` bitmasks.

    `points` MUST be sorted ascending by conformal time `t`.
    Returns:
      - `out_degrees`: list[int] of exact `n(y_i, x_tip) = |{j > i : y_i < y_j}|`
      - `hist_all`: dict[int, int] of exact full-diamond interval counts `N_n(C)`
      - `hist_interior`: dict[int, int] of exact counts for causal pairs ending in `K`
      - `n_causal_pairs`: int total causally related pairs `i < j`
      - `n_interior`: int count of points in `K`
    """
    n = len(points)
    in_k = (
        [bool(b) for b in interior_mask]
        if interior_mask is not None
        else [is_in_interior_cylinder(p) for p in points]
    )
    future_masks = [0] * n
    past_masks = [0] * n
    for i in range(n):
        ti, xi, yi, zi = points[i]
        fm = 0
        bit_i = 1 << i
        for j in range(i + 1, n):
            tj, xj, yj, zj = points[j]
            dt = tj - ti
            if dt > 0.0:
                dx = xj - xi
                dy = yj - yi
                dz = zj - zi
                if dt * dt > dx * dx + dy * dy + dz * dz:
                    fm |= 1 << j
                    past_masks[j] |= bit_i
        future_masks[i] = fm

    out_degrees = [m.bit_count() for m in future_masks]
    hist_all: dict[int, int] = {}
    hist_interior: dict[int, int] = {}
    n_pairs = 0
    for i in range(n):
        fm = future_masks[i]
        rem = fm
        while rem:
            lsb = rem & -rem
            j = lsb.bit_length() - 1
            rem ^= lsb
            cnt = (fm & past_masks[j]).bit_count()
            hist_all[cnt] = hist_all.get(cnt, 0) + 1
            if in_k[j]:
                hist_interior[cnt] = hist_interior.get(cnt, 0) + 1
            n_pairs += 1

    return {
        "n_elements": n,
        "n_interior": sum(1 for b in in_k if b),
        "n_causal_pairs": n_pairs,
        "out_degrees": out_degrees,
        "hist_all": hist_all,
        "hist_interior": hist_interior,
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib Statistical Summary, Quantiles & Power-Law Scaling Analysis
# ---------------------------------------------------------------------------
def _quantile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return float("nan")
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarize_samples(
    values: Sequence[float],
    *,
    exact_mean: float | None = None,
    continuum_limit: float | None = None,
) -> dict[str, Any]:
    """Compute realization-to-realization scatter: mean, SD, variance, IQR, quantiles, tails."""
    vals = [float(v) for v in values]
    m = len(vals)
    if m == 0:
        raise ValueError("Cannot summarize empty sample sequence")
    if any(not math.isfinite(v) for v in vals):
        raise ValueError("Non-finite sample encountered in summarize_samples")

    mean = math.fsum(vals) / m
    diffs = [v - mean for v in vals]
    s2 = math.fsum(d * d for d in diffs)
    var = s2 / (m - 1) if m > 1 else 0.0
    sd = math.sqrt(max(0.0, var))
    se = sd / math.sqrt(m) if m > 0 else 0.0

    # Skewness and excess kurtosis (sample-moment ratios)
    if m > 2 and sd > 0.0:
        m2_pop = s2 / m
        m3 = math.fsum(d * d * d for d in diffs) / m
        m4 = math.fsum(d * d * d * d for d in diffs) / m
        skew = m3 / (m2_pop ** 1.5)
        excess_kurt = (m4 / (m2_pop * m2_pop)) - 3.0
    else:
        skew = 0.0
        excess_kurt = 0.0

    svals = sorted(vals)
    q05 = _quantile_sorted(svals, 0.05)
    q10 = _quantile_sorted(svals, 0.10)
    q25 = _quantile_sorted(svals, 0.25)
    med = _quantile_sorted(svals, 0.50)
    q75 = _quantile_sorted(svals, 0.75)
    q90 = _quantile_sorted(svals, 0.90)
    q95 = _quantile_sorted(svals, 0.95)
    iqr = q75 - q25
    abs_devs = sorted(abs(v - med) for v in vals)
    mad = _quantile_sorted(abs_devs, 0.50)

    # Approximate 95% CI on SD via Wilson-Hilferty chi-square approximation for df = m - 1
    if m > 2 and sd > 0.0:
        df = float(m - 1)
        z = 1.959963984540054
        c = 2.0 / (9.0 * df)
        chi_lo = df * ((1.0 - c - z * math.sqrt(c)) ** 3)
        chi_hi = df * ((1.0 - c + z * math.sqrt(c)) ** 3)
        sd_ci95_low = sd * math.sqrt(df / max(chi_hi, 1e-12))
        sd_ci95_high = sd * math.sqrt(df / max(chi_lo, 1e-12))
    else:
        sd_ci95_low = sd
        sd_ci95_high = sd

    out: dict[str, Any] = {
        "n_realizations": m,
        "sample_mean": mean,
        "mean_se": se,
        "sample_sd": sd,
        "sample_var": var,
        "sd_ci95_low": sd_ci95_low,
        "sd_ci95_high": sd_ci95_high,
        "median": med,
        "q05": q05,
        "q10": q10,
        "q25": q25,
        "q75": q75,
        "q90": q90,
        "q95": q95,
        "iqr": iqr,
        "mad": mad,
        "min": svals[0],
        "max": svals[-1],
        "skewness": skew,
        "excess_kurtosis": excess_kurt,
        "epistemic_label": GPU5_EPISTEMIC_BANNER,
    }
    if exact_mean is not None:
        out["exact_mean"] = float(exact_mean)
        out["mean_diff"] = mean - float(exact_mean)
        out["z_score"] = (mean - float(exact_mean)) / se if se > 0.0 else 0.0
    if continuum_limit is not None:
        cl = float(continuum_limit)
        bias = mean - cl
        rmse = math.sqrt(bias * bias + var)
        out["continuum_limit"] = cl
        out["bias_to_continuum"] = bias
        out["rmse_to_continuum"] = rmse
        if cl != 0.0:
            sign = 1.0 if cl > 0.0 else -1.0
            out["sign_accuracy"] = sum(1 for v in vals if v * sign > 0.0) / m
            out["frac_within_20pct"] = sum(1 for v in vals if abs(v - cl) <= 0.20 * abs(cl)) / m
            out["frac_within_50pct"] = sum(1 for v in vals if abs(v - cl) <= 0.50 * abs(cl)) / m
            out["snr_continuum"] = abs(cl) / sd if sd > 0.0 else float("inf")
    return out


def fit_power_law_2d(
    points: Sequence[tuple[float, float, float]],
) -> dict[str, Any]:
    """Fit `ln(sd) = a + gamma * ln(rho) + beta * ln(eps)` by exact 3x3 OLS in pure stdlib.

    `points`: sequence of `(rho, eps, sd)` with all entries strictly positive.
    Returns fitted `(A, gamma, beta)`, SEs, `r2`, and implied critical smearing exponent
    `alpha_c = gamma / beta` (above which `eps ~ rho^(-alpha)` drives `SD -> 0`).
    """
    rows = [(math.log(r), math.log(e), math.log(s)) for r, e, s in points if r > 0 and e > 0 and s > 0]
    n = len(rows)
    if n < 4:
        raise ValueError(f"Need >= 4 positive (rho, eps, sd) points for 2D power-law fit, got {n}")

    # Build 3x3 normal equations X^T X b = X^T y for x = (1, ln_rho, ln_eps)
    xtx = [[0.0] * 3 for _ in range(3)]
    xty = [0.0] * 3
    for lr, le, ls in rows:
        xv = (1.0, lr, le)
        for i in range(3):
            xty[i] += xv[i] * ls
            for j in range(3):
                xtx[i][j] += xv[i] * xv[j]

    # Exact 3x3 inverse via cofactors
    a00, a01, a02 = xtx[0]
    a10, a11, a12 = xtx[1]
    a20, a21, a22 = xtx[2]
    c00 = a11 * a22 - a12 * a21
    c01 = -(a10 * a22 - a12 * a20)
    c02 = a10 * a21 - a11 * a20
    c10 = -(a01 * a22 - a02 * a21)
    c11 = a00 * a22 - a02 * a20
    c12 = -(a00 * a21 - a01 * a20)
    c20 = a01 * a12 - a02 * a11
    c21 = -(a00 * a12 - a02 * a10)
    c22 = a00 * a11 - a01 * a10
    det = a00 * c00 + a01 * c01 + a02 * c02
    if abs(det) < 1e-18:
        raise ValueError("Singular design matrix in fit_power_law_2d (collinear rho and eps)")
    inv = [
        [c00 / det, c10 / det, c20 / det],
        [c01 / det, c11 / det, c21 / det],
        [c02 / det, c12 / det, c22 / det],
    ]
    coef = [sum(inv[i][j] * xty[j] for j in range(3)) for i in range(3)]
    intercept, gamma, beta = coef

    y_mean = sum(r[2] for r in rows) / n
    ss_res = sum((ls - (intercept + gamma * lr + beta * le)) ** 2 for lr, le, ls in rows)
    ss_tot = sum((ls - y_mean) ** 2 for _, _, ls in rows)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
    sigma2 = ss_res / max(1, n - 3)

    se_int = math.sqrt(max(0.0, sigma2 * inv[0][0]))
    se_gamma = math.sqrt(max(0.0, sigma2 * inv[1][1]))
    se_beta = math.sqrt(max(0.0, sigma2 * inv[2][2]))
    cov_gb = sigma2 * inv[1][2]

    alpha_c = gamma / beta if abs(beta) > 1e-12 else float("nan")
    if math.isfinite(alpha_c) and abs(beta) > 1e-12:
        var_ac = (
            (se_gamma ** 2) / (beta * beta)
            + (gamma * gamma * se_beta * se_beta) / (beta ** 4)
            - 2.0 * gamma * cov_gb / (beta ** 3)
        )
        se_alpha_c = math.sqrt(max(0.0, var_ac))
    else:
        se_alpha_c = float("nan")

    return {
        "n_points": n,
        "prefactor_A": math.exp(intercept),
        "log_A": intercept,
        "se_log_A": se_int,
        "gamma_rho": gamma,
        "se_gamma_rho": se_gamma,
        "beta_eps": beta,
        "se_beta_eps": se_beta,
        "alpha_critical": alpha_c,
        "se_alpha_critical": se_alpha_c,
        "lk_exponent_critical": (1.0 - alpha_c) / 4.0 if math.isfinite(alpha_c) else float("nan"),
        "r2": r2,
        "rms_log_residual": math.sqrt(ss_res / n),
        "epistemic_label": GPU5_EPISTEMIC_BANNER,
    }


def fit_power_law_1d(points: Sequence[tuple[float, float]]) -> dict[str, Any]:
    """Fit `ln(y) = a + slope * ln(x)` by exact 1D OLS in pure stdlib."""
    rows = [(math.log(x), math.log(y)) for x, y in points if x > 0 and y > 0]
    n = len(rows)
    if n < 2:
        raise ValueError(f"Need >= 2 positive (x, y) points for 1D power-law fit, got {n}")
    mx = sum(r[0] for r in rows) / n
    my = sum(r[1] for r in rows) / n
    sxx = sum((x - mx) ** 2 for x, _ in rows)
    sxy = sum((x - mx) * (y - my) for x, y in rows)
    syy = sum((y - my) ** 2 for _, y in rows)
    if sxx <= 1e-18:
        raise ValueError("Constant x in fit_power_law_1d")
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in rows)
    r2 = 1.0 - ss_res / syy if syy > 0.0 else 1.0
    se_slope = math.sqrt(max(0.0, (ss_res / max(1, n - 2)) / sxx)) if n > 2 else 0.0
    return {
        "n_points": n,
        "prefactor_A": math.exp(intercept),
        "slope": slope,
        "se_slope": se_slope,
        "r2": r2,
        "epistemic_label": GPU5_EPISTEMIC_BANNER,
    }


# ---------------------------------------------------------------------------
# Fail-Closed GPU-5 Job Guard & Pilot GO/STOP Verdict Evaluator
# ---------------------------------------------------------------------------
def build_gpu5_pilot_registration() -> PilotRegistration:
    """Return the pre-registered quantitative GPU-5 pilot registration (matching 97037c0)."""
    return PilotRegistration(
        lane=GPU5_LANE,
        question=(
            "Does our FP64 CUDA bit-parallel 4D de Sitter causal interval counter match the "
            "pure-Python reference bit-for-bit, reproduce CHAIN-6 exact calibration means "
            "(-4.058, -5.191, -5.668, -5.869 -> -6.0), and run fast enough up to N=1e6 dots "
            "to measure operator and action scatter across smearing scales within 500 CU?"
        ),
        go_criterion=(
            "All 5 quantitative checks pass (pilot_checks_passed >= 5): 0 integer discrepancies "
            "vs stdlib bit-parallel oracle, 0 unfiltered vs filtered discrepancies at rho=1e6, "
            "|z|<=3.5 on all layer counts and CHAIN-6 unsmeared/smeared calibration targets "
            "(<15% rel err at rho=1e6, rho_k=1e3 anchor), >=5 realizations at N=1e6 with "
            "projected full sweep <=250 CU, pilot spend <=10 CU on H100/A100 with clean teardown."
        ),
        stop_criterion=(
            "pilot_checks_passed < 5, any bit-parallel discrepancy vs oracle, any |z|>4.0 "
            "calibration failure, any FP64 precision lock breach or NaN/Inf, unconfirmed teardown, "
            "or projected production campaign >400 CU without a verified algorithmic improvement."
        ),
        metric_name=GPU5_PILOT_METRIC_NAME,
        comparison_op=GPU5_PILOT_COMPARISON_OP,
        threshold=GPU5_PILOT_THRESHOLD,
        max_pilot_cu=GPU5_PILOT_MAX_CU,
        prereg_path=GPU5_PREREG_PATH,
        prereg_commit=GPU5_PREREG_COMMIT,
    )


def validate_gpu5_job_spec(
    job: R6JobSpec,
    *,
    max_dots: int = GPU5_MAX_DOTS_SUPPORTED,
) -> list[str]:
    """Fail-closed GPU-5 specific validator layered on top of `R6GpuQueue` preflight."""
    errs: list[str] = []
    if str(job.lane).strip().upper() != GPU5_LANE:
        errs.append(f"gpu5_wrong_lane:{job.lane!r} (expected {GPU5_LANE!r})")
    if str(job.precision).strip().lower() != GPU5_REQUIRED_PRECISION:
        errs.append(
            f"gpu5_requires_fp64:{job.precision!r} (4D de Sitter sprinkling requires strict fp64)"
        )
    if job.preferred_skus:
        for raw in job.preferred_skus:
            sk = normalize_sku(str(raw))
            if sk not in GPU5_ALLOWED_SKUS:
                errs.append(f"gpu5_forbidden_sku:{raw!r} (strictly h100 or a100 for fp64)")
    if job.epistemic_label != GPU5_REQUIRED_EPISTEMIC_LABEL:
        errs.append(
            f"gpu5_invalid_epistemic_label:{job.epistemic_label!r} "
            f"(must be {GPU5_REQUIRED_EPISTEMIC_LABEL!r})"
        )
    if job.is_pilot and job.estimated_cu_per_session > GPU5_PILOT_MAX_CU:
        errs.append(
            f"gpu5_pilot_cu_cap_exceeded:{job.estimated_cu_per_session:.3f}>{GPU5_PILOT_MAX_CU:.1f}"
        )
    if job.estimated_cu_per_session > R6_MAX_CU_PER_SESSION:
        errs.append(
            f"gpu5_session_cu_cap_exceeded:{job.estimated_cu_per_session:.3f}>{R6_MAX_CU_PER_SESSION:.1f}"
        )
    if job.ttl_minutes > R6_MAX_MINUTES_PER_SESSION or job.ttl_minutes < 1:
        errs.append(
            f"gpu5_ttl_out_of_bounds:{job.ttl_minutes} (must be 1..{R6_MAX_MINUTES_PER_SESSION})"
        )
    if max_dots < 1 or max_dots > GPU5_MAX_DOTS_SUPPORTED:
        errs.append(f"gpu5_max_dots_out_of_bounds:{max_dots} (max {GPU5_MAX_DOTS_SUPPORTED})")
    job_public = {k: v for k, v in dataclasses.asdict(job).items() if k != "script_path"}
    serialized = json.dumps(job_public, sort_keys=True)
    pii = find_pii_or_local_paths(serialized)
    if pii:
        errs.append(f"gpu5_pii_detected:{pii[0]}")
    return errs


def assert_valid_gpu5_job_spec(
    job: R6JobSpec,
    *,
    max_dots: int = GPU5_MAX_DOTS_SUPPORTED,
) -> None:
    errs = validate_gpu5_job_spec(job, max_dots=max_dots)
    if errs:
        raise Gpu5ConfigError(f"GPU-5 job spec failed guard validation: {'; '.join(errs)}")


def evaluate_pilot_go_stop(pilot_payload: dict[str, Any]) -> tuple[str, list[str]]:
    """Fail-closed evaluation of all 5 pre-registered GPU-5 pilot GO/STOP checks."""
    failures: list[str] = []

    if pilot_payload.get("kernel_authority") != 0:
        failures.append(f"nonzero_kernel_authority:{pilot_payload.get('kernel_authority')!r}")
    if pilot_payload.get("epistemic_label") != GPU5_EPISTEMIC_BANNER:
        failures.append(f"missing_computed_not_proved_label:{pilot_payload.get('epistemic_label')!r}")

    mtype = normalize_sku(str(pilot_payload.get("machine_type", "")))
    if mtype not in GPU5_ALLOWED_SKUS:
        failures.append(f"fp64_machine_lock_breach:{mtype!r}")

    # Check 1: Bit-exact cross-check vs pure-Python stdlib oracle
    oracle = pilot_payload.get("oracle_crosscheck", {})
    if not isinstance(oracle, dict) or oracle.get("passed") is not True:
        failures.append("oracle_crosscheck_failed")
    else:
        if int(oracle.get("max_int_diff", -1)) != 0:
            failures.append(f"oracle_int_diff_nonzero:{oracle.get('max_int_diff')!r}")
        if float(oracle.get("max_rel_fp64_diff", 1.0)) > 1e-12:
            failures.append(f"oracle_fp64_diff_too_large:{oracle.get('max_rel_fp64_diff')!r}")

    # Check 2: Filter equivalence check at rho = 1e6
    fchk = pilot_payload.get("filter_equivalence_check", {})
    if not isinstance(fchk, dict) or fchk.get("passed") is not True:
        failures.append("filter_equivalence_check_failed")
    elif int(fchk.get("unsmeared_int_diff", -1)) != 0:
        failures.append(f"filter_unsmeared_int_diff_nonzero:{fchk.get('unsmeared_int_diff')!r}")

    # Check 3: CHAIN-6 calibration checks (layers + unsmeared + smeared)
    cal = pilot_payload.get("chain6_calibration", {})
    if not isinstance(cal, dict):
        failures.append("chain6_calibration_missing")
    else:
        max_z_layer = float(cal.get("max_abs_z_layers", 999.0))
        max_z_unsmeared = float(cal.get("max_abs_z_unsmeared", 999.0))
        max_z_smeared = float(cal.get("max_abs_z_smeared", 999.0))
        max_rel_anchor = float(cal.get("rel_err_smeared_anchor", 999.0))
        if not math.isfinite(max_z_layer) or max_z_layer > PILOT_MAX_Z_CALIBRATION:
            failures.append(f"layer_calibration_z_exceeded:{max_z_layer:.3f}>{PILOT_MAX_Z_CALIBRATION}")
        if not math.isfinite(max_z_unsmeared) or max_z_unsmeared > PILOT_MAX_Z_CALIBRATION:
            failures.append(
                f"unsmeared_calibration_z_exceeded:{max_z_unsmeared:.3f}>{PILOT_MAX_Z_CALIBRATION}"
            )
        if not math.isfinite(max_z_smeared) or max_z_smeared > PILOT_MAX_Z_CALIBRATION:
            failures.append(
                f"smeared_calibration_z_exceeded:{max_z_smeared:.3f}>{PILOT_MAX_Z_CALIBRATION}"
            )
        if not math.isfinite(max_rel_anchor) or max_rel_anchor > PILOT_MAX_REL_ERR_SMEARED_ANCHOR:
            failures.append(
                f"smeared_anchor_rel_err_exceeded:{max_rel_anchor:.4f}>{PILOT_MAX_REL_ERR_SMEARED_ANCHOR}"
            )

    # Check 4: Throughput & projected production CU at N = 1e6
    bench = pilot_payload.get("throughput_benchmark", {})
    if not isinstance(bench, dict):
        failures.append("throughput_benchmark_missing")
    else:
        n1m_reals = int(bench.get("n1e6_realizations_completed", 0))
        proj_cu = float(bench.get("projected_production_cu", 9999.0))
        if n1m_reals < 5:
            failures.append(f"insufficient_n1e6_realizations:{n1m_reals}<5")
        if not math.isfinite(proj_cu) or proj_cu > PILOT_MAX_PROJECTED_PROD_CU:
            failures.append(
                f"projected_production_cu_too_high:{proj_cu:.2f}>{PILOT_MAX_PROJECTED_PROD_CU:.1f}"
            )

    # Check 5: Zero non-finite values & pilot CU <= 10.0
    if int(pilot_payload.get("nonfinite_count", 1)) != 0:
        failures.append(f"nonfinite_values_detected:{pilot_payload.get('nonfinite_count')!r}")
    pilot_cu = float(pilot_payload.get("estimated_pilot_cu", 999.0))
    if not math.isfinite(pilot_cu) or pilot_cu > GPU5_PILOT_MAX_CU:
        failures.append(f"pilot_cu_exceeded:{pilot_cu:.3f}>{GPU5_PILOT_MAX_CU:.1f}")

    return ("GO" if not failures else "STOP"), failures


# ---------------------------------------------------------------------------
# Self-Contained CUDA C++ FP64 + 64-bit Bit-Parallel `__popcll` Engine
# ---------------------------------------------------------------------------
CUDA_DESITTER4D_SOURCE: str = r'''
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline int check_cuda(cudaError_t err) {
    return (err == cudaSuccess) ? 0 : (int)err;
}

// Kernel 1: Exact FP64 single-tip out-degrees n(y_i, x_tip) = |{j > i : y_i < y_j}|
// Shared-memory tiled 256x256 in strict IEEE-754 double, zero atomics, zero truncation.
__global__ void count_tip_outdeg_fp64_kernel(
    const double* __restrict__ d_t,
    const double* __restrict__ d_x,
    const double* __restrict__ d_y,
    const double* __restrict__ d_z,
    int N,
    int* __restrict__ d_out_deg
) {
    __shared__ double s_t[256];
    __shared__ double s_x[256];
    __shared__ double s_y[256];
    __shared__ double s_z[256];

    int tid = threadIdx.x;
    int i = blockIdx.x * 256 + tid;
    double ti = 0.0, xi = 0.0, yi = 0.0, zi = 0.0;
    if (i < N) {
        ti = d_t[i];
        xi = d_x[i];
        yi = d_y[i];
        zi = d_z[i];
    }

    int cnt = 0;
    int j_block_start = blockIdx.x * 256;
    for (int j0 = j_block_start; j0 < N; j0 += 256) {
        int j_load = j0 + tid;
        if (j_load < N) {
            s_t[tid] = d_t[j_load];
            s_x[tid] = d_x[j_load];
            s_y[tid] = d_y[j_load];
            s_z[tid] = d_z[j_load];
        }
        __syncthreads();

        if (i < N) {
            int lim = (j0 + 256 <= N) ? 256 : (N - j0);
            int k_start = (i >= j0) ? (i - j0 + 1) : 0;
            for (int k = k_start; k < lim; ++k) {
                double dt = s_t[k] - ti;
                double dx = s_x[k] - xi;
                double dy = s_y[k] - yi;
                double dz = s_z[k] - zi;
                if (dt > 0.0 && dt * dt > dx * dx + dy * dy + dz * dz) {
                    cnt += 1;
                }
            }
        }
        __syncthreads();
    }

    if (i < N) {
        d_out_deg[i] = cnt;
    }
}

// Kernel 2A: Build bit-packed 64-bit Future slab for source rows i in [i0, i0 + NI)
// Grid: gridDim.x = NI, gridDim.y = (W + 255) / 256, blockDim.x = 256.
// Bit (k & 63) of word (k >> 6) is 1 iff k > i and y_i < y_k (strict FP64).
__global__ void build_future_slab_fp64_kernel(
    const double* __restrict__ d_t,
    const double* __restrict__ d_x,
    const double* __restrict__ d_y,
    const double* __restrict__ d_z,
    int N,
    int i0,
    int NI,
    int W,
    unsigned long long* __restrict__ d_future_slab
) {
    int il = blockIdx.x;
    int w = blockIdx.y * blockDim.x + threadIdx.x;
    if (il >= NI || w >= W) return;

    int i = i0 + il;
    int k0 = w * 64;
    if (k0 + 63 <= i) {
        d_future_slab[(size_t)il * (size_t)W + (size_t)w] = 0ULL;
        return;
    }

    double ti = d_t[i];
    double xi = d_x[i];
    double yi = d_y[i];
    double zi = d_z[i];
    int k_end = (k0 + 64 < N) ? (k0 + 64) : N;
    int b_start = (i + 1 > k0) ? (i + 1 - k0) : 0;

    unsigned long long mask = 0ULL;
    for (int b = b_start; k0 + b < k_end; ++b) {
        int k = k0 + b;
        double dt = d_t[k] - ti;
        double dx = d_x[k] - xi;
        double dy = d_y[k] - yi;
        double dz = d_z[k] - zi;
        if (dt > 0.0 && dt * dt > dx * dx + dy * dy + dz * dz) {
            mask |= (1ULL << b);
        }
    }
    d_future_slab[(size_t)il * (size_t)W + (size_t)w] = mask;
}

// Kernel 2B: Build bit-packed 64-bit Past slab for explicit target indices d_tgt_idx[0..NJ-1]
// Bit (k & 63) of word (k >> 6) is 1 iff k < j and y_k < y_j (strict FP64).
__global__ void build_past_indexed_fp64_kernel(
    const double* __restrict__ d_t,
    const double* __restrict__ d_x,
    const double* __restrict__ d_y,
    const double* __restrict__ d_z,
    const int* __restrict__ d_tgt_idx,
    int NJ,
    int W,
    unsigned long long* __restrict__ d_past_slab
) {
    int jl = blockIdx.x;
    int w = blockIdx.y * blockDim.x + threadIdx.x;
    if (jl >= NJ || w >= W) return;

    int j = d_tgt_idx[jl];
    int k0 = w * 64;
    if (k0 >= j) {
        d_past_slab[(size_t)jl * (size_t)W + (size_t)w] = 0ULL;
        return;
    }

    double tj = d_t[j];
    double xj = d_x[j];
    double yj = d_y[j];
    double zj = d_z[j];
    int k_end = (k0 + 64 < j) ? (k0 + 64) : j;

    unsigned long long mask = 0ULL;
    for (int b = 0; k0 + b < k_end; ++b) {
        int k = k0 + b;
        double dt = tj - d_t[k];
        double dx = xj - d_x[k];
        double dy = yj - d_y[k];
        double dz = zj - d_z[k];
        if (dt > 0.0 && dt * dt > dx * dx + dy * dy + dz * dz) {
            mask |= (1ULL << b);
        }
    }
    d_past_slab[(size_t)jl * (size_t)W + (size_t)w] = mask;
}

// Kernel 3: Block-per-source-row, warp-per-causal-target bit-parallel AND + __popcll counter.
// Supports both 100% untruncated (max_n_cut == 2147483647, max_rho_vol < 0) and exact
// early-exit + conservative geometric volume pre-filter (max_n_cut < INT_MAX, max_rho_vol > 0).
__global__ void count_bitparallel_pairs_kernel(
    const double* __restrict__ d_t,
    const double* __restrict__ d_x,
    const double* __restrict__ d_y,
    const double* __restrict__ d_z,
    const unsigned long long* __restrict__ d_future_slab,
    const unsigned long long* __restrict__ d_past_slab,
    const int* __restrict__ d_tgt_idx,
    const int* __restrict__ d_in_k,
    int i0,
    int NI,
    int NJ,
    int W,
    int max_n_cut,
    double rho,
    double vol_pref,
    double max_rho_vol,
    int hist_len,
    unsigned long long* __restrict__ d_hist_all,
    unsigned long long* __restrict__ d_hist_k
) {
    int il = blockIdx.x;
    if (il >= NI) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_warps = blockDim.x >> 5;

    int i = i0 + il;
    double ti = d_t[i];
    double xi = d_x[i];
    double yi = d_y[i];
    double zi = d_z[i];

    const unsigned long long* f_row = d_future_slab + (size_t)il * (size_t)W;

    for (int jl = warp_id; jl < NJ; jl += n_warps) {
        int j = d_tgt_idx[jl];
        if (j <= i) continue;

        unsigned long long fword_j = f_row[(size_t)(j >> 6)];
        if (((fword_j >> (j & 63)) & 1ULL) == 0ULL) continue;

        if (max_rho_vol > 0.0) {
            double tj = d_t[j];
            double dt = tj - ti;
            double dx = d_x[j] - xi;
            double dy = d_y[j] - yi;
            double dz = d_z[j] - zi;
            double s2 = dt * dt - dx * dx - dy * dy - dz * dz;
            double sigma = s2 / (4.0 * ti * tj);
            double vol = vol_pref * (log1p(sigma) - sigma / (1.0 + sigma));
            if (rho * vol > max_rho_vol) continue;
        }

        int total_cnt = 0;
        if (j > i + 1) {
            int w_start = (i + 1) >> 6;
            int w_end = (j - 1) >> 6;
            const unsigned long long* p_row = d_past_slab + (size_t)jl * (size_t)W;

            if (max_n_cut >= 2147483647) {
                int local_cnt = 0;
                for (int w = w_start + lane; w <= w_end; w += 32) {
                    local_cnt += __popcll(f_row[w] & p_row[w]);
                }
                for (int offset = 16; offset > 0; offset >>= 1) {
                    local_cnt += __shfl_down_sync(0xffffffffu, local_cnt, offset);
                }
                total_cnt = local_cnt;
            } else {
                int running = 0;
                for (int w0 = w_start; w0 <= w_end; w0 += 32) {
                    int w = w0 + lane;
                    int c = (w <= w_end) ? __popcll(f_row[w] & p_row[w]) : 0;
                    for (int offset = 16; offset > 0; offset >>= 1) {
                        c += __shfl_down_sync(0xffffffffu, c, offset);
                    }
                    int chunk = __shfl_sync(0xffffffffu, c, 0);
                    running += chunk;
                    if (running > max_n_cut) {
                        break;
                    }
                }
                total_cnt = running;
            }
        }

        if (lane == 0 && total_cnt <= max_n_cut && total_cnt < hist_len) {
            if (d_hist_all != nullptr) {
                atomicAdd(&d_hist_all[total_cnt], 1ULL);
            }
            if (d_hist_k != nullptr && (d_in_k == nullptr || d_in_k[j] != 0)) {
                atomicAdd(&d_hist_k[total_cnt], 1ULL);
            }
        }
    }
}

extern "C" {

int gpu5_device_info(int* major_out, int* minor_out, char* name_buf, int name_len, size_t* total_mem_out) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) return -1;
    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess) return (int)err;
    if (major_out) *major_out = prop.major;
    if (minor_out) *minor_out = prop.minor;
    if (total_mem_out) *total_mem_out = prop.totalGlobalMem;
    if (name_buf && name_len > 0) {
        strncpy(name_buf, prop.name, (size_t)(name_len - 1));
        name_buf[name_len - 1] = '\0';
    }
    return 0;
}

int gpu5_count_tip_outdeg_fp64(
    const double* h_t,
    const double* h_x,
    const double* h_y,
    const double* h_z,
    int N,
    int* h_out_deg
) {
    if (N <= 0) return 0;
    double *d_t = nullptr, *d_x = nullptr, *d_y = nullptr, *d_z = nullptr;
    int *d_out = nullptr;
    size_t dbytes = (size_t)N * sizeof(double);
    size_t ibytes = (size_t)N * sizeof(int);
    cudaError_t err = cudaSuccess;

    if ((err = cudaMalloc(&d_t, dbytes)) != cudaSuccess) goto cleanup;
    if ((err = cudaMalloc(&d_x, dbytes)) != cudaSuccess) goto cleanup;
    if ((err = cudaMalloc(&d_y, dbytes)) != cudaSuccess) goto cleanup;
    if ((err = cudaMalloc(&d_z, dbytes)) != cudaSuccess) goto cleanup;
    if ((err = cudaMalloc(&d_out, ibytes)) != cudaSuccess) goto cleanup;

    if ((err = cudaMemcpy(d_t, h_t, dbytes, cudaMemcpyHostToDevice)) != cudaSuccess) goto cleanup;
    if ((err = cudaMemcpy(d_x, h_x, dbytes, cudaMemcpyHostToDevice)) != cudaSuccess) goto cleanup;
    if ((err = cudaMemcpy(d_y, h_y, dbytes, cudaMemcpyHostToDevice)) != cudaSuccess) goto cleanup;
    if ((err = cudaMemcpy(d_z, h_z, dbytes, cudaMemcpyHostToDevice)) != cudaSuccess) goto cleanup;

    {
        int grid = (N + 255) / 256;
        count_tip_outdeg_fp64_kernel<<<grid, 256>>>(d_t, d_x, d_y, d_z, N, d_out);
        if ((err = cudaGetLastError()) != cudaSuccess) goto cleanup;
        if ((err = cudaDeviceSynchronize()) != cudaSuccess) goto cleanup;
    }

    err = cudaMemcpy(h_out_deg, d_out, ibytes, cudaMemcpyDeviceToHost);

cleanup:
    if (d_t) cudaFree(d_t);
    if (d_x) cudaFree(d_x);
    if (d_y) cudaFree(d_y);
    if (d_z) cudaFree(d_z);
    if (d_out) cudaFree(d_out);
    return check_cuda(err);
}

// Compute exact bit-parallel interval histograms for:
//   - mode == 0: ALL target indices (full diamond + interior subset K simultaneously, streaming slabs if needed)
//   - mode == 1: ONLY explicit target indices h_tgt_idx[0..n_targets-1] (e.g. compact interior K, untruncated!)
int gpu5_count_bitparallel_fp64(
    const double* h_t,
    const double* h_x,
    const double* h_y,
    const double* h_z,
    const int* h_in_k,
    const int* h_tgt_idx,
    int N,
    int n_targets,
    int slab_rows,
    int max_n_cut,
    double rho,
    double H,
    double max_rho_vol,
    int hist_len,
    unsigned long long* h_hist_all,
    unsigned long long* h_hist_k
) {
    if (N <= 1 || n_targets <= 0) {
        if (h_hist_all && hist_len > 0) memset(h_hist_all, 0, (size_t)hist_len * sizeof(unsigned long long));
        if (h_hist_k && hist_len > 0) memset(h_hist_k, 0, (size_t)hist_len * sizeof(unsigned long long));
        return 0;
    }

    int W = (N + 63) / 64;
    double vol_pref = 4.0 * M_PI / (3.0 * H * H * H * H);
    size_t dbytes = (size_t)N * sizeof(double);
    size_t hist_bytes = (size_t)hist_len * sizeof(unsigned long long);

    // Find max target index so we never scan source rows i >= max_tgt!
    int max_tgt = 0;
    for (int t = 0; t < n_targets; ++t) {
        if (h_tgt_idx[t] > max_tgt) max_tgt = h_tgt_idx[t];
    }
    int active_src_N = (max_tgt < N) ? max_tgt : (N - 1);

    // Dynamically cap slab sizes so bitmask buffers stay well within available GPU VRAM
    size_t free_mem = 0, total_mem = 0;
    cudaMemGetInfo(&free_mem, &total_mem);
    size_t row_bytes = (size_t)W * sizeof(unsigned long long);
    size_t budget_bytes = (free_mem > (size_t)2e9) ? (free_mem / 2) : (free_mem / 3);
    int max_rows_both = (int)(budget_bytes / (2 * row_bytes));
    if (max_rows_both < 256) max_rows_both = 256;
    int eff_slab_i = (slab_rows > 0 && slab_rows < max_rows_both) ? slab_rows : max_rows_both;
    if (eff_slab_i > active_src_N && active_src_N > 0) eff_slab_i = active_src_N;
    int eff_slab_j = (slab_rows > 0 && slab_rows < max_rows_both) ? slab_rows : max_rows_both;
    if (eff_slab_j > n_targets) eff_slab_j = n_targets;

    double *d_t = nullptr, *d_x = nullptr, *d_y = nullptr, *d_z = nullptr;
    int *d_in_k = nullptr, *d_tgt_all = nullptr;
    unsigned long long *d_future = nullptr, *d_past = nullptr;
    unsigned long long *d_hist_all = nullptr, *d_hist_k = nullptr;
    cudaError_t err = cudaSuccess;

    if ((err = cudaMalloc(&d_t, dbytes)) != cudaSuccess) goto cleanup;
    if ((err = cudaMalloc(&d_x, dbytes)) != cudaSuccess) goto cleanup;
    if ((err = cudaMalloc(&d_y, dbytes)) != cudaSuccess) goto cleanup;
    if ((err = cudaMalloc(&d_z, dbytes)) != cudaSuccess) goto cleanup;
    if (h_in_k != nullptr) {
        if ((err = cudaMalloc(&d_in_k, (size_t)N * sizeof(int))) != cudaSuccess) goto cleanup;
        if ((err = cudaMemcpy(d_in_k, h_in_k, (size_t)N * sizeof(int), cudaMemcpyHostToDevice)) != cudaSuccess) goto cleanup;
    }
    if ((err = cudaMalloc(&d_tgt_all, (size_t)n_targets * sizeof(int))) != cudaSuccess) goto cleanup;
    if ((err = cudaMemcpy(d_tgt_all, h_tgt_idx, (size_t)n_targets * sizeof(int), cudaMemcpyHostToDevice)) != cudaSuccess) goto cleanup;

    if (h_hist_all != nullptr) {
        if ((err = cudaMalloc(&d_hist_all, hist_bytes)) != cudaSuccess) goto cleanup;
        if ((err = cudaMemset(d_hist_all, 0, hist_bytes)) != cudaSuccess) goto cleanup;
    }
    if (h_hist_k != nullptr) {
        if ((err = cudaMalloc(&d_hist_k, hist_bytes)) != cudaSuccess) goto cleanup;
        if ((err = cudaMemset(d_hist_k, 0, hist_bytes)) != cudaSuccess) goto cleanup;
    }

    if ((err = cudaMemcpy(d_t, h_t, dbytes, cudaMemcpyHostToDevice)) != cudaSuccess) goto cleanup;
    if ((err = cudaMemcpy(d_x, h_x, dbytes, cudaMemcpyHostToDevice)) != cudaSuccess) goto cleanup;
    if ((err = cudaMemcpy(d_y, h_y, dbytes, cudaMemcpyHostToDevice)) != cudaSuccess) goto cleanup;
    if ((err = cudaMemcpy(d_z, h_z, dbytes, cudaMemcpyHostToDevice)) != cudaSuccess) goto cleanup;

    if ((err = cudaMalloc(&d_future, (size_t)eff_slab_i * row_bytes)) != cudaSuccess) goto cleanup;
    if ((err = cudaMalloc(&d_past, (size_t)eff_slab_j * row_bytes)) != cudaSuccess) goto cleanup;

    // Outer loop over target slabs J; build Past[J] ONCE per J, then sweep Future[I] for I with min_i < max_j(J)
    for (int j_off = 0; j_off < n_targets; j_off += eff_slab_j) {
        int NJ = (j_off + eff_slab_j <= n_targets) ? eff_slab_j : (n_targets - j_off);
        int max_j_in_slab = 0;
        for (int t = 0; t < NJ; ++t) {
            int jv = h_tgt_idx[j_off + t];
            if (jv > max_j_in_slab) max_j_in_slab = jv;
        }
        if (max_j_in_slab <= 0) continue;

        dim3 grid_past((unsigned int)NJ, (unsigned int)((W + 255) / 256));
        build_past_indexed_fp64_kernel<<<grid_past, 256>>>(
            d_t, d_x, d_y, d_z, d_tgt_all + j_off, NJ, W, d_past
        );
        if ((err = cudaGetLastError()) != cudaSuccess) goto cleanup;

        int i_lim = (max_j_in_slab < active_src_N) ? max_j_in_slab : active_src_N;
        for (int i0 = 0; i0 < i_lim; i0 += eff_slab_i) {
            int NI = (i0 + eff_slab_i <= i_lim) ? eff_slab_i : (i_lim - i0);
            dim3 grid_fut((unsigned int)NI, (unsigned int)((W + 255) / 256));
            build_future_slab_fp64_kernel<<<grid_fut, 256>>>(
                d_t, d_x, d_y, d_z, N, i0, NI, W, d_future
            );
            if ((err = cudaGetLastError()) != cudaSuccess) goto cleanup;

            count_bitparallel_pairs_kernel<<<(unsigned int)NI, 256>>>(
                d_t, d_x, d_y, d_z,
                d_future, d_past,
                d_tgt_all + j_off,
                d_in_k,
                i0, NI, NJ, W,
                max_n_cut, rho, vol_pref, max_rho_vol,
                hist_len, d_hist_all, d_hist_k
            );
            if ((err = cudaGetLastError()) != cudaSuccess) goto cleanup;
        }
        if ((err = cudaDeviceSynchronize()) != cudaSuccess) goto cleanup;
    }

    if (h_hist_all != nullptr) {
        if ((err = cudaMemcpy(h_hist_all, d_hist_all, hist_bytes, cudaMemcpyDeviceToHost)) != cudaSuccess) goto cleanup;
    }
    if (h_hist_k != nullptr) {
        if ((err = cudaMemcpy(h_hist_k, d_hist_k, hist_bytes, cudaMemcpyDeviceToHost)) != cudaSuccess) goto cleanup;
    }

cleanup:
    if (d_t) cudaFree(d_t);
    if (d_x) cudaFree(d_x);
    if (d_y) cudaFree(d_y);
    if (d_z) cudaFree(d_z);
    if (d_in_k) cudaFree(d_in_k);
    if (d_tgt_all) cudaFree(d_tgt_all);
    if (d_future) cudaFree(d_future);
    if (d_past) cudaFree(d_past);
    if (d_hist_all) cudaFree(d_hist_all);
    if (d_hist_k) cudaFree(d_hist_k);
    return check_cuda(err);
}

}  // extern "C"
'''


# ---------------------------------------------------------------------------
# Remote Worker Script Generator (Runs on Colab H100/A100 via R6GpuQueue)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DensityLevelPlan:
    label: str
    rho: float
    n_realizations_tip: int
    n_realizations_action_full: int
    n_realizations_action_k: int
    full_action_max_n_cut: int | None = None  # None => untruncated (all n)
    full_action_eps_min: float = 1e-5
    slab_rows: int = 16384


def default_pilot_plan() -> list[DensityLevelPlan]:
    """Pre-registered <= 10 CU GPU-5 pilot plan (calibration + N=1e6 throughput benchmark)."""
    v_d = desitter4_upright_volume()
    return [
        DensityLevelPlan("rho_1e3", 1e3, 4000, 1000, 1000, None, 1e-5, 4096),
        DensityLevelPlan("rho_1e4", 1e4, 1000, 400, 400, None, 1e-5, 4096),
        DensityLevelPlan("rho_1e5", 1e5, 300, 100, 100, None, 1e-5, 8192),
        DensityLevelPlan("rho_1e6", 1e6, 200, 30, 30, None, 1e-5, 32768),
        DensityLevelPlan("N_1e5", 1e5 / v_d, 20, 20, 20, None, 1e-5, 110000),
        DensityLevelPlan("N_1e6", 1e6 / v_d, 6, 3, 6, 3, 1.0, 24576),
    ]


def default_production_plan() -> list[DensityLevelPlan]:
    """Full GPU-5 production variance & smearing sweep up to N = 1,000,000 dots."""
    v_d = desitter4_upright_volume()
    return [
        DensityLevelPlan("rho_1e3", 1e3, 10000, 2000, 2000, None, 1e-5, 4096),
        DensityLevelPlan("rho_1e4", 1e4, 4000, 1000, 1000, None, 1e-5, 4096),
        DensityLevelPlan("rho_1e5", 1e5, 1500, 500, 500, None, 1e-5, 8192),
        DensityLevelPlan("rho_1e6", 1e6, 600, 250, 250, None, 1e-5, 32768),
        DensityLevelPlan("N_1e5", 1e5 / v_d, 256, 128, 256, None, 1e-5, 110000),
        DensityLevelPlan("N_3e5", 3e5 / v_d, 128, 32, 128, 500, 1e-1, 32768),
        DensityLevelPlan("N_1e6", 1e6 / v_d, 64, 12, 64, 3, 1.0, 24576),
    ]


def render_gpu5_remote_worker_script(
    *,
    mode: str,
    plan: Sequence[DensityLevelPlan],
    seed: int = 20261230,
    wall_budget_seconds: int = 4800,
    epsilon_grid: Sequence[float] = DEFAULT_EPSILON_GRID,
    alpha_grid: Sequence[float] = DEFAULT_ALPHA_GRID,
    fixed_rho_k_grid: Sequence[float] = DEFAULT_FIXED_RHO_K_GRID,
) -> str:
    """Emit a self-contained zero-PII Colab H100/A100 worker script for `R6GpuQueue`.

    Compiles `CUDA_DESITTER4D_SOURCE` with `nvcc -O3` on the rented H100/A100 VM, enforces
    strict FP64 hardware verification, performs bit-exact oracle & filter cross-checks, runs
    exact Poisson sprinklings with checkpoint/resume, and writes structured JSON to
    `os.environ["R6_RESULT_PATH"]`.
    """
    if mode not in ("pilot", "production"):
        raise ValueError(f"mode must be 'pilot' or 'production', got {mode!r}")

    # Pre-compute exact analytical expectations locally in stdlib (fast & deterministic)
    exact_cal: dict[str, Any] = {}
    for lvl in plan:
        exact_cal[lvl.label] = exact_expected_bd4_const_one_and_layers(lvl.rho, order=64)
    exact_rhok: dict[str, float] = {
        f"{rk:.6g}": exact_expected_bd4_const_one(rk, order=64) for rk in fixed_rho_k_grid
    }
    config_blob = {
        "mode": mode,
        "seed": int(seed),
        "wall_budget_seconds": int(wall_budget_seconds),
        "H": DEFAULT_H,
        "p0": DEFAULT_P0,
        "x0": DEFAULT_X0,
        "v_d": desitter4_upright_volume(),
        "k_t_lo": INTERIOR_K_T_LO,
        "k_t_hi": INTERIOR_K_T_HI,
        "k_radius": INTERIOR_K_RADIUS,
        "v_k": desitter4_interior_cylinder_volume(),
        "epsilon_grid": [float(e) for e in epsilon_grid],
        "alpha_grid": [float(a) for a in alpha_grid],
        "fixed_rho_k_grid": [float(rk) for rk in fixed_rho_k_grid],
        "plan": [dataclasses.asdict(lvl) for lvl in plan],
        "exact_cal": exact_cal,
        "exact_rhok": exact_rhok,
    }
    cfg_json = json.dumps(config_blob, sort_keys=True)
    cuda_src_repr = repr(CUDA_DESITTER4D_SOURCE)

    script = f'''#!/usr/bin/env python3
"""GPU-5 Remote Colab H100/A100 Bit-Parallel 4D de Sitter Sprinkling Worker (kernel_authority == 0)."""
import ctypes
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import numpy as np

CONFIG = json.loads({cfg_json!r})
CUDA_SRC = {cuda_src_repr}

H = float(CONFIG["H"])
P0 = float(CONFIG["p0"])
X0 = float(CONFIG["x0"])
V_D = float(CONFIG["v_d"])
K_T_LO = float(CONFIG["k_t_lo"])
K_T_HI = float(CONFIG["k_t_hi"])
K_RAD = float(CONFIG["k_radius"])
V_K = float(CONFIG["v_k"])
EPS_GRID = [float(e) for e in CONFIG["epsilon_grid"]]
ALPHA_GRID = [float(a) for a in CONFIG["alpha_grid"]]
FIXED_RHOK_GRID = [float(rk) for rk in CONFIG["fixed_rho_k_grid"]]

CU_PER_HR_BY_SKU = {{"h100": 13.0, "a100": 11.77}}


def compile_cuda_lib():
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not Path(nvcc).exists():
        raise RuntimeError("nvcc not found on GPU VM")
    cu_path = Path("/content/gpu5_desitter4d.cu")
    so_path = Path("/content/libgpu5_desitter4d.so")
    cu_path.write_text(CUDA_SRC, encoding="utf-8")

    # Detect compute capability via nvidia-smi (A100 = 8.0, H100 = 9.0)
    arch_flag = "-arch=sm_80"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap,name", "--format=csv,noheader"],
            text=True,
        ).strip()
        first = out.splitlines()[0]
        cap_str = first.split(",")[0].strip().replace(".", "")
        if cap_str.isdigit():
            arch_flag = f"-arch=sm_{{cap_str}}"
    except Exception:
        pass

    cmd = [nvcc, "-O3", arch_flag, "--shared", "-Xcompiler", "-fPIC", str(cu_path), "-o", str(so_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"nvcc failed (rc={{proc.returncode}}): {{proc.stderr}}")

    lib = ctypes.CDLL(str(so_path))
    lib.gpu5_device_info.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.gpu5_device_info.restype = ctypes.c_int

    dbl_p = ctypes.POINTER(ctypes.c_double)
    int_p = ctypes.POINTER(ctypes.c_int)
    ull_p = ctypes.POINTER(ctypes.c_ulonglong)

    lib.gpu5_count_tip_outdeg_fp64.argtypes = [dbl_p, dbl_p, dbl_p, dbl_p, ctypes.c_int, int_p]
    lib.gpu5_count_tip_outdeg_fp64.restype = ctypes.c_int

    lib.gpu5_count_bitparallel_fp64.argtypes = [
        dbl_p, dbl_p, dbl_p, dbl_p,
        int_p, int_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ull_p, ull_p,
    ]
    lib.gpu5_count_bitparallel_fp64.restype = ctypes.c_int
    return lib


def check_fp64_gpu(lib):
    maj = ctypes.c_int(0)
    minr = ctypes.c_int(0)
    name_buf = ctypes.create_string_buffer(256)
    tot_mem = ctypes.c_size_t(0)
    rc = lib.gpu5_device_info(ctypes.byref(maj), ctypes.byref(minr), name_buf, 256, ctypes.byref(tot_mem))
    if rc != 0:
        raise RuntimeError(f"CUDA device query failed: rc={{rc}}")
    gpu_name = name_buf.value.decode("utf-8", errors="replace")
    low = gpu_name.lower()
    if "h100" in low:
        mtype = "h100"
    elif "a100" in low:
        mtype = "a100"
    else:
        raise RuntimeError(f"FP64 precision lock breach: GPU {{gpu_name!r}} is neither A100 nor H100")
    return {{
        "machine_type": mtype,
        "gpu_name": gpu_name,
        "compute_cap": f"{{maj.value}}.{{minr.value}}",
        "vram_gb": round(tot_mem.value / (1024.0 ** 3), 2),
    }}


def cdf_antideriv_vec(t, a):
    return np.log(-t) + 3.0 * a / t - 1.5 * (a * a) / (t * t) + (a * a * a) / (3.0 * t * t * t)


def sample_desitter4_np(rho, rng, fixed_n=None):
    n = int(fixed_n) if fixed_n is not None else int(rng.poisson(rho * V_D))
    if n <= 0:
        z = np.empty(0, dtype=np.float64)
        return z, z, z, z
    u = rng.random(n, dtype=np.float64)
    tm = 0.5 * (P0 + X0)
    f_lo_p0 = math.log(-P0) + 3.0 * P0 / P0 - 1.5 * (P0 * P0) / (P0 * P0) + (P0 ** 3) / (3.0 * P0 ** 3)
    f_lo_tm = math.log(-tm) + 3.0 * P0 / tm - 1.5 * (P0 * P0) / (tm * tm) + (P0 ** 3) / (3.0 * tm ** 3)
    f_hi_x0 = math.log(-X0) + 3.0 * X0 / X0 - 1.5 * (X0 * X0) / (X0 * X0) + (X0 ** 3) / (3.0 * X0 ** 3)
    f_hi_tm = math.log(-tm) + 3.0 * X0 / tm - 1.5 * (X0 * X0) / (tm * tm) + (X0 ** 3) / (3.0 * tm ** 3)
    w_lo = f_lo_tm - f_lo_p0
    w_hi = f_hi_tm - f_hi_x0
    w_tot = w_lo + w_hi
    target = u * w_tot
    t = np.empty(n, dtype=np.float64)

    mask_lo = target <= w_lo
    if np.any(mask_lo):
        tgt = target[mask_lo]
        lo = np.full_like(tgt, P0)
        hi = np.full_like(tgt, tm)
        guess = P0 + (tm - P0) * np.power(np.clip(tgt / w_lo, 0.0, 1.0), 0.25)
        guess = np.clip(guess, P0 + 1e-12, tm - 1e-12)
        for _ in range(18):
            val = (cdf_antideriv_vec(guess, P0) - f_lo_p0) - tgt
            lo = np.where(val < 0.0, guess, lo)
            hi = np.where(val >= 0.0, guess, hi)
            deriv = ((guess - P0) ** 3) / (guess ** 4)
            step = np.where(deriv > 1e-300, guess - val / deriv, 0.5 * (lo + hi))
            guess = np.where((step > lo) & (step < hi), step, 0.5 * (lo + hi))
        t[mask_lo] = guess

    mask_hi = ~mask_lo
    if np.any(mask_hi):
        rem = target[mask_hi] - w_lo
        lo = np.full_like(rem, tm)
        hi = np.full_like(rem, X0)
        guess = X0 - (X0 - tm) * np.power(np.clip((w_hi - rem) / w_hi, 0.0, 1.0), 0.25)
        guess = np.clip(guess, tm + 1e-12, X0 - 1e-12)
        for _ in range(18):
            val = (f_hi_tm - cdf_antideriv_vec(guess, X0)) - rem
            lo = np.where(val < 0.0, guess, lo)
            hi = np.where(val >= 0.0, guess, hi)
            deriv = ((X0 - guess) ** 3) / (guess ** 4)
            step = np.where(deriv > 1e-300, guess - val / deriv, 0.5 * (lo + hi))
            guess = np.where((step > lo) & (step < hi), step, 0.5 * (lo + hi))
        t[mask_hi] = guess

    r_max = np.minimum(t - P0, X0 - t)
    r = r_max * np.cbrt(rng.random(n, dtype=np.float64))
    cos_th = 2.0 * rng.random(n, dtype=np.float64) - 1.0
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
    phi = 2.0 * math.pi * rng.random(n, dtype=np.float64)
    x = r * sin_th * np.cos(phi)
    y = r * sin_th * np.sin(phi)
    z = r * cos_th

    order = np.argsort(t, kind="mergesort")
    return (
        np.ascontiguousarray(t[order], dtype=np.float64),
        np.ascontiguousarray(x[order], dtype=np.float64),
        np.ascontiguousarray(y[order], dtype=np.float64),
        np.ascontiguousarray(z[order], dtype=np.float64),
    )


def f4_weights_vec(n_arr, eps):
    n_arr = np.asarray(n_arr, dtype=np.int64)
    out = np.zeros(n_arr.shape, dtype=np.float64)
    if eps >= 1.0:
        out[n_arr == 0] = 1.0
        out[n_arr == 1] = -9.0
        out[n_arr == 2] = 16.0
        out[n_arr == 3] = -8.0
        return out
    log1m = math.log1p(-eps)
    log_eps = math.log(eps)
    active = (n_arr >= 0) & ((n_arr * eps <= 80.0) | (n_arr * log1m >= -75.0))
    if not np.any(active):
        return out
    na = n_arr[active].astype(np.float64)
    t0 = np.exp(na * log1m)
    t1 = np.zeros_like(na)
    m1 = na >= 1.0
    if np.any(m1):
        n1 = na[m1]
        t1[m1] = -9.0 * np.exp(np.log(n1) + log_eps + (n1 - 1.0) * log1m)
    t2 = np.zeros_like(na)
    m2 = na >= 2.0
    if np.any(m2):
        n2 = na[m2]
        t2[m2] = 8.0 * np.exp(np.log(n2) + np.log(n2 - 1.0) + 2.0 * log_eps + (n2 - 2.0) * log1m)
    t3 = np.zeros_like(na)
    m3 = na >= 3.0
    if np.any(m3):
        n3 = na[m3]
        t3[m3] = -(4.0 / 3.0) * np.exp(
            np.log(n3) + np.log(n3 - 1.0) + np.log(n3 - 2.0) + 3.0 * log_eps + (n3 - 3.0) * log1m
        )
    out[active] = t0 + t1 + t2 + t3
    return out


def eval_tip_ops_for_eps(out_deg, t, x, rho, eps_list):
    n = len(out_deg)
    phi_w = t + 1.0 + x * x  # witnessSmoothField: phi_w(-1, 0) = 0, (Box - R/2) phi_w = 0
    phi_nz = 1.0 + x * x     # phi_nz(-1, 0) = 1, (Box - R/2) phi_nz = 2 - 6 = -4
    res_1 = {{}}
    res_w = {{}}
    res_nz = {{}}
    if n == 0:
        for eps in eps_list:
            ek = f"{{eps:.8g}}"
            pref = 4.0 * math.sqrt(eps * rho) / math.sqrt(6.0)
            res_1[ek] = -pref
            res_w[ek] = 0.0
            res_nz[ek] = -pref
        return res_1, res_w, res_nz

    uniq_n, inv_idx = np.unique(out_deg, return_inverse=True)
    cnts = np.bincount(inv_idx).astype(np.float64)
    sum_w = np.bincount(inv_idx, weights=phi_w)
    sum_nz = np.bincount(inv_idx, weights=phi_nz)

    for eps in eps_list:
        ek = f"{{eps:.8g}}"
        pref = 4.0 * math.sqrt(eps * rho) / math.sqrt(6.0)
        fw = f4_weights_vec(uniq_n, eps)
        res_1[ek] = float(pref * (-1.0 + eps * float(np.sum(cnts * fw))))
        res_w[ek] = float(pref * (0.0 + eps * float(np.sum(sum_w * fw))))
        res_nz[ek] = float(pref * (-1.0 + eps * float(np.sum(sum_nz * fw))))
    return res_1, res_w, res_nz


def eval_actions_from_hist(n_elem, hist, rho, eps_list, eps_min=0.0):
    nz = np.nonzero(hist)[0]
    cnts = hist[nz].astype(np.float64)
    s_bd_map = {{}}
    i_eh_map = {{}}
    for eps in eps_list:
        if eps < eps_min - 1e-15:
            continue
        ek = f"{{eps:.8g}}"
        fw = f4_weights_vec(nz, eps) if len(nz) > 0 else np.empty(0, dtype=np.float64)
        weighted = float(np.sum(cnts * fw)) if len(nz) > 0 else 0.0
        s_bd = (4.0 * math.sqrt(eps) / math.sqrt(6.0)) * (float(n_elem) - eps * weighted)
        i_eh = (2.0 / math.sqrt(rho)) * s_bd
        s_bd_map[ek] = float(s_bd)
        i_eh_map[ek] = float(i_eh)
    return s_bd_map, i_eh_map


def gpu_tip_outdeg(lib, t, x, y, z):
    n = len(t)
    out = np.zeros(n, dtype=np.int32)
    if n == 0:
        return out
    dbl_p = ctypes.POINTER(ctypes.c_double)
    int_p = ctypes.POINTER(ctypes.c_int)
    rc = lib.gpu5_count_tip_outdeg_fp64(
        t.ctypes.data_as(dbl_p),
        x.ctypes.data_as(dbl_p),
        y.ctypes.data_as(dbl_p),
        z.ctypes.data_as(dbl_p),
        ctypes.c_int(n),
        out.ctypes.data_as(int_p),
    )
    if rc != 0:
        raise RuntimeError(f"gpu5_count_tip_outdeg_fp64 failed: cudaError={{rc}}")
    return out


def gpu_bitparallel_hist(lib, t, x, y, z, in_k_arr, tgt_idx, slab_rows, max_n_cut, rho, max_rho_vol, hist_len, want_all=True, want_k=True):
    n = len(t)
    hist_all = np.zeros(hist_len, dtype=np.uint64) if want_all else None
    hist_k = np.zeros(hist_len, dtype=np.uint64) if want_k else None
    if n <= 1 or len(tgt_idx) == 0:
        return hist_all, hist_k
    dbl_p = ctypes.POINTER(ctypes.c_double)
    int_p = ctypes.POINTER(ctypes.c_int)
    ull_p = ctypes.POINTER(ctypes.c_ulonglong)
    tgt_c = np.ascontiguousarray(tgt_idx, dtype=np.int32)
    in_k_ptr = in_k_arr.ctypes.data_as(int_p) if in_k_arr is not None else ctypes.cast(0, int_p)
    h_all_ptr = hist_all.ctypes.data_as(ull_p) if hist_all is not None else ctypes.cast(0, ull_p)
    h_k_ptr = hist_k.ctypes.data_as(ull_p) if hist_k is not None else ctypes.cast(0, ull_p)
    rc = lib.gpu5_count_bitparallel_fp64(
        t.ctypes.data_as(dbl_p),
        x.ctypes.data_as(dbl_p),
        y.ctypes.data_as(dbl_p),
        z.ctypes.data_as(dbl_p),
        in_k_ptr,
        tgt_c.ctypes.data_as(int_p),
        ctypes.c_int(n),
        ctypes.c_int(len(tgt_c)),
        ctypes.c_int(slab_rows),
        ctypes.c_int(max_n_cut),
        ctypes.c_double(rho),
        ctypes.c_double(H),
        ctypes.c_double(max_rho_vol),
        ctypes.c_int(hist_len),
        h_all_ptr,
        h_k_ptr,
    )
    if rc != 0:
        raise RuntimeError(f"gpu5_count_bitparallel_fp64 failed: cudaError={{rc}}")
    return hist_all, hist_k


def python_bitparallel_oracle(t, x, y, z, in_k_arr):
    n = len(t)
    fmasks = [0] * n
    pmasks = [0] * n
    for i in range(n):
        ti, xi, yi, zi = float(t[i]), float(x[i]), float(y[i]), float(z[i])
        fm = 0
        bi = 1 << i
        for j in range(i + 1, n):
            dt = float(t[j]) - ti
            if dt > 0.0:
                dx = float(x[j]) - xi
                dy = float(y[j]) - yi
                dz = float(z[j]) - zi
                if dt * dt > dx * dx + dy * dy + dz * dz:
                    fm |= 1 << j
                    pmasks[j] |= bi
        fmasks[i] = fm
    out_deg = np.array([m.bit_count() for m in fmasks], dtype=np.int32)
    h_all = np.zeros(n + 1, dtype=np.uint64)
    h_k = np.zeros(n + 1, dtype=np.uint64)
    for i in range(n):
        fm = fmasks[i]
        rem = fm
        while rem:
            lsb = rem & -rem
            j = lsb.bit_length() - 1
            rem ^= lsb
            c = (fm & pmasks[j]).bit_count()
            h_all[c] += 1
            if in_k_arr[j]:
                h_k[c] += 1
    return out_deg, h_all, h_k


def run_oracle_crosscheck(lib, seed):
    rng = np.random.default_rng(seed + 777)
    max_int_diff = 0
    max_rel_fp64_diff = 0.0
    cases = []
    for n_test, rho_test in [(280, 1e4), (1000, 3.5e4)]:
        t, x, y, z = sample_desitter4_np(rho_test, rng, fixed_n=n_test)
        in_k = ((t >= K_T_LO) & (t <= K_T_HI) & (x * x + y * y + z * z <= K_RAD * K_RAD)).astype(np.int32)
        py_deg, py_all, py_k = python_bitparallel_oracle(t, x, y, z, in_k)
        cu_deg = gpu_tip_outdeg(lib, t, x, y, z)
        all_idx = np.arange(len(t), dtype=np.int32)
        cu_all, cu_k = gpu_bitparallel_hist(
            lib, t, x, y, z, in_k, all_idx, 1024, 2147483647, rho_test, -1.0, len(t) + 1, True, True
        )
        # Also test targeted interior-only kernel!
        k_idx = np.nonzero(in_k)[0].astype(np.int32)
        _, cu_k_targeted = gpu_bitparallel_hist(
            lib, t, x, y, z, None, k_idx, 512, 2147483647, rho_test, -1.0, len(t) + 1, False, True
        )
        d_deg = int(np.max(np.abs(py_deg.astype(np.int64) - cu_deg.astype(np.int64))))
        d_all = int(np.max(np.abs(py_all.astype(np.int64) - cu_all.astype(np.int64))))
        d_k = int(np.max(np.abs(py_k.astype(np.int64) - cu_k.astype(np.int64))))
        d_kt = int(np.max(np.abs(py_k.astype(np.int64) - cu_k_targeted.astype(np.int64))))
        max_int_diff = max(max_int_diff, d_deg, d_all, d_k, d_kt)

        py_op1, _, _ = eval_tip_ops_for_eps(py_deg, t, x, rho_test, EPS_GRID)
        cu_op1, _, _ = eval_tip_ops_for_eps(cu_deg, t, x, rho_test, EPS_GRID)
        for ek in py_op1:
            denom = max(1.0, abs(py_op1[ek]))
            max_rel_fp64_diff = max(max_rel_fp64_diff, abs(py_op1[ek] - cu_op1[ek]) / denom)
        cases.append({{
            "n": n_test,
            "diff_outdeg": d_deg,
            "diff_hist_all": d_all,
            "diff_hist_k": d_k,
            "diff_hist_k_targeted": d_kt,
        }})
    return {{
        "passed": (max_int_diff == 0 and max_rel_fp64_diff <= 1e-12),
        "max_int_diff": max_int_diff,
        "max_rel_fp64_diff": max_rel_fp64_diff,
        "cases": cases,
    }}


def run_filter_equivalence_check(lib, seed):
    rng = np.random.default_rng(seed + 999)
    rho = 1e6
    t, x, y, z = sample_desitter4_np(rho, rng)
    n = len(t)
    in_k = ((t >= K_T_LO) & (t <= K_T_HI) & (x * x + y * y + z * z <= K_RAD * K_RAD)).astype(np.int32)
    all_idx = np.arange(n, dtype=np.int32)
    unfilt_all, _ = gpu_bitparallel_hist(
        lib, t, x, y, z, in_k, all_idx, 32768, 2147483647, rho, -1.0, n + 1, True, False
    )
    lam_safe_3 = 3.0 + 11.0 * math.sqrt(3.0) + 65.0
    filt3_all, _ = gpu_bitparallel_hist(
        lib, t, x, y, z, in_k, all_idx, 16384, 3, rho, lam_safe_3, 16, True, False
    )
    unsmeared_diff = int(np.max(np.abs(unfilt_all[:4].astype(np.int64) - filt3_all[:4].astype(np.int64))))

    n_cut_500 = 500
    lam_safe_500 = n_cut_500 + 11.0 * math.sqrt(n_cut_500) + 65.0
    filt500_all, _ = gpu_bitparallel_hist(
        lib, t, x, y, z, in_k, all_idx, 16384, n_cut_500, rho, lam_safe_500, n_cut_500 + 1, True, False
    )
    diff_500 = int(np.max(np.abs(unfilt_all[: n_cut_500 + 1].astype(np.int64) - filt500_all[: n_cut_500 + 1].astype(np.int64))))
    s_unfilt, _ = eval_actions_from_hist(n, unfilt_all, rho, [1.0, 0.2, 0.1])
    s_filt, _ = eval_actions_from_hist(n, filt500_all, rho, [1.0, 0.2, 0.1])
    rel_01 = abs(s_unfilt["0.1"] - s_filt["0.1"]) / max(1.0, abs(s_unfilt["0.1"]))
    return {{
        "passed": (unsmeared_diff == 0 and diff_500 == 0 and rel_01 <= 1e-12),
        "n_elements": n,
        "unsmeared_int_diff": unsmeared_diff,
        "cut500_int_diff": diff_500,
        "rel_diff_eps_0p1": rel_01,
    }}


def summarize_arr(arr, exact_mean=None, continuum_limit=None):
    a = np.asarray(arr, dtype=np.float64)
    m = int(a.size)
    if m == 0:
        return None
    if not np.all(np.isfinite(a)):
        return {{"nonfinite": True, "n_realizations": m}}
    mean = float(np.mean(a))
    var = float(np.var(a, ddof=1)) if m > 1 else 0.0
    sd = math.sqrt(max(0.0, var))
    se = sd / math.sqrt(m)
    if m > 2 and sd > 0.0:
        d = a - mean
        m2 = float(np.mean(d * d))
        skew = float(np.mean(d ** 3) / (m2 ** 1.5))
        ekurt = float(np.mean(d ** 4) / (m2 * m2) - 3.0)
        df = float(m - 1)
        z = 1.959963984540054
        c = 2.0 / (9.0 * df)
        chi_lo = df * ((1.0 - c - z * math.sqrt(c)) ** 3)
        chi_hi = df * ((1.0 - c + z * math.sqrt(c)) ** 3)
        sd_lo = sd * math.sqrt(df / max(chi_hi, 1e-12))
        sd_hi = sd * math.sqrt(df / max(chi_lo, 1e-12))
    else:
        skew = 0.0
        ekurt = 0.0
        sd_lo = sd
        sd_hi = sd
    qs = np.quantile(a, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    mad = float(np.median(np.abs(a - qs[3])))
    out = {{
        "n_realizations": m,
        "sample_mean": mean,
        "mean_se": se,
        "sample_sd": sd,
        "sample_var": var,
        "sd_ci95_low": sd_lo,
        "sd_ci95_high": sd_hi,
        "q05": float(qs[0]),
        "q10": float(qs[1]),
        "q25": float(qs[2]),
        "median": float(qs[3]),
        "q75": float(qs[4]),
        "q90": float(qs[5]),
        "q95": float(qs[6]),
        "iqr": float(qs[4] - qs[2]),
        "mad": mad,
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "skewness": skew,
        "excess_kurtosis": ekurt,
        "epistemic_label": "computed, not proved",
    }}
    if exact_mean is not None:
        out["exact_mean"] = float(exact_mean)
        out["mean_diff"] = mean - float(exact_mean)
        out["z_score"] = (mean - float(exact_mean)) / se if se > 0.0 else 0.0
    if continuum_limit is not None:
        cl = float(continuum_limit)
        bias = mean - cl
        out["continuum_limit"] = cl
        out["bias_to_continuum"] = bias
        out["rmse_to_continuum"] = math.sqrt(bias * bias + var)
        if cl != 0.0:
            sign = 1.0 if cl > 0.0 else -1.0
            out["sign_accuracy"] = float(np.mean(a * sign > 0.0))
            out["frac_within_20pct"] = float(np.mean(np.abs(a - cl) <= 0.20 * abs(cl)))
            out["frac_within_50pct"] = float(np.mean(np.abs(a - cl) <= 0.50 * abs(cl)))
            out["snr_continuum"] = abs(cl) / sd if sd > 0.0 else float("inf")
    return out


def level_eps_list(rho):
    # Union of fixed EPS_GRID + fixed-rho_k epsilons (rho_k / rho <= 1) + power-law alpha trajectories (rho/1e3)^(-alpha)
    eps_set = set(EPS_GRID)
    for rk in FIXED_RHOK_GRID:
        e = rk / rho
        if 1e-6 <= e <= 1.0:
            eps_set.add(round(e, 12))
    for alpha in ALPHA_GRID:
        e = min(1.0, (rho / 1e3) ** (-alpha))
        if 1e-6 <= e <= 1.0:
            eps_set.add(round(e, 12))
    return sorted(eps_set, reverse=True)


def main():
    t_start = time.monotonic()
    cp_path = Path(os.environ.get("R6_CHECKPOINT_PATH", "/content/r6_checkpoint.json"))
    res_path = Path(os.environ.get("R6_RESULT_PATH", "/content/r6_result.json"))
    base_seed = int(CONFIG["seed"])
    wall_budget_s = int(CONFIG["wall_budget_seconds"])

    lib = compile_cuda_lib()
    dev_info = check_fp64_gpu(lib)
    print(f"[GPU-5] Compiled FP64 bit-parallel CUDA engine on {{dev_info}}", flush=True)

    # Load checkpoint if resuming
    state = {{
        "oracle_crosscheck": None,
        "filter_equivalence_check": None,
        "levels": {{}},
        "timings": {{}},
    }}
    if cp_path.is_file():
        try:
            loaded = json.loads(cp_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and "levels" in loaded:
                state = loaded
                print(f"[GPU-5] Resumed checkpoint with {{len(state['levels'])}} level entries", flush=True)
        except Exception as exc:
            print(f"[GPU-5] Warning: ignoring unreadable checkpoint: {{exc}}", flush=True)

    if state["oracle_crosscheck"] is None:
        state["oracle_crosscheck"] = run_oracle_crosscheck(lib, base_seed)
        print(f"[GPU-5] Oracle crosscheck: {{state['oracle_crosscheck']}}", flush=True)
    if state["filter_equivalence_check"] is None:
        state["filter_equivalence_check"] = run_filter_equivalence_check(lib, base_seed)
        print(f"[GPU-5] Filter equivalence check: {{state['filter_equivalence_check']}}", flush=True)

    checkpoint_needed = False
    for lvl_idx, lvl in enumerate(CONFIG["plan"]):
        label = lvl["label"]
        rho = float(lvl["rho"])
        n_tip = int(lvl["n_realizations_tip"])
        n_act_full = int(lvl["n_realizations_action_full"])
        n_act_k = int(lvl["n_realizations_action_k"])
        full_cut = lvl["full_action_max_n_cut"]
        full_eps_min = float(lvl["full_action_eps_min"])
        slab_rows = int(lvl["slab_rows"])
        eps_list = level_eps_list(rho)

        rec = state["levels"].setdefault(label, {{
            "label": label,
            "rho": rho,
            "eps_list": eps_list,
            "done_count": 0,
            "n_elements": [],
            "n_interior": [],
            "tip_layers": [[], [], [], []],
            "tip_op1": {{f"{{e:.8g}}": [] for e in eps_list}},
            "tip_op_w": {{f"{{e:.8g}}": [] for e in eps_list}},
            "tip_op_nz": {{f"{{e:.8g}}": [] for e in eps_list}},
            "act_full_sbd": {{}},
            "act_full_ieh": {{}},
            "act_k_ieh": {{}},
            "act_k_rest": {{}},
            "tip_sec_total": 0.0,
            "act_full_sec_total": 0.0,
            "act_k_sec_total": 0.0,
        }})

        done = int(rec["done_count"])
        while done < n_tip:
            elapsed = time.monotonic() - t_start
            if elapsed >= wall_budget_s:
                checkpoint_needed = True
                break

            r_seed = base_seed + lvl_idx * 1_000_000 + done
            rng = np.random.default_rng(r_seed)
            t0_r = time.monotonic()
            t, x, y, z = sample_desitter4_np(rho, rng)
            n = len(t)
            in_k = ((t >= K_T_LO) & (t <= K_T_HI) & (x * x + y * y + z * z <= K_RAD * K_RAD)).astype(np.int32)
            n_k = int(np.sum(in_k))

            # 1. Exact single-tip operator across ALL eps in eps_list
            t_tip0 = time.monotonic()
            out_deg = gpu_tip_outdeg(lib, t, x, y, z)
            rec["tip_sec_total"] += time.monotonic() - t_tip0

            rec["n_elements"].append(n)
            rec["n_interior"].append(n_k)
            for k_idx in range(4):
                rec["tip_layers"][k_idx].append(int(np.sum(out_deg == k_idx)))
            op1, op_w, op_nz = eval_tip_ops_for_eps(out_deg, t, x, rho, eps_list)
            for ek, val in op1.items():
                rec["tip_op1"][ek].append(val)
            for ek, val in op_w.items():
                rec["tip_op_w"][ek].append(val)
            for ek, val in op_nz.items():
                rec["tip_op_nz"][ek].append(val)

            # 2. Exact bit-parallel actions (full diamond + compact interior K)
            need_full = done < n_act_full
            need_k = done < n_act_k
            if need_full and full_cut is None:
                # Untruncated full diamond + interior K simultaneously in ONE pass!
                t_a0 = time.monotonic()
                all_idx = np.arange(n, dtype=np.int32)
                hist_all, hist_k = gpu_bitparallel_hist(
                    lib, t, x, y, z, in_k, all_idx, slab_rows,
                    2147483647, rho, -1.0, n + 1, True, need_k
                )
                dt_a = time.monotonic() - t_a0
                rec["act_full_sec_total"] += dt_a
                if need_k:
                    rec["act_k_sec_total"] += dt_a

                sbd_f, ieh_f = eval_actions_from_hist(n, hist_all, rho, eps_list, 0.0)
                for ek in sbd_f:
                    rec["act_full_sbd"].setdefault(ek, []).append(sbd_f[ek])
                    rec["act_full_ieh"].setdefault(ek, []).append(ieh_f[ek])
                if need_k and hist_k is not None:
                    _, ieh_k = eval_actions_from_hist(n_k, hist_k, rho, eps_list, 0.0)
                    for ek, v_ieh in ieh_k.items():
                        rec["act_k_ieh"].setdefault(ek, []).append(v_ieh)
                        rec["act_k_rest"].setdefault(ek, []).append(v_ieh / V_K)
            else:
                if need_k:
                    # 100% untruncated interior-box K action across ALL eps!
                    t_k0 = time.monotonic()
                    k_idx = np.nonzero(in_k)[0].astype(np.int32)
                    _, hist_k = gpu_bitparallel_hist(
                        lib, t, x, y, z, None, k_idx, slab_rows,
                        2147483647, rho, -1.0, n + 1, False, True
                    )
                    rec["act_k_sec_total"] += time.monotonic() - t_k0
                    _, ieh_k = eval_actions_from_hist(n_k, hist_k, rho, eps_list, 0.0)
                    for ek, v_ieh in ieh_k.items():
                        rec["act_k_ieh"].setdefault(ek, []).append(v_ieh)
                        rec["act_k_rest"].setdefault(ek, []).append(v_ieh / V_K)

                if need_full and full_cut is not None:
                    # Early-exit + Chernoff-verified volume prefilter for full diamond up to N=1e6!
                    t_f0 = time.monotonic()
                    all_idx = np.arange(n, dtype=np.int32)
                    lam_safe = float(full_cut) + 11.0 * math.sqrt(float(max(full_cut, 1))) + 65.0
                    hist_all, _ = gpu_bitparallel_hist(
                        lib, t, x, y, z, None, all_idx, slab_rows,
                        int(full_cut), rho, lam_safe, int(full_cut) + 4, True, False
                    )
                    rec["act_full_sec_total"] += time.monotonic() - t_f0
                    sbd_f, ieh_f = eval_actions_from_hist(n, hist_all, rho, eps_list, full_eps_min)
                    for ek in sbd_f:
                        rec["act_full_sbd"].setdefault(ek, []).append(sbd_f[ek])
                        rec["act_full_ieh"].setdefault(ek, []).append(ieh_f[ek])

            done += 1
            rec["done_count"] = done
            if label in ("N_1e5", "N_3e5", "N_1e6") or done == n_tip or done % 250 == 0:
                print(
                    f"[GPU-5] {{label}} {{done}}/{{n_tip}} N={{n}} N_K={{n_k}} "
                    f"dt={{time.monotonic()-t0_r:.2f}}s elapsed={{time.monotonic()-t_start:.1f}}s",
                    flush=True,
                )

        # Save atomic checkpoint after each density level or budget pause
        tmp_cp = cp_path.with_suffix(".tmp")
        tmp_cp.write_text(json.dumps(state), encoding="utf-8")
        os.replace(tmp_cp, cp_path)
        if checkpoint_needed:
            break

    elapsed_total = time.monotonic() - t_start
    sku_rate = CU_PER_HR_BY_SKU.get(dev_info["machine_type"], 13.0)
    est_cu = (elapsed_total / 3600.0) * sku_rate

    if checkpoint_needed:
        out_doc = {{
            "schema": "physproof-gpu5-desitter4d-variance/v1",
            "mode": CONFIG["mode"],
            "verdict": "CHECKPOINTED",
            "checkpoint_needed": True,
            "epistemic_label": "computed, not proved",
            "kernel_authority": 0,
            "machine_type": dev_info["machine_type"],
            "device_info": dev_info,
            "elapsed_seconds": round(elapsed_total, 2),
            "estimated_session_cu": round(est_cu, 4),
            "progress": {{k: int(v["done_count"]) for k, v in state["levels"].items()}},
        }}
        res_path.write_text(json.dumps(out_doc, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
        print(f"[GPU-5] Checkpointed cleanly after {{elapsed_total:.1f}}s (~{{est_cu:.3f}} CU)", flush=True)
        return

    # Aggregate full summaries & run calibration checks!
    summaries = {{}}
    nonfinite_count = 0
    max_abs_z_layers = 0.0
    max_abs_z_unsmeared = 0.0
    max_abs_z_smeared = 0.0
    rel_err_smeared_anchor = 999.0
    cal_details = {{"layers": {{}}, "unsmeared": {{}}, "smeared_rhok": {{}}}}

    for lvl in CONFIG["plan"]:
        label = lvl["label"]
        rho = float(lvl["rho"])
        rec = state["levels"][label]
        ex = CONFIG["exact_cal"][label]
        n_tip_done = int(rec["done_count"])
        n_full_done = len(rec["act_full_ieh"].get("1", []))
        n_k_done = len(rec["act_k_ieh"].get("1", []))

        layer_sums = []
        for k_idx in range(4):
            s = summarize_arr(rec["tip_layers"][k_idx], exact_mean=ex["expected_layer_counts"][k_idx])
            if s and s.get("nonfinite"):
                nonfinite_count += 1
            elif s and label in ("rho_1e3", "rho_1e4", "rho_1e5", "rho_1e6"):
                z = abs(float(s["z_score"]))
                max_abs_z_layers = max(max_abs_z_layers, z)
                cal_details["layers"][f"{{label}}_k{{k_idx}}"] = {{
                    "mean": s["sample_mean"],
                    "exact": s["exact_mean"],
                    "z": s["z_score"],
                }}
            layer_sums.append(s)

        tip_op1_sum = {{}}
        tip_opw_sum = {{}}
        tip_opnz_sum = {{}}
        for ek, vals in rec["tip_op1"].items():
            eps_v = float(ek)
            rhok = eps_v * rho
            # Exact analytical mean for this (rho, eps): exact_rhok if cached, or ex["expected_bd4_const_one"] if eps==1
            ex_m = None
            if abs(eps_v - 1.0) < 1e-12:
                ex_m = ex["expected_bd4_const_one"]
            else:
                rk_key = f"{{rhok:.6g}}"
                for cand_k, cand_v in CONFIG["exact_rhok"].items():
                    if abs(float(cand_k) - rhok) <= 1e-5 * max(1.0, rhok):
                        ex_m = float(cand_v)
                        break
            s1 = summarize_arr(vals, exact_mean=ex_m, continuum_limit=-6.0)
            sw = summarize_arr(rec["tip_op_w"][ek], continuum_limit=0.0)
            snz = summarize_arr(rec["tip_op_nz"][ek], continuum_limit=-4.0)
            for sc in (s1, sw, snz):
                if sc and sc.get("nonfinite"):
                    nonfinite_count += 1
            tip_op1_sum[ek] = s1
            tip_opw_sum[ek] = sw
            tip_opnz_sum[ek] = snz

            if abs(eps_v - 1.0) < 1e-12 and label in ("rho_1e3", "rho_1e4", "rho_1e5", "rho_1e6") and s1:
                max_abs_z_unsmeared = max(max_abs_z_unsmeared, abs(float(s1["z_score"])))
                cal_details["unsmeared"][label] = {{
                    "mean": s1["sample_mean"],
                    "se": s1["mean_se"],
                    "exact": s1["exact_mean"],
                    "z": s1["z_score"],
                }}
            if ex_m is not None and abs(eps_v - 1.0) > 1e-9 and label in ("rho_1e5", "rho_1e6", "N_1e5", "N_1e6") and s1:
                # Check smeared CHAIN-6 calibration at rho_k in {1e3, 1e4, 1e5, 1e6}
                if any(abs(rhok - tgt) <= 1e-4 * tgt for tgt in (1e3, 1e4, 1e5, 1e6)):
                    max_abs_z_smeared = max(max_abs_z_smeared, abs(float(s1["z_score"])))
                    rel_err = abs(s1["sample_mean"] - ex_m) / abs(ex_m)
                    if label == "rho_1e6" and abs(rhok - 1e3) <= 1.0:
                        rel_err_smeared_anchor = rel_err
                    cal_details["smeared_rhok"][f"{{label}}_rhok_{{int(round(rhok))}}"] = {{
                        "eps": eps_v,
                        "mean": s1["sample_mean"],
                        "se": s1["mean_se"],
                        "exact": ex_m,
                        "z": s1["z_score"],
                        "rel_err": rel_err,
                    }}

        act_full_sbd_sum = {{}}
        act_full_ieh_sum = {{}}
        for ek, vals in rec["act_full_sbd"].items():
            ss = summarize_arr(vals)
            si = summarize_arr(rec["act_full_ieh"][ek])
            if (ss and ss.get("nonfinite")) or (si and si.get("nonfinite")):
                nonfinite_count += 1
            act_full_sbd_sum[ek] = ss
            act_full_ieh_sum[ek] = si

        act_k_ieh_sum = {{}}
        act_k_rest_sum = {{}}
        for ek, vals in rec["act_k_ieh"].items():
            si = summarize_arr(vals, continuum_limit=12.0 * V_K)
            sr = summarize_arr(rec["act_k_rest"][ek], continuum_limit=12.0)
            if (si and si.get("nonfinite")) or (sr and sr.get("nonfinite")):
                nonfinite_count += 1
            act_k_ieh_sum[ek] = si
            act_k_rest_sum[ek] = sr

        summaries[label] = {{
            "label": label,
            "rho": rho,
            "expected_n": ex["expected_n"],
            "expected_n_k": rho * V_K,
            "n_elements_summary": summarize_arr(rec["n_elements"], exact_mean=ex["expected_n"]),
            "n_interior_summary": summarize_arr(rec["n_interior"], exact_mean=rho * V_K),
            "tip_layers": layer_sums,
            "tip_op1": tip_op1_sum,
            "tip_op_w": tip_opw_sum,
            "tip_op_nz": tip_opnz_sum,
            "act_full_sbd": act_full_sbd_sum,
            "act_full_ieh": act_full_ieh_sum,
            "act_k_ieh": act_k_ieh_sum,
            "act_k_rest": act_k_rest_sum,
            "timings": {{
                "tip_sec_per_real": rec["tip_sec_total"] / max(1, n_tip_done),
                "act_full_sec_per_real": rec["act_full_sec_total"] / max(1, n_full_done),
                "act_k_sec_per_real": rec["act_k_sec_total"] / max(1, n_k_done),
            }},
        }}

    # Compute projected production CU from measured per-realization timings
    t_n1e5 = summaries.get("N_1e5", {{}}).get("timings", {{}})
    t_n1e6 = summaries.get("N_1e6", {{}}).get("timings", {{}})
    proj_sec = (
        64.0 * (t_n1e6.get("tip_sec_per_real", 2.0) + t_n1e6.get("act_k_sec_per_real", 5.0))
        + 12.0 * t_n1e6.get("act_full_sec_per_real", 30.0)
        + 256.0 * (t_n1e5.get("tip_sec_per_real", 0.2) + t_n1e5.get("act_full_sec_per_real", 1.0))
        + 600.0
    )
    proj_cu = (proj_sec / 3600.0) * sku_rate

    n1m_done = int(state["levels"].get("N_1e6", {{}}).get("done_count", 0))
    check_flags = {{
        "oracle_bit_exact": bool(state["oracle_crosscheck"]["passed"]),
        "filter_equiv": bool(state["filter_equivalence_check"]["passed"]),
        "chain6_calibration": bool(
            max_abs_z_layers <= 3.5
            and max_abs_z_unsmeared <= 3.5
            and max_abs_z_smeared <= 3.5
            and rel_err_smeared_anchor <= 0.15
        ),
        "throughput_n1e6": bool(n1m_done >= 5 and proj_cu <= 250.0),
        "clean_and_budget": bool(nonfinite_count == 0 and est_cu <= 10.0),
    }}
    pilot_checks_passed = sum(1 for v in check_flags.values() if v)
    pilot_ok = (pilot_checks_passed == len(check_flags))

    out_doc = {{
        "schema": "physproof-gpu5-desitter4d-variance/v1",
        "mode": CONFIG["mode"],
        "verdict": ("GO" if pilot_ok else "STOP") if CONFIG["mode"] == "pilot" else "COMPLETED",
        "pilot_go": bool(pilot_ok) if CONFIG["mode"] == "pilot" else None,
        "pilot_checks_passed": int(pilot_checks_passed),
        "pilot_checks_total": int(len(check_flags)),
        "pilot_check_flags": check_flags,
        "pilot_max_abs_z": float(max(max_abs_z_layers, max_abs_z_unsmeared, max_abs_z_smeared)),
        "epistemic_label": "computed, not proved",
        "kernel_authority": 0,
        "machine_type": dev_info["machine_type"],
        "device_info": dev_info,
        "geometry": {{
            "H": H, "p0": P0, "x0": X0, "V_D": V_D,
            "K_t_lo": K_T_LO, "K_t_hi": K_T_HI, "K_radius": K_RAD, "V_K": V_K,
            "continuum_tip_const_one": -6.0 * H * H,
            "continuum_interior_eh": 12.0 * H * H * V_K,
            "continuum_interior_R": 12.0 * H * H,
        }},
        "oracle_crosscheck": state["oracle_crosscheck"],
        "filter_equivalence_check": state["filter_equivalence_check"],
        "chain6_calibration": {{
            "max_abs_z_layers": max_abs_z_layers,
            "max_abs_z_unsmeared": max_abs_z_unsmeared,
            "max_abs_z_smeared": max_abs_z_smeared,
            "rel_err_smeared_anchor": rel_err_smeared_anchor,
            "details": cal_details,
        }},
        "throughput_benchmark": {{
            "n1e6_realizations_completed": n1m_done,
            "n1e6_tip_sec": t_n1e6.get("tip_sec_per_real"),
            "n1e6_act_k_sec": t_n1e6.get("act_k_sec_per_real"),
            "n1e6_act_full_unsmeared_sec": t_n1e6.get("act_full_sec_per_real"),
            "n1e5_full_untruncated_sec": t_n1e5.get("act_full_sec_per_real"),
            "projected_production_seconds": round(proj_sec, 1),
            "projected_production_cu": round(proj_cu, 3),
        }},
        "nonfinite_count": nonfinite_count,
        "elapsed_seconds": round(elapsed_total, 2),
        "estimated_pilot_cu": round(est_cu, 4),
        "summaries": summaries,
    }}
    res_path.write_text(json.dumps(out_doc, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    print(
        f"[GPU-5] Finished mode={{CONFIG['mode']}} verdict={{out_doc['verdict']}} "
        f"elapsed={{elapsed_total:.1f}}s est_cu={{est_cu:.4f}} proj_prod_cu={{proj_cu:.2f}}",
        flush=True,
    )


if __name__ == "__main__":
    main()
'''
    return script


# ---------------------------------------------------------------------------
# Post-Run Scaling Analysis & Honest Single-Set Lean Theorem Recommendation
# ---------------------------------------------------------------------------
def analyze_campaign_scaling(result_doc: dict[str, Any]) -> dict[str, Any]:
    """Fit power-law scatter exponents `(gamma, beta, alpha_c)` from completed GPU-5 summaries."""
    summaries = result_doc.get("summaries", {})
    if not isinstance(summaries, dict) or not summaries:
        raise ValueError("Missing 'summaries' in GPU-5 result document")

    # Collect (rho, eps, sd) points across density levels for each observable
    # Filter to well-resolved smearing cells (eps * rho >= 500 and sd > 0 and n_realizations >= 5)
    obs_specs = [
        ("tip_op1", "tip_op1", -6.0),
        ("tip_op_w", "tip_op_w", 0.0),
        ("tip_op_nz", "tip_op_nz", -4.0),
        ("act_k_rest", "act_k_rest", 12.0),
        ("act_k_ieh", "act_k_ieh", 12.0 * desitter4_interior_cylinder_volume()),
        ("act_full_ieh", "act_full_ieh", None),
        ("act_full_sbd", "act_full_sbd", None),
    ]

    fits_2d: dict[str, Any] = {}
    unsmeared_fits_1d: dict[str, Any] = {}
    fixed_rhok_fits_1d: dict[str, Any] = {}
    alpha_trajectories: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for obs_name, field_key, cont_lim in obs_specs:
        pts_2d: list[tuple[float, float, float]] = []
        pts_unsmeared: list[tuple[float, float]] = []
        pts_rhok1e4: list[tuple[float, float]] = []

        for lvl_key, lvl in summaries.items():
            rho = float(lvl["rho"])
            obs_map = lvl.get(field_key, {})
            if not isinstance(obs_map, dict):
                continue
            for ek, st in obs_map.items():
                if not isinstance(st, dict) or st.get("nonfinite"):
                    continue
                eps = float(ek)
                sd = float(st.get("sample_sd", 0.0))
                m = int(st.get("n_realizations", 0))
                if sd <= 0.0 or m < 5:
                    continue
                if abs(eps - 1.0) < 1e-12:
                    pts_unsmeared.append((rho, sd))
                if eps * rho >= 500.0 and rho >= 1e4:
                    pts_2d.append((rho, eps, sd))
                if abs(eps * rho - 1e4) <= 1.0 and rho >= 1e4:
                    pts_rhok1e4.append((rho, sd))

        if len(pts_2d) >= 6:
            try:
                fits_2d[obs_name] = fit_power_law_2d(pts_2d)
            except ValueError:
                pass
        if len(pts_unsmeared) >= 3:
            unsmeared_fits_1d[obs_name] = fit_power_law_1d(sorted(pts_unsmeared))
        if len(pts_rhok1e4) >= 3:
            fixed_rhok_fits_1d[obs_name] = fit_power_law_1d(sorted(pts_rhok1e4))

        # Extract alpha trajectories eps(rho) = min(1, (rho / 1e3)^(-alpha))
        traj_map: dict[str, list[dict[str, Any]]] = {}
        for alpha in DEFAULT_ALPHA_GRID:
            ak = f"alpha_{alpha:.3f}"
            rows: list[dict[str, Any]] = []
            for lvl_key, lvl in sorted(summaries.items(), key=lambda kv: float(kv[1]["rho"])):
                rho = float(lvl["rho"])
                eps_target = round(min(1.0, (rho / 1e3) ** (-alpha)), 12)
                obs_map = lvl.get(field_key, {})
                match_st = None
                for ek, st in obs_map.items():
                    if abs(float(ek) - eps_target) <= 1e-6 * max(1e-6, eps_target):
                        match_st = st
                        break
                if match_st and isinstance(match_st, dict) and not match_st.get("nonfinite"):
                    rows.append(
                        {
                            "label": lvl_key,
                            "rho": rho,
                            "eps": eps_target,
                            "rho_k": eps_target * rho,
                            "sample_mean": match_st["sample_mean"],
                            "sample_sd": match_st["sample_sd"],
                            "iqr": match_st["iqr"],
                            "rmse_to_continuum": match_st.get("rmse_to_continuum"),
                            "excess_kurtosis": match_st.get("excess_kurtosis"),
                        }
                    )
            if rows:
                traj_map[ak] = rows
        alpha_trajectories[obs_name] = traj_map

    return {
        "schema": SCHEMA_GPU5_SUMMARY,
        "epistemic_label": GPU5_EPISTEMIC_BANNER,
        "kernel_authority": KERNEL_AUTHORITY,
        "power_law_2d_fits": fits_2d,
        "unsmeared_1d_fits": unsmeared_fits_1d,
        "fixed_rhok_1e4_1d_fits": fixed_rhok_fits_1d,
        "alpha_trajectories": alpha_trajectories,
    }


# ---------------------------------------------------------------------------
# Queue Driver Helpers (Strictly via R6GpuQueue)
# ---------------------------------------------------------------------------
def build_gpu5_job_spec(
    *,
    mode: str,
    script_path: Path,
    commit: str,
    input_hash: str = "",
    seed: int = 20261230,
    estimated_cu_per_session: float | None = None,
    ttl_minutes: int | None = None,
    max_sessions: int = 1,
) -> R6JobSpec:
    """Build and fail-closed validate an `R6JobSpec` for a GPU-5 pilot or production run."""
    is_pilot = mode == "pilot"
    est_cu = (
        float(estimated_cu_per_session)
        if estimated_cu_per_session is not None
        else (8.0 if is_pilot else 20.0)
    )
    ttl = int(ttl_minutes) if ttl_minutes is not None else (30 if is_pilot else 85)
    resolved_hash = input_hash or (
        compute_file_sha256(script_path) if Path(script_path).is_file() else ""
    )
    job = R6JobSpec(
        job_id=f"gpu5-desitter4d-{mode}",
        lane=GPU5_LANE,
        title=f"GPU-5 4D de Sitter single-set variance ({mode})",
        precision=GPU5_REQUIRED_PRECISION,
        estimated_cu_per_session=est_cu,
        ttl_minutes=ttl,
        max_sessions=1 if is_pilot else max(1, int(max_sessions)),
        is_pilot=is_pilot,
        seed=int(seed),
        commit=commit,
        input_hash=resolved_hash,
        script_path=str(script_path),
        preferred_skus=("h100", "a100"),
        live_room="lab",
        epistemic_label=GPU5_REQUIRED_EPISTEMIC_LABEL,
        pilot_registration=build_gpu5_pilot_registration() if is_pilot else None,
    )
    assert_valid_gpu5_job_spec(job)
    return job


def _git_head_sha(repo_dir: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(repo_dir), text=True
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "uncommitted"


def run_gpu5_via_queue(
    *,
    mode: str,
    state_dir: Path | None = None,
    receipts_out_dir: Path | None = None,
    seed: int = 20261230,
    max_sessions: int = 4,
    estimated_cu_per_session: float | None = None,
    ttl_minutes: int | None = None,
    live_telemetry: bool = True,
    runner: Any = None,
    slots: Any = None,
    allow_test_ledger: bool = False,
    balance_reader: Any = None,
) -> list[R6JobReceipt]:
    """Execute GPU-5 pilot or production campaign strictly through `R6GpuQueue` V3.

    Real rentals (`runner is None`) ALWAYS use `R6SpendLedger.open_canonical()` outside all
    repositories; `allow_test_ledger=True` is permitted strictly with injected test runners.
    """
    work_state = Path(state_dir) if state_dir is not None else None
    if work_state is not None:
        work_state.mkdir(parents=True, exist_ok=True)
    plan = default_pilot_plan() if mode == "pilot" else default_production_plan()
    ttl = int(ttl_minutes) if ttl_minutes is not None else (30 if mode == "pilot" else 85)
    wall_budget_s = max(120, ttl * 60 - 240)

    worker_src = render_gpu5_remote_worker_script(
        mode=mode,
        plan=plan,
        seed=seed,
        wall_budget_seconds=wall_budget_s,
    )
    ledger = (
        R6SpendLedger(work_state / "test_r6_ledger.json")
        if (allow_test_ledger and work_state is not None)
        else None
    )
    queue = R6GpuQueue(
        state_dir=work_state,
        ledger=ledger,
        runner=runner,
        live_telemetry=live_telemetry,
        allow_test_ledger=allow_test_ledger,
        balance_reader=balance_reader,
    )
    queue.state_dir.mkdir(parents=True, exist_ok=True)
    worker_file = queue.state_dir / f"gpu5_worker_{mode}.py"
    worker_file.write_text(worker_src, encoding="utf-8", newline="\n")

    commit = _git_head_sha(Path(__file__).resolve().parent.parent)
    job = build_gpu5_job_spec(
        mode=mode,
        script_path=worker_file,
        commit=commit,
        input_hash=compute_file_sha256(worker_file),
        seed=seed,
        estimated_cu_per_session=estimated_cu_per_session,
        ttl_minutes=ttl,
        max_sessions=max_sessions,
    )
    receipts = queue.drain([job], slots=slots, max_workers=1)

    if receipts_out_dir is not None:
        receipts_out_dir = Path(receipts_out_dir)
        receipts_out_dir.mkdir(parents=True, exist_ok=True)
        for rec in receipts:
            dst = receipts_out_dir / f"gpu-5-{mode}-s{rec.session_index:03d}.json"
            payload = json.dumps(rec.to_dict(), indent=2, sort_keys=True) + "\n"
            assert_zero_pii(payload, context="gpu5_receipt_export")
            dst.write_text(payload, encoding="utf-8", newline="\n")
    return receipts


def main(argv: list[str] | None = None) -> int:
    exit_on_sigterm()
    parser = argparse.ArgumentParser(
        description="GPU-5: 4D de Sitter Single-Set Variance & Smearing Scaling (for CHAIN-6)"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate-exact", help="Print exact analytical CHAIN-6 calibration table")
    p_cal.add_argument("--order", type=int, default=64)

    p_run = sub.add_parser("run", help="Run GPU-5 pilot or production sweep strictly via R6GpuQueue")
    p_run.add_argument("--mode", choices=("pilot", "production"), required=True)
    p_run.add_argument("--state-dir", required=True)
    p_run.add_argument("--receipts-out-dir", default=None)
    p_run.add_argument("--seed", type=int, default=20261230)
    p_run.add_argument("--max-sessions", type=int, default=4)
    p_run.add_argument("--estimated-cu", type=float, default=None)
    p_run.add_argument("--ttl-minutes", type=int, default=None)
    p_run.add_argument("--no-stream", action="store_true")

    p_ana = sub.add_parser("analyze", help="Fit power-law scaling laws from a GPU-5 receipt JSON")
    p_ana.add_argument("--receipt", required=True)
    p_ana.add_argument("--out", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "calibrate-exact":
        v_d = desitter4_upright_volume()
        rows = []
        for label, rho in [
            ("rho=1e3", 1e3),
            ("rho=1e4", 1e4),
            ("rho=1e5", 1e5),
            ("rho=1e6", 1e6),
            ("N=1e5", 1e5 / v_d),
            ("N=3e5", 3e5 / v_d),
            ("N=1e6", 1e6 / v_d),
        ]:
            info = exact_expected_bd4_const_one_and_layers(rho, order=args.order)
            info["label"] = label
            rows.append(info)
        out_doc = {
            "epistemic_label": GPU5_EPISTEMIC_BANNER,
            "kernel_authority": KERNEL_AUTHORITY,
            "V_D": v_d,
            "V_K": desitter4_interior_cylinder_volume(),
            "rows": rows,
        }
        print(json.dumps(out_doc, indent=2, sort_keys=True))
        return 0

    if args.cmd == "run":
        recs = run_gpu5_via_queue(
            mode=args.mode,
            state_dir=Path(args.state_dir),
            receipts_out_dir=Path(args.receipts_out_dir) if args.receipts_out_dir else None,
            seed=args.seed,
            max_sessions=args.max_sessions,
            estimated_cu_per_session=args.estimated_cu,
            ttl_minutes=args.ttl_minutes,
            live_telemetry=not args.no_stream,
        )
        print(
            json.dumps(
                {
                    "mode": args.mode,
                    "sessions_executed": len(recs),
                    "final_verdict": recs[-1].verdict if recs else "NONE",
                    "total_units": round(sum(r.units for r in recs), 4),
                    "epistemic_label": GPU5_EPISTEMIC_BANNER,
                },
                indent=2,
            )
        )
        return 0 if (recs and recs[-1].verdict in ("GO", "COMPLETED")) else 1

    if args.cmd == "analyze":
        doc = json.loads(Path(args.receipt).read_text(encoding="utf-8"))
        res = doc.get("result", doc)
        summary = analyze_campaign_scaling(res)
        txt = json.dumps(summary, indent=2, sort_keys=True) + "\n"
        assert_zero_pii(txt, context="gpu5_analysis_summary")
        if args.out:
            Path(args.out).write_text(txt, encoding="utf-8", newline="\n")
        else:
            print(txt)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
