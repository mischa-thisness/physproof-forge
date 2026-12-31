#!/usr/bin/env python3
"""GPU-5: Single-Set Variance & Smearing Scaling of 4D Benincasa-Dowker Operator & Action
in Curved 4D Flat-Slice de Sitter Spacetime (for CHAIN-6).

Pure Python >= 3.10 standard library at module top level (`pyproject.toml` `dependencies = []`,
`KERNEL_AUTHORITY == 0`, zero PII / zero local paths / zero hostnames / zero balances).
Runs bit-parallel 64-bit (`and.b64` + `popc.b64`) causal interval counting with exact IEEE-754
FP64 causal relations directly on any local NVIDIA GPU via the CUDA Driver API (`libcuda.so.1`
PTX 8.0 JIT through `ctypes`) at `0.00 CU` (no `nvcc`, no `torch`, no cloud rental required),
with an independent pure-Python `int.bit_count()` reference engine for bit-exact verification.

Geometry & exact calibration match `PhysProof/Foundations/Pregeometry/DeSitterFourDimensionalCurvatureLimit.lean`:
  - Flat-slice 4D de Sitter metric `g_{mu nu}(y) = (H * t)^{-2} eta_{mu nu}` on `t < 0` (`H = 1`, `R = 12 H^2 = 12`);
  - Causal diamond `D = I^+(p) cap I^-(x_tip)` with `p = (-2, 0)`, `x_tip = (-1, 0)`, exact 4D volume
    `V_D = (4 pi / (3 H^4)) (log(1 + sigma) - sigma / (1 + sigma))`, `sigma = 1/8`;
  - Compact interior cylinder `K = {t in [-1.45, -1.25], ||x|| <= 0.12}` strictly inside `D`
    (matching CHAIN-6 Theorem 9 pure-bulk Einstein-Hilbert action `int_K R dV = 12 V_K`);
  - Exact unsmeared CHAIN-6 calibration expectations of `B_rho^{(4)}(1)(x_tip)` at `rho = 10^3..10^6`:
    `-4.0578, -5.1911, -5.6685, -5.8694 -> -6.0`;
  - Exact Sorkin / Benincasa-Dowker / Belenchia-Benincasa-Dowker epsilon-smearing (`arXiv:1001.2725`,
    `arXiv:1510.04656`) with `eps = (l / l_k)^4 = rho_k / rho in (0, 1]` satisfying the exact identity
    `E[B_{rho, eps}^{(4)}(phi)(x)] = E[B_{eps * rho, 1}^{(4)}(phi)(x)]`.

Every numerical output is strictly labelled **"computed, not proved"** (`kernel_authority == 0`).
"""
from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Sequence

from guards.pple_receipt import assert_zero_pii, find_pii_or_local_paths

# ---------------------------------------------------------------------------
# Constants & Fail-Closed Epistemic / Verification Limits
# ---------------------------------------------------------------------------
KERNEL_AUTHORITY: int = 0
SCHEMA_GPU5_RESULT = "physproof-gpu5-desitter4d-local-result/v1"
SCHEMA_GPU5_SCALING = "physproof-gpu5-desitter4d-scaling/v1"

GPU5_EPISTEMIC_BANNER: str = "computed, not proved"
GPU5_EPISTEMIC_CODE: str = "computed_not_proved"
GPU5_PROTOCOL_PATH: str = "docs/research/2026-12-30_gpu5_desitter4d_local_protocol.md"
GPU5_PROTOCOL_COMMIT: str = "fe77c55"

# Canonical CHAIN-6 4D de Sitter flat-slice diamond parameters
DEFAULT_H: float = 1.0
DEFAULT_P0: float = -2.0
DEFAULT_X0: float = -1.0

# Compact interior cylinder K = {t in [-1.45, -1.25], ||x|| <= 0.12} strictly inside D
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

DEFAULT_FIXED_RHO_K_GRID: tuple[float, ...] = (1e3, 3e3, 1e4, 3e4, 1e5, 1e6)

MAX_CALIBRATION_Z_SCORE: float = 3.5
MAX_ANCHOR_REL_ERR: float = 0.10
MAX_ORACLE_FP64_REL_DIFF: float = 1e-12


class Gpu5ValidationError(ValueError):
    """Fail-closed validation error for GPU-5 protocol, parity, or receipt checks."""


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


def invert_desitter4_sigma_for_volume(target_vol: float, H: float = DEFAULT_H) -> float:
    """Invert `(4 pi / (3 H^4)) (log(1 + sigma) - sigma / (1 + sigma)) = target_vol` exactly.

    Because `V_H(sigma)` is strictly increasing on `sigma > 0`, `rho * V_H(y, x) <= lam_safe`
    is 100% mathematically equivalent to `s2 <= (4 * sigma_safe) * y_0 * x_0` (zero `log1p` on GPU!).
    """
    if target_vol <= 0.0:
        return 0.0
    rhs = target_vol * (3.0 * (H ** 4)) / (4.0 * math.pi)
    # Bracket sigma
    lo = 0.0
    hi = max(math.sqrt(2.0 * rhs) * 2.0, 1.0)
    while (math.log1p(hi) - hi / (1.0 + hi)) < rhs:
        hi *= 2.0
    # Safeguarded Newton-Raphson to full FP64 precision
    sig = 0.5 * (lo + hi)
    for _ in range(60):
        val = (math.log1p(sig) - sig / (1.0 + sig)) - rhs
        if abs(val) <= 1e-15 * max(1.0, rhs):
            break
        if val < 0.0:
            lo = sig
        else:
            hi = sig
        deriv = sig / ((1.0 + sig) ** 2)
        nxt = sig - val / deriv if deriv > 1e-300 else 0.5 * (lo + hi)
        sig = nxt if (lo < nxt < hi) else 0.5 * (lo + hi)
    return sig


def safe_chernoff_rho_vol_cutoff(max_n_cut: int) -> float:
    """Conservative Poisson upper threshold `lam_safe` so `P(Poisson(lam_safe) <= max_n_cut) < 1e-24`."""
    if max_n_cut < 0:
        raise ValueError(f"max_n_cut must be >= 0, got {max_n_cut}")
    return float(max_n_cut) + 11.0 * math.sqrt(float(max(max_n_cut, 1))) + 65.0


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
    """Exact pure-stdlib Poisson(lam) sampler (Knuth for lam < 30, PTRS for lam >= 30)."""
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
    return float(
        exact_expected_bd4_const_one_and_layers(rho, H=H, p0=p0, x0=x0, order=order)[
            "expected_bd4_const_one"
        ]
    )


# ---------------------------------------------------------------------------
# Exact Sorkin / Benincasa-Dowker / Belenchia 4D Smearing Kernel f_4(n, eps)
# ---------------------------------------------------------------------------
def f4_smear_weight(n: int, eps: float) -> float:
    """Exact overflow/underflow-safe 4D smeared layer weight `f_4(n, eps)` (`arXiv:1510.04656`)."""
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
    total = 0.0
    comp = 0.0
    if field_vals is None:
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
    """Exact bit-parallel causal interval counter using Python `int.bit_count()` bitmasks."""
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
    """Fit `ln(sd) = a + gamma * ln(rho) + beta * ln(eps)` by exact 3x3 OLS in pure stdlib."""
    rows = [(math.log(r), math.log(e), math.log(s)) for r, e, s in points if r > 0 and e > 0 and s > 0]
    n = len(rows)
    if n < 4:
        raise ValueError(f"Need >= 4 positive (rho, eps, sd) points for 2D power-law fit, got {n}")

    xtx = [[0.0] * 3 for _ in range(3)]
    xty = [0.0] * 3
    for lr, le, ls in rows:
        xv = (1.0, lr, le)
        for i in range(3):
            xty[i] += xv[i] * ls
            for j in range(3):
                xtx[i][j] += xv[i] * xv[j]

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
# Fail-Closed Verification & Receipt Validator
# ---------------------------------------------------------------------------
def validate_gpu5_local_receipt(doc: dict[str, Any]) -> list[str]:
    """Fail-closed validation of a GPU-5 local bit-parallel measurement receipt."""
    errs: list[str] = []
    if doc.get("schema") != SCHEMA_GPU5_RESULT:
        errs.append(f"invalid_schema:{doc.get('schema')!r}")
    if doc.get("kernel_authority") != 0:
        errs.append(f"nonzero_kernel_authority:{doc.get('kernel_authority')!r}")
    if doc.get("epistemic_label") != GPU5_EPISTEMIC_BANNER:
        errs.append(f"invalid_epistemic_label:{doc.get('epistemic_label')!r}")
    if doc.get("epistemic_code") != GPU5_EPISTEMIC_CODE:
        errs.append(f"invalid_epistemic_code:{doc.get('epistemic_code')!r}")
    if float(doc.get("cloud_cu_spent", -1.0)) != 0.0:
        errs.append(f"nonzero_cloud_cu_in_local_receipt:{doc.get('cloud_cu_spent')!r}")
    if not str(doc.get("protocol_commit", "")).strip():
        errs.append("missing_protocol_commit")

    # Gate 1: Bit-exact oracle cross-check
    oracle = doc.get("oracle_crosscheck", {})
    if not isinstance(oracle, dict) or oracle.get("passed") is not True:
        errs.append("oracle_crosscheck_failed")
    else:
        if int(oracle.get("max_int_diff", -1)) != 0:
            errs.append(f"oracle_int_diff_nonzero:{oracle.get('max_int_diff')!r}")
        if float(oracle.get("max_rel_fp64_diff", 1.0)) > MAX_ORACLE_FP64_REL_DIFF:
            errs.append(f"oracle_fp64_diff_too_large:{oracle.get('max_rel_fp64_diff')!r}")

    # Gate 2: Pure-FP64 parity check (FP32-screen + FP64-tiebreak == pure FP64)
    fp64_chk = doc.get("fp64_parity_check", {})
    if not isinstance(fp64_chk, dict) or fp64_chk.get("passed") is not True:
        errs.append("fp64_parity_check_failed")
    elif int(fp64_chk.get("max_int_diff", -1)) != 0:
        errs.append(f"fp64_parity_int_diff_nonzero:{fp64_chk.get('max_int_diff')!r}")

    # Gate 3: Chernoff-safe volume pre-filter equivalence check
    fchk = doc.get("filter_equivalence_check", {})
    if not isinstance(fchk, dict) or fchk.get("passed") is not True:
        errs.append("filter_equivalence_check_failed")
    elif int(fchk.get("unsmeared_int_diff", -1)) != 0:
        errs.append(f"filter_unsmeared_int_diff_nonzero:{fchk.get('unsmeared_int_diff')!r}")

    # Gate 4: CHAIN-6 calibration checks
    cal = doc.get("chain6_calibration", {})
    if not isinstance(cal, dict):
        errs.append("chain6_calibration_missing")
    else:
        for k in ("max_abs_z_layers", "max_abs_z_unsmeared", "max_abs_z_smeared"):
            zv = float(cal.get(k, 999.0))
            if not math.isfinite(zv) or zv > MAX_CALIBRATION_Z_SCORE:
                errs.append(f"calibration_z_exceeded:{k}={zv:.3f}>{MAX_CALIBRATION_Z_SCORE}")
        rel_a = float(cal.get("rel_err_smeared_anchor", 999.0))
        if not math.isfinite(rel_a) or rel_a > MAX_ANCHOR_REL_ERR:
            errs.append(f"calibration_anchor_rel_err_exceeded:{rel_a:.4f}>{MAX_ANCHOR_REL_ERR}")

    if int(doc.get("nonfinite_count", 1)) != 0:
        errs.append(f"nonfinite_values_detected:{doc.get('nonfinite_count')!r}")

    serialized = json.dumps(doc, sort_keys=True, ensure_ascii=True)
    pii = find_pii_or_local_paths(serialized)
    if pii:
        errs.append(f"receipt_pii_detected:{pii[0]}")
    return errs


def assert_valid_gpu5_local_receipt(doc: dict[str, Any]) -> None:
    errs = validate_gpu5_local_receipt(doc)
    if errs:
        raise Gpu5ValidationError(f"GPU-5 local receipt validation failed: {'; '.join(errs)}")


# ---------------------------------------------------------------------------
# Pure-PTX 8.0 Bit-Parallel & Exact-FP64 GPU Engine (Zero `nvcc`, Zero `torch`)
# ---------------------------------------------------------------------------
PTX_DESITTER4D_SOURCE: str = r"""
.version 8.0
.target sm_80
.address_size 64

// Kernel 1A: Pure IEEE-754 FP64 single-tip out-degrees (verification kernel)
.visible .entry count_tip_outdeg_pure_f64(
    .param .u64 p_t64, .param .u64 p_x64, .param .u64 p_y64, .param .u64 p_z64,
    .param .u32 p_N, .param .u64 p_out
)
{
    .shared .align 8 .f64 st[256];
    .shared .align 8 .f64 sx[256];
    .shared .align 8 .f64 sy[256];
    .shared .align 8 .f64 sz[256];

    .reg .pred %p<6>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<20>;
    .reg .f64 %fd<16>;

    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    shl.b32 %r3, %r2, 8;
    add.u32 %r4, %r3, %r1;
    ld.param.u32 %r5, [p_N];

    ld.param.u64 %rd1, [p_t64];
    ld.param.u64 %rd2, [p_x64];
    ld.param.u64 %rd3, [p_y64];
    ld.param.u64 %rd4, [p_z64];

    mov.u64 %rd12, st;
    mov.u64 %rd13, sx;
    mov.u64 %rd14, sy;
    mov.u64 %rd15, sz;

    setp.lt.u32 %p1, %r4, %r5;
    mov.f64 %fd1, 0d0000000000000000;
    mov.f64 %fd2, 0d0000000000000000;
    mov.f64 %fd3, 0d0000000000000000;
    mov.f64 %fd4, 0d0000000000000000;
    @!%p1 bra INIT_DONE;
    mul.wide.u32 %rd5, %r4, 8;
    add.u64 %rd6, %rd1, %rd5; ld.global.f64 %fd1, [%rd6];
    add.u64 %rd6, %rd2, %rd5; ld.global.f64 %fd2, [%rd6];
    add.u64 %rd6, %rd3, %rd5; ld.global.f64 %fd3, [%rd6];
    add.u64 %rd6, %rd4, %rd5; ld.global.f64 %fd4, [%rd6];
INIT_DONE:
    mov.u32 %r6, 0;
    mov.u32 %r7, %r3;
    mul.wide.u32 %rd16, %r1, 8;
    add.u64 %rd17, %rd12, %rd16;
    add.u64 %rd18, %rd13, %rd16;
    add.u64 %rd19, %rd14, %rd16;
    add.u64 %rd11, %rd15, %rd16;

TILE_LOOP:
    setp.ge.u32 %p2, %r7, %r5;
    @%p2 bra TILE_END;

    add.u32 %r8, %r7, %r1;
    setp.lt.u32 %p3, %r8, %r5;
    @!%p3 bra SKIP_LOAD;
    mul.wide.u32 %rd5, %r8, 8;
    add.u64 %rd6, %rd1, %rd5; ld.global.f64 %fd5, [%rd6]; st.shared.f64 [%rd17], %fd5;
    add.u64 %rd6, %rd2, %rd5; ld.global.f64 %fd5, [%rd6]; st.shared.f64 [%rd18], %fd5;
    add.u64 %rd6, %rd3, %rd5; ld.global.f64 %fd5, [%rd6]; st.shared.f64 [%rd19], %fd5;
    add.u64 %rd6, %rd4, %rd5; ld.global.f64 %fd5, [%rd6]; st.shared.f64 [%rd11], %fd5;
SKIP_LOAD:
    bar.sync 0;

    @!%p1 bra AFTER_INNER;
    sub.u32 %r9, %r5, %r7;
    min.u32 %r9, %r9, 256;
    setp.ge.u32 %p4, %r4, %r7;
    mov.u32 %r10, 0;
    @%p4 sub.u32 %r10, %r4, %r7;
    @%p4 add.u32 %r10, %r10, 1;

INNER_LOOP:
    setp.ge.u32 %p4, %r10, %r9;
    @%p4 bra AFTER_INNER;
    mul.wide.u32 %rd7, %r10, 8;
    add.u64 %rd8, %rd12, %rd7; ld.shared.f64 %fd5, [%rd8];
    sub.f64 %fd9, %fd5, %fd1;
    setp.le.f64 %p5, %fd9, 0d0000000000000000;
    @%p5 bra NEXT_K;
    add.u64 %rd8, %rd13, %rd7; ld.shared.f64 %fd6, [%rd8];
    add.u64 %rd8, %rd14, %rd7; ld.shared.f64 %fd7, [%rd8];
    add.u64 %rd8, %rd15, %rd7; ld.shared.f64 %fd8, [%rd8];
    sub.f64 %fd10, %fd6, %fd2;
    sub.f64 %fd11, %fd7, %fd3;
    sub.f64 %fd12, %fd8, %fd4;
    mul.f64 %fd13, %fd9, %fd9;
    mul.f64 %fd14, %fd10, %fd10;
    fma.rn.f64 %fd14, %fd11, %fd11, %fd14;
    fma.rn.f64 %fd14, %fd12, %fd12, %fd14;
    setp.gt.f64 %p5, %fd13, %fd14;
    @%p5 add.u32 %r6, %r6, 1;
NEXT_K:
    add.u32 %r10, %r10, 1;
    bra INNER_LOOP;

AFTER_INNER:
    bar.sync 0;
    add.u32 %r7, %r7, 256;
    bra TILE_LOOP;

TILE_END:
    @!%p1 bra DONE;
    ld.param.u64 %rd10, [p_out];
    mul.wide.u32 %rd5, %r4, 4;
    add.u64 %rd10, %rd10, %rd5;
    st.global.u32 [%rd10], %r6;
DONE:
    ret;
}

// Kernel 1B: Exact FP64 single-tip out-degrees accelerated by f32 fast-screen + exact f64 tie-break
.visible .entry count_tip_outdeg_fast_f64(
    .param .u64 p_t32, .param .u64 p_x32, .param .u64 p_y32, .param .u64 p_z32,
    .param .u64 p_t64, .param .u64 p_x64, .param .u64 p_y64, .param .u64 p_z64,
    .param .u32 p_N, .param .u64 p_out
)
{
    .shared .align 4 .f32 st32[256];
    .shared .align 4 .f32 sx32[256];
    .shared .align 4 .f32 sy32[256];
    .shared .align 4 .f32 sz32[256];

    .reg .pred %p<7>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<18>;
    .reg .f64 %fd<16>;

    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    shl.b32 %r3, %r2, 8;
    add.u32 %r4, %r3, %r1;
    ld.param.u32 %r5, [p_N];

    ld.param.u64 %rd1, [p_t32];
    ld.param.u64 %rd2, [p_x32];
    ld.param.u64 %rd3, [p_y32];
    ld.param.u64 %rd4, [p_z32];

    mov.u64 %rd12, st32;
    mov.u64 %rd13, sx32;
    mov.u64 %rd14, sy32;
    mov.u64 %rd15, sz32;

    setp.lt.u32 %p1, %r4, %r5;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000;
    @!%p1 bra INIT_DONE;
    mul.wide.u32 %rd5, %r4, 4;
    add.u64 %rd6, %rd1, %rd5; ld.global.f32 %f1, [%rd6];
    add.u64 %rd6, %rd2, %rd5; ld.global.f32 %f2, [%rd6];
    add.u64 %rd6, %rd3, %rd5; ld.global.f32 %f3, [%rd6];
    add.u64 %rd6, %rd4, %rd5; ld.global.f32 %f4, [%rd6];
INIT_DONE:
    mov.u32 %r6, 0;
    mov.u32 %r7, %r3;
    mov.f32 %f16, 0f37A7C5AC;  // 2.0e-5f
    mov.f32 %f17, 0f322BCC77;  // 1.0e-8f
    mul.wide.u32 %rd16, %r1, 4;
    add.u64 %rd17, %rd12, %rd16;
    add.u64 %rd18, %rd13, %rd16;
    add.u64 %rd19, %rd14, %rd16;
    add.u64 %rd11, %rd15, %rd16;

TILE_LOOP:
    setp.ge.u32 %p2, %r7, %r5;
    @%p2 bra TILE_END;

    add.u32 %r8, %r7, %r1;
    setp.lt.u32 %p3, %r8, %r5;
    @!%p3 bra SKIP_LOAD;
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd6, %rd1, %rd5; ld.global.f32 %f5, [%rd6]; st.shared.f32 [%rd17], %f5;
    add.u64 %rd6, %rd2, %rd5; ld.global.f32 %f5, [%rd6]; st.shared.f32 [%rd18], %f5;
    add.u64 %rd6, %rd3, %rd5; ld.global.f32 %f5, [%rd6]; st.shared.f32 [%rd19], %f5;
    add.u64 %rd6, %rd4, %rd5; ld.global.f32 %f5, [%rd6]; st.shared.f32 [%rd11], %f5;
SKIP_LOAD:
    bar.sync 0;

    @!%p1 bra AFTER_INNER;
    sub.u32 %r9, %r5, %r7;
    min.u32 %r9, %r9, 256;
    setp.ge.u32 %p4, %r4, %r7;
    mov.u32 %r10, 0;
    @%p4 sub.u32 %r10, %r4, %r7;
    @%p4 add.u32 %r10, %r10, 1;

INNER_LOOP:
    setp.ge.u32 %p4, %r10, %r9;
    @%p4 bra AFTER_INNER;
    mul.wide.u32 %rd7, %r10, 4;
    add.u64 %rd8, %rd12, %rd7; ld.shared.f32 %f5, [%rd8];
    add.u64 %rd8, %rd13, %rd7; ld.shared.f32 %f6, [%rd8];
    add.u64 %rd8, %rd14, %rd7; ld.shared.f32 %f7, [%rd8];
    add.u64 %rd8, %rd15, %rd7; ld.shared.f32 %f8, [%rd8];
    sub.f32 %f9, %f5, %f1;
    sub.f32 %f10, %f6, %f2;
    sub.f32 %f11, %f7, %f3;
    sub.f32 %f12, %f8, %f4;
    mul.f32 %f13, %f9, %f9;
    mul.f32 %f14, %f10, %f10;
    fma.rn.f32 %f14, %f11, %f11, %f14;
    fma.rn.f32 %f14, %f12, %f12, %f14;
    sub.f32 %f15, %f13, %f14;
    add.f32 %f13, %f9, %f14;
    abs.f32 %f13, %f13;
    fma.rn.f32 %f13, %f16, %f13, %f17;
    setp.gt.f32 %p5, %f15, %f13;
    @%p5 bra DEFINITELY_CAUSAL;
    neg.f32 %f13, %f13;
    setp.lt.f32 %p5, %f15, %f13;
    @%p5 bra NEXT_K;

    add.u32 %r11, %r7, %r10;
    mul.wide.u32 %rd8, %r4, 8;
    mul.wide.u32 %rd9, %r11, 8;
    ld.param.u64 %rd10, [p_t64];
    add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd1, [%rd6];
    add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd5, [%rd6];
    sub.f64 %fd9, %fd5, %fd1;
    setp.le.f64 %p6, %fd9, 0d0000000000000000;
    @%p6 bra NEXT_K;
    ld.param.u64 %rd10, [p_x64];
    add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd2, [%rd6];
    add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd6, [%rd6];
    ld.param.u64 %rd10, [p_y64];
    add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd3, [%rd6];
    add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd7, [%rd6];
    ld.param.u64 %rd10, [p_z64];
    add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd4, [%rd6];
    add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd8, [%rd6];
    sub.f64 %fd10, %fd6, %fd2;
    sub.f64 %fd11, %fd7, %fd3;
    sub.f64 %fd12, %fd8, %fd4;
    mul.f64 %fd13, %fd9, %fd9;
    mul.f64 %fd14, %fd10, %fd10;
    fma.rn.f64 %fd14, %fd11, %fd11, %fd14;
    fma.rn.f64 %fd14, %fd12, %fd12, %fd14;
    setp.gt.f64 %p6, %fd13, %fd14;
    @!%p6 bra NEXT_K;

DEFINITELY_CAUSAL:
    add.u32 %r6, %r6, 1;
NEXT_K:
    add.u32 %r10, %r10, 1;
    bra INNER_LOOP;

AFTER_INNER:
    bar.sync 0;
    add.u32 %r7, %r7, 256;
    bra TILE_LOOP;

TILE_END:
    @!%p1 bra DONE;
    ld.param.u64 %rd10, [p_out];
    mul.wide.u32 %rd5, %r4, 4;
    add.u64 %rd10, %rd10, %rd5;
    st.global.u32 [%rd10], %r6;
DONE:
    ret;
}

// Kernel 2A: Coalesced warp-ballot 64-bit bit-packed Future slab for rows i in [i0, i0 + NI)
// Grid: gridDim.x = NI, gridDim.y = (W + 7) / 8, blockDim.x = 256 (8 warps, 1 u64 word/warp)
.visible .entry build_future_slab_fast_f64(
    .param .u64 p_t32, .param .u64 p_x32, .param .u64 p_y32, .param .u64 p_z32,
    .param .u64 p_t64, .param .u64 p_x64, .param .u64 p_y64, .param .u64 p_z64,
    .param .u32 p_N, .param .u32 p_i0, .param .u32 p_NI, .param .u32 p_W,
    .param .u64 p_future
)
{
    .reg .pred %p<7>;
    .reg .u32 %r<20>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<18>;
    .reg .f64 %fd<16>;

    mov.u32 %r1, %ctaid.x;     // il
    ld.param.u32 %r2, [p_NI];
    setp.ge.u32 %p1, %r1, %r2;
    @%p1 bra DONE;

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;       // warp_id in 0..7
    and.b32 %r5, %r3, 31;      // lane in 0..31

    mov.u32 %r6, %ctaid.y;
    shl.b32 %r6, %r6, 3;
    add.u32 %r6, %r6, %r4;     // w = blockIdx.y * 8 + warp_id
    ld.param.u32 %r7, [p_W];
    setp.ge.u32 %p1, %r6, %r7;
    @%p1 bra DONE;

    ld.param.u32 %r8, [p_i0];
    add.u32 %r8, %r8, %r1;     // i = i0 + il
    ld.param.u32 %r9, [p_N];

    // Output address: future + (il * W + w) * 8
    ld.param.u64 %rd15, [p_future];
    mul.wide.u32 %rd16, %r1, %r7;
    cvt.u64.u32 %rd17, %r6;
    add.u64 %rd16, %rd16, %rd17;
    shl.b64 %rd16, %rd16, 3;
    add.u64 %rd15, %rd15, %rd16;

    shl.b32 %r10, %r6, 6;      // k0 = w * 64
    add.u32 %r11, %r10, 63;    // k0 + 63
    setp.le.u32 %p1, %r11, %r8;
    @!%p1 bra COMPUTE_WORD;
    setp.eq.u32 %p2, %r5, 0;
    mov.u64 %rd18, 0;
    @%p2 st.global.u64 [%rd15], %rd18;
    ret;

COMPUTE_WORD:
    ld.param.u64 %rd1, [p_t32];
    ld.param.u64 %rd2, [p_x32];
    ld.param.u64 %rd3, [p_y32];
    ld.param.u64 %rd4, [p_z32];

    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd6, %rd1, %rd5; ld.global.f32 %f1, [%rd6];
    add.u64 %rd6, %rd2, %rd5; ld.global.f32 %f2, [%rd6];
    add.u64 %rd6, %rd3, %rd5; ld.global.f32 %f3, [%rd6];
    add.u64 %rd6, %rd4, %rd5; ld.global.f32 %f4, [%rd6];
    mov.f32 %f16, 0f37A7C5AC;  // 2.0e-5f
    mov.f32 %f17, 0f322BCC77;  // 1.0e-8f

    // Pass 0: low 32 bits (k = k0 + lane)
    add.u32 %r13, %r10, %r5;
    setp.gt.u32 %p2, %r13, %r8;
    setp.lt.and.u32 %p2, %r13, %r9, %p2;
    setp.ne.u32 %p5, %r5, %r5; // false
    @!%p2 bra LO_BALLOT;

    mul.wide.u32 %rd5, %r13, 4;
    add.u64 %rd6, %rd1, %rd5; ld.global.f32 %f5, [%rd6];
    add.u64 %rd6, %rd2, %rd5; ld.global.f32 %f6, [%rd6];
    add.u64 %rd6, %rd3, %rd5; ld.global.f32 %f7, [%rd6];
    add.u64 %rd6, %rd4, %rd5; ld.global.f32 %f8, [%rd6];
    sub.f32 %f9, %f5, %f1;
    sub.f32 %f10, %f6, %f2;
    sub.f32 %f11, %f7, %f3;
    sub.f32 %f12, %f8, %f4;
    mul.f32 %f13, %f9, %f9;
    mul.f32 %f14, %f10, %f10;
    fma.rn.f32 %f14, %f11, %f11, %f14;
    fma.rn.f32 %f14, %f12, %f12, %f14;
    sub.f32 %f15, %f13, %f14;
    add.f32 %f13, %f9, %f14;
    abs.f32 %f13, %f13;
    fma.rn.f32 %f13, %f16, %f13, %f17;
    setp.gt.f32 %p5, %f15, %f13;
    @%p5 bra LO_BALLOT;
    neg.f32 %f13, %f13;
    setp.lt.f32 %p3, %f15, %f13;
    @%p3 bra LO_BALLOT;

    mul.wide.u32 %rd8, %r8, 8;
    mul.wide.u32 %rd9, %r13, 8;
    ld.param.u64 %rd10, [p_t64];
    add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd1, [%rd6];
    add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd5, [%rd6];
    sub.f64 %fd9, %fd5, %fd1;
    setp.le.f64 %p4, %fd9, 0d0000000000000000;
    @%p4 bra LO_BALLOT;
    ld.param.u64 %rd10, [p_x64];
    add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd2, [%rd6];
    add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd6, [%rd6];
    ld.param.u64 %rd10, [p_y64];
    add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd3, [%rd6];
    add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd7, [%rd6];
    ld.param.u64 %rd10, [p_z64];
    add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd4, [%rd6];
    add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd8, [%rd6];
    sub.f64 %fd10, %fd6, %fd2;
    sub.f64 %fd11, %fd7, %fd3;
    sub.f64 %fd12, %fd8, %fd4;
    mul.f64 %fd13, %fd9, %fd9;
    mul.f64 %fd14, %fd10, %fd10;
    fma.rn.f64 %fd14, %fd11, %fd11, %fd14;
    fma.rn.f64 %fd14, %fd12, %fd12, %fd14;
    setp.gt.f64 %p5, %fd13, %fd14;

LO_BALLOT:
    vote.sync.ballot.b32 %r14, %p5, 0xffffffff;

    // Pass 1: high 32 bits (k = k0 + 32 + lane)
    add.u32 %r13, %r13, 32;
    setp.gt.u32 %p2, %r13, %r8;
    setp.lt.and.u32 %p2, %r13, %r9, %p2;
    setp.ne.u32 %p5, %r5, %r5; // false
    @!%p2 bra HI_BALLOT;

    mul.wide.u32 %rd5, %r13, 4;
    add.u64 %rd6, %rd1, %rd5; ld.global.f32 %f5, [%rd6];
    add.u64 %rd6, %rd2, %rd5; ld.global.f32 %f6, [%rd6];
    add.u64 %rd6, %rd3, %rd5; ld.global.f32 %f7, [%rd6];
    add.u64 %rd6, %rd4, %rd5; ld.global.f32 %f8, [%rd6];
    sub.f32 %f9, %f5, %f1;
    sub.f32 %f10, %f6, %f2;
    sub.f32 %f11, %f7, %f3;
    sub.f32 %f12, %f8, %f4;
    mul.f32 %f13, %f9, %f9;
    mul.f32 %f14, %f10, %f10;
    fma.rn.f32 %f14, %f11, %f11, %f14;
    fma.rn.f32 %f14, %f12, %f12, %f14;
    sub.f32 %f15, %f13, %f14;
    add.f32 %f13, %f9, %f14;
    abs.f32 %f13, %f13;
    fma.rn.f32 %f13, %f16, %f13, %f17;
    setp.gt.f32 %p5, %f15, %f13;
    @%p5 bra HI_BALLOT;
    neg.f32 %f13, %f13;
    setp.lt.f32 %p3, %f15, %f13;
    @%p3 bra HI_BALLOT;

    mul.wide.u32 %rd8, %r8, 8;
    mul.wide.u32 %rd9, %r13, 8;
    ld.param.u64 %rd10, [p_t64];
    add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd1, [%rd6];
    add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd5, [%rd6];
    sub.f64 %fd9, %fd5, %fd1;
    setp.le.f64 %p4, %fd9, 0d0000000000000000;
    @%p4 bra HI_BALLOT;
    ld.param.u64 %rd10, [p_x64];
    add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd2, [%rd6];
    add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd6, [%rd6];
    ld.param.u64 %rd10, [p_y64];
    add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd3, [%rd6];
    add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd7, [%rd6];
    ld.param.u64 %rd10, [p_z64];
    add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd4, [%rd6];
    add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd8, [%rd6];
    sub.f64 %fd10, %fd6, %fd2;
    sub.f64 %fd11, %fd7, %fd3;
    sub.f64 %fd12, %fd8, %fd4;
    mul.f64 %fd13, %fd9, %fd9;
    mul.f64 %fd14, %fd10, %fd10;
    fma.rn.f64 %fd14, %fd11, %fd11, %fd14;
    fma.rn.f64 %fd14, %fd12, %fd12, %fd14;
    setp.gt.f64 %p5, %fd13, %fd14;

HI_BALLOT:
    vote.sync.ballot.b32 %r15, %p5, 0xffffffff;

    setp.ne.u32 %p2, %r5, 0;
    @%p2 bra DONE;
    cvt.u64.u32 %rd18, %r14;
    cvt.u64.u32 %rd19, %r15;
    shl.b64 %rd19, %rd19, 32;
    or.b64 %rd18, %rd18, %rd19;
    st.global.u64 [%rd15], %rd18;
DONE:
    ret;
}

// Kernel 2B: Coalesced warp-ballot 64-bit bit-packed Past slab for indexed targets d_tgt_idx[0..NJ-1]
// Grid: gridDim.x = NJ, gridDim.y = (W + 7) / 8, blockDim.x = 256 (8 warps, 1 u64 word/warp)
.visible .entry build_past_indexed_fast_f64(
    .param .u64 p_t32, .param .u64 p_x32, .param .u64 p_y32, .param .u64 p_z32,
    .param .u64 p_t64, .param .u64 p_x64, .param .u64 p_y64, .param .u64 p_z64,
    .param .u64 p_tgt_idx, .param .u32 p_NJ, .param .u32 p_W,
    .param .u64 p_past
)
{
    .reg .pred %p<7>;
    .reg .u32 %r<20>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<18>;
    .reg .f64 %fd<16>;

    mov.u32 %r1, %ctaid.x;     // jl
    ld.param.u32 %r2, [p_NJ];
    setp.ge.u32 %p1, %r1, %r2;
    @%p1 bra DONE;

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;       // warp_id in 0..7
    and.b32 %r5, %r3, 31;      // lane in 0..31

    mov.u32 %r6, %ctaid.y;
    shl.b32 %r6, %r6, 3;
    add.u32 %r6, %r6, %r4;     // w
    ld.param.u32 %r7, [p_W];
    setp.ge.u32 %p1, %r6, %r7;
    @%p1 bra DONE;

    ld.param.u64 %rd14, [p_tgt_idx];
    mul.wide.u32 %rd5, %r1, 4;
    add.u64 %rd6, %rd14, %rd5;
    ld.global.u32 %r8, [%rd6]; // j = tgt_idx[jl]

    ld.param.u64 %rd15, [p_past];
    mul.wide.u32 %rd16, %r1, %r7;
    cvt.u64.u32 %rd17, %r6;
    add.u64 %rd16, %rd16, %rd17;
    shl.b64 %rd16, %rd16, 3;
    add.u64 %rd15, %rd15, %rd16;

    shl.b32 %r10, %r6, 6;      // k0 = w * 64
    setp.ge.u32 %p1, %r10, %r8;
    @!%p1 bra COMPUTE_WORD;
    setp.eq.u32 %p2, %r5, 0;
    mov.u64 %rd18, 0;
    @%p2 st.global.u64 [%rd15], %rd18;
    ret;

COMPUTE_WORD:
    ld.param.u64 %rd1, [p_t32];
    ld.param.u64 %rd2, [p_x32];
    ld.param.u64 %rd3, [p_y32];
    ld.param.u64 %rd4, [p_z32];

    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd6, %rd1, %rd5; ld.global.f32 %f1, [%rd6]; // tj
    add.u64 %rd6, %rd2, %rd5; ld.global.f32 %f2, [%rd6]; // xj
    add.u64 %rd6, %rd3, %rd5; ld.global.f32 %f3, [%rd6]; // yj
    add.u64 %rd6, %rd4, %rd5; ld.global.f32 %f4, [%rd6]; // zj
    mov.f32 %f16, 0f37A7C5AC;
    mov.f32 %f17, 0f322BCC77;

    // Pass 0: low 32 bits (k = k0 + lane)
    add.u32 %r13, %r10, %r5;
    setp.lt.u32 %p2, %r13, %r8;
    setp.ne.u32 %p5, %r5, %r5;
    @!%p2 bra LO_BALLOT;

    mul.wide.u32 %rd5, %r13, 4;
    add.u64 %rd6, %rd1, %rd5; ld.global.f32 %f5, [%rd6];
    add.u64 %rd6, %rd2, %rd5; ld.global.f32 %f6, [%rd6];
    add.u64 %rd6, %rd3, %rd5; ld.global.f32 %f7, [%rd6];
    add.u64 %rd6, %rd4, %rd5; ld.global.f32 %f8, [%rd6];
    sub.f32 %f9, %f1, %f5;
    sub.f32 %f10, %f2, %f6;
    sub.f32 %f11, %f3, %f7;
    sub.f32 %f12, %f4, %f8;
    mul.f32 %f13, %f9, %f9;
    mul.f32 %f14, %f10, %f10;
    fma.rn.f32 %f14, %f11, %f11, %f14;
    fma.rn.f32 %f14, %f12, %f12, %f14;
    sub.f32 %f15, %f13, %f14;
    add.f32 %f13, %f9, %f14;
    abs.f32 %f13, %f13;
    fma.rn.f32 %f13, %f16, %f13, %f17;
    setp.gt.f32 %p5, %f15, %f13;
    @%p5 bra LO_BALLOT;
    neg.f32 %f13, %f13;
    setp.lt.f32 %p3, %f15, %f13;
    @%p3 bra LO_BALLOT;

    mul.wide.u32 %rd8, %r8, 8;
    mul.wide.u32 %rd9, %r13, 8;
    ld.param.u64 %rd10, [p_t64];
    add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd1, [%rd6];
    add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd5, [%rd6];
    sub.f64 %fd9, %fd1, %fd5;
    setp.le.f64 %p4, %fd9, 0d0000000000000000;
    @%p4 bra LO_BALLOT;
    ld.param.u64 %rd10, [p_x64];
    add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd2, [%rd6];
    add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd6, [%rd6];
    ld.param.u64 %rd10, [p_y64];
    add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd3, [%rd6];
    add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd7, [%rd6];
    ld.param.u64 %rd10, [p_z64];
    add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd4, [%rd6];
    add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd8, [%rd6];
    sub.f64 %fd10, %fd2, %fd6;
    sub.f64 %fd11, %fd3, %fd7;
    sub.f64 %fd12, %fd4, %fd8;
    mul.f64 %fd13, %fd9, %fd9;
    mul.f64 %fd14, %fd10, %fd10;
    fma.rn.f64 %fd14, %fd11, %fd11, %fd14;
    fma.rn.f64 %fd14, %fd12, %fd12, %fd14;
    setp.gt.f64 %p5, %fd13, %fd14;

LO_BALLOT:
    vote.sync.ballot.b32 %r14, %p5, 0xffffffff;

    // Pass 1: high 32 bits (k = k0 + 32 + lane)
    add.u32 %r13, %r13, 32;
    setp.lt.u32 %p2, %r13, %r8;
    setp.ne.u32 %p5, %r5, %r5;
    @!%p2 bra HI_BALLOT;

    mul.wide.u32 %rd5, %r13, 4;
    add.u64 %rd6, %rd1, %rd5; ld.global.f32 %f5, [%rd6];
    add.u64 %rd6, %rd2, %rd5; ld.global.f32 %f6, [%rd6];
    add.u64 %rd6, %rd3, %rd5; ld.global.f32 %f7, [%rd6];
    add.u64 %rd6, %rd4, %rd5; ld.global.f32 %f8, [%rd6];
    sub.f32 %f9, %f1, %f5;
    sub.f32 %f10, %f2, %f6;
    sub.f32 %f11, %f3, %f7;
    sub.f32 %f12, %f4, %f8;
    mul.f32 %f13, %f9, %f9;
    mul.f32 %f14, %f10, %f10;
    fma.rn.f32 %f14, %f11, %f11, %f14;
    fma.rn.f32 %f14, %f12, %f12, %f14;
    sub.f32 %f15, %f13, %f14;
    add.f32 %f13, %f9, %f14;
    abs.f32 %f13, %f13;
    fma.rn.f32 %f13, %f16, %f13, %f17;
    setp.gt.f32 %p5, %f15, %f13;
    @%p5 bra HI_BALLOT;
    neg.f32 %f13, %f13;
    setp.lt.f32 %p3, %f15, %f13;
    @%p3 bra HI_BALLOT;

    mul.wide.u32 %rd8, %r8, 8;
    mul.wide.u32 %rd9, %r13, 8;
    ld.param.u64 %rd10, [p_t64];
    add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd1, [%rd6];
    add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd5, [%rd6];
    sub.f64 %fd9, %fd1, %fd5;
    setp.le.f64 %p4, %fd9, 0d0000000000000000;
    @%p4 bra HI_BALLOT;
    ld.param.u64 %rd10, [p_x64];
    add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd2, [%rd6];
    add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd6, [%rd6];
    ld.param.u64 %rd10, [p_y64];
    add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd3, [%rd6];
    add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd7, [%rd6];
    ld.param.u64 %rd10, [p_z64];
    add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd4, [%rd6];
    add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd8, [%rd6];
    sub.f64 %fd10, %fd2, %fd6;
    sub.f64 %fd11, %fd3, %fd7;
    sub.f64 %fd12, %fd4, %fd8;
    mul.f64 %fd13, %fd9, %fd9;
    mul.f64 %fd14, %fd10, %fd10;
    fma.rn.f64 %fd14, %fd11, %fd11, %fd14;
    fma.rn.f64 %fd14, %fd12, %fd12, %fd14;
    setp.gt.f64 %p5, %fd13, %fd14;

HI_BALLOT:
    vote.sync.ballot.b32 %r15, %p5, 0xffffffff;

    setp.ne.u32 %p2, %r5, 0;
    @%p2 bra DONE;
    cvt.u64.u32 %rd18, %r14;
    cvt.u64.u32 %rd19, %r15;
    shl.b64 %rd19, %rd19, 32;
    or.b64 %rd18, %rd18, %rd19;
    st.global.u64 [%rd15], %rd18;
DONE:
    ret;
}

// Kernel 3: Block-per-row-il, 32-target-per-warp ballot pre-filter + bit-parallel and.b64/popc.b64.
// Exact monotone sigma pre-filter uses conservative 1.005x f32 upper bound so zero valid pairs drop.
// Grid: gridDim.x = NI, blockDim.x = 256 (8 warps).
.visible .entry count_bitparallel_pairs_u64(
    .param .u64 p_t32, .param .u64 p_x32, .param .u64 p_y32, .param .u64 p_z32,
    .param .u64 p_future, .param .u64 p_past,
    .param .u64 p_tgt_idx, .param .u64 p_in_k,
    .param .u32 p_i0, .param .u32 p_NI, .param .u32 p_NJ, .param .u32 p_W,
    .param .u32 p_max_n_cut, .param .f32 p_four_sigma_safe_f32,
    .param .u32 p_hist_len, .param .u64 p_hist_all, .param .u64 p_hist_k
)
{
    .reg .pred %p<11>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<24>;
    .reg .f32 %f<18>;

    mov.u32 %r1, %ctaid.x;     // il
    ld.param.u32 %r2, [p_NI];
    setp.ge.u32 %p1, %r1, %r2;
    @%p1 bra DONE;

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;       // warp_id in 0..7
    and.b32 %r5, %r3, 31;      // lane in 0..31

    ld.param.u32 %r6, [p_i0];
    add.u32 %r7, %r6, %r1;     // i = i0 + il
    ld.param.u32 %r8, [p_NJ];
    ld.param.u32 %r9, [p_W];
    ld.param.u32 %r10, [p_max_n_cut];
    ld.param.u32 %r11, [p_hist_len];
    ld.param.f32 %f15, [p_four_sigma_safe_f32];
    setp.gt.f32 %p8, %f15, 0f00000000; // use_sigma_filter
    mov.f32 %f16, 0f37A7C5AC;  // 2.0e-5f conservative additive cushion

    ld.param.u64 %rd1, [p_t32];
    ld.param.u64 %rd2, [p_x32];
    ld.param.u64 %rd3, [p_y32];
    ld.param.u64 %rd4, [p_z32];
    ld.param.u64 %rd5, [p_future];
    ld.param.u64 %rd6, [p_past];
    ld.param.u64 %rd7, [p_tgt_idx];
    ld.param.u64 %rd8, [p_in_k];

    // f_row = future + (il * W) * 8
    mul.wide.u32 %rd9, %r1, %r9;
    shl.b64 %rd9, %rd9, 3;
    add.u64 %rd9, %rd5, %rd9;  // f_row

    @!%p8 bra SKIP_LOAD_I;
    mul.wide.u32 %rd10, %r7, 4;
    add.u64 %rd11, %rd1, %rd10; ld.global.f32 %f1, [%rd11];
    add.u64 %rd11, %rd2, %rd10; ld.global.f32 %f2, [%rd11];
    add.u64 %rd11, %rd3, %rd10; ld.global.f32 %f3, [%rd11];
    add.u64 %rd11, %rd4, %rd10; ld.global.f32 %f4, [%rd11];
SKIP_LOAD_I:

    setp.ge.u32 %p9, %r10, 2147483647; // untruncated_mode
    shl.b32 %r26, %r4, 5;      // jl_base = warp_id * 32

CHUNK_LOOP:
    setp.ge.u32 %p1, %r26, %r8;
    @%p1 bra DONE;

    add.u32 %r27, %r26, %r5;   // jl_lane = jl_base + lane
    mov.u32 %r28, 0;           // j_lane = 0
    setp.ne.u32 %p10, %r5, %r5; // cand = false
    setp.ge.u32 %p2, %r27, %r8;
    @%p2 bra DO_BALLOT;

    mul.wide.u32 %rd10, %r27, 4;
    add.u64 %rd11, %rd7, %rd10;
    ld.global.u32 %r28, [%rd11]; // j_lane = tgt_idx[jl_lane]
    setp.le.u32 %p2, %r28, %r7;
    @%p2 bra DO_BALLOT;

    // Bit-test causality: ((f_row[j_lane >> 6] >> (j_lane & 63)) & 1)
    shr.u32 %r14, %r28, 6;
    and.b32 %r15, %r28, 63;
    mul.wide.u32 %rd10, %r14, 8;
    add.u64 %rd11, %rd9, %rd10;
    ld.global.u64 %rd12, [%rd11];
    shr.u64 %rd12, %rd12, %r15;
    and.b64 %rd12, %rd12, 1;
    setp.eq.u64 %p2, %rd12, 0;
    @%p2 bra DO_BALLOT;

    @!%p8 bra SET_CAND_TRUE;
    mul.wide.u32 %rd10, %r28, 4;
    add.u64 %rd11, %rd1, %rd10; ld.global.f32 %f5, [%rd11];
    add.u64 %rd11, %rd2, %rd10; ld.global.f32 %f6, [%rd11];
    add.u64 %rd11, %rd3, %rd10; ld.global.f32 %f7, [%rd11];
    add.u64 %rd11, %rd4, %rd10; ld.global.f32 %f8, [%rd11];
    sub.f32 %f9, %f5, %f1;
    sub.f32 %f10, %f6, %f2;
    sub.f32 %f11, %f7, %f3;
    sub.f32 %f12, %f8, %f4;
    mul.f32 %f13, %f9, %f9;
    mul.f32 %f14, %f10, %f10;
    fma.rn.f32 %f14, %f11, %f11, %f14;
    fma.rn.f32 %f14, %f12, %f12, %f14;
    sub.f32 %f13, %f13, %f14;  // s2_f32
    mul.f32 %f14, %f1, %f5;    // ti * tj > 0
    fma.rn.f32 %f14, %f14, %f15, %f16; // four_sig_loose * ti * tj + 2e-5f
    setp.le.f32 %p10, %f13, %f14;
    bra DO_BALLOT;

SET_CAND_TRUE:
    setp.eq.u32 %p10, %r5, %r5; // true

DO_BALLOT:
    vote.sync.ballot.b32 %r29, %p10, 0xffffffff;

CAND_LOOP:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p2, %r29, 0;
    @%p2 bra NEXT_CHUNK;

    brev.b32 %r30, %r29;
    clz.b32 %r31, %r30;        // bit_idx = ctz(mask) in 0..31
    sub.u32 %r30, %r29, 1;
    and.b32 %r29, %r29, %r30;  // clear lowest set bit

    add.u32 %r12, %r26, %r31;  // jl = jl_base + bit_idx
    shfl.sync.idx.b32 %r13, %r28, %r31, 31, 0xffffffff; // j = tgt_idx[jl]

DO_POPC:
    mov.u32 %r16, 0;           // total_cnt = 0
    add.u32 %r17, %r7, 1;      // i + 1
    setp.le.u32 %p2, %r13, %r17;
    @%p2 bra RECORD_COUNT;

    // p_row = past + (jl * W) * 8
    mul.wide.u32 %rd13, %r12, %r9;
    shl.b64 %rd13, %rd13, 3;
    add.u64 %rd13, %rd6, %rd13; // p_row

    shr.u32 %r18, %r17, 6;     // w_start = (i + 1) >> 6
    sub.u32 %r19, %r13, 1;
    shr.u32 %r19, %r19, 6;     // w_end = (j - 1) >> 6

    @!%p9 bra EARLY_EXIT_PATH;

    // Untruncated fast path: zero inner-loop warp syncs!
    mov.u32 %r20, 0;
    add.u32 %r21, %r18, %r5;
UNTRUNC_LOOP:
    setp.gt.u32 %p3, %r21, %r19;
    @%p3 bra UNTRUNC_REDUCE;
    mul.wide.u32 %rd14, %r21, 8;
    add.u64 %rd15, %rd9, %rd14; ld.global.u64 %rd16, [%rd15];
    add.u64 %rd15, %rd13, %rd14; ld.global.u64 %rd17, [%rd15];
    and.b64 %rd16, %rd16, %rd17;
    popc.b64 %r22, %rd16;
    add.u32 %r20, %r20, %r22;
    add.u32 %r21, %r21, 32;
    bra UNTRUNC_LOOP;

UNTRUNC_REDUCE:
    shfl.sync.down.b32 %r22, %r20, 16, 31, 0xffffffff; add.u32 %r20, %r20, %r22;
    shfl.sync.down.b32 %r22, %r20, 8,  31, 0xffffffff; add.u32 %r20, %r20, %r22;
    shfl.sync.down.b32 %r22, %r20, 4,  31, 0xffffffff; add.u32 %r20, %r20, %r22;
    shfl.sync.down.b32 %r22, %r20, 2,  31, 0xffffffff; add.u32 %r20, %r20, %r22;
    shfl.sync.down.b32 %r22, %r20, 1,  31, 0xffffffff; add.u32 %r20, %r20, %r22;
    mov.u32 %r16, %r20;
    bra RECORD_COUNT;

EARLY_EXIT_PATH:
    mov.u32 %r23, 0;
    mov.u32 %r24, %r18;
EE_LOOP:
    setp.gt.u32 %p3, %r24, %r19;
    @%p3 bra EE_DONE;
    add.u32 %r21, %r24, %r5;
    mov.u32 %r20, 0;
    setp.le.u32 %p4, %r21, %r19;
    @!%p4 bra EE_REDUCE;
    mul.wide.u32 %rd14, %r21, 8;
    add.u64 %rd15, %rd9, %rd14; ld.global.u64 %rd16, [%rd15];
    add.u64 %rd15, %rd13, %rd14; ld.global.u64 %rd17, [%rd15];
    and.b64 %rd16, %rd16, %rd17;
    popc.b64 %r20, %rd16;
EE_REDUCE:
    shfl.sync.down.b32 %r22, %r20, 16, 31, 0xffffffff; add.u32 %r20, %r20, %r22;
    shfl.sync.down.b32 %r22, %r20, 8,  31, 0xffffffff; add.u32 %r20, %r20, %r22;
    shfl.sync.down.b32 %r22, %r20, 4,  31, 0xffffffff; add.u32 %r20, %r20, %r22;
    shfl.sync.down.b32 %r22, %r20, 2,  31, 0xffffffff; add.u32 %r20, %r20, %r22;
    shfl.sync.down.b32 %r22, %r20, 1,  31, 0xffffffff; add.u32 %r20, %r20, %r22;
    shfl.sync.idx.b32 %r22, %r20, 0,   31, 0xffffffff;
    add.u32 %r23, %r23, %r22;
    setp.gt.u32 %p5, %r23, %r10;
    @%p5 bra EE_DONE;
    add.u32 %r24, %r24, 32;
    bra EE_LOOP;
EE_DONE:
    mov.u32 %r16, %r23;

RECORD_COUNT:
    setp.ne.u32 %p5, %r5, 0;
    @%p5 bra CAND_LOOP;
    setp.gt.u32 %p5, %r16, %r10;
    @%p5 bra CAND_LOOP;
    setp.ge.u32 %p5, %r16, %r11;
    @%p5 bra CAND_LOOP;

    mul.wide.u32 %rd18, %r16, 8;
    ld.param.u64 %rd19, [p_hist_all];
    setp.eq.u64 %p6, %rd19, 0;
    @%p6 bra CHECK_K;
    add.u64 %rd20, %rd19, %rd18;
    atom.global.add.u64 %rd21, [%rd20], 1;

CHECK_K:
    ld.param.u64 %rd19, [p_hist_k];
    setp.eq.u64 %p6, %rd19, 0;
    @%p6 bra CAND_LOOP;
    setp.eq.u64 %p7, %rd8, 0;
    @%p7 bra ADD_K;
    mul.wide.u32 %rd22, %r13, 4;
    add.u64 %rd22, %rd8, %rd22;
    ld.global.u32 %r25, [%rd22];
    setp.eq.u32 %p7, %r25, 0;
    @%p7 bra CAND_LOOP;
ADD_K:
    add.u64 %rd20, %rd19, %rd18;
    atom.global.add.u64 %rd21, [%rd20], 1;
    bra CAND_LOOP;

NEXT_CHUNK:
    add.u32 %r26, %r26, 256;
    bra CHUNK_LOOP;

DONE:
    ret;
}
"""


class LocalPtxGpuEngine:
    """Zero-dependency CUDA Driver API (`libcuda.so.1`) PTX JIT bit-parallel counter."""

    def __init__(self, device_index: int = 0) -> None:
        self._cu = ctypes.CDLL("libcuda.so.1")
        cu = self._cu
        cu.cuInit.argtypes = [ctypes.c_uint]
        cu.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        cu.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        cu.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        cu.cuDeviceTotalMem_v2.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int]
        cu.cuMemGetInfo_v2.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        cu.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
        cu.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
        cu.cuModuleLoadDataEx.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        cu.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        cu.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        cu.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t]
        cu.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        cu.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        cu.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        cu.cuCtxSynchronize.argtypes = []

        self._chk(cu.cuInit(0), "cuInit")
        dev = ctypes.c_int(0)
        self._chk(cu.cuDeviceGet(ctypes.byref(dev), int(device_index)), "cuDeviceGet")
        self._dev = dev
        name_buf = ctypes.create_string_buffer(256)
        self._chk(cu.cuDeviceGetName(name_buf, 256, dev), "cuDeviceGetName")
        maj = ctypes.c_int(0)
        minr = ctypes.c_int(0)
        cu.cuDeviceGetAttribute(ctypes.byref(maj), 75, dev)
        cu.cuDeviceGetAttribute(ctypes.byref(minr), 76, dev)
        tot = ctypes.c_size_t(0)
        cu.cuDeviceTotalMem_v2(ctypes.byref(tot), dev)
        self.device_info: dict[str, Any] = {
            "gpu_name": name_buf.value.decode("utf-8", errors="replace"),
            "compute_cap": f"{maj.value}.{minr.value}",
            "vram_gib": round(tot.value / (1024.0 ** 3), 2),
        }

        self._ctx = ctypes.c_void_p()
        self._chk(cu.cuCtxCreate_v2(ctypes.byref(self._ctx), 0, dev), "cuCtxCreate_v2")

        err_buf = ctypes.create_string_buffer(16384)
        opts = (ctypes.c_int * 2)(5, 6)
        opt_vals = (ctypes.c_void_p * 2)(
            ctypes.cast(err_buf, ctypes.c_void_p),
            ctypes.c_void_p(16384),
        )
        self._mod = ctypes.c_void_p()
        rc = cu.cuModuleLoadDataEx(
            ctypes.byref(self._mod),
            ctypes.c_char_p(PTX_DESITTER4D_SOURCE.encode("ascii")),
            2,
            opts,
            opt_vals,
        )
        if rc != 0:
            log = err_buf.value.decode("utf-8", errors="replace")
            raise RuntimeError(f"PTX JIT compile failed (rc={rc}): {log}")

        self._fn_tip_pure = self._get_fn(b"count_tip_outdeg_pure_f64")
        self._fn_tip_fast = self._get_fn(b"count_tip_outdeg_fast_f64")
        self._fn_fut = self._get_fn(b"build_future_slab_fast_f64")
        self._fn_past = self._get_fn(b"build_past_indexed_fast_f64")
        self._fn_pairs = self._get_fn(b"count_bitparallel_pairs_u64")

    @staticmethod
    def _chk(rc: int, label: str) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA Driver API error {rc} at {label}")

    def _get_fn(self, name: bytes) -> ctypes.c_void_p:
        fn = ctypes.c_void_p()
        self._chk(self._cu.cuModuleGetFunction(ctypes.byref(fn), self._mod, name), name.decode())
        return fn

    def close(self) -> None:
        if getattr(self, "_ctx", None):
            self._cu.cuCtxDestroy_v2(self._ctx)
            self._ctx = ctypes.c_void_p()

    def __enter__(self) -> LocalPtxGpuEngine:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _alloc(self, nbytes: int) -> ctypes.c_uint64:
        d = ctypes.c_uint64(0)
        self._chk(self._cu.cuMemAlloc_v2(ctypes.byref(d), max(8, int(nbytes))), "cuMemAlloc_v2")
        return d

    def _free_all(self, ptrs: Sequence[ctypes.c_uint64]) -> None:
        for p in ptrs:
            if p.value:
                self._cu.cuMemFree_v2(p)

    def _upload_np(self, arr: Any, bufs: list[ctypes.c_uint64]) -> ctypes.c_uint64:
        d = self._alloc(arr.nbytes)
        bufs.append(d)
        if arr.nbytes > 0:
            self._chk(self._cu.cuMemcpyHtoD_v2(d, arr.ctypes.data, arr.nbytes), "HtoD")
        return d

    def count_tip_outdeg(self, t64: Any, x64: Any, y64: Any, z64: Any, *, pure_fp64: bool = False) -> Any:
        import numpy as np

        n = int(len(t64))
        out = np.zeros(n, dtype=np.int32)
        if n <= 1:
            return out
        bufs: list[ctypes.c_uint64] = []
        try:
            dt64 = self._upload_np(t64, bufs)
            dx64 = self._upload_np(x64, bufs)
            dy64 = self._upload_np(y64, bufs)
            dz64 = self._upload_np(z64, bufs)
            dout = self._alloc(out.nbytes)
            bufs.append(dout)
            cN = ctypes.c_uint32(n)
            grid_x = (n + 255) // 256
            if pure_fp64:
                args = (dt64, dx64, dy64, dz64, cN, dout)
                params = (ctypes.c_void_p * len(args))(
                    *[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args]
                )
                self._chk(
                    self._cu.cuLaunchKernel(
                        self._fn_tip_pure, grid_x, 1, 1, 256, 1, 1, 0, None, params, None
                    ),
                    "launch_tip_pure",
                )
            else:
                dt32 = self._upload_np(np.ascontiguousarray(t64, dtype=np.float32), bufs)
                dx32 = self._upload_np(np.ascontiguousarray(x64, dtype=np.float32), bufs)
                dy32 = self._upload_np(np.ascontiguousarray(y64, dtype=np.float32), bufs)
                dz32 = self._upload_np(np.ascontiguousarray(z64, dtype=np.float32), bufs)
                args = (dt32, dx32, dy32, dz32, dt64, dx64, dy64, dz64, cN, dout)
                params = (ctypes.c_void_p * len(args))(
                    *[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args]
                )
                self._chk(
                    self._cu.cuLaunchKernel(
                        self._fn_tip_fast, grid_x, 1, 1, 256, 1, 1, 0, None, params, None
                    ),
                    "launch_tip_fast",
                )
            self._chk(self._cu.cuCtxSynchronize(), "sync_tip")
            self._chk(self._cu.cuMemcpyDtoH_v2(out.ctypes.data, dout, out.nbytes), "DtoH_tip")
            return out
        finally:
            self._free_all(bufs)

    def count_bitparallel_hist(
        self,
        t64: Any,
        x64: Any,
        y64: Any,
        z64: Any,
        *,
        tgt_idx: Any,
        in_k_arr: Any | None = None,
        slab_rows: int = 16384,
        max_n_cut: int = 2147483647,
        four_sigma_safe: float = -1.0,
        hist_len: int | None = None,
        want_all: bool = True,
        want_k: bool = True,
    ) -> tuple[Any | None, Any | None]:
        import numpy as np

        n = int(len(t64))
        n_tgt = int(len(tgt_idx))
        hlen = int(hist_len) if hist_len is not None else (n + 1)
        hist_all = np.zeros(hlen, dtype=np.uint64) if want_all else None
        hist_k = np.zeros(hlen, dtype=np.uint64) if want_k else None
        if n <= 1 or n_tgt <= 0:
            return hist_all, hist_k

        w_words = (n + 63) // 64
        max_tgt = int(np.max(tgt_idx))
        active_src_n = min(max_tgt, n - 1)
        if active_src_n <= 0:
            return hist_all, hist_k

        free_m = ctypes.c_size_t(0)
        tot_m = ctypes.c_size_t(0)
        self._cu.cuMemGetInfo_v2(ctypes.byref(free_m), ctypes.byref(tot_m))
        row_bytes = w_words * 8
        # Use up to 60% of free VRAM for bitmask slabs (leaves generous headroom)
        budget = max(int((free_m.value * 3) // 5), 256 * 1024 * 1024)
        max_rows_both = max(256, int(budget // (2 * row_bytes)))
        eff_i = min(active_src_n, slab_rows if slab_rows > 0 else max_rows_both, max_rows_both)
        eff_j = min(n_tgt, slab_rows if slab_rows > 0 else max_rows_both, max_rows_both)
        # If target count is small (e.g. interior K), give remaining budget to source slab!
        if n_tgt <= max_rows_both:
            eff_j = n_tgt
            rem_budget = max(256 * 1024 * 1024, budget - eff_j * row_bytes)
            eff_i = min(active_src_n, max(256, int(rem_budget // row_bytes)))

        bufs: list[ctypes.c_uint64] = []
        try:
            dt64 = self._upload_np(t64, bufs)
            dx64 = self._upload_np(x64, bufs)
            dy64 = self._upload_np(y64, bufs)
            dz64 = self._upload_np(z64, bufs)
            dt32 = self._upload_np(np.ascontiguousarray(t64, dtype=np.float32), bufs)
            dx32 = self._upload_np(np.ascontiguousarray(x64, dtype=np.float32), bufs)
            dy32 = self._upload_np(np.ascontiguousarray(y64, dtype=np.float32), bufs)
            dz32 = self._upload_np(np.ascontiguousarray(z64, dtype=np.float32), bufs)

            tgt_c = np.ascontiguousarray(tgt_idx, dtype=np.int32)
            dtgt_base = self._upload_np(tgt_c, bufs)
            d_in_k = (
                self._upload_np(np.ascontiguousarray(in_k_arr, dtype=np.int32), bufs)
                if in_k_arr is not None
                else ctypes.c_uint64(0)
            )
            d_hist_all = ctypes.c_uint64(0)
            if hist_all is not None:
                d_hist_all = self._alloc(hist_all.nbytes)
                bufs.append(d_hist_all)
                self._chk(self._cu.cuMemsetD8_v2(d_hist_all, 0, hist_all.nbytes), "zero_hist_all")
            d_hist_k = ctypes.c_uint64(0)
            if hist_k is not None:
                d_hist_k = self._alloc(hist_k.nbytes)
                bufs.append(d_hist_k)
                self._chk(self._cu.cuMemsetD8_v2(d_hist_k, 0, hist_k.nbytes), "zero_hist_k")

            d_future = self._alloc(eff_i * row_bytes)
            d_past = self._alloc(eff_j * row_bytes)
            bufs.extend([d_future, d_past])

            cN = ctypes.c_uint32(n)
            cW = ctypes.c_uint32(w_words)
            c_max_cut = ctypes.c_uint32(int(max_n_cut))
            # Conservative 1.005x FP32 margin guarantees zero valid causal pairs are ever pruned
            c_4sig_f32 = ctypes.c_float(float(four_sigma_safe * 1.005) if four_sigma_safe > 0.0 else -1.0)
            c_hlen = ctypes.c_uint32(hlen)
            grid_w = (w_words + 7) // 8

            for j_off in range(0, n_tgt, eff_j):
                nj = min(eff_j, n_tgt - j_off)
                max_j_slab = int(np.max(tgt_c[j_off : j_off + nj]))
                if max_j_slab <= 0:
                    continue
                dtgt_slice = ctypes.c_uint64(dtgt_base.value + j_off * 4)
                cNJ = ctypes.c_uint32(nj)

                p_args = (dt32, dx32, dy32, dz32, dt64, dx64, dy64, dz64, dtgt_slice, cNJ, cW, d_past)
                p_params = (ctypes.c_void_p * len(p_args))(
                    *[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in p_args]
                )
                self._chk(
                    self._cu.cuLaunchKernel(
                        self._fn_past, nj, grid_w, 1, 256, 1, 1, 0, None, p_params, None
                    ),
                    "launch_past",
                )

                i_lim = min(max_j_slab, active_src_n)
                for i0 in range(0, i_lim, eff_i):
                    ni = min(eff_i, i_lim - i0)
                    cI0 = ctypes.c_uint32(i0)
                    cNI = ctypes.c_uint32(ni)

                    f_args = (dt32, dx32, dy32, dz32, dt64, dx64, dy64, dz64, cN, cI0, cNI, cW, d_future)
                    f_params = (ctypes.c_void_p * len(f_args))(
                        *[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in f_args]
                    )
                    self._chk(
                        self._cu.cuLaunchKernel(
                            self._fn_fut, ni, grid_w, 1, 256, 1, 1, 0, None, f_params, None
                        ),
                        "launch_fut",
                    )

                    k_args = (
                        dt32,
                        dx32,
                        dy32,
                        dz32,
                        d_future,
                        d_past,
                        dtgt_slice,
                        d_in_k,
                        cI0,
                        cNI,
                        cNJ,
                        cW,
                        c_max_cut,
                        c_4sig_f32,
                        c_hlen,
                        d_hist_all,
                        d_hist_k,
                    )
                    k_params = (ctypes.c_void_p * len(k_args))(
                        *[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in k_args]
                    )
                    self._chk(
                        self._cu.cuLaunchKernel(
                            self._fn_pairs, ni, 1, 1, 256, 1, 1, 0, None, k_params, None
                        ),
                        "launch_pairs",
                    )
                self._chk(self._cu.cuCtxSynchronize(), "sync_slab")

            if hist_all is not None:
                self._chk(
                    self._cu.cuMemcpyDtoH_v2(hist_all.ctypes.data, d_hist_all, hist_all.nbytes),
                    "DtoH_hist_all",
                )
            if hist_k is not None:
                self._chk(
                    self._cu.cuMemcpyDtoH_v2(hist_k.ctypes.data, d_hist_k, hist_k.nbytes),
                    "DtoH_hist_k",
                )
            return hist_all, hist_k
        finally:
            self._free_all(bufs)


# ---------------------------------------------------------------------------
# Fast NumPy Vectorized Helpers (Imported Lazily Only Inside Local GPU Runner)
# ---------------------------------------------------------------------------
def _sample_desitter4_np(rho: float, rng: Any, *, fixed_n: int | None = None) -> tuple[Any, Any, Any, Any]:
    import numpy as np

    v_d = desitter4_upright_volume()
    n = int(fixed_n) if fixed_n is not None else int(rng.poisson(rho * v_d))
    if n <= 0:
        z = np.empty(0, dtype=np.float64)
        return z, z, z, z

    p0, x0 = DEFAULT_P0, DEFAULT_X0
    tm = 0.5 * (p0 + x0)
    f_lo_p0 = desitter4_time_cdf_antideriv(p0, p0)
    f_lo_tm = desitter4_time_cdf_antideriv(tm, p0)
    f_hi_x0 = desitter4_time_cdf_antideriv(x0, x0)
    f_hi_tm = desitter4_time_cdf_antideriv(tm, x0)
    w_lo = f_lo_tm - f_lo_p0
    w_hi = f_hi_tm - f_hi_x0
    w_tot = w_lo + w_hi

    u = rng.random(n, dtype=np.float64)
    target = u * w_tot
    t = np.empty(n, dtype=np.float64)

    def cdf_vec(tv: Any, a: float) -> Any:
        return np.log(-tv) + 3.0 * a / tv - 1.5 * (a * a) / (tv * tv) + (a ** 3) / (3.0 * tv ** 3)

    mask_lo = target <= w_lo
    if np.any(mask_lo):
        tgt = target[mask_lo]
        lo = np.full_like(tgt, p0)
        hi = np.full_like(tgt, tm)
        guess = np.clip(p0 + (tm - p0) * np.power(np.clip(tgt / w_lo, 0.0, 1.0), 0.25), p0 + 1e-12, tm - 1e-12)
        for _ in range(18):
            val = (cdf_vec(guess, p0) - f_lo_p0) - tgt
            lo = np.where(val < 0.0, guess, lo)
            hi = np.where(val >= 0.0, guess, hi)
            deriv = ((guess - p0) ** 3) / (guess ** 4)
            step = np.where(deriv > 1e-300, guess - val / deriv, 0.5 * (lo + hi))
            guess = np.where((step > lo) & (step < hi), step, 0.5 * (lo + hi))
        t[mask_lo] = guess

    mask_hi = ~mask_lo
    if np.any(mask_hi):
        rem = target[mask_hi] - w_lo
        lo = np.full_like(rem, tm)
        hi = np.full_like(rem, x0)
        guess = np.clip(x0 - (x0 - tm) * np.power(np.clip((w_hi - rem) / w_hi, 0.0, 1.0), 0.25), tm + 1e-12, x0 - 1e-12)
        for _ in range(18):
            val = (f_hi_tm - cdf_vec(guess, x0)) - rem
            lo = np.where(val < 0.0, guess, lo)
            hi = np.where(val >= 0.0, guess, hi)
            deriv = ((x0 - guess) ** 3) / (guess ** 4)
            step = np.where(deriv > 1e-300, guess - val / deriv, 0.5 * (lo + hi))
            guess = np.where((step > lo) & (step < hi), step, 0.5 * (lo + hi))
        t[mask_hi] = guess

    r_max = np.minimum(t - p0, x0 - t)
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


def _f4_weights_np(n_arr: Any, eps: float) -> Any:
    import numpy as np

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


def _eval_tip_ops_np(out_deg: Any, t: Any, x: Any, rho: float, eps_list: Sequence[float]) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    import numpy as np

    n = int(len(out_deg))
    phi_w = t + 1.0 + x * x
    phi_nz = 1.0 + x * x
    res_1: dict[str, float] = {}
    res_w: dict[str, float] = {}
    res_nz: dict[str, float] = {}
    if n == 0:
        for eps in eps_list:
            ek = f"{eps:.8g}"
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
        ek = f"{eps:.8g}"
        pref = 4.0 * math.sqrt(eps * rho) / math.sqrt(6.0)
        fw = _f4_weights_np(uniq_n, eps)
        res_1[ek] = float(pref * (-1.0 + eps * float(np.sum(cnts * fw))))
        res_w[ek] = float(pref * (0.0 + eps * float(np.sum(sum_w * fw))))
        res_nz[ek] = float(pref * (-1.0 + eps * float(np.sum(sum_nz * fw))))
    return res_1, res_w, res_nz


def _eval_actions_hist_np(
    n_elem: int, hist: Any, rho: float, eps_list: Sequence[float], eps_min: float = 0.0
) -> tuple[dict[str, float], dict[str, float]]:
    import numpy as np

    nz = np.nonzero(hist)[0]
    cnts = hist[nz].astype(np.float64)
    sbd_m: dict[str, float] = {}
    ieh_m: dict[str, float] = {}
    for eps in eps_list:
        if eps < eps_min - 1e-15:
            continue
        ek = f"{eps:.8g}"
        fw = _f4_weights_np(nz, eps) if len(nz) > 0 else np.empty(0, dtype=np.float64)
        weighted = float(np.sum(cnts * fw)) if len(nz) > 0 else 0.0
        s_bd = (4.0 * math.sqrt(eps) / math.sqrt(6.0)) * (float(n_elem) - eps * weighted)
        i_eh = (2.0 / math.sqrt(rho)) * s_bd
        sbd_m[ek] = float(s_bd)
        ieh_m[ek] = float(i_eh)
    return sbd_m, ieh_m


def level_epsilon_list(rho: float) -> list[float]:
    eps_set = set(DEFAULT_EPSILON_GRID)
    for rk in DEFAULT_FIXED_RHO_K_GRID:
        e = rk / rho
        if 1e-6 <= e <= 1.0:
            eps_set.add(round(e, 12))
    for alpha in DEFAULT_ALPHA_GRID:
        e = min(1.0, (rho / 1e3) ** (-alpha))
        if 1e-6 <= e <= 1.0:
            eps_set.add(round(e, 12))
    return sorted(eps_set, reverse=True)


# ---------------------------------------------------------------------------
# Full Local RTX 5090 Campaign Driver (0.00 CU, Strict Verification Gates First)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DensityLevelPlan:
    label: str
    rho: float
    n_realizations_tip: int
    n_realizations_action_full: int
    n_realizations_action_k: int
    n_realizations_action_k_cut3: int = 0
    full_action_max_n_cut: int | None = None
    full_action_eps_min: float = 1e-5
    slab_rows: int = 0


def default_local_campaign_plan() -> list[DensityLevelPlan]:
    """Full 4D de Sitter variance & smearing plan up to N = 1,000,000 dots (`0.00 CU` local GPU)."""
    v_d = desitter4_upright_volume()
    return [
        DensityLevelPlan("rho_1e3", 1e3, 4000, 1000, 1000, 0, None, 1e-5, 0),
        DensityLevelPlan("rho_1e4", 1e4, 2000, 600, 600, 0, None, 1e-5, 0),
        DensityLevelPlan("rho_1e5", 1e5, 800, 300, 300, 0, None, 1e-5, 0),
        DensityLevelPlan("rho_1e6", 1e6, 400, 200, 200, 0, None, 1e-5, 0),
        DensityLevelPlan("N_1e5", 1e5 / v_d, 160, 50, 160, 0, None, 1e-5, 0),
        DensityLevelPlan("N_3e5", 3e5 / v_d, 100, 10, 64, 0, 3, 1.0, 0),
        DensityLevelPlan("N_1e6", 1e6 / v_d, 64, 0, 6, 14, None, 1.0, 0),
    ]


def run_local_gpu_campaign(
    *,
    plan: Sequence[DensityLevelPlan] | None = None,
    seed: int = 20261230,
    out_path: Path | None = None,
    max_wall_seconds: int = 1600,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute the full GPU-5 4D de Sitter campaign on the local NVIDIA GPU (`0.00 CU`)."""
    import numpy as np

    os.environ.setdefault("OMP_NUM_THREADS", "4")
    t_start = time.monotonic()
    levels = list(plan) if plan is not None else default_local_campaign_plan()
    v_d = desitter4_upright_volume()
    v_k = desitter4_interior_cylinder_volume()

    # Precompute exact analytical CHAIN-6 & fixed-rho_k expectations in pure stdlib
    exact_cal: dict[str, Any] = {
        lvl.label: exact_expected_bd4_const_one_and_layers(lvl.rho, order=64) for lvl in levels
    }
    exact_rhok: dict[float, float] = {
        rk: exact_expected_bd4_const_one(rk, order=64) for rk in DEFAULT_FIXED_RHO_K_GRID
    }

    with LocalPtxGpuEngine() as eng:
        if verbose:
            print(f"[GPU-5 local] PTX JIT ready on {eng.device_info}", flush=True)

        # Gate 1: Bit-exact cross-check vs pure-Python stdlib int.bit_count() oracle
        rng_chk = np.random.default_rng(seed + 777)
        max_int_diff = 0
        max_rel_fp64 = 0.0
        oracle_cases: list[dict[str, Any]] = []
        for n_test, rho_test in ((280, 1e4), (1000, 3.5e4)):
            t, x, y, z = _sample_desitter4_np(rho_test, rng_chk, fixed_n=n_test)
            pts = list(zip(t.tolist(), x.tolist(), y.tolist(), z.tolist()))
            in_k = ((t >= INTERIOR_K_T_LO) & (t <= INTERIOR_K_T_HI) & (x * x + y * y + z * z <= INTERIOR_K_RADIUS ** 2)).astype(np.int32)
            ref = bitparallel_count_intervals_stdlib(pts, in_k.tolist())
            cu_deg = eng.count_tip_outdeg(t, x, y, z, pure_fp64=False)
            cu_deg_pure = eng.count_tip_outdeg(t, x, y, z, pure_fp64=True)
            all_idx = np.arange(len(t), dtype=np.int32)
            cu_all, cu_k = eng.count_bitparallel_hist(
                t, x, y, z, tgt_idx=all_idx, in_k_arr=in_k, slab_rows=512,
                max_n_cut=2147483647, four_sigma_safe=-1.0, hist_len=len(t) + 1,
                want_all=True, want_k=True,
            )
            k_idx = np.nonzero(in_k)[0].astype(np.int32)
            _, cu_k_tgt = eng.count_bitparallel_hist(
                t, x, y, z, tgt_idx=k_idx, in_k_arr=None, slab_rows=256,
                max_n_cut=2147483647, four_sigma_safe=-1.0, hist_len=len(t) + 1,
                want_all=False, want_k=True,
            )
            ref_all_arr = np.zeros(len(t) + 1, dtype=np.uint64)
            for k_c, v_c in ref["hist_all"].items():
                ref_all_arr[k_c] = v_c
            ref_k_arr = np.zeros(len(t) + 1, dtype=np.uint64)
            for k_c, v_c in ref["hist_interior"].items():
                ref_k_arr[k_c] = v_c
            d_deg = int(np.max(np.abs(np.asarray(ref["out_degrees"], dtype=np.int64) - cu_deg.astype(np.int64))))
            d_pure = int(np.max(np.abs(cu_deg.astype(np.int64) - cu_deg_pure.astype(np.int64))))
            d_all = int(np.max(np.abs(ref_all_arr.astype(np.int64) - cu_all.astype(np.int64))))
            d_k = int(np.max(np.abs(ref_k_arr.astype(np.int64) - cu_k.astype(np.int64))))
            d_kt = int(np.max(np.abs(ref_k_arr.astype(np.int64) - cu_k_tgt.astype(np.int64))))
            max_int_diff = max(max_int_diff, d_deg, d_pure, d_all, d_k, d_kt)

            cu_op1, _, _ = _eval_tip_ops_np(cu_deg, t, x, rho_test, DEFAULT_EPSILON_GRID)
            for eps in DEFAULT_EPSILON_GRID:
                ek = f"{eps:.8g}"
                ref_v = eval_bd4_tip_operator(ref["out_degrees"], None, 1.0, rho_test, eps)
                max_rel_fp64 = max(max_rel_fp64, abs(ref_v - cu_op1[ek]) / max(1.0, abs(ref_v)))
            oracle_cases.append({
                "n": n_test,
                "diff_outdeg": d_deg,
                "diff_pure_f64": d_pure,
                "diff_hist_all": d_all,
                "diff_hist_k": d_k,
                "diff_hist_k_targeted": d_kt,
            })
        oracle_crosscheck = {
            "passed": (max_int_diff == 0 and max_rel_fp64 <= MAX_ORACLE_FP64_REL_DIFF),
            "max_int_diff": max_int_diff,
            "max_rel_fp64_diff": max_rel_fp64,
            "cases": oracle_cases,
        }
        if verbose:
            print(f"[GPU-5 local] Gate 1 oracle crosscheck: {oracle_crosscheck}", flush=True)

        # Gate 2 & Gate 3: Pure-FP64 parity + Chernoff-safe volume pre-filter parity at rho=1e6
        rng_f = np.random.default_rng(seed + 999)
        rho_chk = 1e6
        tf, xf, yf, zf = _sample_desitter4_np(rho_chk, rng_f)
        nf = len(tf)
        d_fast_chk = eng.count_tip_outdeg(tf, xf, yf, zf, pure_fp64=False)
        d_pure_chk = eng.count_tip_outdeg(tf, xf, yf, zf, pure_fp64=True)
        fp64_diff = int(np.max(np.abs(d_fast_chk.astype(np.int64) - d_pure_chk.astype(np.int64))))
        fp64_parity_check = {
            "passed": fp64_diff == 0,
            "n_elements": nf,
            "max_int_diff": fp64_diff,
        }

        all_f = np.arange(nf, dtype=np.int32)
        unfilt_all, _ = eng.count_bitparallel_hist(
            tf, xf, yf, zf, tgt_idx=all_f, in_k_arr=None, slab_rows=32768,
            max_n_cut=2147483647, four_sigma_safe=-1.0, hist_len=nf + 1,
            want_all=True, want_k=False,
        )
        lam3 = safe_chernoff_rho_vol_cutoff(3)
        sig3 = invert_desitter4_sigma_for_volume(lam3 / rho_chk, DEFAULT_H)
        filt3_all, _ = eng.count_bitparallel_hist(
            tf, xf, yf, zf, tgt_idx=all_f, in_k_arr=None, slab_rows=16384,
            max_n_cut=3, four_sigma_safe=4.0 * sig3, hist_len=16,
            want_all=True, want_k=False,
        )
        diff3 = int(np.max(np.abs(unfilt_all[:4].astype(np.int64) - filt3_all[:4].astype(np.int64))))

        lam500 = safe_chernoff_rho_vol_cutoff(500)
        sig500 = invert_desitter4_sigma_for_volume(lam500 / rho_chk, DEFAULT_H)
        filt500_all, _ = eng.count_bitparallel_hist(
            tf, xf, yf, zf, tgt_idx=all_f, in_k_arr=None, slab_rows=16384,
            max_n_cut=500, four_sigma_safe=4.0 * sig500, hist_len=504,
            want_all=True, want_k=False,
        )
        diff500 = int(np.max(np.abs(unfilt_all[:501].astype(np.int64) - filt500_all[:501].astype(np.int64))))
        s_u, _ = _eval_actions_hist_np(nf, unfilt_all, rho_chk, [1.0, 0.2, 0.1])
        s_f, _ = _eval_actions_hist_np(nf, filt500_all, rho_chk, [1.0, 0.2, 0.1])
        rel_01 = abs(s_u["0.1"] - s_f["0.1"]) / max(1.0, abs(s_u["0.1"]))
        filter_equiv_check = {
            "passed": (diff3 == 0 and diff500 == 0 and rel_01 <= MAX_ORACLE_FP64_REL_DIFF),
            "n_elements": nf,
            "unsmeared_int_diff": diff3,
            "cut500_int_diff": diff500,
            "rel_diff_eps_0p1": rel_01,
        }
        if verbose:
            print(f"[GPU-5 local] Gate 2 FP64 parity: {fp64_parity_check}", flush=True)
            print(f"[GPU-5 local] Gate 3 filter parity: {filter_equiv_check}", flush=True)

        if not (oracle_crosscheck["passed"] and fp64_parity_check["passed"] and filter_equiv_check["passed"]):
            raise Gpu5ValidationError("Pre-run GPU-5 bit-exactness verification gate failed!")

        # Main density & smearing sweep
        summaries: dict[str, Any] = {}
        nonfinite_count = 0
        max_abs_z_layers = 0.0
        max_abs_z_unsmeared = 0.0
        max_abs_z_smeared = 0.0
        rel_err_smeared_anchor = 999.0
        cal_details: dict[str, Any] = {"layers": {}, "unsmeared": {}, "smeared_rhok": {}}

        for lvl_idx, lvl in enumerate(levels):
            if (time.monotonic() - t_start) >= max_wall_seconds:
                if verbose:
                    print(f"[GPU-5 local] Wall budget {max_wall_seconds}s reached before {lvl.label}", flush=True)
                break
            rho = float(lvl.rho)
            eps_list = level_epsilon_list(rho)
            ex = exact_cal[lvl.label]

            n_elems: list[int] = []
            n_ks: list[int] = []
            layers: list[list[int]] = [[], [], [], []]
            tip_op1: dict[str, list[float]] = {f"{e:.8g}": [] for e in eps_list}
            tip_opw: dict[str, list[float]] = {f"{e:.8g}": [] for e in eps_list}
            tip_opnz: dict[str, list[float]] = {f"{e:.8g}": [] for e in eps_list}
            act_full_sbd: dict[str, list[float]] = {}
            act_full_ieh: dict[str, list[float]] = {}
            act_k_ieh: dict[str, list[float]] = {}
            act_k_rest: dict[str, list[float]] = {}
            tip_sec = 0.0
            act_full_sec = 0.0
            act_k_sec = 0.0

            four_sig_full = -1.0
            if lvl.full_action_max_n_cut is not None:
                lam_s = safe_chernoff_rho_vol_cutoff(lvl.full_action_max_n_cut)
                four_sig_full = 4.0 * invert_desitter4_sigma_for_volume(lam_s / rho, DEFAULT_H)
            four_sig_k3 = -1.0
            if lvl.n_realizations_action_k_cut3 > 0:
                lam_k3 = safe_chernoff_rho_vol_cutoff(3)
                four_sig_k3 = 4.0 * invert_desitter4_sigma_for_volume(lam_k3 / rho, DEFAULT_H)
            act_k_unfilt_sec = 0.0
            act_k_cut3_sec = 0.0
            n_k_unfilt_done = 0
            n_k_cut3_done = 0

            for r_i in range(lvl.n_realizations_tip):
                if (time.monotonic() - t_start) >= max_wall_seconds and r_i >= 6:
                    break
                r_seed = seed + lvl_idx * 1_000_000 + r_i
                rng = np.random.default_rng(r_seed)
                t0_r = time.monotonic()
                t, x, y, z = _sample_desitter4_np(rho, rng)
                n = len(t)
                in_k = ((t >= INTERIOR_K_T_LO) & (t <= INTERIOR_K_T_HI) & (x * x + y * y + z * z <= INTERIOR_K_RADIUS ** 2)).astype(np.int32)
                n_k = int(np.sum(in_k))

                t_tip0 = time.monotonic()
                out_deg = eng.count_tip_outdeg(t, x, y, z, pure_fp64=False)
                tip_sec += time.monotonic() - t_tip0

                n_elems.append(n)
                n_ks.append(n_k)
                for k_i in range(4):
                    layers[k_i].append(int(np.sum(out_deg == k_i)))
                op1, opw, opnz = _eval_tip_ops_np(out_deg, t, x, rho, eps_list)
                for ek, val in op1.items():
                    tip_op1[ek].append(val)
                for ek, val in opw.items():
                    tip_opw[ek].append(val)
                for ek, val in opnz.items():
                    tip_opnz[ek].append(val)

                need_full = r_i < lvl.n_realizations_action_full
                need_k = r_i < lvl.n_realizations_action_k
                need_k_cut3 = (
                    (not need_k)
                    and (lvl.n_realizations_action_k <= r_i < lvl.n_realizations_action_k + lvl.n_realizations_action_k_cut3)
                )
                if need_full and lvl.full_action_max_n_cut is None:
                    t_a0 = time.monotonic()
                    all_idx = np.arange(n, dtype=np.int32)
                    hist_all, hist_k = eng.count_bitparallel_hist(
                        t, x, y, z, tgt_idx=all_idx, in_k_arr=in_k, slab_rows=lvl.slab_rows,
                        max_n_cut=2147483647, four_sigma_safe=-1.0, hist_len=n + 1,
                        want_all=True, want_k=need_k,
                    )
                    dt_a = time.monotonic() - t_a0
                    act_full_sec += dt_a
                    if need_k:
                        act_k_sec += dt_a
                        act_k_unfilt_sec += dt_a
                        n_k_unfilt_done += 1
                    sbd_f, ieh_f = _eval_actions_hist_np(n, hist_all, rho, eps_list, 0.0)
                    for ek in sbd_f:
                        act_full_sbd.setdefault(ek, []).append(sbd_f[ek])
                        act_full_ieh.setdefault(ek, []).append(ieh_f[ek])
                    if need_k and hist_k is not None:
                        _, ieh_k = _eval_actions_hist_np(n_k, hist_k, rho, eps_list, 0.0)
                        for ek, v_i in ieh_k.items():
                            act_k_ieh.setdefault(ek, []).append(v_i)
                            act_k_rest.setdefault(ek, []).append(v_i / v_k)
                else:
                    if need_k:
                        t_k0 = time.monotonic()
                        k_idx = np.nonzero(in_k)[0].astype(np.int32)
                        _, hist_k = eng.count_bitparallel_hist(
                            t, x, y, z, tgt_idx=k_idx, in_k_arr=None, slab_rows=lvl.slab_rows,
                            max_n_cut=2147483647, four_sigma_safe=-1.0, hist_len=n + 1,
                            want_all=False, want_k=True,
                        )
                        dt_k = time.monotonic() - t_k0
                        act_k_sec += dt_k
                        act_k_unfilt_sec += dt_k
                        n_k_unfilt_done += 1
                        _, ieh_k = _eval_actions_hist_np(n_k, hist_k, rho, eps_list, 0.0)
                        for ek, v_i in ieh_k.items():
                            act_k_ieh.setdefault(ek, []).append(v_i)
                            act_k_rest.setdefault(ek, []).append(v_i / v_k)
                    elif need_k_cut3:
                        t_k0 = time.monotonic()
                        k_idx = np.nonzero(in_k)[0].astype(np.int32)
                        _, hist_k = eng.count_bitparallel_hist(
                            t, x, y, z, tgt_idx=k_idx, in_k_arr=None, slab_rows=lvl.slab_rows,
                            max_n_cut=3, four_sigma_safe=four_sig_k3, hist_len=16,
                            want_all=False, want_k=True,
                        )
                        dt_k = time.monotonic() - t_k0
                        act_k_sec += dt_k
                        act_k_cut3_sec += dt_k
                        n_k_cut3_done += 1
                        _, ieh_k = _eval_actions_hist_np(n_k, hist_k, rho, [1.0], 1.0)
                        for ek, v_i in ieh_k.items():
                            act_k_ieh.setdefault(ek, []).append(v_i)
                            act_k_rest.setdefault(ek, []).append(v_i / v_k)
                    if need_full and lvl.full_action_max_n_cut is not None:
                        t_f0 = time.monotonic()
                        all_idx = np.arange(n, dtype=np.int32)
                        hist_all, _ = eng.count_bitparallel_hist(
                            t, x, y, z, tgt_idx=all_idx, in_k_arr=None, slab_rows=lvl.slab_rows,
                            max_n_cut=int(lvl.full_action_max_n_cut),
                            four_sigma_safe=four_sig_full,
                            hist_len=int(lvl.full_action_max_n_cut) + 4,
                            want_all=True, want_k=False,
                        )
                        act_full_sec += time.monotonic() - t_f0
                        sbd_f, ieh_f = _eval_actions_hist_np(
                            n, hist_all, rho, eps_list, lvl.full_action_eps_min
                        )
                        for ek in sbd_f:
                            act_full_sbd.setdefault(ek, []).append(sbd_f[ek])
                            act_full_ieh.setdefault(ek, []).append(ieh_f[ek])

                done = r_i + 1
                if verbose and (
                    lvl.label in ("N_3e5", "N_1e6")
                    or (lvl.label == "N_1e5" and (done % 20 == 0 or done == lvl.n_realizations_tip))
                    or done == lvl.n_realizations_tip
                    or done % 500 == 0
                ):
                    print(
                        f"[GPU-5 local] {lvl.label:8s} {done:4d}/{lvl.n_realizations_tip} "
                        f"N={n:7d} N_K={n_k:5d} dt={time.monotonic()-t0_r:.2f}s "
                        f"elapsed={time.monotonic()-t_start:.1f}s",
                        flush=True,
                    )

            # Summarize level
            layer_sums = []
            for k_i in range(4):
                s = summarize_samples(layers[k_i], exact_mean=ex["expected_layer_counts"][k_i])
                if lvl.label in ("rho_1e3", "rho_1e4", "rho_1e5", "rho_1e6"):
                    max_abs_z_layers = max(max_abs_z_layers, abs(float(s["z_score"])))
                    cal_details["layers"][f"{lvl.label}_k{k_i}"] = {
                        "mean": s["sample_mean"],
                        "exact": s["exact_mean"],
                        "z": s["z_score"],
                    }
                layer_sums.append(s)

            tip1_sum: dict[str, Any] = {}
            tipw_sum: dict[str, Any] = {}
            tipnz_sum: dict[str, Any] = {}
            for ek, vals in tip_op1.items():
                eps_v = float(ek)
                rhok = eps_v * rho
                ex_m: float | None = None
                if abs(eps_v - 1.0) < 1e-12:
                    ex_m = float(ex["expected_bd4_const_one"])
                else:
                    for rk_k, rk_v in exact_rhok.items():
                        if abs(rk_k - rhok) <= 1e-5 * max(1.0, rhok):
                            ex_m = float(rk_v)
                            break
                s1 = summarize_samples(vals, exact_mean=ex_m, continuum_limit=-6.0)
                sw = summarize_samples(tip_opw[ek], continuum_limit=0.0)
                snz = summarize_samples(tip_opnz[ek], continuum_limit=-4.0)
                tip1_sum[ek] = s1
                tipw_sum[ek] = sw
                tipnz_sum[ek] = snz

                if abs(eps_v - 1.0) < 1e-12 and lvl.label in ("rho_1e3", "rho_1e4", "rho_1e5", "rho_1e6"):
                    max_abs_z_unsmeared = max(max_abs_z_unsmeared, abs(float(s1["z_score"])))
                    cal_details["unsmeared"][lvl.label] = {
                        "mean": s1["sample_mean"],
                        "se": s1["mean_se"],
                        "exact": s1["exact_mean"],
                        "z": s1["z_score"],
                    }
                if ex_m is not None and abs(eps_v - 1.0) > 1e-9 and lvl.label in ("rho_1e5", "rho_1e6", "N_1e5", "N_3e5", "N_1e6"):
                    if any(abs(rhok - tgt) <= 1e-4 * tgt for tgt in (1e3, 1e4, 1e5, 1e6)):
                        max_abs_z_smeared = max(max_abs_z_smeared, abs(float(s1["z_score"])))
                        rel_err = abs(s1["sample_mean"] - ex_m) / abs(ex_m)
                        if lvl.label == "rho_1e6" and abs(rhok - 1e3) <= 1.0:
                            rel_err_smeared_anchor = rel_err
                        cal_details["smeared_rhok"][f"{lvl.label}_rhok_{int(round(rhok))}"] = {
                            "eps": eps_v,
                            "mean": s1["sample_mean"],
                            "se": s1["mean_se"],
                            "exact": ex_m,
                            "z": s1["z_score"],
                            "rel_err": rel_err,
                        }

            n_done = len(n_elems)
            n_full_done = len(act_full_ieh.get("1", []))
            n_k_done = len(act_k_ieh.get("1", []))
            summaries[lvl.label] = {
                "label": lvl.label,
                "rho": rho,
                "expected_n": ex["expected_n"],
                "expected_n_k": rho * v_k,
                "n_elements_summary": summarize_samples(n_elems, exact_mean=ex["expected_n"]),
                "n_interior_summary": summarize_samples(n_ks, exact_mean=rho * v_k),
                "tip_layers": layer_sums,
                "tip_op1": tip1_sum,
                "tip_op_w": tipw_sum,
                "tip_op_nz": tipnz_sum,
                "act_full_sbd": {ek: summarize_samples(v) for ek, v in act_full_sbd.items()},
                "act_full_ieh": {ek: summarize_samples(v) for ek, v in act_full_ieh.items()},
                "act_k_ieh": {ek: summarize_samples(v, continuum_limit=12.0 * v_k) for ek, v in act_k_ieh.items()},
                "act_k_rest": {ek: summarize_samples(v, continuum_limit=12.0) for ek, v in act_k_rest.items()},
                "timings": {
                    "n_tip_done": n_done,
                    "n_act_full_done": n_full_done,
                    "n_act_k_done": n_k_done,
                    "n_act_k_unfilt_done": n_k_unfilt_done,
                    "n_act_k_cut3_done": n_k_cut3_done,
                    "tip_sec_per_real": round(tip_sec / max(1, n_done), 4),
                    "act_full_sec_per_real": round(act_full_sec / max(1, n_full_done), 4) if n_full_done else None,
                    "act_k_sec_per_real": round(act_k_sec / max(1, n_k_done), 4) if n_k_done else None,
                    "act_k_unfilt_sec_per_real": round(act_k_unfilt_sec / max(1, n_k_unfilt_done), 4) if n_k_unfilt_done else None,
                    "act_k_cut3_sec_per_real": round(act_k_cut3_sec / max(1, n_k_cut3_done), 4) if n_k_cut3_done else None,
                },
            }
            if out_path is not None:
                p_ckpt = Path(str(out_path) + ".partial.json")
                p_ckpt.parent.mkdir(parents=True, exist_ok=True)
                p_ckpt.write_text(
                    json.dumps(
                        {
                            "completed_levels": list(summaries.keys()),
                            "elapsed_seconds": round(time.monotonic() - t_start, 2),
                            "summaries": summaries,
                        },
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n",
                    encoding="utf-8",
                    newline="\n",
                )

        elapsed = time.monotonic() - t_start
        result_doc: dict[str, Any] = {
            "schema": SCHEMA_GPU5_RESULT,
            "kernel_authority": KERNEL_AUTHORITY,
            "epistemic_label": GPU5_EPISTEMIC_BANNER,
            "epistemic_code": GPU5_EPISTEMIC_CODE,
            "cloud_cu_spent": 0.0,
            "protocol_path": GPU5_PROTOCOL_PATH,
            "protocol_commit": GPU5_PROTOCOL_COMMIT,
            "seed": int(seed),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_seconds": round(elapsed, 2),
            "device_info": eng.device_info,
            "geometry": {
                "H": DEFAULT_H,
                "p0": DEFAULT_P0,
                "x0": DEFAULT_X0,
                "V_D": v_d,
                "K_t_lo": INTERIOR_K_T_LO,
                "K_t_hi": INTERIOR_K_T_HI,
                "K_radius": INTERIOR_K_RADIUS,
                "V_K": v_k,
                "continuum_tip_const_one": -6.0,
                "continuum_tip_witness_smooth": 0.0,
                "continuum_tip_nonzero_smooth": -4.0,
                "continuum_interior_eh": 12.0 * v_k,
                "continuum_interior_R": 12.0,
                "waist_2sphere_area": 4.0 * math.pi / 9.0,
            },
            "oracle_crosscheck": oracle_crosscheck,
            "fp64_parity_check": fp64_parity_check,
            "filter_equivalence_check": filter_equiv_check,
            "chain6_calibration": {
                "max_abs_z_layers": max_abs_z_layers,
                "max_abs_z_unsmeared": max_abs_z_unsmeared,
                "max_abs_z_smeared": max_abs_z_smeared,
                "rel_err_smeared_anchor": rel_err_smeared_anchor,
                "details": cal_details,
            },
            "nonfinite_count": nonfinite_count,
            "summaries": summaries,
        }
        result_doc["scaling_analysis"] = analyze_campaign_scaling(result_doc)
        assert_valid_gpu5_local_receipt(result_doc)

        if out_path is not None:
            out_path = Path(out_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            txt = json.dumps(result_doc, indent=2, sort_keys=True) + "\n"
            assert_zero_pii(txt, context="gpu5_local_result_export")
            out_path.write_text(txt, encoding="utf-8", newline="\n")
        return result_doc


# ---------------------------------------------------------------------------
# Post-Run Scaling Analysis (2D & 1D Power Laws + Trajectories)
# ---------------------------------------------------------------------------
def analyze_campaign_scaling(result_doc: dict[str, Any]) -> dict[str, Any]:
    """Fit power-law scatter exponents `(gamma, beta, alpha_c)` from completed GPU-5 summaries."""
    summaries = result_doc.get("summaries", {})
    if not isinstance(summaries, dict) or not summaries:
        raise ValueError("Missing 'summaries' in GPU-5 result document")

    obs_specs = [
        ("tip_op1", "tip_op1"),
        ("tip_op_w", "tip_op_w"),
        ("tip_op_nz", "tip_op_nz"),
        ("act_k_rest", "act_k_rest"),
        ("act_k_ieh", "act_k_ieh"),
        ("act_full_ieh", "act_full_ieh"),
        ("act_full_sbd", "act_full_sbd"),
    ]

    fits_2d: dict[str, Any] = {}
    unsmeared_fits_1d: dict[str, Any] = {}
    fixed_rhok_fits_1d: dict[str, Any] = {}
    alpha_trajectories: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for obs_name, field_key in obs_specs:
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
                # Fit asymptotic smeared regime where rho_k = eps * rho >= 1e3 and eps <= 0.2
                if eps * rho >= 1e3 and eps <= 0.2 and rho >= 1e4:
                    pts_2d.append((rho, eps, sd))
                if abs(eps * rho - 1e4) <= 1.5 and rho >= 1e4:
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
                            "sign_accuracy": match_st.get("sign_accuracy"),
                        }
                    )
            if rows:
                traj_map[ak] = rows
        alpha_trajectories[obs_name] = traj_map

    return {
        "schema": SCHEMA_GPU5_SCALING,
        "epistemic_label": GPU5_EPISTEMIC_BANNER,
        "kernel_authority": KERNEL_AUTHORITY,
        "power_law_2d_fits": fits_2d,
        "unsmeared_1d_fits": unsmeared_fits_1d,
        "fixed_rhok_1e4_1d_fits": fixed_rhok_fits_1d,
        "alpha_trajectories": alpha_trajectories,
    }


def run_n1e6_tip_companion(
    *,
    n_realizations: int = 64,
    seed: int = 20261230,
    out_path: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run high-M single-tip operator measurements at E[N] = 1,000,000 dots (`0.00 CU` local GPU)."""
    import numpy as np

    os.environ.setdefault("OMP_NUM_THREADS", "4")
    t_start = time.monotonic()
    v_d = desitter4_upright_volume()
    rho = 1e6 / v_d
    eps_list = level_epsilon_list(rho)
    ex = exact_expected_bd4_const_one_and_layers(rho, order=64)
    exact_rhok = {rk: exact_expected_bd4_const_one(rk, order=64) for rk in DEFAULT_FIXED_RHO_K_GRID}

    n_elems: list[int] = []
    layers: list[list[int]] = [[], [], [], []]
    tip_op1: dict[str, list[float]] = {f"{e:.8g}": [] for e in eps_list}
    tip_opw: dict[str, list[float]] = {f"{e:.8g}": [] for e in eps_list}
    tip_opnz: dict[str, list[float]] = {f"{e:.8g}": [] for e in eps_list}
    tip_sec = 0.0

    with LocalPtxGpuEngine() as eng:
        for r_i in range(n_realizations):
            r_seed = seed + 6 * 1_000_000 + r_i
            rng = np.random.default_rng(r_seed)
            t0_r = time.monotonic()
            t, x, y, z = _sample_desitter4_np(rho, rng)
            n = len(t)
            t_tip0 = time.monotonic()
            out_deg = eng.count_tip_outdeg(t, x, y, z, pure_fp64=False)
            tip_sec += time.monotonic() - t_tip0
            n_elems.append(n)
            for k_i in range(4):
                layers[k_i].append(int(np.sum(out_deg == k_i)))
            op1, opw, opnz = _eval_tip_ops_np(out_deg, t, x, rho, eps_list)
            for ek, val in op1.items():
                tip_op1[ek].append(val)
            for ek, val in opw.items():
                tip_opw[ek].append(val)
            for ek, val in opnz.items():
                tip_opnz[ek].append(val)
            if verbose and ((r_i + 1) % 8 == 0 or (r_i + 1) == n_realizations):
                print(
                    f"[GPU-5 N_1e6-tip] {r_i+1:3d}/{n_realizations} N={n:7d} "
                    f"dt={time.monotonic()-t0_r:.2f}s elapsed={time.monotonic()-t_start:.1f}s",
                    flush=True,
                )

        tip1_sum: dict[str, Any] = {}
        tipw_sum: dict[str, Any] = {}
        tipnz_sum: dict[str, Any] = {}
        cal_smeared: dict[str, Any] = {}
        for ek, vals in tip_op1.items():
            eps_v = float(ek)
            rhok = eps_v * rho
            ex_m: float | None = None
            if abs(eps_v - 1.0) < 1e-12:
                ex_m = float(ex["expected_bd4_const_one"])
            else:
                for rk_k, rk_v in exact_rhok.items():
                    if abs(rk_k - rhok) <= 1e-5 * max(1.0, rhok):
                        ex_m = float(rk_v)
                        break
            s1 = summarize_samples(vals, exact_mean=ex_m, continuum_limit=-6.0)
            tip1_sum[ek] = s1
            tipw_sum[ek] = summarize_samples(tip_opw[ek], continuum_limit=0.0)
            tipnz_sum[ek] = summarize_samples(tip_opnz[ek], continuum_limit=-4.0)
            if ex_m is not None and abs(eps_v - 1.0) > 1e-9:
                cal_smeared[f"rhok_{int(round(rhok))}"] = {
                    "eps": eps_v,
                    "mean": s1["sample_mean"],
                    "se": s1["mean_se"],
                    "sd": s1["sample_sd"],
                    "exact": ex_m,
                    "z": s1["z_score"],
                    "rel_err": abs(s1["sample_mean"] - ex_m) / abs(ex_m),
                    "sign_accuracy": s1.get("sign_accuracy"),
                }

        doc: dict[str, Any] = {
            "schema": "physproof-gpu5-desitter4d-n1e6-tip-companion/v1",
            "kernel_authority": KERNEL_AUTHORITY,
            "epistemic_label": GPU5_EPISTEMIC_BANNER,
            "epistemic_code": GPU5_EPISTEMIC_CODE,
            "cloud_cu_spent": 0.0,
            "protocol_path": GPU5_PROTOCOL_PATH,
            "protocol_commit": GPU5_PROTOCOL_COMMIT,
            "seed": int(seed),
            "n_realizations": int(n_realizations),
            "elapsed_seconds": round(time.monotonic() - t_start, 2),
            "tip_sec_per_real": round(tip_sec / max(1, n_realizations), 4),
            "device_info": eng.device_info,
            "rho": rho,
            "expected_n": ex["expected_n"],
            "n_elements_summary": summarize_samples(n_elems, exact_mean=ex["expected_n"]),
            "tip_layers": [
                summarize_samples(layers[k_i], exact_mean=ex["expected_layer_counts"][k_i])
                for k_i in range(4)
            ],
            "calibration_smeared": cal_smeared,
            "tip_op1": tip1_sum,
            "tip_op_w": tipw_sum,
            "tip_op_nz": tipnz_sum,
        }
        if out_path is not None:
            out_path = Path(out_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            txt = json.dumps(doc, indent=2, sort_keys=True) + "\n"
            assert_zero_pii(txt, context="gpu5_n1e6_tip_companion_export")
            out_path.write_text(txt, encoding="utf-8", newline="\n")
        return doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GPU-5: Local Bit-Parallel 4D de Sitter Single-Set Variance & Smearing (0.00 CU)"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate-exact", help="Print exact analytical CHAIN-6 calibration table")
    p_cal.add_argument("--order", type=int, default=64)

    p_run = sub.add_parser("run-local", help="Execute full 4D de Sitter variance sweep on local NVIDIA GPU (0.00 CU)")
    p_run.add_argument("--out", required=True, help="Output JSON receipt path")
    p_run.add_argument("--seed", type=int, default=20261230)
    p_run.add_argument("--max-wall-seconds", type=int, default=1600)

    p_tip = sub.add_parser("run-n1e6-tip", help="Run high-M single-tip operator companion at N=1,000,000 (0.00 CU)")
    p_tip.add_argument("--out", required=True, help="Output companion JSON path")
    p_tip.add_argument("--n-realizations", type=int, default=64)
    p_tip.add_argument("--seed", type=int, default=20261230)

    p_val = sub.add_parser("validate-receipt", help="Fail-closed validate a GPU-5 local receipt JSON")
    p_val.add_argument("--receipt", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "calibrate-exact":
        v_d = desitter4_upright_volume()
        rows = []
        for label, rho in (
            ("rho=1e3", 1e3),
            ("rho=1e4", 1e4),
            ("rho=1e5", 1e5),
            ("rho=1e6", 1e6),
            ("N=1e5", 1e5 / v_d),
            ("N=3e5", 3e5 / v_d),
            ("N=1e6", 1e6 / v_d),
        ):
            info = exact_expected_bd4_const_one_and_layers(rho, order=args.order)
            info["label"] = label
            rows.append(info)
        print(
            json.dumps(
                {
                    "epistemic_label": GPU5_EPISTEMIC_BANNER,
                    "kernel_authority": KERNEL_AUTHORITY,
                    "V_D": v_d,
                    "V_K": desitter4_interior_cylinder_volume(),
                    "rows": rows,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if args.cmd == "run-local":
        res = run_local_gpu_campaign(
            seed=args.seed,
            out_path=Path(args.out),
            max_wall_seconds=args.max_wall_seconds,
            verbose=True,
        )
        print(
            json.dumps(
                {
                    "epistemic_label": res["epistemic_label"],
                    "cloud_cu_spent": res["cloud_cu_spent"],
                    "elapsed_seconds": res["elapsed_seconds"],
                    "levels_completed": list(res["summaries"].keys()),
                    "power_law_2d_fits": res["scaling_analysis"]["power_law_2d_fits"],
                    "unsmeared_1d_fits": res["scaling_analysis"]["unsmeared_1d_fits"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if args.cmd == "run-n1e6-tip":
        doc = run_n1e6_tip_companion(
            n_realizations=args.n_realizations,
            seed=args.seed,
            out_path=Path(args.out),
            verbose=True,
        )
        print(
            json.dumps(
                {
                    "epistemic_label": doc["epistemic_label"],
                    "cloud_cu_spent": doc["cloud_cu_spent"],
                    "n_realizations": doc["n_realizations"],
                    "elapsed_seconds": doc["elapsed_seconds"],
                    "calibration_smeared": doc["calibration_smeared"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if args.cmd == "validate-receipt":
        doc = json.loads(Path(args.receipt).read_text(encoding="utf-8"))
        assert_valid_gpu5_local_receipt(doc)
        print("GPU5_LOCAL_RECEIPT_VALID (computed, not proved)")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
