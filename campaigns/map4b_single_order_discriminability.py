#!/usr/bin/env python3
"""MAP-4b: Single-Order Curvature Discriminability in Equal-Volume 4D Causal Diamonds.

Answers: How many sprinkled dots N does it take to distinguish a slightly curved 4D
flat-slice de Sitter causal diamond D_dS(H*tau) from a 4D flat Minkowski causal diamond
D_flat of identical 4-volume V from a single finite causal order with 95% certainty?

Pure Python >= 3.10 standard library at module top level (`pyproject.toml` `dependencies = []`,
`KERNEL_AUTHORITY == 0`, `cloud_cu_spent == 0.0`, zero PII / zero local paths / zero hostnames).
Runs tiled FP32-screen + exact IEEE-754 FP64 tie-break degree counting and bit-parallel
64-bit (`and.b64` + `popc.b64`) link / 1-interval counting directly on a local NVIDIA GPU
via the CUDA Driver API (`libcuda.so.1` PTX 8.0 JIT through `ctypes`, zero `nvcc`, zero `torch`),
cooperatively locked via `fcntl.flock` on `/tmp/physproof-r7-gpu.lock` with a `>= 8 GiB`
free-RAM guard, paired with a completely independent pure-Python CPU reference verifier.

Every numerical output is strictly labelled **"computed, not proved"** (`kernel_authority == 0`).
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Iterator, Sequence

from guards.pple_receipt import find_pii_or_local_paths

# ---------------------------------------------------------------------------
# Pre-Registered Constants & Fail-Closed Guard Thresholds
# ---------------------------------------------------------------------------
KERNEL_AUTHORITY: int = 0
SCHEMA_MAP4B_RESULT: str = "physproof-map4b-single-order-discriminability/v1"
SCHEMA_MAP4B_PILOT: str = "physproof-map4b-single-order-pilot/v1"

MAP4B_EPISTEMIC_BANNER: str = "computed, not proved"
MAP4B_EPISTEMIC_CODE: str = "computed_not_proved"
MAP4B_PLAN_PATH: str = "docs/research/2026-12-31_map4b_single_order_plan.md"
MAP4B_PLAN_COMMIT: str = "c8f297377922a6f5c2baf0d976c2a95a743766f7"
MAP4B_SEED_DOMAIN: str = "MAP4B-2026-12-31"

DEFAULT_GPU_LOCK_PATH: Path = Path("/tmp/physproof-r7-gpu.lock")
MIN_FREE_RAM_GIB: float = 8.0
MAX_PILOT_PROJECTED_WALL_S: float = 3600.0

PRIMARY_H_TAU: float = 0.50
DEFAULT_M_CAL: int = 200
DEFAULT_M_TEST: int = 500
DEFAULT_INTERVAL_M_CAL: int = 100
DEFAULT_INTERVAL_M_TEST: int = 200

MAX_VOLUME_MATCH_REL_ERR: float = 1e-12
MAX_ORACLE_FP64_REL_DIFF: float = 1e-12
MAX_NULL_ABS_DEV_FROM_HALF: float = 0.055
MIN_PLANTED_SIGNAL_ACC: float = 0.99
MIN_PLANTED_SIGNAL_WILSON_LB: float = 0.98
TARGET_ACCURACY: float = 0.95
WILSON_Z95: float = 1.959963984540054

DEFAULT_CURVATURE_GRIDS: dict[float, tuple[int, ...]] = {
    0.25: (20, 40, 80, 160, 320, 640, 1280, 2560, 5120, 10240, 20480, 40960, 65536, 131072),
    0.50: (
        20,
        40,
        80,
        160,
        320,
        640,
        1280,
        2560,
        5120,
        10240,
        20480,
        32768,
        40960,
        49152,
        65536,
        98304,
        131072,
    ),
    0.75: (20, 40, 80, 160, 320, 640, 1280, 2560, 5120, 8192, 10240, 16384, 24576, 32768),
    1.00: (20, 40, 80, 160, 320, 640, 1280, 2560, 3840, 5120, 8192, 12288),
    1.50: (20, 40, 80, 160, 320, 640, 960, 1280, 2560, 4096),
    2.00: (20, 40, 80, 160, 240, 320, 480, 640, 1280),
}
DEFAULT_NULL_NS: tuple[int, ...] = (80, 640, 5120, 40960)
DEFAULT_PLANTED_CHECKS: tuple[tuple[float, int], ...] = ((1.50, 2560), (2.00, 1280))
DEFAULT_INTERVAL_DIAG_HTAUS: tuple[float, ...] = (0.50, 1.00, 1.50)
DEFAULT_INTERVAL_DIAG_NS: tuple[int, ...] = (40, 160, 640, 2560)
DEFAULT_LAB4_SAMPLE_HTAUS: tuple[float, ...] = (0.50, 1.00, 1.50, 2.00)
DEFAULT_LAB4_SAMPLE_NS: tuple[int, ...] = (40, 80, 160)


class Map4bValidationError(ValueError):
    """Fail-closed validation error for MAP-4b protocol, parity, control, or receipt guards."""


# ---------------------------------------------------------------------------
# System Safety Helpers: Free-RAM Guard & Cooperative GPU Lock
# ---------------------------------------------------------------------------
def get_available_ram_gib() -> float:
    """Read Linux `/proc/meminfo` `MemAvailable` in GiB (pure stdlib)."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return float("inf")
    for line in meminfo.read_text(encoding="ascii", errors="ignore").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                return float(parts[1]) / (1024.0 * 1024.0)
    return 0.0


def assert_sufficient_free_ram(min_gib: float = MIN_FREE_RAM_GIB) -> float:
    """Fail closed if host available RAM is below `min_gib`."""
    avail = get_available_ram_gib()
    if avail < min_gib:
        raise Map4bValidationError(
            f"Insufficient available host RAM: {avail:.2f} GiB < required {min_gib:.2f} GiB"
        )
    return avail


@contextmanager
def _gpu_lock(lock_path: Path | None) -> Iterator[None]:
    """Cooperatively serialize RTX 5090 access via `fcntl.flock`."""
    fd = None
    if lock_path is not None:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = lock_path.open("a+")
        fcntl.flock(fd.fileno(), fcntl.LOCK_EX)
    try:
        yield
    finally:
        if fd is not None:
            fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
            fd.close()


# ---------------------------------------------------------------------------
# Pure-Stdlib Analytical 4D Geometry, Volume Matching & Continuum Integrals
# ---------------------------------------------------------------------------
def desitter4_volume_from_sigma(sigma: float, H: float = 1.0) -> float:
    """Exact 4D flat-slice de Sitter causal diamond volume from invariant `sigma`."""
    if H <= 0.0:
        raise ValueError(f"Hubble parameter H must be positive, got {H}")
    if sigma <= 0.0:
        return 0.0
    if sigma < 1e-5:
        s = sigma
        val = s * s * (0.5 - s * ((2.0 / 3.0) - s * (0.75 - s * (0.8 - s * (5.0 / 6.0 - s * (6.0 / 7.0))))))
    else:
        val = math.log1p(sigma) - sigma / (1.0 + sigma)
    return (4.0 * math.pi / (3.0 * (H ** 4))) * val


def desitter4_upright_volume(h_tau: float, H: float = 1.0) -> float:
    """Exact 4-volume of upright 4D de Sitter causal diamond with dimensionless curvature `H * tau`."""
    if h_tau < 0.0:
        raise ValueError(f"Dimensionless curvature h_tau must be >= 0, got {h_tau}")
    if h_tau == 0.0:
        return 0.0
    sigma = math.sinh(0.5 * h_tau) ** 2
    return desitter4_volume_from_sigma(sigma, H=H)


def flat4_diamond_volume(length_flat: float) -> float:
    """Exact 4-volume of 4D flat Minkowski causal diamond of proper-time height `length_flat`."""
    if length_flat < 0.0:
        raise ValueError(f"length_flat must be >= 0, got {length_flat}")
    return (math.pi / 24.0) * (length_flat ** 4)


def matched_flat_diamond_length(h_tau: float, H: float = 1.0) -> float:
    """Exact flat Minkowski diamond height `L_flat` matching `V_flat(L_flat) == V_dS(h_tau, H)`."""
    if h_tau <= 0.0:
        return 1.0
    v_ds = desitter4_upright_volume(h_tau, H=H)
    return (24.0 * v_ds / math.pi) ** 0.25


_GL_CACHE: dict[int, tuple[tuple[float, ...], tuple[float, ...]]] = {}


def gauss_legendre_nodes_weights(n: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compute n-point Gauss-Legendre nodes and weights on [-1, 1] in pure stdlib FP64."""
    if n in _GL_CACHE:
        return _GL_CACHE[n]
    xs = [0.0] * n
    ws = [0.0] * n
    m = (n + 1) // 2
    for i in range(m):
        z = math.cos(math.pi * (i + 0.75) / (n + 0.5))
        for _ in range(40):
            p1, p2 = 1.0, 0.0
            for j in range(1, n + 1):
                p3, p2 = p2, p1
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


def f2_myrheim_meyer(dim: float) -> float:
    """Exact flat d-dimensional causal diamond ordering fraction `Gamma(d+1) Gamma(d/2) / (2 Gamma(3d/2))`."""
    if dim <= 0.0:
        raise ValueError(f"Dimension must be positive, got {dim}")
    return math.gamma(dim + 1.0) * math.gamma(0.5 * dim) / (2.0 * math.gamma(1.5 * dim))


def invert_myrheim_meyer_dim(f2: float) -> float:
    """Invert Myrheim-Meyer `f2(d)` for `d in [1, 20]` via bisection in pure stdlib."""
    if not math.isfinite(f2) or f2 <= 0.0:
        return 20.0
    if f2 >= 1.0:
        return 1.0
    lo, hi = 1.0, 20.0
    for _ in range(72):
        mid = 0.5 * (lo + hi)
        if f2_myrheim_meyer(mid) > f2:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def normal_ppf(p: float) -> float:
    """Exact pure-stdlib inverse standard normal CDF (Acklam rational approx + Halley polish)."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must lie strictly in (0, 1), got {p}")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    # Two Halley steps to full IEEE-754 FP64 precision
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(2):
        err = normal_cdf(x) - p
        pdf = inv_sqrt2pi * math.exp(-0.5 * x * x)
        if pdf <= 0.0:
            break
        u = err / pdf
        x -= u / (1.0 + 0.5 * x * u)
    return x


def wilson_ci95(k: int, n: int, z: float = WILSON_Z95) -> tuple[float, float]:
    """Exact two-sided Wilson score 95% confidence interval for binomial proportion `k / n`."""
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts k={k}, n={n}")
    p = k / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def exact_continuum_diamond_invariants(h_tau: float, *, n_gl: int = 64) -> dict[str, Any]:
    """Exact 2D Gauss-Legendre volume, `p2`, `p3`, `zeta1`, `d_MM`, and analytical `N_95`."""
    if h_tau < 0.0:
        raise ValueError(f"h_tau must be >= 0, got {h_tau}")
    if h_tau == 0.0:
        v_d = flat4_diamond_volume(1.0)
        return {
            "h_tau": 0.0,
            "v_ds": v_d,
            "l_flat": 1.0,
            "v_flat": v_d,
            "vol_quad_rel_err": 0.0,
            "vol_match_rel_err": 0.0,
            "p2": 0.1,
            "p3": 1.0 / 350.0,
            "zeta1": 0.01,
            "zeta2": 0.09,
            "d_mm": 4.0,
            "n95_pred_f2": None,
        }

    eta_q = -1.0
    eta_p = -math.exp(h_tau)
    span = eta_q - eta_p
    v_ds = desitter4_upright_volume(h_tau, H=1.0)
    l_flat = matched_flat_diamond_length(h_tau, H=1.0)
    v_flat = flat4_diamond_volume(l_flat)

    gx, gw = gauss_legendre_nodes_weights(n_gl)
    int_1 = 0.0
    int_vp = 0.0
    int_vpvm = 0.0
    int_g2 = 0.0
    int_s14 = 0.0
    for vx, vw in zip(gx, gw):
        v = 0.5 * span * (vx + 1.0)
        wv = 0.5 * span * vw
        for ux, uw in zip(gx, gw):
            u = 0.5 * v * (ux + 1.0)
            wu = 0.5 * v * uw
            eta = -1.0 - 0.5 * (u + v)
            dv = (0.5 * math.pi) * ((v - u) ** 2) / (eta ** 4) * wv * wu
            sig_p = (u * v) / (4.0 * eta * eta_q)
            sig_m = ((span - v) * (span - u)) / (4.0 * eta_p * eta)
            vp = desitter4_volume_from_sigma(sig_p, H=1.0)
            vm = desitter4_volume_from_sigma(sig_m, H=1.0)
            int_1 += dv
            int_vp += vp * dv
            int_vpvm += vp * vm * dv
            int_g2 += ((vp + vm) ** 2) * dv
            int_s14 += ((vp / v_ds) ** 0.25 + (vm / v_ds) ** 0.25) * dv

    vol_quad_rel_err = abs(int_1 - v_ds) / v_ds
    vol_match_rel_err = abs(v_flat - v_ds) / v_ds
    p2 = 2.0 * int_vp / (v_ds ** 2)
    p3 = 6.0 * int_vpvm / (v_ds ** 3)
    zeta1 = int_g2 / (v_ds ** 3) - p2 * p2
    zeta2 = p2 * (1.0 - p2)
    mean_s14 = int_s14 / v_ds

    # Exact finite-N U-statistic Gaussian prediction for N_95
    z95 = normal_ppf(TARGET_ACCURACY)
    dp2 = p2 - 0.1
    lo, hi = 2.0, 1e8
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        v0 = 4.0 * 0.01 / mid + 2.0 * (0.09 - 0.02) / (mid * (mid - 1.0))
        v1 = 4.0 * zeta1 / mid + 2.0 * (zeta2 - 2.0 * zeta1) / (mid * (mid - 1.0))
        if dp2 / (math.sqrt(v0) + math.sqrt(v1)) < z95:
            lo = mid
        else:
            hi = mid
    n95_pred = 0.5 * (lo + hi)

    return {
        "h_tau": float(h_tau),
        "v_ds": v_ds,
        "l_flat": l_flat,
        "v_flat": v_flat,
        "vol_quad_rel_err": vol_quad_rel_err,
        "vol_match_rel_err": vol_match_rel_err,
        "p2": p2,
        "dp2_vs_flat": dp2,
        "p3": p3,
        "zeta1": zeta1,
        "zeta2": zeta2,
        "d_mm": invert_myrheim_meyer_dim(p2),
        "mean_s14": mean_s14,
        "n95_pred_f2": n95_pred,
    }


def verify_volume_matching_table(h_taus: Sequence[float], *, n_gl: int = 64) -> dict[str, Any]:
    """Verify exact analytical and numerical 4-volume matching across all tested `H * tau`."""
    rows: list[dict[str, Any]] = []
    max_err = 0.0
    for ht in h_taus:
        inv = exact_continuum_diamond_invariants(ht, n_gl=n_gl)
        err = max(inv["vol_quad_rel_err"], inv["vol_match_rel_err"])
        max_err = max(max_err, err)
        rows.append(inv)
    return {
        "passed": bool(max_err <= MAX_VOLUME_MATCH_REL_ERR and len(rows) > 0),
        "n_gl": int(n_gl),
        "max_rel_err": float(max_err),
        "threshold": MAX_VOLUME_MATCH_REL_ERR,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Deterministic Zero-Overlap Seeds & Pure-Stdlib Samplers + Reference Verifier
# ---------------------------------------------------------------------------
def derive_sprinkling_seed(
    tag: str,
    h_tau: float,
    n_pts: int,
    split: str,
    cls: str,
    trial: int,
) -> int:
    """Cryptographically disjoint 64-bit deterministic seed per sprinkling."""
    payload = f"{MAP4B_SEED_DOMAIN}|{tag}|{h_tau:.6f}|{int(n_pts)}|{split}|{cls}|{int(trial)}"
    digest = hashlib.sha256(payload.encode("ascii")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def audit_seed_disjointness(cal_seeds: Sequence[int], test_seeds: Sequence[int]) -> dict[str, Any]:
    """Fail-closed check guaranteeing zero duplicates within or overlap between cal and test seeds."""
    cal_set = set(int(s) for s in cal_seeds)
    test_set = set(int(s) for s in test_seeds)
    cal_dups = len(cal_seeds) - len(cal_set)
    test_dups = len(test_seeds) - len(test_set)
    overlap = len(cal_set & test_set)
    return {
        "passed": bool(cal_dups == 0 and test_dups == 0 and overlap == 0 and len(cal_set) > 0 and len(test_set) > 0),
        "cal_count": len(cal_seeds),
        "test_count": len(test_seeds),
        "cal_duplicates": cal_dups,
        "test_duplicates": test_dups,
        "overlap_count": overlap,
    }


def desitter4_time_cdf_antideriv(eta: float, a: float) -> float:
    """Exact antiderivative `F_a(eta) = int (eta - a)^3 / eta^4 d(eta)` for `eta < 0`."""
    return math.log(-eta) + 3.0 * a / eta - 1.5 * (a * a) / (eta * eta) + (a * a * a) / (3.0 * eta * eta * eta)


def invert_desitter4_time_cdf(u: float, eta_p: float, eta_q: float = -1.0) -> float:
    """Invert exact marginal conformal-time CDF on `openInterval((eta_p, 0), (eta_q, 0))` to < 1e-15."""
    if not (0.0 <= u <= 1.0):
        raise ValueError(f"u must lie in [0, 1], got {u}")
    tm = 0.5 * (eta_p + eta_q)
    f_lo_p = desitter4_time_cdf_antideriv(eta_p, eta_p)
    f_lo_tm = desitter4_time_cdf_antideriv(tm, eta_p)
    f_hi_q = desitter4_time_cdf_antideriv(eta_q, eta_q)
    f_hi_tm = desitter4_time_cdf_antideriv(tm, eta_q)
    w_lo = f_lo_tm - f_lo_p
    w_hi = f_hi_tm - f_hi_q
    w_tot = w_lo + w_hi
    target_w = u * w_tot

    if target_w <= w_lo:
        lo, hi = eta_p, tm
        frac = max(0.0, min(1.0, target_w / max(w_lo, 1e-300)))
        t = eta_p + (tm - eta_p) * (frac ** 0.25)
        for _ in range(28):
            val = (desitter4_time_cdf_antideriv(t, eta_p) - f_lo_p) - target_w
            if abs(val) <= 1e-15 * w_tot:
                break
            if val < 0.0:
                lo = t
            else:
                hi = t
            deriv = ((t - eta_p) ** 3) / (t ** 4)
            nxt = t - val / deriv if deriv > 1e-300 else 0.5 * (lo + hi)
            t = nxt if (lo < nxt < hi) else 0.5 * (lo + hi)
        return t

    rem = target_w - w_lo
    lo, hi = tm, eta_q
    frac = max(0.0, min(1.0, (w_hi - rem) / max(w_hi, 1e-300)))
    t = eta_q - (eta_q - tm) * (frac ** 0.25)
    for _ in range(28):
        val = (f_hi_tm - desitter4_time_cdf_antideriv(t, eta_q)) - rem
        if abs(val) <= 1e-15 * w_tot:
            break
        if val < 0.0:
            lo = t
        else:
            hi = t
        deriv = ((eta_q - t) ** 3) / (t ** 4)
        nxt = t - val / deriv if deriv > 1e-300 else 0.5 * (lo + hi)
        t = nxt if (lo < nxt < hi) else 0.5 * (lo + hi)
    return t


def sample_flat4_diamond_stdlib(
    n_pts: int,
    length_flat: float,
    seed: int,
) -> list[tuple[float, float, float, float]]:
    """Pure-stdlib exact i.i.d. uniform-4-volume sprinkling into 4D flat Minkowski diamond."""
    rng = random.Random(int(seed))
    half = 0.5 * length_flat
    pts: list[tuple[float, float, float, float]] = []
    for _ in range(int(n_pts)):
        u = rng.random()
        if u <= 0.5:
            t = half * ((2.0 * u) ** 0.25)
        else:
            t = length_flat - half * ((2.0 * (1.0 - u)) ** 0.25)
        r_max = min(t, length_flat - t)
        r = r_max * (rng.random() ** (1.0 / 3.0))
        cos_th = 2.0 * rng.random() - 1.0
        sin_th = math.sqrt(max(0.0, 1.0 - cos_th * cos_th))
        phi = 2.0 * math.pi * rng.random()
        pts.append((t, r * sin_th * math.cos(phi), r * sin_th * math.sin(phi), r * cos_th))
    pts.sort(key=lambda pt: pt[0])
    return pts


def sample_desitter4_diamond_stdlib(
    n_pts: int,
    h_tau: float,
    seed: int,
) -> list[tuple[float, float, float, float]]:
    """Pure-stdlib exact i.i.d. 4-volume sprinkling into 4D flat-slice de Sitter diamond."""
    if h_tau <= 0.0:
        return sample_flat4_diamond_stdlib(n_pts, 1.0, seed)
    rng = random.Random(int(seed))
    eta_p = -math.exp(h_tau)
    eta_q = -1.0
    pts: list[tuple[float, float, float, float]] = []
    for _ in range(int(n_pts)):
        t = invert_desitter4_time_cdf(rng.random(), eta_p=eta_p, eta_q=eta_q)
        r_max = min(t - eta_p, eta_q - t)
        r = r_max * (rng.random() ** (1.0 / 3.0))
        cos_th = 2.0 * rng.random() - 1.0
        sin_th = math.sqrt(max(0.0, 1.0 - cos_th * cos_th))
        phi = 2.0 * math.pi * rng.random()
        pts.append((t, r * sin_th * math.cos(phi), r * sin_th * math.sin(phi), r * cos_th))
    pts.sort(key=lambda pt: pt[0])
    return pts


def compute_order_statistics_from_degrees(
    out_degrees: Sequence[int],
    in_degrees: Sequence[int],
) -> dict[str, Any]:
    """Compute exact pure-order invariants `f2`, `f3`, `d_mm`, `s14` from vertex degrees."""
    n = len(out_degrees)
    if n != len(in_degrees):
        raise ValueError(f"Mismatched degree array lengths: {n} vs {len(in_degrees)}")
    if n < 3:
        raise ValueError(f"Need n >= 3 points for single-order invariants, got {n}")
    c2_out = sum(int(d) for d in out_degrees)
    c2_in = sum(int(d) for d in in_degrees)
    if c2_out != c2_in:
        raise Map4bValidationError(f"Directed degree conservation violated: sum(out)={c2_out} != sum(in)={c2_in}")
    c3 = sum(int(ind) * int(outd) for ind, outd in zip(in_degrees, out_degrees))
    f2 = (2.0 * c2_out) / float(n * (n - 1))
    f3 = (6.0 * c3) / float(n * (n - 1) * (n - 2))
    inv_nm1 = 1.0 / float(n - 1)
    s14 = math.fsum(
        ((int(outd) * inv_nm1) ** 0.25) + ((int(ind) * inv_nm1) ** 0.25)
        for ind, outd in zip(in_degrees, out_degrees)
    ) / float(n)
    return {
        "n_elements": n,
        "c2_pairs": c2_out,
        "c3_chains": c3,
        "f2": f2,
        "f3": f3,
        "d_mm": invert_myrheim_meyer_dim(f2),
        "s14": s14,
    }


def verify_single_order_cpu_reference(
    points: Sequence[tuple[float, float, float, float]],
    *,
    compute_intervals: bool = True,
    return_edges: bool = False,
) -> dict[str, Any]:
    """Independent pure-Python CPU causal-order reference verifier (zero shared GPU code)."""
    n = len(points)
    out_deg = [0] * n
    in_deg = [0] * n
    future_masks = [0] * n
    past_masks = [0] * n
    edges: list[list[int]] = []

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
                    out_deg[i] += 1
                    in_deg[j] += 1
                    fm |= 1 << j
                    past_masks[j] |= bit_i
                    if return_edges:
                        edges.append([i, j])
        future_masks[i] = fm

    stats = compute_order_statistics_from_degrees(out_deg, in_deg)
    out: dict[str, Any] = {
        **stats,
        "out_degrees": out_deg,
        "in_degrees": in_deg,
    }
    if compute_intervals:
        n_links = 0
        n_1int = 0
        c3_via_intervals = 0
        for i in range(n):
            rem = future_masks[i]
            while rem:
                lsb = rem & -rem
                j = lsb.bit_length() - 1
                rem ^= lsb
                cnt = (future_masks[i] & past_masks[j]).bit_count()
                c3_via_intervals += cnt
                if cnt == 0:
                    n_links += 1
                elif cnt == 1:
                    n_1int += 1
        if c3_via_intervals != stats["c3_chains"]:
            raise Map4bValidationError(
                f"Internal CPU reference C3 mismatch: {c3_via_intervals} != {stats['c3_chains']}"
            )
        denom = float(n * (n - 1))
        out["n_links"] = n_links
        out["n_1intervals"] = n_1int
        out["f_link"] = (2.0 * n_links) / denom
        out["f_1int"] = (2.0 * n_1int) / denom
    if return_edges:
        out["edges"] = edges
    return out


# ---------------------------------------------------------------------------
# Pure-Stdlib Classifier Calibration, Evaluation, AUC & N_95 Estimation
# ---------------------------------------------------------------------------
def mean_and_sd(values: Sequence[float]) -> tuple[float, float]:
    m = len(values)
    if m == 0:
        raise ValueError("Empty sequence in mean_and_sd")
    vals = [float(v) for v in values]
    if any(not math.isfinite(v) for v in vals):
        raise Map4bValidationError("Non-finite statistic value encountered")
    mu = math.fsum(vals) / float(m)
    if m == 1:
        return mu, 0.0
    s2 = math.fsum((v - mu) * (v - mu) for v in vals)
    return mu, math.sqrt(max(0.0, s2 / float(m - 1)))


def calibrate_threshold_one_sided(
    cal_neg: Sequence[float],
    cal_pos: Sequence[float],
) -> dict[str, float]:
    """Zero-leakage inverse-SD-weighted threshold strictly from calibration split."""
    mu0, sd0 = mean_and_sd(cal_neg)
    mu1, sd1 = mean_and_sd(cal_pos)
    denom = sd0 + sd1
    if denom > 0.0:
        thr = (sd1 * mu0 + sd0 * mu1) / denom
    else:
        thr = 0.5 * (mu0 + mu1)
    return {
        "cal_neg_mean": mu0,
        "cal_neg_sd": sd0,
        "cal_pos_mean": mu1,
        "cal_pos_sd": sd1,
        "threshold": thr,
    }


def roc_auc_mann_whitney(neg_vals: Sequence[float], pos_vals: Sequence[float]) -> float:
    """Exact tie-aware Mann-Whitney ROC-AUC (`P(pos > neg) + 0.5 P(pos == neg)`)."""
    n0 = len(neg_vals)
    n1 = len(pos_vals)
    if n0 == 0 or n1 == 0:
        return float("nan")
    tagged = [(float(v), 0) for v in neg_vals] + [(float(v), 1) for v in pos_vals]
    tagged.sort(key=lambda item: item[0])
    rank_sum_pos = 0.0
    i = 0
    total = n0 + n1
    while i < total:
        j = i + 1
        while j < total and tagged[j][0] == tagged[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        pos_in_tie = sum(1 for k in range(i, j) if tagged[k][1] == 1)
        rank_sum_pos += pos_in_tie * avg_rank
        i = j
    u_stat = rank_sum_pos - 0.5 * n1 * (n1 + 1)
    return u_stat / float(n0 * n1)


def evaluate_one_sided_classifier(
    cal_neg: Sequence[float],
    cal_pos: Sequence[float],
    test_neg: Sequence[float],
    test_pos: Sequence[float],
    *,
    higher_is_pos: bool = True,
    analytic_threshold: float | None = None,
) -> dict[str, Any]:
    """Calibrate strictly on `cal`, evaluate strictly on held-out `test`, return Wilson 95% CI."""
    cal = calibrate_threshold_one_sided(cal_neg, cal_pos)
    thr = cal["threshold"]
    if higher_is_pos:
        tn = sum(1 for v in test_neg if v <= thr)
        tp = sum(1 for v in test_pos if v > thr)
    else:
        tn = sum(1 for v in test_neg if v >= thr)
        tp = sum(1 for v in test_pos if v < thr)
    n_neg = len(test_neg)
    n_pos = len(test_pos)
    n_tot = n_neg + n_pos
    k_ok = tn + tp
    acc = k_ok / float(n_tot)
    ci_lo, ci_hi = wilson_ci95(k_ok, n_tot)
    mu0_t, sd0_t = mean_and_sd(test_neg)
    mu1_t, sd1_t = mean_and_sd(test_pos)
    auc = roc_auc_mann_whitney(test_neg, test_pos) if higher_is_pos else roc_auc_mann_whitney(test_pos, test_neg)

    out: dict[str, Any] = {
        "m_cal_per_class": len(cal_neg),
        "m_test_per_class": n_neg,
        "n_test_total": n_tot,
        "higher_is_pos": bool(higher_is_pos),
        "cal_threshold": thr,
        "cal_neg_mean": cal["cal_neg_mean"],
        "cal_neg_sd": cal["cal_neg_sd"],
        "cal_pos_mean": cal["cal_pos_mean"],
        "cal_pos_sd": cal["cal_pos_sd"],
        "test_neg_mean": mu0_t,
        "test_neg_sd": sd0_t,
        "test_pos_mean": mu1_t,
        "test_pos_sd": sd1_t,
        "test_tn": tn,
        "test_tp": tp,
        "test_correct": k_ok,
        "test_accuracy": acc,
        "test_specificity": tn / float(n_neg),
        "test_sensitivity": tp / float(n_pos),
        "wilson_ci95_low": ci_lo,
        "wilson_ci95_high": ci_hi,
        "roc_auc": auc,
    }
    if analytic_threshold is not None:
        if higher_is_pos:
            k_ana = sum(1 for v in test_neg if v <= analytic_threshold) + sum(
                1 for v in test_pos if v > analytic_threshold
            )
        else:
            k_ana = sum(1 for v in test_neg if v >= analytic_threshold) + sum(
                1 for v in test_pos if v < analytic_threshold
            )
        out["analytic_threshold"] = float(analytic_threshold)
        out["analytic_oracle_accuracy"] = k_ana / float(n_tot)
    return out


def _probit_crossing_n(
    points: Sequence[tuple[int, float]],
    target: float = TARGET_ACCURACY,
) -> float | None:
    """Interpolate crossing of `target` in `(ln N, Phi^{-1}(clip(acc)))`."""
    if len(points) < 2:
        return None
    z_t = normal_ppf(target)
    pts = sorted(points, key=lambda item: item[0])
    # Find the last transition from < target to >= target
    idx = None
    for i in range(len(pts) - 1):
        if pts[i][1] < target <= pts[i + 1][1]:
            idx = i
    if idx is None:
        return None
    n0, a0 = pts[idx]
    n1, a1 = pts[idx + 1]
    z0 = normal_ppf(min(max(a0, 0.5001), 0.9999))
    z1 = normal_ppf(min(max(a1, 0.5001), 0.9999))
    if z1 <= z0:
        return float(n1)
    frac = (z_t - z0) / (z1 - z0)
    return math.exp(math.log(n0) + frac * (math.log(n1) - math.log(n0)))


def summarize_n95_curve(
    cells: Sequence[dict[str, Any]],
    *,
    metric_key: str = "f2",
    target: float = TARGET_ACCURACY,
) -> dict[str, Any]:
    """Compute pre-registered `n95_grid_point`, `n95_wilson_lb`, and probit `n95_interp` with CI."""
    ordered = sorted(cells, key=lambda c: int(c["n_dots"]))
    n_grid: int | None = None
    n_wilson: int | None = None
    n_list = [int(c["n_dots"]) for c in ordered]
    accs = [float(c["metrics"][metric_key]["test_accuracy"]) for c in ordered]
    lbs = [float(c["metrics"][metric_key]["wilson_ci95_low"]) for c in ordered]
    ubs = [float(c["metrics"][metric_key]["wilson_ci95_high"]) for c in ordered]

    for i, n_val in enumerate(n_list):
        if n_grid is None and all(a >= target for a in accs[i:]):
            n_grid = n_val
        if n_wilson is None and all(lb >= target for lb in lbs[i:]):
            n_wilson = n_val

    n_interp = _probit_crossing_n(list(zip(n_list, accs)), target=target)
    n_lo = _probit_crossing_n(list(zip(n_list, ubs)), target=target)
    n_hi = _probit_crossing_n(list(zip(n_list, lbs)), target=target)

    return {
        "metric": metric_key,
        "target_accuracy": target,
        "n95_grid_point": n_grid,
        "n95_wilson_lb": n_wilson,
        "n95_interp": n_interp,
        "n95_ci95_low": n_lo,
        "n95_ci95_high": n_hi,
        "max_tested_n": n_list[-1] if n_list else None,
        "max_tested_accuracy": accs[-1] if accs else None,
        "max_tested_wilson_lb": lbs[-1] if lbs else None,
    }


def fit_power_law_1d(points: Sequence[tuple[float, float]]) -> dict[str, Any]:
    """Fit `ln(y) = a + slope * ln(x)` via exact 1D OLS in pure stdlib."""
    rows = [(math.log(x), math.log(y)) for x, y in points if x > 0.0 and y > 0.0]
    n = len(rows)
    if n < 2:
        raise ValueError(f"Need >= 2 positive points for 1D power-law fit, got {n}")
    mx = math.fsum(r[0] for r in rows) / n
    my = math.fsum(r[1] for r in rows) / n
    sxx = math.fsum((x - mx) ** 2 for x, _ in rows)
    sxy = math.fsum((x - mx) * (y - my) for x, y in rows)
    syy = math.fsum((y - my) ** 2 for _, y in rows)
    if sxx <= 1e-18:
        raise ValueError("Degenerate x values in fit_power_law_1d")
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_res = math.fsum((y - (intercept + slope * x)) ** 2 for x, y in rows)
    r2 = 1.0 - ss_res / syy if syy > 0.0 else 1.0
    se_slope = math.sqrt(max(0.0, (ss_res / max(1, n - 2)) / sxx)) if n > 2 else 0.0
    return {
        "n_points": n,
        "prefactor_A": math.exp(intercept),
        "slope": slope,
        "se_slope": se_slope,
        "r2": r2,
        "epistemic_label": MAP4B_EPISTEMIC_BANNER,
    }


# ---------------------------------------------------------------------------
# Fail-Closed Receipt Validator (Guarded by Unit Tests + GuardMutants)
# ---------------------------------------------------------------------------
def validate_map4b_receipt(doc: dict[str, Any]) -> list[str]:
    """Fail-closed validation of a MAP-4b single-order curvature discriminability receipt."""
    errs: list[str] = []

    if doc.get("schema") != SCHEMA_MAP4B_RESULT:
        errs.append(f"invalid_schema:{doc.get('schema')!r}")
    if doc.get("kernel_authority") != 0:
        errs.append(f"nonzero_kernel_authority:{doc.get('kernel_authority')!r}")
    if doc.get("epistemic_label") != MAP4B_EPISTEMIC_BANNER:
        errs.append(f"invalid_epistemic_label:{doc.get('epistemic_label')!r}")
    if doc.get("epistemic_code") != MAP4B_EPISTEMIC_CODE:
        errs.append(f"invalid_epistemic_code:{doc.get('epistemic_code')!r}")
    if float(doc.get("cloud_cu_spent", -1.0)) != 0.0:
        errs.append(f"nonzero_cloud_cu:{doc.get('cloud_cu_spent')!r}")
    if not str(doc.get("plan_commit", "")).strip():
        errs.append("missing_plan_commit")

    # Gate 1: Exact 4-volume matching
    vol_chk = doc.get("volume_matching_check", {})
    if not isinstance(vol_chk, dict) or vol_chk.get("passed") is not True:
        errs.append("volume_matching_check_failed")
    elif float(vol_chk.get("max_rel_err", 1.0)) > MAX_VOLUME_MATCH_REL_ERR:
        errs.append(f"volume_matching_rel_err_exceeded:{vol_chk.get('max_rel_err')!r}")

    # Gate 2: Independent pure-Python CPU reference oracle parity
    oracle = doc.get("oracle_crosscheck", {})
    if not isinstance(oracle, dict) or oracle.get("passed") is not True:
        errs.append("oracle_crosscheck_failed")
    else:
        if int(oracle.get("max_int_diff", -1)) != 0:
            errs.append(f"oracle_int_diff_nonzero:{oracle.get('max_int_diff')!r}")
        if float(oracle.get("max_rel_fp64_diff", 1.0)) > MAX_ORACLE_FP64_REL_DIFF:
            errs.append(f"oracle_fp64_diff_exceeded:{oracle.get('max_rel_fp64_diff')!r}")

    # Gate 3: Pure IEEE-754 FP64 GPU parity
    fp64_chk = doc.get("fp64_parity_check", {})
    if not isinstance(fp64_chk, dict) or fp64_chk.get("passed") is not True:
        errs.append("fp64_parity_check_failed")
    elif int(fp64_chk.get("max_int_diff", -1)) != 0:
        errs.append(f"fp64_parity_int_diff_nonzero:{fp64_chk.get('max_int_diff')!r}")

    # Gate 4: Calibration vs held-out test seed disjointness (zero data leakage)
    seed_audit = doc.get("seed_audit", {})
    if not isinstance(seed_audit, dict) or seed_audit.get("passed") is not True:
        errs.append("seed_audit_failed")
    elif (
        int(seed_audit.get("overlap_count", -1)) != 0
        or int(seed_audit.get("cal_duplicates", -1)) != 0
        or int(seed_audit.get("test_duplicates", -1)) != 0
    ):
        errs.append("seed_overlap_or_duplicates_detected")

    # Gate 5: Flat-vs-flat null control must remain consistent with 50% chance
    null_ctrl = doc.get("null_control", {})
    if not isinstance(null_ctrl, dict) or null_ctrl.get("passed") is not True:
        errs.append("null_control_failed")
    else:
        null_cells = null_ctrl.get("cells", [])
        if not isinstance(null_cells, list) or len(null_cells) == 0:
            errs.append("null_control_empty")
        else:
            for cell in null_cells:
                acc = float(cell.get("metrics", {}).get("f2", {}).get("test_accuracy", -1.0))
                if not math.isfinite(acc) or abs(acc - 0.5) > MAX_NULL_ABS_DEV_FROM_HALF:
                    errs.append(f"null_control_accuracy_out_of_band:N={cell.get('n_dots')},acc={acc:.4f}")

    # Gate 6: Strongly curved planted-signal controls must separate cleanly
    planted = doc.get("planted_signal_control", {})
    if not isinstance(planted, dict) or planted.get("passed") is not True:
        errs.append("planted_signal_control_failed")
    else:
        p_checks = planted.get("checks", [])
        if not isinstance(p_checks, list) or len(p_checks) == 0:
            errs.append("planted_signal_control_empty")
        else:
            for chk in p_checks:
                acc = float(chk.get("test_accuracy", -1.0))
                wlb = float(chk.get("wilson_ci95_low", -1.0))
                if acc < MIN_PLANTED_SIGNAL_ACC or wlb < MIN_PLANTED_SIGNAL_WILSON_LB:
                    errs.append(
                        f"planted_signal_too_weak:ht={chk.get('h_tau')},N={chk.get('n_dots')},acc={acc:.4f},lb={wlb:.4f}"
                    )

    # Gate 7: Every claimed N_95 threshold MUST be backed by actual cells and Wilson 95% CI LB >= 0.95
    curves = doc.get("curvatures", {})
    if not isinstance(curves, dict) or len(curves) == 0:
        errs.append("missing_curvatures")
    else:
        for h_key, cdata in curves.items():
            cells = cdata.get("cells", [])
            by_n = {int(c["n_dots"]): c for c in cells if isinstance(c, dict) and "n_dots" in c}
            f2_sum = cdata.get("n95_summary", {}).get("f2", {})
            n_wlb = f2_sum.get("n95_wilson_lb")
            if n_wlb is not None:
                nw = int(n_wlb)
                if nw not in by_n:
                    errs.append(f"n95_wilson_lb_cell_missing:{h_key}:N={nw}")
                else:
                    for n_cur, cell in by_n.items():
                        if n_cur >= nw:
                            wlb = float(cell.get("metrics", {}).get("f2", {}).get("wilson_ci95_low", -1.0))
                            if not math.isfinite(wlb) or wlb < TARGET_ACCURACY:
                                errs.append(
                                    f"n95_wilson_lb_unverified:{h_key}:N={n_cur},lb={wlb:.4f}<{TARGET_ACCURACY}"
                                )
            n_gp = f2_sum.get("n95_grid_point")
            if n_gp is not None:
                ng = int(n_gp)
                if ng not in by_n:
                    errs.append(f"n95_grid_point_cell_missing:{h_key}:N={ng}")
                else:
                    for n_cur, cell in by_n.items():
                        if n_cur >= ng:
                            acc = float(cell.get("metrics", {}).get("f2", {}).get("test_accuracy", -1.0))
                            if not math.isfinite(acc) or acc < TARGET_ACCURACY:
                                errs.append(
                                    f"n95_grid_point_unverified:{h_key}:N={n_cur},acc={acc:.4f}<{TARGET_ACCURACY}"
                                )

    if int(doc.get("nonfinite_count", 1)) != 0:
        errs.append(f"nonfinite_values_detected:{doc.get('nonfinite_count')!r}")

    serialized = json.dumps(doc, sort_keys=True, ensure_ascii=True)
    pii = find_pii_or_local_paths(serialized)
    if pii:
        errs.append(f"receipt_pii_detected:{pii[0]}")
    return errs


def assert_valid_map4b_receipt(doc: dict[str, Any]) -> None:
    errs = validate_map4b_receipt(doc)
    if errs:
        raise Map4bValidationError(f"MAP-4b receipt validation failed: {'; '.join(errs)}")


# ---------------------------------------------------------------------------
# Pure-PTX 8.0 Local RTX 5090 Engine (Zero `nvcc`, Zero `torch`)
# ---------------------------------------------------------------------------
PTX_MAP4B_SOURCE: str = r"""
.version 8.0
.target sm_80
.address_size 64

// Kernel 1: Pure IEEE-754 FP64 full out-degree & in-degree counter (GPU parity reference).
// Uses non-fused mul.rn.f64 + add.rn.f64 for literal bit-for-bit IEEE-754 identity with Python.
.visible .entry count_deg_pure_f64(
    .param .u64 p_t64, .param .u64 p_x64, .param .u64 p_y64, .param .u64 p_z64,
    .param .u32 p_N, .param .u64 p_outdeg, .param .u64 p_indeg
)
{
    .shared .align 8 .f64 st[256];
    .shared .align 8 .f64 sx[256];
    .shared .align 8 .f64 sy[256];
    .shared .align 8 .f64 sz[256];

    .reg .pred %p<6>;
    .reg .u32 %r<14>;
    .reg .u64 %rd<20>;
    .reg .f64 %fd<18>;

    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    shl.b32 %r3, %r2, 8;
    add.u32 %r4, %r3, %r1;      // i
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
    mov.u32 %r6, 0;             // outdeg
    mov.u32 %r12, 0;            // indeg
    mov.u32 %r7, 0;             // t_base = 0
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
    mov.u32 %r10, 0;

INNER_LOOP:
    setp.ge.u32 %p4, %r10, %r9;
    @%p4 bra AFTER_INNER;
    mul.wide.u32 %rd7, %r10, 8;
    add.u64 %rd8, %rd12, %rd7; ld.shared.f64 %fd5, [%rd8];
    sub.rn.f64 %fd9, %fd5, %fd1;
    setp.eq.f64 %p5, %fd9, 0d0000000000000000;
    @%p5 bra NEXT_K;
    add.u64 %rd8, %rd13, %rd7; ld.shared.f64 %fd6, [%rd8];
    add.u64 %rd8, %rd14, %rd7; ld.shared.f64 %fd7, [%rd8];
    add.u64 %rd8, %rd15, %rd7; ld.shared.f64 %fd8, [%rd8];
    sub.rn.f64 %fd10, %fd6, %fd2;
    sub.rn.f64 %fd11, %fd7, %fd3;
    sub.rn.f64 %fd12, %fd8, %fd4;
    mul.rn.f64 %fd13, %fd9, %fd9;
    mul.rn.f64 %fd14, %fd10, %fd10;
    mul.rn.f64 %fd15, %fd11, %fd11;
    mul.rn.f64 %fd16, %fd12, %fd12;
    add.rn.f64 %fd14, %fd14, %fd15;
    add.rn.f64 %fd14, %fd14, %fd16;
    setp.gt.f64 %p5, %fd13, %fd14;
    @!%p5 bra NEXT_K;
    setp.gt.f64 %p5, %fd9, 0d0000000000000000;
    @%p5 add.u32 %r6, %r6, 1;
    @!%p5 add.u32 %r12, %r12, 1;
NEXT_K:
    add.u32 %r10, %r10, 1;
    bra INNER_LOOP;

AFTER_INNER:
    bar.sync 0;
    add.u32 %r7, %r7, 256;
    bra TILE_LOOP;

TILE_END:
    @!%p1 bra DONE;
    mul.wide.u32 %rd5, %r4, 4;
    ld.param.u64 %rd10, [p_outdeg];
    add.u64 %rd10, %rd10, %rd5;
    st.global.u32 [%rd10], %r6;
    ld.param.u64 %rd10, [p_indeg];
    add.u64 %rd10, %rd10, %rd5;
    st.global.u32 [%rd10], %r12;
DONE:
    ret;
}

// Kernel 2: Tiled FP32-screen + exact IEEE-754 FP64 tie-break out-degree & in-degree counter.
.visible .entry count_deg_fast_f64(
    .param .u64 p_t32, .param .u64 p_x32, .param .u64 p_y32, .param .u64 p_z32,
    .param .u64 p_t64, .param .u64 p_x64, .param .u64 p_y64, .param .u64 p_z64,
    .param .u32 p_N, .param .u64 p_outdeg, .param .u64 p_indeg
)
{
    .shared .align 4 .f32 st32[256];
    .shared .align 4 .f32 sx32[256];
    .shared .align 4 .f32 sy32[256];
    .shared .align 4 .f32 sz32[256];

    .reg .pred %p<7>;
    .reg .u32 %r<15>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<19>;
    .reg .f64 %fd<18>;

    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    shl.b32 %r3, %r2, 8;
    add.u32 %r4, %r3, %r1;      // i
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
    mov.f64 %fd1, 0d0000000000000000;
    mov.f64 %fd2, 0d0000000000000000;
    mov.f64 %fd3, 0d0000000000000000;
    mov.f64 %fd4, 0d0000000000000000;
    @!%p1 bra INIT_DONE;
    mul.wide.u32 %rd5, %r4, 4;
    add.u64 %rd6, %rd1, %rd5; ld.global.f32 %f1, [%rd6];
    add.u64 %rd6, %rd2, %rd5; ld.global.f32 %f2, [%rd6];
    add.u64 %rd6, %rd3, %rd5; ld.global.f32 %f3, [%rd6];
    add.u64 %rd6, %rd4, %rd5; ld.global.f32 %f4, [%rd6];
    mul.wide.u32 %rd8, %r4, 8;
    ld.param.u64 %rd10, [p_t64]; add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd1, [%rd6];
    ld.param.u64 %rd10, [p_x64]; add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd2, [%rd6];
    ld.param.u64 %rd10, [p_y64]; add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd3, [%rd6];
    ld.param.u64 %rd10, [p_z64]; add.u64 %rd6, %rd10, %rd8; ld.global.f64 %fd4, [%rd6];
INIT_DONE:
    mov.u32 %r6, 0;             // outdeg
    mov.u32 %r12, 0;            // indeg
    mov.u32 %r7, 0;             // t_base = 0
    mov.f32 %f16, 0f3851B717;   // 5.0e-5f
    mov.f32 %f17, 0f3727C5AC;   // 1.0e-5f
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
    mov.u32 %r10, 0;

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
    sub.f32 %f15, %f13, %f14;   // s2 = dt^2 - r^2
    add.f32 %f18, %f13, %f14;   // dt^2 + r^2 >= 0
    fma.rn.f32 %f18, %f16, %f18, %f17;
    setp.gt.f32 %p5, %f15, %f18;
    @%p5 bra FAST_CAUSAL;
    neg.f32 %f18, %f18;
    setp.lt.f32 %p5, %f15, %f18;
    @%p5 bra NEXT_K;

    // Exact IEEE-754 FP64 tie-break (non-fused mul.rn.f64 + add.rn.f64)
    add.u32 %r11, %r7, %r10;
    mul.wide.u32 %rd9, %r11, 8;
    ld.param.u64 %rd10, [p_t64]; add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd5, [%rd6];
    sub.rn.f64 %fd9, %fd5, %fd1;
    setp.eq.f64 %p6, %fd9, 0d0000000000000000;
    @%p6 bra NEXT_K;
    ld.param.u64 %rd10, [p_x64]; add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd6, [%rd6];
    ld.param.u64 %rd10, [p_y64]; add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd7, [%rd6];
    ld.param.u64 %rd10, [p_z64]; add.u64 %rd6, %rd10, %rd9; ld.global.f64 %fd8, [%rd6];
    sub.rn.f64 %fd10, %fd6, %fd2;
    sub.rn.f64 %fd11, %fd7, %fd3;
    sub.rn.f64 %fd12, %fd8, %fd4;
    mul.rn.f64 %fd13, %fd9, %fd9;
    mul.rn.f64 %fd14, %fd10, %fd10;
    mul.rn.f64 %fd15, %fd11, %fd11;
    mul.rn.f64 %fd16, %fd12, %fd12;
    add.rn.f64 %fd14, %fd14, %fd15;
    add.rn.f64 %fd14, %fd14, %fd16;
    setp.gt.f64 %p6, %fd13, %fd14;
    @!%p6 bra NEXT_K;
    setp.gt.f64 %p6, %fd9, 0d0000000000000000;
    @%p6 add.u32 %r6, %r6, 1;
    @!%p6 add.u32 %r12, %r12, 1;
    bra NEXT_K;

FAST_CAUSAL:
    setp.gt.f32 %p6, %f9, 0f00000000;
    @%p6 add.u32 %r6, %r6, 1;
    @!%p6 add.u32 %r12, %r12, 1;
NEXT_K:
    add.u32 %r10, %r10, 1;
    bra INNER_LOOP;

AFTER_INNER:
    bar.sync 0;
    add.u32 %r7, %r7, 256;
    bra TILE_LOOP;

TILE_END:
    @!%p1 bra DONE;
    mul.wide.u32 %rd5, %r4, 4;
    ld.param.u64 %rd10, [p_outdeg];
    add.u64 %rd10, %rd10, %rd5;
    st.global.u32 [%rd10], %r6;
    ld.param.u64 %rd10, [p_indeg];
    add.u64 %rd10, %rd10, %rd5;
    st.global.u32 [%rd10], %r12;
DONE:
    ret;
}

// Kernel 3: Pure IEEE-754 FP64 bit-packed future & past adjacency matrices (for N <= 4096 link/1-int diag).
// Grid: gridDim.x = N, gridDim.y = (W + 7) / 8, blockDim.x = 256 (8 warps, 1 u64 word/warp).
.visible .entry build_bitmats_pure_f64(
    .param .u64 p_t64, .param .u64 p_x64, .param .u64 p_y64, .param .u64 p_z64,
    .param .u32 p_N, .param .u32 p_W,
    .param .u64 p_future, .param .u64 p_past
)
{
    .reg .pred %p<7>;
    .reg .u32 %r<18>;
    .reg .u64 %rd<20>;
    .reg .f64 %fd<18>;

    mov.u32 %r1, %ctaid.x;      // i
    ld.param.u32 %r2, [p_N];
    setp.ge.u32 %p1, %r1, %r2;
    @%p1 bra DONE;

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;        // warp_id 0..7
    and.b32 %r5, %r3, 31;       // lane 0..31

    mov.u32 %r6, %ctaid.y;
    shl.b32 %r6, %r6, 3;
    add.u32 %r6, %r6, %r4;      // w
    ld.param.u32 %r7, [p_W];
    setp.ge.u32 %p1, %r6, %r7;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [p_t64];
    ld.param.u64 %rd2, [p_x64];
    ld.param.u64 %rd3, [p_y64];
    ld.param.u64 %rd4, [p_z64];

    mul.wide.u32 %rd5, %r1, 8;
    add.u64 %rd6, %rd1, %rd5; ld.global.f64 %fd1, [%rd6];
    add.u64 %rd6, %rd2, %rd5; ld.global.f64 %fd2, [%rd6];
    add.u64 %rd6, %rd3, %rd5; ld.global.f64 %fd3, [%rd6];
    add.u64 %rd6, %rd4, %rd5; ld.global.f64 %fd4, [%rd6];

    shl.b32 %r10, %r6, 6;       // k0 = w * 64

    // Low 32 bits: k = k0 + lane
    add.u32 %r11, %r10, %r5;
    setp.ne.u32 %p4, %r5, %r5;  // fut_lo = false
    setp.ne.u32 %p5, %r5, %r5;  // past_lo = false
    setp.lt.u32 %p2, %r11, %r2;
    @!%p2 bra LO_BALLOT;
    mul.wide.u32 %rd5, %r11, 8;
    add.u64 %rd6, %rd1, %rd5; ld.global.f64 %fd5, [%rd6];
    sub.rn.f64 %fd9, %fd5, %fd1;
    setp.eq.f64 %p3, %fd9, 0d0000000000000000;
    @%p3 bra LO_BALLOT;
    add.u64 %rd6, %rd2, %rd5; ld.global.f64 %fd6, [%rd6];
    add.u64 %rd6, %rd3, %rd5; ld.global.f64 %fd7, [%rd6];
    add.u64 %rd6, %rd4, %rd5; ld.global.f64 %fd8, [%rd6];
    sub.rn.f64 %fd10, %fd6, %fd2;
    sub.rn.f64 %fd11, %fd7, %fd3;
    sub.rn.f64 %fd12, %fd8, %fd4;
    mul.rn.f64 %fd13, %fd9, %fd9;
    mul.rn.f64 %fd14, %fd10, %fd10;
    mul.rn.f64 %fd15, %fd11, %fd11;
    mul.rn.f64 %fd16, %fd12, %fd12;
    add.rn.f64 %fd14, %fd14, %fd15;
    add.rn.f64 %fd14, %fd14, %fd16;
    setp.gt.f64 %p3, %fd13, %fd14;
    @!%p3 bra LO_BALLOT;
    setp.gt.f64 %p4, %fd9, 0d0000000000000000;
    setp.lt.f64 %p5, %fd9, 0d0000000000000000;

LO_BALLOT:
    vote.sync.ballot.b32 %r12, %p4, 0xffffffff;
    vote.sync.ballot.b32 %r14, %p5, 0xffffffff;

    // High 32 bits: k = k0 + 32 + lane
    add.u32 %r11, %r11, 32;
    setp.ne.u32 %p4, %r5, %r5;
    setp.ne.u32 %p5, %r5, %r5;
    setp.lt.u32 %p2, %r11, %r2;
    @!%p2 bra HI_BALLOT;
    mul.wide.u32 %rd5, %r11, 8;
    add.u64 %rd6, %rd1, %rd5; ld.global.f64 %fd5, [%rd6];
    sub.rn.f64 %fd9, %fd5, %fd1;
    setp.eq.f64 %p3, %fd9, 0d0000000000000000;
    @%p3 bra HI_BALLOT;
    add.u64 %rd6, %rd2, %rd5; ld.global.f64 %fd6, [%rd6];
    add.u64 %rd6, %rd3, %rd5; ld.global.f64 %fd7, [%rd6];
    add.u64 %rd6, %rd4, %rd5; ld.global.f64 %fd8, [%rd6];
    sub.rn.f64 %fd10, %fd6, %fd2;
    sub.rn.f64 %fd11, %fd7, %fd3;
    sub.rn.f64 %fd12, %fd8, %fd4;
    mul.rn.f64 %fd13, %fd9, %fd9;
    mul.rn.f64 %fd14, %fd10, %fd10;
    mul.rn.f64 %fd15, %fd11, %fd11;
    mul.rn.f64 %fd16, %fd12, %fd12;
    add.rn.f64 %fd14, %fd14, %fd15;
    add.rn.f64 %fd14, %fd14, %fd16;
    setp.gt.f64 %p3, %fd13, %fd14;
    @!%p3 bra HI_BALLOT;
    setp.gt.f64 %p4, %fd9, 0d0000000000000000;
    setp.lt.f64 %p5, %fd9, 0d0000000000000000;

HI_BALLOT:
    vote.sync.ballot.b32 %r13, %p4, 0xffffffff;
    vote.sync.ballot.b32 %r15, %p5, 0xffffffff;

    setp.ne.u32 %p2, %r5, 0;
    @%p2 bra DONE;

    mul.wide.u32 %rd16, %r1, %r7;
    cvt.u64.u32 %rd17, %r6;
    add.u64 %rd16, %rd16, %rd17;
    shl.b64 %rd16, %rd16, 3;

    ld.param.u64 %rd15, [p_future];
    add.u64 %rd15, %rd15, %rd16;
    cvt.u64.u32 %rd18, %r12;
    cvt.u64.u32 %rd19, %r13;
    shl.b64 %rd19, %rd19, 32;
    or.b64 %rd18, %rd18, %rd19;
    st.global.u64 [%rd15], %rd18;

    ld.param.u64 %rd15, [p_past];
    add.u64 %rd15, %rd15, %rd16;
    cvt.u64.u32 %rd18, %r14;
    cvt.u64.u32 %rd19, %r15;
    shl.b64 %rd19, %rd19, 32;
    or.b64 %rd18, %rd18, %rd19;
    st.global.u64 [%rd15], %rd18;
DONE:
    ret;
}

// Kernel 4: Exact bit-parallel link (cnt == 0) & 1-interval (cnt == 1) counter with early exit (cnt > 1).
// Grid: gridDim.x = N, blockDim.x = 256 (8 warps).
.visible .entry count_links_1int_u64(
    .param .u64 p_future, .param .u64 p_past,
    .param .u32 p_N, .param .u32 p_W,
    .param .u64 p_counts
)
{
    .reg .pred %p<6>;
    .reg .u32 %r<24>;
    .reg .u64 %rd<18>;

    mov.u32 %r1, %ctaid.x;      // i
    ld.param.u32 %r2, [p_N];
    setp.ge.u32 %p1, %r1, %r2;
    @%p1 bra DONE;

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;        // warp_id 0..7
    and.b32 %r5, %r3, 31;       // lane 0..31
    ld.param.u32 %r6, [p_W];
    ld.param.u64 %rd1, [p_future];
    ld.param.u64 %rd2, [p_past];

    // f_row = future + i * W * 8
    mul.wide.u32 %rd3, %r1, %r6;
    shl.b64 %rd3, %rd3, 3;
    add.u64 %rd3, %rd1, %rd3;

    mov.u32 %r18, 0;            // local_n0 (only lane 0 accumulates)
    mov.u32 %r19, 0;            // local_n1
    add.u32 %r7, %r1, 1;        // i + 1
    add.u32 %r8, %r7, %r4;      // j = (i + 1) + warp_id

J_LOOP:
    setp.ge.u32 %p1, %r8, %r2;
    @%p1 bra FLUSH;

    // Bit-test causality: ((f_row[j >> 6] >> (j & 63)) & 1)
    shr.u32 %r9, %r8, 6;
    and.b32 %r10, %r8, 63;
    mul.wide.u32 %rd4, %r9, 8;
    add.u64 %rd5, %rd3, %rd4;
    ld.global.u64 %rd6, [%rd5];
    shr.u64 %rd6, %rd6, %r10;
    and.b64 %rd6, %rd6, 1;
    setp.eq.u64 %p2, %rd6, 0;
    @%p2 bra NEXT_J;

    // p_row = past + j * W * 8
    mul.wide.u32 %rd7, %r8, %r6;
    shl.b64 %rd7, %rd7, 3;
    add.u64 %rd7, %rd2, %rd7;

    shr.u32 %r11, %r7, 6;       // w_start = (i + 1) >> 6
    sub.u32 %r12, %r8, 1;
    shr.u32 %r12, %r12, 6;      // w_end = (j - 1) >> 6

    mov.u32 %r13, 0;            // total_cnt
    mov.u32 %r14, %r11;         // w_base
W_LOOP:
    setp.gt.u32 %p3, %r14, %r12;
    @%p3 bra W_DONE;
    add.u32 %r15, %r14, %r5;    // w = w_base + lane
    mov.u32 %r16, 0;
    setp.le.u32 %p4, %r15, %r12;
    @!%p4 bra W_REDUCE;
    mul.wide.u32 %rd8, %r15, 8;
    add.u64 %rd9, %rd3, %rd8; ld.global.u64 %rd10, [%rd9];
    add.u64 %rd9, %rd7, %rd8; ld.global.u64 %rd11, [%rd9];
    and.b64 %rd10, %rd10, %rd11;
    popc.b64 %r16, %rd10;
W_REDUCE:
    shfl.sync.down.b32 %r17, %r16, 16, 31, 0xffffffff; add.u32 %r16, %r16, %r17;
    shfl.sync.down.b32 %r17, %r16, 8,  31, 0xffffffff; add.u32 %r16, %r16, %r17;
    shfl.sync.down.b32 %r17, %r16, 4,  31, 0xffffffff; add.u32 %r16, %r16, %r17;
    shfl.sync.down.b32 %r17, %r16, 2,  31, 0xffffffff; add.u32 %r16, %r16, %r17;
    shfl.sync.down.b32 %r17, %r16, 1,  31, 0xffffffff; add.u32 %r16, %r16, %r17;
    shfl.sync.idx.b32 %r17, %r16, 0,   31, 0xffffffff;
    add.u32 %r13, %r13, %r17;
    setp.gt.u32 %p5, %r13, 1;
    @%p5 bra W_DONE;
    add.u32 %r14, %r14, 32;
    bra W_LOOP;

W_DONE:
    setp.ne.u32 %p4, %r5, 0;
    @%p4 bra NEXT_J;
    setp.eq.u32 %p5, %r13, 0;
    @%p5 add.u32 %r18, %r18, 1;
    setp.eq.u32 %p5, %r13, 1;
    @%p5 add.u32 %r19, %r19, 1;

NEXT_J:
    add.u32 %r8, %r8, 8;
    bra J_LOOP;

FLUSH:
    setp.ne.u32 %p4, %r5, 0;
    @%p4 bra DONE;
    ld.param.u64 %rd14, [p_counts];
    setp.eq.u32 %p5, %r18, 0;
    @%p5 bra FLUSH_N1;
    cvt.u64.u32 %rd15, %r18;
    atom.global.add.u64 %rd16, [%rd14], %rd15;
FLUSH_N1:
    setp.eq.u32 %p5, %r19, 0;
    @%p5 bra DONE;
    cvt.u64.u32 %rd15, %r19;
    add.u64 %rd14, %rd14, 8;
    atom.global.add.u64 %rd16, [%rd14], %rd15;
DONE:
    ret;
}
"""


class LocalMap4bPtxEngine:
    """Zero-dependency CUDA Driver API (`libcuda.so.1`) PTX 8.0 JIT engine with reusable buffers."""

    def __init__(self, device_index: int = 0) -> None:
        self._cu = ctypes.CDLL("libcuda.so.1")
        cu = self._cu
        cu.cuInit.argtypes = [ctypes.c_uint]
        cu.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        cu.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        cu.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        cu.cuDeviceTotalMem_v2.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int]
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
            ctypes.c_char_p(PTX_MAP4B_SOURCE.encode("ascii")),
            2,
            opts,
            opt_vals,
        )
        if rc != 0:
            log = err_buf.value.decode("utf-8", errors="replace")
            raise RuntimeError(f"PTX JIT compile failed (rc={rc}): {log}")

        self._fn_deg_pure = self._get_fn(b"count_deg_pure_f64")
        self._fn_deg_fast = self._get_fn(b"count_deg_fast_f64")
        self._fn_bitmats = self._get_fn(b"build_bitmats_pure_f64")
        self._fn_links = self._get_fn(b"count_links_1int_u64")
        self._deg_cap: int = 0
        self._deg_bufs: dict[str, ctypes.c_uint64] = {}
        self._bm_cap: int = 0
        self._bm_bufs: dict[str, ctypes.c_uint64] = {}

    @staticmethod
    def _chk(rc: int, label: str) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA Driver API error {rc} at {label}")

    def _get_fn(self, name: bytes) -> ctypes.c_void_p:
        fn = ctypes.c_void_p()
        self._chk(self._cu.cuModuleGetFunction(ctypes.byref(fn), self._mod, name), name.decode())
        return fn

    def _alloc(self, nbytes: int) -> ctypes.c_uint64:
        d = ctypes.c_uint64(0)
        self._chk(self._cu.cuMemAlloc_v2(ctypes.byref(d), max(8, int(nbytes))), "cuMemAlloc_v2")
        return d

    def _free_dict(self, mapping: dict[str, ctypes.c_uint64]) -> None:
        for p in mapping.values():
            if p.value:
                self._cu.cuMemFree_v2(p)
        mapping.clear()

    def close(self) -> None:
        if getattr(self, "_ctx", None):
            self._free_dict(self._deg_bufs)
            self._free_dict(self._bm_bufs)
            self._deg_cap = 0
            self._bm_cap = 0
            self._cu.cuCtxDestroy_v2(self._ctx)
            self._ctx = ctypes.c_void_p()

    def __enter__(self) -> LocalMap4bPtxEngine:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _ensure_deg_bufs(self, n: int) -> dict[str, ctypes.c_uint64]:
        if n <= self._deg_cap and self._deg_bufs:
            return self._deg_bufs
        self._free_dict(self._deg_bufs)
        cap = max(n, 256)
        self._deg_bufs = {
            "t64": self._alloc(cap * 8),
            "x64": self._alloc(cap * 8),
            "y64": self._alloc(cap * 8),
            "z64": self._alloc(cap * 8),
            "t32": self._alloc(cap * 4),
            "x32": self._alloc(cap * 4),
            "y32": self._alloc(cap * 4),
            "z32": self._alloc(cap * 4),
            "out": self._alloc(cap * 4),
            "ind": self._alloc(cap * 4),
        }
        self._deg_cap = cap
        return self._deg_bufs

    def _ensure_bm_bufs(self, n: int) -> dict[str, ctypes.c_uint64]:
        if n <= self._bm_cap and self._bm_bufs:
            return self._bm_bufs
        self._free_dict(self._bm_bufs)
        cap = max(n, 256)
        w = (cap + 63) // 64
        mat_bytes = cap * w * 8
        self._bm_bufs = {
            "future": self._alloc(mat_bytes),
            "past": self._alloc(mat_bytes),
            "counts": self._alloc(16),
        }
        self._bm_cap = cap
        return self._bm_bufs

    def count_degrees(
        self,
        t64: Any,
        x64: Any,
        y64: Any,
        z64: Any,
        *,
        pure_fp64: bool = False,
    ) -> tuple[Any, Any]:
        import numpy as np

        n = int(len(t64))
        outdeg = np.zeros(n, dtype=np.uint32)
        indeg = np.zeros(n, dtype=np.uint32)
        if n <= 1:
            return outdeg, indeg

        b = self._ensure_deg_bufs(n)
        nb64 = n * 8
        self._chk(self._cu.cuMemcpyHtoD_v2(b["t64"], t64.ctypes.data, nb64), "HtoD_t64")
        self._chk(self._cu.cuMemcpyHtoD_v2(b["x64"], x64.ctypes.data, nb64), "HtoD_x64")
        self._chk(self._cu.cuMemcpyHtoD_v2(b["y64"], y64.ctypes.data, nb64), "HtoD_y64")
        self._chk(self._cu.cuMemcpyHtoD_v2(b["z64"], z64.ctypes.data, nb64), "HtoD_z64")

        cN = ctypes.c_uint32(n)
        grid_x = (n + 255) // 256
        if pure_fp64:
            args = (b["t64"], b["x64"], b["y64"], b["z64"], cN, b["out"], b["ind"])
            params = (ctypes.c_void_p * len(args))(
                *[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args]
            )
            self._chk(
                self._cu.cuLaunchKernel(
                    self._fn_deg_pure, grid_x, 1, 1, 256, 1, 1, 0, None, params, None
                ),
                "launch_deg_pure",
            )
        else:
            t32 = np.ascontiguousarray(t64, dtype=np.float32)
            x32 = np.ascontiguousarray(x64, dtype=np.float32)
            y32 = np.ascontiguousarray(y64, dtype=np.float32)
            z32 = np.ascontiguousarray(z64, dtype=np.float32)
            nb32 = n * 4
            self._chk(self._cu.cuMemcpyHtoD_v2(b["t32"], t32.ctypes.data, nb32), "HtoD_t32")
            self._chk(self._cu.cuMemcpyHtoD_v2(b["x32"], x32.ctypes.data, nb32), "HtoD_x32")
            self._chk(self._cu.cuMemcpyHtoD_v2(b["y32"], y32.ctypes.data, nb32), "HtoD_y32")
            self._chk(self._cu.cuMemcpyHtoD_v2(b["z32"], z32.ctypes.data, nb32), "HtoD_z32")
            args = (
                b["t32"],
                b["x32"],
                b["y32"],
                b["z32"],
                b["t64"],
                b["x64"],
                b["y64"],
                b["z64"],
                cN,
                b["out"],
                b["ind"],
            )
            params = (ctypes.c_void_p * len(args))(
                *[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args]
            )
            self._chk(
                self._cu.cuLaunchKernel(
                    self._fn_deg_fast, grid_x, 1, 1, 256, 1, 1, 0, None, params, None
                ),
                "launch_deg_fast",
            )
        self._chk(self._cu.cuCtxSynchronize(), "sync_deg")
        self._chk(self._cu.cuMemcpyDtoH_v2(outdeg.ctypes.data, b["out"], n * 4), "DtoH_outdeg")
        self._chk(self._cu.cuMemcpyDtoH_v2(indeg.ctypes.data, b["ind"], n * 4), "DtoH_indeg")
        return outdeg, indeg

    def count_links_and_1intervals(
        self,
        t64: Any,
        x64: Any,
        y64: Any,
        z64: Any,
    ) -> tuple[int, int]:
        """Exact bit-parallel count of `(N_0 links, N_1 1-element intervals)` for `N <= 4096`."""
        import numpy as np

        n = int(len(t64))
        if n <= 1:
            return 0, 0
        b = self._ensure_deg_bufs(n)
        bm = self._ensure_bm_bufs(n)
        nb64 = n * 8
        self._chk(self._cu.cuMemcpyHtoD_v2(b["t64"], t64.ctypes.data, nb64), "HtoD_t64_bm")
        self._chk(self._cu.cuMemcpyHtoD_v2(b["x64"], x64.ctypes.data, nb64), "HtoD_x64_bm")
        self._chk(self._cu.cuMemcpyHtoD_v2(b["y64"], y64.ctypes.data, nb64), "HtoD_y64_bm")
        self._chk(self._cu.cuMemcpyHtoD_v2(b["z64"], z64.ctypes.data, nb64), "HtoD_z64_bm")
        self._chk(self._cu.cuMemsetD8_v2(bm["counts"], 0, 16), "zero_counts")

        w = (n + 63) // 64
        cN = ctypes.c_uint32(n)
        cW = ctypes.c_uint32(w)
        grid_w = (w + 7) // 8

        args1 = (b["t64"], b["x64"], b["y64"], b["z64"], cN, cW, bm["future"], bm["past"])
        params1 = (ctypes.c_void_p * len(args1))(
            *[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args1]
        )
        self._chk(
            self._cu.cuLaunchKernel(
                self._fn_bitmats, n, grid_w, 1, 256, 1, 1, 0, None, params1, None
            ),
            "launch_bitmats",
        )
        args2 = (bm["future"], bm["past"], cN, cW, bm["counts"])
        params2 = (ctypes.c_void_p * len(args2))(
            *[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args2]
        )
        self._chk(
            self._cu.cuLaunchKernel(
                self._fn_links, n, 1, 1, 256, 1, 1, 0, None, params2, None
            ),
            "launch_links",
        )
        self._chk(self._cu.cuCtxSynchronize(), "sync_links")
        cnts = np.zeros(2, dtype=np.uint64)
        self._chk(self._cu.cuMemcpyDtoH_v2(cnts.ctypes.data, bm["counts"], 16), "DtoH_counts")
        return int(cnts[0]), int(cnts[1])


# ---------------------------------------------------------------------------
# Fast Vectorized NumPy Samplers (Lazy-Imported Inside Local GPU Runner Only)
# ---------------------------------------------------------------------------
def _sample_flat4_np(
    n_pts: int,
    length_flat: float,
    seed: int,
    *,
    sort: bool = True,
) -> tuple[Any, Any, Any, Any]:
    import numpy as np

    rng = np.random.default_rng(int(seed))
    n = int(n_pts)
    half = 0.5 * length_flat
    u = rng.random(n, dtype=np.float64)
    t = np.where(
        u <= 0.5,
        half * np.power(2.0 * u, 0.25),
        length_flat - half * np.power(2.0 * (1.0 - u), 0.25),
    )
    r_max = np.minimum(t, length_flat - t)
    r = r_max * np.cbrt(rng.random(n, dtype=np.float64))
    cos_th = 2.0 * rng.random(n, dtype=np.float64) - 1.0
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
    phi = (2.0 * math.pi) * rng.random(n, dtype=np.float64)
    x = r * sin_th * np.cos(phi)
    y = r * sin_th * np.sin(phi)
    z = r * cos_th
    if sort:
        order = np.argsort(t, kind="mergesort")
        t, x, y, z = t[order], x[order], y[order], z[order]
    return (
        np.ascontiguousarray(t, dtype=np.float64),
        np.ascontiguousarray(x, dtype=np.float64),
        np.ascontiguousarray(y, dtype=np.float64),
        np.ascontiguousarray(z, dtype=np.float64),
    )


def _sample_desitter4_np(
    n_pts: int,
    h_tau: float,
    seed: int,
    *,
    sort: bool = True,
) -> tuple[Any, Any, Any, Any]:
    import numpy as np

    if h_tau <= 0.0:
        return _sample_flat4_np(n_pts, 1.0, seed, sort=sort)
    rng = np.random.default_rng(int(seed))
    n = int(n_pts)
    eta_p = -math.exp(h_tau)
    eta_q = -1.0
    tm = 0.5 * (eta_p + eta_q)
    f_lo_p = desitter4_time_cdf_antideriv(eta_p, eta_p)
    f_lo_tm = desitter4_time_cdf_antideriv(tm, eta_p)
    f_hi_q = desitter4_time_cdf_antideriv(eta_q, eta_q)
    f_hi_tm = desitter4_time_cdf_antideriv(tm, eta_q)
    w_lo = f_lo_tm - f_lo_p
    w_hi = f_hi_tm - f_hi_q
    w_tot = w_lo + w_hi
    tol = 1e-14 * w_tot

    u = rng.random(n, dtype=np.float64)
    target = u * w_tot
    t = np.empty(n, dtype=np.float64)

    def cdf_vec(tv: Any, a: float) -> Any:
        q = a / tv
        return np.log(-tv) + q * (3.0 + q * (-1.5 + (1.0 / 3.0) * q))

    mask_lo = target <= w_lo
    if np.any(mask_lo):
        tgt = target[mask_lo]
        lo = np.full_like(tgt, eta_p)
        hi = np.full_like(tgt, tm)
        guess = np.clip(
            eta_p + (tm - eta_p) * np.power(np.clip(tgt / w_lo, 0.0, 1.0), 0.25),
            eta_p + 1e-12,
            tm - 1e-12,
        )
        for _ in range(20):
            val = (cdf_vec(guess, eta_p) - f_lo_p) - tgt
            if float(np.max(np.abs(val))) <= tol:
                break
            lo = np.where(val < 0.0, guess, lo)
            hi = np.where(val >= 0.0, guess, hi)
            d = guess - eta_p
            g2 = guess * guess
            deriv = (d * d * d) / (g2 * g2)
            step = np.where(deriv > 1e-300, guess - val / deriv, 0.5 * (lo + hi))
            guess = np.where((step > lo) & (step < hi), step, 0.5 * (lo + hi))
        t[mask_lo] = guess

    mask_hi = ~mask_lo
    if np.any(mask_hi):
        rem = target[mask_hi] - w_lo
        lo = np.full_like(rem, tm)
        hi = np.full_like(rem, eta_q)
        guess = np.clip(
            eta_q - (eta_q - tm) * np.power(np.clip((w_hi - rem) / w_hi, 0.0, 1.0), 0.25),
            tm + 1e-12,
            eta_q - 1e-12,
        )
        for _ in range(20):
            val = (f_hi_tm - cdf_vec(guess, eta_q)) - rem
            if float(np.max(np.abs(val))) <= tol:
                break
            lo = np.where(val < 0.0, guess, lo)
            hi = np.where(val >= 0.0, guess, hi)
            d = eta_q - guess
            g2 = guess * guess
            deriv = (d * d * d) / (g2 * g2)
            step = np.where(deriv > 1e-300, guess - val / deriv, 0.5 * (lo + hi))
            guess = np.where((step > lo) & (step < hi), step, 0.5 * (lo + hi))
        t[mask_hi] = guess

    r_max = np.minimum(t - eta_p, eta_q - t)
    r = r_max * np.cbrt(rng.random(n, dtype=np.float64))
    cos_th = 2.0 * rng.random(n, dtype=np.float64) - 1.0
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
    phi = (2.0 * math.pi) * rng.random(n, dtype=np.float64)
    x = r * sin_th * np.cos(phi)
    y = r * sin_th * np.sin(phi)
    z = r * cos_th
    if sort:
        order = np.argsort(t, kind="mergesort")
        t, x, y, z = t[order], x[order], y[order], z[order]
    return (
        np.ascontiguousarray(t, dtype=np.float64),
        np.ascontiguousarray(x, dtype=np.float64),
        np.ascontiguousarray(y, dtype=np.float64),
        np.ascontiguousarray(z, dtype=np.float64),
    )


def _eval_single_sprinkling_gpu(
    eng: LocalMap4bPtxEngine,
    t64: Any,
    x64: Any,
    y64: Any,
    z64: Any,
) -> tuple[float, float, float]:
    """Compute `(f2, f3, s14)` on RTX 5090 via fast FP32-screen + exact FP64 tie-break."""
    import numpy as np

    n = int(len(t64))
    outdeg, indeg = eng.count_degrees(t64, x64, y64, z64, pure_fp64=False)
    out64 = outdeg.astype(np.uint64)
    in64 = indeg.astype(np.uint64)
    c2_out = int(np.sum(out64))
    c2_in = int(np.sum(in64))
    if c2_out != c2_in:
        raise Map4bValidationError(f"GPU degree conservation failed: {c2_out} != {c2_in}")
    c3 = int(np.sum(out64 * in64))
    f2 = (2.0 * c2_out) / float(n * (n - 1))
    f3 = (6.0 * c3) / float(n * (n - 1) * (n - 2))
    inv_nm1 = 1.0 / float(n - 1)
    s14 = float(
        np.mean(
            np.power(outdeg.astype(np.float64) * inv_nm1, 0.25)
            + np.power(indeg.astype(np.float64) * inv_nm1, 0.25)
        )
    )
    return f2, f3, s14


# ---------------------------------------------------------------------------
# Verification Gates: Oracle Cross-Check, FP64 Parity & Timing Pilot
# ---------------------------------------------------------------------------
def run_oracle_and_fp64_gates(eng: LocalMap4bPtxEngine) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Gate 2 (independent CPU reference oracle) and Gate 3 (pure-FP64 GPU parity)."""
    import numpy as np

    oracle_cases: list[dict[str, Any]] = []
    max_int_diff = 0
    max_rel_fp64 = 0.0

    for n_pts in (80, 320, 1000):
        for geom, h_tau in (("flat", 0.0), ("ds", 0.50), ("ds", 1.50)):
            seed = derive_sprinkling_seed("oracle_verify", h_tau, n_pts, "verify", geom, 0)
            if geom == "flat":
                pts = sample_flat4_diamond_stdlib(n_pts, matched_flat_diamond_length(0.50), seed)
            else:
                pts = sample_desitter4_diamond_stdlib(n_pts, h_tau, seed)
            ref = verify_single_order_cpu_reference(pts, compute_intervals=True)

            t64 = np.ascontiguousarray([p[0] for p in pts], dtype=np.float64)
            x64 = np.ascontiguousarray([p[1] for p in pts], dtype=np.float64)
            y64 = np.ascontiguousarray([p[2] for p in pts], dtype=np.float64)
            z64 = np.ascontiguousarray([p[3] for p in pts], dtype=np.float64)

            out_fast, in_fast = eng.count_degrees(t64, x64, y64, z64, pure_fp64=False)
            out_pure, in_pure = eng.count_degrees(t64, x64, y64, z64, pure_fp64=True)
            n0_gpu, n1_gpu = eng.count_links_and_1intervals(t64, x64, y64, z64)
            f2_g, f3_g, s14_g = _eval_single_sprinkling_gpu(eng, t64, x64, y64, z64)

            d_out_fast = int(np.max(np.abs(out_fast.astype(np.int64) - np.asarray(ref["out_degrees"], dtype=np.int64))))
            d_in_fast = int(np.max(np.abs(in_fast.astype(np.int64) - np.asarray(ref["in_degrees"], dtype=np.int64))))
            d_out_pure = int(np.max(np.abs(out_pure.astype(np.int64) - np.asarray(ref["out_degrees"], dtype=np.int64))))
            d_in_pure = int(np.max(np.abs(in_pure.astype(np.int64) - np.asarray(ref["in_degrees"], dtype=np.int64))))
            d_n0 = abs(n0_gpu - int(ref["n_links"]))
            d_n1 = abs(n1_gpu - int(ref["n_1intervals"]))
            case_int_diff = max(d_out_fast, d_in_fast, d_out_pure, d_in_pure, d_n0, d_n1)

            r_f2 = abs(f2_g - ref["f2"]) / max(abs(ref["f2"]), 1e-30)
            r_f3 = abs(f3_g - ref["f3"]) / max(abs(ref["f3"]), 1e-30)
            r_s14 = abs(s14_g - ref["s14"]) / max(abs(ref["s14"]), 1e-30)
            case_rel = max(r_f2, r_f3, r_s14)

            max_int_diff = max(max_int_diff, case_int_diff)
            max_rel_fp64 = max(max_rel_fp64, case_rel)
            oracle_cases.append(
                {
                    "n_dots": n_pts,
                    "geometry": geom,
                    "h_tau": h_tau,
                    "seed": seed,
                    "max_int_diff": case_int_diff,
                    "diff_n0": d_n0,
                    "diff_n1": d_n1,
                    "max_rel_fp64_diff": case_rel,
                    "ref_f2": ref["f2"],
                    "ref_f3": ref["f3"],
                    "ref_n_links": ref["n_links"],
                    "ref_n_1intervals": ref["n_1intervals"],
                }
            )

    oracle_report = {
        "passed": bool(max_int_diff == 0 and max_rel_fp64 <= MAX_ORACLE_FP64_REL_DIFF),
        "max_int_diff": int(max_int_diff),
        "max_rel_fp64_diff": float(max_rel_fp64),
        "cases": oracle_cases,
    }

    # Gate 3: Pure-FP64 GPU parity at N = 65,536 (both flat and dS H*tau = 0.50 & 2.00)
    fp64_cases: list[dict[str, Any]] = []
    fp64_max_diff = 0
    for geom, h_tau in (("flat", 0.0), ("ds", 0.50), ("ds", 2.00)):
        seed = derive_sprinkling_seed("oracle_verify", h_tau, 65536, "fp64_parity", geom, 0)
        if geom == "flat":
            t64, x64, y64, z64 = _sample_flat4_np(65536, matched_flat_diamond_length(0.50), seed)
        else:
            t64, x64, y64, z64 = _sample_desitter4_np(65536, h_tau, seed)
        t0 = time.perf_counter()
        o_fast, i_fast = eng.count_degrees(t64, x64, y64, z64, pure_fp64=False)
        fast_ms = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        o_pure, i_pure = eng.count_degrees(t64, x64, y64, z64, pure_fp64=True)
        pure_ms = (time.perf_counter() - t0) * 1000.0
        diff_o = int(np.max(np.abs(o_fast.astype(np.int64) - o_pure.astype(np.int64))))
        diff_i = int(np.max(np.abs(i_fast.astype(np.int64) - i_pure.astype(np.int64))))
        cdiff = max(diff_o, diff_i)
        fp64_max_diff = max(fp64_max_diff, cdiff)
        fp64_cases.append(
            {
                "n_dots": 65536,
                "geometry": geom,
                "h_tau": h_tau,
                "seed": seed,
                "max_int_diff": cdiff,
                "fast_ms": round(fast_ms, 2),
                "pure_fp64_ms": round(pure_ms, 2),
            }
        )

    fp64_report = {
        "passed": bool(fp64_max_diff == 0),
        "n_elements": 65536,
        "max_int_diff": int(fp64_max_diff),
        "cases": fp64_cases,
    }
    return oracle_report, fp64_report


def run_pilot(
    *,
    lock_path: Path | None = DEFAULT_GPU_LOCK_PATH,
    m_cal: int = DEFAULT_M_CAL,
    m_test: int = DEFAULT_M_TEST,
) -> dict[str, Any]:
    """Run Gates 1-3 + timing pilot + quick null/planted sanity check on local RTX 5090."""
    avail_ram = assert_sufficient_free_ram(MIN_FREE_RAM_GIB)
    t_start = time.perf_counter()
    vol_chk = verify_volume_matching_table(sorted(DEFAULT_CURVATURE_GRIDS.keys()), n_gl=64)

    with _gpu_lock(lock_path):
        with LocalMap4bPtxEngine() as eng:
            dev_info = dict(eng.device_info)
            oracle_rep, fp64_rep = run_oracle_and_fp64_gates(eng)

            # Measure per-sprinkling wall time (sampling + GPU) across pilot sizes
            pilot_timings: list[dict[str, Any]] = []
            for n_pts, reps in ((10240, 12), (32768, 8), (65536, 6), (131072, 4)):
                t0 = time.perf_counter()
                for k in range(reps):
                    seed = derive_sprinkling_seed("timing_pilot", 0.50, n_pts, "pilot", "ds", k)
                    t64, x64, y64, z64 = _sample_desitter4_np(n_pts, 0.50, seed, sort=False)
                    _eval_single_sprinkling_gpu(eng, t64, x64, y64, z64)
                dt = time.perf_counter() - t0
                ms_per = (dt / reps) * 1000.0
                pilot_timings.append(
                    {
                        "n_dots": n_pts,
                        "reps": reps,
                        "ms_per_sprinkling": round(ms_per, 3),
                    }
                )

            # Project total runtime across all pre-registered cells using N=131072 quadratic scaling + floor
            ms_131k = pilot_timings[-1]["ms_per_sprinkling"]
            ms_10k = pilot_timings[0]["ms_per_sprinkling"]
            orders_per_cell = 2 * (m_cal + m_test)
            proj_s = 0.0
            for ns in DEFAULT_CURVATURE_GRIDS.values():
                for n_pts in ns:
                    est_ms = max(0.35, ms_10k * ((n_pts / 10240.0) ** 1.5)) if n_pts <= 10240 else (
                        ms_131k * ((n_pts / 131072.0) ** 2)
                    )
                    proj_s += (orders_per_cell * est_ms) / 1000.0
            for n_pts in DEFAULT_NULL_NS:
                est_ms = ms_131k * ((n_pts / 131072.0) ** 2) if n_pts > 10240 else max(0.35, ms_10k * ((n_pts / 10240.0) ** 1.5))
                proj_s += (orders_per_cell * est_ms) / 1000.0

    report = {
        "schema": SCHEMA_MAP4B_PILOT,
        "kernel_authority": KERNEL_AUTHORITY,
        "epistemic_label": MAP4B_EPISTEMIC_BANNER,
        "cloud_cu_spent": 0.0,
        "plan_path": MAP4B_PLAN_PATH,
        "plan_commit": MAP4B_PLAN_COMMIT,
        "available_ram_gib": round(avail_ram, 2),
        "device_info": dev_info,
        "volume_matching_check": {
            "passed": vol_chk["passed"],
            "max_rel_err": vol_chk["max_rel_err"],
        },
        "oracle_crosscheck": {
            "passed": oracle_rep["passed"],
            "max_int_diff": oracle_rep["max_int_diff"],
            "max_rel_fp64_diff": oracle_rep["max_rel_fp64_diff"],
            "n_cases": len(oracle_rep["cases"]),
        },
        "fp64_parity_check": fp64_rep,
        "pilot_timings": pilot_timings,
        "projected_full_campaign_seconds": round(proj_s, 2),
        "pilot_wall_seconds": round(time.perf_counter() - t_start, 2),
        "pilot_go": bool(
            vol_chk["passed"]
            and oracle_rep["passed"]
            and fp64_rep["passed"]
            and proj_s <= MAX_PILOT_PROJECTED_WALL_S
        ),
    }
    return report


# ---------------------------------------------------------------------------
# Full Pre-Registered Campaign Runner
# ---------------------------------------------------------------------------
def _run_cell_gpu(
    eng: LocalMap4bPtxEngine,
    *,
    tag: str,
    h_tau: float,
    n_dots: int,
    m_cal: int,
    m_test: int,
    null_mode: bool,
    analytic_info: dict[str, Any] | None,
    all_cal_seeds: list[int],
    all_test_seeds: list[int],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    l_flat = matched_flat_diamond_length(h_tau) if h_tau > 0.0 else 1.0
    neg_cls = "flat_a" if null_mode else "flat"
    pos_cls = "flat_b" if null_mode else "ds"

    def _run_pool(split: str, cls: str, count: int, is_ds: bool) -> tuple[list[float], list[float], list[float]]:
        f2s: list[float] = []
        f3s: list[float] = []
        s14s: list[float] = []
        seed_sink = all_cal_seeds if split == "cal" else all_test_seeds
        for idx in range(count):
            seed = derive_sprinkling_seed(tag, h_tau, n_dots, split, cls, idx)
            seed_sink.append(seed)
            if is_ds:
                t64, x64, y64, z64 = _sample_desitter4_np(n_dots, h_tau, seed, sort=False)
            else:
                t64, x64, y64, z64 = _sample_flat4_np(n_dots, l_flat, seed, sort=False)
            f2, f3, s14 = _eval_single_sprinkling_gpu(eng, t64, x64, y64, z64)
            f2s.append(f2)
            f3s.append(f3)
            s14s.append(s14)
        return f2s, f3s, s14s

    cal_neg_f2, cal_neg_f3, cal_neg_s14 = _run_pool("cal", neg_cls, m_cal, False)
    cal_pos_f2, cal_pos_f3, cal_pos_s14 = _run_pool("cal", pos_cls, m_cal, not null_mode)
    test_neg_f2, test_neg_f3, test_neg_s14 = _run_pool("test", neg_cls, m_test, False)
    test_pos_f2, test_pos_f3, test_pos_s14 = _run_pool("test", pos_cls, m_test, not null_mode)

    ana_thr_f2 = None
    if analytic_info is not None and not null_mode:
        p2_0 = 0.1
        p2_1 = float(analytic_info["p2"])
        z1_0, z2_0 = 0.01, 0.09
        z1_1, z2_1 = float(analytic_info["zeta1"]), float(analytic_info["zeta2"])
        s0 = math.sqrt(4.0 * z1_0 / n_dots + 2.0 * (z2_0 - 2.0 * z1_0) / (n_dots * (n_dots - 1)))
        s1 = math.sqrt(4.0 * z1_1 / n_dots + 2.0 * (z2_1 - 2.0 * z1_1) / (n_dots * (n_dots - 1)))
        ana_thr_f2 = (s1 * p2_0 + s0 * p2_1) / (s0 + s1)

    m_f2 = evaluate_one_sided_classifier(
        cal_neg_f2,
        cal_pos_f2,
        test_neg_f2,
        test_pos_f2,
        higher_is_pos=True,
        analytic_threshold=ana_thr_f2,
    )
    m_f3 = evaluate_one_sided_classifier(
        cal_neg_f3,
        cal_pos_f3,
        test_neg_f3,
        test_pos_f3,
        higher_is_pos=True,
    )
    m_s14 = evaluate_one_sided_classifier(
        cal_neg_s14,
        cal_pos_s14,
        test_neg_s14,
        test_pos_s14,
        higher_is_pos=True,
    )

    # Myrheim-Meyer apparent dimension summary on held-out test split (monotone 1-to-1 with f2)
    dmm_neg = [invert_myrheim_meyer_dim(v) for v in test_neg_f2]
    dmm_pos = [invert_myrheim_meyer_dim(v) for v in test_pos_f2]
    dmm_neg_m, dmm_neg_sd = mean_and_sd(dmm_neg)
    dmm_pos_m, dmm_pos_sd = mean_and_sd(dmm_pos)

    # Analytical z-score check of empirical f2 means against exact continuum p2
    z_flat = None
    z_ds = None
    if analytic_info is not None:
        sd0_th = math.sqrt(4.0 * 0.01 / n_dots + 2.0 * 0.07 / (n_dots * (n_dots - 1)))
        z_flat = (m_f2["test_neg_mean"] - 0.1) / (sd0_th / math.sqrt(m_test))
        if not null_mode:
            z1_1, z2_1 = float(analytic_info["zeta1"]), float(analytic_info["zeta2"])
            sd1_th = math.sqrt(4.0 * z1_1 / n_dots + 2.0 * (z2_1 - 2.0 * z1_1) / (n_dots * (n_dots - 1)))
            z_ds = (m_f2["test_pos_mean"] - float(analytic_info["p2"])) / (sd1_th / math.sqrt(m_test))

    return {
        "n_dots": int(n_dots),
        "h_tau": float(h_tau),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "z_mean_f2_flat": round(z_flat, 4) if z_flat is not None else None,
        "z_mean_f2_ds": round(z_ds, 4) if z_ds is not None else None,
        "d_mm_summary": {
            "test_neg_mean": dmm_neg_m,
            "test_neg_sd": dmm_neg_sd,
            "test_pos_mean": dmm_pos_m,
            "test_pos_sd": dmm_pos_sd,
        },
        "metrics": {
            "f2": m_f2,
            "f3": m_f3,
            "s14": m_s14,
        },
    }


def _run_interval_diagnostic_gpu(
    eng: LocalMap4bPtxEngine,
    *,
    h_taus: Sequence[float] = DEFAULT_INTERVAL_DIAG_HTAUS,
    ns: Sequence[int] = DEFAULT_INTERVAL_DIAG_NS,
    m_cal: int = DEFAULT_INTERVAL_M_CAL,
    m_test: int = DEFAULT_INTERVAL_M_TEST,
    all_cal_seeds: list[int],
    all_test_seeds: list[int],
) -> list[dict[str, Any]]:
    """Pre-registered secondary 2-interval & link count diagnostic (`N_0`, `N_1`)."""
    rows: list[dict[str, Any]] = []
    for ht in h_taus:
        l_flat = matched_flat_diamond_length(ht)
        for n_dots in ns:
            t0 = time.perf_counter()
            denom = float(n_dots * (n_dots - 1))

            def _pool(split: str, cls: str, count: int, is_ds: bool) -> tuple[list[float], list[float], list[float]]:
                f2s: list[float] = []
                fls: list[float] = []
                f1s: list[float] = []
                sink = all_cal_seeds if split == "cal" else all_test_seeds
                for idx in range(count):
                    seed = derive_sprinkling_seed("interval_diag", ht, n_dots, split, cls, idx)
                    sink.append(seed)
                    if is_ds:
                        t64, x64, y64, z64 = _sample_desitter4_np(n_dots, ht, seed)
                    else:
                        t64, x64, y64, z64 = _sample_flat4_np(n_dots, l_flat, seed)
                    f2, _, _ = _eval_single_sprinkling_gpu(eng, t64, x64, y64, z64)
                    n0, n1 = eng.count_links_and_1intervals(t64, x64, y64, z64)
                    f2s.append(f2)
                    fls.append((2.0 * n0) / denom)
                    f1s.append((2.0 * n1) / denom)
                return f2s, fls, f1s

            c0_f2, c0_fl, c0_f1 = _pool("cal", "flat", m_cal, False)
            c1_f2, c1_fl, c1_f1 = _pool("cal", "ds", m_cal, True)
            t0_f2, t0_fl, t0_f1 = _pool("test", "flat", m_test, False)
            t1_f2, t1_fl, t1_f1 = _pool("test", "ds", m_test, True)

            # Determine direction for links / 1-intervals strictly from calibration means (zero leakage)
            fl_dir = (sum(c1_fl) / len(c1_fl)) >= (sum(c0_fl) / len(c0_fl))
            f1_dir = (sum(c1_f1) / len(c1_f1)) >= (sum(c0_f1) / len(c0_f1))

            rows.append(
                {
                    "h_tau": float(ht),
                    "n_dots": int(n_dots),
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                    "f2": evaluate_one_sided_classifier(c0_f2, c1_f2, t0_f2, t1_f2, higher_is_pos=True),
                    "f_link": evaluate_one_sided_classifier(c0_fl, c1_fl, t0_fl, t1_fl, higher_is_pos=fl_dir),
                    "f_1int": evaluate_one_sided_classifier(c0_f1, c1_f1, t0_f1, t1_f1, higher_is_pos=f1_dir),
                }
            )
    return rows


def generate_lab4_representative_samples() -> list[dict[str, Any]]:
    """Generate compact, independently verified sample causal orders for `LAB-4` (`#lab/which`)."""
    samples: list[dict[str, Any]] = []
    for ht in DEFAULT_LAB4_SAMPLE_HTAUS:
        l_flat = matched_flat_diamond_length(ht)
        for n_dots in DEFAULT_LAB4_SAMPLE_NS:
            for geom in ("flat", "ds"):
                seed = derive_sprinkling_seed("lab4_sample", ht, n_dots, "sample", geom, 0)
                if geom == "flat":
                    pts = sample_flat4_diamond_stdlib(n_dots, l_flat, seed)
                else:
                    pts = sample_desitter4_diamond_stdlib(n_dots, ht, seed)
                ref = verify_single_order_cpu_reference(pts, compute_intervals=True, return_edges=(n_dots <= 80))
                # Round coordinates to 6 decimals for compact visualization payload while keeping exact order stats
                compact_pts = [[round(c, 6) for c in pt] for pt in pts]
                entry: dict[str, Any] = {
                    "geometry": geom,
                    "h_tau": float(ht),
                    "n_dots": int(n_dots),
                    "l_flat": round(l_flat, 8),
                    "seed": seed,
                    "c2_pairs": ref["c2_pairs"],
                    "c3_chains": ref["c3_chains"],
                    "n_links": ref["n_links"],
                    "n_1intervals": ref["n_1intervals"],
                    "f2": ref["f2"],
                    "f3": ref["f3"],
                    "d_mm": ref["d_mm"],
                    "s14": ref["s14"],
                    "points_txyz": compact_pts,
                    "out_degrees": ref["out_degrees"],
                    "in_degrees": ref["in_degrees"],
                }
                if n_dots <= 80:
                    entry["causal_edges"] = ref["edges"]
                samples.append(entry)
    return samples


def _count_nonfinite(obj: Any) -> int:
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    if isinstance(obj, dict):
        return sum(_count_nonfinite(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(_count_nonfinite(v) for v in obj)
    return 0


def run_full_campaign(
    *,
    out_json: Path,
    lock_path: Path | None = DEFAULT_GPU_LOCK_PATH,
    m_cal: int = DEFAULT_M_CAL,
    m_test: int = DEFAULT_M_TEST,
) -> dict[str, Any]:
    """Execute the full pre-registered MAP-4b RTX 5090 campaign and write validated JSON."""
    avail_ram = assert_sufficient_free_ram(MIN_FREE_RAM_GIB)
    t_start = time.perf_counter()

    h_taus = sorted(DEFAULT_CURVATURE_GRIDS.keys())
    vol_chk = verify_volume_matching_table(h_taus, n_gl=64)
    if not vol_chk["passed"]:
        raise Map4bValidationError(f"Volume matching gate failed: max_rel_err={vol_chk['max_rel_err']}")
    analytic_by_ht = {float(r["h_tau"]): r for r in vol_chk["rows"]}

    all_cal_seeds: list[int] = []
    all_test_seeds: list[int] = []
    curvatures_out: dict[str, Any] = {}
    null_cells: list[dict[str, Any]] = []

    with _gpu_lock(lock_path):
        with LocalMap4bPtxEngine() as eng:
            dev_info = dict(eng.device_info)
            print(f"[MAP-4b] Running verification gates on {dev_info['gpu_name']} ({avail_ram:.1f} GiB RAM free)...", flush=True)
            oracle_rep, fp64_rep = run_oracle_and_fp64_gates(eng)
            print(
                f"[MAP-4b] Gate 2 CPU oracle: passed={oracle_rep['passed']} max_int_diff={oracle_rep['max_int_diff']} "
                f"max_rel_fp64={oracle_rep['max_rel_fp64_diff']:.2e}",
                flush=True,
            )
            print(
                f"[MAP-4b] Gate 3 Pure-FP64 GPU (N=65536): passed={fp64_rep['passed']} max_int_diff={fp64_rep['max_int_diff']}",
                flush=True,
            )
            if not oracle_rep["passed"] or not fp64_rep["passed"]:
                raise Map4bValidationError("Mandatory oracle or pure-FP64 GPU parity gate failed")

            # Null control (H*tau = 0.00, flat vs flat)
            print("[MAP-4b] Running flat-vs-flat null control...", flush=True)
            for n_dots in DEFAULT_NULL_NS:
                cell = _run_cell_gpu(
                    eng,
                    tag="null_control",
                    h_tau=0.0,
                    n_dots=n_dots,
                    m_cal=m_cal,
                    m_test=m_test,
                    null_mode=True,
                    analytic_info=exact_continuum_diamond_invariants(0.0),
                    all_cal_seeds=all_cal_seeds,
                    all_test_seeds=all_test_seeds,
                )
                null_cells.append(cell)
                acc = cell["metrics"]["f2"]["test_accuracy"]
                lo = cell["metrics"]["f2"]["wilson_ci95_low"]
                hi = cell["metrics"]["f2"]["wilson_ci95_high"]
                print(
                    f"  [NULL] N={n_dots:6d}: acc={100*acc:5.2f}% [{100*lo:5.2f}%, {100*hi:5.2f}%] "
                    f"({cell['elapsed_s']:.2f}s)",
                    flush=True,
                )

            # Main curvature sweep
            for ht in h_taus:
                h_key = f"{ht:.2f}"
                ns = DEFAULT_CURVATURE_GRIDS[ht]
                print(f"[MAP-4b] Sweeping H*tau = {h_key} ({len(ns)} sizes, {2*(m_cal+m_test)} orders/cell)...", flush=True)
                cells: list[dict[str, Any]] = []
                for n_dots in ns:
                    cell = _run_cell_gpu(
                        eng,
                        tag="primary",
                        h_tau=ht,
                        n_dots=n_dots,
                        m_cal=m_cal,
                        m_test=m_test,
                        null_mode=False,
                        analytic_info=analytic_by_ht[ht],
                        all_cal_seeds=all_cal_seeds,
                        all_test_seeds=all_test_seeds,
                    )
                    cells.append(cell)
                    f2m = cell["metrics"]["f2"]
                    f3m = cell["metrics"]["f3"]
                    s14m = cell["metrics"]["s14"]
                    print(
                        f"  [H*tau={h_key}] N={n_dots:6d}: f2={100*f2m['test_accuracy']:6.2f}% "
                        f"[{100*f2m['wilson_ci95_low']:5.2f}%,{100*f2m['wilson_ci95_high']:5.2f}%] "
                        f"| f3={100*f3m['test_accuracy']:6.2f}% | s14={100*s14m['test_accuracy']:6.2f}% "
                        f"| z=({cell['z_mean_f2_flat']:+.2f},{cell['z_mean_f2_ds']:+.2f}) ({cell['elapsed_s']:.2f}s)",
                        flush=True,
                    )

                n95_f2 = summarize_n95_curve(cells, metric_key="f2")
                n95_f3 = summarize_n95_curve(cells, metric_key="f3")
                n95_s14 = summarize_n95_curve(cells, metric_key="s14")
                curvatures_out[h_key] = {
                    "h_tau": float(ht),
                    "is_primary_headline": bool(abs(ht - PRIMARY_H_TAU) < 1e-12),
                    "analytic": analytic_by_ht[ht],
                    "n95_summary": {
                        "f2": n95_f2,
                        "f3": n95_f3,
                        "s14": n95_s14,
                    },
                    "cells": cells,
                }
                print(
                    f"  ==> [H*tau={h_key} SUMMARY] f2: grid={n95_f2['n95_grid_point']} "
                    f"wilson_lb={n95_f2['n95_wilson_lb']} interp={n95_f2['n95_interp']} "
                    f"(pred={analytic_by_ht[ht]['n95_pred_f2']:.1f})",
                    flush=True,
                )

            # Secondary small/medium link & 1-interval diagnostic
            print("[MAP-4b] Running secondary bit-parallel link & 1-interval diagnostic...", flush=True)
            interval_diag = _run_interval_diagnostic_gpu(
                eng,
                all_cal_seeds=all_cal_seeds,
                all_test_seeds=all_test_seeds,
            )

    # Planted-signal control checks extracted from the pre-registered strongly curved cells
    planted_checks: list[dict[str, Any]] = []
    for ht, n_req in DEFAULT_PLANTED_CHECKS:
        h_key = f"{ht:.2f}"
        match = next(c for c in curvatures_out[h_key]["cells"] if int(c["n_dots"]) == n_req)
        f2m = match["metrics"]["f2"]
        planted_checks.append(
            {
                "h_tau": ht,
                "n_dots": n_req,
                "test_accuracy": f2m["test_accuracy"],
                "wilson_ci95_low": f2m["wilson_ci95_low"],
                "wilson_ci95_high": f2m["wilson_ci95_high"],
                "passed": bool(
                    f2m["test_accuracy"] >= MIN_PLANTED_SIGNAL_ACC
                    and f2m["wilson_ci95_low"] >= MIN_PLANTED_SIGNAL_WILSON_LB
                ),
            }
        )

    null_passed = all(
        abs(c["metrics"]["f2"]["test_accuracy"] - 0.5) <= MAX_NULL_ABS_DEV_FROM_HALF for c in null_cells
    )
    seed_audit = audit_seed_disjointness(all_cal_seeds, all_test_seeds)

    # Power-law scaling fit N_95(H*tau) = A * (H*tau)^beta across resolved curvatures
    fit_pts_f2: list[tuple[float, float]] = []
    fit_pts_s14: list[tuple[float, float]] = []
    for h_key, cdata in curvatures_out.items():
        ht = float(cdata["h_tau"])
        nf2 = cdata["n95_summary"]["f2"]["n95_interp"]
        if nf2 is not None and ht >= 0.50:
            fit_pts_f2.append((ht, float(nf2)))
        ns14 = cdata["n95_summary"]["s14"]["n95_interp"]
        if ns14 is not None and ht >= 0.50:
            fit_pts_s14.append((ht, float(ns14)))
    scaling_f2 = fit_power_law_1d(fit_pts_f2) if len(fit_pts_f2) >= 2 else None
    scaling_s14 = fit_power_law_1d(fit_pts_s14) if len(fit_pts_s14) >= 2 else None

    # Pre-registered verdict evaluation
    prim = curvatures_out[f"{PRIMARY_H_TAU:.2f}"]["n95_summary"]["f2"]
    prim_pred = float(analytic_by_ht[PRIMARY_H_TAU]["n95_pred_f2"])
    prim_rel_diff = (
        abs(float(prim["n95_interp"]) - prim_pred) / prim_pred
        if prim["n95_interp"] is not None
        else float("inf")
    )
    max_abs_z_mean = max(
        max(abs(c["z_mean_f2_flat"] or 0.0), abs(c["z_mean_f2_ds"] or 0.0))
        for cdata in curvatures_out.values()
        for c in cdata["cells"]
    )
    verdict = "UNCLEAR"
    if (
        vol_chk["passed"]
        and oracle_rep["passed"]
        and fp64_rep["passed"]
        and seed_audit["passed"]
        and null_passed
        and all(p["passed"] for p in planted_checks)
    ):
        if prim["n95_grid_point"] is None or max_abs_z_mean > 4.0:
            verdict = "NO"
        elif (
            prim["n95_wilson_lb"] is not None
            and prim_rel_diff <= 0.20
            and scaling_f2 is not None
            and (-4.3 <= scaling_f2["slope"] <= -3.7)
            and scaling_f2["r2"] >= 0.98
        ):
            verdict = "YES"
        else:
            verdict = "UNCLEAR"
    else:
        verdict = "NO"

    print("[MAP-4b] Generating compact LAB-4 representative causal orders...", flush=True)
    lab4_samples = generate_lab4_representative_samples()

    doc: dict[str, Any] = {
        "schema": SCHEMA_MAP4B_RESULT,
        "kernel_authority": KERNEL_AUTHORITY,
        "epistemic_label": MAP4B_EPISTEMIC_BANNER,
        "epistemic_code": MAP4B_EPISTEMIC_CODE,
        "cloud_cu_spent": 0.0,
        "plan_path": MAP4B_PLAN_PATH,
        "plan_commit": MAP4B_PLAN_COMMIT,
        "seed_domain": MAP4B_SEED_DOMAIN,
        "available_ram_gib_at_start": round(avail_ram, 2),
        "device_info": dev_info,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "m_cal_per_class": int(m_cal),
        "m_test_per_class": int(m_test),
        "primary_h_tau": PRIMARY_H_TAU,
        "primary_verdict": verdict,
        "primary_analytic_rel_diff": round(prim_rel_diff, 5) if math.isfinite(prim_rel_diff) else None,
        "max_abs_z_mean_f2": round(max_abs_z_mean, 4),
        "volume_matching_check": vol_chk,
        "oracle_crosscheck": oracle_rep,
        "fp64_parity_check": fp64_rep,
        "seed_audit": seed_audit,
        "null_control": {
            "passed": bool(null_passed),
            "h_tau": 0.0,
            "max_abs_dev_from_half": round(
                max(abs(c["metrics"]["f2"]["test_accuracy"] - 0.5) for c in null_cells), 5
            ),
            "allowed_max_abs_dev": MAX_NULL_ABS_DEV_FROM_HALF,
            "cells": null_cells,
        },
        "planted_signal_control": {
            "passed": bool(all(p["passed"] for p in planted_checks)),
            "checks": planted_checks,
        },
        "scaling_fits": {
            "f2_n95_vs_htau": scaling_f2,
            "s14_n95_vs_htau": scaling_s14,
        },
        "curvatures": curvatures_out,
        "interval_diagnostic": interval_diag,
        "lab4_representative_samples": lab4_samples,
        "nonfinite_count": 0,
    }
    doc["nonfinite_count"] = _count_nonfinite(doc)
    assert_valid_map4b_receipt(doc)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return doc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="MAP-4b local RTX 5090 single-order 4D curvature discriminability campaign (0 CU)."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pilot = sub.add_parser("pilot", help="Run Gates 1-3 and timing pilot on local RTX 5090.")
    p_pilot.add_argument("--lock", default=str(DEFAULT_GPU_LOCK_PATH), help="Cooperative GPU lock file path")
    p_pilot.add_argument("--out", default=None, help="Optional JSON output path for pilot report")

    p_run = sub.add_parser("run", help="Run full pre-registered MAP-4b campaign on local RTX 5090.")
    p_run.add_argument("--lock", default=str(DEFAULT_GPU_LOCK_PATH), help="Cooperative GPU lock file path")
    p_run.add_argument(
        "--out",
        default="docs/research/2026-12-31_map4b_single_order_raw_output.json",
        help="Output path for raw campaign JSON receipt",
    )
    p_run.add_argument("--m-cal", type=int, default=DEFAULT_M_CAL)
    p_run.add_argument("--m-test", type=int, default=DEFAULT_M_TEST)

    p_val = sub.add_parser("validate", help="Validate an existing MAP-4b raw output JSON receipt.")
    p_val.add_argument("receipt_path", help="Path to JSON receipt file")

    args = parser.parse_args(argv)
    if args.cmd == "pilot":
        lock = Path(args.lock) if args.lock else None
        rep = run_pilot(lock_path=lock)
        text = json.dumps(rep, indent=2, sort_keys=True)
        print(text)
        if args.out:
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        return 0 if rep["pilot_go"] else 1

    if args.cmd == "run":
        lock = Path(args.lock) if args.lock else None
        doc = run_full_campaign(
            out_json=Path(args.out),
            lock_path=lock,
            m_cal=args.m_cal,
            m_test=args.m_test,
        )
        print(
            f"[MAP-4b] COMPLETE: verdict={doc['primary_verdict']} wall={doc['elapsed_seconds']}s "
            f"out={args.out}",
            flush=True,
        )
        return 0

    if args.cmd == "validate":
        doc = json.loads(Path(args.receipt_path).read_text(encoding="utf-8"))
        assert_valid_map4b_receipt(doc)
        print("MAP-4b RECEIPT VALIDATION PASSED")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
