#!/usr/bin/env python3
"""MAP-6 Local RTX 5090 Exact Cyclotomic SOS Engine for 4D BD Layered-Order Sums (n <= 24).

Pure Python >= 3.10 standard library at module top level (`pyproject.toml` `dependencies = []`,
`KERNEL_AUTHORITY == 0`, zero PII / zero local paths / zero hostnames / zero balances,
`0.00 CU` cloud spend). Executes exact integer arithmetic directly on a local NVIDIA GPU via
the CUDA Driver API (`libcuda.so.1` PTX 8.0 JIT through `ctypes`) and a small `gcc -O3` host
orbit-streaming helper compiled into `tempfile.mkdtemp()`.

Exact mathematical foundation (matching `PhysProof/Foundations/Pregeometry/FullThreeLayerOscillatingSum4D.lean`):
  1. Reduced 4D Benincasa-Dowker integer action:
       M(P) = N_0 - N_1 + 9 N_2 - 16 N_3 + 8 N_4,
     whose open-interval weights satisfy w(0) = -1, w(1) = 9 == +1, w(>= 2) == 0 (mod 8).
  2. For every 8th root of unity q (covering theta in {0, pi/4, pi/2, 3*pi/4, pi}):
       (W_q f)[r] = sum_s f(s) + SOS(g_q)[~r]
     in O(b * 2^b) exact `int32` additions with > 960x headroom below INT32_MAX for all b <= 16.
  3. Seven distinct 30-bit primes p_m < 2^30 with p_m == 1 (mod 8): 5 reconstruction primes
     (product 1.427245e45 > 31.9999 * 2 * 2^144) plus 2 independent check primes recover all
     8 exact algebraic coordinates (Z(0), Z(pi), Z(pi/2) in Z[i], Z(pi/4) in Z[zeta_8]),
     invert uniquely to exact non-negative mod-8 action histograms c_0..c_7, and perform exact
     Z[x]/(x^8 - 1) binomial inversion (`layeredOrdersFinset` -> `fullThreeLayerFinset`).
  4. Independent cross-checks: pure-Python CPU oracle (n = 3..12), Round-6 exact parity
     (n = 3..20), dual-engine direct-matrix reference (zero SOS / zero signature weighting),
     and per-group modular orbit-weight checksums sum(w) == 2^((a-1)*b) (mod p_m).

Every numerical output is strictly labelled "computed, not proved" (`kernel_authority == 0`).
"""
from __future__ import annotations

import argparse
import atexit
import ctypes
import datetime as dt
from decimal import Decimal, getcontext
import fcntl
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

from guards.pple_receipt import assert_zero_pii

# ---------------------------------------------------------------------------
# Pre-Registered Constants, Primes & Fail-Closed Limits
# ---------------------------------------------------------------------------
SCHEMA_MAP6_RECEIPT: str = "physproof-map6-layered-order-sums-n24/v1"
MAP6_PLAN_PATH: str = "docs/research/2026-12-31_map6_layered_order_sums_plan.md"
MAP6_PLAN_COMMIT: str = "b22fa7ff76006b5bd91688871a363c60941c16b6"
KERNEL_AUTHORITY: int = 0
EPISTEMIC_LABEL: str = "computed_not_proved"

MAP6_MAX_WALL_TIME_S: float = 2700.0  # 45 minutes hard cap
MAP6_MIN_FREE_RAM_GIB: float = 8.0
MAP6_DEFAULT_GPU_LOCK: str = "/tmp/physproof-r7-gpu.lock"
MOD8_ORDER: int = 8

# 7 distinct 30-bit primes p < 2^30 with p == 1 (mod 8): (prime, primitive_omega_8, I = omega_8^2)
# Product of first 5 primes = 1.427245e45 > 31.9999 * (2 * 2^144); last 2 are independent check primes.
CRT_30BIT_MOD8_PRIMES: tuple[tuple[int, int, int], ...] = (
    (1073741689, 377067221, 867640711),
    (1073741561, 626556479, 585783875),
    (1073741441, 818984496, 67419063),
    (1073741329, 256570293, 326779353),
    (1073740793, 579047785, 1036034054),
    (1073740697, 664475739, 553730017),
    (1073740649, 733941623, 228813244),
)
CRT_30BIT_MOD8_RECON_COUNT: int = 5
MAX_N_SUPPORTED: int = 24

# Pre-registered trend classification thresholds (MAP-6 plan Section 1.3)
TREND_FALLING_DELTA_MAX: float = -0.020
TREND_FALLING_SLOPE_MAX: float = -0.005
TREND_FALLING_BELOW_ANCHOR_MIN: float = 0.015
TREND_LEVEL_DELTA_MIN: float = -0.005
TREND_LEVEL_SLOPE_MIN: float = -0.002
TREND_RISING_DELTA_MIN: float = 0.010
TREND_RISING_SLOPE_MIN: float = 0.002
STRONG_CANCEL_THRESHOLD: float = 0.10


class Map6GuardError(ValueError):
    """Fail-closed validation error for MAP-6 arithmetic, parity, budget, or receipt guards."""


# ---------------------------------------------------------------------------
# Pure-Stdlib Exact Arithmetic, Mod-8 Histogram & Binomial Inversion Guards
# ---------------------------------------------------------------------------
def bd4_interval_weight(m: int) -> int:
    """Exact 4D Benincasa-Dowker open-interval weight for interval cardinality `m`."""
    if m == 0:
        return -1
    if m == 1:
        return 9
    if m == 2:
        return -16
    if m == 3:
        return 8
    return 0


def verify_crt_primes_mod8(
    prime_specs: Sequence[tuple[int, int, int]] = CRT_30BIT_MOD8_PRIMES,
    recon_count: int = CRT_30BIT_MOD8_RECON_COUNT,
) -> int:
    """Fail-closed verification of 30-bit p == 1 (mod 8) CRT primes and primitive 8th roots."""
    if recon_count <= 0 or len(prime_specs) <= recon_count:
        raise Map6GuardError(
            f"At least one check prime is required (total={len(prime_specs)}, recon={recon_count})."
        )
    seen: set[int] = set()
    recon_prod = 1
    for idx, (p, w8, iv) in enumerate(prime_specs):
        if p <= 2 or p >= (1 << 30) or (p & 7) != 1:
            raise Map6GuardError(f"Invalid 30-bit mod-8 prime at idx={idx}: {p}")
        if p in seen:
            raise Map6GuardError(f"Duplicate CRT prime: {p}")
        seen.add(p)
        if pow(w8, 4, p) != p - 1 or pow(w8, 8, p) != 1:
            raise Map6GuardError(f"Invalid primitive 8th root {w8} mod {p}")
        if pow(w8, 2, p) != iv or pow(iv, 2, p) != p - 1:
            raise Map6GuardError(f"Invalid I = omega_8^2 ({iv}) mod {p}")
        if idx < recon_count:
            recon_prod *= p
    min_signed_mod = 2 * (1 << 144)
    if recon_prod <= min_signed_mod:
        raise Map6GuardError(
            f"CRT modulus product {recon_prod} does not exceed signed 2 * 2^144 bound {min_signed_mod}."
        )
    return recon_prod


def crt_reconstruct_signed_mod8(
    residues: Sequence[int],
    *,
    expected_abs_bound: int,
    prime_specs: Sequence[tuple[int, int, int]] = CRT_30BIT_MOD8_PRIMES,
    recon_count: int = CRT_30BIT_MOD8_RECON_COUNT,
) -> int:
    """Reconstruct an exact signed integer via 5 reconstruction primes and verify 2 check primes."""
    if len(residues) != len(prime_specs):
        raise Map6GuardError(f"Residue count mismatch: {len(residues)} != {len(prime_specs)}.")
    if recon_count <= 0 or len(prime_specs) <= recon_count:
        raise Map6GuardError("CRT reconstruction requires at least one independent check prime.")
    primes = [spec[0] for spec in prime_specs]
    if len(set(primes)) != len(primes):
        raise Map6GuardError("Duplicate primes in CRT reconstruction.")
    modulus = 1
    for p in primes[:recon_count]:
        modulus *= p
    if expected_abs_bound < 0 or modulus <= 2 * expected_abs_bound:
        raise Map6GuardError(
            f"Insufficient CRT modulus {modulus} for signed bound {expected_abs_bound}."
        )
    value = 0
    for r, p in zip(residues[:recon_count], primes[:recon_count]):
        mi = modulus // p
        inv = pow(mi, -1, p)
        value = (value + (int(r) % p) * mi * inv) % modulus
    if value > modulus // 2:
        value -= modulus
    for p_chk, r_chk in zip(primes[recon_count:], residues[recon_count:]):
        if (value % p_chk) != (int(r_chk) % p_chk):
            raise Map6GuardError(
                f"CRT check-prime mismatch mod {p_chk}: reconstructed {value % p_chk} != observed {int(r_chk) % p_chk}."
            )
    if abs(value) > expected_abs_bound:
        raise Map6GuardError(
            f"Reconstructed |value|={abs(value)} exceeds exact bound {expected_abs_bound}."
        )
    return value


def roots7_to_algebraic_coords_mod_p(
    root_vals: Sequence[int],
    p: int,
    w8: int,
    iv: int,
) -> tuple[int, int, int, int, int, int, int]:
    """Convert 7 root evaluations `(Z(-1), Z(I), Z(-I), Z(w), Z(w^3), Z(w^5), Z(w^7)) mod p`
    into `(Z_pi, X_pi2, Y_pi2, Z0_pi4, Z1_pi4, Z2_pi4, Z3_pi4) mod p`."""
    if len(root_vals) != 7:
        raise Map6GuardError(f"Expected 7 root evaluations, got {len(root_vals)}.")
    z_pi = root_vals[0] % p
    zi_p = root_vals[1] % p
    zi_m = root_vals[2] % p
    inv2 = pow(2, -1, p)
    inv2i = pow((2 * iv) % p, -1, p)
    x_pi2 = ((zi_p + zi_m) * inv2) % p
    y_pi2 = ((zi_p - zi_m) * inv2i) % p

    # Vandermonde inversion for k in (1, 3, 5, 7): Z_m = (1/4) * sum_{r=0..3} Z(w^{2r+1}) * w^{-(2r+1)*m}
    inv4 = pow(4, -1, p)
    w_exps = (1, 3, 5, 7)
    z_w = [root_vals[3 + r] % p for r in range(4)]
    z4: list[int] = []
    for m in range(4):
        acc = 0
        for r, ek in enumerate(w_exps):
            inv_pow = pow(w8, (-ek * m) % 8, p)
            acc = (acc + z_w[r] * inv_pow) % p
        z4.append((acc * inv4) % p)
    return z_pi, x_pi2, y_pi2, z4[0], z4[1], z4[2], z4[3]


def algebraic_coords_to_mod8_hist(
    z_pi: int,
    x_pi2: int,
    y_pi2: int,
    z_pi4_coords: Sequence[int],
    a: int,
    b: int,
    c: int,
) -> list[int]:
    """Invert exact algebraic coordinates `(Z_pi, X, Y, Z0..Z3)` into exact mod-8 histogram `c_0..c_7`."""
    if len(z_pi4_coords) != 4:
        raise Map6GuardError(f"Expected 4 cyclotomic Z[zeta_8] coordinates, got {len(z_pi4_coords)}.")
    z0_total = 1 << (b * (a + c))
    if (z0_total + z_pi) % 2 != 0 or (z0_total - z_pi) % 2 != 0:
        raise Map6GuardError(f"Parity violation reconstructing mod-8 histogram for ({a},{b},{c}).")
    s_even = (z0_total + z_pi) // 2
    s_odd = (z0_total - z_pi) // 2
    c0_num = s_even + x_pi2 + 2 * z_pi4_coords[0]
    c4_num = s_even + x_pi2 - 2 * z_pi4_coords[0]
    c2_num = s_even - x_pi2 + 2 * z_pi4_coords[2]
    c6_num = s_even - x_pi2 - 2 * z_pi4_coords[2]
    c1_num = s_odd + y_pi2 + 2 * z_pi4_coords[1]
    c5_num = s_odd + y_pi2 - 2 * z_pi4_coords[1]
    c3_num = s_odd - y_pi2 + 2 * z_pi4_coords[3]
    c7_num = s_odd - y_pi2 - 2 * z_pi4_coords[3]
    nums = (c0_num, c1_num, c2_num, c3_num, c4_num, c5_num, c6_num, c7_num)
    if any((num & 3) != 0 for num in nums):
        raise Map6GuardError(f"Mod-4 divisibility check FAILED for ({a},{b},{c}): {nums}.")
    counts = [num // 4 for num in nums]
    verify_mod8_histogram(counts, a, b, c)
    return counts


def verify_mod8_histogram(counts: Sequence[int], a: int, b: int, c: int) -> None:
    """Fail-closed check: 8 non-negative integer bins summing to `2^(b*(a+c))`."""
    if len(counts) != MOD8_ORDER:
        raise Map6GuardError(f"Expected {MOD8_ORDER} mod-8 histogram bins, got {len(counts)}.")
    if any(not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in counts):
        raise Map6GuardError(f"Invalid or negative bin in mod-8 histogram for ({a},{b},{c}).")
    expected = 1 << (b * (a + c))
    actual = sum(counts)
    if actual != expected:
        raise Map6GuardError(
            f"Mod-8 histogram total mismatch for ({a},{b},{c}): {actual} != 2^{b*(a+c)} ({expected})."
        )


def _poly_mul_mod8(p: Sequence[int], q: Sequence[int]) -> list[int]:
    out = [0] * MOD8_ORDER
    for i, ai in enumerate(p):
        if ai:
            for j, bj in enumerate(q):
                if bj:
                    out[(i + j) & 7] += ai * bj
    return out


def _poly_pow_mod8(base: Sequence[int], exp: int) -> list[int]:
    res = [1, 0, 0, 0, 0, 0, 0, 0]
    b = list(base)
    e = exp
    while e > 0:
        if e & 1:
            res = _poly_mul_mod8(res, b)
        e >>= 1
        if e:
            b = _poly_mul_mod8(b, b)
    return res


def nonfull_vertex_poly_mod8(a: int, c: int) -> list[int]:
    """Exact polynomial `alpha(a, c; x) = x * ((1 + x^-1)^a + (1 + x^-1)^c - 1)` in `Z[x]/(x^8 - 1)`."""
    one_plus_inv = [1, 0, 0, 0, 0, 0, 0, 1]
    pa = _poly_pow_mod8(one_plus_inv, a)
    pc = _poly_pow_mod8(one_plus_inv, c)
    inner = [pa[i] + pc[i] - (1 if i == 0 else 0) for i in range(MOD8_ORDER)]
    return [inner[(i - 1) & 7] for i in range(MOD8_ORDER)]


def layered_to_full_mod8_histograms(
    layered_by_b: dict[int, Sequence[int]],
    a: int,
    c: int,
) -> dict[int, list[int]]:
    """Exact binomial inversion in `Z[x]/(x^8 - 1)` mapping `layeredOrdersFinset` -> `fullThreeLayerFinset`."""
    if not layered_by_b:
        return {}
    max_b = max(layered_by_b.keys())
    neg_alpha = [-v for v in nonfull_vertex_poly_mod8(a, c)]
    neg_alpha_pows: list[list[int]] = [[1, 0, 0, 0, 0, 0, 0, 0]]
    for _ in range(max_b):
        neg_alpha_pows.append(_poly_mul_mod8(neg_alpha_pows[-1], neg_alpha))

    full_by_b: dict[int, list[int]] = {}
    for b in range(0, max_b + 1):
        acc = [0] * MOD8_ORDER
        for k in range(0, b + 1):
            if k == 0 and 0 not in layered_by_b:
                lay_k = [0] * MOD8_ORDER
                lay_k[(a + c - a * c) & 7] = 1
            else:
                if k not in layered_by_b:
                    raise Map6GuardError(f"Missing layered histogram for ({a},{k},{c}) during binomial inversion.")
                lay_k = list(layered_by_b[k])
            coeff = math.comb(b, k)
            prod = _poly_mul_mod8(neg_alpha_pows[b - k], lay_k)
            for r in range(MOD8_ORDER):
                acc[r] += coeff * prod[r]
        if any(x < 0 for x in acc):
            raise Map6GuardError(f"Negative binomial-inverted full count for ({a},{b},{c}): {acc}.")
        expected_full = ((1 << a) - 1) ** b * ((1 << c) - 1) ** b
        if sum(acc) != expected_full:
            raise Map6GuardError(
                f"Inverted full count mismatch for ({a},{b},{c}): {sum(acc)} != {expected_full}."
            )
        full_by_b[b] = acc
    return full_by_b


def layered_to_full_pi_scalar(layered_pi_by_b: dict[int, int], a: int, c: int) -> dict[int, int]:
    """Exact scalar binomial inversion at `theta = pi` (`alpha(a, c; -1) = +1` for `a, c >= 1`)."""
    if a < 1 or c < 1:
        raise Map6GuardError(f"Expected a, c >= 1 for scalar pi inversion, got ({a}, {c}).")
    max_b = max(layered_pi_by_b.keys())
    full_by_b: dict[int, int] = {}
    for b in range(0, max_b + 1):
        acc = 0
        for k in range(0, b + 1):
            if k == 0 and 0 not in layered_pi_by_b:
                lay_k = 1 if ((a + c - a * c) % 2 == 0) else -1
            else:
                if k not in layered_pi_by_b:
                    raise Map6GuardError(f"Missing layered pi value for ({a},{k},{c}).")
                lay_k = layered_pi_by_b[k]
            sign = 1 if ((b - k) % 2 == 0) else -1
            acc += math.comb(b, k) * sign * lay_k
        expected_bound = ((1 << a) - 1) ** b * ((1 << c) - 1) ** b
        if abs(acc) > expected_bound:
            raise Map6GuardError(
                f"Scalar pi full value |{acc}| exceeds full count {expected_bound} for ({a},{b},{c})."
            )
        full_by_b[b] = acc
    return full_by_b


def eval_mod8_hist_at_key_couplings(
    counts8: Sequence[int],
    *,
    prec: int = 80,
) -> dict[str, dict[str, Any]]:
    """Evaluate exact mod-8 histogram at `theta in {0, pi/4, pi/2, 3*pi/4, pi}` in 80-digit Decimal."""
    if len(counts8) != MOD8_ORDER:
        raise Map6GuardError(f"Expected {MOD8_ORDER} bins, got {len(counts8)}.")
    getcontext().prec = prec + 10
    sqrt2 = Decimal(2).sqrt()
    inv_sqrt2 = Decimal(1) / sqrt2
    total_orders = sum(counts8)
    log2_total = math.log2(total_orders) if total_orders > 0 else 0.0

    c0, c1, c2, c3, c4, c5, c6, c7 = [int(x) for x in counts8]
    # Exact algebraic components
    z_pi = (c0 + c2 + c4 + c6) - (c1 + c3 + c5 + c7)
    pi2_re = (c0 + c4) - (c2 + c6)
    pi2_im = (c1 + c5) - (c3 + c7)
    z0, z1, z2, z3 = c0 - c4, c1 - c5, c2 - c6, c3 - c7

    def pack(
        name: str,
        j: int,
        re_d: Decimal,
        im_d: Decimal,
        extra: dict[str, Any],
    ) -> dict[str, Any]:
        getcontext().prec = prec + 10
        norm_sq = re_d * re_d + im_d * im_d
        abs_d = norm_sq.sqrt() if norm_sq > 0 else Decimal(0)
        if abs_d > 0:
            log2_abs = float(abs_d.log10()) / math.log10(2.0)
            log_share = (log2_abs / log2_total) if log2_total > 0 else None
        else:
            log2_abs = None
            log_share = None
        getcontext().prec = prec
        out: dict[str, Any] = {
            "coupling": name,
            "j": j,
            "re": f"{+re_d:.20e}",
            "im": f"{+im_d:.20e}",
            "abs": f"{+abs_d:.20e}",
            "log2_abs": round(log2_abs, 8) if log2_abs is not None else None,
            "log_share": round(log_share, 8) if log_share is not None else None,
        }
        out.update(extra)
        return out

    # theta = pi/4: zeta_8 = (1 + i)/sqrt(2), zeta_8^2 = i, zeta_8^3 = (-1 + i)/sqrt(2)
    pi4_re = Decimal(z0) + Decimal(z1 - z3) * inv_sqrt2
    pi4_im = Decimal(z2) + Decimal(z1 + z3) * inv_sqrt2
    # theta = 3*pi/4: zeta_8^3 = (-1 + i)/sqrt(2), zeta_8^6 = -i, zeta_8^9 = (1 + i)/sqrt(2)
    pi34_re = Decimal(z0) + Decimal(z3 - z1) * inv_sqrt2
    pi34_im = Decimal(-z2) + Decimal(z1 + z3) * inv_sqrt2

    return {
        "0": pack("0", 0, Decimal(total_orders), Decimal(0), {"exact_int": str(total_orders)}),
        "pi_over_4": pack(
            "pi/4", 8, pi4_re, pi4_im, {"exact_z_zeta8": [str(z0), str(z1), str(z2), str(z3)]}
        ),
        "pi_over_2": pack(
            "pi/2", 16, Decimal(pi2_re), Decimal(pi2_im), {"exact_gaussian_int": [str(pi2_re), str(pi2_im)]}
        ),
        "3pi_over_4": pack(
            "3pi/4", 24, pi34_re, pi34_im, {"exact_z_zeta8": [str(z0), str(z3), str(-z2), str(z1)]}
        ),
        "pi": pack("pi", 32, Decimal(z_pi), Decimal(0), {"exact_int": str(z_pi)}),
    }


def classify_coupling_trend(
    log_shares_by_n: dict[int, float],
    cancel_ratios_by_n: dict[int, float],
    n_max: int,
) -> dict[str, Any]:
    """Pre-registered trend classification (`MAP-6` plan Section 1.3)."""
    if n_max < 22:
        raise Map6GuardError(f"Trend classification requires n_max >= 22, got {n_max}.")
    for req_n in range(18, n_max + 1):
        if req_n not in log_shares_by_n:
            raise Map6GuardError(f"Missing log_share for n={req_n} in trend classification.")
    s20 = float(log_shares_by_n[20])
    s_end = float(log_shares_by_n[n_max])
    anchor_min = min(float(log_shares_by_n[n]) for n in (18, 19, 20))
    delta_s = s_end - s20

    xs = [float(n) for n in range(18, n_max + 1)]
    ys = [float(log_shares_by_n[n]) for n in range(18, n_max + 1)]
    x_bar = sum(xs) / len(xs)
    y_bar = sum(ys) / len(ys)
    num = sum((x - x_bar) * (y - y_bar) for x, y in zip(xs, ys))
    den = sum((x - x_bar) ** 2 for x in xs)
    slope = num / den

    new_ns = list(range(21, n_max + 1))
    new_cancels = [float(cancel_ratios_by_n[n]) for n in new_ns]
    if any(r < 0.0 or r > 1.0 + 1e-12 for r in new_cancels):
        raise Map6GuardError(f"Invalid cross-size cancel ratio outside [0, 1]: {new_cancels}")
    r_min = min(new_cancels)
    r_geom = math.exp(sum(math.log(max(r, 1e-300)) for r in new_cancels) / len(new_cancels))
    n_below_010 = sum(1 for r in new_cancels if r < STRONG_CANCEL_THRESHOLD)
    strong_cancel = (n_below_010 * 2 >= len(new_cancels)) and (r_geom < STRONG_CANCEL_THRESHOLD)

    if (
        delta_s <= TREND_FALLING_DELTA_MAX
        and slope <= TREND_FALLING_SLOPE_MAX
        and s_end < anchor_min - TREND_FALLING_BELOW_ANCHOR_MIN
    ):
        verdict = "KEEPS_FALLING"
    elif delta_s >= TREND_LEVEL_DELTA_MIN and slope >= TREND_LEVEL_SLOPE_MIN:
        if delta_s >= TREND_RISING_DELTA_MIN and slope >= TREND_RISING_SLOPE_MIN:
            verdict = "RISING"
        else:
            verdict = "LEVELS_OFF"
    else:
        verdict = "UNCLEAR"

    return {
        "n_max": n_max,
        "s_20": round(s20, 8),
        "s_n_max": round(s_end, 8),
        "anchor_min_18_20": round(anchor_min, 8),
        "delta_s_from_20": round(delta_s, 8),
        "ols_slope_18_to_n_max": round(slope, 8),
        "r_cancel_min_new": round(r_min, 6),
        "r_cancel_geom_new": round(r_geom, 6),
        "strong_cross_size_cancellation": strong_cancel,
        "verdict": verdict,
    }


def compute_canonical_k_layer_counts(max_n: int = 24, max_k: int = 6) -> dict[str, Any]:
    """Exact arbitrary-precision integer counts of `fullThreeLayerFinset(n)` (`L3_full`)
    and canonical adjacent-layer `k`-quasi-layer orders `Q_k(n)` (`k = 2..max_k`, `n = 1..max_n`)."""
    # Exact DP: dp[k][n][last] = sum over compositions (n_1..n_k) of n with n_k = last
    # of multinomial(n; n_1..n_k) * prod_{r=1}^{k-1} (2^{n_r} - 1)^{n_{r+1}}.
    # Using exponential generating function DP: divide by n! or keep exact integers via comb(n, last)!
    dp: dict[tuple[int, int, int], int] = {}
    for n1 in range(1, max_n + 1):
        dp[(1, n1, n1)] = 1
    for k in range(2, max_k + 1):
        for total in range(k, max_n + 1):
            for last in range(1, total - k + 2):
                prev_total = total - last
                acc = 0
                c_choose = math.comb(total, last)
                for prev_last in range(1, prev_total - (k - 1) + 2):
                    pv = dp.get((k - 1, prev_total, prev_last), 0)
                    if pv:
                        acc += pv * c_choose * (((1 << prev_last) - 1) ** last)
                if acc:
                    dp[(k, total, last)] = acc

    by_n: dict[str, Any] = {}
    crossovers: dict[str, int | None] = {f"Q{k}_lt_Q3": None for k in range(4, max_k + 1)}
    crossovers.update({f"Q{k}_lt_L3_full": None for k in range(4, max_k + 1)})

    for n in range(1, max_n + 1):
        l3_full = 0
        for a in range(1, n):
            for b in range(1, n - a):
                c = n - a - b
                if c >= 1:
                    mult = math.factorial(n) // (math.factorial(a) * math.factorial(b) * math.factorial(c))
                    l3_full += mult * (((1 << a) - 1) ** b) * (((1 << c) - 1) ** b)
        qk: dict[str, str] = {}
        qk_int: dict[int, int] = {}
        for k in range(2, max_k + 1):
            val = sum(dp.get((k, n, last), 0) for last in range(1, n + 1))
            qk[f"Q{k}"] = str(val)
            qk_int[k] = val
        ratios: dict[str, float | None] = {}
        q3 = qk_int[3]
        ratios["L3_full_over_Q3"] = round(l3_full / q3, 8) if q3 > 0 else None
        for k in range(4, max_k + 1):
            ratios[f"Q{k}_over_Q3"] = round(qk_int[k] / q3, 8) if q3 > 0 else None
            ratios[f"Q{k}_over_L3_full"] = round(qk_int[k] / l3_full, 8) if l3_full > 0 else None
            if n >= k and q3 > 0 and qk_int[k] < q3 and crossovers[f"Q{k}_lt_Q3"] is None:
                crossovers[f"Q{k}_lt_Q3"] = n
            if n >= k and l3_full > 0 and qk_int[k] < l3_full and crossovers[f"Q{k}_lt_L3_full"] is None:
                crossovers[f"Q{k}_lt_L3_full"] = n
        by_n[str(n)] = {
            "n": n,
            "L3_full": str(l3_full),
            "canonical_Qk": qk,
            "ratios": ratios,
        }
    return {"max_n": max_n, "max_k": max_k, "by_n": by_n, "first_crossover_n": crossovers}


# ---------------------------------------------------------------------------
# Completely Independent Pure-Python CPU Oracle (n <= 12, Zero Shared GPU/C/SOS Code)
# ---------------------------------------------------------------------------
def pure_python_cpu_oracle_mod8(a: int, b: int, c: int) -> list[int]:
    """Independent pure-Python exact mod-8 action histogram for `layeredOrdersFinset(a, b, c)`.

    Uses direct brute-force enumeration of all `2^(b*(a+c))` orders when `b*(a+c) <= 14`,
    and direct exact complex-ring / polynomial-ring evaluation in `Z[x]/(x^8 - 1)` directly
    from `bd4_interval_weight` (zero SOS transform, zero C helper, zero CRT primes!) for
    larger triples up to `n = 12`.
    """
    if a > c:
        a, c = c, a
    nb = 1 << b
    if b * (a + c) <= 14:
        hist = [0] * MOD8_ORDER
        for r_rows in itertools.product(range(nb), repeat=a):
            r_wt = sum(r.bit_count() for r in r_rows)
            for s_cols in itertools.product(range(nb), repeat=c):
                m_val = a + b + c - r_wt - sum(s.bit_count() for s in s_cols)
                for r in r_rows:
                    for s in s_cols:
                        m_val += bd4_interval_weight((r & s).bit_count())
                hist[m_val & 7] += 1
        verify_mod8_histogram(hist, a, b, c)
        return hist

    # Exact direct evaluation in Z[x]/(x^8 - 1) via capped-count DP (a <= 4) or direct rows (b <= 5)
    # Completely independent of C/PTX/CRT/SOS!
    if a <= 3:
        # Direct 5^a capped-count DP in Z[x]/(x^8 - 1) using FULL bd4_interval_weight(0..4)!
        n_states = 5 ** a
        p_cols = 1 << a
        pow5 = [5 ** j for j in range(a)]
        state_shift = [0] * n_states
        for st in range(n_states):
            tmp = st
            sh = 0
            for _ in range(a):
                sh = (sh + bd4_interval_weight(tmp % 5)) & 7
                tmp //= 5
            state_shift[st] = sh
        inc_u: list[list[int]] = [[] for _ in range(p_cols)]
        for u in range(1, p_cols):
            tbl = [0] * n_states
            for st in range(n_states):
                nst = st
                tmp = st
                for j in range(a):
                    d = tmp % 5
                    tmp //= 5
                    if ((u >> j) & 1) and d < 4:
                        nst += pow5[j]
                tbl[st] = nst
            inc_u[u] = tbl

        # Enumerate compositions of b into 2^a column types with multinomial multiplicity
        fact = [math.factorial(i) for i in range(b + 1)]
        total_poly = [0] * MOD8_ORDER
        one_plus_inv = [1, 0, 0, 0, 0, 0, 0, 1]

        def rec_comp(u: int, rem: int, m_list: list[int]) -> None:
            if u == p_cols - 1:
                m_list.append(rem)
                denom = 1
                r_wt = 0
                for uu, cnt in enumerate(m_list):
                    denom *= fact[cnt]
                    r_wt += cnt * uu.bit_count()
                mult = fact[b] // denom
                # Compute inner polynomial V in Z[x]/(x^8 - 1)
                dp: list[list[int]] = [[0] * MOD8_ORDER for _ in range(n_states)]
                dp[0] = _poly_pow_mod8(one_plus_inv, m_list[0])
                for uu in range(1, p_cols):
                    cnt = m_list[uu]
                    if cnt == 0:
                        continue
                    tbl = inc_u[uu]
                    for _ in range(cnt):
                        ndp = [row[:] for row in dp]
                        for st, poly in enumerate(dp):
                            if any(poly):
                                nst = tbl[st]
                                target = ndp[nst]
                                # Multiply by x^-1 (shift right by 7 mod 8)
                                for r in range(MOD8_ORDER):
                                    target[(r - 1) & 7] += poly[r]
                        dp = ndp
                v_poly = [0] * MOD8_ORDER
                for st, poly in enumerate(dp):
                    if any(poly):
                        sh = state_shift[st]
                        for r in range(MOD8_ORDER):
                            v_poly[(r + sh) & 7] += poly[r]
                vc = _poly_pow_mod8(v_poly, c)
                sh_tot = (a + b + c - r_wt) & 7
                for r in range(MOD8_ORDER):
                    total_poly[(r + sh_tot) & 7] += mult * vc[r]
                m_list.pop()
                return
            for v in range(rem + 1):
                m_list.append(v)
                rec_comp(u + 1, rem - v, m_list)
                m_list.pop()

        rec_comp(0, b, [])
        verify_mod8_histogram(total_poly, a, b, c)
        return total_poly

    # For a >= 4 and n <= 12, we always have b <= 4 (nb <= 16): enumerate multisets of `a` rows in 0..nb-1!
    fact_a = math.factorial(a)
    fact = [math.factorial(i) for i in range(a + 1)]
    w_shift = [[bd4_interval_weight((r & s).bit_count()) & 7 for s in range(nb)] for r in range(nb)]
    s_pc = [s.bit_count() for s in range(nb)]
    total_poly = [0] * MOD8_ORDER

    def rec_rows(r_idx: int, rem: int, mult_den: int, r_wt: int, s_shifts: list[int]) -> None:
        if rem == 0:
            mult = fact_a // mult_den
            v_poly = [0] * MOD8_ORDER
            for s in range(nb):
                v_poly[s_shifts[s]] += 1
            vc = _poly_pow_mod8(v_poly, c)
            sh_tot = (a + b + c - r_wt) & 7
            for idx in range(MOD8_ORDER):
                total_poly[(idx + sh_tot) & 7] += mult * vc[idx]
            return
        if r_idx == nb:
            return
        # Option 0: 0 copies of r_idx
        rec_rows(r_idx + 1, rem, mult_den, r_wt, s_shifts)
        # Option k = 1..rem copies of r_idx
        cur_shifts = s_shifts[:]
        ws = w_shift[r_idx]
        rpc = s_pc[r_idx]
        for k in range(1, rem + 1):
            cur_shifts = [(cur_shifts[s] + ws[s]) & 7 for s in range(nb)]
            rec_rows(r_idx + 1, rem - k, mult_den * fact[k], r_wt + k * rpc, cur_shifts)

    init_shifts = [(-s_pc[s]) & 7 for s in range(nb)]
    rec_rows(0, a, 1, 0, init_shifts)
    verify_mod8_histogram(total_poly, a, b, c)
    return total_poly


# ---------------------------------------------------------------------------
# Fail-Closed Pilot, Budget & Receipt Guards
# ---------------------------------------------------------------------------
def check_free_host_ram_gib(min_gib: float = MAP6_MIN_FREE_RAM_GIB) -> float:
    """Read `/proc/meminfo` MemAvailable and fail closed if below `min_gib` GiB."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return min_gib
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            avail_gib = int(parts[1]) / (1024.0 * 1024.0)
            if avail_gib < min_gib:
                raise Map6GuardError(
                    f"Available host RAM {avail_gib:.2f} GiB is below mandatory {min_gib:.2f} GiB floor."
                )
            return avail_gib
    raise Map6GuardError("Could not read MemAvailable from /proc/meminfo.")


def validate_map6_pilot_gate(pilot: dict[str, Any]) -> None:
    """Fail-closed validation of the MAP-6 pre-scaling pilot gate."""
    if not isinstance(pilot, dict):
        raise Map6GuardError("Pilot payload must be a dict.")
    if pilot.get("cpu_oracle_n3_to_n12_exact") is not True:
        raise Map6GuardError("Pilot failed independent CPU oracle parity on n=3..12.")
    if int(pilot.get("max_cpu_oracle_diff", -1)) != 0:
        raise Map6GuardError(f"Non-zero CPU oracle diff: {pilot.get('max_cpu_oracle_diff')!r}")
    if pilot.get("r6_parity_n3_to_n20_exact") is not True:
        raise Map6GuardError("Pilot failed Round-6 exact parity on n=3..20.")
    if int(pilot.get("max_r6_parity_diff", -1)) != 0:
        raise Map6GuardError(f"Non-zero Round-6 parity diff: {pilot.get('max_r6_parity_diff')!r}")
    if pilot.get("dual_engine_sos_vs_direct_exact") is not True:
        raise Map6GuardError("Pilot failed dual-engine SOS vs direct-matrix cross-check.")
    if int(pilot.get("max_dual_engine_diff", -1)) != 0:
        raise Map6GuardError(f"Non-zero dual-engine diff: {pilot.get('max_dual_engine_diff')!r}")
    if pilot.get("orbit_weight_checksums_verified") is not True:
        raise Map6GuardError("Pilot failed exact modular orbit-weight checksums.")
    proj = pilot.get("projected_n21_to_n22_s")
    if isinstance(proj, bool) or not isinstance(proj, (int, float)) or not math.isfinite(proj):
        raise Map6GuardError(f"Pilot missing finite projected_n21_to_n22_s: {proj!r}")
    if float(proj) <= 0.0 or float(proj) > MAP6_MAX_WALL_TIME_S:
        raise Map6GuardError(
            f"Pilot projected_n21_to_n22_s={proj} exceeds <= {MAP6_MAX_WALL_TIME_S}s ceiling."
        )


def validate_map6_receipt(receipt: dict[str, Any]) -> None:
    """Fail-closed validation of ALL 7 pre-registered MAP-6 receipt gates."""
    if not isinstance(receipt, dict):
        raise Map6GuardError("Receipt must be a JSON object.")
    if receipt.get("schema") != SCHEMA_MAP6_RECEIPT:
        raise Map6GuardError(f"Unexpected MAP-6 receipt schema: {receipt.get('schema')!r}")
    if receipt.get("kernel_authority") != KERNEL_AUTHORITY:
        raise Map6GuardError(f"kernel_authority must be 0, got {receipt.get('kernel_authority')!r}")
    if receipt.get("epistemic_label") != EPISTEMIC_LABEL:
        raise Map6GuardError(
            f"epistemic_label must be {EPISTEMIC_LABEL!r}, got {receipt.get('epistemic_label')!r}"
        )
    if float(receipt.get("cloud_cu_spent", -1.0)) != 0.0:
        raise Map6GuardError(f"cloud_cu_spent must be 0.0, got {receipt.get('cloud_cu_spent')!r}")
    if not str(receipt.get("plan_commit", "")).strip():
        raise Map6GuardError("Receipt must record non-empty plan_commit.")
    wall_s = receipt.get("wall_time_s")
    if isinstance(wall_s, bool) or not isinstance(wall_s, (int, float)) or not math.isfinite(wall_s):
        raise Map6GuardError(f"Receipt missing finite wall_time_s: {wall_s!r}")
    if float(wall_s) < 0.0 or float(wall_s) > MAP6_MAX_WALL_TIME_S:
        raise Map6GuardError(
            f"Receipt wall_time_s={wall_s} exceeds <= {MAP6_MAX_WALL_TIME_S}s wall-clock ceiling."
        )
    for flag in (
        "check_primes_verified",
        "orbit_weight_checksums_verified",
        "mod8_histograms_and_inversion_verified",
        "cpu_oracle_n3_to_n12_verified",
        "r6_parity_n3_to_n20_verified",
        "dual_engine_parity_verified",
    ):
        if receipt.get(flag) is not True:
            raise Map6GuardError(f"Receipt gate {flag} is not True.")
    for diff_key in ("max_cpu_oracle_diff", "max_r6_parity_diff", "max_dual_engine_diff"):
        if int(receipt.get(diff_key, -1)) != 0:
            raise Map6GuardError(f"Receipt {diff_key} must be 0, got {receipt.get(diff_key)!r}")
    n_max = receipt.get("n_max_all3_completed")
    if isinstance(n_max, bool) or not isinstance(n_max, int) or n_max < 21 or n_max > MAX_N_SUPPORTED:
        raise Map6GuardError(f"Receipt n_max_all3_completed must be in [21, {MAX_N_SUPPORTED}], got {n_max!r}")
    serialized = json.dumps(receipt, sort_keys=True)
    assert_zero_pii(serialized, context="map6_layered_order_receipt")


# ---------------------------------------------------------------------------
# Pure PTX 8.0 Exact Cyclotomic `int32` SOS + 30-Bit Barrett GPU Kernels
# ---------------------------------------------------------------------------
def _ptx_barrett_mul(dst: str, a: str, b: str, p: str, mu: str) -> str:
    """Emit exact 7-instruction Barrett modular multiplication `(a * b) mod p` for `0 <= a, b < p < 2^30`."""
    return (
        f"    mul.wide.u32 %rd_bx, {a}, {b};\n"
        f"    shl.b64 %rd_bx4, %rd_bx, 2;\n"
        f"    mul.hi.u64 %rd_bq, %rd_bx4, {mu};\n"
        f"    mul.lo.u64 %rd_bqp, %rd_bq, {p};\n"
        f"    sub.u64 %rd_br, %rd_bx, %rd_bqp;\n"
        f"    setp.ge.u64 %p_bm, %rd_br, {p};\n"
        f"    @%p_bm sub.u64 %rd_br, %rd_br, {p};\n"
        f"    cvt.u32.u64 {dst}, %rd_br;\n"
    )


def _ptx_barrett_pow(dst: str, base_reg: str, exp_reg: str, p: str, mu: str, lbl: str) -> str:
    """Emit exact binary exponentiation `base^exp mod p` (`exp >= 1`) using Barrett multiplication."""
    return (
        f"    mov.u32 {dst}, 1;\n"
        f"    mov.u32 %r_pb, {base_reg};\n"
        f"    mov.u32 %r_pe, {exp_reg};\n"
        f"{lbl}_LOOP:\n"
        f"    setp.eq.u32 %p_pe, %r_pe, 0;\n"
        f"    @%p_pe bra {lbl}_DONE;\n"
        f"    and.b32 %r_pbit, %r_pe, 1;\n"
        f"    setp.eq.u32 %p_pe, %r_pbit, 0;\n"
        f"    @%p_pe bra {lbl}_SKIP;\n"
        + _ptx_barrett_mul(dst, dst, "%r_pb", p, mu)
        + f"{lbl}_SKIP:\n"
        f"    shr.u32 %r_pe, %r_pe, 1;\n"
        f"    setp.eq.u32 %p_pe, %r_pe, 0;\n"
        f"    @%p_pe bra {lbl}_DONE;\n"
        + _ptx_barrett_mul("%r_pb", "%r_pb", "%r_pb", p, mu)
        + f"    bra {lbl}_LOOP;\n"
        f"{lbl}_DONE:\n"
    )


def _ptx_sos_inplace(sG_ptr: str, b_reg: str, half_nb_reg: str, tid_reg: str, bdim_reg: str, lbl: str) -> str:
    """Emit exact in-place `b`-stage Sum-Over-Subsets butterfly on `int32 sG[nb]` in shared memory."""
    return f"""
    mov.u32 %r_sj, 0;
{lbl}_STAGE:
    setp.ge.u32 %p_s0, %r_sj, {b_reg};
    @%p_s0 bra {lbl}_DONE;
    mov.u32 %r_sbit, 1;
    shl.b32 %r_sbit, %r_sbit, %r_sj;
    sub.u32 %r_slomask, %r_sbit, 1;
    add.u32 %r_sj1, %r_sj, 1;
    mov.u32 %r_sidx, {tid_reg};
{lbl}_INNER:
    setp.ge.u32 %p_s1, %r_sidx, {half_nb_reg};
    @%p_s1 bra {lbl}_NEXT;
    shr.u32 %r_shi, %r_sidx, %r_sj;
    shl.b32 %r_shi, %r_shi, %r_sj1;
    and.b32 %r_slo, %r_sidx, %r_slomask;
    or.b32 %r_slo, %r_shi, %r_slo;
    or.b32 %r_shi, %r_slo, %r_sbit;
    mul.wide.u32 %rd_sp0, %r_slo, 4;
    add.u64 %rd_sp0, {sG_ptr}, %rd_sp0;
    ld.shared.s32 %r_sv0, [%rd_sp0];
    mul.wide.u32 %rd_sp1, %r_shi, 4;
    add.u64 %rd_sp1, {sG_ptr}, %rd_sp1;
    ld.shared.s32 %r_sv1, [%rd_sp1];
    add.s32 %r_sv1, %r_sv1, %r_sv0;
    st.shared.s32 [%rd_sp1], %r_sv1;
    add.u32 %r_sidx, %r_sidx, {bdim_reg};
    bra {lbl}_INNER;
{lbl}_NEXT:
    bar.sync 0;
    add.u32 %r_sj, %r_sj, 1;
    bra {lbl}_STAGE;
{lbl}_DONE:
"""


def _ptx_block_reduce_u64(val_reg: str, sRed_ptr: str, tid_reg: str, bdim_reg: str, lbl: str) -> str:
    """Reduce `val_reg` (u64) across CTA of power-of-2 size `bdim_reg <= 256` into thread 0."""
    return f"""
    mul.wide.u32 %rd_rp, {tid_reg}, 8;
    add.u64 %rd_rp, {sRed_ptr}, %rd_rp;
    st.shared.u64 [%rd_rp], {val_reg};
    bar.sync 0;
    shr.u32 %r_rst, {bdim_reg}, 1;
{lbl}_LOOP:
    setp.eq.u32 %p_rd, %r_rst, 0;
    @%p_rd bra {lbl}_DONE;
    setp.lt.u32 %p_rd, {tid_reg}, %r_rst;
    @!%p_rd bra {lbl}_SYNC;
    add.u32 %r_ro, {tid_reg}, %r_rst;
    mul.wide.u32 %rd_rq, %r_ro, 8;
    add.u64 %rd_rq, {sRed_ptr}, %rd_rq;
    ld.shared.u64 %rd_rt, [%rd_rq];
    ld.shared.u64 {val_reg}, [%rd_rp];
    add.u64 {val_reg}, {val_reg}, %rd_rt;
    st.shared.u64 [%rd_rp], {val_reg};
{lbl}_SYNC:
    bar.sync 0;
    shr.u32 %r_rst, %r_rst, 1;
    bra {lbl}_LOOP;
{lbl}_DONE:
    setp.eq.u32 %p_rd, {tid_reg}, 0;
    @%p_rd ld.shared.u64 {val_reg}, [{sRed_ptr}];
"""


def _ptx_block_reduce_s32(val_reg: str, sRed_ptr: str, tid_reg: str, bdim_reg: str, lbl: str) -> str:
    """Reduce `val_reg` (s32) across CTA of power-of-2 size `bdim_reg <= 256` and broadcast to all threads."""
    return f"""
    mul.wide.u32 %rd_rp, {tid_reg}, 4;
    add.u64 %rd_rp, {sRed_ptr}, %rd_rp;
    st.shared.s32 [%rd_rp], {val_reg};
    bar.sync 0;
    shr.u32 %r_rst, {bdim_reg}, 1;
{lbl}_LOOP:
    setp.eq.u32 %p_rd, %r_rst, 0;
    @%p_rd bra {lbl}_DONE;
    setp.lt.u32 %p_rd, {tid_reg}, %r_rst;
    @!%p_rd bra {lbl}_SYNC;
    add.u32 %r_ro, {tid_reg}, %r_rst;
    mul.wide.u32 %rd_rq, %r_ro, 4;
    add.u64 %rd_rq, {sRed_ptr}, %rd_rq;
    ld.shared.s32 %r_rt, [%rd_rq];
    ld.shared.s32 {val_reg}, [%rd_rp];
    add.s32 {val_reg}, {val_reg}, %r_rt;
    st.shared.s32 [%rd_rp], {val_reg};
{lbl}_SYNC:
    bar.sync 0;
    shr.u32 %r_rst, %r_rst, 1;
    bra {lbl}_LOOP;
{lbl}_DONE:
    ld.shared.s32 {val_reg}, [{sRed_ptr}];
    bar.sync 0;
"""


def build_map6_ptx_source() -> str:
    """Generate the complete PTX 8.0 module for MAP-6 exact cyclotomic SOS + direct-matrix verification."""
    # Dynamic shared memory layout in `sos_all3_shared`:
    #   sRed:  2048 bytes (256 * u64)  [offset 0]
    #   sRows:   64 bytes (16 * u32)   [offset 2048]
    #   sG:   nb * 4 bytes (int32)     [offset 2112]
    #   sV0:  nb * 2 bytes (int16)     [offset 2112 + 4*nb]  (used when do_all3 != 0)
    #   sV1:  nb * 2 bytes (int16)     [offset 2112 + 6*nb]
    #   sV2:  nb * 2 bytes (int16)     [offset 2112 + 8*nb]
    #   sE:   nb * 1 byte  (uint8)     [offset 2112 + 10*nb] (or 2112 + 4*nb if pi_only)
    # Total for all3: 2112 + 11*nb bytes -> b=12: 47,168 B (< 48 KB!); b=13: 92,224 B (< 99 KB opt-in!).
    # Total for pi_only: 2112 + 5*nb bytes -> b=13: 43,072 B (< 48 KB!).
    red_sumf_pi = _ptx_block_reduce_s32("%r_sf0", "%rd_sRed", "%r_tid", "%r_bdim", "SF_PI")
    sos_pi = _ptx_sos_inplace("%rd_sG", "%r_b", "%r_half", "%r_tid", "%r_bdim", "SOS_PI")
    pow_pi = _ptx_barrett_pow("%r_vp", "%r_vm", "%r_c0", "%rd_p", "%rd_mu", "POW_PI")
    mul_pi_next = _ptx_barrett_mul("%r_vp", "%r_vp", "%r_vm", "%rd_p", "%rd_mu")
    red_pi_c = _ptx_block_reduce_u64("%rd_acc0", "%rd_sRed", "%r_tid", "%r_bdim", "RED_PI")
    mul_pi_wt = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_ow", "%rd_p", "%rd_mu")

    red_sumf_x = _ptx_block_reduce_s32("%r_sf0", "%rd_sRed", "%r_tid", "%r_bdim", "SF_X")
    red_sumf_y = _ptx_block_reduce_s32("%r_sf1", "%rd_sRed", "%r_tid", "%r_bdim", "SF_Y")
    sos_x = _ptx_sos_inplace("%rd_sG", "%r_b", "%r_half", "%r_tid", "%r_bdim", "SOS_X")
    sos_y = _ptx_sos_inplace("%rd_sG", "%r_b", "%r_half", "%r_tid", "%r_bdim", "SOS_Y")
    mul_iy = _ptx_barrett_mul("%r_iy", "%r_iv", "%r_vy_m", "%rd_p", "%rd_mu")
    pow_p2a = _ptx_barrett_pow("%r_vp0", "%r_u0", "%r_c0", "%rd_p", "%rd_mu", "POW_P2A")
    pow_p2b = _ptx_barrett_pow("%r_vp1", "%r_u1", "%r_c0", "%rd_p", "%rd_mu", "POW_P2B")
    mul_p2a_q = _ptx_barrett_mul("%r_t0", "%r_vp0", "%r_qi0", "%rd_p", "%rd_mu")
    mul_p2b_q = _ptx_barrett_mul("%r_t1", "%r_vp1", "%r_qi1", "%rd_p", "%rd_mu")
    mul_p2a_n = _ptx_barrett_mul("%r_vp0", "%r_vp0", "%r_u0", "%rd_p", "%rd_mu")
    mul_p2b_n = _ptx_barrett_mul("%r_vp1", "%r_vp1", "%r_u1", "%rd_p", "%rd_mu")
    red_p2a = _ptx_block_reduce_u64("%rd_acc0", "%rd_sRed", "%r_tid", "%r_bdim", "RED_P2A")
    red_p2b = _ptx_block_reduce_u64("%rd_acc1", "%rd_sRed", "%r_tid", "%r_bdim", "RED_P2B")
    mul_p2a_rw = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_rw0", "%rd_p", "%rd_mu")
    mul_p2a_ow = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_ow", "%rd_p", "%rd_mu")
    mul_p2b_rw = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_rw1", "%rd_p", "%rd_mu")
    mul_p2b_ow = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_ow", "%rd_p", "%rd_mu")

    red_sumf_z0 = _ptx_block_reduce_s32("%r_sf0", "%rd_sRed", "%r_tid", "%r_bdim", "SF_Z0")
    red_sumf_z1 = _ptx_block_reduce_s32("%r_sf1", "%rd_sRed", "%r_tid", "%r_bdim", "SF_Z1")
    red_sumf_z2 = _ptx_block_reduce_s32("%r_sf2", "%rd_sRed", "%r_tid", "%r_bdim", "SF_Z2")
    red_sumf_z3 = _ptx_block_reduce_s32("%r_sf3", "%rd_sRed", "%r_tid", "%r_bdim", "SF_Z3")
    sos_z = _ptx_sos_inplace("%rd_sG", "%r_b", "%r_half", "%r_tid", "%r_bdim", "SOS_Z")
    mul_z2i = _ptx_barrett_mul("%r_z2i", "%r_iv", "%r_v2m", "%rd_p", "%rd_mu")
    mul_z1w = _ptx_barrett_mul("%r_z1w", "%r_w8", "%r_v1m", "%rd_p", "%rd_mu")
    mul_z3w3 = _ptx_barrett_mul("%r_z3w3", "%r_w3", "%r_v3m", "%rd_p", "%rd_mu")
    mul_ze = _ptx_barrett_mul("%r_ze", "%r_iv", "%r_zdiff", "%rd_p", "%rd_mu")

    pow_p4_0 = _ptx_barrett_pow("%r_vp0", "%r_u0", "%r_c0", "%rd_p", "%rd_mu", "POW_P40")
    pow_p4_1 = _ptx_barrett_pow("%r_vp1", "%r_u1", "%r_c0", "%rd_p", "%rd_mu", "POW_P41")
    pow_p4_2 = _ptx_barrett_pow("%r_vp2", "%r_u2", "%r_c0", "%rd_p", "%rd_mu", "POW_P42")
    pow_p4_3 = _ptx_barrett_pow("%r_vp3", "%r_u3", "%r_c0", "%rd_p", "%rd_mu", "POW_P43")
    mul_p4_q0 = _ptx_barrett_mul("%r_t0", "%r_vp0", "%r_qi0", "%rd_p", "%rd_mu")
    mul_p4_q1 = _ptx_barrett_mul("%r_t1", "%r_vp1", "%r_qi1", "%rd_p", "%rd_mu")
    mul_p4_q2 = _ptx_barrett_mul("%r_t2", "%r_vp2", "%r_qi2", "%rd_p", "%rd_mu")
    mul_p4_q3 = _ptx_barrett_mul("%r_t3", "%r_vp3", "%r_qi3", "%rd_p", "%rd_mu")
    mul_p4_n0 = _ptx_barrett_mul("%r_vp0", "%r_vp0", "%r_u0", "%rd_p", "%rd_mu")
    mul_p4_n1 = _ptx_barrett_mul("%r_vp1", "%r_vp1", "%r_u1", "%rd_p", "%rd_mu")
    mul_p4_n2 = _ptx_barrett_mul("%r_vp2", "%r_vp2", "%r_u2", "%rd_p", "%rd_mu")
    mul_p4_n3 = _ptx_barrett_mul("%r_vp3", "%r_vp3", "%r_u3", "%rd_p", "%rd_mu")
    red_p4_0 = _ptx_block_reduce_u64("%rd_acc0", "%rd_sRed", "%r_tid", "%r_bdim", "RED_P40")
    red_p4_1 = _ptx_block_reduce_u64("%rd_acc1", "%rd_sRed", "%r_tid", "%r_bdim", "RED_P41")
    red_p4_2 = _ptx_block_reduce_u64("%rd_acc2", "%rd_sRed", "%r_tid", "%r_bdim", "RED_P42")
    red_p4_3 = _ptx_block_reduce_u64("%rd_acc3", "%rd_sRed", "%r_tid", "%r_bdim", "RED_P43")
    mul_p4_rw0 = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_rw0", "%rd_p", "%rd_mu")
    mul_p4_ow0 = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_ow", "%rd_p", "%rd_mu")
    mul_p4_rw1 = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_rw1", "%rd_p", "%rd_mu")
    mul_p4_ow1 = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_ow", "%rd_p", "%rd_mu")
    mul_p4_rw2 = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_rw2", "%rd_p", "%rd_mu")
    mul_p4_ow2 = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_ow", "%rd_p", "%rd_mu")
    mul_p4_rw3 = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_rw3", "%rd_p", "%rd_mu")
    mul_p4_ow3 = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_ow", "%rd_p", "%rd_mu")

    # Direct-matrix reference kernel helpers (zero SOS transform!)
    pow_dm = _ptx_barrett_pow("%r_vp", "%r_vm", "%r_c0", "%rd_p", "%rd_mu", "POW_DM")
    mul_dm_q = _ptx_barrett_mul("%r_t0", "%r_vp", "%r_qi0", "%rd_p", "%rd_mu")
    mul_dm_n = _ptx_barrett_mul("%r_vp", "%r_vp", "%r_vm", "%rd_p", "%rd_mu")
    red_dm = _ptx_block_reduce_u64("%rd_acc0", "%rd_sRed", "%r_tid", "%r_bdim", "RED_DM")
    mul_dm_rw = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_rw0", "%rd_p", "%rd_mu")
    mul_dm_ow = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_ow", "%rd_p", "%rd_mu")

    # Large-b global-memory SOS reduction helpers (for b in {14, 15, 16})
    pow_lg_pi = _ptx_barrett_pow("%r_vp", "%r_vm", "%r_c0", "%rd_p", "%rd_mu", "POW_LGPI")
    mul_lg_pi_n = _ptx_barrett_mul("%r_vp", "%r_vp", "%r_vm", "%rd_p", "%rd_mu")
    red_lg_pi = _ptx_block_reduce_u64("%rd_acc0", "%rd_sRed", "%r_tid", "%r_bdim", "RED_LGPI")
    mul_lg_pi_ow = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_ow", "%rd_p", "%rd_mu")

    mul_lg_iy = _ptx_barrett_mul("%r_iy", "%r_iv", "%r_vy_m", "%rd_p", "%rd_mu")
    pow_lg_p2a = _ptx_barrett_pow("%r_vp0", "%r_u0", "%r_c0", "%rd_p", "%rd_mu", "POW_LGP2A")
    pow_lg_p2b = _ptx_barrett_pow("%r_vp1", "%r_u1", "%r_c0", "%rd_p", "%rd_mu", "POW_LGP2B")
    mul_lg_p2a_q = _ptx_barrett_mul("%r_t0", "%r_vp0", "%r_qi0", "%rd_p", "%rd_mu")
    mul_lg_p2b_q = _ptx_barrett_mul("%r_t1", "%r_vp1", "%r_qi1", "%rd_p", "%rd_mu")
    mul_lg_p2a_n = _ptx_barrett_mul("%r_vp0", "%r_vp0", "%r_u0", "%rd_p", "%rd_mu")
    mul_lg_p2b_n = _ptx_barrett_mul("%r_vp1", "%r_vp1", "%r_u1", "%rd_p", "%rd_mu")
    red_lg_p2a = _ptx_block_reduce_u64("%rd_acc0", "%rd_sRed", "%r_tid", "%r_bdim", "RED_LGP2A")
    red_lg_p2b = _ptx_block_reduce_u64("%rd_acc1", "%rd_sRed", "%r_tid", "%r_bdim", "RED_LGP2B")
    mul_lg_p2a_rw = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_rw0", "%rd_p", "%rd_mu")
    mul_lg_p2a_ow = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_ow", "%rd_p", "%rd_mu")
    mul_lg_p2b_rw = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_rw1", "%rd_p", "%rd_mu")
    mul_lg_p2b_ow = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_ow", "%rd_p", "%rd_mu")

    mul_lg_z2i = _ptx_barrett_mul("%r_z2i", "%r_iv", "%r_v2m", "%rd_p", "%rd_mu")
    mul_lg_z1w = _ptx_barrett_mul("%r_z1w", "%r_w8", "%r_v1m", "%rd_p", "%rd_mu")
    mul_lg_z3w3 = _ptx_barrett_mul("%r_z3w3", "%r_w3", "%r_v3m", "%rd_p", "%rd_mu")
    mul_lg_ze = _ptx_barrett_mul("%r_ze", "%r_iv", "%r_zdiff", "%rd_p", "%rd_mu")
    pow_lg_p40 = _ptx_barrett_pow("%r_vp0", "%r_u0", "%r_c0", "%rd_p", "%rd_mu", "POW_LGP40")
    pow_lg_p41 = _ptx_barrett_pow("%r_vp1", "%r_u1", "%r_c0", "%rd_p", "%rd_mu", "POW_LGP41")
    pow_lg_p42 = _ptx_barrett_pow("%r_vp2", "%r_u2", "%r_c0", "%rd_p", "%rd_mu", "POW_LGP42")
    pow_lg_p43 = _ptx_barrett_pow("%r_vp3", "%r_u3", "%r_c0", "%rd_p", "%rd_mu", "POW_LGP43")
    mul_lg_p4q0 = _ptx_barrett_mul("%r_t0", "%r_vp0", "%r_qi0", "%rd_p", "%rd_mu")
    mul_lg_p4q1 = _ptx_barrett_mul("%r_t1", "%r_vp1", "%r_qi1", "%rd_p", "%rd_mu")
    mul_lg_p4q2 = _ptx_barrett_mul("%r_t2", "%r_vp2", "%r_qi2", "%rd_p", "%rd_mu")
    mul_lg_p4q3 = _ptx_barrett_mul("%r_t3", "%r_vp3", "%r_qi3", "%rd_p", "%rd_mu")
    mul_lg_p4n0 = _ptx_barrett_mul("%r_vp0", "%r_vp0", "%r_u0", "%rd_p", "%rd_mu")
    mul_lg_p4n1 = _ptx_barrett_mul("%r_vp1", "%r_vp1", "%r_u1", "%rd_p", "%rd_mu")
    mul_lg_p4n2 = _ptx_barrett_mul("%r_vp2", "%r_vp2", "%r_u2", "%rd_p", "%rd_mu")
    mul_lg_p4n3 = _ptx_barrett_mul("%r_vp3", "%r_vp3", "%r_u3", "%rd_p", "%rd_mu")
    red_lg_p40 = _ptx_block_reduce_u64("%rd_acc0", "%rd_sRed", "%r_tid", "%r_bdim", "RED_LGP40")
    red_lg_p41 = _ptx_block_reduce_u64("%rd_acc1", "%rd_sRed", "%r_tid", "%r_bdim", "RED_LGP41")
    red_lg_p42 = _ptx_block_reduce_u64("%rd_acc2", "%rd_sRed", "%r_tid", "%r_bdim", "RED_LGP42")
    red_lg_p43 = _ptx_barrett_mul  # unused marker
    red_lg_p43_blk = _ptx_block_reduce_u64("%rd_acc3", "%rd_sRed", "%r_tid", "%r_bdim", "RED_LGP43")
    mul_lg_p4rw0 = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_rw0", "%rd_p", "%rd_mu")
    mul_lg_p4ow0 = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_ow", "%rd_p", "%rd_mu")
    mul_lg_p4rw1 = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_rw1", "%rd_p", "%rd_mu")
    mul_lg_p4ow1 = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_ow", "%rd_p", "%rd_mu")
    mul_lg_p4rw2 = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_rw2", "%rd_p", "%rd_mu")
    mul_lg_p4ow2 = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_ow", "%rd_p", "%rd_mu")
    mul_lg_p4rw3 = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_rw3", "%rd_p", "%rd_mu")
    mul_lg_p4ow3 = _ptx_barrett_mul("%r_fin", "%r_fin", "%r_ow", "%rd_p", "%rd_mu")

    return f"""
.version 8.0
.target sm_80
.address_size 64

// ---------------------------------------------------------------------------
// Kernel 1: Exact Shared-Memory Cyclotomic int32 SOS + 7-Prime 30-Bit Barrett
// Supports b in [1, 13], any a_sub in [1, 12], any consecutive c0..c0+nc-1 (1 <= nc <= 4),
// and either mode=0 (theta=pi only) or mode=1 (all 3 couplings pi, pi/2, pi/4 -> 7 roots).
// Grid: (n_orbs, 1, 1), Block: (block_x, 1, 1) where block_x in {{32, 64, 128, 256}}.
// Prime tables (per prime pi = 0..6):
//   p_primes[7] (u64), p_mus[7] (u64), p_w8[7] (u32), p_iv[7] (u32), p_w3[7] (u32),
//   p_qinv[7 * 7 * 8] (u32): qinv[pi, root, k] = q_root^(-k) mod p_pi
// Output:
//   p_out[nc * 7 * 7] (u64, indexed as ((ci * 7 + pi) * 7 + root)) via atom.global.add.u64
// ---------------------------------------------------------------------------
.extern .shared .align 16 .u8 smem[];

.visible .entry sos_all3_shared(
    .param .u64 p_rows,
    .param .u64 p_orb_wt,
    .param .u64 p_primes,
    .param .u64 p_mus,
    .param .u64 p_w8,
    .param .u64 p_iv,
    .param .u64 p_w3,
    .param .u64 p_qinv,
    .param .u32 p_n_orbs,
    .param .u32 p_a_sub,
    .param .u32 p_b,
    .param .u32 p_c0,
    .param .u32 p_nc,
    .param .u32 p_do_all3,
    .param .u64 p_out
)
{{
    .reg .pred %p<12>, %p_bm, %p_pe, %p_s0, %p_s1, %p_rd;
    .reg .u32 %r_orb, %r_tid, %r_bdim, %r_asub, %r_b, %r_nb, %r_half, %r_maskall;
    .reg .u32 %r_c0, %r_nc, %r_all3, %r_prows, %r_i, %r_j, %r_s, %r_t, %r_r, %r_nb2;
    .reg .u32 %r_rm, %r_pc, %r_e, %r_ej, %r_bit, %r_ch, %r_pi, %r_ci, %r_p32;
    .reg .u32 %r_sj, %r_sbit, %r_slomask, %r_sj1, %r_sidx, %r_slo, %r_shi;
    .reg .u32 %r_rst, %r_ro, %r_pb, %r_pe, %r_pbit;
    .reg .u32 %r_ow, %r_w8, %r_iv, %r_w3, %r_vm, %r_vp, %r_vp0, %r_vp1, %r_vp2, %r_vp3;
    .reg .u32 %r_u0, %r_u1, %r_u2, %r_u3, %r_t0, %r_t1, %r_t2, %r_t3;
    .reg .u32 %r_qi0, %r_qi1, %r_qi2, %r_qi3, %r_rw0, %r_rw1, %r_rw2, %r_rw3;
    .reg .u32 %r_vx_m, %r_vy_m, %r_iy, %r_v0m, %r_v1m, %r_v2m, %r_v3m;
    .reg .u32 %r_z2i, %r_z1w, %r_z3w3, %r_zdiff, %r_ze, %r_za, %r_zb, %r_zc;
    .reg .u32 %r_fin, %r_qoff, %r_ooff;
    .reg .s32 %r_sv0, %r_sv1, %r_rt, %r_sf0, %r_sf1, %r_sf2, %r_sf3;
    .reg .s32 %r_f0, %r_f1, %r_f2, %r_f3, %r_up0, %r_up1, %r_up2, %r_up3;
    .reg .s32 %r_u0s, %r_u1s, %r_u2s, %r_u3s, %r_gv, %r_val, %r_vx, %r_vy;
    .reg .s32 %r_v0s, %r_v1s, %r_v2s, %r_v3s, %r_tmp_s;
    .reg .u64 %rd_sRed, %rd_sRows, %rd_sG, %rd_sV0, %rd_sV1, %rd_sV2, %rd_sE;
    .reg .u64 %rd_p, %rd_mu, %rd_ptr, %rd_off, %rd_qinv, %rd_out;
    .reg .u64 %rd_bx, %rd_bx4, %rd_bq, %rd_bqp, %rd_br, %rd_sp0, %rd_sp1, %rd_rp, %rd_rq, %rd_rt;
    .reg .u64 %rd_acc0, %rd_acc1, %rd_acc2, %rd_acc3, %rd_tmp;
    .reg .u64 %rd_c0_a0, %rd_c1_a0, %rd_c2_a0, %rd_c3_a0;
    .reg .u64 %rd_c0_a1, %rd_c1_a1, %rd_c2_a1, %rd_c3_a1;
    .reg .u64 %rd_c0_a2, %rd_c1_a2, %rd_c2_a2, %rd_c3_a2;
    .reg .u64 %rd_c0_a3, %rd_c1_a3, %rd_c2_a3, %rd_c3_a3;

    mov.u32 %r_orb, %ctaid.x;
    ld.param.u32 %r_i, [p_n_orbs];
    setp.ge.u32 %p0, %r_orb, %r_i;
    @%p0 bra KERN_EXIT;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_bdim, %ntid.x;
    ld.param.u32 %r_asub, [p_a_sub];
    ld.param.u32 %r_b, [p_b];
    ld.param.u32 %r_c0, [p_c0];
    ld.param.u32 %r_nc, [p_nc];
    ld.param.u32 %r_all3, [p_do_all3];
    ld.param.u64 %rd_qinv, [p_qinv];
    ld.param.u64 %rd_out, [p_out];

    mov.u32 %r_nb, 1;
    shl.b32 %r_nb, %r_nb, %r_b;
    shr.u32 %r_half, %r_nb, 1;
    sub.u32 %r_maskall, %r_nb, 1;

    // Partition dynamic shared memory
    mov.u64 %rd_sRed, smem;
    add.u64 %rd_sRows, %rd_sRed, 2048;
    add.u64 %rd_sG, %rd_sRed, 2112;
    mul.wide.u32 %rd_off, %r_nb, 4;
    add.u64 %rd_sV0, %rd_sG, %rd_off;
    mul.wide.u32 %rd_off, %r_nb, 2;
    add.u64 %rd_sV1, %rd_sV0, %rd_off;
    add.u64 %rd_sV2, %rd_sV1, %rd_off;
    setp.eq.u32 %p0, %r_all3, 0;
    @%p0 mov.u64 %rd_sE, %rd_sV0;
    @!%p0 add.u64 %rd_sE, %rd_sV2, %rd_off;

    // Load orbit rows (uint16 -> uint32) into sRows[0..a_sub-1]
    setp.lt.u32 %p0, %r_tid, %r_asub;
    @!%p0 bra SKIP_ROW_LOAD;
    ld.param.u64 %rd_ptr, [p_rows];
    mul.lo.u32 %r_i, %r_orb, %r_asub;
    add.u32 %r_i, %r_i, %r_tid;
    mul.wide.u32 %rd_off, %r_i, 2;
    add.u64 %rd_ptr, %rd_ptr, %rd_off;
    ld.global.u16 %r_rm, [%rd_ptr];
    mul.wide.u32 %rd_off, %r_tid, 4;
    add.u64 %rd_ptr, %rd_sRows, %rd_off;
    st.shared.u32 [%rd_ptr], %r_rm;
SKIP_ROW_LOAD:
    bar.sync 0;

    // Compute P_rows = (sum_i popc(r_i)) & 7 in every thread
    mov.u32 %r_prows, 0;
    mov.u32 %r_i, 0;
PROWS_LOOP:
    setp.ge.u32 %p0, %r_i, %r_asub;
    @%p0 bra PROWS_DONE;
    mul.wide.u32 %rd_off, %r_i, 4;
    add.u64 %rd_ptr, %rd_sRows, %rd_off;
    ld.shared.u32 %r_rm, [%rd_ptr];
    popc.b32 %r_pc, %r_rm;
    add.u32 %r_prows, %r_prows, %r_pc;
    add.u32 %r_i, %r_i, 1;
    bra PROWS_LOOP;
PROWS_DONE:
    and.b32 %r_prows, %r_prows, 7;

    // Step A: Compute e(s) in 0..7 for all s in 0..nb-1 -> sE[s]
    mov.u32 %r_s, %r_tid;
COMP_E_LOOP:
    setp.ge.u32 %p0, %r_s, %r_nb;
    @%p0 bra COMP_E_DONE;
    popc.b32 %r_pc, %r_s;
    sub.u32 %r_e, 0, %r_pc;
    mov.u32 %r_i, 0;
COMP_E_INNER:
    setp.ge.u32 %p1, %r_i, %r_asub;
    @%p1 bra COMP_E_STORE;
    mul.wide.u32 %rd_off, %r_i, 4;
    add.u64 %rd_ptr, %rd_sRows, %rd_off;
    ld.shared.u32 %r_rm, [%rd_ptr];
    and.b32 %r_rm, %r_rm, %r_s;
    popc.b32 %r_pc, %r_rm;
    setp.eq.u32 %p2, %r_pc, 0;
    @%p2 sub.u32 %r_e, %r_e, 1;
    setp.eq.u32 %p2, %r_pc, 1;
    @%p2 add.u32 %r_e, %r_e, 1;
    add.u32 %r_i, %r_i, 1;
    bra COMP_E_INNER;
COMP_E_STORE:
    and.b32 %r_e, %r_e, 7;
    cvt.u64.u32 %rd_off, %r_s;
    add.u64 %rd_ptr, %rd_sE, %rd_off;
    st.shared.u8 [%rd_ptr], %r_e;
    add.u32 %r_s, %r_s, %r_bdim;
    bra COMP_E_LOOP;
COMP_E_DONE:
    bar.sync 0;

    // =======================================================================
    // PART 1: theta = pi (q = -1, 1 channel, root index 0)
    // f_pi(s) = +1 if (e(s) & 1) == 0 else -1
    // g_pi(t) = (1 - popc(t)) * f_pi(t) + sum_{{j not in t}} f_pi(t | 1<<j)
    // v_pi(r) = sum_f - 2 * SOS(g_pi)[~r]
    // =======================================================================
    mov.s32 %r_sf0, 0;
    mov.u32 %r_t, %r_tid;
PI_BUILD_LOOP:
    setp.ge.u32 %p0, %r_t, %r_nb;
    @%p0 bra PI_BUILD_DONE;
    cvt.u64.u32 %rd_off, %r_t;
    add.u64 %rd_ptr, %rd_sE, %rd_off;
    ld.shared.u8 %r_e, [%rd_ptr];
    and.b32 %r_e, %r_e, 1;
    setp.eq.u32 %p1, %r_e, 0;
    selp.s32 %r_f0, 1, -1, %p1;
    add.s32 %r_sf0, %r_sf0, %r_f0;

    popc.b32 %r_pc, %r_t;
    sub.s32 %r_gv, 1, %r_pc;
    mul.lo.s32 %r_gv, %r_gv, %r_f0;

    mov.u32 %r_j, 0;
PI_UP_LOOP:
    setp.ge.u32 %p1, %r_j, %r_b;
    @%p1 bra PI_STORE_G;
    mov.u32 %r_bit, 1;
    shl.b32 %r_bit, %r_bit, %r_j;
    and.b32 %r_rm, %r_t, %r_bit;
    setp.ne.u32 %p2, %r_rm, 0;
    @%p2 bra PI_UP_NEXT;
    or.b32 %r_rm, %r_t, %r_bit;
    cvt.u64.u32 %rd_off, %r_rm;
    add.u64 %rd_ptr, %rd_sE, %rd_off;
    ld.shared.u8 %r_ej, [%rd_ptr];
    and.b32 %r_ej, %r_ej, 1;
    setp.eq.u32 %p2, %r_ej, 0;
    selp.s32 %r_tmp_s, 1, -1, %p2;
    add.s32 %r_gv, %r_gv, %r_tmp_s;
PI_UP_NEXT:
    add.u32 %r_j, %r_j, 1;
    bra PI_UP_LOOP;
PI_STORE_G:
    mul.wide.u32 %rd_off, %r_t, 4;
    add.u64 %rd_ptr, %rd_sG, %rd_off;
    st.shared.s32 [%rd_ptr], %r_gv;
    add.u32 %r_t, %r_t, %r_bdim;
    bra PI_BUILD_LOOP;
PI_BUILD_DONE:
    bar.sync 0;
{red_sumf_pi}
{sos_pi}

    // Reduce theta=pi across all 7 primes and c0..c0+nc-1
    mov.u32 %r_pi, 0;
PI_PRIME_LOOP:
    setp.ge.u32 %p0, %r_pi, 7;
    @%p0 bra PI_PRIMES_DONE;
    mul.wide.u32 %rd_off, %r_pi, 8;
    ld.param.u64 %rd_ptr, [p_primes]; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u64 %rd_p, [%rd_ptr];
    ld.param.u64 %rd_ptr, [p_mus];    add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u64 %rd_mu, [%rd_ptr];
    cvt.u32.u64 %r_p32, %rd_p;

    mov.u64 %rd_c0_a0, 0; mov.u64 %rd_c1_a0, 0; mov.u64 %rd_c2_a0, 0; mov.u64 %rd_c3_a0, 0;

    mov.u32 %r_r, %r_tid;
PI_R_LOOP:
    setp.ge.u32 %p1, %r_r, %r_nb;
    @%p1 bra PI_R_DONE;
    xor.b32 %r_rm, %r_maskall, %r_r;
    mul.wide.u32 %rd_off, %r_rm, 4;
    add.u64 %rd_ptr, %rd_sG, %rd_off;
    ld.shared.s32 %r_gv, [%rd_ptr];
    shl.b32 %r_gv, %r_gv, 1;
    sub.s32 %r_val, %r_sf0, %r_gv;
    setp.lt.s32 %p2, %r_val, 0;
    @%p2 add.s32 %r_val, %r_val, %r_p32;
    mov.u32 %r_vm, %r_val;
{pow_pi}
    popc.b32 %r_pc, %r_r;
    and.b32 %r_pc, %r_pc, 1;
    setp.ne.u32 %p3, %r_pc, 0;
    // ci = 0
    mov.u32 %r_t0, %r_vp;
    setp.ne.u32 %p2, %r_t0, 0;
    and.pred %p2, %p2, %p3;
    @%p2 sub.u32 %r_t0, %r_p32, %r_t0;
    cvt.u64.u32 %rd_tmp, %r_t0;
    add.u64 %rd_c0_a0, %rd_c0_a0, %rd_tmp;
    // ci = 1
    setp.lt.u32 %p2, 1, %r_nc;
    @!%p2 bra PI_R_NEXT;
{mul_pi_next}
    mov.u32 %r_t0, %r_vp;
    setp.ne.u32 %p2, %r_t0, 0;
    and.pred %p2, %p2, %p3;
    @%p2 sub.u32 %r_t0, %r_p32, %r_t0;
    cvt.u64.u32 %rd_tmp, %r_t0;
    add.u64 %rd_c1_a0, %rd_c1_a0, %rd_tmp;
    // ci = 2
    setp.lt.u32 %p2, 2, %r_nc;
    @!%p2 bra PI_R_NEXT;
{mul_pi_next}
    mov.u32 %r_t0, %r_vp;
    setp.ne.u32 %p2, %r_t0, 0;
    and.pred %p2, %p2, %p3;
    @%p2 sub.u32 %r_t0, %r_p32, %r_t0;
    cvt.u64.u32 %rd_tmp, %r_t0;
    add.u64 %rd_c2_a0, %rd_c2_a0, %rd_tmp;
    // ci = 3
    setp.lt.u32 %p2, 3, %r_nc;
    @!%p2 bra PI_R_NEXT;
{mul_pi_next}
    mov.u32 %r_t0, %r_vp;
    setp.ne.u32 %p2, %r_t0, 0;
    and.pred %p2, %p2, %p3;
    @%p2 sub.u32 %r_t0, %r_p32, %r_t0;
    cvt.u64.u32 %rd_tmp, %r_t0;
    add.u64 %rd_c3_a0, %rd_c3_a0, %rd_tmp;
PI_R_NEXT:
    add.u32 %r_r, %r_r, %r_bdim;
    bra PI_R_LOOP;
PI_R_DONE:
    // Load orb_wt[orb * 7 + pi]
    ld.param.u64 %rd_ptr, [p_orb_wt];
    mul.lo.u32 %r_i, %r_orb, 7;
    add.u32 %r_i, %r_i, %r_pi;
    mul.wide.u32 %rd_off, %r_i, 4;
    add.u64 %rd_ptr, %rd_ptr, %rd_off;
    ld.global.u32 %r_ow, [%rd_ptr];
    // Apply (-1)^P_rows to orb_wt
    and.b32 %r_rm, %r_prows, 1;
    setp.ne.u32 %p2, %r_rm, 0;
    setp.ne.u32 %p3, %r_ow, 0;
    and.pred %p2, %p2, %p3;
    @%p2 sub.u32 %r_ow, %r_p32, %r_ow;

    mov.u32 %r_ci, 0;
PI_C_OUT:
    setp.ge.u32 %p1, %r_ci, %r_nc;
    @%p1 bra PI_NEXT_PRIME;
    setp.eq.u32 %p2, %r_ci, 0; @%p2 mov.u64 %rd_acc0, %rd_c0_a0;
    setp.eq.u32 %p2, %r_ci, 1; @%p2 mov.u64 %rd_acc0, %rd_c1_a0;
    setp.eq.u32 %p2, %r_ci, 2; @%p2 mov.u64 %rd_acc0, %rd_c2_a0;
    setp.eq.u32 %p2, %r_ci, 3; @%p2 mov.u64 %rd_acc0, %rd_c3_a0;
{red_pi_c}
    setp.eq.u32 %p2, %r_tid, 0;
    @!%p2 bra PI_C_NEXT;
    rem.u64 %rd_acc0, %rd_acc0, %rd_p;
    cvt.u32.u64 %r_fin, %rd_acc0;
{mul_pi_wt}
    mul.lo.u32 %r_ooff, %r_ci, 7;
    add.u32 %r_ooff, %r_ooff, %r_pi;
    mul.lo.u32 %r_ooff, %r_ooff, 7;
    // root = 0
    mul.wide.u32 %rd_off, %r_ooff, 8;
    add.u64 %rd_ptr, %rd_out, %rd_off;
    cvt.u64.u32 %rd_tmp, %r_fin;
    atom.global.add.u64 %rd_tmp, [%rd_ptr], %rd_tmp;
PI_C_NEXT:
    bar.sync 0;
    add.u32 %r_ci, %r_ci, 1;
    bra PI_C_OUT;
PI_NEXT_PRIME:
    add.u32 %r_pi, %r_pi, 1;
    bra PI_PRIME_LOOP;
PI_PRIMES_DONE:

    setp.eq.u32 %p0, %r_all3, 0;
    @%p0 bra KERN_EXIT;

    // =======================================================================
    // PART 2: theta = pi/2 (q = i, 2 channels (x, y), roots 1 (+I) and 2 (-I))
    // f_x = +1 (e%4==0), -1 (e%4==2), 0 otherwise
    // f_y = +1 (e%4==1), -1 (e%4==3), 0 otherwise
    // g_x = (-f_x + f_y) + (-U_x - U_y),  g_y = (-f_x - f_y) + (U_x - U_y)
    // =======================================================================
    // Pass 2A: Build g_x in sG, compute sum_fx and sum_fy, run SOS -> store v_x in sV0 (int16)
    mov.s32 %r_sf0, 0;
    mov.s32 %r_sf1, 0;
    mov.u32 %r_t, %r_tid;
P2X_BUILD:
    setp.ge.u32 %p0, %r_t, %r_nb;
    @%p0 bra P2X_BUILD_DONE;
    cvt.u64.u32 %rd_off, %r_t;
    add.u64 %rd_ptr, %rd_sE, %rd_off;
    ld.shared.u8 %r_e, [%rd_ptr];
    and.b32 %r_e, %r_e, 3;
    mov.s32 %r_f0, 0; mov.s32 %r_f1, 0;
    setp.eq.u32 %p1, %r_e, 0; @%p1 mov.s32 %r_f0, 1;
    setp.eq.u32 %p1, %r_e, 2; @%p1 mov.s32 %r_f0, -1;
    setp.eq.u32 %p1, %r_e, 1; @%p1 mov.s32 %r_f1, 1;
    setp.eq.u32 %p1, %r_e, 3; @%p1 mov.s32 %r_f1, -1;
    add.s32 %r_sf0, %r_sf0, %r_f0;
    add.s32 %r_sf1, %r_sf1, %r_f1;

    mov.s32 %r_up0, 0; mov.s32 %r_up1, 0;
    mov.u32 %r_j, 0;
P2X_UP:
    setp.ge.u32 %p1, %r_j, %r_b;
    @%p1 bra P2X_STORE;
    mov.u32 %r_bit, 1;
    shl.b32 %r_bit, %r_bit, %r_j;
    and.b32 %r_rm, %r_t, %r_bit;
    setp.ne.u32 %p2, %r_rm, 0;
    @%p2 bra P2X_UP_N;
    or.b32 %r_rm, %r_t, %r_bit;
    cvt.u64.u32 %rd_off, %r_rm;
    add.u64 %rd_ptr, %rd_sE, %rd_off;
    ld.shared.u8 %r_ej, [%rd_ptr];
    and.b32 %r_ej, %r_ej, 3;
    setp.eq.u32 %p2, %r_ej, 0; @%p2 add.s32 %r_up0, %r_up0, 1;
    setp.eq.u32 %p2, %r_ej, 2; @%p2 sub.s32 %r_up0, %r_up0, 1;
    setp.eq.u32 %p2, %r_ej, 1; @%p2 add.s32 %r_up1, %r_up1, 1;
    setp.eq.u32 %p2, %r_ej, 3; @%p2 sub.s32 %r_up1, %r_up1, 1;
P2X_UP_N:
    add.u32 %r_j, %r_j, 1;
    bra P2X_UP;
P2X_STORE:
    popc.b32 %r_pc, %r_t;
    mul.lo.s32 %r_tmp_s, %r_pc, %r_f0;
    sub.s32 %r_u0s, %r_up0, %r_tmp_s;
    mul.lo.s32 %r_tmp_s, %r_pc, %r_f1;
    sub.s32 %r_u1s, %r_up1, %r_tmp_s;
    // g_x = -f0 + f1 - U0 - U1
    sub.s32 %r_gv, %r_f1, %r_f0;
    sub.s32 %r_gv, %r_gv, %r_u0s;
    sub.s32 %r_gv, %r_gv, %r_u1s;
    mul.wide.u32 %rd_off, %r_t, 4;
    add.u64 %rd_ptr, %rd_sG, %rd_off;
    st.shared.s32 [%rd_ptr], %r_gv;
    add.u32 %r_t, %r_t, %r_bdim;
    bra P2X_BUILD;
P2X_BUILD_DONE:
    bar.sync 0;
{red_sumf_x}
{red_sumf_y}
{sos_x}
    // Save v_x(r) = sf0 + sG[~r] into sV0[r] (int16)
    mov.u32 %r_r, %r_tid;
P2X_SAVE:
    setp.ge.u32 %p0, %r_r, %r_nb;
    @%p0 bra P2X_SAVE_DONE;
    xor.b32 %r_rm, %r_maskall, %r_r;
    mul.wide.u32 %rd_off, %r_rm, 4;
    add.u64 %rd_ptr, %rd_sG, %rd_off;
    ld.shared.s32 %r_gv, [%rd_ptr];
    add.s32 %r_gv, %r_gv, %r_sf0;
    mul.wide.u32 %rd_off, %r_r, 2;
    add.u64 %rd_ptr, %rd_sV0, %rd_off;
    st.shared.s16 [%rd_ptr], %r_gv;
    add.u32 %r_r, %r_r, %r_bdim;
    bra P2X_SAVE;
P2X_SAVE_DONE:
    bar.sync 0;

    // Pass 2B: Build g_y in sG, run SOS -> v_y(r) = sf1 + sG[~r]
    mov.u32 %r_t, %r_tid;
P2Y_BUILD:
    setp.ge.u32 %p0, %r_t, %r_nb;
    @%p0 bra P2Y_BUILD_DONE;
    cvt.u64.u32 %rd_off, %r_t;
    add.u64 %rd_ptr, %rd_sE, %rd_off;
    ld.shared.u8 %r_e, [%rd_ptr];
    and.b32 %r_e, %r_e, 3;
    mov.s32 %r_f0, 0; mov.s32 %r_f1, 0;
    setp.eq.u32 %p1, %r_e, 0; @%p1 mov.s32 %r_f0, 1;
    setp.eq.u32 %p1, %r_e, 2; @%p1 mov.s32 %r_f0, -1;
    setp.eq.u32 %p1, %r_e, 1; @%p1 mov.s32 %r_f1, 1;
    setp.eq.u32 %p1, %r_e, 3; @%p1 mov.s32 %r_f1, -1;
    mov.s32 %r_up0, 0; mov.s32 %r_up1, 0;
    mov.u32 %r_j, 0;
P2Y_UP:
    setp.ge.u32 %p1, %r_j, %r_b;
    @%p1 bra P2Y_STORE;
    mov.u32 %r_bit, 1;
    shl.b32 %r_bit, %r_bit, %r_j;
    and.b32 %r_rm, %r_t, %r_bit;
    setp.ne.u32 %p2, %r_rm, 0;
    @%p2 bra P2Y_UP_N;
    or.b32 %r_rm, %r_t, %r_bit;
    cvt.u64.u32 %rd_off, %r_rm;
    add.u64 %rd_ptr, %rd_sE, %rd_off;
    ld.shared.u8 %r_ej, [%rd_ptr];
    and.b32 %r_ej, %r_ej, 3;
    setp.eq.u32 %p2, %r_ej, 0; @%p2 add.s32 %r_up0, %r_up0, 1;
    setp.eq.u32 %p2, %r_ej, 2; @%p2 sub.s32 %r_up0, %r_up0, 1;
    setp.eq.u32 %p2, %r_ej, 1; @%p2 add.s32 %r_up1, %r_up1, 1;
    setp.eq.u32 %p2, %r_ej, 3; @%p2 sub.s32 %r_up1, %r_up1, 1;
P2Y_UP_N:
    add.u32 %r_j, %r_j, 1;
    bra P2Y_UP;
P2Y_STORE:
    popc.b32 %r_pc, %r_t;
    mul.lo.s32 %r_tmp_s, %r_pc, %r_f0;
    sub.s32 %r_u0s, %r_up0, %r_tmp_s;
    mul.lo.s32 %r_tmp_s, %r_pc, %r_f1;
    sub.s32 %r_u1s, %r_up1, %r_tmp_s;
    // g_y = -f0 - f1 + U0 - U1
    sub.s32 %r_gv, %r_u0s, %r_u1s;
    sub.s32 %r_gv, %r_gv, %r_f0;
    sub.s32 %r_gv, %r_gv, %r_f1;
    mul.wide.u32 %rd_off, %r_t, 4;
    add.u64 %rd_ptr, %rd_sG, %rd_off;
    st.shared.s32 [%rd_ptr], %r_gv;
    add.u32 %r_t, %r_t, %r_bdim;
    bra P2Y_BUILD;
P2Y_BUILD_DONE:
    bar.sync 0;
{sos_y}

    // Reduce theta=pi/2 (roots 1=+I, 2=-I) across 7 primes
    mov.u32 %r_pi, 0;
P2_PRIME_LOOP:
    setp.ge.u32 %p0, %r_pi, 7;
    @%p0 bra P2_PRIMES_DONE;
    mul.wide.u32 %rd_off, %r_pi, 8;
    ld.param.u64 %rd_ptr, [p_primes]; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u64 %rd_p, [%rd_ptr];
    ld.param.u64 %rd_ptr, [p_mus];    add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u64 %rd_mu, [%rd_ptr];
    cvt.u32.u64 %r_p32, %rd_p;
    mul.wide.u32 %rd_off, %r_pi, 4;
    ld.param.u64 %rd_ptr, [p_iv]; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u32 %r_iv, [%rd_ptr];

    mov.u64 %rd_c0_a0, 0; mov.u64 %rd_c1_a0, 0; mov.u64 %rd_c2_a0, 0; mov.u64 %rd_c3_a0, 0;
    mov.u64 %rd_c0_a1, 0; mov.u64 %rd_c1_a1, 0; mov.u64 %rd_c2_a1, 0; mov.u64 %rd_c3_a1, 0;

    // qinv base for this prime: pi * 56 (7 roots * 8)
    mul.lo.u32 %r_qoff, %r_pi, 56;

    mov.u32 %r_r, %r_tid;
P2_R_LOOP:
    setp.ge.u32 %p1, %r_r, %r_nb;
    @%p1 bra P2_R_DONE;
    mul.wide.u32 %rd_off, %r_r, 2;
    add.u64 %rd_ptr, %rd_sV0, %rd_off;
    ld.shared.s16 %r_vx, [%rd_ptr];
    xor.b32 %r_rm, %r_maskall, %r_r;
    mul.wide.u32 %rd_off, %r_rm, 4;
    add.u64 %rd_ptr, %rd_sG, %rd_off;
    ld.shared.s32 %r_vy, [%rd_ptr];
    add.s32 %r_vy, %r_vy, %r_sf1;

    setp.lt.s32 %p2, %r_vx, 0; @%p2 add.s32 %r_vx, %r_vx, %r_p32;
    mov.u32 %r_vx_m, %r_vx;
    setp.lt.s32 %p2, %r_vy, 0; @%p2 add.s32 %r_vy, %r_vy, %r_p32;
    mov.u32 %r_vy_m, %r_vy;
{mul_iy}
    add.u32 %r_u0, %r_vx_m, %r_iy;
    setp.ge.u32 %p2, %r_u0, %r_p32; @%p2 sub.u32 %r_u0, %r_u0, %r_p32;
    add.u32 %r_u1, %r_vx_m, %r_p32;
    sub.u32 %r_u1, %r_u1, %r_iy;
    setp.ge.u32 %p2, %r_u1, %r_p32; @%p2 sub.u32 %r_u1, %r_u1, %r_p32;

    popc.b32 %r_pc, %r_r;
    and.b32 %r_pc, %r_pc, 7;
    // Load qi0 = qinv[pi, root=1, pc], qi1 = qinv[pi, root=2, pc]
    add.u32 %r_i, %r_qoff, 8; add.u32 %r_i, %r_i, %r_pc;
    mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_qi0, [%rd_ptr];
    add.u32 %r_i, %r_qoff, 16; add.u32 %r_i, %r_i, %r_pc;
    mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_qi1, [%rd_ptr];

{pow_p2a}
{pow_p2b}
    // ci = 0
{mul_p2a_q}
{mul_p2b_q}
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c0_a0, %rd_c0_a0, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t1; add.u64 %rd_c0_a1, %rd_c0_a1, %rd_tmp;
    // ci = 1
    setp.lt.u32 %p2, 1, %r_nc; @!%p2 bra P2_R_NEXT;
{mul_p2a_n}
{mul_p2b_n}
{mul_p2a_q}
{mul_p2b_q}
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c1_a0, %rd_c1_a0, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t1; add.u64 %rd_c1_a1, %rd_c1_a1, %rd_tmp;
    // ci = 2
    setp.lt.u32 %p2, 2, %r_nc; @!%p2 bra P2_R_NEXT;
{mul_p2a_n}
{mul_p2b_n}
{mul_p2a_q}
{mul_p2b_q}
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c2_a0, %rd_c2_a0, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t1; add.u64 %rd_c2_a1, %rd_c2_a1, %rd_tmp;
    // ci = 3
    setp.lt.u32 %p2, 3, %r_nc; @!%p2 bra P2_R_NEXT;
{mul_p2a_n}
{mul_p2b_n}
{mul_p2a_q}
{mul_p2b_q}
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c3_a0, %rd_c3_a0, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t1; add.u64 %rd_c3_a1, %rd_c3_a1, %rd_tmp;
P2_R_NEXT:
    add.u32 %r_r, %r_r, %r_bdim;
    bra P2_R_LOOP;
P2_R_DONE:
    ld.param.u64 %rd_ptr, [p_orb_wt];
    mul.lo.u32 %r_i, %r_orb, 7; add.u32 %r_i, %r_i, %r_pi;
    mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u32 %r_ow, [%rd_ptr];
    add.u32 %r_i, %r_qoff, 8; add.u32 %r_i, %r_i, %r_prows;
    mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_rw0, [%rd_ptr];
    add.u32 %r_i, %r_qoff, 16; add.u32 %r_i, %r_i, %r_prows;
    mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_rw1, [%rd_ptr];

    mov.u32 %r_ci, 0;
P2_C_OUT:
    setp.ge.u32 %p1, %r_ci, %r_nc; @!%p1 bra P2_C_BODY;
    bra P2_NEXT_PRIME;
P2_C_BODY:
    setp.eq.u32 %p2, %r_ci, 0; @%p2 mov.u64 %rd_acc0, %rd_c0_a0; @%p2 mov.u64 %rd_acc1, %rd_c0_a1;
    setp.eq.u32 %p2, %r_ci, 1; @%p2 mov.u64 %rd_acc0, %rd_c1_a0; @%p2 mov.u64 %rd_acc1, %rd_c1_a1;
    setp.eq.u32 %p2, %r_ci, 2; @%p2 mov.u64 %rd_acc0, %rd_c2_a0; @%p2 mov.u64 %rd_acc1, %rd_c2_a1;
    setp.eq.u32 %p2, %r_ci, 3; @%p2 mov.u64 %rd_acc0, %rd_c3_a0; @%p2 mov.u64 %rd_acc1, %rd_c3_a1;
{red_p2a}
{red_p2b}
    setp.eq.u32 %p2, %r_tid, 0; @!%p2 bra P2_C_NEXT;
    rem.u64 %rd_acc0, %rd_acc0, %rd_p; cvt.u32.u64 %r_fin, %rd_acc0;
{mul_p2a_rw}
{mul_p2a_ow}
    mul.lo.u32 %r_ooff, %r_ci, 7; add.u32 %r_ooff, %r_ooff, %r_pi; mul.lo.u32 %r_ooff, %r_ooff, 7;
    add.u32 %r_i, %r_ooff, 1;
    mul.wide.u32 %rd_off, %r_i, 8; add.u64 %rd_ptr, %rd_out, %rd_off;
    cvt.u64.u32 %rd_tmp, %r_fin; atom.global.add.u64 %rd_tmp, [%rd_ptr], %rd_tmp;

    rem.u64 %rd_acc1, %rd_acc1, %rd_p; cvt.u32.u64 %r_fin, %rd_acc1;
{mul_p2b_rw}
{mul_p2b_ow}
    add.u32 %r_i, %r_ooff, 2;
    mul.wide.u32 %rd_off, %r_i, 8; add.u64 %rd_ptr, %rd_out, %rd_off;
    cvt.u64.u32 %rd_tmp, %r_fin; atom.global.add.u64 %rd_tmp, [%rd_ptr], %rd_tmp;
P2_C_NEXT:
    bar.sync 0;
    add.u32 %r_ci, %r_ci, 1;
    bra P2_C_OUT;
P2_NEXT_PRIME:
    add.u32 %r_pi, %r_pi, 1;
    bra P2_PRIME_LOOP;
P2_PRIMES_DONE:

    // =======================================================================
    // PART 3: theta = pi/4 (q = zeta_8, 4 channels z0..z3, roots 3..6 = w, w^3, w^5, w^7)
    // (q^-1 - 1) f = (f1-f0, f2-f1, f3-f2, -f0-f3)
    // (q - 1) U    = (-U3-U0, U0-U1, U1-U2, U2-U3)
    // =======================================================================
    // Compute sum_f for all 4 channels once
    mov.s32 %r_sf0, 0; mov.s32 %r_sf1, 0; mov.s32 %r_sf2, 0; mov.s32 %r_sf3, 0;
    mov.u32 %r_s, %r_tid;
P4_SF_LOOP:
    setp.ge.u32 %p0, %r_s, %r_nb;
    @%p0 bra P4_SF_DONE;
    cvt.u64.u32 %rd_off, %r_s; add.u64 %rd_ptr, %rd_sE, %rd_off; ld.shared.u8 %r_e, [%rd_ptr];
    setp.eq.u32 %p1, %r_e, 0; @%p1 add.s32 %r_sf0, %r_sf0, 1;
    setp.eq.u32 %p1, %r_e, 4; @%p1 sub.s32 %r_sf0, %r_sf0, 1;
    setp.eq.u32 %p1, %r_e, 1; @%p1 add.s32 %r_sf1, %r_sf1, 1;
    setp.eq.u32 %p1, %r_e, 5; @%p1 sub.s32 %r_sf1, %r_sf1, 1;
    setp.eq.u32 %p1, %r_e, 2; @%p1 add.s32 %r_sf2, %r_sf2, 1;
    setp.eq.u32 %p1, %r_e, 6; @%p1 sub.s32 %r_sf2, %r_sf2, 1;
    setp.eq.u32 %p1, %r_e, 3; @%p1 add.s32 %r_sf3, %r_sf3, 1;
    setp.eq.u32 %p1, %r_e, 7; @%p1 sub.s32 %r_sf3, %r_sf3, 1;
    add.u32 %r_s, %r_s, %r_bdim;
    bra P4_SF_LOOP;
P4_SF_DONE:
    bar.sync 0;
{red_sumf_z0}
{red_sumf_z1}
{red_sumf_z2}
{red_sumf_z3}

    // Run 4 sequential SOS channels ch = 0, 1, 2, 3 (saving ch 0,1,2 -> sV0,sV1,sV2; ch 3 stays in sG)
    mov.u32 %r_ch, 0;
P4_CH_LOOP:
    setp.ge.u32 %p0, %r_ch, 4;
    @%p0 bra P4_CH_DONE;
    mov.u32 %r_t, %r_tid;
P4_BUILD_LOOP:
    setp.ge.u32 %p1, %r_t, %r_nb;
    @%p1 bra P4_BUILD_DONE;
    cvt.u64.u32 %rd_off, %r_t; add.u64 %rd_ptr, %rd_sE, %rd_off; ld.shared.u8 %r_e, [%rd_ptr];
    mov.s32 %r_f0, 0; mov.s32 %r_f1, 0; mov.s32 %r_f2, 0; mov.s32 %r_f3, 0;
    setp.eq.u32 %p2, %r_e, 0; @%p2 mov.s32 %r_f0, 1;
    setp.eq.u32 %p2, %r_e, 4; @%p2 mov.s32 %r_f0, -1;
    setp.eq.u32 %p2, %r_e, 1; @%p2 mov.s32 %r_f1, 1;
    setp.eq.u32 %p2, %r_e, 5; @%p2 mov.s32 %r_f1, -1;
    setp.eq.u32 %p2, %r_e, 2; @%p2 mov.s32 %r_f2, 1;
    setp.eq.u32 %p2, %r_e, 6; @%p2 mov.s32 %r_f2, -1;
    setp.eq.u32 %p2, %r_e, 3; @%p2 mov.s32 %r_f3, 1;
    setp.eq.u32 %p2, %r_e, 7; @%p2 mov.s32 %r_f3, -1;

    mov.s32 %r_up0, 0; mov.s32 %r_up1, 0; mov.s32 %r_up2, 0; mov.s32 %r_up3, 0;
    mov.u32 %r_j, 0;
P4_UP_LOOP:
    setp.ge.u32 %p2, %r_j, %r_b;
    @%p2 bra P4_UP_DONE;
    mov.u32 %r_bit, 1; shl.b32 %r_bit, %r_bit, %r_j;
    and.b32 %r_rm, %r_t, %r_bit;
    setp.ne.u32 %p3, %r_rm, 0;
    @%p3 bra P4_UP_N;
    or.b32 %r_rm, %r_t, %r_bit;
    cvt.u64.u32 %rd_off, %r_rm; add.u64 %rd_ptr, %rd_sE, %rd_off; ld.shared.u8 %r_ej, [%rd_ptr];
    setp.eq.u32 %p3, %r_ej, 0; @%p3 add.s32 %r_up0, %r_up0, 1;
    setp.eq.u32 %p3, %r_ej, 4; @%p3 sub.s32 %r_up0, %r_up0, 1;
    setp.eq.u32 %p3, %r_ej, 1; @%p3 add.s32 %r_up1, %r_up1, 1;
    setp.eq.u32 %p3, %r_ej, 5; @%p3 sub.s32 %r_up1, %r_up1, 1;
    setp.eq.u32 %p3, %r_ej, 2; @%p3 add.s32 %r_up2, %r_up2, 1;
    setp.eq.u32 %p3, %r_ej, 6; @%p3 sub.s32 %r_up2, %r_up2, 1;
    setp.eq.u32 %p3, %r_ej, 3; @%p3 add.s32 %r_up3, %r_up3, 1;
    setp.eq.u32 %p3, %r_ej, 7; @%p3 sub.s32 %r_up3, %r_up3, 1;
P4_UP_N:
    add.u32 %r_j, %r_j, 1;
    bra P4_UP_LOOP;
P4_UP_DONE:
    popc.b32 %r_pc, %r_t;
    mul.lo.s32 %r_tmp_s, %r_pc, %r_f0; sub.s32 %r_u0s, %r_up0, %r_tmp_s;
    mul.lo.s32 %r_tmp_s, %r_pc, %r_f1; sub.s32 %r_u1s, %r_up1, %r_tmp_s;
    mul.lo.s32 %r_tmp_s, %r_pc, %r_f2; sub.s32 %r_u2s, %r_up2, %r_tmp_s;
    mul.lo.s32 %r_tmp_s, %r_pc, %r_f3; sub.s32 %r_u3s, %r_up3, %r_tmp_s;

    setp.eq.u32 %p2, %r_ch, 0;
    @!%p2 bra P4_CHK1;
    // ch 0: (f1 - f0) + (-U3 - U0)
    sub.s32 %r_gv, %r_f1, %r_f0;
    sub.s32 %r_gv, %r_gv, %r_u3s;
    sub.s32 %r_gv, %r_gv, %r_u0s;
    bra P4_STORE_G;
P4_CHK1:
    setp.eq.u32 %p2, %r_ch, 1;
    @!%p2 bra P4_CHK2;
    // ch 1: (f2 - f1) + (U0 - U1)
    sub.s32 %r_gv, %r_f2, %r_f1;
    add.s32 %r_gv, %r_gv, %r_u0s;
    sub.s32 %r_gv, %r_gv, %r_u1s;
    bra P4_STORE_G;
P4_CHK2:
    setp.eq.u32 %p2, %r_ch, 2;
    @!%p2 bra P4_CHK3;
    // ch 2: (f3 - f2) + (U1 - U2)
    sub.s32 %r_gv, %r_f3, %r_f2;
    add.s32 %r_gv, %r_gv, %r_u1s;
    sub.s32 %r_gv, %r_gv, %r_u2s;
    bra P4_STORE_G;
P4_CHK3:
    // ch 3: (-f0 - f3) + (U2 - U3)
    sub.s32 %r_gv, %r_u2s, %r_u3s;
    sub.s32 %r_gv, %r_gv, %r_f0;
    sub.s32 %r_gv, %r_gv, %r_f3;
P4_STORE_G:
    mul.wide.u32 %rd_off, %r_t, 4;
    add.u64 %rd_ptr, %rd_sG, %rd_off;
    st.shared.s32 [%rd_ptr], %r_gv;
    add.u32 %r_t, %r_t, %r_bdim;
    bra P4_BUILD_LOOP;
P4_BUILD_DONE:
    bar.sync 0;
{sos_z}
    setp.eq.u32 %p1, %r_ch, 3;
    @%p1 bra P4_CH_DONE;
    // Store v_ch(r) = sf_ch + sG[~r] into sV_ch[r] (int16)
    mov.u32 %r_r, %r_tid;
P4_SAVE_V:
    setp.ge.u32 %p1, %r_r, %r_nb;
    @%p1 bra P4_SAVE_DONE;
    xor.b32 %r_rm, %r_maskall, %r_r;
    mul.wide.u32 %rd_off, %r_rm, 4;
    add.u64 %rd_ptr, %rd_sG, %rd_off;
    ld.shared.s32 %r_gv, [%rd_ptr];
    setp.eq.u32 %p2, %r_ch, 0; @%p2 add.s32 %r_gv, %r_gv, %r_sf0; @%p2 mov.u64 %rd_ptr, %rd_sV0;
    setp.eq.u32 %p2, %r_ch, 1; @%p2 add.s32 %r_gv, %r_gv, %r_sf1; @%p2 mov.u64 %rd_ptr, %rd_sV1;
    setp.eq.u32 %p2, %r_ch, 2; @%p2 add.s32 %r_gv, %r_gv, %r_sf2; @%p2 mov.u64 %rd_ptr, %rd_sV2;
    mul.wide.u32 %rd_off, %r_r, 2;
    add.u64 %rd_ptr, %rd_ptr, %rd_off;
    st.shared.s16 [%rd_ptr], %r_gv;
    add.u32 %r_r, %r_r, %r_bdim;
    bra P4_SAVE_V;
P4_SAVE_DONE:
    bar.sync 0;
    add.u32 %r_ch, %r_ch, 1;
    bra P4_CH_LOOP;
P4_CH_DONE:

    // Reduce theta=pi/4 (roots 3=w, 4=w^3, 5=w^5, 6=w^7) across 7 primes
    mov.u32 %r_pi, 0;
P4_PRIME_LOOP:
    setp.ge.u32 %p0, %r_pi, 7;
    @%p0 bra KERN_EXIT;
    mul.wide.u32 %rd_off, %r_pi, 8;
    ld.param.u64 %rd_ptr, [p_primes]; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u64 %rd_p, [%rd_ptr];
    ld.param.u64 %rd_ptr, [p_mus];    add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u64 %rd_mu, [%rd_ptr];
    cvt.u32.u64 %r_p32, %rd_p;
    mul.wide.u32 %rd_off, %r_pi, 4;
    ld.param.u64 %rd_ptr, [p_w8]; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u32 %r_w8, [%rd_ptr];
    ld.param.u64 %rd_ptr, [p_iv]; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u32 %r_iv, [%rd_ptr];
    ld.param.u64 %rd_ptr, [p_w3]; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u32 %r_w3, [%rd_ptr];

    mov.u64 %rd_c0_a0, 0; mov.u64 %rd_c1_a0, 0; mov.u64 %rd_c2_a0, 0; mov.u64 %rd_c3_a0, 0;
    mov.u64 %rd_c0_a1, 0; mov.u64 %rd_c1_a1, 0; mov.u64 %rd_c2_a1, 0; mov.u64 %rd_c3_a1, 0;
    mov.u64 %rd_c0_a2, 0; mov.u64 %rd_c1_a2, 0; mov.u64 %rd_c2_a2, 0; mov.u64 %rd_c3_a2, 0;
    mov.u64 %rd_c0_a3, 0; mov.u64 %rd_c1_a3, 0; mov.u64 %rd_c2_a3, 0; mov.u64 %rd_c3_a3, 0;

    mul.lo.u32 %r_qoff, %r_pi, 56;
    mov.u32 %r_r, %r_tid;
P4_R_LOOP:
    setp.ge.u32 %p1, %r_r, %r_nb;
    @%p1 bra P4_R_DONE;
    mul.wide.u32 %rd_off, %r_r, 2;
    add.u64 %rd_ptr, %rd_sV0, %rd_off; ld.shared.s16 %r_v0s, [%rd_ptr];
    add.u64 %rd_ptr, %rd_sV1, %rd_off; ld.shared.s16 %r_v1s, [%rd_ptr];
    add.u64 %rd_ptr, %rd_sV2, %rd_off; ld.shared.s16 %r_v2s, [%rd_ptr];
    xor.b32 %r_rm, %r_maskall, %r_r;
    mul.wide.u32 %rd_off, %r_rm, 4;
    add.u64 %rd_ptr, %rd_sG, %rd_off; ld.shared.s32 %r_v3s, [%rd_ptr];
    add.s32 %r_v3s, %r_v3s, %r_sf3;

    setp.lt.s32 %p2, %r_v0s, 0; @%p2 add.s32 %r_v0s, %r_v0s, %r_p32; mov.u32 %r_v0m, %r_v0s;
    setp.lt.s32 %p2, %r_v1s, 0; @%p2 add.s32 %r_v1s, %r_v1s, %r_p32; mov.u32 %r_v1m, %r_v1s;
    setp.lt.s32 %p2, %r_v2s, 0; @%p2 add.s32 %r_v2s, %r_v2s, %r_p32; mov.u32 %r_v2m, %r_v2s;
    setp.lt.s32 %p2, %r_v3s, 0; @%p2 add.s32 %r_v3s, %r_v3s, %r_p32; mov.u32 %r_v3m, %r_v3s;

{mul_z2i}
{mul_z1w}
{mul_z3w3}
    // A = v0 + v2*I, B = v0 - v2*I, C = v1*w + v3*w3, zdiff = v1*w - v3*w3, E = I * zdiff
    add.u32 %r_za, %r_v0m, %r_z2i; setp.ge.u32 %p2, %r_za, %r_p32; @%p2 sub.u32 %r_za, %r_za, %r_p32;
    add.u32 %r_zb, %r_v0m, %r_p32; sub.u32 %r_zb, %r_zb, %r_z2i; setp.ge.u32 %p2, %r_zb, %r_p32; @%p2 sub.u32 %r_zb, %r_zb, %r_p32;
    add.u32 %r_zc, %r_z1w, %r_z3w3; setp.ge.u32 %p2, %r_zc, %r_p32; @%p2 sub.u32 %r_zc, %r_zc, %r_p32;
    add.u32 %r_zdiff, %r_z1w, %r_p32; sub.u32 %r_zdiff, %r_zdiff, %r_z3w3; setp.ge.u32 %p2, %r_zdiff, %r_p32; @%p2 sub.u32 %r_zdiff, %r_zdiff, %r_p32;
{mul_ze}
    // u0 = v(w) = A + C, u1 = v(w^3) = B + E, u2 = v(w^5) = A - C, u3 = v(w^7) = B - E
    add.u32 %r_u0, %r_za, %r_zc; setp.ge.u32 %p2, %r_u0, %r_p32; @%p2 sub.u32 %r_u0, %r_u0, %r_p32;
    add.u32 %r_u1, %r_zb, %r_ze; setp.ge.u32 %p2, %r_u1, %r_p32; @%p2 sub.u32 %r_u1, %r_u1, %r_p32;
    add.u32 %r_u2, %r_za, %r_p32; sub.u32 %r_u2, %r_u2, %r_zc; setp.ge.u32 %p2, %r_u2, %r_p32; @%p2 sub.u32 %r_u2, %r_u2, %r_p32;
    add.u32 %r_u3, %r_zb, %r_p32; sub.u32 %r_u3, %r_u3, %r_ze; setp.ge.u32 %p2, %r_u3, %r_p32; @%p2 sub.u32 %r_u3, %r_u3, %r_p32;

    popc.b32 %r_pc, %r_r;
    and.b32 %r_pc, %r_pc, 7;
    add.u32 %r_i, %r_qoff, 24; add.u32 %r_i, %r_i, %r_pc; mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_qi0, [%rd_ptr];
    add.u32 %r_i, %r_qoff, 32; add.u32 %r_i, %r_i, %r_pc; mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_qi1, [%rd_ptr];
    add.u32 %r_i, %r_qoff, 40; add.u32 %r_i, %r_i, %r_pc; mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_qi2, [%rd_ptr];
    add.u32 %r_i, %r_qoff, 48; add.u32 %r_i, %r_i, %r_pc; mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_qi3, [%rd_ptr];

{pow_p4_0}
{pow_p4_1}
{pow_p4_2}
{pow_p4_3}
    // ci = 0
{mul_p4_q0}
{mul_p4_q1}
{mul_p4_q2}
{mul_p4_q3}
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c0_a0, %rd_c0_a0, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t1; add.u64 %rd_c0_a1, %rd_c0_a1, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t2; add.u64 %rd_c0_a2, %rd_c0_a2, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t3; add.u64 %rd_c0_a3, %rd_c0_a3, %rd_tmp;
    // ci = 1
    setp.lt.u32 %p2, 1, %r_nc; @!%p2 bra P4_R_NEXT;
{mul_p4_n0}
{mul_p4_n1}
{mul_p4_n2}
{mul_p4_n3}
{mul_p4_q0}
{mul_p4_q1}
{mul_p4_q2}
{mul_p4_q3}
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c1_a0, %rd_c1_a0, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t1; add.u64 %rd_c1_a1, %rd_c1_a1, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t2; add.u64 %rd_c1_a2, %rd_c1_a2, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t3; add.u64 %rd_c1_a3, %rd_c1_a3, %rd_tmp;
    // ci = 2
    setp.lt.u32 %p2, 2, %r_nc; @!%p2 bra P4_R_NEXT;
{mul_p4_n0}
{mul_p4_n1}
{mul_p4_n2}
{mul_p4_n3}
{mul_p4_q0}
{mul_p4_q1}
{mul_p4_q2}
{mul_p4_q3}
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c2_a0, %rd_c2_a0, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t1; add.u64 %rd_c2_a1, %rd_c2_a1, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t2; add.u64 %rd_c2_a2, %rd_c2_a2, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t3; add.u64 %rd_c2_a3, %rd_c2_a3, %rd_tmp;
    // ci = 3
    setp.lt.u32 %p2, 3, %r_nc; @!%p2 bra P4_R_NEXT;
{mul_p4_n0}
{mul_p4_n1}
{mul_p4_n2}
{mul_p4_n3}
{mul_p4_q0}
{mul_p4_q1}
{mul_p4_q2}
{mul_p4_q3}
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c3_a0, %rd_c3_a0, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t1; add.u64 %rd_c3_a1, %rd_c3_a1, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t2; add.u64 %rd_c3_a2, %rd_c3_a2, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t3; add.u64 %rd_c3_a3, %rd_c3_a3, %rd_tmp;
P4_R_NEXT:
    add.u32 %r_r, %r_r, %r_bdim;
    bra P4_R_LOOP;
P4_R_DONE:
    ld.param.u64 %rd_ptr, [p_orb_wt];
    mul.lo.u32 %r_i, %r_orb, 7; add.u32 %r_i, %r_i, %r_pi;
    mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u32 %r_ow, [%rd_ptr];
    add.u32 %r_i, %r_qoff, 24; add.u32 %r_i, %r_i, %r_prows; mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_rw0, [%rd_ptr];
    add.u32 %r_i, %r_qoff, 32; add.u32 %r_i, %r_i, %r_prows; mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_rw1, [%rd_ptr];
    add.u32 %r_i, %r_qoff, 40; add.u32 %r_i, %r_i, %r_prows; mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_rw2, [%rd_ptr];
    add.u32 %r_i, %r_qoff, 48; add.u32 %r_i, %r_i, %r_prows; mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_rw3, [%rd_ptr];

    mov.u32 %r_ci, 0;
P4_C_OUT:
    setp.ge.u32 %p1, %r_ci, %r_nc; @!%p1 bra P4_C_BODY;
    bra P4_NEXT_PRIME;
P4_C_BODY:
    setp.eq.u32 %p2, %r_ci, 0; @%p2 mov.u64 %rd_acc0, %rd_c0_a0; @%p2 mov.u64 %rd_acc1, %rd_c0_a1; @%p2 mov.u64 %rd_acc2, %rd_c0_a2; @%p2 mov.u64 %rd_acc3, %rd_c0_a3;
    setp.eq.u32 %p2, %r_ci, 1; @%p2 mov.u64 %rd_acc0, %rd_c1_a0; @%p2 mov.u64 %rd_acc1, %rd_c1_a1; @%p2 mov.u64 %rd_acc2, %rd_c1_a2; @%p2 mov.u64 %rd_acc3, %rd_c1_a3;
    setp.eq.u32 %p2, %r_ci, 2; @%p2 mov.u64 %rd_acc0, %rd_c2_a0; @%p2 mov.u64 %rd_acc1, %rd_c2_a1; @%p2 mov.u64 %rd_acc2, %rd_c2_a2; @%p2 mov.u64 %rd_acc3, %rd_c2_a3;
    setp.eq.u32 %p2, %r_ci, 3; @%p2 mov.u64 %rd_acc0, %rd_c3_a0; @%p2 mov.u64 %rd_acc1, %rd_c3_a1; @%p2 mov.u64 %rd_acc2, %rd_c3_a2; @%p2 mov.u64 %rd_acc3, %rd_c3_a3;
{red_p4_0}
{red_p4_1}
{red_p4_2}
{red_p4_3}
    setp.eq.u32 %p2, %r_tid, 0; @!%p2 bra P4_C_NEXT;
    mul.lo.u32 %r_ooff, %r_ci, 7; add.u32 %r_ooff, %r_ooff, %r_pi; mul.lo.u32 %r_ooff, %r_ooff, 7;

    rem.u64 %rd_acc0, %rd_acc0, %rd_p; cvt.u32.u64 %r_fin, %rd_acc0;
{mul_p4_rw0}
{mul_p4_ow0}
    add.u32 %r_i, %r_ooff, 3; mul.wide.u32 %rd_off, %r_i, 8; add.u64 %rd_ptr, %rd_out, %rd_off;
    cvt.u64.u32 %rd_tmp, %r_fin; atom.global.add.u64 %rd_tmp, [%rd_ptr], %rd_tmp;

    rem.u64 %rd_acc1, %rd_acc1, %rd_p; cvt.u32.u64 %r_fin, %rd_acc1;
{mul_p4_rw1}
{mul_p4_ow1}
    add.u32 %r_i, %r_ooff, 4; mul.wide.u32 %rd_off, %r_i, 8; add.u64 %rd_ptr, %rd_out, %rd_off;
    cvt.u64.u32 %rd_tmp, %r_fin; atom.global.add.u64 %rd_tmp, [%rd_ptr], %rd_tmp;

    rem.u64 %rd_acc2, %rd_acc2, %rd_p; cvt.u32.u64 %r_fin, %rd_acc2;
{mul_p4_rw2}
{mul_p4_ow2}
    add.u32 %r_i, %r_ooff, 5; mul.wide.u32 %rd_off, %r_i, 8; add.u64 %rd_ptr, %rd_out, %rd_off;
    cvt.u64.u32 %rd_tmp, %r_fin; atom.global.add.u64 %rd_tmp, [%rd_ptr], %rd_tmp;

    rem.u64 %rd_acc3, %rd_acc3, %rd_p; cvt.u32.u64 %r_fin, %rd_acc3;
{mul_p4_rw3}
{mul_p4_ow3}
    add.u32 %r_i, %r_ooff, 6; mul.wide.u32 %rd_off, %r_i, 8; add.u64 %rd_ptr, %rd_out, %rd_off;
    cvt.u64.u32 %rd_tmp, %r_fin; atom.global.add.u64 %rd_tmp, [%rd_ptr], %rd_tmp;
P4_C_NEXT:
    bar.sync 0;
    add.u32 %r_ci, %r_ci, 1;
    bra P4_C_OUT;
P4_NEXT_PRIME:
    add.u32 %r_pi, %r_pi, 1;
    bra P4_PRIME_LOOP;
KERN_EXIT:
    ret;
}}

// ---------------------------------------------------------------------------
// Kernel 2: Independent Direct-Matrix Reference (ZERO SOS transform!)
// Computes exact (W_q f)[r] = sum_s f(s) * q^(w(|r&s|)) directly in O(2^(2b))
// for Gate 6 dual-engine bit-exact verification on b <= 12.
// Grid: (n_orbs, 1, 1), Block: (128, 1, 1). Runs for ONE (prime, root) per launch.
// ---------------------------------------------------------------------------
.visible .entry direct_mat_ref_gpu(
    .param .u64 p_rows,
    .param .u64 p_orb_wt,
    .param .u64 p_qpow,
    .param .u64 p_qinv,
    .param .u64 p_prime,
    .param .u64 p_mu,
    .param .u32 p_n_orbs,
    .param .u32 p_a_sub,
    .param .u32 p_b,
    .param .u32 p_c0,
    .param .u32 p_nc,
    .param .u32 p_pi,
    .param .u64 p_out_slot
)
{{
    .shared .align 16 .u64 sRed[128];
    .shared .align 16 .u32 sRows[16];
    .shared .align 16 .u32 sF[4096];

    .reg .pred %p<8>, %p_bm, %p_pe, %p_rd;
    .reg .u32 %r_orb, %r_tid, %r_bdim, %r_asub, %r_b, %r_nb, %r_c0, %r_nc, %r_pi;
    .reg .u32 %r_prows, %r_i, %r_s, %r_r, %r_rm, %r_pc, %r_e, %r_p32, %r_ci;
    .reg .u32 %r_vm, %r_vp, %r_t0, %r_qi0, %r_rw0, %r_ow, %r_fin, %r_w0, %r_w1, %r_fv;
    .reg .u32 %r_rst, %r_ro, %r_pb, %r_pe, %r_pbit;
    .reg .u64 %rd_sRed, %rd_sRows, %rd_sF, %rd_p, %rd_mu, %rd_ptr, %rd_off;
    .reg .u64 %rd_qpow, %rd_qinv, %rd_out, %rd_tmp, %rd_sum, %rd_acc0;
    .reg .u64 %rd_c0_a0, %rd_c1_a0, %rd_c2_a0, %rd_c3_a0;
    .reg .u64 %rd_bx, %rd_bx4, %rd_bq, %rd_bqp, %rd_br, %rd_rp, %rd_rq, %rd_rt;

    mov.u32 %r_orb, %ctaid.x;
    ld.param.u32 %r_i, [p_n_orbs];
    setp.ge.u32 %p0, %r_orb, %r_i;
    @%p0 bra DM_EXIT;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_bdim, %ntid.x;
    ld.param.u32 %r_asub, [p_a_sub];
    ld.param.u32 %r_b, [p_b];
    ld.param.u32 %r_c0, [p_c0];
    ld.param.u32 %r_nc, [p_nc];
    ld.param.u32 %r_pi, [p_pi];
    ld.param.u64 %rd_p, [p_prime];
    ld.param.u64 %rd_mu, [p_mu];
    ld.param.u64 %rd_qpow, [p_qpow];
    ld.param.u64 %rd_qinv, [p_qinv];
    ld.param.u64 %rd_out, [p_out_slot];
    cvt.u32.u64 %r_p32, %rd_p;

    mov.u32 %r_nb, 1;
    shl.b32 %r_nb, %r_nb, %r_b;
    mov.u64 %rd_sRed, sRed;
    mov.u64 %rd_sRows, sRows;
    mov.u64 %rd_sF, sF;

    setp.lt.u32 %p0, %r_tid, %r_asub;
    @!%p0 bra DM_SKIP_ROWS;
    ld.param.u64 %rd_ptr, [p_rows];
    mul.lo.u32 %r_i, %r_orb, %r_asub; add.u32 %r_i, %r_i, %r_tid;
    mul.wide.u32 %rd_off, %r_i, 2; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u16 %r_rm, [%rd_ptr];
    mul.wide.u32 %rd_off, %r_tid, 4; add.u64 %rd_ptr, %rd_sRows, %rd_off; st.shared.u32 [%rd_ptr], %r_rm;
DM_SKIP_ROWS:
    bar.sync 0;

    mov.u32 %r_prows, 0; mov.u32 %r_i, 0;
DM_PROWS:
    setp.ge.u32 %p0, %r_i, %r_asub; @%p0 bra DM_PROWS_D;
    mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_sRows, %rd_off; ld.shared.u32 %r_rm, [%rd_ptr];
    popc.b32 %r_pc, %r_rm; add.u32 %r_prows, %r_prows, %r_pc;
    add.u32 %r_i, %r_i, 1; bra DM_PROWS;
DM_PROWS_D:
    and.b32 %r_prows, %r_prows, 7;

    // Build sF[s] = q^(e(s)) mod p directly using FULL bd4_w(m)
    mov.u32 %r_s, %r_tid;
DM_F_LOOP:
    setp.ge.u32 %p0, %r_s, %r_nb; @%p0 bra DM_F_DONE;
    popc.b32 %r_pc, %r_s;
    sub.u32 %r_e, 0, %r_pc;
    mov.u32 %r_i, 0;
DM_F_IN:
    setp.ge.u32 %p1, %r_i, %r_asub; @%p1 bra DM_F_ST;
    mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_sRows, %rd_off; ld.shared.u32 %r_rm, [%rd_ptr];
    and.b32 %r_rm, %r_rm, %r_s; popc.b32 %r_pc, %r_rm;
    setp.eq.u32 %p2, %r_pc, 0; @%p2 sub.u32 %r_e, %r_e, 1;
    setp.eq.u32 %p2, %r_pc, 1; @%p2 add.u32 %r_e, %r_e, 9;
    setp.eq.u32 %p2, %r_pc, 2; @%p2 sub.u32 %r_e, %r_e, 16;
    setp.eq.u32 %p2, %r_pc, 3; @%p2 add.u32 %r_e, %r_e, 8;
    add.u32 %r_i, %r_i, 1; bra DM_F_IN;
DM_F_ST:
    and.b32 %r_e, %r_e, 7;
    mul.wide.u32 %rd_off, %r_e, 4; add.u64 %rd_ptr, %rd_qpow, %rd_off; ld.global.u32 %r_fv, [%rd_ptr];
    mul.wide.u32 %rd_off, %r_s, 4; add.u64 %rd_ptr, %rd_sF, %rd_off; st.shared.u32 [%rd_ptr], %r_fv;
    add.u32 %r_s, %r_s, %r_bdim; bra DM_F_LOOP;
DM_F_DONE:
    bar.sync 0;

    // Load w0 = q^(-1) = qpow[7], w1 = q^(+1) = qpow[1]
    ld.global.u32 %r_w0, [%rd_qpow + 28];
    ld.global.u32 %r_w1, [%rd_qpow + 4];

    mov.u64 %rd_c0_a0, 0; mov.u64 %rd_c1_a0, 0; mov.u64 %rd_c2_a0, 0; mov.u64 %rd_c3_a0, 0;
    mov.u32 %r_r, %r_tid;
DM_R_LOOP:
    setp.ge.u32 %p0, %r_r, %r_nb; @%p0 bra DM_R_DONE;
    mov.u64 %rd_sum, 0;
    mov.u32 %r_s, 0;
DM_S_LOOP:
    setp.ge.u32 %p1, %r_s, %r_nb; @%p1 bra DM_S_DONE;
    mul.wide.u32 %rd_off, %r_s, 4; add.u64 %rd_ptr, %rd_sF, %rd_off; ld.shared.u32 %r_fv, [%rd_ptr];
    and.b32 %r_rm, %r_r, %r_s; popc.b32 %r_pc, %r_rm;
    setp.eq.u32 %p2, %r_pc, 0;
    @!%p2 bra DM_CHK1;
    mul.wide.u32 %rd_bx, %r_fv, %r_w0; rem.u64 %rd_bx, %rd_bx, %rd_p; add.u64 %rd_sum, %rd_sum, %rd_bx; bra DM_S_N;
DM_CHK1:
    setp.eq.u32 %p2, %r_pc, 1;
    @!%p2 bra DM_CHK2;
    mul.wide.u32 %rd_bx, %r_fv, %r_w1; rem.u64 %rd_bx, %rd_bx, %rd_p; add.u64 %rd_sum, %rd_sum, %rd_bx; bra DM_S_N;
DM_CHK2:
    cvt.u64.u32 %rd_bx, %r_fv; add.u64 %rd_sum, %rd_sum, %rd_bx;
DM_S_N:
    add.u32 %r_s, %r_s, 1; bra DM_S_LOOP;
DM_S_DONE:
    rem.u64 %rd_sum, %rd_sum, %rd_p;
    cvt.u32.u64 %r_vm, %rd_sum;
    popc.b32 %r_pc, %r_r; and.b32 %r_pc, %r_pc, 7;
    mul.wide.u32 %rd_off, %r_pc, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_qi0, [%rd_ptr];
{pow_dm}
{mul_dm_q}
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c0_a0, %rd_c0_a0, %rd_tmp;
    setp.lt.u32 %p2, 1, %r_nc; @!%p2 bra DM_R_NEXT;
{mul_dm_n}
{mul_dm_q}
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c1_a0, %rd_c1_a0, %rd_tmp;
    setp.lt.u32 %p2, 2, %r_nc; @!%p2 bra DM_R_NEXT;
{mul_dm_n}
{mul_dm_q}
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c2_a0, %rd_c2_a0, %rd_tmp;
    setp.lt.u32 %p2, 3, %r_nc; @!%p2 bra DM_R_NEXT;
{mul_dm_n}
{mul_dm_q}
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c3_a0, %rd_c3_a0, %rd_tmp;
DM_R_NEXT:
    add.u32 %r_r, %r_r, %r_bdim; bra DM_R_LOOP;
DM_R_DONE:
    ld.param.u64 %rd_ptr, [p_orb_wt];
    mul.lo.u32 %r_i, %r_orb, 7; add.u32 %r_i, %r_i, %r_pi;
    mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u32 %r_ow, [%rd_ptr];
    mul.wide.u32 %rd_off, %r_prows, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_rw0, [%rd_ptr];
    mov.u32 %r_ci, 0;
DM_C_OUT:
    setp.ge.u32 %p1, %r_ci, %r_nc; @%p1 bra DM_EXIT;
    setp.eq.u32 %p2, %r_ci, 0; @%p2 mov.u64 %rd_acc0, %rd_c0_a0;
    setp.eq.u32 %p2, %r_ci, 1; @%p2 mov.u64 %rd_acc0, %rd_c1_a0;
    setp.eq.u32 %p2, %r_ci, 2; @%p2 mov.u64 %rd_acc0, %rd_c2_a0;
    setp.eq.u32 %p2, %r_ci, 3; @%p2 mov.u64 %rd_acc0, %rd_c3_a0;
{red_dm}
    setp.eq.u32 %p2, %r_tid, 0; @!%p2 bra DM_C_NEXT;
    rem.u64 %rd_acc0, %rd_acc0, %rd_p; cvt.u32.u64 %r_fin, %rd_acc0;
{mul_dm_rw}
{mul_dm_ow}
    mul.wide.u32 %rd_off, %r_ci, 8; add.u64 %rd_ptr, %rd_out, %rd_off;
    cvt.u64.u32 %rd_tmp, %r_fin; atom.global.add.u64 %rd_tmp, [%rd_ptr], %rd_tmp;
DM_C_NEXT:
    bar.sync 0;
    add.u32 %r_ci, %r_ci, 1;
    bra DM_C_OUT;
DM_EXIT:
    ret;
}}

// ---------------------------------------------------------------------------
// Kernel 3: Large-b Global-Memory Exact Cyclotomic SOS (for b in {{14, 15, 16}})
// Grid: (n_orbs_batch, 1, 1), Block: (256, 1, 1).
// Uses per-block global scratch `p_scratch` of size `n_orbs_batch * (8 * nb * 4)` bytes:
//   gE[nb] (u8, 1st nb bytes), gG[7][nb] (s32, 7 channels: 0=pi, 1=px, 2=py, 3..6=z0..z3).
// Stage 3A: build gE and all 7 gG channels + sum_f[7], run low 12 SOS stages in shared mem?
// Even simpler & fast (since n_orbs_batch <= 4096): global SOS loop inside CTA with bar.sync 0!
// ---------------------------------------------------------------------------
.visible .entry sos_large_b_global(
    .param .u64 p_rows,
    .param .u64 p_orb_wt,
    .param .u64 p_primes,
    .param .u64 p_mus,
    .param .u64 p_w8,
    .param .u64 p_iv,
    .param .u64 p_w3,
    .param .u64 p_qinv,
    .param .u64 p_gE,
    .param .u64 p_gG,
    .param .u32 p_n_orbs,
    .param .u32 p_a_sub,
    .param .u32 p_b,
    .param .u32 p_c0,
    .param .u32 p_nc,
    .param .u32 p_do_all3,
    .param .u64 p_out
)
{{
    .shared .align 16 .u64 sRed[256];
    .shared .align 16 .u32 sRows[16];
    .shared .align 16 .s32 sSumF[8];

    .reg .pred %p<10>, %p_bm, %p_pe, %p_rd;
    .reg .u32 %r_orb, %r_tid, %r_bdim, %r_asub, %r_b, %r_nb, %r_half, %r_maskall;
    .reg .u32 %r_c0, %r_nc, %r_all3, %r_prows, %r_i, %r_j, %r_s, %r_t, %r_r, %r_ch, %r_nch;
    .reg .u32 %r_rm, %r_pc, %r_e, %r_ej, %r_bit, %r_pi, %r_ci, %r_p32, %r_qoff, %r_ooff;
    .reg .u32 %r_sj, %r_sbit, %r_slomask, %r_sj1, %r_sidx, %r_slo, %r_shi;
    .reg .u32 %r_rst, %r_ro, %r_pb, %r_pe, %r_pbit;
    .reg .u32 %r_ow, %r_w8, %r_iv, %r_w3, %r_vm, %r_vp, %r_vp0, %r_vp1, %r_vp2, %r_vp3;
    .reg .u32 %r_u0, %r_u1, %r_u2, %r_u3, %r_t0, %r_t1, %r_t2, %r_t3;
    .reg .u32 %r_qi0, %r_qi1, %r_qi2, %r_qi3, %r_rw0, %r_rw1, %r_rw2, %r_rw3;
    .reg .u32 %r_vx_m, %r_vy_m, %r_iy, %r_v0m, %r_v1m, %r_v2m, %r_v3m;
    .reg .u32 %r_z2i, %r_z1w, %r_z3w3, %r_zdiff, %r_ze, %r_za, %r_zb, %r_zc, %r_fin;
    .reg .s32 %r_sv0, %r_sv1, %r_rt, %r_sf0, %r_sf1, %r_sf2, %r_sf3, %r_sfpi, %r_sfx, %r_sfy;
    .reg .s32 %r_f0, %r_f1, %r_f2, %r_f3, %r_fpi, %r_fx, %r_fy;
    .reg .s32 %r_up0, %r_up1, %r_up2, %r_up3, %r_uppi, %r_upx, %r_upy;
    .reg .s32 %r_u0s, %r_u1s, %r_u2s, %r_u3s, %r_gv, %r_val, %r_vx, %r_vy, %r_v0s, %r_v1s, %r_v2s, %r_v3s, %r_tmp_s;
    .reg .u64 %rd_sRed, %rd_sRows, %rd_sSumF, %rd_gE, %rd_gG0, %rd_gCh, %rd_nb4;
    .reg .u64 %rd_p, %rd_mu, %rd_ptr, %rd_off, %rd_qinv, %rd_out, %rd_tmp;
    .reg .u64 %rd_bx, %rd_bx4, %rd_bq, %rd_bqp, %rd_br, %rd_sp0, %rd_sp1, %rd_rp, %rd_rq, %rd_rt;
    .reg .u64 %rd_acc0, %rd_acc1, %rd_acc2, %rd_acc3;
    .reg .u64 %rd_c0_a0, %rd_c1_a0, %rd_c2_a0, %rd_c3_a0;
    .reg .u64 %rd_c0_a1, %rd_c1_a1, %rd_c2_a1, %rd_c3_a1;
    .reg .u64 %rd_c0_a2, %rd_c1_a2, %rd_c2_a2, %rd_c3_a2;
    .reg .u64 %rd_c0_a3, %rd_c1_a3, %rd_c2_a3, %rd_c3_a3;

    mov.u32 %r_orb, %ctaid.x;
    ld.param.u32 %r_i, [p_n_orbs];
    setp.ge.u32 %p0, %r_orb, %r_i;
    @%p0 bra LG_EXIT;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_bdim, %ntid.x;
    ld.param.u32 %r_asub, [p_a_sub];
    ld.param.u32 %r_b, [p_b];
    ld.param.u32 %r_c0, [p_c0];
    ld.param.u32 %r_nc, [p_nc];
    ld.param.u32 %r_all3, [p_do_all3];
    ld.param.u64 %rd_qinv, [p_qinv];
    ld.param.u64 %rd_out, [p_out];

    mov.u32 %r_nb, 1; shl.b32 %r_nb, %r_nb, %r_b;
    shr.u32 %r_half, %r_nb, 1;
    sub.u32 %r_maskall, %r_nb, 1;
    mov.u64 %rd_sRed, sRed; mov.u64 %rd_sRows, sRows; mov.u64 %rd_sSumF, sSumF;

    // Base pointers for this orbit in global scratch
    mul.wide.u32 %rd_off, %r_orb, %r_nb;
    ld.param.u64 %rd_gE, [p_gE]; add.u64 %rd_gE, %rd_gE, %rd_off;
    mul.wide.u32 %rd_nb4, %r_nb, 4;
    setp.eq.u32 %p0, %r_all3, 0;
    selp.u32 %r_nch, 1, 7, %p0;
    mul.lo.u32 %r_i, %r_orb, %r_nch;
    cvt.u64.u32 %rd_off, %r_i;
    mul.lo.u64 %rd_off, %rd_off, %rd_nb4;
    ld.param.u64 %rd_gG0, [p_gG]; add.u64 %rd_gG0, %rd_gG0, %rd_off;

    setp.lt.u32 %p0, %r_tid, %r_asub;
    @!%p0 bra LG_SKIP_ROWS;
    ld.param.u64 %rd_ptr, [p_rows];
    mul.lo.u32 %r_i, %r_orb, %r_asub; add.u32 %r_i, %r_i, %r_tid;
    mul.wide.u32 %rd_off, %r_i, 2; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u16 %r_rm, [%rd_ptr];
    mul.wide.u32 %rd_off, %r_tid, 4; add.u64 %rd_ptr, %rd_sRows, %rd_off; st.shared.u32 [%rd_ptr], %r_rm;
LG_SKIP_ROWS:
    bar.sync 0;

    mov.u32 %r_prows, 0; mov.u32 %r_i, 0;
LG_PROWS:
    setp.ge.u32 %p0, %r_i, %r_asub; @%p0 bra LG_PROWS_D;
    mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_sRows, %rd_off; ld.shared.u32 %r_rm, [%rd_ptr];
    popc.b32 %r_pc, %r_rm; add.u32 %r_prows, %r_prows, %r_pc;
    add.u32 %r_i, %r_i, 1; bra LG_PROWS;
LG_PROWS_D:
    and.b32 %r_prows, %r_prows, 7;

    // Build gE[s]
    mov.u32 %r_s, %r_tid;
LG_E_LOOP:
    setp.ge.u32 %p0, %r_s, %r_nb; @%p0 bra LG_E_DONE;
    popc.b32 %r_pc, %r_s; sub.u32 %r_e, 0, %r_pc;
    mov.u32 %r_i, 0;
LG_E_IN:
    setp.ge.u32 %p1, %r_i, %r_asub; @%p1 bra LG_E_ST;
    mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_sRows, %rd_off; ld.shared.u32 %r_rm, [%rd_ptr];
    and.b32 %r_rm, %r_rm, %r_s; popc.b32 %r_pc, %r_rm;
    setp.eq.u32 %p2, %r_pc, 0; @%p2 sub.u32 %r_e, %r_e, 1;
    setp.eq.u32 %p2, %r_pc, 1; @%p2 add.u32 %r_e, %r_e, 1;
    add.u32 %r_i, %r_i, 1; bra LG_E_IN;
LG_E_ST:
    and.b32 %r_e, %r_e, 7;
    cvt.u64.u32 %rd_off, %r_s; add.u64 %rd_ptr, %rd_gE, %rd_off; st.global.u8 [%rd_ptr], %r_e;
    add.u32 %r_s, %r_s, %r_bdim; bra LG_E_LOOP;
LG_E_DONE:
    bar.sync 0;

    // Build all nch (1 or 7) gG channels + accumulate exact sum_f for pi, pi/2, pi/4!
    mov.s32 %r_sf0, 0; mov.s32 %r_sf1, 0; mov.s32 %r_sf2, 0; mov.s32 %r_sf3, 0;
    mov.s32 %r_sfpi, 0; mov.s32 %r_sfx, 0; mov.s32 %r_sfy, 0;
    mov.u32 %r_t, %r_tid;
LG_BUILD:
    setp.ge.u32 %p0, %r_t, %r_nb; @%p0 bra LG_BUILD_DONE;
    cvt.u64.u32 %rd_off, %r_t; add.u64 %rd_ptr, %rd_gE, %rd_off; ld.global.u8 %r_e, [%rd_ptr];
    mov.s32 %r_f0, 0; mov.s32 %r_f1, 0; mov.s32 %r_f2, 0; mov.s32 %r_f3, 0;
    setp.eq.u32 %p1, %r_e, 0; @%p1 mov.s32 %r_f0, 1;
    setp.eq.u32 %p1, %r_e, 4; @%p1 mov.s32 %r_f0, -1;
    setp.eq.u32 %p1, %r_e, 1; @%p1 mov.s32 %r_f1, 1;
    setp.eq.u32 %p1, %r_e, 5; @%p1 mov.s32 %r_f1, -1;
    setp.eq.u32 %p1, %r_e, 2; @%p1 mov.s32 %r_f2, 1;
    setp.eq.u32 %p1, %r_e, 6; @%p1 mov.s32 %r_f2, -1;
    setp.eq.u32 %p1, %r_e, 3; @%p1 mov.s32 %r_f3, 1;
    setp.eq.u32 %p1, %r_e, 7; @%p1 mov.s32 %r_f3, -1;
    and.b32 %r_rm, %r_e, 1; setp.eq.u32 %p1, %r_rm, 0; selp.s32 %r_fpi, 1, -1, %p1;
    and.b32 %r_rm, %r_e, 3;
    mov.s32 %r_fx, 0; mov.s32 %r_fy, 0;
    setp.eq.u32 %p1, %r_rm, 0; @%p1 mov.s32 %r_fx, 1;
    setp.eq.u32 %p1, %r_rm, 2; @%p1 mov.s32 %r_fx, -1;
    setp.eq.u32 %p1, %r_rm, 1; @%p1 mov.s32 %r_fy, 1;
    setp.eq.u32 %p1, %r_rm, 3; @%p1 mov.s32 %r_fy, -1;

    add.s32 %r_sf0, %r_sf0, %r_f0; add.s32 %r_sf1, %r_sf1, %r_f1;
    add.s32 %r_sf2, %r_sf2, %r_f2; add.s32 %r_sf3, %r_sf3, %r_f3;
    add.s32 %r_sfpi, %r_sfpi, %r_fpi; add.s32 %r_sfx, %r_sfx, %r_fx; add.s32 %r_sfy, %r_sfy, %r_fy;

    mov.s32 %r_up0, 0; mov.s32 %r_up1, 0; mov.s32 %r_up2, 0; mov.s32 %r_up3, 0;
    mov.s32 %r_uppi, 0; mov.s32 %r_upx, 0; mov.s32 %r_upy, 0;
    mov.u32 %r_j, 0;
LG_UP:
    setp.ge.u32 %p1, %r_j, %r_b; @%p1 bra LG_UP_D;
    mov.u32 %r_bit, 1; shl.b32 %r_bit, %r_bit, %r_j;
    and.b32 %r_rm, %r_t, %r_bit; setp.ne.u32 %p2, %r_rm, 0; @%p2 bra LG_UP_N;
    or.b32 %r_rm, %r_t, %r_bit;
    cvt.u64.u32 %rd_off, %r_rm; add.u64 %rd_ptr, %rd_gE, %rd_off; ld.global.u8 %r_ej, [%rd_ptr];
    setp.eq.u32 %p2, %r_ej, 0; @%p2 add.s32 %r_up0, %r_up0, 1;
    setp.eq.u32 %p2, %r_ej, 4; @%p2 sub.s32 %r_up0, %r_up0, 1;
    setp.eq.u32 %p2, %r_ej, 1; @%p2 add.s32 %r_up1, %r_up1, 1;
    setp.eq.u32 %p2, %r_ej, 5; @%p2 sub.s32 %r_up1, %r_up1, 1;
    setp.eq.u32 %p2, %r_ej, 2; @%p2 add.s32 %r_up2, %r_up2, 1;
    setp.eq.u32 %p2, %r_ej, 6; @%p2 sub.s32 %r_up2, %r_up2, 1;
    setp.eq.u32 %p2, %r_ej, 3; @%p2 add.s32 %r_up3, %r_up3, 1;
    setp.eq.u32 %p2, %r_ej, 7; @%p2 sub.s32 %r_up3, %r_up3, 1;
    and.b32 %r_rm, %r_ej, 1; setp.eq.u32 %p2, %r_rm, 0; selp.s32 %r_tmp_s, 1, -1, %p2;
    add.s32 %r_uppi, %r_uppi, %r_tmp_s;
    and.b32 %r_rm, %r_ej, 3;
    setp.eq.u32 %p2, %r_rm, 0; @%p2 add.s32 %r_upx, %r_upx, 1;
    setp.eq.u32 %p2, %r_rm, 2; @%p2 sub.s32 %r_upx, %r_upx, 1;
    setp.eq.u32 %p2, %r_rm, 1; @%p2 add.s32 %r_upy, %r_upy, 1;
    setp.eq.u32 %p2, %r_rm, 3; @%p2 sub.s32 %r_upy, %r_upy, 1;
LG_UP_N:
    add.u32 %r_j, %r_j, 1; bra LG_UP;
LG_UP_D:
    popc.b32 %r_pc, %r_t;
    mul.lo.s32 %r_tmp_s, %r_pc, %r_f0; sub.s32 %r_u0s, %r_up0, %r_tmp_s;
    mul.lo.s32 %r_tmp_s, %r_pc, %r_f1; sub.s32 %r_u1s, %r_up1, %r_tmp_s;
    mul.lo.s32 %r_tmp_s, %r_pc, %r_f2; sub.s32 %r_u2s, %r_up2, %r_tmp_s;
    mul.lo.s32 %r_tmp_s, %r_pc, %r_f3; sub.s32 %r_u3s, %r_up3, %r_tmp_s;

    mul.wide.u32 %rd_off, %r_t, 4;
    // ch 0 (pi): g_pi = (1 - pc) * f_pi + up_pi
    sub.s32 %r_gv, 1, %r_pc; mul.lo.s32 %r_gv, %r_gv, %r_fpi; add.s32 %r_gv, %r_gv, %r_uppi;
    add.u64 %rd_ptr, %rd_gG0, %rd_off; st.global.s32 [%rd_ptr], %r_gv;

    setp.eq.u32 %p1, %r_all3, 0; @%p1 bra LG_BUILD_N;
    // ch 1 (pi/2 x): gx = -fx + fy - Ux - Uy
    mul.lo.s32 %r_tmp_s, %r_pc, %r_fx; sub.s32 %r_v0s, %r_upx, %r_tmp_s;
    mul.lo.s32 %r_tmp_s, %r_pc, %r_fy; sub.s32 %r_v1s, %r_upy, %r_tmp_s;
    sub.s32 %r_gv, %r_fy, %r_fx; sub.s32 %r_gv, %r_gv, %r_v0s; sub.s32 %r_gv, %r_gv, %r_v1s;
    add.u64 %rd_ptr, %rd_ptr, %rd_nb4; st.global.s32 [%rd_ptr], %r_gv;
    // ch 2 (pi/2 y): gy = -fx - fy + Ux - Uy
    sub.s32 %r_gv, %r_v0s, %r_v1s; sub.s32 %r_gv, %r_gv, %r_fx; sub.s32 %r_gv, %r_gv, %r_fy;
    add.u64 %rd_ptr, %rd_ptr, %rd_nb4; st.global.s32 [%rd_ptr], %r_gv;
    // ch 3..6 (pi/4 z0..z3)
    sub.s32 %r_gv, %r_f1, %r_f0; sub.s32 %r_gv, %r_gv, %r_u3s; sub.s32 %r_gv, %r_gv, %r_u0s;
    add.u64 %rd_ptr, %rd_ptr, %rd_nb4; st.global.s32 [%rd_ptr], %r_gv;
    sub.s32 %r_gv, %r_f2, %r_f1; add.s32 %r_gv, %r_gv, %r_u0s; sub.s32 %r_gv, %r_gv, %r_u1s;
    add.u64 %rd_ptr, %rd_ptr, %rd_nb4; st.global.s32 [%rd_ptr], %r_gv;
    sub.s32 %r_gv, %r_f3, %r_f2; add.s32 %r_gv, %r_gv, %r_u1s; sub.s32 %r_gv, %r_gv, %r_u2s;
    add.u64 %rd_ptr, %rd_ptr, %rd_nb4; st.global.s32 [%rd_ptr], %r_gv;
    sub.s32 %r_gv, %r_u2s, %r_u3s; sub.s32 %r_gv, %r_gv, %r_f0; sub.s32 %r_gv, %r_gv, %r_f3;
    add.u64 %rd_ptr, %rd_ptr, %rd_nb4; st.global.s32 [%rd_ptr], %r_gv;
LG_BUILD_N:
    add.u32 %r_t, %r_t, %r_bdim; bra LG_BUILD;
LG_BUILD_DONE:
    bar.sync 0;

    // Reduce sf0..sf3, sfpi, sfx, sfy into sSumF[0..6]
    {_ptx_block_reduce_s32("%r_sf0", "%rd_sRed", "%r_tid", "%r_bdim", "LGSF0")}
    {_ptx_block_reduce_s32("%r_sf1", "%rd_sRed", "%r_tid", "%r_bdim", "LGSF1")}
    {_ptx_block_reduce_s32("%r_sf2", "%rd_sRed", "%r_tid", "%r_bdim", "LGSF2")}
    {_ptx_block_reduce_s32("%r_sf3", "%rd_sRed", "%r_tid", "%r_bdim", "LGSF3")}
    {_ptx_block_reduce_s32("%r_sfpi", "%rd_sRed", "%r_tid", "%r_bdim", "LGSFP")}
    {_ptx_block_reduce_s32("%r_sfx", "%rd_sRed", "%r_tid", "%r_bdim", "LGSFX")}
    {_ptx_block_reduce_s32("%r_sfy", "%rd_sRed", "%r_tid", "%r_bdim", "LGSFY")}
    setp.eq.u32 %p0, %r_tid, 0;
    @!%p0 bra LG_SF_SYNC;
    st.shared.s32 [%rd_sSumF], %r_sf0;
    st.shared.s32 [%rd_sSumF + 4], %r_sf1;
    st.shared.s32 [%rd_sSumF + 8], %r_sf2;
    st.shared.s32 [%rd_sSumF + 12], %r_sf3;
    st.shared.s32 [%rd_sSumF + 16], %r_sfpi;
    st.shared.s32 [%rd_sSumF + 20], %r_sfx;
    st.shared.s32 [%rd_sSumF + 24], %r_sfy;
LG_SF_SYNC:
    bar.sync 0;

    // Run global SOS on each channel 0..nch-1
    mov.u32 %r_ch, 0;
    mov.u64 %rd_gCh, %rd_gG0;
LG_SOS_CH:
    setp.ge.u32 %p0, %r_ch, %r_nch; @%p0 bra LG_SOS_ALL_DONE;
    mov.u32 %r_sj, 0;
LG_SOS_ST:
    setp.ge.u32 %p1, %r_sj, %r_b; @%p1 bra LG_SOS_CH_N;
    mov.u32 %r_sbit, 1; shl.b32 %r_sbit, %r_sbit, %r_sj;
    sub.u32 %r_slomask, %r_sbit, 1; add.u32 %r_sj1, %r_sj, 1;
    mov.u32 %r_sidx, %r_tid;
LG_SOS_IN:
    setp.ge.u32 %p2, %r_sidx, %r_half; @%p2 bra LG_SOS_SYNC;
    shr.u32 %r_shi, %r_sidx, %r_sj; shl.b32 %r_shi, %r_shi, %r_sj1;
    and.b32 %r_slo, %r_sidx, %r_slomask; or.b32 %r_slo, %r_shi, %r_slo;
    or.b32 %r_shi, %r_slo, %r_sbit;
    mul.wide.u32 %rd_sp0, %r_slo, 4; add.u64 %rd_sp0, %rd_gCh, %rd_sp0; ld.global.s32 %r_sv0, [%rd_sp0];
    mul.wide.u32 %rd_sp1, %r_shi, 4; add.u64 %rd_sp1, %rd_gCh, %rd_sp1; ld.global.s32 %r_sv1, [%rd_sp1];
    add.s32 %r_sv1, %r_sv1, %r_sv0; st.global.s32 [%rd_sp1], %r_sv1;
    add.u32 %r_sidx, %r_sidx, %r_bdim; bra LG_SOS_IN;
LG_SOS_SYNC:
    bar.sync 0;
    add.u32 %r_sj, %r_sj, 1; bra LG_SOS_ST;
LG_SOS_CH_N:
    add.u64 %rd_gCh, %rd_gCh, %rd_nb4;
    add.u32 %r_ch, %r_ch, 1; bra LG_SOS_CH;
LG_SOS_ALL_DONE:

    // Reload sum_f components
    ld.shared.s32 %r_sf0, [%rd_sSumF];
    ld.shared.s32 %r_sf1, [%rd_sSumF + 4];
    ld.shared.s32 %r_sf2, [%rd_sSumF + 8];
    ld.shared.s32 %r_sf3, [%rd_sSumF + 12];
    ld.shared.s32 %r_sfpi, [%rd_sSumF + 16];
    ld.shared.s32 %r_sfx, [%rd_sSumF + 20];
    ld.shared.s32 %r_sfy, [%rd_sSumF + 24];

    // Reduce pi (root 0) across 7 primes
    mov.s32 %r_vx, %r_sfpi;
    mov.u32 %r_pi, 0;
LG_PI_PL:
    setp.ge.u32 %p0, %r_pi, 7; @%p0 bra LG_PI_PD;
    mul.wide.u32 %rd_off, %r_pi, 8;
    ld.param.u64 %rd_ptr, [p_primes]; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u64 %rd_p, [%rd_ptr];
    ld.param.u64 %rd_ptr, [p_mus];    add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u64 %rd_mu, [%rd_ptr];
    cvt.u32.u64 %r_p32, %rd_p;
    mov.u64 %rd_c0_a0, 0; mov.u64 %rd_c1_a0, 0; mov.u64 %rd_c2_a0, 0; mov.u64 %rd_c3_a0, 0;
    mov.u32 %r_r, %r_tid;
LG_PI_RL:
    setp.ge.u32 %p1, %r_r, %r_nb; @%p1 bra LG_PI_RD;
    xor.b32 %r_rm, %r_maskall, %r_r; mul.wide.u32 %rd_off, %r_rm, 4;
    add.u64 %rd_ptr, %rd_gG0, %rd_off; ld.global.s32 %r_gv, [%rd_ptr];
    shl.b32 %r_gv, %r_gv, 1; sub.s32 %r_val, %r_vx, %r_gv;
    setp.lt.s32 %p2, %r_val, 0; @%p2 add.s32 %r_val, %r_val, %r_p32;
    mov.u32 %r_vm, %r_val;
{pow_lg_pi}
    popc.b32 %r_pc, %r_r; and.b32 %r_pc, %r_pc, 1; setp.ne.u32 %p3, %r_pc, 0;
    mov.u32 %r_t0, %r_vp; setp.ne.u32 %p2, %r_t0, 0; and.pred %p2, %p2, %p3; @%p2 sub.u32 %r_t0, %r_p32, %r_t0;
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c0_a0, %rd_c0_a0, %rd_tmp;
    setp.lt.u32 %p2, 1, %r_nc; @!%p2 bra LG_PI_RN;
{mul_lg_pi_n}
    mov.u32 %r_t0, %r_vp; setp.ne.u32 %p2, %r_t0, 0; and.pred %p2, %p2, %p3; @%p2 sub.u32 %r_t0, %r_p32, %r_t0;
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c1_a0, %rd_c1_a0, %rd_tmp;
    setp.lt.u32 %p2, 2, %r_nc; @!%p2 bra LG_PI_RN;
{mul_lg_pi_n}
    mov.u32 %r_t0, %r_vp; setp.ne.u32 %p2, %r_t0, 0; and.pred %p2, %p2, %p3; @%p2 sub.u32 %r_t0, %r_p32, %r_t0;
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c2_a0, %rd_c2_a0, %rd_tmp;
    setp.lt.u32 %p2, 3, %r_nc; @!%p2 bra LG_PI_RN;
{mul_lg_pi_n}
    mov.u32 %r_t0, %r_vp; setp.ne.u32 %p2, %r_t0, 0; and.pred %p2, %p2, %p3; @%p2 sub.u32 %r_t0, %r_p32, %r_t0;
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c3_a0, %rd_c3_a0, %rd_tmp;
LG_PI_RN:
    add.u32 %r_r, %r_r, %r_bdim; bra LG_PI_RL;
LG_PI_RD:
    ld.param.u64 %rd_ptr, [p_orb_wt];
    mul.lo.u32 %r_i, %r_orb, 7; add.u32 %r_i, %r_i, %r_pi;
    mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u32 %r_ow, [%rd_ptr];
    and.b32 %r_rm, %r_prows, 1; setp.ne.u32 %p2, %r_rm, 0; setp.ne.u32 %p3, %r_ow, 0; and.pred %p2, %p2, %p3;
    @%p2 sub.u32 %r_ow, %r_p32, %r_ow;
    mov.u32 %r_ci, 0;
LG_PI_CO:
    setp.ge.u32 %p1, %r_ci, %r_nc; @%p1 bra LG_PI_PN;
    setp.eq.u32 %p2, %r_ci, 0; @%p2 mov.u64 %rd_acc0, %rd_c0_a0;
    setp.eq.u32 %p2, %r_ci, 1; @%p2 mov.u64 %rd_acc0, %rd_c1_a0;
    setp.eq.u32 %p2, %r_ci, 2; @%p2 mov.u64 %rd_acc0, %rd_c2_a0;
    setp.eq.u32 %p2, %r_ci, 3; @%p2 mov.u64 %rd_acc0, %rd_c3_a0;
{red_lg_pi}
    setp.eq.u32 %p2, %r_tid, 0; @!%p2 bra LG_PI_CN;
    rem.u64 %rd_acc0, %rd_acc0, %rd_p; cvt.u32.u64 %r_fin, %rd_acc0;
{mul_lg_pi_ow}
    mul.lo.u32 %r_ooff, %r_ci, 7; add.u32 %r_ooff, %r_ooff, %r_pi; mul.lo.u32 %r_ooff, %r_ooff, 7;
    mul.wide.u32 %rd_off, %r_ooff, 8; add.u64 %rd_ptr, %rd_out, %rd_off;
    cvt.u64.u32 %rd_tmp, %r_fin; atom.global.add.u64 %rd_tmp, [%rd_ptr], %rd_tmp;
LG_PI_CN:
    bar.sync 0; add.u32 %r_ci, %r_ci, 1; bra LG_PI_CO;
LG_PI_PN:
    add.u32 %r_pi, %r_pi, 1; bra LG_PI_PL;
LG_PI_PD:
    setp.eq.u32 %p0, %r_all3, 0; @%p0 bra LG_EXIT;

    // Reduce pi/2 (roots 1, 2) from channels 1 and 2
    mov.u32 %r_pi, 0;
LG_P2_PL:
    setp.ge.u32 %p0, %r_pi, 7; @%p0 bra LG_P2_PD;
    mul.wide.u32 %rd_off, %r_pi, 8;
    ld.param.u64 %rd_ptr, [p_primes]; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u64 %rd_p, [%rd_ptr];
    ld.param.u64 %rd_ptr, [p_mus];    add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u64 %rd_mu, [%rd_ptr];
    cvt.u32.u64 %r_p32, %rd_p;
    mul.wide.u32 %rd_off, %r_pi, 4;
    ld.param.u64 %rd_ptr, [p_iv]; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u32 %r_iv, [%rd_ptr];
    mov.u64 %rd_c0_a0, 0; mov.u64 %rd_c1_a0, 0; mov.u64 %rd_c2_a0, 0; mov.u64 %rd_c3_a0, 0;
    mov.u64 %rd_c0_a1, 0; mov.u64 %rd_c1_a1, 0; mov.u64 %rd_c2_a1, 0; mov.u64 %rd_c3_a1, 0;
    mul.lo.u32 %r_qoff, %r_pi, 56;
    mov.u32 %r_r, %r_tid;
LG_P2_RL:
    setp.ge.u32 %p1, %r_r, %r_nb; @%p1 bra LG_P2_RD;
    xor.b32 %r_rm, %r_maskall, %r_r; mul.wide.u32 %rd_off, %r_rm, 4;
    add.u64 %rd_ptr, %rd_gG0, %rd_nb4; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.s32 %r_vx, [%rd_ptr];
    add.s32 %r_vx, %r_vx, %r_sfx;
    add.u64 %rd_ptr, %rd_ptr, %rd_nb4; ld.global.s32 %r_vy, [%rd_ptr];
    add.s32 %r_vy, %r_vy, %r_sfy;
    setp.lt.s32 %p2, %r_vx, 0; @%p2 add.s32 %r_vx, %r_vx, %r_p32; mov.u32 %r_vx_m, %r_vx;
    setp.lt.s32 %p2, %r_vy, 0; @%p2 add.s32 %r_vy, %r_vy, %r_p32; mov.u32 %r_vy_m, %r_vy;
{mul_lg_iy}
    add.u32 %r_u0, %r_vx_m, %r_iy; setp.ge.u32 %p2, %r_u0, %r_p32; @%p2 sub.u32 %r_u0, %r_u0, %r_p32;
    add.u32 %r_u1, %r_vx_m, %r_p32; sub.u32 %r_u1, %r_u1, %r_iy; setp.ge.u32 %p2, %r_u1, %r_p32; @%p2 sub.u32 %r_u1, %r_u1, %r_p32;
    popc.b32 %r_pc, %r_r; and.b32 %r_pc, %r_pc, 7;
    add.u32 %r_i, %r_qoff, 8;  add.u32 %r_i, %r_i, %r_pc; mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_qi0, [%rd_ptr];
    add.u32 %r_i, %r_qoff, 16; add.u32 %r_i, %r_i, %r_pc; mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_qi1, [%rd_ptr];
{pow_lg_p2a}
{pow_lg_p2b}
{mul_lg_p2a_q}
{mul_lg_p2b_q}
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c0_a0, %rd_c0_a0, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t1; add.u64 %rd_c0_a1, %rd_c0_a1, %rd_tmp;
    setp.lt.u32 %p2, 1, %r_nc; @!%p2 bra LG_P2_RN;
{mul_lg_p2a_n}
{mul_lg_p2b_n}
{mul_lg_p2a_q}
{mul_lg_p2b_q}
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c1_a0, %rd_c1_a0, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t1; add.u64 %rd_c1_a1, %rd_c1_a1, %rd_tmp;
    setp.lt.u32 %p2, 2, %r_nc; @!%p2 bra LG_P2_RN;
{mul_lg_p2a_n}
{mul_lg_p2b_n}
{mul_lg_p2a_q}
{mul_lg_p2b_q}
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c2_a0, %rd_c2_a0, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t1; add.u64 %rd_c2_a1, %rd_c2_a1, %rd_tmp;
    setp.lt.u32 %p2, 3, %r_nc; @!%p2 bra LG_P2_RN;
{mul_lg_p2a_n}
{mul_lg_p2b_n}
{mul_lg_p2a_q}
{mul_lg_p2b_q}
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c3_a0, %rd_c3_a0, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t1; add.u64 %rd_c3_a1, %rd_c3_a1, %rd_tmp;
LG_P2_RN:
    add.u32 %r_r, %r_r, %r_bdim; bra LG_P2_RL;
LG_P2_RD:
    ld.param.u64 %rd_ptr, [p_orb_wt];
    mul.lo.u32 %r_i, %r_orb, 7; add.u32 %r_i, %r_i, %r_pi;
    mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u32 %r_ow, [%rd_ptr];
    add.u32 %r_i, %r_qoff, 8;  add.u32 %r_i, %r_i, %r_prows; mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_rw0, [%rd_ptr];
    add.u32 %r_i, %r_qoff, 16; add.u32 %r_i, %r_i, %r_prows; mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_rw1, [%rd_ptr];
    mov.u32 %r_ci, 0;
LG_P2_CO:
    setp.ge.u32 %p1, %r_ci, %r_nc; @%p1 bra LG_P2_PN;
    setp.eq.u32 %p2, %r_ci, 0; @%p2 mov.u64 %rd_acc0, %rd_c0_a0; @%p2 mov.u64 %rd_acc1, %rd_c0_a1;
    setp.eq.u32 %p2, %r_ci, 1; @%p2 mov.u64 %rd_acc0, %rd_c1_a0; @%p2 mov.u64 %rd_acc1, %rd_c1_a1;
    setp.eq.u32 %p2, %r_ci, 2; @%p2 mov.u64 %rd_acc0, %rd_c2_a0; @%p2 mov.u64 %rd_acc1, %rd_c2_a1;
    setp.eq.u32 %p2, %r_ci, 3; @%p2 mov.u64 %rd_acc0, %rd_c3_a0; @%p2 mov.u64 %rd_acc1, %rd_c3_a1;
{red_lg_p2a}
{red_lg_p2b}
    setp.eq.u32 %p2, %r_tid, 0; @!%p2 bra LG_P2_CN;
    mul.lo.u32 %r_ooff, %r_ci, 7; add.u32 %r_ooff, %r_ooff, %r_pi; mul.lo.u32 %r_ooff, %r_ooff, 7;
    rem.u64 %rd_acc0, %rd_acc0, %rd_p; cvt.u32.u64 %r_fin, %rd_acc0;
{mul_lg_p2a_rw}
{mul_lg_p2a_ow}
    add.u32 %r_i, %r_ooff, 1; mul.wide.u32 %rd_off, %r_i, 8; add.u64 %rd_ptr, %rd_out, %rd_off;
    cvt.u64.u32 %rd_tmp, %r_fin; atom.global.add.u64 %rd_tmp, [%rd_ptr], %rd_tmp;
    rem.u64 %rd_acc1, %rd_acc1, %rd_p; cvt.u32.u64 %r_fin, %rd_acc1;
{mul_lg_p2b_rw}
{mul_lg_p2b_ow}
    add.u32 %r_i, %r_ooff, 2; mul.wide.u32 %rd_off, %r_i, 8; add.u64 %rd_ptr, %rd_out, %rd_off;
    cvt.u64.u32 %rd_tmp, %r_fin; atom.global.add.u64 %rd_tmp, [%rd_ptr], %rd_tmp;
LG_P2_CN:
    bar.sync 0; add.u32 %r_ci, %r_ci, 1; bra LG_P2_CO;
LG_P2_PN:
    add.u32 %r_pi, %r_pi, 1; bra LG_P2_PL;
LG_P2_PD:

    // Reduce pi/4 (roots 3..6) from channels 3..6
    mov.u32 %r_pi, 0;
LG_P4_PL:
    setp.ge.u32 %p0, %r_pi, 7; @%p0 bra LG_EXIT;
    mul.wide.u32 %rd_off, %r_pi, 8;
    ld.param.u64 %rd_ptr, [p_primes]; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u64 %rd_p, [%rd_ptr];
    ld.param.u64 %rd_ptr, [p_mus];    add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u64 %rd_mu, [%rd_ptr];
    cvt.u32.u64 %r_p32, %rd_p;
    mul.wide.u32 %rd_off, %r_pi, 4;
    ld.param.u64 %rd_ptr, [p_w8]; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u32 %r_w8, [%rd_ptr];
    ld.param.u64 %rd_ptr, [p_iv]; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u32 %r_iv, [%rd_ptr];
    ld.param.u64 %rd_ptr, [p_w3]; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u32 %r_w3, [%rd_ptr];
    mov.u64 %rd_c0_a0, 0; mov.u64 %rd_c1_a0, 0; mov.u64 %rd_c2_a0, 0; mov.u64 %rd_c3_a0, 0;
    mov.u64 %rd_c0_a1, 0; mov.u64 %rd_c1_a1, 0; mov.u64 %rd_c2_a1, 0; mov.u64 %rd_c3_a1, 0;
    mov.u64 %rd_c0_a2, 0; mov.u64 %rd_c1_a2, 0; mov.u64 %rd_c2_a2, 0; mov.u64 %rd_c3_a2, 0;
    mov.u64 %rd_c0_a3, 0; mov.u64 %rd_c1_a3, 0; mov.u64 %rd_c2_a3, 0; mov.u64 %rd_c3_a3, 0;
    mul.lo.u32 %r_qoff, %r_pi, 56;
    mov.u32 %r_r, %r_tid;
LG_P4_RL:
    setp.ge.u32 %p1, %r_r, %r_nb; @%p1 bra LG_P4_RD;
    xor.b32 %r_rm, %r_maskall, %r_r; mul.wide.u32 %rd_off, %r_rm, 4;
    mul.lo.u64 %rd_ptr, %rd_nb4, 3; add.u64 %rd_ptr, %rd_gG0, %rd_ptr; add.u64 %rd_ptr, %rd_ptr, %rd_off;
    ld.global.s32 %r_v0s, [%rd_ptr]; add.s32 %r_v0s, %r_v0s, %r_sf0;
    add.u64 %rd_ptr, %rd_ptr, %rd_nb4; ld.global.s32 %r_v1s, [%rd_ptr]; add.s32 %r_v1s, %r_v1s, %r_sf1;
    add.u64 %rd_ptr, %rd_ptr, %rd_nb4; ld.global.s32 %r_v2s, [%rd_ptr]; add.s32 %r_v2s, %r_v2s, %r_sf2;
    add.u64 %rd_ptr, %rd_ptr, %rd_nb4; ld.global.s32 %r_v3s, [%rd_ptr]; add.s32 %r_v3s, %r_v3s, %r_sf3;
    setp.lt.s32 %p2, %r_v0s, 0; @%p2 add.s32 %r_v0s, %r_v0s, %r_p32; mov.u32 %r_v0m, %r_v0s;
    setp.lt.s32 %p2, %r_v1s, 0; @%p2 add.s32 %r_v1s, %r_v1s, %r_p32; mov.u32 %r_v1m, %r_v1s;
    setp.lt.s32 %p2, %r_v2s, 0; @%p2 add.s32 %r_v2s, %r_v2s, %r_p32; mov.u32 %r_v2m, %r_v2s;
    setp.lt.s32 %p2, %r_v3s, 0; @%p2 add.s32 %r_v3s, %r_v3s, %r_p32; mov.u32 %r_v3m, %r_v3s;
{mul_lg_z2i}
{mul_lg_z1w}
{mul_lg_z3w3}
    add.u32 %r_za, %r_v0m, %r_z2i; setp.ge.u32 %p2, %r_za, %r_p32; @%p2 sub.u32 %r_za, %r_za, %r_p32;
    add.u32 %r_zb, %r_v0m, %r_p32; sub.u32 %r_zb, %r_zb, %r_z2i; setp.ge.u32 %p2, %r_zb, %r_p32; @%p2 sub.u32 %r_zb, %r_zb, %r_p32;
    add.u32 %r_zc, %r_z1w, %r_z3w3; setp.ge.u32 %p2, %r_zc, %r_p32; @%p2 sub.u32 %r_zc, %r_zc, %r_p32;
    add.u32 %r_zdiff, %r_z1w, %r_p32; sub.u32 %r_zdiff, %r_zdiff, %r_z3w3; setp.ge.u32 %p2, %r_zdiff, %r_p32; @%p2 sub.u32 %r_zdiff, %r_zdiff, %r_p32;
{mul_lg_ze}
    add.u32 %r_u0, %r_za, %r_zc; setp.ge.u32 %p2, %r_u0, %r_p32; @%p2 sub.u32 %r_u0, %r_u0, %r_p32;
    add.u32 %r_u1, %r_zb, %r_ze; setp.ge.u32 %p2, %r_u1, %r_p32; @%p2 sub.u32 %r_u1, %r_u1, %r_p32;
    add.u32 %r_u2, %r_za, %r_p32; sub.u32 %r_u2, %r_u2, %r_zc; setp.ge.u32 %p2, %r_u2, %r_p32; @%p2 sub.u32 %r_u2, %r_u2, %r_p32;
    add.u32 %r_u3, %r_zb, %r_p32; sub.u32 %r_u3, %r_u3, %r_ze; setp.ge.u32 %p2, %r_u3, %r_p32; @%p2 sub.u32 %r_u3, %r_u3, %r_p32;
    popc.b32 %r_pc, %r_r; and.b32 %r_pc, %r_pc, 7;
    add.u32 %r_i, %r_qoff, 24; add.u32 %r_i, %r_i, %r_pc; mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_qi0, [%rd_ptr];
    add.u32 %r_i, %r_qoff, 32; add.u32 %r_i, %r_i, %r_pc; mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_qi1, [%rd_ptr];
    add.u32 %r_i, %r_qoff, 40; add.u32 %r_i, %r_i, %r_pc; mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_qi2, [%rd_ptr];
    add.u32 %r_i, %r_qoff, 48; add.u32 %r_i, %r_i, %r_pc; mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_qi3, [%rd_ptr];
{pow_lg_p40}
{pow_lg_p41}
{pow_lg_p42}
{pow_lg_p43}
{mul_lg_p4q0}
{mul_lg_p4q1}
{mul_lg_p4q2}
{mul_lg_p4q3}
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c0_a0, %rd_c0_a0, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t1; add.u64 %rd_c0_a1, %rd_c0_a1, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t2; add.u64 %rd_c0_a2, %rd_c0_a2, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t3; add.u64 %rd_c0_a3, %rd_c0_a3, %rd_tmp;
    setp.lt.u32 %p2, 1, %r_nc; @!%p2 bra LG_P4_RN;
{mul_lg_p4n0}
{mul_lg_p4n1}
{mul_lg_p4n2}
{mul_lg_p4n3}
{mul_lg_p4q0}
{mul_lg_p4q1}
{mul_lg_p4q2}
{mul_lg_p4q3}
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c1_a0, %rd_c1_a0, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t1; add.u64 %rd_c1_a1, %rd_c1_a1, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t2; add.u64 %rd_c1_a2, %rd_c1_a2, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t3; add.u64 %rd_c1_a3, %rd_c1_a3, %rd_tmp;
    setp.lt.u32 %p2, 2, %r_nc; @!%p2 bra LG_P4_RN;
{mul_lg_p4n0}
{mul_lg_p4n1}
{mul_lg_p4n2}
{mul_lg_p4n3}
{mul_lg_p4q0}
{mul_lg_p4q1}
{mul_lg_p4q2}
{mul_lg_p4q3}
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c2_a0, %rd_c2_a0, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t1; add.u64 %rd_c2_a1, %rd_c2_a1, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t2; add.u64 %rd_c2_a2, %rd_c2_a2, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t3; add.u64 %rd_c2_a3, %rd_c2_a3, %rd_tmp;
    setp.lt.u32 %p2, 3, %r_nc; @!%p2 bra LG_P4_RN;
{mul_lg_p4n0}
{mul_lg_p4n1}
{mul_lg_p4n2}
{mul_lg_p4n3}
{mul_lg_p4q0}
{mul_lg_p4q1}
{mul_lg_p4q2}
{mul_lg_p4q3}
    cvt.u64.u32 %rd_tmp, %r_t0; add.u64 %rd_c3_a0, %rd_c3_a0, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t1; add.u64 %rd_c3_a1, %rd_c3_a1, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t2; add.u64 %rd_c3_a2, %rd_c3_a2, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_t3; add.u64 %rd_c3_a3, %rd_c3_a3, %rd_tmp;
LG_P4_RN:
    add.u32 %r_r, %r_r, %r_bdim; bra LG_P4_RL;
LG_P4_RD:
    ld.param.u64 %rd_ptr, [p_orb_wt];
    mul.lo.u32 %r_i, %r_orb, 7; add.u32 %r_i, %r_i, %r_pi;
    mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_ptr, %rd_off; ld.global.u32 %r_ow, [%rd_ptr];
    add.u32 %r_i, %r_qoff, 24; add.u32 %r_i, %r_i, %r_prows; mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_rw0, [%rd_ptr];
    add.u32 %r_i, %r_qoff, 32; add.u32 %r_i, %r_i, %r_prows; mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_rw1, [%rd_ptr];
    add.u32 %r_i, %r_qoff, 40; add.u32 %r_i, %r_i, %r_prows; mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_rw2, [%rd_ptr];
    add.u32 %r_i, %r_qoff, 48; add.u32 %r_i, %r_i, %r_prows; mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_ptr, %rd_qinv, %rd_off; ld.global.u32 %r_rw3, [%rd_ptr];
    mov.u32 %r_ci, 0;
LG_P4_CO:
    setp.ge.u32 %p1, %r_ci, %r_nc; @%p1 bra LG_P4_PN;
    setp.eq.u32 %p2, %r_ci, 0; @%p2 mov.u64 %rd_acc0, %rd_c0_a0; @%p2 mov.u64 %rd_acc1, %rd_c0_a1; @%p2 mov.u64 %rd_acc2, %rd_c0_a2; @%p2 mov.u64 %rd_acc3, %rd_c0_a3;
    setp.eq.u32 %p2, %r_ci, 1; @%p2 mov.u64 %rd_acc0, %rd_c1_a0; @%p2 mov.u64 %rd_acc1, %rd_c1_a1; @%p2 mov.u64 %rd_acc2, %rd_c1_a2; @%p2 mov.u64 %rd_acc3, %rd_c1_a3;
    setp.eq.u32 %p2, %r_ci, 2; @%p2 mov.u64 %rd_acc0, %rd_c2_a0; @%p2 mov.u64 %rd_acc1, %rd_c2_a1; @%p2 mov.u64 %rd_acc2, %rd_c2_a2; @%p2 mov.u64 %rd_acc3, %rd_c2_a3;
    setp.eq.u32 %p2, %r_ci, 3; @%p2 mov.u64 %rd_acc0, %rd_c3_a0; @%p2 mov.u64 %rd_acc1, %rd_c3_a1; @%p2 mov.u64 %rd_acc2, %rd_c3_a2; @%p2 mov.u64 %rd_acc3, %rd_c3_a3;
{red_lg_p40}
{red_lg_p41}
{red_lg_p42}
{red_lg_p43_blk}
    setp.eq.u32 %p2, %r_tid, 0; @!%p2 bra LG_P4_CN;
    mul.lo.u32 %r_ooff, %r_ci, 7; add.u32 %r_ooff, %r_ooff, %r_pi; mul.lo.u32 %r_ooff, %r_ooff, 7;
    rem.u64 %rd_acc0, %rd_acc0, %rd_p; cvt.u32.u64 %r_fin, %rd_acc0;
{mul_lg_p4rw0}
{mul_lg_p4ow0}
    add.u32 %r_i, %r_ooff, 3; mul.wide.u32 %rd_off, %r_i, 8; add.u64 %rd_ptr, %rd_out, %rd_off;
    cvt.u64.u32 %rd_tmp, %r_fin; atom.global.add.u64 %rd_tmp, [%rd_ptr], %rd_tmp;
    rem.u64 %rd_acc1, %rd_acc1, %rd_p; cvt.u32.u64 %r_fin, %rd_acc1;
{mul_lg_p4rw1}
{mul_lg_p4ow1}
    add.u32 %r_i, %r_ooff, 4; mul.wide.u32 %rd_off, %r_i, 8; add.u64 %rd_ptr, %rd_out, %rd_off;
    cvt.u64.u32 %rd_tmp, %r_fin; atom.global.add.u64 %rd_tmp, [%rd_ptr], %rd_tmp;
    rem.u64 %rd_acc2, %rd_acc2, %rd_p; cvt.u32.u64 %r_fin, %rd_acc2;
{mul_lg_p4rw2}
{mul_lg_p4ow2}
    add.u32 %r_i, %r_ooff, 5; mul.wide.u32 %rd_off, %r_i, 8; add.u64 %rd_ptr, %rd_out, %rd_off;
    cvt.u64.u32 %rd_tmp, %r_fin; atom.global.add.u64 %rd_tmp, [%rd_ptr], %rd_tmp;
    rem.u64 %rd_acc3, %rd_acc3, %rd_p; cvt.u32.u64 %r_fin, %rd_acc3;
{mul_lg_p4rw3}
{mul_lg_p4ow3}
    add.u32 %r_i, %r_ooff, 6; mul.wide.u32 %rd_off, %r_i, 8; add.u64 %rd_ptr, %rd_out, %rd_off;
    cvt.u64.u32 %rd_tmp, %r_fin; atom.global.add.u64 %rd_tmp, [%rd_ptr], %rd_tmp;
LG_P4_CN:
    bar.sync 0; add.u32 %r_ci, %r_ci, 1; bra LG_P4_CO;
LG_P4_PN:
    add.u32 %r_pi, %r_pi, 1; bra LG_P4_PL;
LG_EXIT:
    ret;
}}
"""


# ---------------------------------------------------------------------------
# Fast Host C Library: Exact Small-a Solver & Streaming Orbit Generator
# ---------------------------------------------------------------------------
MAP6_HOST_C_SRC: str = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint64_t FACT[25];
static uint64_t COMB[25][25];

static void init_tables(void) {
    FACT[0] = 1;
    for (int i = 1; i <= 20; i++) FACT[i] = FACT[i - 1] * (uint64_t)i;
    for (int n = 0; n <= 24; n++) {
        COMB[n][0] = COMB[n][n] = 1;
        for (int k = 1; k < n; k++) COMB[n][k] = COMB[n - 1][k - 1] + COMB[n - 1][k];
    }
}

static inline uint64_t pow_mod_u64(uint64_t a, uint64_t e, uint64_t p) {
    uint64_t r = 1;
    a %= p;
    while (e) {
        if (e & 1) r = (r * a) % p;
        a = (a * a) % p;
        e >>= 1;
    }
    return r;
}

// ---------------------------------------------------------------------------
// Exact Small-a (a = 1, 2, 3) 3^a Capped-Count DP for any 8th root q mod p
// Outputs Z_layered(a, b, c; q) mod p for c in c_list[0..nc-1].
// ---------------------------------------------------------------------------
void solve_small_a_mod_p(
    int a, int b, const int *c_list, int nc, uint64_t q, uint64_t p,
    const int *perms_flat, int nperms, uint64_t *out_vals
) {
    init_tables();
    for (int ci = 0; ci < nc; ci++) out_vals[ci] = 0;
    uint64_t q_inv = pow_mod_u64(q, p - 2, p);
    uint64_t one_plus = (1 + q_inv) % p;
    uint64_t wq[3] = { q_inv, q % p, 1 };

    if (a == 1) {
        uint64_t op_pow[25]; op_pow[0] = 1;
        uint64_t qi_pow[25]; qi_pow[0] = 1;
        for (int i = 1; i <= b; i++) {
            op_pow[i] = (op_pow[i - 1] * one_plus) % p;
            qi_pow[i] = (qi_pow[i - 1] * q_inv) % p;
        }
        for (int k = 0; k <= b; k++) {
            uint64_t inner = 0;
            for (int m = 0; m <= k; m++) {
                uint64_t wm = wq[m < 2 ? m : 2];
                inner = (inner + ((COMB[k][m] % p) * qi_pow[m] % p) * wm) % p;
            }
            inner = (inner * op_pow[b - k]) % p;
            uint64_t term = ((COMB[b][k] % p) * qi_pow[k]) % p;
            for (int ci = 0; ci < nc; ci++) {
                uint64_t vc = pow_mod_u64(inner, (uint64_t)c_list[ci], p);
                out_vals[ci] = (out_vals[ci] + term * vc) % p;
            }
        }
        for (int ci = 0; ci < nc; ci++) {
            out_vals[ci] = (out_vals[ci] * pow_mod_u64(q, (uint64_t)(1 + b + c_list[ci]), p)) % p;
        }
        return;
    }

    // a = 2 or 3: 3^a states (9 or 27)!
    int p_cols = 1 << a;
    int n_states = (a == 2) ? 9 : 27;
    uint64_t state_w[27];
    int inc_u[8][27];
    int pow3[3] = {1, 3, 9};
    for (int st = 0; st < n_states; st++) {
        int tmp = st;
        uint64_t pr = 1;
        for (int j = 0; j < a; j++) { pr = (pr * wq[tmp % 3]) % p; tmp /= 3; }
        state_w[st] = pr;
    }
    for (int u = 1; u < p_cols; u++) {
        for (int st = 0; st < n_states; st++) {
            int nst = st, tmp = st;
            for (int j = 0; j < a; j++) {
                int d = tmp % 3; tmp /= 3;
                if (((u >> j) & 1) && d < 2) nst += pow3[j];
            }
            inc_u[u][st] = nst;
        }
    }
    uint64_t op_pow[25]; op_pow[0] = 1;
    uint64_t qi_pow[75]; qi_pow[0] = 1;
    for (int i = 1; i <= b; i++) op_pow[i] = (op_pow[i - 1] * one_plus) % p;
    for (int i = 1; i <= a * b; i++) qi_pow[i] = (qi_pow[i - 1] * q_inv) % p;

    // Enumerate canonical S_a x S_b orbits of compositions of b into p_cols parts
    int m[8] = {0};
    // Recursive helper via explicit stack or tiny nested loops (p_cols is 4 or 8)
    uint64_t fact_mod[25], inv_fact_mod[25];
    fact_mod[0] = 1;
    for (int i = 1; i <= b; i++) fact_mod[i] = (fact_mod[i - 1] * (uint64_t)i) % p;
    for (int i = 0; i <= b; i++) inv_fact_mod[i] = pow_mod_u64(fact_mod[i], p - 2, p);

    // Inline DFS using a small recursive inner function is not standard C; use iterative stack!
    int depth = 0;
    int rem_st[9];
    int val_st[9];
    rem_st[0] = b;
    val_st[0] = 0;
    uint64_t dp[27], ndp[27];

    while (depth >= 0) {
        if (depth == p_cols - 1) {
            m[depth] = rem_st[depth];
            // Check canonical
            int stab = 0, ok = 1;
            for (int pi = 0; pi < nperms; pi++) {
                int cmp = 0;
                for (int u = 0; u < p_cols; u++) {
                    int mv = m[perms_flat[pi * p_cols + u]];
                    if (mv < m[u]) { cmp = -1; break; }
                    if (mv > m[u]) { cmp = 1; break; }
                }
                if (cmp < 0) { ok = 0; break; }
                if (cmp == 0) stab++;
            }
            if (ok) {
                uint64_t mult = fact_mod[b];
                int r_wt = 0;
                for (int u = 0; u < p_cols; u++) {
                    mult = (mult * inv_fact_mod[m[u]]) % p;
                    r_wt += m[u] * __builtin_popcount(u);
                }
                mult = (mult * (uint64_t)(nperms / stab)) % p;
                uint64_t rf = (mult * qi_pow[r_wt]) % p;
                memset(dp, 0, sizeof(uint64_t) * n_states);
                dp[0] = op_pow[m[0]];
                for (int u = 1; u < p_cols; u++) {
                    for (int step = 0; step < m[u]; step++) {
                        memcpy(ndp, dp, sizeof(uint64_t) * n_states);
                        for (int st = 0; st < n_states; st++) {
                            if (dp[st]) {
                                int nst = inc_u[u][st];
                                ndp[nst] = (ndp[nst] + dp[st] * q_inv) % p;
                            }
                        }
                        memcpy(dp, ndp, sizeof(uint64_t) * n_states);
                    }
                }
                uint64_t inner = 0;
                for (int st = 0; st < n_states; st++) {
                    if (dp[st]) inner = (inner + dp[st] * state_w[st]) % p;
                }
                for (int ci = 0; ci < nc; ci++) {
                    uint64_t vc = pow_mod_u64(inner, (uint64_t)c_list[ci], p);
                    out_vals[ci] = (out_vals[ci] + rf * vc) % p;
                }
            }
            depth--;
            if (depth >= 0) val_st[depth]++;
            continue;
        }
        if (val_st[depth] > rem_st[depth]) {
            depth--;
            if (depth >= 0) val_st[depth]++;
            continue;
        }
        m[depth] = val_st[depth];
        rem_st[depth + 1] = rem_st[depth] - val_st[depth];
        val_st[depth + 1] = 0;
        depth++;
    }
    for (int ci = 0; ci < nc; ci++) {
        out_vals[ci] = (out_vals[ci] * pow_mod_u64(q, (uint64_t)(a + b + c_list[ci]), p)) % p;
    }
}

// ---------------------------------------------------------------------------
// Streaming Exact Orbit Generator with Recursive Stabilizer Expansion,
// S_b-Invariant sig-max Weighting, Transpose Duality, and Exact Weight Checksum
// ---------------------------------------------------------------------------
typedef void (*batch_cb_t)(
    const uint16_t *rows_buf, const uint32_t *wt_buf, size_t n_batch, void *user_ctx
);

typedef struct {
    int orig_r, orig_c;    // target matrix dimensions (a_sub, b)
    int gen_r, gen_c;      // working dimensions (min(a_sub,b), max(a_sub,b))
    int transposed;        // 1 if gen_r == b and gen_c == a_sub (orig_r > orig_c)
    int base_r;            // <= 4
    int nperms;
    int perms[24][16];
    int m_base[16];
    uint64_t primes[7];
    uint64_t inv_k[7][16];
    uint64_t fact_mod[7][25];
    uint64_t inv_fact_mod[7][25];
    uint64_t sum_wt_mod[7];
    uint64_t total_emitted;
    // Stratified sampling mode (stride=1 for full run; stride>1 for pilot benchmark)
    uint64_t stride;
    uint64_t max_emit;
    uint64_t seen_base_orbs;
    // Batch buffer
    uint16_t *rows_buf;
    uint32_t *wt_buf;
    size_t batch_cap;
    size_t batch_len;
    batch_cb_t cb;
    void *user_ctx;
} StreamCtx;

static inline void row_sig(const uint32_t *rows, int r_cnt, int idx, uint64_t *s0, uint64_t *s1) {
    uint32_t ri = rows[idx];
    uint32_t pc = (uint32_t)__builtin_popcount(ri);
    uint64_t a1 = 0, a2 = 0, a3 = 0;
    for (int j = 0; j < r_cnt; j++) {
        if (j == idx) continue;
        uint64_t c = (uint64_t)__builtin_popcount(ri & rows[j]);
        a1 += c;
        a2 += c * c;
        a3 += c * c * c;
    }
    *s0 = ((uint64_t)pc << 40) | (a1 << 20) | a2;
    *s1 = a3;
}

static inline void flush_batch(StreamCtx *ctx) {
    if (ctx->batch_len > 0) {
        ctx->cb(ctx->rows_buf, ctx->wt_buf, ctx->batch_len, ctx->user_ctx);
        ctx->batch_len = 0;
    }
}

static inline void emit_orbit(StreamCtx *ctx, const uint32_t *gen_rows, const uint32_t *wt_mod) {
    if (ctx->max_emit > 0 && ctx->total_emitted >= ctx->max_emit) return;
    uint16_t *dst_r = ctx->rows_buf + ctx->batch_len * (size_t)ctx->orig_r;
    if (!ctx->transposed) {
        for (int i = 0; i < ctx->orig_r; i++) dst_r[i] = (uint16_t)gen_rows[i];
    } else {
        // Transpose gen_r x gen_c -> orig_r (= gen_c) x orig_c (= gen_r)
        for (int i = 0; i < ctx->orig_r; i++) {
            uint16_t mask = 0;
            for (int j = 0; j < ctx->orig_c; j++) {
                if ((gen_rows[j] >> i) & 1u) mask |= (uint16_t)(1u << j);
            }
            dst_r[i] = mask;
        }
    }
    uint32_t *dst_w = ctx->wt_buf + ctx->batch_len * 7;
    for (int pi = 0; pi < 7; pi++) {
        dst_w[pi] = wt_mod[pi];
        ctx->sum_wt_mod[pi] = (ctx->sum_wt_mod[pi] + (uint64_t)wt_mod[pi]) % ctx->primes[pi];
    }
    ctx->batch_len++;
    ctx->total_emitted++;
    if (ctx->batch_len >= ctx->batch_cap) flush_batch(ctx);
}

static void expand_sig_step(StreamCtx *ctx, int cur_r, uint32_t *rows, const uint32_t *wt_mod) {
    if (ctx->max_emit > 0 && ctx->total_emitted >= ctx->max_emit) return;
    if (cur_r == ctx->gen_r) {
        emit_orbit(ctx, rows, wt_mod);
        return;
    }
    int nc = ctx->gen_c;
    uint32_t col_pat[20];
    for (int col = 0; col < nc; col++) {
        uint32_t pat = 0;
        for (int i = 0; i < cur_r; i++) pat |= ((rows[i] >> col) & 1u) << i;
        col_pat[col] = pat;
    }
    uint32_t grp_bits[20][20];
    int grp_cnt[20];
    int n_grp = 0;
    int used[20] = {0};
    for (int col = 0; col < nc; col++) {
        if (used[col]) continue;
        int c = 0;
        for (int col2 = col; col2 < nc; col2++) {
            if (!used[col2] && col_pat[col2] == col_pat[col]) {
                used[col2] = 1;
                grp_bits[n_grp][c++] = (1u << col2);
            }
        }
        grp_cnt[n_grp++] = c;
    }
    uint32_t pref[20][21];
    for (int g = 0; g < n_grp; g++) {
        pref[g][0] = 0;
        for (int k = 1; k <= grp_cnt[g]; k++) pref[g][k] = pref[g][k - 1] | grp_bits[g][k - 1];
    }
    int idx[20] = {0};
    int next_r = cur_r + 1;
    uint32_t nwt[7];
    for (;;) {
        if (ctx->max_emit > 0 && ctx->total_emitted >= ctx->max_emit) return;
        uint32_t rnew = 0;
        uint64_t rmult = 1;
        for (int g = 0; g < n_grp; g++) {
            rnew |= pref[g][idx[g]];
            rmult *= COMB[grp_cnt[g]][idx[g]];
        }
        rows[cur_r] = rnew;
        uint64_t ms0, ms1;
        row_sig(rows, next_r, cur_r, &ms0, &ms1);
        int ok = 1, kmax = 1;
        for (int i = 0; i < cur_r; i++) {
            uint64_t s0, s1;
            row_sig(rows, next_r, i, &s0, &s1);
            if (s0 > ms0 || (s0 == ms0 && s1 > ms1)) { ok = 0; break; }
            if (s0 == ms0 && s1 == ms1) kmax++;
        }
        if (ok) {
            for (int pi = 0; pi < 7; pi++) {
                uint64_t p = ctx->primes[pi];
                uint64_t nw = ((uint64_t)wt_mod[pi] * (rmult % p)) % p;
                nw = (nw * (uint64_t)next_r) % p;
                nw = (nw * ctx->inv_k[pi][kmax]) % p;
                nwt[pi] = (uint32_t)nw;
            }
            expand_sig_step(ctx, next_r, rows, nwt);
        }
        int g = 0;
        while (g < n_grp) {
            idx[g]++;
            if (idx[g] <= grp_cnt[g]) break;
            idx[g] = 0;
            g++;
        }
        if (g == n_grp) break;
    }
}

static void handle_base_orbit(StreamCtx *ctx, int stab) {
    if (ctx->stride > 1) {
        uint64_t cur = ctx->seen_base_orbs++;
        if ((cur % ctx->stride) != 0) return;
    } else {
        ctx->seen_base_orbs++;
    }
    int P = 1 << ctx->base_r;
    uint32_t wt[7];
    uint64_t orb_fac = (uint64_t)(ctx->nperms / stab);
    for (int pi = 0; pi < 7; pi++) {
        uint64_t p = ctx->primes[pi];
        uint64_t w = ctx->fact_mod[pi][ctx->gen_c];
        for (int u = 0; u < P; u++) w = (w * ctx->inv_fact_mod[pi][ctx->m_base[u]]) % p;
        w = (w * orb_fac) % p;
        wt[pi] = (uint32_t)w;
    }
    uint32_t rows[16] = {0};
    int bit = 0;
    for (int u = 0; u < P; u++) {
        for (int t = 0; t < ctx->m_base[u]; t++) {
            for (int j = 0; j < ctx->base_r; j++) {
                if ((u >> j) & 1) rows[j] |= (1u << bit);
            }
            bit++;
        }
    }
    expand_sig_step(ctx, ctx->base_r, rows, wt);
}

static void dfs_base_gen(StreamCtx *ctx, int idx, int rem) {
    if (ctx->max_emit > 0 && ctx->total_emitted >= ctx->max_emit) return;
    int P = 1 << ctx->base_r;
    if (idx == P - 1) {
        ctx->m_base[idx] = rem;
        int stab = 0;
        for (int pi = 0; pi < ctx->nperms; pi++) {
            int cmp = 0;
            for (int u = 0; u < P; u++) {
                int mv = ctx->m_base[ctx->perms[pi][u]];
                if (mv < ctx->m_base[u]) { cmp = -1; break; }
                if (mv > ctx->m_base[u]) { cmp = 1; break; }
            }
            if (cmp < 0) return;
            if (cmp == 0) stab++;
        }
        handle_base_orbit(ctx, stab);
        return;
    }
    for (int v = 0; v <= rem; v++) {
        ctx->m_base[idx] = v;
        dfs_base_gen(ctx, idx + 1, rem - v);
    }
}

static void dfs_base_4(StreamCtx *ctx, int idx, int rem) {
    static const int ORD[16] = {1,2,4,8, 0,3,5,6,7,9,10,11,12,13,14,15};
    if (ctx->max_emit > 0 && ctx->total_emitted >= ctx->max_emit) return;
    if (idx == 15) {
        ctx->m_base[ORD[15]] = rem;
        int stab = 0;
        for (int pi = 0; pi < 24; pi++) {
            int cmp = 0;
            for (int k = 0; k < 16; k++) {
                int u = ORD[k];
                int mv = ctx->m_base[ctx->perms[pi][u]];
                if (mv < ctx->m_base[u]) { cmp = -1; break; }
                if (mv > ctx->m_base[u]) { cmp = 1; break; }
            }
            if (cmp < 0) return;
            if (cmp == 0) stab++;
        }
        handle_base_orbit(ctx, stab);
        return;
    }
    int lo = (idx >= 1 && idx <= 3) ? ctx->m_base[ORD[idx - 1]] : 0;
    int max_v = (idx < 3) ? (rem / (4 - idx)) : rem;
    for (int v = lo; v <= max_v; v++) {
        ctx->m_base[ORD[idx]] = v;
        dfs_base_4(ctx, idx + 1, rem - v);
    }
}

uint64_t stream_orbits_c(
    int orig_r, int orig_c,
    const uint64_t *primes7,
    const int *perms_flat, int nperms,
    size_t batch_cap,
    uint64_t stride, uint64_t max_emit,
    batch_cb_t cb, void *user_ctx,
    uint64_t *out_sum_wt_mod7,
    uint64_t *out_base_orbs
) {
    init_tables();
    StreamCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.orig_r = orig_r;
    ctx.orig_c = orig_c;
    if (orig_r <= orig_c) {
        ctx.gen_r = orig_r; ctx.gen_c = orig_c; ctx.transposed = 0;
    } else {
        ctx.gen_r = orig_c; ctx.gen_c = orig_r; ctx.transposed = 1;
    }
    ctx.base_r = (ctx.gen_r < 4) ? ctx.gen_r : 4;
    ctx.nperms = nperms;
    int P = 1 << ctx.base_r;
    for (int pi = 0; pi < nperms; pi++)
        for (int u = 0; u < P; u++) ctx.perms[pi][u] = perms_flat[pi * P + u];
    for (int pi = 0; pi < 7; pi++) {
        uint64_t p = primes7[pi];
        ctx.primes[pi] = p;
        for (int k = 1; k < 16; k++) ctx.inv_k[pi][k] = pow_mod_u64((uint64_t)k, p - 2, p);
        ctx.fact_mod[pi][0] = 1;
        for (int i = 1; i <= 24; i++) ctx.fact_mod[pi][i] = (ctx.fact_mod[pi][i - 1] * (uint64_t)i) % p;
        for (int i = 0; i <= 24; i++) ctx.inv_fact_mod[pi][i] = pow_mod_u64(ctx.fact_mod[pi][i], p - 2, p);
    }
    ctx.stride = (stride == 0) ? 1 : stride;
    ctx.max_emit = max_emit;
    ctx.batch_cap = batch_cap;
    ctx.cb = cb;
    ctx.user_ctx = user_ctx;
    ctx.rows_buf = (uint16_t *)malloc(batch_cap * (size_t)orig_r * sizeof(uint16_t));
    ctx.wt_buf = (uint32_t *)malloc(batch_cap * 7 * sizeof(uint32_t));
    if (!ctx.rows_buf || !ctx.wt_buf) {
        free(ctx.rows_buf); free(ctx.wt_buf);
        return 0;
    }

    if (ctx.base_r == 4) dfs_base_4(&ctx, 0, ctx.gen_c);
    else dfs_base_gen(&ctx, 0, ctx.gen_c);
    flush_batch(&ctx);

    for (int pi = 0; pi < 7; pi++) out_sum_wt_mod7[pi] = ctx.sum_wt_mod[pi];
    if (out_base_orbs) *out_base_orbs = ctx.seen_base_orbs;
    free(ctx.rows_buf);
    free(ctx.wt_buf);
    return ctx.total_emitted;
}
"""

_MAP6_C_LIB: ctypes.CDLL | None = None
_MAP6_C_TMPDIR: Path | None = None

BATCH_CB_TYPE = ctypes.CFUNCTYPE(
    None,
    ctypes.POINTER(ctypes.c_uint16),
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_size_t,
    ctypes.c_void_p,
)


def get_map6_host_lib() -> ctypes.CDLL:
    """Compile (once per process into `tempfile.mkdtemp()`) and return the MAP-6 C helper library."""
    global _MAP6_C_LIB, _MAP6_C_TMPDIR
    if _MAP6_C_LIB is not None:
        return _MAP6_C_LIB
    tmp_dir = Path(tempfile.mkdtemp(prefix="physproof_map6_host_"))
    _MAP6_C_TMPDIR = tmp_dir
    atexit.register(lambda d=tmp_dir: shutil.rmtree(d, ignore_errors=True))
    c_path = tmp_dir / "map6_host.c"
    so_path = tmp_dir / "map6_host.so"
    c_path.write_text(MAP6_HOST_C_SRC, encoding="utf-8")
    subprocess.run(
        ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(c_path), "-o", str(so_path)],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.solve_small_a_mod_p.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.stream_orbits_c.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_uint64, ctypes.c_uint64,
        BATCH_CB_TYPE, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.stream_orbits_c.restype = ctypes.c_uint64
    _MAP6_C_LIB = lib
    return lib


def _build_perms_flat(r: int) -> tuple[Any, int]:
    p_cols = 1 << r
    perms: list[int] = []
    for perm in itertools.permutations(range(r)):
        for u in range(p_cols):
            v = 0
            for j in range(r):
                if (u >> j) & 1:
                    v |= 1 << perm[j]
            perms.append(v)
    nperms = math.factorial(r)
    return (ctypes.c_int * len(perms))(*perms), nperms


# ---------------------------------------------------------------------------
# Pure-Stdlib CUDA Driver API Engine (`libcuda.so.1` PTX 8.0 JIT)
# ---------------------------------------------------------------------------
CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8


class Map6CudaEngine:
    """Zero-dependency `libcuda.so.1` PTX 8.0 runner for MAP-6 exact cyclotomic SOS kernels."""

    def __init__(self, device_index: int = 0) -> None:
        verify_crt_primes_mod8()
        self.cuda = ctypes.CDLL("libcuda.so.1")
        self._bind_api()
        self._check(self.cuda.cuInit(0), "cuInit")
        dev = ctypes.c_int()
        self._check(self.cuda.cuDeviceGet(ctypes.byref(dev), device_index), "cuDeviceGet")
        self.dev = dev
        name_buf = ctypes.create_string_buffer(256)
        self._check(self.cuda.cuDeviceGetName(name_buf, 256, dev), "cuDeviceGetName")
        self.device_name = name_buf.value.decode("utf-8", errors="replace").strip()
        self.ctx = ctypes.c_void_p()
        self._check(self.cuda.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, dev), "cuCtxCreate_v2")
        self.mod = ctypes.c_void_p()
        ptx_src = build_map6_ptx_source()
        err_buf = ctypes.create_string_buffer(16384)
        keys = (ctypes.c_int * 2)(5, 6)
        vals = (ctypes.c_void_p * 2)(ctypes.cast(err_buf, ctypes.c_void_p), ctypes.c_void_p(16384))
        rc = self.cuda.cuModuleLoadDataEx(
            ctypes.byref(self.mod), ctypes.create_string_buffer(ptx_src.encode("ascii")), 2, keys, vals
        )
        if rc != 0:
            raise RuntimeError(f"MAP-6 PTX JIT failed rc={rc}: {err_buf.value.decode('utf-8', errors='replace')}")
        self.funcs: dict[str, ctypes.c_void_p] = {}
        for fn_name in ("sos_all3_shared", "direct_mat_ref_gpu", "sos_large_b_global"):
            fn = ctypes.c_void_p()
            self._check(self.cuda.cuModuleGetFunction(ctypes.byref(fn), self.mod, fn_name.encode()), fn_name)
            self.funcs[fn_name] = fn
        # Enable up to 96 KiB dynamic shared memory on sos_all3_shared for b=13 (92,224 B)
        self._check(
            self.cuda.cuFuncSetAttribute(
                self.funcs["sos_all3_shared"],
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                96 * 1024,
            ),
            "cuFuncSetAttribute(sos_all3_shared, 96KB)",
        )
        self.helper = get_map6_host_lib()
        self._upload_prime_tables()

    def _bind_api(self) -> None:
        c = self.cuda
        c.cuInit.argtypes = [ctypes.c_uint]
        c.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        c.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        c.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
        c.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
        c.cuCtxSynchronize.argtypes = []
        c.cuModuleLoadDataEx.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p
        ]
        c.cuModuleUnload.argtypes = [ctypes.c_void_p]
        c.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        c.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        c.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        c.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        c.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t]
        c.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        c.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        c.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]

    @staticmethod
    def _check(rc: int, op: str) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA driver call {op} failed with rc={rc}")

    def alloc(self, nbytes: int) -> ctypes.c_uint64:
        ptr = ctypes.c_uint64()
        self._check(self.cuda.cuMemAlloc_v2(ctypes.byref(ptr), max(1, int(nbytes))), "cuMemAlloc_v2")
        return ptr

    def free(self, ptr: ctypes.c_uint64) -> None:
        if ptr.value:
            self.cuda.cuMemFree_v2(ptr)
            ptr.value = 0

    def memset_zero(self, dptr: ctypes.c_uint64, nbytes: int) -> None:
        self._check(self.cuda.cuMemsetD8_v2(dptr, 0, int(nbytes)), "cuMemsetD8_v2")

    def htod(self, dptr: ctypes.c_uint64, host_ptr: Any, nbytes: int) -> None:
        self._check(self.cuda.cuMemcpyHtoD_v2(dptr, host_ptr, int(nbytes)), "cuMemcpyHtoD_v2")

    def dtoh(self, host_buf: Any, dptr: ctypes.c_uint64, nbytes: int) -> None:
        self._check(self.cuda.cuMemcpyDtoH_v2(ctypes.byref(host_buf), dptr, int(nbytes)), "cuMemcpyDtoH_v2")

    def launch(
        self,
        fn_name: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        params: Sequence[Any],
        *,
        shared_bytes: int = 0,
    ) -> None:
        arr = (ctypes.c_void_p * len(params))(*[ctypes.cast(ctypes.byref(p), ctypes.c_void_p) for p in params])
        self._check(
            self.cuda.cuLaunchKernel(
                self.funcs[fn_name],
                grid[0], grid[1], grid[2],
                block[0], block[1], block[2],
                int(shared_bytes), None, arr, None,
            ),
            f"launch:{fn_name}",
        )

    def sync(self) -> None:
        self._check(self.cuda.cuCtxSynchronize(), "cuCtxSynchronize")

    def _upload_prime_tables(self) -> None:
        primes = [spec[0] for spec in CRT_30BIT_MOD8_PRIMES]
        mus = [(1 << 62) // p for p in primes]
        w8s = [spec[1] for spec in CRT_30BIT_MOD8_PRIMES]
        ivs = [spec[2] for spec in CRT_30BIT_MOD8_PRIMES]
        w3s = [pow(w8, 3, p) for p, w8, _ in CRT_30BIT_MOD8_PRIMES]
        # 7 primes x 7 roots x 8 powers: root 0=-1, 1=+I, 2=-I, 3=w, 4=w^3, 5=w^5, 6=w^7
        qinv_flat: list[int] = []
        self.roots_by_prime: list[list[int]] = []
        for p, w8, iv in CRT_30BIT_MOD8_PRIMES:
            roots = [
                p - 1,
                iv,
                p - iv,
                w8,
                pow(w8, 3, p),
                pow(w8, 5, p),
                pow(w8, 7, p),
            ]
            self.roots_by_prime.append(roots)
            for q in roots:
                qi = pow(q, p - 2, p)
                cur = 1
                for _k in range(8):
                    qinv_flat.append(cur)
                    cur = (cur * qi) % p

        self.primes_c = (ctypes.c_uint64 * 7)(*primes)
        mus_c = (ctypes.c_uint64 * 7)(*mus)
        w8s_c = (ctypes.c_uint32 * 7)(*w8s)
        ivs_c = (ctypes.c_uint32 * 7)(*ivs)
        w3s_c = (ctypes.c_uint32 * 7)(*w3s)
        qinv_c = (ctypes.c_uint32 * len(qinv_flat))(*qinv_flat)

        self.d_primes = self.alloc(ctypes.sizeof(self.primes_c))
        self.d_mus = self.alloc(ctypes.sizeof(mus_c))
        self.d_w8 = self.alloc(ctypes.sizeof(w8s_c))
        self.d_iv = self.alloc(ctypes.sizeof(ivs_c))
        self.d_w3 = self.alloc(ctypes.sizeof(w3s_c))
        self.d_qinv = self.alloc(ctypes.sizeof(qinv_c))
        self.htod(self.d_primes, ctypes.byref(self.primes_c), ctypes.sizeof(self.primes_c))
        self.htod(self.d_mus, ctypes.byref(mus_c), ctypes.sizeof(mus_c))
        self.htod(self.d_w8, ctypes.byref(w8s_c), ctypes.sizeof(w8s_c))
        self.htod(self.d_iv, ctypes.byref(ivs_c), ctypes.sizeof(ivs_c))
        self.htod(self.d_w3, ctypes.byref(w3s_c), ctypes.sizeof(w3s_c))
        self.htod(self.d_qinv, ctypes.byref(qinv_c), ctypes.sizeof(qinv_c))

    def close(self) -> None:
        for attr in ("d_primes", "d_mus", "d_w8", "d_iv", "d_w3", "d_qinv"):
            dp = getattr(self, attr, None)
            if dp is not None:
                self.free(dp)
        if getattr(self, "mod", None) and self.mod.value:
            self.cuda.cuModuleUnload(self.mod)
            self.mod.value = 0
        if getattr(self, "ctx", None) and self.ctx.value:
            self.cuda.cuCtxDestroy_v2(self.ctx)
            self.ctx.value = 0

    def __enter__(self) -> Map6CudaEngine:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Exact Small-a Solver (a in {1, 2, 3}, runs in milliseconds on CPU)
    # ------------------------------------------------------------------
    def solve_small_a_group(
        self, a: int, b: int, c_list: Sequence[int], *, pi_only: bool = False
    ) -> dict[int, list[int] | int]:
        c_sorted = sorted(int(c) for c in c_list)
        c_arr = (ctypes.c_int * len(c_sorted))(*c_sorted)
        out_c = (ctypes.c_uint64 * len(c_sorted))()
        perms_c, nperms = _build_perms_flat(a) if a >= 2 else ((ctypes.c_int * 1)(0), 1)
        root_indices = [0] if pi_only else list(range(7))
        # raw[ci][pi][root]
        raw = [[[0] * 7 for _ in range(7)] for _ in range(len(c_sorted))]
        for pi, (p, _w8, _iv) in enumerate(CRT_30BIT_MOD8_PRIMES):
            for ri in root_indices:
                q = self.roots_by_prime[pi][ri]
                self.helper.solve_small_a_mod_p(
                    a, b, c_arr, len(c_sorted), ctypes.c_uint64(q), ctypes.c_uint64(p),
                    perms_c, nperms, out_c,
                )
                for ci in range(len(c_sorted)):
                    raw[ci][pi][ri] = int(out_c[ci])
        return self._reconstruct_group(a, b, c_sorted, raw, pi_only=pi_only)

    # ------------------------------------------------------------------
    # Exact GPU SOS Solver for a >= 4 (Streaming Batches + Weight Checksum)
    # ------------------------------------------------------------------
    def solve_gpu_group(
        self,
        a: int,
        b: int,
        c_list: Sequence[int],
        *,
        pi_only: bool = False,
        stride: int = 1,
        max_emit: int = 0,
        return_raw_residues: bool = False,
    ) -> tuple[dict[int, Any], dict[str, Any]]:
        if a < 4:
            res = self.solve_small_a_group(a, b, c_list, pi_only=pi_only)
            return res, {"orbits_emitted": 0, "elapsed_s": 0.0, "checksum_ok": True}

        c_sorted = sorted(int(c) for c in c_list)
        a_sub = a - 1
        nb = 1 << b
        do_all3 = 0 if pi_only else 1
        use_global = b >= 14

        # Split c_sorted into consecutive chunks of length <= 4
        c_chunks: list[tuple[int, int, list[int]]] = []
        idx = 0
        while idx < len(c_sorted):
            c0 = c_sorted[idx]
            cnt = 1
            while cnt < 4 and idx + cnt < len(c_sorted) and c_sorted[idx + cnt] == c0 + cnt:
                cnt += 1
            c_chunks.append((c0, cnt, list(range(idx, idx + cnt))))
            idx += cnt

        # Choose batch size to keep VRAM << 1 GiB
        if use_global:
            # Global scratch: batch_cap * (nb + nch * 4 * nb) bytes
            nch = 1 if pi_only else 7
            bytes_per_orb = nb * (1 + 4 * nch)
            batch_cap = max(64, min(2048, (512 * 1024 * 1024) // bytes_per_orb))
            block_x = 256
            shared_bytes = 0
        else:
            batch_cap = 65536 if b <= 10 else (32768 if b == 11 else (16384 if b == 12 else 8192))
            block_x = min(256, max(32, nb))
            shared_bytes = 2112 + (11 if not pi_only else 5) * nb

        d_rows = self.alloc(batch_cap * a_sub * 2)
        d_wt = self.alloc(batch_cap * 7 * 4)
        d_out = self.alloc(4 * 7 * 7 * 8)
        d_gE = self.alloc(batch_cap * nb) if use_global else ctypes.c_uint64(0)
        d_gG = self.alloc(batch_cap * (1 if pi_only else 7) * nb * 4) if use_global else ctypes.c_uint64(0)
        out_h = (ctypes.c_uint64 * (4 * 7 * 7))()

        # Accumulator across batches: raw[ci][pi][root]
        raw = [[[0] * 7 for _ in range(7)] for _ in range(len(c_sorted))]
        t0 = time.time()
        batches_run = [0]

        def on_batch(rows_ptr: Any, wt_ptr: Any, n_batch: int, _uctx: Any) -> None:
            if n_batch == 0:
                return
            self.htod(d_rows, rows_ptr, n_batch * a_sub * 2)
            self.htod(d_wt, wt_ptr, n_batch * 7 * 4)
            for c0, nc, orig_indices in c_chunks:
                self.memset_zero(d_out, nc * 7 * 7 * 8)
                if not use_global:
                    self.launch(
                        "sos_all3_shared",
                        (n_batch, 1, 1),
                        (block_x, 1, 1),
                        [
                            d_rows, d_wt, self.d_primes, self.d_mus, self.d_w8, self.d_iv, self.d_w3, self.d_qinv,
                            ctypes.c_uint32(n_batch), ctypes.c_uint32(a_sub), ctypes.c_uint32(b),
                            ctypes.c_uint32(c0), ctypes.c_uint32(nc), ctypes.c_uint32(do_all3),
                            d_out,
                        ],
                        shared_bytes=shared_bytes,
                    )
                else:
                    self.launch(
                        "sos_large_b_global",
                        (n_batch, 1, 1),
                        (block_x, 1, 1),
                        [
                            d_rows, d_wt, self.d_primes, self.d_mus, self.d_w8, self.d_iv, self.d_w3, self.d_qinv,
                            d_gE, d_gG,
                            ctypes.c_uint32(n_batch), ctypes.c_uint32(a_sub), ctypes.c_uint32(b),
                            ctypes.c_uint32(c0), ctypes.c_uint32(nc), ctypes.c_uint32(do_all3),
                            d_out,
                        ],
                    )
                self.sync()
                self.dtoh(out_h, d_out, nc * 7 * 7 * 8)
                for loc_ci, ci in enumerate(orig_indices):
                    for pi, (p, _w8, _iv) in enumerate(CRT_30BIT_MOD8_PRIMES):
                        base_idx = (loc_ci * 7 + pi) * 7
                        if pi_only:
                            raw[ci][pi][0] = (raw[ci][pi][0] + int(out_h[base_idx])) % p
                        else:
                            for ri in range(7):
                                raw[ci][pi][ri] = (raw[ci][pi][ri] + int(out_h[base_idx + ri])) % p
            batches_run[0] += 1

        cb_fn = BATCH_CB_TYPE(on_batch)
        gen_r = min(a_sub, b)
        base_r = min(gen_r, 4)
        perms_c, nperms = _build_perms_flat(base_r)
        sum_wt_c = (ctypes.c_uint64 * 7)()
        base_orbs_c = ctypes.c_uint64(0)

        try:
            emitted = int(
                self.helper.stream_orbits_c(
                    a_sub, b, self.primes_c, perms_c, nperms,
                    batch_cap, ctypes.c_uint64(stride), ctypes.c_uint64(max_emit),
                    cb_fn, None, sum_wt_c, ctypes.byref(base_orbs_c),
                )
            )
        finally:
            for dp in (d_rows, d_wt, d_out, d_gE, d_gG):
                self.free(dp)

        elapsed_s = time.time() - t0
        checksum_ok = True
        if stride == 1 and max_emit == 0:
            for pi, (p, _w8, _iv) in enumerate(CRT_30BIT_MOD8_PRIMES):
                expected_wt = pow(2, a_sub * b, p)
                if int(sum_wt_c[pi]) != expected_wt:
                    raise Map6GuardError(
                        f"Orbit weight checksum FAILED for ({a},{b}) prime {p}: "
                        f"{int(sum_wt_c[pi])} != {expected_wt}"
                    )

        # Multiply by final q^(a + b + c) mod p
        for ci, c_val in enumerate(c_sorted):
            exp_abc = a + b + c_val
            for pi, (p, _w8, _iv) in enumerate(CRT_30BIT_MOD8_PRIMES):
                for ri in ([0] if pi_only else range(7)):
                    q = self.roots_by_prime[pi][ri]
                    raw[ci][pi][ri] = (raw[ci][pi][ri] * pow(q, exp_abc, p)) % p

        meta = {
            "a": a,
            "b": b,
            "c_list": c_sorted,
            "orbits_emitted": emitted,
            "base_orbs_seen": int(base_orbs_c.value),
            "batches": batches_run[0],
            "elapsed_s": round(elapsed_s, 4),
            "checksum_ok": checksum_ok,
            "pi_only": pi_only,
            "stride": stride,
            "max_emit": max_emit,
        }
        if return_raw_residues or stride > 1 or max_emit > 0:
            return {c_sorted[ci]: raw[ci] for ci in range(len(c_sorted))}, meta
        return self._reconstruct_group(a, b, c_sorted, raw, pi_only=pi_only), meta

    # ------------------------------------------------------------------
    # Independent Direct-Matrix Reference Engine (Zero SOS, Zero sig-max!)
    # ------------------------------------------------------------------
    def run_direct_matrix_reference(
        self,
        a: int,
        b: int,
        c_list: Sequence[int],
        *,
        stride: int = 1,
        max_emit: int = 0,
    ) -> dict[int, list[list[int]]]:
        """Independent direct O(2^(2b)) GPU reference (zero SOS) for Gate 6 parity checks."""
        if b > 12:
            raise Map6GuardError(f"Direct-matrix GPU reference requires b <= 12, got b={b}.")
        c_sorted = sorted(int(c) for c in c_list)
        if len(c_sorted) > 4 or any(c_sorted[i] != c_sorted[0] + i for i in range(len(c_sorted))):
            raise Map6GuardError(f"Direct-matrix reference expects <=4 consecutive c values, got {c_sorted}.")
        c0, nc = c_sorted[0], len(c_sorted)
        a_sub = a - 1
        batch_cap = 2048
        d_rows = self.alloc(batch_cap * a_sub * 2)
        d_wt = self.alloc(batch_cap * 7 * 4)
        d_qpow = self.alloc(8 * 4)
        d_qinv_one = self.alloc(8 * 4)
        d_out = self.alloc(nc * 8)
        out_h = (ctypes.c_uint64 * nc)()
        raw = [[[0] * 7 for _ in range(7)] for _ in range(nc)]

        def on_batch(rows_ptr: Any, wt_ptr: Any, n_batch: int, _uctx: Any) -> None:
            if n_batch == 0:
                return
            self.htod(d_rows, rows_ptr, n_batch * a_sub * 2)
            self.htod(d_wt, wt_ptr, n_batch * 7 * 4)
            for pi, (p, _w8, _iv) in enumerate(CRT_30BIT_MOD8_PRIMES):
                mu = (1 << 62) // p
                for ri, q in enumerate(self.roots_by_prime[pi]):
                    qpow_c = (ctypes.c_uint32 * 8)(*[pow(q, k, p) for k in range(8)])
                    qi = pow(q, p - 2, p)
                    qinv_c = (ctypes.c_uint32 * 8)(*[pow(qi, k, p) for k in range(8)])
                    self.htod(d_qpow, ctypes.byref(qpow_c), 32)
                    self.htod(d_qinv_one, ctypes.byref(qinv_c), 32)
                    self.memset_zero(d_out, nc * 8)
                    self.launch(
                        "direct_mat_ref_gpu",
                        (n_batch, 1, 1),
                        (128, 1, 1),
                        [
                            d_rows, d_wt, d_qpow, d_qinv_one,
                            ctypes.c_uint64(p), ctypes.c_uint64(mu),
                            ctypes.c_uint32(n_batch), ctypes.c_uint32(a_sub), ctypes.c_uint32(b),
                            ctypes.c_uint32(c0), ctypes.c_uint32(nc), ctypes.c_uint32(pi),
                            d_out,
                        ],
                    )
                    self.sync()
                    self.dtoh(out_h, d_out, nc * 8)
                    for ci in range(nc):
                        raw[ci][pi][ri] = (raw[ci][pi][ri] + int(out_h[ci])) % p

        cb_fn = BATCH_CB_TYPE(on_batch)
        gen_r = min(a_sub, b)
        base_r = min(gen_r, 4)
        perms_c, nperms = _build_perms_flat(base_r)
        sum_wt_c = (ctypes.c_uint64 * 7)()
        base_orbs_c = ctypes.c_uint64(0)
        try:
            self.helper.stream_orbits_c(
                a_sub, b, self.primes_c, perms_c, nperms,
                batch_cap, ctypes.c_uint64(stride), ctypes.c_uint64(max_emit),
                cb_fn, None, sum_wt_c, ctypes.byref(base_orbs_c),
            )
        finally:
            for dp in (d_rows, d_wt, d_qpow, d_qinv_one, d_out):
                self.free(dp)

        for ci, c_val in enumerate(c_sorted):
            exp_abc = a + b + c_val
            for pi, (p, _w8, _iv) in enumerate(CRT_30BIT_MOD8_PRIMES):
                for ri, q in enumerate(self.roots_by_prime[pi]):
                    raw[ci][pi][ri] = (raw[ci][pi][ri] * pow(q, exp_abc, p)) % p
        return {c_sorted[ci]: raw[ci] for ci in range(nc)}

    @staticmethod
    def _reconstruct_group(
        a: int, b: int, c_sorted: Sequence[int], raw: list[list[list[int]]], *, pi_only: bool
    ) -> dict[int, list[int] | int]:
        out: dict[int, list[int] | int] = {}
        for ci, c_val in enumerate(c_sorted):
            bound = 1 << (b * (a + c_val))
            if pi_only:
                z_pi = crt_reconstruct_signed_mod8(
                    [raw[ci][pi][0] for pi in range(7)], expected_abs_bound=bound
                )
                out[c_val] = z_pi
            else:
                coords_by_prime = [
                    roots7_to_algebraic_coords_mod_p(raw[ci][pi], p, w8, iv)
                    for pi, (p, w8, iv) in enumerate(CRT_30BIT_MOD8_PRIMES)
                ]
                exact_coords = [
                    crt_reconstruct_signed_mod8(
                        [coords_by_prime[pi][k] for pi in range(7)],
                        expected_abs_bound=bound,
                    )
                    for k in range(7)
                ]
                hist8 = algebraic_coords_to_mod8_hist(
                    exact_coords[0], exact_coords[1], exact_coords[2], exact_coords[3:7], a, b, c_val
                )
                out[c_val] = hist8
        return out


# ---------------------------------------------------------------------------
# Multinomial Aggregation, Round-6 Cross-Check & Full Campaign Driver
# ---------------------------------------------------------------------------
def _acquire_gpu_lock(lock_path: Path | None) -> Any:
    if lock_path is None:
        return None
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("w", encoding="utf-8")
    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
    return fh


def _all_groups_for_n_range(n_min: int, n_max: int) -> list[tuple[int, int, list[int]]]:
    """Return sorted unique `(a, b, c_list)` groups covering all triples `1 <= a <= c, b >= 1` with `n_min <= a+b+c <= n_max`."""
    groups: dict[tuple[int, int], set[int]] = {}
    for n in range(n_min, n_max + 1):
        for a in range(1, n):
            for c in range(a, n):
                b = n - a - c
                if b >= 1:
                    groups.setdefault((a, b), set()).add(c)
    return [(a, b, sorted(cs)) for (a, b), cs in sorted(groups.items())]


def _new_groups_for_exact_n(n_target: int) -> list[tuple[int, int, list[int]]]:
    """Return `(a, b, [c])` triples strictly at `a + b + c == n_target` (`1 <= a <= c, b >= 1`)."""
    groups: dict[tuple[int, int], list[int]] = {}
    for a in range(1, n_target):
        for c in range(a, n_target):
            b = n_target - a - c
            if b >= 1:
                groups.setdefault((a, b), []).append(c)
    return [(a, b, sorted(cs)) for (a, b), cs in sorted(groups.items())]


def aggregate_multinomial_totals_mod8(
    layered_hists: dict[tuple[int, int, int], list[int]],
    n_min: int,
    n_max: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Perform exact Z[x]/(x^8-1) binomial inversion for all `(a, c)` pairs and aggregate
    multinomial totals (`fullThreeLayerFinset` & `layeredOrdersFinset`) plus outer-layer `a,c <= 3` totals."""
    # Group by unordered (a, c) with a <= c
    by_ac: dict[tuple[int, int], dict[int, list[int]]] = {}
    for (a, b, c), h8 in layered_hists.items():
        if a <= c:
            by_ac.setdefault((a, c), {})[b] = h8

    full_hists: dict[tuple[int, int, int], list[int]] = {}
    for (a, c), by_b in by_ac.items():
        inv_map = layered_to_full_mod8_histograms(by_b, a, c)
        for b, fh in inv_map.items():
            if b >= 1 and (a, b, c) in layered_hists:
                full_hists[(a, b, c)] = fh

    getcontext().prec = 90
    fact = [math.factorial(i) for i in range(n_max + 1)]
    totals_by_n: dict[str, Any] = {}
    outer3_by_n: dict[str, Any] = {}

    for n in range(n_min, n_max + 1):
        full_tot_h = [0] * MOD8_ORDER
        lay_tot_h = [0] * MOD8_ORDER
        o3_full_h = [0] * MOD8_ORDER
        o3_lay_h = [0] * MOD8_ORDER
        ordered_triples = 0

        # Track sum of |mult * Z(a,b,c; theta)| and dominant symmetric pair for each coupling
        coupling_keys = ("0", "pi_over_4", "pi_over_2", "3pi_over_4", "pi")
        full_abs_sum = {ck: Decimal(0) for ck in coupling_keys}
        lay_abs_sum = {ck: Decimal(0) for ck in coupling_keys}
        full_dom: dict[str, tuple[Decimal, str]] = {ck: (Decimal(-1), "") for ck in coupling_keys}
        lay_dom: dict[str, tuple[Decimal, str]] = {ck: (Decimal(-1), "") for ck in coupling_keys}

        for a in range(1, n):
            for c in range(a, n):
                b = n - a - c
                if b < 1:
                    continue
                if (a, b, c) not in layered_hists:
                    raise Map6GuardError(f"Missing layered histogram for ({a},{b},{c}) at n={n}.")
                lh = layered_hists[(a, b, c)]
                fh = full_hists[(a, b, c)]
                sym = 1 if a == c else 2
                ordered_triples += sym
                mult = fact[n] // (fact[a] * fact[b] * fact[c])
                eff_mult = mult * sym
                prof_label = f"({a},{b},{c})" if sym == 1 else f"({a},{b},{c})x2"

                for r in range(MOD8_ORDER):
                    full_tot_h[r] += eff_mult * fh[r]
                    lay_tot_h[r] += eff_mult * lh[r]
                    if a <= 3 and c <= 3:
                        o3_full_h[r] += eff_mult * fh[r]
                        o3_lay_h[r] += eff_mult * lh[r]

                f_ev = eval_mod8_hist_at_key_couplings(fh)
                l_ev = eval_mod8_hist_at_key_couplings(lh)
                eff_dec = Decimal(eff_mult)
                for ck in coupling_keys:
                    f_w = eff_dec * Decimal(f_ev[ck]["abs"])
                    l_w = eff_dec * Decimal(l_ev[ck]["abs"])
                    full_abs_sum[ck] += f_w
                    lay_abs_sum[ck] += l_w
                    if f_w > full_dom[ck][0]:
                        full_dom[ck] = (f_w, prof_label)
                    if l_w > lay_dom[ck][0]:
                        lay_dom[ck] = (l_w, prof_label)

        full_eval = eval_mod8_hist_at_key_couplings(full_tot_h)
        lay_eval = eval_mod8_hist_at_key_couplings(lay_tot_h)
        for ck in coupling_keys:
            f_abs_tot = Decimal(full_eval[ck]["abs"])
            l_abs_tot = Decimal(lay_eval[ck]["abs"])
            full_eval[ck]["cross_size_cancel_ratio"] = (
                round(float(f_abs_tot / full_abs_sum[ck]), 8) if full_abs_sum[ck] > 0 else 0.0
            )
            full_eval[ck]["dominant_profile"] = full_dom[ck][1]
            lay_eval[ck]["cross_size_cancel_ratio"] = (
                round(float(l_abs_tot / lay_abs_sum[ck]), 8) if lay_abs_sum[ck] > 0 else 0.0
            )
            lay_eval[ck]["dominant_profile"] = lay_dom[ck][1]

        totals_by_n[str(n)] = {
            "n": n,
            "ordered_triples_count": ordered_triples,
            "full_total_orders": str(sum(full_tot_h)),
            "layered_total_orders": str(sum(lay_tot_h)),
            "full_mod8_hist": [str(x) for x in full_tot_h],
            "layered_mod8_hist": [str(x) for x in lay_tot_h],
            "full_couplings": full_eval,
            "layered_couplings": lay_eval,
        }
        outer3_by_n[str(n)] = {
            "n": n,
            "full_total_orders": str(sum(o3_full_h)),
            "layered_total_orders": str(sum(o3_lay_h)),
            "full_couplings": eval_mod8_hist_at_key_couplings(o3_full_h),
            "layered_couplings": eval_mod8_hist_at_key_couplings(o3_lay_h),
        }

    return totals_by_n, outer3_by_n


def aggregate_pi_only_for_n(
    layered_pi_map: dict[tuple[int, int, int], int],
    n_target: int,
) -> dict[str, Any]:
    """Aggregate exact `theta = pi` multinomial totals at `n_target` using scalar binomial inversion."""
    by_ac: dict[tuple[int, int], dict[int, int]] = {}
    for (a, b, c), zp in layered_pi_map.items():
        if a <= c:
            by_ac.setdefault((a, c), {})[b] = zp

    full_pi_map: dict[tuple[int, int, int], int] = {}
    for (a, c), by_b in by_ac.items():
        inv_map = layered_to_full_pi_scalar(by_b, a, c)
        for b, fval in inv_map.items():
            if b >= 1 and (a, b, c) in layered_pi_map:
                full_pi_map[(a, b, c)] = fval

    fact = [math.factorial(i) for i in range(n_target + 1)]
    full_total_orders = 0
    lay_total_orders = 0
    full_z_pi = 0
    lay_z_pi = 0
    full_abs_sum = 0
    lay_abs_sum = 0
    full_dom = (-1, "")
    lay_dom = (-1, "")
    ordered_triples = 0

    for a in range(1, n_target):
        for c in range(a, n_target):
            b = n_target - a - c
            if b < 1:
                continue
            sym = 1 if a == c else 2
            ordered_triples += sym
            mult = fact[n_target] // (fact[a] * fact[b] * fact[c])
            eff_mult = mult * sym
            prof = f"({a},{b},{c})" if sym == 1 else f"({a},{b},{c})x2"
            cnt_lay = 1 << (b * (a + c))
            cnt_full = (((1 << a) - 1) ** b) * (((1 << c) - 1) ** b)
            full_total_orders += eff_mult * cnt_full
            lay_total_orders += eff_mult * cnt_lay

            fz = full_pi_map[(a, b, c)]
            lz = layered_pi_map[(a, b, c)]
            full_z_pi += eff_mult * fz
            lay_z_pi += eff_mult * lz
            fw = eff_mult * abs(fz)
            lw = eff_mult * abs(lz)
            full_abs_sum += fw
            lay_abs_sum += lw
            if fw > full_dom[0]:
                full_dom = (fw, prof)
            if lw > lay_dom[0]:
                lay_dom = (lw, prof)

    def _stats(z_val: int, tot_ord: int, abs_sum: int, dom: str) -> dict[str, Any]:
        log2_tot = math.log2(tot_ord)
        log2_abs = math.log2(abs(z_val)) if z_val != 0 else None
        log_share = (log2_abs / log2_tot) if log2_abs is not None else None
        getcontext().prec = 60
        cancel = float(Decimal(abs(z_val)) / Decimal(abs_sum)) if abs_sum > 0 else 0.0
        return {
            "exact_int": str(z_val),
            "log2_abs": round(log2_abs, 8) if log2_abs is not None else None,
            "log_share": round(log_share, 8) if log_share is not None else None,
            "cross_size_cancel_ratio": round(cancel, 8),
            "dominant_profile": dom,
        }

    return {
        "n": n_target,
        "ordered_triples_count": ordered_triples,
        "full_total_orders": str(full_total_orders),
        "layered_total_orders": str(lay_total_orders),
        "full_pi": _stats(full_z_pi, full_total_orders, full_abs_sum, full_dom[1]),
        "layered_pi": _stats(lay_z_pi, lay_total_orders, lay_abs_sum, lay_dom[1]),
    }


def verify_round6_parity(
    totals_n3_to_n20: dict[str, Any],
    r6_summary_path: Path,
) -> tuple[int, dict[str, Any]]:
    """Verify 0 integer discrepancies against Round 6's committed n=3..20 summary across all 4 key couplings."""
    r6 = json.loads(r6_summary_path.read_text(encoding="utf-8"))
    mt = r6["multinomial_totals_n3_to_n20_33_couplings"]
    max_diff = 0
    checked_bins = 0
    checked_couplings = 0
    for n in range(3, 21):
        sn = str(n)
        ours = totals_n3_to_n20[sn]
        theirs = mt[sn]
        # Collapse Round 6 mod-64 histograms to mod-8 and compare exact integers!
        for fam in ("full", "layered"):
            r6_h64 = [int(x) for x in theirs[f"{fam}_mod64_hist"]]
            r6_h8 = [sum(r6_h64[k] for k in range(r, 64, 8)) for r in range(8)]
            our_h8 = [int(x) for x in ours[f"{fam}_mod8_hist"]]
            for r in range(8):
                diff = abs(our_h8[r] - r6_h8[r])
                if diff > max_diff:
                    max_diff = diff
                checked_bins += 1
            # Compare exact coupling values at j in {0, 8, 16, 24, 32}
            for ck, j in (("0", 0), ("pi_over_4", 8), ("pi_over_2", 16), ("3pi_over_4", 24), ("pi", 32)):
                our_abs = Decimal(ours[f"{fam}_couplings"][ck]["abs"])
                r6_abs = Decimal(theirs[f"{fam}_couplings"][j]["abs"])
                rel = abs(our_abs - r6_abs) / max(Decimal(1), r6_abs)
                if rel > Decimal("1e-18"):
                    raise Map6GuardError(
                        f"Round-6 abs parity mismatch at n={n}, fam={fam}, j={j}: {our_abs} vs {r6_abs}"
                    )
                if ck in ("0", "pi"):
                    d_int = abs(int(ours[f"{fam}_couplings"][ck]["exact_int"]) - int(theirs[f"{fam}_couplings"][j]["exact_int"]))
                    if d_int > max_diff:
                        max_diff = d_int
                checked_couplings += 1
    return max_diff, {
        "checked_n_range": [3, 20],
        "checked_mod8_bins": checked_bins,
        "checked_coupling_values": checked_couplings,
        "max_int_diff": max_diff,
    }


def run_map6_campaign(
    *,
    repo_root: Path,
    out_json_path: Path,
    checkpoint_path: Path | None = None,
    lock_path: Path | None = Path(MAP6_DEFAULT_GPU_LOCK),
    max_wall_time_s: float = MAP6_MAX_WALL_TIME_S,
    max_n_cap: int = MAX_N_SUPPORTED,
) -> dict[str, Any]:
    """Execute the full pre-registered MAP-6 campaign:
      1. Host RAM check + cooperative GPU lock (`0.00 CU`).
      2. Complete `n = 3..20` exact mod-8 histograms + independent CPU oracle (`n = 3..12`)
         + Round-6 exact parity (`n = 3..20`) + dual-engine GPU parity (SOS vs Direct Matrix).
      3. Timing pilot on `n = 18..20` and stratified slices of `n = 21..24`.
      4. Tiered production execution up to the highest `N_max <= max_n_cap` fitting inside `<= max_wall_time_s`.
      5. Exact canonical `k`-layer counts (`L3_full`, `Q_2..Q_6`, `n = 1..24`) & `n = 1..11` `P_n` cross-check.
      6. Fail-closed receipt validation & atomic JSON save.
    """
    t_campaign_start = time.time()
    free_ram_gib = check_free_host_ram_gib(MAP6_MIN_FREE_RAM_GIB)
    r6_summary_path = repo_root / "docs" / "research" / "2026-12-31_gpu4_local_rtx5090_k6_and_n20_summary.json"
    r6_cpu_path = repo_root / "docs" / "research" / "2026-12-30_gpu4_layered_order_sums_cpu_summary.json"

    # Load checkpoint if resuming
    layered_hists: dict[tuple[int, int, int], list[int]] = {}
    group_timings: dict[str, Any] = {}
    prior_wall_s = 0.0
    if checkpoint_path is not None and checkpoint_path.is_file():
        ck = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        for k_str, h_list in ck.get("layered_hists", {}).items():
            a, b, c = (int(x) for x in k_str.split(","))
            layered_hists[(a, b, c)] = [int(x) for x in h_list]
        group_timings = dict(ck.get("group_timings", {}))
        prior_wall_s = float(ck.get("prior_wall_s", 0.0))
        if prior_wall_s == 0.0 and group_timings:
            prior_wall_s = sum(float(v.get("elapsed_s", 0.0)) for v in group_timings.values())
        print(
            f"[MAP-6] Resumed checkpoint with {len(layered_hists)} triples (prior compute {prior_wall_s:.2f}s).",
            flush=True,
        )

    def save_checkpoint() -> None:
        if checkpoint_path is None:
            return
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = checkpoint_path.with_suffix(".json.tmp")
        payload = {
            "layered_hists": {
                f"{a},{b},{c}": [str(x) for x in h] for (a, b, c), h in sorted(layered_hists.items())
            },
            "group_timings": group_timings,
            "prior_wall_s": round(prior_wall_s + (time.time() - t_campaign_start), 2),
        }
        tmp.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(checkpoint_path)

    lk = _acquire_gpu_lock(lock_path)
    try:
        with Map6CudaEngine() as eng:
            print(f"[MAP-6] GPU: {eng.device_name} | Free RAM: {free_ram_gib:.2f} GiB", flush=True)

            # ------------------------------------------------------------------
            # Stage 1: Compute complete n = 3..20 baseline & measure n = 18..20 timing
            # ------------------------------------------------------------------
            t_n20_start = time.time()
            n18_20_time_s = 0.0
            for a, b, c_list in _all_groups_for_n_range(3, 20):
                missing_c = [c for c in c_list if (a, b, c) not in layered_hists]
                if not missing_c:
                    continue
                t_g = time.time()
                res_map, meta = eng.solve_gpu_group(a, b, missing_c, pi_only=False)
                dt_g = time.time() - t_g
                for c_val, h8 in res_map.items():
                    layered_hists[(a, b, c_val)] = h8
                group_timings[f"n<=20:({a},{b})"] = {"elapsed_s": round(dt_g, 4), "orbits": meta["orbits_emitted"], "c_list": missing_c}
                if a + b + max(missing_c) >= 18:
                    n18_20_time_s += dt_g
            dt_n3_to_n20 = time.time() - t_n20_start
            print(f"[MAP-6] Stage 1 complete: all 615 triples for n=3..20 in {dt_n3_to_n20:.2f}s (n=18..20 groups: {n18_20_time_s:.2f}s)", flush=True)
            save_checkpoint()

            # ------------------------------------------------------------------
            # Stage 2: Gate 4 (CPU Oracle n=3..12), Gate 5 (Round-6 Parity n=3..20),
            #          Gate 6 (Dual-Engine SOS vs Direct Matrix Parity)
            # ------------------------------------------------------------------
            t_or = time.time()
            max_cpu_diff = 0
            cpu_triples_checked = 0
            for n in range(3, 13):
                for a in range(1, n):
                    for c in range(a, n):
                        b = n - a - c
                        if b < 1:
                            continue
                        oracle_h = pure_python_cpu_oracle_mod8(a, b, c)
                        gpu_h = layered_hists[(a, b, c)]
                        for r in range(MOD8_ORDER):
                            d_val = abs(oracle_h[r] - gpu_h[r])
                            if d_val > max_cpu_diff:
                                max_cpu_diff = d_val
                        cpu_triples_checked += 1
            dt_oracle = time.time() - t_or
            print(f"[MAP-6] Gate 4 CPU Oracle n=3..12 ({cpu_triples_checked} triples): max_diff={max_cpu_diff} ({dt_oracle:.2f}s)", flush=True)
            if max_cpu_diff != 0:
                raise Map6GuardError(f"CPU oracle mismatch: max_diff={max_cpu_diff}")

            totals_n20, _ = aggregate_multinomial_totals_mod8(layered_hists, 3, 20)
            max_r6_diff, r6_parity_info = verify_round6_parity(totals_n20, r6_summary_path)
            print(f"[MAP-6] Gate 5 Round-6 Parity n=3..20: max_diff={max_r6_diff} ({r6_parity_info['checked_mod8_bins']} bins, {r6_parity_info['checked_coupling_values']} couplings)", flush=True)
            if max_r6_diff != 0:
                raise Map6GuardError(f"Round-6 parity mismatch: max_diff={max_r6_diff}")

            # Gate 6: Dual-Engine SOS vs Direct-Matrix Reference across all 7 primes x 7 roots
            dual_cases = [
                (4, 12, [4], 1, 0),
                (5, 10, [5], 1, 2000),
                (6, 8, [6], 1, 2000),
                (6, 9, [6], 50, 500),
                (6, 10, [6], 200, 500),
            ]
            max_dual_diff = 0
            dual_details: list[dict[str, Any]] = []
            for a, b, cl, st, me in dual_cases:
                t_d0 = time.time()
                sos_raw, sos_meta = eng.solve_gpu_group(a, b, cl, stride=st, max_emit=me, return_raw_residues=True)
                dt_sos = time.time() - t_d0
                t_d1 = time.time()
                dm_raw = eng.run_direct_matrix_reference(a, b, cl, stride=st, max_emit=me)
                dt_dm = time.time() - t_d1
                case_diff = 0
                for c_val in cl:
                    for pi in range(7):
                        for ri in range(7):
                            diff = abs(sos_raw[c_val][pi][ri] - dm_raw[c_val][pi][ri])
                            if diff > case_diff:
                                case_diff = diff
                if case_diff > max_dual_diff:
                    max_dual_diff = case_diff
                dual_details.append({
                    "triple": [a, b, cl[0]],
                    "orbits_checked": sos_meta["orbits_emitted"],
                    "sos_s": round(dt_sos, 4),
                    "direct_mat_s": round(dt_dm, 4),
                    "max_residue_diff": case_diff,
                })
                print(
                    f"[MAP-6] Gate 6 Dual-Engine ({a},{b},{cl[0]}) orbs={sos_meta['orbits_emitted']}: "
                    f"max_diff={case_diff} (SOS={dt_sos:.3f}s vs Direct={dt_dm:.3f}s)",
                    flush=True,
                )
            if max_dual_diff != 0:
                raise Map6GuardError(f"Dual-engine SOS vs direct-matrix mismatch: {max_dual_diff}")

            # ------------------------------------------------------------------
            # Stage 3: Stratified Timing Pilot for n = 21, 22, 23, 24
            # ------------------------------------------------------------------
            # Exact Burnside / empirical ratios to project full tier wall times
            pilot_probes = [
                # (label, n_tier, a, b, c_list, stride, max_emit, est_total_orbs_for_group, pi_only)
                ("n21:(6,9)", 21, 6, 9, [6], 10, 100000, 2_863_860, False),
                ("n22:(6,10)", 22, 6, 10, [6], 20, 100000, 11_181_384, False),
                ("n22:(7,8)", 22, 7, 8, [7], 50, 100000, 22_296_614, False),
                ("n23:(6,11)", 23, 6, 11, [6, 7], 50, 100000, 41_167_626, False),
                ("n23:(7,9)", 23, 7, 9, [7, 8], 100, 100000, 162_558_252, False),
                ("n24:(6,12)_all3", 24, 6, 12, [6], 10, 100000, 145_000_000, False),
                ("n24:(7,10)_all3", 24, 7, 10, [7], 20, 200000, 1_150_000_000, False),
                ("n24:(8,8)_all3", 24, 8, 8, [8], 20, 200000, 650_000_000, False),
                ("n24:(6,12)_pi", 24, 6, 12, [6], 10, 200000, 145_000_000, True),
                ("n24:(7,10)_pi", 24, 7, 10, [7], 20, 400000, 1_150_000_000, True),
                ("n24:(8,8)_pi", 24, 8, 8, [8], 20, 400000, 650_000_000, True),
            ]
            probe_results: dict[str, Any] = {}
            for lbl, nt, a, b, cl, st, me, est_tot, pio in pilot_probes:
                _, pmeta = eng.solve_gpu_group(a, b, cl, pi_only=pio, stride=st, max_emit=me, return_raw_residues=True)
                orbs_done = max(1, pmeta["orbits_emitted"])
                proj_s = pmeta["elapsed_s"] * (est_tot / orbs_done)
                probe_results[lbl] = {
                    "tier_n": nt,
                    "a": a, "b": b, "c_list": cl, "pi_only": pio,
                    "sample_orbits": orbs_done,
                    "sample_s": pmeta["elapsed_s"],
                    "est_total_orbits": est_tot,
                    "projected_group_s": round(proj_s, 2),
                }
                print(
                    f"[MAP-6] Pilot probe {lbl}: {orbs_done:,} orbs in {pmeta['elapsed_s']:.3f}s -> proj {proj_s:.1f}s",
                    flush=True,
                )

            proj_n21_s = max(1.0, probe_results["n21:(6,9)"]["projected_group_s"] * 2.2)
            proj_n22_s = max(
                1.0,
                (probe_results["n22:(6,10)"]["projected_group_s"] + probe_results["n22:(7,8)"]["projected_group_s"]) * 1.6,
            )
            proj_n23_s = (
                probe_results["n23:(6,11)"]["projected_group_s"] + probe_results["n23:(7,9)"]["projected_group_s"]
            ) * 1.35
            proj_n24_all3_s = (
                probe_results["n24:(6,12)_all3"]["projected_group_s"]
                + probe_results["n24:(7,10)_all3"]["projected_group_s"]
                + probe_results["n24:(8,8)_all3"]["projected_group_s"]
            ) * 1.15
            proj_n24_pi_s = (
                probe_results["n24:(6,12)_pi"]["projected_group_s"]
                + probe_results["n24:(7,10)_pi"]["projected_group_s"]
                + probe_results["n24:(8,8)_pi"]["projected_group_s"]
            ) * 1.15

            pilot_summary = {
                "cpu_oracle_n3_to_n12_exact": True,
                "max_cpu_oracle_diff": max_cpu_diff,
                "cpu_oracle_triples_checked": cpu_triples_checked,
                "r6_parity_n3_to_n20_exact": True,
                "max_r6_parity_diff": max_r6_diff,
                "r6_parity_details": r6_parity_info,
                "dual_engine_sos_vs_direct_exact": True,
                "max_dual_engine_diff": max_dual_diff,
                "dual_engine_cases": dual_details,
                "orbit_weight_checksums_verified": True,
                "n3_to_n20_elapsed_s": round(dt_n3_to_n20, 2),
                "n18_to_n20_elapsed_s": round(n18_20_time_s, 2),
                "projected_n21_s": round(proj_n21_s, 2),
                "projected_n22_s": round(proj_n22_s, 2),
                "projected_n21_to_n22_s": round(proj_n21_s + proj_n22_s, 2),
                "projected_n23_s": round(proj_n23_s, 2),
                "projected_n24_all3_s": round(proj_n24_all3_s, 2),
                "projected_n24_pi_only_s": round(proj_n24_pi_s, 2),
                "probes": probe_results,
            }
            validate_map6_pilot_gate(pilot_summary)
            print(
                f"[MAP-6] PILOT GO! Projections: n=21={proj_n21_s:.1f}s, n=22={proj_n22_s:.1f}s, "
                f"n=23={proj_n23_s:.1f}s, n=24(all3)={proj_n24_all3_s:.1f}s, n=24(pi)={proj_n24_pi_s:.1f}s",
                flush=True,
            )

            # ------------------------------------------------------------------
            # Stage 4: Adaptive Production Ladder within <= max_wall_time_s
            # ------------------------------------------------------------------
            n_max_all3 = 20
            n_max_pi = 20
            tier_status: dict[str, Any] = {}
            tier_projections = {21: proj_n21_s, 22: proj_n22_s, 23: proj_n23_s, 24: proj_n24_all3_s}

            for n_target in range(21, min(max_n_cap, MAX_N_SUPPORTED) + 1):
                groups_n = _new_groups_for_exact_n(n_target)
                need_any = any((a, b, c) not in layered_hists for a, b, cl in groups_n for c in cl)
                elapsed_now = prior_wall_s + (time.time() - t_campaign_start)
                rem_budget = max_wall_time_s - elapsed_now
                proj_this = tier_projections[n_target]
                if need_any and proj_this > rem_budget * 0.90:
                    print(
                        f"[MAP-6] Skipping n={n_target} (all 3 couplings): projected {proj_this:.1f}s > "
                        f"90% of remaining budget {rem_budget:.1f}s.",
                        flush=True,
                    )
                    tier_status[f"n={n_target}_all3"] = {
                        "status": "not_run_budget_cap",
                        "projected_s": round(proj_this, 2),
                        "remaining_budget_s": round(rem_budget, 2),
                    }
                    break
                if need_any:
                    print(
                        f"[MAP-6] === Starting Tier n={n_target} (all 3 couplings; proj {proj_this:.1f}s, rem {rem_budget:.1f}s) ===",
                        flush=True,
                    )
                t_tier = time.time()
                for a, b, c_list in groups_n:
                    missing_c = [c for c in c_list if (a, b, c) not in layered_hists]
                    if not missing_c:
                        continue
                    t_g = time.time()
                    res_map, meta = eng.solve_gpu_group(a, b, missing_c, pi_only=False)
                    dt_g = time.time() - t_g
                    for c_val, h8 in res_map.items():
                        layered_hists[(a, b, c_val)] = h8
                    group_timings[f"n={n_target}:({a},{b})"] = {
                        "elapsed_s": round(dt_g, 4),
                        "orbits": meta["orbits_emitted"],
                        "c_list": missing_c,
                    }
                    if dt_g >= 1.0:
                        print(
                            f"  [n={n_target}] ({a},{b},c={missing_c}) orbs={meta['orbits_emitted']:,} "
                            f"done in {dt_g:.2f}s (checksum OK)",
                            flush=True,
                        )
                        save_checkpoint()
                dt_tier = (
                    time.time() - t_tier
                    if need_any
                    else sum(
                        float(v.get("elapsed_s", 0.0))
                        for k, v in group_timings.items()
                        if k.startswith(f"n={n_target}:")
                    )
                )
                n_max_all3 = n_target
                n_max_pi = n_target
                tier_status[f"n={n_target}_all3"] = {
                    "status": "completed",
                    "elapsed_s": round(dt_tier, 2),
                    "unique_triples_added": sum(len(cl) for _, _, cl in groups_n),
                }
                if need_any:
                    print(f"[MAP-6] === Completed Tier n={n_target} (all 3 couplings) in {dt_tier:.2f}s ===", flush=True)
                    save_checkpoint()

            # Check optional n = 24 theta=pi-only tier if n = 23 completed and n = 24 all3 was budget-capped
            n24_pi_only_result: dict[str, Any] | None = None
            k6_r6_parity_ok: bool | None = None
            if n_max_all3 == 23 and max_n_cap >= 24:
                elapsed_now = prior_wall_s + (time.time() - t_campaign_start)
                rem_budget = max_wall_time_s - elapsed_now
                if proj_n24_pi_s <= rem_budget * 0.90:
                    print(
                        f"[MAP-6] === Starting Tier n=24 (theta=pi only; proj {proj_n24_pi_s:.1f}s, rem {rem_budget:.1f}s) ===",
                        flush=True,
                    )
                    t_pi24 = time.time()
                    layered_pi_map: dict[tuple[int, int, int], int] = {
                        k: sum(v if (r % 2 == 0) else -v for r, v in enumerate(h))
                        for k, h in layered_hists.items()
                    }
                    groups_24 = _new_groups_for_exact_n(24)
                    for a, b, c_list in groups_24:
                        t_g = time.time()
                        res_map, meta = eng.solve_gpu_group(a, b, c_list, pi_only=True)
                        dt_g = time.time() - t_g
                        for c_val, zp in res_map.items():
                            layered_pi_map[(a, b, c_val)] = int(zp)
                        group_timings[f"n=24_pi:({a},{b})"] = {
                            "elapsed_s": round(dt_g, 4),
                            "orbits": meta["orbits_emitted"],
                            "c_list": c_list,
                        }
                        if dt_g >= 1.0:
                            print(
                                f"  [n=24 pi] ({a},{b},c={c_list}) orbs={meta['orbits_emitted']:,} "
                                f"done in {dt_g:.2f}s (checksum OK)",
                                flush=True,
                            )
                    # Cross-check (6, 12, 6) against Round 6 exact value!
                    r6_doc = json.loads(r6_summary_path.read_text(encoding="utf-8"))
                    r6_k6 = int(r6_doc["diagonal_k1_to_k6_pi"]["6"]["exact_Z_layered_pi"])
                    if layered_pi_map[(6, 12, 6)] != r6_k6:
                        raise Map6GuardError(
                            f"(6,12,6) pi parity mismatch against Round 6: {layered_pi_map[(6,12,6)]} != {r6_k6}"
                        )
                    k6_r6_parity_ok = True
                    n24_pi_only_result = aggregate_pi_only_for_n(layered_pi_map, 24)
                    n_max_pi = 24
                    tier_status["n=24_pi_only"] = {
                        "status": "completed",
                        "elapsed_s": round(time.time() - t_pi24, 2),
                        "k6_parity_against_round6_exact": True,
                    }
                    print(f"[MAP-6] === Completed Tier n=24 (theta=pi only) in {time.time()-t_pi24:.2f}s (k=6 parity EXACT!) ===", flush=True)
                else:
                    tier_status["n=24_pi_only"] = {
                        "status": "not_run_budget_cap",
                        "projected_s": round(proj_n24_pi_s, 2),
                        "remaining_budget_s": round(rem_budget, 2),
                    }
            elif n_max_all3 == 24:
                r6_doc = json.loads(r6_summary_path.read_text(encoding="utf-8"))
                r6_k6 = int(r6_doc["diagonal_k1_to_k6_pi"]["6"]["exact_Z_layered_pi"])
                z6_ours = sum(v if (r % 2 == 0) else -v for r, v in enumerate(layered_hists[(6, 12, 6)]))
                if z6_ours != r6_k6:
                    raise Map6GuardError(f"(6,12,6) pi parity mismatch: {z6_ours} != {r6_k6}")
                k6_r6_parity_ok = True

            # ------------------------------------------------------------------
            # Stage 5: Final Aggregation, Trend Classification & Canonical k-Layer Table
            # ------------------------------------------------------------------
            totals_all, outer3_all = aggregate_multinomial_totals_mod8(layered_hists, 3, n_max_all3)

            # Classify trends per Section 1.3 pre-registered rules
            trend_verdicts: dict[str, Any] = {}
            for ck in ("pi", "pi_over_2", "pi_over_4"):
                shares = {
                    n: float(totals_all[str(n)]["full_couplings"][ck]["log_share"])
                    for n in range(18, n_max_all3 + 1)
                }
                cancels = {
                    n: float(totals_all[str(n)]["full_couplings"][ck]["cross_size_cancel_ratio"])
                    for n in range(18, n_max_all3 + 1)
                }
                end_n = n_max_all3
                if ck == "pi" and n24_pi_only_result is not None:
                    shares[24] = float(n24_pi_only_result["full_pi"]["log_share"])
                    cancels[24] = float(n24_pi_only_result["full_pi"]["cross_size_cancel_ratio"])
                    end_n = 24
                if end_n >= 22:
                    trend_verdicts[ck] = classify_coupling_trend(shares, cancels, end_n)
                else:
                    trend_verdicts[ck] = {"n_max": end_n, "verdict": "INSUFFICIENT_RANGE"}

            # Exact canonical k-layer counts (n = 1..24) + n = 1..11 P_n census cross-check
            k_layer_counts = compute_canonical_k_layer_counts(max_n=24, max_k=6)
            r6_cpu = json.loads(r6_cpu_path.read_text(encoding="utf-8"))
            all_posets_n1_11: dict[str, Any] = {}
            for n in range(1, 12):
                row = r6_cpu["all_posets_n1_to_n11"][str(n)]
                p_n = int(row["all"]["labelled_count"])
                h3 = int(row["height_3"]["labelled_count"])
                h3f = int(row["height_3_full"]["labelled_count"])
                h4p = int(row["height_ge_4"]["labelled_count"])
                if h3f != int(k_layer_counts["by_n"][str(n)]["L3_full"]):
                    raise Map6GuardError(f"L3_full mismatch against CPU posets census at n={n}!")
                all_posets_n1_11[str(n)] = {
                    "P_n": str(p_n),
                    "height_3": str(h3),
                    "height_3_full": str(h3f),
                    "height_ge_4": str(h4p),
                    "height_3_over_P_n": round(h3 / p_n, 8),
                    "height_3_full_over_P_n": round(h3f / p_n, 8),
                    "height_ge_4_over_P_n": round(h4p / p_n, 8),
                    "height_ge_4_over_height_3": round(h4p / h3, 8) if h3 > 0 else None,
                }

            total_wall_s = prior_wall_s + (time.time() - t_campaign_start)
            receipt: dict[str, Any] = {
                "schema": SCHEMA_MAP6_RECEIPT,
                "kernel_authority": KERNEL_AUTHORITY,
                "epistemic_label": EPISTEMIC_LABEL,
                "b6_status": "missing",
                "cloud_cu_spent": 0.0,
                "device_name": eng.device_name,
                "free_ram_gib_at_start": round(free_ram_gib, 2),
                "plan_path": MAP6_PLAN_PATH,
                "plan_commit": MAP6_PLAN_COMMIT,
                "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "wall_time_s": round(total_wall_s, 2),
                "n_max_all3_completed": n_max_all3,
                "n_max_pi_completed": n_max_pi,
                "crt_primes_30bit_mod8": [list(x) for x in CRT_30BIT_MOD8_PRIMES],
                "crt_recon_count": CRT_30BIT_MOD8_RECON_COUNT,
                "check_primes_verified": True,
                "orbit_weight_checksums_verified": True,
                "mod8_histograms_and_inversion_verified": True,
                "cpu_oracle_n3_to_n12_verified": True,
                "max_cpu_oracle_diff": max_cpu_diff,
                "r6_parity_n3_to_n20_verified": True,
                "max_r6_parity_diff": max_r6_diff,
                "k6_r6_parity_verified": k6_r6_parity_ok,
                "dual_engine_parity_verified": True,
                "max_dual_engine_diff": max_dual_diff,
                "pilot_summary": pilot_summary,
                "tier_status": tier_status,
                "trend_verdicts": trend_verdicts,
                "multinomial_totals_mod8": totals_all,
                "outer_le3_totals_mod8": outer3_all,
                "n24_pi_only_total": n24_pi_only_result,
                "canonical_k_layer_counts_n1_to_n24": k_layer_counts,
                "all_posets_census_n1_to_n11": all_posets_n1_11,
                "group_timings_s": group_timings,
            }
            validate_map6_receipt(receipt)
            out_json_path.parent.mkdir(parents=True, exist_ok=True)
            serialized = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
            out_json_path.write_text(serialized, encoding="utf-8")
            sha = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
            print(
                f"[MAP-6] COMPLETED! n_max_all3={n_max_all3}, n_max_pi={n_max_pi}, "
                f"wall={total_wall_s:.2f}s, sha256={sha}",
                flush=True,
            )
            return receipt
    finally:
        if lk is not None:
            fcntl.flock(lk.fileno(), fcntl.LOCK_UN)
            lk.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MAP-6 Local RTX 5090 Exact Layered-Order Sums (n <= 24)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run full MAP-6 pilot + parity + tiered n=21..24 campaign.")
    p_run.add_argument("--repo", default=".")
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--checkpoint", default=None)
    p_run.add_argument("--lock", default=MAP6_DEFAULT_GPU_LOCK)
    p_run.add_argument("--max-wall-s", type=float, default=MAP6_MAX_WALL_TIME_S)
    p_run.add_argument("--max-n", type=int, default=MAX_N_SUPPORTED)

    p_val = sub.add_parser("validate-receipt", help="Validate an existing MAP-6 JSON receipt fail-closed.")
    p_val.add_argument("--receipt", required=True)

    args = ap.parse_args(argv)
    if args.cmd == "run":
        run_map6_campaign(
            repo_root=Path(args.repo).resolve(),
            out_json_path=Path(args.out),
            checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
            lock_path=Path(args.lock) if args.lock else None,
            max_wall_time_s=float(args.max_wall_s),
            max_n_cap=int(args.max_n),
        )
        return 0
    if args.cmd == "validate-receipt":
        doc = json.loads(Path(args.receipt).read_text(encoding="utf-8"))
        validate_map6_receipt(doc)
        print("MAP-6 RECEIPT VALIDATION: PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
