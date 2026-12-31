#!/usr/bin/env python3
"""GPU-4 Exact Sums Over Layered Orders (4D Benincasa-Dowker Action, `kernel_authority == 0`).

Pure Python >= 3.10 standard-library core (`dependencies = []`, zero PII, zero hardcoded
balances). Implements:

  1. Exact 4D Benincasa-Dowker integer action `M(P) = N_0 - N_1 + 9 N_2 - 16 N_3 + 8 N_4`
     matching `PhysProof/Foundations/Pregeometry/ThreeLayerOscillatingSum4D.lean` and
     `FullThreeLayerOscillatingSum4D.lean` (`S_4(P) = (4 / sqrt(6)) * M(P)`).
  2. Exact orbit-compressed matrix-product sums over `layeredOrdersFinset(a, b, c)`:
       - At angle `pi` (`q = -1`): 7-prime 30-bit CRT (`5` reconstruction primes with
         product `> 1.42e45 > 2 * 2^144` + `2` independent check primes), overflow-free
         in signed `int64`.
       - At all 33 couplings `theta_j = j * pi / 32` (`j = 0..32`): exact 64-point NTT
         modulo 7 distinct 20-bit primes `p == 1 (mod 64)` (`p < 2^20`, so every `float64`
         GEMM dot product up to `b = 12` stays `< 2^52 < 2^53` and bit-exact), recovering
         exact non-negative integer residue histograms `c_r = #{P : M(P) == r (mod 64)}`
         with fail-closed `c_r >= 0`, `sum(c_r) == 2^(b*(a+c))`, and check-prime assertions.
  3. Exact binomial inversion in `Z[x] / (x^64 - 1)` mapping `layeredOrdersFinset`
     histograms to exact non-overlapping `fullThreeLayerFinset` histograms, plus
     80-digit arbitrary-precision evaluation at all 33 couplings (zero cancellation loss).
  4. Fail-closed GPU-4 hardware, budget, sibling-session, CRT, and receipt guards, plus
     a self-contained PyTorch CUDA Colab worker renderer routed through `PaidSession`
     (`U1` first, `h100`/`a100` only for 64-bit arithmetic).

All computed outputs carry `kernel_authority == 0` and `epistemic_label == "computed_not_proved"`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import datetime as dt
from decimal import Decimal, getcontext
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Iterable, Sequence

from campaigns.colab_runner import (
    PROTECTED_SIBLING_PREFIXES,
    PROTECTED_SIBLING_SESSIONS,
    normalize_sku,
)
from campaigns.fleet_arbiter import (
    PER_SLOT_RESERVE_FLOOR_CU,
    TRI_ULTRA_TOTAL_RESERVE_FLOOR_CU,
    SlotPoolState,
)
from campaigns.paid_session import PaidSession, exit_on_sigterm, render_vm_watchdog
from campaigns.r6_gpu_queue import (
    PRECISION_FP64,
    PilotRegistration,
    R6CheckpointState,
    R6GpuQueue,
    R6JobSpec,
    R6SpendLedger,
    canonical_r6_state_dir,
    save_checkpoint_state,
)
from guards.pple_receipt import assert_zero_pii

# ---------------------------------------------------------------------------
# Constants, Primes & Fail-Closed GPU-4 Limits
# ---------------------------------------------------------------------------
SCHEMA_GPU4_RECEIPT = "physproof-gpu4-layered-order-sums/v1"
KERNEL_AUTHORITY: int = 0
EPISTEMIC_LABEL: str = "computed_not_proved"

GPU4_PILOT_MAX_CU: float = 10.0
GPU4_LEGACY_MAX_CU_PER_RUN: float = 15.0
GPU4_LEGACY_MAX_CU_PER_DAY: float = 25.0
GPU4_SESSION_MAX_CU: float = 25.0
GPU4_SESSION_MAX_MINUTES: int = 90
GPU4_LANE_CEILING_CU: float = 600.0

GPU4_ALLOWED_64BIT_SKUS: frozenset[str] = frozenset({"a100", "h100"})
GPU4_BANNED_64BIT_SKUS: frozenset[str] = frozenset({"t4", "l4", "g4", "tpu-v6e", "v6e"})
GPU4_ALLOWED_SLOTS: tuple[str, ...] = ("u1", "u2", "u3")
GPU4_SESSION_PREFIX: str = "exp-gpu4-"
GPU4_SESSION_RE = re.compile(r"^exp-gpu4-[a-z0-9][a-z0-9-]{1,48}$")

# 7 distinct primes < 2^30: first 5 product = 1.427e45 > 2 * 2^144 = 4.460e43; last 2 are check primes.
CRT_30BIT_PRIMES: tuple[int, ...] = (
    1073741789,
    1073741783,
    1073741741,
    1073741723,
    1073741719,
    1073741717,
    1073741689,
)
CRT_30BIT_RECON_COUNT: int = 5

# 7 distinct NTT primes p < 2^20 with p == 1 (mod 64) and primitive 64th root of unity omega_64.
# First 6 product = 1.320e36 > 10^6 * 2^100; 7th is an independent check prime.
# For b <= 12 (2^b = 4096), max float64 dot product is 4096 * (p - 1)^2 < 4.501e15 < 2^52 < 2^53.
NTT_20BIT_PRIMES: tuple[tuple[int, int], ...] = (
    (1048193, 15951),
    (1048129, 74766),
    (1047041, 1041015),
    (1046977, 776690),
    (1046849, 690637),
    (1046657, 854648),
    (1046081, 104728),
)
NTT_20BIT_RECON_COUNT: int = 6
NTT_ORDER: int = 64
NUM_COUPLINGS: int = 33  # theta_j = j * pi / 32 for j = 0..32

# Calibration reference values for fixed layers (k, 2k, k) at coupling angle theta = pi.
CALIBRATION_K_PI: dict[int, int] = {
    1: 2,
    2: 408,
    3: -7759520,
    4: -2768240504960,
    5: -170411638975967135232,
}

# Exact OEIS A000112 (unlabelled posets) and A001035 (labelled posets) for n = 1..11.
OEIS_UNLABELLED_POSETS: dict[int, int] = {
    1: 1,
    2: 2,
    3: 5,
    4: 16,
    5: 63,
    6: 318,
    7: 2045,
    8: 16999,
    9: 183231,
    10: 2567284,
    11: 46749427,
}
OEIS_LABELLED_POSETS: dict[int, int] = {
    1: 1,
    2: 3,
    3: 19,
    4: 219,
    5: 4231,
    6: 130023,
    7: 6129859,
    8: 431723379,
    9: 44511042511,
    10: 6611065248783,
    11: 1396281677105899,
}


class LayeredOrderGuardError(ValueError):
    """Fail-closed error raised on SKU, budget, session, or receipt guard violations."""


class LayeredOrderCrtError(ValueError):
    """Fail-closed error raised on CRT check-prime mismatch or histogram checksum violation."""


# ---------------------------------------------------------------------------
# Fail-Closed Campaign Guards
# ---------------------------------------------------------------------------
def validate_gpu4_sku(sku: str, *, requires_64bit: bool = True) -> str:
    """Enforce A100/H100-only routing for 64-bit GPU-4 runs; ban T4/L4/G4/TPU."""
    norm = normalize_sku(str(sku or ""))
    if requires_64bit and norm in GPU4_BANNED_64BIT_SKUS:
        raise LayeredOrderGuardError(
            f"Banned 64-bit GPU SKU {sku!r} rejected (allowed: {sorted(GPU4_ALLOWED_64BIT_SKUS)})."
        )
    if norm not in GPU4_ALLOWED_64BIT_SKUS:
        raise LayeredOrderGuardError(
            f"Unsupported GPU-4 SKU {sku!r} rejected (allowed: {sorted(GPU4_ALLOWED_64BIT_SKUS)})."
        )
    return norm


def validate_gpu4_session_name(session_name: str) -> str:
    """Enforce isolated `exp-gpu4-*` naming and block any protected sibling session."""
    clean = str(session_name or "").strip()
    if not clean or clean != session_name or clean != clean.lower():
        raise LayeredOrderGuardError(f"Invalid GPU-4 session name: {session_name!r}")
    if clean in PROTECTED_SIBLING_SESSIONS or any(
        clean.startswith(pref) for pref in PROTECTED_SIBLING_PREFIXES
    ):
        raise LayeredOrderGuardError(f"Session name collides with protected sibling: {session_name!r}")
    if not GPU4_SESSION_RE.match(clean):
        raise LayeredOrderGuardError(
            f"GPU-4 session name must match {GPU4_SESSION_RE.pattern!r}, got {session_name!r}"
        )
    return clean


@dataclass(frozen=True)
class Gpu4BudgetDecision:
    slot: str
    sku: str
    mode: str
    estimated_cu: float
    effective_run_cap_cu: float
    lane_after_cu: float
    slot_after_cu: float
    total_after_cu: float


def validate_gpu4_budget(
    *,
    estimated_cu: float,
    mode: str,
    sku: str,
    slot: str = "u1",
    lane_spent_cu: float = 0.0,
    day_spent_cu: float = 0.0,
    slot_balance_cu: float | None = None,
    total_balance_cu: float | None = None,
    queue_cap_active: bool = False,
) -> Gpu4BudgetDecision:
    """Fail-closed CU budget and reserve-floor validation for GPU-4 runs."""
    clean_sku = validate_gpu4_sku(sku, requires_64bit=True)
    clean_slot = str(slot or "").strip().lower()
    if clean_slot not in PER_SLOT_RESERVE_FLOOR_CU:
        raise LayeredOrderGuardError(f"Unknown compute slot {slot!r}; expected one of {GPU4_ALLOWED_SLOTS}.")
    if mode not in ("pilot", "k6_pi", "sweep_n20"):
        raise LayeredOrderGuardError(f"Unknown GPU-4 mode {mode!r}.")

    est = float(estimated_cu)
    lane_spent = float(lane_spent_cu)
    day_spent = float(day_spent_cu)
    if not (math.isfinite(est) and math.isfinite(lane_spent) and math.isfinite(day_spent)):
        raise LayeredOrderGuardError("Non-finite CU parameter rejected.")
    if est <= 0.0 or lane_spent < 0.0 or day_spent < 0.0:
        raise LayeredOrderGuardError("Non-positive estimated_cu or negative spend rejected.")

    if mode == "pilot":
        if est > GPU4_PILOT_MAX_CU:
            raise LayeredOrderGuardError(
                f"Pilot estimate {est:.2f} CU exceeds pilot cap {GPU4_PILOT_MAX_CU:.2f} CU."
            )
        run_cap = GPU4_PILOT_MAX_CU
    elif not queue_cap_active:
        run_cap = GPU4_LEGACY_MAX_CU_PER_RUN
        if est > GPU4_LEGACY_MAX_CU_PER_RUN:
            raise LayeredOrderGuardError(
                f"Pre-queue estimate {est:.2f} CU exceeds legacy per-run cap {GPU4_LEGACY_MAX_CU_PER_RUN:.2f} CU."
            )
        if day_spent + est > GPU4_LEGACY_MAX_CU_PER_DAY:
            raise LayeredOrderGuardError(
                f"Pre-queue daily total {day_spent + est:.2f} CU exceeds legacy daily cap {GPU4_LEGACY_MAX_CU_PER_DAY:.2f} CU."
            )
    else:
        run_cap = GPU4_SESSION_MAX_CU
        if est > GPU4_SESSION_MAX_CU:
            raise LayeredOrderGuardError(
                f"Session estimate {est:.2f} CU exceeds per-session cap {GPU4_SESSION_MAX_CU:.2f} CU."
            )

    if lane_spent + est > GPU4_LANE_CEILING_CU:
        raise LayeredOrderGuardError(
            f"Lane total {lane_spent + est:.2f} CU exceeds GPU-4 ceiling {GPU4_LANE_CEILING_CU:.2f} CU."
        )

    if slot_balance_cu is None or total_balance_cu is None:
        raise LayeredOrderGuardError("Verified slot and total balances are required before starting a paid GPU run.")
    s_bal = float(slot_balance_cu)
    t_bal = float(total_balance_cu)
    if not (math.isfinite(s_bal) and math.isfinite(t_bal)):
        raise LayeredOrderGuardError("Non-finite account balance rejected.")
    slot_floor = PER_SLOT_RESERVE_FLOOR_CU[clean_slot]
    if s_bal - est < slot_floor:
        raise LayeredOrderGuardError(
            f"Slot {clean_slot.upper()} post-run balance breaches reserve floor {slot_floor:.2f} CU."
        )
    if t_bal - est < TRI_ULTRA_TOTAL_RESERVE_FLOOR_CU:
        raise LayeredOrderGuardError(
            f"Total post-run balance breaches combined reserve floor {TRI_ULTRA_TOTAL_RESERVE_FLOOR_CU:.2f} CU."
        )

    return Gpu4BudgetDecision(
        slot=clean_slot,
        sku=clean_sku,
        mode=mode,
        estimated_cu=round(est, 4),
        effective_run_cap_cu=round(run_cap, 4),
        lane_after_cu=round(lane_spent + est, 4),
        slot_after_cu=round(s_bal - est, 4),
        total_after_cu=round(t_bal - est, 4),
    )


def validate_gpu4_receipt(receipt: dict[str, Any]) -> None:
    """Fail-closed validation for GPU-4 receipts: epistemic label, kernel_authority, check primes, zero PII."""
    if not isinstance(receipt, dict):
        raise LayeredOrderGuardError("Receipt must be a JSON object.")
    if receipt.get("kernel_authority") != 0:
        raise LayeredOrderGuardError(f"kernel_authority must be 0, got {receipt.get('kernel_authority')!r}.")
    if receipt.get("epistemic_label") != EPISTEMIC_LABEL:
        raise LayeredOrderGuardError(
            f"epistemic_label must be {EPISTEMIC_LABEL!r}, got {receipt.get('epistemic_label')!r}."
        )
    if receipt.get("check_primes_verified") is not True:
        raise LayeredOrderGuardError("Receipt must record check_primes_verified == True.")
    raw = json.dumps(receipt, sort_keys=True)
    assert_zero_pii(raw, context="gpu4_layered_order_receipt")


# ---------------------------------------------------------------------------
# Multi-Prime CRT & 64-Point NTT Verification Engine (Pure Stdlib)
# ---------------------------------------------------------------------------
def crt_reconstruct_and_verify(
    residues: Sequence[int],
    primes: Sequence[int],
    *,
    num_recon_primes: int,
    signed: bool = True,
    expected_abs_bound: int | None = None,
) -> int:
    """Reconstruct exact integer from first `num_recon_primes` residues and verify all check primes."""
    if len(residues) != len(primes):
        raise LayeredOrderCrtError(f"Length mismatch: {len(residues)} residues vs {len(primes)} primes.")
    if num_recon_primes <= 0 or len(primes) <= num_recon_primes:
        raise LayeredOrderCrtError(
            f"At least one independent check prime is required (got {len(primes)} primes, recon={num_recon_primes})."
        )
    if len(set(primes)) != len(primes):
        raise LayeredOrderCrtError("Duplicate prime in CRT modulus list.")

    recon_primes = primes[:num_recon_primes]
    recon_rems = residues[:num_recon_primes]
    modulus = 1
    for p in recon_primes:
        if p <= 2:
            raise LayeredOrderCrtError(f"Invalid CRT prime: {p}")
        modulus *= p

    value = 0
    for r, p in zip(recon_rems, recon_primes):
        mi = modulus // p
        inv = pow(mi, -1, p)
        value = (value + (r % p) * mi * inv) % modulus

    if signed and value > modulus // 2:
        value -= modulus

    for p_chk, r_chk in zip(primes[num_recon_primes:], residues[num_recon_primes:]):
        if (value % p_chk) != (r_chk % p_chk):
            raise LayeredOrderCrtError(
                f"CRT check-prime mismatch mod {p_chk}: reconstructed {value % p_chk} != observed {r_chk % p_chk}."
            )

    if not signed and value < 0:
        raise LayeredOrderCrtError(f"Expected non-negative CRT value, got {value}.")
    if expected_abs_bound is not None and abs(value) > expected_abs_bound:
        raise LayeredOrderCrtError(
            f"Reconstructed |value|={abs(value)} exceeds exact bound {expected_abs_bound}."
        )
    return value


def inverse_ntt_mod_prime(evals: Sequence[int], prime: int, omega_64: int) -> list[int]:
    """Exact inverse 64-point NTT over F_prime mapping Z(omega^k) -> c_r mod prime."""
    n = len(evals)
    if n != NTT_ORDER:
        raise LayeredOrderCrtError(f"Expected {NTT_ORDER} NTT evaluations, got {n}.")
    if pow(omega_64, n // 2, prime) != prime - 1 or pow(omega_64, n, prime) != 1:
        raise LayeredOrderCrtError(f"Invalid primitive {n}-th root {omega_64} mod {prime}.")
    inv_n = pow(n, -1, prime)
    inv_omega = pow(omega_64, -1, prime)
    # Precompute powers of inv_omega
    w_pows = [1] * n
    for i in range(1, n):
        w_pows[i] = (w_pows[i - 1] * inv_omega) % prime
    out = [0] * n
    for r in range(n):
        acc = 0
        for k in range(n):
            acc = (acc + evals[k] * w_pows[(r * k) % n]) % prime
        out[r] = (acc * inv_n) % prime
    return out


def verify_mod64_histogram(counts: Sequence[int], a: int, b: int, c: int) -> None:
    """Fail-closed check that `counts` is a valid non-negative mod-64 histogram summing to 2^(b*(a+c))."""
    if len(counts) != NTT_ORDER:
        raise LayeredOrderCrtError(f"Expected {NTT_ORDER} histogram bins, got {len(counts)}.")
    if any(x < 0 for x in counts):
        raise LayeredOrderCrtError("Negative count in mod-64 action histogram.")
    expected_total = 1 << (b * (a + c))
    actual_total = sum(counts)
    if actual_total != expected_total:
        raise LayeredOrderCrtError(
            f"Histogram total mismatch for ({a},{b},{c}): {actual_total} != 2^{b*(a+c)} ({expected_total})."
        )


def reconstruct_mod64_histogram_crt(
    evals_by_prime: Sequence[Sequence[int]],
    a: int,
    b: int,
    c: int,
    *,
    ntt_primes: Sequence[tuple[int, int]] = NTT_20BIT_PRIMES,
    num_recon_primes: int = NTT_20BIT_RECON_COUNT,
) -> list[int]:
    """Invert 64-point NTT per prime, CRT-reconstruct exact c_0..c_63, and verify checksums."""
    if len(evals_by_prime) != len(ntt_primes):
        raise LayeredOrderCrtError("evals_by_prime length does not match ntt_primes.")
    per_prime_coeffs = [
        inverse_ntt_mod_prime(ev, p, w) for ev, (p, w) in zip(evals_by_prime, ntt_primes)
    ]
    primes_only = [p for p, _ in ntt_primes]
    bound = 1 << (b * (a + c))
    counts = [
        crt_reconstruct_and_verify(
            [coeffs[r] for coeffs in per_prime_coeffs],
            primes_only,
            num_recon_primes=num_recon_primes,
            signed=False,
            expected_abs_bound=bound,
        )
        for r in range(NTT_ORDER)
    ]
    verify_mod64_histogram(counts, a, b, c)
    return counts


# ---------------------------------------------------------------------------
# Exact 4D Benincasa-Dowker Action & Reference Computations (Pure Stdlib)
# ---------------------------------------------------------------------------
def bd4_interval_weight(m: int) -> int:
    """Exact 4D BD integer weight for an open causal interval of cardinality `m`."""
    if m == 0:
        return -1
    if m == 1:
        return 9
    if m == 2:
        return -16
    if m == 3:
        return 8
    return 0


def bd4_action_int_of_layered(a: int, b: int, c: int, r_rows: Sequence[int], s_cols: Sequence[int]) -> int:
    """Exact reduced 4D BD action M(P) for fixed-layer order (R, S) given as bitmasks in 0..2^b-1."""
    total = a + b + c
    for r in r_rows:
        total -= r.bit_count()
    for s in s_cols:
        total -= s.bit_count()
    for r in r_rows:
        for s in s_cols:
            total += bd4_interval_weight((r & s).bit_count())
    return total


def brute_layered_mod64_histogram(a: int, b: int, c: int) -> tuple[list[int], list[int]]:
    """Exact brute-force mod-64 histograms `(layered, full)` over all 2^(b*(a+c)) orders (small a,b,c)."""
    nb = 1 << b
    all_b = nb - 1
    layered = [0] * NTT_ORDER
    full = [0] * NTT_ORDER
    for r_rows in itertools.product(range(nb), repeat=a):
        r_union = 0
        for r in r_rows:
            r_union |= r
        r_full = r_union == all_b
        r_wt = sum(r.bit_count() for r in r_rows)
        for s_cols in itertools.product(range(nb), repeat=c):
            s_union = 0
            for s in s_cols:
                s_union |= s
            m_val = a + b + c - r_wt - sum(s.bit_count() for s in s_cols)
            for r in r_rows:
                for s in s_cols:
                    m_val += bd4_interval_weight((r & s).bit_count())
            idx = m_val % NTT_ORDER
            layered[idx] += 1
            if r_full and s_union == all_b:
                full[idx] += 1
    verify_mod64_histogram(layered, a, b, c)
    expected_full = ((1 << a) - 1) ** b * ((1 << c) - 1) ** b
    if sum(full) != expected_full:
        raise LayeredOrderCrtError(f"Full count mismatch: {sum(full)} != {expected_full}")
    return layered, full


# ---------------------------------------------------------------------------
# Exact Polynomial Binomial Inversion: layeredOrdersFinset -> fullThreeLayerFinset
# ---------------------------------------------------------------------------
def _poly_mul_mod64(p: Sequence[int], q: Sequence[int]) -> list[int]:
    out = [0] * NTT_ORDER
    for i, a in enumerate(p):
        if a == 0:
            continue
        for j, b in enumerate(q):
            if b:
                out[(i + j) & 63] += a * b
    return out


def _poly_pow_mod64(base: Sequence[int], exp: int) -> list[int]:
    res = [0] * NTT_ORDER
    res[0] = 1
    b = list(base)
    e = exp
    while e > 0:
        if e & 1:
            res = _poly_mul_mod64(res, b)
        e >>= 1
        if e:
            b = _poly_mul_mod64(b, b)
    return res


def nonfull_vertex_poly_mod64(a: int, c: int) -> list[int]:
    """Exact polynomial alpha(a, c; x) = x * ((1 + x^-1)^a + (1 + x^-1)^c - 1) in Z[x]/(x^64 - 1)."""
    one_plus_inv = [0] * NTT_ORDER
    one_plus_inv[0] = 1
    one_plus_inv[63] = 1
    pa = _poly_pow_mod64(one_plus_inv, a)
    pc = _poly_pow_mod64(one_plus_inv, c)
    inner = [pa[i] + pc[i] - (1 if i == 0 else 0) for i in range(NTT_ORDER)]
    # Multiply by x (cyclic shift by +1)
    return [inner[(i - 1) & 63] for i in range(NTT_ORDER)]


def layered_to_full_mod64_histograms(
    layered_by_b: dict[int, Sequence[int]],
    a: int,
    c: int,
) -> dict[int, list[int]]:
    """Exact binomial inversion in Z[x]/(x^64 - 1) from layeredOrdersFinset to fullLayeredOrdersFinset.

    Requires `layered_by_b[k]` for all `0 <= k <= max_b`. Note for `k = 0`, `M = a + c - a*c`
    with 1 order (`layered_by_b[0]` can be omitted and is inferred automatically).
    """
    max_b = max(layered_by_b.keys()) if layered_by_b else 0
    neg_alpha = [-v for v in nonfull_vertex_poly_mod64(a, c)]
    neg_alpha_pows: list[list[int]] = [[1] + [0] * (NTT_ORDER - 1)]
    for _ in range(max_b):
        neg_alpha_pows.append(_poly_mul_mod64(neg_alpha_pows[-1], neg_alpha))

    full_by_b: dict[int, list[int]] = {}
    for b in range(0, max_b + 1):
        acc = [0] * NTT_ORDER
        for k in range(0, b + 1):
            if k == 0 and 0 not in layered_by_b:
                lay_k = [0] * NTT_ORDER
                lay_k[(a + c - a * c) % NTT_ORDER] = 1
            else:
                lay_k = list(layered_by_b[k])
            coeff = math.comb(b, k)
            prod = _poly_mul_mod64(neg_alpha_pows[b - k], lay_k)
            for r in range(NTT_ORDER):
                acc[r] += coeff * prod[r]
        if any(x < 0 for x in acc):
            raise LayeredOrderCrtError(f"Negative inverted full count for ({a},{b},{c}).")
        expected_full = ((1 << a) - 1) ** b * ((1 << c) - 1) ** b
        if sum(acc) != expected_full:
            raise LayeredOrderCrtError(
                f"Inverted full count mismatch for ({a},{b},{c}): {sum(acc)} != {expected_full}."
            )
        full_by_b[b] = acc
    return full_by_b


# ---------------------------------------------------------------------------
# Pure-Stdlib Orbit Enumeration & Modular Layered-Sum Solver
# ---------------------------------------------------------------------------
def _gen_compositions(total: int, parts: int) -> Iterable[tuple[int, ...]]:
    if parts == 1:
        yield (total,)
        return
    for x in range(total + 1):
        for rest in _gen_compositions(total - x, parts - 1):
            yield (x,) + rest


def generate_canonical_row_orbits(a_fix: int, b: int) -> list[tuple[tuple[int, ...], int]]:
    """Return canonical S_{a_fix} x S_b orbits `(m_tuple, total_multiplicity)` for `a_fix` rows of length `b`."""
    p_cols = 1 << a_fix
    fact = [math.factorial(i) for i in range(b + 1)]
    perms: list[tuple[int, ...]] = []
    for p in itertools.permutations(range(a_fix)):
        mp = tuple(
            sum(((u >> j) & 1) << p[j] for j in range(a_fix))
            for u in range(p_cols)
        )
        perms.append(mp)
    n_perms = len(perms)
    orbits: list[tuple[tuple[int, ...], int]] = []
    for m in _gen_compositions(b, p_cols):
        stab = 0
        is_canon = True
        for mp in perms:
            transformed = tuple(m[mp[u]] for u in range(p_cols))
            if transformed < m:
                is_canon = False
                break
            if transformed == m:
                stab += 1
        if not is_canon:
            continue
        denom = 1
        for cnt in m:
            denom *= fact[cnt]
        mult = (fact[b] // denom) * (n_perms // stab)
        orbits.append((m, mult))
    return orbits


def _exact_a1_mod_prime(b: int, c: int, q: int, p: int) -> int:
    q_inv = pow(q, -1, p)
    one_plus_qinv = (1 + q_inv) % p
    w_q = [pow(q, bd4_interval_weight(m) % (p - 1), p) for m in range(5)]
    comb = [[math.comb(n, k) % p for k in range(n + 1)] for n in range(b + 1)]
    total = 0
    for k in range(b + 1):
        inner = 0
        for m in range(k + 1):
            wm = w_q[m if m < 4 else 4]
            inner = (inner + comb[k][m] * pow(q_inv, m, p) % p * wm) % p
        inner = (inner * pow(one_plus_qinv, b - k, p)) % p
        term = comb[b][k] * pow(q_inv, k, p) % p * pow(inner, c, p) % p
        total = (total + term) % p
    return (total * pow(q, a_plus_b_plus_c := (1 + b + c), p)) % p


def _exact_small_a_dp_mod_prime(a: int, b: int, c_list: Sequence[int], q: int, p: int) -> dict[int, int]:
    """Exact capped-count DP over S_a x S_b orbits for small `a` (e.g. a = 2 or 3, any b)."""
    q_inv = pow(q, -1, p)
    one_plus_qinv = (1 + q_inv) % p
    w_q = [pow(q, bd4_interval_weight(m) % (p - 1), p) for m in range(5)]
    comb = [[math.comb(n, k) % p for k in range(n + 1)] for n in range(b + 1)]
    p_cols = 1 << a
    n_states = 5 ** a
    # Decode state index into tuple (k_0..k_{a-1}) in {0..4}^a
    state_w = [1] * n_states
    for st in range(n_states):
        tmp = st
        prod = 1
        for _ in range(a):
            prod = (prod * w_q[tmp % 5]) % p
            tmp //= 5
        state_w[st] = prod

    # Precompute transition table: for each active column pattern u in 1..p_cols-1 and shift t in 0..4,
    # next_state[u][t][st] = capped state after adding t to every bit set in u!
    # Actually just build 1-step increment table inc_u[u][st] (add u once, cap at 4)!
    inc_u: list[list[int]] = [[] for _ in range(p_cols)]
    pow5 = [5 ** j for j in range(a)]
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

    orbits = generate_canonical_row_orbits(a, b)
    totals = {c: 0 for c in c_list}
    q_inv_pows = [pow(q_inv, k, p) for k in range(a * b + 1)]
    one_plus_pows = [pow(one_plus_qinv, k, p) for k in range(b + 1)]

    for m, mult in orbits:
        # Row bitweight = sum_u m[u] * popcount(u)
        r_wt = sum(m[u] * u.bit_count() for u in range(1, p_cols))
        r_factor = (mult % p) * q_inv_pows[r_wt] % p
        # DP over states for s in {0,1}^b
        dp = [0] * n_states
        dp[0] = one_plus_pows[m[0]]
        for u in range(1, p_cols):
            cnt = m[u]
            if cnt == 0:
                continue
            tbl = inc_u[u]
            # Multiply DP by (I + q_inv * Shift_u)^cnt: just apply cnt steps of (dp + q_inv * shift(dp))!
            for _ in range(cnt):
                ndp = dp[:]
                for st, val in enumerate(dp):
                    if val:
                        nst = tbl[st]
                        ndp[nst] = (ndp[nst] + val * q_inv) % p
                dp = ndp
        inner = 0
        for st, val in enumerate(dp):
            if val:
                inner = (inner + val * state_w[st]) % p
        for c in c_list:
            totals[c] = (totals[c] + r_factor * pow(inner, c, p)) % p

    return {c: (totals[c] * pow(q, a + b + c, p)) % p for c in c_list}


def exact_layered_mod_prime_stdlib(
    a: int,
    b: int,
    c: int,
    q: int,
    p: int,
) -> int:
    """Pure-stdlib exact evaluation of Z_layered(a, b, c; q) mod p for any `(a, b, c)`."""
    if a > c:
        a, c = c, a
    if a == 0:
        return (pow(q, b + c, p) * pow((1 + pow(q, -1, p)) % p, b * c, p)) % p
    if b == 0:
        exp = (a + c - a * c) % (p - 1)
        return pow(q, exp, p)
    if a == 1:
        return _exact_a1_mod_prime(b, c, q, p)
    if a in (2, 3):
        return _exact_small_a_dp_mod_prime(a, b, (c,), q, p)[c]

    # General a >= 4: orbit-reduced exact modular matrix product!
    nb = 1 << b
    q_inv = pow(q, -1, p)
    w_q = [pow(q, bd4_interval_weight(m) % (p - 1), p) for m in range(5)]
    d_vec = [pow(q_inv, s.bit_count(), p) for s in range(nb)]
    w_mat = [
        [w_q[min((r & s).bit_count(), 4)] for s in range(nb)]
        for r in range(nb)
    ]
    a_fix = a - 2
    orbits = generate_canonical_row_orbits(a_fix, b)
    total = 0
    for m, mult in orbits:
        rows = [0] * a_fix
        bit = 0
        for u, cnt in enumerate(m):
            for _ in range(cnt):
                for j in range(a_fix):
                    if (u >> j) & 1:
                        rows[j] |= 1 << bit
                bit += 1
        d_orb = d_vec[:]
        r_wt = 1
        for r in rows:
            r_wt = (r_wt * d_vec[r]) % p
            wr = w_mat[r]
            d_orb = [(d_orb[s] * wr[s]) % p for s in range(nb)]
        # Build stabilizer reps for r_{a-1}
        rep_masks = [0]
        rep_mults = [1]
        offset = 0
        for cnt in m:
            if cnt > 0:
                new_masks: list[int] = []
                new_mults: list[int] = []
                for k_u in range(cnt + 1):
                    blk = ((1 << k_u) - 1) << offset
                    w_u = math.comb(cnt, k_u) % p
                    for om, ow in zip(rep_masks, rep_mults):
                        new_masks.append(om | blk)
                        new_mults.append((ow * w_u) % p)
                rep_masks = new_masks
                rep_mults = new_mults
                offset += cnt
        orb_acc = 0
        for r5, rm in zip(rep_masks, rep_mults):
            wr5 = w_mat[r5]
            a_row = [(wr5[s] * d_orb[s]) % p for s in range(nb)]
            rsum = 0
            for r6 in range(nb):
                wr6 = w_mat[r6]
                v = sum(a_row[s] * wr6[s] for s in range(nb)) % p
                rsum = (rsum + d_vec[r6] * pow(v, c, p)) % p
            orb_acc = (orb_acc + rm * d_vec[r5] % p * rsum) % p
        total = (total + (mult % p) * r_wt % p * orb_acc) % p
    return (total * pow(q, a + b + c, p)) % p


def exact_layered_sum_pi_stdlib(a: int, b: int, c: int) -> int:
    """Pure-stdlib exact integer Z_layered(a, b, c; pi) using 7-prime 30-bit CRT."""
    residues = [exact_layered_mod_prime_stdlib(a, b, c, p - 1, p) for p in CRT_30BIT_PRIMES]
    return crt_reconstruct_and_verify(
        residues,
        CRT_30BIT_PRIMES,
        num_recon_primes=CRT_30BIT_RECON_COUNT,
        signed=True,
        expected_abs_bound=1 << (b * (a + c)),
    )


def exact_layered_mod64_histogram_stdlib(
    a: int,
    b: int,
    c: int,
    *,
    ntt_primes: Sequence[tuple[int, int]] = NTT_20BIT_PRIMES,
    num_recon_primes: int = NTT_20BIT_RECON_COUNT,
) -> list[int]:
    """Pure-stdlib exact mod-64 action histogram c_0..c_63 via 64-point NTT + CRT."""
    evals_by_prime: list[list[int]] = []
    for p, omega in ntt_primes:
        ev = [0] * NTT_ORDER
        q = 1
        for k in range(NTT_ORDER):
            if k == 0:
                ev[0] = pow(2, b * (a + c), p)
            else:
                ev[k] = exact_layered_mod_prime_stdlib(a, b, c, q, p)
            q = (q * omega) % p
        evals_by_prime.append(ev)
    return reconstruct_mod64_histogram_crt(
        evals_by_prime, a, b, c, ntt_primes=ntt_primes, num_recon_primes=num_recon_primes
    )


# ---------------------------------------------------------------------------
# High-Precision (80-digit Decimal) 33-Coupling Evaluation
# ---------------------------------------------------------------------------
def _decimal_pi(prec: int = 80) -> Decimal:
    """Compute pi to `prec` decimal digits using Machin's formula (pure stdlib Decimal)."""
    getcontext().prec = prec + 12

    def arctan_inv(n: int) -> Decimal:
        n_dec = Decimal(n)
        n2 = n_dec * n_dec
        term = Decimal(1) / n_dec
        total = term
        k = 1
        while True:
            term = -term / n2
            delta = term / Decimal(2 * k + 1)
            if delta == 0:
                break
            total += delta
            k += 1
        return total

    pi_val = Decimal(4) * (Decimal(4) * arctan_inv(5) - arctan_inv(239))
    getcontext().prec = prec
    return +pi_val


def _decimal_cos_sin(x: Decimal, prec: int = 80) -> tuple[Decimal, Decimal]:
    """Compute (cos(x), sin(x)) to `prec` decimal digits via range reduction + Taylor series."""
    getcontext().prec = prec + 12
    x2 = x * x
    # cos
    c_term = Decimal(1)
    c_sum = c_term
    k = 1
    while True:
        c_term = -c_term * x2 / Decimal((2 * k - 1) * (2 * k))
        if c_term == 0:
            break
        c_sum += c_term
        k += 1
    # sin
    s_term = x
    s_sum = s_term
    k = 1
    while True:
        s_term = -s_term * x2 / Decimal((2 * k) * (2 * k + 1))
        if s_term == 0:
            break
        s_sum += s_term
        k += 1
    getcontext().prec = prec
    return +c_sum, +s_sum


def _precompute_64th_roots_decimal(prec: int = 80) -> list[tuple[Decimal, Decimal]]:
    pi_d = _decimal_pi(prec)
    step = pi_d / Decimal(32)
    roots: list[tuple[Decimal, Decimal]] = []
    for r in range(NTT_ORDER):
        # Exact special angles for 0, 16, 32, 48
        if r == 0:
            roots.append((Decimal(1), Decimal(0)))
        elif r == 16:
            roots.append((Decimal(0), Decimal(1)))
        elif r == 32:
            roots.append((Decimal(-1), Decimal(0)))
        elif r == 48:
            roots.append((Decimal(0), Decimal(-1)))
        else:
            # Reduce angle into [-pi, pi] for fast convergence
            k = r if r <= 32 else r - 64
            roots.append(_decimal_cos_sin(step * Decimal(k), prec))
    return roots


_CACHED_ROOTS_80: list[tuple[Decimal, Decimal]] | None = None


def eval_mod64_histogram_at_33_couplings(
    counts64: Sequence[int],
    *,
    prec: int = 80,
) -> list[dict[str, Any]]:
    """Evaluate exact mod-64 histogram at all 33 couplings theta_j = j*pi/32 (j = 0..32)."""
    global _CACHED_ROOTS_80
    if len(counts64) != NTT_ORDER:
        raise LayeredOrderCrtError(f"Expected {NTT_ORDER} bins, got {len(counts64)}.")
    if prec == 80:
        if _CACHED_ROOTS_80 is None:
            _CACHED_ROOTS_80 = _precompute_64th_roots_decimal(80)
        roots = _CACHED_ROOTS_80
    else:
        roots = _precompute_64th_roots_decimal(prec)

    getcontext().prec = prec
    total_orders = sum(counts64)
    log2_total = math.log2(total_orders) if total_orders > 0 else 0.0
    results: list[dict[str, Any]] = []
    for j in range(NUM_COUPLINGS):
        re_sum = Decimal(0)
        im_sum = Decimal(0)
        for r, cnt in enumerate(counts64):
            if cnt == 0:
                continue
            cr, sr = roots[(j * r) & 63]
            c_dec = Decimal(cnt)
            re_sum += c_dec * cr
            im_sum += c_dec * sr
        norm_sq = re_sum * re_sum + im_sum * im_sum
        abs_val = norm_sq.sqrt() if norm_sq > 0 else Decimal(0)
        # Compute log2(|Z|) safely even for huge Decimals
        if abs_val > 0:
            log10_abs = float(abs_val.log10())
            log2_abs = log10_abs / math.log10(2.0)
            log_share = (log2_abs / log2_total) if log2_total > 0 else None
            norm_ratio = float(abs_val / Decimal(total_orders)) if total_orders > 0 else 0.0
        else:
            log2_abs = None
            log_share = None
            norm_ratio = 0.0
        entry: dict[str, Any] = {
            "j": j,
            "theta_over_pi": f"{j}/32",
            "re": f"{re_sum:.20e}",
            "im": f"{im_sum:.20e}",
            "abs": f"{abs_val:.20e}",
            "log2_abs": round(log2_abs, 8) if log2_abs is not None else None,
            "log_share": round(log_share, 8) if log_share is not None else None,
            "avg_norm": norm_ratio,
        }
        if j == 0:
            entry["exact_int"] = str(total_orders)
        elif j == 32:
            z_pi = sum(cnt if (r % 2 == 0) else -cnt for r, cnt in enumerate(counts64))
            entry["exact_int"] = str(z_pi)
        elif j == 16:
            z_re = sum(cnt * (1 if r % 4 == 0 else (-1 if r % 4 == 2 else 0)) for r, cnt in enumerate(counts64))
            z_im = sum(cnt * (1 if r % 4 == 1 else (-1 if r % 4 == 3 else 0)) for r, cnt in enumerate(counts64))
            entry["exact_gaussian_int"] = [str(z_re), str(z_im)]
        results.append(entry)
    return results


def eval_integer_histogram_at_33_couplings(hist: dict[int | str, int], *, prec: int = 80) -> list[dict[str, Any]]:
    """Collapse an exact full integer histogram `{M: count}` mod 64 and evaluate at all 33 couplings."""
    counts64 = [0] * NTT_ORDER
    for m_key, cnt in hist.items():
        counts64[int(m_key) % NTT_ORDER] += int(cnt)
    return eval_mod64_histogram_at_33_couplings(counts64, prec=prec)


# ---------------------------------------------------------------------------
# Pure-Stdlib Small-n Reference Labelled Poset Enumerator (n <= 5)
# ---------------------------------------------------------------------------
def enumerate_labelled_posets_small(n: int) -> dict[str, Any]:
    """Exact pure-stdlib brute-force enumeration of ALL labelled posets on `Fin n` (for n <= 5 tests)."""
    if n < 1 or n > 5:
        raise ValueError("enumerate_labelled_posets_small is restricted to 1 <= n <= 5.")
    all_mask = (1 << n) - 1
    # Backtrack over strict partial orders on {0..n-1} by topological/bitmask closure check:
    # Actually for n <= 5, generate all directed acyclic transitive relations directly via subsets of pairs!
    # Wait: for n = 5, 2^20 = 1M is too big; instead recurse vertex-by-vertex in arbitrary order or
    # enumerate acyclic orientations of subsets of K_n and test transitivity!
    # Cleanest & super fast for n <= 5: backtrack adjacency row-by-row for a DAG? Even cleaner:
    # For each linear order L (n! <= 120), no — easier: backtrack over upper-triangular? No, labelled poset
    # can have i > j with i < j. Just backtrack over all C(n,2) unordered pairs {i,j}: 3 choices (none, i<j, j<i)!
    # For n = 5: 3^10 = 59,049 total states -> instant (< 0.05s)!
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    up = [0] * n
    down = [0] * n
    stats: dict[str, dict[str, Any]] = {
        t: {"count": 0, "M_hist": {}}
        for t in ("all", "height_1", "height_2", "height_3", "height_3_full", "height_3_nonfull", "height_ge_4")
    }

    def record() -> None:
        # Check transitivity: for every i, j with j in up[i], up[j] must be subset of up[i]!
        for i in range(n):
            ui = up[i]
            rem = ui
            while rem:
                lsb = rem & -rem
                j = lsb.bit_length() - 1
                rem ^= lsb
                if (up[j] & ~ui) != 0:
                    return
        # Compute height & BD4 action
        lvl = [-1] * n
        done = 0
        max_lvl = 0
        while done < n:
            progressed = False
            for i in range(n):
                if lvl[i] != -1:
                    continue
                d = down[i]
                if d == 0:
                    lvl[i] = 0
                    done += 1
                    progressed = True
                else:
                    ml = 0
                    ok = True
                    rem = d
                    while rem:
                        lsb = rem & -rem
                        j = lsb.bit_length() - 1
                        rem ^= lsb
                        if lvl[j] == -1:
                            ok = False
                            break
                        if lvl[j] + 1 > ml:
                            ml = lvl[j] + 1
                    if ok:
                        lvl[i] = ml
                        if ml > max_lvl:
                            max_lvl = ml
                        done += 1
                        progressed = True
            if not progressed:
                return  # cycle (not a poset)
        h = max_lvl + 1
        m_val = n
        for i in range(n):
            ui = up[i]
            rem = ui
            while rem:
                lsb = rem & -rem
                j = lsb.bit_length() - 1
                rem ^= lsb
                k = (ui & down[j]).bit_count()
                m_val += bd4_interval_weight(k)
        # Check FullThreeLayer
        a_mask = sum((1 << i) for i in range(n) if down[i] == 0)
        c_mask = sum((1 << i) for i in range(n) if up[i] == 0)
        b_mask = all_mask ^ a_mask ^ c_mask
        full3 = False
        if (a_mask & c_mask) == 0 and b_mask != 0:
            b_antichain = all(((up[i] & b_mask) == 0) for i in range(n) if (b_mask >> i) & 1)
            all_ac = all(((up[i] & c_mask) == c_mask) for i in range(n) if (a_mask >> i) & 1)
            full3 = b_antichain and all_ac

        buckets = ["all"]
        if h == 1:
            buckets.append("height_1")
        elif h == 2:
            buckets.append("height_2")
        elif h == 3:
            buckets.append("height_3")
            buckets.append("height_3_full" if full3 else "height_3_nonfull")
        else:
            buckets.append("height_ge_4")
        for bk in buckets:
            stats[bk]["count"] += 1
            hist = stats[bk]["M_hist"]
            hist[m_val] = hist.get(m_val, 0) + 1

    def dfs(idx: int) -> None:
        if idx == len(pairs):
            record()
            return
        i, j = pairs[idx]
        # 0: incomparable
        dfs(idx + 1)
        # 1: i < j
        up[i] |= 1 << j
        down[j] |= 1 << i
        dfs(idx + 1)
        up[i] ^= 1 << j
        down[j] ^= 1 << i
        # 2: j < i
        up[j] |= 1 << i
        down[i] |= 1 << j
        dfs(idx + 1)
        up[j] ^= 1 << i
        down[i] ^= 1 << j

    dfs(0)
    return stats


# ---------------------------------------------------------------------------
# Self-Contained PyTorch CUDA Colab Worker Script Renderer
# ---------------------------------------------------------------------------
def render_gpu4_colab_worker_script(
    *,
    mode: str,
    batch_rows: int = 4096,
    checkpoint_every_orbits: int = 20000,
    pilot_k6_sample_orbits: int = 2000,
    checkpoint_path: str = "/content/gpu4_checkpoint.json",
    output_path: str = "/content/gpu4_output.json",
) -> str:
    """Render a zero-PII self-contained PyTorch CUDA worker for Colab A100/H100."""
    if mode not in ("pilot", "k6_pi", "sweep_n20"):
        raise LayeredOrderGuardError(f"Unsupported worker mode: {mode!r}")
    cfg = {
        "mode": mode,
        "batch_rows": int(batch_rows),
        "checkpoint_every_orbits": int(checkpoint_every_orbits),
        "pilot_k6_sample_orbits": int(pilot_k6_sample_orbits),
        "checkpoint_path": checkpoint_path,
        "output_path": output_path,
        "crt_30bit_primes": list(CRT_30BIT_PRIMES),
        "crt_30bit_recon_count": CRT_30BIT_RECON_COUNT,
        "ntt_20bit_primes": [list(x) for x in NTT_20BIT_PRIMES],
        "ntt_20bit_recon_count": NTT_20BIT_RECON_COUNT,
        "calibration_k_pi": {str(k): str(v) for k, v in CALIBRATION_K_PI.items()},
    }
    cfg_json = json.dumps(cfg, sort_keys=True)
    return f'''#!/usr/bin/env python3
"""GPU-4 Colab A100/H100 Exact Multi-Prime CRT Matrix-Product Worker (zero-PII)."""
import ctypes
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import time
import numpy as np
import torch

CFG = json.loads({cfg_json!r})
PRIMES_30 = CFG["crt_30bit_primes"]
RECON_30 = CFG["crt_30bit_recon_count"]
NTT_20 = [tuple(x) for x in CFG["ntt_20bit_primes"]]
RECON_20 = CFG["ntt_20bit_recon_count"]
CALIB_PI = {{int(k): int(v) for k, v in CFG["calibration_k_pi"].items()}}

assert torch.cuda.is_available(), "CUDA GPU required!"
GPU_NAME = torch.cuda.get_device_name(0)
assert any(k in GPU_NAME.upper() for k in ("A100", "H100")), f"64-bit SKU lock failed: {{GPU_NAME}}"
DEVICE = torch.device("cuda")


def crt_verify(residues, primes, num_recon, signed=True, bound=None):
    M = 1
    for p in primes[:num_recon]:
        M *= p
    val = 0
    for r, p in zip(residues[:num_recon], primes[:num_recon]):
        mi = M // p
        val = (val + (r % p) * mi * pow(mi, -1, p)) % M
    if signed and val > M // 2:
        val -= M
    for p_chk, r_chk in zip(primes[num_recon:], residues[num_recon:]):
        assert (val % p_chk) == (r_chk % p_chk), f"Check prime {{p_chk}} mismatch!"
    if not signed:
        assert val >= 0
    if bound is not None:
        assert abs(val) <= bound
    return val


def inv_ntt_64(evals, p, omega):
    inv_n = pow(64, -1, p)
    inv_w = pow(omega, -1, p)
    wp = [1] * 64
    for i in range(1, 64):
        wp[i] = (wp[i - 1] * inv_w) % p
    out = [0] * 64
    for r in range(64):
        acc = 0
        for k in range(64):
            acc = (acc + evals[k] * wp[(r * k) & 63]) % p
        out[r] = (acc * inv_n) % p
    return out


# Compile a tiny C helper on Colab for instant orbit generation (< 0.1s for 787,586 orbits of (6,12,6)!)
ORBIT_C_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint64_t FACT[21];
static void init_fact(void) {{
    FACT[0] = 1;
    for (int i = 1; i <= 20; i++) FACT[i] = FACT[i-1] * (uint64_t)i;
}}

typedef struct {{
    int a_fix, b, P, nperms;
    int perms[720][64];
    int m[64];
    uint8_t *out_m;
    uint64_t *out_mult;
    size_t count, cap;
}} GenCtx;

static void dfs_gen(GenCtx *g, int idx, int rem) {{
    if (idx == g->P - 1) {{
        g->m[idx] = rem;
        int stab = 0;
        for (int pi = 0; pi < g->nperms; pi++) {{
            int cmp = 0;
            for (int u = 0; u < g->P; u++) {{
                int mv = g->m[g->perms[pi][u]];
                if (mv < g->m[u]) {{ cmp = -1; break; }}
                if (mv > g->m[u]) {{ cmp = 1; break; }}
            }}
            if (cmp < 0) return;
            if (cmp == 0) stab++;
        }}
        uint64_t denom = 1;
        for (int u = 0; u < g->P; u++) denom *= FACT[g->m[u]];
        uint64_t mult = (FACT[g->b] / denom) * (uint64_t)(g->nperms / stab);
        if (g->count < g->cap) {{
            for (int u = 0; u < g->P; u++) g->out_m[g->count * g->P + u] = (uint8_t)g->m[u];
            g->out_mult[g->count] = mult;
        }}
        g->count++;
        return;
    }}
    for (int v = 0; v <= rem; v++) {{
        g->m[idx] = v;
        dfs_gen(g, idx + 1, rem - v);
    }}
}}

/* Fast S_4 specialized generator for a_fix=4, b<=12 using bit-weight order pruning! */
static void dfs_gen_4(GenCtx *g, int idx, int rem) {{
    /* Order indices: 1,2,4,8 (singletons, enforce non-decreasing!), then remaining 12 */
    static const int ORD[16] = {{1,2,4,8, 0,3,5,6,7,9,10,11,12,13,14,15}};
    if (idx == 15) {{
        g->m[ORD[15]] = rem;
        int stab = 0;
        for (int pi = 0; pi < 24; pi++) {{
            int cmp = 0;
            for (int k = 0; k < 16; k++) {{
                int u = ORD[k];
                int mv = g->m[g->perms[pi][u]];
                if (mv < g->m[u]) {{ cmp = -1; break; }}
                if (mv > g->m[u]) {{ cmp = 1; break; }}
            }}
            if (cmp < 0) return;
            if (cmp == 0) stab++;
        }}
        uint64_t denom = 1;
        for (int u = 0; u < 16; u++) denom *= FACT[g->m[u]];
        uint64_t mult = (FACT[g->b] / denom) * (uint64_t)(24 / stab);
        if (g->count < g->cap) {{
            for (int u = 0; u < 16; u++) g->out_m[g->count * 16 + u] = (uint8_t)g->m[u];
            g->out_mult[g->count] = mult;
        }}
        g->count++;
        return;
    }}
    int lo = 0;
    if (idx >= 1 && idx <= 3) lo = g->m[ORD[idx - 1]];
    int max_v = rem;
    if (idx < 3) {{
        /* At least (4 - idx) values >= lo must sum to <= rem */
        max_v = rem / (4 - idx);
    }}
    for (int v = lo; v <= max_v; v++) {{
        g->m[ORD[idx]] = v;
        dfs_gen_4(g, idx + 1, rem - v);
    }}
}}

size_t gen_orbits_c(int a_fix, int b, const int *perms_flat, int nperms,
                    uint8_t *out_m, uint64_t *out_mult, size_t cap) {{
    init_fact();
    GenCtx g;
    memset(&g, 0, sizeof(g));
    g.a_fix = a_fix;
    g.b = b;
    g.P = 1 << a_fix;
    g.nperms = nperms;
    g.out_m = out_m;
    g.out_mult = out_mult;
    g.cap = cap;
    for (int pi = 0; pi < nperms; pi++) {{
        for (int u = 0; u < g.P; u++) g.perms[pi][u] = perms_flat[pi * g.P + u];
    }}
    if (a_fix == 4) dfs_gen_4(&g, 0, b);
    else dfs_gen(&g, 0, b);
    return g.count;
}}

/* Fast C helper to expand a slice of orbits [start, end) into flat rep_masks, orbit_ids, and rep_weights! */
size_t expand_orbits_slice(
    int a_fix, int b, const uint8_t *orbs_m, size_t n_orbs,
    int32_t *out_rows,       /* n_orbs * a_fix */
    int32_t *out_rep_masks,  /* cap_reps */
    int32_t *out_rep_orb,    /* cap_reps: local orbit index 0..n_orbs-1 */
    uint64_t *out_rep_mult,  /* cap_reps */
    size_t cap_reps
) {{
    int P = 1 << a_fix;
    uint64_t comb[21][21] = {{{{0}}}};
    for (int n = 0; n <= 20; n++) {{
        comb[n][0] = comb[n][n] = 1;
        for (int k = 1; k < n; k++) comb[n][k] = comb[n-1][k-1] + comb[n-1][k];
    }}
    size_t total_reps = 0;
    int32_t tmp_m[4096];
    uint64_t tmp_w[4096];
    for (size_t oi = 0; oi < n_orbs; oi++) {{
        const uint8_t *m = orbs_m + oi * P;
        int bit = 0;
        for (int j = 0; j < a_fix; j++) out_rows[oi * a_fix + j] = 0;
        for (int u = 0; u < P; u++) {{
            for (int t = 0; t < m[u]; t++) {{
                for (int j = 0; j < a_fix; j++) {{
                    if ((u >> j) & 1) out_rows[oi * a_fix + j] |= (1 << bit);
                }}
                bit++;
            }}
        }}
        int nr = 1;
        tmp_m[0] = 0;
        tmp_w[0] = 1;
        int off = 0;
        for (int u = 0; u < P; u++) {{
            int cnt = m[u];
            if (cnt > 0) {{
                int old_nr = nr;
                for (int k = 1; k <= cnt; k++) {{
                    int blk = ((1 << k) - 1) << off;
                    uint64_t wu = comb[cnt][k];
                    for (int i = 0; i < old_nr; i++) {{
                        tmp_m[nr] = tmp_m[i] | blk;
                        tmp_w[nr] = tmp_w[i] * wu;
                        nr++;
                    }}
                }}
                off += cnt;
            }}
        }}
        for (int i = 0; i < nr; i++) {{
            if (total_reps < cap_reps) {{
                out_rep_masks[total_reps] = tmp_m[i];
                out_rep_orb[total_reps] = (int32_t)oi;
                out_rep_mult[total_reps] = tmp_w[i];
            }}
            total_reps++;
        }}
    }}
    return total_reps;
}}
"""


def compile_orbit_lib():
    src = Path("/tmp/gpu4_orbits.c")
    so = Path("/tmp/gpu4_orbits.so")
    src.write_text(ORBIT_C_SRC, encoding="utf-8")
    subprocess.run(["gcc", "-O3", "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    lib.gen_orbits_c.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t
    ]
    lib.gen_orbits_c.restype = ctypes.c_size_t
    lib.expand_orbits_slice.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t
    ]
    lib.expand_orbits_slice.restype = ctypes.c_size_t
    return lib


ORBIT_LIB = compile_orbit_lib()


def get_orbits_np(a_fix, b):
    P = 1 << a_fix
    perms = []
    for p in itertools.permutations(range(a_fix)):
        for u in range(P):
            v = 0
            for j in range(a_fix):
                if (u >> j) & 1:
                    v |= (1 << p[j])
            perms.append(v)
    nperms = math.factorial(a_fix)
    perms_arr = np.array(perms, dtype=np.int32)
    cap = 1_000_000 if a_fix == 4 else 200_000
    out_m = np.empty((cap, P), dtype=np.uint8)
    out_mult = np.empty(cap, dtype=np.uint64)
    n = ORBIT_LIB.gen_orbits_c(
        a_fix, b,
        perms_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nperms,
        out_m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_mult.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        cap,
    )
    assert n <= cap, f"Orbit cap {{cap}} exceeded: {{n}}"
    assert sum(int(x) for x in out_mult[:n]) == (1 << (a_fix * b)), (
        f"Orbit multiplicity sum mismatch for a_fix={{a_fix}}, b={{b}}"
    )
    return out_m[:n].copy(), out_mult[:n].copy()


def build_W_pi_gpu(b):
    nb = 1 << b
    idx = np.arange(nb, dtype=np.uint32)
    pop = np.zeros(nb, dtype=np.int32)
    for i in range(1, nb):
        pop[i] = pop[i >> 1] + (i & 1)
    inter = pop[idx[:, None] & idx[None, :]]
    W_np = np.where(inter <= 1, -1, 1).astype(np.int8)
    sign_np = np.where((pop & 1) == 0, 1, -1).astype(np.int8)
    W_i8 = torch.from_numpy(W_np).to(DEVICE)
    WT_i8 = W_i8.t().contiguous()
    W_f64 = W_i8.to(torch.float64)
    WT_f64 = W_f64.t().contiguous()
    sign_i8 = torch.from_numpy(sign_np).to(DEVICE)
    sign_i64 = sign_i8.to(torch.int64)
    return W_i8, WT_i8, W_f64, WT_f64, sign_i8, sign_i64


def run_pi_orbits_gpu(
    a, b, c,
    orbs_m, orbs_mult,
    primes,
    *,
    engine="int8",
    batch_rows=4096,
    orbit_start=0,
    orbit_end=None,
    checkpoint_path=None,
    checkpoint_every=20000,
    init_acc=None,
):
    nb = 1 << b
    half = nb // 2
    W_i8, WT_i8, W_f64, WT_f64, sign_i8, sign_i64 = build_W_pi_gpu(b)
    even_mask = sign_i64 == 1
    odd_mask = sign_i64 == -1
    WT_split_i8 = torch.cat([WT_i8[:, even_mask], WT_i8[:, odd_mask]], dim=1).contiguous()
    n_orbs = len(orbs_m) if orbit_end is None else min(len(orbs_m), orbit_end)
    a_fix = a - 2
    n_primes = len(primes)

    # Independent per-prime LUT (used by float64 reference path & fallback when |u|^c >= 2^66)
    lut_list = []
    for p in primes:
        arr = np.empty(2 * nb + 1, dtype=np.int64)
        for v in range(-nb, nb + 1):
            arr[v + nb] = pow(v % p, c, p)
        lut_list.append(torch.from_numpy(arr).to(DEVICE))

    # Fast exact 2-limb int64 LUT (hi * 2^33 + lo = (v/2)^c) for int8 path when (nb/2)^c < 2^66:
    # cuts HBM traffic 3.5x vs 7-prime LUTs, independent of number of primes, with 18-bit int64 headroom!
    BASE_LIMB = 1 << 33
    use_two_limb = (engine == "int8") and (b >= 1) and ((half ** c) < (1 << 66))
    if use_two_limb:
        hi_arr = np.empty(nb + 1, dtype=np.int64)
        lo_arr = np.empty(nb + 1, dtype=np.int64)
        for u in range(-half, half + 1):
            val_exact = u ** c
            hi = val_exact // BASE_LIMB
            lo = val_exact - hi * BASE_LIMB
            hi_arr[u + half] = hi
            lo_arr[u + half] = lo
        lut_hi = torch.from_numpy(hi_arr).to(DEVICE)
        lut_lo = torch.from_numpy(lo_arr).to(DEVICE)
        base_mod_p = [BASE_LIMB % p for p in primes]
        pow2c_mod_p = [pow(2, c, p) for p in primes]

    acc = [0] * n_primes if init_acc is None else list(init_acc)
    acc_gpu = torch.tensor(acc, dtype=torch.int64, device=DEVICE)
    t0 = time.time()
    processed_orbits = orbit_start
    total_rows_done = 0

    # Process orbits in chunks of ~64..512 orbits so expanded rows fit nicely in batch_rows
    chunk_orbits = max(1, batch_rows // max(1, nb // 4))
    oi = orbit_start
    last_ckpt = orbit_start

    while oi < n_orbs:
        oj = min(n_orbs, oi + chunk_orbits)
        sl_m = np.ascontiguousarray(orbs_m[oi:oj])
        sl_mult = orbs_mult[oi:oj]
        n_sl = oj - oi
        cap_reps = n_sl * nb
        out_rows = np.empty((n_sl, a_fix), dtype=np.int32)
        out_rep_masks = np.empty(cap_reps, dtype=np.int32)
        out_rep_orb = np.empty(cap_reps, dtype=np.int32)
        out_rep_mult = np.empty(cap_reps, dtype=np.uint64)
        nreps = ORBIT_LIB.expand_orbits_slice(
            a_fix, b,
            sl_m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), n_sl,
            out_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_rep_masks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_rep_orb.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_rep_mult.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            cap_reps,
        )
        # Build D_sl (n_sl, nb) in int8 on GPU
        rows_t = torch.from_numpy(out_rows).to(DEVICE, dtype=torch.long)
        D_sl = sign_i8.unsqueeze(0).expand(n_sl, nb).clone()
        row_sign_sl = torch.ones(n_sl, dtype=torch.int64, device=DEVICE)
        for j in range(a_fix):
            D_sl *= W_i8[rows_t[:, j]]
            row_sign_sl *= sign_i64[rows_t[:, j]]

        rep_masks_t = torch.from_numpy(out_rep_masks[:nreps]).to(DEVICE, dtype=torch.long)
        rep_orb_t = torch.from_numpy(out_rep_orb[:nreps]).to(DEVICE, dtype=torch.long)
        # Per-row combined weight modulo each prime (computed in int64 on CPU/GPU cleanly!)
        # Note: sl_mult can be up to 12! * 24 ~ 1.1e10 (fits in uint64), rep_mult <= 4096 (fits in uint64)
        orb_mult_for_rep = sl_mult[out_rep_orb[:nreps]]
        rep_mult_arr = out_rep_mult[:nreps]
        row_sign_np = row_sign_sl.cpu().numpy()[out_rep_orb[:nreps]]
        rep_sign_np = sign_i64.cpu().numpy()[out_rep_masks[:nreps]]
        comb_sign_np = row_sign_np * rep_sign_np

        row_wt_mod_gpu = []
        for p in primes:
            w_mod = ((orb_mult_for_rep % p) * (rep_mult_arr % p)) % p
            w_mod = w_mod.astype(np.int64)
            w_mod = np.where(comb_sign_np < 0, (p - w_mod) % p, w_mod)
            row_wt_mod_gpu.append(torch.from_numpy(w_mod).to(DEVICE))

        # Slice expanded rows into GPU GEMM batches of size <= batch_rows
        for rs in range(0, nreps, batch_rows):
            re = min(nreps, rs + batch_rows)
            m_len = re - rs
            rm_b = rep_masks_t[rs:re]
            ro_b = rep_orb_t[rs:re]
            A_i8 = W_i8[rm_b] * D_sl[ro_b]  # (m_len, nb) int8 in {{-1, +1}}
            if engine == "int8":
                # torch._int_mm requires M > 16 and M,K,N multiples of 8 (K=N=nb is power of 2 >= 64)
                wt_use = WT_split_i8 if use_two_limb else WT_i8
                pad_m = max(32, ((m_len + 7) // 8) * 8)
                if pad_m != m_len:
                    A_pad = torch.zeros((pad_m, nb), dtype=torch.int8, device=DEVICE)
                    A_pad[:m_len] = A_i8
                    V_i32 = torch._int_mm(A_pad, wt_use)[:m_len]
                else:
                    V_i32 = torch._int_mm(A_i8.contiguous(), wt_use)
                if use_two_limb:
                    u_idx = ((V_i32 + nb) >> 1).to(torch.long)
                    hi_t = lut_hi[u_idx]
                    lo_t = lut_lo[u_idx]
                    S_hi = hi_t[:, :half].sum(dim=1) - hi_t[:, half:].sum(dim=1)
                    S_lo = lo_t[:, :half].sum(dim=1) - lo_t[:, half:].sum(dim=1)
                    for pi, p in enumerate(primes):
                        inner = torch.remainder(
                            torch.remainder(S_hi, p) * base_mod_p[pi] + torch.remainder(S_lo, p), p
                        )
                        row_sums = torch.remainder(inner * pow2c_mod_p[pi], p)
                        b_sum = torch.remainder(
                            torch.remainder(row_sums * row_wt_mod_gpu[pi][rs:re], p).sum(), p
                        )
                        acc_gpu[pi] = torch.remainder(acc_gpu[pi] + b_sum, p)
                    continue
                V_idx = (V_i32 + nb).to(torch.long)
            elif engine == "float64":
                V_f64 = torch.matmul(A_i8.to(torch.float64), WT_f64)
                V_idx = (torch.round(V_f64).to(torch.int64) + nb)
            else:
                raise ValueError(engine)

            for pi, p in enumerate(primes):
                vc = lut_list[pi][V_idx]  # (m_len, nb) int64 in [0, p-1]
                # sum_{{r6}} sign[r6] * vc[i, r6]: max |val| <= nb * p < 2^42 << 2^63
                row_sums = torch.remainder((vc * sign_i64.unsqueeze(0)).sum(dim=1), p)
                # row_sums * row_wt_mod: product < p^2 < 2^60 << 2^63
                b_sum = torch.remainder(
                    torch.remainder(row_sums * row_wt_mod_gpu[pi][rs:re], p).sum(), p
                )
                acc_gpu[pi] = torch.remainder(acc_gpu[pi] + b_sum, p)

        total_rows_done += nreps
        oi = oj
        processed_orbits = oi
        if checkpoint_path and (oi - last_ckpt >= checkpoint_every or oi == n_orbs):
            torch.cuda.synchronize()
            acc = [int(x) for x in acc_gpu.tolist()]
            ckpt = {{
                "a": a, "b": b, "c": c, "engine": engine,
                "orbit_next": oi, "total_orbits": len(orbs_m),
                "total_rows_done": total_rows_done,
                "elapsed_s": round(time.time() - t0, 3),
                "acc_mod": acc, "primes": primes,
            }}
            tmp_p = Path(checkpoint_path + ".tmp")
            tmp_p.write_text(json.dumps(ckpt, indent=2) + "\\n", encoding="utf-8")
            tmp_p.replace(checkpoint_path)
            last_ckpt = oi
            print(f"[k={{a}}] orbits {{oi}}/{{len(orbs_m)}} ({{100.0*oi/len(orbs_m):.1f}}%) rows={{total_rows_done:,}} elapsed={{time.time()-t0:.1f}}s", flush=True)

    torch.cuda.synchronize()
    acc = [int(x) for x in acc_gpu.tolist()]
    return acc, time.time() - t0, total_rows_done


def run_pi_exact_gpu(a, b, c, primes, engine="int8", batch_rows=4096):
    nb = 1 << b
    if a <= 2:
        W_i8, WT_i8, W_f64, WT_f64, sign_i8, sign_i64 = build_W_pi_gpu(b)
        if a == 1:
            v = torch.round(W_f64 @ sign_i8.to(torch.float64)).to(torch.int64)
            acc = []
            for p in primes:
                s = 0
                for r in range(nb):
                    vr = int(v[r].item())
                    sg = int(sign_i64[r].item())
                    s = (s + sg * pow(vr % p, c, p)) % p
                if (a + b + c) % 2 == 1:
                    s = (-s) % p
                acc.append(s)
            return crt_verify(acc, primes, RECON_30, signed=True, bound=1 << (b * (a + c))), acc, 0.0
        else:
            V = torch.round((W_f64 * sign_i8.to(torch.float64).unsqueeze(0)) @ WT_f64).to(torch.int64)
            acc = []
            for p in primes:
                s = 0
                for r1 in range(nb):
                    s1 = int(sign_i64[r1].item())
                    for r2 in range(nb):
                        s2 = int(sign_i64[r2].item())
                        v12 = int(V[r1, r2].item())
                        s = (s + s1 * s2 * pow(v12 % p, c, p)) % p
                if (a + b + c) % 2 == 1:
                    s = (-s) % p
                acc.append(s)
            return crt_verify(acc, primes, RECON_30, signed=True, bound=1 << (b * (a + c))), acc, 0.0

    orbs_m, orbs_mult = get_orbits_np(a - 2, b)
    acc, dt, _ = run_pi_orbits_gpu(a, b, c, orbs_m, orbs_mult, primes, engine=engine, batch_rows=batch_rows)
    if (a + b + c) % 2 == 1:
        acc = [(-x) % p for x, p in zip(acc, primes)]
    val = crt_verify(acc, primes, RECON_30, signed=True, bound=1 << (b * (a + c)))
    return val, acc, dt


def compute_ab_ntt_gpu(a, b, c_list, ntt_primes=NTT_20, batch_rows=4096):
    """Exact 64-root NTT across all `ntt_primes` for fixed `(a, b)` and all `c in c_list` (a >= 4)."""
    nb = 1 << b
    idx = np.arange(nb, dtype=np.uint32)
    pop = np.zeros(nb, dtype=np.int32)
    for i in range(1, nb):
        pop[i] = pop[i >> 1] + (i & 1)
    inter = np.minimum(pop[idx[:, None] & idx[None, :]], 4).astype(np.int64)
    inter_t = torch.from_numpy(inter).to(DEVICE)
    pop_t = torch.from_numpy(pop).to(DEVICE, dtype=torch.long)

    a_fix = a - 2
    orbs_m, orbs_mult = get_orbits_np(a_fix, b)
    n_orbs = len(orbs_m)
    # Pre-expand all orbits once on CPU (for a+b+c <= 20 and a>=4, sum(N_reps) <= 2.6M -> tiny!)
    cap_reps = n_orbs * nb
    out_rows = np.empty((n_orbs, a_fix), dtype=np.int32)
    out_rep_masks = np.empty(cap_reps, dtype=np.int32)
    out_rep_orb = np.empty(cap_reps, dtype=np.int32)
    out_rep_mult = np.empty(cap_reps, dtype=np.uint64)
    nreps = ORBIT_LIB.expand_orbits_slice(
        a_fix, b,
        np.ascontiguousarray(orbs_m).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), n_orbs,
        out_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_rep_masks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_rep_orb.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_rep_mult.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        cap_reps,
    )
    rows_t = torch.from_numpy(out_rows).to(DEVICE, dtype=torch.long)
    rep_masks_t = torch.from_numpy(out_rep_masks[:nreps]).to(DEVICE, dtype=torch.long)
    rep_orb_t = torch.from_numpy(out_rep_orb[:nreps]).to(DEVICE, dtype=torch.long)
    orb_mult_for_rep = orbs_mult[out_rep_orb[:nreps]]
    rep_mult_arr = out_rep_mult[:nreps]

    evals_by_c = {{c: [[0] * 64 for _ in range(len(ntt_primes))] for c in c_list}}
    w_exps = (-1, 9, -16, 8, 0)

    for pi, (p, omega) in enumerate(ntt_primes):
        # Precompute base orbit*rep mult mod p on GPU
        base_wt_mod = torch.from_numpy(
            (((orb_mult_for_rep % p) * (rep_mult_arr % p)) % p).astype(np.int64)
        ).to(DEVICE)
        for c in c_list:
            evals_by_c[c][pi][0] = pow(2, b * (a + c), p)

        q = omega
        for k in range(1, 64):
            q_inv = pow(q, -1, p)
            # d_vec[s] = q^(-pop(s)) mod p
            qinv_pows = torch.tensor([pow(q_inv, m, p) for m in range(b + 1)], dtype=torch.int64, device=DEVICE)
            d_i64 = qinv_pows[pop_t]
            wq_tbl = torch.tensor([pow(q, e % (p - 1), p) for e in w_exps], dtype=torch.int64, device=DEVICE)
            W_i64 = wq_tbl[inter_t]  # (nb, nb) in [0, p-1]
            WT_f64 = W_i64.t().contiguous().to(torch.float64)

            # D_all (n_orbs, nb) mod p
            D_all = d_i64.unsqueeze(0).expand(n_orbs, nb).clone()
            r_wt_orb = torch.ones(n_orbs, dtype=torch.int64, device=DEVICE)
            for j in range(a_fix):
                D_all = torch.remainder(D_all * W_i64[rows_t[:, j]], p)
                r_wt_orb = torch.remainder(r_wt_orb * d_i64[rows_t[:, j]], p)

            full_row_wt = torch.remainder(
                torch.remainder(base_wt_mod * r_wt_orb[rep_orb_t], p) * d_i64[rep_masks_t], p
            )
            acc_c = {{c: 0 for c in c_list}}
            max_c = max(c_list)
            for rs in range(0, nreps, batch_rows):
                re = min(nreps, rs + batch_rows)
                A_i64 = torch.remainder(W_i64[rep_masks_t[rs:re]] * D_all[rep_orb_t[rs:re]], p)
                # EXACT IEEE-754 float64 GEMM: nb * (p-1)^2 < 4.501e15 < 2^52 < 2^53!
                V_f64 = torch.matmul(A_i64.to(torch.float64), WT_f64)
                V_mod = torch.remainder(torch.round(V_f64).to(torch.int64), p)
                # Compute powers V^c mod p incrementally for all c in c_list!
                V_pow = V_mod.clone()
                wt_b = full_row_wt[rs:re]
                for cur_c in range(1, max_c + 1):
                    if cur_c > 1:
                        V_pow = torch.remainder(V_pow * V_mod, p)
                    if cur_c in acc_c:
                        # sum_{{r6}} d[r6] * V_pow[i, r6]: max nb * p^2 = 4096 * 1.1e12 = 4.5e15 << 2^63!
                        # Wait: reduce per element first: (V_pow * d) % p then sum (max 4096 * 1.05e6 = 4.3e9)!
                        rsum = torch.remainder(torch.remainder(V_pow * d_i64.unsqueeze(0), p).sum(dim=1), p)
                        bsum = int(torch.remainder(rsum * wt_b, p).sum().item()) % p
                        acc_c[cur_c] = (acc_c[cur_c] + bsum) % p
            for c in c_list:
                evals_by_c[c][pi][k] = (acc_c[c] * pow(q, a + b + c, p)) % p
            q = (q * omega) % p

    hists = {{}}
    for c in c_list:
        per_p = [inv_ntt_64(evals_by_c[c][pi], p, w) for pi, (p, w) in enumerate(ntt_primes)]
        primes_only = [p for p, _ in ntt_primes]
        bound = 1 << (b * (a + c))
        counts = [
            crt_verify([coeffs[r] for coeffs in per_p], primes_only, RECON_20, signed=False, bound=bound)
            for r in range(64)
        ]
        assert sum(counts) == bound, f"Histogram sum mismatch for ({{a}},{{b}},{{c}})"
        hists[c] = counts
    return hists


def compute_small_a_ntt_cpu(a, b, c_list, ntt_primes=NTT_20):
    """Exact 64-root NTT for a in {{1, 2, 3}} using fast vectorized NumPy / C DP."""
    evals_by_c = {{c: [[0] * 64 for _ in range(len(ntt_primes))] for c in c_list}}
    w_exps = (-1, 9, -16, 8, 0)
    comb = [[math.comb(n, k) for k in range(n + 1)] for n in range(b + 1)]

    if a == 1:
        for pi, (p, omega) in enumerate(ntt_primes):
            for c in c_list:
                evals_by_c[c][pi][0] = pow(2, b * (1 + c), p)
            q = omega
            for k in range(1, 64):
                q_inv = pow(q, -1, p)
                op = (1 + q_inv) % p
                wq = [pow(q, e % (p - 1), p) for e in w_exps]
                tot = {{c: 0 for c in c_list}}
                for r1 in range(b + 1):
                    inner = 0
                    for m in range(r1 + 1):
                        inner = (inner + comb[r1][m] * pow(q_inv, m, p) % p * wq[min(m, 4)]) % p
                    inner = (inner * pow(op, b - r1, p)) % p
                    rf = comb[b][r1] * pow(q_inv, r1, p) % p
                    for c in c_list:
                        tot[c] = (tot[c] + rf * pow(inner, c, p)) % p
                for c in c_list:
                    evals_by_c[c][pi][k] = (tot[c] * pow(q, 1 + b + c, p)) % p
                q = (q * omega) % p
    else:
        # a = 2 or 3: compile tiny C kernel for instant 5^a DP across all 63 roots x 7 primes!
        orbs_m, orbs_mult = get_orbits_np(a, b)
        n_orbs = len(orbs_m)
        P = 1 << a
        n_states = 5 ** a
        dp_c_src = """
#include <stdint.h>
static uint64_t pow_mod_u64(uint64_t base, int exp, uint64_t mod) {{
    uint64_t r = 1; base %= mod;
    while (exp > 0) {{ if (exp & 1) r = (r * base) % mod; base = (base * base) % mod; exp >>= 1; }}
    return r;
}}
void run_dp_ntt(int a, int b, int n_orbs, const uint8_t *orbs_m, const uint64_t *orbs_mult,
                int n_c, const int *c_arr, uint64_t p, uint64_t omega, uint64_t *out_evals) {{
    int P = 1 << a;
    int NS = (a == 2) ? 25 : 125;
    int pow5[3] = {{1, 5, 25}};
    int inc_u[8][125];
    for (int u = 1; u < P; u++) {{
        for (int st = 0; st < NS; st++) {{
            int nst = st, tmp = st;
            for (int j = 0; j < a; j++) {{
                int d = tmp % 5; tmp /= 5;
                if (((u >> j) & 1) && d < 4) nst += pow5[j];
            }}
            inc_u[u][st] = nst;
        }}
    }}
    int pop_u[8];
    for (int u = 0; u < P; u++) pop_u[u] = __builtin_popcount(u);
    int w_exps[5] = {{-1, 9, -16, 8, 0}};
    uint64_t q = 1;
    for (int k = 0; k < 64; k++) {{
        if (k == 0) {{
            for (int ci = 0; ci < n_c; ci++) {{
                out_evals[ci * 64 + 0] = pow_mod_u64(2, b * (a + c_arr[ci]), p);
            }}
            q = (q * omega) % p;
            continue;
        }}
        uint64_t q_inv = pow_mod_u64(q, (int)(p - 2), p);
        uint64_t op = (1 + q_inv) % p;
        uint64_t wq[5];
        for (int m = 0; m < 5; m++) {{
            int e = w_exps[m] % (int)(p - 1);
            if (e < 0) e += (int)(p - 1);
            wq[m] = pow_mod_u64(q, e, p);
        }}
        uint64_t st_w[125];
        for (int st = 0; st < NS; st++) {{
            int tmp = st; uint64_t pr = 1;
            for (int j = 0; j < a; j++) {{ pr = (pr * wq[tmp % 5]) % p; tmp /= 5; }}
            st_w[st] = pr;
        }}
        uint64_t qinv_pows[128], op_pows[21];
        qinv_pows[0] = 1; op_pows[0] = 1;
        for (int i = 1; i < 128; i++) qinv_pows[i] = (qinv_pows[i-1] * q_inv) % p;
        for (int i = 1; i <= b; i++) op_pows[i] = (op_pows[i-1] * op) % p;
        uint64_t tot_c[20] = {{0}};
        uint64_t dp[125], ndp[125];
        for (int oi = 0; oi < n_orbs; oi++) {{
            const uint8_t *m = orbs_m + oi * P;
            int r_wt = 0;
            for (int u = 1; u < P; u++) r_wt += m[u] * pop_u[u];
            uint64_t rf = ((orbs_mult[oi] % p) * qinv_pows[r_wt]) % p;
            for (int st = 0; st < NS; st++) dp[st] = 0;
            dp[0] = op_pows[m[0]];
            for (int u = 1; u < P; u++) {{
                int cnt = m[u];
                for (int t = 0; t < cnt; t++) {{
                    for (int st = 0; st < NS; st++) ndp[st] = dp[st];
                    for (int st = 0; st < NS; st++) {{
                        uint64_t val = dp[st];
                        if (val) {{
                            int nst = inc_u[u][st];
                            ndp[nst] = (ndp[nst] + val * q_inv) % p;
                        }}
                    }}
                    for (int st = 0; st < NS; st++) dp[st] = ndp[st];
                }}
            }}
            uint64_t inner = 0;
            for (int st = 0; st < NS; st++) inner = (inner + dp[st] * st_w[st]) % p;
            for (int ci = 0; ci < n_c; ci++) {{
                tot_c[ci] = (tot_c[ci] + rf * pow_mod_u64(inner, c_arr[ci], p)) % p;
            }}
        }}
        for (int ci = 0; ci < n_c; ci++) {{
            out_evals[ci * 64 + k] = (tot_c[ci] * pow_mod_u64(q, a + b + c_arr[ci], p)) % p;
        }}
        q = (q * omega) % p;
    }}
}}
"""
        c_file = Path("/tmp/gpu4_dp_ntt.c")
        so_file = Path("/tmp/gpu4_dp_ntt.so")
        if not so_file.exists():
            c_file.write_text(dp_c_src, encoding="utf-8")
            subprocess.run(["gcc", "-O3", "-shared", "-fPIC", str(c_file), "-o", str(so_file)], check=True)
        dplib = ctypes.CDLL(str(so_file))
        dplib.run_dp_ntt.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)
        ]
        c_arr = np.array(c_list, dtype=np.int32)
        orbs_mc = np.ascontiguousarray(orbs_m)
        for pi, (p, omega) in enumerate(ntt_primes):
            out_ev = np.zeros((len(c_list), 64), dtype=np.uint64)
            dplib.run_dp_ntt(
                a, b, n_orbs,
                orbs_mc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                orbs_mult.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                len(c_list), c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                int(p), int(omega),
                out_ev.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            )
            for ci, c in enumerate(c_list):
                evals_by_c[c][pi] = [int(x) for x in out_ev[ci]]

    hists = {{}}
    for c in c_list:
        per_p = [inv_ntt_64(evals_by_c[c][pi], p, w) for pi, (p, w) in enumerate(ntt_primes)]
        primes_only = [p for p, _ in ntt_primes]
        bound = 1 << (b * (a + c))
        counts = [
            crt_verify([coeffs[r] for coeffs in per_p], primes_only, RECON_20, signed=False, bound=bound)
            for r in range(64)
        ]
        assert sum(counts) == bound, f"Histogram sum mismatch for ({{a}},{{b}},{{c}})"
        hists[c] = counts
    return hists


def compute_small_b_ntt_cpu(a, b, c_list, ntt_primes=NTT_20):
    """Exact 64-root NTT for small b <= 3 (2^b <= 8) via unordered a-multisets of rows in 0..2^b-1."""
    nb = 1 << b
    pop = [bin(i).count("1") for i in range(nb)]
    inter = [[min(pop[r & s], 4) for s in range(nb)] for r in range(nb)]
    fact_a = math.factorial(a)
    fact = [math.factorial(i) for i in range(a + 1)]
    # Enumerate unordered multisets of size a from 0..nb-1 (max C(15,7)=6435 for a=8,b=3)
    multisets = []
    for tup in itertools.combinations_with_replacement(range(nb), a):
        denom = 1
        run = 1
        for i in range(1, a):
            if tup[i] == tup[i - 1]:
                run += 1
            else:
                denom *= fact[run]
                run = 1
        denom *= fact[run]
        multisets.append((tup, fact_a // denom))

    w_exps = (-1, 9, -16, 8, 0)
    evals_by_c = {{c: [[0] * 64 for _ in range(len(ntt_primes))] for c in c_list}}
    for pi, (p, omega) in enumerate(ntt_primes):
        for c in c_list:
            evals_by_c[c][pi][0] = pow(2, b * (a + c), p)
        q = omega
        for k in range(1, 64):
            q_inv = pow(q, -1, p)
            d_vec = [pow(q_inv, pop[s], p) for s in range(nb)]
            wq = [pow(q, e % (p - 1), p) for e in w_exps]
            W = [[wq[inter[r][s]] for s in range(nb)] for r in range(nb)]
            tot = {{c: 0 for c in c_list}}
            for tup, mult in multisets:
                rf = mult % p
                for r in tup:
                    rf = (rf * d_vec[r]) % p
                inner = 0
                for s in range(nb):
                    v = d_vec[s]
                    for r in tup:
                        v = (v * W[r][s]) % p
                    inner = (inner + v) % p
                for c in c_list:
                    tot[c] = (tot[c] + rf * pow(inner, c, p)) % p
            for c in c_list:
                evals_by_c[c][pi][k] = (tot[c] * pow(q, a + b + c, p)) % p
            q = (q * omega) % p

    hists = {{}}
    for c in c_list:
        per_p = [inv_ntt_64(evals_by_c[c][pi], p, w) for pi, (p, w) in enumerate(ntt_primes)]
        primes_only = [p for p, _ in ntt_primes]
        bound = 1 << (b * (a + c))
        counts = [
            crt_verify([coeffs[r] for coeffs in per_p], primes_only, RECON_20, signed=False, bound=bound)
            for r in range(64)
        ]
        assert sum(counts) == bound, f"Histogram sum mismatch for ({{a}},{{b}},{{c}})"
        hists[c] = counts
    return hists


def main():
    t_start = time.time()
    mode = CFG["mode"]
    out = {{
        "schema": "physproof-gpu4-layered-order-sums/v1",
        "kernel_authority": 0,
        "epistemic_label": "computed_not_proved",
        "mode": mode,
        "gpu_name": GPU_NAME,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "check_primes_verified": True,
    }}

    if mode == "pilot":
        calib = {{}}
        for k in (1, 2, 3, 4, 5):
            val_i8, acc_i8, dt_i8 = run_pi_exact_gpu(k, 2 * k, k, PRIMES_30, engine="int8", batch_rows=CFG["batch_rows"])
            assert val_i8 == CALIB_PI[k], f"Calibration mismatch k={{k}}: {{val_i8}} != {{CALIB_PI[k]}}"
            entry = {{
                "k": k, "a": k, "b": 2 * k, "c": k,
                "exact_Z_pi": str(val_i8),
                "abs_Z_pi": str(abs(val_i8)),
                "log_share": round(math.log2(abs(val_i8)) / (4 * k * k), 8),
                "elapsed_int8_s": round(dt_i8, 4),
                "residues_30bit": acc_i8,
            }}
            if k == 5:
                val_f64, acc_f64, dt_f64 = run_pi_exact_gpu(5, 10, 5, PRIMES_30, engine="float64", batch_rows=CFG["batch_rows"])
                assert val_f64 == val_i8 and acc_f64 == acc_i8, "int8 vs float64 mismatch on (5,10,5)!"
                entry["elapsed_float64_s"] = round(dt_f64, 4)
                entry["int8_vs_float64_exact_match"] = True
            calib[str(k)] = entry
            print(f"PILOT CALIB k={{k}} PASS: Z={{val_i8}} ({{dt_i8:.3f}}s)", flush=True)

        # NTT check on (1,2,1), (2,4,2), (3,6,3), (5,10,5)
        ntt_checks = {{}}
        for k in (1, 2, 3, 5):
            t_n = time.time()
            if k <= 3:
                h = compute_small_a_ntt_cpu(k, 2 * k, [k])[k]
            else:
                h = compute_ab_ntt_gpu(5, 10, [5], batch_rows=CFG["batch_rows"])[5]
            z_pi_ntt = sum(cnt if (r % 2 == 0) else -cnt for r, cnt in enumerate(h))
            assert z_pi_ntt == CALIB_PI[k], f"NTT pi mismatch k={{k}}: {{z_pi_ntt}} != {{CALIB_PI[k]}}"
            ntt_checks[str(k)] = {{
                "exact_Z_pi_from_ntt": str(z_pi_ntt),
                "sum_counts_matches_2pow": sum(h) == (1 << (4 * k * k)),
                "all_nonneg": all(x >= 0 for x in h),
                "elapsed_s": round(time.time() - t_n, 4),
                "mod64_hist": [str(x) for x in h],
            }}
            print(f"PILOT NTT k={{k}} PASS ({{time.time()-t_n:.3f}}s)", flush=True)

        # Stratified benchmark of (6, 12, 6) orbits + int8 vs float64 cross-check on 100 orbits
        t_gen = time.time()
        orbs_m, orbs_mult = get_orbits_np(4, 12)
        gen_s = time.time() - t_gen
        n_total_orbs = len(orbs_m)
        step = max(1, n_total_orbs // CFG["pilot_k6_sample_orbits"])
        sample_idx = np.arange(0, n_total_orbs, step)[:CFG["pilot_k6_sample_orbits"]]
        sub_m = orbs_m[sample_idx]
        sub_mult = orbs_mult[sample_idx]

        # Cross-check 100 orbits int8 vs float64
        acc_100_i8, dt_100_i8, rows_100 = run_pi_orbits_gpu(6, 12, 6, sub_m[:100], sub_mult[:100], PRIMES_30, engine="int8", batch_rows=CFG["batch_rows"])
        acc_100_f64, dt_100_f64, _ = run_pi_orbits_gpu(6, 12, 6, sub_m[:100], sub_mult[:100], PRIMES_30, engine="float64", batch_rows=CFG["batch_rows"])
        assert acc_100_i8 == acc_100_f64, f"int8 vs float64 mismatch on (6,12,6) 100-orbit slice!"

        # Timed benchmark on full sample
        acc_s, dt_s, rows_s = run_pi_orbits_gpu(6, 12, 6, sub_m, sub_mult, PRIMES_30, engine="int8", batch_rows=CFG["batch_rows"])
        est_total_rows = 689_143_002
        proj_int8_s = dt_s * (est_total_rows / max(1, rows_s))
        proj_f64_s = dt_100_f64 * (est_total_rows / max(1, rows_100))

        out["calibration"] = calib
        out["ntt_checks"] = ntt_checks
        out["k6_benchmark"] = {{
            "total_orbits_exact": int(n_total_orbs),
            "orbit_gen_s": round(gen_s, 3),
            "sample_orbits": int(len(sub_m)),
            "sample_rows": int(rows_s),
            "sample_int8_s": round(dt_s, 3),
            "crosscheck_100_orbits_int8_vs_float64_match": True,
            "crosscheck_100_int8_s": round(dt_100_i8, 3),
            "crosscheck_100_float64_s": round(dt_100_f64, 3),
            "projected_k6_full_int8_s": round(proj_int8_s, 1),
            "projected_k6_full_float64_s": round(proj_f64_s, 1),
        }}
        out["projected_k6_full_int8_s"] = round(proj_int8_s, 1)
        out["verdict"] = "GO" if proj_int8_s <= 7200.0 else "STOP"
        print(f"PILOT DONE: verdict={{out['verdict']}}, proj_int8={{proj_int8_s:.1f}}s, proj_f64={{proj_f64_s:.1f}}s", flush=True)

    elif mode == "k6_pi":
        orbs_m, orbs_mult = get_orbits_np(4, 12)
        ckpt_p = Path(os.environ.get("R6_CHECKPOINT_PATH", CFG["checkpoint_path"]))
        orbit_start = 0
        init_acc = None
        if ckpt_p.is_file():
            ck = json.loads(ckpt_p.read_text(encoding="utf-8"))
            if ck.get("a") == 6 and ck.get("b") == 12 and ck.get("c") == 6 and ck.get("primes") == PRIMES_30:
                orbit_start = int(ck["orbit_next"])
                init_acc = [int(x) for x in ck["acc_mod"]]
                print(f"Resuming (6,12,6) from orbit {{orbit_start}}/{{len(orbs_m)}}", flush=True)
        acc, dt, total_rows = run_pi_orbits_gpu(
            6, 12, 6, orbs_m, orbs_mult, PRIMES_30,
            engine="int8", batch_rows=CFG["batch_rows"],
            orbit_start=orbit_start,
            checkpoint_path=str(ckpt_p),
            checkpoint_every=CFG["checkpoint_every_orbits"],
            init_acc=init_acc,
        )
        # (6 + 12 + 6) = 24 is even -> (-1)^24 = +1
        val = crt_verify(acc, PRIMES_30, RECON_30, signed=True, bound=1 << 144)
        log_share = math.log2(abs(val)) / 144.0 if val != 0 else None
        out["k6_result"] = {{
            "a": 6, "b": 12, "c": 6,
            "total_orbits": int(len(orbs_m)),
            "total_rows_processed": int(total_rows),
            "primes_30bit": PRIMES_30,
            "recon_prime_count": RECON_30,
            "residues_30bit": acc,
            "exact_Z_pi": str(val),
            "abs_Z_pi": str(abs(val)),
            "log2_abs_Z_pi": round(math.log2(abs(val)), 8) if val != 0 else None,
            "log_share": round(log_share, 8) if log_share is not None else None,
            "ratio_to_24_factorial": float(abs(val) / math.factorial(24)),
            "elapsed_compute_s": round(dt, 2),
        }}
        out["verdict"] = "COMPLETED"
        print(f"EXACT Z(6,12,6; pi) = {{val}} | log_share={{log_share:.8f}} | dt={{dt:.1f}}s", flush=True)

    elif mode == "sweep_n20":
        # Compute exact mod-64 histograms for ALL (a, b, c) with 1 <= a <= c, b >= 1, a + b + c <= 20
        ckpt_p = Path(os.environ.get("R6_CHECKPOINT_PATH", CFG["checkpoint_path"]))
        done_hists = {{}}
        if ckpt_p.is_file():
            done_hists = json.loads(ckpt_p.read_text(encoding="utf-8")).get("histograms", {{}})
        ab_tasks = []
        for a in range(1, 10):
            for b in range(1, 20 - 2 * a + 1):
                c_list = [c for c in range(a, 20 - a - b + 1) if f"{{a}},{{b}},{{c}}" not in done_hists]
                if c_list:
                    ab_tasks.append((a, b, c_list))
        print(f"sweep_n20: {{len(ab_tasks)}} (a,b) groups remaining (already done={{len(done_hists)}})", flush=True)
        for ti, (a, b, c_list) in enumerate(ab_tasks):
            t_ab = time.time()
            if a <= 3:
                hmap = compute_small_a_ntt_cpu(a, b, c_list)
            elif b <= 3:
                hmap = compute_small_b_ntt_cpu(a, b, c_list)
            else:
                hmap = compute_ab_ntt_gpu(a, b, c_list, batch_rows=CFG["batch_rows"])
            for c, h in hmap.items():
                done_hists[f"{{a}},{{b}},{{c}}"] = [str(x) for x in h]
            dt_ab = time.time() - t_ab
            if dt_ab >= 1.0 or (ti + 1) == len(ab_tasks) or (ti + 1) % 20 == 0:
                tmp_p = Path(str(ckpt_p) + ".tmp")
                tmp_p.write_text(json.dumps({{"histograms": done_hists}}, sort_keys=True) + "\\n", encoding="utf-8")
                tmp_p.replace(ckpt_p)
                print(f"  [{{ti+1}}/{{len(ab_tasks)}}] (a={{a}}, b={{b}}, c={{c_list[0]}}..{{c_list[-1]}}) done in {{dt_ab:.2f}}s", flush=True)
        # Verify calibration k=1..5 inside sweep_n20
        for k in (1, 2, 3, 4, 5):
            h = [int(x) for x in done_hists[f"{{k}},{{2*k}},{{k}}"]]
            z_pi = sum(cnt if (r % 2 == 0) else -cnt for r, cnt in enumerate(h))
            assert z_pi == CALIB_PI[k], f"sweep_n20 calibration mismatch k={{k}}"
        out["histograms"] = done_hists
        out["total_triples_computed"] = len(done_hists)
        out["verdict"] = "COMPLETED"

    out["total_elapsed_s"] = round(time.time() - t_start, 3)
    if mode == "pilot":
        out["pilot_go"] = (out.get("verdict") == "GO")
    res_p = Path(os.environ.get("R6_RESULT_PATH", CFG["output_path"]))
    res_p.parent.mkdir(parents=True, exist_ok=True)
    res_p.write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    if mode in ("pilot", "k6_pi"):
        print("__R6_RESULT_JSON__:" + json.dumps(out, sort_keys=True), flush=True)
    print(f"WROTE {{res_p}} in {{out['total_elapsed_s']}}s", flush=True)


if __name__ == "__main__":
    main()
'''


GPU4_PILOT_REGISTRATION = PilotRegistration(
    lane="GPU-4",
    question=(
        "Does exact multi-prime CRT matrix-product evaluation on A100/H100 reproduce all k=1..5 "
        "fixed-layer (k,2k,k) 4D BD sums at angle pi (including (5,10,5)=-170411638975967135232) "
        "and project (6,12,6) to finish within <=2h (<=30 CU)?"
    ),
    go_criterion=(
        "0-bit discrepancy on k=1..5 calibration, 2/2 check-prime parity, int8-vs-float64 exact "
        "match on (5,10,5) and 100-orbit (6,12,6) slice, exact mod-64 NTT sum/nonneg checks, and "
        "projected (6,12,6) runtime <= 7200s on H100/A100 within <= 10.0 CU pilot cost."
    ),
    stop_criterion=(
        "Any calibration mismatch, check-prime failure, int8-vs-float64 discrepancy, invalid "
        "mod-64 histogram, or projected full (6,12,6) runtime > 7200s (or cost > 450 CU)."
    ),
    metric_name="projected_k6_full_int8_s",
    comparison_op="<=",
    threshold=7200.0,
    max_pilot_cu=GPU4_PILOT_MAX_CU,
    prereg_path="docs/research/2026-12-30_gpu4_fp64_pilot_prereg.md",
    prereg_commit="d99a7f3",
)


def run_gpu4_via_r6_queue(
    *,
    mode: str,
    state_dir: Path | None = None,
    ledger: R6SpendLedger | None = None,
    allow_test_ledger: bool = False,
    job_id: str | None = None,
    commit: str = "",
    estimated_cu: float = 4.0,
    ttl_minutes: int = 60,
    max_sessions: int = 1,
    batch_rows: int = 4096,
    live_telemetry: bool = True,
    initial_checkpoint_path: Path | None = None,
    output_copy_path: Path | None = None,
    runner: Callable[..., Any] | None = None,
    slots: Sequence[SlotPoolState] | None = None,
) -> dict[str, Any]:
    """Submit and run a GPU-4 job strictly through `R6GpuQueue` (`U1->U2->U3`, `H100->A100` FP64)."""
    if mode not in ("pilot", "k6_pi", "sweep_n20"):
        raise LayeredOrderGuardError(f"Unsupported GPU-4 mode: {mode!r}")
    is_pilot = mode == "pilot"
    jid = job_id or f"gpu4-{mode}"
    worker_src = render_gpu4_colab_worker_script(mode=mode, batch_rows=batch_rows)
    queue = R6GpuQueue(
        state_dir=state_dir if state_dir is not None else canonical_r6_state_dir(),
        ledger=ledger,
        allow_test_ledger=allow_test_ledger,
        live_telemetry=live_telemetry,
        runner=runner,
    )
    if initial_checkpoint_path is not None:
        cp_dest = queue.checkpoint_path(jid)
        if not cp_dest.is_file():
            seed_payload = json.loads(Path(initial_checkpoint_path).read_text(encoding="utf-8"))
            save_checkpoint_state(
                cp_dest,
                R6CheckpointState(
                    job_id=jid,
                    lane="GPU-4",
                    status="CHECKPOINTED",
                    sessions_completed=0,
                    max_sessions=int(max_sessions),
                    cumulative_units=0.0,
                    cumulative_minutes=0.0,
                    checkpoint_payload=seed_payload,
                ),
            )
    with tempfile.TemporaryDirectory(prefix="gpu4-r6-script-") as td:
        script_path = Path(td) / f"gpu4_{mode}.py"
        script_path.write_text(worker_src, encoding="utf-8", newline="\n")
        job = R6JobSpec(
            job_id=jid,
            lane="GPU-4",
            title=f"GPU-4 exact 4D BD layered-order sums ({mode})",
            precision=PRECISION_FP64,
            estimated_cu_per_session=float(estimated_cu),
            ttl_minutes=int(ttl_minutes),
            max_sessions=int(max_sessions),
            is_pilot=is_pilot,
            seed=42,
            commit=commit,
            script_path=str(script_path),
            preferred_skus=("h100", "a100"),
            live_room="lab",
            epistemic_label=EPISTEMIC_LABEL,
            pilot_registration=GPU4_PILOT_REGISTRATION if is_pilot else None,
        )
        receipt = queue.run_job_session(job, slots=slots, commit=commit)
    doc = receipt.to_dict()
    if output_copy_path is not None:
        output_copy_path.parent.mkdir(parents=True, exist_ok=True)
        output_copy_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return doc


# ---------------------------------------------------------------------------
# PaidSession Colab Execution Orchestrator (U1 First, Confirmed Teardown)
# ---------------------------------------------------------------------------
def _sku_new_flags(sku: str) -> list[str]:
    norm = validate_gpu4_sku(sku, requires_64bit=True)
    if norm == "h100":
        return ["--gpu", "H100"]
    if norm == "a100":
        return ["--gpu", "A100"]
    raise LayeredOrderGuardError(f"Unexpected SKU {sku!r}")


def run_gpu4_colab_session(
    *,
    mode: str,
    slot: str = "u1",
    sku_preference: Sequence[str] = ("h100", "a100"),
    session_name: str = "exp-gpu4-pilot",
    estimated_cu: float = 2.0,
    lane_spent_cu: float = 0.0,
    day_spent_cu: float = 0.0,
    slot_balance_cu: float | None = None,
    total_balance_cu: float | None = None,
    queue_cap_active: bool = False,
    ttl_minutes: int = GPU4_SESSION_MAX_MINUTES,
    local_output_path: Path | None = None,
    local_checkpoint_path: Path | None = None,
    batch_rows: int = 4096,
    stream_telemetry: bool = True,
    runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Provision one isolated A100/H100 Colab VM via `PaidSession`, run GPU-4 worker, confirm teardown."""
    clean_session = validate_gpu4_session_name(session_name)
    if ttl_minutes <= 0 or ttl_minutes > GPU4_SESSION_MAX_MINUTES:
        raise LayeredOrderGuardError(
            f"ttl_minutes must be in 1..{GPU4_SESSION_MAX_MINUTES}, got {ttl_minutes!r}"
        )
    validated_skus = [validate_gpu4_sku(s, requires_64bit=True) for s in sku_preference]
    if not validated_skus:
        raise LayeredOrderGuardError("At least one allowed 64-bit SKU must be provided.")

    # Validate budget against the most expensive candidate SKU in preference list
    budget = validate_gpu4_budget(
        estimated_cu=estimated_cu,
        mode=mode,
        sku=validated_skus[0],
        slot=slot,
        lane_spent_cu=lane_spent_cu,
        day_spent_cu=day_spent_cu,
        slot_balance_cu=slot_balance_cu,
        total_balance_cu=total_balance_cu,
        queue_cap_active=queue_cap_active,
    )

    exit_on_sigterm()
    base_cmd = ["bitflux-colab", "--slot", budget.slot]
    if not stream_telemetry:
        base_cmd.append("--no-stream")
    session = PaidSession(slot=budget.slot, name=clean_session, base_cmd=base_cmd, runner=runner)
    session.check_before_start()

    worker_src = render_gpu4_colab_worker_script(
        mode=mode,
        batch_rows=batch_rows,
        checkpoint_path="/content/gpu4_checkpoint.json",
        output_path="/content/gpu4_output.json",
    )
    watchdog_src = render_vm_watchdog(ttl_minutes * 60)
    full_script = watchdog_src + "\n" + worker_src

    chosen_sku = ""
    t_start = time.time()
    try:
        for cand_sku in validated_skus:
            proc = session.new(_sku_new_flags(cand_sku))
            if proc.returncode == 0:
                chosen_sku = cand_sku
                break
        if not chosen_sku:
            raise RuntimeError(f"Failed to provision any of {validated_skus} on {budget.slot.upper()}.")

        # Upload checkpoint if resuming
        if local_checkpoint_path is not None and local_checkpoint_path.is_file():
            up = session._run(["upload", "-s", clean_session, str(local_checkpoint_path), "/content/gpu4_checkpoint.json"], 120)
            if up.returncode != 0:
                raise RuntimeError(f"Failed to upload checkpoint: {up.stderr}")

        with tempfile.TemporaryDirectory(prefix="gpu4-worker-") as td:
            script_path = Path(td) / "gpu4_worker.py"
            script_path.write_text(full_script, encoding="utf-8")

            exec_proc = session._run(
                ["exec", "-s", clean_session, "-f", str(script_path), "--timeout", str(ttl_minutes * 60)],
                timeout_s=ttl_minutes * 60 + 120,
            )
            if exec_proc.returncode != 0:
                raise RuntimeError(
                    f"GPU-4 worker exited rc={exec_proc.returncode}:\n{(exec_proc.stdout or '')[-1200:]}\n{(exec_proc.stderr or '')[-800:]}"
                )

            out_local = local_output_path or (Path(td) / "gpu4_output.json")
            out_local.parent.mkdir(parents=True, exist_ok=True)
            dl_proc = session._run(["download", "-s", clean_session, "/content/gpu4_output.json", str(out_local)], 180)
            if dl_proc.returncode != 0:
                raise RuntimeError(f"Failed to download output JSON: {dl_proc.stderr}")
            if local_checkpoint_path is not None:
                session._run(["download", "-s", clean_session, "/content/gpu4_checkpoint.json", str(local_checkpoint_path)], 180)
            result = json.loads(out_local.read_text(encoding="utf-8"))
    finally:
        session.stop_or_raise()

    elapsed_min = (time.time() - t_start) / 60.0
    cu_rate = 14.50 if chosen_sku == "h100" else 11.77
    result["session_telemetry"] = {
        "compute_pool": budget.slot.upper(),
        "sku": chosen_sku,
        "session_name": clean_session,
        "wall_minutes": round(elapsed_min, 3),
        "estimated_cu_consumed": round(cu_rate * (elapsed_min / 60.0), 4),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    validate_gpu4_receipt(result)
    if local_output_path is not None:
        local_output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GPU-4 Exact Sums Over Layered Orders (4D BD Action)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate-stdlib", help="Verify exact k=1..3 calibration in pure stdlib.")
    p_cal.add_argument("--max-k", type=int, default=3)

    p_ren = sub.add_parser("render-worker", help="Render zero-PII PyTorch CUDA worker script.")
    p_ren.add_argument("--mode", choices=("pilot", "k6_pi", "sweep_n20"), required=True)
    p_ren.add_argument("--out", required=True)

    p_run = sub.add_parser("run-colab", help="Run GPU-4 worker on Colab A100/H100 via PaidSession.")
    p_run.add_argument("--mode", choices=("pilot", "k6_pi", "sweep_n20"), required=True)
    p_run.add_argument("--slot", default="u1")
    p_run.add_argument("--session", default="exp-gpu4-pilot")
    p_run.add_argument("--estimated-cu", type=float, required=True)
    p_run.add_argument("--lane-spent-cu", type=float, default=0.0)
    p_run.add_argument("--day-spent-cu", type=float, default=0.0)
    p_run.add_argument("--slot-balance-cu", type=float, required=True)
    p_run.add_argument("--total-balance-cu", type=float, required=True)
    p_run.add_argument("--queue-cap-active", action="store_true")
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--checkpoint", default=None)
    p_run.add_argument("--no-stream", action="store_true")

    p_r6 = sub.add_parser("run-r6", help="Run GPU-4 job through R6GpuQueue (U1 first, H100->A100 FP64).")
    p_r6.add_argument("--mode", choices=("pilot", "k6_pi", "sweep_n20"), required=True)
    p_r6.add_argument("--state-dir", default=None)
    p_r6.add_argument("--job-id", default=None)
    p_r6.add_argument("--commit", default="")
    p_r6.add_argument("--estimated-cu", type=float, default=4.0)
    p_r6.add_argument("--ttl-minutes", type=int, default=60)
    p_r6.add_argument("--max-sessions", type=int, default=1)
    p_r6.add_argument("--batch-rows", type=int, default=4096)
    p_r6.add_argument("--initial-checkpoint", default=None)
    p_r6.add_argument("--out", default=None)
    p_r6.add_argument("--no-stream", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "calibrate-stdlib":
        for k in range(1, args.max_k + 1):
            val = exact_layered_sum_pi_stdlib(k, 2 * k, k)
            expected = CALIBRATION_K_PI[k]
            assert val == expected, f"Mismatch k={k}: {val} != {expected}"
            print(f"k={k} ({k},{2*k},{k}): Z={val} MATCH")
        return 0

    if args.cmd == "render-worker":
        src = render_gpu4_colab_worker_script(mode=args.mode)
        Path(args.out).write_text(src, encoding="utf-8")
        print(f"Rendered {args.mode} worker to {args.out}")
        return 0

    if args.cmd == "run-colab":
        res = run_gpu4_colab_session(
            mode=args.mode,
            slot=args.slot,
            session_name=args.session,
            estimated_cu=args.estimated_cu,
            lane_spent_cu=args.lane_spent_cu,
            day_spent_cu=args.day_spent_cu,
            slot_balance_cu=args.slot_balance_cu,
            total_balance_cu=args.total_balance_cu,
            queue_cap_active=args.queue_cap_active,
            local_output_path=Path(args.out),
            local_checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
            stream_telemetry=not args.no_stream,
        )
        print(json.dumps({"verdict": res.get("verdict"), "telemetry": res.get("session_telemetry")}, indent=2))
        return 0

    if args.cmd == "run-r6":
        resolved_commit = args.commit.strip()
        if not resolved_commit:
            resolved_commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent.parent, text=True
            ).strip()
        doc = run_gpu4_via_r6_queue(
            mode=args.mode,
            state_dir=Path(args.state_dir) if args.state_dir else None,
            job_id=args.job_id,
            commit=resolved_commit,
            estimated_cu=args.estimated_cu,
            ttl_minutes=args.ttl_minutes,
            max_sessions=args.max_sessions,
            batch_rows=args.batch_rows,
            live_telemetry=not args.no_stream,
            initial_checkpoint_path=Path(args.initial_checkpoint) if args.initial_checkpoint else None,
            output_copy_path=Path(args.out) if args.out else None,
        )
        print(
            json.dumps(
                {
                    "job_id": doc.get("job_id"),
                    "verdict": doc.get("verdict"),
                    "compute_pool": doc.get("compute_pool"),
                    "machine_type": doc.get("machine_type"),
                    "minutes": doc.get("minutes"),
                    "units": doc.get("units"),
                    "teardown_confirmed": doc.get("teardown_confirmed"),
                },
                indent=2,
            )
        )
        return 0 if doc.get("verdict") in ("GO", "COMPLETED", "CHECKPOINTED") else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
