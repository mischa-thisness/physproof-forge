"""Independent Checker B for Round 9 SWING (`r9-swing-pendulum-v1`).

100% standalone pure-stdlib exact-arithmetic pendulum grid checker and
certificate verifier (zero imports from sibling modules, zero third-party
packages, zero floating-point trust in any verification decision).

Supports TWO exact-arithmetic continuous-time ODE flow engines:
  1. `flow_mode="plan_q30"` — Independently implemented canonical Locked Plan
     `b3af7468f` §2.4 Q30 4-substep Taylor-3 + Cosh/Sinh Gronwall flow engine
     (exact `tdiv`, `sin_cos_q30`, `C^2` inter-sample chord-sag hull, and
     sign-aware cyclic wrap-around) matching Lean S3a `q30FlowStep` bit-for-bit
     for 100% `cell_mask_sha256` and `allowed_mask_sha256` parity.
  2. `flow_mode="picard_tm40"` — Independent 40-bit dyadic integer interval
     arithmetic (`k / 2^40`, exact bit-shift outward rounding) + verified
     Knaster-Tarski Picard-Lindelof a-priori continuous-time tube + 2x2 linear
     Taylor-Model (order-4 theta / order-3 omega integral Taylor flow with MVT
     Jacobian propagation and remainder re-centering) for independent ODE
     cross-verification across arbitrary `dt`, `u`, and `delta`.

Controller kinds supported (all exact integer / exact rational):
  - `mlp_q411` (`box_ibp`, `per_m_ibp`, `exact_enum`, `interval`, `hybrid`)
  - `hand_energy` (Astrom-Furuta style energy pumping + catch + rest kick)
  - `full_lut` (fair sensor-rounded and zero-noise oracle modes)
  - `coarse_lut` (unpacked, nibble-packed, and mirror-symmetric modes)
  - `decision_tree` (exact axis-aligned integer splits on `(m, s_q, c_q, w_q)`)
"""
from __future__ import annotations

import argparse
import base64
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import struct
import sys
import time
from typing import Any

SCHEMA_SPEC = "r9-swing-pendulum-v1"
SCHEMA_CERT = "r9-swing-cert-v1"
SCHEMA_GRID_RESULT = "r9-swing-check-b-result-v1"
SCHEMA_CERT_VERIFY = "r9-swing-cert-verify-b-v1"

# Pre-registered S1 parameter budget (Locked Plan §2.3 / §3).
S1_MAX_WEIGHTS = 5001

# Rigorous rational bounds on pi: 3.141592 < pi < 3.141593 (Plan §2.1).
PI_LO_NUM = 3141592
PI_HI_NUM = 3141593
PI_DEN = 10**6
PI_LO = Fraction(PI_LO_NUM, PI_DEN)
PI_HI = Fraction(PI_HI_NUM, PI_DEN)

# Fixed-scale exact 40-bit dyadic integer interval arithmetic (`picard_tm40`).
DYADIC_SHIFT = 40
DYADIC_SCALE = 1 << DYADIC_SHIFT
DYADIC_MASK = DYADIC_SCALE - 1
DYADIC_HALF = DYADIC_SCALE >> 1
DYADIC_SCALE_SQ_M1 = (DYADIC_SCALE * DYADIC_SCALE) - 1
DYADIC_SHIFT_2 = 2 * DYADIC_SHIFT

# Pinned canonical Q30 flow constants (Locked Plan §2.4).
Q30_SHIFT = 30
Q30_SCALE = 1 << Q30_SHIFT  # 1,073,741,824
Q30_MASK = Q30_SCALE - 1
PI_LO_Q30 = 3373258724
PI_HI_Q30 = 3373259799
PI_MID_Q30 = 3373259262
HALF_PI_Q30 = 1686629631  # PI_MID_Q30 // 2 exact
PI_RAD_Q30 = 538
COSH_TAU_Q30 = 1075084281
SINH_TAU_Q30 = 53709464
COSH_TAU_MINUS1_Q30 = 1342457  # COSH_TAU_Q30 - Q30_SCALE
Q30_C_INV2 = 536870912
Q30_C_INV6 = 178956971
Q30_C_INV24 = 44739243
Q30_C_INV120 = 8947849
Q30_C_INV720 = 1491308
Q30_C_INV5040 = 213044
Q30_C_INV40320 = 26631
R_TH_SUB_Q30 = 3200
R_W_SUB_Q30 = 12000
SAG_TH_Q30 = 469763
SAG_W_OFFSET_Q30 = 75161928  # >= (7/100) * 2^30
CW_MAX_Q30 = 2931315179  # 2.73 * 2^30

# Factorials for alternating Taylor trig enclosures.
_FACT = (
    1,
    1,
    2,
    6,
    24,
    120,
    720,
    5040,
    40320,
    362880,
    3628800,
    39916800,
    479001600,
    6227020800,
)


def _is_strict_int(x: Any) -> bool:
    """Return True iff `x` is a Python int (excluding bool)."""
    return isinstance(x, int) and not isinstance(x, bool)


def _frac_floor(f: Fraction) -> int:
    return f.numerator // f.denominator


def _frac_ceil(f: Fraction) -> int:
    return (f.numerator + f.denominator - 1) // f.denominator


def _frac_floor_d(f: Fraction) -> int:
    """Exact floor(f * 2^DYADIC_SHIFT)."""
    return (f.numerator << DYADIC_SHIFT) // f.denominator


def _frac_ceil_d(f: Fraction) -> int:
    """Exact ceil(f * 2^DYADIC_SHIFT)."""
    return ((f.numerator << DYADIC_SHIFT) + f.denominator - 1) // f.denominator


def _frac_to_iv_d(f: Fraction) -> tuple[int, int]:
    return (_frac_floor_d(f), _frac_ceil_d(f))


def _tdiv(a: int, b: int) -> int:
    """Sign-symmetric integer division truncating toward zero (b > 0)."""
    return a // b if a >= 0 else -((-a) // b)


def _qmul30(a: int, b: int) -> int:
    """Sign-symmetric Q30 multiply `tdiv(a * b, 2^30)`."""
    p = a * b
    return (p >> Q30_SHIFT) if p >= 0 else -((-p) >> Q30_SHIFT)


def _compute_machin_pi_frac() -> Fraction:
    """Exact rational pi via Machin's formula: pi = 16*atan(1/5) - 4*atan(1/239) (>25 digits)."""
    def _atan_inv(inv_x: int, terms: int) -> Fraction:
        total = Fraction(0)
        pow_den = inv_x
        inv_sq = inv_x * inv_x
        for k in range(terms):
            term = Fraction(1, (2 * k + 1) * pow_den)
            total = total + term if (k & 1) == 0 else total - term
            pow_den *= inv_sq
        return total

    return 16 * _atan_inv(5, 20) - 4 * _atan_inv(239, 8)


# >25-digit exact rational pi for canonical table generation (Plan §2.2 >= 18 digits).
PI_MACHIN_FRAC: Fraction = _compute_machin_pi_frac()

PI_LO_D = _frac_floor_d(PI_LO)
PI_HI_D = _frac_ceil_d(PI_HI)
HALF_PI_LO_D = _frac_floor_d(PI_LO / 2)
HALF_PI_HI_D = _frac_ceil_d(PI_HI / 2)
HALF_PI_MID_D = (HALF_PI_LO_D + HALF_PI_HI_D) >> 1
TWO_PI_LO_D = _frac_floor_d(PI_LO * 2)
TWO_PI_HI_D = _frac_ceil_d(PI_HI * 2)
_TRIG_REDUCED_LIMIT_D = (3 * DYADIC_SCALE) >> 1


# ---------------------------------------------------------------------------
# Section 1: Pure-Fraction Exact Trig Enclosure & Trig Table Verification
# ---------------------------------------------------------------------------


def _sin_cos_pos_frac(t: Fraction) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
    """Exact rational enclosure of (sin(t), cos(t)) for 0 <= t <= 1 (< pi/2)."""
    if t < 0 or t > 1:
        raise ValueError(f"Expected 0 <= t <= 1, got {t}")
    if t == 0:
        return (Fraction(0), Fraction(0)), (Fraction(1), Fraction(1))

    t2 = t * t
    t3 = t2 * t
    t4 = t2 * t2
    t5 = t4 * t
    t6 = t4 * t2
    t7 = t6 * t
    t8 = t4 * t4
    t9 = t8 * t
    t10 = t8 * t2
    t11 = t10 * t
    t12 = t10 * t2

    s_hi = t - t3 / _FACT[3] + t5 / _FACT[5] - t7 / _FACT[7] + t9 / _FACT[9]
    s_lo = s_hi - t11 / _FACT[11]
    if s_lo < 0:
        s_lo = Fraction(0)
    if s_hi > 1:
        s_hi = Fraction(1)

    c_lo = (
        Fraction(1)
        - t2 / _FACT[2]
        + t4 / _FACT[4]
        - t6 / _FACT[6]
        + t8 / _FACT[8]
        - t10 / _FACT[10]
    )
    c_hi = c_lo + t12 / _FACT[12]
    if c_lo < 0:
        c_lo = Fraction(0)
    if c_hi > 1:
        c_hi = Fraction(1)

    return (s_lo, s_hi), (c_lo, c_hi)


def sincos_alpha_pi_frac(
    alpha: Fraction,
) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
    """Exact rational enclosure of (sin(alpha*pi), cos(alpha*pi)) for pi in [PI_LO, PI_HI].

    Octant-reduces `alpha` into [0, 1/4] before multiplying by PI_LO/PI_HI,
    yielding interval width <= 2.52e-7 across all m.
    """
    k2 = _frac_floor((alpha + 1) / 2)
    a = alpha - 2 * k2

    sin_sign = 1
    cos_sign = 1
    if a < 0:
        a = -a
        sin_sign = -1
    if a > Fraction(1, 2):
        a = Fraction(1) - a
        cos_sign = -cos_sign
    swap = False
    if a > Fraction(1, 4):
        a = Fraction(1, 2) - a
        swap = True

    x_lo = a * PI_LO
    x_hi = a * PI_HI
    (s_at_lo, _), (_, c_at_lo_hi) = _sin_cos_pos_frac(x_lo)
    (_, s_at_hi), (c_at_hi_lo, _) = _sin_cos_pos_frac(x_hi)

    s_iv = (s_at_lo, s_at_hi)
    c_iv = (c_at_hi_lo, c_at_lo_hi)

    if swap:
        s_iv, c_iv = c_iv, s_iv
    if sin_sign < 0:
        s_iv = (-s_iv[1], -s_iv[0])
    if cos_sign < 0:
        c_iv = (-c_iv[1], -c_iv[0])
    return s_iv, c_iv


def _sincos_alpha_pi_high_prec_frac(alpha: Fraction) -> tuple[Fraction, Fraction]:
    """High-precision (>20-digit) exact rational (sin(alpha*pi), cos(alpha*pi)) via Machin pi."""
    k2 = _frac_floor((alpha + 1) / 2)
    a = alpha - 2 * k2
    sin_sign = 1
    cos_sign = 1
    if a < 0:
        a = -a
        sin_sign = -1
    if a > Fraction(1, 2):
        a = Fraction(1) - a
        cos_sign = -cos_sign
    swap = False
    if a > Fraction(1, 4):
        a = Fraction(1, 2) - a
        swap = True

    # Round Machin pi to 18 decimal digits (exact denominator 10^18, matching Plan §2.2).
    pi_18 = Fraction(round(PI_MACHIN_FRAC * 10**18), 10**18)
    x = a * pi_18
    x2 = x * x
    # Degree-19 sin and degree-20 cos on [0, pi/4]: error < 10^-20.
    s_val = Fraction(0)
    term_s = x
    for k in range(10):
        s_val = s_val + term_s if (k & 1) == 0 else s_val - term_s
        term_s = term_s * x2 / ((2 * k + 2) * (2 * k + 3))
    c_val = Fraction(0)
    term_c = Fraction(1)
    for k in range(11):
        c_val = c_val + term_c if (k & 1) == 0 else c_val - term_c
        term_c = term_c * x2 / ((2 * k + 1) * (2 * k + 2))

    if swap:
        s_val, c_val = c_val, s_val
    if sin_sign < 0:
        s_val = -s_val
    if cos_sign < 0:
        c_val = -c_val
    return s_val, c_val


def trig_table_sha256(m_trig: int, q_shift: int, sin_q: list[int] | tuple[int, ...], cos_q: list[int] | tuple[int, ...]) -> str:
    """Canonical SHA-256 of trig table payload."""
    raw = json.dumps(
        {"m_trig": m_trig, "q_shift": q_shift, "sin_q": list(sin_q), "cos_q": list(cos_q)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_exact_trig_table(
    m_trig: int = 1600,
    q_shift: int = 11,
    *,
    legacy_keys: bool = False,
) -> dict[str, Any]:
    """Build the canonical Q4.11 trig table via 18-digit Machin pi + round-half-to-even (Plan §2.2).

    Uses pure exact rational arithmetic (zero floats) and satisfies exact mirror
    symmetry `sin_q[m_trig - 1 - m] == -sin_q[m]`, `cos_q[m_trig - 1 - m] == cos_q[m]`.
    """
    if not _is_strict_int(m_trig) or m_trig <= 0:
        raise ValueError("m_trig must be a positive int")
    if not _is_strict_int(q_shift) or q_shift < 1:
        raise ValueError("q_shift must be an int >= 1")
    q_scale = 1 << q_shift
    sin_tbl: list[int] = []
    cos_tbl: list[int] = []
    for m in range(m_trig):
        alpha = Fraction(-1) + Fraction(2 * m + 1, m_trig)
        s_val, c_val = _sincos_alpha_pi_high_prec_frac(alpha)
        # Python's round(Fraction) implements exact round-half-to-even.
        s_q = max(-q_scale, min(q_scale, int(round(s_val * q_scale))))
        c_q = max(-q_scale, min(q_scale, int(round(c_val * q_scale))))
        sin_tbl.append(s_q)
        cos_tbl.append(c_q)
    out: dict[str, Any] = {
        "m_trig": m_trig,
        "q_shift": q_shift,
        "sin_q": sin_tbl,
        "cos_q": cos_tbl,
        "sha256": trig_table_sha256(m_trig, q_shift, sin_tbl, cos_tbl),
    }
    if legacy_keys:
        out["sin"] = list(sin_tbl)
        out["cos"] = list(cos_tbl)
    return out


def _extract_trig_arrays(trig: dict[str, Any]) -> tuple[list[Any] | None, list[Any] | None, str | None]:
    """Accept Plan §2.5 `sin_q`/`cos_q`, legacy `sin`/`cos`, and flat `sin_table`/`cos_table`."""
    sin_arr = trig.get("sin_q") if "sin_q" in trig else trig.get("sin")
    cos_arr = trig.get("cos_q") if "cos_q" in trig else trig.get("cos")
    if "sin_q" in trig and "sin" in trig and trig["sin_q"] != trig["sin"]:
        return None, None, "trig_table contains conflicting sin_q and sin arrays"
    if "cos_q" in trig and "cos" in trig and trig["cos_q"] != trig["cos"]:
        return None, None, "trig_table contains conflicting cos_q and cos arrays"
    return sin_arr, cos_arr, None


def _extract_trig_spec(
    spec_dict: dict[str, Any],
) -> tuple[int | None, int | None, list[Any] | None, list[Any] | None, str | None, str | None]:
    """Extract `(m_trig, q_shift, sin_arr, cos_arr, err_code, err_detail)` from nested or flat spec."""
    trig = spec_dict.get("trig_table")
    has_flat = ("sin_table" in spec_dict) or ("cos_table" in spec_dict)
    if isinstance(trig, dict):
        m_trig = trig.get("m_trig", spec_dict.get("m_trig"))
        q_shift = trig.get("q_shift", 11)
        if not _is_strict_int(m_trig) or m_trig <= 0:
            return None, None, None, None, "TRIG_TABLE_INVALID", "trig_table.m_trig invalid"
        if not _is_strict_int(q_shift) or q_shift < 1 or q_shift > 30:
            return None, None, None, None, "TRIG_TABLE_INVALID", "trig_table.q_shift invalid"
        sin_arr, cos_arr, conflict_err = _extract_trig_arrays(trig)
        if conflict_err is not None:
            return None, None, None, None, "TRIG_TABLE_INVALID", conflict_err
        if has_flat:
            if "sin_table" in spec_dict and spec_dict["sin_table"] != sin_arr:
                return None, None, None, None, "TRIG_TABLE_INVALID", "trig_table disagrees with sin_table"
            if "cos_table" in spec_dict and spec_dict["cos_table"] != cos_arr:
                return None, None, None, None, "TRIG_TABLE_INVALID", "trig_table disagrees with cos_table"
        return m_trig, q_shift, sin_arr, cos_arr, None, None

    if has_flat:
        m_trig = spec_dict.get("m_trig", 1600)
        q_shift = spec_dict.get("q_shift", 11)
        if not _is_strict_int(m_trig) or m_trig <= 0:
            return None, None, None, None, "TRIG_TABLE_INVALID", "m_trig invalid"
        if not _is_strict_int(q_shift) or q_shift < 1 or q_shift > 30:
            return None, None, None, None, "TRIG_TABLE_INVALID", "q_shift invalid"
        return m_trig, q_shift, spec_dict.get("sin_table"), spec_dict.get("cos_table"), None, None

    return None, None, None, None, "SPEC_INVALID", "missing trig_table dict or flat sin_table/cos_table"


def verify_trig_table(spec_dict: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    """Independently verify every sin/cos entry in `spec_dict['trig_table']` or flat `sin_table`/`cos_table`.

    Locked Plan §2.2 tolerance:
      `tol = Fraction(1, 2 * 2^q_shift) + Fraction(1, 1_000_000)`
      (for `q_shift = 11`: `Fraction(1, 4096) + Fraction(1, 1_000_000)`).
    Rejects the entire check if ANY single entry is non-int (excluding bool),
    out of `[-2^q_shift, 2^q_shift]`, or outside tolerance across `[PI_LO, PI_HI]`.
    """
    violations: list[dict[str, Any]] = []
    if not isinstance(spec_dict, dict):
        return False, [{"code": "SPEC_INVALID", "detail": "spec_dict must be a dict"}]

    m_trig, q_shift, sin_arr, cos_arr, err_code, err_detail = _extract_trig_spec(spec_dict)
    if err_code is not None:
        return False, [{"code": err_code, "detail": err_detail or "trig table invalid"}]
    assert m_trig is not None and q_shift is not None

    # Cross-check with legacy `model` block if present.
    model = spec_dict.get("model")
    if isinstance(model, dict):
        if "m_trig" in model and model["m_trig"] != m_trig:
            return False, [{"code": "TRIG_TABLE_INVALID", "detail": "trig_table.m_trig != model.m_trig"}]
        if "q_shift" in model and model["q_shift"] != q_shift:
            return False, [{"code": "TRIG_TABLE_INVALID", "detail": "trig_table.q_shift != model.q_shift"}]

    if (
        not isinstance(sin_arr, list)
        or not isinstance(cos_arr, list)
        or len(sin_arr) != m_trig
        or len(cos_arr) != m_trig
    ):
        return False, [
            {
                "code": "TRIG_TABLE_INVALID",
                "detail": "trig_table sin_q/cos_q (or sin/cos or sin_table/cos_table) must be lists of length m_trig",
            }
        ]

    q_scale = 1 << q_shift
    # Locked Plan §2.2 tightened tolerance.
    tol = Fraction(1, 2 * q_scale) + Fraction(1, 1_000_000)

    for m in range(m_trig):
        sv = sin_arr[m]
        cv = cos_arr[m]
        if not _is_strict_int(sv) or sv < -q_scale or sv > q_scale:
            violations.append(
                {
                    "code": "TRIG_TABLE_ENTRY_OUT_OF_RANGE",
                    "table": "sin",
                    "index": m,
                    "value": sv,
                    "detail": f"sin[{m}]={sv!r} not int in [{-q_scale}, {q_scale}]",
                }
            )
            continue
        if not _is_strict_int(cv) or cv < -q_scale or cv > q_scale:
            violations.append(
                {
                    "code": "TRIG_TABLE_ENTRY_OUT_OF_RANGE",
                    "table": "cos",
                    "index": m,
                    "value": cv,
                    "detail": f"cos[{m}]={cv!r} not int in [{-q_scale}, {q_scale}]",
                }
            )
            continue

        alpha = Fraction(-1) + Fraction(2 * m + 1, m_trig)
        (s_lo, s_hi), (c_lo, c_hi) = sincos_alpha_pi_frac(alpha)

        s_val = Fraction(sv, q_scale)
        c_val = Fraction(cv, q_scale)

        if s_val < s_hi - tol or s_val > s_lo + tol:
            violations.append(
                {
                    "code": "TRIG_TABLE_ENTRY_OUT_OF_TOLERANCE",
                    "table": "sin",
                    "index": m,
                    "value": sv,
                    "detail": (
                        f"sin[{m}]={sv}/{q_scale} outside tolerance {tol} of "
                        f"[{float(s_lo):.9f}, {float(s_hi):.9f}]"
                    ),
                }
            )
        if c_val < c_hi - tol or c_val > c_lo + tol:
            violations.append(
                {
                    "code": "TRIG_TABLE_ENTRY_OUT_OF_TOLERANCE",
                    "table": "cos",
                    "index": m,
                    "value": cv,
                    "detail": (
                        f"cos[{m}]={cv}/{q_scale} outside tolerance {tol} of "
                        f"[{float(c_lo):.9f}, {float(c_hi):.9f}]"
                    ),
                }
            )

    return len(violations) == 0, violations


# ---------------------------------------------------------------------------
# Section 2: Exact 40-bit Dyadic Integer Interval Arithmetic (`picard_tm40`)
# ---------------------------------------------------------------------------


def _iv_mul_d(a_lo: int, a_hi: int, b_lo: int, b_hi: int) -> tuple[int, int]:
    p1 = a_lo * b_lo
    p2 = a_lo * b_hi
    p3 = a_hi * b_lo
    p4 = a_hi * b_hi
    lo = p1
    if p2 < lo:
        lo = p2
    if p3 < lo:
        lo = p3
    if p4 < lo:
        lo = p4
    hi = p1
    if p2 > hi:
        hi = p2
    if p3 > hi:
        hi = p3
    if p4 > hi:
        hi = p4
    return (lo >> DYADIC_SHIFT, (hi + DYADIC_MASK) >> DYADIC_SHIFT)


def _iv_mul_nonneg_d(a_lo: int, a_hi: int, c_lo: int, c_hi: int) -> tuple[int, int]:
    lo_p = a_lo * c_hi if a_lo < 0 else a_lo * c_lo
    hi_p = a_hi * c_hi if a_hi >= 0 else a_hi * c_lo
    return (lo_p >> DYADIC_SHIFT, (hi_p + DYADIC_MASK) >> DYADIC_SHIFT)


def _iv_sq_d(a_lo: int, a_hi: int) -> tuple[int, int]:
    if a_lo >= 0:
        return ((a_lo * a_lo) >> DYADIC_SHIFT, (a_hi * a_hi + DYADIC_MASK) >> DYADIC_SHIFT)
    if a_hi <= 0:
        return ((a_hi * a_hi) >> DYADIC_SHIFT, (a_lo * a_lo + DYADIC_MASK) >> DYADIC_SHIFT)
    m = -a_lo if -a_lo > a_hi else a_hi
    return (0, (m * m + DYADIC_MASK) >> DYADIC_SHIFT)


def _mul_0_h_d(lo: int, hi: int, h_hi_d: int) -> tuple[int, int]:
    out_lo = (lo * h_hi_d) >> DYADIC_SHIFT if lo < 0 else 0
    out_hi = (hi * h_hi_d + DYADIC_MASK) >> DYADIC_SHIFT if hi > 0 else 0
    return (out_lo, out_hi)


def _pt_sincos_pos_d(t_d: int) -> tuple[int, int, int, int]:
    """Return (s_lo, s_hi, c_lo, c_hi) in 40-bit dyadic units for 0 <= t_d <= 1.5 * 2^40."""
    if t_d == 0:
        return (0, 0, DYADIC_SCALE, DYADIC_SCALE)

    sh = DYADIC_SHIFT
    mk = DYADIC_MASK

    t2_lo = (t_d * t_d) >> sh
    t2_hi = (t_d * t_d + mk) >> sh
    t3_lo = (t2_lo * t_d) >> sh
    t3_hi = (t2_hi * t_d + mk) >> sh
    t4_lo = (t2_lo * t2_lo) >> sh
    t4_hi = (t2_hi * t2_hi + mk) >> sh
    t5_lo = (t4_lo * t_d) >> sh
    t5_hi = (t4_hi * t_d + mk) >> sh
    t6_lo = (t4_lo * t2_lo) >> sh
    t6_hi = (t4_hi * t2_hi + mk) >> sh
    t7_lo = (t6_lo * t_d) >> sh
    t7_hi = (t6_hi * t_d + mk) >> sh
    t8_lo = (t4_lo * t4_lo) >> sh
    t8_hi = (t4_hi * t4_hi + mk) >> sh
    t9_hi = (t8_hi * t_d + mk) >> sh
    t10_hi = (t8_hi * t2_hi + mk) >> sh

    s_lo = t_d - (t3_hi + 5) // 6 + t5_lo // 120 - (t7_hi + 5039) // 5040
    s_hi = (
        t_d
        - t3_lo // 6
        + (t5_hi + 119) // 120
        - t7_lo // 5040
        + (t9_hi + 362879) // 362880
    )
    c_lo = (
        DYADIC_SCALE
        - (t2_hi + 1) // 2
        + t4_lo // 24
        - (t6_hi + 719) // 720
        + t8_lo // 40320
        - (t10_hi + 3628799) // 3628800
    )
    c_hi = (
        DYADIC_SCALE
        - t2_lo // 2
        + (t4_hi + 23) // 24
        - t6_lo // 720
        + (t8_hi + 40319) // 40320
    )

    if s_lo < 0:
        s_lo = 0
    if s_hi > DYADIC_SCALE:
        s_hi = DYADIC_SCALE
    if c_lo < 0:
        c_lo = 0
    if c_hi > DYADIC_SCALE:
        c_hi = DYADIC_SCALE
    return (s_lo, s_hi, c_lo, c_hi)


def pt_sincos_d(x_d: int) -> tuple[int, int, int, int]:
    """Exact 40-bit dyadic enclosure `(s_lo, s_hi, c_lo, c_hi)` of sin(x), cos(x)."""
    q = (x_d + (HALF_PI_MID_D >> 1)) // HALF_PI_MID_D
    if q == 0:
        r_lo = x_d
        r_hi = x_d
    elif q > 0:
        r_lo = x_d - q * HALF_PI_HI_D
        r_hi = x_d - q * HALF_PI_LO_D
    else:
        r_lo = x_d - q * HALF_PI_LO_D
        r_hi = x_d - q * HALF_PI_HI_D

    if r_lo < -_TRIG_REDUCED_LIMIT_D or r_hi > _TRIG_REDUCED_LIMIT_D:
        return (-DYADIC_SCALE, DYADIC_SCALE, -DYADIC_SCALE, DYADIC_SCALE)

    if r_lo == r_hi:
        if r_lo >= 0:
            sr_lo, sr_hi, cr_lo, cr_hi = _pt_sincos_pos_d(r_lo)
        else:
            sp_lo, sp_hi, cr_lo, cr_hi = _pt_sincos_pos_d(-r_lo)
            sr_lo, sr_hi = -sp_hi, -sp_lo
    else:
        r_m = (r_lo + r_hi) >> 1
        eps = r_hi - r_m
        if r_m - r_lo > eps:
            eps = r_m - r_lo
        if r_m >= 0:
            sr_lo, sr_hi, cr_lo, cr_hi = _pt_sincos_pos_d(r_m)
        else:
            sp_lo, sp_hi, cr_lo, cr_hi = _pt_sincos_pos_d(-r_m)
            sr_lo, sr_hi = -sp_hi, -sp_lo
        sr_lo -= eps
        sr_hi += eps
        cr_lo -= eps
        cr_hi += eps
        if sr_lo < -DYADIC_SCALE:
            sr_lo = -DYADIC_SCALE
        if sr_hi > DYADIC_SCALE:
            sr_hi = DYADIC_SCALE
        if cr_lo < -DYADIC_SCALE:
            cr_lo = -DYADIC_SCALE
        if cr_hi > DYADIC_SCALE:
            cr_hi = DYADIC_SCALE

    quad = q & 3
    if quad == 0:
        return (sr_lo, sr_hi, cr_lo, cr_hi)
    if quad == 1:
        return (cr_lo, cr_hi, -sr_hi, -sr_lo)
    if quad == 2:
        return (-sr_hi, -sr_lo, -cr_hi, -cr_lo)
    return (-cr_hi, -cr_lo, sr_lo, sr_hi)


def iv_sincos_d(a_d: int, b_d: int) -> tuple[int, int, int, int]:
    """Exact 40-bit dyadic enclosure `(s_lo, s_hi, c_lo, c_hi)` of sin and cos over [a_d, b_d]/2^40."""
    if a_d > b_d:
        raise ValueError(f"Empty interval [{a_d}, {b_d}]")
    if a_d == b_d:
        return pt_sincos_d(a_d)
    if b_d - a_d >= TWO_PI_LO_D:
        return (-DYADIC_SCALE, DYADIC_SCALE, -DYADIC_SCALE, DYADIC_SCALE)

    sa_lo, sa_hi, ca_lo, ca_hi = pt_sincos_d(a_d)
    sb_lo, sb_hi, cb_lo, cb_hi = pt_sincos_d(b_d)

    s_lo = sa_lo if sa_lo < sb_lo else sb_lo
    s_hi = sa_hi if sa_hi > sb_hi else sb_hi
    c_lo = ca_lo if ca_lo < cb_lo else cb_lo
    c_hi = ca_hi if ca_hi > cb_hi else cb_hi

    den_lo = HALF_PI_HI_D if a_d >= 0 else HALF_PI_LO_D
    m_min = (a_d + den_lo - 1) // den_lo
    den_hi = HALF_PI_LO_D if b_d >= 0 else HALF_PI_HI_D
    m_max = b_d // den_hi

    for m in range(m_min, m_max + 1):
        if m == 0:
            cm_lo = 0
            cm_hi = 0
        elif m > 0:
            cm_lo = m * HALF_PI_LO_D
            cm_hi = m * HALF_PI_HI_D
        else:
            cm_lo = m * HALF_PI_HI_D
            cm_hi = m * HALF_PI_LO_D
        if cm_lo <= b_d and a_d <= cm_hi:
            r = m & 3
            if r == 0:
                c_hi = DYADIC_SCALE
            elif r == 1:
                s_hi = DYADIC_SCALE
            elif r == 2:
                c_lo = -DYADIC_SCALE
            else:
                s_lo = -DYADIC_SCALE

    return (s_lo, s_hi, c_lo, c_hi)


# ---------------------------------------------------------------------------
# Section 3A: Independent Picard-Lindelof + 2x2 Linear Taylor-Model (`picard_tm40`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OdeStepConstants:
    """Precomputed exact 40-bit dyadic constants for `picard_tm40`."""

    dt: Fraction
    delta: Fraction
    n_substeps: int
    h_lo: int
    h_hi: int
    h2_2_lo: int
    h2_2_hi: int
    h3_6_lo: int
    h3_6_hi: int
    h4_24_lo: int
    h4_24_hi: int
    dist_om_hi: int
    dist_th_hi: int
    u_bounds_d: tuple[tuple[int, int], ...]
    ud_bounds_d: tuple[tuple[int, int], ...]


def build_ode_constants(
    dt: Fraction,
    delta: Fraction,
    torques: tuple[Fraction, ...],
    n_substeps: int | None = None,
) -> OdeStepConstants:
    if n_substeps is None:
        n_substeps = max(4, _frac_ceil(dt * 20))
    if not _is_strict_int(n_substeps) or n_substeps < 1:
        raise ValueError("n_substeps must be a positive int")
    h = dt / n_substeps
    h2_2 = (h * h) / 2
    h3_6 = (h * h * h) / 6
    h4_24 = (h * h * h * h) / 24
    h_lo, h_hi = _frac_to_iv_d(h)
    h2_2_lo, h2_2_hi = _frac_to_iv_d(h2_2)
    h3_6_lo, h3_6_hi = _frac_to_iv_d(h3_6)
    h4_24_lo, h4_24_hi = _frac_to_iv_d(h4_24)
    dist_om_hi = _frac_ceil_d(h * delta)
    dist_th_hi = _frac_ceil_d(h2_2 * delta)
    u_bounds = tuple(_frac_to_iv_d(u) for u in torques)
    ud_bounds = tuple((_frac_floor_d(u - delta), _frac_ceil_d(u + delta)) for u in torques)
    return OdeStepConstants(
        dt=dt,
        delta=delta,
        n_substeps=n_substeps,
        h_lo=h_lo,
        h_hi=h_hi,
        h2_2_lo=h2_2_lo,
        h2_2_hi=h2_2_hi,
        h3_6_lo=h3_6_lo,
        h3_6_hi=h3_6_hi,
        h4_24_lo=h4_24_lo,
        h4_24_hi=h4_24_hi,
        dist_om_hi=dist_om_hi,
        dist_th_hi=dist_th_hi,
        u_bounds_d=u_bounds,
        ud_bounds_d=ud_bounds,
    )


def enclose_ode_step_d(
    th0_lo: int,
    th0_hi: int,
    om0_lo: int,
    om0_hi: int,
    u_lo: int,
    u_hi: int,
    ud_lo: int,
    ud_hi: int,
    c: OdeStepConstants,
) -> tuple[int, int, int, int, int, int, int, int]:
    """Verified Picard-Lindelof + 2x2 Linear Taylor-Model enclosure over [0, dt]."""
    sh = DYADIC_SHIFT
    mk = DYADIC_MASK
    half = DYADIC_HALF
    sc = DYADIC_SCALE
    sq_m1 = DYADIC_SCALE_SQ_M1
    sh2 = DYADIC_SHIFT_2

    h_lo, h_hi = c.h_lo, c.h_hi
    h2_lo, h2_hi = c.h2_2_lo, c.h2_2_hi
    h3_lo, h3_hi = c.h3_6_lo, c.h3_6_hi
    h4_lo, h4_hi = c.h4_24_lo, c.h4_24_hi
    dist_th = c.dist_th_hi
    dist_om = c.dist_om_hi

    m_th = (th0_lo + th0_hi) >> 1
    e_th = th0_hi - m_th
    if m_th - th0_lo > e_th:
        e_th = m_th - th0_lo

    m_om = (om0_lo + om0_hi) >> 1
    e_om = om0_hi - m_om
    if m_om - om0_lo > e_om:
        e_om = m_om - om0_lo

    a00, a01 = sc, 0
    a10, a11 = 0, sc
    r_th_lo, r_th_hi = 0, 0
    r_om_lo, r_om_hi = 0, 0

    tube_th_lo = th0_lo
    tube_th_hi = th0_hi
    tube_om_lo = om0_lo
    tube_om_hi = om0_hi

    a0_acc_lo = -sc + ud_lo
    a0_acc_hi = sc + ud_hi

    for _ in range(c.n_substeps):
        rad_th = ((abs(a00) * e_th + abs(a01) * e_om) + mk) >> sh
        rad_om = ((abs(a10) * e_th + abs(a11) * e_om) + mk) >> sh
        th_lo = m_th - rad_th + r_th_lo
        th_hi = m_th + rad_th + r_th_hi
        om_lo = m_om - rad_om + r_om_lo
        om_hi = m_om + rad_om + r_om_hi

        # Verified Picard-Lindelof a-priori box on [0, h].
        d_lo, d_hi = _mul_0_h_d(a0_acc_lo, a0_acc_hi, h_hi)
        t_om_lo = om_lo + d_lo
        t_om_hi = om_hi + d_hi
        d_lo, d_hi = _mul_0_h_d(t_om_lo, t_om_hi, h_hi)
        t_th_lo = th_lo + d_lo
        t_th_hi = th_hi + d_hi

        st_lo, st_hi, ct_lo, ct_hi = iv_sincos_d(t_th_lo, t_th_hi)
        d_lo, d_hi = _mul_0_h_d(st_lo + ud_lo, st_hi + ud_hi, h_hi)
        n_om_lo = om_lo + d_lo
        n_om_hi = om_hi + d_hi
        if n_om_lo > t_om_lo:
            t_om_lo = n_om_lo
        if n_om_hi < t_om_hi:
            t_om_hi = n_om_hi
        d_lo, d_hi = _mul_0_h_d(t_om_lo, t_om_hi, h_hi)
        n_th_lo = th_lo + d_lo
        n_th_hi = th_hi + d_hi
        if n_th_lo > t_th_lo:
            t_th_lo = n_th_lo
        if n_th_hi < t_th_hi:
            t_th_hi = n_th_hi

        st_lo, st_hi, ct_lo, ct_hi = iv_sincos_d(t_th_lo, t_th_hi)
        d_lo, d_hi = _mul_0_h_d(st_lo + ud_lo, st_hi + ud_hi, h_hi)
        n_om_lo = om_lo + d_lo
        n_om_hi = om_hi + d_hi
        if n_om_lo > t_om_lo:
            t_om_lo = n_om_lo
        if n_om_hi < t_om_hi:
            t_om_hi = n_om_hi
        d_lo, d_hi = _mul_0_h_d(t_om_lo, t_om_hi, h_hi)
        n_th_lo = th_lo + d_lo
        n_th_hi = th_hi + d_hi
        if n_th_lo > t_th_lo:
            t_th_lo = n_th_lo
        if n_th_hi < t_th_hi:
            t_th_hi = n_th_hi

        if t_th_lo < tube_th_lo:
            tube_th_lo = t_th_lo
        if t_th_hi > tube_th_hi:
            tube_th_hi = t_th_hi
        if t_om_lo < tube_om_lo:
            tube_om_lo = t_om_lo
        if t_om_hi > tube_om_hi:
            tube_om_hi = t_om_hi

        # 2nd-derivative enclosure G_k of sin(theta(t)).
        om2_lo, om2_hi = _iv_sq_d(t_om_lo, t_om_hi)
        g1_lo, g1_hi = _iv_mul_d(-st_hi, -st_lo, om2_lo, om2_hi)
        g2_lo, g2_hi = _iv_mul_d(ct_lo, ct_hi, st_lo + ud_lo, st_hi + ud_hi)
        g_lo = g1_lo + g2_lo
        g_hi = g1_hi + g2_hi

        w_th_lo, w_th_hi = _iv_mul_nonneg_d(g_lo, g_hi, h4_lo, h4_hi)
        w_th_lo -= dist_th
        w_th_hi += dist_th

        w_om_lo, w_om_hi = _iv_mul_nonneg_d(g_lo, g_hi, h3_lo, h3_hi)
        w_om_lo -= dist_om
        w_om_hi += dist_om

        # Nominal Taylor flow Phi(m_th, m_om).
        sm_lo, sm_hi, cm_lo, cm_hi = pt_sincos_d(m_th)
        su_lo = sm_lo + u_lo
        su_hi = sm_hi + u_hi
        cw_lo, cw_hi = _iv_mul_d(cm_lo, cm_hi, m_om, m_om)

        t_hm_lo, t_hm_hi = _iv_mul_nonneg_d(m_om, m_om, h_lo, h_hi)
        t_h2su_lo, t_h2su_hi = _iv_mul_nonneg_d(su_lo, su_hi, h2_lo, h2_hi)
        t_h3cw_lo, t_h3cw_hi = _iv_mul_nonneg_d(cw_lo, cw_hi, h3_lo, h3_hi)
        phi_th_lo = m_th + t_hm_lo + t_h2su_lo + t_h3cw_lo
        phi_th_hi = m_th + t_hm_hi + t_h2su_hi + t_h3cw_hi

        t_hsu_lo, t_hsu_hi = _iv_mul_nonneg_d(su_lo, su_hi, h_lo, h_hi)
        t_h2cw_lo, t_h2cw_hi = _iv_mul_nonneg_d(cw_lo, cw_hi, h2_lo, h2_hi)
        phi_om_lo = m_om + t_hsu_lo + t_h2cw_lo
        phi_om_hi = m_om + t_hsu_hi + t_h2cw_hi

        m_th_new = (phi_th_lo + phi_th_hi) >> 1
        dphi_th_lo = phi_th_lo - m_th_new
        dphi_th_hi = phi_th_hi - m_th_new

        m_om_new = (phi_om_lo + phi_om_hi) >> 1
        dphi_om_lo = phi_om_lo - m_om_new
        dphi_om_hi = phi_om_hi - m_om_new

        # Interval Jacobian J_k over B_k via 1-Lipschitz around m_th intersected with Picard tube.
        half_th = th_hi - m_th
        if m_th - th_lo > half_th:
            half_th = m_th - th_lo
        sb_lo = sm_lo - half_th
        if st_lo > sb_lo:
            sb_lo = st_lo
        sb_hi = sm_hi + half_th
        if st_hi < sb_hi:
            sb_hi = st_hi
        cb_lo = cm_lo - half_th
        if ct_lo > cb_lo:
            cb_lo = ct_lo
        cb_hi = cm_hi + half_th
        if ct_hi < cb_hi:
            cb_hi = ct_hi
        sw_lo, sw_hi = _iv_mul_d(sb_lo, sb_hi, om_lo, om_hi)

        h2c_lo, h2c_hi = _iv_mul_nonneg_d(cb_lo, cb_hi, h2_lo, h2_hi)
        h3c_lo, h3c_hi = _iv_mul_nonneg_d(cb_lo, cb_hi, h3_lo, h3_hi)
        hc_lo, hc_hi = _iv_mul_nonneg_d(cb_lo, cb_hi, h_lo, h_hi)
        h2sw_lo, h2sw_hi = _iv_mul_nonneg_d(sw_lo, sw_hi, h2_lo, h2_hi)
        h3sw_lo, h3sw_hi = _iv_mul_nonneg_d(sw_lo, sw_hi, h3_lo, h3_hi)

        j00_lo = sc + h2c_lo - h3sw_hi
        j00_hi = sc + h2c_hi - h3sw_lo
        j01_lo = h_lo + h3c_lo
        j01_hi = h_hi + h3c_hi
        j10_lo = hc_lo - h2sw_hi
        j10_hi = hc_hi - h2sw_lo
        j11_lo = sc + h2c_lo
        j11_hi = sc + h2c_hi

        M00 = (j00_lo + j00_hi) >> 1
        E00 = j00_hi - M00
        if M00 - j00_lo > E00:
            E00 = M00 - j00_lo
        M01 = (j01_lo + j01_hi) >> 1
        E01 = j01_hi - M01
        if M01 - j01_lo > E01:
            E01 = M01 - j01_lo
        M10 = (j10_lo + j10_hi) >> 1
        E10 = j10_hi - M10
        if M10 - j10_lo > E10:
            E10 = M10 - j10_lo
        M11 = (j11_lo + j11_hi) >> 1
        E11 = j11_hi - M11
        if M11 - j11_lo > E11:
            E11 = M11 - j11_lo

        p00 = M00 * a00 + M01 * a10
        p01 = M00 * a01 + M01 * a11
        p10 = M10 * a00 + M11 * a10
        p11 = M10 * a01 + M11 * a11

        na00 = (p00 + half) >> sh
        na01 = (p01 + half) >> sh
        na10 = (p10 + half) >> sh
        na11 = (p11 + half) >> sh

        mat_err_0 = (abs(p00 - (na00 << sh)) * e_th + abs(p01 - (na01 << sh)) * e_om + sq_m1) >> sh2
        mat_err_1 = (abs(p10 - (na10 << sh)) * e_th + abs(p11 - (na11 << sh)) * e_om + sq_m1) >> sh2

        jac_err_0 = (E00 * rad_th + E01 * rad_om + mk) >> sh
        jac_err_1 = (E10 * rad_th + E11 * rad_om + mk) >> sh

        jr00_lo, jr00_hi = _iv_mul_d(j00_lo, j00_hi, r_th_lo, r_th_hi)
        jr01_lo, jr01_hi = _iv_mul_d(j01_lo, j01_hi, r_om_lo, r_om_hi)
        jr10_lo, jr10_hi = _iv_mul_d(j10_lo, j10_hi, r_th_lo, r_th_hi)
        jr11_lo, jr11_hi = _iv_mul_d(j11_lo, j11_hi, r_om_lo, r_om_hi)

        nr_th_lo = dphi_th_lo - mat_err_0 - jac_err_0 + jr00_lo + jr01_lo + w_th_lo
        nr_th_hi = dphi_th_hi + mat_err_0 + jac_err_0 + jr00_hi + jr01_hi + w_th_hi
        nr_om_lo = dphi_om_lo - mat_err_1 - jac_err_1 + jr10_lo + jr11_lo + w_om_lo
        nr_om_hi = dphi_om_hi + mat_err_1 + jac_err_1 + jr10_hi + jr11_hi + w_om_hi

        c_th = (nr_th_lo + nr_th_hi) >> 1
        m_th = m_th_new + c_th
        r_th_lo = nr_th_lo - c_th
        r_th_hi = nr_th_hi - c_th

        c_om = (nr_om_lo + nr_om_hi) >> 1
        m_om = m_om_new + c_om
        r_om_lo = nr_om_lo - c_om
        r_om_hi = nr_om_hi - c_om

        a00, a01, a10, a11 = na00, na01, na10, na11

    rad_th = ((abs(a00) * e_th + abs(a01) * e_om) + mk) >> sh
    rad_om = ((abs(a10) * e_th + abs(a11) * e_om) + mk) >> sh
    end_th_lo = m_th - rad_th + r_th_lo
    end_th_hi = m_th + rad_th + r_th_hi
    end_om_lo = m_om - rad_om + r_om_lo
    end_om_hi = m_om + rad_om + r_om_hi

    if end_th_lo < tube_th_lo:
        tube_th_lo = end_th_lo
    if end_th_hi > tube_th_hi:
        tube_th_hi = end_th_hi
    if end_om_lo < tube_om_lo:
        tube_om_lo = end_om_lo
    if end_om_hi > tube_om_hi:
        tube_om_hi = end_om_hi

    return (
        end_th_lo,
        end_th_hi,
        end_om_lo,
        end_om_hi,
        tube_th_lo,
        tube_th_hi,
        tube_om_lo,
        tube_om_hi,
    )


def enclose_ode_step_frac(
    th0: tuple[Fraction, Fraction],
    om0: tuple[Fraction, Fraction],
    u: Fraction,
    dt: Fraction,
    delta: Fraction,
    n_substeps: int | None = None,
) -> dict[str, tuple[Fraction, Fraction]]:
    """Exact-Fraction wrapper around `picard_tm40`."""
    c = build_ode_constants(dt, delta, (u,), n_substeps=n_substeps)
    th0_lo, th0_hi = _frac_floor_d(th0[0]), _frac_ceil_d(th0[1])
    om0_lo, om0_hi = _frac_floor_d(om0[0]), _frac_ceil_d(om0[1])
    u_lo, u_hi = c.u_bounds_d[0]
    ud_lo, ud_hi = c.ud_bounds_d[0]
    et_lo, et_hi, eo_lo, eo_hi, tt_lo, tt_hi, to_lo, to_hi = enclose_ode_step_d(
        th0_lo, th0_hi, om0_lo, om0_hi, u_lo, u_hi, ud_lo, ud_hi, c
    )
    return {
        "end_theta": (Fraction(et_lo, DYADIC_SCALE), Fraction(et_hi, DYADIC_SCALE)),
        "end_omega": (Fraction(eo_lo, DYADIC_SCALE), Fraction(eo_hi, DYADIC_SCALE)),
        "tube_theta": (Fraction(tt_lo, DYADIC_SCALE), Fraction(tt_hi, DYADIC_SCALE)),
        "tube_omega": (Fraction(to_lo, DYADIC_SCALE), Fraction(to_hi, DYADIC_SCALE)),
    }


# ---------------------------------------------------------------------------
# Section 3B: Canonical Locked Plan §2.4 Q30 4-Substep Flow Engine (`plan_q30`)
# ---------------------------------------------------------------------------


def sin_cos_q30(x: int) -> tuple[int, int, bool]:
    """Canonical sign-symmetric Q30 degree-7/8 Horner sin/cos (Locked Plan §2.4).

    Returns `(s_q30, c_q30, ok)` where `ok=False` fail-closed if quadrant `q > 3`.
    Satisfies `sin_cos_q30(-x) == (-s, c, ok)` bit-for-bit.
    """
    neg = x < 0
    ax = -x if neg else x
    q = (ax + (HALF_PI_Q30 >> 1)) // HALF_PI_Q30
    if q > 3:
        return (0, 0, False)
    r = ax - q * HALF_PI_Q30
    r2 = _qmul30(r, r)

    # s_r = r - qmul(r, qmul(r2, C_INV6 - qmul(r2, C_INV120 - qmul(r2, C_INV5040))))
    t_s = Q30_C_INV120 - _qmul30(r2, Q30_C_INV5040)
    t_s = Q30_C_INV6 - _qmul30(r2, t_s)
    s_r = r - _qmul30(r, _qmul30(r2, t_s))

    # c_r = 2^30 - qmul(r2, C_INV2 - qmul(r2, C_INV24 - qmul(r2, C_INV720 - qmul(r2, C_INV40320))))
    t_c = Q30_C_INV720 - _qmul30(r2, Q30_C_INV40320)
    t_c = Q30_C_INV24 - _qmul30(r2, t_c)
    t_c = Q30_C_INV2 - _qmul30(r2, t_c)
    c_r = Q30_SCALE - _qmul30(r2, t_c)

    quad = q & 3
    if quad == 0:
        s_out, c_out = s_r, c_r
    elif quad == 1:
        s_out, c_out = c_r, -s_r
    elif quad == 2:
        s_out, c_out = -s_r, -c_r
    else:
        s_out, c_out = -c_r, s_r

    if neg:
        s_out = -s_out
    return (s_out, c_out, True)


@dataclass(frozen=True)
class PlanQ30Constants:
    """Precomputed exact Q30 constants for Locked Plan §2.4 4-substep flow."""

    w_max_q30: int
    delta_q30: int
    stay_th_q30: int
    stay_om_q30: int
    u_q30: tuple[int, ...]


def can_use_plan_q30(spec: ParsedSpec) -> bool:
    """True iff `spec` matches the pinned Q30 `tau=1/20, |u|<=4/10` domain of Plan §2.4."""
    return (
        spec.dt == Fraction(1, 5)
        and spec.substeps == 4
        and all(abs(u) <= Fraction(4, 10) for u in spec.torques)
    )


def build_plan_q30_constants(spec: ParsedSpec) -> PlanQ30Constants:
    if not can_use_plan_q30(spec):
        raise ValueError(
            "flow_mode='plan_q30' requires dt=1/5, substeps=4, and |u_k|<=4/10 "
            "(per Locked Plan §2.4); use flow_mode='picard_tm40' for custom plants"
        )
    w_max_q30 = _frac_ceil(spec.w_max * Q30_SCALE)
    delta_q30 = _frac_ceil(spec.delta * Q30_SCALE)
    stay_th_q30 = _frac_floor(spec.stay_theta * Q30_SCALE)
    stay_om_q30 = _frac_floor(spec.stay_omega * Q30_SCALE)
    u_q30 = tuple(_tdiv(u.numerator * Q30_SCALE, u.denominator) for u in spec.torques)
    return PlanQ30Constants(
        w_max_q30=w_max_q30,
        delta_q30=delta_q30,
        stay_th_q30=stay_th_q30,
        stay_om_q30=stay_om_q30,
        u_q30=u_q30,
    )


def enclose_block_plan_q30(
    i0: int,
    i1: int,
    j0: int,
    j1: int,
    n_theta: int,
    n_omega: int,
    u_q: int,
    q30_c: PlanQ30Constants,
) -> tuple[bool, int, int, int, int, bool, int, int, int, int, int, int, int, int]:
    """Exact Locked Plan §2.4 Q30 4-substep flow for cell/block `[i0, i1) x [j0, j1)`.

    Returns:
      `(in_bounds, p_lo, p_hi, j_lo, j_hi, inter_sample_in_stay,
        th_end_lo, th_end_hi, om_end_lo, om_end_hi,
        th_hull_lo, th_hull_hi, om_hull_lo, om_hull_hi)`
    where all 8 coordinate bounds are exact Q30 integers.
    """
    w_max_q30 = q30_c.w_max_q30
    delta_q30 = q30_c.delta_q30

    # Initial cell / block enclosure (bit-for-bit mirror-symmetric, Plan §2.4).
    c_th = _tdiv(PI_MID_Q30 * (i0 + i1 - n_theta), n_theta)
    r_th = (PI_HI_Q30 * (i1 - i0) + n_theta - 1) // n_theta + PI_RAD_Q30 + 1
    c_om = _tdiv(w_max_q30 * (j0 + j1 - n_omega), n_omega)
    r_om = (w_max_q30 * (j1 - j0) + n_omega - 1) // n_omega + 1

    th_hull_lo: int | None = None
    th_hull_hi: int | None = None
    om_hull_lo: int | None = None
    om_hull_hi: int | None = None

    d_cosh_m1 = delta_q30 * COSH_TAU_MINUS1_Q30
    d_sinh = delta_q30 * SINH_TAU_Q30

    for _ in range(4):
        abs_c_om = -c_om if c_om < 0 else c_om
        if abs_c_om > CW_MAX_Q30:
            return (False, 0, -1, 0, -1, False, 0, 0, 0, 0, 0, 0, 0, 0)
        s_hat, c_hat, sc_ok = sin_cos_q30(c_th)
        if not sc_ok:
            return (False, 0, -1, 0, -1, False, 0, 0, 0, 0, 0, 0, 0, 0)

        a1 = s_hat + u_q
        a2 = _qmul30(c_hat, c_om)
        w2 = _qmul30(c_om, c_om)
        a3 = -_qmul30(s_hat, w2) + _qmul30(c_hat, a1)

        c_th_next = c_th + _tdiv(c_om, 20) + _tdiv(a1, 800) + _tdiv(a2, 48000)
        c_om_next = c_om + _tdiv(a1, 20) + _tdiv(a2, 800) + _tdiv(a3, 48000)

        r_th_next = (
            (r_th * COSH_TAU_Q30 + r_om * SINH_TAU_Q30 + d_cosh_m1 + Q30_MASK) >> Q30_SHIFT
        ) + R_TH_SUB_Q30
        r_om_next = (
            (r_th * SINH_TAU_Q30 + r_om * COSH_TAU_Q30 + d_sinh + Q30_MASK) >> Q30_SHIFT
        ) + R_W_SUB_Q30

        sag_w = (abs_c_om + SAG_W_OFFSET_Q30 + 3199) // 3200

        sub_th_lo = (c_th if c_th < c_th_next else c_th_next) - r_th_next - SAG_TH_Q30
        sub_th_hi = (c_th if c_th > c_th_next else c_th_next) + r_th_next + SAG_TH_Q30
        sub_om_lo = (c_om if c_om < c_om_next else c_om_next) - r_om_next - sag_w
        sub_om_hi = (c_om if c_om > c_om_next else c_om_next) + r_om_next + sag_w

        if th_hull_lo is None or sub_th_lo < th_hull_lo:
            th_hull_lo = sub_th_lo
        if th_hull_hi is None or sub_th_hi > th_hull_hi:
            th_hull_hi = sub_th_hi
        if om_hull_lo is None or sub_om_lo < om_hull_lo:
            om_hull_lo = sub_om_lo
        if om_hull_hi is None or sub_om_hi > om_hull_hi:
            om_hull_hi = sub_om_hi

        c_th = c_th_next
        c_om = c_om_next
        r_th = r_th_next
        r_om = r_om_next

    assert th_hull_lo is not None and th_hull_hi is not None
    assert om_hull_lo is not None and om_hull_hi is not None

    th_end_lo = c_th - r_th
    th_end_hi = c_th + r_th
    om_end_lo = c_om - r_om
    om_end_hi = c_om + r_om

    # Velocity out-of-box guard.
    if om_end_lo < -w_max_q30 or om_end_hi > w_max_q30:
        return (
            False,
            0,
            -1,
            0,
            -1,
            False,
            th_end_lo,
            th_end_hi,
            om_end_lo,
            om_end_hi,
            th_hull_lo,
            th_hull_hi,
            om_hull_lo,
            om_hull_hi,
        )

    two_w = 2 * w_max_q30
    j_lo = (n_omega * (om_end_lo + w_max_q30)) // two_w
    j_hi = (n_omega * (om_end_hi + w_max_q30) + two_w - 1) // two_w - 1

    # Sign-aware angle wrap-around (Plan §2.4).
    two_pi_lo = 2 * PI_LO_Q30
    two_pi_hi = 2 * PI_HI_Q30
    if th_end_lo >= 0:
        p_lo = (n_theta * (PI_HI_Q30 + th_end_lo)) // two_pi_hi
    else:
        p_lo = (n_theta * (PI_LO_Q30 + th_end_lo)) // two_pi_lo
    if th_end_hi >= 0:
        p_hi = (n_theta * (PI_LO_Q30 + th_end_hi) + two_pi_lo - 1) // two_pi_lo - 1
    else:
        p_hi = (n_theta * (PI_HI_Q30 + th_end_hi) + two_pi_hi - 1) // two_pi_hi - 1

    inter_stay = (
        th_hull_lo >= -q30_c.stay_th_q30
        and th_hull_hi <= q30_c.stay_th_q30
        and om_hull_lo >= -q30_c.stay_om_q30
        and om_hull_hi <= q30_c.stay_om_q30
    )

    return (
        True,
        p_lo,
        p_hi,
        j_lo,
        j_hi,
        inter_stay,
        th_end_lo,
        th_end_hi,
        om_end_lo,
        om_end_hi,
        th_hull_lo,
        th_hull_hi,
        om_hull_lo,
        om_hull_hi,
    )


# ---------------------------------------------------------------------------
# Section 4: Unified Spec Parsing (`plant`+`controller` AND `model`+`network`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedSpec:
    # Plant & grid defaults
    dt: Fraction
    substeps: int
    u_scale: Fraction
    torques_num: tuple[int, ...]
    torques: tuple[Fraction, ...]
    w_max: Fraction
    goal_theta: Fraction
    goal_omega: Fraction
    stay_theta: Fraction
    stay_omega: Fraction
    start_theta: Fraction
    start_omega: Fraction
    delta: Fraction
    q_shift: int
    q_scale: int
    m_trig: int
    rho_theta: Fraction
    rho_omega: Fraction
    sin_table: tuple[int, ...]
    cos_table: tuple[int, ...]
    grid_n_theta: int | None
    grid_n_omega: int | None
    has_plan_plant_block: bool
    q_flow_shift: int | None

    # Controller metadata & payload
    controller_kind: str  # mlp_q411 | hand_energy | full_lut | coarse_lut | decision_tree
    ibp_mode: str | None  # box_ibp | per_m_ibp | exact_enum | None
    tie_break: str
    mirror_paired: bool
    weight_count: int
    controller_bytes: int
    total_bytes_incl_trig: int
    declared_weight_count: int | None

    # MLP-specific (populated when controller_kind == "mlp_q411")
    dims: tuple[int, ...]
    layers_W: tuple[tuple[tuple[int, ...], ...], ...]
    layers_b: tuple[tuple[int, ...], ...]

    # S2 competitor payload (populated for non-MLP kinds)
    controller_payload: dict[str, Any]


def canonical_spec_sha256(spec_dict: dict[str, Any]) -> str:
    """Deterministic SHA-256 digest of a `r9-swing-pendulum-v1` spec dict."""
    raw = json.dumps(spec_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _parse_frac_pair(
    obj: dict[str, Any],
    num_key: str,
    den_key: str,
    *,
    allow_zero: bool = False,
    label: str = "",
) -> Fraction:
    num = obj.get(num_key)
    den = obj.get(den_key)
    if not _is_strict_int(num) or not _is_strict_int(den) or den <= 0:
        raise ValueError(f"{label or num_key} must be ints with den > 0")
    val = Fraction(num, den)
    if allow_zero:
        if val < 0:
            raise ValueError(f"{label or num_key} must be >= 0")
    else:
        if val <= 0:
            raise ValueError(f"{label or num_key} must be > 0")
    return val


def _parse_optional_frac_from_payload(
    payload: dict[str, Any],
    base_name: str,
    q_scale: int,
    *,
    default: Fraction | None = None,
    allow_neg: bool = True,
) -> Fraction:
    """Parse an exact rational scalar from `*_num`/`*_den`, `*_q11`, `*_q`, or int."""
    if f"{base_name}_num" in payload and f"{base_name}_den" in payload:
        n = payload[f"{base_name}_num"]
        d = payload[f"{base_name}_den"]
        if not _is_strict_int(n) or not _is_strict_int(d) or d <= 0:
            raise ValueError(f"payload.{base_name}_num/_den must be ints with den > 0")
        val = Fraction(n, d)
    elif f"{base_name}_q11" in payload:
        v = payload[f"{base_name}_q11"]
        if not _is_strict_int(v):
            raise ValueError(f"payload.{base_name}_q11 must be int")
        val = Fraction(v, q_scale)
    elif f"{base_name}_q" in payload:
        v = payload[f"{base_name}_q"]
        if not _is_strict_int(v):
            raise ValueError(f"payload.{base_name}_q must be int")
        val = Fraction(v, q_scale)
    elif base_name in payload:
        v = payload[base_name]
        if _is_strict_int(v):
            val = Fraction(v)
        elif isinstance(v, list) and len(v) == 2 and _is_strict_int(v[0]) and _is_strict_int(v[1]) and v[1] > 0:
            val = Fraction(v[0], v[1])
        else:
            raise ValueError(f"payload.{base_name} must be int or [num, den]")
    elif default is not None:
        val = default
    else:
        raise ValueError(f"missing required payload parameter {base_name!r}")
    if not allow_neg and val < 0:
        raise ValueError(f"payload.{base_name} must be >= 0")
    return val


def _extract_mlp_layers(
    container: dict[str, Any],
    n_actions: int,
) -> tuple[tuple[int, ...], tuple[tuple[tuple[int, ...], ...], ...], tuple[tuple[int, ...], ...]]:
    """Parse MLP weights from either `layers: [{W, b}]` OR `W1/b1/W2/b2/W3/b3`."""
    raw_layers: list[tuple[Any, Any]] = []
    if "layers" in container:
        layers_list = container["layers"]
        if not isinstance(layers_list, list) or len(layers_list) == 0:
            raise ValueError("MLP layers must be a non-empty list")
        for li, layer in enumerate(layers_list):
            if not isinstance(layer, dict):
                raise ValueError(f"layer {li} must be a dict")
            raw_layers.append((layer.get("W"), layer.get("b")))
    elif "W1" in container and "b1" in container:
        idx = 1
        while f"W{idx}" in container:
            raw_layers.append((container.get(f"W{idx}"), container.get(f"b{idx}")))
            idx += 1
    elif "weights" in container and "biases" in container:
        ws = container["weights"]
        bs = container["biases"]
        if not isinstance(ws, list) or not isinstance(bs, list) or len(ws) != len(bs) or not ws:
            raise ValueError("weights/biases must be non-empty equal-length lists")
        raw_layers = list(zip(ws, bs))
    else:
        raise ValueError("MLP payload missing layers or W1/b1...")

    parsed_W: list[tuple[tuple[int, ...], ...]] = []
    parsed_b: list[tuple[int, ...]] = []
    inferred_dims: list[int] = []

    for li, (W, b) in enumerate(raw_layers):
        if not isinstance(W, list) or len(W) == 0:
            raise ValueError(f"layer {li} W must be a non-empty 2D list")
        n_out = len(W)
        if not isinstance(b, list) or len(b) != n_out or not all(_is_strict_int(v) for v in b):
            raise ValueError(f"layer {li} b must be list[{n_out}] of ints")
        first_row = W[0]
        if not isinstance(first_row, list) or len(first_row) == 0:
            raise ValueError(f"layer {li} W[0] must be non-empty list[int]")
        n_in = len(first_row)
        if li == 0:
            inferred_dims.append(n_in)
        elif n_in != inferred_dims[-1]:
            raise ValueError(f"layer {li} input dim {n_in} != previous output dim {inferred_dims[-1]}")
        inferred_dims.append(n_out)

        rows: list[tuple[int, ...]] = []
        for r, row in enumerate(W):
            if not isinstance(row, list) or len(row) != n_in or not all(_is_strict_int(v) for v in row):
                raise ValueError(f"layer {li} W[{r}] must be list[{n_in}] of ints")
            rows.append(tuple(row))
        parsed_W.append(tuple(rows))
        parsed_b.append(tuple(b))

    if inferred_dims[0] != 3:
        raise ValueError(f"MLP input dim must be 3, got {inferred_dims[0]}")
    if inferred_dims[-1] != n_actions:
        raise ValueError(f"MLP output dim {inferred_dims[-1]} != n_actions {n_actions}")

    if "dims" in container:
        dims_raw = container["dims"]
        if (
            not isinstance(dims_raw, list)
            or not all(_is_strict_int(d) for d in dims_raw)
            or list(dims_raw) != inferred_dims
        ):
            raise ValueError(f"declared dims {dims_raw!r} != inferred dims {inferred_dims!r}")

    return tuple(inferred_dims), tuple(parsed_W), tuple(parsed_b)


_CONTROLLER_KIND_ALIASES: dict[str, str] = {
    "mlp_q411": "mlp_q411",
    "q411_mlp": "mlp_q411",
    "hand_energy": "hand_energy",
    "hand": "hand_energy",
    "full_lut": "full_lut",
    "table": "full_lut",
    "coarse_lut": "coarse_lut",
    "small_table": "coarse_lut",
    "decision_tree": "decision_tree",
    "tree": "decision_tree",
}


def parse_and_validate_spec(
    spec_dict: dict[str, Any],
    *,
    check_trig: bool = True,
) -> tuple[ParsedSpec | None, bool, list[dict[str, Any]]]:
    """Validate unified `r9-swing-pendulum-v1` spec (Plan §2.5, flat `spec.py`, AND legacy formats)."""
    if not isinstance(spec_dict, dict):
        return None, False, [{"code": "SPEC_INVALID", "detail": "spec_dict must be a dict"}]
    if spec_dict.get("schema") != SCHEMA_SPEC:
        return None, False, [
            {
                "code": "SPEC_SCHEMA_INVALID",
                "detail": f"expected schema {SCHEMA_SPEC!r}, got {spec_dict.get('schema')!r}",
            }
        ]

    m_trig, q_shift, sin_arr, cos_arr, trig_err_code, trig_err_detail = _extract_trig_spec(spec_dict)
    if trig_err_code is not None:
        return None, False, [{"code": trig_err_code, "detail": trig_err_detail or "trig table invalid"}]
    assert m_trig is not None and q_shift is not None
    q_scale = 1 << q_shift

    plant = spec_dict.get("plant")
    model = spec_dict.get("model")
    grid = spec_dict.get("grid")
    has_plan_plant = isinstance(plant, dict)
    has_legacy_model = isinstance(model, dict)
    has_flat_spec = (
        not has_plan_plant
        and not has_legacy_model
        and "n_theta" in spec_dict
        and "n_omega" in spec_dict
    )
    if not has_plan_plant and not has_legacy_model and not has_flat_spec:
        return None, False, [{"code": "SPEC_INVALID", "detail": "missing plant, model, or flat n_theta/n_omega spec"}]

    try:
        if has_plan_plant:
            assert isinstance(plant, dict)
            dt = _parse_frac_pair(plant, "h_num", "h_den", label="plant.h")
            substeps = plant.get("substeps", 4)
            if not _is_strict_int(substeps) or substeps < 1:
                raise ValueError("plant.substeps must be a positive int")
            w_max = _parse_frac_pair(plant, "w_max_num", "w_max_den", label="plant.w_max")
            delta = _parse_frac_pair(plant, "delta_num", "delta_den", allow_zero=True, label="plant.delta")
            torques_num_raw = plant.get("torques_num")
            if (
                not isinstance(torques_num_raw, list)
                or len(torques_num_raw) == 0
                or not all(_is_strict_int(t) for t in torques_num_raw)
            ):
                raise ValueError("plant.torques_num must be non-empty list[int]")
            if "torques_den" in plant:
                td = plant["torques_den"]
                if not _is_strict_int(td) or td <= 0:
                    raise ValueError("plant.torques_den must be positive int")
                u_scale = Fraction(1, td)
            else:
                u_scale = _parse_frac_pair(plant, "u_scale_num", "u_scale_den", label="plant.u_scale")
            rho_theta = _parse_frac_pair(
                plant, "rho_theta_num", "rho_theta_den", allow_zero=True, label="plant.rho_theta"
            )
            rho_omega = _parse_frac_pair(
                plant, "rho_omega_num", "rho_omega_den", allow_zero=True, label="plant.rho_omega"
            )
            # Validate pinned pi bounds if specified in plant.
            if "pi_lo_num" in plant or "pi_hi_num" in plant or "pi_den" in plant:
                p_lo = _parse_frac_pair(plant, "pi_lo_num", "pi_den", label="plant.pi_lo")
                p_hi = _parse_frac_pair(plant, "pi_hi_num", "pi_den", label="plant.pi_hi")
                if p_lo != PI_LO or p_hi != PI_HI:
                    raise ValueError(f"plant pi bounds [{p_lo}, {p_hi}] != pinned [{PI_LO}, {PI_HI}]")
            q_flow_shift = plant.get("q_flow_shift", 30)
            if not _is_strict_int(q_flow_shift) or q_flow_shift < 1:
                raise ValueError("plant.q_flow_shift invalid")

            if isinstance(grid, dict):
                gn_th = grid.get("n_theta")
                gn_om = grid.get("n_omega")
                if gn_th is not None and (not _is_strict_int(gn_th) or gn_th <= 0):
                    raise ValueError("grid.n_theta invalid")
                if gn_om is not None and (not _is_strict_int(gn_om) or gn_om <= 0):
                    raise ValueError("grid.n_omega invalid")
                start_r = (
                    _parse_frac_pair(grid, "start_radius_num", "start_radius_den", label="grid.start_radius")
                    if "start_radius_num" in grid
                    else Fraction(1, 20)
                )
                target_r = (
                    _parse_frac_pair(grid, "target_radius_num", "target_radius_den", label="grid.target_radius")
                    if "target_radius_num" in grid
                    else Fraction(3, 20)
                )
                stay_r = (
                    _parse_frac_pair(grid, "stay_radius_num", "stay_radius_den", label="grid.stay_radius")
                    if "stay_radius_num" in grid
                    else Fraction(3, 10)
                )
                start_theta = start_omega = start_r
                goal_theta = goal_omega = target_r
                stay_theta = stay_omega = stay_r
            else:
                gn_th = gn_om = None
                start_theta = start_omega = Fraction(1, 20)
                goal_theta = goal_omega = Fraction(3, 20)
                stay_theta = stay_omega = Fraction(3, 10)
        elif has_flat_spec:
            # Canonical flat `spec.py` (`make_spec`) format with pinned Plan §2.4 plant constants.
            has_plan_plant = True
            gn_th = spec_dict.get("n_theta")
            gn_om = spec_dict.get("n_omega")
            if not _is_strict_int(gn_th) or gn_th <= 0 or not _is_strict_int(gn_om) or gn_om <= 0:
                raise ValueError("flat spec n_theta and n_omega must be positive ints")
            dt = Fraction(1, 5)
            substeps = 4
            w_max = Fraction(5, 2)
            torques_num_raw = [-4, -3, -2, -1, 0, 1, 2, 3, 4]
            u_scale = Fraction(1, 10)
            q_flow_shift = 30
            if "delta_num" in spec_dict or "delta_den" in spec_dict:
                delta = _parse_frac_pair(spec_dict, "delta_num", "delta_den", allow_zero=True, label="delta")
            else:
                delta = Fraction(1, 200)
            if "rho_theta_num" in spec_dict or "rho_theta_den" in spec_dict:
                rho_theta = _parse_frac_pair(
                    spec_dict, "rho_theta_num", "rho_theta_den", allow_zero=True, label="rho_theta"
                )
            else:
                rho_theta = Fraction(1, 2048)
            if "rho_omega_num" in spec_dict or "rho_omega_den" in spec_dict:
                rho_omega = _parse_frac_pair(
                    spec_dict, "rho_omega_num", "rho_omega_den", allow_zero=True, label="rho_omega"
                )
            else:
                rho_omega = Fraction(1, 2048)
            start_theta = start_omega = Fraction(1, 20)
            goal_theta = goal_omega = Fraction(3, 20)
            stay_theta = stay_omega = Fraction(3, 10)
        else:
            assert isinstance(model, dict)
            dt = _parse_frac_pair(model, "dt_num", "dt_den", label="model.dt")
            substeps = model.get("substeps", 4)
            if not _is_strict_int(substeps) or substeps < 1:
                raise ValueError("model.substeps invalid")
            u_scale = _parse_frac_pair(model, "u_scale_num", "u_scale_den", label="model.u_scale")
            w_max = _parse_frac_pair(model, "w_max_num", "w_max_den", label="model.w_max")
            goal_theta = _parse_frac_pair(model, "goal_theta_num", "goal_theta_den", label="model.goal_theta")
            goal_omega = _parse_frac_pair(model, "goal_omega_num", "goal_omega_den", label="model.goal_omega")
            stay_theta = _parse_frac_pair(model, "stay_theta_num", "stay_theta_den", label="model.stay_theta")
            stay_omega = _parse_frac_pair(model, "stay_omega_num", "stay_omega_den", label="model.stay_omega")
            start_theta = _parse_frac_pair(model, "start_theta_num", "start_theta_den", label="model.start_theta")
            start_omega = _parse_frac_pair(model, "start_omega_num", "start_omega_den", label="model.start_omega")
            delta = _parse_frac_pair(model, "delta_num", "delta_den", allow_zero=True, label="model.delta")
            torques_num_raw = model.get("torques_num")
            if (
                not isinstance(torques_num_raw, list)
                or len(torques_num_raw) == 0
                or not all(_is_strict_int(t) for t in torques_num_raw)
            ):
                raise ValueError("model.torques_num must be non-empty list[int]")
            if model.get("q_shift") != q_shift or model.get("m_trig") != m_trig:
                raise ValueError("model.q_shift / m_trig disagrees with trig_table")
            rt_q = model.get("rho_theta_q11")
            rw_q = model.get("rho_omega_q11")
            if not _is_strict_int(rt_q) or rt_q < 0:
                raise ValueError("model.rho_theta_q11 invalid")
            if not _is_strict_int(rw_q) or rw_q < 0:
                raise ValueError("model.rho_omega_q11 invalid")
            rho_theta = Fraction(rt_q, q_scale)
            rho_omega = Fraction(rw_q, q_scale)
            gn_th = gn_om = None
            q_flow_shift = None
    except ValueError as exc:
        return None, False, [{"code": "SPEC_INVALID", "detail": str(exc)}]

    if stay_theta < goal_theta or stay_omega < goal_omega:
        return None, False, [{"code": "SPEC_INVALID", "detail": "stay box must contain goal box"}]
    if stay_theta >= PI_LO:
        return None, False, [{"code": "SPEC_INVALID", "detail": "stay_theta must be < PI_LO"}]
    if stay_omega > w_max:
        return None, False, [{"code": "SPEC_INVALID", "detail": "stay_omega must be <= w_max"}]

    torques_num = tuple(torques_num_raw)
    torques = tuple(Fraction(t) * u_scale for t in torques_num)
    n_actions = len(torques_num)

    # Parse controller (`controller` Plan §2.5 / `spec.py` OR legacy `network`).
    ctrl = spec_dict.get("controller")
    net = spec_dict.get("network")
    if not isinstance(ctrl, dict) and not isinstance(net, dict):
        return None, False, [{"code": "SPEC_INVALID", "detail": "missing controller or network dict"}]

    dims: tuple[int, ...] = ()
    layers_W: tuple[tuple[tuple[int, ...], ...], ...] = ()
    layers_b: tuple[tuple[int, ...], ...] = ()
    ctrl_payload: dict[str, Any] = {}
    ibp_mode: str | None = None
    declared_wc: int | None = None

    try:
        if isinstance(ctrl, dict):
            raw_kind = ctrl.get("kind", "mlp_q411")
            if not isinstance(raw_kind, str) or raw_kind not in _CONTROLLER_KIND_ALIASES:
                raise ValueError(f"unsupported controller.kind {raw_kind!r}")
            kind = _CONTROLLER_KIND_ALIASES[raw_kind]
            c_q = ctrl.get("q_shift", q_shift)
            if c_q != q_shift:
                raise ValueError("controller.q_shift disagrees with trig_table.q_shift")
            tie_break = ctrl.get("tie_break", "smallest_index")
            if tie_break != "smallest_index":
                raise ValueError(f"unsupported tie_break {tie_break!r}")
            mirror_paired = ctrl.get("mirror_paired", ctrl.get("mirror_symmetric", False))
            if not isinstance(mirror_paired, bool):
                raise ValueError("controller.mirror_paired must be bool")
            ibp_raw = ctrl.get("ibp_mode")
            if ibp_raw is not None:
                if ibp_raw not in ("box_ibp", "per_m_ibp", "exact_enum"):
                    raise ValueError(f"unsupported controller.ibp_mode {ibp_raw!r}")
                ibp_mode = ibp_raw
            if "weight_count" in ctrl and ctrl["weight_count"] is not None:
                if not _is_strict_int(ctrl["weight_count"]) or ctrl["weight_count"] < 0:
                    raise ValueError("controller.weight_count invalid")
                declared_wc = ctrl["weight_count"]

            payload = ctrl.get("payload")
            if not isinstance(payload, dict):
                # Allow inline fields directly on `controller` (canonical `spec.py` flat controllers).
                payload = ctrl
            ctrl_payload = payload

            if kind == "mlp_q411":
                dims, layers_W, layers_b = _extract_mlp_layers(payload, n_actions)
                weight_count = sum(len(r) for W in layers_W for r in W) + sum(len(b) for b in layers_b)
                controller_bytes = 2 * weight_count
                total_bytes_incl_trig = controller_bytes + 4 * m_trig
            else:
                weight_count, controller_bytes, total_bytes_incl_trig = _validate_s2_payload(
                    kind, payload, n_actions, q_scale, m_trig
                )
        else:
            assert isinstance(net, dict)
            kind = "mlp_q411"
            if net.get("q_shift") != q_shift:
                raise ValueError("network.q_shift disagrees with trig_table.q_shift")
            tie_break = net.get("tie_break", "smallest_index")
            if tie_break != "smallest_index":
                raise ValueError(f"unsupported tie_break {tie_break!r}")
            mirror_paired = net.get("mirror_paired", net.get("mirror_symmetric", False))
            if not isinstance(mirror_paired, bool):
                raise ValueError("network.mirror_symmetric must be bool")
            ibp_raw = net.get("ibp_mode")
            if ibp_raw is not None:
                if ibp_raw not in ("box_ibp", "per_m_ibp", "exact_enum"):
                    raise ValueError(f"unsupported network.ibp_mode {ibp_raw!r}")
                ibp_mode = ibp_raw
            if "weight_count" in net and net["weight_count"] is not None:
                if not _is_strict_int(net["weight_count"]) or net["weight_count"] < 0:
                    raise ValueError("network.weight_count invalid")
                declared_wc = net["weight_count"]
            dims, layers_W, layers_b = _extract_mlp_layers(net, n_actions)
            weight_count = sum(len(r) for W in layers_W for r in W) + sum(len(b) for b in layers_b)
            controller_bytes = 2 * weight_count
            total_bytes_incl_trig = controller_bytes + 4 * m_trig
    except ValueError as exc:
        return None, False, [{"code": "NETWORK_INVALID", "detail": str(exc)}]

    if spec_dict.get("require_s1_weight_cap") is True and kind == "mlp_q411" and weight_count > S1_MAX_WEIGHTS:
        return None, False, [
            {
                "code": "WEIGHT_LIMIT_EXCEEDED",
                "detail": f"MLP weight_count {weight_count} exceeds S1_MAX_WEIGHTS={S1_MAX_WEIGHTS}",
            }
        ]

    trig_ok = True
    if check_trig:
        trig_ok, trig_violations = verify_trig_table(spec_dict)
        if not trig_ok:
            return None, False, trig_violations
    if (
        not isinstance(sin_arr, list)
        or not isinstance(cos_arr, list)
        or len(sin_arr) != m_trig
        or len(cos_arr) != m_trig
    ):
        return None, False, [{"code": "TRIG_TABLE_INVALID", "detail": "trig_table malformed"}]

    parsed = ParsedSpec(
        dt=dt,
        substeps=substeps,
        u_scale=u_scale,
        torques_num=torques_num,
        torques=torques,
        w_max=w_max,
        goal_theta=goal_theta,
        goal_omega=goal_omega,
        stay_theta=stay_theta,
        stay_omega=stay_omega,
        start_theta=start_theta,
        start_omega=start_omega,
        delta=delta,
        q_shift=q_shift,
        q_scale=q_scale,
        m_trig=m_trig,
        rho_theta=rho_theta,
        rho_omega=rho_omega,
        sin_table=tuple(sin_arr),
        cos_table=tuple(cos_arr),
        grid_n_theta=gn_th,
        grid_n_omega=gn_om,
        has_plan_plant_block=has_plan_plant,
        q_flow_shift=q_flow_shift,
        controller_kind=kind,
        ibp_mode=ibp_mode,
        tie_break=tie_break,
        mirror_paired=mirror_paired,
        weight_count=weight_count,
        controller_bytes=controller_bytes,
        total_bytes_incl_trig=total_bytes_incl_trig,
        declared_weight_count=declared_wc,
        dims=dims,
        layers_W=layers_W,
        layers_b=layers_b,
        controller_payload=ctrl_payload,
    )
    return parsed, trig_ok, []


# ---------------------------------------------------------------------------
# Section 5: Exact Q4.11 MLP Bounders & All 4 S2 Competitor Evaluators
# ---------------------------------------------------------------------------


def infer_q411_logits(spec: ParsedSpec, s_q: int, c_q: int, w_q: int) -> list[int]:
    """Exact integer output logits for discrete sensor input `(s_q, c_q, w_q)`."""
    z: list[int] = [s_q, c_q, w_q]
    q = spec.q_shift
    n_layers = len(spec.layers_W)
    for li in range(n_layers):
        W = spec.layers_W[li]
        b = spec.layers_b[li]
        is_hidden = li < n_layers - 1
        z_next: list[int] = []
        for r in range(len(W)):
            row = W[r]
            acc = b[r] << q
            for idx in range(len(row)):
                acc += row[idx] * z[idx]
            if is_hidden:
                val = acc >> q
                z_next.append(val if val > 0 else 0)
            else:
                z_next.append(acc)
        z = z_next
    return z


def select_action_from_logits(logits: list[int]) -> int:
    """Exact `smallest_index` argmax over integer logits."""
    best_k = 0
    best_v = logits[0]
    for k in range(1, len(logits)):
        v = logits[k]
        if v > best_v:
            best_v = v
            best_k = k
    return best_k


def infer_q411_exact(spec: ParsedSpec, s_q: int, c_q: int, w_q: int) -> int:
    """Exact Q4.11 integer inference returning action index in `0..n_actions-1`."""
    return select_action_from_logits(infer_q411_logits(spec, s_q, c_q, w_q))


class NetworkBounder:
    """Precomputed exact integer MLP bounder supporting all Plan §2.4 & Checker B modes."""

    def __init__(self, spec: ParsedSpec) -> None:
        self.spec = spec
        self.q = spec.q_shift
        self.n_layers = len(spec.layers_W)
        self.n_actions = spec.dims[-1]

        W0 = spec.layers_W[0]
        b0 = spec.layers_b[0]
        h0 = len(W0)
        self.w0_s: tuple[int, ...] = tuple(W0[r][0] for r in range(h0))
        self.w0_c: tuple[int, ...] = tuple(W0[r][1] for r in range(h0))
        self.w0_omega: tuple[int, ...] = tuple(W0[r][2] for r in range(h0))
        q = spec.q_shift
        sin_t = spec.sin_table
        cos_t = spec.cos_table
        base_m: list[tuple[int, ...]] = []
        for m in range(spec.m_trig):
            sm = sin_t[m]
            cm = cos_t[m]
            base_m.append(
                tuple(W0[r][0] * sm + W0[r][1] * cm + (b0[r] << q) for r in range(h0))
            )
        self.base_m: tuple[tuple[int, ...], ...] = tuple(base_m)

        self.shifted_b: tuple[tuple[int, ...], ...] = tuple(
            tuple(v << q for v in spec.layers_b[li]) for li in range(self.n_layers)
        )

        W_out = spec.layers_W[-1]
        b_out = spec.layers_b[-1]
        d_in = len(W_out[0])
        diff_W: list[list[tuple[int, ...] | None]] = [
            [None] * self.n_actions for _ in range(self.n_actions)
        ]
        diff_b: list[list[int]] = [[0] * self.n_actions for _ in range(self.n_actions)]
        for p in range(self.n_actions):
            wp = W_out[p]
            bp = b_out[p]
            for k in range(self.n_actions):
                if p == k:
                    continue
                wk = W_out[k]
                diff_W[p][k] = tuple(wp[i] - wk[i] for i in range(d_in))
                diff_b[p][k] = (bp - b_out[k]) << q
        self.diff_W = diff_W
        self.diff_b = diff_b

    def layer0_base_bounds(self, m_indices: tuple[int, ...]) -> tuple[list[int], list[int]]:
        """Exact min/max of `W0[r][0]*sin[m] + W0[r][1]*cos[m] + (b0[r]<<q)` over `m in m_indices`."""
        first = self.base_m[m_indices[0]]
        b_lo = list(first)
        b_hi = list(first)
        h0 = len(first)
        base_m = self.base_m
        for idx in range(1, len(m_indices)):
            bm = base_m[m_indices[idx]]
            for r in range(h0):
                v = bm[r]
                if v < b_lo[r]:
                    b_lo[r] = v
                elif v > b_hi[r]:
                    b_hi[r] = v
        return b_lo, b_hi

    def sc_box_bounds(self, m_indices: tuple[int, ...]) -> tuple[int, int, int, int]:
        """Exact `[s_lo, s_hi, c_lo, c_hi]` over `m in m_indices` for Plan §2.4 `box_ibp`."""
        sin_t = self.spec.sin_table
        cos_t = self.spec.cos_table
        m0 = m_indices[0]
        s_lo = s_hi = sin_t[m0]
        c_lo = c_hi = cos_t[m0]
        for idx in range(1, len(m_indices)):
            m = m_indices[idx]
            sv = sin_t[m]
            cv = cos_t[m]
            if sv < s_lo:
                s_lo = sv
            elif sv > s_hi:
                s_hi = sv
            if cv < c_lo:
                c_lo = cv
            elif cv > c_hi:
                c_hi = cv
        return (s_lo, s_hi, c_lo, c_hi)

    def _actions_from_penultimate(self, z_lo: list[int], z_hi: list[int]) -> tuple[int, ...]:
        """Exact output interval + difference-logit pruning with `smallest_index` tie-break."""
        W_out = self.spec.layers_W[-1]
        sb_out = self.shifted_b[-1]
        n_act = self.n_actions
        d_in = len(z_lo)

        y_lo = [0] * n_act
        y_hi = [0] * n_act
        for k in range(n_act):
            row = W_out[k]
            lo = sb_out[k]
            hi = lo
            for i in range(d_in):
                w = row[i]
                if w >= 0:
                    lo += w * z_lo[i]
                    hi += w * z_hi[i]
                else:
                    lo += w * z_hi[i]
                    hi += w * z_lo[i]
            y_lo[k] = lo
            y_hi[k] = hi

        best_p = 0
        best_lo = y_lo[0]
        for p in range(1, n_act):
            if y_lo[p] > best_lo:
                best_lo = y_lo[p]
                best_p = p

        candidates: list[int] = []
        for k in range(n_act):
            if k == best_p:
                candidates.append(k)
                continue
            if best_p < k:
                if best_lo >= y_hi[k]:
                    continue
            else:
                if best_lo > y_hi[k]:
                    continue
            candidates.append(k)

        if len(candidates) <= 1:
            return tuple(candidates)

        diff_W = self.diff_W
        diff_b = self.diff_b
        surviving: list[int] = []
        for k in candidates:
            ruled_out = False
            for p in range(n_act):
                if p == k:
                    continue
                drow = diff_W[p][k]
                assert drow is not None
                lb = diff_b[p][k]
                for i in range(d_in):
                    dw = drow[i]
                    if dw >= 0:
                        lb += dw * z_lo[i]
                    else:
                        lb += dw * z_hi[i]
                if (p < k and lb >= 0) or (p > k and lb > 0):
                    ruled_out = True
                    break
            if not ruled_out:
                surviving.append(k)
        return tuple(surviving)

    def _actions_from_hidden_boxes(self, z_lo: list[int], z_hi: list[int]) -> tuple[int, ...]:
        """Propagate exact integer IBP through hidden layers `1..L-2` and output layer `L-1`."""
        q = self.q
        for li in range(1, self.n_layers - 1):
            W = self.spec.layers_W[li]
            sb = self.shifted_b[li]
            n_out = len(W)
            n_in = len(z_lo)
            nz_lo = [0] * n_out
            nz_hi = [0] * n_out
            for r in range(n_out):
                row = W[r]
                acc_lo = sb[r]
                acc_hi = acc_lo
                for i in range(n_in):
                    w = row[i]
                    if w >= 0:
                        acc_lo += w * z_lo[i]
                        acc_hi += w * z_hi[i]
                    else:
                        acc_lo += w * z_hi[i]
                        acc_hi += w * z_lo[i]
                v_lo = acc_lo >> q
                v_hi = acc_hi >> q
                nz_lo[r] = v_lo if v_lo > 0 else 0
                nz_hi[r] = v_hi if v_hi > 0 else 0
            z_lo = nz_lo
            z_hi = nz_hi
        return self._actions_from_penultimate(z_lo, z_hi)

    def actions_box_ibp(
        self,
        s_lo: int,
        s_hi: int,
        c_lo: int,
        c_hi: int,
        w_lo: int,
        w_hi: int,
    ) -> tuple[int, ...]:
        """Canonical Plan §2.4 `box_ibp`: exact integer IBP on 3D box `[s_lo,s_hi]x[c_lo,c_hi]x[w_lo,w_hi]`."""
        if self.n_layers == 1:
            return self._actions_from_penultimate([s_lo, c_lo, w_lo], [s_hi, c_hi, w_hi])

        q = self.q
        sb0 = self.shifted_b[0]
        w0_s = self.w0_s
        w0_c = self.w0_c
        w0_om = self.w0_omega
        h0 = len(w0_om)
        z_lo = [0] * h0
        z_hi = [0] * h0
        for r in range(h0):
            acc_lo = sb0[r]
            acc_hi = acc_lo
            ws = w0_s[r]
            if ws >= 0:
                acc_lo += ws * s_lo
                acc_hi += ws * s_hi
            else:
                acc_lo += ws * s_hi
                acc_hi += ws * s_lo
            wc = w0_c[r]
            if wc >= 0:
                acc_lo += wc * c_lo
                acc_hi += wc * c_hi
            else:
                acc_lo += wc * c_hi
                acc_hi += wc * c_lo
            ww = w0_om[r]
            if ww >= 0:
                acc_lo += ww * w_lo
                acc_hi += ww * w_hi
            else:
                acc_lo += ww * w_hi
                acc_hi += ww * w_lo
            v_lo = acc_lo >> q
            v_hi = acc_hi >> q
            z_lo[r] = v_lo if v_lo > 0 else 0
            z_hi[r] = v_hi if v_hi > 0 else 0

        return self._actions_from_hidden_boxes(z_lo, z_hi)

    def _actions_from_layer0_base(
        self,
        base_lo: list[int] | tuple[int, ...],
        base_hi: list[int] | tuple[int, ...],
        w_lo: int,
        w_hi: int,
    ) -> tuple[int, ...]:
        q = self.q
        w0_om = self.w0_omega
        h0 = len(w0_om)

        if self.n_layers == 1:
            y_lo = [0] * h0
            y_hi = [0] * h0
            for r in range(h0):
                w = w0_om[r]
                if w >= 0:
                    y_lo[r] = base_lo[r] + w * w_lo
                    y_hi[r] = base_hi[r] + w * w_hi
                else:
                    y_lo[r] = base_lo[r] + w * w_hi
                    y_hi[r] = base_hi[r] + w * w_lo
            surviving: list[int] = []
            for k in range(h0):
                ruled_out = False
                for p in range(h0):
                    if p == k:
                        continue
                    lb = y_lo[p] - y_hi[k]
                    if (p < k and lb >= 0) or (p > k and lb > 0):
                        ruled_out = True
                        break
                if not ruled_out:
                    surviving.append(k)
            return tuple(surviving)

        z_lo = [0] * h0
        z_hi = [0] * h0
        for r in range(h0):
            w = w0_om[r]
            if w >= 0:
                acc_lo = base_lo[r] + w * w_lo
                acc_hi = base_hi[r] + w * w_hi
            else:
                acc_lo = base_lo[r] + w * w_hi
                acc_hi = base_hi[r] + w * w_lo
            v_lo = acc_lo >> q
            v_hi = acc_hi >> q
            z_lo[r] = v_lo if v_lo > 0 else 0
            z_hi[r] = v_hi if v_hi > 0 else 0
        return self._actions_from_hidden_boxes(z_lo, z_hi)

    def actions_interval_box(
        self,
        base_lo: list[int],
        base_hi: list[int],
        w_lo: int,
        w_hi: int,
    ) -> tuple[int, ...]:
        """Fast layer-0 exact-`m` base interval + difference-logit bounder."""
        return self._actions_from_layer0_base(base_lo, base_hi, w_lo, w_hi)

    def actions_per_m_interval(
        self,
        m_indices: tuple[int, ...],
        w_lo: int,
        w_hi: int,
    ) -> tuple[int, ...]:
        """Canonical Plan §2.4 `per_m_ibp`: exact union of 1D IBP per trig bin `m`."""
        found: set[int] = set()
        base_m = self.base_m
        for m in m_indices:
            bm = base_m[m]
            found.update(self._actions_from_layer0_base(bm, bm, w_lo, w_hi))
            if len(found) == self.n_actions:
                break
        return tuple(sorted(found))

    def actions_exact_discrete(
        self,
        m_indices: tuple[int, ...],
        w_lo: int,
        w_hi: int,
    ) -> tuple[int, ...]:
        """Canonical Plan §2.4 `exact_enum`: exact union over every `(m, w_q)` in cell."""
        found: set[int] = set()
        q = self.q
        base_m = self.base_m
        w0_om = self.w0_omega
        h0 = len(w0_om)
        n_layers = self.n_layers
        layers_W = self.spec.layers_W
        shifted_b = self.shifted_b
        n_act = self.n_actions

        for m in m_indices:
            bm = base_m[m]
            for w_q in range(w_lo, w_hi + 1):
                if n_layers == 1:
                    logits = [bm[r] + w0_om[r] * w_q for r in range(h0)]
                    found.add(select_action_from_logits(logits))
                else:
                    z = [0] * h0
                    for r in range(h0):
                        v = (bm[r] + w0_om[r] * w_q) >> q
                        z[r] = v if v > 0 else 0
                    for li in range(1, n_layers - 1):
                        W = layers_W[li]
                        sb = shifted_b[li]
                        nz = [0] * len(W)
                        for r in range(len(W)):
                            row = W[r]
                            acc = sb[r]
                            for i in range(len(row)):
                                acc += row[i] * z[i]
                            v = acc >> q
                            nz[r] = v if v > 0 else 0
                        z = nz
                    W_out = layers_W[-1]
                    sb_out = shifted_b[-1]
                    best_k = 0
                    best_y = None
                    for k in range(n_act):
                        row = W_out[k]
                        acc = sb_out[k]
                        for i in range(len(row)):
                            acc += row[i] * z[i]
                        if best_y is None or acc > best_y:
                            best_y = acc
                            best_k = k
                    found.add(best_k)
                if len(found) == n_act:
                    return tuple(range(n_act))
        return tuple(sorted(found))

    def allowed_actions(
        self,
        m_indices: tuple[int, ...],
        base_lo: list[int],
        base_hi: list[int],
        w_lo: int,
        w_hi: int,
        *,
        mode: str = "hybrid",
        exact_enum_threshold: int = 256,
        sc_box: tuple[int, int, int, int] | None = None,
    ) -> tuple[int, ...]:
        """Compute sound allowed actions in cell using chosen exact mode."""
        if mode == "box_ibp":
            if sc_box is None:
                sc_box = self.sc_box_bounds(m_indices)
            return self.actions_box_ibp(sc_box[0], sc_box[1], sc_box[2], sc_box[3], w_lo, w_hi)
        if mode == "interval":
            return self.actions_interval_box(base_lo, base_hi, w_lo, w_hi)
        if mode in ("per_m_ibp", "per_m_interval"):
            return self.actions_per_m_interval(m_indices, w_lo, w_hi)
        if mode in ("exact_enum", "exact"):
            return self.actions_exact_discrete(m_indices, w_lo, w_hi)
        if mode == "hybrid":
            acts = self.actions_interval_box(base_lo, base_hi, w_lo, w_hi)
            if len(acts) <= 1:
                return acts
            acts = self.actions_per_m_interval(m_indices, w_lo, w_hi)
            if len(acts) <= 1:
                return acts
            if len(m_indices) * (w_hi - w_lo + 1) <= exact_enum_threshold:
                return self.actions_exact_discrete(m_indices, w_lo, w_hi)
            return acts
        raise ValueError(f"Unknown action_mode {mode!r}")


# --- S2 Competitor Validation & Exact Action-Set Evaluators (Plan §4) ---


def _decode_lut_flat(
    payload: dict[str, Any],
    expected_len: int,
    n_actions: int,
) -> tuple[int, ...]:
    """Decode a LUT from 2D/1D `actions`/`table`/`lut`, hex nibbles, or base64 bytes."""
    if "actions" in payload or "table" in payload or "lut" in payload:
        raw = (
            payload["actions"]
            if "actions" in payload
            else (payload["table"] if "table" in payload else payload["lut"])
        )
        if isinstance(raw, list) and raw and isinstance(raw[0], list):
            flat = [int(v) for row in raw for v in row]
            if not all(_is_strict_int(v) and 0 <= v < n_actions for row in raw for v in row):
                raise ValueError("LUT 2D entry out of action range")
        elif isinstance(raw, list):
            if not all(_is_strict_int(v) and 0 <= v < n_actions for v in raw):
                raise ValueError("LUT 1D entry out of action range")
            flat = list(raw)
        else:
            raise ValueError("LUT actions/table/lut must be list or 2D list")
        if len(flat) != expected_len:
            raise ValueError(f"LUT length {len(flat)} != expected {expected_len}")
        return tuple(flat)

    if "packed_hex" in payload or "packed_b64" in payload:
        if "packed_hex" in payload:
            b = bytes.fromhex(payload["packed_hex"])
        else:
            b = base64.b64decode(payload["packed_b64"])
        bits = payload.get("bits_per_entry", 4)
        if bits == 4:
            vals: list[int] = []
            for byte in b:
                vals.append(byte & 0x0F)
                if len(vals) < expected_len:
                    vals.append((byte >> 4) & 0x0F)
                if len(vals) >= expected_len:
                    break
            if len(vals) != expected_len or any(v >= n_actions for v in vals):
                raise ValueError("packed 4-bit LUT length or action index invalid")
            return tuple(vals)
        if bits == 8:
            if len(b) != expected_len or any(v >= n_actions for v in b):
                raise ValueError("packed 8-bit LUT length or action index invalid")
            return tuple(b)
        raise ValueError(f"unsupported bits_per_entry {bits!r}")

    raise ValueError("LUT payload missing actions, table, lut, packed_hex, or packed_b64")


_TREE_STR_FEATURE_MAP: dict[str, int] = {
    "m": 0,
    "s_q": 1,
    "sin_q": 1,
    "sin": 1,
    "c_q": 2,
    "cos_q": 2,
    "cos": 2,
    "w_q": 3,
    "omega_q": 3,
    "omega": 3,
}

# Canonical `spec.py` integer feature indices: 0 -> s_q, 1 -> c_q, 2 -> w_q.
_TREE_INT_FEATURE_MAPS: dict[str, dict[int, int]] = {
    "scw": {0: 1, 1: 2, 2: 3},
    "mscw": {0: 0, 1: 1, 2: 2, 3: 3},
    "mw": {0: 0, 1: 3},
}


def _resolve_tree_feature(feat_raw: Any, feature_space: str) -> int:
    if isinstance(feat_raw, bool):
        raise ValueError(f"tree feature cannot be bool: {feat_raw!r}")
    if isinstance(feat_raw, str):
        if feat_raw not in _TREE_STR_FEATURE_MAP:
            raise ValueError(f"invalid tree feature {feat_raw!r}")
        return _TREE_STR_FEATURE_MAP[feat_raw]
    if isinstance(feat_raw, int):
        imap = _TREE_INT_FEATURE_MAPS.get(feature_space)
        if imap is None or feat_raw not in imap:
            raise ValueError(f"invalid tree int feature {feat_raw!r} for feature_space={feature_space!r}")
        return imap[feat_raw]
    raise ValueError(f"invalid tree feature {feat_raw!r}")


def _normalize_decision_tree(
    payload: dict[str, Any],
    n_actions: int,
) -> tuple[tuple[tuple[int, int, int, int], ...], int, int, int, bool]:
    """Normalize decision tree to flat array `(feat, thresh, left, right)`.

    Internal feature codes: `0=m, 1=s_q, 2=c_q, 3=w_q`, leaf `feat == -1`, `thresh == action_idx`.
    Integer feature indices follow canonical `spec.py` `(0=s_q, 1=c_q, 2=w_q)` unless
    `feature_space` explicitly selects `"mscw"` or `"mw"`.
    Returns `(nodes, root_idx, n_leaves, n_internal, uses_trig)`.
    """
    nodes: list[tuple[int, int, int, int]] = []
    uses_trig = False
    n_leaves = 0
    n_internal = 0
    root_idx = 0
    feature_space = payload.get("feature_space", "scw")
    if feature_space not in _TREE_INT_FEATURE_MAPS:
        raise ValueError(f"unsupported decision_tree feature_space {feature_space!r}")

    if "nodes" in payload:
        raw_nodes = payload["nodes"]
        if not isinstance(raw_nodes, list) or not raw_nodes:
            raise ValueError("decision_tree.nodes must be a non-empty list")
        n_tot = len(raw_nodes)
        root_raw = payload.get("root", 0)
        if not _is_strict_int(root_raw) or not (0 <= root_raw < n_tot):
            raise ValueError(f"decision_tree.root {root_raw!r} out of range 0..{n_tot - 1}")
        root_idx = root_raw
        for idx, nd in enumerate(raw_nodes):
            if isinstance(nd, dict):
                if "action" in nd and nd["action"] is not None:
                    act = nd["action"]
                    if not _is_strict_int(act) or not (0 <= act < n_actions):
                        raise ValueError(f"tree leaf {idx} invalid action {act!r}")
                    nodes.append((-1, act, -1, -1))
                    n_leaves += 1
                else:
                    feat = _resolve_tree_feature(nd.get("feature"), feature_space)
                    if feat in (1, 2):
                        uses_trig = True
                    thresh = nd.get("threshold")
                    left = nd.get("left")
                    right = nd.get("right")
                    if (
                        not _is_strict_int(thresh)
                        or not _is_strict_int(left)
                        or not _is_strict_int(right)
                        or not (0 <= left < n_tot)
                        or not (0 <= right < n_tot)
                    ):
                        raise ValueError(f"tree node {idx} invalid threshold/children")
                    nodes.append((feat, thresh, left, right))
                    n_internal += 1
            else:
                raise ValueError(f"tree node {idx} must be a dict")
    elif "root" in payload or "tree" in payload or "action" in payload or "feature" in payload:
        root_obj = payload.get("root", payload.get("tree", payload))

        def _walk(obj: Any) -> int:
            nonlocal uses_trig, n_leaves, n_internal
            if not isinstance(obj, dict):
                raise ValueError("nested tree node must be a dict")
            my_idx = len(nodes)
            nodes.append((-1, 0, -1, -1))
            if "action" in obj and obj["action"] is not None and "feature" not in obj:
                act = obj["action"]
                if not _is_strict_int(act) or not (0 <= act < n_actions):
                    raise ValueError(f"invalid leaf action {act!r}")
                nodes[my_idx] = (-1, act, -1, -1)
                n_leaves += 1
                return my_idx
            feat = _resolve_tree_feature(obj.get("feature"), feature_space)
            if feat in (1, 2):
                uses_trig = True
            thresh = obj.get("threshold")
            if not _is_strict_int(thresh):
                raise ValueError(f"tree threshold must be int, got {thresh!r}")
            left_idx = _walk(obj.get("left"))
            right_idx = _walk(obj.get("right"))
            nodes[my_idx] = (feat, thresh, left_idx, right_idx)
            n_internal += 1
            return my_idx

        root_idx = _walk(root_obj)
    else:
        raise ValueError("decision_tree payload missing nodes/root/tree")

    # Verify acyclicity reachable from root_idx.
    state = [0] * len(nodes)  # 0=unvisited, 1=visiting, 2=done

    def _dfs(u: int) -> None:
        state[u] = 1
        feat, _thr, left, right = nodes[u]
        if feat != -1:
            for ch in (left, right):
                if state[ch] == 1:
                    raise ValueError("decision_tree contains a cycle")
                if state[ch] == 0:
                    _dfs(ch)
        state[u] = 2

    _dfs(root_idx)
    return tuple(nodes), root_idx, n_leaves, n_internal, uses_trig


def _is_int_hand_payload(payload: dict[str, Any]) -> bool:
    """True when `hand`/`hand_energy` uses canonical `spec.py` exact-integer threshold schema."""
    return "catch_thresholds" in payload


def _validate_s2_payload(
    kind: str,
    payload: dict[str, Any],
    n_actions: int,
    q_scale: int,
    m_trig: int,
) -> tuple[int, int, int]:
    """Validate S2 competitor payload and return `(param_count, controller_bytes, total_bytes_incl_trig)`."""
    trig_bytes = 4 * m_trig
    if kind == "hand_energy":
        if _is_int_hand_payload(payload):
            # Canonical `spec.py` exact-integer hand controller (`eval_hand`).
            for req_key in ("c_catch", "w_catch_max", "kp_s", "kd_w", "e_cos_coeff", "e_band"):
                if not _is_strict_int(payload.get(req_key)):
                    raise ValueError(f"hand controller missing exact int {req_key}")
            th = payload.get("catch_thresholds")
            if (
                not isinstance(th, list)
                or len(th) != n_actions - 1
                or not all(_is_strict_int(x) for x in th)
            ):
                raise ValueError(f"hand catch_thresholds must be {n_actions - 1} exact ints")
            if any(th[idx] > th[idx + 1] for idx in range(len(th) - 1)):
                raise ValueError("hand catch_thresholds must be non-decreasing")
            for act_key in (
                "pump_hi_action",
                "pump_lo_action",
                "coast_action",
                "brake_hi_action",
                "brake_lo_action",
            ):
                if act_key in payload:
                    av = payload[act_key]
                    if not _is_strict_int(av) or not (0 <= av < n_actions):
                        raise ValueError(f"hand.{act_key} must be int in 0..{n_actions - 1}")
            step = th[4] if len(th) >= 5 else 0
            uniform = (
                len(th) == 8
                and step > 0
                and th == [(-7 + 2 * k) * step for k in range(8)]
            )
            c_bytes = 21 if uniform else (17 + 4 * len(th))
            p_cnt = 9 if uniform else (6 + len(th))
            return p_cnt, c_bytes, c_bytes + trig_bytes

        # Rational `hand_energy` schema (Plan §4 Competitor 1).
        _parse_optional_frac_from_payload(payload, "c_catch", q_scale, default=Fraction(9, 10))
        _parse_optional_frac_from_payload(payload, "w_catch", q_scale, default=Fraction(1, 2), allow_neg=False)
        _parse_optional_frac_from_payload(payload, "e_catch", q_scale, default=Fraction(10), allow_neg=False)
        _parse_optional_frac_from_payload(payload, "kp", q_scale, default=Fraction(2))
        _parse_optional_frac_from_payload(payload, "kd", q_scale, default=Fraction(8, 5))
        _parse_optional_frac_from_payload(payload, "c_kick", q_scale, default=Fraction(95, 100))
        _parse_optional_frac_from_payload(payload, "w_kick", q_scale, default=Fraction(1, 10), allow_neg=False)
        if "kick_action" in payload:
            ka = payload["kick_action"]
            if not _is_strict_int(ka) or not (0 <= ka < n_actions):
                raise ValueError("hand_energy.kick_action invalid")
        else:
            _parse_optional_frac_from_payload(payload, "u_kick", q_scale, default=Fraction(4, 10))
        _parse_optional_frac_from_payload(payload, "ke", q_scale, default=Fraction(1))
        _parse_optional_frac_from_payload(payload, "e_ref", q_scale, default=Fraction(0))
        pump_mode = payload.get("pump_mode", "sign")
        if pump_mode not in ("sign", "proportional", "linear"):
            raise ValueError(f"unsupported hand_energy.pump_mode {pump_mode!r}")
        return 9, 18, 18 + trig_bytes

    if kind in ("full_lut", "coarse_lut"):
        nt = payload.get("n_theta", payload.get("c_theta"))
        nw = payload.get("n_omega", payload.get("c_omega"))
        if not _is_strict_int(nt) or nt <= 0 or not _is_strict_int(nw) or nw <= 0:
            raise ValueError(f"{kind} requires positive int n_theta/n_omega (or c_theta/c_omega)")
        if "direct_cell_index" in payload and not isinstance(payload["direct_cell_index"], bool):
            raise ValueError(f"{kind}.direct_cell_index must be bool")
        mirror_half = bool(payload.get("mirror_half", False))
        stored_n_theta = nt // 2 if mirror_half and payload.get("mirror_axis", "theta") == "theta" else nt
        stored_n_omega = nw // 2 if mirror_half and payload.get("mirror_axis", "theta") == "omega" else nw
        if mirror_half and (
            (payload.get("mirror_axis", "theta") == "theta" and nt % 2 != 0)
            or (payload.get("mirror_axis", "theta") == "omega" and nw % 2 != 0)
        ):
            raise ValueError(f"{kind} mirror_half requires even axis dimension")
        expected = stored_n_theta * stored_n_omega
        _decode_lut_flat(payload, expected, n_actions)
        bits = payload.get(
            "bits_per_entry",
            8 if ("actions" in payload or "table" in payload or "lut" in payload) else 4,
        )
        c_bytes = (expected * bits + 7) // 8
        # Direct (m, w_q) indexing requires ZERO trig table bytes (Plan §4).
        return expected, c_bytes, c_bytes

    if kind == "decision_tree":
        _nodes, _root, n_leaves, n_internal, uses_trig = _normalize_decision_tree(payload, n_actions)
        params = 4 * n_internal + n_leaves
        c_bytes = 6 * n_internal + n_leaves
        return params, c_bytes, c_bytes + (trig_bytes if uses_trig else 0)

    raise ValueError(f"unknown S2 controller kind {kind!r}")


class S2ControllerEvaluator:
    """Exact integer / exact rational cell action-set evaluator for all 4 S2 competitor kinds."""

    def __init__(self, spec: ParsedSpec) -> None:
        self.spec = spec
        self.kind = spec.controller_kind
        self.n_actions = len(spec.torques)
        p = spec.controller_payload
        q_scale = spec.q_scale
        self._hand_int_mode = False
        self._hand_seg_cache: dict[tuple[int, int, int, int], int] = {}
        self._mask_to_tuple_cache: dict[int, tuple[int, ...]] = {}
        self._lut_ci_cache: dict[tuple[int, int], tuple[int, ...]] = {}
        self._lut_cj_cache: dict[tuple[int, int], tuple[int, int]] = {}
        self.tree_root = 0

        if self.kind == "hand_energy":
            if _is_int_hand_payload(p):
                self._hand_int_mode = True
                self._hi_c_catch = int(p["c_catch"])
                self._hi_w_catch_max = int(p["w_catch_max"])
                self._hi_kp_s = int(p["kp_s"])
                self._hi_kd_w = int(p["kd_w"])
                self._hi_catch_th = tuple(int(x) for x in p["catch_thresholds"])
                self._hi_e_cos_coeff = int(p["e_cos_coeff"])
                self._hi_e_band = int(p["e_band"])
                self._hi_pump_hi = int(p.get("pump_hi_action", self.n_actions - 1))
                self._hi_pump_lo = int(p.get("pump_lo_action", 0))
                self._hi_coast = int(p.get("coast_action", self.n_actions // 2))
                self._hi_brake_hi = int(p.get("brake_hi_action", self.n_actions - 1))
                self._hi_brake_lo = int(p.get("brake_lo_action", 0))
            else:
                self.c_catch = _parse_optional_frac_from_payload(p, "c_catch", q_scale, default=Fraction(9, 10))
                self.w_catch = _parse_optional_frac_from_payload(
                    p, "w_catch", q_scale, default=Fraction(1, 2), allow_neg=False
                )
                self.e_catch = _parse_optional_frac_from_payload(
                    p, "e_catch", q_scale, default=Fraction(10), allow_neg=False
                )
                self.kp = _parse_optional_frac_from_payload(p, "kp", q_scale, default=Fraction(2))
                self.kd = _parse_optional_frac_from_payload(p, "kd", q_scale, default=Fraction(8, 5))
                self.c_kick = _parse_optional_frac_from_payload(p, "c_kick", q_scale, default=Fraction(95, 100))
                self.w_kick = _parse_optional_frac_from_payload(
                    p, "w_kick", q_scale, default=Fraction(1, 10), allow_neg=False
                )
                self.kick_action: int | None = p.get("kick_action")
                self.u_kick = (
                    spec.torques[self.kick_action]
                    if self.kick_action is not None
                    else _parse_optional_frac_from_payload(p, "u_kick", q_scale, default=Fraction(4, 10))
                )
                self.ke = _parse_optional_frac_from_payload(p, "ke", q_scale, default=Fraction(1))
                self.e_ref = _parse_optional_frac_from_payload(p, "e_ref", q_scale, default=Fraction(0))
                self.pump_mode = p.get("pump_mode", "sign")
                self._torques = spec.torques
                # Precompute exact pure-integer constants for fast zero-Fraction inner loop.
                self._wn = spec.w_max.numerator
                self._wd = spec.w_max.denominator
                self._e_den = 2 * self._wd * self._wd * q_scale * q_scale
                self._e_c_coeff = 2 * self._wd * self._wd * q_scale
                self._kick_idx = (
                    self.kick_action
                    if self.kick_action is not None
                    else self._nearest_torque_index_frac(self.u_kick)
                )
                self._torques_sorted = all(
                    self._torques[i] <= self._torques[i + 1] for i in range(self.n_actions - 1)
                )
                self._torque_mids: tuple[tuple[int, int], ...] = tuple(
                    ((self._torques[i] + self._torques[i + 1]) / 2).as_integer_ratio()
                    for i in range(self.n_actions - 1)
                )
                # Precompute exact linear denominators for PD and pumping modes.
                self._pd_s_num, self._pd_s_den = (-self.kp / q_scale).as_integer_ratio()
                self._pd_w_num, self._pd_w_den = (-self.kd * spec.w_max / q_scale).as_integer_ratio()
                self._pd_den = self._pd_s_den * self._pd_w_den
                self._pd_s_scale = self._pd_s_num * self._pd_w_den
                self._pd_w_scale = self._pd_w_num * self._pd_s_den
                self._ke_n, self._ke_d = self.ke.as_integer_ratio()
                self._eref_n, self._eref_d = self.e_ref.as_integer_ratio()
                self._pump_den_sign = self._ke_d * self._e_den * self._eref_d
                self._pump_den_prop = self._pump_den_sign * self._wd * q_scale
        elif self.kind in ("full_lut", "coarse_lut"):
            self.lut_nt = int(p.get("n_theta", p.get("c_theta")))
            self.lut_nw = int(p.get("n_omega", p.get("c_omega")))
            self.oracle_mode = (
                bool(p.get("direct_cell_index", False))
                or bool(p.get("oracle", False))
                or (p.get("sensor_rounded") is False)
            )
            self.mirror_half = bool(p.get("mirror_half", False))
            self.mirror_axis = str(p.get("mirror_axis", "theta"))
            self.stored_nt = self.lut_nt // 2 if (self.mirror_half and self.mirror_axis == "theta") else self.lut_nt
            self.stored_nw = self.lut_nw // 2 if (self.mirror_half and self.mirror_axis == "omega") else self.lut_nw
            self.lut_flat = _decode_lut_flat(p, self.stored_nt * self.stored_nw, self.n_actions)
        elif self.kind == "decision_tree":
            nodes, root_idx, _nl, _ni, _ut = _normalize_decision_tree(p, self.n_actions)
            self.tree_nodes = nodes
            self.tree_root = root_idx
        else:
            raise ValueError(f"S2ControllerEvaluator does not handle kind={self.kind!r}")

    def _mask_to_tuple(self, mask: int) -> tuple[int, ...]:
        cached = self._mask_to_tuple_cache.get(mask)
        if cached is not None:
            return cached
        res = tuple(k for k in range(self.n_actions) if (mask >> k) & 1)
        self._mask_to_tuple_cache[mask] = res
        return res

    def _nearest_torque_index_frac(self, u_des: Fraction) -> int:
        best_k = 0
        best_d = abs(self._torques[0] - u_des)
        for k in range(1, self.n_actions):
            d = abs(self._torques[k] - u_des)
            if d < best_d:
                best_d = d
                best_k = k
        return best_k

    def _nearest_torque_index_rat(self, u_num: int, u_den: int) -> int:
        """Smallest action index minimizing |torques[k] - u_num/u_den| (pure int, u_den > 0)."""
        if self._torques_sorted:
            # Strict <= gives exact smallest_index on midpoint ties.
            for k, (m_n, m_d) in enumerate(self._torque_mids):
                if u_num * m_d <= m_n * u_den:
                    return k
            return self.n_actions - 1
        return self._nearest_torque_index_frac(Fraction(u_num, u_den))

    def _eval_hand_int_range_mask(self, s_q: int, c_q: int, w_lo: int, w_hi: int) -> int:
        """Exact integer `spec.py` hand rule bitmask across `w_q in [w_lo, w_hi]`."""
        key = (s_q, c_q, w_lo, w_hi)
        cached = self._hand_seg_cache.get(key)
        if cached is not None:
            return cached
        c_catch = self._hi_c_catch
        w_catch_max = self._hi_w_catch_max
        kp_s = self._hi_kp_s
        kd_w = self._hi_kd_w
        catch_th = self._hi_catch_th
        e_base = self._hi_e_cos_coeff * (c_q - self.spec.q_scale)
        e_band = self._hi_e_band
        neg_e_band = -e_band
        pump_hi = self._hi_pump_hi
        pump_lo = self._hi_pump_lo
        coast = self._hi_coast
        brake_hi = self._hi_brake_hi
        brake_lo = self._hi_brake_lo
        n_act_m1 = self.n_actions - 1
        full_mask = (1 << self.n_actions) - 1
        in_c_catch = c_q >= c_catch
        neg_kp_s = -kp_s * s_q

        mask = 0
        for w_q in range(w_lo, w_hi + 1):
            if in_c_catch and -w_catch_max <= w_q <= w_catch_max:
                score = neg_kp_s - kd_w * w_q
                act = n_act_m1
                for k, th in enumerate(catch_th):
                    if score <= th:
                        act = k
                        break
            else:
                e_val = w_q * w_q + e_base
                if e_val < neg_e_band:
                    act = pump_hi if (w_q > 0 or (w_q == 0 and s_q >= 0)) else pump_lo
                elif e_val > e_band:
                    if w_q > 0:
                        act = brake_lo
                    elif w_q < 0:
                        act = brake_hi
                    else:
                        act = coast
                else:
                    act = coast
            mask |= 1 << act
            if mask == full_mask:
                break
        self._hand_seg_cache[key] = mask
        return mask

    def _eval_hand_energy_point(self, m: int, w_q: int) -> int:
        q_s = self.spec.q_scale
        s_q = self.spec.sin_table[m]
        c_q = self.spec.cos_table[m]
        wn = self._wn
        wd = self._wd
        abs_wq = -w_q if w_q < 0 else w_q

        # energy = e_num / e_den exact.
        w_term = wn * w_q
        e_num = w_term * w_term + self._e_c_coeff * (c_q - q_s)
        abs_e_num = -e_num if e_num < 0 else e_num

        if (
            c_q * self.c_catch.denominator >= self.c_catch.numerator * q_s
            and abs_wq * wn * self.w_catch.denominator <= self.w_catch.numerator * wd * q_s
            and abs_e_num * self.e_catch.denominator <= self.e_catch.numerator * self._e_den
        ):
            u_num = self._pd_s_scale * s_q + self._pd_w_scale * w_q
            return self._nearest_torque_index_rat(u_num, self._pd_den)

        if (
            c_q * self.c_kick.denominator <= -self.c_kick.numerator * q_s
            and abs_wq * wn * self.w_kick.denominator <= self.w_kick.numerator * wd * q_s
        ):
            return self._kick_idx

        # Energy pumping with pinned sign(0) = 0 (Plan §4).
        de_num = e_num * self._eref_d - self._eref_n * self._e_den
        if self.pump_mode == "sign":
            sgn = 1 if w_q > 0 else (-1 if w_q < 0 else 0)
            return self._nearest_torque_index_rat(-self._ke_n * de_num * sgn, self._pump_den_sign)
        return self._nearest_torque_index_rat(-self._ke_n * de_num * wn * w_q, self._pump_den_prop)

    def _lut_lookup(self, ci: int, cj: int) -> int:
        if not self.mirror_half:
            return self.lut_flat[ci * self.lut_nw + cj]
        if self.mirror_axis == "theta":
            if ci < self.stored_nt:
                return self.lut_flat[ci * self.lut_nw + cj]
            mi = self.lut_nt - 1 - ci
            mj = self.lut_nw - 1 - cj
            return (self.n_actions - 1) - self.lut_flat[mi * self.lut_nw + mj]
        if cj < self.stored_nw:
            return self.lut_flat[ci * self.stored_nw + cj]
        mi = self.lut_nt - 1 - ci
        mj = self.lut_nw - 1 - cj
        return (self.n_actions - 1) - self.lut_flat[mi * self.stored_nw + mj]

    def _lut_ci_list(self, i: int, n_theta: int) -> tuple[int, ...]:
        key = (n_theta, i)
        cached = self._lut_ci_cache.get(key)
        if cached is not None:
            return cached
        ds = self.spec.rho_theta / (2 * PI_LO)
        u_t_lo = self.lut_nt * (Fraction(i, n_theta) - ds)
        u_t_hi = self.lut_nt * (Fraction(i + 1, n_theta) + ds)
        ti_start = _frac_floor(u_t_lo)
        ti_end = _frac_floor(u_t_hi)
        if ti_end - ti_start + 1 >= self.lut_nt:
            res = tuple(range(self.lut_nt))
        else:
            res = tuple(sorted({ti % self.lut_nt for ti in range(ti_start, ti_end + 1)}))
        self._lut_ci_cache[key] = res
        return res

    def _lut_cj_range(self, j: int, n_omega: int) -> tuple[int, int]:
        key = (n_omega, j)
        cached = self._lut_cj_cache.get(key)
        if cached is not None:
            return cached
        v_lo = max(Fraction(-1), Fraction(2 * j - n_omega, n_omega) - self.spec.rho_omega)
        v_hi = min(Fraction(1), Fraction(2 * (j + 1) - n_omega, n_omega) + self.spec.rho_omega)
        u_w_lo = (v_lo + 1) * Fraction(self.lut_nw, 2)
        u_w_hi = (v_hi + 1) * Fraction(self.lut_nw, 2)
        cj_lo = max(0, _frac_ceil(u_w_lo) - 1)
        cj_hi = min(self.lut_nw - 1, _frac_floor(u_w_hi))
        if cj_lo > cj_hi:
            cj_lo = max(0, min(self.lut_nw - 1, _frac_floor(u_w_lo)))
            cj_hi = max(0, min(self.lut_nw - 1, _frac_floor(u_w_hi)))
        res = (cj_lo, cj_hi)
        self._lut_cj_cache[key] = res
        return res

    def _tree_actions_for_m(self, m: int, w_lo: int, w_hi: int) -> set[int]:
        """Exact leaf union for fixed `(m, s_q, c_q)` and integer range `w_q in [w_lo, w_hi]`."""
        s_q = self.spec.sin_table[m]
        c_q = self.spec.cos_table[m]
        fixed = (m, s_q, c_q)
        nodes = self.tree_nodes
        found: set[int] = set()
        stack: list[tuple[int, int, int]] = [(self.tree_root, w_lo, w_hi)]
        while stack:
            idx, lo, hi = stack.pop()
            feat, thr, left, right = nodes[idx]
            if feat == -1:
                found.add(thr)
                continue
            if feat < 3:
                if fixed[feat] <= thr:
                    stack.append((left, lo, hi))
                else:
                    stack.append((right, lo, hi))
            else:
                if hi <= thr:
                    stack.append((left, lo, hi))
                elif lo > thr:
                    stack.append((right, lo, hi))
                else:
                    stack.append((left, lo, thr))
                    stack.append((right, thr + 1, hi))
        return found

    def allowed_actions_for_cell(
        self,
        i: int,
        j: int,
        n_theta: int,
        n_omega: int,
        m_indices: tuple[int, ...],
        w_lo: int,
        w_hi: int,
    ) -> tuple[int, ...]:
        if self.kind == "hand_energy":
            if self._hand_int_mode:
                sin_t = self.spec.sin_table
                cos_t = self.spec.cos_table
                mask = 0
                full_mask = (1 << self.n_actions) - 1
                for m in m_indices:
                    mask |= self._eval_hand_int_range_mask(sin_t[m], cos_t[m], w_lo, w_hi)
                    if mask == full_mask:
                        break
                return self._mask_to_tuple(mask)
            found: set[int] = set()
            for m in m_indices:
                for w_q in range(w_lo, w_hi + 1):
                    found.add(self._eval_hand_energy_point(m, w_q))
                    if len(found) == self.n_actions:
                        return tuple(range(self.n_actions))
            return tuple(sorted(found))

        if self.kind in ("full_lut", "coarse_lut"):
            if self.oracle_mode and self.lut_nt == n_theta and self.lut_nw == n_omega:
                return (self._lut_lookup(i, j),)
            ci_list = self._lut_ci_list(i, n_theta)
            cj_lo, cj_hi = self._lut_cj_range(j, n_omega)
            mask_lut = 0
            full_mask = (1 << self.n_actions) - 1
            for ci in ci_list:
                for cj in range(cj_lo, cj_hi + 1):
                    mask_lut |= 1 << self._lut_lookup(ci, cj)
                    if mask_lut == full_mask:
                        return self._mask_to_tuple(mask_lut)
            return self._mask_to_tuple(mask_lut)

        if self.kind == "decision_tree":
            found_t: set[int] = set()
            for m in m_indices:
                found_t.update(self._tree_actions_for_m(m, w_lo, w_hi))
                if len(found_t) == self.n_actions:
                    return tuple(range(self.n_actions))
            return tuple(sorted(found_t))

        raise ValueError(f"Unsupported kind {self.kind!r}")


# ---------------------------------------------------------------------------
# Section 6: Exact Grid Geometry, Unclamped Sensor Ranges & Packed Digests
# ---------------------------------------------------------------------------


def cell_theta_alpha(i: int, n_theta: int) -> tuple[Fraction, Fraction]:
    return (Fraction(-1) + Fraction(2 * i, n_theta), Fraction(-1) + Fraction(2 * (i + 1), n_theta))


def cell_theta_box_d(i: int, n_theta: int) -> tuple[int, int]:
    a_lo, a_hi = cell_theta_alpha(i, n_theta)
    th_lo = a_lo * (PI_HI if a_lo < 0 else PI_LO)
    th_hi = a_hi * (PI_HI if a_hi > 0 else PI_LO)
    return (_frac_floor_d(th_lo), _frac_ceil_d(th_hi))


def cell_omega_box_frac(j: int, n_omega: int, w_max: Fraction) -> tuple[Fraction, Fraction]:
    step = (2 * w_max) / n_omega
    return (-w_max + step * j, -w_max + step * (j + 1))


def cell_omega_box_d(j: int, n_omega: int, w_max: Fraction) -> tuple[int, int]:
    lo_f, hi_f = cell_omega_box_frac(j, n_omega, w_max)
    return (_frac_floor_d(lo_f), _frac_ceil_d(hi_f))


def trig_bins_for_theta_cell(spec: ParsedSpec, i: int, n_theta: int) -> tuple[int, ...]:
    """Exact Plan §2.4 reachable trig-table indices `M_cell(i)`."""
    m_trig = spec.m_trig
    pad = spec.rho_theta / (2 * PI_LO)
    m_lo = _frac_floor(m_trig * (Fraction(i, n_theta) - pad))
    m_hi = _frac_floor(m_trig * (Fraction(i + 1, n_theta) + pad))
    if m_hi - m_lo + 1 >= m_trig:
        return tuple(range(m_trig))
    return tuple(sorted({m % m_trig for m in range(m_lo, m_hi + 1)}))


def omega_q_range_for_cell(spec: ParsedSpec, j: int, n_omega: int) -> tuple[int, int]:
    """Exact UNCLAMPED quantized velocity range `[w_q_min(j), w_q_max(j)]` (Locked Plan §2.4).

    Unclamped: at `|omega| = W` with `rho_omega = 1/2048` and `q_shift = 11`,
    reaches `[-2049, +2049]`, closing the boundary-clamping exploit.
    """
    q_s = spec.q_scale
    norm_lo = Fraction(-1) + Fraction(2 * j, n_omega)
    norm_hi = Fraction(-1) + Fraction(2 * (j + 1), n_omega)
    w_lo = _frac_floor(q_s * (norm_lo - spec.rho_omega))
    w_hi = _frac_ceil(q_s * (norm_hi + spec.rho_omega))
    return (w_lo, w_hi)


def map_endpoint_box_to_cells(
    end_th_lo_d: int,
    end_th_hi_d: int,
    end_om_lo_d: int,
    end_om_hi_d: int,
    n_theta: int,
    n_omega: int,
    w_max: Fraction,
) -> tuple[bool, int, int, int, int]:
    """Map 40-bit dyadic endpoint box to `(in_bounds, i_lo, i_hi, j_lo, j_hi)`."""
    w_n = w_max.numerator
    w_d = w_max.denominator
    sc = DYADIC_SCALE

    if end_om_lo_d * w_d < -w_n * sc or end_om_hi_d * w_d > w_n * sc:
        return (False, 0, -1, 0, -1)

    om_den = 2 * w_n * sc
    j_lo = ((end_om_lo_d * w_d + w_n * sc) * n_omega) // om_den
    j_hi = ((end_om_hi_d * w_d + w_n * sc) * n_omega) // om_den
    if j_lo < 0:
        j_lo = 0
    elif j_lo >= n_omega:
        j_lo = n_omega - 1
    if j_hi < 0:
        j_hi = 0
    elif j_hi >= n_omega:
        j_hi = n_omega - 1

    pi_den_lo = PI_HI_NUM if end_th_lo_d >= 0 else PI_LO_NUM
    pi_den_hi = PI_LO_NUM if end_th_hi_d >= 0 else PI_HI_NUM
    i_lo = (end_th_lo_d * n_theta * PI_DEN + pi_den_lo * n_theta * sc) // (2 * pi_den_lo * sc)
    i_hi = (end_th_hi_d * n_theta * PI_DEN + pi_den_hi * n_theta * sc) // (2 * pi_den_hi * sc)
    return (True, i_lo, i_hi, j_lo, j_hi)


def expand_wrapped_i_indices(i_lo: int, i_hi: int, n_theta: int) -> tuple[int, ...]:
    if i_hi < i_lo:
        return ()
    if i_hi - i_lo + 1 >= n_theta:
        return tuple(range(n_theta))
    return tuple(sorted({k % n_theta for k in range(i_lo, i_hi + 1)}))


def tube_in_stay_box(
    tube_th_lo_d: int,
    tube_th_hi_d: int,
    tube_om_lo_d: int,
    tube_om_hi_d: int,
    stay_theta: Fraction,
    stay_omega: Fraction,
) -> bool:
    st_n, st_d = stay_theta.numerator, stay_theta.denominator
    sw_n, sw_d = stay_omega.numerator, stay_omega.denominator
    sc = DYADIC_SCALE
    return (
        tube_th_lo_d * st_d >= -st_n * sc
        and tube_th_hi_d * st_d <= st_n * sc
        and tube_om_lo_d * sw_d >= -sw_n * sc
        and tube_om_hi_d * sw_d <= sw_n * sc
    )


def classify_grid_regions(
    spec: ParsedSpec,
    n_theta: int,
    n_omega: int,
) -> dict[str, set[tuple[int, int]]]:
    """Compute exact Locked Plan §2.4 regions (`StartCells`, `TargetCells`, `TargetHitCells`, `StayOuterCells`)."""
    th_goal_in = [False] * n_theta
    th_goal_out = [False] * n_theta
    th_stay_in = [False] * n_theta
    th_start_out = [False] * n_theta

    for i in range(n_theta):
        a_lo, a_hi = cell_theta_alpha(i, n_theta)
        max_abs_a = max(abs(a_lo), abs(a_hi))
        if max_abs_a * PI_HI <= spec.goal_theta:
            th_goal_in[i] = True
        if max_abs_a * PI_HI <= spec.stay_theta:
            th_stay_in[i] = True
        if a_hi * PI_LO >= -spec.goal_theta and a_lo * PI_LO <= spec.goal_theta:
            th_goal_out[i] = True
        if (
            Fraction(2 * i, n_theta) * PI_LO <= spec.start_theta
            or Fraction(2 * (n_theta - 1 - i), n_theta) * PI_LO <= spec.start_theta
        ):
            th_start_out[i] = True

    om_goal_in = [False] * n_omega
    om_goal_out = [False] * n_omega
    om_stay_in = [False] * n_omega
    om_start_out = [False] * n_omega

    for j in range(n_omega):
        o_lo, o_hi = cell_omega_box_frac(j, n_omega, spec.w_max)
        if o_lo >= -spec.goal_omega and o_hi <= spec.goal_omega:
            om_goal_in[j] = True
        if o_lo >= -spec.stay_omega and o_hi <= spec.stay_omega:
            om_stay_in[j] = True
        if o_hi >= -spec.goal_omega and o_lo <= spec.goal_omega:
            om_goal_out[j] = True
        if o_hi >= -spec.start_omega and o_lo <= spec.start_omega:
            om_start_out[j] = True

    goal_inner: set[tuple[int, int]] = set()
    goal_outer: set[tuple[int, int]] = set()
    stay_inner: set[tuple[int, int]] = set()
    start_outer: set[tuple[int, int]] = set()

    for i in range(n_theta):
        for j in range(n_omega):
            if th_goal_in[i] and om_goal_in[j]:
                goal_inner.add((i, j))
            if th_goal_out[i] and om_goal_out[j]:
                goal_outer.add((i, j))
            if th_stay_in[i] and om_stay_in[j]:
                stay_inner.add((i, j))
            if th_start_out[i] and om_start_out[j]:
                start_outer.add((i, j))

    return {
        "goal_inner": goal_inner,
        "goal_outer": goal_outer,
        "stay_inner": stay_inner,
        "start_outer": start_outer,
    }


def pack_cell_mask_bytes(
    steps_flat: list[int | None],
    in_stay_flat: list[bool],
) -> bytes:
    """Pack Plan §2.5 `cell_mask_sha256` byte layout: `<BBH` per cell in row-major `(i, j)`."""
    n = len(steps_flat)
    buf = bytearray(4 * n)
    pack_into = struct.pack_into
    for idx in range(n):
        r = steps_flat[idx]
        if r is None:
            g = 0
            r16 = 65535
        else:
            g = 1
            r16 = r if r < 65535 else 65534
        s = 1 if in_stay_flat[idx] else 0
        pack_into("<BBH", buf, 4 * idx, g, s, r16)
    return bytes(buf)


def pack_allowed_mask_bytes(allowed_flat: list[tuple[int, ...]]) -> bytes:
    """Pack Plan §2.5 `allowed_mask_sha256` byte layout: `<H` 9-bit mask per cell in row-major `(i, j)`."""
    n = len(allowed_flat)
    buf = bytearray(2 * n)
    pack_into = struct.pack_into
    for idx in range(n):
        mask = 0
        for k in allowed_flat[idx]:
            mask |= 1 << k
        pack_into("<H", buf, 2 * idx, mask)
    return bytes(buf)


def _resolve_flow_mode(spec: ParsedSpec, flow_mode: str) -> str:
    if flow_mode == "auto":
        if spec.has_plan_plant_block and spec.q_flow_shift == 30 and can_use_plan_q30(spec):
            return "plan_q30"
        return "picard_tm40"
    if flow_mode not in ("plan_q30", "picard_tm40"):
        raise ValueError(f"Unknown flow_mode {flow_mode!r}; expected 'auto', 'plan_q30', or 'picard_tm40'")
    return flow_mode


def _resolve_action_mode(spec: ParsedSpec, action_mode: str | None, resolved_flow_mode: str) -> str:
    if action_mode is not None:
        return action_mode
    if spec.ibp_mode is not None:
        return spec.ibp_mode
    if resolved_flow_mode == "plan_q30":
        return "box_ibp"
    return "hybrid"


# ---------------------------------------------------------------------------
# Section 7: Full Grid Checker (`check_grid`) & Plan §2.5 `evaluate_controller`
# ---------------------------------------------------------------------------


def check_grid(
    spec_dict: dict[str, Any],
    n_theta: int | None = None,
    n_omega: int | None = None,
    *,
    flow_mode: str = "auto",
    action_mode: str | None = None,
    n_substeps: int | None = None,
    exact_enum_threshold: int = 256,
    include_transitions: bool = True,
    include_packed_masks: bool = False,
) -> dict[str, Any]:
    """Run independent Checker B over an `(n_theta, n_omega)` pendulum state grid."""
    t0 = time.perf_counter()

    spec, trig_ok, spec_violations = parse_and_validate_spec(spec_dict, check_trig=True)
    spec_digest = canonical_spec_sha256(spec_dict) if isinstance(spec_dict, dict) else ""

    if n_theta is None and spec is not None:
        n_theta = spec.grid_n_theta
    if n_omega is None and spec is not None:
        n_omega = spec.grid_n_omega
    if n_theta is None and isinstance(spec_dict, dict) and isinstance(spec_dict.get("grid"), dict):
        n_theta = spec_dict["grid"].get("n_theta")
    if n_omega is None and isinstance(spec_dict, dict) and isinstance(spec_dict.get("grid"), dict):
        n_omega = spec_dict["grid"].get("n_omega")
    if n_theta is None and isinstance(spec_dict, dict):
        n_theta = spec_dict.get("n_theta")
    if n_omega is None and isinstance(spec_dict, dict):
        n_omega = spec_dict.get("n_omega")

    if not _is_strict_int(n_theta) or n_theta <= 0 or not _is_strict_int(n_omega) or n_omega <= 0:
        raise ValueError("n_theta and n_omega must be positive ints (or provided in spec['grid'])")

    total_cells = n_theta * n_omega

    if spec is None or not trig_ok:
        empty_report = {
            "checker_id": "checker_b",
            "trig_table_ok": False,
            "good_cells": 0,
            "total_cells": total_cells,
            "good_fraction_num": 0,
            "good_fraction_den": total_cells,
            "start_box_all_good": False,
            "start_box_good_cells": 0,
            "start_box_total_cells": 0,
            "max_rank_overall": 0,
            "max_rank_start_box": 0,
            "stay_inv_cells": 0,
            "stay_covers_target_hit": False,
            "tube_from_start_cells": 0,
            "cell_mask_sha256": "",
            "allowed_mask_sha256": "",
        }
        return {
            "schema": SCHEMA_GRID_RESULT,
            "checker": "exact_check_b",
            "ok": False,
            "trig_table_ok": False,
            "violations": spec_violations,
            "violation_codes": sorted({v["code"] for v in spec_violations}),
            "spec_sha256": spec_digest,
            "n_theta": n_theta,
            "n_omega": n_omega,
            "total_cells": total_cells,
            "flow_mode": flow_mode,
            "action_mode": action_mode or "",
            "n_substeps": n_substeps,
            "controller_kind": "",
            "weight_count": 0,
            "weight_count_ok": False,
            "controller_bytes": 0,
            "total_bytes_incl_trig": 0,
            "good": [[False] * n_omega for _ in range(n_theta)],
            "steps": [[None] * n_omega for _ in range(n_theta)],
            "stay": [[False] * n_omega for _ in range(n_theta)],
            "allowed_actions": [[() for _ in range(n_omega)] for _ in range(n_theta)],
            "start_cells": [],
            "goal_inner_cells": [],
            "goal_outer_cells": [],
            "start_box_all_good": False,
            "good_count": 0,
            "good_fraction": 0.0,
            "good_fraction_exact": f"0/{total_cells}",
            "max_steps": None,
            "max_start_steps": None,
            "stay_count": 0,
            "stay_invariant_covers_goal": False,
            "stay_covers_target_hit": False,
            "tube_from_start_cells": 0,
            "reachable_from_start_count": 0,
            "reachable_from_start_in_bounds": False,
            "reachable_from_start_all_good": False,
            "reachable_from_start_all_good_or_stay": False,
            "reachable_to_goal_count": 0,
            "reachable_to_goal_all_good": False,
            "cell_mask_sha256": "",
            "allowed_mask_sha256": "",
            "cell_digest_sha256": "",
            "verdict_report": empty_report,
            "stats": {"elapsed_s": time.perf_counter() - t0},
        }

    resolved_flow = _resolve_flow_mode(spec, flow_mode)
    resolved_action = _resolve_action_mode(spec, action_mode, resolved_flow)

    q30_c: PlanQ30Constants | None = None
    ode_c: OdeStepConstants | None = None
    if resolved_flow == "plan_q30":
        q30_c = build_plan_q30_constants(spec)
        used_substeps = 4
    else:
        ode_c = build_ode_constants(spec.dt, spec.delta, spec.torques, n_substeps=n_substeps)
        used_substeps = ode_c.n_substeps

    mlp_bounder: NetworkBounder | None = None
    s2_eval: S2ControllerEvaluator | None = None
    if spec.controller_kind == "mlp_q411":
        mlp_bounder = NetworkBounder(spec)
    else:
        s2_eval = S2ControllerEvaluator(spec)

    regions = classify_grid_regions(spec, n_theta, n_omega)
    goal_inner = regions["goal_inner"]
    goal_outer = regions["goal_outer"]
    stay_inner = regions["stay_inner"]
    start_outer = regions["start_outer"]

    # Precompute per-i and per-j geometry and unclamped sensor ranges.
    m_bins_by_i = [trig_bins_for_theta_cell(spec, i, n_theta) for i in range(n_theta)]
    w_ranges_by_j = [omega_q_range_for_cell(spec, j, n_omega) for j in range(n_omega)]

    theta_boxes: list[tuple[int, int]] = []
    omega_boxes: list[tuple[int, int]] = []
    if resolved_flow == "picard_tm40":
        theta_boxes = [cell_theta_box_d(i, n_theta) for i in range(n_theta)]
        omega_boxes = [cell_omega_box_d(j, n_omega, spec.w_max) for j in range(n_omega)]

    base_bounds_by_i: list[tuple[list[int], list[int]]] = []
    sc_boxes_by_i: list[tuple[int, int, int, int]] = []
    if mlp_bounder is not None:
        if resolved_action == "box_ibp":
            sc_boxes_by_i = [mlp_bounder.sc_box_bounds(m_bins_by_i[i]) for i in range(n_theta)]
        else:
            base_bounds_by_i = [mlp_bounder.layer0_base_bounds(m_bins_by_i[i]) for i in range(n_theta)]

    allowed_flat: list[tuple[int, ...]] = [()] * total_cells
    trans_flat: list[tuple[tuple[int, bool, int, int, int, int, bool], ...]] = [()] * total_cells
    in_bounds_flat: list[bool] = [True] * total_cells
    inter_stay_flat: list[bool] = [False] * total_cells

    succ_flat: list[tuple[int, ...]] = [()] * total_cells
    rev_adj: list[list[int]] = [[] for _ in range(total_cells)]

    goal_inner_flat = {i * n_omega + j for (i, j) in goal_inner}
    stay_inner_flat = {i * n_omega + j for (i, j) in stay_inner}

    multi_action_cells = 0
    total_ode_evals = 0
    oob_transitions = 0

    w_max = spec.w_max
    stay_th = spec.stay_theta
    stay_om = spec.stay_omega

    for i in range(n_theta):
        m_bins = m_bins_by_i[i]
        row_off = i * n_omega
        if resolved_flow == "picard_tm40":
            th_lo_d, th_hi_d = theta_boxes[i]
        if mlp_bounder is not None:
            if resolved_action == "box_ibp":
                sc_box = sc_boxes_by_i[i]
                b_lo = b_hi = []
            else:
                sc_box = None
                b_lo, b_hi = base_bounds_by_i[i]

        for j in range(n_omega):
            idx = row_off + j
            w_lo, w_hi = w_ranges_by_j[j]
            if mlp_bounder is not None:
                acts = mlp_bounder.allowed_actions(
                    m_bins,
                    b_lo,
                    b_hi,
                    w_lo,
                    w_hi,
                    mode=resolved_action,
                    exact_enum_threshold=exact_enum_threshold,
                    sc_box=sc_box,
                )
            else:
                assert s2_eval is not None
                acts = s2_eval.allowed_actions_for_cell(i, j, n_theta, n_omega, m_bins, w_lo, w_hi)

            allowed_flat[idx] = acts
            if len(acts) > 1:
                multi_action_cells += 1

            cell_all_ib = len(acts) > 0
            cell_in_stay_inner = idx in stay_inner_flat
            cell_inter_stay = cell_in_stay_inner and cell_all_ib
            cell_succs: set[int] = set()
            t_list: list[tuple[int, bool, int, int, int, int, bool]] = []

            if resolved_flow == "plan_q30":
                assert q30_c is not None
                for k in acts:
                    total_ode_evals += 1
                    ib, ti_lo, ti_hi, tj_lo, tj_hi, ist, *_ = enclose_block_plan_q30(
                        i, i + 1, j, j + 1, n_theta, n_omega, q30_c.u_q30[k], q30_c
                    )
                    is_inter_stay = ib and cell_in_stay_inner and ist
                    t_list.append((k, ib, ti_lo, ti_hi, tj_lo, tj_hi, is_inter_stay))
                    if not ib:
                        cell_all_ib = False
                        cell_inter_stay = False
                        oob_transitions += 1
                    else:
                        if not is_inter_stay:
                            cell_inter_stay = False
                        for ti in expand_wrapped_i_indices(ti_lo, ti_hi, n_theta):
                            ti_off = ti * n_omega
                            for tj in range(tj_lo, tj_hi + 1):
                                cell_succs.add(ti_off + tj)
            else:
                assert ode_c is not None
                om_lo_d, om_hi_d = omega_boxes[j]
                u_bounds = ode_c.u_bounds_d
                ud_bounds = ode_c.ud_bounds_d
                for k in acts:
                    total_ode_evals += 1
                    u_lo, u_hi = u_bounds[k]
                    ud_lo, ud_hi = ud_bounds[k]
                    et_lo, et_hi, eo_lo, eo_hi, tt_lo, tt_hi, to_lo, to_hi = enclose_ode_step_d(
                        th_lo_d, th_hi_d, om_lo_d, om_hi_d, u_lo, u_hi, ud_lo, ud_hi, ode_c
                    )
                    ib, ti_lo, ti_hi, tj_lo, tj_hi = map_endpoint_box_to_cells(
                        et_lo, et_hi, eo_lo, eo_hi, n_theta, n_omega, w_max
                    )
                    is_inter_stay = (
                        ib
                        and cell_in_stay_inner
                        and tube_in_stay_box(tt_lo, tt_hi, to_lo, to_hi, stay_th, stay_om)
                    )
                    t_list.append((k, ib, ti_lo, ti_hi, tj_lo, tj_hi, is_inter_stay))
                    if not ib:
                        cell_all_ib = False
                        cell_inter_stay = False
                        oob_transitions += 1
                    else:
                        if not is_inter_stay:
                            cell_inter_stay = False
                        for ti in expand_wrapped_i_indices(ti_lo, ti_hi, n_theta):
                            ti_off = ti * n_omega
                            for tj in range(tj_lo, tj_hi + 1):
                                cell_succs.add(ti_off + tj)

            trans_flat[idx] = tuple(t_list)
            in_bounds_flat[idx] = cell_all_ib
            inter_stay_flat[idx] = cell_inter_stay
            if cell_all_ib and cell_succs:
                s_tup = tuple(sorted(cell_succs))
                succ_flat[idx] = s_tup
                if idx not in goal_inner_flat:
                    for nxt in s_tup:
                        rev_adj[nxt].append(idx)

    # 1. Exact linear-time backward reachability (Kahn wave attractor).
    steps_flat: list[int | None] = [None] * total_cells
    rem_count: list[int] = [0] * total_cells
    for idx in range(total_cells):
        if idx in goal_inner_flat:
            steps_flat[idx] = 0
        elif in_bounds_flat[idx] and succ_flat[idx]:
            rem_count[idx] = len(succ_flat[idx])

    frontier = sorted(goal_inner_flat)
    cur_step = 0
    while frontier:
        next_frontier: list[int] = []
        nxt_step = cur_step + 1
        for u_idx in frontier:
            for p_idx in rev_adj[u_idx]:
                if steps_flat[p_idx] is None:
                    rem_count[p_idx] -= 1
                    if rem_count[p_idx] == 0:
                        steps_flat[p_idx] = nxt_step
                        next_frontier.append(p_idx)
        frontier = next_frontier
        cur_step = nxt_step

    # 2. Greatest fixed point for continuous-time stay-at-top invariant set.
    in_stay_flat = [inter_stay_flat[idx] for idx in range(total_cells)]
    rev_stay: dict[int, list[int]] = {}
    prune_q: deque[int] = deque()
    for idx in range(total_cells):
        if not in_stay_flat[idx]:
            continue
        bad = False
        for nxt in succ_flat[idx]:
            if not in_stay_flat[nxt]:
                bad = True
                break
        if bad:
            in_stay_flat[idx] = False
            prune_q.append(idx)
        else:
            for nxt in succ_flat[idx]:
                rev_stay.setdefault(nxt, []).append(idx)

    while prune_q:
        removed = prune_q.popleft()
        for p_idx in rev_stay.get(removed, ()):
            if in_stay_flat[p_idx]:
                in_stay_flat[p_idx] = False
                prune_q.append(p_idx)

    # 3. Start box status + canonical Plan §2.4 `tube_from_start_cells` BFS + infinite-horizon tube.
    start_flat = sorted(i * n_omega + j for (i, j) in start_outer)
    start_good_cells = sum(1 for idx in start_flat if steps_flat[idx] is not None)
    start_box_all_good = len(start_flat) > 0 and start_good_cells == len(start_flat)

    visited_start: set[int] = set(start_flat)
    bfs_q: deque[int] = deque(start_flat)
    reachable_in_bounds = True
    while bfs_q:
        cur = bfs_q.popleft()
        if not in_bounds_flat[cur]:
            reachable_in_bounds = False
            continue
        for nxt in succ_flat[cur]:
            if nxt not in visited_start:
                visited_start.add(nxt)
                bfs_q.append(nxt)

    visited_to_goal: set[int] = set(start_flat)
    goal_q: deque[int] = deque(start_flat)
    while goal_q:
        cur = goal_q.popleft()
        if cur in goal_inner_flat or not in_bounds_flat[cur]:
            continue
        for nxt in succ_flat[cur]:
            if nxt not in visited_to_goal:
                visited_to_goal.add(nxt)
                goal_q.append(nxt)

    # Locked Plan §2.4: strictly 0 when not start_box_all_good.
    tube_from_start_cells = len(visited_to_goal) if start_box_all_good else 0

    # 4. Canonical Plan §2.5 packed digests (`cell_mask_sha256`, `allowed_mask_sha256`) & legacy digest.
    cell_mask_bytes = pack_cell_mask_bytes(steps_flat, in_stay_flat)
    allowed_mask_bytes = pack_allowed_mask_bytes(allowed_flat)
    cell_mask_sha256 = hashlib.sha256(cell_mask_bytes).hexdigest()
    allowed_mask_sha256 = hashlib.sha256(allowed_mask_bytes).hexdigest()

    hasher = hashlib.sha256()
    hasher.update(
        f"{SCHEMA_GRID_RESULT}|{spec_digest}|{n_theta}|{n_omega}|{resolved_flow}|{resolved_action}\n".encode(
            "ascii"
        )
    )

    good_2d: list[list[bool]] = [[False] * n_omega for _ in range(n_theta)]
    steps_2d: list[list[int | None]] = [[None] * n_omega for _ in range(n_theta)]
    stay_2d: list[list[bool]] = [[False] * n_omega for _ in range(n_theta)]
    allowed_2d: list[list[tuple[int, ...]]] = [[() for _ in range(n_omega)] for _ in range(n_theta)]

    good_count = 0
    stay_count = 0
    max_steps: int | None = None

    for i in range(n_theta):
        row_off = i * n_omega
        g_row = good_2d[i]
        s_row = steps_2d[i]
        st_row = stay_2d[i]
        a_row = allowed_2d[i]
        for j in range(n_omega):
            idx = row_off + j
            st_val = steps_flat[idx]
            is_g = st_val is not None
            is_st = in_stay_flat[idx]
            acts = allowed_flat[idx]
            g_row[j] = is_g
            s_row[j] = st_val
            st_row[j] = is_st
            a_row[j] = acts
            if is_g:
                good_count += 1
                if max_steps is None or st_val > max_steps:
                    max_steps = st_val
            if is_st:
                stay_count += 1
            acts_s = ",".join(str(k) for k in acts)
            t_parts = []
            for k, ib, ti_lo, ti_hi, tj_lo, tj_hi, ist in trans_flat[idx]:
                if ib:
                    t_parts.append(f"{k}:1:{ti_lo}:{ti_hi}:{tj_lo}:{tj_hi}:{1 if ist else 0}")
                else:
                    t_parts.append(f"{k}:0")
            line = (
                f"{i},{j}|a={acts_s}|g={1 if is_g else 0}|r={st_val if is_g else -1}"
                f"|s={1 if is_st else 0}|t={';'.join(t_parts)}\n"
            )
            hasher.update(line.encode("ascii"))

    cell_digest = hasher.hexdigest()

    max_start_steps: int | None = (
        max(steps_flat[idx] for idx in start_flat if steps_flat[idx] is not None)
        if start_box_all_good
        else None
    )
    stay_covers_goal = len(goal_outer) > 0 and all(
        in_stay_flat[i * n_omega + j] for (i, j) in goal_outer
    )
    reachable_all_good = len(visited_start) > 0 and all(
        steps_flat[idx] is not None for idx in visited_start
    )
    reachable_all_good_or_stay = len(visited_start) > 0 and all(
        (steps_flat[idx] is not None or in_stay_flat[idx]) for idx in visited_start
    )
    reachable_to_goal_all_good = len(visited_to_goal) > 0 and all(
        steps_flat[idx] is not None for idx in visited_to_goal
    )

    weight_count_ok = (spec.weight_count <= S1_MAX_WEIGHTS) if spec.controller_kind == "mlp_q411" else True
    s1_pass = bool(
        spec.controller_kind == "mlp_q411"
        and weight_count_ok
        and total_cells <= 400_000
        and spec.delta >= Fraction(1, 200)
        and start_box_all_good
        and stay_covers_goal
        and Fraction(good_count, total_cells) >= Fraction(85, 100)
    )

    verdict_report = {
        "checker_id": "checker_b",
        "trig_table_ok": True,
        "good_cells": good_count,
        "total_cells": total_cells,
        "good_fraction_num": good_count,
        "good_fraction_den": total_cells,
        "start_box_all_good": start_box_all_good,
        "start_box_good_cells": start_good_cells,
        "start_box_total_cells": len(start_flat),
        "max_rank_overall": max_steps if max_steps is not None else 0,
        "max_rank_start_box": max_start_steps if max_start_steps is not None else 0,
        "stay_inv_cells": stay_count,
        "stay_covers_target_hit": stay_covers_goal,
        "tube_from_start_cells": tube_from_start_cells,
        "cell_mask_sha256": cell_mask_sha256,
        "allowed_mask_sha256": allowed_mask_sha256,
    }

    result: dict[str, Any] = {
        "schema": SCHEMA_GRID_RESULT,
        "checker": "exact_check_b",
        "ok": True,
        "trig_table_ok": True,
        "violations": [],
        "violation_codes": [],
        "spec_sha256": spec_digest,
        "n_theta": n_theta,
        "n_omega": n_omega,
        "total_cells": total_cells,
        "flow_mode": resolved_flow,
        "action_mode": resolved_action,
        "n_substeps": used_substeps,
        "controller_kind": spec.controller_kind,
        "weight_count": spec.weight_count,
        "weight_count_ok": weight_count_ok,
        "s1_max_weights": S1_MAX_WEIGHTS,
        "s1_pass": s1_pass,
        "controller_bytes": spec.controller_bytes,
        "total_bytes_incl_trig": spec.total_bytes_incl_trig,
        "good": good_2d,
        "steps": steps_2d,
        "stay": stay_2d,
        "allowed_actions": allowed_2d,
        "start_cells": sorted(start_outer),
        "goal_inner_cells": sorted(goal_inner),
        "goal_outer_cells": sorted(goal_outer),
        "start_box_all_good": start_box_all_good,
        "good_count": good_count,
        "good_fraction": good_count / total_cells,
        "good_fraction_exact": f"{good_count}/{total_cells}",
        "max_steps": max_steps,
        "max_start_steps": max_start_steps,
        "stay_count": stay_count,
        "stay_invariant_covers_goal": stay_covers_goal,
        "stay_covers_target_hit": stay_covers_goal,
        "tube_from_start_cells": tube_from_start_cells,
        "reachable_from_start_count": len(visited_start),
        "reachable_from_start_in_bounds": reachable_in_bounds,
        "reachable_from_start_all_good": reachable_all_good,
        "reachable_from_start_all_good_or_stay": reachable_all_good_or_stay,
        "reachable_to_goal_count": len(visited_to_goal),
        "reachable_to_goal_all_good": reachable_to_goal_all_good,
        "cell_mask_sha256": cell_mask_sha256,
        "allowed_mask_sha256": allowed_mask_sha256,
        "cell_digest_sha256": cell_digest,
        "verdict_report": verdict_report,
        "stats": {
            "elapsed_s": time.perf_counter() - t0,
            "multi_action_cells": multi_action_cells,
            "total_ode_evals": total_ode_evals,
            "oob_transitions": oob_transitions,
        },
    }
    if include_transitions:
        result["transitions_flat"] = trans_flat
    if include_packed_masks:
        result["cell_mask_bytes"] = cell_mask_bytes
        result["allowed_mask_bytes"] = allowed_mask_bytes
    return result


def evaluate_controller(
    spec_dict: dict[str, Any],
    *,
    n_theta: int | None = None,
    n_omega: int | None = None,
    flow_mode: str = "plan_q30",
    action_mode: str | None = None,
    include_packed_masks: bool = True,
) -> dict[str, Any]:
    """Locked Plan §2.5 Entrypoint 1: evaluate any `r9-swing-pendulum-v1` controller artifact."""
    return check_grid(
        spec_dict,
        n_theta,
        n_omega,
        flow_mode=flow_mode,
        action_mode=action_mode,
        include_transitions=False,
        include_packed_masks=include_packed_masks,
    )


# ---------------------------------------------------------------------------
# Section 8: Certificate Exporter & Independent Fail-Closed Verifier
# ---------------------------------------------------------------------------


def export_certificate(
    spec_dict: dict[str, Any],
    grid_result: dict[str, Any],
    *,
    only_certified_cells: bool = True,
) -> dict[str, Any]:
    """Build a JSON-serializable certificate dict from a `check_grid` result."""
    n_theta = grid_result["n_theta"]
    n_omega = grid_result["n_omega"]
    steps_2d = grid_result["steps"]
    stay_2d = grid_result["stay"]
    allowed_2d = grid_result["allowed_actions"]
    trans_flat = grid_result.get("transitions_flat")

    cells: list[dict[str, Any]] = []
    for i in range(n_theta):
        for j in range(n_omega):
            rank = steps_2d[i][j]
            in_stay = stay_2d[i][j]
            if only_certified_cells and rank is None and not in_stay:
                continue
            entry: dict[str, Any] = {
                "i": i,
                "j": j,
                "actions": list(allowed_2d[i][j]),
                "rank": rank,
                "in_stay": bool(in_stay),
            }
            if trans_flat is not None:
                t_map: dict[str, Any] = {}
                for k, ib, ti_lo, ti_hi, tj_lo, tj_hi, ist in trans_flat[i * n_omega + j]:
                    if ib:
                        i_wrapped = list(expand_wrapped_i_indices(ti_lo, ti_hi, n_theta))
                        t_map[str(k)] = {
                            "in_bounds": True,
                            "i_lo": ti_lo,
                            "i_hi": ti_hi,
                            "i_wrapped": i_wrapped,
                            "j_lo": tj_lo,
                            "j_hi": tj_hi,
                            "inter_sample_in_stay": bool(ist),
                        }
                    else:
                        t_map[str(k)] = {
                            "in_bounds": False,
                            "inter_sample_in_stay": False,
                        }
                entry["transitions"] = t_map
            cells.append(entry)

    return {
        "schema": SCHEMA_CERT,
        "spec_sha256": grid_result["spec_sha256"],
        "n_theta": n_theta,
        "n_omega": n_omega,
        "flow_mode": grid_result.get("flow_mode", "picard_tm40"),
        "action_mode": grid_result.get("action_mode", "hybrid"),
        "start_box_all_good": bool(grid_result["start_box_all_good"]),
        "stay_invariant_covers_goal": bool(grid_result["stay_invariant_covers_goal"]),
        "stay_covers_target_hit": bool(grid_result.get("stay_covers_target_hit", grid_result["stay_invariant_covers_goal"])),
        "tube_from_start_cells": int(grid_result.get("tube_from_start_cells", 0)),
        "cell_mask_sha256": grid_result.get("cell_mask_sha256", ""),
        "allowed_mask_sha256": grid_result.get("allowed_mask_sha256", ""),
        "cell_digest_sha256": grid_result.get("cell_digest_sha256", ""),
        "cells": cells,
    }


def _extract_claimed_targets(
    t_obj: dict[str, Any],
    n_theta: int,
    n_omega: int,
) -> tuple[bool, set[tuple[int, int]] | None, str | None]:
    if not isinstance(t_obj, dict):
        return False, None, "transition entry must be a dict"
    ib = t_obj.get("in_bounds")
    if not isinstance(ib, bool):
        return False, None, "transition.in_bounds must be bool"
    if not ib:
        return False, set(), None

    if "target_cells" in t_obj:
        raw = t_obj["target_cells"]
        if not isinstance(raw, list):
            return True, None, "transition.target_cells must be a list"
        out: set[tuple[int, int]] = set()
        for pair in raw:
            if (
                not isinstance(pair, (list, tuple))
                or len(pair) != 2
                or not _is_strict_int(pair[0])
                or not _is_strict_int(pair[1])
                or not (0 <= pair[0] < n_theta)
                or not (0 <= pair[1] < n_omega)
            ):
                return True, None, f"invalid target_cell {pair!r}"
            out.add((pair[0], pair[1]))
        return True, out, None

    if "i_wrapped" in t_obj and "j_lo" in t_obj and "j_hi" in t_obj:
        iw = t_obj["i_wrapped"]
        j_lo = t_obj["j_lo"]
        j_hi = t_obj["j_hi"]
        if (
            not isinstance(iw, list)
            or not all(_is_strict_int(v) and 0 <= v < n_theta for v in iw)
            or not _is_strict_int(j_lo)
            or not _is_strict_int(j_hi)
            or not (0 <= j_lo <= j_hi < n_omega)
        ):
            return True, None, "invalid i_wrapped / j_lo / j_hi"
        return True, {(ti, tj) for ti in iw for tj in range(j_lo, j_hi + 1)}, None

    if "i_lo" in t_obj and "i_hi" in t_obj and "j_lo" in t_obj and "j_hi" in t_obj:
        i_lo, i_hi, j_lo, j_hi = t_obj["i_lo"], t_obj["i_hi"], t_obj["j_lo"], t_obj["j_hi"]
        if (
            not _is_strict_int(i_lo)
            or not _is_strict_int(i_hi)
            or not _is_strict_int(j_lo)
            or not _is_strict_int(j_hi)
            or i_hi < i_lo
            or not (0 <= j_lo <= j_hi < n_omega)
        ):
            return True, None, "invalid i_lo/i_hi/j_lo/j_hi"
        iw = expand_wrapped_i_indices(i_lo, i_hi, n_theta)
        return True, {(ti, tj) for ti in iw for tj in range(j_lo, j_hi + 1)}, None

    return True, None, "transition missing target cell encoding"


def _is_wrap_seam_cell(src_i: int, dst_i: int, n_theta: int) -> bool:
    return abs(dst_i - src_i) > (n_theta // 2)


def _decode_optional_packed_mask(cert_dict: dict[str, Any], key_base: str) -> bytes | None:
    if f"{key_base}_bytes" in cert_dict and cert_dict[f"{key_base}_bytes"] is not None:
        v = cert_dict[f"{key_base}_bytes"]
        if isinstance(v, (bytes, bytearray)):
            return bytes(v)
        raise ValueError(f"{key_base}_bytes must be bytes")
    if f"{key_base}_hex" in cert_dict and cert_dict[f"{key_base}_hex"] is not None:
        return bytes.fromhex(cert_dict[f"{key_base}_hex"])
    if f"{key_base}_b64" in cert_dict and cert_dict[f"{key_base}_b64"] is not None:
        return base64.b64decode(cert_dict[f"{key_base}_b64"])
    return None


def verify_certificate(
    spec_dict: dict[str, Any],
    cert_dict: dict[str, Any],
    *,
    flow_mode: str = "auto",
    action_mode: str | None = None,
    n_substeps: int | None = None,
    exact_enum_threshold: int = 256,
    require_start_box: bool | None = None,
    require_stay_covers_goal: bool | None = None,
    enforce_s1_weight_limit: bool = False,
) -> dict[str, Any]:
    """Independently verify every claim in `cert_dict` against `spec_dict`.

    Supports BOTH:
      - Cell-list certificates (`cert_dict["cells"]`, including valid empty `cells: []`
        when `require_start_box=False` and `require_stay_covers_goal=False`), AND
      - Plan §2.5 packed-mask certificates (`cell_mask_bytes` / `cell_mask_hex` /
        `cell_mask_b64`, `allowed_mask_bytes`, and `verdict_report`).
    """
    violations: list[dict[str, Any]] = []

    def add_v(code: str, detail: str, **extra: Any) -> None:
        item = {"code": code, "detail": detail}
        item.update(extra)
        violations.append(item)

    spec, trig_ok, spec_violations = parse_and_validate_spec(spec_dict, check_trig=True)
    spec_digest = canonical_spec_sha256(spec_dict) if isinstance(spec_dict, dict) else ""
    if spec is None or not trig_ok:
        violations.extend(spec_violations)
        return {
            "schema": SCHEMA_CERT_VERIFY,
            "checker": "exact_check_b",
            "ok": False,
            "trig_table_ok": False,
            "spec_sha256": spec_digest,
            "weight_count": 0,
            "checked_cells": 0,
            "checked_transitions": 0,
            "stay_cells_verified": 0,
            "ranked_cells_verified": 0,
            "violation_codes": sorted({v["code"] for v in violations}),
            "violations": violations,
        }

    # Check declared weight_count mismatch and optional S1 budget.
    if spec.declared_weight_count is not None and spec.declared_weight_count != spec.weight_count:
        add_v(
            "CONTROLLER_METADATA_MISMATCH",
            f"declared weight_count {spec.declared_weight_count} != actual {spec.weight_count}",
        )
    if enforce_s1_weight_limit and spec.controller_kind == "mlp_q411" and spec.weight_count > S1_MAX_WEIGHTS:
        add_v(
            "WEIGHT_LIMIT_EXCEEDED",
            f"MLP weight_count {spec.weight_count} exceeds S1_MAX_WEIGHTS={S1_MAX_WEIGHTS}",
        )

    if not isinstance(cert_dict, dict):
        add_v("CERT_SCHEMA_INVALID", "cert_dict must be a dict")
        return {
            "schema": SCHEMA_CERT_VERIFY,
            "checker": "exact_check_b",
            "ok": False,
            "trig_table_ok": True,
            "spec_sha256": spec_digest,
            "weight_count": spec.weight_count,
            "checked_cells": 0,
            "checked_transitions": 0,
            "stay_cells_verified": 0,
            "ranked_cells_verified": 0,
            "violation_codes": sorted({v["code"] for v in violations}),
            "violations": violations,
        }

    if "spec_sha256" in cert_dict and cert_dict["spec_sha256"] is not None:
        if cert_dict["spec_sha256"] != spec_digest:
            add_v(
                "SPEC_SHA256_MISMATCH",
                f"cert spec_sha256 {cert_dict['spec_sha256']!r} != actual {spec_digest!r}",
            )

    n_theta = cert_dict.get("n_theta", spec.grid_n_theta)
    n_omega = cert_dict.get("n_omega", spec.grid_n_omega)
    if not _is_strict_int(n_theta) or n_theta <= 0 or not _is_strict_int(n_omega) or n_omega <= 0:
        add_v("CERT_SCHEMA_INVALID", "cert n_theta and n_omega must be positive ints")
        return {
            "schema": SCHEMA_CERT_VERIFY,
            "checker": "exact_check_b",
            "ok": False,
            "trig_table_ok": True,
            "spec_sha256": spec_digest,
            "weight_count": spec.weight_count,
            "checked_cells": 0,
            "checked_transitions": 0,
            "stay_cells_verified": 0,
            "ranked_cells_verified": 0,
            "violation_codes": sorted({v["code"] for v in violations}),
            "violations": violations,
        }

    total_cells = n_theta * n_omega
    verdict_rep = cert_dict.get("verdict_report") if isinstance(cert_dict.get("verdict_report"), dict) else None

    # Resolve flow_mode & action_mode (honoring explicit caller override first).
    if flow_mode == "auto":
        cert_fm = cert_dict.get("flow_mode")
        if cert_fm in ("plan_q30", "picard_tm40") and (cert_fm != "plan_q30" or can_use_plan_q30(spec)):
            resolved_flow = cert_fm
        else:
            resolved_flow = _resolve_flow_mode(spec, "auto")
    else:
        resolved_flow = _resolve_flow_mode(spec, flow_mode)

    if action_mode is not None:
        resolved_action = action_mode
    elif cert_dict.get("action_mode") in ("box_ibp", "per_m_ibp", "exact_enum", "interval", "per_m_interval", "exact", "hybrid"):
        resolved_action = cert_dict["action_mode"]
    else:
        resolved_action = _resolve_action_mode(spec, None, resolved_flow)

    # Decode cells from EITHER packed mask bytes OR cell list `cells`.
    cell_map: dict[tuple[int, int], dict[str, Any]] = {}
    packed_cell_mask: bytes | None = None
    packed_allowed_mask: bytes | None = None
    try:
        packed_cell_mask = _decode_optional_packed_mask(cert_dict, "cell_mask")
        packed_allowed_mask = _decode_optional_packed_mask(cert_dict, "allowed_mask")
    except ValueError as exc:
        add_v("CERT_SCHEMA_INVALID", str(exc))

    if packed_cell_mask is not None:
        if len(packed_cell_mask) != 4 * total_cells:
            add_v(
                "CERT_SCHEMA_INVALID",
                f"cell_mask_bytes length {len(packed_cell_mask)} != expected {4 * total_cells}",
            )
        else:
            claimed_cm_sha = cert_dict.get("cell_mask_sha256") or (
                verdict_rep.get("cell_mask_sha256") if verdict_rep else None
            )
            actual_cm_sha = hashlib.sha256(packed_cell_mask).hexdigest()
            if claimed_cm_sha and claimed_cm_sha != actual_cm_sha:
                add_v(
                    "CELL_MASK_SHA256_MISMATCH",
                    f"claimed cell_mask_sha256 {claimed_cm_sha!r} != packed bytes sha256 {actual_cm_sha!r}",
                )
            unpack_from = struct.unpack_from
            for i in range(n_theta):
                row_off = i * n_omega
                for j in range(n_omega):
                    idx = row_off + j
                    g_bit, s_bit, r16 = unpack_from("<BBH", packed_cell_mask, 4 * idx)
                    if g_bit not in (0, 1) or s_bit not in (0, 1):
                        add_v("CERT_SCHEMA_INVALID", f"invalid packed bit at {(i, j)}")
                        continue
                    if g_bit == 1 and r16 == 65535:
                        add_v("RANK_INVALID", f"cell {(i, j)} has good=1 with rank=65535", cell=[i, j])
                        continue
                    if g_bit == 0 and s_bit == 0:
                        continue
                    c_entry: dict[str, Any] = {
                        "i": i,
                        "j": j,
                        "rank": r16 if g_bit == 1 else None,
                        "in_stay": bool(s_bit),
                    }
                    if packed_allowed_mask is not None and len(packed_allowed_mask) == 2 * total_cells:
                        (amask,) = unpack_from("<H", packed_allowed_mask, 2 * idx)
                        c_entry["actions"] = [k for k in range(len(spec.torques)) if (amask >> k) & 1]
                    cell_map[(i, j)] = c_entry
    elif "cells" in cert_dict:
        raw_cells = cert_dict.get("cells")
        if not isinstance(raw_cells, list):
            add_v("CERT_SCHEMA_INVALID", "cert.cells must be a list")
        else:
            for idx_in_list, c_obj in enumerate(raw_cells):
                if not isinstance(c_obj, dict):
                    add_v("CERT_SCHEMA_INVALID", f"cells[{idx_in_list}] must be a dict")
                    continue
                ci = c_obj.get("i")
                cj = c_obj.get("j")
                if (
                    not _is_strict_int(ci)
                    or not _is_strict_int(cj)
                    or not (0 <= ci < n_theta)
                    or not (0 <= cj < n_omega)
                ):
                    add_v(
                        "CELL_INDEX_OUT_OF_RANGE",
                        f"cells[{idx_in_list}] has invalid indices ({ci!r}, {cj!r})",
                    )
                    continue
                key = (ci, cj)
                if key in cell_map:
                    add_v("DUPLICATE_CELL_ENTRY", f"duplicate cell entry {key}", cell=list(key))
                    continue
                cell_map[key] = c_obj
    else:
        add_v("CERT_SCHEMA_INVALID", "cert must contain 'cells' list or packed 'cell_mask_*'")

    if packed_allowed_mask is not None:
        if len(packed_allowed_mask) != 2 * total_cells:
            add_v(
                "CERT_SCHEMA_INVALID",
                f"allowed_mask_bytes length {len(packed_allowed_mask)} != expected {2 * total_cells}",
            )
        else:
            claimed_am_sha = cert_dict.get("allowed_mask_sha256") or (
                verdict_rep.get("allowed_mask_sha256") if verdict_rep else None
            )
            actual_am_sha = hashlib.sha256(packed_allowed_mask).hexdigest()
            if claimed_am_sha and claimed_am_sha != actual_am_sha:
                add_v(
                    "ALLOWED_MASK_SHA256_MISMATCH",
                    f"claimed allowed_mask_sha256 {claimed_am_sha!r} != packed bytes sha256 {actual_am_sha!r}",
                )

    # Check cell_mask_sha256 against full reconstructed cell_map if provided without packed bytes.
    claimed_cm_sha_only = cert_dict.get("cell_mask_sha256") or (
        verdict_rep.get("cell_mask_sha256") if verdict_rep else None
    )
    if claimed_cm_sha_only and packed_cell_mask is None and "cells" in cert_dict:
        # Reconstruct row-major <BBH mask from cell_map (uncertified cells default to good=0,stay=0,rank=65535).
        recon_steps: list[int | None] = [None] * total_cells
        recon_stay: list[bool] = [False] * total_cells
        for (ci, cj), c_obj in cell_map.items():
            rk = c_obj.get("rank")
            if _is_strict_int(rk) and rk >= 0:
                recon_steps[ci * n_omega + cj] = rk
            if c_obj.get("in_stay") is True:
                recon_stay[ci * n_omega + cj] = True
        actual_cm_sha = hashlib.sha256(pack_cell_mask_bytes(recon_steps, recon_stay)).hexdigest()
        if claimed_cm_sha_only != actual_cm_sha:
            add_v(
                "CELL_MASK_SHA256_MISMATCH",
                f"claimed cell_mask_sha256 {claimed_cm_sha_only!r} != reconstructed {actual_cm_sha!r}",
            )

    q30_c = build_plan_q30_constants(spec) if resolved_flow == "plan_q30" else None
    ode_c = (
        build_ode_constants(spec.dt, spec.delta, spec.torques, n_substeps=n_substeps)
        if resolved_flow == "picard_tm40"
        else None
    )
    mlp_bounder = NetworkBounder(spec) if spec.controller_kind == "mlp_q411" else None
    s2_eval = S2ControllerEvaluator(spec) if spec.controller_kind != "mlp_q411" else None

    regions = classify_grid_regions(spec, n_theta, n_omega)
    goal_inner = regions["goal_inner"]
    goal_outer = regions["goal_outer"]
    stay_inner = regions["stay_inner"]
    start_outer = regions["start_outer"]

    # Determine start/stay coverage requirements (allowing valid empty cells: [] when neither required!).
    claim_start = bool(
        cert_dict.get(
            "start_box_all_good",
            verdict_rep.get("start_box_all_good", False) if verdict_rep else False,
        )
    )
    claim_stay = bool(
        cert_dict.get(
            "stay_invariant_covers_goal",
            cert_dict.get(
                "stay_covers_target_hit",
                verdict_rep.get("stay_covers_target_hit", False) if verdict_rep else False,
            ),
        )
    )
    req_start = require_start_box if require_start_box is not None else claim_start
    req_stay_goal = require_stay_covers_goal if require_stay_covers_goal is not None else claim_stay

    if req_start:
        for sc in sorted(start_outer):
            c_obj = cell_map.get(sc)
            if c_obj is None or not _is_strict_int(c_obj.get("rank")) or c_obj["rank"] < 0:
                add_v(
                    "START_CELL_UNCERTIFIED",
                    f"start cell {sc} missing valid non-negative integer rank",
                    cell=list(sc),
                )

    if req_stay_goal:
        if not goal_outer:
            add_v("GOAL_NOT_COVERED_BY_STAY", "goal_outer is empty")
        for gc in sorted(goal_outer):
            c_obj = cell_map.get(gc)
            if c_obj is None or c_obj.get("in_stay") is not True:
                add_v(
                    "GOAL_NOT_COVERED_BY_STAY",
                    f"goal_outer cell {gc} missing in_stay=True",
                    cell=list(gc),
                )

    # Check tube_from_start_cells invariant if claimed (Plan §2.4: must be 0 when not start_box_all_good).
    claimed_tube = cert_dict.get(
        "tube_from_start_cells",
        verdict_rep.get("tube_from_start_cells") if verdict_rep else None,
    )
    if claimed_tube is not None and not claim_start and claimed_tube != 0:
        add_v(
            "TUBE_FROM_START_NONZERO_WHEN_NOT_ALL_GOOD",
            f"tube_from_start_cells={claimed_tube} must be 0 when start_box_all_good=False",
        )

    theta_box_cache: dict[int, tuple[int, int]] = {}
    omega_box_cache: dict[int, tuple[int, int]] = {}
    m_bins_cache: dict[int, tuple[int, ...]] = {}
    base_bounds_cache: dict[int, tuple[list[int], list[int]]] = {}
    sc_box_cache: dict[int, tuple[int, int, int, int]] = {}
    w_range_cache: dict[int, tuple[int, int]] = {}

    n_actions = len(spec.torques)
    checked_transitions = 0
    stay_cells_verified = 0
    ranked_cells_verified = 0

    for (ci, cj), c_obj in sorted(cell_map.items()):
        rank = c_obj.get("rank")
        if rank is not None and (not _is_strict_int(rank) or rank < 0):
            add_v("RANK_INVALID", f"cell {(ci, cj)} has invalid rank {rank!r}", cell=[ci, cj])
            rank = None
        in_stay = c_obj.get("in_stay", False)
        if not isinstance(in_stay, bool):
            add_v(
                "CERT_SCHEMA_INVALID",
                f"cell {(ci, cj)} in_stay must be bool, got {in_stay!r}",
                cell=[ci, cj],
            )
            in_stay = False

        if rank == 0 and (ci, cj) not in goal_inner:
            add_v(
                "GOAL_RANK_INVALID",
                f"cell {(ci, cj)} claims rank=0 but is not inside goal_inner",
                cell=[ci, cj],
            )

        if in_stay and (ci, cj) not in stay_inner:
            add_v(
                "STAY_CELL_OUTSIDE_BOX",
                f"cell {(ci, cj)} claims in_stay=True but is not inside stay_inner",
                cell=[ci, cj],
            )

        if ci not in m_bins_cache:
            m_bins_cache[ci] = trig_bins_for_theta_cell(spec, ci, n_theta)
            if mlp_bounder is not None:
                if resolved_action == "box_ibp":
                    sc_box_cache[ci] = mlp_bounder.sc_box_bounds(m_bins_cache[ci])
                else:
                    base_bounds_cache[ci] = mlp_bounder.layer0_base_bounds(m_bins_cache[ci])
            if resolved_flow == "picard_tm40":
                theta_box_cache[ci] = cell_theta_box_d(ci, n_theta)
        if cj not in w_range_cache:
            w_range_cache[cj] = omega_q_range_for_cell(spec, cj, n_omega)
            if resolved_flow == "picard_tm40":
                omega_box_cache[cj] = cell_omega_box_d(cj, n_omega, spec.w_max)

        w_lo, w_hi = w_range_cache[cj]
        if mlp_bounder is not None:
            if resolved_action == "box_ibp":
                actual_actions = set(
                    mlp_bounder.allowed_actions(
                        m_bins_cache[ci],
                        [],
                        [],
                        w_lo,
                        w_hi,
                        mode="box_ibp",
                        sc_box=sc_box_cache[ci],
                    )
                )
            else:
                b_lo, b_hi = base_bounds_cache[ci]
                actual_actions = set(
                    mlp_bounder.allowed_actions(
                        m_bins_cache[ci],
                        b_lo,
                        b_hi,
                        w_lo,
                        w_hi,
                        mode=resolved_action,
                        exact_enum_threshold=exact_enum_threshold,
                    )
                )
        else:
            assert s2_eval is not None
            actual_actions = set(
                s2_eval.allowed_actions_for_cell(ci, cj, n_theta, n_omega, m_bins_cache[ci], w_lo, w_hi)
            )

        claimed_actions_raw = c_obj.get("actions")
        claimed_actions: set[int] = set()
        if claimed_actions_raw is not None:
            if not isinstance(claimed_actions_raw, list) or len(claimed_actions_raw) == 0:
                add_v(
                    "EMPTY_ALLOWED_ACTIONS",
                    f"cell {(ci, cj)} actions must be a non-empty list[int]",
                    cell=[ci, cj],
                )
            else:
                for a in claimed_actions_raw:
                    if not _is_strict_int(a) or not (0 <= a < n_actions):
                        add_v(
                            "INVALID_ACTION_INDEX",
                            f"cell {(ci, cj)} invalid action index {a!r}",
                            cell=[ci, cj],
                        )
                    else:
                        claimed_actions.add(a)
                # Refine with exact discrete oracle on any MLP action disagreement so valid
                # tighter certificates are never falsely rejected while real missing actions fail.
                if (
                    mlp_bounder is not None
                    and actual_actions - claimed_actions
                    and resolved_action not in ("exact", "exact_enum")
                ):
                    actual_actions = set(
                        mlp_bounder.actions_exact_discrete(m_bins_cache[ci], w_lo, w_hi)
                    )
                missing_acts = sorted(actual_actions - claimed_actions)
                if missing_acts:
                    add_v(
                        "MISSING_ALLOWED_ACTION",
                        f"cell {(ci, cj)} omits reachable actions {missing_acts} "
                        f"(claimed={sorted(claimed_actions)}, actual={sorted(actual_actions)})",
                        cell=[ci, cj],
                        missing_actions=missing_acts,
                    )

        claimed_trans = c_obj.get("transitions")
        if claimed_trans is not None and not isinstance(claimed_trans, dict):
            add_v(
                "CERT_SCHEMA_INVALID",
                f"cell {(ci, cj)} transitions must be a dict",
                cell=[ci, cj],
            )
            claimed_trans = None

        cell_rank_ok = rank is not None
        cell_stay_ok = in_stay

        for k in sorted(actual_actions):
            checked_transitions += 1
            if resolved_flow == "plan_q30":
                assert q30_c is not None
                ib, ti_lo, ti_hi, tj_lo, tj_hi, inter_stay_ok, *_ = enclose_block_plan_q30(
                    ci, ci + 1, cj, cj + 1, n_theta, n_omega, q30_c.u_q30[k], q30_c
                )
            else:
                assert ode_c is not None
                th_lo_d, th_hi_d = theta_box_cache[ci]
                om_lo_d, om_hi_d = omega_box_cache[cj]
                u_lo, u_hi = ode_c.u_bounds_d[k]
                ud_lo, ud_hi = ode_c.ud_bounds_d[k]
                et_lo, et_hi, eo_lo, eo_hi, tt_lo, tt_hi, to_lo, to_hi = enclose_ode_step_d(
                    th_lo_d, th_hi_d, om_lo_d, om_hi_d, u_lo, u_hi, ud_lo, ud_hi, ode_c
                )
                ib, ti_lo, ti_hi, tj_lo, tj_hi = map_endpoint_box_to_cells(
                    et_lo, et_hi, eo_lo, eo_hi, n_theta, n_omega, spec.w_max
                )
                inter_stay_ok = ib and tube_in_stay_box(
                    tt_lo, tt_hi, to_lo, to_hi, spec.stay_theta, spec.stay_omega
                )

            need_in_bounds = (rank is not None and rank > 0) or in_stay
            if not ib:
                if need_in_bounds:
                    add_v(
                        "TRANSITION_OUT_OF_BOUNDS",
                        f"cell {(ci, cj)} action {k} exits [-w_max, w_max]",
                        cell=[ci, cj],
                        action=k,
                    )
                    cell_rank_ok = False
                    cell_stay_ok = False
                if claimed_trans is not None and str(k) in claimed_trans:
                    t_obj = claimed_trans[str(k)]
                    if isinstance(t_obj, dict) and t_obj.get("in_bounds") is True:
                        add_v(
                            "TRANSITION_OUT_OF_BOUNDS",
                            f"cell {(ci, cj)} action {k} falsely claims in_bounds=True",
                            cell=[ci, cj],
                            action=k,
                        )
                continue

            i_wrapped = expand_wrapped_i_indices(ti_lo, ti_hi, n_theta)
            actual_targets = {(ti, tj) for ti in i_wrapped for tj in range(tj_lo, tj_hi + 1)}

            if claimed_trans is not None:
                t_obj = claimed_trans.get(str(k))
                if t_obj is None:
                    add_v(
                        "TRANSITION_ENTRY_MISSING",
                        f"cell {(ci, cj)} transitions missing action {k}",
                        cell=[ci, cj],
                        action=k,
                    )
                else:
                    c_ib, c_targets, err = _extract_claimed_targets(t_obj, n_theta, n_omega)
                    if err is not None:
                        add_v(
                            "CERT_SCHEMA_INVALID",
                            f"cell {(ci, cj)} action {k}: {err}",
                            cell=[ci, cj],
                            action=k,
                        )
                    elif not c_ib:
                        add_v(
                            "TRANSITION_OUT_OF_BOUNDS",
                            f"cell {(ci, cj)} action {k} claims in_bounds=False",
                            cell=[ci, cj],
                            action=k,
                        )
                    else:
                        assert c_targets is not None
                        missing_targets = sorted(actual_targets - c_targets)
                        if missing_targets:
                            seam_missing = [
                                tgt for tgt in missing_targets if _is_wrap_seam_cell(ci, tgt[0], n_theta)
                            ]
                            if seam_missing:
                                add_v(
                                    "WRAP_AROUND_SEAM_VIOLATION",
                                    f"cell {(ci, cj)} action {k} omits wrapped +/-pi seam targets {seam_missing}",
                                    cell=[ci, cj],
                                    action=k,
                                    missing_targets=[list(x) for x in seam_missing],
                                )
                            add_v(
                                "TRANSITION_CELL_MISSING",
                                f"cell {(ci, cj)} action {k} omits actual target cells {missing_targets[:8]}",
                                cell=[ci, cj],
                                action=k,
                                missing_count=len(missing_targets),
                            )

            if rank is not None and rank > 0:
                for tgt in sorted(actual_targets):
                    if tgt == (ci, cj):
                        add_v(
                            "RANK_SELF_LOOP_OR_CYCLE",
                            f"cell {(ci, cj)} action {k} has self-loop to {(ci, cj)}",
                            cell=[ci, cj],
                            action=k,
                            target=list(tgt),
                        )
                        cell_rank_ok = False
                        continue
                    tgt_obj = cell_map.get(tgt)
                    if tgt_obj is None or not _is_strict_int(tgt_obj.get("rank")) or tgt_obj["rank"] < 0:
                        if _is_wrap_seam_cell(ci, tgt[0], n_theta):
                            add_v(
                                "WRAP_AROUND_SEAM_VIOLATION",
                                f"cell {(ci, cj)} action {k} wraps across +/-pi to uncertified target {tgt}",
                                cell=[ci, cj],
                                action=k,
                                target=list(tgt),
                            )
                        add_v(
                            "TARGET_CELL_UNCERTIFIED",
                            f"cell {(ci, cj)} action {k} transitions to uncertified target {tgt}",
                            cell=[ci, cj],
                            action=k,
                            target=list(tgt),
                        )
                        cell_rank_ok = False
                        continue
                    tgt_rank = tgt_obj["rank"]
                    if tgt_rank >= rank:
                        add_v(
                            "RANK_NOT_DECREASING",
                            f"cell {(ci, cj)} (rank={rank}) action {k} -> {tgt} (rank={tgt_rank})",
                            cell=[ci, cj],
                            action=k,
                            target=list(tgt),
                            src_rank=rank,
                            dst_rank=tgt_rank,
                        )
                        if tgt_rank == rank:
                            add_v(
                                "RANK_SELF_LOOP_OR_CYCLE",
                                f"equal-rank transition {(ci, cj)} -> {tgt} (rank={rank})",
                                cell=[ci, cj],
                                action=k,
                                target=list(tgt),
                            )
                        cell_rank_ok = False

            if in_stay:
                if not inter_stay_ok:
                    add_v(
                        "INTER_SAMPLE_STAY_VIOLATION",
                        f"cell {(ci, cj)} action {k} inter-sample hull exits stay box "
                        f"|theta|<={spec.stay_theta}, |omega|<={spec.stay_omega}",
                        cell=[ci, cj],
                        action=k,
                    )
                    cell_stay_ok = False
                for tgt in sorted(actual_targets):
                    tgt_obj = cell_map.get(tgt)
                    if tgt_obj is None or tgt_obj.get("in_stay") is not True:
                        add_v(
                            "STAY_EXIT_VIOLATION",
                            f"stay cell {(ci, cj)} action {k} transitions to non-stay cell {tgt}",
                            cell=[ci, cj],
                            action=k,
                            target=list(tgt),
                        )
                        cell_stay_ok = False

        if cell_rank_ok:
            ranked_cells_verified += 1
        if cell_stay_ok:
            stay_cells_verified += 1

    return {
        "schema": SCHEMA_CERT_VERIFY,
        "checker": "exact_check_b",
        "ok": len(violations) == 0,
        "trig_table_ok": True,
        "spec_sha256": spec_digest,
        "flow_mode": resolved_flow,
        "action_mode": resolved_action,
        "controller_kind": spec.controller_kind,
        "weight_count": spec.weight_count,
        "checked_cells": len(cell_map),
        "checked_transitions": checked_transitions,
        "stay_cells_verified": stay_cells_verified,
        "ranked_cells_verified": ranked_cells_verified,
        "violation_codes": sorted({v["code"] for v in violations}),
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Section 9: Standalone CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Independent Checker B for Round 9 SWING (`r9-swing-pendulum-v1`)."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_grid = sub.add_parser("check-grid", help="Run exact grid checker on a spec JSON file.")
    p_grid.add_argument("spec_json", type=Path)
    p_grid.add_argument("--n-theta", type=int, default=None)
    p_grid.add_argument("--n-omega", type=int, default=None)
    p_grid.add_argument("--flow-mode", choices=("auto", "plan_q30", "picard_tm40"), default="auto")
    p_grid.add_argument(
        "--action-mode",
        choices=("box_ibp", "per_m_ibp", "exact_enum", "hybrid", "interval", "per_m_interval", "exact"),
        default=None,
    )
    p_grid.add_argument("--n-substeps", type=int, default=None)
    p_grid.add_argument("--export-cert", type=Path, default=None)

    p_cert = sub.add_parser("verify-cert", help="Independently verify a certificate JSON.")
    p_cert.add_argument("spec_json", type=Path)
    p_cert.add_argument("cert_json", type=Path)
    p_cert.add_argument("--flow-mode", choices=("auto", "plan_q30", "picard_tm40"), default="auto")
    p_cert.add_argument(
        "--action-mode",
        choices=("box_ibp", "per_m_ibp", "exact_enum", "hybrid", "interval", "per_m_interval", "exact"),
        default=None,
    )
    p_cert.add_argument("--n-substeps", type=int, default=None)

    args = parser.parse_args(argv)
    spec_dict = json.loads(args.spec_json.read_text(encoding="utf-8"))

    if args.cmd == "check-grid":
        res = check_grid(
            spec_dict,
            args.n_theta,
            args.n_omega,
            flow_mode=args.flow_mode,
            action_mode=args.action_mode,
            n_substeps=args.n_substeps,
            include_transitions=args.export_cert is not None,
        )
        if args.export_cert is not None and res["ok"]:
            cert = export_certificate(spec_dict, res)
            args.export_cert.write_text(json.dumps(cert, indent=2), encoding="utf-8")
        summary = {
            k: v
            for k, v in res.items()
            if k not in ("good", "steps", "stay", "allowed_actions", "transitions_flat", "cell_mask_bytes", "allowed_mask_bytes")
        }
        print(json.dumps(summary, indent=2))
        return 0 if res["ok"] else 1

    cert_dict = json.loads(args.cert_json.read_text(encoding="utf-8"))
    ver = verify_certificate(
        spec_dict,
        cert_dict,
        flow_mode=args.flow_mode,
        action_mode=args.action_mode,
        n_substeps=args.n_substeps,
    )
    print(json.dumps(ver, indent=2))
    return 0 if ver["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
