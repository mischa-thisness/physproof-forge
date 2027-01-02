"""Independent Checker B for Round 9 SWING (`r9-swing-pendulum-v1`).

100% standalone pure-stdlib exact-arithmetic pendulum grid checker and
certificate verifier (zero imports from sibling modules, zero third-party
packages, zero floating-point trust in any verification decision).

Mathematical architecture (independent of center-Taylor + Gronwall methods):
  1. Exact rational (`fractions.Fraction`) trig-table verification using
     `PI_LO = 3141592/10^6`, `PI_HI = 3141593/10^6`, exact octant reduction,
     and alternating Taylor series with rigorous Lagrange remainder.
  2. Exact 40-bit dyadic integer interval arithmetic (`k / 2^40`, exact bit-shift
     outward rounding) + verified Picard-Lindelof a-priori continuous-time tube
     + 2x2 linear Taylor-Model (order-4 theta / order-3 omega integral Taylor
     expansion with exact MVT Jacobian propagation and re-centering) over
     substeps `h <= 1/20` for the differential inclusion:
       theta'(t) = omega(t),
       omega'(t) = sin(theta(t)) + u + d(t),  |d(t)| <= delta,  t in [0, dt].
  3. Exact Q4.11 integer network semantics with `smallest_index` tie-breaking,
     supporting fast exact integer interval + difference-logit bounding,
     per-trig-bin interval bounding, an exact exhaustive discrete-input oracle
     over all `(m, w_q)` in a cell, and a hybrid exact-refinement mode.
  4. Linear-time `O(N + E)` reverse-edge Kahn backward reachability (acyclic
     well-founded worst-case step ranking), greatest-fixed-point continuous-time
     stay-at-top invariant set, forward reachable tube from hanging still, and
     independent fail-closed certificate verification with structured violation
     codes.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

SCHEMA_SPEC = "r9-swing-pendulum-v1"
SCHEMA_CERT = "r9-swing-cert-v1"
SCHEMA_GRID_RESULT = "r9-swing-check-b-result-v1"
SCHEMA_CERT_VERIFY = "r9-swing-cert-verify-b-v1"

# Rigorous rational bounds on pi: 3.141592 < pi < 3.141593.
PI_LO_NUM = 3141592
PI_HI_NUM = 3141593
PI_DEN = 10**6
PI_LO = Fraction(PI_LO_NUM, PI_DEN)
PI_HI = Fraction(PI_HI_NUM, PI_DEN)

# Fixed-scale exact dyadic integer interval arithmetic: value = int_val / 2^40.
DYADIC_SHIFT = 40
DYADIC_SCALE = 1 << DYADIC_SHIFT
DYADIC_MASK = DYADIC_SCALE - 1
DYADIC_HALF = DYADIC_SCALE >> 1
DYADIC_SCALE_SQ_M1 = (DYADIC_SCALE * DYADIC_SCALE) - 1
DYADIC_SHIFT_2 = 2 * DYADIC_SHIFT

# Precomputed factorials for alternating Taylor trig enclosures (up to 13!).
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
    """Return True iff `x` is a true Python int (excluding bool)."""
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


PI_LO_D = _frac_floor_d(PI_LO)
PI_HI_D = _frac_ceil_d(PI_HI)
HALF_PI_LO_D = _frac_floor_d(PI_LO / 2)
HALF_PI_HI_D = _frac_ceil_d(PI_HI / 2)
HALF_PI_MID_D = (HALF_PI_LO_D + HALF_PI_HI_D) >> 1
TWO_PI_LO_D = _frac_floor_d(PI_LO * 2)
TWO_PI_HI_D = _frac_ceil_d(PI_HI * 2)
# 1.5 < pi/2 (~1.570796), ensuring cos(xi) > 0 on [0, 1.5].
_TRIG_REDUCED_LIMIT_D = (3 * DYADIC_SCALE) >> 1


# ---------------------------------------------------------------------------
# Section 1: Pure-Fraction Exact Trig Enclosure & Trig Table Verification
# ---------------------------------------------------------------------------


def _sin_cos_pos_frac(t: Fraction) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
    """Exact rational enclosure of (sin(t), cos(t)) for 0 <= t <= 1 (< pi/2).

    Uses alternating Taylor series with rigorous Lagrange remainder:
      sin(t): partial sum through -t^11/11! <= sin(t) <= partial sum through +t^9/9!
              (since cos(xi) >= 0 on [0, t] subset [0, pi/2])
      cos(t): partial sum through -t^10/10! <= cos(t) <= partial sum through +t^12/12!
    """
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

    # sin(t) = t - t^3/3! + t^5/5! - t^7/7! + t^9/9! - t^11/11! + cos(xi)*t^13/13!
    s_hi = t - t3 / _FACT[3] + t5 / _FACT[5] - t7 / _FACT[7] + t9 / _FACT[9]
    s_lo = s_hi - t11 / _FACT[11]
    if s_lo < 0:
        s_lo = Fraction(0)
    if s_hi > 1:
        s_hi = Fraction(1)

    # cos(t) = 1 - t^2/2! + t^4/4! - t^6/6! + t^8/8! - t^10/10! + cos(xi)*t^12/12!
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
    """Exact rational enclosure of (sin(alpha * pi), cos(alpha * pi)) for any rational alpha.

    Performs exact range reduction on `alpha` into [0, 1/4] BEFORE multiplying
    by `PI_LO` / `PI_HI`, keeping interval half-width <= 2.6e-7.
    """
    # Reduce alpha mod 2 into (-1, 1].
    k2 = _frac_floor((alpha + 1) / 2)
    a = alpha - 2 * k2  # a in [-1, 1)

    sin_sign = 1
    cos_sign = 1
    if a < 0:
        a = -a
        sin_sign = -1
    # Now a in [0, 1].
    if a > Fraction(1, 2):
        a = Fraction(1) - a
        cos_sign = -cos_sign
    # Now a in [0, 1/2].
    swap = False
    if a > Fraction(1, 4):
        a = Fraction(1, 2) - a
        swap = True
    # Now a in [0, 1/4], so a * PI_HI <= 0.7854 < 1 < pi/2.
    x_lo = a * PI_LO
    x_hi = a * PI_HI

    # On [0, pi/4], sin is increasing and cos is decreasing.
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


def build_exact_trig_table(m_trig: int = 1600, q_shift: int = 11) -> dict[str, Any]:
    """Build an exact Q-fixed trig table using pure rational arithmetic (zero floats)."""
    if not _is_strict_int(m_trig) or m_trig <= 0:
        raise ValueError("m_trig must be a positive int")
    if not _is_strict_int(q_shift) or q_shift < 1:
        raise ValueError("q_shift must be an int >= 1")
    q_scale = 1 << q_shift
    sin_tbl: list[int] = []
    cos_tbl: list[int] = []
    for m in range(m_trig):
        alpha = Fraction(-1) + Fraction(2 * m + 1, m_trig)
        (s_lo, s_hi), (c_lo, c_hi) = sincos_alpha_pi_frac(alpha)
        s_mid = (s_lo + s_hi) / 2
        c_mid = (c_lo + c_hi) / 2
        # Round-to-nearest integer in [-q_scale, q_scale].
        s_q = _frac_floor(s_mid * q_scale + Fraction(1, 2))
        c_q = _frac_floor(c_mid * q_scale + Fraction(1, 2))
        s_q = max(-q_scale, min(q_scale, s_q))
        c_q = max(-q_scale, min(q_scale, c_q))
        sin_tbl.append(s_q)
        cos_tbl.append(c_q)
    return {
        "m_trig": m_trig,
        "q_shift": q_shift,
        "sin": sin_tbl,
        "cos": cos_tbl,
    }


def verify_trig_table(spec_dict: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    """Independently verify every sin/cos entry in `spec_dict['trig_table']`.

    Tolerance: `Fraction(1, 2 * 2^q_shift) + Fraction(1, 100000)`
    (for `q_shift = 11`: `Fraction(1, 4096) + Fraction(1, 100000)`).
    Rejects if ANY single entry is non-int, out of [-2^q_shift, 2^q_shift],
    or outside tolerance of the true value for any pi in [PI_LO, PI_HI].
    """
    violations: list[dict[str, Any]] = []
    if not isinstance(spec_dict, dict):
        return False, [{"code": "SPEC_INVALID", "detail": "spec_dict must be a dict"}]

    model = spec_dict.get("model")
    trig = spec_dict.get("trig_table")
    if not isinstance(model, dict) or not isinstance(trig, dict):
        return False, [{"code": "SPEC_INVALID", "detail": "missing model or trig_table dict"}]

    m_trig = trig.get("m_trig")
    q_shift = trig.get("q_shift")
    if not _is_strict_int(m_trig) or m_trig <= 0:
        return False, [{"code": "TRIG_TABLE_INVALID", "detail": "trig_table.m_trig invalid"}]
    if not _is_strict_int(q_shift) or q_shift < 1:
        return False, [{"code": "TRIG_TABLE_INVALID", "detail": "trig_table.q_shift invalid"}]
    if model.get("m_trig") != m_trig or model.get("q_shift") != q_shift:
        return False, [
            {
                "code": "TRIG_TABLE_INVALID",
                "detail": "trig_table m_trig/q_shift disagrees with model",
            }
        ]

    sin_arr = trig.get("sin")
    cos_arr = trig.get("cos")
    if (
        not isinstance(sin_arr, list)
        or not isinstance(cos_arr, list)
        or len(sin_arr) != m_trig
        or len(cos_arr) != m_trig
    ):
        return False, [
            {
                "code": "TRIG_TABLE_INVALID",
                "detail": "trig_table sin/cos arrays must be lists of length m_trig",
            }
        ]

    q_scale = 1 << q_shift
    tol = Fraction(1, 2 * q_scale) + Fraction(1, 100000)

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

        # Sound check: |s_val - s_true| <= tol for ALL s_true in [s_lo, s_hi]
        # iff s_hi - tol <= s_val <= s_lo + tol.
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
# Section 2: Exact 40-bit Dyadic Integer Interval Arithmetic & Trig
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
    """Multiply arbitrary [a_lo, a_hi] by nonnegative [c_lo, c_hi] (0 <= c_lo <= c_hi)."""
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
    """Exact enclosure of [0, h] * [lo, hi] where h <= h_hi_d / 2^DYADIC_SHIFT."""
    out_lo = (lo * h_hi_d) >> DYADIC_SHIFT if lo < 0 else 0
    out_hi = (hi * h_hi_d + DYADIC_MASK) >> DYADIC_SHIFT if hi > 0 else 0
    return (out_lo, out_hi)


def _pt_sincos_pos_d(t_d: int) -> tuple[int, int, int, int]:
    """Return (s_lo, s_hi, c_lo, c_hi) in dyadic units for 0 <= t_d <= 1.5 * 2^40.

    Since 0 <= t <= 1.5 < pi/2, cos(xi) > 0 on [0, t], giving rigorous
    alternating Taylor bounds:
      s_lo = t - t^3/3! + t^5/5! - t^7/7!                     (rem +cos(xi)t^9/9! >= 0)
      s_hi = t - t^3/3! + t^5/5! - t^7/7! + t^9/9!            (rem -cos(xi)t^11/11! <= 0)
      c_lo = 1 - t^2/2! + t^4/4! - t^6/6! + t^8/8! - t^10/10! (rem +cos(xi)t^12/12! >= 0)
      c_hi = 1 - t^2/2! + t^4/4! - t^6/6! + t^8/8!            (rem -cos(xi)t^10/10! <= 0)
    """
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
    """Exact dyadic enclosure `(s_lo, s_hi, c_lo, c_hi)` of sin(x), cos(x) at x = x_d / 2^40."""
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
        # 1-Lipschitz MVT bound around midpoint r_m: |sin'| <= 1, |cos'| <= 1.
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
    """Exact dyadic enclosure `(s_lo, s_hi, c_lo, c_hi)` of sin and cos over [a_d, b_d]/2^40."""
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

    # Check all multiples m * (pi/2) that could intersect [a_d, b_d] for pi in [PI_LO, PI_HI].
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
# Section 3: Independent Verified Picard-Lindelof + 2x2 Linear Taylor-Model ODE
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OdeStepConstants:
    """Precomputed exact dyadic constants for `n_substeps` over `[0, dt]`."""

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
        # Ensure substep h <= 1/20 (gives exactly 4 substeps for dt = 1/5).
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
    """Verified Picard-Lindelof + 2x2 Linear Taylor-Model enclosure over [0, dt].

    Returns 8 dyadic ints:
      (end_th_lo, end_th_hi, end_om_lo, end_om_hi,
       tube_th_lo, tube_th_hi, tube_om_lo, tube_om_hi)
    where `(end_*)` rigorously encloses `(theta(dt), omega(dt))` and
    `(tube_*)` rigorously encloses `(theta(t), omega(t))` for ALL `t in [0, dt]`
    and ALL measurable disturbances `d(t) in [-delta, +delta]`.
    """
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

    # Initial 2x2 Taylor model: z_0 = m_0 + I * Delta_0 + 0, |Delta_0| <= (e_th, e_om).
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
        # 1. Current box enclosure B_k = m_k + |A_k|[-e, e] + R_k (0 in R_k => m_k in B_k).
        rad_th = ((abs(a00) * e_th + abs(a01) * e_om) + mk) >> sh
        rad_om = ((abs(a10) * e_th + abs(a11) * e_om) + mk) >> sh
        th_lo = m_th - rad_th + r_th_lo
        th_hi = m_th + rad_th + r_th_hi
        om_lo = m_om - rad_om + r_om_lo
        om_hi = m_om + rad_om + r_om_hi

        # 2. Verified Picard-Lindelof a-priori box on [0, h]:
        #    Base box X_0 uses |sin(theta)| <= 1 (unconditionally valid for all t in [0, h]).
        d_lo, d_hi = _mul_0_h_d(a0_acc_lo, a0_acc_hi, h_hi)
        t_om_lo = om_lo + d_lo
        t_om_hi = om_hi + d_hi
        d_lo, d_hi = _mul_0_h_d(t_om_lo, t_om_hi, h_hi)
        t_th_lo = th_lo + d_lo
        t_th_hi = th_hi + d_hi

        #    Two Knaster-Tarski Picard contractions; reuse iteration-2 trig enclosure
        #    for G_k because t_th_new subset t_th_old preserves enclosure validity.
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

        #    Update continuous-time inter-sample union tube.
        if t_th_lo < tube_th_lo:
            tube_th_lo = t_th_lo
        if t_th_hi > tube_th_hi:
            tube_th_hi = t_th_hi
        if t_om_lo < tube_om_lo:
            tube_om_lo = t_om_lo
        if t_om_hi > tube_om_hi:
            tube_om_hi = t_om_hi

        # 3. 2nd-derivative enclosure G_k of sin(theta(t)) on verified Picard tube:
        #    g = -sin(theta)*omega^2 + cos(theta)*(sin(theta) + u + d).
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

        # 4. Evaluate nominal Taylor flow Phi(m_th, m_om) at midpoint:
        #    Phi_th = m_th + h*m_om + (h^2/2)*(sin(m_th) + u) + (h^3/6)*cos(m_th)*m_om
        #    Phi_om = m_om + h*(sin(m_th) + u) + (h^2/2)*cos(m_th)*m_om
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

        # 5. Interval Jacobian J_k of Phi over B_k:
        #    Bound sin/cos(B_k) via 1-Lipschitz around m_th intersected with Picard tube
        #    (since B_k subset t_th and m_th in B_k).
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

        # Midpoint matrix M_k and radius matrix E_k.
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

        # 6. Linear matrix update A_{k+1} = round(M_k @ A_k) with exact rounding residual.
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

        # 7. Nonlinear Jacobian spread E_k @ |A_k| e.
        jac_err_0 = (E00 * rad_th + E01 * rad_om + mk) >> sh
        jac_err_1 = (E10 * rad_th + E11 * rad_om + mk) >> sh

        # 8. Propagated prior remainder J_k @ R_k.
        jr00_lo, jr00_hi = _iv_mul_d(j00_lo, j00_hi, r_th_lo, r_th_hi)
        jr01_lo, jr01_hi = _iv_mul_d(j01_lo, j01_hi, r_om_lo, r_om_hi)
        jr10_lo, jr10_hi = _iv_mul_d(j10_lo, j10_hi, r_th_lo, r_th_hi)
        jr11_lo, jr11_hi = _iv_mul_d(j11_lo, j11_hi, r_om_lo, r_om_hi)

        # 9. Combine remainders & re-center so 0 in R_{k+1}.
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

    # Final endpoint box at t = dt.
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
    """Convenience exact-Fraction wrapper around the verified Picard+Taylor-Model engine."""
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
# Section 4: Spec Parsing, Strict Validation & Canonical SHA-256
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedSpec:
    dt: Fraction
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
    rho_theta_q11: int
    rho_omega_q11: int
    rho_theta: Fraction
    sin_table: tuple[int, ...]
    cos_table: tuple[int, ...]
    dims: tuple[int, ...]
    layers_W: tuple[tuple[tuple[int, ...], ...], ...]
    layers_b: tuple[tuple[int, ...], ...]
    tie_break: str
    mirror_symmetric: bool


def canonical_spec_sha256(spec_dict: dict[str, Any]) -> str:
    """Deterministic SHA-256 digest of a `r9-swing-pendulum-v1` spec dict."""
    raw = json.dumps(spec_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _parse_pos_frac(model: dict[str, Any], prefix: str, allow_zero: bool = False) -> Fraction:
    num = model.get(f"{prefix}_num")
    den = model.get(f"{prefix}_den")
    if not _is_strict_int(num) or not _is_strict_int(den) or den <= 0:
        raise ValueError(f"model.{prefix}_num/_den must be ints with den > 0")
    val = Fraction(num, den)
    if allow_zero:
        if val < 0:
            raise ValueError(f"model.{prefix} must be >= 0")
    else:
        if val <= 0:
            raise ValueError(f"model.{prefix} must be > 0")
    return val


def parse_and_validate_spec(
    spec_dict: dict[str, Any],
    *,
    check_trig: bool = True,
) -> tuple[ParsedSpec | None, bool, list[dict[str, Any]]]:
    """Validate spec structure, integer types, network shapes, and trig table."""
    if not isinstance(spec_dict, dict):
        return None, False, [{"code": "SPEC_INVALID", "detail": "spec_dict must be a dict"}]
    if spec_dict.get("schema") != SCHEMA_SPEC:
        return None, False, [
            {
                "code": "SPEC_SCHEMA_INVALID",
                "detail": f"expected schema {SCHEMA_SPEC!r}, got {spec_dict.get('schema')!r}",
            }
        ]

    model = spec_dict.get("model")
    trig = spec_dict.get("trig_table")
    net = spec_dict.get("network")
    if not isinstance(model, dict) or not isinstance(trig, dict) or not isinstance(net, dict):
        return None, False, [
            {"code": "SPEC_INVALID", "detail": "model, trig_table, and network must be dicts"}
        ]

    try:
        dt = _parse_pos_frac(model, "dt")
        u_scale = _parse_pos_frac(model, "u_scale")
        w_max = _parse_pos_frac(model, "w_max")
        goal_theta = _parse_pos_frac(model, "goal_theta")
        goal_omega = _parse_pos_frac(model, "goal_omega")
        stay_theta = _parse_pos_frac(model, "stay_theta")
        stay_omega = _parse_pos_frac(model, "stay_omega")
        start_theta = _parse_pos_frac(model, "start_theta")
        start_omega = _parse_pos_frac(model, "start_omega")
        delta = _parse_pos_frac(model, "delta", allow_zero=True)
    except ValueError as exc:
        return None, False, [{"code": "SPEC_INVALID", "detail": str(exc)}]

    if stay_theta < goal_theta or stay_omega < goal_omega:
        return None, False, [
            {"code": "SPEC_INVALID", "detail": "stay box must contain goal box"}
        ]
    if stay_theta >= PI_LO:
        return None, False, [
            {"code": "SPEC_INVALID", "detail": "stay_theta must be strictly less than PI_LO"}
        ]
    if stay_omega > w_max:
        return None, False, [
            {"code": "SPEC_INVALID", "detail": "stay_omega must be <= w_max"}
        ]

    torques_num_raw = model.get("torques_num")
    if (
        not isinstance(torques_num_raw, list)
        or len(torques_num_raw) == 0
        or not all(_is_strict_int(t) for t in torques_num_raw)
    ):
        return None, False, [
            {"code": "SPEC_INVALID", "detail": "model.torques_num must be non-empty list[int]"}
        ]
    torques_num = tuple(torques_num_raw)
    torques = tuple(Fraction(t) * u_scale for t in torques_num)

    q_shift = model.get("q_shift")
    m_trig = model.get("m_trig")
    rho_theta_q11 = model.get("rho_theta_q11")
    rho_omega_q11 = model.get("rho_omega_q11")
    if not _is_strict_int(q_shift) or q_shift < 1 or q_shift > 30:
        return None, False, [{"code": "SPEC_INVALID", "detail": "model.q_shift invalid"}]
    if not _is_strict_int(m_trig) or m_trig <= 0:
        return None, False, [{"code": "SPEC_INVALID", "detail": "model.m_trig invalid"}]
    if not _is_strict_int(rho_theta_q11) or rho_theta_q11 < 0:
        return None, False, [{"code": "SPEC_INVALID", "detail": "model.rho_theta_q11 invalid"}]
    if not _is_strict_int(rho_omega_q11) or rho_omega_q11 < 0:
        return None, False, [{"code": "SPEC_INVALID", "detail": "model.rho_omega_q11 invalid"}]

    # Network validation.
    if net.get("q_shift") != q_shift:
        return None, False, [
            {"code": "NETWORK_INVALID", "detail": "network.q_shift disagrees with model.q_shift"}
        ]
    tie_break = net.get("tie_break")
    if tie_break != "smallest_index":
        return None, False, [
            {
                "code": "NETWORK_INVALID",
                "detail": f"unsupported tie_break {tie_break!r}; expected 'smallest_index'",
            }
        ]
    mirror_symmetric = net.get("mirror_symmetric", False)
    if not isinstance(mirror_symmetric, bool):
        return None, False, [
            {"code": "NETWORK_INVALID", "detail": "network.mirror_symmetric must be bool"}
        ]

    dims_raw = net.get("dims")
    layers_raw = net.get("layers")
    if (
        not isinstance(dims_raw, list)
        or len(dims_raw) < 2
        or not all(_is_strict_int(d) and d > 0 for d in dims_raw)
    ):
        return None, False, [
            {"code": "NETWORK_INVALID", "detail": "network.dims must be list of >= 2 positive ints"}
        ]
    if dims_raw[0] != 3:
        return None, False, [
            {"code": "NETWORK_INVALID", "detail": f"network.dims[0] must be 3, got {dims_raw[0]}"}
        ]
    if dims_raw[-1] != len(torques_num):
        return None, False, [
            {
                "code": "NETWORK_INVALID",
                "detail": f"network.dims[-1]={dims_raw[-1]} != len(torques_num)={len(torques_num)}",
            }
        ]
    if not isinstance(layers_raw, list) or len(layers_raw) != len(dims_raw) - 1:
        return None, False, [
            {"code": "NETWORK_INVALID", "detail": "network.layers length must equal len(dims)-1"}
        ]

    layers_W: list[tuple[tuple[int, ...], ...]] = []
    layers_b: list[tuple[int, ...]] = []
    for li, layer in enumerate(layers_raw):
        if not isinstance(layer, dict):
            return None, False, [
                {"code": "NETWORK_INVALID", "detail": f"layer {li} must be a dict"}
            ]
        W = layer.get("W")
        b = layer.get("b")
        n_in = dims_raw[li]
        n_out = dims_raw[li + 1]
        if not isinstance(W, list) or len(W) != n_out:
            return None, False, [
                {"code": "NETWORK_INVALID", "detail": f"layer {li} W row count != {n_out}"}
            ]
        if not isinstance(b, list) or len(b) != n_out or not all(_is_strict_int(v) for v in b):
            return None, False, [
                {"code": "NETWORK_INVALID", "detail": f"layer {li} b must be list[{n_out}] of ints"}
            ]
        parsed_rows: list[tuple[int, ...]] = []
        for r, row in enumerate(W):
            if not isinstance(row, list) or len(row) != n_in or not all(_is_strict_int(v) for v in row):
                return None, False, [
                    {
                        "code": "NETWORK_INVALID",
                        "detail": f"layer {li} W[{r}] must be list[{n_in}] of ints",
                    }
                ]
            parsed_rows.append(tuple(row))
        layers_W.append(tuple(parsed_rows))
        layers_b.append(tuple(b))

    trig_ok = True
    trig_violations: list[dict[str, Any]] = []
    if check_trig:
        trig_ok, trig_violations = verify_trig_table(spec_dict)
        if not trig_ok:
            return None, False, trig_violations
    else:
        if (
            trig.get("m_trig") != m_trig
            or trig.get("q_shift") != q_shift
            or not isinstance(trig.get("sin"), list)
            or not isinstance(trig.get("cos"), list)
            or len(trig["sin"]) != m_trig
            or len(trig["cos"]) != m_trig
        ):
            return None, False, [{"code": "TRIG_TABLE_INVALID", "detail": "trig_table malformed"}]

    q_scale = 1 << q_shift
    parsed = ParsedSpec(
        dt=dt,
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
        rho_theta_q11=rho_theta_q11,
        rho_omega_q11=rho_omega_q11,
        rho_theta=Fraction(rho_theta_q11, q_scale),
        sin_table=tuple(trig["sin"]),
        cos_table=tuple(trig["cos"]),
        dims=tuple(dims_raw),
        layers_W=tuple(layers_W),
        layers_b=tuple(layers_b),
        tie_break=tie_break,
        mirror_symmetric=mirror_symmetric,
    )
    return parsed, trig_ok, []


# ---------------------------------------------------------------------------
# Section 5: Exact Q4.11 Network Semantics & Independent Action-Set Bounder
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
    """Precomputed exact integer network interval/difference-logit bounder + discrete oracle."""

    def __init__(self, spec: ParsedSpec) -> None:
        self.spec = spec
        self.q = spec.q_shift
        self.n_layers = len(spec.layers_W)
        self.n_actions = spec.dims[-1]

        # Precompute layer-0 sin/cos + bias contribution for each trig index m in 0..m_trig-1.
        W0 = spec.layers_W[0]
        b0 = spec.layers_b[0]
        h0 = len(W0)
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

        # Precompute shifted biases for layers 1..L-1.
        self.shifted_b: tuple[tuple[int, ...], ...] = tuple(
            tuple(v << q for v in spec.layers_b[li]) for li in range(self.n_layers)
        )

        # Precompute exact output difference rows (W_out[p] - W_out[k], (b_out[p] - b_out[k]) << q).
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

    def _actions_from_penultimate(self, z_lo: list[int], z_hi: list[int]) -> tuple[int, ...]:
        """Exact output interval + difference-logit pruning with `smallest_index` tie-break."""
        W_out = self.spec.layers_W[-1]
        sb_out = self.shifted_b[-1]
        n_act = self.n_actions
        d_in = len(z_lo)

        # Stage 1: fast per-action logit bounds [y_lo[k], y_hi[k]].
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

        # Quick elimination against the strongest lower bound.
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
            # If best_p beats k strictly (or ties with best_p < k), k is impossible.
            if best_p < k:
                if best_lo >= y_hi[k]:
                    continue
            else:
                if best_lo > y_hi[k]:
                    continue
            candidates.append(k)

        if len(candidates) <= 1:
            return tuple(candidates)

        # Stage 2: sharper exact difference-logit lower bounds lb(y_p - y_k) across all pairs.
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

    def _actions_from_layer0_base(
        self,
        base_lo: list[int] | tuple[int, ...],
        base_hi: list[int] | tuple[int, ...],
        w_lo: int,
        w_hi: int,
    ) -> tuple[int, ...]:
        """Exact integer interval propagation from layer-0 base bounds + `w_q in [w_lo, w_hi]`."""
        q = self.q
        w0_om = self.w0_omega
        h0 = len(w0_om)

        if self.n_layers == 1:
            # Direct linear layer [3, n_actions]: evaluate difference rows on exact box.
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

        # Layer 0 (hidden + ReLU).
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

        # Remaining hidden layers 1 .. n_layers - 2.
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

    def actions_interval_box(
        self,
        base_lo: list[int],
        base_hi: list[int],
        w_lo: int,
        w_hi: int,
    ) -> tuple[int, ...]:
        """Fast single-box exact integer interval + difference-logit bounder."""
        return self._actions_from_layer0_base(base_lo, base_hi, w_lo, w_hi)

    def actions_per_m_interval(
        self,
        m_indices: tuple[int, ...],
        w_lo: int,
        w_hi: int,
    ) -> tuple[int, ...]:
        """Tighter per-trig-bin exact integer interval + difference-logit union."""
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
        """Exact exhaustive discrete-input oracle over EVERY `(m, w_q)` in the cell."""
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
    ) -> tuple[int, ...]:
        """Compute sound allowed actions in cell using chosen exact mode."""
        if mode == "interval":
            return self.actions_interval_box(base_lo, base_hi, w_lo, w_hi)
        if mode == "per_m_interval":
            return self.actions_per_m_interval(m_indices, w_lo, w_hi)
        if mode == "exact":
            return self.actions_exact_discrete(m_indices, w_lo, w_hi)
        if mode == "hybrid":
            acts = self.actions_interval_box(base_lo, base_hi, w_lo, w_hi)
            if len(acts) <= 1:
                return acts
            # Refine with per-m exact integer intervals first.
            acts = self.actions_per_m_interval(m_indices, w_lo, w_hi)
            if len(acts) <= 1:
                return acts
            # If discrete input set is small, run exact exhaustive oracle for sharpest set.
            if len(m_indices) * (w_hi - w_lo + 1) <= exact_enum_threshold:
                return self.actions_exact_discrete(m_indices, w_lo, w_hi)
            return acts
        raise ValueError(f"Unknown action_mode {mode!r}")


# ---------------------------------------------------------------------------
# Section 6: Exact Grid Geometry, Sensor Bins & Cyclic Wrap-Around Mapping
# ---------------------------------------------------------------------------


def cell_theta_alpha(i: int, n_theta: int) -> tuple[Fraction, Fraction]:
    """Exact rational coefficients `(alpha_lo, alpha_hi)` where theta = alpha * pi."""
    return (Fraction(-1) + Fraction(2 * i, n_theta), Fraction(-1) + Fraction(2 * (i + 1), n_theta))


def cell_theta_box_d(i: int, n_theta: int) -> tuple[int, int]:
    """Outward-rounded dyadic radian box `[th_lo_d, th_hi_d]` for theta-cell `i`."""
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
    """All cyclic trig-table indices `m` touching `[theta_lo - rho_theta, theta_hi + rho_theta]`.

    Uses exact rational arithmetic with outward `PI_LO` in the denominator of
    `rho_theta / (2*pi)` so the index interval strictly encloses the true
    perturbed angle interval whenever `rho_theta > 0`.
    """
    m_trig = spec.m_trig
    # Unperturbed normalized bin coordinate u in [i*m_trig/n_theta, (i+1)*m_trig/n_theta].
    u_base_lo = Fraction(i * m_trig, n_theta)
    u_base_hi = Fraction((i + 1) * m_trig, n_theta)
    if spec.rho_theta > 0:
        pad = (spec.rho_theta * m_trig) / (2 * PI_LO)
        u_min = u_base_lo - pad
        u_max = u_base_hi + pad
        # Since PI_LO < pi strictly and rho_theta > 0, u_min < u_true < u_max strictly.
        m_lo = _frac_floor(u_min)
        m_hi = _frac_ceil(u_max) - 1
    else:
        # Zero sensor noise: closed cell [u_base_lo, u_base_hi].
        m_lo = _frac_floor(u_base_lo)
        m_hi = _frac_floor(u_base_hi)
        if u_base_lo.denominator == 1:
            # Exact boundary could tie-break to m_lo - 1 under nearest-center lookup.
            m_lo -= 1
    if m_hi - m_lo + 1 >= m_trig:
        return tuple(range(m_trig))
    return tuple(sorted({m % m_trig for m in range(m_lo, m_hi + 1)}))


def omega_q_range_for_cell(spec: ParsedSpec, j: int, n_omega: int) -> tuple[int, int]:
    """Exact integer range `[w_lo, w_hi]` clamped to `[-Q, Q]` for omega in cell `j` +- rho_omega.

    Outward floor/ceil covers every possible ADC quantization convention
    (round-to-nearest, floor, ceil, truncation) simultaneously.
    """
    Q = spec.q_scale
    rho = spec.rho_omega_q11
    # r_lo = -Q + (2*Q*j) / n_omega, r_hi = -Q + (2*Q*(j+1)) / n_omega
    r_lo_floor = -Q + (2 * Q * j) // n_omega
    r_hi_ceil = -Q + (2 * Q * (j + 1) + n_omega - 1) // n_omega
    w_lo = max(-Q, r_lo_floor - rho)
    w_hi = min(Q, r_hi_ceil + rho)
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
    """Map dyadic endpoint box to `(in_bounds, i_lo_unwrapped, i_hi_unwrapped, j_lo, j_hi)`.

    - `in_bounds` is False iff `[end_om_lo, end_om_hi]` exits `[-w_max, +w_max]`.
    - `i_lo_unwrapped .. i_hi_unwrapped` are unwrapped cyclic indices; target
      theta cells are `{(k % n_theta) for k in range(i_lo, i_hi + 1)}` (or all
      `0..n_theta-1` if `i_hi - i_lo + 1 >= n_theta`).
    """
    w_n = w_max.numerator
    w_d = w_max.denominator
    sc = DYADIC_SCALE

    # Exact integer out-of-bounds check on omega.
    if end_om_lo_d * w_d < -w_n * sc or end_om_hi_d * w_d > w_n * sc:
        return (False, 0, -1, 0, -1)

    # Exact omega cell indices.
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

    # Exact unwrapped cyclic theta cell indices using outward [PI_LO, PI_HI].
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
    """Exact integer check that continuous-time tube stays in `[-stay_theta, stay_theta] x [-stay_omega, stay_omega]`."""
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
    """Compute exact inner/outer cell sets for start, goal, and stay regions.

    Soundness directions:
      - `goal_inner`, `stay_inner`: INNER (PI_HI, guaranteed wholly inside box).
      - `goal_outer`, `start_outer`: OUTER (PI_LO, covers every cell touching box).
    """
    th_goal_in = [False] * n_theta
    th_goal_out = [False] * n_theta
    th_stay_in = [False] * n_theta
    th_start_out = [False] * n_theta

    for i in range(n_theta):
        a_lo, a_hi = cell_theta_alpha(i, n_theta)
        max_abs_a = max(abs(a_lo), abs(a_hi))
        # Inner bounds (conservative with PI_HI).
        if max_abs_a * PI_HI <= spec.goal_theta:
            th_goal_in[i] = True
        if max_abs_a * PI_HI <= spec.stay_theta:
            th_stay_in[i] = True
        # Outer bound for goal box [-goal_theta, +goal_theta].
        th_lo_out = a_lo * (PI_HI if a_lo < 0 else PI_LO)
        th_hi_out = a_hi * (PI_HI if a_hi > 0 else PI_LO)
        if th_lo_out <= spec.goal_theta and th_hi_out >= -spec.goal_theta:
            th_goal_out[i] = True
        # Outer bound for hanging-still start box around theta = +-pi (PI_LO outward).
        dist_neg_pi_min = Fraction(2 * i, n_theta) * PI_LO
        dist_pos_pi_min = Fraction(2 * (n_theta - 1 - i), n_theta) * PI_LO
        if dist_neg_pi_min <= spec.start_theta or dist_pos_pi_min <= spec.start_theta:
            th_start_out[i] = True

    om_goal_in = [False] * n_omega
    om_goal_out = [False] * n_omega
    om_stay_in = [False] * n_omega
    om_start_out = [False] * n_omega

    for j in range(n_omega):
        o_lo, o_hi = cell_omega_box_frac(j, n_omega, spec.w_max)
        max_abs_o = max(abs(o_lo), abs(o_hi))
        if max_abs_o <= spec.goal_omega:
            om_goal_in[j] = True
        if max_abs_o <= spec.stay_omega:
            om_stay_in[j] = True
        if o_lo <= spec.goal_omega and o_hi >= -spec.goal_omega:
            om_goal_out[j] = True
        if o_lo <= spec.start_omega and o_hi >= -spec.start_omega:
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


# ---------------------------------------------------------------------------
# Section 7: Full Grid Checker (`check_grid`)
# ---------------------------------------------------------------------------


def check_grid(
    spec_dict: dict[str, Any],
    n_theta: int,
    n_omega: int,
    *,
    action_mode: str = "hybrid",
    n_substeps: int | None = None,
    exact_enum_threshold: int = 256,
    include_transitions: bool = True,
) -> dict[str, Any]:
    """Run independent Checker B over an `(n_theta, n_omega)` pendulum state grid."""
    t0 = time.perf_counter()
    if not _is_strict_int(n_theta) or n_theta <= 0 or not _is_strict_int(n_omega) or n_omega <= 0:
        raise ValueError("n_theta and n_omega must be positive ints")

    spec, trig_ok, spec_violations = parse_and_validate_spec(spec_dict, check_trig=True)
    spec_digest = canonical_spec_sha256(spec_dict) if isinstance(spec_dict, dict) else ""
    total_cells = n_theta * n_omega

    if spec is None or not trig_ok:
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
            "action_mode": action_mode,
            "n_substeps": n_substeps,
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
            "reachable_from_start_count": 0,
            "reachable_from_start_in_bounds": False,
            "reachable_from_start_all_good": False,
            "reachable_from_start_all_good_or_stay": False,
            "reachable_to_goal_count": 0,
            "reachable_to_goal_all_good": False,
            "cell_digest_sha256": "",
            "stats": {"elapsed_s": time.perf_counter() - t0},
        }

    ode_c = build_ode_constants(spec.dt, spec.delta, spec.torques, n_substeps=n_substeps)
    bounder = NetworkBounder(spec)
    regions = classify_grid_regions(spec, n_theta, n_omega)
    goal_inner = regions["goal_inner"]
    goal_outer = regions["goal_outer"]
    stay_inner = regions["stay_inner"]
    start_outer = regions["start_outer"]

    # Precompute per-i and per-j geometry and sensor ranges.
    theta_boxes = [cell_theta_box_d(i, n_theta) for i in range(n_theta)]
    omega_boxes = [cell_omega_box_d(j, n_omega, spec.w_max) for j in range(n_omega)]
    m_bins_by_i = [trig_bins_for_theta_cell(spec, i, n_theta) for i in range(n_theta)]
    base_bounds_by_i = [bounder.layer0_base_bounds(m_bins_by_i[i]) for i in range(n_theta)]
    w_ranges_by_j = [omega_q_range_for_cell(spec, j, n_omega) for j in range(n_omega)]

    # Flat cell arrays indexed by idx = i * n_omega + j.
    allowed_flat: list[tuple[int, ...]] = [()] * total_cells
    # Per-cell transition records: list of (k, in_bounds, i_lo, i_hi, j_lo, j_hi, inter_stay)
    trans_flat: list[tuple[tuple[int, bool, int, int, int, int, bool], ...]] = [()] * total_cells
    in_bounds_flat: list[bool] = [True] * total_cells
    inter_stay_flat: list[bool] = [False] * total_cells

    # Reverse adjacency for backward reachability & forward successors for stay/start BFS.
    succ_flat: list[tuple[int, ...]] = [()] * total_cells
    rev_adj: list[list[int]] = [[] for _ in range(total_cells)]

    goal_inner_flat = {i * n_omega + j for (i, j) in goal_inner}
    stay_inner_flat = {i * n_omega + j for (i, j) in stay_inner}

    multi_action_cells = 0
    total_ode_evals = 0
    oob_transitions = 0

    u_bounds = ode_c.u_bounds_d
    ud_bounds = ode_c.ud_bounds_d
    w_max = spec.w_max
    stay_th = spec.stay_theta
    stay_om = spec.stay_omega

    for i in range(n_theta):
        th_lo_d, th_hi_d = theta_boxes[i]
        m_bins = m_bins_by_i[i]
        b_lo, b_hi = base_bounds_by_i[i]
        row_off = i * n_omega
        for j in range(n_omega):
            idx = row_off + j
            w_lo, w_hi = w_ranges_by_j[j]
            acts = bounder.allowed_actions(
                m_bins,
                b_lo,
                b_hi,
                w_lo,
                w_hi,
                mode=action_mode,
                exact_enum_threshold=exact_enum_threshold,
            )
            allowed_flat[idx] = acts
            if len(acts) > 1:
                multi_action_cells += 1

            om_lo_d, om_hi_d = omega_boxes[j]
            cell_all_ib = len(acts) > 0
            cell_in_stay_inner = idx in stay_inner_flat
            cell_inter_stay = cell_in_stay_inner and cell_all_ib
            cell_succs: set[int] = set()
            t_list: list[tuple[int, bool, int, int, int, int, bool]] = []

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

    # 3. Forward reachable tubes from hanging-still start_outer:
    #    (a) infinite-horizon reachable set `visited_start`
    #    (b) pre-goal swing-up tube `visited_to_goal` (stopping expansion at goal_inner)
    start_flat = sorted(i * n_omega + j for (i, j) in start_outer)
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

    # 4. Stream deterministic canonical cell_digest_sha256 & build 2D outputs.
    hasher = hashlib.sha256()
    hasher.update(f"{SCHEMA_GRID_RESULT}|{spec_digest}|{n_theta}|{n_omega}\n".encode("ascii"))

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
            # Compact deterministic line per cell for SHA-256 digest.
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

    start_box_all_good = len(start_flat) > 0 and all(steps_flat[idx] is not None for idx in start_flat)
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
        "action_mode": action_mode,
        "n_substeps": ode_c.n_substeps,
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
        "reachable_from_start_count": len(visited_start),
        "reachable_from_start_in_bounds": reachable_in_bounds,
        "reachable_from_start_all_good": reachable_all_good,
        "reachable_from_start_all_good_or_stay": reachable_all_good_or_stay,
        "reachable_to_goal_count": len(visited_to_goal),
        "reachable_to_goal_all_good": reachable_to_goal_all_good,
        "cell_digest_sha256": cell_digest,
        "stats": {
            "elapsed_s": time.perf_counter() - t0,
            "multi_action_cells": multi_action_cells,
            "total_ode_evals": total_ode_evals,
            "oob_transitions": oob_transitions,
        },
    }
    if include_transitions:
        result["transitions_flat"] = trans_flat
    return result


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
        "start_box_all_good": bool(grid_result["start_box_all_good"]),
        "stay_invariant_covers_goal": bool(grid_result["stay_invariant_covers_goal"]),
        "cell_digest_sha256": grid_result["cell_digest_sha256"],
        "cells": cells,
    }


def _extract_claimed_targets(
    t_obj: dict[str, Any],
    n_theta: int,
    n_omega: int,
) -> tuple[bool, set[tuple[int, int]] | None, str | None]:
    """Parse claimed transition target cells from flexible certificate encodings."""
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
    """Detect whether transitioning `src_i -> dst_i` crosses the +/-pi seam."""
    return abs(dst_i - src_i) > (n_theta // 2)


def verify_certificate(
    spec_dict: dict[str, Any],
    cert_dict: dict[str, Any],
    *,
    action_mode: str = "hybrid",
    n_substeps: int | None = None,
    exact_enum_threshold: int = 256,
    require_start_box: bool | None = None,
    require_stay_covers_goal: bool | None = None,
) -> dict[str, Any]:
    """Independently verify every claim in `cert_dict` against `spec_dict`.

    Never trusts `cert_dict`'s action sets, transition boxes, ranks, stay flags,
    or hashes. Re-checks the full trig table, exact Q4.11 network actions,
    Picard+Taylor-Model ODE transitions (including cyclic +/-pi wrap-around and
    continuous-time inter-sample stay bounds), well-founded strict rank
    decrease (rejecting every self-loop and cycle), and start/goal coverage.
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
            "checked_cells": 0,
            "checked_transitions": 0,
            "stay_cells_verified": 0,
            "ranked_cells_verified": 0,
            "violation_codes": sorted({v["code"] for v in violations}),
            "violations": violations,
        }

    if not isinstance(cert_dict, dict):
        add_v("CERT_SCHEMA_INVALID", "cert_dict must be a dict")
        return {
            "schema": SCHEMA_CERT_VERIFY,
            "checker": "exact_check_b",
            "ok": False,
            "trig_table_ok": True,
            "spec_sha256": spec_digest,
            "checked_cells": 0,
            "checked_transitions": 0,
            "stay_cells_verified": 0,
            "ranked_cells_verified": 0,
            "violation_codes": sorted({v["code"] for v in violations}),
            "violations": violations,
        }

    # Check spec_sha256 if present (do NOT abort early — still check weights/actions/ODE!).
    if "spec_sha256" in cert_dict and cert_dict["spec_sha256"] is not None:
        if cert_dict["spec_sha256"] != spec_digest:
            add_v(
                "SPEC_SHA256_MISMATCH",
                f"cert spec_sha256 {cert_dict['spec_sha256']!r} != actual {spec_digest!r}",
            )

    n_theta = cert_dict.get("n_theta")
    n_omega = cert_dict.get("n_omega")
    if not _is_strict_int(n_theta) or n_theta <= 0 or not _is_strict_int(n_omega) or n_omega <= 0:
        add_v("CERT_SCHEMA_INVALID", "cert n_theta and n_omega must be positive ints")
        return {
            "schema": SCHEMA_CERT_VERIFY,
            "checker": "exact_check_b",
            "ok": False,
            "trig_table_ok": True,
            "spec_sha256": spec_digest,
            "checked_cells": 0,
            "checked_transitions": 0,
            "stay_cells_verified": 0,
            "ranked_cells_verified": 0,
            "violation_codes": sorted({v["code"] for v in violations}),
            "violations": violations,
        }

    raw_cells = cert_dict.get("cells")
    if not isinstance(raw_cells, list) or len(raw_cells) == 0:
        add_v("CERT_SCHEMA_INVALID", "cert.cells must be a non-empty list")
        return {
            "schema": SCHEMA_CERT_VERIFY,
            "checker": "exact_check_b",
            "ok": False,
            "trig_table_ok": True,
            "spec_sha256": spec_digest,
            "checked_cells": 0,
            "checked_transitions": 0,
            "stay_cells_verified": 0,
            "ranked_cells_verified": 0,
            "violation_codes": sorted({v["code"] for v in violations}),
            "violations": violations,
        }

    # Index all claimed cells and check duplicates / index validity.
    cell_map: dict[tuple[int, int], dict[str, Any]] = {}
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

    ode_c = build_ode_constants(spec.dt, spec.delta, spec.torques, n_substeps=n_substeps)
    bounder = NetworkBounder(spec)
    regions = classify_grid_regions(spec, n_theta, n_omega)
    goal_inner = regions["goal_inner"]
    goal_outer = regions["goal_outer"]
    stay_inner = regions["stay_inner"]
    start_outer = regions["start_outer"]

    # Determine whether start_box and stay_covers_goal are required.
    req_start = (
        require_start_box
        if require_start_box is not None
        else bool(cert_dict.get("start_box_all_good", False))
    )
    req_stay_goal = (
        require_stay_covers_goal
        if require_stay_covers_goal is not None
        else bool(cert_dict.get("stay_invariant_covers_goal", False))
    )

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

    # Caches for per-i and per-j geometry/sensor ranges.
    theta_box_cache: dict[int, tuple[int, int]] = {}
    omega_box_cache: dict[int, tuple[int, int]] = {}
    m_bins_cache: dict[int, tuple[int, ...]] = {}
    base_bounds_cache: dict[int, tuple[list[int], list[int]]] = {}
    w_range_cache: dict[int, tuple[int, int]] = {}

    n_actions = spec.dims[-1]
    checked_transitions = 0
    stay_cells_verified = 0
    ranked_cells_verified = 0

    for (ci, cj), c_obj in sorted(cell_map.items()):
        # Validate rank & in_stay field types.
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

        # Independently compute actual allowed actions from spec_dict['network'].
        if ci not in m_bins_cache:
            m_bins_cache[ci] = trig_bins_for_theta_cell(spec, ci, n_theta)
            base_bounds_cache[ci] = bounder.layer0_base_bounds(m_bins_cache[ci])
            theta_box_cache[ci] = cell_theta_box_d(ci, n_theta)
        if cj not in w_range_cache:
            w_range_cache[cj] = omega_q_range_for_cell(spec, cj, n_omega)
            omega_box_cache[cj] = cell_omega_box_d(cj, n_omega, spec.w_max)

        b_lo, b_hi = base_bounds_cache[ci]
        w_lo, w_hi = w_range_cache[cj]
        actual_actions = set(
            bounder.allowed_actions(
                m_bins_cache[ci],
                b_lo,
                b_hi,
                w_lo,
                w_hi,
                mode=action_mode,
                exact_enum_threshold=exact_enum_threshold,
            )
        )

        # Validate claimed actions (if present); refine with exact discrete oracle on
        # any disagreement so valid tighter certificates (e.g. CROWN) are never falsely
        # rejected while genuine missing actions are always caught.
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
                if actual_actions - claimed_actions and action_mode != "exact":
                    actual_actions = set(
                        bounder.actions_exact_discrete(m_bins_cache[ci], w_lo, w_hi)
                    )
                missing_acts = sorted(actual_actions - claimed_actions)
                if missing_acts:
                    add_v(
                        "MISSING_ALLOWED_ACTION",
                        f"cell {(ci, cj)} omits network-reachable actions {missing_acts} "
                        f"(claimed={sorted(claimed_actions)}, actual={sorted(actual_actions)})",
                        cell=[ci, cj],
                        missing_actions=missing_acts,
                    )

        # Check every actual action (plus any extra claimed action if transitions given).
        claimed_trans = c_obj.get("transitions")
        if claimed_trans is not None and not isinstance(claimed_trans, dict):
            add_v(
                "CERT_SCHEMA_INVALID",
                f"cell {(ci, cj)} transitions must be a dict",
                cell=[ci, cj],
            )
            claimed_trans = None

        th_lo_d, th_hi_d = theta_box_cache[ci]
        om_lo_d, om_hi_d = omega_box_cache[cj]

        cell_rank_ok = rank is not None
        cell_stay_ok = in_stay

        actions_to_check = sorted(actual_actions)
        for k in actions_to_check:
            checked_transitions += 1
            u_lo, u_hi = ode_c.u_bounds_d[k]
            ud_lo, ud_hi = ode_c.ud_bounds_d[k]
            et_lo, et_hi, eo_lo, eo_hi, tt_lo, tt_hi, to_lo, to_hi = enclose_ode_step_d(
                th_lo_d, th_hi_d, om_lo_d, om_hi_d, u_lo, u_hi, ud_lo, ud_hi, ode_c
            )
            ib, ti_lo, ti_hi, tj_lo, tj_hi = map_endpoint_box_to_cells(
                et_lo, et_hi, eo_lo, eo_hi, n_theta, n_omega, spec.w_max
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

            # Check claimed transition targets (if provided in cert).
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

            # Check strict rank decrease for non-goal ranked cells.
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

            # Check continuous-time inter-sample stay invariance.
            if in_stay:
                if not tube_in_stay_box(tt_lo, tt_hi, to_lo, to_hi, spec.stay_theta, spec.stay_omega):
                    add_v(
                        "INTER_SAMPLE_STAY_VIOLATION",
                        f"cell {(ci, cj)} action {k} inter-sample tube exits stay box "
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
    p_grid.add_argument("--n-theta", type=int, required=True)
    p_grid.add_argument("--n-omega", type=int, required=True)
    p_grid.add_argument(
        "--action-mode",
        choices=("hybrid", "interval", "per_m_interval", "exact"),
        default="hybrid",
    )
    p_grid.add_argument("--n-substeps", type=int, default=None)
    p_grid.add_argument("--export-cert", type=Path, default=None)

    p_cert = sub.add_parser("verify-cert", help="Independently verify a certificate JSON.")
    p_cert.add_argument("spec_json", type=Path)
    p_cert.add_argument("cert_json", type=Path)
    p_cert.add_argument(
        "--action-mode",
        choices=("hybrid", "interval", "per_m_interval", "exact"),
        default="hybrid",
    )
    p_cert.add_argument("--n-substeps", type=int, default=None)

    args = parser.parse_args(argv)
    spec_dict = json.loads(args.spec_json.read_text(encoding="utf-8"))

    if args.cmd == "check-grid":
        res = check_grid(
            spec_dict,
            args.n_theta,
            args.n_omega,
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
            if k not in ("good", "steps", "stay", "allowed_actions", "transitions_flat")
        }
        print(json.dumps(summary, indent=2))
        return 0 if res["ok"] else 1

    cert_dict = json.loads(args.cert_json.read_text(encoding="utf-8"))
    ver = verify_certificate(
        spec_dict,
        cert_dict,
        action_mode=args.action_mode,
        n_substeps=args.n_substeps,
    )
    print(json.dumps(ver, indent=2))
    return 0 if ver["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
