"""Checker A: primary exact scaled-integer pendulum cell checker for Round 9 SWING.

Pure Python >=3.10 standard library (zero third-party dependencies, zero floating-point trust).

Supports TWO independent exact integer ODE flow engines:
1. `flow_mode="plan_q30"` (default, canonical Locked Plan b3af7468f §2.4 & Lean S3a `q30FlowStep`):
   Exact Q30 (2^30) bit-symmetric 4-substep Taylor-3 + cosh/sinh Gronwall flow with pinned constants
   (`PI_LO/HI/MID/RAD_Q30`, `COSH_TAU_Q30`, `SINH_TAU_Q30`, `R_TH_SUB_Q30=3200`, `R_W_SUB_Q30=12000`,
   `SAG_TH_Q30=469763`, `sag_w_q30`, exact `tdiv`/`qmul`, exact `sin_cos_q30`, and fail-closed
   `|c_w| > 2931315179` / `q > 3` guard).
2. `flow_mode="taylor12"` (independent high-precision second ODE engine at D = 10^12):
   4 chained tau=1/20 substeps with degree-4 theta / degree-3 omega reference polynomial
   (`hat_theta' == hat_omega` identically), Lagrange third-derivative remainder `G_3`,
   exact alternating-series 2001-point trig table + `|dx|^2/2` remainder, and SOS chord deviations.

Both modes share:
- Exact rational alternating-Taylor trig-table verification (`TRIG_TOL = 1/4096 + 10^-6`, zero floats).
- Exact unclamped sensor bounding: `M_cell(i)` using `PI_LO`, and unclamped `w_q in [-2049, 2049]`.
- Deterministic IBP modes (`"box_ibp"`, `"per_m_ibp"`, `"exact_enum"`) with fused difference rows.
- Exact Plan §2.5 packed `<BBH` `cell_mask_sha256` and `<H` `allowed_mask_sha256` digests.
- Fail-closed schema, required-field, digest, and semantic certificate verification.
"""
from __future__ import annotations

import argparse
from array import array
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
import json
from typing import Any, Sequence

from control.r9_swing.spec import (
    CERT_SCHEMA_VERSION,
    DEFAULT_DELTA_DEN,
    DEFAULT_DELTA_NUM,
    DEFAULT_FLOW_MODE,
    GOAL_DEN,
    GOAL_NUM,
    M_TRIG_DEFAULT,
    N_ACTIONS,
    N_SUBSTEPS,
    PI_HI,
    PI_LO,
    Q_SCALE,
    Q_SHIFT,
    RHO_OMEGA_DEN,
    RHO_OMEGA_NUM,
    RHO_THETA_DEN,
    RHO_THETA_NUM,
    S1_MAX_WEIGHTS,
    SCHEMA_VERSION,
    START_DEN,
    START_NUM,
    STAY_DEN,
    STAY_NUM,
    SUPPORTED_FLOW_MODES,
    SUPPORTED_IBP_MODES,
    TAU_DEN,
    TAU_NUM,
    TORQUE_DEN,
    TORQUE_NUMS,
    TRIG_TOL,
    W_DEN,
    W_NUM,
    canonical_digest,
    compute_allowed_mask_sha256,
    compute_cell_mask_sha256,
    controller_sha256,
    controller_weight_count,
    eval_hand,
    exact_sin_cos_pi_multiple_bounds,
    frac_ceil,
    frac_floor,
    is_exact_int,
    load_canonical_json,
    normalize_spec,
    trig_table_sha256,
    validate_controller,
)

# Canonical violation codes
BAD_TRIG_TABLE = "BAD_TRIG_TABLE"
INVALID_SPEC = "INVALID_SPEC"
SCHEMA_MISMATCH = "SCHEMA_MISMATCH"
INVALID_CERT_SCHEMA = "INVALID_CERT_SCHEMA"
GRID_MISMATCH = "GRID_MISMATCH"
WEIGHT_CAP_EXCEEDED = "WEIGHT_CAP_EXCEEDED"
SPEC_DIGEST_MISMATCH = "SPEC_DIGEST_MISMATCH"
CELL_MASK_DIGEST_MISMATCH = "CELL_MASK_DIGEST_MISMATCH"
ALLOWED_MASK_DIGEST_MISMATCH = "ALLOWED_MASK_DIGEST_MISMATCH"
TRIG_DIGEST_MISMATCH = "TRIG_DIGEST_MISMATCH"
CONTROLLER_DIGEST_MISMATCH = "CONTROLLER_DIGEST_MISMATCH"
INVALID_RANK = "INVALID_RANK"
GOAL_RANK_MISMATCH = "GOAL_RANK_MISMATCH"
EMPTY_ALLOWED_ACTIONS = "EMPTY_ALLOWED_ACTIONS"
ALLOWED_ACTION_MISSING = "ALLOWED_ACTION_MISSING"
OUT_OF_BOX = "OUT_OF_BOX"
WRAP_MISMATCH = "WRAP_MISMATCH"
NON_DECREASING_RANK = "NON_DECREASING_RANK"
UNCOVERED_SUCCESSOR = "UNCOVERED_SUCCESSOR"
INTER_SAMPLE_STAY_VIOLATION = "INTER_SAMPLE_STAY_VIOLATION"
STAY_NOT_INVARIANT = "STAY_NOT_INVARIANT"
STAY_DOES_NOT_COVER_GOAL = "STAY_DOES_NOT_COVER_GOAL"
START_NOT_COVERED = "START_NOT_COVERED"

# ---------------------------------------------------------------------------
# Pinned Plan §2.4 Q30 exact flow constants (bit-exact match with Lean S3a)
# ---------------------------------------------------------------------------

Q30_SHIFT = 30
Q30_ONE = 1 << Q30_SHIFT          # 1_073_741_824
PI_LO_Q30 = 3_373_258_724
PI_HI_Q30 = 3_373_259_799
PI_MID_Q30 = 3_373_259_262
HALF_PI_Q30 = 1_686_629_631       # PI_MID_Q30 // 2 exact
PI_RAD_Q30 = 538
W_Q30 = 2_684_354_560             # (5 * 2^30) // 2 exact
STAY_Q30 = 322_122_547            # floor(3 * 2^30 / 10)
COSH_TAU_Q30 = 1_075_084_281
SINH_TAU_Q30 = 53_709_464
COSH_TAU_MINUS1_Q30 = 1_342_457   # COSH_TAU_Q30 - Q30_ONE
R_TH_SUB_Q30 = 3_200
R_W_SUB_Q30 = 12_000
SAG_TH_Q30 = 469_763
SAG_W_OFFSET_Q30 = 75_161_928
OMEGA_GUARD_Q30 = 2_931_315_179

# Reciprocal-factorial Q30 constants for sin_cos_q30
C_INV2_Q30 = 536_870_912
C_INV6_Q30 = 178_956_971
C_INV24_Q30 = 44_739_243
C_INV120_Q30 = 8_947_849
C_INV720_Q30 = 1_491_308
C_INV5040_Q30 = 213_044
C_INV40320_Q30 = 26_631


def tdiv(a: int, b: int) -> int:
    """Sign-symmetric integer division truncating toward zero (b > 0), matching Lean `Int.tdiv`."""
    return a // b if a >= 0 else -((-a) // b)


def qmul(a: int, b: int) -> int:
    """Sign-symmetric Q30 multiplication `tdiv(a * b, 2^30)`."""
    p = a * b
    return (p >> Q30_SHIFT) if p >= 0 else -((-p) >> Q30_SHIFT)


TORQUE_Q30: tuple[int, ...] = tuple(tdiv(u * Q30_ONE, TORQUE_DEN) for u in TORQUE_NUMS)


def sin_cos_q30(x: int) -> tuple[int, int] | None:
    """Canonical Plan §2.4 sign-symmetric Q30 sin/cos routine.

    Returns `(s_q30, c_q30)` or `None` fail-closed when quadrant `q > 3` (`|x| > ~5.4978`).
    Satisfies `sin_cos_q30(-x) == (-s, c)` bit-for-bit.
    """
    neg = x < 0
    ax = -x if neg else x
    q = (ax + (HALF_PI_Q30 >> 1)) // HALF_PI_Q30
    if q > 3:
        return None
    r = ax - q * HALF_PI_Q30
    r2 = qmul(r, r)

    s_r = r - qmul(
        r,
        qmul(
            r2,
            C_INV6_Q30 - qmul(r2, C_INV120_Q30 - qmul(r2, C_INV5040_Q30)),
        ),
    )
    c_r = Q30_ONE - qmul(
        r2,
        C_INV2_Q30
        - qmul(r2, C_INV24_Q30 - qmul(r2, C_INV720_Q30 - qmul(r2, C_INV40320_Q30))),
    )

    quad = q & 3
    if quad == 0:
        s_val, c_val = s_r, c_r
    elif quad == 1:
        s_val, c_val = c_r, -s_r
    elif quad == 2:
        s_val, c_val = -s_r, -c_r
    else:
        s_val, c_val = -c_r, s_r

    if neg:
        s_val = -s_val
    return s_val, c_val


def wrap_cols_q30(th_lo: int, th_hi: int, n_theta: int) -> tuple[int, int]:
    """Plan §2.4 sign-aware exact floor/ceil unwrapped column range `[p_lo, p_hi]`."""
    if th_lo >= 0:
        p_lo = (n_theta * (PI_HI_Q30 + th_lo)) // (2 * PI_HI_Q30)
    else:
        p_lo = (n_theta * (PI_LO_Q30 + th_lo)) // (2 * PI_LO_Q30)

    if th_hi >= 0:
        den_hi = 2 * PI_LO_Q30
        p_hi = -((-n_theta * (PI_LO_Q30 + th_hi)) // den_hi) - 1
    else:
        den_hi = 2 * PI_HI_Q30
        p_hi = -((-n_theta * (PI_HI_Q30 + th_hi)) // den_hi) - 1
    return p_lo, p_hi


def vel_rows_q30(w_lo: int, w_hi: int, n_omega: int) -> tuple[bool, int, int]:
    """Plan §2.4 exact velocity out-of-box guard and floor/ceil row range `(oob, j_lo, j_hi)`."""
    if w_lo < -W_Q30 or w_hi > W_Q30:
        return True, -1, -1
    two_w = 2 * W_Q30
    j_lo = (n_omega * (w_lo + W_Q30)) // two_w
    j_hi = -((-n_omega * (w_hi + W_Q30)) // two_w) - 1
    if j_lo < 0:
        j_lo = 0
    if j_hi >= n_omega:
        j_hi = n_omega - 1
    if j_hi < j_lo:
        j_hi = j_lo
    return False, j_lo, j_hi


# ---------------------------------------------------------------------------
# Independent taylor12 scaled-integer arithmetic (D = 10^12)
# ---------------------------------------------------------------------------

SCALE_D = 10**12
SCALE_D2 = SCALE_D * SCALE_D
PI_LO_D = 3_141_592 * 10**6
PI_HI_D = 3_141_593 * 10**6
HALF_PI_LO_D = PI_LO_D // 2
HALF_PI_HI_D = (PI_HI_D + 1) // 2
HALF_PI_MID_D = (HALF_PI_LO_D + HALF_PI_HI_D) // 2
W_D = (W_NUM * SCALE_D) // W_DEN
STAY_D = (STAY_NUM * SCALE_D) // STAY_DEN
TORQUE_D: tuple[int, ...] = tuple((u * SCALE_D) // TORQUE_DEN for u in TORQUE_NUMS)

# TransitionGrid flag bits
FLAG_OUT_OF_BOX = 1
FLAG_STAY_BOX_OK = 2
FLAG_WRAPPED_SEAM = 4


def _compute_cosh_sinh_upper_scaled(tau: Fraction, scale_d: int) -> tuple[int, int, int]:
    """Compute exact outward-rounded upper bounds on cosh(tau), sinh(tau), cosh(tau) - 1."""
    if tau < 0 or tau > 1:
        raise ValueError("Expected 0 <= tau <= 1")
    t2 = tau * tau
    term = t2 / 2
    coshm1 = term
    for deg in (4, 6, 8):
        term = term * t2 / ((deg - 1) * deg)
        coshm1 += term
    tail_cosh = 2 * (term * t2 / (9 * 10))
    coshm1_hi = coshm1 + tail_cosh
    cosh_hi = Fraction(1) + coshm1_hi

    term = tau
    sinh_val = term
    for deg in (3, 5, 7, 9):
        term = term * t2 / ((deg - 1) * deg)
        sinh_val += term
    tail_sinh = 2 * (term * t2 / (10 * 11))
    sinh_hi = sinh_val + tail_sinh

    return (
        frac_ceil(cosh_hi * scale_d),
        frac_ceil(sinh_hi * scale_d),
        frac_ceil(coshm1_hi * scale_d),
    )


COSH_TAU_HI, SINH_TAU_HI, COSHM1_TAU_HI = _compute_cosh_sinh_upper_scaled(
    Fraction(TAU_NUM, TAU_DEN), SCALE_D
)


def _sin_cos_pos_point_scaled(x: int) -> tuple[int, int, int, int]:
    """Simultaneous proved bounds (s_lo, s_hi, c_lo, c_hi) for integer 0 <= x <= D (D = 10^12)."""
    d = SCALE_D
    if x == 0:
        return 0, 0, d, d
    x2 = (x * x) // d
    x3 = (x2 * x) // d
    x4 = (x2 * x2) // d
    x5 = (x4 * x) // d
    x6 = (x4 * x2) // d
    x7 = (x6 * x) // d
    x8 = (x4 * x4) // d
    x9 = (x8 * x) // d
    x10 = (x8 * x2) // d
    x11 = (x10 * x) // d
    x12 = (x6 * x6) // d
    x13 = (x12 * x) // d
    x14 = (x12 * x2) // d

    s_lo = (
        x
        - (x3 + 7) // 6
        + x5 // 120
        - (x7 + 5047) // 5040
        + x9 // 362880
        - (x11 + 39916813) // 39916800
    )
    s_hi = (
        x
        - x3 // 6
        + (x5 + 124) // 120
        - x7 // 5040
        + (x9 + 362890) // 362880
        - x11 // 39916800
        + (x13 + 6227020816) // 6227020800
    )
    c_lo = (
        d
        - (x2 + 2) // 2
        + x4 // 24
        - (x6 + 726) // 720
        + x8 // 40320
        - (x10 + 3628812) // 3628800
        + x12 // 479001600
        - (x14 + 87178291218) // 87178291200
    )
    c_hi = (
        d
        - x2 // 2
        + (x4 + 27) // 24
        - x6 // 720
        + (x8 + 40329) // 40320
        - x10 // 3628800
        + (x12 + 479001615) // 479001600
    )
    if s_lo < -d:
        s_lo = -d
    if s_hi > d:
        s_hi = d
    if c_lo < -d:
        c_lo = -d
    if c_hi > d:
        c_hi = d
    return s_lo, s_hi, c_lo, c_hi


_TRIG_TAB_STEP = 500_000_000
_TRIG_TAB_HALF = 250_000_000
_TRIG_TAB_QUAD_ERR = 31_250  # exact: (250_000_000^2) / (2 * 10^12) = 31250


def _build_internal_trig_table() -> tuple[tuple[int, ...], tuple[int, ...], int, int]:
    sin_mids: list[int] = []
    cos_mids: list[int] = []
    max_es = 0
    max_ec = 0
    n_pts = SCALE_D // _TRIG_TAB_STEP + 1
    for p in range(n_pts):
        s_lo, s_hi, c_lo, c_hi = _sin_cos_pos_point_scaled(p * _TRIG_TAB_STEP)
        s_mid = (s_lo + s_hi) >> 1
        c_mid = (c_lo + c_hi) >> 1
        es = max(s_mid - s_lo, s_hi - s_mid)
        ec = max(c_mid - c_lo, c_hi - c_mid)
        if es > max_es:
            max_es = es
        if ec > max_ec:
            max_ec = ec
        sin_mids.append(s_mid)
        cos_mids.append(c_mid)
    err_s = max_es + (max_ec + 3999) // 4000 + 1 + _TRIG_TAB_QUAD_ERR
    err_c = max_ec + (max_es + 3999) // 4000 + 1 + _TRIG_TAB_QUAD_ERR
    return tuple(sin_mids), tuple(cos_mids), err_s, err_c


_TAB_SIN, _TAB_COS, _TAB_ERR_S, _TAB_ERR_C = _build_internal_trig_table()


def sin_cos_scaled_bounds(th: int) -> tuple[int, int, int, int]:
    """Exact outward-rounded enclosure (s_lo, s_hi, c_lo, c_hi) of D*(sin(th/D), cos(th/D))."""
    d = SCALE_D
    q = (2 * th + HALF_PI_MID_D) // (2 * HALF_PI_MID_D)
    if q == 0:
        if th >= 0:
            if th > d:
                raise ValueError(f"Reduced angle out of [-1, 1]: {th}")
            return _sin_cos_pos_point_scaled(th)
        ax = -th
        if ax > d:
            raise ValueError(f"Reduced angle out of [-1, 1]: {th}")
        s_lo, s_hi, c_lo, c_hi = _sin_cos_pos_point_scaled(ax)
        return -s_hi, -s_lo, c_lo, c_hi

    if q > 0:
        y_lo = th - q * HALF_PI_HI_D
        y_hi = th - q * HALF_PI_LO_D
    else:
        y_lo = th - q * HALF_PI_LO_D
        y_hi = th - q * HALF_PI_HI_D

    y_mid = (y_lo + y_hi) >> 1
    dy = y_mid - y_lo
    if y_hi - y_mid > dy:
        dy = y_hi - y_mid
    ay = -y_mid if y_mid < 0 else y_mid
    if ay > d:
        raise ValueError(f"Range-reduced center exceeds [-D, D]: {y_mid}")

    ps_lo, ps_hi, pc_lo, pc_hi = _sin_cos_pos_point_scaled(ay)
    if y_mid >= 0:
        sy_lo = ps_lo - dy
        sy_hi = ps_hi + dy
    else:
        sy_lo = -ps_hi - dy
        sy_hi = -ps_lo + dy
    cy_lo = pc_lo - dy
    cy_hi = pc_hi + dy
    if sy_lo < -d:
        sy_lo = -d
    if sy_hi > d:
        sy_hi = d
    if cy_lo < -d:
        cy_lo = -d
    if cy_hi > d:
        cy_hi = d

    quad = q & 3
    if quad == 0:
        return sy_lo, sy_hi, cy_lo, cy_hi
    if quad == 1:
        return cy_lo, cy_hi, -sy_hi, -sy_lo
    if quad == 2:
        return -sy_hi, -sy_lo, -cy_hi, -cy_lo
    return -cy_hi, -cy_lo, sy_lo, sy_hi


# ---------------------------------------------------------------------------
# Exact trig table verification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrigTableCheckResult:
    table_valid: bool
    bad_trig_indices: tuple[int, ...]
    errors: tuple[str, ...]
    m_trig: int


def verify_trig_table(
    sin_table: Any,
    cos_table: Any,
    m_trig: int = M_TRIG_DEFAULT,
    tol: Fraction = TRIG_TOL,
) -> TrigTableCheckResult:
    """Verify every Q4.11 entry of (sin_table, cos_table) using exact rational alternating Taylor series.

    Uses Mathlib-aligned provable bounds PI_LO = 3141592/10^6 < pi < 3141593/10^6 = PI_HI.
    Requires universal validity: trig_hi - tol <= entry/2048 <= trig_lo + tol (tol = 1/4096 + 10^-6).
    """
    errors: list[str] = []
    bad: list[int] = []

    if not is_exact_int(m_trig) or m_trig <= 0:
        return TrigTableCheckResult(False, (), (f"invalid m_trig={m_trig!r}",), 0)
    if not isinstance(sin_table, list) or not isinstance(cos_table, list):
        return TrigTableCheckResult(False, (), ("sin_table and cos_table must be lists",), m_trig)
    if len(sin_table) != m_trig or len(cos_table) != m_trig:
        return TrigTableCheckResult(
            False,
            (),
            (f"expected length {m_trig}, got sin={len(sin_table)} cos={len(cos_table)}",),
            m_trig,
        )

    for m in range(m_trig):
        sv = sin_table[m]
        cv = cos_table[m]
        if not is_exact_int(sv) or not is_exact_int(cv):
            bad.append(m)
            errors.append(f"index {m}: non-integer entry sin={sv!r} cos={cv!r}")
            continue
        if sv < -Q_SCALE or sv > Q_SCALE or cv < -Q_SCALE or cv > Q_SCALE:
            bad.append(m)
            errors.append(f"index {m}: out of [-{Q_SCALE}, {Q_SCALE}] sin={sv} cos={cv}")
            continue

        r = Fraction(2 * m + 1 - m_trig, m_trig)
        s_lo, s_hi, c_lo, c_hi = exact_sin_cos_pi_multiple_bounds(r, pi_lo=PI_LO, pi_hi=PI_HI)
        s_q = Fraction(sv, Q_SCALE)
        c_q = Fraction(cv, Q_SCALE)
        ok_s = (s_hi - tol <= s_q) and (s_q <= s_lo + tol)
        ok_c = (c_hi - tol <= c_q) and (c_q <= c_lo + tol)
        if not (ok_s and ok_c):
            bad.append(m)
            if len(errors) < 32:
                errors.append(
                    f"index {m}: tolerance violated (sin_ok={ok_s} val={sv}, cos_ok={ok_c} val={cv})"
                )

    return TrigTableCheckResult(
        table_valid=(len(bad) == 0 and len(errors) == 0),
        bad_trig_indices=tuple(bad),
        errors=tuple(errors),
        m_trig=m_trig,
    )


# ---------------------------------------------------------------------------
# Exact cell geometry, regions & sensor bounding (Plan §2.4 aligned)
# ---------------------------------------------------------------------------


def cell_angle_bounds_scaled(i: int, n_theta: int) -> tuple[int, int]:
    """Outward-rounded scaled-integer (D=10^12) [T0_lo, T0_hi] for cell i in [-pi, pi)."""
    a_num = 2 * i - n_theta
    b_num = 2 * (i + 1) - n_theta
    t_lo = (a_num * (PI_LO_D if a_num >= 0 else PI_HI_D)) // n_theta
    t_hi_num = b_num * (PI_HI_D if b_num >= 0 else PI_LO_D)
    t_hi = -((-t_hi_num) // n_theta)
    return t_lo, t_hi


def cell_velocity_bounds_scaled(j: int, n_omega: int) -> tuple[int, int]:
    """Outward-rounded scaled-integer (D=10^12) [V0_lo, V0_hi] for cell j in [-W, W]."""
    v_lo = ((2 * j - n_omega) * W_D) // n_omega
    v_hi_num = (2 * (j + 1) - n_omega) * W_D
    v_hi = -((-v_hi_num) // n_omega)
    return v_lo, v_hi


def angle_interval_to_unwrapped_indices(t_lo: int, t_hi: int, n_theta: int) -> tuple[int, int]:
    """Convert taylor12 scaled-integer [t_lo, t_hi] to conservative unwrapped angle cell range."""
    den_lo = PI_HI_D if t_lo >= 0 else PI_LO_D
    den_hi = PI_LO_D if t_hi >= 0 else PI_HI_D
    idx_lo = ((t_lo + den_lo) * n_theta) // (2 * den_lo)
    idx_hi = ((t_hi + den_hi) * n_theta) // (2 * den_hi)
    return idx_lo, idx_hi


def velocity_interval_to_indices(v_lo: int, v_hi: int, n_omega: int) -> tuple[bool, int, int]:
    """Convert taylor12 scaled-integer [v_lo, v_hi] to (out_of_box, j_lo, j_hi)."""
    if v_lo < -W_D or v_hi > W_D:
        return True, -1, -1
    j_lo = ((v_lo + W_D) * n_omega) // (2 * W_D)
    j_hi = ((v_hi + W_D) * n_omega) // (2 * W_D)
    if j_lo >= n_omega:
        j_lo = n_omega - 1
    if j_hi >= n_omega:
        j_hi = n_omega - 1
    return False, j_lo, j_hi


def angle_bin_set(
    i: int,
    n_theta: int,
    m_trig: int = M_TRIG_DEFAULT,
    rho_theta_num: int = RHO_THETA_NUM,
    rho_theta_den: int = RHO_THETA_DEN,
) -> list[int]:
    """Exact Plan §2.4 trig table index set M_cell(i) under +-rho_theta sensor rounding.

    m_lo = floor(M_trig * (i / N_theta - rho_theta / (2 * PI_LO)))
    m_hi = floor(M_trig * ((i + 1) / N_theta + rho_theta / (2 * PI_LO)))
    M_cell(i) = { m mod M_trig : m_lo <= m <= m_hi }.
    """
    rho_theta = Fraction(rho_theta_num, rho_theta_den)
    ds = rho_theta / (2 * PI_LO)
    u_lo = m_trig * (Fraction(i, n_theta) - ds)
    u_hi = m_trig * (Fraction(i + 1, n_theta) + ds)

    m_start = frac_floor(u_lo)
    m_end = frac_floor(u_hi)
    if m_end - m_start + 1 >= m_trig:
        return list(range(m_trig))
    seen: set[int] = set()
    bins: list[int] = []
    for m in range(m_start, m_end + 1):
        idx = m % m_trig
        if idx not in seen:
            seen.add(idx)
            bins.append(idx)
    return bins


def velocity_q_range(
    j: int,
    n_omega: int,
    rho_omega_num: int = RHO_OMEGA_NUM,
    rho_omega_den: int = RHO_OMEGA_DEN,
) -> tuple[int, int]:
    """Exact Plan §2.4 UNCLAMPED quantized velocity interval [w_q_min, w_q_max] for cell j.

    w_q_min = floor(2048 * (omega_lo(j) / W - rho_omega))
    w_q_max = ceil(2048 * (omega_hi(j) / W + rho_omega))
    Unclamped in [-2049, 2049] at |omega| = W = 2.5 with rho_omega = 1/2048, matching
    |w_q / 2048 - omega / W| <= rho_omega and Lean S3a.
    """
    rho_omega = Fraction(rho_omega_num, rho_omega_den)
    v_lo = Fraction(2 * j - n_omega, n_omega)
    v_hi = Fraction(2 * (j + 1) - n_omega, n_omega)
    x_lo = Q_SCALE * (v_lo - rho_omega)
    x_hi = Q_SCALE * (v_hi + rho_omega)
    return frac_floor(x_lo), frac_ceil(x_hi)


def goal_wholly_inside_cells(n_theta: int, n_omega: int) -> list[int]:
    """Plan §2.4 `TargetCells`: wholly inside |theta| <= 3/20 and |omega| <= 3/20 (using PI_HI)."""
    goal_t = Fraction(GOAL_NUM, GOAL_DEN)
    goal_w = Fraction(GOAL_NUM, GOAL_DEN)
    w_lim = Fraction(W_NUM, W_DEN)

    good_i: list[int] = []
    for i in range(n_theta):
        a = Fraction(2 * i - n_theta, n_theta)
        b = Fraction(2 * (i + 1) - n_theta, n_theta)
        if max(abs(a), abs(b)) * PI_HI <= goal_t:
            good_i.append(i)

    good_j: list[int] = []
    for j in range(n_omega):
        v_lo = Fraction(2 * j - n_omega, n_omega) * w_lim
        v_hi = Fraction(2 * (j + 1) - n_omega, n_omega) * w_lim
        if v_lo >= -goal_w and v_hi <= goal_w:
            good_j.append(j)

    return [i * n_omega + j for i in good_i for j in good_j]


def goal_intersecting_cells(n_theta: int, n_omega: int) -> list[int]:
    """Plan §2.4 `TargetHitCells`: over-approximates |theta| <= 3/20, |omega| <= 3/20 (using PI_LO)."""
    goal_t = Fraction(GOAL_NUM, GOAL_DEN)
    goal_w = Fraction(GOAL_NUM, GOAL_DEN)
    w_lim = Fraction(W_NUM, W_DEN)

    hit_i: list[int] = []
    for i in range(n_theta):
        a = Fraction(2 * i - n_theta, n_theta)
        b = Fraction(2 * (i + 1) - n_theta, n_theta)
        if b * PI_LO >= -goal_t and a * PI_LO <= goal_t:
            hit_i.append(i)

    hit_j: list[int] = []
    for j in range(n_omega):
        v_lo = Fraction(2 * j - n_omega, n_omega) * w_lim
        v_hi = Fraction(2 * (j + 1) - n_omega, n_omega) * w_lim
        if v_hi >= -goal_w and v_lo <= goal_w:
            hit_j.append(j)

    return [i * n_omega + j for i in hit_i for j in hit_j]


def stay_outer_cells(n_theta: int, n_omega: int) -> list[int]:
    """Plan §2.4 `StayOuterCells`: under-approximates |theta| <= 3/10, |omega| <= 3/10 (using PI_HI)."""
    stay_t = Fraction(STAY_NUM, STAY_DEN)
    stay_w = Fraction(STAY_NUM, STAY_DEN)
    w_lim = Fraction(W_NUM, W_DEN)

    stay_i: list[int] = []
    for i in range(n_theta):
        a = Fraction(2 * i - n_theta, n_theta)
        b = Fraction(2 * (i + 1) - n_theta, n_theta)
        if max(abs(a), abs(b)) * PI_HI <= stay_t:
            stay_i.append(i)

    stay_j: list[int] = []
    for j in range(n_omega):
        v_lo = Fraction(2 * j - n_omega, n_omega) * w_lim
        v_hi = Fraction(2 * (j + 1) - n_omega, n_omega) * w_lim
        if v_lo >= -stay_w and v_hi <= stay_w:
            stay_j.append(j)

    return [i * n_omega + j for i in stay_i for j in stay_j]


def start_intersecting_cells(n_theta: int, n_omega: int) -> list[int]:
    """Plan §2.4 `StartCells`: over-approximates |wrap(theta - pi)| <= 1/20, |omega| <= 1/20."""
    start_t = Fraction(START_NUM, START_DEN)
    start_w = Fraction(START_NUM, START_DEN)
    w_lim = Fraction(W_NUM, W_DEN)

    hit_i: list[int] = []
    for i in range(n_theta):
        dist_neg_pi = Fraction(2 * i, n_theta) * PI_LO
        dist_pos_pi = Fraction(2 * (n_theta - 1 - i), n_theta) * PI_LO
        if dist_neg_pi <= start_t or dist_pos_pi <= start_t:
            hit_i.append(i)

    hit_j: list[int] = []
    for j in range(n_omega):
        v_lo = Fraction(2 * j - n_omega, n_omega) * w_lim
        v_hi = Fraction(2 * (j + 1) - n_omega, n_omega) * w_lim
        if v_hi >= -start_w and v_lo <= start_w:
            hit_j.append(j)

    return [i * n_omega + j for i in hit_i for j in hit_j]


# ---------------------------------------------------------------------------
# Exact continuous-time 4-substep ODE enclosures (`plan_q30` & `taylor12`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OdeEnclosure:
    t_end_lo: int
    t_end_hi: int
    v_end_lo: int
    v_end_hi: int
    t_inter_lo: int
    t_inter_hi: int
    v_inter_lo: int
    v_inter_hi: int
    out_of_box: bool
    stay_box_ok: bool
    scale: int = SCALE_D


@dataclass(frozen=True)
class CellTransition:
    out_of_box: bool
    stay_box_ok: bool
    wrapped_seam: bool
    idx_lo: int
    idx_hi: int
    j_lo: int
    j_hi: int
    t_end_lo: int
    t_end_hi: int
    v_end_lo: int
    v_end_hi: int
    t_inter_lo: int
    t_inter_hi: int
    v_inter_lo: int
    v_inter_hi: int
    scale: int = Q30_ONE
    flow_mode: str = DEFAULT_FLOW_MODE


def _delta_to_q30(delta_num: int, delta_den: int) -> int:
    if not is_exact_int(delta_num) or not is_exact_int(delta_den) or delta_den <= 0 or delta_num < 0:
        raise ValueError(f"Invalid delta={delta_num}/{delta_den}")
    return (delta_num * Q30_ONE + delta_den - 1) // delta_den


def _delta_to_scaled(delta_num: int, delta_den: int) -> int:
    if not is_exact_int(delta_num) or not is_exact_int(delta_den) or delta_den <= 0 or delta_num < 0:
        raise ValueError(f"Invalid delta={delta_num}/{delta_den}")
    return (delta_num * SCALE_D + delta_den - 1) // delta_den


def _q30_flow_raw(
    c_th: int,
    r_th: int,
    c_w: int,
    r_w: int,
    u_q: int,
    delta_q30: int,
    trig0: tuple[int, int] | None = None,
) -> tuple[bool, int, int, int, int, int, int, int, int]:
    """Canonical Plan §2.4 Q30 4-substep flow (bit-exact with Lean S3a `q30FlowStep`).

    Returns `(guard_oob, th_end_lo, th_end_hi, w_end_lo, w_end_hi,
              hull_th_lo, hull_th_hi, hull_w_lo, hull_w_hi)`.
    """
    q30_one = Q30_ONE
    q30_m1 = q30_one - 1
    cosh_q = COSH_TAU_Q30
    sinh_q = SINH_TAU_Q30
    coshm1_q = COSH_TAU_MINUS1_Q30
    r_th_sub = R_TH_SUB_Q30
    r_w_sub = R_W_SUB_Q30
    sag_th = SAG_TH_Q30
    sag_w_off = SAG_W_OFFSET_Q30
    om_guard = OMEGA_GUARD_Q30
    hpi = HALF_PI_Q30
    hpi_half = hpi >> 1
    c_inv2 = C_INV2_Q30
    c_inv6 = C_INV6_Q30
    c_inv24 = C_INV24_Q30
    c_inv120 = C_INV120_Q30
    c_inv720 = C_INV720_Q30
    c_inv5040 = C_INV5040_Q30
    c_inv40320 = C_INV40320_Q30
    d_coshm1 = delta_q30 * coshm1_q
    d_sinh = delta_q30 * sinh_q

    hull_th_lo = 1 << 62
    hull_th_hi = -(1 << 62)
    hull_w_lo = 1 << 62
    hull_w_hi = -(1 << 62)

    for step in range(N_SUBSTEPS):
        ac_w = -c_w if c_w < 0 else c_w
        if ac_w > om_guard:
            return True, 0, 0, 0, 0, 0, 0, 0, 0

        if step == 0 and trig0 is not None:
            s_hat, c_hat = trig0
        else:
            neg = c_th < 0
            ax = -c_th if neg else c_th
            q = (ax + hpi_half) // hpi
            if q > 3:
                return True, 0, 0, 0, 0, 0, 0, 0, 0
            r = ax - q * hpi
            p = r * r
            r2 = (p >> 30) if p >= 0 else -((-p) >> 30)

            p = r2 * c_inv5040
            t = c_inv120 - ((p >> 30) if p >= 0 else -((-p) >> 30))
            p = r2 * t
            t = c_inv6 - ((p >> 30) if p >= 0 else -((-p) >> 30))
            p = r2 * t
            t = (p >> 30) if p >= 0 else -((-p) >> 30)
            p = r * t
            s_r = r - ((p >> 30) if p >= 0 else -((-p) >> 30))

            p = r2 * c_inv40320
            t = c_inv720 - ((p >> 30) if p >= 0 else -((-p) >> 30))
            p = r2 * t
            t = c_inv24 - ((p >> 30) if p >= 0 else -((-p) >> 30))
            p = r2 * t
            t = c_inv2 - ((p >> 30) if p >= 0 else -((-p) >> 30))
            p = r2 * t
            c_r = q30_one - ((p >> 30) if p >= 0 else -((-p) >> 30))

            quad = q & 3
            if quad == 0:
                s_hat, c_hat = s_r, c_r
            elif quad == 1:
                s_hat, c_hat = c_r, -s_r
            elif quad == 2:
                s_hat, c_hat = -s_r, -c_r
            else:
                s_hat, c_hat = -c_r, s_r
            if neg:
                s_hat = -s_hat

        a1 = s_hat + u_q
        p = c_hat * c_w
        a2 = (p >> 30) if p >= 0 else -((-p) >> 30)
        p = c_w * c_w
        w2 = p >> 30  # c_w^2 >= 0
        p1 = s_hat * w2
        q1 = (p1 >> 30) if p1 >= 0 else -((-p1) >> 30)
        p2 = c_hat * a1
        q2 = (p2 >> 30) if p2 >= 0 else -((-p2) >> 30)
        a3 = -q1 + q2

        c_th_next = (
            c_th
            + (c_w // 20 if c_w >= 0 else -((-c_w) // 20))
            + (a1 // 800 if a1 >= 0 else -((-a1) // 800))
            + (a2 // 48000 if a2 >= 0 else -((-a2) // 48000))
        )
        c_w_next = (
            c_w
            + (a1 // 20 if a1 >= 0 else -((-a1) // 20))
            + (a2 // 800 if a2 >= 0 else -((-a2) // 800))
            + (a3 // 48000 if a3 >= 0 else -((-a3) // 48000))
        )

        r_th_next = ((r_th * cosh_q + r_w * sinh_q + d_coshm1 + q30_m1) >> 30) + r_th_sub
        r_w_next = ((r_th * sinh_q + r_w * cosh_q + d_sinh + q30_m1) >> 30) + r_w_sub

        sag_w = (ac_w + sag_w_off + 3199) // 3200
        st_lo = (c_th if c_th < c_th_next else c_th_next) - r_th_next - sag_th
        st_hi = (c_th if c_th > c_th_next else c_th_next) + r_th_next + sag_th
        sw_lo = (c_w if c_w < c_w_next else c_w_next) - r_w_next - sag_w
        sw_hi = (c_w if c_w > c_w_next else c_w_next) + r_w_next + sag_w

        if st_lo < hull_th_lo:
            hull_th_lo = st_lo
        if st_hi > hull_th_hi:
            hull_th_hi = st_hi
        if sw_lo < hull_w_lo:
            hull_w_lo = sw_lo
        if sw_hi > hull_w_hi:
            hull_w_hi = sw_hi

        c_th = c_th_next
        c_w = c_w_next
        r_th = r_th_next
        r_w = r_w_next

    return (
        False,
        c_th - r_th,
        c_th + r_th,
        c_w - r_w,
        c_w + r_w,
        hull_th_lo,
        hull_th_hi,
        hull_w_lo,
        hull_w_hi,
    )


def ode_enclosure_q30_block(
    n_theta: int,
    n_omega: int,
    i0: int,
    i1: int,
    j0: int,
    j1: int,
    k: int,
    delta_q30: int,
    trig0: tuple[int, int] | None = None,
) -> OdeEnclosure:
    """Plan §2.4 Q30 4-substep enclosure for adaptive block `[i0, i1) x [j0, j1)`."""
    c_th0 = tdiv(PI_MID_Q30 * (i0 + i1 - n_theta), n_theta)
    r_th0 = (PI_HI_Q30 * (i1 - i0) + n_theta - 1) // n_theta + PI_RAD_Q30 + 1
    c_w0 = tdiv(W_Q30 * (j0 + j1 - n_omega), n_omega)
    r_w0 = (W_Q30 * (j1 - j0) + n_omega - 1) // n_omega + 1

    guard_oob, te_lo, te_hi, ve_lo, ve_hi, ti_lo, ti_hi, vi_lo, vi_hi = _q30_flow_raw(
        c_th0, r_th0, c_w0, r_w0, TORQUE_Q30[k], delta_q30, trig0=trig0
    )
    if guard_oob:
        return OdeEnclosure(0, 0, 0, 0, 0, 0, 0, 0, True, False, scale=Q30_ONE)
    oob = (ve_lo < -W_Q30) or (ve_hi > W_Q30)
    stay_ok = (
        (not oob)
        and (ti_lo >= -STAY_Q30)
        and (ti_hi <= STAY_Q30)
        and (vi_lo >= -STAY_Q30)
        and (vi_hi <= STAY_Q30)
    )
    return OdeEnclosure(
        t_end_lo=te_lo,
        t_end_hi=te_hi,
        v_end_lo=ve_lo,
        v_end_hi=ve_hi,
        t_inter_lo=ti_lo,
        t_inter_hi=ti_hi,
        v_inter_lo=vi_lo,
        v_inter_hi=vi_hi,
        out_of_box=oob,
        stay_box_ok=stay_ok,
        scale=Q30_ONE,
    )


def ode_enclosure_q30(
    n_theta: int,
    n_omega: int,
    i: int,
    j: int,
    k: int,
    delta_q30: int,
    trig0: tuple[int, int] | None = None,
) -> OdeEnclosure:
    """Plan §2.4 Q30 4-substep enclosure for single cell `(i, j)` under action `k`."""
    return ode_enclosure_q30_block(n_theta, n_omega, i, i + 1, j, j + 1, k, delta_q30, trig0=trig0)


def ode_step_substep_exact(
    th: int,
    om: int,
    r_t: int,
    r_w: int,
    u_d: int,
    delta_d: int,
    trig0: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, int, int, int, int, int]:
    """One proved exact taylor12 (D=10^12) substep of duration tau = 1/20."""
    d = SCALE_D
    d2 = SCALE_D2
    if trig0 is None:
        s_lo, s_hi, c_lo, c_hi = sin_cos_scaled_bounds(th)
        s_mid = (s_lo + s_hi) >> 1
        eps_s = s_mid - s_lo
        if s_hi - s_mid > eps_s:
            eps_s = s_hi - s_mid
        c_mid = (c_lo + c_hi) >> 1
        eps_c = c_mid - c_lo
        if c_hi - c_mid > eps_c:
            eps_c = c_hi - c_mid
    else:
        s_mid, c_mid, eps_s, eps_c = trig0

    c1 = s_mid + u_d
    eta1 = eps_s

    aom = -om if om < 0 else om
    c2 = (c_mid * om) // d
    eta2 = (eps_c * aom + d - 1) // d + 1

    ac1 = -c1 if c1 < 0 else c1
    c3 = (c_mid * c1 * d - s_mid * om * om) // (2 * d2)
    eta3 = (eps_c * ac1 * d + eps_s * om * om + 2 * d2 - 1) // (2 * d2) + 1

    ac2 = -c2 if c2 < 0 else c2
    ac3 = -c3 if c3 < 0 else c3

    v_max = aom + (ac1 + 19) // 20 + (ac2 + 799) // 800 + (ac3 + 23999) // 24000
    a_max = ac1 + (ac2 + 19) // 20 + (ac3 + 399) // 400
    j_max = ac2 + (ac3 + 9) // 10
    v3 = (v_max * v_max * v_max + d2 - 1) // d2
    va3 = (3 * v_max * a_max + d - 1) // d
    g3 = j_max + v3 + va3
    taylor_rem = (g3 + 47999) // 48000

    m_rem = eta1 + (eta2 + 19) // 20 + (eta3 + 399) // 400 + taylor_rem
    b_bound = m_rem + delta_d

    r_t_gron = (COSH_TAU_HI * r_t + SINH_TAU_HI * r_w + COSHM1_TAU_HI * b_bound + d - 1) // d
    r_w_gron = (SINH_TAU_HI * r_t + COSH_TAU_HI * r_w + SINH_TAU_HI * b_bound + d - 1) // d

    num_t = 96000 * om + 2400 * c1 + 40 * c2 + c3
    q_t, rem_t = divmod(num_t, 1920000)
    th_next = th + q_t
    err_t = 1 if rem_t else 0

    num_w = 1200 * c1 + 30 * c2 + c3
    q_w, rem_w = divmod(num_w, 24000)
    om_next = om + q_w
    err_w = 1 if rem_w else 0

    r_t_next = r_t_gron + err_t
    r_w_next = r_w_gron + err_w

    dev_t_lo = 0
    dev_t_hi = 0
    if c1 > 0:
        dev_t_lo += (c1 + 3199) // 3200
    elif c1 < 0:
        dev_t_hi += (-c1 + 3199) // 3200
    if c2 > 0:
        dev_t_lo += (c2 + 119999) // 120000
    elif c2 < 0:
        dev_t_hi += (-c2 + 119999) // 120000
    if c3 > 0:
        dev_t_lo += (c3 + 3839999) // 3840000
    elif c3 < 0:
        dev_t_hi += (-c3 + 3839999) // 3840000

    sub_t_lo = (th if th < th_next else th_next) - dev_t_lo - r_t_next
    sub_t_hi = (th if th > th_next else th_next) + dev_t_hi + r_t_next

    dev_w_lo = 0
    dev_w_hi = 0
    if c2 > 0:
        dev_w_lo += (c2 + 3199) // 3200
    elif c2 < 0:
        dev_w_hi += (-c2 + 3199) // 3200
    if c3 > 0:
        dev_w_lo += (c3 + 59999) // 60000
    elif c3 < 0:
        dev_w_hi += (-c3 + 59999) // 60000

    sub_w_lo = (om if om < om_next else om_next) - dev_w_lo - r_w_next
    sub_w_hi = (om if om > om_next else om_next) + dev_w_hi + r_w_next

    return th_next, om_next, r_t_next, r_w_next, sub_t_lo, sub_t_hi, sub_w_lo, sub_w_hi


def _ode_4substeps_raw(
    t0_lo: int,
    t0_hi: int,
    v0_lo: int,
    v0_hi: int,
    u_d: int,
    delta_d: int,
    trig0: tuple[int, int, int, int] | None = None,
    compute_inter: bool = True,
) -> tuple[int, int, int, int, int, int, int, int]:
    """Independent taylor12 (D=10^12) 4-substep exact scaled-integer ODE enclosure."""
    d = SCALE_D
    two_d = 2 * d
    cosh_hi = COSH_TAU_HI
    sinh_hi = SINH_TAU_HI
    coshm1_hi = COSHM1_TAU_HI
    hpi_lo = HALF_PI_LO_D
    hpi_hi = HALF_PI_HI_D
    hpi_mid = HALF_PI_MID_D
    two_hpi_mid = 2 * hpi_mid
    tab_sin = _TAB_SIN
    tab_cos = _TAB_COS
    tab_step = _TRIG_TAB_STEP
    tab_half = _TRIG_TAB_HALF
    tab_err_s = _TAB_ERR_S
    tab_err_c = _TAB_ERR_C

    th = (t0_lo + t0_hi) >> 1
    r_t = th - t0_lo
    if t0_hi - th > r_t:
        r_t = t0_hi - th

    om = (v0_lo + v0_hi) >> 1
    r_w = om - v0_lo
    if v0_hi - om > r_w:
        r_w = v0_hi - om

    t_inter_lo = t0_lo
    t_inter_hi = t0_hi
    v_inter_lo = v0_lo
    v_inter_hi = v0_hi

    for step in range(N_SUBSTEPS):
        if step == 0 and trig0 is not None:
            s_mid, c_mid, eps_s, eps_c = trig0
        else:
            q = (2 * th + hpi_mid) // two_hpi_mid
            if q == 0:
                y_mid = th
                dy = 0
            elif q > 0:
                y_lo = th - q * hpi_hi
                y_hi = th - q * hpi_lo
                y_mid = (y_lo + y_hi) >> 1
                dy = y_mid - y_lo
                if y_hi - y_mid > dy:
                    dy = y_hi - y_mid
            else:
                y_lo = th - q * hpi_lo
                y_hi = th - q * hpi_hi
                y_mid = (y_lo + y_hi) >> 1
                dy = y_mid - y_lo
                if y_hi - y_mid > dy:
                    dy = y_hi - y_mid

            ay = -y_mid if y_mid < 0 else y_mid
            if ay > d:
                raise ValueError(f"Range-reduced center exceeds [-D, D]: {y_mid}")

            p = (ay + tab_half) // tab_step
            dx = ay - p * tab_step
            sp = tab_sin[p]
            cp = tab_cos[p]
            ps_mid = sp + (cp * dx) // d
            pc_mid = cp - (sp * dx) // d
            if ps_mid > d:
                ps_mid = d
            elif ps_mid < -d:
                ps_mid = -d
            if pc_mid > d:
                pc_mid = d
            elif pc_mid < -d:
                pc_mid = -d

            if y_mid < 0:
                ps_mid = -ps_mid
            es_y = tab_err_s + dy
            ec_y = tab_err_c + dy

            quad = q & 3
            if quad == 0:
                s_mid, c_mid, eps_s, eps_c = ps_mid, pc_mid, es_y, ec_y
            elif quad == 1:
                s_mid, c_mid, eps_s, eps_c = pc_mid, -ps_mid, ec_y, es_y
            elif quad == 2:
                s_mid, c_mid, eps_s, eps_c = -ps_mid, -pc_mid, es_y, ec_y
            else:
                s_mid, c_mid, eps_s, eps_c = -pc_mid, ps_mid, ec_y, es_y

        c1 = s_mid + u_d
        eta1 = eps_s

        aom = -om if om < 0 else om
        c2 = (c_mid * om) // d
        eta2 = (eps_c * aom + d - 1) // d + 1

        ac1 = -c1 if c1 < 0 else c1
        om2_d = (om * om) // d
        c3 = (c_mid * c1 - s_mid * om2_d) // two_d
        eta3 = (eps_c * ac1 + eps_s * (om2_d + 1) + two_d - 1) // two_d + 2

        ac2 = -c2 if c2 < 0 else c2
        ac3 = -c3 if c3 < 0 else c3

        v_max = aom + (ac1 + 19) // 20 + (ac2 + 799) // 800 + (ac3 + 23999) // 24000
        a_max = ac1 + (ac2 + 19) // 20 + (ac3 + 399) // 400
        j_max = ac2 + (ac3 + 9) // 10
        v2 = (v_max * v_max + d - 1) // d
        v3 = (v2 * v_max + d - 1) // d
        va3 = (3 * v_max * a_max + d - 1) // d
        g3 = j_max + v3 + va3
        taylor_rem = (g3 + 47999) // 48000

        b_bound = eta1 + (eta2 + 19) // 20 + (eta3 + 399) // 400 + taylor_rem + delta_d

        r_t_gron = (cosh_hi * r_t + sinh_hi * r_w + coshm1_hi * b_bound + d - 1) // d
        r_w_gron = (sinh_hi * r_t + cosh_hi * r_w + sinh_hi * b_bound + d - 1) // d

        num_t = 96000 * om + 2400 * c1 + 40 * c2 + c3
        q_t, rem_t = divmod(num_t, 1920000)
        th_next = th + q_t
        r_t_next = r_t_gron + (1 if rem_t else 0)

        num_w = 1200 * c1 + 30 * c2 + c3
        q_w, rem_w = divmod(num_w, 24000)
        om_next = om + q_w
        r_w_next = r_w_gron + (1 if rem_w else 0)

        if compute_inter:
            dev_t_lo = 0
            dev_t_hi = 0
            if c1 > 0:
                dev_t_lo += (c1 + 3199) // 3200
            elif c1 < 0:
                dev_t_hi += (-c1 + 3199) // 3200
            if c2 > 0:
                dev_t_lo += (c2 + 119999) // 120000
            elif c2 < 0:
                dev_t_hi += (-c2 + 119999) // 120000
            if c3 > 0:
                dev_t_lo += (c3 + 3839999) // 3840000
            elif c3 < 0:
                dev_t_hi += (-c3 + 3839999) // 3840000

            st_lo = (th if th < th_next else th_next) - dev_t_lo - r_t_next
            st_hi = (th if th > th_next else th_next) + dev_t_hi + r_t_next
            if st_lo < t_inter_lo:
                t_inter_lo = st_lo
            if st_hi > t_inter_hi:
                t_inter_hi = st_hi

            dev_w_lo = 0
            dev_w_hi = 0
            if c2 > 0:
                dev_w_lo += (c2 + 3199) // 3200
            elif c2 < 0:
                dev_w_hi += (-c2 + 3199) // 3200
            if c3 > 0:
                dev_w_lo += (c3 + 59999) // 60000
            elif c3 < 0:
                dev_w_hi += (-c3 + 59999) // 60000

            sw_lo = (om if om < om_next else om_next) - dev_w_lo - r_w_next
            sw_hi = (om if om > om_next else om_next) + dev_w_hi + r_w_next
            if sw_lo < v_inter_lo:
                v_inter_lo = sw_lo
            if sw_hi > v_inter_hi:
                v_inter_hi = sw_hi

        th = th_next
        om = om_next
        r_t = r_t_next
        r_w = r_w_next

    return (
        th - r_t,
        th + r_t,
        om - r_w,
        om + r_w,
        t_inter_lo,
        t_inter_hi,
        v_inter_lo,
        v_inter_hi,
    )


def ode_enclosure_4substeps(
    t0_lo: int,
    t0_hi: int,
    v0_lo: int,
    v0_hi: int,
    k: int,
    delta_d: int,
    trig0: tuple[int, int, int, int] | None = None,
) -> OdeEnclosure:
    """Four chained exact tau=1/20 substeps under the independent `taylor12` engine."""
    t_end_lo, t_end_hi, v_end_lo, v_end_hi, t_inter_lo, t_inter_hi, v_inter_lo, v_inter_hi = (
        _ode_4substeps_raw(t0_lo, t0_hi, v0_lo, v0_hi, TORQUE_D[k], delta_d, trig0=trig0)
    )
    out_of_box = (v_end_lo < -W_D) or (v_end_hi > W_D)
    stay_box_ok = (
        (t_inter_lo >= -STAY_D)
        and (t_inter_hi <= STAY_D)
        and (v_inter_lo >= -STAY_D)
        and (v_inter_hi <= STAY_D)
    )
    return OdeEnclosure(
        t_end_lo=t_end_lo,
        t_end_hi=t_end_hi,
        v_end_lo=v_end_lo,
        v_end_hi=v_end_hi,
        t_inter_lo=t_inter_lo,
        t_inter_hi=t_inter_hi,
        v_inter_lo=v_inter_lo,
        v_inter_hi=v_inter_hi,
        out_of_box=out_of_box,
        stay_box_ok=stay_box_ok,
        scale=SCALE_D,
    )


def _check_flow_mode(flow_mode: str) -> None:
    if flow_mode not in SUPPORTED_FLOW_MODES:
        raise ValueError(f"Unsupported flow_mode={flow_mode!r}; expected one of {sorted(SUPPORTED_FLOW_MODES)}")


def compute_cell_transition(
    n_theta: int,
    n_omega: int,
    i: int,
    j: int,
    k: int,
    delta_num: int = DEFAULT_DELTA_NUM,
    delta_den: int = DEFAULT_DELTA_DEN,
    *,
    flow_mode: str = DEFAULT_FLOW_MODE,
    trig0: Any = None,
) -> CellTransition:
    """Compute exact 4-substep transition enclosure and target cell indices for `(i, j, k)`."""
    _check_flow_mode(flow_mode)
    if flow_mode == "plan_q30":
        delta_q30 = _delta_to_q30(delta_num, delta_den)
        enc = ode_enclosure_q30(n_theta, n_omega, i, j, k, delta_q30, trig0=trig0)
        if enc.out_of_box:
            return CellTransition(
                out_of_box=True,
                stay_box_ok=False,
                wrapped_seam=False,
                idx_lo=-1,
                idx_hi=-1,
                j_lo=-1,
                j_hi=-1,
                t_end_lo=enc.t_end_lo,
                t_end_hi=enc.t_end_hi,
                v_end_lo=enc.v_end_lo,
                v_end_hi=enc.v_end_hi,
                t_inter_lo=enc.t_inter_lo,
                t_inter_hi=enc.t_inter_hi,
                v_inter_lo=enc.v_inter_lo,
                v_inter_hi=enc.v_inter_hi,
                scale=Q30_ONE,
                flow_mode="plan_q30",
            )
        idx_lo, idx_hi = wrap_cols_q30(enc.t_end_lo, enc.t_end_hi, n_theta)
        oob, j_lo, j_hi = vel_rows_q30(enc.v_end_lo, enc.v_end_hi, n_omega)
        wrapped = (idx_lo < 0) or (idx_hi >= n_theta)
        return CellTransition(
            out_of_box=oob,
            stay_box_ok=enc.stay_box_ok,
            wrapped_seam=wrapped,
            idx_lo=idx_lo,
            idx_hi=idx_hi,
            j_lo=j_lo,
            j_hi=j_hi,
            t_end_lo=enc.t_end_lo,
            t_end_hi=enc.t_end_hi,
            v_end_lo=enc.v_end_lo,
            v_end_hi=enc.v_end_hi,
            t_inter_lo=enc.t_inter_lo,
            t_inter_hi=enc.t_inter_hi,
            v_inter_lo=enc.v_inter_lo,
            v_inter_hi=enc.v_inter_hi,
            scale=Q30_ONE,
            flow_mode="plan_q30",
        )

    delta_d = _delta_to_scaled(delta_num, delta_den)
    t0_lo, t0_hi = cell_angle_bounds_scaled(i, n_theta)
    v0_lo, v0_hi = cell_velocity_bounds_scaled(j, n_omega)
    enc = ode_enclosure_4substeps(t0_lo, t0_hi, v0_lo, v0_hi, k, delta_d, trig0=trig0)
    idx_lo, idx_hi = angle_interval_to_unwrapped_indices(enc.t_end_lo, enc.t_end_hi, n_theta)
    oob, j_lo, j_hi = velocity_interval_to_indices(enc.v_end_lo, enc.v_end_hi, n_omega)
    wrapped = (idx_lo < 0) or (idx_hi >= n_theta)
    return CellTransition(
        out_of_box=oob,
        stay_box_ok=enc.stay_box_ok,
        wrapped_seam=wrapped,
        idx_lo=idx_lo,
        idx_hi=idx_hi,
        j_lo=j_lo,
        j_hi=j_hi,
        t_end_lo=enc.t_end_lo,
        t_end_hi=enc.t_end_hi,
        v_end_lo=enc.v_end_lo,
        v_end_hi=enc.v_end_hi,
        t_inter_lo=enc.t_inter_lo,
        t_inter_hi=enc.t_inter_hi,
        v_inter_lo=enc.v_inter_lo,
        v_inter_hi=enc.v_inter_hi,
        scale=SCALE_D,
        flow_mode="taylor12",
    )


class TransitionGrid:
    """Compact array-backed precomputed transition table for all `(i, j, k)`."""

    __slots__ = (
        "n_theta",
        "n_omega",
        "delta_num",
        "delta_den",
        "flow_mode",
        "idx_lo",
        "idx_hi",
        "j_lo",
        "j_hi",
        "flags",
    )

    def __init__(
        self,
        n_theta: int,
        n_omega: int,
        delta_num: int,
        delta_den: int,
        idx_lo: array,
        idx_hi: array,
        j_lo: array,
        j_hi: array,
        flags: array,
        *,
        flow_mode: str = DEFAULT_FLOW_MODE,
    ) -> None:
        self.n_theta = n_theta
        self.n_omega = n_omega
        self.delta_num = delta_num
        self.delta_den = delta_den
        self.flow_mode = flow_mode
        self.idx_lo = idx_lo
        self.idx_hi = idx_hi
        self.j_lo = j_lo
        self.j_hi = j_hi
        self.flags = flags

    def slot(self, i: int, j: int, k: int) -> int:
        return (i * self.n_omega + j) * N_ACTIONS + k

    def get(self, i: int, j: int, k: int) -> tuple[bool, bool, bool, int, int, int, int]:
        """Return `(out_of_box, stay_box_ok, wrapped_seam, idx_lo, idx_hi, j_lo, j_hi)`."""
        pos = (i * self.n_omega + j) * N_ACTIONS + k
        fl = self.flags[pos]
        return (
            bool(fl & FLAG_OUT_OF_BOX),
            bool(fl & FLAG_STAY_BOX_OK),
            bool(fl & FLAG_WRAPPED_SEAM),
            self.idx_lo[pos],
            self.idx_hi[pos],
            self.j_lo[pos],
            self.j_hi[pos],
        )


def compute_transition_boxes(
    n_theta: int,
    n_omega: int,
    delta_num: int = DEFAULT_DELTA_NUM,
    delta_den: int = DEFAULT_DELTA_DEN,
    *,
    flow_mode: str = DEFAULT_FLOW_MODE,
) -> TransitionGrid:
    """Precompute exact transition enclosures for all `(i, j, k)` using proved mirror symmetry."""
    _check_flow_mode(flow_mode)
    total = n_theta * n_omega * N_ACTIONS
    arr_idx_lo = array("i", [0]) * total
    arr_idx_hi = array("i", [0]) * total
    arr_j_lo = array("i", [-1]) * total
    arr_j_hi = array("i", [-1]) * total
    arr_flags = array("B", [0]) * total

    half_i = (n_theta + 1) // 2
    nt_m1 = n_theta - 1
    nw_m1 = n_omega - 1

    if flow_mode == "plan_q30":
        delta_q30 = _delta_to_q30(delta_num, delta_den)
        r_th0 = (PI_HI_Q30 + n_theta - 1) // n_theta + PI_RAD_Q30 + 1
        r_w0 = (W_Q30 + n_omega - 1) // n_omega + 1
        c_th0_list = [tdiv(PI_MID_Q30 * (2 * i + 1 - n_theta), n_theta) for i in range(half_i)]
        trig0_list = [sin_cos_q30(c_th) for c_th in c_th0_list]
        c_w0_list = [tdiv(W_Q30 * (2 * j + 1 - n_omega), n_omega) for j in range(n_omega)]

        _raw_q30 = _q30_flow_raw
        _torques = TORQUE_Q30
        stay_q = STAY_Q30
        w_q = W_Q30
        two_w = 2 * w_q
        pi_lo_q = PI_LO_Q30
        pi_hi_q = PI_HI_Q30
        two_pi_lo = 2 * pi_lo_q
        two_pi_hi = 2 * pi_hi_q

        for i in range(half_i):
            c_th0 = c_th0_list[i]
            trig0 = trig0_list[i]
            i_sym = nt_m1 - i
            has_sym = i_sym != i
            base_i = i * n_omega
            base_i_sym = i_sym * n_omega

            for j in range(n_omega):
                c_w0 = c_w0_list[j]
                j_sym = nw_m1 - j
                base_ij = (base_i + j) * N_ACTIONS
                base_ij_sym = (base_i_sym + j_sym) * N_ACTIONS

                for k in range(N_ACTIONS):
                    guard_oob, te_lo, te_hi, ve_lo, ve_hi, ti_lo, ti_hi, vi_lo, vi_hi = _raw_q30(
                        c_th0, r_th0, c_w0, r_w0, _torques[k], delta_q30, trig0=trig0
                    )
                    oob = guard_oob or (ve_lo < -w_q) or (ve_hi > w_q)
                    pos = base_ij + k
                    if oob:
                        arr_idx_lo[pos] = -1
                        arr_idx_hi[pos] = -1
                        arr_j_lo[pos] = -1
                        arr_j_hi[pos] = -1
                        arr_flags[pos] = FLAG_OUT_OF_BOX
                        if has_sym:
                            pos_sym = base_ij_sym + (8 - k)
                            arr_idx_lo[pos_sym] = -1
                            arr_idx_hi[pos_sym] = -1
                            arr_j_lo[pos_sym] = -1
                            arr_j_hi[pos_sym] = -1
                            arr_flags[pos_sym] = FLAG_OUT_OF_BOX
                        continue

                    stay_ok = (
                        (ti_lo >= -stay_q)
                        and (ti_hi <= stay_q)
                        and (vi_lo >= -stay_q)
                        and (vi_hi <= stay_q)
                    )
                    if te_lo >= 0:
                        ilo = (n_theta * (pi_hi_q + te_lo)) // two_pi_hi
                    else:
                        ilo = (n_theta * (pi_lo_q + te_lo)) // two_pi_lo
                    if te_hi >= 0:
                        ihi = -((-n_theta * (pi_lo_q + te_hi)) // two_pi_lo) - 1
                    else:
                        ihi = -((-n_theta * (pi_hi_q + te_hi)) // two_pi_hi) - 1

                    jlo = (n_omega * (ve_lo + w_q)) // two_w
                    jhi = -((-n_omega * (ve_hi + w_q)) // two_w) - 1
                    if jlo < 0:
                        jlo = 0
                    if jhi >= n_omega:
                        jhi = nw_m1
                    if jhi < jlo:
                        jhi = jlo

                    fl = (
                        (FLAG_STAY_BOX_OK if stay_ok else 0)
                        | (FLAG_WRAPPED_SEAM if (ilo < 0 or ihi >= n_theta) else 0)
                    )
                    arr_idx_lo[pos] = ilo
                    arr_idx_hi[pos] = ihi
                    arr_j_lo[pos] = jlo
                    arr_j_hi[pos] = jhi
                    arr_flags[pos] = fl

                    if has_sym:
                        # Bit-for-bit exact mirror symmetry of plan_q30 flow!
                        s_ilo = nt_m1 - ihi
                        s_ihi = nt_m1 - ilo
                        s_jlo = nw_m1 - jhi
                        s_jhi = nw_m1 - jlo
                        s_fl = (
                            (FLAG_STAY_BOX_OK if stay_ok else 0)
                            | (FLAG_WRAPPED_SEAM if (s_ilo < 0 or s_ihi >= n_theta) else 0)
                        )
                        pos_sym = base_ij_sym + (8 - k)
                        arr_idx_lo[pos_sym] = s_ilo
                        arr_idx_hi[pos_sym] = s_ihi
                        arr_j_lo[pos_sym] = s_jlo
                        arr_j_hi[pos_sym] = s_jhi
                        arr_flags[pos_sym] = s_fl

        return TransitionGrid(
            n_theta=n_theta,
            n_omega=n_omega,
            delta_num=delta_num,
            delta_den=delta_den,
            idx_lo=arr_idx_lo,
            idx_hi=arr_idx_hi,
            j_lo=arr_j_lo,
            j_hi=arr_j_hi,
            flags=arr_flags,
            flow_mode="plan_q30",
        )

    # Independent taylor12 engine
    delta_d = _delta_to_scaled(delta_num, delta_den)
    t0_bounds = [cell_angle_bounds_scaled(i, n_theta) for i in range(half_i)]
    trig0_table: list[tuple[int, int, int, int]] = []
    for t0_lo, t0_hi in t0_bounds:
        th0 = (t0_lo + t0_hi) >> 1
        s_lo, s_hi, c_lo, c_hi = sin_cos_scaled_bounds(th0)
        s_mid = (s_lo + s_hi) >> 1
        eps_s = max(s_mid - s_lo, s_hi - s_mid)
        c_mid = (c_lo + c_hi) >> 1
        eps_c = max(c_mid - c_lo, c_hi - c_mid)
        trig0_table.append((s_mid, c_mid, eps_s, eps_c))

    v0_bounds = [cell_velocity_bounds_scaled(j, n_omega) for j in range(n_omega)]
    _raw = _ode_4substeps_raw
    _torques = TORQUE_D
    stay_d = STAY_D
    pi_lo_d = PI_LO_D
    pi_hi_d = PI_HI_D
    two_pi_lo = 2 * pi_lo_d
    two_pi_hi = 2 * pi_hi_d
    w_d = W_D
    two_w_d = 2 * w_d

    for i in range(half_i):
        t0_lo, t0_hi = t0_bounds[i]
        t_in_stay = (t0_lo >= -stay_d) and (t0_hi <= stay_d)
        trig0 = trig0_table[i]
        i_sym = nt_m1 - i
        has_sym = i_sym != i
        base_i = i * n_omega
        base_i_sym = i_sym * n_omega

        for j in range(n_omega):
            v0_lo, v0_hi = v0_bounds[j]
            need_inter = t_in_stay and (v0_lo >= -stay_d) and (v0_hi <= stay_d)
            j_sym = nw_m1 - j
            base_ij = (base_i + j) * N_ACTIONS
            base_ij_sym = (base_i_sym + j_sym) * N_ACTIONS

            for k in range(N_ACTIONS):
                te_lo, te_hi, ve_lo, ve_hi, ti_lo, ti_hi, vi_lo, vi_hi = _raw(
                    t0_lo,
                    t0_hi,
                    v0_lo,
                    v0_hi,
                    _torques[k],
                    delta_d,
                    trig0=trig0,
                    compute_inter=need_inter,
                )
                stay_ok = (
                    need_inter
                    and (ti_lo >= -stay_d)
                    and (ti_hi <= stay_d)
                    and (vi_lo >= -stay_d)
                    and (vi_hi <= stay_d)
                )
                if te_lo >= 0:
                    ilo = ((te_lo + pi_hi_d) * n_theta) // two_pi_hi
                else:
                    ilo = ((te_lo + pi_lo_d) * n_theta) // two_pi_lo
                if te_hi >= 0:
                    ihi = ((te_hi + pi_lo_d) * n_theta) // two_pi_lo
                else:
                    ihi = ((te_hi + pi_hi_d) * n_theta) // two_pi_hi

                if ve_lo < -w_d or ve_hi > w_d:
                    oob = True
                    jlo = -1
                    jhi = -1
                else:
                    oob = False
                    jlo = ((ve_lo + w_d) * n_omega) // two_w_d
                    jhi = ((ve_hi + w_d) * n_omega) // two_w_d
                    if jlo >= n_omega:
                        jlo = nw_m1
                    if jhi >= n_omega:
                        jhi = nw_m1

                fl = (
                    (FLAG_OUT_OF_BOX if oob else 0)
                    | (FLAG_STAY_BOX_OK if stay_ok else 0)
                    | (FLAG_WRAPPED_SEAM if (ilo < 0 or ihi >= n_theta) else 0)
                )
                pos = base_ij + k
                arr_idx_lo[pos] = ilo
                arr_idx_hi[pos] = ihi
                arr_j_lo[pos] = jlo
                arr_j_hi[pos] = jhi
                arr_flags[pos] = fl

                if has_sym:
                    nte_lo = -te_hi
                    nte_hi = -te_lo
                    if nte_lo >= 0:
                        s_ilo = ((nte_lo + pi_hi_d) * n_theta) // two_pi_hi
                    else:
                        s_ilo = ((nte_lo + pi_lo_d) * n_theta) // two_pi_lo
                    if nte_hi >= 0:
                        s_ihi = ((nte_hi + pi_lo_d) * n_theta) // two_pi_lo
                    else:
                        s_ihi = ((nte_hi + pi_hi_d) * n_theta) // two_pi_hi

                    if oob:
                        s_jlo = -1
                        s_jhi = -1
                    else:
                        s_jlo = ((-ve_hi + w_d) * n_omega) // two_w_d
                        s_jhi = ((-ve_lo + w_d) * n_omega) // two_w_d
                        if s_jlo >= n_omega:
                            s_jlo = nw_m1
                        if s_jhi >= n_omega:
                            s_jhi = nw_m1

                    s_fl = (
                        (FLAG_OUT_OF_BOX if oob else 0)
                        | (FLAG_STAY_BOX_OK if stay_ok else 0)
                        | (FLAG_WRAPPED_SEAM if (s_ilo < 0 or s_ihi >= n_theta) else 0)
                    )
                    pos_sym = base_ij_sym + (8 - k)
                    arr_idx_lo[pos_sym] = s_ilo
                    arr_idx_hi[pos_sym] = s_ihi
                    arr_j_lo[pos_sym] = s_jlo
                    arr_j_hi[pos_sym] = s_jhi
                    arr_flags[pos_sym] = s_fl

    return TransitionGrid(
        n_theta=n_theta,
        n_omega=n_omega,
        delta_num=delta_num,
        delta_den=delta_den,
        idx_lo=arr_idx_lo,
        idx_hi=arr_idx_hi,
        j_lo=arr_j_lo,
        j_hi=arr_j_hi,
        flags=arr_flags,
        flow_mode="taylor12",
    )


# ---------------------------------------------------------------------------
# Exact cell action-set bounding (Q4.11 MLP, table, small_table, tree, hand)
# ---------------------------------------------------------------------------


class CompiledQ411MLP:
    """Compiled exact integer IBP verifier supporting `box_ibp`, `per_m_ibp`, and `exact_enum`."""

    def __init__(self, ctrl: dict[str, Any]) -> None:
        self.dims: tuple[int, ...] = tuple(ctrl["dims"])
        self.n_layers: int = len(self.dims) - 1
        self.hidden_weights: list[tuple[tuple[int, ...], ...]] = [
            tuple(tuple(row) for row in ctrl["weights"][l]) for l in range(self.n_layers - 1)
        ]
        self.hidden_biases_shifted: list[tuple[int, ...]] = [
            tuple(b << Q_SHIFT for b in ctrl["biases"][l]) for l in range(self.n_layers - 1)
        ]
        w_out = ctrl["weights"][-1]
        b_out = ctrl["biases"][-1]
        h_last = self.dims[-2]

        diff_rows: list[list[tuple[int, tuple[int, ...], int]]] = [[] for _ in range(N_ACTIONS)]
        for k in range(N_ACTIONS):
            pairs: list[tuple[int, tuple[int, ...], int]] = []
            wk = w_out[k]
            bk = b_out[k]
            for j in range(N_ACTIONS):
                if j == k:
                    continue
                wj = w_out[j]
                dw = tuple(wj[r] - wk[r] for r in range(h_last))
                db = (b_out[j] - bk) << Q_SHIFT
                pairs.append((j, dw, db))
            diff_rows[k] = pairs
        self.diff_rows = diff_rows

    def ibp_mask(
        self,
        s_lo: int,
        s_hi: int,
        c_lo: int,
        c_hi: int,
        w_lo: int,
        w_hi: int,
    ) -> int:
        """Exact 9-bit mask of actions NOT ruled out over integer box `[s_lo,s_hi]x[c_lo,c_hi]x[w_lo,w_hi]`."""
        cur_lo = [s_lo, c_lo, w_lo]
        cur_hi = [s_hi, c_hi, w_hi]
        q_shift = Q_SHIFT

        for w_mat, b_sh in zip(self.hidden_weights, self.hidden_biases_shifted):
            nxt_lo: list[int] = []
            nxt_hi: list[int] = []
            for row, b_val in zip(w_mat, b_sh):
                acc_lo = b_val
                acc_hi = b_val
                for w_val, x_lo, x_hi in zip(row, cur_lo, cur_hi):
                    if w_val >= 0:
                        acc_lo += w_val * x_lo
                        acc_hi += w_val * x_hi
                    else:
                        acc_lo += w_val * x_hi
                        acc_hi += w_val * x_lo
                sh_lo = acc_lo >> q_shift
                sh_hi = acc_hi >> q_shift
                nxt_lo.append(sh_lo if sh_lo > 0 else 0)
                nxt_hi.append(sh_hi if sh_hi > 0 else 0)
            cur_lo = nxt_lo
            cur_hi = nxt_hi

        mask = 0
        for k in range(N_ACTIONS):
            ruled_out = False
            for j, dw, db in self.diff_rows[k]:
                lb = db
                for w_val, x_lo, x_hi in zip(dw, cur_lo, cur_hi):
                    if w_val >= 0:
                        lb += w_val * x_lo
                    else:
                        lb += w_val * x_hi
                if (j < k and lb >= 0) or (j > k and lb > 0):
                    ruled_out = True
                    break
            if not ruled_out:
                mask |= 1 << k
        return mask

    def allowed_mask_for_bins(
        self,
        sin_vals: Sequence[int],
        cos_vals: Sequence[int],
        w_lo: int,
        w_hi: int,
        *,
        ibp_mode: str = "exact_enum",
        exact_refinement: bool | None = None,
    ) -> int:
        """Deterministic Plan §2.4 action-mask computation over `bins x [w_lo, w_hi]`.

        Modes:
          - `box_ibp`: single 3D box `[min s, max s] x [min c, max c] x [w_lo, w_hi]`.
          - `per_m_ibp`: union over discrete `(s_q, c_q)` in `bins` of 1D IBP on `[w_lo, w_hi]`.
          - `exact_enum`: exact union of `k*(s_q, c_q, w_q)` over all `(s_q, c_q, w_q)` via
            sound 3D IBP -> per-`m` 1D IBP + complete branch-and-bound integer bisection.
        """
        if exact_refinement is not None:
            ibp_mode = "exact_enum" if exact_refinement else "box_ibp"
        if ibp_mode not in SUPPORTED_IBP_MODES:
            raise ValueError(f"Unsupported ibp_mode={ibp_mode!r}")

        s_min = min(sin_vals)
        s_max = max(sin_vals)
        c_min = min(cos_vals)
        c_max = max(cos_vals)

        coarse = self.ibp_mask(s_min, s_max, c_min, c_max, w_lo, w_hi)
        if ibp_mode == "box_ibp" or (coarse & (coarse - 1)) == 0:
            return coarse

        if ibp_mode == "per_m_ibp":
            mask = 0
            seen_pairs: set[tuple[int, int]] = set()
            for s_q, c_q in zip(sin_vals, cos_vals):
                pair = (s_q, c_q)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                mask |= self.ibp_mask(s_q, s_q, c_q, c_q, w_lo, w_hi)
                if mask == coarse:
                    return mask
            return mask

        # ibp_mode == "exact_enum": complete branch-and-bound integer bisection (zero split cap loss)
        found_mask = 0
        seen_pairs = set()
        for s_q, c_q in zip(sin_vals, cos_vals):
            pair = (s_q, c_q)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)

            stack: list[tuple[int, int]] = [(w_lo, w_hi)]
            while stack:
                lo, hi = stack.pop()
                m_box = self.ibp_mask(s_q, s_q, c_q, c_q, lo, hi)
                if (m_box & ~found_mask) == 0:
                    continue
                if (m_box & (m_box - 1)) == 0 or lo == hi:
                    found_mask |= m_box
                    if found_mask == coarse:
                        return found_mask
                    continue
                mid = (lo + hi) >> 1
                stack.append((mid + 1, hi))
                stack.append((lo, mid))
        return found_mask


def _allowed_mask_table(
    ctrl: dict[str, Any],
    i: int,
    j: int,
    n_theta: int,
    n_omega: int,
    rho_theta_num: int,
    rho_theta_den: int,
    rho_omega_num: int,
    rho_omega_den: int,
) -> int:
    """Exact sound action mask for table / small_table controllers."""
    t_nt = int(ctrl["n_theta"])
    t_nw = int(ctrl["n_omega"])
    actions = ctrl["actions"]
    is_flat = len(actions) == t_nt * t_nw and is_exact_int(actions[0])

    def _lookup(ti: int, tj: int) -> int:
        if is_flat:
            return int(actions[ti * t_nw + tj])
        return int(actions[ti][tj])

    if ctrl.get("direct_cell_index", False) and t_nt == n_theta and t_nw == n_omega:
        return 1 << _lookup(i, j)

    rho_theta = Fraction(rho_theta_num, rho_theta_den)
    ds = rho_theta / (2 * PI_LO)
    u_t_lo = t_nt * (Fraction(i, n_theta) - ds)
    u_t_hi = t_nt * (Fraction(i + 1, n_theta) + ds)
    ti_start = frac_floor(u_t_lo)
    ti_end = frac_floor(u_t_hi)
    if ti_end - ti_start + 1 >= t_nt:
        ti_list = list(range(t_nt))
    else:
        ti_list = sorted({ti % t_nt for ti in range(ti_start, ti_end + 1)})

    rho_omega = Fraction(rho_omega_num, rho_omega_den)
    v_lo = max(Fraction(-1), Fraction(2 * j - n_omega, n_omega) - rho_omega)
    v_hi = min(Fraction(1), Fraction(2 * (j + 1) - n_omega, n_omega) + rho_omega)
    u_w_lo = (v_lo + 1) * Fraction(t_nw, 2)
    u_w_hi = (v_hi + 1) * Fraction(t_nw, 2)
    tj_start = max(0, frac_ceil(u_w_lo) - 1)
    tj_end = min(t_nw - 1, frac_floor(u_w_hi))
    if tj_start > tj_end:
        tj_start = max(0, min(t_nw - 1, frac_floor(u_w_lo)))
        tj_end = max(0, min(t_nw - 1, frac_floor(u_w_hi)))

    mask = 0
    for ti in ti_list:
        for tj in range(tj_start, tj_end + 1):
            mask |= 1 << _lookup(ti, tj)
    return mask


def _allowed_mask_tree(
    ctrl: dict[str, Any],
    sin_vals: Sequence[int],
    cos_vals: Sequence[int],
    w_lo: int,
    w_hi: int,
) -> int:
    """Exact sound action mask for an axis-aligned integer decision tree on `(s_q, c_q, w_q)`."""
    nodes = ctrl["nodes"]
    root = int(ctrl.get("root", 0))
    mask = 0
    seen_pairs: set[tuple[int, int]] = set()
    for s_q, c_q in zip(sin_vals, cos_vals):
        pair = (s_q, c_q)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        stack: list[tuple[int, int, int]] = [(root, w_lo, w_hi)]
        while stack:
            nid, lo, hi = stack.pop()
            node = nodes[nid]
            if "action" in node:
                mask |= 1 << int(node["action"])
                continue
            feat = int(node["feature"])
            thresh = int(node["threshold"])
            if feat == 0:
                stack.append((int(node["left"]) if s_q <= thresh else int(node["right"]), lo, hi))
            elif feat == 1:
                stack.append((int(node["left"]) if c_q <= thresh else int(node["right"]), lo, hi))
            else:
                if hi <= thresh:
                    stack.append((int(node["left"]), lo, hi))
                elif lo > thresh:
                    stack.append((int(node["right"]), lo, hi))
                else:
                    stack.append((int(node["left"]), lo, thresh))
                    stack.append((int(node["right"]), thresh + 1, hi))
    return mask


def _allowed_mask_hand(
    ctrl: dict[str, Any],
    sin_vals: Sequence[int],
    cos_vals: Sequence[int],
    w_lo: int,
    w_hi: int,
) -> int:
    """Exact sound action mask for an integer hand controller over finite discrete `M_cell(i) x [w_lo, w_hi]`."""
    mask = 0
    seen_pairs: set[tuple[int, int]] = set()
    for s_q, c_q in zip(sin_vals, cos_vals):
        pair = (s_q, c_q)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        for w_q in range(w_lo, w_hi + 1):
            mask |= 1 << eval_hand(ctrl, s_q, c_q, w_q)
            if mask == (1 << N_ACTIONS) - 1:
                return mask
    return mask


def _resolve_ibp_mode(
    ctrl: dict[str, Any],
    ibp_mode: str | None,
    exact_refinement: bool | None,
) -> str:
    if ibp_mode is not None:
        if ibp_mode not in SUPPORTED_IBP_MODES:
            raise ValueError(f"Unsupported ibp_mode={ibp_mode!r}")
        return ibp_mode
    ctrl_mode = ctrl.get("ibp_mode")
    if isinstance(ctrl_mode, str) and ctrl_mode in SUPPORTED_IBP_MODES:
        return ctrl_mode
    if exact_refinement is False:
        return "box_ibp"
    return "exact_enum"


def allowed_actions_mask_for_cell(
    spec_dict: dict[str, Any],
    i: int,
    j: int,
    *,
    compiled_mlp: CompiledQ411MLP | None = None,
    bins_cache: Sequence[Sequence[int]] | None = None,
    w_range_cache: Sequence[tuple[int, int]] | None = None,
    ibp_mode: str | None = None,
    exact_refinement: bool | None = None,
) -> int:
    """Compute exact sound 9-bit action mask for cell `(i, j)` under any supported controller kind."""
    if "plant" in spec_dict or "model" in spec_dict or "grid" in spec_dict or "trig_table" in spec_dict:
        ok, norm, errs = normalize_spec(spec_dict)
        if not ok or norm is None:
            raise ValueError(f"Invalid spec: {errs}")
        spec_dict = norm

    ctrl = spec_dict["controller"]
    kind = ctrl["kind"]
    n_theta = int(spec_dict["n_theta"])
    n_omega = int(spec_dict["n_omega"])
    rho_t_n = int(spec_dict.get("rho_theta_num", RHO_THETA_NUM))
    rho_t_d = int(spec_dict.get("rho_theta_den", RHO_THETA_DEN))
    rho_w_n = int(spec_dict.get("rho_omega_num", RHO_OMEGA_NUM))
    rho_w_d = int(spec_dict.get("rho_omega_den", RHO_OMEGA_DEN))

    if kind in ("table", "small_table"):
        return _allowed_mask_table(ctrl, i, j, n_theta, n_omega, rho_t_n, rho_t_d, rho_w_n, rho_w_d)

    m_trig = int(spec_dict.get("m_trig", M_TRIG_DEFAULT))
    sin_table = spec_dict["sin_table"]
    cos_table = spec_dict["cos_table"]

    bins = bins_cache[i] if bins_cache is not None else angle_bin_set(i, n_theta, m_trig, rho_t_n, rho_t_d)
    w_lo, w_hi = (
        w_range_cache[j]
        if w_range_cache is not None
        else velocity_q_range(j, n_omega, rho_w_n, rho_w_d)
    )
    sin_vals = [sin_table[m] for m in bins]
    cos_vals = [cos_table[m] for m in bins]

    if kind == "q411_mlp":
        mlp = compiled_mlp if compiled_mlp is not None else CompiledQ411MLP(ctrl)
        resolved_mode = _resolve_ibp_mode(ctrl, ibp_mode, exact_refinement)
        return mlp.allowed_mask_for_bins(sin_vals, cos_vals, w_lo, w_hi, ibp_mode=resolved_mode)
    if kind == "tree":
        return _allowed_mask_tree(ctrl, sin_vals, cos_vals, w_lo, w_hi)
    if kind == "hand":
        return _allowed_mask_hand(ctrl, sin_vals, cos_vals, w_lo, w_hi)
    raise ValueError(f"Unsupported controller kind: {kind!r}")


# ---------------------------------------------------------------------------
# Spec & trig validation helper
# ---------------------------------------------------------------------------


def _validate_spec_and_trig(
    raw_spec: Any,
) -> tuple[bool, dict[str, Any] | None, list[str], list[dict[str, Any]]]:
    violations: list[str] = []
    details: list[dict[str, Any]] = []

    ok_norm, spec_dict, norm_errs = normalize_spec(raw_spec)
    if not ok_norm or spec_dict is None:
        return (
            False,
            None,
            [INVALID_SPEC],
            [{"code": INVALID_SPEC, "detail": "; ".join(norm_errs)}],
        )

    n_theta = spec_dict.get("n_theta")
    n_omega = spec_dict.get("n_omega")
    if not is_exact_int(n_theta) or n_theta <= 0 or not is_exact_int(n_omega) or n_omega <= 0:
        violations.append(INVALID_SPEC)
        details.append({"code": INVALID_SPEC, "detail": "n_theta and n_omega must be positive ints"})

    delta_num = spec_dict.get("delta_num", DEFAULT_DELTA_NUM)
    delta_den = spec_dict.get("delta_den", DEFAULT_DELTA_DEN)
    if not is_exact_int(delta_num) or not is_exact_int(delta_den) or delta_den <= 0 or delta_num < 0:
        violations.append(INVALID_SPEC)
        details.append({"code": INVALID_SPEC, "detail": "invalid delta_num/delta_den"})

    for num_k, den_k, d_num, d_den in (
        ("rho_theta_num", "rho_theta_den", RHO_THETA_NUM, RHO_THETA_DEN),
        ("rho_omega_num", "rho_omega_den", RHO_OMEGA_NUM, RHO_OMEGA_DEN),
    ):
        rn = spec_dict.get(num_k, d_num)
        rd = spec_dict.get(den_k, d_den)
        if not is_exact_int(rn) or not is_exact_int(rd) or rd <= 0 or rn < 0:
            violations.append(INVALID_SPEC)
            details.append({"code": INVALID_SPEC, "detail": f"invalid {num_k}/{den_k}"})

    ctrl_ok, ctrl_errs = validate_controller(spec_dict.get("controller"))
    if not ctrl_ok:
        violations.append(INVALID_SPEC)
        details.append({"code": INVALID_SPEC, "detail": "; ".join(ctrl_errs)})
    elif spec_dict.get("require_s1_weight_cap", False):
        w_cnt = controller_weight_count(spec_dict["controller"])
        if w_cnt > S1_MAX_WEIGHTS:
            violations.append(WEIGHT_CAP_EXCEEDED)
            details.append(
                {
                    "code": WEIGHT_CAP_EXCEEDED,
                    "detail": f"weight_count={w_cnt} exceeds S1 cap {S1_MAX_WEIGHTS}",
                }
            )

    # Always verify trig table independently (zero float trust)
    m_trig = spec_dict.get("m_trig", M_TRIG_DEFAULT)
    trig_res = verify_trig_table(
        spec_dict.get("sin_table"),
        spec_dict.get("cos_table"),
        m_trig=m_trig,
    )
    if not trig_res.table_valid:
        violations.append(BAD_TRIG_TABLE)
        details.append(
            {
                "code": BAD_TRIG_TABLE,
                "bad_trig_indices": list(trig_res.bad_trig_indices[:32]),
                "bad_count": len(trig_res.bad_trig_indices),
                "errors": list(trig_res.errors[:16]),
            }
        )

    return len(violations) == 0, spec_dict, list(dict.fromkeys(violations)), details


# ---------------------------------------------------------------------------
# Full certification / evaluation (Plan §2.4 & §2.5)
# ---------------------------------------------------------------------------


def _iter_successors(idx_lo: int, idx_hi: int, j_lo: int, j_hi: int, n_theta: int, n_omega: int) -> list[int]:
    if idx_hi - idx_lo + 1 >= n_theta:
        i_vals: Sequence[int] = range(n_theta)
    else:
        i_seen: set[int] = set()
        i_list: list[int] = []
        for idx in range(idx_lo, idx_hi + 1):
            im = idx % n_theta
            if im not in i_seen:
                i_seen.add(im)
                i_list.append(im)
        i_vals = i_list
    out: list[int] = []
    for im in i_vals:
        base = im * n_omega
        for jm in range(j_lo, j_hi + 1):
            out.append(base + jm)
    return out


def certify_controller(
    spec_dict: dict[str, Any],
    *,
    transitions: TransitionGrid | None = None,
    flow_mode: str = DEFAULT_FLOW_MODE,
    ibp_mode: str | None = None,
    exact_refinement: bool | None = None,
) -> dict[str, Any]:
    """Run full exact Checker A evaluation/certification on a flat or nested Plan §2.5 spec.

    Refuses to certify any cell if the trig table or spec fails validation.
    Emits `r9-swing-cert-v1` with canonical Plan §2.5 `verdict_report`, packed `<BBH`
    `cell_mask_sha256`, packed `<H` `allowed_mask_sha256`, and backwards-compatible `summary`.
    """
    _check_flow_mode(flow_mode)
    ok, norm_spec, violations, details = _validate_spec_and_trig(spec_dict)
    raw_digest = canonical_digest(spec_dict) if isinstance(spec_dict, dict) else ""
    if not ok or norm_spec is None:
        return {
            "schema": CERT_SCHEMA_VERSION,
            "spec_schema": SCHEMA_VERSION,
            "flow_mode": flow_mode,
            "ibp_mode": ibp_mode or "box_ibp",
            "n_theta": (norm_spec or {}).get("n_theta", 0) if isinstance(norm_spec, dict) else 0,
            "n_omega": (norm_spec or {}).get("n_omega", 0) if isinstance(norm_spec, dict) else 0,
            "spec_digest": raw_digest,
            "valid": False,
            "violations": violations,
            "violation_details": details,
            "good_cells": [],
            "ranks": [],
            "stay_cells": [],
            "allowed_masks": [],
            "cell_mask_sha256": "",
            "allowed_mask_sha256": "",
            "verdict_report": {
                "checker_id": "checker_a",
                "flow_mode": flow_mode,
                "ibp_mode": ibp_mode or "box_ibp",
                "trig_table_ok": BAD_TRIG_TABLE not in violations,
                "good_cells": 0,
                "total_cells": 0,
                "good_fraction_num": 0,
                "good_fraction_den": 0,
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
            },
            "summary": {
                "table_valid": BAD_TRIG_TABLE not in violations,
                "flow_mode": flow_mode,
                "ibp_mode": ibp_mode or "box_ibp",
                "good_count": 0,
                "stay_count": 0,
                "stay_invariant_covers_goal": False,
                "stay_covers_target_hit": False,
                "start_all_good": False,
                "start_box_all_good": False,
                "tube_from_start_cells": 0,
                "reachable_from_start_count": 0,
            },
        }

    n_theta = int(norm_spec["n_theta"])
    n_omega = int(norm_spec["n_omega"])
    n_cells = n_theta * n_omega
    delta_num = int(norm_spec.get("delta_num", DEFAULT_DELTA_NUM))
    delta_den = int(norm_spec.get("delta_den", DEFAULT_DELTA_DEN))
    m_trig = int(norm_spec.get("m_trig", M_TRIG_DEFAULT))
    rho_t_n = int(norm_spec.get("rho_theta_num", RHO_THETA_NUM))
    rho_t_d = int(norm_spec.get("rho_theta_den", RHO_THETA_DEN))
    rho_w_n = int(norm_spec.get("rho_omega_num", RHO_OMEGA_NUM))
    rho_w_d = int(norm_spec.get("rho_omega_den", RHO_OMEGA_DEN))

    if transitions is not None and (
        transitions.n_theta != n_theta
        or transitions.n_omega != n_omega
        or transitions.delta_num != delta_num
        or transitions.delta_den != delta_den
        or transitions.flow_mode != flow_mode
    ):
        raise ValueError("Provided TransitionGrid does not match spec grid, delta, or flow_mode")

    ctrl = norm_spec["controller"]
    resolved_ibp = _resolve_ibp_mode(ctrl, ibp_mode, exact_refinement)
    compiled_mlp = CompiledQ411MLP(ctrl) if ctrl["kind"] == "q411_mlp" else None
    bins_cache = [angle_bin_set(i, n_theta, m_trig, rho_t_n, rho_t_d) for i in range(n_theta)]
    w_range_cache = [velocity_q_range(j, n_omega, rho_w_n, rho_w_d) for j in range(n_omega)]

    # Precompute on-demand geometry/trig if TransitionGrid not provided
    delta_q30 = _delta_to_q30(delta_num, delta_den) if flow_mode == "plan_q30" else 0
    delta_d = _delta_to_scaled(delta_num, delta_den) if flow_mode == "taylor12" else 0
    q30_c_th: list[int] | None = None
    q30_c_w: list[int] | None = None
    q30_trig0: list[tuple[int, int] | None] | None = None
    q30_r_th0 = 0
    q30_r_w0 = 0
    t0_bounds = None
    v0_bounds = None
    trig0_table = None

    if transitions is None:
        if flow_mode == "plan_q30":
            q30_r_th0 = (PI_HI_Q30 + n_theta - 1) // n_theta + PI_RAD_Q30 + 1
            q30_r_w0 = (W_Q30 + n_omega - 1) // n_omega + 1
            q30_c_th = [tdiv(PI_MID_Q30 * (2 * i + 1 - n_theta), n_theta) for i in range(n_theta)]
            q30_trig0 = [sin_cos_q30(ct) for ct in q30_c_th]
            q30_c_w = [tdiv(W_Q30 * (2 * j + 1 - n_omega), n_omega) for j in range(n_omega)]
        else:
            t0_bounds = [cell_angle_bounds_scaled(i, n_theta) for i in range(n_theta)]
            v0_bounds = [cell_velocity_bounds_scaled(j, n_omega) for j in range(n_omega)]
            trig0_table = []
            for t0_lo, t0_hi in t0_bounds:
                th0 = (t0_lo + t0_hi) >> 1
                s_lo, s_hi, c_lo, c_hi = sin_cos_scaled_bounds(th0)
                s_mid = (s_lo + s_hi) >> 1
                eps_s = max(s_mid - s_lo, s_hi - s_mid)
                c_mid = (c_lo + c_hi) >> 1
                eps_c = max(c_mid - c_lo, c_hi - c_mid)
                trig0_table.append((s_mid, c_mid, eps_s, eps_c))

    goal_inside = goal_wholly_inside_cells(n_theta, n_omega)
    goal_inside_set = set(goal_inside)
    goal_inter = goal_intersecting_cells(n_theta, n_omega)
    stay_outer_set = set(stay_outer_cells(n_theta, n_omega))
    start_cells = start_intersecting_cells(n_theta, n_omega)

    allowed_masks = [0] * n_cells
    succ_lists: list[list[int] | None] = [None] * n_cells
    stay_cand = bytearray(n_cells)

    for i in range(n_theta):
        base_i = i * n_omega
        for j in range(n_omega):
            cid = base_i + j
            mask = allowed_actions_mask_for_cell(
                norm_spec,
                i,
                j,
                compiled_mlp=compiled_mlp,
                bins_cache=bins_cache,
                w_range_cache=w_range_cache,
                ibp_mode=resolved_ibp,
            )
            allowed_masks[cid] = mask
            if mask == 0:
                continue

            any_oob = False
            all_stay_ok = cid in stay_outer_set
            succ_set: set[int] = set()
            for k in range(N_ACTIONS):
                if not (mask & (1 << k)):
                    continue
                if transitions is not None:
                    oob, stay_ok, _, ilo, ihi, jlo, jhi = transitions.get(i, j, k)
                elif flow_mode == "plan_q30":
                    assert q30_c_th is not None and q30_c_w is not None and q30_trig0 is not None
                    guard_oob, te_lo, te_hi, ve_lo, ve_hi, ti_lo, ti_hi, vi_lo, vi_hi = _q30_flow_raw(
                        q30_c_th[i],
                        q30_r_th0,
                        q30_c_w[j],
                        q30_r_w0,
                        TORQUE_Q30[k],
                        delta_q30,
                        trig0=q30_trig0[i],
                    )
                    if guard_oob:
                        oob = True
                        stay_ok = False
                        ilo = ihi = jlo = jhi = -1
                    else:
                        oob, jlo, jhi = vel_rows_q30(ve_lo, ve_hi, n_omega)
                        if oob:
                            stay_ok = False
                            ilo = ihi = -1
                        else:
                            ilo, ihi = wrap_cols_q30(te_lo, te_hi, n_theta)
                            stay_ok = (
                                (ti_lo >= -STAY_Q30)
                                and (ti_hi <= STAY_Q30)
                                and (vi_lo >= -STAY_Q30)
                                and (vi_hi <= STAY_Q30)
                            )
                else:
                    assert t0_bounds is not None and v0_bounds is not None and trig0_table is not None
                    t0_lo, t0_hi = t0_bounds[i]
                    v0_lo, v0_hi = v0_bounds[j]
                    enc = ode_enclosure_4substeps(
                        t0_lo, t0_hi, v0_lo, v0_hi, k, delta_d, trig0=trig0_table[i]
                    )
                    ilo, ihi = angle_interval_to_unwrapped_indices(enc.t_end_lo, enc.t_end_hi, n_theta)
                    oob, jlo, jhi = velocity_interval_to_indices(enc.v_end_lo, enc.v_end_hi, n_omega)
                    stay_ok = enc.stay_box_ok

                if not stay_ok:
                    all_stay_ok = False
                if oob:
                    any_oob = True
                else:
                    succ_set.update(_iter_successors(ilo, ihi, jlo, jhi, n_theta, n_omega))

            if not any_oob:
                succ_lists[cid] = sorted(succ_set)
                if all_stay_ok:
                    stay_cand[cid] = 1

    # 1. Least fixed point for reachability (good + exact minimum steps rank)
    ranks = [-1] * n_cells
    for g in goal_inside:
        ranks[g] = 0

    rem = array("i", [-1]) * n_cells
    preds: list[list[int]] = [[] for _ in range(n_cells)]
    for cid in range(n_cells):
        if cid in goal_inside_set:
            continue
        succs = succ_lists[cid]
        if succs is None or len(succs) == 0:
            continue
        if cid in succs:
            continue
        rem[cid] = len(succs)
        for s in succs:
            preds[s].append(cid)

    frontier = list(goal_inside)
    step_num = 0
    while frontier:
        next_frontier: list[int] = []
        next_rank = step_num + 1
        for s in frontier:
            for p in preds[s]:
                r_left = rem[p] - 1
                rem[p] = r_left
                if r_left == 0:
                    ranks[p] = next_rank
                    next_frontier.append(p)
        frontier = next_frontier
        step_num = next_rank

    good_cells = [cid for cid in range(n_cells) if ranks[cid] >= 0]
    good_set = set(good_cells)
    max_rank = max((ranks[cid] for cid in good_cells), default=0)

    # 2. Greatest fixed point for stay-at-top forward invariance (inside StayOuterCells)
    in_stay = bytearray(stay_cand)
    stay_preds: dict[int, list[int]] = {}
    prune_q: deque[int] = deque()
    for cid in range(n_cells):
        if not in_stay[cid]:
            continue
        succs = succ_lists[cid]
        if succs is None or any(not in_stay[s] for s in succs):
            prune_q.append(cid)
        else:
            for s in succs:
                stay_preds.setdefault(s, []).append(cid)

    while prune_q:
        bad_cid = prune_q.popleft()
        if not in_stay[bad_cid]:
            continue
        in_stay[bad_cid] = 0
        for p in stay_preds.get(bad_cid, ()):
            if in_stay[p]:
                prune_q.append(p)

    stay_cells = [cid for cid in range(n_cells) if in_stay[cid]]
    stay_set = set(stay_cells)
    stay_covers_goal = len(goal_inter) > 0 and all(cid in stay_set for cid in goal_inter)

    # 3. Canonical Plan §2.4 `tube_from_start_cells` (strictly 0 when not start_box_all_good!)
    start_good_count = sum(1 for cid in start_cells if ranks[cid] >= 0)
    start_all_good = len(start_cells) > 0 and start_good_count == len(start_cells)
    max_rank_start = max((ranks[cid] for cid in start_cells), default=0) if start_all_good else 0

    tube_exits_box = False
    if not start_all_good:
        tube_from_start_cells = 0
        vis_to_goal: set[int] = set()
    else:
        vis_to_goal = set(start_cells)
        q_tg: deque[int] = deque(start_cells)
        while q_tg:
            u = q_tg.popleft()
            if u in goal_inside_set:
                continue
            succs = succ_lists[u]
            if succs is None:
                tube_exits_box = True
                continue
            for s in succs:
                if s not in vis_to_goal:
                    vis_to_goal.add(s)
                    q_tg.append(s)
        tube_from_start_cells = len(vis_to_goal)

    c_mask_sha = compute_cell_mask_sha256(n_theta, n_omega, good_set, stay_set, ranks)
    a_mask_sha = compute_allowed_mask_sha256(n_theta, n_omega, allowed_masks)
    t_sha = trig_table_sha256(norm_spec["sin_table"], norm_spec["cos_table"])
    ctrl_sha = controller_sha256(ctrl)

    verdict_report = {
        "checker_id": "checker_a",
        "flow_mode": flow_mode,
        "ibp_mode": resolved_ibp,
        "trig_table_ok": True,
        "good_cells": len(good_cells),
        "total_cells": n_cells,
        "good_fraction_num": len(good_cells),
        "good_fraction_den": n_cells,
        "start_box_all_good": start_all_good,
        "start_box_good_cells": start_good_count,
        "start_box_total_cells": len(start_cells),
        "max_rank_overall": max_rank,
        "max_rank_start_box": max_rank_start,
        "stay_inv_cells": len(stay_cells),
        "stay_covers_target_hit": stay_covers_goal,
        "tube_from_start_cells": tube_from_start_cells,
        "cell_mask_sha256": c_mask_sha,
        "allowed_mask_sha256": a_mask_sha,
    }

    summary = {
        "table_valid": True,
        "flow_mode": flow_mode,
        "ibp_mode": resolved_ibp,
        "n_theta": n_theta,
        "n_omega": n_omega,
        "total_cells": n_cells,
        "weight_count": controller_weight_count(ctrl),
        "goal_wholly_inside_count": len(goal_inside),
        "goal_intersecting_count": len(goal_inter),
        "good_count": len(good_cells),
        "max_rank": max_rank,
        "max_rank_overall": max_rank,
        "max_rank_start_box": max_rank_start,
        "stay_count": len(stay_cells),
        "stay_invariant_covers_goal": stay_covers_goal,
        "stay_covers_target_hit": stay_covers_goal,
        "start_cells_count": len(start_cells),
        "start_box_good_cells": start_good_count,
        "start_all_good": start_all_good,
        "start_box_all_good": start_all_good,
        "tube_exits_box": tube_exits_box,
        "tube_from_start_cells": tube_from_start_cells,
        "reachable_to_goal_count": tube_from_start_cells,
        "reachable_from_start_count": tube_from_start_cells,
        "reachable_union_stay_count": len(vis_to_goal | stay_set) if start_all_good else 0,
        "cell_mask_sha256": c_mask_sha,
        "allowed_mask_sha256": a_mask_sha,
    }

    return {
        "schema": CERT_SCHEMA_VERSION,
        "spec_schema": SCHEMA_VERSION,
        "flow_mode": flow_mode,
        "ibp_mode": resolved_ibp,
        "n_theta": n_theta,
        "n_omega": n_omega,
        "spec_digest": raw_digest,
        "trig_table_sha256": t_sha,
        "controller_sha256": ctrl_sha,
        "cell_mask_sha256": c_mask_sha,
        "allowed_mask_sha256": a_mask_sha,
        "valid": True,
        "violations": [],
        "violation_details": [],
        "good_cells": good_cells,
        "ranks": ranks,
        "stay_cells": stay_cells,
        "allowed_masks": allowed_masks,
        "verdict_report": verdict_report,
        "summary": summary,
    }


# Plan §2.5 Entrypoint 1 alias
evaluate_controller = certify_controller


# ---------------------------------------------------------------------------
# Independent certificate verification mode (fail-closed)
# ---------------------------------------------------------------------------


def _parse_cell_id(entry: Any, n_theta: int, n_omega: int) -> int | None:
    if is_exact_int(entry):
        return entry if 0 <= entry < n_theta * n_omega else None
    if isinstance(entry, (list, tuple)) and len(entry) == 2:
        i, j = entry
        if is_exact_int(i) and is_exact_int(j) and 0 <= i < n_theta and 0 <= j < n_omega:
            return i * n_omega + j
    if isinstance(entry, str):
        if "," in entry:
            parts = entry.split(",")
            if len(parts) == 2:
                try:
                    i = int(parts[0].strip())
                    j = int(parts[1].strip())
                    if 0 <= i < n_theta and 0 <= j < n_omega:
                        return i * n_omega + j
                except ValueError:
                    return None
        else:
            try:
                cid = int(entry.strip())
                if 0 <= cid < n_theta * n_omega:
                    return cid
            except ValueError:
                return None
    return None


def _parse_ranks(
    raw_ranks: Any, n_theta: int, n_omega: int
) -> tuple[bool, dict[int, int], list[str]]:
    n_cells = n_theta * n_omega
    parsed: dict[int, int] = {}
    errs: list[str] = []
    if isinstance(raw_ranks, list):
        if len(raw_ranks) != n_cells:
            return False, {}, [f"dense ranks length {len(raw_ranks)} != {n_cells}"]
        for cid, r in enumerate(raw_ranks):
            if not is_exact_int(r):
                errs.append(f"non-int rank at cid={cid}")
                continue
            if r < -1:
                errs.append(f"negative rank {r} at cid={cid}")
            elif r >= 0:
                parsed[cid] = r
        return len(errs) == 0, parsed, errs
    if isinstance(raw_ranks, dict):
        for key, r in raw_ranks.items():
            cid = _parse_cell_id(key, n_theta, n_omega)
            if cid is None:
                errs.append(f"invalid cell key {key!r} in ranks")
                continue
            if not is_exact_int(r) or r < 0:
                errs.append(f"invalid rank {r!r} for cell {key!r}")
                continue
            parsed[cid] = r
        return len(errs) == 0, parsed, errs
    return False, {}, ["ranks must be a dense list or dict"]


def _parse_allowed_masks(
    raw_masks: Any, n_theta: int, n_omega: int
) -> tuple[bool, dict[int, int] | list[int] | None, list[str]]:
    if raw_masks is None:
        return True, None, []
    n_cells = n_theta * n_omega
    if isinstance(raw_masks, list):
        if len(raw_masks) != n_cells:
            return False, None, [f"dense allowed_masks length {len(raw_masks)} != {n_cells}"]
        for cid, m in enumerate(raw_masks):
            if not is_exact_int(m) or m < 0 or m >= (1 << N_ACTIONS):
                return False, None, [f"invalid mask {m!r} at cid={cid}"]
        return True, raw_masks, []
    if isinstance(raw_masks, dict):
        parsed: dict[int, int] = {}
        for key, m in raw_masks.items():
            cid = _parse_cell_id(key, n_theta, n_omega)
            if cid is None:
                return False, None, [f"invalid cell key {key!r} in allowed_masks"]
            if not is_exact_int(m) or m < 0 or m >= (1 << N_ACTIONS):
                return False, None, [f"invalid mask {m!r} for cell {key!r}"]
            parsed[cid] = m
        return True, parsed, []
    return False, None, ["allowed_masks must be a dense list, dict, or None"]


def verify_certificate(
    spec_dict: dict[str, Any],
    cert_dict: dict[str, Any],
    *,
    transitions: TransitionGrid | None = None,
    flow_mode: str | None = None,
    ibp_mode: str | None = None,
    check_stay_covers_goal: bool = True,
    require_start_covered: bool = False,
    check_digest: bool = True,
    exact_refinement: bool | None = None,
    max_violation_details: int = 64,
) -> dict[str, Any]:
    """Independently verify a claimed certificate against actual network, trig table, and ODE dynamics.

    Fail-closed on:
      - wrong or missing cert schema (must be `r9-swing-cert-v1` or `r9-swing-pendulum-v1`)
      - missing required certificate keys (`good_cells`, `ranks`, `stay_cells`)
      - spec / cell_mask_sha256 / allowed_mask_sha256 / trig_table_sha256 / controller_sha256 mismatches
      - trig table tolerance failures, controller action omissions, OOB transitions, non-decreasing ranks,
        wrap mismatches, StayOuterCells / inter-sample stay violations, and goal coverage gaps.
    Never short-circuits on digest mismatches: always runs full semantic checks.
    """
    violations: list[str] = []
    details: list[dict[str, Any]] = []

    def _add_violation(code: str, info: dict[str, Any]) -> None:
        if code not in violations:
            violations.append(code)
        if len(details) < max_violation_details:
            rec = {"code": code}
            rec.update(info)
            details.append(rec)

    spec_ok, norm_spec, spec_viols, spec_details = _validate_spec_and_trig(spec_dict)
    for v in spec_viols:
        if v not in violations:
            violations.append(v)
    for d in spec_details:
        if len(details) < max_violation_details:
            details.append(d)

    if not spec_ok or norm_spec is None:
        return {
            "valid": False,
            "violations": violations,
            "violation_details": details,
            "summary": {"table_valid": BAD_TRIG_TABLE not in violations},
        }

    if not isinstance(cert_dict, dict):
        _add_violation(INVALID_CERT_SCHEMA, {"detail": "cert_dict must be a dict"})
        return {"valid": False, "violations": violations, "violation_details": details, "summary": {}}

    # Fail-closed schema check (never silently accept wrong/missing schema!)
    cert_schema = cert_dict.get("schema")
    if cert_schema not in (CERT_SCHEMA_VERSION, SCHEMA_VERSION):
        _add_violation(
            SCHEMA_MISMATCH,
            {
                "claimed_schema": cert_schema,
                "expected_schemas": [CERT_SCHEMA_VERSION, SCHEMA_VERSION],
            },
        )
        return {"valid": False, "violations": violations, "violation_details": details, "summary": {}}

    # Fail-closed required-field check (never silently default missing keys to []!)
    missing_fields = [k for k in ("good_cells", "ranks", "stay_cells") if k not in cert_dict]
    if missing_fields:
        _add_violation(
            INVALID_CERT_SCHEMA,
            {"missing_required_fields": missing_fields},
        )
        return {"valid": False, "violations": violations, "violation_details": details, "summary": {}}

    n_theta = int(norm_spec["n_theta"])
    n_omega = int(norm_spec["n_omega"])
    n_cells = n_theta * n_omega
    cert_grid = cert_dict.get("grid") if isinstance(cert_dict.get("grid"), dict) else {}
    cert_nt = cert_dict.get("n_theta", cert_grid.get("n_theta"))
    cert_nw = cert_dict.get("n_omega", cert_grid.get("n_omega"))
    if cert_nt != n_theta or cert_nw != n_omega:
        _add_violation(
            GRID_MISMATCH,
            {"spec_grid": [n_theta, n_omega], "cert_grid": [cert_nt, cert_nw]},
        )
        return {"valid": False, "violations": violations, "violation_details": details, "summary": {}}

    resolved_flow = flow_mode if flow_mode is not None else cert_dict.get("flow_mode", DEFAULT_FLOW_MODE)
    if resolved_flow not in SUPPORTED_FLOW_MODES:
        _add_violation(INVALID_CERT_SCHEMA, {"detail": f"unsupported flow_mode={resolved_flow!r}"})
        return {"valid": False, "violations": violations, "violation_details": details, "summary": {}}

    if transitions is not None and transitions.flow_mode != resolved_flow:
        raise ValueError(
            f"TransitionGrid flow_mode={transitions.flow_mode!r} != verify flow_mode={resolved_flow!r}"
        )

    if check_digest:
        if "spec_digest" in cert_dict and cert_dict["spec_digest"]:
            actual_digest = canonical_digest(spec_dict)
            if cert_dict["spec_digest"] != actual_digest:
                _add_violation(
                    SPEC_DIGEST_MISMATCH,
                    {"claimed": cert_dict["spec_digest"], "actual": actual_digest},
                )
        if "trig_table_sha256" in cert_dict and cert_dict["trig_table_sha256"]:
            actual_t_sha = trig_table_sha256(norm_spec["sin_table"], norm_spec["cos_table"])
            if cert_dict["trig_table_sha256"] != actual_t_sha:
                _add_violation(
                    TRIG_DIGEST_MISMATCH,
                    {"claimed": cert_dict["trig_table_sha256"], "actual": actual_t_sha},
                )
        if "controller_sha256" in cert_dict and cert_dict["controller_sha256"]:
            actual_c_sha = controller_sha256(norm_spec["controller"])
            if cert_dict["controller_sha256"] != actual_c_sha:
                _add_violation(
                    CONTROLLER_DIGEST_MISMATCH,
                    {"claimed": cert_dict["controller_sha256"], "actual": actual_c_sha},
                )

    raw_good = cert_dict["good_cells"]
    good_set: set[int] = set()
    if not isinstance(raw_good, list):
        _add_violation(INVALID_RANK, {"detail": "good_cells must be a list"})
    else:
        for entry in raw_good:
            cid = _parse_cell_id(entry, n_theta, n_omega)
            if cid is None:
                _add_violation(INVALID_RANK, {"detail": f"invalid good_cell entry {entry!r}"})
            else:
                good_set.add(cid)

    raw_ranks = cert_dict["ranks"]
    ranks_map: dict[int, int] = {}
    r_ok, ranks_map, r_errs = _parse_ranks(raw_ranks, n_theta, n_omega)
    if not r_ok:
        for e in r_errs[:8]:
            _add_violation(INVALID_RANK, {"detail": e})

    for cid in good_set:
        if cid not in ranks_map:
            _add_violation(INVALID_RANK, {"cid": cid, "detail": "good cell missing rank"})
    for cid in ranks_map:
        if cid not in good_set:
            _add_violation(INVALID_RANK, {"cid": cid, "detail": "ranked cell missing from good_cells"})

    raw_stay = cert_dict["stay_cells"]
    stay_set: set[int] = set()
    if not isinstance(raw_stay, list):
        _add_violation(STAY_NOT_INVARIANT, {"detail": "stay_cells must be a list"})
    else:
        for entry in raw_stay:
            cid = _parse_cell_id(entry, n_theta, n_omega)
            if cid is None:
                _add_violation(STAY_NOT_INVARIANT, {"detail": f"invalid stay_cell entry {entry!r}"})
            else:
                stay_set.add(cid)

    m_ok, masks_parsed, m_errs = _parse_allowed_masks(
        cert_dict.get("allowed_masks"), n_theta, n_omega
    )
    if not m_ok:
        for e in m_errs[:8]:
            _add_violation(ALLOWED_ACTION_MISSING, {"detail": e})

    # Verify Plan §2.5 packed digests when present (top-level or in verdict_report)
    verdict_rep = cert_dict.get("verdict_report") if isinstance(cert_dict.get("verdict_report"), dict) else {}
    claimed_cell_sha = cert_dict.get("cell_mask_sha256") or verdict_rep.get("cell_mask_sha256")
    claimed_allowed_sha = cert_dict.get("allowed_mask_sha256") or verdict_rep.get("allowed_mask_sha256")
    if check_digest and isinstance(claimed_cell_sha, str) and claimed_cell_sha:
        actual_cell_sha = compute_cell_mask_sha256(n_theta, n_omega, good_set, stay_set, ranks_map)
        if claimed_cell_sha != actual_cell_sha:
            _add_violation(
                CELL_MASK_DIGEST_MISMATCH,
                {"claimed": claimed_cell_sha, "actual": actual_cell_sha},
            )
    if check_digest and isinstance(claimed_allowed_sha, str) and claimed_allowed_sha:
        if isinstance(masks_parsed, list):
            actual_allowed_sha = compute_allowed_mask_sha256(n_theta, n_omega, masks_parsed)
            if claimed_allowed_sha != actual_allowed_sha:
                _add_violation(
                    ALLOWED_MASK_DIGEST_MISMATCH,
                    {"claimed": claimed_allowed_sha, "actual": actual_allowed_sha},
                )
        elif isinstance(masks_parsed, dict):
            actual_allowed_sha = compute_allowed_mask_sha256(n_theta, n_omega, masks_parsed)
            if claimed_allowed_sha != actual_allowed_sha:
                _add_violation(
                    ALLOWED_MASK_DIGEST_MISMATCH,
                    {"claimed": claimed_allowed_sha, "actual": actual_allowed_sha},
                )

    claimed_transitions_raw = cert_dict.get("claimed_transitions")

    delta_num = int(norm_spec.get("delta_num", DEFAULT_DELTA_NUM))
    delta_den = int(norm_spec.get("delta_den", DEFAULT_DELTA_DEN))
    delta_q30 = _delta_to_q30(delta_num, delta_den) if resolved_flow == "plan_q30" else 0
    delta_d = _delta_to_scaled(delta_num, delta_den) if resolved_flow == "taylor12" else 0
    m_trig = int(norm_spec.get("m_trig", M_TRIG_DEFAULT))
    rho_t_n = int(norm_spec.get("rho_theta_num", RHO_THETA_NUM))
    rho_t_d = int(norm_spec.get("rho_theta_den", RHO_THETA_DEN))
    rho_w_n = int(norm_spec.get("rho_omega_num", RHO_OMEGA_NUM))
    rho_w_d = int(norm_spec.get("rho_omega_den", RHO_OMEGA_DEN))

    ctrl = norm_spec["controller"]
    cert_ibp = cert_dict.get("ibp_mode") or verdict_rep.get("ibp_mode")
    resolved_ibp = _resolve_ibp_mode(
        ctrl,
        ibp_mode if ibp_mode is not None else (cert_ibp if isinstance(cert_ibp, str) else None),
        exact_refinement,
    )
    compiled_mlp = CompiledQ411MLP(ctrl) if ctrl["kind"] == "q411_mlp" else None
    bins_cache = [angle_bin_set(i, n_theta, m_trig, rho_t_n, rho_t_d) for i in range(n_theta)]
    w_range_cache = [velocity_q_range(j, n_omega, rho_w_n, rho_w_d) for j in range(n_omega)]

    goal_inside_set = set(goal_wholly_inside_cells(n_theta, n_omega))
    goal_inter = goal_intersecting_cells(n_theta, n_omega)
    stay_outer_set = set(stay_outer_cells(n_theta, n_omega))
    start_cells = start_intersecting_cells(n_theta, n_omega)

    # If allowed_mask_sha256 was claimed WITHOUT an explicit allowed_masks table, verify against full grid
    if check_digest and isinstance(claimed_allowed_sha, str) and claimed_allowed_sha and masks_parsed is None:
        full_actual_masks = [
            allowed_actions_mask_for_cell(
                norm_spec,
                cid // n_omega,
                cid % n_omega,
                compiled_mlp=compiled_mlp,
                bins_cache=bins_cache,
                w_range_cache=w_range_cache,
                ibp_mode=resolved_ibp,
            )
            for cid in range(n_cells)
        ]
        actual_allowed_sha = compute_allowed_mask_sha256(n_theta, n_omega, full_actual_masks)
        if claimed_allowed_sha != actual_allowed_sha:
            _add_violation(
                ALLOWED_MASK_DIGEST_MISMATCH,
                {"claimed": claimed_allowed_sha, "actual": actual_allowed_sha},
            )

    checked_cells = sorted(good_set | stay_set)
    q30_r_th0 = (PI_HI_Q30 + n_theta - 1) // n_theta + PI_RAD_Q30 + 1
    q30_r_w0 = (W_Q30 + n_omega - 1) // n_omega + 1
    q30_cth_cache: dict[int, int] = {}
    q30_cw_cache: dict[int, int] = {}
    q30_trig_cache: dict[int, tuple[int, int] | None] = {}
    t0_cache: dict[int, tuple[int, int]] = {}
    v0_cache: dict[int, tuple[int, int]] = {}
    trig0_cache: dict[int, tuple[int, int, int, int]] = {}

    def _get_transition(i: int, j: int, k: int) -> tuple[bool, bool, bool, int, int, int, int]:
        if transitions is not None:
            return transitions.get(i, j, k)
        if resolved_flow == "plan_q30":
            if i not in q30_cth_cache:
                c_th = tdiv(PI_MID_Q30 * (2 * i + 1 - n_theta), n_theta)
                q30_cth_cache[i] = c_th
                q30_trig_cache[i] = sin_cos_q30(c_th)
            if j not in q30_cw_cache:
                q30_cw_cache[j] = tdiv(W_Q30 * (2 * j + 1 - n_omega), n_omega)
            guard_oob, te_lo, te_hi, ve_lo, ve_hi, ti_lo, ti_hi, vi_lo, vi_hi = _q30_flow_raw(
                q30_cth_cache[i],
                q30_r_th0,
                q30_cw_cache[j],
                q30_r_w0,
                TORQUE_Q30[k],
                delta_q30,
                trig0=q30_trig_cache[i],
            )
            if guard_oob:
                return True, False, False, -1, -1, -1, -1
            oob, jlo, jhi = vel_rows_q30(ve_lo, ve_hi, n_omega)
            if oob:
                return True, False, False, -1, -1, -1, -1
            ilo, ihi = wrap_cols_q30(te_lo, te_hi, n_theta)
            stay_ok = (
                (ti_lo >= -STAY_Q30)
                and (ti_hi <= STAY_Q30)
                and (vi_lo >= -STAY_Q30)
                and (vi_hi <= STAY_Q30)
            )
            return False, stay_ok, (ilo < 0 or ihi >= n_theta), ilo, ihi, jlo, jhi

        if i not in t0_cache:
            t0_lo, t0_hi = cell_angle_bounds_scaled(i, n_theta)
            t0_cache[i] = (t0_lo, t0_hi)
            th0 = (t0_lo + t0_hi) >> 1
            s_lo, s_hi, c_lo, c_hi = sin_cos_scaled_bounds(th0)
            s_mid = (s_lo + s_hi) >> 1
            eps_s = max(s_mid - s_lo, s_hi - s_mid)
            c_mid = (c_lo + c_hi) >> 1
            eps_c = max(c_mid - c_lo, c_hi - c_mid)
            trig0_cache[i] = (s_mid, c_mid, eps_s, eps_c)
        if j not in v0_cache:
            v0_cache[j] = cell_velocity_bounds_scaled(j, n_omega)
        t0_lo, t0_hi = t0_cache[i]
        v0_lo, v0_hi = v0_cache[j]
        enc = ode_enclosure_4substeps(t0_lo, t0_hi, v0_lo, v0_hi, k, delta_d, trig0=trig0_cache[i])
        ilo, ihi = angle_interval_to_unwrapped_indices(enc.t_end_lo, enc.t_end_hi, n_theta)
        oob, jlo, jhi = velocity_interval_to_indices(enc.v_end_lo, enc.v_end_hi, n_omega)
        return oob, enc.stay_box_ok, (ilo < 0 or ihi >= n_theta), ilo, ihi, jlo, jhi

    for cid in checked_cells:
        i = cid // n_omega
        j = cid % n_omega
        in_good = cid in good_set
        in_stay_c = cid in stay_set
        r_cur = ranks_map.get(cid, -1)

        if in_good and r_cur == 0 and cid not in goal_inside_set:
            _add_violation(
                GOAL_RANK_MISMATCH,
                {"cell": [i, j], "detail": "rank=0 claimed on cell not wholly inside TargetCells"},
            )

        if in_stay_c and cid not in stay_outer_set:
            _add_violation(
                INTER_SAMPLE_STAY_VIOLATION,
                {"cell": [i, j], "detail": "stay cell lies outside StayOuterCells [-0.3, 0.3]^2"},
            )

        actual_mask = allowed_actions_mask_for_cell(
            norm_spec,
            i,
            j,
            compiled_mlp=compiled_mlp,
            bins_cache=bins_cache,
            w_range_cache=w_range_cache,
            ibp_mode=resolved_ibp,
        )

        if masks_parsed is not None:
            is_dense_masks = isinstance(masks_parsed, list)
            mask_present = is_dense_masks or (cid in masks_parsed)
            if mask_present or in_stay_c or (in_good and r_cur > 0):
                claimed_mask = masks_parsed[cid] if is_dense_masks else masks_parsed.get(cid, 0)
                missing_mask = actual_mask & ~claimed_mask
                if missing_mask != 0:
                    missing_ks = [k for k in range(N_ACTIONS) if missing_mask & (1 << k)]
                    _add_violation(
                        ALLOWED_ACTION_MISSING,
                        {
                            "cell": [i, j],
                            "actual_mask": actual_mask,
                            "claimed_mask": claimed_mask,
                            "missing_actions": missing_ks,
                        },
                    )
                if (in_stay_c or (in_good and r_cur > 0)) and claimed_mask == 0:
                    _add_violation(EMPTY_ALLOWED_ACTIONS, {"cell": [i, j]})
                check_mask = actual_mask | claimed_mask
            else:
                check_mask = actual_mask
        else:
            check_mask = actual_mask

        if (in_stay_c or (in_good and r_cur > 0)) and check_mask == 0:
            _add_violation(EMPTY_ALLOWED_ACTIONS, {"cell": [i, j]})
            continue

        need_good_trans = in_good and r_cur > 0
        if not need_good_trans and not in_stay_c:
            continue

        for k in range(N_ACTIONS):
            if not (check_mask & (1 << k)):
                continue
            oob, stay_ok, wrapped, ilo, ihi, jlo, jhi = _get_transition(i, j, k)

            if oob:
                _add_violation(OUT_OF_BOX, {"cell": [i, j], "action": k})
                if in_stay_c and not stay_ok:
                    _add_violation(INTER_SAMPLE_STAY_VIOLATION, {"cell": [i, j], "action": k})
                continue

            if in_stay_c and not stay_ok:
                _add_violation(INTER_SAMPLE_STAY_VIOLATION, {"cell": [i, j], "action": k})

            if ihi - ilo + 1 >= n_theta:
                wrapped_i_set = set(range(n_theta))
                all_is = list(range(n_theta))
            else:
                wrapped_i_set = set()
                seen_is: set[int] = set()
                all_is = []
                for idx in range(ilo, ihi + 1):
                    im = idx % n_theta
                    if idx < 0 or idx >= n_theta:
                        wrapped_i_set.add(im)
                    if im not in seen_is:
                        seen_is.add(im)
                        all_is.append(im)

            if isinstance(claimed_transitions_raw, dict):
                t_key = f"{i},{j},{k}"
                if t_key not in claimed_transitions_raw:
                    t_key = f"{cid},{k}"
                if t_key in claimed_transitions_raw:
                    claimed_succs_raw = claimed_transitions_raw[t_key]
                    claimed_succ_ids: set[int] = set()
                    if isinstance(claimed_succs_raw, list):
                        for entry in claimed_succs_raw:
                            scid = _parse_cell_id(entry, n_theta, n_omega)
                            if scid is not None:
                                claimed_succ_ids.add(scid)
                    for im in all_is:
                        for jm in range(jlo, jhi + 1):
                            scid = im * n_omega + jm
                            if scid not in claimed_succ_ids:
                                code = WRAP_MISMATCH if im in wrapped_i_set else UNCOVERED_SUCCESSOR
                                _add_violation(
                                    code,
                                    {
                                        "cell": [i, j],
                                        "action": k,
                                        "missing_successor": [im, jm],
                                        "wrapped": im in wrapped_i_set,
                                    },
                                )

            for im in all_is:
                is_wrapped_im = im in wrapped_i_set
                base_im = im * n_omega
                for jm in range(jlo, jhi + 1):
                    scid = base_im + jm
                    if need_good_trans:
                        if scid not in good_set:
                            code = WRAP_MISMATCH if is_wrapped_im else UNCOVERED_SUCCESSOR
                            _add_violation(
                                code,
                                {
                                    "cell": [i, j],
                                    "action": k,
                                    "rank": r_cur,
                                    "bad_successor": [im, jm],
                                    "wrapped": is_wrapped_im,
                                },
                            )
                        else:
                            sr = ranks_map.get(scid, -1)
                            if sr < 0 or sr >= r_cur:
                                if is_wrapped_im:
                                    _add_violation(
                                        WRAP_MISMATCH,
                                        {
                                            "cell": [i, j],
                                            "action": k,
                                            "rank": r_cur,
                                            "successor": [im, jm],
                                            "successor_rank": sr,
                                        },
                                    )
                                _add_violation(
                                    NON_DECREASING_RANK,
                                    {
                                        "cell": [i, j],
                                        "action": k,
                                        "rank": r_cur,
                                        "successor": [im, jm],
                                        "successor_rank": sr,
                                    },
                                )
                    if in_stay_c and scid not in stay_set:
                        _add_violation(
                            STAY_NOT_INVARIANT,
                            {"cell": [i, j], "action": k, "exits_stay_to": [im, jm]},
                        )

    stay_covers_goal = len(goal_inter) > 0 and all(cid in stay_set for cid in goal_inter)
    if check_stay_covers_goal and not stay_covers_goal:
        missing_goal = [
            [cid // n_omega, cid % n_omega] for cid in goal_inter if cid not in stay_set
        ]
        _add_violation(
            STAY_DOES_NOT_COVER_GOAL,
            {"missing_goal_cells": missing_goal[:16], "missing_count": len(missing_goal)},
        )

    start_all_good = len(start_cells) > 0 and all(cid in good_set for cid in start_cells)
    if require_start_covered and not start_all_good:
        missing_start = [
            [cid // n_omega, cid % n_omega] for cid in start_cells if cid not in good_set
        ]
        _add_violation(
            START_NOT_COVERED,
            {"missing_start_cells": missing_start[:16], "missing_count": len(missing_start)},
        )

    return {
        "valid": len(violations) == 0,
        "violations": violations,
        "violation_details": details,
        "summary": {
            "table_valid": True,
            "flow_mode": resolved_flow,
            "ibp_mode": resolved_ibp,
            "good_count": len(good_set),
            "stay_count": len(stay_set),
            "stay_invariant_covers_goal": stay_covers_goal,
            "stay_covers_target_hit": stay_covers_goal,
            "start_all_good": start_all_good,
            "start_box_all_good": start_all_good,
            "total_cells": n_cells,
        },
    }


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Checker A: exact scaled-integer Round 9 SWING pendulum verifier."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cert = sub.add_parser("certify", help="Evaluate/certify a spec JSON and print summary")
    p_cert.add_argument("spec_path")
    p_cert.add_argument("--flow-mode", default=DEFAULT_FLOW_MODE, choices=sorted(SUPPORTED_FLOW_MODES))
    p_cert.add_argument("--ibp-mode", default=None, choices=sorted(SUPPORTED_IBP_MODES))
    p_cert.add_argument("--out", default=None)

    p_ver = sub.add_parser("verify", help="Independently verify a spec JSON + cert JSON pair")
    p_ver.add_argument("spec_path")
    p_ver.add_argument("cert_path")
    p_ver.add_argument("--flow-mode", default=None, choices=sorted(SUPPORTED_FLOW_MODES))
    p_ver.add_argument("--require-start", action="store_true")

    args = parser.parse_args(argv)
    spec_dict = load_canonical_json(args.spec_path)
    if args.cmd == "certify":
        res = certify_controller(spec_dict, flow_mode=args.flow_mode, ibp_mode=args.ibp_mode)
        if args.out is not None:
            from control.r9_swing.spec import save_canonical_json

            save_canonical_json(args.out, res)
        print(json.dumps(res["verdict_report"], indent=2, sort_keys=True))
        return 0 if res["valid"] else 1

    cert_dict = load_canonical_json(args.cert_path)
    ver = verify_certificate(
        spec_dict,
        cert_dict,
        flow_mode=args.flow_mode,
        require_start_covered=args.require_start,
    )
    print(json.dumps(ver, indent=2, sort_keys=True))
    return 0 if ver["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
