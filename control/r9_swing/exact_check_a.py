"""Checker A: primary exact scaled-integer pendulum cell checker for Round 9 SWING.

Pure Python >=3.10 standard library (zero third-party dependencies, zero floating-point trust).

Mathematical proof outline (all operations exact scaled integers at D = 10^12 with outward rounding):
1. Trig table verification: exact rational range reduction modulo pi/2 into [-pi/4, pi/4]
   using provable Mathlib-aligned bounds PI_LO = 3141592/10^6 < pi < 3141593/10^6 = PI_HI,
   plus alternating Taylor series up to degree 13/14. Every entry m in 0..M_trig-1 must satisfy
   |table[m]/2048 - trig(phi_m)| <= 1/4096 + 10^-5 universally over [s_lo, s_hi].
2. Exact cell action-set bounding: zero sampling. Uses exact sensor bin set B(i) (dividing by
   pi so cell/bin ratios are exact rationals and pi enters only as rho_theta / PI_LO) and exact
   velocity integer interval [w_lo, w_hi] = [floor(2048*(v_lo - rho_w)), ceil(2048*(v_hi + rho_w))]
   clamped to [-2048, 2048]. For Q4.11 MLPs, runs fast 3D box IBP with fused output-difference
   rows dW = W2[j] - W2[k]; on ambiguous cells, refines via exact per-bin 1D IBP + branch-and-bound
   integer bisection on [w_lo, w_hi] (100% sound interval arithmetic, exact on discrete sensor inputs).
3. Exact continuous-time ODE enclosure on [0, h = 1/5]: 4 chained substeps of tau = 1/20.
   On each substep, defines exact reference trajectory:
     hat_omega'(s) = c1 + c2*s + c3*s^2
     hat_omega(s)  = omega_c + c1*s + (c2/2)*s^2 + (c3/3)*s^3
     hat_theta(s)  = theta_c + omega_c*s + (c1/2)*s^2 + (c2/6)*s^3 + (c3/12)*s^4
   so hat_theta'(s) == hat_omega(s) identically!
   Residual R(s) = sin(hat_theta(s)) + u - hat_omega'(s) is bounded via Lagrange's remainder:
     g'''(s) = cos(hat_theta(s))*(hat_omega''(s) - hat_omega(s)^3)
               - 3*sin(hat_theta(s))*hat_omega(s)*hat_omega'(s)
     |R(s)| <= eta1 + eta2*tau + eta3*tau^2 + (tau^3 / 6) * (J_max + V_max^3 + 3*V_max*A_max).
   With |sin(theta) - sin(hat_theta)| <= |theta - hat_theta|, positive-matrix Gronwall proves:
     |e_theta(s)| <= r_t*cosh(s) + r_w*sinh(s) + B*(cosh(s) - 1)
     |e_omega(s)| <= r_t*sinh(s) + r_w*cosh(s) + B*sinh(s)
   for ALL s in [0, tau], giving BOTH exact endpoint bounds AND exact inter-sample bounds via
   proved chord-deviation inequalities (t-t^2 <= 1/4, t-t^3 <= 2/5, t-t^4 <= 1/2 on [0, 1]).
"""
from __future__ import annotations

import argparse
from array import array
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
import json
import sys
from typing import Any, Sequence

from control.r9_swing.spec import (
    DEFAULT_DELTA_DEN,
    DEFAULT_DELTA_NUM,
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
    TAU_DEN,
    TAU_NUM,
    TORQUE_DEN,
    TORQUE_NUMS,
    TRIG_TOL,
    W_DEN,
    W_NUM,
    canonical_digest,
    controller_weight_count,
    eval_hand,
    exact_sin_cos_pi_multiple_bounds,
    frac_ceil,
    frac_floor,
    is_exact_int,
    load_canonical_json,
    validate_controller,
)

# Canonical violation codes
BAD_TRIG_TABLE = "BAD_TRIG_TABLE"
INVALID_SPEC = "INVALID_SPEC"
GRID_MISMATCH = "GRID_MISMATCH"
WEIGHT_CAP_EXCEEDED = "WEIGHT_CAP_EXCEEDED"
SPEC_DIGEST_MISMATCH = "SPEC_DIGEST_MISMATCH"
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

# Scaled-integer arithmetic fixed denominator D = 10^12
# Every model constant (h=1/5, tau=1/20, u_k=(k-4)/10, W=5/2, 0.15, 0.30, 0.05, 0.005, PI_LO/HI)
# is an EXACT integer when multiplied by SCALE_D.
SCALE_D = 10**12
SCALE_D2 = SCALE_D * SCALE_D
PI_LO_D = 3_141_592 * 10**6
PI_HI_D = 3_141_593 * 10**6
HALF_PI_LO_D = PI_LO_D // 2           # 1_570_796_000_000
HALF_PI_HI_D = (PI_HI_D + 1) // 2     # 1_570_796_500_000
HALF_PI_MID_D = (HALF_PI_LO_D + HALF_PI_HI_D) // 2  # 1_570_796_250_000
W_D = (W_NUM * SCALE_D) // W_DEN      # 2_500_000_000_000
STAY_D = (STAY_NUM * SCALE_D) // STAY_DEN  # 300_000_000_000
TORQUE_D: tuple[int, ...] = tuple((u * SCALE_D) // TORQUE_DEN for u in TORQUE_NUMS)

# TransitionGrid flag bits
FLAG_OUT_OF_BOX = 1
FLAG_STAY_BOX_OK = 2
FLAG_WRAPPED_SEAM = 4


def _compute_cosh_sinh_upper_scaled(tau: Fraction, scale_d: int) -> tuple[int, int, int]:
    """Compute exact outward-rounded upper bounds on cosh(tau), sinh(tau), cosh(tau) - 1.

    Uses exact rational Taylor series with proved geometric tail bound (valid for 0 <= tau <= 1):
      sum_{m >= 5} tau^(2m)/(2m)! <= 2 * tau^10 / 10!
      sum_{m >= 5} tau^(2m+1)/(2m+1)! <= 2 * tau^11 / 11!
    """
    if tau < 0 or tau > 1:
        raise ValueError("Expected 0 <= tau <= 1")
    t2 = tau * tau
    # cosh(tau) - 1 = t^2/2! + t^4/4! + t^6/6! + t^8/8! + tail
    term = t2 / 2
    coshm1 = term
    for deg in (4, 6, 8):
        term = term * t2 / ((deg - 1) * deg)
        coshm1 += term
    tail_cosh = 2 * (term * t2 / (9 * 10))
    coshm1_hi = coshm1 + tail_cosh
    cosh_hi = Fraction(1) + coshm1_hi

    # sinh(tau) = t + t^3/3! + t^5/5! + t^7/7! + t^9/9! + tail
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


# ---------------------------------------------------------------------------
# Exact scaled-integer trigonometry (zero floats, zero Fraction in hot path)
# ---------------------------------------------------------------------------


def _sin_cos_pos_point_scaled(x: int) -> tuple[int, int, int, int]:
    """Simultaneous proved bounds (s_lo, s_hi, c_lo, c_hi) for integer 0 <= x <= D.

    Computes a single floor-rounded power chain x2..x14 with proved integer upper-error
    margins and Leibniz alternating Taylor series truncation at degrees 11/13 (sin) and 14/12 (cos).
    Width is <= 15 ulps (1.5e-11) across all of [0, 1].
    """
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

    # Proved upper-error bounds for 0 <= x <= D = 10^12:
    # e2=1, e3=2, e4=4, e5=5, e6=7, e7=8, e8=10, e9=11, e10=13, e11=14, e12=16, e13=17, e14=19.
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


# Precompute 2001-point exact proved Taylor table on [0, D] with step 5e8 (= 5e-4 rad).
# For any ay in [0, D], nearest grid point has |dx| <= 2.5e-4 rad, so Taylor 2nd-order
# remainder |dx|^2 / 2 <= 3.125e-8 (= 31250 at scale D = 10^12, exact!).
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
    # |sin(a+dx) - (s_p + (c_p*dx)//D)/D| <= max_es/D + (max_ec/D)*(1/4000) + 1/D + 31250/D
    err_s = max_es + (max_ec + 3999) // 4000 + 1 + _TRIG_TAB_QUAD_ERR
    err_c = max_ec + (max_es + 3999) // 4000 + 1 + _TRIG_TAB_QUAD_ERR
    return tuple(sin_mids), tuple(cos_mids), err_s, err_c


_TAB_SIN, _TAB_COS, _TAB_ERR_S, _TAB_ERR_C = _build_internal_trig_table()


def sin_cos_scaled_bounds(th: int) -> tuple[int, int, int, int]:
    """Exact outward-rounded enclosure (s_lo, s_hi, c_lo, c_hi) of D*(sin(th/D), cos(th/D)).

    Uses provable pi bounds PI_LO_D <= pi*D <= PI_HI_D for quadrant reduction into [-1, 1],
    plus 1-Lipschitz Mean Value Theorem widening around y_mid = (y_lo + y_hi) >> 1.
    """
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
    Requires universal validity: for every true v in [trig_lo, trig_hi], |entry/2048 - v| <= tol,
    equivalently trig_hi - tol <= entry/2048 <= trig_lo + tol.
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
# Exact cell geometry & sensor bounding
# ---------------------------------------------------------------------------


def cell_angle_bounds_scaled(i: int, n_theta: int) -> tuple[int, int]:
    """Outward-rounded scaled-integer [T0_lo, T0_hi] for cell i in [-pi, pi)."""
    a_num = 2 * i - n_theta
    b_num = 2 * (i + 1) - n_theta
    t_lo = (a_num * (PI_LO_D if a_num >= 0 else PI_HI_D)) // n_theta
    t_hi_num = b_num * (PI_HI_D if b_num >= 0 else PI_LO_D)
    t_hi = -((-t_hi_num) // n_theta)
    return t_lo, t_hi


def cell_velocity_bounds_scaled(j: int, n_omega: int) -> tuple[int, int]:
    """Outward-rounded scaled-integer [V0_lo, V0_hi] for cell j in [-W, W]."""
    v_lo = ((2 * j - n_omega) * W_D) // n_omega
    v_hi_num = (2 * (j + 1) - n_omega) * W_D
    v_hi = -((-v_hi_num) // n_omega)
    return v_lo, v_hi


def angle_interval_to_unwrapped_indices(t_lo: int, t_hi: int, n_theta: int) -> tuple[int, int]:
    """Convert scaled-integer [t_lo, t_hi] to conservative unwrapped angle cell range [idx_lo, idx_hi].

    Uses outward PI_LO_D / PI_HI_D so every real theta in [t_lo/D, t_hi/D] has
    floor((theta/pi + 1) * n_theta / 2) in [idx_lo, idx_hi].
    """
    den_lo = PI_HI_D if t_lo >= 0 else PI_LO_D
    den_hi = PI_LO_D if t_hi >= 0 else PI_HI_D
    idx_lo = ((t_lo + den_lo) * n_theta) // (2 * den_lo)
    idx_hi = ((t_hi + den_hi) * n_theta) // (2 * den_hi)
    return idx_lo, idx_hi


def velocity_interval_to_indices(v_lo: int, v_hi: int, n_omega: int) -> tuple[bool, int, int]:
    """Convert scaled-integer [v_lo, v_hi] to (out_of_box, j_lo, j_hi)."""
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
    """Exact set of trig table bin indices B(i) triggerable from cell i under +-rho_theta sensor rounding.

    Bin m covers closed interval [phi_m - pi/m_trig, phi_m + pi/m_trig].
    Dividing by pi > 0 makes cell and bin intervals exact rationals and puts pi solely in
    rho_theta / pi <= rho_theta / PI_LO.
    """
    rho_theta = Fraction(rho_theta_num, rho_theta_den)
    ds = rho_theta / PI_LO
    half_m = Fraction(m_trig, 2)
    u_lo = Fraction(i * m_trig, n_theta) - ds * half_m
    u_hi = Fraction((i + 1) * m_trig, n_theta) + ds * half_m

    m_start = frac_ceil(u_lo) - 1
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
    """Exact conservative integer range [w_lo, w_hi] of quantized w_q in [-2048, 2048] for cell j.

    Covers all standard integer quantizations (floor, round, ceil) of 2048*(omega/W +- rho_omega).
    """
    rho_omega = Fraction(rho_omega_num, rho_omega_den)
    v_lo = Fraction(2 * j - n_omega, n_omega)
    v_hi = Fraction(2 * (j + 1) - n_omega, n_omega)
    x_lo = Q_SCALE * (v_lo - rho_omega)
    x_hi = Q_SCALE * (v_hi + rho_omega)
    w_lo = max(-Q_SCALE, frac_floor(x_lo))
    w_hi = min(Q_SCALE, frac_ceil(x_hi))
    return w_lo, w_hi


def goal_wholly_inside_cells(n_theta: int, n_omega: int) -> list[int]:
    """All cell IDs (i * n_omega + j) wholly inside |theta| <= 3/20 and |omega| <= 3/20."""
    goal_t = Fraction(GOAL_NUM, GOAL_DEN)
    goal_w = Fraction(GOAL_NUM, GOAL_DEN)
    w_lim = Fraction(W_NUM, W_DEN)

    good_i: list[int] = []
    for i in range(n_theta):
        a = Fraction(2 * i - n_theta, n_theta)
        b = Fraction(2 * (i + 1) - n_theta, n_theta)
        t_lo = a * (PI_LO if a >= 0 else PI_HI)
        t_hi = b * (PI_HI if b >= 0 else PI_LO)
        if t_lo >= -goal_t and t_hi <= goal_t:
            good_i.append(i)

    good_j: list[int] = []
    for j in range(n_omega):
        v_lo = Fraction(2 * j - n_omega, n_omega) * w_lim
        v_hi = Fraction(2 * (j + 1) - n_omega, n_omega) * w_lim
        if v_lo >= -goal_w and v_hi <= goal_w:
            good_j.append(j)

    return [i * n_omega + j for i in good_i for j in good_j]


def goal_intersecting_cells(n_theta: int, n_omega: int) -> list[int]:
    """All cell IDs whose outward enclosure intersects |theta| <= 3/20 and |omega| <= 3/20."""
    goal_t = Fraction(GOAL_NUM, GOAL_DEN)
    goal_w = Fraction(GOAL_NUM, GOAL_DEN)
    w_lim = Fraction(W_NUM, W_DEN)

    hit_i: list[int] = []
    for i in range(n_theta):
        a = Fraction(2 * i - n_theta, n_theta)
        b = Fraction(2 * (i + 1) - n_theta, n_theta)
        t_lo = a * (PI_LO if a >= 0 else PI_HI)
        t_hi = b * (PI_HI if b >= 0 else PI_LO)
        if t_hi >= -goal_t and t_lo <= goal_t:
            hit_i.append(i)

    hit_j: list[int] = []
    for j in range(n_omega):
        v_lo = Fraction(2 * j - n_omega, n_omega) * w_lim
        v_hi = Fraction(2 * (j + 1) - n_omega, n_omega) * w_lim
        if v_hi >= -goal_w and v_lo <= goal_w:
            hit_j.append(j)

    return [i * n_omega + j for i in hit_i for j in hit_j]


def start_intersecting_cells(n_theta: int, n_omega: int) -> list[int]:
    """All cell IDs intersecting hanging-still start box |wrap(theta - pi)| <= 1/20, |omega| <= 1/20."""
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
# Exact continuous-time 4-substep ODE enclosure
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


def ode_step_substep_exact(
    th: int,
    om: int,
    r_t: int,
    r_w: int,
    u_d: int,
    delta_d: int,
    trig0: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, int, int, int, int, int]:
    """One proved exact scaled-integer substep of duration tau = 1/20.

    Returns (th_next, om_next, r_t_next, r_w_next, sub_t_lo, sub_t_hi, sub_w_lo, sub_w_hi).
    """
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

    # Reference polynomial coefficients (scale D):
    # hat_omega'(s) = c1 + c2*s + c3*s^2, hat_theta'(s) == hat_omega(s) identically.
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

    # Rigorous Lagrange remainder bound on g(s) = sin(hat_theta(s)) + u over s in [0, 1/20]:
    # |g'''(s)| <= J_max + V_max^3 + 3*V_max*A_max, multiplied by tau^3 / 6 = 1 / 48000.
    v_max = aom + (ac1 + 19) // 20 + (ac2 + 799) // 800 + (ac3 + 23999) // 24000
    a_max = ac1 + (ac2 + 19) // 20 + (ac3 + 399) // 400
    j_max = ac2 + (ac3 + 9) // 10
    v3 = (v_max * v_max * v_max + d2 - 1) // d2
    va3 = (3 * v_max * a_max + d - 1) // d
    g3 = j_max + v3 + va3
    taylor_rem = (g3 + 47999) // 48000

    m_rem = eta1 + (eta2 + 19) // 20 + (eta3 + 399) // 400 + taylor_rem
    b_bound = m_rem + delta_d

    # Positive-matrix Gronwall cosh/sinh propagation (monotone on [0, tau]).
    r_t_gron = (COSH_TAU_HI * r_t + SINH_TAU_HI * r_w + COSHM1_TAU_HI * b_bound + d - 1) // d
    r_w_gron = (SINH_TAU_HI * r_t + COSH_TAU_HI * r_w + SINH_TAU_HI * b_bound + d - 1) // d

    # Advance reference center at tau = 1/20 with exact rounding residual err_t, err_w in {0, 1}.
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

    # Exact inter-sample bounding box over ALL s in [0, tau] via chord deviations:
    # t^2 - t in [-1/4, 0], t^3 - t in [-2/5, 0], t^4 - t in [-1/2, 0] for t in [0, 1].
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
    """Fast single-source-of-truth 4-substep exact scaled-integer ODE enclosure.

    Returns (t_end_lo, t_end_hi, v_end_lo, v_end_hi, t_inter_lo, t_inter_hi, v_inter_lo, v_inter_hi).
    When compute_inter=False (only used when initial box already violates [-STAY_D, STAY_D]^2),
    skips chord-deviation work and returns initial bounds for inter-sample slots.
    """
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

            # Exact 2001-point Taylor table + proved |dx|^2/2 remainder (<= 3.13e-8 rad)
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
    """Four chained exact tau=1/20 substeps covering continuous time [0, h=1/5]."""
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
    )


def _delta_to_scaled(delta_num: int, delta_den: int) -> int:
    if not is_exact_int(delta_num) or not is_exact_int(delta_den) or delta_den <= 0 or delta_num < 0:
        raise ValueError(f"Invalid delta={delta_num}/{delta_den}")
    return (delta_num * SCALE_D + delta_den - 1) // delta_den


def compute_cell_transition(
    n_theta: int,
    n_omega: int,
    i: int,
    j: int,
    k: int,
    delta_num: int = DEFAULT_DELTA_NUM,
    delta_den: int = DEFAULT_DELTA_DEN,
    trig0: tuple[int, int, int, int] | None = None,
) -> CellTransition:
    """Compute exact 4-substep transition enclosure and target cell indices for (i, j, k)."""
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
    )


class TransitionGrid:
    """Compact array-backed precomputed transition table for all (i, j, k)."""

    __slots__ = (
        "n_theta",
        "n_omega",
        "delta_num",
        "delta_den",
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
    ) -> None:
        self.n_theta = n_theta
        self.n_omega = n_omega
        self.delta_num = delta_num
        self.delta_den = delta_den
        self.idx_lo = idx_lo
        self.idx_hi = idx_hi
        self.j_lo = j_lo
        self.j_hi = j_hi
        self.flags = flags

    def slot(self, i: int, j: int, k: int) -> int:
        return (i * self.n_omega + j) * N_ACTIONS + k

    def get(self, i: int, j: int, k: int) -> tuple[bool, bool, bool, int, int, int, int]:
        """Return (out_of_box, stay_box_ok, wrapped_seam, idx_lo, idx_hi, j_lo, j_hi)."""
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
) -> TransitionGrid:
    """Precompute exact transition enclosures for all (i, j, k) using proved odd symmetry.

    Exploits exact pendulum symmetry (-theta, -omega, -u, -d) mapping cell (i, j, k) to
    (n_theta - 1 - i, n_omega - 1 - j, 8 - k), halving ODE evaluations without any loss of soundness.
    """
    delta_d = _delta_to_scaled(delta_num, delta_den)
    total = n_theta * n_omega * N_ACTIONS
    arr_idx_lo = array("i", [0]) * total
    arr_idx_hi = array("i", [0]) * total
    arr_j_lo = array("i", [-1]) * total
    arr_j_hi = array("i", [-1]) * total
    arr_flags = array("B", [0]) * total

    # Precompute initial angle boxes & substep-0 trig bounds for half-grid i = 0 .. half_i - 1
    half_i = (n_theta + 1) // 2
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

    # Local bindings for hot loop speed
    _raw = _ode_4substeps_raw
    _torques = TORQUE_D
    stay_d = STAY_D
    pi_lo_d = PI_LO_D
    pi_hi_d = PI_HI_D
    two_pi_lo = 2 * pi_lo_d
    two_pi_hi = 2 * pi_hi_d
    w_d = W_D
    two_w_d = 2 * w_d
    nt_m1 = n_theta - 1
    nw_m1 = n_omega - 1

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
                    # Exact negated enclosure [-te_hi, -te_lo] x [-ve_hi, -ve_lo]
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
    )


# ---------------------------------------------------------------------------
# Exact cell action-set bounding (Q4.11 MLP, table, small_table, tree, hand)
# ---------------------------------------------------------------------------


class CompiledQ411MLP:
    """Compiled exact integer IBP + branch-and-bound verifier for a Q4.11 MLP controller."""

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

        # Precompute exact output-difference rows dW[j][k] = W_out[j] - W_out[k]
        # and db[j][k] = (b_out[j] - b_out[k]) << 11 for all ordered pairs j != k.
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
        """Exact 9-bit mask of actions NOT ruled out over integer box [s_lo,s_hi]x[c_lo,c_hi]x[w_lo,w_hi].

        Action k is ruled out iff exists j with:
          (j < k and lb(y_j - y_k) >= 0) or (j > k and lb(y_j - y_k) > 0).
        """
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
        exact_refinement: bool = True,
        max_splits: int = 512,
    ) -> int:
        """Sound (and exact when bisection completes) 9-bit mask of actions on bins x [w_lo, w_hi].

        Level 0: Fast 3D box IBP on [min s, max s] x [min c, max c] x [w_lo, w_hi].
                 If singleton, returns immediately (provably exact!).
        Level 1+2 (when exact_refinement=True): For each discrete (s_q, c_q) in bins, runs 1D IBP
                 with branch-and-bound bisection on integer interval [lo, hi], pruning any
                 sub-interval whose IBP mask is already a subset of found_mask or a singleton.
        """
        s_min = min(sin_vals)
        s_max = max(sin_vals)
        c_min = min(cos_vals)
        c_max = max(cos_vals)

        coarse = self.ibp_mask(s_min, s_max, c_min, c_max, w_lo, w_hi)
        if (coarse & (coarse - 1)) == 0 or not exact_refinement:
            return coarse

        found_mask = 0
        # Deduplicate identical (s_q, c_q) pairs
        seen_pairs: set[tuple[int, int]] = set()
        splits_used = 0
        for s_q, c_q in zip(sin_vals, cos_vals):
            pair = (s_q, c_q)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)

            stack: list[tuple[int, int]] = [(w_lo, w_hi)]
            while stack:
                lo, hi = stack.pop()
                m_box = self.ibp_mask(s_q, s_q, c_q, c_q, lo, hi)
                # Prune if every possible action in [lo, hi] is already included
                if (m_box & ~found_mask) == 0:
                    continue
                # Singleton or atomic integer point -> exact, add and stop
                if (m_box & (m_box - 1)) == 0 or lo == hi:
                    found_mask |= m_box
                    if found_mask == coarse:
                        return found_mask
                    continue
                if splits_used >= max_splits:
                    # Fail-safe sound over-approximation if split budget exhausted
                    found_mask |= m_box
                    continue
                mid = (lo + hi) >> 1
                splits_used += 1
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

    # Sensor-aware lookup across all table cells reachable under +-rho_theta, +-rho_omega
    rho_theta = Fraction(rho_theta_num, rho_theta_den)
    ds = rho_theta / PI_LO
    u_t_lo = Fraction(i * t_nt, n_theta) - ds * Fraction(t_nt, 2)
    u_t_hi = Fraction((i + 1) * t_nt, n_theta) + ds * Fraction(t_nt, 2)
    ti_start = frac_ceil(u_t_lo) - 1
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
    """Exact sound action mask for an axis-aligned integer decision tree on (s_q, c_q, w_q)."""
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
    """Exact sound action mask for an integer hand controller over finite discrete B(i) x [w_lo, w_hi]."""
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


def allowed_actions_mask_for_cell(
    spec_dict: dict[str, Any],
    i: int,
    j: int,
    *,
    compiled_mlp: CompiledQ411MLP | None = None,
    bins_cache: Sequence[Sequence[int]] | None = None,
    w_range_cache: Sequence[tuple[int, int]] | None = None,
    exact_refinement: bool = True,
) -> int:
    """Compute exact sound 9-bit action mask for cell (i, j) under any supported controller kind."""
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
        return mlp.allowed_mask_for_bins(
            sin_vals, cos_vals, w_lo, w_hi, exact_refinement=exact_refinement
        )
    if kind == "tree":
        return _allowed_mask_tree(ctrl, sin_vals, cos_vals, w_lo, w_hi)
    if kind == "hand":
        return _allowed_mask_hand(ctrl, sin_vals, cos_vals, w_lo, w_hi)
    raise ValueError(f"Unsupported controller kind: {kind!r}")


# ---------------------------------------------------------------------------
# Spec validation helper
# ---------------------------------------------------------------------------


def _validate_spec_and_trig(spec_dict: Any) -> tuple[bool, list[str], list[dict[str, Any]]]:
    violations: list[str] = []
    details: list[dict[str, Any]] = []

    if not isinstance(spec_dict, dict):
        return False, [INVALID_SPEC], [{"code": INVALID_SPEC, "detail": "spec must be a dict"}]

    if spec_dict.get("schema") != SCHEMA_VERSION:
        violations.append(INVALID_SPEC)
        details.append({"code": INVALID_SPEC, "detail": f"schema must be {SCHEMA_VERSION!r}"})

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

    return len(violations) == 0, list(dict.fromkeys(violations)), details


# ---------------------------------------------------------------------------
# Full certification (least fixed point + stay greatest fixed point + start tube)
# ---------------------------------------------------------------------------


def _iter_successors(idx_lo: int, idx_hi: int, j_lo: int, j_hi: int, n_theta: int, n_omega: int) -> list[int]:
    if idx_hi - idx_lo + 1 >= n_theta:
        i_vals = range(n_theta)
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
    exact_refinement: bool = True,
) -> dict[str, Any]:
    """Run full exact Checker A certification on a controller specification.

    If the trig table or spec fails validation, refuses to certify any cell.
    Returns a canonical certificate dictionary containing:
      schema, n_theta, n_omega, spec_digest, valid, violations, violation_details,
      good_cells, ranks, stay_cells, allowed_masks, summary.
    """
    ok, violations, details = _validate_spec_and_trig(spec_dict)
    if not ok:
        return {
            "schema": SCHEMA_VERSION,
            "n_theta": spec_dict.get("n_theta", 0) if isinstance(spec_dict, dict) else 0,
            "n_omega": spec_dict.get("n_omega", 0) if isinstance(spec_dict, dict) else 0,
            "spec_digest": canonical_digest(spec_dict) if isinstance(spec_dict, dict) else "",
            "valid": False,
            "violations": violations,
            "violation_details": details,
            "good_cells": [],
            "ranks": [],
            "stay_cells": [],
            "allowed_masks": [],
            "summary": {
                "table_valid": BAD_TRIG_TABLE not in violations,
                "good_count": 0,
                "stay_count": 0,
                "stay_invariant_covers_goal": False,
                "start_all_good": False,
                "reachable_from_start_count": 0,
            },
        }

    n_theta = int(spec_dict["n_theta"])
    n_omega = int(spec_dict["n_omega"])
    n_cells = n_theta * n_omega
    delta_num = int(spec_dict.get("delta_num", DEFAULT_DELTA_NUM))
    delta_den = int(spec_dict.get("delta_den", DEFAULT_DELTA_DEN))
    delta_d = _delta_to_scaled(delta_num, delta_den)
    m_trig = int(spec_dict.get("m_trig", M_TRIG_DEFAULT))
    rho_t_n = int(spec_dict.get("rho_theta_num", RHO_THETA_NUM))
    rho_t_d = int(spec_dict.get("rho_theta_den", RHO_THETA_DEN))
    rho_w_n = int(spec_dict.get("rho_omega_num", RHO_OMEGA_NUM))
    rho_w_d = int(spec_dict.get("rho_omega_den", RHO_OMEGA_DEN))

    if transitions is not None and (
        transitions.n_theta != n_theta
        or transitions.n_omega != n_omega
        or transitions.delta_num != delta_num
        or transitions.delta_den != delta_den
    ):
        raise ValueError("Provided TransitionGrid does not match spec grid or delta")

    ctrl = spec_dict["controller"]
    compiled_mlp = CompiledQ411MLP(ctrl) if ctrl["kind"] == "q411_mlp" else None
    bins_cache = [angle_bin_set(i, n_theta, m_trig, rho_t_n, rho_t_d) for i in range(n_theta)]
    w_range_cache = [velocity_q_range(j, n_omega, rho_w_n, rho_w_d) for j in range(n_omega)]

    # Precompute on-demand cell bounds & substep-0 trig if TransitionGrid not provided
    t0_bounds = None
    v0_bounds = None
    trig0_table = None
    if transitions is None:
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
    start_cells = start_intersecting_cells(n_theta, n_omega)

    allowed_masks = [0] * n_cells
    succ_lists: list[list[int] | None] = [None] * n_cells
    stay_cand = bytearray(n_cells)

    # Build action masks and transition successor sets (computing ODE ONLY for active actions k!)
    for i in range(n_theta):
        base_i = i * n_omega
        for j in range(n_omega):
            cid = base_i + j
            mask = allowed_actions_mask_for_cell(
                spec_dict,
                i,
                j,
                compiled_mlp=compiled_mlp,
                bins_cache=bins_cache,
                w_range_cache=w_range_cache,
                exact_refinement=exact_refinement,
            )
            allowed_masks[cid] = mask
            if mask == 0:
                continue

            any_oob = False
            all_stay_ok = True
            succ_set: set[int] = set()
            for k in range(N_ACTIONS):
                if not (mask & (1 << k)):
                    continue
                if transitions is not None:
                    oob, stay_ok, _, ilo, ihi, jlo, jhi = transitions.get(i, j, k)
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
        # Self-loop can never have strictly decreasing rank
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
    max_rank = max((ranks[cid] for cid in good_cells), default=-1)

    # 2. Greatest fixed point for stay-at-top forward invariance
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

    # 3. Reachable tube from hanging-still start box
    start_all_good = len(start_cells) > 0 and all(ranks[cid] >= 0 for cid in start_cells)

    # BFS stopping at goal cells (to-goal tube)
    vis_to_goal: set[int] = set(start_cells)
    q_tg: deque[int] = deque(start_cells)
    tube_exits_box = False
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

    # Full forward BFS from start cells (including through goal into stay)
    vis_full: set[int] = set(start_cells)
    q_full: deque[int] = deque(start_cells)
    while q_full:
        u = q_full.popleft()
        succs = succ_lists[u]
        if succs is None:
            continue
        for s in succs:
            if s not in vis_full:
                vis_full.add(s)
                q_full.append(s)

    summary = {
        "table_valid": True,
        "n_theta": n_theta,
        "n_omega": n_omega,
        "total_cells": n_cells,
        "weight_count": controller_weight_count(ctrl),
        "goal_wholly_inside_count": len(goal_inside),
        "goal_intersecting_count": len(goal_inter),
        "good_count": len(good_cells),
        "max_rank": max_rank,
        "stay_count": len(stay_cells),
        "stay_invariant_covers_goal": stay_covers_goal,
        "start_cells_count": len(start_cells),
        "start_all_good": start_all_good,
        "tube_exits_box": tube_exits_box,
        "reachable_to_goal_count": len(vis_to_goal),
        "reachable_from_start_count": len(vis_full),
        "reachable_union_stay_count": len(vis_to_goal | stay_set),
    }

    return {
        "schema": SCHEMA_VERSION,
        "n_theta": n_theta,
        "n_omega": n_omega,
        "spec_digest": canonical_digest(spec_dict),
        "valid": True,
        "violations": [],
        "violation_details": [],
        "good_cells": good_cells,
        "ranks": ranks,
        "stay_cells": stay_cells,
        "allowed_masks": allowed_masks,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Independent certificate verification mode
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
    check_stay_covers_goal: bool = True,
    require_start_covered: bool = False,
    check_digest: bool = True,
    exact_refinement: bool = True,
    max_violation_details: int = 64,
) -> dict[str, Any]:
    """Independently verify a claimed certificate against actual network, trig table, and ODE dynamics.

    Never short-circuits on spec_digest: always runs full trig-table, controller action-set,
    continuous-time ODE, rank-decrease, wrap-around, and inter-sample stay checks.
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

    spec_ok, spec_viols, spec_details = _validate_spec_and_trig(spec_dict)
    for v in spec_viols:
        if v not in violations:
            violations.append(v)
    for d in spec_details:
        if len(details) < max_violation_details:
            details.append(d)

    if not spec_ok:
        return {
            "valid": False,
            "violations": violations,
            "violation_details": details,
            "summary": {"table_valid": BAD_TRIG_TABLE not in violations},
        }

    if not isinstance(cert_dict, dict):
        _add_violation(INVALID_SPEC, {"detail": "cert_dict must be a dict"})
        return {"valid": False, "violations": violations, "violation_details": details, "summary": {}}

    n_theta = int(spec_dict["n_theta"])
    n_omega = int(spec_dict["n_omega"])
    n_cells = n_theta * n_omega
    if cert_dict.get("n_theta") != n_theta or cert_dict.get("n_omega") != n_omega:
        _add_violation(
            GRID_MISMATCH,
            {
                "spec_grid": [n_theta, n_omega],
                "cert_grid": [cert_dict.get("n_theta"), cert_dict.get("n_omega")],
            },
        )
        return {"valid": False, "violations": violations, "violation_details": details, "summary": {}}

    if check_digest and "spec_digest" in cert_dict and cert_dict["spec_digest"]:
        actual_digest = canonical_digest(spec_dict)
        if cert_dict["spec_digest"] != actual_digest:
            _add_violation(
                SPEC_DIGEST_MISMATCH,
                {"claimed": cert_dict["spec_digest"], "actual": actual_digest},
            )

    # Parse good_cells, ranks, stay_cells, allowed_masks
    raw_good = cert_dict.get("good_cells", [])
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

    raw_ranks = cert_dict.get("ranks")
    ranks_map: dict[int, int] = {}
    if raw_ranks is not None:
        r_ok, ranks_map, r_errs = _parse_ranks(raw_ranks, n_theta, n_omega)
        if not r_ok:
            for e in r_errs[:8]:
                _add_violation(INVALID_RANK, {"detail": e})
    elif len(good_set) > 0:
        _add_violation(INVALID_RANK, {"detail": "good_cells non-empty but ranks missing"})

    # Ensure good_set and ranks_map agree
    for cid in good_set:
        if cid not in ranks_map:
            _add_violation(INVALID_RANK, {"cid": cid, "detail": "good cell missing rank"})
    for cid in ranks_map:
        if cid not in good_set:
            _add_violation(INVALID_RANK, {"cid": cid, "detail": "ranked cell missing from good_cells"})

    raw_stay = cert_dict.get("stay_cells", [])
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

    claimed_transitions_raw = cert_dict.get("claimed_transitions")

    delta_num = int(spec_dict.get("delta_num", DEFAULT_DELTA_NUM))
    delta_den = int(spec_dict.get("delta_den", DEFAULT_DELTA_DEN))
    delta_d = _delta_to_scaled(delta_num, delta_den)
    m_trig = int(spec_dict.get("m_trig", M_TRIG_DEFAULT))
    rho_t_n = int(spec_dict.get("rho_theta_num", RHO_THETA_NUM))
    rho_t_d = int(spec_dict.get("rho_theta_den", RHO_THETA_DEN))
    rho_w_n = int(spec_dict.get("rho_omega_num", RHO_OMEGA_NUM))
    rho_w_d = int(spec_dict.get("rho_omega_den", RHO_OMEGA_DEN))

    ctrl = spec_dict["controller"]
    compiled_mlp = CompiledQ411MLP(ctrl) if ctrl["kind"] == "q411_mlp" else None
    bins_cache = [angle_bin_set(i, n_theta, m_trig, rho_t_n, rho_t_d) for i in range(n_theta)]
    w_range_cache = [velocity_q_range(j, n_omega, rho_w_n, rho_w_d) for j in range(n_omega)]

    goal_inside_set = set(goal_wholly_inside_cells(n_theta, n_omega))
    goal_inter = goal_intersecting_cells(n_theta, n_omega)
    start_cells = start_intersecting_cells(n_theta, n_omega)

    # Cache angle/velocity scaled bounds and substep-0 trig only for touched cells
    checked_cells = sorted(good_set | stay_set)
    t0_cache: dict[int, tuple[int, int]] = {}
    v0_cache: dict[int, tuple[int, int]] = {}
    trig0_cache: dict[int, tuple[int, int, int, int]] = {}

    def _get_transition(i: int, j: int, k: int) -> tuple[bool, bool, bool, int, int, int, int]:
        if transitions is not None:
            return transitions.get(i, j, k)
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
                {"cell": [i, j], "detail": "rank=0 claimed on cell not wholly inside goal box"},
            )

        # Independently compute exact sound allowed actions from actual controller & trig table
        actual_mask = allowed_actions_mask_for_cell(
            spec_dict,
            i,
            j,
            compiled_mlp=compiled_mlp,
            bins_cache=bins_cache,
            w_range_cache=w_range_cache,
            exact_refinement=exact_refinement,
        )

        # Goal cells with rank==0 that are NOT in stay_cells do not take outgoing transitions;
        # still verify allowed_masks whenever provided (always for dense lists, or when present in sparse dicts).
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

            # Identify unwrapped vs wrapped angle successors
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

            # Optional explicit claimed_transitions verification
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

            # Check reachability rank decrease and stay forward invariance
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
            "good_count": len(good_set),
            "stay_count": len(stay_set),
            "stay_invariant_covers_goal": stay_covers_goal,
            "start_all_good": start_all_good,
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

    p_cert = sub.add_parser("certify", help="Certify a spec JSON and print summary (optionally save cert)")
    p_cert.add_argument("spec_path")
    p_cert.add_argument("--out", default=None)

    p_ver = sub.add_parser("verify", help="Independently verify a spec JSON + cert JSON pair")
    p_ver.add_argument("spec_path")
    p_ver.add_argument("cert_path")
    p_ver.add_argument("--require-start", action="store_true")

    args = parser.parse_args(argv)
    spec_dict = load_canonical_json(args.spec_path)
    if args.cmd == "certify":
        res = certify_controller(spec_dict)
        if args.out is not None:
            from control.r9_swing.spec import save_canonical_json

            save_canonical_json(args.out, res)
        print(json.dumps(res["summary"], indent=2, sort_keys=True))
        return 0 if res["valid"] else 1

    cert_dict = load_canonical_json(args.cert_path)
    ver = verify_certificate(spec_dict, cert_dict, require_start_covered=args.require_start)
    print(json.dumps(ver, indent=2, sort_keys=True))
    return 0 if ver["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
