#!/usr/bin/env python3
"""PhysProof Round 9 SWING — Independent Pure-Stdlib CartPole 4D Verifier (Checker B).

100% standalone Python >= 3.10 standard-library implementation with ZERO imports from
``cartpole_stage1.py`` and ZERO third-party dependencies (no numpy, no torch, no scipy).

Independently verifies CartPole 4D nonlinear swing-up tubes and upright hold invariance:
  1. Strict outward-rounded IEEE-754 interval arithmetic (``math.nextafter`` directed
     rounding with exact ``fractions.Fraction`` physical constants and conservative ``pi``
     enclosure so floating-point rounding error is rigorously bounded at every operation).
  2. Exact ``Q4.11`` integer-weight validation (via ``Fraction(w) * 2048`` exactness and
     signed 16-bit range ``[-32768, 32767]``) and tight outward-rounded DeepZ ReLU chord
     evaluation for ``trig5`` (5D), ``trig5_time`` (6D), and ``raw4`` (4D) MLPs, plus
     TV-LQR linear-feedback controllers.
  3. Independent continuous-time nonlinear ODE enclosure combining:
       - Trapezoidal quadratic reference curve ``q(t)`` with MVT defect enclosure (no RK4,
         no cubic Hermite),
       - Strict Picard-Lindelof a priori error-box validation ``hull(0, E0 + [0, tau]*Edot)
         strictly inside int(E)`` (enclosing ``|x(t)| <= x_max`` at ALL inter-sample times),
       - Direct Taylor-2 Picard zonotope propagation ``T2 = I + tau*J + (tau^2/2)*J^2``,
         ``D2 = (tau*I + (tau^2/2)*J)*B`` with exact ``(tau^3/6)*|J^2|*|Edot|`` Lagrange
         remainder and exact ``(tau^2/4)*delta*|J*B|`` time-varying disturbance bound (no
         matrix exponential).
  4. Independent true-nonlinear continuous-time upright-hold verifier for the shipped
     49-weight Lean ``4->8->1`` Q4.11 controller inside ``V(s) <= 107,374`` with
     ``|d(t)| <= delta`` and outward-rounded interval Sylvester SPD checks.
  5. Independent high-order adversarial corner + random trajectory auditor (``>= 1,000``
     trajectories with constant and bang-bang ``+-delta`` continuous-time disturbance).

All outputs are off-kernel numerical verifications (``KERNEL_AUTHORITY == 0``,
``status = "computed_sound_float64_not_lean_proved"``), never formal Lean kernel proofs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Off-kernel authority marker & exact constants
# ---------------------------------------------------------------------------
KERNEL_AUTHORITY: int = 0
CHECKER_ID: str = "cartpole_checker_b"
Q20_SCALE: int = 1 << 20      # 1,048,576
Q11_SCALE: int = 1 << 11      # 2,048
Q411_MIN_Q11: int = -32768
Q411_MAX_Q11: int = 32767
_UNIT_ROUND: float = 2.0 ** -53     # IEEE-754 binary64 unit roundoff u = 2^-53
_SUBNORMAL_ETA: float = 2.0 ** -1022


def _higham_gamma(n: int) -> float:
    """Conservative upper bound strictly exceeding Higham gamma_n = n*u / (1 - n*u) for IEEE-754 float64."""
    if n <= 0:
        return 0.0
    # Valid for all n <= 10^6; factor 2*(n+2)*u > 2 * gamma_n, rounded outward
    return math.nextafter(float(2 * (n + 2)) * _UNIT_ROUND, math.inf)


# ---------------------------------------------------------------------------
# 1. Strict Directed-Rounding IEEE-754 Float64 Interval Arithmetic
# ---------------------------------------------------------------------------
def _rd_dn(x: float, ulps: int = 2) -> float:
    """Outward downward rounding by ``ulps`` IEEE-754 ULPs."""
    if not math.isfinite(x):
        return -math.inf
    v = float(x)
    for _ in range(ulps):
        v = math.nextafter(v, -math.inf)
    return v


def _rd_up(x: float, ulps: int = 2) -> float:
    """Outward upward rounding by ``ulps`` IEEE-754 ULPs."""
    if not math.isfinite(x):
        return math.inf
    v = float(x)
    for _ in range(ulps):
        v = math.nextafter(v, math.inf)
    return v


@dataclass(frozen=True)
class IvB:
    """Closed real interval ``[lo, hi]`` with strict outward-rounded float64 operations."""
    lo: float
    hi: float

    def mid(self) -> float:
        return 0.5 * (self.lo + self.hi)

    def rad(self) -> float:
        m = self.mid()
        return _rd_up(max(m - self.lo, self.hi - m))

    def abs_max(self) -> float:
        return max(abs(self.lo), abs(self.hi))

    def is_finite(self) -> bool:
        return math.isfinite(self.lo) and math.isfinite(self.hi) and (self.lo <= self.hi)

    def contains(self, x: float) -> bool:
        return self.lo <= x <= self.hi

    def subset_of(self, other: "IvB") -> bool:
        return other.lo <= self.lo and self.hi <= other.hi

    def strict_subset_of(self, other: "IvB") -> bool:
        return other.lo < self.lo and self.hi < other.hi


def _frac_to_iv(q: Fraction) -> IvB:
    """Convert an exact rational ``Fraction`` to a sound outward-rounded float64 interval."""
    val = float(q)
    if Fraction(val) == q:
        return IvB(val, val)
    lo = val
    while Fraction(lo) > q:
        lo = math.nextafter(lo, -math.inf)
    hi = val
    while Fraction(hi) < q:
        hi = math.nextafter(hi, math.inf)
    return IvB(lo, hi)


# Provable float64 enclosures of pi, pi/2, 2*pi anchored to exact rational decimal digits
# 3.141592653589793238 < pi < 3.141592653589793239
_PI_LO_FRAC = Fraction(3141592653589793, 10**15)
_PI_HI_FRAC = Fraction(3141592653589794, 10**15)
PI_LO: float = _frac_to_iv(_PI_LO_FRAC).lo
PI_HI: float = _frac_to_iv(_PI_HI_FRAC).hi
HALF_PI_LO: float = _frac_to_iv(_PI_LO_FRAC / 2).lo
HALF_PI_HI: float = _frac_to_iv(_PI_HI_FRAC / 2).hi
TWO_PI_LO: float = _frac_to_iv(_PI_LO_FRAC * 2).lo
TWO_PI_HI: float = _frac_to_iv(_PI_HI_FRAC * 2).hi


IV_ZERO = IvB(0.0, 0.0)
IV_ONE = IvB(1.0, 1.0)


def ivb_pt(x: float) -> IvB:
    return IvB(float(x), float(x))


def ivb_hull(a: IvB, b: IvB) -> IvB:
    return IvB(min(a.lo, b.lo), max(a.hi, b.hi))


def ivb_add(a: IvB, b: IvB) -> IvB:
    return IvB(_rd_dn(a.lo + b.lo), _rd_up(a.hi + b.hi))


def ivb_sub(a: IvB, b: IvB) -> IvB:
    return IvB(_rd_dn(a.lo - b.hi), _rd_up(a.hi - b.lo))


def ivb_neg(a: IvB) -> IvB:
    return IvB(-a.hi, -a.lo)


def ivb_scale(k: float, a: IvB) -> IvB:
    if k == 0.0:
        return IV_ZERO
    if k > 0.0:
        return IvB(_rd_dn(k * a.lo), _rd_up(k * a.hi))
    return IvB(_rd_dn(k * a.hi), _rd_up(k * a.lo))


def ivb_mul(a: IvB, b: IvB) -> IvB:
    p1 = a.lo * b.lo
    p2 = a.lo * b.hi
    p3 = a.hi * b.lo
    p4 = a.hi * b.hi
    return IvB(_rd_dn(min(p1, p2, p3, p4)), _rd_up(max(p1, p2, p3, p4)))


def ivb_sq(a: IvB) -> IvB:
    if a.lo <= 0.0 <= a.hi:
        return IvB(0.0, _rd_up(max(a.lo * a.lo, a.hi * a.hi)))
    p1 = a.lo * a.lo
    p2 = a.hi * a.hi
    return IvB(_rd_dn(min(p1, p2)), _rd_up(max(p1, p2)))


def ivb_div(a: IvB, b: IvB) -> IvB:
    if b.lo <= 0.0 <= b.hi:
        raise ZeroDivisionError(f"Interval division crosses zero: [{b.lo}, {b.hi}]")
    inv_b = IvB(_rd_dn(1.0 / b.hi), _rd_up(1.0 / b.lo))
    return ivb_mul(a, inv_b)


def _scaled_two_pi_iv(k: int) -> IvB:
    if k == 0:
        return IV_ZERO
    if k > 0:
        return IvB(_rd_dn(k * TWO_PI_LO), _rd_up(k * TWO_PI_HI))
    return IvB(_rd_dn(k * TWO_PI_HI), _rd_up(k * TWO_PI_LO))


def ivb_sin(a: IvB) -> IvB:
    """Sound outward-rounded enclosure of ``sin([lo, hi])`` using conservative ``pi`` bounds."""
    if not a.is_finite() or (a.hi - a.lo) >= TWO_PI_LO:
        return IvB(-1.0, 1.0)
    s0 = math.sin(a.lo)
    s1 = math.sin(a.hi)
    lo = _rd_dn(min(s0, s1), ulps=4)
    hi = _rd_up(max(s0, s1), ulps=4)

    # Check overlap with peak pi/2 + 2*pi*k using conservative pi intervals
    k_peak_est = int(math.floor((a.lo - HALF_PI_LO) / TWO_PI_LO))
    half_pi_iv = IvB(HALF_PI_LO, HALF_PI_HI)
    for k in (k_peak_est - 1, k_peak_est, k_peak_est + 1, k_peak_est + 2):
        pk = ivb_add(half_pi_iv, _scaled_two_pi_iv(k))
        if pk.lo <= a.hi and a.lo <= pk.hi:
            hi = 1.0
            break

    # Check overlap with trough -pi/2 + 2*pi*k
    k_trough_est = int(math.floor((a.lo + HALF_PI_HI) / TWO_PI_LO))
    neg_half_pi_iv = IvB(-HALF_PI_HI, -HALF_PI_LO)
    for k in (k_trough_est - 1, k_trough_est, k_trough_est + 1, k_trough_est + 2):
        tr = ivb_add(neg_half_pi_iv, _scaled_two_pi_iv(k))
        if tr.lo <= a.hi and a.lo <= tr.hi:
            lo = -1.0
            break

    return IvB(max(-1.0, lo), min(1.0, hi))


def ivb_cos(a: IvB) -> IvB:
    """Sound outward-rounded enclosure of ``cos([lo, hi]) = sin([lo + pi/2, hi + pi/2])``."""
    if not a.is_finite() or (a.hi - a.lo) >= TWO_PI_LO:
        return IvB(-1.0, 1.0)
    shifted = IvB(_rd_dn(a.lo + HALF_PI_LO), _rd_up(a.hi + HALF_PI_HI))
    return ivb_sin(shifted)


def wrap_angle_pi_b(th: float) -> float:
    w = (th + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if w == -math.pi else w


# ---------------------------------------------------------------------------
# 2. CartPole Physics & Shipped Lean Upright Contract (Exact Rational Anchors)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CartPoleSpecB:
    """True nonlinear 4D CartPole specification matching Round 9 SWING Section 4."""
    M: float = 1.0
    m: float = 0.1
    l: float = 0.5
    g: float = 9.8
    G_u: float = 10.0
    b_x: float = 0.1
    b_th: float = 0.05
    dt: float = 1.0 / 32.0
    x_max: float = 2.4
    u_max: float = 1.5
    delta: float = 0.005

    def exact_iv_constants(self) -> Dict[str, IvB]:
        """Exact outward-rounded interval enclosures of all rational physical ratios."""
        M_q = Fraction(str(self.M))
        m_q = Fraction(str(self.m))
        l_q = Fraction(str(self.l))
        g_q = Fraction(str(self.g))
        Gu_q = Fraction(str(self.G_u))
        bx_q = Fraction(str(self.b_x))
        bth_q = Fraction(str(self.b_th))
        tot_q = M_q + m_q
        ml_q = m_q * l_q
        mu_q = m_q / tot_q
        denom_min_q = l_q * (Fraction(4, 3) - mu_q)
        denom_max_q = l_q * Fraction(4, 3)
        return {
            "l": _frac_to_iv(l_q),
            "g": _frac_to_iv(g_q),
            "four_thirds": _frac_to_iv(Fraction(4, 3)),
            "mu": _frac_to_iv(mu_q),
            "inv_tot": _frac_to_iv(Fraction(1, 1) / tot_q),
            "ml": _frac_to_iv(ml_q),
            "ml_tot": _frac_to_iv(ml_q / tot_q),
            "Gu": _frac_to_iv(Gu_q),
            "Gu_tot": _frac_to_iv(Gu_q / tot_q),
            "bx": _frac_to_iv(bx_q),
            "bx_tot": _frac_to_iv(bx_q / tot_q),
            "bth_tot": _frac_to_iv(bth_q / tot_q),
            "denom_min": _frac_to_iv(denom_min_q),
            "denom_max": _frac_to_iv(denom_max_q),
        }


@dataclass(frozen=True)
class UprightBasinSpecB:
    """Shipped upright Lyapunov ellipsoid & 49-weight Q4.11 Lean controller constants."""
    basin_c: int = 107374
    c_trap: int = 25166
    lam_min_q20: int = 996147
    u_clamp_q20: int = 4194304  # 4.0
    p_mat: Tuple[Tuple[int, int, int, int], ...] = (
        (9801984, 4996352, 14606848, 3572480),
        (4996352, 3449344, 10136320, 2495744),
        (14606848, 10136320, 33554432, 7666176),
        (3572480, 2495744, 7666176, 1899008),
    )
    t_mat: Tuple[Tuple[int, int, int, int], ...] = (
        (342960, -576104, 16298, 59749),
        (0, 1130217, -1649676, -2070031),
        (0, 0, 553344, -374566),
        (0, 0, 0, 4262634),
    )
    # Shipped 4 -> 8 -> 1 Q4.11 weights stored in Q20 multiples of 512 (b2 = 0)
    shipped_layer_q20: Tuple[Tuple[Tuple[int, int, int, int], int, int], ...] = (
        ((602624, 579584, 2448896, 607744), 681472, 1514496),
        ((-602624, -579584, -2449408, -607744), 681472, -1514496),
        ((542208, 432128, 2066944, 463872), 681472, 1513984),
        ((-542208, -432128, -2066944, -463872), 681472, -1513984),
        ((74752, 105984, 1452032, 334336), -116224, 279552),
        ((-85504, -106496, -1451520, -333824), -116736, -279552),
        ((312832, 179712, 839680, 386048), -116736, 277504),
        ((-312832, -179712, -839680, -386048), -116736, -277504),
    )
    b2_q20: int = 0


UPRIGHT_SPEC = UprightBasinSpecB()


def lyapunov_v_point(s: Sequence[float], spec: UprightBasinSpecB = UPRIGHT_SPEC) -> float:
    """Evaluate ``V(s) = s_w^T P s_w`` at a point state (angle wrapped to ``(-pi, pi]``)."""
    sw = (float(s[0]), float(s[1]), wrap_angle_pi_b(float(s[2])), float(s[3]))
    P = spec.p_mat
    acc = 0.0
    for i in range(4):
        row = P[i]
        acc += sw[i] * (row[0] * sw[0] + row[1] * sw[1] + row[2] * sw[2] + row[3] * sw[3])
    return acc


def lyapunov_v_box_upper(box: Sequence[IvB], k_turn: int, spec: UprightBasinSpecB = UPRIGHT_SPEC) -> float:
    """Outward-rounded upper bound on ``max_{s in box} V(s_w)`` for a single winding ``k_turn``.

    Fails closed (returns ``math.inf``) if the shifted angle interval straddles the ``+-pi`` branch cut.
    """
    shift_iv = _scaled_two_pi_iv(k_turn)
    bs = (box[0], box[1], ivb_sub(box[2], shift_iv), box[3])
    if not (bs[2].lo > -PI_LO and bs[2].hi < PI_LO):
        return math.inf
    P = spec.p_mat
    # Convex quadratic max on an axis-aligned box is attained at one of its 16 corners
    hi_max = 0.0
    for x0 in (bs[0].lo, bs[0].hi):
        for x1 in (bs[1].lo, bs[1].hi):
            for x2 in (bs[2].lo, bs[2].hi):
                for x3 in (bs[3].lo, bs[3].hi):
                    v = (ivb_pt(x0), ivb_pt(x1), ivb_pt(x2), ivb_pt(x3))
                    tot = IV_ZERO
                    for i in range(4):
                        row_sum = IV_ZERO
                        row = P[i]
                        for j in range(4):
                            row_sum = ivb_add(row_sum, ivb_scale(float(row[j]), v[j]))
                        tot = ivb_add(tot, ivb_mul(v[i], row_sum))
                    hi_max = max(hi_max, tot.hi)
    return hi_max


# ---------------------------------------------------------------------------
# 3. True Nonlinear CartPole ODE Vector Field & Analytical Jacobian (Point & IvB)
# ---------------------------------------------------------------------------
def cartpole_rhs_point(
    s: Sequence[float],
    u_eff: float,
    phys: CartPoleSpecB,
) -> Tuple[float, float, float, float]:
    """Point evaluation of the true nonlinear continuous-time 4D CartPole ODE."""
    _, xd, th, thd = float(s[0]), float(s[1]), float(s[2]), float(s[3])
    tot = phys.M + phys.m
    st = math.sin(th)
    ct = math.cos(th)
    ml = phys.m * phys.l
    denom = phys.l * (4.0 / 3.0 - (phys.m / tot) * ct * ct)
    temp = (phys.G_u * u_eff + ml * thd * thd * st - phys.b_x * xd) / tot
    a_th = (phys.g * st - ct * temp - (phys.b_th / tot) * thd) / denom
    a_x = temp - (ml / tot) * ct * a_th
    return (xd, a_x, thd, a_th)


def cartpole_jacobian_point(
    s: Sequence[float],
    u_eff: float,
    phys: CartPoleSpecB,
) -> Tuple[List[List[float]], List[float]]:
    """Point analytical Jacobian ``(J_s, B_u)`` of the true nonlinear 4D CartPole ODE."""
    _, xd, th, thd = float(s[0]), float(s[1]), float(s[2]), float(s[3])
    tot = phys.M + phys.m
    st = math.sin(th)
    ct = math.cos(th)
    ml = phys.m * phys.l
    ml_tot = ml / tot
    mu = phys.m / tot
    denom = phys.l * (4.0 / 3.0 - mu * ct * ct)
    d_denom_dth = 2.0 * ml_tot * st * ct

    temp = (phys.G_u * u_eff + ml * thd * thd * st - phys.b_x * xd) / tot
    dtemp_dxd = -phys.b_x / tot
    dtemp_dth = ml_tot * thd * thd * ct
    dtemp_dthd = 2.0 * ml_tot * thd * st
    dtemp_du = phys.G_u / tot

    n_th = phys.g * st - ct * temp - (phys.b_th / tot) * thd
    a_th = n_th / denom
    dn_dxd = -ct * dtemp_dxd
    dn_dth = phys.g * ct + st * temp - ct * dtemp_dth
    dn_dthd = -ct * dtemp_dthd - phys.b_th / tot
    dn_du = -ct * dtemp_du

    dath_dxd = dn_dxd / denom
    dath_dth = (dn_dth - a_th * d_denom_dth) / denom
    dath_dthd = dn_dthd / denom
    dath_du = dn_du / denom

    dax_dxd = dtemp_dxd - ml_tot * ct * dath_dxd
    dax_dth = dtemp_dth - ml_tot * (-st * a_th + ct * dath_dth)
    dax_dthd = dtemp_dthd - ml_tot * ct * dath_dthd
    dax_du = dtemp_du - ml_tot * ct * dath_du

    J_s = [
        [0.0, 1.0, 0.0, 0.0],
        [0.0, dax_dxd, dax_dth, dax_dthd],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, dath_dxd, dath_dth, dath_dthd],
    ]
    B_u = [0.0, dax_du, 0.0, dath_du]
    return J_s, B_u


def cartpole_rhs_iv(
    box: Sequence[IvB],
    u_eff: IvB,
    consts: Mapping[str, IvB],
) -> Tuple[IvB, IvB, IvB, IvB]:
    """Strict outward-rounded interval enclosure of the CartPole ODE vector field."""
    _, xd, th, thd = box[0], box[1], box[2], box[3]
    st = ivb_sin(th)
    ct = ivb_cos(th)
    ct2 = ivb_sq(ct)
    denom = ivb_mul(consts["l"], ivb_sub(consts["four_thirds"], ivb_mul(consts["mu"], ct2)))
    denom = IvB(max(consts["denom_min"].lo, denom.lo), min(consts["denom_max"].hi, denom.hi))
    thd2 = ivb_sq(thd)
    num_tmp = ivb_sub(
        ivb_add(ivb_mul(consts["Gu"], u_eff), ivb_mul(consts["ml"], ivb_mul(thd2, st))),
        ivb_mul(consts["bx"], xd),
    )
    temp = ivb_mul(consts["inv_tot"], num_tmp)
    n_th = ivb_sub(
        ivb_sub(ivb_mul(consts["g"], st), ivb_mul(ct, temp)),
        ivb_mul(consts["bth_tot"], thd),
    )
    a_th = ivb_div(n_th, denom)
    a_x = ivb_sub(temp, ivb_mul(consts["ml_tot"], ivb_mul(ct, a_th)))
    return (xd, a_x, thd, a_th)


def cartpole_jacobian_iv(
    box: Sequence[IvB],
    u_eff: IvB,
    consts: Mapping[str, IvB],
) -> Tuple[List[List[IvB]], List[IvB]]:
    """Strict outward-rounded interval enclosure of the analytical CartPole Jacobian."""
    _, xd, th, thd = box[0], box[1], box[2], box[3]
    st = ivb_sin(th)
    ct = ivb_cos(th)
    ct2 = ivb_sq(ct)
    denom = ivb_mul(consts["l"], ivb_sub(consts["four_thirds"], ivb_mul(consts["mu"], ct2)))
    denom = IvB(max(consts["denom_min"].lo, denom.lo), min(consts["denom_max"].hi, denom.hi))
    d_denom_dth = ivb_scale(2.0, ivb_mul(consts["ml_tot"], ivb_mul(st, ct)))

    thd2 = ivb_sq(thd)
    num_tmp = ivb_sub(
        ivb_add(ivb_mul(consts["Gu"], u_eff), ivb_mul(consts["ml"], ivb_mul(thd2, st))),
        ivb_mul(consts["bx"], xd),
    )
    temp = ivb_mul(consts["inv_tot"], num_tmp)
    dtemp_dxd = ivb_neg(consts["bx_tot"])
    dtemp_dth = ivb_mul(consts["ml_tot"], ivb_mul(thd2, ct))
    dtemp_dthd = ivb_scale(2.0, ivb_mul(consts["ml_tot"], ivb_mul(thd, st)))
    dtemp_du = consts["Gu_tot"]

    n_th = ivb_sub(
        ivb_sub(ivb_mul(consts["g"], st), ivb_mul(ct, temp)),
        ivb_mul(consts["bth_tot"], thd),
    )
    a_th = ivb_div(n_th, denom)
    dn_dxd = ivb_neg(ivb_mul(ct, dtemp_dxd))
    dn_dth = ivb_sub(ivb_add(ivb_mul(consts["g"], ct), ivb_mul(st, temp)), ivb_mul(ct, dtemp_dth))
    dn_dthd = ivb_sub(ivb_neg(ivb_mul(ct, dtemp_dthd)), consts["bth_tot"])
    dn_du = ivb_neg(ivb_mul(ct, dtemp_du))

    dath_dxd = ivb_div(dn_dxd, denom)
    dath_dth = ivb_div(ivb_sub(dn_dth, ivb_mul(a_th, d_denom_dth)), denom)
    dath_dthd = ivb_div(dn_dthd, denom)
    dath_du = ivb_div(dn_du, denom)

    dax_dxd = ivb_sub(dtemp_dxd, ivb_mul(consts["ml_tot"], ivb_mul(ct, dath_dxd)))
    dax_dth = ivb_sub(
        dtemp_dth,
        ivb_mul(consts["ml_tot"], ivb_add(ivb_neg(ivb_mul(st, a_th)), ivb_mul(ct, dath_dth))),
    )
    dax_dthd = ivb_sub(dtemp_dthd, ivb_mul(consts["ml_tot"], ivb_mul(ct, dath_dthd)))
    dax_du = ivb_sub(dtemp_du, ivb_mul(consts["ml_tot"], ivb_mul(ct, dath_du)))

    J_iv = [
        [IV_ZERO, IV_ONE, IV_ZERO, IV_ZERO],
        [IV_ZERO, dax_dxd, dax_dth, dax_dthd],
        [IV_ZERO, IV_ZERO, IV_ZERO, IV_ONE],
        [IV_ZERO, dath_dxd, dath_dth, dath_dthd],
    ]
    B_iv = [IV_ZERO, dax_du, IV_ZERO, dath_du]
    return J_iv, B_iv


# ---------------------------------------------------------------------------
# 4. Outward-Rounded Zonotope & DeepZ Affine Forms
# ---------------------------------------------------------------------------
@dataclass
class ZonotopeB:
    """4D Zonotope ``{center + sum_j gens[j] * xi_j : xi_j in [-1, 1]}``."""
    center: Tuple[float, float, float, float]
    gens: List[Tuple[float, float, float, float]]

    @staticmethod
    def from_center_radii(center: Sequence[float], radii: Sequence[float]) -> "ZonotopeB":
        gens: List[Tuple[float, float, float, float]] = []
        for i in range(4):
            ri = abs(float(radii[i]))
            if ri > 0.0:
                g = [0.0, 0.0, 0.0, 0.0]
                g[i] = ri
                gens.append((g[0], g[1], g[2], g[3]))
        return ZonotopeB((float(center[0]), float(center[1]), float(center[2]), float(center[3])), gens)

    def radii(self) -> Tuple[float, float, float, float]:
        r = [0.0, 0.0, 0.0, 0.0]
        for g in self.gens:
            for i in range(4):
                r[i] = _rd_up(r[i] + abs(g[i]))
        return (r[0], r[1], r[2], r[3])

    def hull(self) -> Tuple[IvB, IvB, IvB, IvB]:
        r = self.radii()
        return (
            IvB(_rd_dn(self.center[0] - r[0]), _rd_up(self.center[0] + r[0])),
            IvB(_rd_dn(self.center[1] - r[1]), _rd_up(self.center[1] + r[1])),
            IvB(_rd_dn(self.center[2] - r[2]), _rd_up(self.center[2] + r[2])),
            IvB(_rd_dn(self.center[3] - r[3]), _rd_up(self.center[3] + r[3])),
        )

    def max_radius(self) -> float:
        return max(self.radii())

    def reduce_girard(self, max_gens: int = 96) -> "ZonotopeB":
        """Sound Girard order reduction keeping the ``max_gens`` largest generators."""
        if len(self.gens) <= max_gens:
            return self
        scored = sorted(
            self.gens,
            key=lambda g: max(abs(g[0]), abs(g[1]), abs(g[2]), abs(g[3])),
            reverse=True,
        )
        kept = list(scored[:max_gens])
        rem = [0.0, 0.0, 0.0, 0.0]
        for g in scored[max_gens:]:
            for i in range(4):
                rem[i] = _rd_up(rem[i] + abs(g[i]))
        for i in range(4):
            if rem[i] > 0.0:
                gv = [0.0, 0.0, 0.0, 0.0]
                gv[i] = rem[i]
                kept.append((gv[0], gv[1], gv[2], gv[3]))
        return ZonotopeB(self.center, kept)

    def lyapunov_upper(self, spec: UprightBasinSpecB = UPRIGHT_SPEC) -> float:
        """Strict outward-rounded upper bound on ``max_{s in Z} V(s_w)`` (Higham Theorem 3.1 + IvB).

        Fails closed (returns ``math.inf``) if the wrapped angle hull straddles ``+-pi``.
        """
        k_turn = int(round(self.center[2] / (2.0 * math.pi)))
        shift_iv = _scaled_two_pi_iv(k_turn)
        hull = self.hull()
        th_shifted_hull = ivb_sub(hull[2], shift_iv)
        if not (th_shifted_hull.lo > -PI_LO and th_shifted_hull.hi < PI_LO):
            return math.inf
        c_iv = (
            ivb_pt(self.center[0]),
            ivb_pt(self.center[1]),
            ivb_sub(ivb_pt(self.center[2]), shift_iv),
            ivb_pt(self.center[3]),
        )
        P = spec.p_mat
        # Exact outward-rounded P * c_iv and c_iv^T P c_iv
        pc_iv = []
        for i in range(4):
            s_i = IV_ZERO
            row = P[i]
            for k in range(4):
                s_i = ivb_add(s_i, ivb_scale(float(row[k]), c_iv[k]))
            pc_iv.append(s_i)
        c_pc = IV_ZERO
        for i in range(4):
            c_pc = ivb_add(c_pc, ivb_mul(c_iv[i], pc_iv[i]))

        # Fast outward-rounded linear and quadratic terms using exact Higham gamma_5 IEEE-754 bounds
        g5 = _higham_gamma(5)
        pf = [[float(P[i][k]) for k in range(4)] for i in range(4)]
        pabs = [[abs(pf[i][k]) for k in range(4)] for i in range(4)]
        pc_abs = [pc_iv[i].abs_max() for i in range(4)]
        pc_mid = [pc_iv[i].mid() for i in range(4)]
        pc_rad = [pc_iv[i].rad() for i in range(4)]

        pg: List[Tuple[float, float, float, float]] = []
        pg_err: List[Tuple[float, float, float, float]] = []
        lin_ub = 0.0
        for g in self.gens:
            g0, g1, g2, g3 = g
            a0, a1, a2, a3 = abs(g0), abs(g1), abs(g2), abs(g3)
            # Linear term 2 * |g^T P c|
            dot_c = g0 * pc_mid[0] + g1 * pc_mid[1] + g2 * pc_mid[2] + g3 * pc_mid[3]
            dot_c_abs = a0 * pc_abs[0] + a1 * pc_abs[1] + a2 * pc_abs[2] + a3 * pc_abs[3]
            dot_c_rad = a0 * pc_rad[0] + a1 * pc_rad[1] + a2 * pc_rad[2] + a3 * pc_rad[3]
            dot_c_ub = _rd_up(abs(dot_c) + _rd_up(dot_c_rad + _rd_up(g5 * dot_c_abs)))
            lin_ub = _rd_up(lin_ub + _rd_up(2.0 * dot_c_ub))

            # Precompute P * g and its componentwise Higham error bound
            p0 = pf[0][0] * g0 + pf[0][1] * g1 + pf[0][2] * g2 + pf[0][3] * g3
            p1 = pf[1][0] * g0 + pf[1][1] * g1 + pf[1][2] * g2 + pf[1][3] * g3
            p2 = pf[2][0] * g0 + pf[2][1] * g1 + pf[2][2] * g2 + pf[2][3] * g3
            p3 = pf[3][0] * g0 + pf[3][1] * g1 + pf[3][2] * g2 + pf[3][3] * g3
            e0 = _rd_up(g5 * (pabs[0][0] * a0 + pabs[0][1] * a1 + pabs[0][2] * a2 + pabs[0][3] * a3))
            e1 = _rd_up(g5 * (pabs[1][0] * a0 + pabs[1][1] * a1 + pabs[1][2] * a2 + pabs[1][3] * a3))
            e2 = _rd_up(g5 * (pabs[2][0] * a0 + pabs[2][1] * a1 + pabs[2][2] * a2 + pabs[2][3] * a3))
            e3 = _rd_up(g5 * (pabs[3][0] * a0 + pabs[3][1] * a1 + pabs[3][2] * a2 + pabs[3][3] * a3))
            pg.append((p0, p1, p2, p3))
            pg_err.append((e0, e1, e2, e3))

        quad_ub = 0.0
        ng = len(self.gens)
        for j in range(ng):
            g0, g1, g2, g3 = self.gens[j]
            a0, a1, a2, a3 = abs(g0), abs(g1), abs(g2), abs(g3)
            for l in range(j, ng):
                p0, p1, p2, p3 = pg[l]
                e0, e1, e2, e3 = pg_err[l]
                dot_jl = g0 * p0 + g1 * p1 + g2 * p2 + g3 * p3
                abs_jl = a0 * abs(p0) + a1 * abs(p1) + a2 * abs(p2) + a3 * abs(p3)
                err_jl = a0 * e0 + a1 * e1 + a2 * e2 + a3 * e3
                ub_jl = _rd_up(abs(dot_jl) + _rd_up(err_jl + _rd_up(g5 * abs_jl)))
                quad_ub = _rd_up(quad_ub + (ub_jl if j == l else _rd_up(2.0 * ub_jl)))

        zono_ub = _rd_up(c_pc.hi + _rd_up(lin_ub + quad_ub))
        box_ub = lyapunov_v_box_upper(hull, k_turn, spec)
        return min(zono_ub, box_ub)


@dataclass
class AffineB:
    """Scalar affine form ``c + sum_j g[j] * xi_j + err * xi_fresh`` with ``err >= 0``."""
    c: float
    g: List[float]
    err: float

    def bounds(self) -> IvB:
        r = self.err
        for gj in self.g:
            r = _rd_up(r + abs(gj))
        return IvB(_rd_dn(self.c - r), _rd_up(self.c + r))


def affine_trig_sin_cos_b(th: AffineB) -> Tuple[AffineB, AffineB]:
    """Sound outward-rounded Taylor-1 linearization of ``sin(th)`` and ``cos(th)``."""
    bd = th.bounds()
    r = _rd_up(max(abs(th.c - bd.lo), abs(bd.hi - th.c)))
    sc_iv = ivb_sin(ivb_pt(th.c))
    cc_iv = ivb_cos(ivb_pt(th.c))
    sc_mid = sc_iv.mid()
    cc_mid = cc_iv.mid()

    sin_iv = ivb_sin(bd)
    cos_iv = ivb_cos(bd)
    r2_hi = _rd_up(r * r)

    # sin(th) = sin(c) + cos(c)*(th - c) + R_sin, |R_sin| <= 0.5 * |sin|_max * r^2
    rem_sin = _rd_up(_rd_up(0.5 * _rd_up(sin_iv.abs_max() * r2_hi)) + sc_iv.rad())
    # Account for interval width of cos(c) multiplying (th - c), plus rounding of cc_mid * gj
    rem_sin = _rd_up(rem_sin + _rd_up(cc_iv.rad() * r))
    sin_g: List[float] = []
    sin_g_err = _rd_up(cc_iv.abs_max() * th.err)
    for gj in th.g:
        if gj == 0.0:
            sin_g.append(0.0)
        else:
            p_iv = ivb_scale(gj, ivb_pt(cc_mid))
            pm = p_iv.mid()
            sin_g.append(pm)
            sin_g_err = _rd_up(sin_g_err + p_iv.rad())
    sin_aff = AffineB(sc_mid, sin_g, _rd_up(rem_sin + sin_g_err))

    # cos(th) = cos(c) - sin(c)*(th - c) + R_cos, |R_cos| <= 0.5 * |cos|_max * r^2
    rem_cos = _rd_up(_rd_up(0.5 * _rd_up(cos_iv.abs_max() * r2_hi)) + cc_iv.rad())
    rem_cos = _rd_up(rem_cos + _rd_up(sc_iv.rad() * r))
    cos_g: List[float] = []
    cos_g_err = _rd_up(sc_iv.abs_max() * th.err)
    for gj in th.g:
        if gj == 0.0:
            cos_g.append(0.0)
        else:
            p_iv = ivb_scale(gj, ivb_pt(-sc_mid))
            pm = p_iv.mid()
            cos_g.append(pm)
            cos_g_err = _rd_up(cos_g_err + p_iv.rad())
    cos_aff = AffineB(cc_mid, cos_g, _rd_up(rem_cos + cos_g_err))
    return sin_aff, cos_aff


def affine_clamp_b(a: AffineB, u_max: float) -> AffineB:
    """Sound outward-rounded linear chord relaxation of ``clamp(a, -u_max, u_max)``."""
    bd = a.bounds()
    if bd.lo >= -u_max and bd.hi <= u_max:
        return a
    if bd.hi <= -u_max:
        return AffineB(-u_max, [0.0] * len(a.g), 0.0)
    if bd.lo >= u_max:
        return AffineB(u_max, [0.0] * len(a.g), 0.0)

    def _cl(x: float) -> float:
        return -u_max if x < -u_max else (u_max if x > u_max else x)

    y_lo = _cl(bd.lo)
    y_hi = _cl(bd.hi)
    # Exact slope interval (any single float slope lam in [0, 1] is sound once we bound exact residual!)
    lam = max(0.0, min(1.0, (y_hi - y_lo) / (bd.hi - bd.lo)))
    crit = [bd.lo, bd.hi]
    if bd.lo < -u_max < bd.hi:
        crit.append(-u_max)
    if bd.lo < u_max < bd.hi:
        crit.append(u_max)
    # Compute rigorous outward-rounded min/max of clamp(x) - lam * x over all piecewise-linear vertices
    d_min = math.inf
    d_max = -math.inf
    for x in crit:
        res_iv = ivb_sub(ivb_pt(_cl(x)), ivb_mul(ivb_pt(lam), ivb_pt(x)))
        d_min = min(d_min, res_iv.lo)
        d_max = max(d_max, res_iv.hi)
    off_iv = IvB(d_min, d_max)
    offset = off_iv.mid()
    e_chord = off_iv.rad()

    c_iv = ivb_add(ivb_mul(ivb_pt(lam), ivb_pt(a.c)), ivb_pt(offset))
    new_c = c_iv.mid()
    err_acc = _rd_up(_rd_up(lam * a.err) + _rd_up(e_chord + c_iv.rad()))
    new_g: List[float] = []
    for gj in a.g:
        if gj == 0.0:
            new_g.append(0.0)
        else:
            p_iv = ivb_mul(ivb_pt(lam), ivb_pt(gj))
            new_g.append(p_iv.mid())
            err_acc = _rd_up(err_acc + p_iv.rad())

    cand = AffineB(new_c, new_g, err_acc)
    cb = cand.bounds()
    # If relaxation exceeds full actuator box [-u_max, u_max], fall back to exact interval [y_lo, y_hi]
    if (cb.lo < -u_max or cb.hi > u_max) and cb.rad() >= u_max:
        y_iv = IvB(y_lo, y_hi)
        return AffineB(y_iv.mid(), [0.0] * len(a.g), y_iv.rad())
    return cand


# ---------------------------------------------------------------------------
# 5. Strict Q4.11 Validation & Controllers (MLP + TV-LQR)
# ---------------------------------------------------------------------------
class Q411ValidationError(ValueError):
    """Raised when a controller weight/bias violates exact Q4.11 integer encoding or range."""


def validate_q411_weight(val: Any, label: str = "weight") -> int:
    """Validate that ``val`` is a finite exact Q4.11 number ``k / 2048`` with ``k in [-32768, 32767]``."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise Q411ValidationError(f"{label} is not numeric: {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise Q411ValidationError(f"{label} is not finite: {val!r}")
    q = Fraction(fval) * Q11_SCALE
    if q.denominator != 1:
        raise Q411ValidationError(
            f"{label}={fval!r} is not an exact Q4.11 multiple of 1/{Q11_SCALE} (scaled={q})"
        )
    k = q.numerator
    if k < Q411_MIN_Q11 or k > Q411_MAX_Q11:
        raise Q411ValidationError(
            f"{label}={fval!r} (q11={k}) outside signed Q4.11 range [{Q411_MIN_Q11}, {Q411_MAX_Q11}]"
        )
    return k


@dataclass
class Q411NetB:
    """Validated exact Q4.11 MLP supporting ``trig5``, ``trig5_time``, and ``raw4``."""
    weights_q11: List[List[List[int]]]
    biases_q11: List[List[int]]
    weights: List[List[List[float]]]
    biases: List[List[float]]
    u_max: float
    input_mode: str = "trig5"
    time_horizon: int = 96
    policy_kind: str = "continuous"

    def param_count(self) -> int:
        return sum(len(row) for W in self.weights for row in W) + sum(len(b) for b in self.biases)

    def sha256(self) -> str:
        payload = json.dumps(
            {
                "biases": self.biases,
                "discrete_forces": [],
                "input_mode": self.input_mode,
                "param_count": self.param_count(),
                "policy_kind": self.policy_kind,
                "time_horizon": self.time_horizon,
                "u_max": self.u_max,
                "weights": self.weights,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def from_dict(d: Mapping[str, Any], *, strict_q411: bool = True) -> "Q411NetB":
        input_mode = str(d.get("input_mode", "trig5"))
        if input_mode not in ("trig5", "trig5_time", "raw4"):
            raise Q411ValidationError(f"Unsupported input_mode: {input_mode!r}")
        policy_kind = str(d.get("policy_kind", "continuous"))
        if policy_kind != "continuous":
            raise Q411ValidationError(f"Checker B only verifies continuous controllers, got {policy_kind!r}")
        u_max = float(d["u_max"])
        if not math.isfinite(u_max) or u_max <= 0.0:
            raise Q411ValidationError(f"Invalid u_max: {u_max!r}")
        time_horizon = int(d.get("time_horizon", 96))
        if time_horizon < 1:
            raise Q411ValidationError(f"Invalid time_horizon: {time_horizon!r}")

        raw_w = d["weights"]
        raw_b = d["biases"]
        if not raw_w or len(raw_w) != len(raw_b):
            raise Q411ValidationError("Mismatched weights/biases layer counts")

        expected_in = 4 if input_mode == "raw4" else (6 if input_mode == "trig5_time" else 5)
        w_q11_all: List[List[List[int]]] = []
        b_q11_all: List[List[int]] = []
        w_flt_all: List[List[List[float]]] = []
        b_flt_all: List[List[float]] = []

        for li, (W, b) in enumerate(zip(raw_w, raw_b)):
            if len(W) != len(b) or not W:
                raise Q411ValidationError(f"Layer {li} weight/bias shape mismatch")
            wq_layer: List[List[int]] = []
            wf_layer: List[List[float]] = []
            for ri, row in enumerate(W):
                if len(row) != expected_in:
                    raise Q411ValidationError(
                        f"Layer {li} row {ri} width {len(row)} != expected {expected_in}"
                    )
                if strict_q411:
                    q_row = [validate_q411_weight(v, f"W[{li}][{ri}][{ci}]") for ci, v in enumerate(row)]
                    wq_layer.append(q_row)
                    wf_layer.append([k / float(Q11_SCALE) for k in q_row])
                else:
                    wq_layer.append([0] * len(row))
                    wf_layer.append([float(v) for v in row])
            if strict_q411:
                bq_layer = [validate_q411_weight(v, f"b[{li}][{ri}]") for ri, v in enumerate(b)]
                bf_layer = [k / float(Q11_SCALE) for k in bq_layer]
            else:
                bq_layer = [0] * len(b)
                bf_layer = [float(v) for v in b]
            w_q11_all.append(wq_layer)
            b_q11_all.append(bq_layer)
            w_flt_all.append(wf_layer)
            b_flt_all.append(bf_layer)
            expected_in = len(W)

        if expected_in != 1:
            raise Q411ValidationError(f"Continuous CartPole MLP must have output dim 1, got {expected_in}")

        return Q411NetB(
            weights_q11=w_q11_all,
            biases_q11=b_q11_all,
            weights=w_flt_all,
            biases=b_flt_all,
            u_max=u_max,
            input_mode=input_mode,
            time_horizon=time_horizon,
            policy_kind=policy_kind,
        )

    @staticmethod
    def from_shipped_lean(spec: UprightBasinSpecB = UPRIGHT_SPEC) -> "Q411NetB":
        """Build validated ``4->8->1`` Q4.11 network from the shipped Lean contract."""
        w1 = [[w / float(Q20_SCALE) for w in nr[0]] for nr in spec.shipped_layer_q20]
        b1 = [nr[1] / float(Q20_SCALE) for nr in spec.shipped_layer_q20]
        w2 = [[nr[2] / float(Q20_SCALE) for nr in spec.shipped_layer_q20]]
        b2 = [spec.b2_q20 / float(Q20_SCALE)]
        return Q411NetB.from_dict(
            {
                "weights": [w1, w2],
                "biases": [b1, b2],
                "u_max": spec.u_clamp_q20 / float(Q20_SCALE),
                "input_mode": "raw4",
                "time_horizon": 96,
                "policy_kind": "continuous",
            },
            strict_q411=True,
        )

    def eval_point(self, s: Sequence[float], step_idx: int = 0) -> float:
        """Evaluate point control action clamped to ``[-u_max, u_max]``."""
        if self.input_mode == "raw4":
            h = [float(s[0]), float(s[1]), wrap_angle_pi_b(float(s[2])), float(s[3])]
        elif self.input_mode == "trig5_time":
            tn = min(1.0, max(0.0, float(step_idx) / float(self.time_horizon)))
            h = [float(s[0]), float(s[1]), math.sin(float(s[2])), math.cos(float(s[2])), float(s[3]), tn]
        else:
            h = [float(s[0]), float(s[1]), math.sin(float(s[2])), math.cos(float(s[2])), float(s[3])]
        n_layers = len(self.weights)
        for li, (W, b) in enumerate(zip(self.weights, self.biases)):
            nxt = [sum(row[j] * h[j] for j in range(len(h))) + b[i] for i, row in enumerate(W)]
            h = [v if v > 0.0 else 0.0 for v in nxt] if li < n_layers - 1 else nxt
        return max(-self.u_max, min(self.u_max, h[0]))

    def eval_deepz(
        self,
        z: ZonotopeB,
        step_idx: int = 0,
        sensor_quant_err: float = 0.0,
    ) -> AffineB:
        """Strict outward-rounded DeepZ zonotope propagation through the Q4.11 MLP.

        Tracks shared internal noise symbols for sensor quantization, ``sin``/``cos``
        Lagrange remainders, and hidden-layer crossing ReLUs; folds EVERY floating-point
        rounding error in every linear combination and ReLU chord into ``err``.
        """
        ng = len(z.gens)
        extra_q = 4 if sensor_quant_err > 0.0 else 0
        n_syms = ng + extra_q
        s_aff: List[AffineB] = []
        for i in range(4):
            g_i = [z.gens[j][i] for j in range(ng)]
            if extra_q:
                g_i.extend([0.0, 0.0, 0.0, 0.0])
                g_i[ng + i] = sensor_quant_err
            s_aff.append(AffineB(z.center[i], g_i, 0.0))

        if self.input_mode == "raw4":
            k_turn = int(round(z.center[2] / (2.0 * math.pi)))
            shift_iv = _scaled_two_pi_iv(k_turn)
            th_c_iv = ivb_sub(ivb_pt(s_aff[2].c), shift_iv)
            th_shifted = AffineB(th_c_iv.mid(), list(s_aff[2].g), _rd_up(s_aff[2].err + th_c_iv.rad()))
            th_bd = th_shifted.bounds()
            if not (th_bd.lo > -PI_LO and th_bd.hi < PI_LO):
                raise ValueError(
                    f"raw4 angle zonotope straddles +-pi branch cut: [{th_bd.lo}, {th_bd.hi}]"
                )
            h: List[AffineB] = [s_aff[0], s_aff[1], th_shifted, s_aff[3]]
        else:
            sin_raw, cos_raw = affine_trig_sin_cos_b(s_aff[2])
            n_syms += 2
            s0 = AffineB(s_aff[0].c, s_aff[0].g + [0.0, 0.0], s_aff[0].err)
            s1 = AffineB(s_aff[1].c, s_aff[1].g + [0.0, 0.0], s_aff[1].err)
            s3 = AffineB(s_aff[3].c, s_aff[3].g + [0.0, 0.0], s_aff[3].err)
            sin_a = AffineB(sin_raw.c, sin_raw.g + [sin_raw.err, 0.0], 0.0)
            cos_a = AffineB(cos_raw.c, cos_raw.g + [0.0, cos_raw.err], 0.0)
            if self.input_mode == "trig5_time":
                if step_idx <= 0:
                    t_iv = IV_ZERO
                elif step_idx >= self.time_horizon:
                    t_iv = IV_ONE
                else:
                    t_iv = _frac_to_iv(Fraction(step_idx, self.time_horizon))
                h = [s0, s1, sin_a, cos_a, s3, AffineB(t_iv.mid(), [0.0] * n_syms, t_iv.rad())]
            else:
                h = [s0, s1, sin_a, cos_a, s3]

        alive = [True] * len(h)
        n_layers = len(self.weights)
        for li, (W, b) in enumerate(zip(self.weights, self.biases)):
            active_prev = [j for j in range(len(h)) if alive[j]]
            k_act = len(active_prev)
            gamma_g = _higham_gamma(k_act)
            gamma_c = _higham_gamma(k_act + 1)
            sub_guard = _rd_up(float((n_syms + 1) * (k_act + 1)) * _SUBNORMAL_ETA)
            # Precompute L1 norm of each active input neuron's generator vector once
            h_g_l1 = [0.0] * len(h)
            for j in active_prev:
                s_l1 = 0.0
                for gm in h[j].g:
                    s_l1 += abs(gm)
                h_g_l1[j] = _rd_up(s_l1 * (1.0 + _higham_gamma(n_syms)))

            pre_list: List[AffineB] = []
            for i, row in enumerate(W):
                c_val = b[i]
                c_abs = abs(b[i])
                g_val = [0.0] * n_syms
                g_abs_l1 = 0.0
                err_val = 0.0
                for j in active_prev:
                    w_ij = row[j]
                    if w_ij == 0.0:
                        continue
                    aw = abs(w_ij)
                    hj = h[j]
                    c_val += w_ij * hj.c
                    c_abs += aw * abs(hj.c)
                    g_abs_l1 += aw * h_g_l1[j]
                    hj_g = hj.g
                    for m in range(n_syms):
                        gm = hj_g[m]
                        if gm != 0.0:
                            g_val[m] += w_ij * gm
                    if hj.err != 0.0:
                        err_val = _rd_up(err_val + _rd_up(aw * hj.err))

                # Rigorous Higham Theorem 3.1 IEEE-754 rounding bound across center + all n_syms generators
                rnd_c = _rd_up(gamma_c * _rd_up(c_abs))
                rnd_g = _rd_up(gamma_g * _rd_up(g_abs_l1))
                err_val = _rd_up(err_val + _rd_up(rnd_c + _rd_up(rnd_g + sub_guard)))
                pre_list.append(AffineB(c_val, g_val, err_val))

            if li < n_layers - 1:
                nxt: List[AffineB] = []
                nxt_alive: List[bool] = []
                cross_info: List[Tuple[int, float]] = []
                for i, aff in enumerate(pre_list):
                    bd = aff.bounds()
                    if bd.lo >= 0.0:
                        nxt.append(aff)
                        nxt_alive.append(True)
                    elif bd.hi <= 0.0:
                        nxt.append(AffineB(0.0, [], 0.0))
                        nxt_alive.append(False)
                    else:
                        # Sound DeepZ ReLU chord y ~ lam * x + mu on [bd.lo, bd.hi]
                        lam = max(0.0, min(1.0, bd.hi / (bd.hi - bd.lo)))
                        # Evaluate exact ReLU(x) - lam * x at the 3 critical points {bd.lo, 0, bd.hi}
                        r_lo = ivb_sub(IV_ZERO, ivb_mul(ivb_pt(lam), ivb_pt(bd.lo)))
                        r_0 = IV_ZERO
                        r_hi = ivb_sub(ivb_pt(bd.hi), ivb_mul(ivb_pt(lam), ivb_pt(bd.hi)))
                        res_lo = min(r_lo.lo, r_0.lo, r_hi.lo)
                        res_hi = max(r_lo.hi, r_0.hi, r_hi.hi)
                        res_iv = IvB(res_lo, res_hi)
                        mu = res_iv.mid()
                        e_tri = res_iv.rad()

                        c_out_iv = ivb_add(ivb_mul(ivb_pt(lam), ivb_pt(aff.c)), ivb_pt(mu))
                        new_g: List[float] = []
                        err_out = _rd_up(_rd_up(lam * aff.err) + c_out_iv.rad())
                        for gj in aff.g:
                            if gj == 0.0:
                                new_g.append(0.0)
                            else:
                                p_iv = ivb_mul(ivb_pt(lam), ivb_pt(gj))
                                new_g.append(p_iv.mid())
                                err_out = _rd_up(err_out + p_iv.rad())
                        nxt.append(AffineB(c_out_iv.mid(), new_g, err_out))
                        nxt_alive.append(True)
                        cross_info.append((i, e_tri))

                n_cross = len(cross_info)
                if n_cross > 0:
                    pad_z = [0.0] * n_cross
                    for idx_n, is_live in enumerate(nxt_alive):
                        if is_live:
                            nxt[idx_n].g.extend(pad_z)
                    for c_idx, (ni, e_tri) in enumerate(cross_info):
                        nxt[ni].g[n_syms + c_idx] = e_tri
                    n_syms += n_cross
                h = nxt
                alive = nxt_alive
            else:
                h = pre_list
                alive = [True] * len(h)

        out = h[0]
        u_err = out.err
        for m in range(ng, n_syms):
            u_err = _rd_up(u_err + abs(out.g[m]))
        return affine_clamp_b(AffineB(out.c, out.g[:ng], u_err), self.u_max)


@dataclass
class TVLQRNetB:
    """Independent loader & outward-rounded evaluator for TV-LQR classical controllers."""
    s_nom: List[Tuple[float, float, float, float]]
    u_nom: List[float]
    gains_K: List[Tuple[float, float, float, float]]
    u_max: float
    hold_gain: Tuple[float, float, float, float]

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "TVLQRNetB":
        def _chk_num(val: Any, label: str) -> float:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise Q411ValidationError(f"TVLQR {label} is not numeric: {val!r}")
            fval = float(val)
            if not math.isfinite(fval):
                raise Q411ValidationError(f"TVLQR {label} is not finite: {val!r}")
            return fval

        u_max = _chk_num(d["u_max"], "u_max")
        if u_max <= 0.0:
            raise Q411ValidationError(f"TVLQR u_max must be positive, got {u_max!r}")

        raw_hg = d["hold_gain"]
        if not isinstance(raw_hg, (list, tuple)) or len(raw_hg) != 4:
            raise Q411ValidationError("TVLQR hold_gain must have length 4")
        hold_gain = tuple(_chk_num(v, f"hold_gain[{i}]") for i, v in enumerate(raw_hg))

        raw_u = d["u_nom"]
        raw_s = d["s_nom"]
        raw_k = d["gains_K"]
        if not isinstance(raw_u, list) or not isinstance(raw_s, list) or not isinstance(raw_k, list):
            raise Q411ValidationError("TVLQR s_nom, u_nom, gains_K must be lists")
        if len(raw_s) != len(raw_u) + 1 or len(raw_k) != len(raw_u):
            raise Q411ValidationError(
                f"TVLQR array length mismatch: len(s_nom)={len(raw_s)}, len(u_nom)={len(raw_u)}, len(gains_K)={len(raw_k)}"
            )
        u_nom = [_chk_num(u, f"u_nom[{t}]") for t, u in enumerate(raw_u)]
        s_nom: List[Tuple[float, float, float, float]] = []
        for t, s in enumerate(raw_s):
            if not isinstance(s, (list, tuple)) or len(s) != 4:
                raise Q411ValidationError(f"TVLQR s_nom[{t}] must have length 4")
            s_nom.append(tuple(_chk_num(v, f"s_nom[{t}][{i}]") for i, v in enumerate(s)))  # type: ignore[arg-type]
        gains_K: List[Tuple[float, float, float, float]] = []
        for t, k_row in enumerate(raw_k):
            if not isinstance(k_row, (list, tuple)) or len(k_row) != 4:
                raise Q411ValidationError(f"TVLQR gains_K[{t}] must have length 4")
            gains_K.append(tuple(_chk_num(v, f"gains_K[{t}][{i}]") for i, v in enumerate(k_row)))  # type: ignore[arg-type]
        return TVLQRNetB(
            s_nom=s_nom,
            u_nom=u_nom,
            gains_K=gains_K,
            u_max=u_max,
            hold_gain=hold_gain,  # type: ignore[arg-type]
        )

    def eval_point(self, s: Sequence[float], step_idx: int = 0) -> float:
        if step_idx < len(self.u_nom):
            sn = self.s_nom[step_idx]
            K = self.gains_K[step_idx]
            u_ref = self.u_nom[step_idx]
            ds = (s[0] - sn[0], s[1] - sn[1], s[2] - sn[2], s[3] - sn[3])
        else:
            k_turn = int(round(s[2] / (2.0 * math.pi)))
            K = self.hold_gain
            u_ref = 0.0
            ds = (s[0], s[1], s[2] - 2.0 * math.pi * k_turn, s[3])
        u = u_ref - (K[0] * ds[0] + K[1] * ds[1] + K[2] * ds[2] + K[3] * ds[3])
        return max(-self.u_max, min(self.u_max, u))

    def eval_deepz(
        self,
        z: ZonotopeB,
        step_idx: int = 0,
        sensor_quant_err: float = 0.0,
    ) -> AffineB:
        ng = len(z.gens)
        if step_idx < len(self.u_nom):
            sn = self.s_nom[step_idx]
            K = self.gains_K[step_idx]
            u_ref = self.u_nom[step_idx]
            dc_iv = [ivb_sub(ivb_pt(z.center[i]), ivb_pt(sn[i])) for i in range(4)]
        else:
            k_turn = int(round(z.center[2] / (2.0 * math.pi)))
            shift_iv = _scaled_two_pi_iv(k_turn)
            th_hull_shifted = ivb_sub(z.hull()[2], shift_iv)
            if not (th_hull_shifted.lo > -PI_LO and th_hull_shifted.hi < PI_LO):
                raise ValueError(
                    f"TVLQR hold angle zonotope straddles +-pi branch cut: [{th_hull_shifted.lo}, {th_hull_shifted.hi}]"
                )
            K = self.hold_gain
            u_ref = 0.0
            dc_iv = [
                ivb_pt(z.center[0]),
                ivb_pt(z.center[1]),
                ivb_sub(ivb_pt(z.center[2]), shift_iv),
                ivb_pt(z.center[3]),
            ]
        u_c_iv = ivb_pt(u_ref)
        for i in range(4):
            u_c_iv = ivb_sub(u_c_iv, ivb_mul(ivb_pt(K[i]), dc_iv[i]))
        err_acc = u_c_iv.rad()
        if sensor_quant_err > 0.0:
            k_l1 = 0.0
            for i in range(4):
                k_l1 = _rd_up(k_l1 + abs(K[i]))
            err_acc = _rd_up(err_acc + _rd_up(k_l1 * sensor_quant_err))

        u_g: List[float] = []
        for j in range(ng):
            gj = z.gens[j]
            dot_iv = IV_ZERO
            for i in range(4):
                if gj[i] != 0.0 and K[i] != 0.0:
                    dot_iv = ivb_sub(dot_iv, ivb_mul(ivb_pt(K[i]), ivb_pt(gj[i])))
            u_g.append(dot_iv.mid())
            err_acc = _rd_up(err_acc + dot_iv.rad())
        return affine_clamp_b(AffineB(u_c_iv.mid(), u_g, err_acc), self.u_max)


def _validate_controller_contract(
    controller: Any,
    phys: CartPoleSpecB,
    *,
    horizon: Optional[int] = None,
    max_params: Optional[int] = None,
    allowed_input_modes: Optional[Sequence[str]] = None,
    require_horizon_match: bool = False,
    u_max_limit: Optional[float] = None,
) -> None:
    """Fail-closed contract guard enforcing actuator limits, parameter cap, input mode, and horizon."""
    limit = float(phys.u_max if u_max_limit is None else u_max_limit)
    if not math.isfinite(limit) or limit <= 0.0:
        raise Q411ValidationError(f"Invalid actuator limit: {limit!r}")
    ctrl_u_max = getattr(controller, "u_max", None)
    if isinstance(ctrl_u_max, bool) or not isinstance(ctrl_u_max, (int, float)) or not math.isfinite(float(ctrl_u_max)):
        raise Q411ValidationError(f"Controller missing finite u_max attribute: {ctrl_u_max!r}")
    ctrl_u_f = float(ctrl_u_max)
    if ctrl_u_f <= 0.0 or ctrl_u_f > limit:
        raise Q411ValidationError(
            f"Controller u_max={ctrl_u_f!r} violates allowed actuator limit (0, {limit!r}]"
        )
    if isinstance(controller, Q411NetB):
        if max_params is not None and controller.param_count() > max_params:
            raise Q411ValidationError(
                f"Controller param_count={controller.param_count()} exceeds max_params={max_params}"
            )
        if allowed_input_modes is not None and controller.input_mode not in allowed_input_modes:
            raise Q411ValidationError(
                f"Controller input_mode={controller.input_mode!r} not in allowed {tuple(allowed_input_modes)!r}"
            )
        if require_horizon_match and horizon is not None and controller.input_mode == "trig5_time":
            if controller.time_horizon != horizon:
                raise Q411ValidationError(
                    f"trig5_time controller time_horizon={controller.time_horizon} != verification horizon={horizon}"
                )


# ---------------------------------------------------------------------------
# 6. Independent Taylor-2 + Picard-Lindelof Zonotope ODE Propagator
# ---------------------------------------------------------------------------
def _trapezoidal_quadratic_ref(
    c0: Tuple[float, float, float, float],
    u_c: float,
    tau_iv: IvB,
    phys: CartPoleSpecB,
    consts: Mapping[str, IvB],
    n_defect_sub: int = 4,
) -> Tuple[
    Tuple[IvB, IvB, IvB, IvB],
    Tuple[float, float, float, float],
    Tuple[IvB, IvB, IvB, IvB],
    Tuple[IvB, IvB, IvB, IvB],
]:
    """Build degree-2 trapezoidal reference curve ``q(t) = c0 + t*f0 + (t^2/(2*tau))*(f1 - f0)``
    and rigorously enclose ``q(tau)``, ``q([0, tau])``, and defect ``r(t) = q'(t) - f(q(t), u_c)``
    via MVT over ``n_defect_sub`` subintervals.

    Zero RK4 and zero cubic Hermite polynomials are used; any approximation error in ``c1``
    enters ``r(t)`` identically and is rigorously enclosed.
    """
    tau_mid = tau_iv.mid()
    f0 = cartpole_rhs_point(c0, u_c, phys)
    # 4 fixed-point iterations for trapezoidal endpoint c1 ~ c0 + (tau/2)*(f0 + f(c1))
    c1_est = tuple(c0[i] + tau_mid * f0[i] for i in range(4))
    for _ in range(4):
        f1_est = cartpole_rhs_point(c1_est, u_c, phys)
        c1_est = tuple(c0[i] + 0.5 * tau_mid * (f0[i] + f1_est[i]) for i in range(4))
    f1 = cartpole_rhs_point(c1_est, u_c, phys)

    # Exact quadratic coefficients in normalized s = t / tau in [0, 1]:
    # q(s) = c0 + a1*s + a2*s^2  where a1 = tau*f0, a2 = (tau/2)*(f1 - f0)
    # q'(t) = (a1 + 2*a2*s) / tau = f0 + (f1 - f0)*s
    # q''(t) = (f1 - f0) / tau  (constant!)
    df = [ivb_sub(ivb_pt(f1[i]), ivb_pt(f0[i])) for i in range(4)]
    half_tau_iv = ivb_scale(0.5, tau_iv)
    inv_tau_iv = ivb_div(IV_ONE, tau_iv)

    a0_iv = [ivb_pt(c0[i]) for i in range(4)]
    a1_iv = [ivb_mul(tau_iv, ivb_pt(f0[i])) for i in range(4)]
    a2_iv = [ivb_mul(half_tau_iv, df[i]) for i in range(4)]
    q_dd_iv = [ivb_mul(df[i], inv_tau_iv) for i in range(4)]

    # Outward-rounded endpoint q(1) and midpoint q(0.5)
    q_tau_iv = tuple(ivb_add(ivb_add(a0_iv[i], a1_iv[i]), a2_iv[i]) for i in range(4))
    q_mid_pt = tuple(
        ivb_add(ivb_add(a0_iv[i], ivb_scale(0.5, a1_iv[i])), ivb_scale(0.25, a2_iv[i])).mid()
        for i in range(4)
    )

    u_pt = ivb_pt(u_c)
    q_hull: Optional[List[IvB]] = None
    r_hull: Optional[List[IvB]] = None

    for j in range(n_defect_sub):
        s_lo_iv = _frac_to_iv(Fraction(j, n_defect_sub))
        s_hi_iv = _frac_to_iv(Fraction(j + 1, n_defect_sub))
        s_iv = IvB(s_lo_iv.lo, s_hi_iv.hi)
        s2_iv = ivb_sq(s_iv)
        s_mid_iv = _frac_to_iv(Fraction(2 * j + 1, 2 * n_defect_sub))
        s_mid2_iv = ivb_sq(s_mid_iv)
        half_dt_hi = _rd_up(0.5 * tau_iv.hi / float(n_defect_sub))
        dt_iv = IvB(-half_dt_hi, half_dt_hi)

        q_sub = [ivb_add(ivb_add(a0_iv[i], ivb_mul(a1_iv[i], s_iv)), ivb_mul(a2_iv[i], s2_iv)) for i in range(4)]
        dq_sub = [ivb_add(ivb_pt(f0[i]), ivb_mul(df[i], s_iv)) for i in range(4)]

        q_m = [ivb_add(ivb_add(a0_iv[i], ivb_mul(a1_iv[i], s_mid_iv)), ivb_mul(a2_iv[i], s_mid2_iv)) for i in range(4)]
        dq_m = [ivb_add(ivb_pt(f0[i]), ivb_mul(df[i], s_mid_iv)) for i in range(4)]
        f_m = cartpole_rhs_iv(q_m, u_pt, consts)
        r_m = [ivb_sub(dq_m[i], f_m[i]) for i in range(4)]

        J_sub, _ = cartpole_jacobian_iv(q_sub, u_pt, consts)
        r_sub: List[IvB] = []
        for i in range(4):
            j_dq = IV_ZERO
            for k in range(4):
                j_dq = ivb_add(j_dq, ivb_mul(J_sub[i][k], dq_sub[k]))
            dr_i = ivb_sub(q_dd_iv[i], j_dq)
            r_sub.append(ivb_add(r_m[i], ivb_mul(dt_iv, dr_i)))

        if q_hull is None:
            q_hull = list(q_sub)
            r_hull = list(r_sub)
        else:
            assert r_hull is not None
            for i in range(4):
                q_hull[i] = ivb_hull(q_hull[i], q_sub[i])
                r_hull[i] = ivb_hull(r_hull[i], r_sub[i])

    assert q_hull is not None and r_hull is not None
    return (
        (q_tau_iv[0], q_tau_iv[1], q_tau_iv[2], q_tau_iv[3]),
        (q_mid_pt[0], q_mid_pt[1], q_mid_pt[2], q_mid_pt[3]),
        (q_hull[0], q_hull[1], q_hull[2], q_hull[3]),
        (r_hull[0], r_hull[1], r_hull[2], r_hull[3]),
    )


def _picard_validate_strict_b(
    e0_box: Sequence[IvB],
    q_hull: Sequence[IvB],
    r_hull: Sequence[IvB],
    u_c: float,
    u_dev: IvB,
    d_iv: IvB,
    tau: float,
    consts: Mapping[str, IvB],
) -> Optional[
    Tuple[
        Tuple[IvB, IvB, IvB, IvB],
        Tuple[IvB, IvB, IvB, IvB],
        Tuple[IvB, IvB, IvB, IvB],
        List[List[IvB]],
        List[IvB],
    ]
]:
    """Validate a strict Picard-Lindelof error enclosure ``E`` with ``hull(0, E0 + [0, tau]*Edot)
    strictly inside int(E)`` on all 8 faces (first-exit-time invariant).

    Returns ``(E, B, Edot, J_iv, Bu_iv)`` or ``None`` if Picard iteration fails/diverges.
    """
    u_tot_dev = ivb_add(u_dev, d_iv)
    u_eff = ivb_add(ivb_pt(u_c), u_tot_dev)
    tau_iv = IvB(0.0, tau)

    # Initial candidate strictly enclosing 0 and e0_box
    E = [
        IvB(_rd_dn(min(0.0, e0_box[i].lo) - 1e-7), _rd_up(max(0.0, e0_box[i].hi) + 1e-7))
        for i in range(4)
    ]
    B0 = [ivb_add(q_hull[i], E[i]) for i in range(4)]
    J0, Bu0 = cartpole_jacobian_iv(B0, u_eff, consts)
    for i in range(4):
        rhs_i = ivb_sub(ivb_mul(Bu0[i], u_tot_dev), r_hull[i])
        for k in range(4):
            rhs_i = ivb_add(rhs_i, ivb_mul(J0[i][k], E[k]))
        prop = ivb_hull(IV_ZERO, ivb_add(e0_box[i], ivb_mul(tau_iv, rhs_i)))
        merged = ivb_hull(E[i], prop)
        rad = merged.rad()
        E[i] = IvB(_rd_dn(merged.lo - 0.15 * rad - 1e-7), _rd_up(merged.hi + 0.15 * rad + 1e-7))

    for _ in range(18):
        if any((not e.is_finite()) or e.abs_max() > 1e4 for e in E):
            return None
        B = [ivb_add(q_hull[i], E[i]) for i in range(4)]
        J_iv, Bu_iv = cartpole_jacobian_iv(B, u_eff, consts)
        edot: List[IvB] = []
        prop_list: List[IvB] = []
        strict_ok = True
        for i in range(4):
            rhs_i = ivb_sub(ivb_mul(Bu_iv[i], u_tot_dev), r_hull[i])
            for k in range(4):
                rhs_i = ivb_add(rhs_i, ivb_mul(J_iv[i][k], E[k]))
            edot.append(rhs_i)
            prop = ivb_hull(IV_ZERO, ivb_add(e0_box[i], ivb_mul(tau_iv, rhs_i)))
            prop_list.append(prop)
            if not prop.strict_subset_of(E[i]):
                strict_ok = False
        if strict_ok:
            return (
                (E[0], E[1], E[2], E[3]),
                (B[0], B[1], B[2], B[3]),
                (edot[0], edot[1], edot[2], edot[3]),
                J_iv,
                Bu_iv,
            )
        for i in range(4):
            if not prop_list[i].strict_subset_of(E[i]):
                merged = ivb_hull(E[i], prop_list[i])
                rad = merged.rad()
                E[i] = IvB(_rd_dn(merged.lo - 0.35 * rad - 1e-6), _rd_up(merged.hi + 0.35 * rad + 1e-6))
    return None


def step_taylor2_zonotope_b(
    z: ZonotopeB,
    u_aff: AffineB,
    phys: CartPoleSpecB,
    consts: Optional[Mapping[str, IvB]] = None,
    *,
    dt: Optional[float] = None,
    n_sub: int = 4,
    max_gens: int = 96,
    reduce_output: bool = True,
    tamper_rem_scale: float = 1.0,
) -> Optional[Tuple[ZonotopeB, float, Tuple[IvB, IvB, IvB, IvB]]]:
    """Independent Taylor-2 Picard zonotope ODE step with outward-rounded Lagrange remainder.

    Returns ``(z_next, peak_abs_x_intersample, intersample_hull_4d)`` or ``None`` on Picard failure.
    ``tamper_rem_scale`` MUST remain ``1.0`` for sound checks; values ``< 1.0`` exist strictly for
    planted-fault negative-control testing.
    """
    c_map = consts if consts is not None else phys.exact_iv_constants()
    step_dt = phys.dt if dt is None else dt
    tau_iv = _frac_to_iv(Fraction(str(step_dt)) / n_sub)
    tau_hi = tau_iv.hi
    half_tau2_iv = ivb_scale(0.5, ivb_sq(tau_iv))
    sixth_tau3_hi = _rd_up(ivb_mul(tau_iv, ivb_sq(tau_iv)).hi / 6.0)
    quarter_tau2_hi = _rd_up(0.25 * ivb_sq(tau_iv).hi)
    delta_hi = _frac_to_iv(Fraction(str(phys.delta))).hi if phys.delta > 0.0 else 0.0
    d_iv = IvB(-delta_hi, delta_hi)

    cur_z = ZonotopeB(z.center, list(z.gens))
    u_c = u_aff.c
    u_g = list(u_aff.g)
    u_err = u_aff.err
    hull0 = cur_z.hull()
    peak_x = hull0[0].abs_max()
    step_inter_hull = list(hull0)

    for _ in range(n_sub):
        if len(u_g) < len(cur_z.gens):
            u_g = u_g + [0.0] * (len(cur_z.gens) - len(u_g))

        e0_rad = cur_z.radii()
        e0_box = tuple(IvB(-r, r) for r in e0_rad)
        u_bd = u_aff.bounds()
        u_dev = IvB(_rd_dn(u_bd.lo - u_c), _rd_up(u_bd.hi - u_c))

        q_tau_iv, q_mid_pt, q_hull, r_hull = _trapezoidal_quadratic_ref(
            cur_z.center, u_c, tau_iv, phys, c_map, n_defect_sub=4
        )
        pic = _picard_validate_strict_b(e0_box, q_hull, r_hull, u_c, u_dev, d_iv, tau_hi, c_map)
        if pic is None:
            return None
        E_box, B_box, Edot_box, J_iv, Bu_iv = pic
        peak_x = max(peak_x, B_box[0].abs_max())
        for i in range(4):
            step_inter_hull[i] = ivb_hull(step_inter_hull[i], B_box[i])

        # Midpoint Jacobian J_c, B_c (point floats; exact discrepancy absorbed in W_iv below)
        J_c, B_c = cartpole_jacobian_point(q_mid_pt, u_c, phys)

        # Outward-rounded J_c^2 and J_c * B_c
        J2_iv: List[List[IvB]] = [[IV_ZERO] * 4 for _ in range(4)]
        for i in range(4):
            for j in range(4):
                acc = IV_ZERO
                for k in range(4):
                    if J_c[i][k] != 0.0 and J_c[k][j] != 0.0:
                        acc = ivb_add(acc, ivb_mul(ivb_pt(J_c[i][k]), ivb_pt(J_c[k][j])))
                J2_iv[i][j] = acc
        JB_iv: List[IvB] = []
        for i in range(4):
            acc = IV_ZERO
            for k in range(4):
                if J_c[i][k] != 0.0 and B_c[k] != 0.0:
                    acc = ivb_add(acc, ivb_mul(ivb_pt(J_c[i][k]), ivb_pt(B_c[k])))
            JB_iv.append(acc)

        # Exact Taylor-2 transition operators T2 = I + tau*J_c + (tau^2/2)*J_c^2, D2 = (tau*I + (tau^2/2)*J_c)*B_c
        T2_mid = [[0.0] * 4 for _ in range(4)]
        T2_rad = [[0.0] * 4 for _ in range(4)]
        for i in range(4):
            for j in range(4):
                base = IV_ONE if i == j else IV_ZERO
                t_iv = ivb_add(
                    ivb_add(base, ivb_mul(tau_iv, ivb_pt(J_c[i][j]))),
                    ivb_mul(half_tau2_iv, J2_iv[i][j]),
                )
                T2_mid[i][j] = t_iv.mid()
                T2_rad[i][j] = t_iv.rad()

        D2_mid = [0.0] * 4
        D2_rad = [0.0] * 4
        for i in range(4):
            d2_iv = ivb_add(
                ivb_mul(tau_iv, ivb_pt(B_c[i])),
                ivb_mul(half_tau2_iv, JB_iv[i]),
            )
            D2_mid[i] = d2_iv.mid()
            D2_rad[i] = d2_iv.rad()

        # Nonlinear + defect + angle-varying disturbance residual W_iv
        W_iv: List[IvB] = []
        u_tot_dev = ivb_add(u_dev, d_iv)
        for i in range(4):
            wi = ivb_neg(r_hull[i])
            for k in range(4):
                dJ = ivb_sub(J_iv[i][k], ivb_pt(J_c[i][k]))
                wi = ivb_add(wi, ivb_mul(dJ, E_box[k]))
            dB = ivb_sub(Bu_iv[i], ivb_pt(B_c[i]))
            wi = ivb_add(wi, ivb_mul(dB, u_tot_dev))
            W_iv.append(wi)

        # Integral of (I + (tau - r)*J_c) * w(r) over [0, tau]:
        # in tau * W_iv + (tau^2 / 2) * J_c * W_iv (since tau - r >= 0 on [0, tau])
        W_int_iv: List[IvB] = []
        for i in range(4):
            jw_i = IV_ZERO
            for k in range(4):
                if J_c[i][k] != 0.0:
                    jw_i = ivb_add(jw_i, ivb_mul(ivb_pt(J_c[i][k]), W_iv[k]))
            W_int_iv.append(ivb_add(ivb_mul(tau_iv, W_iv[i]), ivb_mul(half_tau2_iv, jw_i)))

        # Updated center = mid(q(tau) + W_int_iv), folding center radius into rem_acc
        rem_acc = [0.0, 0.0, 0.0, 0.0]
        next_center_list: List[float] = []
        for i in range(4):
            c_iv = ivb_add(q_tau_iv[i], W_int_iv[i])
            next_center_list.append(c_iv.mid())
            rem_acc[i] = _rd_up(rem_acc[i] + c_iv.rad())

        # Propagate existing generators G_next = T2 * G + D2 * u_g with strict rounding enclosure
        new_gens: List[Tuple[float, float, float, float]] = []
        for j, gj in enumerate(cur_z.gens):
            ug_j = u_g[j]
            out_g = [0.0, 0.0, 0.0, 0.0]
            for i in range(4):
                s_iv = IV_ZERO
                for k in range(4):
                    if gj[k] != 0.0:
                        s_iv = ivb_add(s_iv, ivb_mul(ivb_pt(T2_mid[i][k]), ivb_pt(gj[k])))
                        if T2_rad[i][k] > 0.0:
                            rem_acc[i] = _rd_up(rem_acc[i] + _rd_up(T2_rad[i][k] * abs(gj[k])))
                if ug_j != 0.0:
                    s_iv = ivb_add(s_iv, ivb_mul(ivb_pt(D2_mid[i]), ivb_pt(ug_j)))
                    if D2_rad[i] > 0.0:
                        rem_acc[i] = _rd_up(rem_acc[i] + _rd_up(D2_rad[i] * abs(ug_j)))
                out_g[i] = s_iv.mid()
                rem_acc[i] = _rd_up(rem_acc[i] + s_iv.rad())
            new_gens.append((out_g[0], out_g[1], out_g[2], out_g[3]))

        # Independent control relaxation error generator D2 * u_err
        if u_err > 0.0:
            g_u = [0.0, 0.0, 0.0, 0.0]
            for i in range(4):
                p_iv = ivb_mul(ivb_pt(D2_mid[i]), ivb_pt(u_err))
                g_u[i] = p_iv.mid()
                rem_acc[i] = _rd_up(rem_acc[i] + p_iv.rad())
                if D2_rad[i] > 0.0:
                    rem_acc[i] = _rd_up(rem_acc[i] + _rd_up(D2_rad[i] * u_err))
            new_gens.append((g_u[0], g_u[1], g_u[2], g_u[3]))

        # Rank-1 average disturbance generator D2 * delta_hi + exact (tau^2 / 4) * delta_hi * |J_c * B_c|
        # bound for arbitrary measurable time-varying d(t) in [-delta, delta]
        if delta_hi > 0.0:
            g_d = [0.0, 0.0, 0.0, 0.0]
            for i in range(4):
                p_iv = ivb_mul(ivb_pt(D2_mid[i]), ivb_pt(delta_hi))
                g_d[i] = p_iv.mid()
                rem_acc[i] = _rd_up(rem_acc[i] + p_iv.rad())
                if D2_rad[i] > 0.0:
                    rem_acc[i] = _rd_up(rem_acc[i] + _rd_up(D2_rad[i] * delta_hi))
                var_i = _rd_up(_rd_up(quarter_tau2_hi * delta_hi) * JB_iv[i].abs_max())
                rem_acc[i] = _rd_up(rem_acc[i] + var_i)
            new_gens.append((g_d[0], g_d[1], g_d[2], g_d[3]))

        # Exact Taylor-2 Lagrange remainder: int_0^tau (tau - r) J_c^2 (e(r) - e0) dr
        # Bounded by min((tau^3/6) * |J_c^2| * |Edot|_max, (tau^2/2) * |J_c^2| * |E - e0|_max)
        edot_max = [Edot_box[k].abs_max() for k in range(4)]
        diff_e_max = [ivb_sub(E_box[k], e0_box[k]).abs_max() for k in range(4)]
        for i in range(4):
            lag_a = 0.0
            lag_b = 0.0
            for k in range(4):
                j2_abs = J2_iv[i][k].abs_max()
                if j2_abs > 0.0:
                    lag_a = _rd_up(lag_a + _rd_up(j2_abs * edot_max[k]))
                    lag_b = _rd_up(lag_b + _rd_up(j2_abs * diff_e_max[k]))
            rem_t2 = min(_rd_up(sixth_tau3_hi * lag_a), _rd_up(half_tau2_iv.hi * lag_b))
            rem_acc[i] = _rd_up(rem_acc[i] + rem_t2)

        # Append axis-aligned remainder generators (scaled by tamper_rem_scale; 1.0 in normal mode)
        for i in range(4):
            val = rem_acc[i] * tamper_rem_scale
            if val > 0.0:
                rv = [0.0, 0.0, 0.0, 0.0]
                rv[i] = val
                new_gens.append((rv[0], rv[1], rv[2], rv[3]))

        cur_z = ZonotopeB(
            (next_center_list[0], next_center_list[1], next_center_list[2], next_center_list[3]),
            new_gens,
        )

    if reduce_output:
        cur_z = cur_z.reduce_girard(max_gens=max_gens)
    return cur_z, peak_x, (step_inter_hull[0], step_inter_hull[1], step_inter_hull[2], step_inter_hull[3])


@dataclass
class TubeReportB:
    ok: bool
    radius: float
    reached_upright_basin: bool
    hit_track_wall: bool
    diverged: bool
    steps_taken: int
    peak_abs_x: float
    final_v_upper: float
    min_v_upper: float
    final_radii: Tuple[float, float, float, float]
    step_hulls: List[Tuple[IvB, IvB, IvB, IvB]]
    intersample_hulls: List[Tuple[IvB, IvB, IvB, IvB]]


def propagate_tube_b(
    controller: Any,
    phys: CartPoleSpecB,
    start_center: Sequence[float] = (0.0, 0.0, math.pi, 0.0),
    start_radii: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
    horizon: int = 96,
    *,
    target_v_limit: float = float(UPRIGHT_SPEC.basin_c),
    n_sub: int = 4,
    max_gens: int = 96,
    sensor_quant_err: float = 0.0,
    stop_on_reach: bool = True,
    tamper_rem_scale: float = 1.0,
    max_params: Optional[int] = None,
    allowed_input_modes: Optional[Sequence[str]] = None,
    require_horizon_match: bool = False,
) -> TubeReportB:
    """Propagate a 4D start box through the true nonlinear CartPole ODE via Checker B."""
    _validate_controller_contract(
        controller, phys,
        horizon=horizon,
        max_params=max_params,
        allowed_input_modes=allowed_input_modes,
        require_horizon_match=require_horizon_match,
    )
    if not math.isfinite(sensor_quant_err) or sensor_quant_err < 0.0:
        raise ValueError(f"sensor_quant_err must be finite and >= 0, got {sensor_quant_err!r}")

    # Widen angle start radius by outward pi rounding error whenever centered at +-pi
    eff_radii = [abs(float(r)) for r in start_radii]
    if abs(abs(float(start_center[2])) - math.pi) < 1e-12:
        pi_pad = _rd_up(max(PI_HI - math.pi, math.pi - PI_LO))
        eff_radii[2] = _rd_up(eff_radii[2] + pi_pad)

    consts = phys.exact_iv_constants()
    z = ZonotopeB.from_center_radii(start_center, eff_radii)
    init_rad = max(abs(float(r)) for r in start_radii)
    hull0 = z.hull()
    peak_x = hull0[0].abs_max()
    min_v = z.lyapunov_upper()
    step_hulls: List[Tuple[IvB, IvB, IvB, IvB]] = [hull0]
    inter_hulls: List[Tuple[IvB, IvB, IvB, IvB]] = []

    if peak_x > phys.x_max:
        return TubeReportB(
            ok=False, radius=init_rad, reached_upright_basin=False, hit_track_wall=True,
            diverged=False, steps_taken=0, peak_abs_x=peak_x, final_v_upper=min_v,
            min_v_upper=min_v, final_radii=z.radii(), step_hulls=step_hulls,
            intersample_hulls=inter_hulls,
        )

    reached = False
    hit_wall = False
    diverged = False
    steps_taken = 0

    for k in range(horizon):
        u_aff = controller.eval_deepz(z, step_idx=k, sensor_quant_err=sensor_quant_err)
        res = step_taylor2_zonotope_b(
            z, u_aff, phys, consts,
            n_sub=n_sub, max_gens=max_gens, tamper_rem_scale=tamper_rem_scale,
        )
        if res is None:
            diverged = True
            break
        z, step_peak_x, inter_h = res
        steps_taken = k + 1
        step_hulls.append(z.hull())
        inter_hulls.append(inter_h)
        peak_x = max(peak_x, step_peak_x)
        if peak_x > phys.x_max:
            hit_wall = True
            break
        v_ub = z.lyapunov_upper()
        min_v = min(min_v, v_ub)
        if v_ub <= target_v_limit:
            reached = True
            if stop_on_reach:
                break

    final_v = z.lyapunov_upper() if not diverged else math.inf
    ok = (not hit_wall) and (not diverged) and reached
    return TubeReportB(
        ok=ok,
        radius=init_rad,
        reached_upright_basin=reached,
        hit_track_wall=hit_wall,
        diverged=diverged,
        steps_taken=steps_taken,
        peak_abs_x=peak_x,
        final_v_upper=final_v,
        min_v_upper=min_v,
        final_radii=z.radii(),
        step_hulls=step_hulls,
        intersample_hulls=inter_hulls,
    )


def bisect_r_max_b(
    controller: Any,
    phys: CartPoleSpecB,
    horizon: int = 96,
    *,
    start_center: Tuple[float, float, float, float] = (0.0, 0.0, math.pi, 0.0),
    r_min: float = 1e-4,
    r_max_hi: float = 0.25,
    bisect_iters: int = 12,
    target_v_limit: float = float(UPRIGHT_SPEC.basin_c),
    n_sub: int = 4,
    max_gens: int = 96,
    sensor_quant_err: float = 0.0,
    tamper_rem_scale: float = 1.0,
    max_params: Optional[int] = None,
    allowed_input_modes: Optional[Sequence[str]] = None,
    require_horizon_match: bool = False,
) -> Dict[str, Any]:
    """Bisect the largest start-box radius ``r_max_zonotope`` independently verified by Checker B."""
    _validate_controller_contract(
        controller, phys,
        horizon=horizon,
        max_params=max_params,
        allowed_input_modes=allowed_input_modes,
        require_horizon_match=require_horizon_match,
    )

    def _chk(r: float) -> TubeReportB:
        return propagate_tube_b(
            controller, phys, start_center, (r, r, r, r), horizon,
            target_v_limit=target_v_limit, n_sub=n_sub, max_gens=max_gens,
            sensor_quant_err=sensor_quant_err, tamper_rem_scale=tamper_rem_scale,
            max_params=max_params, allowed_input_modes=allowed_input_modes,
            require_horizon_match=require_horizon_match,
        )

    res0 = _chk(0.0)
    if not res0.ok:
        return {
            "checker_id": CHECKER_ID,
            "status": "computed_sound_float64_not_lean_proved",
            "r_max_zonotope": 0.0,
            "zero_box_ok": False,
            "steps_taken": res0.steps_taken,
            "peak_abs_x": res0.peak_abs_x,
            "final_v_upper": res0.final_v_upper if math.isfinite(res0.final_v_upper) else None,
            "min_v_upper": res0.min_v_upper if math.isfinite(res0.min_v_upper) else None,
            "hit_track_wall": res0.hit_track_wall,
            "diverged": res0.diverged,
        }

    res_min = _chk(r_min)
    if not res_min.ok:
        return {
            "checker_id": CHECKER_ID,
            "status": "computed_sound_float64_not_lean_proved",
            "r_max_zonotope": 0.0,
            "zero_box_ok": True,
            "steps_taken": res_min.steps_taken,
            "peak_abs_x": res_min.peak_abs_x,
            "final_v_upper": res_min.final_v_upper if math.isfinite(res_min.final_v_upper) else None,
            "min_v_upper": res_min.min_v_upper if math.isfinite(res_min.min_v_upper) else None,
            "hit_track_wall": res_min.hit_track_wall,
            "diverged": res_min.diverged,
        }

    lo = r_min
    best_res = res_min
    hi = r_min
    while hi < r_max_hi:
        nxt = min(r_max_hi, hi * 2.0)
        cand = _chk(nxt)
        if cand.ok:
            lo = nxt
            best_res = cand
            hi = nxt
        else:
            hi = nxt
            break
    else:
        return {
            "checker_id": CHECKER_ID,
            "status": "computed_sound_float64_not_lean_proved",
            "r_max_zonotope": lo,
            "zero_box_ok": True,
            "steps_taken": best_res.steps_taken,
            "peak_abs_x": best_res.peak_abs_x,
            "final_v_upper": best_res.final_v_upper,
            "min_v_upper": best_res.min_v_upper,
            "hit_track_wall": best_res.hit_track_wall,
            "diverged": best_res.diverged,
        }

    for _ in range(bisect_iters):
        mid = 0.5 * (lo + hi)
        cand = _chk(mid)
        if cand.ok:
            lo = mid
            best_res = cand
        else:
            hi = mid

    return {
        "checker_id": CHECKER_ID,
        "status": "computed_sound_float64_not_lean_proved",
        "r_max_zonotope": lo,
        "zero_box_ok": True,
        "steps_taken": best_res.steps_taken,
        "peak_abs_x": best_res.peak_abs_x,
        "final_v_upper": best_res.final_v_upper,
        "min_v_upper": best_res.min_v_upper,
        "hit_track_wall": best_res.hit_track_wall,
        "diverged": best_res.diverged,
    }


# ---------------------------------------------------------------------------
# 7. Independent True-Nonlinear Continuous-Time Upright-Hold Verifier
# ---------------------------------------------------------------------------
def _det3_iv(m: Sequence[Sequence[IvB]]) -> IvB:
    t0 = ivb_mul(m[0][0], ivb_sub(ivb_mul(m[1][1], m[2][2]), ivb_mul(m[1][2], m[2][1])))
    t1 = ivb_mul(m[0][1], ivb_sub(ivb_mul(m[1][0], m[2][2]), ivb_mul(m[1][2], m[2][0])))
    t2 = ivb_mul(m[0][2], ivb_sub(ivb_mul(m[1][0], m[2][1]), ivb_mul(m[1][1], m[2][0])))
    return ivb_add(ivb_sub(t0, t1), t2)


def _is_spd_4x4_iv(m: Sequence[Sequence[IvB]]) -> bool:
    """Rigorous outward-rounded Sylvester criterion proving a symmetric 4x4 interval matrix is SPD."""
    if m[0][0].lo <= 0.0:
        return False
    d2 = ivb_sub(ivb_mul(m[0][0], m[1][1]), ivb_mul(m[0][1], m[1][0]))
    if d2.lo <= 0.0:
        return False
    sub3 = [[m[r][c] for c in range(3)] for r in range(3)]
    if _det3_iv(sub3).lo <= 0.0:
        return False
    d4 = IV_ZERO
    for c in range(4):
        minor = [[m[r][j] for j in range(4) if j != c] for r in range(1, 4)]
        term = ivb_mul(m[0][c], _det3_iv(minor))
        d4 = ivb_sub(d4, term) if (c % 2 == 1) else ivb_add(d4, term)
    return d4.lo > 0.0


def quad_diff_upper_b(
    z_next: ZonotopeB,
    z_cur: ZonotopeB,
    rho: float,
    spec: UprightBasinSpecB = UPRIGHT_SPEC,
) -> float:
    """Strict outward-rounded upper bound on ``max_{xi in [-1,1]^p} [V(s_next(xi)) - rho * V(s_cur(xi))]``."""
    p0 = len(z_cur.gens)
    p = len(z_next.gens)
    if p < p0:
        raise ValueError("z_next must retain all generators of z_cur without order reduction")

    k_turn = int(round(z_cur.center[2] / (2.0 * math.pi)))
    shift_iv = _scaled_two_pi_iv(k_turn)
    th_cur_sh = ivb_sub(z_cur.hull()[2], shift_iv)
    th_nxt_sh = ivb_sub(z_next.hull()[2], shift_iv)
    if not (th_cur_sh.lo > -PI_LO and th_cur_sh.hi < PI_LO and th_nxt_sh.lo > -PI_LO and th_nxt_sh.hi < PI_LO):
        return math.inf
    c0 = (
        ivb_pt(z_cur.center[0]),
        ivb_pt(z_cur.center[1]),
        ivb_sub(ivb_pt(z_cur.center[2]), shift_iv),
        ivb_pt(z_cur.center[3]),
    )
    cn = (
        ivb_pt(z_next.center[0]),
        ivb_pt(z_next.center[1]),
        ivb_sub(ivb_pt(z_next.center[2]), shift_iv),
        ivb_pt(z_next.center[3]),
    )
    P = spec.p_mat
    rho_iv = ivb_pt(rho)

    def _p_vec(vec: Sequence[IvB]) -> List[IvB]:
        out = []
        for i in range(4):
            s_i = IV_ZERO
            row = P[i]
            for k in range(4):
                s_i = ivb_add(s_i, ivb_scale(float(row[k]), vec[k]))
            out.append(s_i)
        return out

    pc0 = _p_vec(c0)
    pcn = _p_vec(cn)
    v0_c = IV_ZERO
    vn_c = IV_ZERO
    for i in range(4):
        v0_c = ivb_add(v0_c, ivb_mul(c0[i], pc0[i]))
        vn_c = ivb_add(vn_c, ivb_mul(cn[i], pcn[i]))
    k0_hi = ivb_sub(vn_c, ivb_mul(rho_iv, v0_c)).hi

    g0_pad = [tuple(ivb_pt(v) for v in g) for g in z_cur.gens] + [
        (IV_ZERO, IV_ZERO, IV_ZERO, IV_ZERO) for _ in range(p - p0)
    ]
    gn = [tuple(ivb_pt(v) for v in g) for g in z_next.gens]
    pg0 = [_p_vec(g) for g in g0_pad]
    pgn = [_p_vec(g) for g in gn]

    b_lin = 0.0
    for j in range(p):
        t_n = IV_ZERO
        t_0 = IV_ZERO
        for i in range(4):
            t_n = ivb_add(t_n, ivb_mul(gn[j][i], pcn[i]))
            t_0 = ivb_add(t_0, ivb_mul(g0_pad[j][i], pc0[i]))
        lj = ivb_sub(t_n, ivb_mul(rho_iv, t_0))
        b_lin = _rd_up(b_lin + _rd_up(2.0 * lj.abs_max()))

    Q_iv: List[List[IvB]] = [[IV_ZERO] * p for _ in range(p)]
    for j in range(p):
        for l in range(j, p):
            qn = IV_ZERO
            q0 = IV_ZERO
            for i in range(4):
                qn = ivb_add(qn, ivb_mul(gn[j][i], pgn[l][i]))
                q0 = ivb_add(q0, ivb_mul(g0_pad[j][i], pg0[l][i]))
            q_jl = ivb_sub(qn, ivb_mul(rho_iv, q0))
            Q_iv[j][l] = q_jl
            Q_iv[l][j] = q_jl

    # Rigorous outward-rounded SPD check on -Q_head (top-left 4x4 state generator block)
    # Valid for any p0 >= 4 since xi_{0:4}^T Q_{0:4,0:4} xi_{0:4} <= 0 whenever -Q_{0:4,0:4} > 0
    head_neg_def = False
    if p0 >= 4:
        neg_head = [[ivb_neg(Q_iv[i][j]) for j in range(4)] for i in range(4)]
        head_neg_def = _is_spd_4x4_iv(neg_head)

    b_quad = 0.0
    for j in range(p):
        for l in range(p):
            if head_neg_def and j < 4 and l < 4:
                continue
            q_jl = Q_iv[j][l]
            if j == l:
                if q_jl.hi > 0.0:
                    b_quad = _rd_up(b_quad + q_jl.hi)
            else:
                b_quad = _rd_up(b_quad + q_jl.abs_max())

    return _rd_up(k0_hi + _rd_up(b_lin + b_quad))


def verify_upright_hold_b(
    hold_controller: Optional[Any] = None,
    phys: Optional[CartPoleSpecB] = None,
    *,
    c_hold: float = float(UPRIGHT_SPEC.basin_c),
    c_trap: float = float(UPRIGHT_SPEC.c_trap),
    rho_target: float = 0.985,
    max_cells: int = 4096,
    max_depth: int = 18,
    n_sub: int = 2,
    sensor_quant_err: float = 1.0 / float(Q20_SCALE),
    spec: UprightBasinSpecB = UPRIGHT_SPEC,
) -> Dict[str, Any]:
    """Independent outward-rounded nonlinear upright-hold verifier for the shipped 49-weight Lean net."""
    phys = phys or CartPoleSpecB()
    ctrl = hold_controller if hold_controller is not None else Q411NetB.from_shipped_lean(spec)
    # Upright hold contract uses the Lean upright clamp (4.0) strictly isolated to upright hold
    hold_u_limit = spec.u_clamp_q20 / float(Q20_SCALE)
    _validate_controller_contract(ctrl, phys, u_max_limit=hold_u_limit)

    if not (math.isfinite(c_trap) and math.isfinite(c_hold) and 0.0 < c_trap <= c_hold):
        raise ValueError(f"Invalid upright basin levels: require 0 < c_trap ({c_trap}) <= c_hold ({c_hold})")

    P = spec.p_mat
    for i in range(4):
        for j in range(4):
            if P[i][j] != P[j][i]:
                raise ValueError(f"Lyapunov matrix P is not symmetric at ({i},{j})")
    p_iv_mat = [[ivb_pt(float(P[i][j])) for j in range(4)] for i in range(4)]
    if not _is_spd_4x4_iv(p_iv_mat):
        raise ValueError("Lyapunov matrix P failed outward-rounded SPD self-certification")

    consts = phys.exact_iv_constants()
    lam_min = float(spec.lam_min_q20)
    if not math.isfinite(lam_min) or lam_min <= 0.0:
        raise ValueError(f"Invalid lam_min_q20: {lam_min!r}")
    T_real = [[spec.t_mat[i][j] / float(Q20_SCALE) for j in range(4)] for i in range(4)]

    # Outward-rounded P_z = T^T P T for strict lower bound on V(T z)
    pt_iv = [
        [
            ivb_add(
                ivb_add(
                    ivb_scale(float(P[i][0]), ivb_pt(T_real[0][j])),
                    ivb_scale(float(P[i][1]), ivb_pt(T_real[1][j])),
                ),
                ivb_add(
                    ivb_scale(float(P[i][2]), ivb_pt(T_real[2][j])),
                    ivb_scale(float(P[i][3]), ivb_pt(T_real[3][j])),
                ),
            )
            for j in range(4)
        ]
        for i in range(4)
    ]
    pz_iv: List[List[IvB]] = [[IV_ZERO] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            acc = IV_ZERO
            for k in range(4):
                acc = ivb_add(acc, ivb_mul(ivb_pt(T_real[k][i]), pt_iv[k][j]))
            pz_iv[i][j] = acc

    # Fail-closed self-certification: prove T^T P T - lam_min * I is rigorously SPD
    pz_minus_lam = [
        [
            ivb_sub(pz_iv[i][j], ivb_pt(lam_min)) if i == j else pz_iv[i][j]
            for j in range(4)
        ]
        for i in range(4)
    ]
    if not _is_spd_4x4_iv(pz_minus_lam):
        raise ValueError(
            f"lam_min_q20={spec.lam_min_q20} failed outward-rounded SPD self-certification (T^T P T - lam_min*I not SPD)"
        )

    z_rad = _rd_up(math.sqrt(_rd_up(_rd_up(c_hold * 1.05) / lam_min)))
    z_trap_rad = min(0.5 * z_rad, math.sqrt((c_trap * 0.62) / (4.0 * lam_min)))

    def _z_cell_to_zono(z_lo: Sequence[float], z_hi: Sequence[float]) -> ZonotopeB:
        zc = [0.5 * (z_lo[j] + z_hi[j]) for j in range(4)]
        zr = [_rd_up(max(zc[j] - z_lo[j], z_hi[j] - zc[j])) for j in range(4)]
        sc_list = []
        sc_rem = [0.0] * 4
        for i in range(4):
            acc = IV_ZERO
            for j in range(4):
                if T_real[i][j] != 0.0:
                    acc = ivb_add(acc, ivb_mul(ivb_pt(T_real[i][j]), ivb_pt(zc[j])))
            sc_list.append(acc.mid())
            sc_rem[i] = acc.rad()
        gens: List[Tuple[float, float, float, float]] = []
        for j in range(4):
            g_col = [0.0, 0.0, 0.0, 0.0]
            for i in range(4):
                if T_real[i][j] != 0.0:
                    p_iv = ivb_mul(ivb_pt(T_real[i][j]), ivb_pt(zr[j]))
                    g_col[i] = p_iv.mid()
                    sc_rem[i] = _rd_up(sc_rem[i] + p_iv.rad())
            gens.append((g_col[0], g_col[1], g_col[2], g_col[3]))
        # Absorb tiny T*z representation rounding into the 4 diagonal axes (or extra gens)
        for i in range(4):
            if sc_rem[i] > 0.0:
                rv = [0.0, 0.0, 0.0, 0.0]
                rv[i] = sc_rem[i]
                gens.append((rv[0], rv[1], rv[2], rv[3]))
        return ZonotopeB((sc_list[0], sc_list[1], sc_list[2], sc_list[3]), gens)

    def _v_lower_z_cell(z_lo: Sequence[float], z_hi: Sequence[float]) -> float:
        zc = [0.5 * (z_lo[j] + z_hi[j]) for j in range(4)]
        zr = [_rd_up(max(zc[j] - z_lo[j], z_hi[j] - zc[j])) for j in range(4)]
        pzc = []
        for i in range(4):
            acc = IV_ZERO
            for k in range(4):
                acc = ivb_add(acc, ivb_mul(pz_iv[i][k], ivb_pt(zc[k])))
            pzc.append(acc)
        cval = IV_ZERO
        for i in range(4):
            cval = ivb_add(cval, ivb_mul(ivb_pt(zc[i]), pzc[i]))
        lin_hi = 0.0
        for i in range(4):
            lin_hi = _rd_up(lin_hi + _rd_up(2.0 * _rd_up(pzc[i].abs_max() * zr[i])))
        lb_tan = _rd_dn(cval.lo - lin_hi)

        min_sq_lo = 0.0
        for i in range(4):
            if z_lo[i] > 0.0:
                min_sq_lo = _rd_dn(min_sq_lo + _rd_dn(z_lo[i] * z_lo[i]))
            elif z_hi[i] < 0.0:
                min_sq_lo = _rd_dn(min_sq_lo + _rd_dn(z_hi[i] * z_hi[i]))
        lb_sph = _rd_dn(lam_min * min_sq_lo)
        return max(0.0, lb_tan, lb_sph)

    # Check inner trap ball around origin
    z_ball = _z_cell_to_zono([-z_trap_rad] * 4, [z_trap_rad] * 4)
    v_ball_cur = z_ball.lyapunov_upper(spec)
    u_ball = ctrl.eval_deepz(z_ball, step_idx=0, sensor_quant_err=sensor_quant_err)
    res_ball = step_taylor2_zonotope_b(z_ball, u_ball, phys, consts, n_sub=n_sub, reduce_output=False)
    ball_ok = False
    v_ball_next = math.inf
    if res_ball is not None:
        z_ball_next, ball_peak_x, _ = res_ball
        v_ball_next = z_ball_next.lyapunov_upper(spec)
        ball_ok = (v_ball_cur <= c_trap <= c_hold) and (v_ball_next <= c_trap) and (ball_peak_x <= phys.x_max)

    # Exact disjoint 8-slab cover of [-z_rad, z_rad]^4 \ [-z_trap_rad, z_trap_rad]^4
    work: List[Tuple[Tuple[float, ...], Tuple[float, ...], int]] = []
    core_lo = [-z_rad, -z_rad, -z_rad, -z_rad]
    core_hi = [z_rad, z_rad, z_rad, z_rad]
    for axis in range(4):
        lo_l, hi_l = list(core_lo), list(core_hi)
        hi_l[axis] = -z_trap_rad
        work.append((tuple(lo_l), tuple(hi_l), 0))
        lo_r, hi_r = list(core_lo), list(core_hi)
        lo_r[axis] = z_trap_rad
        work.append((tuple(lo_r), tuple(hi_r), 0))
        core_lo[axis] = -z_trap_rad
        core_hi[axis] = z_trap_rad

    n_outside = 0
    n_inside_trap = 1
    n_contracted = 0
    n_failed = 0
    worst_dv = -math.inf

    while work and (n_outside + n_inside_trap + n_contracted + n_failed) < max_cells:
        z_lo, z_hi, depth = work.pop()
        v_lo = _v_lower_z_cell(z_lo, z_hi)
        if v_lo > c_hold:
            n_outside += 1
            continue

        z_cell = _z_cell_to_zono(z_lo, z_hi)
        u_aff = ctrl.eval_deepz(z_cell, step_idx=0, sensor_quant_err=sensor_quant_err)
        res = step_taylor2_zonotope_b(z_cell, u_aff, phys, consts, n_sub=n_sub, reduce_output=False)
        if res is not None:
            z_nxt, peak_x, _ = res
            v_nxt_ub = z_nxt.lyapunov_upper(spec)
            dv_ub = quad_diff_upper_b(z_nxt, z_cell, rho_target, spec)
            if peak_x <= phys.x_max and (v_nxt_ub <= c_trap or (v_lo > 0.0 and dv_ub <= 0.0)):
                n_contracted += 1
                if v_lo > 0.0 and dv_ub <= 0.0:
                    worst_dv = max(worst_dv, dv_ub)
                continue

        if depth < max_depth and (len(work) + n_outside + n_inside_trap + n_contracted + n_failed + 2) <= max_cells:
            axis = max(range(4), key=lambda i: z_hi[i] - z_lo[i])
            mid = 0.5 * (z_lo[axis] + z_hi[axis])
            left_hi = list(z_hi)
            left_hi[axis] = mid
            right_lo = list(z_lo)
            right_lo[axis] = mid
            work.append((z_lo, tuple(left_hi), depth + 1))
            work.append((tuple(right_lo), z_hi, depth + 1))
        else:
            n_failed += 1

    n_unprocessed = len(work)
    verified = ball_ok and (n_failed == 0) and (n_unprocessed == 0)
    return {
        "checker_id": CHECKER_ID,
        "status": "computed_sound_float64_not_lean_proved",
        "hold_verified": verified,
        "c_hold": c_hold,
        "c_trap": c_trap,
        "rho_target": rho_target,
        "delta": phys.delta,
        "ball_trap_ok": ball_ok,
        "v_ball_cur": v_ball_cur,
        "v_ball_next": v_ball_next if math.isfinite(v_ball_next) else None,
        "cells_contracted": n_contracted,
        "cells_outside": n_outside,
        "cells_inside_trap": n_inside_trap,
        "cells_failed": n_failed,
        "cells_unprocessed": n_unprocessed,
        "worst_dv_upper": None if not math.isfinite(worst_dv) else worst_dv,
    }


# ---------------------------------------------------------------------------
# 8. Independent High-Order Adversarial Trajectory Auditor (>= 1,000 Runs)
# ---------------------------------------------------------------------------
def _rk4_step_high_order(
    s: Tuple[float, float, float, float],
    u: float,
    phys: CartPoleSpecB,
    d_sub: Sequence[float],
) -> Tuple[Tuple[float, float, float, float], float]:
    """Independent 8-substep RK4 trajectory rollout tracking peak inter-substep ``|x|``."""
    n_sub = len(d_sub)
    h = phys.dt / float(n_sub)
    x, xd, th, thd = s
    peak_x = abs(x)
    for d_val in d_sub:
        u_eff = u + d_val
        k1 = cartpole_rhs_point((x, xd, th, thd), u_eff, phys)
        k2 = cartpole_rhs_point(
            (x + 0.5 * h * k1[0], xd + 0.5 * h * k1[1], th + 0.5 * h * k1[2], thd + 0.5 * h * k1[3]),
            u_eff, phys,
        )
        k3 = cartpole_rhs_point(
            (x + 0.5 * h * k2[0], xd + 0.5 * h * k2[1], th + 0.5 * h * k2[2], thd + 0.5 * h * k2[3]),
            u_eff, phys,
        )
        k4 = cartpole_rhs_point(
            (x + h * k3[0], xd + h * k3[1], th + h * k3[2], thd + h * k3[3]),
            u_eff, phys,
        )
        x += (h / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        xd += (h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        th += (h / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
        thd += (h / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
        peak_x = max(peak_x, abs(x))
    return (x, xd, th, thd), peak_x


def run_adversarial_trajectories(
    controller: Any,
    phys: CartPoleSpecB,
    radius: float,
    horizon: int = 96,
    *,
    n_trajectories: int = 1024,
    start_center: Tuple[float, float, float, float] = (0.0, 0.0, math.pi, 0.0),
    target_v_limit: float = float(UPRIGHT_SPEC.basin_c),
    tube_report: Optional[TubeReportB] = None,
    hold_continuation_steps: int = 0,
    sensor_quant_err: float = 0.0,
    seed: int = 20270102,
    max_params: Optional[int] = None,
    allowed_input_modes: Optional[Sequence[str]] = None,
    require_horizon_match: bool = False,
) -> Dict[str, Any]:
    """Run ``>= 1,000`` adversarial corner + boundary + random trajectories under ``+-delta``.

    Checks actuator limit compliance, track-wall safety, exact handover-step Lyapunov arrival
    (when ``tube_report`` is supplied), strict containment inside ``tube_report.step_hulls``,
    and optional post-handover continuation under the shipped 49-weight Lean upright controller.
    """
    _validate_controller_contract(
        controller, phys,
        horizon=horizon,
        max_params=max_params,
        allowed_input_modes=allowed_input_modes,
        require_horizon_match=require_horizon_match,
    )
    if not math.isfinite(sensor_quant_err) or sensor_quant_err < 0.0:
        raise ValueError(f"sensor_quant_err must be finite and >= 0, got {sensor_quant_err!r}")

    rng = random.Random(seed)
    n_sub = 8
    d = phys.delta
    # Post-handover upright hold uses the shipped 49-weight Lean controller (Lean clamp 4.0 isolated here)
    hold_ctrl = Q411NetB.from_shipped_lean() if hold_continuation_steps > 0 else None

    # Build initial states + disturbance mode specs:
    # 1. All 16 corners x 4 extremal disturbance profiles = 64 deterministic corner runs
    # 2. 8 face centers x 2 disturbance profiles = 16 boundary runs
    # 3. Remaining random interior/boundary runs with random bang-bang switching +-delta
    specs: List[Tuple[Tuple[float, float, float, float], str]] = []
    for mask in range(16):
        s_corner = tuple(
            start_center[i] + (-radius if ((mask >> i) & 1) == 0 else radius) for i in range(4)
        )
        for mode in ("const_pos", "const_neg", "alt_step", "bang_sub"):
            specs.append((s_corner, mode))  # type: ignore[arg-type]

    for axis in range(4):
        for sgn in (-1.0, 1.0):
            s_face = list(start_center)
            s_face[axis] += sgn * radius
            specs.append((tuple(s_face), "const_pos"))  # type: ignore[arg-type]
            specs.append((tuple(s_face), "const_neg"))  # type: ignore[arg-type]

    while len(specs) < n_trajectories:
        if len(specs) % 3 == 0:
            # Sample on boundary face of [-r, r]^4
            face_ax = rng.randrange(4)
            s_pt = [start_center[i] + rng.uniform(-radius, radius) for i in range(4)]
            s_pt[face_ax] = start_center[face_ax] + rng.choice((-radius, radius))
        else:
            s_pt = [start_center[i] + rng.uniform(-radius, radius) for i in range(4)]
        mode = rng.choice(("bang_sub", "rand_sub", "const_pos", "const_neg", "alt_step"))
        specs.append((tuple(s_pt), mode))  # type: ignore[arg-type]

    wall_escapes = 0
    basin_misses = 0
    tube_escapes = 0
    hold_escapes = 0
    worst_peak_x = 0.0
    worst_arrival_v = 0.0
    worst_post_hold_v = 0.0

    has_fixed_handover = (tube_report is not None and tube_report.ok)
    check_horizon = tube_report.steps_taken if has_fixed_handover else horizon
    handover_k_turn: Optional[int] = None
    if has_fixed_handover and tube_report is not None and tube_report.step_hulls:
        handover_k_turn = int(round(tube_report.step_hulls[-1][2].mid() / (2.0 * math.pi)))

    for s0, d_mode in specs:
        s = s0
        traj_wall_bad = abs(s[0]) > phys.x_max
        traj_tube_bad = False
        traj_peak_x = abs(s[0])
        min_v = lyapunov_v_point(s)
        reached_any = (min_v <= target_v_limit)

        if tube_report is not None and tube_report.step_hulls:
            h0 = tube_report.step_hulls[0]
            if not all(h0[i].contains(s[i]) for i in range(4)):
                traj_tube_bad = True

        for k in range(check_horizon):
            if sensor_quant_err > 0.0:
                s_sensed = tuple(s[i] + rng.choice((-sensor_quant_err, sensor_quant_err)) for i in range(4))
            else:
                s_sensed = s
            u = controller.eval_point(s_sensed, step_idx=k)
            if abs(u) > phys.u_max + 1e-12:
                raise Q411ValidationError(f"Swing-up control |u|={abs(u)} exceeded phys.u_max={phys.u_max}")
            if d_mode == "const_pos":
                d_sub = [d] * n_sub
            elif d_mode == "const_neg":
                d_sub = [-d] * n_sub
            elif d_mode == "alt_step":
                dv = d if (k % 2 == 0) else -d
                d_sub = [dv] * n_sub
            elif d_mode == "bang_sub":
                d_sub = [d if rng.random() < 0.5 else -d for _ in range(n_sub)]
            else:
                d_sub = [rng.uniform(-d, d) for _ in range(n_sub)]

            s, step_px = _rk4_step_high_order(s, u, phys, d_sub)
            traj_peak_x = max(traj_peak_x, step_px)
            if step_px > phys.x_max:
                traj_wall_bad = True

            if tube_report is not None and (k + 1) < len(tube_report.step_hulls):
                hk = tube_report.step_hulls[k + 1]
                if not all(hk[i].contains(s[i]) for i in range(4)):
                    traj_tube_bad = True

            vk = lyapunov_v_point(s)
            min_v = min(min_v, vk)
            if not reached_any and vk <= target_v_limit:
                reached_any = True
                if not has_fixed_handover:
                    break

        worst_peak_x = max(worst_peak_x, traj_peak_x)
        if traj_wall_bad:
            wall_escapes += 1
        if traj_tube_bad:
            tube_escapes += 1

        if has_fixed_handover:
            # Verify arrival at the EXACT handover step `check_horizon` with single winding `handover_k_turn`
            v_handover = lyapunov_v_point(s)
            same_winding = True
            if handover_k_turn is not None:
                same_winding = abs(s[2] - 2.0 * math.pi * handover_k_turn) < PI_LO
            arrived_ok = (v_handover <= target_v_limit) and same_winding
            worst_arrival_v = max(worst_arrival_v, v_handover)
        else:
            arrived_ok = reached_any
            worst_arrival_v = max(worst_arrival_v, min_v)

        if not arrived_ok:
            basin_misses += 1
        elif hold_ctrl is not None and not traj_wall_bad:
            s_h = s
            h_bad = False
            q_hold = 1.0 / float(Q20_SCALE)
            for _ in range(hold_continuation_steps):
                s_h_q = (
                    math.floor(s_h[0] * Q20_SCALE) * q_hold,
                    math.floor(s_h[1] * Q20_SCALE) * q_hold,
                    math.floor(wrap_angle_pi_b(s_h[2]) * Q20_SCALE) * q_hold,
                    math.floor(s_h[3] * Q20_SCALE) * q_hold,
                )
                u_h = hold_ctrl.eval_point(s_h_q, step_idx=0)
                d_sub_h = [d if rng.random() < 0.5 else -d for _ in range(n_sub)]
                s_h, px_h = _rk4_step_high_order(s_h, u_h, phys, d_sub_h)
                vh = lyapunov_v_point(s_h)
                worst_post_hold_v = max(worst_post_hold_v, vh)
                if px_h > phys.x_max or vh > target_v_limit:
                    h_bad = True
                    break
            if h_bad:
                hold_escapes += 1

    total_escapes = wall_escapes + basin_misses + tube_escapes + hold_escapes
    return {
        "checker_id": CHECKER_ID,
        "n_trajectories": len(specs),
        "radius": radius,
        "delta": phys.delta,
        "sensor_quant_err": sensor_quant_err,
        "horizon_checked": check_horizon,
        "wall_escapes": wall_escapes,
        "basin_misses": basin_misses,
        "tube_escapes": tube_escapes,
        "hold_escapes": hold_escapes,
        "total_escapes": total_escapes,
        "zero_escapes": (total_escapes == 0),
        "worst_peak_abs_x": worst_peak_x,
        "worst_arrival_v": worst_arrival_v,
        "worst_post_hold_v": worst_post_hold_v if hold_continuation_steps > 0 else None,
    }


# ---------------------------------------------------------------------------
# 9. Artifact Verification & CLI
# ---------------------------------------------------------------------------
def load_controller_b(path: Path, *, strict_q411: bool = True) -> Any:
    """Load either a Q4.11 MLP JSON or a TV-LQR JSON into Checker B's native objects."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.loads(fh.read())
    if "gains_K" in data and "s_nom" in data:
        return TVLQRNetB.from_dict(data)
    return Q411NetB.from_dict(data, strict_q411=strict_q411)


def verify_controller_artifact(
    path: Path,
    phys: Optional[CartPoleSpecB] = None,
    *,
    horizon: int = 96,
    test_radius: Optional[float] = None,
    bisect_iters: int = 12,
    n_sub: int = 4,
    n_adv_trajectories: int = 1024,
    hold_continuation_steps: int = 32,
    sensor_quant_err: float = 0.0,
    strict_q411: bool = True,
    max_params: Optional[int] = None,
    allowed_input_modes: Optional[Sequence[str]] = None,
    require_horizon_match: bool = True,
) -> Dict[str, Any]:
    """Run full independent Checker B verification + adversarial trajectory audit on a saved JSON."""
    phys = phys or CartPoleSpecB()
    ctrl = load_controller_b(path, strict_q411=strict_q411)
    _validate_controller_contract(
        ctrl, phys,
        horizon=horizon,
        max_params=max_params,
        allowed_input_modes=allowed_input_modes,
        require_horizon_match=require_horizon_match,
    )
    bis = bisect_r_max_b(
        ctrl, phys, horizon=horizon, bisect_iters=bisect_iters, n_sub=n_sub,
        sensor_quant_err=sensor_quant_err,
        max_params=max_params,
        allowed_input_modes=allowed_input_modes,
        require_horizon_match=require_horizon_match,
    )
    r_eval = test_radius if test_radius is not None else float(bis["r_max_zonotope"])
    tube_at_r = propagate_tube_b(
        ctrl, phys, (0.0, 0.0, math.pi, 0.0), (r_eval, r_eval, r_eval, r_eval), horizon,
        n_sub=n_sub, sensor_quant_err=sensor_quant_err,
        max_params=max_params, allowed_input_modes=allowed_input_modes,
        require_horizon_match=require_horizon_match,
    )
    adv = run_adversarial_trajectories(
        ctrl, phys, radius=r_eval, horizon=horizon,
        n_trajectories=n_adv_trajectories,
        tube_report=tube_at_r if tube_at_r.ok else None,
        hold_continuation_steps=hold_continuation_steps if tube_at_r.ok else 0,
        sensor_quant_err=sensor_quant_err,
        max_params=max_params, allowed_input_modes=allowed_input_modes,
        require_horizon_match=require_horizon_match,
    )
    return {
        "checker_id": CHECKER_ID,
        "status": "computed_sound_float64_not_lean_proved",
        "controller_kind": "tvlqr" if isinstance(ctrl, TVLQRNetB) else f"q411_{ctrl.input_mode}",
        "param_count": ctrl.param_count() if isinstance(ctrl, Q411NetB) else None,
        "net_sha256": ctrl.sha256() if isinstance(ctrl, Q411NetB) else None,
        "physics": asdict(phys),
        "sensor_quant_err": sensor_quant_err,
        "bisection": bis,
        "fixed_radius_check": {
            "radius": r_eval,
            "ok": tube_at_r.ok,
            "steps_taken": tube_at_r.steps_taken,
            "peak_abs_x": tube_at_r.peak_abs_x,
            "final_v_upper": tube_at_r.final_v_upper if math.isfinite(tube_at_r.final_v_upper) else None,
            "min_v_upper": tube_at_r.min_v_upper if math.isfinite(tube_at_r.min_v_upper) else None,
            "hit_track_wall": tube_at_r.hit_track_wall,
            "diverged": tube_at_r.diverged,
        },
        "adversarial_trajectories": adv,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="PhysProof R9 SWING Independent CartPole Checker B (Pure Stdlib)")
    ap.add_argument("--controller", default="", help="Path to Q4.11 MLP or TV-LQR JSON artifact")
    ap.add_argument("--radius", type=float, default=-1.0, help="Fixed radius to check (<0 = use bisected r_max)")
    ap.add_argument("--horizon", type=int, default=96)
    ap.add_argument("--delta", type=float, default=0.005)
    ap.add_argument("--u-max", type=float, default=1.5)
    ap.add_argument("--x-max", type=float, default=2.4)
    ap.add_argument("--n-sub", type=int, default=4)
    ap.add_argument("--bisect-iters", type=int, default=12)
    ap.add_argument("--n-adv", type=int, default=1024)
    ap.add_argument("--sensor-quant-err", type=float, default=0.0)
    ap.add_argument("--max-params", type=int, default=0, help="Optional parameter cap (>0 enforces fail-closed)")
    ap.add_argument("--stage2-strict", action="store_true", help="Enforce Stage-2 Q4.11 rules (<=3000 params, trig5/trig5_time)")
    ap.add_argument("--check-upright-hold", action="store_true", help="Also verify shipped 49-weight upright hold")
    ap.add_argument("--hold-max-cells", type=int, default=4096)
    args = ap.parse_args(argv)

    phys = CartPoleSpecB(u_max=args.u_max, x_max=args.x_max, delta=args.delta)
    out: Dict[str, Any] = {"checker_id": CHECKER_ID, "kernel_authority": KERNEL_AUTHORITY}
    if args.controller:
        t0 = time.monotonic()
        r_fixed = None if args.radius < 0.0 else args.radius
        max_p = 3000 if args.stage2_strict else (args.max_params if args.max_params > 0 else None)
        allowed_m = ("trig5", "trig5_time") if args.stage2_strict else None
        out["controller_audit"] = verify_controller_artifact(
            Path(args.controller), phys,
            horizon=args.horizon,
            test_radius=r_fixed,
            bisect_iters=args.bisect_iters,
            n_sub=args.n_sub,
            n_adv_trajectories=args.n_adv,
            sensor_quant_err=args.sensor_quant_err,
            max_params=max_p,
            allowed_input_modes=allowed_m,
            require_horizon_match=True,
        )
        out["controller_audit"]["elapsed_s"] = round(time.monotonic() - t0, 3)
    if args.check_upright_hold:
        t0 = time.monotonic()
        out["upright_hold_audit"] = verify_upright_hold_b(phys=phys, max_cells=args.hold_max_cells)
        out["upright_hold_audit"]["elapsed_s"] = round(time.monotonic() - t0, 3)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
