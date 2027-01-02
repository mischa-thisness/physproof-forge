#!/usr/bin/env python3
"""PhysProof Round 9 SWING — CartPole 4D Stage-1 Measurement Pipeline (Section 4).

Zero-dependency Python >= 3.10 standard-library core with lazy PyTorch GPU acceleration
for Colab L4/G4 (float32) coarse-grid DP and neural swing-up training.

Covers all Stage-1 measurement items of SWING Section 4:
  1. Exact contract extraction from ``forge/cic0/lean/CartPoleClosedLoop.lean`` and
     ``CartPole4DCert.lean`` plus quantitative model-mismatch audit between the
     idealised upright polynomial ZOH model and the full nonlinear continuous-time
     4D CartPole ODE (true sin/cos, angle-dependent inertia denominator, coupled
     viscous damping, continuous-time bounded disturbance ``|d(t)| <= delta``).
  2. True-nonlinear upright hold verifier (cell/zonotope forward-invariance check on
     the full nonlinear CartPole ODE around upright, independent of small-angle
     polynomial approximations).
  3. Phase (a) ``--phase grid``: coarse 4D value iteration over discrete forces
     (vectorized PyTorch on L4/G4 GPU or stdlib fallback) mapping from which 4D
     states swinging up is feasible at all, including hanging still ``(0,0,pi,0)``.
  4. Phase (b) ``--phase train``: training compact Q4.11-compatible neural controllers
     via table imitation followed by differentiable rollout self-improvement with
     tube-contraction regularization, Q4.11 STE quantization, and atomic fsync
     checkpoint/resume (``--resume``).
  5. Phase (c) ``--phase tube``: sound continuous-time ODE enclosure using BOTH
     interval boxes AND first-order zonotopes (Picard-Lindelof rough enclosure +
     explicit Hermite defect MVT bound + variation-of-constants matrix exponential
     with provable remainder + deepZ ReLU/trig affine relaxation + Girard order
     reduction), measuring per-step growth, contraction steps, and largest feasible
     start-box radius ``r_max`` around hanging still.
  6. Phase (d) ``--phase rival``: fair classical competitor — precomputed nominal
     swing-up trajectory (energy shaping + box-constrained iLQR) tracked by a
     discrete-time TV-LQR feedback controller with logged tuning budget, checked by
     the exact same box and zonotope tube propagator.
  7. Live ``[WATCH|swing|tick|state|end]`` telemetry emitter compatible with the
     Round 9 ``watch_line.py`` validator (strictly no paths, keys, or verdict words).

All numerical outputs are computed measurements, not formal proofs.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Off-kernel authority marker & Q20 / Q4.11 constants
# ---------------------------------------------------------------------------
KERNEL_AUTHORITY: int = 0
Q_SCALE: int = 1 << 20        # 1,048,576 (exact Q20 scale in CartPoleClosedLoop.lean)
Q11_SCALE: int = 1 << 11      # 2,048 (Q4.11 fractional bits)
Q411_STEP: int = 1 << 9       # 512 (Q4.11 LSB in Q20 units = 1/2048)
Q411_MIN_INT: int = -32768 * Q411_STEP
Q411_MAX_INT: int = 32767 * Q411_STEP


def quantize_q411_float(val: float) -> float:
    """Snap a real weight/bias to the exact Q4.11 grid (step 1/2048, range [-16, 16 - 1/2048])."""
    q11 = int(round(val * Q11_SCALE))
    q11 = max(-32768, min(32767, q11))
    return q11 / Q11_SCALE


def float_to_q411_q20(val: float) -> int:
    """Convert float to Q20 integer divisible by Q411_STEP (512)."""
    q11 = int(round(val * Q11_SCALE))
    q11 = max(-32768, min(32767, q11))
    return q11 * Q411_STEP


def is_q411_q20(w: int) -> bool:
    return (w % Q411_STEP == 0) and (Q411_MIN_INT <= w <= Q411_MAX_INT)


def wrap_angle_pi(th: float) -> float:
    """Wrap angle to (-pi, pi]."""
    w = (th + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if w == -math.pi else w


# ---------------------------------------------------------------------------
# 1. Exact Contract from CartPoleClosedLoop.lean & CartPole4DCert.lean
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LeanCartPoleContract:
    """Exact integer and rational constants extracted from CartPoleClosedLoop.lean & CartPole4DCert.lean."""
    # 12 Q20 plant constants (exact match to CartPoleClosedLoop.lean::cartpoleStep & CartPole4DCert.lean::cartpoleSpec)
    h_q20: int = 32768               # 1/32 s = 0.03125 s
    c_th_g_q20: int = 16541926       # g / denom_0
    c_th_u_q20: int = 15345015       # G_u / ((M+m) * denom_0)
    c_th_c_q20: int = 76725          # (m*l) / ((M+m) * denom_0)
    c_th_d_q20: int = 76725          # b_th / ((M+m) * denom_0)
    c_x_u_q20: int = 9532509         # G_u / (M+m)
    c_x_c_q20: int = 47663           # (m*l) / (M+m)
    c_x_th_q20: int = 47663          # (m*l) / (M+m)
    c_x_d_q20: int = 95325           # b_x / (M+m)
    c_sin3_q20: int = 174763         # 1/6
    c_cos2_q20: int = 524288         # 1/2
    u_clamp_q20: int = 4194304       # 4.0 (= 40 N at G_u = 10 N/unit)

    # Lyapunov sublevel & decay constants (CartPoleClosedLoop.lean)
    cartpole_c: int = 107374         # V(s) = s^T P s <= 107374
    cartpole_eps: int = 1073         # terminal invariant level V <= 1073
    cartpole_rn: int = 31            # decay rate = 31/32
    cartpole_m: int = 5              # denominator 2^5 = 32
    c_trap: int = 25166              # CartPole4DCert.lean ball trap level
    lam_min_q20: int = 996147        # CartPole4DCert.lean lambda_min(P_z)

    # Exact symmetric 4x4 Lyapunov matrix P (in Q20 units; V(s) = s^T P s <= cartpole_c)
    p_mat: Tuple[Tuple[int, int, int, int], ...] = (
        (9801984, 4996352, 14606848, 3572480),
        (4996352, 3449344, 10136320, 2495744),
        (14606848, 10136320, 33554432, 7666176),
        (3572480, 2495744, 7666176, 1899008),
    )

    # Exact upper-triangular Cholesky alignment matrix T from CartPole4DCert.lean (s = (T / 2^20) z)
    t_mat: Tuple[Tuple[int, int, int, int], ...] = (
        (342960, -576104, 16298, 59749),
        (0, 1130217, -1649676, -2070031),
        (0, 0, 553344, -374566),
        (0, 0, 0, 4262634),
    )

    # InSafeBox dyadic limits from CartPoleClosedLoop.lean::InSafeBox
    safe_box_num: Tuple[int, int, int, int] = (851, 1817, 211, 2691)
    safe_box_shift: Tuple[int, int, int, int] = (12, 11, 10, 11)

    # certBox Q20 integer bounds from CartPoleClosedLoop.lean::certBox
    cert_box_q20: Tuple[int, int, int, int] = (358590, 1747678, 334374, 1536047)

    # Shipped 4 -> 8 -> 1 Q4.11 controller (CartPoleClosedLoop.lean::layer, B2 = 0)
    layer: Tuple[Tuple[Tuple[int, int, int, int], int, int], ...] = (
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

    def safe_box_limits(self) -> Tuple[float, float, float, float]:
        return tuple(n / (1 << sh) for n, sh in zip(self.safe_box_num, self.safe_box_shift))  # type: ignore[return-value]

    def safe_box_fractions(self) -> Tuple[Fraction, Fraction, Fraction, Fraction]:
        return tuple(Fraction(n, 1 << sh) for n, sh in zip(self.safe_box_num, self.safe_box_shift))  # type: ignore[return-value]

    def cert_box_limits(self) -> Tuple[float, float, float, float]:
        return tuple(v / Q_SCALE for v in self.cert_box_q20)  # type: ignore[return-value]


LEAN_CONTRACT = LeanCartPoleContract()


@dataclass(frozen=True)
class CartPolePhysics:
    """Physical parameters of the full nonlinear 4D CartPole matching CartPoleClosedLoop.lean."""
    M: float = 1.0          # cart mass [kg]
    m: float = 0.1          # pole mass [kg]
    l: float = 0.5          # pole half-length [m] (uniform rod, I_pivot = (4/3) m l^2)
    g: float = 9.8          # gravity [m/s^2]
    G_u: float = 10.0       # motor force per unit control command [N / u]
    b_x: float = 0.1        # cart viscous damping [N / (m/s)]
    b_th: float = 0.05      # pole viscous damping parameter (enters a_th as -(b_th/(M+m))*thd/denom)
    dt: float = 1.0 / 32.0  # ZOH control period [s] (matches CartPoleClosedLoop.lean h = 1/32 s)
    x_max: float = 2.4      # symmetric track half-length [m]
    u_max: float = 1.5      # swing-up motor command limit (1.5 -> +-15 N; Lean upright clamp is 4.0 -> +-40 N)
    delta: float = 0.005    # bounded continuous-time control disturbance |d(t)| <= delta (in u units)

    @property
    def total_mass(self) -> float:
        return self.M + self.m

    @property
    def denom_upright(self) -> float:
        return self.l * (4.0 / 3.0 - self.m / self.total_mass)

    @property
    def denom_min(self) -> float:
        return self.l * (4.0 / 3.0 - self.m / self.total_mass)

    @property
    def denom_max(self) -> float:
        return self.l * (4.0 / 3.0)

    def derived_lean_q20_params(self) -> Dict[str, int]:
        """Re-derive all 12 Q20 constants from (M, m, l, g, G_u, b_x, b_th, dt) to check 0-bit match."""
        tot = self.total_mass
        d0 = self.denom_upright
        raw = {
            "h_q20": self.dt,
            "c_th_g_q20": self.g / d0,
            "c_th_u_q20": self.G_u / (tot * d0),
            "c_th_c_q20": (self.m * self.l) / (tot * d0),
            "c_th_d_q20": self.b_th / (tot * d0),
            "c_x_u_q20": self.G_u / tot,
            "c_x_c_q20": (self.m * self.l) / tot,
            "c_x_th_q20": (self.m * self.l) / tot,
            "c_x_d_q20": self.b_x / tot,
            "c_sin3_q20": 1.0 / 6.0,
            "c_cos2_q20": 0.5,
            "u_clamp_q20": 4.0,
        }
        return {k: int(round(v * Q_SCALE)) for k, v in raw.items()}


def eval_lean_cartpole_net_int(x_q20: Sequence[int], contract: LeanCartPoleContract = LEAN_CONTRACT) -> int:
    """Bit-exact integer forward pass matching CartPoleClosedLoop.lean::cartpoleNet (Euclidean floor division)."""
    x0, x1, x2, x3 = int(x_q20[0]), int(x_q20[1]), int(x_q20[2]), int(x_q20[3])
    acc = 0
    for (w0, w1, w2, w3), bias, w_out in contract.layer:
        dot = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3
        pre = (dot // Q_SCALE) + bias
        act = pre if pre > 0 else 0
        acc += w_out * act
    raw = (acc // Q_SCALE) + contract.b2_q20
    if raw < -contract.u_clamp_q20:
        return -contract.u_clamp_q20
    if raw > contract.u_clamp_q20:
        return contract.u_clamp_q20
    return raw


def eval_lean_cartpole_net_float(
    s: Sequence[float],
    u_max: Optional[float] = None,
    contract: LeanCartPoleContract = LEAN_CONTRACT,
) -> float:
    """Evaluate the shipped Lean Q4.11 upright controller with floor Q20 sensor quantization."""
    th_w = wrap_angle_pi(s[2])
    x_q = (
        math.floor(s[0] * Q_SCALE),
        math.floor(s[1] * Q_SCALE),
        math.floor(th_w * Q_SCALE),
        math.floor(s[3] * Q_SCALE),
    )
    u = eval_lean_cartpole_net_int(x_q, contract) / Q_SCALE
    if u_max is not None:
        u = max(-u_max, min(u_max, u))
    return u


def lean_cartpole_energy(s: Sequence[float], contract: LeanCartPoleContract = LEAN_CONTRACT) -> float:
    """Evaluate CartPoleClosedLoop.lean::cartpoleEnergy (s_w^T P s_w with theta wrapped to (-pi, pi])."""
    sw = (s[0], s[1], wrap_angle_pi(s[2]), s[3])
    P = contract.p_mat
    total = 0.0
    for i in range(4):
        si = sw[i]
        row = P[i]
        total += si * (row[0] * sw[0] + row[1] * sw[1] + row[2] * sw[2] + row[3] * sw[3])
    return total


def lean_cartpole_poly_step(
    s: Sequence[float],
    u: float,
    contract: LeanCartPoleContract = LEAN_CONTRACT,
) -> Tuple[float, float, float, float]:
    """Reference floating-point evaluation of CartPoleClosedLoop.lean::cartpoleStep (polynomial semi-implicit Euler)."""
    u_bnd = contract.u_clamp_q20 / Q_SCALE
    u_c = max(-u_bnd, min(u_bnd, u))
    x, xd, th, thd = float(s[0]), float(s[1]), float(s[2]), float(s[3])
    sin_th = th - (contract.c_sin3_q20 / Q_SCALE) * (th ** 3)
    cos_th = 1.0 - (contract.c_cos2_q20 / Q_SCALE) * (th ** 2)
    cent = sin_th * (thd * thd)
    a_th = (
        (contract.c_th_g_q20 / Q_SCALE) * sin_th
        - (contract.c_th_u_q20 / Q_SCALE) * (cos_th * u_c)
        - (contract.c_th_c_q20 / Q_SCALE) * (cos_th * cent)
        - (contract.c_th_d_q20 / Q_SCALE) * thd
    )
    a_x = (
        (contract.c_x_u_q20 / Q_SCALE) * u_c
        + (contract.c_x_c_q20 / Q_SCALE) * cent
        - (contract.c_x_th_q20 / Q_SCALE) * (cos_th * a_th)
        - (contract.c_x_d_q20 / Q_SCALE) * xd
    )
    h = contract.h_q20 / Q_SCALE
    xd_n = xd + h * a_x
    thd_n = thd + h * a_th
    return (x + h * xd_n, xd_n, th + h * thd_n, thd_n)


def _exact_ellipsoid_reaches(
    p_mat: Sequence[Sequence[int]],
    c: int,
) -> Tuple[float, float, float, float]:
    """Exact max |s_i| on {s^T P s <= c} via exact Fraction Gauss-Jordan inversion of P."""
    n = 4
    rows = [
        [Fraction(p_mat[i][j]) for j in range(n)] + [Fraction(1 if i == j else 0) for j in range(n)]
        for i in range(n)
    ]
    for i in range(n):
        piv = rows[i][i]
        if piv <= 0:
            raise ValueError("Lyapunov matrix P is not positive definite")
        rows[i] = [v / piv for v in rows[i]]
        for j in range(n):
            if j != i and rows[j][i] != 0:
                fac = rows[j][i]
                rows[j] = [a - fac * b for a, b in zip(rows[j], rows[i])]
    return tuple(math.sqrt(float(Fraction(c) * rows[i][n + i])) for i in range(n))  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# 2. Full Nonlinear 4D CartPole Continuous-Time Dynamics & Exact Jacobian
# ---------------------------------------------------------------------------
def true_cartpole_accel(
    s: Sequence[float],
    u_eff: float,
    phys: CartPolePhysics,
    include_cart_damp_in_th: bool = True,
) -> Tuple[float, float]:
    """Exact nonlinear 4D CartPole accelerations (a_x, a_th) with true sin/cos and angle-varying inertia."""
    _, xd, th, thd = s[0], s[1], s[2], s[3]
    tot = phys.total_mass
    st = math.sin(th)
    ct = math.cos(th)
    denom = phys.l * (4.0 / 3.0 - (phys.m / tot) * ct * ct)
    ml = phys.m * phys.l
    if include_cart_damp_in_th:
        temp = (phys.G_u * u_eff + ml * thd * thd * st - phys.b_x * xd) / tot
        a_th = (phys.g * st - ct * temp - (phys.b_th / tot) * thd) / denom
        a_x = temp - (ml / tot) * ct * a_th
    else:
        a_th = (
            phys.g * st
            - (phys.G_u / tot) * ct * u_eff
            - (ml / tot) * ct * st * thd * thd
            - (phys.b_th / tot) * thd
        ) / denom
        a_x = (
            (phys.G_u / tot) * u_eff
            + (ml / tot) * st * thd * thd
            - (ml / tot) * ct * a_th
            - (phys.b_x / tot) * xd
        )
    return a_x, a_th


def true_cartpole_rhs(
    s: Sequence[float],
    u_eff: float,
    phys: CartPolePhysics,
) -> Tuple[float, float, float, float]:
    a_x, a_th = true_cartpole_accel(s, u_eff, phys, include_cart_damp_in_th=True)
    return (s[1], a_x, s[3], a_th)


def true_cartpole_step_rk4(
    s: Sequence[float],
    u: float,
    phys: CartPolePhysics,
    dt: Optional[float] = None,
    d_fn: Optional[Callable[[float, Tuple[float, float, float, float]], float]] = None,
    d_const: float = 0.0,
    n_sub: int = 4,
) -> Tuple[float, float, float, float]:
    """Point RK4 integration of the full nonlinear CartPole ODE (simulation / predictor only)."""
    step_dt = phys.dt if dt is None else dt
    h = step_dt / n_sub
    x, xd, th, thd = float(s[0]), float(s[1]), float(s[2]), float(s[3])
    t = 0.0
    for _ in range(n_sub):
        st0 = (x, xd, th, thd)
        d1 = d_fn(t, st0) if d_fn is not None else d_const
        k1 = true_cartpole_rhs(st0, u + d1, phys)
        st2 = (x + 0.5 * h * k1[0], xd + 0.5 * h * k1[1], th + 0.5 * h * k1[2], thd + 0.5 * h * k1[3])
        d2 = d_fn(t + 0.5 * h, st2) if d_fn is not None else d_const
        k2 = true_cartpole_rhs(st2, u + d2, phys)
        st3 = (x + 0.5 * h * k2[0], xd + 0.5 * h * k2[1], th + 0.5 * h * k2[2], thd + 0.5 * h * k2[3])
        d3 = d_fn(t + 0.5 * h, st3) if d_fn is not None else d_const
        k3 = true_cartpole_rhs(st3, u + d3, phys)
        st4 = (x + h * k3[0], xd + h * k3[1], th + h * k3[2], thd + h * k3[3])
        d4 = d_fn(t + h, st4) if d_fn is not None else d_const
        k4 = true_cartpole_rhs(st4, u + d4, phys)
        x += (h / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        xd += (h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        th += (h / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
        thd += (h / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
        t += h
    return (x, xd, th, thd)


def true_cartpole_step_sie(
    s: Sequence[float],
    u: float,
    phys: CartPolePhysics,
    include_cart_damp_in_th: bool = True,
) -> Tuple[float, float, float, float]:
    """Semi-implicit Euler step on true nonlinear accelerations (for isolating discretization vs trig error)."""
    x, xd, th, thd = float(s[0]), float(s[1]), float(s[2]), float(s[3])
    a_x, a_th = true_cartpole_accel(s, u, phys, include_cart_damp_in_th=include_cart_damp_in_th)
    xd_n = xd + phys.dt * a_x
    thd_n = thd + phys.dt * a_th
    return (x + phys.dt * xd_n, xd_n, th + phys.dt * thd_n, thd_n)


def true_cartpole_jacobian(
    s: Sequence[float],
    u_eff: float,
    phys: CartPolePhysics,
) -> Tuple[List[List[float]], List[float]]:
    """Exact analytical Jacobians (J_s 4x4, B_u 4) of true_cartpole_rhs at (s, u_eff)."""
    _, xd, th, thd = s[0], s[1], s[2], s[3]
    tot = phys.total_mass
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


def analyze_lean_handover_mismatch(
    phys: Optional[CartPolePhysics] = None,
    contract: LeanCartPoleContract = LEAN_CONTRACT,
    n_samples: int = 4000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Quantify exact parameter match and dynamical mismatch between CartPoleClosedLoop.lean and full nonlinear CartPole."""
    phys = phys or CartPolePhysics()
    derived = phys.derived_lean_q20_params()
    lean_map = {
        "h_q20": contract.h_q20,
        "c_th_g_q20": contract.c_th_g_q20,
        "c_th_u_q20": contract.c_th_u_q20,
        "c_th_c_q20": contract.c_th_c_q20,
        "c_th_d_q20": contract.c_th_d_q20,
        "c_x_u_q20": contract.c_x_u_q20,
        "c_x_c_q20": contract.c_x_c_q20,
        "c_x_th_q20": contract.c_x_th_q20,
        "c_x_d_q20": contract.c_x_d_q20,
        "c_sin3_q20": contract.c_sin3_q20,
        "c_cos2_q20": contract.c_cos2_q20,
        "u_clamp_q20": contract.u_clamp_q20,
    }
    param_diffs = {k: derived[k] - lean_map[k] for k in lean_map}
    all_zero_diff = all(v == 0 for v in param_diffs.values())

    reaches = _exact_ellipsoid_reaches(contract.p_mat, contract.cartpole_c)
    safe_box = contract.safe_box_limits()
    cert_box = contract.cert_box_limits()

    # Analytic upper bounds inside V(s) <= CARTPOLE_C
    th_max = reaches[2]
    c_sin3 = contract.c_sin3_q20 / Q_SCALE
    c_cos2 = contract.c_cos2_q20 / Q_SCALE
    analytic_sin_err = (th_max ** 5) / 120.0 + abs(c_sin3 - 1.0 / 6.0) * (th_max ** 3)
    analytic_cos_err = (th_max ** 4) / 24.0 + abs(c_cos2 - 0.5) * (th_max ** 2)
    denom_0 = phys.denom_upright
    denom_th_max = phys.l * (4.0 / 3.0 - (phys.m / phys.total_mass) * (math.cos(th_max) ** 2))
    analytic_denom_rel_err = abs(denom_th_max - denom_0) / denom_0

    # Global incompatibility at hanging down (theta = pi) and horizontal (theta = pi/2)
    pi_sin_lean = math.pi - c_sin3 * (math.pi ** 3)
    pi_cos_lean = 1.0 - c_cos2 * (math.pi ** 2)
    denom_half_pi = phys.l * (4.0 / 3.0)
    half_pi_denom_rel = (denom_half_pi - denom_0) / denom_0

    # Sample inside and on boundary of V(s) <= CARTPOLE_C via Cholesky T
    rng = random.Random(seed)
    T = contract.t_mat
    max_diff_sie_nc = [0.0] * 4
    max_diff_sie_c = [0.0] * 4
    max_diff_rk4_c = [0.0] * 4
    max_u_abs = 0.0
    max_ratio_lean = 0.0
    max_ratio_true_sie = 0.0
    max_ratio_true_rk4 = 0.0
    used = 0
    for _ in range(n_samples):
        gvec = [rng.gauss(0.0, 1.0) for _ in range(4)]
        gnorm = math.sqrt(sum(v * v for v in gvec))
        if gnorm < 1e-12:
            continue
        rad = (rng.random() ** 0.25) * math.sqrt(contract.cartpole_c / Q_SCALE)
        z = [v / gnorm * rad for v in gvec]
        s = [sum((T[i][j] / Q_SCALE) * z[j] for j in range(4)) for i in range(4)]
        vs = lean_cartpole_energy(s, contract)
        if vs <= 1e-9:
            continue
        if vs > contract.cartpole_c or rng.random() < 0.5:
            scale = math.sqrt((contract.cartpole_c * (1.0 - 1e-9)) / vs)
            s = [v * scale for v in s]
            vs = lean_cartpole_energy(s, contract)
        used += 1
        u = eval_lean_cartpole_net_float(s, u_max=None, contract=contract)
        max_u_abs = max(max_u_abs, abs(u))
        s_lean = lean_cartpole_poly_step(s, u, contract)
        s_sie_nc = true_cartpole_step_sie(s, u, phys, include_cart_damp_in_th=False)
        s_sie_c = true_cartpole_step_sie(s, u, phys, include_cart_damp_in_th=True)
        s_rk4_c = true_cartpole_step_rk4(s, u, phys, n_sub=4)
        for k in range(4):
            max_diff_sie_nc[k] = max(max_diff_sie_nc[k], abs(s_lean[k] - s_sie_nc[k]))
            max_diff_sie_c[k] = max(max_diff_sie_c[k], abs(s_lean[k] - s_sie_c[k]))
            max_diff_rk4_c[k] = max(max_diff_rk4_c[k], abs(s_lean[k] - s_rk4_c[k]))
        if vs > contract.cartpole_eps:
            max_ratio_lean = max(max_ratio_lean, lean_cartpole_energy(s_lean, contract) / vs)
            max_ratio_true_sie = max(max_ratio_true_sie, lean_cartpole_energy(s_sie_c, contract) / vs)
            max_ratio_true_rk4 = max(max_ratio_true_rk4, lean_cartpole_energy(s_rk4_c, contract) / vs)

    return {
        "status": "computed_not_proved",
        "constant_match_exact": all_zero_diff,
        "q20_param_diffs": param_diffs,
        "basin_c": contract.cartpole_c,
        "basin_eps": contract.cartpole_eps,
        "basin_rho": contract.cartpole_rn / (1 << contract.cartpole_m),
        "ellipsoid_reach": {
            "x": reaches[0],
            "xd": reaches[1],
            "th": reaches[2],
            "thd": reaches[3],
        },
        "safe_box": {
            "x": safe_box[0],
            "xd": safe_box[1],
            "th": safe_box[2],
            "thd": safe_box[3],
        },
        "cert_box": {
            "x": cert_box[0],
            "xd": cert_box[1],
            "th": cert_box[2],
            "thd": cert_box[3],
        },
        "global_incompatibility": {
            "theta_pi_lean_sin": pi_sin_lean,
            "theta_pi_true_sin": 0.0,
            "theta_pi_lean_cos": pi_cos_lean,
            "theta_pi_true_cos": -1.0,
            "theta_half_pi_denom_rel_err": half_pi_denom_rel,
            "swingup_can_use_lean_poly_model": False,
        },
        "upright_basin_mismatch": {
            "samples_evaluated": used,
            "analytic_max_sin_err": analytic_sin_err,
            "analytic_max_cos_err": analytic_cos_err,
            "analytic_max_denom_rel_err": analytic_denom_rel_err,
            "max_1step_diff_lean_vs_true_sie_uncoupled": max_diff_sie_nc,
            "max_1step_diff_lean_vs_true_sie_coupled": max_diff_sie_c,
            "max_1step_diff_lean_vs_true_ode_rk4": max_diff_rk4_c,
            "max_abs_u_shipped_net_in_basin": max_u_abs,
            "sampled_max_v_ratio_lean_poly": max_ratio_lean,
            "sampled_max_v_ratio_true_sie_coupled": max_ratio_true_sie,
            "sampled_max_v_ratio_true_ode_rk4": max_ratio_true_rk4,
            "formal_handover_directly_valid": False,
            "structural_discrepancies": [
                "cubic_sin_approximation_vs_true_sin",
                "quadratic_cos_approximation_vs_true_cos",
                "constant_upright_inertia_denominator_vs_angle_varying_denom",
                "uncoupled_cart_damping_and_semi_implicit_euler_vs_coupled_continuous_ode",
            ],
            "recommendation": (
                "Cannot compose CartPoleClosedLoop.lean literally with true nonlinear ODE without "
                "either extending the Lean theorem with a plant-mismatch disturbance envelope or "
                "running an explicit nonlinear hold check on the true ODE around upright."
            ),
        },
    }


# ---------------------------------------------------------------------------
# 3. Outward-Rounded IEEE-754 Float64 Interval Arithmetic (Pure Stdlib)
# ---------------------------------------------------------------------------
def _down(x: float) -> float:
    """2-ULP downward outward rounding guard in IEEE-754 float64."""
    if not math.isfinite(x):
        return -math.inf
    return math.nextafter(math.nextafter(x, -math.inf), -math.inf)


def _up(x: float) -> float:
    """2-ULP upward outward rounding guard in IEEE-754 float64."""
    if not math.isfinite(x):
        return math.inf
    return math.nextafter(math.nextafter(x, math.inf), math.inf)


@dataclass(frozen=True)
class Iv:
    """Closed real interval [lo, hi] with outward-rounded float64 operations."""
    lo: float
    hi: float

    def mid(self) -> float:
        return 0.5 * (self.lo + self.hi)

    def rad(self) -> float:
        m = self.mid()
        return _up(max(m - self.lo, self.hi - m))

    def abs_max(self) -> float:
        return max(abs(self.lo), abs(self.hi))

    def contains(self, x: float) -> bool:
        return self.lo <= x <= self.hi

    def subset_of(self, other: "Iv") -> bool:
        return other.lo <= self.lo and self.hi <= other.hi


def iv_pt(x: float) -> Iv:
    return Iv(x, x)


def iv_hull(a: Iv, b: Iv) -> Iv:
    return Iv(min(a.lo, b.lo), max(a.hi, b.hi))


def iv_add(a: Iv, b: Iv) -> Iv:
    return Iv(_down(a.lo + b.lo), _up(a.hi + b.hi))


def iv_sub(a: Iv, b: Iv) -> Iv:
    return Iv(_down(a.lo - b.hi), _up(a.hi - b.lo))


def iv_neg(a: Iv) -> Iv:
    return Iv(-a.hi, -a.lo)


def iv_scale(k: float, a: Iv) -> Iv:
    if k >= 0.0:
        return Iv(_down(k * a.lo), _up(k * a.hi))
    return Iv(_down(k * a.hi), _up(k * a.lo))


def iv_mul(a: Iv, b: Iv) -> Iv:
    p1 = a.lo * b.lo
    p2 = a.lo * b.hi
    p3 = a.hi * b.lo
    p4 = a.hi * b.hi
    return Iv(_down(min(p1, p2, p3, p4)), _up(max(p1, p2, p3, p4)))


def iv_sq(a: Iv) -> Iv:
    if a.lo <= 0.0 <= a.hi:
        return Iv(0.0, _up(max(a.lo * a.lo, a.hi * a.hi)))
    p1 = a.lo * a.lo
    p2 = a.hi * a.hi
    return Iv(_down(min(p1, p2)), _up(max(p1, p2)))


def iv_div(a: Iv, b: Iv) -> Iv:
    if b.lo <= 0.0 <= b.hi:
        raise ZeroDivisionError(f"Interval division straddles zero: [{b.lo}, {b.hi}]")
    inv_b = Iv(_down(1.0 / b.hi), _up(1.0 / b.lo))
    return iv_mul(a, inv_b)


def iv_sin(a: Iv) -> Iv:
    """Sound outward-rounded enclosure of sin([lo, hi]) for arbitrary angle intervals."""
    if not (math.isfinite(a.lo) and math.isfinite(a.hi)) or (a.hi - a.lo) >= 2.0 * math.pi:
        return Iv(-1.0, 1.0)
    s_lo = math.sin(a.lo)
    s_hi = math.sin(a.hi)
    lo = _down(min(s_lo, s_hi))
    hi = _up(max(s_lo, s_hi))
    two_pi = 2.0 * math.pi
    half_pi = 0.5 * math.pi
    # Check if pi/2 + 2*pi*k lies in [a.lo, a.hi] (maximum +1)
    k_max = math.ceil((a.lo - half_pi) / two_pi)
    if half_pi + k_max * two_pi <= a.hi + 1e-12:
        hi = 1.0
    # Check if -pi/2 + 2*pi*k lies in [a.lo, a.hi] (minimum -1)
    k_min = math.ceil((a.lo + half_pi) / two_pi)
    if -half_pi + k_min * two_pi <= a.hi + 1e-12:
        lo = -1.0
    return Iv(max(-1.0, lo), min(1.0, hi))


def iv_cos(a: Iv) -> Iv:
    """Sound outward-rounded enclosure of cos([lo, hi]) = sin([lo + pi/2, hi + pi/2])."""
    half_pi = 0.5 * math.pi
    return iv_sin(Iv(_down(a.lo + half_pi), _up(a.hi + half_pi)))


def iv_cartpole_rhs(
    box: Sequence[Iv],
    u_eff: Iv,
    phys: CartPolePhysics,
) -> Tuple[Iv, Iv, Iv, Iv]:
    """Outward-rounded interval enclosure of true_cartpole_rhs over (s in box, u_eff)."""
    _, xd, th, thd = box[0], box[1], box[2], box[3]
    tot = phys.total_mass
    st = iv_sin(th)
    ct = iv_cos(th)
    ct2 = iv_sq(ct)
    mu = phys.m / tot
    denom = iv_scale(phys.l, iv_sub(iv_pt(4.0 / 3.0), iv_scale(mu, ct2)))
    # Clamp denominator safely inside exact physical range [denom_min, denom_max]
    denom = Iv(max(_down(phys.denom_min), denom.lo), min(_up(phys.denom_max), denom.hi))
    ml = phys.m * phys.l
    thd2 = iv_sq(thd)
    num_temp = iv_sub(iv_add(iv_scale(phys.G_u, u_eff), iv_scale(ml, iv_mul(thd2, st))), iv_scale(phys.b_x, xd))
    temp = iv_scale(1.0 / tot, num_temp)
    n_th = iv_sub(iv_sub(iv_scale(phys.g, st), iv_mul(ct, temp)), iv_scale(phys.b_th / tot, thd))
    a_th = iv_div(n_th, denom)
    a_x = iv_sub(temp, iv_scale(ml / tot, iv_mul(ct, a_th)))
    return (xd, a_x, thd, a_th)


def iv_cartpole_jacobian(
    box: Sequence[Iv],
    u_eff: Iv,
    phys: CartPolePhysics,
) -> Tuple[List[List[Iv]], List[Iv]]:
    """Outward-rounded interval enclosure of the exact analytical Jacobian (J_s 4x4, B_u 4)."""
    _, xd, th, thd = box[0], box[1], box[2], box[3]
    tot = phys.total_mass
    st = iv_sin(th)
    ct = iv_cos(th)
    ct2 = iv_sq(ct)
    ml = phys.m * phys.l
    ml_tot = ml / tot
    mu = phys.m / tot

    denom = iv_scale(phys.l, iv_sub(iv_pt(4.0 / 3.0), iv_scale(mu, ct2)))
    denom = Iv(max(_down(phys.denom_min), denom.lo), min(_up(phys.denom_max), denom.hi))
    d_denom_dth = iv_scale(2.0 * ml_tot, iv_mul(st, ct))

    thd2 = iv_sq(thd)
    temp = iv_scale(
        1.0 / tot,
        iv_sub(iv_add(iv_scale(phys.G_u, u_eff), iv_scale(ml, iv_mul(thd2, st))), iv_scale(phys.b_x, xd)),
    )
    dtemp_dxd = iv_pt(-phys.b_x / tot)
    dtemp_dth = iv_scale(ml_tot, iv_mul(thd2, ct))
    dtemp_dthd = iv_scale(2.0 * ml_tot, iv_mul(thd, st))
    dtemp_du = iv_pt(phys.G_u / tot)

    n_th = iv_sub(iv_sub(iv_scale(phys.g, st), iv_mul(ct, temp)), iv_scale(phys.b_th / tot, thd))
    a_th = iv_div(n_th, denom)
    dn_dxd = iv_neg(iv_mul(ct, dtemp_dxd))
    dn_dth = iv_sub(iv_add(iv_scale(phys.g, ct), iv_mul(st, temp)), iv_mul(ct, dtemp_dth))
    dn_dthd = iv_sub(iv_neg(iv_mul(ct, dtemp_dthd)), iv_pt(phys.b_th / tot))
    dn_du = iv_neg(iv_mul(ct, dtemp_du))

    dath_dxd = iv_div(dn_dxd, denom)
    dath_dth = iv_div(iv_sub(dn_dth, iv_mul(a_th, d_denom_dth)), denom)
    dath_dthd = iv_div(dn_dthd, denom)
    dath_du = iv_div(dn_du, denom)

    dax_dxd = iv_sub(dtemp_dxd, iv_scale(ml_tot, iv_mul(ct, dath_dxd)))
    dax_dth = iv_sub(dtemp_dth, iv_scale(ml_tot, iv_add(iv_neg(iv_mul(st, a_th)), iv_mul(ct, dath_dth))))
    dax_dthd = iv_sub(dtemp_dthd, iv_scale(ml_tot, iv_mul(ct, dath_dthd)))
    dax_du = iv_sub(dtemp_du, iv_scale(ml_tot, iv_mul(ct, dath_du)))

    z0 = iv_pt(0.0)
    z1 = iv_pt(1.0)
    J_iv = [
        [z0, z1, z0, z0],
        [z0, dax_dxd, dax_dth, dax_dthd],
        [z0, z0, z0, z1],
        [z0, dath_dxd, dath_dth, dath_dthd],
    ]
    B_iv = [z0, dax_du, z0, dath_du]
    return J_iv, B_iv


# ---------------------------------------------------------------------------
# 4. First-Order Zonotope & Rigorous Continuous-Time Tube Propagator
# ---------------------------------------------------------------------------
@dataclass
class Zonotope4:
    """4D Zonotope {c + sum_j g_j xi_j : xi_j in [-1, 1]}.

    ``gens`` is a list of 4-tuples, one per noise symbol xi_j.
    """
    center: Tuple[float, float, float, float]
    gens: List[Tuple[float, float, float, float]]

    @staticmethod
    def from_box(box: Sequence[Iv]) -> "Zonotope4":
        c = tuple(b.mid() for b in box)
        r = tuple(b.rad() for b in box)
        gens: List[Tuple[float, float, float, float]] = []
        for i in range(4):
            if r[i] > 0.0:
                g = [0.0, 0.0, 0.0, 0.0]
                g[i] = r[i]
                gens.append((g[0], g[1], g[2], g[3]))
        return Zonotope4((c[0], c[1], c[2], c[3]), gens)

    @staticmethod
    def from_center_radii(center: Sequence[float], radii: Sequence[float]) -> "Zonotope4":
        gens: List[Tuple[float, float, float, float]] = []
        for i in range(4):
            ri = abs(float(radii[i]))
            if ri > 0.0:
                g = [0.0, 0.0, 0.0, 0.0]
                g[i] = ri
                gens.append((g[0], g[1], g[2], g[3]))
        return Zonotope4((float(center[0]), float(center[1]), float(center[2]), float(center[3])), gens)

    def radii(self) -> Tuple[float, float, float, float]:
        r = [0.0, 0.0, 0.0, 0.0]
        for g in self.gens:
            for i in range(4):
                r[i] = _up(r[i] + abs(g[i]))
        return (r[0], r[1], r[2], r[3])

    def interval_hull(self) -> Tuple[Iv, Iv, Iv, Iv]:
        r = self.radii()
        return tuple(Iv(_down(self.center[i] - r[i]), _up(self.center[i] + r[i])) for i in range(4))  # type: ignore[return-value]

    def max_radius(self) -> float:
        return max(self.radii())

    def reduce_order(self, max_gens: int = 32) -> "Zonotope4":
        """Girard's sound zonotope order reduction: keeps largest generators, absorbs rest into 4D box."""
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
                rem[i] = _up(rem[i] + abs(g[i]))
        for i in range(4):
            if rem[i] > 0.0:
                gv = [0.0, 0.0, 0.0, 0.0]
                gv[i] = rem[i]
                kept.append((gv[0], gv[1], gv[2], gv[3]))
        return Zonotope4(self.center, kept)

    def lyapunov_upper_bound(
        self,
        p_mat: Sequence[Sequence[int]] = LEAN_CONTRACT.p_mat,
    ) -> float:
        """Sound upper bound on max_{s in Z} s_w^T P s_w (theta shifted by nearest 2*pi multiple of center)."""
        k_turn = round(self.center[2] / (2.0 * math.pi))
        c = (self.center[0], self.center[1], self.center[2] - 2.0 * math.pi * k_turn, self.center[3])
        # Compute c^T P c + 2 sum_j |c^T P g_j| + sum_{j,l} |g_j^T P g_l| with outward rounding
        pc = [sum(float(p_mat[i][k]) * c[k] for k in range(4)) for i in range(4)]
        c_pc = _up(sum(c[i] * pc[i] for i in range(4)))
        pg = [[sum(float(p_mat[i][k]) * g[k] for k in range(4)) for i in range(4)] for g in self.gens]
        lin = 0.0
        for j, g in enumerate(self.gens):
            dot_c = sum(g[i] * pc[i] for i in range(4))
            lin = _up(lin + 2.0 * _up(abs(dot_c)))
        quad = 0.0
        ng = len(self.gens)
        for j in range(ng):
            gj = self.gens[j]
            for l in range(ng):
                dot_jl = sum(gj[i] * pg[l][i] for i in range(4))
                quad = _up(quad + _up(abs(dot_jl)))
        zono_ub = _up(c_pc + _up(lin + quad))

        # Convex quadratic max on axis-aligned interval hull occurs at one of the 16 corners
        hull = self.interval_hull()
        h_shifted = (hull[0], hull[1], Iv(_down(hull[2].lo - 2.0 * math.pi * k_turn), _up(hull[2].hi - 2.0 * math.pi * k_turn)), hull[3])
        box_ub = 0.0
        for b0 in (h_shifted[0].lo, h_shifted[0].hi):
            for b1 in (h_shifted[1].lo, h_shifted[1].hi):
                for b2 in (h_shifted[2].lo, h_shifted[2].hi):
                    for b3 in (h_shifted[3].lo, h_shifted[3].hi):
                        v = (b0, b1, b2, b3)
                        val = sum(v[i] * sum(float(p_mat[i][k]) * v[k] for k in range(4)) for i in range(4))
                        box_ub = max(box_ub, _up(val))
        return min(zono_ub, box_ub)


@dataclass
class AffScalar:
    """Scalar affine form c + sum_j g_j xi_j + err * xi_fresh aligned to a Zonotope4's generators."""
    c: float
    g: List[float]
    err: float

    def bounds(self) -> Iv:
        r = self.err
        for gj in self.g:
            r = _up(r + abs(gj))
        return Iv(_down(self.c - r), _up(self.c + r))


def aff_relu(a: AffScalar) -> AffScalar:
    """Exact deepZ / triangle zonotope relaxation of ReLU (100% sound)."""
    b = a.bounds()
    if b.lo >= 0.0:
        return a
    if b.hi <= 0.0:
        return AffScalar(0.0, [0.0] * len(a.g), 0.0)
    denom = b.hi - b.lo
    lam = b.hi / denom
    # Chord is lam * x + mu where mu = -lam * b.lo / 2; max deviation on [b.lo, b.hi] is <= mu
    mu = -0.5 * lam * b.lo
    # Check exact worst-case deviation at endpoints and 0 to guard float rounding
    dev_lo = abs(0.0 - (lam * b.lo + mu))
    dev_0 = abs(0.0 - mu)
    dev_hi = abs(b.hi - (lam * b.hi + mu))
    e_tri = _up(max(dev_lo, dev_0, dev_hi))
    new_g = [lam * gj for gj in a.g]
    # Add small rounding guard for generator multiplication
    g_round = _up(sum(abs(lam * gj) * 1e-14 for gj in a.g))
    return AffScalar(lam * a.c + mu, new_g, _up(lam * a.err + e_tri + g_round))


def aff_clamp(a: AffScalar, u_max: float) -> AffScalar:
    """Exact sound linear relaxation of clamp(a, -u_max, u_max) whose interval never exceeds [-u_max, u_max]."""
    b = a.bounds()
    if b.lo >= -u_max and b.hi <= u_max:
        return a
    if b.hi <= -u_max:
        return AffScalar(-u_max, [0.0] * len(a.g), 0.0)
    if b.lo >= u_max:
        return AffScalar(u_max, [0.0] * len(a.g), 0.0)

    def _clamp_pt(x: float) -> float:
        return -u_max if x < -u_max else (u_max if x > u_max else x)

    # Optimal chord through (b.lo, clamp(b.lo)) and (b.hi, clamp(b.hi))
    y_lo = _clamp_pt(b.lo)
    y_hi = _clamp_pt(b.hi)
    lam = (y_hi - y_lo) / (b.hi - b.lo)
    # Center the chord vertically over the critical points {b.lo, -u_max, u_max, b.hi} in [b.lo, b.hi]
    crit = [b.lo, b.hi]
    if b.lo < -u_max < b.hi:
        crit.append(-u_max)
    if b.lo < u_max < b.hi:
        crit.append(u_max)
    res_vals = [_clamp_pt(x) - lam * x for x in crit]
    d_min = min(res_vals)
    d_max = max(res_vals)
    offset = 0.5 * (d_min + d_max)
    e_chord = _up(0.5 * (d_max - d_min) + 1e-13 * (u_max + 1.0))

    new_c = lam * a.c + offset
    new_g = [lam * gj for gj in a.g]
    g_round = _up(sum(abs(gj) * 1e-14 for gj in new_g))
    new_err = _up(lam * a.err + e_chord + g_round)
    cand = AffScalar(new_c, new_g, new_err)

    # If the chord relaxation is wider than the trivial sound box [-u_max, u_max], fall back to [-u_max, u_max]
    cb = cand.bounds()
    if cb.lo < -u_max - 1e-9 or cb.hi > u_max + 1e-9:
        if cb.rad() >= u_max:
            return AffScalar(0.0, [0.0] * len(a.g), u_max)
    return cand


def aff_trig_sin_cos(th_aff: AffScalar) -> Tuple[AffScalar, AffScalar]:
    """Sound first-order Taylor linearization of sin(th) and cos(th) with exact Lagrange remainder."""
    b = th_aff.bounds()
    r = _up(max(abs(th_aff.c - b.lo), abs(b.hi - th_aff.c)))
    sc = math.sin(th_aff.c)
    cc = math.cos(th_aff.c)
    sin_iv = iv_sin(b)
    cos_iv = iv_cos(b)
    # |sin(th) - (sin(c) + cos(c)(th - c))| <= 0.5 * max|sin| * r^2
    rem_sin = _up(0.5 * sin_iv.abs_max() * _up(r * r) + 1e-14)
    # |cos(th) - (cos(c) - sin(c)(th - c))| <= 0.5 * max|cos| * r^2
    rem_cos = _up(0.5 * cos_iv.abs_max() * _up(r * r) + 1e-14)
    sin_aff = AffScalar(sc, [cc * gj for gj in th_aff.g], _up(abs(cc) * th_aff.err + rem_sin))
    cos_aff = AffScalar(cc, [-sc * gj for gj in th_aff.g], _up(abs(sc) * th_aff.err + rem_cos))
    return sin_aff, cos_aff


def _mat4_mul(A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]) -> List[List[float]]:
    return [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def _mat4_vec(A: Sequence[Sequence[float]], v: Sequence[float]) -> List[float]:
    return [sum(A[i][k] * v[k] for k in range(4)) for i in range(4)]


def _mat4_inf_norm(A: Sequence[Sequence[float]]) -> float:
    return max(sum(abs(A[i][j]) for j in range(4)) for i in range(4))


def _matrix_exp_and_psi_with_bounds(
    J: Sequence[Sequence[float]],
    tau: float,
    order: int = 8,
) -> Tuple[List[List[float]], List[List[float]], List[List[float]], float, float]:
    """Compute M = exp(tau*J), Psi = int_0^tau exp(s*J) ds, componentwise upper bound M_bar >= |exp(s*J)|,
    and provable infinity-norm truncation remainders (rem_M, rem_Psi).
    """
    A = [[tau * J[i][j] for j in range(4)] for i in range(4)]
    A_abs = [[abs(A[i][j]) for j in range(4)] for i in range(4)]
    alpha = _mat4_inf_norm(A)
    # Ensure alpha < order + 2 so geometric tail bound converges strictly
    k_ord = max(order, int(math.ceil(alpha)) + 4)

    I4 = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    M = [row[:] for row in I4]
    Psi = [[tau if i == j else 0.0 for j in range(4)] for i in range(4)]
    M_bar = [row[:] for row in I4]

    pow_A = [row[:] for row in I4]
    pow_abs = [row[:] for row in I4]
    fact = 1.0
    for k in range(1, k_ord + 1):
        pow_A = _mat4_mul(pow_A, A)
        pow_abs = _mat4_mul(pow_abs, A_abs)
        fact *= k
        inv_f = 1.0 / fact
        inv_f1 = tau / (fact * (k + 1))
        for i in range(4):
            for j in range(4):
                M[i][j] += pow_A[i][j] * inv_f
                Psi[i][j] += pow_A[i][j] * inv_f1
                M_bar[i][j] = _up(M_bar[i][j] + _up(pow_abs[i][j] * inv_f))

    # Exact geometric series tail upper bounds in infinity norm
    tail_fact = fact * (k_ord + 1)
    denom_m = 1.0 - alpha / (k_ord + 2.0)
    rem_M = _up((alpha ** (k_ord + 1)) / (tail_fact * denom_m) + 1e-13)
    denom_p = 1.0 - alpha / (k_ord + 3.0)
    rem_Psi = _up(tau * (alpha ** (k_ord + 1)) / (tail_fact * (k_ord + 2.0) * denom_p) + 1e-13 * tau)
    for i in range(4):
        for j in range(4):
            M_bar[i][j] = _up(M_bar[i][j] + rem_M)
    return M, Psi, M_bar, rem_M, rem_Psi


def _hermite_ref_and_defect(
    c0: Tuple[float, float, float, float],
    u_c: float,
    tau: float,
    phys: CartPolePhysics,
    n_defect_sub: int = 4,
) -> Tuple[
    Tuple[float, float, float, float],
    Tuple[float, float, float, float],
    Tuple[Iv, Iv, Iv, Iv],
    Tuple[Iv, Iv, Iv, Iv],
]:
    """Build explicit cubic Hermite reference curve p(t) on [0, tau] and rigorously bound
    P([0, tau]) and defect R([0, tau]) ni p'(t) - f(p(t), u_c) using mean-value form.

    Returns ``(c1, p_mid_global, p_hull, r_hull)``.
    RK4 is ONLY used to pick the endpoint c1 of the polynomial p(t); soundness does NOT depend
    on RK4 accuracy because the defect r(t) = p'(t) - f(p(t), u_c) is enclosed rigorously.
    """
    f0 = true_cartpole_rhs(c0, u_c, phys)
    c1 = true_cartpole_step_rk4(c0, u_c, phys, dt=tau, n_sub=2)
    f1 = true_cartpole_rhs(c1, u_c, phys)

    # Cubic polynomial in normalized s = t / tau in [0, 1]:
    # p_i(s) = a0 + a1*s + a2*s^2 + a3*s^3
    # p_i'(t) = (a1 + 2*a2*s + 3*a3*s^2) / tau
    # p_i''(t) = (2*a2 + 6*a3*s) / tau^2
    coeffs = []
    for i in range(4):
        a0 = c0[i]
        a1 = tau * f0[i]
        dc = c1[i] - c0[i]
        a2 = 3.0 * dc - tau * (2.0 * f0[i] + f1[i])
        a3 = -2.0 * dc + tau * (f0[i] + f1[i])
        coeffs.append((a0, a1, a2, a3))
    p_mid_global = tuple(
        a0 + 0.5 * (a1 + 0.5 * (a2 + 0.5 * a3)) for a0, a1, a2, a3 in coeffs
    )

    def eval_p_iv(s_iv: Iv) -> Tuple[Iv, Iv, Iv, Iv]:
        s2 = iv_sq(s_iv)
        s3 = iv_mul(s2, s_iv)
        out = []
        for a0, a1, a2, a3 in coeffs:
            val = iv_add(
                iv_add(iv_pt(a0), iv_scale(a1, s_iv)),
                iv_add(iv_scale(a2, s2), iv_scale(a3, s3)),
            )
            out.append(val)
        return (out[0], out[1], out[2], out[3])

    def eval_dp_iv(s_iv: Iv) -> Tuple[Iv, Iv, Iv, Iv]:
        s2 = iv_sq(s_iv)
        inv_tau = 1.0 / tau
        out = []
        for _, a1, a2, a3 in coeffs:
            val = iv_scale(inv_tau, iv_add(iv_add(iv_pt(a1), iv_scale(2.0 * a2, s_iv)), iv_scale(3.0 * a3, s2)))
            out.append(val)
        return (out[0], out[1], out[2], out[3])

    def eval_ddp_iv(s_iv: Iv) -> Tuple[Iv, Iv, Iv, Iv]:
        inv_t2 = 1.0 / (tau * tau)
        out = []
        for _, _, a2, a3 in coeffs:
            val = iv_scale(inv_t2, iv_add(iv_pt(2.0 * a2), iv_scale(6.0 * a3, s_iv)))
            out.append(val)
        return (out[0], out[1], out[2], out[3])

    p_hull: Optional[List[Iv]] = None
    r_hull: Optional[List[Iv]] = None
    u_pt = iv_pt(u_c)
    ds = 1.0 / n_defect_sub
    half_dt = 0.5 * tau * ds

    for j in range(n_defect_sub):
        s_lo = j * ds
        s_hi = (j + 1) * ds
        s_mid = 0.5 * (s_lo + s_hi)
        s_iv = Iv(s_lo, s_hi)

        p_sub = eval_p_iv(s_iv)
        dp_sub = eval_dp_iv(s_iv)
        ddp_sub = eval_ddp_iv(s_iv)

        # Midpoint defect r(t_mid) = p'(t_mid) - f(p(t_mid), u_c)
        p_mid = tuple(a0 + s_mid * (a1 + s_mid * (a2 + s_mid * a3)) for a0, a1, a2, a3 in coeffs)
        dp_mid = tuple((a1 + s_mid * (2.0 * a2 + s_mid * 3.0 * a3)) / tau for _, a1, a2, a3 in coeffs)
        f_mid = true_cartpole_rhs(p_mid, u_c, phys)
        r_mid = [Iv(_down(dp_mid[i] - f_mid[i]), _up(dp_mid[i] - f_mid[i])) for i in range(4)]

        # Derivative of defect: r'(t) = p''(t) - J_f(p(t), u_c) * p'(t)
        J_sub, _ = iv_cartpole_jacobian(p_sub, u_pt, phys)
        r_sub: List[Iv] = []
        dt_iv = Iv(-half_dt, half_dt)
        for i in range(4):
            j_dp = iv_pt(0.0)
            for k in range(4):
                j_dp = iv_add(j_dp, iv_mul(J_sub[i][k], dp_sub[k]))
            dr_i = iv_sub(ddp_sub[i], j_dp)
            r_sub.append(iv_add(r_mid[i], iv_mul(dt_iv, dr_i)))

        if p_hull is None:
            p_hull = list(p_sub)
            r_hull = list(r_sub)
        else:
            assert r_hull is not None
            for i in range(4):
                p_hull[i] = iv_hull(p_hull[i], p_sub[i])
                r_hull[i] = iv_hull(r_hull[i], r_sub[i])

    assert p_hull is not None and r_hull is not None
    return (
        c1,
        (p_mid_global[0], p_mid_global[1], p_mid_global[2], p_mid_global[3]),
        (p_hull[0], p_hull[1], p_hull[2], p_hull[3]),
        (r_hull[0], r_hull[1], r_hull[2], r_hull[3]),
    )


def _picard_validate_error_box(
    e0_box: Sequence[Iv],
    p_hull: Sequence[Iv],
    r_hull: Sequence[Iv],
    u_c: float,
    u_dev: Iv,
    d_iv: Iv,
    tau: float,
    phys: CartPolePhysics,
) -> Optional[Tuple[Tuple[Iv, Iv, Iv, Iv], Tuple[Iv, Iv, Iv, Iv], List[List[Iv]], List[Iv]]]:
    """Picard-Lindelof validation of error box E_tilde containing e(t) = s(t) - p(t) for ALL t in [0, tau].

    Returns (E_tilde, B_tilde, J_tilde, B_u_tilde) if validated, else None (tube diverged/overflowed).
    """
    u_eff = iv_add(iv_add(iv_pt(u_c), u_dev), d_iv)
    u_tot_dev = iv_add(u_dev, d_iv)
    # Initial guess containing 0 and e0_box
    E = [iv_hull(iv_pt(0.0), e0_box[i]) for i in range(4)]
    # Inflate slightly using initial Jacobian estimate
    B0 = [iv_add(p_hull[i], E[i]) for i in range(4)]
    J0, Bu0 = iv_cartpole_jacobian(B0, u_eff, phys)
    tau_iv = Iv(0.0, tau)
    for i in range(4):
        rhs_i = iv_sub(iv_mul(Bu0[i], u_tot_dev), r_hull[i])
        for k in range(4):
            rhs_i = iv_add(rhs_i, iv_mul(J0[i][k], E[k]))
        prop = iv_add(e0_box[i], iv_mul(tau_iv, rhs_i))
        cand = iv_hull(iv_pt(0.0), iv_hull(E[i], prop))
        rad = cand.rad()
        E[i] = Iv(_down(cand.lo - 0.15 * rad - 1e-7), _up(cand.hi + 0.15 * rad + 1e-7))

    for _ in range(16):
        if any(e.abs_max() > 1e4 or not math.isfinite(e.lo) or not math.isfinite(e.hi) for e in E):
            return None
        B = [iv_add(p_hull[i], E[i]) for i in range(4)]
        J_iv, Bu_iv = iv_cartpole_jacobian(B, u_eff, phys)
        new_E: List[Iv] = []
        ok = True
        for i in range(4):
            rhs_i = iv_sub(iv_mul(Bu_iv[i], u_tot_dev), r_hull[i])
            for k in range(4):
                rhs_i = iv_add(rhs_i, iv_mul(J_iv[i][k], E[k]))
            # e(t) in e0 + [0, tau] * rhs(E); also must keep 0 in E so p(t) in B = p + E
            prop = iv_hull(iv_pt(0.0), iv_add(e0_box[i], iv_mul(tau_iv, rhs_i)))
            if not prop.subset_of(E[i]):
                ok = False
            new_E.append(prop)
        if ok:
            return (
                (E[0], E[1], E[2], E[3]),
                (B[0], B[1], B[2], B[3]),
                J_iv,
                Bu_iv,
            )
        # Only inflate axes that did not yet satisfy the Picard containment condition
        for i in range(4):
            if not new_E[i].subset_of(E[i]):
                merged = iv_hull(E[i], new_E[i])
                rad = merged.rad()
                E[i] = Iv(_down(merged.lo - 0.35 * rad - 1e-6), _up(merged.hi + 0.35 * rad + 1e-6))
    return None


def step_zonotope_ode_sound(
    z: Zonotope4,
    u_aff: AffScalar,
    phys: CartPolePhysics,
    dt: Optional[float] = None,
    n_sub: int = 2,
    max_gens: int = 96,
    reduce_output: bool = True,
    tamper_rem_scale: float = 1.0,
) -> Optional[Tuple[Zonotope4, float]]:
    """Sound first-order zonotope step over continuous-time nonlinear CartPole ODE with |d(t)| <= phys.delta.

    Uses:
      1. Explicit cubic Hermite reference curve p(t) + MVT defect enclosure R([0, tau]).
      2. Picard-Lindelof validation of error box E_tilde for all t in [0, tau].
      3. Midpoint linearization J_c, B_c at p(tau/2) + provable Taylor matrix-exp bounds.
      4. Exact rank-1 disturbance generator ``tau * delta * exp(tau/2 * J_c) * B_c`` plus
         rigorous O(tau^2 * delta) time-variation residual (valid for arbitrary measurable d(t)).

    Returns ``(z_next, peak_abs_x_intersample)`` or ``None`` if Picard enclosure fails/diverges.
    Note: ``tamper_rem_scale`` MUST remain 1.0 for sound operation; values < 1.0 exist strictly
    for planted-fault negative-control unit testing.
    """
    step_dt = phys.dt if dt is None else dt
    tau = step_dt / n_sub
    d_iv = Iv(-phys.delta, phys.delta)

    cur_z = Zonotope4(z.center, list(z.gens))
    u_c = u_aff.c
    u_g = list(u_aff.g)
    u_err = u_aff.err
    peak_x = max(abs(cur_z.interval_hull()[0].lo), abs(cur_z.interval_hull()[0].hi))

    for _ in range(n_sub):
        if len(u_g) < len(cur_z.gens):
            u_g = u_g + [0.0] * (len(cur_z.gens) - len(u_g))

        e0_rad = cur_z.radii()
        e0_box = tuple(Iv(-r, r) for r in e0_rad)
        u_bound = u_aff.bounds()
        u_dev = Iv(_down(u_bound.lo - u_c), _up(u_bound.hi - u_c))

        c1, p_mid, p_hull, r_hull = _hermite_ref_and_defect(cur_z.center, u_c, tau, phys)
        picard = _picard_validate_error_box(e0_box, p_hull, r_hull, u_c, u_dev, d_iv, tau, phys)
        if picard is None:
            return None
        E_tilde, B_tilde, J_iv, Bu_iv = picard
        peak_x = max(peak_x, B_tilde[0].abs_max())

        # Midpoint Jacobian J_c, B_c halves the first-order center-motion discrepancy over [0, tau]
        J_c, B_c = true_cartpole_jacobian(p_mid, u_c, phys)
        M_exp, Psi, M_bar, rem_M, rem_Psi = _matrix_exp_and_psi_with_bounds(J_c, tau)
        M_half, _, M_half_bar, rem_M_half, _ = _matrix_exp_and_psi_with_bounds(J_c, 0.5 * tau)
        B_lin = _mat4_vec(Psi, B_c)

        # Nonlinear remainder + defect + angle-varying disturbance residual (dB * d_iv)
        w_abs = [0.0, 0.0, 0.0, 0.0]
        for i in range(4):
            wi = iv_neg(r_hull[i])
            for k in range(4):
                dJ = iv_sub(J_iv[i][k], iv_pt(J_c[i][k]))
                wi = iv_add(wi, iv_mul(dJ, E_tilde[k]))
            dB = iv_sub(Bu_iv[i], iv_pt(B_c[i]))
            wi = iv_add(wi, iv_mul(dB, u_dev))
            wi = iv_add(wi, iv_mul(dB, d_iv))
            w_abs[i] = wi.abs_max()

        # Propagate existing generators preserving state-control correlation: G_next = M_exp * G + B_lin * u_g
        new_gens: List[Tuple[float, float, float, float]] = []
        for j, gj in enumerate(cur_z.gens):
            mg = _mat4_vec(M_exp, gj)
            ug_j = u_g[j]
            new_gens.append((
                mg[0] + B_lin[0] * ug_j,
                mg[1] + B_lin[1] * ug_j,
                mg[2] + B_lin[2] * ug_j,
                mg[3] + B_lin[3] * ug_j,
            ))

        # Independent control relaxation/rounding generator B_lin * u_err
        if u_err > 0.0:
            new_gens.append((
                B_lin[0] * u_err,
                B_lin[1] * u_err,
                B_lin[2] * u_err,
                B_lin[3] * u_err,
            ))

        # Exact rank-1 disturbance generator tau * delta * (exp(tau/2 * J_c) @ B_c)
        # plus rigorous O(tau^2 * delta) residual for arbitrary measurable time-varying d(t) in [-delta, delta]
        dist_var_rem = [0.0, 0.0, 0.0, 0.0]
        if phys.delta > 0.0:
            v_mid = _mat4_vec(M_half, B_c)
            g_d = (
                tau * phys.delta * v_mid[0],
                tau * phys.delta * v_mid[1],
                tau * phys.delta * v_mid[2],
                tau * phys.delta * v_mid[3],
            )
            new_gens.append(g_d)
            # For s = (tau - sigma) - tau/2 in [-tau/2, tau/2]:
            # |exp((tau-sigma)J_c) - exp((tau/2)J_c)| <= M_half_bar * (M_half_bar - I)
            # Wait: M_half_bar >= I + sum_{k>=1} ((tau/2)|J_c|)^k / k!, so (M_half_bar - I) bounds |exp(s J_c) - I|!
            abs_bc = [abs(B_c[k]) for k in range(4)]
            diff_exp = [[max(0.0, M_half_bar[i][j] - (1.0 if i == j else 0.0)) for j in range(4)] for i in range(4)]
            var_mat = _mat4_mul(M_half_bar, diff_exp)
            bc_inf = max(abs_bc)
            for i in range(4):
                var_i = sum(var_mat[i][k] * abs_bc[k] for k in range(4))
                dist_var_rem[i] = _up(tau * phys.delta * (_up(var_i) + rem_M_half * bc_inf))

        # Rigorous integral remainder: tau * M_bar * w_abs + dist_var_rem + matrix-exp truncation errors + FP guard
        e0_inf = max(e0_rad)
        bc_u_inf = max(abs(B_c[i]) for i in range(4)) * u_dev.abs_max()
        for i in range(4):
            integ = sum(M_bar[i][k] * w_abs[k] for k in range(4))
            val = _up(tau * integ + dist_var_rem[i] + rem_M * e0_inf + rem_Psi * bc_u_inf + 1e-13)
            scaled = val * tamper_rem_scale
            if scaled > 0.0:
                rv = [0.0, 0.0, 0.0, 0.0]
                rv[i] = scaled
                new_gens.append((rv[0], rv[1], rv[2], rv[3]))

        cur_z = Zonotope4(c1, new_gens)

    if reduce_output:
        cur_z = cur_z.reduce_order(max_gens=max_gens)
    return cur_z, peak_x


def step_box_ode_sound(
    box: Sequence[Iv],
    u_iv: Iv,
    phys: CartPolePhysics,
    dt: Optional[float] = None,
    n_sub: int = 2,
    tamper_rem_scale: float = 1.0,
) -> Optional[Tuple[Tuple[Iv, Iv, Iv, Iv], float]]:
    """Sound interval-box step over the continuous-time nonlinear CartPole ODE (no cross-step correlation)."""
    z = Zonotope4.from_box(box)
    u_aff = AffScalar(u_iv.mid(), [0.0] * len(z.gens), u_iv.rad())
    res = step_zonotope_ode_sound(z, u_aff, phys, dt=dt, n_sub=n_sub, max_gens=16, tamper_rem_scale=tamper_rem_scale)
    if res is None:
        return None
    z_next, peak_x = res
    return z_next.interval_hull(), peak_x


# ---------------------------------------------------------------------------
# 5. Q4.11 Neural Controller & TV-LQR Controller (Point + Sound Zonotope Eval)
# ---------------------------------------------------------------------------
@dataclass
class Q411SwingMLP:
    """Compact Q4.11-compatible MLP with smooth trig features phi(s) = (x, xd, sin(th), cos(th), thd).

    Supports both continuous-output (out_dim=1, clamped to [-u_max, u_max]) and
    discrete-action classifier (out_dim=K, argmax over discrete forces).
    All weights/biases are stored as exact Q4.11 floats (exact integer multiples of 1/2048).
    """
    weights: List[List[List[float]]]   # [layer][out_idx][in_idx]
    biases: List[List[float]]          # [layer][out_idx]
    u_max: float
    policy_kind: str = "continuous"    # "continuous" | "discrete"
    discrete_forces: Tuple[float, ...] = ()
    input_mode: str = "trig5"          # "trig5" = (x, xd, sin th, cos th, thd) | "raw4" = (x, xd, th, thd)

    def param_count(self) -> int:
        return sum(len(row) for W in self.weights for row in W) + sum(len(b) for b in self.biases)

    def snap_q411(self) -> "Q411SwingMLP":
        return Q411SwingMLP(
            weights=[[[quantize_q411_float(v) for v in row] for row in W] for W in self.weights],
            biases=[[quantize_q411_float(v) for v in b] for b in self.biases],
            u_max=self.u_max,
            policy_kind=self.policy_kind,
            discrete_forces=self.discrete_forces,
            input_mode=self.input_mode,
        )

    def sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "weights": self.weights,
            "biases": self.biases,
            "u_max": self.u_max,
            "policy_kind": self.policy_kind,
            "discrete_forces": list(self.discrete_forces),
            "input_mode": self.input_mode,
            "param_count": self.param_count(),
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "Q411SwingMLP":
        return Q411SwingMLP(
            weights=[[[float(v) for v in row] for row in W] for W in d["weights"]],
            biases=[[float(v) for v in b] for b in d["biases"]],
            u_max=float(d["u_max"]),
            policy_kind=str(d.get("policy_kind", "continuous")),
            discrete_forces=tuple(float(v) for v in d.get("discrete_forces", ())),
            input_mode=str(d.get("input_mode", "trig5")),
        )

    @staticmethod
    def from_lean_contract(contract: LeanCartPoleContract = LEAN_CONTRACT) -> "Q411SwingMLP":
        """Wrap the shipped 4 -> 8 -> 1 Q4.11 upright controller from CartPoleClosedLoop.lean."""
        w1 = [[w / Q_SCALE for w in nr[0]] for nr in contract.layer]
        b1 = [nr[1] / Q_SCALE for nr in contract.layer]
        w2 = [[nr[2] / Q_SCALE for nr in contract.layer]]
        b2 = [contract.b2_q20 / Q_SCALE]
        return Q411SwingMLP(
            weights=[w1, w2],
            biases=[b1, b2],
            u_max=contract.u_clamp_q20 / Q_SCALE,
            policy_kind="continuous",
            input_mode="raw4",
        )

    def _features_point(self, s: Sequence[float]) -> List[float]:
        if self.input_mode == "raw4":
            return [s[0], s[1], wrap_angle_pi(s[2]), s[3]]
        return [s[0], s[1], math.sin(s[2]), math.cos(s[2]), s[3]]

    def eval_point(self, s: Sequence[float], step_idx: int = 0) -> float:
        _ = step_idx
        h = self._features_point(s)
        n_layers = len(self.weights)
        for li, (W, b) in enumerate(zip(self.weights, self.biases)):
            nxt = [sum(row[j] * h[j] for j in range(len(h))) + b[i] for i, row in enumerate(W)]
            if li < n_layers - 1:
                h = [v if v > 0.0 else 0.0 for v in nxt]
            else:
                h = nxt
        if self.policy_kind == "discrete":
            best_k = max(range(len(h)), key=lambda k: h[k])
            return self.discrete_forces[best_k]
        return max(-self.u_max, min(self.u_max, h[0]))

    def eval_zonotope(
        self,
        z: Zonotope4,
        step_idx: int = 0,
        sensor_quant_err: float = 0.0,
    ) -> AffScalar:
        """Sound first-order zonotope evaluation through the Q4.11 MLP (preserves state-control correlation)."""
        _ = step_idx
        ng = len(z.gens)
        s_aff = [
            AffScalar(z.center[i], [z.gens[j][i] for j in range(ng)], sensor_quant_err)
            for i in range(4)
        ]
        if self.input_mode == "raw4":
            k_turn = round(z.center[2] / (2.0 * math.pi))
            th_shifted = AffScalar(s_aff[2].c - 2.0 * math.pi * k_turn, list(s_aff[2].g), s_aff[2].err)
            h: List[AffScalar] = [s_aff[0], s_aff[1], th_shifted, s_aff[3]]
        else:
            sin_a, cos_a = aff_trig_sin_cos(s_aff[2])
            h = [s_aff[0], s_aff[1], sin_a, cos_a, s_aff[3]]

        n_layers = len(self.weights)
        for li, (W, b) in enumerate(zip(self.weights, self.biases)):
            nxt: List[AffScalar] = []
            for i, row in enumerate(W):
                c_val = b[i]
                g_val = [0.0] * ng
                err_val = 0.0
                for j, w_ij in enumerate(row):
                    c_val += w_ij * h[j].c
                    for g_idx in range(ng):
                        g_val[g_idx] += w_ij * h[j].g[g_idx]
                    err_val = _up(err_val + abs(w_ij) * h[j].err)
                # Outward rounding guard for float dot product
                err_val = _up(err_val + 1e-13 * (abs(c_val) + 1.0))
                aff = AffScalar(c_val, g_val, err_val)
                if li < n_layers - 1:
                    aff = aff_relu(aff)
                nxt.append(aff)
            h = nxt

        if self.policy_kind == "discrete":
            # Action k is reachable iff for every j != k, max(L_k - L_j) >= 0 (cancelling shared generators!)
            reachable_u: List[float] = []
            K = len(h)
            for k in range(K):
                can_win = True
                for j in range(K):
                    if j == k:
                        continue
                    diff_c = h[k].c - h[j].c
                    diff_r = _up(h[k].err + h[j].err)
                    for g_idx in range(ng):
                        diff_r = _up(diff_r + abs(h[k].g[g_idx] - h[j].g[g_idx]))
                    if diff_c + diff_r < 0.0:
                        can_win = False
                        break
                if can_win:
                    reachable_u.append(self.discrete_forces[k])
            if not reachable_u:
                reachable_u = list(self.discrete_forces)
            u_iv = Iv(min(reachable_u), max(reachable_u))
            return AffScalar(u_iv.mid(), [0.0] * ng, u_iv.rad())

        return aff_clamp(h[0], self.u_max)


@dataclass
class TVLQRController:
    """Fair classical competitor: precomputed nominal swing-up trajectory + discrete-time TV-LQR tracking."""
    s_nom: List[Tuple[float, float, float, float]]  # length T + 1
    u_nom: List[float]                              # length T
    gains_K: List[Tuple[float, float, float, float]]  # length T
    u_max: float
    hold_gain: Tuple[float, float, float, float]    # upright LQR gain for k >= T

    def eval_point(self, s: Sequence[float], step_idx: int = 0) -> float:
        if step_idx < len(self.u_nom):
            sn = self.s_nom[step_idx]
            K = self.gains_K[step_idx]
            u_ref = self.u_nom[step_idx]
            ds = (s[0] - sn[0], s[1] - sn[1], s[2] - sn[2], s[3] - sn[3])
        else:
            k_turn = round(s[2] / (2.0 * math.pi))
            K = self.hold_gain
            u_ref = 0.0
            ds = (s[0], s[1], s[2] - 2.0 * math.pi * k_turn, s[3])
        u = u_ref - (K[0] * ds[0] + K[1] * ds[1] + K[2] * ds[2] + K[3] * ds[3])
        return max(-self.u_max, min(self.u_max, u))

    def eval_zonotope(
        self,
        z: Zonotope4,
        step_idx: int = 0,
        sensor_quant_err: float = 0.0,
    ) -> AffScalar:
        ng = len(z.gens)
        if step_idx < len(self.u_nom):
            sn = self.s_nom[step_idx]
            K = self.gains_K[step_idx]
            u_ref = self.u_nom[step_idx]
            dc = (z.center[0] - sn[0], z.center[1] - sn[1], z.center[2] - sn[2], z.center[3] - sn[3])
        else:
            k_turn = round(z.center[2] / (2.0 * math.pi))
            K = self.hold_gain
            u_ref = 0.0
            dc = (z.center[0], z.center[1], z.center[2] - 2.0 * math.pi * k_turn, z.center[3])
        u_c = u_ref - sum(K[i] * dc[i] for i in range(4))
        u_g = [-sum(K[i] * z.gens[j][i] for i in range(4)) for j in range(ng)]
        u_err = _up(sum(abs(K[i]) for i in range(4)) * sensor_quant_err + 1e-14)
        return aff_clamp(AffScalar(u_c, u_g, u_err), self.u_max)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "horizon": len(self.u_nom),
            "u_max": self.u_max,
            "hold_gain": list(self.hold_gain),
            "s_nom": [list(s) for s in self.s_nom],
            "u_nom": list(self.u_nom),
            "gains_K": [list(k) for k in self.gains_K],
        }


# ---------------------------------------------------------------------------
# 6. Tube Propagation, Start-Box Bisection & Nonlinear Upright Hold Check
# ---------------------------------------------------------------------------
@dataclass
class TubeCheckResult:
    ok: bool
    mode: str                     # "zonotope" | "box"
    radius: float
    reached_lean_basin: bool
    reached_hold_box: bool
    hit_track_wall: bool
    diverged: bool
    steps_taken: int
    peak_abs_x: float
    final_v_upper: float
    min_v_upper: float
    initial_max_rad: float
    final_max_rad: float
    max_step_growth: float
    mean_step_growth: float
    contraction_steps: int
    final_radii: Tuple[float, float, float, float]
    center_path: List[Tuple[float, float, float, float]]   # (t, x, theta, u)


def _in_hold_box(hull: Sequence[Iv], hold_limits: Sequence[float]) -> bool:
    k_turn = round(hull[2].mid() / (2.0 * math.pi))
    th_lo = hull[2].lo - 2.0 * math.pi * k_turn
    th_hi = hull[2].hi - 2.0 * math.pi * k_turn
    return (
        hull[0].abs_max() <= hold_limits[0]
        and hull[1].abs_max() <= hold_limits[1]
        and max(abs(th_lo), abs(th_hi)) <= hold_limits[2]
        and hull[3].abs_max() <= hold_limits[3]
    )


def propagate_tube(
    controller: Any,
    phys: CartPolePhysics,
    start_center: Sequence[float],
    start_radii: Sequence[float],
    horizon: int,
    *,
    mode: str = "zonotope",
    target_v_limit: float = float(LEAN_CONTRACT.cartpole_c),
    hold_box_limits: Optional[Sequence[float]] = None,
    n_sub: int = 2,
    max_gens: int = 96,
    sensor_quant_err: float = 0.0,
    stop_on_reach: bool = True,
    tamper_rem_scale: float = 1.0,
) -> TubeCheckResult:
    """Propagate a 4D start box through time using sound zonotopes or sound interval boxes."""
    if mode not in ("zonotope", "box"):
        raise ValueError(f"mode must be 'zonotope' or 'box', got {mode!r}")

    z = Zonotope4.from_center_radii(start_center, start_radii)
    init_rad = z.max_radius()
    peak_x = z.interval_hull()[0].abs_max()
    min_v = z.lyapunov_upper_bound()
    growths: List[float] = []
    contraction_steps = 0
    path: List[Tuple[float, float, float, float]] = []
    reached_lean = False
    reached_hold = False
    hit_wall = peak_x > phys.x_max
    diverged = False

    if hit_wall:
        return TubeCheckResult(
            ok=False, mode=mode, radius=init_rad, reached_lean_basin=False, reached_hold_box=False,
            hit_track_wall=True, diverged=False, steps_taken=0, peak_abs_x=peak_x,
            final_v_upper=min_v, min_v_upper=min_v, initial_max_rad=init_rad, final_max_rad=init_rad,
            max_step_growth=1.0, mean_step_growth=1.0, contraction_steps=0,
            final_radii=z.radii(), center_path=[],
        )

    steps_taken = 0
    for k in range(horizon):
        prev_rad = z.max_radius()
        u_aff = controller.eval_zonotope(z, step_idx=k, sensor_quant_err=sensor_quant_err)
        path.append((k * phys.dt, z.center[0], wrap_angle_pi(z.center[2]), u_aff.c))

        if mode == "box":
            hull = z.interval_hull()
            res_box = step_box_ode_sound(hull, u_aff.bounds(), phys, n_sub=n_sub, tamper_rem_scale=tamper_rem_scale)
            if res_box is None:
                diverged = True
                break
            next_hull, step_peak_x = res_box
            z = Zonotope4.from_box(next_hull)
        else:
            res_z = step_zonotope_ode_sound(
                z, u_aff, phys, n_sub=n_sub, max_gens=max_gens, tamper_rem_scale=tamper_rem_scale
            )
            if res_z is None:
                diverged = True
                break
            z, step_peak_x = res_z

        steps_taken = k + 1
        peak_x = max(peak_x, step_peak_x)
        if peak_x > phys.x_max:
            hit_wall = True
            break

        cur_rad = z.max_radius()
        if prev_rad > 1e-12:
            ratio = cur_rad / prev_rad
            growths.append(ratio)
            if ratio < 1.0:
                contraction_steps += 1

        v_ub = z.lyapunov_upper_bound()
        min_v = min(min_v, v_ub)
        if v_ub <= target_v_limit:
            reached_lean = True
        if hold_box_limits is not None and _in_hold_box(z.interval_hull(), hold_box_limits):
            reached_hold = True

        if stop_on_reach and (reached_lean or (hold_box_limits is not None and reached_hold)):
            break

    final_v = z.lyapunov_upper_bound() if not diverged else math.inf
    final_rad = z.max_radius() if not diverged else math.inf
    max_g = max(growths) if growths else 1.0
    mean_g = (sum(growths) / len(growths)) if growths else 1.0
    target_ok = reached_lean if hold_box_limits is None else (reached_lean or reached_hold)
    ok = (not hit_wall) and (not diverged) and target_ok
    return TubeCheckResult(
        ok=ok,
        mode=mode,
        radius=init_rad,
        reached_lean_basin=reached_lean,
        reached_hold_box=reached_hold,
        hit_track_wall=hit_wall,
        diverged=diverged,
        steps_taken=steps_taken,
        peak_abs_x=peak_x,
        final_v_upper=final_v,
        min_v_upper=min_v,
        initial_max_rad=init_rad,
        final_max_rad=final_rad,
        max_step_growth=max_g,
        mean_step_growth=mean_g,
        contraction_steps=contraction_steps,
        final_radii=z.radii(),
        center_path=path,
    )


def find_max_start_radius(
    controller: Any,
    phys: CartPolePhysics,
    horizon: int,
    *,
    mode: str = "zonotope",
    start_center: Tuple[float, float, float, float] = (0.0, 0.0, math.pi, 0.0),
    radius_scale: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    r_min: float = 1e-4,
    r_max_hi: float = 0.25,
    bisect_iters: int = 12,
    target_v_limit: float = float(LEAN_CONTRACT.cartpole_c),
    hold_box_limits: Optional[Sequence[float]] = None,
    n_sub: int = 2,
    max_gens: int = 96,
) -> Dict[str, Any]:
    """Find largest start-box radius r_max around hanging still for which the sound tube reaches target.

    Explicitly reports ``r_max = 0.0`` if even ``r = 0.0`` or ``r_min`` fails to hold together.
    """
    def check(r: float) -> TubeCheckResult:
        rads = tuple(r * s for s in radius_scale)
        return propagate_tube(
            controller, phys, start_center, rads, horizon,
            mode=mode, target_v_limit=target_v_limit, hold_box_limits=hold_box_limits,
            n_sub=n_sub, max_gens=max_gens,
        )

    res0 = check(0.0)
    if not res0.ok:
        return {
            "mode": mode,
            "r_max": 0.0,
            "zero_box_ok": False,
            "diagnostics": {
                "steps_taken": res0.steps_taken,
                "peak_abs_x": res0.peak_abs_x,
                "min_v_upper": res0.min_v_upper,
                "final_v_upper": res0.final_v_upper,
                "max_step_growth": res0.max_step_growth,
                "mean_step_growth": res0.mean_step_growth,
                "contraction_steps": res0.contraction_steps,
                "hit_track_wall": res0.hit_track_wall,
                "diverged": res0.diverged,
            },
            "best_path": res0.center_path,
        }

    res_min = check(r_min)
    if not res_min.ok:
        return {
            "mode": mode,
            "r_max": 0.0,
            "zero_box_ok": True,
            "diagnostics": {
                "steps_taken": res_min.steps_taken,
                "peak_abs_x": res_min.peak_abs_x,
                "min_v_upper": res_min.min_v_upper,
                "final_v_upper": res_min.final_v_upper,
                "max_step_growth": res_min.max_step_growth,
                "mean_step_growth": res_min.mean_step_growth,
                "contraction_steps": res_min.contraction_steps,
                "hit_track_wall": res_min.hit_track_wall,
                "diverged": res_min.diverged,
            },
            "best_path": res0.center_path,
        }

    lo = r_min
    best_res = res_min
    hi = r_min
    while hi < r_max_hi:
        nxt = min(r_max_hi, hi * 2.0)
        r_try = check(nxt)
        if r_try.ok:
            lo = nxt
            best_res = r_try
            hi = nxt
        else:
            hi = nxt
            break
    else:
        # Even r_max_hi succeeded
        return {
            "mode": mode,
            "r_max": lo,
            "zero_box_ok": True,
            "diagnostics": {
                "steps_taken": best_res.steps_taken,
                "peak_abs_x": best_res.peak_abs_x,
                "min_v_upper": best_res.min_v_upper,
                "final_v_upper": best_res.final_v_upper,
                "max_step_growth": best_res.max_step_growth,
                "mean_step_growth": best_res.mean_step_growth,
                "contraction_steps": best_res.contraction_steps,
                "hit_track_wall": best_res.hit_track_wall,
                "diverged": best_res.diverged,
            },
            "best_path": best_res.center_path,
        }

    for _ in range(bisect_iters):
        mid = 0.5 * (lo + hi)
        r_try = check(mid)
        if r_try.ok:
            lo = mid
            best_res = r_try
        else:
            hi = mid

    return {
        "mode": mode,
        "r_max": lo,
        "zero_box_ok": True,
        "diagnostics": {
            "steps_taken": best_res.steps_taken,
            "peak_abs_x": best_res.peak_abs_x,
            "min_v_upper": best_res.min_v_upper,
            "final_v_upper": best_res.final_v_upper,
            "max_step_growth": best_res.max_step_growth,
            "mean_step_growth": best_res.mean_step_growth,
            "contraction_steps": best_res.contraction_steps,
            "hit_track_wall": best_res.hit_track_wall,
            "diverged": best_res.diverged,
        },
        "best_path": best_res.center_path,
    }


def _is_spd_4x4_float(m: Sequence[Sequence[float]], tol: float = 1e-9) -> bool:
    """Sylvester leading-principal-minor SPD check for symmetric 4x4 float matrix with safety margin."""
    d1 = m[0][0]
    if d1 <= tol:
        return False
    d2 = m[0][0] * m[1][1] - m[0][1] * m[1][0]
    if d2 <= tol:
        return False
    d3 = (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )
    if d3 <= tol:
        return False
    def det3(a: Sequence[Sequence[float]]) -> float:
        return (
            a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
        )
    d4 = 0.0
    for c in range(4):
        sub = [[m[r][j] for j in range(4) if j != c] for r in range(1, 4)]
        d4 += (-1.0 if c % 2 == 1 else 1.0) * m[0][c] * det3(sub)
    return d4 > tol


def zonotope_quad_diff_upper(
    z_next: Zonotope4,
    z_cur: Zonotope4,
    p_mat: Sequence[Sequence[int]],
    rho: float,
) -> float:
    """Sound upper bound on max_{xi in [-1,1]^p} [ V(s_next(xi)) - rho * V(s_cur(xi)) ]
    for aligned zonotopes where z_next.gens[:len(z_cur.gens)] share the exact noise symbols of z_cur.

    Direct nonlinear-ODE analog of CartPole4DCert.lean::aff4QuadDiffUpper.
    """
    p0 = len(z_cur.gens)
    p = len(z_next.gens)
    if p < p0:
        raise ValueError("z_next must retain all generators of z_cur without order reduction")

    k_turn = round(z_cur.center[2] / (2.0 * math.pi))
    c0 = (z_cur.center[0], z_cur.center[1], z_cur.center[2] - 2.0 * math.pi * k_turn, z_cur.center[3])
    cn = (z_next.center[0], z_next.center[1], z_next.center[2] - 2.0 * math.pi * k_turn, z_next.center[3])

    pc0 = [sum(float(p_mat[i][k]) * c0[k] for k in range(4)) for i in range(4)]
    pcn = [sum(float(p_mat[i][k]) * cn[k] for k in range(4)) for i in range(4)]
    k0 = _up(sum(cn[i] * pcn[i] for i in range(4)) - rho * sum(c0[i] * pc0[i] for i in range(4)))

    g0_pad = list(z_cur.gens) + [(0.0, 0.0, 0.0, 0.0)] * (p - p0)
    gn = z_next.gens
    pg0 = [[sum(float(p_mat[i][k]) * g[k] for k in range(4)) for i in range(4)] for g in g0_pad]
    pgn = [[sum(float(p_mat[i][k]) * g[k] for k in range(4)) for i in range(4)] for g in gn]

    b_lin = 0.0
    for j in range(p):
        lj = sum(gn[j][i] * pcn[i] for i in range(4)) - rho * sum(g0_pad[j][i] * pc0[i] for i in range(4))
        b_lin = _up(b_lin + 2.0 * _up(abs(lj)))

    # Symmetric quadratic matrix Q_{jl} = g_{n,j}^T P g_{n,l} - rho * g_{0,j}^T P g_{0,l}
    Q_mat = [
        [
            sum(gn[j][i] * pgn[l][i] for i in range(4)) - rho * sum(g0_pad[j][i] * pg0[l][i] for i in range(4))
            for l in range(p)
        ]
        for j in range(p)
    ]

    # Exploit negative-definiteness of the 4x4 state-generator block when p0 == 4 (zero quadratic inflation!)
    head_neg_def = False
    if p0 == 4:
        neg_head = [[-0.5 * (Q_mat[i][j] + Q_mat[j][i]) for j in range(4)] for i in range(4)]
        head_neg_def = _is_spd_4x4_float(neg_head, tol=1e-6)

    b_quad = 0.0
    for j in range(p):
        for l in range(p):
            if head_neg_def and j < 4 and l < 4:
                continue
            q_jl = Q_mat[j][l]
            if j == l:
                if q_jl > 0.0:
                    b_quad = _up(b_quad + _up(q_jl))
            else:
                b_quad = _up(b_quad + _up(abs(q_jl)))

    return _up(k0 + _up(b_lin + b_quad + 1e-6))


def verify_nonlinear_upright_hold(
    hold_controller: Any,
    phys: CartPolePhysics,
    *,
    c_hold: float = float(LEAN_CONTRACT.cartpole_c),
    c_trap: float = 25166.0,
    rho_target: float = 31.0 / 32.0,
    max_cells: int = 1024,
    max_depth: int = 10,
    n_sub: int = 1,
    sensor_quant_err: float = 1.0 / Q_SCALE,
    contract: LeanCartPoleContract = LEAN_CONTRACT,
) -> Dict[str, Any]:
    """Sound Cholesky-cell zonotope verification of upright forward invariance on the TRUE nonlinear CartPole ODE.

    Per SWING Section 4: when CartPoleClosedLoop.lean's polynomial model does not match the true
    nonlinear ODE literally, verify the upright hold region directly on the true nonlinear ODE
    with continuous-time disturbance ``|d(t)| <= phys.delta``.

    Carves out the inner trap core ``[-z_trap, z_trap]^4`` from ``[-z_rad, z_rad]^4`` into 8
    disjoint outer slabs (exact CartPole4DCert.lean partition geometry) so every outer cell
    starts with strictly positive ``v_lo >= lam_min * z_trap^2 > 0``, then adaptively splits
    until every cell is either outside ``{V <= c_hold}``, lands inside ``c_trap``, or proves
    strict shared-generator contraction ``max_{xi} [V(next) - rho * V(cur)] <= 0``.
    """
    lam_min = float(contract.lam_min_q20)
    z_rad = math.sqrt((c_hold * 1.05) / lam_min)
    # Match CartPole4DCert.lean ballZ = 62464 / 2^20 ratio (scaled cleanly if c_trap differs)
    z_trap_rad = min(0.5 * z_rad, math.sqrt((c_trap * 0.62) / (4.0 * lam_min)))
    T_real = [[contract.t_mat[i][j] / Q_SCALE for j in range(4)] for i in range(4)]
    P = contract.p_mat

    pt = [[sum(float(P[i][k]) * T_real[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
    pz = [[sum(T_real[k][i] * pt[k][j] for k in range(4)) for j in range(4)] for i in range(4)]

    def z_cell_to_zonotope(z_lo: Sequence[float], z_hi: Sequence[float]) -> Zonotope4:
        zc = [0.5 * (z_lo[j] + z_hi[j]) for j in range(4)]
        zr = [_up(0.5 * (z_hi[j] - z_lo[j])) for j in range(4)]
        sc = tuple(sum(T_real[i][j] * zc[j] for j in range(4)) for i in range(4))
        gens = [tuple(T_real[i][j] * zr[j] for i in range(4)) for j in range(4)]
        return Zonotope4(sc, gens)  # type: ignore[arg-type]

    def v_lower_z_cell(z_lo: Sequence[float], z_hi: Sequence[float]) -> float:
        zc = [0.5 * (z_lo[j] + z_hi[j]) for j in range(4)]
        zr = [_up(0.5 * (z_hi[j] - z_lo[j])) for j in range(4)]
        pzc = [sum(pz[i][k] * zc[k] for k in range(4)) for i in range(4)]
        cval = sum(zc[i] * pzc[i] for i in range(4))
        lin = 2.0 * sum(abs(pzc[i]) * zr[i] for i in range(4))
        lb_tan = _down(cval - lin)
        min_sq = sum(
            (z_lo[i] * z_lo[i] if z_lo[i] > 0.0 else (z_hi[i] * z_hi[i] if z_hi[i] < 0.0 else 0.0))
            for i in range(4)
        )
        lb_sph = _down(lam_min * min_sq)
        return max(0.0, lb_tan, lb_sph)

    # Check inner trap ball around origin
    z_ball = z_cell_to_zonotope([-z_trap_rad] * 4, [z_trap_rad] * 4)
    v_ball_cur = z_ball.lyapunov_upper_bound(P)
    u_ball = hold_controller.eval_zonotope(z_ball, step_idx=0, sensor_quant_err=sensor_quant_err)
    res_ball = step_zonotope_ode_sound(z_ball, u_ball, phys, n_sub=n_sub, reduce_output=False)
    ball_ok = False
    v_ball_next = math.inf
    if res_ball is not None:
        z_ball_next, ball_peak_x = res_ball
        v_ball_next = z_ball_next.lyapunov_upper_bound(P)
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
    n_inside_trap = 1  # the carved core [-z_trap_rad, z_trap_rad]^4 checked by ball_ok
    n_contracted = 0
    n_failed = 0
    worst_dv = -math.inf

    while work and (n_outside + n_inside_trap + n_contracted + n_failed) < max_cells:
        z_lo, z_hi, depth = work.pop()
        v_lo = v_lower_z_cell(z_lo, z_hi)
        if v_lo > c_hold:
            n_outside += 1
            continue

        z_cell = z_cell_to_zonotope(z_lo, z_hi)
        u_aff = hold_controller.eval_zonotope(z_cell, step_idx=0, sensor_quant_err=sensor_quant_err)
        res = step_zonotope_ode_sound(z_cell, u_aff, phys, n_sub=n_sub, reduce_output=False)
        if res is not None:
            z_nxt, peak_x = res
            v_nxt_ub = z_nxt.lyapunov_upper_bound(P)
            dv_ub = zonotope_quad_diff_upper(z_nxt, z_cell, P, rho_target)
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
        "status": "computed_sound_float64_not_lean_proved",
        "hold_verified": verified,
        "c_hold": c_hold,
        "c_trap": c_trap,
        "rho_target": rho_target,
        "delta": phys.delta,
        "ball_trap_ok": ball_ok,
        "v_ball_cur": v_ball_cur,
        "v_ball_next": v_ball_next,
        "cells_contracted": n_contracted,
        "cells_outside": n_outside,
        "cells_inside_trap": n_inside_trap,
        "cells_failed": n_failed,
        "cells_unprocessed": n_unprocessed,
        "worst_dv_upper": None if not math.isfinite(worst_dv) else worst_dv,
    }


# ---------------------------------------------------------------------------
# 7. Phase (d): Fair Competitor — Energy Shaping + Box-Constrained iLQR + TV-LQR
# ---------------------------------------------------------------------------
def _discrete_linearize_rk4(
    s: Tuple[float, float, float, float],
    u: float,
    phys: CartPolePhysics,
) -> Tuple[List[List[float]], List[float]]:
    """Accurate 4x4 discrete Jacobian (A_k, B_k) of true_cartpole_step_rk4 via central differences."""
    eps = 1e-6
    A = [[0.0] * 4 for _ in range(4)]
    for j in range(4):
        sp = list(s)
        sm = list(s)
        sp[j] += eps
        sm[j] -= eps
        fp = true_cartpole_step_rk4(sp, u, phys, n_sub=2)
        fm = true_cartpole_step_rk4(sm, u, phys, n_sub=2)
        for i in range(4):
            A[i][j] = (fp[i] - fm[i]) / (2.0 * eps)
    fp = true_cartpole_step_rk4(s, u + eps, phys, n_sub=2)
    fm = true_cartpole_step_rk4(s, u - eps, phys, n_sub=2)
    B = [(fp[i] - fm[i]) / (2.0 * eps) for i in range(4)]
    return A, B


def _solve_upright_dlqr(
    phys: CartPolePhysics,
    q_diag: Sequence[float] = (4.0, 2.0, 20.0, 4.0),
    r_val: float = 0.5,
    iters: int = 120,
) -> Tuple[float, float, float, float]:
    """Infinite-horizon discrete LQR gain K around upright (0, 0, 0, 0)."""
    A, B = _discrete_linearize_rk4((0.0, 0.0, 0.0, 0.0), 0.0, phys)
    P = [[float(q_diag[i]) if i == j else 0.0 for j in range(4)] for i in range(4)]
    K = [0.0, 0.0, 0.0, 0.0]
    for _ in range(iters):
        PB = _mat4_vec(P, B)
        BPB = sum(B[i] * PB[i] for i in range(4))
        denom = r_val + BPB
        PA = _mat4_mul(P, A)
        B_PA = [sum(B[i] * PA[i][j] for i in range(4)) for j in range(4)]
        K = [v / denom for v in B_PA]
        AT_PA = [[sum(A[k][i] * PA[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
        P_new = [
            [(float(q_diag[i]) if i == j else 0.0) + AT_PA[i][j] - K[i] * B_PA[j] for j in range(4)]
            for i in range(4)
        ]
        P = [[0.5 * (P_new[i][j] + P_new[j][i]) for j in range(4)] for i in range(4)]
    return (K[0], K[1], K[2], K[3])


def _energy_shaping_seed_trajectory(
    phys: CartPolePhysics,
    horizon: int,
    ke: float = 10.0,
    kx: float = 1.0,
    kd: float = 1.0,
    kick_steps: int = 6,
    kick_u: float = 0.6,
) -> Tuple[List[Tuple[float, float, float, float]], List[float]]:
    """Generate a physically smooth initial swing-up rollout from (0, 0, pi, 0) for iLQR warm-start."""
    I_piv = (4.0 / 3.0) * phys.m * phys.l * phys.l
    hold_K = _solve_upright_dlqr(phys)
    s: Tuple[float, float, float, float] = (0.0, 0.0, math.pi, 0.0)
    s_list = [s]
    u_list: List[float] = []
    for k in range(horizon):
        x, xd, th, thd = s
        th_w = wrap_angle_pi(th)
        if abs(th_w) < 0.35 and abs(thd) < 3.5:
            u = -(hold_K[0] * x + hold_K[1] * xd + hold_K[2] * th_w + hold_K[3] * thd)
        else:
            E = 0.5 * I_piv * thd * thd + phys.m * phys.g * phys.l * (math.cos(th) - 1.0)
            kick = kick_u if k < kick_steps else 0.0
            u = kick + ke * E * thd * math.cos(th) - kx * x - kd * xd
        u = max(-phys.u_max, min(phys.u_max, u))
        u_list.append(u)
        s = true_cartpole_step_rk4(s, u, phys, n_sub=2)
        s_list.append(s)
    return s_list, u_list


def optimize_nominal_swing_ilqr(
    phys: CartPolePhysics,
    horizon: int,
    u_init: Optional[Sequence[float]] = None,
    n_iters: int = 25,
    q_run: Tuple[float, float, float, float] = (0.4, 0.1, 0.2, 0.05),
    r_run: float = 0.15,
    q_term_scale: float = 200.0,
) -> Tuple[List[Tuple[float, float, float, float]], List[float], float]:
    """Box-constrained iLQR trajectory optimizer driving (0, 0, pi, 0) into upright (0, 0, 2*pi*k, 0)."""
    if u_init is None:
        s_nom, u_nom = _energy_shaping_seed_trajectory(phys, horizon)
    else:
        u_nom = [max(-phys.u_max, min(phys.u_max, float(u))) for u in u_init[:horizon]]
        if len(u_nom) < horizon:
            u_nom.extend([0.0] * (horizon - len(u_nom)))
        s_nom = [(0.0, 0.0, math.pi, 0.0)]
        for u in u_nom:
            s_nom.append(true_cartpole_step_rk4(s_nom[-1], u, phys, n_sub=2))

    # Pick nearest upright branch 2*pi*k_goal of the warm-start terminal angle
    k_goal = round(s_nom[-1][2] / (2.0 * math.pi))
    s_goal = (0.0, 0.0, 2.0 * math.pi * k_goal, 0.0)
    P_phys = [[LEAN_CONTRACT.p_mat[i][j] / Q_SCALE for j in range(4)] for i in range(4)]
    Qf = [[q_term_scale * P_phys[i][j] for j in range(4)] for i in range(4)]

    def rollout_cost(u_seq: Sequence[float]) -> Tuple[List[Tuple[float, float, float, float]], float]:
        s_cur = (0.0, 0.0, math.pi, 0.0)
        traj = [s_cur]
        cost = 0.0
        for u in u_seq:
            dx = s_cur[0]
            dth = 1.0 - math.cos(s_cur[2])
            wall_pen = max(0.0, abs(dx) - 0.85 * phys.x_max)
            cost += (
                0.5 * (q_run[0] * dx * dx + q_run[1] * s_cur[1] ** 2 + q_run[2] * dth * dth + q_run[3] * s_cur[3] ** 2)
                + 0.5 * r_run * u * u
                + 50.0 * wall_pen * wall_pen
            )
            s_cur = true_cartpole_step_rk4(s_cur, u, phys, n_sub=2)
            traj.append(s_cur)
        ds = [s_cur[i] - s_goal[i] for i in range(4)]
        cost += 0.5 * sum(ds[i] * sum(Qf[i][j] * ds[j] for j in range(4)) for i in range(4))
        return traj, cost

    s_nom, cur_cost = rollout_cost(u_nom)
    reg = 1e-3

    for _ in range(n_iters):
        # Backward Riccati pass
        ds_T = [s_nom[-1][i] - s_goal[i] for i in range(4)]
        Vx = [sum(Qf[i][j] * ds_T[j] for j in range(4)) for i in range(4)]
        Vxx = [row[:] for row in Qf]

        k_ff = [0.0] * horizon
        K_fb = [[0.0] * 4 for _ in range(horizon)]
        ok_bwd = True

        for k in range(horizon - 1, -1, -1):
            sk = s_nom[k]
            uk = u_nom[k]
            A, B = _discrete_linearize_rk4(sk, uk, phys)

            # Stage cost derivatives
            dth = 1.0 - math.cos(sk[2])
            lx = [q_run[0] * sk[0], q_run[1] * sk[1], q_run[2] * dth * math.sin(sk[2]), q_run[3] * sk[3]]
            lxx = [
                [q_run[0], 0.0, 0.0, 0.0],
                [0.0, q_run[1], 0.0, 0.0],
                [0.0, 0.0, max(0.05, q_run[2] * (math.sin(sk[2]) ** 2 + dth * math.cos(sk[2]))), 0.0],
                [0.0, 0.0, 0.0, q_run[3]],
            ]
            wall_pen = abs(sk[0]) - 0.85 * phys.x_max
            if wall_pen > 0.0:
                sgn = 1.0 if sk[0] >= 0.0 else -1.0
                lx[0] += 100.0 * wall_pen * sgn
                lxx[0][0] += 100.0
            lu = r_run * uk
            luu = r_run

            AT_Vx = [sum(A[i][j] * Vx[i] for i in range(4)) for j in range(4)]
            BT_Vx = sum(B[i] * Vx[i] for i in range(4))
            Qx = [lx[j] + AT_Vx[j] for j in range(4)]
            Qu = lu + BT_Vx

            Vxx_reg = [[Vxx[i][j] + (reg if i == j else 0.0) for j in range(4)] for i in range(4)]
            Vxx_A = _mat4_mul(Vxx_reg, A)
            Vxx_B = _mat4_vec(Vxx_reg, B)
            Qxx = [[lxx[i][j] + sum(A[m][i] * Vxx_A[m][j] for m in range(4)) for j in range(4)] for i in range(4)]
            Qux = [sum(B[m] * Vxx_A[m][j] for m in range(4)) for j in range(4)]
            Quu = luu + sum(B[m] * Vxx_B[m] for m in range(4))

            if Quu <= 1e-9:
                ok_bwd = False
                break
            inv_quu = 1.0 / Quu
            kf = -inv_quu * Qu
            Kf = [-inv_quu * Qux[j] for j in range(4)]
            k_ff[k] = kf
            K_fb[k] = Kf

            # Update value expansion
            Vx = [Qx[j] + Kf[j] * Qu + Qux[j] * kf + Kf[j] * Quu * kf for j in range(4)]
            Vxx_new = [
                [Qxx[i][j] + Kf[i] * Qux[j] + Qux[i] * Kf[j] + Kf[i] * Quu * Kf[j] for j in range(4)]
                for i in range(4)
            ]
            Vxx = [[0.5 * (Vxx_new[i][j] + Vxx_new[j][i]) for j in range(4)] for i in range(4)]

        if not ok_bwd:
            reg *= 10.0
            continue

        # Armijo line search
        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.1, 0.03):
            s_try = (0.0, 0.0, math.pi, 0.0)
            u_try: List[float] = []
            for k in range(horizon):
                ds = [s_try[i] - s_nom[k][i] for i in range(4)]
                uk = u_nom[k] + alpha * k_ff[k] + sum(K_fb[k][j] * ds[j] for j in range(4))
                uk = max(-phys.u_max, min(phys.u_max, uk))
                u_try.append(uk)
                s_try = true_cartpole_step_rk4(s_try, uk, phys, n_sub=2)
            s_cand, cost_cand = rollout_cost(u_try)
            if cost_cand < cur_cost:
                s_nom, u_nom, cur_cost = s_cand, u_try, cost_cand
                reg = max(1e-5, reg * 0.5)
                accepted = True
                break
        if not accepted:
            reg *= 5.0
            if reg > 1e5:
                break

    return s_nom, u_nom, cur_cost


def compute_tvlqr_gains(
    s_nom: Sequence[Tuple[float, float, float, float]],
    u_nom: Sequence[float],
    phys: CartPolePhysics,
    q_diag: Tuple[float, float, float, float] = (2.0, 1.0, 8.0, 2.0),
    r_val: float = 0.5,
    qf_scale: float = 20.0,
) -> TVLQRController:
    """Finite-horizon discrete-time TV-LQR Riccati backward pass along nominal swing-up trajectory."""
    horizon = len(u_nom)
    P_phys = [[LEAN_CONTRACT.p_mat[i][j] / Q_SCALE for j in range(4)] for i in range(4)]
    P = [[qf_scale * P_phys[i][j] for j in range(4)] for i in range(4)]
    gains: List[Tuple[float, float, float, float]] = [(0.0, 0.0, 0.0, 0.0)] * horizon

    for k in range(horizon - 1, -1, -1):
        A, B = _discrete_linearize_rk4(s_nom[k], u_nom[k], phys)
        PB = _mat4_vec(P, B)
        denom = r_val + sum(B[i] * PB[i] for i in range(4))
        PA = _mat4_mul(P, A)
        B_PA = [sum(B[i] * PA[i][j] for i in range(4)) for j in range(4)]
        K = [v / denom for v in B_PA]
        gains[k] = (K[0], K[1], K[2], K[3])
        AT_PA = [[sum(A[m][i] * PA[m][j] for m in range(4)) for j in range(4)] for i in range(4)]
        P_new = [
            [(q_diag[i] if i == j else 0.0) + AT_PA[i][j] - K[i] * B_PA[j] for j in range(4)]
            for i in range(4)
        ]
        P = [[0.5 * (P_new[i][j] + P_new[j][i]) for j in range(4)] for i in range(4)]

    hold_K = _solve_upright_dlqr(phys)
    return TVLQRController(
        s_nom=list(s_nom),
        u_nom=list(u_nom),
        gains_K=gains,
        u_max=phys.u_max,
        hold_gain=hold_K,
    )


def build_tvlqr_rival(
    phys: CartPolePhysics,
    horizon: int = 96,
    tuning_trials: int = 6,
    ilqr_iters: int = 20,
    n_sub: int = 2,
    bisect_iters: int = 10,
    nominal_headroom: float = 0.78,
) -> Dict[str, Any]:
    """Tune fair classical competitor (nominal swing-up + TV-LQR) with logged trial budget and tube check.

    Plans the nominal swing-up within ``nominal_headroom * phys.u_max`` so the TV-LQR feedback
    tracker retains unsaturated feedback authority along the swing while strictly respecting
    ``|u| <= phys.u_max``.
    """
    phys_plan = CartPolePhysics(
        M=phys.M, m=phys.m, l=phys.l, g=phys.g, G_u=phys.G_u, b_x=phys.b_x, b_th=phys.b_th,
        dt=phys.dt, x_max=phys.x_max, u_max=phys.u_max * nominal_headroom, delta=0.0,
    )
    seed_configs = [
        (10.0, 1.0, 1.0, 0.6),
        (6.0, 1.0, 0.8, 0.7),
        (12.0, 0.8, 1.0, 0.5),
    ]
    best_nom = None
    for ke, kx, kd, kick in seed_configs[:max(1, min(len(seed_configs), tuning_trials))]:
        s_seed, u_seed = _energy_shaping_seed_trajectory(phys_plan, horizon, ke=ke, kx=kx, kd=kd, kick_u=kick)
        s_opt, u_opt, cost = optimize_nominal_swing_ilqr(phys_plan, horizon, u_init=u_seed, n_iters=ilqr_iters, r_run=0.4)
        v_end = lean_cartpole_energy(s_opt[-1])
        peak_x = max(abs(s[0]) for s in s_opt)
        score = (0 if (v_end <= LEAN_CONTRACT.cartpole_c and peak_x <= phys.x_max) else 1, v_end, peak_x)
        if best_nom is None or score < best_nom[0]:
            best_nom = (score, s_opt, u_opt, cost, v_end, peak_x)
    assert best_nom is not None
    _, s_nom, u_nom, opt_cost, nom_v_end, nom_peak_x = best_nom

    # Tune TV-LQR (Q, R, Qf) weights over exact logged budget `tuning_trials`
    tvlqr_grid = [
        ((2.0, 1.0, 8.0, 2.0), 0.5, 20.0),
        ((4.0, 1.5, 16.0, 3.0), 0.3, 40.0),
        ((1.0, 0.5, 4.0, 1.0), 1.0, 15.0),
        ((6.0, 2.0, 24.0, 4.0), 0.2, 60.0),
        ((2.0, 2.0, 12.0, 4.0), 0.8, 30.0),
        ((8.0, 3.0, 30.0, 6.0), 0.5, 80.0),
        ((1.5, 1.0, 10.0, 2.0), 0.15, 50.0),
        ((3.0, 1.0, 12.0, 2.0), 0.4, 25.0),
    ]
    n_run = max(1, min(tuning_trials, len(tvlqr_grid)))
    best_trial: Optional[Dict[str, Any]] = None
    best_ctrl: Optional[TVLQRController] = None
    trial_log: List[Dict[str, Any]] = []

    for idx in range(n_run):
        q_diag, r_val, qf_sc = tvlqr_grid[idx]
        ctrl = compute_tvlqr_gains(s_nom, u_nom, phys, q_diag=q_diag, r_val=r_val, qf_scale=qf_sc)
        res_z = find_max_start_radius(
            ctrl, phys, horizon, mode="zonotope", n_sub=n_sub, bisect_iters=bisect_iters
        )
        entry = {
            "trial": idx + 1,
            "q_diag": list(q_diag),
            "r_val": r_val,
            "qf_scale": qf_sc,
            "r_max_zonotope": res_z["r_max"],
            "zero_box_ok": res_z["zero_box_ok"],
            "diagnostics": res_z["diagnostics"],
        }
        trial_log.append(entry)
        if best_trial is None or res_z["r_max"] > best_trial["r_max_zonotope"]:
            best_trial = entry
            best_ctrl = ctrl

    assert best_ctrl is not None and best_trial is not None
    best_box = find_max_start_radius(
        best_ctrl, phys, horizon, mode="box", n_sub=n_sub, bisect_iters=bisect_iters
    )
    best_zono = find_max_start_radius(
        best_ctrl, phys, horizon, mode="zonotope", n_sub=n_sub, bisect_iters=bisect_iters
    )
    return {
        "status": "computed_not_proved",
        "tuning_trials_run": n_run,
        "horizon": horizon,
        "nominal_terminal_v": nom_v_end,
        "nominal_peak_abs_x": nom_peak_x,
        "nominal_ilqr_cost": opt_cost,
        "r_max_zonotope": best_zono["r_max"],
        "r_max_box": best_box["r_max"],
        "zonotope_result": {k: v for k, v in best_zono.items() if k != "best_path"},
        "box_result": {k: v for k, v in best_box.items() if k != "best_path"},
        "best_path": best_zono["best_path"],
        "trials": trial_log,
        "controller": best_ctrl,
    }


# ---------------------------------------------------------------------------
# 8. Lazy PyTorch Loader + Phase (a) Coarse 4D Grid Value Iteration
# ---------------------------------------------------------------------------
def _try_import_torch() -> Any:
    """Lazy import of PyTorch (returns None if unavailable so root stdlib tests never fail)."""
    try:
        import torch  # type: ignore[import-not-found]
        return torch
    except ImportError:
        return None


def _select_torch_device(torch_mod: Any, requested: str = "auto") -> Any:
    if requested == "cpu":
        return torch_mod.device("cpu")
    if requested == "cuda":
        if not torch_mod.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        return torch_mod.device("cuda")
    if torch_mod.cuda.is_available():
        return torch_mod.device("cuda")
    return torch_mod.device("cpu")


def run_coarse_grid_dp(
    phys: CartPolePhysics,
    grid_shape: Tuple[int, int, int, int] = (15, 15, 36, 21),
    n_actions: int = 9,
    xd_max: float = 4.0,
    thd_max: float = 8.0,
    max_rounds: int = 160,
    device: str = "auto",
    watch: Optional["SwingCartWatch"] = None,
) -> Dict[str, Any]:
    """Phase (a): Coarse 4D value iteration over discrete forces mapping feasible swing-up states.

    Uses vectorized PyTorch float32 on L4/G4 GPU when available, with an exact pure-stdlib CPU
    fallback when torch is absent (for small grids / smoke tests).
    """
    nx, nxd, nth, nthd = grid_shape
    forces = [(-phys.u_max + 2.0 * phys.u_max * k / max(1, n_actions - 1)) for k in range(n_actions)]
    if n_actions == 1:
        forces = [0.0]

    torch_mod = _try_import_torch()
    if torch_mod is not None and device != "stdlib":
        return _run_coarse_grid_dp_torch(
            torch_mod, phys, grid_shape, forces, xd_max, thd_max, max_rounds, device, watch
        )
    return _run_coarse_grid_dp_stdlib(phys, grid_shape, forces, xd_max, thd_max, max_rounds, watch)


def _run_coarse_grid_dp_stdlib(
    phys: CartPolePhysics,
    grid_shape: Tuple[int, int, int, int],
    forces: Sequence[float],
    xd_max: float,
    thd_max: float,
    max_rounds: int,
    watch: Optional["SwingCartWatch"],
) -> Dict[str, Any]:
    nx, nxd, nth, nthd = grid_shape
    K = len(forces)
    xs = [-phys.x_max + 2.0 * phys.x_max * i / max(1, nx - 1) for i in range(nx)]
    xds = [-xd_max + 2.0 * xd_max * i / max(1, nxd - 1) for i in range(nxd)]
    dth = 2.0 * math.pi / nth
    ths = [-math.pi + (i + 0.5) * dth for i in range(nth)]
    thds = [-thd_max + 2.0 * thd_max * i / max(1, nthd - 1) for i in range(nthd)]
    dx = 2.0 * phys.x_max / max(1, nx - 1)
    dxd = 2.0 * xd_max / max(1, nxd - 1)
    dthd = 2.0 * thd_max / max(1, nthd - 1)

    total = nx * nxd * nth * nthd
    goal = [False] * total
    V = [float(max_rounds + 1)] * total
    V_inf = float(max_rounds + 1)

    def idx4(i: int, j: int, k: int, m: int) -> int:
        return ((i * nxd + j) * nth + k) * nthd + m

    # Precompute nearest-cell transition index per (state, action)
    nxt_idx: List[List[int]] = [[-1] * total for _ in range(K)]
    for i, x in enumerate(xs):
        for j, xd in enumerate(xds):
            for k, th in enumerate(ths):
                for m, thd in enumerate(thds):
                    gid = idx4(i, j, k, m)
                    if lean_cartpole_energy((x, xd, th, thd)) <= LEAN_CONTRACT.cartpole_c:
                        goal[gid] = True
                        V[gid] = 0.0
                    for a_i, u in enumerate(forces):
                        xn, xdn, thn, thdn = true_cartpole_step_rk4((x, xd, th, thd), u, phys, n_sub=2)
                        if abs(xn) > phys.x_max or abs(xdn) > xd_max or abs(thdn) > thd_max:
                            nxt_idx[a_i][gid] = -1
                        else:
                            in0 = max(0, min(nx - 1, int(round((xn + phys.x_max) / dx))))
                            in1 = max(0, min(nxd - 1, int(round((xdn + xd_max) / dxd))))
                            thw = wrap_angle_pi(thn)
                            in2 = int(math.floor((thw + math.pi) / dth)) % nth
                            in3 = max(0, min(nthd - 1, int(round((thdn + thd_max) / dthd))))
                            nxt_idx[a_i][gid] = idx4(in0, in1, in2, in3)

    best_act = [K // 2] * total
    rounds_done = 0
    for rd in range(max_rounds):
        rounds_done = rd + 1
        changed = False
        new_V = list(V)
        for gid in range(total):
            if goal[gid]:
                continue
            best_val = V[gid]
            best_k = best_act[gid]
            for a_i in range(K):
                ni = nxt_idx[a_i][gid]
                if ni < 0:
                    continue
                cand = V[ni] + 1.0
                if cand < best_val:
                    best_val = cand
                    best_k = a_i
            if best_val < V[gid]:
                new_V[gid] = best_val
                best_act[gid] = best_k
                changed = True
        V = new_V
        if watch is not None:
            reach = sum(1 for v in V if v < V_inf) / total
            watch.tick("grid dp", rounds_done, max_rounds, num={"mode": "cartpole", "reachable_pct": round(100.0 * reach, 2)})
        if not changed:
            break

    reachable_count = sum(1 for v in V if v < V_inf)
    # Locate hanging still (0, 0, pi, 0)
    i0 = min(range(nx), key=lambda i: abs(xs[i]))
    j0 = min(range(nxd), key=lambda j: abs(xds[j]))
    k0 = min(range(nth), key=lambda k: abs(abs(ths[k]) - math.pi))
    m0 = min(range(nthd), key=lambda m: abs(thds[m]))
    hang_gid = idx4(i0, j0, k0, m0)
    hang_val = V[hang_gid]
    hang_ok = hang_val < V_inf

    # Extract 2D slice at (x~0, xd~0) over (th, thd) as compact training / watch summary
    slice_rows = _encode_dp_slice_bits(
        lambda k_i, m_i: V[idx4(i0, j0, k_i, m_i)] < V_inf,
        nth, nthd,
    )
    # Export sample dataset for table imitation
    table_states: List[Tuple[float, float, float, float]] = []
    table_u: List[float] = []
    for i, x in enumerate(xs):
        for j, xd in enumerate(xds):
            for k, th in enumerate(ths):
                for m, thd in enumerate(thds):
                    gid = idx4(i, j, k, m)
                    if V[gid] < V_inf:
                        table_states.append((x, xd, th, thd))
                        table_u.append(forces[best_act[gid]])

    return {
        "status": "computed_not_proved",
        "backend": "stdlib_cpu",
        "grid_shape": list(grid_shape),
        "total_states": total,
        "n_actions": K,
        "forces": list(forces),
        "rounds_completed": rounds_done,
        "reachable_states": reachable_count,
        "reachable_fraction": reachable_count / total,
        "hanging_still_reachable": hang_ok,
        "hanging_still_steps": None if not hang_ok else int(round(hang_val)),
        "slice_map_bits": slice_rows,
        "table_states": table_states,
        "table_u": table_u,
    }


def _run_coarse_grid_dp_torch(
    torch_mod: Any,
    phys: CartPolePhysics,
    grid_shape: Tuple[int, int, int, int],
    forces: Sequence[float],
    xd_max: float,
    thd_max: float,
    max_rounds: int,
    device_str: str,
    watch: Optional["SwingCartWatch"],
) -> Dict[str, Any]:
    """Vectorized float32 PyTorch GPU/CPU coarse-grid 4D DP for L4/G4."""
    dev = _select_torch_device(torch_mod, device_str)
    nx, nxd, nth, nthd = grid_shape
    K = len(forces)
    total = nx * nxd * nth * nthd
    V_inf = float(max_rounds + 1)

    with torch_mod.no_grad():
        xs = torch_mod.linspace(-phys.x_max, phys.x_max, nx, device=dev, dtype=torch_mod.float32)
        xds = torch_mod.linspace(-xd_max, xd_max, nxd, device=dev, dtype=torch_mod.float32)
        dth = 2.0 * math.pi / nth
        ths = -math.pi + (torch_mod.arange(nth, device=dev, dtype=torch_mod.float32) + 0.5) * dth
        thds = torch_mod.linspace(-thd_max, thd_max, nthd, device=dev, dtype=torch_mod.float32)

        gx, gxd, gth, gthd = torch_mod.meshgrid(xs, xds, ths, thds, indexing="ij")
        S = torch_mod.stack([gx.reshape(-1), gxd.reshape(-1), gth.reshape(-1), gthd.reshape(-1)], dim=-1)

        P_t = torch_mod.tensor(LEAN_CONTRACT.p_mat, device=dev, dtype=torch_mod.float32)
        V_quad = torch_mod.einsum("ni,ij,nj->n", S, P_t, S)
        goal = V_quad <= float(LEAN_CONTRACT.cartpole_c)

        tot = phys.total_mass
        ml = phys.m * phys.l
        mu = phys.m / tot

        def step_batch(st: Any, u_val: float, n_sub: int = 2) -> Any:
            h = phys.dt / n_sub
            x, xd, th, thd = st[:, 0], st[:, 1], st[:, 2], st[:, 3]

            def rhs(x_, xd_, th_, thd_):
                s_ = torch_mod.sin(th_)
                c_ = torch_mod.cos(th_)
                den = phys.l * (4.0 / 3.0 - mu * c_ * c_)
                tmp = (phys.G_u * u_val + ml * thd_ * thd_ * s_ - phys.b_x * xd_) / tot
                ath = (phys.g * s_ - c_ * tmp - (phys.b_th / tot) * thd_) / den
                ax = tmp - (ml / tot) * c_ * ath
                return xd_, ax, thd_, ath

            for _ in range(n_sub):
                k1 = rhs(x, xd, th, thd)
                k2 = rhs(x + 0.5 * h * k1[0], xd + 0.5 * h * k1[1], th + 0.5 * h * k1[2], thd + 0.5 * h * k1[3])
                k3 = rhs(x + 0.5 * h * k2[0], xd + 0.5 * h * k2[1], th + 0.5 * h * k2[2], thd + 0.5 * h * k2[3])
                k4 = rhs(x + h * k3[0], xd + h * k3[1], th + h * k3[2], thd + h * k3[3])
                x = x + (h / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
                xd = xd + (h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
                th = th + (h / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
                thd = thd + (h / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
            return x, xd, th, thd

        dx = 2.0 * phys.x_max / max(1, nx - 1)
        dxd = 2.0 * xd_max / max(1, nxd - 1)
        dthd = 2.0 * thd_max / max(1, nthd - 1)
        stride0 = nxd * nth * nthd
        stride1 = nth * nthd
        stride2 = nthd

        nxt_ids = []
        valid_masks = []
        for u_val in forces:
            xn, xdn, thn, thdn = step_batch(S, u_val)
            valid = (xn.abs() <= phys.x_max) & (xdn.abs() <= xd_max) & (thdn.abs() <= thd_max)
            in0 = torch_mod.clamp(torch_mod.round((xn + phys.x_max) / dx).long(), 0, nx - 1)
            in1 = torch_mod.clamp(torch_mod.round((xdn + xd_max) / dxd).long(), 0, nxd - 1)
            thw = torch_mod.remainder(thn + math.pi, 2.0 * math.pi) - math.pi
            in2 = torch_mod.remainder(torch_mod.floor((thw + math.pi) / dth).long(), nth)
            in3 = torch_mod.clamp(torch_mod.round((thdn + thd_max) / dthd).long(), 0, nthd - 1)
            nxt_ids.append(in0 * stride0 + in1 * stride1 + in2 * stride2 + in3)
            valid_masks.append(valid)

        V = torch_mod.where(goal, torch_mod.zeros(total, device=dev), torch_mod.full((total,), V_inf, device=dev))
        best_act = torch_mod.full((total,), K // 2, device=dev, dtype=torch_mod.long)
        rounds_done = 0

        for rd in range(max_rounds):
            rounds_done = rd + 1
            q_vals = []
            for a_i in range(K):
                cand = torch_mod.where(valid_masks[a_i], V[nxt_ids[a_i]] + 1.0, torch_mod.full((total,), V_inf, device=dev))
                q_vals.append(cand)
            Q_stack = torch_mod.stack(q_vals, dim=0)
            min_q, arg_q = torch_mod.min(Q_stack, dim=0)
            new_V = torch_mod.where(goal, torch_mod.zeros_like(V), torch_mod.minimum(V, min_q))
            improved = new_V < V - 1e-6
            best_act = torch_mod.where(improved, arg_q, best_act)
            if not bool(improved.any().item()):
                break
            V = new_V
            if watch is not None:
                reach = float((V < V_inf).float().mean().item())
                watch.tick("grid dp", rounds_done, max_rounds, num={"mode": "cartpole", "reachable_pct": round(100.0 * reach, 2)})

        reachable_mask = V < V_inf
        reachable_count = int(reachable_mask.sum().item())

        # Hanging still index
        i0 = nx // 2
        j0 = nxd // 2
        k0 = 0  # th ~ -pi (same physical angle as +pi)
        m0 = nthd // 2
        hang_gid = i0 * stride0 + j0 * stride1 + k0 * stride2 + m0
        hang_val = float(V[hang_gid].item())
        hang_ok = hang_val < V_inf

        V_slice = (V.reshape(nx, nxd, nth, nthd)[i0, j0] < V_inf).cpu().tolist()
        slice_rows = _encode_dp_slice_bits(lambda ki, mi: bool(V_slice[ki][mi]), nth, nthd)

        # Subsample up to 40,000 reachable (state, best_force) pairs for imitation training
        reach_idx = torch_mod.nonzero(reachable_mask, as_tuple=False).reshape(-1)
        if reach_idx.numel() > 40000:
            perm = torch_mod.randperm(reach_idx.numel(), device=dev)[:40000]
            reach_idx = reach_idx[perm]
        forces_t = torch_mod.tensor(forces, device=dev, dtype=torch_mod.float32)
        t_states = S[reach_idx].cpu().tolist()
        t_u = forces_t[best_act[reach_idx]].cpu().tolist()

    return {
        "status": "computed_not_proved",
        "backend": f"torch_{dev.type}",
        "grid_shape": list(grid_shape),
        "total_states": total,
        "n_actions": K,
        "forces": list(forces),
        "rounds_completed": rounds_done,
        "reachable_states": reachable_count,
        "reachable_fraction": reachable_count / total,
        "hanging_still_reachable": hang_ok,
        "hanging_still_steps": None if not hang_ok else int(round(hang_val)),
        "slice_map_bits": slice_rows,
        "table_states": [tuple(row) for row in t_states],
        "table_u": [float(v) for v in t_u],
    }


def _encode_dp_slice_bits(
    pred: Callable[[int, int], bool],
    nth: int,
    nthd: int,
    rows: int = 32,
    cols: int = 48,
) -> List[List[int]]:
    """Pack a 2D (theta, theta_dot) reachability slice into 32 rows x 48-bit integers for watch_line."""
    out: List[List[int]] = []
    for r in range(rows):
        m_i = min(nthd - 1, int(round((rows - 1 - r) * (nthd - 1) / max(1, rows - 1))))
        bits_val = 0
        for c in range(cols):
            k_i = min(nth - 1, int(round(c * (nth - 1) / max(1, cols - 1))))
            if pred(k_i, m_i):
                bits_val |= 1 << c
        out.append([bits_val])
    return out


# ---------------------------------------------------------------------------
# 9. Atomic Checkpointing & Phase (b) Q4.11 Neural Swing-Up Training
# ---------------------------------------------------------------------------
def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (inf/-inf/nan) with None for strict RFC-8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def save_checkpoint_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write JSON checkpoint via temp file + flush + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    data = json.dumps(_sanitize_json(payload), sort_keys=True, separators=(",", ":"), allow_nan=False)
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def load_checkpoint(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.loads(fh.read())


def _init_mlp_params_stdlib(
    hidden: Tuple[int, ...],
    out_dim: int,
    seed: int,
    u_max: float,
    policy_kind: str = "continuous",
    discrete_forces: Tuple[float, ...] = (),
) -> Q411SwingMLP:
    rng = random.Random(seed)
    dims = [5, *hidden, out_dim]
    weights: List[List[List[float]]] = []
    biases: List[List[float]] = []
    for d_in, d_out in zip(dims[:-1], dims[1:]):
        scale = math.sqrt(2.0 / d_in)
        weights.append([[rng.gauss(0.0, scale) for _ in range(d_in)] for _ in range(d_out)])
        biases.append([0.0 for _ in range(d_out)])
    return Q411SwingMLP(
        weights=weights,
        biases=biases,
        u_max=u_max,
        policy_kind=policy_kind,
        discrete_forces=discrete_forces,
        input_mode="trig5",
    )


def train_swingup_network(
    phys: CartPolePhysics,
    *,
    table_states: Sequence[Sequence[float]],
    table_u: Sequence[float],
    demo_traj: Optional[Tuple[Sequence[Tuple[float, float, float, float]], Sequence[float]]] = None,
    hidden: Tuple[int, ...] = (24, 24),
    bc_steps: int = 400,
    rollout_steps: int = 400,
    horizon: int = 96,
    train_box_r: float = 0.01,
    seed: int = 1,
    device: str = "auto",
    ckpt_path: Optional[Path] = None,
    ckpt_every_sec: float = 1200.0,
    resume: bool = False,
    watch: Optional["SwingCartWatch"] = None,
    rival_r_max: Optional[float] = None,
) -> Dict[str, Any]:
    """Phase (b): Train compact Q4.11 neural controller via table imitation + differentiable rollout
    with tube-contraction regularization and atomic checkpoint/resume.
    """
    torch_mod = _try_import_torch()
    if torch_mod is not None and device != "stdlib":
        return _train_swingup_torch(
            torch_mod, phys,
            table_states=table_states, table_u=table_u, demo_traj=demo_traj,
            hidden=hidden, bc_steps=bc_steps, rollout_steps=rollout_steps,
            horizon=horizon, train_box_r=train_box_r, seed=seed, device_str=device,
            ckpt_path=ckpt_path, ckpt_every_sec=ckpt_every_sec, resume=resume,
            watch=watch, rival_r_max=rival_r_max,
        )
    return _train_swingup_stdlib(
        phys,
        table_states=table_states, table_u=table_u, demo_traj=demo_traj,
        hidden=hidden, bc_steps=bc_steps, rollout_steps=rollout_steps,
        horizon=horizon, train_box_r=train_box_r, seed=seed,
        ckpt_path=ckpt_path, ckpt_every_sec=ckpt_every_sec, resume=resume,
        watch=watch, rival_r_max=rival_r_max,
    )


def _train_swingup_stdlib(
    phys: CartPolePhysics,
    *,
    table_states: Sequence[Sequence[float]],
    table_u: Sequence[float],
    demo_traj: Optional[Tuple[Sequence[Tuple[float, float, float, float]], Sequence[float]]],
    hidden: Tuple[int, ...],
    bc_steps: int,
    rollout_steps: int,
    horizon: int,
    train_box_r: float,
    seed: int,
    ckpt_path: Optional[Path],
    ckpt_every_sec: float,
    resume: bool,
    watch: Optional["SwingCartWatch"],
    rival_r_max: Optional[float],
) -> Dict[str, Any]:
    """Pure-stdlib exact deterministic trainer (used for --smoke / bare-Python verification & resume tests)."""
    # Combine coarse table + nominal demo demonstrations for supervised warm-start
    X_data: List[List[float]] = []
    Y_data: List[float] = []
    for s, u in zip(table_states, table_u):
        X_data.append([s[0], s[1], math.sin(s[2]), math.cos(s[2]), s[3]])
        Y_data.append(max(-phys.u_max, min(phys.u_max, float(u))))
    if demo_traj is not None:
        s_nom, u_nom = demo_traj
        for s, u in zip(s_nom[:-1], u_nom):
            X_data.append([s[0], s[1], math.sin(s[2]), math.cos(s[2]), s[3]])
            Y_data.append(max(-phys.u_max, min(phys.u_max, float(u))))
    if not X_data:
        X_data = [[0.0, 0.0, 0.0, -1.0, 0.0]]
        Y_data = [0.0]

    total_steps = bc_steps + rollout_steps
    if resume and ckpt_path is not None and ckpt_path.exists():
        ck = load_checkpoint(ckpt_path)
        net = Q411SwingMLP.from_dict(ck["net"])
        rng = random.Random()
        rng.setstate(_tupleize_rng_state(ck["rng_state"]))
        step_done = int(ck["step_done"])
        curve_sim = list(ck["curve_sim"])
        curve_sure = list(ck["curve_sure"])
        loss_history = list(ck["loss_history"])
        best_loss = float(ck["best_loss"])
        best_net = Q411SwingMLP.from_dict(ck["best_net"])
    else:
        net = _init_mlp_params_stdlib(hidden, 1, seed, phys.u_max)
        rng = random.Random(seed + 10007)
        step_done = 0
        curve_sim = []
        curve_sure = []
        loss_history = []
        best_loss = math.inf
        best_net = net.snap_q411()

    last_ckpt_t = time.monotonic()
    n_data = len(X_data)
    lr = 5e-3

    # Simple pure-stdlib SGD backprop on MLP (BC phase) + finite-diff ES/rollout refinement (rollout phase)
    for step in range(step_done, total_steps):
        if step < bc_steps:
            # Mini-batch SGD backprop on MSE loss against table + demo
            bsz = min(32, n_data)
            idxs = [rng.randrange(n_data) for _ in range(bsz)]
            gW = [[[0.0 for _ in row] for row in W] for W in net.weights]
            gb = [[0.0 for _ in b] for b in net.biases]
            batch_loss = 0.0
            n_layers = len(net.weights)
            for idx in idxs:
                acts: List[List[float]] = [X_data[idx]]
                pres: List[List[float]] = []
                for li, (W, b) in enumerate(zip(net.weights, net.biases)):
                    h_prev = acts[-1]
                    pre = [sum(W[i][j] * h_prev[j] for j in range(len(h_prev))) + b[i] for i in range(len(W))]
                    pres.append(pre)
                    if li < n_layers - 1:
                        acts.append([v if v > 0.0 else 0.0 for v in pre])
                    else:
                        acts.append(pre)
                pred = max(-phys.u_max, min(phys.u_max, acts[-1][0]))
                err = pred - Y_data[idx]
                batch_loss += 0.5 * err * err
                # Backprop
                delta_v = [err / bsz] if abs(acts[-1][0]) < phys.u_max else [0.1 * err / bsz]
                for li in range(n_layers - 1, -1, -1):
                    h_prev = acts[li]
                    W = net.weights[li]
                    for i in range(len(W)):
                        di = delta_v[i]
                        gb[li][i] += di
                        for j in range(len(h_prev)):
                            gW[li][i][j] += di * h_prev[j]
                    if li > 0:
                        prev_d = [0.0] * len(h_prev)
                        for j in range(len(h_prev)):
                            if pres[li - 1][j] > 0.0:
                                prev_d[j] = sum(W[i][j] * delta_v[i] for i in range(len(W)))
                        delta_v = prev_d
            for li in range(n_layers):
                for i in range(len(net.weights[li])):
                    net.biases[li][i] -= lr * max(-5.0, min(5.0, gb[li][i]))
                    for j in range(len(net.weights[li][i])):
                        net.weights[li][i][j] -= lr * max(-5.0, min(5.0, gW[li][i][j]))
            loss_val = batch_loss / bsz
        else:
            # Rollout + perturbation-contraction stochastic hill-climb step in pure stdlib
            def eval_rollout_obj(cand: Q411SwingMLP, s0_list: Sequence[Tuple[float, float, float, float]]) -> float:
                trajs = []
                total_obj = 0.0
                for s0 in s0_list:
                    sc = s0
                    wall = 0.0
                    for _ in range(min(horizon, 48)):
                        u = cand.eval_point(sc)
                        sc = true_cartpole_step_rk4(sc, u, phys, n_sub=2)
                        wall += max(0.0, abs(sc[0]) - 0.85 * phys.x_max) ** 2
                    trajs.append(sc)
                    total_obj += math.log1p(lean_cartpole_energy(sc) / float(LEAN_CONTRACT.cartpole_c)) + 5.0 * wall
                # Tube-contraction penalty: spread across perturbed starts
                if len(trajs) >= 2:
                    nom_t = trajs[0]
                    spread = sum(
                        sum((tr[k] - nom_t[k]) ** 2 for k in range(4)) for tr in trajs[1:]
                    ) / (len(trajs) - 1)
                    total_obj += 2.0 * spread
                return total_obj / len(s0_list)

            s0_batch = [(0.0, 0.0, math.pi, 0.0)] + [
                (
                    rng.uniform(-train_box_r, train_box_r),
                    rng.uniform(-train_box_r, train_box_r),
                    math.pi + rng.uniform(-train_box_r, train_box_r),
                    rng.uniform(-train_box_r, train_box_r),
                )
                for _ in range(3)
            ]
            base_obj = eval_rollout_obj(net, s0_batch)
            sigma = 0.02
            cand_w = [[[v + rng.gauss(0.0, sigma) for v in row] for row in W] for W in net.weights]
            cand_b = [[v + rng.gauss(0.0, sigma) for v in b] for b in net.biases]
            cand_net = Q411SwingMLP(cand_w, cand_b, phys.u_max)
            cand_obj = eval_rollout_obj(cand_net, s0_batch)
            if cand_obj < base_obj:
                net = cand_net
                loss_val = cand_obj
            else:
                loss_val = base_obj

        loss_history.append(loss_val)
        if loss_val < best_loss:
            best_loss = loss_val
            best_net = net.snap_q411()

        cur_step = step + 1
        if cur_step == total_steps or cur_step % max(1, total_steps // 8) == 0:
            sim_ok = _eval_sim_success_rate(best_net, phys, horizon, train_box_r, n_trials=8, seed=seed + cur_step)
            curve_sim.append([cur_step, round(sim_ok, 4)])
            curve_sure.append([cur_step, 0.0])
            if watch is not None:
                watch.tick(
                    "train bc" if step < bc_steps else "train rollout",
                    cur_step,
                    total_steps,
                    num={"mode": "cartpole", "loss": round(loss_val, 5), "sim_rate": round(sim_ok, 3)},
                )

        now_t = time.monotonic()
        if ckpt_path is not None and (now_t - last_ckpt_t >= ckpt_every_sec or cur_step == total_steps):
            save_checkpoint_atomic(ckpt_path, {
                "schema": "r9-swing-cart-s1-ckpt/v1",
                "backend": "stdlib",
                "step_done": cur_step,
                "total_steps": total_steps,
                "seed": seed,
                "net": net.to_dict(),
                "best_net": best_net.to_dict(),
                "best_loss": best_loss,
                "loss_history": loss_history[-64:],
                "curve_sim": curve_sim[-32:],
                "curve_sure": curve_sure[-32:],
                "rng_state": rng.getstate(),
            })
            last_ckpt_t = now_t

    q_net = best_net.snap_q411()
    sim_rate = _eval_sim_success_rate(q_net, phys, horizon, train_box_r, n_trials=16, seed=seed + 999)
    return {
        "status": "computed_not_proved",
        "backend": "stdlib_cpu",
        "steps_completed": total_steps,
        "param_count": q_net.param_count(),
        "best_loss": best_loss,
        "sim_success_rate": sim_rate,
        "net_sha256": q_net.sha256(),
        "curve_sim": curve_sim[-32:],
        "curve_sure": curve_sure[-32:],
        "rival_r_max_ref": rival_r_max,
        "network": q_net,
    }


def _train_swingup_torch(
    torch_mod: Any,
    phys: CartPolePhysics,
    *,
    table_states: Sequence[Sequence[float]],
    table_u: Sequence[float],
    demo_traj: Optional[Tuple[Sequence[Tuple[float, float, float, float]], Sequence[float]]],
    hidden: Tuple[int, ...],
    bc_steps: int,
    rollout_steps: int,
    horizon: int,
    train_box_r: float,
    seed: int,
    device_str: str,
    ckpt_path: Optional[Path],
    ckpt_every_sec: float,
    resume: bool,
    watch: Optional["SwingCartWatch"],
    rival_r_max: Optional[float],
) -> Dict[str, Any]:
    """PyTorch float32 GPU/CPU trainer with Q4.11 STE, differentiable RK4 rollout & tube-contraction loss."""
    dev = _select_torch_device(torch_mod, device_str)
    torch_mod.manual_seed(seed)

    # Build MLP parameter tensors
    dims = [5, *hidden, 1]
    W_params = []
    b_params = []
    for d_in, d_out in zip(dims[:-1], dims[1:]):
        w = torch_mod.randn((d_out, d_in), device=dev, dtype=torch_mod.float32) * math.sqrt(2.0 / d_in)
        b = torch_mod.zeros((d_out,), device=dev, dtype=torch_mod.float32)
        w.requires_grad_(True)
        b.requires_grad_(True)
        W_params.append(w)
        b_params.append(b)

    def q411_ste(t: Any) -> Any:
        q = torch_mod.clamp(torch_mod.round(t * float(Q11_SCALE)), -32768.0, 32767.0) / float(Q11_SCALE)
        return t + (q - t).detach()

    def forward_batch(s_b: Any, use_ste: bool = True) -> Any:
        feats = torch_mod.stack([
            s_b[:, 0], s_b[:, 1], torch_mod.sin(s_b[:, 2]), torch_mod.cos(s_b[:, 2]), s_b[:, 3]
        ], dim=-1)
        h = feats
        for li in range(len(W_params)):
            W = q411_ste(W_params[li]) if use_ste else W_params[li]
            b = q411_ste(b_params[li]) if use_ste else b_params[li]
            h = h @ W.T + b
            if li < len(W_params) - 1:
                h = torch_mod.relu(h)
        return torch_mod.clamp(h.squeeze(-1), -phys.u_max, phys.u_max)

    def export_net() -> Q411SwingMLP:
        return Q411SwingMLP(
            weights=[w.detach().cpu().tolist() for w in W_params],
            biases=[b.detach().cpu().tolist() for b in b_params],
            u_max=phys.u_max,
        ).snap_q411()

    opt = torch_mod.optim.Adam(W_params + b_params, lr=3e-3)
    total_steps = bc_steps + rollout_steps
    step_done = 0
    best_loss = math.inf
    best_net = export_net()
    curve_sim: List[List[float]] = []
    curve_sure: List[List[float]] = []
    loss_history: List[float] = []

    if resume and ckpt_path is not None and ckpt_path.exists():
        ck = load_checkpoint(ckpt_path)
        loaded = Q411SwingMLP.from_dict(ck["net"])
        with torch_mod.no_grad():
            for li in range(len(W_params)):
                W_params[li].copy_(torch_mod.tensor(loaded.weights[li], device=dev, dtype=torch_mod.float32))
                b_params[li].copy_(torch_mod.tensor(loaded.biases[li], device=dev, dtype=torch_mod.float32))
        if "opt_state" in ck:
            for p_t, st_d in zip(W_params + b_params, ck["opt_state"]):
                if st_d is not None:
                    opt.state[p_t] = {
                        "step": torch_mod.tensor(float(st_d["step"]), dtype=torch_mod.float32),
                        "exp_avg": torch_mod.tensor(st_d["exp_avg"], device=dev, dtype=torch_mod.float32),
                        "exp_avg_sq": torch_mod.tensor(st_d["exp_avg_sq"], device=dev, dtype=torch_mod.float32),
                    }
        if "torch_rng_state" in ck:
            torch_mod.set_rng_state(torch_mod.tensor(ck["torch_rng_state"], dtype=torch_mod.uint8))
        step_done = int(ck["step_done"])
        best_loss = float(ck["best_loss"])
        best_net = Q411SwingMLP.from_dict(ck["best_net"])
        curve_sim = list(ck["curve_sim"])
        curve_sure = list(ck["curve_sure"])
        loss_history = list(ck["loss_history"])

    # Supervised dataset: coarse DP table + upweighted nominal demonstrations
    s_all: List[List[float]] = [list(s) for s in table_states]
    u_all: List[float] = [float(u) for u in table_u]
    if demo_traj is not None:
        s_nom, u_nom = demo_traj
        for _ in range(max(1, len(s_all) // max(1, len(u_nom) * 4))):
            for s, u in zip(s_nom[:-1], u_nom):
                s_all.append(list(s))
                u_all.append(float(u))
    if not s_all:
        s_all = [[0.0, 0.0, math.pi, 0.0]]
        u_all = [0.0]

    S_data = torch_mod.tensor(s_all, device=dev, dtype=torch_mod.float32)
    U_data = torch_mod.tensor(u_all, device=dev, dtype=torch_mod.float32)
    P_t = torch_mod.tensor(LEAN_CONTRACT.p_mat, device=dev, dtype=torch_mod.float32) / float(LEAN_CONTRACT.cartpole_c)

    tot = phys.total_mass
    ml = phys.m * phys.l
    mu = phys.m / tot

    def step_diff_rk4(st: Any, u_b: Any, n_sub: int = 2) -> Any:
        h = phys.dt / n_sub
        x, xd, th, thd = st[:, 0], st[:, 1], st[:, 2], st[:, 3]

        def rhs(x_, xd_, th_, thd_):
            s_ = torch_mod.sin(th_)
            c_ = torch_mod.cos(th_)
            den = phys.l * (4.0 / 3.0 - mu * c_ * c_)
            tmp = (phys.G_u * u_b + ml * thd_ * thd_ * s_ - phys.b_x * xd_) / tot
            ath = (phys.g * s_ - c_ * tmp - (phys.b_th / tot) * thd_) / den
            ax = tmp - (ml / tot) * c_ * ath
            return xd_, ax, thd_, ath

        for _ in range(n_sub):
            k1 = rhs(x, xd, th, thd)
            k2 = rhs(x + 0.5 * h * k1[0], xd + 0.5 * h * k1[1], th + 0.5 * h * k1[2], thd + 0.5 * h * k1[3])
            k3 = rhs(x + 0.5 * h * k2[0], xd + 0.5 * h * k2[1], th + 0.5 * h * k2[2], thd + 0.5 * h * k2[3])
            k4 = rhs(x + h * k3[0], xd + h * k3[1], th + h * k3[2], thd + h * k3[3])
            x = x + (h / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
            xd = xd + (h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
            th = th + (h / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
            thd = thd + (h / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
        return torch_mod.stack([x, xd, th, thd], dim=-1)

    last_ckpt_t = time.monotonic()
    n_data = S_data.shape[0]
    bsz_bc = min(512, n_data)

    for step in range(step_done, total_steps):
        opt.zero_grad()
        if step < bc_steps:
            idx = torch_mod.randint(0, n_data, (bsz_bc,), device=dev)
            pred = forward_batch(S_data[idx], use_ste=(step >= bc_steps // 2))
            loss = torch_mod.mean((pred - U_data[idx]) ** 2)
        else:
            # Rollout batch: 1 nominal start + 15 perturbed starts inside start box with disturbance
            B = 16
            pert = (torch_mod.rand((B, 4), device=dev) * 2.0 - 1.0) * train_box_r
            pert[0] = 0.0
            st = pert.clone()
            st[:, 2] = st[:, 2] + math.pi
            wall_pen = torch_mod.tensor(0.0, device=dev)
            spread_pen = torch_mod.tensor(0.0, device=dev)
            for _ in range(horizon):
                u_b = forward_batch(st, use_ste=True)
                dist = (torch_mod.rand((B,), device=dev) * 2.0 - 1.0) * phys.delta
                st = step_diff_rk4(st, u_b + dist, n_sub=2)
                wall_pen = wall_pen + torch_mod.mean(torch_mod.relu(st[:, 0].abs() - 0.85 * phys.x_max) ** 2)
                # Tube-contraction regularization: penalize spread around nominal trajectory
                diff = st[1:] - st[0:1]
                spread_pen = spread_pen + torch_mod.mean(diff ** 2)
            # Terminal Lyapunov energy (theta wrapped)
            th_w = torch_mod.atan2(torch_mod.sin(st[:, 2]), torch_mod.cos(st[:, 2]))
            st_w = torch_mod.stack([st[:, 0], st[:, 1], th_w, st[:, 3]], dim=-1)
            v_norm = torch_mod.einsum("bi,ij,bj->b", st_w, P_t, st_w)
            loss = torch_mod.mean(torch_mod.log1p(v_norm)) + 5.0 * (wall_pen / horizon) + 3.0 * (spread_pen / horizon)

        loss.backward()
        torch_mod.nn.utils.clip_grad_norm_(W_params + b_params, 2.0)
        opt.step()
        loss_val = float(loss.item())
        loss_history.append(loss_val)

        if step >= bc_steps and loss_val < best_loss:
            best_loss = loss_val
            best_net = export_net()
        elif step < bc_steps and rollout_steps == 0 and loss_val < best_loss:
            best_loss = loss_val
            best_net = export_net()

        cur_step = step + 1
        if cur_step == total_steps or cur_step % max(1, total_steps // 10) == 0:
            cur_net = export_net()
            sim_ok = _eval_sim_success_rate(cur_net, phys, horizon, train_box_r, n_trials=16, seed=seed + cur_step)
            tube_probe = propagate_tube(
                cur_net, phys, (0.0, 0.0, math.pi, 0.0), (train_box_r,) * 4, horizon,
                mode="zonotope", n_sub=2, max_gens=24,
            )
            sure_val = train_box_r if tube_probe.ok else 0.0
            curve_sim.append([cur_step, round(sim_ok, 4)])
            curve_sure.append([cur_step, round(sure_val, 6)])
            if watch is not None:
                watch.tick(
                    "train bc" if step < bc_steps else "train rollout",
                    cur_step,
                    total_steps,
                    num={
                        "mode": "cartpole",
                        "loss": round(loss_val, 5),
                        "sim_rate": round(sim_ok, 3),
                        "sure_r": round(sure_val, 5),
                    },
                )
                watch.state(
                    "train rollout" if step >= bc_steps else "train bc",
                    cur_step,
                    total_steps,
                    num={
                        "mode": "cartpole",
                        "loss": round(loss_val, 5),
                        "sim_rate": round(sim_ok, 3),
                        "sure_r": round(sure_val, 5),
                        **({"rival_r": round(rival_r_max, 5)} if rival_r_max is not None else {}),
                    },
                    series={
                        "path": [[t, x, th, u] for t, x, th, u in tube_probe.center_path],
                        "curve_sim": curve_sim[-32:],
                        "curve_sure": curve_sure[-32:],
                    },
                    note="cartpole stage 1 training progress",
                )

        now_t = time.monotonic()
        if ckpt_path is not None and (now_t - last_ckpt_t >= ckpt_every_sec or cur_step == total_steps):
            opt_state_json = []
            for p_t in W_params + b_params:
                st_p = opt.state.get(p_t, {})
                if st_p:
                    step_v = st_p["step"].item() if hasattr(st_p["step"], "item") else float(st_p["step"])
                    opt_state_json.append({
                        "step": float(step_v),
                        "exp_avg": st_p["exp_avg"].detach().cpu().tolist(),
                        "exp_avg_sq": st_p["exp_avg_sq"].detach().cpu().tolist(),
                    })
                else:
                    opt_state_json.append(None)
            save_checkpoint_atomic(ckpt_path, {
                "schema": "r9-swing-cart-s1-ckpt/v1",
                "backend": f"torch_{dev.type}",
                "step_done": cur_step,
                "total_steps": total_steps,
                "seed": seed,
                "net": export_net().to_dict(),
                "best_net": best_net.to_dict(),
                "best_loss": best_loss,
                "loss_history": loss_history[-64:],
                "curve_sim": curve_sim[-32:],
                "curve_sure": curve_sure[-32:],
                "opt_state": opt_state_json,
                "torch_rng_state": torch_mod.get_rng_state().tolist(),
            })
            last_ckpt_t = now_t

    q_net = best_net.snap_q411()
    sim_rate = _eval_sim_success_rate(q_net, phys, horizon, train_box_r, n_trials=32, seed=seed + 999)
    return {
        "status": "computed_not_proved",
        "backend": f"torch_{dev.type}",
        "steps_completed": total_steps,
        "param_count": q_net.param_count(),
        "best_loss": best_loss,
        "sim_success_rate": sim_rate,
        "net_sha256": q_net.sha256(),
        "curve_sim": curve_sim[-32:],
        "curve_sure": curve_sure[-32:],
        "rival_r_max_ref": rival_r_max,
        "network": q_net,
    }


def _tupleize_rng_state(obj: Any) -> Any:
    if isinstance(obj, list):
        return tuple(_tupleize_rng_state(x) for x in obj)
    return obj


def _eval_sim_success_rate(
    controller: Any,
    phys: CartPolePhysics,
    horizon: int,
    box_r: float,
    n_trials: int = 16,
    seed: int = 0,
) -> float:
    """Empirical simulation success fraction (explicitly NOT a rigorous tube bound)."""
    rng = random.Random(seed)
    ok = 0
    for t_i in range(n_trials):
        if t_i == 0:
            s = (0.0, 0.0, math.pi, 0.0)
        else:
            s = (
                rng.uniform(-box_r, box_r),
                rng.uniform(-box_r, box_r),
                math.pi + rng.uniform(-box_r, box_r),
                rng.uniform(-box_r, box_r),
            )
        hit = False
        for k in range(horizon):
            u = controller.eval_point(s, step_idx=k)
            d = rng.uniform(-phys.delta, phys.delta)
            s = true_cartpole_step_rk4(s, u, phys, d_const=d, n_sub=2)
            if abs(s[0]) > phys.x_max:
                break
            if lean_cartpole_energy(s) <= LEAN_CONTRACT.cartpole_c:
                hit = True
                break
        if hit:
            ok += 1
    return ok / max(1, n_trials)


# ---------------------------------------------------------------------------
# 10. Live Watch Line Emitter (Round 9 watch_line.py Compatible)
# ---------------------------------------------------------------------------
_WATCH_JOBS = ("ring", "swing", "turn", "engine")
_WATCH_KINDS = ("tick", "state", "end")
_WATCH_ENDS = ("done", "failed", "stopped")
_WATCH_MAX_LINE = 3500
_WATCH_MAX_TEXT = 120
_WATCH_MAX_NUMBERS = 24
_WATCH_MAX_SERIES = 8
_WATCH_MAX_POINTS = 64
_WATCH_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_WATCH_RUN_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,47}$")
_WATCH_PLAN_RE = re.compile(r"^[0-9a-f]{7,40}$")
_WATCH_BAD_TEXT_RE = re.compile(
    r"[/\\@]|://|token|secret|passw|\bkeys?\b|\b(?:passed|proved|confirmed|refuted|verdict|first ever)\b",
    re.I,
)


def _load_external_watch_module() -> Any:
    """Optionally load watch_line.py via env var PHYSPROOF_WATCH_LINE_PY or sys.path without hardcoded paths."""
    env_path = os.environ.get("PHYSPROOF_WATCH_LINE_PY", "").strip()
    if env_path and os.path.isfile(env_path):
        spec = importlib.util.spec_from_file_location("_ext_watch_line", env_path)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    try:
        import watch_line  # type: ignore[import-not-found]
        return watch_line
    except ImportError:
        return None


def _watch_thin(rows: Sequence[Sequence[float]], most: int = _WATCH_MAX_POINTS) -> List[List[float]]:
    n = len(rows)
    if n <= most:
        return [[float(x) if not isinstance(x, int) else x for x in r] for r in rows]
    return [
        [float(x) if not isinstance(x, int) else x for x in rows[round(i * (n - 1) / (most - 1))]]
        for i in range(most)
    ]


def _watch_short(x: float, digits: int = 5) -> float:
    return x if isinstance(x, int) else float(f"{x:.{digits}g}")


def format_watch_line(job: str, kind: str, d: Mapping[str, Any]) -> str:
    """Format and strictly validate a Round 9 watch line matching watch_line.py byte-for-byte rules."""
    ext = _load_external_watch_module()
    if ext is not None and hasattr(ext, "make"):
        return str(ext.make(job, kind, dict(d)))

    if job not in _WATCH_JOBS:
        raise ValueError(f"unknown job {job}")
    if kind not in _WATCH_KINDS:
        raise ValueError(f"unknown kind {kind}")
    if d.get("v") != 1:
        raise ValueError("v is not 1")
    if not isinstance(d.get("run"), str) or not _WATCH_RUN_RE.match(d["run"]):
        raise ValueError("run is missing or odd")
    if not isinstance(d.get("plan"), str) or not _WATCH_PLAN_RE.match(d["plan"]):
        raise ValueError("plan is not the id of a commit")
    for key in ("n", "t", "done", "of"):
        val = d.get(key)
        if not (isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val >= 0):
            raise ValueError(f"{key} is not a number")

    texts: List[Any] = [d.get("part"), d.get("note", "")]
    num = d.get("num", {})
    if not isinstance(num, dict) or len(num) > _WATCH_MAX_NUMBERS:
        raise ValueError("num is no small table")
    for k, v in num.items():
        if not _WATCH_NAME_RE.match(str(k)):
            raise ValueError(f"odd name {k}")
        if isinstance(v, str):
            texts.append(v)
        elif not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)):
            raise ValueError(f"{k} is neither finite number nor text")

    series = d.get("series", {})
    if not isinstance(series, dict) or len(series) > _WATCH_MAX_SERIES:
        raise ValueError("series is no small table")
    for k, rows in series.items():
        if not _WATCH_NAME_RE.match(str(k)):
            raise ValueError(f"odd name {k}")
        if not isinstance(rows, list) or len(rows) > _WATCH_MAX_POINTS:
            raise ValueError(f"{k} has too many points")
        for r in rows:
            if not (isinstance(r, list) and 1 <= len(r) <= 4):
                raise ValueError(f"{k} row has bad length")
            for x in r:
                if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)):
                    raise ValueError(f"{k} has non-finite number")

    for t in texts:
        if not isinstance(t, str) or len(t) > _WATCH_MAX_TEXT:
            raise ValueError("a text is missing or too long")
        if _WATCH_BAD_TEXT_RE.search(t):
            raise ValueError("a text holds a forbidden token or verdict word")

    if kind == "end" and d.get("status") not in _WATCH_ENDS:
        raise ValueError("an end needs a status")
    if kind != "end" and "status" in d:
        raise ValueError("only an end has a status")

    line = f"[WATCH|{job}|{kind}] " + json.dumps(d, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    if len(line) > _WATCH_MAX_LINE:
        raise ValueError(f"{len(line)} characters exceeds {_WATCH_MAX_LINE}")
    return line


class SwingCartWatch:
    """Emit compliant [WATCH|swing|tick|state|end] lines for swing-cart-NN runs."""

    def __init__(
        self,
        run: str = "swing-cart-01",
        plan: str = "ed9ef04f1",
        out: Any = None,
        clock: Callable[[], float] = time.time,
        tick_s: float = 15.0,
        state_s: float = 60.0,
    ) -> None:
        self.job = "swing"
        self.run = run
        self.plan = plan
        self.out = out
        self.clock = clock
        self.tick_s = tick_s
        self.state_s = state_s
        self.n = 0
        self.left_out = 0
        self.last = {"tick": -math.inf, "state": -math.inf}

    def _emit(self, kind: str, part: str, done: float, of: float, **more: Any) -> bool:
        now = self.clock()
        d: Dict[str, Any] = {
            "v": 1,
            "run": self.run,
            "n": self.n + 1,
            "t": int(now),
            "plan": self.plan,
            "part": part,
            "done": done,
            "of": of,
        }
        d.update({k: v for k, v in more.items() if v})
        try:
            line = format_watch_line(self.job, kind, d)
        except (ValueError, TypeError) as exc:
            self.left_out += 1
            if self.left_out <= 3:
                print(f"watch: a line was left out: {exc}", file=sys.stderr, flush=True)
            return False
        self.n += 1
        print(line, file=self.out or sys.stdout, flush=True)
        return True

    def tick(self, part: str, done: float, of: float, num: Optional[Dict[str, Any]] = None, now: bool = False) -> bool:
        t = self.clock()
        if not now and (t - self.last["tick"] < self.tick_s):
            return False
        self.last["tick"] = t
        return self._emit("tick", part, done, of, num=num)

    def state(
        self,
        part: str,
        done: float,
        of: float,
        num: Optional[Dict[str, Any]] = None,
        series: Optional[Dict[str, Sequence[Sequence[float]]]] = None,
        note: str = "",
        now: bool = False,
    ) -> bool:
        t = self.clock()
        if not now and (t - self.last["state"] < self.state_s):
            return False
        self.last["state"] = t
        small = {
            k: [[_watch_short(x) for x in r] for r in _watch_thin(v, _WATCH_MAX_POINTS)]
            for k, v in (series or {}).items()
            if v
        }
        return self._emit("state", part, done, of, num=num, series=small, note=note)

    def end(
        self,
        status: str,
        part: str = "end",
        done: float = 1,
        of: float = 1,
        num: Optional[Dict[str, Any]] = None,
        note: str = "",
    ) -> bool:
        return self._emit("end", part, done, of, num=num, note=note, status=status)


# ---------------------------------------------------------------------------
# 11. End-to-End Stage-1 Orchestrator & CLI (--smoke, --stage1-full, --phase)
# ---------------------------------------------------------------------------
def run_stage1_pipeline(
    *,
    phys: CartPolePhysics,
    phases: Sequence[str],
    grid_shape: Tuple[int, int, int, int],
    n_actions: int,
    dp_rounds: int,
    hidden: Tuple[int, ...],
    bc_steps: int,
    rollout_steps: int,
    horizon: int,
    train_box_r: float,
    rival_trials: int,
    ilqr_iters: int,
    bisect_iters: int,
    seed: int,
    device: str,
    out_dir: Optional[Path],
    ckpt_every_sec: float,
    resume: bool,
    watch: Optional[SwingCartWatch],
    hold_max_cells: int = 512,
    hold_max_depth: int = 10,
) -> Dict[str, Any]:
    """Run requested Stage-1 measurement phases and return structured diagnostics."""
    results: Dict[str, Any] = {
        "schema": "r9-swing-cart-stage1/v1",
        "status": "computed_not_proved",
        "physics": asdict(phys),
        "phases_requested": list(phases),
    }

    # Always run Lean contract & model-mismatch diagnostic first
    mismatch = analyze_lean_handover_mismatch(phys, n_samples=1000 if hold_max_cells <= 128 else 4000, seed=seed)
    results["lean_handover_audit"] = mismatch

    # True-nonlinear upright hold check on BOTH the linear LQR hold law (0 ReLUs) and the shipped 49-weight Lean controller
    K_hold = _solve_upright_dlqr(phys)
    lqr_hold_ctrl = TVLQRController(s_nom=[(0.0, 0.0, 0.0, 0.0)], u_nom=[], gains_K=[], u_max=phys.u_max, hold_gain=K_hold)
    hold_lqr = verify_nonlinear_upright_hold(
        lqr_hold_ctrl, phys, c_hold=60000.0, c_trap=20000.0, max_cells=hold_max_cells, max_depth=hold_max_depth, n_sub=1
    )
    shipped_ctrl = Q411SwingMLP.from_lean_contract(LEAN_CONTRACT)
    hold_shipped = verify_nonlinear_upright_hold(
        shipped_ctrl, phys, c_hold=float(LEAN_CONTRACT.cartpole_c), c_trap=float(LEAN_CONTRACT.c_trap),
        rho_target=0.985, max_cells=hold_max_cells, max_depth=hold_max_depth, n_sub=1,
    )
    results["nonlinear_upright_hold_audit"] = {
        "hold_verified": hold_lqr["hold_verified"] or hold_shipped["hold_verified"],
        "lqr_hold": hold_lqr,
        "shipped_lean_net_hold": hold_shipped,
    }

    dp_res: Optional[Dict[str, Any]] = None
    rival_res: Optional[Dict[str, Any]] = None
    train_res: Optional[Dict[str, Any]] = None

    if "grid" in phases:
        dp_res = run_coarse_grid_dp(
            phys,
            grid_shape=grid_shape,
            n_actions=n_actions,
            max_rounds=dp_rounds,
            device=device,
            watch=watch,
        )
        results["grid_dp"] = {k: v for k, v in dp_res.items() if k not in ("table_states", "table_u")}
        if watch is not None:
            watch.state(
                "grid dp",
                dp_res["rounds_completed"],
                dp_rounds,
                num={
                    "mode": "cartpole",
                    "reachable_pct": round(100.0 * dp_res["reachable_fraction"], 2),
                    "hang_ok": 1 if dp_res["hanging_still_reachable"] else 0,
                },
                series={"map": dp_res["slice_map_bits"]},
                note="coarse 4d grid reachability slice",
                now=True,
            )

    if "rival" in phases:
        rival_res = build_tvlqr_rival(
            phys,
            horizon=horizon,
            tuning_trials=rival_trials,
            ilqr_iters=ilqr_iters,
            bisect_iters=bisect_iters,
        )
        results["rival_tvlqr"] = {
            k: v for k, v in rival_res.items() if k not in ("controller", "best_path")
        }
        if watch is not None:
            watch.state(
                "rival tvlqr",
                rival_res["tuning_trials_run"],
                rival_trials,
                num={
                    "mode": "cartpole",
                    "rival_r_zono": round(rival_res["r_max_zonotope"], 6),
                    "rival_r_box": round(rival_res["r_max_box"], 6),
                    "nom_v_end": round(rival_res["nominal_terminal_v"], 2),
                },
                series={"path": [[t, x, th, u] for t, x, th, u in rival_res["best_path"]]},
                note="classical nominal swing with tvlqr tube",
                now=True,
            )

    if "train" in phases:
        t_states = dp_res["table_states"] if dp_res is not None else []
        t_u = dp_res["table_u"] if dp_res is not None else []
        demo_traj = None
        if rival_res is not None:
            rc: TVLQRController = rival_res["controller"]
            demo_traj = (rc.s_nom, rc.u_nom)
        ckpt_path = (out_dir / "cartpole_stage1_ckpt.json") if out_dir is not None else None
        train_res = train_swingup_network(
            phys,
            table_states=t_states,
            table_u=t_u,
            demo_traj=demo_traj,
            hidden=hidden,
            bc_steps=bc_steps,
            rollout_steps=rollout_steps,
            horizon=horizon,
            train_box_r=train_box_r,
            seed=seed,
            device=device,
            ckpt_path=ckpt_path,
            ckpt_every_sec=ckpt_every_sec,
            resume=resume,
            watch=watch,
            rival_r_max=rival_res["r_max_zonotope"] if rival_res is not None else None,
        )
        results["train_q411"] = {k: v for k, v in train_res.items() if k != "network"}

    if "tube" in phases:
        net_for_tube: Optional[Q411SwingMLP] = train_res["network"] if train_res is not None else None
        if net_for_tube is None:
            net_for_tube = _init_mlp_params_stdlib(hidden, 1, seed, phys.u_max).snap_q411()
        nn_zono = find_max_start_radius(
            net_for_tube, phys, horizon, mode="zonotope", bisect_iters=bisect_iters
        )
        nn_box = find_max_start_radius(
            net_for_tube, phys, horizon, mode="box", bisect_iters=bisect_iters
        )
        results["tube_neural"] = {
            "r_max_zonotope": nn_zono["r_max"],
            "r_max_box": nn_box["r_max"],
            "zonotope_result": {k: v for k, v in nn_zono.items() if k != "best_path"},
            "box_result": {k: v for k, v in nn_box.items() if k != "best_path"},
        }
        if watch is not None:
            watch.state(
                "tube check",
                1,
                1,
                num={
                    "mode": "cartpole",
                    "nn_r_zono": round(nn_zono["r_max"], 6),
                    "nn_r_box": round(nn_box["r_max"], 6),
                    "rival_r_zono": round(rival_res["r_max_zonotope"], 6) if rival_res is not None else 0.0,
                },
                series={
                    "path": [[t, x, th, u] for t, x, th, u in nn_zono["best_path"]],
                    "curve_sim": train_res["curve_sim"] if train_res is not None else [],
                    "curve_sure": train_res["curve_sure"] if train_res is not None else [],
                },
                note="stage 1 sound tube measurement complete",
                now=True,
            )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        save_checkpoint_atomic(out_dir / "stage1_summary.json", results)
        if train_res is not None:
            save_checkpoint_atomic(out_dir / "trained_q411_net.json", train_res["network"].to_dict())
        if rival_res is not None:
            save_checkpoint_atomic(out_dir / "rival_tvlqr.json", rival_res["controller"].to_dict())

    if watch is not None:
        watch.end(
            "done",
            part="stage1 complete",
            done=1,
            of=1,
            num={
                "mode": "cartpole",
                "nn_r_zono": round(results.get("tube_neural", {}).get("r_max_zonotope", 0.0), 6),
                "rival_r_zono": round(results.get("rival_tvlqr", {}).get("r_max_zonotope", 0.0), 6),
            },
            note="stage 1 cartpole run finished",
        )
    return results


def _parse_int_tuple(text: str) -> Tuple[int, ...]:
    return tuple(int(p.strip()) for p in text.split(",") if p.strip())


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="PhysProof R9 SWING CartPole 4D Stage-1 Measurement")
    ap.add_argument("--phase", choices=("all", "grid", "train", "tube", "rival", "audit"), default="all")
    ap.add_argument("--smoke", action="store_true", help="Fast CPU-only end-to-end smoke run (< 5 s)")
    ap.add_argument("--stage1-full", action="store_true", help="Full Colab L4/G4 Stage-1 measurement preset")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda", "stdlib"), default="auto")
    ap.add_argument("--grid-shape", default="15,15,36,21", help="4D coarse DP grid nx,nxd,nth,nthd")
    ap.add_argument("--n-actions", type=int, default=9)
    ap.add_argument("--dp-rounds", type=int, default=160)
    ap.add_argument("--hidden", default="24,24", help="MLP hidden layer widths")
    ap.add_argument("--bc-steps", type=int, default=800)
    ap.add_argument("--rollout-steps", type=int, default=600)
    ap.add_argument("--horizon", type=int, default=96)
    ap.add_argument("--train-box-r", type=float, default=0.01)
    ap.add_argument("--rival-trials", type=int, default=6)
    ap.add_argument("--ilqr-iters", type=int, default=25)
    ap.add_argument("--bisect-iters", type=int, default=12)
    ap.add_argument("--u-max", type=float, default=1.5)
    ap.add_argument("--x-max", type=float, default=2.4)
    ap.add_argument("--delta", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-dir", default="", help="Output directory for summary & checkpoints")
    ap.add_argument("--ckpt-every-sec", type=float, default=1200.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--run-id", default="swing-cart-01")
    ap.add_argument("--plan", default="ed9ef04f1")
    ap.add_argument("--no-watch", action="store_true")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    phys = CartPolePhysics(u_max=args.u_max, x_max=args.x_max, delta=args.delta)
    if args.phase == "all":
        phases = ("grid", "rival", "train", "tube")
    elif args.phase == "audit":
        phases = ()
    else:
        phases = (args.phase,)

    if args.smoke:
        grid_shape = (5, 5, 8, 5)
        dp_rounds = 12
        hidden = (8, 8)
        bc_steps = 8
        rollout_steps = 4
        horizon = 64
        rival_trials = 1
        ilqr_iters = 6
        bisect_iters = 4
        hold_max_cells = 64
        hold_max_depth = 6
        device = "stdlib" if args.device == "auto" else args.device
    elif args.stage1_full:
        grid_shape = _parse_int_tuple(args.grid_shape)
        if len(grid_shape) != 4:
            raise ValueError("--grid-shape must have 4 comma-separated integers")
        dp_rounds = max(args.dp_rounds, 200)
        hidden = _parse_int_tuple(args.hidden)
        bc_steps = max(args.bc_steps, 1200)
        rollout_steps = max(args.rollout_steps, 800)
        horizon = args.horizon
        rival_trials = max(args.rival_trials, 6)
        ilqr_iters = max(args.ilqr_iters, 30)
        bisect_iters = max(args.bisect_iters, 12)
        hold_max_cells = 4096
        hold_max_depth = 18
        device = args.device
    else:
        grid_shape = _parse_int_tuple(args.grid_shape)
        if len(grid_shape) != 4:
            raise ValueError("--grid-shape must have 4 comma-separated integers")
        dp_rounds = args.dp_rounds
        hidden = _parse_int_tuple(args.hidden)
        bc_steps = args.bc_steps
        rollout_steps = args.rollout_steps
        horizon = args.horizon
        rival_trials = args.rival_trials
        ilqr_iters = args.ilqr_iters
        bisect_iters = args.bisect_iters
        hold_max_cells = 512
        hold_max_depth = 10
        device = args.device

    out_dir = Path(args.out_dir) if args.out_dir else None
    watch = None if args.no_watch else SwingCartWatch(run=args.run_id, plan=args.plan)

    res = run_stage1_pipeline(
        phys=phys,
        phases=phases,
        grid_shape=grid_shape,  # type: ignore[arg-type]
        n_actions=args.n_actions,
        dp_rounds=dp_rounds,
        hidden=hidden,
        bc_steps=bc_steps,
        rollout_steps=rollout_steps,
        horizon=horizon,
        train_box_r=args.train_box_r,
        rival_trials=rival_trials,
        ilqr_iters=ilqr_iters,
        bisect_iters=bisect_iters,
        seed=args.seed,
        device=device,
        out_dir=out_dir,
        ckpt_every_sec=args.ckpt_every_sec,
        resume=args.resume,
        watch=watch,
        hold_max_cells=hold_max_cells,
        hold_max_depth=hold_max_depth,
    )
    print(json.dumps({
        "status": res["status"],
        "constant_match_exact": res["lean_handover_audit"]["constant_match_exact"],
        "formal_handover_directly_valid": res["lean_handover_audit"]["upright_basin_mismatch"]["formal_handover_directly_valid"],
        "nonlinear_hold_verified": res["nonlinear_upright_hold_audit"]["hold_verified"],
        "rival_r_max_zonotope": res.get("rival_tvlqr", {}).get("r_max_zonotope"),
        "rival_r_max_box": res.get("rival_tvlqr", {}).get("r_max_box"),
        "nn_r_max_zonotope": res.get("tube_neural", {}).get("r_max_zonotope"),
        "nn_r_max_box": res.get("tube_neural", {}).get("r_max_box"),
    }, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
