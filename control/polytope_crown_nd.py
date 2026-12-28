"""Pure-stdlib N-DOF Polytope CROWN exact integer verifier, Lean 4 emitter, and Verified Metal .pcbm lowering.

Strictly Python >= 3.10 standard library (zero PyTorch, NumPy, or third-party dependencies).
Provides:
  1. Exact arbitrary-DOF outward-rounded `AffN` integer affine arithmetic (`Q_SCALE = 2^20`,
     `Q4.11` neural weight quantum `Q_WEIGHT_STEP = 512 = 1/2048`), matching
     `control/q411_crown.py` and `PhysProof.Targets.NeuralControl.KernelReplay.Dyadic`.
  2. Exact Cholesky-aligned 4D oblique parallelotope (`s = (T / 2^20) z`) certification for
     the nonlinear damped 4D CartPole ZOH dynamics (`x, x_dot, theta, theta_dot`) with
     exact zero-division 4x4 Sylvester SPD checks and exact `Q^6`-integer Lyapunov
     contraction upper bounds (`V(f(s, u(s))) <= rho * V(s) - eta / 2^20`).
  3. Mandatory negative-control verifiers:
       (a) 1-LSB (`-1/2048`) weight and bias tamper rejection on tightest leaf & full tree.
       (b) Passive `u = 0` controller rejection proving the neural policy is essential.
  4. Standalone zero-Mathlib (`import Init` only) Lean 4 certificate text emitter.
  5. Verified Metal `.pcbm` v1 + `VMP1` RV64IM fixed-point ZOH controller lowering
     (100% branchless, zero-loop, zero-heap, Stage-0 VCG+LRAT compliant) with a built-in
     pure-Python RV64IM bit-exact emulator and Stage-0 VCG verifier.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import struct
import zlib
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Exact Q20 / Q4.11 Integer Constants (matching control/q411_crown.py)
# ---------------------------------------------------------------------------
Q_SCALE: int = 1048576        # 2^20 internal AffN resolution
Q_WEIGHT_STEP: int = 512      # 2^9 => exact Q4.11 LSB = 1/2048
Q11_SCALE: int = 2048
Q2: int = Q_SCALE * Q_SCALE
Q3: int = Q2 * Q_SCALE
Q4: int = Q2 * Q2
Q5: int = Q3 * Q2


def ediv_floor(a: int, s: int) -> int:
    """Euclidean floor division matching Lean 4 `Int.ediv` for `s > 0`."""
    if s <= 0:
        raise ValueError(f"ediv_floor divisor must be positive, got {s}")
    return a // s


def ediv_ceil(a: int, s: int) -> int:
    """Euclidean ceiling division matching `Dyadic.lean::edivCeil` for `s > 0`."""
    if s <= 0:
        raise ValueError(f"ediv_ceil divisor must be positive, got {s}")
    return (a + s - 1) // s


def iabs(x: int) -> int:
    return -x if x < 0 else x


def quantize_q4_11(val: float) -> int:
    q11 = int(round(val * Q11_SCALE))
    q11 = max(-32768, min(32767, q11))
    return q11 * Q_WEIGHT_STEP


def is_q4_11_int(w: int) -> bool:
    return (w % Q_WEIGHT_STEP == 0) and (-32768 * Q_WEIGHT_STEP <= w <= 32767 * Q_WEIGHT_STEP)


def to_real(x: int) -> float:
    return x / Q_SCALE


# ---------------------------------------------------------------------------
# Exact Zero-Division 4x4 Integer Linear Algebra (Sylvester SPD Criterion)
# ---------------------------------------------------------------------------
def det2(a00: int, a01: int, a10: int, a11: int) -> int:
    return a00 * a11 - a01 * a10


def det3(m: Sequence[Sequence[int]]) -> int:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def det4(m: Sequence[Sequence[int]]) -> int:
    total = 0
    for c in range(4):
        sub = [[m[r][j] for j in range(4) if j != c] for r in range(1, 4)]
        cof = det3(sub)
        if c % 2 == 1:
            total -= m[0][c] * cof
        else:
            total += m[0][c] * cof
    return total


def is_spd_4x4_int(m: Sequence[Sequence[int]]) -> bool:
    """Exact Sylvester leading-principal-minor SPD test for symmetric 4x4 integer matrices."""
    if len(m) != 4 or any(len(row) != 4 for row in m):
        return False
    for i in range(4):
        for j in range(i + 1, 4):
            if m[i][j] != m[j][i]:
                return False
    if m[0][0] <= 0:
        return False
    if det2(m[0][0], m[0][1], m[1][0], m[1][1]) <= 0:
        return False
    if det3([[m[i][j] for j in range(3)] for i in range(3)]) <= 0:
        return False
    return det4(m) > 0


def is_upper_triangular_pos_diag_4x4(t_mat: Sequence[Sequence[int]]) -> bool:
    """Verify 4x4 matrix is upper-triangular with strictly positive diagonal (det > 0)."""
    if len(t_mat) != 4 or any(len(row) != 4 for row in t_mat):
        return False
    for i in range(4):
        if t_mat[i][i] <= 0:
            return False
        for j in range(i):
            if t_mat[i][j] != 0:
                return False
    return True


# ---------------------------------------------------------------------------
# Arbitrary-DOF Exact Outward-Rounded AffN Arithmetic
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class QBox1:
    lo: int
    hi: int

    def nonempty(self) -> bool:
        return self.lo <= self.hi

    def center(self) -> int:
        return ediv_floor(self.lo + self.hi, 2)

    def radius(self) -> int:
        c = self.center()
        return max(c - self.lo, self.hi - c)

    def subset(self, other: "QBox1") -> bool:
        return other.lo <= self.lo and self.hi <= other.hi


@dataclass(frozen=True)
class QBoxN:
    axes: Tuple[QBox1, ...]

    @property
    def dim(self) -> int:
        return len(self.axes)

    def nonempty(self) -> bool:
        return bool(self.axes) and all(a.nonempty() for a in self.axes)

    def centers(self) -> Tuple[int, ...]:
        return tuple(a.center() for a in self.axes)

    def radii(self) -> Tuple[int, ...]:
        return tuple(a.radius() for a in self.axes)

    def subset(self, other: "QBoxN") -> bool:
        return self.dim == other.dim and all(a.subset(b) for a, b in zip(self.axes, other.axes))

    def split(self, axis: int, mid: int) -> Tuple["QBoxN", "QBoxN"]:
        if not (0 <= axis < self.dim):
            raise ValueError(f"axis {axis} out of range for dim {self.dim}")
        ax = self.axes[axis]
        if not (ax.lo <= mid <= ax.hi):
            raise ValueError(f"split midpoint {mid} outside [{ax.lo}, {ax.hi}]")
        left = list(self.axes)
        right = list(self.axes)
        left[axis] = QBox1(ax.lo, mid)
        right[axis] = QBox1(mid, ax.hi)
        return QBoxN(tuple(left)), QBoxN(tuple(right))


@dataclass(frozen=True)
class AffN:
    """Exact Q20 outward-rounded N-DOF affine form:
       y = c0/Q + sum_k (coeffs[k]/Q)*(d_k/Q) + eps/Q, |d_k| <= r_k, |eps| <= err.
    """
    c0: int
    coeffs: Tuple[int, ...]
    err: int

    @property
    def dim(self) -> int:
        return len(self.coeffs)


def affn_const(dim: int, c: int) -> AffN:
    return AffN(c, (0,) * dim, 0)


def affn_coord(box: QBoxN, axis: int) -> AffN:
    coeffs = tuple(Q_SCALE if k == axis else 0 for k in range(box.dim))
    return AffN(box.axes[axis].center(), coeffs, 0)


def affn_polytope_state(t_mat: Sequence[Sequence[int]], box_z: QBoxN) -> Tuple[AffN, ...]:
    """Map z in box_z to physical state s = (T / Q) z as exact AffN forms."""
    dim = box_z.dim
    cz = box_z.centers()
    out: List[AffN] = []
    for i in range(dim):
        row = t_mat[i]
        num = sum(row[k] * cz[k] for k in range(dim))
        c0 = ediv_floor(num, Q_SCALE)
        err = 0 if (num % Q_SCALE == 0) else 1
        out.append(AffN(c0, tuple(row), err))
    return tuple(out)


def affn_add(a: AffN, b: AffN) -> AffN:
    return AffN(
        a.c0 + b.c0,
        tuple(ca + cb for ca, cb in zip(a.coeffs, b.coeffs)),
        a.err + b.err,
    )


def affn_sub(a: AffN, b: AffN) -> AffN:
    return AffN(
        a.c0 - b.c0,
        tuple(ca - cb for ca, cb in zip(a.coeffs, b.coeffs)),
        a.err + b.err,
    )


def affn_neg(a: AffN) -> AffN:
    return AffN(-a.c0, tuple(-c for c in a.coeffs), a.err)


def affn_add_const(a: AffN, k: int) -> AffN:
    return AffN(a.c0 + k, a.coeffs, a.err)


def affn_lin_radius(radii: Sequence[int], a: AffN) -> int:
    return ediv_ceil(sum(iabs(c) * r for c, r in zip(a.coeffs, radii)), Q_SCALE)


def affn_lower(radii: Sequence[int], a: AffN) -> int:
    return a.c0 - affn_lin_radius(radii, a) - a.err


def affn_upper(radii: Sequence[int], a: AffN) -> int:
    return a.c0 + affn_lin_radius(radii, a) + a.err


def affn_rounding_slack(radii: Sequence[int]) -> int:
    return 1 + sum(ediv_ceil(r, Q_SCALE) for r in radii)


def affn_scale(radii: Sequence[int], k: int, a: AffN) -> AffN:
    return AffN(
        ediv_floor(k * a.c0, Q_SCALE),
        tuple(ediv_floor(k * c, Q_SCALE) for c in a.coeffs),
        ediv_ceil(iabs(k) * a.err, Q_SCALE) + affn_rounding_slack(radii),
    )


def affn_scale_int(k: int, a: AffN) -> AffN:
    return AffN(k * a.c0, tuple(k * c for c in a.coeffs), iabs(k) * a.err)


def affn_dot(radii: Sequence[int], ws: Sequence[int], xs: Sequence[AffN]) -> AffN:
    dim = len(radii)
    if not xs:
        return affn_const(dim, 0)
    s0 = 0
    sc = [0] * dim
    serr = 0
    for w, a in zip(ws, xs):
        s0 += w * a.c0
        for k in range(dim):
            sc[k] += w * a.coeffs[k]
        serr += iabs(w) * a.err
    return AffN(
        ediv_floor(s0, Q_SCALE),
        tuple(ediv_floor(v, Q_SCALE) for v in sc),
        ediv_ceil(serr, Q_SCALE) + affn_rounding_slack(radii),
    )


def affn_mul(radii: Sequence[int], a: AffN, b: AffN) -> AffN:
    c0 = ediv_floor(a.c0 * b.c0, Q_SCALE)
    coeffs = tuple(
        ediv_floor(a.c0 * cb + b.c0 * ca, Q_SCALE)
        for ca, cb in zip(a.coeffs, b.coeffs)
    )
    ma = affn_lin_radius(radii, a)
    mb = affn_lin_radius(radii, b)
    e1 = ediv_ceil(iabs(a.c0) * b.err + iabs(b.c0) * a.err, Q_SCALE)
    e2 = ediv_ceil((ma + a.err) * (mb + b.err), Q_SCALE)
    return AffN(c0, coeffs, e1 + e2 + affn_rounding_slack(radii))


def affn_sq(radii: Sequence[int], a: AffN) -> AffN:
    return affn_mul(radii, a, a)


def affn_relu(radii: Sequence[int], a: AffN) -> AffN:
    lo = affn_lower(radii, a)
    hi = affn_upper(radii, a)
    if 0 <= lo:
        return a
    if hi <= 0:
        return affn_const(a.dim, 0)
    denom = hi - lo
    lam = ediv_floor(hi * Q_SCALE, denom)
    mu = ediv_floor(-(lam * lo), 2 * Q_SCALE)
    r_lo = iabs(lam * lo + Q_SCALE * mu)
    r_zero = iabs(Q_SCALE * mu)
    r_hi = iabs(Q_SCALE * hi - (lam * hi + Q_SCALE * mu))
    e_tri = ediv_ceil(max(r_lo, r_zero, r_hi), Q_SCALE)
    s = affn_scale(radii, lam, a)
    return AffN(s.c0 + mu, s.coeffs, s.err + e_tri)


def affn_clamp(radii: Sequence[int], bound: int, a: AffN) -> AffN:
    lo = affn_lower(radii, a)
    hi = affn_upper(radii, a)
    if -bound <= lo and hi <= bound:
        return a
    shifted_pos = affn_relu(radii, affn_add_const(a, bound))
    neg_shifted = affn_relu(radii, affn_sub(affn_const(a.dim, 2 * bound), shifted_pos))
    return affn_sub(affn_const(a.dim, bound), neg_shifted)


# ---------------------------------------------------------------------------
# 4D CartPole Q4.11 MLP, Nonlinear ZOH Dynamics & Certificate Spec
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MLP4Q411:
    """Single-hidden-layer 4 -> H -> 1 Q4.11 ReLU MLP controller."""
    w1: Tuple[Tuple[int, int, int, int], ...]
    b1: Tuple[int, ...]
    w2: Tuple[int, ...]
    b2: int

    @property
    def hidden_dim(self) -> int:
        return len(self.b1)

    def is_valid_q411(self) -> bool:
        h = len(self.b1)
        if len(self.w1) != h or len(self.w2) != h:
            return False
        for row in self.w1:
            if len(row) != 4 or not all(is_q4_11_int(w) for w in row):
                return False
        if not all(is_q4_11_int(b) for b in self.b1):
            return False
        if not all(is_q4_11_int(w) for w in self.w2):
            return False
        return is_q4_11_int(self.b2)


def eval_mlp4_aff(radii: Sequence[int], ctrl: MLP4Q411, s_aff: Sequence[AffN]) -> AffN:
    if ctrl.hidden_dim == 0:
        return affn_const(len(radii), ctrl.b2)
    h_aff = [
        affn_relu(radii, affn_add_const(affn_dot(radii, row, s_aff), bias))
        for row, bias in zip(ctrl.w1, ctrl.b1)
    ]
    return affn_add_const(affn_dot(radii, ctrl.w2, h_aff), ctrl.b2)


def eval_mlp4_exact_q20(ctrl: MLP4Q411, s_q20: Sequence[int], u_clamp_q20: int = 0) -> int:
    """Exact Q20 integer forward pass matching RV64IM fixed-point lowering bit-for-bit."""
    if len(s_q20) != 4:
        raise ValueError(f"Expected 4D state, got {len(s_q20)}")
    acc_out = 0
    for row, bias, w_out in zip(ctrl.w1, ctrl.b1, ctrl.w2):
        dot = row[0] * s_q20[0] + row[1] * s_q20[1] + row[2] * s_q20[2] + row[3] * s_q20[3]
        pre = (dot >> 20) + bias
        act = pre if pre > 0 else 0
        acc_out += w_out * act
    u = (acc_out >> 20) + ctrl.b2
    if u_clamp_q20 > 0:
        if u < -u_clamp_q20:
            u = -u_clamp_q20
        elif u > u_clamp_q20:
            u = u_clamp_q20
    return u


@dataclass(frozen=True)
class CartPoleZOHParams:
    h: int
    c_th_g: int
    c_th_u: int
    c_th_c: int
    c_th_d: int
    c_x_u: int
    c_x_c: int
    c_x_th: int
    c_x_d: int
    c_sin3: int
    c_cos2: int
    u_clamp: int


def cartpole_zoh_step_aff(
    radii: Sequence[int],
    p: CartPoleZOHParams,
    s: Sequence[AffN],
    u: AffN,
) -> Tuple[AffN, AffN, AffN, AffN]:
    """Exact outward-rounded Aff4 enclosure of the nonlinear damped 4D CartPole ZOH step."""
    x, xd, th, thd = s[0], s[1], s[2], s[3]
    th2 = affn_sq(radii, th)
    th3 = affn_mul(radii, th2, th)
    sin_th = affn_sub(th, affn_scale(radii, p.c_sin3, th3))
    cos_th = affn_sub(affn_const(4, Q_SCALE), affn_scale(radii, p.c_cos2, th2))
    thd2 = affn_sq(radii, thd)
    cent = affn_mul(radii, sin_th, thd2)
    cos_u = affn_mul(radii, cos_th, u)
    cos_cent = affn_mul(radii, cos_th, cent)

    a_th = affn_sub(
        affn_sub(
            affn_sub(affn_scale(radii, p.c_th_g, sin_th), affn_scale(radii, p.c_th_u, cos_u)),
            affn_scale(radii, p.c_th_c, cos_cent),
        ),
        affn_scale(radii, p.c_th_d, thd),
    )
    cos_ath = affn_mul(radii, cos_th, a_th)
    a_x = affn_sub(
        affn_sub(
            affn_add(affn_scale(radii, p.c_x_u, u), affn_scale(radii, p.c_x_c, cent)),
            affn_scale(radii, p.c_x_th, cos_ath),
        ),
        affn_scale(radii, p.c_x_d, xd),
    )
    xd_next = affn_add(xd, affn_scale(radii, p.h, a_x))
    thd_next = affn_add(thd, affn_scale(radii, p.h, a_th))
    x_next = affn_add(x, affn_scale(radii, p.h, xd_next))
    th_next = affn_add(th, affn_scale(radii, p.h, thd_next))
    return (x_next, xd_next, th_next, thd_next)


def cartpole_zoh_step_real(
    p: CartPoleZOHParams, s_real: Sequence[float], u_real: float
) -> Tuple[float, float, float, float]:
    """Reference floating-point evaluation of the exact nonlinear CartPole ZOH dynamics (for soundness tests)."""
    u_bnd = p.u_clamp / Q_SCALE
    u = max(-u_bnd, min(u_bnd, u_real)) if p.u_clamp > 0 else u_real
    x, xd, th, thd = s_real
    sin_th = th - (p.c_sin3 / Q_SCALE) * (th ** 3)
    cos_th = 1.0 - (p.c_cos2 / Q_SCALE) * (th ** 2)
    cent = sin_th * (thd ** 2)
    a_th = (
        (p.c_th_g / Q_SCALE) * sin_th
        - (p.c_th_u / Q_SCALE) * (cos_th * u)
        - (p.c_th_c / Q_SCALE) * (cos_th * cent)
        - (p.c_th_d / Q_SCALE) * thd
    )
    a_x = (
        (p.c_x_u / Q_SCALE) * u
        + (p.c_x_c / Q_SCALE) * cent
        - (p.c_x_th / Q_SCALE) * (cos_th * a_th)
        - (p.c_x_d / Q_SCALE) * xd
    )
    hf = p.h / Q_SCALE
    xd_n = xd + hf * a_x
    thd_n = thd + hf * a_th
    x_n = x + hf * xd_n
    th_n = th + hf * thd_n
    return (x_n, xd_n, th_n, thd_n)


def compute_pz_exact(
    t_mat: Sequence[Sequence[int]], p_mat: Sequence[Sequence[int]]
) -> Tuple[Tuple[int, int, int, int], ...]:
    """Compute exact integer matrix P_z = T^T P T in Q^3 units."""
    pt = [[sum(p_mat[i][k] * t_mat[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
    return tuple(
        tuple(sum(t_mat[k][i] * pt[k][j] for k in range(4)) for j in range(4))
        for i in range(4)
    )


def _box1_min_abs(a: QBox1) -> int:
    if a.lo > 0:
        return a.lo
    if a.hi < 0:
        return -a.hi
    return 0


def quad_lyap_zbox_lower_q20(
    box_z: QBoxN, pz_q3: Sequence[Sequence[int]], lam_min_q20: int = 0
) -> int:
    """Exact Q20 lower bound on V(Tz) over box_z: max of tangent convexity bound and lam_min * ||z_min||^2."""
    cz = box_z.centers()
    rz = box_z.radii()
    pzc = [sum(pz_q3[i][j] * cz[j] for j in range(4)) for i in range(4)]
    c_val = sum(cz[i] * pzc[i] for i in range(4))
    lin = 2 * sum(iabs(pzc[k]) * rz[k] for k in range(4))
    lb_tangent = ediv_floor(c_val - lin, Q4)
    if lam_min_q20 > 0:
        min_sq = sum(_box1_min_abs(a) ** 2 for a in box_z.axes)
        lb_sphere = ediv_floor(lam_min_q20 * min_sq, Q2)
        return max(lb_tangent, lb_sphere)
    return lb_tangent


def quad_lyap_zbox_upper_q20(box_z: QBoxN, pz_q3: Sequence[Sequence[int]]) -> int:
    """Exact Q20 upper bound on V(Tz) over box_z via Gray-code incremental updates across 16 vertices."""
    ax = box_z.axes
    both = [[pz_q3[k][j] + pz_q3[j][k] for j in range(4)] for k in range(4)]
    z = [a.lo for a in ax]
    grad = [sum(b * v for b, v in zip(row, z)) for row in both]
    val_q5 = sum(z[i] * sum(p * v for p, v in zip(pz_q3[i], z)) for i in range(4))
    max_q5 = val_q5
    for step in range(1, 16):
        k = (step & -step).bit_length() - 1
        delta = ax[k].hi - z[k] if z[k] == ax[k].lo else ax[k].lo - z[k]
        val_q5 += delta * grad[k] + delta * delta * pz_q3[k][k]
        z[k] += delta
        bk = both[k]
        grad[0] += delta * bk[0]
        grad[1] += delta * bk[1]
        grad[2] += delta * bk[2]
        grad[3] += delta * bk[3]
        if val_q5 > max_q5:
            max_q5 = val_q5
    return ediv_ceil(max_q5, Q4)


def aff4_quad_diff_upper_q20(
    radii: Sequence[int],
    p_mat: Sequence[Sequence[int]],
    a_vec: Sequence[AffN],
    s_vec: Sequence[AffN],
    rho_q20: int,
) -> int:
    """Exact Q20 upper bound on V(a) - (rho_q20 / Q) * V(s) using exact Q^6 integer algebra."""
    a0 = [a.c0 for a in a_vec]
    s0 = [s.c0 for s in s_vec]
    ja = [a.coeffs for a in a_vec]
    js = [s.coeffs for s in s_vec]
    ea = [a.err for a in a_vec]
    es = [s.err for s in s_vec]

    pa0 = [sum(p_mat[i][j] * a0[j] for j in range(4)) for i in range(4)]
    ps0 = [sum(p_mat[i][j] * s0[j] for j in range(4)) for i in range(4)]

    k0_a = sum(a0[i] * pa0[i] for i in range(4))
    k0_s = sum(s0[i] * ps0[i] for i in range(4))
    k0 = Q3 * k0_a - Q2 * rho_q20 * k0_s

    pja = [[sum(p_mat[i][j] * ja[j][k] for j in range(4)) for k in range(4)] for i in range(4)]
    pjs = [[sum(p_mat[i][j] * js[j][k] for j in range(4)) for k in range(4)] for i in range(4)]

    b_lin = 0
    for k in range(4):
        la = sum(a0[i] * pja[i][k] for i in range(4))
        ls = sum(s0[i] * pjs[i][k] for i in range(4))
        kk = 2 * Q2 * la - 2 * Q_SCALE * rho_q20 * ls
        b_lin += iabs(kk) * radii[k]

    m_mat = [[0] * 4 for _ in range(4)]
    for k in range(4):
        for l in range(k, 4):
            ma = sum(ja[i][k] * pja[i][l] for i in range(4))
            ms = sum(js[i][k] * pjs[i][l] for i in range(4))
            val = Q_SCALE * ma - rho_q20 * ms
            m_mat[k][l] = val
            m_mat[l][k] = val

    neg_m = [[-m_mat[i][j] for j in range(4)] for i in range(4)]
    if is_spd_4x4_int(neg_m):
        b_quad = 0
    else:
        b_quad = 0
        for k in range(4):
            if m_mat[k][k] > 0:
                b_quad += m_mat[k][k] * radii[k] * radii[k]
            for l in range(k + 1, 4):
                b_quad += 2 * iabs(m_mat[k][l]) * radii[k] * radii[l]

    b_err = 0
    for j in range(4):
        if ea[j] > 0:
            wj = iabs(Q_SCALE * pa0[j]) + sum(iabs(pja[j][k]) * radii[k] for k in range(4))
            b_err += 2 * Q2 * wj * ea[j]
    for i in range(4):
        if ea[i] > 0:
            for j in range(4):
                if ea[j] > 0:
                    b_err += Q3 * iabs(p_mat[i][j]) * ea[i] * ea[j]

    if rho_q20 > 0:
        for j in range(4):
            if es[j] > 0:
                wj = iabs(Q_SCALE * ps0[j]) + sum(iabs(pjs[j][k]) * radii[k] for k in range(4))
                b_err += 2 * Q_SCALE * rho_q20 * wj * es[j]
        for i in range(4):
            if es[i] > 0:
                for j in range(4):
                    if es[j] > 0:
                        b_err += Q2 * rho_q20 * iabs(p_mat[i][j]) * es[i] * es[j]

    return ediv_ceil(k0 + b_lin + b_quad + b_err, Q5)


@dataclass(frozen=True)
class CartPoleCertSpec:
    params: CartPoleZOHParams
    p_mat: Tuple[Tuple[int, int, int, int], ...]
    t_mat: Tuple[Tuple[int, int, int, int], ...]
    lam_min_q20: int
    controller: MLP4Q411
    domain_z: QBoxN
    ball_z: QBoxN
    sublevel_c: int
    c_trap: int
    rho_q20: int
    eta_q20: int

    def pz_q3(self) -> Tuple[Tuple[int, int, int, int], ...]:
        return compute_pz_exact(self.t_mat, self.p_mat)

    def canonical_sha256(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class PolytopeTreeNode:
    kind: str  # "insideBall" | "outsideSublevel" | "decrease" | "split"
    axis: int = -1
    mid: int = 0
    left: Optional["PolytopeTreeNode"] = None
    right: Optional["PolytopeTreeNode"] = None

    def leaf_count(self) -> int:
        if self.kind == "split":
            assert self.left is not None and self.right is not None
            return self.left.leaf_count() + self.right.leaf_count()
        return 1

    def depth(self) -> int:
        if self.kind == "split":
            assert self.left is not None and self.right is not None
            return 1 + max(self.left.depth(), self.right.depth())
        return 0

    def counts_by_kind(self) -> Dict[str, int]:
        if self.kind == "split":
            assert self.left is not None and self.right is not None
            a = self.left.counts_by_kind()
            for k, v in self.right.counts_by_kind().items():
                a[k] = a.get(k, 0) + v
            return a
        return {self.kind: 1}


def tree_from_dict(d: Dict[str, Any]) -> PolytopeTreeNode:
    k = str(d["kind"])
    if k == "split":
        return PolytopeTreeNode(
            kind="split",
            axis=int(d["axis"]),
            mid=int(d["mid"]),
            left=tree_from_dict(d["left"]),
            right=tree_from_dict(d["right"]),
        )
    return PolytopeTreeNode(kind=k)


def spec_from_payload(payload: Dict[str, Any]) -> Tuple[CartPoleCertSpec, PolytopeTreeNode, List[Tuple[int, int, int]]]:
    p = CartPoleZOHParams(**{k: int(v) for k, v in payload["params"].items()})
    p_mat = tuple(tuple(int(x) for x in row) for row in payload["P_q20"])
    t_mat = tuple(tuple(int(x) for x in row) for row in payload["T_q20"])
    c = payload["controller"]
    ctrl = MLP4Q411(
        w1=tuple(tuple(int(x) for x in row) for row in c["w1"]),
        b1=tuple(int(x) for x in c["b1"]),
        w2=tuple(int(x) for x in c["w2"]),
        b2=int(c["b2"]),
    )
    dom = QBoxN(tuple(QBox1(int(a[0]), int(a[1])) for a in payload["domain_z"]))
    ball = QBoxN(tuple(QBox1(int(a[0]), int(a[1])) for a in payload["ball_z"]))
    spec = CartPoleCertSpec(
        params=p,
        p_mat=p_mat,
        t_mat=t_mat,
        lam_min_q20=int(payload["lam_min_q20"]),
        controller=ctrl,
        domain_z=dom,
        ball_z=ball,
        sublevel_c=int(payload["sublevel_c_q20"]),
        c_trap=int(payload["c_trap_q20"]),
        rho_q20=int(payload["rho_q20"]),
        eta_q20=int(payload["eta_q20"]),
    )
    tree = tree_from_dict(payload["tree"])
    tight_path = [(int(a), int(side), int(mid)) for a, side, mid in payload["tightest_path"]]
    return spec, tree, tight_path


# ---------------------------------------------------------------------------
# Zero-Float-Trust Exact Integer Certificate Verifiers
# ---------------------------------------------------------------------------
def check_spec_valid(spec: CartPoleCertSpec) -> bool:
    """Verify SPD Lyapunov, invertible parallelotope basis T, Omega_c subset T(domain_z), and Q4.11 weights."""
    if spec.domain_z.dim != 4 or spec.ball_z.dim != 4:
        return False
    if not (spec.domain_z.nonempty() and spec.ball_z.nonempty() and spec.ball_z.subset(spec.domain_z)):
        return False
    if not (0 < spec.eta_q20 and 0 < spec.c_trap <= spec.sublevel_c and 0 < spec.rho_q20 < Q_SCALE):
        return False
    if not (0 < spec.lam_min_q20 and spec.controller.is_valid_q411()):
        return False
    if not is_spd_4x4_int(spec.p_mat):
        return False
    if not is_upper_triangular_pos_diag_4x4(spec.t_mat):
        return False
    pz = spec.pz_q3()
    if not is_spd_4x4_int(pz):
        return False
    pz_shifted = [
        [pz[i][j] - (Q2 * spec.lam_min_q20 if i == j else 0) for j in range(4)]
        for i in range(4)
    ]
    if not is_spd_4x4_int(pz_shifted):
        return False
    # Prove Omega_c subset T(domain_z): for every axis k, c / Q < (lam_min / Q) * (min(|lo|, |hi|) / Q)^2
    for ax in spec.domain_z.axes:
        if not (ax.lo < 0 < ax.hi):
            return False
        z_min = min(-ax.lo, ax.hi)
        if not (spec.sublevel_c * Q_SCALE < spec.lam_min_q20 * ((z_min * z_min) // Q_SCALE)):
            return False
    return True


def eval_box_exact(
    spec: CartPoleCertSpec, box_z: QBoxN, pz_q3: Optional[Sequence[Sequence[int]]] = None
) -> Tuple[bool, bool, int]:
    """Return (outside_sublevel, decrease_ok, dv_upper_q20) using exact integer Aff4."""
    if not box_z.nonempty():
        return (False, False, 10**18)
    pz = spec.pz_q3() if pz_q3 is None else pz_q3
    v_lo = quad_lyap_zbox_lower_q20(box_z, pz, spec.lam_min_q20)
    if spec.sublevel_c < v_lo:
        return (True, False, -spec.eta_q20 - 1)
    r = box_z.radii()
    s_aff = affn_polytope_state(spec.t_mat, box_z)
    u_raw = eval_mlp4_aff(r, spec.controller, s_aff)
    u_aff = affn_clamp(r, spec.params.u_clamp, u_raw) if spec.params.u_clamp > 0 else u_raw
    s_next = cartpole_zoh_step_aff(r, spec.params, s_aff, u_aff)
    dv_up = aff4_quad_diff_upper_q20(r, spec.p_mat, s_next, s_aff, spec.rho_q20)
    ok = (0 < v_lo) and (dv_up <= -spec.eta_q20)
    return (False, ok, dv_up)


def check_ball_trap(spec: CartPoleCertSpec) -> Tuple[bool, int, int]:
    """Verify inner trap polytope B_r = T(ball_z) satisfies V(s) <= c_trap and V(f(s,u(s))) <= c_trap."""
    pz = spec.pz_q3()
    v_cur_up = quad_lyap_zbox_upper_q20(spec.ball_z, pz)
    r = spec.ball_z.radii()
    s_aff = affn_polytope_state(spec.t_mat, spec.ball_z)
    u_raw = eval_mlp4_aff(r, spec.controller, s_aff)
    u_aff = affn_clamp(r, spec.params.u_clamp, u_raw) if spec.params.u_clamp > 0 else u_raw
    s_next = cartpole_zoh_step_aff(r, spec.params, s_aff, u_aff)
    v_nxt_up = aff4_quad_diff_upper_q20(r, spec.p_mat, s_next, s_aff, 0)
    ok = (spec.c_trap <= spec.sublevel_c) and (v_cur_up <= spec.c_trap) and (v_nxt_up <= spec.c_trap)
    return ok, v_cur_up, v_nxt_up


def verify_tree_exact(spec: CartPoleCertSpec, tree: PolytopeTreeNode) -> bool:
    """Independently replay and certify 100% of leaves in exact zero-float-trust integer Aff4."""
    pz = spec.pz_q3()

    def walk(b: QBoxN, node: PolytopeTreeNode) -> bool:
        if node.kind == "insideBall":
            return b.nonempty() and b.subset(spec.ball_z)
        if node.kind == "outsideSublevel":
            out, _, _ = eval_box_exact(spec, b, pz)
            return out
        if node.kind == "decrease":
            _, ok, _ = eval_box_exact(spec, b, pz)
            return ok
        if node.kind == "split":
            if node.left is None or node.right is None or not (0 <= node.axis < 4):
                return False
            ax = b.axes[node.axis]
            if not (ax.lo <= node.mid <= ax.hi):
                return False
            lb, rb = b.split(node.axis, node.mid)
            return walk(lb, node.left) and walk(rb, node.right)
        return False

    return walk(spec.domain_z, tree)


def follow_path_nd(domain: QBoxN, path: Sequence[Tuple[int, int, int]]) -> Optional[QBoxN]:
    """Follow split path [(axis, side 0=left|1=right, mid), ...] from domain to leaf box."""
    cur = domain
    for axis, side, mid in path:
        if not (0 <= axis < cur.dim) or side not in (0, 1):
            return None
        ax = cur.axes[axis]
        if not (ax.lo <= mid <= ax.hi):
            return None
        lb, rb = cur.split(axis, mid)
        cur = lb if side == 0 else rb
    return cur


def check_leaf_path(spec: CartPoleCertSpec, path: Sequence[Tuple[int, int, int]]) -> bool:
    leaf_box = follow_path_nd(spec.domain_z, path)
    if leaf_box is None:
        return False
    _, ok, _ = eval_box_exact(spec, leaf_box)
    return ok


def audit_negative_controls(
    spec: CartPoleCertSpec,
    tree: PolytopeTreeNode,
    tightest_path: Sequence[Tuple[int, int, int]],
) -> Dict[str, Any]:
    """Run mandatory 1-LSB (-1/2048) tamper and passive u=0 negative controls."""
    pz = spec.pz_q3()
    tight_box = follow_path_nd(spec.domain_z, tightest_path)
    if tight_box is None:
        raise ValueError("tightest_path does not resolve inside domain_z")
    _, clean_ok, clean_dv = eval_box_exact(spec, tight_box, pz)

    # 1. 1-LSB bias tamper (-1/2048 = -Q_WEIGHT_STEP and +Q_WEIGHT_STEP)
    spec_bias_m = copy.deepcopy(spec)
    object.__setattr__(
        spec_bias_m,
        "controller",
        MLP4Q411(spec.controller.w1, spec.controller.b1, spec.controller.w2, spec.controller.b2 - Q_WEIGHT_STEP),
    )
    spec_bias_p = copy.deepcopy(spec)
    object.__setattr__(
        spec_bias_p,
        "controller",
        MLP4Q411(spec.controller.w1, spec.controller.b1, spec.controller.w2, spec.controller.b2 + Q_WEIGHT_STEP),
    )
    _, bm_leaf_ok, bm_leaf_dv = eval_box_exact(spec_bias_m, tight_box, pz)
    _, bp_leaf_ok, bp_leaf_dv = eval_box_exact(spec_bias_p, tight_box, pz)
    bm_tree_ok = verify_tree_exact(spec_bias_m, tree)
    bp_tree_ok = verify_tree_exact(spec_bias_p, tree)

    # 2. 1-LSB output weight tamper (-1/2048) on each neuron against tightest leaf and tree
    w_minus_leaf_rejected = 0
    w_minus_tree_rejected = 0
    for idx in range(spec.controller.hidden_dim):
        w2_list = list(spec.controller.w2)
        w2_list[idx] -= Q_WEIGHT_STEP
        spec_wm = copy.deepcopy(spec)
        object.__setattr__(
            spec_wm,
            "controller",
            MLP4Q411(spec.controller.w1, spec.controller.b1, tuple(w2_list), spec.controller.b2),
        )
        _, wm_leaf_ok, _ = eval_box_exact(spec_wm, tight_box, pz)
        if not wm_leaf_ok:
            w_minus_leaf_rejected += 1
        if not verify_tree_exact(spec_wm, tree):
            w_minus_tree_rejected += 1

    # 3. Passive u = 0 negative control
    spec_passive = copy.deepcopy(spec)
    object.__setattr__(spec_passive, "controller", MLP4Q411((), (), (), 0))
    _, passive_leaf_ok, passive_leaf_dv = eval_box_exact(spec_passive, tight_box, pz)
    passive_tree_ok = verify_tree_exact(spec_passive, tree)

    return {
        "clean_tightest_ok": clean_ok,
        "clean_tightest_dv_q20": clean_dv,
        "bias_1lsb_minus_leaf_rejected": not bm_leaf_ok,
        "bias_1lsb_minus_leaf_dv_q20": bm_leaf_dv,
        "bias_1lsb_plus_leaf_rejected": not bp_leaf_ok,
        "bias_1lsb_plus_leaf_dv_q20": bp_leaf_dv,
        "bias_1lsb_minus_tree_rejected": not bm_tree_ok,
        "bias_1lsb_plus_tree_rejected": not bp_tree_ok,
        "weight_1lsb_minus_leaf_rejected": w_minus_leaf_rejected,
        "weight_1lsb_minus_tree_rejected": w_minus_tree_rejected,
        "hidden_dim": spec.controller.hidden_dim,
        "passive_u0_leaf_rejected": not passive_leaf_ok,
        "passive_u0_leaf_dv_q20": passive_leaf_dv,
        "passive_u0_tree_rejected": not passive_tree_ok,
    }


# ---------------------------------------------------------------------------
# Zero-Mathlib Lean 4 Certificate Emitter (`import Init` only)
# ---------------------------------------------------------------------------
def _fmt_lean_int(n: int) -> str:
    return f"({n})" if n < 0 else str(n)


def _fmt_lean_qbox1(b: QBox1) -> str:
    return f"⟨{_fmt_lean_int(b.lo)}, {_fmt_lean_int(b.hi)}⟩"


def _fmt_lean_qbox4(b: QBoxN) -> str:
    return "⟨" + ", ".join(_fmt_lean_qbox1(a) for a in b.axes) + "⟩"


def _fmt_lean_tree4(node: PolytopeTreeNode, indent: int = 2) -> str:
    sp = " " * indent
    if node.kind != "split":
        return f"{sp}.{node.kind}"
    assert node.left is not None and node.right is not None
    if node.left.kind != "split" and node.right.kind != "split":
        line = f"{sp}.split {node.axis} {_fmt_lean_int(node.mid)} .{node.left.kind} .{node.right.kind}"
        if len(line) <= 104:
            return line
    nxt = min(indent + 2, 24)
    l_str = _fmt_lean_tree4(node.left, nxt).lstrip()
    r_str = _fmt_lean_tree4(node.right, nxt).lstrip()
    return f"{sp}.split {node.axis} {_fmt_lean_int(node.mid)}\n{' ' * nxt}({l_str})\n{' ' * nxt}({r_str})"


def emit_lean4_cartpole_cert(
    spec: CartPoleCertSpec,
    tree: PolytopeTreeNode,
    tightest_path: Sequence[Tuple[int, int, int]],
) -> str:
    """Emit standalone zero-Mathlib (`import Init` only) Lean 4 certificate module.

    The Lean theorems cover the spec, the ball trap, the tightest leaf and the leaf count, not every
    leaf: the whole tree is replayed only by `verify_tree_exact` here.
    Fails closed if exact integer verification or negative controls fail before emission.
    """
    if not check_spec_valid(spec):
        raise ValueError("Refusing to emit Lean 4 cert: check_spec_valid failed")
    trap_ok, _, _ = check_ball_trap(spec)
    if not trap_ok:
        raise ValueError("Refusing to emit Lean 4 cert: check_ball_trap failed")
    if not verify_tree_exact(spec, tree):
        raise ValueError("Refusing to emit Lean 4 cert: verify_tree_exact failed")
    if not check_leaf_path(spec, tightest_path):
        raise ValueError("Refusing to emit Lean 4 cert: tightest_path failed check_leaf_path")

    neg = audit_negative_controls(spec, tree, tightest_path)
    if not neg["passive_u0_leaf_rejected"] or not neg["passive_u0_tree_rejected"]:
        raise ValueError("Refusing to emit Lean 4 cert: passive u=0 was not rejected")
    if not (neg["bias_1lsb_minus_tree_rejected"] or neg["bias_1lsb_plus_tree_rejected"]):
        raise ValueError("Refusing to emit Lean 4 cert: 1-LSB bias tamper was not rejected")

    tamper_sign = "-" if neg["bias_1lsb_minus_leaf_rejected"] else (
        "+" if neg["bias_1lsb_plus_leaf_rejected"] else "-"
    )
    tamper_leaf_holds = (
        neg["bias_1lsb_minus_leaf_rejected"] if tamper_sign == "-" else neg["bias_1lsb_plus_leaf_rejected"]
    )

    p = spec.params
    c = spec.controller
    w1_rows = ",\n    ".join(
        "[" + ", ".join(_fmt_lean_int(x) for x in row) + "]" for row in c.w1
    )
    b1_str = "[" + ", ".join(_fmt_lean_int(x) for x in c.b1) + "]"
    w2_str = "[" + ", ".join(_fmt_lean_int(x) for x in c.w2) + "]"
    p_rows = ",\n    ".join("[" + ", ".join(_fmt_lean_int(x) for x in row) + "]" for row in spec.p_mat)
    t_rows = ",\n    ".join("[" + ", ".join(_fmt_lean_int(x) for x in row) + "]" for row in spec.t_mat)
    path_str = ",\n    ".join(
        f"⟨{axis}, {side}, {_fmt_lean_int(mid)}⟩" for axis, side, mid in tightest_path
    )
    tree_str = _fmt_lean_tree4(tree, indent=2)
    tamper_thm = (
        f"theorem cartpole_1lsb_tamper_rejected :\n"
        f"    checkLeafPath4 cartpoleTampered1LSBSpec cartpoleTightestPath = false := by\n"
        f"  decide"
        if tamper_leaf_holds
        else (
            f"theorem cartpole_1lsb_tamper_tree_rejected :\n"
            f"    checkCertTree4 cartpoleTampered1LSBSpec cartpoleSpec.domainZ cartpoleCertTree = false := by\n"
            f"  decide"
        )
    )

    return f"""import Init

/-! Track 2 Lane 1 — 4D Nonlinear CartPole Q4.11 Polytope CROWN Certificate.
Zero Mathlib dependencies (`import Init` only). Exact `Q20 = 2^20` outward-rounded `Aff4`
arithmetic over oblique Cholesky parallelotopes `s = (T / 2^20) z`.
Lean checks the spec, the ball trap, the tightest leaf and the leaf count. No theorem below states
that `checkCertTree4` accepts the tree: the whole tree was replayed only in Python
(`control/polytope_crown_nd.py`). -/

namespace PhysProof.NeuralControl.CartPole4DCert

def qScale : Int := {Q_SCALE}
def qWeightStep : Int := {Q_WEIGHT_STEP}
def qScale2 : Int := qScale * qScale
def qScale3 : Int := qScale2 * qScale
def qScale4 : Int := qScale2 * qScale2
def qScale5 : Int := qScale3 * qScale2

def edivFloor (a s : Int) : Int := Int.ediv a s
def edivCeil (a s : Int) : Int := Int.ediv (a + s - 1) s
def iabs (x : Int) : Int := if x < 0 then -x else x

structure QBox1 where
  lo : Int
  hi : Int
  deriving DecidableEq, Repr

def QBox1.nonempty (b : QBox1) : Bool := b.lo <= b.hi
def QBox1.center (b : QBox1) : Int := edivFloor (b.lo + b.hi) 2
def QBox1.radius (b : QBox1) : Int :=
  let c := b.center
  max (c - b.lo) (b.hi - c)
def QBox1.subset (a b : QBox1) : Bool := b.lo <= a.lo && a.hi <= b.hi

def QBox1.minAbs (b : QBox1) : Int :=
  if 0 < b.lo then b.lo else if b.hi < 0 then -b.hi else 0

structure QBox4 where
  b0 : QBox1
  b1 : QBox1
  b2 : QBox1
  b3 : QBox1
  deriving DecidableEq, Repr

def QBox4.nonempty (b : QBox4) : Bool :=
  b.b0.nonempty && b.b1.nonempty && b.b2.nonempty && b.b3.nonempty

def QBox4.subset (a b : QBox4) : Bool :=
  a.b0.subset b.b0 && a.b1.subset b.b1 && a.b2.subset b.b2 && a.b3.subset b.b3

def QBox4.split (b : QBox4) (axis : Nat) (mid : Int) : Option (QBox4 × QBox4) :=
  match axis with
  | 0 => if b.b0.lo <= mid && mid <= b.b0.hi then
           some (⟨⟨b.b0.lo, mid⟩, b.b1, b.b2, b.b3⟩, ⟨⟨mid, b.b0.hi⟩, b.b1, b.b2, b.b3⟩)
         else none
  | 1 => if b.b1.lo <= mid && mid <= b.b1.hi then
           some (⟨b.b0, ⟨b.b1.lo, mid⟩, b.b2, b.b3⟩, ⟨b.b0, ⟨mid, b.b1.hi⟩, b.b2, b.b3⟩)
         else none
  | 2 => if b.b2.lo <= mid && mid <= b.b2.hi then
           some (⟨b.b0, b.b1, ⟨b.b2.lo, mid⟩, b.b3⟩, ⟨b.b0, b.b1, ⟨mid, b.b2.hi⟩, b.b3⟩)
         else none
  | 3 => if b.b3.lo <= mid && mid <= b.b3.hi then
           some (⟨b.b0, b.b1, b.b2, ⟨b.b3.lo, mid⟩⟩, ⟨b.b0, b.b1, b.b2, ⟨mid, b.b3.hi⟩⟩)
         else none
  | _ => none

structure Aff4 where
  c0 : Int
  c1 : Int
  c2 : Int
  c3 : Int
  c4 : Int
  err : Int
  deriving DecidableEq, Repr

def aff4Const (c : Int) : Aff4 := ⟨c, 0, 0, 0, 0, 0⟩
def aff4Add (a b : Aff4) : Aff4 :=
  ⟨a.c0 + b.c0, a.c1 + b.c1, a.c2 + b.c2, a.c3 + b.c3, a.c4 + b.c4, a.err + b.err⟩
def aff4Sub (a b : Aff4) : Aff4 :=
  ⟨a.c0 - b.c0, a.c1 - b.c1, a.c2 - b.c2, a.c3 - b.c3, a.c4 - b.c4, a.err + b.err⟩
def aff4AddConst (a : Aff4) (k : Int) : Aff4 := ⟨a.c0 + k, a.c1, a.c2, a.c3, a.c4, a.err⟩

def aff4LinRadius (r0 r1 r2 r3 : Int) (a : Aff4) : Int :=
  edivCeil (iabs a.c1 * r0 + iabs a.c2 * r1 + iabs a.c3 * r2 + iabs a.c4 * r3) qScale

def aff4Lower (r0 r1 r2 r3 : Int) (a : Aff4) : Int :=
  a.c0 - aff4LinRadius r0 r1 r2 r3 a - a.err

def aff4Upper (r0 r1 r2 r3 : Int) (a : Aff4) : Int :=
  a.c0 + aff4LinRadius r0 r1 r2 r3 a + a.err

def aff4RoundingSlack (r0 r1 r2 r3 : Int) : Int :=
  1 + edivCeil r0 qScale + edivCeil r1 qScale + edivCeil r2 qScale + edivCeil r3 qScale

def aff4Scale (r0 r1 r2 r3 k : Int) (a : Aff4) : Aff4 :=
  ⟨edivFloor (k * a.c0) qScale,
   edivFloor (k * a.c1) qScale,
   edivFloor (k * a.c2) qScale,
   edivFloor (k * a.c3) qScale,
   edivFloor (k * a.c4) qScale,
   edivCeil (iabs k * a.err) qScale + aff4RoundingSlack r0 r1 r2 r3⟩

def aff4Mul (r0 r1 r2 r3 : Int) (a b : Aff4) : Aff4 :=
  let c0 := edivFloor (a.c0 * b.c0) qScale
  let c1 := edivFloor (a.c0 * b.c1 + b.c0 * a.c1) qScale
  let c2 := edivFloor (a.c0 * b.c2 + b.c0 * a.c2) qScale
  let c3 := edivFloor (a.c0 * b.c3 + b.c0 * a.c3) qScale
  let c4 := edivFloor (a.c0 * b.c4 + b.c0 * a.c4) qScale
  let ma := aff4LinRadius r0 r1 r2 r3 a
  let mb := aff4LinRadius r0 r1 r2 r3 b
  let e1 := edivCeil (iabs a.c0 * b.err + iabs b.c0 * a.err) qScale
  let e2 := edivCeil ((ma + a.err) * (mb + b.err)) qScale
  ⟨c0, c1, c2, c3, c4, e1 + e2 + aff4RoundingSlack r0 r1 r2 r3⟩

def aff4ReLU (r0 r1 r2 r3 : Int) (a : Aff4) : Aff4 :=
  let lo := aff4Lower r0 r1 r2 r3 a
  let hi := aff4Upper r0 r1 r2 r3 a
  if 0 <= lo then a
  else if hi <= 0 then aff4Const 0
  else
    let denom := hi - lo
    let lam := edivFloor (hi * qScale) denom
    let mu := edivFloor (-(lam * lo)) (2 * qScale)
    let rLo := iabs (lam * lo + qScale * mu)
    let rZero := iabs (qScale * mu)
    let rHi := iabs (qScale * hi - (lam * hi + qScale * mu))
    let eTri := edivCeil (max rLo (max rZero rHi)) qScale
    let s := aff4Scale r0 r1 r2 r3 lam a
    ⟨s.c0 + mu, s.c1, s.c2, s.c3, s.c4, s.err + eTri⟩

def aff4Clamp (r0 r1 r2 r3 bound : Int) (a : Aff4) : Aff4 :=
  let lo := aff4Lower r0 r1 r2 r3 a
  let hi := aff4Upper r0 r1 r2 r3 a
  if -bound <= lo && hi <= bound then a
  else
    let shiftedPos := aff4ReLU r0 r1 r2 r3 (aff4AddConst a bound)
    let negShifted := aff4ReLU r0 r1 r2 r3 (aff4Sub (aff4Const (2 * bound)) shiftedPos)
    aff4Sub (aff4Const bound) negShifted

def aff4Dot (r0 r1 r2 r3 : Int) (ws : List Int) (xs : List Aff4) : Aff4 :=
  let rec go (ws : List Int) (xs : List Aff4) (s0 s1 s2 s3 s4 serr : Int) : Aff4 :=
    match ws, xs with
    | w :: wr, a :: xr =>
      go wr xr (s0 + w * a.c0) (s1 + w * a.c1) (s2 + w * a.c2) (s3 + w * a.c3)
        (s4 + w * a.c4) (serr + iabs w * a.err)
    | _, _ =>
      ⟨edivFloor s0 qScale, edivFloor s1 qScale, edivFloor s2 qScale,
       edivFloor s3 qScale, edivFloor s4 qScale,
       edivCeil serr qScale + aff4RoundingSlack r0 r1 r2 r3⟩
  go ws xs 0 0 0 0 0 0

structure CartPoleZOHParams where
  h : Int
  cThG : Int
  cThU : Int
  cThC : Int
  cThD : Int
  cXU : Int
  cXC : Int
  cXTh : Int
  cXD : Int
  cSin3 : Int
  cCos2 : Int
  uClamp : Int
  deriving DecidableEq, Repr

structure MLP4Q411 where
  w1 : List (List Int)
  b1 : List Int
  w2 : List Int
  b2 : Int
  deriving DecidableEq, Repr

structure CartPoleCertSpec where
  params : CartPoleZOHParams
  pMat : List (List Int)
  tMat : List (List Int)
  lamMinQ20 : Int
  controller : MLP4Q411
  domainZ : QBox4
  ballZ : QBox4
  sublevelC : Int
  cTrap : Int
  rhoQ20 : Int
  etaQ20 : Int
  deriving DecidableEq, Repr

structure SplitStep4 where
  axis : Nat
  side : Nat
  mid : Int
  deriving DecidableEq, Repr

inductive CertTree4 where
  | insideBall
  | outsideSublevel
  | decrease
  | split (axis : Nat) (mid : Int) (left right : CertTree4)
  deriving DecidableEq, Repr

def CertTree4.leafCount : CertTree4 -> Nat
  | .split _ _ l r => l.leafCount + r.leafCount
  | _ => 1

def matAt (m : List (List Int)) (i j : Nat) : Int :=
  match m[i]? with
  | some row => row[j]?.getD 0
  | none => 0

def det2 (a00 a01 a10 a11 : Int) : Int := a00 * a11 - a01 * a10

def det3 (a00 a01 a02 a10 a11 a12 a20 a21 a22 : Int) : Int :=
  a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20)

def det4 (m : List (List Int)) : Int :=
  let g := matAt m
  g 0 0 * det3 (g 1 1) (g 1 2) (g 1 3) (g 2 1) (g 2 2) (g 2 3) (g 3 1) (g 3 2) (g 3 3)
  - g 0 1 * det3 (g 1 0) (g 1 2) (g 1 3) (g 2 0) (g 2 2) (g 2 3) (g 3 0) (g 3 2) (g 3 3)
  + g 0 2 * det3 (g 1 0) (g 1 1) (g 1 3) (g 2 0) (g 2 1) (g 2 3) (g 3 0) (g 3 1) (g 3 3)
  - g 0 3 * det3 (g 1 0) (g 1 1) (g 1 2) (g 2 0) (g 2 1) (g 2 2) (g 3 0) (g 3 1) (g 3 2)

def isSpd4x4 (m : List (List Int)) : Bool :=
  let g := matAt m
  let sym := g 0 1 == g 1 0 && g 0 2 == g 2 0 && g 0 3 == g 3 0 &&
             g 1 2 == g 2 1 && g 1 3 == g 3 1 && g 2 3 == g 3 2
  let d1 := g 0 0
  let d2 := det2 (g 0 0) (g 0 1) (g 1 0) (g 1 1)
  let d3 := det3 (g 0 0) (g 0 1) (g 0 2) (g 1 0) (g 1 1) (g 1 2) (g 2 0) (g 2 1) (g 2 2)
  let d4 := det4 m
  sym && 0 < d1 && 0 < d2 && 0 < d3 && 0 < d4

def isUpperTriPosDiag4x4 (t : List (List Int)) : Bool :=
  let g := matAt t
  0 < g 0 0 && 0 < g 1 1 && 0 < g 2 2 && 0 < g 3 3 &&
  g 1 0 == 0 && g 2 0 == 0 && g 2 1 == 0 && g 3 0 == 0 && g 3 1 == 0 && g 3 2 == 0

def isQ411Int (w : Int) : Bool :=
  w % qWeightStep == 0 && -32768 * qWeightStep <= w && w <= 32767 * qWeightStep

def isQ411MLP4 (c : MLP4Q411) : Bool :=
  c.w1.length == c.b1.length && c.w2.length == c.b1.length &&
  c.w1.all (fun row => row.length == 4 && row.all isQ411Int) &&
  c.b1.all isQ411Int && c.w2.all isQ411Int && isQ411Int c.b2

def computePz (tMat pMat : List (List Int)) : List (List Int) :=
  let pt := (List.range 4).map fun i =>
    (List.range 4).map fun j =>
      (List.range 4).foldl (fun acc k => acc + matAt pMat i k * matAt tMat k j) 0
  (List.range 4).map fun i =>
    (List.range 4).map fun j =>
      (List.range 4).foldl (fun acc k => acc + matAt tMat k i * matAt pt k j) 0

def followPath4 (dom : QBox4) (path : List SplitStep4) : Option QBox4 :=
  path.foldlM (fun cur st =>
    match cur.split st.axis st.mid with
    | some (lb, rb) => if st.side == 0 then some lb else if st.side == 1 then some rb else none
    | none => none) dom

def aff4PolytopeState (tMat : List (List Int)) (bz : QBox4) : List Aff4 :=
  let c0 := bz.b0.center
  let c1 := bz.b1.center
  let c2 := bz.b2.center
  let c3 := bz.b3.center
  (List.range 4).map fun i =>
    let t0 := matAt tMat i 0
    let t1 := matAt tMat i 1
    let t2 := matAt tMat i 2
    let t3 := matAt tMat i 3
    let num := t0 * c0 + t1 * c1 + t2 * c2 + t3 * c3
    let err := if Int.emod num qScale == 0 then 0 else 1
    ⟨edivFloor num qScale, t0, t1, t2, t3, err⟩

def evalMLP4Aff (r0 r1 r2 r3 : Int) (c : MLP4Q411) (sAff : List Aff4) : Aff4 :=
  if c.b1.isEmpty then aff4Const c.b2
  else
    let hAff := (List.zip c.w1 c.b1).map fun (row, bias) =>
      aff4ReLU r0 r1 r2 r3 (aff4AddConst (aff4Dot r0 r1 r2 r3 row sAff) bias)
    aff4AddConst (aff4Dot r0 r1 r2 r3 c.w2 hAff) c.b2

def cartpoleZohStepAff (r0 r1 r2 r3 : Int) (p : CartPoleZOHParams) (s : List Aff4) (u : Aff4) : List Aff4 :=
  let x := s[0]?.getD (aff4Const 0)
  let xd := s[1]?.getD (aff4Const 0)
  let th := s[2]?.getD (aff4Const 0)
  let thd := s[3]?.getD (aff4Const 0)
  let th2 := aff4Mul r0 r1 r2 r3 th th
  let th3 := aff4Mul r0 r1 r2 r3 th2 th
  let sinTh := aff4Sub th (aff4Scale r0 r1 r2 r3 p.cSin3 th3)
  let cosTh := aff4Sub (aff4Const qScale) (aff4Scale r0 r1 r2 r3 p.cCos2 th2)
  let thd2 := aff4Mul r0 r1 r2 r3 thd thd
  let cent := aff4Mul r0 r1 r2 r3 sinTh thd2
  let cosU := aff4Mul r0 r1 r2 r3 cosTh u
  let cosCent := aff4Mul r0 r1 r2 r3 cosTh cent
  let aTh := aff4Sub (aff4Sub (aff4Sub (aff4Scale r0 r1 r2 r3 p.cThG sinTh)
    (aff4Scale r0 r1 r2 r3 p.cThU cosU)) (aff4Scale r0 r1 r2 r3 p.cThC cosCent))
    (aff4Scale r0 r1 r2 r3 p.cThD thd)
  let cosATh := aff4Mul r0 r1 r2 r3 cosTh aTh
  let aX := aff4Sub (aff4Sub (aff4Add (aff4Scale r0 r1 r2 r3 p.cXU u)
    (aff4Scale r0 r1 r2 r3 p.cXC cent)) (aff4Scale r0 r1 r2 r3 p.cXTh cosATh))
    (aff4Scale r0 r1 r2 r3 p.cXD xd)
  let xdN := aff4Add xd (aff4Scale r0 r1 r2 r3 p.h aX)
  let thdN := aff4Add thd (aff4Scale r0 r1 r2 r3 p.h aTh)
  let xN := aff4Add x (aff4Scale r0 r1 r2 r3 p.h xdN)
  let thN := aff4Add th (aff4Scale r0 r1 r2 r3 p.h thdN)
  [xN, xdN, thN, thdN]

def quadLyapZBoxLower (bz : QBox4) (pz : List (List Int)) (lamMin : Int) : Int :=
  let cs := [bz.b0.center, bz.b1.center, bz.b2.center, bz.b3.center]
  let rs := [bz.b0.radius, bz.b1.radius, bz.b2.radius, bz.b3.radius]
  let pzc := (List.range 4).map fun i =>
    (List.range 4).foldl (fun acc j => acc + matAt pz i j * (cs[j]?.getD 0)) 0
  let cVal := (List.range 4).foldl (fun acc i => acc + (cs[i]?.getD 0) * (pzc[i]?.getD 0)) 0
  let lin := 2 * (List.range 4).foldl (fun acc k => acc + iabs (pzc[k]?.getD 0) * (rs[k]?.getD 0)) 0
  let lbTan := edivFloor (cVal - lin) qScale4
  let m0 := bz.b0.minAbs
  let m1 := bz.b1.minAbs
  let m2 := bz.b2.minAbs
  let m3 := bz.b3.minAbs
  let minSq := m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3
  let lbSph := edivFloor (lamMin * minSq) qScale2
  max lbTan lbSph

def quadLyapZBoxUpper (bz : QBox4) (pz : List (List Int)) : Int :=
  let ax := [bz.b0, bz.b1, bz.b2, bz.b3]
  let vals := (List.range 16).map fun mask =>
    let z := (List.range 4).map fun k =>
      let b := ax[k]?.getD ⟨0, 0⟩
      if ((mask >>> k) &&& 1) == 1 then b.hi else b.lo
    (List.range 4).foldl (fun acc i =>
      acc + (List.range 4).foldl (fun a2 j =>
        a2 + (z[i]?.getD 0) * matAt pz i j * (z[j]?.getD 0)) 0) 0
  let maxQ5 := vals.foldl max (vals.headD 0)
  edivCeil maxQ5 qScale4

def aff4Coeff (a : Aff4) (k : Nat) : Int :=
  match k with
  | 0 => a.c1
  | 1 => a.c2
  | 2 => a.c3
  | 3 => a.c4
  | _ => 0

def aff4QuadDiffUpper (rs : List Int) (pMat : List (List Int)) (aVec sVec : List Aff4) (rhoQ20 : Int) : Int :=
  let a0 := (List.range 4).map fun i => (aVec[i]?.getD (aff4Const 0)).c0
  let s0 := (List.range 4).map fun i => (sVec[i]?.getD (aff4Const 0)).c0
  let ea := (List.range 4).map fun i => (aVec[i]?.getD (aff4Const 0)).err
  let es := (List.range 4).map fun i => (sVec[i]?.getD (aff4Const 0)).err
  let ja (i k : Nat) : Int := aff4Coeff (aVec[i]?.getD (aff4Const 0)) k
  let js (i k : Nat) : Int := aff4Coeff (sVec[i]?.getD (aff4Const 0)) k
  let pa0 := (List.range 4).map fun i =>
    (List.range 4).foldl (fun acc j => acc + matAt pMat i j * (a0[j]?.getD 0)) 0
  let ps0 := (List.range 4).map fun i =>
    (List.range 4).foldl (fun acc j => acc + matAt pMat i j * (s0[j]?.getD 0)) 0
  let k0A := (List.range 4).foldl (fun acc i => acc + (a0[i]?.getD 0) * (pa0[i]?.getD 0)) 0
  let k0S := (List.range 4).foldl (fun acc i => acc + (s0[i]?.getD 0) * (ps0[i]?.getD 0)) 0
  let k0 := qScale3 * k0A - qScale2 * rhoQ20 * k0S
  let pja := (List.range 4).map fun i =>
    (List.range 4).map fun k =>
      (List.range 4).foldl (fun acc j => acc + matAt pMat i j * ja j k) 0
  let pjs := (List.range 4).map fun i =>
    (List.range 4).map fun k =>
      (List.range 4).foldl (fun acc j => acc + matAt pMat i j * js j k) 0
  let bLin := (List.range 4).foldl (fun acc k =>
    let la := (List.range 4).foldl (fun a2 i => a2 + (a0[i]?.getD 0) * matAt pja i k) 0
    let ls := (List.range 4).foldl (fun a2 i => a2 + (s0[i]?.getD 0) * matAt pjs i k) 0
    acc + iabs (2 * qScale2 * la - 2 * qScale * rhoQ20 * ls) * (rs[k]?.getD 0)) 0
  let mMat := (List.range 4).map fun k =>
    (List.range 4).map fun l =>
      let ma := (List.range 4).foldl (fun a2 i => a2 + ja i k * matAt pja i l) 0
      let ms := (List.range 4).foldl (fun a2 i => a2 + js i k * matAt pjs i l) 0
      qScale * ma - rhoQ20 * ms
  let negM := (List.range 4).map fun i => (List.range 4).map fun j => -(matAt mMat i j)
  let bQuad :=
    if isSpd4x4 negM then 0
    else
      (List.range 4).foldl (fun acc k =>
        let rk := rs[k]?.getD 0
        let diag := let mk := matAt mMat k k; if 0 < mk then mk * rk * rk else 0
        let off := (List.range 4).foldl (fun a2 l =>
          if k < l then a2 + 2 * iabs (matAt mMat k l) * rk * (rs[l]?.getD 0) else a2) 0
        acc + diag + off) 0
  let bErrA1 := (List.range 4).foldl (fun acc j =>
    let ej := ea[j]?.getD 0
    if 0 < ej then
      let wj := iabs (qScale * (pa0[j]?.getD 0)) +
        (List.range 4).foldl (fun a2 k => a2 + iabs (matAt pja j k) * (rs[k]?.getD 0)) 0
      acc + 2 * qScale2 * wj * ej
    else acc) 0
  let bErrA2 := (List.range 4).foldl (fun acc i =>
    let ei := ea[i]?.getD 0
    if 0 < ei then
      acc + (List.range 4).foldl (fun a2 j =>
        a2 + qScale3 * iabs (matAt pMat i j) * ei * (ea[j]?.getD 0)) 0
    else acc) 0
  let bErrS :=
    if 0 < rhoQ20 then
      let s1 := (List.range 4).foldl (fun acc j =>
        let ej := es[j]?.getD 0
        if 0 < ej then
          let wj := iabs (qScale * (ps0[j]?.getD 0)) +
            (List.range 4).foldl (fun a2 k => a2 + iabs (matAt pjs j k) * (rs[k]?.getD 0)) 0
          acc + 2 * qScale * rhoQ20 * wj * ej
        else acc) 0
      let s2 := (List.range 4).foldl (fun acc i =>
        let ei := es[i]?.getD 0
        if 0 < ei then
          acc + (List.range 4).foldl (fun a2 j =>
            a2 + qScale2 * rhoQ20 * iabs (matAt pMat i j) * ei * (es[j]?.getD 0)) 0
        else acc) 0
      s1 + s2
    else 0
  edivCeil (k0 + bLin + bQuad + bErrA1 + bErrA2 + bErrS) qScale5

def checkDecreaseBox4 (s : CartPoleCertSpec) (bz : QBox4) : Bool :=
  if !bz.nonempty then false
  else
    let pz := computePz s.tMat s.pMat
    let vLo := quadLyapZBoxLower bz pz s.lamMinQ20
    let r0 := bz.b0.radius
    let r1 := bz.b1.radius
    let r2 := bz.b2.radius
    let r3 := bz.b3.radius
    let sAff := aff4PolytopeState s.tMat bz
    let uRaw := evalMLP4Aff r0 r1 r2 r3 s.controller sAff
    let uAff := if 0 < s.params.uClamp then aff4Clamp r0 r1 r2 r3 s.params.uClamp uRaw else uRaw
    let sNext := cartpoleZohStepAff r0 r1 r2 r3 s.params sAff uAff
    let dvUp := aff4QuadDiffUpper [r0, r1, r2, r3] s.pMat sNext sAff s.rhoQ20
    0 < vLo && dvUp <= -s.etaQ20

def checkBallTrap4 (s : CartPoleCertSpec) : Bool :=
  let bz := s.ballZ
  let pz := computePz s.tMat s.pMat
  let vCurUp := quadLyapZBoxUpper bz pz
  let r0 := bz.b0.radius
  let r1 := bz.b1.radius
  let r2 := bz.b2.radius
  let r3 := bz.b3.radius
  let sAff := aff4PolytopeState s.tMat bz
  let uRaw := evalMLP4Aff r0 r1 r2 r3 s.controller sAff
  let uAff := if 0 < s.params.uClamp then aff4Clamp r0 r1 r2 r3 s.params.uClamp uRaw else uRaw
  let sNext := cartpoleZohStepAff r0 r1 r2 r3 s.params sAff uAff
  let vNxtUp := aff4QuadDiffUpper [r0, r1, r2, r3] s.pMat sNext sAff 0
  s.cTrap <= s.sublevelC && vCurUp <= s.cTrap && vNxtUp <= s.cTrap

def checkLeafPath4 (s : CartPoleCertSpec) (path : List SplitStep4) : Bool :=
  match followPath4 s.domainZ path with
  | some bz => checkDecreaseBox4 s bz
  | none => false

def checkCertTree4 (s : CartPoleCertSpec) (b : QBox4) : CertTree4 -> Bool
  | .insideBall => b.nonempty && b.subset s.ballZ
  | .outsideSublevel =>
    let pz := computePz s.tMat s.pMat
    s.sublevelC < quadLyapZBoxLower b pz s.lamMinQ20
  | .decrease => checkDecreaseBox4 s b
  | .split axis mid l r =>
    match b.split axis mid with
    | some (lb, rb) => checkCertTree4 s lb l && checkCertTree4 s rb r
    | none => false

def checkSpecValid4 (s : CartPoleCertSpec) : Bool :=
  let pz := computePz s.tMat s.pMat
  let pzShifted := (List.range 4).map fun i =>
    (List.range 4).map fun j =>
      matAt pz i j - (if i == j then qScale2 * s.lamMinQ20 else 0)
  let domAxes := [s.domainZ.b0, s.domainZ.b1, s.domainZ.b2, s.domainZ.b3]
  let subInDom := domAxes.all fun ax =>
    ax.lo < 0 && 0 < ax.hi &&
    let zMin := min (-ax.lo) ax.hi
    s.sublevelC * qScale < s.lamMinQ20 * edivFloor (zMin * zMin) qScale
  s.domainZ.nonempty && s.ballZ.nonempty && s.ballZ.subset s.domainZ &&
  0 < s.etaQ20 && 0 < s.cTrap && s.cTrap <= s.sublevelC &&
  0 < s.rhoQ20 && s.rhoQ20 < qScale && 0 < s.lamMinQ20 &&
  isQ411MLP4 s.controller && isSpd4x4 s.pMat && isUpperTriPosDiag4x4 s.tMat &&
  isSpd4x4 pz && isSpd4x4 pzShifted && subInDom

def cartpoleSpecSha256 : String :=
  "{spec.canonical_sha256()}"

def cartpoleController : MLP4Q411 where
  w1 := [
    {w1_rows}
  ]
  b1 := {b1_str}
  w2 := {w2_str}
  b2 := {_fmt_lean_int(c.b2)}

def zeroMLP4 : MLP4Q411 where
  w1 := []
  b1 := []
  w2 := []
  b2 := 0

def cartpoleSpec : CartPoleCertSpec where
  params := ⟨{_fmt_lean_int(p.h)}, {_fmt_lean_int(p.c_th_g)}, {_fmt_lean_int(p.c_th_u)}, {_fmt_lean_int(p.c_th_c)}, {_fmt_lean_int(p.c_th_d)}, {_fmt_lean_int(p.c_x_u)}, {_fmt_lean_int(p.c_x_c)}, {_fmt_lean_int(p.c_x_th)}, {_fmt_lean_int(p.c_x_d)}, {_fmt_lean_int(p.c_sin3)}, {_fmt_lean_int(p.c_cos2)}, {_fmt_lean_int(p.u_clamp)}⟩
  pMat := [
    {p_rows}
  ]
  tMat := [
    {t_rows}
  ]
  lamMinQ20 := {_fmt_lean_int(spec.lam_min_q20)}
  controller := cartpoleController
  domainZ := {_fmt_lean_qbox4(spec.domain_z)}
  ballZ := {_fmt_lean_qbox4(spec.ball_z)}
  sublevelC := {_fmt_lean_int(spec.sublevel_c)}
  cTrap := {_fmt_lean_int(spec.c_trap)}
  rhoQ20 := {_fmt_lean_int(spec.rho_q20)}
  etaQ20 := {_fmt_lean_int(spec.eta_q20)}

def cartpoleTightestPath : List SplitStep4 :=
  [
    {path_str}
  ]

def cartpoleTampered1LSBSpec : CartPoleCertSpec :=
  {{ cartpoleSpec with
    controller := {{ cartpoleController with b2 := cartpoleController.b2 {tamper_sign} qWeightStep }} }}

def cartpolePassiveSpec : CartPoleCertSpec :=
  {{ cartpoleSpec with controller := zeroMLP4 }}

def cartpoleCertTree : CertTree4 :=
{tree_str}

theorem cartpole_spec_valid : checkSpecValid4 cartpoleSpec = true := by
  decide

theorem cartpole_ball_trap_ok : checkBallTrap4 cartpoleSpec = true := by
  decide

theorem cartpole_tightest_leaf_ok :
    checkLeafPath4 cartpoleSpec cartpoleTightestPath = true := by
  decide

{tamper_thm}

theorem cartpole_passive_u0_rejected :
    checkLeafPath4 cartpolePassiveSpec cartpoleTightestPath = false := by
  decide

theorem cartpole_cert_leaf_count : cartpoleCertTree.leafCount = {tree.leaf_count()} := by
  rfl

end PhysProof.NeuralControl.CartPole4DCert
"""


# ---------------------------------------------------------------------------
# Verified Metal `.pcbm` v1 + `VMP1` RV64IM Fixed-Point ZOH Controller Lowering
# ---------------------------------------------------------------------------
PCBM_MAGIC: bytes = b"PCBM"
PCBM_VERSION_1: int = 1
PCBM_HEADER_SIZE: int = 72
PCBM_HEADER_CRC_LEN: int = 64
PCBM_MAX_TEXT_SIZE: int = 262_144
PCBM_MAX_WCET_CYCLES: int = 1_000_000
ISA_RV64GC: int = 3
CAP_WX_STRICT: int = 1 << 4

STAGE0_MONITOR_BASE: int = 0x8000_0000
STAGE0_MONITOR_SIZE: int = 0x0001_0000
UMODE_CODE_BASE: int = 0x8002_0000
UMODE_ARENA_BASE: int = 0x8003_0000
UMODE_ARENA_SIZE: int = 0x0001_0000
PCBM_ECALL_EXIT: int = 93

STAGE0_VCG_NUM_VARS: int = 6
STAGE0_VCG_NUM_CLAUSES: int = 7
STAGE0_VCG_CANONICAL_PACKED_CNF: bytes = bytes(
    [2, 0, 4, 0, 6, 0, 8, 0, 10, 0, 12, 0, 3, 5, 7, 9, 11, 13, 0]
)
STAGE0_VCG_CANONICAL_LRAT: bytes = bytes([ord("a"), 8, 0, 1, 2, 3, 4, 5, 6, 7, 0])
VMP1_PROOF_SIZE: int = 36 + len(STAGE0_VCG_CANONICAL_PACKED_CNF) + len(STAGE0_VCG_CANONICAL_LRAT)  # 66 B

# RV64IM register indices matching physproof-system/metal/tcb/vm-isa-rv64/src/decode.rs
_REG_ZERO = 0
_REG_T0 = 5
_REG_T1 = 6
_REG_T2 = 7
_REG_S0 = 8
_REG_S1 = 9
_REG_A0 = 10
_REG_A7 = 17
_REG_S2 = 18
_REG_S3 = 19
_REG_S4 = 20
_REG_S5 = 21
_REG_T3 = 28
_REG_T4 = 29
_REG_T5 = 30
_REG_T6 = 31

# RV64IM primary 7-bit opcodes
_OP_LOAD = 0b000_0011
_OP_IMM = 0b001_0011
_OP_STORE = 0b010_0011
_OP_OP = 0b011_0011
_OP_LUI = 0b011_0111
_OP_SYSTEM = 0b111_0011


def crc32_ieee(data: bytes) -> int:
    """Standard IEEE 802.3 CRC32 (matches vm-pcbm-format::crc32_ieee bit-for-bit)."""
    return zlib.crc32(data) & 0xFFFF_FFFF


def _enc_u(opcode: int, rd: int, imm: int) -> int:
    if not (0 <= rd < 32):
        raise ValueError(f"invalid rd {rd}")
    if (imm & 0xFFF) != 0:
        raise ValueError(f"unaligned U-imm {imm}")
    return ((imm & 0xFFFF_F000) | (rd << 7) | opcode) & 0xFFFF_FFFF


def _enc_i(opcode: int, funct3: int, rd: int, rs1: int, imm: int) -> int:
    if not (0 <= rd < 32 and 0 <= rs1 < 32):
        raise ValueError("invalid reg")
    if not (-2048 <= imm <= 2047):
        raise ValueError(f"I-imm out of range: {imm}")
    return (((imm & 0xFFF) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode) & 0xFFFF_FFFF


def _enc_shift_i(funct6: int, funct3: int, rd: int, rs1: int, shamt: int) -> int:
    if not (0 <= rd < 32 and 0 <= rs1 < 32 and 0 <= shamt < 64):
        raise ValueError("invalid shift op")
    return ((funct6 << 26) | (shamt << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | _OP_IMM) & 0xFFFF_FFFF


def _enc_r(funct7: int, funct3: int, rd: int, rs1: int, rs2: int) -> int:
    if not (0 <= rd < 32 and 0 <= rs1 < 32 and 0 <= rs2 < 32):
        raise ValueError("invalid R-type reg")
    return ((funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | _OP_OP) & 0xFFFF_FFFF


def _enc_s(funct3: int, rs1: int, rs2: int, imm: int) -> int:
    if not (0 <= rs1 < 32 and 0 <= rs2 < 32):
        raise ValueError("invalid S-type reg")
    if not (-2048 <= imm <= 2047):
        raise ValueError(f"S-imm out of range: {imm}")
    u = imm & 0xFFF
    return ((((u >> 5) & 0x7F) << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | ((u & 0x1F) << 7) | _OP_STORE) & 0xFFFF_FFFF


def _rv_lui(rd: int, imm: int) -> int:
    return _enc_u(_OP_LUI, rd, imm)


def _rv_addi(rd: int, rs1: int, imm: int) -> int:
    return _enc_i(_OP_IMM, 0b000, rd, rs1, imm)


def _rv_xori(rd: int, rs1: int, imm: int) -> int:
    return _enc_i(_OP_IMM, 0b100, rd, rs1, imm)


def _rv_slli(rd: int, rs1: int, shamt: int) -> int:
    return _enc_shift_i(0b00_0000, 0b001, rd, rs1, shamt)


def _rv_srai(rd: int, rs1: int, shamt: int) -> int:
    return _enc_shift_i(0b01_0000, 0b101, rd, rs1, shamt)


def _rv_add(rd: int, rs1: int, rs2: int) -> int:
    return _enc_r(0b000_0000, 0b000, rd, rs1, rs2)


def _rv_sub(rd: int, rs1: int, rs2: int) -> int:
    return _enc_r(0b010_0000, 0b000, rd, rs1, rs2)


def _rv_and(rd: int, rs1: int, rs2: int) -> int:
    return _enc_r(0b000_0000, 0b111, rd, rs1, rs2)


def _rv_mul(rd: int, rs1: int, rs2: int) -> int:
    return _enc_r(0b000_0001, 0b000, rd, rs1, rs2)


def _rv_ld(rd: int, rs1: int, imm: int) -> int:
    return _enc_i(_OP_LOAD, 0b011, rd, rs1, imm)


def _rv_sd(rs1: int, rs2: int, imm: int) -> int:
    return _enc_s(0b011, rs1, rs2, imm)


def _rv_ecall() -> int:
    return 0x0000_0073


def _emit_const_i32(words: List[int], rd: int, val: int) -> None:
    """Materialize any signed 32-bit integer into `rd` via exact RV64I LUI/ADDI."""
    if not (-(1 << 31) <= val <= (1 << 31) - 1):
        raise ValueError(f"Constant {val} exceeds signed 32-bit range")
    if -2048 <= val <= 2047:
        words.append(_rv_addi(rd, _REG_ZERO, val))
        return
    lo = ((val + 2048) & 0xFFF) - 2048
    hi = val - lo
    words.append(_rv_lui(rd, hi))
    if hi == 1 << 31:
        # RV64 LUI sign-extends 0x8000_0000 to -2^31; XORI with lo < 0 also flips the upper bits back.
        words.append(_rv_xori(rd, rd, lo))
    elif lo != 0:
        words.append(_rv_addi(rd, rd, lo))


def _emit_branchless_relu(words: List[int], reg_val: int, reg_tmp: int) -> None:
    """Constant-time zero-branch ReLU: reg_val = max(0, signed(reg_val))."""
    words.append(_rv_srai(reg_tmp, reg_val, 63))
    words.append(_rv_xori(reg_tmp, reg_tmp, -1))
    words.append(_rv_and(reg_val, reg_val, reg_tmp))


def emit_verified_metal_pcbm_zoh(spec: CartPoleCertSpec) -> Dict[str, Any]:
    """Lower the certified 4 -> H -> 1 Q4.11 ReLU CartPole ZOH controller to a
    Verified Metal `.pcbm` v1 + `VMP1` RV64IM bare-metal binary.

    ABI & Safety Contract (Stage-0 VCG + LRAT compliant):
      - Input state `s_q20 = (x, xd, th, thd)` read from static Arena `[0x8003_0000..0x8003_0020)`
      - Clamped Q20 control output `u_q20` written to `Arena[0x8003_0020..0x8003_0028)` and `a0`
      - 100% branchless (0 dynamic branches, 0 backward loops, 0 heap, 0 CSR/privileged ops)
      - Exact deterministic `wcet_cycles == len(instruction_words)`
      - Clean U-mode exit via `a7 = 93; ECALL`
    """
    ctrl = spec.controller
    if not ctrl.is_valid_q411():
        raise ValueError("Refusing to lower non-Q4.11 controller to .pcbm")

    words: List[int] = []
    # 1. Materialize exact U-mode Arena base T1 = 0x8003_0000
    words.append(_rv_lui(_REG_T1, 0x4001_8000))
    words.append(_rv_slli(_REG_T1, _REG_T1, 1))

    # 2. Load 4D Q20 state vector (x, xd, th, thd) from Arena[0..32] into S0..S3
    state_regs = (_REG_S0, _REG_S1, _REG_S2, _REG_S3)
    for i, sreg in enumerate(state_regs):
        words.append(_rv_ld(sreg, _REG_T1, i * 8))

    # 3. Output accumulator S4 = 0
    words.append(_rv_addi(_REG_S4, _REG_ZERO, 0))

    # 4. Fixed-unroll Q4.11 hidden layer (4 -> H -> 1) with branchless ReLU
    for row, bias, w_out in zip(ctrl.w1, ctrl.b1, ctrl.w2):
        if w_out == 0:
            continue
        words.append(_rv_addi(_REG_T0, _REG_ZERO, 0))  # dot accumulator
        for w_ij, sreg in zip(row, state_regs):
            if w_ij == 0:
                continue
            _emit_const_i32(words, _REG_T2, w_ij)
            words.append(_rv_mul(_REG_T3, _REG_T2, sreg))
            words.append(_rv_add(_REG_T0, _REG_T0, _REG_T3))
        words.append(_rv_srai(_REG_T0, _REG_T0, 20))    # exact floor div by 2^20
        if bias != 0:
            _emit_const_i32(words, _REG_T2, bias)
            words.append(_rv_add(_REG_T0, _REG_T0, _REG_T2))
        _emit_branchless_relu(words, _REG_T0, _REG_T4)
        _emit_const_i32(words, _REG_T2, w_out)
        words.append(_rv_mul(_REG_T3, _REG_T2, _REG_T0))
        words.append(_rv_add(_REG_S4, _REG_S4, _REG_T3))

    # 5. Output shift + bias -> A0
    words.append(_rv_srai(_REG_A0, _REG_S4, 20))
    if ctrl.b2 != 0:
        _emit_const_i32(words, _REG_T2, ctrl.b2)
        words.append(_rv_add(_REG_A0, _REG_A0, _REG_T2))

    # 6. Branchless symmetric clamp to [-u_clamp, +u_clamp]
    u_bnd = spec.params.u_clamp
    if u_bnd > 0:
        _emit_const_i32(words, _REG_S5, u_bnd)
        # T0 = max(0, A0 + u_bnd)
        words.append(_rv_add(_REG_T0, _REG_A0, _REG_S5))
        _emit_branchless_relu(words, _REG_T0, _REG_T4)
        # T5 = 2*u_bnd - T0; T5 = max(0, T5)
        words.append(_rv_add(_REG_T5, _REG_S5, _REG_S5))
        words.append(_rv_sub(_REG_T5, _REG_T5, _REG_T0))
        _emit_branchless_relu(words, _REG_T5, _REG_T4)
        # A0 = u_bnd - T5
        words.append(_rv_sub(_REG_A0, _REG_S5, _REG_T5))

    # 7. Store clamped Q20 control output to Arena[32] and exit via authorized ECALL (a7=93)
    words.append(_rv_sd(_REG_T1, _REG_A0, 32))
    words.append(_rv_addi(_REG_A7, _REG_ZERO, PCBM_ECALL_EXIT))
    words.append(_rv_ecall())

    text_bytes = b"".join(struct.pack("<I", w) for w in words)
    text_size = len(text_bytes)
    wcet_cycles = len(words)

    # Build 64-byte header prefix for VMP1 binding (exact vm-pcbm-format layout)
    hdr_prefix = struct.pack(
        "<4sIIIIIIIQQQQ",
        PCBM_MAGIC,
        PCBM_VERSION_1,
        ISA_RV64GC,
        0,                  # entry_offset
        text_size,
        VMP1_PROOF_SIZE,
        wcet_cycles,
        CAP_WX_STRICT,
        UMODE_ARENA_BASE,
        UMODE_ARENA_SIZE,
        0,                  # mmio_base
        0,                  # mmio_size
    )
    assert len(hdr_prefix) == PCBM_HEADER_CRC_LEN
    text_crc = crc32_ieee(text_bytes)
    hdr_crc = crc32_ieee(hdr_prefix)

    # Build canonical 66-byte VMP1 proof container matching physproof-system/metal/tcb/vm-isa-rv64/src/kernel.rs
    vmp_head32 = struct.pack(
        "<4sHHIIIIII",
        b"VMP1",
        1,  # version
        0,  # flags
        STAGE0_VCG_NUM_VARS,
        STAGE0_VCG_NUM_CLAUSES,
        len(STAGE0_VCG_CANONICAL_PACKED_CNF),
        len(STAGE0_VCG_CANONICAL_LRAT),
        text_crc,
        hdr_crc,
    )
    vmp_body = STAGE0_VCG_CANONICAL_PACKED_CNF + STAGE0_VCG_CANONICAL_LRAT
    vmp_crc = crc32_ieee(vmp_head32 + vmp_body)
    proof_bytes = vmp_head32 + struct.pack("<I", vmp_crc) + vmp_body
    assert len(proof_bytes) == VMP1_PROOF_SIZE

    payload_crc = crc32_ieee(text_bytes + proof_bytes)
    header_bytes = hdr_prefix + struct.pack("<II", hdr_crc, payload_crc)
    assert len(header_bytes) == PCBM_HEADER_SIZE
    pcbm_bytes = header_bytes + text_bytes + proof_bytes

    # Self-verify Stage-0 VCG invariants fail-closed before returning
    vcg_report = verify_pcbm_v1_and_stage0_vcg(pcbm_bytes)
    if not vcg_report["ok"]:
        raise ValueError(f"Emitted .pcbm failed Stage-0 VCG self-check: {vcg_report}")

    return {
        "schema": "verified-metal/pcbm-v1-rv64im-zoh",
        "isa": "RV64IM",
        "isa_id": ISA_RV64GC,
        "instruction_count": len(words),
        "text_size_bytes": text_size,
        "proof_size_bytes": len(proof_bytes),
        "pcbm_size_bytes": len(pcbm_bytes),
        "wcet_cycles": wcet_cycles,
        "dynamic_branches": 0,
        "backward_loops": 0,
        "heap_bytes": 0,
        "cap_flags": CAP_WX_STRICT,
        "arena_base": UMODE_ARENA_BASE,
        "arena_size": UMODE_ARENA_SIZE,
        "header_crc32": f"0x{hdr_crc:08x}",
        "payload_crc32": f"0x{payload_crc:08x}",
        "text_sha256": hashlib.sha256(text_bytes).hexdigest(),
        "proof_sha256": hashlib.sha256(proof_bytes).hexdigest(),
        "pcbm_sha256": hashlib.sha256(pcbm_bytes).hexdigest(),
        "words": words,
        "pcbm_bytes": pcbm_bytes,
        "stage0_vcg": vcg_report,
    }


def _sext(val: int, bits: int) -> int:
    mask = (1 << bits) - 1
    v = val & mask
    if v & (1 << (bits - 1)):
        v -= 1 << bits
    return v


def verify_pcbm_v1_and_stage0_vcg(pcbm_bytes: bytes) -> Dict[str, Any]:
    """Pure-Python mirror of Verified Metal's `vm-pcbm-format` + `vm-isa-rv64::stage0_vcg` verifier."""
    if len(pcbm_bytes) < PCBM_HEADER_SIZE:
        return {"ok": False, "error": "truncated_header"}
    magic, ver, isa_id, entry_off, text_sz, proof_sz, wcet, cap_flags, a_base, a_sz, m_base, m_sz, h_crc, p_crc = (
        struct.unpack("<4sIIIIIIIQQQQII", pcbm_bytes[:PCBM_HEADER_SIZE])
    )
    if magic != PCBM_MAGIC or ver != PCBM_VERSION_1 or isa_id != ISA_RV64GC:
        return {"ok": False, "error": "invalid_header_identity"}
    if h_crc != crc32_ieee(pcbm_bytes[:PCBM_HEADER_CRC_LEN]):
        return {"ok": False, "error": "header_crc_mismatch"}
    if len(pcbm_bytes) != PCBM_HEADER_SIZE + text_sz + proof_sz:
        return {"ok": False, "error": "payload_length_mismatch"}
    if text_sz == 0 or text_sz > PCBM_MAX_TEXT_SIZE or (text_sz & 3) != 0 or entry_off != 0:
        return {"ok": False, "error": "invalid_text_geometry"}
    if not (0 < wcet <= PCBM_MAX_WCET_CYCLES):
        return {"ok": False, "error": "invalid_wcet"}
    if a_sz == 0 or a_base + a_sz >= 1 << 64:
        return {"ok": False, "error": "invalid_arena_window"}

    text = pcbm_bytes[PCBM_HEADER_SIZE : PCBM_HEADER_SIZE + text_sz]
    proof = pcbm_bytes[PCBM_HEADER_SIZE + text_sz :]
    if p_crc != crc32_ieee(text + proof):
        return {"ok": False, "error": "payload_crc_mismatch"}

    # Verify VMP1 proof container binding
    if len(proof) != VMP1_PROOF_SIZE:
        return {"ok": False, "error": "invalid_vmp1_size"}
    v_magic, v_ver, v_flags, nvars, ncl, clen, llen, t_crc, hp_crc, c_crc = struct.unpack(
        "<4sHHIIIIIII", proof[:36]
    )
    if v_magic != b"VMP1" or v_ver != 1 or v_flags != 0:
        return {"ok": False, "error": "invalid_vmp1_header"}
    if t_crc != crc32_ieee(text) or hp_crc != h_crc:
        return {"ok": False, "error": "vmp1_binding_mismatch"}
    if c_crc != crc32_ieee(proof[:32] + proof[36:]):
        return {"ok": False, "error": "vmp1_container_crc_mismatch"}
    if (
        nvars != STAGE0_VCG_NUM_VARS
        or ncl != STAGE0_VCG_NUM_CLAUSES
        or proof[36 : 36 + clen] != STAGE0_VCG_CANONICAL_PACKED_CNF
        or proof[36 + clen :] != STAGE0_VCG_CANONICAL_LRAT
    ):
        return {"ok": False, "error": "vmp1_vcg_cnf_lrat_mismatch"}

    # Abstract interval/exact-register Stage-0 VCG pass over all RV64IM words
    n_insns = text_sz // 4
    exact_reg: List[Optional[int]] = [None] * 32
    exact_reg[0] = 0
    terminal_exit = False
    branches = 0
    mem_ops = 0

    for idx in range(n_insns):
        w = struct.unpack("<I", text[idx * 4 : idx * 4 + 4])[0]
        if (w & 0b11) != 0b11:
            return {"ok": False, "error": f"compressed_insn_at_{idx}"}
        op = w & 0x7F
        rd = (w >> 7) & 0x1F
        f3 = (w >> 12) & 0x7
        rs1 = (w >> 15) & 0x1F
        rs2 = (w >> 20) & 0x1F
        f7 = (w >> 25) & 0x7F
        terminal_exit = False
        exact_reg[0] = 0

        if op == _OP_LUI:
            imm = _sext(w & 0xFFFF_F000, 32)
            if rd != 0:
                exact_reg[rd] = imm & 0xFFFF_FFFF_FFFF_FFFF
        elif op == _OP_IMM:
            imm = _sext(w >> 20, 12)
            shamt = (w >> 20) & 0x3F
            f6 = (w >> 26) & 0x3F
            if f3 == 0b000:  # ADDI
                if rd != 0:
                    exact_reg[rd] = (
                        (exact_reg[rs1] + imm) & 0xFFFF_FFFF_FFFF_FFFF
                        if exact_reg[rs1] is not None
                        else None
                    )
            elif f3 == 0b001 and f6 == 0b00_0000:  # SLLI
                if rd != 0:
                    exact_reg[rd] = (
                        (exact_reg[rs1] << shamt) & 0xFFFF_FFFF_FFFF_FFFF
                        if exact_reg[rs1] is not None
                        else None
                    )
            elif (f3 == 0b101 and f6 == 0b01_0000) or f3 == 0b100:  # SRAI / XORI
                if rd != 0:
                    exact_reg[rd] = None
            else:
                return {"ok": False, "error": f"unexpected_op_imm_at_{idx}"}
        elif op == _OP_OP:
            if (f7, f3) not in ((0, 0), (0b010_0000, 0), (0, 0b111), (1, 0)):
                return {"ok": False, "error": f"unexpected_op_at_{idx}"}
            if rd != 0:
                exact_reg[rd] = None
        elif op == _OP_LOAD and f3 == 0b011:  # LD
            imm = _sext(w >> 20, 12)
            base = exact_reg[rs1]
            if base is None:
                return {"ok": False, "error": f"unproved_load_base_at_{idx}"}
            addr = base + imm
            if not (a_base <= addr and addr + 8 <= a_base + a_sz):
                return {"ok": False, "error": f"load_oob_at_{idx}"}
            if addr < STAGE0_MONITOR_BASE + STAGE0_MONITOR_SIZE and STAGE0_MONITOR_BASE < addr + 8:
                return {"ok": False, "error": f"load_monitor_overlap_at_{idx}"}
            if rd != 0:
                exact_reg[rd] = None
            mem_ops += 1
        elif op == _OP_STORE and f3 == 0b011:  # SD
            imm = _sext(((w >> 25) << 5) | ((w >> 7) & 0x1F), 12)
            base = exact_reg[rs1]
            if base is None:
                return {"ok": False, "error": f"unproved_store_base_at_{idx}"}
            addr = base + imm
            if not (a_base <= addr and addr + 8 <= a_base + a_sz):
                return {"ok": False, "error": f"store_oob_at_{idx}"}
            if addr < STAGE0_MONITOR_BASE + STAGE0_MONITOR_SIZE and STAGE0_MONITOR_BASE < addr + 8:
                return {"ok": False, "error": f"store_monitor_overlap_at_{idx}"}
            if addr < UMODE_CODE_BASE + text_sz and UMODE_CODE_BASE < addr + 8:
                return {"ok": False, "error": f"store_code_overlap_at_{idx}"}
            mem_ops += 1
        elif op == _OP_SYSTEM and w == 0x0000_0073:  # ECALL
            if exact_reg[_REG_A7] != PCBM_ECALL_EXIT:
                return {"ok": False, "error": f"unauthorized_ecall_at_{idx}"}
            terminal_exit = True
        else:
            return {"ok": False, "error": f"forbidden_or_unknown_insn_0x{w:08x}_at_{idx}"}

    if not terminal_exit:
        return {"ok": False, "error": "fallthrough_past_end"}
    if n_insns > wcet:
        return {"ok": False, "error": "wcet_exceeded"}
    return {
        "ok": True,
        "insns_checked": n_insns,
        "proved_wcet": n_insns,
        "mem_ops_in_arena": mem_ops,
        "dynamic_branches": branches,
    }


def simulate_rv64im_zoh(words: Sequence[int], s_q20: Sequence[int]) -> Tuple[int, int]:
    """Bit-exact 64-bit two's-complement RV64IM interpreter for lowered ZOH controllers.

    Loads `s_q20` into `Arena[0..32]` (`0x8003_0000`), runs until `a7=93 ECALL`, and returns
    `(a0_signed_q20, arena_out_signed_q20)`.
    """
    if len(s_q20) != 4:
        raise ValueError("Expected 4D Q20 state")
    mask64 = (1 << 64) - 1
    regs = [0] * 32
    mem: Dict[int, int] = {}
    for i, val in enumerate(s_q20):
        mem[UMODE_ARENA_BASE + i * 8] = val & mask64

    halted = False
    for w in words:
        op = w & 0x7F
        rd = (w >> 7) & 0x1F
        f3 = (w >> 12) & 0x7
        rs1 = (w >> 15) & 0x1F
        rs2 = (w >> 20) & 0x1F
        f7 = (w >> 25) & 0x7F
        regs[0] = 0

        if op == _OP_LUI:
            regs[rd] = _sext(w & 0xFFFF_F000, 32) & mask64
        elif op == _OP_IMM:
            imm = _sext(w >> 20, 12)
            shamt = (w >> 20) & 0x3F
            f6 = (w >> 26) & 0x3F
            if f3 == 0b000:
                regs[rd] = (regs[rs1] + imm) & mask64
            elif f3 == 0b100:
                regs[rd] = (regs[rs1] ^ (imm & mask64)) & mask64
            elif f3 == 0b001 and f6 == 0b00_0000:
                regs[rd] = (regs[rs1] << shamt) & mask64
            elif f3 == 0b101 and f6 == 0b01_0000:
                regs[rd] = (_sext(regs[rs1], 64) >> shamt) & mask64
            else:
                raise ValueError(f"Unsupported OP_IMM word 0x{w:08x}")
        elif op == _OP_OP:
            if (f7, f3) == (0, 0):
                regs[rd] = (regs[rs1] + regs[rs2]) & mask64
            elif (f7, f3) == (0b010_0000, 0):
                regs[rd] = (regs[rs1] - regs[rs2]) & mask64
            elif (f7, f3) == (0, 0b111):
                regs[rd] = (regs[rs1] & regs[rs2]) & mask64
            elif (f7, f3) == (1, 0):
                regs[rd] = (_sext(regs[rs1], 64) * _sext(regs[rs2], 64)) & mask64
            else:
                raise ValueError(f"Unsupported OP word 0x{w:08x}")
        elif op == _OP_LOAD and f3 == 0b011:
            addr = (regs[rs1] + _sext(w >> 20, 12)) & mask64
            regs[rd] = mem[addr]
        elif op == _OP_STORE and f3 == 0b011:
            addr = (regs[rs1] + _sext(((w >> 25) << 5) | ((w >> 7) & 0x1F), 12)) & mask64
            mem[addr] = regs[rs2] & mask64
        elif op == _OP_SYSTEM and w == 0x0000_0073:
            if regs[_REG_A7] != PCBM_ECALL_EXIT:
                raise RuntimeError(f"Unexpected ECALL a7={regs[_REG_A7]}")
            halted = True
            break
        else:
            raise ValueError(f"Unsupported instruction 0x{w:08x}")
        regs[0] = 0

    if not halted:
        raise RuntimeError("RV64IM ZOH payload did not halt via ECALL")
    a0_s = _sext(regs[_REG_A0], 64)
    arena_out_s = _sext(mem[UMODE_ARENA_BASE + 32], 64)
    return a0_s, arena_out_s


# ---------------------------------------------------------------------------
# Embedded Certified U2 GPU Artifact Payload (Populated after U2 Synthesis)
# ---------------------------------------------------------------------------
EMBEDDED_CERT_ZLIB_B64: str = (
    "eNrtXVtv20qS/isLPUtn+8Kb8raDeRlgsVhgLy9BICg2k2jHtryS7OTsIP99m7o4ji2SfamqriZ5gBnHEk02q6urq6u++uofs39f"
    "/a8Ssw8fPy4rIZdVNs+Wy0Lnai6zQhRVVs11XqqsEp/mHy9f6Sxbmv/NpZC60ErMVbbMyywzl7z81ct3Wud5lmk1L4uikGVhLjrf"
    "8fJnl2/mslouhag+fZrP/vMyLJ2pZSHmi7wspDCPLNSymufLMluaG4m5lFooWc4XssiWhbnHQolSCC2P34p5nutmpAtdZnlRnD8U"
    "80wVqtBZ86TP67u71f81j1oUKiuy+fH/zZUOv5rb3KwOu/XjadQql0VhPtrePz4d6tXjdns3+zD7LzVrPns47LZ3d/Vu9uEfs8/S"
    "PLeoZFaq+dUfC2leWGXHn6Uu3v5shq9mH8R89m1ze1s/rG4397MP1Xy2Of8zm8++N8/4WAjzxtk8L5e5mWOVZVW1LOaFKE/Ttjh/"
    "vzhfsDBXLDNRzRcvl+SZUuYDM5NSVXMlimJpBJsVuipVc4fz94vzBYvLFYuXS8qsbPRK5I2aySxXwmiFmR7dvMjHRZXnonlT0cyk"
    "+Znl0lxipk7rSjUj0Oa+5i9kuSylmld6WRgd0lUhsqr5+/PXi/P3i/MFi/MVRlbfjaw+ylxmpwec/2F+6mZEi8s/lJGBGeji/FOV"
    "5XFgp5+ffppJfLpdr57r3X6zfTATK/Ufwkzt7fZ+beR+UiVdllVezE8/jqNz/MAMt75bP+7r29W+Nlpzuzd6Jf4wc1sf1ic1M+o3"
    "+/r4tLrf3taNgv3bf//tr3/7l3/612x2+vx5t75f3X82f6fyQs9nd82vZoTHPzZL2WjYfHZfH3abm/1RG9efmx8326eHw/GD2/pm"
    "V6/3dfNko3RGq/ab2/ovZsHMPsj5bPt0aH7/j6fPd/VzMwKjq0Y6t/Xj4Zv5E/MH9Y/1zcHo/91m/221f7zbNPcVl8+NBDdf/vz1"
    "euIPo2ynoZuhvP5cNcvp9Pnh5lvdiOJy4fZHvV/Vz+u7p/WhvjUab2bdvGq9fj5eJpfLn+c1flyfz6ubp91JAtKsgfz37x5+HC7f"
    "SaMIs8+b9X4l7/afG7k97Vfmtl9Wu/p/6pvjsw67p/r9RYddXXdc9Hj3/kZf1nf79xe9udH5ovv1j9Xjtz/NS/841A8Ho21GPiI3"
    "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"
)

EMBEDDED_CERT_SHA256: str = "d475a47a4d9ebb263b642fa5a89513582097df78c3329a970e8821b9cb28f21f"

def load_embedded_cartpole4d_payload() -> Dict[str, Any]:
    raw = zlib.decompress(base64.b64decode(EMBEDDED_CERT_ZLIB_B64.encode("ascii")))
    if hashlib.sha256(raw).hexdigest() != EMBEDDED_CERT_SHA256:
        raise ValueError("Embedded 4D CartPole certificate SHA-256 mismatch")
    return json.loads(raw.decode("utf-8"))

def load_certified_cartpole4d() -> Tuple[CartPoleCertSpec, PolytopeTreeNode, List[Tuple[int, int, int]], Dict[str, Any]]:
    payload = load_embedded_cartpole4d_payload()
    spec, tree, tight_path = spec_from_payload(payload)
    meta = {k: v for k, v in payload.items() if k != "tree"}
    return spec, tree, tight_path, meta

