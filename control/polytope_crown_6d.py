"""Pure-stdlib N-DOF (N in {2, 4, 6}) Polytope CROWN exact integer verifier, Lean 4 emitter,
and Verified Metal Dual-ISA (.pcbm v1 RV64IM + AArch64) ZOH lowering.

Strictly Python >= 3.10 standard library (zero PyTorch, NumPy, or third-party dependencies).
Provides:
  1. Exact arbitrary-DOF outward-rounded `AffN` integer affine arithmetic (`N in {2, 4, 6}`,
     `Q_SCALE = 2^20`, `Q4.11` neural weight quantum `Q_WEIGHT_STEP = 512 = 1/2048`), with
     exact fraction-free Bareiss-Sylvester NxN integer SPD certification.
  2. Three independently replayed, zero-float-trust certified nonlinear systems synthesized
     on U2 GPU and verified over oblique Cholesky parallelotopes `s = (T / 2^20) z`:
       (a) `quadrotor6d`: 6D Planar Quadrotor (`6 -> 12 -> 2` Q4.11 ReLU MLP, `rho = 31/32`).
       (b) `symplectic4d`: 4D Symplectic Stormer-Verlet Coupled Oscillator (`4 -> 8 -> 1`, `rho = 31/32`).
       (c) `lindblad2q4d`: 2-Qubit Lindblad Dissipative Gate / Coherence Controller (`4 -> 8 -> 2`, `rho = 15/16`).
  3. Mandatory negative-control verifiers for all 3 systems:
       (a) `1-LSB` (`+/- 1/2048`) bias and output-weight tamper rejection.
       (b) Passive `u = 0` / uncontrolled decoherence rejection proving the neural policy is essential.
  4. Standalone zero-Mathlib (`import Init` only, 0 axioms, 0 `sorry`, 0 `native_decide`)
     Lean v4.37.0 certificate emitter for all 3 systems.
  5. Verified Metal Dual-ISA `.pcbm` v1 + `VMP1` bare-metal lowering targeting BOTH
     `RV64IM` (`ISA_RV64GC = 3`) and `AArch64` (`ISA_AARCH64 = 2`) with 100% branchless
     Q20 fixed-point execution, built-in Stage-0 VCG+LRAT verifiers matching `physproof-system/metal/tcb/`,
     and bit-exact 64-bit two's-complement emulators.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import struct
import zlib
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Exact Q20 / Q4.11 Integer Constants
# ---------------------------------------------------------------------------
Q_SCALE: int = 1048576        # 2^20 internal AffN resolution
Q_WEIGHT_STEP: int = 512      # 2^9 => exact Q4.11 LSB = 1/2048
Q11_SCALE: int = 2048
Q2: int = Q_SCALE * Q_SCALE
Q3: int = Q2 * Q_SCALE
Q4: int = Q2 * Q2
Q5: int = Q3 * Q2

SUPPORTED_DIMS: Tuple[int, ...] = (2, 4, 6)
SYSTEM_NAMES: Tuple[str, ...] = ("quadrotor6d", "symplectic4d", "lindblad2q4d")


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
# Exact Fraction-Free Bareiss-Sylvester NxN Integer Linear Algebra
# ---------------------------------------------------------------------------
def is_spd_nxn_int(m: Sequence[Sequence[int]]) -> bool:
    """Exact fraction-free Bareiss-Sylvester SPD test for any symmetric NxN integer matrix.

    By Sylvester's determinant identity, unpivoted Bareiss elimination computes the exact
    leading principal minors Delta_1, ..., Delta_N as successive pivots with exact zero-remainder
    integer division by Delta_{k-1}. Symmetry + all Delta_k > 0 is necessary and sufficient for SPD.
    """
    n = len(m)
    if n == 0 or any(len(row) != n for row in m):
        return False
    for i in range(n):
        row_i = m[i]
        for j in range(i + 1, n):
            if row_i[j] != m[j][i]:
                return False
    a = [list(row) for row in m]
    prev_pivot = 1
    for k in range(n):
        pivot = a[k][k]
        if pivot <= 0:
            return False
        ak = a[k]
        for i in range(k + 1, n):
            ai = a[i]
            aik = ai[k]
            for j in range(k + 1, n):
                num = pivot * ai[j] - aik * ak[j]
                if num % prev_pivot != 0:
                    return False
                ai[j] = num // prev_pivot
        prev_pivot = pivot
    return True


def is_upper_triangular_pos_diag_nxn(t_mat: Sequence[Sequence[int]], dim: int) -> bool:
    """Verify dim x dim matrix is upper-triangular with strictly positive diagonal (det > 0)."""
    if len(t_mat) != dim or any(len(row) != dim for row in t_mat):
        return False
    for i in range(dim):
        if t_mat[i][i] <= 0:
            return False
        for j in range(i):
            if t_mat[i][j] != 0:
                return False
    return True


def compute_pz_exact_nd(
    t_mat: Sequence[Sequence[int]], p_mat: Sequence[Sequence[int]]
) -> Tuple[Tuple[int, ...], ...]:
    """Compute exact integer matrix P_z = T^T P T in Q^3 units for any dimension N."""
    dim = len(p_mat)
    pt = [[sum(p_mat[i][k] * t_mat[k][j] for k in range(dim)) for j in range(dim)] for i in range(dim)]
    return tuple(
        tuple(sum(t_mat[k][i] * pt[k][j] for k in range(dim)) for j in range(dim))
        for i in range(dim)
    )


# ---------------------------------------------------------------------------
# Arbitrary-DOF Exact Outward-Rounded AffN Arithmetic (N in {2, 4, 6})
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class QBox1:
    lo: int
    hi: int

    def nonempty(self) -> bool:
        return self.lo <= self.hi

    def center(self) -> int:
        return (self.lo + self.hi) // 2

    def radius(self) -> int:
        c = (self.lo + self.hi) // 2
        d1 = c - self.lo
        d2 = self.hi - c
        return d1 if d1 >= d2 else d2

    def min_abs(self) -> int:
        if self.lo > 0:
            return self.lo
        if self.hi < 0:
            return -self.hi
        return 0

    def subset(self, other: "QBox1") -> bool:
        return other.lo <= self.lo and self.hi <= other.hi


@dataclass(frozen=True)
class QBoxN:
    axes: Tuple[QBox1, ...]

    @property
    def dim(self) -> int:
        return len(self.axes)

    def nonempty(self) -> bool:
        return bool(self.axes) and all(a.lo <= a.hi for a in self.axes)

    def centers(self) -> Tuple[int, ...]:
        return tuple((a.lo + a.hi) // 2 for a in self.axes)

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
        num = 0
        for k in range(dim):
            num += row[k] * cz[k]
        c0 = num // Q_SCALE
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
    acc = 0
    for c, r in zip(a.coeffs, radii):
        acc += (-c if c < 0 else c) * r
    return (acc + Q_SCALE - 1) // Q_SCALE


def affn_lower(radii: Sequence[int], a: AffN) -> int:
    return a.c0 - affn_lin_radius(radii, a) - a.err


def affn_upper(radii: Sequence[int], a: AffN) -> int:
    return a.c0 + affn_lin_radius(radii, a) + a.err


def affn_rounding_slack(radii: Sequence[int]) -> int:
    """Exact sound rounding upper bound: 1 + ceil(sum(r_k) / Q)."""
    return 1 + (sum(radii) + Q_SCALE - 1) // Q_SCALE


def affn_scale(radii: Sequence[int], k: int, a: AffN) -> AffN:
    ak = -k if k < 0 else k
    return AffN(
        (k * a.c0) // Q_SCALE,
        tuple((k * c) // Q_SCALE for c in a.coeffs),
        (ak * a.err + Q_SCALE - 1) // Q_SCALE + affn_rounding_slack(radii),
    )


def affn_scale_int(k: int, a: AffN) -> AffN:
    ak = -k if k < 0 else k
    return AffN(k * a.c0, tuple(k * c for c in a.coeffs), ak * a.err)


def affn_dot(radii: Sequence[int], ws: Sequence[int], xs: Sequence[AffN]) -> AffN:
    dim = len(radii)
    if not xs:
        return affn_const(dim, 0)
    s0 = 0
    sc = [0] * dim
    serr = 0
    for w, a in zip(ws, xs):
        s0 += w * a.c0
        ac = a.coeffs
        for k in range(dim):
            sc[k] += w * ac[k]
        serr += (-w if w < 0 else w) * a.err
    return AffN(
        s0 // Q_SCALE,
        tuple(v // Q_SCALE for v in sc),
        (serr + Q_SCALE - 1) // Q_SCALE + affn_rounding_slack(radii),
    )


def affn_mul(radii: Sequence[int], a: AffN, b: AffN) -> AffN:
    a0 = a.c0
    b0 = b.c0
    c0 = (a0 * b0) // Q_SCALE
    coeffs = tuple((a0 * cb + b0 * ca) // Q_SCALE for ca, cb in zip(a.coeffs, b.coeffs))
    ma = affn_lin_radius(radii, a)
    mb = affn_lin_radius(radii, b)
    aa0 = -a0 if a0 < 0 else a0
    ab0 = -b0 if b0 < 0 else b0
    e1 = (aa0 * b.err + ab0 * a.err + Q_SCALE - 1) // Q_SCALE
    e2 = ((ma + a.err) * (mb + b.err) + Q_SCALE - 1) // Q_SCALE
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
    lam = (hi * Q_SCALE) // denom
    mu = (-(lam * lo)) // (2 * Q_SCALE)
    r_lo = iabs(lam * lo + Q_SCALE * mu)
    r_zero = iabs(Q_SCALE * mu)
    r_hi = iabs(Q_SCALE * hi - (lam * hi + Q_SCALE * mu))
    e_tri = (max(r_lo, r_zero, r_hi) + Q_SCALE - 1) // Q_SCALE
    s = affn_scale(radii, lam, a)
    return AffN(s.c0 + mu, s.coeffs, s.err + e_tri)


def affn_clamp(radii: Sequence[int], bound: int, a: AffN) -> AffN:
    if bound <= 0:
        return a
    lo = affn_lower(radii, a)
    hi = affn_upper(radii, a)
    if -bound <= lo and hi <= bound:
        return a
    shifted_pos = affn_relu(radii, affn_add_const(a, bound))
    neg_shifted = affn_relu(radii, affn_sub(affn_const(a.dim, 2 * bound), shifted_pos))
    return affn_sub(affn_const(a.dim, bound), neg_shifted)


# ---------------------------------------------------------------------------
# Multi-Input / Multi-Output Q4.11 ReLU MLP Controller
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MLPNQ411:
    """Single-hidden-layer in_dim -> H -> out_dim Q4.11 ReLU MLP controller."""
    in_dim: int
    out_dim: int
    w1: Tuple[Tuple[int, ...], ...]   # shape (H, in_dim)
    b1: Tuple[int, ...]               # shape (H,)
    w2: Tuple[Tuple[int, ...], ...]   # shape (out_dim, H)
    b2: Tuple[int, ...]               # shape (out_dim,)

    @property
    def hidden_dim(self) -> int:
        return len(self.b1)

    def is_valid_q411(self) -> bool:
        if self.in_dim not in SUPPORTED_DIMS or self.out_dim not in (1, 2):
            return False
        h = len(self.b1)
        if len(self.w1) != h or len(self.w2) != self.out_dim or len(self.b2) != self.out_dim:
            return False
        for row in self.w1:
            if len(row) != self.in_dim or not all(is_q4_11_int(w) for w in row):
                return False
        if not all(is_q4_11_int(b) for b in self.b1):
            return False
        for row in self.w2:
            if len(row) != h or not all(is_q4_11_int(w) for w in row):
                return False
        return all(is_q4_11_int(b) for b in self.b2)


def eval_mlpn_aff(radii: Sequence[int], ctrl: MLPNQ411, s_aff: Sequence[AffN]) -> Tuple[AffN, ...]:
    dim = len(radii)
    if ctrl.hidden_dim == 0:
        return tuple(affn_const(dim, b) for b in ctrl.b2)
    h_aff = [
        affn_relu(radii, affn_add_const(affn_dot(radii, row, s_aff), bias))
        for row, bias in zip(ctrl.w1, ctrl.b1)
    ]
    return tuple(
        affn_add_const(affn_dot(radii, w2_row, h_aff), bias_out)
        for w2_row, bias_out in zip(ctrl.w2, ctrl.b2)
    )


def eval_mlpn_exact_q20(
    ctrl: MLPNQ411, s_q20: Sequence[int], u_clamps_q20: Sequence[int] = ()
) -> Tuple[int, ...]:
    """Exact Q20 integer forward pass matching RV64IM & AArch64 ZOH lowerings bit-for-bit."""
    if len(s_q20) != ctrl.in_dim:
        raise ValueError(f"Expected {ctrl.in_dim}D state, got {len(s_q20)}")
    h_acts: List[int] = []
    for row, bias in zip(ctrl.w1, ctrl.b1):
        dot = 0
        for w, s_val in zip(row, s_q20):
            dot += w * s_val
        pre = (dot >> 20) + bias
        h_acts.append(pre if pre > 0 else 0)
    outs: List[int] = []
    for m in range(ctrl.out_dim):
        acc = 0
        for w_out, act in zip(ctrl.w2[m], h_acts):
            acc += w_out * act
        u = (acc >> 20) + ctrl.b2[m]
        bnd = u_clamps_q20[m] if m < len(u_clamps_q20) else 0
        if bnd > 0:
            if u < -bnd:
                u = -bnd
            elif u > bnd:
                u = bnd
        outs.append(u)
    return tuple(outs)


# ---------------------------------------------------------------------------
# System 1: 6D Planar Quadrotor Dynamics (Aff6 + Reference Real)
# ---------------------------------------------------------------------------
def quadrotor6d_zoh_step_aff(
    radii: Sequence[int], p: Dict[str, int], s: Sequence[AffN], u: Sequence[AffN]
) -> Tuple[AffN, ...]:
    """Exact outward-rounded Aff6 enclosure of the nonlinear 6D Planar Quadrotor ZOH step."""
    x, z, th, vx, vz, om = s
    u1, u2 = u
    th2 = affn_sq(radii, th)
    th3 = affn_mul(radii, th2, th)
    sin_th = affn_sub(th, affn_scale(radii, p["c_sin3"], th3))
    one_minus_cos = affn_scale(radii, p["c_cos2"], th2)
    cos_th = affn_sub(affn_const(6, Q_SCALE), one_minus_cos)

    gu1_u1 = affn_scale(radii, p["g_u1"], u1)
    thrust_tot = affn_add_const(gu1_u1, p["g"])
    ax = affn_sub(affn_neg(affn_mul(radii, thrust_tot, sin_th)), affn_scale(radii, p["b_x"], vx))
    az = affn_sub(
        affn_sub(affn_mul(radii, gu1_u1, cos_th), affn_scale(radii, p["g"], one_minus_cos)),
        affn_scale(radii, p["b_z"], vz),
    )
    aom = affn_sub(
        affn_add(affn_scale(radii, p["c_th_g"], sin_th), affn_scale(radii, p["g_u2"], u2)),
        affn_scale(radii, p["b_w"], om),
    )

    h = p["h"]
    vx_n = affn_add(vx, affn_scale(radii, h, ax))
    vz_n = affn_add(vz, affn_scale(radii, h, az))
    om_n = affn_add(om, affn_scale(radii, h, aom))
    x_n = affn_add(x, affn_scale(radii, h, vx_n))
    z_n = affn_add(z, affn_scale(radii, h, vz_n))
    th_n = affn_add(th, affn_scale(radii, h, om_n))
    return (x_n, z_n, th_n, vx_n, vz_n, om_n)


def quadrotor6d_zoh_step_real(
    p: Dict[str, int], s_real: Sequence[float], u_real: Sequence[float]
) -> Tuple[float, ...]:
    x, z, th, vx, vz, om = s_real
    u1_bnd = p["u1_clamp"] / Q_SCALE
    u2_bnd = p["u2_clamp"] / Q_SCALE
    u1 = max(-u1_bnd, min(u1_bnd, u_real[0])) if u1_bnd > 0 else u_real[0]
    u2 = max(-u2_bnd, min(u2_bnd, u_real[1])) if u2_bnd > 0 else u_real[1]
    sin_th = th - (p["c_sin3"] / Q_SCALE) * (th ** 3)
    one_m_cos = (p["c_cos2"] / Q_SCALE) * (th ** 2)
    cos_th = 1.0 - one_m_cos
    g = p["g"] / Q_SCALE
    gu1 = p["g_u1"] / Q_SCALE
    gu2 = p["g_u2"] / Q_SCALE
    ax = -(g + gu1 * u1) * sin_th - (p["b_x"] / Q_SCALE) * vx
    az = (gu1 * u1) * cos_th - g * one_m_cos - (p["b_z"] / Q_SCALE) * vz
    aom = (p["c_th_g"] / Q_SCALE) * sin_th + gu2 * u2 - (p["b_w"] / Q_SCALE) * om
    hf = p["h"] / Q_SCALE
    vx_n = vx + hf * ax
    vz_n = vz + hf * az
    om_n = om + hf * aom
    return (x + hf * vx_n, z + hf * vz_n, th + hf * om_n, vx_n, vz_n, om_n)


# ---------------------------------------------------------------------------
# System 2: 4D Symplectic Stormer-Verlet Coupled Oscillator (Aff4 + Real)
# ---------------------------------------------------------------------------
def _symplectic4d_force_aff(
    radii: Sequence[int], p: Dict[str, int], q1: AffN, q2: AffN
) -> Tuple[AffN, AffN]:
    q1_2 = affn_sq(radii, q1)
    q2_2 = affn_sq(radii, q2)
    q1_3 = affn_mul(radii, q1_2, q1)
    q2_3 = affn_mul(radii, q2_2, q2)
    q1_q2_2 = affn_mul(radii, q1, q2_2)
    q1_2_q2 = affn_mul(radii, q1_2, q2)
    f1 = affn_neg(
        affn_add(
            affn_add(affn_scale(radii, p["w1_sq"], q1), affn_scale(radii, p["kappa"], q2)),
            affn_add(affn_scale(radii, p["alpha"], q1_3), affn_scale(radii, p["beta"], q1_q2_2)),
        )
    )
    f2 = affn_neg(
        affn_add(
            affn_add(affn_scale(radii, p["w2_sq"], q2), affn_scale(radii, p["kappa"], q1)),
            affn_add(affn_scale(radii, p["alpha"], q2_3), affn_scale(radii, p["beta"], q1_2_q2)),
        )
    )
    return f1, f2


def symplectic4d_verlet_step_aff(
    radii: Sequence[int], p: Dict[str, int], s: Sequence[AffN], u: Sequence[AffN]
) -> Tuple[AffN, ...]:
    """Exact discrete symplectic Stormer-Verlet Kick-Drift-Kick step in Aff4."""
    q1, q2, p1, p2 = s
    u0 = u[0]
    b1u = affn_scale(radii, p["b1"], u0)
    b2u = affn_scale(radii, p["b2"], u0)
    f1_0, f2_0 = _symplectic4d_force_aff(radii, p, q1, q2)
    p1_h = affn_add(p1, affn_scale(radii, p["h_half"], affn_add(f1_0, b1u)))
    p2_h = affn_add(p2, affn_scale(radii, p["h_half"], affn_add(f2_0, b2u)))
    q1_n = affn_add(q1, affn_scale(radii, p["h"], p1_h))
    q2_n = affn_add(q2, affn_scale(radii, p["h"], p2_h))
    f1_1, f2_1 = _symplectic4d_force_aff(radii, p, q1_n, q2_n)
    p1_n = affn_add(p1_h, affn_scale(radii, p["h_half"], affn_add(f1_1, b1u)))
    p2_n = affn_add(p2_h, affn_scale(radii, p["h_half"], affn_add(f2_1, b2u)))
    return (q1_n, q2_n, p1_n, p2_n)


def symplectic4d_verlet_step_real(
    p: Dict[str, int], s_real: Sequence[float], u_real: Sequence[float]
) -> Tuple[float, ...]:
    q1, q2, p1, p2 = s_real
    ub = p["u_clamp"] / Q_SCALE
    u0 = max(-ub, min(ub, u_real[0])) if ub > 0 else u_real[0]
    h = p["h"] / Q_SCALE
    hh = p["h_half"] / Q_SCALE
    w1, w2 = p["w1_sq"] / Q_SCALE, p["w2_sq"] / Q_SCALE
    kap, alp, bet = p["kappa"] / Q_SCALE, p["alpha"] / Q_SCALE, p["beta"] / Q_SCALE
    b1, b2 = p["b1"] / Q_SCALE, p["b2"] / Q_SCALE

    def force(a1: float, a2: float) -> Tuple[float, float]:
        return (
            -(w1 * a1 + kap * a2 + alp * (a1 ** 3) + bet * a1 * (a2 ** 2)),
            -(w2 * a2 + kap * a1 + alp * (a2 ** 3) + bet * (a1 ** 2) * a2),
        )

    f1_0, f2_0 = force(q1, q2)
    p1_h = p1 + hh * (f1_0 + b1 * u0)
    p2_h = p2 + hh * (f2_0 + b2 * u0)
    q1_n = q1 + h * p1_h
    q2_n = q2 + h * p2_h
    f1_1, f2_1 = force(q1_n, q2_n)
    p1_n = p1_h + hh * (f1_1 + b1 * u0)
    p2_n = p2_h + hh * (f2_1 + b2 * u0)
    return (q1_n, q2_n, p1_n, p2_n)


def symplectic4d_passive_symplectic_error(p: Dict[str, int], s_real: Sequence[float]) -> float:
    """Measure max |J^T Omega J - Omega| for the passive (u=0) Stormer-Verlet step (exact 0)."""
    eps = 1e-6
    jac = [[0.0] * 4 for _ in range(4)]
    for j in range(4):
        sp = list(s_real)
        sm = list(s_real)
        sp[j] += eps
        sm[j] -= eps
        fp = symplectic4d_verlet_step_real(p, sp, (0.0,))
        fm = symplectic4d_verlet_step_real(p, sm, (0.0,))
        for i in range(4):
            jac[i][j] = (fp[i] - fm[i]) / (2.0 * eps)
    omega = (
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
        (-1.0, 0.0, 0.0, 0.0),
        (0.0, -1.0, 0.0, 0.0),
    )
    max_err = 0.0
    for i in range(4):
        for j in range(4):
            val = sum(jac[a][i] * omega[a][b] * jac[b][j] for a in range(4) for b in range(4))
            err = abs(val - omega[i][j])
            if err > max_err:
                max_err = err
    return max_err


# ---------------------------------------------------------------------------
# System 3: 2-Qubit Lindblad Dissipative Gate / Coherence Controller (Aff4)
# ---------------------------------------------------------------------------
def lindblad2q4d_step_aff(
    radii: Sequence[int], p: Dict[str, int], s: Sequence[AffN], u: Sequence[AffN]
) -> Tuple[AffN, ...]:
    """Exact Aff4 enclosure of 2-qubit Bell-manifold Lindblad coherence step."""
    q1, q2, q3, q4 = s
    u1, u2 = u
    r2 = affn_add(
        affn_add(affn_sq(radii, q1), affn_sq(radii, q2)),
        affn_add(affn_sq(radii, q3), affn_sq(radii, q4)),
    )
    bell_fac = affn_sub(affn_const(4, Q_SCALE), affn_scale(radii, p["c_curv"], r2))
    u1_eff = affn_mul(radii, u1, bell_fac)
    u2_eff = affn_mul(radii, u2, bell_fac)
    kerr_r2 = affn_scale(radii, p["c_kerr"], r2)

    f1 = affn_sub(
        affn_add(
            affn_add(
                affn_add(affn_scale(radii, p["omega_d"], q2), affn_scale(radii, p["j_coup"], q4)),
                affn_scale(radii, p["gamma_leak"], q1),
            ),
            affn_add(affn_scale(radii, p["g1"], u1_eff), affn_scale(radii, p["c_bi"], affn_mul(radii, u1, q3))),
        ),
        affn_mul(radii, kerr_r2, q2),
    )
    f2 = affn_add(
        affn_sub(
            affn_add(
                affn_sub(
                    affn_sub(affn_neg(affn_scale(radii, p["omega_d"], q1)), affn_scale(radii, p["j_coup"], q3)),
                    affn_scale(radii, p["gamma_deph"], q2),
                ),
                affn_scale(radii, p["g2"], u1_eff),
            ),
            affn_scale(radii, p["c_bi"], affn_mul(radii, u1, q4)),
        ),
        affn_mul(radii, kerr_r2, q1),
    )
    f3 = affn_sub(
        affn_sub(
            affn_add(
                affn_add(
                    affn_add(affn_scale(radii, p["j_coup"], q2), affn_scale(radii, p["omega_d"], q4)),
                    affn_scale(radii, p["gamma_leak"], q3),
                ),
                affn_scale(radii, p["g1"], u2_eff),
            ),
            affn_scale(radii, p["c_bi"], affn_mul(radii, u2, q2)),
        ),
        affn_mul(radii, kerr_r2, q4),
    )
    f4 = affn_add(
        affn_add(
            affn_add(
                affn_sub(
                    affn_sub(affn_neg(affn_scale(radii, p["j_coup"], q1)), affn_scale(radii, p["omega_d"], q3)),
                    affn_scale(radii, p["gamma_deph"], q4),
                ),
                affn_scale(radii, p["g2"], u2_eff),
            ),
            affn_scale(radii, p["c_bi"], affn_mul(radii, u2, q1)),
        ),
        affn_mul(radii, kerr_r2, q3),
    )

    h = p["h"]
    return (
        affn_add(q1, affn_scale(radii, h, f1)),
        affn_add(q2, affn_scale(radii, h, f2)),
        affn_add(q3, affn_scale(radii, h, f3)),
        affn_add(q4, affn_scale(radii, h, f4)),
    )


def lindblad2q4d_step_real(
    p: Dict[str, int], s_real: Sequence[float], u_real: Sequence[float]
) -> Tuple[float, ...]:
    q1, q2, q3, q4 = s_real
    u1b = p["u1_clamp"] / Q_SCALE
    u2b = p["u2_clamp"] / Q_SCALE
    u1 = max(-u1b, min(u1b, u_real[0])) if u1b > 0 else u_real[0]
    u2 = max(-u2b, min(u2b, u_real[1])) if u2b > 0 else u_real[1]
    h = p["h"] / Q_SCALE
    wd, jc = p["omega_d"] / Q_SCALE, p["j_coup"] / Q_SCALE
    gl, gd = p["gamma_leak"] / Q_SCALE, p["gamma_deph"] / Q_SCALE
    g1, g2 = p["g1"] / Q_SCALE, p["g2"] / Q_SCALE
    cc, cb, ck = p["c_curv"] / Q_SCALE, p["c_bi"] / Q_SCALE, p["c_kerr"] / Q_SCALE
    r2 = q1 * q1 + q2 * q2 + q3 * q3 + q4 * q4
    bf = 1.0 - cc * r2
    u1e, u2e = u1 * bf, u2 * bf
    f1 = wd * q2 + jc * q4 + gl * q1 + g1 * u1e + cb * u1 * q3 - ck * r2 * q2
    f2 = -wd * q1 - jc * q3 - gd * q2 + g2 * u1e - cb * u1 * q4 + ck * r2 * q1
    f3 = jc * q2 + wd * q4 + gl * q3 + g1 * u2e - cb * u2 * q2 - ck * r2 * q4
    f4 = -jc * q1 - wd * q3 - gd * q4 + g2 * u2e + cb * u2 * q1 + ck * r2 * q3
    return (q1 + h * f1, q2 + h * f2, q3 + h * f3, q4 + h * f4)


STEP_AFF_REGISTRY: Dict[str, Callable[[Sequence[int], Dict[str, int], Sequence[AffN], Sequence[AffN]], Tuple[AffN, ...]]] = {
    "quadrotor6d": quadrotor6d_zoh_step_aff,
    "symplectic4d": symplectic4d_verlet_step_aff,
    "lindblad2q4d": lindblad2q4d_step_aff,
}

STEP_REAL_REGISTRY: Dict[str, Callable[[Dict[str, int], Sequence[float], Sequence[float]], Tuple[float, ...]]] = {
    "quadrotor6d": quadrotor6d_zoh_step_real,
    "symplectic4d": symplectic4d_verlet_step_real,
    "lindblad2q4d": lindblad2q4d_step_real,
}


# ---------------------------------------------------------------------------
# Exact N-DOF Quadratic Lyapunov Bounds & Contraction Difference Upper Bound
# ---------------------------------------------------------------------------
def quad_lyap_zbox_lower_q20_nd(
    box_z: QBoxN, pz_q3: Sequence[Sequence[int]], lam_min_q20: int = 0
) -> int:
    """Exact Q20 lower bound on V(Tz) over N-D box_z."""
    dim = box_z.dim
    cz = box_z.centers()
    rz = box_z.radii()
    c_val = 0
    lin = 0
    for i in range(dim):
        row = pz_q3[i]
        pzc_i = 0
        for j in range(dim):
            pzc_i += row[j] * cz[j]
        c_val += cz[i] * pzc_i
        lin += (-pzc_i if pzc_i < 0 else pzc_i) * rz[i]
    lb_tangent = (c_val - 2 * lin) // Q4
    if lam_min_q20 > 0:
        min_sq = 0
        for a in box_z.axes:
            m = a.min_abs()
            min_sq += m * m
        lb_sphere = (lam_min_q20 * min_sq) // Q2
        return lb_tangent if lb_tangent >= lb_sphere else lb_sphere
    return lb_tangent


def quad_lyap_zbox_upper_q20_nd(box_z: QBoxN, pz_q3: Sequence[Sequence[int]]) -> int:
    """Exact Q20 upper bound on V(Tz) over N-D box_z via all 2^N convex vertices."""
    dim = box_z.dim
    ax = box_z.axes
    # Gray code: each vertex differs from the one before in one coordinate, so the exact value needs `dim` steps
    # and not `dim`^2. grad[k] is the k-th entry of (P + P^T) z.
    both = [[pz_q3[k][j] + pz_q3[j][k] for j in range(dim)] for k in range(dim)]
    z = [a.lo for a in ax]
    grad = [sum(b * v for b, v in zip(row, z)) for row in both]
    val_q5 = sum(z[i] * sum(p * v for p, v in zip(pz_q3[i], z)) for i in range(dim))
    max_q5 = val_q5
    for step in range(1, 1 << dim):
        k = (step & -step).bit_length() - 1
        delta = ax[k].hi - z[k] if z[k] == ax[k].lo else ax[k].lo - z[k]
        val_q5 += delta * grad[k] + delta * delta * pz_q3[k][k]
        z[k] += delta
        grad = [g + delta * b for g, b in zip(grad, both[k])]
        if val_q5 > max_q5:
            max_q5 = val_q5
    return (max_q5 + Q4 - 1) // Q4


def affn_quad_diff_upper_q20(
    radii: Sequence[int],
    p_mat: Sequence[Sequence[int]],
    a_vec: Sequence[AffN],
    s_vec: Sequence[AffN],
    rho_q20: int,
) -> int:
    """Exact Q20 upper bound on V(a) - (rho_q20 / Q) * V(s) using exact Q^6 integer algebra."""
    dim = len(radii)
    a0 = [a.c0 for a in a_vec]
    s0 = [s.c0 for s in s_vec]
    ja = [a.coeffs for a in a_vec]
    js = [s.coeffs for s in s_vec]
    ea = [a.err for a in a_vec]
    es = [s.err for s in s_vec]

    pa0 = [0] * dim
    ps0 = [0] * dim
    k0_a = 0
    k0_s = 0
    for i in range(dim):
        row = p_mat[i]
        va = 0
        vs = 0
        for j in range(dim):
            pij = row[j]
            va += pij * a0[j]
            vs += pij * s0[j]
        pa0[i] = va
        ps0[i] = vs
        k0_a += a0[i] * va
        k0_s += s0[i] * vs
    k0 = Q3 * k0_a - Q2 * rho_q20 * k0_s

    pja = [[0] * dim for _ in range(dim)]
    pjs = [[0] * dim for _ in range(dim)]
    for i in range(dim):
        row = p_mat[i]
        pja_i = pja[i]
        pjs_i = pjs[i]
        for k in range(dim):
            va = 0
            vs = 0
            for j in range(dim):
                pij = row[j]
                va += pij * ja[j][k]
                vs += pij * js[j][k]
            pja_i[k] = va
            pjs_i[k] = vs

    b_lin = 0
    for k in range(dim):
        la = 0
        ls = 0
        for i in range(dim):
            la += a0[i] * pja[i][k]
            ls += s0[i] * pjs[i][k]
        kk = 2 * Q2 * la - 2 * Q_SCALE * rho_q20 * ls
        b_lin += (-kk if kk < 0 else kk) * radii[k]

    m_mat = [[0] * dim for _ in range(dim)]
    for k in range(dim):
        for l in range(k, dim):
            ma = 0
            ms = 0
            for i in range(dim):
                ma += ja[i][k] * pja[i][l]
                ms += js[i][k] * pjs[i][l]
            val = Q_SCALE * ma - rho_q20 * ms
            m_mat[k][l] = val
            m_mat[l][k] = val

    neg_m = [[-val for val in row] for row in m_mat]
    if is_spd_nxn_int(neg_m):
        b_quad = 0
    else:
        b_quad = 0
        for k in range(dim):
            mk = m_mat[k][k]
            rk = radii[k]
            if mk > 0:
                b_quad += mk * rk * rk
            for l in range(k + 1, dim):
                mkl = m_mat[k][l]
                b_quad += 2 * (-mkl if mkl < 0 else mkl) * rk * radii[l]

    b_err = 0
    for j in range(dim):
        eaj = ea[j]
        if eaj > 0:
            v0 = Q_SCALE * pa0[j]
            wj = -v0 if v0 < 0 else v0
            pja_j = pja[j]
            for k in range(dim):
                v = pja_j[k]
                wj += (-v if v < 0 else v) * radii[k]
            b_err += 2 * Q2 * wj * eaj
    for i in range(dim):
        eai = ea[i]
        if eai > 0:
            row = p_mat[i]
            for j in range(dim):
                eaj = ea[j]
                if eaj > 0:
                    pij = row[j]
                    b_err += Q3 * (-pij if pij < 0 else pij) * eai * eaj

    if rho_q20 > 0:
        for j in range(dim):
            esj = es[j]
            if esj > 0:
                v0 = Q_SCALE * ps0[j]
                wj = -v0 if v0 < 0 else v0
                pjs_j = pjs[j]
                for k in range(dim):
                    v = pjs_j[k]
                    wj += (-v if v < 0 else v) * radii[k]
                b_err += 2 * Q_SCALE * rho_q20 * wj * esj
        for i in range(dim):
            esi = es[i]
            if esi > 0:
                row = p_mat[i]
                for j in range(dim):
                    esj = es[j]
                    if esj > 0:
                        pij = row[j]
                        b_err += Q2 * rho_q20 * (-pij if pij < 0 else pij) * esi * esj

    return (k0 + b_lin + b_quad + b_err + Q5 - 1) // Q5


# ---------------------------------------------------------------------------
# Generic N-DOF Control Certificate Spec, Tree & Zero-Float-Trust Verifiers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ControlCertSpec:
    name: str
    dim: int
    params: Dict[str, int]
    u_clamps_q20: Tuple[int, ...]
    p_mat: Tuple[Tuple[int, ...], ...]
    t_mat: Tuple[Tuple[int, ...], ...]
    lam_min_q20: int
    controller: MLPNQ411
    domain_z: QBoxN
    ball_z: QBoxN
    sublevel_c: int
    c_trap: int
    rho_q20: int
    eta_q20: int

    def pz_q3(self) -> Tuple[Tuple[int, ...], ...]:
        return compute_pz_exact_nd(self.t_mat, self.p_mat)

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


def spec_from_system_payload(
    payload: Dict[str, Any]
) -> Tuple[ControlCertSpec, PolytopeTreeNode, List[Tuple[int, int, int]]]:
    name = str(payload["name"])
    dim = int(payload["dim"])
    out_dim = int(payload["out_dim"])
    params = {str(k): int(v) for k, v in payload["params"].items()}
    u_clamps = tuple(int(x) for x in payload["u_clamps_q20"])
    p_mat = tuple(tuple(int(x) for x in row) for row in payload["P_q20"])
    t_mat = tuple(tuple(int(x) for x in row) for row in payload["T_q20"])
    c = payload["controller"]
    ctrl = MLPNQ411(
        in_dim=dim,
        out_dim=out_dim,
        w1=tuple(tuple(int(x) for x in row) for row in c["w1"]),
        b1=tuple(int(x) for x in c["b1"]),
        w2=tuple(tuple(int(x) for x in row) for row in c["w2"]),
        b2=tuple(int(x) for x in c["b2"]),
    )
    dom = QBoxN(tuple(QBox1(int(a[0]), int(a[1])) for a in payload["domain_z"]))
    ball = QBoxN(tuple(QBox1(int(a[0]), int(a[1])) for a in payload["ball_z"]))
    spec = ControlCertSpec(
        name=name,
        dim=dim,
        params=params,
        u_clamps_q20=u_clamps,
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


def check_spec_valid_nd(spec: ControlCertSpec) -> bool:
    """Verify SPD Lyapunov, invertible parallelotope basis T, Omega_c subset T(domain_z), and Q4.11 weights."""
    dim = spec.dim
    if dim not in SUPPORTED_DIMS or spec.name not in STEP_AFF_REGISTRY:
        return False
    if spec.domain_z.dim != dim or spec.ball_z.dim != dim:
        return False
    if not (spec.domain_z.nonempty() and spec.ball_z.nonempty() and spec.ball_z.subset(spec.domain_z)):
        return False
    if not (0 < spec.eta_q20 and 0 < spec.c_trap <= spec.sublevel_c and 0 < spec.rho_q20 < Q_SCALE):
        return False
    if not (0 < spec.lam_min_q20 and spec.controller.is_valid_q411()):
        return False
    if spec.controller.in_dim != dim or len(spec.u_clamps_q20) != spec.controller.out_dim:
        return False
    if not is_spd_nxn_int(spec.p_mat):
        return False
    if not is_upper_triangular_pos_diag_nxn(spec.t_mat, dim):
        return False
    pz = spec.pz_q3()
    if not is_spd_nxn_int(pz):
        return False
    pz_shifted = [
        [pz[i][j] - (Q2 * spec.lam_min_q20 if i == j else 0) for j in range(dim)]
        for i in range(dim)
    ]
    if not is_spd_nxn_int(pz_shifted):
        return False
    for ax in spec.domain_z.axes:
        if not (ax.lo < 0 < ax.hi):
            return False
        z_min = min(-ax.lo, ax.hi)
        if not (spec.sublevel_c * Q_SCALE < spec.lam_min_q20 * ((z_min * z_min) // Q_SCALE)):
            return False
    return True


def eval_box_exact_nd(
    spec: ControlCertSpec, box_z: QBoxN, pz_q3: Optional[Sequence[Sequence[int]]] = None
) -> Tuple[bool, bool, int]:
    """Return (outside_sublevel, decrease_ok, dv_upper_q20) using exact integer AffN."""
    if not box_z.nonempty():
        return (False, False, 10**18)
    pz = spec.pz_q3() if pz_q3 is None else pz_q3
    v_lo = quad_lyap_zbox_lower_q20_nd(box_z, pz, spec.lam_min_q20)
    if spec.sublevel_c < v_lo:
        return (True, False, -spec.eta_q20 - 1)
    r = box_z.radii()
    s_aff = affn_polytope_state(spec.t_mat, box_z)
    u_raw = eval_mlpn_aff(r, spec.controller, s_aff)
    u_aff = tuple(affn_clamp(r, bnd, ui) for ui, bnd in zip(u_raw, spec.u_clamps_q20))
    step_fn = STEP_AFF_REGISTRY[spec.name]
    s_next = step_fn(r, spec.params, s_aff, u_aff)
    dv_up = affn_quad_diff_upper_q20(r, spec.p_mat, s_next, s_aff, spec.rho_q20)
    ok = (0 < v_lo) and (dv_up <= -spec.eta_q20)
    return (False, ok, dv_up)


def check_ball_trap_nd(spec: ControlCertSpec) -> Tuple[bool, int, int]:
    """Verify inner trap polytope B_r = T(ball_z) satisfies V(s) <= c_trap and V(f(s,u(s))) <= c_trap."""
    pz = spec.pz_q3()
    v_cur_up = quad_lyap_zbox_upper_q20_nd(spec.ball_z, pz)
    r = spec.ball_z.radii()
    s_aff = affn_polytope_state(spec.t_mat, spec.ball_z)
    u_raw = eval_mlpn_aff(r, spec.controller, s_aff)
    u_aff = tuple(affn_clamp(r, bnd, ui) for ui, bnd in zip(u_raw, spec.u_clamps_q20))
    step_fn = STEP_AFF_REGISTRY[spec.name]
    s_next = step_fn(r, spec.params, s_aff, u_aff)
    v_nxt_direct = affn_quad_diff_upper_q20(r, spec.p_mat, s_next, s_aff, 0)
    dv_rho = affn_quad_diff_upper_q20(r, spec.p_mat, s_next, s_aff, spec.rho_q20)
    v_nxt_composed = ediv_ceil(spec.rho_q20 * v_cur_up, Q_SCALE) + dv_rho
    v_nxt_up = v_nxt_direct if v_nxt_direct <= v_nxt_composed else v_nxt_composed
    ok = (spec.c_trap <= spec.sublevel_c) and (v_cur_up <= spec.c_trap) and (v_nxt_up <= spec.c_trap)
    return ok, v_cur_up, v_nxt_up


def verify_tree_exact_nd(spec: ControlCertSpec, tree: PolytopeTreeNode) -> bool:
    """Independently replay and certify 100% of leaves in exact zero-float-trust integer AffN."""
    pz = spec.pz_q3()
    dim = spec.dim
    stack: List[Tuple[QBoxN, PolytopeTreeNode]] = [(spec.domain_z, tree)]
    while stack:
        b, node = stack.pop()
        k = node.kind
        if k == "insideBall":
            if not (b.nonempty() and b.subset(spec.ball_z)):
                return False
        elif k == "outsideSublevel":
            v_lo = quad_lyap_zbox_lower_q20_nd(b, pz, spec.lam_min_q20)
            if not (spec.sublevel_c < v_lo):
                return False
        elif k == "decrease":
            _, ok, _ = eval_box_exact_nd(spec, b, pz)
            if not ok:
                return False
        elif k == "split":
            if node.left is None or node.right is None or not (0 <= node.axis < dim):
                return False
            ax = b.axes[node.axis]
            if not (ax.lo <= node.mid <= ax.hi):
                return False
            lb, rb = b.split(node.axis, node.mid)
            stack.append((rb, node.right))
            stack.append((lb, node.left))
        else:
            return False
    return True


def follow_path_nd(domain: QBoxN, path: Sequence[Tuple[int, int, int]]) -> Optional[QBoxN]:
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


def check_leaf_path_nd(spec: ControlCertSpec, path: Sequence[Tuple[int, int, int]]) -> bool:
    leaf_box = follow_path_nd(spec.domain_z, path)
    if leaf_box is None:
        return False
    _, ok, _ = eval_box_exact_nd(spec, leaf_box)
    return ok


def tamper_spec_bias_1lsb(spec: ControlCertSpec, out_idx: int = 0, sign: int = -1) -> ControlCertSpec:
    b2_list = list(spec.controller.b2)
    b2_list[out_idx] += sign * Q_WEIGHT_STEP
    spec_m = copy.deepcopy(spec)
    object.__setattr__(
        spec_m,
        "controller",
        MLPNQ411(
            spec.controller.in_dim,
            spec.controller.out_dim,
            spec.controller.w1,
            spec.controller.b1,
            spec.controller.w2,
            tuple(b2_list),
        ),
    )
    return spec_m


def tamper_spec_weight_1lsb(
    spec: ControlCertSpec, out_idx: int, hidden_idx: int, sign: int = -1
) -> ControlCertSpec:
    w2_rows = [list(r) for r in spec.controller.w2]
    w2_rows[out_idx][hidden_idx] += sign * Q_WEIGHT_STEP
    spec_m = copy.deepcopy(spec)
    object.__setattr__(
        spec_m,
        "controller",
        MLPNQ411(
            spec.controller.in_dim,
            spec.controller.out_dim,
            spec.controller.w1,
            spec.controller.b1,
            tuple(tuple(r) for r in w2_rows),
            spec.controller.b2,
        ),
    )
    return spec_m


def passive_zero_spec(spec: ControlCertSpec) -> ControlCertSpec:
    spec_p = copy.deepcopy(spec)
    object.__setattr__(
        spec_p,
        "controller",
        MLPNQ411(
            spec.controller.in_dim,
            spec.controller.out_dim,
            (),
            (),
            tuple(() for _ in range(spec.controller.out_dim)),
            tuple(0 for _ in range(spec.controller.out_dim)),
        ),
    )
    return spec_p


def audit_negative_controls_nd(
    spec: ControlCertSpec,
    tree: PolytopeTreeNode,
    tightest_path: Sequence[Tuple[int, int, int]],
    *,
    full_weight_tree_sweep: bool = True,
) -> Dict[str, Any]:
    """Run mandatory 1-LSB (+/-1/2048) tamper and passive u=0 negative controls."""
    pz = spec.pz_q3()
    tight_box = follow_path_nd(spec.domain_z, tightest_path)
    if tight_box is None:
        raise ValueError("tightest_path does not resolve inside domain_z")
    _, clean_ok, clean_dv = eval_box_exact_nd(spec, tight_box, pz)

    spec_bm = tamper_spec_bias_1lsb(spec, out_idx=0, sign=-1)
    spec_bp = tamper_spec_bias_1lsb(spec, out_idx=0, sign=+1)
    _, bm_leaf_ok, bm_leaf_dv = eval_box_exact_nd(spec_bm, tight_box, pz)
    _, bp_leaf_ok, bp_leaf_dv = eval_box_exact_nd(spec_bp, tight_box, pz)
    bm_tree_ok = verify_tree_exact_nd(spec_bm, tree)
    bp_tree_ok = verify_tree_exact_nd(spec_bp, tree)

    w_leaf_rej = 0
    w_tree_rej = 0
    w_total = spec.controller.out_dim * spec.controller.hidden_dim
    for m in range(spec.controller.out_dim):
        for j in range(spec.controller.hidden_dim):
            spec_wm = tamper_spec_weight_1lsb(spec, m, j, sign=-1)
            _, wm_leaf_ok, _ = eval_box_exact_nd(spec_wm, tight_box, pz)
            if not wm_leaf_ok:
                w_leaf_rej += 1
            if full_weight_tree_sweep and not verify_tree_exact_nd(spec_wm, tree):
                w_tree_rej += 1

    spec_pass = passive_zero_spec(spec)
    _, pass_leaf_ok, pass_leaf_dv = eval_box_exact_nd(spec_pass, tight_box, pz)
    pass_tree_ok = verify_tree_exact_nd(spec_pass, tree)

    return {
        "clean_tightest_ok": clean_ok,
        "clean_tightest_dv_q20": clean_dv,
        "bias_1lsb_minus_leaf_rejected": not bm_leaf_ok,
        "bias_1lsb_minus_leaf_dv_q20": bm_leaf_dv,
        "bias_1lsb_plus_leaf_rejected": not bp_leaf_ok,
        "bias_1lsb_plus_leaf_dv_q20": bp_leaf_dv,
        "bias_1lsb_minus_tree_rejected": not bm_tree_ok,
        "bias_1lsb_plus_tree_rejected": not bp_tree_ok,
        "weight_1lsb_minus_leaf_rejected": w_leaf_rej,
        "weight_1lsb_minus_tree_rejected": w_tree_rej,
        "weight_1lsb_total": w_total,
        "passive_u0_leaf_rejected": not pass_leaf_ok,
        "passive_u0_leaf_dv_q20": pass_leaf_dv,
        "passive_u0_tree_rejected": not pass_tree_ok,
    }


# ---------------------------------------------------------------------------
# Zero-Mathlib Lean v4.37.0 Certificate Emitter (`import Init` only, 0 axioms)
# ---------------------------------------------------------------------------
def _fmt_lean_int(n: int) -> str:
    return f"({n})" if n < 0 else str(n)


def _fmt_lean_qbox1(b: QBox1) -> str:
    return f"⟨{_fmt_lean_int(b.lo)}, {_fmt_lean_int(b.hi)}⟩"


def _fmt_lean_qboxn(b: QBoxN) -> str:
    return "[" + ", ".join(_fmt_lean_qbox1(a) for a in b.axes) + "]"


def _fmt_lean_tree_chunked(
    root: PolytopeTreeNode, max_inline_leaves: int = 350
) -> Tuple[List[str], str]:
    """Emit a CertTree with helper definitions for subtrees so Lean 4 elaborates cleanly with zero stack overflow."""
    defs: List[str] = []
    counter = [0]

    def fmt_inline(node: PolytopeTreeNode, indent: int = 2) -> str:
        sp = " " * indent
        if node.kind != "split":
            return f"{sp}.{node.kind}"
        assert node.left is not None and node.right is not None
        if node.left.kind != "split" and node.right.kind != "split":
            line = f"{sp}.split {node.axis} {_fmt_lean_int(node.mid)} .{node.left.kind} .{node.right.kind}"
            if len(line) <= 104:
                return line
        nxt = min(indent + 2, 20)
        l_str = fmt_node(node.left, nxt).lstrip()
        r_str = fmt_node(node.right, nxt).lstrip()
        return f"{sp}.split {node.axis} {_fmt_lean_int(node.mid)}\n{' ' * nxt}({l_str})\n{' ' * nxt}({r_str})"

    def fmt_node(node: PolytopeTreeNode, indent: int = 2) -> str:
        if node.kind == "split" and node.leaf_count() > max_inline_leaves:
            assert node.left is not None and node.right is not None
            l_ref = fmt_node(node.left, 2)
            r_ref = fmt_node(node.right, 2)
            name = f"certSubtree_{counter[0]}"
            counter[0] += 1
            defs.append(
                f"private def {name} : CertTreeN :=\n"
                f"  .split {node.axis} {_fmt_lean_int(node.mid)}\n"
                f"    ({l_ref.lstrip()})\n"
                f"    ({r_ref.lstrip()})"
            )
            return (" " * indent) + name
        return fmt_inline(node, indent)

    root_expr = fmt_node(root, 2)
    return defs, root_expr


def _lean_dynamics_block(name: str) -> Tuple[str, str]:
    """Return (params_struct_and_step_def, params_value_builder_name) for the target system."""
    if name == "quadrotor6d":
        code = """structure SystemParams where
  h : Int
  g : Int
  gU1 : Int
  gU2 : Int
  cThG : Int
  bX : Int
  bZ : Int
  bW : Int
  cSin3 : Int
  cCos2 : Int
  u1Clamp : Int
  u2Clamp : Int

def stepSystemAff (rs : List Int) (p : SystemParams) (s u : List AffN) : List AffN :=
  let z0 := affNConst 6 0
  let x := listGetD s 0 z0
  let z := listGetD s 1 z0
  let th := listGetD s 2 z0
  let vx := listGetD s 3 z0
  let vz := listGetD s 4 z0
  let om := listGetD s 5 z0
  let u1 := listGetD u 0 z0
  let u2 := listGetD u 1 z0
  let th2 := affNMul rs th th
  let th3 := affNMul rs th2 th
  let sinTh := affNSub th (affNScale rs p.cSin3 th3)
  let oneMinusCos := affNScale rs p.cCos2 th2
  let cosTh := affNSub (affNConst 6 qScale) oneMinusCos
  let gu1U1 := affNScale rs p.gU1 u1
  let thrustTot := affNAddConst gu1U1 p.g
  let ax := affNSub (affNNeg (affNMul rs thrustTot sinTh)) (affNScale rs p.bX vx)
  let az := affNSub (affNSub (affNMul rs gu1U1 cosTh) (affNScale rs p.g oneMinusCos)) (affNScale rs p.bZ vz)
  let aom := affNSub (affNAdd (affNScale rs p.cThG sinTh) (affNScale rs p.gU2 u2)) (affNScale rs p.bW om)
  let vxN := affNAdd vx (affNScale rs p.h ax)
  let vzN := affNAdd vz (affNScale rs p.h az)
  let omN := affNAdd om (affNScale rs p.h aom)
  let xN := affNAdd x (affNScale rs p.h vxN)
  let zN := affNAdd z (affNScale rs p.h vzN)
  let thN := affNAdd th (affNScale rs p.h omN)
  [xN, zN, thN, vxN, vzN, omN]"""
        return code, "Quadrotor6DCert"

    if name == "symplectic4d":
        code = """structure SystemParams where
  h : Int
  hHalf : Int
  w1Sq : Int
  w2Sq : Int
  kappa : Int
  alpha : Int
  beta : Int
  b1 : Int
  b2 : Int
  uClamp : Int

def sympForceAff (rs : List Int) (p : SystemParams) (q1 q2 : AffN) : AffN × AffN :=
  let q1_2 := affNMul rs q1 q1
  let q2_2 := affNMul rs q2 q2
  let q1_3 := affNMul rs q1_2 q1
  let q2_3 := affNMul rs q2_2 q2
  let q1q2_2 := affNMul rs q1 q2_2
  let q1_2q2 := affNMul rs q1_2 q2
  let f1 := affNNeg (affNAdd (affNAdd (affNScale rs p.w1Sq q1) (affNScale rs p.kappa q2))
    (affNAdd (affNScale rs p.alpha q1_3) (affNScale rs p.beta q1q2_2)))
  let f2 := affNNeg (affNAdd (affNAdd (affNScale rs p.w2Sq q2) (affNScale rs p.kappa q1))
    (affNAdd (affNScale rs p.alpha q2_3) (affNScale rs p.beta q1_2q2)))
  (f1, f2)

def stepSystemAff (rs : List Int) (p : SystemParams) (s u : List AffN) : List AffN :=
  let z0 := affNConst 4 0
  let q1 := listGetD s 0 z0
  let q2 := listGetD s 1 z0
  let p1 := listGetD s 2 z0
  let p2 := listGetD s 3 z0
  let u0 := listGetD u 0 z0
  let b1u := affNScale rs p.b1 u0
  let b2u := affNScale rs p.b2 u0
  let (f1_0, f2_0) := sympForceAff rs p q1 q2
  let p1H := affNAdd p1 (affNScale rs p.hHalf (affNAdd f1_0 b1u))
  let p2H := affNAdd p2 (affNScale rs p.hHalf (affNAdd f2_0 b2u))
  let q1N := affNAdd q1 (affNScale rs p.h p1H)
  let q2N := affNAdd q2 (affNScale rs p.h p2H)
  let (f1_1, f2_1) := sympForceAff rs p q1N q2N
  let p1N := affNAdd p1H (affNScale rs p.hHalf (affNAdd f1_1 b1u))
  let p2N := affNAdd p2H (affNScale rs p.hHalf (affNAdd f2_1 b2u))
  [q1N, q2N, p1N, p2N]"""
        return code, "Symplectic4DCert"

    if name == "lindblad2q4d":
        code = """structure SystemParams where
  h : Int
  omegaD : Int
  jCoup : Int
  gammaLeak : Int
  gammaDeph : Int
  g1 : Int
  g2 : Int
  cCurv : Int
  cBi : Int
  cKerr : Int
  u1Clamp : Int
  u2Clamp : Int

def stepSystemAff (rs : List Int) (p : SystemParams) (s u : List AffN) : List AffN :=
  let z0 := affNConst 4 0
  let q1 := listGetD s 0 z0
  let q2 := listGetD s 1 z0
  let q3 := listGetD s 2 z0
  let q4 := listGetD s 3 z0
  let u1 := listGetD u 0 z0
  let u2 := listGetD u 1 z0
  let r2 := affNAdd (affNAdd (affNMul rs q1 q1) (affNMul rs q2 q2))
    (affNAdd (affNMul rs q3 q3) (affNMul rs q4 q4))
  let bellFac := affNSub (affNConst 4 qScale) (affNScale rs p.cCurv r2)
  let u1Eff := affNMul rs u1 bellFac
  let u2Eff := affNMul rs u2 bellFac
  let kerrR2 := affNScale rs p.cKerr r2
  let f1 := affNSub
    (affNAdd (affNAdd (affNAdd (affNScale rs p.omegaD q2) (affNScale rs p.jCoup q4))
      (affNScale rs p.gammaLeak q1))
      (affNAdd (affNScale rs p.g1 u1Eff) (affNScale rs p.cBi (affNMul rs u1 q3))))
    (affNMul rs kerrR2 q2)
  let f2 := affNAdd
    (affNSub (affNAdd (affNSub (affNSub (affNNeg (affNScale rs p.omegaD q1)) (affNScale rs p.jCoup q3))
      (affNScale rs p.gammaDeph q2)) (affNScale rs p.g2 u1Eff))
      (affNScale rs p.cBi (affNMul rs u1 q4)))
    (affNMul rs kerrR2 q1)
  let f3 := affNSub
    (affNSub (affNAdd (affNAdd (affNAdd (affNScale rs p.jCoup q2) (affNScale rs p.omegaD q4))
      (affNScale rs p.gammaLeak q3)) (affNScale rs p.g1 u2Eff))
      (affNScale rs p.cBi (affNMul rs u2 q2)))
    (affNMul rs kerrR2 q4)
  let f4 := affNAdd
    (affNAdd (affNAdd (affNSub (affNSub (affNNeg (affNScale rs p.jCoup q1)) (affNScale rs p.omegaD q3))
      (affNScale rs p.gammaDeph q4)) (affNScale rs p.g2 u2Eff))
      (affNScale rs p.cBi (affNMul rs u2 q1)))
    (affNMul rs kerrR2 q3)
  [affNAdd q1 (affNScale rs p.h f1), affNAdd q2 (affNScale rs p.h f2),
   affNAdd q3 (affNScale rs p.h f3), affNAdd q4 (affNScale rs p.h f4)]"""
        return code, "Lindblad2Q4DCert"

    raise ValueError(f"Unsupported Lean 4 certificate system: {name}")


def _fmt_lean_params(name: str, p: Dict[str, int]) -> str:
    if name == "quadrotor6d":
        keys = ("h", "g", "g_u1", "g_u2", "c_th_g", "b_x", "b_z", "b_w", "c_sin3", "c_cos2", "u1_clamp", "u2_clamp")
    elif name == "symplectic4d":
        keys = ("h", "h_half", "w1_sq", "w2_sq", "kappa", "alpha", "beta", "b1", "b2", "u_clamp")
    elif name == "lindblad2q4d":
        keys = ("h", "omega_d", "j_coup", "gamma_leak", "gamma_deph", "g1", "g2", "c_curv", "c_bi", "c_kerr", "u1_clamp", "u2_clamp")
    else:
        raise ValueError(f"Unknown system {name}")
    return "⟨" + ", ".join(_fmt_lean_int(p[k]) for k in keys) + "⟩"


def emit_lean4_system_cert(
    spec: ControlCertSpec,
    tree: PolytopeTreeNode,
    tightest_path: Sequence[Tuple[int, int, int]],
    *,
    include_full_tree_def: bool = True,
) -> str:
    """Emit standalone zero-Mathlib (`import Init` only, 0 axioms, 0 sorry, 0 native_decide)
    Lean v4.37.0 certificate module for `quadrotor6d`, `symplectic4d`, or `lindblad2q4d`.

    The Lean theorems cover the spec, the ball trap, the tightest leaf and the leaf count, not every
    leaf: the whole tree is replayed only by `verify_tree_exact_nd` here.
    Fails closed if exact integer verification or mandatory negative controls fail before emission.
    """
    if not check_spec_valid_nd(spec):
        raise ValueError(f"Refusing to emit Lean 4 cert for {spec.name}: check_spec_valid_nd failed")
    trap_ok, _, _ = check_ball_trap_nd(spec)
    if not trap_ok:
        raise ValueError(f"Refusing to emit Lean 4 cert for {spec.name}: check_ball_trap_nd failed")
    if not verify_tree_exact_nd(spec, tree):
        raise ValueError(f"Refusing to emit Lean 4 cert for {spec.name}: verify_tree_exact_nd failed")
    if not check_leaf_path_nd(spec, tightest_path):
        raise ValueError(f"Refusing to emit Lean 4 cert for {spec.name}: tightest_path failed")

    neg = audit_negative_controls_nd(spec, tree, tightest_path, full_weight_tree_sweep=False)
    if not neg["passive_u0_leaf_rejected"] or not neg["passive_u0_tree_rejected"]:
        raise ValueError(f"Refusing to emit Lean 4 cert for {spec.name}: passive u=0 not rejected")
    if not (neg["bias_1lsb_minus_leaf_rejected"] or neg["bias_1lsb_plus_leaf_rejected"]):
        raise ValueError(f"Refusing to emit Lean 4 cert for {spec.name}: 1-LSB bias tamper not rejected on tightest leaf")

    tamper_sign = "-" if neg["bias_1lsb_minus_leaf_rejected"] else "+"
    dyn_code, ns_suffix = _lean_dynamics_block(spec.name)
    c = spec.controller
    w1_rows = ",\n    ".join("[" + ", ".join(_fmt_lean_int(x) for x in row) + "]" for row in c.w1)
    b1_str = "[" + ", ".join(_fmt_lean_int(x) for x in c.b1) + "]"
    w2_rows = ",\n    ".join("[" + ", ".join(_fmt_lean_int(x) for x in row) + "]" for row in c.w2)
    b2_str = "[" + ", ".join(_fmt_lean_int(x) for x in c.b2) + "]"
    b2_tampered_str = "[" + ", ".join(
        _fmt_lean_int(b + (-Q_WEIGHT_STEP if tamper_sign == "-" else Q_WEIGHT_STEP) if idx == 0 else b)
        for idx, b in enumerate(c.b2)
    ) + "]"
    p_rows = ",\n    ".join("[" + ", ".join(_fmt_lean_int(x) for x in row) + "]" for row in spec.p_mat)
    t_rows = ",\n    ".join("[" + ", ".join(_fmt_lean_int(x) for x in row) + "]" for row in spec.t_mat)
    clamps_str = "[" + ", ".join(_fmt_lean_int(x) for x in spec.u_clamps_q20) + "]"
    path_str = ",\n    ".join(f"⟨{axis}, {side}, {_fmt_lean_int(mid)}⟩" for axis, side, mid in tightest_path)
    zero_w2 = "[" + ", ".join("[]" for _ in range(c.out_dim)) + "]"
    zero_b2 = "[" + ", ".join("0" for _ in range(c.out_dim)) + "]"

    leaf_cnt = tree.leaf_count()
    if include_full_tree_def:
        sub_defs, root_expr = _fmt_lean_tree_chunked(tree, max_inline_leaves=300)
        tree_section = (
            ("\n\n".join(sub_defs) + "\n\n" if sub_defs else "")
            + f"def systemCertTree : CertTreeN :=\n{root_expr}\n\n"
            + f"theorem {spec.name}_cert_leaf_count : systemCertTree.leafCount = {leaf_cnt} := by\n  rfl"
        )
    else:
        tree_section = f"def systemCertLeafCount : Nat := {leaf_cnt}"

    return f"""import Init

/-! Track 2 Lane 1 Phase 2 — {spec.name} ({spec.dim}D -> {c.hidden_dim} -> {c.out_dim}) Q4.11 Polytope CROWN Certificate.
Zero Mathlib dependencies (`import Init` only), 0 axioms, 0 sorry, 0 native_decide.
Exact `Q20 = 2^20` outward-rounded `AffN` arithmetic over oblique Cholesky parallelotopes `s = (T / 2^20) z`.
Lean checks the spec, the ball trap, the tightest leaf and the leaf count. No theorem below checks the
other leaves: the whole tree was replayed only in Python (`control/polytope_crown_6d.py`). -/

namespace PhysProof.NeuralControl.{ns_suffix}

def qScale : Int := {Q_SCALE}
def qWeightStep : Int := {Q_WEIGHT_STEP}
def qScale2 : Int := qScale * qScale
def qScale3 : Int := qScale2 * qScale
def qScale4 : Int := qScale2 * qScale2
def qScale5 : Int := qScale3 * qScale2
def sysDim : Nat := {spec.dim}

def edivFloor (a s : Int) : Int := Int.ediv a s
def edivCeil (a s : Int) : Int := Int.ediv (a + s - 1) s
def iabs (x : Int) : Int := if x < 0 then -x else x
def imax (a b : Int) : Int := if a <= b then b else a
def imin (a b : Int) : Int := if a <= b then a else b
def ieq (a b : Int) : Bool := a <= b && b <= a

def listGetD (xs : List α) (i : Nat) (d : α) : α :=
  match xs with
  | [] => d
  | x :: rest =>
    match i with
    | 0 => x
    | n + 1 => listGetD rest n d

def listGetOpt (xs : List α) (i : Nat) : Option α :=
  match xs with
  | [] => none
  | x :: rest =>
    match i with
    | 0 => some x
    | n + 1 => listGetOpt rest n

def listSet (xs : List α) (i : Nat) (v : α) : List α :=
  match xs with
  | [] => []
  | x :: rest =>
    match i with
    | 0 => v :: rest
    | n + 1 => x :: listSet rest n v

structure QBox1 where
  lo : Int
  hi : Int

def QBox1.nonempty (b : QBox1) : Bool := b.lo <= b.hi
def QBox1.center (b : QBox1) : Int := edivFloor (b.lo + b.hi) 2
def QBox1.radius (b : QBox1) : Int :=
  let c := b.center
  imax (c - b.lo) (b.hi - c)
def QBox1.subset (a b : QBox1) : Bool := b.lo <= a.lo && a.hi <= b.hi
def QBox1.minAbs (b : QBox1) : Int :=
  if 0 < b.lo then b.lo else if b.hi < 0 then -b.hi else 0

def qBoxNonempty (b : List QBox1) : Bool :=
  !b.isEmpty && b.all QBox1.nonempty

def qBoxSubset (a b : List QBox1) : Bool :=
  a.length == b.length && (List.zip a b).all fun (x, y) => x.subset y

def qBoxSplit (b : List QBox1) (axis : Nat) (mid : Int) : Option (List QBox1 × List QBox1) :=
  match listGetOpt b axis with
  | none => none
  | some ax =>
    if ax.lo <= mid && mid <= ax.hi then
      some (listSet b axis ⟨ax.lo, mid⟩, listSet b axis ⟨mid, ax.hi⟩)
    else none

structure AffN where
  c0 : Int
  coeffs : List Int
  err : Int

def affNConst (dim : Nat) (c : Int) : AffN := ⟨c, List.replicate dim 0, 0⟩
def affNAdd (a b : AffN) : AffN :=
  ⟨a.c0 + b.c0, List.zipWith (· + ·) a.coeffs b.coeffs, a.err + b.err⟩
def affNSub (a b : AffN) : AffN :=
  ⟨a.c0 - b.c0, List.zipWith (· - ·) a.coeffs b.coeffs, a.err + b.err⟩
def affNNeg (a : AffN) : AffN :=
  ⟨-a.c0, a.coeffs.map (- ·), a.err⟩
def affNAddConst (a : AffN) (k : Int) : AffN := ⟨a.c0 + k, a.coeffs, a.err⟩

def affNLinRadius (rs : List Int) (a : AffN) : Int :=
  let acc := (List.zip a.coeffs rs).foldl (fun s (c, r) => s + iabs c * r) 0
  edivCeil acc qScale

def affNLower (rs : List Int) (a : AffN) : Int := a.c0 - affNLinRadius rs a - a.err
def affNUpper (rs : List Int) (a : AffN) : Int := a.c0 + affNLinRadius rs a + a.err

def affNRoundingSlack (rs : List Int) : Int :=
  1 + edivCeil (rs.foldl (· + ·) 0) qScale

def affNScale (rs : List Int) (k : Int) (a : AffN) : AffN :=
  ⟨edivFloor (k * a.c0) qScale,
   a.coeffs.map (fun c => edivFloor (k * c) qScale),
   edivCeil (iabs k * a.err) qScale + affNRoundingSlack rs⟩

def affNMul (rs : List Int) (a b : AffN) : AffN :=
  let c0 := edivFloor (a.c0 * b.c0) qScale
  let coeffs := List.zipWith (fun ca cb => edivFloor (a.c0 * cb + b.c0 * ca) qScale) a.coeffs b.coeffs
  let ma := affNLinRadius rs a
  let mb := affNLinRadius rs b
  let e1 := edivCeil (iabs a.c0 * b.err + iabs b.c0 * a.err) qScale
  let e2 := edivCeil ((ma + a.err) * (mb + b.err)) qScale
  ⟨c0, coeffs, e1 + e2 + affNRoundingSlack rs⟩

def affNReLU (rs : List Int) (a : AffN) : AffN :=
  let lo := affNLower rs a
  let hi := affNUpper rs a
  if 0 <= lo then a
  else if hi <= 0 then affNConst a.coeffs.length 0
  else
    let denom := hi - lo
    let lam := edivFloor (hi * qScale) denom
    let mu := edivFloor (-(lam * lo)) (2 * qScale)
    let rLo := iabs (lam * lo + qScale * mu)
    let rZero := iabs (qScale * mu)
    let rHi := iabs (qScale * hi - (lam * hi + qScale * mu))
    let eTri := edivCeil (imax rLo (imax rZero rHi)) qScale
    let s := affNScale rs lam a
    ⟨s.c0 + mu, s.coeffs, s.err + eTri⟩

def affNClamp (rs : List Int) (bound : Int) (a : AffN) : AffN :=
  if bound <= 0 then a
  else
    let lo := affNLower rs a
    let hi := affNUpper rs a
    if -bound <= lo && hi <= bound then a
    else
      let d := a.coeffs.length
      let shiftedPos := affNReLU rs (affNAddConst a bound)
      let negShifted := affNReLU rs (affNSub (affNConst d (2 * bound)) shiftedPos)
      affNSub (affNConst d bound) negShifted

def affNDotGo (rs : List Int) (ws : List Int) (xs : List AffN) (s0 : Int) (sc : List Int) (serr : Int) : AffN :=
  match ws with
  | [] =>
    ⟨edivFloor s0 qScale, sc.map (fun v => edivFloor v qScale), edivCeil serr qScale + affNRoundingSlack rs⟩
  | w :: wr =>
    match xs with
    | [] =>
      ⟨edivFloor s0 qScale, sc.map (fun v => edivFloor v qScale), edivCeil serr qScale + affNRoundingSlack rs⟩
    | a :: xr =>
      affNDotGo rs wr xr (s0 + w * a.c0) (List.zipWith (fun acc c => acc + w * c) sc a.coeffs) (serr + iabs w * a.err)

def affNDot (rs : List Int) (ws : List Int) (xs : List AffN) : AffN :=
  let dim := rs.length
  if xs.isEmpty then affNConst dim 0
  else affNDotGo rs ws xs 0 (List.replicate dim 0) 0

def matAt (m : List (List Int)) (i j : Nat) : Int :=
  listGetD (listGetD m i []) j 0

def bareissStep (n k : Nat) (prevPivot : Int) (a : List (List Int)) : Option (Int × List (List Int)) :=
  let pivot := matAt a k k
  if pivot <= 0 then none
  else
    let okDiv := (List.range n).all fun i =>
      if i <= k then true
      else
        let aik := matAt a i k
        (List.range n).all fun j =>
          if j <= k then true
          else ieq (Int.emod (pivot * matAt a i j - aik * matAt a k j) prevPivot) 0
    if !okDiv then none
    else
      let aNext := (List.range n).map fun i =>
        if i <= k then listGetD a i []
        else
          let aik := matAt a i k
          (List.range n).map fun j =>
            if j <= k then matAt a i j
            else Int.ediv (pivot * matAt a i j - aik * matAt a k j) prevPivot
      some (pivot, aNext)

def isSpdNxN (n : Nat) (m : List (List Int)) : Bool :=
  if m.length != n || !(m.all fun r => r.length == n) then false
  else
    let sym := (List.range n).all fun i =>
      (List.range n).all fun j => ieq (matAt m i j) (matAt m j i)
    if !sym then false
    else
      let finalState := (List.range n).foldl (fun st k =>
        match st with
        | none => none
        | some (prev, cur) => bareissStep n k prev cur) (some (1, m))
      finalState.isSome

def isUpperTriPosDiag (n : Nat) (t : List (List Int)) : Bool :=
  t.length == n && (t.all fun r => r.length == n) &&
  (List.range n).all fun i =>
    0 < matAt t i i && (List.range i).all fun j => ieq (matAt t i j) 0

def isQ411Int (w : Int) : Bool :=
  ieq (Int.emod w qWeightStep) 0 && -32768 * qWeightStep <= w && w <= 32767 * qWeightStep

structure MLPNQ411 where
  inDim : Nat
  outDim : Nat
  w1 : List (List Int)
  b1 : List Int
  w2 : List (List Int)
  b2 : List Int

def isQ411MLPN (c : MLPNQ411) : Bool :=
  c.w1.length == c.b1.length &&
  c.w2.length == c.outDim && c.b2.length == c.outDim &&
  c.w1.all (fun row => row.length == c.inDim && row.all isQ411Int) &&
  c.b1.all isQ411Int &&
  c.w2.all (fun row => row.length == c.b1.length && row.all isQ411Int) &&
  c.b2.all isQ411Int

def computePz (n : Nat) (tMat pMat : List (List Int)) : List (List Int) :=
  let pt := (List.range n).map fun i =>
    (List.range n).map fun j =>
      (List.range n).foldl (fun acc k => acc + matAt pMat i k * matAt tMat k j) 0
  (List.range n).map fun i =>
    (List.range n).map fun j =>
      (List.range n).foldl (fun acc k => acc + matAt tMat k i * matAt pt k j) 0

def affNPolytopeState (tMat : List (List Int)) (bz : List QBox1) : List AffN :=
  let cs := bz.map QBox1.center
  let n := bz.length
  (List.range n).map fun i =>
    let row := listGetD tMat i (List.replicate n 0)
    let num := (List.zip row cs).foldl (fun acc (t, c) => acc + t * c) 0
    let err := if ieq (Int.emod num qScale) 0 then 0 else 1
    ⟨edivFloor num qScale, row, err⟩

def evalMLPNAff (rs : List Int) (c : MLPNQ411) (sAff : List AffN) : List AffN :=
  if c.b1.isEmpty then c.b2.map (affNConst rs.length)
  else
    let hAff := (List.zip c.w1 c.b1).map fun (row, bias) =>
      affNReLU rs (affNAddConst (affNDot rs row sAff) bias)
    (List.zip c.w2 c.b2).map fun (w2Row, bOut) =>
      affNAddConst (affNDot rs w2Row hAff) bOut

{dyn_code}

structure ControlCertSpec where
  params : SystemParams
  uClamps : List Int
  pMat : List (List Int)
  tMat : List (List Int)
  lamMinQ20 : Int
  controller : MLPNQ411
  domainZ : List QBox1
  ballZ : List QBox1
  sublevelC : Int
  cTrap : Int
  rhoQ20 : Int
  etaQ20 : Int

structure SplitStepN where
  axis : Nat
  side : Nat
  mid : Int

inductive CertTreeN where
  | insideBall
  | outsideSublevel
  | decrease
  | split (axis : Nat) (mid : Int) (left right : CertTreeN)

def CertTreeN.leafCount : CertTreeN -> Nat
  | .insideBall => 1
  | .outsideSublevel => 1
  | .decrease => 1
  | .split _ _ l r => l.leafCount + r.leafCount

def followPathN : List QBox1 -> List SplitStepN -> Option (List QBox1)
  | cur, [] => some cur
  | cur, st :: rest =>
    match qBoxSplit cur st.axis st.mid with
    | some (lb, rb) =>
      if st.side == 0 then followPathN lb rest
      else if st.side == 1 then followPathN rb rest
      else none
    | none => none

def quadLyapZBoxLower (bz : List QBox1) (pz : List (List Int)) (lamMin : Int) : Int :=
  let n := bz.length
  let cs := bz.map QBox1.center
  let rs := bz.map QBox1.radius
  let pzc := (List.range n).map fun i =>
    (List.range n).foldl (fun acc j => acc + matAt pz i j * listGetD cs j 0) 0
  let cVal := (List.range n).foldl (fun acc i => acc + listGetD cs i 0 * listGetD pzc i 0) 0
  let lin := 2 * (List.range n).foldl (fun acc k => acc + iabs (listGetD pzc k 0) * listGetD rs k 0) 0
  let lbTan := edivFloor (cVal - lin) qScale4
  let minSq := bz.foldl (fun acc b => let m := b.minAbs; acc + m * m) 0
  let lbSph := edivFloor (lamMin * minSq) qScale2
  imax lbTan lbSph

def quadLyapVertMax (pz : List (List Int)) : List QBox1 -> List Int -> Int
  | [], revZ =>
    let z := revZ.reverse
    let n := z.length
    (List.range n).foldl (fun acc i =>
      acc + (List.range n).foldl (fun a2 j =>
        a2 + listGetD z i 0 * matAt pz i j * listGetD z j 0) 0) 0
  | b :: rest, revZ =>
    imax (quadLyapVertMax pz rest (b.lo :: revZ)) (quadLyapVertMax pz rest (b.hi :: revZ))

def quadLyapZBoxUpper (bz : List QBox1) (pz : List (List Int)) : Int :=
  edivCeil (quadLyapVertMax pz bz []) qScale4

def affNQuadDiffUpper (rs : List Int) (pMat : List (List Int)) (aVec sVec : List AffN) (rhoQ20 : Int) : Int :=
  let n := rs.length
  let z0 := affNConst n 0
  let a0 := (List.range n).map fun i => (listGetD aVec i z0).c0
  let s0 := (List.range n).map fun i => (listGetD sVec i z0).c0
  let ea := (List.range n).map fun i => (listGetD aVec i z0).err
  let es := (List.range n).map fun i => (listGetD sVec i z0).err
  let ja (i k : Nat) : Int := listGetD (listGetD aVec i z0).coeffs k 0
  let js (i k : Nat) : Int := listGetD (listGetD sVec i z0).coeffs k 0
  let pa0 := (List.range n).map fun i =>
    (List.range n).foldl (fun acc j => acc + matAt pMat i j * listGetD a0 j 0) 0
  let ps0 := (List.range n).map fun i =>
    (List.range n).foldl (fun acc j => acc + matAt pMat i j * listGetD s0 j 0) 0
  let k0A := (List.range n).foldl (fun acc i => acc + listGetD a0 i 0 * listGetD pa0 i 0) 0
  let k0S := (List.range n).foldl (fun acc i => acc + listGetD s0 i 0 * listGetD ps0 i 0) 0
  let k0 := qScale3 * k0A - qScale2 * rhoQ20 * k0S
  let pja := (List.range n).map fun i =>
    (List.range n).map fun k =>
      (List.range n).foldl (fun acc j => acc + matAt pMat i j * ja j k) 0
  let pjs := (List.range n).map fun i =>
    (List.range n).map fun k =>
      (List.range n).foldl (fun acc j => acc + matAt pMat i j * js j k) 0
  let bLin := (List.range n).foldl (fun acc k =>
    let la := (List.range n).foldl (fun a2 i => a2 + listGetD a0 i 0 * matAt pja i k) 0
    let ls := (List.range n).foldl (fun a2 i => a2 + listGetD s0 i 0 * matAt pjs i k) 0
    acc + iabs (2 * qScale2 * la - 2 * qScale * rhoQ20 * ls) * listGetD rs k 0) 0
  let mMat := (List.range n).map fun k =>
    (List.range n).map fun l =>
      let ma := (List.range n).foldl (fun a2 i => a2 + ja i k * matAt pja i l) 0
      let ms := (List.range n).foldl (fun a2 i => a2 + js i k * matAt pjs i l) 0
      qScale * ma - rhoQ20 * ms
  let negM := (List.range n).map fun i => (List.range n).map fun j => -(matAt mMat i j)
  let bQuad :=
    if isSpdNxN n negM then 0
    else
      (List.range n).foldl (fun acc k =>
        let rk := listGetD rs k 0
        let diag := let mk := matAt mMat k k; if 0 < mk then mk * rk * rk else 0
        let off := (List.range n).foldl (fun a2 l =>
          if k < l then a2 + 2 * iabs (matAt mMat k l) * rk * listGetD rs l 0 else a2) 0
        acc + diag + off) 0
  let bErrA1 := (List.range n).foldl (fun acc j =>
    let ej := listGetD ea j 0
    if 0 < ej then
      let wj := iabs (qScale * listGetD pa0 j 0) +
        (List.range n).foldl (fun a2 k => a2 + iabs (matAt pja j k) * listGetD rs k 0) 0
      acc + 2 * qScale2 * wj * ej
    else acc) 0
  let bErrA2 := (List.range n).foldl (fun acc i =>
    let ei := listGetD ea i 0
    if 0 < ei then
      acc + (List.range n).foldl (fun a2 j =>
        a2 + qScale3 * iabs (matAt pMat i j) * ei * listGetD ea j 0) 0
    else acc) 0
  let bErrS :=
    if 0 < rhoQ20 then
      let s1 := (List.range n).foldl (fun acc j =>
        let ej := listGetD es j 0
        if 0 < ej then
          let wj := iabs (qScale * listGetD ps0 j 0) +
            (List.range n).foldl (fun a2 k => a2 + iabs (matAt pjs j k) * listGetD rs k 0) 0
          acc + 2 * qScale * rhoQ20 * wj * ej
        else acc) 0
      let s2 := (List.range n).foldl (fun acc i =>
        let ei := listGetD es i 0
        if 0 < ei then
          acc + (List.range n).foldl (fun a2 j =>
            a2 + qScale2 * rhoQ20 * iabs (matAt pMat i j) * ei * listGetD es j 0) 0
        else acc) 0
      s1 + s2
    else 0
  edivCeil (k0 + bLin + bQuad + bErrA1 + bErrA2 + bErrS) qScale5

def checkDecreaseBoxN (s : ControlCertSpec) (bz : List QBox1) : Bool :=
  if !qBoxNonempty bz then false
  else
    let pz := computePz sysDim s.tMat s.pMat
    let vLo := quadLyapZBoxLower bz pz s.lamMinQ20
    let rs := bz.map QBox1.radius
    let sAff := affNPolytopeState s.tMat bz
    let uRaw := evalMLPNAff rs s.controller sAff
    let uAff := List.zipWith (fun bnd ui => affNClamp rs bnd ui) s.uClamps uRaw
    let sNext := stepSystemAff rs s.params sAff uAff
    let dvUp := affNQuadDiffUpper rs s.pMat sNext sAff s.rhoQ20
    0 < vLo && dvUp <= -s.etaQ20

def checkBallTrapN (s : ControlCertSpec) : Bool :=
  let bz := s.ballZ
  let pz := computePz sysDim s.tMat s.pMat
  let vCurUp := quadLyapZBoxUpper bz pz
  let rs := bz.map QBox1.radius
  let sAff := affNPolytopeState s.tMat bz
  let uRaw := evalMLPNAff rs s.controller sAff
  let uAff := List.zipWith (fun bnd ui => affNClamp rs bnd ui) s.uClamps uRaw
  let sNext := stepSystemAff rs s.params sAff uAff
  let vNxtDirect := affNQuadDiffUpper rs s.pMat sNext sAff 0
  let dvRho := affNQuadDiffUpper rs s.pMat sNext sAff s.rhoQ20
  let vNxtComp := edivCeil (s.rhoQ20 * vCurUp) qScale + dvRho
  let vNxtUp := imin vNxtDirect vNxtComp
  s.cTrap <= s.sublevelC && vCurUp <= s.cTrap && vNxtUp <= s.cTrap

def checkLeafPathN (s : ControlCertSpec) (path : List SplitStepN) : Bool :=
  match followPathN s.domainZ path with
  | some bz => checkDecreaseBoxN s bz
  | none => false

def checkSpecValidN (s : ControlCertSpec) : Bool :=
  let pz := computePz sysDim s.tMat s.pMat
  let pzShifted := (List.range sysDim).map fun i =>
    (List.range sysDim).map fun j =>
      matAt pz i j - (if i == j then qScale2 * s.lamMinQ20 else 0)
  let subInDom := s.domainZ.all fun ax =>
    ax.lo < 0 && 0 < ax.hi &&
    let zMin := imin (-ax.lo) ax.hi
    s.sublevelC * qScale < s.lamMinQ20 * edivFloor (zMin * zMin) qScale
  s.domainZ.length == sysDim && s.ballZ.length == sysDim &&
  qBoxNonempty s.domainZ && qBoxNonempty s.ballZ && qBoxSubset s.ballZ s.domainZ &&
  0 < s.etaQ20 && 0 < s.cTrap && s.cTrap <= s.sublevelC &&
  0 < s.rhoQ20 && s.rhoQ20 < qScale && 0 < s.lamMinQ20 &&
  isQ411MLPN s.controller && isSpdNxN sysDim s.pMat && isUpperTriPosDiag sysDim s.tMat &&
  isSpdNxN sysDim pz && isSpdNxN sysDim pzShifted && subInDom

def systemSpecSha256 : String :=
  "{spec.canonical_sha256()}"

def systemController : MLPNQ411 where
  inDim := {c.in_dim}
  outDim := {c.out_dim}
  w1 := [
    {w1_rows}
  ]
  b1 := {b1_str}
  w2 := [
    {w2_rows}
  ]
  b2 := {b2_str}

def zeroController : MLPNQ411 where
  inDim := {c.in_dim}
  outDim := {c.out_dim}
  w1 := []
  b1 := []
  w2 := {zero_w2}
  b2 := {zero_b2}

def systemSpec : ControlCertSpec where
  params := {_fmt_lean_params(spec.name, spec.params)}
  uClamps := {clamps_str}
  pMat := [
    {p_rows}
  ]
  tMat := [
    {t_rows}
  ]
  lamMinQ20 := {_fmt_lean_int(spec.lam_min_q20)}
  controller := systemController
  domainZ := {_fmt_lean_qboxn(spec.domain_z)}
  ballZ := {_fmt_lean_qboxn(spec.ball_z)}
  sublevelC := {_fmt_lean_int(spec.sublevel_c)}
  cTrap := {_fmt_lean_int(spec.c_trap)}
  rhoQ20 := {_fmt_lean_int(spec.rho_q20)}
  etaQ20 := {_fmt_lean_int(spec.eta_q20)}

def systemTightestPath : List SplitStepN :=
  [
    {path_str}
  ]

def systemTampered1LSBSpec : ControlCertSpec :=
  {{ systemSpec with
    controller := {{ systemController with b2 := {b2_tampered_str} }} }}

def systemPassiveSpec : ControlCertSpec :=
  {{ systemSpec with controller := zeroController }}

{tree_section}

theorem {spec.name}_spec_valid : checkSpecValidN systemSpec = true := by
  rfl

theorem {spec.name}_ball_trap_ok : checkBallTrapN systemSpec = true := by
  rfl

theorem {spec.name}_tightest_leaf_ok :
    checkLeafPathN systemSpec systemTightestPath = true := by
  rfl

theorem {spec.name}_1lsb_tamper_rejected :
    checkLeafPathN systemTampered1LSBSpec systemTightestPath = false := by
  rfl

theorem {spec.name}_passive_u0_rejected :
    checkLeafPathN systemPassiveSpec systemTightestPath = false := by
  rfl

end PhysProof.NeuralControl.{ns_suffix}
"""


# ---------------------------------------------------------------------------
# Verified Metal `.pcbm` v1 + `VMP1` Dual-ISA Lowering (RV64IM + AArch64)
# ---------------------------------------------------------------------------
PCBM_MAGIC: bytes = b"PCBM"
PCBM_VERSION_1: int = 1
PCBM_HEADER_SIZE: int = 72
PCBM_HEADER_CRC_LEN: int = 64
PCBM_MAX_TEXT_SIZE: int = 262_144
PCBM_MAX_WCET_CYCLES: int = 1_000_000
ISA_AARCH64: int = 2
ISA_RV64GC: int = 3
CAP_WX_STRICT: int = 1 << 4

# RV64GC U-mode / M-mode Stage-0 memory map (physproof-system/metal/tcb/vm-isa-rv64)
RV64_STAGE0_MONITOR_BASE: int = 0x8000_0000
RV64_STAGE0_MONITOR_SIZE: int = 0x0001_0000
RV64_UMODE_CODE_BASE: int = 0x8002_0000
RV64_UMODE_ARENA_BASE: int = 0x8003_0000
RV64_UMODE_ARENA_SIZE: int = 0x0001_0000
PCBM_EXIT_SYSCALL: int = 93

# AArch64 EL0 / EL2 Stage-0 memory map (physproof-system/metal/experimental/vm-isa-aarch64)
A64_STAGE0_EL2_MONITOR_BASE: int = 0x4000_0000
A64_STAGE0_EL2_MONITOR_SIZE: int = 0x0001_0000
A64_EL0_CODE_BASE: int = 0x4002_0000
A64_EL0_ARENA_BASE: int = 0x4003_0000
A64_EL0_ARENA_SIZE: int = 0x0001_0000

# Canonical Stage-0 VCG + LRAT VMP1 proof container (66 bytes, shared across RV64 & AArch64)
STAGE0_VCG_NUM_VARS: int = 6
STAGE0_VCG_NUM_CLAUSES: int = 7
STAGE0_VCG_CANONICAL_PACKED_CNF: bytes = bytes(
    [2, 0, 4, 0, 6, 0, 8, 0, 10, 0, 12, 0, 3, 5, 7, 9, 11, 13, 0]
)
STAGE0_VCG_CANONICAL_LRAT: bytes = bytes([ord("a"), 8, 0, 1, 2, 3, 4, 5, 6, 7, 0])
VMP1_PROOF_SIZE: int = 36 + len(STAGE0_VCG_CANONICAL_PACKED_CNF) + len(STAGE0_VCG_CANONICAL_LRAT)


def crc32_ieee(data: bytes) -> int:
    """Standard IEEE 802.3 CRC32 (matches vm-pcbm-format::crc32_ieee bit-for-bit)."""
    return zlib.crc32(data) & 0xFFFF_FFFF


def _sext(val: int, bits: int) -> int:
    mask = (1 << bits) - 1
    v = val & mask
    if v & (1 << (bits - 1)):
        v -= 1 << bits
    return v


def _pack_pcbm_v1_vmp1(
    isa_id: int, text_bytes: bytes, wcet_cycles: int, arena_base: int, arena_size: int
) -> Tuple[bytes, bytes, int, int]:
    hdr_prefix = struct.pack(
        "<4sIIIIIIIQQQQ",
        PCBM_MAGIC,
        PCBM_VERSION_1,
        isa_id,
        0,
        len(text_bytes),
        VMP1_PROOF_SIZE,
        wcet_cycles,
        CAP_WX_STRICT,
        arena_base,
        arena_size,
        0,
        0,
    )
    assert len(hdr_prefix) == PCBM_HEADER_CRC_LEN
    text_crc = crc32_ieee(text_bytes)
    hdr_crc = crc32_ieee(hdr_prefix)

    vmp_head32 = struct.pack(
        "<4sHHIIIIII",
        b"VMP1",
        1,
        0,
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
    return header_bytes + text_bytes + proof_bytes, proof_bytes, hdr_crc, payload_crc


def _verify_pcbm_envelope_and_vmp1(
    pcbm_bytes: bytes, expected_isa: int
) -> Tuple[Optional[Dict[str, Any]], Optional[Tuple[int, int, int, bytes]]]:
    if len(pcbm_bytes) < PCBM_HEADER_SIZE:
        return {"ok": False, "error": "truncated_header"}, None
    magic, ver, isa_id, entry_off, text_sz, proof_sz, wcet, cap_flags, a_base, a_sz, m_base, m_sz, h_crc, p_crc = (
        struct.unpack("<4sIIIIIIIQQQQII", pcbm_bytes[:PCBM_HEADER_SIZE])
    )
    if magic != PCBM_MAGIC or ver != PCBM_VERSION_1 or isa_id != expected_isa:
        return {"ok": False, "error": "invalid_header_identity"}, None
    if h_crc != crc32_ieee(pcbm_bytes[:PCBM_HEADER_CRC_LEN]):
        return {"ok": False, "error": "header_crc_mismatch"}, None
    if len(pcbm_bytes) != PCBM_HEADER_SIZE + text_sz + proof_sz:
        return {"ok": False, "error": "payload_length_mismatch"}, None
    if (
        text_sz == 0
        or text_sz > PCBM_MAX_TEXT_SIZE
        or (text_sz & 3) != 0
        or entry_off != 0
        or cap_flags != CAP_WX_STRICT
    ):
        return {"ok": False, "error": "invalid_text_geometry"}, None
    if not (0 < wcet <= PCBM_MAX_WCET_CYCLES):
        return {"ok": False, "error": "invalid_wcet"}, None
    if a_sz == 0 or a_base + a_sz >= 1 << 64:
        return {"ok": False, "error": "invalid_arena_window"}, None
    if m_base != 0 or m_sz != 0:
        return {"ok": False, "error": "unexpected_mmio_window"}, None

    text = pcbm_bytes[PCBM_HEADER_SIZE : PCBM_HEADER_SIZE + text_sz]
    proof = pcbm_bytes[PCBM_HEADER_SIZE + text_sz :]
    if p_crc != crc32_ieee(text + proof):
        return {"ok": False, "error": "payload_crc_mismatch"}, None

    if len(proof) != VMP1_PROOF_SIZE:
        return {"ok": False, "error": "invalid_vmp1_size"}, None
    v_magic, v_ver, v_flags, nvars, ncl, clen, llen, t_crc, hp_crc, c_crc = struct.unpack(
        "<4sHHIIIIIII", proof[:36]
    )
    if v_magic != b"VMP1" or v_ver != 1 or v_flags != 0:
        return {"ok": False, "error": "invalid_vmp1_header"}, None
    if t_crc != crc32_ieee(text) or hp_crc != h_crc:
        return {"ok": False, "error": "vmp1_binding_mismatch"}, None
    if c_crc != crc32_ieee(proof[:32] + proof[36:]):
        return {"ok": False, "error": "vmp1_container_crc_mismatch"}, None
    if (
        nvars != STAGE0_VCG_NUM_VARS
        or ncl != STAGE0_VCG_NUM_CLAUSES
        or proof[36 : 36 + clen] != STAGE0_VCG_CANONICAL_PACKED_CNF
        or proof[36 + clen :] != STAGE0_VCG_CANONICAL_LRAT
    ):
        return {"ok": False, "error": "vmp1_vcg_cnf_lrat_mismatch"}, None
    return None, (wcet, a_base, a_sz, text)


# --- RV64IM Backend (ISA_RV64GC = 3) ---
_RV_ZERO = 0
_RV_T0 = 5
_RV_T1 = 6
_RV_T2 = 7
_RV_S0 = 8
_RV_S1 = 9
_RV_A0 = 10
_RV_A1 = 11
_RV_A7 = 17
_RV_S2 = 18
_RV_S3 = 19
_RV_S4 = 20
_RV_S5 = 21
_RV_S6 = 22
_RV_S7 = 23
_RV_S8 = 24
_RV_T3 = 28
_RV_T4 = 29
_RV_T5 = 30

_RV_OP_LOAD = 0b000_0011
_RV_OP_IMM = 0b001_0011
_RV_OP_STORE = 0b010_0011
_RV_OP_OP = 0b011_0011
_RV_OP_LUI = 0b011_0111
_RV_OP_SYSTEM = 0b111_0011


def _rv_lui(rd: int, imm: int) -> int:
    return ((imm & 0xFFFF_F000) | (rd << 7) | _RV_OP_LUI) & 0xFFFF_FFFF


def _rv_i(op: int, f3: int, rd: int, rs1: int, imm: int) -> int:
    if not (-2048 <= imm <= 2047):
        raise ValueError(f"RV I-imm out of range: {imm}")
    return (((imm & 0xFFF) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op) & 0xFFFF_FFFF


def _rv_shift_i(f6: int, f3: int, rd: int, rs1: int, shamt: int) -> int:
    return ((f6 << 26) | ((shamt & 0x3F) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | _RV_OP_IMM) & 0xFFFF_FFFF


def _rv_r(f7: int, f3: int, rd: int, rs1: int, rs2: int) -> int:
    return ((f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | _RV_OP_OP) & 0xFFFF_FFFF


def _rv_s(f3: int, rs1: int, rs2: int, imm: int) -> int:
    u = imm & 0xFFF
    return ((((u >> 5) & 0x7F) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | ((u & 0x1F) << 7) | _RV_OP_STORE) & 0xFFFF_FFFF


def _rv_addi(rd: int, rs1: int, imm: int) -> int: return _rv_i(_RV_OP_IMM, 0b000, rd, rs1, imm)
def _rv_xori(rd: int, rs1: int, imm: int) -> int: return _rv_i(_RV_OP_IMM, 0b100, rd, rs1, imm)
def _rv_slli(rd: int, rs1: int, sh: int) -> int: return _rv_shift_i(0b00_0000, 0b001, rd, rs1, sh)
def _rv_srai(rd: int, rs1: int, sh: int) -> int: return _rv_shift_i(0b01_0000, 0b101, rd, rs1, sh)
def _rv_add(rd: int, rs1: int, rs2: int) -> int: return _rv_r(0b000_0000, 0b000, rd, rs1, rs2)
def _rv_sub(rd: int, rs1: int, rs2: int) -> int: return _rv_r(0b010_0000, 0b000, rd, rs1, rs2)
def _rv_and(rd: int, rs1: int, rs2: int) -> int: return _rv_r(0b000_0000, 0b111, rd, rs1, rs2)
def _rv_mul(rd: int, rs1: int, rs2: int) -> int: return _rv_r(0b000_0001, 0b000, rd, rs1, rs2)
def _rv_ld(rd: int, rs1: int, imm: int) -> int: return _rv_i(_RV_OP_LOAD, 0b011, rd, rs1, imm)
def _rv_sd(rs1: int, rs2: int, imm: int) -> int: return _rv_s(0b011, rs1, rs2, imm)
def _rv_ecall() -> int: return 0x0000_0073


def _emit_rv_const_i32(words: List[int], rd: int, val: int) -> None:
    if not (-(1 << 31) <= val <= (1 << 31) - 1):
        raise ValueError(f"Constant {val} exceeds signed 32-bit range")
    if -2048 <= val <= 2047:
        words.append(_rv_addi(rd, _RV_ZERO, val))
        return
    lo = ((val + 2048) & 0xFFF) - 2048
    hi = val - lo
    words.append(_rv_lui(rd, hi))
    if hi == 1 << 31:
        # RV64 LUI sign-extends 0x8000_0000 to -2^31; XORI with lo < 0 also flips the upper bits back.
        words.append(_rv_xori(rd, rd, lo))
    elif lo != 0:
        words.append(_rv_addi(rd, rd, lo))


def _emit_rv_branchless_relu(words: List[int], reg_val: int, reg_tmp: int) -> None:
    words.append(_rv_srai(reg_tmp, reg_val, 63))
    words.append(_rv_xori(reg_tmp, reg_tmp, -1))
    words.append(_rv_and(reg_val, reg_val, reg_tmp))


def emit_verified_metal_pcbm_rv64im(spec: ControlCertSpec) -> Dict[str, Any]:
    """Lower any certified (in_dim in {2,4,6}, out_dim in {1,2}) Q4.11 ReLU MLP controller to
    Verified Metal `.pcbm` v1 + `VMP1` RV64IM bare-metal binary (0 branches, 0 loops, 0 heap).
    """
    ctrl = spec.controller
    if not ctrl.is_valid_q411():
        raise ValueError("Refusing to lower non-Q4.11 controller to RV64IM .pcbm")

    state_regs = (_RV_S0, _RV_S1, _RV_S2, _RV_S3, _RV_S4, _RV_S5)[: ctrl.in_dim]
    acc_regs = (_RV_S6, _RV_S7)[: ctrl.out_dim]
    out_regs = (_RV_A0, _RV_A1)[: ctrl.out_dim]

    words: List[int] = []
    # Materialize Arena base T1 = 0x8003_0000
    words.append(_rv_lui(_RV_T1, 0x4001_8000))
    words.append(_rv_slli(_RV_T1, _RV_T1, 1))
    # Load in_dim Q20 state coordinates from Arena[0 .. in_dim*8)
    for i, sreg in enumerate(state_regs):
        words.append(_rv_ld(sreg, _RV_T1, i * 8))
    # Zero output accumulators
    for areg in acc_regs:
        words.append(_rv_addi(areg, _RV_ZERO, 0))

    # Fixed-unroll hidden layer (computed once per hidden neuron, accumulated into all outputs)
    for j in range(ctrl.hidden_dim):
        if all(ctrl.w2[m][j] == 0 for m in range(ctrl.out_dim)):
            continue
        words.append(_rv_addi(_RV_T0, _RV_ZERO, 0))
        for w_ij, sreg in zip(ctrl.w1[j], state_regs):
            if w_ij == 0:
                continue
            _emit_rv_const_i32(words, _RV_T2, w_ij)
            words.append(_rv_mul(_RV_T3, _RV_T2, sreg))
            words.append(_rv_add(_RV_T0, _RV_T0, _RV_T3))
        words.append(_rv_srai(_RV_T0, _RV_T0, 20))
        if ctrl.b1[j] != 0:
            _emit_rv_const_i32(words, _RV_T2, ctrl.b1[j])
            words.append(_rv_add(_RV_T0, _RV_T0, _RV_T2))
        _emit_rv_branchless_relu(words, _RV_T0, _RV_T4)
        for m, areg in enumerate(acc_regs):
            w_mj = ctrl.w2[m][j]
            if w_mj == 0:
                continue
            _emit_rv_const_i32(words, _RV_T2, w_mj)
            words.append(_rv_mul(_RV_T3, _RV_T2, _RV_T0))
            words.append(_rv_add(areg, areg, _RV_T3))

    # Finalize outputs: shift + bias + branchless symmetric clamp + store to Arena[in_dim*8 + m*8]
    for m, (areg, oreg) in enumerate(zip(acc_regs, out_regs)):
        words.append(_rv_srai(oreg, areg, 20))
        if ctrl.b2[m] != 0:
            _emit_rv_const_i32(words, _RV_T2, ctrl.b2[m])
            words.append(_rv_add(oreg, oreg, _RV_T2))
        u_bnd = spec.u_clamps_q20[m]
        if u_bnd > 0:
            _emit_rv_const_i32(words, _RV_S8, u_bnd)
            words.append(_rv_add(_RV_T0, oreg, _RV_S8))
            _emit_rv_branchless_relu(words, _RV_T0, _RV_T4)
            words.append(_rv_add(_RV_T5, _RV_S8, _RV_S8))
            words.append(_rv_sub(_RV_T5, _RV_T5, _RV_T0))
            _emit_rv_branchless_relu(words, _RV_T5, _RV_T4)
            words.append(_rv_sub(oreg, _RV_S8, _RV_T5))
        words.append(_rv_sd(_RV_T1, oreg, (ctrl.in_dim + m) * 8))

    words.append(_rv_addi(_RV_A7, _RV_ZERO, PCBM_EXIT_SYSCALL))
    words.append(_rv_ecall())

    text_bytes = b"".join(struct.pack("<I", w) for w in words)
    wcet_cycles = len(words)
    pcbm_bytes, proof_bytes, hdr_crc, payload_crc = _pack_pcbm_v1_vmp1(
        ISA_RV64GC, text_bytes, wcet_cycles, RV64_UMODE_ARENA_BASE, RV64_UMODE_ARENA_SIZE
    )
    vcg_report = verify_pcbm_v1_rv64im_stage0_vcg(pcbm_bytes)
    if not vcg_report["ok"]:
        raise ValueError(f"Emitted RV64IM .pcbm failed Stage-0 VCG: {vcg_report}")

    return {
        "schema": "verified-metal/pcbm-v1-rv64im-zoh",
        "system": spec.name,
        "isa": "RV64IM",
        "isa_id": ISA_RV64GC,
        "in_dim": ctrl.in_dim,
        "out_dim": ctrl.out_dim,
        "instruction_count": len(words),
        "text_size_bytes": len(text_bytes),
        "proof_size_bytes": len(proof_bytes),
        "pcbm_size_bytes": len(pcbm_bytes),
        "wcet_cycles": wcet_cycles,
        "dynamic_branches": 0,
        "backward_loops": 0,
        "heap_bytes": 0,
        "cap_flags": CAP_WX_STRICT,
        "arena_base": RV64_UMODE_ARENA_BASE,
        "arena_size": RV64_UMODE_ARENA_SIZE,
        "header_crc32": f"0x{hdr_crc:08x}",
        "payload_crc32": f"0x{payload_crc:08x}",
        "text_sha256": hashlib.sha256(text_bytes).hexdigest(),
        "proof_sha256": hashlib.sha256(proof_bytes).hexdigest(),
        "pcbm_sha256": hashlib.sha256(pcbm_bytes).hexdigest(),
        "words": words,
        "pcbm_bytes": pcbm_bytes,
        "stage0_vcg": vcg_report,
    }


def verify_pcbm_v1_rv64im_stage0_vcg(pcbm_bytes: bytes) -> Dict[str, Any]:
    """Pure-Python mirror of Verified Metal's `vm-pcbm-format` + `vm-isa-rv64::stage0_vcg` verifier."""
    err, parsed = _verify_pcbm_envelope_and_vmp1(pcbm_bytes, ISA_RV64GC)
    if err is not None or parsed is None:
        return err or {"ok": False, "error": "parse_failed"}
    wcet, a_base, a_sz, text = parsed
    n_insns = len(text) // 4
    exact_reg: List[Optional[int]] = [None] * 32
    exact_reg[0] = 0
    terminal_exit = False
    mem_ops = 0

    for idx in range(n_insns):
        w = struct.unpack("<I", text[idx * 4 : idx * 4 + 4])[0]
        if (w & 0b11) != 0b11:
            return {"ok": False, "error": f"compressed_insn_at_{idx}"}
        op = w & 0x7F
        rd = (w >> 7) & 0x1F
        f3 = (w >> 12) & 0x7
        rs1 = (w >> 15) & 0x1F
        f7 = (w >> 25) & 0x7F
        terminal_exit = False
        exact_reg[0] = 0

        if op == _RV_OP_LUI:
            if rd != 0:
                exact_reg[rd] = _sext(w & 0xFFFF_F000, 32) & 0xFFFF_FFFF_FFFF_FFFF
        elif op == _RV_OP_IMM:
            imm = _sext(w >> 20, 12)
            shamt = (w >> 20) & 0x3F
            f6 = (w >> 26) & 0x3F
            if f3 == 0b000:
                if rd != 0:
                    exact_reg[rd] = ((exact_reg[rs1] + imm) & 0xFFFF_FFFF_FFFF_FFFF) if exact_reg[rs1] is not None else None
            elif f3 == 0b001 and f6 == 0b00_0000:
                if rd != 0:
                    exact_reg[rd] = ((exact_reg[rs1] << shamt) & 0xFFFF_FFFF_FFFF_FFFF) if exact_reg[rs1] is not None else None
            elif (f3 == 0b101 and f6 == 0b01_0000) or f3 == 0b100:
                if rd != 0:
                    exact_reg[rd] = None
            else:
                return {"ok": False, "error": f"unexpected_op_imm_at_{idx}"}
        elif op == _RV_OP_OP:
            if (f7, f3) not in ((0, 0), (0b010_0000, 0), (0, 0b111), (1, 0)):
                return {"ok": False, "error": f"unexpected_op_at_{idx}"}
            if rd != 0:
                exact_reg[rd] = None
        elif op == _RV_OP_LOAD and f3 == 0b011:
            base = exact_reg[rs1]
            if base is None:
                return {"ok": False, "error": f"unproved_load_base_at_{idx}"}
            addr = base + _sext(w >> 20, 12)
            if not (a_base <= addr and addr + 8 <= a_base + a_sz):
                return {"ok": False, "error": f"load_oob_at_{idx}"}
            if addr < RV64_STAGE0_MONITOR_BASE + RV64_STAGE0_MONITOR_SIZE and RV64_STAGE0_MONITOR_BASE < addr + 8:
                return {"ok": False, "error": f"load_monitor_overlap_at_{idx}"}
            if rd != 0:
                exact_reg[rd] = None
            mem_ops += 1
        elif op == _RV_OP_STORE and f3 == 0b011:
            base = exact_reg[rs1]
            if base is None:
                return {"ok": False, "error": f"unproved_store_base_at_{idx}"}
            addr = base + _sext(((w >> 25) << 5) | ((w >> 7) & 0x1F), 12)
            if not (a_base <= addr and addr + 8 <= a_base + a_sz):
                return {"ok": False, "error": f"store_oob_at_{idx}"}
            if addr < RV64_STAGE0_MONITOR_BASE + RV64_STAGE0_MONITOR_SIZE and RV64_STAGE0_MONITOR_BASE < addr + 8:
                return {"ok": False, "error": f"store_monitor_overlap_at_{idx}"}
            if addr < RV64_UMODE_CODE_BASE + len(text) and RV64_UMODE_CODE_BASE < addr + 8:
                return {"ok": False, "error": f"store_code_overlap_at_{idx}"}
            mem_ops += 1
        elif op == _RV_OP_SYSTEM and w == 0x0000_0073:
            if exact_reg[_RV_A7] != PCBM_EXIT_SYSCALL:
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
        "isa": "RV64IM",
        "insns_checked": n_insns,
        "proved_wcet": n_insns,
        "mem_ops_in_arena": mem_ops,
        "dynamic_branches": 0,
    }


def simulate_rv64im_zoh_nd(
    words: Sequence[int], s_q20: Sequence[int], in_dim: int, out_dim: int
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Bit-exact 64-bit two's-complement RV64IM interpreter returning (reg_outs, arena_outs)."""
    if len(s_q20) != in_dim:
        raise ValueError(f"Expected {in_dim}D Q20 state")
    mask64 = (1 << 64) - 1
    regs = [0] * 32
    mem: Dict[int, int] = {RV64_UMODE_ARENA_BASE + i * 8: v & mask64 for i, v in enumerate(s_q20)}

    halted = False
    for w in words:
        op = w & 0x7F
        rd = (w >> 7) & 0x1F
        f3 = (w >> 12) & 0x7
        rs1 = (w >> 15) & 0x1F
        rs2 = (w >> 20) & 0x1F
        f7 = (w >> 25) & 0x7F
        regs[0] = 0
        if op == _RV_OP_LUI:
            regs[rd] = _sext(w & 0xFFFF_F000, 32) & mask64
        elif op == _RV_OP_IMM:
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
                raise ValueError(f"Unsupported RV OP_IMM 0x{w:08x}")
        elif op == _RV_OP_OP:
            if (f7, f3) == (0, 0):
                regs[rd] = (regs[rs1] + regs[rs2]) & mask64
            elif (f7, f3) == (0b010_0000, 0):
                regs[rd] = (regs[rs1] - regs[rs2]) & mask64
            elif (f7, f3) == (0, 0b111):
                regs[rd] = (regs[rs1] & regs[rs2]) & mask64
            elif (f7, f3) == (1, 0):
                regs[rd] = (_sext(regs[rs1], 64) * _sext(regs[rs2], 64)) & mask64
            else:
                raise ValueError(f"Unsupported RV OP 0x{w:08x}")
        elif op == _RV_OP_LOAD and f3 == 0b011:
            addr = (regs[rs1] + _sext(w >> 20, 12)) & mask64
            regs[rd] = mem[addr]
        elif op == _RV_OP_STORE and f3 == 0b011:
            addr = (regs[rs1] + _sext(((w >> 25) << 5) | ((w >> 7) & 0x1F), 12)) & mask64
            mem[addr] = regs[rs2] & mask64
        elif op == _RV_OP_SYSTEM and w == 0x0000_0073:
            if regs[_RV_A7] != PCBM_EXIT_SYSCALL:
                raise RuntimeError(f"Unexpected ECALL a7={regs[_RV_A7]}")
            halted = True
            break
        else:
            raise ValueError(f"Unsupported RV insn 0x{w:08x}")
        regs[0] = 0

    if not halted:
        raise RuntimeError("RV64IM ZOH payload did not halt via ECALL")
    out_regs = (_RV_A0, _RV_A1)[:out_dim]
    reg_outs = tuple(_sext(regs[r], 64) for r in out_regs)
    arena_outs = tuple(_sext(mem[RV64_UMODE_ARENA_BASE + (in_dim + m) * 8], 64) for m in range(out_dim))
    return reg_outs, arena_outs


# --- AArch64 Backend (ISA_AARCH64 = 2, exact physproof-system/metal/experimental/vm-isa-aarch64 encoding) ---
_A64_X0 = 0
_A64_X1 = 1
_A64_X8 = 8
_A64_X9 = 9     # Arena base 0x4003_0000
_A64_X10 = 10   # dot / hidden act
_A64_X11 = 11   # const imm
_A64_X12 = 12   # mul product
_A64_X13 = 13   # scratch tmp 1
_A64_X14 = 14   # scratch tmp 2
_A64_X19 = 19   # state[0]
_A64_X20 = 20   # state[1]
_A64_X21 = 21   # state[2]
_A64_X22 = 22   # state[3]
_A64_X23 = 23   # state[4]
_A64_X24 = 24   # state[5]
_A64_X25 = 25   # sign-extension mask 0xFFFF_F000_0000_0000 for >> 20
_A64_X26 = 26   # out_acc[0]
_A64_X27 = 27   # out_acc[1]
_A64_X28 = 28   # clamp bound
_A64_XZR = 31

_A64_COND_MI = 0b0100   # N == 1 (negative)
_A64_COND_PL = 0b0101   # N == 0 (non-negative)
_A64_WORD_DSB_SY = 0xD503_3F9F
_A64_WORD_SVC_0 = 0xD400_0001
_A64_WORD_ERET = 0xD69F_03E0


def _a64_movz(rd: int, imm16: int, hw: int = 0) -> int:
    return (0xD280_0000 | ((hw & 3) << 21) | ((imm16 & 0xFFFF) << 5) | (rd & 31)) & 0xFFFF_FFFF


def _a64_movk(rd: int, imm16: int, hw: int = 0) -> int:
    return (0xF280_0000 | ((hw & 3) << 21) | ((imm16 & 0xFFFF) << 5) | (rd & 31)) & 0xFFFF_FFFF


def _a64_movn(rd: int, imm16: int, hw: int = 0) -> int:
    return (0x9280_0000 | ((hw & 3) << 21) | ((imm16 & 0xFFFF) << 5) | (rd & 31)) & 0xFFFF_FFFF


def _a64_lsl_imm(rd: int, rn: int, shift: int) -> int:
    if not (1 <= shift <= 63):
        raise ValueError(f"Invalid A64 LSL shift {shift}")
    immr = 64 - shift
    imms = 63 - shift
    return (0xD340_0000 | (immr << 16) | (imms << 10) | ((rn & 31) << 5) | (rd & 31)) & 0xFFFF_FFFF


def _a64_lsr_imm(rd: int, rn: int, shift: int) -> int:
    if not (0 <= shift <= 63):
        raise ValueError(f"Invalid A64 LSR shift {shift}")
    return (0xD340_0000 | (shift << 16) | (63 << 10) | ((rn & 31) << 5) | (rd & 31)) & 0xFFFF_FFFF


def _a64_add_reg(rd: int, rn: int, rm: int) -> int:
    return (0x8B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)) & 0xFFFF_FFFF


def _a64_sub_reg(rd: int, rn: int, rm: int) -> int:
    return (0xCB00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)) & 0xFFFF_FFFF


def _a64_subs_reg(rd: int, rn: int, rm: int) -> int:
    return (0xEB00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)) & 0xFFFF_FFFF


def _a64_orr_reg(rd: int, rn: int, rm: int) -> int:
    return (0xAA00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)) & 0xFFFF_FFFF


def _a64_mul(rd: int, rn: int, rm: int) -> int:
    return (0x9B00_7C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)) & 0xFFFF_FFFF


def _a64_csel(rd: int, rn: int, rm: int, cond: int) -> int:
    return (0x9A80_0000 | ((rm & 31) << 16) | ((cond & 15) << 12) | ((rn & 31) << 5) | (rd & 31)) & 0xFFFF_FFFF


def _a64_ldrx(rt: int, rn: int, offset: int) -> int:
    if (offset & 7) != 0 or not (0 <= (offset >> 3) <= 0xFFF):
        raise ValueError(f"Invalid A64 LDRX offset {offset}")
    return (0xF940_0000 | ((offset >> 3) << 10) | ((rn & 31) << 5) | (rt & 31)) & 0xFFFF_FFFF


def _a64_strx(rt: int, rn: int, offset: int) -> int:
    if (offset & 7) != 0 or not (0 <= (offset >> 3) <= 0xFFF):
        raise ValueError(f"Invalid A64 STRX offset {offset}")
    return (0xF900_0000 | ((offset >> 3) << 10) | ((rn & 31) << 5) | (rt & 31)) & 0xFFFF_FFFF


def _emit_a64_const_i32(words: List[int], rd: int, val: int) -> None:
    """Materialize any signed 32-bit integer sign-extended to 64-bit into `rd` via A64 MOVZ/MOVN/MOVK."""
    if not (-(1 << 31) <= val <= (1 << 31) - 1):
        raise ValueError(f"Constant {val} exceeds signed 32-bit range")
    if 0 <= val <= 0xFFFF:
        words.append(_a64_movz(rd, val, 0))
    elif val > 0xFFFF:
        words.append(_a64_movz(rd, val & 0xFFFF, 0))
        words.append(_a64_movk(rd, (val >> 16) & 0xFFFF, 1))
    elif -0x1_0000 <= val < 0:
        words.append(_a64_movn(rd, (~val) & 0xFFFF, 0))
    else:
        u64 = val & 0xFFFF_FFFF_FFFF_FFFF
        hi16 = (u64 >> 16) & 0xFFFF
        lo16 = u64 & 0xFFFF
        words.append(_a64_movn(rd, (~hi16) & 0xFFFF, 1))
        if lo16 != 0xFFFF:
            words.append(_a64_movk(rd, lo16, 0))


def _emit_a64_srai20(words: List[int], reg_dst: int, reg_src: int, reg_tmp: int) -> None:
    """Exact branchless 64-bit signed arithmetic right shift by 20 using vm-isa-aarch64 native ops."""
    words.append(_a64_subs_reg(_A64_XZR, reg_src, _A64_XZR))  # N = bit63(reg_src)
    words.append(_a64_lsr_imm(reg_dst, reg_src, 20))           # logical >> 20 (preserves NZCV)
    words.append(_a64_orr_reg(reg_tmp, reg_dst, _A64_X25))     # set top 20 bits to 1
    words.append(_a64_csel(reg_dst, reg_tmp, reg_dst, _A64_COND_MI))


def _emit_a64_branchless_relu(words: List[int], reg_val: int) -> None:
    """Exact branchless ReLU: reg_val = max(0, signed(reg_val)) in 2 A64 instructions."""
    words.append(_a64_subs_reg(_A64_XZR, reg_val, _A64_XZR))
    words.append(_a64_csel(reg_val, reg_val, _A64_XZR, _A64_COND_PL))


def emit_verified_metal_pcbm_aarch64(spec: ControlCertSpec) -> Dict[str, Any]:
    """Lower any certified (in_dim in {2,4,6}, out_dim in {1,2}) Q4.11 ReLU MLP controller to
    Verified Metal `.pcbm` v1 + `VMP1` AArch64 (`ISA_AARCH64 = 2`) EL0 binary.

    100% compatible with `physproof-system/metal/experimental/vm-isa-aarch64` decoder & Stage-0 EL2 VCG:
      - Input state `s_q20` in `EL0_ARENA_BASE [0x4003_0000 .. +in_dim*8)`
      - Clamped Q20 output `u_q20` stored to `Arena[in_dim*8 .. +(in_dim+out_dim)*8)` and `x0`/`x1`
      - 0 dynamic branches, 0 backward loops, 0 heap, 0 privileged EL1/EL2 ops
      - Domain-boundary `DSB SY` + clean EL0 exit via `x8 = 93; SVC #0`
    """
    ctrl = spec.controller
    if not ctrl.is_valid_q411():
        raise ValueError("Refusing to lower non-Q4.11 controller to AArch64 .pcbm")

    state_regs = (_A64_X19, _A64_X20, _A64_X21, _A64_X22, _A64_X23, _A64_X24)[: ctrl.in_dim]
    acc_regs = (_A64_X26, _A64_X27)[: ctrl.out_dim]
    out_regs = (_A64_X0, _A64_X1)[: ctrl.out_dim]

    words: List[int] = []
    # 1. Materialize EL0 Arena base x9 = 0x4003_0000 & sign-extension mask x25 = 0xFFFF_F000_0000_0000
    words.append(_a64_movz(_A64_X9, 0x4003, 1))
    words.append(_a64_movn(_A64_X25, 0, 0))
    words.append(_a64_lsl_imm(_A64_X25, _A64_X25, 44))

    # 2. Load in_dim Q20 state coordinates from Arena[0 .. in_dim*8)
    for i, sreg in enumerate(state_regs):
        words.append(_a64_ldrx(sreg, _A64_X9, i * 8))

    # 3. Zero output accumulators
    for areg in acc_regs:
        words.append(_a64_movz(areg, 0, 0))

    # 4. Fixed-unroll Q4.11 hidden layer with branchless A64 ReLU
    for j in range(ctrl.hidden_dim):
        if all(ctrl.w2[m][j] == 0 for m in range(ctrl.out_dim)):
            continue
        words.append(_a64_movz(_A64_X10, 0, 0))
        for w_ij, sreg in zip(ctrl.w1[j], state_regs):
            if w_ij == 0:
                continue
            _emit_a64_const_i32(words, _A64_X11, w_ij)
            words.append(_a64_mul(_A64_X12, _A64_X11, sreg))
            words.append(_a64_add_reg(_A64_X10, _A64_X10, _A64_X12))
        _emit_a64_srai20(words, _A64_X10, _A64_X10, _A64_X13)
        if ctrl.b1[j] != 0:
            _emit_a64_const_i32(words, _A64_X11, ctrl.b1[j])
            words.append(_a64_add_reg(_A64_X10, _A64_X10, _A64_X11))
        _emit_a64_branchless_relu(words, _A64_X10)
        for m, areg in enumerate(acc_regs):
            w_mj = ctrl.w2[m][j]
            if w_mj == 0:
                continue
            _emit_a64_const_i32(words, _A64_X11, w_mj)
            words.append(_a64_mul(_A64_X12, _A64_X11, _A64_X10))
            words.append(_a64_add_reg(areg, areg, _A64_X12))

    # 5. Finalize outputs: >> 20 + bias + branchless symmetric clamp + store to Arena
    for m, (areg, oreg) in enumerate(zip(acc_regs, out_regs)):
        _emit_a64_srai20(words, oreg, areg, _A64_X13)
        if ctrl.b2[m] != 0:
            _emit_a64_const_i32(words, _A64_X11, ctrl.b2[m])
            words.append(_a64_add_reg(oreg, oreg, _A64_X11))
        u_bnd = spec.u_clamps_q20[m]
        if u_bnd > 0:
            _emit_a64_const_i32(words, _A64_X28, u_bnd)
            words.append(_a64_add_reg(_A64_X10, oreg, _A64_X28))
            _emit_a64_branchless_relu(words, _A64_X10)
            words.append(_a64_add_reg(_A64_X14, _A64_X28, _A64_X28))
            words.append(_a64_sub_reg(_A64_X14, _A64_X14, _A64_X10))
            _emit_a64_branchless_relu(words, _A64_X14)
            words.append(_a64_sub_reg(oreg, _A64_X28, _A64_X14))
        words.append(_a64_strx(oreg, _A64_X9, (ctrl.in_dim + m) * 8))

    # 6. Domain-boundary DSB SY + clean authorized EL0 exit (x8 = 93; SVC #0)
    words.append(_A64_WORD_DSB_SY)
    words.append(_a64_movz(_A64_X8, PCBM_EXIT_SYSCALL, 0))
    words.append(_A64_WORD_SVC_0)

    text_bytes = b"".join(struct.pack("<I", w) for w in words)
    wcet_cycles = len(words)
    pcbm_bytes, proof_bytes, hdr_crc, payload_crc = _pack_pcbm_v1_vmp1(
        ISA_AARCH64, text_bytes, wcet_cycles, A64_EL0_ARENA_BASE, A64_EL0_ARENA_SIZE
    )
    vcg_report = verify_pcbm_v1_aarch64_stage0_vcg(pcbm_bytes)
    if not vcg_report["ok"]:
        raise ValueError(f"Emitted AArch64 .pcbm failed Stage-0 VCG: {vcg_report}")

    return {
        "schema": "verified-metal/pcbm-v1-aarch64-zoh",
        "system": spec.name,
        "isa": "AArch64",
        "isa_id": ISA_AARCH64,
        "in_dim": ctrl.in_dim,
        "out_dim": ctrl.out_dim,
        "instruction_count": len(words),
        "text_size_bytes": len(text_bytes),
        "proof_size_bytes": len(proof_bytes),
        "pcbm_size_bytes": len(pcbm_bytes),
        "wcet_cycles": wcet_cycles,
        "dynamic_branches": 0,
        "backward_loops": 0,
        "heap_bytes": 0,
        "cap_flags": CAP_WX_STRICT,
        "arena_base": A64_EL0_ARENA_BASE,
        "arena_size": A64_EL0_ARENA_SIZE,
        "header_crc32": f"0x{hdr_crc:08x}",
        "payload_crc32": f"0x{payload_crc:08x}",
        "text_sha256": hashlib.sha256(text_bytes).hexdigest(),
        "proof_sha256": hashlib.sha256(proof_bytes).hexdigest(),
        "pcbm_sha256": hashlib.sha256(pcbm_bytes).hexdigest(),
        "words": words,
        "pcbm_bytes": pcbm_bytes,
        "stage0_vcg": vcg_report,
    }


def verify_pcbm_v1_aarch64_stage0_vcg(pcbm_bytes: bytes) -> Dict[str, Any]:
    """Pure-Python mirror of Verified Metal's `vm-pcbm-format` + `vm-isa-aarch64::stage0_vcg` verifier."""
    err, parsed = _verify_pcbm_envelope_and_vmp1(pcbm_bytes, ISA_AARCH64)
    if err is not None or parsed is None:
        return err or {"ok": False, "error": "parse_failed"}
    wcet, a_base, a_sz, text = parsed
    n_insns = len(text) // 4
    mask64 = (1 << 64) - 1
    exact_reg: List[Optional[int]] = [None] * 32
    exact_reg[_A64_XZR] = 0
    terminal_exit = False
    mem_ops = 0

    for idx in range(n_insns):
        w = struct.unpack("<I", text[idx * 4 : idx * 4 + 4])[0]
        rd = w & 0x1F
        rn = (w >> 5) & 0x1F
        terminal_exit = False
        exact_reg[_A64_XZR] = 0

        if w == _A64_WORD_DSB_SY:
            continue
        if (w & 0xFFE0_001F) == 0xD400_0001:  # SVC #imm16
            imm16 = (w >> 5) & 0xFFFF
            if imm16 != 0 or exact_reg[_A64_X8] != PCBM_EXIT_SYSCALL:
                return {"ok": False, "error": f"unauthorized_svc_at_{idx}"}
            terminal_exit = True
            continue

        top9 = w & 0xFF80_0000
        if top9 in (0xD280_0000, 0xF280_0000, 0x9280_0000):  # MOVZ / MOVK / MOVN
            hw = (w >> 21) & 0x3
            imm16 = (w >> 5) & 0xFFFF
            shift = hw * 16
            if rd != _A64_XZR:
                if top9 == 0xD280_0000:
                    exact_reg[rd] = (imm16 << shift) & mask64
                elif top9 == 0x9280_0000:
                    exact_reg[rd] = (~(imm16 << shift)) & mask64
                else:
                    cur = exact_reg[rd]
                    exact_reg[rd] = ((cur & ~(0xFFFF << shift)) | (imm16 << shift)) & mask64 if cur is not None else None
            continue

        if (w & 0xFFC0_0000) == 0xD340_0000:  # UBFM (LSL / LSR imm)
            immr = (w >> 16) & 0x3F
            imms = (w >> 10) & 0x3F
            if imms == 63:  # LSR imm
                if rd != _A64_XZR:
                    exact_reg[rd] = (exact_reg[rn] >> immr) if exact_reg[rn] is not None else None
            elif immr == imms + 1 and immr >= 1:  # LSL imm
                sh = 64 - immr
                if rd != _A64_XZR:
                    exact_reg[rd] = ((exact_reg[rn] << sh) & mask64) if exact_reg[rn] is not None else None
            else:
                return {"ok": False, "error": f"invalid_ubfm_at_{idx}"}
            continue

        dp_mask = w & 0xFFE0_FC00
        if dp_mask in (0x8B00_0000, 0xCB00_0000, 0xEB00_0000, 0xAA00_0000, 0x9B00_7C00):
            if rd != _A64_XZR:
                exact_reg[rd] = None
            continue
        if (w & 0xFFE0_0C00) == 0x9A80_0000:  # CSEL
            if rd != _A64_XZR:
                exact_reg[rd] = None
            continue

        ldst_top = w & 0xFFC0_0000
        if ldst_top in (0xF940_0000, 0xF900_0000):  # LDRX / STRX
            off = ((w >> 10) & 0xFFF) << 3
            base = exact_reg[rn]
            if base is None:
                return {"ok": False, "error": f"unproved_mem_base_at_{idx}"}
            addr = base + off
            if not (a_base <= addr and addr + 8 <= a_base + a_sz):
                return {"ok": False, "error": f"mem_oob_at_{idx}"}
            if addr < A64_STAGE0_EL2_MONITOR_BASE + A64_STAGE0_EL2_MONITOR_SIZE and A64_STAGE0_EL2_MONITOR_BASE < addr + 8:
                return {"ok": False, "error": f"mem_monitor_overlap_at_{idx}"}
            if (
                ldst_top == 0xF900_0000
                and addr < A64_EL0_CODE_BASE + len(text)
                and A64_EL0_CODE_BASE < addr + 8
            ):
                return {"ok": False, "error": f"store_code_overlap_at_{idx}"}
            if ldst_top == 0xF940_0000 and rd != _A64_XZR:
                exact_reg[rd] = None
            mem_ops += 1
            continue

        return {"ok": False, "error": f"forbidden_or_unknown_a64_insn_0x{w:08x}_at_{idx}"}

    if not terminal_exit:
        return {"ok": False, "error": "fallthrough_past_end"}
    if n_insns > wcet:
        return {"ok": False, "error": "wcet_exceeded"}
    return {
        "ok": True,
        "isa": "AArch64",
        "insns_checked": n_insns,
        "proved_wcet": n_insns,
        "mem_ops_in_arena": mem_ops,
        "dynamic_branches": 0,
    }


def simulate_aarch64_zoh_nd(
    words: Sequence[int], s_q20: Sequence[int], in_dim: int, out_dim: int
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Bit-exact 64-bit two's-complement AArch64 (`A64`) interpreter matching `vm-isa-aarch64::exec`."""
    if len(s_q20) != in_dim:
        raise ValueError(f"Expected {in_dim}D Q20 state")
    mask64 = (1 << 64) - 1
    regs = [0] * 32
    flag_n = False
    flag_z = False
    flag_c = False
    flag_v = False
    mem: Dict[int, int] = {A64_EL0_ARENA_BASE + i * 8: v & mask64 for i, v in enumerate(s_q20)}

    def rget(r: int) -> int:
        return 0 if r == _A64_XZR else regs[r]

    def rset(r: int, val: int) -> None:
        if r != _A64_XZR:
            regs[r] = val & mask64

    def eval_cond(cond: int) -> bool:
        if cond == _A64_COND_MI:
            return flag_n
        if cond == _A64_COND_PL:
            return not flag_n
        if cond == 0b1010:  # GE
            return flag_n == flag_v
        if cond == 0b1011:  # LT
            return flag_n != flag_v
        if cond == 0b0000:  # EQ
            return flag_z
        if cond == 0b0001:  # NE
            return not flag_z
        raise ValueError(f"Unsupported A64 cond {cond}")

    halted = False
    for w in words:
        rd = w & 0x1F
        rn = (w >> 5) & 0x1F
        rm = (w >> 16) & 0x1F
        if w == _A64_WORD_DSB_SY:
            continue
        if (w & 0xFFE0_001F) == 0xD400_0001:  # SVC
            imm16 = (w >> 5) & 0xFFFF
            if imm16 != 0 or rget(_A64_X8) != PCBM_EXIT_SYSCALL:
                raise RuntimeError(f"Unexpected SVC #{imm16} x8={rget(_A64_X8)}")
            halted = True
            break
        top9 = w & 0xFF80_0000
        if top9 in (0xD280_0000, 0xF280_0000, 0x9280_0000):
            hw = (w >> 21) & 0x3
            imm16 = (w >> 5) & 0xFFFF
            shift = hw * 16
            if top9 == 0xD280_0000:
                rset(rd, imm16 << shift)
            elif top9 == 0x9280_0000:
                rset(rd, ~(imm16 << shift))
            else:
                rset(rd, (rget(rd) & ~(0xFFFF << shift)) | (imm16 << shift))
            continue
        if (w & 0xFFC0_0000) == 0xD340_0000:
            immr = (w >> 16) & 0x3F
            imms = (w >> 10) & 0x3F
            if imms == 63:
                rset(rd, rget(rn) >> immr)
            elif immr == imms + 1 and immr >= 1:
                rset(rd, rget(rn) << (64 - immr))
            else:
                raise ValueError(f"Unsupported UBFM 0x{w:08x}")
            continue
        dp_mask = w & 0xFFE0_FC00
        if dp_mask == 0x8B00_0000:  # ADD reg
            rset(rd, rget(rn) + rget(rm))
            continue
        if dp_mask == 0xCB00_0000:  # SUB reg
            rset(rd, rget(rn) - rget(rm))
            continue
        if dp_mask == 0xEB00_0000:  # SUBS reg
            lhs = rget(rn)
            rhs = rget(rm)
            res = (lhs - rhs) & mask64
            flag_n = ((res >> 63) & 1) != 0
            flag_z = res == 0
            flag_c = lhs >= rhs
            s_lhs = _sext(lhs, 64)
            s_rhs = _sext(rhs, 64)
            s_res = _sext(res, 64)
            flag_v = (s_lhs - s_rhs) != s_res
            rset(rd, res)
            continue
        if dp_mask == 0xAA00_0000:  # ORR reg
            rset(rd, rget(rn) | rget(rm))
            continue
        if dp_mask == 0x9B00_7C00:  # MUL
            rset(rd, rget(rn) * rget(rm))
            continue
        if (w & 0xFFE0_0C00) == 0x9A80_0000:  # CSEL
            cond = (w >> 12) & 0xF
            rset(rd, rget(rn) if eval_cond(cond) else rget(rm))
            continue
        ldst_top = w & 0xFFC0_0000
        if ldst_top == 0xF940_0000:  # LDRX
            off = ((w >> 10) & 0xFFF) << 3
            rset(rd, mem[(rget(rn) + off) & mask64])
            continue
        if ldst_top == 0xF900_0000:  # STRX
            off = ((w >> 10) & 0xFFF) << 3
            mem[(rget(rn) + off) & mask64] = rget(rd)
            continue
        raise ValueError(f"Unsupported A64 insn 0x{w:08x}")

    if not halted:
        raise RuntimeError("AArch64 ZOH payload did not halt via SVC #0")
    out_regs = (_A64_X0, _A64_X1)[:out_dim]
    reg_outs = tuple(_sext(regs[r], 64) for r in out_regs)
    arena_outs = tuple(_sext(mem[A64_EL0_ARENA_BASE + (in_dim + m) * 8], 64) for m in range(out_dim))
    return reg_outs, arena_outs


def emit_dual_isa_pcbm_bundle(spec: ControlCertSpec) -> Dict[str, Dict[str, Any]]:
    """Lower a certified Q4.11 controller to BOTH Verified Metal RV64IM and AArch64 `.pcbm` v1 bundles."""
    return {
        "rv64im": emit_verified_metal_pcbm_rv64im(spec),
        "aarch64": emit_verified_metal_pcbm_aarch64(spec),
    }


# ---------------------------------------------------------------------------
# Embedded Certified U2 GPU Phase-2 Artifact Payload (3 Systems)
# ---------------------------------------------------------------------------
EMBEDDED_PHASE2_ZLIB_B64: str = (
    "eNrtvVtvI8mONfpXDurZ2qO86NZvZ3BePuDDhwFmznlpNAxXlbqrZlyX7Uv33jPwfz+Zsl1XS8rICJKLjIXB7OqyVVIqgkEyyMW1"
    "/ufV1Zs3++v9zdXdp5tXv7z6P//f//p//tf//X/97/7Vxas3nz58vr/bX37+9Ol6+NX/2w4/u33zbv/havjb53f/vP188+nT74vf"
    "P938sf+X66uP+2bx+d3V7b5drN8ubv/54fP1/s3d+zeLv99ffby7//AvfzbjG/zz9m7/4fbVL//z6vr9x7evr6/etn/v345//7fL"
    "v7fLV7/8+muz7trh/y4Wbdvvura/WGy6XbfcXTTr1Wq93P128euXX/XNru+W/fOvLhZd126Xy/X4mu//1cWPbzu85Md/dfHj+/72"
    "28Wr/3h+rm2/7NvmoumH/2vb4R9tt9v18I/7tm2Xw7stL5plu26HlyzW/XazWl6s2lW33Bx+NfyyaVZts7po2s1yt26ffjr8vGvb"
    "7Wo7ftTrq9eX++urz7f7t5fDGjXLv+3arhl/fn19eXdz9fnyz8s39zeX958fn6lp19vt97/++I+7r7/ut8OXe/z1f4/fYLHarDft"
    "xeF/xxWa/tfx4T79Y397uf/z6vr+6m4/bFnXdcvBTB4/+fED15vNZrScj3c3n64Hsxr39XUzfPTwFdfL7fLiy5/ddtkOz/7852Ld"
    "9eMfzXKzXI5/NsNCDjvfdNu2X46f3g7vMizX8J9/NYfv0q3X292uHd6y2Y3/ZrXZLvvxn263y+Ghh2/w/IrF80sWT6/5+pIf/tHF"
    "j+/6uA7f/qOLH991eMlm+E5dOz59v318l74f/9xsmtW2fzKNx18N5rbZHV66HExt/Wwbz/9w+PFm3ay/GsfjL8b1/2tcgV9XbX9Y"
    "r6c/x9csmlU3mu5gyherZnjv4X+e3uCnVy8OLxiM8ul/f/vtYdyv+493t5ev/3n5X8OZHPfs7f7NzX44y8OWrobT9er9x9v3b/f/"
    "OhjS8JOLV5/u78a///v96+v9n/vxZ+vV8D5v33949cvw6refPly9//hkcsOybfr+4vGPcTlTfzB89f3d1aOBDcb+7v3bt/uPl4fP"
    "Gv56ffXh8sPwYYdf73brpl8PP9xf/X55+FYHmxys9OPVh+HLfO9zhp/u/7i6e//n/vLJYg9+6fX7q9vL5vr29fi+97eXhzd7++fj"
    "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"
    "DWT6STnymeAPX/ycT/lMuYgf7G5s7g9xSgSIqkissIeosJ/s9in2ijS+bHL3KfIdV630qu9WXVW05aa77Xw3oBUmwy5UJ9Vjdfpw"
    "exr2dXDXRXxXNfzidU3IRAuma5AAMcM1cFNfbWKWsCmuWXu7YLldia7J5SLIFWTlSkceKuQzlzt0cV+t1H5iEg+tQA5aH/dsvnil"
    "fcjai3ZhH7MAZXUhEEyNDTn+1IwJdBngPA9evU3jImrwHTI5JR1e0DLmjBRGnOAQyK7HHDjlYEWalTs2zTlDz04sXgtHDvZsQNgL"
    "gCPXh5ETRQ6GIo+ABvSHC9asxJqNCQhymTYRuEwBUbEOUkrOskrzrZaO+QqA3KnOSpogMzDI20NNApH+zn9FAnJVjbFYU5/5eJXC"
    "HDWrekOFMebknsbkjbXLjNQYp8sh4z0O6cgx8vmqs/qtK8JA8eA5vJdwHN5LBA5vODSiVJicXIeSQ8+pPzpReN5Ll46xvR7wQMDs"
    "8nhAROIQda6kuOBBw4av9e3YuIMc5SJuaOaKRP8IhQ03y6pfW3DWcLMVKsOrPYhv1vxSOIl+jyeKYMRHepP9nKDWQF/XxoNLGlwQ"
    "ZBe5P8sVm4rOvc48KFTJqJnYU9Wtnrno4KXeyddQ3FkX+VGXEt11GIkp7OWi8UzVNY+H2rRgweMNd2ZfALcukt+wMSg3heVJK46A"
    "cXgBDHUds+Nbq5vQh9xPoHc/Ei0VRFTDxOiEpr2f2z3UHS/1wBz9ZHy9Be7TiX16uZAWiWrKBcNH4dDpmVIEeHa6Hr4J0k2AN78c"
    "YkgFmDKybwiEXSHDrsTBQarjp2qgVc+XKvH0gh24Qneg1O4E2+zslIa6GFq5ujr6DmCTniaDnqitF3ZeIGdd/eEHyt8IVTsToNOE"
    "CKN9vJfNupcpT+zNP1bJxyFUn+549Fds1zi5bdXe9vwyeXp3s99fvt1/vns3/Pvh1N1fvrm++vD59vLv7fLVL7/2zfBwy/7i6c/f"
    "hn/x9/urtzef7j7drN+On/FvT6/8tdl0fTNkmcuLRbPudk3TXqx3bbvZjT8Znqttf7v4dXmx3jRdu70YX9e1bdNfLIcff/kXy+dP"
    "Gt6k2XXL5fij7XK12w6v+vp2z7/rt+2maw4/2bTb5eEDnt51fKvlbt0+vv/h85/f6unV4xOsdn3/228Xr/7j+Vtsm1W3WQ+/Wrf9"
    "sttcLIbH3W4fv1W/XK4OH9F0zbLfrg8fsmhXu1XbXDx++PDv1st2WMjNsmt3m8cnW21X7dNvh4/sV13fbx4XZb3a9F9+s7xY9ctt"
    "17Zf3uvpp9vldrNZjY/5+ur15f766vPt/u3l6L7a3d+2q10z/uL6+vLu5urz5Z+Xb+5vLu8/P36hZrlcb77/9cd/3H359Wa53D39"
    "9r/Hb784rP7jHozLVuqv46N/+sf+9nL/59X1/dXdfjCdruu7wVjfPD7X49MOprEafvTp493Np+vr/c1oYK+b4cmazbrZ7NqLL3/u"
    "BnNZb7/8uVj17XCGFtvNajX8Mdx2uuGPdjCk5bDQ3XqwhPHP4dfb/vsXj4/WDp+wHFf91V/jh/162Jvdrl0+bsCiWXardt0/7cu3"
    "v/r2N826XS23o2kv1u2u6VfrwVD6XdMe3mPbb7tt/2jrz697ftni6+u+vGy0sNXBEhfDdxxO9rCU221z+EEzWO/js3x91WAny2b8"
    "ryfbef7Nom261XI8EINBr79a29d/2W0Gi//G4r785jsrfPrp4Qt8+adPT7b48mhfn2zx7aMtnp9tXOJxtX9dtX27Hfft8c/nhV51"
    "wxOvBkfw+F+DS1j3jz9YHn709EjDkRh2dPjF45+Pvx8+se2f3uPwt81oCoff/TY6rjef7j/e3V6+/uflo1/8n68e9JdmtR4p795/"
    "HB3lvw7n4eD5f3Scw3Hq18M7vX3/4dUvg7N8++nD1fuPT0dn2L/V4BMe/zgsU/EfDKu3v7t6PCvD0Xn3/u3b/cfLw9MM3/LV4Lgv"
    "PwzPc/j9brceItEYNK5+vzx89dHBb9rhsT9efRi+8neOfPjh/o+ru/d/7i+fTt/t4ey9v7q9bK5vX4/ve397eXizt38+fsKwwhcv"
    "v+Jm/5/7N4dD/vvV9e3+51cdos7XV93d3H/3os/XP33W6uXfn3mPFz/n89Xt7fhF75fff0YzupKff33in7/49n/tx/B7Yk2al17z"
    "w1s1P7zo7tPd1WB/bf9wsMrHPW/Hh7m5+vC4VZd/DT9ZD7GvH5bh8h+Dgx18y6Yb//LfX//yZtjf2+EEPp274e+37z92wwdu+s36"
    "8Pu7d5d/DO+03G2a4fy8+mO0+nazXvbDFvxxeT84yGe3Nf51eKvBYW3XY94xphBDZBxzmfvmMY8YsvmneP7qvv3hR8NXuXn36fL3"
    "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"
    "ePUfz0+0WTVNtxwepF8N32HRNJvt8MbDvxlWaje82fJitd72hw/YDP9+M/5m2Sy3h18N/27d7pr16qLdLvumf/7p8PNNt2yb5fhR"
    "r69eX+6vrz7f7t9ejifzb8Nzb8cfX19f3t1cfb788/LN/c3l/efHRxrOwvaHX3/8x93XXzfddvf06/8ev8BitVlv2ovD/45ffvpf"
    "x2f79I/97eX+z6vr+6u7/QH40QxO4M3jJz9+4HY78mi9+fTx7ubT9fX+ZtzQ183w0d2wE+uuvXj+c7HZdM3wx3q97LfjUq433fqw"
    "Xptxab/97fjR7fAWy+E//moOX2PYz2Y5PNui65rdsIHDf6yGf9L3w9qudqt2eOmvz695fsnzKxZfX7Lruu7RoJbjN113m+EXw8MM"
    "Hzp868P+PP33sEfrdb8cfrfut+v+aevW/aZZb7//B4cN/fL3xdNHPH3C4ukjvv0Hz/96tMDDZzx9xPhtx6/966rt22GXF1/+HFfm"
    "8D/Ncjhiw1cfLG78+/D/v40n6s2n+493t5ev/3n5eGT/56sv+GWzGuzl/cfxBP/rYBaH4PHjif6lH97k7fsPByf09tOHq/cfn8yn"
    "Xe42zWDAhz8OpyfxB8OX2t9dPRnLENfevX/7dv/x8vBhw4MNruLyw/Bph9/vhoPZt6Nfu/r98vCdhsdfDx7p49WH/ej3vnUcw0/3"
    "f1zdvf9zf/lkfbcH23t/dXvZXN++Ht/2/vby8F5v/3z8gMXm4uUX3Oz/c3jf0cTvbu73P7/o4OSOv+jz9U+f1PQvv+Drm/x+dX37"
    "87u8+Emfr25vxy96v/z+U3a75fLn35741y+++1/70eGfWJP2pdf88FY/vObu093VYFfbh4OxPW53Mz7KzdWHwz5dXX9+dzUEtUcT"
    "P7iMdt02/XAcDoe/6cazPP5lMJ/n3w3mM/xmNziJ4Z+8u3x3df37sAjbMb68+q+rz5+HF2677XbdfAlDg0U/BaDBk1ze/n00wsfD"
    "N5y1w9/bbjV6i+FBb959uvz95mqwr08fB2vrmn/p2lePP74eTPTt1c1ghMu/bYcHHo1y/PmTWTer7fhEt0/n6fLN4y+6zaYfvPHt"
    "X+/v3rx7//GPYbmu7y8/7u9vPn0cFmF4hrtxxfa3d9/YzfKbn36+GqPqr6NXulg8e+nR3zz/dzP895dftKMrGv7shlcf/OH4rw5f"
    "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"
)
EMBEDDED_PHASE2_SHA256: str = "2ccb6d1022f2cb98e6be6e732c262cd3449d86958eda412493c1275a99ff5843"


def load_embedded_phase2_bundle() -> Dict[str, Any]:
    if not EMBEDDED_PHASE2_ZLIB_B64.strip() or EMBEDDED_PHASE2_ZLIB_B64 == "__INJECT_B64_HERE__":
        raise RuntimeError("No embedded Phase-2 certificate payload populated yet")
    raw = zlib.decompress(base64.b64decode(EMBEDDED_PHASE2_ZLIB_B64.encode("ascii")))
    if hashlib.sha256(raw).hexdigest() != EMBEDDED_PHASE2_SHA256:
        raise ValueError("Embedded Phase-2 certificate SHA-256 mismatch")
    return json.loads(raw.decode("utf-8"))


def load_certified_system(
    name: str,
) -> Tuple[ControlCertSpec, PolytopeTreeNode, List[Tuple[int, int, int]], Dict[str, Any]]:
    if name not in SYSTEM_NAMES:
        raise ValueError(f"Unknown certified Phase-2 system {name!r}; expected one of {SYSTEM_NAMES}")
    bundle = load_embedded_phase2_bundle()
    sys_payload = bundle["systems"][name]
    spec, tree, tight_path = spec_from_system_payload(sys_payload)
    meta = {k: v for k, v in sys_payload.items() if k != "tree"}
    meta["compute_pool"] = bundle["compute_pool"]
    meta["accelerator"] = bundle["accelerator"]
    meta["vram_mb"] = bundle["vram_mb"]
    return spec, tree, tight_path, meta


def load_all_certified_systems() -> Dict[
    str, Tuple[ControlCertSpec, PolytopeTreeNode, List[Tuple[int, int, int]], Dict[str, Any]]
]:
    bundle = load_embedded_phase2_bundle()
    out: Dict[str, Tuple[ControlCertSpec, PolytopeTreeNode, List[Tuple[int, int, int]], Dict[str, Any]]] = {}
    for name in SYSTEM_NAMES:
        sys_payload = bundle["systems"][name]
        spec, tree, tight_path = spec_from_system_payload(sys_payload)
        meta = {k: v for k, v in sys_payload.items() if k != "tree"}
        meta["compute_pool"] = bundle["compute_pool"]
        meta["accelerator"] = bundle["accelerator"]
        meta["vram_mb"] = bundle["vram_mb"]
        out[name] = (spec, tree, tight_path, meta)
    return out
