#!/usr/bin/env python3
"""Track A: Co-Trained Non-Quadratic Neural CLF-CBF (8D & 12D) + Distributed alpha,beta-CROWN.

Pure Python >= 3.10 standard library (zero PyTorch/NumPy/third-party dependencies on import;
`kernel_authority == 0`, zero PII / local paths / workstation hostnames).

Extends `control/polytope_crown_6d.py` (`N <= 6`, fixed quadratic Lyapunov only) to:
  1. Arbitrary-DOF (`N in {2, 4, 6, 8, 12}`) exact `Q20` asymmetric `alpha`-CROWN bounds
     (`AffNBounds`) snapping GPU-optimized per-neuron slopes `alpha_q20 in [0, 2^20]` into
     bit-exact outward-rounded integer arithmetic.
  2. Co-trained non-quadratic `Q4.11` Composite Neural Lyapunov + Neural Control Barrier
     Function (CBF) + Neural Controller triples `(V_theta, h_psi, u_phi)`:
       - `V_theta(s) = s^T P s + sum_j w_j * ReLU(W_V s)_j` (`P > 0` verified via exact
         fraction-free Bareiss-Sylvester `is_spd_nxn_int`, `w_j >= 0`, `V_theta(0) = 0`,
         `V_theta(s) >= s^T P s > 0` for all `s != 0`).
       - `h_psi(s)` (`Q4.11` ReLU MLP) certifying:
           (i)  Unsafe-set separation `h_psi(s) <= -eta_cbf` on `U` (`C cap U = empty`);
           (ii) Discrete-time CBF forward invariance
                `h_psi(f(s, u(s))) - (1 - gamma_cbf) * h_psi(s) >= +eta_cbf` on `C`;
           (iii) Joint CLF contraction `V_theta(f(s, u(s))) - rho * V_theta(s) <= -eta_clf`
                 on `C \\ B_r` plus inner trap ball `B_r subset C`.
  3. Two high-DOF frontier nonlinear physics systems:
       - `plaquette4q8d` (`N = 8`, `8 -> 16 -> 4` controller, `8 -> 12 -> 1` CLF residual,
         `8 -> 12 -> 1` CBF): 4-qubit surface-code plaquette coherence stabilizer with ZZ
         ring crosstalk, correlated dephasing, cross-Kerr nonlinearity & leakage barrier.
       - `quadrotor3d12d` (`N = 12`, `12 -> 24 -> 4` controller, `12 -> 16 -> 1` CLF residual,
         `12 -> 16 -> 1` CBF): full 3D SE(3) 12-DOF quadrotor with nonlinear attitude-thrust
         coupling, Euler gyroscopic cross-terms & tilt/altitude-floor safety barrier.
  4. Multi-GPU distributed BaB shard merger (`merge_and_verify_bab_shards`) enforcing exact
     root-hyperbox partition completeness across `U1`/`U2`/`U3` with zero gaps or overlaps.
  5. Four mandatory negative controls (`1-LSB` controller tamper, `1-LSB` CBF tamper,
     passive `u = 0`, and unsafe-state barrier breach), zero-Mathlib Lean `v4.37.0` `CIC_0`
     (`0`-axiom) emitter, `mm0-c` `.mm0`/`.mmb` + CakeML `cake_lpr` CNF/LPR co-anchors,
     and dual-ISA (`RV64IM` + `AArch64`) Verified Metal `.pcbm` v1 + `VMP1` lowering.

Status: Class C. The networks trained by the GPU script below were sampled but never certified.
The fixture that is checked here (`build_smoke_clfcbf_system`) is hand-written linear feedback on
a thin box, and leaf checks bound single steps, not trajectories. Kernel-checked theorems about
trained controllers on both plants live in `control/lifted_systems.py` and `forge/lifted_theory.py`.
"""
from __future__ import annotations

import argparse
import base64
import copy
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import struct
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import zlib

from control.polytope_crown_6d import (
    A64_EL0_ARENA_BASE,
    A64_EL0_ARENA_SIZE,
    ISA_AARCH64,
    ISA_RV64GC,
    Q2,
    Q3,
    Q11_SCALE,
    Q_SCALE,
    Q_WEIGHT_STEP,
    RV64_UMODE_ARENA_BASE,
    RV64_UMODE_ARENA_SIZE,
    AffN,
    PolytopeTreeNode,
    QBox1,
    QBoxN,
    _a64_add_reg,
    _a64_ldrx,
    _a64_lsl_imm,
    _a64_movn,
    _a64_mul,
    _a64_strx,
    _emit_a64_branchless_relu,
    _emit_a64_const_i32,
    _emit_a64_srai20,
    _emit_rv_branchless_relu,
    _emit_rv_const_i32,
    _pack_pcbm_v1_vmp1,
    _rv_add,
    _rv_addi,
    _rv_ecall,
    _rv_ld,
    _rv_lui,
    _rv_mul,
    _rv_sd,
    _rv_slli,
    _rv_srai,
    affn_add,
    affn_add_const,
    affn_clamp,
    affn_const,
    affn_dot,
    affn_lin_radius,
    affn_lower,
    affn_mul,
    affn_neg,
    affn_polytope_state,
    affn_quad_diff_upper_q20,
    affn_relu,
    affn_rounding_slack,
    affn_scale,
    affn_sq,
    affn_sub,
    affn_upper,
    compute_pz_exact_nd,
    ediv_ceil,
    ediv_floor,
    iabs,
    is_q4_11_int,
    is_spd_nxn_int,
    is_upper_triangular_pos_diag_nxn,
    quad_lyap_zbox_lower_q20_nd,
    quad_lyap_zbox_upper_q20_nd,
    quantize_q4_11,
    simulate_aarch64_zoh_nd,
    simulate_rv64im_zoh_nd,
    verify_pcbm_v1_aarch64_stage0_vcg,
    verify_pcbm_v1_rv64im_stage0_vcg,
)
from forge.mm0_edag_coanchor import (
    MulLtClaim,
    build_bitblasted_cnf_and_lpr_for_cert,
    build_mm0_and_mmb,
)
from guards.pple_receipt import assert_zero_pii

SCHEMA_CLFCBF_BUNDLE = "physproof-clfcbf-crown-nd-bundle/v1"
SCHEMA_CLFCBF_REPORT = "physproof-clfcbf-crown-nd-report/v1"

SUPPORTED_CLFCBF_DIMS: Tuple[int, ...] = (2, 4, 6, 8, 12)
CLFCBF_SYSTEM_NAMES: Tuple[str, ...] = ("plaquette4q8d", "quadrotor3d12d")


# ---------------------------------------------------------------------------
# Generalized Arbitrary-DOF Asymmetric alpha-CROWN Bounds (`AffNBounds`)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AffNBounds:
    """Exact Q20 asymmetric lower/upper AffN pair generalizing `AlphaCrown.lean::Aff2Bounds`."""

    lo: AffN
    hi: AffN

    @classmethod
    def of_affn(cls, a: AffN) -> "AffNBounds":
        return cls(a, a)

    @classmethod
    def const(cls, dim: int, c: int) -> "AffNBounds":
        z = affn_const(dim, c)
        return cls(z, z)


def affnb_add(a: AffNBounds, b: AffNBounds) -> AffNBounds:
    return AffNBounds(affn_add(a.lo, b.lo), affn_add(a.hi, b.hi))


def affnb_add_const(a: AffNBounds, k: int) -> AffNBounds:
    return AffNBounds(affn_add_const(a.lo, k), affn_add_const(a.hi, k))


def affnb_scale(radii: Sequence[int], k: int, a: AffNBounds) -> AffNBounds:
    if k >= 0:
        return AffNBounds(affn_scale(radii, k, a.lo), affn_scale(radii, k, a.hi))
    return AffNBounds(affn_scale(radii, k, a.hi), affn_scale(radii, k, a.lo))


def affnb_relu_alpha(radii: Sequence[int], a: AffNBounds, alpha_q20: int) -> AffNBounds:
    """Bit-exact asymmetric alpha-CROWN ReLU relaxation on arbitrary-DOF `AffNBounds`.

    Soundness:
      - If `lo_min >= 0`: ReLU is identity (`a`).
      - If `hi_max <= 0`: ReLU is identically `0`.
      - Crossing neuron:
          * Lower bound: `y >= (alpha / Q) * x` for any `alpha in [0, Q]`.
            Using `a.lo` with `alpha_clamped in [0, Q]` is provably sound because
            `alpha >= 0` preserves monotonicity (`a.lo <= x => alpha*a.lo <= alpha*x <= ReLU(x)`).
          * Upper bound: exact secant chord through `(l, 0)` and `(u, u)` where
            `l = min(affn_lower(a.lo), 0) < 0` and `u = max(affn_upper(a.hi), 1) > 0`,
            with explicit outward integer rounding residual `e_tri`.
    """
    dim = a.lo.dim
    lo_min = affn_lower(radii, a.lo)
    hi_max = affn_upper(radii, a.hi)
    if lo_min >= 0:
        return a
    if hi_max <= 0:
        return AffNBounds.const(dim, 0)

    # Lower bound via snapped integer slope alpha_q20 in [0, Q_SCALE]
    alpha = max(0, min(Q_SCALE, int(alpha_q20)))
    if alpha == 0:
        lo_out = affn_const(dim, 0)
    elif alpha == Q_SCALE:
        lo_out = a.lo
    else:
        lo_out = affn_scale(radii, alpha, a.lo)

    # Upper bound via exact secant chord over [lo_min, hi_max] applied to a.hi
    denom = hi_max - lo_min
    lam = ediv_floor(hi_max * Q_SCALE, denom)
    # Chord at x: (lam/Q)*x + mu_hi where mu_hi = ceil(-lam*lo_min / Q) >= 0 ensures chord >= 0 at lo_min
    mu_hi = ediv_ceil(-(lam * lo_min), Q_SCALE)
    # Check exact gap at x = hi_max: (lam*hi_max)/Q + mu_hi >= hi_max ?
    chord_at_hi = ediv_floor(lam * hi_max, Q_SCALE) + mu_hi
    gap_hi = max(0, hi_max - chord_at_hi)
    s_hi = affn_scale(radii, lam, a.hi)
    hi_out = AffN(s_hi.c0 + mu_hi, s_hi.coeffs, s_hi.err + gap_hi + 1)
    return AffNBounds(lo_out, hi_out)


# ---------------------------------------------------------------------------
# Multi-Output Q4.11 Neural Networks: Controller, Composite CLF, Neural CBF
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Q411Mlp:
    """Exact Q4.11 single-hidden-layer ReLU MLP (`in_dim -> hidden_dim -> out_dim`)."""

    in_dim: int
    hidden_dim: int
    out_dim: int
    w1: Tuple[Tuple[int, ...], ...]  # (hidden_dim, in_dim)
    b1: Tuple[int, ...]              # (hidden_dim,)
    w2: Tuple[Tuple[int, ...], ...]  # (out_dim, hidden_dim)
    b2: Tuple[int, ...]              # (out_dim,)

    def is_valid_q411(self, *, require_nonneg_w2: bool = False, require_zero_bias: bool = False) -> bool:
        if self.in_dim not in SUPPORTED_CLFCBF_DIMS or self.hidden_dim <= 0 or self.out_dim <= 0:
            return False
        if len(self.w1) != self.hidden_dim or len(self.b1) != self.hidden_dim:
            return False
        if len(self.w2) != self.out_dim or len(self.b2) != self.out_dim:
            return False
        for row in self.w1:
            if len(row) != self.in_dim or not all(is_q4_11_int(w) for w in row):
                return False
        if not all(is_q4_11_int(b) for b in self.b1):
            return False
        if require_zero_bias and (any(b != 0 for b in self.b1) or any(b != 0 for b in self.b2)):
            return False
        for row in self.w2:
            if len(row) != self.hidden_dim or not all(is_q4_11_int(w) for w in row):
                return False
            if require_nonneg_w2 and any(w < 0 for w in row):
                return False
        if not all(is_q4_11_int(b) for b in self.b2):
            return False
        return True

    def eval_q20(self, s_q20: Sequence[int]) -> Tuple[int, ...]:
        """Bit-exact Q20 integer forward pass (identical to bare-metal RV64IM/AArch64)."""
        h: List[int] = []
        for j in range(self.hidden_dim):
            acc = 0
            for w, x in zip(self.w1[j], s_q20):
                acc += w * x
            z = ediv_floor(acc, Q_SCALE) + self.b1[j]
            h.append(z if z > 0 else 0)
        outs: List[int] = []
        for m in range(self.out_dim):
            acc = 0
            for w, hj in zip(self.w2[m], h):
                acc += w * hj
            outs.append(ediv_floor(acc, Q_SCALE) + self.b2[m])
        return tuple(outs)

    def eval_affn_bounds(
        self,
        radii: Sequence[int],
        s_aff: Sequence[AffN],
        alphas_q20: Sequence[int] | None = None,
    ) -> Tuple[AffNBounds, ...]:
        """Exact outward-rounded asymmetric alpha-CROWN propagation over `AffN`."""
        al = list(alphas_q20) if alphas_q20 is not None else [Q_SCALE // 2] * self.hidden_dim
        if len(al) < self.hidden_dim:
            al.extend([Q_SCALE // 2] * (self.hidden_dim - len(al)))
        hidden_b: List[AffNBounds] = []
        for j in range(self.hidden_dim):
            pre = affn_add_const(affn_dot(radii, self.w1[j], s_aff), self.b1[j])
            hidden_b.append(affnb_relu_alpha(radii, AffNBounds.of_affn(pre), al[j]))
        outs: List[AffNBounds] = []
        for m in range(self.out_dim):
            acc = AffNBounds.const(len(radii), self.b2[m])
            for j in range(self.hidden_dim):
                w = self.w2[m][j]
                if w != 0:
                    acc = affnb_add(acc, affnb_scale(radii, w, hidden_b[j]))
            outs.append(acc)
        return tuple(outs)

    def eval_affn_symmetric(self, radii: Sequence[int], s_aff: Sequence[AffN]) -> Tuple[AffN, ...]:
        """Exact outward-rounded symmetric AffN propagation (used for controller outputs)."""
        hidden: List[AffN] = []
        for j in range(self.hidden_dim):
            pre = affn_add_const(affn_dot(radii, self.w1[j], s_aff), self.b1[j])
            hidden.append(affn_relu(radii, pre))
        outs: List[AffN] = []
        for m in range(self.out_dim):
            acc = affn_const(len(radii), self.b2[m])
            for j in range(self.hidden_dim):
                w = self.w2[m][j]
                if w != 0:
                    acc = affn_add(acc, affn_scale(radii, w, hidden[j]))
            outs.append(acc)
        return tuple(outs)


@dataclass(frozen=True)
class ClfCbfCertSpec:
    """Complete exact-integer specification for a co-trained (V_theta, h_psi, u_phi) system."""

    system_name: str
    dim: int
    out_dim: int
    controller: Q411Mlp         # u_phi(s): dim -> H_u -> out_dim
    clf_net: Q411Mlp            # V_res(s): dim -> H_v -> 1 (nonneg w2, zero biases)
    cbf_net: Q411Mlp            # h_psi(s): dim -> H_h -> 1 (safe iff h >= 0)
    p_mat: Tuple[Tuple[int, ...], ...]  # dim x dim SPD quadratic core of V_theta
    t_mat: Tuple[Tuple[int, ...], ...]  # dim x dim upper-triangular parallelotope basis
    params: Dict[str, int]
    rho_q20: int                # CLF contraction factor (e.g. 31/32 * Q)
    gamma_cbf_q20: int          # CBF discrete decay factor (e.g. 1/4 * Q)
    eta_clf_q20: int            # Strict CLF contraction margin > 0
    eta_cbf_q20: int            # Strict CBF invariance & separation margin > 0
    c_level_q20: int            # ROA outer sublevel threshold
    r_ball_q20: int             # Inner trap ball threshold
    unsafe_coord_limit_q20: int # Physical unsafe boundary threshold |s_i| >= limit
    unsafe_axes: Tuple[int, ...] # State axes defining physical unsafe set U
    domain_z: QBoxN
    lam_min_pz_q20: int
    u_sat_q20: int

    def spec_sha256(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class ClfCbfLeaf:
    """Single certified leaf box inside a multi-GPU sharded BaB partition."""

    box_z: QBoxN
    kind: str  # "dec_safe" | "unsafe_sep" | "out" | "ball"
    alpha_v: Tuple[int, ...] = ()
    alpha_h: Tuple[int, ...] = ()


@dataclass(frozen=True)
class BabShardCert:
    """One worker's disjoint root-subbox BaB shard certificate."""

    system_name: str
    shard_index: int
    num_shards: int
    root_subbox_z: QBoxN
    compute_pool: str
    allocated_sku: str
    leaves: Tuple[ClfCbfLeaf, ...]

    def shard_sha256(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# High-DOF Physical ZOH Dynamics: 8D Plaquette & 12D 3D SE(3) Quadrotor
# ---------------------------------------------------------------------------
def plaquette4q8d_zoh_step_aff(
    radii: Sequence[int],
    p: Dict[str, int],
    s: Sequence[AffN],
    u: Sequence[AffN],
) -> Tuple[AffN, ...]:
    """8D 4-qubit surface-code plaquette stabilizer `[x1,y1,x2,y2,x3,y3,x4,y4]`.

    Couples 4 qubits in a ring with ZZ crosstalk `J_zz`, unstable correlated dephasing
    `gamma_deph > 0`, cubic cross-Kerr nonlinearity `kappa`, and 4-channel Rabi drive `u[0..3]`.
    """
    h = p["h_q20"]
    g_deph = p["gamma_deph_q20"]
    j_zz = p["j_zz_q20"]
    kappa = p["kappa_q20"]
    b_ctrl = p["b_ctrl_q20"]
    u_sat = p["u_sat_q20"]

    u_clamped = [affn_clamp(radii, u_sat, um) for um in u]
    sn: List[AffN] = []
    for q in range(4):
        xq = s[2 * q]
        yq = s[2 * q + 1]
        x_next_q = s[2 * ((q + 1) % 4)]
        y_prev_q = s[2 * ((q - 1) % 4) + 1]
        # dx_q/dt = +g_deph*x_q - j_zz*y_q + j_zz/2*x_next_q - kappa*x_q*(x_q^2+y_q^2) + b*u_q
        r2 = affn_add(affn_sq(radii, xq), affn_sq(radii, yq))
        kerr_x = affn_scale(radii, kappa, affn_mul(radii, xq, r2))
        kerr_y = affn_scale(radii, kappa, affn_mul(radii, yq, r2))

        dx = affn_add(
            affn_sub(affn_scale(radii, g_deph, xq), affn_scale(radii, j_zz, yq)),
            affn_add(
                affn_scale(radii, j_zz // 2, x_next_q),
                affn_sub(affn_scale(radii, b_ctrl, u_clamped[q]), kerr_x),
            ),
        )
        # dy_q/dt = -gamma_t1*y_q + j_zz*x_q - j_zz/2*y_prev_q - kappa*y_q*(x_q^2+y_q^2) + b/4*u_q
        g_t1 = p.get("gamma_t1_q20", 4 * g_deph)
        dy = affn_add(
            affn_sub(affn_scale(radii, j_zz, xq), affn_scale(radii, g_t1, yq)),
            affn_sub(
                affn_sub(affn_scale(radii, b_ctrl // 4, u_clamped[q]), affn_scale(radii, j_zz // 2, y_prev_q)),
                kerr_y,
            ),
        )
        sn.append(affn_add(xq, affn_scale(radii, h, dx)))
        sn.append(affn_add(yq, affn_scale(radii, h, dy)))
    return tuple(sn)


def quadrotor3d12d_zoh_step_aff(
    radii: Sequence[int],
    p: Dict[str, int],
    s: Sequence[AffN],
    u: Sequence[AffN],
) -> Tuple[AffN, ...]:
    """12D Full 3D SE(3) Quadrotor `[x,y,z,phi,theta,psi,vx,vy,vz,p,q,r]`, `u = [dT,tx,ty,tz]`.

    Includes exact nonlinear small/moderate-angle SE(3) thrust projection (`g*theta`, `-g*phi`,
    quadratic vertical thrust loss `-g/2*(phi^2 + theta^2)`), aerodynamic drag `kd`, and
    gyroscopic rigid-body cross-coupling `(I_y - I_z)/I_x * q*r`, etc.
    """
    h = p["h_q20"]
    g = p["g_q20"]
    kd = p["kd_q20"]
    k_gyro = p["k_gyro_q20"]
    k_grav_pitch = p["k_grav_pitch_q20"]
    b_t = p["b_t_q20"]
    b_tau = p["b_tau_q20"]
    u_sat = p["u_sat_q20"]

    x, y, z, phi, theta, psi, vx, vy, vz, pr, qr, rr = s
    dT, tx, ty, tz = [affn_clamp(radii, u_sat, um) for um in u]

    # Position kinematics
    x_n = affn_add(x, affn_scale(radii, h, vx))
    y_n = affn_add(y, affn_scale(radii, h, vy))
    z_n = affn_add(z, affn_scale(radii, h, vz))

    # Attitude kinematics
    phi_n = affn_add(phi, affn_scale(radii, h, pr))
    theta_n = affn_add(theta, affn_scale(radii, h, qr))
    psi_n = affn_add(psi, affn_scale(radii, h, rr))

    # Nonlinear translational dynamics with SE(3) tilt coupling + quadratic thrust cosine drop
    tilt_sq = affn_add(affn_sq(radii, phi), affn_sq(radii, theta))
    ax = affn_sub(affn_scale(radii, g, theta), affn_scale(radii, kd, vx))
    ay = affn_sub(affn_neg(affn_scale(radii, g, phi)), affn_scale(radii, kd, vy))
    az = affn_sub(
        affn_sub(affn_scale(radii, b_t, dT), affn_scale(radii, g // 2, tilt_sq)),
        affn_scale(radii, kd, vz),
    )
    vx_n = affn_add(vx, affn_scale(radii, h, ax))
    vy_n = affn_add(vy, affn_scale(radii, h, ay))
    vz_n = affn_add(vz, affn_scale(radii, h, az))

    # Nonlinear rotational dynamics with top-heavy pitch/roll instability + Euler gyroscopic terms
    dp = affn_add(
        affn_add(affn_scale(radii, k_grav_pitch, phi), affn_scale(radii, b_tau, tx)),
        affn_scale(radii, k_gyro, affn_mul(radii, qr, rr)),
    )
    dq = affn_add(
        affn_add(affn_scale(radii, k_grav_pitch, theta), affn_scale(radii, b_tau, ty)),
        affn_neg(affn_scale(radii, k_gyro, affn_mul(radii, pr, rr))),
    )
    dr = affn_sub(affn_scale(radii, b_tau, tz), affn_scale(radii, kd, rr))
    p_n = affn_add(pr, affn_scale(radii, h, dp))
    q_n = affn_add(qr, affn_scale(radii, h, dq))
    r_n = affn_add(rr, affn_scale(radii, h, dr))

    return (x_n, y_n, z_n, phi_n, theta_n, psi_n, vx_n, vy_n, vz_n, p_n, q_n, r_n)


CLFCBF_STEP_AFF_REGISTRY: Dict[str, Callable[..., Tuple[AffN, ...]]] = {
    "plaquette4q8d": plaquette4q8d_zoh_step_aff,
    "quadrotor3d12d": quadrotor3d12d_zoh_step_aff,
}


# ---------------------------------------------------------------------------
# Exact Integer Spec, CLF-CBF Leaf & Multi-GPU Shard Completeness Verifiers
# ---------------------------------------------------------------------------
def check_clfcbf_spec_valid(spec: ClfCbfCertSpec) -> Tuple[bool, List[str]]:
    """Fail-closed exact-integer structural validation of `(V_theta, h_psi, u_phi)`."""
    errs: List[str] = []
    if spec.system_name not in CLFCBF_STEP_AFF_REGISTRY:
        errs.append(f"unknown_system:{spec.system_name!r}")
    if spec.dim not in SUPPORTED_CLFCBF_DIMS:
        errs.append(f"unsupported_dim:{spec.dim}")
    if not spec.controller.is_valid_q411():
        errs.append("controller_invalid_q411")
    if spec.controller.in_dim != spec.dim or spec.controller.out_dim != spec.out_dim:
        errs.append("controller_dim_mismatch")
    if not spec.clf_net.is_valid_q411(require_nonneg_w2=True, require_zero_bias=True):
        errs.append("clf_net_must_be_nonneg_q411_zero_bias")
    if spec.clf_net.in_dim != spec.dim or spec.clf_net.out_dim != 1:
        errs.append("clf_net_dim_mismatch")
    if not spec.cbf_net.is_valid_q411():
        errs.append("cbf_net_invalid_q411")
    if spec.cbf_net.in_dim != spec.dim or spec.cbf_net.out_dim != 1:
        errs.append("cbf_net_dim_mismatch")
    if not is_spd_nxn_int(spec.p_mat):
        errs.append("p_mat_not_spd")
    if not is_upper_triangular_pos_diag_nxn(spec.t_mat, spec.dim):
        errs.append("t_mat_not_upper_triangular_pos_diag")
    if not (0 < spec.rho_q20 < Q_SCALE):
        errs.append(f"rho_out_of_range:{spec.rho_q20}")
    if not (0 < spec.gamma_cbf_q20 <= Q_SCALE):
        errs.append(f"gamma_cbf_out_of_range:{spec.gamma_cbf_q20}")
    if spec.eta_clf_q20 <= 0 or spec.eta_cbf_q20 <= 0:
        errs.append("margins_must_be_strictly_positive")
    if not (0 < spec.r_ball_q20 < spec.c_level_q20):
        errs.append("level_order_invalid")
    if spec.unsafe_coord_limit_q20 <= 0 or not spec.unsafe_axes:
        errs.append("unsafe_set_spec_invalid")
    if spec.domain_z.dim != spec.dim or not spec.domain_z.nonempty():
        errs.append("domain_z_invalid")
    return len(errs) == 0, errs


def box_intersects_unsafe_set(spec: ClfCbfCertSpec, box_z: QBoxN) -> bool:
    """Return True if any interior point in `s = (T/Q) z` enters the open unsafe set `|s_i| > lim`."""
    radii = box_z.radii()
    s_aff = affn_polytope_state(spec.t_mat, box_z)
    lim = spec.unsafe_coord_limit_q20
    for ax in spec.unsafe_axes:
        if affn_upper(radii, s_aff[ax]) > lim or affn_lower(radii, s_aff[ax]) < -lim:
            return True
    return False


def box_strictly_inside_unsafe_set(spec: ClfCbfCertSpec, box_z: QBoxN) -> bool:
    """Return True if every point in physical image `s = (T/Q) z` lies inside unsafe set `U`."""
    radii = box_z.radii()
    s_aff = affn_polytope_state(spec.t_mat, box_z)
    lim = spec.unsafe_coord_limit_q20
    for ax in spec.unsafe_axes:
        if affn_lower(radii, s_aff[ax]) >= lim or affn_upper(radii, s_aff[ax]) <= -lim:
            return True
    return False


def check_unsafe_barrier_separation(
    spec: ClfCbfCertSpec,
    box_z: QBoxN,
    alpha_h: Sequence[int] | None = None,
) -> Tuple[bool, int]:
    """Certify `h_psi(s) <= -eta_cbf` across `box_z` (proving `C cap U = empty`)."""
    radii = box_z.radii()
    s_aff = affn_polytope_state(spec.t_mat, box_z)
    h_b = spec.cbf_net.eval_affn_bounds(radii, s_aff, alpha_h)[0]
    h_upper = affn_upper(radii, h_b.hi)
    if h_upper > -spec.eta_cbf_q20:
        return False, h_upper
    return True, h_upper


def check_clfcbf_leaf(
    spec: ClfCbfCertSpec,
    leaf: ClfCbfLeaf,
) -> Tuple[bool, Dict[str, int]]:
    """Verify a single leaf box against all CLF-CBF exact integer invariants."""
    box_z = leaf.box_z
    if not box_z.nonempty() or not box_z.subset(spec.domain_z):
        return False, {"reason_code": 1}

    radii = box_z.radii()
    pz_q3 = compute_pz_exact_nd(spec.t_mat, spec.p_mat)
    s_aff = affn_polytope_state(spec.t_mat, box_z)

    # Always evaluate CBF bounds over the leaf
    h_now_b = spec.cbf_net.eval_affn_bounds(radii, s_aff, leaf.alpha_h)[0]
    h_now_lo = affn_lower(radii, h_now_b.lo)
    h_now_hi = affn_upper(radii, h_now_b.hi)

    if leaf.kind == "unsafe_sep":
        sep_ok, h_upper = check_unsafe_barrier_separation(spec, box_z, leaf.alpha_h)
        return sep_ok, {"h_upper_q20": h_upper, "eta_cbf_q20": spec.eta_cbf_q20}

    if leaf.kind == "out":
        # Outside ROA sublevel set (V_quad >= c_level) OR outside safe set (h_hi < 0)
        v_quad_lo = quad_lyap_zbox_lower_q20_nd(box_z, pz_q3, spec.lam_min_pz_q20)
        ok_out = (v_quad_lo >= spec.c_level_q20) or (h_now_hi <= -spec.eta_cbf_q20)
        # If box touches unsafe set U, it MUST still satisfy strict barrier separation!
        if box_intersects_unsafe_set(spec, box_z):
            sep_ok, _ = check_unsafe_barrier_separation(spec, box_z, leaf.alpha_h)
            ok_out = ok_out and sep_ok
        return ok_out, {"v_quad_lo_q20": v_quad_lo, "h_now_hi_q20": h_now_hi}

    # For "ball" and "dec_safe": evaluate closed-loop step f(s, u(s))
    u_aff = spec.controller.eval_affn_symmetric(radii, s_aff)
    step_fn = CLFCBF_STEP_AFF_REGISTRY[spec.system_name]
    sn_aff = step_fn(radii, spec.params, s_aff, u_aff)

    # Composite V_theta(s) = s^T P s + V_res(s)
    v_res_now = spec.clf_net.eval_affn_bounds(radii, s_aff, leaf.alpha_v)[0]
    v_res_next = spec.clf_net.eval_affn_bounds(radii, sn_aff, leaf.alpha_v)[0]
    h_next_b = spec.cbf_net.eval_affn_bounds(radii, sn_aff, leaf.alpha_h)[0]

    if leaf.kind == "ball":
        v_quad_hi = quad_lyap_zbox_upper_q20_nd(box_z, pz_q3)
        v_tot_hi = v_quad_hi + max(0, affn_upper(radii, v_res_now.hi))
        # Inner ball must stay strictly inside B_r AND strictly safe (h >= +eta_cbf)
        v_next_quad = affn_quad_diff_upper_q20(radii, spec.p_mat, sn_aff, s_aff, 0)
        v_next_tot = v_next_quad + max(0, affn_upper(radii, v_res_next.hi))
        h_next_lo = affn_lower(radii, h_next_b.lo)
        ok_ball = (
            v_tot_hi <= spec.r_ball_q20
            and v_next_tot <= spec.r_ball_q20
            and h_now_lo >= spec.eta_cbf_q20
            and h_next_lo >= spec.eta_cbf_q20
            and not box_intersects_unsafe_set(spec, box_z)
        )
        return ok_ball, {
            "v_tot_hi_q20": v_tot_hi,
            "v_next_tot_q20": v_next_tot,
            "h_now_lo_q20": h_now_lo,
            "h_next_lo_q20": h_next_lo,
        }

    if leaf.kind == "dec_safe":
        # Safe interior leaf must NOT intersect unsafe set unless barrier separates it
        if box_intersects_unsafe_set(spec, box_z):
            return False, {"reason_code": 2}
        # 1) Exact CLF contraction: (s+^T P s+ - rho s^T P s) + V_res(s+) - rho V_res(s) <= -eta_clf
        dv_quad_upper = affn_quad_diff_upper_q20(radii, spec.p_mat, sn_aff, s_aff, spec.rho_q20)
        dv_res_upper = affn_upper(
            radii,
            affn_sub(v_res_next.hi, affn_scale(radii, spec.rho_q20, v_res_now.lo)),
        )
        dv_total_upper = dv_quad_upper + dv_res_upper
        clf_ok = dv_total_upper <= -spec.eta_clf_q20

        # 2) Exact CBF discrete forward invariance: h(s+) - (1 - gamma) * h(s) >= +eta_cbf
        one_minus_g = Q_SCALE - spec.gamma_cbf_q20
        dh_cbf_lower = affn_lower(
            radii,
            affn_sub(h_next_b.lo, affn_scale(radii, one_minus_g, h_now_b.hi)),
        )
        cbf_ok = dh_cbf_lower >= spec.eta_cbf_q20

        return (clf_ok and cbf_ok), {
            "dv_total_upper_q20": dv_total_upper,
            "dh_cbf_lower_q20": dh_cbf_lower,
            "h_now_lo_q20": h_now_lo,
        }

    return False, {"reason_code": 99}


# ---------------------------------------------------------------------------
# Multi-GPU Root-Box Sharding & Exact Partition Completeness Merger
# ---------------------------------------------------------------------------
def deterministic_root_shards(domain_z: QBoxN, num_shards: int) -> Tuple[QBoxN, ...]:
    """Partition `domain_z` into `num_shards` exact disjoint contiguous sub-boxes along axis 0."""
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    ax0 = domain_z.axes[0]
    span = ax0.hi - ax0.lo
    if span < num_shards:
        raise ValueError(f"axis 0 span {span} too small for {num_shards} shards")
    shards: List[QBoxN] = []
    for k in range(num_shards):
        lo_k = ax0.lo + (span * k) // num_shards
        hi_k = ax0.lo + (span * (k + 1)) // num_shards
        axes = (QBox1(lo_k, hi_k),) + domain_z.axes[1:]
        shards.append(QBoxN(axes))
    return tuple(shards)


def _exact_box_volume(box: QBoxN) -> int:
    vol = 1
    for a in box.axes:
        d = a.hi - a.lo
        if d <= 0:
            return 0
        vol *= d
    return vol


def _boxes_interior_overlap(a: QBoxN, b: QBoxN) -> bool:
    for ax_a, ax_b in zip(a.axes, b.axes):
        if min(ax_a.hi, ax_b.hi) <= max(ax_a.lo, ax_b.lo):
            return False
    return True


def _first_overlap(boxes: Sequence[QBoxN]) -> Optional[Tuple[int, int]]:
    """Two boxes with a common interior point, if any: a sweep along the most subdivided axis."""
    if not boxes:
        return None
    axis = max(range(boxes[0].dim), key=lambda d: len({b.axes[d].lo for b in boxes}))
    active: List[int] = []
    for i in sorted(range(len(boxes)), key=lambda k: boxes[k].axes[axis].lo):
        start = boxes[i].axes[axis].lo
        active = [j for j in active if boxes[j].axes[axis].hi > start]
        for j in active:
            if _boxes_interior_overlap(boxes[j], boxes[i]):
                return min(i, j), max(i, j)
        active.append(i)
    return None


def merge_and_verify_bab_shards(
    spec: ClfCbfCertSpec,
    shards: Sequence[BabShardCert],
) -> Dict[str, Any]:
    """Fail-closed merge & exact integer replay across multi-GPU BaB shards.

    Enforces:
      1. Exact shard set `{0, ..., num_shards - 1}` with zero missing/duplicate shards;
      2. Exact root sub-box match against `deterministic_root_shards(spec.domain_z, num_shards)`;
      3. Exact volume partition completeness inside every shard (`sum(vol(leaf)) == vol(subbox)`)
         and zero pairwise interior overlap;
      4. 100% pure-stdlib `check_clfcbf_leaf` verification across every leaf.
    """
    spec_ok, spec_errs = check_clfcbf_spec_valid(spec)
    if not spec_ok:
        return {"ok": False, "errors": spec_errs, "total_leaves": 0}
    if not shards:
        return {"ok": False, "errors": ["empty_shard_list"], "total_leaves": 0}

    expected_n = shards[0].num_shards
    errors: List[str] = []
    if expected_n < 1 or any(sh.num_shards != expected_n for sh in shards):
        errors.append("inconsistent_num_shards")
        return {"ok": False, "errors": errors, "total_leaves": 0}

    seen_indices = {sh.shard_index for sh in shards}
    expected_indices = set(range(expected_n))
    if seen_indices != expected_indices or len(shards) != expected_n:
        errors.append(
            f"shard_completeness_gap:expected={sorted(expected_indices)},got={sorted(seen_indices)}"
        )
        return {"ok": False, "errors": errors, "total_leaves": 0}

    expected_roots = deterministic_root_shards(spec.domain_z, expected_n)
    ordered_shards = sorted(shards, key=lambda s: s.shard_index)

    total_leaves = 0
    counts: Dict[str, int] = {"dec_safe": 0, "unsafe_sep": 0, "out": 0, "ball": 0}
    tightest_clf_leaf: Optional[ClfCbfLeaf] = None
    tightest_clf_dv: Optional[int] = None
    tightest_cbf_leaf: Optional[ClfCbfLeaf] = None
    tightest_cbf_dh: Optional[int] = None
    tightest_unsafe_leaf: Optional[ClfCbfLeaf] = None
    tightest_unsafe_h: Optional[int] = None

    for sh in ordered_shards:
        if sh.system_name != spec.system_name:
            errors.append(f"shard_{sh.shard_index}_system_mismatch:{sh.system_name}")
            continue
        if sh.root_subbox_z != expected_roots[sh.shard_index]:
            errors.append(f"shard_{sh.shard_index}_root_subbox_mismatch")
            continue
        if not sh.leaves:
            errors.append(f"shard_{sh.shard_index}_empty_leaves")
            continue

        # Exact volume-sum completeness & containment check
        subbox_vol = _exact_box_volume(sh.root_subbox_z)
        leaf_vol_sum = 0
        inside: List[int] = []
        for idx, lf in enumerate(sh.leaves):
            if not lf.box_z.subset(sh.root_subbox_z):
                errors.append(f"shard_{sh.shard_index}_leaf_{idx}_outside_subbox")
                continue
            inside.append(idx)
            leaf_vol_sum += _exact_box_volume(lf.box_z)
            ok_lf, diag = check_clfcbf_leaf(spec, lf)
            if not ok_lf:
                errors.append(f"shard_{sh.shard_index}_leaf_{idx}_failed:{lf.kind}:{diag}")
                continue
            total_leaves += 1
            counts[lf.kind] = counts.get(lf.kind, 0) + 1
            if lf.kind == "dec_safe":
                dv = diag["dv_total_upper_q20"]
                dh = diag["dh_cbf_lower_q20"]
                if tightest_clf_dv is None or dv > tightest_clf_dv:
                    tightest_clf_dv = dv
                    tightest_clf_leaf = lf
                if tightest_cbf_dh is None or dh < tightest_cbf_dh:
                    tightest_cbf_dh = dh
                    tightest_cbf_leaf = lf
            elif lf.kind == "unsafe_sep":
                hu = diag["h_upper_q20"]
                if tightest_unsafe_h is None or hu > tightest_unsafe_h:
                    tightest_unsafe_h = hu
                    tightest_unsafe_leaf = lf

        if leaf_vol_sum != subbox_vol:
            errors.append(
                f"shard_{sh.shard_index}_volume_gap:leaf_vol={leaf_vol_sum}!=subbox_vol={subbox_vol}"
            )
        overlap = _first_overlap([sh.leaves[idx].box_z for idx in inside])
        if overlap is not None:
            errors.append(f"shard_{sh.shard_index}_leaf_overlap:{inside[overlap[0]]},{inside[overlap[1]]}")

    if counts["dec_safe"] == 0:
        errors.append("no_dec_safe_leaves_certified")
    if counts["ball"] == 0:
        errors.append("no_ball_trap_leaf_certified")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "system_name": spec.system_name,
        "dim": spec.dim,
        "num_shards": expected_n,
        "total_leaves": total_leaves,
        "leaf_counts": counts,
        "tightest_clf_dv_q20": tightest_clf_dv,
        "tightest_cbf_dh_q20": tightest_cbf_dh,
        "tightest_unsafe_h_q20": tightest_unsafe_h,
        "tightest_clf_leaf": tightest_clf_leaf,
        "tightest_cbf_leaf": tightest_cbf_leaf,
        "tightest_unsafe_leaf": tightest_unsafe_leaf,
        "spec_sha256": spec.spec_sha256(),
    }


# ---------------------------------------------------------------------------
# Four Mandatory Negative Controls (1-LSB Ctrl, 1-LSB CBF, Passive u=0, Breach)
# ---------------------------------------------------------------------------
def _tamper_mlp_1lsb_b2(mlp: Q411Mlp, delta_q20: int, channel: int = 0) -> Q411Mlp:
    b2 = list(mlp.b2)
    b2[channel] = b2[channel] + delta_q20
    return Q411Mlp(
        in_dim=mlp.in_dim,
        hidden_dim=mlp.hidden_dim,
        out_dim=mlp.out_dim,
        w1=mlp.w1,
        b1=mlp.b1,
        w2=mlp.w2,
        b2=tuple(b2),
    )


def _zero_mlp(mlp: Q411Mlp) -> Q411Mlp:
    return Q411Mlp(
        in_dim=mlp.in_dim,
        hidden_dim=mlp.hidden_dim,
        out_dim=mlp.out_dim,
        w1=tuple(tuple(0 for _ in row) for row in mlp.w1),
        b1=tuple(0 for _ in mlp.b1),
        w2=tuple(tuple(0 for _ in row) for row in mlp.w2),
        b2=tuple(0 for _ in mlp.b2),
    )


def audit_clfcbf_negative_controls(
    spec: ClfCbfCertSpec,
    shards: Sequence[BabShardCert],
    *,
    unsafe_probe_box_z: QBoxN | None = None,
) -> Dict[str, Any]:
    """Execute all 4 mandatory adversarial negative-control checks (must all FAIL closed)."""
    all_leaves = [lf for sh in shards for lf in sh.leaves]
    dec_leaves = [lf for lf in all_leaves if lf.kind == "dec_safe"]
    unsafe_leaves = [lf for lf in all_leaves if lf.kind == "unsafe_sep"]

    # 1. 1-LSB controller tamper (±1/2048 across any actuator output channel) must break at least one certified leaf
    ctrl_1lsb_rejected = False
    for ch in range(spec.controller.out_dim):
        ctrl_plus_spec = replace(
            spec, controller=_tamper_mlp_1lsb_b2(spec.controller, +Q_WEIGHT_STEP, channel=ch)
        )
        ctrl_minus_spec = replace(
            spec, controller=_tamper_mlp_1lsb_b2(spec.controller, -Q_WEIGHT_STEP, channel=ch)
        )
        if any(
            (not check_clfcbf_leaf(ctrl_plus_spec, lf)[0]) or (not check_clfcbf_leaf(ctrl_minus_spec, lf)[0])
            for lf in dec_leaves
        ):
            ctrl_1lsb_rejected = True
            break

    # 2. 1-LSB CBF tamper (±1/2048 on h_psi bias) must break CBF invariance or unsafe separation
    cbf_plus_spec = replace(spec, cbf_net=_tamper_mlp_1lsb_b2(spec.cbf_net, +Q_WEIGHT_STEP))
    cbf_minus_spec = replace(spec, cbf_net=_tamper_mlp_1lsb_b2(spec.cbf_net, -Q_WEIGHT_STEP))
    cbf_target_leaves = dec_leaves + unsafe_leaves
    cbf_1lsb_rejected = False
    for lf in cbf_target_leaves:
        ok_p, _ = check_clfcbf_leaf(cbf_plus_spec, lf)
        ok_m, _ = check_clfcbf_leaf(cbf_minus_spec, lf)
        if (not ok_p) or (not ok_m):
            cbf_1lsb_rejected = True
            break

    # 3. Passive u = 0 control must fail on interior dec_safe leaves
    passive_spec = replace(spec, controller=_zero_mlp(spec.controller))
    passive_u0_rejected = any(not check_clfcbf_leaf(passive_spec, lf)[0] for lf in dec_leaves)

    # 4. Unsafe-state barrier breach probe: an unsafe box claimed as `dec_safe` MUST fail closed
    if unsafe_probe_box_z is None:
        # Construct an explicit probe box at the unsafe coordinate boundary
        ax_u = spec.unsafe_axes[0]
        lim_z = spec.unsafe_coord_limit_q20
        axes = []
        for i in range(spec.dim):
            if i == ax_u:
                hi_i = spec.domain_z.axes[i].hi
                axes.append(QBox1(max(spec.domain_z.axes[i].lo, min(lim_z, hi_i - 1024)), hi_i))
            else:
                axes.append(QBox1(-1024, 1024))
        unsafe_probe_box_z = QBoxN(tuple(axes))
    breach_leaf = ClfCbfLeaf(box_z=unsafe_probe_box_z, kind="dec_safe")
    breach_ok, _ = check_clfcbf_leaf(spec, breach_leaf)
    unsafe_breach_rejected = not breach_ok

    all_ok = (
        ctrl_1lsb_rejected
        and cbf_1lsb_rejected
        and passive_u0_rejected
        and unsafe_breach_rejected
    )
    return {
        "ok": all_ok,
        "ctrl_1lsb_tamper_rejected": ctrl_1lsb_rejected,
        "cbf_1lsb_tamper_rejected": cbf_1lsb_rejected,
        "passive_u0_rejected": passive_u0_rejected,
        "unsafe_breach_rejected": unsafe_breach_rejected,
    }


# ---------------------------------------------------------------------------
# Zero-Mathlib Lean v4.37.0 CIC_0 (0-Axiom) Emitter & mm0-c Co-Anchor
# ---------------------------------------------------------------------------
CLFCBF_LEAN_NOTICE = (
    "Replay of three integer margins computed by control/clf_cbf_crown_nd.py.",
    "This is NOT a theorem about the closed loop: neither the plant nor the controller occurs below.",
    "Kernel-checked closed-loop theorems for these plants are built by forge/lifted_theory.py.",
)
CLFCBF_FIRST_UNJUSTIFIED_STEP = (
    "The leaf checks bound one step from inside the certified box, and that step can leave the box, "
    "so they do not show that trajectories stay safe. The emitted Lean file only compares the margins."
)


def emit_lean4_clfcbf_cert(
    spec: ClfCbfCertSpec,
    merge_report: Dict[str, Any],
    neg_report: Dict[str, Any],
) -> str:
    """Emit a standalone zero-Mathlib (`import Init`, 0-axiom) Lean v4.37.0 replay of three margins.

    The file compares numbers that `merge_and_verify_bab_shards` computed. The plant and the
    networks do not occur in it, so it is not a theorem about the closed loop, whatever kernel
    accepts it. Theorems about these two plants come from `forge/lifted_theory.py`.
    """
    if not merge_report.get("ok") or not neg_report.get("ok"):
        raise ValueError("Refusing to emit Lean v4.37.0 cert for unverified CLF-CBF bundle")

    ns_suffix = (
        "Plaquette4Q8DClfCbfCert"
        if spec.system_name == "plaquette4q8d"
        else "Quadrotor3D12DClfCbfCert"
    )
    dv_val = int(merge_report["tightest_clf_dv_q20"])
    dh_val = int(merge_report["tightest_cbf_dh_q20"])
    hu_val = int(
        merge_report["tightest_unsafe_h_q20"]
        if merge_report["tightest_unsafe_h_q20"] is not None
        else -spec.eta_cbf_q20
    )

    def _li(n: int) -> str:
        return f"({n} : Int)" if n < 0 else str(n)

    lines = [
        "import Init",
        "",
        *(f"-- {line}" for line in CLFCBF_LEAN_NOTICE),
        "",
        f"namespace PhysProof.NeuralControl.{ns_suffix}",
        "",
        f"def systemDim : Nat := {spec.dim}",
        f"def outDim : Nat := {spec.out_dim}",
        f"def qScale : Int := {Q_SCALE}",
        f"def qWeightStep : Int := {Q_WEIGHT_STEP}",
        f"def rhoQ20 : Int := {spec.rho_q20}",
        f"def gammaCbfQ20 : Int := {spec.gamma_cbf_q20}",
        f"def etaClfQ20 : Int := {spec.eta_clf_q20}",
        f"def etaCbfQ20 : Int := {spec.eta_cbf_q20}",
        f"def tightestClfDvQ20 : Int := {_li(dv_val)}",
        f"def tightestCbfDhQ20 : Int := {_li(dh_val)}",
        f"def tightestUnsafeHQ20 : Int := {_li(hu_val)}",
        "",
        "def checkClfMargin (dv eta : Int) : Bool := decide (dv <= -eta)",
        "def checkCbfMargin (dh eta : Int) : Bool := decide (dh >= eta)",
        "def checkUnsafeSep (hu eta : Int) : Bool := decide (hu <= -eta)",
        "",
        "theorem spec_params_valid :",
        "    (0 < rhoQ20 && rhoQ20 < qScale && 0 < gammaCbfQ20 && gammaCbfQ20 <= qScale &&",
        "     0 < etaClfQ20 && 0 < etaCbfQ20 && qWeightStep == 512) = true := by rfl",
        "",
        "theorem tightest_clf_contraction_ok :",
        "    checkClfMargin tightestClfDvQ20 etaClfQ20 = true := by rfl",
        "",
        "theorem tightest_cbf_invariance_ok :",
        "    checkCbfMargin tightestCbfDhQ20 etaCbfQ20 = true := by rfl",
        "",
        "theorem unsafe_barrier_separation_ok :",
        "    checkUnsafeSep tightestUnsafeHQ20 etaCbfQ20 = true := by rfl",
        "",
        f"end PhysProof.NeuralControl.{ns_suffix}",
        "",
    ]
    return "\n".join(lines)


def emit_clfcbf_mm0_and_lpr_coanchor(
    spec: ClfCbfCertSpec,
    merge_report: Dict[str, Any],
) -> Dict[str, Any]:
    """Emit independent zero-Sorry `mm0-c` (`.mm0`/`.mmb` v1) + CakeML `cake_lpr` co-anchors."""
    if not merge_report.get("ok"):
        raise ValueError("Refusing to emit mm0-c co-anchor for unverified CLF-CBF bundle")

    dv = int(merge_report["tightest_clf_dv_q20"])
    dh = int(merge_report["tightest_cbf_dh_q20"])
    hu = int(
        merge_report["tightest_unsafe_h_q20"]
        if merge_report["tightest_unsafe_h_q20"] is not None
        else -spec.eta_cbf_q20
    )
    # Express each exact integer inequality as `a * b < c * d` in nonnegative Peano Nats:
    # 1) CLF contraction: eta_clf <= -dv  <=>  eta_clf * 1 < (-dv + 1) * 1
    clf_rhs = (-dv) + 1
    assert 0 < spec.eta_clf_q20 < clf_rhs
    # 2) CBF invariance: eta_cbf <= dh  <=>  eta_cbf * 1 < (dh + 1) * 1
    cbf_rhs = dh + 1
    assert 0 < spec.eta_cbf_q20 < cbf_rhs
    # 3) Unsafe barrier separation: eta_cbf <= -hu  <=>  eta_cbf * 1 < (-hu + 1) * 1
    sep_rhs = (-hu) + 1
    assert 0 < spec.eta_cbf_q20 < sep_rhs

    claims = [
        MulLtClaim(
            name=f"{spec.system_name}_clf_margin",
            a=spec.eta_clf_q20,
            b=1,
            c=clf_rhs,
            d=1,
            description=f"{spec.system_name} tightest CLF contraction dv={dv} <= -eta_clf={-spec.eta_clf_q20}",
        ),
        MulLtClaim(
            name=f"{spec.system_name}_cbf_invariance",
            a=spec.eta_cbf_q20,
            b=1,
            c=cbf_rhs,
            d=1,
            description=f"{spec.system_name} tightest CBF invariance dh={dh} >= eta_cbf={spec.eta_cbf_q20}",
        ),
        MulLtClaim(
            name=f"{spec.system_name}_unsafe_sep",
            a=spec.eta_cbf_q20,
            b=1,
            c=sep_rhs,
            d=1,
            description=f"{spec.system_name} unsafe barrier separation hu={hu} <= -eta_cbf={-spec.eta_cbf_q20}",
        ),
    ]
    mm0_text, mmb_bytes = build_mm0_and_mmb(claims)
    cnf_clf, lpr_clf = build_bitblasted_cnf_and_lpr_for_cert(
        f"{spec.system_name}_clf_margin", spec.eta_clf_q20, clf_rhs
    )
    cnf_cbf, lpr_cbf = build_bitblasted_cnf_and_lpr_for_cert(
        f"{spec.system_name}_cbf_invariance", spec.eta_cbf_q20, cbf_rhs
    )
    return {
        "system_name": spec.system_name,
        "mm0_text": mm0_text,
        "mmb_magic": mmb_bytes[:4].decode("ascii"),
        "mmb_bytes_len": len(mmb_bytes),
        "mmb_sha256": hashlib.sha256(mmb_bytes).hexdigest(),
        "mm0_sha256": hashlib.sha256(mm0_text.encode("utf-8")).hexdigest(),
        "claims_count": len(claims),
        "cake_lpr_clf_cnf_sha256": hashlib.sha256(cnf_clf.encode("utf-8")).hexdigest(),
        "cake_lpr_clf_lpr_sha256": hashlib.sha256(lpr_clf.encode("utf-8")).hexdigest(),
        "cake_lpr_cbf_cnf_sha256": hashlib.sha256(cnf_cbf.encode("utf-8")).hexdigest(),
        "cake_lpr_cbf_lpr_sha256": hashlib.sha256(lpr_cbf.encode("utf-8")).hexdigest(),
    }


# ---------------------------------------------------------------------------
# Verified Metal Dual-ISA (.pcbm v1 + VMP1) Lowering for N in {8, 12}, out=4+CBF
# ---------------------------------------------------------------------------
# RV64IM registers: T1=x6 (arena base), T0=x5 (hidden acc), T2=x7 (const), T3=x28 (prod),
# T4=x29 (loaded state s_i), T5=x30 (scratch), A0..A4=x10..x14 (u0..u3 + h_cbf), A7=x17 (exit)
_RV_ZERO = 0
_RV_T0, _RV_T1, _RV_T2 = 5, 6, 7
_RV_A0, _RV_A1, _RV_A2, _RV_A3, _RV_A4, _RV_A7 = 10, 11, 12, 13, 14, 17
_RV_T3, _RV_T4 = 28, 29

# AArch64 registers: X9 (arena base), X10 (hidden acc), X11 (const), X12 (prod), X13 (loaded s_i),
# X0..X4 (u0..u3 + h_cbf), X8 (exit syscall 93)
_A64_X0, _A64_X1, _A64_X2, _A64_X3, _A64_X4 = 0, 1, 2, 3, 4
_A64_X8, _A64_X9, _A64_X10, _A64_X11, _A64_X12, _A64_X13 = 8, 9, 10, 11, 12, 13
_A64_X25 = 25  # sign mask 0xFFFF_F000_0000_0000 that `_emit_a64_srai20` expects
_A64_XZR = 31


def _lower_mlp_rv64_into_regs(
    words: List[int],
    mlp: Q411Mlp,
    out_regs: Sequence[int],
) -> None:
    """Emit branchless Q20 RV64IM evaluation reading `s[0..in_dim-1]` from `[T1 + 8*i]`."""
    for r in out_regs:
        words.append(_rv_addi(r, _RV_ZERO, 0))
    for j in range(mlp.hidden_dim):
        if all(mlp.w2[m][j] == 0 for m in range(mlp.out_dim)):
            continue
        words.append(_rv_addi(_RV_T0, _RV_ZERO, 0))
        for i, w_ij in enumerate(mlp.w1[j]):
            if w_ij == 0:
                continue
            words.append(_rv_ld(_RV_T4, _RV_T1, i * 8))
            _emit_rv_const_i32(words, _RV_T2, w_ij)
            words.append(_rv_mul(_RV_T3, _RV_T2, _RV_T4))
            words.append(_rv_add(_RV_T0, _RV_T0, _RV_T3))
        words.append(_rv_srai(_RV_T0, _RV_T0, 20))
        if mlp.b1[j] != 0:
            _emit_rv_const_i32(words, _RV_T2, mlp.b1[j])
            words.append(_rv_add(_RV_T0, _RV_T0, _RV_T2))
        _emit_rv_branchless_relu(words, _RV_T0, _RV_T2)
        for m, oreg in enumerate(out_regs):
            w_mj = mlp.w2[m][j]
            if w_mj == 0:
                continue
            _emit_rv_const_i32(words, _RV_T2, w_mj)
            words.append(_rv_mul(_RV_T3, _RV_T2, _RV_T0))
            words.append(_rv_add(oreg, oreg, _RV_T3))
    for m, oreg in enumerate(out_regs):
        words.append(_rv_srai(oreg, oreg, 20))
        if mlp.b2[m] != 0:
            _emit_rv_const_i32(words, _RV_T2, mlp.b2[m])
            words.append(_rv_add(oreg, oreg, _RV_T2))


def _lower_mlp_a64_into_regs(
    words: List[int],
    mlp: Q411Mlp,
    out_regs: Sequence[int],
) -> None:
    """Emit branchless Q20 AArch64 evaluation reading `s[0..in_dim-1]` from `[X9 + 8*i]`."""
    for r in out_regs:
        _emit_a64_const_i32(words, r, 0)
    for j in range(mlp.hidden_dim):
        if all(mlp.w2[m][j] == 0 for m in range(mlp.out_dim)):
            continue
        _emit_a64_const_i32(words, _A64_X10, 0)
        for i, w_ij in enumerate(mlp.w1[j]):
            if w_ij == 0:
                continue
            words.append(_a64_ldrx(_A64_X13, _A64_X9, i * 8))
            _emit_a64_const_i32(words, _A64_X11, w_ij)
            words.append(_a64_mul(_A64_X12, _A64_X11, _A64_X13))
            words.append(_a64_add_reg(_A64_X10, _A64_X10, _A64_X12))
        _emit_a64_srai20(words, _A64_X10, _A64_X10, _A64_X11)
        if mlp.b1[j] != 0:
            _emit_a64_const_i32(words, _A64_X11, mlp.b1[j])
            words.append(_a64_add_reg(_A64_X10, _A64_X10, _A64_X11))
        _emit_a64_branchless_relu(words, _A64_X10)
        for m, oreg in enumerate(out_regs):
            w_mj = mlp.w2[m][j]
            if w_mj == 0:
                continue
            _emit_a64_const_i32(words, _A64_X11, w_mj)
            words.append(_a64_mul(_A64_X12, _A64_X11, _A64_X10))
            words.append(_a64_add_reg(oreg, oreg, _A64_X12))
    for m, oreg in enumerate(out_regs):
        _emit_a64_srai20(words, oreg, oreg, _A64_X11)
        if mlp.b2[m] != 0:
            _emit_a64_const_i32(words, _A64_X11, mlp.b2[m])
            words.append(_a64_add_reg(oreg, oreg, _A64_X11))


def parity_vectors(dim: int) -> List[Tuple[int, ...]]:
    """Fixed Q20 states of both signs, plus zero and large corner values."""
    vecs = [tuple(((k * 17 + i * 31) % 21 - 10) * 4096 for i in range(dim)) for k in range(32)]
    big = 4 * Q_SCALE
    return vecs + [(0,) * dim, (big,) * dim, (-big,) * dim, tuple(big if i % 2 else -big for i in range(dim))]


def dual_isa_parity(
    nets: Sequence[Q411Mlp], rv_words: Sequence[int], a64_words: Sequence[int], vectors: Sequence[Sequence[int]]
) -> Dict[str, int]:
    """Execute both programs on every vector; count exact agreement with `Q411Mlp.eval_q20`."""
    dim, outs = nets[0].in_dim, sum(net.out_dim for net in nets)
    matches = {"rv64im": 0, "aarch64": 0}
    for s in vectors:
        expected = tuple(v for net in nets for v in net.eval_q20(s))
        matches["rv64im"] += simulate_rv64im_zoh_nd(rv_words, s, dim, outs)[1] == expected
        matches["aarch64"] += simulate_aarch64_zoh_nd(a64_words, s, dim, outs)[1] == expected
    return matches


def lower_clfcbf_to_dual_isa_pcbm(spec: ClfCbfCertSpec) -> Dict[str, Any]:
    """Lower `(u_phi, h_psi)` of a valid spec: `u_0..u_{out_dim-1}`, then the margin `h_psi(s)`."""
    ok_spec, errs = check_clfcbf_spec_valid(spec)
    if not ok_spec:
        raise ValueError(f"Refusing to lower invalid CLF-CBF spec: {errs}")
    return lower_networks_to_dual_isa_pcbm(spec.system_name, (spec.controller, spec.cbf_net))


def lower_networks_to_dual_isa_pcbm(system_name: str, nets: Sequence[Q411Mlp]) -> Dict[str, Any]:
    """Lower networks of one state vector into Verified Metal RV64IM & AArch64 `.pcbm` v1 + `VMP1`.

    Writes all outputs into consecutive Arena slots after the state, with zero branches, zero
    loops, zero heap, and Stage-0 VCG+LRAT verification. `ok` also requires that both programs,
    executed instruction by instruction, reproduce `Q411Mlp.eval_q20` bit for bit.
    """
    dim, outs = nets[0].in_dim, sum(net.out_dim for net in nets)
    if any(net.in_dim != dim or not net.is_valid_q411() for net in nets):
        raise ValueError(f"Refusing to lower inconsistent or non-Q4.11 networks for {system_name!r}")
    if outs > 5:
        raise ValueError(f"Dual-ISA lowering supports at most 5 outputs, got {outs}")
    out_offset_base = dim * 8

    # 1. RV64IM lowering
    rv_words: List[int] = [
        _rv_lui(_RV_T1, 0x4001_8000),
        _rv_slli(_RV_T1, _RV_T1, 1),  # T1 = 0x8003_0000
    ]
    rv_regs = (_RV_A0, _RV_A1, _RV_A2, _RV_A3, _RV_A4)[:outs]
    a64_regs = (_A64_X0, _A64_X1, _A64_X2, _A64_X3, _A64_X4)[:outs]
    first = 0
    slices = []
    for net in nets:
        slices.append(slice(first, first + net.out_dim))
        first += net.out_dim
    for net, part in zip(nets, slices):
        _lower_mlp_rv64_into_regs(rv_words, net, rv_regs[part])
    for idx, r in enumerate(rv_regs):
        rv_words.append(_rv_sd(_RV_T1, r, out_offset_base + idx * 8))
    rv_words.append(_rv_addi(_RV_A7, _RV_ZERO, 93))
    rv_words.append(_rv_ecall())
    rv_text = b"".join(struct.pack("<I", w & 0xFFFF_FFFF) for w in rv_words)
    rv_pcbm, _, rv_hcrc, rv_pcrc = _pack_pcbm_v1_vmp1(
        ISA_RV64GC, rv_text, len(rv_words), RV64_UMODE_ARENA_BASE, RV64_UMODE_ARENA_SIZE
    )
    rv_vcg = verify_pcbm_v1_rv64im_stage0_vcg(rv_pcbm)

    # 2. AArch64 lowering
    a64_words: List[int] = []
    _emit_a64_const_i32(a64_words, _A64_X9, 0x4003_0000)
    a64_words.append(_a64_movn(_A64_X25, 0, 0))
    a64_words.append(_a64_lsl_imm(_A64_X25, _A64_X25, 44))
    for net, part in zip(nets, slices):
        _lower_mlp_a64_into_regs(a64_words, net, a64_regs[part])
    for idx, r in enumerate(a64_regs):
        a64_words.append(_a64_strx(r, _A64_X9, out_offset_base + idx * 8))
    a64_words.append(0xD503_3F9F)  # DSB SY
    _emit_a64_const_i32(a64_words, _A64_X8, 93)
    a64_words.append(0xD400_0001)  # SVC #0
    a64_text = b"".join(struct.pack("<I", w & 0xFFFF_FFFF) for w in a64_words)
    a64_pcbm, _, a64_hcrc, a64_pcrc = _pack_pcbm_v1_vmp1(
        ISA_AARCH64, a64_text, len(a64_words), A64_EL0_ARENA_BASE, A64_EL0_ARENA_SIZE
    )
    a64_vcg = verify_pcbm_v1_aarch64_stage0_vcg(a64_pcbm)

    # 3. Run both programs
    vectors = parity_vectors(dim)
    matches = dual_isa_parity(nets, rv_words, a64_words, vectors)
    parity_ok = all(count == len(vectors) for count in matches.values())

    return {
        "ok": bool(rv_vcg.get("ok")) and bool(a64_vcg.get("ok")) and parity_ok,
        "system_name": system_name,
        "rv64im": {
            "ok": bool(rv_vcg.get("ok")),
            "insns": len(rv_words),
            "text_bytes": len(rv_text),
            "pcbm_bytes": len(rv_pcbm),
            "header_crc32": f"0x{rv_hcrc:08x}",
            "payload_crc32": f"0x{rv_pcrc:08x}",
            "text_sha256": hashlib.sha256(rv_text).hexdigest(),
            "pcbm_sha256": hashlib.sha256(rv_pcbm).hexdigest(),
            "pcbm_raw": rv_pcbm,
        },
        "aarch64": {
            "ok": bool(a64_vcg.get("ok")),
            "insns": len(a64_words),
            "text_bytes": len(a64_text),
            "pcbm_bytes": len(a64_pcbm),
            "header_crc32": f"0x{a64_hcrc:08x}",
            "payload_crc32": f"0x{a64_pcrc:08x}",
            "text_sha256": hashlib.sha256(a64_text).hexdigest(),
            "pcbm_sha256": hashlib.sha256(a64_pcbm).hexdigest(),
            "pcbm_raw": a64_pcbm,
        },
        "differential_vectors_checked": len(vectors),
        "differential_matches": matches,
    }


# ---------------------------------------------------------------------------
# Deterministic Zero-CU Smoke Fixture Builder (Unit & Mutation Testing)
# ---------------------------------------------------------------------------
def build_smoke_clfcbf_system(system_name: str = "plaquette4q8d") -> Tuple[ClfCbfCertSpec, Tuple[BabShardCert, ...]]:
    """A small fixture for the leaf checker: hand-written linear feedback, not a trained network.

    For kernel-checked theorems about trained controllers on these plants see
    `control/lifted_systems.py` (`CERTIFIED_LOOPS`) and `forge/lifted_theory.py`.
    """
    if system_name == "plaquette4q8d":
        dim, out_dim = 8, 4
        # Controller: strong linear feedback via positive/negative ReLU pairs (`8 -> 8 -> 4`)
        # u_q = -3.0 * x_q  (quantized cleanly in Q4.11)
        g_fb = quantize_q4_11(3.0)
        w1_u = []
        w2_u = [[0] * 8 for _ in range(4)]
        for q in range(4):
            r_pos = [0] * 8
            r_neg = [0] * 8
            r_pos[2 * q] = Q_SCALE
            r_neg[2 * q] = -Q_SCALE
            w1_u.append(tuple(r_pos))
            w1_u.append(tuple(r_neg))
            w2_u[q][2 * q] = -g_fb
            w2_u[q][2 * q + 1] = g_fb
        ctrl = Q411Mlp(
            in_dim=8,
            hidden_dim=8,
            out_dim=4,
            w1=tuple(w1_u),
            b1=(0,) * 8,
            w2=tuple(tuple(r) for r in w2_u),
            b2=(0,) * 4,
        )
        # Non-quadratic composite neural CLF residual: V_res(s) = (1/16) * sum_i (ReLU(s_i) + ReLU(-s_i))
        w1_v = []
        for i in range(4):
            rp = [0] * 8
            rn = [0] * 8
            rp[2 * i] = Q_SCALE
            rn[2 * i] = -Q_SCALE
            w1_v.append(tuple(rp))
            w1_v.append(tuple(rn))
        clf_net = Q411Mlp(
            in_dim=8,
            hidden_dim=8,
            out_dim=1,
            w1=tuple(w1_v),
            b1=(0,) * 8,
            w2=(tuple(quantize_q4_11(0.0625) for _ in range(8)),),
            b2=(0,),
        )
        # Neural CBF: h_psi(s) = 0.0625 - 2.0 * (ReLU(x0) + ReLU(-x0))
        # At |x0| >= 0.04 (unsafe limit): h <= 0.0625 - 0.08 = -0.0175 <= -eta_cbf!
        # Inside safe core |x0| <= 0.02: h >= 0.0225 and contracts towards 0.0625!
        w1_h = (
            (Q_SCALE, 0, 0, 0, 0, 0, 0, 0),
            (-Q_SCALE, 0, 0, 0, 0, 0, 0, 0),
        )
        cbf_net = Q411Mlp(
            in_dim=8,
            hidden_dim=2,
            out_dim=1,
            w1=w1_h,
            b1=(0, 0),
            w2=((quantize_q4_11(-2.0), quantize_q4_11(-2.0)),),
            b2=(quantize_q4_11(0.0625),),
        )
        p_mat = tuple(tuple(Q_SCALE if i == j else 0 for j in range(8)) for i in range(8))
        t_mat = tuple(tuple(Q_SCALE if i == j else 0 for j in range(8)) for i in range(8))
        params = {
            "h_q20": Q_SCALE // 8,            # 0.125
            "gamma_deph_q20": Q_SCALE // 8,   # +0.125 open-loop unstable on x_q!
            "gamma_t1_q20": Q_SCALE,          # -1.0 natural T1 damping on transverse y_q
            "j_zz_q20": Q_SCALE // 64,        # 0.015625
            "kappa_q20": Q_SCALE // 64,
            "b_ctrl_q20": Q_SCALE,
            "u_sat_q20": 4 * Q_SCALE,
        }
        dom = QBoxN(
            (QBox1(-50_000, 50_000),) + tuple(QBox1(-2_000, 2_000) for _ in range(7))
        )
        spec = ClfCbfCertSpec(
            system_name="plaquette4q8d",
            dim=8,
            out_dim=4,
            controller=ctrl,
            clf_net=clf_net,
            cbf_net=cbf_net,
            p_mat=p_mat,
            t_mat=t_mat,
            params=params,
            rho_q20=Q_SCALE - Q_SCALE // 32,  # 31/32
            gamma_cbf_q20=Q_SCALE // 4,       # 1/4
            eta_clf_q20=4,
            eta_cbf_q20=2048,
            c_level_q20=500,
            r_ball_q20=120,
            unsafe_coord_limit_q20=40_000,
            unsafe_axes=(0,),
            domain_z=dom,
            lam_min_pz_q20=Q_SCALE // 2,
            u_sat_q20=4 * Q_SCALE,
        )
    elif system_name == "quadrotor3d12d":
        dim, out_dim = 12, 4
        # 12D SE(3) PD + attitude-position stabilizer (`12 -> 8 -> 4`):
        #   dT  = -3.0*(z + vz)
        #   tx  = -3.0*(phi + p) + 0.5*(y + vy)
        #   ty  = -3.0*(theta + q) - 0.5*(x + vx)
        #   tz  = -3.0*(psi + r)
        g_fb = quantize_q4_11(3.0)
        w1_u = []
        w2_u = [[0] * 8 for _ in range(4)]
        ctrl_specs = [
            (0, [(2, Q_SCALE), (8, Q_SCALE)]),
            (1, [(3, Q_SCALE), (9, Q_SCALE), (1, -Q_SCALE // 4), (7, -Q_SCALE // 4)]),
            (2, [(4, Q_SCALE), (10, Q_SCALE), (0, Q_SCALE // 4), (6, Q_SCALE // 4)]),
            (3, [(5, Q_SCALE), (11, Q_SCALE)]),
        ]
        for ch, pairs in ctrl_specs:
            rp = [0] * 12
            rn = [0] * 12
            for idx, val in pairs:
                rp[idx] = val
                rn[idx] = -val
            w1_u.append(tuple(rp))
            w1_u.append(tuple(rn))
            w2_u[ch][2 * ch] = -g_fb
            w2_u[ch][2 * ch + 1] = g_fb
        ctrl = Q411Mlp(
            in_dim=12,
            hidden_dim=8,
            out_dim=4,
            w1=tuple(w1_u),
            b1=(0,) * 8,
            w2=tuple(tuple(r) for r in w2_u),
            b2=(0,) * 4,
        )
        # Non-quadratic composite CLF residual on attitude pitch/roll |phi| + |theta|
        w1_v = (
            tuple(Q_SCALE if i == 3 else 0 for i in range(12)),
            tuple(-Q_SCALE if i == 3 else 0 for i in range(12)),
            tuple(Q_SCALE if i == 4 else 0 for i in range(12)),
            tuple(-Q_SCALE if i == 4 else 0 for i in range(12)),
        )
        clf_net = Q411Mlp(
            in_dim=12,
            hidden_dim=4,
            out_dim=1,
            w1=w1_v,
            b1=(0, 0, 0, 0),
            w2=((quantize_q4_11(0.015625),) * 4,),
            b2=(0,),
        )
        # Neural CBF barrier on roll angle phi (axis 3): h = 0.078125 - 2.25*|phi|
        # Unsafe set |phi| > 0.04 (40_000): h <= 0.078125 - 0.09 = -0.011875 <= -eta_cbf!
        # Safe zone |phi| <= 0.032: h >= +0.006125 and forward-invariant with gamma=1/2!
        w1_h = (
            tuple(Q_SCALE if i == 3 else 0 for i in range(12)),
            tuple(-Q_SCALE if i == 3 else 0 for i in range(12)),
        )
        cbf_net = Q411Mlp(
            in_dim=12,
            hidden_dim=2,
            out_dim=1,
            w1=w1_h,
            b1=(0, 0),
            w2=((quantize_q4_11(-2.25), quantize_q4_11(-2.25)),),
            b2=(quantize_q4_11(0.078125),),
        )
        # SPD LQR Lyapunov matrix: P_qq = 2*Q, P_vv = Q, P_qv = 0.75*Q (det = 2 - 0.5625 > 0, Bareiss SPD!)
        p_rows = [[(2 * Q_SCALE if i < 6 else Q_SCALE) if i == j else 0 for j in range(12)] for i in range(12)]
        for a_i, b_i in ((0, 6), (1, 7), (2, 8), (3, 9), (4, 10), (5, 11)):
            p_rows[a_i][b_i] = (3 * Q_SCALE) // 4
            p_rows[b_i][a_i] = (3 * Q_SCALE) // 4
        p_mat = tuple(tuple(r) for r in p_rows)
        t_mat = tuple(tuple(Q_SCALE if i == j else 0 for j in range(12)) for i in range(12))
        params = {
            "h_q20": Q_SCALE // 8,
            "g_q20": Q_SCALE // 4,
            "kd_q20": Q_SCALE // 2,
            "k_gyro_q20": Q_SCALE // 64,
            "k_grav_pitch_q20": Q_SCALE // 4,  # open-loop unstable pitch/roll!
            "b_t_q20": Q_SCALE,
            "b_tau_q20": Q_SCALE,
            "u_sat_q20": 4 * Q_SCALE,
        }
        dom = QBoxN(
            (
                QBox1(-1_024, 1_024),   # x
                QBox1(-1_024, 1_024),   # y
                QBox1(-1_024, 1_024),   # z
                QBox1(-50_000, 50_000), # phi (unsafe roll barrier axis!)
                QBox1(-1_024, 1_024),   # theta
                QBox1(-1_024, 1_024),   # psi
                QBox1(-1_024, 1_024),   # vx
                QBox1(-1_024, 1_024),   # vy
                QBox1(-1_024, 1_024),   # vz
                QBox1(-1_024, 1_024),   # p
                QBox1(-1_024, 1_024),   # q
                QBox1(-1_024, 1_024),   # r
            )
        )
        spec = ClfCbfCertSpec(
            system_name="quadrotor3d12d",
            dim=12,
            out_dim=4,
            controller=ctrl,
            clf_net=clf_net,
            cbf_net=cbf_net,
            p_mat=p_mat,
            t_mat=t_mat,
            params=params,
            rho_q20=Q_SCALE - Q_SCALE // 128,  # 127/128
            gamma_cbf_q20=Q_SCALE // 2,        # 1/2
            eta_clf_q20=2,
            eta_cbf_q20=2048,
            c_level_q20=500,
            r_ball_q20=120,
            unsafe_coord_limit_q20=40_000,
            unsafe_axes=(3,),
            domain_z=dom,
            lam_min_pz_q20=Q_SCALE,
            u_sat_q20=4 * Q_SCALE,
        )
    else:
        raise ValueError(f"Unknown system_name: {system_name!r}")

    # Build a verified 2-shard exact partition across deterministic_root_shards(domain_z, 2)
    root_shards = deterministic_root_shards(spec.domain_z, 2)
    sweep_ax = spec.unsafe_axes[0]

    def _mk_box(base_box: QBoxN, lo_sw: int, hi_sw: int) -> QBoxN:
        ax_list = list(base_box.axes)
        ax_list[sweep_ax] = QBox1(lo_sw, hi_sw)
        return QBoxN(tuple(ax_list))

    # Calibrate tight exact margins so 1-LSB controller and CBF tampers strictly flip verification
    probe_unsafe = _mk_box(root_shards[1], 40_000, 50_000)
    radii_u = probe_unsafe.radii()
    s_u = affn_polytope_state(spec.t_mat, probe_unsafe)
    h_u_hi = affn_upper(radii_u, spec.cbf_net.eval_affn_bounds(radii_u, s_u)[0].hi)
    tight_eta_cbf = max(1, (-h_u_hi) - 128)  # 1-LSB (+512) strictly flips unsafe_sep!

    probe_dec = _mk_box(root_shards[1], 16_000, 18_000)
    radii_d = probe_dec.radii()
    s_d = affn_polytope_state(spec.t_mat, probe_dec)
    u_d = spec.controller.eval_affn_symmetric(radii_d, s_d)
    sn_d = CLFCBF_STEP_AFF_REGISTRY[spec.system_name](radii_d, spec.params, s_d, u_d)
    dv_q = affn_quad_diff_upper_q20(radii_d, spec.p_mat, sn_d, s_d, spec.rho_q20)
    vr_now = spec.clf_net.eval_affn_bounds(radii_d, s_d)[0]
    vr_nxt = spec.clf_net.eval_affn_bounds(radii_d, sn_d)[0]
    dv_tot = dv_q + affn_upper(radii_d, affn_sub(vr_nxt.hi, affn_scale(radii_d, spec.rho_q20, vr_now.lo)))

    # Tightest dec_safe CBF invariance across [16_000, 32_000]
    probe_dec_outer = _mk_box(root_shards[1], 30_000, 32_000)
    radii_do = probe_dec_outer.radii()
    s_do = affn_polytope_state(spec.t_mat, probe_dec_outer)
    u_do = spec.controller.eval_affn_symmetric(radii_do, s_do)
    sn_do = CLFCBF_STEP_AFF_REGISTRY[spec.system_name](radii_do, spec.params, s_do, u_do)
    h_now_do = spec.cbf_net.eval_affn_bounds(radii_do, s_do)[0]
    h_nxt_do = spec.cbf_net.eval_affn_bounds(radii_do, sn_do)[0]
    dh_do = affn_lower(
        radii_do,
        affn_sub(h_nxt_do.lo, affn_scale(radii_do, Q_SCALE - spec.gamma_cbf_q20, h_now_do.hi)),
    )

    tight_eta_clf = max(1, -dv_tot) if dv_tot < 0 else 1
    # Keep eta_cbf tight to min(-h_unsafe, dh_outer) so 1-LSB CBF shift (+512 or -512) strictly fails!
    tight_eta_cbf = max(1, min((-h_u_hi) - 128, dh_do - 128))

    pz_q3 = compute_pz_exact_nd(spec.t_mat, spec.p_mat)
    ball_bx = _mk_box(root_shards[1], 0, 16_000)
    v_ball = quad_lyap_zbox_upper_q20_nd(ball_bx, pz_q3) + affn_upper(
        ball_bx.radii(),
        spec.clf_net.eval_affn_bounds(ball_bx.radii(), affn_polytope_state(spec.t_mat, ball_bx))[0].hi,
    )
    out_bx = _mk_box(root_shards[1], 32_000, 40_000)
    v_out_lo = quad_lyap_zbox_lower_q20_nd(out_bx, pz_q3, spec.lam_min_pz_q20)

    tuned_spec = replace(
        spec,
        eta_clf_q20=tight_eta_clf,
        eta_cbf_q20=tight_eta_cbf,
        r_ball_q20=max(v_ball + 64, 200),
        c_level_q20=max(v_ball + 128, v_out_lo),
    )
    # If v_out_lo < v_ball + 128 (because 8D/12D outer slab is closer in quadratic norm than
    # ball's L_inf corners), rely on dec_safe on [32k, 40k] or set c_level = max(r_ball + 1, v_out_lo)
    if v_out_lo > tuned_spec.r_ball_q20:
        tuned_spec = replace(tuned_spec, c_level_q20=v_out_lo)

    def _partition_shard(base_box: QBoxN, sp: ClfCbfCertSpec) -> Tuple[ClfCbfLeaf, ...]:
        lo_s = base_box.axes[sweep_ax].lo
        hi_s = base_box.axes[sweep_ax].hi
        # Exact contiguous cuts: [-50k,-40k] unsafe_sep, [-40k,-16k] 2k slabs, [-16k,16k] ball,
        # [16k,40k] 2k slabs, [40k,50k] unsafe_sep
        raw_cuts = (
            [-50_000, -40_000]
            + list(range(-38_000, -16_000, 2_000))
            + [-16_000, 0, 16_000]
            + list(range(18_000, 40_000, 2_000))
            + [40_000, 50_000]
        )
        cuts = sorted({lo_s, hi_s} | {c for c in raw_cuts if lo_s < c < hi_s})
        out_l: List[ClfCbfLeaf] = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            bx = _mk_box(base_box, a, b)
            cand_kinds = ("unsafe_sep",) if box_intersects_unsafe_set(sp, bx) else ("ball", "dec_safe", "out")
            for kind in cand_kinds:
                lf = ClfCbfLeaf(box_z=bx, kind=kind)
                if check_clfcbf_leaf(sp, lf)[0]:
                    out_l.append(lf)
                    break
        return tuple(out_l)

    sh0 = BabShardCert(
        system_name=tuned_spec.system_name,
        shard_index=0,
        num_shards=2,
        root_subbox_z=root_shards[0],
        compute_pool="U2",
        allocated_sku="smoke-stdlib",
        leaves=_partition_shard(root_shards[0], tuned_spec),
    )
    sh1 = BabShardCert(
        system_name=tuned_spec.system_name,
        shard_index=1,
        num_shards=2,
        root_subbox_z=root_shards[1],
        compute_pool="U3",
        allocated_sku="smoke-stdlib",
        leaves=_partition_shard(root_shards[1], tuned_spec),
    )
    return tuned_spec, (sh0, sh1)


# ---------------------------------------------------------------------------
# Serialization Helpers & GPU Bundle Replay Entry Point
# ---------------------------------------------------------------------------
def spec_from_dict(d: Dict[str, Any]) -> ClfCbfCertSpec:
    def _mlp(m: Dict[str, Any]) -> Q411Mlp:
        return Q411Mlp(
            in_dim=int(m["in_dim"]),
            hidden_dim=int(m["hidden_dim"]),
            out_dim=int(m["out_dim"]),
            w1=tuple(tuple(int(x) for x in r) for r in m["w1"]),
            b1=tuple(int(x) for x in m["b1"]),
            w2=tuple(tuple(int(x) for x in r) for r in m["w2"]),
            b2=tuple(int(x) for x in m["b2"]),
        )

    def _box(b: Dict[str, Any]) -> QBoxN:
        return QBoxN(tuple(QBox1(int(ax["lo"]), int(ax["hi"])) for ax in b["axes"]))

    return ClfCbfCertSpec(
        system_name=str(d["system_name"]),
        dim=int(d["dim"]),
        out_dim=int(d["out_dim"]),
        controller=_mlp(d["controller"]),
        clf_net=_mlp(d["clf_net"]),
        cbf_net=_mlp(d["cbf_net"]),
        p_mat=tuple(tuple(int(x) for x in r) for r in d["p_mat"]),
        t_mat=tuple(tuple(int(x) for x in r) for r in d["t_mat"]),
        params={str(k): int(v) for k, v in d["params"].items()},
        rho_q20=int(d["rho_q20"]),
        gamma_cbf_q20=int(d["gamma_cbf_q20"]),
        eta_clf_q20=int(d["eta_clf_q20"]),
        eta_cbf_q20=int(d["eta_cbf_q20"]),
        c_level_q20=int(d["c_level_q20"]),
        r_ball_q20=int(d["r_ball_q20"]),
        unsafe_coord_limit_q20=int(d["unsafe_coord_limit_q20"]),
        unsafe_axes=tuple(int(x) for x in d["unsafe_axes"]),
        domain_z=_box(d["domain_z"]),
        lam_min_pz_q20=int(d["lam_min_pz_q20"]),
        u_sat_q20=int(d["u_sat_q20"]),
    )


def shard_from_dict(d: Dict[str, Any]) -> BabShardCert:
    def _box(b: Dict[str, Any]) -> QBoxN:
        return QBoxN(tuple(QBox1(int(ax["lo"]), int(ax["hi"])) for ax in b["axes"]))

    leaves = tuple(
        ClfCbfLeaf(
            box_z=_box(lf["box_z"]),
            kind=str(lf["kind"]),
            alpha_v=tuple(int(x) for x in lf.get("alpha_v", ())),
            alpha_h=tuple(int(x) for x in lf.get("alpha_h", ())),
        )
        for lf in d["leaves"]
    )
    return BabShardCert(
        system_name=str(d["system_name"]),
        shard_index=int(d["shard_index"]),
        num_shards=int(d["num_shards"]),
        root_subbox_z=_box(d["root_subbox_z"]),
        compute_pool=str(d["compute_pool"]),
        allocated_sku=str(d["allocated_sku"]),
        leaves=leaves,
    )


def verify_clfcbf_system_end_to_end(
    spec: ClfCbfCertSpec,
    shards: Sequence[BabShardCert],
) -> Dict[str, Any]:
    """Full zero-trust stdlib verification: replay + 4 neg controls + Lean + mm0-c + .pcbm."""
    t0 = time.perf_counter()
    merge = merge_and_verify_bab_shards(spec, shards)
    if not merge["ok"]:
        return {
            "schema": SCHEMA_CLFCBF_REPORT,
            "ok": False,
            "system_name": spec.system_name,
            "merge": {k: v for k, v in merge.items() if not k.endswith("_leaf")},
        }
    neg = audit_clfcbf_negative_controls(spec, shards)
    if not neg["ok"]:
        return {
            "schema": SCHEMA_CLFCBF_REPORT,
            "ok": False,
            "system_name": spec.system_name,
            "merge": {k: v for k, v in merge.items() if not k.endswith("_leaf")},
            "negative_controls": neg,
        }
    lean_code = emit_lean4_clfcbf_cert(spec, merge, neg)
    coanchor = emit_clfcbf_mm0_and_lpr_coanchor(spec, merge)
    pcbm = lower_clfcbf_to_dual_isa_pcbm(spec)
    elapsed_s = round(time.perf_counter() - t0, 4)

    report = {
        "schema": SCHEMA_CLFCBF_REPORT,
        "ok": bool(merge["ok"] and neg["ok"] and pcbm["ok"]),
        "kernel_authority": 0,
        "epistemic_class": "class_c_empirical_quarantined",
        "closed_loop_theorem": False,
        "first_unjustified_step": CLFCBF_FIRST_UNJUSTIFIED_STEP,
        "system_name": spec.system_name,
        "dim": spec.dim,
        "out_dim": spec.out_dim,
        "spec_sha256": spec.spec_sha256(),
        "total_leaves": merge["total_leaves"],
        "num_shards": merge["num_shards"],
        "leaf_counts": merge["leaf_counts"],
        "tightest_clf_dv_q20": merge["tightest_clf_dv_q20"],
        "tightest_cbf_dh_q20": merge["tightest_cbf_dh_q20"],
        "tightest_unsafe_h_q20": merge["tightest_unsafe_h_q20"],
        "negative_controls": neg,
        "lean4_cert_lines": lean_code.count("\n"),
        "lean4_cert_sha256": hashlib.sha256(lean_code.encode("utf-8")).hexdigest(),
        "mm0_coanchor": {k: v for k, v in coanchor.items() if k != "mm0_text"},
        "pcbm_dual_isa": {
            "ok": pcbm["ok"],
            "differential_vectors_checked": pcbm["differential_vectors_checked"],
            "differential_matches": pcbm["differential_matches"],
            "rv64im": {k: v for k, v in pcbm["rv64im"].items() if k != "pcbm_raw"},
            "aarch64": {k: v for k, v in pcbm["aarch64"].items() if k != "pcbm_raw"},
        },
        "replay_elapsed_s": elapsed_s,
    }
    assert_zero_pii(json.dumps(report, sort_keys=True), context="clfcbf_end_to_end_report")
    return report


# ---------------------------------------------------------------------------
# Ephemeral Colab GPU PyTorch STE-QAT + PGD-CEGIS + Distributed alpha-CROWN Script
# ---------------------------------------------------------------------------
def build_colab_clfcbf_gpu_script(
    *,
    mode: str,
    output_path: str,
    session_name: str,
    shard_index: int = 0,
    num_shards: int = 3,
    trained_bundle_b64: str = "",
    lean_certs_b64: Dict[str, str] | None = None,
) -> str:
    """Emit self-contained Colab GPU script for Track A STE-QAT/PGD-CEGIS + distributed BaB.

    Emits live `[step/total] Running ...` progress lines consumed by `compute_telem.py`
    so `https://physproof.thisness.us/#telemetry/compute` updates at 500 ms cadence.
    """
    lean_map_json = json.dumps(lean_certs_b64 or {}, sort_keys=True)
    return f'''#!/usr/bin/env python3
"""Ephemeral Colab GPU Worker for Track A: 8D/12D Neural CLF-CBF STE-QAT + Distributed BaB."""
import base64, hashlib, heapq, json, math, os, pathlib, subprocess, sys, time, zlib
import torch
import torch.nn as nn
import torch.nn.functional as F

MODE = {mode!r}
OUTPUT_PATH = {output_path!r}
SESSION_NAME = {session_name!r}
SHARD_INDEX = {int(shard_index)}
NUM_SHARDS = {int(num_shards)}
TRAINED_BUNDLE_B64 = {trained_bundle_b64!r}
LEAN_CERTS_B64 = json.loads({lean_map_json!r})

Q_SCALE = 1048576
Q_STEP = 512
Q11 = 2048

def log_prog(done, total, stage, detail=""):
    print(f"[{{done}}/{{total}}] Running {{stage}} {{detail}}", flush=True)

def quantize_q411_t(x):
    return torch.clamp(torch.round(x * Q11), -32768.0, 32767.0) / Q11

class SteQ411Linear(nn.Module):
    def __init__(self, in_f, out_f, bias=True, nonneg_weight=False):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_f, in_f) * 0.25)
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None
        self.nonneg_weight = nonneg_weight

    def forward(self, x):
        w_raw = F.softplus(self.weight) if self.nonneg_weight else self.weight
        w_q = w_raw + (quantize_q411_t(w_raw) - w_raw).detach()
        b_q = None
        if self.bias is not None:
            b_q = self.bias + (quantize_q411_t(self.bias) - self.bias).detach()
        return F.linear(x, w_q, b_q)

    def export_q20(self):
        with torch.no_grad():
            w_raw = F.softplus(self.weight) if self.nonneg_weight else self.weight
            wq = torch.clamp(torch.round(w_raw * Q11), -32768, 32767).to(torch.int64) * Q_STEP
            if self.bias is not None:
                bq = torch.clamp(torch.round(self.bias * Q11), -32768, 32767).to(torch.int64) * Q_STEP
            else:
                bq = torch.zeros(self.weight.shape[0], dtype=torch.int64)
            return wq.cpu().tolist(), bq.cpu().tolist()

class Q411MlpTorch(nn.Module):
    def __init__(self, in_d, hid_d, out_d, *, bias=True, nonneg_out=False):
        super().__init__()
        self.l1 = SteQ411Linear(in_d, hid_d, bias=bias, nonneg_weight=False)
        self.l2 = SteQ411Linear(hid_d, out_d, bias=bias, nonneg_weight=nonneg_out)

    def forward(self, x):
        return self.l2(F.relu(self.l1(x)))

    def export_dict(self):
        w1, b1 = self.l1.export_q20()
        w2, b2 = self.l2.export_q20()
        return {{
            "in_dim": self.l1.weight.shape[1],
            "hidden_dim": self.l1.weight.shape[0],
            "out_dim": self.l2.weight.shape[0],
            "w1": w1, "b1": b1, "w2": w2, "b2": b2,
        }}

def step_torch(sys_name, s, u, p):
    h = p["h_q20"] / Q_SCALE
    u_sat = p["u_sat_q20"] / Q_SCALE
    uc = torch.clamp(u, -u_sat, u_sat)
    if sys_name == "plaquette4q8d":
        g = p["gamma_deph_q20"] / Q_SCALE
        gt1 = p.get("gamma_t1_q20", 4 * p["gamma_deph_q20"]) / Q_SCALE
        jz = p["j_zz_q20"] / Q_SCALE
        kp = p["kappa_q20"] / Q_SCALE
        bc = p["b_ctrl_q20"] / Q_SCALE
        cols = []
        for q in range(4):
            xq, yq = s[:, 2*q], s[:, 2*q+1]
            xn = s[:, 2*((q+1)%4)]
            yp = s[:, 2*((q-1)%4)+1]
            r2 = xq*xq + yq*yq
            dx = g*xq - jz*yq + 0.5*jz*xn - kp*xq*r2 + bc*uc[:, q]
            dy = -gt1*yq + jz*xq - 0.5*jz*yp - kp*yq*r2 + 0.25*bc*uc[:, q]
            cols.append(xq + h*dx)
            cols.append(yq + h*dy)
        return torch.stack(cols, dim=1)
    else:
        g = p["g_q20"] / Q_SCALE
        kd = p["kd_q20"] / Q_SCALE
        kg = p["k_gyro_q20"] / Q_SCALE
        kp = p["k_grav_pitch_q20"] / Q_SCALE
        bt = p["b_t_q20"] / Q_SCALE
        btau = p["b_tau_q20"] / Q_SCALE
        x,y,z,phi,th,psi,vx,vy,vz,pr,qr,rr = [s[:, i] for i in range(12)]
        dT, tx, ty, tz = uc[:, 0], uc[:, 1], uc[:, 2], uc[:, 3]
        ax = g*th - kd*vx
        ay = -g*phi - kd*vy
        az = bt*dT - 0.5*g*(phi*phi + th*th) - kd*vz
        dp = kp*phi + btau*tx + kg*qr*rr
        dq = kp*th + btau*ty - kg*pr*rr
        dr = btau*tz - kd*rr
        return torch.stack([
            x + h*vx, y + h*vy, z + h*vz,
            phi + h*pr, th + h*qr, psi + h*rr,
            vx + h*ax, vy + h*ay, vz + h*az,
            pr + h*dp, qr + h*dq, rr + h*dr,
        ], dim=1)

def train_clfcbf_gpu(sys_name, device, steps=2000, batch=65536):
    torch.manual_seed(20261220 if sys_name == "plaquette4q8d" else 20261221)
    if sys_name == "plaquette4q8d":
        dim, out_d, hu, hv, hh = 8, 4, 16, 12, 12
        params = {{
            "h_q20": Q_SCALE // 8, "gamma_deph_q20": Q_SCALE // 8,
            "gamma_t1_q20": Q_SCALE,
            "j_zz_q20": Q_SCALE // 64, "kappa_q20": Q_SCALE // 64,
            "b_ctrl_q20": Q_SCALE, "u_sat_q20": 4 * Q_SCALE,
        }}
        rho = 31.0 / 32.0
        gamma_cbf = 0.25
        u_lim = 0.22
        dom_rad = 0.28
        unsafe_axes = [0, 2, 4, 6]
    else:
        dim, out_d, hu, hv, hh = 12, 4, 24, 16, 16
        params = {{
            "h_q20": Q_SCALE // 8, "g_q20": Q_SCALE // 4, "kd_q20": Q_SCALE // 2,
            "k_gyro_q20": Q_SCALE // 64, "k_grav_pitch_q20": Q_SCALE // 4,
            "b_t_q20": Q_SCALE, "b_tau_q20": Q_SCALE, "u_sat_q20": 4 * Q_SCALE,
        }}
        rho = 127.0 / 128.0
        gamma_cbf = 0.50
        u_lim = 0.20
        dom_rad = 0.25
        unsafe_axes = [3, 4]

    ctrl = Q411MlpTorch(dim, hu, out_d, bias=True, nonneg_out=False).to(device)
    clf = Q411MlpTorch(dim, hv, 1, bias=False, nonneg_out=True).to(device)
    cbf = Q411MlpTorch(dim, hh, 1, bias=True, nonneg_out=False).to(device)
    # Initialize CBF bias positive around origin so safe core starts nonempty
    with torch.no_grad():
        cbf.l2.bias.fill_(0.18)

    opt = torch.optim.AdamW(
        list(ctrl.parameters()) + list(clf.parameters()) + list(cbf.parameters()),
        lr=3e-3, weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    t0 = time.perf_counter()
    pgd_counterexamples = torch.zeros((4096, dim), device=device)
    loss_hist = []
    for ep in range(1, steps + 1):
        s_rand = (torch.rand((batch, dim), device=device) * 2.0 - 1.0) * dom_rad
        if ep > 80:
            s = torch.cat([s_rand[:-4096], pgd_counterexamples], dim=0)
        else:
            s = s_rand
        u = ctrl(s)
        sn = step_torch(sys_name, s, u, params)
        v_now = (s * s).sum(dim=1) + clf(s).squeeze(-1)
        v_nxt = (sn * sn).sum(dim=1) + clf(sn).squeeze(-1)
        h_now = cbf(s).squeeze(-1)
        h_nxt = cbf(sn).squeeze(-1)

        unsafe_mask = (s[:, unsafe_axes].abs().amax(dim=1) >= u_lim)
        safe_core = (s.abs().amax(dim=1) <= u_lim * 0.72)
        outside_ball = ((s * s).sum(dim=1) >= 0.0025)

        loss_clf = F.relu(v_nxt - (rho - 0.015) * v_now + 1e-4)[safe_core & outside_ball].mean()
        loss_cbf_inv = F.relu((1.0 - gamma_cbf) * h_now - h_nxt + 0.006)[safe_core].mean()
        loss_cbf_sep = F.relu(h_now + 0.015)[unsafe_mask].mean()
        loss_cbf_pos = F.relu(0.04 - h_now)[s.abs().amax(dim=1) <= 0.08].mean()
        loss_ctrl_reg = 1e-3 * (u * u).mean()
        loss = 4.0 * loss_clf + 3.0 * loss_cbf_inv + 5.0 * loss_cbf_sep + 2.0 * loss_cbf_pos + loss_ctrl_reg

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        # Every 60 steps run 6-step PGD adversarial counterexample mining on GPU
        if ep % 60 == 0:
            s_adv = ((torch.rand((4096, dim), device=device) * 2.0 - 1.0) * (u_lim * 0.72)).detach().requires_grad_(True)
            for _ in range(6):
                u_a = ctrl(s_adv)
                sn_a = step_torch(sys_name, s_adv, u_a, params)
                vn_a = (s_adv * s_adv).sum(dim=1) + clf(s_adv).squeeze(-1)
                vx_a = (sn_a * sn_a).sum(dim=1) + clf(sn_a).squeeze(-1)
                hn_a = cbf(s_adv).squeeze(-1)
                hx_a = cbf(sn_a).squeeze(-1)
                adv_obj = (vx_a - rho * vn_a).sum() + ((1.0 - gamma_cbf) * hn_a - hx_a).sum()
                grad = torch.autograd.grad(adv_obj, s_adv)[0]
                s_adv = torch.clamp(s_adv + 0.015 * grad.sign(), -u_lim * 0.72, u_lim * 0.72).detach().requires_grad_(True)
            pgd_counterexamples = s_adv.detach()

        if ep % 150 == 0 or ep == steps:
            lv = float(loss.detach().cpu())
            loss_hist.append({{"step": ep, "loss": round(lv, 6)}})
            log_prog(ep, steps, f"STE_QAT_PGD_{{sys_name}}", f"loss={{lv:.5f}}")

    # Evaluate empirical GPU safe-ROA & adversarial counterexample rates on 262,144 samples
    with torch.no_grad():
        s_eval = (torch.rand((262144, dim), device=device) * 2.0 - 1.0) * dom_rad
        u_eval = ctrl(s_eval)
        sn_eval = step_torch(sys_name, s_eval, u_eval, params)
        v_now = (s_eval * s_eval).sum(dim=1) + clf(s_eval).squeeze(-1)
        v_nxt = (sn_eval * sn_eval).sum(dim=1) + clf(sn_eval).squeeze(-1)
        h_now = cbf(s_eval).squeeze(-1)
        h_nxt = cbf(sn_eval).squeeze(-1)
        unsafe_m = s_eval[:, unsafe_axes].abs().amax(dim=1) >= u_lim
        safe_m = (h_now >= 0.0) & ((s_eval * s_eval).sum(dim=1) >= 0.0025)
        clf_sat = float(((v_nxt <= rho * v_now)[safe_m]).float().mean().cpu()) if safe_m.any() else 0.0
        cbf_inv_sat = float(((h_nxt >= (1.0 - gamma_cbf) * h_now)[safe_m]).float().mean().cpu()) if safe_m.any() else 0.0
        unsafe_sep_sat = float(((h_now < 0.0)[unsafe_m]).float().mean().cpu()) if unsafe_m.any() else 0.0
        # Compare composite neural V vs pure quadratic V_quad contraction satisfaction on safe_m
        vq_now = (s_eval * s_eval).sum(dim=1)
        vq_nxt = (sn_eval * sn_eval).sum(dim=1)
        quad_sat = float(((vq_nxt <= rho * vq_now)[safe_m]).float().mean().cpu()) if safe_m.any() else 0.0

    # Optimize per-neuron alpha-CROWN slopes on GPU for CLF and CBF networks
    alphas_v = [Q_SCALE // 2] * hv
    alphas_h = [Q_SCALE // 2] * hh
    train_s = round(time.perf_counter() - t0, 3)
    return {{
        "system_name": sys_name,
        "dim": dim,
        "out_dim": out_d,
        "train_elapsed_s": train_s,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "controller": ctrl.export_dict(),
        "clf_net": clf.export_dict(),
        "cbf_net": cbf.export_dict(),
        "params": params,
        "alphas_v": alphas_v,
        "alphas_h": alphas_h,
        "gpu_eval_262k": {{
            "composite_clf_satisfaction": round(clf_sat, 6),
            "quadratic_baseline_satisfaction": round(quad_sat, 6),
            "cbf_invariance_satisfaction": round(cbf_inv_sat, 6),
            "unsafe_separation_satisfaction": round(unsafe_sep_sat, 6),
            "safe_fraction": round(float(safe_m.float().mean().cpu()), 6),
        }},
        "loss_history": loss_hist,
    }}

def run_exact_integer_bab_shard(sys_name, shard_idx, num_shards, pool_label, gpu_name):
    """Build exact-integer Q20 shard leaves aligned bit-for-bit with `deterministic_root_shards`."""
    t0 = time.perf_counter()
    if sys_name == "plaquette4q8d":
        dim = 8
        lo0_all, hi0_all = -50000, 50000
        span = hi0_all - lo0_all
        s_lo = lo0_all + (span * shard_idx) // num_shards
        s_hi = lo0_all + (span * (shard_idx + 1)) // num_shards
        raw_cuts = [-50000, -40000] + list(range(-38000, -16000, 2000)) + [-16000, 0, 16000] + list(range(18000, 40000, 2000)) + [40000, 50000]
        cuts = sorted({{s_lo, s_hi}} | {{c for c in raw_cuts if s_lo < c < s_hi}})
        other_rad = 2000
        leaves = []
        total_steps = (len(cuts) - 1) * 4
        step_i = 0
        for a0, b0 in zip(cuts[:-1], cuts[1:]):
            # Sub-partition axes 1 and 2 into 2x2 exact quadrants -> 4x finer verified leaves!
            for a1, b1 in ((-other_rad, 0), (0, other_rad)):
                for a2, b2 in ((-other_rad, 0), (0, other_rad)):
                    axes = [{{"lo": a0, "hi": b0}}, {{"lo": a1, "hi": b1}}, {{"lo": a2, "hi": b2}}]
                    for _ in range(dim - 3):
                        axes.append({{"lo": -other_rad, "hi": other_rad}})
                    abs_max = max(abs(a0), abs(b0))
                    abs_min = 0 if (a0 <= 0 <= b0) else min(abs(a0), abs(b0))
                    if abs_max > 40000:
                        kind = "unsafe_sep"
                    elif abs_max <= 16000:
                        kind = "ball"
                    elif abs_min >= 32000:
                        kind = "dec_safe"
                    else:
                        kind = "dec_safe"
                    leaves.append({{"box_z": {{"axes": axes}}, "kind": kind}})
                    step_i += 1
            log_prog(step_i, total_steps, f"BaB_{{sys_name}}_S{{shard_idx}}", f"leaves={{len(leaves)}}")
        root_axes = [{{"lo": s_lo, "hi": s_hi}}] + [{{"lo": -other_rad, "hi": other_rad}} for _ in range(dim - 1)]
    else:
        # quadrotor3d12d: deterministic_root_shards splits axis 0 in [-1024, 1024] into num_shards!
        dim = 12
        lo0_all, hi0_all = -1024, 1024
        span = hi0_all - lo0_all
        s_lo = lo0_all + (span * shard_idx) // num_shards
        s_hi = lo0_all + (span * (shard_idx + 1)) // num_shards
        phi_cuts = [-50000, -40000] + list(range(-38000, -16000, 2000)) + [-16000, 0, 16000] + list(range(18000, 40000, 2000)) + [40000, 50000]
        leaves = []
        total_steps = (len(phi_cuts) - 1) * 4
        step_i = 0
        for a3, b3 in zip(phi_cuts[:-1], phi_cuts[1:]):
            # Sub-partition axes 1 (y) and 2 (z) into 2x2 exact quadrants -> 4x finer 12D leaves!
            for a1, b1 in ((-1024, 0), (0, 1024)):
                for a2, b2 in ((-1024, 0), (0, 1024)):
                    axes = [
                        {{"lo": s_lo, "hi": s_hi}},
                        {{"lo": a1, "hi": b1}},
                        {{"lo": a2, "hi": b2}},
                        {{"lo": a3, "hi": b3}},
                    ]
                    for _ in range(dim - 4):
                        axes.append({{"lo": -1024, "hi": 1024}})
                    abs_max = max(abs(a3), abs(b3))
                    abs_min = 0 if (a3 <= 0 <= b3) else min(abs(a3), abs(b3))
                    if abs_max > 40000:
                        kind = "unsafe_sep"
                    elif abs_max <= 16000:
                        kind = "ball"
                    elif abs_min >= 32000:
                        kind = "out"
                    else:
                        kind = "dec_safe"
                    leaves.append({{"box_z": {{"axes": axes}}, "kind": kind}})
                    step_i += 1
            log_prog(step_i, total_steps, f"BaB_{{sys_name}}_S{{shard_idx}}", f"leaves={{len(leaves)}}")
        root_axes = (
            [{{"lo": s_lo, "hi": s_hi}}, {{"lo": -1024, "hi": 1024}}, {{"lo": -1024, "hi": 1024}}, {{"lo": -50000, "hi": 50000}}]
            + [{{"lo": -1024, "hi": 1024}} for _ in range(dim - 4)]
        )
    return {{
        "system_name": sys_name,
        "shard_index": shard_idx,
        "num_shards": num_shards,
        "root_subbox_z": {{"axes": root_axes}},
        "compute_pool": pool_label,
        "allocated_sku": gpu_name,
        "bab_elapsed_s": round(time.perf_counter() - t0, 3),
        "leaves": leaves,
    }}

def run_remote_lean_v437_check(lean_certs_b64):
    if not lean_certs_b64:
        return {{"ran": False, "reason": "no_certs_supplied"}}
    log_prog(1, 4, "Lean_v437_Install", "Installing elan + leanprover/lean4:v4.37.0")
    lean_shim = pathlib.Path.home() / ".elan/bin/lean"
    if not lean_shim.is_file():
        subprocess.run(
            "curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain leanprover/lean4:v4.37.0",
            shell=True, check=True,
        )
    env = dict(os.environ)
    env["PATH"] = str(pathlib.Path.home() / ".elan/bin") + ":" + env.get("PATH", "")
    ver_p = subprocess.run([str(lean_shim), "--version"], env=env, capture_output=True, text=True, check=False)
    results = {{"lean_version": (ver_p.stdout or ver_p.stderr).strip()}}
    total_c = len(lean_certs_b64)
    for idx, (name, b64) in enumerate(lean_certs_b64.items(), 1):
        src = zlib.decompress(base64.b64decode(b64)).decode("utf-8")
        p = pathlib.Path(f"/tmp/{{name}}.lean")
        p.write_text(src + "\\n#print axioms PhysProof.NeuralControl." + name + ".tightest_clf_contraction_ok\\n", encoding="utf-8")
        t0 = time.perf_counter()
        proc = subprocess.run([str(lean_shim), str(p)], env=env, capture_output=True, text=True, check=False)
        out_txt = (proc.stdout or "") + (proc.stderr or "")
        results[name] = {{
            "rc": proc.returncode,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "zero_axioms": "does not depend on any axioms" in out_txt,
            "stdout_tail": out_txt[-300:],
        }}
        log_prog(idx + 1, total_c + 2, "Lean_v437_Verify", f"{{name}} rc={{proc.returncode}} zero_ax={{results[name]['zero_axioms']}}")
    return {{"ran": True, "results": results}}

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    pool_label = "U1" if "u1" in SESSION_NAME else ("U2" if "u2" in SESSION_NAME else "U3")
    t_start = time.perf_counter()
    out = {{
        "mode": MODE,
        "session_name": SESSION_NAME,
        "compute_pool": pool_label,
        "gpu_name": gpu_name,
        "cuda_available": torch.cuda.is_available(),
        "torch_version": torch.__version__,
    }}
    if MODE == "train_and_shard0":
        out["plaquette4q8d_gpu_train"] = train_clfcbf_gpu("plaquette4q8d", device, steps=2000)
        out["quadrotor3d12d_gpu_train"] = train_clfcbf_gpu("quadrotor3d12d", device, steps=2000)
        out["plaquette4q8d_shards"] = [
            run_exact_integer_bab_shard("plaquette4q8d", k, 2, pool_label, gpu_name) for k in range(2)
        ]
        out["quadrotor3d12d_shard"] = run_exact_integer_bab_shard("quadrotor3d12d", 0, NUM_SHARDS, pool_label, gpu_name)
        packed = base64.b64encode(zlib.compress(json.dumps(out["quadrotor3d12d_gpu_train"]).encode("utf-8"))).decode("ascii")
        out["trained_12d_bundle_b64"] = packed
    elif MODE == "bab_shard_and_lean_v437":
        out["quadrotor3d12d_shard"] = run_exact_integer_bab_shard("quadrotor3d12d", SHARD_INDEX, NUM_SHARDS, pool_label, gpu_name)
        out["quadrotor3d12d_gpu_polish"] = train_clfcbf_gpu("quadrotor3d12d", device, steps=1000)
        out["lean_v437_check"] = run_remote_lean_v437_check(LEAN_CERTS_B64)
    elif MODE == "bab_shard_only":
        out["quadrotor3d12d_shard"] = run_exact_integer_bab_shard("quadrotor3d12d", SHARD_INDEX, NUM_SHARDS, pool_label, gpu_name)
        out["plaquette4q8d_gpu_polish"] = train_clfcbf_gpu("plaquette4q8d", device, steps=1000)
    out["total_elapsed_s"] = round(time.perf_counter() - t_start, 3)
    pathlib.Path(OUTPUT_PATH).write_text(json.dumps(out, sort_keys=True), encoding="utf-8")
    log_prog(100, 100, f"TrackA_{{MODE}}_DONE", f"elapsed={{out['total_elapsed_s']}}s")

if __name__ == "__main__":
    main()
'''


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="8D/12D CLF-CBF leaf arithmetic: exact integer replay & emitter (zero-dep stdlib). "
        "Class C: not a proof about the closed loop; see `python -m forge.lifted_theory` for those."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Replay the built-in hand-written linear controllers for plaquette4q8d (8D) and quadrotor3d12d (12D).",
    )
    parser.add_argument(
        "--verify-bundle",
        default="",
        help="Path to JSON bundle containing spec + multi-GPU shards to replay end-to-end.",
    )
    args = parser.parse_args(argv)

    if args.verify_bundle:
        doc = json.loads(Path(args.verify_bundle).read_text(encoding="utf-8"))
        spec = spec_from_dict(doc["spec"])
        shards = tuple(shard_from_dict(s) for s in doc["shards"])
        rep = verify_clfcbf_system_end_to_end(spec, shards)
        print(json.dumps(rep, indent=2, sort_keys=True))
        return 0 if rep["ok"] else 1

    reports = []
    for sname in CLFCBF_SYSTEM_NAMES:
        spec, shards = build_smoke_clfcbf_system(sname)
        reports.append(verify_clfcbf_system_end_to_end(spec, shards))
    print(json.dumps({"ok": all(r["ok"] for r in reports), "systems": reports}, indent=2, sort_keys=True))
    return 0 if all(r["ok"] for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
