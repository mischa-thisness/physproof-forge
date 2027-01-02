#!/usr/bin/env python3
"""PhysProof Round 9 SWING — CartPole 4D Stage-2 Differentiable DeepZ Tube-Width Maximization.

Zero-dependency Python >= 3.10 standard-library core with lazy PyTorch GPU acceleration
for multi-seed (``101, 202, 303``) certified zonotope radius maximization across both:
  - Model B (``trig5_time``, ``6->48->48->1``, ``2,737`` Q4.11 weights, primary S4a target)
  - Model A (``trig5``, ``5->48->48->1``, ``2,689`` Q4.11 weights, stretch S4b target)

Training pipeline per ``(model_mode, seed)``:
  1. Phase 1 (Warmup):
       - For ``trig5_time``: structured linear-passthrough + stratified time-hinge
         random init trained via plateau-cosine exact correlated-zonotope DeepZ matching
         (``u_c, u_g, u_err``) and Jacobian matching against a smooth TV-LQR teacher
         (progressively ramping correlated tubes ``r: 0.012 -> 0.035`` + Q4.11 STE).
       - For autonomous ``trig5``: 3-subphase warmup (TV-LQR manifold BC -> differentiable
         RK4 non-looping trajectory discovery -> self-TV-LQR DeepZ tube polishing along
         the autonomous network's own trajectory + Q4.11 STE).
  2. Phase 2 (Differentiable Multi-Step DeepZ Zonotope Tube-Width Maximization):
     Directly backpropagates through closed-loop multi-step DeepZ zonotope propagation
     over the true nonlinear CartPole ODE (vectorized RK2-midpoint + 4th-order Taylor
     transition operators ``T4/D4`` + calibrated nonlinear curvature remainder + continuous
     disturbance ``delta = 0.005`` + exact clamp-width cap + ``max_gens = 72`` Girard
     order reduction + leaky BPTT gradient damping ``bptt_decay = 0.90``) with:
       - Q4.11 Straight-Through Estimator (STE) & soft Q4.11 weight-range guard,
       - Smooth Adam moment continuation & low cosine LR (zero transition shock),
       - Progressive 4-stage radius curriculum + correlated-zonotope DeepZ anchor,
       - Strictly deterministic final-step Q4.11 export (zero intermediate cherry-picking).
  3. Dual Verification Gate on EVERY final Q4.11 checkpoint:
       - Verifier A: ``cartpole_stage1.find_max_start_radius`` & ``propagate_tube``,
       - Verifier B: standalone pure-stdlib outward-rounded ``exact_check_cart_b``
         (``bisect_r_max_b``, ``propagate_tube_b``, and ``>= 1,000`` adversarial
         corner + random trajectories under ``+-delta`` disturbance).

Supports atomic fsync checkpointing + ``--resume`` and emits compliant Round 9
``[WATCH|swing|tick|state|end]`` telemetry (zero paths, keys, or verdict words).

All outputs are off-kernel numerical computations (``KERNEL_AUTHORITY == 0``), not Lean proofs.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from control.r9_swing import cartpole_stage1 as cs1
from control.r9_swing import exact_check_cart_b as cb

KERNEL_AUTHORITY: int = 0
DEFAULT_SEEDS: Tuple[int, ...] = (101, 202, 303)
DEFAULT_CURRICULUM: Tuple[float, ...] = (0.005, 0.015, 0.025, 0.035)
DEFAULT_WARMUP_STEPS: int = 3500
DEFAULT_STAGE_STEPS: Tuple[int, ...] = (200, 200, 200, 200)
DEFAULT_MODELS: Tuple[str, ...] = ("trig5_time", "trig5")


def _stage_index_for_tube_step(t_idx: int, stage_steps: Sequence[int]) -> int:
    """Deterministic curriculum stage index from fixed per-stage step counts."""
    acc = 0
    for idx, cnt in enumerate(stage_steps):
        acc += cnt
        if t_idx < acc:
            return idx
    return max(0, len(stage_steps) - 1)


# ---------------------------------------------------------------------------
# 1. Progressive Radius Curriculum State Machine
# ---------------------------------------------------------------------------
@dataclass
class RadiusCurriculum:
    """Progressive radius curriculum ``r: 0.005 -> 0.015 -> 0.025 -> 0.035``."""
    stages: Tuple[float, ...] = DEFAULT_CURRICULUM
    stage_idx: int = 0
    streak_pass: int = 0
    patience_advance: int = 3
    best_r_cert: float = 0.0

    @property
    def current_radius(self) -> float:
        return self.stages[min(self.stage_idx, len(self.stages) - 1)]

    @property
    def next_radius(self) -> float:
        nxt = min(self.stage_idx + 1, len(self.stages) - 1)
        return self.stages[nxt]

    def update_surrogate(self, min_v_norm: float, hit_wall: bool) -> bool:
        """Record a differentiable surrogate pass/fail; advance only on conservative margin."""
        if (not hit_wall) and math.isfinite(min_v_norm) and (min_v_norm <= 0.85):
            self.streak_pass += 1
        else:
            self.streak_pass = 0
        if self.streak_pass >= self.patience_advance and self.stage_idx + 1 < len(self.stages):
            self.stage_idx += 1
            self.streak_pass = 0
            return True
        return False

    def update_exact_probe(self, r_cert: float) -> bool:
        """Advance curriculum immediately whenever exact tube check certifies >= current stage."""
        advanced = False
        if r_cert > self.best_r_cert:
            self.best_r_cert = r_cert
        while self.stage_idx + 1 < len(self.stages) and r_cert >= self.stages[self.stage_idx]:
            self.stage_idx += 1
            self.streak_pass = 0
            advanced = True
        return advanced

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stages": list(self.stages),
            "stage_idx": self.stage_idx,
            "streak_pass": self.streak_pass,
            "patience_advance": self.patience_advance,
            "best_r_cert": self.best_r_cert,
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "RadiusCurriculum":
        return RadiusCurriculum(
            stages=tuple(float(v) for v in d.get("stages", DEFAULT_CURRICULUM)),
            stage_idx=int(d.get("stage_idx", 0)),
            streak_pass=int(d.get("streak_pass", 0)),
            patience_advance=int(d.get("patience_advance", 3)),
            best_r_cert=float(d.get("best_r_cert", 0.0)),
        )


# ---------------------------------------------------------------------------
# 2. Differentiable Multi-Step DeepZ Zonotope Propagation in PyTorch
# ---------------------------------------------------------------------------
def _q411_ste_torch(torch_mod: Any, t: Any) -> Any:
    q = torch_mod.clamp(torch_mod.round(t * float(cs1.Q11_SCALE)), -32768.0, 32767.0) / float(cs1.Q11_SCALE)
    return t + (q - t).detach()


def _cartpole_rhs_only_torch(
    torch_mod: Any,
    s: Any,
    u_eff: Any,
    phys: cs1.CartPolePhysics,
) -> Any:
    """Differentiable CartPole ODE rhs ``f(4,)`` for a single state vector ``s(4,)``."""
    xd = s[1]
    th = s[2]
    thd = s[3]
    tot = phys.total_mass
    ml = phys.m * phys.l
    mu = phys.m / tot
    st = torch_mod.sin(th)
    ct = torch_mod.cos(th)
    denom = phys.l * (4.0 / 3.0 - mu * ct * ct)
    temp = (phys.G_u * u_eff + ml * thd * thd * st - phys.b_x * xd) / tot
    a_th = (phys.g * st - ct * temp - (phys.b_th / tot) * thd) / denom
    a_x = temp - (ml / tot) * ct * a_th
    return torch_mod.stack([xd, a_x, thd, a_th])


def _cartpole_rhs_and_jac_batch_torch(
    torch_mod: Any,
    s: Any,
    u_eff: Any,
    phys: cs1.CartPolePhysics,
) -> Tuple[Any, Any, Any]:
    """Vectorized differentiable CartPole ODE rhs ``(B,4)`` and Jacobians ``J_s(B,4,4), B_u(B,4)``."""
    xd = s[:, 1]
    th = s[:, 2]
    thd = s[:, 3]
    tot = phys.total_mass
    ml = phys.m * phys.l
    ml_tot = ml / tot
    mu = phys.m / tot

    st = torch_mod.sin(th)
    ct = torch_mod.cos(th)
    denom = phys.l * (4.0 / 3.0 - mu * ct * ct)
    inv_den = 1.0 / denom
    d_denom_dth = 2.0 * ml_tot * st * ct

    thd2 = thd * thd
    temp = (phys.G_u * u_eff + ml * thd2 * st - phys.b_x * xd) / tot
    dtemp_dxd = -phys.b_x / tot
    dtemp_dth = ml_tot * thd2 * ct
    dtemp_dthd = 2.0 * ml_tot * thd * st
    dtemp_du = phys.G_u / tot

    n_th = phys.g * st - ct * temp - (phys.b_th / tot) * thd
    a_th = n_th * inv_den
    a_x = temp - ml_tot * ct * a_th

    dn_dxd = -ct * dtemp_dxd
    dn_dth = phys.g * ct + st * temp - ct * dtemp_dth
    dn_dthd = -ct * dtemp_dthd - phys.b_th / tot
    dn_du = -ct * dtemp_du

    dath_dxd = dn_dxd * inv_den
    dath_dth = (dn_dth - a_th * d_denom_dth) * inv_den
    dath_dthd = dn_dthd * inv_den
    dath_du = dn_du * inv_den

    dax_dxd = dtemp_dxd - ml_tot * ct * dath_dxd
    dax_dth = dtemp_dth - ml_tot * (-st * a_th + ct * dath_dth)
    dax_dthd = dtemp_dthd - ml_tot * ct * dath_dthd
    dax_du = dtemp_du - ml_tot * ct * dath_du

    z0 = torch_mod.zeros_like(xd)
    z1 = torch_mod.ones_like(xd)
    f_vec = torch_mod.stack([xd, a_x, thd, a_th], dim=-1)
    J_s = torch_mod.stack([
        torch_mod.stack([z0, z1, z0, z0], dim=-1),
        torch_mod.stack([z0, dax_dxd, dax_dth, dax_dthd], dim=-1),
        torch_mod.stack([z0, z0, z0, z1], dim=-1),
        torch_mod.stack([z0, dath_dxd, dath_dth, dath_dthd], dim=-1),
    ], dim=-2)
    B_u = torch_mod.stack([z0, dax_du, z0, dath_du], dim=-1)
    return f_vec, J_s, B_u


def _cartpole_rhs_and_jac_torch(
    torch_mod: Any,
    s: Any,
    u_eff: Any,
    phys: cs1.CartPolePhysics,
) -> Tuple[Any, Any, Any]:
    """Differentiable CartPole ODE rhs ``f(4,)`` and analytical Jacobians ``J_s(4,4), B_u(4,)``."""
    f_b, J_b, B_b = _cartpole_rhs_and_jac_batch_torch(
        torch_mod, s.unsqueeze(0), u_eff.reshape(1), phys
    )
    return f_b[0], J_b[0], B_b[0]


def _diff_deepz_mlp_step_torch(
    torch_mod: Any,
    W_params: Sequence[Any],
    b_params: Sequence[Any],
    c: Any,
    G: Any,
    t_norm: Any,
    input_mode: str,
    u_max: float,
    use_ste: bool = True,
    *,
    u_max_t: Any = None,
    neg_u_max_t: Any = None,
    zero_t: Any = None,
) -> Tuple[Any, Any, Any, Any, Any]:
    """Differentiable single-zonotope DeepZ pass through ``in_dim -> H1 -> H2 -> 1`` MLP.

    Returns ``(u_c, u_g (M,), u_err, stab_loss, slope_loss)`` where ``u_g`` stays aligned
    with the ``M`` generator columns of ``G`` (shape ``(4, M)``) and the affine clamp
    strictly enforces ``u_err <= u_max`` matching ``cartpole_stage1.aff_clamp`` and Checker B.
    """
    M = G.shape[1]
    th_c = c[2]
    sin_c = torch_mod.sin(th_c)
    cos_c = torch_mod.cos(th_c)
    r_th = G[2].abs().sum()
    rem_trig = 0.5 * r_th * r_th

    if zero_t is None:
        zero_t = c.new_tensor(0.0)
    if u_max_t is None:
        u_max_t = c.new_tensor(float(u_max))
    if neg_u_max_t is None:
        neg_u_max_t = -u_max_t

    if input_mode == "trig5_time":
        t_val = t_norm if hasattr(t_norm, "device") else c.new_tensor(float(t_norm))
        h_c = torch_mod.stack([c[0], c[1], sin_c, cos_c, c[3], t_val])
        h_G = G.new_zeros((6, M + 2))
    else:
        h_c = torch_mod.stack([c[0], c[1], sin_c, cos_c, c[3]])
        h_G = G.new_zeros((5, M + 2))
    h_G[0, :M] = G[0]
    h_G[1, :M] = G[1]
    h_G[2, :M] = cos_c * G[2]
    h_G[2, M] = rem_trig
    h_G[3, :M] = -sin_c * G[2]
    h_G[3, M + 1] = rem_trig
    h_G[4, :M] = G[3]

    stab_loss = zero_t
    n_layers = len(W_params)
    last_e_tri = None

    for li in range(n_layers):
        Wl = _q411_ste_torch(torch_mod, W_params[li]) if use_ste else W_params[li]
        bl = _q411_ste_torch(torch_mod, b_params[li]) if use_ste else b_params[li]
        if li < n_layers - 1:
            pre_c = Wl @ h_c + bl
            pre_G = Wl @ h_G
            rad = pre_G.abs().sum(dim=1)
            lo = pre_c - rad
            hi = pre_c + rad

            neg_lo = torch_mod.relu(-lo)
            pos_hi = torch_mod.relu(hi)
            span = hi - lo + 1e-6
            e_tri = 0.5 * (neg_lo * pos_hi) / span
            lam = torch_mod.where(
                lo >= 0.0,
                torch_mod.ones_like(lo),
                torch_mod.where(hi <= 0.0, torch_mod.zeros_like(lo), pos_hi / span),
            )

            stab_loss = stab_loss + (e_tri.pow(2).mean() + 0.25 * e_tri.mean())

            h_c = torch_mod.where(
                lo >= 0.0,
                pre_c,
                torch_mod.where(hi <= 0.0, torch_mod.zeros_like(pre_c), lam * pre_c + e_tri),
            )
            h_G = pre_G * lam.unsqueeze(1)
            if li < n_layers - 2:
                h_G = torch_mod.cat([h_G, torch_mod.diag(e_tri)], dim=1)
            else:
                last_e_tri = e_tri
        else:
            w_out = Wl[0]
            b_out = bl[0]
            u_c_raw = (w_out * h_c).sum() + b_out
            u_G_all = w_out @ h_G
            u_g_raw = u_G_all[:M]
            u_err_raw = u_G_all[M:].abs().sum()
            if last_e_tri is not None:
                u_err_raw = u_err_raw + (w_out.abs() * last_e_tri).sum()

            # Sanity slope ceiling only above TV-LQR's physical gain regime (||K||_1 up to ~113)
            state_r = G.abs().sum(dim=1).max().clamp(min=1e-4)
            u_g_l1 = u_g_raw.abs().sum()
            eff_gain = u_g_l1 / state_r
            slope_loss = torch_mod.relu(eff_gain - 160.0).pow(2)

            # Differentiable affine clamp relaxation to [-u_max, u_max] with exact width cap
            u_rad_raw = u_g_l1 + u_err_raw
            u_lo = u_c_raw - u_rad_raw
            u_hi = u_c_raw + u_rad_raw
            y_lo = torch_mod.clamp(u_lo, -u_max, u_max)
            y_hi = torch_mod.clamp(u_hi, -u_max, u_max)
            span_u = (u_hi - u_lo).clamp(min=1e-6)

            unsat = (u_lo >= -u_max) & (u_hi <= u_max)
            sat_lo = u_hi <= -u_max
            sat_hi = u_lo >= u_max

            lam_cl = torch_mod.clamp((y_hi - y_lo) / span_u, 0.0, 1.0)
            r_lo_c = y_lo - lam_cl * u_lo
            r_hi_c = y_hi - lam_cl * u_hi
            r_m_neg = torch_mod.where((u_lo < -u_max) & (-u_max < u_hi), -u_max + lam_cl * u_max, r_lo_c)
            r_m_pos = torch_mod.where((u_lo < u_max) & (u_max < u_hi), u_max - lam_cl * u_max, r_hi_c)
            r_stack = torch_mod.stack([r_lo_c, r_hi_c, r_m_neg, r_m_pos])
            d_min = r_stack.min()
            d_max = r_stack.max()
            off_cl = 0.5 * (d_min + d_max)
            e_cl = 0.5 * (d_max - d_min)

            u_c_ch = lam_cl * u_c_raw + off_cl
            u_g_ch = lam_cl * u_g_raw
            u_err_ch = lam_cl * u_err_raw + e_cl

            # Exact width fallback matching cartpole_stage1.aff_clamp & Checker B affine_clamp_b
            ch_rad = u_g_ch.abs().sum() + u_err_ch
            too_wide = ((u_c_ch - ch_rad < -u_max) | (u_c_ch + ch_rad > u_max)) & (ch_rad >= u_max)
            u_c_ch = torch_mod.where(too_wide, 0.5 * (y_lo + y_hi), u_c_ch)
            u_g_ch = torch_mod.where(too_wide, torch_mod.zeros_like(u_g_ch), u_g_ch)
            u_err_ch = torch_mod.where(too_wide, 0.5 * (y_hi - y_lo), u_err_ch)

            u_c = torch_mod.where(
                unsat, u_c_raw,
                torch_mod.where(sat_lo, neg_u_max_t, torch_mod.where(sat_hi, u_max_t, u_c_ch)),
            )
            u_g = torch_mod.where(
                unsat, u_g_raw,
                torch_mod.where(sat_lo | sat_hi, torch_mod.zeros_like(u_g_raw), u_g_ch),
            )
            u_err = torch_mod.where(
                unsat, u_err_raw,
                torch_mod.where(sat_lo | sat_hi, zero_t, u_err_ch),
            )
            return u_c, u_g, u_err, stab_loss, slope_loss

    raise RuntimeError("MLP must have at least one layer")


def _girard_reduce_torch(torch_mod: Any, G: Any, max_gens: int = 72) -> Any:
    """Differentiable Girard zonotope order reduction keeping top ``max_gens - 4`` columns + 4D box."""
    M = G.shape[1]
    if M <= max_gens:
        return G
    keep_k = max(4, max_gens - 4)
    with torch_mod.no_grad():
        scores = G.abs().amax(dim=0)
        order = torch_mod.argsort(scores, descending=True)
        keep_idx = order[:keep_k]
        drop_idx = order[keep_k:]
    G_keep = G[:, keep_idx]
    rem_vec = G[:, drop_idx].abs().sum(dim=1)
    return torch_mod.cat([G_keep, torch_mod.diag(rem_vec)], dim=1)


def _diff_deepz_tube_rollout_torch(
    torch_mod: Any,
    W_params: Sequence[Any],
    b_params: Sequence[Any],
    phys: cs1.CartPolePhysics,
    P_norm: Any,
    r_init: float,
    horizon: int,
    input_mode: str,
    *,
    use_ste: bool = True,
    n_sub: int = 1,
    max_gens: int = 72,
    tail_window: int = 28,
    rem_nl_scale: float = 0.78,
    bptt_decay: float = 0.90,
) -> Dict[str, Any]:
    """Fast, calibrated differentiable multi-step DeepZ zonotope rollout from ``(0, 0, pi, 0) +- r_init``.

    Uses:
      - Single pre-quantization of Q4.11 STE weights per rollout,
      - Vectorized 5-point batched nonlinear curvature probe capturing ``(xd, th, thd)``
        plus inter-sample motion ``0.5 * tau * |f0|``,
      - 4th-order Taylor matrix exponential ``T4/D4`` (accurate at ``n_sub = 1``),
      - Exact clamp width cap (``u_err <= u_max``) and ``max_gens = 72`` Girard reduction,
      - Zero CPU-GPU ``.item()`` syncs inside the horizon loop,
      - Leaky BPTT gradient damping ``bptt_decay`` preventing 96-step gradient explosion
        while keeping the forward zonotope rollout 100% exact,
      - Smooth, bounded-gradient Lyapunov objective (zero early-blowup reward inversion).
    """
    dev = W_params[0].device
    dtype = W_params[0].dtype
    W_q = [_q411_ste_torch(torch_mod, w) if use_ste else w for w in W_params]
    b_q = [_q411_ste_torch(torch_mod, b) if use_ste else b for b in b_params]

    c = torch_mod.tensor([0.0, 0.0, math.pi, 0.0], device=dev, dtype=dtype)
    G = torch_mod.eye(4, device=dev, dtype=dtype) * float(r_init)
    I4 = torch_mod.eye(4, device=dev, dtype=dtype)
    n_sub_eff = max(1, int(n_sub))
    tau = phys.dt / float(n_sub_eff)
    probe_dirs = torch_mod.tensor([
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 1.0, 1.0],
        [0.0, -1.0, -1.0, -1.0],
        [0.0, 1.0, 1.0, -1.0],
        [0.0, -1.0, -1.0, 1.0],
    ], device=dev, dtype=dtype)

    zero_t = c.new_tensor(0.0)
    u_max_t = c.new_tensor(float(phys.u_max))
    neg_u_max_t = -u_max_t
    t_norms_t = torch_mod.clamp(
        torch_mod.arange(horizon, device=dev, dtype=dtype) / float(max(1, horizon)),
        max=1.0,
    )

    loss_wall = zero_t
    loss_stab = zero_t
    loss_slope = zero_t
    loss_u_err = zero_t
    u_err_max = zero_t
    peak_x_t = c.new_tensor(float(r_init))
    cap_penalty = zero_t
    v_window: List[Any] = []
    tail_start = max(0, horizon - tail_window)
    v_stride = 2 if (horizon - tail_start) > 10 else 1

    for k in range(horizon):
        u_c, u_g, u_err, step_stab, step_slope = _diff_deepz_mlp_step_torch(
            torch_mod, W_q, b_q, c, G, t_norms_t[k], input_mode, phys.u_max,
            use_ste=False, u_max_t=u_max_t, neg_u_max_t=neg_u_max_t, zero_t=zero_t,
        )
        loss_stab = loss_stab + step_stab
        loss_slope = loss_slope + step_slope
        loss_u_err = (
            loss_u_err
            + u_err.pow(2)
            + 0.30 * u_err
            + 30.0 * torch_mod.log1p(torch_mod.relu(u_err - 0.0008).pow(2))
        )
        u_err_max = torch_mod.maximum(u_err_max, u_err)

        u_g_cur = u_g
        for _ in range(n_sub_eff):
            M_cur = G.shape[1]
            if u_g_cur.shape[0] < M_cur:
                u_g_cur = torch_mod.cat([u_g_cur, G.new_zeros((M_cur - u_g_cur.shape[0],))])

            f0 = _cartpole_rhs_only_torch(torch_mod, c, u_c, phys)
            c_mid = c + (0.5 * tau) * f0

            r_box = G.abs().sum(dim=1)
            r_probe = torch_mod.clamp(r_box + 0.5 * tau * f0.abs(), max=1.5)
            probes = c_mid.unsqueeze(0) + probe_dirs * r_probe.unsqueeze(0)
            f_all, J_all, B_all = _cartpole_rhs_and_jac_batch_torch(
                torch_mod, probes, u_c.expand(5), phys
            )
            f_mid = f_all[0]
            J_c = J_all[0]
            B_c = B_all[0]
            c_next = c + tau * f_mid

            # 4th-order Taylor matrix exponential T4 = exp(tau*J_c), D4 = Psi(tau*J_c) @ B_c
            A = tau * J_c
            A2 = A @ A
            A3 = A2 @ A
            A4 = A2 @ A2
            T4 = I4 + A + 0.5 * A2 + (1.0 / 6.0) * A3 + (1.0 / 24.0) * A4
            Psi = tau * (I4 + 0.5 * A + (1.0 / 6.0) * A2 + (1.0 / 24.0) * A3)
            D4 = Psi @ B_c

            G_prop = T4 @ G + D4.unsqueeze(1) * u_g_cur.unsqueeze(0)

            dJ_max = (J_all[1:] - J_c.unsqueeze(0)).abs().amax(dim=0)
            dB_max = (B_all[1:] - B_c.unsqueeze(0)).abs().amax(dim=0)
            u_rad_tot = u_g_cur.abs().sum() + u_err + phys.delta
            rem_nl = (
                rem_nl_scale * tau * (dJ_max @ r_box + dB_max * u_rad_tot)
                + (0.25 * tau * tau * phys.delta) * (J_c @ B_c).abs()
            )
            G = torch_mod.cat([
                G_prop,
                (D4 * u_err).unsqueeze(1),
                (D4 * phys.delta).unsqueeze(1),
                torch_mod.diag(rem_nl),
            ], dim=1)
            c = c_next

        # Smooth radius cap prevents NaN/overflow without early-exit reward inversion or .item() syncs
        rad_vec = G.abs().sum(dim=1)
        rad_max = rad_vec.max()
        cap_penalty = cap_penalty + torch_mod.relu(rad_max - 5.0)
        scale_cap = torch_mod.clamp(6.0 / (rad_max + 1e-6), max=1.0)
        G = G * scale_cap
        G = _girard_reduce_torch(torch_mod, G, max_gens=max_gens)

        x_ub = c[0].abs() + G[0].abs().sum()
        peak_x_t = torch_mod.maximum(peak_x_t, x_ub)
        loss_wall = loss_wall + torch_mod.log1p(torch_mod.relu(x_ub - 0.88 * phys.x_max).pow(2))

        if k >= tail_start and (((k - tail_start) % v_stride == 0) or (k == horizon - 1)):
            th_w = torch_mod.atan2(torch_mod.sin(c[2]), torch_mod.cos(c[2]))
            cw = torch_mod.stack([c[0], c[1], th_w, c[3]])
            Pc = P_norm @ cw
            PG = P_norm @ G
            v_ub = (cw * Pc).sum() + 2.0 * (G.T @ Pc).abs().sum() + (G.T @ PG).abs().sum()
            v_window.append(v_ub)

        # Leaky BPTT gradient damping: exact forward rollout, bounded backward gradients
        if bptt_decay < 1.0:
            c = bptt_decay * c + (1.0 - bptt_decay) * c.detach()
            G = bptt_decay * G + (1.0 - bptt_decay) * G.detach()

    v_stack = torch_mod.stack(v_window)
    log_v = torch_mod.log1p(torch_mod.clamp(v_stack, min=0.0))
    beta = 6.0
    soft_min_log = -torch_mod.logsumexp(-beta * log_v, dim=0) / beta
    min_v_t = v_stack.min()
    # Bounded-gradient smooth Lyapunov objective pushing min_v_ub strictly below 0.72 * 107,374
    loss_v = (
        0.6 * soft_min_log
        + 0.4 * torch_mod.log1p(torch_mod.clamp(min_v_t, min=0.0))
        + 2.5 * torch_mod.relu(min_v_t - 0.72).pow(2) / (1.0 + torch_mod.clamp(min_v_t, min=0.0))
    )

    inv_h = 1.0 / float(max(1, horizon))
    total_loss = (
        loss_v
        + 6.0 * (loss_wall * inv_h)
        + 14.0 * (loss_u_err * inv_h)
        + 3.0 * u_err_max
        + 0.15 * (loss_stab * inv_h)
        + 0.05 * (loss_slope * inv_h)
        + 0.5 * (cap_penalty * inv_h)
    )

    # Single end-of-rollout sync for lightweight diagnostics
    min_v_norm = float(min_v_t.detach().item())
    peak_x_val = float(peak_x_t.detach().item())
    blew_up = (not math.isfinite(min_v_norm)) or (float(cap_penalty.detach().item()) > 1e-3)
    return {
        "loss": total_loss,
        "min_v_norm": min_v_norm,
        "peak_abs_x": peak_x_val,
        "hit_wall": peak_x_val > phys.x_max,
        "blew_up": blew_up,
        "steps_survived": horizon,
    }


def _compute_smooth_tvlqr_teacher(
    tvlqr: cs1.TVLQRController,
    phys: cs1.CartPolePhysics,
    *,
    q_diag: Tuple[float, float, float, float] = (6.0, 2.0, 24.0, 4.0),
    r_base: float = 0.2,
    r_horiz: float = 2.0,
    qf_scale: float = 60.0,
) -> cs1.TVLQRController:
    """Compute horizon-regularized TV-LQR feedback gains along ``tvlqr.s_nom, u_nom`` using
    ``R(k) = r_base + r_horiz * sin(th_k)^4`` to tame the horizontal ``cos(th) = 0`` gain spike
    while preserving (or slightly improving) full ``r_max ~ 0.0366`` zonotope contraction.
    """
    H = len(tvlqr.u_nom)
    P_f = [
        [qf_scale * (cs1.LEAN_CONTRACT.p_mat[i][j] / float(cs1.LEAN_CONTRACT.cartpole_c)) for j in range(4)]
        for i in range(4)
    ]
    P = [row[:] for row in P_f]
    gains: List[Tuple[float, float, float, float]] = [(0.0, 0.0, 0.0, 0.0)] * H
    Q = [[q_diag[i] if i == j else 0.0 for j in range(4)] for i in range(4)]
    for k in range(H - 1, -1, -1):
        A, B = cs1._discrete_linearize_rk4(tvlqr.s_nom[k], tvlqr.u_nom[k], phys)
        sin_th = math.sin(tvlqr.s_nom[k][2])
        rk = r_base + r_horiz * (sin_th ** 4)
        PB = [sum(P[i][j] * B[j] for j in range(4)) for i in range(4)]
        BtPB = sum(B[i] * PB[i] for i in range(4))
        denom = rk + BtPB
        PA = [[sum(P[i][m] * A[m][j] for m in range(4)) for j in range(4)] for i in range(4)]
        BtPA = [sum(B[i] * PA[i][j] for i in range(4)) for j in range(4)]
        K = [BtPA[j] / denom for j in range(4)]
        gains[k] = (K[0], K[1], K[2], K[3])
        AtPA = [[sum(A[m][i] * PA[m][j] for m in range(4)) for j in range(4)] for i in range(4)]
        P = [[Q[i][j] + AtPA[i][j] - (BtPA[i] * BtPA[j]) / denom for j in range(4)] for i in range(4)]
    return cs1.TVLQRController(
        list(tvlqr.s_nom), list(tvlqr.u_nom), gains, phys.u_max, tvlqr.hold_gain
    )


def _collect_correlated_zono_tube(
    torch_mod: Any,
    dev: Any,
    tvlqr: cs1.TVLQRController,
    phys: cs1.CartPolePhysics,
    r0: float,
    *,
    max_gens: int = 28,
) -> Optional[Dict[str, Any]]:
    """Precompute exact sound correlated TV-LQR zonotope tube ``(C, G, T, U_raw, UG_raw)`` at ``r0``.

    Records UNCLAMPED linear targets ``U_raw, UG_raw = -K @ G`` so DeepZ generator supervision
    remains 100% consistent with Jacobian matching ``J_eff == -K`` even near actuator limits.
    """
    H = len(tvlqr.u_nom)
    if H < 1:
        return None
    z = cs1.Zonotope4.from_center_radii(tvlqr.s_nom[0], (r0, r0, r0, r0))
    cs_l: List[List[float]] = []
    gs_l: List[List[List[float]]] = []
    ts_l: List[float] = []
    us_raw_l: List[float] = []
    ugs_raw_l: List[List[float]] = []
    M_pad = max_gens + 4
    for k in range(H):
        z_red = z.reduce_order(max_gens=max_gens)
        sn = tvlqr.s_nom[k]
        K = tvlqr.gains_K[k]
        dc = [z_red.center[i] - sn[i] for i in range(4)]
        u_raw_c = tvlqr.u_nom[k] - sum(K[i] * dc[i] for i in range(4))
        G_mat = [[0.0] * M_pad for _ in range(4)]
        ug_vec = [0.0] * M_pad
        for j, gj in enumerate(z_red.gens[:M_pad]):
            for i in range(4):
                G_mat[i][j] = gj[i]
            ug_vec[j] = -sum(K[i] * gj[i] for i in range(4))
        cs_l.append(list(z_red.center))
        gs_l.append(G_mat)
        ts_l.append(min(1.0, float(k) / float(max(1, H))))
        us_raw_l.append(u_raw_c)
        ugs_raw_l.append(ug_vec)
        res = cs1.step_zonotope_ode_sound(
            z, tvlqr.eval_zonotope(z, step_idx=k), phys, n_sub=2, max_gens=96
        )
        if res is None:
            return None
        z, _ = res
    return {
        "C": torch_mod.tensor(cs_l, device=dev, dtype=torch_mod.float32),
        "G": torch_mod.tensor(gs_l, device=dev, dtype=torch_mod.float32),
        "T": torch_mod.tensor(ts_l, device=dev, dtype=torch_mod.float32),
        "U": torch_mod.tensor(us_raw_l, device=dev, dtype=torch_mod.float32),
        "UG": torch_mod.tensor(ugs_raw_l, device=dev, dtype=torch_mod.float32),
    }


def _exact_deepz_zono_batch_torch(
    torch_mod: Any,
    W_params: Sequence[Any],
    b_params: Sequence[Any],
    C: Any,
    G: Any,
    T: Any,
    input_mode: str,
    use_ste: bool = True,
) -> Tuple[Any, Any, Any, Any, Any]:
    """Exact vectorized DeepZ pass over ``B`` correlated zonotopes ``C:(B,4), G:(B,4,M), T:(B,)``.

    Returns ``(u_c (B,), u_g (B, M), u_err (B,), e_l1 (B, H1), last_e (B, H_last))``.
    """
    B, _, M = G.shape
    sin_c = torch_mod.sin(C[:, 2])
    cos_c = torch_mod.cos(C[:, 2])
    r_th = G[:, 2, :].abs().sum(dim=-1)
    rem_trig = 0.5 * r_th * r_th

    if input_mode == "trig5_time":
        h_c = torch_mod.stack([C[:, 0], C[:, 1], sin_c, cos_c, C[:, 3], T], dim=-1)
        in_dim = 6
    else:
        h_c = torch_mod.stack([C[:, 0], C[:, 1], sin_c, cos_c, C[:, 3]], dim=-1)
        in_dim = 5

    h_G = C.new_zeros((B, M + 2, in_dim))
    h_G[:, :M, 0] = G[:, 0, :]
    h_G[:, :M, 1] = G[:, 1, :]
    h_G[:, :M, 2] = cos_c.unsqueeze(1) * G[:, 2, :]
    h_G[:, :M, 3] = -sin_c.unsqueeze(1) * G[:, 2, :]
    h_G[:, :M, 4] = G[:, 3, :]
    h_G[:, M, 2] = rem_trig
    h_G[:, M + 1, 3] = rem_trig

    n_layers = len(W_params)
    e_l1 = C.new_zeros((B, 1))
    last_e = None
    for li in range(n_layers):
        Wl = _q411_ste_torch(torch_mod, W_params[li]) if use_ste else W_params[li]
        bl = _q411_ste_torch(torch_mod, b_params[li]) if use_ste else b_params[li]
        if li < n_layers - 1:
            h_c = h_c @ Wl.T + bl
            h_G = h_G @ Wl.T
            rad = h_G.abs().sum(dim=1)
            lo = h_c - rad
            hi = h_c + rad
            neg_lo = torch_mod.relu(-lo)
            pos_hi = torch_mod.relu(hi)
            span = hi - lo + 1e-7
            e_tri = 0.5 * (neg_lo * pos_hi) / span
            lam = torch_mod.where(
                lo >= 0.0,
                torch_mod.ones_like(lo),
                torch_mod.where(hi <= 0.0, torch_mod.zeros_like(lo), pos_hi / span),
            )
            h_c = torch_mod.where(
                lo >= 0.0,
                h_c,
                torch_mod.where(hi <= 0.0, torch_mod.zeros_like(h_c), lam * h_c + e_tri),
            )
            h_G = h_G * lam.unsqueeze(1)
            if li < n_layers - 2:
                h_G = torch_mod.cat([h_G, torch_mod.diag_embed(e_tri)], dim=1)
                if li == 0:
                    e_l1 = e_tri
            else:
                last_e = e_tri
                if li == 0:
                    e_l1 = e_tri
        else:
            w_out = Wl[0]
            u_c = h_c @ w_out + bl[0]
            G_out = h_G @ w_out
            u_g = G_out[:, :M]
            u_err = G_out[:, M:].abs().sum(dim=-1)
            if last_e is not None:
                u_err = u_err + (w_out.abs() * last_e).sum(dim=-1)
            return u_c, u_g, u_err, e_l1, (last_e if last_e is not None else e_l1)

    raise RuntimeError("MLP must have at least one layer")


# ---------------------------------------------------------------------------
# 3. Single-(Model, Seed) Stage-2 Trainer (PyTorch GPU/CPU + Pure-Stdlib Smoke)
# ---------------------------------------------------------------------------
def _dual_verify_network(
    net: cs1.Q411SwingMLP,
    phys: cs1.CartPolePhysics,
    horizon: int,
    *,
    bisect_iters: int = 12,
    n_sub_b: int = 4,
    n_adv_trajectories: int = 1024,
    hold_continuation_steps: int = 32,
    sensor_quant_err: float = 0.0,
) -> Dict[str, Any]:
    """Evaluate a finalized Q4.11 checkpoint with BOTH ``cartpole_stage1`` AND ``exact_check_cart_b``.

    Guards against Girard sorting non-monotonicity by explicitly re-running BOTH Verifier A
    (``cartpole_stage1.propagate_tube``) AND Verifier B (``exact_check_cart_b.propagate_tube_b``)
    at ``r_dual = min(r_max_stage1, r_max_checker_b)`` and failing closed if either rejects ``r_dual``.
    """
    # Verifier A: cartpole_stage1.find_max_start_radius
    s1_zono = cs1.find_max_start_radius(
        net, phys, horizon, mode="zonotope", n_sub=2, bisect_iters=bisect_iters
    )
    r_s1 = float(s1_zono["r_max"])

    # Verifier B: standalone pure-stdlib outward-rounded exact_check_cart_b (strict Stage-2 contract)
    phys_b = cb.CartPoleSpecB(
        M=phys.M, m=phys.m, l=phys.l, g=phys.g, G_u=phys.G_u,
        b_x=phys.b_x, b_th=phys.b_th, dt=phys.dt,
        x_max=phys.x_max, u_max=phys.u_max, delta=phys.delta,
    )
    net_b = cb.Q411NetB.from_dict(net.to_dict(), strict_q411=True)
    b_bis = cb.bisect_r_max_b(
        net_b, phys_b, horizon=horizon, bisect_iters=bisect_iters, n_sub=n_sub_b,
        sensor_quant_err=sensor_quant_err,
        max_params=3000, allowed_input_modes=("trig5", "trig5_time"), require_horizon_match=True,
    )
    r_b = float(b_bis["r_max_zonotope"])
    r_dual_cand = min(r_s1, r_b)

    # Explicit dual re-verification at r_dual_cand in BOTH Verifier A and Verifier B
    s1_at_dual = cs1.propagate_tube(
        net, phys, (0.0, 0.0, math.pi, 0.0), (r_dual_cand, r_dual_cand, r_dual_cand, r_dual_cand),
        horizon, mode="zonotope", n_sub=2, sensor_quant_err=sensor_quant_err,
    )
    b_at_dual = cb.propagate_tube_b(
        net_b, phys_b, (0.0, 0.0, math.pi, 0.0), (r_dual_cand, r_dual_cand, r_dual_cand, r_dual_cand),
        horizon, n_sub=n_sub_b, sensor_quant_err=sensor_quant_err,
        max_params=3000, allowed_input_modes=("trig5", "trig5_time"), require_horizon_match=True,
    )
    r_dual_both_ok = bool(s1_at_dual.ok and b_at_dual.ok)
    r_dual = r_dual_cand if r_dual_both_ok else 0.0

    adv = cb.run_adversarial_trajectories(
        net_b, phys_b, radius=r_dual, horizon=horizon,
        n_trajectories=n_adv_trajectories,
        tube_report=b_at_dual if r_dual_both_ok else None,
        hold_continuation_steps=hold_continuation_steps if r_dual_both_ok else 0,
        sensor_quant_err=sensor_quant_err,
        max_params=3000, allowed_input_modes=("trig5", "trig5_time"), require_horizon_match=True,
    )
    return {
        "status": "computed_sound_float64_not_lean_proved",
        "input_mode": net.input_mode,
        "param_count": net.param_count(),
        "net_sha256": net.sha256(),
        "sensor_quant_err": sensor_quant_err,
        "r_max_stage1": r_s1,
        "r_max_checker_b": r_b,
        "r_dual_both_ok": r_dual_both_ok,
        "r_max_dual": r_dual,
        "stage1_at_dual": {
            "radius": r_dual_cand,
            "ok": s1_at_dual.ok,
            "steps_taken": s1_at_dual.steps_taken,
            "peak_abs_x": s1_at_dual.peak_abs_x,
            "final_v_upper": s1_at_dual.final_v_upper if math.isfinite(s1_at_dual.final_v_upper) else None,
            "min_v_upper": s1_at_dual.min_v_upper if math.isfinite(s1_at_dual.min_v_upper) else None,
        },
        "checker_b_bisection": b_bis,
        "checker_b_at_dual": {
            "radius": r_dual_cand,
            "ok": b_at_dual.ok,
            "steps_taken": b_at_dual.steps_taken,
            "peak_abs_x": b_at_dual.peak_abs_x,
            "final_v_upper": b_at_dual.final_v_upper if math.isfinite(b_at_dual.final_v_upper) else None,
            "min_v_upper": b_at_dual.min_v_upper if math.isfinite(b_at_dual.min_v_upper) else None,
        },
        "adversarial_trajectories": adv,
        "best_path": s1_zono.get("best_path", []),
    }


def _train_stage2_single_stdlib(
    phys: cs1.CartPolePhysics,
    tvlqr_teacher: Optional[cs1.TVLQRController],
    *,
    input_mode: str,
    seed: int,
    hidden: Tuple[int, ...],
    horizon: int,
    warmup_steps: int,
    stage_steps: Tuple[int, ...],
    curriculum_radii: Tuple[float, ...],
    ckpt_path: Optional[Path],
    resume: bool,
    watch: Optional[cs1.SwingCartWatch],
) -> Dict[str, Any]:
    """Lightweight pure-stdlib fallback for fast CPU smoke testing (deterministic final-step export)."""
    _ = tvlqr_teacher
    rng = random.Random(seed)
    curr = RadiusCurriculum(stages=curriculum_radii, patience_advance=2)
    net = cs1._init_mlp_params_stdlib(
        hidden, 1, seed, phys.u_max, input_mode=input_mode, time_horizon=horizon
    ).snap_q411()
    step_done = 0
    tube_steps = sum(stage_steps)
    total_steps = warmup_steps + tube_steps
    curve_r: List[List[float]] = []

    if resume and ckpt_path is not None and ckpt_path.exists():
        ck = cs1.load_checkpoint(ckpt_path)
        net = cs1.Q411SwingMLP.from_dict(ck["net"])
        curr = RadiusCurriculum.from_dict(ck.get("curriculum", {}))
        step_done = int(ck.get("step_done", 0))
        curve_r = list(ck.get("curve_r_cert", []))
        if "rng_state" in ck:
            rng.setstate(cs1._tupleize_rng_state(ck["rng_state"]))

    for step in range(step_done, total_steps):
        if step >= warmup_steps:
            st_i = _stage_index_for_tube_step(step - warmup_steps, stage_steps)
            r_cur = curriculum_radii[min(st_i, len(curriculum_radii) - 1)]
        else:
            r_cur = curriculum_radii[0]
        sigma = 0.02 if step < warmup_steps else 0.01
        cand_w = [[[v + rng.gauss(0.0, sigma) for v in row] for row in W] for W in net.weights]
        cand_b = [[v + rng.gauss(0.0, sigma) for v in b] for b in net.biases]
        cand = cs1.Q411SwingMLP(cand_w, cand_b, phys.u_max, input_mode=input_mode, time_horizon=horizon).snap_q411()
        sim_cand = cs1._eval_sim_success_rate(cand, phys, min(horizon, 32), r_cur, n_trials=2, seed=seed + step)
        sim_cur = cs1._eval_sim_success_rate(net, phys, min(horizon, 32), r_cur, n_trials=2, seed=seed + step)
        if sim_cand >= sim_cur:
            net = cand
        cur_step = step + 1
        if cur_step == total_steps or cur_step % max(1, total_steps // 3) == 0:
            curve_r.append([cur_step, 0.0])
            if watch is not None:
                watch.tick(
                    f"s2 {input_mode} s{seed}",
                    cur_step,
                    total_steps,
                    num={
                        "mode": "cartpole",
                        "seed": seed,
                        "r_cur": round(r_cur, 5),
                        "r_cert": 0.0,
                    },
                    now=(cur_step == total_steps),
                )
        if ckpt_path is not None:
            cs1.save_checkpoint_atomic(ckpt_path, {
                "schema": "r9-swing-cart-s2-ckpt/v1",
                "backend": "stdlib_cpu",
                "input_mode": input_mode,
                "seed": seed,
                "step_done": cur_step,
                "total_steps": total_steps,
                "completed": (cur_step >= total_steps),
                "net": net.to_dict(),
                "curriculum": curr.to_dict(),
                "curve_r_cert": curve_r[-32:],
                "rng_state": rng.getstate(),
            })

    return {
        "backend": "stdlib_cpu",
        "input_mode": input_mode,
        "seed": seed,
        "steps_completed": total_steps,
        "checkpoint_rule": "final_step_q411",
        "curriculum": curr.to_dict(),
        "curve_r_cert": curve_r[-32:],
        "network": net.snap_q411(),
    }


def _train_stage2_single_torch(
    torch_mod: Any,
    phys: cs1.CartPolePhysics,
    tvlqr_teacher: Optional[cs1.TVLQRController],
    *,
    input_mode: str,
    seed: int,
    hidden: Tuple[int, ...],
    horizon: int,
    warmup_steps: int,
    stage_steps: Tuple[int, ...],
    curriculum_radii: Tuple[float, ...],
    device_str: str,
    ckpt_path: Optional[Path],
    ckpt_every_sec: float,
    resume: bool,
    watch: Optional[cs1.SwingCartWatch],
    probe_bisect_iters: int = 8,
    eval_probes: bool = True,
) -> Dict[str, Any]:
    """PyTorch GPU/CPU Stage-2 trainer: Fixed Warmup -> Fixed 4-Stage DeepZ Tube-Width Maximization.

    Deterministic final-checkpoint rule: strictly exports the final quantized Q4.11 weights
    at ``step == warmup_steps + sum(stage_steps)`` (zero intermediate-epoch cherry-picking).
    """
    dev = cs1._select_torch_device(torch_mod, device_str)
    prev_threads = torch_mod.get_num_threads()
    if dev.type == "cpu" and prev_threads > 4:
        torch_mod.set_num_threads(4)

    try:
        return _train_stage2_single_torch_impl(
            torch_mod, dev, phys, tvlqr_teacher,
            input_mode=input_mode, seed=seed, hidden=hidden, horizon=horizon,
            warmup_steps=warmup_steps, stage_steps=stage_steps,
            curriculum_radii=curriculum_radii, ckpt_path=ckpt_path,
            ckpt_every_sec=ckpt_every_sec, resume=resume, watch=watch,
            probe_bisect_iters=probe_bisect_iters, eval_probes=eval_probes,
        )
    finally:
        if dev.type == "cpu" and prev_threads > 4:
            torch_mod.set_num_threads(prev_threads)


def _train_stage2_single_torch_impl(
    torch_mod: Any,
    dev: Any,
    phys: cs1.CartPolePhysics,
    tvlqr_teacher: Optional[cs1.TVLQRController],
    *,
    input_mode: str,
    seed: int,
    hidden: Tuple[int, ...],
    horizon: int,
    warmup_steps: int,
    stage_steps: Tuple[int, ...],
    curriculum_radii: Tuple[float, ...],
    ckpt_path: Optional[Path],
    ckpt_every_sec: float,
    resume: bool,
    watch: Optional[cs1.SwingCartWatch],
    probe_bisect_iters: int,
    eval_probes: bool,
) -> Dict[str, Any]:
    torch_mod.manual_seed(seed)
    in_dim = 6 if input_mode == "trig5_time" else 5
    dims = [in_dim, *hidden, 1]
    n_lin = min(10, max(2, dims[1] // 4)) if len(dims) >= 3 else 0

    W_params: List[Any] = []
    b_params: List[Any] = []
    for li, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
        w = torch_mod.randn((d_out, d_in), device=dev, dtype=torch_mod.float32) * math.sqrt(2.0 / d_in)
        b = torch_mod.zeros((d_out,), device=dev, dtype=torch_mod.float32)
        if tvlqr_teacher is not None:
            with torch_mod.no_grad():
                if input_mode == "trig5_time":
                    if li == 0 and d_out > n_lin:
                        # Smooth always-active linear state channels + alternating stratified random time hinges
                        w[:n_lin, :5] *= 0.8
                        w[:n_lin, 5] = 0.0
                        b[:n_lin].uniform_(4.5, 6.0)
                        n_tg = d_out - n_lin
                        signs = torch_mod.tensor(
                            [1.0 if (i % 2 == 0) else -1.0 for i in range(n_tg)],
                            device=dev,
                            dtype=torch_mod.float32,
                        )
                        wt = signs * torch_mod.empty((n_tg,), device=dev, dtype=torch_mod.float32).uniform_(7.5, 11.5)
                        tau_k = (
                            torch_mod.arange(n_tg, device=dev, dtype=torch_mod.float32)
                            + torch_mod.rand((n_tg,), device=dev, dtype=torch_mod.float32)
                        ) / float(n_tg)
                        w[n_lin:, :5] *= 0.01
                        w[n_lin:, 5] = wt
                        b[n_lin:] = -wt * tau_k
                    elif li == 1 and d_in > n_lin:
                        w[:, n_lin:] *= 3.0
                        b.uniform_(-2.0, 2.0)
                elif li == 0:
                    b.uniform_(-2.0, 2.0)
        w.requires_grad_(True)
        b.requires_grad_(True)
        W_params.append(w)
        b_params.append(b)

    def export_net() -> cs1.Q411SwingMLP:
        return cs1.Q411SwingMLP(
            weights=[w.detach().cpu().tolist() for w in W_params],
            biases=[b.detach().cpu().tolist() for b in b_params],
            u_max=phys.u_max,
            input_mode=input_mode,
            time_horizon=horizon,
        ).snap_q411()

    def forward_raw(s_b: Any, t_b: Any, use_ste: bool = True) -> Any:
        if input_mode == "trig5_time":
            feats = torch_mod.stack([
                s_b[:, 0], s_b[:, 1], torch_mod.sin(s_b[:, 2]), torch_mod.cos(s_b[:, 2]), s_b[:, 3], t_b[:, 0]
            ], dim=-1)
        else:
            feats = torch_mod.stack([
                s_b[:, 0], s_b[:, 1], torch_mod.sin(s_b[:, 2]), torch_mod.cos(s_b[:, 2]), s_b[:, 3]
            ], dim=-1)
        h = feats
        for li in range(len(W_params)):
            Wl = _q411_ste_torch(torch_mod, W_params[li]) if use_ste else W_params[li]
            bl = _q411_ste_torch(torch_mod, b_params[li]) if use_ste else b_params[li]
            h = h @ Wl.T + bl
            if li < len(W_params) - 1:
                h = torch_mod.relu(h)
        return h.squeeze(-1)

    tot_m = phys.total_mass
    ml_m = phys.m * phys.l
    mu_m = phys.m / tot_m

    def step_diff_rk4(st: Any, u_b: Any) -> Any:
        h_dt = phys.dt
        x, xd, th, thd = st[:, 0], st[:, 1], st[:, 2], st[:, 3]

        def rhs(x_: Any, xd_: Any, th_: Any, thd_: Any) -> Tuple[Any, Any, Any, Any]:
            s_ = torch_mod.sin(th_)
            c_ = torch_mod.cos(th_)
            den = phys.l * (4.0 / 3.0 - mu_m * c_ * c_)
            tmp = (phys.G_u * u_b + ml_m * thd_ * thd_ * s_ - phys.b_x * xd_) / tot_m
            ath = (phys.g * s_ - c_ * tmp - (phys.b_th / tot_m) * thd_) / den
            ax = tmp - (ml_m / tot_m) * c_ * ath
            return xd_, ax, thd_, ath

        k1 = rhs(x, xd, th, thd)
        k2 = rhs(x + 0.5 * h_dt * k1[0], xd + 0.5 * h_dt * k1[1], th + 0.5 * h_dt * k1[2], thd + 0.5 * h_dt * k1[3])
        k3 = rhs(x + 0.5 * h_dt * k2[0], xd + 0.5 * h_dt * k2[1], th + 0.5 * h_dt * k2[2], thd + 0.5 * h_dt * k2[3])
        k4 = rhs(x + h_dt * k3[0], xd + h_dt * k3[1], th + h_dt * k3[2], thd + h_dt * k3[3])
        return torch_mod.stack([
            x + (h_dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
            xd + (h_dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
            th + (h_dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]),
            thd + (h_dt / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3]),
        ], dim=-1)

    P_norm = torch_mod.tensor(cs1.LEAN_CONTRACT.p_mat, device=dev, dtype=torch_mod.float32) / float(cs1.LEAN_CONTRACT.cartpole_c)

    # Prepare teacher supervision datasets & exact correlated zonotope tubes
    has_teacher = tvlqr_teacher is not None
    smooth_teacher: Optional[cs1.TVLQRController] = None
    corr_tubes: List[Tuple[float, Dict[str, Any]]] = []
    S_data = T_data = Uc_data = Ur_data = K_data = W_data = None
    S_nom_t = T_nom_t = U_nom_t = K_nom_t = R_nom_t = R_full_t = K_nom_n2 = R_tiny_t = s_launch_tgt = None

    if tvlqr_teacher is not None:
        H_t = len(tvlqr_teacher.u_nom)
        if input_mode == "trig5_time":
            smooth_teacher = _compute_smooth_tvlqr_teacher(tvlqr_teacher, phys)
            for r_cand in (0.012, 0.022, 0.030, 0.035):
                tb = _collect_correlated_zono_tube(torch_mod, dev, smooth_teacher, phys, r_cand, max_gens=28)
                if tb is not None:
                    corr_tubes.append((r_cand, tb))
            S_nom_t = torch_mod.tensor(smooth_teacher.s_nom[:H_t], device=dev, dtype=torch_mod.float32)
            T_nom_t = torch_mod.tensor(
                [float(t) / float(max(1, H_t)) for t in range(H_t)], device=dev, dtype=torch_mod.float32
            ).unsqueeze(-1)
            U_nom_t = torch_mod.tensor(smooth_teacher.u_nom[:H_t], device=dev, dtype=torch_mod.float32)
            K_nom_t = torch_mod.tensor(smooth_teacher.gains_K[:H_t], device=dev, dtype=torch_mod.float32)
            K_nom_n2 = torch_mod.sum(K_nom_t ** 2, dim=-1) + 4.0
            R_tiny_t = torch_mod.full((H_t, 4), 0.002, device=dev, dtype=torch_mod.float32)
            ref_rads_t = cs1._compute_tvlqr_tube_radii(smooth_teacher, phys)
            R_nom_t = torch_mod.tensor(ref_rads_t[:H_t], device=dev, dtype=torch_mod.float32)
        else:
            t_start = cs1._detect_prewindup_loop_start(tvlqr_teacher)
            t_anch = min(H_t - 1, t_start + 6) if warmup_steps >= 60 else t_start
            ds = cs1.generate_tvlqr_tube_dataset(tvlqr_teacher, phys, seed=seed + 31, t_start=t_start)
            ref_rads = list(ds["ref_rads"])
            S_data = torch_mod.tensor(ds["states"], device=dev, dtype=torch_mod.float32)
            T_data = torch_mod.tensor(ds["t_norms"], device=dev, dtype=torch_mod.float32).unsqueeze(-1)
            Uc_data = torch_mod.tensor(ds["u_clamped"], device=dev, dtype=torch_mod.float32)
            Ur_data = torch_mod.tensor(ds["u_raw"], device=dev, dtype=torch_mod.float32)
            K_data = torch_mod.tensor(ds["gains_k"], device=dev, dtype=torch_mod.float32)
            W_data = torch_mod.tensor(ds["weights"], device=dev, dtype=torch_mod.float32)

            S_nom_t = torch_mod.tensor(tvlqr_teacher.s_nom[t_anch:H_t], device=dev, dtype=torch_mod.float32)
            T_nom_t = torch_mod.zeros((H_t - t_anch, 1), device=dev, dtype=torch_mod.float32)
            U_nom_t = torch_mod.tensor(tvlqr_teacher.u_nom[t_anch:H_t], device=dev, dtype=torch_mod.float32)
            K_nom_t = torch_mod.tensor(tvlqr_teacher.gains_K[t_anch:H_t], device=dev, dtype=torch_mod.float32)
            R_nom_t = torch_mod.tensor(ref_rads[t_anch:H_t], device=dev, dtype=torch_mod.float32)
            if len(ref_rads) >= horizon:
                r_full_list = ref_rads[:horizon]
            else:
                r_full_list = ref_rads + [ref_rads[-1]] * (horizon - len(ref_rads))
            R_full_t = torch_mod.tensor(r_full_list, device=dev, dtype=torch_mod.float32)
            K_nom_n2 = torch_mod.sum(K_nom_t ** 2, dim=-1) + 4.0
            s_launch_tgt = torch_mod.tensor(
                tvlqr_teacher.s_nom[min(H_t - 1, t_start + 8)], device=dev, dtype=torch_mod.float32
            )

    S_hold_t = torch_mod.zeros((1, 4), device=dev, dtype=torch_mod.float32)
    T_hold_t = torch_mod.zeros((1, 1), device=dev, dtype=torch_mod.float32)
    R_hold_t = torch_mod.tensor([[0.10, 0.18, 0.05, 0.14]], device=dev, dtype=torch_mod.float32)
    K_hold_t = (
        torch_mod.tensor([list(tvlqr_teacher.hold_gain)], device=dev, dtype=torch_mod.float32)
        if tvlqr_teacher is not None else None
    )
    K_hold_scale = (K_hold_t.abs() + 0.5) if K_hold_t is not None else None

    # Autonomous trig5 warmup subphase boundaries (inside fixed warmup_steps)
    if input_mode == "trig5" and has_teacher and warmup_steps >= 60:
        w_bc_end = max(1, int(round(warmup_steps * 0.4285)))  # 1500 / 3500
        w_rk4_end = min(warmup_steps, w_bc_end + max(1, int(round(warmup_steps * 0.11))))  # 1885 / 3500
    else:
        w_bc_end = warmup_steps
        w_rk4_end = warmup_steps

    # Self-TV-LQR polish buffers for autonomous trig5 (built dynamically after RK4 rollout)
    auto_own_ready = False
    auto_p2_refreshed = False
    A_S_nom = A_U_nom = A_K_nom = A_R_nom = A_K_n2 = A_T_zero = None
    A_S_tube = A_Uc_tube = A_Ur_tube = A_W_tube = None

    def _build_autonomous_own_tvlqr(tag_seed_offset: int, reset_opt_lr: Optional[float] = None) -> bool:
        nonlocal auto_own_ready, A_S_nom, A_U_nom, A_K_nom, A_R_nom, A_K_n2, A_T_zero
        nonlocal A_S_tube, A_Uc_tube, A_Ur_tube, A_W_tube, opt
        cur_net = export_net()
        s_own: List[Tuple[float, float, float, float]] = [(0.0, 0.0, math.pi, 0.0)]
        u_own: List[float] = []
        min_v_own = math.inf
        ok_own = True
        for k_p in range(horizon):
            uk = cur_net.eval_point(s_own[-1], step_idx=k_p)
            u_own.append(uk)
            sn = cs1.true_cartpole_step_rk4(s_own[-1], uk, phys, d_const=0.0, n_sub=2)
            s_own.append(sn)
            if abs(sn[0]) > phys.x_max:
                ok_own = False
                break
            min_v_own = min(min_v_own, cs1.lean_cartpole_energy(sn))
        if (not ok_own) or (min_v_own > float(cs1.LEAN_CONTRACT.cartpole_c) * 4.0):
            return False

        own_tv = cs1.compute_tvlqr_gains(
            s_own, u_own, phys, q_diag=(2.0, 1.0, 8.0, 2.0), r_val=0.5, qf_scale=25.0
        )
        own_rads = cs1._compute_tvlqr_tube_radii(own_tv, phys)
        own_ds = cs1.generate_tvlqr_tube_dataset(
            own_tv, phys,
            radii=(0.002, 0.008, 0.02, 0.04),
            n_per_step_radius=8,
            n_rollouts=80,
            n_upright_samples=800,
            seed=seed + tag_seed_offset,
            t_start=0,
            ref_rads=own_rads,
        )
        A_S_nom = torch_mod.tensor(s_own[:horizon], device=dev, dtype=torch_mod.float32)
        A_U_nom = torch_mod.tensor(u_own, device=dev, dtype=torch_mod.float32)
        A_K_nom = torch_mod.tensor(own_tv.gains_K, device=dev, dtype=torch_mod.float32)
        A_R_nom = torch_mod.tensor(own_rads, device=dev, dtype=torch_mod.float32)
        A_K_n2 = torch_mod.sum(A_K_nom ** 2, dim=-1) + 4.0
        A_T_zero = torch_mod.zeros((horizon, 1), device=dev, dtype=torch_mod.float32)
        A_S_tube = torch_mod.tensor(own_ds["states"], device=dev, dtype=torch_mod.float32)
        A_Uc_tube = torch_mod.tensor(own_ds["u_clamped"], device=dev, dtype=torch_mod.float32)
        A_Ur_tube = torch_mod.tensor(own_ds["u_raw"], device=dev, dtype=torch_mod.float32)
        A_W_tube = torch_mod.tensor(own_ds["weights"], device=dev, dtype=torch_mod.float32)
        auto_own_ready = True
        if reset_opt_lr is not None:
            opt = torch_mod.optim.Adam(W_params + b_params, lr=reset_opt_lr)
        return True

    tube_steps = sum(stage_steps)
    total_steps = warmup_steps + tube_steps
    init_lr = (1.4e-2 if input_mode == "trig5_time" else 8e-3) if warmup_steps > 0 else 7e-4
    opt = torch_mod.optim.Adam(W_params + b_params, lr=init_lr)
    curr = RadiusCurriculum(stages=curriculum_radii, patience_advance=3)
    step_done = 0
    curve_r_cert: List[List[float]] = []
    curve_v_ub: List[List[float]] = []

    if resume and ckpt_path is not None and ckpt_path.exists():
        ck = cs1.load_checkpoint(ckpt_path)
        loaded = cs1.Q411SwingMLP.from_dict(ck["net"])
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
        step_done = int(ck.get("step_done", 0))
        curr = RadiusCurriculum.from_dict(ck.get("curriculum", {}))
        curve_r_cert = list(ck.get("curve_r_cert", []))
        curve_v_ub = list(ck.get("curve_v_ub", []))
        if input_mode == "trig5" and has_teacher and step_done >= w_rk4_end:
            _build_autonomous_own_tvlqr(777 if step_done < warmup_steps else 991, reset_opt_lr=None)
            if step_done >= warmup_steps:
                auto_p2_refreshed = True

    def _cosine_lr(i: int, span: int, hi: float, lo: float) -> float:
        if span <= 1:
            return lo
        frac = min(1.0, max(0.0, float(i) / float(span - 1)))
        return lo + 0.5 * (hi - lo) * (1.0 + math.cos(math.pi * frac))

    def _set_lr(val: float) -> None:
        for pg in opt.param_groups:
            pg["lr"] = val

    def _qrange_guard() -> Any:
        return sum((torch_mod.relu(p.abs() - 14.8) ** 2).sum() for p in W_params + b_params)

    def _log_telemetry_probe(cur_step_i: int, phase_name: str, r_cur_val: float, loss_val: float) -> None:
        """Diagnostic-only telemetry probe (never selects or overwrites the final checkpoint)."""
        r_cert = 0.0
        min_v_u = math.inf
        if eval_probes:
            cand_net = export_net()
            rz = cs1.find_max_start_radius(
                cand_net, phys, horizon, mode="zonotope", n_sub=2, bisect_iters=probe_bisect_iters
            )
            r_cert = float(rz["r_max"])
            mv = rz["diagnostics"].get("min_v_upper")
            min_v_u = float(mv) if (mv is not None and math.isfinite(mv)) else math.inf

        curve_r_cert.append([cur_step_i, round(r_cert, 6)])
        if math.isfinite(min_v_u):
            curve_v_ub.append([cur_step_i, round(min(1e9, min_v_u), 2)])
        if watch is not None:
            watch.tick(
                f"s2 {phase_name} {input_mode} s{seed}",
                cur_step_i,
                total_steps,
                num={
                    "mode": "cartpole",
                    "seed": seed,
                    "r_cur": round(r_cur_val, 5),
                    "r_cert": round(r_cert, 5),
                    "loss": round(min(1e4, loss_val), 4),
                },
            )

    last_ckpt_t = time.monotonic()
    probe_every_w = max(1, warmup_steps // 4) if warmup_steps > 0 else 1
    probe_every_t = max(1, tube_steps // 8) if tube_steps > 0 else 1
    bsz_bc = min(256, int(S_data.shape[0])) if S_data is not None else 0

    for step in range(step_done, total_steps):
        # Clean autonomous subphase transitions (keep Adam moments on Phase 1 -> Phase 2!)
        if input_mode == "trig5" and has_teacher:
            if step == w_bc_end and w_rk4_end > w_bc_end:
                opt = torch_mod.optim.Adam(W_params + b_params, lr=1.5e-3)
            if step == w_rk4_end and warmup_steps > w_rk4_end and not auto_own_ready:
                _build_autonomous_own_tvlqr(777, reset_opt_lr=2.5e-3)
            if step == warmup_steps and tube_steps > 0 and not auto_p2_refreshed:
                auto_p2_refreshed = True
                _build_autonomous_own_tvlqr(991, reset_opt_lr=None)

        opt.zero_grad()
        if step < warmup_steps and has_teacher:
            phase_name = "warmup"
            r_cur_val = curriculum_radii[0]
            if input_mode == "trig5_time" and corr_tubes:
                # Plateau-then-cosine LR + exact correlated-zonotope DeepZ ramping 0.012 -> 0.035
                plat_end = int(warmup_steps * 0.45)
                if step < plat_end:
                    _set_lr(1.4e-2)
                else:
                    _set_lr(_cosine_lr(step - plat_end, max(1, warmup_steps - plat_end), 1.4e-2, 3e-4))
                use_ste = step >= int(warmup_steps * 0.80)

                _, J_eff, _ = cs1._exact_deepz_batch_torch(
                    torch_mod, W_params, b_params, S_nom_t, T_nom_t, R_tiny_t, input_mode, use_ste=use_ste
                )
                loss_nom_j = torch_mod.mean(torch_mod.sum((J_eff + K_nom_t) ** 2, dim=-1) / K_nom_n2)

                frac_w = float(step) / float(max(1, warmup_steps))
                if frac_w < 0.25:
                    tb_idx = 0
                    w_err = 0.2
                elif frac_w < 0.52:
                    tb_idx = min(1, len(corr_tubes) - 1)
                    w_err = 3.5
                elif frac_w < 0.78:
                    tb_idx = min(2, len(corr_tubes) - 1)
                    w_err = 9.0
                else:
                    tb_idx = len(corr_tubes) - 1
                    w_err = 14.0
                r_cur_val, tb = corr_tubes[tb_idx]

                uc, ug, ue, e1, _ = _exact_deepz_zono_batch_torch(
                    torch_mod, W_params, b_params, tb["C"], tb["G"], tb["T"], input_mode, use_ste=use_ste
                )
                du2 = (uc - tb["U"]) ** 2
                loss_u = du2.mean() + 0.05 * du2.max()
                ug_n2 = (tb["UG"] ** 2).sum(dim=-1) + 1e-4
                dg2 = ((ug - tb["UG"]) ** 2).sum(dim=-1) / ug_n2
                loss_g = dg2.mean() + 0.05 * dg2.max()
                loss_err = (
                    (ue ** 2).mean()
                    + 0.25 * ue.mean()
                    + 25.0 * (torch_mod.relu(ue - 0.0005) ** 2).mean()
                    + 0.20 * ue.max()
                )
                loss_e1 = (e1 ** 2).mean() + 0.2 * e1.mean()
                loss = (
                    60.0 * loss_u
                    + 22.0 * loss_nom_j
                    + 24.0 * loss_g
                    + w_err * loss_err
                    + 4.0 * loss_e1
                    + 2.0 * _qrange_guard()
                )
            elif input_mode == "trig5" and step < w_bc_end:
                # Autonomous Subphase 1a: TV-LQR off-trajectory manifold BC + directional Jacobian + DeepZ
                _set_lr(_cosine_lr(step, w_bc_end, 8e-3, 5e-4))
                u_c_dz, J_eff, u_err_dz = cs1._exact_deepz_batch_torch(
                    torch_mod, W_params, b_params, S_nom_t, T_nom_t, R_nom_t * 0.5, input_mode, use_ste=False
                )
                loss_nom_u = torch_mod.mean((u_c_dz - U_nom_t) ** 2)
                loss_nom_j = torch_mod.mean(torch_mod.sum((J_eff + K_nom_t) ** 2, dim=-1) / K_nom_n2)
                w_err_1a = 0.5 if step < int(w_bc_end * 0.18) else 6.0
                loss_err = (
                    torch_mod.mean(u_err_dz ** 2)
                    + 0.3 * torch_mod.mean(u_err_dz)
                    + 25.0 * torch_mod.mean(torch_mod.relu(u_err_dz - 0.002) ** 2)
                )
                idx = torch_mod.randint(0, S_data.shape[0], (bsz_bc,), device=dev)
                sb, tb_d, uc, ur, kb, wb = (
                    S_data[idx], T_data[idx], Uc_data[idx], Ur_data[idx], K_data[idx], W_data[idx]
                )
                u_raw = forward_raw(sb, tb_d, use_ste=False)
                unsat = (ur.abs() < 0.98 * phys.u_max).float()
                sat = 1.0 - unsat
                sgn_u = torch_mod.sign(uc)
                loss_val_b = torch_mod.mean(wb * (
                    unsat * (u_raw - ur) ** 2
                    + sat * (
                        torch_mod.relu(phys.u_max + 0.04 - sgn_u * u_raw) ** 2
                        + 0.05 * torch_mod.relu(u_raw.abs() - 3.0 * phys.u_max) ** 2
                    )
                ))
                v_dir = torch_mod.randn_like(sb)
                v_dir = v_dir / (torch_mod.norm(v_dir, dim=-1, keepdim=True) + 1e-8)
                fd_dir = (
                    forward_raw(sb + 0.004 * v_dir, tb_d, use_ste=False)
                    - forward_raw(sb - 0.004 * v_dir, tb_d, use_ste=False)
                ) / 0.008
                tgt_dir = -torch_mod.sum(kb * v_dir, dim=-1)
                k_mask = (torch_mod.sum(kb ** 2, dim=-1) > 1e-4).float() * unsat
                k_b_n2 = torch_mod.sum(kb ** 2, dim=-1) + 4.0
                loss_jac_b = (
                    torch_mod.sum(wb * k_mask * ((fd_dir - tgt_dir) ** 2) / k_b_n2)
                    / torch_mod.clamp(torch_mod.sum(wb * k_mask), min=1.0)
                )
                loss = (
                    10.0 * loss_nom_u
                    + 4.0 * loss_nom_j
                    + 1.0 * loss_jac_b
                    + w_err_1a * loss_err
                    + 0.6 * loss_val_b
                    + 2.0 * _qrange_guard()
                )
            elif input_mode == "trig5" and step < w_rk4_end:
                # Autonomous Subphase 1b: Differentiable RK4 multi-trajectory non-looping swing-up + DeepZ err
                r_step = step - w_bc_end
                r_span = max(1, w_rk4_end - w_bc_end)
                _set_lr(_cosine_lr(r_step, r_span, 1.5e-3, 1e-4))
                use_ste_1b = r_step >= int(r_span * 0.70)
                B_rk = 32 if horizon >= 48 else 12
                r_b = 0.012 if r_step < r_span // 2 else 0.015
                pert = (torch_mod.rand((B_rk, 4), device=dev) * 2.0 - 1.0) * r_b
                pert[0] = 0.0
                st = pert.clone()
                st[:, 2] = st[:, 2] + math.pi
                wall_pen = st.new_tensor(0.0)
                spread_pen = st.new_tensor(0.0)
                v_tail = st.new_tensor(0.0)
                launch_loss = st.new_tensor(0.0)
                tail_s = max(0, horizon - 16)
                t_col_z = st.new_zeros((B_rk, 1))
                traj_nom_l: List[Any] = []
                for k_r in range(horizon):
                    u_b = torch_mod.clamp(forward_raw(st, t_col_z, use_ste=use_ste_1b), -phys.u_max, phys.u_max)
                    dist = (torch_mod.rand((B_rk,), device=dev) * 2.0 - 1.0) * phys.delta
                    st = step_diff_rk4(st, u_b + dist)
                    wall_pen = wall_pen + torch_mod.mean(torch_mod.relu(st[:, 0].abs() - 0.85 * phys.x_max) ** 2)
                    if k_r >= 4:
                        spread_pen = spread_pen + torch_mod.mean((st[1:] - st[0:1]) ** 2)
                    if k_r >= tail_s:
                        th_w = torch_mod.atan2(torch_mod.sin(st[:, 2]), torch_mod.cos(st[:, 2]))
                        st_w = torch_mod.stack([st[:, 0], st[:, 1], th_w, st[:, 3]], dim=-1)
                        v_tail = v_tail + torch_mod.mean(torch_mod.log1p(torch_mod.einsum("bi,ij,bj->b", st_w, P_norm, st_w)))
                    if k_r == min(8, horizon - 1) and s_launch_tgt is not None:
                        launch_loss = torch_mod.mean((st - s_launch_tgt) ** 2)
                    traj_nom_l.append(st[0].detach())
                u_c_dz, J_eff, _ = cs1._exact_deepz_batch_torch(
                    torch_mod, W_params, b_params, S_nom_t, T_nom_t, R_nom_t * 0.5, input_mode, use_ste=use_ste_1b
                )
                l_anch = torch_mod.mean((u_c_dz - U_nom_t) ** 2) + 0.5 * torch_mod.mean(
                    torch_mod.sum((J_eff + K_nom_t) ** 2, dim=-1) / K_nom_n2
                )
                traj_t = torch_mod.stack(traj_nom_l, dim=0)
                _, _, u_err_tr = cs1._exact_deepz_batch_torch(
                    torch_mod, W_params, b_params, traj_t,
                    torch_mod.zeros((horizon, 1), device=dev, dtype=torch_mod.float32),
                    R_full_t * 0.5, input_mode, use_ste=use_ste_1b,
                )
                w_launch = 0.25 if r_step < r_span // 2 else 0.05
                loss = (
                    (v_tail / float(max(1, horizon - tail_s)))
                    + 5.0 * (wall_pen / float(max(1, horizon)))
                    + 1.8 * (spread_pen / float(max(1, horizon)))
                    + w_launch * launch_loss
                    + 0.35 * l_anch
                    + 3.0 * torch_mod.mean(u_err_tr ** 2 + 0.2 * u_err_tr)
                )
            elif input_mode == "trig5" and auto_own_ready and A_S_nom is not None:
                # Autonomous Subphase 1c: Self-TV-LQR DeepZ tube polishing along trig5's own trajectory
                p_step = step - w_rk4_end
                p_span = max(1, warmup_steps - w_rk4_end)
                _set_lr(_cosine_lr(p_step, p_span, 2.5e-3, 1.5e-4))
                use_ste = p_step >= int(p_span * 0.72)
                r_sc_p = 0.30 if p_step < p_span // 3 else 0.50
                u_c_dz, J_eff, u_err_dz = cs1._exact_deepz_batch_torch(
                    torch_mod, W_params, b_params, A_S_nom, A_T_zero, A_R_nom * r_sc_p, input_mode, use_ste=use_ste
                )
                loss_nom_u = torch_mod.mean((u_c_dz - A_U_nom) ** 2)
                loss_nom_j = torch_mod.mean(torch_mod.sum((J_eff + A_K_nom) ** 2, dim=-1) / A_K_n2)
                loss_err = (
                    torch_mod.mean(u_err_dz ** 2)
                    + 0.3 * torch_mod.mean(u_err_dz)
                    + 25.0 * torch_mod.mean(torch_mod.relu(u_err_dz - 0.002) ** 2)
                )
                idx_p = torch_mod.randint(0, A_S_tube.shape[0], (min(256, int(A_S_tube.shape[0])),), device=dev)
                sb_p, uc_p, ur_p, wb_p = A_S_tube[idx_p], A_Uc_tube[idx_p], A_Ur_tube[idx_p], A_W_tube[idx_p]
                u_raw_p = forward_raw(sb_p, sb_p.new_zeros((sb_p.shape[0], 1)), use_ste=use_ste)
                unsat_p = (ur_p.abs() < 0.98 * phys.u_max).float()
                sat_p = 1.0 - unsat_p
                sgn_p = torch_mod.sign(uc_p)
                loss_val_p = torch_mod.mean(wb_p * (
                    unsat_p * (u_raw_p - ur_p) ** 2
                    + sat_p * (
                        torch_mod.relu(phys.u_max + 0.04 - sgn_p * u_raw_p) ** 2
                        + 0.05 * torch_mod.relu(u_raw_p.abs() - 3.0 * phys.u_max) ** 2
                    )
                ))
                loss = (
                    35.0 * loss_nom_u
                    + 4.0 * loss_nom_j
                    + 6.0 * loss_err
                    + 0.6 * loss_val_p
                    + 2.0 * _qrange_guard()
                )
                if K_hold_t is not None and K_hold_scale is not None:
                    uh, Jh, eh = cs1._exact_deepz_batch_torch(
                        torch_mod, W_params, b_params, S_hold_t, T_hold_t, R_hold_t, input_mode, use_ste=use_ste
                    )
                    loss = loss + (
                        15.0 * torch_mod.mean(uh ** 2)
                        + 6.0 * torch_mod.mean(((Jh + K_hold_t) / K_hold_scale) ** 2)
                        + 4.0 * torch_mod.mean(eh ** 2 + 0.3 * eh)
                    )
            else:
                # Fallback teacher warmup (e.g. tiny smoke horizon where correlated tubes don't converge)
                _set_lr(_cosine_lr(step, warmup_steps, 8e-3, 3e-4))
                use_ste = step >= int(warmup_steps * 0.78)
                u_c_dz, J_eff, u_err_dz = cs1._exact_deepz_batch_torch(
                    torch_mod, W_params, b_params, S_nom_t, T_nom_t, R_nom_t * 0.5, input_mode, use_ste=use_ste
                )
                loss = (
                    10.0 * torch_mod.mean((u_c_dz - U_nom_t) ** 2)
                    + 4.0 * torch_mod.mean(torch_mod.sum((J_eff + K_nom_t) ** 2, dim=-1) / K_nom_n2)
                    + 6.0 * torch_mod.mean(u_err_dz ** 2 + 0.3 * u_err_dz)
                    + 2.0 * _qrange_guard()
                )
        else:
            phase_name = "tubemax"
            t_idx = max(0, step - warmup_steps)
            st_idx = _stage_index_for_tube_step(t_idx, stage_steps)
            r_stage = curriculum_radii[min(st_idx, len(curriculum_radii) - 1)]
            r_cur_val = r_stage
            use_ste = True

            if input_mode == "trig5_time":
                # Smooth Adam continuation (zero LR spike), calibrated n_sub=1 T4/D4 rollout every step
                _set_lr(_cosine_lr(t_idx, max(1, tube_steps), 9e-4, 3e-5))
                r_roll = max(0.014, min(0.033, 0.5 * r_stage + 0.0155))
                roll = _diff_deepz_tube_rollout_torch(
                    torch_mod, W_params, b_params, phys, P_norm,
                    r_init=r_roll, horizon=horizon, input_mode=input_mode,
                    use_ste=use_ste, n_sub=1, max_gens=72, tail_window=28,
                    rem_nl_scale=0.78, bptt_decay=0.90,
                )
                curr.update_surrogate(roll["min_v_norm"], roll["hit_wall"])
                loss = 14.0 * roll["loss"] + 2.0 * _qrange_guard()

                if has_teacher and corr_tubes:
                    tb_idx = min(len(corr_tubes) - 1, max(1, st_idx + 1)) if len(corr_tubes) >= 2 else 0
                    _, tb_ref = corr_tubes[tb_idx]
                    _, J_eff, _ = cs1._exact_deepz_batch_torch(
                        torch_mod, W_params, b_params, S_nom_t, T_nom_t, R_tiny_t, input_mode, use_ste=use_ste
                    )
                    l_j = torch_mod.mean(torch_mod.sum((J_eff + K_nom_t) ** 2, dim=-1) / K_nom_n2)
                    uc, ug, ue, e1, _ = _exact_deepz_zono_batch_torch(
                        torch_mod, W_params, b_params, tb_ref["C"], tb_ref["G"], tb_ref["T"], input_mode, use_ste=use_ste
                    )
                    du2 = (uc - tb_ref["U"]) ** 2
                    l_u = du2.mean() + 0.05 * du2.max()
                    ug_n2 = (tb_ref["UG"] ** 2).sum(dim=-1) + 1e-4
                    dg2 = ((ug - tb_ref["UG"]) ** 2).sum(dim=-1) / ug_n2
                    l_g = dg2.mean() + 0.05 * dg2.max()
                    l_e = (
                        (ue ** 2).mean()
                        + 0.25 * ue.mean()
                        + 30.0 * (torch_mod.relu(ue - 0.0005) ** 2).mean()
                        + 0.25 * ue.max()
                    )
                    l_e1 = (e1 ** 2).mean() + 0.2 * e1.mean()
                    loss = loss + (20.0 * l_u + 8.0 * l_j + 10.0 * l_g + 16.0 * l_e + 3.0 * l_e1)
            else:
                # Autonomous trig5 Phase 2: direct differentiable DeepZ tube-width maximization
                # with widened tail_window=56 (autonomous arrives earlier), decaying self-TV-LQR
                # anchor (so late Phase-2 steps aren't dragged back to step-3500 trajectory),
                # and per-axis upright-hold origin lock (preventing x/xd generator drift).
                _set_lr(_cosine_lr(t_idx, max(1, tube_steps), 1.0e-3, 3e-5))
                frac_p2 = min(1.0, float(t_idx) / float(max(1, tube_steps - 1)))
                r_roll = max(0.001, min(0.0075, 0.21 * r_stage + 0.0001))
                roll = _diff_deepz_tube_rollout_torch(
                    torch_mod, W_params, b_params, phys, P_norm,
                    r_init=r_roll, horizon=horizon, input_mode=input_mode,
                    use_ste=use_ste, n_sub=1, max_gens=72, tail_window=min(horizon, 56),
                    rem_nl_scale=0.78, bptt_decay=0.90,
                )
                curr.update_surrogate(roll["min_v_norm"], roll["hit_wall"])
                loss = 10.0 * roll["loss"] + 2.0 * _qrange_guard()

                w_anch = 0.03 + 0.32 * 0.5 * (1.0 + math.cos(math.pi * frac_p2))
                if auto_own_ready and A_S_nom is not None:
                    u_c_dz, J_eff, u_err_dz = cs1._exact_deepz_batch_torch(
                        torch_mod, W_params, b_params, A_S_nom, A_T_zero, A_R_nom * 0.40, input_mode, use_ste=use_ste
                    )
                    l_anch = (
                        15.0 * torch_mod.mean((u_c_dz - A_U_nom) ** 2)
                        + 3.0 * torch_mod.mean(torch_mod.sum((J_eff + A_K_nom) ** 2, dim=-1) / A_K_n2)
                        + 8.0 * torch_mod.mean(u_err_dz ** 2 + 0.3 * u_err_dz)
                    )
                    loss = loss + w_anch * l_anch
                elif has_teacher and S_nom_t is not None:
                    u_c_dz, J_eff, u_err_dz = cs1._exact_deepz_batch_torch(
                        torch_mod, W_params, b_params, S_nom_t, T_nom_t, R_nom_t * 0.40, input_mode, use_ste=use_ste
                    )
                    l_anch = (
                        15.0 * torch_mod.mean((u_c_dz - U_nom_t) ** 2)
                        + 3.0 * torch_mod.mean(torch_mod.sum((J_eff + K_nom_t) ** 2, dim=-1) / K_nom_n2)
                        + 8.0 * torch_mod.mean(u_err_dz ** 2 + 0.3 * u_err_dz)
                    )
                    loss = loss + w_anch * l_anch
                if K_hold_t is not None and K_hold_scale is not None:
                    uh, Jh, eh = cs1._exact_deepz_batch_torch(
                        torch_mod, W_params, b_params, S_hold_t, T_hold_t, R_hold_t, input_mode, use_ste=use_ste
                    )
                    loss = loss + (
                        25.0 * torch_mod.mean(uh ** 2)
                        + 12.0 * torch_mod.mean(((Jh + K_hold_t) / K_hold_scale) ** 2)
                        + 6.0 * torch_mod.mean(eh ** 2 + 0.3 * eh)
                    )

        loss.backward()
        if phase_name == "tubemax":
            clip_norm = 3.5 if input_mode == "trig5_time" else 3.0
        elif input_mode == "trig5" and w_bc_end <= step < w_rk4_end:
            clip_norm = 3.0
        elif input_mode == "trig5":
            clip_norm = 5.0
        else:
            clip_norm = 6.0
        torch_mod.nn.utils.clip_grad_norm_(W_params + b_params, clip_norm)
        opt.step()
        loss_val = float(loss.detach().item())

        cur_step = step + 1
        should_probe = (
            cur_step == total_steps
            or (warmup_steps > 0 and cur_step == warmup_steps)
            or (step < warmup_steps and cur_step % probe_every_w == 0)
            or (step >= warmup_steps and (cur_step - warmup_steps) % probe_every_t == 0)
        )
        if should_probe:
            _log_telemetry_probe(cur_step, phase_name, r_cur_val, loss_val)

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
            cs1.save_checkpoint_atomic(ckpt_path, {
                "schema": "r9-swing-cart-s2-ckpt/v1",
                "backend": f"torch_{dev.type}",
                "input_mode": input_mode,
                "seed": seed,
                "step_done": cur_step,
                "total_steps": total_steps,
                "completed": (cur_step >= total_steps),
                "net": export_net().to_dict(),
                "curriculum": curr.to_dict(),
                "curve_r_cert": curve_r_cert[-32:],
                "curve_v_ub": curve_v_ub[-32:],
                "opt_state": opt_state_json,
                "torch_rng_state": torch_mod.get_rng_state().tolist(),
            })
            last_ckpt_t = now_t

    # Strictly deterministic final-step Q4.11 export (zero intermediate-epoch cherry-picking)
    return {
        "backend": f"torch_{dev.type}",
        "input_mode": input_mode,
        "seed": seed,
        "steps_completed": total_steps,
        "checkpoint_rule": "final_step_q411",
        "curriculum": curr.to_dict(),
        "curve_r_cert": curve_r_cert[-32:],
        "curve_v_ub": curve_v_ub[-32:],
        "network": export_net(),
    }


# ---------------------------------------------------------------------------
# 4. Multi-Seed Stage-2 Orchestrator & CLI
# ---------------------------------------------------------------------------
def _aggregate_seed_stats(seed_entries: Sequence[Mapping[str, Any]], threshold: float) -> Dict[str, Any]:
    r_s1 = [float(e["dual_verification"]["r_max_stage1"]) for e in seed_entries]
    r_b = [float(e["dual_verification"]["r_max_checker_b"]) for e in seed_entries]
    r_dual = [float(e["dual_verification"]["r_max_dual"]) for e in seed_entries]
    adv_zero = [bool(e["dual_verification"]["adversarial_trajectories"]["zero_escapes"]) for e in seed_entries]
    n_ge = sum(1 for r, ok_a in zip(r_dual, adv_zero) if (r >= threshold and ok_a))
    return {
        "n_seeds": len(seed_entries),
        "threshold": threshold,
        "count_meeting_threshold_with_zero_escapes": n_ge,
        "r_max_stage1_min": min(r_s1) if r_s1 else 0.0,
        "r_max_stage1_median": statistics.median(r_s1) if r_s1 else 0.0,
        "r_max_stage1_max": max(r_s1) if r_s1 else 0.0,
        "r_max_checker_b_min": min(r_b) if r_b else 0.0,
        "r_max_checker_b_median": statistics.median(r_b) if r_b else 0.0,
        "r_max_checker_b_max": max(r_b) if r_b else 0.0,
        "r_max_dual_min": min(r_dual) if r_dual else 0.0,
        "r_max_dual_median": statistics.median(r_dual) if r_dual else 0.0,
        "r_max_dual_max": max(r_dual) if r_dual else 0.0,
        "all_zero_adversarial_escapes": all(adv_zero),
    }


def _resolve_stage_steps(
    curriculum_radii: Sequence[float],
    stage_steps: Optional[Sequence[int]],
    tube_steps: Optional[int],
) -> Tuple[int, ...]:
    n_stages = max(1, len(curriculum_radii))
    if stage_steps is not None:
        if len(stage_steps) != n_stages or any(int(s) < 0 for s in stage_steps):
            raise ValueError(
                f"stage_steps ({tuple(stage_steps)}) must have {n_stages} non-negative ints matching curriculum_radii"
            )
        return tuple(int(s) for s in stage_steps)
    if tube_steps is not None:
        base = max(0, int(tube_steps)) // n_stages
        rem = max(0, int(tube_steps)) % n_stages
        return tuple(base + (1 if i < rem else 0) for i in range(n_stages))
    if n_stages == len(DEFAULT_STAGE_STEPS):
        return DEFAULT_STAGE_STEPS
    return tuple(200 for _ in range(n_stages))


def run_stage2_pipeline(
    *,
    phys: cs1.CartPolePhysics,
    models: Sequence[str] = DEFAULT_MODELS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    hidden: Tuple[int, ...] = (48, 48),
    horizon: int = 96,
    warmup_steps: int = DEFAULT_WARMUP_STEPS,
    stage_steps: Optional[Sequence[int]] = None,
    tube_steps: Optional[int] = None,
    curriculum_radii: Tuple[float, ...] = DEFAULT_CURRICULUM,
    rival_json_path: Optional[Path] = None,
    rival_trials: int = 6,
    ilqr_iters: int = 25,
    bisect_iters: int = 12,
    n_sub_b: int = 4,
    n_adv_trajectories: int = 1024,
    hold_continuation_steps: int = 32,
    sensor_quant_err: float = 0.0,
    verify_hold: bool = True,
    hold_max_cells: int = 4096,
    device: str = "auto",
    out_dir: Optional[Path] = None,
    ckpt_every_sec: float = 300.0,
    resume: bool = False,
    watch: Optional[cs1.SwingCartWatch] = None,
    eval_probes: bool = True,
) -> Dict[str, Any]:
    """Run full multi-seed Stage-2 CartPole DeepZ tube-width maximization & dual verification."""
    eff_stage_steps = _resolve_stage_steps(curriculum_radii, stage_steps, tube_steps)
    results: Dict[str, Any] = {
        "schema": "r9-swing-cart-stage2/v1",
        "status": "computed_not_proved",
        "kernel_authority": KERNEL_AUTHORITY,
        "checkpoint_rule": "final_step_q411",
        "physics": asdict(phys),
        "sensor_quant_err": sensor_quant_err,
        "models_requested": list(models),
        "seeds_requested": list(seeds),
        "hidden": list(hidden),
        "horizon": horizon,
        "warmup_steps": warmup_steps,
        "stage_steps": list(eff_stage_steps),
        "total_steps_per_seed": warmup_steps + sum(eff_stage_steps),
        "curriculum_radii": list(curriculum_radii),
        "runs": {},
        "aggregates": {},
    }

    def _flush() -> None:
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            cs1.save_checkpoint_atomic(out_dir / "stage2_summary.json", results)

    # Load or synthesize shared TV-LQR classical teacher & reference
    rival_ctrl: Optional[cs1.TVLQRController] = None
    if rival_json_path is not None and rival_json_path.exists():
        rival_ctrl = cs1.TVLQRController.from_dict(cs1.load_checkpoint(rival_json_path))
    else:
        riv = cs1.build_tvlqr_rival(
            phys, horizon=horizon, tuning_trials=rival_trials, ilqr_iters=ilqr_iters, bisect_iters=min(bisect_iters, 8)
        )
        rival_ctrl = riv["controller"]
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            cs1.save_checkpoint_atomic(out_dir / "rival_tvlqr.json", rival_ctrl.to_dict())

    # Independently check upright hold via Checker B
    if verify_hold:
        phys_b = cb.CartPoleSpecB(
            M=phys.M, m=phys.m, l=phys.l, g=phys.g, G_u=phys.G_u,
            b_x=phys.b_x, b_th=phys.b_th, dt=phys.dt,
            x_max=phys.x_max, u_max=phys.u_max, delta=phys.delta,
        )
        results["upright_hold_checker_b"] = cb.verify_upright_hold_b(
            phys=phys_b, max_cells=hold_max_cells, max_depth=18, n_sub=2
        )
    _flush()

    torch_mod = cs1._try_import_torch()
    use_torch = (torch_mod is not None) and (device != "stdlib")
    total_jobs = len(models) * len(seeds)
    job_idx = 0

    for mode in models:
        mode_entries: List[Dict[str, Any]] = []
        for seed in seeds:
            job_idx += 1
            run_key = f"{mode}_s{seed}"
            ckpt_file = (out_dir / f"stage2_ckpt_{run_key}.json") if out_dir is not None else None
            net_file = (out_dir / f"stage2_q411_{run_key}.json") if out_dir is not None else None
            res_file = (out_dir / f"stage2_eval_{run_key}.json") if out_dir is not None else None

            if resume and res_file is not None and res_file.exists():
                entry = cs1.load_checkpoint(res_file)
                results["runs"][run_key] = entry
                mode_entries.append(entry)
                _flush()
                continue

            t0 = time.monotonic()
            if use_torch:
                tr = _train_stage2_single_torch(
                    torch_mod, phys, rival_ctrl,
                    input_mode=mode, seed=seed, hidden=hidden, horizon=horizon,
                    warmup_steps=warmup_steps, stage_steps=eff_stage_steps,
                    curriculum_radii=curriculum_radii, device_str=device,
                    ckpt_path=ckpt_file, ckpt_every_sec=ckpt_every_sec,
                    resume=resume, watch=watch,
                    probe_bisect_iters=min(bisect_iters, 8), eval_probes=eval_probes,
                )
            else:
                tr = _train_stage2_single_stdlib(
                    phys, rival_ctrl,
                    input_mode=mode, seed=seed, hidden=hidden, horizon=horizon,
                    warmup_steps=warmup_steps, stage_steps=eff_stage_steps,
                    curriculum_radii=curriculum_radii, ckpt_path=ckpt_file,
                    resume=resume, watch=watch,
                )

            q_net: cs1.Q411SwingMLP = tr["network"]
            if net_file is not None:
                cs1.save_checkpoint_atomic(net_file, q_net.to_dict())

            dual = _dual_verify_network(
                q_net, phys, horizon,
                bisect_iters=bisect_iters,
                n_sub_b=n_sub_b,
                n_adv_trajectories=n_adv_trajectories,
                hold_continuation_steps=hold_continuation_steps,
                sensor_quant_err=sensor_quant_err,
            )
            elapsed_s = round(time.monotonic() - t0, 3)
            entry = {
                "run_key": run_key,
                "input_mode": mode,
                "seed": seed,
                "backend": tr["backend"],
                "steps_completed": tr["steps_completed"],
                "checkpoint_rule": tr["checkpoint_rule"],
                "curriculum": tr["curriculum"],
                "curve_r_cert": tr.get("curve_r_cert", []),
                "curve_v_ub": tr.get("curve_v_ub", []),
                "elapsed_s": elapsed_s,
                "dual_verification": {k: v for k, v in dual.items() if k != "best_path"},
            }
            if res_file is not None:
                cs1.save_checkpoint_atomic(res_file, entry)
            results["runs"][run_key] = entry
            mode_entries.append(entry)
            _flush()

            if watch is not None:
                watch.state(
                    f"s2 eval {mode} s{seed}",
                    job_idx,
                    total_jobs,
                    num={
                        "mode": "cartpole",
                        "seed": seed,
                        "r_s1": round(dual["r_max_stage1"], 6),
                        "r_b": round(dual["r_max_checker_b"], 6),
                        "r_dual": round(dual["r_max_dual"], 6),
                        "escapes": int(dual["adversarial_trajectories"]["total_escapes"]),
                    },
                    series={
                        "path": [[t, x, th, u] for t, x, th, u in dual.get("best_path", [])],
                        "curve_sure": tr.get("curve_r_cert", []),
                    },
                    note=f"stage 2 dual check {mode} seed {seed}",
                    now=True,
                )

        thresh = 0.020 if mode == "trig5_time" else 0.005
        results["aggregates"][mode] = _aggregate_seed_stats(mode_entries, threshold=thresh)
        _flush()

    if watch is not None:
        end_num: Dict[str, Any] = {"mode": "cartpole", "jobs": total_jobs}
        if "trig5_time" in results["aggregates"]:
            end_num["time_med_r"] = round(results["aggregates"]["trig5_time"]["r_max_dual_median"], 6)
            end_num["time_max_r"] = round(results["aggregates"]["trig5_time"]["r_max_dual_max"], 6)
        if "trig5" in results["aggregates"]:
            end_num["auto_med_r"] = round(results["aggregates"]["trig5"]["r_max_dual_median"], 6)
            end_num["auto_max_r"] = round(results["aggregates"]["trig5"]["r_max_dual_max"], 6)
        watch.end(
            "done",
            part="stage2 complete",
            done=total_jobs,
            of=total_jobs,
            num=end_num,
            note="stage 2 cartpole multi seed run finished",
        )
    return results


def _parse_float_tuple(text: str) -> Tuple[float, ...]:
    return tuple(float(p.strip()) for p in text.split(",") if p.strip())


def _parse_int_tuple(text: str) -> Tuple[int, ...]:
    return tuple(int(p.strip()) for p in text.split(",") if p.strip())


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="PhysProof R9 SWING CartPole 4D Stage-2 Tube-Width Maximization")
    ap.add_argument("--models", choices=("both", "trig5_time", "trig5"), default="both")
    ap.add_argument("--seeds", default="101,202,303", help="Fixed comma-separated integer seeds")
    ap.add_argument("--hidden", default="48,48", help="MLP hidden layer widths")
    ap.add_argument("--horizon", type=int, default=96)
    ap.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    ap.add_argument("--stage-steps", default="200,200,200,200", help="Fixed steps per Phase-2 curriculum stage")
    ap.add_argument("--curriculum-radii", default="0.005,0.015,0.025,0.035")
    ap.add_argument("--rival-json", default="", help="Optional path to Stage-1 rival_tvlqr.json teacher")
    ap.add_argument("--bisect-iters", type=int, default=12)
    ap.add_argument("--n-sub-b", type=int, default=4)
    ap.add_argument("--n-adv", type=int, default=1024)
    ap.add_argument("--sensor-quant-err", type=float, default=0.0)
    ap.add_argument("--u-max", type=float, default=1.5)
    ap.add_argument("--x-max", type=float, default=2.4)
    ap.add_argument("--delta", type=float, default=0.005)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda", "stdlib"), default="auto")
    ap.add_argument("--smoke", action="store_true", help="Fast CPU-only end-to-end smoke test (< 5 s)")
    ap.add_argument("--out-dir", default="", help="Directory for atomic checkpoints and receipts")
    ap.add_argument("--ckpt-every-sec", type=float, default=300.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--run-id", default="swing-cart-s2-01")
    ap.add_argument("--plan", default="0ef1770ce")
    ap.add_argument("--no-watch", action="store_true")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    phys = cs1.CartPolePhysics(u_max=args.u_max, x_max=args.x_max, delta=args.delta)
    models = DEFAULT_MODELS if args.models == "both" else (args.models,)
    seeds = _parse_int_tuple(args.seeds)
    curriculum = _parse_float_tuple(args.curriculum_radii)

    if args.smoke:
        hidden: Tuple[int, ...] = (8, 8)
        horizon = 24
        warmup_steps = 4
        stage_steps: Tuple[int, ...] = tuple(1 for _ in curriculum)
        rival_trials = 1
        ilqr_iters = 4
        bisect_iters = 3
        n_sub_b = 2
        n_adv = 32
        hold_cont = 4
        verify_hold = False
        hold_max_cells = 64
        eval_probes = False
        device = "stdlib" if args.device == "auto" else args.device
    else:
        hidden = _parse_int_tuple(args.hidden)
        horizon = args.horizon
        warmup_steps = args.warmup_steps
        stage_steps = _parse_int_tuple(args.stage_steps)
        rival_trials = 6
        ilqr_iters = 25
        bisect_iters = args.bisect_iters
        n_sub_b = args.n_sub_b
        n_adv = args.n_adv
        hold_cont = 32
        verify_hold = True
        hold_max_cells = 4096
        eval_probes = True
        device = args.device

    out_dir = Path(args.out_dir) if args.out_dir else None
    rival_json = Path(args.rival_json) if args.rival_json else None
    watch = None if args.no_watch else cs1.SwingCartWatch(run=args.run_id, plan=args.plan)

    res = run_stage2_pipeline(
        phys=phys,
        models=models,
        seeds=seeds,
        hidden=hidden,
        horizon=horizon,
        warmup_steps=warmup_steps,
        stage_steps=stage_steps,
        curriculum_radii=curriculum,
        rival_json_path=rival_json,
        rival_trials=rival_trials,
        ilqr_iters=ilqr_iters,
        bisect_iters=bisect_iters,
        n_sub_b=n_sub_b,
        n_adv_trajectories=n_adv,
        hold_continuation_steps=hold_cont,
        sensor_quant_err=args.sensor_quant_err,
        verify_hold=verify_hold,
        hold_max_cells=hold_max_cells,
        device=device,
        out_dir=out_dir,
        ckpt_every_sec=args.ckpt_every_sec,
        resume=args.resume,
        watch=watch,
        eval_probes=eval_probes,
    )
    print(json.dumps({
        "schema": res["schema"],
        "status": res["status"],
        "checkpoint_rule": res["checkpoint_rule"],
        "models": res["models_requested"],
        "seeds": res["seeds_requested"],
        "aggregates": res["aggregates"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
