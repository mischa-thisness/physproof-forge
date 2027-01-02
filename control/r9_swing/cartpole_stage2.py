#!/usr/bin/env python3
"""PhysProof Round 9 SWING — CartPole 4D Stage-2 Differentiable DeepZ Tube-Width Maximization.

Zero-dependency Python >= 3.10 standard-library core with lazy PyTorch GPU acceleration
for multi-seed (``101, 202, 303``) certified zonotope radius maximization across both:
  - Model B (``trig5_time``, ``6->48->48->1``, ``2,737`` Q4.11 weights, primary S4a target)
  - Model A (``trig5``, ``5->48->48->1``, ``2,689`` Q4.11 weights, stretch S4b target)

Training pipeline per ``(model_mode, seed)``:
  1. Phase 1 (Warmup): TV-LQR off-trajectory tube supervision + Jacobian matching +
     single-step exact DeepZ relaxation penalty (with independent per-seed weight init).
  2. Phase 2 (Differentiable Multi-Step DeepZ Zonotope Tube-Width Maximization):
     Directly backpropagates through closed-loop multi-step DeepZ zonotope propagation
     over the true nonlinear CartPole ODE (Taylor-2 analytical Jacobian + nonlinear
     curvature remainder + continuous disturbance ``delta = 0.005`` + differentiable
     Girard order reduction) with:
       - Q4.11 Straight-Through Estimator (STE),
       - Progressive radius curriculum ``r: 0.005 -> 0.015 -> 0.025 -> 0.035``,
       - Neuron-stability regularization (pushing crossing ReLUs out of the tube),
       - Output slope / Lipschitz regularization (preventing sharp gain spikes),
       - Periodic exact ``cartpole_stage1.propagate_tube`` selection of best Q4.11 weights.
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


def _cartpole_rhs_and_jac_torch(
    torch_mod: Any,
    s: Any,
    u_eff: Any,
    phys: cs1.CartPolePhysics,
) -> Tuple[Any, Any, Any]:
    """Differentiable CartPole ODE rhs ``f(4,)`` and analytical Jacobians ``J_s(4,4), B_u(4,)``."""
    xd = s[1]
    th = s[2]
    thd = s[3]
    tot = phys.total_mass
    ml = phys.m * phys.l
    ml_tot = ml / tot
    mu = phys.m / tot

    st = torch_mod.sin(th)
    ct = torch_mod.cos(th)
    denom = phys.l * (4.0 / 3.0 - mu * ct * ct)
    d_denom_dth = 2.0 * ml_tot * st * ct

    temp = (phys.G_u * u_eff + ml * thd * thd * st - phys.b_x * xd) / tot
    dtemp_dxd = -phys.b_x / tot
    dtemp_dth = ml_tot * thd * thd * ct
    dtemp_dthd = 2.0 * ml_tot * thd * st
    dtemp_du = phys.G_u / tot

    n_th = phys.g * st - ct * temp - (phys.b_th / tot) * thd
    a_th = n_th / denom
    a_x = temp - ml_tot * ct * a_th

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

    z0 = s.new_tensor(0.0)
    z1 = s.new_tensor(1.0)
    f_vec = torch_mod.stack([xd, a_x, thd, a_th])
    J_s = torch_mod.stack([
        torch_mod.stack([z0, z1, z0, z0]),
        torch_mod.stack([z0, dax_dxd, dax_dth, dax_dthd]),
        torch_mod.stack([z0, z0, z0, z1]),
        torch_mod.stack([z0, dath_dxd, dath_dth, dath_dthd]),
    ])
    B_u = torch_mod.stack([z0, dax_du, z0, dath_du])
    return f_vec, J_s, B_u


def _diff_deepz_mlp_step_torch(
    torch_mod: Any,
    W_params: Sequence[Any],
    b_params: Sequence[Any],
    c: Any,
    G: Any,
    t_norm: float,
    input_mode: str,
    u_max: float,
    use_ste: bool = True,
) -> Tuple[Any, Any, Any, Any, Any]:
    """Differentiable single-zonotope DeepZ pass through ``in_dim -> H1 -> H2 -> 1`` MLP.

    Returns ``(u_c, u_g (M,), u_err, stab_loss, slope_loss)`` where ``u_g`` stays aligned
    with the ``M`` generator columns of ``G`` (shape ``(4, M)``).
    """
    M = G.shape[1]
    th_c = c[2]
    sin_c = torch_mod.sin(th_c)
    cos_c = torch_mod.cos(th_c)
    r_th = G[2].abs().sum()
    rem_trig = 0.5 * r_th * r_th

    z_m = G.new_zeros((M,))
    z_1 = G.new_zeros((1,))
    rem_v = rem_trig.reshape(1)

    row0 = torch_mod.cat([G[0], z_1, z_1])
    row1 = torch_mod.cat([G[1], z_1, z_1])
    row2 = torch_mod.cat([cos_c * G[2], rem_v, z_1])
    row3 = torch_mod.cat([-sin_c * G[2], z_1, rem_v])
    row4 = torch_mod.cat([G[3], z_1, z_1])

    if input_mode == "trig5_time":
        t_val = c.new_tensor(t_norm)
        h_c = torch_mod.stack([c[0], c[1], sin_c, cos_c, c[3], t_val])
        row5 = torch_mod.cat([z_m, z_1, z_1])
        h_G = torch_mod.stack([row0, row1, row2, row3, row4, row5], dim=0)
    else:
        h_c = torch_mod.stack([c[0], c[1], sin_c, cos_c, c[3]])
        h_G = torch_mod.stack([row0, row1, row2, row3, row4], dim=0)

    stab_loss = c.new_tensor(0.0)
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

            # Neuron-stability regularization: penalize crossing ReLU triangle height & near-zero margin
            margin = 0.015
            near_cross = torch_mod.relu(margin - lo) * torch_mod.relu(hi + margin) / (span + 2.0 * margin)
            stab_loss = stab_loss + (e_tri.pow(2).mean() + 0.35 * e_tri.mean() + 0.05 * near_cross.mean())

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

            # Slope regularization: bound effective generator amplification |u_g| relative to state radius
            state_r = G.abs().sum(dim=1).max().clamp(min=1e-4)
            u_g_l1 = u_g_raw.abs().sum()
            eff_gain = u_g_l1 / state_r
            slope_loss = torch_mod.relu(eff_gain - 14.0).pow(2) + 0.002 * eff_gain.pow(2)

            # Differentiable affine clamp relaxation to [-u_max, u_max]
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
            # Worst-case residual of clamp(x) - lam_cl * x across {u_lo, -u_max, u_max, u_hi}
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

            u_c = torch_mod.where(
                unsat, u_c_raw,
                torch_mod.where(sat_lo, c.new_tensor(-u_max), torch_mod.where(sat_hi, c.new_tensor(u_max), u_c_ch)),
            )
            u_g = torch_mod.where(
                unsat, u_g_raw,
                torch_mod.where(sat_lo | sat_hi, torch_mod.zeros_like(u_g_raw), u_g_ch),
            )
            u_err = torch_mod.where(
                unsat, u_err_raw,
                torch_mod.where(sat_lo | sat_hi, c.new_tensor(0.0), u_err_ch),
            )
            return u_c, u_g, u_err, stab_loss, slope_loss

    raise RuntimeError("MLP must have at least one layer")


def _girard_reduce_torch(torch_mod: Any, G: Any, max_gens: int = 32) -> Any:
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
    n_sub: int = 2,
    max_gens: int = 32,
    tail_window: int = 28,
) -> Dict[str, Any]:
    """Differentiable multi-step DeepZ zonotope rollout from ``(0, 0, pi, 0) +- r_init``."""
    dev = W_params[0].device
    dtype = W_params[0].dtype
    c = torch_mod.tensor([0.0, 0.0, math.pi, 0.0], device=dev, dtype=dtype)
    G = torch_mod.eye(4, device=dev, dtype=dtype) * float(r_init)
    I4 = torch_mod.eye(4, device=dev, dtype=dtype)
    tau = phys.dt / float(n_sub)

    loss_wall = c.new_tensor(0.0)
    loss_stab = c.new_tensor(0.0)
    loss_slope = c.new_tensor(0.0)
    loss_u_err = c.new_tensor(0.0)
    v_window: List[Any] = []
    tail_start = max(0, horizon - tail_window)
    peak_x_val = float(r_init)
    hit_wall_flag = False
    blew_up = False
    steps_survived = 0

    for k in range(horizon):
        t_norm = min(1.0, float(k) / float(max(1, horizon)))
        u_c, u_g, u_err, step_stab, step_slope = _diff_deepz_mlp_step_torch(
            torch_mod, W_params, b_params, c, G, t_norm, input_mode, phys.u_max, use_ste=use_ste
        )
        loss_stab = loss_stab + step_stab
        loss_slope = loss_slope + step_slope
        loss_u_err = loss_u_err + u_err.pow(2) + 0.25 * u_err

        u_g_cur = u_g
        for sub_i in range(n_sub):
            M_cur = G.shape[1]
            if u_g_cur.shape[0] < M_cur:
                u_g_cur = torch_mod.cat([u_g_cur, G.new_zeros((M_cur - u_g_cur.shape[0],))])

            # Midpoint RK2 center step + midpoint analytical Jacobian
            f0, _, _ = _cartpole_rhs_and_jac_torch(torch_mod, c, u_c, phys)
            c_mid = c + (0.5 * tau) * f0
            f_mid, J_c, B_c = _cartpole_rhs_and_jac_torch(torch_mod, c_mid, u_c, phys)
            c_next = c + tau * f_mid

            # Taylor-2 transition operators matching Checker B
            J2 = J_c @ J_c
            T2 = I4 + tau * J_c + (0.5 * tau * tau) * J2
            D2 = (tau * I4 + (0.5 * tau * tau) * J_c) @ B_c

            G_prop = T2 @ G + D2.unsqueeze(1) * u_g_cur.unsqueeze(0)

            # Differentiable nonlinear curvature + disturbance variation remainder estimate
            r_box = G.abs().sum(dim=1)
            r_probe = torch_mod.clamp(r_box, max=1.2)
            _, J_p, B_p = _cartpole_rhs_and_jac_torch(torch_mod, c_mid + 0.7 * r_probe, u_c, phys)
            _, J_m, B_m = _cartpole_rhs_and_jac_torch(torch_mod, c_mid - 0.7 * r_probe, u_c, phys)
            dJ_est = 0.5 * (J_p - J_m).abs() + (0.5 * (J_p + J_m) - J_c).abs()
            dB_est = 0.5 * (B_p - B_m).abs() + (0.5 * (B_p + B_m) - B_c).abs()
            u_rad_tot = u_g_cur.abs().sum() + u_err + phys.delta
            rem_nl = tau * (dJ_est @ r_box + dB_est * u_rad_tot) + (0.25 * tau * tau * phys.delta) * (J_c @ B_c).abs()

            extra_cols = [
                (D2 * u_err).unsqueeze(1),
                (D2 * phys.delta).unsqueeze(1),
                torch_mod.diag(rem_nl),
            ]
            G = torch_mod.cat([G_prop, *extra_cols], dim=1)
            c = c_next

        G = _girard_reduce_torch(torch_mod, G, max_gens=max_gens)
        steps_survived = k + 1

        rad_vec = G.abs().sum(dim=1)
        x_ub = c[0].abs() + rad_vec[0]
        x_ub_val = float(x_ub.detach().item())
        peak_x_val = max(peak_x_val, x_ub_val)
        if x_ub_val > phys.x_max:
            hit_wall_flag = True
        loss_wall = loss_wall + torch_mod.relu(x_ub - 0.88 * phys.x_max).pow(2)

        # Lyapunov upper bound in arrival window
        if k >= tail_start:
            th_w = torch_mod.atan2(torch_mod.sin(c[2]), torch_mod.cos(c[2]))
            cw = torch_mod.stack([c[0], c[1], th_w, c[3]])
            Pc = P_norm @ cw
            PG = P_norm @ G
            v_ub = (cw * Pc).sum() + 2.0 * (G.T @ Pc).abs().sum() + (G.T @ PG).abs().sum()
            v_window.append(v_ub)

        # Numerical stability guard: halt rollout cleanly if tube explodes mid-swing
        if float(rad_vec.max().detach().item()) > 6.5 or not bool(torch_mod.isfinite(c).all().item()):
            blew_up = True
            break

    if v_window and not blew_up:
        v_stack = torch_mod.stack(v_window)
        log_v = torch_mod.log1p(torch_mod.clamp(v_stack, min=0.0))
        beta = 6.0
        soft_min_log = -torch_mod.logsumexp(-beta * log_v, dim=0) / beta
        min_v_t = v_stack.min()
        # Hinge pushes min_v_ub strictly below 0.82 * 107,374 (leaving room for strict outward rounding)
        loss_v = 0.6 * soft_min_log + 0.4 * torch_mod.log1p(min_v_t) + 2.5 * torch_mod.relu(min_v_t - 0.82).pow(2)
        min_v_norm = float(min_v_t.detach().item())
    else:
        # Smooth survival + radius contraction loss so gradients recover from early blowup
        rad_end = G.abs().sum(dim=1)
        th_w = torch_mod.atan2(torch_mod.sin(c[2]), torch_mod.cos(c[2]))
        cw = torch_mod.stack([c[0], c[1], th_w, c[3]])
        v_center = (cw * (P_norm @ cw)).sum()
        unreached_frac = float(horizon - steps_survived) / float(max(1, horizon))
        loss_v = (
            torch_mod.log1p(torch_mod.clamp(v_center, min=0.0))
            + 2.0 * torch_mod.log1p(rad_end.sum())
            + 4.0 * unreached_frac
        )
        min_v_norm = math.inf

    inv_steps = 1.0 / float(max(1, steps_survived))
    total_loss = (
        loss_v
        + 6.0 * (loss_wall * inv_steps)
        + 4.0 * (loss_stab * inv_steps)
        + 0.25 * (loss_slope * inv_steps)
        + 8.0 * (loss_u_err * inv_steps)
    )
    return {
        "loss": total_loss,
        "min_v_norm": min_v_norm,
        "peak_abs_x": peak_x_val,
        "hit_wall": hit_wall_flag,
        "blew_up": blew_up,
        "steps_survived": steps_survived,
    }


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

    W_params: List[Any] = []
    b_params: List[Any] = []
    for li, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
        w = torch_mod.randn((d_out, d_in), device=dev, dtype=torch_mod.float32) * math.sqrt(2.0 / d_in)
        b = torch_mod.zeros((d_out,), device=dev, dtype=torch_mod.float32)
        if li == 0 and tvlqr_teacher is not None:
            with torch_mod.no_grad():
                if input_mode == "trig5_time":
                    w[:, 5] *= 5.0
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

    P_norm = torch_mod.tensor(cs1.LEAN_CONTRACT.p_mat, device=dev, dtype=torch_mod.float32) / float(cs1.LEAN_CONTRACT.cartpole_c)

    # Prepare TV-LQR tube supervision dataset for Phase 1 warmup + gentle Phase 2 anchor
    has_teacher = tvlqr_teacher is not None
    if tvlqr_teacher is not None:
        H_t = len(tvlqr_teacher.u_nom)
        t_start = cs1._detect_prewindup_loop_start(tvlqr_teacher) if input_mode == "trig5" else 0
        ds = cs1.generate_tvlqr_tube_dataset(tvlqr_teacher, phys, seed=seed + 31, t_start=t_start)
        ref_rads = list(ds["ref_rads"])
        S_data = torch_mod.tensor(ds["states"], device=dev, dtype=torch_mod.float32)
        T_data = torch_mod.tensor(ds["t_norms"], device=dev, dtype=torch_mod.float32).unsqueeze(-1)
        Uc_data = torch_mod.tensor(ds["u_clamped"], device=dev, dtype=torch_mod.float32)
        Ur_data = torch_mod.tensor(ds["u_raw"], device=dev, dtype=torch_mod.float32)
        K_data = torch_mod.tensor(ds["gains_k"], device=dev, dtype=torch_mod.float32)
        W_data = torch_mod.tensor(ds["weights"], device=dev, dtype=torch_mod.float32)

        S_nom_t = torch_mod.tensor(tvlqr_teacher.s_nom[t_start:H_t], device=dev, dtype=torch_mod.float32)
        T_nom_t = torch_mod.tensor(
            [float(t) / float(max(1, H_t)) for t in range(t_start, H_t)], device=dev, dtype=torch_mod.float32
        ).unsqueeze(-1)
        U_nom_t = torch_mod.tensor(tvlqr_teacher.u_nom[t_start:H_t], device=dev, dtype=torch_mod.float32)
        K_nom_t = torch_mod.tensor(tvlqr_teacher.gains_K[t_start:H_t], device=dev, dtype=torch_mod.float32)
        R_nom_t = torch_mod.tensor(ref_rads[t_start:H_t], device=dev, dtype=torch_mod.float32)
        K_nom_n2 = torch_mod.sum(K_nom_t ** 2, dim=-1) + 4.0
    else:
        S_data = T_data = Uc_data = Ur_data = K_data = W_data = None
        S_nom_t = T_nom_t = U_nom_t = K_nom_t = R_nom_t = K_nom_n2 = None

    tube_steps = sum(stage_steps)
    total_steps = warmup_steps + tube_steps
    opt = torch_mod.optim.Adam(W_params + b_params, lr=8e-3 if warmup_steps > 0 else 1.2e-3)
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

    def _cosine_lr(i: int, span: int, hi: float, lo: float) -> float:
        if span <= 1:
            return lo
        frac = min(1.0, max(0.0, float(i) / float(span - 1)))
        return lo + 0.5 * (hi - lo) * (1.0 + math.cos(math.pi * frac))

    def _set_lr(val: float) -> None:
        for pg in opt.param_groups:
            pg["lr"] = val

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
        if step == warmup_steps and tube_steps > 0:
            # Transition cleanly into Phase 2 on the exact step-warmup_steps weights with fresh Adam moments
            opt = torch_mod.optim.Adam(W_params + b_params, lr=1.2e-3)

        opt.zero_grad()
        if step < warmup_steps and has_teacher:
            phase_name = "warmup"
            r_cur_val = curriculum_radii[0]
            _set_lr(_cosine_lr(step, warmup_steps, 8e-3, 3e-4))
            use_ste = step >= int(warmup_steps * 0.72)
            r_sc = 0.30 if step < int(warmup_steps * 0.35) else 0.65
            u_c_dz, J_eff, u_err_dz = cs1._exact_deepz_batch_torch(
                torch_mod, W_params, b_params, S_nom_t, T_nom_t, R_nom_t * r_sc, input_mode, use_ste=use_ste
            )
            loss_nom_u = torch_mod.mean((u_c_dz - U_nom_t) ** 2)
            loss_nom_j = torch_mod.mean(torch_mod.sum((J_eff + K_nom_t) ** 2, dim=-1) / K_nom_n2)
            loss_err = (
                torch_mod.mean(u_err_dz ** 2)
                + 0.3 * torch_mod.mean(u_err_dz)
                + 25.0 * torch_mod.mean(torch_mod.relu(u_err_dz - 0.002) ** 2)
            )
            idx = torch_mod.randint(0, S_data.shape[0], (bsz_bc,), device=dev)
            sb, tb, uc, ur, wb = S_data[idx], T_data[idx], Uc_data[idx], Ur_data[idx], W_data[idx]
            u_raw = forward_raw(sb, tb, use_ste=use_ste)
            unsat = (ur.abs() < 0.98 * phys.u_max).float()
            sat = 1.0 - unsat
            sgn_u = torch_mod.sign(uc)
            loss_val_b = torch_mod.mean(wb * (
                unsat * (u_raw - ur) ** 2
                + sat * (torch_mod.relu(phys.u_max + 0.04 - sgn_u * u_raw) ** 2)
            ))
            loss_l1 = sum(w.abs().mean() for w in W_params) / len(W_params)
            loss = 10.0 * loss_nom_u + 1.8 * loss_nom_j + 6.0 * loss_err + 0.6 * loss_val_b + 0.002 * loss_l1
        else:
            phase_name = "tubemax"
            t_idx = max(0, step - warmup_steps)
            st_idx = _stage_index_for_tube_step(t_idx, stage_steps)
            r_stage = curriculum_radii[min(st_idx, len(curriculum_radii) - 1)]
            # Anchor radius tracks strictly the training-loss surrogate (never verifier probes!)
            r_anchor = min(r_stage, curr.current_radius)
            r_cur_val = r_stage
            _set_lr(_cosine_lr(t_idx, max(1, tube_steps), 1.2e-3, 1e-4))
            use_ste = True

            roll_anchor = _diff_deepz_tube_rollout_torch(
                torch_mod, W_params, b_params, phys, P_norm,
                r_init=r_anchor, horizon=horizon, input_mode=input_mode,
                use_ste=use_ste, n_sub=2, max_gens=32,
            )
            if r_stage > r_anchor + 1e-9:
                roll_stage = _diff_deepz_tube_rollout_torch(
                    torch_mod, W_params, b_params, phys, P_norm,
                    r_init=r_stage, horizon=horizon, input_mode=input_mode,
                    use_ste=use_ste, n_sub=2, max_gens=32,
                )
                loss = 0.55 * roll_anchor["loss"] + 0.45 * roll_stage["loss"]
                curr.update_surrogate(roll_anchor["min_v_norm"], roll_anchor["hit_wall"])
            else:
                loss = roll_anchor["loss"]
                curr.update_surrogate(roll_anchor["min_v_norm"], roll_anchor["hit_wall"])

            if has_teacher and S_nom_t is not None:
                u_c_dz, J_eff, u_err_dz = cs1._exact_deepz_batch_torch(
                    torch_mod, W_params, b_params, S_nom_t, T_nom_t, R_nom_t * 0.55, input_mode, use_ste=use_ste
                )
                anchor_loss = (
                    0.35 * torch_mod.mean((u_c_dz - U_nom_t) ** 2)
                    + 0.20 * torch_mod.mean(torch_mod.sum((J_eff + K_nom_t) ** 2, dim=-1) / K_nom_n2)
                    + 1.50 * torch_mod.mean(u_err_dz ** 2 + 0.2 * u_err_dz)
                )
                loss = loss + (0.30 if input_mode == "trig5_time" else 0.15) * anchor_loss

        loss.backward()
        torch_mod.nn.utils.clip_grad_norm_(W_params + b_params, 2.5 if phase_name == "tubemax" else 5.0)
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
