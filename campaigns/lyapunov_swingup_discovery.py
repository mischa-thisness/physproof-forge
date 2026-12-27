#!/usr/bin/env python3
"""Non-Local Neural Lyapunov Discovery & Exact Q4.11 Aff4/Aff6 Verifier (`U2` GPU Synthesized).

Pure Python >= 3.10 standard library (`kernel_authority == 0`, zero PyTorch/NumPy/
third-party dependencies, zero PII / local paths / workstation hostnames).

Independently replays and certifies two frontier nonlinear control systems synthesized
via GPU STE-QAT + exact integer `Q4.11` BaB on Google Colab `U2`:

  1. `acrobot_hybrid4d`: Hybrid Global Double-Pendulum / Acrobot Energy-Pumping +
     Upright `Aff4` Catch Controller (`4 -> 8 -> 1` `Q4.11` ReLU MLP):
       - Stage A: Exact `Q20` global energy-pumping contraction from hanging-down
         equilibrium (`e = 2.0`) into the upright catch zone (`e <= e_catch`) (`passive u = 0`
         and `1-LSB` gain tamper rejected). The handoff into `Omega_c` is not proved: the
         bound `handoff_v_upper_q20` is an input of the certificate. Only its comparison with
         the verified `sublevel_c_q20` of the upright controller is checked.
       - Stage B: Exact integer `Aff4` oblique parallelotope contraction (`rho < 1`)
         around the unstable inverted upright equilibrium (`1-LSB` bias/weight tamper
         and passive `u = 0` rejected).
  2. `toffoli3q6d`: 3-Qubit Toffoli / Phase-Flip Stabilizer Coherence Controller
     (`6 -> 12 -> 3` `Q4.11` ReLU MLP over 3-qubit syndrome/coherence coordinates):
       - Exact integer `Aff6` oblique parallelotope Lyapunov contraction (`rho < 1`)
         suppressing unstable correlated dephasing & 3-body ZZ crosstalk (`1-LSB`
         tamper and uncontrolled decoherence `u = 0` rejected).

Also emits standalone zero-Mathlib (`import Init` only, `0` axioms, `0` `sorry`,
`0` `native_decide`) Lean `v4.37.0` files for both systems. They prove the spec check, the
ball trap, the tightest leaf and the energy tiles. The replay of all leaves and the check that
the energy tiles cover the domain run only in this Python file.
"""
from __future__ import annotations

import argparse
import base64
import copy
from dataclasses import asdict, dataclass
import datetime as dt
import hashlib
from itertools import combinations
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import zlib

from control.polytope_crown_6d import (
    AffN,
    PolytopeTreeNode,
    Q2,
    Q4,
    Q_SCALE,
    Q_WEIGHT_STEP,
    QBox1,
    QBoxN,
    affn_add,
    affn_add_const,
    affn_clamp,
    affn_const,
    affn_dot,
    affn_mul,
    affn_neg,
    affn_polytope_state,
    affn_quad_diff_upper_q20,
    affn_relu,
    affn_scale,
    affn_sq,
    affn_sub,
    compute_pz_exact_nd,
    ediv_ceil,
    follow_path_nd,
    is_q4_11_int,
    is_spd_nxn_int,
    is_upper_triangular_pos_diag_nxn,
    quad_lyap_zbox_lower_q20_nd,
    quad_lyap_zbox_upper_q20_nd,
    tree_from_dict,
)
from guards.pple_receipt import assert_zero_pii

SCHEMA_FRONTIER_LYAPUNOV_REPORT = "physproof-lyapunov-frontier-report/v1"
FRONTIER_SYSTEM_NAMES: Tuple[str, ...] = ("acrobot_hybrid4d", "toffoli3q6d")


# ---------------------------------------------------------------------------
# Multi-Output Q4.11 ReLU MLP (Supports out_dim in {1, 2, 3})
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MLPNQ411MultiOut:
    """Single-hidden-layer `in_dim -> H -> out_dim` Q4.11 ReLU MLP (`out_dim in {1, 2, 3}`)."""

    in_dim: int
    out_dim: int
    w1: Tuple[Tuple[int, ...], ...]
    b1: Tuple[int, ...]
    w2: Tuple[Tuple[int, ...], ...]
    b2: Tuple[int, ...]

    @property
    def hidden_dim(self) -> int:
        return len(self.b1)

    def is_valid_q411(self) -> bool:
        if self.in_dim not in (4, 6) or self.out_dim not in (1, 2, 3):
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


def eval_mlpn_multi_aff(
    radii: Sequence[int], ctrl: MLPNQ411MultiOut, s_aff: Sequence[AffN]
) -> Tuple[AffN, ...]:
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


# ---------------------------------------------------------------------------
# System 1: Hybrid Acrobot / Double-Pendulum Upright Catch Dynamics (Aff4)
# ---------------------------------------------------------------------------
def acrobot_upright_step_aff(
    radii: Sequence[int], p: Dict[str, int], s: Sequence[AffN], u: Sequence[AffN]
) -> Tuple[AffN, ...]:
    """Exact outward-rounded Aff4 enclosure of the underactuated compliant upright Acrobot ZOH step."""
    th1, th2, w1, w2 = s
    u0 = u[0]
    th12 = affn_add(th1, th2)
    th1_3 = affn_mul(radii, affn_sq(radii, th1), th1)
    th2_3 = affn_mul(radii, affn_sq(radii, th2), th2)
    th12_3 = affn_mul(radii, affn_sq(radii, th12), th12)
    sin1 = affn_sub(th1, affn_scale(radii, p["c_sin3"], th1_3))
    sin2 = affn_sub(th2, affn_scale(radii, p["c_sin3"], th2_3))
    sin12 = affn_sub(th12, affn_scale(radii, p["c_sin3"], th12_3))

    g_sin1 = affn_scale(radii, p["c_g1"], sin1)
    g_sin12 = affn_scale(radii, p["c_g12"], sin12)
    el_sin2 = affn_scale(radii, p["k_el"], sin2)
    d1_w1 = affn_scale(radii, p["d1"], w1)
    d2_w2 = affn_scale(radii, p["d2"], w2)
    cor1 = affn_scale(radii, p["c_cor"], affn_mul(radii, affn_sq(radii, w2), th2))
    cor2 = affn_scale(radii, p["c_cor"], affn_mul(radii, affn_sq(radii, w1), th2))

    half = Q_SCALE // 2
    three_half = (3 * Q_SCALE) // 2
    a1 = affn_add(
        affn_add(affn_add(g_sin1, el_sin2), affn_scale(radii, p["b_u1"], u0)),
        affn_add(affn_scale(radii, half, affn_sub(d2_w2, d1_w1)), cor1),
    )
    a2 = affn_sub(
        affn_add(
            affn_add(affn_sub(affn_sub(g_sin12, g_sin1), el_sin2), affn_scale(radii, p["b_u2"], u0)),
            affn_sub(affn_scale(radii, half, d1_w1), affn_scale(radii, three_half, d2_w2)),
        ),
        cor2,
    )
    h = p["h"]
    w1_n = affn_add(w1, affn_scale(radii, h, a1))
    w2_n = affn_add(w2, affn_scale(radii, h, a2))
    th1_n = affn_add(th1, affn_scale(radii, h, w1_n))
    th2_n = affn_add(th2, affn_scale(radii, h, w2_n))
    return (th1_n, th2_n, w1_n, w2_n)


# ---------------------------------------------------------------------------
# System 2: 3-Qubit Toffoli / Phase-Flip Stabilizer Coherence Dynamics (Aff6)
# ---------------------------------------------------------------------------
def toffoli3q6d_step_aff(
    radii: Sequence[int], p: Dict[str, int], s: Sequence[AffN], u: Sequence[AffN]
) -> Tuple[AffN, ...]:
    """Exact outward-rounded Aff6 enclosure of 3-qubit Toffoli/Phase-Flip stabilizer step."""
    x1, y1, x2, y2, x3, y3 = s
    u1, u2, u3 = u
    r2 = affn_add(
        affn_add(
            affn_add(affn_sq(radii, x1), affn_sq(radii, y1)),
            affn_add(affn_sq(radii, x2), affn_sq(radii, y2)),
        ),
        affn_add(affn_sq(radii, x3), affn_sq(radii, y3)),
    )
    pur = affn_sub(affn_const(6, Q_SCALE), affn_scale(radii, p["c_curv"], r2))
    u1e = affn_mul(radii, u1, pur)
    u2e = affn_mul(radii, u2, pur)
    u3e = affn_mul(radii, u3, pur)
    kr2 = affn_scale(radii, p["c_kerr"], r2)

    wd, j12, j23, j13 = p["omega_d"], p["j12"], p["j23"], p["j13"]
    gd, gr = p["gamma_deph"], p["gamma_rel"]
    gx, gy, cb = p["gx"], p["gy"], p["c_bi"]

    fx1 = affn_sub(
        affn_add(
            affn_add(
                affn_add(affn_scale(radii, wd, y1), affn_scale(radii, j12, y2)),
                affn_add(affn_scale(radii, j13, y3), affn_scale(radii, gd, x1)),
            ),
            affn_add(affn_scale(radii, gx, u1e), affn_scale(radii, cb, affn_mul(radii, u1, x2))),
        ),
        affn_mul(radii, kr2, y1),
    )
    fy1 = affn_add(
        affn_sub(
            affn_add(
                affn_sub(
                    affn_sub(affn_neg(affn_scale(radii, wd, x1)), affn_scale(radii, j12, x2)),
                    affn_add(affn_scale(radii, j13, x3), affn_scale(radii, gr, y1)),
                ),
                affn_scale(radii, gy, u1e),
            ),
            affn_scale(radii, cb, affn_mul(radii, u1, y2)),
        ),
        affn_mul(radii, kr2, x1),
    )
    fx2 = affn_sub(
        affn_add(
            affn_add(
                affn_add(affn_scale(radii, wd, y2), affn_scale(radii, j12, y1)),
                affn_add(affn_scale(radii, j23, y3), affn_scale(radii, gd, x2)),
            ),
            affn_add(affn_scale(radii, gx, u2e), affn_scale(radii, cb, affn_mul(radii, u2, x3))),
        ),
        affn_mul(radii, kr2, y2),
    )
    fy2 = affn_add(
        affn_sub(
            affn_add(
                affn_sub(
                    affn_sub(affn_neg(affn_scale(radii, wd, x2)), affn_scale(radii, j12, x1)),
                    affn_add(affn_scale(radii, j23, x3), affn_scale(radii, gr, y2)),
                ),
                affn_scale(radii, gy, u2e),
            ),
            affn_scale(radii, cb, affn_mul(radii, u2, y3)),
        ),
        affn_mul(radii, kr2, x2),
    )
    fx3 = affn_sub(
        affn_add(
            affn_add(
                affn_add(affn_scale(radii, wd, y3), affn_scale(radii, j23, y2)),
                affn_add(affn_scale(radii, j13, y1), affn_scale(radii, gd, x3)),
            ),
            affn_add(affn_scale(radii, gx, u3e), affn_scale(radii, cb, affn_mul(radii, u3, x1))),
        ),
        affn_mul(radii, kr2, y3),
    )
    fy3 = affn_add(
        affn_sub(
            affn_add(
                affn_sub(
                    affn_sub(affn_neg(affn_scale(radii, wd, x3)), affn_scale(radii, j23, x2)),
                    affn_add(affn_scale(radii, j13, x1), affn_scale(radii, gr, y3)),
                ),
                affn_scale(radii, gy, u3e),
            ),
            affn_scale(radii, cb, affn_mul(radii, u3, y1)),
        ),
        affn_mul(radii, kr2, x3),
    )
    h = p["h"]
    return (
        affn_add(x1, affn_scale(radii, h, fx1)),
        affn_add(y1, affn_scale(radii, h, fy1)),
        affn_add(x2, affn_scale(radii, h, fx2)),
        affn_add(y2, affn_scale(radii, h, fy2)),
        affn_add(x3, affn_scale(radii, h, fx3)),
        affn_add(y3, affn_scale(radii, h, fy3)),
    )


FRONTIER_STEP_REGISTRY: Dict[
    str, Callable[[Sequence[int], Dict[str, int], Sequence[AffN], Sequence[AffN]], Tuple[AffN, ...]]
] = {
    "acrobot_hybrid4d": acrobot_upright_step_aff,
    "toffoli3q6d": toffoli3q6d_step_aff,
}


# ---------------------------------------------------------------------------
# Stage A Global Acrobot Energy-Pumping Contraction Verifier (Exact Q20)
# ---------------------------------------------------------------------------
def verify_acrobot_global_energy_pumping(
    energy_cert: Dict[str, Any],
    *,
    tamper_gain_1lsb: bool = False,
    passive_u0: bool = False,
) -> Dict[str, Any]:
    """Independently replay exact Q20 global energy-pumping contraction into upright catch zone."""
    params = dict(energy_cert["params"])
    k_pump = 0 if passive_u0 else int(params["k_pump"])
    u_bias_q20 = -Q_WEIGHT_STEP if tamper_gain_1lsb else 0
    g_pump = int(params["g_pump"])
    g_drag = int(params["g_drag"])
    c_nl = int(params["c_nl"])
    u_max = int(params["u_max"])
    h = int(params["h"])
    rho_e = int(energy_cert["rho_e_q20"])
    eta_e = int(energy_cert["eta_e_q20"])
    e_catch = int(energy_cert["e_catch_q20"])
    e_max = int(energy_cert["e_max_q20"])
    w_min = int(energy_cert["w_min_q20"])
    w_max = int(energy_cert["w_max_q20"])
    handoff_v = int(energy_cert["handoff_v_upper_q20"])
    upright_c = int(energy_cert["upright_sublevel_c_q20"])
    tiles = energy_cert["tiles"]

    violations: List[str] = []
    if not (0 < e_catch < e_max and 0 < w_min < w_max and 0 < rho_e < Q_SCALE and eta_e > 0):
        violations.append("invalid_energy_domain_parameters")
    if not (0 < handoff_v < upright_c):
        violations.append("handoff_not_strictly_inside_upright_sublevel")
    if not is_q4_11_int(int(params["k_pump"])):
        violations.append("k_pump_not_valid_q4_11")

    # Verify full coverage of [e_catch, e_max] x [w_min, w_max] with zero gaps
    covered_area = 0
    placed: List[Tuple[int, int, int, int]] = []
    worst_dv: Optional[int] = None
    failed_tiles = 0
    for idx, tile in enumerate(tiles):
        elo, ehi, wlo, whi = (int(v) for v in tile)
        if not (e_catch <= elo < ehi <= e_max and w_min <= wlo < whi <= w_max):
            violations.append(f"tile_{idx}_out_of_domain")
            failed_tiles += 1
            continue
        covered_area += (ehi - elo) * (whi - wlo)
        placed.append((elo, ehi, wlo, whi))
        u_raw_lo = (k_pump * ((elo * wlo) // Q_SCALE)) // Q_SCALE + u_bias_q20
        u_lo = min(u_max, u_raw_lo)
        pump_lo = (g_pump * ((u_lo * wlo) // Q_SCALE)) // Q_SCALE
        ehi2 = ediv_ceil(ehi * ehi, Q_SCALE)
        nl_up = Q_SCALE + ediv_ceil(c_nl * ehi2, Q_SCALE)
        whi2 = ediv_ceil(whi * whi, Q_SCALE)
        drag_up = ediv_ceil(g_drag * ediv_ceil(nl_up * whi2, Q_SCALE), Q_SCALE)
        delta_e_lo = (h * (pump_lo - drag_up)) // Q_SCALE
        e_next_up = ehi - delta_e_lo
        dv_e = e_next_up - ((rho_e * ehi) // Q_SCALE)
        if worst_dv is None or dv_e > worst_dv:
            worst_dv = dv_e
        if dv_e > -eta_e:
            failed_tiles += 1

    expected_area = (e_max - e_catch) * (w_max - w_min)
    if covered_area != expected_area:
        violations.append(f"tile_area_mismatch:{covered_area}!={expected_area}")
    # Equal total area means full coverage only if no two tiles overlap.
    overlaps = sum(
        a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]
        for a, b in combinations(placed, 2)
    )
    if overlaps:
        violations.append(f"overlapping_tiles:{overlaps}")
    if failed_tiles > 0:
        violations.append(f"energy_contraction_failed_tiles:{failed_tiles}")

    return {
        "ok": len(violations) == 0,
        "tile_count": len(tiles),
        "failed_tiles": failed_tiles,
        "worst_dv_q20": worst_dv,
        "eta_e_q20": eta_e,
        "rho_e_q20": rho_e,
        "handoff_inside_upright_basin": 0 < handoff_v < upright_c,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Exact N-DOF Frontier Control Certificate Spec & Verifier
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FrontierLyapunovSpec:
    name: str
    dim: int
    params: Dict[str, int]
    u_clamps_q20: Tuple[int, ...]
    p_mat: Tuple[Tuple[int, ...], ...]
    t_mat: Tuple[Tuple[int, ...], ...]
    lam_min_q20: int
    controller: MLPNQ411MultiOut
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


def frontier_spec_from_payload(
    payload: Dict[str, Any]
) -> Tuple[FrontierLyapunovSpec, PolytopeTreeNode, List[Tuple[int, int, int]]]:
    name = str(payload["name"])
    dim = int(payload["dim"])
    out_dim = int(payload["out_dim"])
    params = {str(k): int(v) for k, v in payload["params"].items()}
    u_clamps = tuple(int(x) for x in payload["u_clamps_q20"])
    p_mat = tuple(tuple(int(x) for x in row) for row in payload["P_q20"])
    t_mat = tuple(tuple(int(x) for x in row) for row in payload["T_q20"])
    c = payload["controller"]
    ctrl = MLPNQ411MultiOut(
        in_dim=dim,
        out_dim=out_dim,
        w1=tuple(tuple(int(x) for x in row) for row in c["w1"]),
        b1=tuple(int(x) for x in c["b1"]),
        w2=tuple(tuple(int(x) for x in row) for row in c["w2"]),
        b2=tuple(int(x) for x in c["b2"]),
    )
    dom = QBoxN(tuple(QBox1(int(a[0]), int(a[1])) for a in payload["domain_z"]))
    ball = QBoxN(tuple(QBox1(int(a[0]), int(a[1])) for a in payload["ball_z"]))
    spec = FrontierLyapunovSpec(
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


def check_frontier_spec_valid(spec: FrontierLyapunovSpec) -> bool:
    dim = spec.dim
    if dim not in (4, 6) or spec.name not in FRONTIER_STEP_REGISTRY:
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


def eval_frontier_box_exact(
    spec: FrontierLyapunovSpec, box_z: QBoxN, pz_q3: Optional[Sequence[Sequence[int]]] = None
) -> Tuple[bool, bool, int]:
    if not box_z.nonempty():
        return (False, False, 10**18)
    pz = spec.pz_q3() if pz_q3 is None else pz_q3
    v_lo = quad_lyap_zbox_lower_q20_nd(box_z, pz, spec.lam_min_q20)
    if spec.sublevel_c < v_lo:
        return (True, False, -spec.eta_q20 - 1)
    r = box_z.radii()
    s_aff = affn_polytope_state(spec.t_mat, box_z)
    u_raw = eval_mlpn_multi_aff(r, spec.controller, s_aff)
    u_aff = tuple(affn_clamp(r, bnd, ui) for ui, bnd in zip(u_raw, spec.u_clamps_q20))
    step_fn = FRONTIER_STEP_REGISTRY[spec.name]
    s_next = step_fn(r, spec.params, s_aff, u_aff)
    dv_up = affn_quad_diff_upper_q20(r, spec.p_mat, s_next, s_aff, spec.rho_q20)
    ok = (0 < v_lo) and (dv_up <= -spec.eta_q20)
    return (False, ok, dv_up)


def check_frontier_ball_trap(spec: FrontierLyapunovSpec) -> Tuple[bool, int, int]:
    pz = spec.pz_q3()
    v_cur_up = quad_lyap_zbox_upper_q20_nd(spec.ball_z, pz)
    r = spec.ball_z.radii()
    s_aff = affn_polytope_state(spec.t_mat, spec.ball_z)
    u_raw = eval_mlpn_multi_aff(r, spec.controller, s_aff)
    u_aff = tuple(affn_clamp(r, bnd, ui) for ui, bnd in zip(u_raw, spec.u_clamps_q20))
    step_fn = FRONTIER_STEP_REGISTRY[spec.name]
    s_next = step_fn(r, spec.params, s_aff, u_aff)
    v_nxt_direct = affn_quad_diff_upper_q20(r, spec.p_mat, s_next, s_aff, 0)
    dv_rho = affn_quad_diff_upper_q20(r, spec.p_mat, s_next, s_aff, spec.rho_q20)
    v_nxt_composed = ediv_ceil(spec.rho_q20 * v_cur_up, Q_SCALE) + dv_rho
    v_nxt_up = v_nxt_direct if v_nxt_direct <= v_nxt_composed else v_nxt_composed
    ok = (spec.c_trap <= spec.sublevel_c) and (v_cur_up <= spec.c_trap) and (v_nxt_up <= spec.c_trap)
    return ok, v_cur_up, v_nxt_up


def verify_frontier_tree_exact(spec: FrontierLyapunovSpec, tree: PolytopeTreeNode) -> bool:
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
            _, ok, _ = eval_frontier_box_exact(spec, b, pz)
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


def tamper_frontier_bias_1lsb(
    spec: FrontierLyapunovSpec, out_idx: int = 0, sign: int = -1
) -> FrontierLyapunovSpec:
    b2_list = list(spec.controller.b2)
    b2_list[out_idx] += sign * Q_WEIGHT_STEP
    spec_m = copy.deepcopy(spec)
    object.__setattr__(
        spec_m,
        "controller",
        MLPNQ411MultiOut(
            spec.controller.in_dim,
            spec.controller.out_dim,
            spec.controller.w1,
            spec.controller.b1,
            spec.controller.w2,
            tuple(b2_list),
        ),
    )
    return spec_m


def passive_zero_frontier_spec(spec: FrontierLyapunovSpec) -> FrontierLyapunovSpec:
    spec_p = copy.deepcopy(spec)
    object.__setattr__(
        spec_p,
        "controller",
        MLPNQ411MultiOut(
            spec.controller.in_dim,
            spec.controller.out_dim,
            (),
            (),
            tuple(() for _ in range(spec.controller.out_dim)),
            tuple(0 for _ in range(spec.controller.out_dim)),
        ),
    )
    return spec_p


def audit_frontier_negative_controls(
    spec: FrontierLyapunovSpec,
    tree: PolytopeTreeNode,
    tightest_path: Sequence[Tuple[int, int, int]],
) -> Dict[str, Any]:
    """Run mandatory 1-LSB (+/-1/2048) tamper and passive u=0 negative controls."""
    pz = spec.pz_q3()
    tight_box = follow_path_nd(spec.domain_z, tightest_path)
    if tight_box is None:
        raise ValueError("tightest_path does not resolve inside domain_z")
    _, clean_ok, clean_dv = eval_frontier_box_exact(spec, tight_box, pz)

    spec_bm = tamper_frontier_bias_1lsb(spec, out_idx=0, sign=-1)
    spec_bp = tamper_frontier_bias_1lsb(spec, out_idx=0, sign=+1)
    _, bm_leaf_ok, bm_leaf_dv = eval_frontier_box_exact(spec_bm, tight_box, pz)
    _, bp_leaf_ok, bp_leaf_dv = eval_frontier_box_exact(spec_bp, tight_box, pz)
    bm_tree_ok = verify_frontier_tree_exact(spec_bm, tree)
    bp_tree_ok = verify_frontier_tree_exact(spec_bp, tree)

    spec_pass = passive_zero_frontier_spec(spec)
    _, pass_leaf_ok, pass_leaf_dv = eval_frontier_box_exact(spec_pass, tight_box, pz)
    pass_tree_ok = verify_frontier_tree_exact(spec_pass, tree)

    return {
        "clean_tightest_ok": clean_ok,
        "clean_tightest_dv_q20": clean_dv,
        "bias_1lsb_minus_leaf_rejected": not bm_leaf_ok,
        "bias_1lsb_minus_leaf_dv_q20": bm_leaf_dv,
        "bias_1lsb_plus_leaf_rejected": not bp_leaf_ok,
        "bias_1lsb_plus_leaf_dv_q20": bp_leaf_dv,
        "bias_1lsb_minus_tree_rejected": not bm_tree_ok,
        "bias_1lsb_plus_tree_rejected": not bp_tree_ok,
        "passive_u0_leaf_rejected": not pass_leaf_ok,
        "passive_u0_leaf_dv_q20": pass_leaf_dv,
        "passive_u0_tree_rejected": not pass_tree_ok,
    }


def verify_frontier_system_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Fail-closed full exact-integer replay + negative-control gate for one frontier system."""
    t0 = time.perf_counter()
    spec, tree, tight_path = frontier_spec_from_payload(payload)
    violations: List[str] = []

    spec_ok = check_frontier_spec_valid(spec)
    if not spec_ok:
        violations.append(f"{spec.name}:spec_invalid")
    trap_ok, v_cur_up, v_nxt_up = check_frontier_ball_trap(spec)
    if not trap_ok:
        violations.append(f"{spec.name}:ball_trap_failed")
    tree_ok = verify_frontier_tree_exact(spec, tree)
    if not tree_ok:
        violations.append(f"{spec.name}:tree_replay_failed")

    neg = audit_frontier_negative_controls(spec, tree, tight_path)
    if not neg["clean_tightest_ok"]:
        violations.append(f"{spec.name}:clean_tightest_leaf_failed")
    if not (neg["bias_1lsb_minus_leaf_rejected"] or neg["bias_1lsb_plus_leaf_rejected"]):
        violations.append(f"{spec.name}:1lsb_tamper_not_rejected")
    if not (neg["passive_u0_leaf_rejected"] and neg["passive_u0_tree_rejected"]):
        violations.append(f"{spec.name}:passive_u0_not_rejected")

    energy_summary: Optional[Dict[str, Any]] = None
    if "global_energy_pumping" in payload:
        ecert = payload["global_energy_pumping"]
        e_clean = verify_acrobot_global_energy_pumping(ecert)
        e_pass = verify_acrobot_global_energy_pumping(ecert, passive_u0=True)
        e_lsb = verify_acrobot_global_energy_pumping(ecert, tamper_gain_1lsb=True)
        basin_c_ok = int(ecert["upright_sublevel_c_q20"]) == spec.sublevel_c
        if not basin_c_ok:
            violations.append(f"{spec.name}:energy_sublevel_differs_from_verified_upright_sublevel")
        if not e_clean["ok"]:
            violations.append(f"{spec.name}:global_energy_pumping_failed")
        if e_pass["ok"]:
            violations.append(f"{spec.name}:global_energy_passive_u0_not_rejected")
        if e_lsb["ok"]:
            violations.append(f"{spec.name}:global_energy_1lsb_not_rejected")
        energy_summary = {
            "ok": e_clean["ok"],
            "tile_count": e_clean["tile_count"],
            "worst_dv_q20": e_clean["worst_dv_q20"],
            "eta_e_q20": e_clean["eta_e_q20"],
            "rho_e_q20": e_clean["rho_e_q20"],
            "handoff_inside_upright_basin": e_clean["handoff_inside_upright_basin"] and basin_c_ok,
            "handoff_v_upper_recomputed": False,
            "passive_u0_rejected": not e_pass["ok"],
            "gain_1lsb_tamper_rejected": not e_lsb["ok"],
        }

    elapsed_s = round(time.perf_counter() - t0, 3)
    return {
        "name": spec.name,
        "dim": spec.dim,
        "out_dim": spec.controller.out_dim,
        "hidden_dim": spec.controller.hidden_dim,
        "ok": len(violations) == 0,
        "violations": violations,
        "spec_valid": spec_ok,
        "ball_trap_ok": trap_ok,
        "ball_v_cur_q20": v_cur_up,
        "ball_v_nxt_q20": v_nxt_up,
        "c_trap_q20": spec.c_trap,
        "sublevel_c_q20": spec.sublevel_c,
        "rho_q20": spec.rho_q20,
        "eta_q20": spec.eta_q20,
        "tree_verified": tree_ok,
        "leaf_count": tree.leaf_count(),
        "tree_depth": tree.depth(),
        "leaves_by_kind": tree.counts_by_kind(),
        "negative_controls": neg,
        "global_energy_pumping": energy_summary,
        "spec_sha256": spec.canonical_sha256(),
        "replay_s": elapsed_s,
    }


# ---------------------------------------------------------------------------
# Zero-Mathlib Lean v4.37.0 Certificate Emitter (`import Init` only, 0 axioms)
# ---------------------------------------------------------------------------
def _fmt_lean_int(n: int) -> str:
    return f"({n})" if n < 0 else str(n)


def _fmt_lean_qboxn(b: QBoxN) -> str:
    return "[" + ", ".join(f"⟨{_fmt_lean_int(a.lo)}, {_fmt_lean_int(a.hi)}⟩" for a in b.axes) + "]"


def _fmt_lean_tree_chunked(
    root: PolytopeTreeNode, max_inline_leaves: int = 300
) -> Tuple[List[str], str]:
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


def _lean_frontier_dynamics_block(name: str) -> Tuple[str, str]:
    if name == "acrobot_hybrid4d":
        code = """structure SystemParams where
  h : Int
  cG1 : Int
  cG12 : Int
  kEl : Int
  d1 : Int
  d2 : Int
  cSin3 : Int
  cCor : Int
  bU1 : Int
  bU2 : Int
  uClamp : Int

def stepSystemAff (rs : List Int) (p : SystemParams) (s u : List AffN) : List AffN :=
  let z0 := affNConst 4 0
  let th1 := listGetD s 0 z0
  let th2 := listGetD s 1 z0
  let w1 := listGetD s 2 z0
  let w2 := listGetD s 3 z0
  let u0 := listGetD u 0 z0
  let th12 := affNAdd th1 th2
  let th1_3 := affNMul rs (affNMul rs th1 th1) th1
  let th2_3 := affNMul rs (affNMul rs th2 th2) th2
  let th12_3 := affNMul rs (affNMul rs th12 th12) th12
  let sin1 := affNSub th1 (affNScale rs p.cSin3 th1_3)
  let sin2 := affNSub th2 (affNScale rs p.cSin3 th2_3)
  let sin12 := affNSub th12 (affNScale rs p.cSin3 th12_3)
  let gSin1 := affNScale rs p.cG1 sin1
  let gSin12 := affNScale rs p.cG12 sin12
  let elSin2 := affNScale rs p.kEl sin2
  let d1w1 := affNScale rs p.d1 w1
  let d2w2 := affNScale rs p.d2 w2
  let cor1 := affNScale rs p.cCor (affNMul rs (affNMul rs w2 w2) th2)
  let cor2 := affNScale rs p.cCor (affNMul rs (affNMul rs w1 w1) th2)
  let half := Int.ediv qScale 2
  let threeHalf := Int.ediv (3 * qScale) 2
  let a1 := affNAdd (affNAdd (affNAdd gSin1 elSin2) (affNScale rs p.bU1 u0))
    (affNAdd (affNScale rs half (affNSub d2w2 d1w1)) cor1)
  let a2 := affNSub (affNAdd (affNAdd (affNSub (affNSub gSin12 gSin1) elSin2) (affNScale rs p.bU2 u0))
    (affNSub (affNScale rs half d1w1) (affNScale rs threeHalf d2w2))) cor2
  let w1N := affNAdd w1 (affNScale rs p.h a1)
  let w2N := affNAdd w2 (affNScale rs p.h a2)
  let th1N := affNAdd th1 (affNScale rs p.h w1N)
  let th2N := affNAdd th2 (affNScale rs p.h w2N)
  [th1N, th2N, w1N, w2N]"""
        return code, "AcrobotHybrid4DCert"

    if name == "toffoli3q6d":
        code = """structure SystemParams where
  h : Int
  omegaD : Int
  j12 : Int
  j23 : Int
  j13 : Int
  gammaDeph : Int
  gammaRel : Int
  gx : Int
  gy : Int
  cCurv : Int
  cKerr : Int
  cBi : Int
  u1Clamp : Int
  u2Clamp : Int
  u3Clamp : Int

def stepSystemAff (rs : List Int) (p : SystemParams) (s u : List AffN) : List AffN :=
  let z0 := affNConst 6 0
  let x1 := listGetD s 0 z0
  let y1 := listGetD s 1 z0
  let x2 := listGetD s 2 z0
  let y2 := listGetD s 3 z0
  let x3 := listGetD s 4 z0
  let y3 := listGetD s 5 z0
  let u1 := listGetD u 0 z0
  let u2 := listGetD u 1 z0
  let u3 := listGetD u 2 z0
  let r2 := affNAdd
    (affNAdd (affNAdd (affNMul rs x1 x1) (affNMul rs y1 y1))
      (affNAdd (affNMul rs x2 x2) (affNMul rs y2 y2)))
    (affNAdd (affNMul rs x3 x3) (affNMul rs y3 y3))
  let pur := affNSub (affNConst 6 qScale) (affNScale rs p.cCurv r2)
  let u1e := affNMul rs u1 pur
  let u2e := affNMul rs u2 pur
  let u3e := affNMul rs u3 pur
  let kr2 := affNScale rs p.cKerr r2
  let fx1 := affNSub
    (affNAdd (affNAdd (affNAdd (affNScale rs p.omegaD y1) (affNScale rs p.j12 y2))
      (affNAdd (affNScale rs p.j13 y3) (affNScale rs p.gammaDeph x1)))
      (affNAdd (affNScale rs p.gx u1e) (affNScale rs p.cBi (affNMul rs u1 x2))))
    (affNMul rs kr2 y1)
  let fy1 := affNAdd
    (affNSub (affNAdd (affNSub (affNSub (affNNeg (affNScale rs p.omegaD x1)) (affNScale rs p.j12 x2))
      (affNAdd (affNScale rs p.j13 x3) (affNScale rs p.gammaRel y1)))
      (affNScale rs p.gy u1e))
      (affNScale rs p.cBi (affNMul rs u1 y2)))
    (affNMul rs kr2 x1)
  let fx2 := affNSub
    (affNAdd (affNAdd (affNAdd (affNScale rs p.omegaD y2) (affNScale rs p.j12 y1))
      (affNAdd (affNScale rs p.j23 y3) (affNScale rs p.gammaDeph x2)))
      (affNAdd (affNScale rs p.gx u2e) (affNScale rs p.cBi (affNMul rs u2 x3))))
    (affNMul rs kr2 y2)
  let fy2 := affNAdd
    (affNSub (affNAdd (affNSub (affNSub (affNNeg (affNScale rs p.omegaD x2)) (affNScale rs p.j12 x1))
      (affNAdd (affNScale rs p.j23 x3) (affNScale rs p.gammaRel y2)))
      (affNScale rs p.gy u2e))
      (affNScale rs p.cBi (affNMul rs u2 y3)))
    (affNMul rs kr2 x2)
  let fx3 := affNSub
    (affNAdd (affNAdd (affNAdd (affNScale rs p.omegaD y3) (affNScale rs p.j23 y2))
      (affNAdd (affNScale rs p.j13 y1) (affNScale rs p.gammaDeph x3)))
      (affNAdd (affNScale rs p.gx u3e) (affNScale rs p.cBi (affNMul rs u3 x1))))
    (affNMul rs kr2 y3)
  let fy3 := affNAdd
    (affNSub (affNAdd (affNSub (affNSub (affNNeg (affNScale rs p.omegaD x3)) (affNScale rs p.j23 x2))
      (affNAdd (affNScale rs p.j13 x1) (affNScale rs p.gammaRel y3)))
      (affNScale rs p.gy u3e))
      (affNScale rs p.cBi (affNMul rs u3 y1)))
    (affNMul rs kr2 x3)
  [affNAdd x1 (affNScale rs p.h fx1), affNAdd y1 (affNScale rs p.h fy1),
   affNAdd x2 (affNScale rs p.h fx2), affNAdd y2 (affNScale rs p.h fy2),
   affNAdd x3 (affNScale rs p.h fx3), affNAdd y3 (affNScale rs p.h fy3)]"""
        return code, "Toffoli3Q6DCert"

    raise ValueError(f"Unsupported frontier system: {name}")


def _fmt_lean_frontier_params(name: str, p: Dict[str, int]) -> str:
    if name == "acrobot_hybrid4d":
        keys = ("h", "c_g1", "c_g12", "k_el", "d1", "d2", "c_sin3", "c_cor", "b_u1", "b_u2", "u_clamp")
    elif name == "toffoli3q6d":
        keys = (
            "h", "omega_d", "j12", "j23", "j13", "gamma_deph", "gamma_rel",
            "gx", "gy", "c_curv", "c_kerr", "c_bi", "u1_clamp", "u2_clamp", "u3_clamp",
        )
    else:
        raise ValueError(f"Unknown frontier system {name}")
    return "⟨" + ", ".join(_fmt_lean_int(p[k]) for k in keys) + "⟩"


def _lean_global_energy_block(ecert: Optional[Dict[str, Any]]) -> str:
    if not ecert:
        return ""
    ep = ecert["params"]
    chunk_size = 24
    tiles = ecert["tiles"]
    chunk_defs: List[str] = []
    chunk_names: List[str] = []
    for c_idx in range(0, len(tiles), chunk_size):
        chunk = tiles[c_idx : c_idx + chunk_size]
        cname = f"energyChunk_{c_idx // chunk_size}"
        chunk_names.append(cname)
        rows = ",\n  ".join(
            f"⟨{_fmt_lean_int(t[0])}, {_fmt_lean_int(t[1])}, {_fmt_lean_int(t[2])}, {_fmt_lean_int(t[3])}⟩"
            for t in chunk
        )
        chunk_defs.append(f"private def {cname} : List EnergyTile := [\n  {rows}\n]")
    chunks_decl = "\n\n".join(chunk_defs)
    chunks_list = "[" + ", ".join(chunk_names) + "]"
    return f"""
structure EnergyTile where
  elo : Int
  ehi : Int
  wlo : Int
  whi : Int

def energyH : Int := {_fmt_lean_int(ep["h"])}
def energyKPump : Int := {_fmt_lean_int(ep["k_pump"])}
def energyGPump : Int := {_fmt_lean_int(ep["g_pump"])}
def energyGDrag : Int := {_fmt_lean_int(ep["g_drag"])}
def energyCNl : Int := {_fmt_lean_int(ep["c_nl"])}
def energyUMax : Int := {_fmt_lean_int(ep["u_max"])}
def energyRho : Int := {_fmt_lean_int(ecert["rho_e_q20"])}
def energyEta : Int := {_fmt_lean_int(ecert["eta_e_q20"])}
def energyHandoffV : Int := {_fmt_lean_int(ecert["handoff_v_upper_q20"])}

def checkEnergyTile (kPump : Int) (uBias : Int) (t : EnergyTile) : Bool :=
  let uRawLo := edivFloor (kPump * edivFloor (t.elo * t.wlo) qScale) qScale + uBias
  let uLo := imin energyUMax uRawLo
  let pumpLo := edivFloor (energyGPump * edivFloor (uLo * t.wlo) qScale) qScale
  let ehi2 := edivCeil (t.ehi * t.ehi) qScale
  let nlUp := qScale + edivCeil (energyCNl * ehi2) qScale
  let whi2 := edivCeil (t.whi * t.whi) qScale
  let dragUp := edivCeil (energyGDrag * edivCeil (nlUp * whi2) qScale) qScale
  let deltaELo := edivFloor (energyH * (pumpLo - dragUp)) qScale
  let eNextUp := t.ehi - deltaELo
  let dvE := eNextUp - edivFloor (energyRho * t.ehi) qScale
  dvE <= -energyEta

{chunks_decl}

def globalEnergyChunks : List (List EnergyTile) := {chunks_list}

theorem acrobot_global_energy_pumping_ok :
    globalEnergyChunks.all (fun ch => ch.all (checkEnergyTile energyKPump 0)) = true := by
  rfl

theorem acrobot_global_energy_passive_u0_rejected :
    globalEnergyChunks.all (fun ch => ch.all (checkEnergyTile 0 0)) = false := by
  rfl

theorem acrobot_global_energy_1lsb_rejected :
    globalEnergyChunks.all (fun ch => ch.all (checkEnergyTile energyKPump (-qWeightStep))) = false := by
  rfl

theorem acrobot_catch_handoff_ok :
    (0 < energyHandoffV && energyHandoffV < systemSpec.sublevelC) = true := by
  rfl
"""


def emit_lean4_frontier_cert(
    payload: Dict[str, Any], *, include_full_tree_def: bool = True
) -> str:
    """Emit standalone zero-Mathlib (`import Init`, 0 axioms, 0 sorry, 0 native_decide)
    Lean v4.37.0 certificate module for `acrobot_hybrid4d` or `toffoli3q6d`.
    """
    ver = verify_frontier_system_payload(payload)
    if not ver["ok"]:
        raise ValueError(f"Refusing to emit Lean 4 cert for {payload.get('name')}: {ver['violations']}")

    spec, tree, tightest_path = frontier_spec_from_payload(payload)
    neg = ver["negative_controls"]
    tamper_sign = "-" if neg["bias_1lsb_minus_leaf_rejected"] else "+"
    dyn_code, ns_suffix = _lean_frontier_dynamics_block(spec.name)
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

    energy_block = _lean_global_energy_block(payload.get("global_energy_pumping"))
    energy_note = (
        "\nEvery listed energy tile contracts; that the tiles cover the energy domain is checked only in Python."
        "\n`energyHandoffV` is an input that nothing derives from the catch zone."
        if energy_block
        else ""
    )

    return f"""import Init

/-! Track 3 Frontier Non-Local Lyapunov — {spec.name} ({spec.dim}D -> {c.hidden_dim} -> {c.out_dim}) Q4.11 Certificate.
Zero Mathlib dependencies (`import Init` only), 0 axioms, 0 sorry, 0 native_decide.
Exact `Q20 = 2^20` outward-rounded `AffN` replay over oblique Cholesky parallelotopes `s = (T / 2^20) z`.
Proved here: the spec check, the ball trap and the tightest leaf. The other leaves of the {leaf_cnt}-leaf tree
are not replayed in this file; the Python verifier replays them.{energy_note} -/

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
  else if hi <= 0 then affNConst rs.length 0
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

def affNClamp (rs : List Int) (bnd : Int) (a : AffN) : AffN :=
  if bnd <= 0 then a
  else
    let lo := affNLower rs a
    let hi := affNUpper rs a
    if -bnd <= lo && hi <= bnd then a
    else
      let sp := affNReLU rs (affNAddConst a bnd)
      let ns := affNReLU rs (affNSub (affNConst rs.length (2 * bnd)) sp)
      affNSub (affNConst rs.length bnd) ns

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

def matGet (m : List (List Int)) (i j : Nat) : Int :=
  listGetD (listGetD m i []) j 0

def isSymMat (m : List (List Int)) (n : Nat) : Bool :=
  m.length == n && m.all (fun r => r.length == n) &&
  (List.range n).all fun i =>
    (List.range n).all fun j => ieq (matGet m i j) (matGet m j i)

def bareissStep (n : Nat) (k : Nat) (prev : Int) (a : List (List Int)) : Option (Int × List (List Int)) :=
  let piv := matGet a k k
  if piv <= 0 then none
  else
    let exact := (List.range n).all fun i =>
      if i <= k then true
      else
        let aik := matGet a i k
        (List.range n).all fun j =>
          if j <= k then true
          else ieq (Int.emod (piv * matGet a i j - aik * matGet a k j) prev) 0
    if !exact then none
    else
      let aNext := (List.range n).map fun i =>
        if i <= k then listGetD a i []
        else
          let aik := matGet a i k
          (List.range n).map fun j =>
            if j <= k then matGet a i j
            else Int.ediv (piv * matGet a i j - aik * matGet a k j) prev
      some (piv, aNext)

def isSpdMat (m : List (List Int)) (n : Nat) : Bool :=
  if !isSymMat m n then false
  else
    let finalState := (List.range n).foldl (fun st k =>
      match st with
      | none => none
      | some (prev, cur) => bareissStep n k prev cur) (some (1, m))
    finalState.isSome

def isUpperTriPosDiag (m : List (List Int)) (n : Nat) : Bool :=
  m.length == n && m.all (fun r => r.length == n) &&
  (List.range n).all fun i =>
    0 < matGet m i i &&
    (List.range i).all fun j => ieq (matGet m i j) 0

def computePz (tMat pMat : List (List Int)) (n : Nat) : List (List Int) :=
  let pt := (List.range n).map fun i =>
    (List.range n).map fun j =>
      (List.range n).foldl (fun acc k => acc + matGet pMat i k * matGet tMat k j) 0
  (List.range n).map fun i =>
    (List.range n).map fun j =>
      (List.range n).foldl (fun acc k => acc + matGet tMat k i * matGet pt k j) 0

def affNPolytopeState (tMat : List (List Int)) (boxZ : List QBox1) : List AffN :=
  let cz := boxZ.map QBox1.center
  tMat.map fun row =>
    let num := (List.zip row cz).foldl (fun acc (r, c) => acc + r * c) 0
    let err := if ieq (Int.emod num qScale) 0 then 0 else 1
    ⟨edivFloor num qScale, row, err⟩

def quadLyapLower (boxZ : List QBox1) (pz : List (List Int)) (lamMin : Int) : Int :=
  let n := boxZ.length
  let cz := boxZ.map QBox1.center
  let rz := boxZ.map QBox1.radius
  let pzc := (List.range n).map fun i =>
    (List.range n).foldl (fun acc j => acc + matGet pz i j * listGetD cz j 0) 0
  let cVal := (List.zip cz pzc).foldl (fun acc (c, v) => acc + c * v) 0
  let lin := (List.zip pzc rz).foldl (fun acc (v, r) => acc + iabs v * r) 0
  let lbT := edivFloor (cVal - 2 * lin) qScale4
  if 0 < lamMin then
    let minSq := boxZ.foldl (fun acc a => acc + a.minAbs * a.minAbs) 0
    let lbS := edivFloor (lamMin * minSq) qScale2
    imax lbT lbS
  else lbT

def quadLyapVertMax (pz : List (List Int)) : List QBox1 -> List Int -> Int
  | [], revZ =>
    let z := revZ.reverse
    let n := z.length
    (List.range n).foldl (fun acc i =>
      let zi := listGetD z i 0
      let inner := (List.range n).foldl (fun s j => s + matGet pz i j * listGetD z j 0) 0
      acc + zi * inner) 0
  | a :: rest, revZ =>
    imax (quadLyapVertMax pz rest (a.lo :: revZ)) (quadLyapVertMax pz rest (a.hi :: revZ))

def quadLyapUpper (boxZ : List QBox1) (pz : List (List Int)) : Int :=
  edivCeil (quadLyapVertMax pz boxZ []) qScale4

def affNQuadDiffUpper (rs : List Int) (pMat : List (List Int)) (aVec sVec : List AffN) (rho : Int) : Int :=
  let n := rs.length
  let a0 := aVec.map (·.c0)
  let s0 := sVec.map (·.c0)
  let ea := aVec.map (·.err)
  let es := sVec.map (·.err)
  let pa0 := (List.range n).map fun i =>
    (List.range n).foldl (fun acc j => acc + matGet pMat i j * listGetD a0 j 0) 0
  let ps0 := (List.range n).map fun i =>
    (List.range n).foldl (fun acc j => acc + matGet pMat i j * listGetD s0 j 0) 0
  let k0a := (List.zip a0 pa0).foldl (fun acc (x, y) => acc + x * y) 0
  let k0s := (List.zip s0 ps0).foldl (fun acc (x, y) => acc + x * y) 0
  let k0 := qScale3 * k0a - qScale2 * rho * k0s
  let ja := aVec.map (·.coeffs)
  let js := sVec.map (·.coeffs)
  let pja := (List.range n).map fun i =>
    (List.range n).map fun k =>
      (List.range n).foldl (fun acc j => acc + matGet pMat i j * matGet ja j k) 0
  let pjs := (List.range n).map fun i =>
    (List.range n).map fun k =>
      (List.range n).foldl (fun acc j => acc + matGet pMat i j * matGet js j k) 0
  let bLin := (List.range n).foldl (fun acc k =>
    let la := (List.range n).foldl (fun s i => s + listGetD a0 i 0 * matGet pja i k) 0
    let ls := (List.range n).foldl (fun s i => s + listGetD s0 i 0 * matGet pjs i k) 0
    let kk := 2 * qScale2 * la - 2 * qScale * rho * ls
    acc + iabs kk * listGetD rs k 0) 0
  let mMat := (List.range n).map fun k =>
    (List.range n).map fun l =>
      let ma := (List.range n).foldl (fun s i => s + matGet ja i k * matGet pja i l) 0
      let ms := (List.range n).foldl (fun s i => s + matGet js i k * matGet pjs i l) 0
      qScale * ma - rho * ms
  let negM := mMat.map (fun row => row.map (- ·))
  let bQuad :=
    if isSpdMat negM n then 0
    else
      (List.range n).foldl (fun acc k =>
        let mk := matGet mMat k k
        let rk := listGetD rs k 0
        let diagTerm := if 0 < mk then mk * rk * rk else 0
        let offTerm := (List.range n).foldl (fun s l =>
          if k < l then s + 2 * iabs (matGet mMat k l) * rk * listGetD rs l 0 else s) 0
        acc + diagTerm + offTerm) 0
  let bErrA1 := (List.range n).foldl (fun acc j =>
    let eaj := listGetD ea j 0
    if 0 < eaj then
      let wj := iabs (qScale * listGetD pa0 j 0) +
        (List.range n).foldl (fun s k => s + iabs (matGet pja j k) * listGetD rs k 0) 0
      acc + 2 * qScale2 * wj * eaj
    else acc) 0
  let bErrA2 := (List.range n).foldl (fun acc i =>
    let eai := listGetD ea i 0
    if 0 < eai then
      acc + (List.range n).foldl (fun s j =>
        let eaj := listGetD ea j 0
        if 0 < eaj then s + qScale3 * iabs (matGet pMat i j) * eai * eaj else s) 0
    else acc) 0
  let bErrS :=
    if 0 < rho then
      let b1 := (List.range n).foldl (fun acc j =>
        let esj := listGetD es j 0
        if 0 < esj then
          let wj := iabs (qScale * listGetD ps0 j 0) +
            (List.range n).foldl (fun s k => s + iabs (matGet pjs j k) * listGetD rs k 0) 0
          acc + 2 * qScale * rho * wj * esj
        else acc) 0
      let b2 := (List.range n).foldl (fun acc i =>
        let esi := listGetD es i 0
        if 0 < esi then
          acc + (List.range n).foldl (fun s j =>
            let esj := listGetD es j 0
            if 0 < esj then s + qScale2 * rho * iabs (matGet pMat i j) * esi * esj else s) 0
        else acc) 0
      b1 + b2
    else 0
  edivCeil (k0 + bLin + bQuad + bErrA1 + bErrA2 + bErrS) qScale5

structure MLPNQ411 where
  inDim : Nat
  outDim : Nat
  w1 : List (List Int)
  b1 : List Int
  w2 : List (List Int)
  b2 : List Int

def isQ411Int (w : Int) : Bool :=
  ieq (Int.emod w qWeightStep) 0 && (-32768 * qWeightStep <= w) && (w <= 32767 * qWeightStep)

def MLPNQ411.isValid (c : MLPNQ411) : Bool :=
  let h := c.b1.length
  c.w1.length == h && c.w2.length == c.outDim && c.b2.length == c.outDim &&
  c.w1.all (fun r => r.length == c.inDim && r.all isQ411Int) &&
  c.b1.all isQ411Int &&
  c.w2.all (fun r => r.length == h && r.all isQ411Int) &&
  c.b2.all isQ411Int

def evalMLPNAff (rs : List Int) (c : MLPNQ411) (sAff : List AffN) : List AffN :=
  if c.b1.isEmpty then c.b2.map (affNConst rs.length)
  else
    let hAff := (List.zip c.w1 c.b1).map fun (row, b) =>
      affNReLU rs (affNAddConst (affNDot rs row sAff) b)
    (List.zip c.w2 c.b2).map fun (w2r, b2v) =>
      affNAddConst (affNDot rs w2r hAff) b2v

{dyn_code}

structure ControlSpec where
  params : SystemParams
  uClamps : List Int
  pMat : List (List Int)
  tMat : List (List Int)
  lamMin : Int
  ctrl : MLPNQ411
  domainZ : List QBox1
  ballZ : List QBox1
  sublevelC : Int
  cTrap : Int
  rho : Int
  eta : Int

def checkSpecValid (sp : ControlSpec) : Bool :=
  let pz := computePz sp.tMat sp.pMat sysDim
  let pzShifted := (List.range sysDim).map fun i =>
    (List.range sysDim).map fun j =>
      matGet pz i j - (if i == j then qScale2 * sp.lamMin else 0)
  qBoxNonempty sp.domainZ && qBoxNonempty sp.ballZ && qBoxSubset sp.ballZ sp.domainZ &&
  0 < sp.eta && 0 < sp.cTrap && sp.cTrap <= sp.sublevelC &&
  0 < sp.rho && sp.rho < qScale && 0 < sp.lamMin && sp.ctrl.isValid &&
  isSpdMat sp.pMat sysDim && isUpperTriPosDiag sp.tMat sysDim &&
  isSpdMat pz sysDim && isSpdMat pzShifted sysDim &&
  sp.domainZ.all fun ax =>
    ax.lo < 0 && 0 < ax.hi &&
    let zMin := imin (-ax.lo) ax.hi
    sp.sublevelC * qScale < sp.lamMin * edivFloor (zMin * zMin) qScale

def evalBoxDecrease (sp : ControlSpec) (boxZ : List QBox1) : Bool :=
  let pz := computePz sp.tMat sp.pMat sysDim
  let vLo := quadLyapLower boxZ pz sp.lamMin
  let rs := boxZ.map QBox1.radius
  let sAff := affNPolytopeState sp.tMat boxZ
  let uRaw := evalMLPNAff rs sp.ctrl sAff
  let uAff := List.zipWith (fun ui bnd => affNClamp rs bnd ui) uRaw sp.uClamps
  let sNext := stepSystemAff rs sp.params sAff uAff
  let dvUp := affNQuadDiffUpper rs sp.pMat sNext sAff sp.rho
  0 < vLo && dvUp <= -sp.eta

def checkBallTrap (sp : ControlSpec) : Bool :=
  let pz := computePz sp.tMat sp.pMat sysDim
  let vCurUp := quadLyapUpper sp.ballZ pz
  let rs := sp.ballZ.map QBox1.radius
  let sAff := affNPolytopeState sp.tMat sp.ballZ
  let uRaw := evalMLPNAff rs sp.ctrl sAff
  let uAff := List.zipWith (fun ui bnd => affNClamp rs bnd ui) uRaw sp.uClamps
  let sNext := stepSystemAff rs sp.params sAff uAff
  let vNxtDirect := affNQuadDiffUpper rs sp.pMat sNext sAff 0
  let dvRho := affNQuadDiffUpper rs sp.pMat sNext sAff sp.rho
  let vNxtComp := edivCeil (sp.rho * vCurUp) qScale + dvRho
  let vNxtUp := imin vNxtDirect vNxtComp
  sp.cTrap <= sp.sublevelC && vCurUp <= sp.cTrap && vNxtUp <= sp.cTrap

structure PathStep where
  axis : Nat
  side : Nat
  mid : Int

def followPath (b : List QBox1) (ps : List PathStep) : Option (List QBox1) :=
  match ps with
  | [] => some b
  | st :: rest =>
    match qBoxSplit b st.axis st.mid with
    | none => none
    | some (lb, rb) =>
      if st.side == 0 then followPath lb rest
      else if st.side == 1 then followPath rb rest
      else none

def checkLeafPath (sp : ControlSpec) (ps : List PathStep) : Bool :=
  match followPath sp.domainZ ps with
  | none => false
  | some leafBox => evalBoxDecrease sp leafBox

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

def systemSpec : ControlSpec := {{
  params := {_fmt_lean_frontier_params(spec.name, spec.params)},
  uClamps := {clamps_str},
  pMat := [
    {p_rows}
  ],
  tMat := [
    {t_rows}
  ],
  lamMin := {_fmt_lean_int(spec.lam_min_q20)},
  ctrl := {{
    inDim := {c.in_dim},
    outDim := {c.out_dim},
    w1 := [
    {w1_rows}
    ],
    b1 := {b1_str},
    w2 := [
    {w2_rows}
    ],
    b2 := {b2_str}
  }},
  domainZ := {_fmt_lean_qboxn(spec.domain_z)},
  ballZ := {_fmt_lean_qboxn(spec.ball_z)},
  sublevelC := {_fmt_lean_int(spec.sublevel_c)},
  cTrap := {_fmt_lean_int(spec.c_trap)},
  rho := {_fmt_lean_int(spec.rho_q20)},
  eta := {_fmt_lean_int(spec.eta_q20)}
}}

def systemSpec1LsbTampered : ControlSpec := {{
  systemSpec with
  ctrl := {{ systemSpec.ctrl with b2 := {b2_tampered_str} }}
}}

def systemSpecPassiveZero : ControlSpec := {{
  systemSpec with
  ctrl := {{ inDim := {c.in_dim}, outDim := {c.out_dim}, w1 := [], b1 := [], w2 := {zero_w2}, b2 := {zero_b2} }}
}}

def tightestPath : List PathStep := [
    {path_str}
]

{tree_section}

theorem {spec.name}_spec_valid : checkSpecValid systemSpec = true := by
  rfl

theorem {spec.name}_ball_trap_ok : checkBallTrap systemSpec = true := by
  rfl

theorem {spec.name}_tightest_leaf_ok : checkLeafPath systemSpec tightestPath = true := by
  rfl

theorem {spec.name}_1lsb_tamper_rejected : checkLeafPath systemSpec1LsbTampered tightestPath = false := by
  rfl

theorem {spec.name}_passive_u0_rejected : checkLeafPath systemSpecPassiveZero tightestPath = false := by
  rfl
{energy_block}
end PhysProof.NeuralControl.{ns_suffix}
"""


# ---------------------------------------------------------------------------
# Embedded U2-Synthesized Frontier Lyapunov Bundle (zlib + base64 JSON)
# ---------------------------------------------------------------------------
_EMBEDDED_FRONTIER_BUNDLE_B64: str = (
    "eNrtvVlvJMnSHfhXBL6KcZV7Mu/bCPMiQBAESDMvFw2iuordXfpYy1fLXSTUf1ckly5mBjMz3MOWY+bnm9GtLkYWM9zd3Nzc7Ng5"
    "/+fqzdu3d/d3X958+/Tl6q9X/+3//y//73/5f/7Df11dXV+9/fTh8/dvd7efP3267x/9f4v+Z5//1X/u7R+3f7/78vX9p4/9jxd/"
    "ma/+Mv+Pb7/Pl7P+A1/f/nH34U3/889//Ovr5y+fPv3W3f/rzefvHz/9vfvty6eP397ffel+/f7x3f3df/r7fP8P/vX1292Hr1d/"
    "/T/9q3z59Ounb7d//OvXL+/frd7tf/bfb/99Mbv669/+Nl9tlqvVzXpzPZ/t1uv1ZrW9nq9Ws/luvl5cr7er/o/F5pfrv/18vOuf"
    "r7fz/l/M57vt9uZmd73aLHb9/7/df+7Pf/zzcf8lu8Vit5tfr292y9lsteg/+Py7//zHfz68XqwX/R83N7/8cn31P5/f9OZmu95d"
    "d4vNfLvaXHfLm+X8ZnW93qx38/63za6Xq91mNe8/sL7Z7tb9n/PNzWrz8GjW/+rNYrntf7jt//HN0w9n17vNun+F/df8+ubX2362"
    "Zn/Z7nb7v93f3/799u33L4/fvtnO53/+9OM/vz39dHazffrp/96/Ybea71bL64f/7b+i4K/9C7y9/fblzefHX7xbztf9T+4/fb17"
    "d3v/6dPn2w9v/nl79/73/QverHe7xd6MPn778um+t7H9ev46719gvdhP2vXTH9181s/IbOyf+zlY9L9k/x//mD8MZ7He9nO56Gdt"
    "tVus+gXvp28z285W/b9Z3fSrvF/G5w89f+b5Iz8/sZ/o+bo3hmW/1svVfLv5c/67+Xq7uNms+h/0r7CeL66385ub1c31brXem9By"
    "u7lZPv6Obr7c9J/p/2MzW232b7W6mS9uZiO/YD+q/fD+9ucQnv9j9vP/++WXH9dX795/uPrrqv/z04c37z8+rexiOdv0i/34x371"
    "Sn/Qf//dtzePyzufXV/9fv+pN5zbu493X37/1+3n7x8+v//4+34l727fvvnWu4KHT+6XsjfHu4f1f/jJYrbb7mfm4bfdPf1s2e+Z"
    "qz/efHz36bffegP9/vnz3ZPhrpbbXf9tn998efPoDN7efrzfv0G/5W/6t7h99+XN74+/dbH/6/5Fnh5vN/3v7I18ve6n9erfnh49"
    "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"
    "OtPkJrMKThzSrBMAXJoZL3/8ImQsAFUIsW2TyJivY+4hMyAHNWNgCF7DgVOG78gfzU3rkVzVCpRwOFU8yGCtkjgaaP8W8EaBiG6l"
    "qnFuwCWv7BpEtVq/MQYiyfgnhfL327f3bz58/nr774vZ1V//tlns5qv15pf+ybdPv/326f798t837/a/478/feJv88V6PVuul9fd"
    "fLZdzHe72XW3urm5We/W1+vNdrWara+7/m69282vt7PZbjn/5fpvPz87n/d/7PoryM/P7n/hbvX04euuf7DdPPyj4187X222s5v+"
    "33bz5WKz7Hfa4Kv7fzb4xT8/PV8tZpv1Yjn48v23HbzzcEzDcff/6PCdr1/56uNx//LL9dX/fJ7L5Ww5659tVovFenvdbVfbTf9v"
    "1rPZtp/U+e5m2f9tOduu9l81u96u59vtzXW3WPaTsLherRbr/TesN+vV9no9W9+sHz42u17OV8vN/tfOb2b9FG3nu3n/2v3Plrun"
    "T/S/bLVd3Oz6X7btDWtxPZ/N5rvZn0/739H/un5Em37CNtsXP59d38xWm81yP45f3/x6u7f11V9mi/n+r/f3t3+/ffv9y+P45ttZ"
    "/73PP/74z29PP15vVrunH//v/Sx069V6sbl++N/9Qkj9tX/Dt7ffvrz5/Pi9i+WiX/mrt/efvt69u73/9Onz7Yc3/7y9e/97vx3/"
    "st3sFr1ve/vp47cvn+7v777sjf7Xef9+89lqN7u56ado1U/n6uWfxz9/+Hs3v7nZLUb/uZ/HRf816/miX/qn/+l/+I/5w9zMd5ub"
    "zaqf9dViu170S7vd9X90q83yZru47i1kvdkb+Gq+2hvx86e7p493T59/+nj3+Pk/P76czxb7H++na7a3rNm8t4rZ9W798PPDx/vp"
    "ffrJ0+efP949ff7wcf/5g9c7fvejoe1//cvXO373o6HtBzu72a72E75b7B5eY7VYrhar69Vuvl70f13fLDc315vZwyT/bb+j5rPN"
    "3vV0N/PlrP+i7Wa53PUv0v/i/ejnm5vd5snU+0/ObvabcTef7/dS12/NfcJwvbzZLFZ/7od+f+8Ws10/xpvexfTftt32u2zxYr/M"
    "F6v1/Gb/izazh4V9sZP6vdvP3+bBJ/xj8eBcnwf5/B97g3j5/37+48df9qfF/FyMP//jz0en/9HP/xl88+E/2p8I795/6K/t/Z+f"
    "Prx5//Fp7/ZG3Pu868c/Hjy9+A/62bn79uZxE9/0B+WbD7cf+u9/dCa9wW1m8/3x+ea327efvn/8tnc8N71HvPr45sNdf+y9PMiu"
    "rz59vvt4tPnnvftazHu3ffXp+7fbh1H2fuLzmy9vPnzde4G3t7++37ut/VrtXUrv4P7ef6Q/i2Z7j3H7b3dfvuzdy2xz03/r728+"
    "fHhz++7u8x/9Z5br9T7b9vizL3f3/a95HNrV7//s/3vRO+3e+V79/q+ni1QfFvyxP+r3x8b11f+a90ax2C0fBvi/5sv+SX/OPDxZ"
    "LH8++fTh7vf+G59Cz/4Vvs8fT/UnuaF+D119Xwx/tDz6Ub/EX/749Dyv8/XNHmL09fuv93d/v7u/ffvkRXcPo/z6j/ff3v7x/uPv"
    "+1F9f4zbvu3jjbuv324/v/n2x944euu/7p5d84MlPf33vH/w/N8P5rn3Rf3P9n+unv6+fvpzsf8lu9Vyu3j4UO+cnv579fLB+uVf"
    "5g/7bt6f+Q/fO//5e1bb+c3m6fc8//fq5YP9tz79pTe7/vDoDW0f9f6l3//7v9/d4WQLVxeer2Hf7+nH/Xb7+v7d3f94MrGfWeqH"
    "hRzE1Gux33cGC//6V9dPdd1QZ9W/79Hup4x1XV5VUB/EyLvh6V+4mq/XN2Mbdk6MR28/Trdf9SW13zIOZga8V14p5VVuktf6yEft"
    "jgtD8DvOAmwfC1NNuCGF8vBTzoXnjz4EheV53fFfXV3TP36zmrNtPTVfKX6WXx6nweL/qDb1UKPU3n8jjhxN6584tZZvP/LmNPYX"
    "rbW8CUC0jHsNEdvUlasD4+pLAy0Dd3oGcG/m/Ma/k5rd1AMIRe4KU1NXtFFn9qDJNox10vuf3yVhWumMar6Uy0RoHnKIu1gsrki2"
    "3QNcz7LNOP5JFOMKZe7Lp9qTwn1t6iutlZ2K9F5vbCLd7am6tHJzM7uZTxkc0svXM7cu1zsRCqztbLvdjY/opF1i5G2FZwUVHjPS"
    "Vledp1pzUXRkedxPPTvAxZU7/0pLqbGtlHbny/9z6+01R4MNJusEDGDwvfaF9NFvhp/ZdwE+wJWi1Be08IstYFt+NiaH55EDY4Ft"
    "EHTsVksuMfKeDAnegYcnlyQMW6h3yAFzDErrxkA+MJsG2emOMSDuzJ8+aOgRfRH3pniwrB5DBwmt5wiIYWsao8D9dxUDuKM5fAL5"
    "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"
)


def load_embedded_frontier_bundle() -> Dict[str, Any]:
    raw = zlib.decompress(base64.b64decode(_EMBEDDED_FRONTIER_BUNDLE_B64.encode("ascii")))
    return json.loads(raw.decode("utf-8"))


def run_lyapunov_swingup_replay(
    bundle: Optional[Dict[str, Any]] = None,
    *,
    systems: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Replay U2-synthesized frontier Lyapunov controllers + global energy pumping in pure stdlib."""
    t0 = time.perf_counter()
    doc = bundle if bundle is not None else load_embedded_frontier_bundle()
    raw_bytes = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    bundle_sha = hashlib.sha256(raw_bytes).hexdigest()

    target_systems = tuple(systems) if systems is not None else FRONTIER_SYSTEM_NAMES
    sys_results: Dict[str, Dict[str, Any]] = {}
    all_ok = True
    total_leaves = 0
    for name in target_systems:
        if name not in doc.get("systems", {}):
            all_ok = False
            sys_results[name] = {"name": name, "ok": False, "violations": [f"missing_system:{name}"]}
            continue
        res = verify_frontier_system_payload(doc["systems"][name])
        sys_results[name] = res
        total_leaves += int(res.get("leaf_count", 0))
        if not res["ok"]:
            all_ok = False

    report: Dict[str, Any] = {
        "schema": SCHEMA_FRONTIER_LYAPUNOV_REPORT,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kernel_authority": 0,
        "epistemic_class": "candidate_for_class_a_kernel",
        "compute_pool": str(doc.get("compute_pool") or "U2"),
        "accelerator": str(doc.get("accelerator") or "unknown"),
        "bundle_sha256": bundle_sha,
        "ok": all_ok,
        "total_leaves_verified": total_leaves,
        "systems": sys_results,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    assert_zero_pii(json.dumps(report, sort_keys=True), context="lyapunov_frontier_report")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Non-Local Neural Lyapunov Exact Q4.11 Aff4/Aff6 Replay & Lean v4.37.0 Emitter"
    )
    parser.add_argument("--bundle-json", default=None, help="Optional external bundle JSON path")
    parser.add_argument("--emit-lean-dir", default=None, help="Optional directory to write standalone Lean v4.37.0 certs")
    parser.add_argument("--out", default=None, help="Optional JSON report output path")
    args = parser.parse_args(argv)

    bundle = (
        json.loads(Path(args.bundle_json).read_text(encoding="utf-8"))
        if args.bundle_json
        else load_embedded_frontier_bundle()
    )
    report = run_lyapunov_swingup_replay(bundle)

    if args.emit_lean_dir:
        out_dir = Path(args.emit_lean_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in FRONTIER_SYSTEM_NAMES:
            lean_src = emit_lean4_frontier_cert(bundle["systems"][name])
            fname = "AcrobotHybrid4DCert.lean" if name == "acrobot_hybrid4d" else "Toffoli3Q6DCert.lean"
            (out_dir / fname).write_text(lean_src, encoding="utf-8", newline="\n")

    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload, encoding="utf-8", newline="\n")
    print(payload)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
