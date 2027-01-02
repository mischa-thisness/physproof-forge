"""Round 9 SWING Pass Mark S2: Fair Competitors Benchmark (`r9-swing-pendulum-v1`).

Pure Python >=3.10 standard library (zero third-party dependencies, zero floating-point trust).

Implements all 4 pre-registered competitor classes under the exact same quantized sensor
(M_trig = 1600, rho_theta = rho_omega = 1/2048), exact same scaled-integer transition boxes
(exact_check_a.compute_transition_boxes), exact same disturbance delta = 1/200, and exact
same continuous-time inter-sample stay-at-top invariant check (|theta(t)|, |omega(t)| <= 0.3):
  1. Hand-designed energy pumping + upright linear PD catch + rest kick (`hand` / `hand_af`).
  2. Full torque lookup table from exact DP value iteration (`table`: fair 2a & oracle 2b).
  3. Memory-matched axis-aligned binary decision tree (`tree` on (s_q,c_q,w_q) & `tree_mw` on (m,w_q)).
  4. Memory-matched coarse lookup table (`small_table`: 4a uint8 <=10,002 B, 4b nibble <=10,002 B,
     4c mirror-sym nibble <=10,002 B, 4d total-memory-matched nibble <=16,402 B).

Epistemic boundary: all numbers emitted by this module are `computed_not_proved` (checked
by exact-integer Python outside Lean). Never claim "proved" for computed results.
"""
from __future__ import annotations

import argparse
from array import array
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import heapq
import json
import math
from pathlib import Path
import struct
import sys
import time
from typing import Any, Callable, Sequence

from control.r9_swing.exact_check_a import (
    FLAG_OUT_OF_BOX,
    FLAG_STAY_BOX_OK,
    TransitionGrid,
    _iter_successors,
    angle_bin_set,
    certify_controller,
    compute_transition_boxes,
    goal_intersecting_cells,
    goal_wholly_inside_cells,
    start_intersecting_cells,
    stay_outer_cells,
    velocity_q_range,
    verify_certificate,
    verify_trig_table,
)
from control.r9_swing.spec import (
    DEFAULT_DELTA_DEN,
    DEFAULT_DELTA_NUM,
    M_TRIG_DEFAULT,
    N_ACTIONS,
    PI_LO,
    Q_SCALE,
    RHO_OMEGA_DEN,
    RHO_OMEGA_NUM,
    RHO_THETA_DEN,
    RHO_THETA_NUM,
    S1_MAX_WEIGHTS,
    SCHEMA_VERSION,
    W_DEN,
    W_NUM,
    build_trig_table,
    canonical_digest,
    eval_hand,
    frac_ceil,
    frac_floor,
    is_exact_int,
    make_spec,
    save_canonical_json,
    validate_controller,
)

PLAN_COMMIT = "b3af7468f2c9735ab4ab391411a0cf305c60b171"
RIVALS_RECEIPT_SCHEMA = "r9-swing-s2-rivals-receipt-v1"
RIVALS_SUMMARY_SCHEMA = "r9-swing-rivals-summary-v1"

# Reference memory caps from Plan Section 4
TRIG_TABLE_BYTES = 2 * M_TRIG_DEFAULT * 2  # 6,400 bytes (2 x 1600 int16)
MLP_S1_CONTROLLER_BYTES = 2 * S1_MAX_WEIGHTS  # 10,002 bytes (5,001 int16 weights)
MLP_S1_TOTAL_BYTES_INCL_TRIG = MLP_S1_CONTROLLER_BYTES + TRIG_TABLE_BYTES  # 16,402 bytes

# S1 control bar reference (Plan Section 3)
S1_GOOD_FRACTION_NUM = 85
S1_GOOD_FRACTION_DEN = 100

# Strict logged tuning budget per tunable competitor class (Plan Section 4)
DEFAULT_TRIAL_BUDGET = 20

# Sentinel values for DP and canonical digest packing
DP_INF = 65535
ALL_ACTIONS_MASK = (1 << N_ACTIONS) - 1

MODEL_LIMITS: tuple[str, ...] = (
    "No viscous or dry friction.",
    "Ideal instant-response zero-order-hold motor with zero actuator lag or communication delay.",
    "Exact fixed sample period h = 1/5 = 0.2 in dimensionless units on a rigid massless rod.",
    "Sensor error bounded solely by rho_theta = 1/2048 rad and rho_omega = 1/2048 (normalized by W = 5/2).",
    "External disturbance bounded solely by |d(t)| <= delta (default delta = 1/200 = 0.005).",
    "All numbers are computed by exact-integer Python outside Lean (computed_not_proved); no physical hardware claim.",
)


# ---------------------------------------------------------------------------
# Extended competitor evaluators (`hand_af` and `tree_mw`) & validators
# ---------------------------------------------------------------------------


def _quantize_score(score: int, thresholds: Sequence[int]) -> int:
    """Map exact integer score to discrete torque index 0..8 (`smallest_index` on ties)."""
    for k, th in enumerate(thresholds):
        if score <= th:
            return k
    return N_ACTIONS - 1


def sign_int(x: int) -> int:
    """Exact integer sign function with pinned sign(0) = 0."""
    if x > 0:
        return 1
    if x < 0:
        return -1
    return 0


def eval_hand_af(ctrl: dict[str, Any], s_q: int, c_q: int, w_q: int) -> int:
    """Exact integer Astrom-Furuta direct-torque energy-pumping + PD catch + rest-kick rule.

    Uses exact integer energy proxy relative to upright equilibrium (theta=0, omega=0):
      E_scaled = w_q^2 + e_cos_coeff * (c_q - 2048) - e_ref
    where e_cos_coeff = 655 matches 2 * 2048 / W^2 = 655.36 (since W = 5/2).
    Exact sign(0) = 0 is used throughout pumping and braking.
    """
    e_val = w_q * w_q + ctrl["e_cos_coeff"] * (c_q - Q_SCALE) - ctrl["e_ref"]

    # Mode 1: Upright linear PD catch
    if (
        c_q >= ctrl["c_catch"]
        and -ctrl["w_catch_max"] <= w_q <= ctrl["w_catch_max"]
        and -ctrl["e_catch_max"] <= e_val <= ctrl["e_catch_max"]
    ):
        score = -ctrl["kp_s"] * s_q - ctrl["kd_w"] * w_q
        return _quantize_score(score, ctrl["catch_thresholds"])

    # Mode 2: Symmetry-breaking rest kick near hanging down
    if c_q <= ctrl["c_kick"] and -ctrl["w_kick_max"] <= w_q <= ctrl["w_kick_max"]:
        return int(ctrl["kick_action"])

    # Mode 3: Direct-torque energy pumping with pinned sign(0) = 0
    sw = sign_int(w_q)
    pump_mode = ctrl.get("pump_mode", "proportional_sign")
    if pump_mode == "proportional_sign":
        score = -ctrl["k_e"] * e_val * sw
        return _quantize_score(score, ctrl["pump_thresholds"])
    if pump_mode == "proportional_vel":
        score = -ctrl["k_e"] * e_val * w_q
        return _quantize_score(score, ctrl["pump_thresholds"])
    # Bang-coast-bang with explicit sign(0) = 0
    e_band = ctrl["e_band"]
    coast = int(ctrl.get("coast_action", 4))
    if e_val < -e_band:
        if sw > 0:
            return int(ctrl.get("pump_hi_action", 8))
        if sw < 0:
            return int(ctrl.get("pump_lo_action", 0))
        return coast
    if e_val > e_band:
        if sw > 0:
            return int(ctrl.get("brake_lo_action", 0))
        if sw < 0:
            return int(ctrl.get("brake_hi_action", 8))
        return coast
    return coast


def eval_tree_mw(ctrl: dict[str, Any], m: int, w_q: int) -> int:
    """Exact integer axis-aligned binary decision tree on (m, w_q) — needs zero trig table."""
    nodes = ctrl["nodes"]
    idx = int(ctrl.get("root", 0))
    visited = 0
    max_steps = len(nodes) + 1
    while visited < max_steps:
        node = nodes[idx]
        if "action" in node:
            return int(node["action"])
        feat = int(node["feature"])
        thresh = int(node["threshold"])
        val = m if feat == 0 else w_q
        idx = int(node["left"]) if val <= thresh else int(node["right"])
        visited += 1
    raise ValueError("tree_mw contains a cycle")


def validate_rival_controller(ctrl: Any) -> tuple[bool, list[str]]:
    """Validate both spec.py-native controllers and extended S2 controllers (`hand_af`, `tree_mw`)."""
    if not isinstance(ctrl, dict):
        return False, ["controller must be a dict"]
    kind = ctrl.get("kind")
    if kind in ("q411_mlp", "table", "small_table", "tree", "hand"):
        return validate_controller(ctrl)

    errors: list[str] = []
    if kind == "hand_af":
        req_ints = (
            "c_catch",
            "w_catch_max",
            "e_catch_max",
            "kp_s",
            "kd_w",
            "c_kick",
            "w_kick_max",
            "kick_action",
            "e_cos_coeff",
            "e_ref",
        )
        for key in req_ints:
            if not is_exact_int(ctrl.get(key)):
                errors.append(f"hand_af missing exact int {key}")
        if is_exact_int(ctrl.get("kick_action")) and not (0 <= ctrl["kick_action"] < N_ACTIONS):
            errors.append("hand_af kick_action out of 0..8")
        ct = ctrl.get("catch_thresholds")
        if not isinstance(ct, list) or len(ct) != N_ACTIONS - 1 or not all(is_exact_int(x) for x in ct):
            errors.append("hand_af catch_thresholds must be 8 exact ints")
        elif any(ct[i] > ct[i + 1] for i in range(len(ct) - 1)):
            errors.append("hand_af catch_thresholds must be non-decreasing")

        pm = ctrl.get("pump_mode", "proportional_sign")
        if pm not in ("proportional_sign", "proportional_vel", "bang_coast_sign0"):
            errors.append(f"hand_af unsupported pump_mode {pm!r}")
        if pm in ("proportional_sign", "proportional_vel"):
            if not is_exact_int(ctrl.get("k_e")) or ctrl["k_e"] < 0:
                errors.append("hand_af k_e must be non-negative exact int")
            pt = ctrl.get("pump_thresholds")
            if not isinstance(pt, list) or len(pt) != N_ACTIONS - 1 or not all(is_exact_int(x) for x in pt):
                errors.append("hand_af pump_thresholds must be 8 exact ints")
            elif any(pt[i] > pt[i + 1] for i in range(len(pt) - 1)):
                errors.append("hand_af pump_thresholds must be non-decreasing")
        else:
            if not is_exact_int(ctrl.get("e_band")) or ctrl["e_band"] < 0:
                errors.append("hand_af e_band must be non-negative exact int")
        return len(errors) == 0, errors

    if kind == "tree_mw":
        nodes = ctrl.get("nodes")
        root = ctrl.get("root", 0)
        if not isinstance(nodes, list) or len(nodes) == 0:
            return False, ["tree_mw nodes must be a non-empty list"]
        if not is_exact_int(root) or not (0 <= root < len(nodes)):
            return False, ["tree_mw root out of range"]
        for idx, node in enumerate(nodes):
            if not isinstance(node, dict):
                errors.append(f"tree_mw node {idx} must be a dict")
                continue
            if "action" in node:
                if not is_exact_int(node["action"]) or not (0 <= node["action"] < N_ACTIONS):
                    errors.append(f"tree_mw leaf {idx} action out of range")
            else:
                feat = node.get("feature")
                thresh = node.get("threshold")
                left = node.get("left")
                right = node.get("right")
                if feat not in (0, 1) or not is_exact_int(feat):
                    errors.append(f"tree_mw node {idx} feature must be 0 (m) or 1 (w_q)")
                if not is_exact_int(thresh):
                    errors.append(f"tree_mw node {idx} threshold must be exact int")
                if not is_exact_int(left) or not (0 <= left < len(nodes)):
                    errors.append(f"tree_mw node {idx} left child out of range")
                if not is_exact_int(right) or not (0 <= right < len(nodes)):
                    errors.append(f"tree_mw node {idx} right child out of range")
        if not errors:
            state = [0] * len(nodes)

            def _has_cycle(u: int) -> bool:
                state[u] = 1
                nd = nodes[u]
                if "action" not in nd:
                    for ch in (nd["left"], nd["right"]):
                        if state[ch] == 1 or (state[ch] == 0 and _has_cycle(ch)):
                            return True
                state[u] = 2
                return False

            if _has_cycle(root):
                errors.append("tree_mw contains a cycle reachable from root")
        return len(errors) == 0, errors

    return False, [f"unsupported rival controller kind: {kind!r}"]


# ---------------------------------------------------------------------------
# Strict Memory Accounting (Plan Section 4)
# ---------------------------------------------------------------------------


def verify_table_mirror_symmetry(actions: Sequence[int], n_theta: int, n_omega: int) -> bool:
    """Verify bit-exact odd mirror symmetry A[nt-1-ti, nw-1-tj] == 8 - A[ti, tj] on a flat table."""
    if len(actions) != n_theta * n_omega:
        return False
    for ti in range((n_theta + 1) // 2):
        ti_sym = n_theta - 1 - ti
        base = ti * n_omega
        base_sym = ti_sym * n_omega
        for tj in range(n_omega):
            tj_sym = n_omega - 1 - tj
            if actions[base + tj] + actions[base_sym + tj_sym] != 8:
                return False
    return True


def compute_memory_accounting(
    ctrl: dict[str, Any],
    *,
    m_trig: int = M_TRIG_DEFAULT,
    table_encoding: str = "nibble_4bit",
    mirror_symmetric: bool = False,
) -> dict[str, Any]:
    """Compute honest controller_bytes and total_bytes_incl_trig matching Plan Section 4."""
    kind = ctrl["kind"]
    trig_bytes_full = 2 * m_trig * 2  # S_tbl + C_tbl as int16

    if kind == "hand":
        # 6 int16/int32 scalars (c_catch 2B, w_catch_max 2B, kp_s 2B, kd_w 2B, e_cos_coeff 2B,
        # e_band 4B) + uniform symmetric catch step (4B) + 5 action nibbles (3B) = 21 B (< 32 B).
        # If catch_thresholds are non-uniform, count all 8 int32 thresholds explicitly.
        th = ctrl["catch_thresholds"]
        step = th[4]
        uniform = (step > 0) and (th == [(-7 + 2 * k) * step for k in range(8)])
        ctrl_bytes = 21 if uniform else (17 + 8 * 4)
        param_count = 9 if uniform else 16
        return {
            "controller_bytes": ctrl_bytes,
            "trig_table_bytes": trig_bytes_full,
            "total_bytes_incl_trig": ctrl_bytes + trig_bytes_full,
            "uses_trig_table": True,
            "param_count": param_count,
            "encoding": "hand_scalar_uniform_step" if uniform else "hand_scalar_explicit_thresholds",
        }

    if kind == "hand_af":
        ct = ctrl["catch_thresholds"]
        c_step = ct[4]
        c_uniform = (c_step > 0) and (ct == [(-7 + 2 * k) * c_step for k in range(8)])
        pm = ctrl.get("pump_mode", "proportional_sign")
        if pm in ("proportional_sign", "proportional_vel"):
            pt = ctrl["pump_thresholds"]
            p_step = pt[4]
            p_uniform = (p_step > 0) and (pt == [(-7 + 2 * k) * p_step for k in range(8)])
            # c_catch(2), w_catch_max(2), e_catch_max(4), kp_s(2), kd_w(2), c_kick(2),
            # w_kick_max(2), kick_action(1), e_cos_coeff(2), e_ref(4), k_e(2) = 25 B + steps
            base_bytes = 25
            th_bytes = (2 if c_uniform else 32) + (4 if p_uniform else 32)
            ctrl_bytes = base_bytes + th_bytes  # 31 B (< 32 B) when uniform!
            param_count = 13 if (c_uniform and p_uniform) else 27
        else:
            # bang_coast_sign0: 23 B + e_band(4) + catch_step(2) + 2B actions = 31 B (< 32 B)
            ctrl_bytes = (29 if c_uniform else 59)
            param_count = 12 if c_uniform else 19
        return {
            "controller_bytes": ctrl_bytes,
            "trig_table_bytes": trig_bytes_full,
            "total_bytes_incl_trig": ctrl_bytes + trig_bytes_full,
            "uses_trig_table": True,
            "param_count": param_count,
            "encoding": f"hand_af_{pm}",
        }

    if kind in ("table", "small_table"):
        nt = int(ctrl["n_theta"])
        nw = int(ctrl["n_omega"])
        n_entries = nt * nw
        if mirror_symmetric:
            flat = ctrl["actions"]
            if len(flat) == nt and isinstance(flat[0], list):
                flat = [a for row in flat for a in row]
            if not verify_table_mirror_symmetry(flat, nt, nw):
                raise ValueError("Claimed mirror_symmetric table failed exact odd-symmetry check")
            unique_entries = ((nt + 1) // 2) * nw if (nt % 2 == 1) else (n_entries // 2)
        else:
            unique_entries = n_entries

        if table_encoding == "uint8":
            ctrl_bytes = unique_entries
        elif table_encoding == "nibble_4bit":
            ctrl_bytes = (unique_entries + 1) // 2
        else:
            raise ValueError(f"Unsupported table_encoding: {table_encoding!r}")
        return {
            "controller_bytes": ctrl_bytes,
            "controller_bytes_unpacked_uint8": n_entries,
            "trig_table_bytes": 0,
            "total_bytes_incl_trig": ctrl_bytes,
            "uses_trig_table": False,
            "param_count": unique_entries,
            "effective_entries": n_entries,
            "mirror_symmetric": mirror_symmetric,
            "encoding": f"{table_encoding}{'_sym' if mirror_symmetric else ''}",
        }

    if kind in ("tree", "tree_mw"):
        nodes = ctrl["nodes"]
        n_leaves = sum(1 for nd in nodes if "action" in nd)
        n_internal = len(nodes) - n_leaves
        # Plan Section 4:
        #   param_count = 4 * n_internal + 1 * n_leaves
        #   compact controller_bytes = 6 * n_internal + 1 * n_leaves
        #   unpacked controller_bytes = 7 * n_internal + 1 * n_leaves
        param_count = 4 * n_internal + n_leaves
        ctrl_bytes = 6 * n_internal + n_leaves
        ctrl_bytes_unpacked = 7 * n_internal + n_leaves
        if kind == "tree":
            uses_trig = any(("action" not in nd and int(nd["feature"]) in (0, 1)) for nd in nodes)
        else:
            uses_trig = False
        t_bytes = trig_bytes_full if uses_trig else 0
        return {
            "controller_bytes": ctrl_bytes,
            "controller_bytes_unpacked": ctrl_bytes_unpacked,
            "trig_table_bytes": t_bytes,
            "total_bytes_incl_trig": ctrl_bytes + t_bytes,
            "uses_trig_table": uses_trig,
            "param_count": param_count,
            "n_nodes": len(nodes),
            "n_internal": n_internal,
            "n_leaves": n_leaves,
            "encoding": f"{kind}_compact_6B_internal_1B_leaf",
        }

    raise ValueError(f"Unsupported controller kind for memory accounting: {kind!r}")


# ---------------------------------------------------------------------------
# Shared Grid Context, Exact Mask Evaluators, Digests & Checker-A Parity
# ---------------------------------------------------------------------------


@dataclass
class GridContext:
    n_theta: int
    n_omega: int
    delta_num: int
    delta_den: int
    m_trig: int
    rho_theta_num: int
    rho_theta_den: int
    rho_omega_num: int
    rho_omega_den: int
    sin_table: list[int]
    cos_table: list[int]
    trig_table_sha256: str
    transitions: TransitionGrid
    bins_cache: list[list[int]]
    w_range_cache: list[tuple[int, int]]
    goal_inside: list[int]
    goal_inside_set: set[int]
    goal_inter: list[int]
    start_cells: list[int]
    start_cells_set: set[int]
    stay_outer_set: set[int]
    stay_outer_cand_cells: list[int]

    @property
    def n_cells(self) -> int:
        return self.n_theta * self.n_omega


def build_grid_context(
    n_theta: int,
    n_omega: int,
    *,
    delta_num: int = DEFAULT_DELTA_NUM,
    delta_den: int = DEFAULT_DELTA_DEN,
    m_trig: int = M_TRIG_DEFAULT,
    rho_theta_num: int = RHO_THETA_NUM,
    rho_theta_den: int = RHO_THETA_DEN,
    rho_omega_num: int = RHO_OMEGA_NUM,
    rho_omega_den: int = RHO_OMEGA_DEN,
    sin_table: list[int] | None = None,
    cos_table: list[int] | None = None,
    transitions: TransitionGrid | None = None,
    skip_trig_verify: bool = False,
) -> GridContext:
    """Build and validate a reusable exact Checker A grid context."""
    if sin_table is None or cos_table is None:
        sin_table, cos_table = build_trig_table(m_trig)
    if not skip_trig_verify:
        trig_res = verify_trig_table(sin_table, cos_table, m_trig=m_trig)
        if not trig_res.table_valid:
            raise ValueError(f"Trig table failed exact verification: {trig_res.errors[:4]}")
    trig_sha = canonical_digest(
        {"m_trig": m_trig, "sin_table": sin_table, "cos_table": cos_table}
    )

    if transitions is None:
        transitions = compute_transition_boxes(
            n_theta, n_omega, delta_num=delta_num, delta_den=delta_den
        )
    elif (
        transitions.n_theta != n_theta
        or transitions.n_omega != n_omega
        or transitions.delta_num != delta_num
        or transitions.delta_den != delta_den
    ):
        raise ValueError("Provided TransitionGrid does not match requested grid/delta")

    bins_cache = [
        angle_bin_set(i, n_theta, m_trig, rho_theta_num, rho_theta_den) for i in range(n_theta)
    ]
    w_range_cache = [
        velocity_q_range(j, n_omega, rho_omega_num, rho_omega_den) for j in range(n_omega)
    ]
    goal_inside = goal_wholly_inside_cells(n_theta, n_omega)
    goal_inter = goal_intersecting_cells(n_theta, n_omega)
    start_cells = start_intersecting_cells(n_theta, n_omega)
    stay_outer_set = set(stay_outer_cells(n_theta, n_omega))

    # Identify all cells in StayOuterCells that have at least one stay_box_ok action
    stay_cands: list[int] = []
    flags = transitions.flags
    for cid in sorted(stay_outer_set):
        base = cid * N_ACTIONS
        for k in range(N_ACTIONS):
            fl = flags[base + k]
            if (fl & FLAG_STAY_BOX_OK) and not (fl & FLAG_OUT_OF_BOX):
                stay_cands.append(cid)
                break

    return GridContext(
        n_theta=n_theta,
        n_omega=n_omega,
        delta_num=delta_num,
        delta_den=delta_den,
        m_trig=m_trig,
        rho_theta_num=rho_theta_num,
        rho_theta_den=rho_theta_den,
        rho_omega_num=rho_omega_num,
        rho_omega_den=rho_omega_den,
        sin_table=sin_table,
        cos_table=cos_table,
        trig_table_sha256=trig_sha,
        transitions=transitions,
        bins_cache=bins_cache,
        w_range_cache=w_range_cache,
        goal_inside=goal_inside,
        goal_inside_set=set(goal_inside),
        goal_inter=goal_inter,
        start_cells=start_cells,
        start_cells_set=set(start_cells),
        stay_outer_set=stay_outer_set,
        stay_outer_cand_cells=stay_cands,
    )


def _table_axis_maps(
    ctx: GridContext, t_nt: int, t_nw: int
) -> tuple[list[list[int]], list[tuple[int, int]]]:
    """Exact precomputed table index maps matching exact_check_a._allowed_mask_table bit-for-bit."""
    n_theta = ctx.n_theta
    n_omega = ctx.n_omega
    rho_theta = Fraction(ctx.rho_theta_num, ctx.rho_theta_den)
    ds = rho_theta / (2 * PI_LO)

    ti_lists: list[list[int]] = []
    for i in range(n_theta):
        u_t_lo = t_nt * (Fraction(i, n_theta) - ds)
        u_t_hi = t_nt * (Fraction(i + 1, n_theta) + ds)
        ti_start = frac_floor(u_t_lo)
        ti_end = frac_floor(u_t_hi)
        if ti_end - ti_start + 1 >= t_nt:
            ti_lists.append(list(range(t_nt)))
        else:
            ti_lists.append(sorted({ti % t_nt for ti in range(ti_start, ti_end + 1)}))

    rho_omega = Fraction(ctx.rho_omega_num, ctx.rho_omega_den)
    half_w = Fraction(t_nw, 2)
    tj_ranges: list[tuple[int, int]] = []
    for j in range(n_omega):
        v_lo = max(Fraction(-1), Fraction(2 * j - n_omega, n_omega) - rho_omega)
        v_hi = min(Fraction(1), Fraction(2 * (j + 1) - n_omega, n_omega) + rho_omega)
        u_w_lo = (v_lo + 1) * half_w
        u_w_hi = (v_hi + 1) * half_w
        tj_start = max(0, frac_ceil(u_w_lo) - 1)
        tj_end = min(t_nw - 1, frac_floor(u_w_hi))
        if tj_start > tj_end:
            tj_start = max(0, min(t_nw - 1, frac_floor(u_w_lo)))
            tj_end = max(0, min(t_nw - 1, frac_floor(u_w_hi)))
        tj_ranges.append((tj_start, tj_end))

    return ti_lists, tj_ranges


def allowed_masks_for_table_fast(ctx: GridContext, ctrl: dict[str, Any]) -> list[int]:
    """Exact sound action masks for `table` / `small_table`, bit-identical to Checker A."""
    t_nt = int(ctrl["n_theta"])
    t_nw = int(ctrl["n_omega"])
    actions = ctrl["actions"]
    if len(actions) == t_nt and isinstance(actions[0], list):
        flat = [int(a) for row in actions for a in row]
    else:
        flat = [int(a) for a in actions]

    if ctrl.get("direct_cell_index", False) and t_nt == ctx.n_theta and t_nw == ctx.n_omega:
        return [1 << a for a in flat]

    ti_lists, tj_ranges = _table_axis_maps(ctx, t_nt, t_nw)
    n_omega = ctx.n_omega
    # Precompute row-wise OR bitmasks for each (ti, j)
    row_masks_by_ti: list[list[int]] = []
    for ti in range(t_nt):
        base = ti * t_nw
        row_m: list[int] = [0] * n_omega
        for j in range(n_omega):
            tj0, tj1 = tj_ranges[j]
            m = 0
            for tj in range(tj0, tj1 + 1):
                m |= 1 << flat[base + tj]
            row_m[j] = m
        row_masks_by_ti.append(row_m)

    out = [0] * ctx.n_cells
    for i in range(ctx.n_theta):
        tis = ti_lists[i]
        base_i = i * n_omega
        if len(tis) == 1:
            rm = row_masks_by_ti[tis[0]]
            out[base_i : base_i + n_omega] = rm
        else:
            rm0 = row_masks_by_ti[tis[0]]
            cur = list(rm0)
            for ti in tis[1:]:
                rm = row_masks_by_ti[ti]
                for j in range(n_omega):
                    cur[j] |= rm[j]
            out[base_i : base_i + n_omega] = cur
    return out


def _masks_from_w_segments_by_bin(
    ctx: GridContext,
    segments_by_bin: list[list[tuple[int, int, int]]],
) -> list[int]:
    """Assemble exact cell action bitmasks from per-bin sorted disjoint w_q segments (lo, hi, action)."""
    n_omega = ctx.n_omega
    w_ranges = ctx.w_range_cache
    m_trig = ctx.m_trig
    bin_row_masks: list[list[int]] = [[0] * n_omega for _ in range(m_trig)]

    for m in range(m_trig):
        segs = segments_by_bin[m]
        n_segs = len(segs)
        row_m = bin_row_masks[m]
        seg_idx = 0
        for j in range(n_omega):
            w_lo, w_hi = w_ranges[j]
            while seg_idx < n_segs and segs[seg_idx][1] < w_lo:
                seg_idx += 1
            k = seg_idx
            mask = 0
            while k < n_segs and segs[k][0] <= w_hi:
                mask |= 1 << segs[k][2]
                k += 1
            row_m[j] = mask

    out = [0] * ctx.n_cells
    for i in range(ctx.n_theta):
        bins = ctx.bins_cache[i]
        base_i = i * n_omega
        cur = list(bin_row_masks[bins[0]])
        for bm in bins[1:]:
            rm = bin_row_masks[bm]
            for j in range(n_omega):
                cur[j] |= rm[j]
        out[base_i : base_i + n_omega] = cur
    return out


def _segments_from_critical_points(
    crit_points: set[int],
    eval_fn: Callable[[int], int],
    w_min: int = -Q_SCALE,
    w_max: int = Q_SCALE,
) -> list[tuple[int, int, int]]:
    """Build exact disjoint sorted (lo, hi, action) segments covering [w_min, w_max].

    Every integer threshold transition boundary must be present in crit_points with +/-1 neighbors
    so eval_fn is provably constant across every open gap between consecutive critical points.
    """
    pts = sorted(p for p in crit_points if w_min <= p <= w_max)
    if not pts or pts[0] > w_min:
        pts.insert(0, w_min)
    if pts[-1] < w_max:
        pts.append(w_max)

    segs: list[tuple[int, int, int]] = []
    prev_p = pts[0]
    prev_act = eval_fn(prev_p)
    cur_lo = prev_p
    cur_hi = prev_p
    cur_act = prev_act

    for p in pts[1:]:
        if p > prev_p + 1:
            mid_act = eval_fn(prev_p + 1)
            if mid_act == cur_act:
                cur_hi = p - 1
            else:
                segs.append((cur_lo, cur_hi, cur_act))
                cur_lo = prev_p + 1
                cur_hi = p - 1
                cur_act = mid_act
        act_p = eval_fn(p)
        if act_p == cur_act:
            cur_hi = p
        else:
            segs.append((cur_lo, cur_hi, cur_act))
            cur_lo = p
            cur_hi = p
            cur_act = act_p
        prev_p = p

    segs.append((cur_lo, cur_hi, cur_act))
    return segs


def _add_crit(pts: set[int], val: int, w_min: int = -Q_SCALE, w_max: int = Q_SCALE) -> None:
    for d in (-1, 0, 1):
        v = val + d
        if w_min <= v <= w_max:
            pts.add(v)


def _add_quad_crit(pts: set[int], rhs: int, w_min: int = -Q_SCALE, w_max: int = Q_SCALE) -> None:
    """Add integer transition points where w^2 crosses rhs (exact via math.isqrt)."""
    if rhs < 0:
        return
    r = math.isqrt(rhs)
    _add_crit(pts, r, w_min, w_max)
    _add_crit(pts, -r, w_min, w_max)


def _add_linear_crit(
    pts: set[int],
    coeff: int,
    const_term: int,
    rhs: int,
    w_min: int = -Q_SCALE,
    w_max: int = Q_SCALE,
) -> None:
    """Add integer transition points where coeff * w + const_term crosses rhs."""
    if coeff == 0:
        return
    # Solve coeff * w = rhs - const_term
    num = rhs - const_term
    q = num // coeff
    _add_crit(pts, q, w_min, w_max)


def _add_cubic_monotone_roots(
    pts: set[int],
    k_e: int,
    c_term: int,
    thresholds: Sequence[int],
    w_min: int = -Q_SCALE,
    w_max: int = Q_SCALE,
) -> None:
    """Exact integer roots of -k_e * (w^2 + c_term) * w <= th on [w_min, w_max]."""
    if k_e == 0:
        return
    # f(w) = -k_e * (w^3 + c_term * w); f'(w) = -k_e * (3*w^2 + c_term).
    # Extrema at w = +-sqrt(-c_term / 3) when c_term < 0.
    bounds = [w_min, w_max]
    if c_term < 0:
        r = math.isqrt((-c_term) // 3)
        for v in (-r - 1, -r, -r + 1, r - 1, r, r + 1):
            if w_min < v < w_max:
                bounds.append(v)
                pts.add(v)
    bounds = sorted(set(bounds))

    def _f(w: int) -> int:
        return -k_e * (w * w + c_term) * w

    for idx in range(len(bounds) - 1):
        a = bounds[idx]
        b = bounds[idx + 1]
        if b - a <= 2:
            for v in range(a, b + 1):
                pts.add(v)
            continue
        fa = _f(a)
        fb = _f(b)
        inc = fb >= fa
        lo_v = fa if inc else fb
        hi_v = fb if inc else fa
        for th in thresholds:
            if th < lo_v or th > hi_v:
                continue
            lo = a
            hi = b
            while lo < hi:
                mid = (lo + hi) >> 1
                fm = _f(mid)
                if (fm <= th) if inc else (fm >= th):
                    lo = mid + 1
                else:
                    hi = mid
            _add_crit(pts, lo, w_min, w_max)


def allowed_masks_for_hand_fast(ctx: GridContext, ctrl: dict[str, Any]) -> list[int]:
    """Exact `"exact_enum"` action masks for `spec.py`-native `hand`, bit-identical to Checker A."""
    c_catch = ctrl["c_catch"]
    w_catch_max = ctrl["w_catch_max"]
    kp_s = ctrl["kp_s"]
    kd_w = ctrl["kd_w"]
    catch_th = ctrl["catch_thresholds"]
    e_cos_coeff = ctrl["e_cos_coeff"]
    e_band = ctrl["e_band"]
    w_min = min(r[0] for r in ctx.w_range_cache)
    w_max = max(r[1] for r in ctx.w_range_cache)

    segments_by_bin: list[list[tuple[int, int, int]]] = []
    for m in range(ctx.m_trig):
        s_q = ctx.sin_table[m]
        c_q = ctx.cos_table[m]
        pts: set[int] = {w_min, w_max}
        _add_crit(pts, 0, w_min, w_max)
        if c_q >= c_catch:
            _add_crit(pts, w_catch_max, w_min, w_max)
            _add_crit(pts, -w_catch_max, w_min, w_max)
            for th in catch_th:
                _add_linear_crit(pts, -kd_w, -kp_s * s_q, th, w_min, w_max)
        c_term = e_cos_coeff * (c_q - Q_SCALE)
        _add_quad_crit(pts, -e_band - c_term, w_min, w_max)
        _add_quad_crit(pts, e_band - c_term, w_min, w_max)

        segments_by_bin.append(
            _segments_from_critical_points(
                pts, lambda wq, sq=s_q, cq=c_q: eval_hand(ctrl, sq, cq, wq), w_min, w_max
            )
        )
    return _masks_from_w_segments_by_bin(ctx, segments_by_bin)


def allowed_masks_for_hand_af_fast(ctx: GridContext, ctrl: dict[str, Any]) -> list[int]:
    """Exact `"exact_enum"` action masks for `hand_af` over all (m, w_q) in B(i) x [w_lo, w_hi]."""
    c_catch = ctrl["c_catch"]
    w_catch_max = ctrl["w_catch_max"]
    e_catch_max = ctrl["e_catch_max"]
    kp_s = ctrl["kp_s"]
    kd_w = ctrl["kd_w"]
    catch_th = ctrl["catch_thresholds"]
    c_kick = ctrl["c_kick"]
    w_kick_max = ctrl["w_kick_max"]
    e_cos_coeff = ctrl["e_cos_coeff"]
    e_ref = ctrl["e_ref"]
    pm = ctrl.get("pump_mode", "proportional_sign")
    w_min = min(r[0] for r in ctx.w_range_cache)
    w_max = max(r[1] for r in ctx.w_range_cache)

    segments_by_bin: list[list[tuple[int, int, int]]] = []
    for m in range(ctx.m_trig):
        s_q = ctx.sin_table[m]
        c_q = ctx.cos_table[m]
        c_term = e_cos_coeff * (c_q - Q_SCALE) - e_ref
        pts: set[int] = {w_min, w_max}
        _add_crit(pts, 0, w_min, w_max)
        if c_q >= c_catch:
            _add_crit(pts, w_catch_max, w_min, w_max)
            _add_crit(pts, -w_catch_max, w_min, w_max)
            _add_quad_crit(pts, e_catch_max - c_term, w_min, w_max)
            _add_quad_crit(pts, -e_catch_max - c_term, w_min, w_max)
            for th in catch_th:
                _add_linear_crit(pts, -kd_w, -kp_s * s_q, th, w_min, w_max)
        if c_q <= c_kick:
            _add_crit(pts, w_kick_max, w_min, w_max)
            _add_crit(pts, -w_kick_max, w_min, w_max)
        if pm == "proportional_sign":
            k_e = ctrl["k_e"]
            if k_e > 0:
                for th in ctrl["pump_thresholds"]:
                    # For w_q > 0: -k_e * (w^2 + c_term) <= th  =>  w^2 >= -th/k_e - c_term
                    # For w_q < 0: +k_e * (w^2 + c_term) <= th  =>  w^2 <=  th/k_e - c_term
                    _add_quad_crit(pts, (-th) // k_e - c_term, w_min, w_max)
                    _add_quad_crit(pts, (-th + k_e - 1) // k_e - c_term, w_min, w_max)
                    _add_quad_crit(pts, th // k_e - c_term, w_min, w_max)
                    _add_quad_crit(pts, (th + k_e - 1) // k_e - c_term, w_min, w_max)
        elif pm == "proportional_vel":
            _add_cubic_monotone_roots(pts, ctrl["k_e"], c_term, ctrl["pump_thresholds"], w_min, w_max)
        else:
            e_band = ctrl["e_band"]
            _add_quad_crit(pts, -e_band - c_term, w_min, w_max)
            _add_quad_crit(pts, e_band - c_term, w_min, w_max)

        segments_by_bin.append(
            _segments_from_critical_points(
                pts, lambda wq, sq=s_q, cq=c_q: eval_hand_af(ctrl, sq, cq, wq), w_min, w_max
            )
        )
    return _masks_from_w_segments_by_bin(ctx, segments_by_bin)


def allowed_masks_for_tree_fast(ctx: GridContext, ctrl: dict[str, Any]) -> list[int]:
    """Exact sound action masks for `tree` (s_q,c_q,w_q) or `tree_mw` (m,w_q)."""
    kind = ctrl["kind"]
    nodes = ctrl["nodes"]
    root = int(ctrl.get("root", 0))
    is_mw = kind == "tree_mw"
    w_min = min(r[0] for r in ctx.w_range_cache)
    w_max = max(r[1] for r in ctx.w_range_cache)

    segments_by_bin: list[list[tuple[int, int, int]]] = []
    for m in range(ctx.m_trig):
        s_q = ctx.sin_table[m]
        c_q = ctx.cos_table[m]
        segs: list[tuple[int, int, int]] = []
        # Traverse tree in left-to-right order of w_q so emitted segments are already sorted!
        stack: list[tuple[int, int, int]] = [(root, w_min, w_max)]
        while stack:
            nid, lo, hi = stack.pop()
            node = nodes[nid]
            if "action" in node:
                act = int(node["action"])
                if segs and segs[-1][2] == act and segs[-1][1] + 1 == lo:
                    segs[-1] = (segs[-1][0], hi, act)
                else:
                    segs.append((lo, hi, act))
                continue
            feat = int(node["feature"])
            thresh = int(node["threshold"])
            if is_mw:
                if feat == 0:
                    nxt = int(node["left"]) if m <= thresh else int(node["right"])
                    stack.append((nxt, lo, hi))
                else:
                    if hi <= thresh:
                        stack.append((int(node["left"]), lo, hi))
                    elif lo > thresh:
                        stack.append((int(node["right"]), lo, hi))
                    else:
                        stack.append((int(node["right"]), thresh + 1, hi))
                        stack.append((int(node["left"]), lo, thresh))
            else:
                if feat == 0:
                    nxt = int(node["left"]) if s_q <= thresh else int(node["right"])
                    stack.append((nxt, lo, hi))
                elif feat == 1:
                    nxt = int(node["left"]) if c_q <= thresh else int(node["right"])
                    stack.append((nxt, lo, hi))
                else:
                    if hi <= thresh:
                        stack.append((int(node["left"]), lo, hi))
                    elif lo > thresh:
                        stack.append((int(node["right"]), lo, hi))
                    else:
                        stack.append((int(node["right"]), thresh + 1, hi))
                        stack.append((int(node["left"]), lo, thresh))
        segments_by_bin.append(segs)

    return _masks_from_w_segments_by_bin(ctx, segments_by_bin)


def allowed_masks_for_controller(ctx: GridContext, ctrl: dict[str, Any]) -> list[int]:
    """Dispatch exact sound cell action-mask computation for any rival controller kind."""
    kind = ctrl["kind"]
    if kind in ("table", "small_table"):
        return allowed_masks_for_table_fast(ctx, ctrl)
    if kind == "hand":
        return allowed_masks_for_hand_fast(ctx, ctrl)
    if kind == "hand_af":
        return allowed_masks_for_hand_af_fast(ctx, ctrl)
    if kind in ("tree", "tree_mw"):
        return allowed_masks_for_tree_fast(ctx, ctrl)
    raise ValueError(f"Unsupported controller kind in rivals evaluator: {kind!r}")


# ---------------------------------------------------------------------------
# Canonical Plan §2.5 Digests & Exact Cell-Mask Certification
# ---------------------------------------------------------------------------


def compute_canonical_mask_digests(
    ranks: Sequence[int],
    in_stay: Sequence[int] | bytearray,
    allowed_masks: Sequence[int],
) -> tuple[str, str]:
    """Compute Plan Section 2.5 canonical `cell_mask_sha256` (<BBH) and `allowed_mask_sha256` (<H)."""
    n_cells = len(ranks)
    h_cell = hashlib.sha256()
    h_allow = hashlib.sha256()
    pack_cell = struct.Struct("<BBH").pack
    pack_allow = struct.Struct("<H").pack

    chunk_c = bytearray()
    chunk_a = bytearray()
    for cid in range(n_cells):
        r = ranks[cid]
        if r >= 0:
            good = 1
            r_u16 = r if r < DP_INF else DP_INF - 1
        else:
            good = 0
            r_u16 = DP_INF
        st = 1 if in_stay[cid] else 0
        chunk_c += pack_cell(good, st, r_u16)
        chunk_a += pack_allow(allowed_masks[cid] & ALL_ACTIONS_MASK)
        if len(chunk_c) >= 65536:
            h_cell.update(chunk_c)
            h_allow.update(chunk_a)
            chunk_c.clear()
            chunk_a.clear()
    if chunk_c:
        h_cell.update(chunk_c)
        h_allow.update(chunk_a)
    return h_cell.hexdigest(), h_allow.hexdigest()


def certify_from_allowed_masks(
    ctx: GridContext,
    allowed_masks: list[int],
    *,
    return_arrays: bool = False,
) -> dict[str, Any]:
    """Run exact LFP reachability + GFP continuous-time stay + start-box BFS from allowed_masks.

    Produces bit-for-bit identical good_cells, ranks, stay_cells, and summary counts as
    `exact_check_a.certify_controller`.
    """
    n_theta = ctx.n_theta
    n_omega = ctx.n_omega
    n_cells = ctx.n_cells
    tg = ctx.transitions
    arr_ilo = tg.idx_lo
    arr_ihi = tg.idx_hi
    arr_jlo = tg.j_lo
    arr_jhi = tg.j_hi
    arr_flags = tg.flags

    goal_inside = ctx.goal_inside
    goal_inside_set = ctx.goal_inside_set
    goal_inter = ctx.goal_inter
    start_cells = ctx.start_cells
    stay_outer_set = ctx.stay_outer_set

    # Compactly store successors for every non-OOB cell
    succ_lists: list[list[int] | None] = [None] * n_cells
    stay_cand = bytearray(n_cells)

    for cid in range(n_cells):
        mask = allowed_masks[cid]
        if mask == 0:
            continue
        base_pos = cid * N_ACTIONS
        # Fast path: single allowed action (true on >85% of cells)
        if (mask & (mask - 1)) == 0:
            k = mask.bit_length() - 1
            pos = base_pos + k
            fl = arr_flags[pos]
            if fl & FLAG_OUT_OF_BOX:
                continue
            ilo = arr_ilo[pos]
            ihi = arr_ihi[pos]
            jlo = arr_jlo[pos]
            jhi = arr_jhi[pos]
            if ilo >= 0 and ihi < n_theta:
                succs: list[int] = []
                for im in range(ilo, ihi + 1):
                    b_im = im * n_omega
                    for jm in range(jlo, jhi + 1):
                        succs.append(b_im + jm)
                succ_lists[cid] = succs
            else:
                succ_lists[cid] = sorted(_iter_successors(ilo, ihi, jlo, jhi, n_theta, n_omega))
            if (fl & FLAG_STAY_BOX_OK) and cid in stay_outer_set:
                stay_cand[cid] = 1
        else:
            any_oob = False
            all_stay_ok = cid in stay_outer_set
            succ_set: set[int] = set()
            m_tmp = mask
            while m_tmp:
                lsb = m_tmp & -m_tmp
                k = lsb.bit_length() - 1
                m_tmp ^= lsb
                pos = base_pos + k
                fl = arr_flags[pos]
                if not (fl & FLAG_STAY_BOX_OK):
                    all_stay_ok = False
                if fl & FLAG_OUT_OF_BOX:
                    any_oob = True
                    break
                ilo = arr_ilo[pos]
                ihi = arr_ihi[pos]
                jlo = arr_jlo[pos]
                jhi = arr_jhi[pos]
                if ilo >= 0 and ihi < n_theta:
                    for im in range(ilo, ihi + 1):
                        b_im = im * n_omega
                        for jm in range(jlo, jhi + 1):
                            succ_set.add(b_im + jm)
                else:
                    succ_set.update(_iter_successors(ilo, ihi, jlo, jhi, n_theta, n_omega))
            if not any_oob:
                succ_lists[cid] = sorted(succ_set)
                if all_stay_ok:
                    stay_cand[cid] = 1

    # 1. Exact least fixed point for reachability (strictly decreasing step rank)
    ranks = [-1] * n_cells
    for g in goal_inside:
        ranks[g] = 0

    rem = array("i", [-1]) * n_cells
    preds: list[list[int]] = [[] for _ in range(n_cells)]
    for cid in range(n_cells):
        if cid in goal_inside_set:
            continue
        succs = succ_lists[cid]
        if succs is None or not succs:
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

    good_count = 0
    max_rank = -1
    for r in ranks:
        if r >= 0:
            good_count += 1
            if r > max_rank:
                max_rank = r

    # 2. Exact greatest fixed point for continuous-time stay-at-top forward invariance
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

    stay_count = sum(in_stay)
    stay_covers_goal = len(goal_inter) > 0 and all(in_stay[cid] for cid in goal_inter)

    # 3. Start box & reachable tube BFS (Plan Section 2.5 canonical definition)
    start_good_count = sum(1 for cid in start_cells if ranks[cid] >= 0)
    start_all_good = len(start_cells) > 0 and start_good_count == len(start_cells)
    max_rank_start_box = (
        max((ranks[cid] for cid in start_cells), default=-1) if start_all_good else -1
    )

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

    tube_from_start_cells = len(vis_to_goal) if start_all_good else 0

    cell_sha, allow_sha = compute_canonical_mask_digests(ranks, in_stay, allowed_masks)
    meets_s1 = (
        start_all_good
        and stay_covers_goal
        and (good_count * S1_GOOD_FRACTION_DEN >= n_cells * S1_GOOD_FRACTION_NUM)
    )

    res: dict[str, Any] = {
        "n_theta": n_theta,
        "n_omega": n_omega,
        "total_cells": n_cells,
        "good_cells": good_count,
        "good_fraction_num": good_count,
        "good_fraction_den": n_cells,
        "good_fraction": round(good_count / n_cells, 6) if n_cells else 0.0,
        "good_pct": round(100.0 * good_count / n_cells, 4) if n_cells else 0.0,
        "start_box_all_good": start_all_good,
        "start_box_good_cells": start_good_count,
        "start_box_total_cells": len(start_cells),
        "max_rank_overall": max_rank,
        "max_steps_from_start": max_rank_start_box,
        "stay_inv_cells": stay_count,
        "stay_invariant_covers_goal": stay_covers_goal,
        "goal_hit_cells_total": len(goal_inter),
        "goal_hit_cells_in_stay": sum(1 for cid in goal_inter if in_stay[cid]),
        "tube_from_start_cells": tube_from_start_cells,
        "reachable_to_goal_count": len(vis_to_goal),
        "tube_exits_box": tube_exits_box,
        "meets_s1_control_bar": meets_s1,
        "cell_mask_sha256": cell_sha,
        "allowed_mask_sha256": allow_sha,
    }
    if return_arrays:
        res["_ranks"] = ranks
        res["_in_stay"] = in_stay
        res["_allowed_masks"] = allowed_masks
    return res


def evaluate_rival_controller(
    ctx: GridContext,
    ctrl: dict[str, Any],
    *,
    return_arrays: bool = False,
) -> dict[str, Any]:
    """Validate and exactly evaluate any rival controller on ctx."""
    ok, errs = validate_rival_controller(ctrl)
    if not ok:
        raise ValueError(f"Invalid rival controller: {'; '.join(errs)}")
    masks = allowed_masks_for_controller(ctx, ctrl)
    return certify_from_allowed_masks(ctx, masks, return_arrays=return_arrays)


def build_rival_spec(ctx: GridContext, ctrl: dict[str, Any]) -> dict[str, Any]:
    """Build canonical JSON spec dict for Checker A / Checker B independent verification."""
    return make_spec(
        n_theta=ctx.n_theta,
        n_omega=ctx.n_omega,
        controller=ctrl,
        sin_table=ctx.sin_table,
        cos_table=ctx.cos_table,
        m_trig=ctx.m_trig,
        delta_num=ctx.delta_num,
        delta_den=ctx.delta_den,
        rho_theta_num=ctx.rho_theta_num,
        rho_theta_den=ctx.rho_theta_den,
        rho_omega_num=ctx.rho_omega_num,
        rho_omega_den=ctx.rho_omega_den,
        require_s1_weight_cap=False,
    )


def cross_verify_with_checker_a(
    ctx: GridContext,
    ctrl: dict[str, Any],
    fast_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Independently run exact_check_a.certify_controller & verify_certificate on native controllers."""
    kind = ctrl["kind"]
    if kind not in ("hand", "table", "small_table", "tree", "q411_mlp"):
        return {
            "checker_a_native": False,
            "verified": False,
            "note": f"Extended controller kind {kind!r} verified via exact Checker A TransitionGrid + exact_enum; ready for Checker B.",
        }
    spec = build_rival_spec(ctx, ctrl)
    cert = certify_controller(spec, transitions=ctx.transitions)
    if not cert["valid"]:
        raise RuntimeError(f"Checker A certify_controller failed for {kind}: {cert['violations']}")
    ver = verify_certificate(
        spec,
        cert,
        transitions=ctx.transitions,
        check_stay_covers_goal=False,
        require_start_covered=False,
        check_digest=True,
    )
    if not ver["valid"]:
        raise RuntimeError(f"Checker A verify_certificate failed for {kind}: {ver['violations']}")

    in_stay = bytearray(ctx.n_cells)
    for cid in cert["stay_cells"]:
        in_stay[cid] = 1
    cell_sha, allow_sha = compute_canonical_mask_digests(
        cert["ranks"], in_stay, cert["allowed_masks"]
    )
    if (
        cell_sha != fast_metrics["cell_mask_sha256"]
        or allow_sha != fast_metrics["allowed_mask_sha256"]
        or cert["summary"]["good_count"] != fast_metrics["good_cells"]
        or cert["summary"]["stay_count"] != fast_metrics["stay_inv_cells"]
    ):
        raise RuntimeError(
            f"Bit-parity mismatch between fast evaluator and exact_check_a on {kind}!"
        )
    return {
        "checker_a_native": True,
        "verified": True,
        "spec_digest": cert["spec_digest"],
        "cell_mask_sha256": cell_sha,
        "allowed_mask_sha256": allow_sha,
    }


def _trial_ranking_key(metrics: dict[str, Any]) -> tuple[int, int, int, int, int]:
    """Deterministic pre-registered selection priority for comparing trials within a class.

    Priority:
      1. Both start_box_all_good AND stay_invariant_covers_goal (necessary for S1).
      2. stay_invariant_covers_goal (continuous-time upright hold).
      3. start_box_all_good (full start box reaches upright).
      4. good_cells (total certified cells).
      5. -max_steps_from_start (faster swing-up on ties).
    """
    both = 1 if (metrics["start_box_all_good"] and metrics["stay_invariant_covers_goal"]) else 0
    stay = 1 if metrics["stay_invariant_covers_goal"] else 0
    start = 1 if metrics["start_box_all_good"] else 0
    good = int(metrics["good_cells"])
    ms = int(metrics["max_steps_from_start"])
    neg_steps = -ms if ms >= 0 else -10**9
    return (both, stay, start, good, neg_steps)


# ---------------------------------------------------------------------------
# Exact DP Value Iteration Engine (Competitor 2 + Teacher for Competitors 3 & 4)
# ---------------------------------------------------------------------------


@dataclass
class ExactDPResult:
    n_theta: int
    n_omega: int
    v_star: array  # uint16 [n_cells], DP_INF = unreachable
    q_star: array  # uint16 [n_cells * 9], worst-case steps 1 + max V(s), DP_INF = invalid/oob
    q_avg100: array  # uint32 [n_cells * 9], 100 * mean V(s) for smooth tie-breaking
    stay_inv: bytearray  # [n_cells], 1 iff in maximal control-invariant stay set StayInv*
    stay_safe_mask: array  # uint16 [n_cells], 9-bit mask of actions keeping c in StayInv*
    stay_covers_goal: bool
    dp_seconds: float


def _build_prefix_sum_2d(grid_vals: bytearray, n_theta: int, n_omega: int) -> array:
    """Build (n_theta + 1) x (n_omega + 1) 2D prefix sum for O(1) rectangle sum queries."""
    stride = n_omega + 1
    p = array("i", [0]) * ((n_theta + 1) * stride)
    for i in range(n_theta):
        row_src = i * n_omega
        row_cur = (i + 1) * stride
        row_prv = i * stride
        acc = 0
        for j in range(n_omega):
            acc += grid_vals[row_src + j]
            p[row_cur + j + 1] = p[row_prv + j + 1] + acc
    return p


def _rect_sum_wrapped(
    p: array, n_theta: int, n_omega: int, ilo: int, ihi: int, jlo: int, jhi: int
) -> int:
    """Exact O(1) sum over unwrapped angle range [ilo..ihi] (mod n_theta) x [jlo..jhi]."""
    stride = n_omega + 1
    j0 = jlo
    j1 = jhi + 1
    if ihi - ilo + 1 >= n_theta:
        return (
            p[n_theta * stride + j1]
            - p[n_theta * stride + j0]
            - p[j1]
            + p[j0]
        )
    if ilo >= 0 and ihi < n_theta:
        r0 = ilo * stride
        r1 = (ihi + 1) * stride
        return p[r1 + j1] - p[r1 + j0] - p[r0 + j1] + p[r0 + j0]
    # Split wrapped interval into at most 2 contiguous segments modulo n_theta
    total = 0
    if ilo < 0:
        # Part 1: [ilo + n_theta .. n_theta - 1]
        a0 = (ilo + n_theta) * stride
        a1 = n_theta * stride
        total += p[a1 + j1] - p[a1 + j0] - p[a0 + j1] + p[a0 + j0]
        if ihi >= 0:
            b1 = (ihi + 1) * stride
            total += p[b1 + j1] - p[b1 + j0] - p[j1] + p[j0]
    else:
        # ilo >= 0 and ihi >= n_theta
        a0 = ilo * stride
        a1 = n_theta * stride
        total += p[a1 + j1] - p[a1 + j0] - p[a0 + j1] + p[a0 + j0]
        b1 = (ihi - n_theta + 1) * stride
        total += p[b1 + j1] - p[b1 + j0] - p[j1] + p[j0]
    return total


def solve_exact_dp(ctx: GridContext) -> ExactDPResult:
    """Compute exact maximal StayInv*, exact backward V*, and exact Q*[c, k] on ctx."""
    t0 = time.perf_counter()
    n_theta = ctx.n_theta
    n_omega = ctx.n_omega
    n_cells = ctx.n_cells
    tg = ctx.transitions
    arr_ilo = tg.idx_lo
    arr_ihi = tg.idx_hi
    arr_jlo = tg.j_lo
    arr_jhi = tg.j_hi
    arr_flags = tg.flags

    # ------------------------------------------------------------------
    # Step 1: Exact maximal control-invariant stay set StayInv* (GFP)
    # ------------------------------------------------------------------
    stay_inv = bytearray(n_cells)
    for cid in ctx.stay_outer_cand_cells:
        stay_inv[cid] = 1

    active_stay = list(ctx.stay_outer_cand_cells)
    while True:
        changed = False
        next_active: list[int] = []
        for cid in active_stay:
            base = cid * N_ACTIONS
            has_safe = False
            for k in range(N_ACTIONS):
                pos = base + k
                fl = arr_flags[pos]
                if (fl & FLAG_OUT_OF_BOX) or not (fl & FLAG_STAY_BOX_OK):
                    continue
                ilo = arr_ilo[pos]
                ihi = arr_ihi[pos]
                jlo = arr_jlo[pos]
                jhi = arr_jhi[pos]
                ok_k = True
                if ilo >= 0 and ihi < n_theta:
                    for im in range(ilo, ihi + 1):
                        b_im = im * n_omega
                        for jm in range(jlo, jhi + 1):
                            if not stay_inv[b_im + jm]:
                                ok_k = False
                                break
                        if not ok_k:
                            break
                else:
                    for scid in _iter_successors(ilo, ihi, jlo, jhi, n_theta, n_omega):
                        if not stay_inv[scid]:
                            ok_k = False
                            break
                if ok_k:
                    has_safe = True
                    break
            if has_safe:
                next_active.append(cid)
            else:
                stay_inv[cid] = 0
                changed = True
        active_stay = next_active
        if not changed:
            break

    stay_safe_mask = array("H", [0]) * n_cells
    for cid in active_stay:
        base = cid * N_ACTIONS
        sm = 0
        for k in range(N_ACTIONS):
            pos = base + k
            fl = arr_flags[pos]
            if (fl & FLAG_OUT_OF_BOX) or not (fl & FLAG_STAY_BOX_OK):
                continue
            ilo = arr_ilo[pos]
            ihi = arr_ihi[pos]
            jlo = arr_jlo[pos]
            jhi = arr_jhi[pos]
            ok_k = True
            if ilo >= 0 and ihi < n_theta:
                for im in range(ilo, ihi + 1):
                    b_im = im * n_omega
                    for jm in range(jlo, jhi + 1):
                        if not stay_inv[b_im + jm]:
                            ok_k = False
                            break
                    if not ok_k:
                        break
            else:
                for scid in _iter_successors(ilo, ihi, jlo, jhi, n_theta, n_omega):
                    if not stay_inv[scid]:
                        ok_k = False
                        break
            if ok_k:
                sm |= 1 << k
        stay_safe_mask[cid] = sm

    stay_covers_goal = len(ctx.goal_inter) > 0 and all(stay_inv[c] for c in ctx.goal_inter)

    # ------------------------------------------------------------------
    # Step 2: Exact backward V* via O(1) 2D prefix sums + odd symmetry
    # ------------------------------------------------------------------
    v_star = array("H", [DP_INF]) * n_cells
    bad_grid = bytearray([1]) * n_cells
    frontier_grid = bytearray(n_cells)

    for g in ctx.goal_inside:
        v_star[g] = 0
        bad_grid[g] = 0
        frontier_grid[g] = 1

    half_i = (n_theta + 1) // 2
    nt_m1 = n_theta - 1
    nw_m1 = n_omega - 1

    # Precompute per-cell outer bounding box across all non-OOB actions for half-grid
    unsolved_half: list[tuple[int, int, int, int, int, int]] = []
    for i in range(half_i):
        base_i = i * n_omega
        for j in range(n_omega):
            cid = base_i + j
            if v_star[cid] == 0:
                continue
            base_pos = cid * N_ACTIONS
            o_ilo = 10**9
            o_ihi = -10**9
            o_jlo = 10**9
            o_jhi = -10**9
            has_any = False
            for k in range(N_ACTIONS):
                pos = base_pos + k
                if arr_flags[pos] & FLAG_OUT_OF_BOX:
                    continue
                has_any = True
                ilo = arr_ilo[pos]
                ihi = arr_ihi[pos]
                jlo = arr_jlo[pos]
                jhi = arr_jhi[pos]
                if ilo < o_ilo:
                    o_ilo = ilo
                if ihi > o_ihi:
                    o_ihi = ihi
                if jlo < o_jlo:
                    o_jlo = jlo
                if jhi > o_jhi:
                    o_jhi = jhi
            if has_any:
                cid_sym = (nt_m1 - i) * n_omega + (nw_m1 - j)
                unsolved_half.append((cid, cid_sym, o_ilo, o_ihi, o_jlo, o_jhi))

    # Action test order favoring extremes & neutral first for faster early break
    act_order = (0, 8, 4, 1, 7, 2, 6, 3, 5)
    step_r = 0
    has_frontier = len(ctx.goal_inside) > 0
    while has_frontier and unsolved_half:
        step_r += 1
        p_bad = _build_prefix_sum_2d(bad_grid, n_theta, n_omega)
        p_fr = _build_prefix_sum_2d(frontier_grid, n_theta, n_omega)

        newly_solved: list[int] = []
        next_unsolved: list[tuple[int, int, int, int, int, int]] = []
        for rec in unsolved_half:
            cid, cid_sym, o_ilo, o_ihi, o_jlo, o_jhi = rec
            if _rect_sum_wrapped(p_fr, n_theta, n_omega, o_ilo, o_ihi, o_jlo, o_jhi) == 0:
                next_unsolved.append(rec)
                continue
            base_pos = cid * N_ACTIONS
            solved = False
            for k in act_order:
                pos = base_pos + k
                if arr_flags[pos] & FLAG_OUT_OF_BOX:
                    continue
                if (
                    _rect_sum_wrapped(
                        p_bad,
                        n_theta,
                        n_omega,
                        arr_ilo[pos],
                        arr_ihi[pos],
                        arr_jlo[pos],
                        arr_jhi[pos],
                    )
                    == 0
                ):
                    solved = True
                    break
            if solved:
                newly_solved.append(cid)
                if cid_sym != cid:
                    newly_solved.append(cid_sym)
            else:
                next_unsolved.append(rec)

        frontier_grid = bytearray(n_cells)
        if not newly_solved:
            has_frontier = False
        else:
            for cid in newly_solved:
                v_star[cid] = step_r
                bad_grid[cid] = 0
                frontier_grid[cid] = 1
        unsolved_half = next_unsolved

    # ------------------------------------------------------------------
    # Step 3: Exact Q*[c, k] and soft average Q_avg100[c, k]
    # ------------------------------------------------------------------
    q_star = array("H", [DP_INF]) * (n_cells * N_ACTIONS)
    q_avg100 = array("I", [DP_INF * 100]) * (n_cells * N_ACTIONS)

    for i in range(half_i):
        i_sym = nt_m1 - i
        has_sym = i_sym != i
        base_i = i * n_omega
        base_i_sym = i_sym * n_omega
        for j in range(n_omega):
            cid = base_i + j
            cid_sym = base_i_sym + (nw_m1 - j)
            base_pos = cid * N_ACTIONS
            base_pos_sym = cid_sym * N_ACTIONS
            for k in range(N_ACTIONS):
                pos = base_pos + k
                if arr_flags[pos] & FLAG_OUT_OF_BOX:
                    continue
                ilo = arr_ilo[pos]
                ihi = arr_ihi[pos]
                jlo = arr_jlo[pos]
                jhi = arr_jhi[pos]
                vmax = 0
                vsum = 0
                cnt = 0
                if ilo >= 0 and ihi < n_theta:
                    for im in range(ilo, ihi + 1):
                        b_im = im * n_omega
                        for jm in range(jlo, jhi + 1):
                            vv = v_star[b_im + jm]
                            if vv > vmax:
                                vmax = vv
                            vsum += vv
                            cnt += 1
                else:
                    for scid in _iter_successors(ilo, ihi, jlo, jhi, n_theta, n_omega):
                        vv = v_star[scid]
                        if vv > vmax:
                            vmax = vv
                        vsum += vv
                        cnt += 1
                if vmax < DP_INF - 1 and cnt > 0:
                    qv = vmax + 1
                    qavg = 100 + (vsum * 100) // cnt
                    q_star[pos] = qv
                    q_avg100[pos] = qavg
                    if has_sym:
                        pos_sym = base_pos_sym + (8 - k)
                        q_star[pos_sym] = qv
                        q_avg100[pos_sym] = qavg

    return ExactDPResult(
        n_theta=n_theta,
        n_omega=n_omega,
        v_star=v_star,
        q_star=q_star,
        q_avg100=q_avg100,
        stay_inv=stay_inv,
        stay_safe_mask=stay_safe_mask,
        stay_covers_goal=stay_covers_goal,
        dp_seconds=round(time.perf_counter() - t0, 3),
    )


def _upright_pd_target_action(
    i: int, j: int, n_theta: int, n_omega: int, kp: float = 2.2, kd: float = 1.6
) -> int:
    """Smooth continuous PD reference torque index in 0..8 for upright tie-breaking."""
    th = ((2 * i + 1 - n_theta) / n_theta) * math.pi
    om = ((2 * j + 1 - n_omega) / n_omega) * (W_NUM / W_DEN)
    u = -kp * math.sin(th) - kd * om
    k = int(round(u * 10.0)) + 4
    if k < 0:
        return 0
    if k > 8:
        return 8
    return k


def _extract_dp_policy_variant(
    ctx: GridContext,
    dp: ExactDPResult,
    *,
    mode: str,
    stay_pd_kp: float = 2.2,
    stay_pd_kd: float = 1.6,
    nb_radius: int = 0,
    repair_passes: int = 0,
    mirror_sym: bool = False,
    penalty_bad: int = 2000,
    penalty_stay: int = 50000,
    regret_scale: int = 100,
) -> list[int]:
    """Extract a deterministic full-grid policy from ExactDPResult."""
    n_theta = ctx.n_theta
    n_omega = ctx.n_omega
    n_cells = ctx.n_cells
    v_star = dp.v_star
    q_star = dp.q_star
    q_avg100 = dp.q_avg100
    stay_inv = dp.stay_inv
    stay_safe = dp.stay_safe_mask
    goal_inter_set = set(ctx.goal_inter)
    nt_m1 = n_theta - 1
    nw_m1 = n_omega - 1

    # Precompute per-cell 9-action base costs once (avoids 9x redundant work in 3x3 loops)
    need_pd = mode in ("pd_stay", "soft_pd_stay", "nb_sum", "nb_max", "nb_repair")
    need_soft = mode in ("soft_avg", "soft_pd_stay", "nb_sum", "nb_repair")
    half_pen_bad = penalty_bad // 2
    base_cost = array("q", [0]) * (n_cells * N_ACTIONS)

    if mode == "canonical_baseline":
        for cid in range(n_cells):
            in_st = stay_inv[cid]
            sm = stay_safe[cid]
            bp = cid * N_ACTIONS
            for k in range(N_ACTIONS):
                qv = q_star[bp + k]
                base_cost[bp + k] = (0 if (not in_st or (sm & (1 << k))) else penalty_stay) + qv
    else:
        for cid in range(n_cells):
            bp = cid * N_ACTIONS
            vv = v_star[cid]
            in_st = stay_inv[cid]
            sm = stay_safe[cid]
            in_goal = cid in goal_inter_set
            k_pd = -1
            if in_st and need_pd:
                i_c, j_c = divmod(cid, n_omega)
                k_pd = _upright_pd_target_action(i_c, j_c, n_theta, n_omega, stay_pd_kp, stay_pd_kd)
            for k in range(N_ACTIONS):
                cost = 0
                if in_st:
                    if not (sm & (1 << k)):
                        cost += penalty_stay
                    elif k_pd >= 0:
                        diff = k - k_pd
                        cost += (diff if diff >= 0 else -diff) * 2
                qv = q_star[bp + k]
                if not in_goal:
                    if qv >= DP_INF:
                        cost += penalty_bad
                    else:
                        if vv < DP_INF:
                            if qv > vv:
                                cost += half_pen_bad + (qv - vv) * regret_scale
                            else:
                                cost += (qv - vv) * regret_scale
                        else:
                            cost += qv * regret_scale
                        if need_soft:
                            cost += q_avg100[bp + k] // 10
                elif qv >= DP_INF and not in_st:
                    cost += penalty_bad
                base_cost[bp + k] = cost

    actions = [4] * n_cells
    i_limit = (n_theta + 1) // 2 if mirror_sym else n_theta

    if nb_radius == 0:
        for i in range(i_limit):
            b_i = i * n_omega
            b_isym = (nt_m1 - i) * n_omega
            for j in range(n_omega):
                cid = b_i + j
                bp = cid * N_ACTIONS
                best_k = 0
                best_c = base_cost[bp]
                for k in range(1, N_ACTIONS):
                    c_val = base_cost[bp + k]
                    if c_val < best_c:
                        best_c = c_val
                        best_k = k
                actions[cid] = best_k
                if mirror_sym:
                    cid_sym = b_isym + (nw_m1 - j)
                    if cid_sym != cid:
                        actions[cid_sym] = 8 - best_k
    else:
        is_nb_max = mode == "nb_max"
        for i in range(i_limit):
            i_nbs = [(i + di) % n_theta for di in range(-nb_radius, nb_radius + 1)]
            b_i = i * n_omega
            b_isym = (nt_m1 - i) * n_omega
            for j in range(n_omega):
                j_nbs = [
                    j + dj
                    for dj in range(-nb_radius, nb_radius + 1)
                    if 0 <= j + dj < n_omega
                ]
                cid = b_i + j
                nb_bps = [(ii * n_omega + jj) * N_ACTIONS for ii in i_nbs for jj in j_nbs]
                center_bp = cid * N_ACTIONS
                best_k = 0
                best_score = 10**18
                if is_nb_max:
                    for k in range(N_ACTIONS):
                        sc = 0
                        tie = 0
                        for nbp in nb_bps:
                            c_nb = base_cost[nbp + k]
                            if c_nb > sc:
                                sc = c_nb
                            tie += c_nb
                        score = sc * 1000 + tie
                        if score < best_score:
                            best_score = score
                            best_k = k
                else:
                    for k in range(N_ACTIONS):
                        score = 2 * base_cost[center_bp + k]
                        for nbp in nb_bps:
                            score += base_cost[nbp + k]
                        if score < best_score:
                            best_score = score
                            best_k = k
                actions[cid] = best_k
                if mirror_sym:
                    cid_sym = b_isym + (nw_m1 - j)
                    if cid_sym != cid:
                        actions[cid_sym] = 8 - best_k

    # Optional iterative sensor-conflict repair passes (strictly deterministic)
    for _ in range(repair_passes):
        # Compute per-cell action validity under current neighbors, and smooth away conflicts
        # that cause an adjacent stay or good cell to lose a valid action.
        new_actions = list(actions)
        for i in range(n_theta):
            if mirror_sym and i >= (n_theta + 1) // 2:
                continue
            i_nbs = ((i - 1) % n_theta, i, (i + 1) % n_theta)
            for j in range(n_omega):
                j_nbs = [jj for jj in (j - 1, j, j + 1) if 0 <= jj < n_omega]
                cid = i * n_omega + j
                cur_k = actions[cid]
                # Check if cur_k hurts any 3x3 neighbor (either breaking stay_inv or non-decreasing rank)
                hurts = False
                for ii in i_nbs:
                    b_ii = ii * n_omega
                    for jj in j_nbs:
                        ncid = b_ii + jj
                        if stay_inv[ncid] and not (stay_safe[ncid] & (1 << cur_k)):
                            hurts = True
                            break
                        nv = v_star[ncid]
                        if nv < DP_INF and nv > 0 and q_star[ncid * N_ACTIONS + cur_k] > nv:
                            hurts = True
                            break
                    if hurts:
                        break
                if not hurts:
                    continue
                # Pick action k minimizing total harmed neighbors (with stay harm prioritized)
                best_k = cur_k
                best_pen = 10**18
                for k in range(N_ACTIONS):
                    pen = 0
                    for ii in i_nbs:
                        b_ii = ii * n_omega
                        for jj in j_nbs:
                            ncid = b_ii + jj
                            if stay_inv[ncid] and not (stay_safe[ncid] & (1 << k)):
                                pen += 10000
                            nv = v_star[ncid]
                            if nv < DP_INF and nv > 0:
                                qv = q_star[ncid * N_ACTIONS + k]
                                if qv >= DP_INF:
                                    pen += 500
                                elif qv > nv:
                                    pen += 100 + (qv - nv)
                            elif q_star[ncid * N_ACTIONS + k] >= DP_INF:
                                pen += 10
                    # Mild smoothness preference toward neighbor median
                    nb_sum = sum(actions[ii * n_omega + jj] for ii in i_nbs for jj in j_nbs)
                    pen = pen * 100 + abs(k * len(i_nbs) * len(j_nbs) - nb_sum)
                    if pen < best_pen:
                        best_pen = pen
                        best_k = k
                new_actions[cid] = best_k
                if mirror_sym:
                    cid_sym = (nt_m1 - i) * n_omega + (nw_m1 - j)
                    if cid_sym != cid:
                        new_actions[cid_sym] = 8 - best_k
        actions = new_actions

    return actions


# ---------------------------------------------------------------------------
# Competitor 1: Hand-Designed Energy Pumping + PD Catch + Rest Kick
# ---------------------------------------------------------------------------


def _make_hand_native(
    *,
    c_catch: int,
    w_catch_max: int,
    kp: float,
    kd: float,
    e_cos_coeff: int,
    e_band: int,
    pump_hi: int = 8,
    pump_lo: int = 0,
    brake_hi: int = 8,
    brake_lo: int = 0,
) -> dict[str, Any]:
    """Construct a spec.py-native `hand` controller with exact nearest-torque PD thresholds."""
    # u = -kp*sin(th) - kd*om; score = -kp_s*s_q - kd_w*w_q = 204800 * u
    # Half-step 0.05 -> step = 10240.
    kp_s = int(round(100.0 * kp))
    kd_w = int(round(250.0 * kd))
    step = 10240
    catch_th = [(-7 + 2 * k) * step for k in range(8)]
    return {
        "kind": "hand",
        "c_catch": c_catch,
        "w_catch_max": w_catch_max,
        "kp_s": kp_s,
        "kd_w": kd_w,
        "catch_thresholds": catch_th,
        "e_cos_coeff": e_cos_coeff,
        "e_band": e_band,
        "pump_hi_action": pump_hi,
        "pump_lo_action": pump_lo,
        "coast_action": 4,
        "brake_hi_action": brake_hi,
        "brake_lo_action": brake_lo,
    }


def _make_hand_af(
    *,
    c_catch: int,
    w_catch_max: int,
    e_catch_max: int,
    kp: float,
    kd: float,
    c_kick: int,
    w_kick_max: int,
    kick_action: int,
    e_cos_coeff: int,
    e_ref: int,
    pump_mode: str,
    k_e: int = 1,
    e_full_torque: int = 160000,
    e_band: int = 40000,
) -> dict[str, Any]:
    """Construct an Astrom-Furuta `hand_af` controller with exact sign(0)=0 and rest kick."""
    kp_s = int(round(100.0 * kp))
    kd_w = int(round(250.0 * kd))
    c_step = 10240
    catch_th = [(-7 + 2 * k) * c_step for k in range(8)]
    ctrl: dict[str, Any] = {
        "kind": "hand_af",
        "c_catch": c_catch,
        "w_catch_max": w_catch_max,
        "e_catch_max": e_catch_max,
        "kp_s": kp_s,
        "kd_w": kd_w,
        "catch_thresholds": catch_th,
        "c_kick": c_kick,
        "w_kick_max": w_kick_max,
        "kick_action": kick_action,
        "e_cos_coeff": e_cos_coeff,
        "e_ref": e_ref,
        "pump_mode": pump_mode,
    }
    if pump_mode in ("proportional_sign", "proportional_vel"):
        # Map score = -k_e * e_val * sign(w) (or * w) to 0..8 where full torque 0.4
        # triggers at 7*p_step (midpoint between 0.3 and 0.4 is 0.35 -> 7/8 of full).
        p_step = max(1, (k_e * e_full_torque) // 8)
        ctrl["k_e"] = k_e
        ctrl["pump_thresholds"] = [(-7 + 2 * k) * p_step for k in range(8)]
    else:
        ctrl["e_band"] = e_band
        ctrl["pump_hi_action"] = 8
        ctrl["pump_lo_action"] = 0
        ctrl["coast_action"] = 4
        ctrl["brake_hi_action"] = 8
        ctrl["brake_lo_action"] = 0
    return ctrl


def build_hand_trial_specs(budget: int = DEFAULT_TRIAL_BUDGET) -> list[tuple[str, dict[str, Any]]]:
    """Pre-registered 20 physics-grounded Competitor 1 trials (zero unlogged pre-screening)."""
    all_trials: list[tuple[str, dict[str, Any]]] = [
        # Trials 1..10: spec.py-native `hand` (bang-coast-bang + PD catch)
        (
            "hand_native_01_homoclinic_base",
            _make_hand_native(c_catch=1924, w_catch_max=655, kp=2.0, kd=1.5, e_cos_coeff=655, e_band=35000),
        ),
        (
            "hand_native_02_tight_band",
            _make_hand_native(c_catch=1924, w_catch_max=655, kp=2.2, kd=1.6, e_cos_coeff=655, e_band=15000),
        ),
        (
            "hand_native_03_zero_band_bangbang",
            _make_hand_native(c_catch=1924, w_catch_max=655, kp=2.2, kd=1.6, e_cos_coeff=655, e_band=0),
        ),
        (
            "hand_native_04_wide_catch_stiff_pd",
            _make_hand_native(c_catch=1844, w_catch_max=819, kp=2.5, kd=1.8, e_cos_coeff=655, e_band=45000),
        ),
        (
            "hand_native_05_wider_catch_high_d",
            _make_hand_native(c_catch=1746, w_catch_max=900, kp=2.4, kd=2.0, e_cos_coeff=655, e_band=60000),
        ),
        (
            "hand_native_06_higher_energy_bias",
            _make_hand_native(c_catch=1844, w_catch_max=819, kp=2.2, kd=1.7, e_cos_coeff=640, e_band=35000),
        ),
        (
            "hand_native_07_lower_energy_bias",
            _make_hand_native(c_catch=1844, w_catch_max=819, kp=2.2, kd=1.7, e_cos_coeff=670, e_band=35000),
        ),
        (
            "hand_native_08_broad_band_pd3",
            _make_hand_native(c_catch=1844, w_catch_max=737, kp=3.0, kd=2.1, e_cos_coeff=655, e_band=90000),
        ),
        (
            "hand_native_09_gentle_pd_wide_catch",
            _make_hand_native(c_catch=1746, w_catch_max=819, kp=1.8, kd=1.5, e_cos_coeff=650, e_band=50000),
        ),
        (
            "hand_native_10_very_wide_catch",
            _make_hand_native(c_catch=1630, w_catch_max=983, kp=2.6, kd=2.1, e_cos_coeff=655, e_band=40000),
        ),
        # Trials 11..20: Astrom-Furuta `hand_af` (proportional pumping + sign(0)=0 + rest kick)
        (
            "hand_af_11_prop_sign_base",
            _make_hand_af(
                c_catch=1924, w_catch_max=655, e_catch_max=400000, kp=2.2, kd=1.6,
                c_kick=-1950, w_kick_max=120, kick_action=8, e_cos_coeff=655, e_ref=0,
                pump_mode="proportional_sign", k_e=1, e_full_torque=160000,
            ),
        ),
        (
            "hand_af_12_prop_sign_sharp",
            _make_hand_af(
                c_catch=1844, w_catch_max=819, e_catch_max=500000, kp=2.4, kd=1.8,
                c_kick=-1950, w_kick_max=120, kick_action=8, e_cos_coeff=655, e_ref=0,
                pump_mode="proportional_sign", k_e=1, e_full_torque=80000,
            ),
        ),
        (
            "hand_af_13_prop_sign_smooth",
            _make_hand_af(
                c_catch=1844, w_catch_max=819, e_catch_max=600000, kp=2.2, kd=1.7,
                c_kick=-1900, w_kick_max=160, kick_action=8, e_cos_coeff=655, e_ref=0,
                pump_mode="proportional_sign", k_e=1, e_full_torque=320000,
            ),
        ),
        (
            "hand_af_14_prop_sign_eref_pos",
            _make_hand_af(
                c_catch=1844, w_catch_max=819, e_catch_max=500000, kp=2.5, kd=1.9,
                c_kick=-1950, w_kick_max=120, kick_action=8, e_cos_coeff=655, e_ref=25000,
                pump_mode="proportional_sign", k_e=1, e_full_torque=140000,
            ),
        ),
        (
            "hand_af_15_prop_sign_eref_neg",
            _make_hand_af(
                c_catch=1844, w_catch_max=819, e_catch_max=500000, kp=2.5, kd=1.9,
                c_kick=-1950, w_kick_max=120, kick_action=8, e_cos_coeff=655, e_ref=-25000,
                pump_mode="proportional_sign", k_e=1, e_full_torque=140000,
            ),
        ),
        (
            "hand_af_16_prop_sign_wide_catch",
            _make_hand_af(
                c_catch=1746, w_catch_max=900, e_catch_max=700000, kp=2.6, kd=2.0,
                c_kick=-1900, w_kick_max=140, kick_action=8, e_cos_coeff=655, e_ref=0,
                pump_mode="proportional_sign", k_e=1, e_full_torque=120000,
            ),
        ),
        (
            "hand_af_17_prop_vel_base",
            _make_hand_af(
                c_catch=1844, w_catch_max=819, e_catch_max=500000, kp=2.2, kd=1.7,
                c_kick=-1900, w_kick_max=160, kick_action=8, e_cos_coeff=655, e_ref=0,
                pump_mode="proportional_vel", k_e=1, e_full_torque=160000 * 600,
            ),
        ),
        (
            "hand_af_18_prop_vel_high_gain",
            _make_hand_af(
                c_catch=1746, w_catch_max=900, e_catch_max=600000, kp=2.5, kd=1.9,
                c_kick=-1850, w_kick_max=200, kick_action=8, e_cos_coeff=655, e_ref=0,
                pump_mode="proportional_vel", k_e=1, e_full_torque=80000 * 400,
            ),
        ),
        (
            "hand_af_19_bang_sign0_kick",
            _make_hand_af(
                c_catch=1844, w_catch_max=819, e_catch_max=500000, kp=2.4, kd=1.8,
                c_kick=-1950, w_kick_max=120, kick_action=8, e_cos_coeff=655, e_ref=0,
                pump_mode="bang_coast_sign0", e_band=35000,
            ),
        ),
        (
            "hand_af_20_bang_sign0_wide",
            _make_hand_af(
                c_catch=1746, w_catch_max=900, e_catch_max=650000, kp=2.6, kd=2.0,
                c_kick=-1900, w_kick_max=160, kick_action=8, e_cos_coeff=655, e_ref=0,
                pump_mode="bang_coast_sign0", e_band=60000,
            ),
        ),
    ]
    if budget < len(all_trials):
        # For smoke mode, keep balanced mix of native `hand` and `hand_af`
        half = max(1, budget // 2)
        return all_trials[:half] + all_trials[10 : 10 + (budget - half)]
    return all_trials[:budget]


def run_competitor_hand(
    ctx_fine: GridContext,
    ctx_coarse: GridContext,
    *,
    budget: int = DEFAULT_TRIAL_BUDGET,
) -> dict[str, Any]:
    """Run Competitor 1 (hand-designed energy pumping + PD catch + rest kick) with logged trials."""
    t_start = time.perf_counter()
    specs = build_hand_trial_specs(budget=budget)
    trials_log: list[dict[str, Any]] = []

    best_overall: tuple[tuple[int, ...], dict[str, Any], dict[str, Any]] | None = None
    best_native: tuple[tuple[int, ...], dict[str, Any], dict[str, Any]] | None = None
    best_af: tuple[tuple[int, ...], dict[str, Any], dict[str, Any]] | None = None

    for idx, (label, ctrl) in enumerate(specs, start=1):
        t0 = time.perf_counter()
        mem = compute_memory_accounting(ctrl, m_trig=ctx_fine.m_trig)
        m_coarse = evaluate_rival_controller(ctx_coarse, ctrl)
        m_fine = evaluate_rival_controller(ctx_fine, ctrl)
        elapsed = round(time.perf_counter() - t0, 3)

        rec = {
            "trial_id": idx,
            "label": label,
            "controller_kind": ctrl["kind"],
            "ibp_mode": "exact_enum",
            "params": ctrl,
            "memory": mem,
            "coarse_grid_metrics": {
                "n_theta": ctx_coarse.n_theta,
                "n_omega": ctx_coarse.n_omega,
                "good_cells": m_coarse["good_cells"],
                "good_pct": m_coarse["good_pct"],
                "start_box_all_good": m_coarse["start_box_all_good"],
                "stay_invariant_covers_goal": m_coarse["stay_invariant_covers_goal"],
            },
            "fine_grid_metrics": m_fine,
            "elapsed_s": elapsed,
        }
        trials_log.append(rec)

        rkey = _trial_ranking_key(m_fine)
        if best_overall is None or rkey > best_overall[0]:
            best_overall = (rkey, rec, ctrl)
        if ctrl["kind"] == "hand" and (best_native is None or rkey > best_native[0]):
            best_native = (rkey, rec, ctrl)
        if ctrl["kind"] == "hand_af" and (best_af is None or rkey > best_af[0]):
            best_af = (rkey, rec, ctrl)

    assert best_overall is not None
    native_xcheck = (
        cross_verify_with_checker_a(ctx_fine, best_native[2], best_native[1]["fine_grid_metrics"])
        if best_native is not None
        else {"checker_a_native": False, "verified": False}
    )

    return {
        "competitor": "hand_rule",
        "trials_budget": budget,
        "trials_logged": len(trials_log),
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "best_trial_id": best_overall[1]["trial_id"],
        "best_label": best_overall[1]["label"],
        "best_controller_kind": best_overall[2]["kind"],
        "best_metrics": best_overall[1]["fine_grid_metrics"],
        "best_memory": best_overall[1]["memory"],
        "best_controller": best_overall[2],
        "best_native_hand": (
            {
                "trial_id": best_native[1]["trial_id"],
                "label": best_native[1]["label"],
                "metrics": best_native[1]["fine_grid_metrics"],
                "memory": best_native[1]["memory"],
                "controller": best_native[2],
                "checker_a_cross_check": native_xcheck,
            }
            if best_native is not None
            else None
        ),
        "best_hand_af": (
            {
                "trial_id": best_af[1]["trial_id"],
                "label": best_af[1]["label"],
                "metrics": best_af[1]["fine_grid_metrics"],
                "memory": best_af[1]["memory"],
                "controller": best_af[2],
            }
            if best_af is not None
            else None
        ),
        "trials": trials_log,
    }


# ---------------------------------------------------------------------------
# Competitor 2: Full Torque Lookup Table (Exact DP: Fair 2a & Oracle 2b)
# ---------------------------------------------------------------------------


def build_full_table_trial_configs(budget: int = DEFAULT_TRIAL_BUDGET) -> list[dict[str, Any]]:
    """Pre-registered policy-extraction variants for Competitor 2a (<= 20 trials)."""
    configs: list[dict[str, Any]] = [
        {"label": "ft_01_canonical_baseline", "mode": "canonical_baseline", "nb_radius": 0, "repair_passes": 0, "mirror_sym": False},
        {"label": "ft_02_pd_stay_smooth", "mode": "pd_stay", "nb_radius": 0, "repair_passes": 0, "mirror_sym": True, "stay_pd_kp": 2.2, "stay_pd_kd": 1.6},
        {"label": "ft_03_soft_avg_sym", "mode": "soft_pd_stay", "nb_radius": 0, "repair_passes": 0, "mirror_sym": True, "stay_pd_kp": 2.2, "stay_pd_kd": 1.6},
        {"label": "ft_04_soft_avg_kp25", "mode": "soft_pd_stay", "nb_radius": 0, "repair_passes": 0, "mirror_sym": True, "stay_pd_kp": 2.5, "stay_pd_kd": 1.8},
        {"label": "ft_05_nb1_sum_sym", "mode": "nb_sum", "nb_radius": 1, "repair_passes": 0, "mirror_sym": True, "stay_pd_kp": 2.2, "stay_pd_kd": 1.6},
        {"label": "ft_06_nb1_max_sym", "mode": "nb_max", "nb_radius": 1, "repair_passes": 0, "mirror_sym": True, "stay_pd_kp": 2.2, "stay_pd_kd": 1.6},
        {"label": "ft_07_nb1_sum_repair1", "mode": "nb_repair", "nb_radius": 1, "repair_passes": 1, "mirror_sym": True, "stay_pd_kp": 2.2, "stay_pd_kd": 1.6},
        {"label": "ft_08_nb1_sum_repair2", "mode": "nb_repair", "nb_radius": 1, "repair_passes": 2, "mirror_sym": True, "stay_pd_kp": 2.2, "stay_pd_kd": 1.6},
        {"label": "ft_09_nb1_sum_repair3", "mode": "nb_repair", "nb_radius": 1, "repair_passes": 3, "mirror_sym": True, "stay_pd_kp": 2.4, "stay_pd_kd": 1.8},
        {"label": "ft_10_nb1_max_repair2", "mode": "nb_max", "nb_radius": 1, "repair_passes": 2, "mirror_sym": True, "stay_pd_kp": 2.4, "stay_pd_kd": 1.8},
        {"label": "ft_11_nb1_sum_high_stay_pen", "mode": "nb_repair", "nb_radius": 1, "repair_passes": 2, "mirror_sym": True, "penalty_stay": 200000, "penalty_bad": 4000},
        {"label": "ft_12_nb1_sum_low_regret", "mode": "nb_repair", "nb_radius": 1, "repair_passes": 2, "mirror_sym": True, "regret_scale": 25, "penalty_bad": 3000},
        {"label": "ft_13_nb1_sum_free_repair2", "mode": "nb_repair", "nb_radius": 1, "repair_passes": 2, "mirror_sym": False, "stay_pd_kp": 2.2, "stay_pd_kd": 1.6},
        {"label": "ft_14_nb1_max_free_repair2", "mode": "nb_max", "nb_radius": 1, "repair_passes": 2, "mirror_sym": False, "stay_pd_kp": 2.2, "stay_pd_kd": 1.6},
        {"label": "ft_15_soft_repair2", "mode": "soft_pd_stay", "nb_radius": 0, "repair_passes": 2, "mirror_sym": True, "stay_pd_kp": 2.2, "stay_pd_kd": 1.6},
        {"label": "ft_16_soft_repair4", "mode": "soft_pd_stay", "nb_radius": 0, "repair_passes": 4, "mirror_sym": True, "stay_pd_kp": 2.5, "stay_pd_kd": 1.9},
        {"label": "ft_17_pd_stay_kp30_repair2", "mode": "nb_repair", "nb_radius": 1, "repair_passes": 2, "mirror_sym": True, "stay_pd_kp": 3.0, "stay_pd_kd": 2.1},
        {"label": "ft_18_pd_stay_kp18_repair2", "mode": "nb_repair", "nb_radius": 1, "repair_passes": 2, "mirror_sym": True, "stay_pd_kp": 1.8, "stay_pd_kd": 1.4},
        {"label": "ft_19_nb1_sum_repair4", "mode": "nb_repair", "nb_radius": 1, "repair_passes": 4, "mirror_sym": True, "stay_pd_kp": 2.2, "stay_pd_kd": 1.6, "penalty_bad": 5000},
        {"label": "ft_20_nb1_max_repair3", "mode": "nb_max", "nb_radius": 1, "repair_passes": 3, "mirror_sym": True, "stay_pd_kp": 2.2, "stay_pd_kd": 1.6, "penalty_bad": 5000},
    ]
    return configs[:budget]


def run_competitor_full_table(
    ctx: GridContext,
    dp: ExactDPResult,
    *,
    budget: int = DEFAULT_TRIAL_BUDGET,
) -> dict[str, Any]:
    """Run Competitor 2: exact DP full lookup table (fair sensor-rounded 2a + oracle ceiling 2b)."""
    t_start = time.perf_counter()

    # (2b) Zero-sensor-noise oracle ceiling (direct_cell_index = True)
    oracle_actions = _extract_dp_policy_variant(
        ctx, dp, mode="canonical_baseline", nb_radius=0, repair_passes=0, mirror_sym=False
    )
    oracle_ctrl = {
        "kind": "table",
        "n_theta": ctx.n_theta,
        "n_omega": ctx.n_omega,
        "actions": oracle_actions,
        "direct_cell_index": True,
    }
    oracle_mem = compute_memory_accounting(
        oracle_ctrl, m_trig=ctx.m_trig, table_encoding="nibble_4bit", mirror_symmetric=False
    )
    oracle_metrics = evaluate_rival_controller(ctx, oracle_ctrl)
    oracle_xcheck = cross_verify_with_checker_a(ctx, oracle_ctrl, oracle_metrics)

    # (2a) Fair sensor-rounded check (direct_cell_index = False), <= 20 logged variants
    cfgs = build_full_table_trial_configs(budget=budget)
    trials_log: list[dict[str, Any]] = []
    best_fair: tuple[tuple[int, ...], dict[str, Any], dict[str, Any]] | None = None

    for idx, cfg in enumerate(cfgs, start=1):
        t0 = time.perf_counter()
        kw = {k: v for k, v in cfg.items() if k != "label"}
        acts = _extract_dp_policy_variant(ctx, dp, **kw)
        ctrl = {
            "kind": "table",
            "n_theta": ctx.n_theta,
            "n_omega": ctx.n_omega,
            "actions": acts,
            "direct_cell_index": False,
        }
        mem = compute_memory_accounting(
            ctrl, m_trig=ctx.m_trig, table_encoding="nibble_4bit", mirror_symmetric=False
        )
        metrics = evaluate_rival_controller(ctx, ctrl)
        elapsed = round(time.perf_counter() - t0, 3)

        rec = {
            "trial_id": idx,
            "label": cfg["label"],
            "config": cfg,
            "memory": mem,
            "fine_grid_metrics": metrics,
            "elapsed_s": elapsed,
        }
        trials_log.append(rec)
        rkey = _trial_ranking_key(metrics)
        if best_fair is None or rkey > best_fair[0]:
            best_fair = (rkey, rec, ctrl)

    assert best_fair is not None
    fair_xcheck = cross_verify_with_checker_a(ctx, best_fair[2], best_fair[1]["fine_grid_metrics"])

    return {
        "competitor": "full_table",
        "dp_seconds": dp.dp_seconds,
        "trials_budget": budget,
        "trials_logged": len(trials_log),
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "best_trial_id": best_fair[1]["trial_id"],
        "best_label": best_fair[1]["label"],
        "best_metrics": best_fair[1]["fine_grid_metrics"],
        "best_memory": best_fair[1]["memory"],
        "best_controller": best_fair[2],
        "checker_a_cross_check": fair_xcheck,
        "oracle_zero_sensor_noise": {
            "metrics": oracle_metrics,
            "memory": oracle_mem,
            "controller": oracle_ctrl,
            "checker_a_cross_check": oracle_xcheck,
        },
        "trials": trials_log,
    }


# ---------------------------------------------------------------------------
# Competitor 3: Memory-Matched Axis-Aligned Binary Decision Tree
# ---------------------------------------------------------------------------


def _prune_redundant_tree_nodes(nodes: list[dict[str, Any]], root: int) -> tuple[list[dict[str, Any]], int]:
    """Bottom-up exact post-pruning: collapse subtrees whose two leaves choose the same action."""
    def _simplify(idx: int) -> dict[str, Any]:
        nd = nodes[idx]
        if "action" in nd:
            return {"action": int(nd["action"])}
        left_sub = _simplify(int(nd["left"]))
        right_sub = _simplify(int(nd["right"]))
        if "action" in left_sub and "action" in right_sub and left_sub["action"] == right_sub["action"]:
            return {"action": left_sub["action"]}
        return {
            "feature": int(nd["feature"]),
            "threshold": int(nd["threshold"]),
            "left_sub": left_sub,
            "right_sub": right_sub,
        }

    tree_obj = _simplify(root)
    new_nodes: list[dict[str, Any]] = []

    def _emit(obj: dict[str, Any]) -> int:
        my_id = len(new_nodes)
        if "action" in obj:
            new_nodes.append({"action": obj["action"]})
            return my_id
        new_nodes.append({})
        l_id = _emit(obj["left_sub"])
        r_id = _emit(obj["right_sub"])
        new_nodes[my_id] = {
            "feature": obj["feature"],
            "threshold": obj["threshold"],
            "left": l_id,
            "right": r_id,
        }
        return my_id

    new_root = _emit(tree_obj)
    return new_nodes, new_root


def _build_tree_training_dataset(
    ctx_coarse: GridContext,
    dp_coarse: ExactDPResult,
    ctx_fine: GridContext,
    dp_fine: ExactDPResult,
    *,
    feature_space: str,
    train_source: str,
    start_weight: int,
    stay_weight: int,
    seam_weight: int,
    pen_bad: int,
    pen_stay: int,
    teacher_policy_fine: Sequence[int] | None = None,
    teacher_policy_coarse: Sequence[int] | None = None,
) -> tuple[list[list[int]], list[list[int]], list[int], list[int], list[int]]:
    """Build compact integer training samples for histogram decision tree learning.

    Returns (bins_by_feat, uniq_by_feat, teacher_labels, cost_flat_9, sample_weights)
    where each sample s has:
      - feature bin indices bins_by_feat[f][s] in 0..len(uniq[f])-1
      - teacher_labels[s] from the smooth verified DP policy (or argmin cost)
      - 9-action integer cost cost_flat_9[s*9 + k]
      - integer weight sample_weights[s]
    """
    samples_f: list[tuple[int, ...]] = []
    teacher_labels: list[int] = []
    costs: list[int] = []
    weights: list[int] = []

    def _add_grid_cells(
        ctx: GridContext,
        dp: ExactDPResult,
        cell_iter: Sequence[int] | range,
        base_weight: int,
        only_if_stay_or_start: bool = False,
        teacher_pol: Sequence[int] | None = None,
    ) -> None:
        nt = ctx.n_theta
        nw = ctx.n_omega
        v_star = dp.v_star
        q_star = dp.q_star
        stay_inv = dp.stay_inv
        stay_safe = dp.stay_safe_mask
        sin_tbl = ctx.sin_table
        cos_tbl = ctx.cos_table
        m_trig = ctx.m_trig
        goal_inter_set = set(ctx.goal_inter)
        start_set = ctx.start_cells_set

        # Precompute nominal sensor coordinates per i and j
        m_of_i = [((2 * i + 1) * m_trig) // (2 * nt) for i in range(nt)]
        wq_of_j = [int(round(Q_SCALE * (2 * j + 1 - nw) / nw)) for j in range(nw)]

        for cid in cell_iter:
            in_st = bool(stay_inv[cid])
            in_start = cid in start_set
            in_goal = cid in goal_inter_set
            if only_if_stay_or_start and not (in_st or in_start or in_goal):
                continue
            i = cid // nw
            j = cid % nw
            m = m_of_i[i]
            wq = wq_of_j[j]
            if feature_space == "scw":
                f_tup: tuple[int, ...] = (sin_tbl[m], cos_tbl[m], wq)
            else:
                f_tup = (m, wq)

            vv = v_star[cid]
            base_pos = cid * N_ACTIONS
            sm = stay_safe[cid]
            k_pd = _upright_pd_target_action(i, j, nt, nw) if in_st else -1
            t_act = int(teacher_pol[cid]) if teacher_pol is not None else -1

            # Check if near switching/boundary seam (optimal action differs from neighbors or high rank gradient)
            w_s = base_weight
            if in_start:
                w_s = max(w_s, start_weight)
            if in_goal:
                w_s = max(w_s, stay_weight * 2)
            elif in_st:
                w_s = max(w_s, stay_weight)
            elif seam_weight > base_weight and vv < DP_INF:
                # Upweight cells near switching cuts (where few actions are good)
                good_k_cnt = 0
                for kk in range(N_ACTIONS):
                    if q_star[base_pos + kk] <= vv:
                        good_k_cnt += 1
                if 1 <= good_k_cnt <= 2:
                    w_s = max(w_s, seam_weight)

            c_row = [0] * N_ACTIONS
            for k in range(N_ACTIONS):
                c_val = 0
                if in_st:
                    if not (sm & (1 << k)):
                        c_val += pen_stay
                    else:
                        c_val += abs(k - k_pd)
                if not in_goal:
                    qv = q_star[base_pos + k]
                    if qv >= DP_INF:
                        c_val += pen_bad
                    elif vv < DP_INF:
                        c_val += max(0, qv - vv) * 4 if qv <= vv else (pen_bad // 2 + (qv - vv) * 4)
                    else:
                        c_val += qv * 2
                # Mild tie-break toward smooth verified teacher policy (avoids jagged argmin ties)
                if t_act >= 0 and k != t_act:
                    c_val += 2
                c_row[k] = c_val

            # Skip totally uninformative cells where all 9 actions have identical cost
            c0 = c_row[0]
            if all(v == c0 for v in c_row):
                continue

            if t_act >= 0:
                lab = t_act
            else:
                lab = 0
                best_cv = c_row[0]
                for kk in range(1, N_ACTIONS):
                    if c_row[kk] < best_cv:
                        best_cv = c_row[kk]
                        lab = kk

            samples_f.append(f_tup)
            teacher_labels.append(lab)
            costs.extend(c_row)
            weights.append(w_s)

    if train_source == "coarse_plus_upright_start":
        # Primary fair protocol matching S5: (400, 240) global DP Q* + (800, 480) stay/start patch
        _add_grid_cells(
            ctx_coarse, dp_coarse, range(ctx_coarse.n_cells), base_weight=1,
            teacher_pol=teacher_policy_coarse,
        )
        patch_cells = sorted(
            set(ctx_fine.stay_outer_cand_cells) | set(ctx_fine.start_cells) | set(ctx_fine.goal_inter)
        )
        _add_grid_cells(
            ctx_fine, dp_fine, patch_cells, base_weight=2, only_if_stay_or_start=True,
            teacher_pol=teacher_policy_fine,
        )
    elif train_source == "fine_strided_plus_patch":
        # 2x2 strided (800, 480) global DP Q* + 100% of fine StayOuter & StartCells
        strided = [
            i * ctx_fine.n_omega + j
            for i in range(0, ctx_fine.n_theta, 2)
            for j in range(0, ctx_fine.n_omega, 2)
        ]
        _add_grid_cells(
            ctx_fine, dp_fine, strided, base_weight=1, teacher_pol=teacher_policy_fine
        )
        patch_cells = sorted(
            set(ctx_fine.stay_outer_cand_cells) | set(ctx_fine.start_cells) | set(ctx_fine.goal_inter)
        )
        _add_grid_cells(
            ctx_fine, dp_fine, patch_cells, base_weight=2, only_if_stay_or_start=True,
            teacher_pol=teacher_policy_fine,
        )
    else:
        # Pure coarse (400, 240) DP Q* only
        _add_grid_cells(
            ctx_coarse, dp_coarse, range(ctx_coarse.n_cells), base_weight=1,
            teacher_pol=teacher_policy_coarse,
        )

    n_feats = 3 if feature_space == "scw" else 2
    n_samples = len(samples_f)
    uniq_by_feat: list[list[int]] = []
    bins_by_feat: list[list[int]] = []
    for f in range(n_feats):
        vals = [samples_f[s][f] for s in range(n_samples)]
        uniq = sorted(set(vals))
        val_to_bin = {v: b for b, v in enumerate(uniq)}
        uniq_by_feat.append(uniq)
        bins_by_feat.append([val_to_bin[v] for v in vals])

    return bins_by_feat, uniq_by_feat, teacher_labels, costs, weights


def train_axis_aligned_tree(
    bins_by_feat: list[list[int]],
    uniq_by_feat: list[list[int]],
    costs: list[int],
    weights: list[int],
    *,
    feature_space: str,
    max_leaves: int,
    criterion: str = "q_regret",
    teacher_labels: Sequence[int] | None = None,
    min_samples_leaf: int = 2,
    max_depth: int = 24,
) -> dict[str, Any]:
    """Pure-Python stdlib histogram Best-First binary decision tree trainer.

    Uses exact prefix-sum histograms over binned discrete sensor features.
    Supports:
      - `q_regret`: strictly convex multi-output Q-cost variance reduction for split selection
        (avoiding flat zero-gain stalls of piecewise-linear min) with exact minimum-cost
        action selection at every leaf.
      - `gini`: weighted Gini impurity on smooth verified DP teacher labels.
    """
    n_feats = len(uniq_by_feat)
    n_samples = len(weights)
    if n_samples == 0:
        return {
            "kind": "tree" if feature_space == "scw" else "tree_mw",
            "root": 0,
            "nodes": [{"action": 4}],
        }

    # Precompute labels for Gini mode, and capped cost vectors for strictly-convex Q-variance splits
    if criterion == "gini":
        if teacher_labels is not None and len(teacher_labels) == n_samples:
            labels = list(teacher_labels)
        else:
            labels = [0] * n_samples
            for s in range(n_samples):
                base = s * N_ACTIONS
                best_k = 0
                best_c = costs[base]
                for k in range(1, N_ACTIONS):
                    c = costs[base + k]
                    if c < best_c:
                        best_c = c
                        best_k = k
                labels[s] = best_k
        capped_costs: list[int] = []
    else:
        labels = []
        # Cap individual costs at 1000 for numerical conditioning of split variance while
        # keeping exact uncapped costs for leaf action argmin.
        capped_costs = [c if c <= 1000 else 1000 for c in costs]

    def _node_loss_and_action(indices: list[int]) -> tuple[float, int]:
        if criterion == "gini":
            cnts = [0] * N_ACTIONS
            tot_w = 0
            for s in indices:
                w = weights[s]
                cnts[labels[s]] += w
                tot_w += w
            if tot_w == 0:
                return 0.0, 4
            best_k = 0
            best_cnt = cnts[0]
            sq = 0
            for k in range(N_ACTIONS):
                ck = cnts[k]
                sq += ck * ck
                if ck > best_cnt:
                    best_cnt = ck
                    best_k = k
            return tot_w - (sq / tot_w), best_k

        # Leaf action minimizes exact weighted DP cost; split impurity is weighted multi-output
        # Q-cost variance sum_k (sum w*c_k^2 - (sum w*c_k)^2 / tot_w) (strictly convex!).
        sums_exact = [0] * N_ACTIONS
        sums_c = [0] * N_ACTIONS
        sums_c2 = 0
        tot_w = 0
        for s in indices:
            w = weights[s]
            tot_w += w
            base = s * N_ACTIONS
            for k in range(N_ACTIONS):
                sums_exact[k] += w * costs[base + k]
                ck = capped_costs[base + k]
                sums_c[k] += w * ck
                sums_c2 += w * ck * ck
        best_k = 0
        best_v = sums_exact[0]
        for k in range(1, N_ACTIONS):
            v = sums_exact[k]
            if v < best_v:
                best_v = v
                best_k = k
        if tot_w == 0:
            return 0.0, best_k
        sq_mean = sum(sc * sc for sc in sums_c) / tot_w
        var_loss = max(0.0, float(sums_c2) - sq_mean)
        return var_loss, best_k

    def _find_best_split(indices: list[int], parent_loss: float) -> tuple[float, int, int, int] | None:
        if len(indices) < 2 * min_samples_leaf or parent_loss <= 1e-12:
            return None
        best_gain = 0.0
        best_feat = -1
        best_bin_cut = -1
        best_thresh = 0

        for f in range(n_feats):
            fb = bins_by_feat[f]
            uniq = uniq_by_feat[f]
            b_min = fb[indices[0]]
            b_max = b_min
            for s in indices[1:]:
                b = fb[s]
                if b < b_min:
                    b_min = b
                elif b > b_max:
                    b_max = b
            if b_min == b_max:
                continue
            span = b_max - b_min + 1
            bin_cnt = [0] * span

            if criterion == "gini":
                hist = [0] * (span * N_ACTIONS)
                tot_c = [0] * N_ACTIONS
                tot_w = 0
                for s in indices:
                    b = fb[s] - b_min
                    w = weights[s]
                    lab = labels[s]
                    bin_cnt[b] += 1
                    hist[b * N_ACTIONS + lab] += w
                    tot_c[lab] += w
                    tot_w += w

                left_c = [0] * N_ACTIONS
                left_n = 0
                left_w = 0
                n_tot = len(indices)
                for b in range(span - 1):
                    c_here = bin_cnt[b]
                    if c_here == 0:
                        continue
                    left_n += c_here
                    base_b = b * N_ACTIONS
                    for k in range(N_ACTIONS):
                        hk = hist[base_b + k]
                        left_c[k] += hk
                        left_w += hk
                    right_n = n_tot - left_n
                    if left_n < min_samples_leaf or right_n < min_samples_leaf:
                        continue
                    right_w = tot_w - left_w
                    if left_w == 0 or right_w == 0:
                        continue
                    sq_l = 0
                    sq_r = 0
                    for k in range(N_ACTIONS):
                        lk = left_c[k]
                        rk = tot_c[k] - lk
                        sq_l += lk * lk
                        sq_r += rk * rk
                    loss = (left_w - sq_l / left_w) + (right_w - sq_r / right_w)
                    gain = parent_loss - loss
                    if gain > best_gain + 1e-12:
                        best_gain = gain
                        best_feat = f
                        best_bin_cut = b_min + b
                        best_thresh = (uniq[best_bin_cut] + uniq[best_bin_cut + 1]) // 2
            else:
                # Strictly convex Q-cost variance gain = (||S_L||^2 / W_L + ||S_R||^2 / W_R) - ||S_tot||^2 / W_tot
                hist = [0] * (span * N_ACTIONS)
                bin_w = [0] * span
                tot_s = [0] * N_ACTIONS
                tot_w = 0
                for s in indices:
                    b = fb[s] - b_min
                    w = weights[s]
                    bin_cnt[b] += 1
                    bin_w[b] += w
                    tot_w += w
                    base_s = s * N_ACTIONS
                    base_b = b * N_ACTIONS
                    for k in range(N_ACTIONS):
                        wk = w * capped_costs[base_s + k]
                        hist[base_b + k] += wk
                        tot_s[k] += wk
                if tot_w == 0:
                    continue
                parent_sq_term = sum(ts * ts for ts in tot_s) / tot_w

                left_s = [0] * N_ACTIONS
                left_n = 0
                left_w = 0
                n_tot = len(indices)
                for b in range(span - 1):
                    c_here = bin_cnt[b]
                    if c_here == 0:
                        continue
                    left_n += c_here
                    left_w += bin_w[b]
                    base_b = b * N_ACTIONS
                    for k in range(N_ACTIONS):
                        left_s[k] += hist[base_b + k]
                    right_n = n_tot - left_n
                    if left_n < min_samples_leaf or right_n < min_samples_leaf:
                        continue
                    right_w = tot_w - left_w
                    if left_w == 0 or right_w == 0:
                        continue
                    sq_l = 0
                    sq_r = 0
                    for k in range(N_ACTIONS):
                        lk = left_s[k]
                        rk = tot_s[k] - lk
                        sq_l += lk * lk
                        sq_r += rk * rk
                    gain = (sq_l / left_w + sq_r / right_w) - parent_sq_term
                    if gain > best_gain + 1e-12:
                        best_gain = gain
                        best_feat = f
                        best_bin_cut = b_min + b
                        best_thresh = (uniq[best_bin_cut] + uniq[best_bin_cut + 1]) // 2

        if best_feat < 0:
            return None
        return best_gain, best_feat, best_bin_cut, best_thresh

    all_idx = list(range(n_samples))
    root_loss, root_act = _node_loss_and_action(all_idx)
    nodes: list[dict[str, Any]] = [{"action": root_act}]
    leaf_indices: dict[int, list[int]] = {0: all_idx}

    # Max-heap via (-gain, node_id, depth, feat, bin_cut, thresh)
    heap: list[tuple[float, int, int, int, int, int]] = []
    sp0 = _find_best_split(all_idx, root_loss)
    if sp0 is not None and max_leaves > 1 and max_depth > 0:
        heapq.heappush(heap, (-sp0[0], 0, 0, sp0[1], sp0[2], sp0[3]))

    n_leaves = 1
    while heap and n_leaves < max_leaves:
        neg_gain, nid, depth, feat, bin_cut, thresh = heapq.heappop(heap)
        if neg_gain >= 0.0:
            break
        idxs = leaf_indices.pop(nid)
        fb = bins_by_feat[feat]
        left_idxs = [s for s in idxs if fb[s] <= bin_cut]
        right_idxs = [s for s in idxs if fb[s] > bin_cut]
        if not left_idxs or not right_idxs:
            leaf_indices[nid] = idxs
            continue

        l_loss, l_act = _node_loss_and_action(left_idxs)
        r_loss, r_act = _node_loss_and_action(right_idxs)
        l_id = len(nodes)
        nodes.append({"action": l_act})
        r_id = len(nodes)
        nodes.append({"action": r_act})
        nodes[nid] = {
            "feature": feat,
            "threshold": thresh,
            "left": l_id,
            "right": r_id,
        }
        leaf_indices[l_id] = left_idxs
        leaf_indices[r_id] = right_idxs
        n_leaves += 1

        if depth + 1 < max_depth and n_leaves < max_leaves:
            sp_l = _find_best_split(left_idxs, l_loss)
            if sp_l is not None:
                heapq.heappush(heap, (-sp_l[0], l_id, depth + 1, sp_l[1], sp_l[2], sp_l[3]))
            sp_r = _find_best_split(right_idxs, r_loss)
            if sp_r is not None:
                heapq.heappush(heap, (-sp_r[0], r_id, depth + 1, sp_r[1], sp_r[2], sp_r[3]))

    pruned_nodes, pruned_root = _prune_redundant_tree_nodes(nodes, 0)
    return {
        "kind": "tree" if feature_space == "scw" else "tree_mw",
        "root": pruned_root,
        "nodes": pruned_nodes,
    }


def build_tree_trial_configs(budget: int = DEFAULT_TRIAL_BUDGET) -> list[dict[str, Any]]:
    """Pre-registered 20 logged trials for Competitor 3 spanning (3a, 3b, 3c, 3d)."""
    all_cfgs: list[dict[str, Any]] = [
        # (3a) Parameter-matched (s_q, c_q, w_q): L <= 1,001 (param_count <= 5,001)
        {"label": "tree_01_3a_scw_qreg_coarse", "variant": "3a_scw_param5001", "feature_space": "scw", "max_leaves": 1001, "byte_cap_payload": MLP_S1_CONTROLLER_BYTES, "byte_cap_total": MLP_S1_TOTAL_BYTES_INCL_TRIG, "criterion": "q_regret", "train_source": "coarse_plus_upright_start", "start_weight": 8, "stay_weight": 12, "seam_weight": 3, "pen_bad": 200, "pen_stay": 2000},
        {"label": "tree_02_3a_scw_qreg_fine_strided", "variant": "3a_scw_param5001", "feature_space": "scw", "max_leaves": 1001, "byte_cap_payload": MLP_S1_CONTROLLER_BYTES, "byte_cap_total": MLP_S1_TOTAL_BYTES_INCL_TRIG, "criterion": "q_regret", "train_source": "fine_strided_plus_patch", "start_weight": 10, "stay_weight": 16, "seam_weight": 4, "pen_bad": 300, "pen_stay": 3000},
        {"label": "tree_03_3a_scw_gini_coarse", "variant": "3a_scw_param5001", "feature_space": "scw", "max_leaves": 1001, "byte_cap_payload": MLP_S1_CONTROLLER_BYTES, "byte_cap_total": MLP_S1_TOTAL_BYTES_INCL_TRIG, "criterion": "gini", "train_source": "coarse_plus_upright_start", "start_weight": 8, "stay_weight": 16, "seam_weight": 3, "pen_bad": 200, "pen_stay": 2000},
        {"label": "tree_04_3a_scw_qreg_heavy_stay", "variant": "3a_scw_param5001", "feature_space": "scw", "max_leaves": 1001, "byte_cap_payload": MLP_S1_CONTROLLER_BYTES, "byte_cap_total": MLP_S1_TOTAL_BYTES_INCL_TRIG, "criterion": "q_regret", "train_source": "fine_strided_plus_patch", "start_weight": 20, "stay_weight": 40, "seam_weight": 4, "pen_bad": 400, "pen_stay": 8000},
        {"label": "tree_05_3a_scw_qreg_pure_coarse", "variant": "3a_scw_param5001", "feature_space": "scw", "max_leaves": 1001, "byte_cap_payload": MLP_S1_CONTROLLER_BYTES, "byte_cap_total": MLP_S1_TOTAL_BYTES_INCL_TRIG, "criterion": "q_regret", "train_source": "coarse_only", "start_weight": 8, "stay_weight": 12, "seam_weight": 2, "pen_bad": 200, "pen_stay": 2000},
        # (3b) Byte-matched (s_q, c_q, w_q): L <= 1,429 (<= 9,997 B payload, <= 16,397 B total)
        {"label": "tree_06_3b_scw_qreg_coarse", "variant": "3b_scw_bytes10k", "feature_space": "scw", "max_leaves": 1429, "byte_cap_payload": MLP_S1_CONTROLLER_BYTES, "byte_cap_total": MLP_S1_TOTAL_BYTES_INCL_TRIG, "criterion": "q_regret", "train_source": "coarse_plus_upright_start", "start_weight": 8, "stay_weight": 16, "seam_weight": 3, "pen_bad": 250, "pen_stay": 3000},
        {"label": "tree_07_3b_scw_qreg_fine_strided", "variant": "3b_scw_bytes10k", "feature_space": "scw", "max_leaves": 1429, "byte_cap_payload": MLP_S1_CONTROLLER_BYTES, "byte_cap_total": MLP_S1_TOTAL_BYTES_INCL_TRIG, "criterion": "q_regret", "train_source": "fine_strided_plus_patch", "start_weight": 12, "stay_weight": 20, "seam_weight": 4, "pen_bad": 300, "pen_stay": 4000},
        {"label": "tree_08_3b_scw_gini_fine_strided", "variant": "3b_scw_bytes10k", "feature_space": "scw", "max_leaves": 1429, "byte_cap_payload": MLP_S1_CONTROLLER_BYTES, "byte_cap_total": MLP_S1_TOTAL_BYTES_INCL_TRIG, "criterion": "gini", "train_source": "fine_strided_plus_patch", "start_weight": 12, "stay_weight": 24, "seam_weight": 4, "pen_bad": 300, "pen_stay": 4000},
        {"label": "tree_09_3b_scw_qreg_high_seam", "variant": "3b_scw_bytes10k", "feature_space": "scw", "max_leaves": 1429, "byte_cap_payload": MLP_S1_CONTROLLER_BYTES, "byte_cap_total": MLP_S1_TOTAL_BYTES_INCL_TRIG, "criterion": "q_regret", "train_source": "fine_strided_plus_patch", "start_weight": 16, "stay_weight": 32, "seam_weight": 8, "pen_bad": 500, "pen_stay": 8000},
        {"label": "tree_10_3b_scw_qreg_balanced", "variant": "3b_scw_bytes10k", "feature_space": "scw", "max_leaves": 1429, "byte_cap_payload": MLP_S1_CONTROLLER_BYTES, "byte_cap_total": MLP_S1_TOTAL_BYTES_INCL_TRIG, "criterion": "q_regret", "train_source": "fine_strided_plus_patch", "start_weight": 6, "stay_weight": 12, "seam_weight": 2, "pen_bad": 150, "pen_stay": 2000},
        # (3c) Payload-byte-matched (m, w_q): L <= 1,429 (<= 9,997 B total, zero trig table)
        {"label": "tree_11_3c_mw_qreg_coarse", "variant": "3c_mw_bytes10k", "feature_space": "mw", "max_leaves": 1429, "byte_cap_payload": MLP_S1_CONTROLLER_BYTES, "byte_cap_total": MLP_S1_CONTROLLER_BYTES, "criterion": "q_regret", "train_source": "coarse_plus_upright_start", "start_weight": 8, "stay_weight": 16, "seam_weight": 3, "pen_bad": 250, "pen_stay": 3000},
        {"label": "tree_12_3c_mw_qreg_fine_strided", "variant": "3c_mw_bytes10k", "feature_space": "mw", "max_leaves": 1429, "byte_cap_payload": MLP_S1_CONTROLLER_BYTES, "byte_cap_total": MLP_S1_CONTROLLER_BYTES, "criterion": "q_regret", "train_source": "fine_strided_plus_patch", "start_weight": 12, "stay_weight": 20, "seam_weight": 4, "pen_bad": 300, "pen_stay": 4000},
        {"label": "tree_13_3c_mw_gini_fine_strided", "variant": "3c_mw_bytes10k", "feature_space": "mw", "max_leaves": 1429, "byte_cap_payload": MLP_S1_CONTROLLER_BYTES, "byte_cap_total": MLP_S1_CONTROLLER_BYTES, "criterion": "gini", "train_source": "fine_strided_plus_patch", "start_weight": 12, "stay_weight": 24, "seam_weight": 4, "pen_bad": 300, "pen_stay": 4000},
        {"label": "tree_14_3c_mw_qreg_heavy_stay", "variant": "3c_mw_bytes10k", "feature_space": "mw", "max_leaves": 1429, "byte_cap_payload": MLP_S1_CONTROLLER_BYTES, "byte_cap_total": MLP_S1_CONTROLLER_BYTES, "criterion": "q_regret", "train_source": "fine_strided_plus_patch", "start_weight": 20, "stay_weight": 40, "seam_weight": 6, "pen_bad": 500, "pen_stay": 8000},
        {"label": "tree_15_3c_mw_qreg_balanced", "variant": "3c_mw_bytes10k", "feature_space": "mw", "max_leaves": 1429, "byte_cap_payload": MLP_S1_CONTROLLER_BYTES, "byte_cap_total": MLP_S1_CONTROLLER_BYTES, "criterion": "q_regret", "train_source": "fine_strided_plus_patch", "start_weight": 6, "stay_weight": 10, "seam_weight": 2, "pen_bad": 150, "pen_stay": 2000},
        # (3d) Total-memory-matched (m, w_q): L <= 2,344 (<= 16,402 B total, zero trig table)
        {"label": "tree_16_3d_mw_qreg_coarse", "variant": "3d_mw_total16k", "feature_space": "mw", "max_leaves": 2344, "byte_cap_payload": MLP_S1_TOTAL_BYTES_INCL_TRIG, "byte_cap_total": MLP_S1_TOTAL_BYTES_INCL_TRIG, "criterion": "q_regret", "train_source": "coarse_plus_upright_start", "start_weight": 8, "stay_weight": 16, "seam_weight": 3, "pen_bad": 250, "pen_stay": 3000},
        {"label": "tree_17_3d_mw_qreg_fine_strided", "variant": "3d_mw_total16k", "feature_space": "mw", "max_leaves": 2344, "byte_cap_payload": MLP_S1_TOTAL_BYTES_INCL_TRIG, "byte_cap_total": MLP_S1_TOTAL_BYTES_INCL_TRIG, "criterion": "q_regret", "train_source": "fine_strided_plus_patch", "start_weight": 12, "stay_weight": 20, "seam_weight": 4, "pen_bad": 300, "pen_stay": 4000},
        {"label": "tree_18_3d_mw_gini_fine_strided", "variant": "3d_mw_total16k", "feature_space": "mw", "max_leaves": 2344, "byte_cap_payload": MLP_S1_TOTAL_BYTES_INCL_TRIG, "byte_cap_total": MLP_S1_TOTAL_BYTES_INCL_TRIG, "criterion": "gini", "train_source": "fine_strided_plus_patch", "start_weight": 12, "stay_weight": 24, "seam_weight": 4, "pen_bad": 300, "pen_stay": 4000},
        {"label": "tree_19_3d_mw_qreg_heavy_stay", "variant": "3d_mw_total16k", "feature_space": "mw", "max_leaves": 2344, "byte_cap_payload": MLP_S1_TOTAL_BYTES_INCL_TRIG, "byte_cap_total": MLP_S1_TOTAL_BYTES_INCL_TRIG, "criterion": "q_regret", "train_source": "fine_strided_plus_patch", "start_weight": 24, "stay_weight": 48, "seam_weight": 6, "pen_bad": 500, "pen_stay": 10000},
        {"label": "tree_20_3d_mw_qreg_uniform_fine", "variant": "3d_mw_total16k", "feature_space": "mw", "max_leaves": 2344, "byte_cap_payload": MLP_S1_TOTAL_BYTES_INCL_TRIG, "byte_cap_total": MLP_S1_TOTAL_BYTES_INCL_TRIG, "criterion": "q_regret", "train_source": "fine_strided_plus_patch", "start_weight": 4, "stay_weight": 8, "seam_weight": 1, "pen_bad": 200, "pen_stay": 3000},
    ]
    if budget < len(all_cfgs):
        # Balanced smoke subset across (3a, 3b, 3c, 3d) with smaller leaf cap for speed
        picks = [all_cfgs[0], all_cfgs[5], all_cfgs[10], all_cfgs[15]]
        out = []
        for cfg in picks[:budget]:
            c2 = dict(cfg)
            c2["max_leaves"] = min(c2["max_leaves"], 64)
            out.append(c2)
        return out
    return all_cfgs[:budget]


def run_competitor_decision_tree(
    ctx_fine: GridContext,
    dp_fine: ExactDPResult,
    ctx_coarse: GridContext,
    dp_coarse: ExactDPResult,
    *,
    teacher_policy_fine: Sequence[int] | None = None,
    budget: int = DEFAULT_TRIAL_BUDGET,
) -> dict[str, Any]:
    """Run Competitor 3 (memory-matched axis-aligned decision trees) with 20 logged trials."""
    t_start = time.perf_counter()
    cfgs = build_tree_trial_configs(budget=budget)
    trials_log: list[dict[str, Any]] = []

    # Smooth neighborhood-minimax DP teacher policies (avoids noisy raw argmin ties)
    teacher_coarse = _extract_dp_policy_variant(
        ctx_coarse, dp_coarse, mode="nb_max", nb_radius=1, repair_passes=0, mirror_sym=True
    )
    if teacher_policy_fine is None:
        teacher_policy_fine = _extract_dp_policy_variant(
            ctx_fine, dp_fine, mode="nb_max", nb_radius=1, repair_passes=0, mirror_sym=True
        )

    best_overall: tuple[tuple[int, ...], dict[str, Any], dict[str, Any]] | None = None
    best_by_variant: dict[str, tuple[tuple[int, ...], dict[str, Any], dict[str, Any]]] = {}
    best_scw: tuple[tuple[int, ...], dict[str, Any], dict[str, Any]] | None = None
    best_mw: tuple[tuple[int, ...], dict[str, Any], dict[str, Any]] | None = None

    for idx, cfg in enumerate(cfgs, start=1):
        t0 = time.perf_counter()
        bins_f, uniq_f, t_labels, costs, weights = _build_tree_training_dataset(
            ctx_coarse,
            dp_coarse,
            ctx_fine,
            dp_fine,
            feature_space=cfg["feature_space"],
            train_source=cfg["train_source"],
            start_weight=cfg["start_weight"],
            stay_weight=cfg["stay_weight"],
            seam_weight=cfg["seam_weight"],
            pen_bad=cfg["pen_bad"],
            pen_stay=cfg["pen_stay"],
            teacher_policy_fine=teacher_policy_fine,
            teacher_policy_coarse=teacher_coarse,
        )
        ctrl = train_axis_aligned_tree(
            bins_f,
            uniq_f,
            costs,
            weights,
            feature_space=cfg["feature_space"],
            max_leaves=cfg["max_leaves"],
            criterion=cfg["criterion"],
            teacher_labels=t_labels,
        )
        mem = compute_memory_accounting(ctrl, m_trig=ctx_fine.m_trig)
        if mem["controller_bytes"] > cfg["byte_cap_payload"]:
            raise RuntimeError(
                f"Tree trial {cfg['label']} exceeded payload byte cap: {mem['controller_bytes']} > {cfg['byte_cap_payload']}"
            )
        if mem["total_bytes_incl_trig"] > cfg["byte_cap_total"]:
            raise RuntimeError(
                f"Tree trial {cfg['label']} exceeded total byte cap: {mem['total_bytes_incl_trig']} > {cfg['byte_cap_total']}"
            )

        metrics = evaluate_rival_controller(ctx_fine, ctrl)
        elapsed = round(time.perf_counter() - t0, 3)

        rec = {
            "trial_id": idx,
            "label": cfg["label"],
            "variant": cfg["variant"],
            "controller_kind": ctrl["kind"],
            "config": cfg,
            "memory": mem,
            "fine_grid_metrics": metrics,
            "elapsed_s": elapsed,
        }
        trials_log.append(rec)

        rkey = _trial_ranking_key(metrics)
        if best_overall is None or rkey > best_overall[0]:
            best_overall = (rkey, rec, ctrl)
        var = cfg["variant"]
        if var not in best_by_variant or rkey > best_by_variant[var][0]:
            best_by_variant[var] = (rkey, rec, ctrl)
        if cfg["feature_space"] == "scw" and (best_scw is None or rkey > best_scw[0]):
            best_scw = (rkey, rec, ctrl)
        if cfg["feature_space"] == "mw" and (best_mw is None or rkey > best_mw[0]):
            best_mw = (rkey, rec, ctrl)

    assert best_overall is not None
    scw_xcheck = (
        cross_verify_with_checker_a(ctx_fine, best_scw[2], best_scw[1]["fine_grid_metrics"])
        if best_scw is not None
        else {"checker_a_native": False, "verified": False}
    )

    return {
        "competitor": "decision_tree",
        "trials_budget": budget,
        "trials_logged": len(trials_log),
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "best_trial_id": best_overall[1]["trial_id"],
        "best_label": best_overall[1]["label"],
        "best_controller_kind": best_overall[2]["kind"],
        "best_metrics": best_overall[1]["fine_grid_metrics"],
        "best_memory": best_overall[1]["memory"],
        "best_controller": best_overall[2],
        "best_scw": (
            {
                "trial_id": best_scw[1]["trial_id"],
                "label": best_scw[1]["label"],
                "variant": best_scw[1]["variant"],
                "metrics": best_scw[1]["fine_grid_metrics"],
                "memory": best_scw[1]["memory"],
                "controller": best_scw[2],
                "checker_a_cross_check": scw_xcheck,
            }
            if best_scw is not None
            else None
        ),
        "best_mw": (
            {
                "trial_id": best_mw[1]["trial_id"],
                "label": best_mw[1]["label"],
                "variant": best_mw[1]["variant"],
                "metrics": best_mw[1]["fine_grid_metrics"],
                "memory": best_mw[1]["memory"],
                "controller": best_mw[2],
            }
            if best_mw is not None
            else None
        ),
        "best_by_variant": {
            var: {
                "trial_id": item[1]["trial_id"],
                "label": item[1]["label"],
                "metrics": item[1]["fine_grid_metrics"],
                "memory": item[1]["memory"],
            }
            for var, item in sorted(best_by_variant.items())
        },
        "trials": trials_log,
    }


# ---------------------------------------------------------------------------
# Competitor 4: Small Memory-Matched Coarse Lookup Table (4a, 4b, 4c, 4d)
# ---------------------------------------------------------------------------


def _build_coarse_small_table(
    ctx: GridContext,
    dp: ExactDPResult,
    *,
    t_nt: int,
    t_nw: int,
    agg_rule: str,
    mirror_symmetric: bool,
    base_policy: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Synthesize a coarse lookup table (t_nt x t_nw) from exact fine-grid DP Q* and StayInv*.

    Maps fine cells to coarse entries via the EXACT inverse of Checker A's `_allowed_mask_table`,
    so every fine cell that can read entry (ti, tj) under sensor rounding contributes to (ti, tj).
    """
    n_theta = ctx.n_theta
    n_omega = ctx.n_omega
    v_star = dp.v_star
    q_star = dp.q_star
    stay_inv = dp.stay_inv
    stay_safe = dp.stay_safe_mask
    goal_inter_set = set(ctx.goal_inter)
    start_set = ctx.start_cells_set

    ti_lists, tj_ranges = _table_axis_maps(ctx, t_nt, t_nw)

    # Invert axis maps: which fine i map to coarse ti, which fine j map to coarse tj
    fine_is_of_ti: list[list[int]] = [[] for _ in range(t_nt)]
    for i, tis in enumerate(ti_lists):
        for ti in tis:
            fine_is_of_ti[ti].append(i)
    fine_js_of_tj: list[list[int]] = [[] for _ in range(t_nw)]
    for j, (tj0, tj1) in enumerate(tj_ranges):
        for tj in range(tj0, tj1 + 1):
            fine_js_of_tj[tj].append(j)

    # Precompute per-entry 9-action scores
    n_entries = t_nt * t_nw
    entry_scores: list[list[int]] = [[0] * N_ACTIONS for _ in range(n_entries)]

    for ti in range(t_nt):
        fis = fine_is_of_ti[ti]
        base_ti = ti * t_nw
        for tj in range(t_nw):
            fjs = fine_js_of_tj[tj]
            scores = entry_scores[base_ti + tj]
            if not fis or not fjs:
                continue

            if agg_rule == "majority":
                votes = [0] * N_ACTIONS
                stay_viol = [0] * N_ACTIONS
                for i in fis:
                    b_i = i * n_omega
                    for j in fjs:
                        cid = b_i + j
                        w_v = 10 if (cid in goal_inter_set or cid in start_set) else 1
                        if base_policy is not None:
                            votes[base_policy[cid]] += w_v
                        else:
                            # Best single action on cid
                            bp = cid * N_ACTIONS
                            bk = 4
                            bc = 10**9
                            for k in range(N_ACTIONS):
                                cv = q_star[bp + k]
                                if stay_inv[cid] and not (stay_safe[cid] & (1 << k)):
                                    cv += 50000
                                if cv < bc:
                                    bc = cv
                                    bk = k
                            votes[bk] += w_v
                        if stay_inv[cid]:
                            sm = stay_safe[cid]
                            for k in range(N_ACTIONS):
                                if not (sm & (1 << k)):
                                    stay_viol[k] += 100000
                for k in range(N_ACTIONS):
                    scores[k] = stay_viol[k] - votes[k]
            elif agg_rule == "min_max_cost":
                max_c = [0] * N_ACTIONS
                sum_c = [0] * N_ACTIONS
                for i in fis:
                    b_i = i * n_omega
                    for j in fjs:
                        cid = b_i + j
                        vv = v_star[cid]
                        in_st = stay_inv[cid]
                        sm = stay_safe[cid]
                        in_goal = cid in goal_inter_set
                        bp = cid * N_ACTIONS
                        for k in range(N_ACTIONS):
                            c = 0
                            if in_st and not (sm & (1 << k)):
                                c += 100000
                            if not in_goal:
                                qv = q_star[bp + k]
                                if qv >= DP_INF:
                                    c += 2000
                                elif vv < DP_INF:
                                    c += (qv - vv) * 10 if qv <= vv else (1000 + (qv - vv) * 10)
                                else:
                                    c += qv * 5
                            if c > max_c[k]:
                                max_c[k] = c
                            sum_c[k] += c
                for k in range(N_ACTIONS):
                    scores[k] = max_c[k] * 1000 + sum_c[k]
            else:
                # min_sum_regret or start_stay_weighted
                is_weighted = agg_rule == "start_stay_weighted"
                for i in fis:
                    b_i = i * n_omega
                    for j in fjs:
                        cid = b_i + j
                        vv = v_star[cid]
                        in_st = stay_inv[cid]
                        sm = stay_safe[cid]
                        in_goal = cid in goal_inter_set
                        in_start = cid in start_set
                        w_c = 1
                        if is_weighted:
                            if in_goal:
                                w_c = 25
                            elif in_start:
                                w_c = 20
                            elif in_st:
                                w_c = 12
                        bp = cid * N_ACTIONS
                        k_pd = _upright_pd_target_action(i, j, n_theta, n_omega) if in_st else -1
                        for k in range(N_ACTIONS):
                            c = 0
                            if in_st:
                                if not (sm & (1 << k)):
                                    c += 50000
                                else:
                                    c += abs(k - k_pd)
                            if not in_goal:
                                qv = q_star[bp + k]
                                if qv >= DP_INF:
                                    c += 1000
                                elif vv < DP_INF:
                                    c += (qv - vv) * 8 if qv <= vv else (500 + (qv - vv) * 8)
                                else:
                                    c += qv * 4
                            scores[k] += w_c * c

    actions = [4] * n_entries
    if mirror_symmetric:
        for ti in range((t_nt + 1) // 2):
            ti_sym = t_nt - 1 - ti
            for tj in range(t_nw):
                tj_sym = t_nw - 1 - tj
                idx_a = ti * t_nw + tj
                idx_b = ti_sym * t_nw + tj_sym
                if idx_a == idx_b:
                    # Exact center cell must satisfy k == 8 - k -> k = 4
                    actions[idx_a] = 4
                    continue
                sa = entry_scores[idx_a]
                sb = entry_scores[idx_b]
                best_k = 4
                best_v = 10**18
                for k in range(N_ACTIONS):
                    v = sa[k] + sb[8 - k]
                    if v < best_v:
                        best_v = v
                        best_k = k
                actions[idx_a] = best_k
                actions[idx_b] = 8 - best_k
    else:
        for idx in range(n_entries):
            sc = entry_scores[idx]
            best_k = 0
            best_v = sc[0]
            for k in range(1, N_ACTIONS):
                if sc[k] < best_v:
                    best_v = sc[k]
                    best_k = k
            actions[idx] = best_k

    # For start_stay_weighted, run 1 gentle coarse-neighbor smoothness tie-break pass on flat ties
    if agg_rule == "start_stay_weighted":
        smoothed = list(actions)
        for ti in range((t_nt + 1) // 2 if mirror_symmetric else t_nt):
            ti_sym = t_nt - 1 - ti
            for tj in range(t_nw):
                tj_sym = t_nw - 1 - tj
                idx_a = ti * t_nw + tj
                idx_b = ti_sym * t_nw + tj_sym
                if mirror_symmetric and idx_a == idx_b:
                    continue
                # Average action of 4-neighbors
                nb_vals = [
                    actions[((ti - 1) % t_nt) * t_nw + tj],
                    actions[((ti + 1) % t_nt) * t_nw + tj],
                ]
                if tj > 0:
                    nb_vals.append(actions[ti * t_nw + (tj - 1)])
                if tj + 1 < t_nw:
                    nb_vals.append(actions[ti * t_nw + (tj + 1)])
                nb_avg = sum(nb_vals)
                n_nb = len(nb_vals)
                sa = entry_scores[idx_a]
                sb = entry_scores[idx_b] if mirror_symmetric else None
                best_k = actions[idx_a]
                best_v = 10**18
                for k in range(N_ACTIONS):
                    base_v = (sa[k] + sb[8 - k]) if sb is not None else sa[k]
                    v = base_v * 64 + abs(k * n_nb - nb_avg)
                    if v < best_v:
                        best_v = v
                        best_k = k
                smoothed[idx_a] = best_k
                if mirror_symmetric:
                    smoothed[idx_b] = 8 - best_k
        actions = smoothed

    return {
        "kind": "small_table",
        "n_theta": t_nt,
        "n_omega": t_nw,
        "actions": actions,
    }


def build_small_table_trial_configs(
    *, n_theta: int, n_omega: int, budget: int = DEFAULT_TRIAL_BUDGET
) -> list[dict[str, Any]]:
    """Pre-registered 20 trials spanning (4a, 4b, 4c, 4d) strictly within byte caps."""
    if n_theta < 100 or n_omega < 60:
        # Smoke-mode scaled small grids
        smoke = [
            {"label": "st_01_4a_smoke_uint8", "variant": "4a_uint8_10k", "t_nt": max(4, n_theta // 2), "t_nw": max(4, n_omega // 2), "table_encoding": "uint8", "mirror_symmetric": False, "agg_rule": "min_sum_regret", "byte_cap": MLP_S1_CONTROLLER_BYTES},
            {"label": "st_02_4b_smoke_nibble", "variant": "4b_nibble_10k", "t_nt": max(4, n_theta // 2), "t_nw": max(4, n_omega // 2), "table_encoding": "nibble_4bit", "mirror_symmetric": False, "agg_rule": "min_max_cost", "byte_cap": MLP_S1_CONTROLLER_BYTES},
            {"label": "st_03_4c_smoke_sym", "variant": "4c_sym_nibble_10k", "t_nt": max(4, n_theta), "t_nw": max(4, n_omega // 2), "table_encoding": "nibble_4bit", "mirror_symmetric": True, "agg_rule": "start_stay_weighted", "byte_cap": MLP_S1_CONTROLLER_BYTES},
            {"label": "st_04_4d_smoke_16k", "variant": "4d_nibble_16k", "t_nt": max(4, n_theta), "t_nw": max(4, n_omega), "table_encoding": "nibble_4bit", "mirror_symmetric": False, "agg_rule": "majority", "byte_cap": MLP_S1_TOTAL_BYTES_INCL_TRIG},
        ]
        return smoke[:budget]

    all_cfgs: list[dict[str, Any]] = [
        # (4a) Unpacked uint8 <= 10,002 B
        {"label": "st_01_4a_160x60_minmax", "variant": "4a_uint8_10k", "t_nt": 160, "t_nw": 60, "table_encoding": "uint8", "mirror_symmetric": False, "agg_rule": "min_max_cost", "byte_cap": MLP_S1_CONTROLLER_BYTES},
        {"label": "st_02_4a_160x60_sumreg", "variant": "4a_uint8_10k", "t_nt": 160, "t_nw": 60, "table_encoding": "uint8", "mirror_symmetric": False, "agg_rule": "min_sum_regret", "byte_cap": MLP_S1_CONTROLLER_BYTES},
        {"label": "st_03_4a_200x48_sumreg", "variant": "4a_uint8_10k", "t_nt": 200, "t_nw": 48, "table_encoding": "uint8", "mirror_symmetric": False, "agg_rule": "min_sum_regret", "byte_cap": MLP_S1_CONTROLLER_BYTES},
        # (4b) Packed 4-bit nibble <= 10,002 B (<= 20,004 entries)
        {"label": "st_04_4b_200x96_majority", "variant": "4b_nibble_10k", "t_nt": 200, "t_nw": 96, "table_encoding": "nibble_4bit", "mirror_symmetric": False, "agg_rule": "majority", "byte_cap": MLP_S1_CONTROLLER_BYTES},
        {"label": "st_05_4b_200x96_minmax", "variant": "4b_nibble_10k", "t_nt": 200, "t_nw": 96, "table_encoding": "nibble_4bit", "mirror_symmetric": False, "agg_rule": "min_max_cost", "byte_cap": MLP_S1_CONTROLLER_BYTES},
        {"label": "st_06_4b_200x96_sumreg", "variant": "4b_nibble_10k", "t_nt": 200, "t_nw": 96, "table_encoding": "nibble_4bit", "mirror_symmetric": False, "agg_rule": "min_sum_regret", "byte_cap": MLP_S1_CONTROLLER_BYTES},
        {"label": "st_07_4b_200x96_weighted", "variant": "4b_nibble_10k", "t_nt": 200, "t_nw": 96, "table_encoding": "nibble_4bit", "mirror_symmetric": False, "agg_rule": "start_stay_weighted", "byte_cap": MLP_S1_CONTROLLER_BYTES},
        {"label": "st_08_4b_160x120_sumreg", "variant": "4b_nibble_10k", "t_nt": 160, "t_nw": 120, "table_encoding": "nibble_4bit", "mirror_symmetric": False, "agg_rule": "min_sum_regret", "byte_cap": MLP_S1_CONTROLLER_BYTES},
        {"label": "st_09_4b_160x125_weighted", "variant": "4b_nibble_10k", "t_nt": 160, "t_nw": 125, "table_encoding": "nibble_4bit", "mirror_symmetric": False, "agg_rule": "start_stay_weighted", "byte_cap": MLP_S1_CONTROLLER_BYTES},
        {"label": "st_10_4b_200x100_weighted", "variant": "4b_nibble_10k", "t_nt": 200, "t_nw": 100, "table_encoding": "nibble_4bit", "mirror_symmetric": False, "agg_rule": "start_stay_weighted", "byte_cap": MLP_S1_CONTROLLER_BYTES},
        # (4c) Mirror-symmetric packed 4-bit <= 10,002 B (<= 40,008 effective / <= 20,004 unique)
        {"label": "st_11_4c_200x192_minmax", "variant": "4c_sym_nibble_10k", "t_nt": 200, "t_nw": 192, "table_encoding": "nibble_4bit", "mirror_symmetric": True, "agg_rule": "min_max_cost", "byte_cap": MLP_S1_CONTROLLER_BYTES},
        {"label": "st_12_4c_200x192_sumreg", "variant": "4c_sym_nibble_10k", "t_nt": 200, "t_nw": 192, "table_encoding": "nibble_4bit", "mirror_symmetric": True, "agg_rule": "min_sum_regret", "byte_cap": MLP_S1_CONTROLLER_BYTES},
        {"label": "st_13_4c_200x192_weighted", "variant": "4c_sym_nibble_10k", "t_nt": 200, "t_nw": 192, "table_encoding": "nibble_4bit", "mirror_symmetric": True, "agg_rule": "start_stay_weighted", "byte_cap": MLP_S1_CONTROLLER_BYTES},
        {"label": "st_14_4c_400x96_weighted", "variant": "4c_sym_nibble_10k", "t_nt": 400, "t_nw": 96, "table_encoding": "nibble_4bit", "mirror_symmetric": True, "agg_rule": "start_stay_weighted", "byte_cap": MLP_S1_CONTROLLER_BYTES},
        {"label": "st_15_4c_160x240_weighted", "variant": "4c_sym_nibble_10k", "t_nt": 160, "t_nw": 240, "table_encoding": "nibble_4bit", "mirror_symmetric": True, "agg_rule": "start_stay_weighted", "byte_cap": MLP_S1_CONTROLLER_BYTES},
        # (4d) Total-memory-matched packed 4-bit <= 16,402 B (matches MLP + 6,400 B trig table)
        {"label": "st_16_4d_200x160_majority", "variant": "4d_nibble_16k", "t_nt": 200, "t_nw": 160, "table_encoding": "nibble_4bit", "mirror_symmetric": False, "agg_rule": "majority", "byte_cap": MLP_S1_TOTAL_BYTES_INCL_TRIG},
        {"label": "st_17_4d_200x160_minmax", "variant": "4d_nibble_16k", "t_nt": 200, "t_nw": 160, "table_encoding": "nibble_4bit", "mirror_symmetric": False, "agg_rule": "min_max_cost", "byte_cap": MLP_S1_TOTAL_BYTES_INCL_TRIG},
        {"label": "st_18_4d_200x160_sumreg", "variant": "4d_nibble_16k", "t_nt": 200, "t_nw": 160, "table_encoding": "nibble_4bit", "mirror_symmetric": False, "agg_rule": "min_sum_regret", "byte_cap": MLP_S1_TOTAL_BYTES_INCL_TRIG},
        {"label": "st_19_4d_200x160_weighted", "variant": "4d_nibble_16k", "t_nt": 200, "t_nw": 160, "table_encoding": "nibble_4bit", "mirror_symmetric": False, "agg_rule": "start_stay_weighted", "byte_cap": MLP_S1_TOTAL_BYTES_INCL_TRIG},
        {"label": "st_20_4d_400x160_sym_weighted", "variant": "4d_sym_nibble_16k", "t_nt": 400, "t_nw": 160, "table_encoding": "nibble_4bit", "mirror_symmetric": True, "agg_rule": "start_stay_weighted", "byte_cap": MLP_S1_TOTAL_BYTES_INCL_TRIG},
    ]
    return all_cfgs[:budget]


def run_competitor_small_table(
    ctx: GridContext,
    dp: ExactDPResult,
    *,
    base_policy: Sequence[int] | None = None,
    budget: int = DEFAULT_TRIAL_BUDGET,
) -> dict[str, Any]:
    """Run Competitor 4 (memory-matched coarse lookup tables 4a..4d) with 20 logged trials."""
    t_start = time.perf_counter()
    cfgs = build_small_table_trial_configs(
        n_theta=ctx.n_theta, n_omega=ctx.n_omega, budget=budget
    )
    trials_log: list[dict[str, Any]] = []

    best_overall: tuple[tuple[int, ...], dict[str, Any], dict[str, Any]] | None = None
    best_10k: tuple[tuple[int, ...], dict[str, Any], dict[str, Any]] | None = None
    best_16k: tuple[tuple[int, ...], dict[str, Any], dict[str, Any]] | None = None
    best_by_variant: dict[str, tuple[tuple[int, ...], dict[str, Any], dict[str, Any]]] = {}

    for idx, cfg in enumerate(cfgs, start=1):
        t0 = time.perf_counter()
        ctrl = _build_coarse_small_table(
            ctx,
            dp,
            t_nt=cfg["t_nt"],
            t_nw=cfg["t_nw"],
            agg_rule=cfg["agg_rule"],
            mirror_symmetric=cfg["mirror_symmetric"],
            base_policy=base_policy,
        )
        mem = compute_memory_accounting(
            ctrl,
            m_trig=ctx.m_trig,
            table_encoding=cfg["table_encoding"],
            mirror_symmetric=cfg["mirror_symmetric"],
        )
        if mem["controller_bytes"] > cfg["byte_cap"]:
            raise RuntimeError(
                f"Small table {cfg['label']} exceeded byte cap: {mem['controller_bytes']} > {cfg['byte_cap']}"
            )
        metrics = evaluate_rival_controller(ctx, ctrl)
        elapsed = round(time.perf_counter() - t0, 3)

        rec = {
            "trial_id": idx,
            "label": cfg["label"],
            "variant": cfg["variant"],
            "config": cfg,
            "memory": mem,
            "fine_grid_metrics": metrics,
            "elapsed_s": elapsed,
        }
        trials_log.append(rec)

        rkey = _trial_ranking_key(metrics)
        if best_overall is None or rkey > best_overall[0]:
            best_overall = (rkey, rec, ctrl)
        if mem["total_bytes_incl_trig"] <= MLP_S1_CONTROLLER_BYTES:
            if best_10k is None or rkey > best_10k[0]:
                best_10k = (rkey, rec, ctrl)
        if mem["total_bytes_incl_trig"] <= MLP_S1_TOTAL_BYTES_INCL_TRIG:
            if best_16k is None or rkey > best_16k[0]:
                best_16k = (rkey, rec, ctrl)
        var = cfg["variant"]
        if var not in best_by_variant or rkey > best_by_variant[var][0]:
            best_by_variant[var] = (rkey, rec, ctrl)

    assert best_overall is not None
    xcheck_10k = (
        cross_verify_with_checker_a(ctx, best_10k[2], best_10k[1]["fine_grid_metrics"])
        if best_10k is not None
        else {"checker_a_native": False, "verified": False}
    )
    xcheck_16k = (
        cross_verify_with_checker_a(ctx, best_16k[2], best_16k[1]["fine_grid_metrics"])
        if best_16k is not None
        else {"checker_a_native": False, "verified": False}
    )

    return {
        "competitor": "small_table",
        "trials_budget": budget,
        "trials_logged": len(trials_log),
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "best_trial_id": best_overall[1]["trial_id"],
        "best_label": best_overall[1]["label"],
        "best_metrics": best_overall[1]["fine_grid_metrics"],
        "best_memory": best_overall[1]["memory"],
        "best_controller": best_overall[2],
        "best_within_10002_bytes": (
            {
                "trial_id": best_10k[1]["trial_id"],
                "label": best_10k[1]["label"],
                "variant": best_10k[1]["variant"],
                "metrics": best_10k[1]["fine_grid_metrics"],
                "memory": best_10k[1]["memory"],
                "controller": best_10k[2],
                "checker_a_cross_check": xcheck_10k,
            }
            if best_10k is not None
            else None
        ),
        "best_within_16402_bytes": (
            {
                "trial_id": best_16k[1]["trial_id"],
                "label": best_16k[1]["label"],
                "variant": best_16k[1]["variant"],
                "metrics": best_16k[1]["fine_grid_metrics"],
                "memory": best_16k[1]["memory"],
                "controller": best_16k[2],
                "checker_a_cross_check": xcheck_16k,
            }
            if best_16k is not None
            else None
        ),
        "best_by_variant": {
            var: {
                "trial_id": item[1]["trial_id"],
                "label": item[1]["label"],
                "metrics": item[1]["fine_grid_metrics"],
                "memory": item[1]["memory"],
            }
            for var, item in sorted(best_by_variant.items())
        },
        "trials": trials_log,
    }


# ---------------------------------------------------------------------------
# End-to-End S2 Orchestrator & Canonical JSON Exports
# ---------------------------------------------------------------------------


def _compact_summary_entry(
    *,
    label: str,
    controller_kind: str,
    trial_id: int,
    trials_logged: int,
    trials_budget: int,
    metrics: dict[str, Any],
    memory: dict[str, Any],
    spec_file: str | None = None,
    spec_digest: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out = {
        "label": label,
        "controller_kind": controller_kind,
        "best_trial_id": trial_id,
        "trials_logged": trials_logged,
        "trials_budget": trials_budget,
        "good_cells": metrics["good_cells"],
        "total_cells": metrics["total_cells"],
        "good_fraction": metrics["good_fraction"],
        "good_pct": metrics["good_pct"],
        "start_box_all_good": metrics["start_box_all_good"],
        "start_box_good_cells": metrics["start_box_good_cells"],
        "start_box_total_cells": metrics["start_box_total_cells"],
        "stay_invariant_covers_goal": metrics["stay_invariant_covers_goal"],
        "stay_inv_cells": metrics["stay_inv_cells"],
        "goal_hit_cells_in_stay": metrics["goal_hit_cells_in_stay"],
        "goal_hit_cells_total": metrics["goal_hit_cells_total"],
        "max_steps_from_start": metrics["max_steps_from_start"],
        "max_rank_overall": metrics["max_rank_overall"],
        "tube_from_start_cells": metrics["tube_from_start_cells"],
        "meets_s1_control_bar": metrics["meets_s1_control_bar"],
        "controller_bytes": memory["controller_bytes"],
        "trig_table_bytes": memory["trig_table_bytes"],
        "total_bytes_incl_trig": memory["total_bytes_incl_trig"],
        "uses_trig_table": memory["uses_trig_table"],
        "param_count": memory["param_count"],
        "encoding": memory["encoding"],
        "cell_mask_sha256": metrics["cell_mask_sha256"],
        "allowed_mask_sha256": metrics["allowed_mask_sha256"],
        "spec_file": spec_file,
        "spec_digest": spec_digest,
    }
    if extra:
        out.update(extra)
    return out


def _strip_controllers_for_receipt(comp_res: dict[str, Any]) -> dict[str, Any]:
    """Strip huge controller payloads (e.g., 384k table arrays) from the main receipt JSON.

    Full canonical controller specs are written individually under `specs/*.json` so Checker B
    can independently verify every winning competitor without bloating the summary receipt.
    """
    out: dict[str, Any] = {}
    for k, v in comp_res.items():
        if k == "best_controller":
            out["best_controller_sha256"] = canonical_digest(v)
        elif k in (
            "best_native_hand",
            "best_hand_af",
            "oracle_zero_sensor_noise",
            "best_scw",
            "best_mw",
            "best_within_10002_bytes",
            "best_within_16402_bytes",
        ) and isinstance(v, dict):
            sub = {}
            for sk, sv in v.items():
                if sk == "controller":
                    sub["controller_sha256"] = canonical_digest(sv)
                else:
                    sub[sk] = sv
            out[k] = sub
        else:
            out[k] = v
    return out


def run_s2_benchmark(
    *,
    n_theta: int = 800,
    n_omega: int = 480,
    coarse_theta: int = 400,
    coarse_omega: int = 240,
    delta_num: int = DEFAULT_DELTA_NUM,
    delta_den: int = DEFAULT_DELTA_DEN,
    m_trig: int = M_TRIG_DEFAULT,
    budget: int = DEFAULT_TRIAL_BUDGET,
    out_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute the complete pre-registered S2 Fair Competitors benchmark."""
    t_total_start = time.perf_counter()

    def _log(msg: str) -> None:
        if verbose:
            print(msg, file=sys.stderr, flush=True)

    _log(f"[S2] Building trig table (M_trig={m_trig}) and exact transition grids ({coarse_theta}x{coarse_omega}, {n_theta}x{n_omega})...")
    t0 = time.perf_counter()
    sin_tbl, cos_tbl = build_trig_table(m_trig)
    ctx_coarse = build_grid_context(
        coarse_theta,
        coarse_omega,
        delta_num=delta_num,
        delta_den=delta_den,
        m_trig=m_trig,
        sin_table=sin_tbl,
        cos_table=cos_tbl,
    )
    t_coarse_tg = round(time.perf_counter() - t0, 3)

    t1 = time.perf_counter()
    ctx_fine = build_grid_context(
        n_theta,
        n_omega,
        delta_num=delta_num,
        delta_den=delta_den,
        m_trig=m_trig,
        sin_table=sin_tbl,
        cos_table=cos_tbl,
        skip_trig_verify=True,
    )
    t_fine_tg = round(time.perf_counter() - t1, 3)
    _log(f"[S2] Grids ready: coarse_tg={t_coarse_tg}s, fine_tg={t_fine_tg}s")

    # Solve exact DP on both grids
    _log("[S2] Solving exact DP value iteration on coarse and fine grids...")
    dp_coarse = solve_exact_dp(ctx_coarse)
    dp_fine = solve_exact_dp(ctx_fine)
    _log(
        f"[S2] Exact DP done: coarse={dp_coarse.dp_seconds}s, fine={dp_fine.dp_seconds}s "
        f"(fine StayInv* covers goal={dp_fine.stay_covers_goal})"
    )

    # 1. Competitor 1: Hand-designed rule
    _log(f"[S2] Running Competitor 1 (hand_rule, {budget} trials)...")
    res_hand = run_competitor_hand(ctx_fine, ctx_coarse, budget=budget)
    _log(
        f"[S2] Hand best ({res_hand['best_label']}): "
        f"good={res_hand['best_metrics']['good_pct']}%, "
        f"start_all_good={res_hand['best_metrics']['start_box_all_good']}, "
        f"stay_ok={res_hand['best_metrics']['stay_invariant_covers_goal']} ({res_hand['elapsed_s']}s)"
    )

    # 2. Competitor 2: Full torque lookup table
    _log(f"[S2] Running Competitor 2 (full_table, {budget} trials + oracle)...")
    res_table = run_competitor_full_table(ctx_fine, dp_fine, budget=budget)
    _log(
        f"[S2] Full table fair best ({res_table['best_label']}): "
        f"good={res_table['best_metrics']['good_pct']}%, "
        f"start_all_good={res_table['best_metrics']['start_box_all_good']}, "
        f"stay_ok={res_table['best_metrics']['stay_invariant_covers_goal']} | "
        f"oracle good={res_table['oracle_zero_sensor_noise']['metrics']['good_pct']}% ({res_table['elapsed_s']}s)"
    )

    # 3. Competitor 3: Axis-aligned decision tree
    _log(f"[S2] Running Competitor 3 (decision_tree, {budget} trials)...")
    res_tree = run_competitor_decision_tree(
        ctx_fine,
        dp_fine,
        ctx_coarse,
        dp_coarse,
        teacher_policy_fine=res_table["best_controller"]["actions"],
        budget=budget,
    )
    _log(
        f"[S2] Tree best ({res_tree['best_label']}): "
        f"good={res_tree['best_metrics']['good_pct']}%, "
        f"start_all_good={res_tree['best_metrics']['start_box_all_good']}, "
        f"stay_ok={res_tree['best_metrics']['stay_invariant_covers_goal']} ({res_tree['elapsed_s']}s)"
    )

    # 4. Competitor 4: Small memory-matched coarse lookup table
    _log(f"[S2] Running Competitor 4 (small_table, {budget} trials)...")
    res_small = run_competitor_small_table(
        ctx_fine,
        dp_fine,
        base_policy=res_table["best_controller"]["actions"],
        budget=budget,
    )
    _log(
        f"[S2] Small table best ({res_small['best_label']}): "
        f"good={res_small['best_metrics']['good_pct']}%, "
        f"start_all_good={res_small['best_metrics']['start_box_all_good']}, "
        f"stay_ok={res_small['best_metrics']['stay_invariant_covers_goal']} ({res_small['elapsed_s']}s)"
    )

    # Export canonical JSON specs for Checker B independent cross-verification
    spec_exports: dict[str, dict[str, Any]] = {}
    export_candidates: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]] = []

    if res_hand["best_native_hand"] is not None:
        export_candidates.append(
            (
                "rival_hand_native",
                res_hand["best_native_hand"]["controller"],
                res_hand["best_native_hand"]["metrics"],
                res_hand["best_native_hand"]["memory"],
            )
        )
    if res_hand["best_hand_af"] is not None:
        export_candidates.append(
            (
                "rival_hand_af",
                res_hand["best_hand_af"]["controller"],
                res_hand["best_hand_af"]["metrics"],
                res_hand["best_hand_af"]["memory"],
            )
        )
    export_candidates.append(
        (
            "rival_table_fair",
            res_table["best_controller"],
            res_table["best_metrics"],
            res_table["best_memory"],
        )
    )
    export_candidates.append(
        (
            "rival_table_oracle",
            res_table["oracle_zero_sensor_noise"]["controller"],
            res_table["oracle_zero_sensor_noise"]["metrics"],
            res_table["oracle_zero_sensor_noise"]["memory"],
        )
    )
    if res_tree["best_scw"] is not None:
        export_candidates.append(
            (
                "rival_tree_scw",
                res_tree["best_scw"]["controller"],
                res_tree["best_scw"]["metrics"],
                res_tree["best_scw"]["memory"],
            )
        )
    if res_tree["best_mw"] is not None:
        export_candidates.append(
            (
                "rival_tree_mw",
                res_tree["best_mw"]["controller"],
                res_tree["best_mw"]["metrics"],
                res_tree["best_mw"]["memory"],
            )
        )
    if res_small["best_within_10002_bytes"] is not None:
        export_candidates.append(
            (
                "rival_small_table_10k",
                res_small["best_within_10002_bytes"]["controller"],
                res_small["best_within_10002_bytes"]["metrics"],
                res_small["best_within_10002_bytes"]["memory"],
            )
        )
    if res_small["best_within_16402_bytes"] is not None:
        export_candidates.append(
            (
                "rival_small_table_16k",
                res_small["best_within_16402_bytes"]["controller"],
                res_small["best_within_16402_bytes"]["metrics"],
                res_small["best_within_16402_bytes"]["memory"],
            )
        )

    out_path = Path(out_dir) if out_dir is not None else None
    specs_dir = (out_path / "specs") if out_path is not None else None
    if specs_dir is not None:
        specs_dir.mkdir(parents=True, exist_ok=True)

    for key, ctrl_obj, met_obj, mem_obj in export_candidates:
        spec_obj = build_rival_spec(ctx_fine, ctrl_obj)
        spec_obj["plan_commit"] = PLAN_COMMIT
        spec_obj["memory_accounting"] = mem_obj
        spec_obj["checker_a_verdict"] = met_obj
        rel_name = f"specs/{key}_spec.json"
        if specs_dir is not None:
            digest = save_canonical_json(specs_dir / f"{key}_spec.json", spec_obj)
        else:
            digest = canonical_digest(spec_obj)
        spec_exports[key] = {
            "spec_file": rel_name,
            "spec_digest": digest,
            "controller_kind": ctrl_obj["kind"],
            "cell_mask_sha256": met_obj["cell_mask_sha256"],
            "allowed_mask_sha256": met_obj["allowed_mask_sha256"],
        }

    hand_winner_key = (
        "rival_hand_native" if res_hand["best_controller_kind"] == "hand" else "rival_hand_af"
    )
    tree_winner_key = (
        "rival_tree_scw" if res_tree["best_controller_kind"] == "tree" else "rival_tree_mw"
    )
    small_winner_key = (
        "rival_small_table_10k"
        if (
            res_small["best_within_10002_bytes"] is not None
            and res_small["best_within_10002_bytes"]["trial_id"] == res_small["best_trial_id"]
        )
        else "rival_small_table_16k"
    )

    hand_passes_s1 = bool(res_hand["best_metrics"]["meets_s1_control_bar"])
    headline_constraint = (
        "Hand-designed rule met the S1 control bar; headline MUST NOT claim networks are better."
        if hand_passes_s1
        else "Hand-designed rule did not meet the S1 control bar; publish the complete S2 comparison table honestly."
    )

    rivals_summary: dict[str, Any] = {
        "schema": RIVALS_SUMMARY_SCHEMA,
        "plan_commit": PLAN_COMMIT,
        "epistemic_grade": "computed_not_proved",
        "epistemic_notice": (
            "Computed by exact-integer Checker A outside Lean (computed_not_proved); "
            "canonical specs exported for independent Checker B verification. "
            "Idealised frictionless, zero-delay mathematical pendulum model."
        ),
        "grid": {
            "n_theta": n_theta,
            "n_omega": n_omega,
            "total_cells": n_theta * n_omega,
            "coarse_theta": coarse_theta,
            "coarse_omega": coarse_omega,
            "delta_num": delta_num,
            "delta_den": delta_den,
            "m_trig": m_trig,
            "rho_theta_num": ctx_fine.rho_theta_num,
            "rho_theta_den": ctx_fine.rho_theta_den,
            "rho_omega_num": ctx_fine.rho_omega_num,
            "rho_omega_den": ctx_fine.rho_omega_den,
            "trig_table_sha256": ctx_fine.trig_table_sha256,
        },
        "s1_pass_mark_reference": {
            "max_weights": S1_MAX_WEIGHTS,
            "mlp_controller_bytes": MLP_S1_CONTROLLER_BYTES,
            "trig_table_bytes": TRIG_TABLE_BYTES,
            "mlp_total_bytes_incl_trig": MLP_S1_TOTAL_BYTES_INCL_TRIG,
            "min_good_fraction": 0.85,
            "require_start_box_all_good": True,
            "require_stay_covers_goal": True,
        },
        "headline_guard": {
            "hand_rule_passes_s1_bar": hand_passes_s1,
            "headline_constraint": headline_constraint,
        },
        "rival_hand": _compact_summary_entry(
            label=res_hand["best_label"],
            controller_kind=res_hand["best_controller_kind"],
            trial_id=res_hand["best_trial_id"],
            trials_logged=res_hand["trials_logged"],
            trials_budget=res_hand["trials_budget"],
            metrics=res_hand["best_metrics"],
            memory=res_hand["best_memory"],
            spec_file=spec_exports[hand_winner_key]["spec_file"],
            spec_digest=spec_exports[hand_winner_key]["spec_digest"],
            extra={
                "native_hand_best": (
                    _compact_summary_entry(
                        label=res_hand["best_native_hand"]["label"],
                        controller_kind="hand",
                        trial_id=res_hand["best_native_hand"]["trial_id"],
                        trials_logged=res_hand["trials_logged"],
                        trials_budget=res_hand["trials_budget"],
                        metrics=res_hand["best_native_hand"]["metrics"],
                        memory=res_hand["best_native_hand"]["memory"],
                        spec_file=spec_exports["rival_hand_native"]["spec_file"],
                        spec_digest=spec_exports["rival_hand_native"]["spec_digest"],
                    )
                    if res_hand["best_native_hand"] is not None
                    else None
                ),
                "hand_af_best": (
                    _compact_summary_entry(
                        label=res_hand["best_hand_af"]["label"],
                        controller_kind="hand_af",
                        trial_id=res_hand["best_hand_af"]["trial_id"],
                        trials_logged=res_hand["trials_logged"],
                        trials_budget=res_hand["trials_budget"],
                        metrics=res_hand["best_hand_af"]["metrics"],
                        memory=res_hand["best_hand_af"]["memory"],
                        spec_file=spec_exports["rival_hand_af"]["spec_file"],
                        spec_digest=spec_exports["rival_hand_af"]["spec_digest"],
                    )
                    if res_hand["best_hand_af"] is not None
                    else None
                ),
            },
        ),
        "rival_table": _compact_summary_entry(
            label=res_table["best_label"],
            controller_kind="table",
            trial_id=res_table["best_trial_id"],
            trials_logged=res_table["trials_logged"],
            trials_budget=res_table["trials_budget"],
            metrics=res_table["best_metrics"],
            memory=res_table["best_memory"],
            spec_file=spec_exports["rival_table_fair"]["spec_file"],
            spec_digest=spec_exports["rival_table_fair"]["spec_digest"],
            extra={
                "sensor_mode": "fair_sensor_rounded_2a",
                "memory_ratio_vs_mlp_payload": round(
                    res_table["best_memory"]["controller_bytes"] / MLP_S1_CONTROLLER_BYTES, 2
                ),
                "memory_ratio_vs_mlp_total": round(
                    res_table["best_memory"]["total_bytes_incl_trig"] / MLP_S1_TOTAL_BYTES_INCL_TRIG,
                    2,
                ),
                "oracle_zero_sensor_noise_2b": _compact_summary_entry(
                    label="full_table_oracle_2b",
                    controller_kind="table",
                    trial_id=0,
                    trials_logged=1,
                    trials_budget=1,
                    metrics=res_table["oracle_zero_sensor_noise"]["metrics"],
                    memory=res_table["oracle_zero_sensor_noise"]["memory"],
                    spec_file=spec_exports["rival_table_oracle"]["spec_file"],
                    spec_digest=spec_exports["rival_table_oracle"]["spec_digest"],
                ),
            },
        ),
        "rival_tree": _compact_summary_entry(
            label=res_tree["best_label"],
            controller_kind=res_tree["best_controller_kind"],
            trial_id=res_tree["best_trial_id"],
            trials_logged=res_tree["trials_logged"],
            trials_budget=res_tree["trials_budget"],
            metrics=res_tree["best_metrics"],
            memory=res_tree["best_memory"],
            spec_file=spec_exports[tree_winner_key]["spec_file"],
            spec_digest=spec_exports[tree_winner_key]["spec_digest"],
            extra={
                "best_scw_tree": (
                    _compact_summary_entry(
                        label=res_tree["best_scw"]["label"],
                        controller_kind="tree",
                        trial_id=res_tree["best_scw"]["trial_id"],
                        trials_logged=res_tree["trials_logged"],
                        trials_budget=res_tree["trials_budget"],
                        metrics=res_tree["best_scw"]["metrics"],
                        memory=res_tree["best_scw"]["memory"],
                        spec_file=spec_exports["rival_tree_scw"]["spec_file"],
                        spec_digest=spec_exports["rival_tree_scw"]["spec_digest"],
                    )
                    if res_tree["best_scw"] is not None
                    else None
                ),
                "best_mw_tree": (
                    _compact_summary_entry(
                        label=res_tree["best_mw"]["label"],
                        controller_kind="tree_mw",
                        trial_id=res_tree["best_mw"]["trial_id"],
                        trials_logged=res_tree["trials_logged"],
                        trials_budget=res_tree["trials_budget"],
                        metrics=res_tree["best_mw"]["metrics"],
                        memory=res_tree["best_mw"]["memory"],
                        spec_file=spec_exports["rival_tree_mw"]["spec_file"],
                        spec_digest=spec_exports["rival_tree_mw"]["spec_digest"],
                    )
                    if res_tree["best_mw"] is not None
                    else None
                ),
                "best_by_variant": res_tree["best_by_variant"],
            },
        ),
        "rival_small_table": _compact_summary_entry(
            label=res_small["best_label"],
            controller_kind="small_table",
            trial_id=res_small["best_trial_id"],
            trials_logged=res_small["trials_logged"],
            trials_budget=res_small["trials_budget"],
            metrics=res_small["best_metrics"],
            memory=res_small["best_memory"],
            spec_file=spec_exports[small_winner_key]["spec_file"],
            spec_digest=spec_exports[small_winner_key]["spec_digest"],
            extra={
                "best_within_10002_bytes": (
                    _compact_summary_entry(
                        label=res_small["best_within_10002_bytes"]["label"],
                        controller_kind="small_table",
                        trial_id=res_small["best_within_10002_bytes"]["trial_id"],
                        trials_logged=res_small["trials_logged"],
                        trials_budget=res_small["trials_budget"],
                        metrics=res_small["best_within_10002_bytes"]["metrics"],
                        memory=res_small["best_within_10002_bytes"]["memory"],
                        spec_file=spec_exports["rival_small_table_10k"]["spec_file"],
                        spec_digest=spec_exports["rival_small_table_10k"]["spec_digest"],
                    )
                    if res_small["best_within_10002_bytes"] is not None
                    else None
                ),
                "best_within_16402_bytes": (
                    _compact_summary_entry(
                        label=res_small["best_within_16402_bytes"]["label"],
                        controller_kind="small_table",
                        trial_id=res_small["best_within_16402_bytes"]["trial_id"],
                        trials_logged=res_small["trials_logged"],
                        trials_budget=res_small["trials_budget"],
                        metrics=res_small["best_within_16402_bytes"]["metrics"],
                        memory=res_small["best_within_16402_bytes"]["memory"],
                        spec_file=spec_exports["rival_small_table_16k"]["spec_file"],
                        spec_digest=spec_exports["rival_small_table_16k"]["spec_digest"],
                    )
                    if res_small["best_within_16402_bytes"] is not None
                    else None
                ),
                "best_by_variant": res_small["best_by_variant"],
            },
        ),
        "model_limits": list(MODEL_LIMITS),
    }

    total_elapsed = round(time.perf_counter() - t_total_start, 3)
    receipt: dict[str, Any] = {
        "schema": RIVALS_RECEIPT_SCHEMA,
        "plan_commit": PLAN_COMMIT,
        "epistemic_grade": "computed_not_proved",
        "epistemic_notice": rivals_summary["epistemic_notice"],
        "timings_s": {
            "coarse_transition_grid": t_coarse_tg,
            "fine_transition_grid": t_fine_tg,
            "coarse_dp": dp_coarse.dp_seconds,
            "fine_dp": dp_fine.dp_seconds,
            "competitor_1_hand": res_hand["elapsed_s"],
            "competitor_2_full_table": res_table["elapsed_s"],
            "competitor_3_decision_tree": res_tree["elapsed_s"],
            "competitor_4_small_table": res_small["elapsed_s"],
            "total": total_elapsed,
        },
        "grid": rivals_summary["grid"],
        "s1_pass_mark_reference": rivals_summary["s1_pass_mark_reference"],
        "headline_guard": rivals_summary["headline_guard"],
        "exported_specs": spec_exports,
        "summary": rivals_summary,
        "competitors": {
            "hand_rule": _strip_controllers_for_receipt(res_hand),
            "full_table": _strip_controllers_for_receipt(res_table),
            "decision_tree": _strip_controllers_for_receipt(res_tree),
            "small_table": _strip_controllers_for_receipt(res_small),
        },
        "model_limits": list(MODEL_LIMITS),
    }

    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        save_canonical_json(out_path / "rivals_summary.json", rivals_summary)
        save_canonical_json(out_path / "s2_rivals_receipt.json", receipt)
        _log(f"[S2] Wrote outputs to {out_path} in {total_elapsed}s.")

    return receipt


def run_smoke(out_dir: str | Path | None = None, verbose: bool = False) -> dict[str, Any]:
    """Fast end-to-end smoke test of all 4 competitors on a small grid (< 5 s)."""
    return run_s2_benchmark(
        n_theta=80,
        n_omega=48,
        coarse_theta=60,
        coarse_omega=36,
        m_trig=160,
        budget=4,
        out_dir=out_dir,
        verbose=verbose,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Round 9 SWING Pass Mark S2: Fair Competitors Benchmark (computed_not_proved)."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--smoke",
        action="store_true",
        help="Run all 4 competitors on a fast small test grid (< 5 s).",
    )
    mode.add_argument(
        "--run-s2",
        action="store_true",
        help="Run the full pre-registered (800, 480) S2 benchmark (20 logged trials/class).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for s2_rivals_receipt.json, rivals_summary.json, and specs/*.json.",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress stderr progress logs.")
    args = parser.parse_args(argv)

    if args.smoke:
        receipt = run_smoke(out_dir=args.out_dir, verbose=not args.quiet)
    else:
        receipt = run_s2_benchmark(
            n_theta=800,
            n_omega=480,
            coarse_theta=400,
            coarse_omega=240,
            budget=DEFAULT_TRIAL_BUDGET,
            out_dir=args.out_dir,
            verbose=not args.quiet,
        )

    brief = {
        "schema": receipt["schema"],
        "epistemic_grade": receipt["epistemic_grade"],
        "timings_s": receipt["timings_s"],
        "headline_guard": receipt["headline_guard"],
        "rivals": {
            k: {
                "label": receipt["summary"][k]["label"],
                "good_pct": receipt["summary"][k]["good_pct"],
                "start_box_all_good": receipt["summary"][k]["start_box_all_good"],
                "stay_invariant_covers_goal": receipt["summary"][k]["stay_invariant_covers_goal"],
                "controller_bytes": receipt["summary"][k]["controller_bytes"],
                "total_bytes_incl_trig": receipt["summary"][k]["total_bytes_incl_trig"],
                "trials_logged": receipt["summary"][k]["trials_logged"],
            }
            for k in ("rival_hand", "rival_table", "rival_tree", "rival_small_table")
        },
    }
    print(json.dumps(brief, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
