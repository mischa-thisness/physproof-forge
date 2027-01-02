"""Canonical specification, exact rational trig table builder, and Q4.11 evaluator for Round 9 SWING.

Pure Python >=3.10 standard library (zero third-party dependencies, zero floating-point trust).
Wire schemas: `r9-swing-pendulum-v1` (spec / bundle) and `r9-swing-cert-v1` (certificate).
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import struct
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "r9-swing-pendulum-v1"
CERT_SCHEMA_VERSION = "r9-swing-cert-v1"

# Continuous-time ODE parameters: theta' = omega, omega' = sin(theta) + u_k + d(t)
H_NUM = 1
H_DEN = 5
N_SUBSTEPS = 4
TAU_NUM = 1
TAU_DEN = 20

# 9 fixed torques: u_k = (k - 4) / 10 for k in 0..8
N_ACTIONS = 9
TORQUE_NUMS: tuple[int, ...] = (-4, -3, -2, -1, 0, 1, 2, 3, 4)
TORQUE_DEN = 10

# Velocity domain: omega in [-W, W] with W = 5/2
W_NUM = 5
W_DEN = 2

# Provable rational bounds on pi matching Mathlib Real.pi_gt_d6 / Real.pi_lt_d6
PI_LO = Fraction(3141592, 10**6)
PI_HI = Fraction(3141593, 10**6)

# Target, stay-at-top invariant, and hanging-still start boxes
GOAL_NUM = 3
GOAL_DEN = 20
STAY_NUM = 3
STAY_DEN = 10
START_NUM = 1
START_DEN = 20

# Default S1 disturbance bound delta = 1/200
DEFAULT_DELTA_NUM = 1
DEFAULT_DELTA_DEN = 200

# Sensor quantization and trig lookup table parameters
M_TRIG_DEFAULT = 1600
Q_SHIFT = 11
Q_SCALE = 1 << Q_SHIFT  # 2048
RHO_THETA_NUM = 1
RHO_THETA_DEN = 2048
RHO_OMEGA_NUM = 1
RHO_OMEGA_DEN = 2048

# Exact tolerance for trig table verification (Plan §2.2): 1/4096 (half-LSB) + 10^-6
TRIG_TOL = Fraction(1, 4096) + Fraction(1, 1_000_000)

# S1 Q4.11 MLP parameter budget ([3, 64, 64, 9] = 5001)
S1_MAX_WEIGHTS = 5001

# Supported ODE flow engines & IBP modes (Plan §2.4)
DEFAULT_FLOW_MODE = "plan_q30"
SUPPORTED_FLOW_MODES: frozenset[str] = frozenset({"plan_q30", "taylor12"})
SUPPORTED_IBP_MODES: frozenset[str] = frozenset({"box_ibp", "per_m_ibp", "exact_enum"})

# Map Plan §2.5 and Checker A controller kind names to canonical internal kinds
CONTROLLER_KIND_ALIASES: dict[str, str] = {
    "q411_mlp": "q411_mlp",
    "mlp_q411": "q411_mlp",
    "table": "table",
    "full_lut": "table",
    "small_table": "small_table",
    "coarse_lut": "small_table",
    "tree": "tree",
    "decision_tree": "tree",
    "hand": "hand",
    "hand_energy": "hand",
}

CANONICAL_PLAN_KIND: dict[str, str] = {
    "q411_mlp": "mlp_q411",
    "table": "full_lut",
    "small_table": "coarse_lut",
    "tree": "decision_tree",
    "hand": "hand_energy",
}

SUPPORTED_CONTROLLER_KINDS: frozenset[str] = frozenset(CONTROLLER_KIND_ALIASES.keys())


def is_exact_int(val: Any) -> bool:
    """Return True strictly for Python int (excluding bool)."""
    return isinstance(val, int) and not isinstance(val, bool)


def frac_floor(x: Fraction) -> int:
    """Exact mathematical floor of a Fraction."""
    return x.numerator // x.denominator


def frac_ceil(x: Fraction) -> int:
    """Exact mathematical ceiling of a Fraction."""
    return -((-x.numerator) // x.denominator)


def _arctan_unit_recip_bounds(inv_x: int, pairs: int) -> tuple[Fraction, Fraction]:
    """Exact alternating-series enclosure of arctan(1 / inv_x) for integer inv_x >= 2."""
    if inv_x < 2 or pairs < 1:
        raise ValueError("inv_x must be >= 2 and pairs >= 1")
    inv_x2 = inv_x * inv_x
    total = Fraction(0)
    pow_den = inv_x
    for k in range(2 * pairs):
        term = Fraction(1, (2 * k + 1) * pow_den)
        if k % 2 == 0:
            total += term
        else:
            total -= term
        pow_den *= inv_x2
    lo = total
    hi = total + Fraction(1, (4 * pairs + 1) * pow_den)
    return lo, hi


def compute_pi_machin_bounds(pairs: int = 12) -> tuple[Fraction, Fraction]:
    """Compute provable high-precision rational bounds on pi via Machin's identity."""
    a5_lo, a5_hi = _arctan_unit_recip_bounds(5, pairs)
    a239_lo, a239_hi = _arctan_unit_recip_bounds(239, pairs)
    return 16 * a5_lo - 4 * a239_hi, 16 * a5_hi - 4 * a239_lo


def _sin_nonneg_rational_bounds(x: Fraction) -> tuple[Fraction, Fraction]:
    """Exact alternating-series enclosure of sin(x) for exact rational 0 <= x <= 1."""
    if x < 0 or x > 1:
        raise ValueError(f"Expected 0 <= x <= 1, got {x}")
    if x == 0:
        return Fraction(0), Fraction(0)
    x2 = x * x
    term = x
    s = term
    for deg in (3, 5, 7, 9, 11):
        term = term * x2 / ((deg - 1) * deg)
        if (deg // 2) % 2 == 1:
            s -= term
        else:
            s += term
    lo = s
    term13 = term * x2 / (12 * 13)
    hi = s + term13
    if lo < -1:
        lo = Fraction(-1)
    if hi > 1:
        hi = Fraction(1)
    return lo, hi


def _cos_nonneg_rational_bounds(x: Fraction) -> tuple[Fraction, Fraction]:
    """Exact alternating-series enclosure of cos(x) for exact rational 0 <= x <= 1."""
    if x < 0 or x > 1:
        raise ValueError(f"Expected 0 <= x <= 1, got {x}")
    if x == 0:
        return Fraction(1), Fraction(1)
    x2 = x * x
    term = Fraction(1)
    c = term
    for deg in (2, 4, 6, 8, 10, 12):
        term = term * x2 / ((deg - 1) * deg)
        if (deg // 2) % 2 == 1:
            c -= term
        else:
            c += term
    hi = c
    term14 = term * x2 / (13 * 14)
    lo = c - term14
    if lo < -1:
        lo = Fraction(-1)
    if hi > 1:
        hi = Fraction(1)
    return lo, hi


def _sin_rational_point_bounds(x: Fraction) -> tuple[Fraction, Fraction]:
    """Exact enclosure of sin(x) for rational -1 <= x <= 1."""
    if x >= 0:
        return _sin_nonneg_rational_bounds(x)
    lo, hi = _sin_nonneg_rational_bounds(-x)
    return -hi, -lo


def exact_sin_cos_pi_multiple_bounds(
    r: Fraction,
    pi_lo: Fraction = PI_LO,
    pi_hi: Fraction = PI_HI,
) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    """Exact outward-rounded enclosure of (sin(r * pi), cos(r * pi)) for any rational r."""
    q = frac_floor(2 * r + Fraction(1, 2))
    r_red = r - Fraction(q, 2)
    if r_red >= 0:
        y_lo = r_red * pi_lo
        y_hi = r_red * pi_hi
    else:
        y_lo = r_red * pi_hi
        y_hi = r_red * pi_lo

    sy_lo, _ = _sin_rational_point_bounds(y_lo)
    _, sy_hi = _sin_rational_point_bounds(y_hi)

    abs_lo = Fraction(0) if (y_lo <= 0 <= y_hi) else min(abs(y_lo), abs(y_hi))
    abs_hi = max(abs(y_lo), abs(y_hi))
    cy_lo, _ = _cos_nonneg_rational_bounds(abs_hi)
    _, cy_hi = _cos_nonneg_rational_bounds(abs_lo)

    quad = q % 4
    if quad == 0:
        return sy_lo, sy_hi, cy_lo, cy_hi
    if quad == 1:
        return cy_lo, cy_hi, -sy_hi, -sy_lo
    if quad == 2:
        return -sy_hi, -sy_lo, -cy_hi, -cy_lo
    return -cy_hi, -cy_lo, sy_lo, sy_hi


def _round_q11_from_bounds(lo: Fraction, hi: Fraction) -> int:
    """Round an exact narrow rational interval [lo, hi] to nearest integer in [-2048, 2048]."""
    mid = (lo + hi) / 2
    q = int(round(mid * Q_SCALE))
    if q < -Q_SCALE:
        return -Q_SCALE
    if q > Q_SCALE:
        return Q_SCALE
    return q


def build_trig_table(m_trig: int = M_TRIG_DEFAULT) -> tuple[list[int], list[int]]:
    """Build exact deterministic Q4.11 (sin, cos) lookup tables with zero floating-point trust.

    Entry m covers bin center phi_m = -pi + (m + 1/2) * 2*pi / m_trig.
    Uses outward-rounded 18-digit Machin pi bounds and exact alternating-series enclosures.
    """
    if not is_exact_int(m_trig) or m_trig <= 0:
        raise ValueError(f"m_trig must be a positive integer, got {m_trig!r}")
    raw_pi_lo, raw_pi_hi = compute_pi_machin_bounds(pairs=10)
    pi_scale = 10**18
    pi_lo = Fraction(frac_floor(raw_pi_lo * pi_scale), pi_scale)
    pi_hi = Fraction(frac_ceil(raw_pi_hi * pi_scale), pi_scale)
    sin_table: list[int] = []
    cos_table: list[int] = []
    for m in range(m_trig):
        r = Fraction(2 * m + 1 - m_trig, m_trig)
        s_lo, s_hi, c_lo, c_hi = exact_sin_cos_pi_multiple_bounds(r, pi_lo=pi_lo, pi_hi=pi_hi)
        sin_table.append(_round_q11_from_bounds(s_lo, s_hi))
        cos_table.append(_round_q11_from_bounds(c_lo, c_hi))
    return sin_table, cos_table


def argmax_smallest_index(logits: Sequence[int]) -> int:
    """Exact tie-breaking argmax: k wins iff forall j < k, y[j] < y[k] and forall j > k, y[j] <= y[k]."""
    if len(logits) == 0:
        raise ValueError("logits must be non-empty")
    best_k = 0
    best_v = logits[0]
    for k in range(1, len(logits)):
        v = logits[k]
        if v > best_v:
            best_v = v
            best_k = k
    return best_k


def normalize_controller(raw_ctrl: Any) -> tuple[bool, dict[str, Any] | None, list[str]]:
    """Normalize both flat Checker A and nested Plan §2.5 controller dicts to canonical internal form.

    Supports:
      - kind aliases: q411_mlp / mlp_q411, table / full_lut, small_table / coarse_lut,
        tree / decision_tree, hand / hand_energy
      - MLP weights as (weights, biases), payload.(weights, biases), or layers=[{W, b}, ...]
      - LUT actions as actions, payload.actions, or payload.lut
      - Optional ibp_mode, mirror_paired, tie_break, sha256 metadata
    """
    if not isinstance(raw_ctrl, dict):
        return False, None, ["controller must be a dict"]

    raw_kind = raw_ctrl.get("kind")
    if raw_kind is None and ("layers" in raw_ctrl or ("weights" in raw_ctrl and "biases" in raw_ctrl)):
        raw_kind = "q411_mlp"
    if not isinstance(raw_kind, str) or raw_kind not in CONTROLLER_KIND_ALIASES:
        return False, None, [f"unsupported controller kind: {raw_kind!r}"]

    kind = CONTROLLER_KIND_ALIASES[raw_kind]
    payload = raw_ctrl.get("payload") if isinstance(raw_ctrl.get("payload"), dict) else raw_ctrl

    norm: dict[str, Any] = {"kind": kind}
    if "ibp_mode" in raw_ctrl:
        norm["ibp_mode"] = raw_ctrl["ibp_mode"]
    if "mirror_paired" in raw_ctrl:
        norm["mirror_paired"] = raw_ctrl["mirror_paired"]
    if "tie_break" in raw_ctrl:
        norm["tie_break"] = raw_ctrl["tie_break"]
    if "q_shift" in raw_ctrl:
        norm["q_shift"] = raw_ctrl["q_shift"]

    if kind == "q411_mlp":
        if "weights" in payload and "biases" in payload:
            weights = payload["weights"]
            biases = payload["biases"]
            dims = payload.get("dims", raw_ctrl.get("dims"))
        elif "layers" in payload and isinstance(payload["layers"], list):
            layers = payload["layers"]
            weights = []
            biases = []
            for layer in layers:
                if not isinstance(layer, dict):
                    return False, None, ["q411_mlp layer must be a dict"]
                w_mat = layer.get("W", layer.get("weights", layer.get("weight")))
                b_vec = layer.get("b", layer.get("biases", layer.get("bias")))
                weights.append(w_mat)
                biases.append(b_vec)
            dims = payload.get("dims", raw_ctrl.get("dims"))
        else:
            return False, None, ["q411_mlp requires weights/biases or layers=[{W, b}, ...]"]

        if dims is None and isinstance(weights, list) and len(weights) > 0:
            inferred: list[int] = []
            for l_idx, w_mat in enumerate(weights):
                if not isinstance(w_mat, list) or len(w_mat) == 0 or not isinstance(w_mat[0], list):
                    return False, None, [f"cannot infer dims from malformed layer {l_idx}"]
                if l_idx == 0:
                    inferred.append(len(w_mat[0]))
                inferred.append(len(w_mat))
            dims = inferred

        norm["dims"] = dims
        norm["weights"] = weights
        norm["biases"] = biases
        return True, norm, []

    if kind in ("table", "small_table"):
        norm["n_theta"] = payload.get("n_theta", raw_ctrl.get("n_theta"))
        norm["n_omega"] = payload.get("n_omega", raw_ctrl.get("n_omega"))
        actions = payload.get("actions", payload.get("lut", raw_ctrl.get("actions")))
        norm["actions"] = actions
        if "direct_cell_index" in payload:
            norm["direct_cell_index"] = bool(payload["direct_cell_index"])
        elif "direct_cell_index" in raw_ctrl:
            norm["direct_cell_index"] = bool(raw_ctrl["direct_cell_index"])
        return True, norm, []

    if kind == "tree":
        norm["nodes"] = payload.get("nodes", raw_ctrl.get("nodes"))
        norm["root"] = payload.get("root", raw_ctrl.get("root", 0))
        return True, norm, []

    if kind == "hand":
        for key in (
            "c_catch",
            "w_catch_max",
            "kp_s",
            "kd_w",
            "catch_thresholds",
            "e_cos_coeff",
            "e_band",
            "pump_hi_action",
            "pump_lo_action",
            "coast_action",
            "brake_hi_action",
            "brake_lo_action",
        ):
            if key in payload:
                norm[key] = payload[key]
            elif key in raw_ctrl:
                norm[key] = raw_ctrl[key]
        return True, norm, []

    return False, None, [f"unhandled normalized controller kind: {kind!r}"]


def eval_q411_mlp_logits(ctrl: dict[str, Any], s_q: int, c_q: int, w_q: int) -> list[int]:
    """Exact integer forward pass of a Q4.11 MLP up to raw output logits y[0..8]."""
    ok, norm, errs = normalize_controller(ctrl)
    if not ok or norm is None or norm["kind"] != "q411_mlp":
        raise ValueError(f"Invalid q411_mlp controller: {errs}")
    weights = norm["weights"]
    biases = norm["biases"]
    z: list[int] = [s_q, c_q, w_q]
    n_layers = len(weights)
    for layer_idx in range(n_layers - 1):
        w_mat = weights[layer_idx]
        b_vec = biases[layer_idx]
        z_next: list[int] = []
        for row, b_val in zip(w_mat, b_vec):
            acc = b_val << Q_SHIFT
            for w_val, x_val in zip(row, z):
                acc += w_val * x_val
            shifted = acc >> Q_SHIFT
            z_next.append(shifted if shifted > 0 else 0)
        z = z_next

    w_out = weights[-1]
    b_out = biases[-1]
    logits: list[int] = []
    for row, b_val in zip(w_out, b_out):
        acc = b_val << Q_SHIFT
        for w_val, x_val in zip(row, z):
            acc += w_val * x_val
        logits.append(acc)
    return logits


def eval_q411_mlp(ctrl: dict[str, Any], s_q: int, c_q: int, w_q: int) -> int:
    """Exact integer Q4.11 MLP action index in 0..8 with smallest_index tie-breaking."""
    return argmax_smallest_index(eval_q411_mlp_logits(ctrl, s_q, c_q, w_q))


def eval_tree(ctrl: dict[str, Any], s_q: int, c_q: int, w_q: int) -> int:
    """Exact integer axis-aligned decision tree controller on (s_q, c_q, w_q)."""
    ok, norm, errs = normalize_controller(ctrl)
    if not ok or norm is None or norm["kind"] != "tree":
        raise ValueError(f"Invalid tree controller: {errs}")
    nodes = norm["nodes"]
    idx = int(norm.get("root", 0))
    feats = (s_q, c_q, w_q)
    visited = 0
    max_steps = len(nodes) + 1
    while visited < max_steps:
        node = nodes[idx]
        if "action" in node:
            return int(node["action"])
        feat = int(node["feature"])
        thresh = int(node["threshold"])
        idx = int(node["left"]) if feats[feat] <= thresh else int(node["right"])
        visited += 1
    raise ValueError("Decision tree contains a cycle")


def _quantize_hand_torque(score: int, thresholds: Sequence[int]) -> int:
    """Map integer score to action 0..8 using 8 non-decreasing integer thresholds."""
    for k, th in enumerate(thresholds):
        if score <= th:
            return k
    return N_ACTIONS - 1


def eval_hand(ctrl: dict[str, Any], s_q: int, c_q: int, w_q: int) -> int:
    """Exact integer hand-crafted energy-pumping + upright PD controller on (s_q, c_q, w_q)."""
    c_catch = ctrl["c_catch"]
    w_catch_max = ctrl["w_catch_max"]
    if c_q >= c_catch and -w_catch_max <= w_q <= w_catch_max:
        score = -ctrl["kp_s"] * s_q - ctrl["kd_w"] * w_q
        return _quantize_hand_torque(score, ctrl["catch_thresholds"])

    e_val = w_q * w_q + ctrl["e_cos_coeff"] * (c_q - Q_SCALE)
    e_band = ctrl["e_band"]
    coast = ctrl.get("coast_action", 4)
    if e_val < -e_band:
        if w_q > 0 or (w_q == 0 and s_q >= 0):
            return ctrl.get("pump_hi_action", 8)
        return ctrl.get("pump_lo_action", 0)
    if e_val > e_band:
        if w_q > 0:
            return ctrl.get("brake_lo_action", 0)
        if w_q < 0:
            return ctrl.get("brake_hi_action", 8)
        return coast
    return coast


def eval_controller_point(ctrl: dict[str, Any], s_q: int, c_q: int, w_q: int) -> int:
    """Evaluate any sensor-based controller at exact integer inputs (s_q, c_q, w_q)."""
    ok, norm, errs = normalize_controller(ctrl)
    if not ok or norm is None:
        raise ValueError(f"Invalid controller: {errs}")
    kind = norm["kind"]
    if kind == "q411_mlp":
        return eval_q411_mlp(norm, s_q, c_q, w_q)
    if kind == "tree":
        return eval_tree(norm, s_q, c_q, w_q)
    if kind == "hand":
        return eval_hand(norm, s_q, c_q, w_q)
    raise ValueError(f"Pointwise (s_q, c_q, w_q) evaluation unsupported for controller kind {kind!r}")


def controller_weight_count(ctrl: dict[str, Any]) -> int:
    """Return total integer parameter count of a controller."""
    ok, norm, errs = normalize_controller(ctrl)
    if not ok or norm is None:
        raise ValueError(f"Invalid controller: {errs}")
    kind = norm["kind"]
    if kind == "q411_mlp":
        total = 0
        for w_mat in norm["weights"]:
            for row in w_mat:
                total += len(row)
        for b_vec in norm["biases"]:
            total += len(b_vec)
        return total
    if kind in ("table", "small_table"):
        return int(norm["n_theta"]) * int(norm["n_omega"])
    if kind == "tree":
        return len(norm["nodes"])
    if kind == "hand":
        return len(norm.get("catch_thresholds", ())) + 6
    raise ValueError(f"Unknown controller kind: {kind!r}")


def validate_controller(ctrl: Any) -> tuple[bool, list[str]]:
    """Strictly validate controller schema and exact integer types."""
    ok, norm, errs = normalize_controller(ctrl)
    if not ok or norm is None:
        return False, errs

    errors: list[str] = []
    if "ibp_mode" in norm and norm["ibp_mode"] not in SUPPORTED_IBP_MODES:
        errors.append(f"unsupported ibp_mode: {norm['ibp_mode']!r}")
    if "tie_break" in norm and norm["tie_break"] != "smallest_index":
        errors.append(f"unsupported tie_break: {norm['tie_break']!r}")
    if "q_shift" in norm and norm["q_shift"] != Q_SHIFT:
        errors.append(f"unsupported q_shift: {norm['q_shift']!r} (expected {Q_SHIFT})")

    kind = norm["kind"]
    if kind == "q411_mlp":
        dims = norm.get("dims")
        weights = norm.get("weights")
        biases = norm.get("biases")
        if not isinstance(dims, list) or len(dims) < 2 or not all(is_exact_int(d) and d > 0 for d in dims):
            errors.append("q411_mlp dims must be a list of >=2 positive ints")
            return False, errors
        if dims[0] != 3 or dims[-1] != N_ACTIONS:
            errors.append(f"q411_mlp dims must start with 3 and end with {N_ACTIONS}, got {dims}")
        if not isinstance(weights, list) or not isinstance(biases, list):
            errors.append("q411_mlp weights and biases must be lists")
            return False, errors
        if len(weights) != len(dims) - 1 or len(biases) != len(dims) - 1:
            errors.append("q411_mlp layer count mismatch with dims")
            return False, errors
        for l_idx in range(len(dims) - 1):
            in_d, out_d = dims[l_idx], dims[l_idx + 1]
            w_mat = weights[l_idx]
            b_vec = biases[l_idx]
            if not isinstance(w_mat, list) or len(w_mat) != out_d:
                errors.append(f"layer {l_idx} weight rows != {out_d}")
                continue
            for r_idx, row in enumerate(w_mat):
                if not isinstance(row, list) or len(row) != in_d:
                    errors.append(f"layer {l_idx} row {r_idx} len != {in_d}")
                    break
                if not all(is_exact_int(v) for v in row):
                    errors.append(f"layer {l_idx} row {r_idx} contains non-int weight")
                    break
            if not isinstance(b_vec, list) or len(b_vec) != out_d or not all(is_exact_int(v) for v in b_vec):
                errors.append(f"layer {l_idx} bias must be {out_d} exact ints")
        return len(errors) == 0, errors

    if kind in ("table", "small_table"):
        nt = norm.get("n_theta")
        nw = norm.get("n_omega")
        actions = norm.get("actions")
        if not is_exact_int(nt) or nt <= 0 or not is_exact_int(nw) or nw <= 0:
            return False, ["table n_theta and n_omega must be positive ints"]
        if not isinstance(actions, list):
            return False, ["table actions must be a list"]
        if len(actions) == nt * nw and all(is_exact_int(a) and 0 <= a < N_ACTIONS for a in actions):
            return len(errors) == 0, errors
        if len(actions) == nt and all(
            isinstance(row, list)
            and len(row) == nw
            and all(is_exact_int(a) and 0 <= a < N_ACTIONS for a in row)
            for row in actions
        ):
            return len(errors) == 0, errors
        return False, ["table actions must be nt x nw or flat nt*nw ints in 0..8"]

    if kind == "tree":
        nodes = norm.get("nodes")
        root = norm.get("root", 0)
        if not isinstance(nodes, list) or len(nodes) == 0:
            return False, ["tree nodes must be a non-empty list"]
        if not is_exact_int(root) or not (0 <= root < len(nodes)):
            return False, ["tree root out of range"]
        for idx, node in enumerate(nodes):
            if not isinstance(node, dict):
                errors.append(f"tree node {idx} must be a dict")
                continue
            if "action" in node:
                if not is_exact_int(node["action"]) or not (0 <= node["action"] < N_ACTIONS):
                    errors.append(f"tree leaf {idx} action out of range")
            else:
                feat = node.get("feature")
                thresh = node.get("threshold")
                left = node.get("left")
                right = node.get("right")
                if feat not in (0, 1, 2) or not is_exact_int(feat):
                    errors.append(f"tree node {idx} invalid feature")
                if not is_exact_int(thresh):
                    errors.append(f"tree node {idx} threshold must be int")
                if not is_exact_int(left) or not (0 <= left < len(nodes)):
                    errors.append(f"tree node {idx} left child out of range")
                if not is_exact_int(right) or not (0 <= right < len(nodes)):
                    errors.append(f"tree node {idx} right child out of range")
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
                errors.append("tree contains a cycle reachable from root")
        return len(errors) == 0, errors

    if kind == "hand":
        req_ints = ("c_catch", "w_catch_max", "kp_s", "kd_w", "e_cos_coeff", "e_band")
        for key in req_ints:
            if not is_exact_int(norm.get(key)):
                errors.append(f"hand controller missing exact int {key}")
        th = norm.get("catch_thresholds")
        if not isinstance(th, list) or len(th) != N_ACTIONS - 1 or not all(is_exact_int(x) for x in th):
            errors.append("hand catch_thresholds must be 8 exact ints")
        elif any(th[i] > th[i + 1] for i in range(len(th) - 1)):
            errors.append("hand catch_thresholds must be non-decreasing")
        for act_key in ("pump_hi_action", "pump_lo_action", "coast_action", "brake_hi_action", "brake_lo_action"):
            if act_key in norm:
                val = norm[act_key]
                if not is_exact_int(val) or not (0 <= val < N_ACTIONS):
                    errors.append(f"hand {act_key} must be int in 0..8")
        return len(errors) == 0, errors

    return False, [f"unhandled controller kind: {kind!r}"]


def normalize_spec(raw_spec: Any) -> tuple[bool, dict[str, Any] | None, list[str]]:
    """Normalize both flat Checker A and nested Plan §2.5 `r9-swing-pendulum-v1` specs.

    Validates fixed plant constants when `plant` or `model` is supplied, extracts
    trig_table.{sin_q|sin, cos_q|cos} and controller/network, and preserves optional
    sha256 fields for fail-closed digest checking.
    """
    if not isinstance(raw_spec, dict):
        return False, None, ["spec must be a dict"]

    errors: list[str] = []
    if raw_spec.get("schema") != SCHEMA_VERSION:
        errors.append(f"schema must be {SCHEMA_VERSION!r}, got {raw_spec.get('schema')!r}")

    plant = raw_spec.get("plant")
    if plant is None:
        plant = raw_spec.get("model")
    if plant is not None and not isinstance(plant, dict):
        errors.append("plant/model must be a dict")
        plant = None

    grid = raw_spec.get("grid")
    if grid is not None and not isinstance(grid, dict):
        errors.append("grid must be a dict")
        grid = None

    # Validate fixed plant constants if plant dict is provided
    if plant is not None:
        fixed_checks = (
            ("h_num", H_NUM),
            ("h_den", H_DEN),
            ("substeps", N_SUBSTEPS),
            ("w_max_num", W_NUM),
            ("w_max_den", W_DEN),
            ("torques_den", TORQUE_DEN),
            ("pi_lo_num", 3_141_592),
            ("pi_hi_num", 3_141_593),
            ("pi_den", 1_000_000),
        )
        for key, expected in fixed_checks:
            if key in plant and plant[key] != expected:
                errors.append(f"plant.{key}={plant[key]!r} != pinned {expected!r}")
        if "torques_num" in plant and list(plant["torques_num"]) != list(TORQUE_NUMS):
            errors.append(f"plant.torques_num={plant['torques_num']!r} != {list(TORQUE_NUMS)!r}")
        if "q_flow_shift" in plant and plant["q_flow_shift"] != 30:
            errors.append(f"plant.q_flow_shift={plant['q_flow_shift']!r} != 30")

    if grid is not None:
        grid_fixed = (
            ("start_radius_num", START_NUM),
            ("start_radius_den", START_DEN),
            ("target_radius_num", GOAL_NUM),
            ("target_radius_den", GOAL_DEN),
            ("stay_radius_num", STAY_NUM),
            ("stay_radius_den", STAY_DEN),
        )
        for key, expected in grid_fixed:
            if key in grid and grid[key] != expected:
                errors.append(f"grid.{key}={grid[key]!r} != pinned {expected!r}")

    n_theta = grid.get("n_theta") if (grid is not None and "n_theta" in grid) else raw_spec.get("n_theta")
    n_omega = grid.get("n_omega") if (grid is not None and "n_omega" in grid) else raw_spec.get("n_omega")

    def _pick_plant(key: str, default: int) -> Any:
        if plant is not None and key in plant:
            return plant[key]
        return raw_spec.get(key, default)

    delta_num = _pick_plant("delta_num", DEFAULT_DELTA_NUM)
    delta_den = _pick_plant("delta_den", DEFAULT_DELTA_DEN)
    rho_theta_num = _pick_plant("rho_theta_num", RHO_THETA_NUM)
    rho_theta_den = _pick_plant("rho_theta_den", RHO_THETA_DEN)
    rho_omega_num = _pick_plant("rho_omega_num", RHO_OMEGA_NUM)
    rho_omega_den = _pick_plant("rho_omega_den", RHO_OMEGA_DEN)

    trig_obj = raw_spec.get("trig_table")
    trig_sha_claimed: str | None = None
    if isinstance(trig_obj, dict):
        m_trig = trig_obj.get("m_trig", raw_spec.get("m_trig", M_TRIG_DEFAULT))
        if "q_shift" in trig_obj and trig_obj["q_shift"] != Q_SHIFT:
            errors.append(f"trig_table.q_shift={trig_obj['q_shift']!r} != {Q_SHIFT}")
        sin_table = trig_obj.get("sin_q", trig_obj.get("sin"))
        cos_table = trig_obj.get("cos_q", trig_obj.get("cos"))
        if isinstance(trig_obj.get("sha256"), str) and trig_obj["sha256"]:
            trig_sha_claimed = trig_obj["sha256"]
    else:
        m_trig = raw_spec.get("m_trig", M_TRIG_DEFAULT)
        sin_table = raw_spec.get("sin_table")
        cos_table = raw_spec.get("cos_table")

    raw_ctrl = raw_spec.get("controller")
    if raw_ctrl is None:
        raw_ctrl = raw_spec.get("network")
    ctrl_sha_claimed: str | None = None
    ctrl_payload_for_hash: Any = None
    if isinstance(raw_ctrl, dict) and isinstance(raw_ctrl.get("sha256"), str) and raw_ctrl["sha256"]:
        ctrl_sha_claimed = raw_ctrl["sha256"]
        ctrl_payload_for_hash = raw_ctrl.get("payload", raw_ctrl)

    c_ok, norm_ctrl, c_errs = normalize_controller(raw_ctrl)
    if not c_ok:
        errors.extend(c_errs)

    if errors:
        return False, None, errors

    assert norm_ctrl is not None
    out: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "n_theta": n_theta,
        "n_omega": n_omega,
        "delta_num": delta_num,
        "delta_den": delta_den,
        "m_trig": m_trig,
        "rho_theta_num": rho_theta_num,
        "rho_theta_den": rho_theta_den,
        "rho_omega_num": rho_omega_num,
        "rho_omega_den": rho_omega_den,
        "require_s1_weight_cap": bool(raw_spec.get("require_s1_weight_cap", False)),
        "sin_table": sin_table,
        "cos_table": cos_table,
        "controller": norm_ctrl,
    }
    if trig_sha_claimed is not None:
        out["_claimed_trig_sha256"] = trig_sha_claimed
    if ctrl_sha_claimed is not None:
        out["_claimed_controller_sha256"] = ctrl_sha_claimed
        out["_raw_controller_for_hash"] = ctrl_payload_for_hash
    return True, out, []


def make_spec(
    *,
    n_theta: int,
    n_omega: int,
    controller: dict[str, Any],
    sin_table: list[int] | None = None,
    cos_table: list[int] | None = None,
    m_trig: int = M_TRIG_DEFAULT,
    delta_num: int = DEFAULT_DELTA_NUM,
    delta_den: int = DEFAULT_DELTA_DEN,
    rho_theta_num: int = RHO_THETA_NUM,
    rho_theta_den: int = RHO_THETA_DEN,
    rho_omega_num: int = RHO_OMEGA_NUM,
    rho_omega_den: int = RHO_OMEGA_DEN,
    require_s1_weight_cap: bool = False,
) -> dict[str, Any]:
    """Construct a canonical r9-swing-pendulum-v1 specification dictionary."""
    if sin_table is None or cos_table is None:
        built_s, built_c = build_trig_table(m_trig)
        if sin_table is None:
            sin_table = built_s
        if cos_table is None:
            cos_table = built_c
    return {
        "schema": SCHEMA_VERSION,
        "n_theta": n_theta,
        "n_omega": n_omega,
        "delta_num": delta_num,
        "delta_den": delta_den,
        "m_trig": m_trig,
        "rho_theta_num": rho_theta_num,
        "rho_theta_den": rho_theta_den,
        "rho_omega_num": rho_omega_num,
        "rho_omega_den": rho_omega_den,
        "require_s1_weight_cap": bool(require_s1_weight_cap),
        "sin_table": list(sin_table),
        "cos_table": list(cos_table),
        "controller": controller,
    }


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 canonical JSON serialization (sorted keys, compact separators)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def canonical_digest(obj: Any) -> str:
    """SHA-256 hex digest of canonical JSON encoding."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def trig_table_sha256(sin_table: Sequence[int], cos_table: Sequence[int]) -> str:
    """Canonical SHA-256 digest of Q4.11 (sin_q, cos_q) trig table."""
    return canonical_digest({"sin_q": list(sin_table), "cos_q": list(cos_table)})


def controller_sha256(ctrl: dict[str, Any]) -> str:
    """Canonical SHA-256 digest of a controller payload."""
    return canonical_digest(ctrl)


def pack_cell_mask_bytes(
    n_theta: int,
    n_omega: int,
    good_set: set[int] | frozenset[int],
    stay_set: set[int] | frozenset[int],
    ranks: Sequence[int] | Mapping[int, int],
) -> bytes:
    """Pack per-cell (good, stay_inv, rank) in Plan §2.5 row-major `<BBH` little-endian layout.

    Each cell record is 4 bytes:
      - good ∈ {0, 1} (uint8)
      - stay_inv ∈ {0, 1} (uint8)
      - rank ∈ [0, 65534] if good else 65535 (uint16)
    """
    n_cells = n_theta * n_omega
    buf = bytearray(n_cells * 4)
    is_seq = isinstance(ranks, Sequence)
    pack_into = struct.pack_into
    for cid in range(n_cells):
        g = 1 if cid in good_set else 0
        s = 1 if cid in stay_set else 0
        if g:
            r_raw = ranks[cid] if is_seq else ranks.get(cid, -1)
            r = r_raw if (0 <= r_raw <= 65534) else 65535
        else:
            r = 65535
        pack_into("<BBH", buf, cid * 4, g, s, r)
    return bytes(buf)


def compute_cell_mask_sha256(
    n_theta: int,
    n_omega: int,
    good_set: set[int] | frozenset[int],
    stay_set: set[int] | frozenset[int],
    ranks: Sequence[int] | Mapping[int, int],
) -> str:
    """Canonical Plan §2.5 SHA-256 digest over packed `<BBH` cell records."""
    return hashlib.sha256(pack_cell_mask_bytes(n_theta, n_omega, good_set, stay_set, ranks)).hexdigest()


def pack_allowed_mask_bytes(
    n_theta: int,
    n_omega: int,
    allowed_masks: Sequence[int] | Mapping[int, int],
) -> bytes:
    """Pack per-cell 9-bit allowed bitmasks in Plan §2.5 row-major `<H` little-endian layout."""
    n_cells = n_theta * n_omega
    buf = bytearray(n_cells * 2)
    is_seq = isinstance(allowed_masks, Sequence)
    pack_into = struct.pack_into
    for cid in range(n_cells):
        m = allowed_masks[cid] if is_seq else allowed_masks.get(cid, 0)
        pack_into("<H", buf, cid * 2, m & 0x1FF)
    return bytes(buf)


def compute_allowed_mask_sha256(
    n_theta: int,
    n_omega: int,
    allowed_masks: Sequence[int] | Mapping[int, int],
) -> str:
    """Canonical Plan §2.5 SHA-256 digest over packed `<H` per-cell allowed bitmasks."""
    return hashlib.sha256(pack_allowed_mask_bytes(n_theta, n_omega, allowed_masks)).hexdigest()


def export_plan_bundle(
    spec_dict: dict[str, Any],
    cert_dict: dict[str, Any] | None = None,
    *,
    plan_commit: str = "b3af7468f",
) -> dict[str, Any]:
    """Export a Plan §2.5 canonical nested `r9-swing-pendulum-v1` JSON bundle."""
    ok, norm, errs = normalize_spec(spec_dict)
    if not ok or norm is None:
        raise ValueError(f"Cannot export invalid spec: {errs}")
    ctrl = norm["controller"]
    kind = ctrl["kind"]
    w_cnt = controller_weight_count(ctrl)
    if kind == "q411_mlp":
        ctrl_bytes = w_cnt * 2
        payload: dict[str, Any] = {
            "dims": ctrl["dims"],
            "weights": ctrl["weights"],
            "biases": ctrl["biases"],
        }
    elif kind in ("table", "small_table"):
        ctrl_bytes = w_cnt
        payload = {
            "n_theta": ctrl["n_theta"],
            "n_omega": ctrl["n_omega"],
            "actions": ctrl["actions"],
            "direct_cell_index": bool(ctrl.get("direct_cell_index", False)),
        }
    elif kind == "tree":
        ctrl_bytes = len(ctrl["nodes"]) * 8
        payload = {"root": ctrl.get("root", 0), "nodes": ctrl["nodes"]}
    else:
        ctrl_bytes = w_cnt * 4
        payload = {k: v for k, v in ctrl.items() if k not in ("kind", "ibp_mode", "mirror_paired", "tie_break", "q_shift")}

    m_trig = int(norm["m_trig"])
    trig_bytes = m_trig * 4  # 2 int16 arrays of length m_trig
    bundle: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "plan_commit": plan_commit,
        "plant": {
            "h_num": H_NUM,
            "h_den": H_DEN,
            "substeps": N_SUBSTEPS,
            "w_max_num": W_NUM,
            "w_max_den": W_DEN,
            "delta_num": norm["delta_num"],
            "delta_den": norm["delta_den"],
            "torques_num": list(TORQUE_NUMS),
            "torques_den": TORQUE_DEN,
            "rho_theta_num": norm["rho_theta_num"],
            "rho_theta_den": norm["rho_theta_den"],
            "rho_omega_num": norm["rho_omega_num"],
            "rho_omega_den": norm["rho_omega_den"],
            "pi_lo_num": 3_141_592,
            "pi_hi_num": 3_141_593,
            "pi_den": 1_000_000,
            "q_flow_shift": 30,
        },
        "grid": {
            "n_theta": norm["n_theta"],
            "n_omega": norm["n_omega"],
            "start_radius_num": START_NUM,
            "start_radius_den": START_DEN,
            "target_radius_num": GOAL_NUM,
            "target_radius_den": GOAL_DEN,
            "stay_radius_num": STAY_NUM,
            "stay_radius_den": STAY_DEN,
        },
        "trig_table": {
            "m_trig": m_trig,
            "q_shift": Q_SHIFT,
            "sin_q": list(norm["sin_table"]),
            "cos_q": list(norm["cos_table"]),
            "sha256": trig_table_sha256(norm["sin_table"], norm["cos_table"]),
        },
        "controller": {
            "kind": CANONICAL_PLAN_KIND[kind],
            "ibp_mode": ctrl.get("ibp_mode", (cert_dict or {}).get("ibp_mode", "box_ibp")),
            "q_shift": Q_SHIFT,
            "tie_break": "smallest_index",
            "mirror_paired": bool(ctrl.get("mirror_paired", False)),
            "weight_count": w_cnt,
            "controller_bytes": ctrl_bytes,
            "total_bytes_incl_trig": ctrl_bytes + trig_bytes,
            "payload": payload,
            "sha256": controller_sha256(payload),
        },
    }
    if cert_dict is not None and "verdict_report" in cert_dict:
        bundle["verdict_report"] = cert_dict["verdict_report"]
    return bundle


def save_canonical_json(path: str | Path, obj: Any) -> str:
    """Write canonical JSON to disk and return its SHA-256 hex digest."""
    raw = canonical_json_bytes(obj)
    Path(path).write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def load_canonical_json(path: str | Path) -> Any:
    """Load JSON from disk, rejecting NaN/Infinity constants."""
    def _reject_constant(token: str) -> Any:
        raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")

    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_constant)
