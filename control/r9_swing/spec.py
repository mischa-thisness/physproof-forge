"""Canonical specification, exact rational trig table builder, and Q4.11 evaluator for Round 9 SWING.

Pure Python >=3.10 standard library (zero third-party dependencies, zero floating-point trust).
Schema: `r9-swing-pendulum-v1`.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

SCHEMA_VERSION = "r9-swing-pendulum-v1"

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

# Exact tolerance for trig table verification: 1/4096 (half-LSB) + 10^-5 (> pi uncertainty)
TRIG_TOL = Fraction(1, 4096) + Fraction(1, 100000)

# S1 Q4.11 MLP parameter budget ([3, 64, 64, 9] = 5001)
S1_MAX_WEIGHTS = 5001

SUPPORTED_CONTROLLER_KINDS: frozenset[str] = frozenset(
    {"q411_mlp", "table", "small_table", "tree", "hand"}
)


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
    """Exact alternating-series enclosure of arctan(1 / inv_x) for integer inv_x >= 2.

    Uses 2 * pairs terms for the lower bound (ending on minus) and 2 * pairs + 1 terms
    for the upper bound (ending on plus). Strictly proved by Leibniz alternating series.
    """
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
    """Compute provable high-precision rational bounds on pi via Machin's identity.

    pi = 16 * arctan(1/5) - 4 * arctan(1/239). Zero floating-point arithmetic.
    With pairs = 12, width is < 10^-33.
    """
    a5_lo, a5_hi = _arctan_unit_recip_bounds(5, pairs)
    a239_lo, a239_hi = _arctan_unit_recip_bounds(239, pairs)
    return 16 * a5_lo - 4 * a239_hi, 16 * a5_hi - 4 * a239_lo


def _sin_nonneg_rational_bounds(x: Fraction) -> tuple[Fraction, Fraction]:
    """Exact alternating-series enclosure of sin(x) for exact rational 0 <= x <= 1.

    Lower bound truncates at -x^11 / 11!; upper bound truncates at +x^13 / 13!.
    For 0 <= x <= 1, terms x^(2k+1)/(2k+1)! are non-negative and decreasing.
    """
    if x < 0 or x > 1:
        raise ValueError(f"Expected 0 <= x <= 1, got {x}")
    if x == 0:
        return Fraction(0), Fraction(0)
    x2 = x * x
    term = x
    s = term  # + x
    # k = 1..5 -> degrees 3, 5, 7, 9, 11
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
    """Exact alternating-series enclosure of cos(x) for exact rational 0 <= x <= 1.

    Upper bound truncates at +x^12 / 12!; lower bound truncates at -x^14 / 14!.
    """
    if x < 0 or x > 1:
        raise ValueError(f"Expected 0 <= x <= 1, got {x}")
    if x == 0:
        return Fraction(1), Fraction(1)
    x2 = x * x
    term = Fraction(1)
    c = term  # + 1
    # degrees 2, 4, 6, 8, 10, 12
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
    """Exact outward-rounded enclosure of (sin(r * pi), cos(r * pi)) for any rational r.

    Reduces r exactly modulo 1/2 into [-1/4, 1/4] before multiplying by [pi_lo, pi_hi],
    so quadrant shifts introduce zero pi-uncertainty.
    Returns (sin_lo, sin_hi, cos_lo, cos_hi).
    """
    # Find integer q such that r_red = r - q / 2 lies in [-1/4, 1/4].
    # Equivalently q = floor(2*r + 1/2).
    q = frac_floor(2 * r + Fraction(1, 2))
    r_red = r - Fraction(q, 2)
    # r_red in [-1/4, 1/4]
    if r_red >= 0:
        y_lo = r_red * pi_lo
        y_hi = r_red * pi_hi
    else:
        y_lo = r_red * pi_hi
        y_hi = r_red * pi_lo

    # sin is strictly increasing on [-1, 1]; cos is even and strictly decreasing on [0, 1].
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
    # Nearest integer (half-to-even via Python round on Fraction, which is exact!)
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
    # Outward-round pi bounds to denominator 10^18 so rational arithmetic stays fast and exact.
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


def eval_q411_mlp_logits(ctrl: dict[str, Any], s_q: int, c_q: int, w_q: int) -> list[int]:
    """Exact integer forward pass of a Q4.11 MLP up to raw output logits y[0..8].

    Hidden layers l = 0..L-2: z_next[j] = max(0, (sum_i W[l][j][i]*z[i] + (b[l][j] << 11)) >> 11)
    Output layer l = L-1:     y[k]      = sum_i W[L-1][k][i]*z[i] + (b[L-1][k] << 11)
    """
    weights = ctrl["weights"]
    biases = ctrl["biases"]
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
    nodes = ctrl["nodes"]
    idx = int(ctrl.get("root", 0))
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
    """Map integer score to action 0..8 using 8 strictly increasing integer thresholds."""
    for k, th in enumerate(thresholds):
        if score <= th:
            return k
    return N_ACTIONS - 1


def eval_hand(ctrl: dict[str, Any], s_q: int, c_q: int, w_q: int) -> int:
    """Exact integer hand-crafted energy-pumping + upright PD controller on (s_q, c_q, w_q).

    Parameters (all exact integers):
      - c_catch: cos threshold for upright PD catch (e.g., 1900 ~ cos(0.38))
      - w_catch_max: |w_q| cap for upright PD catch (e.g., 1024)
      - kp_s, kd_w: upright PD gains on (-kp_s * s_q - kd_w * w_q)
      - catch_thresholds: 8 sorted integer thresholds mapping PD score to 0..8
      - e_cos_coeff: integer weight in energy proxy E = w_q^2 + e_cos_coeff * (c_q - 2048)
      - e_band: integer deadband around E = 0
      - pump_hi_action: action when pumping positively (default 8)
      - pump_lo_action: action when pumping negatively (default 0)
      - coast_action: neutral action inside deadband (default 4)
      - brake_hi_action / brake_lo_action: braking actions when E > e_band (default 8 / 0)
    """
    c_catch = ctrl["c_catch"]
    w_catch_max = ctrl["w_catch_max"]
    if c_q >= c_catch and -w_catch_max <= w_q <= w_catch_max:
        score = -ctrl["kp_s"] * s_q - ctrl["kd_w"] * w_q
        return _quantize_hand_torque(score, ctrl["catch_thresholds"])

    e_val = w_q * w_q + ctrl["e_cos_coeff"] * (c_q - Q_SCALE)
    e_band = ctrl["e_band"]
    coast = ctrl.get("coast_action", 4)
    if e_val < -e_band:
        # Need energy: push in direction of velocity (or break symmetry near hanging still)
        if w_q > 0 or (w_q == 0 and s_q >= 0):
            return ctrl.get("pump_hi_action", 8)
        return ctrl.get("pump_lo_action", 0)
    if e_val > e_band:
        # Too much energy: brake against velocity
        if w_q > 0:
            return ctrl.get("brake_lo_action", 0)
        if w_q < 0:
            return ctrl.get("brake_hi_action", 8)
        return coast
    return coast


def eval_controller_point(ctrl: dict[str, Any], s_q: int, c_q: int, w_q: int) -> int:
    """Evaluate any sensor-based controller at exact integer inputs (s_q, c_q, w_q)."""
    kind = ctrl.get("kind")
    if kind == "q411_mlp":
        return eval_q411_mlp(ctrl, s_q, c_q, w_q)
    if kind == "tree":
        return eval_tree(ctrl, s_q, c_q, w_q)
    if kind == "hand":
        return eval_hand(ctrl, s_q, c_q, w_q)
    raise ValueError(f"Pointwise (s_q, c_q, w_q) evaluation unsupported for controller kind {kind!r}")


def controller_weight_count(ctrl: dict[str, Any]) -> int:
    """Return total integer parameter count of a controller."""
    kind = ctrl.get("kind")
    if kind == "q411_mlp":
        total = 0
        for w_mat in ctrl["weights"]:
            for row in w_mat:
                total += len(row)
        for b_vec in ctrl["biases"]:
            total += len(b_vec)
        return total
    if kind in ("table", "small_table"):
        return int(ctrl["n_theta"]) * int(ctrl["n_omega"])
    if kind == "tree":
        return len(ctrl["nodes"])
    if kind == "hand":
        return len(ctrl.get("catch_thresholds", ())) + 6
    raise ValueError(f"Unknown controller kind: {kind!r}")


def validate_controller(ctrl: Any) -> tuple[bool, list[str]]:
    """Strictly validate controller schema and exact integer types."""
    errors: list[str] = []
    if not isinstance(ctrl, dict):
        return False, ["controller must be a dict"]
    kind = ctrl.get("kind")
    if kind not in SUPPORTED_CONTROLLER_KINDS:
        return False, [f"unsupported controller kind: {kind!r}"]

    if kind == "q411_mlp":
        dims = ctrl.get("dims")
        weights = ctrl.get("weights")
        biases = ctrl.get("biases")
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
        nt = ctrl.get("n_theta")
        nw = ctrl.get("n_omega")
        actions = ctrl.get("actions")
        if not is_exact_int(nt) or nt <= 0 or not is_exact_int(nw) or nw <= 0:
            return False, ["table n_theta and n_omega must be positive ints"]
        if not isinstance(actions, list):
            return False, ["table actions must be a list"]
        if len(actions) == nt * nw and all(is_exact_int(a) and 0 <= a < N_ACTIONS for a in actions):
            return True, []
        if len(actions) == nt and all(
            isinstance(row, list)
            and len(row) == nw
            and all(is_exact_int(a) and 0 <= a < N_ACTIONS for a in row)
            for row in actions
        ):
            return True, []
        return False, ["table actions must be nt x nw or flat nt*nw ints in 0..8"]

    if kind == "tree":
        nodes = ctrl.get("nodes")
        root = ctrl.get("root", 0)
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
        # Acyclicity check via DFS
        if not errors:
            state = [0] * len(nodes)  # 0=unvisited, 1=visiting, 2=done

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
            if not is_exact_int(ctrl.get(key)):
                errors.append(f"hand controller missing exact int {key}")
        th = ctrl.get("catch_thresholds")
        if not isinstance(th, list) or len(th) != N_ACTIONS - 1 or not all(is_exact_int(x) for x in th):
            errors.append("hand catch_thresholds must be 8 exact ints")
        elif any(th[i] > th[i + 1] for i in range(len(th) - 1)):
            errors.append("hand catch_thresholds must be non-decreasing")
        for act_key in ("pump_hi_action", "pump_lo_action", "coast_action", "brake_hi_action", "brake_lo_action"):
            if act_key in ctrl:
                val = ctrl[act_key]
                if not is_exact_int(val) or not (0 <= val < N_ACTIONS):
                    errors.append(f"hand {act_key} must be int in 0..8")
        return len(errors) == 0, errors

    return False, [f"unhandled controller kind: {kind!r}"]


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
