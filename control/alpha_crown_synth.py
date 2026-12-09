"""Wave 1A Off-Kernel Asymmetric Alpha-CROWN Dual-Witness Synthesizer (`CNL-20261208-15A8`).

Bit-for-bit Python integer mirror of:
  - `PhysProof.Targets.NeuralControl.KernelReplay.Dyadic`
  - `PhysProof.Targets.NeuralControl.KernelReplay.AlphaCrown` (`PP-0156`)

Pure Python >=3.10 standard library core (root `pyproject.toml` stays `dependencies = []`),
with optional lazy `torch` GPU/CPU autograd acceleration when `[gpu]` is installed.
Every synthesized continuous slope vector is snapped to the exact `Q_SCALE = 2^20` integer
grid, polished directly against the bit-exact Lean-mirror integer kernel, verified via
`check_alpha_relu_witness`, paired with automatic 1-LSB and out-of-range tamper negative
controls, and emitted as a pure-`Init` Lean 4.36 `AlphaCrown` witness snippet (`by decide`).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from control.q411_crown import DyadicLayer, DyadicMLP, QBox1, QBox2

Q_SCALE: int = 1048576  # 2^20 (matches Dyadic.lean `qScale`)
Q_WEIGHT_STEP: int = 512  # 2^9 => Q4.11 quantum = 1 / 2048


# ---------------------------------------------------------------------------
# Bit-for-bit mirror of Dyadic.lean
# ---------------------------------------------------------------------------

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


@dataclass(frozen=True)
class Aff2:
    """Exact mirror of `Dyadic.lean::Aff2`."""
    c0: int
    cx: int
    cv: int
    err: int

    def to_tuple(self) -> Tuple[int, int, int, int]:
        return (self.c0, self.cx, self.cv, self.err)

    @classmethod
    def from_tuple(cls, t: Tuple[int, int, int, int]) -> "Aff2":
        return cls(t[0], t[1], t[2], t[3])


def aff_const(c: int) -> Aff2:
    return Aff2(c, 0, 0, 0)


def aff_x(b: QBox2) -> Aff2:
    return Aff2(b.x.center(), Q_SCALE, 0, 0)


def aff_v(b: QBox2) -> Aff2:
    return Aff2(b.v.center(), 0, Q_SCALE, 0)


def aff_add(a: Aff2, b: Aff2) -> Aff2:
    return Aff2(a.c0 + b.c0, a.cx + b.cx, a.cv + b.cv, a.err + b.err)


def aff_sub(a: Aff2, b: Aff2) -> Aff2:
    return Aff2(a.c0 - b.c0, a.cx - b.cx, a.cv - b.cv, a.err + b.err)


def aff_neg(a: Aff2) -> Aff2:
    return Aff2(-a.c0, -a.cx, -a.cv, a.err)


def aff_add_const(a: Aff2, k: int) -> Aff2:
    return Aff2(a.c0 + k, a.cx, a.cv, a.err)


def aff_lin_radius(rx: int, rv: int, a: Aff2) -> int:
    return ediv_ceil(iabs(a.cx) * rx + iabs(a.cv) * rv, Q_SCALE)


def aff_lower(rx: int, rv: int, a: Aff2) -> int:
    return a.c0 - aff_lin_radius(rx, rv, a) - a.err


def aff_upper(rx: int, rv: int, a: Aff2) -> int:
    return a.c0 + aff_lin_radius(rx, rv, a) + a.err


def aff_rounding_slack(rx: int, rv: int) -> int:
    return 1 + ediv_ceil(rx, Q_SCALE) + ediv_ceil(rv, Q_SCALE)


def aff_scale(rx: int, rv: int, k: int, a: Aff2) -> Aff2:
    c0_p = ediv_floor(k * a.c0, Q_SCALE)
    cx_p = ediv_floor(k * a.cx, Q_SCALE)
    cv_p = ediv_floor(k * a.cv, Q_SCALE)
    err_p = ediv_ceil(iabs(k) * a.err, Q_SCALE) + aff_rounding_slack(rx, rv)
    return Aff2(c0_p, cx_p, cv_p, err_p)


def aff_scale_int(k: int, a: Aff2) -> Aff2:
    return Aff2(k * a.c0, k * a.cx, k * a.cv, iabs(k) * a.err)


def aff_relu(rx: int, rv: int, a: Aff2) -> Aff2:
    """Exact mirror of `Dyadic.lean::affReLU` (symmetric chord)."""
    lo = aff_lower(rx, rv, a)
    hi = aff_upper(rx, rv, a)
    if 0 <= lo:
        return a
    if hi <= 0:
        return aff_const(0)
    denom = hi - lo
    lam = ediv_floor(hi * Q_SCALE, denom)
    mu = ediv_floor(-(lam * lo), 2 * Q_SCALE)
    r_lo = iabs(lam * lo + Q_SCALE * mu)
    r_zero = iabs(Q_SCALE * mu)
    r_hi = iabs(Q_SCALE * hi - (lam * hi + Q_SCALE * mu))
    e_tri = ediv_ceil(max(r_lo, max(r_zero, r_hi)), Q_SCALE)
    s = aff_scale(rx, rv, lam, a)
    return Aff2(s.c0 + mu, s.cx, s.cv, s.err + e_tri)


# ---------------------------------------------------------------------------
# Bit-for-bit mirror of AlphaCrown.lean (PP-0156)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Aff2Bounds:
    """Exact mirror of `AlphaCrown.lean::Aff2Bounds`."""
    lo: Aff2
    hi: Aff2

    @classmethod
    def of_aff2(cls, a: Aff2) -> "Aff2Bounds":
        return cls(a, a)

    @classmethod
    def const(cls, c: int) -> "Aff2Bounds":
        z = aff_const(c)
        return cls(z, z)

    def lower(self, rx: int, rv: int) -> int:
        return aff_lower(rx, rv, self.lo)

    def upper(self, rx: int, rv: int) -> int:
        return aff_upper(rx, rv, self.hi)


def is_valid_alpha_slope(alpha: int) -> bool:
    """Exact mirror of `AlphaCrown.lean::isValidAlphaSlope`."""
    return 0 <= alpha <= Q_SCALE


def aff_relu_upper_secant(rx: int, rv: int, a: Aff2, lo: int, hi: int) -> Aff2:
    """Exact mirror of `AlphaCrown.lean::affReLUUpperSecant`."""
    denom = hi - lo
    lam = ediv_floor(hi * Q_SCALE, denom)
    scaled = aff_scale(rx, rv, lam, a)
    sec_intercept = ediv_ceil(-lo * hi, denom)
    lam_slack = ediv_ceil(hi, Q_SCALE)
    return Aff2(scaled.c0 + sec_intercept, scaled.cx, scaled.cv, scaled.err + lam_slack)


def aff_relu_with_alpha(rx: int, rv: int, b: Aff2Bounds, alpha: int) -> Optional[Aff2Bounds]:
    """Exact mirror of `AlphaCrown.lean::affReLUWithAlpha`."""
    if not is_valid_alpha_slope(alpha):
        return None
    l_val = b.lower(rx, rv)
    u_val = b.upper(rx, rv)
    if 0 <= l_val:
        return b
    if u_val <= 0:
        return Aff2Bounds.const(0)
    lo_aff = aff_scale(rx, rv, alpha, b.lo)
    hi_aff = aff_relu_upper_secant(rx, rv, b.hi, l_val, u_val)
    return Aff2Bounds(lo_aff, hi_aff)


def aff_bounds_add(a: Aff2Bounds, b: Aff2Bounds) -> Aff2Bounds:
    """Exact mirror of `AlphaCrown.lean::affBoundsAdd`."""
    return Aff2Bounds(aff_add(a.lo, b.lo), aff_add(a.hi, b.hi))


def aff_bounds_add_const(a: Aff2Bounds, k: int) -> Aff2Bounds:
    """Exact mirror of `AlphaCrown.lean::affBoundsAddConst`."""
    return Aff2Bounds(aff_add_const(a.lo, k), aff_add_const(a.hi, k))


def aff_bounds_scale(rx: int, rv: int, k: int, b: Aff2Bounds) -> Aff2Bounds:
    """Exact mirror of `AlphaCrown.lean::affBoundsScale`."""
    if 0 <= k:
        return Aff2Bounds(aff_scale(rx, rv, k, b.lo), aff_scale(rx, rv, k, b.hi))
    return Aff2Bounds(aff_scale(rx, rv, k, b.hi), aff_scale(rx, rv, k, b.lo))


def check_alpha_relu_witness(
    rx: int, rv: int, b: Aff2Bounds, alpha: int, min_lo: int, max_hi: int
) -> bool:
    """Exact mirror of `AlphaCrown.lean::checkAlphaReLUWitness`."""
    out = aff_relu_with_alpha(rx, rv, b, alpha)
    if out is None:
        return False
    return min_lo <= out.lower(rx, rv) and out.upper(rx, rv) <= max_hi


# Lean camelCase aliases for direct side-by-side readability
qScale = Q_SCALE
edivFloor = ediv_floor
edivCeil = ediv_ceil
affScale = aff_scale
affLower = aff_lower
affUpper = aff_upper
affReLU = aff_relu
isValidAlphaSlope = is_valid_alpha_slope
affReLUUpperSecant = aff_relu_upper_secant
affReLUWithAlpha = aff_relu_with_alpha
affBoundsAdd = aff_bounds_add
affBoundsAddConst = aff_bounds_add_const
affBoundsScale = aff_bounds_scale
checkAlphaReLUWitness = check_alpha_relu_witness


# Exact fixtures from `AlphaCrown.lean`
SAMPLE_CROSSING_UNIT = Aff2Bounds.of_aff2(Aff2(0, Q_SCALE, 0, 0))
SAMPLE_WIDE_CROSSING = Aff2Bounds.of_aff2(Aff2(4718592, 5767168, 0, 0))


def verify_lean_kernel_parity() -> Dict[str, object]:
    """Verify exact bit-for-bit parity with every theorem in `AlphaCrown.lean`."""
    neg_rejected = aff_relu_with_alpha(Q_SCALE, 0, SAMPLE_CROSSING_UNIT, -1) is None
    gt1_rejected = aff_relu_with_alpha(Q_SCALE, 0, SAMPLE_CROSSING_UNIT, Q_SCALE + 1) is None
    witness_neg_rejected = not check_alpha_relu_witness(
        Q_SCALE, 0, SAMPLE_CROSSING_UNIT, -1, -10 * Q_SCALE, 10 * Q_SCALE
    )
    witness_gt1_rejected = not check_alpha_relu_witness(
        Q_SCALE, 0, SAMPLE_CROSSING_UNIT, Q_SCALE + 1, -10 * Q_SCALE, 10 * Q_SCALE
    )

    unit_out = aff_relu_with_alpha(Q_SCALE, 0, SAMPLE_CROSSING_UNIT, 0)
    assert unit_out is not None
    sym_unit_lo = aff_lower(Q_SCALE, 0, aff_relu(Q_SCALE, 0, SAMPLE_CROSSING_UNIT.lo))
    alpha_unit_lo = unit_out.lower(Q_SCALE, 0)
    alpha_unit_hi = unit_out.upper(Q_SCALE, 0)
    beats_sym = sym_unit_lo < alpha_unit_lo
    unit_witness_ok = check_alpha_relu_witness(
        Q_SCALE, 0, SAMPLE_CROSSING_UNIT, 0, alpha_unit_lo, alpha_unit_hi
    )
    unit_tamper_lo_rejected = not check_alpha_relu_witness(
        Q_SCALE, 0, SAMPLE_CROSSING_UNIT, 0, alpha_unit_lo + 1, alpha_unit_hi
    )
    unit_tamper_hi_rejected = not check_alpha_relu_witness(
        Q_SCALE, 0, SAMPLE_CROSSING_UNIT, 0, alpha_unit_lo, alpha_unit_hi - 1
    )

    wide_out = aff_relu_with_alpha(Q_SCALE, 0, SAMPLE_WIDE_CROSSING, 0)
    assert wide_out is not None
    wide_lo = wide_out.lower(Q_SCALE, 0)
    wide_hi = wide_out.upper(Q_SCALE, 0)
    wide_upper_sound = 10 * Q_SCALE <= wide_hi
    wide_witness_ok = check_alpha_relu_witness(
        Q_SCALE, 0, SAMPLE_WIDE_CROSSING, 0, wide_lo, wide_hi
    )
    wide_tamper_hi_rejected = not check_alpha_relu_witness(
        Q_SCALE, 0, SAMPLE_WIDE_CROSSING, 0, wide_lo, wide_hi - 1
    )

    all_ok = all(
        [
            neg_rejected,
            gt1_rejected,
            witness_neg_rejected,
            witness_gt1_rejected,
            beats_sym,
            unit_witness_ok,
            unit_tamper_lo_rejected,
            unit_tamper_hi_rejected,
            wide_upper_sound,
            wide_witness_ok,
            wide_tamper_hi_rejected,
        ]
    )
    return {
        "ok": all_ok,
        "alpha_outside_unit_rejected_neg": neg_rejected and witness_neg_rejected,
        "alpha_outside_unit_rejected_gt1": gt1_rejected and witness_gt1_rejected,
        "sample_crossing_unit": {
            "sym_chord_lower": sym_unit_lo,
            "alpha0_lower": alpha_unit_lo,
            "alpha0_upper": alpha_unit_hi,
            "lower_gain_q20": alpha_unit_lo - sym_unit_lo,
            "beats_symmetric_chord": beats_sym,
            "witness_ok": unit_witness_ok,
            "tamper_min_lo_plus_1_rejected": unit_tamper_lo_rejected,
            "tamper_max_hi_minus_1_rejected": unit_tamper_hi_rejected,
        },
        "sample_wide_crossing": {
            "pre_lower": SAMPLE_WIDE_CROSSING.lower(Q_SCALE, 0),
            "pre_upper": SAMPLE_WIDE_CROSSING.upper(Q_SCALE, 0),
            "alpha0_lower": wide_lo,
            "alpha0_upper": wide_hi,
            "required_min_upper": 10 * Q_SCALE,
            "upper_sound_regression_ok": wide_upper_sound,
            "witness_ok": wide_witness_ok,
            "tamper_max_hi_minus_1_rejected": wide_tamper_hi_rejected,
        },
    }


# ---------------------------------------------------------------------------
# Multi-layer / multi-neuron network evaluation using AlphaCrown primitives
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AlphaNeuronWitness:
    layer_index: int
    neuron_index: int
    state: str  # "crossing" | "active" | "inactive"
    pre_bounds: Aff2Bounds
    alpha: int
    out_lower: int
    out_upper: int
    verified: bool


@dataclass(frozen=True)
class AlphaCrownSynthesisResult:
    rx: int
    rv: int
    objective: str
    backend: str
    elapsed_ms: float
    alphas: List[int]
    crossing_indices: List[Tuple[int, int]]
    crossing_alphas: List[int]
    alpha_lower: int
    alpha_upper: int
    symmetric_lower: int
    symmetric_upper: int
    lower_gain: int
    upper_gain: int
    width_reduction: int
    beats_symmetric_chord: bool
    all_witnesses_verified: bool
    neuron_witnesses: List[AlphaNeuronWitness]
    tamper_controls: Dict[str, bool]
    lean_snippet: str


def _aff_bounds_linear_row(
    rx: int, rv: int, row: Sequence[int], bias: int, cur: Sequence[Aff2Bounds]
) -> Aff2Bounds:
    acc = Aff2Bounds.const(bias)
    for w, h in zip(row, cur):
        if w != 0:
            acc = aff_bounds_add(acc, aff_bounds_scale(rx, rv, w, h))
    return acc


def _aff_sym_linear_row(
    rx: int, rv: int, row: Sequence[int], bias: int, cur: Sequence[Aff2]
) -> Aff2:
    acc = aff_const(bias)
    for w, h in zip(row, cur):
        if w != 0:
            acc = aff_add(acc, aff_scale(rx, rv, w, h))
    return acc


def eval_mlp_symmetric_bounds(
    rx: int, rv: int, net: DyadicMLP, x_aff: Aff2, v_aff: Aff2
) -> Aff2:
    """Evaluate a `DyadicMLP` with symmetric chord `aff_relu` and identical linear ops."""
    cur: List[Aff2] = [x_aff, v_aff]
    for layer in net.hidden:
        nxt: List[Aff2] = []
        for row, b in zip(layer.weights, layer.bias):
            pre = _aff_sym_linear_row(rx, rv, row, b, cur)
            nxt.append(aff_relu(rx, rv, pre))
        cur = nxt
    return _aff_sym_linear_row(rx, rv, net.out_weights, net.out_bias, cur)


def eval_mlp_alpha_bounds(
    rx: int,
    rv: int,
    net: DyadicMLP,
    x_bounds: Aff2Bounds,
    v_bounds: Aff2Bounds,
    alphas: Sequence[int],
) -> Optional[Tuple[Aff2Bounds, List[AlphaNeuronWitness]]]:
    """Exact integer multi-layer Alpha-CROWN propagation using `AlphaCrown.lean` primitives.

    `alphas` supplies one integer slope in `[0, Q_SCALE]` per hidden neuron across all hidden
    layers (flattened row-major). Returns `None` if any alpha is out of `[0, Q_SCALE]`.
    """
    total_neurons = sum(len(layer.bias) for layer in net.hidden)
    if len(alphas) != total_neurons:
        raise ValueError(f"Expected {total_neurons} alpha slopes, got {len(alphas)}")

    cur: List[Aff2Bounds] = [x_bounds, v_bounds]
    witnesses: List[AlphaNeuronWitness] = []
    idx = 0

    for l_idx, layer in enumerate(net.hidden):
        nxt: List[Aff2Bounds] = []
        for n_idx, (row, b) in enumerate(zip(layer.weights, layer.bias)):
            alpha = alphas[idx]
            idx += 1
            pre = _aff_bounds_linear_row(rx, rv, row, b, cur)
            pre_lo = pre.lower(rx, rv)
            pre_hi = pre.upper(rx, rv)
            state = "active" if pre_lo >= 0 else ("inactive" if pre_hi <= 0 else "crossing")
            out = aff_relu_with_alpha(rx, rv, pre, alpha)
            if out is None:
                return None
            out_lo = out.lower(rx, rv)
            out_hi = out.upper(rx, rv)
            verified = check_alpha_relu_witness(rx, rv, pre, alpha, out_lo, out_hi)
            witnesses.append(
                AlphaNeuronWitness(
                    layer_index=l_idx,
                    neuron_index=n_idx,
                    state=state,
                    pre_bounds=pre,
                    alpha=alpha,
                    out_lower=out_lo,
                    out_upper=out_hi,
                    verified=verified,
                )
            )
            nxt.append(out)
        cur = nxt

    out_bounds = _aff_bounds_linear_row(rx, rv, net.out_weights, net.out_bias, cur)
    return out_bounds, witnesses


def check_mlp_alpha_witness(
    rx: int,
    rv: int,
    net: DyadicMLP,
    x_bounds: Aff2Bounds,
    v_bounds: Aff2Bounds,
    alphas: Sequence[int],
    min_lo: int,
    max_hi: int,
) -> bool:
    """End-to-end exact integer witness check for a multi-layer Alpha-CROWN MLP."""
    res = eval_mlp_alpha_bounds(rx, rv, net, x_bounds, v_bounds, alphas)
    if res is None:
        return False
    out_bounds, witnesses = res
    if not all(w.verified for w in witnesses):
        return False
    return min_lo <= out_bounds.lower(rx, rv) and out_bounds.upper(rx, rv) <= max_hi


def _score_bounds(lo: int, hi: int, objective: str) -> int:
    """Integer score to MAXIMIZE for a given optimization objective."""
    if objective == "maximize_lower":
        return lo
    if objective == "minimize_upper":
        return -hi
    if objective == "min_width":
        return -(hi - lo)
    raise ValueError(f"Unknown objective {objective!r}; expected maximize_lower|minimize_upper|min_width")


# ---------------------------------------------------------------------------
# Optional lazy PyTorch GPU/CPU continuous Alpha-CROWN optimizer
# ---------------------------------------------------------------------------

def _try_torch_optimize_alphas(
    rx: int,
    rv: int,
    net: DyadicMLP,
    x_bounds: Aff2Bounds,
    v_bounds: Aff2Bounds,
    objective: str,
    steps: int,
    lr: float,
) -> Optional[Tuple[List[int], str]]:
    """Optional lazy PyTorch autograd optimizer on CUDA (RTX 5090) or CPU."""
    try:
        import torch  # type: ignore
    except ImportError:
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend_name = "torch-cuda" if device.type == "cuda" else "torch-cpu"
    dtype = torch.float64

    total_neurons = sum(len(layer.bias) for layer in net.hidden)
    if total_neurons == 0:
        return [], backend_name

    rx_f = rx / Q_SCALE
    rv_f = rv / Q_SCALE
    slack_f = aff_rounding_slack(rx, rv) / Q_SCALE

    def to_aff_tensor(a: Aff2):
        return (
            torch.tensor(a.c0 / Q_SCALE, dtype=dtype, device=device),
            torch.tensor(a.cx / Q_SCALE, dtype=dtype, device=device),
            torch.tensor(a.cv / Q_SCALE, dtype=dtype, device=device),
            torch.tensor(a.err / Q_SCALE, dtype=dtype, device=device),
        )

    def b_lower(lo_t):
        return lo_t[0] - (torch.abs(lo_t[1]) * rx_f + torch.abs(lo_t[2]) * rv_f) - lo_t[3]

    def b_upper(hi_t):
        return hi_t[0] + (torch.abs(hi_t[1]) * rx_f + torch.abs(hi_t[2]) * rv_f) + hi_t[3]

    def aff_scale_t(k_t, a_t):
        return (
            k_t * a_t[0],
            k_t * a_t[1],
            k_t * a_t[2],
            torch.abs(k_t) * a_t[3] + slack_f,
        )

    def aff_add_t(a_t, b_t):
        return (a_t[0] + b_t[0], a_t[1] + b_t[1], a_t[2] + b_t[2], a_t[3] + b_t[3])

    def linear_row_t(row: Sequence[int], bias: int, cur_list):
        z = torch.tensor(0.0, dtype=dtype, device=device)
        b0 = torch.tensor(bias / Q_SCALE, dtype=dtype, device=device)
        lo_acc = (b0, z, z, z)
        hi_acc = (b0, z, z, z)
        for w_int, (lo_h, hi_h) in zip(row, cur_list):
            if w_int == 0:
                continue
            w_f = w_int / Q_SCALE
            w_t = torch.tensor(w_f, dtype=dtype, device=device)
            if w_int >= 0:
                lo_acc = aff_add_t(lo_acc, aff_scale_t(w_t, lo_h))
                hi_acc = aff_add_t(hi_acc, aff_scale_t(w_t, hi_h))
            else:
                lo_acc = aff_add_t(lo_acc, aff_scale_t(w_t, hi_h))
                hi_acc = aff_add_t(hi_acc, aff_scale_t(w_t, lo_h))
        return lo_acc, hi_acc

    x_t = (to_aff_tensor(x_bounds.lo), to_aff_tensor(x_bounds.hi))
    v_t = (to_aff_tensor(v_bounds.lo), to_aff_tensor(v_bounds.hi))

    alpha_param = torch.full((total_neurons,), 0.5, dtype=dtype, device=device, requires_grad=True)
    opt = torch.optim.Adam([alpha_param], lr=lr)

    best_loss = float("inf")
    best_alphas = [Q_SCALE // 2] * total_neurons

    for _ in range(steps):
        opt.zero_grad()
        cur = [x_t, v_t]
        idx = 0
        for layer in net.hidden:
            nxt = []
            for row, b in zip(layer.weights, layer.bias):
                a_k = torch.clamp(alpha_param[idx], 0.0, 1.0)
                idx += 1
                pre_lo_t, pre_hi_t = linear_row_t(row, b, cur)
                l_val = b_lower(pre_lo_t)
                u_val = b_upper(pre_hi_t)
                if l_val.item() >= 0.0:
                    nxt.append((pre_lo_t, pre_hi_t))
                elif u_val.item() <= 0.0:
                    z = torch.tensor(0.0, dtype=dtype, device=device)
                    nxt.append(((z, z, z, z), (z, z, z, z)))
                else:
                    lo_out = aff_scale_t(a_k, pre_lo_t)
                    denom = torch.clamp(u_val - l_val, min=1e-9)
                    lam = u_val / denom
                    sec = aff_scale_t(lam, pre_hi_t)
                    intercept = (-l_val * u_val) / denom
                    hi_out = (sec[0] + intercept, sec[1], sec[2], sec[3] + u_val / Q_SCALE)
                    nxt.append((lo_out, hi_out))
            cur = nxt
        out_lo_t, out_hi_t = linear_row_t(net.out_weights, net.out_bias, cur)
        lo_s = b_lower(out_lo_t)
        hi_s = b_upper(out_hi_t)
        if objective == "maximize_lower":
            loss = -lo_s
        elif objective == "minimize_upper":
            loss = hi_s
        else:
            loss = hi_s - lo_s
        loss_val = float(loss.item())
        if loss_val < best_loss:
            best_loss = loss_val
            with torch.no_grad():
                clamped = torch.clamp(alpha_param, 0.0, 1.0).detach().cpu().tolist()
                best_alphas = [max(0, min(Q_SCALE, int(round(v * Q_SCALE)))) for v in clamped]
        loss.backward()
        opt.step()
        with torch.no_grad():
            alpha_param.clamp_(0.0, 1.0)

    return best_alphas, backend_name


# ---------------------------------------------------------------------------
# Pure-stdlib exact-integer + subgradient Alpha-CROWN optimizer
# ---------------------------------------------------------------------------

def _optimize_alphas_stdlib(
    rx: int,
    rv: int,
    net: DyadicMLP,
    x_bounds: Aff2Bounds,
    v_bounds: Aff2Bounds,
    objective: str,
    seed_candidates: Sequence[List[int]],
    subgrad_steps: int = 24,
    coord_passes: int = 3,
) -> List[int]:
    total_neurons = sum(len(layer.bias) for layer in net.hidden)
    if total_neurons == 0:
        return []

    def eval_score(vec: Sequence[int]) -> Tuple[int, List[AlphaNeuronWitness]]:
        res = eval_mlp_alpha_bounds(rx, rv, net, x_bounds, v_bounds, vec)
        assert res is not None
        out_b, wits = res
        return _score_bounds(out_b.lower(rx, rv), out_b.upper(rx, rv), objective), wits

    # 1. Multi-start baseline candidates
    candidates: List[List[int]] = [
        [0] * total_neurons,
        [Q_SCALE] * total_neurons,
        [Q_SCALE // 2] * total_neurons,
    ]
    # Add adaptive slope heuristic (1 if u > -l else 0) & secant heuristic
    init_res = eval_mlp_alpha_bounds(rx, rv, net, x_bounds, v_bounds, [0] * total_neurons)
    assert init_res is not None
    _, init_wits = init_res
    adaptive_vec: List[int] = []
    secant_vec: List[int] = []
    for w in init_wits:
        pl = w.pre_bounds.lower(rx, rv)
        pu = w.pre_bounds.upper(rx, rv)
        if pl < 0 < pu:
            adaptive_vec.append(Q_SCALE if pu >= -pl else 0)
            secant_vec.append(max(0, min(Q_SCALE, ediv_floor(pu * Q_SCALE, pu - pl))))
        else:
            adaptive_vec.append(0)
            secant_vec.append(0)
    candidates.extend([adaptive_vec, secant_vec])
    candidates.extend([list(c) for c in seed_candidates])

    best_vec = list(candidates[0])
    best_score, best_wits = eval_score(best_vec)
    for cand in candidates[1:]:
        sc, wits = eval_score(cand)
        if sc > best_score:
            best_score, best_vec, best_wits = sc, list(cand), wits

    # 2. Projected finite-difference subgradient ascent on crossing neurons
    cur_f = [v / Q_SCALE for v in best_vec]
    eps = 1.0 / 64.0
    step0 = 0.35
    for it in range(subgrad_steps):
        cur_int = [max(0, min(Q_SCALE, int(round(v * Q_SCALE)))) for v in cur_f]
        base_sc, wits = eval_score(cur_int)
        if base_sc > best_score:
            best_score, best_vec, best_wits = base_sc, list(cur_int), wits
        crossing_ids = [i for i, w in enumerate(wits) if w.state == "crossing"]
        if not crossing_ids:
            break
        grads: Dict[int, float] = {}
        for i in crossing_ids:
            delta = max(1, int(round(eps * Q_SCALE)))
            hi_a = min(Q_SCALE, cur_int[i] + delta)
            lo_a = max(0, cur_int[i] - delta)
            if hi_a == lo_a:
                grads[i] = 0.0
                continue
            v_hi = list(cur_int)
            v_hi[i] = hi_a
            s_hi, _ = eval_score(v_hi)
            v_lo = list(cur_int)
            v_lo[i] = lo_a
            s_lo, _ = eval_score(v_lo)
            grads[i] = (s_hi - s_lo) / ((hi_a - lo_a) / Q_SCALE)
        norm = math.sqrt(sum(g * g for g in grads.values()))
        if norm == 0.0:
            break
        lr_it = step0 / math.sqrt(it + 1.0)
        for i, g in grads.items():
            cur_f[i] = max(0.0, min(1.0, cur_f[i] + lr_it * (g / norm)))

    # 3. Exact-integer coordinate polish (coarse grid + ternary refinement on [0, Q_SCALE])
    cur_vec = list(best_vec)
    cur_score = best_score
    coarse_grid = (0, Q_SCALE // 8, Q_SCALE // 4, Q_SCALE // 2, (3 * Q_SCALE) // 4, Q_SCALE)

    for _ in range(coord_passes):
        improved = False
        _, wits = eval_score(cur_vec)
        crossing_ids = [i for i, w in enumerate(wits) if w.state == "crossing"]
        for i in crossing_ids:
            orig_a = cur_vec[i]
            best_a = orig_a
            best_a_score = cur_score

            # Coarse sweep including endpoints and secant slope
            pl = wits[i].pre_bounds.lower(rx, rv)
            pu = wits[i].pre_bounds.upper(rx, rv)
            probes = list(coarse_grid)
            if pl < 0 < pu:
                probes.append(max(0, min(Q_SCALE, ediv_floor(pu * Q_SCALE, pu - pl))))
            for probe in probes:
                cur_vec[i] = probe
                sc, _ = eval_score(cur_vec)
                if sc > best_a_score:
                    best_a_score = sc
                    best_a = probe

            # Local shrinking bracket refinement around best_a
            radius = Q_SCALE // 8
            while radius >= 1:
                for cand_a in (max(0, best_a - radius), min(Q_SCALE, best_a + radius)):
                    if cand_a == best_a:
                        continue
                    cur_vec[i] = cand_a
                    sc, _ = eval_score(cur_vec)
                    if sc > best_a_score:
                        best_a_score = sc
                        best_a = cand_a
                radius //= 2

            cur_vec[i] = best_a
            if best_a_score > cur_score:
                cur_score = best_a_score
                improved = True
        if not improved:
            break

    return cur_vec


# ---------------------------------------------------------------------------
# Lean 4.36 AlphaCrown witness emitter
# ---------------------------------------------------------------------------

def _lean_int(n: int) -> str:
    return f"({n})" if n < 0 else str(n)


def _lean_aff2(a: Aff2) -> str:
    return f"⟨{_lean_int(a.c0)}, {_lean_int(a.cx)}, {_lean_int(a.cv)}, {_lean_int(a.err)}⟩"


def _lean_aff2_bounds(b: Aff2Bounds) -> str:
    return f"⟨{_lean_aff2(b.lo)}, {_lean_aff2(b.hi)}⟩"


def emit_lean_alpha_witness_snippet(
    name_prefix: str,
    rx: int,
    rv: int,
    witnesses: Sequence[AlphaNeuronWitness],
) -> str:
    """Emit a pure-`Init` (zero Mathlib) Lean 4.36 `AlphaCrown` witness + 1-LSB tamper snippet."""
    crossing = [w for w in witnesses if w.state == "crossing"]
    chosen = crossing if crossing else list(witnesses[:1])

    lines: List[str] = [
        "import PhysProof.Targets.NeuralControl.KernelReplay.AlphaCrown",
        "import PhysProof.Util.AssertPureKernel",
        "",
        "/-! Auto-synthesized Wave 1A Alpha-CROWN Dual Witness (`by decide`, zero Mathlib). -/",
        "",
        "namespace PhysProof.NeuralControl.KernelReplay",
        "",
    ]

    for idx, w in enumerate(chosen):
        b_name = f"{name_prefix}_pre_{idx}"
        ok_thm = f"{name_prefix}_witness_{idx}_ok"
        tamper_lo_thm = f"{name_prefix}_witness_{idx}_tamper_lo_rejected"
        tamper_hi_thm = f"{name_prefix}_witness_{idx}_tamper_hi_rejected"
        tamper_oob_thm = f"{name_prefix}_witness_{idx}_tamper_oob_rejected"

        lines.extend(
            [
                f"def {b_name} : Aff2Bounds :=",
                f"  {_lean_aff2_bounds(w.pre_bounds)}",
                "",
                f"theorem {ok_thm} :",
                f"    checkAlphaReLUWitness {_lean_int(rx)} {_lean_int(rv)} {b_name} {_lean_int(w.alpha)} {_lean_int(w.out_lower)} {_lean_int(w.out_upper)} = true := by",
                "  decide",
                "",
                f"theorem {tamper_lo_thm} :",
                f"    checkAlphaReLUWitness {_lean_int(rx)} {_lean_int(rv)} {b_name} {_lean_int(w.alpha)} {_lean_int(w.out_lower + 1)} {_lean_int(w.out_upper)} = false := by",
                "  decide",
                "",
                f"theorem {tamper_hi_thm} :",
                f"    checkAlphaReLUWitness {_lean_int(rx)} {_lean_int(rv)} {b_name} {_lean_int(w.alpha)} {_lean_int(w.out_lower)} {_lean_int(w.out_upper - 1)} = false := by",
                "  decide",
                "",
                f"theorem {tamper_oob_thm} :",
                f"    checkAlphaReLUWitness {_lean_int(rx)} {_lean_int(rv)} {b_name} (-1) {_lean_int(w.out_lower)} {_lean_int(w.out_upper)} = false := by",
                "  decide",
                "",
                f"assert_pure_kernel {ok_thm}",
                f"assert_pure_kernel {tamper_lo_thm}",
                f"assert_pure_kernel {tamper_hi_thm}",
                f"assert_pure_kernel {tamper_oob_thm}",
                "",
            ]
        )

    lines.append("end PhysProof.NeuralControl.KernelReplay")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Top-level synthesizer API
# ---------------------------------------------------------------------------

def optimize_alpha_slopes(
    rx: int,
    rv: int,
    net: DyadicMLP,
    x_aff: Aff2,
    v_aff: Aff2,
    *,
    objective: str = "min_width",
    backend: str = "auto",
    torch_steps: int = 120,
    torch_lr: float = 0.08,
    subgrad_steps: int = 24,
    coord_passes: int = 3,
    name_prefix: str = "synthAlpha",
) -> AlphaCrownSynthesisResult:
    """Synthesize verified integer Alpha-CROWN slopes for a multi-layer ReLU `DyadicMLP`.

    Objectives:
      - `"min_width"` (default): minimizes certified output interval width `upper - lower`.
      - `"maximize_lower"`: maximizes certified output lower bound.
      - `"minimize_upper"`: minimizes certified output upper bound.

    Backends:
      - `"auto"` (default): uses lazy PyTorch CUDA/CPU autograd if `torch` is installed,
        then polishes on the exact `Q_SCALE = 2^20` integer kernel; falls back cleanly to
        pure stdlib when `torch` is absent.
      - `"stdlib"`: forces deterministic pure-stdlib optimization.
      - `"torch"`: requests PyTorch autograd (falls back to `"stdlib"` if unavailable).
    """
    t0 = time.perf_counter()
    x_bounds = Aff2Bounds.of_aff2(x_aff)
    v_bounds = Aff2Bounds.of_aff2(v_aff)

    sym_out = eval_mlp_symmetric_bounds(rx, rv, net, x_aff, v_aff)
    sym_lo = aff_lower(rx, rv, sym_out)
    sym_hi = aff_upper(rx, rv, sym_out)

    seed_candidates: List[List[int]] = []
    used_backend = "stdlib-cpu"
    if backend in ("auto", "torch"):
        torch_res = _try_torch_optimize_alphas(
            rx, rv, net, x_bounds, v_bounds, objective, steps=torch_steps, lr=torch_lr
        )
        if torch_res is not None:
            torch_alphas, used_backend = torch_res
            seed_candidates.append(torch_alphas)

    best_alphas = _optimize_alphas_stdlib(
        rx,
        rv,
        net,
        x_bounds,
        v_bounds,
        objective,
        seed_candidates=seed_candidates,
        subgrad_steps=subgrad_steps,
        coord_passes=coord_passes,
    )

    eval_res = eval_mlp_alpha_bounds(rx, rv, net, x_bounds, v_bounds, best_alphas)
    assert eval_res is not None
    out_bounds, witnesses = eval_res
    alpha_lo = out_bounds.lower(rx, rv)
    alpha_hi = out_bounds.upper(rx, rv)

    crossing_indices = [
        (w.layer_index, w.neuron_index) for w in witnesses if w.state == "crossing"
    ]
    crossing_alphas = [w.alpha for w in witnesses if w.state == "crossing"]

    lower_gain = alpha_lo - sym_lo
    upper_gain = sym_hi - alpha_hi
    width_reduction = (sym_hi - sym_lo) - (alpha_hi - alpha_lo)

    if objective == "maximize_lower":
        beats_sym = alpha_lo > sym_lo
    elif objective == "minimize_upper":
        beats_sym = alpha_hi < sym_hi
    else:
        beats_sym = (alpha_hi - alpha_lo) < (sym_hi - sym_lo)

    all_wits_ok = all(w.verified for w in witnesses) and check_mlp_alpha_witness(
        rx, rv, net, x_bounds, v_bounds, best_alphas, alpha_lo, alpha_hi
    )

    # Automatic 1-LSB & out-of-range tamper negative controls
    tamper_min_lo = not check_mlp_alpha_witness(
        rx, rv, net, x_bounds, v_bounds, best_alphas, alpha_lo + 1, alpha_hi
    )
    tamper_max_hi = not check_mlp_alpha_witness(
        rx, rv, net, x_bounds, v_bounds, best_alphas, alpha_lo, alpha_hi - 1
    )
    tamper_neg1 = True
    tamper_gt1 = True
    if best_alphas:
        first_cross = next((i for i, w in enumerate(witnesses) if w.state == "crossing"), 0)
        bad_neg = list(best_alphas)
        bad_neg[first_cross] = -1
        bad_gt = list(best_alphas)
        bad_gt[first_cross] = Q_SCALE + 1
        tamper_neg1 = not check_mlp_alpha_witness(
            rx, rv, net, x_bounds, v_bounds, bad_neg, alpha_lo, alpha_hi
        )
        tamper_gt1 = not check_mlp_alpha_witness(
            rx, rv, net, x_bounds, v_bounds, bad_gt, alpha_lo, alpha_hi
        )
        w0 = witnesses[first_cross]
        neuron_tamper_lo = not check_alpha_relu_witness(
            rx, rv, w0.pre_bounds, w0.alpha, w0.out_lower + 1, w0.out_upper
        )
    else:
        neuron_tamper_lo = True

    tamper_controls = {
        "min_lo_plus_1_rejected": tamper_min_lo,
        "max_hi_minus_1_rejected": tamper_max_hi,
        "alpha_neg1_rejected": tamper_neg1,
        "alpha_gt_qscale_rejected": tamper_gt1,
        "neuron_1lsb_min_lo_rejected": neuron_tamper_lo,
    }

    lean_snippet = emit_lean_alpha_witness_snippet(name_prefix, rx, rv, witnesses)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return AlphaCrownSynthesisResult(
        rx=rx,
        rv=rv,
        objective=objective,
        backend=used_backend,
        elapsed_ms=elapsed_ms,
        alphas=best_alphas,
        crossing_indices=crossing_indices,
        crossing_alphas=crossing_alphas,
        alpha_lower=alpha_lo,
        alpha_upper=alpha_hi,
        symmetric_lower=sym_lo,
        symmetric_upper=sym_hi,
        lower_gain=lower_gain,
        upper_gain=upper_gain,
        width_reduction=width_reduction,
        beats_symmetric_chord=beats_sym,
        all_witnesses_verified=all_wits_ok,
        neuron_witnesses=witnesses,
        tamper_controls=tamper_controls,
        lean_snippet=lean_snippet,
    )


def build_demo_crossing_mlp() -> Tuple[QBox2, DyadicMLP]:
    """Deterministic 2-layer crossing ReLU MLP (2 -> 4 -> 2 -> 1) on `[-1, 1] x [-1, 1]`."""
    box = QBox2(QBox1(-Q_SCALE, Q_SCALE), QBox1(-Q_SCALE, Q_SCALE))
    half = Q_SCALE // 2
    qtr = Q_SCALE // 4
    layer1 = DyadicLayer(
        weights=[
            [Q_SCALE, 0],
            [-Q_SCALE, half],
            [half, Q_SCALE],
            [-half, -half],
        ],
        bias=[0, qtr, -qtr, 0],
    )
    layer2 = DyadicLayer(
        weights=[
            [Q_SCALE, -half, half, 0],
            [-half, Q_SCALE, 0, half],
        ],
        bias=[-qtr, -qtr],
    )
    mlp = DyadicMLP(
        hidden=[layer1, layer2],
        out_weights=[Q_SCALE, -half],
        out_bias=0,
    )
    return box, mlp


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Wave 1A Alpha-CROWN Dual-Witness Synthesizer & Lean Parity Verifier"
    )
    parser.add_argument(
        "--objective",
        choices=("min_width", "maximize_lower", "minimize_upper"),
        default="min_width",
    )
    parser.add_argument("--backend", choices=("auto", "stdlib", "torch"), default="auto")
    parser.add_argument("--emit-lean", action="store_true", help="Print generated Lean 4.36 snippet")
    args = parser.parse_args(argv)

    parity = verify_lean_kernel_parity()
    box, mlp = build_demo_crossing_mlp()
    rx, rv = box.x.radius(), box.v.radius()
    res = optimize_alpha_slopes(
        rx, rv, mlp, aff_x(box), aff_v(box), objective=args.objective, backend=args.backend
    )

    summary = {
        "schema": "physproof-forge-alpha-crown-synth/v1",
        "lean_parity": parity,
        "demo_2layer_mlp": {
            "backend": res.backend,
            "elapsed_ms": round(res.elapsed_ms, 3),
            "objective": res.objective,
            "crossing_neurons": len(res.crossing_indices),
            "crossing_alphas": res.crossing_alphas,
            "alpha_lower": res.alpha_lower,
            "alpha_upper": res.alpha_upper,
            "symmetric_lower": res.symmetric_lower,
            "symmetric_upper": res.symmetric_upper,
            "lower_gain_q20": res.lower_gain,
            "upper_gain_q20": res.upper_gain,
            "width_reduction_q20": res.width_reduction,
            "beats_symmetric_chord": res.beats_symmetric_chord,
            "all_witnesses_verified": res.all_witnesses_verified,
            "tamper_controls": res.tamper_controls,
        },
    }
    print(json.dumps(summary, indent=2))
    if args.emit_lean:
        print("\n--- LEAN 4.36 WITNESS SNIPPET ---\n")
        print(res.lean_snippet)

    ok = bool(
        parity["ok"]
        and res.all_witnesses_verified
        and res.beats_symmetric_chord
        and all(res.tamper_controls.values())
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
