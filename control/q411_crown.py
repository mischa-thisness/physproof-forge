"""Bit-for-bit Python mirror of PhysProof.Targets.NeuralControl.KernelReplay.{Dyadic,MLP,CertTree}.

Pure Python stdlib (zero PyTorch dependency). Implements exact `2^20`-scaled outward-rounded
`Aff2` affine arithmetic with strict Q4.11 (`1/2048`) neural weights, fused `affDot`, exact
3-vertex `affReLU`, forced dissipative Strang-split ZOH Duffing dynamics, compiled flat-scalar
& frontier-batched vectorized CT-BaB (`CompiledLyapSpec`, `eval_boxes_batch`, `build_cert_tree`),
ball-aligned adaptive BSP `CertTree` construction, passive `u = 0` failure tests, and 1-LSB
perturbation checks.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import heapq
import json
from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence, Tuple

Q_SCALE = 1048576       # 2^20 internal Aff2 resolution (matches Dyadic.lean)
_Q_SHIFT = 20
_Q_MASK = Q_SCALE - 1
_TWO_Q_SHIFT = 21
Q_WEIGHT_STEP = 512     # 2^9 => exact Q4.11 quantum = 512 / 2^20 = 1 / 2048
Q11_SCALE = 2048


def ediv_floor(a: int, s: int) -> int:
    return a // s


def ediv_ceil(a: int, s: int) -> int:
    return (a + s - 1) // s


def iabs(x: int) -> int:
    return -x if x < 0 else x


def quantize_q4_11(val: float) -> int:
    q11 = int(round(val * Q11_SCALE))
    q11 = max(-32768, min(32767, q11))
    return q11 * Q_WEIGHT_STEP


def to_real(x: int) -> float:
    return x / Q_SCALE


@dataclass(frozen=True)
class QBox1:
    lo: int
    hi: int

    def nonempty(self) -> bool:
        return self.lo <= self.hi

    def center(self) -> int:
        return (self.lo + self.hi) >> 1

    def radius(self) -> int:
        c = (self.lo + self.hi) >> 1
        d1 = c - self.lo
        d2 = self.hi - c
        return d1 if d1 >= d2 else d2

    def subset(self, other: "QBox1") -> bool:
        return other.lo <= self.lo and self.hi <= other.hi


@dataclass(frozen=True)
class QBox2:
    x: QBox1
    v: QBox1

    def nonempty(self) -> bool:
        return self.x.lo <= self.x.hi and self.v.lo <= self.v.hi

    def subset(self, other: "QBox2") -> bool:
        return (
            other.x.lo <= self.x.lo
            and self.x.hi <= other.x.hi
            and other.v.lo <= self.v.lo
            and self.v.hi <= other.v.hi
        )


Aff2 = Tuple[int, int, int, int]


def aff_const(c: int) -> Aff2:
    return (c, 0, 0, 0)


def aff_x(b: QBox2) -> Aff2:
    return ((b.x.lo + b.x.hi) >> 1, Q_SCALE, 0, 0)


def aff_v(b: QBox2) -> Aff2:
    return ((b.v.lo + b.v.hi) >> 1, 0, Q_SCALE, 0)


def aff_add(a: Aff2, b: Aff2) -> Aff2:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3])


def aff_sub(a: Aff2, b: Aff2) -> Aff2:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] + b[3])


def aff_add_const(a: Aff2, k: int) -> Aff2:
    return (a[0] + k, a[1], a[2], a[3])


def aff_lin_radius(rx: int, rv: int, a: Aff2) -> int:
    return (abs(a[1]) * rx + abs(a[2]) * rv + _Q_MASK) >> _Q_SHIFT


def aff_lower(rx: int, rv: int, a: Aff2) -> int:
    return a[0] - ((abs(a[1]) * rx + abs(a[2]) * rv + _Q_MASK) >> _Q_SHIFT) - a[3]


def aff_upper(rx: int, rv: int, a: Aff2) -> int:
    return a[0] + ((abs(a[1]) * rx + abs(a[2]) * rv + _Q_MASK) >> _Q_SHIFT) + a[3]


def aff_rounding_slack(rx: int, rv: int) -> int:
    return 1 + ((rx + _Q_MASK) >> _Q_SHIFT) + ((rv + _Q_MASK) >> _Q_SHIFT)


def aff_scale(rx: int, rv: int, k: int, a: Aff2) -> Aff2:
    return (
        (k * a[0]) >> _Q_SHIFT,
        (k * a[1]) >> _Q_SHIFT,
        (k * a[2]) >> _Q_SHIFT,
        ((abs(k) * a[3] + _Q_MASK) >> _Q_SHIFT)
        + 1
        + ((rx + _Q_MASK) >> _Q_SHIFT)
        + ((rv + _Q_MASK) >> _Q_SHIFT),
    )


def aff_scale_int(k: int, a: Aff2) -> Aff2:
    return (k * a[0], k * a[1], k * a[2], abs(k) * a[3])


def aff_mul(rx: int, rv: int, a: Aff2, b: Aff2) -> Aff2:
    a0, ax, av, ae = a
    b0, bx, bv, be = b
    c0 = (a0 * b0) >> _Q_SHIFT
    cx = (a0 * bx + b0 * ax) >> _Q_SHIFT
    cv = (a0 * bv + b0 * av) >> _Q_SHIFT
    ma = (abs(ax) * rx + abs(av) * rv + _Q_MASK) >> _Q_SHIFT
    mb = (abs(bx) * rx + abs(bv) * rv + _Q_MASK) >> _Q_SHIFT
    e1 = (abs(a0) * be + abs(b0) * ae + _Q_MASK) >> _Q_SHIFT
    e2 = ((ma + ae) * (mb + be) + _Q_MASK) >> _Q_SHIFT
    slack = 1 + ((rx + _Q_MASK) >> _Q_SHIFT) + ((rv + _Q_MASK) >> _Q_SHIFT)
    return (c0, cx, cv, e1 + e2 + slack)


def aff_sq(rx: int, rv: int, a: Aff2) -> Aff2:
    return aff_mul(rx, rv, a, a)


def aff_relu(rx: int, rv: int, a: Aff2) -> Aff2:
    a0, ax, av, ae = a
    rad = (abs(ax) * rx + abs(av) * rv + _Q_MASK) >> _Q_SHIFT
    lo = a0 - rad - ae
    if 0 <= lo:
        return a
    hi = a0 + rad + ae
    if hi <= 0:
        return (0, 0, 0, 0)
    denom = hi - lo
    lam = (hi << _Q_SHIFT) // denom
    mu = (-(lam * lo)) >> _TWO_Q_SHIFT
    mu_q = mu << _Q_SHIFT
    r_lo = abs(lam * lo + mu_q)
    r_zero = abs(mu_q)
    r_hi = abs((hi << _Q_SHIFT) - (lam * hi + mu_q))
    rmax = r_lo if r_lo >= r_zero else r_zero
    if r_hi > rmax:
        rmax = r_hi
    e_tri = (rmax + _Q_MASK) >> _Q_SHIFT
    slack = 1 + ((rx + _Q_MASK) >> _Q_SHIFT) + ((rv + _Q_MASK) >> _Q_SHIFT)
    return (
        ((lam * a0) >> _Q_SHIFT) + mu,
        (lam * ax) >> _Q_SHIFT,
        (lam * av) >> _Q_SHIFT,
        ((lam * ae + _Q_MASK) >> _Q_SHIFT) + slack + e_tri,
    )


def aff_dot(rx: int, rv: int, ws: List[int], xs: List[Aff2]) -> Aff2:
    s0 = sx = sv = serr = 0
    for w, a in zip(ws, xs):
        s0 += w * a[0]
        sx += w * a[1]
        sv += w * a[2]
        serr += abs(w) * a[3]
    slack = 1 + ((rx + _Q_MASK) >> _Q_SHIFT) + ((rv + _Q_MASK) >> _Q_SHIFT)
    return (
        s0 >> _Q_SHIFT,
        sx >> _Q_SHIFT,
        sv >> _Q_SHIFT,
        ((serr + _Q_MASK) >> _Q_SHIFT) + slack,
    )


@dataclass
class DyadicLayer:
    weights: List[List[int]]
    bias: List[int]


@dataclass
class DyadicMLP:
    hidden: List[DyadicLayer]
    out_weights: List[int]
    out_bias: int


@dataclass
class QuadLyap:
    p11: int
    p12: int
    p22: int


@dataclass
class DuffingZOHParams:
    h: int
    h_half: int
    gamma: int
    u_clamp: int


@dataclass
class LyapCertSpec:
    params: DuffingZOHParams
    controller: DyadicMLP
    quad_lyap: QuadLyap
    neural_lyap: Optional[DyadicMLP]
    domain: QBox2
    ball: QBox2
    sublevel_c: int
    eta: int


def eval_mlp_aff(rx: int, rv: int, net: DyadicMLP, x_aff: Aff2, v_aff: Aff2) -> Aff2:
    cur = [x_aff, v_aff]
    for layer in net.hidden:
        nxt = []
        for row, b in zip(layer.weights, layer.bias):
            pre = aff_add_const(aff_dot(rx, rv, row, cur), b)
            nxt.append(aff_relu(rx, rv, pre))
        cur = nxt
    return aff_add_const(aff_dot(rx, rv, net.out_weights, cur), net.out_bias)


def aff_clamp(rx: int, rv: int, bound: int, a: Aff2) -> Aff2:
    lo = aff_lower(rx, rv, a)
    hi = aff_upper(rx, rv, a)
    if -bound <= lo and hi <= bound:
        return a
    shifted_pos = aff_relu(rx, rv, aff_add_const(a, bound))
    neg_shifted = aff_relu(rx, rv, aff_sub(aff_const(2 * bound), shifted_pos))
    return aff_sub(aff_const(bound), neg_shifted)


def duffing_grad_v_aff(rx: int, rv: int, x: Aff2) -> Aff2:
    x2 = aff_sq(rx, rv, x)
    x3 = aff_mul(rx, rv, x2, x)
    return aff_add(aff_add(aff_scale_int(2, x), aff_scale_int(3, x2)), x3)


def duffing_zoh_step_aff(
    rx: int, rv: int, p: DuffingZOHParams, x: Aff2, v: Aff2, u: Aff2
) -> Tuple[Aff2, Aff2]:
    gv0 = duffing_grad_v_aff(rx, rv, x)
    v_half = aff_add(
        aff_sub(aff_scale(rx, rv, p.gamma, v), aff_scale(rx, rv, p.h_half, gv0)),
        aff_scale(rx, rv, p.h_half, u),
    )
    x_next = aff_add(x, aff_scale(rx, rv, p.h, v_half))
    gv1 = duffing_grad_v_aff(rx, rv, x_next)
    v_next = aff_add(
        aff_sub(aff_scale(rx, rv, p.gamma, v_half), aff_scale(rx, rv, p.h_half, gv1)),
        aff_scale(rx, rv, p.h_half, u),
    )
    return x_next, v_next


def eval_quad_lyap_aff(rx: int, rv: int, lyap: QuadLyap, x: Aff2, v: Aff2) -> Aff2:
    x2 = aff_sq(rx, rv, x)
    xv = aff_mul(rx, rv, x, v)
    v2 = aff_sq(rx, rv, v)
    t1 = aff_scale(rx, rv, lyap.p11, x2)
    t2 = aff_scale_int(2, aff_scale(rx, rv, lyap.p12, xv))
    t3 = aff_scale(rx, rv, lyap.p22, v2)
    return aff_add(aff_add(t1, t2), t3)


def eval_hybrid_lyap_aff(
    rx: int, rv: int, quad: QuadLyap, mlp_opt: Optional[DyadicMLP], x: Aff2, v: Aff2
) -> Aff2:
    q = eval_quad_lyap_aff(rx, rv, quad, x, v)
    if mlp_opt is None:
        return q
    return aff_add(q, aff_relu(rx, rv, eval_mlp_aff(rx, rv, mlp_opt, x, v)))


def eval_box_diagnostics_reference(spec: LyapCertSpec, b: QBox2) -> Tuple[bool, bool, int, Aff2]:
    """Unoptimized direct Lean-mirror reference evaluator for bit-exact parity auditing."""
    if not b.nonempty():
        return (False, False, 10**18, (0, 0, 0, 0))
    rx = b.x.radius()
    rv = b.v.radius()
    x_aff = aff_x(b)
    v_aff = aff_v(b)
    v_cur = eval_hybrid_lyap_aff(rx, rv, spec.quad_lyap, spec.neural_lyap, x_aff, v_aff)
    v_cur_lo = aff_lower(rx, rv, v_cur)
    if spec.sublevel_c < v_cur_lo:
        return (True, False, -spec.eta - 1, (0, 0, 0, 0))
    u_raw = eval_mlp_aff(rx, rv, spec.controller, x_aff, v_aff)
    u_aff = aff_clamp(rx, rv, spec.params.u_clamp, u_raw) if spec.params.u_clamp > 0 else u_raw
    x_next, v_next = duffing_zoh_step_aff(rx, rv, spec.params, x_aff, v_aff, u_aff)
    v_nxt = eval_hybrid_lyap_aff(rx, rv, spec.quad_lyap, spec.neural_lyap, x_next, v_next)
    dv = aff_sub(v_nxt, v_cur)
    dv_up = aff_upper(rx, rv, dv)
    x_lo, x_hi = aff_lower(rx, rv, x_next), aff_upper(rx, rv, x_next)
    v_lo, v_hi = aff_lower(rx, rv, v_next), aff_upper(rx, rv, v_next)
    ok = (
        dv_up <= -spec.eta
        and 0 < v_cur_lo
        and spec.domain.x.lo <= x_lo
        and x_hi <= spec.domain.x.hi
        and spec.domain.v.lo <= v_lo
        and v_hi <= spec.domain.v.hi
    )
    return (False, ok, dv_up, dv)


# ---------------------------------------------------------------------------
# Compiled Flat-Scalar Vectorized CT-BaB Evaluator (Bit-Exact to Lean Int.ediv)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _CompiledMLP:
    """Pre-unpacked flat integer MLP weights with zero-weight pruning (bit-exact)."""

    has_hidden: bool
    # Fused single-hidden-layer fast path: tuple of (w0, w1, abs_w0, abs_w1, bias, out_w, abs_out_w)
    # restricted to active neurons with out_w != 0 (exact zero-weight pruning, zero list allocations).
    fused_1h: Optional[Tuple[Tuple[int, int, int, int, int, int, int], ...]]
    # Fast 2-input first layer: tuple of (w0, w1, abs_w0, abs_w1, bias)
    first_2d: Optional[Tuple[Tuple[int, int, int, int, int], ...]]
    # General hidden layers after first_2d: tuple of rows -> (nz_triples, bias)
    rest_layers: Tuple[Tuple[Tuple[Tuple[Tuple[int, int, int], ...], int], ...], ...]
    # Non-zero output weights (idx, w, abs_w) clipped to input width, plus out_bias
    out_nz: Tuple[Tuple[int, int, int], ...]
    out_bias: int

    @classmethod
    def from_mlp(cls, net: DyadicMLP) -> "_CompiledMLP":
        if not net.hidden:
            out_nz = tuple(
                (i, w, abs(w)) for i, w in enumerate(net.out_weights[:2]) if w != 0
            )
            return cls(
                has_hidden=False,
                fused_1h=None,
                first_2d=None,
                rest_layers=(),
                out_nz=out_nz,
                out_bias=net.out_bias,
            )

        first = net.hidden[0]
        first_2d_rows: List[Tuple[int, int, int, int, int]] = []
        for row, b in zip(first.weights, first.bias):
            if len(row) >= 2:
                w0, w1 = row[0], row[1]
            elif len(row) == 1:
                w0, w1 = row[0], 0
            else:
                w0, w1 = 0, 0
            first_2d_rows.append((w0, w1, abs(w0), abs(w1), b))

        cur_width = len(first_2d_rows)
        rest_layers_list: List[Tuple[Tuple[Tuple[Tuple[int, int, int], ...], int], ...]] = []
        for layer in net.hidden[1:]:
            rows_packed: List[Tuple[Tuple[Tuple[int, int, int], ...], int]] = []
            for row, b in zip(layer.weights, layer.bias):
                nz = tuple((i, w, abs(w)) for i, w in enumerate(row[:cur_width]) if w != 0)
                rows_packed.append((nz, b))
            rest_layers_list.append(tuple(rows_packed))
            cur_width = len(rows_packed)

        out_nz = tuple(
            (i, w, abs(w)) for i, w in enumerate(net.out_weights[:cur_width]) if w != 0
        )
        fused_1h: Optional[Tuple[Tuple[int, int, int, int, int, int, int], ...]] = None
        if not rest_layers_list:
            fused_1h = tuple(
                (
                    first_2d_rows[idx][0],
                    first_2d_rows[idx][1],
                    first_2d_rows[idx][2],
                    first_2d_rows[idx][3],
                    first_2d_rows[idx][4],
                    ow,
                    aow,
                )
                for idx, ow, aow in out_nz
            )
        return cls(
            has_hidden=True,
            fused_1h=fused_1h,
            first_2d=tuple(first_2d_rows),
            rest_layers=tuple(rest_layers_list),
            out_nz=out_nz,
            out_bias=net.out_bias,
        )


def _relu_scalar(
    a0: int, ax: int, av: int, ae: int, rx: int, rv: int, slack: int
) -> Tuple[int, int, int, int]:
    """Exact 3-vertex `aff_relu` on unpacked scalar components with hoisted `slack`."""
    rad = (abs(ax) * rx + abs(av) * rv + _Q_MASK) >> 20
    lo = a0 - rad - ae
    if 0 <= lo:
        return a0, ax, av, ae
    hi = a0 + rad + ae
    if hi <= 0:
        return 0, 0, 0, 0
    lam = (hi << 20) // (hi - lo)
    mu = (-(lam * lo)) >> 21
    mu_q = mu << 20
    r_lo = abs(lam * lo + mu_q)
    r_zero = abs(mu_q)
    r_hi = abs((hi << 20) - (lam * hi + mu_q))
    rmax = r_lo if r_lo >= r_zero else r_zero
    if r_hi > rmax:
        rmax = r_hi
    e_tri = (rmax + _Q_MASK) >> 20
    return (
        ((lam * a0) >> 20) + mu,
        (lam * ax) >> 20,
        (lam * av) >> 20,
        ((lam * ae + _Q_MASK) >> 20) + slack + e_tri,
    )


def _eval_compiled_mlp_tail(
    mlp: _CompiledMLP,
    c0s: List[int],
    cxs: List[int],
    cvs: List[int],
    ces: List[int],
    rx: int,
    rv: int,
    slack: int,
) -> Tuple[int, int, int, int]:
    """Evaluate layers 1..L-1 and the output layer from first-layer post-ReLU activations."""
    for layer in mlp.rest_layers:
        n0s: List[int] = []
        nxs: List[int] = []
        nvs: List[int] = []
        nes: List[int] = []
        for nz, b in layer:
            s0 = sx = sv = se = 0
            for idx, w, aw in nz:
                s0 += w * c0s[idx]
                sx += w * cxs[idx]
                sv += w * cvs[idx]
                se += aw * ces[idx]
            r0, rx_, rv_, re_ = _relu_scalar(
                (s0 >> 20) + b, sx >> 20, sv >> 20, ((se + _Q_MASK) >> 20) + slack, rx, rv, slack
            )
            n0s.append(r0)
            nxs.append(rx_)
            nvs.append(rv_)
            nes.append(re_)
        c0s, cxs, cvs, ces = n0s, nxs, nvs, nes

    s0 = sx = sv = se = 0
    for idx, w, aw in mlp.out_nz:
        s0 += w * c0s[idx]
        sx += w * cxs[idx]
        sv += w * cvs[idx]
        se += aw * ces[idx]
    return (s0 >> 20) + mlp.out_bias, sx >> 20, sv >> 20, ((se + _Q_MASK) >> 20) + slack


def _eval_compiled_mlp_initial(
    mlp: _CompiledMLP, xc: int, vc: int, rx: int, rv: int, slack: int
) -> Tuple[int, int, int, int]:
    """Bit-exact scalar evaluation of `eval_mlp_aff` on `(xc, Q_SCALE, 0, 0), (vc, 0, Q_SCALE, 0)`."""
    _abs = abs
    if not mlp.has_hidden:
        s0 = sx = sv = 0
        for idx, w, _ in mlp.out_nz:
            if idx == 0:
                s0 += w * xc
                sx += w
            else:
                s0 += w * vc
                sv += w
        return (s0 >> 20) + mlp.out_bias, sx, sv, slack

    fused = mlp.fused_1h
    if fused is not None:
        s0 = sx = sv = se = 0
        for w0, w1, aw0, aw1, b, ow, aow in fused:
            p0 = ((w0 * xc + w1 * vc) >> 20) + b
            rad = (aw0 * rx + aw1 * rv + _Q_MASK) >> 20
            lo = p0 - rad - slack
            if 0 <= lo:
                s0 += ow * p0
                sx += ow * w0
                sv += ow * w1
                se += aow * slack
            else:
                hi = p0 + rad + slack
                if hi > 0:
                    lam = (hi << 20) // (hi - lo)
                    mu = (-(lam * lo)) >> 21
                    mu_q = mu << 20
                    r_lo = _abs(lam * lo + mu_q)
                    r_zero = _abs(mu_q)
                    r_hi = _abs((hi << 20) - (lam * hi + mu_q))
                    rmax = r_lo if r_lo >= r_zero else r_zero
                    if r_hi > rmax:
                        rmax = r_hi
                    e_tri = (rmax + _Q_MASK) >> 20
                    s0 += ow * (((lam * p0) >> 20) + mu)
                    sx += ow * ((lam * w0) >> 20)
                    sv += ow * ((lam * w1) >> 20)
                    se += aow * (((lam * slack + _Q_MASK) >> 20) + slack + e_tri)
        return (s0 >> 20) + mlp.out_bias, sx >> 20, sv >> 20, ((se + _Q_MASK) >> 20) + slack

    assert mlp.first_2d is not None
    c0s: List[int] = []
    cxs: List[int] = []
    cvs: List[int] = []
    ces: List[int] = []
    for w0, w1, _, _, b in mlp.first_2d:
        r0, rx_, rv_, re_ = _relu_scalar(((w0 * xc + w1 * vc) >> 20) + b, w0, w1, slack, rx, rv, slack)
        c0s.append(r0)
        cxs.append(rx_)
        cvs.append(rv_)
        ces.append(re_)
    return _eval_compiled_mlp_tail(mlp, c0s, cxs, cvs, ces, rx, rv, slack)


def _eval_compiled_mlp_general(
    mlp: _CompiledMLP,
    x0: int,
    xx: int,
    xv: int,
    xe: int,
    v0: int,
    vx: int,
    vv: int,
    ve: int,
    rx: int,
    rv: int,
    slack: int,
) -> Tuple[int, int, int, int]:
    """Bit-exact scalar evaluation of `eval_mlp_aff` on general `Aff2` inputs."""
    if not mlp.has_hidden:
        s0 = sx = sv = se = 0
        for idx, w, aw in mlp.out_nz:
            if idx == 0:
                s0 += w * x0
                sx += w * xx
                sv += w * xv
                se += aw * xe
            else:
                s0 += w * v0
                sx += w * vx
                sv += w * vv
                se += aw * ve
        return (s0 >> 20) + mlp.out_bias, sx >> 20, sv >> 20, ((se + _Q_MASK) >> 20) + slack

    fused = mlp.fused_1h
    if fused is not None:
        s0 = sx = sv = se = 0
        for w0, w1, aw0, aw1, b, ow, aow in fused:
            r0, rx_, rv_, re_ = _relu_scalar(
                ((w0 * x0 + w1 * v0) >> 20) + b,
                (w0 * xx + w1 * vx) >> 20,
                (w0 * xv + w1 * vv) >> 20,
                ((aw0 * xe + aw1 * ve + _Q_MASK) >> 20) + slack,
                rx,
                rv,
                slack,
            )
            s0 += ow * r0
            sx += ow * rx_
            sv += ow * rv_
            se += aow * re_
        return (s0 >> 20) + mlp.out_bias, sx >> 20, sv >> 20, ((se + _Q_MASK) >> 20) + slack

    assert mlp.first_2d is not None
    c0s: List[int] = []
    cxs: List[int] = []
    cvs: List[int] = []
    ces: List[int] = []
    for w0, w1, aw0, aw1, b in mlp.first_2d:
        r0, rx_, rv_, re_ = _relu_scalar(
            ((w0 * x0 + w1 * v0) >> 20) + b,
            (w0 * xx + w1 * vx) >> 20,
            (w0 * xv + w1 * vv) >> 20,
            ((aw0 * xe + aw1 * ve + _Q_MASK) >> 20) + slack,
            rx,
            rv,
            slack,
        )
        c0s.append(r0)
        cxs.append(rx_)
        cvs.append(rv_)
        ces.append(re_)
    return _eval_compiled_mlp_tail(mlp, c0s, cxs, cvs, ces, rx, rv, slack)


@dataclass(frozen=True)
class CompiledLyapSpec:
    """Pre-unpacked flat representation of `LyapCertSpec` for high-throughput exact CT-BaB."""

    h: int
    ah: int
    h_half: int
    ah_half: int
    gamma: int
    agamma: int
    u_clamp: int
    p11: int
    ap11: int
    p12: int
    ap12: int
    p22: int
    ap22: int
    dom_x_lo: int
    dom_x_hi: int
    dom_v_lo: int
    dom_v_hi: int
    ball_x_lo: int
    ball_x_hi: int
    ball_v_lo: int
    ball_v_hi: int
    sublevel_c: int
    eta: int
    controller: _CompiledMLP
    neural_lyap: Optional[_CompiledMLP]

    @classmethod
    def from_spec(cls, spec: LyapCertSpec) -> "CompiledLyapSpec":
        p = spec.params
        q = spec.quad_lyap
        return cls(
            h=p.h,
            ah=abs(p.h),
            h_half=p.h_half,
            ah_half=abs(p.h_half),
            gamma=p.gamma,
            agamma=abs(p.gamma),
            u_clamp=p.u_clamp,
            p11=q.p11,
            ap11=abs(q.p11),
            p12=q.p12,
            ap12=abs(q.p12),
            p22=q.p22,
            ap22=abs(q.p22),
            dom_x_lo=spec.domain.x.lo,
            dom_x_hi=spec.domain.x.hi,
            dom_v_lo=spec.domain.v.lo,
            dom_v_hi=spec.domain.v.hi,
            ball_x_lo=spec.ball.x.lo,
            ball_x_hi=spec.ball.x.hi,
            ball_v_lo=spec.ball.v.lo,
            ball_v_hi=spec.ball.v.hi,
            sublevel_c=spec.sublevel_c,
            eta=spec.eta,
            controller=_CompiledMLP.from_mlp(spec.controller),
            neural_lyap=_CompiledMLP.from_mlp(spec.neural_lyap) if spec.neural_lyap is not None else None,
        )

    def eval_box_coords(self, x_lo: int, x_hi: int, v_lo: int, v_hi: int) -> Tuple[bool, bool, int, Aff2]:
        """Exact bit-for-bit equivalent of `eval_box_diagnostics_reference` using flat integer scalars."""
        return self.eval_coords_batch(((x_lo, x_hi, v_lo, v_hi),))[0]

    def eval_coords_batch(
        self, coords: Sequence[Tuple[int, int, int, int]]
    ) -> List[Tuple[bool, bool, int, Aff2]]:
        """Flat-list vectorized exact Q20 `Aff2` batch evaluator with hoisted spec locals."""
        _abs = abs
        q_mask = _Q_MASK
        q_scale = Q_SCALE
        h = self.h
        ah = self.ah
        h_half = self.h_half
        ah_half = self.ah_half
        gamma = self.gamma
        agamma = self.agamma
        u_clamp = self.u_clamp
        p11 = self.p11
        ap11 = self.ap11
        p12 = self.p12
        ap12 = self.ap12
        p22 = self.p22
        ap22 = self.ap22
        dom_x_lo = self.dom_x_lo
        dom_x_hi = self.dom_x_hi
        dom_v_lo = self.dom_v_lo
        dom_v_hi = self.dom_v_hi
        sublevel_c = self.sublevel_c
        eta = self.eta
        neg_eta = -eta
        neg_eta_m1 = -eta - 1
        ctrl = self.controller
        ctrl_fused = ctrl.fused_1h
        ctrl_out_bias = ctrl.out_bias
        nl = self.neural_lyap

        results: List[Tuple[bool, bool, int, Aff2]] = []
        append = results.append

        for x_lo, x_hi, v_lo, v_hi in coords:
            if x_lo > x_hi or v_lo > v_hi:
                append((False, False, 10**18, (0, 0, 0, 0)))
                continue

            xc = (x_lo + x_hi) >> 1
            d1 = xc - x_lo
            d2 = x_hi - xc
            rx = d1 if d1 >= d2 else d2

            vc = (v_lo + v_hi) >> 1
            d1 = vc - v_lo
            d2 = v_hi - vc
            rv = d1 if d1 >= d2 else d2

            slack = 1 + ((rx + q_mask) >> 20) + ((rv + q_mask) >> 20)

            # 1. Exact current Lyapunov V(x_aff, v_aff)
            x2_0 = (xc * xc) >> 20
            x2_x = xc << 1
            x2_e = ((rx * rx + q_mask) >> 20) + slack

            xv_0 = (xc * vc) >> 20
            xv_e = ((rx * rv + q_mask) >> 20) + slack

            v2_0 = (vc * vc) >> 20
            v2_v = vc << 1
            v2_e = ((rv * rv + q_mask) >> 20) + slack

            t1_0 = (p11 * x2_0) >> 20
            t1_x = (p11 * x2_x) >> 20
            t1_e = ((ap11 * x2_e + q_mask) >> 20) + slack

            t2_0 = ((p12 * xv_0) >> 20) << 1
            t2_x = ((p12 * vc) >> 20) << 1
            t2_v = ((p12 * xc) >> 20) << 1
            t2_e = (((ap12 * xv_e + q_mask) >> 20) + slack) << 1

            t3_0 = (p22 * v2_0) >> 20
            t3_v = (p22 * v2_v) >> 20
            t3_e = ((ap22 * v2_e + q_mask) >> 20) + slack

            vc0 = t1_0 + t2_0 + t3_0
            vcx = t1_x + t2_x
            vcv = t2_v + t3_v
            vce = t1_e + t2_e + t3_e

            if nl is not None:
                r0, rx_, rv_, re_ = _eval_compiled_mlp_initial(nl, xc, vc, rx, rv, slack)
                r0, rx_, rv_, re_ = _relu_scalar(r0, rx_, rv_, re_, rx, rv, slack)
                vc0 += r0
                vcx += rx_
                vcv += rv_
                vce += re_

            v_cur_lo = vc0 - ((_abs(vcx) * rx + _abs(vcv) * rv + q_mask) >> 20) - vce
            if sublevel_c < v_cur_lo:
                append((True, False, neg_eta_m1, (0, 0, 0, 0)))
                continue

            # 2. Exact controller MLP (inlined fused single-hidden-layer fast path)
            if ctrl_fused is not None:
                s0 = sx = sv = se = 0
                for w0, w1, aw0, aw1, b, ow, aow in ctrl_fused:
                    p0 = ((w0 * xc + w1 * vc) >> 20) + b
                    rad = (aw0 * rx + aw1 * rv + q_mask) >> 20
                    lo = p0 - rad - slack
                    if 0 <= lo:
                        s0 += ow * p0
                        sx += ow * w0
                        sv += ow * w1
                        se += aow * slack
                    else:
                        hi = p0 + rad + slack
                        if hi > 0:
                            lam = (hi << 20) // (hi - lo)
                            mu = (-(lam * lo)) >> 21
                            mu_q = mu << 20
                            r_lo = _abs(lam * lo + mu_q)
                            r_zero = _abs(mu_q)
                            r_hi = _abs((hi << 20) - (lam * hi + mu_q))
                            rmax = r_lo if r_lo >= r_zero else r_zero
                            if r_hi > rmax:
                                rmax = r_hi
                            e_tri = (rmax + q_mask) >> 20
                            s0 += ow * (((lam * p0) >> 20) + mu)
                            sx += ow * ((lam * w0) >> 20)
                            sv += ow * ((lam * w1) >> 20)
                            se += aow * (((lam * slack + q_mask) >> 20) + slack + e_tri)
                u0 = (s0 >> 20) + ctrl_out_bias
                ux = sx >> 20
                uv = sv >> 20
                ue = ((se + q_mask) >> 20) + slack
            else:
                u0, ux, uv, ue = _eval_compiled_mlp_initial(ctrl, xc, vc, rx, rv, slack)

            if u_clamp > 0:
                urad = (_abs(ux) * rx + _abs(uv) * rv + q_mask) >> 20
                if not (-u_clamp <= u0 - urad - ue and u0 + urad + ue <= u_clamp):
                    sp0, spx, spv, spe = _relu_scalar(u0 + u_clamp, ux, uv, ue, rx, rv, slack)
                    ns0, nsx, nsv, nse = _relu_scalar((u_clamp << 1) - sp0, -spx, -spv, spe, rx, rv, slack)
                    u0 = u_clamp - ns0
                    ux = -nsx
                    uv = -nsv
                    ue = nse

            # 3. Exact Strang-split ZOH Duffing step
            ma_x2 = (_abs(x2_x) * rx + q_mask) >> 20
            x3_0 = (x2_0 * xc) >> 20
            x3_x = x2_0 + ((xc * x2_x) >> 20)
            x3_e = ((_abs(xc) * x2_e + q_mask) >> 20) + (((ma_x2 + x2_e) * rx + q_mask) >> 20) + slack

            gv0_0 = (xc << 1) + 3 * x2_0 + x3_0
            gv0_x = (q_scale << 1) + 3 * x2_x + x3_x
            gv0_e = 3 * x2_e + x3_e

            hhu_0 = (h_half * u0) >> 20
            hhu_x = (h_half * ux) >> 20
            hhu_v = (h_half * uv) >> 20
            hhu_e = ((ah_half * ue + q_mask) >> 20) + slack

            vh0 = ((gamma * vc) >> 20) - ((h_half * gv0_0) >> 20) + hhu_0
            vhx = -((h_half * gv0_x) >> 20) + hhu_x
            vhv = gamma + hhu_v
            vhe = slack + (((ah_half * gv0_e + q_mask) >> 20) + slack) + hhu_e

            xn0 = xc + ((h * vh0) >> 20)
            xnx = q_scale + ((h * vhx) >> 20)
            xnv = (h * vhv) >> 20
            xne = ((ah * vhe + q_mask) >> 20) + slack

            axn0 = _abs(xn0)
            ma_xn = (_abs(xnx) * rx + _abs(xnv) * rv + q_mask) >> 20
            xn_m = ma_xn + xne
            xn2_0 = (xn0 * xn0) >> 20
            xn2_x = ((xn0 * xnx) << 1) >> 20
            xn2_v = ((xn0 * xnv) << 1) >> 20
            xn2_e = (((axn0 * xne) << 1) + q_mask >> 20) + ((xn_m * xn_m + q_mask) >> 20) + slack

            ma_xn2 = (_abs(xn2_x) * rx + _abs(xn2_v) * rv + q_mask) >> 20
            xn3_0 = (xn2_0 * xn0) >> 20
            xn3_x = (xn2_0 * xnx + xn0 * xn2_x) >> 20
            xn3_v = (xn2_0 * xnv + xn0 * xn2_v) >> 20
            xn3_e = (
                ((_abs(xn2_0) * xne + axn0 * xn2_e + q_mask) >> 20)
                + (((ma_xn2 + xn2_e) * xn_m + q_mask) >> 20)
                + slack
            )

            gv1_0 = (xn0 << 1) + 3 * xn2_0 + xn3_0
            gv1_x = (xnx << 1) + 3 * xn2_x + xn3_x
            gv1_v = (xnv << 1) + 3 * xn2_v + xn3_v
            gv1_e = (xne << 1) + 3 * xn2_e + xn3_e

            vn0 = ((gamma * vh0) >> 20) - ((h_half * gv1_0) >> 20) + hhu_0
            vnx = ((gamma * vhx) >> 20) - ((h_half * gv1_x) >> 20) + hhu_x
            vnv = ((gamma * vhv) >> 20) - ((h_half * gv1_v) >> 20) + hhu_v
            vne = (
                (((agamma * vhe + q_mask) >> 20) + slack)
                + (((ah_half * gv1_e + q_mask) >> 20) + slack)
                + hhu_e
            )

            # 4. Exact next Lyapunov V(x_next, v_next)
            avn0 = _abs(vn0)
            ma_vn = (_abs(vnx) * rx + _abs(vnv) * rv + q_mask) >> 20
            vn_m = ma_vn + vne

            xvn_0 = (xn0 * vn0) >> 20
            xvn_x = (xn0 * vnx + vn0 * xnx) >> 20
            xvn_v = (xn0 * vnv + vn0 * xnv) >> 20
            xvn_e = (
                ((axn0 * vne + avn0 * xne + q_mask) >> 20)
                + ((xn_m * vn_m + q_mask) >> 20)
                + slack
            )

            vn2_0 = (vn0 * vn0) >> 20
            vn2_x = ((vn0 * vnx) << 1) >> 20
            vn2_v = ((vn0 * vnv) << 1) >> 20
            vn2_e = (((avn0 * vne) << 1) + q_mask >> 20) + ((vn_m * vn_m + q_mask) >> 20) + slack

            n1_0 = (p11 * xn2_0) >> 20
            n1_x = (p11 * xn2_x) >> 20
            n1_v = (p11 * xn2_v) >> 20
            n1_e = ((ap11 * xn2_e + q_mask) >> 20) + slack

            n2_0 = ((p12 * xvn_0) >> 20) << 1
            n2_x = ((p12 * xvn_x) >> 20) << 1
            n2_v = ((p12 * xvn_v) >> 20) << 1
            n2_e = (((ap12 * xvn_e + q_mask) >> 20) + slack) << 1

            n3_0 = (p22 * vn2_0) >> 20
            n3_x = (p22 * vn2_x) >> 20
            n3_v = (p22 * vn2_v) >> 20
            n3_e = ((ap22 * vn2_e + q_mask) >> 20) + slack

            vn_c0 = n1_0 + n2_0 + n3_0
            vn_cx = n1_x + n2_x + n3_x
            vn_cv = n1_v + n2_v + n3_v
            vn_ce = n1_e + n2_e + n3_e

            if nl is not None:
                r0, rx_, rv_, re_ = _eval_compiled_mlp_general(
                    nl, xn0, xnx, xnv, xne, vn0, vnx, vnv, vne, rx, rv, slack
                )
                r0, rx_, rv_, re_ = _relu_scalar(r0, rx_, rv_, re_, rx, rv, slack)
                vn_c0 += r0
                vn_cx += rx_
                vn_cv += rv_
                vn_ce += re_

            dv0 = vn_c0 - vc0
            dvx = vn_cx - vcx
            dvv = vn_cv - vcv
            dve = vn_ce + vce
            dv_up = dv0 + ((_abs(dvx) * rx + _abs(dvv) * rv + q_mask) >> 20) + dve

            ok = (
                dv_up <= neg_eta
                and 0 < v_cur_lo
                and dom_x_lo <= xn0 - ma_xn - xne
                and xn0 + ma_xn + xne <= dom_x_hi
                and dom_v_lo <= vn0 - ma_vn - vne
                and vn0 + ma_vn + vne <= dom_v_hi
            )
            append((False, ok, dv_up, (dv0, dvx, dvv, dve)))
        return results

    def eval_box(self, b: QBox2) -> Tuple[bool, bool, int, Aff2]:
        return self.eval_coords_batch(((b.x.lo, b.x.hi, b.v.lo, b.v.hi),))[0]


def _eval_chunk_worker(
    args: Tuple[CompiledLyapSpec, List[Tuple[int, int, int, int]]]
) -> List[Tuple[bool, bool, int, Aff2]]:
    compiled, coords = args
    return compiled.eval_coords_batch(coords)


def eval_box_diagnostics(spec: LyapCertSpec, b: QBox2) -> Tuple[bool, bool, int, Aff2]:
    return CompiledLyapSpec.from_spec(spec).eval_coords_batch(((b.x.lo, b.x.hi, b.v.lo, b.v.hi),))[0]


def eval_boxes_batch(
    spec: LyapCertSpec,
    boxes: Sequence[QBox2],
    *,
    compiled: Optional[CompiledLyapSpec] = None,
    workers: int = 1,
    parallel_threshold: int = 256,
) -> List[Tuple[bool, bool, int, Aff2]]:
    """Vectorized flat-list batch evaluation of exact Q20 `Aff2` box diagnostics.

    Preserves 100% bit-exact parity with `eval_box_diagnostics_reference` while eliminating
    per-box spec unpacking and optionally fanning chunks across `workers` stdlib processes.
    If `compiled` is passed, the caller must ensure it matches `spec` (`CompiledLyapSpec.from_spec(spec)`);
    it is used directly without re-validating against `spec`.
    """
    n = len(boxes)
    if n == 0:
        return []
    comp = compiled if compiled is not None else CompiledLyapSpec.from_spec(spec)
    coords = [(b.x.lo, b.x.hi, b.v.lo, b.v.hi) for b in boxes]
    if workers <= 1 or n < parallel_threshold:
        return comp.eval_coords_batch(coords)

    eff_workers = min(workers, max(1, n // 64))
    if eff_workers <= 1:
        return comp.eval_coords_batch(coords)
    chunk_size = (n + eff_workers - 1) // eff_workers
    chunks = [(comp, coords[i : i + chunk_size]) for i in range(0, n, chunk_size)]
    out: List[Tuple[bool, bool, int, Aff2]] = []
    with ProcessPoolExecutor(max_workers=eff_workers) as pool:
        for part in pool.map(_eval_chunk_worker, chunks):
            out.extend(part)
    return out


def is_q4_11_int(w: int) -> bool:
    return (w % Q_WEIGHT_STEP == 0) and (-32768 * Q_WEIGHT_STEP <= w <= 32767 * Q_WEIGHT_STEP)


def is_q4_11_mlp(net: DyadicMLP) -> bool:
    if not net.hidden:
        if len(net.out_weights) not in (0, 2):
            return False
        return all(is_q4_11_int(w) for w in net.out_weights) and is_q4_11_int(net.out_bias)
    cur_dim = 2
    for l in net.hidden:
        if not l.bias or len(l.weights) != len(l.bias):
            return False
        for row in l.weights:
            if len(row) != cur_dim or not all(is_q4_11_int(w) for w in row):
                return False
        if not all(is_q4_11_int(b) for b in l.bias):
            return False
        cur_dim = len(l.bias)
    if len(net.out_weights) != cur_dim:
        return False
    return all(is_q4_11_int(w) for w in net.out_weights) and is_q4_11_int(net.out_bias)


def check_ball_in_domain(spec: LyapCertSpec) -> bool:
    q = spec.quad_lyap
    return (
        spec.domain.nonempty()
        and spec.ball.nonempty()
        and spec.ball.subset(spec.domain)
        and 0 < spec.eta
        and 0 < spec.sublevel_c
        and 0 < q.p11
        and 0 < q.p11 * q.p22 - q.p12 * q.p12
        and is_q4_11_mlp(spec.controller)
        and (spec.neural_lyap is None or is_q4_11_mlp(spec.neural_lyap))
    )


def check_ball_trap(spec: LyapCertSpec, c_trap: int = 16384) -> bool:
    """Bit-for-bit mirror of `CertTree.lean::checkBallTrap`."""
    b = spec.ball
    if not b.nonempty():
        return False
    rx = b.x.radius()
    rv = b.v.radius()
    x_aff = aff_x(b)
    v_aff = aff_v(b)
    u_raw = eval_mlp_aff(rx, rv, spec.controller, x_aff, v_aff)
    u_aff = aff_clamp(rx, rv, spec.params.u_clamp, u_raw) if spec.params.u_clamp > 0 else u_raw
    x_next, v_next = duffing_zoh_step_aff(rx, rv, spec.params, x_aff, v_aff, u_aff)
    v_cur = eval_hybrid_lyap_aff(rx, rv, spec.quad_lyap, spec.neural_lyap, x_aff, v_aff)
    v_nxt = eval_hybrid_lyap_aff(rx, rv, spec.quad_lyap, spec.neural_lyap, x_next, v_next)
    x_next_lo = aff_lower(rx, rv, x_next)
    x_next_hi = aff_upper(rx, rv, x_next)
    v_next_lo = aff_lower(rx, rv, v_next)
    v_next_hi = aff_upper(rx, rv, v_next)
    return (
        c_trap <= spec.sublevel_c
        and aff_upper(rx, rv, v_cur) <= c_trap
        and aff_upper(rx, rv, v_nxt) <= c_trap
        and spec.domain.x.lo <= x_next_lo
        and x_next_hi <= spec.domain.x.hi
        and spec.domain.v.lo <= v_next_lo
        and v_next_hi <= spec.domain.v.hi
    )


def follow_path(b: QBox2, path: List[Tuple[str, int]]) -> Optional[QBox2]:
    """Bit-for-bit mirror of `CertTree.lean::followPath`."""
    cur = b
    for step, mid in path:
        if step == "xLeft":
            if not (cur.x.lo <= mid <= cur.x.hi):
                return None
            cur = QBox2(QBox1(cur.x.lo, mid), cur.v)
        elif step == "xRight":
            if not (cur.x.lo <= mid <= cur.x.hi):
                return None
            cur = QBox2(QBox1(mid, cur.x.hi), cur.v)
        elif step == "vLeft":
            if not (cur.v.lo <= mid <= cur.v.hi):
                return None
            cur = QBox2(cur.x, QBox1(cur.v.lo, mid))
        elif step == "vRight":
            if not (cur.v.lo <= mid <= cur.v.hi):
                return None
            cur = QBox2(cur.x, QBox1(mid, cur.v.hi))
        else:
            return None
    return cur


def check_leaf_path(spec: LyapCertSpec, path: List[Tuple[str, int]]) -> bool:
    """Bit-for-bit mirror of `CertTree.lean::checkLeafPath`."""
    leaf_box = follow_path(spec.domain, path)
    if leaf_box is None:
        return False
    _, ok, _, _ = eval_box_diagnostics(spec, leaf_box)
    return ok


class TreeNode:
    def __init__(self, kind: str, box: QBox2, mid: int = 0, left=None, right=None):
        self.kind = kind
        self.box = box
        self.mid = mid
        self.left: Optional["TreeNode"] = left
        self.right: Optional["TreeNode"] = right

    def leaf_count(self) -> int:
        if self.kind in ("splitX", "splitV"):
            return self.left.leaf_count() + self.right.leaf_count()
        return 1

    def depth(self) -> int:
        if self.kind in ("splitX", "splitV"):
            return 1 + max(self.left.depth(), self.right.depth())
        return 0

    def counts_by_kind(self) -> dict:
        if self.kind in ("splitX", "splitV"):
            a = self.left.counts_by_kind()
            b = self.right.counts_by_kind()
            for k, v in b.items():
                a[k] = a.get(k, 0) + v
            return a
        return {self.kind: 1}


def boxes_overlap_strict(a: QBox2, b: QBox2) -> bool:
    return a.x.lo < b.x.hi and b.x.lo < a.x.hi and a.v.lo < b.v.hi and b.v.lo < a.v.hi


def choose_split(
    spec: LyapCertSpec, b: QBox2, dv: Aff2, *, heuristic: str = "default"
) -> Tuple[str, int]:
    ball = spec.ball
    if boxes_overlap_strict(b, ball):
        candidates = []
        if b.x.lo < ball.x.lo < b.x.hi:
            candidates.append((b.x.hi - b.x.lo, "splitX", ball.x.lo))
        if b.x.lo < ball.x.hi < b.x.hi:
            candidates.append((b.x.hi - b.x.lo, "splitX", ball.x.hi))
        if b.v.lo < ball.v.lo < b.v.hi:
            candidates.append((b.v.hi - b.v.lo, "splitV", ball.v.lo))
        if b.v.lo < ball.v.hi < b.v.hi:
            candidates.append((b.v.hi - b.v.lo, "splitV", ball.v.hi))
        if candidates:
            candidates.sort(key=lambda t: -t[0])
            return candidates[0][1], candidates[0][2]
    wx = b.x.hi - b.x.lo
    wv = b.v.hi - b.v.lo
    if heuristic == "sensitivity":
        # Prioritize axis contributing larger exact linear uncertainty |dv_axis| * width
        sx = wx * (abs(dv[1]) + (Q_SCALE >> 4))
        sv = wv * (abs(dv[2]) + (Q_SCALE >> 4))
        if sx >= sv:
            return "splitX", (b.x.lo + b.x.hi) >> 1
        return "splitV", (b.v.lo + b.v.hi) >> 1
    if heuristic != "default":
        raise ValueError(f"Unsupported split_heuristic={heuristic!r}; expected 'default' or 'sensitivity'")
    sx = wx * (1 + abs(dv[1]) // (Q_SCALE // 4 + 1))
    sv = wv * (1 + abs(dv[2]) // (Q_SCALE // 4 + 1))
    if wx > 2 * wv:
        return "splitX", (b.x.lo + b.x.hi) >> 1
    if wv > 2 * wx:
        return "splitV", (b.v.lo + b.v.hi) >> 1
    if sx >= sv:
        return "splitX", (b.x.lo + b.x.hi) >> 1
    return "splitV", (b.v.lo + b.v.hi) >> 1


def build_cert_tree(
    spec: LyapCertSpec,
    max_leaves: int = 4096,
    min_width: int = 128,
    *,
    batch_size: int = 1,
    workers: int = 1,
    split_heuristic: str = "default",
) -> Tuple[bool, TreeNode, List[Tuple[int, QBox2]]]:
    """Adaptive ball-aligned CT-BaB certificate builder using compiled flat-scalar evaluation.

    With default `batch_size=1, split_heuristic="default"`, produces the bit-for-bit identical
    partition tree as the unoptimized Lean-mirror reference while running several times faster.
    Setting `batch_size > 1` pops up to `min(batch_size, max_leaves - leaves)` worst frontier
    boxes per round and evaluates all `2 * k` children in one flat-list batch (and across
    `workers` processes when `workers > 1`).
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")

    compiled = CompiledLyapSpec.from_spec(spec)
    eval_batch = compiled.eval_coords_batch
    ball_x_lo = compiled.ball_x_lo
    ball_x_hi = compiled.ball_x_hi
    ball_v_lo = compiled.ball_v_lo
    ball_v_hi = compiled.ball_v_hi

    root = TreeNode("open", spec.domain)
    open_heap: List[Tuple[int, int, TreeNode, Aff2]] = []
    counter = 0
    leaves = 1

    def enqueue_from_diag(node: TreeNode, outside: bool, dec_ok: bool, dv_up: int, dv_aff: Aff2) -> None:
        nonlocal counter
        if outside:
            node.kind = "outsideSublevel"
            return
        if dec_ok:
            node.kind = "decrease"
            return
        node.kind = "open"
        counter += 1
        heapq.heappush(open_heap, (-dv_up, counter, node, dv_aff))

    rb0 = root.box
    if (
        rb0.x.lo <= rb0.x.hi
        and rb0.v.lo <= rb0.v.hi
        and ball_x_lo <= rb0.x.lo
        and rb0.x.hi <= ball_x_hi
        and ball_v_lo <= rb0.v.lo
        and rb0.v.hi <= ball_v_hi
    ):
        root.kind = "insideBall"
    else:
        outside, dec_ok, dv_up, dv_aff = eval_batch(((rb0.x.lo, rb0.x.hi, rb0.v.lo, rb0.v.hi),))[0]
        enqueue_from_diag(root, outside, dec_ok, dv_up, dv_aff)

    unsplit_failures: List[Tuple[int, QBox2]] = []

    if batch_size == 1 and workers == 1:
        while open_heap and leaves < max_leaves:
            neg_dv, _, node, dv_aff = heapq.heappop(open_heap)
            b = node.box
            if (b.x.hi - b.x.lo) <= min_width and (b.v.hi - b.v.lo) <= min_width:
                unsplit_failures.append((-neg_dv, b))
                continue
            axis, mid = choose_split(spec, b, dv_aff, heuristic=split_heuristic)
            if axis == "splitX":
                if not (b.x.lo < mid < b.x.hi):
                    mid = (b.x.lo + b.x.hi) >> 1
                left_b = QBox2(QBox1(b.x.lo, mid), b.v)
                right_b = QBox2(QBox1(mid, b.x.hi), b.v)
            else:
                if not (b.v.lo < mid < b.v.hi):
                    mid = (b.v.lo + b.v.hi) >> 1
                left_b = QBox2(b.x, QBox1(b.v.lo, mid))
                right_b = QBox2(b.x, QBox1(mid, b.v.hi))
            node.kind = axis
            node.mid = mid
            left_n = TreeNode("open", left_b)
            right_n = TreeNode("open", right_b)
            node.left = left_n
            node.right = right_n
            leaves += 1
            to_eval_nodes: List[TreeNode] = []
            to_eval_coords: List[Tuple[int, int, int, int]] = []
            for child in (left_n, right_n):
                cb = child.box
                xl, xh, vl, vh = cb.x.lo, cb.x.hi, cb.v.lo, cb.v.hi
                if xl <= xh and vl <= vh and ball_x_lo <= xl and xh <= ball_x_hi and ball_v_lo <= vl and vh <= ball_v_hi:
                    child.kind = "insideBall"
                else:
                    to_eval_nodes.append(child)
                    to_eval_coords.append((xl, xh, vl, vh))
            if to_eval_coords:
                for child, (outside, dec_ok, dv_up, dv_aff) in zip(to_eval_nodes, eval_batch(to_eval_coords)):
                    enqueue_from_diag(child, outside, dec_ok, dv_up, dv_aff)
    else:
        while open_heap and leaves < max_leaves:
            budget = min(batch_size, max_leaves - leaves)
            pending_nodes: List[TreeNode] = []
            pending_boxes: List[QBox2] = []
            pending_coords: List[Tuple[int, int, int, int]] = []
            split_count = 0
            while open_heap and split_count < budget:
                neg_dv, _, node, dv_aff = heapq.heappop(open_heap)
                b = node.box
                if (b.x.hi - b.x.lo) <= min_width and (b.v.hi - b.v.lo) <= min_width:
                    unsplit_failures.append((-neg_dv, b))
                    continue
                axis, mid = choose_split(spec, b, dv_aff, heuristic=split_heuristic)
                if axis == "splitX":
                    if not (b.x.lo < mid < b.x.hi):
                        mid = (b.x.lo + b.x.hi) >> 1
                    left_b = QBox2(QBox1(b.x.lo, mid), b.v)
                    right_b = QBox2(QBox1(mid, b.x.hi), b.v)
                else:
                    if not (b.v.lo < mid < b.v.hi):
                        mid = (b.v.lo + b.v.hi) >> 1
                    left_b = QBox2(b.x, QBox1(b.v.lo, mid))
                    right_b = QBox2(b.x, QBox1(mid, b.v.hi))
                node.kind = axis
                node.mid = mid
                left_n = TreeNode("open", left_b)
                right_n = TreeNode("open", right_b)
                node.left = left_n
                node.right = right_n
                leaves += 1
                split_count += 1
                for child in (left_n, right_n):
                    cb = child.box
                    xl, xh, vl, vh = cb.x.lo, cb.x.hi, cb.v.lo, cb.v.hi
                    if xl <= xh and vl <= vh and ball_x_lo <= xl and xh <= ball_x_hi and ball_v_lo <= vl and vh <= ball_v_hi:
                        child.kind = "insideBall"
                    else:
                        pending_nodes.append(child)
                        pending_boxes.append(cb)
                        pending_coords.append((xl, xh, vl, vh))
            if pending_coords:
                if workers <= 1:
                    diags = eval_batch(pending_coords)
                else:
                    diags = eval_boxes_batch(spec, pending_boxes, compiled=compiled, workers=workers)
                for child, (outside, dec_ok, dv_up, dv_aff) in zip(pending_nodes, diags):
                    enqueue_from_diag(child, outside, dec_ok, dv_up, dv_aff)

    for neg_dv, _, node, _ in open_heap:
        unsplit_failures.append((-neg_dv, node.box))
    unsplit_failures.sort(key=lambda t: -t[0])
    verified = len(unsplit_failures) == 0 and leaves <= max_leaves
    return verified, root, unsplit_failures


def verify_tree_exact(
    spec: LyapCertSpec, b: QBox2, node: TreeNode, *, workers: int = 1
) -> bool:
    """Iterative compiled exact verifier mirroring `CertTree.lean::checkCertTree` bit-for-bit."""
    compiled = CompiledLyapSpec.from_spec(spec)
    eval_batch = compiled.eval_coords_batch
    ball_x_lo = compiled.ball_x_lo
    ball_x_hi = compiled.ball_x_hi
    ball_v_lo = compiled.ball_v_lo
    ball_v_hi = compiled.ball_v_hi

    stack: List[Tuple[int, int, int, int, TreeNode]] = [(b.x.lo, b.x.hi, b.v.lo, b.v.hi, node)]
    if workers <= 1:
        chunk_kinds: List[str] = []
        chunk_coords: List[Tuple[int, int, int, int]] = []
        while stack:
            xl, xh, vl, vh, cur = stack.pop()
            k = cur.kind
            if k == "insideBall":
                if not (xl <= xh and vl <= vh and ball_x_lo <= xl and xh <= ball_x_hi and ball_v_lo <= vl and vh <= ball_v_hi):
                    return False
            elif k == "outsideSublevel" or k == "decrease":
                chunk_kinds.append(k)
                chunk_coords.append((xl, xh, vl, vh))
                if len(chunk_coords) >= 64:
                    for ck, (out, ok, _, _) in zip(chunk_kinds, eval_batch(chunk_coords)):
                        if (ck == "outsideSublevel" and not out) or (ck == "decrease" and not ok):
                            return False
                    chunk_kinds.clear()
                    chunk_coords.clear()
            elif k == "splitX":
                m = cur.mid
                if cur.left is None or cur.right is None or not (xl <= m <= xh):
                    return False
                stack.append((m, xh, vl, vh, cur.right))
                stack.append((xl, m, vl, vh, cur.left))
            elif k == "splitV":
                m = cur.mid
                if cur.left is None or cur.right is None or not (vl <= m <= vh):
                    return False
                stack.append((xl, xh, m, vh, cur.right))
                stack.append((xl, xh, vl, m, cur.left))
            else:
                return False
        if chunk_coords:
            for ck, (out, ok, _, _) in zip(chunk_kinds, eval_batch(chunk_coords)):
                if (ck == "outsideSublevel" and not out) or (ck == "decrease" and not ok):
                    return False
        return True

    # Batched multi-worker leaf verification
    leaf_kinds: List[str] = []
    leaf_boxes: List[QBox2] = []
    while stack:
        xl, xh, vl, vh, cur = stack.pop()
        k = cur.kind
        if k == "insideBall":
            if not (xl <= xh and vl <= vh and ball_x_lo <= xl and xh <= ball_x_hi and ball_v_lo <= vl and vh <= ball_v_hi):
                return False
        elif k in ("outsideSublevel", "decrease"):
            leaf_kinds.append(k)
            leaf_boxes.append(QBox2(QBox1(xl, xh), QBox1(vl, vh)))
        elif k == "splitX":
            m = cur.mid
            if cur.left is None or cur.right is None or not (xl <= m <= xh):
                return False
            stack.append((m, xh, vl, vh, cur.right))
            stack.append((xl, m, vl, vh, cur.left))
        elif k == "splitV":
            m = cur.mid
            if cur.left is None or cur.right is None or not (vl <= m <= vh):
                return False
            stack.append((xl, xh, m, vh, cur.right))
            stack.append((xl, xh, vl, m, cur.left))
        else:
            return False
    diags = eval_boxes_batch(spec, leaf_boxes, compiled=compiled, workers=workers)
    for k, (out, ok, _, _) in zip(leaf_kinds, diags):
        if k == "outsideSublevel" and not out:
            return False
        if k == "decrease" and not ok:
            return False
    return True


def spec_to_canonical_json(spec: LyapCertSpec) -> str:
    return json.dumps(asdict(spec), sort_keys=True, separators=(",", ":"))


def spec_sha256(spec: LyapCertSpec) -> str:
    return hashlib.sha256(spec_to_canonical_json(spec).encode("utf-8")).hexdigest()


def tree_to_dict(node: TreeNode) -> dict:
    if node.kind in ("splitX", "splitV"):
        return {
            "kind": node.kind,
            "mid": node.mid,
            "left": tree_to_dict(node.left),
            "right": tree_to_dict(node.right),
        }
    return {"kind": node.kind}


def spec_from_dict(d: dict) -> LyapCertSpec:
    nl = d.get("neural_lyap")
    nl_obj = (
        DyadicMLP(
            hidden=[DyadicLayer(**l) for l in nl["hidden"]],
            out_weights=list(nl["out_weights"]),
            out_bias=nl["out_bias"],
        )
        if nl is not None
        else None
    )
    return LyapCertSpec(
        params=DuffingZOHParams(**d["params"]),
        controller=DyadicMLP(
            hidden=[DyadicLayer(**l) for l in d["controller"]["hidden"]],
            out_weights=list(d["controller"]["out_weights"]),
            out_bias=d["controller"]["out_bias"],
        ),
        quad_lyap=QuadLyap(**d["quad_lyap"]),
        neural_lyap=nl_obj,
        domain=QBox2(QBox1(**d["domain"]["x"]), QBox1(**d["domain"]["v"])),
        ball=QBox2(QBox1(**d["ball"]["x"]), QBox1(**d["ball"]["v"])),
        sublevel_c=d["sublevel_c"],
        eta=d["eta"],
    )


def tree_from_dict(td: dict, box: QBox2) -> TreeNode:
    k = td["kind"]
    if k == "splitX":
        m = td["mid"]
        lb = QBox2(QBox1(box.x.lo, m), box.v)
        rb = QBox2(QBox1(m, box.x.hi), box.v)
        return TreeNode("splitX", box, m, tree_from_dict(td["left"], lb), tree_from_dict(td["right"], rb))
    if k == "splitV":
        m = td["mid"]
        lb = QBox2(box.x, QBox1(box.v.lo, m))
        rb = QBox2(box.x, QBox1(m, box.v.hi))
        return TreeNode("splitV", box, m, tree_from_dict(td["left"], lb), tree_from_dict(td["right"], rb))
    return TreeNode(k, box)


def test_passive_baseline_fails(spec: LyapCertSpec) -> dict:
    zero_ctrl = DyadicMLP(hidden=[], out_weights=[], out_bias=0)
    passive_spec = copy.deepcopy(spec)
    passive_spec.controller = zero_ctrl
    ok, _, failures = build_cert_tree(passive_spec, max_leaves=4096, min_width=256)
    return {
        "passive_verified": ok,
        "passive_open_failures": len(failures),
        "passive_worst_dv": to_real(failures[0][0]) if failures else None,
    }


def check_nonlinear_relu_activity(spec: LyapCertSpec) -> dict:
    if not spec.controller.hidden:
        return {
            "width": 0,
            "switching_neurons_in_basin": 0,
            "always_on": 0,
            "always_off": 0,
            "u_min": to_real(spec.controller.out_bias),
            "u_max": to_real(spec.controller.out_bias),
        }
    total_neurons = sum(len(l.bias) for l in spec.controller.hidden)
    pos_hits = [0] * total_neurons
    neg_hits = [0] * total_neurons
    u_vals = []
    dx_span = spec.domain.x.hi - spec.domain.x.lo
    dv_span = spec.domain.v.hi - spec.domain.v.lo
    for ix in range(-20, 21):
        x = spec.domain.x.lo + (dx_span * (ix + 20)) // 40
        for iv in range(-20, 21):
            v = spec.domain.v.lo + (dv_span * (iv + 20)) // 40
            xr, vr = to_real(x), to_real(v)
            vv = (
                to_real(spec.quad_lyap.p11) * xr * xr
                + 2.0 * to_real(spec.quad_lyap.p12) * xr * vr
                + to_real(spec.quad_lyap.p22) * vr * vr
            )
            if vv > to_real(spec.sublevel_c):
                continue
            if spec.ball.x.lo <= x <= spec.ball.x.hi and spec.ball.v.lo <= v <= spec.ball.v.hi:
                continue
            cur = [xr, vr]
            offset = 0
            for layer in spec.controller.hidden:
                nxt = []
                for j, (row, b) in enumerate(zip(layer.weights, layer.bias)):
                    pre = sum(to_real(w) * inp for w, inp in zip(row, cur)) + to_real(b)
                    if pre > 1e-6:
                        pos_hits[offset + j] += 1
                    elif pre < -1e-6:
                        neg_hits[offset + j] += 1
                    nxt.append(max(0.0, pre))
                offset += len(layer.bias)
                cur = nxt
            u = sum(to_real(w) * h for w, h in zip(spec.controller.out_weights, cur)) + to_real(
                spec.controller.out_bias
            )
            u_vals.append(u)
    switching = sum(1 for p, n in zip(pos_hits, neg_hits) if p > 0 and n > 0)
    always_on = sum(1 for p, n in zip(pos_hits, neg_hits) if p > 0 and n == 0)
    always_off = sum(1 for p, n in zip(pos_hits, neg_hits) if p == 0 and n > 0)
    return {
        "width": total_neurons,
        "switching_neurons_in_basin": switching,
        "always_on": always_on,
        "always_off": always_off,
        "u_min": min(u_vals) if u_vals else 0.0,
        "u_max": max(u_vals) if u_vals else 0.0,
    }


def tighten_eta_and_audit(spec: LyapCertSpec, tree: TreeNode) -> dict:
    """Tighten eta to exact max(-dv_upper) over all decrease leaves and test 1-LSB tamper."""
    compiled = CompiledLyapSpec.from_spec(spec)
    dec_entries: List[Tuple[List[Tuple[str, int]], QBox2]] = []
    dec_coords: List[Tuple[int, int, int, int]] = []

    def walk(n: TreeNode, path: List[Tuple[str, int]]):
        if n.kind == "decrease":
            b = n.box
            dec_entries.append((list(path), b))
            dec_coords.append((b.x.lo, b.x.hi, b.v.lo, b.v.hi))
        elif n.kind == "splitX":
            walk(n.left, path + [("xLeft", n.mid)])
            walk(n.right, path + [("xRight", n.mid)])
        elif n.kind == "splitV":
            walk(n.left, path + [("vLeft", n.mid)])
            walk(n.right, path + [("vRight", n.mid)])

    walk(tree, [])
    tightest = None
    for (path, b), (_, ok, dv_up, _) in zip(dec_entries, compiled.eval_coords_batch(dec_coords)):
        if not ok:
            raise ValueError("Leaf failed checkDecreaseBox during tightening")
        if tightest is None or dv_up > tightest[0]:
            tightest = (dv_up, path, b)
    assert tightest is not None
    max_dv_up, tight_path, tight_box = tightest
    spec.eta = -max_dv_up
    assert verify_tree_exact(spec, spec.domain, tree)

    rej_out = []
    for i in range(len(spec.controller.out_weights)):
        for dlt in (Q_WEIGHT_STEP, -Q_WEIGHT_STEP):
            t = copy.deepcopy(spec)
            t.controller.out_weights[i] += dlt
            if not verify_tree_exact(t, t.domain, tree):
                rej_out.append((i, dlt))
    t_bp = copy.deepcopy(spec)
    t_bp.controller.out_bias += Q_WEIGHT_STEP
    t_bm = copy.deepcopy(spec)
    t_bm.controller.out_bias -= Q_WEIGHT_STEP
    return {
        "eta_q20": spec.eta,
        "eta": to_real(spec.eta),
        "tightest_path": tight_path,
        "tightest_box": asdict(tight_box),
        "rejected_1lsb_out_weights": len(rej_out),
        "total_1lsb_out_weight_probes": 2 * len(spec.controller.out_weights),
        "bias_1lsb_plus_rejected": not verify_tree_exact(t_bp, t_bp.domain, tree),
        "bias_1lsb_minus_rejected": not verify_tree_exact(t_bm, t_bm.domain, tree),
    }
