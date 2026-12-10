"""Bit-for-bit Python mirror of PhysProof.Targets.NeuralControl.KernelReplay.{Dyadic,MLP,CertTree}.

Pure Python stdlib (zero PyTorch dependency). Implements exact `2^20`-scaled outward-rounded
`Aff2` affine arithmetic with strict Q4.11 (`1/2048`) neural weights, fused `affDot`, exact
3-vertex `affReLU`, forced dissipative Strang-split ZOH Duffing dynamics, ball-aligned adaptive
BSP `CertTree` construction, passive `u = 0` failure tests, and 1-LSB perturbation checks.
"""
from __future__ import annotations

import copy
import hashlib
import heapq
import json
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

Q_SCALE = 1048576       # 2^20 internal Aff2 resolution (matches Dyadic.lean)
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
        return ediv_floor(self.lo + self.hi, 2)

    def radius(self) -> int:
        c = self.center()
        return max(c - self.lo, self.hi - c)

    def subset(self, other: "QBox1") -> bool:
        return other.lo <= self.lo and self.hi <= other.hi


@dataclass(frozen=True)
class QBox2:
    x: QBox1
    v: QBox1

    def nonempty(self) -> bool:
        return self.x.nonempty() and self.v.nonempty()

    def subset(self, other: "QBox2") -> bool:
        return self.x.subset(other.x) and self.v.subset(other.v)


Aff2 = Tuple[int, int, int, int]


def aff_const(c: int) -> Aff2:
    return (c, 0, 0, 0)


def aff_x(b: QBox2) -> Aff2:
    return (b.x.center(), Q_SCALE, 0, 0)


def aff_v(b: QBox2) -> Aff2:
    return (b.v.center(), 0, Q_SCALE, 0)


def aff_add(a: Aff2, b: Aff2) -> Aff2:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3])


def aff_sub(a: Aff2, b: Aff2) -> Aff2:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] + b[3])


def aff_add_const(a: Aff2, k: int) -> Aff2:
    return (a[0] + k, a[1], a[2], a[3])


def aff_lin_radius(rx: int, rv: int, a: Aff2) -> int:
    return (iabs(a[1]) * rx + iabs(a[2]) * rv + Q_SCALE - 1) // Q_SCALE


def aff_lower(rx: int, rv: int, a: Aff2) -> int:
    return a[0] - aff_lin_radius(rx, rv, a) - a[3]


def aff_upper(rx: int, rv: int, a: Aff2) -> int:
    return a[0] + aff_lin_radius(rx, rv, a) + a[3]


def aff_rounding_slack(rx: int, rv: int) -> int:
    return 1 + (rx + Q_SCALE - 1) // Q_SCALE + (rv + Q_SCALE - 1) // Q_SCALE


def aff_scale(rx: int, rv: int, k: int, a: Aff2) -> Aff2:
    return (
        (k * a[0]) // Q_SCALE,
        (k * a[1]) // Q_SCALE,
        (k * a[2]) // Q_SCALE,
        (iabs(k) * a[3] + Q_SCALE - 1) // Q_SCALE + aff_rounding_slack(rx, rv),
    )


def aff_scale_int(k: int, a: Aff2) -> Aff2:
    return (k * a[0], k * a[1], k * a[2], iabs(k) * a[3])


def aff_mul(rx: int, rv: int, a: Aff2, b: Aff2) -> Aff2:
    c0 = (a[0] * b[0]) // Q_SCALE
    cx = (a[0] * b[1] + b[0] * a[1]) // Q_SCALE
    cv = (a[0] * b[2] + b[0] * a[2]) // Q_SCALE
    ma = aff_lin_radius(rx, rv, a)
    mb = aff_lin_radius(rx, rv, b)
    e1 = (iabs(a[0]) * b[3] + iabs(b[0]) * a[3] + Q_SCALE - 1) // Q_SCALE
    e2 = ((ma + a[3]) * (mb + b[3]) + Q_SCALE - 1) // Q_SCALE
    return (c0, cx, cv, e1 + e2 + aff_rounding_slack(rx, rv))


def aff_sq(rx: int, rv: int, a: Aff2) -> Aff2:
    return aff_mul(rx, rv, a, a)


def aff_relu(rx: int, rv: int, a: Aff2) -> Aff2:
    lo = aff_lower(rx, rv, a)
    hi = aff_upper(rx, rv, a)
    if 0 <= lo:
        return a
    if hi <= 0:
        return (0, 0, 0, 0)
    denom = hi - lo
    lam = (hi * Q_SCALE) // denom
    mu = (-(lam * lo)) // (2 * Q_SCALE)
    r_lo = iabs(lam * lo + Q_SCALE * mu)
    r_zero = iabs(Q_SCALE * mu)
    r_hi = iabs(Q_SCALE * hi - (lam * hi + Q_SCALE * mu))
    e_tri = (max(r_lo, r_zero, r_hi) + Q_SCALE - 1) // Q_SCALE
    s = aff_scale(rx, rv, lam, a)
    return (s[0] + mu, s[1], s[2], s[3] + e_tri)


def aff_dot(rx: int, rv: int, ws: List[int], xs: List[Aff2]) -> Aff2:
    s0 = sx = sv = serr = 0
    for w, a in zip(ws, xs):
        s0 += w * a[0]
        sx += w * a[1]
        sv += w * a[2]
        serr += iabs(w) * a[3]
    return (
        s0 // Q_SCALE,
        sx // Q_SCALE,
        sv // Q_SCALE,
        (serr + Q_SCALE - 1) // Q_SCALE + aff_rounding_slack(rx, rv),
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


def eval_box_diagnostics(spec: LyapCertSpec, b: QBox2) -> Tuple[bool, bool, int, Aff2]:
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


def choose_split(spec: LyapCertSpec, b: QBox2, dv: Aff2) -> Tuple[str, int]:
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
    sx = wx * (1 + iabs(dv[1]) // (Q_SCALE // 4 + 1))
    sv = wv * (1 + iabs(dv[2]) // (Q_SCALE // 4 + 1))
    if wx > 2 * wv:
        return "splitX", (b.x.lo + b.x.hi) // 2
    if wv > 2 * wx:
        return "splitV", (b.v.lo + b.v.hi) // 2
    if sx >= sv:
        return "splitX", (b.x.lo + b.x.hi) // 2
    return "splitV", (b.v.lo + b.v.hi) // 2


def build_cert_tree(
    spec: LyapCertSpec, max_leaves: int = 4096, min_width: int = 128
) -> Tuple[bool, TreeNode, List[Tuple[int, QBox2]]]:
    root = TreeNode("open", spec.domain)
    open_heap: List[Tuple[int, int, TreeNode, Aff2]] = []
    counter = 0
    leaves = 1

    def classify_and_enqueue(node: TreeNode):
        nonlocal counter
        b = node.box
        if b.nonempty() and b.subset(spec.ball):
            node.kind = "insideBall"
            return
        outside, dec_ok, dv_up, dv_aff = eval_box_diagnostics(spec, b)
        if outside:
            node.kind = "outsideSublevel"
            return
        if dec_ok:
            node.kind = "decrease"
            return
        node.kind = "open"
        counter += 1
        heapq.heappush(open_heap, (-dv_up, counter, node, dv_aff))

    classify_and_enqueue(root)
    unsplit_failures: List[Tuple[int, QBox2]] = []

    while open_heap and leaves < max_leaves:
        neg_dv, _, node, dv_aff = heapq.heappop(open_heap)
        b = node.box
        if (b.x.hi - b.x.lo) <= min_width and (b.v.hi - b.v.lo) <= min_width:
            unsplit_failures.append((-neg_dv, b))
            continue
        axis, mid = choose_split(spec, b, dv_aff)
        if axis == "splitX":
            if not (b.x.lo < mid < b.x.hi):
                mid = (b.x.lo + b.x.hi) // 2
            left_b = QBox2(QBox1(b.x.lo, mid), b.v)
            right_b = QBox2(QBox1(mid, b.x.hi), b.v)
        else:
            if not (b.v.lo < mid < b.v.hi):
                mid = (b.v.lo + b.v.hi) // 2
            left_b = QBox2(b.x, QBox1(b.v.lo, mid))
            right_b = QBox2(b.x, QBox1(mid, b.v.hi))
        node.kind = axis
        node.mid = mid
        node.left = TreeNode("open", left_b)
        node.right = TreeNode("open", right_b)
        leaves += 1
        classify_and_enqueue(node.left)
        classify_and_enqueue(node.right)

    for neg_dv, _, node, _ in open_heap:
        unsplit_failures.append((-neg_dv, node.box))
    unsplit_failures.sort(key=lambda t: -t[0])
    verified = len(unsplit_failures) == 0 and leaves <= max_leaves
    return verified, root, unsplit_failures


def verify_tree_exact(spec: LyapCertSpec, b: QBox2, node: TreeNode) -> bool:
    if node.kind == "insideBall":
        return b.nonempty() and b.subset(spec.ball)
    if node.kind == "outsideSublevel":
        out, _, _, _ = eval_box_diagnostics(spec, b)
        return out
    if node.kind == "decrease":
        _, ok, _, _ = eval_box_diagnostics(spec, b)
        return ok
    if node.kind == "splitX":
        return (
            b.x.lo <= node.mid <= b.x.hi
            and verify_tree_exact(spec, QBox2(QBox1(b.x.lo, node.mid), b.v), node.left)
            and verify_tree_exact(spec, QBox2(QBox1(node.mid, b.x.hi), b.v), node.right)
        )
    if node.kind == "splitV":
        return (
            b.v.lo <= node.mid <= b.v.hi
            and verify_tree_exact(spec, QBox2(b.x, QBox1(b.v.lo, node.mid)), node.left)
            and verify_tree_exact(spec, QBox2(b.x, QBox1(node.mid, b.v.hi)), node.right)
        )
    return False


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
    tightest = None

    def walk(n: TreeNode, path: List[Tuple[str, int]]):
        nonlocal tightest
        if n.kind == "decrease":
            _, ok, dv_up, _ = eval_box_diagnostics(spec, n.box)
            if not ok:
                raise ValueError("Leaf failed checkDecreaseBox during tightening")
            if tightest is None or dv_up > tightest[0]:
                tightest = (dv_up, list(path), n.box)
        elif n.kind == "splitX":
            walk(n.left, path + [("xLeft", n.mid)])
            walk(n.right, path + [("xRight", n.mid)])
        elif n.kind == "splitV":
            walk(n.left, path + [("vLeft", n.mid)])
            walk(n.right, path + [("vRight", n.mid)])

    walk(tree, [])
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
