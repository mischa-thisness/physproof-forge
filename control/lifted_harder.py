#!/usr/bin/env python3
r"""Harder closed-loop control conditions, linear baselines & larger ReLU networks (stdlib core).

Pure Python >= 3.10 standard library at import time (`KERNEL_AUTHORITY == 0`, zero third-party
dependencies required). Optional `[gpu]` (`torch>=2.2`, strict FP64 on A100/H100) accelerates
training of 32+ ReLU controllers and batched linear-vs-neural sweeps.

Covers all four GPU-2 priorities while leaving `Lifted.safe_of_check` as the sole kernel judge:
  1. Exact CartPole closed-loop circuit matching `forge/cic0/lean/CartPoleClosedLoop.lean`
     (`rho = 31/32, c = 107374, eps = 1073, |d_u| <= 1/1024`, explicit 2-ReLU clamp) plus
     apples-to-apples comparison against the best linear controller.
  2. Measurement error (`|e_i| <= delta_i` adversarial sensor noise at every step) and exact
     1-step actuation delay (via state augmentation `(s_k, u_buf_k)` with delay-adapted energy
     matrix `P_aug`) across all six plants.
  3. Unknown physical mass and length within an interval range (`CartPole` with correlated
     `(\alpha, \beta, \gamma)` exact enclosure of `(M, m, l)` box; `Quadrotor6D` with uncertain
     mass `m` and arm length `l`), outward-rounded to exact dyadic `Op.inp` intervals.
  4. Larger genuinely nonlinear regions and networks with 32+ ReLU units, with exact nonlinear
     fraction diagnostics and honest comparisons against the best linear controller.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from fractions import Fraction
from operator import mul as _mul
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from control.lifted_certificate import Circuit, Lin, LiftedSystem, lyapunov, next_state, run_circuit
from control.lifted_sdp import Mat, Vec, cholesky, dot as fdot, matmul, spd_inverse
from control.lifted_systems import (
    PLANTS,
    Q20,
    STATES,
    Floats,
    bounded_state,
    dot as lin_dot,
    load_networks,
    relu_network,
    squared_reach,
    within,
)
from control.lifted_train import (
    RECIPES,
    Sampler,
    WEIGHT_STEP,
    decrease_matrix,
    linearise,
    transpose,
)
from control.polytope_crown_6d import MLPNQ411, load_certified_system
from control.polytope_crown_nd import load_certified_cartpole4d

KERNEL_AUTHORITY = 0
Q_SCALE = Q20

# Nominal physical constants of CartPole matching control/polytope_crown_nd.py::CartPoleZOHParams
CARTPOLE_NOMINAL_PHYSICS: Dict[str, float] = {
    "M": 1.0,
    "m": 0.1,
    "l": 0.5,
    "g": 9.8,
    "G_u": 10.0,
    "b_x": 0.1,
    "b_th": 0.05,
    "h": 1.0 / 32.0,
    "u_clamp": 4.0,
}

# Exact CartPole safety box from forge/cic0/lean/CartPoleClosedLoop.lean
CARTPOLE_SAFE_BOX_FRAC: Dict[str, Fraction] = {
    "x": Fraction(851, 4096),
    "xd": Fraction(1817, 2048),
    "th": Fraction(211, 1024),
    "thd": Fraction(2691, 2048),
}


def _q(v: int) -> Fraction:
    return Fraction(v, Q20)


def _dyadic_floor(x: float, bits: int = 20) -> Fraction:
    scale = 1 << bits
    return Fraction(math.floor(x * scale), scale)


def _dyadic_ceil(x: float, bits: int = 20) -> Fraction:
    scale = 1 << bits
    return Fraction(math.ceil(x * scale), scale)


def _round_q411_int(x: float) -> int:
    return max(-32768, min(32767, round(x * 2048.0))) * WEIGHT_STEP


def _round_q20_int(x: float) -> int:
    return int(round(x * Q20))


# ---------------------------------------------------------------------------
# Plant equations (all 6 plants, unified Circuit / Floats interface)
# ---------------------------------------------------------------------------
def _cartpole4d(c: Any, k: Mapping[str, Any], u: Sequence[Any]) -> List[Any]:
    x, xd, th, thd = c.state
    u0 = u[0]
    th2 = c.mul(th, th, "th2")
    th3 = c.mul(th2, th, "th3")
    sin_th = th - th3 * k["c_sin3"]
    thd2 = c.mul(thd, thd, "thd2")
    cent = c.mul(sin_th, thd2, "cent")
    cos_u = u0 - c.mul(th2, u0, "th2_u") * k["c_cos2"]
    cos_cent = cent - c.mul(th2, cent, "th2_cent") * k["c_cos2"]
    a_th = (
        sin_th * k["c_th_g"]
        - cos_u * k["c_th_u"]
        - cos_cent * k["c_th_c"]
        - thd * k["c_th_d"]
    )
    cos_ath = a_th - c.mul(th2, a_th, "th2_ath") * k["c_cos2"]
    a_x = (
        u0 * k["c_x_u"]
        + cent * k["c_x_c"]
        - cos_ath * k["c_x_th"]
        - xd * k["c_x_d"]
    )
    h = k["h"]
    xd_n = xd + a_x * h
    thd_n = thd + a_th * h
    x_n = x + xd_n * h
    th_n = th + thd_n * h
    return [x_n, xd_n, th_n, thd_n]


ALL_PLANTS: Dict[str, Callable[[Any, Mapping[str, Any], Sequence[Any]], List[Any]]] = {
    **PLANTS,
    "cartpole4d": _cartpole4d,
}

ALL_STATES: Dict[str, Tuple[str, ...]] = {
    **STATES,
    "cartpole4d": ("x", "xd", "th", "thd"),
}

ALL_INPUT_DIMS: Dict[str, int] = {
    "cartpole4d": 1,
    "symplectic4d": 1,
    "lindblad2q4d": 2,
    "quadrotor6d": 2,
    "plaquette4q8d": 4,
    "quadrotor3d12d": 4,
}


def clamp_two_relu(c: Circuit, u_expr: Lin, u_limit: Fraction, tag: str) -> Lin:
    """Exact 2-ReLU output clamp `U - relu(2U - relu(u + U))`, matching `CartPoleClosedLoop.lean`."""
    r_lo = c.relu(u_expr + u_limit, f"{tag}_cl0")
    r_hi = c.relu(Lin.const(2 * u_limit) - r_lo, f"{tag}_cl1")
    return Lin.const(u_limit) - r_hi


def load_plant_bundle(name: str) -> Dict[str, Any]:
    """Return canonical exact plant params, Lyapunov `(P, c)`, clamps, and shipped MLP for any of the 6 plants."""
    if name == "cartpole4d":
        spec = load_certified_cartpole4d()[0]
        p_raw = spec.params
        params = {
            "h": _q(p_raw.h),
            "c_th_g": _q(p_raw.c_th_g),
            "c_th_u": _q(p_raw.c_th_u),
            "c_th_c": _q(p_raw.c_th_c),
            "c_th_d": _q(p_raw.c_th_d),
            "c_x_u": _q(p_raw.c_x_u),
            "c_x_c": _q(p_raw.c_x_c),
            "c_x_th": _q(p_raw.c_x_th),
            "c_x_d": _q(p_raw.c_x_d),
            "c_sin3": _q(p_raw.c_sin3),
            "c_cos2": _q(p_raw.c_cos2),
        }
        w1 = [list(row) for row in spec.controller.w1]
        b1 = list(spec.controller.b1)
        w2 = [list(spec.controller.w2)]
        b2 = [int(spec.controller.b2)]
        p_mat = [[int(v) for v in row] for row in spec.p_mat]
        return {
            "name": name,
            "n": 4,
            "m": 1,
            "params": params,
            "u_clamps": [_q(p_raw.u_clamp)],
            "p": p_mat,
            "c": int(spec.sublevel_c),
            "w1": w1,
            "b1": b1,
            "w2": w2,
            "b2": b2,
            "safe_limits": dict(CARTPOLE_SAFE_BOX_FRAC),
            "default_rho": (31, 5),
            "default_eps_ratio": Fraction(1073, 107374),
        }
    if name in ("quadrotor6d", "symplectic4d", "lindblad2q4d"):
        spec = load_certified_system(name)[0]
        params = {k: _q(v) for k, v in spec.params.items()}
        p_mat = [[int(v) * Q20 for v in row] for row in spec.p_mat]
        c_val = int(spec.sublevel_c) * Q20
        return {
            "name": name,
            "n": spec.dim,
            "m": len(spec.u_clamps_q20),
            "params": params,
            "u_clamps": [_q(v) for v in spec.u_clamps_q20],
            "p": p_mat,
            "c": c_val,
            "w1": [list(r) for r in spec.controller.w1],
            "b1": list(spec.controller.b1),
            "w2": [list(r) for r in spec.controller.w2],
            "b2": list(spec.controller.b2),
            "safe_limits": {},
            "default_rho": (31, 5),
            "default_eps_ratio": Fraction(1, 100),
        }
    if name in ("plaquette4q8d", "quadrotor3d12d"):
        net = load_networks()[name]
        recipe = net["recipe"]
        params = {k.removesuffix("_q20"): _q(v) for k, v in recipe["params_q20"].items()}
        m_in = ALL_INPUT_DIMS[name]
        h_dim = len(net["w1_q20"])
        return {
            "name": name,
            "n": len(ALL_STATES[name]),
            "m": m_in,
            "params": params,
            "u_clamps": [params["u_sat"]] * m_in,
            "p": [[int(v) for v in row] for row in net["p"]],
            "c": int(net["c"]),
            "w1": [list(r) for r in net["w1_q20"]],
            "b1": [0] * h_dim,
            "w2": [list(r) for r in net["w2_q20"]],
            "b2": [0] * m_in,
            "safe_limits": {x: _q(v) for x, v in recipe["limits_q20"].items()},
            "default_rho": (13, 4) if name == "plaquette4q8d" else (61, 6),
            "default_eps_ratio": Fraction(1, 1024),
        }
    raise ValueError(f"Unknown plant {name!r}; expected one of {sorted(ALL_PLANTS)}")


def _lindblad2q4d_float(s: Sequence[float], pf: Mapping[str, float], u: Sequence[float]) -> Vec:
    q1, q2, q3, q4 = (float(v) for v in s)
    u1, u2 = float(u[0]), float(u[1])
    r2 = q1 * q1 + q2 * q2 + q3 * q3 + q4 * q4
    u1e = u1 - (r2 * u1) * pf["c_curv"]
    u2e = u2 - (r2 * u2) * pf["c_curv"]
    wd, jc, gl, gd = pf["omega_d"], pf["j_coup"], pf["gamma_leak"], pf["gamma_deph"]
    g1, g2, cb, ck = pf["g1"], pf["g2"], pf["c_bi"], pf["c_kerr"]
    f1 = q2 * wd + q4 * jc + q1 * gl + u1e * g1 + (u1 * q3) * cb - (r2 * q2) * ck
    f2 = -(q1 * wd) - q3 * jc - q2 * gd + u1e * g2 - (u1 * q4) * cb + (r2 * q1) * ck
    f3 = q2 * jc + q4 * wd + q3 * gl + u2e * g1 - (u2 * q2) * cb - (r2 * q4) * ck
    f4 = -(q1 * jc) - q3 * wd - q4 * gd + u2e * g2 + (u2 * q1) * cb + (r2 * q3) * ck
    h = pf["h"]
    return [q1 + f1 * h, q2 + f2 * h, q3 + f3 * h, q4 + f4 * h]


def shipped_local_linear_k(plant_name: str, *, eps: float = 1e-4) -> List[List[int]]:
    """Local Jacobian `K = J_shipped(0)` of the shipped neural controller in exact Q20 integers."""
    bundle = load_plant_bundle(plant_name)
    n, m = bundle["n"], bundle["m"]

    def _eval(s: Sequence[float]) -> Vec:
        h = [
            max(fdot([w / Q20 for w in row], s) + bi / Q20, 0.0)
            for row, bi in zip(bundle["w1"], bundle["b1"])
        ]
        return [fdot([w / Q20 for w in row], h) + bi / Q20 for row, bi in zip(bundle["w2"], bundle["b2"])]

    k_float = [[0.0] * n for _ in range(m)]
    for j in range(n):
        sp = [eps if i == j else 0.0 for i in range(n)]
        sm = [-eps if i == j else 0.0 for i in range(n)]
        up, um = _eval(sp), _eval(sm)
        for r_i in range(m):
            k_float[r_i][j] = (up[r_i] - um[r_i]) / (2.0 * eps)
    return [[_round_q20_int(v) for v in row] for row in k_float]


def plant_step_float(name: str, params: Mapping[str, Fraction]) -> Callable[[Sequence[float], Sequence[float]], Vec]:
    pf = {k: float(v) for k, v in params.items()}
    if name == "lindblad2q4d":
        return lambda s, u: _lindblad2q4d_float(s, pf, u)
    fn = ALL_PLANTS[name]
    return lambda s, u: [float(v) for v in fn(Floats(s), pf, u)]


# ---------------------------------------------------------------------------
# Priority (1): Exact CartPole circuit matching CartPoleClosedLoop.lean
# ---------------------------------------------------------------------------
def cartpole4d_loop(
    *,
    level: Fraction = Fraction(1),
    rho: Tuple[int, int] = (31, 5),
    eps: Optional[int] = None,
    eps_ratio: Fraction = Fraction(1073, 107374),
    actuator_error: Fraction = Fraction(1, 1024),
    sensor_error: Fraction = Fraction(0),
    use_clamp: bool = True,
    p_override: Optional[Sequence[Sequence[int]]] = None,
    c_override: Optional[int] = None,
    mlp_weights: Optional[Tuple[Sequence[Sequence[int]], Sequence[int], Sequence[Sequence[int]], Sequence[int]]] = None,
    linear_k_q20: Optional[Sequence[Sequence[int]]] = None,
    name: str = "cartpole4d",
) -> LiftedSystem:
    """Exact CartPole closed loop (shipped 8-ReLU, custom MLP, or linear gain `K`)."""
    bundle = load_plant_bundle("cartpole4d")
    p_mat = [[int(v) for v in r] for r in (p_override or bundle["p"])]
    base_c = int(c_override if c_override is not None else bundle["c"])
    level_c = int(Fraction(base_c) * level)
    eps_val = int(eps) if eps is not None else int(Fraction(level_c) * eps_ratio)

    c = Circuit(ALL_STATES["cartpole4d"])
    s_in = list(c.state)
    if sensor_error:
        s_in = [
            si + c.disturbance(-sensor_error, sensor_error, f"ey{i}")
            for i, si in enumerate(s_in)
        ]

    if linear_k_q20 is not None:
        u_raw = [lin_dot([_q(w) for w in row], s_in) for row in linear_k_q20]
    else:
        if mlp_weights is not None:
            w1, b1, w2, b2 = mlp_weights
        else:
            w1, b1, w2, b2 = bundle["w1"], bundle["b1"], bundle["w2"], bundle["b2"]
        net = SimpleNamespace(w1=w1, b1=b1, w2=w2, b2=b2)
        u_raw = relu_network(c, net, s_in)

    u_pre = list(u_raw)
    canonical_forge2 = (
        sensor_error == 0
        and linear_k_q20 is None
        and mlp_weights is None
        and use_clamp
        and p_override is None
        and c_override is None
        and level == 1
    )
    if actuator_error:
        u_pre = [
            ui + c.disturbance(-actuator_error, actuator_error, "d_u" if (canonical_forge2 and i == 0) else f"du{i}")
            for i, ui in enumerate(u_pre)
        ]

    u_lim = bundle["u_clamps"][0]
    if use_clamp:
        if canonical_forge2:
            cl1 = c.relu(u_pre[0] + u_lim, "cl1")
            cl2 = c.relu(u_lim * 2 - cl1, "cl2")
            u_act = [u_lim - cl2]
        else:
            u_act = [clamp_two_relu(c, ui, u_lim, f"u{i}") for i, ui in enumerate(u_pre)]
    else:
        u_act = u_pre

    out = _cartpole4d(c, bundle["params"], u_act)
    limits = {} if canonical_forge2 else (bundle["safe_limits"] if (p_override is None and c_override is None and level == 1) else {})
    safe = bounded_state(c, p_mat, level_c, limits)
    safe += within("u_in" if canonical_forge2 else "u_pre", u_pre[0], u_lim)
    if use_clamp:
        safe += within("u" if canonical_forge2 else "u_act", u_act[0], u_lim)
    return c.finish(
        name=name,
        out=out,
        p=p_mat,
        c=level_c,
        eps=eps_val,
        rn=rho[0],
        m=rho[1],
        safe=safe,
    )


# ---------------------------------------------------------------------------
# Discrete-time linear control & Lyapunov synthesis (pure stdlib)
# ---------------------------------------------------------------------------
def discrete_lyapunov_matrix(a_cl: Mat, q_diag: Sequence[float], rate: float = 0.99, steps: int = 2000) -> Optional[Mat]:
    """Solve `A^T P A - rate * P = -Q` by iteration; returns SPD `P` or None if unstable."""
    n = len(a_cl)
    k = 1.0 / math.sqrt(rate)
    ak = [[v * k for v in row] for row in a_cl]
    akt = transpose(ak)
    p = [[q_diag[i] if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(steps):
        ap = matmul(p, ak)
        nxt = matmul(akt, ap)
        for i in range(n):
            nxt[i][i] += q_diag[i]
        nxt = [[0.5 * (nxt[i][j] + nxt[j][i]) for j in range(n)] for i in range(n)]
        diff = max(abs(nxt[i][j] - p[i][j]) for i in range(n) for j in range(n))
        scale = max(1.0, max(abs(nxt[i][i]) for i in range(n)))
        if scale > 1e14 or not math.isfinite(scale):
            return None
        p = nxt
        if diff < 1e-10 * scale:
            break
    if cholesky(p) is None:
        return None
    return p


def solve_robust_lmi(
    corners_ab: Sequence[Tuple[Mat, Mat]],
    *,
    rho: float = 0.96,
    q_max_bound: float = 200.0,
    iterations: int = 80,
) -> Optional[Tuple[Mat, Mat, float]]:
    """Solve simultaneous quadratic stability LMI across polytopic corners `(A_j, B_j)`.

    Finds symmetric `Q >= I` (`Q <= q_max_bound * I`) and `Y` such that for every corner `j`:
        `[[rho * Q, (A_j Q + B_j Y)^T], [A_j Q + B_j Y, Q]] > 0`,
    returning `(P = Q^-1, K = Y Q^-1, margin_t)` guaranteeing `(A_j + B_j K)^T P (A_j + B_j K) < rho P`
    simultaneously at every corner (and throughout their convex hull).
    """
    from control.lifted_sdp import MatrixProgram, solve as solve_sdp

    if not corners_ab:
        raise ValueError("corners_ab must be non-empty")
    n = len(corners_ab[0][0])
    m = len(corners_ab[0][1][0])
    nc = len(corners_ab)
    dim = 2 * n + 2 * n * nc
    prog = MatrixProgram(dim)
    e = [prog.vector([1.0 if j == i else 0.0 for j in range(dim)]) for i in range(dim)]

    def mat_to_terms(mat: Mat) -> List[Tuple[float, int, int]]:
        terms: List[Tuple[float, int, int]] = []
        for i in range(dim):
            if mat[i][i]:
                terms.append((mat[i][i], e[i], e[i]))
            for j in range(i + 1, dim):
                if mat[i][j]:
                    terms.append((2.0 * mat[i][j], e[i], e[j]))
        return terms

    t_mat = [[0.0] * dim for _ in range(dim)]
    for i in range(n):
        t_mat[i][i] = -1.0
        t_mat[n + i][n + i] = float(q_max_bound)
    prog.target = mat_to_terms(t_mat)

    q_pairs = [(i, j) for i in range(n) for j in range(i, n)]
    for pi, pj in q_pairs:
        mat = [[0.0] * dim for _ in range(dim)]
        mat[pi][pj] += 1.0
        if pi != pj:
            mat[pj][pi] += 1.0
        mat[n + pi][n + pj] -= 1.0
        if pi != pj:
            mat[n + pj][n + pi] -= 1.0
        e_ij = [[1.0 if (r == pi and c == pj) or (r == pj and c == pi) else 0.0 for c in range(n)] for r in range(n)]
        for ci, (a_j, _b_j) in enumerate(corners_ab):
            off = 2 * n + 2 * n * ci
            ae = matmul(a_j, e_ij)
            for r in range(n):
                for c in range(n):
                    mat[off + r][off + c] += rho * e_ij[r][c]
                    mat[off + n + r][off + n + c] += e_ij[r][c]
                    mat[off + n + r][off + c] += ae[r][c]
                    mat[off + c][off + n + r] += ae[r][c]
        prog.add_fact(mat_to_terms([[-v for v in row] for row in mat]), inequality=False)

    y_pairs = [(r, c) for r in range(m) for c in range(n)]
    for yr, yc in y_pairs:
        mat = [[0.0] * dim for _ in range(dim)]
        e_rc = [[1.0 if (r == yr and c == yc) else 0.0 for c in range(n)] for r in range(m)]
        for ci, (_a_j, b_j) in enumerate(corners_ab):
            off = 2 * n + 2 * n * ci
            be = matmul(b_j, e_rc)
            for r in range(n):
                for c in range(n):
                    mat[off + n + r][off + c] += be[r][c]
                    mat[off + c][off + n + r] += be[r][c]
        prog.add_fact(mat_to_terms([[-v for v in row] for row in mat]), inequality=False)

    sol = solve_sdp(prog, iterations=iterations)
    if not sol.t > 0:
        return None
    vals = [x / nm for x, nm in zip(sol.x, prog.norms)]
    q_mat = [[0.0] * n for _ in range(n)]
    for idx_q, (pi, pj) in enumerate(q_pairs):
        q_mat[pi][pj] = q_mat[pj][pi] = vals[idx_q]
    y_mat = [[0.0] * n for _ in range(m)]
    for idx_y, (yr, yc) in enumerate(y_pairs):
        y_mat[yr][yc] = vals[len(q_pairs) + idx_y]
    low_q = cholesky(q_mat)
    if low_q is None:
        return None
    p_mat = spd_inverse(low_q)
    k_mat = matmul(y_mat, p_mat)
    return p_mat, k_mat, sol.t


def lqr_gain(a: Mat, b: Mat, state_size: Sequence[float], effort: float, rate: float) -> Tuple[Mat, Mat]:
    """Return `(P, K)` for discrete-time LQR on `(A, B) / sqrt(rate)` with `u = K s`."""
    n, m = len(a), len(b[0])
    p = decrease_matrix(a, b, state_size, effort, rate)
    k_scale = 1.0 / math.sqrt(rate)
    ak = [[v * k_scale for v in r] for r in a]
    bk = [[v * k_scale for v in r] for r in b]
    bkt = transpose(bk)
    pa = matmul(p, ak)
    pb = matmul(p, bk)
    s = matmul(bkt, pb)
    for i in range(m):
        s[i][i] += effort
    low = cholesky(s)
    if low is None:
        raise ValueError("LQR Riccati input matrix is not positive definite")
    gain_pos = matmul(spd_inverse(low), matmul(bkt, pa))
    gain_neg = [[-v for v in row] for row in gain_pos]  # u = K s
    return p, gain_neg


def spectral_radius_power(a: Mat, iters: int = 80) -> float:
    """Quick upper/estimate of spectral radius of a small matrix via Frobenius-normalized power/QR proxy."""
    n = len(a)
    best = 0.0
    rng = random.Random(0)
    for _ in range(4):
        v = [rng.gauss(0.0, 1.0) for _ in range(n)]
        norm = math.hypot(*v) or 1.0
        v = [x / norm for x in v]
        for _ in range(iters):
            w = [fdot(row, v) for row in a]
            wn = math.hypot(*w)
            if wn == 0.0:
                break
            v = [x / wn for x in w]
        w = [fdot(row, v) for row in a]
        best = max(best, math.hypot(*w))
    # Also check A^16 norm^(1/16) to handle complex conjugate eigenvalues reliably!
    cur = [row[:] for row in a]
    for _ in range(4):
        cur = matmul(cur, cur)
    frob16 = math.sqrt(sum(v * v for r in cur for v in r))
    if frob16 > 0:
        best = max(best, frob16 ** (1.0 / 16.0))
    return best


def eval_policy_on_ellipsoid(
    step_fn: Callable[[Sequence[float], Sequence[float]], Vec],
    p: Mat,
    level: float,
    policy: Callable[[Sequence[float]], Vec],
    u_clamps: Sequence[float],
    *,
    samples: int = 800,
    seed: int = 7,
) -> Dict[str, float]:
    """Sample `{V(s) <= level}` and report worst ratio `V(s+)/V(s)`, max `|u_j|/clamp_j`, and nonlinearity."""
    n = len(p)
    m = len(u_clamps)
    rng = random.Random(seed)
    sampler = Sampler(p, level, rng)
    a_lin, b_lin = linearise(step_fn, n, m)

    worst_ratio = 0.0
    max_u_frac = 0.0
    max_nonlin_frac = 0.0
    max_nonlin_abs = 0.0
    for idx_s in range(samples):
        rad = 1.0 if idx_s < samples // 2 else (rng.random() ** (1.0 / n))
        s = sampler(rad)
        u = policy(s)
        u_eff = [max(-cl, min(cl, ui)) for ui, cl in zip(u, u_clamps)]
        nxt = step_fn(s, u_eff)
        v0 = sum(s[i] * fdot(p[i], s) for i in range(n))
        v1 = sum(nxt[i] * fdot(p[i], nxt) for i in range(n))
        if v0 > 1e-18:
            worst_ratio = max(worst_ratio, v1 / v0)
        for ui, cl in zip(u, u_clamps):
            if cl > 0:
                max_u_frac = max(max_u_frac, abs(ui) / cl)
        lin_nxt = [fdot(a_lin[i], s) + fdot(b_lin[i], u_eff) for i in range(n)]
        delta_tot = math.hypot(*(nxt[i] - s[i] for i in range(n)))
        delta_nl = math.hypot(*(nxt[i] - lin_nxt[i] for i in range(n)))
        max_nonlin_abs = max(max_nonlin_abs, delta_nl)
        if delta_tot > 1e-9:
            max_nonlin_frac = max(max_nonlin_frac, delta_nl / delta_tot)
    return {
        "worst_ratio": round(worst_ratio, 6),
        "max_u_clamp_frac": round(max_u_frac, 6),
        "max_nonlin_abs": round(max_nonlin_abs, 6),
        "max_nonlin_frac": round(max_nonlin_frac, 6),
    }


def fit_best_linear_controller(
    step_fn: Callable[[Sequence[float], Sequence[float]], Vec],
    n: int,
    m: int,
    p_target: Mat,
    level: float,
    u_clamps: Sequence[float],
    *,
    state_size: Optional[Sequence[float]] = None,
    quantize_q411: bool = False,
    allow_clamp_violation: bool = False,
    extra_candidates: Sequence[Mat] = (),
    seed: int = 11,
) -> Dict[str, Any]:
    """Synthesize the best linear controller `u = K s` for `(step_fn, p_target, level)`.

    Searches across discrete-time LQR gains plus direct gradient-free refinement on the
    worst-case Lyapunov ratio over `{s^T P s <= level}` subject to `|u_j| <= u_clamp_j`,
    combining exact linear generalized-eigenvalue worst directions with boundary samples.
    """
    a_lin, b_lin = linearise(step_fn, n, m)
    low_p = cholesky([[v / level for v in r] for r in p_target])
    if low_p is None:
        raise ValueError("p_target is not positive definite")
    inv_p = spd_inverse(low_p)
    reaches = [math.sqrt(max(1e-12, inv_p[i][i])) for i in range(n)]
    sizes = list(state_size) if state_size is not None else reaches

    # Unpack lower-triangular L (P/level = L L^T) and compute L^-1 for exact linear worst direction.
    l_full = [[low_p[i][j] if j <= i else 0.0 for j in range(n)] for i in range(n)]
    inv_l = [[0.0] * n for _ in range(n)]
    for col in range(n):
        y = [0.0] * n
        for i in range(n):
            rhs = (1.0 if i == col else 0.0) - sum(l_full[i][j] * y[j] for j in range(i))
            y[i] = rhs / l_full[i][i]
        for i in range(n):
            inv_l[i][col] = y[i]
    lt_full = transpose(l_full)
    inv_lt = transpose(inv_l)

    # Build a fixed evaluation bank on the boundary & interior of {V <= level}.
    rng = random.Random(seed)
    sampler = Sampler(p_target, level, rng)
    eval_pts = [sampler(1.0) for _ in range(240)] + [sampler(rng.random() ** (1.0 / n)) for _ in range(120)]
    eval_v0 = [sum(s[i] * fdot(p_target[i], s) for i in range(n)) for s in eval_pts]

    def _linear_worst_boundary_dir(k_eff: Mat) -> Tuple[float, Vec]:
        a_cl = [
            [a_lin[i][j] + sum(b_lin[i][r] * k_eff[r][j] for r in range(m)) for j in range(n)]
            for i in range(n)
        ]
        m_mat = matmul(lt_full, matmul(a_cl, inv_lt))
        mt_m = matmul(transpose(m_mat), m_mat)
        v = [1.0 / math.sqrt(n)] * n
        lam = 0.0
        for _ in range(25):
            nv = [fdot(row, v) for row in mt_m]
            lam = math.hypot(*nv)
            if lam < 1e-18:
                break
            v = [x / lam for x in nv]
        s_dir = [fdot(row, v) for row in inv_lt]
        return lam, s_dir

    def score_k(k_mat: Mat) -> Tuple[float, float]:
        if quantize_q411:
            k_eff = [[_round_q411_int(v) / Q20 for v in row] for row in k_mat]
        else:
            k_eff = k_mat
        lam_lin, s_worst = _linear_worst_boundary_dir(k_eff)
        worst_r = lam_lin
        max_uf = 0.0
        for s_ext in (s_worst, [-x for x in s_worst]):
            u = [fdot(row, s_ext) for row in k_eff]
            for ui, cl in zip(u, u_clamps):
                max_uf = max(max_uf, abs(ui) / cl if cl > 0 else 0.0)
            u_eff = [max(-cl, min(cl, ui)) for ui, cl in zip(u, u_clamps)]
            nxt = step_fn(s_ext, u_eff)
            v1 = sum(nxt[i] * fdot(p_target[i], nxt) for i in range(n))
            worst_r = max(worst_r, v1 / level)
        for s, v0 in zip(eval_pts, eval_v0):
            u = [fdot(row, s) for row in k_eff]
            for ui, cl in zip(u, u_clamps):
                max_uf = max(max_uf, abs(ui) / cl if cl > 0 else 0.0)
            u_eff = [max(-cl, min(cl, ui)) for ui, cl in zip(u, u_clamps)]
            nxt = step_fn(s, u_eff)
            v1 = sum(nxt[i] * fdot(p_target[i], nxt) for i in range(n))
            worst_r = max(worst_r, v1 / v0)
        pen = 0.0 if (allow_clamp_violation or max_uf <= 0.995) else 10.0 * (max_uf - 0.995)
        return worst_r + pen, worst_r

    # Direct exact quadratic-minimum gain for fixed P: K_opt = -(B^T P B + r I)^-1 B^T P A.
    bt = transpose(b_lin)
    pb = matmul(p_target, b_lin)
    pa = matmul(p_target, a_lin)
    btpb = matmul(bt, pb)
    btpa = matmul(bt, pa)

    candidates: List[Mat] = [list(list(r) for r in c) for c in extra_candidates]
    for reg in (0.0, 1e-6, 1e-4, 1e-3, 1e-2, 5e-2, 0.2, 1.0, 5.0, 20.0, 100.0):
        s_mat = [[btpb[i][j] + (reg * max(1.0, btpb[i][i]) if i == j else 0.0) for j in range(m)] for i in range(m)]
        low_s = cholesky(s_mat)
        if low_s is not None:
            g = matmul(spd_inverse(low_s), btpa)
            candidates.append([[-v for v in row] for row in g])
    for effort in (1e-3, 1e-2, 0.05, 0.2, 1.0, 3.0, 5.0):
        for rate in (0.75, 0.85, 0.92, 0.97):
            try:
                _, k_lqr = lqr_gain(a_lin, b_lin, sizes, effort, rate)
                candidates.append(k_lqr)
            except ValueError:
                pass

    best_k = candidates[0]
    best_obj, best_wr = score_k(best_k)
    for cand in candidates[1:]:
        obj, wr = score_k(cand)
        if obj < best_obj:
            best_obj, best_wr, best_k = obj, wr, cand

    # Local coordinate refinement around best_k.
    step_scale = 0.08
    for _ in range(3):
        improved = True
        while improved:
            improved = False
            for r_i in range(m):
                for c_j in range(n):
                    delta = step_scale * max(0.05, abs(best_k[r_i][c_j]))
                    for sgn in (-1.0, 1.0):
                        trial = [row[:] for row in best_k]
                        trial[r_i][c_j] += sgn * delta
                        obj, wr = score_k(trial)
                        if obj < best_obj - 1e-6:
                            best_obj, best_wr, best_k = obj, wr, trial
                            improved = True
                            break
        step_scale *= 0.35

    q_fn = _round_q411_int if quantize_q411 else _round_q20_int
    k_q20 = [[q_fn(v) for v in row] for row in best_k]
    k_float = [[v / Q20 for v in row] for row in k_q20]
    diag = eval_policy_on_ellipsoid(
        step_fn, p_target, level, lambda s: [fdot(row, s) for row in k_float], u_clamps, seed=seed + 1
    )
    return {
        "k_q20": k_q20,
        "k_float": k_float,
        "quantized_q411": quantize_q411,
        **diag,
    }


# ---------------------------------------------------------------------------
# Priority (2): Measurement error & 1-step delay builders for all 6 plants
# ---------------------------------------------------------------------------
def harder_loop(
    plant_name: str,
    *,
    controller_kind: str = "shipped",  # "shipped" | "linear" | "mlp"
    level: Fraction = Fraction(1),
    rho: Optional[Tuple[int, int]] = None,
    eps_ratio: Optional[Fraction] = None,
    eps_override: Optional[int] = None,
    actuator_error: Fraction = Fraction(0),
    sensor_error: Fraction = Fraction(0),
    sensor_error_vec: Optional[Sequence[Fraction]] = None,
    delay_one_step: bool = False,
    delay_aware: bool = False,
    use_clamp: bool = False,
    p_override: Optional[Sequence[Sequence[int]]] = None,
    c_override: Optional[int] = None,
    linear_k_q20: Optional[Sequence[Sequence[int]]] = None,
    mlp_weights: Optional[Tuple[Sequence[Sequence[int]], Sequence[int], Sequence[Sequence[int]], Sequence[int]]] = None,
    name: Optional[str] = None,
) -> LiftedSystem:
    """Build an exact `LiftedSystem` with optional measurement error, 1-step delay, clamp, or custom controller."""
    bundle = load_plant_bundle(plant_name)
    n, m = bundle["n"], bundle["m"]
    params = bundle["params"]
    u_clamps = bundle["u_clamps"]
    rho_use = rho or bundle["default_rho"]
    eps_r = bundle["default_eps_ratio"] if eps_ratio is None else eps_ratio

    state_names = list(ALL_STATES[plant_name])
    if delay_one_step:
        state_names += [f"ubuf{j}" for j in range(m)]
    c = Circuit(state_names)
    s_true = list(c.state[:n])
    u_buf = list(c.state[n:]) if delay_one_step else []

    # Inject adversarial sensor measurement error on controller inputs only.
    if sensor_error_vec is not None:
        if len(sensor_error_vec) != n:
            raise ValueError(f"sensor_error_vec length {len(sensor_error_vec)} != {n}")
        deltas = list(sensor_error_vec)
    else:
        deltas = [sensor_error] * n
    s_meas = [
        (si + c.disturbance(-d, d, f"ey{i}")) if d > 0 else si
        for i, (si, d) in enumerate(zip(s_true, deltas))
    ]
    ctrl_in = s_meas + u_buf if (delay_one_step and delay_aware) else s_meas

    if controller_kind == "linear":
        if linear_k_q20 is None:
            raise ValueError("controller_kind='linear' requires linear_k_q20")
        u_raw = [lin_dot([_q(w) for w in row], ctrl_in) for row in linear_k_q20]
    elif controller_kind == "mlp":
        if mlp_weights is None:
            raise ValueError("controller_kind='mlp' requires mlp_weights=(w1, b1, w2, b2)")
        w1, b1, w2, b2 = mlp_weights
        net = SimpleNamespace(w1=w1, b1=b1, w2=w2, b2=b2)
        u_raw = relu_network(c, net, ctrl_in)
    elif controller_kind == "shipped":
        net = SimpleNamespace(w1=bundle["w1"], b1=bundle["b1"], w2=bundle["w2"], b2=bundle["b2"])
        u_raw = relu_network(c, net, s_meas)
    else:
        raise ValueError(f"Unknown controller_kind {controller_kind!r}")

    if delay_one_step:
        u_next = [clamp_two_relu(c, ui, cl, f"un{j}") for j, (ui, cl) in enumerate(zip(u_raw, u_clamps))] if use_clamp else list(u_raw)
        u_applied = [
            (ub + c.disturbance(-actuator_error, actuator_error, f"du{j}")) if actuator_error > 0 else ub
            for j, ub in enumerate(u_buf)
        ]
        # Build a lightweight view whose `.state` is `s_true` so existing plant functions reuse verbatim!
        plant_c = _StateSliceCircuit(c, s_true)
        s_next = ALL_PLANTS[plant_name](plant_c, params, u_applied)
        out = s_next + u_next
    else:
        u_pre = [
            (ui + c.disturbance(-actuator_error, actuator_error, f"du{j}")) if actuator_error > 0 else ui
            for j, ui in enumerate(u_raw)
        ]
        u_applied = [clamp_two_relu(c, ui, cl, f"u{j}") for j, (ui, cl) in enumerate(zip(u_pre, u_clamps))] if use_clamp else u_pre
        out = ALL_PLANTS[plant_name](c, params, u_applied)

    p_mat = [[int(v) for v in r] for r in (p_override if p_override is not None else bundle["p"])]
    if len(p_mat) != len(state_names):
        raise ValueError(f"Lyapunov matrix dimension {len(p_mat)} != state dimension {len(state_names)}")
    base_c = int(c_override if c_override is not None else bundle["c"])
    level_c = int(Fraction(base_c) * level)
    eps_val = int(eps_override) if eps_override is not None else int(Fraction(level_c) * eps_r)

    limits: Dict[str, Fraction] = {}
    if not delay_one_step and p_override is None and c_override is None and level == 1:
        limits = dict(bundle["safe_limits"])
    safe = bounded_state(c, p_mat, level_c, limits)
    if delay_one_step:
        for j, (ub, un, cl) in enumerate(zip(u_buf, u_next, u_clamps)):
            safe += within(f"ubuf{j + 1}", ub, cl)
            safe += within(f"unext{j + 1}", un, cl)
    else:
        for j, (ui, cl) in enumerate(zip(u_applied, u_clamps)):
            safe += within(f"u{j + 1}", ui, cl)

    loop_name = name or f"{plant_name}_{controller_kind}"
    return c.finish(
        name=loop_name,
        out=out,
        p=p_mat,
        c=level_c,
        eps=eps_val,
        rn=rho_use[0],
        m=rho_use[1],
        safe=safe,
    )


class _StateSliceCircuit:
    """Adapter exposing `s_true` as `.state` while forwarding `.relu/.mul/.disturbance` to `Circuit`."""

    def __init__(self, circuit: Circuit, state_slice: Sequence[Lin]):
        self._c = circuit
        self.state = tuple(state_slice)

    def relu(self, x: Lin, name: str) -> Lin:
        return self._c.relu(x, name)

    def mul(self, a: Lin, b: Lin, name: str) -> Lin:
        return self._c.mul(a, b, name)

    def disturbance(self, lo: Fraction, hi: Fraction, name: str) -> Lin:
        return self._c.disturbance(lo, hi, name)


def build_delayed_lyapunov_and_linear(
    plant_name: str,
    *,
    delay_aware_linear: bool = True,
    lqr_effort: float = 0.2,
    lqr_rate: float = 0.94,
    p_scale: int = 4096,
) -> Dict[str, Any]:
    """Build exact augmented `(n+m)` state-space linearization, SPD `P_aug`, and best linear gain for 1-step delay."""
    bundle = load_plant_bundle(plant_name)
    n, m = bundle["n"], bundle["m"]
    step_f = plant_step_float(plant_name, bundle["params"])
    a, b = linearise(step_f, n, m)

    # Augmented linear dynamics: [s_{k+1}; u_buf_{k+1}] = [[A, B], [0, 0]] [s_k; u_buf_k] + [[0], [I]] u_cmd_k
    na = n + m
    a_aug = [[0.0] * na for _ in range(na)]
    for i in range(n):
        for j in range(n):
            a_aug[i][j] = a[i][j]
        for j in range(m):
            a_aug[i][n + j] = b[i][j]
    b_aug = [[1.0 if i == n + j else 0.0 for j in range(m)] for i in range(na)]

    # Base state reaches from nominal ellipsoid.
    p_nom = [[float(v) for v in r] for r in bundle["p"]]
    inv_nom = spd_inverse(cholesky([[v / float(bundle["c"]) for v in r] for r in p_nom]) or [])
    state_sizes = [math.sqrt(max(1e-8, inv_nom[i][i])) for i in range(n)]
    u_sizes = [float(cl) * 0.5 for cl in bundle["u_clamps"]]
    aug_sizes = state_sizes + u_sizes

    p_lqr, k_lqr = lqr_gain(a_aug, b_aug, aug_sizes, lqr_effort, lqr_rate)
    # Match ellipsoid scale to nominal state reaches.
    inv_aug = spd_inverse(cholesky(p_lqr) or [])
    level_float = min(state_sizes[i] ** 2 / inv_aug[i][i] for i in range(n))
    # Also ensure u_buf stays comfortably inside u_clamps.
    for j in range(m):
        u_lim = float(bundle["u_clamps"][j]) * 0.85
        level_float = min(level_float, u_lim ** 2 / inv_aug[n + j][n + j])
    p_int = [[int(round(v / level_float * p_scale)) for v in row] for row in p_lqr]
    # Symmetrize & ensure strictly SPD after integer rounding.
    p_int = [[(p_int[i][j] + p_int[j][i]) // 2 for j in range(na)] for i in range(na)]
    if cholesky([[float(v) for v in r] for r in p_int]) is None:
        for i in range(na):
            p_int[i][i] += 10

    def delayed_step(s_aug: Sequence[float], u_cmd: Sequence[float]) -> Vec:
        return list(step_f(s_aug[:n], s_aug[n:])) + list(u_cmd)

    if delay_aware_linear:
        lin_fit = fit_best_linear_controller(
            delayed_step, na, m, [[float(v) for v in r] for r in p_int], float(p_scale),
            [float(cl) for cl in bundle["u_clamps"]], state_size=aug_sizes, quantize_q411=False
        )
        k_q20 = lin_fit["k_q20"]
    else:
        # Memoryless linear gain u_cmd = K_s s_k (zero columns on u_buf).
        k_q20_full = [[_round_q411_int(v) for v in row[:n]] + [0] * m for row in k_lqr]
        k_q20 = [row[:n] for row in k_q20_full]
        lin_fit = eval_policy_on_ellipsoid(
            delayed_step,
            [[float(v) for v in r] for r in p_int],
            float(p_scale),
            lambda s: [fdot([w / Q20 for w in row], s[:n]) for row in k_q20],
            [float(cl) for cl in bundle["u_clamps"]],
        )
        lin_fit["k_q20"] = k_q20

    # Also check whether the SHIPPED delay-unaware controller is linearly stable under 1-step delay!
    def shipped_u_fn(s: Sequence[float]) -> Vec:
        h = [max(fdot([w / Q20 for w in row], s) + b / Q20, 0.0) for row, b in zip(bundle["w1"], bundle["b1"])]
        return [fdot([w / Q20 for w in row], h) + b / Q20 for row, b in zip(bundle["w2"], bundle["b2"])]

    # Compute local Jacobian of shipped controller at s = 0 (or small eps average if bias-free).
    eps_j = 1e-4
    k_shipped = [[0.0] * n for _ in range(m)]
    for j in range(n):
        sp = [eps_j if i == j else 0.0 for i in range(n)]
        sm = [-eps_j if i == j else 0.0 for i in range(n)]
        up, um = shipped_u_fn(sp), shipped_u_fn(sm)
        for r_i in range(m):
            k_shipped[r_i][j] = (up[r_i] - um[r_i]) / (2.0 * eps_j)
    a_cl_shipped = [row[:] for row in a_aug]
    for r_i in range(m):
        for j in range(n):
            a_cl_shipped[n + r_i][j] = k_shipped[r_i][j]
    shipped_rho_lin = spectral_radius_power(a_cl_shipped)

    p_shipped_int: Optional[List[List[int]]] = None
    if shipped_rho_lin < 0.995:
        q_diag = [1.0 / (sz * sz) for sz in aug_sizes]
        p_sh = discrete_lyapunov_matrix(a_cl_shipped, q_diag, rate=max(0.99, shipped_rho_lin ** 2 + 0.005))
        if p_sh is not None:
            inv_sh = spd_inverse(cholesky(p_sh) or [])
            lv_sh = min(state_sizes[i] ** 2 / inv_sh[i][i] for i in range(n))
            for j in range(m):
                lv_sh = min(lv_sh, (float(bundle["u_clamps"][j]) * 0.85) ** 2 / inv_sh[n + j][n + j])
            p_shipped_int = [[int(round(v / lv_sh * p_scale)) for v in row] for row in p_sh]
            p_shipped_int = [[(p_shipped_int[i][j] + p_shipped_int[j][i]) // 2 for j in range(na)] for i in range(na)]

    return {
        "plant": plant_name,
        "p_aug": p_int,
        "c_aug": p_scale,
        "p_shipped_aug": p_shipped_int,
        "shipped_delayed_spectral_radius": round(shipped_rho_lin, 6),
        "linear_fit": lin_fit,
        "aug_sizes": aug_sizes,
    }


# ---------------------------------------------------------------------------
# Priority (3): Unknown mass and length within a range (exact dyadic enclosure)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CartPoleMassLengthRange:
    """Physical box of unknown CartPole masses and pole half-length."""

    m_cart_lo: float = 1.0
    m_cart_hi: float = 1.0
    m_pole_lo: float = 0.09
    m_pole_hi: float = 0.11
    length_lo: float = 0.45
    length_hi: float = 0.55

    def parameter_bounds(self) -> Dict[str, Tuple[Fraction, Fraction, Fraction]]:
        r"""Exact outward-rounded dyadic `(nominal, lo, hi)` for `(\alpha, \beta, \gamma)`.

        Uses the exact identity:
          alpha = 1 / (M + m)                         (decreasing in M, m)
          beta  = 1 / (l * (4/3 - m / (M + m)))       (increasing in m, decreasing in M, l)
          gamma = m * l / (M + m)                     (increasing in m, l, decreasing in M)
        """
        if not (0 < self.m_cart_lo <= self.m_cart_hi and 0 < self.m_pole_lo <= self.m_pole_hi and 0 < self.length_lo <= self.length_hi):
            raise ValueError("Mass and length bounds must be strictly positive with lo <= hi")
        m0, mp0, l0 = CARTPOLE_NOMINAL_PHYSICS["M"], CARTPOLE_NOMINAL_PHYSICS["m"], CARTPOLE_NOMINAL_PHYSICS["l"]

        def _abg(mc: float, mp: float, lv: float) -> Tuple[float, float, float]:
            mt = mc + mp
            return 1.0 / mt, 1.0 / (lv * (4.0 / 3.0 - mp / mt)), (mp * lv) / mt

        a0, b0, g0 = _abg(m0, mp0, l0)
        a_lo = 1.0 / (self.m_cart_hi + self.m_pole_hi)
        a_hi = 1.0 / (self.m_cart_lo + self.m_pole_lo)
        b_lo = 1.0 / (self.length_hi * (4.0 / 3.0 - self.m_pole_lo / (self.m_cart_hi + self.m_pole_lo)))
        b_hi = 1.0 / (self.length_lo * (4.0 / 3.0 - self.m_pole_hi / (self.m_cart_lo + self.m_pole_hi)))
        g_lo = (self.m_pole_lo * self.length_lo) / (self.m_cart_hi + self.m_pole_lo)
        g_hi = (self.m_pole_hi * self.length_hi) / (self.m_cart_lo + self.m_pole_hi)

        return {
            "alpha": (_dyadic_floor(a0, 20), _dyadic_floor(a_lo, 20), _dyadic_ceil(a_hi, 20)),
            "beta": (_dyadic_floor(b0, 20), _dyadic_floor(b_lo, 20), _dyadic_ceil(b_hi, 20)),
            "gamma": (_dyadic_floor(g0, 20), _dyadic_floor(g_lo, 20), _dyadic_ceil(g_hi, 20)),
        }


def cartpole_exact_physics_step(
    s: Sequence[float],
    u: float,
    *,
    m_cart: float = 1.0,
    m_pole: float = 0.1,
    length: float = 0.5,
) -> Tuple[float, float, float, float]:
    """Reference floating-point CartPole ZOH step at arbitrary `(M, m, l)` (cubic sin, quadratic cos)."""
    x, xd, th, thd = s
    g = CARTPOLE_NOMINAL_PHYSICS["g"]
    gu = CARTPOLE_NOMINAL_PHYSICS["G_u"]
    bx = CARTPOLE_NOMINAL_PHYSICS["b_x"]
    bth = CARTPOLE_NOMINAL_PHYSICS["b_th"]
    h = CARTPOLE_NOMINAL_PHYSICS["h"]
    mt = m_cart + m_pole
    alpha = 1.0 / mt
    beta = 1.0 / (length * (4.0 / 3.0 - m_pole / mt))
    gamma = (m_pole * length) / mt
    sin_th = th - (174763.0 / Q20) * (th ** 3)
    cos_th = 1.0 - 0.5 * (th ** 2)
    cent = sin_th * (thd ** 2)
    a_th = beta * (g * sin_th - alpha * (gu * cos_th * u + bth * thd) - gamma * (cos_th * cent))
    a_x = alpha * (gu * u - bx * xd) + gamma * (cent - cos_th * a_th)
    xd_n = xd + h * a_x
    thd_n = thd + h * a_th
    return (x + h * xd_n, xd_n, th + h * thd_n, thd_n)


def cartpole_uncertain_mass_length_loop(
    ml_range: CartPoleMassLengthRange,
    *,
    controller_kind: str = "shipped",  # "shipped" | "linear" | "mlp"
    level: Fraction = Fraction(1),
    rho: Tuple[int, int] = (31, 5),
    eps_ratio: Fraction = Fraction(1, 64),
    actuator_error: Fraction = Fraction(1, 1024),
    sensor_error: Fraction = Fraction(0),
    use_clamp: bool = True,
    p_override: Optional[Sequence[Sequence[int]]] = None,
    c_override: Optional[int] = None,
    linear_k_q20: Optional[Sequence[Sequence[int]]] = None,
    mlp_weights: Optional[Tuple[Sequence[Sequence[int]], Sequence[int], Sequence[Sequence[int]], Sequence[int]]] = None,
    name: str = "cartpole4d_uncertain_ml",
) -> LiftedSystem:
    r"""Exact `LiftedSystem` enclosing ALL CartPole `(M, m, l)` in `ml_range` via correlated `(\alpha, \beta, \gamma)`."""
    bundle = load_plant_bundle("cartpole4d")
    bounds = ml_range.parameter_bounds()
    a0, a_lo, a_hi = bounds["alpha"]
    b0, b_lo, b_hi = bounds["beta"]
    g0, g_lo, g_hi = bounds["gamma"]

    c = Circuit(ALL_STATES["cartpole4d"])
    x, xd, th, thd = c.state
    s_in = [
        (si + c.disturbance(-sensor_error, sensor_error, f"ey{i}")) if sensor_error > 0 else si
        for i, si in enumerate(c.state)
    ]

    if controller_kind == "linear":
        if linear_k_q20 is None:
            raise ValueError("linear_k_q20 required for controller_kind='linear'")
        u_raw = [lin_dot([_q(w) for w in row], s_in) for row in linear_k_q20]
    elif controller_kind == "mlp":
        if mlp_weights is None:
            raise ValueError("mlp_weights required for controller_kind='mlp'")
        w1, b1, w2, b2 = mlp_weights
        u_raw = relu_network(c, SimpleNamespace(w1=w1, b1=b1, w2=w2, b2=b2), s_in)
    else:
        u_raw = relu_network(c, SimpleNamespace(w1=bundle["w1"], b1=bundle["b1"], w2=bundle["w2"], b2=bundle["b2"]), s_in)

    u_pre = u_raw[0] + c.disturbance(-actuator_error, actuator_error, "du0") if actuator_error > 0 else u_raw[0]
    u_lim = bundle["u_clamps"][0]
    u_act = clamp_two_relu(c, u_pre, u_lim, "u0") if use_clamp else u_pre

    # Centered physical parameter perturbations (exact outward dyadic box around nominal).
    da = c.disturbance(a_lo - a0, a_hi - a0, "d_alpha")
    db = c.disturbance(b_lo - b0, b_hi - b0, "d_beta")
    dg = c.disturbance(g_lo - g0, g_hi - g0, "d_gamma")

    th2 = c.mul(th, th, "th2")
    th3 = c.mul(th2, th, "th3")
    sin_th = th - th3 * bundle["params"]["c_sin3"]
    cos_th = Lin.const(1) - th2 * bundle["params"]["c_cos2"]
    thd2 = c.mul(thd, thd, "thd2")
    cent = c.mul(sin_th, thd2, "cent")
    cos_u = c.mul(cos_th, u_act, "cos_u")
    cos_cent = c.mul(cos_th, cent, "cos_cent")

    g_const = _dyadic_floor(CARTPOLE_NOMINAL_PHYSICS["g"], 20)
    gu_const = Fraction(10, 1)
    bth_const = _dyadic_floor(CARTPOLE_NOMINAL_PHYSICS["b_th"], 20)
    bx_const = _dyadic_floor(CARTPOLE_NOMINAL_PHYSICS["b_x"], 20)

    # Exact correlated factorization:
    #   th_rhs = g*sin - (a0 + da)*(Gu*cos_u + bth*thd) - (g0 + dg)*cos_cent
    #   a_th   = (b0 + db) * th_rhs
    #   a_x    = (a0 + da)*(Gu*u - bx*xd) + (g0 + dg)*(cent - cos_th*a_th)
    th_ctrl_damp = cos_u * gu_const + thd * bth_const
    th_rhs = (
        sin_th * g_const
        - th_ctrl_damp * a0
        - c.mul(da, th_ctrl_damp, "da_th")
        - cos_cent * g0
        - c.mul(dg, cos_cent, "dg_cent")
    )
    a_th = th_rhs * b0 + c.mul(db, th_rhs, "db_ath")
    cos_ath = c.mul(cos_th, a_th, "cos_ath")
    x_drive = u_act * gu_const - xd * bx_const
    x_coup = cent - cos_ath
    a_x = x_drive * a0 + c.mul(da, x_drive, "da_x") + x_coup * g0 + c.mul(dg, x_coup, "dg_x")

    h = bundle["params"]["h"]
    xd_n = xd + a_x * h
    thd_n = thd + a_th * h
    x_n = x + xd_n * h
    th_n = th + thd_n * h

    p_mat = [[int(v) for v in r] for r in (p_override if p_override is not None else bundle["p"])]
    base_c = int(c_override if c_override is not None else bundle["c"])
    level_c = int(Fraction(base_c) * level)
    eps_val = int(Fraction(level_c) * eps_ratio)
    limits = bundle["safe_limits"] if (p_override is None and c_override is None and level == 1) else {}
    safe = bounded_state(c, p_mat, level_c, limits) + within("u_pre", u_pre, u_lim)
    if use_clamp:
        safe += within("u_act", u_act, u_lim)
    return c.finish(
        name=name,
        out=[x_n, xd_n, th_n, thd_n],
        p=p_mat,
        c=level_c,
        eps=eps_val,
        rn=rho[0],
        m=rho[1],
        safe=safe,
    )


def quadrotor6d_uncertain_mass_length_loop(
    *,
    mass_rel_err: float = 0.10,
    length_rel_err: float = 0.10,
    controller_kind: str = "shipped",  # "shipped" | "linear" | "mlp"
    level: Fraction = Fraction(1),
    rho: Tuple[int, int] = (31, 5),
    eps_ratio: Fraction = Fraction(1, 64),
    actuator_error: Fraction = Fraction(0),
    sensor_error: Fraction = Fraction(0),
    p_override: Optional[Sequence[Sequence[int]]] = None,
    c_override: Optional[int] = None,
    linear_k_q20: Optional[Sequence[Sequence[int]]] = None,
    mlp_weights: Optional[Tuple[Sequence[Sequence[int]], Sequence[int], Sequence[Sequence[int]], Sequence[int]]] = None,
    name: str = "quadrotor6d_uncertain_ml",
) -> LiftedSystem:
    """Exact `LiftedSystem` for 6D Quadrotor with unknown mass `m in [1-dm, 1+dm]` and arm length `l in [1-dl, 1+dl]`."""
    if not (0.0 <= mass_rel_err < 0.9 and 0.0 <= length_rel_err < 0.9):
        raise ValueError("mass_rel_err and length_rel_err must be in [0, 0.9)")
    bundle = load_plant_bundle("quadrotor6d")
    k = bundle["params"]

    # Thrust gain g_u1 scales as 1/m; torque gain g_u2 = l*G2/I scales as 1/(m*l); gravity-pitch c_th_g scales as 1/l.
    d_invm_lo = _dyadic_floor(1.0 / (1.0 + mass_rel_err) - 1.0, 20)
    d_invm_hi = _dyadic_ceil(1.0 / (1.0 - mass_rel_err) - 1.0, 20)
    d_invml_lo = _dyadic_floor(1.0 / ((1.0 + mass_rel_err) * (1.0 + length_rel_err)) - 1.0, 20)
    d_invml_hi = _dyadic_ceil(1.0 / ((1.0 - mass_rel_err) * (1.0 - length_rel_err)) - 1.0, 20)
    d_invl_lo = _dyadic_floor(1.0 / (1.0 + length_rel_err) - 1.0, 20)
    d_invl_hi = _dyadic_ceil(1.0 / (1.0 - length_rel_err) - 1.0, 20)

    c = Circuit(ALL_STATES["quadrotor6d"])
    x, z, th, vx, vz, om = c.state
    s_in = [
        (si + c.disturbance(-sensor_error, sensor_error, f"ey{i}")) if sensor_error > 0 else si
        for i, si in enumerate(c.state)
    ]
    if controller_kind == "linear":
        if linear_k_q20 is None:
            raise ValueError("linear_k_q20 required")
        u = [lin_dot([_q(w) for w in row], s_in) for row in linear_k_q20]
    elif controller_kind == "mlp":
        if mlp_weights is None:
            raise ValueError("mlp_weights required")
        w1, b1, w2, b2 = mlp_weights
        u = relu_network(c, SimpleNamespace(w1=w1, b1=b1, w2=w2, b2=b2), s_in)
    else:
        u = relu_network(c, SimpleNamespace(w1=bundle["w1"], b1=bundle["b1"], w2=bundle["w2"], b2=bundle["b2"]), s_in)

    if actuator_error > 0:
        u = [ui + c.disturbance(-actuator_error, actuator_error, f"du{i}") for i, ui in enumerate(u)]

    d_invm = c.disturbance(d_invm_lo, d_invm_hi, "d_invm")
    d_invml = c.disturbance(d_invml_lo, d_invml_hi, "d_invml")
    d_invl = c.disturbance(d_invl_lo, d_invl_hi, "d_invl")

    th2 = c.mul(th, th, "th2")
    th3 = c.mul(th2, th, "th3")
    sin = th - th3 * k["c_sin3"]
    versin = th2 * k["c_cos2"]
    u1_sin = c.mul(u[0], sin, "u1_sin")
    u1_ver = c.mul(u[0], th2, "u1_th2") * k["c_cos2"]

    u1_sin_eff = u1_sin + c.mul(d_invm, u1_sin, "dm_u1sin")
    u1_z_raw = u[0] - u1_ver
    u1_z_eff = u1_z_raw + c.mul(d_invm, u1_z_raw, "dm_u1z")
    u2_eff = u[1] + c.mul(d_invml, u[1], "dml_u2")
    sin_om = sin + c.mul(d_invl, sin, "dl_sin")

    ax = -(sin * k["g"] + u1_sin_eff * k["g_u1"]) - vx * k["b_x"]
    az = u1_z_eff * k["g_u1"] - versin * k["g"] - vz * k["b_z"]
    aom = sin_om * k["c_th_g"] + u2_eff * k["g_u2"] - om * k["b_w"]
    h = k["h"]
    vx1, vz1, om1 = vx + ax * h, vz + az * h, om + aom * h
    out = [x + vx1 * h, z + vz1 * h, th + om1 * h, vx1, vz1, om1]

    p_mat = [[int(v) for v in r] for r in (p_override if p_override is not None else bundle["p"])]
    base_c = int(c_override if c_override is not None else bundle["c"])
    level_c = int(Fraction(base_c) * level)
    eps_val = int(Fraction(level_c) * eps_ratio)
    safe = bounded_state(c, p_mat, level_c, {})
    for j, (ui, cl) in enumerate(zip(u, bundle["u_clamps"])):
        safe += within(f"u{j + 1}", ui, cl)
    return c.finish(
        name=name,
        out=out,
        p=p_mat,
        c=level_c,
        eps=eps_val,
        rn=rho[0],
        m=rho[1],
        safe=safe,
    )


# ---------------------------------------------------------------------------
# Priority (4): Arbitrary-width MLP training (32+ ReLU, stdlib + optional GPU)
# ---------------------------------------------------------------------------
def train_mlp_controller(
    step_fn: Callable[[Sequence[float], Sequence[float]], Vec],
    p_mat: Mat,
    level: float,
    hidden: int,
    outputs: int,
    *,
    u_clamps: Sequence[float],
    with_bias: bool = False,
    seed: int = 1,
    steps: int = 1500,
    batch: int = 128,
    effort: float = 0.05,
    lr: float = 0.015,
    sharpness: float = 40.0,
) -> Tuple[List[List[int]], List[int], List[List[int]], List[int]]:
    """Train a 1-hidden-layer ReLU controller (arbitrary width `hidden`) in pure stdlib, quantized to Q4.11."""
    n = len(p_mat)
    rng = random.Random(seed)
    sampler = Sampler(p_mat, level, rng)
    unit_scale = [1.0 / math.sqrt(max(1e-12, p_mat[i][i])) for i in range(n)]
    w1 = [[rng.gauss(0.0, 1.0) / (unit_scale[i] * math.sqrt(n)) * min(unit_scale) for i in range(n)] for _ in range(hidden)]
    b1 = [0.05 * rng.gauss(0.0, 1.0) if with_bias else 0.0 for _ in range(hidden)]
    w2 = [[0.1 * rng.gauss(0.0, 1.0) / math.sqrt(max(1, hidden / 8.0)) for _ in range(hidden)] for _ in range(outputs)]
    b2 = [0.0 for _ in range(outputs)]

    # Linearized input sensitivity PB for fast exact gradient approximation on general nonlinear plants.
    _, b_lin = linearise(step_fn, n, outputs)
    b_cols = [[b_lin[i][j] for i in range(n)] for j in range(outputs)]
    pb = [[fdot(row, bc) for row in p_mat] for bc in b_cols]

    m1_w1 = [[0.0] * n for _ in range(hidden)]
    m2_w1 = [[0.0] * n for _ in range(hidden)]
    m1_b1 = [0.0] * hidden
    m2_b1 = [0.0] * hidden
    m1_w2 = [[0.0] * hidden for _ in range(outputs)]
    m2_w2 = [[0.0] * hidden for _ in range(outputs)]

    for t in range(1, steps + 1):
        xs, hs, gus, ratios = [], [], [], []
        for _ in range(batch):
            s = sampler(rng.random() ** 0.25)
            h = [max(fdot(row, s) + bi, 0.0) for row, bi in zip(w1, b1)]
            u = [fdot(row, h) + bi for row, bi in zip(w2, b2)]
            u_eff = [max(-cl, min(cl, ui)) for ui, cl in zip(u, u_clamps)]
            nxt = step_fn(s, u_eff)
            pn = [fdot(row, nxt) for row in p_mat]
            v0 = fdot(s, [fdot(row, s) for row in p_mat])
            v1 = fdot(nxt, pn)
            sat_pen = sum(max(0.0, abs(ui) - 0.95 * cl) ** 2 for ui, cl in zip(u, u_clamps))
            ratios.append((v1 + effort * fdot(u, u) + 5.0 * level * sat_pen) / max(1e-12, v0))
            gu = []
            for j in range(outputs):
                cl = u_clamps[j]
                sat_g = 0.0
                if abs(u[j]) > 0.95 * cl:
                    sat_g = 10.0 * level * (abs(u[j]) - 0.95 * cl) * (1.0 if u[j] > 0 else -1.0)
                gu.append((2.0 * (fdot(nxt, pb[j]) + effort * u[j]) + sat_g) / max(1e-12, v0))
            gus.append(gu)
            xs.append(s)
            hs.append(h)
        top = max(ratios)
        beta = sharpness * t / steps
        soft = [math.exp(max(-60.0, beta * (r - top))) for r in ratios]
        tot = sum(soft) or 1.0
        gus = [[g * wt / tot for g in gu] for gu, wt in zip(gus, soft)]
        gu_cols, h_cols, x_cols = transpose(gus), transpose(hs), transpose(xs)
        g_w2 = [[fdot(gu, hc) for hc in h_cols] for gu in gu_cols]
        w2t = transpose(w2)
        ghs = [[fdot(col, gu) if h[j] > 0.0 else 0.0 for j, col in enumerate(w2t)] for gu, h in zip(gus, hs)]
        gh_cols = transpose(ghs)
        g_w1 = [[fdot(gh, xc) for xc in x_cols] for gh in gh_cols]
        g_b1 = [sum(gh) for gh in gh_cols] if with_bias else [0.0] * hidden

        cur_lr = lr * min(1.0, 10.0 * t / steps) * 0.5 * (1.0 + math.cos(math.pi * t / steps)) + 1e-5
        for mat, grad, m1, m2 in ((w1, g_w1, m1_w1, m2_w1), (w2, g_w2, m1_w2, m2_w2)):
            for row, gr, a, b in zip(mat, grad, m1, m2):
                for i, gi in enumerate(gr):
                    a[i] = 0.9 * a[i] + 0.1 * gi
                    b[i] = 0.99 * b[i] + 0.01 * gi * gi
                    row[i] -= cur_lr * (a[i] / (1.0 - 0.9 ** t)) / (math.sqrt(b[i] / (1.0 - 0.99 ** t)) + 1e-8)
        if with_bias:
            for j, gi in enumerate(g_b1):
                m1_b1[j] = 0.9 * m1_b1[j] + 0.1 * gi
                m2_b1[j] = 0.99 * m2_b1[j] + 0.01 * gi * gi
                b1[j] -= cur_lr * (m1_b1[j] / (1.0 - 0.9 ** t)) / (math.sqrt(m2_b1[j] / (1.0 - 0.99 ** t)) + 1e-8)

    # Balance neuron scales and quantize to exact Q4.11 (`WEIGHT_STEP = 512`).
    w2t = transpose(w2)
    scales = [math.sqrt(max(1e-12, math.hypot(*col)) / max(1e-12, math.hypot(*row))) for row, col in zip(w1, w2t)]
    w1_q = [[_round_q411_int(v * sc) for v in row] for row, sc in zip(w1, scales)]
    b1_q = [_round_q411_int(bi * sc) if with_bias else 0 for bi, sc in zip(b1, scales)]
    w2_q = [[_round_q411_int(v / sc) for v, sc in zip(row, scales)] for row in w2]
    b2_q = [0] * outputs
    return w1_q, b1_q, w2_q, b2_q


def train_warmstart_mlp_controller(
    step_fns: Sequence[Callable[[Sequence[float], Sequence[float]], Vec]],
    p_mat: Mat,
    level: float,
    k_init: Sequence[Sequence[float]],
    hidden: int,
    *,
    u_clamps: Sequence[float],
    seed: int = 1,
    steps: int = 400,
    batch: int = 128,
    lr: float = 0.008,
    sharpness: float = 40.0,
    perturb_scale: float = 0.20,
) -> Tuple[List[List[int]], List[int], List[List[int]], List[int]]:
    """Train an equilibrium-preserving (`b1=0, b2=0`) Q4.11 ReLU controller warm-started at `K_init`.

    Initializes paired ReLU units `(w, -w)` so `pi_0(s) == K_init s` identically at step 0,
    then optimizes worst-case nonlinear Lyapunov ratio across all `step_fns` corners with exact
    finite-difference input sensitivities `dV/du`, keeping the best quantized Q4.11 checkpoint.
    """
    if hidden < 2 or hidden % 2 != 0:
        raise ValueError(f"hidden must be an even integer >= 2, got {hidden}")
    if not step_fns:
        raise ValueError("step_fns must be non-empty")
    n = len(p_mat)
    outputs = len(k_init)
    rng = random.Random(seed)
    sampler = Sampler(p_mat, level, rng)

    # Exact paired-ReLU warm start: ReLU(w.s) - ReLU(-w.s) == w.s.
    n_pairs = hidden // 2
    w1 = [[0.0] * n for _ in range(hidden)]
    w2 = [[0.0] * hidden for _ in range(outputs)]
    # Assign pairs across outputs (at least 1 pair per output if n_pairs >= outputs).
    pair_owner = [p % outputs for p in range(n_pairs)]
    counts = [sum(1 for ow in pair_owner if ow == j) for j in range(outputs)]
    state_scales = [1.0 / math.sqrt(max(1e-12, p_mat[i][i])) for i in range(n)]
    inv_state = [1.0 / max(1e-12, sc) for sc in state_scales]
    for p_idx, j in enumerate(pair_owner):
        cnt = max(1, counts[j])
        k_row = [float(v) for v in k_init[j]]
        kn = math.sqrt(sum(v * v for v in k_row)) or 1.0
        # Split k_row across the pairs assigned to output j, plus small orthogonal diversity.
        base_w = [v / cnt for v in k_row]
        if cnt > 1:
            pert = [rng.gauss(0.0, perturb_scale * kn / cnt) * (inv_state[i] / (sum(inv_state) / n)) for i in range(n)]
            w_p = [bw + pt for bw, pt in zip(base_w, pert)]
        else:
            w_p = base_w
        # Balance weight norms so both W1 and W2 sit cleanly inside Q4.11 range.
        wn = math.sqrt(sum(v * v for v in w_p)) or 1.0
        scale = math.sqrt(wn)
        w_scaled = [v / scale for v in w_p]
        i_pos = 2 * p_idx
        i_neg = 2 * p_idx + 1
        w1[i_pos] = list(w_scaled)
        w1[i_neg] = [-v for v in w_scaled]
        w2[j][i_pos] = scale
        w2[j][i_neg] = -scale
        # Correct any perturbation sum drift across pairs so step-0 matches K_init closely.
    # Re-normalize per-output linear part to match K_init exactly at step 0.
    for j in range(outputs):
        cur_k = [sum(w2[j][h] * w1[h][i] * 0.5 for h in range(hidden)) for i in range(n)]
        # Since pairs are symmetric (w1[2p+1] = -w1[2p], w2[2p+1] = -w2[2p]), linear map is sum_{p} w2[2p]*w1[2p].
        diff = [float(k_init[j][i]) - cur_k[i] for i in range(n)]
        first_p = next((p for p, ow in enumerate(pair_owner) if ow == j), 0)
        sc = w2[j][2 * first_p] if abs(w2[j][2 * first_p]) > 1e-9 else 1.0
        for i in range(n):
            w1[2 * first_p][i] += diff[i] / sc
            w1[2 * first_p + 1][i] -= diff[i] / sc

    def _quantize(w1_f: Mat, w2_f: Mat) -> Tuple[List[List[int]], List[int], List[List[int]], List[int]]:
        w2t = transpose(w2_f)
        scales = [
            math.sqrt(max(1e-12, math.hypot(*col)) / max(1e-12, math.hypot(*row)))
            for row, col in zip(w1_f, w2t)
        ]
        # Clamp per-neuron scale so Q4.11 weights stay within [-15.9, 15.9].
        w1_q: List[List[int]] = []
        w2_q_cols: List[List[int]] = []
        for idx_h, (row, col, sc) in enumerate(zip(w1_f, w2t, scales)):
            max_r = max((abs(v) for v in row), default=0.0)
            max_c = max((abs(v) for v in col), default=0.0)
            if max_r * sc > 15.0:
                sc = 15.0 / max_r
            if max_c / max(sc, 1e-12) > 15.0:
                sc = max_c / 15.0
            w1_q.append([_round_q411_int(v * sc) for v in row])
            w2_q_cols.append([_round_q411_int(v / max(sc, 1e-12)) for v in col])
        w2_q = [[w2_q_cols[h][j] for h in range(hidden)] for j in range(outputs)]
        return w1_q, [0] * hidden, w2_q, [0] * outputs

    # Fixed deterministic evaluation bank on ellipsoid boundary.
    eval_rng = random.Random(seed + 10007)
    eval_sampler = Sampler(p_mat, level, eval_rng)
    eval_pts = [eval_sampler(1.0) for _ in range(256)] + [eval_sampler(0.5) for _ in range(64)]

    def _eval_quant(wq: Tuple[List[List[int]], List[int], List[List[int]], List[int]]) -> float:
        w1q, _, w2q, _ = wq
        worst = 0.0
        inv_q = 1.0 / float(1 << 20)
        for s in eval_pts:
            h = [max(sum(wi * si for wi, si in zip(row, s)) * inv_q, 0.0) for row in w1q]
            u = [sum(wi * hi for wi, hi in zip(row, h)) * inv_q for row in w2q]
            u_eff = [max(-cl, min(cl, ui)) for ui, cl in zip(u, u_clamps)]
            v0 = fdot(s, [fdot(row, s) for row in p_mat])
            for sf in step_fns:
                nxt = sf(s, u_eff)
                v1 = fdot(nxt, [fdot(row, nxt) for row in p_mat])
                r = v1 / max(1e-12, v0)
                if r > worst:
                    worst = r
        return worst

    best_q = _quantize(w1, w2)
    best_worst = _eval_quant(best_q)

    # Adam optimization on worst-case softmax Lyapunov ratio with exact FD input gradients.
    m1_w1 = [[0.0] * n for _ in range(hidden)]
    m2_w1 = [[0.0] * n for _ in range(hidden)]
    m1_w2 = [[0.0] * hidden for _ in range(outputs)]
    m2_w2 = [[0.0] * hidden for _ in range(outputs)]
    du_eps = 1e-4

    for t in range(1, steps + 1):
        xs, hs, gus, ratios = [], [], [], []
        for _ in range(batch):
            s = sampler(1.0 if rng.random() < 0.7 else (rng.random() ** 0.25))
            h = [max(fdot(row, s), 0.0) for row in w1]
            u = [fdot(row, h) for row in w2]
            u_eff = [max(-cl, min(cl, ui)) for ui, cl in zip(u, u_clamps)]
            v0 = max(1e-12, fdot(s, [fdot(row, s) for row in p_mat]))
            # Pick worst corner among step_fns at this state s.
            worst_r = -1.0
            worst_sf = step_fns[0]
            for sf in step_fns:
                nxt = sf(s, u_eff)
                v1 = fdot(nxt, [fdot(row, nxt) for row in p_mat])
                r = v1 / v0
                if r > worst_r:
                    worst_r = r
                    worst_sf = sf
            sat_pen = sum(max(0.0, abs(ui) - 0.92 * cl) ** 2 for ui, cl in zip(u, u_clamps))
            ratios.append(worst_r + 2.0 * sat_pen)
            gu: List[float] = []
            for j in range(outputs):
                cl = u_clamps[j]
                up = list(u_eff)
                um = list(u_eff)
                up[j] = min(cl, u_eff[j] + du_eps)
                um[j] = max(-cl, u_eff[j] - du_eps)
                span = up[j] - um[j]
                if span > 1e-9:
                    np_s = worst_sf(s, up)
                    nm_s = worst_sf(s, um)
                    vp = fdot(np_s, [fdot(row, np_s) for row in p_mat])
                    vm = fdot(nm_s, [fdot(row, nm_s) for row in p_mat])
                    dv_du = (vp - vm) / (span * v0)
                else:
                    dv_du = 0.0
                sat_g = 0.0
                if abs(u[j]) > 0.92 * cl:
                    sat_g = 4.0 * (abs(u[j]) - 0.92 * cl) * (1.0 if u[j] > 0.0 else -1.0)
                gu.append(dv_du + sat_g)
            xs.append(s)
            hs.append(h)
            gus.append(gu)
        top = max(ratios)
        beta = sharpness * (0.25 + 0.75 * t / max(1, steps))
        soft = [math.exp(max(-60.0, beta * (r - top))) for r in ratios]
        tot = sum(soft) or 1.0
        gus = [[g * wt / tot for g in gu] for gu, wt in zip(gus, soft)]
        gu_cols, h_cols, x_cols = transpose(gus), transpose(hs), transpose(xs)
        g_w2 = [[fdot(gu, hc) for hc in h_cols] for gu in gu_cols]
        w2t = transpose(w2)
        ghs = [[fdot(col, gu) if h[j] > 0.0 else 0.0 for j, col in enumerate(w2t)] for gu, h in zip(gus, hs)]
        gh_cols = transpose(ghs)
        g_w1 = [[fdot(gh, xc) for xc in x_cols] for gh in gh_cols]

        cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * t / max(1, steps))) + 1e-5
        for mat, grad, m1, m2 in ((w1, g_w1, m1_w1, m2_w1), (w2, g_w2, m1_w2, m2_w2)):
            for row, gr, a, b in zip(mat, grad, m1, m2):
                for i, gi in enumerate(gr):
                    a[i] = 0.9 * a[i] + 0.1 * gi
                    b[i] = 0.99 * b[i] + 0.01 * gi * gi
                    row[i] -= cur_lr * (a[i] / (1.0 - 0.9 ** t)) / (math.sqrt(b[i] / (1.0 - 0.99 ** t)) + 1e-8)

        if t % max(1, steps // 4) == 0 or t == steps:
            cand_q = _quantize(w1, w2)
            cand_w = _eval_quant(cand_q)
            if cand_w < best_worst:
                best_worst = cand_w
                best_q = cand_q

    return best_q
