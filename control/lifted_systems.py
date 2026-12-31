#!/usr/bin/env python3
"""The Forge's closed loops written as lifted circuits (exact, standard library only).

``trained_loop`` rebuilds the three Phase-2 systems from the *trained* Q4.11 networks and
plant parameters embedded in ``control/polytope_crown_6d.py``. Nothing is retyped: every
weight, bias and plant constant is read from that bundle, so a certificate for these
circuits is a statement about the shipped controllers.

``network_loop`` does the same for the 8D plaquette and the 12D quadrotor with the networks of
``control/lifted_networks.json`` (trained by ``control/lifted_train.py``).

``CERTIFIED_LOOPS`` lists every claim that has a kernel-checked certificate.
"""
from __future__ import annotations

import json
from fractions import Fraction
from functools import lru_cache
from math import isqrt
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from control.lifted_certificate import Circuit, Lin, LiftedSystem
from control.polytope_crown_6d import ControlCertSpec, MLPNQ411, SYSTEM_NAMES, load_certified_system
from control.polytope_crown_nd import CartPoleCertSpec, MLP4Q411, load_certified_cartpole4d

KERNEL_AUTHORITY = 0
NETWORKS_PATH = Path(__file__).resolve().parent / "lifted_networks.json"
NETWORKS_SCHEMA = "physproof-lifted-networks/v1"
Q20 = 1 << 20
TRAINED_LOOPS = SYSTEM_NAMES
# The certificates of control/clf_cbf_crown_nd.py call |x1| or |phi| from 40000 / 2^20 on unsafe,
# its training recipe |x1| ... |x4| from 0.22 and |phi|, |theta| from 0.2.
STRICT_LIMIT = Fraction(39, 1024)
Params = Mapping[str, Fraction]  # plant constants; ordinary floats during training


def _q(v: int) -> Fraction:
    return Fraction(v, Q20)


def dot(coeffs: Sequence[Fraction], xs: Sequence[Lin]) -> Lin:
    out = Lin({})
    for k, x in zip(coeffs, xs):
        out = out + x * k
    return out


def relu_network(circuit: Circuit, net: MLPNQ411, inputs: Sequence[Lin]) -> List[Lin]:
    """The one-hidden-layer controller exactly as trained, without the output clamp."""
    hidden = [
        circuit.relu(dot([_q(w) for w in row], inputs) + _q(b), f"r{i}")
        for i, (row, b) in enumerate(zip(net.w1, net.b1))
    ]
    return [dot([_q(w) for w in row], hidden) + _q(b) for row, b in zip(net.w2, net.b2)]


def _quadrotor6d(c: Circuit, k: Params, u: Sequence[Lin]) -> List[Lin]:
    x, z, th, vx, vz, om = c.state
    th2 = c.mul(th, th, "th2")
    th3 = c.mul(th2, th, "th3")
    sin = th - th3 * k["c_sin3"]
    versin = th2 * k["c_cos2"]
    u1_sin = c.mul(u[0], sin, "u1_sin")
    u1_ver = c.mul(u[0], th2, "u1_th2") * k["c_cos2"]
    ax = -(sin * k["g"] + u1_sin * k["g_u1"]) - vx * k["b_x"]
    az = (u[0] - u1_ver) * k["g_u1"] - versin * k["g"] - vz * k["b_z"]
    aom = sin * k["c_th_g"] + u[1] * k["g_u2"] - om * k["b_w"]
    h = k["h"]
    vx1, vz1, om1 = vx + ax * h, vz + az * h, om + aom * h
    return [x + vx1 * h, z + vz1 * h, th + om1 * h, vx1, vz1, om1]


def _symplectic4d(c: Circuit, k: Params, u: Sequence[Lin]) -> List[Lin]:
    q1, q2, p1, p2 = c.state

    def force(a: Lin, b: Lin, tag: str) -> Tuple[Lin, Lin]:
        a2, b2 = c.mul(a, a, f"a2{tag}"), c.mul(b, b, f"b2{tag}")
        fa = a * k["w1_sq"] + b * k["kappa"] + c.mul(a2 * k["alpha"] + b2 * k["beta"], a, f"fa{tag}")
        fb = b * k["w2_sq"] + a * k["kappa"] + c.mul(b2 * k["alpha"] + a2 * k["beta"], b, f"fb{tag}")
        return -fa, -fb

    h, hh = k["h"], k["h_half"]
    fa0, fb0 = force(q1, q2, "0")
    p1h = p1 + (fa0 + u[0] * k["b1"]) * hh
    p2h = p2 + (fb0 + u[0] * k["b2"]) * hh
    q1n, q2n = q1 + p1h * h, q2 + p2h * h
    fa1, fb1 = force(q1n, q2n, "1")
    return [q1n, q2n, p1h + (fa1 + u[0] * k["b1"]) * hh, p2h + (fb1 + u[0] * k["b2"]) * hh]


def _lindblad2q4d(c: Circuit, k: Params, u: Sequence[Lin]) -> List[Lin]:
    q1, q2, q3, q4 = c.state
    r2 = Lin({})
    for i, qi in enumerate(c.state):
        r2 = r2 + c.mul(qi, qi, f"sq{i}")
    u1, u2 = u
    u1e = u1 - c.mul(r2, u1, "r2u1") * k["c_curv"]
    u2e = u2 - c.mul(r2, u2, "r2u2") * k["c_curv"]
    rq = [c.mul(r2, qi, f"r2q{i}") for i, qi in enumerate(c.state)]
    wd, jc, gl, gd = k["omega_d"], k["j_coup"], k["gamma_leak"], k["gamma_deph"]
    g1, g2, cb, ck = k["g1"], k["g2"], k["c_bi"], k["c_kerr"]
    f1 = q2 * wd + q4 * jc + q1 * gl + u1e * g1 + c.mul(u1, q3, "u1q3") * cb - rq[1] * ck
    f2 = -(q1 * wd) - q3 * jc - q2 * gd + u1e * g2 - c.mul(u1, q4, "u1q4") * cb + rq[0] * ck
    f3 = q2 * jc + q4 * wd + q3 * gl + u2e * g1 - c.mul(u2, q2, "u2q2") * cb - rq[3] * ck
    f4 = -(q1 * jc) - q3 * wd - q4 * gd + u2e * g2 + c.mul(u2, q1, "u2q1") * cb + rq[2] * ck
    h = k["h"]
    return [q1 + f1 * h, q2 + f2 * h, q3 + f3 * h, q4 + f4 * h]


def _plaquette4q8d(c: Circuit, k: Params, u: Sequence[Lin]) -> List[Lin]:
    out: List[Lin] = []
    for q in range(4):
        x, y = c.state[2 * q], c.state[2 * q + 1]
        x_next, y_prev = c.state[(2 * q + 2) % 8], c.state[(2 * q - 1) % 8]
        r2 = c.mul(x, x, f"xx{q}") + c.mul(y, y, f"yy{q}")
        dx = x * k["gamma_deph"] - y * k["j_zz"] + x_next * (k["j_zz"] / 2) - c.mul(r2, x, f"r2x{q}") * k["kappa"]
        dy = x * k["j_zz"] - y * k["gamma_t1"] - y_prev * (k["j_zz"] / 2) - c.mul(r2, y, f"r2y{q}") * k["kappa"]
        out += [x + (dx + u[q] * k["b_ctrl"]) * k["h"], y + (dy + u[q] * (k["b_ctrl"] / 4)) * k["h"]]
    return out


def _quadrotor3d12d(c: Circuit, k: Params, u: Sequence[Lin]) -> List[Lin]:
    x, y, z, phi, theta, psi, vx, vy, vz, p, q, r = c.state
    thrust, tau_x, tau_y, tau_z = u
    g, kd, h = k["g"], k["kd"], k["h"]
    tilt2 = c.mul(phi, phi, "phi2") + c.mul(theta, theta, "theta2")
    ax, ay = theta * g - vx * kd, -(phi * g) - vy * kd
    az = thrust * k["b_t"] - tilt2 * (g / 2) - vz * kd
    dp = phi * k["k_grav_pitch"] + tau_x * k["b_tau"] + c.mul(q, r, "qr") * k["k_gyro"]
    dq = theta * k["k_grav_pitch"] + tau_y * k["b_tau"] - c.mul(p, r, "pr") * k["k_gyro"]
    dr = tau_z * k["b_tau"] - r * kd
    rates = (vx, vy, vz, p, q, r, ax, ay, az, dp, dq, dr)
    return [s + ds * h for s, ds in zip(c.state, rates)]


def _cartpole4d(c: Circuit, k: Params, u: Sequence[Lin]) -> List[Lin]:
    x, xd, th, thd = c.state
    th2 = c.mul(th, th, "th2")
    th3 = c.mul(th2, th, "th3")
    sin_th = th - th3 * k["c_sin3"]
    thd2 = c.mul(thd, thd, "thd2")
    cent = c.mul(sin_th, thd2, "cent")
    cos_u = u[0] - c.mul(th2, u[0], "th2_u") * k["c_cos2"]
    cos_cent = cent - c.mul(th2, cent, "th2_cent") * k["c_cos2"]
    a_th = (
        sin_th * k["c_th_g"]
        - cos_u * k["c_th_u"]
        - cos_cent * k["c_th_c"]
        - thd * k["c_th_d"]
    )
    cos_ath = a_th - c.mul(th2, a_th, "th2_ath") * k["c_cos2"]
    a_x = (
        u[0] * k["c_x_u"]
        + cent * k["c_x_c"]
        - cos_ath * k["c_x_th"]
        - xd * k["c_x_d"]
    )
    h = k["h"]
    xd1 = xd + a_x * h
    thd1 = thd + a_th * h
    return [x + xd1 * h, xd1, th + thd1 * h, thd1]


PLANTS = {
    "quadrotor6d": _quadrotor6d, "symplectic4d": _symplectic4d, "lindblad2q4d": _lindblad2q4d,
    "plaquette4q8d": _plaquette4q8d, "quadrotor3d12d": _quadrotor3d12d, "cartpole4d": _cartpole4d,
}
STATES = {
    "quadrotor6d": ("x", "z", "theta", "vx", "vz", "omega"),
    "symplectic4d": ("q1", "q2", "p1", "p2"),
    "lindblad2q4d": ("q1", "q2", "q3", "q4"),
    "plaquette4q8d": ("x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"),
    "quadrotor3d12d": ("x", "y", "z", "phi", "theta", "psi", "vx", "vy", "vz", "p", "q", "r"),
    "cartpole4d": ("x", "xd", "th", "thd"),
}


class Floats:
    """Stands in for :class:`Circuit` to run the same plant equations on ordinary numbers."""

    def __init__(self, state: Sequence[float]):
        self.state = state

    @staticmethod
    def mul(a: float, b: float, name: str) -> float:
        return a * b


def within(name: str, x: Lin, limit: Fraction) -> List[Tuple[str, Lin]]:
    return [(f"{name} <= {float(limit):g}", limit - x), (f"-{float(limit):g} <= {name}", x + limit)]


def squared_reach(p: Sequence[Sequence[int]], c: int) -> List[Fraction]:
    """The largest ``s_i^2`` on the region ``s' P s <= c`` for every coordinate, that is ``c (P^-1)_ii``.

    Raises ``ValueError`` unless ``P`` is positive definite, because the region is unbounded then.
    """
    n = len(p)
    rows = [[Fraction(v) for v in row] + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(p)]
    if any(p[i][j] != p[j][i] for i in range(n) for j in range(i)):
        raise ValueError("the energy matrix is not symmetric")
    for i in range(n):
        if rows[i][i] <= 0:
            raise ValueError("the energy matrix is not positive definite")
        rows[i] = [v / rows[i][i] for v in rows[i]]
        for j in range(n):
            if j != i and rows[j][i]:
                rows[j] = [a - rows[j][i] * b for a, b in zip(rows[j], rows[i])]
    return [c * rows[i][n + i] for i in range(n)]


def bounded_state(circuit: Circuit, p: Sequence[Sequence[int]], c: int, limits: Mapping[str, Fraction]) -> List[Tuple[str, Lin]]:
    """A limit for every state coordinate: the given one, else its reach plus about 1%.

    With these rows the theorem says that the region is bounded. Without them it would also hold
    for an energy with negative directions, in which the state may grow without limit.
    """
    rows = []
    for name, x, square in zip(circuit.state_names, circuit.state, squared_reach(p, c)):
        reach = Fraction(isqrt(int(square * Fraction(10201, 10000) * 4096**2)) + 1, 4096)
        rows += within(name, x, limits.get(name, reach))
    return rows


def trained_loop(
    name: str,
    *,
    level: Fraction = Fraction(1),
    rho: Tuple[int, int] = (15, 4),
    eps_ratio: Fraction = Fraction(1, 1024),
    spec: ControlCertSpec | None = None,
) -> LiftedSystem:
    """Closed loop of a Phase-2 system on ``{V <= level * published sublevel}``.

    The output clamp is left out of the circuit. Instead ``|u| <= clamp`` is part of the
    claim (``safe`` rows), so on certified trajectories the clamp never acts and the loop
    with and without it are the same loop. The other ``safe`` rows bound every coordinate.
    """
    spec = spec or load_certified_system(name)[0]
    c = Circuit(STATES[name])
    u = relu_network(c, spec.controller, c.state)
    out = PLANTS[name](c, {key: _q(v) for key, v in spec.params.items()}, u)
    # V keeps the published integer matrix P (scale 2^20); one more factor 2^20 makes c exact.
    level_c = Fraction(spec.sublevel_c) * level * Q20
    p = [[v * Q20 for v in row] for row in spec.p_mat]
    safe = bounded_state(c, p, int(level_c), {})
    safe += [row for i, (ui, clamp) in enumerate(zip(u, spec.u_clamps_q20)) for row in within(f"u{i + 1}", ui, _q(clamp))]
    return c.finish(
        name=name,
        out=out,
        p=p,
        c=int(level_c),
        eps=int(level_c * eps_ratio),
        rn=rho[0],
        m=rho[1],
        safe=safe,
    )


@lru_cache(maxsize=1)
def load_networks() -> Dict[str, Any]:
    data = json.loads(NETWORKS_PATH.read_text(encoding="utf-8"))
    if data.get("schema") != NETWORKS_SCHEMA:
        raise ValueError(f"{NETWORKS_PATH.name} does not follow {NETWORKS_SCHEMA}")
    return data["networks"]


def network_loop(
    name: str,
    *,
    rho: Tuple[int, int],
    eps_ratio: Fraction = Fraction(0),
    actuator_error: Fraction = Fraction(0),
    limit: Optional[Fraction] = None,
    network: Mapping[str, Any] | None = None,
) -> LiftedSystem:
    """Closed loop of a network from ``lifted_networks.json`` on its region ``s' P s <= c``.

    ``safe`` bounds the guarded states by the limits of the training recipe, every other state by
    its reach, and every command by ``u_sat``. A smaller ``limit`` for the guarded states shrinks
    the region until they keep it; the final level ``eps`` stays where it was.

    With ``actuator_error`` every command may be off by up to that much, differently in every
    step. This covers the rounding of the integer controller, see :func:`integer_runtime_error`.
    """
    net = network or load_networks()[name]
    recipe = net["recipe"]
    k = {key.removesuffix("_q20"): _q(v) for key, v in recipe["params_q20"].items()}
    c = Circuit(STATES[name])
    weights = SimpleNamespace(w1=net["w1_q20"], b1=[0] * len(net["w1_q20"]), w2=net["w2_q20"], b2=[0] * len(net["w2_q20"]))
    u = relu_network(c, weights, c.state)
    if actuator_error:
        u = [ui + c.disturbance(-actuator_error, actuator_error, f"d{i + 1}") for i, ui in enumerate(u)]
    out = PLANTS[name](c, k, u)
    limits, level = {x: _q(v) for x, v in recipe["limits_q20"].items()}, net["c"]
    if limit is not None:
        limits = dict.fromkeys(limits, limit)
        inside = (limit * Fraction(511, 512)) ** 2  # room for the certificate
        level = min(int(inside / s) for x, s in zip(STATES[name], squared_reach(net["p"], 1)) if x in limits)
    safe = bounded_state(c, net["p"], level, limits)
    safe += [row for i, ui in enumerate(u) for row in within(f"u{i + 1}", ui, k["u_sat"])]
    return c.finish(
        name=name, out=out, p=net["p"], c=level, eps=int(net["c"] * eps_ratio), rn=rho[0], m=rho[1], safe=safe,
    )


def integer_runtime_error(net: Mapping[str, Any]) -> Fraction:
    """Bound on |u_integer - u_ideal| for ``Q411Mlp.eval_q20`` on states rounded to 2^-20.

    Every floor division and every rounded state coordinate is off by less than one unit, and
    a ReLU does not enlarge errors.
    """
    hidden = [1 + _q(sum(abs(v) for v in row)) for row in net["w1_q20"]]
    return max(_q(1) * (1 + sum(_q(abs(v)) * e for v, e in zip(row, hidden))) for row in net["w2_q20"])


def cartpole_integer_runtime_error(ctrl: MLP4Q411 | None = None) -> Fraction:
    """Exact rational triangle-inequality upper bound on |raw_integer / 2^20 - u_ideal(s)| for the shipped CartPole MLP.

    Covers Euclidean floor division (/ 2^20) on all 8 hidden neurons and the output layer, plus
    Q20 sensor quantization error |x_j / 2^20 - s_j| <= 2^-20. ReLU is 1-Lipschitz.
    """
    ctrl = ctrl or load_certified_cartpole4d()[0].controller
    hidden = [1 + _q(sum(abs(w) for w in row)) for row in ctrl.w1]
    return _q(1) * (1 + sum(_q(abs(w)) * e for w, e in zip(ctrl.w2, hidden)))


def cartpole_loop(
    *,
    rho: Tuple[int, int] = (31, 5),
    eps: int = 1073,
    actuator_error: Fraction = Fraction(1, 1024),
    spec: CartPoleCertSpec | None = None,
) -> LiftedSystem:
    """Closed loop of the shipped 4 -> 8 -> 1 Q4.11 CartPole controller on its published ellipsoid.

    Models the shipped controller's floor rounding and Q20 sensor quantization via a pre-clamp
    disturbance ``|d_u| <= actuator_error`` (default 1/1024, over 32x the proved triangle-inequality
    upper bound ``65095823 / 2^41``), followed by the explicit two-ReLU output clamp
    ``clamp(v, 4) = 4 - relu(8 - relu(v + 4))`` matching ``CartPoleBytecode.cartpoleNet``.
    """
    spec = spec or load_certified_cartpole4d()[0]
    p = spec.params
    c = Circuit(STATES["cartpole4d"])
    ctrl = spec.controller
    min_err = cartpole_integer_runtime_error(ctrl)
    if actuator_error < min_err:
        raise ValueError(
            f"actuator_error {actuator_error} is smaller than exact worst-case integer rounding error {min_err}"
        )
    hidden = [
        c.relu(dot([_q(w) for w in row], c.state) + _q(b), f"r{i}")
        for i, (row, b) in enumerate(zip(ctrl.w1, ctrl.b1))
    ]
    u_raw = dot([_q(w) for w in ctrl.w2], hidden) + _q(ctrl.b2)
    u_in = u_raw + c.disturbance(-actuator_error, actuator_error, "d_u") if actuator_error else u_raw
    u_bnd = _q(p.u_clamp)
    cl1 = c.relu(u_in + u_bnd, "cl1")
    cl2 = c.relu(2 * u_bnd - cl1, "cl2")
    u = u_bnd - cl2
    params = {
        "h": _q(p.h), "c_th_g": _q(p.c_th_g), "c_th_u": _q(p.c_th_u),
        "c_th_c": _q(p.c_th_c), "c_th_d": _q(p.c_th_d), "c_x_u": _q(p.c_x_u),
        "c_x_c": _q(p.c_x_c), "c_x_th": _q(p.c_x_th), "c_x_d": _q(p.c_x_d),
        "c_sin3": _q(p.c_sin3), "c_cos2": _q(p.c_cos2),
    }
    out = _cartpole4d(c, params, [u])
    p_mat = [list(row) for row in spec.p_mat]
    level_c = int(spec.sublevel_c)
    safe = bounded_state(c, p_mat, level_c, {})
    safe += within("u_in", u_in, u_bnd)
    safe += within("u", u, u_bnd)
    return c.finish(
        name="cartpole4d",
        out=out,
        p=p_mat,
        c=level_c,
        eps=int(eps),
        rn=rho[0],
        m=rho[1],
        safe=safe,
    )


def _trained(name: str) -> Callable[[], LiftedSystem]:
    return lambda: trained_loop(name, rho=(31, 5), eps_ratio=Fraction(1, 100))


CERTIFIED_LOOPS: Dict[str, Callable[[], LiftedSystem]] = {
    **{name: _trained(name) for name in TRAINED_LOOPS},
    "cartpole4d": cartpole_loop,
    "plaquette4q8d": lambda: network_loop("plaquette4q8d", rho=(13, 4)),
    "plaquette4q8d_robust": lambda: network_loop(
        "plaquette4q8d", rho=(7, 3), eps_ratio=Fraction(1, 1024), actuator_error=Fraction(1, 1024)
    ),
    "plaquette4q8d_strict": lambda: network_loop(
        "plaquette4q8d", rho=(7, 3), eps_ratio=Fraction(1, 1024), actuator_error=Fraction(1, 1024), limit=STRICT_LIMIT
    ),
    "quadrotor3d12d": lambda: network_loop("quadrotor3d12d", rho=(61, 6)),
    "quadrotor3d12d_robust": lambda: network_loop(
        "quadrotor3d12d", rho=(61, 6), eps_ratio=Fraction(1, 1024), actuator_error=Fraction(1, 1024)
    ),
    "quadrotor3d12d_strict": lambda: network_loop(
        "quadrotor3d12d", rho=(61, 6), eps_ratio=Fraction(1, 1024), actuator_error=Fraction(1, 1024), limit=STRICT_LIMIT
    ),
}
