#!/usr/bin/env python3
"""Train small bias-free ReLU controllers without any third-party package.

The plant equations are the ones that are certified later (``lifted_systems.PLANTS``), here
evaluated on ordinary floats. Training follows the gradient of the closed loop itself: for
``V(s) = s' P s`` the network minimises the worst decrease ratio ``V(s_next) / V(s)`` over an
ellipsoid. No demonstrations and no linear controller are imitated; the linear-quadratic
problem is only used to choose ``P``.

Without biases the controller satisfies ``u(k s) = k u(s)`` for ``k >= 0``, so the origin stays
an exact equilibrium and convergence can be certified all the way down to it.

The recipes below use five hidden neurons for four outputs. Without biases a linear law would
need eight (a pair ``relu(x) - relu(-x)`` per output), so these controllers are no linear laws in
disguise. Without biases five is also the least possible for these energies: while no neuron
fires, ``V`` grows in a four-dimensional space of states, and it takes five vectors to positively
span four dimensions. (With biases four neurons would do: always active, they copy a linear law.)

    python -m control.lifted_train --out control/lifted_networks.json

Everything here is a proposal (``KERNEL_AUTHORITY == 0``). The certificate is found by
``control/lifted_search.py`` and checked by the Lean kernel.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from operator import mul as _mul
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from control.lifted_sdp import Mat, Vec, cholesky, dot, matmul, spd_inverse
from control.lifted_systems import NETWORKS_PATH, NETWORKS_SCHEMA, PLANTS, STATES, Floats

KERNEL_AUTHORITY = 0
WEIGHT_STEP = 512  # Q4.11 weights in units of 2^-20

Step = Callable[[Sequence[float], Sequence[float]], Vec]


def plant_step(name: str, params: Dict[str, float]) -> Step:
    f = PLANTS[name]
    return lambda s, u: f(Floats(s), params, u)


def linearise(step: Step, n: int, m: int, size: float = 1e-6) -> Tuple[Mat, Mat]:
    """Jacobians of one step at the origin, by central differences."""

    def column(i: int) -> Vec:
        def at(v: float) -> Vec:
            z = [v if j == i else 0.0 for j in range(n + m)]
            return step(z[:n], z[n:])

        return [(p - q) / (2 * size) for p, q in zip(at(size), at(-size))]

    cols = [column(i) for i in range(n + m)]
    return [[cols[j][i] for j in range(n)] for i in range(n)], [[cols[n + j][i] for j in range(m)] for i in range(n)]


def transpose(a: Mat) -> Mat:
    return [list(r) for r in zip(*a)]


def decrease_matrix(a: Mat, b: Mat, state_size: Sequence[float], effort: float, rate: float) -> Mat:
    """P of the linear-quadratic problem for (a, b) / sqrt(rate): V shrinks at least by ``rate`` per step."""
    n, m = len(a), len(b[0])
    k = 1 / math.sqrt(rate)
    a, b = [[v * k for v in r] for r in a], [[v * k for v in r] for r in b]
    at, bt = transpose(a), transpose(b)
    q = [1 / v**2 for v in state_size]
    p = [[q[i] if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(4000):
        pa, pb = matmul(p, a), matmul(p, b)
        s = matmul(bt, pb)
        for i in range(m):
            s[i][i] += effort
        gain = matmul(spd_inverse(cholesky(s) or []), matmul(bt, pa))
        new = matmul(at, [[pa[i][j] - dot(pb[i], [g[j] for g in gain]) for j in range(n)] for i in range(n)])
        new = [[(new[i][j] + new[j][i]) / 2 + (q[i] if i == j else 0.0) for j in range(n)] for i in range(n)]
        moved = max(abs(new[i][j] - p[i][j]) for i in range(n) for j in range(n))
        p = new
        if moved < 1e-10 * max(p[i][i] for i in range(n)):
            break
    return p


class Policy:
    """``u = W2 relu(W1 s)``"""

    def __init__(self, w1: Mat, w2: Mat):
        self.w1, self.w2 = w1, w2

    def __call__(self, s: Sequence[float]) -> Vec:
        h = [max(sum(map(_mul, row, s)), 0.0) for row in self.w1]
        return [sum(map(_mul, row, h)) for row in self.w2]

    def quantised(self) -> Tuple[List[List[int]], List[List[int]]]:
        """Balanced, rounded Q4.11 weights in units of 2^-20."""
        scale = [math.sqrt(math.hypot(*c) / max(1e-12, math.hypot(*r))) for r, c in zip(self.w1, transpose(self.w2))]
        q = lambda v: max(-32768, min(32767, round(v * 2048))) * WEIGHT_STEP
        w1 = [[q(v * k) for v in r] for r, k in zip(self.w1, scale)]
        w2 = [[q(v / k) for v, k in zip(r, scale)] for r in self.w2]
        return w1, w2


class Sampler:
    """Random states with V(s) = level * radius^2."""

    def __init__(self, p: Mat, level: float, rng: random.Random):
        low = cholesky([[v / level for v in r] for r in p])
        if low is None:
            raise ValueError("P is not positive definite")
        inv = [[0.0] * len(p) for _ in p]  # inverse of the transposed factor
        for j in range(len(p)):
            for i in range(j, -1, -1):
                inv[i][j] = ((1.0 if i == j else 0.0) - sum(low[k][i] * inv[k][j] for k in range(i + 1, j + 1))) / low[i][i]
        self.map, self.rng = inv, rng

    def __call__(self, radius: float) -> Vec:
        g = [self.rng.gauss(0, 1) for _ in self.map]
        k = radius / math.hypot(*g)
        g = [v * k for v in g]
        return [sum(map(_mul, r, g)) for r in self.map]


def train(
    step: Step, p: Mat, level: float, hidden: int, outputs: int, *, seed: int, steps: int = 1500, batch: int = 128,
    effort: float = 0.0, rate: float = 0.01, sharpness: float = 60.0, log: Optional[Callable[[str], None]] = None,
) -> Policy:
    """Minimise a soft maximum of (V(s_next) + effort |u|^2) / V(s) over {V <= level} with Adam."""
    n, rng = len(p), random.Random(seed)
    sample = Sampler(p, level, rng)
    unit = [1.0 / math.sqrt(p[i][i]) for i in range(n)]
    w1 = [[rng.gauss(0, 1) / (unit[i] * math.sqrt(n)) * min(unit) for i in range(n)] for _ in range(hidden)]
    w2 = [[0.1 * rng.gauss(0, 1) for _ in range(hidden)] for _ in range(outputs)]
    zero = [0.0] * outputs
    base = [step([0.0] * n, [1.0 if j == m else 0.0 for j in range(outputs)]) for m in range(outputs)]  # s_next is affine in u
    pb = [[sum(map(_mul, r, b)) for r in p] for b in base]
    net = Policy(w1, w2)
    moments = [[[0.0] * len(r) for r in w] for w in (w1, w1, w2, w2)]
    for t in range(1, steps + 1):
        xs, hs, gus, ratios = [], [], [], []
        for _ in range(batch):
            s = sample(rng.random() ** 0.25)
            h = [max(sum(map(_mul, row, s)), 0.0) for row in w1]
            u = [sum(map(_mul, row, h)) for row in w2]
            nxt = step(s, u)
            pn = [sum(map(_mul, r, nxt)) for r in p]
            v0 = sum(map(_mul, s, [sum(map(_mul, r, s)) for r in p]))
            ratios.append((sum(map(_mul, nxt, pn)) + effort * dot(u, u)) / v0)
            gus.append([2 * (sum(map(_mul, nxt, b)) + effort * um) / v0 for b, um in zip(pb, u)])
            xs.append(s)
            hs.append(h)
        top = max(ratios)
        beta = sharpness * t / steps
        soft = [math.exp(beta * (r - top)) for r in ratios]
        total = sum(soft)
        gus = [[g * k / total for g in gu] for gu, k in zip(gus, soft)]
        gu_cols, h_cols, x_cols = transpose(gus), transpose(hs), transpose(xs)
        g2 = [[sum(map(_mul, gu, h)) for h in h_cols] for gu in gu_cols]
        w2t = transpose(w2)
        ghs = [[sum(map(_mul, col, gu)) if h[j] > 0 else 0.0 for j, col in enumerate(w2t)] for gu, h in zip(gus, hs)]
        g1 = [[sum(map(_mul, gh, x)) for x in x_cols] for gh in transpose(ghs)]
        lr = rate * min(1.0, 10 * t / steps) * 0.5 * (1 + math.cos(math.pi * t / steps)) + 1e-5
        for w, g, m1, m2 in ((w1, g1, *moments[:2]), (w2, g2, *moments[2:])):
            for row, gr, a, b in zip(w, g, m1, m2):
                for i, gi in enumerate(gr):
                    a[i] = 0.9 * a[i] + 0.1 * gi
                    b[i] = 0.99 * b[i] + 0.01 * gi * gi
                    row[i] -= lr * (a[i] / (1 - 0.9**t)) / (math.sqrt(b[i] / (1 - 0.99**t)) + 1e-8)
        if log and (t % max(1, steps // 10) == 0 or t == 1):
            log(f"  step {t}: mean ratio {sum(ratios) / batch:.4f}, worst {top:.4f}")
    return net


def worst_ratio(step: Step, p: Mat, level: float, policy: Callable[[Sequence[float]], Vec], seed: int = 1, starts: int = 40) -> float:
    """Largest V(s_next) / V(s) found by random search with local improvement."""
    rng = random.Random(seed)
    sample = Sampler(p, level, rng)

    def ratio(s: Vec) -> float:
        nxt = step(s, policy(s))
        value = lambda v: sum(map(_mul, v, [sum(map(_mul, r, v)) for r in p]))
        return value(nxt) / value(s)

    best = 0.0
    for _ in range(starts):
        s = max((sample(1.0) for _ in range(30)), key=ratio)
        top, width = ratio(s), 0.5
        for _ in range(300):
            d = sample(width)
            c = [a + b for a, b in zip(s, d)]
            v = sum(map(_mul, c, [sum(map(_mul, r, c)) for r in p]))
            c = [x * math.sqrt(level / v) for x in c]
            now = ratio(c)
            if now > top:
                s, top = c, now
            else:
                width = max(0.01, width * 0.97)
        best = max(best, top)
    return best


# ---------------------------------------------------------------------------
# The two networks of ``control/lifted_networks.json``
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Recipe:
    """Everything a training run depends on. Numbers with ``_q20`` are in units of 2^-20."""

    params_q20: Dict[str, int]  # plant constants of control/clf_cbf_crown_nd.py
    limits_q20: Dict[str, int]  # the unsafe set is |state| > limit for these states
    state_size: Tuple[float, ...]  # typical state sizes: weights 1/size^2 of the linear-quadratic problem
    lqr_effort: float
    lqr_rate: float
    hidden: int = 5
    outputs: int = 4
    seed: int = 1
    steps: int = 2500
    batch: int = 128
    train_effort: float = 0.3


_UNIT = 1 << 20
RECIPES = {
    "plaquette4q8d": Recipe(
        params_q20={
            "h_q20": _UNIT // 8, "gamma_deph_q20": _UNIT // 8, "gamma_t1_q20": _UNIT, "j_zz_q20": _UNIT // 64,
            "kappa_q20": _UNIT // 64, "b_ctrl_q20": _UNIT, "u_sat_q20": 4 * _UNIT,
        },
        limits_q20={x: 225 * 1024 for x in ("x1", "x2", "x3", "x4")},  # 0.2197; the GPU recipe asks for 0.22
        state_size=(0.25,) * 8, lqr_effort=0.02, lqr_rate=0.9, train_effort=0.1, seed=3,
    ),
    "quadrotor3d12d": Recipe(
        params_q20={
            "h_q20": _UNIT // 8, "g_q20": _UNIT // 4, "kd_q20": _UNIT // 2, "k_gyro_q20": _UNIT // 64,
            "k_grav_pitch_q20": _UNIT // 4, "b_t_q20": _UNIT, "b_tau_q20": _UNIT, "u_sat_q20": 4 * _UNIT,
        },
        limits_q20={"phi": 204 * 1024, "theta": 204 * 1024},  # 0.1992 rad; the GPU recipe asks for 0.20
        state_size=(3.0, 3.0, 3.0, 0.3, 0.3, 0.6, 1.8, 1.8, 1.8, 0.6, 0.6, 0.6), lqr_effort=2.0, lqr_rate=0.94,
    ),
}
ENERGY_ONE = 1 << 12  # the certified region is {s' P s <= ENERGY_ONE} with integer P


def build_network(name: str, recipe: Optional[Recipe] = None, log: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Train one controller. The region is the largest energy ellipsoid inside the state limits."""
    r = recipe or RECIPES[name]
    n = len(STATES[name])
    step = plant_step(name, {k.removesuffix("_q20"): v / _UNIT for k, v in r.params_q20.items()})
    a, b = linearise(step, n, r.outputs)
    p = decrease_matrix(a, b, r.state_size, r.lqr_effort, r.lqr_rate)
    inv = spd_inverse(cholesky(p) or [])
    limits = [(STATES[name].index(x), (1 - 2**-9) * v / _UNIT) for x, v in r.limits_q20.items()]
    level = min(v * v / inv[i][i] for i, v in limits)
    p = [[round(v / level * ENERGY_ONE) for v in row] for row in p]
    pf = [[float(v) for v in row] for row in p]
    net = train(
        step, pf, float(ENERGY_ONE), r.hidden, r.outputs, seed=r.seed, steps=r.steps, batch=r.batch,
        effort=r.train_effort * ENERGY_ONE / level, log=log,
    )
    w1, w2 = net.quantised()
    rounded = Policy([[v / _UNIT for v in row] for row in w1], [[v / _UNIT for v in row] for row in w2])
    worst = worst_ratio(step, pf, float(ENERGY_ONE), rounded, starts=12)
    return {
        "worst_sampled_decrease_ratio": round(worst, 4), "w1_q20": w1, "w2_q20": w2, "p": p, "c": ENERGY_ONE,
        "recipe": asdict(r),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Train the lifted-certificate controllers (about 10 s, standard library only).")
    ap.add_argument("--out", default=str(NETWORKS_PATH))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(len(RECIPES)) as pool:
        nets = dict(zip(RECIPES, pool.map(build_network, RECIPES)))
    for name, net in nets.items():
        print(f"{name}: worst sampled V(s_next)/V(s) = {net['worst_sampled_decrease_ratio']}")
    text = json.dumps({"schema": NETWORKS_SCHEMA, "networks": nets}, indent=1)
    text = re.sub(r"\[([-\d.,\s]+)\]", lambda m: "[" + " ".join(m[1].split()) + "]", text)  # one row per line
    out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
