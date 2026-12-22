#!/usr/bin/env python3
"""A small semidefinite solver for certificate search (standard library only, never trusted).

Solves, for symmetric matrices given as sums of rank-two terms over a shared list of vectors,

    maximise t   subject to   T - sum_k x_k A_k - t I  is positive semidefinite,
                              x_k >= 0 for every inequality fact k (free for equalities).

It is a primal-dual predictor-corrector method (HKM direction). The matrices here are small
(tens of rows) while there are hundreds of facts, so the cost is dominated by the Schur
complement, whose entries reduce to products of a few precomputed inner products.

Floating point only ever *proposes* multipliers. ``control/lifted_search.py`` rounds them to
integers and the exact checker accepts or rejects the result.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from operator import mul as _mul
from typing import Callable, Dict, List, Optional, Sequence, Tuple

Vec = List[float]
Mat = List[List[float]]
# One term (coef, i, j) stands for coef * (v_i v_j^T + v_j v_i^T) / 2.
Term = Tuple[float, int, int]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(map(_mul, a, b))


def cholesky(a: Mat) -> Optional[Mat]:
    """Lower-triangular factor as ragged rows, or None if ``a`` is not positive definite."""
    rows: Mat = []
    for i, ai in enumerate(a):
        li: Vec = []
        for j in range(i):
            lj = rows[j]
            li.append((ai[j] - dot(li, lj)) / lj[j])
        d = ai[i] - dot(li, li)
        if not d > 0.0:
            return None
        li.append(math.sqrt(d))
        rows.append(li)
    return rows


def _columns(low: Mat) -> Mat:
    n = len(low)
    return [[low[k][i] for k in range(i, n)] for i in range(n)]


def cholesky_solve(low: Mat, cols: Mat, b: Sequence[float]) -> Vec:
    y: Vec = []
    for i, li in enumerate(low):
        y.append((b[i] - dot(li, y)) / li[i])
    x = [0.0] * len(y)
    for i in range(len(y) - 1, -1, -1):
        col = cols[i]
        x[i] = (y[i] - dot(col[1:], x[i + 1 :])) / col[0]
    return x


def spd_inverse(low: Mat) -> Mat:
    n = len(low)
    cols = _columns(low)
    out = []
    for j in range(n):
        e = [0.0] * n
        e[j] = 1.0
        out.append(cholesky_solve(low, cols, e))
    return [[(out[i][j] + out[j][i]) / 2 for j in range(n)] for i in range(n)]


def matmul(a: Mat, b: Mat) -> Mat:
    bt = list(zip(*b))
    return [[dot(r, c) for c in bt] for r in a]


@dataclass
class Solution:
    t: float
    x: List[float]
    gap: float
    iterations: int
    status: str


class MatrixProgram:
    """Problem data. Vectors are deduplicated because many facts share the same linear forms."""

    def __init__(self, dim: int):
        self.dim = dim
        self.vectors: List[Vec] = []
        self._ids: Dict[Tuple[float, ...], int] = {}
        self.target: List[Term] = []
        self.facts: List[List[Term]] = []
        self.inequality: List[bool] = []
        self.norms: List[float] = []

    def vector(self, v: Sequence[float]) -> int:
        key = tuple(v)
        if key not in self._ids:
            self._ids[key] = len(self.vectors)
            self.vectors.append(list(key))
        return self._ids[key]

    def matrix(self, terms: Sequence[Term]) -> Mat:
        n = self.dim
        out = [[0.0] * n for _ in range(n)]
        for c, a, b in terms:
            u, v = self.vectors[a], self.vectors[b]
            for i in range(n):
                ui, vi = 0.5 * c * u[i], 0.5 * c * v[i]
                if ui or vi:
                    row = out[i]
                    for j in range(n):
                        row[j] += ui * v[j] + vi * u[j]
        return out

    def add_fact(self, terms: Sequence[Term], inequality: bool) -> None:
        """Add a fact, scaled to unit Frobenius norm so that all multipliers are comparable."""
        m = self.matrix(terms)
        norm = math.sqrt(sum(dot(r, r) for r in m))
        if norm == 0.0:
            raise ValueError("fact with an all-zero matrix")
        self.facts.append([(c / norm, a, b) for c, a, b in terms])
        self.inequality.append(inequality)
        self.norms.append(norm)


def solve(
    program: MatrixProgram,
    *,
    iterations: int = 60,
    tolerance: float = 1e-7,
    good_enough: Optional[float] = None,
    log: Optional[Callable[[str], None]] = None,
) -> Solution:
    n, facts, ineq, vecs = program.dim, program.facts, program.inequality, program.vectors
    m = len(facts)
    lp = [k for k in range(m) if ineq[k]]
    target = program.matrix(program.target)
    fact_mats = [program.matrix(f) for f in facts]
    sparse = [
        [(i, [(j, v) for j, v in enumerate(row) if v]) for i, row in enumerate(a) if any(row)]
        for a in fact_mats
    ]

    def slack_matrix(x: Sequence[float], t: float) -> Mat:
        out = [r[:] for r in target]
        for xk, a in zip(x, sparse):
            if xk:
                for i, row in a:
                    oi = out[i]
                    for j, v in row:
                        oi[j] -= xk * v
        for i in range(n):
            out[i][i] -= t
        return out

    def apply(mat: Mat) -> Vec:
        """<A_k, mat> for each fact, then the trace (the row belonging to t)."""
        vals = [sum(dot([v for _, v in row], [mat[i][j] for j, _ in row]) for i, row in a) for a in sparse]
        vals.append(sum(mat[i][i] for i in range(n)))
        return vals

    size = max(1.0, math.sqrt(sum(dot(r, r) for r in target)))
    big = 10.0 * size
    x = [big if ineq[k] else 0.0 for k in range(m)]
    t = 0.0
    z = [[big * n if i == j else 0.0 for j in range(n)] for i in range(n)]
    xm = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    xi = {k: 1.0 for k in lp}
    b = [0.0] * m + [1.0]
    status, gap = "iteration_limit", float("inf")
    best: Optional[Tuple[float, List[float]]] = None
    it = 0
    nu = n + len(lp)
    slack = {k: x[k] for k in lp}
    for it in range(1, iterations + 1):
        low = cholesky(z)
        if low is None:
            status = "lost_definiteness"
            break
        zi = spd_inverse(low)
        exact = slack_matrix(x, t)
        rd = [[exact[i][j] - z[i][j] for j in range(n)] for i in range(n)]
        rd_lp = {k: x[k] - slack[k] for k in lp}
        rd_norm = math.sqrt(sum(dot(r, r) for r in rd) + sum(v * v for v in rd_lp.values()))
        ax = apply(xm)
        for k in lp:
            ax[k] -= xi[k]
        rp_norm = math.sqrt(sum((bi - ai) ** 2 for bi, ai in zip(b, ax)))
        mu = (sum(dot(xm[i], z[i]) for i in range(n)) + sum(xi[k] * slack[k] for k in lp)) / nu
        gap = mu * nu
        if rd_norm < 1e-9 * size and cholesky(exact) is not None and all(x[k] > 0 for k in lp):
            if best is None or t > best[0]:
                best = (t, list(x))
        if log:
            log(f"it {it:2d}  t {t:+.5e}  gap {gap:.2e}  rp {rp_norm:.1e}  rd {rd_norm:.1e}")
        if best and good_enough is not None and best[0] > good_enough and gap < 0.2 * abs(best[0]):
            status = "good_enough"
            break
        if gap < tolerance and rp_norm < 1e-6 and rd_norm < 1e-6 * size:
            status = "optimal"
            break
        # Schur complement: S_kl = tr(A_k Z^-1 A_l X), from inner products of the shared vectors.
        zv = [[dot(row, v) for row in zi] for v in vecs]
        xv = [[dot(row, v) for row in xm] for v in vecs]
        gz = [[dot(p, v) for v in vecs] for p in zv]
        gx = [[dot(p, v) for v in vecs] for p in xv]
        schur: Mat = []
        for k in range(m):
            row: Vec = [0.0] * (k + 1)
            for c, p, q in facts[k]:
                zp, zq, xp, xq = gz[p], gz[q], gx[p], gx[q]
                cc = 0.25 * c
                for l in range(k + 1):
                    acc = 0.0
                    for d, r, s in facts[l]:
                        acc += d * (zq[r] * xp[s] + zq[s] * xp[r] + zp[r] * xq[s] + zp[s] * xq[r])
                    row[l] += cc * acc
            if ineq[k]:
                row[k] += xi[k] / slack[k]
            schur.append(row)
        last: Vec = []
        for k in range(m):
            last.append(sum(0.5 * c * (dot(zv[p], xv[q]) + dot(zv[q], xv[p])) for c, p, q in facts[k]))
        last.append(sum(dot(zi[i], xm[i]) for i in range(n)))
        schur.append(last)
        reg = 1e-13 * max(schur[i][i] for i in range(m + 1))
        fac = None
        while fac is None and reg < 1e6:
            fac = cholesky([row[:-1] + [row[-1] + reg] for row in schur])
            reg = reg * 100 + 1e-300
        if fac is None:
            status = "singular_schur"
            break
        cols = _columns(fac)
        zi_rd_x = matmul(matmul(zi, rd), xm)

        def direction(target_mu: float, corr: Optional[Mat], corr_lp: Dict[int, float]):
            rhs_mat = [[zi_rd_x[i][j] - target_mu * zi[i][j] + (corr[i][j] if corr else 0.0) for j in range(n)] for i in range(n)]
            rhs = [bi + ai for bi, ai in zip(b, apply([[(rhs_mat[i][j] + rhs_mat[j][i]) / 2 for j in range(n)] for i in range(n)]))]
            for k in lp:
                rhs[k] -= (rd_lp[k] * xi[k] - target_mu + corr_lp.get(k, 0.0)) / slack[k]
            dy = cholesky_solve(fac, cols, rhs)
            dz = [r[:] for r in rd]
            for dk, a in zip(dy, sparse):
                if dk:
                    for i, row in a:
                        di = dz[i]
                        for j, v in row:
                            di[j] -= dk * v
            for i in range(n):
                dz[i][i] -= dy[-1]
            zdzx = matmul(matmul(zi, dz), xm)
            dx = [[target_mu * zi[i][j] - xm[i][j] - zdzx[i][j] - (corr[i][j] if corr else 0.0) for j in range(n)] for i in range(n)]
            dx = [[(dx[i][j] + dx[j][i]) / 2 for j in range(n)] for i in range(n)]
            ds = {k: rd_lp[k] + dy[k] for k in lp}
            dxi = {k: (target_mu - corr_lp.get(k, 0.0) - xi[k] * ds[k]) / slack[k] - xi[k] for k in lp}
            return dy, dz, dx, ds, dxi

        def longest(mat: Mat, step: Mat, vals: Dict[int, float], dvals: Dict[int, float]) -> float:
            a = 1.0
            for k in lp:
                if dvals[k] < 0:
                    a = min(a, -0.95 * vals[k] / dvals[k])
            while a > 1e-9:
                if cholesky([[mat[i][j] + a * step[i][j] for j in range(n)] for i in range(n)]) is not None:
                    return a
                a *= 0.8
            return 0.0

        dy, dz, dx, ds, dxi = direction(0.0, None, {})
        ap, ad = longest(xm, dx, xi, dxi), longest(z, dz, slack, ds)
        mu_aff = (
            sum(dot([xm[i][j] + ap * dx[i][j] for j in range(n)], [z[i][j] + ad * dz[i][j] for j in range(n)]) for i in range(n))
            + sum((xi[k] + ap * dxi[k]) * (slack[k] + ad * ds[k]) for k in lp)
        ) / nu
        sigma = min(1.0, max(1e-3, (mu_aff / mu) ** 2)) if mu_aff > 0 else 1e-3
        corr = matmul(matmul(zi, dz), dx)
        dy, dz, dx, ds, dxi = direction(sigma * mu, corr, {k: ds[k] * dxi[k] for k in lp})
        ap, ad = longest(xm, dx, xi, dxi), longest(z, dz, slack, ds)
        ap, ad = min(1.0, 0.95 * ap) if ap < 1 else 1.0, min(1.0, 0.95 * ad) if ad < 1 else 1.0
        if max(ap, ad) < 1e-7:
            status = "stalled"
            break
        for i in range(n):
            xm[i] = [v + ap * d for v, d in zip(xm[i], dx[i])]
            z[i] = [v + ad * d for v, d in zip(z[i], dz[i])]
        for k in lp:
            xi[k] += ap * dxi[k]
            slack[k] += ad * ds[k]
        x = [v + ad * d for v, d in zip(x, dy)]
        t += ad * dy[-1]
    if best is None:
        return Solution(float("-inf"), x, gap, it, status)
    return Solution(best[0], best[1], gap, it, status)
