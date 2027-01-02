#!/usr/bin/env python3
"""ORDER-5e (Round 8): Can a Weighted Count of the 4-Event Posets Alone Test the 2D Flat Diamond
Without Knowing Left From Right?

Pure Python >= 3.10 standard library at module top level (`pyproject.toml` `dependencies = []`,
`KERNEL_AUTHORITY == 0`, zero PII / zero local paths / zero hostnames). Heavy numerical and GPU
verification steps lazily import `numpy`, `scipy`, and `torch` only when `--run-numerical` or
`--run-gpu` is invoked.

MAIN MATHEMATICAL FINDING (POSITIVE RESOLUTION OF ORDER-5e):
Let mu be any 2D copula on [0, 1]^2 (uniform marginals, CDF F(x, y) = mu([0, x] x [0, y])),
G(x, y) = F(x, y) - x*y, and let Phi(x, y) be the doubly-centered periodic discrepancy:
    Phi(x, y) = G(x, y) - int_0^1 G(x, v) dv - int_0^1 G(u, y) du + int_0^1 int_0^1 G(u, v) du dv
              = int_0^1 int_0^1 B_1({x - u}) B_1({y - v}) dmu(u, v),
where B_1(t) = t - 1/2 on [0, 1).

For 4 i.i.d. draws V_1, V_2, V_3, V_4 ~ mu, let Z(V_i, V_j) = +1 if V_i and V_j are causally
comparable (V_i < V_j or V_j < V_i) and -1 if incomparable (spacelike). Z depends ONLY on the
undirected comparability graph of the 4-event poset (neither left-vs-right nor past-vs-future).
The 4-cycle comparability trace statistic
    T(mu) := E[Z(V_1, V_2) Z(V_2, V_3) Z(V_3, V_4) Z(V_4, V_1)] - 1/9
           = (4/9) * (w* . p(mu)),
with integer poset-class weights w*_c = +2 on the 7 parity-uniform comparability-graph classes
(E_4, 2K_2, K_{1,3}, C_4, K_3+K_1, K_4; 8 permutations total) and w*_c = -1 on the remaining
9 classes (16 permutations total), satisfies the exact elementary sum-of-squares identity:
    T(mu) = 96 * int int Phi(x, y)^2 dx dy
          + 64 * int int Phi(x, y)^2 dmu(x, y)
          + 32 * (int int Phi(x, y) dmu(x, y))^2
          + 16 * int int int int (Phi(x_1, y_2) + Phi(x_2, y_1))^2 dmu(x_1, y_1) dmu(x_2, y_2)
         >= 96 * int int Phi(x, y)^2 dx dy >= 0,
with equality T(mu) = 0 if and only if Phi = 0 everywhere, if and only if mu = Unif([0, 1]^2).

Every computer-checked number emitted by this module is labelled "computed, not proved"
(`kernel_authority == 0`) until formalized and checked in the Lean 4 kernel.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

from guards.pple_receipt import find_pii_or_local_paths

# ---------------------------------------------------------------------------
# Constants & Epistemic Metadata
# ---------------------------------------------------------------------------
KERNEL_AUTHORITY: int = 0
SCHEMA_ORDER5E_RECEIPT: str = "physproof-r8-order-5e-search/v1"
EPISTEMIC_LABEL: str = "computed_not_proved"
EPISTEMIC_BANNER: str = "computed, not proved"

PERMS_S4: tuple[tuple[int, int, int, int], ...] = tuple(itertools.permutations(range(4)))
PERM_TO_IDX: dict[tuple[int, int, int, int], int] = {p: i for i, p in enumerate(PERMS_S4)}
INV_PERMS_S4: tuple[tuple[int, int, int, int], ...] = tuple(
    tuple(sorted(range(4), key=lambda k, s=s: s[k])) for s in PERMS_S4
)


# ---------------------------------------------------------------------------
# Pure-Stdlib Combinatorial & Exact Rational Core
# ---------------------------------------------------------------------------
def order_key(s: Sequence[int]) -> tuple[int, ...]:
    """Canonical adjacency tuple of the 2D partial order induced by permutation s in S_4."""
    r = [[int(i < j and s[i] < s[j]) for j in range(4)] for i in range(4)]
    return max(
        tuple(r[p[i]][p[j]] for i in range(4) for j in range(4))
        for p in PERMS_S4
    )


def build_poset_catalog() -> dict[str, Any]:
    """Classify all 24 permutations in S_4 into the K = 16 unlabelled 4-event 2D posets."""
    keys = [order_key(s) for s in PERMS_S4]
    orders = sorted(set(keys))
    cls_of_perm = [orders.index(k) for k in keys]
    num_classes = len(orders)

    classes: list[dict[str, Any]] = []
    rev_cls: list[int] = [0] * num_classes
    for c in range(num_classes):
        member_idxs = [i for i in range(24) if cls_of_perm[i] == c]
        s0 = PERMS_S4[member_idxs[0]]
        s_rev = tuple(3 - s0[3 - i] for i in range(4))
        rev_cls[c] = cls_of_perm[PERM_TO_IDX[s_rev]]
        # Undirected comparability degrees
        degs = sorted(
            sum(
                1
                for j in range(4)
                if j != i and ((i < j and s0[i] < s0[j]) or (j < i and s0[j] < s0[i]))
            )
            for i in range(4)
        )
        edges = sum(degs) // 2
        parity_uniform = len({d % 2 for d in degs}) == 1
        # Bergsma-Dassios separated-pairing concordance on each member:
        bd_vals = [
            2 if ({PERMS_S4[i][0], PERMS_S4[i][1]} in ({0, 1}, {2, 3})) else -1
            for i in member_idxs
        ]
        # Interleaved-pairing concordance (4-cycle Z trace) on each member:
        c4_vals = [z4_cycle_exact(PERMS_S4[i]) for i in member_idxs]
        assert len(set(c4_vals)) == 1
        w_star_val = 2 if parity_uniform else -1
        assert Fraction(4, 9) * w_star_val == c4_vals[0] - Fraction(1, 9)
        classes.append(
            {
                "class_id": c,
                "size": len(member_idxs),
                "patterns": ["".join(str(v + 1) for v in PERMS_S4[i]) for i in member_idxs],
                "comparable_pairs": edges,
                "comparability_degrees": degs,
                "parity_uniform": parity_uniform,
                "time_reversal_class": rev_cls[c],
                "w_star": w_star_val,
                "tr4_value": str(c4_vals[0]),
                "bd_tau_star_values": bd_vals,
                "bd_tau_star_splits_class": len(set(bd_vals)) > 1,
            }
        )

    w_star = [entry["w_star"] for entry in classes]
    p_unif = [Fraction(entry["size"], 24) for entry in classes]
    assert sum(w_star[c] * p_unif[c] for c in range(num_classes)) == 0
    return {
        "num_perms": 24,
        "num_classes": num_classes,
        "cls_of_perm": cls_of_perm,
        "rev_cls": rev_cls,
        "w_star": w_star,
        "p_unif_exact": [str(v) for v in p_unif],
        "classes": classes,
    }


def z4_cycle_exact(s: Sequence[int]) -> Fraction:
    """Exact average of Z(i1,i2)Z(i2,i3)Z(i3,i4)Z(i4,i1) over the 3 distinct 4-cycles on {0,1,2,3}."""
    z = [[0] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            if i != j:
                comp = (i < j and s[i] < s[j]) or (j < i and s[j] < s[i])
                z[i][j] = 1 if comp else -1
    tot = (
        z[0][1] * z[1][2] * z[2][3] * z[3][0]
        + z[0][1] * z[1][3] * z[3][2] * z[2][0]
        + z[0][2] * z[2][1] * z[1][3] * z[3][0]
    )
    return Fraction(tot, 3)


def z_graph_stat_exact(edge_list: Sequence[tuple[int, int]], cls_of_perm: Sequence[int]) -> list[Fraction]:
    """Exact expectation of prod_{(a,b) in edge_list} Z(v_a, v_b) on each of the 16 poset classes."""
    v24: list[Fraction] = []
    for s in PERMS_S4:
        z = [[0] * 4 for _ in range(4)]
        for i in range(4):
            for j in range(4):
                if i != j:
                    z[i][j] = 1 if ((i < j and s[i] < s[j]) or (j < i and s[j] < s[i])) else -1
        tot = 0
        for p in PERMS_S4:
            prod = 1
            for a, b in edge_list:
                prod *= z[p[a]][p[b]]
            tot += prod
        v24.append(Fraction(tot, 24))
    out: list[Fraction] = []
    for c in range(16):
        vals = [v24[i] for i in range(24) if cls_of_perm[i] == c]
        assert len(set(vals)) == 1
        out.append(vals[0])
    return out


def rational_nullspace(mat: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    """Exact reduced row-echelon nullspace basis over Q."""
    nrows = len(mat)
    ncols = len(mat[0])
    a = [list(row) for row in mat]
    pivots: list[int] = []
    r = 0
    for col in range(ncols):
        piv = None
        for i in range(r, nrows):
            if a[i][col] != 0:
                piv = i
                break
        if piv is None:
            continue
        a[r], a[piv] = a[piv], a[r]
        inv = Fraction(1) / a[r][col]
        a[r] = [v * inv for v in a[r]]
        for i in range(nrows):
            if i != r and a[i][col] != 0:
                f = a[i][col]
                a[i] = [a[i][j] - f * a[r][j] for j in range(ncols)]
        pivots.append(col)
        r += 1
    free_cols = [c for c in range(ncols) if c not in pivots]
    basis: list[list[Fraction]] = []
    for fc in free_cols:
        vec = [Fraction(0)] * ncols
        vec[fc] = Fraction(1)
        for i, pc in enumerate(pivots):
            vec[pc] = -a[i][fc]
        basis.append(vec)
    return basis


def exact_symbolic_nullspace_analysis(cls_of_perm: Sequence[int]) -> dict[str, Any]:
    """Exact rational analysis of first-order gradient nullspace and zero M_AA (O(xi*eta) symbol) subspace."""
    num_classes = 16
    # A1_poly[p][a] = coeff of x^a in (x^p/p!)((1-x)^(3-p)/(3-p)!)
    a1_poly = [
        [Fraction(1, 6), Fraction(-1, 2), Fraction(1, 2), Fraction(-1, 6)],
        [Fraction(0), Fraction(1, 2), Fraction(-1), Fraction(1, 2)],
        [Fraction(0), Fraction(0), Fraction(1, 2), Fraction(-1, 2)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(1, 6)],
    ]
    eq_rows: list[list[Fraction]] = []
    # Constant zero-mean at Unif
    eq_rows.append([Fraction(sum(1 for x in cls_of_perm if x == c)) for c in range(num_classes)])
    # Mixed x^a y^b (a, b in 1..3) first-order gradient vanishing
    for a in range(1, 4):
        for b in range(a, 4):
            row = [Fraction(0)] * num_classes
            for m, s in enumerate(PERMS_S4):
                c = cls_of_perm[m]
                for p in range(4):
                    row[c] += 24 * a1_poly[p][a] * a1_poly[s[p]][b]
            eq_rows.append(row)

    n_grad = rational_nullspace(eq_rows)

    # Skew-tensor high-frequency O(xi*eta) symbol M_AA[c][p][r] for p, r in {0, 1, 2}
    m_aa = [[[Fraction(0) for _ in range(3)] for _ in range(3)] for _ in range(num_classes)]
    m_ss = [[[Fraction(0) for _ in range(3)] for _ in range(3)] for _ in range(num_classes)]
    for m, s in enumerate(PERMS_S4):
        c = cls_of_perm[m]
        for p in range(3):
            sp, sq = s[p], s[p + 1]
            if abs(sp - sq) == 1:
                r = min(sp, sq)
                sgn = 1 if sp < sq else -1
                m_ss[c][p][r] += Fraction(24)
                m_aa[c][p][r] += Fraction(24 * sgn)

    aa_rows = list(eq_rows)
    for p in range(3):
        for r in range(3):
            aa_rows.append([m_aa[c][p][r] for c in range(num_classes)])
    n_zero_aa = rational_nullspace(aa_rows)

    # Verify exact bijection between span(n_zero_aa) and span{Tr(T_Z^4) - 1/9, tau^2, K4}
    tr4_vec = [v - Fraction(1, 9) for v in z_graph_stat_exact([(0, 1), (1, 2), (2, 3), (3, 0)], cls_of_perm)]
    tau2_vec = z_graph_stat_exact([(0, 1), (2, 3)], cls_of_perm)
    k4_vec = z_graph_stat_exact([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)], cls_of_perm)

    # Verify all three satisfy every equation in aa_rows identically!
    for name, vec in [("Tr(T_Z^4)-1/9", tr4_vec), ("tau^2", tau2_vec), ("K4", k4_vec)]:
        for row in aa_rows:
            assert sum(row[c] * vec[c] for c in range(num_classes)) == 0, f"{name} failed aa_rows"

    # Compute exact leading M_SS(x, y) polynomial weight for Tr(T_Z^4) - 1/9, tau^2, K4:
    # w_0(x) = (1-x)/2, w_1(x) = 1/2, w_2(x) = x/2
    w_poly = [
        [Fraction(1, 2), Fraction(-1, 2)],
        [Fraction(1, 2), Fraction(0)],
        [Fraction(0), Fraction(1, 2)],
    ]
    leading_ss: dict[str, list[list[str]]] = {}
    for name, vec in [("Tr(T_Z^4)-1/9", tr4_vec), ("tau^2", tau2_vec), ("K4", k4_vec)]:
        poly = [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]]
        for p in range(3):
            for r in range(3):
                coef = sum(vec[c] * m_ss[c][p][r] for c in range(num_classes))
                for a in range(2):
                    for b in range(2):
                        poly[a][b] += coef * w_poly[p][a] * w_poly[r][b]
        leading_ss[name] = [[str(poly[a][b]) for b in range(2)] for a in range(2)]

    # Scale n_zero_aa basis to primitive integer vectors
    int_basis: list[list[int]] = []
    for vec in n_zero_aa:
        lcm_d = math.lcm(*[v.denominator for v in vec])
        iv = [int(v * lcm_d) for v in vec]
        g = math.gcd(*[abs(x) for x in iv if x != 0])
        int_basis.append([x // g for x in iv])

    return {
        "grad_nullspace_dim": len(n_grad),
        "zero_m_aa_subspace_dim": len(n_zero_aa),
        "zero_m_aa_integer_basis": int_basis,
        "canonical_basis_exact": {
            "Tr_TZ4_minus_1_9": [str(v) for v in tr4_vec],
            "tau_sq": [str(v) for v in tau2_vec],
            "K4_perm_sign": [str(v) for v in k4_vec],
        },
        "leading_m_ss_poly_coeffs_xy": leading_ss,
    }


def bernoulli1_frac(t: Fraction) -> Fraction:
    """Periodic first Bernoulli polynomial B_1({t}) = (t mod 1) - 1/2."""
    return (t - math.floor(t)) - Fraction(1, 2)


def bernoulli2_frac(t: Fraction) -> Fraction:
    """Second Bernoulli polynomial B_2(t) = t^2 - t + 1/6."""
    return t * t - t + Fraction(1, 6)


def verify_bernoulli_lemmas_exact(num_triples: int = 200) -> dict[str, Any]:
    """Exact Fraction verification of Lemmas 1a-1d of the elementary real-space proof."""
    # Deterministic rational triples (no external RNG needed)
    checked_1abd = 0
    for k in range(num_triples):
        p = 97
        i1 = (17 * k + 3) % p
        i2 = (31 * k + 29) % p
        i3 = (53 * k + 61) % p
        if len({i1, i2, i3}) < 3:
            continue
        a, b, c = Fraction(i1, p), Fraction(i2, p), Fraction(i3, p)
        t = abs(a - b)
        # Lemma 1a: (1 - 2|t|)^2 = 1/3 + 4 B_2(|t|)
        assert (1 - 2 * t) ** 2 == Fraction(1, 3) + 4 * bernoulli2_frac(t)
        # Lemma 1b: (1 - 2|a - b|) * sign(b - a) = 2 * B_1({a - b})
        sgn = 1 if b > a else -1
        assert (1 - 2 * t) * sgn == 2 * bernoulli1_frac(a - b)
        # Lemma 1d: cyclic B_1 product identity
        lhs = (
            bernoulli1_frac(a - b) * bernoulli1_frac(b - c)
            + bernoulli1_frac(b - c) * bernoulli1_frac(c - a)
            + bernoulli1_frac(c - a) * bernoulli1_frac(a - b)
        )
        rhs = -Fraction(1, 2) * (
            bernoulli2_frac(abs(a - b))
            + bernoulli2_frac(abs(b - c))
            + bernoulli2_frac(abs(c - a))
        )
        assert lhs == rhs
        checked_1abd += 1

    # Lemma 1c: exact symbolic integration of int_0^1 B_1({x1 - u}) B_1({x2 - u}) du = (1/2) B_2(|x1 - x2|)
    def int_lin_prod(lo: Fraction, hi: Fraction, c1: Fraction, c2: Fraction) -> Fraction:
        return (
            c1 * c2 * (hi - lo)
            - (c1 + c2) * (hi * hi - lo * lo) / 2
            + (hi**3 - lo**3) / 3
        )

    checked_1c = 0
    h = Fraction(1, 2)
    for i1 in range(1, 15):
        for i2 in range(i1 + 1, 16):
            x1, x2 = Fraction(i1, 17), Fraction(i2, 17)
            val = (
                int_lin_prod(Fraction(0), x1, x1 - h, x2 - h)
                + int_lin_prod(x1, x2, 1 + x1 - h, x2 - h)
                + int_lin_prod(x2, Fraction(1), 1 + x1 - h, 1 + x2 - h)
            )
            assert val == Fraction(1, 2) * bernoulli2_frac(x2 - x1)
            checked_1c += 1

    return {
        "lemma_1abd_exact_triples_passed": checked_1abd,
        "lemma_1c_exact_pairs_passed": checked_1c,
    }


def checkerboard_p24_exact(m_rat: Sequence[Sequence[Fraction]]) -> list[Fraction]:
    """Exact 24-pattern probabilities in Q for an m x m doubly-stochastic checkerboard copula."""
    m = len(m_rat)
    for r in range(m):
        assert sum(m_rat[r]) == Fraction(1, m)
    for c in range(m):
        assert sum(m_rat[r][c] for r in range(m)) == Fraction(1, m)

    t_rat: dict[tuple[int, int, int, int], Fraction] = {}
    for r0 in range(m):
        for r1 in range(r0, m):
            for r2 in range(r1, m):
                for r3 in range(r2, m):
                    vals = (r0, r1, r2, r3)
                    denom = 1
                    run = 1
                    for a in range(1, 4):
                        if vals[a] == vals[a - 1]:
                            run += 1
                        else:
                            denom *= math.factorial(run)
                            run = 1
                    denom *= math.factorial(run)
                    t_rat[vals] = Fraction(1, denom)

    t1: dict[tuple[int, int, int, int], Fraction] = {}
    for (r0, r1, r2, r3), tv in t_rat.items():
        for c0 in range(m):
            v = tv * m_rat[r0][c0]
            if v:
                key = (r1, r2, r3, c0)
                t1[key] = t1.get(key, Fraction(0)) + v
    t2: dict[tuple[int, int, int, int], Fraction] = {}
    for (r1, r2, r3, c0), tv in t1.items():
        for c1 in range(m):
            v = tv * m_rat[r1][c1]
            if v:
                key = (r2, r3, c0, c1)
                t2[key] = t2.get(key, Fraction(0)) + v
    t3: dict[tuple[int, int, int, int], Fraction] = {}
    for (r2, r3, c0, c1), tv in t2.items():
        for c2 in range(m):
            v = tv * m_rat[r2][c2]
            if v:
                key = (r3, c0, c1, c2)
                t3[key] = t3.get(key, Fraction(0)) + v
    u_ten: dict[tuple[int, int, int, int], Fraction] = {}
    for (r3, c0, c1, c2), tv in t3.items():
        for c3 in range(m):
            v = tv * m_rat[r3][c3]
            if v:
                key = (c0, c1, c2, c3)
                u_ten[key] = u_ten.get(key, Fraction(0)) + v

    p24: list[Fraction] = []
    for inv in INV_PERMS_S4:
        ps = Fraction(0)
        for cs, tv in t_rat.items():
            orig = [0, 0, 0, 0]
            for k in range(4):
                orig[inv[k]] = cs[k]
            uv = u_ten.get(tuple(orig), Fraction(0))
            if uv:
                ps += tv * uv
        p24.append(24 * ps)
    assert sum(p24) == 1
    return p24


def verify_exact_sos_identity_rational(m_rat: Sequence[Sequence[Fraction]], label: str) -> dict[str, Any]:
    """Verify Tr(T_Z^4) - 1/9 == 128 I_dxdy + 64 I_dmu + 32 I_mean^2 + 32 I_cross in EXACT Q!"""
    m = len(m_rat)
    p24 = checkerboard_p24_exact(m_rat)
    c4_rat = [z4_cycle_exact(s) for s in PERMS_S4]
    tr4 = sum(p24[i] * c4_rat[i] for i in range(24))
    lhs = tr4 - Fraction(1, 9)

    # Exact piecewise bilinear Phi_cdf on each cell [r/m, (r+1)/m] x [c/m, (c+1)/m]
    g_cell: list[list[tuple[Fraction, Fraction, Fraction, Fraction]]] = []
    for r in range(m):
        row_g: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
        for c in range(m):
            f00 = sum(m_rat[a][b] for a in range(r) for b in range(c))
            r_rc = sum(m_rat[r][b] for b in range(c))
            c_rc = sum(m_rat[a][c] for a in range(r))
            row_g.append(
                (
                    f00 - Fraction(r * c, m * m),
                    r_rc - Fraction(c, m * m),
                    c_rc - Fraction(r, m * m),
                    m_rat[r][c] - Fraction(1, m * m),
                )
            )
        g_cell.append(row_g)

    a0 = [sum((g_cell[r][c][0] + g_cell[r][c][2] / 2) / m for c in range(m)) for r in range(m)]
    a1 = [sum((g_cell[r][c][1] + g_cell[r][c][3] / 2) / m for c in range(m)) for r in range(m)]
    b0 = [sum((g_cell[r][c][0] + g_cell[r][c][1] / 2) / m for r in range(m)) for c in range(m)]
    b1 = [sum((g_cell[r][c][2] + g_cell[r][c][3] / 2) / m for r in range(m)) for c in range(m)]
    c_mean = sum(a0[r] + a1[r] / 2 for r in range(m)) / m

    phi_cell = [
        [
            (
                g_cell[r][c][0] - a0[r] - b0[c] + c_mean,
                g_cell[r][c][1] - a1[r],
                g_cell[r][c][2] - b1[c],
                g_cell[r][c][3],
            )
            for c in range(m)
        ]
        for r in range(m)
    ]

    # Verify Lemma 2 (Phi_conv == Phi_cdf) at 4 interior rational test points
    def int_b1_cell(x: Fraction, r_idx: int) -> Fraction:
        lo = Fraction(r_idx, m)
        hi = Fraction(r_idx + 1, m)
        base = (x + Fraction(1, 2)) * (hi - lo) - (hi * hi - lo * lo) / 2
        if x <= lo:
            ov = Fraction(0)
        elif x >= hi:
            ov = hi - lo
        else:
            ov = x - lo
        return (base - ov) * m

    for xn, yn in [(1, 7), (3, 11), (5, 13), (9, 13)]:
        x, y = Fraction(xn, 14), Fraction(yn, 14)
        rr = min(int(x * m), m - 1)
        uu = x * m - rr
        cc = min(int(y * m), m - 1)
        vv = y * m - cc
        p00, p10, p01, p11 = phi_cell[rr][cc]
        val_cdf = p00 + p10 * uu + p01 * vv + p11 * uu * vv
        val_conv = sum(
            m_rat[r][c] * int_b1_cell(x, r) * int_b1_cell(y, c)
            for r in range(m)
            for c in range(m)
        )
        assert val_cdf == val_conv

    def int_poly2(p: tuple[Fraction, Fraction, Fraction, Fraction]) -> Fraction:
        coeffs = {(0, 0): p[0], (1, 0): p[1], (0, 1): p[2], (1, 1): p[3]}
        return sum(
            v1 * v2 * Fraction(1, (i1 + i2 + 1) * (j1 + j2 + 1))
            for (i1, j1), v1 in coeffs.items()
            for (i2, j2), v2 in coeffs.items()
        )

    def int_poly1(p: tuple[Fraction, Fraction, Fraction, Fraction]) -> Fraction:
        return p[0] + p[1] / 2 + p[2] / 2 + p[3] / 4

    i_dxdy = sum(int_poly2(phi_cell[r][c]) for r in range(m) for c in range(m)) / (m * m)
    i_dmu = sum(m_rat[r][c] * int_poly2(phi_cell[r][c]) for r in range(m) for c in range(m))
    i_mean = sum(m_rat[r][c] * int_poly1(phi_cell[r][c]) for r in range(m) for c in range(m))
    i_mean2 = i_mean * i_mean
    i_cross = sum(
        m_rat[r1][c1]
        * m_rat[r2][c2]
        * int_poly1(phi_cell[r1][c2])
        * int_poly1(phi_cell[r2][c1])
        for r1 in range(m)
        for c1 in range(m)
        for r2 in range(m)
        for c2 in range(m)
    )

    rhs = 128 * i_dxdy + 64 * i_dmu + 32 * i_mean2 + 32 * i_cross
    # Completed-square decomposition:
    sq_cross = 16 * (2 * i_dxdy + 2 * i_cross)
    rhs_sos = 96 * i_dxdy + 64 * i_dmu + 32 * i_mean2 + sq_cross
    assert lhs == rhs
    assert lhs == rhs_sos
    assert sq_cross >= 0

    # Verify I_mean == (3*tau - 2*rho_S) / 12
    tau_24 = [
        Fraction(sum(1 if (i < j and s[i] < s[j]) else -1 for i in range(4) for j in range(i + 1, 4)), 6)
        for s in PERMS_S4
    ]
    tau = sum(p24[i] * tau_24[i] for i in range(24))
    rho_s = 12 * c_mean
    assert i_mean == (3 * tau - 2 * rho_s) / 12

    return {
        "label": label,
        "grid_m": m,
        "lhs_exact": str(lhs),
        "rhs_exact": str(rhs),
        "exact_diff": str(lhs - rhs),
        "lhs_float": float(lhs),
        "I_dxdy_exact": str(i_dxdy),
        "I_dmu_exact": str(i_dmu),
        "I_dxdy_ne_I_dmu": i_dxdy != i_dmu,
        "I_mean_exact": str(i_mean),
        "I_cross_exact": str(i_cross),
        "tau_exact": str(tau),
        "rho_s_exact": str(rho_s),
        "I_mean_equals_3tau_minus_2rho_div_12": True,
        "completed_square_cross_term_nonneg": sq_cross >= 0,
    }


def run_exact_rational_suite() -> dict[str, Any]:
    """Run all pure-stdlib exact rational checks (zero external dependencies)."""
    catalog = build_poset_catalog()
    symbolic = exact_symbolic_nullspace_analysis(catalog["cls_of_perm"])
    lemmas = verify_bernoulli_lemmas_exact(num_triples=200)

    # Exact rational check on a non-symmetric 3x3 checkerboard and asymmetric 4x4 checkerboard
    m3_rat = [
        [Fraction(1, 18), Fraction(2, 18), Fraction(3, 18)],
        [Fraction(4, 18), Fraction(1, 18), Fraction(1, 18)],
        [Fraction(1, 18), Fraction(3, 18), Fraction(2, 18)],
    ]
    m4_rat = [
        [Fraction(7, 40), Fraction(2, 40), Fraction(1, 40), Fraction(0, 40)],
        [Fraction(1, 40), Fraction(0, 40), Fraction(6, 40), Fraction(3, 40)],
        [Fraction(2, 40), Fraction(5, 40), Fraction(0, 40), Fraction(3, 40)],
        [Fraction(0, 40), Fraction(3, 40), Fraction(3, 40), Fraction(4, 40)],
    ]
    exact_checks = [
        verify_exact_sos_identity_rational(m3_rat, "nonsymmetric_3x3_checkerboard"),
        verify_exact_sos_identity_rational(m4_rat, "asymmetric_4x4_checkerboard"),
    ]

    # Analytical extreme-copula checks on M (y = x) and W (y = 1 - x):
    # Phi_M(x, y) = (1/2) B_2(|x - y|) -> I_dxdy = 1/720, I_dmu = 1/144, I_mean^2 = 1/144, I_cross = 1/720
    # 128*(1/720) + 64*(1/144) + 32*(1/144) + 32*(1/720) = 160/720 + 96/144 = 2/9 + 6/9 = 8/9 = 1 - 1/9.
    extreme_rhs = 128 * Fraction(1, 720) + 64 * Fraction(1, 144) + 32 * Fraction(1, 144) + 32 * Fraction(1, 720)
    assert extreme_rhs == Fraction(8, 9)

    return {
        "poset_catalog": catalog,
        "symbolic_nullspace": symbolic,
        "bernoulli_lemmas": lemmas,
        "exact_rational_checkerboards": exact_checks,
        "analytical_extremes_M_and_W": {
            "I_dxdy": "1/720",
            "I_dmu": "1/144",
            "I_mean2": "1/144",
            "I_cross": "1/720",
            "rhs_exact": str(extreme_rhs),
            "lhs_exact": "8/9",
            "exact_diff": "0",
        },
    }


# ---------------------------------------------------------------------------
# Lazy Numerical & Adversarial Stress-Test Suite (NumPy / SciPy / PyTorch)
# ---------------------------------------------------------------------------
def run_numerical_suite(use_gpu: bool = False) -> dict[str, Any]:
    """Run high-J Hessian scaling, smooth polynomial checks, convex-hull LP, permutation sweeps,
    and adversarial PyTorch Sinkhorn attacks (both successes and decoy refutations).
    """
    import numpy as np
    from numpy.polynomial import polynomial as P
    from scipy.optimize import linprog
    import torch

    if not use_gpu:
        torch.set_num_threads(1)
    device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")

    catalog = build_poset_catalog()
    cls = np.array(catalog["cls_of_perm"], dtype=int)
    rev_cls = np.array(catalog["rev_cls"], dtype=int)
    k_cls = catalog["num_classes"]
    b_mat = np.array([(cls == c).astype(float) for c in range(k_cls)])
    p_unif = b_mat @ np.full(24, 1.0 / 24.0)
    w_star = np.array(catalog["w_star"], dtype=float)
    w_tr4 = (4.0 / 9.0) * w_star  # Tr(T_Z^4) - 1/9
    u0 = np.array([0, 0, 0, -1, 2, -1, 0, 0, 2, -1, 0, 2, -1, 0, 0, 0], dtype=float)
    u2 = np.array([1, 0, 1, 0, -1, 0, 0, 1, -1, 0, 0, -1, 0, 0, 0, 1], dtype=float)
    w_decoy_u0_plus_u2 = u0 + u2  # (9/8)*(Tr4 - 1/9) + (3/8)*tau^2 - (3/8)*K4
    c4_24 = np.array([float(z4_cycle_exact(s)) for s in PERMS_S4])
    w_tau2 = np.array([float(v) for v in z_graph_stat_exact([(0, 1), (2, 3)], catalog["cls_of_perm"])])
    w_k4 = np.array(
        [float(v) for v in z_graph_stat_exact([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)], catalog["cls_of_perm"])]
    )

    # --- 1. High-J Legendre Hessian Scaling (J = 5, 8, 12, 16, 20) ---
    def compute_a1_a2(j_max: int) -> tuple[Any, Any]:
        nq = max(j_max + 8, 44)
        xs, ws = np.polynomial.legendre.leggauss(nq)
        xs = (xs + 1.0) / 2.0
        ws = ws / 2.0
        u = 2.0 * xs - 1.0
        v_mat = np.zeros((j_max + 1, nq))
        for j in range(j_max + 1):
            coef = np.zeros(j + 1)
            coef[j] = 1.0
            v_mat[j] = np.sqrt(2 * j + 1) * np.polynomial.legendre.legval(u, coef)
        a1 = np.zeros((4, j_max + 1))
        for p in range(4):
            ker = (xs**p / math.factorial(p)) * ((1.0 - xs) ** (3 - p) / math.factorial(3 - p))
            a1[p] = v_mat @ (ws * ker)
        a2 = np.zeros((4, 4, j_max + 1, j_max + 1))
        y_col = xs[:, None]
        t_row = xs[None, :]
        x_grid = y_col * t_row
        ux = 2.0 * x_grid - 1.0
        vx = np.zeros((j_max + 1, nq, nq))
        for j in range(j_max + 1):
            coef = np.zeros(j + 1)
            coef[j] = 1.0
            vx[j] = np.sqrt(2 * j + 1) * np.polynomial.legendre.legval(ux, coef)
        for p in range(4):
            for q in range(p + 1, 4):
                w_in = (
                    (y_col**q)
                    * (t_row**p / math.factorial(p))
                    * ((1.0 - t_row) ** (q - p - 1) / math.factorial(q - p - 1))
                    * ws[None, :]
                )
                inner = np.einsum("jba,ba->jb", vx, w_in)
                w_out = ws * ((1.0 - xs) ** (3 - q) / math.factorial(3 - q))
                mat = (inner * w_out[None, :]) @ v_mat.T
                a2[p, q] = mat
                a2[q, p] = mat.T
        return a1, a2

    def hessian_for_w(w16: Any, j_dim: int, a2_full: Any) -> Any:
        w24 = w16 @ b_mat
        coeff = np.zeros((4, 4, 4, 4))
        for m_idx, s in enumerate(PERMS_S4):
            for p in range(4):
                for q in range(4):
                    if p != q:
                        coeff[p, q, s[p], s[q]] += 12.0 * w24[m_idx]
        n = j_dim * j_dim
        h_mat = np.zeros((n, n))
        a2_sub = a2_full[:, :, 1 : j_dim + 1, 1 : j_dim + 1]
        for p in range(4):
            for q in range(4):
                if p == q:
                    continue
                apq = a2_sub[p, q]
                for r in range(4):
                    for t in range(4):
                        if r != t and abs(coeff[p, q, r, t]) > 1e-14:
                            h_mat += coeff[p, q, r, t] * np.kron(apq, a2_sub[r, t])
        return 0.5 * (h_mat + h_mat.T)

    a1_20, a2_20 = compute_a1_a2(20)
    g5 = np.zeros((24, 25))
    for m_idx, s in enumerate(PERMS_S4):
        g = np.zeros((5, 5))
        for p in range(4):
            g += 24.0 * np.outer(a1_20[p, 1:6], a1_20[s[p], 1:6])
        g5[m_idx] = g.reshape(-1)
    gp5 = b_mat @ g5
    _, sv, vt = np.linalg.svd(np.vstack([gp5.T, p_unif[None, :]]))
    n9 = vt[(sv > 1e-10).sum() :]

    # Baseline Check-3 vector from four_event_check.py projected onto exact 9D nullspace
    w_check3_raw = np.array(
        [
            +0.4438, -0.0617, +0.4263, -0.2700, +0.2577, -0.2485, -0.2085, +0.2624,
            +0.1981, -0.1438, +0.1403, +0.2512, -0.1589, -0.2775, +0.1769, +0.1671,
        ]
    )
    w_check3 = (w_check3_raw @ n9.T) @ n9
    w_check3 /= np.linalg.norm(w_check3)
    w_star_unit = w_star / np.linalg.norm(w_star)
    w_decoy_unit = w_decoy_u0_plus_u2 / np.linalg.norm(w_decoy_u0_plus_u2)

    hessian_scaling: list[dict[str, Any]] = []
    for j_dim in [5, 8, 12, 16, 20]:
        ev_c3 = np.linalg.eigvalsh(hessian_for_w(w_check3, j_dim, a2_20))
        ev_ws = np.linalg.eigvalsh(hessian_for_w(w_star_unit, j_dim, a2_20))
        ev_dc = np.linalg.eigvalsh(hessian_for_w(w_decoy_unit, j_dim, a2_20))
        hessian_scaling.append(
            {
                "J": j_dim,
                "dim": j_dim * j_dim,
                "w_check3_min_eig": float(ev_c3[0]),
                "w_check3_neg_count": int((ev_c3 < -1e-12).sum()),
                "w_star_min_eig": float(ev_ws[0]),
                "w_star_neg_count": int((ev_ws < -1e-12).sum()),
                "w_decoy_u0_plus_u2_min_eig": float(ev_dc[0]),
                "w_decoy_u0_plus_u2_neg_count": int((ev_dc < -1e-12).sum()),
            }
        )

    h_k4_16 = hessian_for_w(w_k4, 16, a2_20)
    h_tau2_16 = hessian_for_w(w_tau2, 16, a2_20)
    h_tr4_16 = hessian_for_w(w_tr4, 16, a2_20)
    e0 = np.zeros(256)
    e0[0] = 1.0
    max_local_tau2_over_tr4_j16 = float(h_tau2_16[0, 0] * (e0 @ np.linalg.solve(h_tr4_16, e0)))
    zero_aa_hessian_diag = {
        "H_K4_max_abs_J16": float(np.max(np.abs(h_k4_16))),
        "H_tau2_max_eig_J16": float(np.linalg.eigvalsh(h_tau2_16)[-1]),
        "H_tau2_second_eig_J16": float(np.linalg.eigvalsh(h_tau2_16)[-2]),
        "max_local_ratio_tau2_over_Tr4_J16": max_local_tau2_over_tr4_j16,
    }

    # --- 2. High-Precision Smooth Degree-5 Polynomial Copula Verification ---
    j_poly = 5
    phi_poly = [
        np.sqrt(2 * j + 1)
        * np.polynomial.legendre.Legendre.basis(j, domain=[0, 1])
        .convert(kind=np.polynomial.Polynomial, domain=[-1, 1], window=[-1, 1])
        .coef
        for j in range(j_poly + 1)
    ]
    a_ten = np.zeros((j_poly + 1,) * 4)
    for j1 in range(j_poly + 1):
        p1 = P.polyint(phi_poly[j1])
        for j2 in range(j_poly + 1):
            p2 = P.polyint(P.polymul(p1, phi_poly[j2]))
            for j3 in range(j_poly + 1):
                p3 = P.polyint(P.polymul(p2, phi_poly[j3]))
                for j4 in range(j_poly + 1):
                    a_ten[j1, j2, j3, j4] = P.polyval(1.0, P.polyint(P.polymul(p3, phi_poly[j4])))

    nq_p = 36
    xs_p, ws_p = np.polynomial.legendre.leggauss(nq_p)
    xs_p = (xs_p + 1.0) / 2.0
    ws_p = ws_p / 2.0
    v_p = np.array([P.polyval(xs_p, c) for c in phi_poly])
    iv_p = np.array([P.polyval(xs_p, P.polyint(c)) for c in phi_poly])
    iv_c = iv_p - (iv_p @ ws_p)[:, None]
    w2_p = np.outer(ws_p, ws_p)

    rng_p = np.random.default_rng(2027)
    poly_checks: list[dict[str, Any]] = []
    for seed in range(10):
        c_mat = np.zeros((j_poly + 1, j_poly + 1))
        c_mat[0, 0] = 1.0
        c_mat[1:, 1:] = 0.04 * rng_p.normal(size=(j_poly, j_poly))
        f_val = v_p.T @ c_mat @ v_p
        if f_val.min() < 0.05:
            c_mat[1:, 1:] *= 0.8 / max(1.0 - f_val.min(), 1e-6)
            f_val = v_p.T @ c_mat @ v_p
        t_ten = np.einsum("abcd,ai,bj,ck,dl->ijkl", a_ten, c_mat, c_mat, c_mat, c_mat, optimize=True)
        p24 = np.array([24.0 * np.sum(t_ten.transpose(*inv) * a_ten) for inv in INV_PERMS_S4])
        lhs = float(p24 @ c4_24 - 1.0 / 9.0)
        phi_grid = iv_c[1:].T @ c_mat[1:, 1:] @ iv_c[1:]
        i_dxdy = float(np.sum(w2_p * (phi_grid**2)))
        i_dmu = float(np.sum(w2_p * f_val * (phi_grid**2)))
        i_mean2 = float(np.sum(w2_p * f_val * phi_grid) ** 2)
        s_mat = (f_val * ws_p[None, :]) @ phi_grid.T
        i_cross = float(np.sum(w2_p * s_mat * s_mat.T))
        rhs = 128.0 * i_dxdy + 64.0 * i_dmu + 32.0 * i_mean2 + 32.0 * i_cross
        poly_checks.append(
            {
                "seed": seed,
                "min_density": float(f_val.min()),
                "lhs": lhs,
                "rhs": rhs,
                "abs_err": abs(lhs - rhs),
                "I_cross": i_cross,
            }
        )

    # --- 3. Broad Copula Pool + Convex-Hull LP (Test A) + Exhaustive/SA Permutations ---
    t_cache: dict[int, Any] = {}

    def get_t_np(m: int) -> Any:
        if m not in t_cache:
            t = np.zeros((m, m, m, m), dtype=np.float64)
            for r0 in range(m):
                for r1 in range(r0, m):
                    for r2 in range(r1, m):
                        for r3 in range(r2, m):
                            vals = (r0, r1, r2, r3)
                            d = 1
                            run = 1
                            for a in range(1, 4):
                                if vals[a] == vals[a - 1]:
                                    run += 1
                                else:
                                    d *= math.factorial(run)
                                    run = 1
                            d *= math.factorial(run)
                            t[r0, r1, r2, r3] = 1.0 / d
            t_cache[m] = t
        return t_cache[m]

    def cb_p16_np(m_mat: Any) -> Any:
        t = get_t_np(m_mat.shape[0])
        u = np.tensordot(
            np.tensordot(
                np.tensordot(np.tensordot(t, m_mat, ([0], [0])), m_mat, ([0], [0])),
                m_mat,
                ([0], [0]),
            ),
            m_mat,
            ([0], [0]),
        )
        p24 = np.array([24.0 * np.sum(u.transpose(inv) * t) for inv in INV_PERMS_S4])
        return b_mat @ p24

    def shuf_p16_np(sigma: Sequence[int], signs: Sequence[int]) -> Any:
        n = len(sigma)
        counts = np.zeros(24, dtype=np.float64)
        n4 = float(n**4)
        for r0 in range(n):
            for r1 in range(r0, n):
                for r2 in range(r1, n):
                    for r3 in range(r2, n):
                        rs = (r0, r1, r2, r3)
                        denom = 1
                        run = 1
                        for a in range(1, 4):
                            if rs[a] == rs[a - 1]:
                                run += 1
                            else:
                                denom *= math.factorial(run)
                                run = 1
                        denom *= math.factorial(run)
                        prob = (24.0 / denom) / n4
                        ykeys = [(sigma[rs[a]], signs[rs[a]] * a) for a in range(4)]
                        oy = sorted(range(4), key=lambda a: ykeys[a])
                        s = [0, 0, 0, 0]
                        for rk, a in enumerate(oy):
                            s[a] = rk
                        counts[PERM_TO_IDX[tuple(s)]] += prob
        return b_mat @ counts

    def mix_mw_p16_np(alpha: float) -> Any:
        counts = np.zeros(24, dtype=np.float64)
        probs = [alpha / 2.0, alpha / 2.0, (1.0 - alpha) / 2.0, (1.0 - alpha) / 2.0]
        t_vals = [0.1, 0.2, 0.3, 0.4]
        for types in itertools.product(range(4), repeat=4):
            pr = probs[types[0]] * probs[types[1]] * probs[types[2]] * probs[types[3]]
            if pr == 0.0:
                continue
            xs_l, ys_l = [], []
            for a, tp in enumerate(types):
                tv = t_vals[a]
                if tp == 0:
                    xs_l.append(0.5 - tv)
                    ys_l.append(0.5 - tv)
                elif tp == 1:
                    xs_l.append(0.5 + tv)
                    ys_l.append(0.5 + tv)
                elif tp == 2:
                    xs_l.append(0.5 - tv)
                    ys_l.append(0.5 + tv)
                else:
                    xs_l.append(0.5 + tv)
                    ys_l.append(0.5 - tv)
            ox = sorted(range(4), key=lambda a: xs_l[a])
            ys_ord = [ys_l[a] for a in ox]
            oy = sorted(range(4), key=lambda a: ys_ord[a])
            s = [0, 0, 0, 0]
            for rk, a in enumerate(oy):
                s[a] = rk
            counts[PERM_TO_IDX[tuple(s)]] += pr
        return b_mat @ counts

    rng_pool = np.random.default_rng(42)
    pool_p16: list[Any] = []
    for alpha in np.linspace(0.0, 1.0, 21):
        pool_p16.append(mix_mw_p16_np(float(alpha)))
    for n in [2, 3]:
        for sigma in itertools.permutations(range(n)):
            for signs in itertools.product([1, -1], repeat=n):
                pool_p16.append(shuf_p16_np(sigma, signs))
    for sigma in itertools.permutations(range(4)):
        pool_p16.append(shuf_p16_np(sigma, [1, 1, 1, 1]))
        pool_p16.append(shuf_p16_np(sigma, [-1, -1, -1, -1]))
    for m in [2, 3, 4]:
        for sigma in itertools.permutations(range(m)):
            m_mat = np.zeros((m, m))
            for i, j in enumerate(sigma):
                m_mat[i, j] = 1.0 / m
            pool_p16.append(cb_p16_np(m_mat))
    for m, cnt in [(2, 10), (3, 40), (4, 80), (6, 80), (8, 60)]:
        for _ in range(cnt):
            sc = float(rng_pool.choice([0.3, 1.0, 3.0, 8.0]))
            m_mat = np.exp(sc * rng_pool.normal(size=(m, m)))
            for _ in range(30):
                m_mat /= m_mat.sum(axis=1, keepdims=True) * m
                m_mat /= m_mat.sum(axis=0, keepdims=True) * m
            if np.linalg.norm(m_mat - 1.0 / (m * m)) > 1e-3:
                pool_p16.append(cb_p16_np(m_mat))

    d_mat = np.array(pool_p16) - p_unif[None, :]
    n_pool = d_mat.shape[0]
    c_lp = np.zeros(k_cls + 1)
    c_lp[-1] = -1.0
    res_lp = linprog(
        c_lp,
        A_ub=np.hstack([-d_mat, np.ones((n_pool, 1))]),
        b_ub=np.zeros(n_pool),
        A_eq=np.hstack([p_unif[None, :], np.zeros((1, 1))]),
        b_eq=np.zeros(1),
        bounds=[(-1.0, 1.0)] * (k_cls + 1),
        method="highs",
    )
    w_lp = res_lp.x[:k_cls]
    w_lp_sym = 0.5 * (w_lp + w_lp[rev_cls])
    convex_hull_lp = {
        "pool_size": int(n_pool),
        "lp_success": bool(res_lp.success),
        "optimal_margin_t": float(res_lp.x[-1]),
        "symmetrized_min_margin": float(np.min(d_mat @ w_lp_sym)),
        "w_star_min_margin_on_pool": float(np.min(d_mat @ w_tr4)),
        "p_unif_strictly_separated": bool(res_lp.x[-1] > 0.0),
    }

    # Exact O(N^3) continuum Tr(T_Z^4) - 1/9 for exhaustive N=2..7 + singular maps N=300 + SA N=8..100
    def exact_tr4_perm_cb(sigma: Sequence[int]) -> float:
        n = len(sigma)
        idx = np.arange(n)
        sig = np.asarray(sigma)
        z = np.sign(idx[:, None] - idx[None, :]).astype(np.float64) * np.sign(
            sig[:, None] - sig[None, :]
        ).astype(np.float64)
        z2 = z @ z
        return float((np.sum(z2 * z2) + n * (4 * n - 3) / 9.0) / (n**4) - 1.0 / 9.0)

    def exact_tr4_shuf_m(sigma: Sequence[int], signs: Sequence[int] | None = None) -> float:
        n = len(sigma)
        sgn_arr = np.ones(n, dtype=np.float64) if signs is None else np.asarray(signs, dtype=np.float64)
        idx = np.arange(n)
        sig = np.asarray(sigma)
        z = np.sign(idx[:, None] - idx[None, :]).astype(np.float64) * np.sign(
            sig[:, None] - sig[None, :]
        ).astype(np.float64)
        np.fill_diagonal(z, sgn_arr)
        z2 = z @ z
        return float(np.sum(z2 * z2) / (n**4) - 1.0 / 9.0)

    exhaustive_perms: list[dict[str, Any]] = []
    for n in range(2, 8):
        min_cb = min(exact_tr4_perm_cb(s) for s in itertools.permutations(range(n)))
        min_sh = min(exact_tr4_shuf_m(s) for s in itertools.permutations(range(n)))
        exhaustive_perms.append({"N": n, "min_cb_Tr4_minus_1_9": min_cb, "min_shuf_plus_Tr4_minus_1_9": min_sh})

    n_sing = 300
    xs_s = (np.arange(n_sing) + 0.5) / n_sing
    singular_maps: list[dict[str, Any]] = []
    for name, ys in [
        ("shift_0.5", (xs_s + 0.5) % 1.0),
        ("shift_golden", (xs_s + 0.6180339887) % 1.0),
        ("doubling_2x_mod_1", (2.0 * xs_s) % 1.0),
        ("tent_2x", 1.0 - np.abs(2.0 * xs_s - 1.0)),
        ("bit_reversal", np.array([int(f"{i:09b}"[::-1], 2) for i in range(n_sing)], dtype=float)),
        ("mod_mult_137x_mod_300", np.array([(i * 137) % n_sing for i in range(n_sing)], dtype=float)),
    ]:
        sig = np.argsort(np.argsort(ys + 1e-13 * np.arange(n_sing)))
        singular_maps.append(
            {
                "name": name,
                "N": n_sing,
                "cb_Tr4_minus_1_9": exact_tr4_perm_cb(sig),
                "shuf_plus_Tr4_minus_1_9": exact_tr4_shuf_m(sig),
            }
        )

    sa_perms: list[dict[str, Any]] = []
    for n in [8, 12, 24, 60]:
        rng_sa = np.random.default_rng(2000 + n)
        best_cb = 1e9
        best_s = list(range(n))
        for _ in range(8 if n <= 24 else 3):
            s = list(rng_sa.permutation(n))
            v = exact_tr4_perm_cb(s)
            for _ in range(500 if n <= 24 else 300):
                i, j = int(rng_sa.integers(0, n)), int(rng_sa.integers(0, n))
                if i == j:
                    continue
                s[i], s[j] = s[j], s[i]
                v2 = exact_tr4_perm_cb(s)
                if v2 <= v:
                    v = v2
                else:
                    s[i], s[j] = s[j], s[i]
            if v < best_cb:
                best_cb = v
                best_s = list(s)
        sa_perms.append({"N": n, "sa_min_cb_Tr4_minus_1_9": best_cb, "sa_shuf_at_best": exact_tr4_shuf_m(best_s)})

    # --- 4. PyTorch Sinkhorn Adversarial Attacks (GPU if enabled, else CPU) ---
    b_t = torch.tensor(b_mat, dtype=torch.float64, device=device)
    p_unif_t = torch.tensor(p_unif, dtype=torch.float64, device=device)
    t_torch_cache: dict[int, Any] = {}

    def get_t_torch(m: int) -> Any:
        if m not in t_torch_cache:
            t_torch_cache[m] = torch.tensor(get_t_np(m), dtype=torch.float64, device=device)
        return t_torch_cache[m]

    def sinkhorn_batch(logits: Any, iters: int = 25) -> Any:
        m = logits.shape[-1]
        log_m = logits - logits.amax(dim=(-2, -1), keepdim=True)
        log_target = -math.log(m)
        for _ in range(iters):
            log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True) + log_target
            log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True) + log_target
        return torch.exp(log_m)

    def batch_cb_p16(m_batch: Any) -> Any:
        t = get_t_torch(m_batch.shape[-1])
        t1 = torch.einsum("abcd,xai->xbcdi", t, m_batch)
        t2 = torch.einsum("xbcdi,xbj->xcdij", t1, m_batch)
        t3 = torch.einsum("xcdij,xck->xdijk", t2, m_batch)
        u = torch.einsum("xdijk,xdl->xijkl", t3, m_batch)
        p24 = torch.stack(
            [
                24.0 * torch.sum(u.permute((0,) + tuple(i + 1 for i in inv)) * t.unsqueeze(0), dim=(1, 2, 3, 4))
                for inv in INV_PERMS_S4
            ],
            dim=-1,
        )
        return p24 @ b_t.T

    def run_adv_min(w_np: Any, m_list: Sequence[int], batch: int, steps: int, min_dist: float, seed_base: int) -> dict[str, Any]:
        w_t = torch.tensor(w_np, dtype=torch.float64, device=device)
        best_val = 1e9
        best_m = 0
        best_dist = 0.0
        for m in m_list:
            torch.manual_seed(seed_base + m)
            scales = (
                torch.tensor([0.2, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0], dtype=torch.float64, device=device)
                .repeat(batch // 8 + 1)[:batch]
                .view(batch, 1, 1)
            )
            logits = (torch.randn(batch, m, m, dtype=torch.float64, device=device) * scales).requires_grad_(True)
            opt = torch.optim.Adam([logits], lr=0.15)
            for _ in range(steps):
                opt.zero_grad()
                m_cur = sinkhorn_batch(logits, iters=25)
                p16 = batch_cb_p16(m_cur)
                vals = (p16 - p_unif_t) @ w_t
                dist = torch.sqrt(torch.sum((m_cur - 1.0 / (m * m)) ** 2, dim=(1, 2)) + 1e-18)
                loss = (vals + 10.0 * torch.relu(min_dist - dist) ** 2).sum()
                loss.backward()
                opt.step()
            with torch.no_grad():
                m_cur = sinkhorn_batch(logits, iters=40)
                p16 = batch_cb_p16(m_cur)
                vals = (p16 - p_unif_t) @ w_t
                dist = torch.sqrt(torch.sum((m_cur - 1.0 / (m * m)) ** 2, dim=(1, 2)))
                valid = dist >= (min_dist * 0.8)
                if valid.any():
                    idx = int(torch.argmin(torch.where(valid, vals, torch.full_like(vals, 1e9))).item())
                    v = float(vals[idx].item())
                    if v < best_val:
                        best_val = v
                        best_m = int(m)
                        best_dist = float(dist[idx].item())
        return {
            "min_value": best_val,
            "best_m": best_m,
            "frobenius_dist_from_unif": best_dist,
            "refuted_negative": bool(best_val < -1e-9),
        }

    m_grid = (3, 4, 6, 8, 12) if use_gpu else (3, 4, 6, 8)
    n_batch = 64 if use_gpu else 24
    n_steps = 350 if use_gpu else 200

    adv_tr4 = run_adv_min(w_tr4, m_grid, n_batch, n_steps, min_dist=0.05, seed_base=100)
    adv_decoy = run_adv_min(w_decoy_u0_plus_u2, m_grid, n_batch, n_steps, min_dist=0.05, seed_base=100)
    adv_check3 = run_adv_min(w_check3, m_grid, n_batch, n_steps, min_dist=0.05, seed_base=500)

    # Exact collision attack (Test B)
    collision_results: list[dict[str, Any]] = []
    for m in (4, 6, 8, 12) if use_gpu else (4, 6, 8):
        torch.manual_seed(200 + m)
        logits = (torch.randn(n_batch, m, m, dtype=torch.float64, device=device) * 2.0).requires_grad_(True)
        opt = torch.optim.Adam([logits], lr=0.12)
        for _ in range(n_steps):
            opt.zero_grad()
            m_cur = sinkhorn_batch(logits, iters=25)
            p16 = batch_cb_p16(m_cur)
            diff2 = torch.sum((p16 - p_unif_t) ** 2, dim=-1)
            dist = torch.sqrt(torch.sum((m_cur - 1.0 / (m * m)) ** 2, dim=(1, 2)) + 1e-18)
            loss = (diff2 + 1.0 * torch.relu(0.08 - dist) ** 2).sum()
            loss.backward()
            opt.step()
        with torch.no_grad():
            m_cur = sinkhorn_batch(logits, iters=40)
            p16 = batch_cb_p16(m_cur)
            diff = torch.sqrt(torch.sum((p16 - p_unif_t) ** 2, dim=-1))
            dist = torch.sqrt(torch.sum((m_cur - 1.0 / (m * m)) ** 2, dim=(1, 2)))
            valid = dist >= 0.06
            idx = int(torch.argmin(torch.where(valid, diff, torch.full_like(diff, 1e9))).item())
            pv = p16[idx].cpu().numpy()
            collision_results.append(
                {
                    "m": int(m),
                    "min_l2_p16_dist": float(diff[idx].item()),
                    "frobenius_dist_from_unif": float(dist[idx].item()),
                    "Tr4_minus_1_9_at_closest": float(w_tr4 @ (pv - p_unif)),
                }
            )

    return {
        "device": str(device),
        "hessian_scaling": hessian_scaling,
        "zero_aa_hessian_diag": zero_aa_hessian_diag,
        "smooth_poly_sos_checks": {
            "count": len(poly_checks),
            "max_abs_err": max(c["abs_err"] for c in poly_checks),
            "min_lhs": min(c["lhs"] for c in poly_checks),
            "has_negative_I_cross": any(c["I_cross"] < 0 for c in poly_checks),
            "samples": poly_checks,
        },
        "convex_hull_lp_test_a": convex_hull_lp,
        "exhaustive_permutations_n2_to_n7": exhaustive_perms,
        "singular_maps_n300": singular_maps,
        "sa_permutations": sa_perms,
        "adversarial_sinkhorn_attacks": {
            "target_Tr4_minus_1_9": adv_tr4,
            "decoy_u0_plus_u2_with_K4": adv_decoy,
            "baseline_four_event_check_Check3": adv_check3,
        },
        "exact_collision_test_b": collision_results,
    }


def build_receipt(run_numerical: bool = True, use_gpu: bool = False) -> dict[str, Any]:
    """Build complete zero-PII JSON receipt for ORDER-5e."""
    t0 = time.time()
    exact_suite = run_exact_rational_suite()
    numerical_suite = run_numerical_suite(use_gpu=use_gpu) if run_numerical else None
    elapsed_s = round(time.time() - t0, 3)

    payload: dict[str, Any] = {
        "schema": SCHEMA_ORDER5E_RECEIPT,
        "epistemic_label": EPISTEMIC_LABEL,
        "epistemic_banner": EPISTEMIC_BANNER,
        "kernel_authority": KERNEL_AUTHORITY,
        "verdict": "POSITIVE_CANDIDATE_WITH_ELEMENTARY_SOS_PROOF_READY_FOR_LEAN",
        "elapsed_seconds": elapsed_s,
        "winning_statistic": {
            "name": "4-cycle comparability trace (interleaved-pairing concordance)",
            "formula": "T(mu) = E[Z(V1,V2) Z(V2,V3) Z(V3,V4) Z(V4,V1)] - 1/9 = (4/9) * (w* . p(mu))",
            "order_only": True,
            "undirected_comparability_graph_only": True,
            "torus_shift_invariant": True,
            "w_star_16": exact_suite["poset_catalog"]["w_star"],
            "sos_identity": (
                "T(mu) = 96*int Phi^2 dxdy + 64*int Phi^2 dmu + 32*(int Phi dmu)^2 "
                "+ 16*int int (Phi(x1,y2) + Phi(x2,y1))^2 dmu1 dmu2 >= 96*int Phi^2 dxdy >= 0"
            ),
            "uniqueness_criterion": "T(mu) = 0 <=> Phi = 0 a.e. <=> (continuity + G(x,0)=G(0,y)=0) G = 0 <=> mu = Unif([0,1]^2)",
        },
        "exact_rational_suite": exact_suite,
        "numerical_suite": numerical_suite,
    }
    serialized = json.dumps(payload, sort_keys=True)
    findings = find_pii_or_local_paths(serialized)
    if findings:
        raise RuntimeError(f"PII / local-path violation in receipt: {findings}")
    payload["sha256"] = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ORDER-5e 4-event 2D poset flatness test search & verifier.")
    parser.add_argument("--exact-only", action="store_true", help="Run pure-stdlib exact rational suite only.")
    parser.add_argument("--gpu", action="store_true", help="Use CUDA GPU for adversarial Sinkhorn attacks.")
    parser.add_argument("--out", type=Path, default=None, help="Optional output path for JSON receipt.")
    args = parser.parse_args(argv)

    receipt = build_receipt(run_numerical=not args.exact_only, use_gpu=args.gpu)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote receipt ({receipt['sha256'][:16]}...) to {args.out}")
    else:
        print(
            json.dumps(
                {
                    "verdict": receipt["verdict"],
                    "epistemic_label": receipt["epistemic_label"],
                    "kernel_authority": receipt["kernel_authority"],
                    "elapsed_seconds": receipt["elapsed_seconds"],
                    "sha256": receipt["sha256"],
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
