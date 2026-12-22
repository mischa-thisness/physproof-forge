#!/usr/bin/env python3
"""Numerical search for lifted certificates (standard library only, never trusted).

For each inequality ``T >= 0`` that a certificate has to prove:

1. a small semidefinite program (``control/lifted_sdp.py``) finds real multipliers for the
   known facts such that ``T - sum(multiplier * fact)`` is positive definite with a margin;
2. the multipliers are rounded to integers;
3. the remaining integer matrix is written as squares: a rounded Cholesky factor, plus
   ``|e| (z_i +- z_j)^2`` for every entry ``e`` of the rounding error, paid for by the margin.

The result is an exact integer identity. ``control/lifted_certificate.py`` checks it, and the
Lean kernel checks it again.
"""
from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from control.lifted_certificate import (
    Certificate, Fact, Form, LiftedSystem, Proof, Row, Step, Term, above, apply_step, below, check_proof, circuit_facts,
    form_matrix, form_parts, main_target, proof_form, sym, term_form, unit,
)
from control.lifted_sdp import MatrixProgram, cholesky, solve

KERNEL_AUTHORITY = 0

Log = Callable[[str], None]


class SearchFailure(RuntimeError):
    """No certificate was found. This says nothing about whether the claim is true."""


def products(q: Form, k: int = 1) -> List[Tuple[int, Row, Row]]:
    """A form as a flat list of (coefficient, row, row)."""
    if not k:
        return []
    if q[0] == "out":
        return [(k, q[1], q[2])]
    if q[0] == "smul":
        return products(q[2], k * q[1])
    if q[0] == "add":
        return products(q[1], k) + products(q[2], k)
    return []


class Region:
    """The energy ball {V <= c}, sampled. Used only for scaling and for guessing ranges."""

    def __init__(self, system: LiftedSystem, count: int = 1000, seed: int = 0):
        self.system = system
        n = system.n
        self.rng = random.Random(seed)
        p = [[0.0] * n for _ in range(n)]
        for i, row in enumerate(system.p):
            for j, v in row:
                p[i][j] = v / system.c
        low = cholesky(p)
        if low is None:
            raise SearchFailure("the energy matrix is not positive definite")
        self.low = low
        points = [self.lift(self._ball(self.rng.random() ** (1 / n))) for _ in range(count)]
        self.size = [max(1e-12, max(abs(z[i]) for z in points)) for i in range(system.dim)]
        self.size[system.one] = 1.0

    def _ball(self, radius: float) -> List[float]:
        g = [self.rng.gauss(0, 1) for _ in range(self.system.n)]
        norm = math.sqrt(sum(v * v for v in g))
        return [v * radius / norm for v in g]

    def lift(self, g: Sequence[float], pick: Optional[Sequence[float]] = None) -> List[float]:
        """All coordinates for the state L^-T g (|g| <= 1 is the energy ball)."""
        n, low, system = self.system.n, self.low, self.system
        z = [0.0] * n
        for i in range(n - 1, -1, -1):
            z[i] = (g[i] - sum(low[k][i] * z[k] for k in range(i + 1, n))) / low[i][i]
        z.append(1.0)
        scale = 2.0**-system.e
        for op in system.ops:
            a = scale * sum(v * z[i] for i, v in op.a)
            if op.kind == "relu":
                z.append(max(a, 0.0))
            elif op.kind == "mul":
                z.append(a * scale * sum(v * z[i] for i, v in op.b))
            else:
                z.append(scale * self.rng.uniform(op.lo, op.hi))
        return z

    def highest(self, row: Row, starts: int = 6, steps: int = 250) -> float:
        """Approximate maximum of a row over the energy ball, by random hill climbing."""
        value = lambda g: sum(v * z for v, z in ((v, zs[i]) for zs in (self.lift(g),) for i, v in row))
        best = -math.inf
        for _ in range(starts):
            g = max((self._ball(1.0) for _ in range(20)), key=value)
            top, width = value(g), 0.5
            for _ in range(steps):
                h = [v + width * self.rng.gauss(0, 1) for v in g]
                norm = math.sqrt(sum(v * v for v in h))
                if norm > 1:
                    h = [v / norm for v in h]
                now = value(h)
                if now > top:
                    g, top = h, now
                else:
                    width = max(1e-3, width * 0.97)
            best = max(best, top)
        return best

    def range(self, row: Row) -> Tuple[float, float]:
        return -self.highest(tuple((i, -v) for i, v in row)), self.highest(row)


def _round_up(x: float, bits: int = 12) -> int:
    """An integer >= x with few significant bits, so that certificates stay short."""
    if x < 0:
        return -_round_down(-x, bits)
    e = max(0, math.frexp(x)[1] - bits)
    return int(math.ceil(x / 2.0**e)) << e


def _round_down(x: float, bits: int = 12) -> int:
    if x < 0:
        return -_round_up(-x, bits)
    e = max(0, math.frexp(x)[1] - bits)
    return int(math.floor(x / 2.0**e)) << e


class ProofSearch:
    def __init__(self, system: LiftedSystem, region: Region, log: Optional[Log] = None):
        self.system, self.region, self.log = system, region, log or (lambda s: None)

    def _program(self, target: Form, facts: Sequence[Fact], terms: Sequence[Term], coords: Sequence[int]):
        at = {c: i for i, c in enumerate(coords)}
        size = self.region.size

        def vec(row: Row) -> List[float]:
            v = [0.0] * len(coords)
            for i, k in row:
                v[at[i]] += k * size[i]
            return v

        prog = MatrixProgram(len(coords))

        def flat(q: Form) -> List[Tuple[float, int, int]]:
            return [(float(k), prog.vector(vec(a)), prog.vector(vec(b))) for k, a, b in products(q) if a and b]

        prog.target = flat(target)
        t = prog.matrix(prog.target)
        tau = max(abs(v) for r in t for v in r)
        prog.target = [(k / tau, a, b) for k, a, b in prog.target]
        for term in terms:
            prog.add_fact(flat(candidate_form(self.system, facts, term)), inequality=term[0] != "ez")
        return prog, tau

    def prove(
        self, target: Form, facts: Sequence[Fact], candidates: Sequence[Term], *, name: str = "", keep: float = 1e-5,
        iterations: int = 60,
    ) -> Proof:
        """A proof of ``target >= 0`` from the candidate terms, or :class:`SearchFailure`."""
        if not any(form_matrix(target).values()):
            return self._pack(target, facts, 0, ())
        coords = sorted(set().union(*map(coordinates, [target] + [candidate_form(self.system, facts, t) for t in candidates])))
        terms = list(candidates)
        prog, tau = self._program(target, facts, terms, coords)
        sol = solve(prog, iterations=iterations)
        if not sol.t > 0:
            raise SearchFailure(f"{name}: best margin {sol.t:.2e} ({sol.status}, {len(terms)} terms)")
        full_t = sol.t
        # Drop facts that the solution does not use, then solve again with the rest.
        for cut in (keep * 100, keep * 10, keep):
            top = max(abs(v) for v in sol.x) if sol.x else 0.0
            kept = [t for t, v in zip(terms, sol.x) if abs(v) > cut * top]
            if len(kept) == len(terms):
                break
            p2, tau2 = self._program(target, facts, kept, coords)
            s2 = solve(p2, iterations=iterations)
            if s2.t > 0.3 * full_t:
                terms, prog, tau, sol = kept, p2, tau2, s2
                break
        proof = self._exact(target, facts, terms, [v / m for v, m in zip(sol.x, prog.norms)], prog.norms, tau, sol.t, coords)
        self.log(
            f"  {name}: margin {sol.t:.2e}, {len(coords)} coordinates, {len(terms)} of {len(candidates)} facts, "
            f"{len(proof.terms)} terms, {proof.b}-bit digits"
        )
        return proof

    def _exact(self, target, facts, terms, x, norms, tau, t, coords) -> Proof:
        size = self.region.size
        n = len(coords)
        # Rounding a multiplier by 1/2 moves the residual by norm/2; keep the total below t/8.
        k = max(0, math.ceil(math.log2(max(1e-300, 4 * sum(norms) / (tau * t)))))
        # The factor is rounded to multiples of 2^u below; its scale has to allow for u >= 0.
        fine = t / (16.0 * n * n * max(size[c] for c in coords))
        k = max(k, math.ceil(-math.log2(tau * fine * fine)))
        mult = [int(round(v * tau * 2.0**k)) for v in x]
        chosen = [(tm, m if tm[0] == "ez" else max(m, 0)) for tm, m in zip(terms, mult)]
        chosen = [(tm, m) for tm, m in chosen if m]
        residual = form_matrix(target, k=1 << k)
        for tm, m in chosen:
            form_matrix(candidate_form(self.system, facts, tm), residual, -m)
        unit_scale = tau * 2.0**k
        r = [[residual.get((i, j), 0) for j in coords] for i in coords]
        y = [[r[i][j] * size[coords[i]] * size[coords[j]] / unit_scale for j in range(n)] for i in range(n)]
        for i in range(n):
            y[i][i] -= t / 2
        low = cholesky(y)
        if low is None:
            raise SearchFailure("rounding used up the margin")
        # Columns of the factor in the original coordinates, rounded to multiples of 2^u.
        root = math.sqrt(unit_scale)
        u = max(0, math.floor(math.log2(root * fine)))
        out: List[Term] = [_with_multiplier(tm, m) for tm, m in chosen]
        for c in range(n):
            col = [int(round(low[i][c] * root / size[coords[i]] / 2.0**u)) if i >= c else 0 for i in range(n)]
            if any(col):
                out.append(("sq", 1 << (2 * u), tuple((coords[i], v) for i, v in enumerate(col) if v)))
                for i in range(c, n):
                    if col[i]:
                        for j in range(c, n):
                            r[i][j] -= (col[i] * col[j]) << (2 * u)
        for i in range(n):
            left = r[i][i] - sum(abs(r[i][j]) for j in range(n) if j != i)
            if left < 0:
                raise SearchFailure("rounding error exceeds the margin")
            if left:
                out.append(("sq", left, unit(coords[i])))
            for j in range(i + 1, n):
                if r[i][j]:
                    out.append(("sq", abs(r[i][j]), ((coords[i], 1), (coords[j], 1 if r[i][j] > 0 else -1))))
        return self._pack(target, facts, k, out)

    def _pack(self, target, facts, k: int, terms: Sequence[Term]) -> Proof:
        draft = Proof(k, 0, 0, tuple(terms))
        q = proof_form(self.system, facts, target, draft)
        b = max(1, *form_parts(q, 1, 1)).bit_length()
        w = -(-max(form_parts(q, 1 << b, 1)).bit_length() // b)
        proof = Proof(k, b, w, tuple(terms))
        if not check_proof(self.system, facts, target, proof):
            raise SearchFailure("internal error: the rounded identity is not exact")
        return proof


def _with_multiplier(term: Term, m: int) -> Term:
    return (term[0], m) + term[1:]


def candidate_form(system: LiftedSystem, facts: Sequence[Fact], term: Term) -> Form:
    """Form of a candidate term with multiplier one."""
    return term_form(system, facts, _with_multiplier(term, 1))


def coordinates(q: Form) -> Set[int]:
    return {i for _, a, b in products(q) if a and b for row in (a, b) for i, _ in row}


def index(facts: Sequence[Fact], label: str) -> int:
    return next(i for i, f in enumerate(facts) if f.label == label)


def find_certificate(system: LiftedSystem, *, log: Optional[Log] = None, seed: int = 0) -> Certificate:
    """Search for a complete certificate for ``system``."""
    if not (system.c > 0 and system.eps <= system.c and system.rn <= 1 << system.m):
        raise SearchFailure("a claim needs c > 0, eps <= c and a rate of at most 1")
    say = log or (lambda s: None)
    region = Region(system, seed=seed)
    search = ProofSearch(system, region, say)
    facts = circuit_facts(system)
    steps: List[Step] = []
    one = unit(system.one)
    at = lambda label: index(facts, label)

    def structural(limit: Optional[int] = None) -> List[Term]:
        """Region fact and the defining equations of the first ``limit`` registers."""
        ks = range(len(system.ops) if limit is None else limit)
        terms: List[Term] = [("hh", at("region"))]
        for k in ks:
            op = system.ops[k]
            if op.kind == "relu":
                terms += [("ez", at(f"rt{k}")), ("gg", at(f"r{k}"), at("one")), ("gg", at(f"t{k}"), at("one"))]
            elif op.kind == "mul":
                terms.append(("ez", at(f"w{k}")))
                if any(f.label == f"s{k}sector" for f in facts):
                    terms.append(("hh", at(f"s{k}sector")))
            else:
                terms += [("gg", at(f"lo{k}"), at("one")), ("gg", at(f"hi{k}"), at("one")), ("gg", at(f"lo{k}"), at(f"hi{k}"))]
        return terms

    def registers(row: Row) -> int:
        """How many registers a row can see (its proof only needs those)."""
        return max([i - system.n for i, _ in row if i > system.n], default=0)

    for k, op in enumerate(system.ops):
        if op.kind == "relu":
            lo, hi = region.range(op.a)
            if lo > 0 or hi < 0:  # a neuron that never switches on this region
                g = op.a if lo > 0 else tuple((i, -v) for i, v in op.a)
                proof = search.prove(sym(g, one), facts, structural(registers(op.a)), name=f"sign of neuron {k}")
                step = Step("lin", (proof,), g=g)
                steps.append(step)
                facts = apply_step(system, facts, step, f"on{k}" if lo > 0 else f"off{k}")
        elif op.kind == "mul":
            lo, hi = region.range(op.a)
            limit = registers(op.a)
            i = at(f"w{k}")

            def bound(what: str, row_at: Callable[[float], Tuple[Row, int]]) -> Tuple[Proof, int]:
                """Prove the tightest of a few increasingly generous bounds."""
                for pad in (0.02, 0.05, 0.12, 0.3, 1.0):
                    row, value = row_at(pad * (hi - lo))
                    try:
                        return search.prove(sym(row, one), facts, structural(limit), name=f"{what} bound of factor {k}"), value
                    except SearchFailure as err:
                        say(f"  {err}; widening")
                raise SearchFailure(f"no {what} bound for factor {k}")

            def lower(pad: float) -> Tuple[Row, int]:
                v = _round_down(lo - pad)
                return above(system, op.a, v), v

            def upper(pad: float) -> Tuple[Row, int]:
                v = _round_up(hi + pad)
                return below(system, op.a, v), v

            p_lo, lo_i = bound("lower", lower)
            p_hi, hi_i = bound("upper", upper)
            proofs = (p_lo, p_hi)
            step = Step("rng", proofs, i=i, lo=lo_i, hi=hi_i)
            steps.append(step)
            facts = apply_step(system, facts, step, f"s{k}")

    safe = tuple(
        search.prove(sym(row, one), facts, structural(registers(row)), name=f"safety row {name}")
        for name, row in zip(system.safe_names or [str(i) for i in range(len(system.safe))], system.safe)
    )
    terms = structural()
    neurons = [k for k, op in enumerate(system.ops) if op.kind == "relu"]
    for k in neurons:
        for sign, other in (("on", "t"), ("off", "r")):
            if any(f.label == f"{sign}{k}" for f in facts):
                terms.append(("gg", at(f"{sign}{k}"), at(f"{other}{k}")))
    sides = [(k, at(f"{s}{k}")) for k in neurons for s in "rt"]
    terms += [("gg", i, j) for a, (k, i) in enumerate(sides) for m, j in sides[a + 1 :] if m != k]
    if not system.eps:
        # The claim is then V(s_next) <= rate V(s). It holds with equality at the origin, so
        # facts that mention the constant coordinate cannot take part in the proof.
        terms = [t for t in terms if system.one not in coordinates(candidate_form(system, facts, t))]
    main = search.prove(main_target(system), facts, terms, name="decrease")
    return Certificate(tuple(steps), main, safe)
