"""The ``ring`` tactic: proves identities in commutative (semi)rings by normalising both sides.

A polynomial is a sorted list of signed monomials and a monomial is a sorted tuple of atoms, so
two equal polynomials get the same normal form. Every rewriting step is one lemma from
``theory/algebra.cic0`` (names starting with ``ring_``), which makes the output an ordinary
proof term for the kernel to check.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from forge.cic0.core import APP, CONST, LIT, L1, NAT, SUCC, CicError, Expr, app, const, get_app, lit, show

Mono = Tuple[int, ...]
Poly = List[Tuple[Mono, int]]  # sorted by monomial, signs +1 / -1, repeated entries allowed


class RingTactic:
    def __init__(self, el: Any, ty: Expr, rules: Sequence[Tuple[bool, Any]], pos: Optional[int]):
        self.el, self.env, self.rules, self.pos = el, el.env, rules, pos
        s = el.carrier(ty)
        if s is None and self.env.defeq(ty, NAT):
            s = const(el.ALG + "natSemi")
        if s is None:
            raise el.error(f"ring: no algebraic structure on {show(ty)}", pos)
        self.S = s
        h, args = get_app(s)
        self.R = args[0] if h.k == CONST and h.a == el.ALG + "OrdRing.toCSemi" else None
        self.car = app(const(el.ALG + "CSemi.car"), s)
        self.zero = app(const(el.ALG + "CSemi.zero"), s)
        self.one = app(const(el.ALG + "CSemi.one"), s)
        self.atoms: List[Expr] = []
        self.atom_id: Dict[int, int] = {}
        self.memo: Dict[int, Tuple[Poly, Expr]] = {}

    # -- terms --------------------------------------------------------------
    def lemma(self, name: str, *args: Expr) -> Expr:
        return app(const(self.el.ALG + "ring_" + name), self.S, *args)

    def rlemma(self, name: str, *args: Expr) -> Expr:
        if self.R is None:
            raise self.el.error("ring: subtraction outside an ordered ring", self.pos)
        return app(const(self.el.ALG + "ring_" + name), self.R, *args)

    def plus(self, a: Expr, b: Expr) -> Expr:
        return app(const(self.el.ALG + "CSemi.add"), self.S, a, b)

    def times(self, a: Expr, b: Expr) -> Expr:
        return app(const(self.el.ALG + "CSemi.mul"), self.S, a, b)

    def minus(self, a: Expr) -> Expr:
        return app(const(self.el.ALG + "OrdRing.neg"), self.R, a)

    def refl(self, a: Expr) -> Expr:
        return app(const("Eq.refl", [L1]), self.car, a)

    def trans(self, a: Expr, b: Expr, c: Expr, h: Expr, g: Expr) -> Expr:
        return app(const("Eq.trans", [L1]), self.car, a, b, c, h, g)

    def mono(self, m: Mono) -> Expr:
        out = self.one
        for i in reversed(m):
            out = self.times(self.atoms[i], out)
        return out

    def signed(self, m: Tuple[Mono, int]) -> Expr:
        t = self.mono(m[0])
        return t if m[1] > 0 else self.minus(t)

    def poly(self, p: Poly) -> Expr:
        out = self.zero
        for m in reversed(p):
            out = self.plus(self.signed(m), out)
        return out

    # -- arithmetic on normal forms, with proofs ------------------------------
    def add(self, p: Poly, q: Poly) -> Tuple[Poly, Expr]:
        if not p:
            return q, self.lemma("zero_add", self.poly(q))
        if not q:
            return p, self.lemma("add_zero", self.poly(p))
        (m, s), (n, t) = p[0], q[0]
        if m == n and s != t:
            r, h = self.add(p[1:], q[1:])
            name = "cancel_pn" if s > 0 else "cancel_np"
            return r, self.rlemma(name, self.mono(m), self.poly(p[1:]), self.poly(q[1:]), self.poly(r), h)
        if m <= n:
            r, h = self.add(p[1:], q)
            return [p[0]] + r, self.lemma("add_l", self.signed(p[0]), self.poly(p[1:]), self.poly(q), self.poly(r), h)
        r, h = self.add(p, q[1:])
        return [q[0]] + r, self.lemma("add_r", self.signed(q[0]), self.poly(p), self.poly(q[1:]), self.poly(r), h)

    def insert(self, x: Tuple[Mono, int], q: Poly) -> Tuple[Poly, Expr]:
        """x + q for a single monomial x."""
        if not q or (x[0] <= q[0][0] and not (x[0] == q[0][0] and x[1] != q[0][1])):
            r = [x] + q
            return r, self.refl(self.poly(r))
        if x[0] == q[0][0]:
            name = "insert_pn" if x[1] > 0 else "insert_np"
            return q[1:], self.rlemma(name, self.mono(x[0]), self.poly(q[1:]))
        r, h = self.insert(x, q[1:])
        return [q[0]] + r, self.lemma("add_r", self.signed(q[0]), self.signed(x), self.poly(q[1:]), self.poly(r), h)

    def mul_mono(self, m: Mono, n: Mono) -> Tuple[Mono, Expr]:
        if not m:
            return n, self.lemma("one_mul", self.mono(n))
        if not n:
            return m, self.lemma("mul_one", self.mono(m))
        if m[0] <= n[0]:
            r, h = self.mul_mono(m[1:], n)
            return (m[0],) + r, self.lemma("mul_l", self.atoms[m[0]], self.mono(m[1:]), self.mono(n), self.mono(r), h)
        r, h = self.mul_mono(m, n[1:])
        return (n[0],) + r, self.lemma("mul_r", self.atoms[n[0]], self.mono(m), self.mono(n[1:]), self.mono(r), h)

    def mul_signed(self, x: Tuple[Mono, int], y: Tuple[Mono, int]) -> Tuple[Tuple[Mono, int], Expr]:
        r, h = self.mul_mono(x[0], y[0])
        if x[1] > 0 and y[1] > 0:
            return (r, 1), h
        name = {(-1, 1): "neg_mul", (1, -1): "mul_neg", (-1, -1): "neg_mul_neg"}[(x[1], y[1])]
        return (r, x[1] * y[1]), self.rlemma(name, self.mono(x[0]), self.mono(y[0]), self.mono(r), h)

    def mul_mono_poly(self, x: Tuple[Mono, int], q: Poly) -> Tuple[Poly, Expr]:
        if not q:
            return [], self.lemma("mul_zero", self.signed(x))
        a, h1 = self.mul_signed(x, q[0])
        b, h2 = self.mul_mono_poly(x, q[1:])
        r, h3 = self.insert(a, b)
        return r, self.lemma(
            "mul_add", self.signed(x), self.signed(q[0]), self.poly(q[1:]), self.signed(a), self.poly(b), self.poly(r), h1, h2, h3
        )

    def mul(self, p: Poly, q: Poly) -> Tuple[Poly, Expr]:
        if not p:
            return [], self.lemma("zero_mul", self.poly(q))
        a, h1 = self.mul_mono_poly(p[0], q)
        b, h2 = self.mul(p[1:], q)
        r, h3 = self.add(a, b)
        return r, self.lemma(
            "add_mul", self.signed(p[0]), self.poly(p[1:]), self.poly(q), self.poly(a), self.poly(b), self.poly(r), h1, h2, h3
        )

    def neg(self, p: Poly) -> Tuple[Poly, Expr]:
        if not p:
            return [], self.rlemma("neg_zero")
        (m, s), rest = p[0], p[1:]
        r, h2 = self.neg(rest)
        x = (m, -s)
        h1 = self.refl(self.minus(self.mono(m))) if s > 0 else self.rlemma("neg_neg", self.mono(m))
        return [x] + r, self.rlemma("neg_add", self.signed(p[0]), self.poly(rest), self.signed(x), self.poly(r), h1, h2)

    # -- reading expressions --------------------------------------------------
    def normal(self, e: Expr) -> Tuple[Poly, Expr]:
        """(normal form p, proof of e = p)"""
        got = self.memo.get(e.uid)
        if got is None:
            got = self.memo[e.uid] = self._normal(e)
        return got

    def _binary(self, lemma: str, a: Expr, b: Expr, op) -> Tuple[Poly, Expr]:
        p, h1 = self.normal(a)
        q, h2 = self.normal(b)
        r, h3 = op(p, q)
        return r, self.lemma(lemma, a, b, self.poly(p), self.poly(q), self.poly(r), h1, h2, h3)

    def _normal(self, e: Expr) -> Tuple[Poly, Expr]:
        for rev, rule in self.rules:
            saved = dict(self.env.meta)
            _, l, r, h = self.el.equation(rev, rule, self.pos)
            if self.env.defeq(l, e):
                r, h = self.env.inst(r), self.env.inst(h)
                p, g = self.normal(r)
                return p, self.trans(e, r, self.poly(p), h, g)
            self.env.meta = saved
        h, args = get_app(e)
        name = h.a if h.k == CONST else ""
        alg = self.el.ALG
        if name in (alg + "CSemi.add", "Nat.add") and len(args) >= 2:
            return self._binary("add_congr", args[-2], args[-1], self.add)
        if name in (alg + "CSemi.mul", "Nat.mul") and len(args) >= 2:
            return self._binary("mul_congr", args[-2], args[-1], self.mul)
        if name == alg + "OrdRing.neg" and len(args) == 2:
            p, h1 = self.normal(args[1])
            r, h2 = self.neg(p)
            return r, self.rlemma("neg_congr", args[1], self.poly(p), self.poly(r), h1, h2)
        if name == "Nat.succ" and len(args) == 1:
            return self._binary("add_congr", args[0], lit(1), self.add)
        if name in (alg + "CSemi.zero", "Nat.zero") or (e.k == LIT and e.a == 0):
            return [], self.refl(self.zero)
        if name == alg + "CSemi.one" or (e.k == LIT and e.a == 1):
            return [((), 1)], self.lemma("one_nf")
        i = self.atom_id.get(e.uid)
        if i is None:
            i = next((j for j, a in enumerate(self.atoms) if self.env.defeq(a, e)), None)
            if i is None:
                i = len(self.atoms)
                self.atoms.append(e)
            self.atom_id[e.uid] = i
        return [((i,), 1)], self.lemma("atom_nf", self.atoms[i])

    def display(self, p: Poly) -> str:
        parts = []
        for m, s in p:
            parts.append(("+ " if s > 0 else "- ") + ("*".join(show(self.atoms[i])[:160] for i in m) or "1"))
        return " ".join(parts) or "0"

    def prove(self, a: Expr, b: Expr) -> Expr:
        if a is b:
            return self.refl(a)
        p, h = self.normal(a)
        q, g = self.normal(b)
        if p != q:
            raise self.el.error(f"ring: not an identity\n    left  {self.display(p)}\n    right {self.display(q)}", self.pos)
        nf = self.poly(p)
        return self.trans(a, nf, b, h, app(const("Eq.symm", [L1]), self.car, b, nf, g))
