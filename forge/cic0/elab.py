"""Elaborator: turns parsed theory files into core terms, filling in implicit arguments.

The ``ring`` tactic lives in ``forge/cic0/ring.py``. Everything produced here is re-checked by
an external kernel; the checks below exist to give readable errors early.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from forge.cic0 import core as C
from forge.cic0.core import (
    APP, CONST, FVAR, LAM, L0, L1, LIT, MVAR, PI, SORT, CicError, Decl, Env, Expr, abstract, app, bind_lam, bind_pi,
    const, fvar, get_app, instantiate, lam, lift, lit, lparam, pi, replace_term, show, sort,
)
from forge.cic0.inductive import add_inductive, add_projections
from forge.cic0.syntax import Binder, Parser

BOOL = const("Bool")
TRUE = const("Bool.true")


def mk_eq(ty: Expr, a: Expr, b: Expr) -> Expr:
    return app(const("Eq", [L1]), ty, a, b)


class Elaborator:
    ALG = "Lifted."  # namespace that holds CSemi, OrdRing, natSemi and the ring_ lemmas

    def __init__(self, env: Optional[Env] = None):
        self.env = env or Env()
        self.ns = ""
        self.src = ""
        self.parser: Optional[Parser] = None
        self.locals: List[Tuple[str, Expr]] = []
        self.where = ""
        self.sources: Dict[str, str] = {}

    # -- errors -------------------------------------------------------------
    def error(self, msg: str, pos: Optional[int] = None) -> CicError:
        line = self.src.count("\n", 0, pos) + 1 if pos is not None else "?"
        ctx = "\n".join(
            f"    {n} : {show(self.env.inst(v.c))[:300]}" if v.k == FVAR else f"    {n} := {show(v)[:300]}"
            for n, v in self.locals[-14:]
        )
        return CicError(f"[{self.where}] line {line}: {msg}\n  context:\n{ctx}")

    # -- commands -----------------------------------------------------------
    def load(self, src: str) -> None:
        self.src = src
        self.parser = Parser(src)
        for cmd in self.parser.commands():
            kind = cmd[0]
            if kind == "namespace":
                self.ns = cmd[1]
            elif kind == "end":
                self.ns = ""
            elif kind in ("def", "theorem"):
                self.declare(kind, *cmd[1:])
            elif kind == "inductive":
                self.inductive(*cmd[1:])
            elif kind == "structure":
                self.structure(*cmd[1:])

    def full(self, name: str) -> str:
        return f"{self.ns}.{name}" if self.ns and not name.startswith("_root.") else name.replace("_root.", "")

    def telescope(self, binders: Sequence[Binder]) -> Tuple[List[Expr], List[bool]]:
        fvs: List[Expr] = []
        imp: List[bool] = []
        for names, ty, implicit in binders:
            if ty is None:
                raise self.error(f"binder {names} needs a type")
            for n in names:
                t = self.env.inst(self.elab_type(ty))
                v = fvar(n, t)
                fvs.append(v)
                imp.append(implicit)
                self.locals.append((n, v))
        return fvs, imp

    def declare(self, kind: str, name: str, lps, binders, ty, val, line: int, text: str) -> None:
        full = self.full(name)
        self.where = full
        self.locals = []
        fvs, imp = self.telescope(binders)
        t = self.env.inst(self.elab_type(ty))
        self.no_metas(t, full)
        v = self.env.inst(self.elab(val, t))
        self.no_metas(v, full)
        dty = bind_pi(fvs, t, imp)
        dval = bind_lam(fvs, v, imp)
        if dval.hasf or dty.hasf:
            raise self.error("a local variable escaped its scope")
        height = 0
        if kind == "def":
            height = 1 + self.max_height(dval)
        self.env.add(Decl("def" if kind == "def" else "thm", full, tuple(lps), dty, dval, height=height))
        self.sources[full] = text
        self.locals = []

    def max_height(self, e: Expr) -> int:
        seen, stack, best = set(), [e], 0
        while stack:
            x = stack.pop()
            if x.uid in seen:
                continue
            seen.add(x.uid)
            if x.k == CONST and x.a in self.env.decls:
                best = max(best, self.env.decls[x.a].height)
            for y in (x.a, x.b, x.c):
                if isinstance(y, Expr):
                    stack.append(y)
        return best

    def no_metas(self, e: Expr, what: str) -> None:
        if e.hasm:
            seen, stack = set(), [e]
            while stack:
                x = stack.pop()
                if x.uid in seen or not x.hasm:
                    continue
                seen.add(x.uid)
                if x.k == MVAR:
                    raise self.error(f"could not infer an implicit argument of type {show(self.env.inst(self.env.meta_type[x.a]))[:500]}")
                for y in (x.a, x.b, x.c):
                    if isinstance(y, Expr):
                        stack.append(y)
            raise self.error(f"unsolved universe level in {what}")

    def inductive(self, name: str, lps, binders, ty, ctors, line: int, text: str) -> None:
        full = self.full(name)
        self.where = full
        self.locals = []
        params, imp = self.telescope(binders)
        t = self.env.inst(self.elab_type(ty))
        ity = bind_pi(params, t, imp)
        me_us = [lparam(u) for u in lps]
        # Constructor types mention the type being defined: elaborate against a stub first.
        stub = Env(dict(self.env.decls), list(self.env.order))
        stub.meta, stub.meta_type = self.env.meta, self.env.meta_type
        stub.add(Decl("ind", full, tuple(lps), ity, nparams=len(params)))
        saved, self.env = self.env, stub
        self.self_params = (name, full, me_us, params)
        out = []
        base = list(self.locals)
        for cname, cb, cty in ctors:
            self.locals = list(base)
            fields, fimp = self.telescope(cb)
            ct = self.env.inst(self.elab_type(cty))
            out.append((f"{full}.{cname}", bind_pi(params + fields, ct, [True] * len(params) + fimp)))
        self.self_params = None
        self.env = saved
        add_inductive(self.env, full, lps, ity, len(params), out)
        self.sources[full] = text
        self.locals = []

    self_params: Optional[Tuple[str, str, List[Any], List[Expr]]] = None

    def structure(self, name: str, lps, binders, ty, fields, line: int, text: str) -> None:
        full = self.full(name)
        self.where = full
        self.locals = []
        params, imp = self.telescope(binders)
        t = self.env.inst(self.elab_type(ty))
        ity = bind_pi(params, t)
        us = [lparam(u) for u in lps]
        fvs = []
        for fname, fty in fields:
            v = fvar(fname, self.env.inst(self.elab_type(fty)))
            self.no_metas(v.c, fname)
            fvs.append(v)
            self.locals.append((fname, v))
        cty = bind_pi(params + fvs, app(const(full, us), *params), [True] * len(params) + [False] * len(fvs))
        add_inductive(self.env, full, lps, ity, len(params), [(f"{full}.mk", cty)])
        add_projections(self.env, full, [f for f, _ in fields])
        self.sources[full] = text
        self.locals = []

    # -- names --------------------------------------------------------------
    def lookup(self, name: str) -> Optional[Expr]:
        for n, v in reversed(self.locals):
            if n == name:
                return v
        return None

    def resolve(self, name: str, pos: int) -> Tuple[Expr, List[str]]:
        """A name, possibly followed by field accesses: returns the head and the remaining fields."""
        parts = name.split(".")
        v = self.lookup(parts[0])
        if v is not None:
            return v, parts[1:]
        prefixes = [""]
        if self.ns:
            segs = self.ns.split(".")
            prefixes = [".".join(segs[:i]) + "." for i in range(len(segs), 0, -1)] + [""]
        for cut in range(len(parts), 0, -1):
            base = ".".join(parts[:cut])
            for p in prefixes:
                d = self.env.decls.get(p + base)
                if d is not None:
                    return const(p + base, [self.env.new_level_meta() for _ in d.lparams]), parts[cut:]
        raise self.error(f"unknown name {name!r}", pos)

    def field(self, e: Expr, name: str, pos: int) -> Expr:
        ty = self.env.inst(self.env.infer(e))
        for t in (ty, self.env.whnf(ty)):
            h, _ = get_app(t)
            x = e
            while h.k == CONST:
                f = {"1": "left", "2": "right"}.get(name, name) if h.a == "And" else name
                if f"{h.a}.{f}" in self.env.decls:
                    return self.apply_explicit(f"{h.a}.{f}", x)
                parent = f"{h.a}.toCSemi"  # an ordered ring is also a semiring
                if parent not in self.env.decls:
                    break
                x = self.apply_explicit(parent, x)
                h, _ = get_app(self.env.infer(x))
        raise self.error(f"no field {name!r} on a term of type {show(ty)[:300]}", pos)

    def apply_explicit(self, fname: str, arg: Expr) -> Expr:
        d = self.env.decls[fname]
        f = const(fname, [self.env.new_level_meta() for _ in d.lparams])
        t = self.env.infer(f)
        while t.k == PI and t.d:
            m = self.env.new_meta(t.a)
            f, t = app(f, m), instantiate(t.b, [m])
        if not self.env.defeq(t.a, self.env.infer(arg)):
            raise CicError(f"cannot apply {fname} to {show(arg)}")
        return self.env.inst(app(f, arg))

    # -- terms --------------------------------------------------------------
    def elab_type(self, t: Any) -> Expr:
        e = self.elab(t, None)
        s = self.env.whnf(self.env.inst(self.env.infer(e)))
        if s.k != SORT:
            raise self.error(f"expected a type, got {show(e)} : {show(s)}", t[-1] if isinstance(t[-1], int) else None)
        return e

    def carrier(self, ty: Expr) -> Optional[Expr]:
        """The semiring S if ``ty`` is ``CSemi.car S``."""
        ty = self.env.inst(ty)
        for _ in range(6):
            h, args = get_app(ty)
            if h.k == CONST and h.a == self.ALG + "CSemi.car" and len(args) == 1:
                return args[0]
            n = self.env.whnf_core(ty)
            if n is ty:
                n = self.env.unfold(ty)
            if n is None:
                return None
            ty = n
        return None

    def ring_of(self, s: Expr, pos: int) -> Expr:
        s = self.env.inst(s)
        h, args = get_app(s)
        if h.k == CONST and h.a == self.ALG + "OrdRing.toCSemi":
            return args[0]
        raise self.error(f"this operation needs an ordered ring, got {show(s)}", pos)

    def csemi(self, op: str, s: Expr, *args: Expr) -> Expr:
        return app(const(f"{self.ALG}CSemi.{op}"), s, *args)

    def ordring(self, op: str, r: Expr, *args: Expr) -> Expr:
        return app(const(f"{self.ALG}OrdRing.{op}"), r, *args)

    def coerce(self, e: Expr, expected: Optional[Expr], pos: Optional[int]) -> Expr:
        if expected is None:
            return e
        ty = self.env.infer(e)
        if not self.env.defeq(ty, expected):
            raise self.error(
                f"type mismatch\n    term     {show(self.env.inst(e))[:700]}\n    has type {show(self.env.inst(ty))[:1500]}\n    expected {show(self.env.inst(expected))[:1500]}", pos
            )
        return e

    POSTPONED = {"fun", "ring", "rfl", "induction", "rw", "anon", "have", "show", "let"}

    def elab(self, t: Any, expected: Optional[Expr]) -> Expr:
        kind = t[0]
        pos = t[-1] if isinstance(t[-1], int) else None
        if expected is not None:
            expected = self.env.inst(expected)
        method = getattr(self, "elab_" + kind)
        return method(t, expected, pos)

    def elab_sort(self, t, expected, pos):
        l = lparam(t[1]) if t[1] else L0
        for _ in range(t[2]):
            l = C.lsucc(l)
        return self.coerce(sort(l), expected, pos)

    def elab_hole(self, t, expected, pos):
        if expected is None:
            raise self.error("cannot infer the type of this hole", pos)
        return self.env.new_meta(expected)

    def elab_num(self, t, expected, pos):
        n = t[1]
        s = self.carrier(expected) if expected is not None else None
        if s is not None and n in (0, 1):
            return self.csemi("zero" if n == 0 else "one", s)
        if s is not None:
            return self.csemi("ofNat", s, lit(n))
        return self.coerce(lit(n), expected, pos)

    def elab_var(self, t, expected, pos):
        return self.elab_app(("app", t, [], pos), expected, pos)

    def elab_at(self, t, expected, pos):
        return self.elab_app(("app", t, [], pos), expected, pos)

    def elab_field(self, t, expected, pos):
        return self.elab_app(("app", t, [], pos), expected, pos)

    def head(self, h: Any) -> Tuple[Expr, bool, List[str]]:
        if h[0] == "var":
            f, fields = self.resolve(h[1], h[-1])
            return f, False, fields
        if h[0] == "at":
            f, fields = self.resolve(h[1], h[-1])
            return f, True, fields
        if h[0] == "field":
            e = self.elab(h[1], None)
            return e, False, [h[2]]
        return self.elab(h, None), False, []

    def elab_app(self, t, expected, pos):
        f, explicit, fields = self.head(t[1])
        for name in fields:
            f = self.field(self.env.inst(f), name, pos)
        ty = self.env.infer(f)
        env, args, pending, i = self.env, t[2], [], 0
        while True:
            ty = env.inst(ty)
            if ty.k != PI:
                w = env.whnf_core(ty)
                ty = w if w.k == PI else (env.whnf(ty) if i < len(args) else ty)
            if ty.k == PI and ((ty.d and not explicit) or i < len(args)):
                m = env.new_meta(ty.a)
                if not ty.d or explicit:
                    pending.append((args[i], m, ty.a))
                    i += 1
                f, ty = app(f, m), instantiate(ty.b, [m])
                continue
            if i == len(args):
                break
            raise self.error(f"too many arguments: {show(env.inst(f))[:300]} : {show(ty)[:300]}", pos)
        # The expected type usually fixes most implicit arguments, so look at it first. The
        # exception is a result like `f a` with `f` still unknown, where a guess would be wrong.
        saved = dict(env.meta)
        early = expected is None or (not self.applied_meta(ty) and env.defeq(ty, expected))
        if not early:
            env.meta = saved
        while pending:
            # Plain arguments first; then `fun`, `ring`, ... whose type should be known by now.
            ready = [p for p in pending if p[0][0] not in self.POSTPONED and not self.applied_meta(env.inst(p[2]))]
            ready = ready or [p for p in pending if not self.applied_meta(env.inst(p[2]))] or pending
            a, m, dom = ready[0]
            pending.remove(ready[0])
            x = self.elab(a, env.inst(dom))
            if env.meta.get(m.a) is None:
                env.meta[m.a] = x
            elif not env.defeq(m, x):
                raise self.error(f"conflicting argument {show(env.inst(x))[:300]}\n    expected {show(env.inst(m))[:300]}", pos)
        f = env.inst(f)
        return f if early else self.coerce(f, expected, pos)

    @staticmethod
    def applied_meta(e: Expr) -> bool:
        seen, stack = set(), [e]
        while stack:
            x = stack.pop()
            if not x.hasm or x.uid in seen:
                continue
            seen.add(x.uid)
            if x.k == APP and get_app(x)[0].k == MVAR:
                return True
            stack += [y for y in (x.a, x.b, x.c) if isinstance(y, Expr)] if x.k != FVAR else []
        return False

    def intro_binders(self, binders, expected, pos):
        """Yields the free variables for ``fun`` binders, reading missing types off ``expected``."""
        fvs, imps = [], []
        for names, ty, implicit in binders:
            for n in names:
                dom = None
                if expected is not None:
                    expected = self.env.inst(expected)
                    if expected.k != PI:
                        expected = self.env.whnf(expected)
                    if expected.k != PI:
                        raise self.error(f"too many binders in fun; the expected type is {show(expected)[:500]}", pos)
                    dom = expected.a
                if ty is not None:
                    given = self.env.inst(self.elab_type(ty))
                    if dom is not None and not self.env.defeq(given, dom):
                        raise self.error(f"binder {n} : {show(given)} but expected {show(dom)}", pos)
                    dom = dom if dom is not None and not dom.hasm else given
                if dom is None:
                    raise self.error(f"cannot infer the type of binder {n}", pos)
                v = fvar(n, self.env.inst(dom))
                fvs.append(v)
                imps.append(implicit or bool(expected is not None and expected.d))
                self.locals.append((n, v))
                if expected is not None:
                    expected = instantiate(expected.b, [v])
        return fvs, imps, expected

    def elab_fun(self, t, expected, pos):
        depth = len(self.locals)
        fvs, imps, rest = self.intro_binders(t[1], expected, pos)
        body = self.env.inst(self.elab(t[2], rest))
        del self.locals[depth:]
        return bind_lam(fvs, body, imps)

    def elab_pi(self, t, expected, pos):
        depth = len(self.locals)
        fvs, imps = self.telescope(t[1])
        body = self.env.inst(self.elab_type(t[2]))
        del self.locals[depth:]
        return self.coerce(bind_pi(fvs, body, imps), expected, pos)

    def elab_arrow(self, t, expected, pos):
        a = self.env.inst(self.elab_type(t[1]))
        b = self.env.inst(self.elab_type(t[2]))
        return self.coerce(pi("a", a, lift(b, 1)), expected, pos)

    def pair(self, l, r, expected, pos):
        """Elaborate both sides of an operator at a common type."""
        if expected is not None and not expected.hasm:
            return self.elab(l, expected), self.elab(r, expected), expected
        first, second = (r, l) if l[0] == "num" or (l[0] == "neg" and r[0] not in ("num", "neg")) else (l, r)
        x = self.elab(first, None)
        ty = self.env.inst(self.env.infer(x))
        y = self.elab(second, ty)
        return (y, x, ty) if first is r else (x, y, ty)

    def elab_bin(self, t, expected, pos):
        op = t[1]
        if op == "^":  # powers are only written for natural numbers
            return self.coerce(app(const("Nat.pow"), self.elab(t[2], C.NAT), self.elab(t[3], C.NAT)), expected, pos)
        a, b, ty = self.pair(t[2], t[3], expected, pos)
        s = self.carrier(ty)
        if s is None:
            if not self.env.defeq(ty, C.NAT):
                raise self.error(f"arithmetic on {show(ty)}", pos)
            name = {"+": "Nat.add", "*": "Nat.mul"}.get(op)
            if name is None:
                raise self.error("no subtraction on Nat", pos)
            return app(const(name), a, b)
        if op == "-":
            return self.csemi("add", s, a, self.ordring("neg", self.ring_of(s, pos), b))
        return self.csemi({"+": "add", "*": "mul"}[op], s, a, b)

    def elab_neg(self, t, expected, pos):
        a = self.elab(t[1], expected)
        s = self.carrier(self.env.infer(a))
        if s is None:
            raise self.error("negation needs a ring element", pos)
        return self.ordring("neg", self.ring_of(s, pos), a)

    def elab_rel(self, t, expected, pos):
        op = t[1]
        a, b, ty = self.pair(t[2], t[3], None, pos)
        if op == "=":
            l = self.env.sort_of(ty)
            return self.coerce(app(const("Eq", [l]), ty, a, b), expected, pos)
        s = self.carrier(ty)
        if s is not None and not self.env.defeq(ty, C.NAT):
            if op == "<":
                raise self.error("strict order is only defined on Nat", pos)
            return self.coerce(self.ordring("le", self.ring_of(s, pos), a, b), expected, pos)
        left = app(C.SUCC, a) if op == "<" else a
        return self.coerce(mk_eq(BOOL, app(const("Nat.ble"), left, b), TRUE), expected, pos)

    def elab_ascribe(self, t, expected, pos):
        ty = self.env.inst(self.elab_type(t[2]))
        return self.coerce(self.elab(t[1], ty), expected, pos)

    def elab_show(self, t, expected, pos):
        ty = self.env.inst(self.elab_type(t[1]))
        if expected is not None and not self.env.defeq(ty, expected):
            raise self.error(f"show: {show(ty)[:900]}\n    is not {show(self.env.inst(expected))[:900]}", pos)
        return self.elab(t[2], ty)

    def elab_have(self, t, expected, pos):
        _, name, ty, val, body, _ = t
        if ty is not None:
            vt = self.env.inst(self.elab_type(ty))
            v = self.env.inst(self.elab(val, vt))
        else:
            v = self.env.inst(self.elab(val, None))
            vt = self.env.inst(self.env.infer(v))
        h = fvar(name, vt)
        self.locals.append((name, h))
        b = self.env.inst(self.elab(body, expected))
        self.locals.pop()
        return app(bind_lam([h], b), v)

    def elab_let(self, t, expected, pos):
        _, name, ty, val, body, _ = t
        vt = self.env.inst(self.elab_type(ty)) if ty is not None else None
        v = self.env.inst(self.elab(val, vt))
        self.locals.append((name, v))
        b = self.elab(body, expected)
        self.locals.pop()
        return b

    def elab_rfl(self, t, expected, pos):
        if expected is None:
            raise self.error("rfl needs an expected type", pos)
        h, args = get_app(self.env.inst(expected))
        if not (h.k == CONST and h.a == "Eq"):
            h, args = get_app(self.env.whnf(expected))
        if not (h.k == CONST and h.a == "Eq") or len(args) != 3:
            raise self.error(f"rfl: not an equality: {show(expected)[:500]}", pos)
        if not self.env.defeq(args[1], args[2]):
            raise self.error(f"rfl: sides are not definitionally equal\n    {show(self.env.inst(args[1]))[:900]}\n    {show(self.env.inst(args[2]))[:900]}", pos)
        return app(const("Eq.refl", h.b), args[0], self.env.inst(args[1]))

    def elab_anon(self, t, expected, pos):
        if expected is None:
            raise self.error("⟨...⟩ needs an expected type", pos)
        ty = self.env.whnf(expected)
        h, args = get_app(ty)
        d = self.env.decls.get(h.a) if h.k == CONST else None
        if d is None or d.kind != "ind" or len(d.ctors) != 1:
            raise self.error(f"⟨...⟩: {show(ty)} is not a structure", pos)
        cd = self.env.decls[d.ctors[0]]
        items = t[1]
        if len(items) > cd.nfields:
            items = items[: cd.nfields - 1] + [("anon", items[cd.nfields - 1 :], pos)]
        f = app(const(cd.name, h.b), *args[: d.nparams])
        fty = self.env.infer(f)
        for it in items:
            x = self.env.inst(self.elab(it, fty.a))
            f, fty = app(f, x), instantiate(fty.b, [x])
        return self.coerce(f, expected, pos)

    def elab_induction(self, t, expected, pos):
        _, target, cases, _ = t
        if expected is None:
            raise self.error("induction needs an expected type", pos)
        x = self.env.inst(self.elab(target, None))
        goal = self.env.inst(expected)
        xty = self.env.whnf(self.env.inst(self.env.infer(x)))
        h, args = get_app(xty)
        d = self.env.decls.get(h.a) if h.k == CONST else None
        if d is None or d.kind != "ind":
            raise self.error(f"induction on a term of type {show(xty)}", pos)
        params, idx = args[: d.nparams], args[d.nparams :]
        if x.k == FVAR:
            v, g = x, goal
        else:
            v = fvar("x", xty)
            g = replace_term(goal, x, v)
        if any(i.k != FVAR for i in idx):
            raise self.error("induction: indices must be variables; use rw for equalities", pos)
        motive = bind_lam(list(idx) + [v], g)
        r = self.env.decls[f"{d.name}.rec"]
        lvls = list(h.b)
        if len(r.lparams) > len(d.lparams):
            lvls = [C.lnorm(self.env.sort_of(g))] + lvls
        f = app(const(r.name, lvls), *params, motive)
        fty = self.env.infer(f)
        given = {c: (names, body) for c, names, body in cases}
        if len(given) != len(cases):
            raise self.error("induction: a case is given twice", pos)
        for cname in d.ctors:
            short = cname.rsplit(".", 1)[-1]
            if short not in given:
                raise self.error(f"induction: missing case {short}", pos)
            names, body = given.pop(short)
            fty = self.env.whnf_core(fty)
            minor = fty.a
            cd = self.env.decls[cname]
            depth = len(self.locals)
            fvs = []
            mt = minor
            k = 0
            while True:
                mt = self.env.whnf_core(mt) if mt.k != PI else mt
                if k >= self._arity(cd, d):
                    break
                n = names[k] if k < len(names) else f"_{mt.c}"
                w = fvar(n, self.env.whnf_core(mt.a) if mt.a.k == APP else mt.a)
                fvs.append(w)
                self.locals.append((n, w))
                mt = instantiate(mt.b, [w])
                k += 1
            if len(names) > k:
                raise self.error(f"case {short} has {k} variables, {len(names)} names given", pos)
            b = self.env.inst(self.elab(body, self.env.whnf_core(mt)))
            del self.locals[depth:]
            m = bind_lam(fvs, b)
            f, fty = app(f, m), instantiate(fty.b, [m])
        if given:
            raise self.error(f"induction: unknown cases {sorted(given)}", pos)
        return app(f, *idx, x)

    def _arity(self, cd: Decl, d: Decl) -> int:
        """Fields plus induction hypotheses of a constructor."""
        n, t, me = cd.nfields, cd.type, d.name
        rec = 0
        while t.k == PI:
            h, _ = get_app(t.a)
            if h.k == CONST and h.a == me:
                rec += 1
            t = t.b
        return n + rec

    # -- rewriting ----------------------------------------------------------
    def equation(self, rev: bool, rule: Any, pos) -> Tuple[Expr, Expr, Expr, Expr]:
        """(type, lhs, rhs, proof) of a rewrite rule, oriented left to right."""
        h = self.env.inst(self.elab(rule, None))
        ty = self.env.inst(self.env.infer(h))
        while ty.k == PI:
            m = self.env.new_meta(ty.a)
            h, ty = app(h, m), instantiate(ty.b, [m])
        g, args = get_app(ty)
        if not (g.k == CONST and g.a == "Eq"):
            g, args = get_app(self.env.whnf(ty))
        if not (g.k == CONST and g.a == "Eq" and len(args) == 3):
            raise self.error(f"not an equation: {show(ty)[:400]}", pos)
        a, l, r = args
        if rev:
            return a, r, l, self.symm(a, l, r, h)
        return a, l, r, h

    def symm(self, ty, a, b, h):
        return app(const("Eq.symm", [L1]), ty, a, b, h)

    def trans(self, ty, a, b, c, h1, h2):
        if a is b:
            return h2
        if b is c:
            return h1
        return app(const("Eq.trans", [L1]), ty, a, b, c, h1, h2)

    def find_instance(self, goal: Expr, l: Expr) -> Optional[Expr]:
        """First closed subterm of the goal that unifies with ``l``."""
        lh, largs = get_app(l)
        seen, stack = set(), [goal]
        while stack:
            x = stack.pop()
            if x.uid in seen:
                continue
            seen.add(x.uid)
            if x.loose == 0 and x.k == l.k:
                h, args = get_app(x)
                if len(args) == len(largs) and (h is lh or h.k == CONST and lh.k == CONST and h.a == lh.a):
                    saved = dict(self.env.meta)
                    if self.env.defeq(l, x):
                        return x
                    self.env.meta = saved
            for y in (x.b, x.a, x.c) if x.k != FVAR else ():
                if isinstance(y, Expr):
                    stack.append(y)
        return None

    def elab_rw(self, t, expected, pos):
        _, rules, body, _ = t
        if expected is None:
            raise self.error("rw needs an expected type", pos)
        goal = self.env.inst(expected)
        steps = []
        for rev, rule in rules:
            ty, l, r, h = self.equation(rev, rule, pos)
            hit = self.find_instance(goal, l)
            if hit is None:
                raise self.error(f"rw: {show(self.env.inst(l))[:500]}\n    does not occur in {show(goal)[:900]}", pos)
            ty, r, h = self.env.inst(ty), self.env.inst(r), self.env.inst(h)
            v = fvar("x", ty)
            steps.append((ty, hit, r, h, bind_lam([v], replace_term(goal, hit, v))))
            goal = replace_term(goal, hit, r)
        out = self.elab(body, goal)
        for ty, a, b, h, motive in reversed(steps):
            out = app(const("rwr", [L1]), ty, a, b, h, motive, out)
        return out

    def elab_ring(self, t, expected, pos):
        from forge.cic0.ring import RingTactic

        if expected is None:
            raise self.error("ring needs an expected type", pos)
        goal = self.env.inst(expected)
        h, args = get_app(goal)
        if not (h.k == CONST and h.a == "Eq"):
            goal = self.env.whnf(goal)
            h, args = get_app(goal)
        if not (h.k == CONST and h.a == "Eq") or goal.hasm:
            raise self.error(f"ring: not a closed equality: {show(goal)[:500]}", pos)
        return RingTactic(self, args[0], t[1], pos).prove(args[1], args[2])
