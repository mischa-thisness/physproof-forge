"""Terms, reduction and conversion for the axiom-free fragment of Lean's type theory.

This is the workbench side of the proof compiler: it exists so that proofs can be
*elaborated* and debugged without a Lean toolchain. It has no proof authority
(``KERNEL_AUTHORITY == 0``). Whatever it produces is exported as ``lean4export`` NDJSON and
judged by an independent kernel, so a bug here can cause a rejection but never a false
"proved".

Representation: terms are interned (structurally equal terms are the same object, ignoring
binder names), bound variables are de Bruijn indices, and free variables carry their own type.
That makes type inference context-free and lets every cache be keyed by object identity.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

KERNEL_AUTHORITY = 0


class CicError(Exception):
    """A term is ill-typed or a declaration is malformed."""


# ---------------------------------------------------------------------------
# Universe levels: ("z",) ("s", l) ("m", a, b) ("i", a, b) ("p", name) ("?", id)
# ---------------------------------------------------------------------------
Level = Tuple[Any, ...]
L0: Level = ("z",)


def lsucc(a: Level) -> Level:
    return ("s", a)


L1: Level = lsucc(L0)
LEVEL_META: Dict[int, Level] = {}
META_IDS = itertools.count()  # one numbering for all environments, because they share LEVEL_META


def lparam(name: str) -> Level:
    return ("p", name)


def linst(a: Level) -> Level:
    """Replace solved level metavariables."""
    k = a[0]
    if k == "?":
        v = LEVEL_META.get(a[1])
        return linst(v) if v is not None else a
    if k == "s":
        return ("s", linst(a[1]))
    if k in ("m", "i"):
        return (k, linst(a[1]), linst(a[2]))
    return a


def lnorm(a: Level) -> Level:
    a = linst(a)
    k = a[0]
    if k == "s":
        return ("s", lnorm(a[1]))
    if k == "m":
        x, y = lnorm(a[1]), lnorm(a[2])
        if x == y or y == L0:
            return x
        if x == L0:
            return y
        if x[0] == "s" and y[0] == "s":
            return ("s", lnorm(("m", x[1], y[1])))
        return ("m", x, y)
    if k == "i":
        x, y = lnorm(a[1]), lnorm(a[2])
        if y == L0:
            return L0
        if y[0] == "s" or x == L0 or x == y:
            return lnorm(("m", x, y)) if y[0] == "s" else y
        return ("i", x, y)
    return a


def lsubst(a: Level, sub: Dict[str, Level]) -> Level:
    k = a[0]
    if k == "p":
        return sub.get(a[1], a)
    if k == "s":
        return ("s", lsubst(a[1], sub))
    if k in ("m", "i"):
        return (k, lsubst(a[1], sub), lsubst(a[2], sub))
    return a


def _lparams(a: Level, out: set) -> set:
    if a[0] == "p":
        out.add(a[1])
    elif a[0] == "s":
        _lparams(a[1], out)
    elif a[0] in ("m", "i"):
        _lparams(a[1], out)
        _lparams(a[2], out)
    return out


def _lleq(a: Level, b: Level, k: int) -> bool:
    """a <= b + k"""
    if a == L0 and k >= 0:
        return True
    if a[0] == "s" and b[0] == "s":
        return _lleq(a[1], b[1], k)
    if a[0] == "s":
        if k > 0 or b[0] in ("m", "i"):
            if k > 0:
                return _lleq(a[1], b, k - 1)
        elif b[0] != "i":
            return _lleq(a[1], b, k - 1)
    if a[0] == "m":
        return _lleq(a[1], b, k) and _lleq(a[2], b, k)
    if b[0] == "s":
        return _lleq(a, b[1], k + 1)
    for x in (a, b):
        if x[0] == "i":
            for p in _lparams(x[2], set()):
                zero, one = {p: L0}, {p: lsucc(lparam(p))}
                return all(_lleq(lnorm(lsubst(a, s)), lnorm(lsubst(b, s)), k) for s in (zero, one))
    if b[0] == "m":
        return _lleq(a, b[1], k) or _lleq(a, b[2], k)
    return a == b and k >= 0


def level_eq(a: Level, b: Level) -> bool:
    a, b = lnorm(a), lnorm(b)
    if a == b:
        return True
    for x, y in ((a, b), (b, a)):
        if x[0] == "?":
            LEVEL_META[x[1]] = y
            return True
        if x[0] == "s" and y[0] == "s":
            return level_eq(x[1], y[1])
    if "?" in repr(a) or "?" in repr(b):
        return False
    return _lleq(a, b, 0) and _lleq(b, a, 0)


# ---------------------------------------------------------------------------
# Terms
# ---------------------------------------------------------------------------
BVAR, FVAR, MVAR, SORT, CONST, APP, LAM, PI, LET, PROJ, LIT = range(11)


class Expr:
    """Interned term. Fields by kind:

    BVAR a=index | FVAR a=id b=name c=type | MVAR a=id | SORT a=level | CONST a=name b=levels
    APP a=fn b=arg | LAM/PI a=type b=body c=binder name d=implicit? | LET a=type b=value c=body d=name
    PROJ a=struct name b=index c=term | LIT a=int
    """

    __slots__ = ("k", "a", "b", "c", "d", "loose", "hasf", "hasm", "uid")

    def __repr__(self) -> str:
        return show(self)


_TABLE: Dict[Tuple[Any, ...], Expr] = {}
_uid = itertools.count()


def _mk(key: Tuple[Any, ...], k: int, a=None, b=None, c=None, d=None, loose=0, hasf=False, hasm=False) -> Expr:
    e = _TABLE.get(key)
    if e is None:
        e = Expr()
        e.k, e.a, e.b, e.c, e.d = k, a, b, c, d
        e.loose, e.hasf, e.hasm, e.uid = loose, hasf, hasm, next(_uid)
        _TABLE[key] = e
    return e


def bvar(i: int) -> Expr:
    return _mk((BVAR, i), BVAR, i, loose=i + 1)


_fresh = itertools.count()


def fvar(name: str, ty: Expr) -> Expr:
    i = next(_fresh)
    return _mk((FVAR, i), FVAR, i, name, ty, hasf=True, hasm=ty.hasm)


def mvar_expr(i: int) -> Expr:
    return _mk((MVAR, i), MVAR, i, hasm=True)


def sort(l: Level) -> Expr:
    l = lnorm(l)
    return _mk((SORT, l), SORT, l, hasm="?" in repr(l))


def const(name: str, us: Sequence[Level] = ()) -> Expr:
    us = tuple(lnorm(u) for u in us)
    return _mk((CONST, name, us), CONST, name, us, hasm=any("?" in repr(u) for u in us))


def app(f: Expr, *args: Expr) -> Expr:
    for x in args:
        f = _mk((APP, f.uid, x.uid), APP, f, x, loose=max(f.loose, x.loose), hasf=f.hasf or x.hasf, hasm=f.hasm or x.hasm)
    return f


def _binder(k: int, name: str, ty: Expr, body: Expr, implicit: bool) -> Expr:
    return _mk(
        (k, ty.uid, body.uid, implicit), k, ty, body, name, implicit,
        loose=max(ty.loose, body.loose - 1, 0), hasf=ty.hasf or body.hasf, hasm=ty.hasm or body.hasm,
    )


def lam(name: str, ty: Expr, body: Expr, implicit: bool = False) -> Expr:
    return _binder(LAM, name, ty, body, implicit)


def pi(name: str, ty: Expr, body: Expr, implicit: bool = False) -> Expr:
    return _binder(PI, name, ty, body, implicit)


def let(name: str, ty: Expr, val: Expr, body: Expr) -> Expr:
    return _mk(
        (LET, ty.uid, val.uid, body.uid), LET, ty, val, body, name,
        loose=max(ty.loose, val.loose, body.loose - 1, 0),
        hasf=ty.hasf or val.hasf or body.hasf, hasm=ty.hasm or val.hasm or body.hasm,
    )


def proj(sname: str, idx: int, e: Expr) -> Expr:
    return _mk((PROJ, sname, idx, e.uid), PROJ, sname, idx, e, loose=e.loose, hasf=e.hasf, hasm=e.hasm)


def lit(n: int) -> Expr:
    return _mk((LIT, n), LIT, n)


PROP = sort(L0)
TYPE = sort(L1)
NAT = const("Nat")
ZERO = const("Nat.zero")
SUCC = const("Nat.succ")


def get_app(e: Expr) -> Tuple[Expr, List[Expr]]:
    args: List[Expr] = []
    while e.k == APP:
        args.append(e.b)
        e = e.a
    args.reverse()
    return e, args


def replace_children(e: Expr, f) -> Expr:
    """Rebuild ``e`` with ``f(child, extra_depth)`` applied to each immediate child."""
    k = e.k
    if k == APP:
        return app(f(e.a, 0), f(e.b, 0))
    if k in (LAM, PI):
        return _binder(k, e.c, f(e.a, 0), f(e.b, 1), e.d)
    if k == LET:
        return let(e.d, f(e.a, 0), f(e.b, 0), f(e.c, 1))
    if k == PROJ:
        return proj(e.a, e.b, f(e.c, 0))
    return e


def lift(e: Expr, n: int) -> Expr:
    if n == 0 or e.loose == 0:
        return e
    memo: Dict[Tuple[int, int], Expr] = {}

    def go(x: Expr, d: int) -> Expr:
        if x.loose <= d:
            return x
        if x.k == BVAR:
            return bvar(x.a + n)
        key = (x.uid, d)
        r = memo.get(key)
        if r is None:
            r = memo[key] = replace_children(x, lambda c, extra: go(c, d + extra))
        return r

    return go(e, 0)


def instantiate(body: Expr, args: Sequence[Expr]) -> Expr:
    """Replace loose bvar i by args[-1-i] (args listed outermost first)."""
    if body.loose == 0 or not args:
        return body
    n = len(args)
    memo: Dict[Tuple[int, int], Expr] = {}

    def go(x: Expr, d: int) -> Expr:
        if x.loose <= d:
            return x
        if x.k == BVAR:
            i = x.a - d
            return lift(args[n - 1 - i], d) if i < n else bvar(x.a - n)
        key = (x.uid, d)
        r = memo.get(key)
        if r is None:
            r = memo[key] = replace_children(x, lambda c, extra: go(c, d + extra))
        return r

    return go(body, 0)


def abstract(e: Expr, fvars: Sequence[Expr]) -> Expr:
    """Turn the given free variables into loose bvars (last one becomes index 0)."""
    if not e.hasf or not fvars:
        return e
    pos = {v.uid: len(fvars) - 1 - i for i, v in enumerate(fvars)}
    memo: Dict[Tuple[int, int], Expr] = {}

    def go(x: Expr, d: int) -> Expr:
        if not x.hasf:
            return x
        if x.k == FVAR:
            i = pos.get(x.uid)
            return x if i is None else bvar(i + d)
        key = (x.uid, d)
        r = memo.get(key)
        if r is None:
            r = memo[key] = replace_children(x, lambda c, extra: go(c, d + extra))
        return r

    return go(e, 0)


def replace_term(e: Expr, old: Expr, new: Expr) -> Expr:
    """Replace every occurrence of the closed-under-binders term ``old`` by ``new``."""
    memo: Dict[Tuple[int, int], Expr] = {}

    def go(x: Expr, d: int) -> Expr:
        if x is old:
            return lift(new, d)
        key = (x.uid, d if new.loose else 0)
        r = memo.get(key)
        if r is None:
            r = memo[key] = replace_children(x, lambda c, extra: go(c, d + extra))
        return r

    return go(e, 0)


def bind_lam(fvars: Sequence[Expr], body: Expr, implicit: Sequence[bool] | None = None) -> Expr:
    out = abstract(body, fvars)
    for i in range(len(fvars) - 1, -1, -1):
        v = fvars[i]
        out = lam(v.b, abstract(v.c, fvars[:i]), out, bool(implicit and implicit[i]))
    return out


def bind_pi(fvars: Sequence[Expr], body: Expr, implicit: Sequence[bool] | None = None) -> Expr:
    out = abstract(body, fvars)
    for i in range(len(fvars) - 1, -1, -1):
        v = fvars[i]
        out = pi(v.b, abstract(v.c, fvars[:i]), out, bool(implicit and implicit[i]))
    return out


def subst_levels(e: Expr, sub: Dict[str, Level]) -> Expr:
    if not sub:
        return e
    memo: Dict[int, Expr] = {}

    def go(x: Expr, _d: int = 0) -> Expr:
        r = memo.get(x.uid)
        if r is None:
            if x.k == SORT:
                r = sort(lsubst(x.a, sub))
            elif x.k == CONST:
                r = const(x.a, [lsubst(u, sub) for u in x.b])
            else:
                r = replace_children(x, go)
            memo[x.uid] = r
        return r

    return go(e)


# ---------------------------------------------------------------------------
# Declarations and environment
# ---------------------------------------------------------------------------
@dataclass
class Rule:
    ctor: str
    nfields: int
    rhs: Expr


@dataclass
class Decl:
    kind: str  # "def" | "thm" | "ind" | "ctor" | "rec" | "axiom" (a bare statement to compare with)
    name: str
    lparams: Tuple[str, ...]
    type: Expr
    value: Optional[Expr] = None
    height: int = 0
    # inductive data
    nparams: int = 0
    nindices: int = 0
    ctors: Tuple[str, ...] = ()
    is_rec: bool = False
    induct: str = ""
    cidx: int = 0
    nfields: int = 0
    nminors: int = 0
    rules: Tuple[Rule, ...] = ()
    is_k: bool = False


@dataclass
class Env:
    decls: Dict[str, Decl] = field(default_factory=dict)
    order: List[str] = field(default_factory=list)
    implicit: Dict[str, Tuple[bool, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._infer: Dict[int, Expr] = {}
        self._whnf: Dict[int, Expr] = {}
        self._core: Dict[int, Expr] = {}
        self._eq: set = set()
        self.meta: Dict[int, Expr] = {}
        self.meta_type: Dict[int, Expr] = {}

    def add(self, d: Decl) -> None:
        if d.name in self.decls:
            raise CicError(f"duplicate declaration {d.name}")
        self.decls[d.name] = d
        self.order.append(d.name)

    # -- metavariables ------------------------------------------------------
    def new_meta(self, ty: Expr) -> Expr:
        i = next(META_IDS)
        self.meta_type[i] = ty
        return mvar_expr(i)

    def new_level_meta(self) -> Level:
        return ("?", next(META_IDS))

    def inst(self, e: Expr) -> Expr:
        """Replace solved metavariables everywhere in ``e``."""
        if not e.hasm:
            return e
        memo: Dict[int, Expr] = {}

        def go(x: Expr, _d: int = 0) -> Expr:
            if not x.hasm:
                return x
            r = memo.get(x.uid)
            if r is not None:
                return r
            if x.k == MVAR:
                v = self.meta.get(x.a)
                r = go(v) if v is not None else x
            elif x.k == SORT:
                r = sort(linst(x.a))
            elif x.k == CONST:
                r = const(x.a, [linst(u) for u in x.b])
            elif x.k == APP:
                f, args = get_app(x)
                g = go(f)
                r = self.beta(g, [go(a) for a in args])
            elif x.k == FVAR:
                r = x
            else:
                r = replace_children(x, go)
            memo[x.uid] = r
            return r

        return go(e)

    @staticmethod
    def beta(f: Expr, args: Sequence[Expr]) -> Expr:
        i = 0
        while i < len(args) and f.k == LAM:
            j = i
            body = f
            while j < len(args) and body.k == LAM:
                body = body.b
                j += 1
            f = instantiate(body, args[i:j])
            i = j
        return app(f, *args[i:])

    # -- reduction ----------------------------------------------------------
    def whnf_core(self, e: Expr) -> Expr:
        """Beta, let, projection and recursor steps, without unfolding definitions."""
        if e.k in (SORT, PI, LAM, LIT, FVAR, BVAR, CONST):
            return e
        cached = self._core.get(e.uid)
        if cached is not None:
            return cached
        start = e
        while True:
            if e.k == MVAR:
                v = self.meta.get(e.a)
                if v is None:
                    break
                e = v
                continue
            if e.k == LET:
                e = instantiate(e.c, [e.b])
                continue
            if e.k == PROJ:
                s = self.whnf(e.c)
                h, args = get_app(s)
                d = self.decls.get(h.a) if h.k == CONST else None
                if d is not None and d.kind == "ctor":
                    e = args[d.nparams + e.b]
                    continue
                break
            if e.k != APP:
                break
            f, args = get_app(e)
            if f.k == LAM:
                e = self.beta(f, args)
                continue
            if f.k == MVAR and self.meta.get(f.a) is not None:
                e = self.beta(self.meta[f.a], args)
                continue
            if f.k in (LET, PROJ):
                g = self.whnf_core(f)
                if g is f:
                    break
                e = self.beta(g, args)
                continue
            if f.k == CONST:
                r = self._iota(f, args)
                if r is not None:
                    e = r
                    continue
            break
        if not start.hasm:
            self._core[start.uid] = e
        return e

    def _iota(self, f: Expr, args: List[Expr]) -> Optional[Expr]:
        d = self.decls.get(f.a)
        if d is None or d.kind != "rec":
            return None
        major_at = d.nparams + 1 + d.nminors + d.nindices
        if len(args) <= major_at:
            return None
        major = args[major_at]
        ctor: Optional[Tuple[str, List[Expr]]] = None
        if d.is_k:
            ty = self.whnf(self.infer(major))
            h, targs = get_app(ty)
            ind = self.decls[d.induct]
            if h.k == CONST and h.a == d.induct and not ty.hasm:
                cand = app(const(ind.ctors[0], h.b), *targs[: d.nparams])
                if self.defeq(ty, self.infer(cand)):
                    ctor = (ind.ctors[0], [])
        if ctor is None:
            m = self.whnf(major)
            if m.k == LIT:
                m = ZERO if m.a == 0 else app(SUCC, lit(m.a - 1))
            h, margs = get_app(m)
            cd = self.decls.get(h.a) if h.k == CONST else None
            if cd is None or cd.kind != "ctor":
                ind = self.decls[d.induct]  # a structure is made of its fields, unless it is a proof
                if len(ind.ctors) == 1 and not ind.is_rec and ind.nindices == 0 and not self.is_proof(major):
                    cd1 = self.decls[ind.ctors[0]]
                    ctor = (cd1.name, [proj(d.induct, i, major) for i in range(cd1.nfields)])
                else:
                    return None
            else:
                ctor = (h.a, margs[cd.nparams :])
        rule = next((r for r in d.rules if r.ctor == ctor[0]), None)
        if rule is None:
            return None
        rhs = subst_levels(rule.rhs, dict(zip(d.lparams, f.b)))
        out = self.beta(rhs, args[: d.nparams + 1 + d.nminors] + ctor[1])
        return self.beta(out, args[major_at + 1 :])

    def unfold(self, e: Expr) -> Optional[Expr]:
        f, args = get_app(e)
        if f.k != CONST:
            return None
        d = self.decls.get(f.a)
        if d is None or d.kind not in ("def", "thm") or d.value is None:
            return None
        return self.beta(subst_levels(d.value, dict(zip(d.lparams, f.b))), args)

    def whnf(self, e: Expr) -> Expr:
        cached = self._whnf.get(e.uid)
        if cached is not None:
            return cached
        start = e
        while True:
            e = self.whnf_core(e)
            nxt = self.unfold(e)
            if nxt is None:
                break
            e = nxt
        if not start.hasm:
            self._whnf[start.uid] = e
        return e

    def smart_whnf(self, e: Expr) -> Expr:
        """Unfold a definition only if doing so exposes real progress (a stuck match stays folded)."""
        while True:
            e = self.whnf_core(e)
            f, args = get_app(e)
            if f.k != CONST:
                return e
            nxt = self.unfold(e)
            if nxt is None:
                return e
            d = self.decls[f.a]
            if d.kind == "thm":
                return e
            red = self.whnf_core(nxt)
            h, _ = get_app(red)
            if self._stuck(red):
                return e
            if h.k == LAM:
                return e
            e = red

    def _stuck(self, e: Expr) -> bool:
        while True:
            h, args = get_app(e)
            if h.k == PROJ:
                return True
            if e.k == PROJ:
                return True
            return h.k == CONST and h.a in self.decls and self.decls[h.a].kind == "rec"

    # -- type inference -----------------------------------------------------
    def const_type(self, e: Expr) -> Expr:
        d = self.decls.get(e.a)
        if d is None:
            raise CicError(f"unknown constant {e.a}")
        if len(d.lparams) != len(e.b):
            raise CicError(f"wrong number of universe levels for {e.a}")
        return subst_levels(d.type, dict(zip(d.lparams, e.b)))

    def infer(self, e: Expr) -> Expr:
        """Type of a well-typed term (arguments are not re-checked; see ``check``)."""
        c = self._infer.get(e.uid)
        if c is not None:
            return c
        k = e.k
        if k == FVAR:
            return e.c
        if k == MVAR:
            v = self.meta.get(e.a)
            return self.infer(v) if v is not None else self.meta_type[e.a]
        if k == SORT:
            r = sort(lsucc(e.a))
        elif k == CONST:
            r = self.const_type(e)
        elif k == LIT:
            r = NAT
        elif k == APP:
            f, args = get_app(e)
            t = self.infer(f)
            i = 0
            while i < len(args):
                j = i
                body = t
                while j < len(args) and body.k == PI:
                    body = body.b
                    j += 1
                if j == i:
                    t = self.whnf(t)
                    if t.k != PI:
                        raise CicError(f"not a function: {show(app(f, *args[:i]))} : {show(t)}")
                    continue
                t = instantiate(body, args[i:j])
                i = j
            r = t
        elif k == LAM:
            v = fvar(e.c, e.a)
            r = pi(e.c, e.a, abstract(self.infer(instantiate(e.b, [v])), [v]), e.d)
        elif k == PI:
            v = fvar(e.c, e.a)
            r = sort(("i", self.sort_of(e.a), self.sort_of(instantiate(e.b, [v]))))
        elif k == LET:
            r = self.infer(instantiate(e.c, [e.b]))
        elif k == PROJ:
            r = self._infer_proj(e)
        else:
            raise CicError("loose bound variable")
        if not e.hasm:
            self._infer[e.uid] = r
        return r

    def _infer_proj(self, e: Expr) -> Expr:
        st = self.whnf(self.infer(e.c))
        h, args = get_app(st)
        ind = self.decls.get(h.a) if h.k == CONST else None
        if ind is None or h.a != e.a or ind.kind != "ind" or len(ind.ctors) != 1 or len(args) != ind.nparams + ind.nindices:
            raise CicError(f"{show(e)[:200]}: not a structure {e.a}, but {show(st)[:200]}")
        t = self.const_type(const(ind.ctors[0], h.b))
        for a in args[: ind.nparams]:
            t = instantiate(self.whnf(t).b, [a])
        proposition = lnorm(self.sort_of(st)) == L0
        for i in range(e.b + 1):
            t = self.whnf(t)
            if t.k != PI:
                raise CicError(f"{show(e)[:200]}: {e.a} has only {i} fields")
            # All proofs of a proposition are equal, so data in one must stay out of reach.
            if proposition and (i == e.b or t.b.loose) and lnorm(self.sort_of(t.a)) != L0:
                raise CicError(f"{show(e)[:200]}: a proof does not give away its data")
            if i < e.b:
                t = instantiate(t.b, [proj(e.a, i, e.c)])
        return t.a

    def sort_of(self, ty: Expr) -> Level:
        s = self.whnf(self.infer(ty))
        if s.k != SORT:
            raise CicError(f"expected a type, got {show(ty)} : {show(s)}")
        return s.a

    def is_proof(self, e: Expr) -> bool:
        try:
            return lnorm(self.sort_of(self.infer(e))) == L0
        except CicError:
            return False

    def check(self, e: Expr) -> Expr:
        """Full type check, used in tests and to localise elaboration bugs."""
        memo: Dict[int, Expr] = {}

        def go(x: Expr) -> Expr:
            r = memo.get(x.uid)
            if r is not None:
                return r
            if x.k == APP:
                ft = self.whnf(go(x.a))
                if ft.k != PI:
                    raise CicError(f"not a function: {show(x.a)}")
                at = go(x.b)
                if not self.defeq(ft.a, at):
                    raise CicError(f"type mismatch in {show(x)[:600]}\n  expected {show(ft.a)[:900]}\n  got      {show(at)[:900]}")
                r = instantiate(ft.b, [x.b])
            elif x.k == LAM:
                go(x.a)
                self.sort_of(x.a)
                v = fvar(x.c, x.a)
                r = pi(x.c, x.a, abstract(go(instantiate(x.b, [v])), [v]), x.d)
            elif x.k == PI:
                go(x.a)
                v = fvar(x.c, x.a)
                b = instantiate(x.b, [v])
                go(b)
                r = sort(("i", self.sort_of(x.a), self.sort_of(b)))
            elif x.k == LET:
                go(x.a)
                self.sort_of(x.a)
                if not self.defeq(x.a, go(x.b)):
                    raise CicError(f"let type mismatch in {show(x)[:400]}")
                r = go(instantiate(x.c, [x.b]))
            elif x.k == PROJ:
                go(x.c)
                r = self.infer(x)
            else:
                r = self.infer(x)
            memo[x.uid] = r
            return r

        return go(e)

    # -- conversion and unification ----------------------------------------
    def defeq(self, a: Expr, b: Expr) -> bool:
        if a is b:
            return True
        if a.hasm:
            a = self.inst(a)
        if b.hasm:
            b = self.inst(b)
        if a is b:
            return True
        meta = a.hasm or b.hasm
        key = (a.uid, b.uid) if a.uid < b.uid else (b.uid, a.uid)
        if not meta and key in self._eq:
            return True
        if self._defeq(a, b):
            if not meta:
                self._eq.add(key)
            return True
        return False

    def _assign(self, m: Expr, args: List[Expr], v: Expr) -> Optional[bool]:
        """Solve ``?m args = v`` when the arguments are distinct free variables."""
        v = self.inst(v)
        if len({x.uid for x in args}) != len(args) or any(x.k != FVAR for x in args):
            return None
        if self._occurs(m, v):
            return False
        val = bind_lam(args, v)
        ty = self.meta_type[m.a]
        if not self.defeq(self.inst(ty), self.infer(val)):
            return False
        self.meta[m.a] = val
        return True

    def _occurs(self, m: Expr, v: Expr) -> bool:
        seen = set()
        stack = [v]
        while stack:
            x = stack.pop()
            if x is m:
                return True
            if not x.hasm or x.uid in seen:
                continue
            seen.add(x.uid)
            if x.k == APP:
                stack += [x.a, x.b]
            elif x.k in (LAM, PI):
                stack += [x.a, x.b]
            elif x.k == LET:
                stack += [x.a, x.b, x.c]
            elif x.k == PROJ:
                stack.append(x.c)
        return False

    def _flex(self, a: Expr, b: Expr) -> Optional[bool]:
        for x, y in ((a, b), (b, a)):
            f, args = get_app(x)
            if f.k == MVAR and f.a not in self.meta:
                r = self._assign(f, args, y)
                if r is not None:
                    return r
                g, gargs = get_app(y)
                if args and len(gargs) >= len(args):
                    cut = len(gargs) - len(args)
                    saved = dict(self.meta)
                    if self.defeq(f, app(g, *gargs[:cut])) and all(self.defeq(p, q) for p, q in zip(args, gargs[cut:])):
                        return True
                    self.meta = saved
                return False
        return None

    def _defeq(self, a: Expr, b: Expr) -> bool:
        if a.k == SORT and b.k == SORT:
            return level_eq(a.a, b.a)
        if a.hasm or b.hasm:
            r = self._flex(a, b)
            if r is not None:
                return r
        a1, b1 = self.whnf_core(a), self.whnf_core(b)
        if a1 is not a or b1 is not b:
            return self.defeq(a1, b1)
        if a.k in (LAM, PI) and a.k == b.k:
            if not self.defeq(a.a, b.a):
                return False
            v = fvar(a.c, self.inst(a.a))
            return self.defeq(instantiate(a.b, [v]), instantiate(b.b, [v]))
        # literals against constructors
        for x, y in ((a, b), (b, a)):
            if x.k == LIT and y.k != LIT:
                h, args = get_app(y)
                if h is ZERO:
                    return x.a == 0
                if h is SUCC and len(args) == 1:
                    return x.a > 0 and self.defeq(lit(x.a - 1), args[0])
        if a.k == LIT and b.k == LIT:
            return a.a == b.a
        fa, xa = get_app(a)
        fb, xb = get_app(b)
        # same head: try the arguments before unfolding
        if len(xa) == len(xb) and xa:
            same = fa is fb or (fa.k == CONST and fb.k == CONST and fa.a == fb.a and all(level_eq(u, v) for u, v in zip(fa.b, fb.b)))
            if not same and fa.k == PROJ and fb.k == PROJ:
                same = self.defeq(fa, fb)
            if same:
                saved = dict(self.meta)
                if all(self.defeq(p, q) for p, q in zip(xa, xb)):
                    return True
                self.meta = saved
        elif not xa and not xb:
            if a.k == CONST and b.k == CONST and a.a == b.a and all(level_eq(u, v) for u, v in zip(a.b, b.b)):
                return True
            if a.k == PROJ and b.k == PROJ and a.b == b.b and self.defeq(a.c, b.c):
                return True
        # proof irrelevance
        if not a.hasm and not b.hasm and self.is_proof(a):
            return self.defeq(self.infer(a), self.infer(b))
        # unfold the taller definition first
        da = self.decls.get(fa.a) if fa.k == CONST else None
        db = self.decls.get(fb.a) if fb.k == CONST else None
        ha = da.height if da and da.kind == "def" else -1
        hb = db.height if db and db.kind == "def" else -1
        if ha >= 0 or hb >= 0:
            na = self.unfold(a) if ha >= hb else a
            nb = self.unfold(b) if hb >= ha else b
            return self.defeq(na if na is not None else a, nb if nb is not None else b)
        # eta for functions
        for x, y in ((a, b), (b, a)):
            if x.k == LAM and y.k != LAM:
                ty = self.whnf(self.infer(y))
                if ty.k == PI:
                    v = fvar(x.c, x.a)
                    return self.defeq(instantiate(x.b, [v]), app(y, v))
        # eta for structures
        for x, y in ((a, b), (b, a)):
            h, args = get_app(x)
            d = self.decls.get(h.a) if h.k == CONST else None
            if d and d.kind == "ctor" and len(args) == d.nparams + d.nfields:
                ind = self.decls[d.induct]
                if len(ind.ctors) == 1 and ind.nindices == 0 and not ind.is_rec:
                    g, _ = get_app(y)
                    if not (g.k == CONST and self.decls.get(g.a) and self.decls[g.a].kind == "ctor"):
                        return self.defeq(self.infer(x), self.infer(y)) and all(
                            self.defeq(args[d.nparams + i], proj(ind.name, i, y)) for i in range(d.nfields)
                        )
        return False


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------
def show_level(l: Level) -> str:
    l = lnorm(l)
    n = 0
    while l[0] == "s":
        l, n = l[1], n + 1
    if l == L0:
        return str(n)
    base = l[1] if l[0] == "p" else f"?{l[1]}" if l[0] == "?" else f"({'max' if l[0] == 'm' else 'imax'} {show_level(l[1])} {show_level(l[2])})"
    return base if n == 0 else f"{base}+{n}"


def show(e: Expr, names: Tuple[str, ...] = (), prec: int = 0) -> str:
    def par(s: str, p: int) -> str:
        return f"({s})" if prec > p else s

    k = e.k
    if k == BVAR:
        return names[-1 - e.a] if e.a < len(names) else f"#{e.a}"
    if k == FVAR:
        return e.b
    if k == MVAR:
        return f"?{e.a}"
    if k == SORT:
        l = lnorm(e.a)
        if l == L0:
            return "Prop"
        return "Type" if l == L1 else par(f"Sort {show_level(l)}", 9)
    if k == CONST:
        return e.a
    if k == LIT:
        return str(e.a)
    if k == APP:
        f, args = get_app(e)
        if f.k == CONST and f.a == "Eq" and len(args) == 3:
            return par(f"{show(args[1], names, 4)} = {show(args[2], names, 4)}", 3)
        return par(" ".join([show(f, names, 9)] + [show(a, names, 10) for a in args]), 9)
    if k in (LAM, PI):
        nm = e.c or "x"
        while nm in names:
            nm += "'"
        body = show(e.b, names + (nm,), 0)
        if k == LAM:
            return par(f"fun {nm} => {body}", 0)
        if e.b.loose == 0:
            return par(f"{show(e.a, names, 2)} → {show(e.b, names + ('_',), 1)}", 1)
        br = "{}" if e.d else "()"
        return par(f"∀ {br[0]}{nm} : {show(e.a, names)}{br[1]}, {body}", 0)
    if k == LET:
        return par(f"let {e.d} := {show(e.b, names)}; {show(e.c, names + (e.d,))}", 0)
    return f"{show(e.c, names, 10)}.{e.b + 1}"
