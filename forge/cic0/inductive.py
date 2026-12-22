"""Inductive types: constructors in, recursor and computation rules out.

Covers what the theory files need: parameters, indices, and direct recursive arguments.
Mutual and nested inductive types are not supported (and are refused by the Forge's closure
guard anyway). The kernel re-derives every recursor and compares it with ours, so a mistake
here is a rejection.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

from forge.cic0.core import (
    APP, CONST, L0, PI, SORT, CicError, Decl, Env, Expr, Rule, abstract, app, bind_lam, bind_pi, const, fvar, get_app,
    instantiate, lnorm, lparam, pi, proj, show, sort,
)


def _telescope(env: Env, ty: Expr, count: int | None = None) -> Tuple[List[Expr], Expr]:
    out: List[Expr] = []
    while count is None or len(out) < count:
        t = ty if ty.k == PI else env.whnf(ty)
        if t.k != PI:
            break
        v = fvar(t.c, t.a)
        out.append(v)
        ty = instantiate(t.b, [v])
    if count is not None and len(out) != count:
        raise CicError("telescope too short")
    return out, ty


def add_inductive(
    env: Env, name: str, lparams: Sequence[str], ty: Expr, nparams: int, ctors: Sequence[Tuple[str, Expr]]
) -> None:
    lps = tuple(lparams)
    us = [lparam(u) for u in lps]
    params, rest = _telescope(env, ty, nparams)
    indices, target = _telescope(env, rest)
    target = env.whnf(target)
    if target.k != SORT:
        raise CicError(f"{name}: the type of an inductive type must end in a sort")
    is_prop = lnorm(target.a) == L0
    me = const(name, us)

    # Declare the type first so constructor types can mention it.
    ind = Decl("ind", name, lps, ty, nparams=nparams, nindices=len(indices), ctors=tuple(c for c, _ in ctors))
    env.add(ind)
    parsed = []
    for cidx, (cname, cty) in enumerate(ctors):
        cps, crest = _telescope(env, cty, nparams)
        crest = instantiate(abstract(crest, cps), params)
        fields, res = _telescope(env, crest)
        h, rargs = get_app(res)
        if h is not me or rargs[:nparams] != params:
            raise CicError(f"{cname}: constructor must return {name} applied to its parameters")
        rec_fields = []
        for i, f in enumerate(fields):
            fh, fargs = get_app(f.c)
            if fh is me:
                rec_fields.append((i, fargs[nparams:]))
            elif _mentions(f.c, me):
                raise CicError(f"{cname}: only direct recursive arguments are supported, got {show(f.c)}")
        parsed.append((cname, cidx, fields, rec_fields, rargs[nparams:]))
        env.add(Decl("ctor", cname, lps, cty, nparams=nparams, induct=name, cidx=cidx, nfields=len(fields)))
        ind.is_rec = ind.is_rec or bool(rec_fields)

    # A proposition eliminates into types only when its proofs carry no information.
    large = not is_prop or not ctors
    if is_prop and len(ctors) == 1:
        _, _, fields, _, idx = parsed[0]
        large = all(lnorm(env.sort_of(f.c)) == L0 or f in idx for f in fields)
    motive_level = L0
    rec_lps = lps
    if large:
        mu = "u" if "u" not in lps else next(f"u_{i}" for i in range(1, 99) if f"u_{i}" not in lps)
        motive_level = lparam(mu)
        rec_lps = (mu,) + lps

    major = fvar("t", app(me, *params, *indices))
    motive = fvar("motive", bind_pi(indices + [major], sort(motive_level)))
    minors: List[Expr] = []
    for cname, _, fields, rec_fields, idx in parsed:
        ihs = [
            fvar(fields[i].b + "_ih", app(motive, *ix, fields[i])) for i, ix in rec_fields
        ]
        concl = app(motive, *idx, app(const(cname, us), *params, *fields))
        minors.append(fvar(cname.rsplit(".", 1)[-1], bind_pi(fields + ihs, concl)))
    # Lean makes the motive explicit when there are no cases to infer it from (`False.rec`).
    imp = [True] * nparams + [bool(minors)] + [False] * len(minors) + [True] * len(indices) + [False]
    rec_ty = bind_pi(params + [motive] + minors + indices + [major], app(motive, *indices, major), imp)
    rec_name = f"{name}.rec"
    rec_const = const(rec_name, [lparam(u) for u in rec_lps])
    rules = []
    for (cname, _, fields, rec_fields, _), minor in zip(parsed, minors):
        rec_calls = [app(rec_const, *params, motive, *minors, *ix, fields[i]) for i, ix in rec_fields]
        rhs = bind_lam(params + [motive] + minors + fields, app(minor, *fields, *rec_calls))
        rules.append(Rule(cname, len(fields), rhs))
    is_k = is_prop and len(ctors) == 1 and not parsed[0][2]
    env.add(
        Decl(
            "rec", rec_name, rec_lps, rec_ty, nparams=nparams, nindices=len(indices), induct=name,
            nminors=len(minors), rules=tuple(rules), is_k=is_k,
        )
    )


def _mentions(e: Expr, c: Expr) -> bool:
    seen = set()
    stack = [e]
    while stack:
        x = stack.pop()
        if x is c:
            return True
        if x.uid in seen:
            continue
        seen.add(x.uid)
        for y in (x.a, x.b, x.c):
            if isinstance(y, Expr):
                stack.append(y)
    return False


def add_projections(env: Env, name: str, field_names: Sequence[str]) -> None:
    """``structure`` sugar: one projection function per field, as Lean generates them."""
    ind = env.decls[name]
    us = [lparam(u) for u in ind.lparams]
    params, _ = _telescope(env, ind.type, ind.nparams)
    me = fvar("self", app(const(name, us), *params))
    ty = env.const_type(const(ind.ctors[0], us))
    for p in params:
        ty = instantiate(ty.b, [p])
    for i, fname in enumerate(field_names):
        val = proj(name, i, me)
        full = f"{name}.{fname}"
        imp = [True] * len(params) + [False]
        env.add(Decl("def", full, ind.lparams, bind_pi(params + [me], ty.a, imp), bind_lam(params + [me], val), height=1))
        ty = instantiate(ty.b, [app(const(full, us), *params, me)])
