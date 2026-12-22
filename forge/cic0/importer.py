"""Read a ``lean4export`` closure back into the Python type checker.

This gives a second opinion on small closures where no external kernel is at hand (the test
suite, CI). Reduction here never computes ``Nat`` functions natively and only knows that a
number literal is a stack of ``Nat.succ``, so it cannot be fooled by a fake ``Nat.add``. It
takes recursors and inductive types as the file gives them, without deriving them again, so it
is no replacement for a kernel: ``KERNEL_AUTHORITY == 0``.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Set

from forge.cic0.core import (
    CONST, L0, LIT, PROJ, CicError, Decl, Env, Expr, Level, Rule, app, bvar, const, lam, let, lit, lnorm, lparam, lsucc,
    pi, proj, show, sort,
)
from guards.kernel_primitives import KernelPrimitivesError, read_records

KERNEL_AUTHORITY = 0


def _name_part(rec: Dict[str, Any]) -> str:
    """One part of a name. Parts that would make two different names look alike are refused."""
    if "num" in rec:
        return str(int(rec["num"]["i"]))
    part = rec["str"]["str"]
    if not part or part.isdigit() or "." in part:
        raise CicError(f"unusual name {part!r}")
    return part


def read_closure(text: str) -> Env:
    """All declarations of an export. Their types are not checked here, only that each one uses
    nothing but earlier ones: a proof that cites itself would type-check."""
    env = Env()
    resolved: Set[int] = set()
    names: List[str] = [""]
    levels: List[Level] = [L0]
    exprs: List[Expr] = []

    def expr(rec: Dict[str, Any]) -> Expr:
        if "bvar" in rec:
            return bvar(rec["bvar"])
        if "sort" in rec:
            return sort(levels[rec["sort"]])
        if "const" in rec:
            return const(names[rec["const"]["name"]], [levels[u] for u in rec["const"]["us"]])
        if "app" in rec:
            return app(exprs[rec["app"]["fn"]], exprs[rec["app"]["arg"]])
        for key, make in (("lam", lam), ("forallE", pi)):
            if key in rec:
                b = rec[key]
                return make(names[b["name"]], exprs[b["type"]], exprs[b["body"]], b["binderInfo"] != "default")
        if "letE" in rec:
            b = rec["letE"]
            return let(names[b["name"]], exprs[b["type"]], exprs[b["value"]], exprs[b["body"]])
        if "proj" in rec:
            return proj(names[rec["proj"]["typeName"]], rec["proj"]["idx"], exprs[rec["proj"]["struct"]])
        if "natVal" in rec and rec["natVal"].isascii() and rec["natVal"].isdigit():
            return lit(int(rec["natVal"]))
        raise CicError(f"unsupported expression {sorted(rec)}")

    def resolve(e: Expr) -> None:
        stack = [e]
        while stack:
            x = stack.pop()
            if x.uid in resolved:
                continue
            resolved.add(x.uid)
            needed = x.a if x.k in (CONST, PROJ) else "Nat" if x.k == LIT else None
            if needed is not None and needed not in env.decls:
                raise CicError(f"{needed} is used before it is declared")
            stack += [y for y in (x.a, x.b, x.c) if isinstance(y, Expr)]

    def declare(kind: str, x: Dict[str, Any], **more: Any) -> None:
        d = Decl(kind, names[x["name"]], tuple(names[u] for u in x["levelParams"]), exprs[x["type"]], **more)
        for e in (d.type, d.value):
            if e is not None:
                resolve(e)
        env.add(d)

    for rec in read_records(text):
        if "in" in rec:
            pre = names[rec["str"]["pre"] if "str" in rec else rec["num"]["pre"]]
            names.append((pre + "." if pre else "") + _name_part(rec))
        elif "il" in rec:
            if "succ" in rec:
                levels.append(lsucc(levels[rec["succ"]]))
            elif "param" in rec:
                levels.append(lparam(names[rec["param"]]))
            else:
                a, b = rec["max"] if "max" in rec else rec["imax"]
                levels.append(("m" if "max" in rec else "i", levels[a], levels[b]))
        elif "ie" in rec:
            exprs.append(expr(rec))
        elif "inductive" in rec:
            body = rec["inductive"]
            for x in body["types"]:
                declare("ind", x, nparams=x["numParams"], nindices=x["numIndices"], ctors=tuple(names[c] for c in x["ctors"]), is_rec=x["isRec"])
            for x in body["ctors"]:
                declare("ctor", x, nparams=x["numParams"], induct=names[x["induct"]], cidx=x["cidx"], nfields=x["numFields"])
            for x in body["recs"]:
                rules = tuple(Rule(names[r["ctor"]], r["nfields"], exprs[r["rhs"]]) for r in x["rules"])
                declare(
                    "rec", x, nparams=x["numParams"], nindices=x["numIndices"], induct=names[x["name"]].rpartition(".")[0],
                    nminors=x["numMinors"], rules=rules, is_k=x["k"],
                )
        else:
            for kind in ("def", "thm", "axiom", "opaque", "quot"):
                if kind in rec:
                    x = rec[kind]
                    hint = x.get("hints", "opaque")
                    height = hint["regular"] if isinstance(hint, dict) else 1 << 30 if hint == "abbrev" else 0
                    value = exprs[x["value"]] if kind in ("def", "thm") else None
                    declare(kind, x, value=value, height=height)
    return env


def level_params(*terms: Expr) -> Set[str]:
    """Universe parameters that occur in the terms."""
    found: Set[str] = set()
    seen: Set[int] = set()
    stack: List[Any] = list(terms)
    while stack:
        x = stack.pop()
        if isinstance(x, tuple):  # a level, or the levels of a constant
            if x and x[0] == "p":
                found.add(x[1])
            else:
                stack += [y for y in x if isinstance(y, tuple)]
        elif x.uid not in seen:
            seen.add(x.uid)
            stack += [y for y in (x.a, x.b, x.c) if isinstance(y, (Expr, tuple))]
    return found


def _check_declaration(env: Env, d: Decl) -> None:
    if d.kind in ("axiom", "opaque", "quot"):
        raise CicError("assumed, not proved")
    terms = [e for e in (d.type, d.value) if e is not None]
    if len(set(d.lparams)) != len(d.lparams) or not level_params(*terms) <= set(d.lparams):
        raise CicError("universe parameters are not declared properly")
    env.check(d.type)
    level = lnorm(env.sort_of(d.type))
    if d.kind == "thm" and level != L0:
        raise CicError(f"a theorem about something that is no proposition: {show(d.type)}")
    if d.value is not None and not env.defeq(env.check(d.value), d.type):
        raise CicError(f"the proof does not show {show(d.type)}")


def rejected_declarations(text: str, theorems: Sequence[str]) -> List[str]:
    """What is wrong with a closure that should prove these theorems, one line per declaration.

    Like a kernel this judges every declaration of the file, because a proof is worth no more
    than what it cites. Raises ``CicError`` if the file is malformed or not in dependency order.
    """
    try:
        env = read_closure(text)
    except (KernelPrimitivesError, AttributeError, KeyError, IndexError, TypeError, ValueError) as exc:
        raise CicError(f"malformed export: {exc!r}") from exc
    bad = [f"{t}: not a theorem of this file" for t in theorems if t not in env.decls or env.decls[t].kind != "thm"]
    for d in env.decls.values():
        try:
            _check_declaration(env, d)
        except (CicError, KeyError, IndexError, RecursionError) as exc:
            bad.append(f"{d.name}: {exc}"[:300])
    return bad
