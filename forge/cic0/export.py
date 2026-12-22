"""Write declarations as ``lean4export 3.1.0`` NDJSON, the input format of external Lean kernels.

The header names the Forge as the source: no Lean installation is involved.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

from forge.cic0.core import (
    APP, BVAR, CONST, FVAR, LAM, LET, LIT, MVAR, PI, PROJ, SORT, CicError, Decl, Env, Expr, Level, L0, lnorm,
)

HEADER = {
    "meta": {
        "exporter": {"name": "physproof-forge/cic0", "version": "1"},
        "format": {"version": "3.1.0"},
        "lean": {"githash": "", "version": "none"},
    }
}


def reachable(env: Env, roots: Iterable[str]) -> Set[str]:
    """Every declaration the roots depend on, through types and values."""
    seen: Set[str] = set()
    stack = list(roots)
    visited: Set[int] = set()

    def consts(e: Expr) -> List[str]:
        out: List[str] = []
        work = [e]
        while work:
            x = work.pop()
            if x.uid in visited:
                continue
            visited.add(x.uid)
            if x.k == CONST:
                out.append(x.a)
            elif x.k == LIT:
                out.append("Nat")
            elif x.k == PROJ:
                out.append(x.a)
            for y in (x.a, x.b, x.c):
                if isinstance(y, Expr):
                    work.append(y)
        return out

    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        d = env.decls[n]
        stack += consts(d.type)
        if d.value is not None:
            stack += consts(d.value)
        if d.kind in ("ctor", "rec"):
            stack.append(d.induct)
        if d.kind == "ind":
            stack += list(d.ctors) + [f"{n}.rec"]
        for r in d.rules:
            stack += consts(r.rhs)
    return seen


class NdjsonWriter:
    def __init__(self) -> None:
        self.lines: List[Dict[str, Any]] = [HEADER]
        self._names: Dict[Tuple[str, ...], int] = {(): 0}
        self._levels: Dict[Level, int] = {L0: 0}
        self._exprs: Dict[int, int] = {}

    def name(self, dotted: str) -> int:
        parts = tuple(dotted.split(".")) if dotted else ()
        for i in range(1, len(parts) + 1):
            if parts[:i] not in self._names:
                self._names[parts[:i]] = idx = len(self._names)
                self.lines.append({"in": idx, "str": {"pre": self._names[parts[: i - 1]], "str": parts[i - 1]}})
        return self._names[parts]

    def level(self, l: Level) -> int:
        l = lnorm(l)
        if l not in self._levels:
            k = l[0]
            if k == "s":
                rec: Dict[str, Any] = {"succ": self.level(l[1])}
            elif k == "p":
                rec = {"param": self.name(l[1])}
            elif k in ("m", "i"):
                rec = {"max" if k == "m" else "imax": [self.level(l[1]), self.level(l[2])]}
            else:
                raise CicError("unsolved universe level")
            self._levels[l] = len(self._levels)
            self.lines.append({"il": self._levels[l], **rec})
        return self._levels[l]

    def expr(self, root: Expr) -> int:
        """Emit ``root`` bottom-up without recursion (certificates are deep)."""
        done = self._exprs
        stack = [root]
        while stack:
            e = stack[-1]
            if e.uid in done:
                stack.pop()
                continue
            k = e.k
            kids = {APP: (e.a, e.b), LAM: (e.a, e.b), PI: (e.a, e.b), LET: (e.a, e.b, e.c), PROJ: (e.c,)}.get(k, ())
            todo = [c for c in kids if c.uid not in done]
            if todo:
                stack += todo
                continue
            if k == BVAR:
                rec: Dict[str, Any] = {"bvar": e.a}
            elif k == SORT:
                rec = {"sort": self.level(e.a)}
            elif k == CONST:
                rec = {"const": {"name": self.name(e.a), "us": [self.level(u) for u in e.b]}}
            elif k == APP:
                rec = {"app": {"fn": done[e.a.uid], "arg": done[e.b.uid]}}
            elif k in (LAM, PI):
                rec = {
                    "lam" if k == LAM else "forallE": {
                        "name": self.name((e.c or "x").replace(".", "_")),
                        "type": done[e.a.uid],
                        "body": done[e.b.uid],
                        "binderInfo": "implicit" if e.d else "default",
                    }
                }
            elif k == LET:
                rec = {"letE": {"name": self.name(e.d), "type": done[e.a.uid], "value": done[e.b.uid], "body": done[e.c.uid], "nondep": False}}
            elif k == PROJ:
                rec = {"proj": {"typeName": self.name(e.a), "idx": e.b, "struct": done[e.c.uid]}}
            elif k == LIT:
                rec = {"natVal": str(e.a)}
            else:
                raise CicError("free variable or unsolved metavariable in an exported term")
            done[e.uid] = len(done)
            self.lines.append({"ie": done[e.uid], **rec})
            stack.pop()
        return done[root.uid]

    def _lps(self, d: Decl) -> List[int]:
        out = []
        for u in d.lparams:
            self.level(("p", u))
            out.append(self.name(u))
        return out

    def decl(self, env: Env, name: str) -> None:
        d = env.decls[name]
        lps = self._lps(d)
        if d.kind in ("def", "thm"):
            rec: Dict[str, Any] = {
                "all": [self.name(name)],
                "levelParams": lps,
                "name": self.name(name),
                "type": self.expr(d.type),
                "value": self.expr(d.value),
            }
            if d.kind == "def":
                rec["hints"] = {"regular": d.height}
                rec["safety"] = "safe"
            self.lines.append({d.kind: rec})
            return
        if d.kind == "axiom":
            self.lines.append({"axiom": {"isUnsafe": False, "levelParams": lps, "name": self.name(name), "type": self.expr(d.type)}})
            return
        if d.kind != "ind":
            return  # constructors and recursors travel with their type
        me = self.name(name)
        r = env.decls[f"{name}.rec"]
        types = [
            {
                "all": [me], "ctors": [self.name(c) for c in d.ctors], "isRec": d.is_rec, "isReflexive": False,
                "isUnsafe": False, "levelParams": lps, "name": me, "numIndices": d.nindices, "numNested": 0,
                "numParams": d.nparams, "type": self.expr(d.type),
            }
        ]
        ctors = [
            {
                "cidx": env.decls[c].cidx, "induct": me, "isUnsafe": False, "levelParams": lps, "name": self.name(c),
                "numFields": env.decls[c].nfields, "numParams": d.nparams, "type": self.expr(env.decls[c].type),
            }
            for c in d.ctors
        ]
        recs = [
            {
                "all": [me], "isUnsafe": False, "k": r.is_k, "levelParams": self._lps(r), "name": self.name(r.name),
                "numIndices": r.nindices, "numMinors": r.nminors, "numMotives": 1, "numParams": r.nparams,
                "rules": [{"ctor": self.name(x.ctor), "nfields": x.nfields, "rhs": self.expr(x.rhs)} for x in r.rules],
                "type": self.expr(r.type),
            }
        ]
        self.lines.append({"inductive": {"types": types, "ctors": ctors, "recs": recs}})

    def text(self) -> str:
        return "\n".join(json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False) for x in self.lines) + "\n"


def export_closure(env: Env, roots: Sequence[str]) -> str:
    need = reachable(env, roots)
    w = NdjsonWriter()
    for n in env.order:
        if n in need:
            w.decl(env, n)
    return w.text()
