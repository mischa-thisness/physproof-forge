"""Do the names a Lean kernel computes natively mean what the kernel assumes?

Lean kernels evaluate ``Nat.add``, ``Nat.mul`` and a dozen other functions with machine
arithmetic, and read number and string literals, **by name**. They assume that the export
comes from a benign Lean prelude. The Forge also accepts closures written by search loops,
where that assumption is not free: a file that defines ``Nat.add n m := 0`` lets the kernel
prove ``False`` with zero axioms (compare the "bad prelude" tests of the Lean Kernel Arena).

This guard removes the assumption instead of trusting a hash:

1. ``Nat`` and ``Bool`` must have exactly their canonical constructors.
2. For functions with simple defining equations (``LAWS``) it writes a small *audit closure*:
   the file's own definitions with every accelerated name renamed, so that nothing is computed
   natively, plus one theorem per equation, stated for free variables. If the kernel accepts
   it, induction on numerals shows that native arithmetic agrees with the file.
3. Accelerated functions without such equations (``Nat.div``, ``Nat.gcd``, ...) are renamed in
   the closure that is checked, so the kernel has to use the file's own definition.
4. If string literals occur, their expansion ``String.ofList [Char.ofNat c, ...]`` has to be
   well typed. That is one more theorem of the audit closure.

Renaming a constant does not change what a file proves. The other names ``nanoda_lib`` knows are
harmless: it reduces ``Quot.lift`` only if a ``quot`` record declares it, and ``eagerReduce`` only
changes the order of evaluation.

The price: an honest proof that needs fast ``Nat.div`` or ``Nat.mod`` may be rejected. Standard
library only, ``KERNEL_AUTHORITY == 0``: this module gives no verdict of its own. A kernel has to
judge both texts, and ``python -m forge.nanoda_fastpath`` does the whole check.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Sequence, Set, Tuple, Union

KERNEL_AUTHORITY = 0
SCHEMA_KERNEL_PRIMITIVES = "physproof-kernel-primitives/v1"
AUDIT_PREFIX = "_forge_audit"

# Defining equations (left side, right side) over variables n, m. Terms: "n", "m", "0",
# ("s", t) successor, ("p", t) predecessor by recursion, (function, a, b), "true", "false".
LAWS: Dict[str, Tuple[Tuple[Any, Any], ...]] = {
    "Nat.add": ((("Nat.add", "n", "0"), "n"), (("Nat.add", "n", ("s", "m")), ("s", ("Nat.add", "n", "m")))),
    "Nat.sub": ((("Nat.sub", "n", "0"), "n"), (("Nat.sub", "n", ("s", "m")), ("p", ("Nat.sub", "n", "m")))),
    "Nat.mul": ((("Nat.mul", "n", "0"), "0"), (("Nat.mul", "n", ("s", "m")), ("Nat.add", ("Nat.mul", "n", "m"), "n"))),
    "Nat.pow": ((("Nat.pow", "n", "0"), ("s", "0")), (("Nat.pow", "n", ("s", "m")), ("Nat.mul", ("Nat.pow", "n", "m"), "n"))),
    "Nat.beq": (
        (("Nat.beq", "0", "0"), "true"),
        (("Nat.beq", "0", ("s", "m")), "false"),
        (("Nat.beq", ("s", "n"), "0"), "false"),
        (("Nat.beq", ("s", "n"), ("s", "m")), ("Nat.beq", "n", "m")),
    ),
    "Nat.ble": (
        (("Nat.ble", "0", "0"), "true"),
        (("Nat.ble", "0", ("s", "m")), "true"),
        (("Nat.ble", ("s", "n"), "0"), "false"),
        (("Nat.ble", ("s", "n"), ("s", "m")), ("Nat.ble", "n", "m")),
    ),
}
# Computed natively by at least one Lean kernel, but without equations that hold by unfolding.
UNVERIFIED = (
    "Nat.div", "Nat.mod", "Nat.gcd", "Nat.land", "Nat.lor", "Nat.xor", "Nat.shiftLeft", "Nat.shiftRight", "Nat.log2",
)
# What the expansion of a string literal is made of.
STRING_NAMES = ("String", "String.ofList", "List", "List.nil", "List.cons", "Char", "Char.ofNat")

_DECL_KEYS = ("def", "thm", "axiom", "opaque", "quot", "inductive")
_NAME_KEYS = ("name", "typeName", "induct", "ctor", "param", "pre")
_NAME_LIST_KEYS = ("all", "levelParams", "ctors")
_EXPR_KEYS = ("type", "value", "body", "fn", "arg", "struct", "rhs", "expr")
_LEVEL_KEYS = ("us", "sort", "succ", "max", "imax")

Name = Tuple[Union[str, int], ...]


class KernelPrimitivesError(ValueError):
    """The export cannot be read, or refers to something it does not declare."""


@dataclass
class PrimitiveAudit:
    """What was found, and the texts a kernel has to accept. Without violations nothing is proved yet."""

    violations: List[str] = field(default_factory=list)
    law_checked: List[str] = field(default_factory=list)
    deaccelerated: List[str] = field(default_factory=list)
    nat_literals: bool = False
    string_literals: bool = False
    audit_text: str = ""  # the equations, with nothing accelerated; empty if none are needed
    audit_targets: List[str] = field(default_factory=list)
    kernel_text: str = ""  # the closure as it was read here, to be checked in place of the file

    def report(self) -> Dict[str, Any]:
        return {
            "schema": SCHEMA_KERNEL_PRIMITIVES,
            "kernel_authority": KERNEL_AUTHORITY,
            "violations": list(self.violations),
            "law_checked": list(self.law_checked),
            "deaccelerated": list(self.deaccelerated),
            "nat_literals": self.nat_literals,
            "string_literals": self.string_literals,
        }


def _name(dotted: str) -> Name:
    return tuple(dotted.split("."))


def _show(name: Name) -> str:
    return ".".join(str(part) for part in name)


def _parse(text: str) -> Iterator[Dict[str, Any]]:
    """The lines of an export as JSON. A key that occurs twice is an error, because readers
    disagree about which of the two counts."""

    def unique(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        if len(dict(pairs)) != len(pairs):
            raise KernelPrimitivesError(f"repeated key in {str(pairs)[:80]}")
        return dict(pairs)

    for line in text.split("\n"):  # splitlines() would also cut at characters that may occur in strings
        if line.strip():
            yield json.loads(line, object_pairs_hook=unique)


def _references(v: Any, key: str = "") -> Iterator[Tuple[str, Any]]:
    """Every reference to a name (``in``), level (``il``) or term (``ie``) in a record."""
    if isinstance(v, dict):
        for k, x in v.items():
            yield from _references(x, k)
    elif isinstance(v, list):
        for x in v:
            yield from _references(x, key if key in (*_NAME_LIST_KEYS, *_LEVEL_KEYS) else "")
    elif key in _NAME_KEYS or key in _NAME_LIST_KEYS:
        yield "in", v
    elif key in _LEVEL_KEYS:
        yield "il", v
    elif key in _EXPR_KEYS:
        yield "ie", v


class _Closure:
    """An export as Python objects. Equal names, levels and terms are stored once, as kernels demand."""

    def __init__(self, records: Iterable[Dict[str, Any]] = ()):
        self.records: List[Dict[str, Any]] = []
        self.names: List[Name] = [()]
        self.levels: List[Dict[str, Any]] = [{}]  # level 0 is zero
        self.exprs: List[Dict[str, Any]] = []
        self.decls: Dict[Name, Dict[str, Any]] = {}
        self.name_ids: Dict[Name, int] = {(): 0}
        self._ids: Dict[str, int] = {}
        for rec in records:
            self.read(rec)

    def read(self, rec: Dict[str, Any]) -> None:
        tables = {"in": self.names, "il": self.levels, "ie": self.exprs}
        tag = next((t for t in tables if t in rec), "")
        body = {k: v for k, v in rec.items() if k != tag}
        key = json.dumps(body, sort_keys=True) if tag else ""
        declared = [] if tag else self._declared(rec)
        numbered = not tag or rec[tag] == len(tables[tag])
        if len(body) != 1 or not numbered or key in self._ids or any(n in self.decls for n in declared):
            raise KernelPrimitivesError(f"malformed, misnumbered or repeated record {str(rec)[:80]}")
        for table, i in _references({} if "meta" in rec else body):
            if type(i) is not int or not 0 <= i < len(tables[table]):
                raise KernelPrimitivesError(f"reference to nothing in {str(rec)[:80]}")
        self.records.append(rec)
        self.decls.update(dict.fromkeys(declared, rec))
        if tag:
            self._ids[key] = rec[tag]
        if tag == "in":
            part = body["str"] if "str" in body else body["num"]
            name = self.names[part["pre"]] + (str(part["str"]) if "str" in body else int(part["i"]),)
            self.name_ids[name] = len(self.names)
            self.names.append(name)
        elif tag:
            tables[tag].append(body)

    def _declared(self, rec: Dict[str, Any]) -> List[Name]:
        if "inductive" in rec:
            return [self.names[x["name"]] for part in ("types", "ctors", "recs") for x in rec["inductive"][part]]
        return [self.names[rec[key]["name"]] for key in _DECL_KEYS if key in rec]

    # -- writing --------------------------------------------------------------
    def name(self, name: Name) -> int:
        if name not in self.name_ids:
            pre, last = self.name(name[:-1]), name[-1]
            part = {"num": {"pre": pre, "i": last}} if isinstance(last, int) else {"str": {"pre": pre, "str": last}}
            self.read({"in": len(self.names), **part})
        return self.name_ids[name]

    def _intern(self, tag: str, table: List[Dict[str, Any]], body: Dict[str, Any]) -> int:
        key = json.dumps(body, sort_keys=True)
        if key not in self._ids:
            self.read({tag: len(table), **body})
        return self._ids[key]

    def level(self, body: Dict[str, Any]) -> int:
        return self._intern("il", self.levels, body)

    def expr(self, body: Dict[str, Any]) -> int:
        return self._intern("ie", self.exprs, body)

    def const(self, dotted: str, *levels: int) -> int:
        return self.expr({"const": {"name": self.name(_name(dotted)), "us": list(levels)}})

    def app(self, fn: int, *args: int) -> int:
        for a in args:
            fn = self.expr({"app": {"fn": fn, "arg": a}})
        return fn

    def var(self, index: int) -> int:
        return self.expr({"bvar": index})

    def binder(self, kind: str, name: str, ty: int, body: int) -> int:
        return self.expr({kind: {"name": self.name((name,)), "type": ty, "body": body, "binderInfo": "default"}})

    def identity_theorem(self, dotted: str, binders: Sequence[Tuple[str, int]], hyp: int, goal: int) -> None:
        """``theorem : forall binders, hyp -> goal``, proved by the identity: both must be convertible."""
        ty, val = self.binder("forallE", "h", hyp, goal), self.binder("lam", "h", hyp, self.var(0))
        for name, dom in reversed(binders):
            ty, val = self.binder("forallE", name, dom, ty), self.binder("lam", name, dom, val)
        me = self.name(_name(dotted))
        self.read({"thm": {"all": [me], "levelParams": [], "name": me, "type": ty, "value": val}})

    def text(self) -> str:
        out = "".join(json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n" for r in self.records)
        try:
            out.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise KernelPrimitivesError("unreadable export: a string contains half a character") from exc
        return out

    # -- reading --------------------------------------------------------------
    @staticmethod
    def children(body: Dict[str, Any]) -> List[int]:
        """Immediate subterms of an expression record."""
        payload = next(iter(body.values()))
        return [payload[k] for k in _EXPR_KEYS if k in payload] if isinstance(payload, dict) else []

    def cone(self, names: Iterable[Name]) -> List[Dict[str, Any]]:
        """Records of everything the given declarations depend on, in file order."""
        wanted: Set[int] = set()
        seen: Set[int] = set()
        todo = list(names)
        while todo:
            name = todo.pop()
            rec = self.decls.get(name)
            if rec is None:
                raise KernelPrimitivesError(f"{_show(name)!r} is used but not declared")
            if id(rec) in wanted:
                continue
            wanted.add(id(rec))
            stack = [i for table, i in _references(rec) if table == "ie"]
            while stack:
                i = stack.pop()
                if i in seen:
                    continue
                seen.add(i)
                body = self.exprs[i]
                if "const" in body:
                    todo.append(self.names[body["const"]["name"]])
                stack += self.children(body)
        return [r for r in self.records if id(r) in wanted]

    def extract(self, decls: Iterable[Dict[str, Any]], rename: Dict[Name, Name]) -> "_Closure":
        """A closure with only these declarations, numbered from scratch, with some constants renamed."""
        out = _Closure(r for r in self.records if "meta" in r)
        done: Dict[int, int] = {}

        def name(i: int) -> int:
            return out.name(rename.get(self.names[i], self.names[i]))

        def level(i: int) -> int:
            return out.level({k: convert(k, v) for k, v in self.levels[i].items()}) if i else 0

        def convert(key: str, v: Any) -> Any:
            if isinstance(v, dict):
                return {k: convert(k, x) for k, x in v.items()}
            if isinstance(v, list):
                if key in _NAME_LIST_KEYS and all(isinstance(x, int) for x in v):
                    return [name(x) for x in v]
                return [level(x) if key in _LEVEL_KEYS else convert(key, x) for x in v]
            if key in _NAME_KEYS:
                return name(v)
            if key in _LEVEL_KEYS:
                return level(v)
            return expr(v) if key in _EXPR_KEYS else v

        def expr(root: int) -> int:
            stack = [root]  # children first; terms are too deep for recursion
            while stack:
                i = stack[-1]
                todo = [c for c in self.children(self.exprs[i]) if c not in done] if i not in done else []
                if todo:
                    stack += todo
                    continue
                if i not in done:
                    done[i] = out.expr({k: convert(k, v) for k, v in self.exprs[i].items()})
                stack.pop()
            return done[root]

        for rec in decls:
            out.read({k: convert(k, v) for k, v in rec.items()})
        return out


def read_records(text: str) -> List[Dict[str, Any]]:
    """The records of an export, once their numbering and all their references have been checked."""
    return _Closure(_parse(text)).records


def _enum_problem(c: _Closure, name: str, ctors: Sequence[Tuple[str, bool]]) -> str:
    """Empty if ``name : Type`` has exactly these constructors, each ``name`` or ``name -> name``."""
    rec = c.decls[_name(name)].get("inductive", {"types": []})
    if [c.names[t["name"]] for t in rec["types"]] != [_name(name)]:
        return f"{name} is not an inductive type of its own"
    if c.levels[c.exprs[rec["types"][0]["type"]].get("sort", 0)] != {"succ": 0}:  # so it has no parameters
        return f"{name} is not in Type"
    found = [_show(c.names[x["name"]]) for x in rec["ctors"]]
    if found != [f"{name}.{short}" for short, _ in ctors]:
        return f"{name} has the constructors {found}"
    me = c.const(name)
    for x, (short, recursive) in zip(rec["ctors"], ctors):
        arrow = c.exprs[x["type"]].get("forallE", {})
        if (arrow.get("type"), arrow.get("body")) != (me, me) if recursive else x["type"] != me:
            return f"{name}.{short} has the wrong type"
    return ""


def _add_law_theorems(c: _Closure, function: str, spelled: Dict[str, str]) -> List[str]:
    """Append the equations of ``function``; ``spelled`` gives the names used in this closure."""
    nat, one = c.const("Nat"), c.level({"succ": 0})
    value = c.const("Bool") if function in ("Nat.beq", "Nat.ble") else nat

    def term(t: Any, depth: int) -> int:
        """Below the binders P, n, m and ``depth`` more."""
        if t in ("n", "m"):
            return c.var(depth + (t == "n"))
        if t == "0":
            return c.const("Nat.zero")
        if t in ("true", "false"):
            return c.const(f"Bool.{t}")
        if t[0] == "s":
            return c.app(c.const("Nat.succ"), term(t[1], depth))
        if t[0] == "p":  # predecessor, by the recursor of the file's own Nat
            motive = c.binder("lam", "x", nat, nat)
            step = c.binder("lam", "k", nat, c.binder("lam", "x", nat, c.var(1)))
            return c.app(c.const("Nat.rec", one), motive, c.const("Nat.zero"), step, term(t[1], depth))
        return c.app(c.const(spelled[t[0]]), term(t[1], depth), term(t[2], depth))

    binders = [("P", c.binder("forallE", "x", value, c.expr({"sort": 0}))), ("n", nat), ("m", nat)]
    added = []
    for k, (left, right) in enumerate(LAWS[function]):
        added.append(f"{AUDIT_PREFIX}.{function}.law{k}")
        c.identity_theorem(added[-1], binders, c.app(c.var(2), term(right, 0)), c.app(c.var(3), term(left, 1)))
    return added


def _add_string_theorems(c: _Closure) -> List[str]:
    """``String.ofList []`` and ``String.ofList (Char.ofNat k :: l)`` are strings."""
    char, text = c.const("Char"), c.const("String")
    chars = c.app(c.const("List", 0), char)
    binders = [("P", c.binder("forallE", "x", text, c.expr({"sort": 0}))), ("k", c.const("Nat")), ("l", chars)]
    empty = c.app(c.const("String.ofList"), c.app(c.const("List.nil", 0), char))

    def word(depth: int) -> int:
        head = c.app(c.const("Char.ofNat"), c.var(depth + 1))
        return c.app(c.const("String.ofList"), c.app(c.const("List.cons", 0), char, head, c.var(depth)))

    added = []
    for k, make in enumerate((lambda depth: empty, word)):
        added.append(f"{AUDIT_PREFIX}.String.law{k}")
        c.identity_theorem(added[-1], binders, c.app(c.var(2), make(0)), c.app(c.var(3), make(1)))
    return added


def _fresh_names(c: _Closure) -> Dict[Name, Name]:
    """A new, unaccelerated name for every accelerated one."""
    out: Dict[Name, Name] = {}
    for name in map(_name, (*LAWS, *UNVERIFIED)):
        last = f"{name[-1]}_as_defined_here"
        while name[:-1] + (last,) in c.name_ids:
            last += "_"
        out[name] = name[:-1] + (last,)
    return out


def _prepare(text: str, audit: PrimitiveAudit) -> None:
    c = _Closure(_parse(text))
    has = lambda dotted: _name(dotted) in c.decls
    audit.nat_literals = any("natVal" in e for e in c.exprs)
    audit.string_literals = any("strVal" in e for e in c.exprs)
    lawful = [n for n in LAWS if has(n)]

    if audit.nat_literals and not has("Nat"):
        audit.violations.append("number literals are used but Nat is not declared")
    if has("Nat"):
        audit.violations += filter(None, [_enum_problem(c, "Nat", (("zero", False), ("succ", True)))])
    if has("Bool"):
        audit.violations += filter(None, [_enum_problem(c, "Bool", (("false", False), ("true", False)))])
    if audit.violations:
        return

    fresh = _fresh_names(c)
    if lawful or audit.string_literals:
        roots = lawful + (list(STRING_NAMES) if audit.string_literals else [])
        small = c.extract(c.cone(_name(n) for n in roots), fresh)
        for n in lawful:
            audit.audit_targets += _add_law_theorems(small, n, {d: _show(fresh[_name(d)]) for d in LAWS})
        if audit.string_literals:
            audit.audit_targets += _add_string_theorems(small)
        audit.audit_text = small.text()
    audit.law_checked = lawful
    audit.deaccelerated = [n for n in UNVERIFIED if has(n)]
    if audit.deaccelerated:
        slow = {_name(n): fresh[_name(n)] for n in audit.deaccelerated}
        c = c.extract([r for r in c.records if any(k in r for k in _DECL_KEYS)], slow)
    audit.kernel_text = c.text()


def prepare_primitive_audit(text: str) -> PrimitiveAudit:
    """Static checks, plus the texts whose acceptance by a kernel makes its shortcuts sound."""
    audit = PrimitiveAudit()
    try:
        _prepare(text, audit)
    except KernelPrimitivesError as exc:
        audit.violations.append(str(exc))
    except (LookupError, TypeError, ValueError, AttributeError, StopIteration, RecursionError) as exc:
        audit.violations.append(f"unreadable export: {exc!r}"[:300])
    return audit
