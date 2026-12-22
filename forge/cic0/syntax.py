"""Parser for the theory files: a small Lean-like language.

Commands::

    namespace N            (names are then declared and looked up as N.x first)
    inductive T (params) : Type | c1 : A → T | c2 : T
    structure S (params) : Type where a : A ; b : B
    def f (x : A) {y : B} : C := term
    theorem t (x : A) : P := term

Terms cover application, ``fun``, ``∀``, ``→``, ``=``, ``≤``, ``<``, ``∧``, ``∨``, ``+ - * ^``, numerals,
``have h : T := p; t``, ``show T; t``, ``induction x with | c a b ih => t``, ``rw [h, ← g]; t``,
``ring``, ``ring [h, ...]``, ``rfl`` and ``⟨a, b⟩``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

from forge.cic0.core import CicError

KEYWORDS = {
    "def", "theorem", "inductive", "structure", "namespace", "end", "where", "fun", "with", "have", "show", "let",
    "induction", "rw", "ring", "rfl", "Type", "Prop", "Sort",
}
_TOKEN = re.compile(
    r"(?P<ws>\s+|--[^\n]*|/-.*?-/)|(?P<num>\d+)"
    r"|(?P<id>[A-Za-z_α-κμ-ωΑ-ΚΜ-Ω][A-Za-z0-9_'₀-₉α-κμ-ωΑ-ΚΜ-Ω]*(?:\.[A-Za-z0-9_'₀-₉][A-Za-z0-9_'₀-₉]*)*)"
    r"|(?P<sym>:=|=>|→|∀|∧|∨|≤|←|⟨|⟩|[(){}\[\],:;|=<+*^\-@.])",
    re.S,
)


@dataclass(frozen=True)
class Token:
    kind: str
    text: str
    pos: int


def tokenize(src: str) -> List[Token]:
    out, i = [], 0
    while i < len(src):
        m = _TOKEN.match(src, i)
        if not m:
            raise CicError(f"line {src.count(chr(10), 0, i) + 1}: unexpected character {src[i]!r}")
        i = m.end()
        if m.lastgroup == "ws":
            continue
        kind = m.lastgroup
        text = m.group()
        if kind == "id" and text in KEYWORDS:
            kind = "kw"
        out.append(Token(kind, text, m.start()))
    out.append(Token("eof", "", len(src)))
    return out


# A binder group: (names, type or None, implicit?)
Binder = Tuple[Tuple[str, ...], Optional[Any], bool]


class Parser:
    def __init__(self, src: str):
        self.src = src
        self.toks = tokenize(src)
        self.i = 0
        self.field_col: Optional[int] = None  # inside a structure: a line at this column is a new field

    # -- helpers ------------------------------------------------------------
    @property
    def cur(self) -> Token:
        return self.toks[self.i]

    def line(self, pos: Optional[int] = None) -> int:
        return self.src.count("\n", 0, self.cur.pos if pos is None else pos) + 1

    def column(self) -> Optional[int]:
        """Column of the current token if it is the first one on its line."""
        start = self.src.rfind("\n", 0, self.cur.pos) + 1
        return self.cur.pos - start if not self.src[start : self.cur.pos].strip() else None

    def fail(self, what: str) -> CicError:
        return CicError(f"line {self.line()}: expected {what}, found {self.cur.text!r}")

    def at(self, *texts: str) -> bool:
        return self.cur.kind in ("sym", "kw") and self.cur.text in texts

    def eat(self, text: str) -> bool:
        if self.at(text):
            self.i += 1
            return True
        return False

    def need(self, text: str) -> None:
        if not self.eat(text):
            raise self.fail(repr(text))

    def ident(self) -> str:
        if self.cur.kind != "id":
            raise self.fail("a name")
        self.i += 1
        return self.toks[self.i - 1].text

    # -- commands -----------------------------------------------------------
    def commands(self) -> List[Tuple[Any, ...]]:
        out: List[Tuple[Any, ...]] = []
        while self.cur.kind != "eof":
            line = self.line()
            start = self.cur.pos
            if self.eat("namespace"):
                out.append(("namespace", self.ident()))
            elif self.eat("end"):
                out.append(("end", self.ident() if self.cur.kind == "id" else ""))
            elif self.at("def", "theorem"):
                kind = self.cur.text
                self.i += 1
                name, lps = self.decl_name()
                binders = self.binders()
                self.need(":")
                ty = self.term()
                self.need(":=")
                val = self.term()
                out.append((kind, name, lps, binders, ty, val, line, self.src[start : self.cur.pos].rstrip()))
            elif self.eat("inductive"):
                name, lps = self.decl_name()
                binders = self.binders()
                self.need(":")
                ty = self.term()
                self.eat("where")
                ctors = []
                while self.eat("|"):
                    c = self.ident()
                    cb = self.binders()
                    self.need(":")
                    ctors.append((c, cb, self.term()))
                out.append(("inductive", name, lps, binders, ty, ctors, line, self.src[start : self.cur.pos].rstrip()))
            elif self.eat("structure"):
                name, lps = self.decl_name()
                binders = self.binders()
                self.need(":")
                ty = self.term()
                self.need("where")
                fields = []
                self.field_col = self.column()
                while self.cur.kind == "id":
                    names = [self.ident()]
                    while self.cur.kind == "id":
                        names.append(self.ident())
                    self.need(":")
                    fty = self.term()
                    fields += [(n, fty) for n in names]
                self.field_col = None
                out.append(("structure", name, lps, binders, ty, fields, line, self.src[start : self.cur.pos].rstrip()))
            else:
                raise self.fail("a command")
        return out

    def decl_name(self) -> Tuple[str, Tuple[str, ...]]:
        name = self.ident()
        lps: List[str] = []
        if self.at(".") and self.toks[self.i + 1].text == "{":
            self.i += 2
            while not self.eat("}"):
                lps.append(self.ident())
                self.eat(",")
        return name, tuple(lps)

    def binders(self) -> List[Binder]:
        out: List[Binder] = []
        while self.at("(", "{") or self.cur.kind == "id":
            if self.cur.kind == "id":
                out.append(((self.ident(),), None, False))
                continue
            implicit = self.cur.text == "{"
            self.i += 1
            names = [self.ident()]
            while self.cur.kind == "id":
                names.append(self.ident())
            ty = self.term() if self.eat(":") else None
            self.need("}" if implicit else ")")
            out.append((tuple(names), ty, implicit))
        return out

    # -- terms --------------------------------------------------------------
    def term(self) -> Any:
        pos = self.cur.pos
        if self.eat("fun"):
            bs = self.binders()
            self.need("=>")
            return ("fun", bs, self.term(), pos)
        if self.eat("∀"):
            bs = self.binders()
            self.need(",")
            return ("pi", bs, self.term(), pos)
        if self.at("have", "let"):
            kw = self.cur.text
            self.i += 1
            name = self.ident()
            ty = self.term() if self.eat(":") else None
            self.need(":=")
            val = self.term()
            self.need(";")
            return (kw, name, ty, val, self.term(), pos)
        if self.eat("show"):
            ty = self.term()
            self.need(";")
            return ("show", ty, self.term(), pos)
        if self.eat("rw"):
            rules = self.rules()
            self.need(";")
            return ("rw", rules, self.term(), pos)
        if self.eat("induction"):
            target = self.arith()
            self.need("with")
            cases = []
            while self.eat("|"):
                c = self.ident()
                names = []
                while self.cur.kind == "id":
                    names.append(self.ident())
                self.need("=>")
                cases.append((c, names, self.term()))
            return ("induction", target, cases, pos)
        return self.arrow()

    def rules(self) -> List[Tuple[bool, Any]]:
        self.need("[")
        out = []
        while not self.eat("]"):
            rev = self.eat("←")
            out.append((rev, self.term()))
            self.eat(",")
        return out

    def arrow(self) -> Any:
        pos = self.cur.pos
        left = self.disj()
        if self.eat("→"):
            return ("arrow", left, self.term_after_arrow(), pos)
        return left

    def term_after_arrow(self) -> Any:
        return self.term()

    def disj(self) -> Any:
        pos = self.cur.pos
        left = self.conj()
        return ("app", ("var", "Or", pos), [left, self.disj()], pos) if self.eat("∨") else left

    def conj(self) -> Any:
        pos = self.cur.pos
        left = self.relation()
        return ("app", ("var", "And", pos), [left, self.conj()], pos) if self.eat("∧") else left

    def relation(self) -> Any:
        pos = self.cur.pos
        left = self.arith()
        for op in ("=", "≤", "<"):
            if self.eat(op):
                return ("rel", op, left, self.arith(), pos)
        return left

    def arith(self) -> Any:
        pos = self.cur.pos
        left = self.product()
        while self.at("+", "-"):
            op = self.cur.text
            self.i += 1
            left = ("bin", op, left, self.product(), pos)
        return left

    def product(self) -> Any:
        pos = self.cur.pos
        left = self.power()
        while self.eat("*"):
            left = ("bin", "*", left, self.power(), pos)
        return left

    def power(self) -> Any:
        pos = self.cur.pos
        if self.eat("-"):
            return ("neg", self.power(), pos)
        left = self.application()
        if self.eat("^"):
            return ("bin", "^", left, self.power(), pos)
        return left

    def application(self) -> Any:
        pos = self.cur.pos
        head = self.atom()
        if head is None:
            raise self.fail("a term")
        args = []
        while True:
            a = self.atom()
            if a is None:
                return ("app", head, args, pos) if args else head
            args.append(a)

    def atom(self) -> Any:
        t = self.cur
        if self.field_col is not None and self.column() == self.field_col:
            return None
        pos = t.pos
        if t.kind == "num":
            self.i += 1
            return ("num", int(t.text), pos)
        if t.kind == "id":
            self.i += 1
            node: Any = ("hole", pos) if t.text == "_" else ("var", t.text, pos)
            return self.postfix(node, pos)
        if self.eat("@"):
            return ("at", self.ident(), pos)
        if self.eat("("):
            e = self.term()
            if self.eat(":"):
                e = ("ascribe", e, self.term(), pos)
            self.need(")")
            return self.postfix(e, pos)
        if self.eat("⟨"):
            items = [self.term()]
            while self.eat(","):
                items.append(self.term())
            self.need("⟩")
            return ("anon", items, pos)
        if self.eat("Type"):
            if self.cur.kind == "num":
                n = int(self.cur.text)
                self.i += 1
                return ("sort", None, n + 1, pos)
            if self.cur.kind == "id" and (self.field_col is None or self.column() != self.field_col):
                return ("sort", self.ident(), 1, pos)
            return ("sort", None, 1, pos)
        if self.eat("Prop"):
            return ("sort", None, 0, pos)
        if self.eat("Sort"):
            return ("sort", self.ident(), 0, pos)
        if self.eat("rfl"):
            return ("rfl", pos)
        if self.eat("ring"):
            return ("ring", self.rules() if self.at("[") else [], pos)
        return None

    def postfix(self, node: Any, pos: int) -> Any:
        while self.at(".") and self.toks[self.i + 1].kind in ("id", "num"):
            self.i += 1
            f = self.cur.text
            self.i += 1
            for part in f.split("."):
                node = ("field", node, part, pos)
        return node
