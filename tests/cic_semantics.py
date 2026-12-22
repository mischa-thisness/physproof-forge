"""An interpreter for exported kernel terms, used to test what a statement *means*.

A kernel checks that a proof fits its statement. It cannot say whether the statement is the one we
had in mind. This interpreter evaluates statements on sample data, straight from their definitions
in the exported file:

* numbers are ints, other data are tuples ``(constructor, field, ...)``, functions are Python
  functions of one argument;
* a proposition is a bool, ``("And" | "Or", p, q)`` or a :class:`Forall`; ``truth`` decides it on
  the samples a test supplies for each quantifier;
* proofs are erased;
* numbers and functions are computed at once, other arguments when they are first used, so that the
  branches of a case distinction that are not taken cost nothing. Python functions always get
  finished values.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Iterable, List, Tuple

from forge.cic0.core import APP, BVAR, CONST, LAM, LET, LIT, PI, PROJ, SORT, Env, Expr


@dataclass(frozen=True)
class Forall:
    name: str
    domain: Any
    body: Callable[[Any], Any]


class Later:
    """An argument that has not been computed yet: a term and the values of its variables."""

    __slots__ = ("interpreter", "term", "stack", "value")

    def __init__(self, interpreter: "Interpreter", term: Expr, stack: Tuple[Any, ...]):
        self.interpreter, self.term, self.stack = interpreter, term, stack

    def now(self) -> Any:
        if self.term is not None:
            self.value, self.term = self.interpreter.run(self.term, self.stack), None
        return self.value


def now(x: Any) -> Any:
    return x.now() if type(x) is Later else x


class Function:
    """An interpreted function of several arguments, which may be :class:`Later`."""

    def __init__(self, arity: int, f: Callable[..., Any], given: Tuple[Any, ...] = ()):
        self.arity, self.f, self.given = arity, f, given

    def __call__(self, x: Any) -> Any:
        given = self.given + (x,)
        return self.f(*given) if len(given) == self.arity else Function(self.arity, self.f, given)


class Lambda(Function):
    """``fun x => body`` and the values of the variables around it."""

    def __init__(self, interpreter: "Interpreter", term: Expr, stack: Tuple[Any, ...]):
        self.interpreter, self.body, self.stack = interpreter, term.b, stack
        domain = term.a.a if term.a.k == APP else term.a
        self.at_once = domain.k == PI or domain.k == CONST and domain.a in ("Nat", "Lifted.CSemi.car")
        self.seen: dict = {}  # trajectories revisit the same coordinate many times

    def __call__(self, x: Any) -> Any:
        x = now(x) if self.at_once else x
        if type(x) is not int:
            return self.interpreter.run(self.body, self.stack + (x,))
        if x not in self.seen:
            self.seen[x] = self.interpreter.run(self.body, self.stack + (x,))
        return self.seen[x]


def curry(arity: int, f: Callable[..., Any], given: Tuple[Any, ...] = ()) -> Any:
    return f(*given) if arity == len(given) else lambda x: curry(arity, f, given + (x,))


def _bool(v: bool) -> Tuple[str]:
    return ("Bool.true",) if v else ("Bool.false",)


BUILTIN = {
    "Nat.zero": 0,
    "Nat.succ": lambda n: n + 1,
    "Nat.add": curry(2, lambda a, b: a + b),
    "Nat.sub": curry(2, lambda a, b: max(a - b, 0)),
    "Nat.mul": curry(2, lambda a, b: a * b),
    "Nat.pow": curry(2, lambda a, b: a**b),
    "Nat.beq": curry(2, lambda a, b: _bool(a == b)),
    "Nat.ble": curry(2, lambda a, b: _bool(a <= b)),
    "True": True,
    "False": False,
    "Eq": curry(3, lambda _type, a, b: a == b),
    "And": curry(2, lambda p, q: ("And", p, q)),
    "Or": curry(2, lambda p, q: ("Or", p, q)),
}


class Interpreter:
    def __init__(self, env: Env):
        self.env, self.constants = env, dict(BUILTIN)

    def constant(self, name: str) -> Any:
        if name not in self.constants:
            self.constants[name] = self._constant(name)
        return self.constants[name]

    def _constant(self, name: str) -> Any:
        d = self.env.decls[name]
        if d.kind == "def":
            return self.run(d.value)
        if d.kind == "ind":
            return name  # a data type, only ever used to tell quantifiers apart
        if d.kind == "ctor":
            arity = d.nparams + d.nfields
            return Function(arity, lambda *args: (name, *args[d.nparams :])) if arity else (name,)
        if d.kind != "rec":
            return None  # a theorem: erased
        rules = {r.ctor: self.run(r.rhs) for r in d.rules}
        before = d.nparams + 1 + d.nminors

        def recursor(*args: Any) -> Any:
            major = now(args[-1])
            if isinstance(major, int):
                major = ("Nat.succ", major - 1) if major else ("Nat.zero",)
            out = rules[major[0]]
            for x in args[:before] + major[1:]:
                out = out(x)
            return out

        return Function(before + d.nindices + 1, recursor)

    def run(self, e: Expr, stack: Tuple[Any, ...] = ()) -> Any:
        if e.k == BVAR:
            x = stack[-1 - e.a]
            return x.now() if type(x) is Later else x
        if e.k == LIT:
            return e.a
        if e.k == CONST:
            return self.constant(e.a)
        if e.k == APP:
            f = self.run(e.a, stack)
            if isinstance(f, Function):
                return f(Later(self, e.b, stack))
            return f(self.run(e.b, stack)) if callable(f) else None  # an erased proof
        if e.k == LAM:
            return Lambda(self, e, stack)
        if e.k == LET:
            return self.run(e.c, stack + (self.run(e.b, stack),))
        if e.k == PROJ:
            return now(self.run(e.c, stack)[1 + e.b])
        if e.k == PI:
            return Forall(e.c, self.run(e.a, stack), lambda x: self.run(e.b, stack + (x,)))
        assert e.k == SORT
        return "Sort"


def is_proposition(p: Any) -> bool:
    if isinstance(p, Forall):
        return is_proposition(p.body(0))
    return isinstance(p, (bool, tuple))


def truth(p: Any, draw: Callable[[str], Iterable[Any]]) -> bool:
    """Decide a proposition; ``draw(name)`` supplies the values to try for a quantifier."""
    if isinstance(p, bool):
        return p
    if isinstance(p, Forall):
        if is_proposition(p.domain):
            return not truth(p.domain, draw) or truth(p.body(None), draw)
        return all(truth(p.body(x), draw) for x in draw(p.name))
    kind, a, b = p
    return (truth(a, draw) and truth(b, draw)) if kind == "And" else (truth(a, draw) or truth(b, draw))


def rational_numbers(**changes: Any) -> Tuple[Any, ...]:
    """The rationals as a value of ``Lifted.OrdRing`` (with its proofs erased)."""
    ops = {
        "neg": lambda a: -a, "half": Fraction(1, 2), "le": curry(2, lambda a, b: a <= b), "relu": lambda a: max(a, Fraction(0)),
        "add": curry(2, lambda a, b: a + b), "mul": curry(2, lambda a, b: a * b), "ofNat": Fraction, **changes,
    }
    semiring = ("Lifted.CSemi.mk", "car", Fraction(0), Fraction(1), ops["add"], ops["mul"], ops["ofNat"])
    return ("Lifted.OrdRing.mk", semiring, ops["neg"], ops["half"], ops["le"], ops["relu"])


def failing_laws(interpreter: Interpreter, structure: str, value: Tuple[Any, ...], draw: Callable[[str], List[Any]]) -> List[str]:
    """Which laws (propositional fields) of a structure does ``value`` violate on the samples?"""
    e, stack, bad = interpreter.env.decls[f"{structure}.mk"].type, (), []
    while e.k == PI:
        domain = interpreter.run(e.a, stack)
        if is_proposition(domain):
            bad += [] if truth(domain, draw) else [e.c]
            stack += (None,)
        else:
            stack += (value[1 + len(stack)],)
        e = e.b
    return bad
