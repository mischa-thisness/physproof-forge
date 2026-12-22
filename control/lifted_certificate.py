#!/usr/bin/env python3
"""Lifted quadratic certificates: a few dozen exact integer identities instead of a tree of boxes.

A closed loop made of ReLU units and products is written as a short circuit. Every
intermediate value gets its own coordinate, so one time step becomes *linear* in the
lifted vector ``z`` and every fact we know about the circuit becomes a linear or
quadratic (in)equality in ``z``:

    r = relu(l.z)   gives   r >= 0,   r - l.z >= 0,   r * (r - l.z) = 0
    w = (a.z)(b.z)  gives   w - (a.z)(b.z) = 0

To prove ``T(z) >= 0`` for a target quadratic form ``T`` (for example "the Lyapunov
function contracts"), a certificate writes a positive multiple of ``T`` as an explicit
sum of squares and of products of facts already known to be nonnegative. Checking it
means checking that two integer polynomials are identical.

This module holds the exact side only: circuits, facts, certificates and the integer
checker. It is standard library only, uses no floating point, and has no proof
authority (``KERNEL_AUTHORITY == 0``). The checker here is a line-by-line mirror of
``Lifted.check`` in ``forge/cic0/theory/``, which the Lean kernel runs; its use is to find
mistakes early and to explain them. The numerical search for certificates lives in
``control/lifted_search.py`` and is never trusted.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

KERNEL_AUTHORITY = 0

# A sparse integer linear form: ((index, coefficient), ...) with increasing index.
Row = Tuple[Tuple[int, int], ...]


# ---------------------------------------------------------------------------
# Building circuits
# ---------------------------------------------------------------------------
class Lin:
    """Exact rational affine expression in the coordinates of a circuit under construction."""

    __slots__ = ("terms",)

    def __init__(self, terms: Mapping[str, Fraction]):
        self.terms = {k: v for k, v in terms.items() if v}

    @staticmethod
    def const(value: Union[int, Fraction]) -> "Lin":
        return Lin({"1": Fraction(value)})

    def _coerce(self, other: Union["Lin", int, Fraction]) -> "Lin":
        return other if isinstance(other, Lin) else Lin.const(other)

    def __add__(self, other: Union["Lin", int, Fraction]) -> "Lin":
        o = self._coerce(other)
        out = dict(self.terms)
        for k, v in o.terms.items():
            out[k] = out.get(k, Fraction(0)) + v
        return Lin(out)

    __radd__ = __add__

    def __neg__(self) -> "Lin":
        return Lin({k: -v for k, v in self.terms.items()})

    def __sub__(self, other: Union["Lin", int, Fraction]) -> "Lin":
        return self + (-self._coerce(other))

    def __rsub__(self, other: Union["Lin", int, Fraction]) -> "Lin":
        return self._coerce(other) - self

    def __mul__(self, k: Union[int, Fraction]) -> "Lin":
        if isinstance(k, Lin):
            raise TypeError("a product of two expressions needs Circuit.mul")
        return Lin({name: v * k for name, v in self.terms.items()})

    __rmul__ = __mul__


@dataclass(frozen=True)
class Op:
    """One register of the circuit.

    kind ``relu``: value ``max(a.z / 2^e, 0)``.
    kind ``mul`` : value ``(a.z / 2^e) * (b.z / 2^e)``.
    kind ``inp`` : an unknown disturbance ``d`` with ``lo <= 2^e * d <= hi``.
    """

    kind: str
    a: Row = ()
    b: Row = ()
    lo: int = 0
    hi: int = 0


@dataclass(frozen=True)
class LiftedSystem:
    """Integer description of a closed loop and of what is claimed about it.

    Coordinates of ``z``: the ``n`` states, then the constant 1, then one register per op.
    All rows share the scale ``2^e``. ``V(s) = sum_ij p[i][j] s_i s_j`` with integer ``p``.
    Claim: if ``V(s_0) <= c`` then for every step ``k``

        V(s_k) - eps <= (rn / 2^m)^k * (V(s_0) - eps),   V(s_k) <= c,

    and every row of ``safe`` stays nonnegative.
    """

    name: str
    n: int
    e: int
    ops: Tuple[Op, ...]
    out: Tuple[Row, ...]
    p: Tuple[Row, ...]
    c: int
    eps: int
    rn: int
    m: int
    safe: Tuple[Row, ...]
    state_names: Tuple[str, ...] = ()
    register_names: Tuple[str, ...] = ()
    safe_names: Tuple[str, ...] = ()

    @property
    def dim(self) -> int:
        return self.n + 1 + len(self.ops)

    @property
    def one(self) -> int:
        return self.n

    def register(self, k: int) -> int:
        return self.n + 1 + k


class Circuit:
    """Small builder that turns exact rational expressions into a :class:`LiftedSystem`."""

    def __init__(self, state_names: Sequence[str]):
        self.state_names = tuple(state_names)
        self.state = tuple(Lin({s: Fraction(1)}) for s in self.state_names)
        self._ops: List[Tuple[str, Lin, Lin, Fraction, Fraction, str]] = []

    def _push(self, kind: str, a: Lin, b: Lin, lo: Fraction, hi: Fraction, name: str) -> Lin:
        if name in self.state_names or name == "1" or any(name == o[5] for o in self._ops):
            raise ValueError(f"duplicate coordinate name {name!r}")
        self._ops.append((kind, a, b, lo, hi, name))
        return Lin({name: Fraction(1)})

    def relu(self, x: Lin, name: str) -> Lin:
        return self._push("relu", x, Lin({}), Fraction(0), Fraction(0), name)

    def mul(self, a: Lin, b: Lin, name: str) -> Lin:
        return self._push("mul", a, b, Fraction(0), Fraction(0), name)

    def disturbance(self, lo: Fraction, hi: Fraction, name: str) -> Lin:
        if lo > hi:
            raise ValueError(f"empty disturbance interval for {name!r}")
        return self._push("inp", Lin({}), Lin({}), Fraction(lo), Fraction(hi), name)

    def finish(
        self,
        *,
        name: str,
        out: Sequence[Lin],
        p: Sequence[Sequence[int]],
        c: int,
        eps: int,
        rn: int,
        m: int,
        safe: Sequence[Tuple[str, Lin]] = (),
    ) -> LiftedSystem:
        n = len(self.state_names)
        if len(out) != n or len(p) != n or any(len(r) != n for r in p):
            raise ValueError("out and p must match the number of states")
        order = list(self.state_names) + ["1"] + [o[5] for o in self._ops]
        index = {nm: i for i, nm in enumerate(order)}
        e = 0
        exprs = [x for o in self._ops for x in (o[1], o[2])] + list(out) + [x for _, x in safe]
        numbers = [v for x in exprs for v in x.terms.values()]
        numbers += [v for o in self._ops for v in (o[3], o[4])]
        for v in numbers:
            den = v.denominator
            if den & (den - 1):
                raise ValueError(f"coefficient {v} is not a dyadic rational")
            e = max(e, den.bit_length() - 1)

        def row(x: Lin, limit: int) -> Row:
            items = []
            for nm, v in x.terms.items():
                i = index[nm]
                if i >= limit:
                    raise ValueError(f"{nm!r} is used before it is computed")
                items.append((i, int(v * (1 << e))))
            return tuple(sorted(items))

        ops = tuple(
            Op(kind, row(a, n + 1 + k), row(b, n + 1 + k), int(lo * (1 << e)), int(hi * (1 << e)))
            for k, (kind, a, b, lo, hi, _) in enumerate(self._ops)
        )
        total = len(order)
        return LiftedSystem(
            name=name,
            n=n,
            e=e,
            ops=ops,
            out=tuple(row(x, total) for x in out),
            p=tuple(tuple((j, int(v)) for j, v in enumerate(r) if v) for r in p),
            c=int(c),
            eps=int(eps),
            rn=int(rn),
            m=int(m),
            safe=tuple(row(x, total) for _, x in safe),
            state_names=self.state_names,
            register_names=tuple(o[5] for o in self._ops),
            safe_names=tuple(nm for nm, _ in safe),
        )


# ---------------------------------------------------------------------------
# Exact semantics (rational arithmetic)
# ---------------------------------------------------------------------------
def row_value(row: Row, z: Sequence[Fraction]) -> Fraction:
    return sum((c * z[i] for i, c in row), Fraction(0))


def run_circuit(
    system: LiftedSystem, state: Sequence[Fraction], disturbance: Mapping[int, Fraction] | None = None
) -> List[Fraction]:
    """All coordinates of ``z`` for one step, in exact rational arithmetic."""
    scale = Fraction(1, 1 << system.e)
    z: List[Fraction] = [Fraction(v) for v in state] + [Fraction(1)]
    if len(state) != system.n:
        raise ValueError(f"expected {system.n} states, got {len(state)}")
    for k, op in enumerate(system.ops):
        if op.kind == "relu":
            z.append(max(scale * row_value(op.a, z), Fraction(0)))
        elif op.kind == "mul":
            z.append(scale * row_value(op.a, z) * scale * row_value(op.b, z))
        else:
            d = Fraction((disturbance or {}).get(k, scale * op.lo))
            if not op.lo <= d * (1 << system.e) <= op.hi:
                raise ValueError(f"disturbance {k} outside its interval")
            z.append(d)
    return z


def next_state(system: LiftedSystem, z: Sequence[Fraction]) -> List[Fraction]:
    scale = Fraction(1, 1 << system.e)
    return [scale * row_value(r, z) for r in system.out]


def lyapunov(system: LiftedSystem, state: Sequence[Fraction]) -> Fraction:
    return sum((state[i] * row_value(r, state) for i, r in enumerate(system.p)), Fraction(0))


# ---------------------------------------------------------------------------
# Quadratic forms: trees evaluated exactly the way the kernel does it
# ---------------------------------------------------------------------------
# ("zero",) | ("out", row, row) | ("smul", integer, form) | ("add", form, form)
Form = Tuple

ZERO: Form = ("zero",)


def out(a: Row, b: Row) -> Form:
    return ("out", a, b)


def smul(k: int, q: Form) -> Form:
    return ("smul", k, q)


def add(q: Form, r: Form) -> Form:
    return ("add", q, r)


def sym(a: Row, b: Row) -> Form:
    """2 (a.z)(b.z), written symmetrically so that equal forms have equal matrices."""
    return add(out(a, b), out(b, a))


def unit(i: int) -> Row:
    return ((i, 1),)


def scaled(k: int, a: Row) -> Row:
    return tuple((i, k * v) for i, v in a)


def row_parts(a: Row, x: int) -> Tuple[int, int]:
    """Positive and negative part of a row at z_i = x^i."""
    return sum(v * x**i for i, v in a if v > 0), sum(-v * x**i for i, v in a if v < 0)


def form_parts(q: Form, x: int, y: int) -> Tuple[int, int]:
    """Positive and negative part of a form at (x^i, y^j); this is ``Lifted.fval``."""
    rows: Dict[Tuple[Row, int], Tuple[int, int]] = {}

    def row(a: Row, at: int) -> Tuple[int, int]:
        key = (a, at)
        if key not in rows:
            rows[key] = row_parts(a, at)
        return rows[key]

    def go(f: Form) -> Tuple[int, int]:
        kind = f[0]
        if kind == "out":
            (ap, an), (bp, bn) = row(f[1], x), row(f[2], y)
            return ap * bp + an * bn, an * bp + ap * bn
        if kind == "smul":
            k, (p, n) = f[1], go(f[2])
            return (k * p, k * n) if k >= 0 else (-k * n, -k * p)
        if kind == "add":
            (p, n), (r, t) = go(f[1]), go(f[2])
            return p + r, n + t
        return 0, 0

    return go(q)


def form_matrix(q: Form, into: Optional[Dict[Tuple[int, int], int]] = None, k: int = 1) -> Dict[Tuple[int, int], int]:
    """Coefficients of z_i z_j as a sparse integer matrix."""
    m: Dict[Tuple[int, int], int] = {} if into is None else into
    if q[0] == "out":
        for i, a in q[1]:
            for j, b in q[2]:
                m[i, j] = m.get((i, j), 0) + k * a * b
    elif q[0] == "smul":
        form_matrix(q[2], m, k * q[1])
    elif q[0] == "add":
        form_matrix(q[1], m, k)
        form_matrix(q[2], m, k)
    return m


def is_zero(q: Form, b: int, w: int) -> bool:
    """``Lifted.isZero`` with bases 2^b and 2^(b w): one comparison of two packed numbers."""
    big_b, big_c = 1 << b, 1 << (b * w)
    if max(form_parts(q, 1, 1)) >= big_b or max(form_parts(q, big_b, 1)) >= big_c:
        return False
    p, n = form_parts(q, big_b, big_c)
    return p == n


# ---------------------------------------------------------------------------
# Facts and certificates (same constructors as forge/cic0/theory/checker.cic0)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Fact:
    """``ge``: 0 <= a.z   ``prod``: w.z = (a.z)(b.z)   ``qge``: 0 <= q(z)"""

    kind: str
    a: Row = ()
    b: Row = ()
    w: Row = ()
    q: Form = ZERO
    label: str = ""


Term = Tuple  # ("sq", k, row) | ("gg", k, i, j) | ("ez", k, i) | ("hh", k, i)


@dataclass(frozen=True)
class Proof:
    """``2^k T = sum of terms``, tested in bases 2^b and 2^(b w)."""

    k: int
    b: int
    w: int
    terms: Tuple[Term, ...]


@dataclass(frozen=True)
class Step:
    """``lin``: adds 0 <= g.z.  ``rng``: for fact i, w = a b, adds lo <= a <= hi and the sector fact."""

    kind: str
    proofs: Tuple[Proof, ...]
    g: Row = ()
    i: int = 0
    lo: int = 0
    hi: int = 0


@dataclass(frozen=True)
class Certificate:
    steps: Tuple[Step, ...]
    main: Proof
    safe: Tuple[Proof, ...]


def energy_form(system: LiftedSystem, rows: Sequence[Row]) -> Form:
    """sum_ij P_ij (rows_i.z)(rows_j.z), nested like ``Lifted.qform``."""
    total = ZERO
    for i in range(len(system.p) - 1, -1, -1):
        line = ZERO
        for j, v in reversed(system.p[i]):
            line = add(smul(v, out(rows[i], rows[j])), line)
        total = add(line, total)
    return total


def base_facts(system: LiftedSystem) -> List[Fact]:
    one = unit(system.one)
    region = add(smul(system.c, out(one, one)), smul(-1, energy_form(system, [unit(i) for i in range(system.n)])))
    return [Fact("qge", q=region, label="region"), Fact("ge", a=one, label="one")]


def circuit_facts(system: LiftedSystem) -> List[Fact]:
    """``Lifted.opsFacts``: what the definition of every register says. Newest first."""
    facts = base_facts(system)
    q = 1 << system.e
    for k, op in enumerate(system.ops):
        r = system.register(k)
        if op.kind == "relu":
            gap = ((r, q),) + scaled(-1, op.a)
            new = [
                Fact("ge", a=unit(r), label=f"r{k}"),
                Fact("ge", a=gap, label=f"t{k}"),
                Fact("prod", a=unit(r), b=gap, label=f"rt{k}"),
            ]
        elif op.kind == "mul":
            new = [Fact("prod", a=op.a, b=op.b, w=((r, q * q),), label=f"w{k}")]
        else:
            new = [
                Fact("ge", a=((r, q), (system.one, -op.lo)), label=f"lo{k}"),
                Fact("ge", a=((r, -q), (system.one, op.hi)), label=f"hi{k}"),
            ]
        facts = new + facts
    return facts


def above(system: LiftedSystem, a: Row, lo: int) -> Row:
    return a + ((system.one, -lo),)


def below(system: LiftedSystem, a: Row, hi: int) -> Row:
    return scaled(-1, a) + ((system.one, hi),)


def sector(w: Row, b: Row, lo: int, hi: int) -> Form:
    """(w - lo b)(hi b - w), nonnegative when w = a b and lo <= a <= hi."""
    return sym(w + scaled(-lo, b), scaled(hi, b) + scaled(-1, w))


def apply_step(system: LiftedSystem, facts: Sequence[Fact], step: Step, label: str = "") -> List[Fact]:
    if step.kind == "lin":
        return [Fact("ge", a=step.g, label=label)] + list(facts)
    f = facts[step.i]
    return [
        Fact("ge", a=above(system, f.a, step.lo), label=label + ">=lo"),
        Fact("ge", a=below(system, f.a, step.hi), label=label + "<=hi"),
        Fact("qge", q=sector(f.w, f.b, step.lo, step.hi), label=label + "sector"),
    ] + list(facts)


def step_targets(system: LiftedSystem, facts: Sequence[Fact], step: Step) -> List[Form]:
    one = unit(system.one)
    if step.kind == "lin":
        return [sym(step.g, one)]
    f = facts[step.i]
    return [sym(above(system, f.a, step.lo), one), sym(below(system, f.a, step.hi), one)]


def main_target(system: LiftedSystem) -> Form:
    """rn Q^2 V(s) + eps (2^m - rn) Q^2 - 2^m Q^2 V(s_next), with Q = 2^e."""
    q2, one = 1 << (2 * system.e), unit(system.one)
    here = energy_form(system, [unit(i) for i in range(system.n)])
    there = energy_form(system, system.out)
    slack = system.eps * ((1 << system.m) - system.rn) * q2
    return add(smul(system.rn * q2, here), add(smul(slack, out(one, one)), smul(-(1 << system.m), there)))


def term_form(system: LiftedSystem, facts: Sequence[Fact], t: Term) -> Form:
    kind, k = t[0], t[1]
    if kind != "ez" and k < 0:
        raise ValueError(f"negative multiplier in {kind} term")
    if kind == "sq":
        return smul(k, out(t[2], t[2]))
    if kind == "gg":
        f, g = facts[t[2]], facts[t[3]]
        return smul(k, sym(f.a if f.kind == "ge" else (), g.a if g.kind == "ge" else ()))
    f = facts[t[2]]
    if kind == "ez":
        a, b, w = (f.a, f.b, f.w) if f.kind == "prod" else ((), (), ())
        return smul(k, add(sym(w, unit(system.one)), smul(-1, sym(a, b))))
    if kind == "hh":
        return smul(k, f.q if f.kind == "qge" else ZERO)
    raise ValueError(f"unknown term {kind!r}")


def balanced(items: Sequence, join, empty):
    """Combine items in a balanced tree; the kernel recurses along its depth."""
    level = list(items)
    if not level:
        return empty
    while len(level) > 1:
        level = [join(level[i], level[i + 1]) if i + 1 < len(level) else level[i] for i in range(0, len(level), 2)]
    return level[0]


def proof_form(system: LiftedSystem, facts: Sequence[Fact], target: Form, proof: Proof) -> Form:
    """2^k T - (sum of terms); the proof is right exactly when this form is zero."""
    total = balanced([term_form(system, facts, t) for t in proof.terms], add, ZERO)
    return add(smul(1 << proof.k, target), smul(-1, total))


def check_proof(system: LiftedSystem, facts: Sequence[Fact], target: Form, proof: Proof) -> bool:
    try:
        return is_zero(proof_form(system, facts, target, proof), proof.b, proof.w)
    except (IndexError, ValueError):
        return False


def _bounded(row: Row, limit: int) -> bool:
    return all(0 <= i < limit for i, _ in row)


def explain_check(system: LiftedSystem, cert: Certificate) -> List[str]:
    """Mirror of ``Lifted.check``: the list of failed conditions (empty means accepted)."""
    bad = []
    if system.rn > 1 << system.m:
        bad.append("rate above 1")
    if system.eps > system.c:
        bad.append("eps above c")
    for k, op in enumerate(system.ops):
        if not (_bounded(op.a, system.register(k)) and _bounded(op.b, system.register(k))):
            bad.append(f"operation {k} reads a value that is not computed yet")
    if len(system.p) > system.n or any(not _bounded(r, system.n) for r in system.p):
        bad.append("the energy matrix is larger than the state")
    facts = circuit_facts(system)
    for k, step in enumerate(cert.steps):
        try:
            targets = step_targets(system, facts, step)
        except IndexError:
            return bad + [f"step {k} refers to a missing fact"]
        if len(targets) != len(step.proofs) or not all(
            check_proof(system, facts, t, p) for t, p in zip(targets, step.proofs)
        ):
            bad.append(f"step {k} is not proved")
        facts = apply_step(system, facts, step)
    if not check_proof(system, facts, main_target(system), cert.main):
        bad.append("the decrease inequality is not proved")
    if len(cert.safe) < len(system.safe):
        bad.append("a safety row has no proof")
    one = unit(system.one)
    for k, (row, proof) in enumerate(zip(system.safe, cert.safe)):
        if not check_proof(system, facts, sym(row, one), proof):
            bad.append(f"safety row {k} is not proved")
    return bad


def check(system: LiftedSystem, cert: Certificate) -> bool:
    return not explain_check(system, cert)
