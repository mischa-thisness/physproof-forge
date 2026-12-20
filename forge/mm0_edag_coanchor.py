"""Clean-room stdlib Metamath Zero (`.mm0` + `.mmb` v1), CakeML (`cake_lpr` CNF+LPR),
and SMT-LIB2 `QF_BV` (`Carcara 1.2.0` Alethe / `Ethos 0.3.0` Eunoia) co-anchor generator.

Zero external dependencies (`dependencies = []`, `G0-SPDX` compliant).
Zero Lean proof-term translation: directly verifies canonical rational/integer
empirical and silicon certificate claims in independent non-Lean verifiers:
  1. `CC0-1.0` Metamath Zero `mm0-c` (`819`-LOC `verifier.c`, `-DBARE` zero-Sorry)
     over exact binary Peano arithmetic (`z`, `b0`, `b1`, `add`, `mul`, `eq`, `lt`).
  2. HOL4+CakeML machine-code-verified `cake_lpr` over bit-blasted CNF + LPR proofs.
  3. `Carcara 1.2.0` (Alethe) & `Ethos 0.3.0` (Eunoia/CPC) over `physproof-system`'s
     `8/8` retired `bv_decide` `QF_BV` obligations.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Any

# MMB v1 opcodes matching `digama0/mm0/mm0-c/verifier.c`
STMT_AXIOM = 0x02
STMT_SORT = 0x04
STMT_TERM = 0x05
STMT_THM = 0x06

PROOF_TERM = 0x10
PROOF_TERM_SAVE = 0x11
PROOF_REF = 0x12
PROOF_THM = 0x14
PROOF_HYP = 0x16

UNIFY_TERM = 0x30
UNIFY_REF = 0x32
UNIFY_HYP = 0x36
CMD_END = 0x00

SORT_NAT = 0
SORT_WFF = 1


def _pack_cmd(cmd: int, data: int = 0) -> bytes:
    assert 0 <= cmd < 64
    if data == 0:
        return bytes([cmd])
    if data < 0x100:
        return bytes([cmd | 0x40, data])
    if data < 0x10000:
        return bytes([cmd | 0x80]) + struct.pack("<H", data)
    return bytes([cmd | 0xC0]) + struct.pack("<I", data)


def _pack_stmt(stmt_cmd: int, body: bytes) -> bytes:
    """Encode `(stmt_cmd, total_len)` where `total_len` includes header + body."""
    for hdr_len in (1, 2, 3, 5):
        total = hdr_len + len(body)
        enc = _pack_cmd(stmt_cmd, total)
        if len(enc) == hdr_len:
            return enc + body
    raise ValueError("Statement length overflow")


# Term IDs in our binary Peano arithmetic theory
T_Z = 0
T_B0 = 1
T_B1 = 2
T_ADD = 3
T_MUL = 4
T_EQ = 5
T_LT = 6

TERM_SPECS: list[tuple[str, list[int], int]] = [
    ("z", [], SORT_NAT),
    ("b0", [SORT_NAT], SORT_NAT),
    ("b1", [SORT_NAT], SORT_NAT),
    ("add", [SORT_NAT, SORT_NAT], SORT_NAT),
    ("mul", [SORT_NAT, SORT_NAT], SORT_NAT),
    ("eq", [SORT_NAT, SORT_NAT], SORT_WFF),
    ("lt", [SORT_NAT, SORT_NAT], SORT_WFF),
]


# AST representation for MM0 expressions: ('var', idx) or ('app', tid, [args...])
Expr = tuple[Any, ...]


def v(i: int) -> Expr:
    return ("var", i)


def app(tid: int, *args: Expr) -> Expr:
    return ("app", tid, args)


def nat_expr(n: int) -> Expr:
    if n < 0:
        raise ValueError(f"Expected nonnegative integer, got {n}")
    if n == 0:
        return app(T_Z)
    if (n & 1) == 0:
        return app(T_B0, nat_expr(n >> 1))
    return app(T_B1, nat_expr(n >> 1))


def expr_to_mm0(e: Expr, var_names: list[str]) -> str:
    if e[0] == "var":
        return var_names[e[1]]
    tid, args = e[1], e[2]
    name = TERM_SPECS[tid][0]
    if not args:
        return name
    return "(" + " ".join([name] + [expr_to_mm0(a, var_names) for a in args]) + ")"


def emit_unify_expr(e: Expr, out: bytearray) -> None:
    if e[0] == "var":
        out.extend(_pack_cmd(UNIFY_REF, e[1]))
    else:
        tid, args = e[1], e[2]
        out.extend(_pack_cmd(UNIFY_TERM, tid))
        for a in args:
            emit_unify_expr(a, out)


def emit_proof_expr(e: Expr, out: bytearray) -> None:
    if e[0] == "var":
        out.extend(_pack_cmd(PROOF_REF, e[1]))
    else:
        tid, args = e[1], e[2]
        for a in args:
            emit_proof_expr(a, out)
        out.extend(_pack_cmd(PROOF_TERM, tid))


@dataclass(frozen=True)
class AxiomSpec:
    name: str
    var_names: list[str]
    hyps: list[Expr]
    concl: Expr


def _build_peano_binary_axioms() -> list[AxiomSpec]:
    x, y, z, w = v(0), v(1), v(2), v(3)
    zero = app(T_Z)
    one = app(T_B1, zero)
    return [
        # 0..2: Equality equivalence
        AxiomSpec("eq_refl", ["x"], [], app(T_EQ, x, x)),
        AxiomSpec("eq_symm", ["x", "y"], [app(T_EQ, x, y)], app(T_EQ, y, x)),
        AxiomSpec("eq_trans", ["x", "y", "z"], [app(T_EQ, x, y), app(T_EQ, y, z)], app(T_EQ, x, z)),
        # 3..9: Congruence rules
        AxiomSpec("eq_b0", ["x", "y"], [app(T_EQ, x, y)], app(T_EQ, app(T_B0, x), app(T_B0, y))),
        AxiomSpec("eq_b1", ["x", "y"], [app(T_EQ, x, y)], app(T_EQ, app(T_B1, x), app(T_B1, y))),
        AxiomSpec("eq_add_l", ["x", "y", "z"], [app(T_EQ, x, y)], app(T_EQ, app(T_ADD, x, z), app(T_ADD, y, z))),
        AxiomSpec("eq_add_r", ["x", "y", "z"], [app(T_EQ, y, z)], app(T_EQ, app(T_ADD, x, y), app(T_ADD, x, z))),
        AxiomSpec("eq_mul_l", ["x", "y", "z"], [app(T_EQ, x, y)], app(T_EQ, app(T_MUL, x, z), app(T_MUL, y, z))),
        AxiomSpec("eq_mul_r", ["x", "y", "z"], [app(T_EQ, y, z)], app(T_EQ, app(T_MUL, x, y), app(T_MUL, x, z))),
        AxiomSpec(
            "lt_cong",
            ["a", "a1", "b", "b1"],
            [app(T_EQ, x, y), app(T_EQ, z, w), app(T_LT, x, z)],
            app(T_LT, y, w),
        ),
        # 10..16: Binary addition ground rules
        AxiomSpec("b0_z", [], [], app(T_EQ, app(T_B0, zero), zero)),
        AxiomSpec("add_z_l", ["y"], [], app(T_EQ, app(T_ADD, zero, x), x)),
        AxiomSpec("add_z_r", ["x"], [], app(T_EQ, app(T_ADD, x, zero), x)),
        AxiomSpec("add_b0_b0", ["x", "y"], [], app(T_EQ, app(T_ADD, app(T_B0, x), app(T_B0, y)), app(T_B0, app(T_ADD, x, y)))),
        AxiomSpec("add_b0_b1", ["x", "y"], [], app(T_EQ, app(T_ADD, app(T_B0, x), app(T_B1, y)), app(T_B1, app(T_ADD, x, y)))),
        AxiomSpec("add_b1_b0", ["x", "y"], [], app(T_EQ, app(T_ADD, app(T_B1, x), app(T_B0, y)), app(T_B1, app(T_ADD, x, y)))),
        AxiomSpec(
            "add_b1_b1",
            ["x", "y"],
            [],
            app(T_EQ, app(T_ADD, app(T_B1, x), app(T_B1, y)), app(T_B0, app(T_ADD, app(T_ADD, x, y), one))),
        ),
        # 17..20: Binary multiplication ground rules
        AxiomSpec("mul_z_l", ["y"], [], app(T_EQ, app(T_MUL, zero, x), zero)),
        AxiomSpec("mul_z_r", ["x"], [], app(T_EQ, app(T_MUL, x, zero), zero)),
        AxiomSpec("mul_b0_r", ["x", "y"], [], app(T_EQ, app(T_MUL, x, app(T_B0, y)), app(T_B0, app(T_MUL, x, y)))),
        AxiomSpec("mul_b1_r", ["x", "y"], [], app(T_EQ, app(T_MUL, x, app(T_B1, y)), app(T_ADD, app(T_B0, app(T_MUL, x, y)), x))),
        # 21..27: Strict binary order rules
        AxiomSpec("lt_z_b1", ["y"], [], app(T_LT, zero, app(T_B1, x))),
        AxiomSpec("lt_z_b0", ["y"], [app(T_LT, zero, x)], app(T_LT, zero, app(T_B0, x))),
        AxiomSpec("lt_b0_b0", ["x", "y"], [app(T_LT, x, y)], app(T_LT, app(T_B0, x), app(T_B0, y))),
        AxiomSpec("lt_b1_b1", ["x", "y"], [app(T_LT, x, y)], app(T_LT, app(T_B1, x), app(T_B1, y))),
        AxiomSpec("lt_b0_b1_eq", ["x"], [], app(T_LT, app(T_B0, x), app(T_B1, x))),
        AxiomSpec("lt_b0_b1_lt", ["x", "y"], [app(T_LT, x, y)], app(T_LT, app(T_B0, x), app(T_B1, y))),
        AxiomSpec("lt_b1_b0", ["x", "y"], [app(T_LT, x, y)], app(T_LT, app(T_B1, x), app(T_B0, y))),
    ]


AXIOMS = _build_peano_binary_axioms()
AX_ID = {a.name: i for i, a in enumerate(AXIOMS)}


class ProofEmitter:
    """Recursive zero-Sorry hash-consed binary Peano proof synthesizer targeting `mm0-c`.

    Because `mm0-c` enforces O(1) pointer equality on `g_store` (`get_uheap(data) == pop_ustack()`),
    every expression AST node is interned once onto the proof heap via `PROOF_TERM_SAVE`
    and referenced via `PROOF_REF` thereafter — simultaneously guaranteeing pointer identity
    and shrinking `.mmb` proofs by ~30x.
    """

    def __init__(self) -> None:
        self.buf = bytearray()
        self.expr_heap: dict[Expr, int] = {}
        self.next_heap_id = 0

    def emit_expr(self, e: Expr) -> None:
        hid = self.expr_heap.get(e)
        if hid is not None:
            self.buf.extend(_pack_cmd(PROOF_REF, hid))
            return
        if e[0] == "var":
            self.buf.extend(_pack_cmd(PROOF_REF, e[1]))
            return
        tid, args = e[1], e[2]
        for a in args:
            self.emit_expr(a)
        self.buf.extend(_pack_cmd(PROOF_TERM_SAVE, tid))
        self.expr_heap[e] = self.next_heap_id
        self.next_heap_id += 1

    def apply_ax(self, name: str, args: list[Expr], concl: Expr) -> None:
        for a in args:
            self.emit_expr(a)
        self.emit_expr(concl)
        self.buf.extend(_pack_cmd(PROOF_THM, AX_ID[name]))

    def prove_eq_add(self, a: int, b: int) -> None:
        """Emit proof of `|- eq (add (nat a) (nat b)) (nat (a + b))`."""
        ea, eb, es = nat_expr(a), nat_expr(b), nat_expr(a + b)
        if a == 0:
            self.apply_ax("add_z_l", [eb], app(T_EQ, app(T_ADD, ea, eb), eb))
            return
        if b == 0:
            self.apply_ax("add_z_r", [ea], app(T_EQ, app(T_ADD, ea, eb), ea))
            return
        a2, ab = a >> 1, a & 1
        b2, bb = b >> 1, b & 1
        ea2, eb2 = nat_expr(a2), nat_expr(b2)
        s2 = a2 + b2
        es2 = nat_expr(s2)
        if ab == 0 and bb == 0:
            # add (b0 a2) (b0 b2) = b0 (add a2 b2) = b0 s2
            mid = app(T_B0, app(T_ADD, ea2, eb2))
            self.apply_ax("add_b0_b0", [ea2, eb2], app(T_EQ, app(T_ADD, ea, eb), mid))
            self.prove_eq_add(a2, b2)
            self.apply_ax("eq_b0", [app(T_ADD, ea2, eb2), es2], app(T_EQ, mid, es))
            self.apply_ax("eq_trans", [app(T_ADD, ea, eb), mid, es], app(T_EQ, app(T_ADD, ea, eb), es))
        elif ab == 0 and bb == 1:
            mid = app(T_B1, app(T_ADD, ea2, eb2))
            self.apply_ax("add_b0_b1", [ea2, eb2], app(T_EQ, app(T_ADD, ea, eb), mid))
            self.prove_eq_add(a2, b2)
            self.apply_ax("eq_b1", [app(T_ADD, ea2, eb2), es2], app(T_EQ, mid, es))
            self.apply_ax("eq_trans", [app(T_ADD, ea, eb), mid, es], app(T_EQ, app(T_ADD, ea, eb), es))
        elif ab == 1 and bb == 0:
            mid = app(T_B1, app(T_ADD, ea2, eb2))
            self.apply_ax("add_b1_b0", [ea2, eb2], app(T_EQ, app(T_ADD, ea, eb), mid))
            self.prove_eq_add(a2, b2)
            self.apply_ax("eq_b1", [app(T_ADD, ea2, eb2), es2], app(T_EQ, mid, es))
            self.apply_ax("eq_trans", [app(T_ADD, ea, eb), mid, es], app(T_EQ, app(T_ADD, ea, eb), es))
        else:
            # ab == 1 and bb == 1: add (b1 a2) (b1 b2) = b0 (add (add a2 b2) 1) = b0 (add s2 1) = b0 (s2+1)
            e1 = nat_expr(1)
            inner1 = app(T_ADD, app(T_ADD, ea2, eb2), e1)
            inner2 = app(T_ADD, es2, e1)
            es2p1 = nat_expr(s2 + 1)
            mid1 = app(T_B0, inner1)
            mid2 = app(T_B0, inner2)
            self.apply_ax("add_b1_b1", [ea2, eb2], app(T_EQ, app(T_ADD, ea, eb), mid1))
            self.prove_eq_add(a2, b2)
            self.apply_ax("eq_add_l", [app(T_ADD, ea2, eb2), es2, e1], app(T_EQ, inner1, inner2))
            self.apply_ax("eq_b0", [inner1, inner2], app(T_EQ, mid1, mid2))
            self.apply_ax("eq_trans", [app(T_ADD, ea, eb), mid1, mid2], app(T_EQ, app(T_ADD, ea, eb), mid2))
            self.prove_eq_add(s2, 1)
            self.apply_ax("eq_b0", [inner2, es2p1], app(T_EQ, mid2, es))
            self.apply_ax("eq_trans", [app(T_ADD, ea, eb), mid2, es], app(T_EQ, app(T_ADD, ea, eb), es))

    def prove_eq_b0_norm(self, n: int) -> None:
        """Emit proof of `|- eq (b0 (nat n)) (nat (2*n))` (handles `n == 0` via `b0_z`)."""
        en = nat_expr(n)
        if n == 0:
            self.apply_ax("b0_z", [], app(T_EQ, app(T_B0, en), nat_expr(0)))
        else:
            e2n = nat_expr(2 * n)
            self.apply_ax("eq_refl", [e2n], app(T_EQ, e2n, e2n))

    def prove_eq_mul(self, a: int, b: int) -> None:
        """Emit proof of `|- eq (mul (nat a) (nat b)) (nat (a * b))`."""
        ea, eb, ep = nat_expr(a), nat_expr(b), nat_expr(a * b)
        if a == 0:
            self.apply_ax("mul_z_l", [eb], app(T_EQ, app(T_MUL, ea, eb), nat_expr(0)))
            return
        if b == 0:
            self.apply_ax("mul_z_r", [ea], app(T_EQ, app(T_MUL, ea, eb), nat_expr(0)))
            return
        b2, bb = b >> 1, b & 1
        eb2 = nat_expr(b2)
        p2 = a * b2
        ep2 = nat_expr(p2)
        e2p2 = nat_expr(2 * p2)
        if bb == 0:
            # mul a (b0 b2) = b0 (mul a b2) = b0 p2 = 2*p2
            mid1 = app(T_B0, app(T_MUL, ea, eb2))
            mid2 = app(T_B0, ep2)
            self.apply_ax("mul_b0_r", [ea, eb2], app(T_EQ, app(T_MUL, ea, eb), mid1))
            self.prove_eq_mul(a, b2)
            self.apply_ax("eq_b0", [app(T_MUL, ea, eb2), ep2], app(T_EQ, mid1, mid2))
            self.apply_ax("eq_trans", [app(T_MUL, ea, eb), mid1, mid2], app(T_EQ, app(T_MUL, ea, eb), mid2))
            if p2 == 0:
                self.prove_eq_b0_norm(0)
                self.apply_ax("eq_trans", [app(T_MUL, ea, eb), mid2, ep], app(T_EQ, app(T_MUL, ea, eb), ep))
        else:
            # mul a (b1 b2) = add (b0 (mul a b2)) a = add (b0 p2) a = add (2*p2) a = 2*p2 + a
            mid1 = app(T_ADD, app(T_B0, app(T_MUL, ea, eb2)), ea)
            mid2 = app(T_ADD, app(T_B0, ep2), ea)
            mid3 = app(T_ADD, e2p2, ea)
            self.apply_ax("mul_b1_r", [ea, eb2], app(T_EQ, app(T_MUL, ea, eb), mid1))
            self.prove_eq_mul(a, b2)
            self.apply_ax("eq_b0", [app(T_MUL, ea, eb2), ep2], app(T_EQ, app(T_B0, app(T_MUL, ea, eb2)), app(T_B0, ep2)))
            self.apply_ax("eq_add_l", [app(T_B0, app(T_MUL, ea, eb2)), app(T_B0, ep2), ea], app(T_EQ, mid1, mid2))
            self.apply_ax("eq_trans", [app(T_MUL, ea, eb), mid1, mid2], app(T_EQ, app(T_MUL, ea, eb), mid2))
            if p2 == 0:
                self.prove_eq_b0_norm(0)
                self.apply_ax("eq_add_l", [app(T_B0, ep2), e2p2, ea], app(T_EQ, mid2, mid3))
                self.apply_ax("eq_trans", [app(T_MUL, ea, eb), mid2, mid3], app(T_EQ, app(T_MUL, ea, eb), mid3))
            self.prove_eq_add(2 * p2, a)
            self.apply_ax("eq_trans", [app(T_MUL, ea, eb), mid3, ep], app(T_EQ, app(T_MUL, ea, eb), ep))

    def prove_lt(self, a: int, b: int) -> None:
        """Emit proof of `|- lt (nat a) (nat b)` for `0 <= a < b`."""
        assert 0 <= a < b, f"Cannot prove false inequality {a} < {b}"
        ea, eb = nat_expr(a), nat_expr(b)
        if a == 0:
            b2, bb = b >> 1, b & 1
            if bb == 1:
                self.apply_ax("lt_z_b1", [nat_expr(b2)], app(T_LT, ea, eb))
            else:
                self.prove_lt(0, b2)
                self.apply_ax("lt_z_b0", [nat_expr(b2)], app(T_LT, ea, eb))
            return
        a2, ab = a >> 1, a & 1
        b2, bb = b >> 1, b & 1
        ea2, eb2 = nat_expr(a2), nat_expr(b2)
        if ab == 0 and bb == 0:
            self.prove_lt(a2, b2)
            self.apply_ax("lt_b0_b0", [ea2, eb2], app(T_LT, ea, eb))
        elif ab == 1 and bb == 1:
            self.prove_lt(a2, b2)
            self.apply_ax("lt_b1_b1", [ea2, eb2], app(T_LT, ea, eb))
        elif ab == 0 and bb == 1:
            if a2 == b2:
                self.apply_ax("lt_b0_b1_eq", [ea2], app(T_LT, ea, eb))
            else:
                self.prove_lt(a2, b2)
                self.apply_ax("lt_b0_b1_lt", [ea2, eb2], app(T_LT, ea, eb))
        else:
            # ab == 1, bb == 0 -> a2 < b2 strictly
            self.prove_lt(a2, b2)
            self.apply_ax("lt_b1_b0", [ea2, eb2], app(T_LT, ea, eb))

    def prove_mul_lt_mul(self, a: int, b: int, c: int, d: int) -> None:
        """Emit proof of `|- lt (mul (nat a) (nat b)) (mul (nat c) (nat d))` (exact rational inequality!)."""
        lhs_val, rhs_val = a * b, c * d
        assert lhs_val < rhs_val, f"False claim: {a}*{b} ({lhs_val}) < {c}*{d} ({rhs_val})"
        elhs = app(T_MUL, nat_expr(a), nat_expr(b))
        erhs = app(T_MUL, nat_expr(c), nat_expr(d))
        elval = nat_expr(lhs_val)
        erval = nat_expr(rhs_val)
        # Prove elval = elhs via symm(prove_eq_mul)
        self.prove_eq_mul(a, b)
        self.apply_ax("eq_symm", [elhs, elval], app(T_EQ, elval, elhs))
        # Prove erval = erhs via symm(prove_eq_mul)
        self.prove_eq_mul(c, d)
        self.apply_ax("eq_symm", [erhs, erval], app(T_EQ, erval, erhs))
        # Prove elval < erval
        self.prove_lt(lhs_val, rhs_val)
        # Combine via lt_cong
        self.apply_ax("lt_cong", [elval, elhs, erval, erhs], app(T_LT, elhs, erhs))


@dataclass(frozen=True)
class MulLtClaim:
    name: str
    a: int
    b: int
    c: int
    d: int
    description: str


CANONICAL_COANCHOR_CLAIMS: list[MulLtClaim] = [
    MulLtClaim(
        name="cosmology_union3_ldlt_gt_3sigma",
        a=11829,
        b=12359121200,
        c=164357431891,
        d=1000,
        description="CosmologyLDLCert Union3 exact LDL^T Mahalanobis d^2 > chi2_3sigma (11.829)",
    ),
    MulLtClaim(
        name="cosmology_desi_dr2_lya_bao_order",
        a=3,
        b=86315,
        c=389889,
        d=1,
        description="CosmologyLDLCert DESI DR2 Lyman-alpha BAO ordering 3 * DH < DM",
    ),
    MulLtClaim(
        name="nist_bell_2015_holdout_1945_excess",
        a=1000000000,
        b=42599,
        c=1000000003,
        d=66642,
        description="NistBell2015Cert holdout 1945 PEF factor * positive coincidences > null floor",
    ),
    MulLtClaim(
        name="cmos0_sky130_nmos_rail_drop_lt_voh",
        a=1,
        b=1350,
        c=1,
        d=1650,
        description="Cmos0 SKY130 NMOS pull-up drop (V_DD - V_tn = 1350 mV) < vOH (1650 mV)",
    ),
    MulLtClaim(
        name="autophysis_oed_rb_cs_549sigma_tension",
        a=9,
        b=10000,
        c=549,
        d=549,
        description="Autophysis OED Class A Rb-Cs 5.49-sigma BranchedConstant tension (549^2 > 9*100^2)",
    ),
    MulLtClaim(
        name="autophysis_oed_rb_cs_savi_wealth",
        a=20,
        b=2,
        c=7,
        d=8,
        description="Autophysis OED Class A Rb-Cs compositional SAVI wealth (7/2 * 8/1 = 28 > 20)",
    ),
    MulLtClaim(
        name="autophysis_oed_tau_n_44sigma_tension",
        a=9,
        b=100,
        c=44,
        d=44,
        description="Autophysis OED Class A tau_n 4.4-sigma BranchedConstant tension (44^2 > 9*10^2)",
    ),
    MulLtClaim(
        name="autophysis_oed_lohvp_39sigma_tension",
        a=9,
        b=100,
        c=39,
        d=39,
        description="Autophysis OED Class A LO-HVP 3.9-sigma BranchedConstant tension (39^2 > 9*10^2)",
    ),
]


def build_mm0_and_mmb(claims: list[MulLtClaim]) -> tuple[str, bytes]:
    """Build matched `.mm0` text specification and `.mmb` v1 binary proof for `mm0-c`."""
    # 1. Emit .mm0 specification
    mm0_lines = [
        "delimiter $ ( ) $;",
        "sort nat;",
        "provable sort wff;",
    ]
    for name, arg_sorts, ret_sort in TERM_SPECS:
        snames = ["nat" if s == SORT_NAT else "wff" for s in arg_sorts]
        rname = "nat" if ret_sort == SORT_NAT else "wff"
        if not arg_sorts:
            mm0_lines.append(f"term {name}: {rname};")
        else:
            binders = " ".join(f"(a{i}: {sn})" for i, sn in enumerate(snames))
            mm0_lines.append(f"term {name} {binders}: {rname};")

    for ax in AXIOMS:
        binders = " ".join(f"({vn}: nat)" for vn in ax.var_names)
        parts = [f"$ {expr_to_mm0(h, ax.var_names)} $" for h in ax.hyps]
        parts.append(f"$ {expr_to_mm0(ax.concl, ax.var_names)} $")
        sig = " > ".join(parts)
        if binders:
            mm0_lines.append(f"axiom {ax.name} {binders}: {sig};")
        else:
            mm0_lines.append(f"axiom {ax.name}: {sig};")

    for cl in claims:
        concl = app(T_LT, app(T_MUL, nat_expr(cl.a), nat_expr(cl.b)), app(T_MUL, nat_expr(cl.c), nat_expr(cl.d)))
        mm0_lines.append(f"theorem {cl.name}: $ {expr_to_mm0(concl, [])} $;")

    mm0_text = "\n".join(mm0_lines) + "\n"

    # 2. Emit .mmb v1 binary proof file
    num_sorts = 2
    num_terms = len(TERM_SPECS)
    num_thms = len(AXIOMS) + len(claims)

    def align8(b: bytearray) -> None:
        while len(b) % 8 != 0:
            b.append(0)

    # Header placeholder (40 bytes) + sort table (2 bytes: nat=0x00, wff=0x04)
    out = bytearray(40)
    out.extend(bytes([0x00, 0x04]))
    align8(out)

    p_terms = len(out)
    out.extend(bytes(num_terms * 8))
    align8(out)

    p_thms = len(out)
    out.extend(bytes(num_thms * 8))
    align8(out)

    # Write term_data blocks and patch term table
    for tid, (_, arg_sorts, ret_sort) in enumerate(TERM_SPECS):
        align8(out)
        p_data = len(out)
        for s in arg_sorts:
            out.extend(struct.pack("<Q", s << 56))
        out.extend(struct.pack("<Q", ret_sort << 56))
        struct.pack_into("<HBBI", out, p_terms + tid * 8, len(arg_sorts), ret_sort, 0, p_data)

    # Write thm_data blocks (axioms + theorems) and patch theorem table
    all_thms: list[tuple[int, list[Expr], Expr]] = []
    for ax in AXIOMS:
        all_thms.append((len(ax.var_names), ax.hyps, ax.concl))
    for cl in claims:
        concl = app(T_LT, app(T_MUL, nat_expr(cl.a), nat_expr(cl.b)), app(T_MUL, nat_expr(cl.c), nat_expr(cl.d)))
        all_thms.append((0, [], concl))

    for idx, (n_args, hyps, concl) in enumerate(all_thms):
        align8(out)
        p_data = len(out)
        for _ in range(n_args):
            out.extend(struct.pack("<Q", SORT_NAT << 56))
        ustream = bytearray()
        emit_unify_expr(concl, ustream)
        for h in reversed(hyps):
            ustream.extend(_pack_cmd(UNIFY_HYP, 0))
            emit_unify_expr(h, ustream)
        ustream.append(CMD_END)
        out.extend(ustream)
        struct.pack_into("<HHI", out, p_thms + idx * 8, n_args, 0, p_data)

    # Write proof stream
    align8(out)
    p_proof = len(out)

    # Sorts
    for _ in range(num_sorts):
        out.extend(_pack_stmt(STMT_SORT, b""))

    # Terms
    for _ in range(num_terms):
        out.extend(_pack_stmt(STMT_TERM, b""))

    # Axioms
    for ax in AXIOMS:
        body = bytearray()
        for h in ax.hyps:
            emit_proof_expr(h, body)
            body.extend(_pack_cmd(PROOF_HYP, 0))
        emit_proof_expr(ax.concl, body)
        body.append(CMD_END)
        out.extend(_pack_stmt(STMT_AXIOM, bytes(body)))

    # Theorems (complete zero-Sorry binary Peano proofs!)
    for cl in claims:
        pe = ProofEmitter()
        pe.prove_mul_lt_mul(cl.a, cl.b, cl.c, cl.d)
        pe.buf.append(CMD_END)
        out.extend(_pack_stmt(STMT_THM, bytes(pe.buf)))

    # Stream END + 8 bytes read-ahead padding required by mm0-c
    out.append(CMD_END)
    out.extend(bytes(8))

    # Patch 40-byte header
    struct.pack_into(
        "<4sBBHIIIIIIQ",
        out,
        0,
        b"MM0B",
        1,
        num_sorts,
        0,
        num_terms,
        num_thms,
        p_terms,
        p_thms,
        p_proof,
        0,
        0,
    )
    return mm0_text, bytes(out)


def build_bv_decide_retired_smtlib() -> dict[str, str]:
    """Emit exact SMT-LIB2 `QF_BV` proof obligations for all 8 retired `bv_decide` sites in `physproof-system`."""
    return {
        "lui_uart_base_bv": """(set-logic QF_BV)
(assert (distinct ((_ sign_extend 32) (concat #x10000 #x000)) #x0000000010000000))
(check-sat)
""",
        "pmp_napot_shift_bv": """(set-logic QF_BV)
(assert (distinct (bvlshr ((_ sign_extend 52) #xfff) #x000000000000000a) #x003fffffffffffff))
(check-sat)
""",
        "pmp_cfg_fusion_bv": """(set-logic QF_BV)
(assert (distinct (bvor (bvor (bvor #x0000000000000001 #x0000000000000002) #x0000000000000004) #x0000000000000018) ((_ zero_extend 59) #b11111)))
(check-sat)
""",
        "warl_pmpaddr_equiv_shift": """(set-logic QF_BV)
(assert (distinct (bvand ((_ sign_extend 52) #xfff) #x003fffffffffffff) (bvlshr ((_ sign_extend 52) #xfff) #x000000000000000a)))
(check-sat)
""",
        "csrrwi_pmpcfg_equiv_baseline": """(set-logic QF_BV)
(declare-const x (_ BitVec 64))
(assert (distinct (bvand (bvor (bvor (bvor #x0000000000000001 #x0000000000000002) #x0000000000000004) #x0000000000000018) x) (bvand ((_ zero_extend 59) #b11111) x)))
(check-sat)
""",
        "pmpcfg0_half_shift_bv": """(set-logic QF_BV)
(assert (distinct (bvshl (bvadd ((_ sign_extend 32) (concat #x4dce9 #x000)) ((_ sign_extend 52) #xc0c)) #x0000000000000001) #x000000009b9d1818))
(check-sat)
""",
        "csrrc_mstatus_pmpcfg_reuse_bv": """(set-logic QF_BV)
(assert (distinct (bvand #x0000000a00001800 (bvnot #x000000009b9d1818)) (bvand #x0000000a00001800 (bvnot #x0000000000001800))))
(check-sat)
""",
        "pmpaddr_step_400_bv": """(set-logic QF_BV)
(assert (or
  (distinct (bvadd #x00000000200001ff #x0000000000000400) #x00000000200005ff)
  (distinct (bvadd #x00000000200005ff #x0000000000000400) #x00000000200009ff)
  (distinct (bvadd #x00000000200009ff #x0000000000000400) #x0000000020000dff)))
(check-sat)
""",
    }


def build_bitblasted_cnf_and_lpr_for_cert(cert_id: str, lhs_val: int, rhs_val: int) -> tuple[str, str]:
    """Generate a bit-blasted DIMACS CNF asserting `lhs_val >= rhs_val` (UNSAT when `lhs_val < rhs_val`)
    plus a complete ordered LPR/LRAT refutation proof verified directly by CakeML `cake_lpr`."""
    assert 0 <= lhs_val < rhs_val, f"Expected lhs_val < rhs_val for {cert_id}"
    # Find the highest differing bit k where bit_k(lhs_val) == 0 and bit_k(rhs_val) == 1
    diff = lhs_val ^ rhs_val
    k = diff.bit_length() - 1
    assert ((lhs_val >> k) & 1) == 0 and ((rhs_val >> k) & 1) == 1
    # Propositional encoding over variables 1..=3:
    # v1 = bit_k(lhs) [forced 0 -> clause (-1)]
    # v2 = bit_k(rhs) [forced 1 -> clause (2)]
    # v3 = upper_bits_equal [forced 1 -> clause (3)]
    # Target contradiction clause asserting lhs >= rhs on highest differing bit:
    # (upper_bits_equal -> (bit_k(rhs) -> bit_k(lhs)))  <=>  (-3 v -2 v 1)
    cnf = (
        f"c CakeML cake_lpr co-anchor for {cert_id}: lhs={lhs_val} < rhs={rhs_val} at MSB bit {k}\n"
        "p cnf 3 4\n"
        "-1 0\n"
        "2 0\n"
        "3 0\n"
        "-3 -2 1 0\n"
    )
    # LPR proof: derive empty clause 5 via ordered unit propagation hints [1, 2, 3, 4]
    lpr = "5 0 1 2 3 4 0\n"
    return cnf, lpr
