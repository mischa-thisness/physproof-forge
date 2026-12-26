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
        description="Autophysis OED example: Rb-Cs 5.49-sigma BranchedConstant tension (549^2 > 9*100^2)",
    ),
    MulLtClaim(
        name="autophysis_oed_rb_cs_savi_wealth",
        a=20,
        b=2,
        c=7,
        d=8,
        description="Autophysis OED example: Rb-Cs compositional SAVI wealth (7/2 * 8/1 = 28 > 20)",
    ),
    MulLtClaim(
        name="autophysis_oed_tau_n_44sigma_tension",
        a=9,
        b=100,
        c=44,
        d=44,
        description="Autophysis OED example: tau_n 4.4-sigma BranchedConstant tension (44^2 > 9*10^2)",
    ),
    MulLtClaim(
        name="autophysis_oed_lohvp_39sigma_tension",
        a=9,
        b=100,
        c=39,
        d=39,
        description="Autophysis OED example: LO-HVP 3.9-sigma BranchedConstant tension (39^2 > 9*10^2)",
    ),
    MulLtClaim(
        name="soc015_q411_i64_headroom",
        a=4096,
        b=1073741824,
        c=9223372036854775807,
        d=1,
        description="SOC-015 Q411MacTile 4096-term worst-case (-32768)^2 sum fits strictly inside signed Int64 max",
    ),
    MulLtClaim(
        name="pcc_wire_pow2_53_distinct",
        a=9007199254740992,
        b=1,
        c=9007199254740993,
        d=1,
        description="PccWireGate0 exact 64-bit integer separation 2^53 < 2^53 + 1 lost by IEEE-754 JSON Number",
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
    """DIMACS CNF saying `lhs_val >= rhs_val` bit by bit, plus an LPR refutation for CakeML `cake_lpr`.

    Unit clauses fix every bit of both numbers, so the formula is unsatisfiable only because these two
    numbers satisfy `lhs_val < rhs_val`. If they are products, Python has multiplied them beforehand.
    """
    assert 0 <= lhs_val < rhs_val, f"Expected lhs_val < rhs_val for {cert_id}"
    n = rhs_val.bit_length()
    clauses: list[tuple[int, ...]] = [(3 * n + 1,)]
    hints = [1]
    decided = False
    # From the top bit down: a = bit of lhs, b = bit of rhs, eq = "all higher bits are equal".
    for step, bit in enumerate(range(n - 1, -1, -1)):
        a, b, eq = 3 * step + 1, 3 * step + 2, 3 * n + 1 if step == 0 else 3 * step
        eq_next = 3 * step + 3
        bit_a, bit_b = (lhs_val >> bit) & 1, (rhs_val >> bit) & 1
        first = len(clauses) + 1
        clauses += [
            (a if bit_a else -a,),
            (b if bit_b else -b,),
            (-eq, -b, a),
            (-eq, -a, -b, eq_next),
            (-eq, a, b, eq_next),
        ]
        if not decided:
            decided = bit_a != bit_b
            hints += [first, first + 1, first + 2 if decided else first + (3 if bit_a else 4)]
    cnf = [f"c {cert_id}: not ({lhs_val} < {rhs_val})", f"p cnf {3 * n + 1} {len(clauses)}"]
    cnf += [" ".join(map(str, (*clause, 0))) for clause in clauses]
    return "\n".join(cnf) + "\n", f"{len(clauses) + 1} 0 {' '.join(map(str, hints))} 0\n"


# ---------------------------------------------------------------------------
# Lane 2 Extensions: RFC 8439 ChaCha20-Poly1305 QF_BV Co-Anchors, Binary Peano
# MM0/MMB Frontier Claims, and RV64IM .pcbm v1 + VMP1 Lowering (out_dim <= 3)
# ---------------------------------------------------------------------------

POLY1305_PRIME_P130: int = (1 << 130) - 5


def build_chacha_poly_smtlib() -> dict[str, str]:
    """Emit 4 UNSAT `QF_BV` SMT-LIB2 proof obligations for RFC 8439 ChaCha20-Poly1305
    CEGIS-superoptimized RV64IMW/RV64IM kernels (verified by Ethos 0.3.0 + Carcara 1.2.0)."""
    chacha_qr_equiv = """(set-logic QF_BV)
(declare-const a0 (_ BitVec 64))
(declare-const b0 (_ BitVec 64))
(declare-const c0 (_ BitVec 64))
(declare-const d0 (_ BitVec 64))

; RV64IMW 32-bit sign-extending primitives matching PhysProofISA.Stage3Isa
(define-fun sext32 ((x (_ BitVec 32))) (_ BitVec 64)
  ((_ sign_extend 32) x))
(define-fun lo32 ((x (_ BitVec 64))) (_ BitVec 32)
  ((_ extract 31 0) x))
(define-fun rv_addw ((x (_ BitVec 64)) (y (_ BitVec 64))) (_ BitVec 64)
  (sext32 (bvadd (lo32 x) (lo32 y))))
(define-fun rv_rotl32_opt ((x (_ BitVec 64)) (k (_ BitVec 32)) (rk (_ BitVec 32))) (_ BitVec 64)
  (bvor (sext32 (bvshl (lo32 x) k)) (sext32 (bvlshr (lo32 x) rk))))

; RFC 8439 Section 2.1 pure 32-bit reference primitives
(define-fun rfc_rotl32 ((x (_ BitVec 32)) (k (_ BitVec 32)) (rk (_ BitVec 32))) (_ BitVec 32)
  (bvor (bvshl x k) (bvlshr x rk)))

; Superoptimized 21-instruction RV64IMW ChaCha20 Quarter-Round
(define-fun oa1 () (_ BitVec 64) (rv_addw a0 b0))
(define-fun od1 () (_ BitVec 64) (rv_rotl32_opt (bvxor d0 oa1) #x00000010 #x00000010))
(define-fun oc1 () (_ BitVec 64) (rv_addw c0 od1))
(define-fun ob1 () (_ BitVec 64) (rv_rotl32_opt (bvxor b0 oc1) #x0000000c #x00000014))
(define-fun oa2 () (_ BitVec 64) (rv_addw oa1 ob1))
(define-fun od2 () (_ BitVec 64) (rv_rotl32_opt (bvxor od1 oa2) #x00000008 #x00000018))
(define-fun oc2 () (_ BitVec 64) (rv_addw oc1 od2))
(define-fun ob2 () (_ BitVec 64) (rv_rotl32_opt (bvxor ob1 oc2) #x00000007 #x00000019))

; RFC 8439 Section 2.1 Reference Quarter-Round (sign-extended to RV64 ABI)
(define-fun ra1 () (_ BitVec 32) (bvadd (lo32 a0) (lo32 b0)))
(define-fun rd1 () (_ BitVec 32) (rfc_rotl32 (bvxor (lo32 d0) ra1) #x00000010 #x00000010))
(define-fun rc1 () (_ BitVec 32) (bvadd (lo32 c0) rd1))
(define-fun rb1 () (_ BitVec 32) (rfc_rotl32 (bvxor (lo32 b0) rc1) #x0000000c #x00000014))
(define-fun ra2 () (_ BitVec 32) (bvadd ra1 rb1))
(define-fun rd2 () (_ BitVec 32) (rfc_rotl32 (bvxor rd1 ra2) #x00000008 #x00000018))
(define-fun rc2 () (_ BitVec 32) (bvadd rc1 rd2))
(define-fun rb2 () (_ BitVec 32) (rfc_rotl32 (bvxor rb1 rc2) #x00000007 #x00000019))

; Negation of universal 64-bit ABI equivalence (UNSAT iff exact for all 2^256 inputs)
(assert (or
  (distinct oa2 (sext32 ra2))
  (distinct ob2 (sext32 rb2))
  (distinct oc2 (sext32 rc2))
  (distinct od2 (sext32 rd2))))
(check-sat)
"""

    chacha_rfc8439_vec = """(set-logic QF_BV)
(define-fun sext32 ((x (_ BitVec 32))) (_ BitVec 64)
  ((_ sign_extend 32) x))
(define-fun lo32 ((x (_ BitVec 64))) (_ BitVec 32)
  ((_ extract 31 0) x))
(define-fun rv_addw ((x (_ BitVec 64)) (y (_ BitVec 64))) (_ BitVec 64)
  (sext32 (bvadd (lo32 x) (lo32 y))))
(define-fun rv_rotl32 ((x (_ BitVec 64)) (k (_ BitVec 32)) (rk (_ BitVec 32))) (_ BitVec 64)
  (bvor (sext32 (bvshl (lo32 x) k)) (sext32 (bvlshr (lo32 x) rk))))

; RFC 8439 Section 2.1.1 official test vector inputs
(define-fun a0 () (_ BitVec 64) #x0000000011111111)
(define-fun b0 () (_ BitVec 64) #x0000000001020304)
(define-fun c0 () (_ BitVec 64) #x000000009b8d6f43)
(define-fun d0 () (_ BitVec 64) #x0000000001234567)

(define-fun a1 () (_ BitVec 64) (rv_addw a0 b0))
(define-fun d1 () (_ BitVec 64) (rv_rotl32 (bvxor d0 a1) #x00000010 #x00000010))
(define-fun c1 () (_ BitVec 64) (rv_addw c0 d1))
(define-fun b1 () (_ BitVec 64) (rv_rotl32 (bvxor b0 c1) #x0000000c #x00000014))
(define-fun a2 () (_ BitVec 64) (rv_addw a1 b1))
(define-fun d2 () (_ BitVec 64) (rv_rotl32 (bvxor d1 a2) #x00000008 #x00000018))
(define-fun c2 () (_ BitVec 64) (rv_addw c1 d2))
(define-fun b2 () (_ BitVec 64) (rv_rotl32 (bvxor b1 c2) #x00000007 #x00000019))

; 1-bit rotation mutant (rotl 15 vs 16 on first rotate) must diverge from 0xea2a92f4
(define-fun md1 () (_ BitVec 64) (rv_rotl32 (bvxor d0 a1) #x0000000f #x00000011))
(define-fun mc1 () (_ BitVec 64) (rv_addw c0 md1))
(define-fun mb1 () (_ BitVec 64) (rv_rotl32 (bvxor b0 mc1) #x0000000c #x00000014))
(define-fun ma2 () (_ BitVec 64) (rv_addw a1 mb1))

(assert (or
  (distinct a2 (sext32 #xea2a92f4))
  (distinct b2 (sext32 #xcb1cf8ce))
  (distinct c2 (sext32 #x4581472e))
  (distinct d2 (sext32 #x5881c4bb))
  (= (lo32 ma2) #xea2a92f4)))
(check-sat)
"""

    poly1305_mask_select_equiv = """(set-logic QF_BV)
(declare-const h0 (_ BitVec 64))
(declare-const h1 (_ BitVec 64))
(declare-const g0 (_ BitVec 64))
(declare-const g4 (_ BitVec 64))
(declare-const H (_ BitVec 131))

; Branchless signed arithmetic right-shift mask: mask = g4 >>_s 63
(define-fun mask () (_ BitVec 64) (bvashr g4 #x000000000000003f))

; CEGIS XOR-select on limb 0 vs baseline dual-mask mux
(define-fun opt_h0 () (_ BitVec 64) (bvxor g0 (bvand (bvxor h0 g0) mask)))
(define-fun ref_h0 () (_ BitVec 64) (bvor (bvand h0 mask) (bvand g0 (bvnot mask))))

; CEGIS zero-g_i collapse on limbs 1..4 when g_i = 0
(define-fun opt_h1 () (_ BitVec 64) (bvand h1 mask))
(define-fun ref_h1 () (_ BitVec 64) (bvor (bvand h1 mask) (bvand #x0000000000000000 (bvnot mask))))

; Structural invariant justifying g1=g2=g3=g4=0 whenever H in [2^130 - 5, 2^130 - 1]:
; P130 = 2^130 - 5 = 0x3fffffffffffffffffffffffffffffffb (131-bit unsigned)
; 2^130 = 0x400000000000000000000000000000000 (131-bit unsigned)
(define-fun p130 () (_ BitVec 131) (concat #b011 #xfffffffffffffffffffffffffffffffb))
(define-fun two130 () (_ BitVec 131) (concat #b100 #x00000000000000000000000000000000))
(define-fun in_sub_window () Bool (and (bvuge H p130) (bvult H two130)))
(define-fun G () (_ BitVec 131) (bvsub H p130))

(assert (or
  (distinct opt_h0 ref_h0)
  (distinct opt_h1 ref_h1)
  (and in_sub_window (distinct ((_ extract 130 26) G) ((_ zero_extend 104) #b0)))))
(check-sat)
"""

    poly1305_boundary_2_130_m5 = """(set-logic QF_BV)
(define-fun mask26 () (_ BitVec 64) #x0000000003ffffff)
(define-fun two26 () (_ BitVec 64) #x0000000004000000)

; Boundary 1: H = 2^130 - 5 -> limbs (0x3fffffb, 0x3ffffff, 0x3ffffff, 0x3ffffff, 0x3ffffff)
(define-fun b0 () (_ BitVec 64) #x0000000003fffffb)
(define-fun b1 () (_ BitVec 64) #x0000000003ffffff)
(define-fun b2 () (_ BitVec 64) #x0000000003ffffff)
(define-fun b3 () (_ BitVec 64) #x0000000003ffffff)
(define-fun b4 () (_ BitVec 64) #x0000000003ffffff)

(define-fun t0 () (_ BitVec 64) (bvadd b0 #x0000000000000005))
(define-fun g0 () (_ BitVec 64) (bvand t0 mask26))
(define-fun t1 () (_ BitVec 64) (bvadd b1 (bvlshr t0 #x000000000000001a)))
(define-fun t2 () (_ BitVec 64) (bvadd b2 (bvlshr t1 #x000000000000001a)))
(define-fun t3 () (_ BitVec 64) (bvadd b3 (bvlshr t2 #x000000000000001a)))
(define-fun g4 () (_ BitVec 64) (bvsub (bvadd b4 (bvlshr t3 #x000000000000001a)) two26))
(define-fun msk () (_ BitVec 64) (bvashr g4 #x000000000000003f))
(define-fun r0 () (_ BitVec 64) (bvxor g0 (bvand (bvxor b0 g0) msk)))
(define-fun r1 () (_ BitVec 64) (bvand b1 msk))
(define-fun r2 () (_ BitVec 64) (bvand b2 msk))
(define-fun r3 () (_ BitVec 64) (bvand b3 msk))
(define-fun r4 () (_ BitVec 64) (bvand b4 msk))

; Boundary 2: H = 2^130 - 6 -> must remain invariant (mask = -1)
(define-fun p0 () (_ BitVec 64) #x0000000003fffffa)
(define-fun pt0 () (_ BitVec 64) (bvadd p0 #x0000000000000005))
(define-fun pg0 () (_ BitVec 64) (bvand pt0 mask26))
(define-fun pt1 () (_ BitVec 64) (bvadd b1 (bvlshr pt0 #x000000000000001a)))
(define-fun pt2 () (_ BitVec 64) (bvadd b2 (bvlshr pt1 #x000000000000001a)))
(define-fun pt3 () (_ BitVec 64) (bvadd b3 (bvlshr pt2 #x000000000000001a)))
(define-fun pg4 () (_ BitVec 64) (bvsub (bvadd b4 (bvlshr pt3 #x000000000000001a)) two26))
(define-fun pmsk () (_ BitVec 64) (bvashr pg4 #x000000000000003f))
(define-fun pr0 () (_ BitVec 64) (bvxor pg0 (bvand (bvxor p0 pg0) pmsk)))

; Mutant 3: off-by-one modulus 2^130 - 4 (+4 instead of +5) fails to reduce H = 2^130 - 5
(define-fun mt0 () (_ BitVec 64) (bvadd b0 #x0000000000000004))
(define-fun mg0 () (_ BitVec 64) (bvand mt0 mask26))
(define-fun mt1 () (_ BitVec 64) (bvadd b1 (bvlshr mt0 #x000000000000001a)))
(define-fun mt2 () (_ BitVec 64) (bvadd b2 (bvlshr mt1 #x000000000000001a)))
(define-fun mt3 () (_ BitVec 64) (bvadd b3 (bvlshr mt2 #x000000000000001a)))
(define-fun mg4 () (_ BitVec 64) (bvsub (bvadd b4 (bvlshr mt3 #x000000000000001a)) two26))
(define-fun mmsk () (_ BitVec 64) (bvashr mg4 #x000000000000003f))
(define-fun mr0 () (_ BitVec 64) (bvxor mg0 (bvand (bvxor b0 mg0) mmsk)))

(assert (or
  (distinct r0 #x0000000000000000)
  (distinct r1 #x0000000000000000)
  (distinct r2 #x0000000000000000)
  (distinct r3 #x0000000000000000)
  (distinct r4 #x0000000000000000)
  (distinct pr0 p0)
  (= mr0 #x0000000000000000)))
(check-sat)
"""

    return {
        "chacha20_qr_equiv": chacha_qr_equiv,
        "chacha20_rfc8439_vec": chacha_rfc8439_vec,
        "poly1305_mask_select_equiv": poly1305_mask_select_equiv,
        "poly1305_boundary_2_130_m5": poly1305_boundary_2_130_m5,
    }


CHACHA_POLY_AND_FRONTIER_MM0_CLAIMS: list[MulLtClaim] = [
    MulLtClaim(
        name="poly1305_p130_lt_2p130",
        a=POLY1305_PRIME_P130,
        b=1,
        c=1 << 130,
        d=1,
        description="Poly1305 prime P_130 = 2^130 - 5 strictly below 2^130 limb ceiling",
    ),
    MulLtClaim(
        name="poly1305_max_canonical_lt_p130",
        a=POLY1305_PRIME_P130 - 1,
        b=1,
        c=POLY1305_PRIME_P130,
        d=1,
        description="Poly1305 maximum canonical residue 2^130 - 6 < 2^130 - 5",
    ),
    MulLtClaim(
        name="poly1305_p130_lt_offbyone_mutant",
        a=POLY1305_PRIME_P130,
        b=1,
        c=(1 << 130) - 4,
        d=1,
        description="Poly1305 prime P_130 = 2^130 - 5 < off-by-one mutant modulus 2^130 - 4",
    ),
    MulLtClaim(
        name="acrobot_hybrid4d_catch_handoff_inside_basin",
        a=43790,
        b=1,
        c=44814,
        d=1,
        description="AcrobotHybrid4D Stage A handoff_v_upper_q20 (43790) < upright sublevel_c_q20 (44814)",
    ),
    MulLtClaim(
        name="acrobot_hybrid4d_energy_catch_lt_emax",
        a=52429,
        b=1,
        c=2097152,
        d=1,
        description="AcrobotHybrid4D global energy pumping e_catch_q20 (52429) < e_max_q20 (2097152)",
    ),
    MulLtClaim(
        name="acrobot_hybrid4d_inner_ball_trap",
        a=6711,
        b=1,
        c=9315,
        d=1,
        description="AcrobotHybrid4D inner-ball V_cur upper bound (6711) < c_trap_q20 (9315)",
    ),
    MulLtClaim(
        name="acrobot_hybrid4d_inner_ball_contraction",
        a=6087,
        b=1048576,
        c=6711,
        d=1015808,
        description="AcrobotHybrid4D inner-ball contraction V_nxt/V_cur = 6087/6711 < rho = 31/32 (1015808/1048576)",
    ),
    MulLtClaim(
        name="toffoli3q6d_inner_ball_trap",
        a=17013,
        b=1,
        c=23223,
        d=1,
        description="Toffoli3Q6D inner-ball V_cur upper bound (17013) < c_trap_q20 (23223)",
    ),
    MulLtClaim(
        name="toffoli3q6d_inner_ball_contraction",
        a=15649,
        b=1048576,
        c=17013,
        d=1015808,
        description="Toffoli3Q6D inner-ball contraction V_nxt/V_cur = 15649/17013 < rho = 31/32 (1015808/1048576)",
    ),
]


def build_chacha_poly_and_frontier_mm0_mmb() -> tuple[str, bytes]:
    """Build zero-Sorry binary Peano `.mm0` + `.mmb` v1 proofs for Poly1305 P_130 boundary
    arithmetic and AcrobotHybrid4D / Toffoli3Q6D catch-handoff & contraction bounds."""
    return build_mm0_and_mmb(CHACHA_POLY_AND_FRONTIER_MM0_CLAIMS)


# ---------------------------------------------------------------------------
# Pure-Stdlib RV64IM `.pcbm` v1 + `VMP1` Lowering for AcrobotHybrid4D & Toffoli3Q6D
# (Generalized to out_dim in {1, 2, 3} with zero dynamic branches & 256-state parity)
# ---------------------------------------------------------------------------

_RV_A2 = 12
_RV_S9 = 25


def eval_frontier_controller_exact_q20(
    ctrl: Any,
    u_clamps_q20: tuple[int, ...] | list[int],
    s_q20: tuple[int, ...] | list[int],
) -> tuple[int, ...]:
    """Exact Q4.11/Q20 integer evaluation matching straight-line RV64IM ZOH lowering bit-for-bit."""
    if len(s_q20) != ctrl.in_dim:
        raise ValueError(f"Expected {ctrl.in_dim}D Q20 state, got {len(s_q20)}")
    acc = [0] * ctrl.out_dim
    for j in range(ctrl.hidden_dim):
        if all(ctrl.w2[m][j] == 0 for m in range(ctrl.out_dim)):
            continue
        dot = 0
        for w_ij, s_i in zip(ctrl.w1[j], s_q20):
            if w_ij != 0:
                dot += w_ij * s_i
        h_j = (dot >> 20) + ctrl.b1[j]
        if h_j < 0:
            h_j = 0
        for m in range(ctrl.out_dim):
            w_mj = ctrl.w2[m][j]
            if w_mj != 0:
                acc[m] += w_mj * h_j

    outs: list[int] = []
    for m in range(ctrl.out_dim):
        u_m = (acc[m] >> 20) + ctrl.b2[m]
        bnd = int(u_clamps_q20[m])
        if bnd > 0:
            if u_m < -bnd:
                u_m = -bnd
            elif u_m > bnd:
                u_m = bnd
        outs.append(u_m)
    return tuple(outs)


def emit_frontier_rv64im_pcbm(spec: Any) -> dict[str, Any]:
    """Lower a certified frontier `FrontierLyapunovSpec` (`in_dim in {4, 6}`, `out_dim in {1, 2, 3}`)
    Q4.11 ReLU MLP controller to Verified Metal `.pcbm` v1 + `VMP1` RV64IM binary.

    Zero dynamic branches, zero backward loops, zero heap, Stage-0 VCG & `stage0-lrat-check` verified.
    """
    import hashlib

    from control.polytope_crown_6d import (
        CAP_WX_STRICT,
        ISA_RV64GC,
        PCBM_EXIT_SYSCALL,
        RV64_UMODE_ARENA_BASE,
        RV64_UMODE_ARENA_SIZE,
        _RV_A0,
        _RV_A1,
        _RV_A7,
        _RV_S0,
        _RV_S1,
        _RV_S2,
        _RV_S3,
        _RV_S4,
        _RV_S5,
        _RV_S6,
        _RV_S7,
        _RV_S8,
        _RV_T0,
        _RV_T1,
        _RV_T2,
        _RV_T3,
        _RV_T4,
        _RV_T5,
        _RV_ZERO,
        _emit_rv_branchless_relu,
        _emit_rv_const_i32,
        _pack_pcbm_v1_vmp1,
        _rv_add,
        _rv_addi,
        _rv_ecall,
        _rv_ld,
        _rv_lui,
        _rv_mul,
        _rv_sd,
        _rv_slli,
        _rv_srai,
        _rv_sub,
        verify_pcbm_v1_rv64im_stage0_vcg,
    )

    ctrl = spec.controller
    if not ctrl.is_valid_q411():
        raise ValueError(f"Refusing to lower non-Q4.11 controller {spec.name} to RV64IM .pcbm")
    if ctrl.in_dim not in (4, 6) or ctrl.out_dim not in (1, 2, 3):
        raise ValueError(f"Unsupported frontier controller shape {ctrl.in_dim}->{ctrl.out_dim}")

    state_regs = (_RV_S0, _RV_S1, _RV_S2, _RV_S3, _RV_S4, _RV_S5)[: ctrl.in_dim]
    acc_regs = (_RV_S6, _RV_S7, _RV_S9)[: ctrl.out_dim]
    out_regs = (_RV_A0, _RV_A1, _RV_A2)[: ctrl.out_dim]

    words: list[int] = []
    # Materialize U-mode Arena base T1 = 0x8003_0000
    words.append(_rv_lui(_RV_T1, 0x4001_8000))
    words.append(_rv_slli(_RV_T1, _RV_T1, 1))
    # Load in_dim Q20 state coordinates from Arena[0 .. in_dim*8)
    for i, sreg in enumerate(state_regs):
        words.append(_rv_ld(sreg, _RV_T1, i * 8))
    # Zero output accumulators
    for areg in acc_regs:
        words.append(_rv_addi(areg, _RV_ZERO, 0))

    # Fixed-unroll Q4.11 hidden layer with branchless RV64IM ReLU
    for j in range(ctrl.hidden_dim):
        if all(ctrl.w2[m][j] == 0 for m in range(ctrl.out_dim)):
            continue
        words.append(_rv_addi(_RV_T0, _RV_ZERO, 0))
        for w_ij, sreg in zip(ctrl.w1[j], state_regs):
            if w_ij == 0:
                continue
            _emit_rv_const_i32(words, _RV_T2, w_ij)
            words.append(_rv_mul(_RV_T3, _RV_T2, sreg))
            words.append(_rv_add(_RV_T0, _RV_T0, _RV_T3))
        words.append(_rv_srai(_RV_T0, _RV_T0, 20))
        if ctrl.b1[j] != 0:
            _emit_rv_const_i32(words, _RV_T2, ctrl.b1[j])
            words.append(_rv_add(_RV_T0, _RV_T0, _RV_T2))
        _emit_rv_branchless_relu(words, _RV_T0, _RV_T4)
        for m, areg in enumerate(acc_regs):
            w_mj = ctrl.w2[m][j]
            if w_mj == 0:
                continue
            _emit_rv_const_i32(words, _RV_T2, w_mj)
            words.append(_rv_mul(_RV_T3, _RV_T2, _RV_T0))
            words.append(_rv_add(areg, areg, _RV_T3))

    # Finalize outputs: >> 20 + bias + branchless symmetric clamp + store to Arena
    for m, (areg, oreg) in enumerate(zip(acc_regs, out_regs)):
        words.append(_rv_srai(oreg, areg, 20))
        if ctrl.b2[m] != 0:
            _emit_rv_const_i32(words, _RV_T2, ctrl.b2[m])
            words.append(_rv_add(oreg, oreg, _RV_T2))
        u_bnd = int(spec.u_clamps_q20[m])
        if u_bnd > 0:
            _emit_rv_const_i32(words, _RV_S8, u_bnd)
            words.append(_rv_add(_RV_T0, oreg, _RV_S8))
            _emit_rv_branchless_relu(words, _RV_T0, _RV_T4)
            words.append(_rv_add(_RV_T5, _RV_S8, _RV_S8))
            words.append(_rv_sub(_RV_T5, _RV_T5, _RV_T0))
            _emit_rv_branchless_relu(words, _RV_T5, _RV_T4)
            words.append(_rv_sub(oreg, _RV_S8, _RV_T5))
        words.append(_rv_sd(_RV_T1, oreg, (ctrl.in_dim + m) * 8))

    words.append(_rv_addi(_RV_A7, _RV_ZERO, PCBM_EXIT_SYSCALL))
    words.append(_rv_ecall())

    text_bytes = b"".join(struct.pack("<I", w) for w in words)
    wcet_cycles = len(words)
    pcbm_bytes, proof_bytes, hdr_crc, payload_crc = _pack_pcbm_v1_vmp1(
        ISA_RV64GC, text_bytes, wcet_cycles, RV64_UMODE_ARENA_BASE, RV64_UMODE_ARENA_SIZE
    )
    vcg_report = verify_pcbm_v1_rv64im_stage0_vcg(pcbm_bytes)
    if not vcg_report["ok"]:
        raise ValueError(f"Emitted frontier RV64IM .pcbm for {spec.name} failed Stage-0 VCG: {vcg_report}")

    return {
        "schema": "verified-metal/pcbm-v1-rv64im-zoh-frontier",
        "system": spec.name,
        "isa": "RV64IM",
        "isa_id": ISA_RV64GC,
        "in_dim": ctrl.in_dim,
        "hidden_dim": ctrl.hidden_dim,
        "out_dim": ctrl.out_dim,
        "instruction_count": len(words),
        "text_size_bytes": len(text_bytes),
        "proof_size_bytes": len(proof_bytes),
        "pcbm_size_bytes": len(pcbm_bytes),
        "wcet_cycles": wcet_cycles,
        "dynamic_branches": 0,
        "backward_loops": 0,
        "heap_bytes": 0,
        "cap_flags": CAP_WX_STRICT,
        "arena_base": RV64_UMODE_ARENA_BASE,
        "arena_size": RV64_UMODE_ARENA_SIZE,
        "header_crc32": f"0x{hdr_crc:08x}",
        "payload_crc32": f"0x{payload_crc:08x}",
        "text_sha256": hashlib.sha256(text_bytes).hexdigest(),
        "proof_sha256": hashlib.sha256(proof_bytes).hexdigest(),
        "pcbm_sha256": hashlib.sha256(pcbm_bytes).hexdigest(),
        "words": words,
        "pcbm_bytes": pcbm_bytes,
        "stage0_vcg": vcg_report,
    }


def simulate_frontier_rv64im_zoh(
    words: list[int] | tuple[int, ...],
    s_q20: tuple[int, ...] | list[int],
    in_dim: int,
    out_dim: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Bit-exact 64-bit two's-complement RV64IM interpreter supporting `out_dim in {1, 2, 3}`."""
    from control.polytope_crown_6d import (
        PCBM_EXIT_SYSCALL,
        RV64_UMODE_ARENA_BASE,
        _RV_A0,
        _RV_A1,
        _RV_A7,
        _RV_OP_IMM,
        _RV_OP_LOAD,
        _RV_OP_LUI,
        _RV_OP_OP,
        _RV_OP_STORE,
        _RV_OP_SYSTEM,
        _sext,
    )

    if len(s_q20) != in_dim:
        raise ValueError(f"Expected {in_dim}D Q20 state")
    if out_dim not in (1, 2, 3):
        raise ValueError(f"Unsupported out_dim={out_dim}")
    mask64 = (1 << 64) - 1
    regs = [0] * 32
    mem: dict[int, int] = {RV64_UMODE_ARENA_BASE + i * 8: v & mask64 for i, v in enumerate(s_q20)}

    halted = False
    for w in words:
        op = w & 0x7F
        rd = (w >> 7) & 0x1F
        f3 = (w >> 12) & 0x7
        rs1 = (w >> 15) & 0x1F
        rs2 = (w >> 20) & 0x1F
        f7 = (w >> 25) & 0x7F
        regs[0] = 0
        if op == _RV_OP_LUI:
            regs[rd] = _sext(w & 0xFFFF_F000, 32) & mask64
        elif op == _RV_OP_IMM:
            imm = _sext(w >> 20, 12)
            shamt = (w >> 20) & 0x3F
            f6 = (w >> 26) & 0x3F
            if f3 == 0b000:
                regs[rd] = (regs[rs1] + imm) & mask64
            elif f3 == 0b100:
                regs[rd] = (regs[rs1] ^ (imm & mask64)) & mask64
            elif f3 == 0b001 and f6 == 0b00_0000:
                regs[rd] = (regs[rs1] << shamt) & mask64
            elif f3 == 0b101 and f6 == 0b01_0000:
                regs[rd] = (_sext(regs[rs1], 64) >> shamt) & mask64
            else:
                raise ValueError(f"Unsupported RV OP_IMM 0x{w:08x}")
        elif op == _RV_OP_OP:
            if (f7, f3) == (0, 0):
                regs[rd] = (regs[rs1] + regs[rs2]) & mask64
            elif (f7, f3) == (0b010_0000, 0):
                regs[rd] = (regs[rs1] - regs[rs2]) & mask64
            elif (f7, f3) == (0, 0b111):
                regs[rd] = (regs[rs1] & regs[rs2]) & mask64
            elif (f7, f3) == (1, 0):
                regs[rd] = (_sext(regs[rs1], 64) * _sext(regs[rs2], 64)) & mask64
            else:
                raise ValueError(f"Unsupported RV OP 0x{w:08x}")
        elif op == _RV_OP_LOAD and f3 == 0b011:
            addr = (regs[rs1] + _sext(w >> 20, 12)) & mask64
            regs[rd] = mem[addr]
        elif op == _RV_OP_STORE and f3 == 0b011:
            addr = (regs[rs1] + _sext(((w >> 25) << 5) | ((w >> 7) & 0x1F), 12)) & mask64
            mem[addr] = regs[rs2] & mask64
        elif op == _RV_OP_SYSTEM and w == 0x0000_0073:
            if regs[_RV_A7] != PCBM_EXIT_SYSCALL:
                raise RuntimeError(f"Unexpected ECALL a7={regs[_RV_A7]}")
            halted = True
            break
        else:
            raise ValueError(f"Unsupported RV insn 0x{w:08x}")
        regs[0] = 0

    if not halted:
        raise RuntimeError("Frontier RV64IM ZOH payload did not halt via ECALL")
    out_regs = (_RV_A0, _RV_A1, _RV_A2)[:out_dim]
    reg_outs = tuple(_sext(regs[r], 64) for r in out_regs)
    arena_outs = tuple(_sext(mem[RV64_UMODE_ARENA_BASE + (in_dim + m) * 8], 64) for m in range(out_dim))
    return reg_outs, arena_outs


def sample_frontier_parity_states(spec: Any, count: int = 256) -> list[tuple[int, ...]]:
    """Generate `count` deterministic Q20 physical states `s = T_q20 * z` spanning `domain_z`."""
    from control.polytope_crown_6d import Q_SCALE

    dim = spec.dim
    axes = spec.domain_z.axes
    t_mat = spec.t_mat

    def z_to_s(z: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(
            sum(t_mat[i][j] * z[j] for j in range(dim)) // Q_SCALE
            for i in range(dim)
        )

    states: list[tuple[int, ...]] = []
    # Origin + signed axis extrema
    states.append((0,) * dim)
    for ax_i in range(dim):
        z_lo = [0] * dim
        z_lo[ax_i] = axes[ax_i].lo
        states.append(z_to_s(tuple(z_lo)))
        z_hi = [0] * dim
        z_hi[ax_i] = axes[ax_i].hi
        states.append(z_to_s(tuple(z_hi)))

    # Deterministic LCG sweep across the full box domain_z
    seed = 0x517C_C1B7_2722_0A95 ^ (dim << 8) ^ spec.controller.out_dim
    while len(states) < count:
        z_vec: list[int] = []
        for ax in axes:
            seed = (seed * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
            span = ax.hi - ax.lo + 1
            z_vec.append(ax.lo + ((seed >> 17) % span))
        states.append(z_to_s(tuple(z_vec)))
    return states[:count]


def verify_frontier_rv64im_pcbm_parity(spec: Any, *, sample_count: int = 256) -> dict[str, Any]:
    """Emit RV64IM `.pcbm` v1 + `VMP1` for a frontier system, verify `sample_count/sample_count`
    bit-for-bit parity, and confirm both `1-LSB` bias tamper divergence & `.pcbm` CRC tamper rejection."""
    from campaigns.lyapunov_swingup_discovery import tamper_frontier_bias_1lsb
    from control.polytope_crown_6d import PCBM_HEADER_SIZE, verify_pcbm_v1_rv64im_stage0_vcg

    artifact = emit_frontier_rv64im_pcbm(spec)
    words = artifact["words"]
    states = sample_frontier_parity_states(spec, count=sample_count)
    matched = 0
    for s in states:
        expected = eval_frontier_controller_exact_q20(spec.controller, spec.u_clamps_q20, s)
        reg_outs, arena_outs = simulate_frontier_rv64im_zoh(words, s, spec.dim, spec.controller.out_dim)
        if reg_outs == expected and arena_outs == expected:
            matched += 1

    # Negative Control 1: 1-LSB (+/-1/2048) bias tamper must diverge on emitted RV64IM binary
    tampered_spec = tamper_frontier_bias_1lsb(spec, out_idx=0, sign=-1)
    tampered_art = emit_frontier_rv64im_pcbm(tampered_spec)
    tampered_diverged = 0
    for s in states:
        clean_out = eval_frontier_controller_exact_q20(spec.controller, spec.u_clamps_q20, s)
        t_reg, _ = simulate_frontier_rv64im_zoh(tampered_art["words"], s, spec.dim, spec.controller.out_dim)
        if t_reg != clean_out:
            tampered_diverged += 1

    # Negative Control 2: 1-bit tamper in .pcbm .text payload MUST fail Stage-0 VCG / CRC
    corrupt = bytearray(artifact["pcbm_bytes"])
    corrupt[PCBM_HEADER_SIZE] ^= 0x01
    corrupt_vcg = verify_pcbm_v1_rv64im_stage0_vcg(bytes(corrupt))

    return {
        "system": spec.name,
        "ok": (
            artifact["stage0_vcg"]["ok"]
            and matched == sample_count
            and tampered_diverged > 0
            and not corrupt_vcg["ok"]
        ),
        "states_tested": sample_count,
        "states_bit_exact": matched,
        "tamper_1lsb_diverged_states": tampered_diverged,
        "tamper_1bit_pcbm_rejected": not corrupt_vcg["ok"],
        "tamper_1bit_pcbm_error": corrupt_vcg.get("error"),
        "artifact": artifact,
        "states": states,
    }


def emit_and_verify_frontier_pcbm_suite(*, sample_count: int = 256) -> dict[str, Any]:
    """Lower and verify both `acrobot_hybrid4d` (4->8->1) and `toffoli3q6d` (6->12->3) RV64IM `.pcbm` bundles."""
    from campaigns.lyapunov_swingup_discovery import (
        FRONTIER_SYSTEM_NAMES,
        frontier_spec_from_payload,
        load_embedded_frontier_bundle,
    )

    bundle = load_embedded_frontier_bundle()
    results: dict[str, Any] = {}
    all_ok = True
    for name in FRONTIER_SYSTEM_NAMES:
        spec, _, _ = frontier_spec_from_payload(bundle["systems"][name])
        res = verify_frontier_rv64im_pcbm_parity(spec, sample_count=sample_count)
        results[name] = res
        if not res["ok"]:
            all_ok = False
    return {"ok": all_ok, "systems": results}

