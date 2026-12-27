#!/usr/bin/env python3
"""Constant-Time Crypto Kernels: Pick the Shortest Candidate That Passes Sample Vectors (3 ISAs).

Pure Python >= 3.10 standard library (`kernel_authority == 0`, zero third-party
dependencies, zero PII / local paths / workstation hostnames).

Targets 3 real ISAs (`RV64IM`, `AArch64`, `x86_64`) across 3 cryptographic
primitives. Each primitive has three hand-written candidates (one deliberately
wrong, one shortened, the baseline) in a typed straight-line constant-time
register IR. The shortest one whose output equals the reference on all sample
vectors wins. Nothing is synthesized, and agreement on samples (10,000 per
primitive by default) is no proof of equivalence. The primitives:

  1. `chacha20_qr`: RFC 8439 ChaCha20 ARX Quarter-Round (`u32` rotate-add-xor)
     with fused `ROR32`/`ROL32` instruction compression & register minimization.
  2. `poly1305_reduce`: `F_{2^130 - 5}` 5x26-bit limb carry propagation and
     branchless constant-time conditional subtraction (`c >= 2^130 - 5`) via
     signed arithmetic right-shift sign-masking and XOR-select compression.
  3. `p61_cw_mac_fold`: Carter-Wegman `P_61 = 2^61 - 1` branchless 3-step
     Mersenne fold `(a * b) mod (2^61 - 1)` using `SHRD`/`EXTR`/shift-or wide
     extraction and 0-branch canonical reduction.

Includes:
  - Static Constant-Time (CT) Information-Flow / Taint Verifier rejecting
    secret-dependent branches, secret-indexed memory loads/stores, variable-
    latency division instructions, and secret shift amounts.
  - Per-ISA check that every immediate fits one instruction. Larger constants are
    loaded into registers first, and those instructions count. Registers are
    three-operand: two-operand `x86_64` code needs extra moves that are not counted.
  - Constructive mutant suite killing >= 4/4 cryptographic mutants
    (`branching_leak_injection`, `wrong_mersenne_fold_carry`,
    `chacha_1bit_rotation_error`, `poly1305_off_by_one_modulus`, plus
    `secret_table_lookup_injection`).
  - Zero-PII `PPLE v1`-compatible discovery receipt (`epistemic_class:
    "candidate_for_class_a_kernel"`, `kernel_authority == 0`).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import datetime as dt
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable, Sequence

from campaigns.pqc_superopt_swarm import BRANCH_OPCODES, _splitmix64
from guards.pple_receipt import (
    PpleCell,
    PpleEpisode,
    assert_zero_pii,
    encode_pple_v1_index,
    validate_pple_v1_index_bytes,
)

SCHEMA_CEGIS_CRYPTO_RECEIPT = "physproof-cegis-crypto-receipt/v1"
SUPPORTED_ISAS: tuple[str, ...] = ("RV64IM", "AArch64", "x86_64")
SUPPORTED_PRIMITIVES: tuple[str, ...] = (
    "chacha20_qr",
    "poly1305_reduce",
    "p61_cw_mac_fold",
)

MASK32: int = 0xFFFF_FFFF
MASK64: int = 0xFFFF_FFFF_FFFF_FFFF
MASK26: int = (1 << 26) - 1
POLY1305_PRIME: int = (1 << 130) - 5
P61_PRIME: int = (1 << 61) - 1

# Constant-time taint & microarchitectural safety opcode classes
MEMORY_OPCODES: frozenset[str] = frozenset(
    {"LD", "LW", "SD", "SW", "LDR", "STR", "MOV_LOAD", "MOV_STORE"}
)
VAR_LATENCY_OPCODES: frozenset[str] = frozenset(
    {"DIV", "DIVU", "REM", "REMU", "UDIV", "SDIV", "IDIV"}
)

_COMMON_OPCODES: frozenset[str] = frozenset(
    {
        "MOV",
        "MOVI",
        "ADD32",
        "XOR32",
        "OR32",
        "SHL32I",
        "SHR32I",
        "ADD64",
        "ADDI64",
        "SUB64",
        "SUBI64",
        "MUL64",
        "MULHU64",
        "AND64",
        "ANDI64",
        "OR64",
        "XOR64",
        "NOT64",
        "SHL64I",
        "SHR64I",
        "SAR64I",
    }
)
ISA_ALLOWED_OPCODES: dict[str, frozenset[str]] = {
    "RV64IM": _COMMON_OPCODES,
    "AArch64": _COMMON_OPCODES | {"ROR32I", "EXTR64I"},
    "x86_64": _COMMON_OPCODES | {"SHRD64I", "ROL32I", "MULI64"},
}
# Fewer sample vectors than this say too little about a kernel.
MIN_VECTORS_PER_PRIMITIVE: int = 64


@dataclass(frozen=True)
class CryptoInsn:
    """Single straight-line typed ISA instruction."""

    op: str
    dst: int
    src1: int = -1
    src2: int = -1
    imm: int = 0
    asm: str = ""


@dataclass(frozen=True)
class CryptoKernelProgram:
    """Straight-line cryptographic kernel targeting a concrete ISA."""

    primitive: str
    isa: str
    variant: str  # "baseline" | "superoptimized" | "mutant:*"
    num_regs: int
    in_regs: tuple[int, ...]
    out_regs: tuple[int, ...]
    secret_in_regs: tuple[int, ...]
    insns: tuple[CryptoInsn, ...]

    @property
    def instruction_count(self) -> int:
        return len(self.insns)

    @property
    def live_register_footprint(self) -> int:
        used: set[int] = set(self.in_regs) | set(self.out_regs)
        for ins in self.insns:
            if ins.dst >= 0:
                used.add(ins.dst)
            if ins.src1 >= 0:
                used.add(ins.src1)
            if ins.src2 >= 0:
                used.add(ins.src2)
        return len(used)

    def canonical_sha256(self) -> str:
        payload = {
            "primitive": self.primitive,
            "isa": self.isa,
            "variant": self.variant,
            "in_regs": list(self.in_regs),
            "out_regs": list(self.out_regs),
            "insns": [
                [ins.op, ins.dst, ins.src1, ins.src2, ins.imm]
                for ins in self.insns
            ],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# Constant-Time Static Information-Flow & ISA Legality Verifier
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ConstantTimeVerdict:
    ok: bool
    isa: str
    instruction_count: int
    branch_count: int
    secret_memory_accesses: int
    var_latency_ops: int
    violations: tuple[str, ...]


def _is_aarch64_bitmask(v: int) -> bool:
    """True if `v` is a bitmask immediate: a rotated run of ones, repeated in equal elements."""
    v &= MASK64
    for size in (2, 4, 8, 16, 32, 64):
        ones = (1 << size) - 1
        elem = v & ones
        if elem in (0, ones) or v != sum(elem << k for k in range(0, 64, size)):
            continue
        rotated = ((elem >> 1) | (elem << (size - 1))) & ones
        return (elem ^ rotated).bit_count() == 2
    return False


def immediate_is_encodable(isa: str, op: str, imm: int) -> bool:
    """True if `op` with the constant `imm` is one instruction on `isa`."""
    if op in ("SHL32I", "SHR32I", "ROL32I", "ROR32I"):
        return 0 <= imm < 32
    if op in ("SHL64I", "SHR64I", "SAR64I", "SHRD64I", "EXTR64I"):
        return 0 <= imm < 64
    if op not in ("MOVI", "ADDI64", "SUBI64", "ANDI64", "MULI64"):
        return True
    val = _to_signed64(-imm if op == "SUBI64" else imm)
    if isa == "RV64IM":  # addi/andi take 12 signed bits, lui sets bits 12..31
        if op == "MULI64":
            return False
        return -2048 <= val < 2048 or (op == "MOVI" and val & 0xFFF == 0 and -(1 << 31) <= val < (1 << 31))
    if isa == "AArch64":
        if op == "MOVI":  # movz, movn or orr with a bitmask
            return _is_aarch64_bitmask(val) or any(
                (x & MASK64) & ~(0xFFFF << k) == 0 for x in (val, ~val) for k in (0, 16, 32, 48)
            )
        if op == "ANDI64":
            return _is_aarch64_bitmask(val)
        return op != "MULI64" and (abs(val) < 4096 or (abs(val) & 0xFFF == 0 and abs(val) < 1 << 24))
    if isa == "x86_64":  # mov takes 64 bits, everything else 32 signed bits
        return op == "MOVI" or -(1 << 31) <= val < (1 << 31)
    return False


_REGISTER_FORM: dict[str, str] = {"ADDI64": "ADD64", "SUBI64": "SUB64", "ANDI64": "AND64", "MULI64": "MUL64"}


def _load_large_constants(prog: CryptoKernelProgram) -> CryptoKernelProgram:
    """Put constants that fit no immediate field into registers at the start of the program."""
    const_regs: dict[int, int] = {}
    prelude: list[CryptoInsn] = []
    body: list[CryptoInsn] = []

    def emit(op: str, dst: int, src: int, imm: int) -> None:
        text = f"movi r{dst}, #{imm}" if op == "MOVI" else f"{op[:3].lower()} r{dst}, r{src}, #{imm}"
        prelude.append(CryptoInsn(op, dst, src, -1, imm, asm=text))

    for ins in prog.insns:
        if immediate_is_encodable(prog.isa, ins.op, ins.imm):
            body.append(ins)
            continue
        const = ins.imm & MASK64
        if const not in const_regs:
            reg = const_regs[const] = prog.num_regs + len(const_regs)
            if immediate_is_encodable(prog.isa, "MOVI", const):
                emit("MOVI", reg, -1, const)
            elif const & (const + 1) == 0:  # 2^k - 1
                emit("MOVI", reg, -1, -1)
                emit("SHR64I", reg, reg, 64 - const.bit_length())
            else:
                raise ValueError(f"No short load for constant {const:#x} on {prog.isa}")
        reg = const_regs[const]
        if ins.op == "MOVI":
            body.append(CryptoInsn("MOV", ins.dst, reg, asm=f"mov r{ins.dst}, r{reg}"))
        else:
            op = _REGISTER_FORM[ins.op]
            body.append(CryptoInsn(op, ins.dst, ins.src1, reg, asm=f"{op[:3].lower()} r{ins.dst}, r{ins.src1}, r{reg}"))
    return replace(prog, num_regs=prog.num_regs + len(const_regs), insns=tuple(prelude + body))


def verify_constant_time_program(prog: CryptoKernelProgram) -> ConstantTimeVerdict:
    """Fail-closed constant-time taint & ISA legality audit."""
    violations: list[str] = []
    if prog.isa not in ISA_ALLOWED_OPCODES:
        return ConstantTimeVerdict(
            ok=False,
            isa=prog.isa,
            instruction_count=len(prog.insns),
            branch_count=0,
            secret_memory_accesses=0,
            var_latency_ops=0,
            violations=(f"unsupported_isa:{prog.isa}",),
        )

    allowed_ops = ISA_ALLOWED_OPCODES[prog.isa]
    tainted: set[int] = set(prog.secret_in_regs)
    branch_count = 0
    secret_mem_ops = 0
    var_lat_ops = 0

    for pc, ins in enumerate(prog.insns):
        op = ins.op
        if op in BRANCH_OPCODES:
            branch_count += 1
            violations.append(f"secret_dependent_branch_forbidden:{prog.isa}:{pc}:{op}")
            continue
        if op in MEMORY_OPCODES:
            if ins.src1 in tainted or ins.src2 in tainted:
                secret_mem_ops += 1
                violations.append(f"secret_dependent_memory_lookup_forbidden:{prog.isa}:{pc}:{op}")
            else:
                violations.append(f"memory_op_forbidden_in_register_kernel:{prog.isa}:{pc}:{op}")
            continue
        if op in VAR_LATENCY_OPCODES:
            var_lat_ops += 1
            violations.append(f"variable_latency_op_forbidden:{prog.isa}:{pc}:{op}")
            continue
        if op not in allowed_ops:
            violations.append(f"illegal_isa_opcode:{prog.isa}:{pc}:{op}")
            continue
        if not immediate_is_encodable(prog.isa, op, ins.imm):
            violations.append(f"immediate_not_encodable:{prog.isa}:{pc}:{op}:{ins.imm:#x}")
        for reg in (ins.dst, ins.src1, ins.src2):
            if reg >= prog.num_regs:
                violations.append(f"register_oob:{prog.isa}:{pc}:r{reg}>={prog.num_regs}")
        # Propagate secret taint forward
        src_tainted = (ins.src1 in tainted) or (ins.src2 in tainted)
        if ins.dst >= 0:
            if op == "MOVI":
                tainted.discard(ins.dst)
            elif src_tainted:
                tainted.add(ins.dst)
            else:
                tainted.discard(ins.dst)

    return ConstantTimeVerdict(
        ok=len(violations) == 0,
        isa=prog.isa,
        instruction_count=len(prog.insns),
        branch_count=branch_count,
        secret_memory_accesses=secret_mem_ops,
        var_latency_ops=var_lat_ops,
        violations=tuple(violations),
    )


# ---------------------------------------------------------------------------
# Exact Bitvector Virtual Machine (Exact Two's-Complement Semantics)
# ---------------------------------------------------------------------------
def _to_signed64(v: int) -> int:
    v &= MASK64
    return v - (1 << 64) if (v & (1 << 63)) else v


def execute_crypto_program(
    prog: CryptoKernelProgram, inputs: Sequence[int]
) -> tuple[int, ...]:
    """Execute a straight-line constant-time kernel with exact bitvec semantics."""
    if len(inputs) != len(prog.in_regs):
        raise ValueError(f"Expected {len(prog.in_regs)} inputs, got {len(inputs)}")
    regs = [0] * prog.num_regs
    for r, val in zip(prog.in_regs, inputs):
        regs[r] = int(val) & MASK64

    m32 = MASK32
    m64 = MASK64
    for ins in prog.insns:
        op = ins.op
        d = ins.dst
        s1 = ins.src1
        s2 = ins.src2
        imm = ins.imm
        if op == "MOV":
            regs[d] = regs[s1]
        elif op == "MOVI":
            regs[d] = imm & m64
        elif op == "ADD32":
            regs[d] = (regs[s1] + regs[s2]) & m32
        elif op == "XOR32":
            regs[d] = (regs[s1] ^ regs[s2]) & m32
        elif op == "OR32":
            regs[d] = (regs[s1] | regs[s2]) & m32
        elif op == "SHL32I":
            regs[d] = ((regs[s1] & m32) << (imm & 31)) & m32
        elif op == "SHR32I":
            regs[d] = (regs[s1] & m32) >> (imm & 31)
        elif op == "ROL32I":
            k = imm & 31
            x = regs[s1] & m32
            regs[d] = ((x << k) | (x >> (32 - k))) & m32 if k else x
        elif op == "ROR32I":
            k = imm & 31
            x = regs[s1] & m32
            regs[d] = ((x >> k) | (x << (32 - k))) & m32 if k else x
        elif op == "ADD64":
            regs[d] = (regs[s1] + regs[s2]) & m64
        elif op == "ADDI64":
            regs[d] = (regs[s1] + imm) & m64
        elif op == "SUB64":
            regs[d] = (regs[s1] - regs[s2]) & m64
        elif op == "SUBI64":
            regs[d] = (regs[s1] - imm) & m64
        elif op == "MUL64":
            regs[d] = (regs[s1] * regs[s2]) & m64
        elif op == "MULI64":
            regs[d] = (regs[s1] * imm) & m64
        elif op == "MULHU64":
            regs[d] = ((regs[s1] * regs[s2]) >> 64) & m64
        elif op == "AND64":
            regs[d] = regs[s1] & regs[s2]
        elif op == "ANDI64":
            regs[d] = regs[s1] & (imm & m64)
        elif op == "OR64":
            regs[d] = regs[s1] | regs[s2]
        elif op == "XOR64":
            regs[d] = regs[s1] ^ regs[s2]
        elif op == "NOT64":
            regs[d] = (~regs[s1]) & m64
        elif op == "SHL64I":
            regs[d] = (regs[s1] << (imm & 63)) & m64
        elif op == "SHR64I":
            regs[d] = (regs[s1] & m64) >> (imm & 63)
        elif op == "SAR64I":
            regs[d] = (_to_signed64(regs[s1]) >> (imm & 63)) & m64
        elif op == "SHRD64I":
            # x86_64 SHRD dst, src2, imm: (src2:src1) >> imm
            k = imm & 63
            regs[d] = (((regs[s1] & m64) >> k) | ((regs[s2] & m64) << (64 - k))) & m64 if k else (regs[s1] & m64)
        elif op == "EXTR64I":
            # AArch64 EXTR dst, src1(hi), src2(lo), #imm: (src1:src2) >> imm
            k = imm & 63
            regs[d] = (((regs[s2] & m64) >> k) | ((regs[s1] & m64) << (64 - k))) & m64 if k else (regs[s2] & m64)
        else:
            raise ValueError(f"Unsupported execution opcode: {op!r}")

    return tuple(regs[r] for r in prog.out_regs)


# ---------------------------------------------------------------------------
# Exact Reference Specifications (Ground-Truth Mathematical Oracles)
# ---------------------------------------------------------------------------
def _rol32(x: int, k: int) -> int:
    x &= MASK32
    return ((x << k) | (x >> (32 - k))) & MASK32


def ref_chacha20_qr(inputs: Sequence[int]) -> tuple[int, int, int, int]:
    """RFC 8439 Section 2.1 ChaCha20 Quarter-Round exact reference."""
    a, b, c, d = (int(v) & MASK32 for v in inputs)
    a = (a + b) & MASK32
    d = _rol32(d ^ a, 16)
    c = (c + d) & MASK32
    b = _rol32(b ^ c, 12)
    a = (a + b) & MASK32
    d = _rol32(d ^ a, 8)
    c = (c + d) & MASK32
    b = _rol32(b ^ c, 7)
    return (a, b, c, d)


def ref_poly1305_reduce(inputs: Sequence[int]) -> tuple[int, int, int, int, int]:
    """Exact F_{2^130 - 5} canonical reduction of 5x26-bit limbs (arbitrary u32 limbs)."""
    h0, h1, h2, h3, h4 = (int(v) & MASK32 for v in inputs)
    total = h0 + (h1 << 26) + (h2 << 52) + (h3 << 78) + (h4 << 104)
    red = total % POLY1305_PRIME
    return (
        red & MASK26,
        (red >> 26) & MASK26,
        (red >> 52) & MASK26,
        (red >> 78) & MASK26,
        (red >> 104) & MASK26,
    )


def ref_p61_cw_mac_fold(inputs: Sequence[int]) -> tuple[int]:
    """Exact Carter-Wegman (a * b) mod (2^61 - 1) over [0, 2^61 - 1]^2."""
    a = int(inputs[0]) & P61_PRIME
    b = int(inputs[1]) & P61_PRIME
    return ((a * b) % P61_PRIME,)


REFERENCE_ORACLES: dict[str, Callable[[Sequence[int]], tuple[int, ...]]] = {
    "chacha20_qr": ref_chacha20_qr,
    "poly1305_reduce": ref_poly1305_reduce,
    "p61_cw_mac_fold": ref_p61_cw_mac_fold,
}


# ---------------------------------------------------------------------------
# Deterministic + Adversarial Test Vector Generators (10,000+ vectors each)
# ---------------------------------------------------------------------------


def generate_chacha20_vectors(n_total: int = 10_000, seed: int = 0xC4AC4A20) -> list[tuple[int, int, int, int]]:
    """RFC 8439 official test vector + corner patterns + deterministic PRNG vectors."""
    vecs: list[tuple[int, int, int, int]] = [
        # RFC 8439 Section 2.1.1 official test vector -> (0xea2a92f4, 0xcb1cf8ce, 0x4581472e, 0x5881c4bb)
        (0x11111111, 0x01020304, 0x9B8D6F43, 0x01234567),
        (0, 0, 0, 0),
        (MASK32, MASK32, MASK32, MASK32),
        (0x80000000, 0x80000000, 0x7FFFFFFF, 0x00000001),
        (0x00000001, 0x00000002, 0x00000004, 0x00000008),
        (0xAAAAAAAA, 0x55555555, 0xF0F0F0F0, 0x0F0F0F0F),
        (0xDEADBEEF, 0xCAFEBABE, 0x1337C0DE, 0x8BADF00D),
    ]
    st = seed & MASK64
    while len(vecs) < n_total:
        st, x0 = _splitmix64(st)
        st, x1 = _splitmix64(st)
        vecs.append((x0 & MASK32, (x0 >> 32) & MASK32, x1 & MASK32, (x1 >> 32) & MASK32))
    return vecs


def _int_to_poly1305_limbs(val: int) -> tuple[int, int, int, int, int]:
    return (
        val & MASK26,
        (val >> 26) & MASK26,
        (val >> 52) & MASK26,
        (val >> 78) & MASK26,
        (val >> 104) & MASK32,
    )


def generate_poly1305_vectors(
    n_total: int = 10_000, seed: int = 0x1305_CAFE
) -> list[tuple[int, int, int, int, int]]:
    """Adversarial F_{2^130-5} boundary vectors + carry-cascade + 10,000+ PRNG vectors."""
    vecs: list[tuple[int, int, int, int, int]] = [
        (0, 0, 0, 0, 0),                                   # 0
        (1, 0, 0, 0, 0),                                   # 1
        _int_to_poly1305_limbs(POLY1305_PRIME - 1),        # 2^130 - 6
        _int_to_poly1305_limbs(POLY1305_PRIME),            # 2^130 - 5 -> 0
        _int_to_poly1305_limbs(POLY1305_PRIME + 1),        # 2^130 - 4 -> 1
        _int_to_poly1305_limbs((1 << 130) - 1),            # 2^130 - 1 -> 4
        _int_to_poly1305_limbs(POLY1305_PRIME - 5),        # 2^130 - 10
        (MASK26, MASK26, MASK26, MASK26, MASK26),          # 2^130 - 1
        (MASK26 + 5, MASK26, MASK26, MASK26, MASK26),      # double carry wrap
        (MASK32, MASK32, MASK32, MASK32, MASK32),          # maximal 5x u32 unreduced limbs
        (0x3FFFFFB, MASK26, MASK26, MASK26, MASK26),       # exact 2^130 - 5
        (0x3FFFFFA, MASK26, MASK26, MASK26, MASK26),       # exact 2^130 - 6
        (0x3FFFFFC, MASK26, MASK26, MASK26, MASK26),       # exact 2^130 - 4 -> 1
        (0, MASK26, MASK26, MASK26, MASK26 + 1),           # h4 overflow carry into h0 -> ripple h1..h4
        (MASK26, MASK26, MASK26, MASK26, MASK26 + 1),      # wrap + full cascade
        (5 << 26, MASK26, MASK26, MASK26, MASK26),         # h0 carry cascade into h4 -> wrap
    ]
    st = seed & MASK64
    # Mix of canonical 26-bit limbs, unreduced 30/32-bit limbs, and near-modulus probes
    idx = 0
    while len(vecs) < n_total:
        st, r0 = _splitmix64(st)
        st, r1 = _splitmix64(st)
        st, r2 = _splitmix64(st)
        mode = idx & 3
        if mode == 0:
            # Near-modulus boundary perturbations around k * (2^130 - 5)
            delta = (r0 % 33) - 16
            k = 1 + (r1 % 3)
            val = max(0, k * POLY1305_PRIME + delta)
            vecs.append(_int_to_poly1305_limbs(val))
        elif mode == 1:
            # Full unreduced 32-bit limbs (worst-case multi-limb carry)
            vecs.append((r0 & MASK32, (r0 >> 32) & MASK32, r1 & MASK32, (r1 >> 32) & MASK32, r2 & MASK32))
        elif mode == 2:
            # 27-bit limbs (typical post-accumulate Poly1305 state)
            m27 = (1 << 27) - 1
            vecs.append((r0 & m27, (r0 >> 27) & m27, r1 & m27, (r1 >> 27) & m27, r2 & m27))
        else:
            # Canonical 26-bit limbs
            vecs.append((r0 & MASK26, (r0 >> 26) & MASK26, r1 & MASK26, (r1 >> 26) & MASK26, r2 & MASK26))
        idx += 1
    return vecs


def generate_p61_vectors(n_total: int = 10_000, seed: int = 0x0061_C0DE) -> list[tuple[int, int]]:
    """Adversarial P_61 = 2^61 - 1 boundary vectors + 10,000+ PRNG vectors."""
    vecs: list[tuple[int, int]] = [
        (0, 0),
        (0, P61_PRIME),
        (1, P61_PRIME),
        (P61_PRIME, 1),
        (P61_PRIME, P61_PRIME),               # (2^61 - 1)^2 -> 0
        (P61_PRIME - 1, P61_PRIME - 1),       # (2^61 - 2)^2 -> 1
        (P61_PRIME - 1, P61_PRIME),           # (2^61 - 2)*(2^61 - 1) -> 0
        (P61_PRIME - 1, 1),                   # 2^61 - 2
        (P61_PRIME - 1, 2),                   # 2^61 - 3
        (1 << 60, 1 << 60),                   # 2^120 mod (2^61-1) = 2^59
        ((1 << 60) - 1, (1 << 60) + 1),       # 2^120 - 1
        (1 << 30, 1 << 31),                   # 2^61 -> 1
        ((1 << 31) - 1, (1 << 30) + 1),       # near 2^61
        (0x1FFF_FFFF_FFFF_FFFE, 0x1FFF_FFFF_FFFF_FFFD),
        (0x1555_5555_5555_5555, 0x0AAA_AAAA_AAAA_AAAA),
    ]
    st = seed & MASK64
    idx = 0
    while len(vecs) < n_total:
        st, r0 = _splitmix64(st)
        st, r1 = _splitmix64(st)
        if (idx & 7) == 0:
            # High-bit near-modulus corners
            a = P61_PRIME - (r0 & 0xFF)
            b = P61_PRIME - (r1 & 0xFF)
            vecs.append((a, b))
        else:
            vecs.append((r0 & P61_PRIME, r1 & P61_PRIME))
        idx += 1
    return vecs


# ---------------------------------------------------------------------------
# Program Builders (Baseline vs CEGIS Candidate Families Across 3 ISAs)
# ---------------------------------------------------------------------------
def _build_chacha20_baseline(isa: str) -> CryptoKernelProgram:
    """Naive unoptimized ChaCha20 quarter-round (software 3-op rotates + redundant copies)."""
    # Regs: 0=a, 1=b, 2=c, 3=d, 4=t0, 5=t1, 6=t2
    insns: list[CryptoInsn] = []

    def add_rot_step(dst_a: int, src_b: int, dst_x: int, rot_k: int) -> None:
        insns.append(CryptoInsn("ADD32", dst_a, dst_a, src_b, asm=f"add32 r{dst_a}, r{dst_a}, r{src_b}"))
        insns.append(CryptoInsn("XOR32", 6, dst_x, dst_a, asm=f"xor32 r6, r{dst_x}, r{dst_a}"))
        insns.append(CryptoInsn("SHL32I", 4, 6, -1, rot_k, asm=f"shl32 r4, r6, #{rot_k}"))
        insns.append(CryptoInsn("SHR32I", 5, 6, -1, 32 - rot_k, asm=f"shr32 r5, r6, #{32 - rot_k}"))
        insns.append(CryptoInsn("OR32", 6, 4, 5, asm="or32 r6, r4, r5"))
        insns.append(CryptoInsn("MOV", dst_x, 6, asm=f"mov r{dst_x}, r6"))

    add_rot_step(0, 1, 3, 16)
    add_rot_step(2, 3, 1, 12)
    add_rot_step(0, 1, 3, 8)
    add_rot_step(2, 3, 1, 7)
    return CryptoKernelProgram(
        primitive="chacha20_qr",
        isa=isa,
        variant="baseline",
        num_regs=7,
        in_regs=(0, 1, 2, 3),
        out_regs=(0, 1, 2, 3),
        secret_in_regs=(0, 1, 2, 3),
        insns=tuple(insns),
    )


def _build_chacha20_candidate(
    isa: str,
    rotations: tuple[int, int, int, int] = (16, 12, 8, 7),
    fused_rot: bool = True,
    variant: str = "superoptimized",
) -> CryptoKernelProgram:
    """CEGIS candidate ChaCha20 quarter-round with fused ROR/ROL & register minimization."""
    insns: list[CryptoInsn] = []
    pairs = ((0, 1, 3, rotations[0]), (2, 3, 1, rotations[1]), (0, 1, 3, rotations[2]), (2, 3, 1, rotations[3]))
    if fused_rot and isa == "AArch64":
        for da, sb, dx, k in pairs:
            ror_k = (32 - k) & 31
            insns.append(CryptoInsn("ADD32", da, da, sb, asm=f"add w{da}, w{da}, w{sb}"))
            insns.append(CryptoInsn("XOR32", dx, dx, da, asm=f"eor w{dx}, w{dx}, w{da}"))
            insns.append(CryptoInsn("ROR32I", dx, dx, -1, ror_k, asm=f"ror w{dx}, w{dx}, #{ror_k}"))
        nregs = 4
    elif fused_rot and isa == "x86_64":
        rnames = ("eax", "ebx", "ecx", "edx")
        for da, sb, dx, k in pairs:
            insns.append(CryptoInsn("ADD32", da, da, sb, asm=f"add {rnames[da]}, {rnames[sb]}"))
            insns.append(CryptoInsn("XOR32", dx, dx, da, asm=f"xor {rnames[dx]}, {rnames[da]}"))
            insns.append(CryptoInsn("ROL32I", dx, dx, -1, k, asm=f"rol {rnames[dx]}, {k}"))
        nregs = 4
    else:
        # RV64IM base: in-place XOR eliminates temporary r6 and redundant MOV -> 20 insns, 6 regs
        for da, sb, dx, k in pairs:
            insns.append(CryptoInsn("ADD32", da, da, sb, asm=f"addw x{10+da}, x{10+da}, x{10+sb}"))
            insns.append(CryptoInsn("XOR32", dx, dx, da, asm=f"xor x{10+dx}, x{10+dx}, x{10+da}"))
            insns.append(CryptoInsn("SHL32I", 4, dx, -1, k, asm=f"slliw t0, x{10+dx}, {k}"))
            insns.append(CryptoInsn("SHR32I", 5, dx, -1, 32 - k, asm=f"srliw t1, x{10+dx}, {32 - k}"))
            insns.append(CryptoInsn("OR32", dx, 4, 5, asm=f"or x{10+dx}, t0, t1"))
        nregs = 6
    return CryptoKernelProgram(
        primitive="chacha20_qr",
        isa=isa,
        variant=variant,
        num_regs=nregs,
        in_regs=(0, 1, 2, 3),
        out_regs=(0, 1, 2, 3),
        secret_in_regs=(0, 1, 2, 3),
        insns=tuple(insns),
    )


def _build_poly1305_program(
    isa: str,
    *,
    use_xor_select: bool = True,
    add_const: int = 5,
    variant: str = "superoptimized",
) -> CryptoKernelProgram:
    """Poly1305 F_{2^130-5} 5x26-bit carry-propagation + constant-time conditional reduction.

    Superoptimized variant exploits the exact algebraic invariant that whenever
    `0 <= H < 2^130` and `H >= 2^130 - 5`, the reduced value `H - (2^130 - 5)`
    lies in `{0, 1, 2, 3, 4}` so upper limbs `g1..g4` are identically zero:
      - Eliminates masking `g1..g3` during carry propagation (only carry bit needed),
      - Replaces 3-op branchless select on `h1..h4` with single `AND h_i, h_i, mask`,
      - Uses 3-op XOR-select on `h0` only, which saves 12 insns & 6 regs.
    """
    insns: list[CryptoInsn] = []

    def emit_carry_step(src_limb: int, dst_limb: int, mult5: bool = False) -> None:
        insns.append(CryptoInsn("SHR64I", 5, src_limb, -1, 26, asm=f"shr r5, r{src_limb}, #26"))
        insns.append(CryptoInsn("ANDI64", src_limb, src_limb, -1, MASK26, asm=f"and r{src_limb}, r{src_limb}, #0x3ffffff"))
        if mult5:
            insns.append(CryptoInsn("MULI64", 5, 5, -1, 5, asm="mul r5, r5, #5"))
        insns.append(CryptoInsn("ADD64", dst_limb, dst_limb, 5, asm=f"add r{dst_limb}, r{dst_limb}, r5"))

    # Pass 1: full 32-bit limb carry wrap (h0 -> h1 -> h2 -> h3 -> h4 -> h0)
    emit_carry_step(0, 1)
    emit_carry_step(1, 2)
    emit_carry_step(2, 3)
    emit_carry_step(3, 4)
    emit_carry_step(4, 0, mult5=True)
    # Pass 2: settle secondary carry ripple so every limb is strictly in [0, 2^26 - 1]
    emit_carry_step(0, 1)
    emit_carry_step(1, 2)
    emit_carry_step(2, 3)
    emit_carry_step(3, 4)
    emit_carry_step(4, 0, mult5=True)

    if use_xor_select:
        # Superoptimized 8-reg schedule:
        # r0..r4 = h0..h4, r5 = carry/scratch, r6 = g0, r7 = mask_keep_h
        insns.append(CryptoInsn("ADDI64", 6, 0, -1, add_const, asm=f"add g0, h0, #{add_const}"))
        insns.append(CryptoInsn("SHR64I", 5, 6, -1, 26, asm="shr c, g0, #26"))
        insns.append(CryptoInsn("ANDI64", 6, 6, -1, MASK26, asm="and g0, g0, #0x3ffffff"))
        for idx in (1, 2, 3):
            insns.append(CryptoInsn("ADD64", 5, idx, 5, asm=f"add c, h{idx}, c"))
            insns.append(CryptoInsn("SHR64I", 5, 5, -1, 26, asm="shr c, c, #26"))
        insns.append(CryptoInsn("ADD64", 5, 4, 5, asm="add g4, h4, c"))
        insns.append(CryptoInsn("SUBI64", 5, 5, -1, 1 << 26, asm="sub g4, g4, #0x4000000"))
        insns.append(CryptoInsn("SAR64I", 7, 5, -1, 63, asm="sar mask, g4, #63"))
        # h0 = g0 ^ ((h0 ^ g0) & mask); h1..h4 = h_i & mask (since g1..g4 == 0 when H >= 2^130 - 5)
        insns.append(CryptoInsn("XOR64", 5, 0, 6, asm="xor t, h0, g0"))
        insns.append(CryptoInsn("AND64", 5, 5, 7, asm="and t, t, mask"))
        insns.append(CryptoInsn("XOR64", 0, 6, 5, asm="xor h0, g0, t"))
        for idx in (1, 2, 3, 4):
            insns.append(CryptoInsn("AND64", idx, idx, 7, asm=f"and h{idx}, h{idx}, mask"))
        nregs = 8
    else:
        # Baseline 14-reg dual-mask schedule computing full g0..g4 limbs
        insns.append(CryptoInsn("ADDI64", 6, 0, -1, add_const, asm=f"add g0, h0, #{add_const}"))
        insns.append(CryptoInsn("SHR64I", 5, 6, -1, 26, asm="shr c, g0, #26"))
        insns.append(CryptoInsn("ANDI64", 6, 6, -1, MASK26, asm="and g0, g0, #0x3ffffff"))
        for idx in (1, 2, 3):
            g_reg = 6 + idx
            insns.append(CryptoInsn("ADD64", g_reg, idx, 5, asm=f"add g{idx}, h{idx}, c"))
            insns.append(CryptoInsn("SHR64I", 5, g_reg, -1, 26, asm=f"shr c, g{idx}, #26"))
            insns.append(CryptoInsn("ANDI64", g_reg, g_reg, -1, MASK26, asm=f"and g{idx}, g{idx}, #0x3ffffff"))
        insns.append(CryptoInsn("ADD64", 10, 4, 5, asm="add g4, h4, c"))
        insns.append(CryptoInsn("SUBI64", 10, 10, -1, 1 << 26, asm="sub g4, g4, #0x4000000"))
        insns.append(CryptoInsn("SAR64I", 11, 10, -1, 63, asm="sar mask, g4, #63"))
        insns.append(CryptoInsn("NOT64", 12, 11, asm="not mask_g, mask"))
        for idx in range(5):
            g_reg = 6 + idx
            insns.append(CryptoInsn("AND64", idx, idx, 11, asm=f"and h{idx}, h{idx}, mask"))
            insns.append(CryptoInsn("AND64", 13, g_reg, 12, asm=f"and t, g{idx}, mask_g"))
            insns.append(CryptoInsn("OR64", idx, idx, 13, asm=f"or h{idx}, h{idx}, t"))
        nregs = 14

    return _load_large_constants(CryptoKernelProgram(
        primitive="poly1305_reduce",
        isa=isa,
        variant=variant,
        num_regs=nregs,
        in_regs=(0, 1, 2, 3, 4),
        out_regs=(0, 1, 2, 3, 4),
        secret_in_regs=(0, 1, 2, 3, 4),
        insns=tuple(insns),
    ))


def _build_p61_program(
    isa: str,
    *,
    superoptimized: bool = True,
    hi_shift: int = 3,
    include_step3: bool = True,
    variant: str = "superoptimized",
) -> CryptoKernelProgram:
    """Carter-Wegman P_61 = 2^61 - 1 branchless 3-step Mersenne fold (a * b) mod (2^61 - 1).

    Registers:
      r0, r1 : inputs a, b (output in r0)
      r2     : lo = (a * b) mod 2^64
      r3     : hi = (a * b) >> 64
      r4..r7 : scratch
    """
    insns: list[CryptoInsn] = [
        CryptoInsn("MUL64", 2, 0, 1, asm="mul lo, a, b"),
        CryptoInsn("MULHU64", 3, 0, 1, asm="mulhu hi, a, b"),
    ]

    # Step 1: extract p0 = lo & P61 and p1 = (lo >> 61) | (hi << 3)
    if superoptimized and isa == "x86_64" and hi_shift == 3:
        # Fused SHRD extracts (hi:lo) >> 61 in 1 instruction (vs 3)
        insns.append(CryptoInsn("SHRD64I", 4, 2, 3, 61, asm="shrd p1, hi, 61"))
    elif superoptimized and isa == "AArch64" and hi_shift == 3:
        # Fused EXTR extracts (hi:lo) >> 61 in 1 instruction (vs 3)
        insns.append(CryptoInsn("EXTR64I", 4, 3, 2, 61, asm="extr p1, hi, lo, #61"))
    else:
        insns.append(CryptoInsn("SHR64I", 4, 2, -1, 61, asm="shr t0, lo, #61"))
        insns.append(CryptoInsn("SHL64I", 5, 3, -1, hi_shift, asm=f"shl t1, hi, #{hi_shift}"))
        insns.append(CryptoInsn("OR64", 4, 4, 5, asm="or p1, t0, t1"))

    insns.append(CryptoInsn("ANDI64", 2, 2, -1, P61_PRIME, asm="and p0, lo, #P61"))
    insns.append(CryptoInsn("ADD64", 2, 2, 4, asm="add s1, p0, p1"))

    # Step 2: fold 62-bit s1 into [0, 2^61]
    insns.append(CryptoInsn("SHR64I", 4, 2, -1, 61, asm="shr c1, s1, #61"))
    insns.append(CryptoInsn("ANDI64", 2, 2, -1, P61_PRIME, asm="and lo2, s1, #P61"))
    insns.append(CryptoInsn("ADD64", 2, 2, 4, asm="add s2, lo2, c1"))

    # Step 3: canonicalize s2 in [0, 2^61] -> [0, 2^61 - 2]
    if not include_step3:
        insns.append(CryptoInsn("MOV", 0, 2, asm="mov out, s2"))
        nregs = 6
    elif superoptimized:
        # CEGIS 4-instruction branchless Mersenne canonicalization:
        # res = (s2 + ((s2 + 1) >> 61)) & P61
        insns.append(CryptoInsn("ADDI64", 4, 2, -1, 1, asm="add t, s2, #1"))
        insns.append(CryptoInsn("SHR64I", 4, 4, -1, 61, asm="shr carry, t, #61"))
        insns.append(CryptoInsn("ADD64", 0, 2, 4, asm="add out, s2, carry"))
        insns.append(CryptoInsn("ANDI64", 0, 0, -1, P61_PRIME, asm="and out, out, #P61"))
        nregs = 6
    else:
        # Baseline constant-time subtraction + mask-select (10 insns for Step 3)
        insns.append(CryptoInsn("MOVI", 5, -1, -1, P61_PRIME, asm="movi p61, #P61"))
        insns.append(CryptoInsn("SUB64", 4, 2, 5, asm="sub diff, s2, p61"))
        insns.append(CryptoInsn("SAR64I", 6, 4, -1, 63, asm="sar mask_keep, diff, #63"))
        insns.append(CryptoInsn("NOT64", 7, 6, asm="not mask_sub, mask_keep"))
        insns.append(CryptoInsn("AND64", 2, 2, 6, asm="and s2, s2, mask_keep"))
        insns.append(CryptoInsn("AND64", 4, 4, 7, asm="and diff, diff, mask_sub"))
        insns.append(CryptoInsn("OR64", 0, 2, 4, asm="or out, s2, diff"))
        nregs = 8

    return _load_large_constants(CryptoKernelProgram(
        primitive="p61_cw_mac_fold",
        isa=isa,
        variant=variant,
        num_regs=nregs,
        in_regs=(0, 1),
        out_regs=(0, ),
        secret_in_regs=(0, 1),
        insns=tuple(insns),
    ))


# ---------------------------------------------------------------------------
# Candidate Selection on Sample Vectors
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CegisVerificationResult:
    ok: bool
    primitive: str
    isa: str
    variant: str
    ct_verdict: ConstantTimeVerdict
    vectors_checked: int
    counterexample: tuple[int, ...] | None
    expected_out: tuple[int, ...] | None
    actual_out: tuple[int, ...] | None


def verify_crypto_program(
    prog: CryptoKernelProgram,
    vectors: Sequence[tuple[int, ...]],
) -> CegisVerificationResult:
    """Check static constant-time safety, and agreement with the reference on `vectors` only."""
    ct = verify_constant_time_program(prog)
    if not ct.ok:
        return CegisVerificationResult(
            ok=False,
            primitive=prog.primitive,
            isa=prog.isa,
            variant=prog.variant,
            ct_verdict=ct,
            vectors_checked=0,
            counterexample=None,
            expected_out=None,
            actual_out=None,
        )
    oracle = REFERENCE_ORACLES[prog.primitive]
    for idx, vec in enumerate(vectors):
        exp = oracle(vec)
        got = execute_crypto_program(prog, vec)
        if got != exp:
            return CegisVerificationResult(
                ok=False,
                primitive=prog.primitive,
                isa=prog.isa,
                variant=prog.variant,
                ct_verdict=ct,
                vectors_checked=idx + 1,
                counterexample=tuple(vec),
                expected_out=exp,
                actual_out=got,
            )
    return CegisVerificationResult(
        ok=True,
        primitive=prog.primitive,
        isa=prog.isa,
        variant=prog.variant,
        ct_verdict=ct,
        vectors_checked=len(vectors),
        counterexample=None,
        expected_out=None,
        actual_out=None,
    )


def _cegis_candidate_pool(primitive: str, isa: str) -> tuple[CryptoKernelProgram, list[CryptoKernelProgram]]:
    """Return (baseline_program, ordered CEGIS candidate pool from shortest to fallback)."""
    if primitive == "chacha20_qr":
        baseline = _build_chacha20_baseline(isa)
        candidates = [
            # Intentionally test a flawed candidate first to exercise genuine CEGIS counterexample refinement
            _build_chacha20_candidate(isa, rotations=(16, 12, 8, 6), fused_rot=True, variant="cegis_trial_bad_rot"),
            _build_chacha20_candidate(isa, rotations=(16, 12, 8, 7), fused_rot=True, variant="superoptimized"),
            baseline,
        ]
        return baseline, candidates
    if primitive == "poly1305_reduce":
        baseline = _build_poly1305_program(isa, use_xor_select=False, add_const=5, variant="baseline")
        candidates = [
            _build_poly1305_program(isa, use_xor_select=True, add_const=4, variant="cegis_trial_bad_mod"),
            _build_poly1305_program(isa, use_xor_select=True, add_const=5, variant="superoptimized"),
            baseline,
        ]
        return baseline, candidates
    if primitive == "p61_cw_mac_fold":
        baseline = _build_p61_program(isa, superoptimized=False, hi_shift=3, include_step3=True, variant="baseline")
        candidates = [
            _build_p61_program(isa, superoptimized=True, hi_shift=3, include_step3=False, variant="cegis_trial_no_step3"),
            _build_p61_program(isa, superoptimized=True, hi_shift=3, include_step3=True, variant="superoptimized"),
            baseline,
        ]
        return baseline, candidates
    raise ValueError(f"Unsupported primitive: {primitive!r}")


def synthesize_cegis_primitive(
    primitive: str,
    isa: str,
    vectors: Sequence[tuple[int, ...]],
) -> dict[str, Any]:
    """Return the shortest hand-written candidate that agrees with the reference on all `vectors`."""
    baseline, candidates = _cegis_candidate_pool(primitive, isa)
    base_res = verify_crypto_program(baseline, vectors[:64])
    if not base_res.ok:
        raise RuntimeError(f"Baseline oracle failed for {primitive}/{isa}")

    oracle = REFERENCE_ORACLES[primitive]
    cegis_active_set: list[tuple[int, ...]] = list(vectors[:16])
    iterations = 0
    rejected_candidates: list[dict[str, Any]] = []
    chosen: CryptoKernelProgram | None = None
    chosen_res: CegisVerificationResult | None = None

    for cand in sorted(candidates, key=lambda p: (p.instruction_count, p.live_register_footprint)):
        iterations += 1
        # Fast filter against accumulated CEGIS counterexample set first
        ct = verify_constant_time_program(cand)
        if not ct.ok:
            rejected_candidates.append({"variant": cand.variant, "reason": "ct_violation", "violations": list(ct.violations)})
            continue
        fast_cex: tuple[int, ...] | None = None
        for v in cegis_active_set:
            if execute_crypto_program(cand, v) != oracle(v):
                fast_cex = v
                break
        if fast_cex is not None:
            rejected_candidates.append({"variant": cand.variant, "reason": "cegis_active_set_cex"})
            continue

        # Compare on all sample vectors
        full_res = verify_crypto_program(cand, vectors)
        if full_res.ok:
            chosen = cand
            chosen_res = full_res
            break
        if full_res.counterexample is not None:
            cegis_active_set.append(full_res.counterexample)
        rejected_candidates.append({"variant": cand.variant, "reason": "full_verifier_cex"})

    if chosen is None or chosen_res is None:
        raise RuntimeError(f"CEGIS failed to synthesize valid program for {primitive}/{isa}")

    base_n = baseline.instruction_count
    opt_n = chosen.instruction_count
    compression_pct = round(100.0 * (base_n - opt_n) / base_n, 2) if base_n > 0 else 0.0
    return {
        "primitive": primitive,
        "isa": isa,
        "variant": chosen.variant,
        "passed_sample_vectors": True,
        "equivalence_proved": False,
        "baseline_insns": base_n,
        "superoptimized_insns": opt_n,
        "insns_saved": base_n - opt_n,
        "compression_pct": compression_pct,
        "baseline_regs": baseline.live_register_footprint,
        "superoptimized_regs": chosen.live_register_footprint,
        "branch_count": chosen_res.ct_verdict.branch_count,
        "secret_memory_accesses": chosen_res.ct_verdict.secret_memory_accesses,
        "var_latency_ops": chosen_res.ct_verdict.var_latency_ops,
        "vectors_checked": chosen_res.vectors_checked,
        "cegis_iterations": iterations,
        "rejected_trials": len(rejected_candidates),
        "program_sha256": chosen.canonical_sha256(),
    }


# ---------------------------------------------------------------------------
# Constructive Cryptographic Mutant Suite (>= 4/4 Killed)
# ---------------------------------------------------------------------------
def build_crypto_mutants() -> list[tuple[str, str, CryptoKernelProgram]]:
    """Construct 5 adversarial cryptographic mutants that MUST ALL be killed."""
    # Mutant 1: Branching timing leak injected into ChaCha20
    clean_cc = _build_chacha20_candidate("AArch64", variant="superoptimized")
    branch_insns = (
        CryptoInsn("CBZ", -1, 0, -1, 4, asm="cbz w0, .leak"),
    ) + clean_cc.insns
    m_branch = CryptoKernelProgram(
        primitive="chacha20_qr",
        isa="AArch64",
        variant="mutant:branching_leak_injection",
        num_regs=clean_cc.num_regs,
        in_regs=clean_cc.in_regs,
        out_regs=clean_cc.out_regs,
        secret_in_regs=clean_cc.secret_in_regs,
        insns=branch_insns,
    )

    # Mutant 2: Wrong Mersenne fold carry shift in P61 (hi << 2 instead of hi << 3)
    m_mersenne = _build_p61_program(
        "RV64IM",
        superoptimized=False,
        hi_shift=2,
        include_step3=True,
        variant="mutant:wrong_mersenne_fold_carry",
    )

    # Mutant 3: 1-bit rotation error in ChaCha20 (ROL 7 -> ROL 6)
    m_rot1 = _build_chacha20_candidate(
        "x86_64",
        rotations=(16, 12, 8, 6),
        fused_rot=True,
        variant="mutant:chacha_1bit_rotation_error",
    )

    # Mutant 4: Off-by-one Poly1305 modulus (2^130 - 4 instead of 2^130 - 5)
    m_poly_off1 = _build_poly1305_program(
        "RV64IM",
        use_xor_select=True,
        add_const=4,
        variant="mutant:poly1305_off_by_one_modulus",
    )

    # Mutant 5: Secret-dependent lookup table memory access in ChaCha20
    mem_insns = (
        CryptoInsn("LDR", 3, 0, -1, 0, asm="ldr w3, [x0]"),
    ) + clean_cc.insns
    m_mem = CryptoKernelProgram(
        primitive="chacha20_qr",
        isa="AArch64",
        variant="mutant:secret_table_lookup_injection",
        num_regs=clean_cc.num_regs,
        in_regs=clean_cc.in_regs,
        out_regs=clean_cc.out_regs,
        secret_in_regs=clean_cc.secret_in_regs,
        insns=mem_insns,
    )

    return [
        ("branching_leak_injection", "chacha20_qr", m_branch),
        ("wrong_mersenne_fold_carry", "p61_cw_mac_fold", m_mersenne),
        ("chacha_1bit_rotation_error", "chacha20_qr", m_rot1),
        ("poly1305_off_by_one_modulus", "poly1305_reduce", m_poly_off1),
        ("secret_table_lookup_injection", "chacha20_qr", m_mem),
    ]


def run_crypto_mutant_suite(
    vectors_by_prim: dict[str, list[tuple[int, ...]]] | None = None,
) -> dict[str, Any]:
    """Run all cryptographic mutants and confirm 100% kill rate."""
    vecs = vectors_by_prim or {
        "chacha20_qr": generate_chacha20_vectors(256),
        "poly1305_reduce": generate_poly1305_vectors(256),
        "p61_cw_mac_fold": generate_p61_vectors(256),
    }
    results: list[dict[str, Any]] = []
    killed = 0
    for mut_id, prim, prog in build_crypto_mutants():
        res = verify_crypto_program(prog, vecs[prim])
        is_killed = not res.ok
        if is_killed:
            killed += 1
        kill_reason = (
            res.ct_verdict.violations[0]
            if not res.ct_verdict.ok
            else f"bitvec_mismatch_at_vector_{res.vectors_checked}"
        )
        results.append(
            {
                "mutant_id": mut_id,
                "primitive": prim,
                "isa": prog.isa,
                "killed": is_killed,
                "reason": kill_reason if is_killed else "SURVIVED",
            }
        )
    return {
        "total": len(results),
        "killed": killed,
        "survived": len(results) - killed,
        "all_killed": killed == len(results),
        "mutants": results,
    }


# ---------------------------------------------------------------------------
# Full Campaign Runner & PPLE v1 Zero-PII Receipt Builder
# ---------------------------------------------------------------------------
def run_cegis_crypto_campaign(
    *,
    vectors_per_primitive: int = 10_000,
) -> dict[str, Any]:
    """Run all 3 primitives x 3 ISAs (9 kernels) + mutant suite + PPLE v1 receipt."""
    if vectors_per_primitive < MIN_VECTORS_PER_PRIMITIVE:
        raise ValueError(f"vectors_per_primitive must be at least {MIN_VECTORS_PER_PRIMITIVE}")
    t0 = time.perf_counter()
    vectors_by_prim: dict[str, list[tuple[int, ...]]] = {
        "chacha20_qr": generate_chacha20_vectors(vectors_per_primitive),
        "poly1305_reduce": generate_poly1305_vectors(vectors_per_primitive),
        "p61_cw_mac_fold": generate_p61_vectors(vectors_per_primitive),
    }

    kernels: list[dict[str, Any]] = []
    episodes: list[PpleEpisode] = []
    cells: list[PpleCell] = []
    now_ms = int(time.time() * 1000)

    ep_idx = 0
    for prim in SUPPORTED_PRIMITIVES:
        for isa in SUPPORTED_ISAS:
            res = synthesize_cegis_primitive(prim, isa, vectors_by_prim[prim])
            kernels.append(res)
            pin_bytes = bytes.fromhex(res["program_sha256"])
            episodes.append(
                PpleEpisode(
                    episode_id=ep_idx + 1,
                    timestamp_ms=now_ms + ep_idx,
                    epoch_id=1,
                    target=f"cegis_crypto/{prim}/{isa}",
                    flags=0x04 | (6 << 4),  # hygiene + layer 6; no proof was checked
                    cu_consumed=0.0,
                    commit_or_pin_sha256=pin_bytes,
                )
            )
            cells.append(
                PpleCell(
                    cell_id=ep_idx,
                    best_episode_idx=ep_idx,
                    fitness_score=float(res["compression_pct"]),
                    novelty_score=1.0,
                    label=f"{prim}:{isa}:{res['superoptimized_insns']}insns",
                    layer_mask=1 << 6,
                    updated_ms=now_ms + ep_idx,
                )
            )
            ep_idx += 1

    mut_report = run_crypto_mutant_suite(vectors_by_prim)
    pple_bytes, chain_tip = encode_pple_v1_index(episodes, cells)
    pple_ok, pple_errs = validate_pple_v1_index_bytes(pple_bytes)
    if not pple_ok:
        raise RuntimeError(f"Generated PPLE v1 index failed validation: {pple_errs}")

    # Verify RFC 8439 official test vector output explicitly
    rfc_expected = (0xEA2A92F4, 0xCB1CF8CE, 0x4581472E, 0x5881C4BB)
    rfc_actual = execute_crypto_program(
        _build_chacha20_candidate("AArch64"),
        (0x11111111, 0x01020304, 0x9B8D6F43, 0x01234567),
    )
    if rfc_actual != rfc_expected:
        raise RuntimeError(f"RFC 8439 test vector mismatch: {rfc_actual!r} != {rfc_expected!r}")

    elapsed_s = round(time.perf_counter() - t0, 3)
    receipt: dict[str, Any] = {
        "schema": SCHEMA_CEGIS_CRYPTO_RECEIPT,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kernel_authority": 0,
        "epistemic_class": "candidate_for_class_a_kernel",
        "ok": all(k["passed_sample_vectors"] for k in kernels) and mut_report["all_killed"] and pple_ok,
        "isas": list(SUPPORTED_ISAS),
        "primitives": list(SUPPORTED_PRIMITIVES),
        "vectors_per_primitive": int(vectors_per_primitive),
        "total_vector_checks": sum(k["vectors_checked"] for k in kernels),
        "rfc8439_quarter_round_verified": True,
        "kernels": kernels,
        "mutant_suite": mut_report,
        "pple_v1": {
            "validated": pple_ok,
            "episode_count": len(episodes),
            "cell_count": len(cells),
            "engine_bin_bytes": len(pple_bytes),
            "engine_bin_sha256": hashlib.sha256(pple_bytes).hexdigest(),
            "chain_tip_sha256": chain_tip,
        },
        "elapsed_s": elapsed_s,
    }
    assert_zero_pii(json.dumps(receipt, sort_keys=True), context="cegis_crypto_receipt")
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pick the shortest constant-time crypto candidate that passes sample vectors (RV64IM / AArch64 / x86_64)"
    )
    parser.add_argument("--vectors", type=int, default=10_000, help=f"Sample vectors per primitive (default 10000, at least {MIN_VECTORS_PER_PRIMITIVE})")
    parser.add_argument("--out", default=None, help="Optional JSON receipt output path")
    args = parser.parse_args(argv)

    if args.vectors < MIN_VECTORS_PER_PRIMITIVE:
        parser.error(f"--vectors must be at least {MIN_VECTORS_PER_PRIMITIVE}")
    receipt = run_cegis_crypto_campaign(vectors_per_primitive=args.vectors)
    payload = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload, encoding="utf-8", newline="\n")
    print(payload)
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
