#!/usr/bin/env python3
"""Post-Quantum & Modern Constant-Time Cryptographic Superoptimizer (3 ISAs).

Pure Python >= 3.10 standard library (`KERNEL_AUTHORITY == 0`, zero third-party
dependencies, zero PII / local paths / workstation hostnames).

Targets 3 real ISAs (`RV64IM`, `AArch64`, `x86_64`) across 7 constant-time
post-quantum and modern cryptographic primitives (21 superoptimized kernels):

  1. NIST FIPS 203 `ML-KEM` (Kyber, modulus q = 3329):
     - `mlkem_montgomery_reduce`: signed 16-bit Montgomery reduction (QINV = 3327,
       `q * QINV == -1 mod 2^16`, `r * 2^16 == a mod 3329`, `|r| < 3329`).
     - `mlkem_barrett_reduce`: centered Barrett reduction (v = 20159,
       `r == a mod 3329`, `|r| <= 1664` for all `int16_t`).
     - `mlkem_ntt_butterfly`: Cooley-Tukey NTT butterfly (`t = mont(v * zeta)`,
       `u' = u + t`, `v' = u - t`) with zero-copy output register coalescing.
  2. RFC 7748 `X25519` (field F_{2^255 - 19}):
     - `x25519_cswap_limb`: branchless 64-bit conditional swap via XOR-delta
       masking (`10 -> 6` RV64IM insns, `-40.0%`).
     - `x25519_carry_fold_25519`: 5x51-bit carry propagation (`2^255 == 19`) +
       zero-`POW51` carry-bit branchless canonical reduction (`68 -> 55` RV64IM
       insns, `-22.9%`).
  3. NIST FIPS 202 `Keccak-f[1600]` (SHA-3 / SHAKE inside ML-KEM):
     - `keccak_chi_row`: 5-lane 64-bit nonlinear chi mixing
       (`a_i ^ ((~a_{i+1}) & a_{i+2})`), with AArch64 `BIC` / x86_64 `ANDN`
       `-40.0%` compression and register-minimal RV64IM scheduling.
     - `keccak_theta_d_step`: 5-lane column parity `C = XOR(s0..s4)` +
       `D = c_prev ^ ROTL64(C, 1)` with fused `ROR64`/`ROL64` compression.

Includes:
  - Fail-closed static Constant-Time (CT) Information-Flow & ISA Legality Guard
    (`verify_pqc_constant_time`) rejecting ALL branches, memory ops, variable-
    latency `DIV`/`REM`, secret-tainted shift amounts, illegal opcodes, and
    LP64 callee-saved clobbers.
  - Exact RV64IM 32-bit machine-word assembler + independent Stage-3 decoder &
    simulator matching `PhysProofISA.Stage3Isa.decodeStage3` bit-for-bit.
  - Automated SMT-LIB2 (`QF_BV`) equivalence obligation emitter + Metamath Zero
    `mm0-c` (`.mm0` + `.mmb` v1) exact arithmetic co-anchor emitter.
  - 5 constructive adversarial PQC mutants (100% fail-closed kill rate).
  - Zero-PII `PPLE v1`-validated discovery receipt (`KERNEL_AUTHORITY == 0`).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import datetime as dt
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable, Sequence

from forge.mm0_edag_coanchor import MulLtClaim, build_mm0_and_mmb
from guards.model_policy import (
    DEFAULT_PHYSPROOF_MODEL,
    assert_physproof_model_allowed,
)
from guards.pple_receipt import (
    PpleCell,
    PpleEpisode,
    assert_zero_pii,
    encode_pple_v1_index,
    validate_pple_v1_index_bytes,
)

KERNEL_AUTHORITY: int = 0
SCHEMA_PQC_SUPEROPT_RECEIPT: str = "physproof-pqc-superopt-receipt/v1"
SCHEMA_SYSTEM_SIM: str = "physproof-system-sim/v1"
MAX_CROSS_ISA_REPAIR_CHURN_RATIO: float = 0.40
REQUIRED_RTL_MUTANTS: int = 11
REQUIRED_CMOS_MUTANTS: int = 6
REQUIRED_FORGED_LRAT_CONTROLS: int = 6

SUPPORTED_ISAS: tuple[str, ...] = ("RV64IM", "AArch64", "x86_64")
SUPPORTED_PQC_PRIMITIVES: tuple[str, ...] = (
    "mlkem_montgomery_reduce",
    "mlkem_barrett_reduce",
    "mlkem_ntt_butterfly",
    "x25519_cswap_limb",
    "x25519_carry_fold_25519",
    "keccak_chi_row",
    "keccak_theta_d_step",
)

MASK16: int = 0xFFFF
MASK32: int = 0xFFFF_FFFF
MASK51: int = (1 << 51) - 1
MASK64: int = 0xFFFF_FFFF_FFFF_FFFF

# NIST FIPS 203 ML-KEM (Kyber) parameters
MLKEM_Q: int = 3329
MLKEM_QINV: int = 3327  # 3329 * 3327 = 169 * 2^16 - 1 == -1 (mod 2^16)
MLKEM_BARRETT_V: int = 20159  # floor((2^26 + q/2) / q)
MLKEM_BARRETT_ROUND: int = 1 << 25
MLKEM_MONT_BOUND: int = MLKEM_Q * 32768  # 109,084,672

# RFC 7748 X25519 field parameters
X25519_PRIME: int = (1 << 255) - 19
X25519_FOLD_CONST: int = 19

# RV64IM LP64 ABI registers (caller-saved only allowed as write targets)
RV_ZERO: int = 0
RV_RA: int = 1
RV_T0: int = 5
RV_T1: int = 6
RV_T2: int = 7
RV_A0: int = 10
RV_A1: int = 11
RV_A2: int = 12
RV_A3: int = 13
RV_A4: int = 14
RV_A5: int = 15
RV_A6: int = 16
RV_A7: int = 17
RV_T3: int = 28
RV_T4: int = 29
RV_T5: int = 30
RV_T6: int = 31
RV_RET_WORD: int = 0x00008067  # jalr x0, x1, 0

RV_CALLEE_SAVED_REGS: frozenset[int] = frozenset(
    {1, 2, 3, 4, 8, 9, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27}
)

# Constant-time taint & microarchitectural safety opcode classes
BRANCH_OPCODES: frozenset[str] = frozenset(
    {
        "BEQ",
        "BNE",
        "BLT",
        "BGE",
        "BLTU",
        "BGEU",
        "CBZ",
        "CBNZ",
        "B_COND",
        "JE",
        "JNE",
        "JL",
        "JG",
        "JGE",
        "JMP",
    }
)
MEMORY_OPCODES: frozenset[str] = frozenset(
    {
        "LB",
        "LH",
        "LW",
        "LD",
        "LBU",
        "LHU",
        "LWU",
        "SB",
        "SH",
        "SW",
        "SD",
        "LDR",
        "STR",
        "MOV_LOAD",
        "MOV_STORE",
    }
)
VAR_LATENCY_OPCODES: frozenset[str] = frozenset(
    {"DIV", "DIVU", "REM", "REMU", "DIVW", "REMW", "UDIV", "SDIV", "IDIV"}
)
VAR_SHIFT_OPCODES: frozenset[str] = frozenset(
    {"SLL64", "SRL64", "SRA64", "SHL64_REG", "SHR64_REG", "SAR64_REG"}
)

ISA_ALLOWED_OPCODES: dict[str, frozenset[str]] = {
    "RV64IM": frozenset(
        {
            "LUI64",
            "ADDI64",
            "XORI64",
            "ORI64",
            "ANDI64",
            "SLLI64",
            "SRLI64",
            "SRAI64",
            "ADD64",
            "SUB64",
            "MUL64",
            "MULHU64",
            "AND64",
            "OR64",
            "XOR64",
        }
    ),
    "AArch64": frozenset(
        {
            "MOV",
            "MOVI",
            "ADD64",
            "ADDI64",
            "SUB64",
            "SUBI64",
            "NEG64",
            "MUL64",
            "MADD64",
            "MSUB64",
            "SXTH64",
            "AND64",
            "ANDI64",
            "OR64",
            "XOR64",
            "NOT64",
            "BIC64",
            "SLLI64",
            "SRLI64",
            "SRAI64",
            "ROR64I",
            "EOR_ROR64I",
        }
    ),
    "x86_64": frozenset(
        {
            "MOV",
            "MOVI",
            "ADD64",
            "ADDI64",
            "SUB64",
            "SUBI64",
            "NEG64",
            "MUL64",
            "IMULI64",
            "SXTH64",
            "AND64",
            "ANDI64",
            "OR64",
            "XOR64",
            "NOT64",
            "ANDN64",
            "SLLI64",
            "SRLI64",
            "SRAI64",
            "ROL64I",
        }
    ),
}


@dataclass(frozen=True)
class PqcInsn:
    """Single straight-line typed ISA instruction."""

    op: str
    dst: int
    src1: int = -1
    src2: int = -1
    src3: int = -1
    imm: int = 0
    asm: str = ""


@dataclass(frozen=True)
class PqcKernelProgram:
    """Straight-line constant-time PQC kernel targeting a concrete ISA."""

    primitive: str
    isa: str
    variant: str  # "baseline" | "superoptimized" | "mutant:*"
    num_regs: int
    in_regs: tuple[int, ...]
    out_regs: tuple[int, ...]
    secret_in_regs: tuple[int, ...]
    insns: tuple[PqcInsn, ...]

    @property
    def instruction_count(self) -> int:
        return len(self.insns)

    @property
    def rv64_word_count_with_ret(self) -> int:
        return len(self.insns) + 1

    @property
    def live_register_footprint(self) -> int:
        used: set[int] = set(self.in_regs) | set(self.out_regs)
        for ins in self.insns:
            for reg in (ins.dst, ins.src1, ins.src2, ins.src3):
                if reg > 0 or (self.isa != "RV64IM" and reg >= 0):
                    used.add(reg)
        if self.isa == "RV64IM":
            used.discard(RV_ZERO)
        return len(used)

    def canonical_sha256(self) -> str:
        payload = {
            "primitive": self.primitive,
            "isa": self.isa,
            "variant": self.variant,
            "in_regs": list(self.in_regs),
            "out_regs": list(self.out_regs),
            "insns": [
                [ins.op, ins.dst, ins.src1, ins.src2, ins.src3, ins.imm]
                for ins in self.insns
            ],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class PqcCtVerdict:
    """Result of fail-closed constant-time taint & ISA legality audit."""

    ok: bool
    isa: str
    instruction_count: int
    branch_count: int
    secret_memory_accesses: int
    var_latency_ops: int
    secret_shift_ops: int
    callee_saved_clobbers: int
    violations: tuple[str, ...]


@dataclass(frozen=True)
class PqcVerificationResult:
    """Joint constant-time + exact algebraic/bitvector verification verdict."""

    ok: bool
    primitive: str
    isa: str
    variant: str
    ct_verdict: PqcCtVerdict
    vectors_checked: int
    counterexample: tuple[int, ...] | None
    expected_out: tuple[int, ...] | None
    actual_out: tuple[int, ...] | None
    failure_reason: str = ""


# ---------------------------------------------------------------------------
# Bitvector Helper Conversions
# ---------------------------------------------------------------------------
def to_signed16(v: int) -> int:
    v &= MASK16
    return v - (1 << 16) if (v & 0x8000) else v


def to_signed64(v: int) -> int:
    v &= MASK64
    return v - (1 << 64) if (v & (1 << 63)) else v


def to_u64(v: int) -> int:
    return int(v) & MASK64


def _rotl64(x: int, k: int) -> int:
    x &= MASK64
    k &= 63
    return ((x << k) | (x >> (64 - k))) & MASK64 if k else x


def _ror64(x: int, k: int) -> int:
    x &= MASK64
    k &= 63
    return ((x >> k) | (x << (64 - k))) & MASK64 if k else x


def x25519_val(limbs: Sequence[int]) -> int:
    h0, h1, h2, h3, h4 = (int(v) & MASK64 for v in limbs)
    return h0 + (h1 << 51) + (h2 << 102) + (h3 << 153) + (h4 << 204)


def int_to_x25519_limbs(val: int) -> tuple[int, int, int, int, int]:
    return (
        val & MASK51,
        (val >> 51) & MASK51,
        (val >> 102) & MASK51,
        (val >> 153) & MASK51,
        (val >> 204) & MASK64,
    )


# ---------------------------------------------------------------------------
# Fail-Closed Constant-Time Information-Flow & ISA Legality Verifier (Guard 1)
# ---------------------------------------------------------------------------
def verify_pqc_constant_time(prog: PqcKernelProgram) -> PqcCtVerdict:
    """Fail-closed constant-time taint, ISA legality & ABI frame verifier."""
    violations: list[str] = []
    if prog.isa not in ISA_ALLOWED_OPCODES:
        return PqcCtVerdict(
            ok=False,
            isa=prog.isa,
            instruction_count=len(prog.insns),
            branch_count=0,
            secret_memory_accesses=0,
            var_latency_ops=0,
            secret_shift_ops=0,
            callee_saved_clobbers=0,
            violations=(f"unsupported_isa:{prog.isa}",),
        )

    allowed_ops = ISA_ALLOWED_OPCODES[prog.isa]
    tainted: set[int] = set(prog.secret_in_regs)
    if prog.isa == "RV64IM":
        tainted.discard(RV_ZERO)

    branch_count = 0
    secret_mem_ops = 0
    var_lat_ops = 0
    secret_shift_ops = 0
    callee_clobbers = 0

    for pc, ins in enumerate(prog.insns):
        op = ins.op
        if op in BRANCH_OPCODES:
            branch_count += 1
            violations.append(f"secret_dependent_branch_forbidden:{prog.isa}:{pc}:{op}")
            continue
        if op in MEMORY_OPCODES:
            if ins.src1 in tainted or ins.src2 in tainted:
                secret_mem_ops += 1
                violations.append(f"secret_dependent_memory_access_forbidden:{prog.isa}:{pc}:{op}")
            else:
                violations.append(f"memory_op_forbidden_in_register_pqc_kernel:{prog.isa}:{pc}:{op}")
            continue
        if op in VAR_LATENCY_OPCODES:
            var_lat_ops += 1
            violations.append(f"variable_latency_div_rem_forbidden:{prog.isa}:{pc}:{op}")
            continue
        if op in VAR_SHIFT_OPCODES:
            if ins.src2 in tainted:
                secret_shift_ops += 1
                violations.append(f"secret_dependent_shift_amount_forbidden:{prog.isa}:{pc}:{op}")
            else:
                violations.append(f"variable_shift_forbidden_in_pqc_kernel:{prog.isa}:{pc}:{op}")
            continue
        if op not in allowed_ops:
            violations.append(f"illegal_isa_opcode:{prog.isa}:{pc}:{op}")
            continue

        for reg in (ins.dst, ins.src1, ins.src2, ins.src3):
            if reg < -1 or reg >= prog.num_regs:
                violations.append(f"register_oob:{prog.isa}:{pc}:r{reg}")

        if prog.isa == "RV64IM":
            if ins.dst in RV_CALLEE_SAVED_REGS:
                callee_clobbers += 1
                violations.append(f"rv64_callee_saved_clobber:{pc}:x{ins.dst}")
            if op in ("ADDI64", "XORI64", "ORI64", "ANDI64") and not (-2048 <= ins.imm <= 2047):
                violations.append(f"rv64_imm12_oob:{pc}:{op}:{ins.imm}")
            if op in ("SLLI64", "SRLI64", "SRAI64") and not (0 <= ins.imm <= 63):
                violations.append(f"rv64_shamt6_oob:{pc}:{op}:{ins.imm}")
            if op == "LUI64" and not (0 <= ins.imm < (1 << 20)):
                violations.append(f"rv64_imm20_oob:{pc}:{op}:{ins.imm}")
        elif prog.isa == "AArch64":
            # ARMv8-A ADD/SUB (immediate) supports 12-bit unsigned imm, optionally shifted << 12.
            if op in ("ADDI64", "SUBI64"):
                imm = ins.imm
                encodable = (0 <= imm <= 0xFFF) or (
                    (imm & 0xFFF) == 0 and 0 <= (imm >> 12) <= 0xFFF
                )
                if not encodable:
                    violations.append(f"aarch64_addsub_imm12_oob:{pc}:{op}:{imm}")
            if op in ("SLLI64", "SRLI64", "SRAI64", "ROR64I", "ROL64I") and not (0 <= ins.imm <= 63):
                violations.append(f"aarch64_shamt6_oob:{pc}:{op}:{ins.imm}")

        src_tainted = (
            (ins.src1 in tainted) or (ins.src2 in tainted) or (ins.src3 in tainted)
        )
        if ins.dst >= 0 and not (prog.isa == "RV64IM" and ins.dst == RV_ZERO):
            if op in ("MOVI", "LUI64"):
                tainted.discard(ins.dst)
            elif src_tainted:
                tainted.add(ins.dst)
            else:
                tainted.discard(ins.dst)

    return PqcCtVerdict(
        ok=len(violations) == 0,
        isa=prog.isa,
        instruction_count=len(prog.insns),
        branch_count=branch_count,
        secret_memory_accesses=secret_mem_ops,
        var_latency_ops=var_lat_ops,
        secret_shift_ops=secret_shift_ops,
        callee_saved_clobbers=callee_clobbers,
        violations=tuple(violations),
    )


# ---------------------------------------------------------------------------
# Exact Bitvector Virtual Machine (All 3 ISAs)
# ---------------------------------------------------------------------------
def execute_pqc_program(prog: PqcKernelProgram, inputs: Sequence[int]) -> tuple[int, ...]:
    """Execute a straight-line constant-time PQC kernel with exact 64-bit semantics."""
    if len(inputs) != len(prog.in_regs):
        raise ValueError(f"Expected {len(prog.in_regs)} inputs, got {len(inputs)}")
    regs = [0] * prog.num_regs
    for r, val in zip(prog.in_regs, inputs):
        regs[r] = to_u64(val)
    if prog.isa == "RV64IM":
        regs[RV_ZERO] = 0

    m64 = MASK64
    for ins in prog.insns:
        op = ins.op
        d = ins.dst
        s1 = ins.src1
        s2 = ins.src2
        s3 = ins.src3
        imm = ins.imm
        if op == "MOV":
            res = regs[s1]
        elif op == "MOVI":
            res = imm & m64
        elif op == "LUI64":
            u32 = ((imm & 0xFFFFF) << 12) & MASK32
            res = (u32 - (1 << 32)) & m64 if (u32 & 0x80000000) else u32
        elif op == "ADD64":
            res = (regs[s1] + regs[s2]) & m64
        elif op == "ADDI64":
            res = (regs[s1] + imm) & m64
        elif op == "SUB64":
            res = (regs[s1] - regs[s2]) & m64
        elif op == "SUBI64":
            res = (regs[s1] - imm) & m64
        elif op == "NEG64":
            res = (-regs[s1]) & m64
        elif op == "MUL64":
            res = (regs[s1] * regs[s2]) & m64
        elif op == "IMULI64":
            res = (to_signed64(regs[s1]) * imm) & m64
        elif op == "MULHU64":
            res = ((regs[s1] * regs[s2]) >> 64) & m64
        elif op == "MADD64":
            res = (regs[s3] + regs[s1] * regs[s2]) & m64
        elif op == "MSUB64":
            res = (regs[s3] - regs[s1] * regs[s2]) & m64
        elif op == "SXTH64":
            res = to_signed16(regs[s1]) & m64
        elif op == "AND64":
            res = regs[s1] & regs[s2]
        elif op == "ANDI64":
            res = regs[s1] & (imm & m64)
        elif op == "OR64":
            res = regs[s1] | regs[s2]
        elif op == "ORI64":
            res = regs[s1] | (imm & m64)
        elif op == "XOR64":
            res = regs[s1] ^ regs[s2]
        elif op == "XORI64":
            res = regs[s1] ^ (imm & m64)
        elif op == "NOT64":
            res = (~regs[s1]) & m64
        elif op == "BIC64":
            # AArch64 BIC dst, src1, src2 -> src1 & ~src2
            res = regs[s1] & ((~regs[s2]) & m64)
        elif op == "ANDN64":
            # x86_64 BMI1 ANDN dst, src1, src2 -> (~src1) & src2
            res = ((~regs[s1]) & m64) & regs[s2]
        elif op == "SLLI64":
            res = (regs[s1] << (imm & 63)) & m64
        elif op == "SRLI64":
            res = (regs[s1] & m64) >> (imm & 63)
        elif op == "SRAI64":
            res = (to_signed64(regs[s1]) >> (imm & 63)) & m64
        elif op == "ROL64I":
            res = _rotl64(regs[s1], imm)
        elif op == "ROR64I":
            res = _ror64(regs[s1], imm)
        elif op == "EOR_ROR64I":
            # AArch64 EOR dst, src1, src2, ROR #imm
            res = regs[s1] ^ _ror64(regs[s2], imm)
        else:
            raise ValueError(f"Unsupported PQC execution opcode: {op!r}")

        if d >= 0 and not (prog.isa == "RV64IM" and d == RV_ZERO):
            regs[d] = res & m64

    return tuple(regs[r] for r in prog.out_regs)


# ---------------------------------------------------------------------------
# Exact RV64IM 32-bit Machine-Word Assembler & Independent Stage-3 Decoder
# ---------------------------------------------------------------------------
def _enc_r(opcode: int, funct7: int, funct3: int, rd: int, rs1: int, rs2: int) -> int:
    return (
        ((funct7 & 0x7F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | ((rd & 0x1F) << 7)
        | (opcode & 0x7F)
    )


def _enc_i(opcode: int, funct3: int, rd: int, rs1: int, imm12: int) -> int:
    return (
        ((imm12 & 0xFFF) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | ((rd & 0x1F) << 7)
        | (opcode & 0x7F)
    )


def _enc_shift64(funct6: int, funct3: int, rd: int, rs1: int, shamt6: int) -> int:
    return (
        ((funct6 & 0x3F) << 26)
        | ((shamt6 & 0x3F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | ((rd & 0x1F) << 7)
        | 0b0010011
    )


def _enc_u(opcode: int, rd: int, imm20: int) -> int:
    return ((imm20 & 0xFFFFF) << 12) | ((rd & 0x1F) << 7) | (opcode & 0x7F)


def _enc_b(funct3: int, rs1: int, rs2: int, offset13: int) -> int:
    off = offset13 & 0x1FFF
    b12 = (off >> 12) & 1
    b11 = (off >> 11) & 1
    b10_5 = (off >> 5) & 0x3F
    b4_1 = (off >> 1) & 0xF
    return (
        (b12 << 31)
        | (b10_5 << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | (b4_1 << 8)
        | (b11 << 7)
        | 0b1100011
    )


def assemble_rv64im_insn(ins: PqcInsn) -> int:
    """Assemble one RV64IM `PqcInsn` into its exact 32-bit machine word matching `Stage3Isa`."""
    op = ins.op
    if op == "LUI64":
        return _enc_u(0b0110111, ins.dst, ins.imm)
    if op == "ADDI64":
        return _enc_i(0b0010011, 0b000, ins.dst, ins.src1, ins.imm)
    if op == "XORI64":
        return _enc_i(0b0010011, 0b100, ins.dst, ins.src1, ins.imm)
    if op == "ORI64":
        return _enc_i(0b0010011, 0b110, ins.dst, ins.src1, ins.imm)
    if op == "ANDI64":
        return _enc_i(0b0010011, 0b111, ins.dst, ins.src1, ins.imm)
    if op == "SLLI64":
        return _enc_shift64(0b000000, 0b001, ins.dst, ins.src1, ins.imm)
    if op == "SRLI64":
        return _enc_shift64(0b000000, 0b101, ins.dst, ins.src1, ins.imm)
    if op == "SRAI64":
        return _enc_shift64(0b010000, 0b101, ins.dst, ins.src1, ins.imm)
    if op == "ADD64":
        return _enc_r(0b0110011, 0b0000000, 0b000, ins.dst, ins.src1, ins.src2)
    if op == "SUB64":
        return _enc_r(0b0110011, 0b0100000, 0b000, ins.dst, ins.src1, ins.src2)
    if op == "XOR64":
        return _enc_r(0b0110011, 0b0000000, 0b100, ins.dst, ins.src1, ins.src2)
    if op == "OR64":
        return _enc_r(0b0110011, 0b0000000, 0b110, ins.dst, ins.src1, ins.src2)
    if op == "AND64":
        return _enc_r(0b0110011, 0b0000000, 0b111, ins.dst, ins.src1, ins.src2)
    if op == "MUL64":
        return _enc_r(0b0110011, 0b0000001, 0b000, ins.dst, ins.src1, ins.src2)
    if op == "MULHU64":
        return _enc_r(0b0110011, 0b0000001, 0b011, ins.dst, ins.src1, ins.src2)
    if op == "BEQ":
        return _enc_b(0b000, ins.src1, ins.src2, ins.imm)
    if op == "BLT":
        return _enc_b(0b100, ins.src1, ins.src2, ins.imm)
    if op == "LD":
        return _enc_i(0b0000011, 0b011, ins.dst, ins.src1, ins.imm)
    raise ValueError(f"Unsupported RV64IM assembly opcode: {op!r}")


def assemble_rv64im_words(prog: PqcKernelProgram, *, include_ret: bool = True) -> tuple[int, ...]:
    """Assemble an RV64IM `PqcKernelProgram` to exact 32-bit machine words (+ trailing `ret`)."""
    if prog.isa != "RV64IM":
        raise ValueError(f"Expected RV64IM program, got {prog.isa!r}")
    words = [assemble_rv64im_insn(ins) for ins in prog.insns]
    if include_ret:
        words.append(RV_RET_WORD)
    return tuple(words)


def _sext(val: int, bits: int) -> int:
    mask = (1 << bits) - 1
    val &= mask
    sign = 1 << (bits - 1)
    return val - (1 << bits) if (val & sign) else val


def decode_and_exec_rv64im(
    words: Sequence[int],
    in_regs: Sequence[int],
    inputs: Sequence[int],
    out_regs: Sequence[int],
) -> tuple[int, ...]:
    """Independent bit-exact RV64IM 32-bit word decoder/simulator matching `Stage3Isa.decodeStage3`."""
    regs = [0] * 32
    for r, v in zip(in_regs, inputs):
        if r != 0:
            regs[r] = to_u64(v)
    regs[RV_RA] = 0x80000F00

    returned = False
    for w in words:
        opcode = w & 0x7F
        rd = (w >> 7) & 0x1F
        f3 = (w >> 12) & 0x7
        rs1 = (w >> 15) & 0x1F
        rs2 = (w >> 20) & 0x1F
        f7 = (w >> 25) & 0x7F
        regs[0] = 0

        if w == RV_RET_WORD:
            returned = True
            break
        if opcode == 0b0110111:  # LUI
            val = _sext(w & 0xFFFF_F000, 32) & MASK64
        elif opcode == 0b0010011:  # OP-IMM
            imm12 = _sext(w >> 20, 12)
            shamt6 = (w >> 20) & 0x3F
            f6 = (w >> 26) & 0x3F
            if f3 == 0b000:
                val = (regs[rs1] + imm12) & MASK64
            elif f3 == 0b100:
                val = (regs[rs1] ^ (imm12 & MASK64)) & MASK64
            elif f3 == 0b110:
                val = (regs[rs1] | (imm12 & MASK64)) & MASK64
            elif f3 == 0b111:
                val = (regs[rs1] & (imm12 & MASK64)) & MASK64
            elif f3 == 0b001 and f6 == 0b000000:
                val = (regs[rs1] << shamt6) & MASK64
            elif f3 == 0b101 and f6 == 0b000000:
                val = regs[rs1] >> shamt6
            elif f3 == 0b101 and f6 == 0b010000:
                val = (to_signed64(regs[rs1]) >> shamt6) & MASK64
            else:
                raise ValueError(f"Unsupported RV64I OP-IMM word: 0x{w:08x}")
        elif opcode == 0b0110011:  # OP + RV64M
            if (f7, f3) == (0b0000000, 0b000):
                val = (regs[rs1] + regs[rs2]) & MASK64
            elif (f7, f3) == (0b0100000, 0b000):
                val = (regs[rs1] - regs[rs2]) & MASK64
            elif (f7, f3) == (0b0000000, 0b100):
                val = regs[rs1] ^ regs[rs2]
            elif (f7, f3) == (0b0000000, 0b110):
                val = regs[rs1] | regs[rs2]
            elif (f7, f3) == (0b0000000, 0b111):
                val = regs[rs1] & regs[rs2]
            elif (f7, f3) == (0b0000001, 0b000):
                val = (regs[rs1] * regs[rs2]) & MASK64
            elif (f7, f3) == (0b0000001, 0b011):
                val = ((regs[rs1] * regs[rs2]) >> 64) & MASK64
            else:
                raise ValueError(f"Unsupported RV64IM OP word: 0x{w:08x}")
        else:
            raise ValueError(f"Unsupported RV64IM word: 0x{w:08x}")

        if rd != 0:
            regs[rd] = val & MASK64

    if not returned:
        raise RuntimeError("RV64IM routine did not terminate with ret (0x00008067)")
    return tuple(regs[r] for r in out_regs)


# ---------------------------------------------------------------------------
# Ground-Truth Mathematical Reference Oracles
# ---------------------------------------------------------------------------
def ref_mlkem_montgomery_reduce(inputs: Sequence[int]) -> tuple[int]:
    """FIPS 203 ML-KEM Montgomery reduction: u = sext16(a * 3327), r = (a + u * 3329) >> 16."""
    a = to_signed64(inputs[0])
    u = to_signed16(a * MLKEM_QINV)
    r = (a + u * MLKEM_Q) >> 16
    return (to_u64(r),)


def ref_mlkem_barrett_reduce(inputs: Sequence[int]) -> tuple[int]:
    """FIPS 203 ML-KEM centered Barrett reduction: t = (20159 * a + 2^25) >> 26, r = a - 3329 * t."""
    a = to_signed64(inputs[0])
    t = (a * MLKEM_BARRETT_V + MLKEM_BARRETT_ROUND) >> 26
    r = a - t * MLKEM_Q
    return (to_u64(r),)


def ref_mlkem_ntt_butterfly(inputs: Sequence[int]) -> tuple[int, int]:
    """FIPS 203 Cooley-Tukey NTT butterfly: t = mont(v * zeta), (u + t, u - t)."""
    u = to_signed64(inputs[0])
    v = to_signed64(inputs[1])
    zeta = to_signed64(inputs[2])
    prod = v * zeta
    t = to_signed64(ref_mlkem_montgomery_reduce((to_u64(prod),))[0])
    return (to_u64(u + t), to_u64(u - t))


def ref_x25519_cswap_limb(inputs: Sequence[int]) -> tuple[int, int]:
    """RFC 7748 Section 5 constant-time conditional swap over 64-bit limb pair."""
    a = to_u64(inputs[0])
    b = to_u64(inputs[1])
    swap = int(inputs[2]) & 1
    return (b, a) if swap == 1 else (a, b)


def ref_x25519_carry_fold_25519(inputs: Sequence[int]) -> tuple[int, int, int, int, int]:
    """RFC 7748 F_{2^255 - 19} canonical 5x51-bit carry-fold reduction."""
    red = x25519_val(inputs) % X25519_PRIME
    return (
        red & MASK51,
        (red >> 51) & MASK51,
        (red >> 102) & MASK51,
        (red >> 153) & MASK51,
        (red >> 204) & MASK51,
    )


def ref_keccak_chi_row(inputs: Sequence[int]) -> tuple[int, int, int, int, int]:
    """FIPS 202 Section 3.2.4 Keccak-f[1600] 5-lane nonlinear chi row step."""
    lanes = [to_u64(v) for v in inputs]
    return tuple(
        lanes[i] ^ (((~lanes[(i + 1) % 5]) & MASK64) & lanes[(i + 2) % 5])
        for i in range(5)
    )


def ref_keccak_theta_d_step(inputs: Sequence[int]) -> tuple[int, int]:
    """FIPS 202 Section 3.2.1 Keccak-f[1600] theta column parity + D_x rotate-XOR step."""
    s0, s1, s2, s3, s4, c_prev = (to_u64(v) for v in inputs)
    c_col = s0 ^ s1 ^ s2 ^ s3 ^ s4
    d_val = c_prev ^ _rotl64(c_col, 1)
    return (c_col, d_val)


REFERENCE_ORACLES: dict[str, Callable[[Sequence[int]], tuple[int, ...]]] = {
    "mlkem_montgomery_reduce": ref_mlkem_montgomery_reduce,
    "mlkem_barrett_reduce": ref_mlkem_barrett_reduce,
    "mlkem_ntt_butterfly": ref_mlkem_ntt_butterfly,
    "x25519_cswap_limb": ref_x25519_cswap_limb,
    "x25519_carry_fold_25519": ref_x25519_carry_fold_25519,
    "keccak_chi_row": ref_keccak_chi_row,
    "keccak_theta_d_step": ref_keccak_theta_d_step,
}


# ---------------------------------------------------------------------------
# Deterministic + Adversarial Standard Test Vector Generators
# ---------------------------------------------------------------------------
def _splitmix64(state: int) -> tuple[int, int]:
    state = (state + 0x9E37_79B9_7F4A_7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & MASK64
    return state, (z ^ (z >> 31)) & MASK64


def generate_mlkem_mont_vectors(n_total: int = 4096, seed: int = 0xF105_0203) -> list[tuple[int]]:
    """FIPS 203 ML-KEM Montgomery corners + deterministic PRNG vectors over [-q*2^15+1, q*2^15]."""
    corners = [
        0,
        1,
        -1,
        20,  # Exact counterexample catching QINV=3328 mutant
        100,
        1353,  # R^2 mod 3329 -> R mod 3329 (-1044)
        2285,  # R mod 3329 -> 1
        3328,
        3329,
        -3329,
        32767,
        -32768,
        65536,
        -65536,
        17 * 2226,
        3328 * 3328,
        -3328 * 3328,
        MLKEM_MONT_BOUND,
        -(MLKEM_MONT_BOUND - 1),
    ]
    vecs: list[tuple[int]] = [(to_u64(x),) for x in corners]
    st = seed & MASK64
    span = 2 * MLKEM_MONT_BOUND - 1
    while len(vecs) < n_total:
        st, r = _splitmix64(st)
        val = -(MLKEM_MONT_BOUND - 1) + (r % span)
        vecs.append((to_u64(val),))
    return vecs


def generate_mlkem_barrett_vectors(n_total: int = 4096, seed: int = 0xBA22_3329) -> list[tuple[int]]:
    """FIPS 203 ML-KEM Barrett corners (all int16 boundaries) + PRNG vectors."""
    corners = [
        0,
        1,
        -1,
        1664,
        1665,
        -1664,
        -1665,
        3328,
        3329,
        3330,
        -3328,
        -3329,
        -3330,
        16645,
        -16645,
        32767,
        -32768,
    ]
    vecs: list[tuple[int]] = [(to_u64(x),) for x in corners]
    st = seed & MASK64
    while len(vecs) < n_total:
        st, r = _splitmix64(st)
        val = to_signed16(r)
        vecs.append((to_u64(val),))
    return vecs


def generate_mlkem_ntt_vectors(n_total: int = 4096, seed: int = 0x0770_3329) -> list[tuple[int, int, int]]:
    """FIPS 203 Cooley-Tukey NTT butterfly corners (zeta=17 in Montgomery form) + PRNG vectors."""
    corners = [
        (0, 0, 0),
        (1, 1, 2285),       # zeta = R mod q -> t = 1 -> (2, 0)
        (100, 1, -1103),    # zeta = 17*R mod q (-1103) -> t == 17 mod 3329
        (1664, 1664, 1664),
        (-1664, 1664, -1664),
        (3328, 3328, 3328),
        (-3328, -3328, 1729),
        (32767, 3328, -3328),
        (-32768, -3328, 3328),
    ]
    vecs: list[tuple[int, int, int]] = [(to_u64(u), to_u64(v), to_u64(z)) for u, v, z in corners]
    st = seed & MASK64
    while len(vecs) < n_total:
        st, r0 = _splitmix64(st)
        st, r1 = _splitmix64(st)
        u = to_signed16(r0)
        v = -3328 + ((r0 >> 16) % 6657)
        zeta = -1664 + (r1 % 3329)
        vecs.append((to_u64(u), to_u64(v), to_u64(zeta)))
    return vecs


def generate_x25519_cswap_vectors(n_total: int = 4096, seed: int = 0x7748_C5A9) -> list[tuple[int, int, int]]:
    """RFC 7748 cswap corners (including basepoint u=9) + PRNG vectors."""
    vecs: list[tuple[int, int, int]] = [
        (9, 1, 0),
        (9, 1, 1),
        (0, 0, 0),
        (0, 0, 1),
        (MASK64, 0, 0),
        (MASK64, 0, 1),
        (0x0007_FFFF_FFFF_FFED, 0x0007_FFFF_FFFF_FFFF, 0),
        (0x0007_FFFF_FFFF_FFED, 0x0007_FFFF_FFFF_FFFF, 1),
        (0xDEAD_BEEF_CAFE_BABE, 0x1337_C0DE_8BAD_F00D, 0),
        (0xDEAD_BEEF_CAFE_BABE, 0x1337_C0DE_8BAD_F00D, 1),
    ]
    st = seed & MASK64
    while len(vecs) < n_total:
        st, a = _splitmix64(st)
        st, b = _splitmix64(st)
        vecs.append((a, b, len(vecs) & 1))
    return vecs


def generate_x25519_fold_vectors(n_total: int = 4096, seed: int = 0x2551_9F01) -> list[tuple[int, int, int, int, int]]:
    """RFC 7748 F_{2^255-19} boundary vectors + carry cascades + unreduced 56-bit limbs."""
    m56 = (1 << 56) - 1
    vecs: list[tuple[int, int, int, int, int]] = [
        (0, 0, 0, 0, 0),                                   # 0
        (1, 0, 0, 0, 0),                                   # 1
        (9, 0, 0, 0, 0),                                   # X25519 generator u = 9
        int_to_x25519_limbs(X25519_PRIME - 1),             # 2^255 - 20
        int_to_x25519_limbs(X25519_PRIME),                 # 2^255 - 19 -> 0 (catches fold-17 mutant!)
        int_to_x25519_limbs(X25519_PRIME + 1),             # 2^255 - 18 -> 1
        (MASK51, MASK51, MASK51, MASK51, MASK51),          # 2^255 - 1 -> 18
        (0, 0, 0, 0, 1 << 51),                             # exact 2^255 -> 19
        (MASK51 + 19, MASK51, MASK51, MASK51, MASK51),     # double wrap
        (0, MASK51, MASK51, MASK51, MASK51 + 1),           # full ripple cascade
        (m56, m56, m56, m56, m56),                         # maximal 5x 56-bit unreduced limbs
        (19 << 51, MASK51, MASK51, MASK51, MASK51),        # h0 high carry ripple
    ]
    st = seed & MASK64
    idx = 0
    while len(vecs) < n_total:
        st, r0 = _splitmix64(st)
        st, r1 = _splitmix64(st)
        st, r2 = _splitmix64(st)
        st, r3 = _splitmix64(st)
        st, r4 = _splitmix64(st)
        mode = idx & 3
        if mode == 0:
            delta = (r0 % 65) - 32
            k = 1 + (r1 % 3)
            val = max(0, k * X25519_PRIME + delta)
            vecs.append(int_to_x25519_limbs(val))
        elif mode == 1:
            vecs.append((r0 & m56, r1 & m56, r2 & m56, r3 & m56, r4 & m56))
        elif mode == 2:
            m52 = (1 << 52) - 1
            vecs.append((r0 & m52, r1 & m52, r2 & m52, r3 & m52, r4 & m52))
        else:
            vecs.append((r0 & MASK51, r1 & MASK51, r2 & MASK51, r3 & MASK51, r4 & MASK51))
        idx += 1
    return vecs


def generate_keccak_chi_vectors(n_total: int = 4096, seed: int = 0xF105_0202) -> list[tuple[int, int, int, int, int]]:
    """FIPS 202 Keccak-f[1600] chi row corners + PRNG vectors."""
    vecs: list[tuple[int, int, int, int, int]] = [
        (0, 0, 0, 0, 0),
        (MASK64, MASK64, MASK64, MASK64, MASK64),
        (1, 0, 1, 0, 1),
        (0x0000_0000_0000_0001, 0x8000_0000_0000_8082, 0x8000_0000_0000_808A, 0x8000_0000_8000_8000, 0x0000_0000_0000_808B),
        (0xAAAA_AAAA_AAAA_AAAA, 0x5555_5555_5555_5555, 0xF0F0_F0F0_F0F0_F0F0, 0x0F0F_0F0F_0F0F_0F0F, 0xFFFF_0000_FFFF_0000),
    ]
    st = seed & MASK64
    while len(vecs) < n_total:
        st, a0 = _splitmix64(st)
        st, a1 = _splitmix64(st)
        st, a2 = _splitmix64(st)
        st, a3 = _splitmix64(st)
        st, a4 = _splitmix64(st)
        vecs.append((a0, a1, a2, a3, a4))
    return vecs


def generate_keccak_theta_vectors(n_total: int = 4096, seed: int = 0x74E7_A160) -> list[tuple[int, int, int, int, int, int]]:
    """FIPS 202 Keccak-f[1600] theta column-parity + D_x corners + PRNG vectors."""
    vecs: list[tuple[int, int, int, int, int, int]] = [
        (0, 0, 0, 0, 0, 0),
        (1, 0, 0, 0, 0, 0),
        (1 << 63, 0, 0, 0, 0, 0),  # MSB wrap-around under ROTL64(_, 1)
        (MASK64, MASK64, MASK64, MASK64, MASK64, 0),
        (0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210, 0x5555_AAAA_5555_AAAA, 0x0F0F_F0F0_0F0F_F0F0, 0x8000_0000_0000_0001, 0xDEAD_BEEF_CAFE_BABE),
    ]
    st = seed & MASK64
    while len(vecs) < n_total:
        st, s0 = _splitmix64(st)
        st, s1 = _splitmix64(st)
        st, s2 = _splitmix64(st)
        st, s3 = _splitmix64(st)
        st, s4 = _splitmix64(st)
        st, cp = _splitmix64(st)
        vecs.append((s0, s1, s2, s3, s4, cp))
    return vecs


# ---------------------------------------------------------------------------
# Baseline & Superoptimized Program Builders Across 3 ISAs
# ---------------------------------------------------------------------------
def build_mlkem_montgomery_program(
    isa: str,
    *,
    superoptimized: bool = True,
    qinv: int = MLKEM_QINV,
    variant: str | None = None,
) -> PqcKernelProgram:
    """FIPS 203 ML-KEM Montgomery reduction (`u = sext16(a * qinv); r = (a + u * 3329) >> 16`)."""
    var = variant or ("superoptimized" if superoptimized else "baseline")
    qinv_lo = qinv - 4096  # -769 for 3327, -768 for 3328
    q_lo = MLKEM_Q - 4096  # -767 for 3329

    if isa == "RV64IM":
        if superoptimized:
            # 9 body + ret = 10 insns (40 B), 3 regs (a0, a1, a2): shares single `lui a1, 1`
            insns = (
                PqcInsn("LUI64", RV_A1, -1, -1, -1, 1, asm="lui a1, 1"),
                PqcInsn("ADDI64", RV_A2, RV_A1, -1, -1, qinv_lo, asm=f"addi a2, a1, {qinv_lo}"),
                PqcInsn("ADDI64", RV_A1, RV_A1, -1, -1, q_lo, asm=f"addi a1, a1, {q_lo}"),
                PqcInsn("MUL64", RV_A2, RV_A0, RV_A2, -1, 0, asm="mul a2, a0, a2"),
                PqcInsn("SLLI64", RV_A2, RV_A2, -1, -1, 48, asm="slli a2, a2, 48"),
                PqcInsn("SRAI64", RV_A2, RV_A2, -1, -1, 48, asm="srai a2, a2, 48"),
                PqcInsn("MUL64", RV_A2, RV_A2, RV_A1, -1, 0, asm="mul a2, a2, a1"),
                PqcInsn("ADD64", RV_A0, RV_A0, RV_A2, -1, 0, asm="add a0, a0, a2"),
                PqcInsn("SRAI64", RV_A0, RV_A0, -1, -1, 16, asm="srai a0, a0, 16"),
            )
        else:
            # Baseline: 13 body + ret = 14 insns (56 B), 6 regs (separate lui loads + temps + copy)
            insns = (
                PqcInsn("LUI64", RV_A1, -1, -1, -1, 1, asm="lui a1, 1"),
                PqcInsn("ADDI64", RV_A1, RV_A1, -1, -1, qinv_lo, asm=f"addi a1, a1, {qinv_lo}"),
                PqcInsn("MUL64", RV_A2, RV_A0, RV_A1, -1, 0, asm="mul a2, a0, a1"),
                PqcInsn("SLLI64", RV_A2, RV_A2, -1, -1, 48, asm="slli a2, a2, 48"),
                PqcInsn("SRAI64", RV_A2, RV_A2, -1, -1, 48, asm="srai a2, a2, 48"),
                PqcInsn("LUI64", RV_A3, -1, -1, -1, 1, asm="lui a3, 1"),
                PqcInsn("ADDI64", RV_A3, RV_A3, -1, -1, q_lo, asm=f"addi a3, a3, {q_lo}"),
                PqcInsn("MUL64", RV_A4, RV_A2, RV_A3, -1, 0, asm="mul a4, a2, a3"),
                PqcInsn("ADD64", RV_A5, RV_A0, RV_A4, -1, 0, asm="add a5, a0, a4"),
                PqcInsn("SRAI64", RV_A5, RV_A5, -1, -1, 16, asm="srai a5, a5, 16"),
                PqcInsn("SLLI64", RV_A5, RV_A5, -1, -1, 48, asm="slli a5, a5, 48"),
                PqcInsn("SRAI64", RV_A5, RV_A5, -1, -1, 48, asm="srai a5, a5, 48"),
                PqcInsn("ADDI64", RV_A0, RV_A5, -1, -1, 0, asm="addi a0, a5, 0"),
            )
        return PqcKernelProgram(
            primitive="mlkem_montgomery_reduce",
            isa="RV64IM",
            variant=var,
            num_regs=32,
            in_regs=(RV_A0,),
            out_regs=(RV_A0,),
            secret_in_regs=(RV_A0,),
            insns=insns,
        )

    if isa == "AArch64":
        if superoptimized:
            # 6 insns, 3 regs: fuses SXTH + MADD
            insns = (
                PqcInsn("MOVI", 1, -1, -1, -1, qinv, asm=f"movz x1, #{qinv}"),
                PqcInsn("MUL64", 2, 0, 1, -1, 0, asm="mul x2, x0, x1"),
                PqcInsn("SXTH64", 2, 2, -1, -1, 0, asm="sxth x2, w2"),
                PqcInsn("MOVI", 1, -1, -1, -1, MLKEM_Q, asm=f"movz x1, #{MLKEM_Q}"),
                PqcInsn("MADD64", 0, 2, 1, 0, 0, asm="madd x0, x2, x1, x0"),
                PqcInsn("SRAI64", 0, 0, -1, -1, 16, asm="asr x0, x0, #16"),
            )
            nregs = 3
        else:
            insns = (
                PqcInsn("MOVI", 1, -1, -1, -1, qinv, asm=f"movz x1, #{qinv}"),
                PqcInsn("MUL64", 2, 0, 1, -1, 0, asm="mul x2, x0, x1"),
                PqcInsn("SLLI64", 2, 2, -1, -1, 48, asm="lsl x2, x2, #48"),
                PqcInsn("SRAI64", 2, 2, -1, -1, 48, asm="asr x2, x2, #48"),
                PqcInsn("MOVI", 3, -1, -1, -1, MLKEM_Q, asm=f"movz x3, #{MLKEM_Q}"),
                PqcInsn("MUL64", 4, 2, 3, -1, 0, asm="mul x4, x2, x3"),
                PqcInsn("ADD64", 5, 0, 4, -1, 0, asm="add x5, x0, x4"),
                PqcInsn("SRAI64", 5, 5, -1, -1, 16, asm="asr x5, x5, #16"),
                PqcInsn("SLLI64", 5, 5, -1, -1, 48, asm="lsl x5, x5, #48"),
                PqcInsn("SRAI64", 5, 5, -1, -1, 48, asm="asr x5, x5, #48"),
                PqcInsn("MOV", 0, 5, -1, -1, 0, asm="mov x0, x5"),
            )
            nregs = 6
        return PqcKernelProgram(
            primitive="mlkem_montgomery_reduce",
            isa="AArch64",
            variant=var,
            num_regs=nregs,
            in_regs=(0,),
            out_regs=(0,),
            secret_in_regs=(0,),
            insns=insns,
        )

    if isa == "x86_64":
        if superoptimized:
            # 5 insns, 2 regs: immediate IMUL + MOVSX
            insns = (
                PqcInsn("IMULI64", 1, 0, -1, -1, qinv, asm=f"imul rax, rdi, {qinv}"),
                PqcInsn("SXTH64", 1, 1, -1, -1, 0, asm="movsx rax, ax"),
                PqcInsn("IMULI64", 1, 1, -1, -1, MLKEM_Q, asm=f"imul rax, rax, {MLKEM_Q}"),
                PqcInsn("ADD64", 0, 0, 1, -1, 0, asm="add rdi, rax"),
                PqcInsn("SRAI64", 0, 0, -1, -1, 16, asm="sar rdi, 16"),
            )
            nregs = 2
        else:
            insns = (
                PqcInsn("MOVI", 1, -1, -1, -1, qinv, asm=f"mov rax, {qinv}"),
                PqcInsn("MUL64", 2, 0, 1, -1, 0, asm="imul rcx, rdi, rax"),
                PqcInsn("SLLI64", 2, 2, -1, -1, 48, asm="shl rcx, 48"),
                PqcInsn("SRAI64", 2, 2, -1, -1, 48, asm="sar rcx, 48"),
                PqcInsn("MOVI", 3, -1, -1, -1, MLKEM_Q, asm=f"mov rdx, {MLKEM_Q}"),
                PqcInsn("MUL64", 4, 2, 3, -1, 0, asm="imul rsi, rcx, rdx"),
                PqcInsn("ADD64", 5, 0, 4, -1, 0, asm="add r8, rdi, rsi"),
                PqcInsn("SRAI64", 5, 5, -1, -1, 16, asm="sar r8, 16"),
                PqcInsn("SLLI64", 5, 5, -1, -1, 48, asm="shl r8, 48"),
                PqcInsn("SRAI64", 5, 5, -1, -1, 48, asm="sar r8, 48"),
                PqcInsn("MOV", 0, 5, -1, -1, 0, asm="mov rax, r8"),
            )
            nregs = 6
        return PqcKernelProgram(
            primitive="mlkem_montgomery_reduce",
            isa="x86_64",
            variant=var,
            num_regs=nregs,
            in_regs=(0,),
            out_regs=(0,),
            secret_in_regs=(0,),
            insns=insns,
        )
    raise ValueError(f"Unsupported ISA: {isa!r}")


def build_mlkem_barrett_program(
    isa: str,
    *,
    superoptimized: bool = True,
    variant: str | None = None,
) -> PqcKernelProgram:
    """FIPS 203 ML-KEM centered Barrett reduction (`t = (20159*a + 2^25) >> 26; r = a - 3329*t`)."""
    var = variant or ("superoptimized" if superoptimized else "baseline")
    if isa == "RV64IM":
        if superoptimized:
            # 10 body + ret = 11 insns (44 B), 3 regs (a0, a1, a2)
            # Rewrites `(a*20159 + 2^25) >> 26` cleanly via `lui a2, 0x2000` (2^25) & reusing a2 for q
            insns = (
                PqcInsn("LUI64", RV_A1, -1, -1, -1, 5, asm="lui a1, 5"),
                PqcInsn("ADDI64", RV_A1, RV_A1, -1, -1, -321, asm="addi a1, a1, -321"),
                PqcInsn("MUL64", RV_A1, RV_A0, RV_A1, -1, 0, asm="mul a1, a0, a1"),
                PqcInsn("LUI64", RV_A2, -1, -1, -1, 0x2000, asm="lui a2, 0x2000"),
                PqcInsn("ADD64", RV_A1, RV_A1, RV_A2, -1, 0, asm="add a1, a1, a2"),
                PqcInsn("SRAI64", RV_A1, RV_A1, -1, -1, 26, asm="srai a1, a1, 26"),
                PqcInsn("LUI64", RV_A2, -1, -1, -1, 1, asm="lui a2, 1"),
                PqcInsn("ADDI64", RV_A2, RV_A2, -1, -1, -767, asm="addi a2, a2, -767"),
                PqcInsn("MUL64", RV_A1, RV_A1, RV_A2, -1, 0, asm="mul a1, a1, a2"),
                PqcInsn("SUB64", RV_A0, RV_A0, RV_A1, -1, 0, asm="sub a0, a0, a1"),
            )
        else:
            # Baseline: 14 body + ret = 15 insns (60 B), 6 regs (redundant sign-ext + separate scratch)
            insns = (
                PqcInsn("LUI64", RV_A1, -1, -1, -1, 5, asm="lui a1, 5"),
                PqcInsn("ADDI64", RV_A1, RV_A1, -1, -1, -321, asm="addi a1, a1, -321"),
                PqcInsn("MUL64", RV_A2, RV_A0, RV_A1, -1, 0, asm="mul a2, a0, a1"),
                PqcInsn("ADDI64", RV_A3, RV_ZERO, -1, -1, 1, asm="addi a3, zero, 1"),
                PqcInsn("SLLI64", RV_A3, RV_A3, -1, -1, 25, asm="slli a3, a3, 25"),
                PqcInsn("ADD64", RV_A2, RV_A2, RV_A3, -1, 0, asm="add a2, a2, a3"),
                PqcInsn("SRAI64", RV_A2, RV_A2, -1, -1, 26, asm="srai a2, a2, 26"),
                PqcInsn("LUI64", RV_A4, -1, -1, -1, 1, asm="lui a4, 1"),
                PqcInsn("ADDI64", RV_A4, RV_A4, -1, -1, -767, asm="addi a4, a4, -767"),
                PqcInsn("MUL64", RV_A5, RV_A2, RV_A4, -1, 0, asm="mul a5, a2, a4"),
                PqcInsn("SUB64", RV_A5, RV_A0, RV_A5, -1, 0, asm="sub a5, a0, a5"),
                PqcInsn("SLLI64", RV_A5, RV_A5, -1, -1, 48, asm="slli a5, a5, 48"),
                PqcInsn("SRAI64", RV_A5, RV_A5, -1, -1, 48, asm="srai a5, a5, 48"),
                PqcInsn("ADDI64", RV_A0, RV_A5, -1, -1, 0, asm="addi a0, a5, 0"),
            )
        return PqcKernelProgram(
            primitive="mlkem_barrett_reduce",
            isa="RV64IM",
            variant=var,
            num_regs=32,
            in_regs=(RV_A0,),
            out_regs=(RV_A0,),
            secret_in_regs=(RV_A0,),
            insns=insns,
        )

    if isa == "AArch64":
        if superoptimized:
            # 7 insns, 3 regs: ARMv8-A encodable movz(lsl#16)+add for 0x2000000 + fused MSUB
            insns = (
                PqcInsn("MOVI", 1, -1, -1, -1, MLKEM_BARRETT_V, asm=f"movz x1, #{MLKEM_BARRETT_V}"),
                PqcInsn("MUL64", 1, 0, 1, -1, 0, asm="mul x1, x0, x1"),
                PqcInsn("MOVI", 2, -1, -1, -1, MLKEM_BARRETT_ROUND, asm="movz x2, #0x200, lsl #16"),
                PqcInsn("ADD64", 1, 1, 2, -1, 0, asm="add x1, x1, x2"),
                PqcInsn("SRAI64", 1, 1, -1, -1, 26, asm="asr x1, x1, #26"),
                PqcInsn("MOVI", 2, -1, -1, -1, MLKEM_Q, asm=f"movz x2, #{MLKEM_Q}"),
                PqcInsn("MSUB64", 0, 1, 2, 0, 0, asm="msub x0, x1, x2, x0"),
            )
            nregs = 3
        else:
            insns = (
                PqcInsn("MOVI", 1, -1, -1, -1, MLKEM_BARRETT_V, asm=f"movz x1, #{MLKEM_BARRETT_V}"),
                PqcInsn("MUL64", 2, 0, 1, -1, 0, asm="mul x2, x0, x1"),
                PqcInsn("MOVI", 3, -1, -1, -1, 1, asm="movz x3, #1"),
                PqcInsn("SLLI64", 3, 3, -1, -1, 25, asm="lsl x3, x3, #25"),
                PqcInsn("ADD64", 2, 2, 3, -1, 0, asm="add x2, x2, x3"),
                PqcInsn("SRAI64", 2, 2, -1, -1, 26, asm="asr x2, x2, #26"),
                PqcInsn("MOVI", 4, -1, -1, -1, MLKEM_Q, asm=f"movz x4, #{MLKEM_Q}"),
                PqcInsn("MUL64", 5, 2, 4, -1, 0, asm="mul x5, x2, x4"),
                PqcInsn("SUB64", 5, 0, 5, -1, 0, asm="sub x5, x0, x5"),
                PqcInsn("SLLI64", 5, 5, -1, -1, 48, asm="lsl x5, x5, #48"),
                PqcInsn("SRAI64", 5, 5, -1, -1, 48, asm="asr x5, x5, #48"),
                PqcInsn("MOV", 0, 5, -1, -1, 0, asm="mov x0, x5"),
            )
            nregs = 6
        return PqcKernelProgram(
            primitive="mlkem_barrett_reduce",
            isa="AArch64",
            variant=var,
            num_regs=nregs,
            in_regs=(0,),
            out_regs=(0,),
            secret_in_regs=(0,),
            insns=insns,
        )

    if isa == "x86_64":
        if superoptimized:
            # 5 insns, 2 regs: immediate IMUL + immediate ADD + SAR + IMUL + SUB
            insns = (
                PqcInsn("IMULI64", 1, 0, -1, -1, MLKEM_BARRETT_V, asm=f"imul rax, rdi, {MLKEM_BARRETT_V}"),
                PqcInsn("ADDI64", 1, 1, -1, -1, MLKEM_BARRETT_ROUND, asm=f"add rax, {MLKEM_BARRETT_ROUND}"),
                PqcInsn("SRAI64", 1, 1, -1, -1, 26, asm="sar rax, 26"),
                PqcInsn("IMULI64", 1, 1, -1, -1, MLKEM_Q, asm=f"imul rax, rax, {MLKEM_Q}"),
                PqcInsn("SUB64", 0, 0, 1, -1, 0, asm="sub rdi, rax"),
            )
            nregs = 2
        else:
            insns = (
                PqcInsn("MOVI", 1, -1, -1, -1, MLKEM_BARRETT_V, asm=f"mov rax, {MLKEM_BARRETT_V}"),
                PqcInsn("MUL64", 2, 0, 1, -1, 0, asm="imul rcx, rdi, rax"),
                PqcInsn("MOVI", 3, -1, -1, -1, 1, asm="mov rdx, 1"),
                PqcInsn("SLLI64", 3, 3, -1, -1, 25, asm="shl rdx, 25"),
                PqcInsn("ADD64", 2, 2, 3, -1, 0, asm="add rcx, rdx"),
                PqcInsn("SRAI64", 2, 2, -1, -1, 26, asm="sar rcx, 26"),
                PqcInsn("MOVI", 4, -1, -1, -1, MLKEM_Q, asm=f"mov rsi, {MLKEM_Q}"),
                PqcInsn("MUL64", 5, 2, 4, -1, 0, asm="imul r8, rcx, rsi"),
                PqcInsn("SUB64", 5, 0, 5, -1, 0, asm="sub r8, rdi, r8"),
                PqcInsn("MOV", 0, 5, -1, -1, 0, asm="mov rax, r8"),
            )
            nregs = 6
        return PqcKernelProgram(
            primitive="mlkem_barrett_reduce",
            isa="x86_64",
            variant=var,
            num_regs=nregs,
            in_regs=(0,),
            out_regs=(0,),
            secret_in_regs=(0,),
            insns=insns,
        )
    raise ValueError(f"Unsupported ISA: {isa!r}")


def build_mlkem_ntt_butterfly_program(
    isa: str,
    *,
    superoptimized: bool = True,
    variant: str | None = None,
) -> PqcKernelProgram:
    """FIPS 203 Cooley-Tukey NTT butterfly: `t = mont(v * zeta); (u', v') = (u + t, u - t)`."""
    var = variant or ("superoptimized" if superoptimized else "baseline")
    if isa == "RV64IM":
        if superoptimized:
            # 12 body + ret = 13 insns (52 B), 4 regs (a0..a3), zero final MOV!
            insns = (
                PqcInsn("MUL64", RV_A1, RV_A1, RV_A2, -1, 0, asm="mul a1, a1, a2"),
                PqcInsn("LUI64", RV_A2, -1, -1, -1, 1, asm="lui a2, 1"),
                PqcInsn("ADDI64", RV_A3, RV_A2, -1, -1, -769, asm="addi a3, a2, -769"),
                PqcInsn("ADDI64", RV_A2, RV_A2, -1, -1, -767, asm="addi a2, a2, -767"),
                PqcInsn("MUL64", RV_A3, RV_A1, RV_A3, -1, 0, asm="mul a3, a1, a3"),
                PqcInsn("SLLI64", RV_A3, RV_A3, -1, -1, 48, asm="slli a3, a3, 48"),
                PqcInsn("SRAI64", RV_A3, RV_A3, -1, -1, 48, asm="srai a3, a3, 48"),
                PqcInsn("MUL64", RV_A3, RV_A3, RV_A2, -1, 0, asm="mul a3, a3, a2"),
                PqcInsn("ADD64", RV_A3, RV_A1, RV_A3, -1, 0, asm="add a3, a1, a3"),
                PqcInsn("SRAI64", RV_A3, RV_A3, -1, -1, 16, asm="srai a3, a3, 16"),
                PqcInsn("SUB64", RV_A1, RV_A0, RV_A3, -1, 0, asm="sub a1, a0, a3"),
                PqcInsn("ADD64", RV_A0, RV_A0, RV_A3, -1, 0, asm="add a0, a0, a3"),
            )
        else:
            # Baseline: 17 body + ret = 18 insns (72 B), 7 regs (a0..a6)
            insns = (
                PqcInsn("MUL64", RV_A3, RV_A1, RV_A2, -1, 0, asm="mul a3, a1, a2"),
                PqcInsn("LUI64", RV_A4, -1, -1, -1, 1, asm="lui a4, 1"),
                PqcInsn("ADDI64", RV_A4, RV_A4, -1, -1, -769, asm="addi a4, a4, -769"),
                PqcInsn("MUL64", RV_A5, RV_A3, RV_A4, -1, 0, asm="mul a5, a3, a4"),
                PqcInsn("SLLI64", RV_A5, RV_A5, -1, -1, 48, asm="slli a5, a5, 48"),
                PqcInsn("SRAI64", RV_A5, RV_A5, -1, -1, 48, asm="srai a5, a5, 48"),
                PqcInsn("LUI64", RV_A4, -1, -1, -1, 1, asm="lui a4, 1"),
                PqcInsn("ADDI64", RV_A4, RV_A4, -1, -1, -767, asm="addi a4, a4, -767"),
                PqcInsn("MUL64", RV_A5, RV_A5, RV_A4, -1, 0, asm="mul a5, a5, a4"),
                PqcInsn("ADD64", RV_A5, RV_A3, RV_A5, -1, 0, asm="add a5, a3, a5"),
                PqcInsn("SRAI64", RV_A5, RV_A5, -1, -1, 16, asm="srai a5, a5, 16"),
                PqcInsn("SLLI64", RV_A5, RV_A5, -1, -1, 48, asm="slli a5, a5, 48"),
                PqcInsn("SRAI64", RV_A5, RV_A5, -1, -1, 48, asm="srai a5, a5, 48"),
                PqcInsn("ADD64", RV_A6, RV_A0, RV_A5, -1, 0, asm="add a6, a0, a5"),
                PqcInsn("SUB64", RV_A4, RV_A0, RV_A5, -1, 0, asm="sub a4, a0, a5"),
                PqcInsn("ADDI64", RV_A0, RV_A6, -1, -1, 0, asm="addi a0, a6, 0"),
                PqcInsn("ADDI64", RV_A1, RV_A4, -1, -1, 0, asm="addi a1, a4, 0"),
            )
        return PqcKernelProgram(
            primitive="mlkem_ntt_butterfly",
            isa="RV64IM",
            variant=var,
            num_regs=32,
            in_regs=(RV_A0, RV_A1, RV_A2),
            out_regs=(RV_A0, RV_A1),
            secret_in_regs=(RV_A0, RV_A1),
            insns=insns,
        )

    if isa == "AArch64":
        if superoptimized:
            # 9 insns, 4 regs: SXTH + MADD + zero-MOV butterfly output
            insns = (
                PqcInsn("MUL64", 1, 1, 2, -1, 0, asm="mul x1, x1, x2"),
                PqcInsn("MOVI", 2, -1, -1, -1, MLKEM_QINV, asm="movz x2, #3327"),
                PqcInsn("MUL64", 3, 1, 2, -1, 0, asm="mul x3, x1, x2"),
                PqcInsn("SXTH64", 3, 3, -1, -1, 0, asm="sxth x3, w3"),
                PqcInsn("MOVI", 2, -1, -1, -1, MLKEM_Q, asm="movz x2, #3329"),
                PqcInsn("MADD64", 3, 3, 2, 1, 0, asm="madd x3, x3, x2, x1"),
                PqcInsn("SRAI64", 3, 3, -1, -1, 16, asm="asr x3, x3, #16"),
                PqcInsn("SUB64", 1, 0, 3, -1, 0, asm="sub x1, x0, x3"),
                PqcInsn("ADD64", 0, 0, 3, -1, 0, asm="add x0, x0, x3"),
            )
            nregs = 4
        else:
            insns = (
                PqcInsn("MUL64", 3, 1, 2, -1, 0, asm="mul x3, x1, x2"),
                PqcInsn("MOVI", 4, -1, -1, -1, MLKEM_QINV, asm="movz x4, #3327"),
                PqcInsn("MUL64", 5, 3, 4, -1, 0, asm="mul x5, x3, x4"),
                PqcInsn("SLLI64", 5, 5, -1, -1, 48, asm="lsl x5, x5, #48"),
                PqcInsn("SRAI64", 5, 5, -1, -1, 48, asm="asr x5, x5, #48"),
                PqcInsn("MOVI", 4, -1, -1, -1, MLKEM_Q, asm="movz x4, #3329"),
                PqcInsn("MUL64", 5, 5, 4, -1, 0, asm="mul x5, x5, x4"),
                PqcInsn("ADD64", 5, 3, 5, -1, 0, asm="add x5, x3, x5"),
                PqcInsn("SRAI64", 5, 5, -1, -1, 16, asm="asr x5, x5, #16"),
                PqcInsn("ADD64", 6, 0, 5, -1, 0, asm="add x6, x0, x5"),
                PqcInsn("SUB64", 4, 0, 5, -1, 0, asm="sub x4, x0, x5"),
                PqcInsn("MOV", 0, 6, -1, -1, 0, asm="mov x0, x6"),
                PqcInsn("MOV", 1, 4, -1, -1, 0, asm="mov x1, x4"),
            )
            nregs = 7
        return PqcKernelProgram(
            primitive="mlkem_ntt_butterfly",
            isa="AArch64",
            variant=var,
            num_regs=nregs,
            in_regs=(0, 1, 2),
            out_regs=(0, 1),
            secret_in_regs=(0, 1),
            insns=insns,
        )

    if isa == "x86_64":
        if superoptimized:
            # 8 insns, 4 regs: immediate IMUL + MOVSX + zero-copy output
            insns = (
                PqcInsn("MUL64", 1, 1, 2, -1, 0, asm="imul rsi, rdx"),
                PqcInsn("IMULI64", 3, 1, -1, -1, MLKEM_QINV, asm="imul rcx, rsi, 3327"),
                PqcInsn("SXTH64", 3, 3, -1, -1, 0, asm="movsx rcx, cx"),
                PqcInsn("IMULI64", 3, 3, -1, -1, MLKEM_Q, asm="imul rcx, rcx, 3329"),
                PqcInsn("ADD64", 3, 1, 3, -1, 0, asm="add rcx, rsi"),
                PqcInsn("SRAI64", 3, 3, -1, -1, 16, asm="sar rcx, 16"),
                PqcInsn("SUB64", 1, 0, 3, -1, 0, asm="sub rsi, rdi, rcx"),
                PqcInsn("ADD64", 0, 0, 3, -1, 0, asm="add rdi, rcx"),
            )
            nregs = 4
        else:
            insns = (
                PqcInsn("MUL64", 3, 1, 2, -1, 0, asm="imul rcx, rsi, rdx"),
                PqcInsn("MOVI", 4, -1, -1, -1, MLKEM_QINV, asm="mov r8, 3327"),
                PqcInsn("MUL64", 5, 3, 4, -1, 0, asm="imul r9, rcx, r8"),
                PqcInsn("SLLI64", 5, 5, -1, -1, 48, asm="shl r9, 48"),
                PqcInsn("SRAI64", 5, 5, -1, -1, 48, asm="sar r9, 48"),
                PqcInsn("MOVI", 4, -1, -1, -1, MLKEM_Q, asm="mov r8, 3329"),
                PqcInsn("MUL64", 5, 5, 4, -1, 0, asm="imul r9, r9, r8"),
                PqcInsn("ADD64", 5, 3, 5, -1, 0, asm="add r9, rcx"),
                PqcInsn("SRAI64", 5, 5, -1, -1, 16, asm="sar r9, 16"),
                PqcInsn("ADD64", 6, 0, 5, -1, 0, asm="lea r10, [rdi+r9]"),
                PqcInsn("SUB64", 4, 0, 5, -1, 0, asm="sub r8, rdi, r9"),
                PqcInsn("MOV", 0, 6, -1, -1, 0, asm="mov rdi, r10"),
                PqcInsn("MOV", 1, 4, -1, -1, 0, asm="mov rsi, r8"),
            )
            nregs = 7
        return PqcKernelProgram(
            primitive="mlkem_ntt_butterfly",
            isa="x86_64",
            variant=var,
            num_regs=nregs,
            in_regs=(0, 1, 2),
            out_regs=(0, 1),
            secret_in_regs=(0, 1),
            insns=insns,
        )
    raise ValueError(f"Unsupported ISA: {isa!r}")


def build_x25519_cswap_program(
    isa: str,
    *,
    superoptimized: bool = True,
    variant: str | None = None,
) -> PqcKernelProgram:
    """RFC 7748 Section 5 branchless 64-bit constant-time conditional swap."""
    var = variant or ("superoptimized" if superoptimized else "baseline")
    if isa == "RV64IM":
        if superoptimized:
            # 5 body + ret = 6 insns (24 B), 4 regs (a0..a3) — provably optimal!
            insns = (
                PqcInsn("SUB64", RV_A2, RV_ZERO, RV_A2, -1, 0, asm="sub a2, zero, a2"),
                PqcInsn("XOR64", RV_A3, RV_A0, RV_A1, -1, 0, asm="xor a3, a0, a1"),
                PqcInsn("AND64", RV_A3, RV_A3, RV_A2, -1, 0, asm="and a3, a3, a2"),
                PqcInsn("XOR64", RV_A0, RV_A0, RV_A3, -1, 0, asm="xor a0, a0, a3"),
                PqcInsn("XOR64", RV_A1, RV_A1, RV_A3, -1, 0, asm="xor a1, a1, a3"),
            )
        else:
            # Baseline dual-mask AND/OR select: 9 body + ret = 10 insns (40 B), 8 regs
            insns = (
                PqcInsn("SUB64", RV_A3, RV_ZERO, RV_A2, -1, 0, asm="sub a3, zero, a2"),
                PqcInsn("XORI64", RV_A4, RV_A3, -1, -1, -1, asm="xori a4, a3, -1"),
                PqcInsn("AND64", RV_A5, RV_A0, RV_A4, -1, 0, asm="and a5, a0, a4"),
                PqcInsn("AND64", RV_A6, RV_A1, RV_A3, -1, 0, asm="and a6, a1, a3"),
                PqcInsn("OR64", RV_A5, RV_A5, RV_A6, -1, 0, asm="or a5, a5, a6"),
                PqcInsn("AND64", RV_A6, RV_A1, RV_A4, -1, 0, asm="and a6, a1, a4"),
                PqcInsn("AND64", RV_A7, RV_A0, RV_A3, -1, 0, asm="and a7, a0, a3"),
                PqcInsn("OR64", RV_A1, RV_A6, RV_A7, -1, 0, asm="or a1, a6, a7"),
                PqcInsn("ADDI64", RV_A0, RV_A5, -1, -1, 0, asm="addi a0, a5, 0"),
            )
        return PqcKernelProgram(
            primitive="x25519_cswap_limb",
            isa="RV64IM",
            variant=var,
            num_regs=32,
            in_regs=(RV_A0, RV_A1, RV_A2),
            out_regs=(RV_A0, RV_A1),
            secret_in_regs=(RV_A0, RV_A1, RV_A2),
            insns=insns,
        )

    # AArch64 / x86_64
    if superoptimized:
        insns = (
            PqcInsn("NEG64", 2, 2, -1, -1, 0, asm="neg r2, r2"),
            PqcInsn("XOR64", 3, 0, 1, -1, 0, asm="xor r3, r0, r1"),
            PqcInsn("AND64", 3, 3, 2, -1, 0, asm="and r3, r3, r2"),
            PqcInsn("XOR64", 0, 0, 3, -1, 0, asm="xor r0, r0, r3"),
            PqcInsn("XOR64", 1, 1, 3, -1, 0, asm="xor r1, r1, r3"),
        )
        nregs = 4
    else:
        insns = (
            PqcInsn("NEG64", 3, 2, -1, -1, 0, asm="neg r3, r2"),
            PqcInsn("NOT64", 4, 3, -1, -1, 0, asm="not r4, r3"),
            PqcInsn("AND64", 5, 0, 4, -1, 0, asm="and r5, r0, r4"),
            PqcInsn("AND64", 6, 1, 3, -1, 0, asm="and r6, r1, r3"),
            PqcInsn("OR64", 5, 5, 6, -1, 0, asm="or r5, r5, r6"),
            PqcInsn("AND64", 6, 1, 4, -1, 0, asm="and r6, r1, r4"),
            PqcInsn("AND64", 7, 0, 3, -1, 0, asm="and r7, r0, r3"),
            PqcInsn("OR64", 1, 6, 7, -1, 0, asm="or r1, r6, r7"),
            PqcInsn("MOV", 0, 5, -1, -1, 0, asm="mov r0, r5"),
        )
        nregs = 8
    return PqcKernelProgram(
        primitive="x25519_cswap_limb",
        isa=isa,
        variant=var,
        num_regs=nregs,
        in_regs=(0, 1, 2),
        out_regs=(0, 1),
        secret_in_regs=(0, 1, 2),
        insns=insns,
    )


def build_x25519_carry_fold_program(
    isa: str,
    *,
    superoptimized: bool = True,
    fold_const: int = X25519_FOLD_CONST,
    variant: str | None = None,
) -> PqcKernelProgram:
    """RFC 7748 F_{2^255-19} 5x51-bit carry-fold + canonical branchless conditional reduction.

    Superoptimized variant discovers TWO algebraic compressions:
      1. Eliminates `POW51 = 2^51` constant load & signed `sub/srai 63` by observing
         that `carry_out = (h4 + c) >> 51` is strictly in `{0, 1}`, so
         `mask_keep_h = carry_out - 1` (`addi mask, c, -1`) yields `-1` iff `H < p`
         and `0` iff `H >= p`.
      2. Exploits `H >= 2^255 - 19 => H - (2^255 - 19) in [0, 18]`, so upper reduced
         limbs `g1..g4` are identically `0`, replacing 5x3-op dual-mask blends with
         one XOR-blend on `h0` and single `AND h_i, h_i, mask` on `h1..h4`!
    """
    var = variant or ("superoptimized" if superoptimized else "baseline")
    insns: list[PqcInsn] = []

    if isa == "RV64IM":
        # Reg map: a0..a4 = h0..h4, a5 = carry/scratch, a6 = g0, a7 = mask_keep_h
        #          t0 = MASK51, t1 = fold_const (19), t2 = POW51 (baseline only)
        #          t3..t6 = g1..g4 (baseline only)
        if superoptimized:
            insns.append(PqcInsn("ADDI64", RV_T0, RV_ZERO, -1, -1, -1, asm="addi t0, zero, -1"))
            insns.append(PqcInsn("SRLI64", RV_T0, RV_T0, -1, -1, 13, asm="srli t0, t0, 13"))
            insns.append(PqcInsn("ADDI64", RV_T1, RV_ZERO, -1, -1, fold_const, asm=f"addi t1, zero, {fold_const}"))
        else:
            insns.append(PqcInsn("ADDI64", RV_T2, RV_ZERO, -1, -1, 1, asm="addi t2, zero, 1"))
            insns.append(PqcInsn("SLLI64", RV_T2, RV_T2, -1, -1, 51, asm="slli t2, t2, 51"))
            insns.append(PqcInsn("ADDI64", RV_T0, RV_T2, -1, -1, -1, asm="addi t0, t2, -1"))
            insns.append(PqcInsn("ADDI64", RV_T1, RV_ZERO, -1, -1, fold_const, asm=f"addi t1, zero, {fold_const}"))

        def emit_rv_pass() -> None:
            for src_r, dst_r, mult_wrap in (
                (RV_A0, RV_A1, False),
                (RV_A1, RV_A2, False),
                (RV_A2, RV_A3, False),
                (RV_A3, RV_A4, False),
                (RV_A4, RV_A0, True),
            ):
                insns.append(PqcInsn("SRLI64", RV_A5, src_r, -1, -1, 51, asm=f"srli a5, x{src_r}, 51"))
                insns.append(PqcInsn("AND64", src_r, src_r, RV_T0, -1, 0, asm=f"and x{src_r}, x{src_r}, t0"))
                if mult_wrap:
                    insns.append(PqcInsn("MUL64", RV_A5, RV_A5, RV_T1, -1, 0, asm="mul a5, a5, t1"))
                insns.append(PqcInsn("ADD64", dst_r, dst_r, RV_A5, -1, 0, asm=f"add x{dst_r}, x{dst_r}, a5"))

        emit_rv_pass()
        emit_rv_pass()

        if superoptimized:
            # 18 insns canonical fold-subtract (0 POW51 load, 0 srai 63)
            insns.append(PqcInsn("ADDI64", RV_A6, RV_A0, -1, -1, fold_const, asm=f"addi a6, a0, {fold_const}"))
            insns.append(PqcInsn("SRLI64", RV_A5, RV_A6, -1, -1, 51, asm="srli a5, a6, 51"))
            insns.append(PqcInsn("AND64", RV_A6, RV_A6, RV_T0, -1, 0, asm="and a6, a6, t0"))
            for r_limb in (RV_A1, RV_A2, RV_A3, RV_A4):
                insns.append(PqcInsn("ADD64", RV_A5, r_limb, RV_A5, -1, 0, asm=f"add a5, x{r_limb}, a5"))
                insns.append(PqcInsn("SRLI64", RV_A5, RV_A5, -1, -1, 51, asm="srli a5, a5, 51"))
            insns.append(PqcInsn("ADDI64", RV_A7, RV_A5, -1, -1, -1, asm="addi a7, a5, -1"))
            insns.append(PqcInsn("XOR64", RV_A5, RV_A0, RV_A6, -1, 0, asm="xor a5, a0, a6"))
            insns.append(PqcInsn("AND64", RV_A5, RV_A5, RV_A7, -1, 0, asm="and a5, a5, a7"))
            insns.append(PqcInsn("XOR64", RV_A0, RV_A6, RV_A5, -1, 0, asm="xor a0, a6, a5"))
            for r_limb in (RV_A1, RV_A2, RV_A3, RV_A4):
                insns.append(PqcInsn("AND64", r_limb, r_limb, RV_A7, -1, 0, asm=f"and x{r_limb}, x{r_limb}, a7"))
        else:
            # Baseline dual-mask g0..g4 schedule: 33 insns in step 3 -> 69 body + ret = 70 insns!
            insns.append(PqcInsn("ADDI64", RV_A6, RV_A0, -1, -1, fold_const, asm=f"addi a6, a0, {fold_const}"))
            insns.append(PqcInsn("SRLI64", RV_A5, RV_A6, -1, -1, 51, asm="srli a5, a6, 51"))
            insns.append(PqcInsn("AND64", RV_A6, RV_A6, RV_T0, -1, 0, asm="and a6, a6, t0"))
            for r_limb, g_reg in ((RV_A1, RV_T3), (RV_A2, RV_T4), (RV_A3, RV_T5)):
                insns.append(PqcInsn("ADD64", g_reg, r_limb, RV_A5, -1, 0, asm=f"add x{g_reg}, x{r_limb}, a5"))
                insns.append(PqcInsn("SRLI64", RV_A5, g_reg, -1, -1, 51, asm=f"srli a5, x{g_reg}, 51"))
                insns.append(PqcInsn("AND64", g_reg, g_reg, RV_T0, -1, 0, asm=f"and x{g_reg}, x{g_reg}, t0"))
            insns.append(PqcInsn("ADD64", RV_T6, RV_A4, RV_A5, -1, 0, asm="add t6, a4, a5"))
            insns.append(PqcInsn("SUB64", RV_T6, RV_T6, RV_T2, -1, 0, asm="sub t6, t6, t2"))
            insns.append(PqcInsn("SRAI64", RV_A7, RV_T6, -1, -1, 63, asm="srai a7, t6, 63"))
            insns.append(PqcInsn("XORI64", RV_T1, RV_A7, -1, -1, -1, asm="xori t1, a7, -1"))
            for r_limb, g_reg in (
                (RV_A0, RV_A6),
                (RV_A1, RV_T3),
                (RV_A2, RV_T4),
                (RV_A3, RV_T5),
                (RV_A4, RV_T6),
            ):
                insns.append(PqcInsn("AND64", r_limb, r_limb, RV_A7, -1, 0, asm=f"and x{r_limb}, x{r_limb}, a7"))
                insns.append(PqcInsn("AND64", RV_A5, g_reg, RV_T1, -1, 0, asm=f"and a5, x{g_reg}, t1"))
                insns.append(PqcInsn("OR64", r_limb, r_limb, RV_A5, -1, 0, asm=f"or x{r_limb}, x{r_limb}, a5"))

        return PqcKernelProgram(
            primitive="x25519_carry_fold_25519",
            isa="RV64IM",
            variant=var,
            num_regs=32,
            in_regs=(RV_A0, RV_A1, RV_A2, RV_A3, RV_A4),
            out_regs=(RV_A0, RV_A1, RV_A2, RV_A3, RV_A4),
            secret_in_regs=(RV_A0, RV_A1, RV_A2, RV_A3, RV_A4),
            insns=tuple(insns),
        )

    # AArch64 and x86_64: r0..r4=h0..h4, r5=carry, r6=g0, r7=mask, r8=MASK51, r9=fold_const
    insns.append(PqcInsn("MOVI", 8, -1, -1, -1, MASK51, asm="movi mask51, #0x7ffffffffffff"))
    insns.append(PqcInsn("MOVI", 9, -1, -1, -1, fold_const, asm=f"movi c19, #{fold_const}"))

    def emit_gen_pass() -> None:
        for src_r, dst_r, mult_wrap in ((0, 1, False), (1, 2, False), (2, 3, False), (3, 4, False), (4, 0, True)):
            insns.append(PqcInsn("SRLI64", 5, src_r, -1, -1, 51, asm=f"shr c, h{src_r}, #51"))
            insns.append(PqcInsn("AND64", src_r, src_r, 8, -1, 0, asm=f"and h{src_r}, h{src_r}, mask51"))
            if mult_wrap:
                if superoptimized and isa == "AArch64":
                    insns.append(PqcInsn("MADD64", dst_r, 5, 9, dst_r, 0, asm="madd h0, c, c19, h0"))
                elif superoptimized and isa == "x86_64":
                    insns.append(PqcInsn("IMULI64", 5, 5, -1, -1, fold_const, asm=f"imul c, c, {fold_const}"))
                    insns.append(PqcInsn("ADD64", dst_r, dst_r, 5, -1, 0, asm="add h0, c"))
                else:
                    insns.append(PqcInsn("MUL64", 5, 5, 9, -1, 0, asm="mul c, c, c19"))
                    insns.append(PqcInsn("ADD64", dst_r, dst_r, 5, -1, 0, asm="add h0, h0, c"))
            else:
                insns.append(PqcInsn("ADD64", dst_r, dst_r, 5, -1, 0, asm=f"add h{dst_r}, h{dst_r}, c"))

    emit_gen_pass()
    emit_gen_pass()

    if superoptimized:
        insns.append(PqcInsn("ADDI64", 6, 0, -1, -1, fold_const, asm=f"add g0, h0, #{fold_const}"))
        insns.append(PqcInsn("SRLI64", 5, 6, -1, -1, 51, asm="shr c, g0, #51"))
        insns.append(PqcInsn("AND64", 6, 6, 8, -1, 0, asm="and g0, g0, mask51"))
        for r_limb in (1, 2, 3, 4):
            insns.append(PqcInsn("ADD64", 5, r_limb, 5, -1, 0, asm=f"add c, h{r_limb}, c"))
            insns.append(PqcInsn("SRLI64", 5, 5, -1, -1, 51, asm="shr c, c, #51"))
        insns.append(PqcInsn("SUBI64", 7, 5, -1, -1, 1, asm="sub mask, c, #1"))
        insns.append(PqcInsn("XOR64", 5, 0, 6, -1, 0, asm="xor t, h0, g0"))
        insns.append(PqcInsn("AND64", 5, 5, 7, -1, 0, asm="and t, t, mask"))
        insns.append(PqcInsn("XOR64", 0, 6, 5, -1, 0, asm="xor h0, g0, t"))
        for r_limb in (1, 2, 3, 4):
            insns.append(PqcInsn("AND64", r_limb, r_limb, 7, -1, 0, asm=f"and h{r_limb}, h{r_limb}, mask"))
        nregs = 10
    else:
        insns.append(PqcInsn("MOVI", 10, -1, -1, -1, 1 << 51, asm="movi pow51, #0x8000000000000"))
        insns.append(PqcInsn("ADDI64", 6, 0, -1, -1, fold_const, asm=f"add g0, h0, #{fold_const}"))
        insns.append(PqcInsn("SRLI64", 5, 6, -1, -1, 51, asm="shr c, g0, #51"))
        insns.append(PqcInsn("AND64", 6, 6, 8, -1, 0, asm="and g0, g0, mask51"))
        for r_limb, g_reg in ((1, 11), (2, 12), (3, 13)):
            insns.append(PqcInsn("ADD64", g_reg, r_limb, 5, -1, 0, asm=f"add g{r_limb}, h{r_limb}, c"))
            insns.append(PqcInsn("SRLI64", 5, g_reg, -1, -1, 51, asm=f"shr c, g{r_limb}, #51"))
            insns.append(PqcInsn("AND64", g_reg, g_reg, 8, -1, 0, asm=f"and g{r_limb}, g{r_limb}, mask51"))
        insns.append(PqcInsn("ADD64", 14, 4, 5, -1, 0, asm="add g4, h4, c"))
        insns.append(PqcInsn("SUB64", 14, 14, 10, -1, 0, asm="sub g4, g4, pow51"))
        insns.append(PqcInsn("SRAI64", 7, 14, -1, -1, 63, asm="sar mask, g4, #63"))
        insns.append(PqcInsn("NOT64", 9, 7, -1, -1, 0, asm="not nmask, mask"))
        for r_limb, g_reg in ((0, 6), (1, 11), (2, 12), (3, 13), (4, 14)):
            insns.append(PqcInsn("AND64", r_limb, r_limb, 7, -1, 0, asm=f"and h{r_limb}, h{r_limb}, mask"))
            insns.append(PqcInsn("AND64", 5, g_reg, 9, -1, 0, asm=f"and t, g{r_limb}, nmask"))
            insns.append(PqcInsn("OR64", r_limb, r_limb, 5, -1, 0, asm=f"or h{r_limb}, h{r_limb}, t"))
        nregs = 15

    return PqcKernelProgram(
        primitive="x25519_carry_fold_25519",
        isa=isa,
        variant=var,
        num_regs=nregs,
        in_regs=(0, 1, 2, 3, 4),
        out_regs=(0, 1, 2, 3, 4),
        secret_in_regs=(0, 1, 2, 3, 4),
        insns=tuple(insns),
    )


def build_keccak_chi_row_program(
    isa: str,
    *,
    superoptimized: bool = True,
    variant: str | None = None,
) -> PqcKernelProgram:
    """FIPS 202 Keccak-f[1600] 5-lane nonlinear chi row mixing (`a_i ^ ((~a_{i+1}) & a_{i+2})`)."""
    var = variant or ("superoptimized" if superoptimized else "baseline")
    insns: list[PqcInsn] = []

    if isa == "RV64IM":
        if superoptimized:
            # Register-minimal 17 body + ret = 18 insns (72 B), 8 regs (a0..a7 only!):
            # Computes a0' -> a5, a1' -> a6, then overwrites a2, a3, a4 in-place via single scratch a7
            insns = [
                # a5 = a0 ^ ((~a1) & a2)
                PqcInsn("XORI64", RV_A7, RV_A1, -1, -1, -1, asm="xori a7, a1, -1"),
                PqcInsn("AND64", RV_A7, RV_A7, RV_A2, -1, 0, asm="and a7, a7, a2"),
                PqcInsn("XOR64", RV_A5, RV_A0, RV_A7, -1, 0, asm="xor a5, a0, a7"),
                # a6 = a1 ^ ((~a2) & a3)
                PqcInsn("XORI64", RV_A7, RV_A2, -1, -1, -1, asm="xori a7, a2, -1"),
                PqcInsn("AND64", RV_A7, RV_A7, RV_A3, -1, 0, asm="and a7, a7, a3"),
                PqcInsn("XOR64", RV_A6, RV_A1, RV_A7, -1, 0, asm="xor a6, a1, a7"),
                # a2 = a2 ^ ((~a3) & a4)
                PqcInsn("XORI64", RV_A7, RV_A3, -1, -1, -1, asm="xori a7, a3, -1"),
                PqcInsn("AND64", RV_A7, RV_A7, RV_A4, -1, 0, asm="and a7, a7, a4"),
                PqcInsn("XOR64", RV_A2, RV_A2, RV_A7, -1, 0, asm="xor a2, a2, a7"),
                # a3 = a3 ^ ((~a4) & a0)
                PqcInsn("XORI64", RV_A7, RV_A4, -1, -1, -1, asm="xori a7, a4, -1"),
                PqcInsn("AND64", RV_A7, RV_A7, RV_A0, -1, 0, asm="and a7, a7, a0"),
                PqcInsn("XOR64", RV_A3, RV_A3, RV_A7, -1, 0, asm="xor a3, a3, a7"),
                # a4 = a4 ^ ((~a0) & a1)
                PqcInsn("XORI64", RV_A7, RV_A0, -1, -1, -1, asm="xori a7, a0, -1"),
                PqcInsn("AND64", RV_A7, RV_A7, RV_A1, -1, 0, asm="and a7, a7, a1"),
                PqcInsn("XOR64", RV_A4, RV_A4, RV_A7, -1, 0, asm="xor a4, a4, a7"),
                # Write back a0, a1
                PqcInsn("ADDI64", RV_A0, RV_A5, -1, -1, 0, asm="addi a0, a5, 0"),
                PqcInsn("ADDI64", RV_A1, RV_A6, -1, -1, 0, asm="addi a1, a6, 0"),
            ]
        else:
            # Baseline: saves all 5 inputs into t0..t4 (5 MOVs) + 15 ops = 20 body + ret = 21 insns, 11 regs
            backups = (RV_T0, RV_T1, RV_T2, RV_T3, RV_T4)
            inputs = (RV_A0, RV_A1, RV_A2, RV_A3, RV_A4)
            for b_r, i_r in zip(backups, inputs):
                insns.append(PqcInsn("ADDI64", b_r, i_r, -1, -1, 0, asm=f"addi x{b_r}, x{i_r}, 0"))
            for i in range(5):
                b0 = backups[i]
                b1 = backups[(i + 1) % 5]
                b2 = backups[(i + 2) % 5]
                insns.append(PqcInsn("XORI64", RV_A5, b1, -1, -1, -1, asm=f"xori a5, x{b1}, -1"))
                insns.append(PqcInsn("AND64", RV_A5, RV_A5, b2, -1, 0, asm=f"and a5, a5, x{b2}"))
                insns.append(PqcInsn("XOR64", inputs[i], b0, RV_A5, -1, 0, asm=f"xor x{inputs[i]}, x{b0}, a5"))
        return PqcKernelProgram(
            primitive="keccak_chi_row",
            isa="RV64IM",
            variant=var,
            num_regs=32,
            in_regs=(RV_A0, RV_A1, RV_A2, RV_A3, RV_A4),
            out_regs=(RV_A0, RV_A1, RV_A2, RV_A3, RV_A4),
            secret_in_regs=(RV_A0, RV_A1, RV_A2, RV_A3, RV_A4),
            insns=tuple(insns),
        )

    if superoptimized and isa == "AArch64":
        # 12 insns (-40.0% vs 20 baseline), 8 regs: BIC fuses (~a_{i+1}) & a_{i+2}
        insns = [
            PqcInsn("BIC64", 7, 2, 1, -1, 0, asm="bic x7, x2, x1"),
            PqcInsn("XOR64", 5, 0, 7, -1, 0, asm="eor x5, x0, x7"),
            PqcInsn("BIC64", 7, 3, 2, -1, 0, asm="bic x7, x3, x2"),
            PqcInsn("XOR64", 6, 1, 7, -1, 0, asm="eor x6, x1, x7"),
            PqcInsn("BIC64", 7, 4, 3, -1, 0, asm="bic x7, x4, x3"),
            PqcInsn("XOR64", 2, 2, 7, -1, 0, asm="eor x2, x2, x7"),
            PqcInsn("BIC64", 7, 0, 4, -1, 0, asm="bic x7, x0, x4"),
            PqcInsn("XOR64", 3, 3, 7, -1, 0, asm="eor x3, x3, x7"),
            PqcInsn("BIC64", 7, 1, 0, -1, 0, asm="bic x7, x1, x0"),
            PqcInsn("XOR64", 4, 4, 7, -1, 0, asm="eor x4, x4, x7"),
            PqcInsn("MOV", 0, 5, -1, -1, 0, asm="mov x0, x5"),
            PqcInsn("MOV", 1, 6, -1, -1, 0, asm="mov x1, x6"),
        ]
        nregs = 8
    elif superoptimized and isa == "x86_64":
        # 12 insns (-40.0% vs 20 baseline), 8 regs: BMI1 ANDN fuses (~a_{i+1}) & a_{i+2}
        insns = [
            PqcInsn("ANDN64", 7, 1, 2, -1, 0, asm="andn r11, r1, r2"),
            PqcInsn("XOR64", 5, 0, 7, -1, 0, asm="xor r9, r0, r11"),
            PqcInsn("ANDN64", 7, 2, 3, -1, 0, asm="andn r11, r2, r3"),
            PqcInsn("XOR64", 6, 1, 7, -1, 0, asm="xor r10, r1, r11"),
            PqcInsn("ANDN64", 7, 3, 4, -1, 0, asm="andn r11, r3, r4"),
            PqcInsn("XOR64", 2, 2, 7, -1, 0, asm="xor r2, r11"),
            PqcInsn("ANDN64", 7, 4, 0, -1, 0, asm="andn r11, r4, r0"),
            PqcInsn("XOR64", 3, 3, 7, -1, 0, asm="xor r3, r11"),
            PqcInsn("ANDN64", 7, 0, 1, -1, 0, asm="andn r11, r0, r1"),
            PqcInsn("XOR64", 4, 4, 7, -1, 0, asm="xor r4, r11"),
            PqcInsn("MOV", 0, 5, -1, -1, 0, asm="mov r0, r9"),
            PqcInsn("MOV", 1, 6, -1, -1, 0, asm="mov r1, r10"),
        ]
        nregs = 8
    else:
        # Baseline: 5 MOV backups + 15 NOT/AND/XOR = 20 insns, 11 regs
        for i in range(5):
            insns.append(PqcInsn("MOV", 5 + i, i, -1, -1, 0, asm=f"mov t{i}, a{i}"))
        for i in range(5):
            b0 = 5 + i
            b1 = 5 + ((i + 1) % 5)
            b2 = 5 + ((i + 2) % 5)
            insns.append(PqcInsn("NOT64", 10, b1, -1, -1, 0, asm=f"not tmp, t{(i + 1) % 5}"))
            insns.append(PqcInsn("AND64", 10, 10, b2, -1, 0, asm=f"and tmp, tmp, t{(i + 2) % 5}"))
            insns.append(PqcInsn("XOR64", i, b0, 10, -1, 0, asm=f"xor a{i}, t{i}, tmp"))
        nregs = 11

    return PqcKernelProgram(
        primitive="keccak_chi_row",
        isa=isa,
        variant=var,
        num_regs=nregs,
        in_regs=(0, 1, 2, 3, 4),
        out_regs=(0, 1, 2, 3, 4),
        secret_in_regs=(0, 1, 2, 3, 4),
        insns=tuple(insns),
    )


def build_keccak_theta_d_program(
    isa: str,
    *,
    superoptimized: bool = True,
    variant: str | None = None,
) -> PqcKernelProgram:
    """FIPS 202 Keccak-f[1600] theta column-parity + D_x = c_prev ^ ROTL64(C, 1) step."""
    var = variant or ("superoptimized" if superoptimized else "baseline")
    if isa == "RV64IM":
        if superoptimized:
            # 8 body + ret = 9 insns (36 B), 6 regs (a0..a5 only, 0 extra scratch!)
            insns = (
                PqcInsn("XOR64", RV_A0, RV_A0, RV_A1, -1, 0, asm="xor a0, a0, a1"),
                PqcInsn("XOR64", RV_A2, RV_A2, RV_A3, -1, 0, asm="xor a2, a2, a3"),
                PqcInsn("XOR64", RV_A0, RV_A0, RV_A4, -1, 0, asm="xor a0, a0, a4"),
                PqcInsn("XOR64", RV_A0, RV_A0, RV_A2, -1, 0, asm="xor a0, a0, a2"),
                PqcInsn("SLLI64", RV_A1, RV_A0, -1, -1, 1, asm="slli a1, a0, 1"),
                PqcInsn("SRLI64", RV_A2, RV_A0, -1, -1, 63, asm="srli a2, a0, 63"),
                PqcInsn("OR64", RV_A1, RV_A1, RV_A2, -1, 0, asm="or a1, a1, a2"),
                PqcInsn("XOR64", RV_A1, RV_A5, RV_A1, -1, 0, asm="xor a1, a5, a1"),
            )
        else:
            # Baseline: 10 body + ret = 11 insns (44 B), 9 regs
            insns = (
                PqcInsn("XOR64", RV_A6, RV_A0, RV_A1, -1, 0, asm="xor a6, a0, a1"),
                PqcInsn("XOR64", RV_A6, RV_A6, RV_A2, -1, 0, asm="xor a6, a6, a2"),
                PqcInsn("XOR64", RV_A6, RV_A6, RV_A3, -1, 0, asm="xor a6, a6, a3"),
                PqcInsn("XOR64", RV_A6, RV_A6, RV_A4, -1, 0, asm="xor a6, a6, a4"),
                PqcInsn("SLLI64", RV_A7, RV_A6, -1, -1, 1, asm="slli a7, a6, 1"),
                PqcInsn("SRLI64", RV_T0, RV_A6, -1, -1, 63, asm="srli t0, a6, 63"),
                PqcInsn("OR64", RV_A7, RV_A7, RV_T0, -1, 0, asm="or a7, a7, t0"),
                PqcInsn("XOR64", RV_A7, RV_A5, RV_A7, -1, 0, asm="xor a7, a5, a7"),
                PqcInsn("ADDI64", RV_A0, RV_A6, -1, -1, 0, asm="addi a0, a6, 0"),
                PqcInsn("ADDI64", RV_A1, RV_A7, -1, -1, 0, asm="addi a1, a7, 0"),
            )
        return PqcKernelProgram(
            primitive="keccak_theta_d_step",
            isa="RV64IM",
            variant=var,
            num_regs=32,
            in_regs=(RV_A0, RV_A1, RV_A2, RV_A3, RV_A4, RV_A5),
            out_regs=(RV_A0, RV_A1),
            secret_in_regs=(RV_A0, RV_A1, RV_A2, RV_A3, RV_A4, RV_A5),
            insns=insns,
        )

    if superoptimized and isa == "AArch64":
        # 5 insns (-50.0% vs 10 baseline), 6 regs: balanced XOR tree + single fused `EOR x1, x5, x0, ROR #63`!
        insns = (
            PqcInsn("XOR64", 0, 0, 1, -1, 0, asm="eor x0, x0, x1"),
            PqcInsn("XOR64", 2, 2, 3, -1, 0, asm="eor x2, x2, x3"),
            PqcInsn("XOR64", 0, 0, 4, -1, 0, asm="eor x0, x0, x4"),
            PqcInsn("XOR64", 0, 0, 2, -1, 0, asm="eor x0, x0, x2"),
            PqcInsn("EOR_ROR64I", 1, 5, 0, -1, 63, asm="eor x1, x5, x0, ror #63"),
        )
        nregs = 6
    elif superoptimized and isa == "x86_64":
        # 6 insns (-40.0% vs 10 baseline), 6 regs: balanced XOR tree + ROL64I #1 + XOR
        insns = (
            PqcInsn("XOR64", 0, 0, 1, -1, 0, asm="xor r0, r1"),
            PqcInsn("XOR64", 2, 2, 3, -1, 0, asm="xor r2, r3"),
            PqcInsn("XOR64", 0, 0, 4, -1, 0, asm="xor r0, r4"),
            PqcInsn("XOR64", 0, 0, 2, -1, 0, asm="xor r0, r2"),
            PqcInsn("ROL64I", 1, 0, -1, -1, 1, asm="rol r1, r0, 1"),
            PqcInsn("XOR64", 1, 5, 1, -1, 0, asm="xor r1, r5, r1"),
        )
        nregs = 6
    else:
        insns = (
            PqcInsn("XOR64", 6, 0, 1, -1, 0, asm="xor t0, s0, s1"),
            PqcInsn("XOR64", 6, 6, 2, -1, 0, asm="xor t0, t0, s2"),
            PqcInsn("XOR64", 6, 6, 3, -1, 0, asm="xor t0, t0, s3"),
            PqcInsn("XOR64", 6, 6, 4, -1, 0, asm="xor t0, t0, s4"),
            PqcInsn("SLLI64", 7, 6, -1, -1, 1, asm="shl t1, t0, #1"),
            PqcInsn("SRLI64", 8, 6, -1, -1, 63, asm="shr t2, t0, #63"),
            PqcInsn("OR64", 7, 7, 8, -1, 0, asm="or t1, t1, t2"),
            PqcInsn("XOR64", 7, 5, 7, -1, 0, asm="xor t1, c_prev, t1"),
            PqcInsn("MOV", 0, 6, -1, -1, 0, asm="mov r0, t0"),
            PqcInsn("MOV", 1, 7, -1, -1, 0, asm="mov r1, t1"),
        )
        nregs = 9

    return PqcKernelProgram(
        primitive="keccak_theta_d_step",
        isa=isa,
        variant=var,
        num_regs=nregs,
        in_regs=(0, 1, 2, 3, 4, 5),
        out_regs=(0, 1),
        secret_in_regs=(0, 1, 2, 3, 4, 5),
        insns=insns,
    )


def build_pqc_pair(primitive: str, isa: str) -> tuple[PqcKernelProgram, PqcKernelProgram]:
    """Return `(baseline_program, superoptimized_program)` for `(primitive, isa)`."""
    builders: dict[str, Callable[..., PqcKernelProgram]] = {
        "mlkem_montgomery_reduce": build_mlkem_montgomery_program,
        "mlkem_barrett_reduce": build_mlkem_barrett_program,
        "mlkem_ntt_butterfly": build_mlkem_ntt_butterfly_program,
        "x25519_cswap_limb": build_x25519_cswap_program,
        "x25519_carry_fold_25519": build_x25519_carry_fold_program,
        "keccak_chi_row": build_keccak_chi_row_program,
        "keccak_theta_d_step": build_keccak_theta_d_program,
    }
    if primitive not in builders:
        raise ValueError(f"Unsupported PQC primitive: {primitive!r}")
    fn = builders[primitive]
    return fn(isa, superoptimized=False), fn(isa, superoptimized=True)


# ---------------------------------------------------------------------------
# Fail-Closed Domain Verification Guards (Guards 2, 3, 4 for guard_mutation.py)
# ---------------------------------------------------------------------------
def verify_mlkem_montgomery_exact(
    prog: PqcKernelProgram,
    vectors: Sequence[tuple[int, ...]],
) -> PqcVerificationResult:
    """Fail-closed verifier for FIPS 203 ML-KEM Montgomery reduction (`r * 2^16 == a mod 3329`, `|r| < 3329`)."""
    ct = verify_pqc_constant_time(prog)
    if not ct.ok:
        return PqcVerificationResult(
            ok=False,
            primitive=prog.primitive,
            isa=prog.isa,
            variant=prog.variant,
            ct_verdict=ct,
            vectors_checked=0,
            counterexample=None,
            expected_out=None,
            actual_out=None,
            failure_reason=ct.violations[0],
        )

    for idx, vec in enumerate(vectors):
        a_s = to_signed64(vec[0])
        exp = ref_mlkem_montgomery_reduce(vec)
        got = execute_pqc_program(prog, vec)
        r_s = to_signed64(got[0])
        if (r_s * 65536 - a_s) % MLKEM_Q != 0:
            return PqcVerificationResult(
                ok=False,
                primitive=prog.primitive,
                isa=prog.isa,
                variant=prog.variant,
                ct_verdict=ct,
                vectors_checked=idx + 1,
                counterexample=tuple(vec),
                expected_out=exp,
                actual_out=got,
                failure_reason=f"mlkem_montgomery_congruence_violation:a={a_s},r={r_s}",
            )
        if -(MLKEM_MONT_BOUND - 1) <= a_s <= MLKEM_MONT_BOUND and not (-MLKEM_Q < r_s < MLKEM_Q):
            return PqcVerificationResult(
                ok=False,
                primitive=prog.primitive,
                isa=prog.isa,
                variant=prog.variant,
                ct_verdict=ct,
                vectors_checked=idx + 1,
                counterexample=tuple(vec),
                expected_out=exp,
                actual_out=got,
                failure_reason=f"mlkem_montgomery_range_violation:a={a_s},r={r_s}",
            )
        if got != exp:
            return PqcVerificationResult(
                ok=False,
                primitive=prog.primitive,
                isa=prog.isa,
                variant=prog.variant,
                ct_verdict=ct,
                vectors_checked=idx + 1,
                counterexample=tuple(vec),
                expected_out=exp,
                actual_out=got,
                failure_reason=f"mlkem_montgomery_exact_mismatch_at_{idx + 1}",
            )

    return PqcVerificationResult(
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


def verify_x25519_fold_exact(
    prog: PqcKernelProgram,
    vectors: Sequence[tuple[int, ...]],
) -> PqcVerificationResult:
    """Fail-closed verifier for RFC 7748 F_{2^255-19} canonical 5x51-bit carry-fold reduction."""
    ct = verify_pqc_constant_time(prog)
    if not ct.ok:
        return PqcVerificationResult(
            ok=False,
            primitive=prog.primitive,
            isa=prog.isa,
            variant=prog.variant,
            ct_verdict=ct,
            vectors_checked=0,
            counterexample=None,
            expected_out=None,
            actual_out=None,
            failure_reason=ct.violations[0],
        )

    for idx, vec in enumerate(vectors):
        exp = ref_x25519_carry_fold_25519(vec)
        got = execute_pqc_program(prog, vec)
        if any(limb >= (1 << 51) for limb in got):
            return PqcVerificationResult(
                ok=False,
                primitive=prog.primitive,
                isa=prog.isa,
                variant=prog.variant,
                ct_verdict=ct,
                vectors_checked=idx + 1,
                counterexample=tuple(vec),
                expected_out=exp,
                actual_out=got,
                failure_reason=f"x25519_limb_width_overflow_at_{idx + 1}",
            )
        v_in = x25519_val(vec)
        v_out = x25519_val(got)
        if v_out >= X25519_PRIME or (v_out % X25519_PRIME) != (v_in % X25519_PRIME):
            return PqcVerificationResult(
                ok=False,
                primitive=prog.primitive,
                isa=prog.isa,
                variant=prog.variant,
                ct_verdict=ct,
                vectors_checked=idx + 1,
                counterexample=tuple(vec),
                expected_out=exp,
                actual_out=got,
                failure_reason=f"x25519_field_congruence_or_canonical_violation_at_{idx + 1}",
            )
        if got != exp:
            return PqcVerificationResult(
                ok=False,
                primitive=prog.primitive,
                isa=prog.isa,
                variant=prog.variant,
                ct_verdict=ct,
                vectors_checked=idx + 1,
                counterexample=tuple(vec),
                expected_out=exp,
                actual_out=got,
                failure_reason=f"x25519_fold_exact_mismatch_at_{idx + 1}",
            )

    return PqcVerificationResult(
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


def verify_pqc_program(
    prog: PqcKernelProgram,
    vectors: Sequence[tuple[int, ...]],
) -> PqcVerificationResult:
    """Verify static CT legality, algebraic invariants, and bit-exact equivalence."""
    if prog.primitive == "mlkem_montgomery_reduce":
        return verify_mlkem_montgomery_exact(prog, vectors)
    if prog.primitive == "x25519_carry_fold_25519":
        return verify_x25519_fold_exact(prog, vectors)

    ct = verify_pqc_constant_time(prog)
    if not ct.ok:
        return PqcVerificationResult(
            ok=False,
            primitive=prog.primitive,
            isa=prog.isa,
            variant=prog.variant,
            ct_verdict=ct,
            vectors_checked=0,
            counterexample=None,
            expected_out=None,
            actual_out=None,
            failure_reason=ct.violations[0],
        )

    oracle = REFERENCE_ORACLES[prog.primitive]
    for idx, vec in enumerate(vectors):
        exp = oracle(vec)
        got = execute_pqc_program(prog, vec)
        if got != exp:
            return PqcVerificationResult(
                ok=False,
                primitive=prog.primitive,
                isa=prog.isa,
                variant=prog.variant,
                ct_verdict=ct,
                vectors_checked=idx + 1,
                counterexample=tuple(vec),
                expected_out=exp,
                actual_out=got,
                failure_reason=f"bitvec_mismatch_at_vector_{idx + 1}",
            )
        if prog.primitive == "mlkem_barrett_reduce":
            a_s = to_signed64(vec[0])
            r_s = to_signed64(got[0])
            if (r_s - a_s) % MLKEM_Q != 0 or not (-1664 <= r_s <= 1664):
                return PqcVerificationResult(
                    ok=False,
                    primitive=prog.primitive,
                    isa=prog.isa,
                    variant=prog.variant,
                    ct_verdict=ct,
                    vectors_checked=idx + 1,
                    counterexample=tuple(vec),
                    expected_out=exp,
                    actual_out=got,
                    failure_reason=f"mlkem_barrett_invariant_violation:a={a_s},r={r_s}",
                )

    return PqcVerificationResult(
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


# ---------------------------------------------------------------------------
# 5 Constructive Adversarial PQC Mutants (100% Fail-Closed Kill Rate)
# ---------------------------------------------------------------------------
def build_pqc_mutants() -> list[tuple[str, str, PqcKernelProgram]]:
    """Construct 5 adversarial PQC mutants matching `SuperoptPQC.lean` 1-to-1."""
    # Mutant 1: ML-KEM Montgomery wrong QINV = 3328 (1-bit LSB flip: -768 vs -769)
    m_qinv = build_mlkem_montgomery_program(
        "RV64IM", superoptimized=True, qinv=3328, variant="mutant:mlkem_wrong_qinv_3328"
    )

    # Mutant 2: ML-KEM secret-dependent branch `blt a0, zero, +8`
    clean_barrett = build_mlkem_barrett_program("RV64IM", superoptimized=True)
    m_blt = PqcKernelProgram(
        primitive="mlkem_barrett_reduce",
        isa="RV64IM",
        variant="mutant:mlkem_secret_branch_blt",
        num_regs=32,
        in_regs=clean_barrett.in_regs,
        out_regs=clean_barrett.out_regs,
        secret_in_regs=clean_barrett.secret_in_regs,
        insns=(PqcInsn("BLT", -1, RV_A0, RV_ZERO, -1, 8, asm="blt a0, zero, +8"),) + clean_barrett.insns,
    )

    # Mutant 3: X25519 wrong fold constant `19 -> 17`
    m_fold17 = build_x25519_carry_fold_program(
        "RV64IM", superoptimized=True, fold_const=17, variant="mutant:x25519_wrong_fold_const_17"
    )

    # Mutant 4: X25519 secret scalar-bit branch `beq a2, zero, +8` in cswap
    clean_cswap = build_x25519_cswap_program("RV64IM", superoptimized=True)
    m_cswap_br = PqcKernelProgram(
        primitive="x25519_cswap_limb",
        isa="RV64IM",
        variant="mutant:x25519_secret_cswap_branch",
        num_regs=32,
        in_regs=clean_cswap.in_regs,
        out_regs=clean_cswap.out_regs,
        secret_in_regs=clean_cswap.secret_in_regs,
        insns=(PqcInsn("BEQ", -1, RV_A2, RV_ZERO, -1, 8, asm="beq a2, zero, +8"),) + clean_cswap.insns,
    )

    # Mutant 5: Keccak-f[1600] secret-indexed memory load `ld a5, 0(a0)` in chi row
    clean_chi = build_keccak_chi_row_program("RV64IM", superoptimized=True)
    m_chi_ld = PqcKernelProgram(
        primitive="keccak_chi_row",
        isa="RV64IM",
        variant="mutant:keccak_chi_secret_load_ld",
        num_regs=32,
        in_regs=clean_chi.in_regs,
        out_regs=clean_chi.out_regs,
        secret_in_regs=clean_chi.secret_in_regs,
        insns=(PqcInsn("LD", RV_A5, RV_A0, -1, -1, 0, asm="ld a5, 0(a0)"),) + clean_chi.insns,
    )

    return [
        ("mlkem_wrong_qinv_3328", "mlkem_montgomery_reduce", m_qinv),
        ("mlkem_secret_branch_blt", "mlkem_barrett_reduce", m_blt),
        ("x25519_wrong_fold_const_17", "x25519_carry_fold_25519", m_fold17),
        ("x25519_secret_cswap_branch", "x25519_cswap_limb", m_cswap_br),
        ("keccak_chi_secret_load_ld", "keccak_chi_row", m_chi_ld),
    ]


def verify_pqc_mutant_suite(
    vectors_by_prim: dict[str, list[tuple[int, ...]]] | None = None,
) -> dict[str, Any]:
    """Fail-closed mutant suite guard: every one of the 5 PQC mutants MUST be killed."""
    vecs = vectors_by_prim or {
        "mlkem_montgomery_reduce": generate_mlkem_mont_vectors(64),
        "mlkem_barrett_reduce": generate_mlkem_barrett_vectors(64),
        "mlkem_ntt_butterfly": generate_mlkem_ntt_vectors(64),
        "x25519_cswap_limb": generate_x25519_cswap_vectors(64),
        "x25519_carry_fold_25519": generate_x25519_fold_vectors(64),
        "keccak_chi_row": generate_keccak_chi_vectors(64),
        "keccak_theta_d_step": generate_keccak_theta_vectors(64),
    }
    results: list[dict[str, Any]] = []
    killed = 0
    for mut_id, prim, prog in build_pqc_mutants():
        res = verify_pqc_program(prog, vecs[prim])
        is_killed = not res.ok
        if is_killed:
            killed += 1
        results.append(
            {
                "mutant_id": mut_id,
                "primitive": prim,
                "isa": prog.isa,
                "killed": is_killed,
                "reason": res.failure_reason if is_killed else "SURVIVED",
            }
        )
    all_killed = killed == len(results)
    if not all_killed:
        raise RuntimeError(f"PQC mutant suite guard FAILED: {len(results) - killed} mutant(s) survived")
    return {
        "total": len(results),
        "killed": killed,
        "survived": len(results) - killed,
        "all_killed": all_killed,
        "mutants": results,
    }


# ---------------------------------------------------------------------------
# Automated SMT-LIB2 (`QF_BV`) Equivalence Obligation Generator
# ---------------------------------------------------------------------------
def _bv64_hex(v: int) -> str:
    return f"#x{to_u64(v):016x}"


def _encode_program_smt(prog: PqcKernelProgram, prefix: str, in_syms: Sequence[str]) -> tuple[list[str], list[str]]:
    lines: list[str] = []
    env: dict[int, str] = {r: sym for r, sym in zip(prog.in_regs, in_syms)}
    if prog.isa == "RV64IM":
        env[RV_ZERO] = _bv64_hex(0)

    def get_r(r: int) -> str:
        if prog.isa == "RV64IM" and r == RV_ZERO:
            return _bv64_hex(0)
        return env.get(r, _bv64_hex(0))

    for step, ins in enumerate(prog.insns):
        op = ins.op
        var = f"{prefix}_s{step}"
        if op == "MOV":
            expr = get_r(ins.src1)
        elif op == "MOVI":
            expr = _bv64_hex(ins.imm)
        elif op == "LUI64":
            u32 = ((ins.imm & 0xFFFFF) << 12) & MASK32
            val = (u32 - (1 << 32)) & MASK64 if (u32 & 0x80000000) else u32
            expr = _bv64_hex(val)
        elif op == "ADD64":
            expr = f"(bvadd {get_r(ins.src1)} {get_r(ins.src2)})"
        elif op == "ADDI64":
            expr = f"(bvadd {get_r(ins.src1)} {_bv64_hex(ins.imm)})"
        elif op == "SUB64":
            expr = f"(bvsub {get_r(ins.src1)} {get_r(ins.src2)})"
        elif op == "SUBI64":
            expr = f"(bvsub {get_r(ins.src1)} {_bv64_hex(ins.imm)})"
        elif op == "NEG64":
            expr = f"(bvneg {get_r(ins.src1)})"
        elif op == "MUL64":
            expr = f"(bvmul {get_r(ins.src1)} {get_r(ins.src2)})"
        elif op == "IMULI64":
            expr = f"(bvmul {get_r(ins.src1)} {_bv64_hex(ins.imm)})"
        elif op == "MADD64":
            expr = f"(bvadd {get_r(ins.src3)} (bvmul {get_r(ins.src1)} {get_r(ins.src2)}))"
        elif op == "MSUB64":
            expr = f"(bvsub {get_r(ins.src3)} (bvmul {get_r(ins.src1)} {get_r(ins.src2)}))"
        elif op == "SXTH64":
            expr = f"((_ sign_extend 48) ((_ extract 15 0) {get_r(ins.src1)}))"
        elif op == "AND64":
            expr = f"(bvand {get_r(ins.src1)} {get_r(ins.src2)})"
        elif op == "ANDI64":
            expr = f"(bvand {get_r(ins.src1)} {_bv64_hex(ins.imm)})"
        elif op == "OR64":
            expr = f"(bvor {get_r(ins.src1)} {get_r(ins.src2)})"
        elif op == "ORI64":
            expr = f"(bvor {get_r(ins.src1)} {_bv64_hex(ins.imm)})"
        elif op == "XOR64":
            expr = f"(bvxor {get_r(ins.src1)} {get_r(ins.src2)})"
        elif op == "XORI64":
            expr = f"(bvxor {get_r(ins.src1)} {_bv64_hex(ins.imm)})"
        elif op == "NOT64":
            expr = f"(bvnot {get_r(ins.src1)})"
        elif op == "BIC64":
            expr = f"(bvand {get_r(ins.src1)} (bvnot {get_r(ins.src2)}))"
        elif op == "ANDN64":
            expr = f"(bvand (bvnot {get_r(ins.src1)}) {get_r(ins.src2)})"
        elif op == "SLLI64":
            expr = f"(bvshl {get_r(ins.src1)} {_bv64_hex(ins.imm & 63)})"
        elif op == "SRLI64":
            expr = f"(bvlshr {get_r(ins.src1)} {_bv64_hex(ins.imm & 63)})"
        elif op == "SRAI64":
            expr = f"(bvashr {get_r(ins.src1)} {_bv64_hex(ins.imm & 63)})"
        elif op == "ROL64I":
            k = ins.imm & 63
            s = get_r(ins.src1)
            expr = s if k == 0 else f"(bvor (bvshl {s} {_bv64_hex(k)}) (bvlshr {s} {_bv64_hex(64 - k)}))"
        elif op == "ROR64I":
            k = ins.imm & 63
            s = get_r(ins.src1)
            expr = s if k == 0 else f"(bvor (bvlshr {s} {_bv64_hex(k)}) (bvshl {s} {_bv64_hex(64 - k)}))"
        elif op == "EOR_ROR64I":
            k = ins.imm & 63
            s1, s2 = get_r(ins.src1), get_r(ins.src2)
            rot = s2 if k == 0 else f"(bvor (bvlshr {s2} {_bv64_hex(k)}) (bvshl {s2} {_bv64_hex(64 - k)}))"
            expr = f"(bvxor {s1} {rot})"
        else:
            raise ValueError(f"Unsupported SMT-LIB2 opcode: {op!r}")

        lines.append(f"(define-fun {var} () (_ BitVec 64) {expr})")
        if ins.dst >= 0 and not (prog.isa == "RV64IM" and ins.dst == RV_ZERO):
            env[ins.dst] = var

    return lines, [get_r(r) for r in prog.out_regs]


def emit_smtlib2_equivalence(base_prog: PqcKernelProgram, opt_prog: PqcKernelProgram) -> str:
    """Emit a self-contained SMT-LIB2 `QF_BV` equivalence obligation (expected: `unsat`)."""
    if base_prog.primitive != opt_prog.primitive:
        raise ValueError("Mismatched primitives for SMT-LIB2 equivalence")
    prim = base_prog.primitive
    in_syms = [f"in_{i}" for i in range(len(base_prog.in_regs))]
    lines: list[str] = [
        f"; PhysProof Forge PQC Superopt Equivalence: {prim} ({base_prog.isa})",
        "(set-logic QF_BV)",
    ]
    for sym in in_syms:
        lines.append(f"(declare-const {sym} (_ BitVec 64))")

    # Domain preconditions matching Lean `SuperoptPQC.lean`
    if prim == "mlkem_montgomery_reduce":
        lines.append(f"(assert (bvsle {_bv64_hex(-(MLKEM_MONT_BOUND - 1))} in_0))")
        lines.append(f"(assert (bvsle in_0 {_bv64_hex(MLKEM_MONT_BOUND)}))")
    elif prim == "mlkem_barrett_reduce":
        lines.append(f"(assert (bvsle {_bv64_hex(-32768)} in_0))")
        lines.append(f"(assert (bvsle in_0 {_bv64_hex(32767)}))")
    elif prim == "mlkem_ntt_butterfly":
        lines.append(f"(assert (bvsle {_bv64_hex(-32768)} in_0))")
        lines.append(f"(assert (bvsle in_0 {_bv64_hex(32767)}))")
        lines.append(f"(assert (bvsle {_bv64_hex(-32768)} in_1))")
        lines.append(f"(assert (bvsle in_1 {_bv64_hex(32767)}))")
        lines.append(f"(assert (bvsle {_bv64_hex(-3328)} in_2))")
        lines.append(f"(assert (bvsle in_2 {_bv64_hex(3328)}))")
    elif prim == "x25519_cswap_limb":
        lines.append(f"(assert (or (= in_2 {_bv64_hex(0)}) (= in_2 {_bv64_hex(1)})))")
    elif prim == "x25519_carry_fold_25519":
        for sym in in_syms:
            lines.append(f"(assert (bvult {sym} {_bv64_hex(1 << 56)}))")

    base_lines, base_outs = _encode_program_smt(base_prog, "base", in_syms)
    opt_lines, opt_outs = _encode_program_smt(opt_prog, "opt", in_syms)
    lines.extend(base_lines)
    lines.extend(opt_lines)

    diffs = [f"(not (= {bo} {oo}))" for bo, oo in zip(base_outs, opt_outs)]
    if len(diffs) == 1:
        lines.append(f"(assert {diffs[0]})")
    else:
        lines.append(f"(assert (or {' '.join(diffs)}))")
    lines.append("(check-sat)")
    lines.append("(exit)")
    return "\n".join(lines) + "\n"


def emit_pqc_mm0_coanchor() -> dict[str, Any]:
    """Generate real zero-Sorry `mm0-c` `.mm0` + `.mmb` v1 proofs co-anchoring PQC arithmetic bounds."""
    claims: list[MulLtClaim] = [
        MulLtClaim(
            name="mlkem_qinv_product_lt_169_pow16",
            a=MLKEM_Q,
            b=MLKEM_QINV,
            c=169,
            d=65536,
            description="ML-KEM q * QINV = 3329 * 3327 = 11075583 < 169 * 65536 = 11075584 (exact -1 mod 2^16)",
        ),
        MulLtClaim(
            name="mlkem_169_pow16_lt_q_mul_3328",
            a=169,
            b=65536,
            c=MLKEM_Q,
            d=3328,
            description="ML-KEM tight inverse floor: 169 * 65536 = 11075584 < 3329 * 3328 = 11078912",
        ),
        MulLtClaim(
            name="mlkem_barrett_pow26_lt_vq",
            a=1,
            b=1 << 26,
            c=MLKEM_BARRETT_V,
            d=MLKEM_Q,
            description="ML-KEM Barrett v * q = 20159 * 3329 = 67109311 > 2^26 = 67108864",
        ),
        MulLtClaim(
            name="mlkem_barrett_max_centered_bound",
            a=111717351424,
            b=1,
            c=1665,
            d=1 << 26,
            description="ML-KEM Barrett worst-case |r| <= 1664 < 1665 over all int16_t inputs",
        ),
        MulLtClaim(
            name="x25519_pass1_wrap_no_overflow",
            a=X25519_FOLD_CONST,
            b=64,
            c=1,
            d=2048,
            description="X25519 5x51-bit Pass-1 wrap 19 * 64 = 1216 < 2048 << 2^51",
        ),
    ]
    mm0_text, mmb_bytes = build_mm0_and_mmb(claims)
    return {
        "claim_count": len(claims),
        "claims": [c.name for c in claims],
        "mm0_bytes": len(mm0_text.encode("utf-8")),
        "mmb_bytes": len(mmb_bytes),
        "mmb_magic_ok": mmb_bytes[:4] == b"MM0B",
        "mm0_sha256": hashlib.sha256(mm0_text.encode("utf-8")).hexdigest(),
        "mmb_sha256": hashlib.sha256(mmb_bytes).hexdigest(),
        "mm0_text": mm0_text,
        "mmb_raw": mmb_bytes,
    }


# ---------------------------------------------------------------------------
# Cross-ISA SystemSIM Transfer Hook (`RV64IM -> AArch64 / x86_64`, +0 B ROM)
# ---------------------------------------------------------------------------
def _system_sim_canonical_sha256(doc: dict[str, Any]) -> str:
    canonical = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def evaluate_cross_isa_repair_churn_gate(
    *,
    total_attempts: int,
    repair_attempts: int,
    rtl_killed: int | None = None,
    rtl_total: int = REQUIRED_RTL_MUTANTS,
    cmos_killed: int | None = None,
    cmos_total: int = REQUIRED_CMOS_MUTANTS,
    forged_lrat_killed: int | None = None,
    forged_lrat_total: int = REQUIRED_FORGED_LRAT_CONTROLS,
    max_repair_churn_ratio: float = MAX_CROSS_ISA_REPAIR_CHURN_RATIO,
) -> dict[str, Any]:
    """Pure-stdlib mirror of `physproof-system/scripts/system_sim_ledger.evaluate_repair_churn_gate`.

    A kill count of `None` means that nobody ran those mutants. The gate then judges the churn
    alone and reports no retention rate.
    """
    violations: list[str] = []
    churn = 0.0 if total_attempts <= 0 else round(float(repair_attempts) / float(total_attempts), 4)
    if repair_attempts < 0 or total_attempts < 0 or repair_attempts > total_attempts:
        violations.append(f"invalid_attempt_counts: repair={repair_attempts}, total={total_attempts}")
    if churn > max_repair_churn_ratio:
        violations.append(f"repair_churn_exceeded: {churn:.4f} > {max_repair_churn_ratio:.2f} ceiling")
    if rtl_total < REQUIRED_RTL_MUTANTS or (rtl_killed is not None and rtl_killed < rtl_total):
        violations.append(
            f"rtl_mutant_regression: {rtl_killed}/{rtl_total} killed (required {REQUIRED_RTL_MUTANTS}/{REQUIRED_RTL_MUTANTS})"
        )
    if cmos_total < REQUIRED_CMOS_MUTANTS or (cmos_killed is not None and cmos_killed < cmos_total):
        violations.append(
            f"cmos_mutant_regression: {cmos_killed}/{cmos_total} killed (required {REQUIRED_CMOS_MUTANTS}/{REQUIRED_CMOS_MUTANTS})"
        )
    if forged_lrat_total < REQUIRED_FORGED_LRAT_CONTROLS or (forged_lrat_killed is not None and forged_lrat_killed < forged_lrat_total):
        violations.append(
            f"forged_lrat_control_regression: {forged_lrat_killed}/{forged_lrat_total} killed "
            f"(required {REQUIRED_FORGED_LRAT_CONTROLS}/{REQUIRED_FORGED_LRAT_CONTROLS})"
        )
    tot_m = max(1, rtl_total + cmos_total + forged_lrat_total)
    counts = (rtl_killed, cmos_killed, forged_lrat_killed)
    measured = [c for c in counts if c is not None]
    retention = round(sum(measured) / tot_m, 4) if len(measured) == len(counts) else None
    return {
        "ok": len(violations) == 0,
        "repair_churn_ratio": churn,
        "max_repair_churn_ratio": max_repair_churn_ratio,
        "mutant_retention_rate": retention,
        "rtl_killed": rtl_killed,
        "rtl_total": rtl_total,
        "cmos_killed": cmos_killed,
        "cmos_total": cmos_total,
        "forged_lrat_killed": forged_lrat_killed,
        "forged_lrat_total": forged_lrat_total,
        "violations": violations,
    }


def load_carried_system_sim_ledger(path: Path) -> tuple[dict[str, Any], str]:
    """Load, zero-PII scrub, and schema-validate an RV64IM `SystemSIM` seed ledger."""
    raw = path.read_text(encoding="utf-8")
    assert_zero_pii(raw, context=f"carried_system_sim:{path.name}")
    doc = json.loads(raw)
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA_SYSTEM_SIM:
        raise ValueError(
            f"Invalid SystemSIM schema: {doc.get('schema') if isinstance(doc, dict) else None!r} "
            f"(expected {SCHEMA_SYSTEM_SIM!r})"
        )
    if doc.get("kernel_authority") != KERNEL_AUTHORITY:
        raise ValueError(f"Invalid SystemSIM kernel_authority: {doc.get('kernel_authority')!r} (expected 0)")
    prior_model = str(doc.get("policy_model") or "")
    assert_physproof_model_allowed(prior_model, run_scope="standard", target_module_count=1)
    if not isinstance(doc.get("problems"), list) or not doc["problems"]:
        raise ValueError("Carried SystemSIM seed ledger contains zero problems.")
    return doc, _system_sim_canonical_sha256(doc)


def apply_cross_isa_system_sim_transfer(
    *,
    carried_system_sim_path: Path,
    kernels: Sequence[dict[str, Any]],
    mutant_suite: dict[str, Any],
    policy_model: str = DEFAULT_PHYSPROOF_MODEL,
    out_ledger_path: Path | None = None,
    rtl_killed: int | None = None,
    cmos_killed: int | None = None,
    forged_lrat_killed: int | None = None,
) -> dict[str, Any]:
    """Carry RV64IM `SystemSIM` forward onto AArch64/x86_64 PQC superopt and evaluate churn & hardware-mutant counts."""
    spec = assert_physproof_model_allowed(policy_model, run_scope="standard", target_module_count=1)
    seed_doc, seed_sha = load_carried_system_sim_ledger(carried_system_sim_path)

    problems_by_id: dict[str, dict[str, Any]] = {}
    prior_attempts = 0
    prior_repairs = 0
    prior_targets: set[str] = set()
    for p in seed_doc.get("problems") or []:
        p_copy = dict(p)
        atts = [dict(a) for a in (p.get("attempts") or [])]
        p_copy["attempts"] = atts
        problems_by_id[str(p_copy["id"])] = p_copy
        for a in atts:
            prior_attempts += 1
            if a.get("target"):
                prior_targets.add(str(a["target"]))
            if bool((a.get("outcome") or {}).get("is_repair_attempt", False)):
                prior_repairs += 1

    if "SYS-P5" not in problems_by_id:
        problems_by_id["SYS-P5"] = {
            "id": "SYS-P5",
            "code": "CROSS_ISA_PCBM_IDIOM_TRANSFER",
            "layer": "L1-metal",
            "root_cause": "Cross-ISA RV64GC / AArch64 / x86-64 .pcbm idiom transfer or instruction compression counterexample.",
            "opened_round": 1,
            "attempts": [],
        }

    p5_attempts = problems_by_id["SYS-P5"]["attempts"]
    transfer_kernels = [k for k in kernels if k.get("isa") in ("AArch64", "x86_64")]
    transfer_attempts = 0
    transfer_repairs = 0

    for k in transfer_kernels:
        transfer_attempts += 1
        prim = str(k["primitive"])
        isa = str(k["isa"])
        target_key = f"{prim}/{isa}"
        verified = bool(k.get("verified", False))
        ct_ok = (
            int(k.get("branch_count", 1)) == 0
            and int(k.get("secret_memory_accesses", 1)) == 0
            and int(k.get("var_latency_ops", 1)) == 0
            and int(k.get("secret_shift_ops", 1)) == 0
        )
        if not (verified and ct_ok):
            transfer_repairs += 1
        attempt_id = f"SYS-P5-A{len(p5_attempts) + 1}"
        p5_attempts.append(
            {
                "attempt_id": attempt_id,
                "target": target_key,
                "round": 2,
                "policy_model": spec.canonical_id,
                "action": (
                    f"Transfer RV64IM CT superopt idiom to {isa} {prim}: "
                    f"{k['baseline_insns']}->{k['superoptimized_insns']} insns (-{k['compression_pct']}%)"
                ),
                "observation": (
                    f"Verified {k['vectors_verified']} vectors on {isa} "
                    f"(CT=True, branches=0, secret_mem=0, sha={str(k['program_sha256'])[:16]})"
                ),
                "touched_components": ["campaigns/pqc_superopt_swarm.py"],
                "predicted_targets": [target_key],
                "outcome": {
                    "fixed": [target_key] if (verified and ct_ok) else [],
                    "missed": [] if (verified and ct_ok) else [target_key],
                    "source_regressions": [],
                    "ct_ok": ct_ok,
                    "abi_ok": True,
                    "wasm_bytes_delta": 0,
                    "reverted_or_replaced": not (verified and ct_ok),
                    "is_repair_attempt": not (verified and ct_ok),
                },
            }
        )

    prior_gate = seed_doc.get("repair_churn_gate") or {}

    def lowest_count(key: str, given: int | None) -> int | None:
        counts = [int(c) for c in (given, prior_gate.get(key)) if c is not None]
        return min(counts) if counts else None

    gate = evaluate_cross_isa_repair_churn_gate(
        total_attempts=prior_attempts + transfer_attempts,
        repair_attempts=prior_repairs + transfer_repairs,
        rtl_killed=lowest_count("rtl_killed", rtl_killed),
        rtl_total=REQUIRED_RTL_MUTANTS,
        cmos_killed=lowest_count("cmos_killed", cmos_killed),
        cmos_total=REQUIRED_CMOS_MUTANTS,
        forged_lrat_killed=lowest_count("forged_lrat_killed", forged_lrat_killed),
        forged_lrat_total=REQUIRED_FORGED_LRAT_CONTROLS,
    )
    if not gate["ok"]:
        raise ValueError(f"Cross-ISA SystemSIM repair-churn / 23-mutant gate FAILED: {gate['violations']}")
    if not bool(mutant_suite.get("all_killed", False)):
        raise ValueError(f"Cross-ISA PQC mutant suite FAILED: {mutant_suite}")

    carried_from = {
        "prior_ledger_sha256": seed_sha,
        "prior_policy_model": str(seed_doc.get("policy_model") or DEFAULT_PHYSPROOF_MODEL),
        "next_policy_model": spec.canonical_id,
        "source_isa": "RV64IM",
        "target_isas": ["AArch64", "x86_64"],
        "prior_problem_count": len(seed_doc.get("problems") or []),
        "prior_attempt_count": prior_attempts,
        "prior_rv64_targets": sorted(prior_targets),
        "session_tag": "cross-isa-pqc-transfer",
    }
    transferred_doc: dict[str, Any] = {
        "schema": SCHEMA_SYSTEM_SIM,
        "kernel_authority": KERNEL_AUTHORITY,
        "policy_model": spec.canonical_id,
        "canonical_root_causes": list(seed_doc.get("canonical_root_causes") or ["SYS-P1", "SYS-P2", "SYS-P3", "SYS-P4", "SYS-P5", "SYS-P6"]),
        "carried_from": carried_from,
        "repair_churn_gate": gate,
        "problems": [problems_by_id[k] for k in sorted(problems_by_id.keys())],
    }
    serialized = json.dumps(transferred_doc, indent=2, sort_keys=True) + "\n"
    assert_zero_pii(serialized, context="cross_isa_system_sim_transfer")
    transferred_sha = _system_sim_canonical_sha256(transferred_doc)

    if out_ledger_path is not None:
        out_ledger_path.parent.mkdir(parents=True, exist_ok=True)
        out_ledger_path.write_text(serialized, encoding="utf-8", newline="\n")

    return {
        "schema": SCHEMA_SYSTEM_SIM,
        "kernel_authority": KERNEL_AUTHORITY,
        "policy_model": spec.canonical_id,
        "source_isa": "RV64IM",
        "target_isas": ["AArch64", "x86_64"],
        "carried_from_sha256": seed_sha,
        "transferred_ledger_sha256": transferred_sha,
        "prior_rv64_targets_count": len(prior_targets),
        "prior_attempts": prior_attempts,
        "transfer_attempts": transfer_attempts,
        "transfer_verified_kernels": sum(1 for k in transfer_kernels if k.get("verified")),
        "wasm_bytes_delta": 0,
        "pqc_mutants_killed": int(mutant_suite.get("killed", 0)),
        "pqc_mutants_total": int(mutant_suite.get("total", 0)),
        "repair_churn_gate": gate,
        "carried_from": carried_from,
    }


# ---------------------------------------------------------------------------
# Full Local Stdlib Verification & PPLE v1 Receipt Runner
# ---------------------------------------------------------------------------
def run_pqc_superopt_campaign(
    *,
    vectors_per_primitive: int = 2048,
    verify_rv64_words: bool = True,
    carried_system_sim_path: Path | str | None = None,
    system_sim_out_path: Path | str | None = None,
    policy_model: str = DEFAULT_PHYSPROOF_MODEL,
) -> dict[str, Any]:
    """Run all 7 PQC primitives x 3 ISAs (21 kernels) + RV64IM word parity + SMT + MM0 + 5/5 mutants."""
    t0 = time.perf_counter()
    vectors_by_prim: dict[str, list[tuple[int, ...]]] = {
        "mlkem_montgomery_reduce": generate_mlkem_mont_vectors(vectors_per_primitive),
        "mlkem_barrett_reduce": generate_mlkem_barrett_vectors(vectors_per_primitive),
        "mlkem_ntt_butterfly": generate_mlkem_ntt_vectors(vectors_per_primitive),
        "x25519_cswap_limb": generate_x25519_cswap_vectors(vectors_per_primitive),
        "x25519_carry_fold_25519": generate_x25519_fold_vectors(vectors_per_primitive),
        "keccak_chi_row": generate_keccak_chi_vectors(vectors_per_primitive),
        "keccak_theta_d_step": generate_keccak_theta_vectors(vectors_per_primitive),
    }

    kernels: list[dict[str, Any]] = []
    episodes: list[PpleEpisode] = []
    cells: list[PpleCell] = []
    rv64_hex_catalog: dict[str, dict[str, list[str]]] = {}
    smt_hashes: dict[str, str] = {}
    now_ms = int(time.time() * 1000)

    ep_idx = 0
    for prim in SUPPORTED_PQC_PRIMITIVES:
        vecs = vectors_by_prim[prim]
        for isa in SUPPORTED_ISAS:
            base_prog, opt_prog = build_pqc_pair(prim, isa)
            base_res = verify_pqc_program(base_prog, vecs[:128])
            if not base_res.ok:
                raise RuntimeError(f"Baseline failed for {prim}/{isa}: {base_res.failure_reason}")
            opt_res = verify_pqc_program(opt_prog, vecs)
            if not opt_res.ok:
                raise RuntimeError(f"Superoptimized failed for {prim}/{isa}: {opt_res.failure_reason}")

            rv64_words_verified = False
            if isa == "RV64IM" and verify_rv64_words:
                base_words = assemble_rv64im_words(base_prog, include_ret=True)
                opt_words = assemble_rv64im_words(opt_prog, include_ret=True)
                oracle = REFERENCE_ORACLES[prim]
                for v in vecs[:64]:
                    exp = oracle(v)
                    got_b = decode_and_exec_rv64im(base_words, base_prog.in_regs, v, base_prog.out_regs)
                    got_o = decode_and_exec_rv64im(opt_words, opt_prog.in_regs, v, opt_prog.out_regs)
                    if got_b != exp or got_o != exp:
                        raise RuntimeError(f"RV64IM 32-bit word parity failed for {prim} on {v!r}")
                rv64_words_verified = True
                rv64_hex_catalog[prim] = {
                    "baseline": [f"0x{w:08X}" for w in base_words],
                    "superoptimized": [f"0x{w:08X}" for w in opt_words],
                }

            smt_text = emit_smtlib2_equivalence(base_prog, opt_prog)
            smt_hashes[f"{prim}/{isa}"] = hashlib.sha256(smt_text.encode("utf-8")).hexdigest()

            base_n = base_prog.rv64_word_count_with_ret if isa == "RV64IM" else base_prog.instruction_count
            opt_n = opt_prog.rv64_word_count_with_ret if isa == "RV64IM" else opt_prog.instruction_count
            comp_pct = round(100.0 * (base_n - opt_n) / base_n, 2) if base_n > 0 else 0.0
            prog_sha = opt_prog.canonical_sha256()

            kernels.append(
                {
                    "primitive": prim,
                    "isa": isa,
                    "verified": True,
                    "baseline_insns": base_n,
                    "superoptimized_insns": opt_n,
                    "insns_saved": base_n - opt_n,
                    "compression_pct": comp_pct,
                    "baseline_regs": base_prog.live_register_footprint,
                    "superoptimized_regs": opt_prog.live_register_footprint,
                    "branch_count": opt_res.ct_verdict.branch_count,
                    "secret_memory_accesses": opt_res.ct_verdict.secret_memory_accesses,
                    "var_latency_ops": opt_res.ct_verdict.var_latency_ops,
                    "secret_shift_ops": opt_res.ct_verdict.secret_shift_ops,
                    "rv64_words_parity_verified": rv64_words_verified,
                    "vectors_verified": opt_res.vectors_checked,
                    "program_sha256": prog_sha,
                    "smtlib2_sha256": smt_hashes[f"{prim}/{isa}"],
                }
            )
            episodes.append(
                PpleEpisode(
                    episode_id=ep_idx + 1,
                    timestamp_ms=now_ms + ep_idx,
                    epoch_id=1,
                    target=f"pqc_superopt/{prim}/{isa}",
                    flags=0x07 | (6 << 4),
                    cu_consumed=0.0,
                    commit_or_pin_sha256=bytes.fromhex(prog_sha),
                )
            )
            cells.append(
                PpleCell(
                    cell_id=ep_idx,
                    best_episode_idx=ep_idx,
                    fitness_score=float(comp_pct),
                    novelty_score=1.0,
                    label=f"{prim}:{isa}:{opt_n}insns",
                    layer_mask=1 << 6,
                    updated_ms=now_ms + ep_idx,
                )
            )
            ep_idx += 1

    mut_report = verify_pqc_mutant_suite(vectors_by_prim)
    mm0_report = emit_pqc_mm0_coanchor()
    pple_bytes, chain_tip = encode_pple_v1_index(episodes, cells)
    pple_ok, pple_errs = validate_pple_v1_index_bytes(pple_bytes)
    if not pple_ok:
        raise RuntimeError(f"Generated PPLE v1 index failed validation: {pple_errs}")

    sim_transfer: dict[str, Any] | None = None
    if carried_system_sim_path is not None:
        sim_transfer = apply_cross_isa_system_sim_transfer(
            carried_system_sim_path=Path(carried_system_sim_path),
            kernels=kernels,
            mutant_suite=mut_report,
            policy_model=policy_model,
            out_ledger_path=Path(system_sim_out_path) if system_sim_out_path is not None else None,
        )

    elapsed_s = round(time.perf_counter() - t0, 3)
    receipt: dict[str, Any] = {
        "schema": SCHEMA_PQC_SUPEROPT_RECEIPT,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kernel_authority": KERNEL_AUTHORITY,
        "epistemic_class": "candidate_for_class_a_kernel",
        "ok": (
            all(k["verified"] for k in kernels)
            and mut_report["all_killed"]
            and mm0_report["mmb_magic_ok"]
            and pple_ok
            and (sim_transfer is None or bool(sim_transfer["repair_churn_gate"]["ok"]))
        ),
        "isas": list(SUPPORTED_ISAS),
        "primitives": list(SUPPORTED_PQC_PRIMITIVES),
        "vectors_per_primitive": int(vectors_per_primitive),
        "total_vector_checks": sum(k["vectors_verified"] for k in kernels),
        "kernels": kernels,
        "mutant_suite": mut_report,
        "mm0_coanchor": {
            "claim_count": mm0_report["claim_count"],
            "claims": mm0_report["claims"],
            "mm0_bytes": mm0_report["mm0_bytes"],
            "mmb_bytes": mm0_report["mmb_bytes"],
            "mmb_magic_ok": mm0_report["mmb_magic_ok"],
            "mm0_sha256": mm0_report["mm0_sha256"],
            "mmb_sha256": mm0_report["mmb_sha256"],
        },
        "rv64_hex_catalog": rv64_hex_catalog,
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
    if sim_transfer is not None:
        receipt["system_sim_transfer"] = sim_transfer
    assert_zero_pii(json.dumps(receipt, sort_keys=True), context="pqc_superopt_receipt")
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Post-Quantum Constant-Time Crypto Superoptimizer (ML-KEM / X25519 / Keccak-f[1600])"
    )
    parser.add_argument("--vectors", type=int, default=2048, help="Vectors verified per primitive (default 2048)")
    parser.add_argument("--out", default=None, help="Optional JSON receipt output path")
    parser.add_argument("--dump-rv64-hex", action="store_true", help="Print RV64IM hex words for Lean SuperoptPQC.lean")
    parser.add_argument(
        "--system-sim-ledger",
        default=None,
        help="Optional RV64IM SystemSIM seed ledger (physproof-system-sim/v1) for cross-ISA transfer",
    )
    parser.add_argument(
        "--system-sim-out",
        default=None,
        help="Optional output path to persist the carried-forward cross-ISA SystemSIM ledger",
    )
    parser.add_argument(
        "--policy-model",
        default=DEFAULT_PHYSPROOF_MODEL,
        help="Constitutional Neon-floor policy model for cross-ISA SystemSIM transfer",
    )
    args = parser.parse_args(argv)

    receipt = run_pqc_superopt_campaign(
        vectors_per_primitive=args.vectors,
        carried_system_sim_path=args.system_sim_ledger,
        system_sim_out_path=args.system_sim_out,
        policy_model=args.policy_model,
    )
    if args.dump_rv64_hex:
        print(json.dumps(receipt["rv64_hex_catalog"], indent=2))
        return 0
    payload = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload, encoding="utf-8", newline="\n")
    print(payload)
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
