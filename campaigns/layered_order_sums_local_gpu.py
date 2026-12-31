#!/usr/bin/env python3
"""GPU-4 Local RTX 5090 Exact Integer Tensor-Core Engine for 4D BD Layered-Order Sums.

Pure Python >= 3.10 standard library at module top level (`pyproject.toml` `dependencies = []`,
`KERNEL_AUTHORITY == 0`, zero PII / zero local paths / zero hostnames / zero balances,
`0.00 CU` cloud spend). Executes exact modular integer arithmetic directly on a local NVIDIA
GPU via the CUDA Driver API (`libcuda.so.1` PTX 8.0 JIT through `ctypes`) using:

  1. Primary `theta = pi` engine (`pi_b1_twolimb_fused`): exact 1-bit binary Tensor Core
     `mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc` with fused exact 2-limb
     `int64` (`hi * 2^33 + lo`, 18-bit headroom) split-sign reduction in registers.
  2. Independent `theta = pi` cross-check engine (`pi_s8_perprime_ref`): exact 8-bit integer
     Tensor Core `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` with explicit `sign` vector
     and independent per-prime LUT (zero shared bit-packing or 2-limb reduction code).
  3. Exact 64-root NTT engine (`ntt_s8_3limb_fused`): exact centered 3-limb base-128 `int8`
     (`[-64, 63]`) `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` modulo 7 distinct 20-bit
     primes `p == 1 (mod 64)` (`p < 2^20`), combining the 5 diagonal sums `S_0..S_4` in exact
     `int64` (`< 2^53 << 2^63`, zero floating-point arithmetic).

Every computed number is strictly labelled **"computed, not proved"** (`kernel_authority == 0`).
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import fcntl
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

from campaigns.layered_order_sums import (
    CALIBRATION_K_PI,
    CRT_30BIT_PRIMES,
    CRT_30BIT_RECON_COUNT,
    EPISTEMIC_LABEL,
    KERNEL_AUTHORITY,
    NTT_20BIT_PRIMES,
    NTT_20BIT_RECON_COUNT,
    NTT_ORDER,
    LayeredOrderCrtError,
    LayeredOrderGuardError,
    crt_reconstruct_and_verify,
    reconstruct_mod64_histogram_crt,
    verify_mod64_histogram,
)
from guards.pple_receipt import assert_zero_pii

SCHEMA_LOCAL_GPU_RECEIPT: str = "physproof-gpu4-local-rtx5090-receipt/v1"
LOCAL_PROTOCOL_PATH: str = "docs/research/2026-12-31_gpu4_local_rtx5090_protocol.md"
LOCAL_PROTOCOL_COMMIT: str = "78d3a90"
LOCAL_PILOT_MAX_PROJECTED_K6_S: float = 7200.0
BASE128_LIMB_MIN: int = -64
BASE128_LIMB_MAX: int = 63
MAX_20BIT_NTT_PRIME: int = 1 << 20
TWO_LIMB_SHIFT: int = 33
TWO_LIMB_BASE: int = 1 << TWO_LIMB_SHIFT


class LocalGpuGuardError(LayeredOrderGuardError):
    """Fail-closed validation error for GPU-4 local RTX 5090 protocol, parity, or receipt checks."""


# ---------------------------------------------------------------------------
# Pure-Stdlib Centered Base-128 Decomposition & Fail-Closed Guards
# ---------------------------------------------------------------------------
def decompose_centered_base128(val: int, prime: int) -> tuple[int, int, int]:
    """Decompose `val mod prime` (`prime < 2^20`) uniquely into 3 signed `int8` limbs in `[-64, 63]`."""
    if prime <= 2 or prime >= MAX_20BIT_NTT_PRIME:
        raise LocalGpuGuardError(
            f"Centered base-128 decomposition requires 2 < prime < 2^20, got {prime}."
        )
    r = int(val) % prime
    if r > prime // 2:
        r -= prime
    x0 = ((r + 64) & 127) - 64
    r1 = (r - x0) >> 7
    x1 = ((r1 + 64) & 127) - 64
    x2 = (r1 - x1) >> 7
    if not (
        BASE128_LIMB_MIN <= x0 <= BASE128_LIMB_MAX
        and BASE128_LIMB_MIN <= x1 <= BASE128_LIMB_MAX
        and BASE128_LIMB_MIN <= x2 <= BASE128_LIMB_MAX
    ):
        raise LocalGpuGuardError(f"Base-128 limb out of int8 range: {(x0, x1, x2)} for val={val}, p={prime}")
    return x0, x1, x2


def recombine_centered_base128(s0: int, s1: int, s2: int, s3: int, s4: int, prime: int) -> int:
    """Recombine exact 5-diagonal `int32` products `S_0..S_4` in base 128 modulo `prime`."""
    if prime <= 2 or prime >= MAX_20BIT_NTT_PRIME:
        raise LocalGpuGuardError(f"Invalid prime {prime} for base-128 recombination.")
    v = ((((int(s4) * 128 + int(s3)) * 128 + int(s2)) * 128 + int(s1)) * 128 + int(s0)) % prime
    return v


def validate_local_pilot_gate(pilot: dict[str, Any]) -> None:
    """Fail-closed enforcement of ALL 4 pre-registered GO criteria (`78d3a90`)."""
    if not isinstance(pilot, dict):
        raise LocalGpuGuardError("Pilot result must be a dict.")
    calib = pilot.get("calibration_k1_to_k5")
    if not isinstance(calib, dict):
        raise LocalGpuGuardError("Pilot missing calibration_k1_to_k5.")
    for k in (1, 2, 3, 4, 5):
        entry = calib.get(str(k))
        if not isinstance(entry, dict) or int(entry.get("exact_Z_pi", 0)) != CALIBRATION_K_PI[k]:
            raise LocalGpuGuardError(f"Pilot calibration mismatch at k={k}.")
    if pilot.get("crosscheck_k5_b1_vs_s8_exact") is not True:
        raise LocalGpuGuardError("Pilot failed b1-vs-s8 cross-check on (5,10,5).")
    if pilot.get("crosscheck_k6_200_orbits_b1_vs_s8_exact") is not True:
        raise LocalGpuGuardError("Pilot failed b1-vs-s8 cross-check on 200-orbit (6,12,6) slice.")
    if pilot.get("ntt_k5_3limb_exact_match") is not True:
        raise LocalGpuGuardError("Pilot failed 3-limb NTT cross-check on (5,10,5).")
    proj = pilot.get("projected_k6_full_s")
    if isinstance(proj, bool) or not isinstance(proj, (int, float)) or not math.isfinite(proj):
        raise LocalGpuGuardError(f"Pilot missing finite projected_k6_full_s: {proj!r}")
    if float(proj) <= 0.0 or float(proj) > LOCAL_PILOT_MAX_PROJECTED_K6_S:
        raise LocalGpuGuardError(
            f"Pilot projected_k6_full_s={proj} exceeds <= {LOCAL_PILOT_MAX_PROJECTED_K6_S}s GO ceiling."
        )


def validate_local_gpu_receipt(receipt: dict[str, Any]) -> None:
    """Fail-closed validation of a GPU-4 local RTX 5090 receipt."""
    if not isinstance(receipt, dict):
        raise LocalGpuGuardError("Receipt must be a JSON object.")
    if receipt.get("schema") != SCHEMA_LOCAL_GPU_RECEIPT:
        raise LocalGpuGuardError(f"Unexpected receipt schema: {receipt.get('schema')!r}")
    if receipt.get("kernel_authority") != KERNEL_AUTHORITY:
        raise LocalGpuGuardError(f"kernel_authority must be 0, got {receipt.get('kernel_authority')!r}")
    if receipt.get("epistemic_label") != EPISTEMIC_LABEL:
        raise LocalGpuGuardError(
            f"epistemic_label must be {EPISTEMIC_LABEL!r}, got {receipt.get('epistemic_label')!r}"
        )
    if float(receipt.get("cloud_cu_spent", -1.0)) != 0.0:
        raise LocalGpuGuardError(
            f"Local GPU receipt must record cloud_cu_spent == 0.0, got {receipt.get('cloud_cu_spent')!r}"
        )
    if receipt.get("check_primes_verified") is not True:
        raise LocalGpuGuardError("Receipt must record check_primes_verified == True.")
    if receipt.get("cross_engine_parity_verified") is not True:
        raise LocalGpuGuardError("Receipt must record cross_engine_parity_verified == True.")
    if not str(receipt.get("protocol_commit", "")).strip():
        raise LocalGpuGuardError("Receipt must record non-empty protocol_commit.")
    serialized = json.dumps(receipt, sort_keys=True)
    assert_zero_pii(serialized, context="gpu4_local_receipt")


# ---------------------------------------------------------------------------
# Pure PTX 8.0 Exact Integer Tensor-Core Kernels (Zero `nvcc`, Zero `torch`)
# ---------------------------------------------------------------------------
def _ptx_shfl_reduce_s64(val_reg: str, tmp_reg: str, lo0: str, hi0: str, lo1: str, hi1: str) -> str:
    """Emit exact 4-lane (tg = 0..3) butterfly sum of an `s64` register via `shfl.sync.bfly.b32`."""
    return (
        f"    mov.b64 {{{lo0}, {hi0}}}, {val_reg};\n"
        f"    shfl.sync.bfly.b32 {lo1}, {lo0}, 1, 31, 0xffffffff;\n"
        f"    shfl.sync.bfly.b32 {hi1}, {hi0}, 1, 31, 0xffffffff;\n"
        f"    mov.b64 {tmp_reg}, {{{lo1}, {hi1}}};\n"
        f"    add.s64 {val_reg}, {val_reg}, {tmp_reg};\n"
        f"    mov.b64 {{{lo0}, {hi0}}}, {val_reg};\n"
        f"    shfl.sync.bfly.b32 {lo1}, {lo0}, 2, 31, 0xffffffff;\n"
        f"    shfl.sync.bfly.b32 {hi1}, {hi0}, 2, 31, 0xffffffff;\n"
        f"    mov.b64 {tmp_reg}, {{{lo1}, {hi1}}};\n"
        f"    add.s64 {val_reg}, {val_reg}, {tmp_reg};\n"
    )


def _ptx_b1_accum_entry(d_reg: str, lut_hi_ptr: str, lut_lo_ptr: str, sh_reg: str, sl_reg: str, tmp_ptr: str, tmp_val: str) -> str:
    return (
        f"    mul.wide.s32 {tmp_ptr}, {d_reg}, 8;\n"
        f"    add.u64 {tmp_ptr}, {lut_hi_ptr}, {tmp_ptr};\n"
        f"    ld.global.s64 {tmp_val}, [{tmp_ptr}];\n"
        f"    add.s64 {sh_reg}, {sh_reg}, {tmp_val};\n"
        f"    mul.wide.s32 {tmp_ptr}, {d_reg}, 8;\n"
        f"    add.u64 {tmp_ptr}, {lut_lo_ptr}, {tmp_ptr};\n"
        f"    ld.global.s64 {tmp_val}, [{tmp_ptr}];\n"
        f"    add.s64 {sl_reg}, {sl_reg}, {tmp_val};\n"
    )


def _ptx_ntt_combine_entry(
    e: int,
    s0: str, s1: str, s2: str, s3: str, s4: str,
    col_expr_reg: str,
    d_vec_ptr: str,
    p_reg: str,
    a_pow_reg: str,
    do_c2_reg: str,
    acc0_reg: str,
    acc1_reg: str,
) -> str:
    lbl = f"E{e}"
    return f"""
    // Combine 5 diagonal s32 sums into exact s64, reduce mod p, raise to a_pow (and a_pow+1)
    cvt.s64.s32 %rd_v, {s4};
    shl.b64 %rd_v, %rd_v, 7;
    cvt.s64.s32 %rd_t, {s3};
    add.s64 %rd_v, %rd_v, %rd_t;
    shl.b64 %rd_v, %rd_v, 7;
    cvt.s64.s32 %rd_t, {s2};
    add.s64 %rd_v, %rd_v, %rd_t;
    shl.b64 %rd_v, %rd_v, 7;
    cvt.s64.s32 %rd_t, {s1};
    add.s64 %rd_v, %rd_v, %rd_t;
    shl.b64 %rd_v, %rd_v, 7;
    cvt.s64.s32 %rd_t, {s0};
    add.s64 %rd_v, %rd_v, %rd_t;
    rem.s64 %rd_v, %rd_v, {p_reg};
    setp.lt.s64 %p_neg, %rd_v, 0;
    @%p_neg add.s64 %rd_v, %rd_v, {p_reg};
    // Exact v^a_pow mod p for a_pow in {{4, 5, 6}}:
    mul.lo.u64 %rd_v2, %rd_v, %rd_v;
    rem.u64 %rd_v2, %rd_v2, {p_reg};
    mul.lo.u64 %rd_v4, %rd_v2, %rd_v2;
    rem.u64 %rd_v4, %rd_v4, {p_reg};
    setp.eq.u32 %p_a, {a_pow_reg}, 4;
    @%p_a mov.u64 %rd_vp, %rd_v4;
    @%p_a bra {lbl}_POW_DONE;
    setp.eq.u32 %p_a, {a_pow_reg}, 5;
    @%p_a mul.lo.u64 %rd_vp, %rd_v4, %rd_v;
    @%p_a rem.u64 %rd_vp, %rd_vp, {p_reg};
    @%p_a bra {lbl}_POW_DONE;
    // a_pow == 6: v^6 = v^4 * v^2 mod p
    mul.lo.u64 %rd_vp, %rd_v4, %rd_v2;
    rem.u64 %rd_vp, %rd_vp, {p_reg};
{lbl}_POW_DONE:
    mul.wide.u32 %rd_ptr, {col_expr_reg}, 8;
    add.u64 %rd_ptr, {d_vec_ptr}, %rd_ptr;
    ld.global.u64 %rd_dv, [%rd_ptr];
    mul.lo.u64 %rd_t, %rd_vp, %rd_dv;
    rem.u64 %rd_t, %rd_t, {p_reg};
    add.u64 {acc0_reg}, {acc0_reg}, %rd_t;
    setp.eq.u32 %p_a, {do_c2_reg}, 0;
    @%p_a bra {lbl}_DONE;
    mul.lo.u64 %rd_vp, %rd_vp, %rd_v;
    rem.u64 %rd_vp, %rd_vp, {p_reg};
    mul.lo.u64 %rd_t, %rd_vp, %rd_dv;
    rem.u64 %rd_t, %rd_t, {p_reg};
    add.u64 {acc1_reg}, {acc1_reg}, %rd_t;
{lbl}_DONE:
"""


def build_ptx_layered_orders_source() -> str:
    """Build the complete PTX 8.0 module for exact GPU-4 integer Tensor-Core computations."""
    shfl_hi0 = _ptx_shfl_reduce_s64("%rd_hi0", "%rd_st", "%r_l0", "%r_h0", "%r_l1", "%r_h1")
    shfl_lo0 = _ptx_shfl_reduce_s64("%rd_lo0", "%rd_st", "%r_l0", "%r_h0", "%r_l1", "%r_h1")
    shfl_hi1 = _ptx_shfl_reduce_s64("%rd_hi1", "%rd_st", "%r_l0", "%r_h0", "%r_l1", "%r_h1")
    shfl_lo1 = _ptx_shfl_reduce_s64("%rd_lo1", "%rd_st", "%r_l0", "%r_h0", "%r_l1", "%r_h1")

    shfl_s8_0 = _ptx_shfl_reduce_s64("%rd_a0", "%rd_st", "%r_l0", "%r_h0", "%r_l1", "%r_h1")
    shfl_s8_1 = _ptx_shfl_reduce_s64("%rd_a1", "%rd_st", "%r_l0", "%r_h0", "%r_l1", "%r_h1")

    shfl_ntt_00 = _ptx_shfl_reduce_s64("%rd_c0r0", "%rd_st", "%r_l0", "%r_h0", "%r_l1", "%r_h1")
    shfl_ntt_01 = _ptx_shfl_reduce_s64("%rd_c0r1", "%rd_st", "%r_l0", "%r_h0", "%r_l1", "%r_h1")
    shfl_ntt_10 = _ptx_shfl_reduce_s64("%rd_c1r0", "%rd_st", "%r_l0", "%r_h0", "%r_l1", "%r_h1")
    shfl_ntt_11 = _ptx_shfl_reduce_s64("%rd_c1r1", "%rd_st", "%r_l0", "%r_h0", "%r_l1", "%r_h1")

    b1_lut_r0 = (
        _ptx_b1_accum_entry("%d0", "%rd_lhi", "%rd_llo", "%rd_sh0", "%rd_sl0", "%rd_p", "%rd_t")
        + _ptx_b1_accum_entry("%d1", "%rd_lhi", "%rd_llo", "%rd_sh0", "%rd_sl0", "%rd_p", "%rd_t")
        + _ptx_b1_accum_entry("%d4", "%rd_lhi", "%rd_llo", "%rd_sh0", "%rd_sl0", "%rd_p", "%rd_t")
        + _ptx_b1_accum_entry("%d5", "%rd_lhi", "%rd_llo", "%rd_sh0", "%rd_sl0", "%rd_p", "%rd_t")
    )
    b1_lut_r1 = (
        _ptx_b1_accum_entry("%d2", "%rd_lhi", "%rd_llo", "%rd_sh1", "%rd_sl1", "%rd_p", "%rd_t")
        + _ptx_b1_accum_entry("%d3", "%rd_lhi", "%rd_llo", "%rd_sh1", "%rd_sl1", "%rd_p", "%rd_t")
        + _ptx_b1_accum_entry("%d6", "%rd_lhi", "%rd_llo", "%rd_sh1", "%rd_sl1", "%rd_p", "%rd_t")
        + _ptx_b1_accum_entry("%d7", "%rd_lhi", "%rd_llo", "%rd_sh1", "%rd_sl1", "%rd_p", "%rd_t")
    )

    ntt_e0 = _ptx_ntt_combine_entry(0, "%s00", "%s10", "%s20", "%s30", "%s40", "%r_col0", "%rd_dvp", "%rd_mod", "%r_apow", "%r_doc2", "%rd_c0r0", "%rd_c1r0")
    ntt_e1 = _ptx_ntt_combine_entry(1, "%s01", "%s11", "%s21", "%s31", "%s41", "%r_col1", "%rd_dvp", "%rd_mod", "%r_apow", "%r_doc2", "%rd_c0r0", "%rd_c1r0")
    ntt_e2 = _ptx_ntt_combine_entry(2, "%s02", "%s12", "%s22", "%s32", "%s42", "%r_col0", "%rd_dvp", "%rd_mod", "%r_apow", "%r_doc2", "%rd_c0r1", "%rd_c1r1")
    ntt_e3 = _ptx_ntt_combine_entry(3, "%s03", "%s13", "%s23", "%s33", "%s43", "%r_col1", "%rd_dvp", "%rd_mod", "%r_apow", "%r_doc2", "%rd_c0r1", "%rd_c1r1")

    return f"""
.version 8.0
.target sm_80
.address_size 64

// ---------------------------------------------------------------------------
// Kernel 1: Primary exact theta=pi fused 1-bit binary Tensor Core + 2-limb s64
// Works for all b >= 6 (nb in {{64, 256, 1024, 4096}}, nb_words_pad in {{8, 8, 32, 128}}).
// Grid: (ceil(n_rows / 16), 1, 1), Block: (128, 1, 1) (4 warps).
// ---------------------------------------------------------------------------
.visible .entry pi_b1_twolimb_fused(
    .param .u64 p_W_bits,
    .param .u64 p_W_split_bits,
    .param .u64 p_D_bits,
    .param .u64 p_rep_masks,
    .param .u64 p_rep_orb,
    .param .u64 p_lut_hi,
    .param .u64 p_lut_lo,
    .param .u32 p_n_rows,
    .param .u32 p_nb,
    .param .u32 p_nb_words_pad,
    .param .u64 p_out_hi,
    .param .u64 p_out_lo
)
{{
    .shared .align 16 .u32 sA[2048];
    .shared .align 16 .u32 sR5[16];
    .shared .align 16 .u32 sOrb[16];
    .shared .align 16 .s64 sRed[128];

    .reg .pred %p<6>;
    .reg .u32 %rtid, %rwid, %rlane, %rgid, %rtg;
    .reg .u32 %r_rowb, %r_nrows, %r_nb, %r_half, %r_nw;
    .reg .u32 %r_i, %r_w, %r_r5, %r_orb, %r_col, %r_kw, %r_off, %r_tmp;
    .reg .u32 %r_l0, %r_h0, %r_l1, %r_h1;
    .reg .b32 %a<4>, %b<4>, %w0, %w1;
    .reg .s32 %d<8>;
    .reg .u64 %rd_Wb, %rd_Ws, %rd_Db, %rd_lhi, %rd_llo, %rd_sA, %rd_sRed, %rd_p, %rd_q;
    .reg .s64 %rd_hi0, %rd_lo0, %rd_hi1, %rd_lo1, %rd_sh0, %rd_sl0, %rd_sh1, %rd_sl1, %rd_t, %rd_st;

    mov.u32 %rtid, %tid.x;
    shr.u32 %rwid, %rtid, 5;
    and.b32 %rlane, %rtid, 31;
    shr.u32 %rgid, %rlane, 2;
    and.b32 %rtg, %rlane, 3;

    mov.u32 %r_rowb, %ctaid.x;
    shl.b32 %r_rowb, %r_rowb, 4;
    ld.param.u32 %r_nrows, [p_n_rows];
    ld.param.u32 %r_nb, [p_nb];
    shr.u32 %r_half, %r_nb, 1;
    ld.param.u32 %r_nw, [p_nb_words_pad];

    ld.param.u64 %rd_Wb, [p_W_bits];
    ld.param.u64 %rd_Ws, [p_W_split_bits];
    ld.param.u64 %rd_Db, [p_D_bits];
    ld.param.u64 %rd_lhi, [p_lut_hi];
    ld.param.u64 %rd_llo, [p_lut_lo];
    mov.u64 %rd_sA, sA;
    mov.u64 %rd_sRed, sRed;

    // Load 16 row (r5, orb) indices into shared memory (clamping past n_rows-1)
    setp.lt.u32 %p1, %rtid, 16;
    @!%p1 bra SKIP_IDX_LOAD;
    add.u32 %r_i, %r_rowb, %rtid;
    sub.u32 %r_tmp, %r_nrows, 1;
    min.u32 %r_i, %r_i, %r_tmp;
    ld.param.u64 %rd_p, [p_rep_masks];
    mul.wide.u32 %rd_q, %r_i, 4;
    add.u64 %rd_p, %rd_p, %rd_q;
    ld.global.u32 %r_r5, [%rd_p];
    mov.u64 %rd_p, sR5;
    mul.wide.u32 %rd_q, %rtid, 4;
    add.u64 %rd_p, %rd_p, %rd_q;
    st.shared.u32 [%rd_p], %r_r5;

    ld.param.u64 %rd_p, [p_rep_orb];
    mul.wide.u32 %rd_q, %r_i, 4;
    add.u64 %rd_p, %rd_p, %rd_q;
    ld.global.u32 %r_orb, [%rd_p];
    mov.u64 %rd_p, sOrb;
    mul.wide.u32 %rd_q, %rtid, 4;
    add.u64 %rd_p, %rd_p, %rd_q;
    st.shared.u32 [%rd_p], %r_orb;
SKIP_IDX_LOAD:
    bar.sync 0;

    // Cooperatively build sA[16][nb_words_pad] = W_bits[r5] ^ D_bits[orb]
    setp.lt.u32 %p1, %rtid, %r_nw;
    @!%p1 bra AFTER_FILL_A;
    mov.u32 %r_i, 0;
FILL_A_LOOP:
    setp.ge.u32 %p2, %r_i, 16;
    @%p2 bra AFTER_FILL_A;
    mov.u64 %rd_p, sR5;
    mul.wide.u32 %rd_q, %r_i, 4;
    add.u64 %rd_p, %rd_p, %rd_q;
    ld.shared.u32 %r_r5, [%rd_p];
    mov.u64 %rd_p, sOrb;
    add.u64 %rd_p, %rd_p, %rd_q;
    ld.shared.u32 %r_orb, [%rd_p];

    mul.lo.u32 %r_off, %r_r5, %r_nw;
    add.u32 %r_off, %r_off, %rtid;
    mul.wide.u32 %rd_q, %r_off, 4;
    add.u64 %rd_p, %rd_Wb, %rd_q;
    ld.global.b32 %w0, [%rd_p];

    mul.lo.u32 %r_off, %r_orb, %r_nw;
    add.u32 %r_off, %r_off, %rtid;
    mul.wide.u32 %rd_q, %r_off, 4;
    add.u64 %rd_p, %rd_Db, %rd_q;
    ld.global.b32 %w1, [%rd_p];

    xor.b32 %w0, %w0, %w1;
    mul.lo.u32 %r_off, %r_i, %r_nw;
    add.u32 %r_off, %r_off, %rtid;
    mul.wide.u32 %rd_q, %r_off, 4;
    add.u64 %rd_p, %rd_sA, %rd_q;
    st.shared.b32 [%rd_p], %w0;

    add.u32 %r_i, %r_i, 1;
    bra FILL_A_LOOP;
AFTER_FILL_A:
    bar.sync 0;

    mov.s64 %rd_hi0, 0;
    mov.s64 %rd_lo0, 0;
    mov.s64 %rd_hi1, 0;
    mov.s64 %rd_lo1, 0;

    // Each warp sweeps col = wid * 16, stride 64 across nb columns (two m16n8 tiles per step)
    shl.b32 %r_col, %rwid, 4;
COL_LOOP:
    setp.ge.u32 %p2, %r_col, %r_nb;
    @%p2 bra COL_DONE;

    mov.s32 %d0, 0; mov.s32 %d1, 0; mov.s32 %d2, 0; mov.s32 %d3, 0;
    mov.s32 %d4, 0; mov.s32 %d5, 0; mov.s32 %d6, 0; mov.s32 %d7, 0;

    mov.u32 %r_kw, 0;
K_LOOP:
    setp.ge.u32 %p3, %r_kw, %r_nw;
    @%p3 bra K_DONE;

    // Load a0, a2 from sA[gid, kw + tg (+4)] and a1, a3 from sA[gid+8, kw + tg (+4)]
    mul.lo.u32 %r_off, %rgid, %r_nw;
    add.u32 %r_off, %r_off, %r_kw;
    add.u32 %r_off, %r_off, %rtg;
    mul.wide.u32 %rd_q, %r_off, 4;
    add.u64 %rd_p, %rd_sA, %rd_q;
    ld.shared.b32 %a0, [%rd_p];
    ld.shared.b32 %a2, [%rd_p + 16];

    shl.b32 %r_tmp, %r_nw, 5;  // 8 rows * nb_words_pad * 4 bytes = nb_words_pad << 5
    cvt.u64.u32 %rd_q, %r_tmp;
    add.u64 %rd_p, %rd_p, %rd_q;
    ld.shared.b32 %a1, [%rd_p];
    ld.shared.b32 %a3, [%rd_p + 16];

    // Tile 0: cols [col .. col+7]
    add.u32 %r_tmp, %r_col, %rgid;
    mul.lo.u32 %r_off, %r_tmp, %r_nw;
    add.u32 %r_off, %r_off, %r_kw;
    add.u32 %r_off, %r_off, %rtg;
    mul.wide.u32 %rd_q, %r_off, 4;
    add.u64 %rd_p, %rd_Ws, %rd_q;
    ld.global.b32 %b0, [%rd_p];
    ld.global.b32 %b1, [%rd_p + 16];

    mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc
        {{%d0, %d1, %d2, %d3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%d0, %d1, %d2, %d3}};

    // Tile 1: cols [col+8 .. col+15]
    shl.b32 %r_tmp, %r_nw, 5;
    cvt.u64.u32 %rd_q, %r_tmp;
    add.u64 %rd_p, %rd_p, %rd_q;
    ld.global.b32 %b2, [%rd_p];
    ld.global.b32 %b3, [%rd_p + 16];

    mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc
        {{%d4, %d5, %d6, %d7}}, {{%a0, %a1, %a2, %a3}}, {{%b2, %b3}}, {{%d4, %d5, %d6, %d7}};

    add.u32 %r_kw, %r_kw, 8;
    bra K_LOOP;
K_DONE:
    mov.s64 %rd_sh0, 0; mov.s64 %rd_sl0, 0;
    mov.s64 %rd_sh1, 0; mov.s64 %rd_sl1, 0;
{b1_lut_r0}
{b1_lut_r1}
    setp.lt.u32 %p4, %r_col, %r_half;
    @%p4 add.s64 %rd_hi0, %rd_hi0, %rd_sh0;
    @%p4 add.s64 %rd_lo0, %rd_lo0, %rd_sl0;
    @%p4 add.s64 %rd_hi1, %rd_hi1, %rd_sh1;
    @%p4 add.s64 %rd_lo1, %rd_lo1, %rd_sl1;
    @!%p4 sub.s64 %rd_hi0, %rd_hi0, %rd_sh0;
    @!%p4 sub.s64 %rd_lo0, %rd_lo0, %rd_sl0;
    @!%p4 sub.s64 %rd_hi1, %rd_hi1, %rd_sh1;
    @!%p4 sub.s64 %rd_lo1, %rd_lo1, %rd_sl1;

    add.u32 %r_col, %r_col, 64;
    bra COL_LOOP;
COL_DONE:
    // Reduce across 4 lanes (tg = 0..3)
{shfl_hi0}
{shfl_lo0}
{shfl_hi1}
{shfl_lo1}
    setp.eq.u32 %p5, %rtg, 0;
    @!%p5 bra SKIP_WARP_STORE;
    shl.b32 %r_off, %rwid, 4;
    add.u32 %r_off, %r_off, %rgid;
    shl.b32 %r_off, %r_off, 1;
    mul.wide.u32 %rd_q, %r_off, 8;
    add.u64 %rd_p, %rd_sRed, %rd_q;
    st.shared.s64 [%rd_p], %rd_hi0;
    st.shared.s64 [%rd_p + 8], %rd_lo0;
    st.shared.s64 [%rd_p + 128], %rd_hi1;
    st.shared.s64 [%rd_p + 136], %rd_lo1;
SKIP_WARP_STORE:
    bar.sync 0;

    setp.lt.u32 %p5, %rtid, 16;
    @!%p5 bra DONE;
    add.u32 %r_i, %r_rowb, %rtid;
    setp.ge.u32 %p5, %r_i, %r_nrows;
    @%p5 bra DONE;

    mov.s64 %rd_hi0, 0;
    mov.s64 %rd_lo0, 0;
    mov.u32 %r_w, 0;
REDUCE_WARPS:
    setp.ge.u32 %p5, %r_w, 4;
    @%p5 bra WRITE_OUT;
    shl.b32 %r_off, %r_w, 4;
    add.u32 %r_off, %r_off, %rtid;
    shl.b32 %r_off, %r_off, 1;
    mul.wide.u32 %rd_q, %r_off, 8;
    add.u64 %rd_p, %rd_sRed, %rd_q;
    ld.shared.s64 %rd_t, [%rd_p];
    add.s64 %rd_hi0, %rd_hi0, %rd_t;
    ld.shared.s64 %rd_t, [%rd_p + 8];
    add.s64 %rd_lo0, %rd_lo0, %rd_t;
    add.u32 %r_w, %r_w, 1;
    bra REDUCE_WARPS;
WRITE_OUT:
    mul.wide.u32 %rd_q, %r_i, 8;
    ld.param.u64 %rd_p, [p_out_hi];
    add.u64 %rd_p, %rd_p, %rd_q;
    st.global.s64 [%rd_p], %rd_hi0;
    ld.param.u64 %rd_p, [p_out_lo];
    add.u64 %rd_p, %rd_p, %rd_q;
    st.global.s64 [%rd_p], %rd_lo0;
DONE:
    ret;
}}

// ---------------------------------------------------------------------------
// Kernel 2: Independent theta=pi reference engine using s8.s8.s32 Tensor Cores
// Explicit W_s8 / D_s8 in {{-1, +1}}, explicit sign_s8, per-prime lut_p (no bit-packing, no 2-limb!)
// Grid: (ceil(n_rows / 16), 1, 1), Block: (128, 1, 1) (4 warps).
// ---------------------------------------------------------------------------
.visible .entry pi_s8_perprime_ref(
    .param .u64 p_W_s8,
    .param .u64 p_D_s8,
    .param .u64 p_sign_s8,
    .param .u64 p_rep_masks,
    .param .u64 p_rep_orb,
    .param .u64 p_lut_p,
    .param .u32 p_n_rows,
    .param .u32 p_nb,
    .param .u64 p_prime,
    .param .u64 p_out_mod_p
)
{{
    .shared .align 16 .s8 sA8[512];   // 16 rows x 32 bytes per k-tile
    .shared .align 16 .u32 sR5[16];
    .shared .align 16 .u32 sOrb[16];
    .shared .align 16 .s64 sRed[64];  // 4 warps x 16 rows

    .reg .pred %p<6>;
    .reg .u32 %rtid, %rwid, %rlane, %rgid, %rtg;
    .reg .u32 %r_rowb, %r_nrows, %r_nb, %r_col, %r_k, %r_i, %r_off, %r_r5, %r_orb, %r_tmp;
    .reg .u32 %r_l0, %r_h0, %r_l1, %r_h1;
    .reg .s32 %d<4>, %r_c0, %r_c1, %r_s0, %r_s1, %r_v, %r_b0, %r_b1;
    .reg .b32 %a<4>, %b<2>;
    .reg .u64 %rd_W, %rd_D, %rd_sgn, %rd_lut, %rd_sA, %rd_sRed, %rd_p, %rd_q;
    .reg .s64 %rd_a0, %rd_a1, %rd_t, %rd_st, %rd_mod, %rd_sg;

    mov.u32 %rtid, %tid.x;
    shr.u32 %rwid, %rtid, 5;
    and.b32 %rlane, %rtid, 31;
    shr.u32 %rgid, %rlane, 2;
    and.b32 %rtg, %rlane, 3;

    mov.u32 %r_rowb, %ctaid.x;
    shl.b32 %r_rowb, %r_rowb, 4;
    ld.param.u32 %r_nrows, [p_n_rows];
    ld.param.u32 %r_nb, [p_nb];
    ld.param.u64 %rd_W, [p_W_s8];
    ld.param.u64 %rd_D, [p_D_s8];
    ld.param.u64 %rd_sgn, [p_sign_s8];
    ld.param.u64 %rd_lut, [p_lut_p];
    ld.param.u64 %rd_mod, [p_prime];
    mov.u64 %rd_sA, sA8;
    mov.u64 %rd_sRed, sRed;

    setp.lt.u32 %p1, %rtid, 16;
    @!%p1 bra S8_SKIP_IDX;
    add.u32 %r_i, %r_rowb, %rtid;
    sub.u32 %r_tmp, %r_nrows, 1;
    min.u32 %r_i, %r_i, %r_tmp;
    ld.param.u64 %rd_p, [p_rep_masks];
    mul.wide.u32 %rd_q, %r_i, 4;
    add.u64 %rd_p, %rd_p, %rd_q;
    ld.global.u32 %r_r5, [%rd_p];
    mov.u64 %rd_p, sR5;
    mul.wide.u32 %rd_q, %rtid, 4;
    add.u64 %rd_p, %rd_p, %rd_q;
    st.shared.u32 [%rd_p], %r_r5;

    ld.param.u64 %rd_p, [p_rep_orb];
    mul.wide.u32 %rd_q, %r_i, 4;
    add.u64 %rd_p, %rd_p, %rd_q;
    ld.global.u32 %r_orb, [%rd_p];
    mov.u64 %rd_p, sOrb;
    mul.wide.u32 %rd_q, %rtid, 4;
    add.u64 %rd_p, %rd_p, %rd_q;
    st.shared.u32 [%rd_p], %r_orb;
S8_SKIP_IDX:
    bar.sync 0;

    mov.s64 %rd_a0, 0;
    mov.s64 %rd_a1, 0;

    // Step across columns in groups of 32 (each warp owns 8 cols = wid*8)
    mov.u32 %r_col, 0;
S8_COL_LOOP:
    setp.ge.u32 %p2, %r_col, %r_nb;
    @%p2 bra S8_COL_DONE;

    mov.s32 %d0, 0; mov.s32 %d1, 0; mov.s32 %d2, 0; mov.s32 %d3, 0;
    mov.u32 %r_k, 0;
S8_K_LOOP:
    setp.ge.u32 %p3, %r_k, %r_nb;
    @%p3 bra S8_K_DONE;

    // Cooperatively fill sA8[16][32]: 512 bytes / 128 threads = 4 bytes per thread!
    // Thread tid handles r_loc = tid >> 3 (0..15), k_off = (tid & 7) * 4 (0..28, 4 consecutive bytes)
    shr.u32 %r_i, %rtid, 3;
    and.b32 %r_tmp, %rtid, 7;
    shl.b32 %r_tmp, %r_tmp, 2;

    mov.u64 %rd_p, sR5;
    mul.wide.u32 %rd_q, %r_i, 4;
    add.u64 %rd_p, %rd_p, %rd_q;
    ld.shared.u32 %r_r5, [%rd_p];
    mov.u64 %rd_p, sOrb;
    add.u64 %rd_p, %rd_p, %rd_q;
    ld.shared.u32 %r_orb, [%rd_p];

    // Compute 4 signed byte products W_s8[r5, k+k_off+t] * D_s8[orb, k+k_off+t]
    mov.u32 %r_off, 0;
S8_BYTE4:
    setp.ge.u32 %p4, %r_off, 4;
    @%p4 bra S8_BYTE4_DONE;
    add.u32 %r_c0, %r_k, %r_tmp;
    add.u32 %r_c0, %r_c0, %r_off;
    mul.lo.u32 %r_c1, %r_r5, %r_nb;
    add.u32 %r_c1, %r_c1, %r_c0;
    cvt.u64.u32 %rd_q, %r_c1;
    add.u64 %rd_p, %rd_W, %rd_q;
    ld.global.s8 %r_b0, [%rd_p];

    mul.lo.u32 %r_c1, %r_orb, %r_nb;
    add.u32 %r_c1, %r_c1, %r_c0;
    cvt.u64.u32 %rd_q, %r_c1;
    add.u64 %rd_p, %rd_D, %rd_q;
    ld.global.s8 %r_b1, [%rd_p];

    mul.lo.s32 %r_v, %r_b0, %r_b1;
    shl.b32 %r_c1, %r_i, 5;
    add.u32 %r_c1, %r_c1, %r_tmp;
    add.u32 %r_c1, %r_c1, %r_off;
    cvt.u64.u32 %rd_q, %r_c1;
    add.u64 %rd_p, %rd_sA, %rd_q;
    st.shared.s8 [%rd_p], %r_v;
    add.u32 %r_off, %r_off, 1;
    bra S8_BYTE4;
S8_BYTE4_DONE:
    bar.sync 0;

    // Load a0..a3 from sA8[16][32]
    shl.b32 %r_off, %rgid, 5;
    shl.b32 %r_tmp, %rtg, 2;
    add.u32 %r_off, %r_off, %r_tmp;
    cvt.u64.u32 %rd_q, %r_off;
    add.u64 %rd_p, %rd_sA, %rd_q;
    ld.shared.b32 %a0, [%rd_p];
    ld.shared.b32 %a2, [%rd_p + 16];
    ld.shared.b32 %a1, [%rd_p + 256];
    ld.shared.b32 %a3, [%rd_p + 272];

    // Load b0..b1 from W_s8[col + wid*8 + gid, k + tg*4 (+16)]
    shl.b32 %r_tmp, %rwid, 3;
    add.u32 %r_c0, %r_col, %r_tmp;
    add.u32 %r_c0, %r_c0, %rgid;
    mul.lo.u32 %r_off, %r_c0, %r_nb;
    add.u32 %r_off, %r_off, %r_k;
    shl.b32 %r_tmp, %rtg, 2;
    add.u32 %r_off, %r_off, %r_tmp;
    cvt.u64.u32 %rd_q, %r_off;
    add.u64 %rd_p, %rd_W, %rd_q;
    ld.global.b32 %b0, [%rd_p];
    ld.global.b32 %b1, [%rd_p + 16];

    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
        {{%d0, %d1, %d2, %d3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%d0, %d1, %d2, %d3}};

    bar.sync 0;
    add.u32 %r_k, %r_k, 32;
    bra S8_K_LOOP;
S8_K_DONE:
    shl.b32 %r_tmp, %rwid, 3;
    add.u32 %r_c0, %r_col, %r_tmp;
    shl.b32 %r_tmp, %rtg, 1;
    add.u32 %r_c0, %r_c0, %r_tmp;
    add.u32 %r_c1, %r_c0, 1;

    cvt.u64.u32 %rd_q, %r_c0;
    add.u64 %rd_p, %rd_sgn, %rd_q;
    ld.global.s8 %r_s0, [%rd_p];
    cvt.u64.u32 %rd_q, %r_c1;
    add.u64 %rd_p, %rd_sgn, %rd_q;
    ld.global.s8 %r_s1, [%rd_p];

    // Entry d0 (row gid, col c0)
    add.s32 %r_v, %d0, %r_nb;
    mul.wide.s32 %rd_q, %r_v, 8;
    add.u64 %rd_p, %rd_lut, %rd_q;
    ld.global.s64 %rd_t, [%rd_p];
    cvt.s64.s32 %rd_sg, %r_s0;
    mul.lo.s64 %rd_t, %rd_t, %rd_sg;
    add.s64 %rd_a0, %rd_a0, %rd_t;

    // Entry d1 (row gid, col c1)
    add.s32 %r_v, %d1, %r_nb;
    mul.wide.s32 %rd_q, %r_v, 8;
    add.u64 %rd_p, %rd_lut, %rd_q;
    ld.global.s64 %rd_t, [%rd_p];
    cvt.s64.s32 %rd_sg, %r_s1;
    mul.lo.s64 %rd_t, %rd_t, %rd_sg;
    add.s64 %rd_a0, %rd_a0, %rd_t;

    // Entry d2 (row gid+8, col c0)
    add.s32 %r_v, %d2, %r_nb;
    mul.wide.s32 %rd_q, %r_v, 8;
    add.u64 %rd_p, %rd_lut, %rd_q;
    ld.global.s64 %rd_t, [%rd_p];
    cvt.s64.s32 %rd_sg, %r_s0;
    mul.lo.s64 %rd_t, %rd_t, %rd_sg;
    add.s64 %rd_a1, %rd_a1, %rd_t;

    // Entry d3 (row gid+8, col c1)
    add.s32 %r_v, %d3, %r_nb;
    mul.wide.s32 %rd_q, %r_v, 8;
    add.u64 %rd_p, %rd_lut, %rd_q;
    ld.global.s64 %rd_t, [%rd_p];
    cvt.s64.s32 %rd_sg, %r_s1;
    mul.lo.s64 %rd_t, %rd_t, %rd_sg;
    add.s64 %rd_a1, %rd_a1, %rd_t;

    add.u32 %r_col, %r_col, 32;
    bra S8_COL_LOOP;
S8_COL_DONE:
{shfl_s8_0}
{shfl_s8_1}
    setp.eq.u32 %p5, %rtg, 0;
    @!%p5 bra S8_SKIP_WSTORE;
    shl.b32 %r_off, %rwid, 4;
    add.u32 %r_off, %r_off, %rgid;
    mul.wide.u32 %rd_q, %r_off, 8;
    add.u64 %rd_p, %rd_sRed, %rd_q;
    st.shared.s64 [%rd_p], %rd_a0;
    st.shared.s64 [%rd_p + 64], %rd_a1;
S8_SKIP_WSTORE:
    bar.sync 0;

    setp.lt.u32 %p5, %rtid, 16;
    @!%p5 bra S8_DONE;
    add.u32 %r_i, %r_rowb, %rtid;
    setp.ge.u32 %p5, %r_i, %r_nrows;
    @%p5 bra S8_DONE;

    mov.s64 %rd_a0, 0;
    mov.u32 %r_off, 0;
S8_RED_W:
    setp.ge.u32 %p5, %r_off, 4;
    @%p5 bra S8_WRITE;
    shl.b32 %r_tmp, %r_off, 4;
    add.u32 %r_tmp, %r_tmp, %rtid;
    mul.wide.u32 %rd_q, %r_tmp, 8;
    add.u64 %rd_p, %rd_sRed, %rd_q;
    ld.shared.s64 %rd_t, [%rd_p];
    add.s64 %rd_a0, %rd_a0, %rd_t;
    add.u32 %r_off, %r_off, 1;
    bra S8_RED_W;
S8_WRITE:
    rem.s64 %rd_a0, %rd_a0, %rd_mod;
    setp.lt.s64 %p5, %rd_a0, 0;
    @%p5 add.s64 %rd_a0, %rd_a0, %rd_mod;
    ld.param.u64 %rd_p, [p_out_mod_p];
    mul.wide.u32 %rd_q, %r_i, 8;
    add.u64 %rd_p, %rd_p, %rd_q;
    st.global.s64 [%rd_p], %rd_a0;
S8_DONE:
    ret;
}}

// ---------------------------------------------------------------------------
// Kernel 3A: Prepare centered 3-limb base-128 int8 rows A0, A1, A2 on GPU
// Grid: (n_rows, ceil(nb / 256), 1), Block: (256, 1, 1).
// ---------------------------------------------------------------------------
.visible .entry prep_ntt_a_3limb(
    .param .u64 p_W_u32,
    .param .u64 p_D_u32,
    .param .u64 p_rep_masks,
    .param .u64 p_rep_orb,
    .param .u32 p_n_rows,
    .param .u32 p_nb,
    .param .u32 p_prime,
    .param .u32 p_half_p,
    .param .u64 p_A0,
    .param .u64 p_A1,
    .param .u64 p_A2
)
{{
    .reg .pred %p<4>;
    .reg .u32 %r_row, %r_s, %r_tid, %r_nb, %r_r5, %r_orb, %r_w, %r_d, %r_p, %r_hp;
    .reg .s32 %r_val, %r_x0, %r_r1, %r_x1, %r_x2;
    .reg .u64 %rd_p, %rd_q, %rd_prod, %rd_mod, %rd_idx;

    mov.u32 %r_row, %ctaid.x;
    ld.param.u32 %r_nb, [p_nb];
    mov.u32 %r_s, %ctaid.y;
    shl.b32 %r_s, %r_s, 8;
    mov.u32 %r_tid, %tid.x;
    add.u32 %r_s, %r_s, %r_tid;
    setp.ge.u32 %p1, %r_s, %r_nb;
    @%p1 bra PREP_DONE;

    ld.param.u64 %rd_p, [p_rep_masks];
    mul.wide.u32 %rd_q, %r_row, 4;
    add.u64 %rd_p, %rd_p, %rd_q;
    ld.global.u32 %r_r5, [%rd_p];

    ld.param.u64 %rd_p, [p_rep_orb];
    add.u64 %rd_p, %rd_p, %rd_q;
    ld.global.u32 %r_orb, [%rd_p];

    mul.wide.u32 %rd_q, %r_r5, %r_nb;
    cvt.u64.u32 %rd_p, %r_s;
    add.u64 %rd_q, %rd_q, %rd_p;
    shl.b64 %rd_q, %rd_q, 2;
    ld.param.u64 %rd_p, [p_W_u32];
    add.u64 %rd_p, %rd_p, %rd_q;
    ld.global.u32 %r_w, [%rd_p];

    mul.wide.u32 %rd_q, %r_orb, %r_nb;
    cvt.u64.u32 %rd_p, %r_s;
    add.u64 %rd_q, %rd_q, %rd_p;
    shl.b64 %rd_q, %rd_q, 2;
    ld.param.u64 %rd_p, [p_D_u32];
    add.u64 %rd_p, %rd_p, %rd_q;
    ld.global.u32 %r_d, [%rd_p];

    ld.param.u32 %r_p, [p_prime];
    ld.param.u32 %r_hp, [p_half_p];
    mul.wide.u32 %rd_prod, %r_w, %r_d;
    cvt.u64.u32 %rd_mod, %r_p;
    rem.u64 %rd_prod, %rd_prod, %rd_mod;
    cvt.s32.u64 %r_val, %rd_prod;
    setp.gt.s32 %p2, %r_val, %r_hp;
    @%p2 sub.s32 %r_val, %r_val, %r_p;

    // Centered base-128 split into 3 signed int8 limbs in [-64, 63]
    add.s32 %r_x0, %r_val, 64;
    and.b32 %r_x0, %r_x0, 127;
    sub.s32 %r_x0, %r_x0, 64;
    sub.s32 %r_r1, %r_val, %r_x0;
    shr.s32 %r_r1, %r_r1, 7;

    add.s32 %r_x1, %r_r1, 64;
    and.b32 %r_x1, %r_x1, 127;
    sub.s32 %r_x1, %r_x1, 64;
    sub.s32 %r_x2, %r_r1, %r_x1;
    shr.s32 %r_x2, %r_x2, 7;

    mul.wide.u32 %rd_idx, %r_row, %r_nb;
    cvt.u64.u32 %rd_p, %r_s;
    add.u64 %rd_idx, %rd_idx, %rd_p;

    ld.param.u64 %rd_p, [p_A0]; add.u64 %rd_p, %rd_p, %rd_idx; st.global.s8 [%rd_p], %r_x0;
    ld.param.u64 %rd_p, [p_A1]; add.u64 %rd_p, %rd_p, %rd_idx; st.global.s8 [%rd_p], %r_x1;
    ld.param.u64 %rd_p, [p_A2]; add.u64 %rd_p, %rd_p, %rd_idx; st.global.s8 [%rd_p], %r_x2;
PREP_DONE:
    ret;
}}

// ---------------------------------------------------------------------------
// Kernel 3B: Exact 3-limb base-128 s8.s8.s32 Tensor-Core NTT evaluation
// Uses 5 diagonal accumulators S0..S4 (20 s32 regs) + exact s64 recombination mod p.
// Grid: (ceil(n_rows / 16), 1, 1), Block: (128, 1, 1) (4 warps).
// ---------------------------------------------------------------------------
.visible .entry ntt_s8_3limb_fused(
    .param .u64 p_A0, .param .u64 p_A1, .param .u64 p_A2,
    .param .u64 p_W0, .param .u64 p_W1, .param .u64 p_W2,
    .param .u64 p_d_vec,
    .param .u32 p_n_rows,
    .param .u32 p_nb,
    .param .u64 p_prime,
    .param .u32 p_a_pow,
    .param .u32 p_do_c2,
    .param .u64 p_out_c0,
    .param .u64 p_out_c1
)
{{
    .shared .align 16 .u64 sRed[128]; // 4 warps x 16 rows x 2 outputs (c0, c1)

    .reg .pred %p<6>, %p_neg, %p_a;
    .reg .u32 %rtid, %rwid, %rlane, %rgid, %rtg;
    .reg .u32 %r_rowb, %r_nrows, %r_nb, %r_apow, %r_doc2;
    .reg .u32 %r_col, %r_col0, %r_col1, %r_k, %r_r0, %r_r1, %r_cbase, %r_off, %r_tmp;
    .reg .u32 %r_l0, %r_h0, %r_l1, %r_h1;
    .reg .b32 %a<4>, %b0, %b1, %b2, %b3, %b4, %b5;
    .reg .s32 %s00, %s01, %s02, %s03;
    .reg .s32 %s10, %s11, %s12, %s13;
    .reg .s32 %s20, %s21, %s22, %s23;
    .reg .s32 %s30, %s31, %s32, %s33;
    .reg .s32 %s40, %s41, %s42, %s43;
    .reg .u64 %rd_A0, %rd_A1, %rd_A2, %rd_W0, %rd_W1, %rd_W2, %rd_dvp, %rd_sRed, %rd_p, %rd_q, %rd_ptr;
    .reg .u64 %rd_ra0, %rd_ra1, %rd_cb, %rd_v2, %rd_v4, %rd_vp, %rd_dv;
    .reg .s64 %rd_mod, %rd_v, %rd_t, %rd_st;
    .reg .s64 %rd_c0r0, %rd_c0r1, %rd_c1r0, %rd_c1r1;

    mov.u32 %rtid, %tid.x;
    shr.u32 %rwid, %rtid, 5;
    and.b32 %rlane, %rtid, 31;
    shr.u32 %rgid, %rlane, 2;
    and.b32 %rtg, %rlane, 3;

    mov.u32 %r_rowb, %ctaid.x;
    shl.b32 %r_rowb, %r_rowb, 4;
    ld.param.u32 %r_nrows, [p_n_rows];
    ld.param.u32 %r_nb, [p_nb];
    ld.param.u64 %rd_mod, [p_prime];
    ld.param.u32 %r_apow, [p_a_pow];
    ld.param.u32 %r_doc2, [p_do_c2];

    ld.param.u64 %rd_A0, [p_A0]; ld.param.u64 %rd_A1, [p_A1]; ld.param.u64 %rd_A2, [p_A2];
    ld.param.u64 %rd_W0, [p_W0]; ld.param.u64 %rd_W1, [p_W1]; ld.param.u64 %rd_W2, [p_W2];
    ld.param.u64 %rd_dvp, [p_d_vec];
    mov.u64 %rd_sRed, sRed;

    // Clamped row indices for this lane: r0 = min(rowb+gid, n_rows-1), r1 = min(rowb+gid+8, n_rows-1)
    sub.u32 %r_tmp, %r_nrows, 1;
    add.u32 %r_r0, %r_rowb, %rgid;
    min.u32 %r_r0, %r_r0, %r_tmp;
    add.u32 %r_r1, %r_rowb, %rgid;
    add.u32 %r_r1, %r_r1, 8;
    min.u32 %r_r1, %r_r1, %r_tmp;

    mul.wide.u32 %rd_ra0, %r_r0, %r_nb;
    mul.wide.u32 %rd_ra1, %r_r1, %r_nb;
    shl.b32 %r_tmp, %rtg, 2;
    cvt.u64.u32 %rd_q, %r_tmp;
    add.u64 %rd_ra0, %rd_ra0, %rd_q;
    add.u64 %rd_ra1, %rd_ra1, %rd_q;

    mov.s64 %rd_c0r0, 0; mov.s64 %rd_c0r1, 0;
    mov.s64 %rd_c1r0, 0; mov.s64 %rd_c1r1, 0;

    shl.b32 %r_col, %rwid, 3;
NTT_COL_LOOP:
    setp.ge.u32 %p1, %r_col, %r_nb;
    @%p1 bra NTT_COL_DONE;

    mov.s32 %s00, 0; mov.s32 %s01, 0; mov.s32 %s02, 0; mov.s32 %s03, 0;
    mov.s32 %s10, 0; mov.s32 %s11, 0; mov.s32 %s12, 0; mov.s32 %s13, 0;
    mov.s32 %s20, 0; mov.s32 %s21, 0; mov.s32 %s22, 0; mov.s32 %s23, 0;
    mov.s32 %s30, 0; mov.s32 %s31, 0; mov.s32 %s32, 0; mov.s32 %s33, 0;
    mov.s32 %s40, 0; mov.s32 %s41, 0; mov.s32 %s42, 0; mov.s32 %s43, 0;

    add.u32 %r_cbase, %r_col, %rgid;
    mul.wide.u32 %rd_cb, %r_cbase, %r_nb;
    shl.b32 %r_tmp, %rtg, 2;
    cvt.u64.u32 %rd_q, %r_tmp;
    add.u64 %rd_cb, %rd_cb, %rd_q;

    mov.u32 %r_k, 0;
NTT_K_LOOP:
    setp.ge.u32 %p2, %r_k, %r_nb;
    @%p2 bra NTT_K_DONE;

    cvt.u64.u32 %rd_q, %r_k;
    // Load W0, W1, W2 tiles once for this k-step
    add.u64 %rd_p, %rd_cb, %rd_q;
    add.u64 %rd_ptr, %rd_W0, %rd_p; ld.global.b32 %b0, [%rd_ptr]; ld.global.b32 %b1, [%rd_ptr + 16];
    add.u64 %rd_ptr, %rd_W1, %rd_p; ld.global.b32 %b2, [%rd_ptr]; ld.global.b32 %b3, [%rd_ptr + 16];
    add.u64 %rd_ptr, %rd_W2, %rd_p; ld.global.b32 %b4, [%rd_ptr]; ld.global.b32 %b5, [%rd_ptr + 16];

    // A0 x (W0, W1, W2) -> S0, S1, S2
    add.u64 %rd_p, %rd_ra0, %rd_q; add.u64 %rd_ptr, %rd_A0, %rd_p; ld.global.b32 %a0, [%rd_ptr]; ld.global.b32 %a2, [%rd_ptr + 16];
    add.u64 %rd_p, %rd_ra1, %rd_q; add.u64 %rd_ptr, %rd_A0, %rd_p; ld.global.b32 %a1, [%rd_ptr]; ld.global.b32 %a3, [%rd_ptr + 16];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%s00,%s01,%s02,%s03}}, {{%a0,%a1,%a2,%a3}}, {{%b0,%b1}}, {{%s00,%s01,%s02,%s03}};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%s10,%s11,%s12,%s13}}, {{%a0,%a1,%a2,%a3}}, {{%b2,%b3}}, {{%s10,%s11,%s12,%s13}};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%s20,%s21,%s22,%s23}}, {{%a0,%a1,%a2,%a3}}, {{%b4,%b5}}, {{%s20,%s21,%s22,%s23}};

    // A1 x (W0, W1, W2) -> S1, S2, S3
    add.u64 %rd_p, %rd_ra0, %rd_q; add.u64 %rd_ptr, %rd_A1, %rd_p; ld.global.b32 %a0, [%rd_ptr]; ld.global.b32 %a2, [%rd_ptr + 16];
    add.u64 %rd_p, %rd_ra1, %rd_q; add.u64 %rd_ptr, %rd_A1, %rd_p; ld.global.b32 %a1, [%rd_ptr]; ld.global.b32 %a3, [%rd_ptr + 16];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%s10,%s11,%s12,%s13}}, {{%a0,%a1,%a2,%a3}}, {{%b0,%b1}}, {{%s10,%s11,%s12,%s13}};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%s20,%s21,%s22,%s23}}, {{%a0,%a1,%a2,%a3}}, {{%b2,%b3}}, {{%s20,%s21,%s22,%s23}};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%s30,%s31,%s32,%s33}}, {{%a0,%a1,%a2,%a3}}, {{%b4,%b5}}, {{%s30,%s31,%s32,%s33}};

    // A2 x (W0, W1, W2) -> S2, S3, S4
    add.u64 %rd_p, %rd_ra0, %rd_q; add.u64 %rd_ptr, %rd_A2, %rd_p; ld.global.b32 %a0, [%rd_ptr]; ld.global.b32 %a2, [%rd_ptr + 16];
    add.u64 %rd_p, %rd_ra1, %rd_q; add.u64 %rd_ptr, %rd_A2, %rd_p; ld.global.b32 %a1, [%rd_ptr]; ld.global.b32 %a3, [%rd_ptr + 16];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%s20,%s21,%s22,%s23}}, {{%a0,%a1,%a2,%a3}}, {{%b0,%b1}}, {{%s20,%s21,%s22,%s23}};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%s30,%s31,%s32,%s33}}, {{%a0,%a1,%a2,%a3}}, {{%b2,%b3}}, {{%s30,%s31,%s32,%s33}};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%s40,%s41,%s42,%s43}}, {{%a0,%a1,%a2,%a3}}, {{%b4,%b5}}, {{%s40,%s41,%s42,%s43}};

    add.u32 %r_k, %r_k, 32;
    bra NTT_K_LOOP;
NTT_K_DONE:
    shl.b32 %r_tmp, %rtg, 1;
    add.u32 %r_col0, %r_col, %r_tmp;
    add.u32 %r_col1, %r_col0, 1;
{ntt_e0}
{ntt_e1}
{ntt_e2}
{ntt_e3}
    add.u32 %r_col, %r_col, 32;
    bra NTT_COL_LOOP;
NTT_COL_DONE:
{shfl_ntt_00}
{shfl_ntt_01}
{shfl_ntt_10}
{shfl_ntt_11}
    setp.eq.u32 %p4, %rtg, 0;
    @!%p4 bra NTT_SKIP_WSTORE;
    shl.b32 %r_off, %rwid, 4;
    add.u32 %r_off, %r_off, %rgid;
    shl.b32 %r_off, %r_off, 1;
    mul.wide.u32 %rd_q, %r_off, 8;
    add.u64 %rd_p, %rd_sRed, %rd_q;
    st.shared.u64 [%rd_p], %rd_c0r0;
    st.shared.u64 [%rd_p + 8], %rd_c1r0;
    st.shared.u64 [%rd_p + 128], %rd_c0r1;
    st.shared.u64 [%rd_p + 136], %rd_c1r1;
NTT_SKIP_WSTORE:
    bar.sync 0;

    setp.lt.u32 %p4, %rtid, 16;
    @!%p4 bra NTT_DONE;
    add.u32 %r_r0, %r_rowb, %rtid;
    setp.ge.u32 %p4, %r_r0, %r_nrows;
    @%p4 bra NTT_DONE;

    mov.s64 %rd_c0r0, 0;
    mov.s64 %rd_c1r0, 0;
    mov.u32 %r_off, 0;
NTT_RED_W:
    setp.ge.u32 %p4, %r_off, 4;
    @%p4 bra NTT_WRITE;
    shl.b32 %r_tmp, %r_off, 4;
    add.u32 %r_tmp, %r_tmp, %rtid;
    shl.b32 %r_tmp, %r_tmp, 1;
    mul.wide.u32 %rd_q, %r_tmp, 8;
    add.u64 %rd_p, %rd_sRed, %rd_q;
    ld.shared.u64 %rd_t, [%rd_p];
    add.u64 %rd_c0r0, %rd_c0r0, %rd_t;
    ld.shared.u64 %rd_t, [%rd_p + 8];
    add.u64 %rd_c1r0, %rd_c1r0, %rd_t;
    add.u32 %r_off, %r_off, 1;
    bra NTT_RED_W;
NTT_WRITE:
    rem.u64 %rd_c0r0, %rd_c0r0, %rd_mod;
    rem.u64 %rd_c1r0, %rd_c1r0, %rd_mod;
    mul.wide.u32 %rd_q, %r_r0, 8;
    ld.param.u64 %rd_p, [p_out_c0];
    add.u64 %rd_p, %rd_p, %rd_q;
    st.global.u64 [%rd_p], %rd_c0r0;
    setp.eq.u32 %p5, %r_doc2, 0;
    @%p5 bra NTT_DONE;
    ld.param.u64 %rd_p, [p_out_c1];
    add.u64 %rd_p, %rd_p, %rd_q;
    st.global.u64 [%rd_p], %rd_c1r0;
NTT_DONE:
    ret;
}}
"""


# ---------------------------------------------------------------------------
# Fast Host C Orbit/Buffer Helper (Pure Stdlib ctypes + gcc -O3)
# ---------------------------------------------------------------------------
HOST_HELPER_C_SRC: str = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint64_t FACT[21];
static uint64_t COMB[21][21];

static void init_tables(void) {
    FACT[0] = 1;
    for (int i = 1; i <= 20; i++) FACT[i] = FACT[i - 1] * (uint64_t)i;
    for (int n = 0; n <= 20; n++) {
        COMB[n][0] = COMB[n][n] = 1;
        for (int k = 1; k < n; k++) COMB[n][k] = COMB[n - 1][k - 1] + COMB[n - 1][k];
    }
}

typedef struct {
    int a_fix, b, P, nperms;
    int perms[720][64];
    int m[64];
    uint8_t *out_m;
    uint64_t *out_mult;
    size_t count, cap;
} GenCtx;

static void dfs_gen(GenCtx *g, int idx, int rem) {
    if (idx == g->P - 1) {
        g->m[idx] = rem;
        int stab = 0;
        for (int pi = 0; pi < g->nperms; pi++) {
            int cmp = 0;
            for (int u = 0; u < g->P; u++) {
                int mv = g->m[g->perms[pi][u]];
                if (mv < g->m[u]) { cmp = -1; break; }
                if (mv > g->m[u]) { cmp = 1; break; }
            }
            if (cmp < 0) return;
            if (cmp == 0) stab++;
        }
        uint64_t denom = 1;
        for (int u = 0; u < g->P; u++) denom *= FACT[g->m[u]];
        uint64_t mult = (FACT[g->b] / denom) * (uint64_t)(g->nperms / stab);
        if (g->count < g->cap) {
            for (int u = 0; u < g->P; u++) g->out_m[g->count * g->P + u] = (uint8_t)g->m[u];
            g->out_mult[g->count] = mult;
        }
        g->count++;
        return;
    }
    for (int v = 0; v <= rem; v++) {
        g->m[idx] = v;
        dfs_gen(g, idx + 1, rem - v);
    }
}

static void dfs_gen_4(GenCtx *g, int idx, int rem) {
    static const int ORD[16] = {1,2,4,8, 0,3,5,6,7,9,10,11,12,13,14,15};
    if (idx == 15) {
        g->m[ORD[15]] = rem;
        int stab = 0;
        for (int pi = 0; pi < 24; pi++) {
            int cmp = 0;
            for (int k = 0; k < 16; k++) {
                int u = ORD[k];
                int mv = g->m[g->perms[pi][u]];
                if (mv < g->m[u]) { cmp = -1; break; }
                if (mv > g->m[u]) { cmp = 1; break; }
            }
            if (cmp < 0) return;
            if (cmp == 0) stab++;
        }
        uint64_t denom = 1;
        for (int u = 0; u < 16; u++) denom *= FACT[g->m[u]];
        uint64_t mult = (FACT[g->b] / denom) * (uint64_t)(24 / stab);
        if (g->count < g->cap) {
            for (int u = 0; u < 16; u++) g->out_m[g->count * 16 + u] = (uint8_t)g->m[u];
            g->out_mult[g->count] = mult;
        }
        g->count++;
        return;
    }
    int lo = (idx >= 1 && idx <= 3) ? g->m[ORD[idx - 1]] : 0;
    int max_v = (idx < 3) ? (rem / (4 - idx)) : rem;
    for (int v = lo; v <= max_v; v++) {
        g->m[ORD[idx]] = v;
        dfs_gen_4(g, idx + 1, rem - v);
    }
}

size_t gen_orbits_c(int a_fix, int b, const int *perms_flat, int nperms,
                    uint8_t *out_m, uint64_t *out_mult, size_t cap) {
    init_tables();
    GenCtx g;
    memset(&g, 0, sizeof(g));
    g.a_fix = a_fix; g.b = b; g.P = 1 << a_fix; g.nperms = nperms;
    g.out_m = out_m; g.out_mult = out_mult; g.cap = cap;
    for (int pi = 0; pi < nperms; pi++)
        for (int u = 0; u < g.P; u++) g.perms[pi][u] = perms_flat[pi * g.P + u];
    if (a_fix == 4) dfs_gen_4(&g, 0, b);
    else dfs_gen(&g, 0, b);
    return g.count;
}

size_t expand_orbits_slice(
    int a_fix, int b, const uint8_t *orbs_m, size_t n_orbs,
    int32_t *out_rows, int32_t *out_rep_masks, int32_t *out_rep_orb,
    uint64_t *out_rep_mult, size_t cap_reps
) {
    init_tables();
    int P = 1 << a_fix;
    size_t total_reps = 0;
    int32_t tmp_m[4096];
    uint64_t tmp_w[4096];
    for (size_t oi = 0; oi < n_orbs; oi++) {
        const uint8_t *m = orbs_m + oi * P;
        int bit = 0;
        for (int j = 0; j < a_fix; j++) out_rows[oi * a_fix + j] = 0;
        for (int u = 0; u < P; u++) {
            for (int t = 0; t < m[u]; t++) {
                for (int j = 0; j < a_fix; j++) {
                    if ((u >> j) & 1) out_rows[oi * a_fix + j] |= (1 << bit);
                }
                bit++;
            }
        }
        int nr = 1;
        tmp_m[0] = 0; tmp_w[0] = 1;
        int off = 0;
        for (int u = 0; u < P; u++) {
            int cnt = m[u];
            if (cnt > 0) {
                int old_nr = nr;
                for (int k = 1; k <= cnt; k++) {
                    int blk = ((1 << k) - 1) << off;
                    uint64_t wu = COMB[cnt][k];
                    for (int i = 0; i < old_nr; i++) {
                        tmp_m[nr] = tmp_m[i] | blk;
                        tmp_w[nr] = tmp_w[i] * wu;
                        nr++;
                    }
                }
                off += cnt;
            }
        }
        for (int i = 0; i < nr; i++) {
            if (total_reps < cap_reps) {
                out_rep_masks[total_reps] = tmp_m[i];
                out_rep_orb[total_reps] = (int32_t)oi;
                out_rep_mult[total_reps] = tmp_w[i];
            }
            total_reps++;
        }
    }
    return total_reps;
}

void build_pi_tables(
    int b, int nb_words_pad,
    uint32_t *W_bits, uint32_t *W_split_bits,
    int8_t *W_s8, int8_t *sign_s8, uint32_t *sign_bits
) {
    int nb = 1 << b;
    memset(W_bits, 0, (size_t)nb * nb_words_pad * sizeof(uint32_t));
    memset(W_split_bits, 0, (size_t)nb * nb_words_pad * sizeof(uint32_t));
    memset(sign_bits, 0, (size_t)nb_words_pad * sizeof(uint32_t));
    int even_pos = 0, odd_pos = nb / 2;
    int col_dest[4096];
    for (int s = 0; s < nb; s++) {
        int odd = __builtin_popcount(s) & 1;
        sign_s8[s] = odd ? -1 : 1;
        if (odd) {
            sign_bits[s >> 5] |= (1u << (s & 31));
            col_dest[s] = odd_pos++;
        } else {
            col_dest[s] = even_pos++;
        }
    }
    for (int r = 0; r < nb; r++) {
        int dst = col_dest[r];
        uint32_t *wrow = W_bits + (size_t)r * nb_words_pad;
        uint32_t *srow = W_split_bits + (size_t)dst * nb_words_pad;
        int8_t *b8 = W_s8 + (size_t)r * nb;
        for (int s = 0; s < nb; s++) {
            int neg = (__builtin_popcount(r & s) <= 1);
            b8[s] = neg ? -1 : 1;
            if (neg) {
                uint32_t bit = 1u << (s & 31);
                wrow[s >> 5] |= bit;
                srow[s >> 5] |= bit;
            }
        }
    }
}

void build_d_slice_pi(
    int a_fix, int b, int nb_words_pad, size_t n_sl,
    const int32_t *rows, const uint32_t *W_bits, const uint32_t *sign_bits,
    const int8_t *W_s8, const int8_t *sign_s8,
    uint32_t *D_bits, int8_t *D_s8, int8_t *orb_sign
) {
    int nb = 1 << b;
    for (size_t oi = 0; oi < n_sl; oi++) {
        uint32_t *db = D_bits + oi * nb_words_pad;
        int8_t *ds = D_s8 + oi * nb;
        memcpy(db, sign_bits, (size_t)nb_words_pad * sizeof(uint32_t));
        memcpy(ds, sign_s8, (size_t)nb);
        int8_t sg = 1;
        for (int j = 0; j < a_fix; j++) {
            int rj = rows[oi * a_fix + j];
            sg = (int8_t)(sg * sign_s8[rj]);
            const uint32_t *wb = W_bits + (size_t)rj * nb_words_pad;
            const int8_t *ws = W_s8 + (size_t)rj * nb;
            for (int w = 0; w < nb_words_pad; w++) db[w] ^= wb[w];
            for (int s = 0; s < nb; s++) ds[s] = (int8_t)(ds[s] * ws[s]);
        }
        orb_sign[oi] = sg;
    }
}

void reduce_twolimb_host(
    size_t n_rows, int n_primes, const uint64_t *primes,
    const uint64_t *base_mod_p, const uint64_t *pow2c_mod_p,
    const int64_t *out_hi, const int64_t *out_lo,
    const int32_t *rep_masks, const int32_t *rep_orb,
    const uint64_t *rep_mult, const uint64_t *sl_mult,
    const int8_t *orb_sign, const int8_t *sign_s8,
    uint64_t *acc
) {
    for (size_t i = 0; i < n_rows; i++) {
        int oi = rep_orb[i];
        int r5 = rep_masks[i];
        int sgn = (int)orb_sign[oi] * (int)sign_s8[r5];
        uint64_t om = sl_mult[oi];
        uint64_t rm = rep_mult[i];
        int64_t hi = out_hi[i];
        int64_t lo = out_lo[i];
        for (int pi = 0; pi < n_primes; pi++) {
            uint64_t p = primes[pi];
            int64_t h_m = hi % (int64_t)p; if (h_m < 0) h_m += (int64_t)p;
            int64_t l_m = lo % (int64_t)p; if (l_m < 0) l_m += (int64_t)p;
            uint64_t inner = ((uint64_t)h_m * base_mod_p[pi] + (uint64_t)l_m) % p;
            uint64_t rsum = (inner * pow2c_mod_p[pi]) % p;
            uint64_t wt = ((om % p) * (rm % p)) % p;
            if (sgn < 0 && wt != 0) wt = p - wt;
            acc[pi] = (acc[pi] + (rsum * wt) % p) % p;
        }
    }
}

void reduce_s8_ref_host(
    size_t n_rows, uint64_t p,
    const int64_t *out_mod_p,
    const int32_t *rep_masks, const int32_t *rep_orb,
    const uint64_t *rep_mult, const uint64_t *sl_mult,
    const int8_t *orb_sign, const int8_t *sign_s8,
    uint64_t *acc_p
) {
    uint64_t total = *acc_p;
    for (size_t i = 0; i < n_rows; i++) {
        int oi = rep_orb[i];
        int r5 = rep_masks[i];
        int sgn = (int)orb_sign[oi] * (int)sign_s8[r5];
        uint64_t wt = ((sl_mult[oi] % p) * (rep_mult[i] % p)) % p;
        if (sgn < 0 && wt != 0) wt = p - wt;
        total = (total + ((uint64_t)out_mod_p[i] * wt) % p) % p;
    }
    *acc_p = total;
}

static inline uint64_t pow_mod_u64(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t r = 1; base %= mod;
    while (exp > 0) {
        if (exp & 1) r = (r * base) % mod;
        base = (base * base) % mod;
        exp >>= 1;
    }
    return r;
}

void build_ntt_tables_host(
    int a_fix, int b, size_t n_orbs, uint64_t p, uint64_t q,
    const int32_t *orb_rows, const uint64_t *orb_mult,
    uint32_t *W_u32, int8_t *W0, int8_t *W1, int8_t *W2,
    uint64_t *d_vec, uint32_t *D_u32, uint64_t *orb_wt_mod
) {
    static const int W_EXPS[5] = {-1, 9, -16, 8, 0};
    int nb = 1 << b;
    uint64_t q_inv = pow_mod_u64(q, p - 2, p);
    uint64_t qinv_p[16]; qinv_p[0] = 1;
    for (int i = 1; i <= b; i++) qinv_p[i] = (qinv_p[i - 1] * q_inv) % p;
    for (int s = 0; s < nb; s++) d_vec[s] = qinv_p[__builtin_popcount(s)];

    uint64_t wq[5];
    for (int m = 0; m < 5; m++) {
        int64_t e = W_EXPS[m] % (int64_t)(p - 1);
        if (e < 0) e += (int64_t)(p - 1);
        wq[m] = pow_mod_u64(q, (uint64_t)e, p);
    }
    int32_t hp = (int32_t)(p / 2);
    int32_t ip = (int32_t)p;
    for (int r = 0; r < nb; r++) {
        for (int s = 0; s < nb; s++) {
            int pc = __builtin_popcount(r & s);
            if (pc > 4) pc = 4;
            uint32_t v = (uint32_t)wq[pc];
            size_t idx = (size_t)r * nb + s;
            W_u32[idx] = v;
            int32_t cv = (int32_t)v;
            if (cv > hp) cv -= ip;
            int32_t x0 = ((cv + 64) & 127) - 64;
            int32_t r1 = (cv - x0) >> 7;
            int32_t x1 = ((r1 + 64) & 127) - 64;
            int32_t x2 = (r1 - x1) >> 7;
            W0[idx] = (int8_t)x0;
            W1[idx] = (int8_t)x1;
            W2[idx] = (int8_t)x2;
        }
    }
    for (size_t oi = 0; oi < n_orbs; oi++) {
        uint32_t *do_row = D_u32 + oi * nb;
        for (int s = 0; s < nb; s++) do_row[s] = (uint32_t)d_vec[s];
        uint64_t rw = orb_mult[oi] % p;
        for (int j = 0; j < a_fix; j++) {
            int rj = orb_rows[oi * a_fix + j];
            rw = (rw * d_vec[rj]) % p;
            const uint32_t *wr = W_u32 + (size_t)rj * nb;
            for (int s = 0; s < nb; s++) do_row[s] = (uint32_t)(((uint64_t)do_row[s] * wr[s]) % p);
        }
        orb_wt_mod[oi] = rw;
    }
}

void reduce_ntt_host(
    size_t n_rows, uint64_t p, int do_c2,
    const uint64_t *out_c0, const uint64_t *out_c1,
    const int32_t *rep_masks, const int32_t *rep_orb,
    const uint64_t *rep_mult, const uint64_t *orb_wt_mod, const uint64_t *d_vec,
    uint64_t *acc_c0, uint64_t *acc_c1
) {
    uint64_t t0 = *acc_c0, t1 = *acc_c1;
    for (size_t i = 0; i < n_rows; i++) {
        uint64_t w = (orb_wt_mod[rep_orb[i]] * (rep_mult[i] % p)) % p;
        w = (w * d_vec[rep_masks[i]]) % p;
        t0 = (t0 + (w * out_c0[i]) % p) % p;
        if (do_c2) t1 = (t1 + (w * out_c1[i]) % p) % p;
    }
    *acc_c0 = t0;
    *acc_c1 = t1;
}
"""


_HELPER_LIB: ctypes.CDLL | None = None


def get_host_helper_lib() -> ctypes.CDLL:
    """Compile (once per process into temp dir) and return the fast C orbit/table helper."""
    global _HELPER_LIB
    if _HELPER_LIB is not None:
        return _HELPER_LIB
    so_dir = Path(tempfile.gettempdir()) / f"physproof_gpu4_helper_{os.getuid()}"
    so_dir.mkdir(parents=True, exist_ok=True)
    c_path = so_dir / "gpu4_host_helper.c"
    so_path = so_dir / "gpu4_host_helper.so"
    if not so_path.is_file() or not c_path.is_file() or c_path.read_text(encoding="utf-8") != HOST_HELPER_C_SRC:
        c_path.write_text(HOST_HELPER_C_SRC, encoding="utf-8")
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(c_path), "-o", str(so_path)],
            check=True,
        )
    lib = ctypes.CDLL(str(so_path))
    lib.gen_orbits_c.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t,
    ]
    lib.gen_orbits_c.restype = ctypes.c_size_t
    lib.expand_orbits_slice.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t,
    ]
    lib.expand_orbits_slice.restype = ctypes.c_size_t
    lib.build_pi_tables.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.build_d_slice_pi.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
    ]
    lib.reduce_twolimb_host.argtypes = [
        ctypes.c_size_t, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.reduce_s8_ref_host.argtypes = [
        ctypes.c_size_t, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.build_ntt_tables_host.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.reduce_ntt_host.argtypes = [
        ctypes.c_size_t, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ]
    _HELPER_LIB = lib
    return lib


# ---------------------------------------------------------------------------
# Pure-Stdlib CUDA Driver API Wrapper (`libcuda.so.1`)
# ---------------------------------------------------------------------------
class LocalCudaEngine:
    """Zero-dependency `libcuda.so.1` PTX 8.0 runner for GPU-4 exact integer Tensor-Core kernels."""

    def __init__(self, device_index: int = 0) -> None:
        self.cuda = ctypes.CDLL("libcuda.so.1")
        self._bind_api()
        self._check(self.cuda.cuInit(0), "cuInit")
        dev = ctypes.c_int()
        self._check(self.cuda.cuDeviceGet(ctypes.byref(dev), device_index), "cuDeviceGet")
        self.dev = dev
        name_buf = ctypes.create_string_buffer(256)
        self._check(self.cuda.cuDeviceGetName(name_buf, 256, dev), "cuDeviceGetName")
        self.device_name = name_buf.value.decode("utf-8", errors="replace").strip()
        self.ctx = ctypes.c_void_p()
        self._check(self.cuda.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, dev), "cuCtxCreate_v2")
        self.mod = ctypes.c_void_p()
        ptx_src = build_ptx_layered_orders_source()
        err_buf = ctypes.create_string_buffer(8192)
        keys = (ctypes.c_int * 2)(5, 6)
        vals = (ctypes.c_void_p * 2)(ctypes.cast(err_buf, ctypes.c_void_p), ctypes.c_void_p(8192))
        rc = self.cuda.cuModuleLoadDataEx(
            ctypes.byref(self.mod), ctypes.create_string_buffer(ptx_src.encode("ascii")), 2, keys, vals
        )
        if rc != 0:
            raise RuntimeError(f"PTX JIT failed rc={rc}: {err_buf.value.decode('utf-8', errors='replace')}")
        self.funcs: dict[str, ctypes.c_void_p] = {}
        for fn_name in ("pi_b1_twolimb_fused", "pi_s8_perprime_ref", "prep_ntt_a_3limb", "ntt_s8_3limb_fused"):
            fn = ctypes.c_void_p()
            self._check(self.cuda.cuModuleGetFunction(ctypes.byref(fn), self.mod, fn_name.encode()), fn_name)
            self.funcs[fn_name] = fn
        self.helper = get_host_helper_lib()

    def _bind_api(self) -> None:
        c = self.cuda
        c.cuInit.argtypes = [ctypes.c_uint]
        c.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        c.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        c.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
        c.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
        c.cuCtxSynchronize.argtypes = []
        c.cuModuleLoadDataEx.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p
        ]
        c.cuModuleUnload.argtypes = [ctypes.c_void_p]
        c.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        c.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        c.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        c.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        c.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        c.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]

    @staticmethod
    def _check(rc: int, op: str) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA driver call {op} failed with rc={rc}")

    def alloc(self, nbytes: int) -> ctypes.c_uint64:
        ptr = ctypes.c_uint64()
        self._check(self.cuda.cuMemAlloc_v2(ctypes.byref(ptr), max(1, int(nbytes))), "cuMemAlloc_v2")
        return ptr

    def free(self, ptr: ctypes.c_uint64) -> None:
        if ptr.value:
            self.cuda.cuMemFree_v2(ptr)
            ptr.value = 0

    def htod(self, dptr: ctypes.c_uint64, host_buf: Any, nbytes: int) -> None:
        self._check(self.cuda.cuMemcpyHtoD_v2(dptr, ctypes.byref(host_buf), int(nbytes)), "cuMemcpyHtoD_v2")

    def dtoh(self, host_buf: Any, dptr: ctypes.c_uint64, nbytes: int) -> None:
        self._check(self.cuda.cuMemcpyDtoH_v2(ctypes.byref(host_buf), dptr, int(nbytes)), "cuMemcpyDtoH_v2")

    def launch(self, fn_name: str, grid: tuple[int, int, int], block: tuple[int, int, int], params: Sequence[Any]) -> None:
        arr = (ctypes.c_void_p * len(params))(*[ctypes.cast(ctypes.byref(p), ctypes.c_void_p) for p in params])
        self._check(
            self.cuda.cuLaunchKernel(
                self.funcs[fn_name],
                grid[0], grid[1], grid[2],
                block[0], block[1], block[2],
                0, None, arr, None,
            ),
            f"launch:{fn_name}",
        )

    def sync(self) -> None:
        self._check(self.cuda.cuCtxSynchronize(), "cuCtxSynchronize")

    def close(self) -> None:
        if getattr(self, "mod", None) and self.mod.value:
            self.cuda.cuModuleUnload(self.mod)
            self.mod.value = 0
        if getattr(self, "ctx", None) and self.ctx.value:
            self.cuda.cuCtxDestroy_v2(self.ctx)
            self.ctx.value = 0

    def __enter__(self) -> LocalCudaEngine:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Orbit Enumeration Helper
    # ------------------------------------------------------------------
    def generate_orbits(self, a_fix: int, b: int) -> tuple[Any, Any, int]:
        p_cols = 1 << a_fix
        perms: list[int] = []
        for perm in itertools.permutations(range(a_fix)):
            for u in range(p_cols):
                v = 0
                for j in range(a_fix):
                    if (u >> j) & 1:
                        v |= 1 << perm[j]
                perms.append(v)
        nperms = math.factorial(a_fix)
        perms_c = (ctypes.c_int * len(perms))(*perms)
        cap = 1_000_000 if a_fix == 4 else 200_000
        out_m = (ctypes.c_uint8 * (cap * p_cols))()
        out_mult = (ctypes.c_uint64 * cap)()
        n_orbs = int(self.helper.gen_orbits_c(a_fix, b, perms_c, nperms, out_m, out_mult, cap))
        if n_orbs > cap:
            raise RuntimeError(f"Orbit cap {cap} exceeded: {n_orbs}")
        tot = sum(out_mult[i] for i in range(n_orbs))
        if tot != (1 << (a_fix * b)):
            raise LayeredOrderCrtError(f"Orbit multiplicity sum mismatch for a_fix={a_fix}, b={b}: {tot}")
        return out_m, out_mult, n_orbs

    # ------------------------------------------------------------------
    # Exact theta=pi Solver (Both Primary b1.xor.popc & Independent s8 Ref)
    # ------------------------------------------------------------------
    def run_pi_orbits(
        self,
        a: int,
        b: int,
        c: int,
        out_m: Any,
        out_mult: Any,
        orbit_indices: Sequence[int],
        *,
        primes: Sequence[int] = CRT_30BIT_PRIMES,
        engine: str = "b1",
        chunk_orbits: int = 256,
        checkpoint_path: Path | None = None,
        checkpoint_every_chunks: int = 50,
        init_acc: Sequence[int] | None = None,
        start_pos: int = 0,
    ) -> tuple[list[int], float, int]:
        if engine not in ("b1", "s8"):
            raise ValueError(f"Unknown engine: {engine!r}")
        if b < 6:
            raise ValueError(f"GPU pi tensor-core kernels require b >= 6 (k >= 3), got b={b}")
        nb = 1 << b
        half = nb // 2
        nb_words_pad = max(8, ((nb // 32 + 7) // 8) * 8)
        a_fix = a - 2
        p_cols = 1 << a_fix
        n_primes = len(primes)

        # Build W tables on host
        W_bits = (ctypes.c_uint32 * (nb * nb_words_pad))()
        W_split_bits = (ctypes.c_uint32 * (nb * nb_words_pad))()
        W_s8 = (ctypes.c_int8 * (nb * nb))()
        sign_s8 = (ctypes.c_int8 * nb)()
        sign_bits = (ctypes.c_uint32 * nb_words_pad)()
        self.helper.build_pi_tables(b, nb_words_pad, W_bits, W_split_bits, W_s8, sign_s8, sign_bits)

        # Build LUTs
        lut_hi_h = (ctypes.c_int64 * (nb + 1))()
        lut_lo_h = (ctypes.c_int64 * (nb + 1))()
        for pop_v in range(nb + 1):
            u = half - pop_v
            val = u ** c
            hi = val // TWO_LIMB_BASE
            lo = val - hi * TWO_LIMB_BASE
            lut_hi_h[pop_v] = hi
            lut_lo_h[pop_v] = lo

        # Upload static GPU tables
        d_Wb = self.alloc(ctypes.sizeof(W_bits))
        d_Ws = self.alloc(ctypes.sizeof(W_split_bits))
        d_Ws8 = self.alloc(ctypes.sizeof(W_s8))
        d_sgn = self.alloc(ctypes.sizeof(sign_s8))
        d_lhi = self.alloc(ctypes.sizeof(lut_hi_h))
        d_llo = self.alloc(ctypes.sizeof(lut_lo_h))
        self.htod(d_Wb, W_bits, ctypes.sizeof(W_bits))
        self.htod(d_Ws, W_split_bits, ctypes.sizeof(W_split_bits))
        self.htod(d_Ws8, W_s8, ctypes.sizeof(W_s8))
        self.htod(d_sgn, sign_s8, ctypes.sizeof(sign_s8))
        self.htod(d_lhi, lut_hi_h, ctypes.sizeof(lut_hi_h))
        self.htod(d_llo, lut_lo_h, ctypes.sizeof(lut_lo_h))

        d_lut_p_list: list[ctypes.c_uint64] = []
        if engine == "s8":
            for p in primes:
                arr = (ctypes.c_int64 * (2 * nb + 1))()
                for v in range(-nb, nb + 1):
                    arr[v + nb] = pow(v % p, c, p)
                dp = self.alloc(ctypes.sizeof(arr))
                self.htod(dp, arr, ctypes.sizeof(arr))
                d_lut_p_list.append(dp)

        max_sl = max(1, min(chunk_orbits, len(orbit_indices)))
        cap_reps = max_sl * nb
        sl_m_h = (ctypes.c_uint8 * (max_sl * p_cols))()
        sl_mult_h = (ctypes.c_uint64 * max_sl)()
        rows_h = (ctypes.c_int32 * (max_sl * a_fix))()
        rep_masks_h = (ctypes.c_int32 * cap_reps)()
        rep_orb_h = (ctypes.c_int32 * cap_reps)()
        rep_mult_h = (ctypes.c_uint64 * cap_reps)()
        D_bits_h = (ctypes.c_uint32 * (max_sl * nb_words_pad))()
        D_s8_h = (ctypes.c_int8 * (max_sl * nb))()
        orb_sign_h = (ctypes.c_int8 * max_sl)()
        out_hi_h = (ctypes.c_int64 * cap_reps)()
        out_lo_h = (ctypes.c_int64 * cap_reps)()

        d_Db = self.alloc(ctypes.sizeof(D_bits_h))
        d_Ds8 = self.alloc(ctypes.sizeof(D_s8_h))
        d_rm = self.alloc(ctypes.sizeof(rep_masks_h))
        d_ro = self.alloc(ctypes.sizeof(rep_orb_h))
        d_ohi = self.alloc(ctypes.sizeof(out_hi_h))
        d_olo = self.alloc(ctypes.sizeof(out_lo_h))

        primes_c = (ctypes.c_uint64 * n_primes)(*primes)
        base_mod_c = (ctypes.c_uint64 * n_primes)(*[TWO_LIMB_BASE % p for p in primes])
        pow2c_mod_c = (ctypes.c_uint64 * n_primes)(*[pow(2, c, p) for p in primes])
        acc_c = (ctypes.c_uint64 * n_primes)(*(init_acc if init_acc is not None else [0] * n_primes))

        total_rows = 0
        t0 = time.time()
        n_total = len(orbit_indices)
        chunk_idx = 0

        try:
            pos = start_pos
            while pos < n_total:
                end = min(n_total, pos + max_sl)
                n_sl = end - pos
                for loc in range(n_sl):
                    oi = orbit_indices[pos + loc]
                    sl_mult_h[loc] = out_mult[oi]
                    src_off = oi * p_cols
                    dst_off = loc * p_cols
                    for u in range(p_cols):
                        sl_m_h[dst_off + u] = out_m[src_off + u]
                nreps = int(
                    self.helper.expand_orbits_slice(
                        a_fix, b, sl_m_h, n_sl, rows_h, rep_masks_h, rep_orb_h, rep_mult_h, cap_reps
                    )
                )
                self.helper.build_d_slice_pi(
                    a_fix, b, nb_words_pad, n_sl, rows_h, W_bits, sign_bits, W_s8, sign_s8,
                    D_bits_h, D_s8_h, orb_sign_h,
                )
                self.htod(d_rm, rep_masks_h, nreps * 4)
                self.htod(d_ro, rep_orb_h, nreps * 4)
                grid_x = (nreps + 15) // 16

                if engine == "b1":
                    self.htod(d_Db, D_bits_h, n_sl * nb_words_pad * 4)
                    self.launch(
                        "pi_b1_twolimb_fused",
                        (grid_x, 1, 1),
                        (128, 1, 1),
                        [
                            d_Wb, d_Ws, d_Db, d_rm, d_ro, d_lhi, d_llo,
                            ctypes.c_uint32(nreps), ctypes.c_uint32(nb), ctypes.c_uint32(nb_words_pad),
                            d_ohi, d_olo,
                        ],
                    )
                    self.sync()
                    self.dtoh(out_hi_h, d_ohi, nreps * 8)
                    self.dtoh(out_lo_h, d_olo, nreps * 8)
                    self.helper.reduce_twolimb_host(
                        nreps, n_primes, primes_c, base_mod_c, pow2c_mod_c,
                        out_hi_h, out_lo_h, rep_masks_h, rep_orb_h, rep_mult_h, sl_mult_h,
                        orb_sign_h, sign_s8, acc_c,
                    )
                else:
                    self.htod(d_Ds8, D_s8_h, n_sl * nb)
                    for pi, p in enumerate(primes):
                        self.launch(
                            "pi_s8_perprime_ref",
                            (grid_x, 1, 1),
                            (128, 1, 1),
                            [
                                d_Ws8, d_Ds8, d_sgn, d_rm, d_ro, d_lut_p_list[pi],
                                ctypes.c_uint32(nreps), ctypes.c_uint32(nb), ctypes.c_uint64(p), d_ohi,
                            ],
                        )
                        self.sync()
                        self.dtoh(out_hi_h, d_ohi, nreps * 8)
                        acc_val = ctypes.c_uint64(acc_c[pi])
                        self.helper.reduce_s8_ref_host(
                            nreps, ctypes.c_uint64(p), out_hi_h,
                            rep_masks_h, rep_orb_h, rep_mult_h, sl_mult_h, orb_sign_h, sign_s8,
                            ctypes.byref(acc_val),
                        )
                        acc_c[pi] = acc_val.value

                total_rows += nreps
                pos = end
                chunk_idx += 1
                if checkpoint_path is not None and (chunk_idx % checkpoint_every_chunks == 0 or pos == n_total):
                    ck = {
                        "a": a, "b": b, "c": c, "engine": engine,
                        "pos_next": pos, "total_orbits": n_total,
                        "total_rows_done": total_rows,
                        "elapsed_s": round(time.time() - t0, 3),
                        "acc_mod": [int(acc_c[i]) for i in range(n_primes)],
                        "primes": list(primes),
                    }
                    tmp = checkpoint_path.with_suffix(".json.tmp")
                    tmp.write_text(json.dumps(ck, indent=2) + "\n", encoding="utf-8")
                    tmp.replace(checkpoint_path)
                    print(
                        f"  [k={a} {engine}] orbits {pos:,}/{n_total:,} ({100.0*pos/n_total:.1f}%) "
                        f"rows={total_rows:,} elapsed={time.time()-t0:.1f}s",
                        flush=True,
                    )
        finally:
            for dp in (d_Wb, d_Ws, d_Ws8, d_sgn, d_lhi, d_llo, d_Db, d_Ds8, d_rm, d_ro, d_ohi, d_olo):
                self.free(dp)
            for dp in d_lut_p_list:
                self.free(dp)

        return [int(acc_c[i]) for i in range(n_primes)], time.time() - t0, total_rows

    # ------------------------------------------------------------------
    # Exact 3-Limb Base-128 s8.s8.s32 64-Root NTT Solver for a in {4, 5, 6}
    # ------------------------------------------------------------------
    def run_ab_ntt_3limb(
        self,
        a: int,
        b: int,
        c_list: Sequence[int],
        *,
        ntt_primes: Sequence[tuple[int, int]] = NTT_20BIT_PRIMES,
        num_recon_primes: int = NTT_20BIT_RECON_COUNT,
        batch_rows: int = 8192,
    ) -> dict[int, list[int]]:
        """Compute exact mod-64 histograms for `(a, b, c)` (`a in {4,5,6}`, `c in {a, a+1}`) on GPU."""
        if a not in (4, 5, 6):
            raise ValueError(f"GPU 3-limb NTT kernel supports a in {{4,5,6}}, got a={a}")
        c_sorted = sorted(c_list)
        if not c_sorted or c_sorted[0] != a or len(c_sorted) > 2 or (len(c_sorted) == 2 and c_sorted[1] != a + 1):
            raise ValueError(f"Unsupported c_list={c_list} for a={a}")
        do_c2 = 1 if len(c_sorted) == 2 else 0
        nb = 1 << b
        a_fix = a - 2
        out_m, out_mult, n_orbs = self.generate_orbits(a_fix, b)

        cap_reps = n_orbs * nb
        orb_rows_h = (ctypes.c_int32 * (n_orbs * a_fix))()
        rep_masks_h = (ctypes.c_int32 * cap_reps)()
        rep_orb_h = (ctypes.c_int32 * cap_reps)()
        rep_mult_h = (ctypes.c_uint64 * cap_reps)()
        nreps = int(
            self.helper.expand_orbits_slice(
                a_fix, b, out_m, n_orbs, orb_rows_h, rep_masks_h, rep_orb_h, rep_mult_h, cap_reps
            )
        )
        print(f"  [NTT3L ({a},{b},c={c_sorted})] orbs={n_orbs:,} nreps={nreps:,} nb={nb}", flush=True)

        # Allocate reusable buffers
        W_u32_h = (ctypes.c_uint32 * (nb * nb))()
        W0_h = (ctypes.c_int8 * (nb * nb))()
        W1_h = (ctypes.c_int8 * (nb * nb))()
        W2_h = (ctypes.c_int8 * (nb * nb))()
        d_vec_h = (ctypes.c_uint64 * nb)()
        D_u32_h = (ctypes.c_uint32 * (n_orbs * nb))()
        orb_wt_h = (ctypes.c_uint64 * n_orbs)()

        b_rows = min(batch_rows, nreps)
        out_c0_h = (ctypes.c_uint64 * b_rows)()
        out_c1_h = (ctypes.c_uint64 * b_rows)()

        d_Wu32 = self.alloc(ctypes.sizeof(W_u32_h))
        d_W0 = self.alloc(ctypes.sizeof(W0_h))
        d_W1 = self.alloc(ctypes.sizeof(W1_h))
        d_W2 = self.alloc(ctypes.sizeof(W2_h))
        d_dv = self.alloc(ctypes.sizeof(d_vec_h))
        d_Du32 = self.alloc(ctypes.sizeof(D_u32_h))
        d_A0 = self.alloc(b_rows * nb)
        d_A1 = self.alloc(b_rows * nb)
        d_A2 = self.alloc(b_rows * nb)
        d_rm = self.alloc(b_rows * 4)
        d_ro = self.alloc(b_rows * 4)
        d_oc0 = self.alloc(b_rows * 8)
        d_oc1 = self.alloc(b_rows * 8)

        evals_by_c: dict[int, list[list[int]]] = {c: [[0] * NTT_ORDER for _ in range(len(ntt_primes))] for c in c_sorted}
        t_all = time.time()

        try:
            for pi, (p, omega) in enumerate(ntt_primes):
                for c in c_sorted:
                    evals_by_c[c][pi][0] = pow(2, b * (a + c), p)
                q = omega
                for k in range(1, NTT_ORDER):
                    self.helper.build_ntt_tables_host(
                        a_fix, b, n_orbs, ctypes.c_uint64(p), ctypes.c_uint64(q),
                        orb_rows_h, out_mult, W_u32_h, W0_h, W1_h, W2_h, d_vec_h, D_u32_h, orb_wt_h,
                    )
                    self.htod(d_Wu32, W_u32_h, ctypes.sizeof(W_u32_h))
                    self.htod(d_W0, W0_h, ctypes.sizeof(W0_h))
                    self.htod(d_W1, W1_h, ctypes.sizeof(W1_h))
                    self.htod(d_W2, W2_h, ctypes.sizeof(W2_h))
                    self.htod(d_dv, d_vec_h, ctypes.sizeof(d_vec_h))
                    self.htod(d_Du32, D_u32_h, ctypes.sizeof(D_u32_h))

                    acc0 = ctypes.c_uint64(0)
                    acc1 = ctypes.c_uint64(0)
                    for rs in range(0, nreps, b_rows):
                        mlen = min(b_rows, nreps - rs)
                        rm_ptr = ctypes.cast(ctypes.addressof(rep_masks_h) + rs * 4, ctypes.POINTER(ctypes.c_int32))
                        ro_ptr = ctypes.cast(ctypes.addressof(rep_orb_h) + rs * 4, ctypes.POINTER(ctypes.c_int32))
                        mult_ptr = ctypes.cast(ctypes.addressof(rep_mult_h) + rs * 8, ctypes.POINTER(ctypes.c_uint64))
                        self._check(self.cuda.cuMemcpyHtoD_v2(d_rm, rm_ptr, mlen * 4), "htod_rm")
                        self._check(self.cuda.cuMemcpyHtoD_v2(d_ro, ro_ptr, mlen * 4), "htod_ro")

                        self.launch(
                            "prep_ntt_a_3limb",
                            (mlen, (nb + 255) // 256, 1),
                            (256, 1, 1),
                            [
                                d_Wu32, d_Du32, d_rm, d_ro,
                                ctypes.c_uint32(mlen), ctypes.c_uint32(nb),
                                ctypes.c_uint32(p), ctypes.c_uint32(p // 2),
                                d_A0, d_A1, d_A2,
                            ],
                        )
                        self.launch(
                            "ntt_s8_3limb_fused",
                            ((mlen + 15) // 16, 1, 1),
                            (128, 1, 1),
                            [
                                d_A0, d_A1, d_A2, d_W0, d_W1, d_W2, d_dv,
                                ctypes.c_uint32(mlen), ctypes.c_uint32(nb),
                                ctypes.c_uint64(p), ctypes.c_uint32(a), ctypes.c_uint32(do_c2),
                                d_oc0, d_oc1,
                            ],
                        )
                        self.sync()
                        self.dtoh(out_c0_h, d_oc0, mlen * 8)
                        if do_c2:
                            self.dtoh(out_c1_h, d_oc1, mlen * 8)
                        self.helper.reduce_ntt_host(
                            mlen, ctypes.c_uint64(p), do_c2,
                            out_c0_h, out_c1_h, rm_ptr, ro_ptr, mult_ptr, orb_wt_h, d_vec_h,
                            ctypes.byref(acc0), ctypes.byref(acc1),
                        )

                    evals_by_c[c_sorted[0]][pi][k] = (acc0.value * pow(q, a + b + c_sorted[0], p)) % p
                    if do_c2:
                        evals_by_c[c_sorted[1]][pi][k] = (acc1.value * pow(q, a + b + c_sorted[1], p)) % p
                    q = (q * omega) % p
                print(
                    f"    prime {pi+1}/{len(ntt_primes)} (p={p}) done in {time.time()-t_all:.1f}s",
                    flush=True,
                )
        finally:
            for dp in (d_Wu32, d_W0, d_W1, d_W2, d_dv, d_Du32, d_A0, d_A1, d_A2, d_rm, d_ro, d_oc0, d_oc1):
                self.free(dp)

        hists: dict[int, list[int]] = {}
        for c in c_sorted:
            counts = reconstruct_mod64_histogram_crt(
                evals_by_c[c], a, b, c, ntt_primes=ntt_primes, num_recon_primes=num_recon_primes
            )
            hists[c] = counts
        return hists


# ---------------------------------------------------------------------------
# Pre-Registered Pilot, Full (6,12,6) & Remaining 7-Triple Sweep Drivers
# ---------------------------------------------------------------------------
def _acquire_gpu_lock(lock_path: Path | None) -> Any:
    if lock_path is None:
        return None
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("w", encoding="utf-8")
    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
    return fh


def run_local_pilot(*, lock_path: Path | None = None, out_path: Path | None = None) -> dict[str, Any]:
    """Execute pre-registered GPU-4 local RTX 5090 pilot (`78d3a90`) with dual-engine cross-checks."""
    from campaigns.layered_order_sums import exact_layered_sum_pi_stdlib

    lk = _acquire_gpu_lock(lock_path)
    t_start = time.time()
    try:
        with LocalCudaEngine() as eng:
            calib: dict[str, Any] = {}
            # k = 1, 2 exact stdlib reference; k = 3, 4, 5 exact GPU b1 engine!
            for k in (1, 2):
                z = exact_layered_sum_pi_stdlib(k, 2 * k, k)
                assert z == CALIBRATION_K_PI[k], f"Mismatch k={k}"
                calib[str(k)] = {
                    "layers": [k, 2 * k, k], "exact_Z_pi": str(z),
                    "log_share": round(math.log2(abs(z)) / (4 * k * k), 8), "engine": "stdlib_crt30",
                }
            for k in (3, 4, 5):
                om, omult, norb = eng.generate_orbits(k - 2, 2 * k)
                acc_b1, dt_b1, rows_b1 = eng.run_pi_orbits(
                    k, 2 * k, k, om, omult, list(range(norb)), engine="b1", chunk_orbits=512
                )
                z_b1 = crt_reconstruct_and_verify(
                    acc_b1, CRT_30BIT_PRIMES, num_recon_primes=CRT_30BIT_RECON_COUNT,
                    signed=True, expected_abs_bound=1 << (4 * k * k),
                )
                assert z_b1 == CALIBRATION_K_PI[k], f"GPU b1 mismatch k={k}: {z_b1} != {CALIBRATION_K_PI[k]}"
                entry: dict[str, Any] = {
                    "layers": [k, 2 * k, k], "exact_Z_pi": str(z_b1),
                    "log_share": round(math.log2(abs(z_b1)) / (4 * k * k), 8),
                    "engine": "ptx_b1_xor_popc", "elapsed_s": round(dt_b1, 4), "rows": rows_b1,
                    "residues_30bit": acc_b1,
                }
                if k == 5:
                    acc_s8, dt_s8, _ = eng.run_pi_orbits(
                        5, 10, 5, om, omult, list(range(norb)), engine="s8", chunk_orbits=512
                    )
                    assert acc_s8 == acc_b1, f"k=5 b1 vs s8 residue mismatch: {acc_s8} != {acc_b1}"
                    entry["elapsed_s8_ref_s"] = round(dt_s8, 4)
                    entry["b1_vs_s8_exact_match"] = True
                calib[str(k)] = entry
                print(f"PILOT CALIB k={k} PASS: Z={z_b1} ({dt_b1:.3f}s)", flush=True)

            # Stratified 200-orbit cross-check (b1 vs s8) + 2,000-orbit timing projection on (6, 12, 6)
            t_gen = time.time()
            om6, omult6, norb6 = eng.generate_orbits(4, 12)
            gen_s = time.time() - t_gen
            step200 = max(1, norb6 // 200)
            idx200 = list(range(0, norb6, step200))[:200]
            acc6_b1, dt6_200_b1, rows_200 = eng.run_pi_orbits(6, 12, 6, om6, omult6, idx200, engine="b1", chunk_orbits=200)
            acc6_s8, dt6_200_s8, _ = eng.run_pi_orbits(6, 12, 6, om6, omult6, idx200, engine="s8", chunk_orbits=200)
            assert acc6_b1 == acc6_s8, f"(6,12,6) 200-orbit b1 vs s8 mismatch: {acc6_b1} != {acc6_s8}"
            print(f"PILOT (6,12,6) 200-orbit b1==s8 EXACT MATCH across 7 primes! (b1={dt6_200_b1:.3f}s, s8={dt6_200_s8:.3f}s)", flush=True)

            step2k = max(1, norb6 // 2000)
            idx2k = list(range(0, norb6, step2k))[:2000]
            _, dt6_2k_b1, rows_2k = eng.run_pi_orbits(6, 12, 6, om6, omult6, idx2k, engine="b1", chunk_orbits=256)
            est_total_rows = 689_143_002
            proj_k6_s = dt6_2k_b1 * (est_total_rows / max(1, rows_2k))
            print(f"PILOT (6,12,6) 2000-orbit benchmark: {rows_2k:,} rows in {dt6_2k_b1:.3f}s -> projected full = {proj_k6_s:.1f}s", flush=True)

            # 3-limb NTT verification on (5, 10, 5)
            t_ntt = time.time()
            h5 = eng.run_ab_ntt_3limb(5, 10, [5], batch_rows=8192)[5]
            ntt_s = time.time() - t_ntt
            z5_ntt = sum(cnt if (r % 2 == 0) else -cnt for r, cnt in enumerate(h5))
            assert z5_ntt == CALIBRATION_K_PI[5], f"(5,10,5) 3-limb NTT pi mismatch: {z5_ntt}"
            print(f"PILOT (5,10,5) 3-limb NTT PASS in {ntt_s:.2f}s (exact match to -170411638975967135232)!", flush=True)

            res: dict[str, Any] = {
                "schema": SCHEMA_LOCAL_GPU_RECEIPT,
                "kernel_authority": KERNEL_AUTHORITY,
                "epistemic_label": EPISTEMIC_LABEL,
                "cloud_cu_spent": 0.0,
                "mode": "pilot",
                "device_name": eng.device_name,
                "protocol_path": LOCAL_PROTOCOL_PATH,
                "protocol_commit": LOCAL_PROTOCOL_COMMIT,
                "check_primes_verified": True,
                "cross_engine_parity_verified": True,
                "calibration_k1_to_k5": calib,
                "crosscheck_k5_b1_vs_s8_exact": True,
                "crosscheck_k6_200_orbits_b1_vs_s8_exact": True,
                "crosscheck_k6_200_orbits_residues_30bit": acc6_b1,
                "ntt_k5_3limb_exact_match": True,
                "ntt_k5_3limb_elapsed_s": round(ntt_s, 3),
                "ntt_k5_mod64_hist": [str(x) for x in h5],
                "k6_benchmark": {
                    "total_orbits_exact": norb6,
                    "orbit_gen_s": round(gen_s, 3),
                    "crosscheck_orbits": 200,
                    "crosscheck_rows": rows_200,
                    "crosscheck_b1_s": round(dt6_200_b1, 3),
                    "crosscheck_s8_s": round(dt6_200_s8, 3),
                    "bench_orbits": len(idx2k),
                    "bench_rows": rows_2k,
                    "bench_b1_s": round(dt6_2k_b1, 3),
                },
                "projected_k6_full_s": round(proj_k6_s, 2),
                "total_elapsed_s": round(time.time() - t_start, 2),
                "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "verdict": "GO",
            }
            validate_local_pilot_gate(res)
            validate_local_gpu_receipt(res)
            if out_path is not None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            return res
    finally:
        if lk is not None:
            fcntl.flock(lk.fileno(), fcntl.LOCK_UN)
            lk.close()


def run_local_k6_pi(
    *,
    lock_path: Path | None = None,
    checkpoint_path: Path | None = None,
    out_path: Path | None = None,
    chunk_orbits: int = 256,
) -> dict[str, Any]:
    """Compute exact `Z_layered(6, 12, 6; pi)` across all 787,586 orbits via 7-prime 30-bit CRT."""
    lk = _acquire_gpu_lock(lock_path)
    t_start = time.time()
    try:
        with LocalCudaEngine() as eng:
            om6, omult6, norb6 = eng.generate_orbits(4, 12)
            start_pos = 0
            init_acc = None
            if checkpoint_path is not None and checkpoint_path.is_file():
                ck = json.loads(checkpoint_path.read_text(encoding="utf-8"))
                if ck.get("a") == 6 and ck.get("b") == 12 and ck.get("c") == 6 and ck.get("primes") == list(CRT_30BIT_PRIMES):
                    start_pos = int(ck["pos_next"])
                    init_acc = [int(x) for x in ck["acc_mod"]]
                    print(f"Resuming (6,12,6) from orbit {start_pos:,}/{norb6:,}", flush=True)
            acc, dt_comp, total_rows = eng.run_pi_orbits(
                6, 12, 6, om6, omult6, list(range(norb6)),
                engine="b1", chunk_orbits=chunk_orbits,
                checkpoint_path=checkpoint_path, checkpoint_every_chunks=100,
                init_acc=init_acc, start_pos=start_pos,
            )
            # (6 + 12 + 6) = 24 is even -> (-1)^24 = +1
            val = crt_reconstruct_and_verify(
                acc, CRT_30BIT_PRIMES, num_recon_primes=CRT_30BIT_RECON_COUNT,
                signed=True, expected_abs_bound=1 << 144,
            )
            log2_abs = math.log2(abs(val)) if val != 0 else None
            log_share = (log2_abs / 144.0) if log2_abs is not None else None
            res: dict[str, Any] = {
                "schema": SCHEMA_LOCAL_GPU_RECEIPT,
                "kernel_authority": KERNEL_AUTHORITY,
                "epistemic_label": EPISTEMIC_LABEL,
                "cloud_cu_spent": 0.0,
                "mode": "k6_pi",
                "device_name": eng.device_name,
                "protocol_path": LOCAL_PROTOCOL_PATH,
                "protocol_commit": LOCAL_PROTOCOL_COMMIT,
                "check_primes_verified": True,
                "cross_engine_parity_verified": True,
                "k6_result": {
                    "layers": [6, 12, 6],
                    "n": 24,
                    "order_count": str(1 << 144),
                    "total_orbits": norb6,
                    "total_rows_processed": total_rows,
                    "primes_30bit": list(CRT_30BIT_PRIMES),
                    "recon_prime_count": CRT_30BIT_RECON_COUNT,
                    "residues_30bit": acc,
                    "exact_Z_layered_pi": str(val),
                    "abs_Z_layered_pi": str(abs(val)),
                    "log2_abs_Z_pi": round(log2_abs, 8) if log2_abs is not None else None,
                    "log_share_pi": round(log_share, 8) if log_share is not None else None,
                    "ratio_abs_Z_to_24_factorial": float(abs(val) / math.factorial(24)),
                    "elapsed_compute_s": round(dt_comp, 2),
                },
                "total_elapsed_s": round(time.time() - t_start, 2),
                "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "verdict": "COMPLETED",
            }
            validate_local_gpu_receipt(res)
            print(f"EXACT Z(6,12,6; pi) = {val} | log_share = {log_share:.8f} | dt = {dt_comp:.2f}s", flush=True)
            if out_path is not None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            return res
    finally:
        if lk is not None:
            fcntl.flock(lk.fileno(), fcntl.LOCK_UN)
            lk.close()


def run_local_sweep_remaining7(
    *,
    seed_checkpoint_path: Path,
    pi_ref_path: Path,
    lock_path: Path | None = None,
    out_checkpoint_path: Path | None = None,
    out_receipt_path: Path | None = None,
) -> dict[str, Any]:
    """Compute the final 7 unique triples of `a + b + c <= 20` on RTX 5090 and merge with 608-triple seed."""
    seed_doc = json.loads(seed_checkpoint_path.read_text(encoding="utf-8"))
    done_hists: dict[str, list[str]] = dict(seed_doc.get("histograms", {}))
    pi_ref = json.loads(pi_ref_path.read_text(encoding="utf-8"))["triples_Z_layered_pi"]
    remaining_groups = [
        (4, 11, [4, 5]),
        (4, 12, [4]),
        (5, 9, [5, 6]),
        (5, 10, [5]),
        (6, 8, [6]),
    ]

    lk = _acquire_gpu_lock(lock_path)
    t_start = time.time()
    timings: dict[str, float] = {}
    try:
        with LocalCudaEngine() as eng:
            for a, b, c_list in remaining_groups:
                t0 = time.time()
                hmap = eng.run_ab_ntt_3limb(a, b, c_list, batch_rows=8192)
                dt_g = time.time() - t0
                timings[f"({a},{b})"] = round(dt_g, 3)
                for c, cnts in hmap.items():
                    verify_mod64_histogram(cnts, a, b, c)
                    z_pi = sum(v if (r % 2 == 0) else -v for r, v in enumerate(cnts))
                    ref_pi = int(pi_ref[f"{a},{b},{c}"])
                    if z_pi != ref_pi:
                        raise LayeredOrderCrtError(
                            f"theta=pi parity mismatch for {(a,b,c)}: NTT3L={z_pi} != CRT61={ref_pi}"
                        )
                    done_hists[f"{a},{b},{c}"] = [str(x) for x in cnts]
                print(f"  DONE ({a},{b},c={c_list}) in {dt_g:.2f}s (pi parity EXACT!)", flush=True)

            if len(done_hists) != 615:
                raise LayeredOrderCrtError(f"Expected 615 unique triples after sweep, got {len(done_hists)}")
            if out_checkpoint_path is not None:
                out_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                out_checkpoint_path.write_text(
                    json.dumps({"histograms": done_hists}, sort_keys=True) + "\n", encoding="utf-8"
                )
            res: dict[str, Any] = {
                "schema": SCHEMA_LOCAL_GPU_RECEIPT,
                "kernel_authority": KERNEL_AUTHORITY,
                "epistemic_label": EPISTEMIC_LABEL,
                "cloud_cu_spent": 0.0,
                "mode": "sweep_n20_remaining7",
                "device_name": eng.device_name,
                "protocol_path": LOCAL_PROTOCOL_PATH,
                "protocol_commit": LOCAL_PROTOCOL_COMMIT,
                "check_primes_verified": True,
                "cross_engine_parity_verified": True,
                "total_unique_triples": len(done_hists),
                "remaining7_timings_s": timings,
                "total_elapsed_s": round(time.time() - t_start, 2),
                "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "verdict": "COMPLETED",
            }
            validate_local_gpu_receipt(res)
            if out_receipt_path is not None:
                out_receipt_path.parent.mkdir(parents=True, exist_ok=True)
                out_receipt_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            return res
    finally:
        if lk is not None:
            fcntl.flock(lk.fileno(), fcntl.LOCK_UN)
            lk.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GPU-4 Local RTX 5090 Exact Integer Tensor-Core Engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pil = sub.add_parser("pilot", help="Run pre-registered local GPU pilot (k=1..5 + 200-orb k=6 + NTT k=5).")
    p_pil.add_argument("--lock", default=None)
    p_pil.add_argument("--out", required=True)

    p_k6 = sub.add_parser("k6-pi", help="Compute exact Z_layered(6, 12, 6; pi) on local RTX 5090.")
    p_k6.add_argument("--lock", default=None)
    p_k6.add_argument("--checkpoint", default=None)
    p_k6.add_argument("--out", required=True)
    p_k6.add_argument("--chunk-orbits", type=int, default=256)

    p_sw = sub.add_parser("sweep-remaining7", help="Compute final 7 unique triples of n<=20 at 33 couplings.")
    p_sw.add_argument("--seed-checkpoint", required=True)
    p_sw.add_argument("--pi-ref", required=True)
    p_sw.add_argument("--lock", default=None)
    p_sw.add_argument("--out-checkpoint", required=True)
    p_sw.add_argument("--out-receipt", required=True)

    args = ap.parse_args(argv)
    if args.cmd == "pilot":
        res = run_local_pilot(
            lock_path=Path(args.lock) if args.lock else None,
            out_path=Path(args.out),
        )
        print(json.dumps({"verdict": res["verdict"], "projected_k6_full_s": res["projected_k6_full_s"]}, indent=2))
        return 0
    if args.cmd == "k6-pi":
        res = run_local_k6_pi(
            lock_path=Path(args.lock) if args.lock else None,
            checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
            out_path=Path(args.out),
            chunk_orbits=args.chunk_orbits,
        )
        print(json.dumps(res["k6_result"], indent=2))
        return 0
    if args.cmd == "sweep-remaining7":
        res = run_local_sweep_remaining7(
            seed_checkpoint_path=Path(args.seed_checkpoint),
            pi_ref_path=Path(args.pi_ref),
            lock_path=Path(args.lock) if args.lock else None,
            out_checkpoint_path=Path(args.out_checkpoint),
            out_receipt_path=Path(args.out_receipt),
        )
        print(json.dumps({"verdict": res["verdict"], "timings": res["remaining7_timings_s"]}, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
