#!/usr/bin/env python3
"""Zero-dependency CUDA Driver API (`libcuda.so.1`) PTX 8.0 strict IEEE-754 FP64 SDP solver.

Pure Python >= 3.10 standard library at module top level (`pyproject.toml` `dependencies = []`,
`KERNEL_AUTHORITY == 0`, zero `torch`, zero `nvcc`, zero cloud rental). Runs sparse rank-2
Gram-matrix Schur complement assembly, blocked lower-triangular Cholesky factorization
(`potrf` + `trsm` + tiled `32x32` `syrk`), and triangular forward/backward solves strictly
in IEEE-754 `f64` (`fma.rn.f64`) directly on a local NVIDIA GPU via `ctypes` + `libcuda.so.1`.

Floating-point multipliers are strictly untrusted (`computed_not_proved`): every candidate
multiplier vector is rounded to exact integers by `control/lifted_search.py` /
`control/lifted_sdp_batch.py` and checked by `control/lifted_certificate.py::check` before
`Lifted.safe_of_check` in unmodified `nanoda_lib 0.4.33` and Lean `v4.37.0` acts as sole judge.
"""
from __future__ import annotations

import array
import ctypes
import math
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from control.lifted_sdp import (
    MatrixProgram,
    Solution,
    cholesky as _py_cholesky,
    dot as _py_dot,
    matmul as _py_matmul,
    spd_inverse as _py_spd_inverse,
)
from guards.pple_receipt import assert_zero_pii

KERNEL_AUTHORITY: int = 0
DEFAULT_PARITY_MAX_REL_ERR: float = 1e-4

# Forbidden lower-precision PTX tokens (strict IEEE-754 f64 only).
_FORBIDDEN_PTX_RE = re.compile(
    r"(?:\.(?:f32|f16|bf16|tf32|e4m3|e5m2)\b|\bmma\.sync\b|\bwgmma\b)"
)
_REQUIRED_FP64_PTX_RE = re.compile(r"\bfma\.rn\.f64\b")


class CudaFp64GuardError(ValueError):
    """Fail-closed guard violation for strict FP64 PTX, parity, or local receipt validation."""


# ---------------------------------------------------------------------------
# Strict IEEE-754 FP64 PTX 8.0 Kernel Source (Zero f32 / f16 / bf16 / tf32)
# ---------------------------------------------------------------------------
PTX_LIFTED_SDP_F64_SOURCE: str = r"""
.version 8.0
.target sm_80
.address_size 64

// 1. Exact sparse rank-2 Gram-matrix Schur complement (lower triangle r >= c) in strict .f64.
//    S[r, c] = 0.25 * sum_{a in fact[r]} sum_{b in fact[c]} c_a c_b * (
//                GZ[qa, pb]*GX[pa, qb] + GZ[qa, qb]*GX[pa, pb]
//              + GZ[pa, pb]*GX[qa, qb] + GZ[pa, qb]*GX[qa, pb])
//    S[r, r] += lp_diag[r]  (r < M)
//    S[M, c] = sum_{a in fact[c]} c_a * GZX[pa, qa]  (c < M)
//    S[M, M] = tr_zx
//    Also stores diagonal diag_out[r] = S[r, r].
.visible .entry schur_gram_csr_f64(
    .param .u64 p_S,
    .param .u64 p_diag,
    .param .u64 p_GZ,
    .param .u64 p_GX,
    .param .u64 p_GZX,
    .param .u64 p_ptr,
    .param .u64 p_tc,
    .param .u64 p_tp,
    .param .u64 p_tq,
    .param .u64 p_lp,
    .param .u32 p_M,
    .param .u32 p_nvec,
    .param .f64 p_trzx
)
{
    .reg .u64 %rd<22>;
    .reg .u32 %r<24>;
    .reg .f64 %fd<16>;
    .reg .pred %p<10>;

    ld.param.u64 %rd0, [p_S];
    ld.param.u64 %rd1, [p_diag];
    ld.param.u64 %rd2, [p_GZ];
    ld.param.u64 %rd3, [p_GX];
    ld.param.u64 %rd4, [p_GZX];
    ld.param.u64 %rd5, [p_ptr];
    ld.param.u64 %rd6, [p_tc];
    ld.param.u64 %rd7, [p_tp];
    ld.param.u64 %rd8, [p_tq];
    ld.param.u64 %rd9, [p_lp];
    ld.param.u32 %r0, [p_M];
    ld.param.u32 %r1, [p_nvec];
    ld.param.f64 %fd0, [p_trzx];

    mov.u32 %r2, %ctaid.y;
    mov.u32 %r3, %ntid.y;
    mov.u32 %r4, %tid.y;
    mad.lo.u32 %r5, %r2, %r3, %r4;   // r

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r6, %r2, %r3, %r4;   // c

    add.u32 %r7, %r0, 1;             // M1 = M + 1
    setp.ge.u32 %p0, %r5, %r7;
    setp.ge.u32 %p1, %r6, %r7;
    or.pred %p0, %p0, %p1;
    setp.lt.u32 %p2, %r5, %r6;
    or.pred %p0, %p0, %p2;
    @%p0 bra EXIT;

    // Destination pointer S[r * M1 + c]
    mul.wide.u32 %rd10, %r5, %r7;
    cvt.u64.u32 %rd11, %r6;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 3;
    add.u64 %rd10, %rd0, %rd10;

    // Case r == M
    setp.eq.u32 %p3, %r5, %r0;
    @%p3 bra LAST_ROW;

    // General lower-triangle entry: r < M, c <= r
    mul.wide.u32 %rd12, %r5, 4;
    add.u64 %rd12, %rd5, %rd12;
    ld.global.u32 %r8, [%rd12];       // a_start = ptr[r]
    ld.global.u32 %r9, [%rd12 + 4];   // a_end   = ptr[r+1]

    mul.wide.u32 %rd12, %r6, 4;
    add.u64 %rd12, %rd5, %rd12;
    ld.global.u32 %r10, [%rd12];      // b_start = ptr[c]
    ld.global.u32 %r11, [%rd12 + 4];  // b_end   = ptr[c+1]

    mov.f64 %fd1, 0d0000000000000000; // acc = 0.0
    mov.u32 %r12, %r8;                // a = a_start
LOOP_A:
    setp.ge.u32 %p4, %r12, %r9;
    @%p4 bra END_A;

    mul.wide.u32 %rd13, %r12, 8;
    add.u64 %rd13, %rd6, %rd13;
    ld.global.f64 %fd2, [%rd13];      // ca = tc[a]

    mul.wide.u32 %rd13, %r12, 4;
    add.u64 %rd14, %rd7, %rd13;
    ld.global.u32 %r14, [%rd14];      // pa = tp[a]
    add.u64 %rd14, %rd8, %rd13;
    ld.global.u32 %r15, [%rd14];      // qa = tq[a]

    // Base row offsets pa * n_vec and qa * n_vec
    mul.lo.u32 %r16, %r14, %r1;       // pa * n_vec
    mul.lo.u32 %r17, %r15, %r1;       // qa * n_vec

    mov.f64 %fd3, 0d0000000000000000; // inner_acc = 0.0
    mov.u32 %r13, %r10;               // b = b_start
LOOP_B:
    setp.ge.u32 %p5, %r13, %r11;
    @%p5 bra END_B;

    mul.wide.u32 %rd15, %r13, 8;
    add.u64 %rd15, %rd6, %rd15;
    ld.global.f64 %fd4, [%rd15];      // cb = tc[b]

    mul.wide.u32 %rd15, %r13, 4;
    add.u64 %rd16, %rd7, %rd15;
    ld.global.u32 %r18, [%rd16];      // pb = tp[b]
    add.u64 %rd16, %rd8, %rd15;
    ld.global.u32 %r19, [%rd16];      // qb = tq[b]

    // 4 indices: (qa, pb), (pa, qb), (qa, qb), (pa, pb)
    add.u32 %r20, %r17, %r18; mul.wide.u32 %rd17, %r20, 8;
    add.u64 %rd18, %rd2, %rd17; ld.global.f64 %fd5, [%rd18]; // GZ[qa, pb]
    add.u64 %rd18, %rd3, %rd17; ld.global.f64 %fd6, [%rd18]; // GX[qa, pb]

    add.u32 %r20, %r16, %r19; mul.wide.u32 %rd17, %r20, 8;
    add.u64 %rd18, %rd2, %rd17; ld.global.f64 %fd7, [%rd18]; // GZ[pa, qb]
    add.u64 %rd18, %rd3, %rd17; ld.global.f64 %fd8, [%rd18]; // GX[pa, qb]

    add.u32 %r20, %r17, %r19; mul.wide.u32 %rd17, %r20, 8;
    add.u64 %rd18, %rd2, %rd17; ld.global.f64 %fd9, [%rd18]; // GZ[qa, qb]
    add.u64 %rd18, %rd3, %rd17; ld.global.f64 %fd10, [%rd18]; // GX[qa, qb]

    add.u32 %r20, %r16, %r18; mul.wide.u32 %rd17, %r20, 8;
    add.u64 %rd18, %rd2, %rd17; ld.global.f64 %fd11, [%rd18]; // GZ[pa, pb]
    add.u64 %rd18, %rd3, %rd17; ld.global.f64 %fd12, [%rd18]; // GX[pa, pb]

    // term = GZ[qa,pb]*GX[pa,qb] + GZ[qa,qb]*GX[pa,pb] + GZ[pa,pb]*GX[qa,qb] + GZ[pa,qb]*GX[qa,pb]
    mul.rn.f64 %fd13, %fd5, %fd8;
    fma.rn.f64 %fd13, %fd9, %fd12, %fd13;
    fma.rn.f64 %fd13, %fd11, %fd10, %fd13;
    fma.rn.f64 %fd13, %fd7, %fd6, %fd13;

    fma.rn.f64 %fd3, %fd4, %fd13, %fd3;
    add.u32 %r13, %r13, 1;
    bra LOOP_B;
END_B:
    mov.f64 %fd14, 0d3FD0000000000000; // 0.25
    mul.rn.f64 %fd14, %fd14, %fd2;
    fma.rn.f64 %fd1, %fd14, %fd3, %fd1;
    add.u32 %r12, %r12, 1;
    bra LOOP_A;
END_A:
    setp.eq.u32 %p6, %r5, %r6;
    @!%p6 bra STORE_GEN;
    mul.wide.u32 %rd19, %r5, 8;
    add.u64 %rd20, %rd9, %rd19;
    ld.global.f64 %fd15, [%rd20];
    add.rn.f64 %fd1, %fd1, %fd15;
    add.u64 %rd21, %rd1, %rd19;
    st.global.f64 [%rd21], %fd1;
STORE_GEN:
    st.global.f64 [%rd10], %fd1;
    bra EXIT;

LAST_ROW:
    setp.eq.u32 %p7, %r6, %r0;
    @%p7 bra LAST_DIAG;

    mul.wide.u32 %rd12, %r6, 4;
    add.u64 %rd12, %rd5, %rd12;
    ld.global.u32 %r10, [%rd12];
    ld.global.u32 %r11, [%rd12 + 4];
    mov.f64 %fd1, 0d0000000000000000;
    mov.u32 %r13, %r10;
LOOP_LAST:
    setp.ge.u32 %p5, %r13, %r11;
    @%p5 bra END_LAST;
    mul.wide.u32 %rd15, %r13, 8;
    add.u64 %rd15, %rd6, %rd15;
    ld.global.f64 %fd4, [%rd15];
    mul.wide.u32 %rd15, %r13, 4;
    add.u64 %rd16, %rd7, %rd15; ld.global.u32 %r18, [%rd16];
    add.u64 %rd16, %rd8, %rd15; ld.global.u32 %r19, [%rd16];
    mad.lo.u32 %r20, %r18, %r1, %r19;
    mul.wide.u32 %rd17, %r20, 8;
    add.u64 %rd18, %rd4, %rd17;
    ld.global.f64 %fd5, [%rd18];
    fma.rn.f64 %fd1, %fd4, %fd5, %fd1;
    add.u32 %r13, %r13, 1;
    bra LOOP_LAST;
END_LAST:
    st.global.f64 [%rd10], %fd1;
    bra EXIT;

LAST_DIAG:
    st.global.f64 [%rd10], %fd0;
    mul.wide.u32 %rd19, %r0, 8;
    add.u64 %rd21, %rd1, %rd19;
    st.global.f64 [%rd21], %fd0;

EXIT:
    ret;
}

// 2. Copy lower triangle of S to L and add diagonal regularization `reg` in strict .f64.
.visible .entry copy_add_reg_lower_f64(
    .param .u64 p_L,
    .param .u64 p_S,
    .param .f64 p_reg,
    .param .u32 p_M1
)
{
    .reg .u64 %rd<6>;
    .reg .u32 %r<8>;
    .reg .f64 %fd<4>;
    .reg .pred %p<5>;

    ld.param.u64 %rd0, [p_L];
    ld.param.u64 %rd1, [p_S];
    ld.param.f64 %fd0, [p_reg];
    ld.param.u32 %r0, [p_M1];

    mov.u32 %r1, %ctaid.y; mov.u32 %r2, %ntid.y; mov.u32 %r3, %tid.y;
    mad.lo.u32 %r4, %r1, %r2, %r3; // r
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mad.lo.u32 %r5, %r1, %r2, %r3; // c

    setp.ge.u32 %p0, %r4, %r0;
    setp.ge.u32 %p1, %r5, %r0;
    or.pred %p0, %p0, %p1;
    setp.lt.u32 %p2, %r4, %r5;
    or.pred %p0, %p0, %p2;
    @%p0 bra EXIT;

    mul.wide.u32 %rd2, %r4, %r0;
    cvt.u64.u32 %rd3, %r5;
    add.u64 %rd2, %rd2, %rd3;
    shl.b64 %rd2, %rd2, 3;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f64 %fd1, [%rd4];
    setp.eq.u32 %p3, %r4, %r5;
    @%p3 add.rn.f64 %fd1, %fd1, %fd0;
    add.u64 %rd5, %rd0, %rd2;
    st.global.f64 [%rd5], %fd1;
EXIT:
    ret;
}

// 3. Unblocked panel Cholesky (kb <= 32) on diagonal block L[k0..k0+kb-1, k0..k0+kb-1].
//    Single CTA of 32 threads. Sets d_flag[0] = 1 fail-closed if any pivot is not > 0.
.visible .entry potrf_panel_f64(
    .param .u64 p_L,
    .param .u32 p_M1,
    .param .u32 p_k0,
    .param .u32 p_kb,
    .param .u64 p_flag
)
{
    .shared .align 8 .f64 shP[1024];
    .shared .align 8 .f64 shInv[1];
    .shared .align 4 .u32 shFail[1];
    .reg .u64 %rd<16>;
    .reg .u32 %r<16>;
    .reg .f64 %fd<10>;
    .reg .pred %p<10>;

    ld.param.u64 %rd0, [p_L];
    ld.param.u32 %r0, [p_M1];
    ld.param.u32 %r1, [p_k0];
    ld.param.u32 %r2, [p_kb];
    ld.param.u64 %rd1, [p_flag];

    mov.u32 %r3, %tid.x; // 0..31
    mov.u64 %rd2, shP;
    mov.u64 %rd3, shInv;
    mov.u64 %rd4, shFail;

    setp.eq.u32 %p0, %r3, 0;
    @%p0 ld.global.u32 %r4, [%rd1];
    @%p0 st.shared.u32 [%rd4], %r4;
    bar.sync 0;
    ld.shared.u32 %r4, [%rd4];
    setp.ne.u32 %p1, %r4, 0;
    @%p1 bra EXIT;

    // Load lower triangle of kb x kb block: thread tid loads row tid (c = 0..tid)
    setp.lt.u32 %p2, %r3, %r2;
    @!%p2 bra AFTER_LOAD;
    add.u32 %r5, %r1, %r3;      // global row = k0 + tid
    mul.wide.u32 %rd5, %r5, %r0;
    cvt.u64.u32 %rd6, %r1;
    add.u64 %rd5, %rd5, %rd6;
    shl.b64 %rd5, %rd5, 3;
    add.u64 %rd5, %rd0, %rd5;   // &L[k0 + tid, k0]

    shl.b32 %r6, %r3, 5;
    mul.wide.u32 %rd7, %r6, 8;
    add.u64 %rd7, %rd2, %rd7;   // &shP[tid * 32]

    mov.u32 %r7, 0;
LOAD_C:
    setp.gt.u32 %p3, %r7, %r3;
    @%p3 bra AFTER_LOAD;
    mul.wide.u32 %rd8, %r7, 8;
    add.u64 %rd9, %rd5, %rd8;
    ld.global.f64 %fd0, [%rd9];
    add.u64 %rd10, %rd7, %rd8;
    st.shared.f64 [%rd10], %fd0;
    add.u32 %r7, %r7, 1;
    bra LOAD_C;
AFTER_LOAD:
    bar.sync 0;

    // Factor j = 0 .. kb - 1
    mov.u32 %r8, 0;
LOOP_J:
    setp.ge.u32 %p4, %r8, %r2;
    @%p4 bra STORE_BACK;

    setp.eq.u32 %p0, %r3, 0;
    @!%p0 bra SYNC_PIV;
    shl.b32 %r9, %r8, 5;
    add.u32 %r9, %r9, %r8;
    mul.wide.u32 %rd8, %r9, 8;
    add.u64 %rd9, %rd2, %rd8;
    ld.shared.f64 %fd1, [%rd9];
    mov.f64 %fd2, 0d0000000000000000;
    setp.gt.f64 %p5, %fd1, %fd2;
    @%p5 bra PIV_OK;
    mov.u32 %r10, 1;
    st.shared.u32 [%rd4], %r10;
    st.global.u32 [%rd1], %r10;
    bra SYNC_PIV;
PIV_OK:
    sqrt.rn.f64 %fd3, %fd1;
    st.shared.f64 [%rd9], %fd3;
    mov.f64 %fd4, 0d3FF0000000000000; // 1.0
    div.rn.f64 %fd5, %fd4, %fd3;
    st.shared.f64 [%rd3], %fd5;
SYNC_PIV:
    bar.sync 0;
    ld.shared.u32 %r4, [%rd4];
    setp.ne.u32 %p1, %r4, 0;
    @%p1 bra EXIT;

    // Scale column j for rows tid > j
    setp.gt.u32 %p6, %r3, %r8;
    and.pred %p6, %p6, %p2;
    @!%p6 bra SYNC_SCALE;
    ld.shared.f64 %fd5, [%rd3];
    shl.b32 %r9, %r3, 5;
    add.u32 %r9, %r9, %r8;
    mul.wide.u32 %rd8, %r9, 8;
    add.u64 %rd9, %rd2, %rd8;
    ld.shared.f64 %fd6, [%rd9];
    mul.rn.f64 %fd6, %fd6, %fd5;
    st.shared.f64 [%rd9], %fd6;
SYNC_SCALE:
    bar.sync 0;

    // Trailing rank-1 update inside panel for row tid > j, col c in (j, tid]
    @!%p6 bra SYNC_UPD;
    shl.b32 %r9, %r3, 5;
    add.u32 %r10, %r9, %r8;
    mul.wide.u32 %rd8, %r10, 8;
    add.u64 %rd9, %rd2, %rd8;
    ld.shared.f64 %fd6, [%rd9]; // L[tid, j]
    neg.f64 %fd6, %fd6;

    add.u32 %r11, %r8, 1; // c = j + 1
LOOP_PC:
    setp.gt.u32 %p7, %r11, %r3;
    @%p7 bra SYNC_UPD;
    shl.b32 %r12, %r11, 5;
    add.u32 %r12, %r12, %r8;
    mul.wide.u32 %rd10, %r12, 8;
    add.u64 %rd11, %rd2, %rd10;
    ld.shared.f64 %fd7, [%rd11]; // L[c, j]

    add.u32 %r13, %r9, %r11;
    mul.wide.u32 %rd12, %r13, 8;
    add.u64 %rd13, %rd2, %rd12;
    ld.shared.f64 %fd8, [%rd13]; // L[tid, c]
    fma.rn.f64 %fd8, %fd6, %fd7, %fd8;
    st.shared.f64 [%rd13], %fd8;
    add.u32 %r11, %r11, 1;
    bra LOOP_PC;
SYNC_UPD:
    bar.sync 0;
    add.u32 %r8, %r8, 1;
    bra LOOP_J;

STORE_BACK:
    @!%p2 bra EXIT;
    mov.u32 %r7, 0;
STORE_C:
    setp.gt.u32 %p3, %r7, %r3;
    @%p3 bra EXIT;
    mul.wide.u32 %rd8, %r7, 8;
    add.u64 %rd10, %rd7, %rd8;
    ld.shared.f64 %fd0, [%rd10];
    add.u64 %rd9, %rd5, %rd8;
    st.global.f64 [%rd9], %fd0;
    add.u32 %r7, %r7, 1;
    bra STORE_C;
EXIT:
    ret;
}

// 4. Strip triangular solve L[r, k0..k0+kb-1] *= L_{kk}^{-T} for r in [k0+kb, M1).
//    1D grid of 128-thread blocks; each block caches L_{kk} (kb <= 32) in shared memory.
.visible .entry trsm_strip_f64(
    .param .u64 p_L,
    .param .u32 p_M1,
    .param .u32 p_k0,
    .param .u32 p_kb,
    .param .u64 p_flag
)
{
    .shared .align 8 .f64 shL[1024];
    .shared .align 4 .u32 shFail[1];
    .reg .u64 %rd<14>;
    .reg .u32 %r<16>;
    .reg .f64 %fd<8>;
    .reg .pred %p<6>;

    ld.param.u64 %rd0, [p_L];
    ld.param.u32 %r0, [p_M1];
    ld.param.u32 %r1, [p_k0];
    ld.param.u32 %r2, [p_kb];
    ld.param.u64 %rd1, [p_flag];

    mov.u32 %r3, %tid.x;
    mov.u64 %rd2, shL;
    mov.u64 %rd3, shFail;
    setp.eq.u32 %p0, %r3, 0;
    @%p0 ld.global.u32 %r4, [%rd1];
    @%p0 st.shared.u32 [%rd3], %r4;
    bar.sync 0;
    ld.shared.u32 %r4, [%rd3];
    setp.ne.u32 %p1, %r4, 0;
    @%p1 bra EXIT;

    // Cooperative load of kb x kb lower triangle of L_{kk} into shL
    mov.u32 %r5, %r3;
LOAD_KK:
    setp.ge.u32 %p2, %r5, 1024;
    @%p2 bra LOAD_DONE;
    shr.u32 %r6, %r5, 5;       // row i = idx / 32
    and.b32 %r7, %r5, 31;      // col j = idx % 32
    setp.lt.u32 %p3, %r6, %r2;
    setp.le.u32 %p4, %r7, %r6;
    and.pred %p3, %p3, %p4;
    @!%p3 bra NEXT_KK;
    add.u32 %r8, %r1, %r6;
    add.u32 %r9, %r1, %r7;
    mul.wide.u32 %rd4, %r8, %r0;
    cvt.u64.u32 %rd5, %r9;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 3;
    add.u64 %rd4, %rd0, %rd4;
    ld.global.f64 %fd0, [%rd4];
    mul.wide.u32 %rd6, %r5, 8;
    add.u64 %rd6, %rd2, %rd6;
    st.shared.f64 [%rd6], %fd0;
NEXT_KK:
    add.u32 %r5, %r5, 128;
    bra LOAD_KK;
LOAD_DONE:
    bar.sync 0;

    // Row assigned to this thread: r = k0 + kb + blockIdx.x * 128 + tid.x
    mov.u32 %r10, %ctaid.x;
    shl.b32 %r10, %r10, 7;
    add.u32 %r10, %r10, %r3;
    add.u32 %r10, %r10, %r1;
    add.u32 %r10, %r10, %r2;
    setp.ge.u32 %p2, %r10, %r0;
    @%p2 bra EXIT;

    // Base address &L[r, k0]
    mul.wide.u32 %rd7, %r10, %r0;
    cvt.u64.u32 %rd8, %r1;
    add.u64 %rd7, %rd7, %rd8;
    shl.b64 %rd7, %rd7, 3;
    add.u64 %rd7, %rd0, %rd7;

    mov.u32 %r11, 0; // c = 0 .. kb - 1
LOOP_C:
    setp.ge.u32 %p3, %r11, %r2;
    @%p3 bra EXIT;
    mul.wide.u32 %rd9, %r11, 8;
    add.u64 %rd10, %rd7, %rd9;
    ld.global.f64 %fd1, [%rd10]; // acc = L[r, k0 + c]

    shl.b32 %r12, %r11, 5;       // c * 32
    mov.u32 %r13, 0;             // t = 0 .. c - 1
LOOP_T:
    setp.ge.u32 %p4, %r13, %r11;
    @%p4 bra END_T;
    mul.wide.u32 %rd11, %r13, 8;
    add.u64 %rd12, %rd7, %rd11;
    ld.global.f64 %fd2, [%rd12]; // L[r, k0 + t]
    add.u32 %r14, %r12, %r13;
    mul.wide.u32 %rd13, %r14, 8;
    add.u64 %rd13, %rd2, %rd13;
    ld.shared.f64 %fd3, [%rd13]; // shL[c, t]
    neg.f64 %fd2, %fd2;
    fma.rn.f64 %fd1, %fd2, %fd3, %fd1;
    add.u32 %r13, %r13, 1;
    bra LOOP_T;
END_T:
    add.u32 %r14, %r12, %r11;
    mul.wide.u32 %rd13, %r14, 8;
    add.u64 %rd13, %rd2, %rd13;
    ld.shared.f64 %fd4, [%rd13]; // shL[c, c]
    div.rn.f64 %fd1, %fd1, %fd4;
    st.global.f64 [%rd10], %fd1;
    add.u32 %r11, %r11, 1;
    bra LOOP_C;
EXIT:
    ret;
}

// 5. Tiled 32x32 lower-triangular SYRK update in strict .f64:
//    L[r, c] -= sum_{t=0..kb-1} L[r, k0+t] * L[c, k0+t] for r >= c >= off.
.visible .entry syrk_lower_f64(
    .param .u64 p_S,
    .param .u32 p_M,
    .param .u32 p_off,
    .param .u32 p_k0,
    .param .u32 p_kb,
    .param .u64 p_flag
)
{
    .shared .align 8 .f64 shA[1024];
    .shared .align 8 .f64 shB[1024];
    .shared .align 4 .u32 shFail[1];
    .reg .u64 %rd<22>;
    .reg .u32 %r<24>;
    .reg .f64 %fd<16>;
    .reg .pred %p<10>;

    ld.param.u64 %rd0, [p_S];
    ld.param.u32 %r0, [p_M];
    ld.param.u32 %r1, [p_off];
    ld.param.u32 %r2, [p_k0];
    ld.param.u32 %r3, [p_kb];
    ld.param.u64 %rd20, [p_flag];

    mov.u32 %r4, %ctaid.y;
    mov.u32 %r5, %ctaid.x;
    setp.lt.u32 %p0, %r4, %r5;
    @%p0 bra EXIT;

    mov.u32 %r6, %tid.y;
    mov.u32 %r7, %tid.x;
    mov.u64 %rd21, shFail;
    or.b32 %r22, %r6, %r7;
    setp.eq.u32 %p5, %r22, 0;
    @%p5 ld.global.u32 %r23, [%rd20];
    @%p5 st.shared.u32 [%rd21], %r23;
    bar.sync 0;
    ld.shared.u32 %r23, [%rd21];
    setp.ne.u32 %p6, %r23, 0;
    @%p6 bra EXIT;

    mov.u64 %rd10, shA;
    mov.u64 %rd11, shB;

    shl.b32 %r8, %r4, 5;
    add.u32 %r8, %r8, %r1;
    shl.b32 %r9, %r5, 5;
    add.u32 %r9, %r9, %r1;

    shl.b32 %r11, %r6, 5;
    add.u32 %r11, %r11, %r7;
    add.u32 %r12, %r6, 16;
    add.u32 %r13, %r7, 16;

    mul.wide.u32 %rd3, %r11, 8;
    add.u64 %rd12, %rd10, %rd3;
    add.u64 %rd13, %rd12, 128;
    add.u64 %rd14, %rd12, 4096;
    add.u64 %rd15, %rd14, 128;

    // shA
    add.u32 %r14, %r8, %r6;
    setp.lt.u32 %p1, %r14, %r0;
    setp.lt.u32 %p2, %r7, %r3;
    and.pred %p3, %p1, %p2;
    mov.f64 %fd0, 0d0000000000000000;
    @%p3 mul.wide.u32 %rd1, %r14, %r0; @%p3 add.u32 %r15, %r2, %r7; @%p3 cvt.u64.u32 %rd2, %r15;
    @%p3 add.u64 %rd1, %rd1, %rd2; @%p3 shl.b64 %rd1, %rd1, 3; @%p3 add.u64 %rd1, %rd0, %rd1;
    @%p3 ld.global.f64 %fd0, [%rd1];
    st.shared.f64 [%rd12], %fd0;

    setp.lt.u32 %p2, %r13, %r3;
    and.pred %p3, %p1, %p2;
    mov.f64 %fd0, 0d0000000000000000;
    @%p3 mul.wide.u32 %rd1, %r14, %r0; @%p3 add.u32 %r15, %r2, %r13; @%p3 cvt.u64.u32 %rd2, %r15;
    @%p3 add.u64 %rd1, %rd1, %rd2; @%p3 shl.b64 %rd1, %rd1, 3; @%p3 add.u64 %rd1, %rd0, %rd1;
    @%p3 ld.global.f64 %fd0, [%rd1];
    st.shared.f64 [%rd13], %fd0;

    add.u32 %r14, %r8, %r12;
    setp.lt.u32 %p1, %r14, %r0;
    setp.lt.u32 %p2, %r7, %r3;
    and.pred %p3, %p1, %p2;
    mov.f64 %fd0, 0d0000000000000000;
    @%p3 mul.wide.u32 %rd1, %r14, %r0; @%p3 add.u32 %r15, %r2, %r7; @%p3 cvt.u64.u32 %rd2, %r15;
    @%p3 add.u64 %rd1, %rd1, %rd2; @%p3 shl.b64 %rd1, %rd1, 3; @%p3 add.u64 %rd1, %rd0, %rd1;
    @%p3 ld.global.f64 %fd0, [%rd1];
    st.shared.f64 [%rd14], %fd0;

    setp.lt.u32 %p2, %r13, %r3;
    and.pred %p3, %p1, %p2;
    mov.f64 %fd0, 0d0000000000000000;
    @%p3 mul.wide.u32 %rd1, %r14, %r0; @%p3 add.u32 %r15, %r2, %r13; @%p3 cvt.u64.u32 %rd2, %r15;
    @%p3 add.u64 %rd1, %rd1, %rd2; @%p3 shl.b64 %rd1, %rd1, 3; @%p3 add.u64 %rd1, %rd0, %rd1;
    @%p3 ld.global.f64 %fd0, [%rd1];
    st.shared.f64 [%rd15], %fd0;

    add.u64 %rd12, %rd11, %rd3;
    add.u64 %rd13, %rd12, 128;
    add.u64 %rd14, %rd12, 4096;
    add.u64 %rd15, %rd14, 128;

    // shB
    add.u32 %r14, %r9, %r6;
    setp.lt.u32 %p1, %r14, %r0;
    setp.lt.u32 %p2, %r7, %r3;
    and.pred %p3, %p1, %p2;
    mov.f64 %fd0, 0d0000000000000000;
    @%p3 mul.wide.u32 %rd1, %r14, %r0; @%p3 add.u32 %r15, %r2, %r7; @%p3 cvt.u64.u32 %rd2, %r15;
    @%p3 add.u64 %rd1, %rd1, %rd2; @%p3 shl.b64 %rd1, %rd1, 3; @%p3 add.u64 %rd1, %rd0, %rd1;
    @%p3 ld.global.f64 %fd0, [%rd1];
    st.shared.f64 [%rd12], %fd0;

    setp.lt.u32 %p2, %r13, %r3;
    and.pred %p3, %p1, %p2;
    mov.f64 %fd0, 0d0000000000000000;
    @%p3 mul.wide.u32 %rd1, %r14, %r0; @%p3 add.u32 %r15, %r2, %r13; @%p3 cvt.u64.u32 %rd2, %r15;
    @%p3 add.u64 %rd1, %rd1, %rd2; @%p3 shl.b64 %rd1, %rd1, 3; @%p3 add.u64 %rd1, %rd0, %rd1;
    @%p3 ld.global.f64 %fd0, [%rd1];
    st.shared.f64 [%rd13], %fd0;

    add.u32 %r14, %r9, %r12;
    setp.lt.u32 %p1, %r14, %r0;
    setp.lt.u32 %p2, %r7, %r3;
    and.pred %p3, %p1, %p2;
    mov.f64 %fd0, 0d0000000000000000;
    @%p3 mul.wide.u32 %rd1, %r14, %r0; @%p3 add.u32 %r15, %r2, %r7; @%p3 cvt.u64.u32 %rd2, %r15;
    @%p3 add.u64 %rd1, %rd1, %rd2; @%p3 shl.b64 %rd1, %rd1, 3; @%p3 add.u64 %rd1, %rd0, %rd1;
    @%p3 ld.global.f64 %fd0, [%rd1];
    st.shared.f64 [%rd14], %fd0;

    setp.lt.u32 %p2, %r13, %r3;
    and.pred %p3, %p1, %p2;
    mov.f64 %fd0, 0d0000000000000000;
    @%p3 mul.wide.u32 %rd1, %r14, %r0; @%p3 add.u32 %r15, %r2, %r13; @%p3 cvt.u64.u32 %rd2, %r15;
    @%p3 add.u64 %rd1, %rd1, %rd2; @%p3 shl.b64 %rd1, %rd1, 3; @%p3 add.u64 %rd1, %rd0, %rd1;
    @%p3 ld.global.f64 %fd0, [%rd1];
    st.shared.f64 [%rd15], %fd0;

    bar.sync 0;

    mov.f64 %fd1, 0d0000000000000000;
    mov.f64 %fd2, 0d0000000000000000;
    mov.f64 %fd3, 0d0000000000000000;
    mov.f64 %fd4, 0d0000000000000000;

    shl.b32 %r16, %r6, 5; mul.wide.u32 %rd16, %r16, 8; add.u64 %rd16, %rd10, %rd16;
    shl.b32 %r17, %r12, 5; mul.wide.u32 %rd17, %r17, 8; add.u64 %rd17, %rd10, %rd17;
    shl.b32 %r18, %r7, 5; mul.wide.u32 %rd18, %r18, 8; add.u64 %rd18, %rd11, %rd18;
    shl.b32 %r19, %r13, 5; mul.wide.u32 %rd19, %r19, 8; add.u64 %rd19, %rd11, %rd19;

    mov.u32 %r20, 0;
LOOP_K:
    setp.ge.u32 %p4, %r20, %r3;
    @%p4 bra END_K;
    ld.shared.f64 %fd5, [%rd16];
    ld.shared.f64 %fd6, [%rd17];
    ld.shared.f64 %fd7, [%rd18];
    ld.shared.f64 %fd8, [%rd19];
    fma.rn.f64 %fd1, %fd5, %fd7, %fd1;
    fma.rn.f64 %fd2, %fd5, %fd8, %fd2;
    fma.rn.f64 %fd3, %fd6, %fd7, %fd3;
    fma.rn.f64 %fd4, %fd6, %fd8, %fd4;
    add.u64 %rd16, %rd16, 8;
    add.u64 %rd17, %rd17, 8;
    add.u64 %rd18, %rd18, 8;
    add.u64 %rd19, %rd19, 8;
    add.u32 %r20, %r20, 1;
    bra LOOP_K;
END_K:
    add.u32 %r14, %r8, %r6; add.u32 %r15, %r9, %r7;
    setp.lt.u32 %p1, %r14, %r0; setp.ge.u32 %p2, %r14, %r15; and.pred %p3, %p1, %p2;
    @%p3 mul.wide.u32 %rd1, %r14, %r0; @%p3 cvt.u64.u32 %rd2, %r15; @%p3 add.u64 %rd1, %rd1, %rd2;
    @%p3 shl.b64 %rd1, %rd1, 3; @%p3 add.u64 %rd1, %rd0, %rd1;
    @%p3 ld.global.f64 %fd9, [%rd1]; @%p3 sub.rn.f64 %fd9, %fd9, %fd1; @%p3 st.global.f64 [%rd1], %fd9;

    add.u32 %r15, %r9, %r13;
    setp.ge.u32 %p2, %r14, %r15; and.pred %p3, %p1, %p2;
    @%p3 mul.wide.u32 %rd1, %r14, %r0; @%p3 cvt.u64.u32 %rd2, %r15; @%p3 add.u64 %rd1, %rd1, %rd2;
    @%p3 shl.b64 %rd1, %rd1, 3; @%p3 add.u64 %rd1, %rd0, %rd1;
    @%p3 ld.global.f64 %fd9, [%rd1]; @%p3 sub.rn.f64 %fd9, %fd9, %fd2; @%p3 st.global.f64 [%rd1], %fd9;

    add.u32 %r14, %r8, %r12; add.u32 %r15, %r9, %r7;
    setp.lt.u32 %p1, %r14, %r0; setp.ge.u32 %p2, %r14, %r15; and.pred %p3, %p1, %p2;
    @%p3 mul.wide.u32 %rd1, %r14, %r0; @%p3 cvt.u64.u32 %rd2, %r15; @%p3 add.u64 %rd1, %rd1, %rd2;
    @%p3 shl.b64 %rd1, %rd1, 3; @%p3 add.u64 %rd1, %rd0, %rd1;
    @%p3 ld.global.f64 %fd9, [%rd1]; @%p3 sub.rn.f64 %fd9, %fd9, %fd3; @%p3 st.global.f64 [%rd1], %fd9;

    add.u32 %r15, %r9, %r13;
    setp.ge.u32 %p2, %r14, %r15; and.pred %p3, %p1, %p2;
    @%p3 mul.wide.u32 %rd1, %r14, %r0; @%p3 cvt.u64.u32 %rd2, %r15; @%p3 add.u64 %rd1, %rd1, %rd2;
    @%p3 shl.b64 %rd1, %rd1, 3; @%p3 add.u64 %rd1, %rd0, %rd1;
    @%p3 ld.global.f64 %fd9, [%rd1]; @%p3 sub.rn.f64 %fd9, %fd9, %fd4; @%p3 st.global.f64 [%rd1], %fd9;

EXIT:
    ret;
}

// 6. Forward & backward triangular Cholesky solve (L L^T x = rhs) in-place in strict .f64.
//    Single CTA of 256 threads.
.visible .entry chol_solve_inplace_f64(
    .param .u64 p_L,
    .param .u64 p_y,
    .param .u32 p_M1
)
{
    .shared .align 8 .f64 shRed[256];
    .shared .align 8 .f64 shPiv[1];
    .reg .u64 %rd<12>;
    .reg .u32 %r<10>;
    .reg .f64 %fd<8>;
    .reg .pred %p<6>;

    ld.param.u64 %rd0, [p_L];
    ld.param.u64 %rd1, [p_y];
    ld.param.u32 %r0, [p_M1];

    mov.u32 %r1, %tid.x; // 0..255
    mov.u64 %rd2, shRed;
    mov.u64 %rd3, shPiv;

    // Forward solve: L y = rhs
    mov.u32 %r2, 0; // j
FWD_J:
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra BWD_INIT;

    setp.eq.u32 %p1, %r1, 0;
    @!%p1 bra FWD_SYNC1;
    mul.wide.u32 %rd4, %r2, %r0;
    cvt.u64.u32 %rd5, %r2;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 3;
    add.u64 %rd4, %rd0, %rd4;
    ld.global.f64 %fd0, [%rd4]; // L[j, j]
    shl.b64 %rd6, %rd5, 3;
    add.u64 %rd6, %rd1, %rd6;
    ld.global.f64 %fd1, [%rd6]; // y[j]
    div.rn.f64 %fd1, %fd1, %fd0;
    st.global.f64 [%rd6], %fd1;
    st.shared.f64 [%rd3], %fd1;
FWD_SYNC1:
    bar.sync 0;
    ld.shared.f64 %fd2, [%rd3];
    neg.f64 %fd2, %fd2;
    add.u32 %r3, %r2, 1;
    add.u32 %r3, %r3, %r1; // r = j + 1 + tid
FWD_R:
    setp.ge.u32 %p2, %r3, %r0;
    @%p2 bra FWD_SYNC2;
    mul.wide.u32 %rd4, %r3, %r0;
    cvt.u64.u32 %rd5, %r2;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 3;
    add.u64 %rd4, %rd0, %rd4;
    ld.global.f64 %fd3, [%rd4]; // L[r, j]
    mul.wide.u32 %rd6, %r3, 8;
    add.u64 %rd6, %rd1, %rd6;
    ld.global.f64 %fd4, [%rd6]; // y[r]
    fma.rn.f64 %fd4, %fd3, %fd2, %fd4;
    st.global.f64 [%rd6], %fd4;
    add.u32 %r3, %r3, 256;
    bra FWD_R;
FWD_SYNC2:
    bar.sync 0;
    add.u32 %r2, %r2, 1;
    bra FWD_J;

    // Backward solve: L^T x = y
BWD_INIT:
    setp.eq.u32 %p0, %r0, 0;
    @%p0 bra EXIT;
    sub.u32 %r2, %r0, 1; // j = M1 - 1
BWD_J:
    mov.f64 %fd5, 0d0000000000000000;
    add.u32 %r3, %r2, 1;
    add.u32 %r3, %r3, %r1; // r = j + 1 + tid
BWD_R:
    setp.ge.u32 %p2, %r3, %r0;
    @%p2 bra BWD_RED;
    mul.wide.u32 %rd4, %r3, %r0;
    cvt.u64.u32 %rd5, %r2;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 3;
    add.u64 %rd4, %rd0, %rd4;
    ld.global.f64 %fd3, [%rd4]; // L[r, j]
    mul.wide.u32 %rd6, %r3, 8;
    add.u64 %rd6, %rd1, %rd6;
    ld.global.f64 %fd4, [%rd6]; // x[r]
    fma.rn.f64 %fd5, %fd3, %fd4, %fd5;
    add.u32 %r3, %r3, 256;
    bra BWD_R;
BWD_RED:
    mul.wide.u32 %rd7, %r1, 8;
    add.u64 %rd8, %rd2, %rd7;
    st.shared.f64 [%rd8], %fd5;
    bar.sync 0;

    mov.u32 %r4, 128;
RED_LOOP:
    setp.eq.u32 %p3, %r4, 0;
    @%p3 bra RED_DONE;
    setp.lt.u32 %p4, %r1, %r4;
    @!%p4 bra RED_SYNC;
    add.u32 %r5, %r1, %r4;
    mul.wide.u32 %rd9, %r5, 8;
    add.u64 %rd10, %rd2, %rd9;
    ld.shared.f64 %fd6, [%rd8];
    ld.shared.f64 %fd7, [%rd10];
    add.rn.f64 %fd6, %fd6, %fd7;
    st.shared.f64 [%rd8], %fd6;
RED_SYNC:
    bar.sync 0;
    shr.u32 %r4, %r4, 1;
    bra RED_LOOP;
RED_DONE:
    setp.eq.u32 %p1, %r1, 0;
    @!%p1 bra BWD_NEXT;
    ld.shared.f64 %fd6, [%rd2]; // dot = sum_{r>j} L[r,j]*x[r]
    mul.wide.u32 %rd4, %r2, %r0;
    cvt.u64.u32 %rd5, %r2;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 3;
    add.u64 %rd4, %rd0, %rd4;
    ld.global.f64 %fd0, [%rd4]; // L[j, j]
    shl.b64 %rd6, %rd5, 3;
    add.u64 %rd6, %rd1, %rd6;
    ld.global.f64 %fd1, [%rd6]; // y[j]
    sub.rn.f64 %fd1, %fd1, %fd6;
    div.rn.f64 %fd1, %fd1, %fd0;
    st.global.f64 [%rd6], %fd1;
BWD_NEXT:
    bar.sync 0;
    setp.eq.u32 %p5, %r2, 0;
    @%p5 bra EXIT;
    sub.u32 %r2, %r2, 1;
    bra BWD_J;

EXIT:
    ret;
}
"""


# ---------------------------------------------------------------------------
# Fail-Closed Guards (each backed by positive/negative tests + guard_mutation)
# ---------------------------------------------------------------------------
def assert_strict_fp64_ptx_source(ptx_source: str) -> None:
    """Fail closed unless PTX source uses strict IEEE-754 f64 and zero lower-precision ops."""
    src = str(ptx_source or "")
    if not src.strip():
        raise CudaFp64GuardError("Empty PTX source; strict IEEE-754 f64 kernels required.")
    bad = _FORBIDDEN_PTX_RE.search(src)
    if bad is not None:
        raise CudaFp64GuardError(
            f"Forbidden lower-precision PTX instruction {bad.group(0)!r} found; "
            "strict IEEE-754 f64 only."
        )
    if _REQUIRED_FP64_PTX_RE.search(src) is None:
        raise CudaFp64GuardError("PTX source lacks strict `fma.rn.f64` IEEE-754 FP64 operations.")


def assert_cuda_parity_within_tol(
    t_gpu: float,
    t_ref: float,
    *,
    max_rel_err: float = DEFAULT_PARITY_MAX_REL_ERR,
) -> float:
    """Fail closed unless GPU and CPU SDP margins are finite and agree within `max_rel_err`."""
    if not (math.isfinite(t_gpu) and math.isfinite(t_ref)):
        raise CudaFp64GuardError(f"Non-finite SDP margin(s): t_gpu={t_gpu!r}, t_ref={t_ref!r}.")
    if not (math.isfinite(max_rel_err) and max_rel_err > 0.0):
        raise CudaFp64GuardError(f"Invalid parity tolerance max_rel_err={max_rel_err!r}.")
    rel = abs(t_gpu - t_ref) / max(1.0, abs(t_ref))
    if rel > max_rel_err:
        raise CudaFp64GuardError(
            f"CUDA FP64 / CPU SDP margin parity breach: t_gpu={t_gpu:.8e}, t_ref={t_ref:.8e}, "
            f"rel_err={rel:.3e} > {max_rel_err:.3e}."
        )
    return rel


def assert_local_gpu_receipt_valid(receipt: Dict[str, Any]) -> None:
    """Fail-closed validation of local RTX 5090 GPU-2 receipts (zero CU, zero PII, distinct counts)."""
    if not isinstance(receipt, dict):
        raise CudaFp64GuardError("Local GPU receipt must be a JSON object.")
    if receipt.get("kernel_authority") != 0:
        raise CudaFp64GuardError(
            f"kernel_authority must be 0, got {receipt.get('kernel_authority')!r}."
        )
    cu_val = receipt.get("compute_units")
    if not isinstance(cu_val, (int, float)) or float(cu_val) != 0.0:
        raise CudaFp64GuardError(
            f"Local workstation GPU receipt must record compute_units == 0.0, got {cu_val!r}."
        )
    if receipt.get("epistemic_label") != "computed_not_proved":
        raise CudaFp64GuardError(
            "Local GPU receipt must label floating-point diagnostics as 'computed_not_proved'."
        )
    cert_cnt = receipt.get("verified_certificate_count")
    comp_cnt = receipt.get("pairwise_comparison_count")
    if not isinstance(cert_cnt, int) or cert_cnt < 0:
        raise CudaFp64GuardError(f"Invalid verified_certificate_count: {cert_cnt!r}.")
    if not isinstance(comp_cnt, int) or comp_cnt < 0:
        raise CudaFp64GuardError(f"Invalid pairwise_comparison_count: {comp_cnt!r}.")
    import json

    assert_zero_pii(json.dumps(receipt, sort_keys=True), "gpu2_local_rtx5090_receipt")


# ---------------------------------------------------------------------------
# Pure-Stdlib CUDA Driver API Engine (`libcuda.so.1`, zero external deps)
# ---------------------------------------------------------------------------
def is_local_cuda_available() -> bool:
    """Return True iff `libcuda.so.1` loads and at least one CUDA device is visible."""
    try:
        cu = ctypes.CDLL("libcuda.so.1")
        if cu.cuInit(0) != 0:
            return False
        cnt = ctypes.c_int(0)
        if cu.cuDeviceGetCount(ctypes.byref(cnt)) != 0:
            return False
        return cnt.value > 0
    except Exception:
        return False


class LocalCudaPtxSdpEngine:
    """Zero-dependency CUDA Driver API (`libcuda.so.1`) PTX 8.0 strict-FP64 SDP engine."""

    def __init__(self, device_index: int = 0) -> None:
        assert_strict_fp64_ptx_source(PTX_LIFTED_SDP_F64_SOURCE)
        self._cu = ctypes.CDLL("libcuda.so.1")
        cu = self._cu
        cu.cuInit.argtypes = [ctypes.c_uint]
        cu.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        cu.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        cu.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        cu.cuDeviceTotalMem_v2.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int]
        cu.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
        cu.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        cu.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
        cu.cuModuleLoadDataEx.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        cu.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        cu.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        cu.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t]
        cu.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        cu.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        cu.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        cu.cuCtxSynchronize.argtypes = []

        self._chk(cu.cuInit(0), "cuInit")
        dev = ctypes.c_int(0)
        self._chk(cu.cuDeviceGet(ctypes.byref(dev), int(device_index)), "cuDeviceGet")
        self._dev = dev
        name_buf = ctypes.create_string_buffer(256)
        self._chk(cu.cuDeviceGetName(name_buf, 256, dev), "cuDeviceGetName")
        maj = ctypes.c_int(0)
        minr = ctypes.c_int(0)
        cu.cuDeviceGetAttribute(ctypes.byref(maj), 75, dev)
        cu.cuDeviceGetAttribute(ctypes.byref(minr), 76, dev)
        tot = ctypes.c_size_t(0)
        cu.cuDeviceTotalMem_v2(ctypes.byref(tot), dev)
        self.device_info: Dict[str, Any] = {
            "gpu_name": name_buf.value.decode("utf-8", errors="replace"),
            "compute_cap": f"{maj.value}.{minr.value}",
            "vram_gib": round(tot.value / (1024.0 ** 3), 2),
            "fp64_ptx_strict": True,
        }

        self._ctx = ctypes.c_void_p()
        self._chk(cu.cuCtxCreate_v2(ctypes.byref(self._ctx), 0, dev), "cuCtxCreate_v2")

        err_buf = ctypes.create_string_buffer(16384)
        opts = (ctypes.c_int * 2)(5, 6)
        opt_vals = (ctypes.c_void_p * 2)(
            ctypes.cast(err_buf, ctypes.c_void_p),
            ctypes.c_void_p(16384),
        )
        self._mod = ctypes.c_void_p()
        rc = cu.cuModuleLoadDataEx(
            ctypes.byref(self._mod),
            ctypes.c_char_p(PTX_LIFTED_SDP_F64_SOURCE.encode("ascii")),
            2,
            opts,
            opt_vals,
        )
        if rc != 0:
            log = err_buf.value.decode("utf-8", errors="replace")
            self.close()
            raise RuntimeError(f"PTX 8.0 FP64 JIT compile failed (rc={rc}): {log}")

        self._fn_schur = self._get_fn(b"schur_gram_csr_f64")
        self._fn_copy_reg = self._get_fn(b"copy_add_reg_lower_f64")
        self._fn_potrf = self._get_fn(b"potrf_panel_f64")
        self._fn_trsm = self._get_fn(b"trsm_strip_f64")
        self._fn_syrk = self._get_fn(b"syrk_lower_f64")
        self._fn_solve = self._get_fn(b"chol_solve_inplace_f64")

        # Reusable device workspace buffers to eliminate per-SDP cuMemAlloc churn.
        self._bufs: Dict[str, Tuple[int, int]] = {}  # name -> (ptr, cap_bytes)
        self._d_flag = self._ensure_buf("flag", 16)
        self.stats: Dict[str, float] = {
            "sdps_solved": 0.0,
            "gpu_schur_s": 0.0,
            "gpu_chol_s": 0.0,
            "gpu_solve_s": 0.0,
        }

    @staticmethod
    def _chk(rc: int, label: str) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA Driver API error {rc} at {label}")

    def _get_fn(self, name: bytes) -> ctypes.c_void_p:
        fn = ctypes.c_void_p()
        self._chk(self._cu.cuModuleGetFunction(ctypes.byref(fn), self._mod, name), name.decode())
        return fn

    def _ensure_buf(self, name: str, nbytes: int) -> int:
        want = max(16, int(nbytes))
        cur = self._bufs.get(name)
        if cur is not None and cur[1] >= want:
            return cur[0]
        if cur is not None:
            self._cu.cuMemFree_v2(ctypes.c_uint64(cur[0]))
        d = ctypes.c_uint64(0)
        cap = max(want, int(want * 1.25))
        self._chk(self._cu.cuMemAlloc_v2(ctypes.byref(d), ctypes.c_size_t(cap)), f"cuMemAlloc:{name}")
        self._bufs[name] = (d.value, cap)
        return d.value

    def close(self) -> None:
        if getattr(self, "_ctx", None):
            for ptr, _ in self._bufs.values():
                self._cu.cuMemFree_v2(ctypes.c_uint64(ptr))
            self._bufs.clear()
            self._cu.cuCtxDestroy_v2(self._ctx)
            self._ctx = ctypes.c_void_p()

    def __enter__(self) -> LocalCudaPtxSdpEngine:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _htod_bytes(self, dptr: int, buf: Any, nbytes: int) -> None:
        if nbytes <= 0:
            return
        if hasattr(buf, "ctypes"):
            src = ctypes.c_void_p(buf.ctypes.data)
        elif isinstance(buf, array.array):
            src = ctypes.c_void_p(buf.buffer_info()[0])
        else:
            src = ctypes.cast(buf, ctypes.c_void_p)
        self._chk(
            self._cu.cuMemcpyHtoD_v2(ctypes.c_uint64(dptr), src, ctypes.c_size_t(nbytes)),
            "cuMemcpyHtoD",
        )

    def _dtoh_bytes(self, dst_buf: Any, dptr: int, nbytes: int) -> None:
        if nbytes <= 0:
            return
        if hasattr(dst_buf, "ctypes"):
            dst = ctypes.c_void_p(dst_buf.ctypes.data)
        elif isinstance(dst_buf, array.array):
            dst = ctypes.c_void_p(dst_buf.buffer_info()[0])
        else:
            dst = ctypes.cast(dst_buf, ctypes.c_void_p)
        self._chk(
            self._cu.cuMemcpyDtoH_v2(dst, ctypes.c_uint64(dptr), ctypes.c_size_t(nbytes)),
            "cuMemcpyDtoH",
        )

    def _launch(
        self,
        fn: ctypes.c_void_p,
        grid: Tuple[int, int, int],
        block: Tuple[int, int, int],
        c_args: Sequence[Any],
    ) -> None:
        arr = (ctypes.c_void_p * len(c_args))(
            *(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in c_args)
        )
        self._chk(
            self._cu.cuLaunchKernel(
                fn,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                0,
                None,
                arr,
                None,
            ),
            "cuLaunchKernel",
        )

    def _factor_schur_gpu(self, d_S: int, d_L: int, m1: int, reg: float) -> bool:
        """Copy S -> L with +reg on diagonal and run blocked FP64 Cholesky on GPU."""
        g16 = (m1 + 15) // 16
        self._launch(
            self._fn_copy_reg,
            (g16, g16, 1),
            (16, 16, 1),
            (ctypes.c_uint64(d_L), ctypes.c_uint64(d_S), ctypes.c_double(reg), ctypes.c_uint32(m1)),
        )
        zero = ctypes.c_uint32(0)
        self._htod_bytes(self._d_flag, ctypes.byref(zero), 4)

        blk = 32
        for k0 in range(0, m1, blk):
            kb = min(blk, m1 - k0)
            self._launch(
                self._fn_potrf,
                (1, 1, 1),
                (32, 1, 1),
                (
                    ctypes.c_uint64(d_L),
                    ctypes.c_uint32(m1),
                    ctypes.c_uint32(k0),
                    ctypes.c_uint32(kb),
                    ctypes.c_uint64(self._d_flag),
                ),
            )
            off = k0 + kb
            rem = m1 - off
            if rem > 0:
                self._launch(
                    self._fn_trsm,
                    ((rem + 127) // 128, 1, 1),
                    (128, 1, 1),
                    (
                        ctypes.c_uint64(d_L),
                        ctypes.c_uint32(m1),
                        ctypes.c_uint32(k0),
                        ctypes.c_uint32(kb),
                        ctypes.c_uint64(self._d_flag),
                    ),
                )
                nt = (rem + 31) // 32
                self._launch(
                    self._fn_syrk,
                    (nt, nt, 1),
                    (16, 16, 1),
                    (
                        ctypes.c_uint64(d_L),
                        ctypes.c_uint32(m1),
                        ctypes.c_uint32(off),
                        ctypes.c_uint32(k0),
                        ctypes.c_uint32(kb),
                        ctypes.c_uint64(self._d_flag),
                    ),
                )
        flag_out = ctypes.c_uint32(0)
        self._dtoh_bytes(ctypes.byref(flag_out), self._d_flag, 4)
        return flag_out.value == 0

    def _solve_with_factor_gpu(self, d_L: int, d_y: int, rhs: Any, m1: int, out_buf: Any) -> None:
        self._htod_bytes(d_y, rhs, m1 * 8)
        self._launch(
            self._fn_solve,
            (1, 1, 1),
            (256, 1, 1),
            (ctypes.c_uint64(d_L), ctypes.c_uint64(d_y), ctypes.c_uint32(m1)),
        )
        self._dtoh_bytes(out_buf, d_y, m1 * 8)

    def solve(
        self,
        program: MatrixProgram,
        *,
        iterations: int = 60,
        tolerance: float = 1e-7,
    ) -> Solution:
        """Solve one `MatrixProgram` using strict IEEE-754 FP64 PTX kernels on GPU.

        Matches `control/lifted_sdp.py::solve` mathematically (HKM predictor-corrector).
        """
        self._chk(self._cu.cuCtxSetCurrent(self._ctx), "cuCtxSetCurrent")
        n = program.dim
        facts = program.facts
        ineq = program.inequality
        vecs = program.vectors
        m = len(facts)
        m1 = m + 1
        n_vec = len(vecs)

        # Optional NumPy accelerates tiny N x N host ops; falls back cleanly to pure stdlib.
        try:
            import numpy as np  # type: ignore[import-not-found]
        except ImportError:
            np = None

        # Flatten CSR fact terms once per SDP.
        ptr_list: List[int] = [0]
        tc_list: List[float] = []
        tp_list: List[int] = []
        tq_list: List[int] = []
        for f in facts:
            for c, p, q in f:
                tc_list.append(float(c))
                tp_list.append(int(p))
                tq_list.append(int(q))
            ptr_list.append(len(tc_list))
        nnz = len(tc_list)

        ptr_arr = array.array("I", ptr_list)
        tc_arr = array.array("d", tc_list)
        tp_arr = array.array("I", tp_list)
        tq_arr = array.array("I", tq_list)

        # Upload static CSR fact tables to reusable GPU workspace.
        d_ptr = self._ensure_buf("ptr", (m + 1) * 4)
        d_tc = self._ensure_buf("tc", max(1, nnz) * 8)
        d_tp = self._ensure_buf("tp", max(1, nnz) * 4)
        d_tq = self._ensure_buf("tq", max(1, nnz) * 4)
        self._htod_bytes(d_ptr, ptr_arr, (m + 1) * 4)
        if nnz > 0:
            self._htod_bytes(d_tc, tc_arr, nnz * 8)
            self._htod_bytes(d_tp, tp_arr, nnz * 4)
            self._htod_bytes(d_tq, tq_arr, nnz * 4)

        d_S = self._ensure_buf("S", m1 * m1 * 8)
        d_L = self._ensure_buf("L", m1 * m1 * 8)
        d_diag = self._ensure_buf("diag", m1 * 8)
        d_lp = self._ensure_buf("lp", max(1, m) * 8)
        d_y = self._ensure_buf("y", m1 * 8)
        nv2 = max(1, n_vec * n_vec)
        d_GZ = self._ensure_buf("GZ", nv2 * 8)
        d_GX = self._ensure_buf("GX", nv2 * 8)
        d_GZX = self._ensure_buf("GZX", nv2 * 8)

        if np is not None:
            sol = self._solve_with_numpy_host(
                np,
                program,
                ptr_list,
                tc_list,
                tp_list,
                tq_list,
                d_ptr,
                d_tc,
                d_tp,
                d_tq,
                d_S,
                d_L,
                d_diag,
                d_lp,
                d_y,
                d_GZ,
                d_GX,
                d_GZX,
                iterations=iterations,
                tolerance=tolerance,
            )
        else:
            sol = self._solve_with_stdlib_host(
                program,
                d_ptr,
                d_tc,
                d_tp,
                d_tq,
                d_S,
                d_L,
                d_diag,
                d_lp,
                d_y,
                d_GZ,
                d_GX,
                d_GZX,
                iterations=iterations,
                tolerance=tolerance,
            )
        self.stats["sdps_solved"] += 1.0
        return sol

    def _solve_with_numpy_host(
        self,
        np: Any,
        program: MatrixProgram,
        ptr_list: Sequence[int],
        tc_list: Sequence[float],
        tp_list: Sequence[int],
        tq_list: Sequence[int],
        d_ptr: int,
        d_tc: int,
        d_tp: int,
        d_tq: int,
        d_S: int,
        d_L: int,
        d_diag: int,
        d_lp: int,
        d_y: int,
        d_GZ: int,
        d_GX: int,
        d_GZX: int,
        *,
        iterations: int,
        tolerance: float,
    ) -> Solution:
        n = program.dim
        facts = program.facts
        ineq = program.inequality
        m = len(facts)
        m1 = m + 1
        n_vec = len(program.vectors)

        V = np.asarray(program.vectors, dtype=np.float64) if n_vec > 0 else np.zeros((0, n), dtype=np.float64)
        V = np.ascontiguousarray(V, dtype=np.float64)
        tc_np = np.asarray(tc_list, dtype=np.float64)
        tp_np = np.asarray(tp_list, dtype=np.int64)
        tq_np = np.asarray(tq_list, dtype=np.int64)
        # Map each term index to its owning fact k for vectorized O(nnz) apply_a / linear_comb.
        term_fact = np.empty(len(tc_list), dtype=np.int64)
        for k in range(m):
            term_fact[ptr_list[k] : ptr_list[k + 1]] = k
        all_single = (len(tc_list) == m) and all(ptr_list[k + 1] - ptr_list[k] == 1 for k in range(m))

        target = np.asarray(program.matrix(program.target), dtype=np.float64)
        ineq_mask = np.asarray(ineq, dtype=bool)
        lp_idx = np.nonzero(ineq_mask)[0]

        def apply_a(mat: Any) -> Any:
            out = np.empty(m1, dtype=np.float64)
            if m > 0:
                if n_vec > 0 and len(tc_list) > 0:
                    gm = (V @ mat) @ V.T
                    vals = tc_np * gm[tp_np, tq_np]
                    if all_single:
                        out[:m] = vals
                    else:
                        out[:m] = np.bincount(term_fact, weights=vals, minlength=m)
                else:
                    out[:m] = 0.0
            out[m] = float(np.trace(mat))
            return out

        def linear_comb(y_vec: Any) -> Any:
            if m > 0 and n_vec > 0 and len(tc_list) > 0:
                w_term = 0.5 * tc_np * y_vec[term_fact]
                W = np.zeros((n_vec, n_vec), dtype=np.float64)
                np.add.at(W, (tp_np, tq_np), w_term)
                np.add.at(W, (tq_np, tp_np), w_term)
                res = (V.T @ W) @ V
            else:
                res = np.zeros((n, n), dtype=np.float64)
            if y_vec[m] != 0.0:
                res.flat[:: n + 1] += float(y_vec[m])
            return res

        def slack_matrix(x_vec: Any, t_val: float) -> Any:
            y_full = np.empty(m1, dtype=np.float64)
            if m > 0:
                y_full[:m] = x_vec
            y_full[m] = t_val
            return target - linear_comb(y_full)

        def is_pd(mat: Any) -> bool:
            try:
                np.linalg.cholesky(mat)
                return True
            except np.linalg.LinAlgError:
                return False

        size = max(1.0, float(np.linalg.norm(target, "fro")))
        big = 10.0 * size
        x = np.where(ineq_mask, big, 0.0).astype(np.float64) if m > 0 else np.zeros(0, dtype=np.float64)
        t = 0.0
        z = np.eye(n, dtype=np.float64) * (big * n)
        xm = np.eye(n, dtype=np.float64)
        xi = np.ones(len(lp_idx), dtype=np.float64)
        slack = x[lp_idx].copy() if len(lp_idx) > 0 else np.zeros(0, dtype=np.float64)
        b_rhs = np.zeros(m1, dtype=np.float64)
        b_rhs[m] = 1.0
        nu = float(n + len(lp_idx))

        diag_host = np.empty(m1, dtype=np.float64)
        lp_host = np.zeros(max(1, m), dtype=np.float64)
        dy_host = np.empty(m1, dtype=np.float64)
        g16 = (m1 + 15) // 16
        eye_n = np.eye(n, dtype=np.float64)

        status, gap = "iteration_limit", float("inf")
        best: Optional[Tuple[float, List[float]]] = None
        it = 0

        for it in range(1, iterations + 1):
            try:
                low_z = np.linalg.cholesky(z)
            except np.linalg.LinAlgError:
                status = "lost_definiteness"
                break
            inv_l = np.linalg.solve(low_z, eye_n)
            zi = inv_l.T @ inv_l
            zi = 0.5 * (zi + zi.T)

            exact = slack_matrix(x, t)
            rd = exact - z
            rd_lp = x[lp_idx] - slack if len(lp_idx) > 0 else np.zeros(0, dtype=np.float64)
            rd_norm = math.sqrt(float(np.sum(rd * rd)) + float(np.sum(rd_lp * rd_lp)))

            ax = apply_a(xm)
            if len(lp_idx) > 0:
                ax[lp_idx] -= xi
            rp_norm = float(np.linalg.norm(b_rhs - ax))

            mu = (float(np.sum(xm * z)) + float(np.sum(xi * slack))) / nu
            gap = mu * nu

            if (
                rd_norm < 1e-9 * size
                and is_pd(exact)
                and (len(lp_idx) == 0 or bool(np.all(x[lp_idx] > 0.0)))
            ):
                if best is None or t > best[0]:
                    best = (float(t), x.tolist())

            if gap < tolerance and rp_norm < 1e-6 and rd_norm < 1e-6 * size:
                status = "optimal"
                break

            # Build tiny n_vec x n_vec Gram matrices GZ, GX, GZX on host, upload, run GPU Schur!
            t_s0 = time.perf_counter()
            if n_vec > 0:
                zv = V @ zi
                xv = V @ xm
                GZ = np.ascontiguousarray(zv @ V.T, dtype=np.float64)
                GX = np.ascontiguousarray(xv @ V.T, dtype=np.float64)
                GZX_raw = zv @ xv.T
                GZX = np.ascontiguousarray(0.5 * (GZX_raw + GZX_raw.T), dtype=np.float64)
                self._htod_bytes(d_GZ, GZ, GZ.nbytes)
                self._htod_bytes(d_GX, GX, GX.nbytes)
                self._htod_bytes(d_GZX, GZX, GZX.nbytes)
            if m > 0:
                lp_host[:m] = 0.0
                if len(lp_idx) > 0:
                    lp_host[lp_idx] = xi / slack
                self._htod_bytes(d_lp, lp_host, m * 8)
            tr_zx = float(np.sum(zi * xm))

            self._launch(
                self._fn_schur,
                (g16, g16, 1),
                (16, 16, 1),
                (
                    ctypes.c_uint64(d_S),
                    ctypes.c_uint64(d_diag),
                    ctypes.c_uint64(d_GZ),
                    ctypes.c_uint64(d_GX),
                    ctypes.c_uint64(d_GZX),
                    ctypes.c_uint64(d_ptr),
                    ctypes.c_uint64(d_tc),
                    ctypes.c_uint64(d_tp),
                    ctypes.c_uint64(d_tq),
                    ctypes.c_uint64(d_lp),
                    ctypes.c_uint32(m),
                    ctypes.c_uint32(n_vec),
                    ctypes.c_double(tr_zx),
                ),
            )
            self._dtoh_bytes(diag_host, d_diag, m1 * 8)
            self.stats["gpu_schur_s"] += time.perf_counter() - t_s0

            t_c0 = time.perf_counter()
            reg = 1e-13 * max(float(np.max(diag_host)), 1e-30)
            fac_ok = False
            while not fac_ok and reg < 1e6:
                fac_ok = self._factor_schur_gpu(d_S, d_L, m1, reg)
                reg = reg * 100.0 + 1e-300
            self.stats["gpu_chol_s"] += time.perf_counter() - t_c0
            if not fac_ok:
                status = "singular_schur"
                break

            zi_rd_x = (zi @ rd) @ xm

            def direction(target_mu: float, corr: Any, corr_lp: Any) -> Tuple[Any, Any, Any, Any, Any]:
                rhs_mat = zi_rd_x - target_mu * zi
                if corr is not None:
                    rhs_mat = rhs_mat + corr
                rhs_sym = 0.5 * (rhs_mat + rhs_mat.T)
                rhs = b_rhs + apply_a(rhs_sym)
                if len(lp_idx) > 0:
                    lp_num = rd_lp * xi - target_mu
                    if corr_lp is not None:
                        lp_num = lp_num + corr_lp
                    rhs[lp_idx] -= lp_num / slack
                t_sv0 = time.perf_counter()
                rhs_c = np.ascontiguousarray(rhs, dtype=np.float64)
                self._solve_with_factor_gpu(d_L, d_y, rhs_c, m1, dy_host)
                self.stats["gpu_solve_s"] += time.perf_counter() - t_sv0
                dy = dy_host.copy()
                dz = rd - linear_comb(dy)
                zdzx = (zi @ dz) @ xm
                dx = target_mu * zi - xm - zdzx
                if corr is not None:
                    dx = dx - corr
                dx = 0.5 * (dx + dx.T)
                ds = rd_lp + dy[lp_idx] if len(lp_idx) > 0 else np.zeros(0, dtype=np.float64)
                if len(lp_idx) > 0:
                    num = target_mu - xi * ds
                    if corr_lp is not None:
                        num = num - corr_lp
                    dxi = num / slack - xi
                else:
                    dxi = np.zeros(0, dtype=np.float64)
                return dy, dz, dx, ds, dxi

            def longest(mat: Any, step: Any, vals: Any, dvals: Any) -> float:
                a = 1.0
                if len(lp_idx) > 0:
                    neg = dvals < 0.0
                    if bool(np.any(neg)):
                        a = min(a, float(np.min(-0.95 * vals[neg] / dvals[neg])))
                while a > 1e-9:
                    if is_pd(mat + a * step):
                        return a
                    a *= 0.8
                return 0.0

            dy, dz, dx, ds, dxi = direction(0.0, None, None)
            ap = longest(xm, dx, xi, dxi)
            ad = longest(z, dz, slack, ds)
            mu_aff = (
                float(np.sum((xm + ap * dx) * (z + ad * dz)))
                + float(np.sum((xi + ap * dxi) * (slack + ad * ds)))
            ) / nu
            sigma = min(1.0, max(1e-3, (mu_aff / max(mu, 1e-300)) ** 2)) if mu_aff > 0.0 else 1e-3
            corr = (zi @ dz) @ dx
            corr_lp = ds * dxi if len(lp_idx) > 0 else None
            dy, dz, dx, ds, dxi = direction(sigma * mu, corr, corr_lp)
            ap = min(1.0, 0.95 * longest(xm, dx, xi, dxi))
            ad = min(1.0, 0.95 * longest(z, dz, slack, ds))
            if max(ap, ad) < 1e-7:
                status = "stalled"
                break
            xm = xm + ap * dx
            z = z + ad * dz
            if len(lp_idx) > 0:
                xi = xi + ap * dxi
                slack = slack + ad * ds
            if m > 0:
                x = x + ad * dy[:m]
            t += ad * float(dy[m])

        return Solution(best[0] if best else float("-inf"), best[1] if best else x.tolist(), gap, it, status)

    def _solve_with_stdlib_host(
        self,
        program: MatrixProgram,
        d_ptr: int,
        d_tc: int,
        d_tp: int,
        d_tq: int,
        d_S: int,
        d_L: int,
        d_diag: int,
        d_lp: int,
        d_y: int,
        d_GZ: int,
        d_GX: int,
        d_GZX: int,
        *,
        iterations: int,
        tolerance: float,
    ) -> Solution:
        """Pure-stdlib host fallback (no NumPy installed) paired with RTX GPU PTX kernels."""
        n = program.dim
        facts = program.facts
        ineq = program.inequality
        vecs = program.vectors
        m = len(facts)
        m1 = m + 1
        n_vec = len(vecs)
        lp = [k for k in range(m) if ineq[k]]
        target = program.matrix(program.target)
        fact_mats = [program.matrix(f) for f in facts]
        sparse = [
            [(i, [(j, v) for j, v in enumerate(row) if v]) for i, row in enumerate(a) if any(row)]
            for a in fact_mats
        ]

        def slack_matrix(x_vec: Sequence[float], t_val: float) -> List[List[float]]:
            out = [r[:] for r in target]
            for xk, a in zip(x_vec, sparse):
                if xk:
                    for i, row in a:
                        oi = out[i]
                        for j, v in row:
                            oi[j] -= xk * v
            for i in range(n):
                out[i][i] -= t_val
            return out

        def apply_a(mat: List[List[float]]) -> List[float]:
            vals = [sum(_py_dot([v for _, v in row], [mat[i][j] for j, _ in row]) for i, row in a) for a in sparse]
            vals.append(sum(mat[i][i] for i in range(n)))
            return vals

        size = max(1.0, math.sqrt(sum(_py_dot(r, r) for r in target)))
        big = 10.0 * size
        x = [big if ineq[k] else 0.0 for k in range(m)]
        t = 0.0
        z = [[big * n if i == j else 0.0 for j in range(n)] for i in range(n)]
        xm = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        xi = {k: 1.0 for k in lp}
        slack = {k: x[k] for k in lp}
        b_rhs = [0.0] * m + [1.0]
        nu = n + len(lp)
        g16 = (m1 + 15) // 16

        diag_arr = array.array("d", [0.0] * m1)
        dy_arr = array.array("d", [0.0] * m1)
        status, gap = "iteration_limit", float("inf")
        best: Optional[Tuple[float, List[float]]] = None
        it = 0

        for it in range(1, iterations + 1):
            low = _py_cholesky(z)
            if low is None:
                status = "lost_definiteness"
                break
            zi = _py_spd_inverse(low)
            exact = slack_matrix(x, t)
            rd = [[exact[i][j] - z[i][j] for j in range(n)] for i in range(n)]
            rd_lp = {k: x[k] - slack[k] for k in lp}
            rd_norm = math.sqrt(sum(_py_dot(r, r) for r in rd) + sum(v * v for v in rd_lp.values()))
            ax = apply_a(xm)
            for k in lp:
                ax[k] -= xi[k]
            rp_norm = math.sqrt(sum((bi - ai) ** 2 for bi, ai in zip(b_rhs, ax)))
            mu = (sum(_py_dot(xm[i], z[i]) for i in range(n)) + sum(xi[k] * slack[k] for k in lp)) / nu
            gap = mu * nu
            if rd_norm < 1e-9 * size and _py_cholesky(exact) is not None and all(x[k] > 0.0 for k in lp):
                if best is None or t > best[0]:
                    best = (t, list(x))
            if gap < tolerance and rp_norm < 1e-6 and rd_norm < 1e-6 * size:
                status = "optimal"
                break

            if n_vec > 0:
                zv = [[_py_dot(row, v) for row in zi] for v in vecs]
                xv = [[_py_dot(row, v) for row in xm] for v in vecs]
                gz_flat = array.array("d", (_py_dot(p, v) for p in zv for v in vecs))
                gx_flat = array.array("d", (_py_dot(p, v) for p in xv for v in vecs))
                gzx_flat = array.array(
                    "d",
                    (0.5 * (_py_dot(zv[i], xv[j]) + _py_dot(zv[j], xv[i])) for i in range(n_vec) for j in range(n_vec)),
                )
                self._htod_bytes(d_GZ, gz_flat, n_vec * n_vec * 8)
                self._htod_bytes(d_GX, gx_flat, n_vec * n_vec * 8)
                self._htod_bytes(d_GZX, gzx_flat, n_vec * n_vec * 8)
            if m > 0:
                lp_arr = array.array("d", (xi[k] / slack[k] if ineq[k] else 0.0 for k in range(m)))
                self._htod_bytes(d_lp, lp_arr, m * 8)
            tr_zx = sum(_py_dot(zi[i], xm[i]) for i in range(n))

            self._launch(
                self._fn_schur,
                (g16, g16, 1),
                (16, 16, 1),
                (
                    ctypes.c_uint64(d_S),
                    ctypes.c_uint64(d_diag),
                    ctypes.c_uint64(d_GZ),
                    ctypes.c_uint64(d_GX),
                    ctypes.c_uint64(d_GZX),
                    ctypes.c_uint64(d_ptr),
                    ctypes.c_uint64(d_tc),
                    ctypes.c_uint64(d_tp),
                    ctypes.c_uint64(d_tq),
                    ctypes.c_uint64(d_lp),
                    ctypes.c_uint32(m),
                    ctypes.c_uint32(n_vec),
                    ctypes.c_double(tr_zx),
                ),
            )
            self._dtoh_bytes(diag_arr, d_diag, m1 * 8)

            reg = 1e-13 * max(max(diag_arr), 1e-30)
            fac_ok = False
            while not fac_ok and reg < 1e6:
                fac_ok = self._factor_schur_gpu(d_S, d_L, m1, reg)
                reg = reg * 100.0 + 1e-300
            if not fac_ok:
                status = "singular_schur"
                break

            zi_rd_x = _py_matmul(_py_matmul(zi, rd), xm)

            def direction(target_mu: float, corr: Optional[List[List[float]]], corr_lp: Dict[int, float]):
                rhs_mat = [[zi_rd_x[i][j] - target_mu * zi[i][j] + (corr[i][j] if corr else 0.0) for j in range(n)] for i in range(n)]
                rhs = [bi + ai for bi, ai in zip(b_rhs, apply_a([[(rhs_mat[i][j] + rhs_mat[j][i]) / 2.0 for j in range(n)] for i in range(n)]))]
                for k in lp:
                    rhs[k] -= (rd_lp[k] * xi[k] - target_mu + corr_lp.get(k, 0.0)) / slack[k]
                rhs_arr = array.array("d", rhs)
                self._solve_with_factor_gpu(d_L, d_y, rhs_arr, m1, dy_arr)
                dy = list(dy_arr)
                dz = [r[:] for r in rd]
                for dk, a in zip(dy, sparse):
                    if dk:
                        for i, row in a:
                            di = dz[i]
                            for j, v in row:
                                di[j] -= dk * v
                for i in range(n):
                    dz[i][i] -= dy[-1]
                zdzx = _py_matmul(_py_matmul(zi, dz), xm)
                dx = [[target_mu * zi[i][j] - xm[i][j] - zdzx[i][j] - (corr[i][j] if corr else 0.0) for j in range(n)] for i in range(n)]
                dx = [[(dx[i][j] + dx[j][i]) / 2.0 for j in range(n)] for i in range(n)]
                ds = {k: rd_lp[k] + dy[k] for k in lp}
                dxi = {k: (target_mu - corr_lp.get(k, 0.0) - xi[k] * ds[k]) / slack[k] - xi[k] for k in lp}
                return dy, dz, dx, ds, dxi

            def longest(mat: List[List[float]], step: List[List[float]], vals: Dict[int, float], dvals: Dict[int, float]) -> float:
                a = 1.0
                for k in lp:
                    if dvals[k] < 0.0:
                        a = min(a, -0.95 * vals[k] / dvals[k])
                while a > 1e-9:
                    if _py_cholesky([[mat[i][j] + a * step[i][j] for j in range(n)] for i in range(n)]) is not None:
                        return a
                    a *= 0.8
                return 0.0

            dy, dz, dx, ds, dxi = direction(0.0, None, {})
            ap = longest(xm, dx, xi, dxi)
            ad = longest(z, dz, slack, ds)
            mu_aff = (
                sum(_py_dot([xm[i][j] + ap * dx[i][j] for j in range(n)], [z[i][j] + ad * dz[i][j] for j in range(n)]) for i in range(n))
                + sum((xi[k] + ap * dxi[k]) * (slack[k] + ad * ds[k]) for k in lp)
            ) / nu
            sigma = min(1.0, max(1e-3, (mu_aff / max(mu, 1e-300)) ** 2)) if mu_aff > 0.0 else 1e-3
            corr = _py_matmul(_py_matmul(zi, dz), dx)
            corr_lp = {k: ds[k] * dxi[k] for k in lp}
            dy, dz, dx, ds, dxi = direction(sigma * mu, corr, corr_lp)
            ap = min(1.0, 0.95 * longest(xm, dx, xi, dxi))
            ad = min(1.0, 0.95 * longest(z, dz, slack, ds))
            if max(ap, ad) < 1e-7:
                status = "stalled"
                break
            xm = [[xm[i][j] + ap * dx[i][j] for j in range(n)] for i in range(n)]
            z = [[z[i][j] + ad * dz[i][j] for j in range(n)] for i in range(n)]
            for k in lp:
                xi[k] += ap * dxi[k]
                slack[k] += ad * ds[k]
            for k in range(m):
                x[k] += ad * dy[k]
            t += ad * dy[-1]

        return Solution(best[0] if best else float("-inf"), best[1] if best else x, gap, it, status)

    def solve_batch(
        self,
        programs: Sequence[MatrixProgram],
        *,
        iterations: int = 60,
        tolerance: float = 1e-7,
    ) -> List[Solution]:
        """Solve a sequence of `MatrixProgram`s reusing persistent GPU workspace."""
        return [self.solve(p, iterations=iterations, tolerance=tolerance) for p in programs]


_SHARED_CUDA_ENGINE: Optional[LocalCudaPtxSdpEngine] = None


def get_shared_cuda_engine() -> LocalCudaPtxSdpEngine:
    """Return a lazily initialized persistent `LocalCudaPtxSdpEngine`."""
    global _SHARED_CUDA_ENGINE
    if _SHARED_CUDA_ENGINE is None:
        _SHARED_CUDA_ENGINE = LocalCudaPtxSdpEngine()
    return _SHARED_CUDA_ENGINE


def close_shared_cuda_engine() -> None:
    """Release the shared CUDA context if open."""
    global _SHARED_CUDA_ENGINE
    if _SHARED_CUDA_ENGINE is not None:
        _SHARED_CUDA_ENGINE.close()
        _SHARED_CUDA_ENGINE = None


def solve_batch_cuda_ptx(
    programs: Sequence[MatrixProgram],
    *,
    iterations: int = 60,
    tolerance: float = 1e-7,
    engine: Optional[LocalCudaPtxSdpEngine] = None,
) -> List[Solution]:
    """Solve `MatrixProgram`s in strict IEEE-754 FP64 via local CUDA PTX 8.0."""
    if not programs:
        return []
    eng = engine if engine is not None else get_shared_cuda_engine()
    return eng.solve_batch(programs, iterations=iterations, tolerance=tolerance)
