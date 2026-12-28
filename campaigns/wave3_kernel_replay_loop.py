"""Wave 3 Neural Control GPU -> Sharded Pure-CIC_0 Lean v4.37.0 KernelReplay Loop.

Pure-stdlib host orchestrator (`dependencies = []`, `KERNEL_AUTHORITY == 0`) of a new, smaller
experiment that avoids the two faults corrected on Dec 26 and Dec 27, for the three
open-loop-unstable plants in `#lab/sweep` Instrument 4. Controllers, partition and safe set
(`r_safe^2 = 0.25`, before `0.6802`) are new, so the result does not extend the old `21/249`:
  - `quadrotor3d12d` (12D Inverted-Hover Quadrotor, 6 actuators)
  - `maglev3d16d`    (16D Earnshaw-Repulsive MagLev, 8 actuators)
  - `orbital20d`     (20D L1/L2 Collinear Halo-Orbit, 10 actuators)

What differs from the Dec 21 experiment:
  1. Margins fixed before the run (constants named `PREREGISTERED_*`; nothing was registered with a third party):
     `PREREGISTERED_RHO_Q20`, `PREREGISTERED_GAMMA_CBF_Q20`, `PREREGISTERED_ETA_CLF_Q20`,
     `PREREGISTERED_ETA_CBF_Q20`, `PREREGISTERED_RHO_TRANS_Q20`, `PREREGISTERED_TAU_TRANS_Q20`,
     and `PREREGISTERED_ETA_TRANS_Q3` are frozen before GPU controller synthesis and enforced
     fail-closed during replay, Naive IBP comparison, and tamper-mutant auditing.
  2. Transverse-Tube + Phase-Slice Conditions:
     The checker accepts a `"safe"` or `"ball"` leaf box only if:
       (a) one-step CLF contraction (`V(x') - rho*V(x) <= -eta_clf`) / trap-ball invariance
           (`V(x) <= v_ball` and `V(x') <= v_ball`),
       (b) one-step CBF safety (`h(x') - (1-gamma)*h(x) >= eta_cbf`, or `h(x), h(x') >= eta_cbf`
           on `"ball"` leaves),
       (c) next phase-slice containment (`q'_0, v'_0 in [SLICE_LO_Q20, SLICE_HI_Q20]`), and
       (d) exact per-DOF 2x2 transverse-ellipsoid forward invariance for every transverse
           coordinate `k in {1, ..., d-1}`:
             `J_{kk}^T P_2 J_{kk} - rho_trans * Q * P_2 <= 0` (exact 2x2 NSD check) and
             `V_k(q'_k, v'_k) <= tau_trans - eta_trans < tau_trans`,
           combined with exact Schur-complement ellipse-in-box containment
             `det(P_2) * r_q^2 >= p_vv * tau_trans * Q^2` and
             `det(P_2) * r_v^2 >= p_qq * tau_trans * Q^2` with `r_q, r_v <= TRANS_RAD_Q20`.
     Together with exact zero-gap, zero-overlap slice partition completeness, these conditions
     are meant to give discrete-time forward invariance of the region `S` by induction on the
     step count `t`. That argument, and that the checker is right, is not proved in Lean: the
     theorems say `checkLeaf ... = true`. An `"unsafe"` leaf is only checked to lie outside the
     safe set. Includes `mutant_tube_escape`, which passes the
     legacy 1-step CLF/CBF-only check while escaping the transverse tube and is rejected
     fail-closed by the upgraded guard.
  3. 100% Full-Leaf Sharded Pure-`CIC_0` Kernel Replay (replacing `21/249` subset sampling):
     Emits sharded pure-`CIC_0` Lean `v4.37.0` certificates (`0` axioms, `0` sorry, `0`
     `native_decide`, direct `Int` arithmetic with zero typeclass reduction overhead)
     covering 100% of partition leaves across all 3 plants, plus per-plant audit shards
     proving `flattenShards allShards = allLeaves` and killing 5/5 tamper mutants, and
     complete symbolic rollup modules. Every leaf and audit shard is exported to
     `lean4export 3.1.0` `.ndjson.gz` and `.bdag` v0.1. Two kernels type-check them: stock Lean `v4.37.0` empty-env, hardened `nanoda_lib 0.4.33`
     `kernel.wasm` (3-axis limits: `raw <= 25 MiB`, peak 1T RAM `<= 256 MB`, 1T verify
     `<= 5,000 ms`, `proves_target == True`, `changed_builtins == []`). `#![no_std]`
     `noetheron.wasm` (`rc == 0`, `flags == 0`) checks structure, hashes and flags, not types.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from campaigns.overnight_combo_a_sweep import (
    SKU_CU_HR,
    _shared_telemetry_preamble,
    allocated_colab_session,
    resolve_observatory_tokens,
    upload_and_exec_colab,
)
from campaigns.paid_session import exit_on_sigterm
from forge.bdag_exporter import export_ndjson_to_bdag
from forge.lean_check import LEAN_VERSION, LeanRunner, locate_lean
from forge.nanoda_fastpath import resolve_default_kernel_wasm
from forge.werner_holevo_cic0 import resolve_default_noetheron_wasm, verify_bdag_with_noetheron_wasm
from guards.kernel_primitives import prepare_primitive_audit
from guards.ndjson_pin import audit_closure
from guards.pple_receipt import assert_zero_pii

KERNEL_AUTHORITY = 0

SCHEMA_WAVE3_EXPORT = "physproof-wave3-q411-crown-export/v2"
SCHEMA_WAVE3_REPLAY = "physproof-wave3-kernel-replay-report/v2"
SCHEMA_WAVE3_SHARDS_RECEIPT = "physproof-wave3-sharded-cic0-receipt/v1"

WAVE3_COLAB_SESSION = "exp-eng-wave3-u3"

Q_SCALE = 1048576          # 2^20 fixed-point state/bound quantum
Q_WEIGHT_STEP = 512        # 2^9 => Q4.11 step (1/2048 in Q20)
Q11_SCALE = 2048           # 2^11
Q2 = Q_SCALE * Q_SCALE
Q3 = Q2 * Q_SCALE
Q4 = Q2 * Q2
Q6 = Q3 * Q3

U_CLIP_Q20 = 4718592       # 4.5 in Q20
DT_Q20 = 41943             # 0.04 in Q20 (exact rational 41943 / 1048576)
SLICE_LO_Q20 = -996147     # -0.95 in Q20
SLICE_HI_Q20 = 996147      # +0.95 in Q20
TRANS_RAD_Q20 = 15729      # 0.015 in Q20 (maximum certified transverse coordinate half-width)

# Verification contract, fixed before the GPU run and the BaB search (not tightened afterwards; not registered with a third party).
PREREGISTERED_P_QQ_Q20 = 1048576         # 1.0 (exact Q4.11: 2048/2048)
PREREGISTERED_P_QV_Q20 = 262144          # 0.25 (exact Q4.11: 512/2048)
PREREGISTERED_P_VV_Q20 = 262144          # 0.25 (exact Q4.11: 512/2048; det = 0.1875 > 0)
PREREGISTERED_R_SAFE_SQ_Q20 = 262144     # 0.25 (exact Q4.11: 512/2048; safe ellipsoid inside [-0.95, 0.95]^2)
PREREGISTERED_V_BALL_MAX_Q20 = 52224     # ~0.0498 (exact Q4.11: 102/2048; trap ball inside safe set)
PREREGISTERED_RHO_Q20 = 1032192          # exact 63/64 = 0.984375 (CLF contraction factor)
PREREGISTERED_GAMMA_CBF_Q20 = 131072     # exact 1/8 = 0.125 (CBF discrete-time decay rate)
PREREGISTERED_ETA_CLF_Q20 = 512          # exact 1/2048 (~0.000488) pre-registered CLF contraction margin
PREREGISTERED_ETA_CBF_Q20 = 512          # exact 1/2048 (~0.000488) pre-registered CBF & unsafe separation margin
PREREGISTERED_RHO_TRANS_Q20 = 996147     # 0.95 per-DOF transverse contraction factor
PREREGISTERED_TAU_TRANS_Q20 = 44         # transverse ellipsoid level V_k(q_k, v_k) <= 44 / 2^20
PREREGISTERED_ETA_TRANS_Q3 = Q2          # 1 Q20 unit (~2.27% of tau_trans=44) strict transverse margin (Q^3 scale)
PREREGISTERED_TRANS_RAD_Q_Q20 = 7844     # exact Schur-complement |q_k| bound for V_k <= 44 (<= TRANS_RAD_Q20)
PREREGISTERED_TRANS_RAD_V_Q20 = 15729    # exact Schur-complement |v_k| bound for V_k <= 44 (== TRANS_RAD_Q20)

# Alias kept equal to PREREGISTERED_ETA_CLF_Q20: search and evaluation share one locked margin.
SEARCH_MARGIN_Q20 = PREREGISTERED_ETA_CLF_Q20

# Default sharding granularity per plant (tuned so every shard stays well inside 3-axis Wasm & 2 MiB BDAG limits).
DEFAULT_LEAVES_PER_SHARD_BY_PLANT: Dict[str, int] = {
    "quadrotor3d12d": 12,
    "maglev3d16d": 8,
    "orbital20d": 8,
}

# 3-axis browser `kernel.wasm` (`nanoda_lib 0.4.33`) + `noetheron.wasm` limits
WASM_RAW_MAX_BYTES = 25 * 1024 * 1024        # 25 MiB
WASM_RAM_MAX_MB = 256.0                      # 256 MB peak 1T Wasm linear memory
WASM_TIME_MAX_MS = 5000.0                    # 5,000 ms 1T verification latency
NOETHERON_BDAG_MAX_BYTES = 2 * 1024 * 1024   # 2 MiB noetheron_input_cap()
NOETHERON_FORBIDDEN_FLAGS = 0x003E           # CLASSICAL | QUOT | OPAQUE | PRUNED_BOUNDARY | CUSTOM_AXIOM


@dataclass(frozen=True)
class PlantConfig:
    name: str
    label: str
    dim: int
    act_dim: int
    hid_dim: int
    nl_kind: str           # "sin" or "cube"
    k_q_q20: int
    k_nl_q20: int
    omega_nl_q20: int
    k_v_q20: int
    k_cpl_q20: int
    cpl_shift: int
    b_u_q20: int
    dt_q20: int = DT_Q20
    u_clip_q20: int = U_CLIP_Q20


PLANTS: Dict[str, PlantConfig] = {
    "quadrotor3d12d": PlantConfig(
        name="quadrotor3d12d",
        label="12D Inverted-Hover Quadrotor",
        dim=12,
        act_dim=6,
        hid_dim=12,
        nl_kind="sin",
        k_q_q20=1730150,       # 1.65
        k_nl_q20=367002,       # 0.35
        omega_nl_q20=1887437,  # 1.80
        k_v_q20=188744,        # 0.18
        k_cpl_q20=230687,      # 0.22
        cpl_shift=1,
        b_u_q20=5452595,       # 5.20
    ),
    "maglev3d16d": PlantConfig(
        name="maglev3d16d",
        label="16D Earnshaw-Repulsive MagLev",
        dim=16,
        act_dim=8,
        hid_dim=16,
        nl_kind="cube",
        k_q_q20=1939866,       # 1.85
        k_nl_q20=440402,       # 0.42
        omega_nl_q20=1048576,  # 1.00
        k_v_q20=209715,        # 0.20
        k_cpl_q20=188744,      # 0.18
        cpl_shift=1,
        b_u_q20=5662310,       # 5.40
    ),
    "orbital20d": PlantConfig(
        name="orbital20d",
        label="20D L1/L2 Halo-Orbit",
        dim=20,
        act_dim=10,
        hid_dim=20,
        nl_kind="sin",
        k_q_q20=1625293,       # 1.55
        k_nl_q20=314573,       # 0.30
        omega_nl_q20=1677722,  # 1.60
        k_v_q20=167772,        # 0.16
        k_cpl_q20=157286,      # 0.15
        cpl_shift=2,
        b_u_q20=5662310,       # 5.40
    ),
}

PLANT_ORDER: Tuple[str, ...] = ("quadrotor3d12d", "maglev3d16d", "orbital20d")
PLANT_PREFIX: Dict[str, str] = {
    "quadrotor3d12d": "quad12",
    "maglev3d16d": "maglev16",
    "orbital20d": "orbital20",
}
PLANT_MOD_PREFIX: Dict[str, str] = {
    "quadrotor3d12d": "Quad12",
    "maglev3d16d": "Maglev16",
    "orbital20d": "Orbital20",
}


# ---------------------------------------------------------------------------
# Exact Arbitrary-Precision Integer Arithmetic (Bit-Exact with Lean CIC_0)
# ---------------------------------------------------------------------------

def ediv_floor(a: int, s: int) -> int:
    if s <= 0:
        raise ValueError("divisor must be positive")
    return a // s


def ediv_ceil(a: int, s: int) -> int:
    if s <= 0:
        raise ValueError("divisor must be positive")
    return (a + s - 1) // s


def iabs(x: int) -> int:
    return -x if x < 0 else x


def is_q411_q20(w_q20: int) -> bool:
    return (w_q20 % Q_WEIGHT_STEP == 0) and (-32768 * Q_WEIGHT_STEP <= w_q20 <= 32767 * Q_WEIGHT_STEP)


def q11_to_q20(w_q11: int) -> int:
    return int(w_q11) * Q_WEIGHT_STEP


def quantize_float_to_q11(x: float) -> int:
    q = int(round(max(-7.999, min(7.999, float(x))) * Q11_SCALE))
    return max(-16384, min(16383, q))


@dataclass(frozen=True)
class Q411Mlp2:
    """2-layer ReLU MLP with exact Q4.11 weights stored in Q20 (multiples of 512)."""

    in_dim: int
    hid_dim: int
    out_dim: int
    w1: Tuple[Tuple[int, ...], ...]   # hid_dim x in_dim (Q20, mult of 512)
    b1: Tuple[int, ...]               # hid_dim (Q20, mult of 512)
    w2: Tuple[Tuple[int, ...], ...]   # out_dim x hid_dim (Q20, mult of 512)
    b2: Tuple[int, ...]               # out_dim (Q20, mult of 512)

    def is_valid_q411(self, *, nonneg_w2: bool = False, zero_bias: bool = False) -> bool:
        if len(self.w1) != self.hid_dim or len(self.b1) != self.hid_dim:
            return False
        if len(self.w2) != self.out_dim or len(self.b2) != self.out_dim:
            return False
        for row in self.w1:
            if len(row) != self.in_dim or not all(is_q411_q20(v) for v in row):
                return False
        if not all(is_q411_q20(v) for v in self.b1):
            return False
        if zero_bias and any(v != 0 for v in self.b1):
            return False
        for row in self.w2:
            if len(row) != self.hid_dim or not all(is_q411_q20(v) for v in row):
                return False
            if nonneg_w2 and any(v < 0 for v in row):
                return False
        if not all(is_q411_q20(v) for v in self.b2):
            return False
        if zero_bias and any(v != 0 for v in self.b2):
            return False
        return True

    def eval_q20(self, x_q20: Sequence[int]) -> Tuple[int, ...]:
        h: List[int] = []
        for j in range(self.hid_dim):
            acc = self.b1[j] * Q_SCALE
            row = self.w1[j]
            for i in range(self.in_dim):
                acc += row[i] * x_q20[i]
            pre = ediv_floor(acc, Q_SCALE)
            h.append(pre if pre > 0 else 0)
        out: List[int] = []
        for k in range(self.out_dim):
            acc = self.b2[k] * Q_SCALE
            row = self.w2[k]
            for j in range(self.hid_dim):
                acc += row[j] * h[j]
            out.append(ediv_floor(acc, Q_SCALE))
        return tuple(out)

    def to_compact_q11_dict(self) -> Dict[str, Any]:
        return {
            "in_dim": self.in_dim,
            "hid_dim": self.hid_dim,
            "out_dim": self.out_dim,
            "w1_q11": [[v // Q_WEIGHT_STEP for v in row] for row in self.w1],
            "b1_q11": [v // Q_WEIGHT_STEP for v in self.b1],
            "w2_q11": [[v // Q_WEIGHT_STEP for v in row] for row in self.w2],
            "b2_q11": [v // Q_WEIGHT_STEP for v in self.b2],
        }

    @classmethod
    def from_compact_q11_dict(cls, d: Dict[str, Any]) -> "Q411Mlp2":
        return cls(
            in_dim=int(d["in_dim"]),
            hid_dim=int(d["hid_dim"]),
            out_dim=int(d["out_dim"]),
            w1=tuple(tuple(q11_to_q20(v) for v in row) for row in d["w1_q11"]),
            b1=tuple(q11_to_q20(v) for v in d["b1_q11"]),
            w2=tuple(tuple(q11_to_q20(v) for v in row) for row in d["w2_q11"]),
            b2=tuple(q11_to_q20(v) for v in d["b2_q11"]),
        )


@dataclass(frozen=True)
class PlantCertBundle:
    plant: PlantConfig
    ctrl: Q411Mlp2
    clf_res: Q411Mlp2
    cbf_res: Q411Mlp2
    # SPD block-2x2 CLF/CBF/transverse-tube metric per DOF k: V_k = p_qq q_k^2 + 2 p_qv q_k v_k + p_vv v_k^2
    p_qq_q20: int
    p_qv_q20: int
    p_vv_q20: int
    r_safe_sq_q20: int
    v_ball_max_q20: int
    rho_q20: int
    gamma_cbf_q20: int
    eta_clf_q20: int
    eta_cbf_q20: int
    trans_rad_q20: int
    leaves: Tuple[Dict[str, Any], ...]
    trans_rad_q_q20: int = PREREGISTERED_TRANS_RAD_Q_Q20
    trans_rad_v_q20: int = PREREGISTERED_TRANS_RAD_V_Q20
    rho_trans_q20: int = PREREGISTERED_RHO_TRANS_Q20
    tau_trans_q20: int = PREREGISTERED_TAU_TRANS_Q20
    eta_trans_q3: int = PREREGISTERED_ETA_TRANS_Q3

    def spec_sha256(self) -> str:
        payload = {
            "plant": self.plant.name,
            "ctrl": self.ctrl.to_compact_q11_dict(),
            "clf_res": self.clf_res.to_compact_q11_dict(),
            "cbf_res": self.cbf_res.to_compact_q11_dict(),
            "p": [self.p_qq_q20, self.p_qv_q20, self.p_vv_q20],
            "r_safe_sq_q20": self.r_safe_sq_q20,
            "v_ball_max_q20": self.v_ball_max_q20,
            "rho_q20": self.rho_q20,
            "gamma_cbf_q20": self.gamma_cbf_q20,
            "eta_clf_q20": self.eta_clf_q20,
            "eta_cbf_q20": self.eta_cbf_q20,
            "trans_rad_q_q20": self.trans_rad_q_q20,
            "trans_rad_v_q20": self.trans_rad_v_q20,
            "rho_trans_q20": self.rho_trans_q20,
            "tau_trans_q20": self.tau_trans_q20,
            "eta_trans_q3": self.eta_trans_q3,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def check_preregistered_contract(bundle: PlantCertBundle) -> Tuple[bool, str]:
    """Fail-closed guard enforcing pre-registered margins and exact Schur-complement tube containment.

    Rejects post-hoc tightening of `eta_clf_q20`, `eta_cbf_q20`, or `eta_trans_q3`, and verifies
    that the enclosing transverse box `[-r_q, r_q] x [-r_v, r_v]` contains `{V_k <= tau_trans}`
    while staying within `[-TRANS_RAD_Q20, +TRANS_RAD_Q20]`.
    """
    if bundle.eta_clf_q20 != PREREGISTERED_ETA_CLF_Q20 or bundle.eta_cbf_q20 != PREREGISTERED_ETA_CBF_Q20:
        return False, (
            f"margin_not_preregistered:eta_clf={bundle.eta_clf_q20}(expected {PREREGISTERED_ETA_CLF_Q20}),"
            f"eta_cbf={bundle.eta_cbf_q20}(expected {PREREGISTERED_ETA_CBF_Q20})"
        )
    if (
        bundle.rho_q20 != PREREGISTERED_RHO_Q20
        or bundle.gamma_cbf_q20 != PREREGISTERED_GAMMA_CBF_Q20
        or bundle.rho_trans_q20 != PREREGISTERED_RHO_TRANS_Q20
        or bundle.tau_trans_q20 != PREREGISTERED_TAU_TRANS_Q20
        or bundle.eta_trans_q3 != PREREGISTERED_ETA_TRANS_Q3
    ):
        return False, "rate_or_trans_param_not_preregistered"
    if not (0 < bundle.trans_rad_q_q20 <= TRANS_RAD_Q20 and 0 < bundle.trans_rad_v_q20 <= TRANS_RAD_Q20):
        return False, f"trans_rad_exceeds_limit:({bundle.trans_rad_q_q20},{bundle.trans_rad_v_q20})"
    det_p = bundle.p_qq_q20 * bundle.p_vv_q20 - bundle.p_qv_q20 * bundle.p_qv_q20
    if det_p <= 0 or bundle.p_qq_q20 <= 0 or bundle.p_vv_q20 <= 0:
        return False, "metric_not_spd"
    if det_p * bundle.trans_rad_q_q20 * bundle.trans_rad_q_q20 < bundle.p_vv_q20 * bundle.tau_trans_q20 * Q2:
        return False, "schur_q_containment_failed"
    if det_p * bundle.trans_rad_v_q20 * bundle.trans_rad_v_q20 < bundle.p_qq_q20 * bundle.tau_trans_q20 * Q2:
        return False, "schur_v_containment_failed"
    return True, "preregistered_contract_ok"


# ---------------------------------------------------------------------------
# Exact Integer Back-Substituting CROWN (DeepPoly) vs Naive IBP on Q4.11 MLP
# ---------------------------------------------------------------------------

def crown_mlp_affine_bounds(
    mlp: Q411Mlp2,
    lo: Sequence[int],
    hi: Sequence[int],
) -> Tuple[List[int], List[List[int]], List[int], List[int], List[int], int]:
    """Exact arbitrary-precision integer Back-Substituting CROWN on a 2-layer Q4.11 ReLU MLP."""
    dim = mlp.in_dim
    xc = [ediv_floor(lo[i] + hi[i], 2) for i in range(dim)]
    rad = [max(xc[i] - lo[i], hi[i] - xc[i]) for i in range(dim)]

    lam_l: List[int] = []
    lam_u: List[int] = []
    off_u: List[int] = []
    crossing = 0

    for j in range(mlp.hid_dim):
        row = mlp.w1[j]
        num_l = mlp.b1[j] * Q_SCALE
        num_u = mlp.b1[j] * Q_SCALE
        for i in range(dim):
            w = row[i]
            if w >= 0:
                num_l += w * lo[i]
                num_u += w * hi[i]
            else:
                num_l += w * hi[i]
                num_u += w * lo[i]
        l1 = ediv_floor(num_l, Q_SCALE)
        u1 = ediv_ceil(num_u, Q_SCALE)
        if l1 >= 0:
            lam_l.append(Q_SCALE)
            lam_u.append(Q_SCALE)
            off_u.append(0)
        elif u1 <= 0:
            lam_l.append(0)
            lam_u.append(0)
            off_u.append(0)
        else:
            crossing += 1
            denom = u1 - l1
            lu = ediv_floor(u1 * Q_SCALE, denom)
            ou1 = ediv_ceil(-lu * l1, Q_SCALE)
            ou2 = ediv_ceil(u1 * (Q_SCALE - lu), Q_SCALE)
            lam_u.append(lu)
            off_u.append(ou1 if ou1 >= ou2 else ou2)
            # Parallel-chord alpha-CROWN lower slope: 0 <= lu/Q <= 1 => (lu/Q)*z <= ReLU(z) everywhere.
            lam_l.append(lu)

    u_c_list: List[int] = []
    a_u_mat: List[List[int]] = []
    e_u_list: List[int] = []
    u_lo_list: List[int] = []
    u_hi_list: List[int] = []

    for k in range(mlp.out_dim):
        w2_row = mlp.w2[k]
        a_u_num = [0] * dim
        a_l_num = [0] * dim
        c_u_num = mlp.b2[k] * Q3
        c_l_num = mlp.b2[k] * Q3

        for j in range(mlp.hid_dim):
            w2 = w2_row[j]
            if w2 == 0:
                continue
            w1_row = mlp.w1[j]
            b1_j = mlp.b1[j]
            lu_j = lam_u[j]
            ll_j = lam_l[j]
            ou_j = off_u[j]
            if w2 > 0:
                c_u_num += w2 * (lu_j * Q_SCALE * b1_j + Q2 * ou_j)
                c_l_num += w2 * (ll_j * Q_SCALE * b1_j)
                if lu_j != 0:
                    fac_u = w2 * lu_j
                    for i in range(dim):
                        a_u_num[i] += fac_u * w1_row[i]
                if ll_j != 0:
                    fac_l = w2 * ll_j
                    for i in range(dim):
                        a_l_num[i] += fac_l * w1_row[i]
            else:
                c_u_num += w2 * (ll_j * Q_SCALE * b1_j)
                c_l_num += w2 * (lu_j * Q_SCALE * b1_j + Q2 * ou_j)
                if ll_j != 0:
                    fac_u = w2 * ll_j
                    for i in range(dim):
                        a_u_num[i] += fac_u * w1_row[i]
                if lu_j != 0:
                    fac_l = w2 * lu_j
                    for i in range(dim):
                        a_l_num[i] += fac_l * w1_row[i]

        lo_num = c_l_num
        hi_num = c_u_num
        for i in range(dim):
            al = a_l_num[i]
            au = a_u_num[i]
            lo_num += al * (lo[i] if al >= 0 else hi[i])
            hi_num += au * (hi[i] if au >= 0 else lo[i])
        u_lo_k = ediv_floor(lo_num, Q3)
        u_hi_k = ediv_ceil(hi_num, Q3)
        u_lo_list.append(u_lo_k)
        u_hi_list.append(u_hi_k)

        u0_num = c_u_num
        l0_num = c_l_num
        for i in range(dim):
            u0_num += a_u_num[i] * xc[i]
            l0_num += a_l_num[i] * xc[i]

        uc_k = ediv_floor(u0_num + l0_num, 2 * Q3)
        a_mid: List[int] = []
        err_u_num = iabs(u0_num - uc_k * Q3)
        err_l_num = iabs(uc_k * Q3 - l0_num)
        for i in range(dim):
            am = ediv_floor(a_u_num[i] + a_l_num[i], 2 * Q2)
            a_mid.append(am)
            err_u_num += iabs(a_u_num[i] - am * Q2) * rad[i]
            err_l_num += iabs(am * Q2 - a_l_num[i]) * rad[i]
        err_k = ediv_ceil(err_u_num if err_u_num >= err_l_num else err_l_num, Q3) + 1
        u_c_list.append(uc_k)
        a_u_mat.append(a_mid)
        e_u_list.append(err_k)

    return u_c_list, a_u_mat, e_u_list, u_lo_list, u_hi_list, crossing


def naive_ibp_mlp_bounds(
    mlp: Q411Mlp2,
    lo: Sequence[int],
    hi: Sequence[int],
) -> Tuple[List[int], List[int]]:
    """Naive forward Interval Bound Propagation (IBP) — drops inter-neuron input cancellation."""
    dim = mlp.in_dim
    h_lo: List[int] = []
    h_hi: List[int] = []
    for j in range(mlp.hid_dim):
        row = mlp.w1[j]
        nl = mlp.b1[j] * Q_SCALE
        nu = mlp.b1[j] * Q_SCALE
        for i in range(dim):
            w = row[i]
            if w >= 0:
                nl += w * lo[i]
                nu += w * hi[i]
            else:
                nl += w * hi[i]
                nu += w * lo[i]
        l1 = ediv_floor(nl, Q_SCALE)
        u1 = ediv_ceil(nu, Q_SCALE)
        h_lo.append(l1 if l1 > 0 else 0)
        h_hi.append(u1 if u1 > 0 else 0)

    out_lo: List[int] = []
    out_hi: List[int] = []
    for k in range(mlp.out_dim):
        row = mlp.w2[k]
        nl = mlp.b2[k] * Q_SCALE
        nu = mlp.b2[k] * Q_SCALE
        for j in range(mlp.hid_dim):
            w = row[j]
            if w >= 0:
                nl += w * h_lo[j]
                nu += w * h_hi[j]
            else:
                nl += w * h_hi[j]
                nu += w * h_lo[j]
        out_lo.append(ediv_floor(nl, Q_SCALE))
        out_hi.append(ediv_ceil(nu, Q_SCALE))
    return out_lo, out_hi


# ---------------------------------------------------------------------------
# Exact Integer Nonlinear Plant Enclosure, Correlated CLF/CBF & Transverse Tube
# ---------------------------------------------------------------------------

def nonlinear_coord_enclosure_q20(
    nl_kind: str,
    omega_q20: int,
    c_q20: int,
    r_q20: int,
) -> Tuple[int, int, int]:
    """Exact pure-integer affine enclosure of sin(omega * q) or q^3 on [c - r, c + r]."""
    if nl_kind == "cube":
        f0 = ediv_floor(c_q20 * c_q20 * c_q20, Q2)
        slope = ediv_floor(3 * c_q20 * c_q20, Q_SCALE)
        ac = iabs(c_q20)
        rem = ediv_ceil(3 * ac * r_q20 * r_q20 + r_q20 * r_q20 * r_q20, Q2)
        err = rem + 2 + ediv_ceil(r_q20, Q_SCALE)
        return f0, slope, err

    tc = ediv_floor(omega_q20 * c_q20, Q_SCALE)
    rt = ediv_ceil(omega_q20 * r_q20, Q_SCALE) + 1
    atc = iabs(tc)
    tc2 = tc * tc
    tc3 = tc2 * tc
    tc4 = tc2 * tc2
    tc5 = tc4 * tc
    sin_c = tc - ediv_floor(tc3, 6 * Q2) + ediv_floor(tc5, 120 * Q4)
    cos_c = Q_SCALE - ediv_floor(tc2, 2 * Q_SCALE) + ediv_floor(tc4, 24 * Q3)
    slope = ediv_floor(omega_q20 * cos_c, Q_SCALE)

    atc6 = atc * atc * atc * atc * atc * atc
    atc7 = atc6 * atc
    err_sin_t = ediv_ceil(atc7, 5040 * Q6) + 2
    err_cos_t = ediv_ceil(atc6 * rt, 720 * Q6) + ediv_ceil(2 * rt, Q_SCALE)
    err_lagrange = ediv_ceil(rt * rt, 2 * Q_SCALE) + 1
    err = err_sin_t + err_cos_t + err_lagrange + 2 + ediv_ceil(r_q20, Q_SCALE)
    return sin_c, slope, err


def closed_loop_step_enclosure(
    plant: PlantConfig,
    ctrl: Q411Mlp2,
    lo: Sequence[int],
    hi: Sequence[int],
    *,
    mode: str = "crown",
) -> Tuple[List[int], List[List[int]], List[int], Dict[str, Any]]:
    """Compute exact integer affine enclosure `x' in c' + J * delta + [-e', +e']` on `[lo, hi]`."""
    dim = plant.dim
    d = plant.act_dim
    xc = [ediv_floor(lo[i] + hi[i], 2) for i in range(dim)]
    rad = [max(xc[i] - lo[i], hi[i] - xc[i]) for i in range(dim)]

    if mode == "crown":
        u_c, a_u, e_u, u_lo, u_hi, crossing = crown_mlp_affine_bounds(ctrl, lo, hi)
        for k in range(d):
            if u_hi[k] <= plant.u_clip_q20 and u_lo[k] >= -plant.u_clip_q20:
                continue
            cl_lo = max(-plant.u_clip_q20, min(plant.u_clip_q20, u_lo[k]))
            cl_hi = max(-plant.u_clip_q20, min(plant.u_clip_q20, u_hi[k]))
            u_c[k] = ediv_floor(cl_lo + cl_hi, 2)
            a_u[k] = [0] * dim
            e_u[k] = max(u_c[k] - cl_lo, cl_hi - u_c[k]) + 1
    elif mode == "ibp":
        u_lo, u_hi = naive_ibp_mlp_bounds(ctrl, lo, hi)
        crossing = -1
        u_c = []
        a_u = []
        e_u = []
        for k in range(d):
            cl_lo = max(-plant.u_clip_q20, min(plant.u_clip_q20, u_lo[k]))
            cl_hi = max(-plant.u_clip_q20, min(plant.u_clip_q20, u_hi[k]))
            mid_k = ediv_floor(cl_lo + cl_hi, 2)
            u_c.append(mid_k)
            a_u.append([0] * dim)
            e_u.append(max(mid_k - cl_lo, cl_hi - mid_k) + 1)
    else:
        raise ValueError(f"Unknown bound mode: {mode}")

    c_next = [0] * dim
    j_mat = [[0] * dim for _ in range(dim)]
    e_next = [0] * dim
    dt = plant.dt_q20

    for k in range(d):
        c_next[k] = xc[k] + ediv_floor(dt * xc[d + k], Q_SCALE)
        j_mat[k][k] = Q_SCALE
        j_mat[k][d + k] = dt
        e_next[k] = 1

    j_round_err = 2 * sum(rad)
    for k in range(d):
        f0, f_slope, f_err = nonlinear_coord_enclosure_q20(
            plant.nl_kind, plant.omega_nl_q20, xc[k], rad[k]
        )
        cpl_idx = (k - plant.cpl_shift) % d

        acc_c_num = (
            plant.k_q_q20 * xc[k]
            + plant.k_nl_q20 * f0
            + plant.k_v_q20 * xc[d + k]
            + plant.k_cpl_q20 * xc[cpl_idx]
            + plant.b_u_q20 * u_c[k]
        )
        acc_c = ediv_floor(acc_c_num, Q_SCALE)
        c_next[d + k] = xc[d + k] + ediv_floor(dt * acc_c, Q_SCALE)

        acc_j = [0] * dim
        acc_j[k] += plant.k_q_q20 + ediv_floor(plant.k_nl_q20 * f_slope, Q_SCALE)
        acc_j[d + k] += plant.k_v_q20
        acc_j[cpl_idx] += plant.k_cpl_q20
        for i in range(dim):
            if a_u[k][i] != 0:
                acc_j[i] += ediv_floor(plant.b_u_q20 * a_u[k][i], Q_SCALE)

        row_j = j_mat[d + k]
        for i in range(dim):
            val = ediv_floor(dt * acc_j[i], Q_SCALE)
            if i == d + k:
                val += Q_SCALE
            row_j[i] = val

        acc_err = (
            ediv_ceil(plant.k_nl_q20 * f_err, Q_SCALE)
            + ediv_ceil(plant.b_u_q20 * e_u[k], Q_SCALE)
            + 2
            + ediv_ceil(rad[k], Q_SCALE)
        )
        e_next[d + k] = ediv_ceil(dt * acc_err, Q_SCALE) + ediv_ceil(j_round_err, Q_SCALE) + 2

    mean_u_gap = sum(2 * max(0, e_u[k]) for k in range(d)) / (d * Q_SCALE)
    diag = {
        "crossing_relus": crossing,
        "mean_u_gap": round(mean_u_gap, 6),
        "u_lo": u_lo,
        "u_hi": u_hi,
    }
    return c_next, j_mat, e_next, diag


def block2x2_quad_box_bounds_q20(
    lo: Sequence[int],
    hi: Sequence[int],
    d: int,
    p_qq: int,
    p_qv: int,
    p_vv: int,
) -> Tuple[int, int]:
    """Exact outward [V_lo, V_hi] of V_quad(x) over box [lo, hi] in Q20."""
    lo_sum = 0
    hi_sum = 0
    det = p_qq * p_vv - p_qv * p_qv
    for k in range(d):
        ql, qh = lo[k], hi[k]
        vl, vh = lo[d + k], hi[d + k]
        vals = [
            p_qq * ql * ql + 2 * p_qv * ql * vl + p_vv * vl * vl,
            p_qq * ql * ql + 2 * p_qv * ql * vh + p_vv * vh * vh,
            p_qq * qh * qh + 2 * p_qv * qh * vl + p_vv * vl * vl,
            p_qq * qh * qh + 2 * p_qv * qh * vh + p_vv * vh * vh,
        ]
        hi_sum += max(vals)
        q_min_abs = ql if ql > 0 else (-qh if qh < 0 else 0)
        v_min_abs = vl if vl > 0 else (-vh if vh < 0 else 0)
        lb_q = (det * q_min_abs * q_min_abs) // p_vv if p_vv > 0 else 0
        lb_v = (det * v_min_abs * v_min_abs) // p_qq if p_qq > 0 else 0
        cand_lo = max(0, lb_q, lb_v)
        if p_qv >= 0 and ((ql >= 0 and vl >= 0) or (qh <= 0 and vh <= 0)):
            cand_lo = max(cand_lo, min(vals))
        lo_sum += cand_lo
    return ediv_floor(lo_sum, Q2), ediv_ceil(hi_sum, Q2)


def correlated_quad_diff_pair_q20(
    xc: Sequence[int],
    rad: Sequence[int],
    c_next: Sequence[int],
    j_mat: Sequence[Sequence[int]],
    e_next: Sequence[int],
    d: int,
    p_qq: int,
    p_qv: int,
    p_vv: int,
    rho1_q20: int,
    rho2_q20: int,
) -> Tuple[int, int, int]:
    """Single-pass upper-triangle correlated upper bounds on:
      - `V_quad(x') - rho1 * V_quad(x)`
      - `V_quad(x') - rho2 * V_quad(x)`
      - `V_quad(x')`
    Bit-exact with Lean `corrQuadDiffPair`.
    """
    dim = 2 * d

    def mul_p(vec: Sequence[int]) -> List[int]:
        out = [0] * dim
        for k in range(d):
            qk = vec[k]
            vk = vec[d + k]
            out[k] = p_qq * qk + p_qv * vk
            out[d + k] = p_qv * qk + p_vv * vk
        return out

    pc_next = mul_p(c_next)
    pxc = mul_p(xc)
    xc_pxc = sum(xc[i] * pxc[i] for i in range(dim))
    c_term_vnext = Q_SCALE * sum(c_next[i] * pc_next[i] for i in range(dim))
    c_term_d1 = c_term_vnext - rho1_q20 * xc_pxc
    c_term_d2 = c_term_vnext - rho2_q20 * xc_pxc

    lin_vnext = 0
    lin_d1 = 0
    lin_d2 = 0
    for i in range(dim):
        cpj_i = 0
        for m in range(dim):
            jm = j_mat[m][i]
            if jm != 0:
                cpj_i += pc_next[m] * jm
        lin_vnext += iabs(2 * cpj_i) * rad[i]
        lin_d1 += iabs(2 * (cpj_i - rho1_q20 * pxc[i])) * rad[i]
        lin_d2 += iabs(2 * (cpj_i - rho2_q20 * pxc[i])) * rad[i]

    pj = [[0] * dim for _ in range(dim)]
    for i in range(dim):
        for k in range(d):
            jk = j_mat[k][i]
            jvk = j_mat[d + k][i]
            pj[k][i] = p_qq * jk + p_qv * jvk
            pj[d + k][i] = p_qv * jk + p_vv * jvk

    quad_vnext_q5 = 0
    quad_d1_q5 = 0
    quad_d2_q5 = 0
    for i in range(dim):
        ri = rad[i]
        if ri == 0:
            continue
        for j in range(i, dim):
            rj = rad[j]
            if rj == 0:
                continue
            q_vn = 0
            for m in range(dim):
                jmj = j_mat[m][j]
                if jmj != 0:
                    q_vn += pj[m][i] * jmj
            p_ij = 0
            if i == j:
                p_ij = p_qq if i < d else p_vv
            elif i < d and j == i + d:
                p_ij = p_qv
            q_d1 = q_vn - rho1_q20 * Q_SCALE * p_ij
            q_d2 = q_vn - rho2_q20 * Q_SCALE * p_ij
            if i == j:
                rr = ri * ri
                if q_vn > 0:
                    quad_vnext_q5 += q_vn * rr
                if q_d1 > 0:
                    quad_d1_q5 += q_d1 * rr
                if q_d2 > 0:
                    quad_d2_q5 += q_d2 * rr
            else:
                rr2 = 2 * ri * rj
                quad_vnext_q5 += iabs(q_vn) * rr2
                quad_d1_q5 += iabs(q_d1) * rr2
                quad_d2_q5 += iabs(q_d2) * rr2

    max_xlin = [0] * dim
    for m in range(dim):
        s_rad = 0
        row = j_mat[m]
        for i in range(dim):
            s_rad += iabs(row[i]) * rad[i]
        max_xlin[m] = iabs(c_next[m]) + ediv_ceil(s_rad, Q_SCALE)

    err_q4 = 0
    apq = iabs(p_qq)
    apqv = iabs(p_qv)
    apv = iabs(p_vv)
    for k in range(d):
        mxq, mxv = max_xlin[k], max_xlin[d + k]
        eq, ev = e_next[k], e_next[d + k]
        term_k = (
            2 * (apq * mxq * eq + apqv * (mxq * ev + mxv * eq) + apv * mxv * ev)
            + (apq * eq * eq + 2 * apqv * eq * ev + apv * ev * ev)
        )
        err_q4 += Q_SCALE * term_k

    v_next_ub = ediv_ceil(c_term_vnext + lin_vnext + err_q4, Q3) + ediv_ceil(quad_vnext_q5, Q4)
    d1_ub = ediv_ceil(c_term_d1 + lin_d1 + err_q4, Q3) + ediv_ceil(quad_d1_q5, Q4)
    d2_ub = ediv_ceil(c_term_d2 + lin_d2 + err_q4, Q3) + ediv_ceil(quad_d2_q5, Q4)
    return d1_ub, d2_ub, v_next_ub


def correlated_quad_diff_upper_q20(
    xc: Sequence[int],
    rad: Sequence[int],
    c_next: Sequence[int],
    j_mat: Sequence[Sequence[int]],
    e_next: Sequence[int],
    d: int,
    p_qq: int,
    p_qv: int,
    p_vv: int,
    rho_q20: int,
) -> Tuple[int, int]:
    """Exact upper bound on `V_quad(x') - rho * V_quad(x)` and `V_quad(x')`."""
    dv_ub, _, vn_ub = correlated_quad_diff_pair_q20(
        xc, rad, c_next, j_mat, e_next, d, p_qq, p_qv, p_vv, rho_q20, rho_q20
    )
    return dv_ub, vn_ub


def check_transverse_tube_invariance_q3(
    plant: PlantConfig,
    c_next: Sequence[int],
    j_mat: Sequence[Sequence[int]],
    e_next: Sequence[int],
    rad: Sequence[int],
    p_qq: int,
    p_qv: int,
    p_vv: int,
    tau_trans_q20: int,
    rho_trans_q20: int,
    eta_trans_q3: int,
) -> Tuple[bool, int, int]:
    """Exact pure-integer per-DOF 2x2 transverse-ellipsoid forward invariance check.

    For every transverse DOF `k in {1, ..., d-1}`, proves:
      1. `M_k = J_{kk}^T P_2 J_{kk} - rho_trans * Q * P_2 <= 0` (exact 2x2 NSD condition),
      2. `rho_trans * tau_trans * Q + cross_err_k <= tau_trans * Q^2 - eta_trans_q3`,
    which guarantees `V_k(q'_k, v'_k) <= tau_trans - eta_trans < tau_trans` for all `x` in the
    leaf box with `V_k(q_k, v_k) <= tau_trans` (and hence `|q'_k| <= r_q <= TRANS_RAD_Q20` and
    `|v'_k| <= r_v <= TRANS_RAD_Q20` by the exact Schur-complement containment check).

    Returns `(ok, worst_vnext_q3, worst_k)`.
    """
    d = plant.act_dim
    dim = plant.dim
    apq, apqv, apv = iabs(p_qq), iabs(p_qv), iabs(p_vv)
    limit_q3 = tau_trans_q20 * Q2 - eta_trans_q3
    worst_vnext_q3 = 0
    worst_k = -1
    all_ok = True

    for k in range(1, d):
        j00 = j_mat[k][k]
        j01 = j_mat[k][d + k]
        j10 = j_mat[d + k][k]
        j11 = j_mat[d + k][d + k]

        pj00 = p_qq * j00 + p_qv * j10
        pj01 = p_qq * j01 + p_qv * j11
        pj10 = p_qv * j00 + p_vv * j10
        pj11 = p_qv * j01 + p_vv * j11

        a00 = j00 * pj00 + j10 * pj10
        a01 = j00 * pj01 + j10 * pj11
        a11 = j01 * pj01 + j11 * pj11

        m00 = a00 - rho_trans_q20 * Q_SCALE * p_qq
        m01 = a01 - rho_trans_q20 * Q_SCALE * p_qv
        m11 = a11 - rho_trans_q20 * Q_SCALE * p_vv
        if not (m00 <= 0 and m11 <= 0 and (m00 * m11 - m01 * m01) >= 0):
            return False, -1, k

        wq_num = 0
        wv_num = 0
        row_q = j_mat[k]
        row_v = j_mat[d + k]
        for i in range(dim):
            if i == k or i == d + k:
                continue
            wq_num += iabs(row_q[i]) * rad[i]
            wv_num += iabs(row_v[i]) * rad[i]
        wq = iabs(c_next[k]) + ediv_ceil(wq_num, Q_SCALE) + e_next[k]
        wv = iabs(c_next[d + k]) + ediv_ceil(wv_num, Q_SCALE) + e_next[d + k]

        jzq = ediv_ceil(iabs(j00) * rad[k] + iabs(j01) * rad[d + k], Q_SCALE)
        jzv = ediv_ceil(iabs(j10) * rad[k] + iabs(j11) * rad[d + k], Q_SCALE)
        cross_err = (
            2 * (apq * jzq * wq + apqv * (jzq * wv + jzv * wq) + apv * jzv * wv)
            + (apq * wq * wq + 2 * apqv * wq * wv + apv * wv * wv)
        )
        vnext_q3 = rho_trans_q20 * tau_trans_q20 * Q_SCALE + cross_err
        if vnext_q3 > worst_vnext_q3:
            worst_vnext_q3 = vnext_q3
            worst_k = k
        if vnext_q3 > limit_q3:
            all_ok = False
    return all_ok, worst_vnext_q3, worst_k


def leaf_box_lo_hi(bundle: PlantCertBundle, leaf: Mapping[str, Any]) -> Tuple[List[int], List[int]]:
    """Construct the exact enclosing leaf box `[lo, hi]` with transverse radii `(r_q, r_v)`."""
    d = bundle.plant.act_dim
    lo = [-bundle.trans_rad_q_q20] * d + [-bundle.trans_rad_v_q20] * d
    hi = [bundle.trans_rad_q_q20] * d + [bundle.trans_rad_v_q20] * d
    lo[0], hi[0] = int(leaf["x0_q20"]), int(leaf["x1_q20"])
    lo[d], hi[d] = int(leaf["y0_q20"]), int(leaf["y1_q20"])
    return lo, hi


def verify_leaf_exact(
    bundle: PlantCertBundle,
    leaf: Dict[str, Any],
    *,
    mode: str = "crown",
    check_forward_invariance: bool = True,
) -> Dict[str, Any]:
    """Exact deterministic Q4.11/Q20 integer replay of a single BaB leaf box.

    When `check_forward_invariance=True` (the default and mandatory production check),
    every `"safe"` and `"ball"` leaf proves:
      - CLF contraction / trap-ball energy invariance,
      - CBF safety (`h(x') >= (1-gamma) h(x) + eta_cbf`, and `h(x), h(x') >= eta_cbf` on `"ball"`),
      - phase-slice containment `q'_0, v'_0 in [SLICE_LO_Q20, SLICE_HI_Q20]`, and
      - per-DOF 2x2 transverse-ellipsoid forward invariance `V_k(q'_k, v'_k) <= tau_trans - eta_trans`.
    """
    plant = bundle.plant
    dim = plant.dim
    d = plant.act_dim
    status = str(leaf["status"])

    lo, hi = leaf_box_lo_hi(bundle, leaf)
    xc = [ediv_floor(lo[i] + hi[i], 2) for i in range(dim)]
    rad = [max(xc[i] - lo[i], hi[i] - xc[i]) for i in range(dim)]

    v_quad_lo, v_quad_hi = block2x2_quad_box_bounds_q20(
        lo, hi, d, bundle.p_qq_q20, bundle.p_qv_q20, bundle.p_vv_q20
    )
    _, _, _, cbf_lo_l, cbf_hi_l, _ = crown_mlp_affine_bounds(bundle.cbf_res, lo, hi)
    cbf_lo, cbf_hi = cbf_lo_l[0], cbf_hi_l[0]
    h_lo = bundle.r_safe_sq_q20 - v_quad_hi + cbf_lo
    h_hi = bundle.r_safe_sq_q20 - v_quad_lo + cbf_hi

    if status == "unsafe":
        ok = h_hi <= -bundle.eta_cbf_q20
        return {
            "ok": ok,
            "status": status,
            "h_hi_q20": h_hi,
            "dv_ub_q20": None,
            "dh_lb_q20": None,
            "slice_in_region": True,
            "trans_tube_ok": True,
            "next_state_in_region": True,
            "worst_trans_vnext_q3": 0,
            "worst_trans_k": -1,
            "mean_u_gap": 0.0,
        }

    c_next, j_mat, e_next, diag = closed_loop_step_enclosure(plant, bundle.ctrl, lo, hi, mode=mode)

    next_lo = [0] * dim
    next_hi = [0] * dim
    for m in range(dim):
        s_rad = sum(iabs(j_mat[m][i]) * rad[i] for i in range(dim))
        r_tot = ediv_ceil(s_rad, Q_SCALE) + e_next[m]
        next_lo[m] = c_next[m] - r_tot
        next_hi[m] = c_next[m] + r_tot

    slice_in_region = (
        SLICE_LO_Q20 <= next_lo[0]
        and next_hi[0] <= SLICE_HI_Q20
        and SLICE_LO_Q20 <= next_lo[d]
        and next_hi[d] <= SLICE_HI_Q20
    )
    trans_tube_ok, worst_trans_vnext_q3, worst_trans_k = check_transverse_tube_invariance_q3(
        plant,
        c_next,
        j_mat,
        e_next,
        rad,
        bundle.p_qq_q20,
        bundle.p_qv_q20,
        bundle.p_vv_q20,
        bundle.tau_trans_q20,
        bundle.rho_trans_q20,
        bundle.eta_trans_q3,
    )
    in_region = slice_in_region and trans_tube_ok

    _, _, _, clf_x_lo_l, clf_x_hi_l, _ = crown_mlp_affine_bounds(bundle.clf_res, lo, hi)
    _, _, _, clf_n_lo_l, clf_n_hi_l, _ = crown_mlp_affine_bounds(bundle.clf_res, next_lo, next_hi)
    clf_res_diff_ub = clf_n_hi_l[0] - ediv_floor(bundle.rho_q20 * clf_x_lo_l[0], Q_SCALE)

    _, _, _, cbf_n_lo_l, cbf_n_hi_l, _ = crown_mlp_affine_bounds(bundle.cbf_res, next_lo, next_hi)
    one_minus_gamma = Q_SCALE - bundle.gamma_cbf_q20

    dv_quad_ub, dv_cbf_quad_ub, v_next_quad_ub = correlated_quad_diff_pair_q20(
        xc, rad, c_next, j_mat, e_next, d,
        bundle.p_qq_q20, bundle.p_qv_q20, bundle.p_vv_q20,
        bundle.rho_q20, one_minus_gamma,
    )
    dv_total_ub = dv_quad_ub + clf_res_diff_ub
    cbf_res_term_lb = cbf_n_lo_l[0] - ediv_ceil(one_minus_gamma * cbf_hi, Q_SCALE)
    dh_lb = ediv_floor(bundle.gamma_cbf_q20 * bundle.r_safe_sq_q20, Q_SCALE) - dv_cbf_quad_ub + cbf_res_term_lb

    if status == "ball":
        v_total_hi = v_quad_hi + clf_x_hi_l[0]
        v_next_total_ub = v_next_quad_ub + clf_n_hi_l[0]
        h_next_lo = bundle.r_safe_sq_q20 - v_next_quad_ub + cbf_n_lo_l[0]
        clfcbf_ok = (
            (v_total_hi <= bundle.v_ball_max_q20)
            and (v_next_total_ub <= bundle.v_ball_max_q20)
            and (h_lo >= bundle.eta_cbf_q20)
            and (h_next_lo >= bundle.eta_cbf_q20)
        )
        ok = clfcbf_ok
        if check_forward_invariance:
            if not slice_in_region:
                ok = False
            if not trans_tube_ok:
                ok = False
        return {
            "ok": ok,
            "clfcbf_only_ok": clfcbf_ok,
            "status": status,
            "h_lo_q20": h_lo,
            "h_next_lo_q20": h_next_lo,
            "v_next_ub_q20": v_next_total_ub,
            "slice_in_region": slice_in_region,
            "trans_tube_ok": trans_tube_ok,
            "next_state_in_region": in_region,
            "worst_trans_vnext_q3": worst_trans_vnext_q3,
            "worst_trans_k": worst_trans_k,
            "dv_ub_q20": dv_total_ub,
            "dh_lb_q20": dh_lb,
            "mean_u_gap": diag["mean_u_gap"],
        }

    clfcbf_ok = (dv_total_ub <= -bundle.eta_clf_q20) and (dh_lb >= bundle.eta_cbf_q20)
    ok = clfcbf_ok
    if check_forward_invariance:
        if not slice_in_region:
            ok = False
        if not trans_tube_ok:
            ok = False
    return {
        "ok": ok,
        "clfcbf_only_ok": clfcbf_ok,
        "status": status,
        "dv_ub_q20": dv_total_ub,
        "dh_lb_q20": dh_lb,
        "h_lo_q20": h_lo,
        "slice_in_region": slice_in_region,
        "trans_tube_ok": trans_tube_ok,
        "next_state_in_region": in_region,
        "worst_trans_vnext_q3": worst_trans_vnext_q3,
        "worst_trans_k": worst_trans_k,
        "mean_u_gap": diag["mean_u_gap"],
    }


def check_partition_completeness(
    leaves: Sequence[Dict[str, Any]],
    root_x0: int = SLICE_LO_Q20,
    root_x1: int = SLICE_HI_Q20,
    root_y0: int = SLICE_LO_Q20,
    root_y1: int = SLICE_HI_Q20,
) -> Tuple[bool, str]:
    """Exact integer verification that leaves partition [root_x0, root_x1] x [root_y0, root_y1] with 0 gaps & 0 overlaps."""
    if not leaves:
        return False, "empty_leaf_set"
    rects: List[Tuple[int, int, int, int]] = []
    area_sum = 0
    for lf in leaves:
        x0, x1 = int(lf["x0_q20"]), int(lf["x1_q20"])
        y0, y1 = int(lf["y0_q20"]), int(lf["y1_q20"])
        if not (root_x0 <= x0 < x1 <= root_x1 and root_y0 <= y0 < y1 <= root_y1):
            return False, f"leaf_out_of_root_bounds:({x0},{x1},{y0},{y1})"
        area_sum += (x1 - x0) * (y1 - y0)
        rects.append((x0, x1, y0, y1))

    root_area = (root_x1 - root_x0) * (root_y1 - root_y0)
    if area_sum != root_area:
        return False, f"area_mismatch:{area_sum}!={root_area}"

    n = len(rects)
    for i in range(n):
        ax0, ax1, ay0, ay1 = rects[i]
        for j in range(i + 1, n):
            bx0, bx1, by0, by1 = rects[j]
            if ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1:
                return False, f"overlap_leaves:{i},{j}"
    return True, f"exact_partition_{n}_leaves"


def build_mutant_tube_escape_ctrl(plant: PlantConfig, ctrl: Q411Mlp2) -> Q411Mlp2:
    """Build `mutant_tube_escape`: remove transverse coupling feedforward on `k = plant.cpl_shift`.

    Leaves DOF 0 completely untouched so the legacy 1-step CLF/CBF-only check still passes on
    outer safe leaves while transverse DOF `k = plant.cpl_shift` escapes the certified tube.
    """
    k_c = plant.cpl_shift
    w1_rows = [list(r) for r in ctrl.w1]
    if 2 * k_c + 1 < ctrl.hid_dim:
        w1_rows[2 * k_c][0] = 0
        w1_rows[2 * k_c + 1][0] = 0
    return Q411Mlp2(
        ctrl.in_dim,
        ctrl.hid_dim,
        ctrl.out_dim,
        tuple(tuple(r) for r in w1_rows),
        ctrl.b1,
        ctrl.w2,
        ctrl.b2,
    )


def audit_five_tamper_mutants(
    bundle: PlantCertBundle,
    tightest_safe_idx: int,
    unsafe_idx: int,
    worst_trans_idx: int,
    outer_safe_idx: int,
) -> Dict[str, Any]:
    """Run all 5 mandatory adversarial tamper mutants strictly at the pre-registered margins."""
    unsafe_leaf = bundle.leaves[unsafe_idx]
    k_c = bundle.plant.cpl_shift

    # Candidate safe/ball witness leaves (deduplicated, ordered by highest leverage)
    cand_leaf_indices: List[int] = []
    for idx_c in (worst_trans_idx, outer_safe_idx, tightest_safe_idx):
        if 0 <= idx_c < len(bundle.leaves) and bundle.leaves[idx_c]["status"] in ("safe", "ball"):
            if idx_c not in cand_leaf_indices:
                cand_leaf_indices.append(idx_c)

    # Mutant 1: Controller bias tamper (try exact 1-LSB first across candidate leaves & b2/b1; honest fallback if >1 LSB)
    m1_kind = "b2"
    m1_idx = k_c
    m1_sign = +1
    m1_lsb = 1
    m1_leaf_idx = cand_leaf_indices[0]
    m1_killed = False
    m1_1lsb_killed = False
    m1_dv = None
    for lsb in (1, 2, 4, 8):
        for leaf_idx in cand_leaf_indices:
            lf = bundle.leaves[leaf_idx]
            for b2_i in [k_c, 0] + [i for i in range(bundle.ctrl.out_dim) if i not in (k_c, 0)]:
                for sgn in (+1, -1):
                    b2_t = list(bundle.ctrl.b2)
                    b2_t[b2_i] += sgn * lsb * Q_WEIGHT_STEP
                    m1_c = PlantCertBundle(
                        **{
                            **bundle.__dict__,
                            "ctrl": Q411Mlp2(
                                bundle.ctrl.in_dim, bundle.ctrl.hid_dim, bundle.ctrl.out_dim,
                                bundle.ctrl.w1, bundle.ctrl.b1, bundle.ctrl.w2, tuple(b2_t),
                            ),
                        }
                    )
                    r1_c = verify_leaf_exact(m1_c, lf, mode="crown")
                    if not r1_c["ok"]:
                        m1_killed = True
                        m1_1lsb_killed = (lsb == 1)
                        m1_kind = "b2"
                        m1_idx = b2_i
                        m1_sign = sgn
                        m1_lsb = lsb
                        m1_leaf_idx = leaf_idx
                        m1_dv = r1_c["dv_ub_q20"]
                        break
                if m1_killed:
                    break
            if m1_killed:
                break
        if m1_killed:
            break

    # Mutant 2: Controller weight tamper (try exact 1-LSB first across w1/w2 on candidate leaves)
    m2_kind = "w1"
    m2_coord: Tuple[int, int, int] = (2 * k_c, 0, -1)
    m2_lsb = 1
    m2_leaf_idx = cand_leaf_indices[0]
    m2_killed = False
    m2_1lsb_killed = False
    m2_dv = None
    w1_rows = [list(r) for r in bundle.ctrl.w1]
    w2_rows = [list(r) for r in bundle.ctrl.w2]
    priority_w1 = [
        (2 * k_c, 0), (2 * k_c + 1, 0),
        (0, 0), (0, bundle.plant.act_dim), (1, 0), (1, bundle.plant.act_dim),
    ]
    priority_w2 = [
        (k_c, 2 * k_c), (k_c, 2 * k_c + 1), (0, 0), (0, 1),
    ]
    for lsb in (1, 2, 4, 8):
        for leaf_idx in cand_leaf_indices:
            lf = bundle.leaves[leaf_idx]
            for r_i, c_i in priority_w1:
                if r_i >= bundle.ctrl.hid_dim or c_i >= bundle.ctrl.in_dim:
                    continue
                for sgn in (-1, +1):
                    w1_rows[r_i][c_i] += sgn * lsb * Q_WEIGHT_STEP
                    m2_c = PlantCertBundle(
                        **{
                            **bundle.__dict__,
                            "ctrl": Q411Mlp2(
                                bundle.ctrl.in_dim, bundle.ctrl.hid_dim, bundle.ctrl.out_dim,
                                tuple(tuple(r) for r in w1_rows), bundle.ctrl.b1, bundle.ctrl.w2, bundle.ctrl.b2,
                            ),
                        }
                    )
                    r2_c = verify_leaf_exact(m2_c, lf, mode="crown")
                    w1_rows[r_i][c_i] -= sgn * lsb * Q_WEIGHT_STEP
                    if not r2_c["ok"]:
                        m2_killed = True
                        m2_1lsb_killed = (lsb == 1)
                        m2_kind = "w1"
                        m2_coord = (r_i, c_i, sgn)
                        m2_lsb = lsb
                        m2_leaf_idx = leaf_idx
                        m2_dv = r2_c["dv_ub_q20"]
                        break
                if m2_killed:
                    break
            if m2_killed:
                break
            for r_i, c_i in priority_w2:
                if r_i >= bundle.ctrl.out_dim or c_i >= bundle.ctrl.hid_dim:
                    continue
                for sgn in (+1, -1):
                    w2_rows[r_i][c_i] += sgn * lsb * Q_WEIGHT_STEP
                    m2_c = PlantCertBundle(
                        **{
                            **bundle.__dict__,
                            "ctrl": Q411Mlp2(
                                bundle.ctrl.in_dim, bundle.ctrl.hid_dim, bundle.ctrl.out_dim,
                                bundle.ctrl.w1, bundle.ctrl.b1, tuple(tuple(r) for r in w2_rows), bundle.ctrl.b2,
                            ),
                        }
                    )
                    r2_c = verify_leaf_exact(m2_c, lf, mode="crown")
                    w2_rows[r_i][c_i] -= sgn * lsb * Q_WEIGHT_STEP
                    if not r2_c["ok"]:
                        m2_killed = True
                        m2_1lsb_killed = (lsb == 1)
                        m2_kind = "w2"
                        m2_coord = (r_i, c_i, sgn)
                        m2_lsb = lsb
                        m2_leaf_idx = leaf_idx
                        m2_dv = r2_c["dv_ub_q20"]
                        break
                if m2_killed:
                    break
            if m2_killed:
                break
        if m2_killed:
            break

    # Mutant 3: Dead-stick passive u = 0 controller (MUST fail on open-loop unstable plant!)
    zero_ctrl = Q411Mlp2(
        bundle.ctrl.in_dim,
        bundle.ctrl.hid_dim,
        bundle.ctrl.out_dim,
        tuple(tuple(0 for _ in range(bundle.ctrl.in_dim)) for _ in range(bundle.ctrl.hid_dim)),
        tuple(0 for _ in range(bundle.ctrl.hid_dim)),
        tuple(tuple(0 for _ in range(bundle.ctrl.hid_dim)) for _ in range(bundle.ctrl.out_dim)),
        tuple(0 for _ in range(bundle.ctrl.out_dim)),
    )
    m3_bundle = PlantCertBundle(**{**bundle.__dict__, "ctrl": zero_ctrl})
    pos_quad_idx = tightest_safe_idx
    for idx_q, lf_q in enumerate(bundle.leaves):
        if lf_q["status"] == "safe" and (int(lf_q["x0_q20"]) + int(lf_q["x1_q20"]) > 0) and (int(lf_q["y0_q20"]) + int(lf_q["y1_q20"]) > 0):
            pos_quad_idx = idx_q
            break
    r3 = verify_leaf_exact(m3_bundle, bundle.leaves[pos_quad_idx], mode="crown")
    m3_killed = not r3["ok"]

    # Mutant 4: Unsafe exterior barrier breach (forging unsafe leaf as "ball")
    forged_unsafe_as_ball = dict(unsafe_leaf, status="ball")
    r4 = verify_leaf_exact(bundle, forged_unsafe_as_ball, mode="crown")
    m4_killed = not r4["ok"]

    # Mutant 5: `mutant_tube_escape` — passes legacy 1-step CLF/CBF-only check, killed by transverse-tube guard!
    m5_ctrl = build_mutant_tube_escape_ctrl(bundle.plant, bundle.ctrl)
    m5_bundle = PlantCertBundle(**{**bundle.__dict__, "ctrl": m5_ctrl})
    m5_leaf_idx = outer_safe_idx
    m5_killed = False
    m5_passes_clfcbf_only = False
    m5_worst_trans_q3 = 0
    # Prefer a safe leaf where legacy CLF/CBF-only passes AND full transverse-tube check kills!
    safe_by_q0 = sorted(
        (idx_s for idx_s, lf_s in enumerate(bundle.leaves) if lf_s["status"] == "safe"),
        key=lambda i: abs(int(bundle.leaves[i]["x0_q20"]) + int(bundle.leaves[i]["x1_q20"])),
        reverse=True,
    )
    for idx_s in safe_by_q0:
        lf_s = bundle.leaves[idx_s]
        r5_full = verify_leaf_exact(m5_bundle, lf_s, mode="crown", check_forward_invariance=True)
        r5_old = verify_leaf_exact(m5_bundle, lf_s, mode="crown", check_forward_invariance=False)
        if (not r5_full["ok"]) and (not r5_full["trans_tube_ok"]) and r5_old["ok"]:
            m5_leaf_idx = idx_s
            m5_killed = True
            m5_passes_clfcbf_only = True
            m5_worst_trans_q3 = int(r5_full["worst_trans_vnext_q3"])
            break
    if not m5_killed and safe_by_q0:
        r5_full = verify_leaf_exact(m5_bundle, bundle.leaves[safe_by_q0[0]], mode="crown", check_forward_invariance=True)
        r5_old = verify_leaf_exact(m5_bundle, bundle.leaves[safe_by_q0[0]], mode="crown", check_forward_invariance=False)
        m5_leaf_idx = safe_by_q0[0]
        m5_killed = not r5_full["ok"]
        m5_passes_clfcbf_only = bool(r5_old["ok"])
        m5_worst_trans_q3 = int(r5_full["worst_trans_vnext_q3"])

    killed = int(m1_killed) + int(m2_killed) + int(m3_killed) + int(m4_killed) + int(m5_killed)
    return {
        "ok": killed == 5 and m5_killed,
        "killed": killed,
        "total": 5,
        "evaluated_at_preregistered_margin": True,
        "m1_1lsb_ctrl_bias_killed": m1_1lsb_killed,
        "m1_killed": m1_killed,
        "m1_lsb": m1_lsb,
        "m1_kind": m1_kind,
        "m1_idx": m1_idx,
        "m1_sign": m1_sign,
        "m1_leaf_idx": m1_leaf_idx,
        "m1_dv_ub_q20": m1_dv,
        "m2_1lsb_ctrl_weight_killed": m2_1lsb_killed,
        "m2_killed": m2_killed,
        "m2_lsb": m2_lsb,
        "m2_kind": m2_kind,
        "m2_coord": list(m2_coord),
        "m2_leaf_idx": m2_leaf_idx,
        "m2_dv_ub_q20": m2_dv,
        "m3_deadstick_u0_killed": m3_killed,
        "m3_pos_quad_idx": pos_quad_idx,
        "m3_dv_ub_q20": r3["dv_ub_q20"],
        "m4_unsafe_barrier_breach_killed": m4_killed,
        "m4_h_lo_q20": r4.get("h_lo_q20"),
        "m5_tube_escape_killed": m5_killed,
        "m5_tube_escape_passes_clfcbf_only": m5_passes_clfcbf_only,
        "m5_leaf_idx": m5_leaf_idx,
        "m5_worst_trans_vnext_q3": m5_worst_trans_q3,
    }


def verify_plant_bundle_end_to_end(bundle: PlantCertBundle) -> Dict[str, Any]:
    """Full host-side exact Q4.11 integer replay with pre-registered margins, forward invariance, and 5/5 mutants."""
    prereg_ok, prereg_msg = check_preregistered_contract(bundle)
    spd_ok = (
        bundle.p_qq_q20 > 0
        and bundle.p_vv_q20 > 0
        and (bundle.p_qq_q20 * bundle.p_vv_q20 - bundle.p_qv_q20 * bundle.p_qv_q20) > 0
        and is_q411_q20(bundle.p_qq_q20)
        and is_q411_q20(bundle.p_qv_q20)
        and is_q411_q20(bundle.p_vv_q20)
    )
    ctrl_ok = bundle.ctrl.is_valid_q411()
    clf_ok = bundle.clf_res.is_valid_q411(nonneg_w2=True, zero_bias=True)
    cbf_ok = bundle.cbf_res.is_valid_q411()
    part_ok, part_msg = check_partition_completeness(bundle.leaves)

    crown_fail = 0
    ibp_safe_pass = 0
    ibp_clfcbf_only_pass = 0
    next_in_region = 0
    trans_tube_passed = 0
    slice_in_region_passed = 0
    safe_count = 0
    unsafe_count = 0
    ball_count = 0
    tightest_safe_idx = -1
    tightest_dv = -10**30
    tightest_dh = 10**30
    tightest_unsafe_idx = -1
    tightest_unsafe_h = -10**30
    ball_idx = -1
    worst_trans_idx = -1
    worst_trans_vnext_q3 = -1
    outer_safe_idx = -1
    max_abs_q0_sum = -1
    crown_ugaps: List[float] = []
    ibp_ugaps: List[float] = []

    for idx, leaf in enumerate(bundle.leaves):
        res_c = verify_leaf_exact(bundle, leaf, mode="crown", check_forward_invariance=True)
        if not res_c["ok"]:
            crown_fail += 1
        st = leaf["status"]
        if st in ("safe", "ball"):
            next_in_region += int(bool(res_c.get("next_state_in_region")))
            trans_tube_passed += int(bool(res_c.get("trans_tube_ok")))
            slice_in_region_passed += int(bool(res_c.get("slice_in_region")))
            wt = int(res_c.get("worst_trans_vnext_q3", 0))
            if wt > worst_trans_vnext_q3:
                worst_trans_vnext_q3 = wt
                worst_trans_idx = idx
        if st == "safe":
            safe_count += 1
            crown_ugaps.append(res_c["mean_u_gap"])
            if res_c["dv_ub_q20"] is not None and res_c["dv_ub_q20"] > tightest_dv:
                tightest_dv = res_c["dv_ub_q20"]
                tightest_safe_idx = idx
            if res_c["dh_lb_q20"] is not None and res_c["dh_lb_q20"] < tightest_dh:
                tightest_dh = res_c["dh_lb_q20"]
            q0_abs = abs(int(leaf["x0_q20"]) + int(leaf["x1_q20"]))
            if q0_abs > max_abs_q0_sum:
                max_abs_q0_sum = q0_abs
                outer_safe_idx = idx
            res_i = verify_leaf_exact(bundle, leaf, mode="ibp", check_forward_invariance=True)
            ibp_ugaps.append(res_i["mean_u_gap"])
            if res_i["ok"]:
                ibp_safe_pass += 1
            if res_i.get("clfcbf_only_ok"):
                ibp_clfcbf_only_pass += 1
        elif st == "unsafe":
            unsafe_count += 1
            if res_c["h_hi_q20"] is not None and res_c["h_hi_q20"] > tightest_unsafe_h:
                tightest_unsafe_h = res_c["h_hi_q20"]
                tightest_unsafe_idx = idx
        elif st == "ball":
            ball_count += 1
            if ball_idx < 0:
                ball_idx = idx

    if tightest_safe_idx < 0 or tightest_unsafe_idx < 0:
        mutants = {"ok": False, "killed": 0, "total": 5, "m5_tube_escape_killed": False}
    else:
        mutants = audit_five_tamper_mutants(
            bundle, tightest_safe_idx, tightest_unsafe_idx, worst_trans_idx, outer_safe_idx
        )

    active_leaves = safe_count + ball_count
    forward_invariance_ok = (
        prereg_ok
        and part_ok
        and active_leaves > 0
        and (next_in_region == active_leaves)
        and (trans_tube_passed == active_leaves)
        and (slice_in_region_passed == active_leaves)
        and (crown_fail == 0)
    )
    mean_crown_ugap = sum(crown_ugaps) / max(1, len(crown_ugaps))
    mean_ibp_ugap = sum(ibp_ugaps) / max(1, len(ibp_ugaps))
    ibp_safe_pct = 100.0 * ibp_safe_pass / max(1, safe_count)
    ibp_clfcbf_pct = 100.0 * ibp_clfcbf_only_pass / max(1, safe_count)

    all_ok = (
        prereg_ok
        and spd_ok
        and ctrl_ok
        and clf_ok
        and cbf_ok
        and part_ok
        and forward_invariance_ok
        and (crown_fail == 0)
        and mutants["ok"]
    )

    return {
        "ok": all_ok,
        "plant": bundle.plant.name,
        "label": bundle.plant.label,
        "dim": bundle.plant.dim,
        "act_dim": bundle.plant.act_dim,
        "hid_dim": bundle.ctrl.hid_dim,
        "spec_sha256": bundle.spec_sha256(),
        "preregistered_contract_ok": prereg_ok,
        "preregistered_contract_detail": prereg_msg,
        "preregistered_eta_clf_q20": PREREGISTERED_ETA_CLF_Q20,
        "preregistered_eta_cbf_q20": PREREGISTERED_ETA_CBF_Q20,
        "preregistered_tau_trans_q20": PREREGISTERED_TAU_TRANS_Q20,
        "preregistered_rho_trans_q20": PREREGISTERED_RHO_TRANS_Q20,
        "spd_ok": spd_ok,
        "ctrl_q411_ok": ctrl_ok,
        "clf_q411_ok": clf_ok,
        "cbf_q411_ok": cbf_ok,
        "partition_ok": part_ok,
        "partition_detail": part_msg,
        "leaves_total": len(bundle.leaves),
        "leaves_safe": safe_count,
        "leaves_unsafe": unsafe_count,
        "leaves_ball": ball_count,
        "crown_failures": crown_fail,
        "crown_certified_pct": 100.0 * (len(bundle.leaves) - crown_fail) / max(1, len(bundle.leaves)),
        "crown_mean_ugap": round(mean_crown_ugap, 6),
        "ibp_safe_passed": ibp_safe_pass,
        "ibp_safe_pct": round(ibp_safe_pct, 2),
        "ibp_safe_pct_at_search_margin": round(ibp_safe_pct, 2),
        "ibp_clfcbf_only_pct_at_preregistered_margin": round(ibp_clfcbf_pct, 2),
        "ibp_mean_ugap": round(mean_ibp_ugap, 6),
        "crown_vs_ibp_ugap_ratio": round(mean_ibp_ugap / max(1e-6, mean_crown_ugap), 2),
        "tightest_safe_idx": tightest_safe_idx,
        "tightest_dv_ub_q20": tightest_dv,
        "tightest_dh_lb_q20": tightest_dh,
        "tightest_unsafe_idx": tightest_unsafe_idx,
        "tightest_unsafe_h_q20": tightest_unsafe_h,
        "ball_idx": ball_idx,
        "worst_trans_idx": worst_trans_idx,
        "worst_trans_ratio": round(worst_trans_vnext_q3 / (bundle.tau_trans_q20 * Q2), 4) if worst_trans_vnext_q3 >= 0 else None,
        "outer_safe_idx": outer_safe_idx,
        "leaves_next_state_in_region": next_in_region,
        "leaves_trans_tube_ok": trans_tube_passed,
        "leaves_slice_in_region": slice_in_region_passed,
        "forward_invariance_checked": forward_invariance_ok,
        "mutants": mutants,
        "mutants_killed_at_search_margin": mutants["killed"],
        "mutants_killed_at_preregistered_margin": mutants["killed"],
    }


# ---------------------------------------------------------------------------
# Sharded 100%-Leaf Pure CIC_0 Lean v4.37.0 Emitter (Zero Typeclass Overhead)
# ---------------------------------------------------------------------------

def _li(n: int) -> str:
    return f"({n} : Int)" if n < 0 else str(n)


def _larr(vals: Sequence[int]) -> str:
    return "[" + ", ".join(_li(v) for v in vals) + "]"


def _lmat(mat: Sequence[Sequence[int]]) -> str:
    return "[" + ", ".join(_larr(r) for r in mat) + "]"


def _lf_lit(lf: Mapping[str, Any]) -> str:
    kind_map = {"ball": 0, "safe": 1, "unsafe": 2}
    return (
        f"⟨{_li(int(lf['x0_q20']))}, {_li(int(lf['x1_q20']))}, "
        f"{_li(int(lf['y0_q20']))}, {_li(int(lf['y1_q20']))}, {kind_map[str(lf['status'])]}⟩"
    )


def emit_wave3_core_lean() -> str:
    """Emit shared pure-CIC_0 (`import Init`) verifier core using direct `Int` ops (zero typeclass overhead)."""
    return "\n".join([
        "import Init",
        "",
        "/-! Wave 3 Neural Control Core — Pure CIC_0 Q4.11 CROWN, transverse-tube forward invariance, and partition checker. -/",
        "",
        "namespace Wave3KernelReplay",
        "",
        "set_option maxRecDepth 65536",
        "set_option maxHeartbeats 16000000",
        "",
        f"def qScale : Int := {Q_SCALE}",
        f"def qScaleNat : Nat := {Q_SCALE}",
        f"def qWeightStep : Int := {Q_WEIGHT_STEP}",
        f"def qWeightStepNat : Nat := {Q_WEIGHT_STEP}",
        f"def q2 : Int := {Q2}",
        f"def q3 : Int := {Q3}",
        f"def q2Nat : Nat := {Q2}",
        f"def q3Nat : Nat := {Q3}",
        "def q4Nat : Nat := Nat.mul q2Nat q2Nat",
        "def q6Nat : Nat := Nat.mul q3Nat q3Nat",
        f"def dtQ20 : Int := {DT_Q20}",
        f"def uClipQ20 : Int := {U_CLIP_Q20}",
        f"def sliceLoQ20 : Int := ({SLICE_LO_Q20} : Int)",
        f"def sliceHiQ20 : Int := {SLICE_HI_Q20}",
        f"def transRadMaxQ20 : Int := {TRANS_RAD_Q20}",
        f"def preregRhoQ20 : Int := {PREREGISTERED_RHO_Q20}",
        f"def preregGammaCbfQ20 : Int := {PREREGISTERED_GAMMA_CBF_Q20}",
        f"def preregEtaClfQ20 : Int := {PREREGISTERED_ETA_CLF_Q20}",
        f"def preregEtaCbfQ20 : Int := {PREREGISTERED_ETA_CBF_Q20}",
        f"def preregRhoTransQ20 : Int := {PREREGISTERED_RHO_TRANS_Q20}",
        f"def preregTauTransQ20 : Int := {PREREGISTERED_TAU_TRANS_Q20}",
        f"def preregEtaTransQ3 : Int := {PREREGISTERED_ETA_TRANS_Q3}",
        "",
        "def zNeg : Int → Int",
        "  | Int.ofNat 0 => Int.ofNat 0",
        "  | Int.ofNat (n + 1) => Int.negSucc n",
        "  | Int.negSucc n => Int.ofNat (n + 1)",
        "",
        "def zSubNat (m n : Nat) : Int :=",
        "  match Nat.ble n m with",
        "  | true => Int.ofNat (Nat.sub m n)",
        "  | false => Int.negSucc (Nat.sub (Nat.sub n m) 1)",
        "",
        "def zAdd (a b : Int) : Int :=",
        "  match a with",
        "  | Int.ofNat 0 => b",
        "  | Int.ofNat m =>",
        "    match b with",
        "    | Int.ofNat 0 => a",
        "    | Int.ofNat n => Int.ofNat (Nat.add m n)",
        "    | Int.negSucc n => zSubNat m (Nat.add n 1)",
        "  | Int.negSucc m =>",
        "    match b with",
        "    | Int.ofNat 0 => a",
        "    | Int.ofNat n => zSubNat n (Nat.add m 1)",
        "    | Int.negSucc n => Int.negSucc (Nat.add (Nat.add m n) 1)",
        "",
        "def zSub (a b : Int) : Int := zAdd a (zNeg b)",
        "",
        "def zMul (a b : Int) : Int :=",
        "  match a with",
        "  | Int.ofNat 0 => Int.ofNat 0",
        "  | Int.ofNat m =>",
        "    match b with",
        "    | Int.ofNat 0 => Int.ofNat 0",
        "    | Int.ofNat n => Int.ofNat (Nat.mul m n)",
        "    | Int.negSucc n => Int.negSucc (Nat.sub (Nat.mul m (Nat.add n 1)) 1)",
        "  | Int.negSucc m =>",
        "    match b with",
        "    | Int.ofNat 0 => Int.ofNat 0",
        "    | Int.ofNat n => Int.negSucc (Nat.sub (Nat.mul (Nat.add m 1) n) 1)",
        "    | Int.negSucc n => Int.ofNat (Nat.mul (Nat.add m 1) (Nat.add n 1))",
        "",
        "def zIsZero : Int → Bool",
        "  | Int.ofNat 0 => true",
        "  | Int.ofNat (_ + 1) => false",
        "  | Int.negSucc _ => false",
        "",
        "def zEq (a b : Int) : Bool :=",
        "  match a with",
        "  | Int.ofNat m =>",
        "    match b with",
        "    | Int.ofNat n => Nat.beq m n",
        "    | Int.negSucc _ => false",
        "  | Int.negSucc m =>",
        "    match b with",
        "    | Int.ofNat _ => false",
        "    | Int.negSucc n => Nat.beq m n",
        "",
        "def zLe (a b : Int) : Bool :=",
        "  match a with",
        "  | Int.ofNat m =>",
        "    match b with",
        "    | Int.ofNat n => Nat.ble m n",
        "    | Int.negSucc _ => false",
        "  | Int.negSucc m =>",
        "    match b with",
        "    | Int.ofNat _ => true",
        "    | Int.negSucc n => Nat.ble n m",
        "",
        "def zLt (a b : Int) : Bool :=",
        "  match a with",
        "  | Int.ofNat m =>",
        "    match b with",
        "    | Int.ofNat n => Nat.ble (Nat.add m 1) n",
        "    | Int.negSucc _ => false",
        "  | Int.negSucc m =>",
        "    match b with",
        "    | Int.ofNat _ => true",
        "    | Int.negSucc n => Nat.ble (Nat.add n 1) m",
        "",
        "def zAbs : Int → Int",
        "  | Int.ofNat n => Int.ofNat n",
        "  | Int.negSucc n => Int.ofNat (Nat.add n 1)",
        "",
        "def bcond {α : Type} (c : Bool) (t f : α) : α :=",
        "  match c with | true => t | false => f",
        "",
        "def zMax (a b : Int) : Int := bcond (zLe a b) b a",
        "def zMin (a b : Int) : Int := bcond (zLe a b) a b",
        "",
        "def zDivFloor (a : Int) (s : Nat) : Int :=",
        "  match a with",
        "  | Int.ofNat n => Int.ofNat (Nat.div n s)",
        "  | Int.negSucc n => Int.negSucc (Nat.div n s)",
        "",
        "def zDivCeil (a : Int) (s : Nat) : Int :=",
        "  zDivFloor (zAdd a (Int.ofNat (Nat.sub s 1))) s",
        "",
        "def zModZero (a : Int) (s : Nat) : Bool :=",
        "  match a with",
        "  | Int.ofNat n => Nat.beq (Nat.mod n s) 0",
        "  | Int.negSucc n => Nat.beq (Nat.mod (Nat.add n 1) s) 0",
        "",
        "def isQ411 (w : Int) : Bool :=",
        "  zModZero w qWeightStepNat && zLe (zNeg (zMul 32768 qWeightStep)) w && zLe w (zMul 32767 qWeightStep)",
        "",
        "def listMap {α β : Type} (f : α → β) : List α → List β",
        "  | [] => []",
        "  | x :: xs => f x :: listMap f xs",
        "",
        "def listAppend {α : Type} : List α → List α → List α",
        "  | [], ys => ys",
        "  | x :: xs, ys => x :: listAppend xs ys",
        "",
        "def flattenShards {α : Type} : List (List α) → List α",
        "  | [] => []",
        "  | s :: rest => listAppend s (flattenShards rest)",
        "",
        "def listAll {α : Type} (p : α → Bool) : List α → Bool",
        "  | [] => true",
        "  | x :: xs => match p x with | true => listAll p xs | false => false",
        "",
        "theorem listAll_cons_step {α : Type} (p : α → Bool) (xs : List α) (hxs : listAll p xs = true) :",
        "    ∀ (b : Bool), b = true → (match b with | true => listAll p xs | false => false) = true",
        "  | true, _ => hxs",
        "  | false, hf => Bool.noConfusion hf",
        "",
        "theorem listAll_cons {α : Type} (p : α → Bool) (x : α) (xs : List α) (hx : p x = true) (hxs : listAll p xs = true) :",
        "    listAll p (x :: xs) = true := listAll_cons_step p xs hxs (p x) hx",
        "",
        "theorem listAll_append_step {α : Type} (p : α → Bool) (xs ys : List α) (ih : listAll p xs = true → listAll p (listAppend xs ys) = true) :",
        "    ∀ (b : Bool), (match b with | true => listAll p xs | false => false) = true →",
        "    (match b with | true => listAll p (listAppend xs ys) | false => false) = true",
        "  | true, hxs => ih hxs",
        "  | false, hf => Bool.noConfusion hf",
        "",
        "theorem listAll_append {α : Type} (p : α → Bool) :",
        "    ∀ (xs ys : List α), listAll p xs = true → listAll p ys = true → listAll p (listAppend xs ys) = true",
        "  | [], _, _, hy => hy",
        "  | x :: xs, ys, hxy, hy => listAll_append_step p xs ys (fun hxs => listAll_append p xs ys hxs hy) (p x) hxy",
        "",
        "def listLenAcc {α : Type} : List α → Nat → Nat",
        "  | [], acc => acc",
        "  | _ :: xs, acc => listLenAcc xs (Nat.add acc 1)",
        "",
        "def listLen {α : Type} (xs : List α) : Nat := listLenAcc xs 0",
        "",
        "def listGetI : List Int → Nat → Int",
        "  | [], _ => 0",
        "  | x :: tl, n => match n with | 0 => x | k + 1 => listGetI tl k",
        "",
        "def listGetRow : List (List Int) → Nat → List Int",
        "  | [], _ => []",
        "  | r :: tl, n => match n with | 0 => r | k + 1 => listGetRow tl k",
        "",
        "def zipWith2 {α β γ : Type} (f : α → β → γ) : List α → List β → List γ",
        "  | [], _ => []",
        "  | a :: as, bs => match bs with | [] => [] | b :: bs' => f a b :: zipWith2 f as bs'",
        "",
        "def zipWith3 {α β γ δ : Type} (f : α → β → γ → δ) : List α → List β → List γ → List δ",
        "  | [], _, _ => []",
        "  | a :: as, bs, cs =>",
        "    match bs with",
        "    | [] => []",
        "    | b :: bs' =>",
        "      match cs with",
        "      | [] => []",
        "      | c :: cs' => f a b c :: zipWith3 f as bs' cs'",
        "",
        "def sumIAcc : List Int → Int → Int",
        "  | [], acc => acc",
        "  | x :: xs, acc => sumIAcc xs (zAdd acc x)",
        "",
        "def sumI (xs : List Int) : Int := sumIAcc xs 0",
        "",
        "def dotIAcc : List Int → List Int → Int → Int",
        "  | [], _, acc => acc",
        "  | a :: as, bs, acc =>",
        "    match bs with",
        "    | [] => acc",
        "    | b :: bs' =>",
        "      match zIsZero a with",
        "      | true => dotIAcc as bs' acc",
        "      | false =>",
        "        match zIsZero b with",
        "        | true => dotIAcc as bs' acc",
        "        | false => dotIAcc as bs' (zAdd acc (zMul a b))",
        "",
        "def dotI (a b : List Int) : Int := dotIAcc a b 0",
        "",
        "def dotAbsIAcc : List Int → List Int → Int → Int",
        "  | [], _, acc => acc",
        "  | a :: as, bs, acc =>",
        "    match bs with",
        "    | [] => acc",
        "    | b :: bs' =>",
        "      match zIsZero a with",
        "      | true => dotAbsIAcc as bs' acc",
        "      | false =>",
        "        match zIsZero b with",
        "        | true => dotAbsIAcc as bs' acc",
        "        | false => dotAbsIAcc as bs' (zAdd acc (zMul (zAbs a) b))",
        "",
        "def dotAbsI (a b : List Int) : Int := dotAbsIAcc a b 0",
        "",
        "def dotAbsSkip2Acc (s1 s2 : Nat) : List Int → List Int → Nat → Int → Int",
        "  | [], _, _, acc => acc",
        "  | a :: as, bs, i, acc =>",
        "    match bs with",
        "    | [] => acc",
        "    | b :: bs' =>",
        "      match Nat.beq i s1 || Nat.beq i s2 with",
        "      | true => dotAbsSkip2Acc s1 s2 as bs' (Nat.add i 1) acc",
        "      | false =>",
        "        match zIsZero a with",
        "        | true => dotAbsSkip2Acc s1 s2 as bs' (Nat.add i 1) acc",
        "        | false => dotAbsSkip2Acc s1 s2 as bs' (Nat.add i 1) (zAdd acc (zMul (zAbs a) b))",
        "",
        "def scaleAddVec (fac : Int) (src dst : List Int) : List Int :=",
        "  match zIsZero fac with",
        "  | true => dst",
        "  | false => zipWith2 (fun s d => match zIsZero s with | true => d | false => zAdd d (zMul fac s)) src dst",
        "",
        "def zerosI : Nat → List Int",
        "  | 0 => []",
        "  | n + 1 => 0 :: zerosI n",
        "",
        "structure MlpSpec where",
        "  inDim : Nat",
        "  hidDim : Nat",
        "  outDim : Nat",
        "  w1 : List (List Int)",
        "  b1 : List Int",
        "  w2 : List (List Int)",
        "  b2 : List Int",
        "",
        "structure PlantSpec where",
        "  dim : Nat",
        "  actDim : Nat",
        "  isCube : Bool",
        "  kQ : Int",
        "  kNl : Int",
        "  omegaNl : Int",
        "  kV : Int",
        "  kCpl : Int",
        "  cplShift : Nat",
        "  bU : Int",
        "  pQQ : Int",
        "  pQV : Int",
        "  pVV : Int",
        "  rSafeSq : Int",
        "  vBallMax : Int",
        "  rho : Int",
        "  gammaCbf : Int",
        "  etaClf : Int",
        "  etaCbf : Int",
        "  transRadQ : Int",
        "  transRadV : Int",
        "  rhoTrans : Int",
        "  tauTrans : Int",
        "  etaTransQ3 : Int",
        "  ctrl : MlpSpec",
        "  clfRes : MlpSpec",
        "  cbfRes : MlpSpec",
        "",
        "structure LeafBox where",
        "  x0 : Int",
        "  x1 : Int",
        "  y0 : Int",
        "  y1 : Int",
        "  kind : Nat",
        "",
        "def allQ411List (xs : List Int) : Bool := listAll isQ411 xs",
        "def allQ411Mat (m : List (List Int)) : Bool := listAll allQ411List m",
        "",
        "def checkMlpValid (m : MlpSpec) (nonnegW2 zeroBias : Bool) : Bool :=",
        "  Nat.beq (listLen m.w1) m.hidDim && Nat.beq (listLen m.b1) m.hidDim &&",
        "  Nat.beq (listLen m.w2) m.outDim && Nat.beq (listLen m.b2) m.outDim &&",
        "  listAll (fun r => Nat.beq (listLen r) m.inDim) m.w1 &&",
        "  listAll (fun r => Nat.beq (listLen r) m.hidDim) m.w2 &&",
        "  allQ411Mat m.w1 && allQ411List m.b1 && allQ411Mat m.w2 && allQ411List m.b2 &&",
        "  bcond nonnegW2 (listAll (fun r => listAll (fun v => zLe 0 v) r) m.w2) true &&",
        "  bcond zeroBias (listAll zIsZero m.b1 && listAll zIsZero m.b2) true",
        "",
        "def checkPlantValid (sp : PlantSpec) : Bool :=",
        "  let detP := zSub (zMul sp.pQQ sp.pVV) (zMul sp.pQV sp.pQV)",
        "  Nat.beq sp.dim (Nat.mul 2 sp.actDim) &&",
        "  isQ411 sp.pQQ && isQ411 sp.pQV && isQ411 sp.pVV &&",
        "  zLt 0 sp.pQQ && zLt 0 sp.pVV && zLt 0 detP &&",
        "  zEq sp.rho preregRhoQ20 && zEq sp.gammaCbf preregGammaCbfQ20 &&",
        "  zEq sp.etaClf preregEtaClfQ20 && zEq sp.etaCbf preregEtaCbfQ20 &&",
        "  zEq sp.rhoTrans preregRhoTransQ20 && zEq sp.tauTrans preregTauTransQ20 &&",
        "  zEq sp.etaTransQ3 preregEtaTransQ3 &&",
        "  zLt 0 sp.transRadQ && zLe sp.transRadQ transRadMaxQ20 &&",
        "  zLt 0 sp.transRadV && zLe sp.transRadV transRadMaxQ20 &&",
        "  zLe (zMul (zMul sp.pVV sp.tauTrans) q2) (zMul detP (zMul sp.transRadQ sp.transRadQ)) &&",
        "  zLe (zMul (zMul sp.pQQ sp.tauTrans) q2) (zMul detP (zMul sp.transRadV sp.transRadV)) &&",
        "  checkMlpValid sp.ctrl false false &&",
        "  checkMlpValid sp.clfRes true true &&",
        "  checkMlpValid sp.cbfRes false false",
        "",
        "def boxLoHiGo (actDim : Nat) (rQ rV : Int) (lf : LeafBox) : Nat → Nat → List Int × List Int",
        "  | 0, _ => ([], [])",
        "  | n + 1, i =>",
        "    let (ls, hs) := boxLoHiGo actDim rQ rV lf n (Nat.add i 1)",
        "    let (l, h) :=",
        "      match Nat.beq i 0 with",
        "      | true => (lf.x0, lf.x1)",
        "      | false =>",
        "        match Nat.beq i actDim with",
        "        | true => (lf.y0, lf.y1)",
        "        | false =>",
        "          match Nat.ble (Nat.add i 1) actDim with",
        "          | true => (zNeg rQ, rQ)",
        "          | false => (zNeg rV, rV)",
        "    (l :: ls, h :: hs)",
        "",
        "def boxLoHi (sp : PlantSpec) (lf : LeafBox) : List Int × List Int :=",
        "  boxLoHiGo sp.actDim sp.transRadQ sp.transRadV lf sp.dim 0",
        "",
        "def layer1PreGo : List Int → List Int → List Int → Int → Int → Int × Int",
        "  | [], _, _, nl, nu => (zDivFloor nl qScaleNat, zDivCeil nu qScaleNat)",
        "  | w :: rw, ls, hs, nl, nu =>",
        "    match ls with",
        "    | [] => (zDivFloor nl qScaleNat, zDivCeil nu qScaleNat)",
        "    | l :: rl =>",
        "      match hs with",
        "      | [] => (zDivFloor nl qScaleNat, zDivCeil nu qScaleNat)",
        "      | h :: rh =>",
        "        match zIsZero w with",
        "        | true => layer1PreGo rw rl rh nl nu",
        "        | false =>",
        "          match zLe 0 w with",
        "          | true => layer1PreGo rw rl rh (zAdd nl (zMul w l)) (zAdd nu (zMul w h))",
        "          | false => layer1PreGo rw rl rh (zAdd nl (zMul w h)) (zAdd nu (zMul w l))",
        "",
        "def layer1Pre (row lo hi : List Int) (b : Int) : Int × Int :=",
        "  let bs := zMul b qScale",
        "  layer1PreGo row lo hi bs bs",
        "",
        "def reluRelax (l1 u1 : Int) : Int × Int :=",
        "  match zLe 0 l1 with",
        "  | true => (qScale, 0)",
        "  | false =>",
        "    match zLe u1 0 with",
        "    | true => (0, 0)",
        "    | false =>",
        "      let denom := zSub u1 l1",
        "      let denomNat := match denom with | Int.ofNat n => n | Int.negSucc _ => 1",
        "      let lu := zDivFloor (zMul u1 qScale) denomNat",
        "      let ou1 := zDivCeil (zMul (zNeg lu) l1) qScaleNat",
        "      let ou2 := zDivCeil (zMul u1 (zSub qScale lu)) qScaleNat",
        "      (lu, zMax ou1 ou2)",
        "",
        "def crownAccum : List Int → List (List Int) → List Int → List (Int × Int) → List Int → Int → Int → List Int × Int × Int",
        "  | [], _, _, _, aV, cL, cU => (aV, cL, cU)",
        "  | w2 :: wt, w1s, b1s, rs, aV, cL, cU =>",
        "    match w1s with",
        "    | [] => (aV, cL, cU)",
        "    | w1r :: w1t =>",
        "      match b1s with",
        "      | [] => (aV, cL, cU)",
        "      | b1j :: b1t =>",
        "        match rs with",
        "        | [] => (aV, cL, cU)",
        "        | (lj, ouj) :: rt =>",
        "          match zIsZero w2 with",
        "          | true => crownAccum wt w1t b1t rt aV cL cU",
        "          | false =>",
        "            let wl := zMul w2 lj",
        "            let aV' := scaleAddVec wl w1r aV",
        "            let baseC := zMul (zMul wl qScale) b1j",
        "            let offC := zMul w2 (zMul q2 ouj)",
        "            match zLt 0 w2 with",
        "            | true => crownAccum wt w1t b1t rt aV' (zAdd cL baseC) (zAdd cU (zAdd baseC offC))",
        "            | false => crownAccum wt w1t b1t rt aV' (zAdd cL (zAdd baseC offC)) (zAdd cU baseC)",
        "",
        "def crownConcrLoHiAcc : List Int → List Int → List Int → Int → Int → Int × Int",
        "  | [], _, _, accL, accU => (accL, accU)",
        "  | a :: at_, ls, hs, accL, accU =>",
        "    match ls with",
        "    | [] => (accL, accU)",
        "    | l :: lt =>",
        "      match hs with",
        "      | [] => (accL, accU)",
        "      | h :: ht =>",
        "        match zIsZero a with",
        "        | true => crownConcrLoHiAcc at_ lt ht accL accU",
        "        | false =>",
        "          match zLe 0 a with",
        "          | true => crownConcrLoHiAcc at_ lt ht (zAdd accL (zMul a l)) (zAdd accU (zMul a h))",
        "          | false => crownConcrLoHiAcc at_ lt ht (zAdd accL (zMul a h)) (zAdd accU (zMul a l))",
        "",
        "def crownErrAcc : List Int → List Int → List Int → Int → Int",
        "  | [], _, _, acc => acc",
        "  | a :: at_, ams, rs, acc =>",
        "    match ams with",
        "    | [] => acc",
        "    | am :: amt =>",
        "      match rs with",
        "      | [] => acc",
        "      | r :: rt =>",
        "        let d := zSub a (zMul am q2)",
        "        match zIsZero d with",
        "        | true => crownErrAcc at_ amt rt acc",
        "        | false => crownErrAcc at_ amt rt (zAdd acc (zMul (zAbs d) r))",
        "",
        "def crownEvalOut (m : MlpSpec) (lo hi xc rad : List Int) (rels : List (Int × Int)) : List (List Int) → List Int → List Int × List (List Int) × List Int × List Int × List Int",
        "  | [], _ => ([], [], [], [], [])",
        "  | w2Row :: w2Tl, b2s =>",
        "    match b2s with",
        "    | [] => ([], [], [], [], [])",
        "    | b2k :: b2Tl =>",
        "      let z := zerosI m.inDim",
        "      let b2q3 := zMul b2k q3",
        "      let (aV, cL, cU) := crownAccum w2Row m.w1 m.b1 rels z b2q3 b2q3",
        "      let (loNum, hiNum) := crownConcrLoHiAcc aV lo hi cL cU",
        "      let uLo := zDivFloor loNum q3Nat",
        "      let uHi := zDivCeil hiNum q3Nat",
        "      let dotA := dotI aV xc",
        "      let u0 := zAdd cU dotA",
        "      let l0 := zAdd cL dotA",
        "      let uc := zDivFloor (zAdd u0 l0) (Nat.mul 2 q3Nat)",
        "      let aMid := listMap (fun a => zDivFloor a q2Nat) aV",
        "      let ucQ3 := zMul uc q3",
        "      let errRem := crownErrAcc aV aMid rad 0",
        "      let errU := zAdd (zAbs (zSub u0 ucQ3)) errRem",
        "      let errL := zAdd (zAbs (zSub ucQ3 l0)) errRem",
        "      let ek := zAdd (zDivCeil (zMax errU errL) q3Nat) 1",
        "      let (ucs, aus, eus, ulos, uhis) := crownEvalOut m lo hi xc rad rels w2Tl b2Tl",
        "      (uc :: ucs, aMid :: aus, ek :: eus, uLo :: ulos, uHi :: uhis)",
        "",
        "def crownMlp (m : MlpSpec) (lo hi : List Int) : List Int × List (List Int) × List Int × List Int × List Int :=",
        "  let xc := zipWith2 (fun l h => zDivFloor (zAdd l h) 2) lo hi",
        "  let rad := zipWith3 (fun c l h => zMax (zSub c l) (zSub h c)) xc lo hi",
        "  let rels := zipWith2 (fun row b => let (l1, u1) := layer1Pre row lo hi b; reluRelax l1 u1) m.w1 m.b1",
        "  crownEvalOut m lo hi xc rad rels m.w2 m.b2",
        "",
        "def crownScalarBounds (m : MlpSpec) (lo hi : List Int) : Int × Int :=",
        "  let rels := zipWith2 (fun row b => let (l1, u1) := layer1Pre row lo hi b; reluRelax l1 u1) m.w1 m.b1",
        "  let w2Row := listGetRow m.w2 0",
        "  let b2k := listGetI m.b2 0",
        "  let b2q3 := zMul b2k q3",
        "  let (aV, cL, cU) := crownAccum w2Row m.w1 m.b1 rels (zerosI m.inDim) b2q3 b2q3",
        "  let (loNum, hiNum) := crownConcrLoHiAcc aV lo hi cL cU",
        "  (zDivFloor loNum q3Nat, zDivCeil hiNum q3Nat)",
        "",
        "def ibpMlp (m : MlpSpec) (lo hi : List Int) : List Int × List Int :=",
        "  let hs := zipWith2 (fun row b => let (l1, u1) := layer1Pre row lo hi b; (zMax 0 l1, zMax 0 u1)) m.w1 m.b1",
        "  let hLo := listMap Prod.fst hs",
        "  let hHi := listMap Prod.snd hs",
        "  let outs := zipWith2 (fun row b => layer1Pre row hLo hHi b) m.w2 m.b2",
        "  (listMap Prod.fst outs, listMap Prod.snd outs)",
        "",
        "def nlCoordEnc (isCube : Bool) (omega c r : Int) : Int × Int × Int :=",
        "  match isCube with",
        "  | true =>",
        "    let c2 := zMul c c",
        "    let f0 := zDivFloor (zMul c2 c) q2Nat",
        "    let sl := zDivFloor (zMul 3 c2) qScaleNat",
        "    let ac := zAbs c",
        "    let r2 := zMul r r",
        "    let rem := zDivCeil (zAdd (zMul (zMul 3 ac) r2) (zMul r2 r)) q2Nat",
        "    (f0, sl, zAdd (zAdd rem 2) (zDivCeil r qScaleNat))",
        "  | false =>",
        "    let tc := zDivFloor (zMul omega c) qScaleNat",
        "    let rt := zAdd (zDivCeil (zMul omega r) qScaleNat) 1",
        "    let atc := zAbs tc",
        "    let tc2 := zMul tc tc",
        "    let tc3 := zMul tc2 tc",
        "    let tc4 := zMul tc2 tc2",
        "    let tc5 := zMul tc4 tc",
        "    let sinC := zAdd (zSub tc (zDivFloor tc3 (Nat.mul 6 q2Nat))) (zDivFloor tc5 (Nat.mul 120 q4Nat))",
        "    let cosC := zAdd (zSub qScale (zDivFloor tc2 (Nat.mul 2 qScaleNat))) (zDivFloor tc4 (Nat.mul 24 q3Nat))",
        "    let sl := zDivFloor (zMul omega cosC) qScaleNat",
        "    let atc3 := zMul (zMul atc atc) atc",
        "    let atc6 := zMul atc3 atc3",
        "    let atc7 := zMul atc6 atc",
        "    let eSin := zAdd (zDivCeil atc7 (Nat.mul 5040 q6Nat)) 2",
        "    let eCos := zAdd (zDivCeil (zMul atc6 rt) (Nat.mul 720 q6Nat)) (zDivCeil (zMul 2 rt) qScaleNat)",
        "    let eLag := zAdd (zDivCeil (zMul rt rt) (Nat.mul 2 qScaleNat)) 1",
        "    (sinC, sl, zAdd (zAdd (zAdd (zAdd eSin eCos) eLag) 2) (zDivCeil r qScaleNat))",
        "",
        "def clampCtrl (uc : Int) (au : List Int) (eu ulo uhi : Int) (dim : Nat) : Int × List Int × Int :=",
        "  match zLe uhi uClipQ20 && zLe (zNeg uClipQ20) ulo with",
        "  | true => (uc, au, eu)",
        "  | false =>",
        "    let clLo := zMax (zNeg uClipQ20) (zMin uClipQ20 ulo)",
        "    let clHi := zMax (zNeg uClipQ20) (zMin uClipQ20 uhi)",
        "    let mid := zDivFloor (zAdd clLo clHi) 2",
        "    (mid, zerosI dim, zAdd (zMax (zSub mid clLo) (zSub clHi mid)) 1)",
        "",
        "def clampCtrlList (dim : Nat) : List Int → List (List Int) → List Int → List Int → List Int → List Int × List (List Int) × List Int",
        "  | [], _, _, _, _ => ([], [], [])",
        "  | x :: xt, b, c, d, e =>",
        "    match b with",
        "    | [] => ([], [], [])",
        "    | y :: yt =>",
        "      match c with",
        "      | [] => ([], [], [])",
        "      | z :: zt =>",
        "        match d with",
        "        | [] => ([], [], [])",
        "        | u :: ut =>",
        "          match e with",
        "          | [] => ([], [], [])",
        "          | v :: vt =>",
        "            let (x', y', z') := clampCtrl x y z u v dim",
        "            let (rx, ry, rz) := clampCtrlList dim xt yt zt ut vt",
        "            (x' :: rx, y' :: ry, z' :: rz)",
        "",
        "def mkQRow (k actDim : Nat) : Nat → Nat → List Int",
        "  | 0, _ => []",
        "  | r + 1, i => bcond (Nat.beq i k) qScale (bcond (Nat.beq i (Nat.add actDim k)) dtQ20 0) :: mkQRow k actDim r (Nat.add i 1)",
        "",
        "def buildQRows (sp : PlantSpec) (xc : List Int) : Nat → Nat → List Int × List (List Int) × List Int",
        "  | 0, _ => ([], [], [])",
        "  | n + 1, k =>",
        "    let ck := zAdd (listGetI xc k) (zDivFloor (zMul dtQ20 (listGetI xc (Nat.add sp.actDim k))) qScaleNat)",
        "    let (cs, js, es) := buildQRows sp xc n (Nat.add k 1)",
        "    (ck :: cs, mkQRow k sp.actDim sp.dim 0 :: js, 1 :: es)",
        "",
        "def mkVRow (sp : PlantSpec) (k cplIdx : Nat) (nlSl : Int) : Nat → Nat → List Int → List Int",
        "  | 0, _, _ => []",
        "  | r + 1, i, auRem =>",
        "    let aui := match auRem with | x :: _ => x | [] => 0",
        "    let auTl := match auRem with | _ :: tl => tl | [] => []",
        "    let a0 := bcond (Nat.beq i k) (zAdd sp.kQ nlSl) 0",
        "    let a1 := bcond (Nat.beq i (Nat.add sp.actDim k)) sp.kV 0",
        "    let a2 := bcond (Nat.beq i cplIdx) sp.kCpl 0",
        "    let a3 := bcond (zIsZero aui) 0 (zDivFloor (zMul sp.bU aui) qScaleNat)",
        "    let s := zAdd (zAdd a0 a1) (zAdd a2 a3)",
        "    let val := zAdd (bcond (zIsZero s) 0 (zDivFloor (zMul dtQ20 s) qScaleNat)) (bcond (Nat.beq i (Nat.add sp.actDim k)) qScale 0)",
        "    val :: mkVRow sp k cplIdx nlSl r (Nat.add i 1) auTl",
        "",
        "def buildVRows (sp : PlantSpec) (xc rad uC eU : List Int) (aU : List (List Int)) (jRound : Int) : Nat → Nat → List Int × List (List Int) × List Int",
        "  | 0, _ => ([], [], [])",
        "  | n + 1, k =>",
        "    let qk := listGetI xc k",
        "    let vk := listGetI xc (Nat.add sp.actDim k)",
        "    let rk := listGetI rad k",
        "    let (f0, fSl, fErr) := nlCoordEnc sp.isCube sp.omegaNl qk rk",
        "    let cplIdx := Nat.mod (Nat.sub (Nat.add k sp.actDim) sp.cplShift) sp.actDim",
        "    let uck := listGetI uC k",
        "    let euk := listGetI eU k",
        "    let auk := listGetRow aU k",
        "    let accNum := zAdd (zAdd (zMul sp.kQ qk) (zMul sp.kNl f0)) (zAdd (zMul sp.kV vk) (zAdd (zMul sp.kCpl (listGetI xc cplIdx)) (zMul sp.bU uck)))",
        "    let ck := zAdd vk (zDivFloor (zMul dtQ20 (zDivFloor accNum qScaleNat)) qScaleNat)",
        "    let nlSl := zDivFloor (zMul sp.kNl fSl) qScaleNat",
        "    let accErr := zAdd (zAdd (zDivCeil (zMul sp.kNl fErr) qScaleNat) (zDivCeil (zMul sp.bU euk) qScaleNat)) (zAdd 2 (zDivCeil rk qScaleNat))",
        "    let ek := zAdd (zAdd (zDivCeil (zMul dtQ20 accErr) qScaleNat) (zDivCeil jRound qScaleNat)) 2",
        "    let (cs, js, es) := buildVRows sp xc rad uC eU aU jRound n (Nat.add k 1)",
        "    (ck :: cs, mkVRow sp k cplIdx nlSl sp.dim 0 auk :: js, ek :: es)",
        "",
        "def closedLoopStep (sp : PlantSpec) (lo hi : List Int) (useIbp : Bool) : List Int × List (List Int) × List Int :=",
        "  let xc := zipWith2 (fun l h => zDivFloor (zAdd l h) 2) lo hi",
        "  let rad := zipWith3 (fun c l h => zMax (zSub c l) (zSub h c)) xc lo hi",
        "  let (uC, aU, eU) :=",
        "    match useIbp with",
        "    | true =>",
        "      let (ulos, uhis) := ibpMlp sp.ctrl lo hi",
        "      let trips := zipWith2 (fun ul uh =>",
        "        let clLo := zMax (zNeg uClipQ20) (zMin uClipQ20 ul)",
        "        let clHi := zMax (zNeg uClipQ20) (zMin uClipQ20 uh)",
        "        let mid := zDivFloor (zAdd clLo clHi) 2",
        "        (mid, zerosI sp.dim, zAdd (zMax (zSub mid clLo) (zSub clHi mid)) 1)) ulos uhis",
        "      (listMap (fun t => t.1) trips, listMap (fun t => t.2.1) trips, listMap (fun t => t.2.2) trips)",
        "    | false =>",
        "      let (ucs0, aus0, eus0, ulos0, uhis0) := crownMlp sp.ctrl lo hi",
        "      clampCtrlList sp.dim ucs0 aus0 eus0 ulos0 uhis0",
        "  let jRound := zMul 2 (sumI rad)",
        "  let (cQ, jQ, eQ) := buildQRows sp xc sp.actDim 0",
        "  let (cV, jV, eV) := buildVRows sp xc rad uC eU aU jRound sp.actDim 0",
        "  (listAppend cQ cV, listAppend jQ jV, listAppend eQ eV)",
        "",
        "def quadBoxBoundsGo (sp : PlantSpec) (lo hi : List Int) (det : Int) (pVVNat pQQNat : Nat) : Nat → Nat → Int → Int → Int × Int",
        "  | 0, _, loS, hiS => (zDivFloor loS q2Nat, zDivCeil hiS q2Nat)",
        "  | n + 1, k, loS, hiS =>",
        "    let ql := listGetI lo k",
        "    let qh := listGetI hi k",
        "    let vl := listGetI lo (Nat.add sp.actDim k)",
        "    let vh := listGetI hi (Nat.add sp.actDim k)",
        "    let pql2 := zMul sp.pQQ (zMul ql ql)",
        "    let pqh2 := zMul sp.pQQ (zMul qh qh)",
        "    let pvl2 := zMul sp.pVV (zMul vl vl)",
        "    let pvh2 := zMul sp.pVV (zMul vh vh)",
        "    let pqv2 := zMul 2 sp.pQV",
        "    let v1 := zAdd (zAdd pql2 (zMul pqv2 (zMul ql vl))) pvl2",
        "    let v2 := zAdd (zAdd pql2 (zMul pqv2 (zMul ql vh))) pvh2",
        "    let v3 := zAdd (zAdd pqh2 (zMul pqv2 (zMul qh vl))) pvl2",
        "    let v4 := zAdd (zAdd pqh2 (zMul pqv2 (zMul qh vh))) pvh2",
        "    let mx := zMax (zMax v1 v2) (zMax v3 v4)",
        "    let mn := zMin (zMin v1 v2) (zMin v3 v4)",
        "    let qm := bcond (zLt 0 ql) ql (bcond (zLt qh 0) (zNeg qh) 0)",
        "    let vm := bcond (zLt 0 vl) vl (bcond (zLt vh 0) (zNeg vh) 0)",
        "    let lbQ := zDivFloor (zMul det (zMul qm qm)) pVVNat",
        "    let lbV := zDivFloor (zMul det (zMul vm vm)) pQQNat",
        "    let cLo0 := zMax 0 (zMax lbQ lbV)",
        "    let sameSign := zLe 0 sp.pQV && ((zLe 0 ql && zLe 0 vl) || (zLe qh 0 && zLe vh 0))",
        "    let cLo := bcond sameSign (zMax cLo0 mn) cLo0",
        "    quadBoxBoundsGo sp lo hi det pVVNat pQQNat n (Nat.add k 1) (zAdd loS cLo) (zAdd hiS mx)",
        "",
        "def quadBoxBounds (sp : PlantSpec) (lo hi : List Int) : Int × Int :=",
        "  let det := zSub (zMul sp.pQQ sp.pVV) (zMul sp.pQV sp.pQV)",
        "  let pVVNat := match sp.pVV with | Int.ofNat n => n | Int.negSucc _ => 1",
        "  let pQQNat := match sp.pQQ with | Int.ofNat n => n | Int.negSucc _ => 1",
        "  quadBoxBoundsGo sp lo hi det pVVNat pQQNat sp.actDim 0 0 0",
        "",
        "def mulPGoQ (sp : PlantSpec) (vec : List Int) : Nat → Nat → List Int",
        "  | 0, _ => []",
        "  | n + 1, k => zAdd (zMul sp.pQQ (listGetI vec k)) (zMul sp.pQV (listGetI vec (Nat.add sp.actDim k))) :: mulPGoQ sp vec n (Nat.add k 1)",
        "",
        "def mulPGoV (sp : PlantSpec) (vec : List Int) : Nat → Nat → List Int",
        "  | 0, _ => []",
        "  | n + 1, k => zAdd (zMul sp.pQV (listGetI vec k)) (zMul sp.pVV (listGetI vec (Nat.add sp.actDim k))) :: mulPGoV sp vec n (Nat.add k 1)",
        "",
        "def mulP (sp : PlantSpec) (vec : List Int) : List Int :=",
        "  listAppend (mulPGoQ sp vec sp.actDim 0) (mulPGoV sp vec sp.actDim 0)",
        "",
        "def headCol : List (List Int) → List Int",
        "  | [] => []",
        "  | r :: rs =>",
        "    match r with",
        "    | [] => 0 :: headCol rs",
        "    | x :: _ => x :: headCol rs",
        "",
        "def tailRows : List (List Int) → List (List Int)",
        "  | [] => []",
        "  | r :: rs =>",
        "    match r with",
        "    | [] => [] :: tailRows rs",
        "    | _ :: xs => xs :: tailRows rs",
        "",
        "def transposeCols : Nat → List (List Int) → List (List Int)",
        "  | 0, _ => []",
        "  | n + 1, rs => headCol rs :: transposeCols n (tailRows rs)",
        "",
        "def qDotV (m : Nat) (idx : Nat) (col : List Int) : Int :=",
        "  match Nat.ble (Nat.add idx 1) m with",
        "  | true => zMul qScale (listGetI col idx)",
        "  | false => zMul dtQ20 (listGetI col (Nat.sub idx m))",
        "",
        "def qDotQ (m : Nat) (i j : Nat) : Int :=",
        "  match Nat.beq i j with",
        "  | true =>",
        "    match Nat.ble (Nat.add i 1) m with",
        "    | true => zMul qScale qScale",
        "    | false => zMul dtQ20 dtQ20",
        "  | false =>",
        "    match Nat.ble (Nat.add i 1) m && Nat.beq j (Nat.add i m) with",
        "    | true => zMul qScale dtQ20",
        "    | false => 0",
        "",
        "def corrPEntryUpper (sp : PlantSpec) (i j : Nat) : Int :=",
        "  bcond (Nat.beq i j) (bcond (Nat.ble (Nat.add i 1) sp.actDim) sp.pQQ sp.pVV)",
        "    (bcond (Nat.ble (Nat.add i 1) sp.actDim && Nat.beq j (Nat.add i sp.actDim)) sp.pQV 0)",
        "",
        "def corrLinLoop (m : Nat) (pcQ pcV : List Int) (rho1 rho2 : Int) : List (List Int) → List Int → List Int → Nat → Int → Int → Int → Int × Int × Int",
        "  | [], _, _, _, lv, ld1, ld2 => (lv, ld1, ld2)",
        "  | col :: restCols, pxs, rads, i, lv, ld1, ld2 =>",
        "    match pxs with",
        "    | [] => (lv, ld1, ld2)",
        "    | pxi :: pt =>",
        "      match rads with",
        "      | [] => (lv, ld1, ld2)",
        "      | ri :: rt =>",
        "        let cpj := zAdd (qDotV m i pcQ) (dotI pcV col)",
        "        let lv' := zAdd lv (zMul (zAbs (zMul 2 cpj)) ri)",
        "        let ld1' := zAdd ld1 (zMul (zAbs (zMul 2 (zSub cpj (zMul rho1 pxi)))) ri)",
        "        let ld2' := zAdd ld2 (zMul (zAbs (zMul 2 (zSub cpj (zMul rho2 pxi)))) ri)",
        "        corrLinLoop m pcQ pcV rho1 rho2 restCols pt rt (Nat.add i 1) lv' ld1' ld2'",
        "",
        "def corrQuadInner (sp : PlantSpec) (r1Q r2Q : Int) (i : Nat) (colI : List Int) (ri : Int) : List (List Int) → List Int → Nat → Int → Int → Int → Int × Int × Int",
        "  | [], _, _, av, ad1, ad2 => (av, ad1, ad2)",
        "  | colJ :: restCols, rads, j, av, ad1, ad2 =>",
        "    match rads with",
        "    | [] => (av, ad1, ad2)",
        "    | rj :: rt =>",
        "      let qvn := zAdd (zAdd (zMul sp.pQQ (qDotQ sp.actDim i j)) (zMul sp.pQV (zAdd (qDotV sp.actDim i colJ) (qDotV sp.actDim j colI)))) (zMul sp.pVV (dotI colI colJ))",
        "      let pij := corrPEntryUpper sp i j",
        "      let qd1 := zSub qvn (zMul r1Q pij)",
        "      let qd2 := zSub qvn (zMul r2Q pij)",
        "      let rr2 := zMul 2 (zMul ri rj)",
        "      corrQuadInner sp r1Q r2Q i colI ri restCols rt (Nat.add j 1)",
        "        (zAdd av (zMul (zAbs qvn) rr2))",
        "        (zAdd ad1 (zMul (zAbs qd1) rr2))",
        "        (zAdd ad2 (zMul (zAbs qd2) rr2))",
        "",
        "def corrQuadOuter (sp : PlantSpec) (r1Q r2Q : Int) : List (List Int) → List Int → Nat → Int → Int → Int → Int × Int × Int",
        "  | [], _, _, av, ad1, ad2 => (av, ad1, ad2)",
        "  | colI :: restCols, rads, i, av, ad1, ad2 =>",
        "    match rads with",
        "    | [] => (av, ad1, ad2)",
        "    | ri :: rt =>",
        "      let qvn := zAdd (zAdd (zMul sp.pQQ (qDotQ sp.actDim i i)) (zMul sp.pQV (zMul 2 (qDotV sp.actDim i colI)))) (zMul sp.pVV (dotI colI colI))",
        "      let pij := corrPEntryUpper sp i i",
        "      let qd1 := zSub qvn (zMul r1Q pij)",
        "      let qd2 := zSub qvn (zMul r2Q pij)",
        "      let rr := zMul ri ri",
        "      let av1 := bcond (zLt 0 qvn) (zAdd av (zMul qvn rr)) av",
        "      let ad1_1 := bcond (zLt 0 qd1) (zAdd ad1 (zMul qd1 rr)) ad1",
        "      let ad2_1 := bcond (zLt 0 qd2) (zAdd ad2 (zMul qd2 rr)) ad2",
        "      let (av2, ad1_2, ad2_2) := corrQuadInner sp r1Q r2Q i colI ri restCols rt (Nat.add i 1) av1 ad1_1 ad2_1",
        "      corrQuadOuter sp r1Q r2Q restCols rt (Nat.add i 1) av2 ad1_2 ad2_2",
        "",
        "def listDrop {α : Type} : Nat → List α → List α",
        "  | 0, xs => xs",
        "  | _ + 1, [] => []",
        "  | n + 1, _ :: xs => listDrop n xs",
        "",
        "def corrErrLoop (actDim : Nat) (apq apqv apv : Int) (maxXlin eNext : List Int) : Nat → Nat → Int → Int",
        "  | 0, _, acc => acc",
        "  | n + 1, k, acc =>",
        "    let mxq := listGetI maxXlin k",
        "    let mxv := listGetI maxXlin (Nat.add actDim k)",
        "    let eq := listGetI eNext k",
        "    let ev := listGetI eNext (Nat.add actDim k)",
        "    let tLin := zMul 2 (zAdd (zAdd (zMul (zMul apq mxq) eq) (zMul apqv (zAdd (zMul mxq ev) (zMul mxv eq)))) (zMul (zMul apv mxv) ev))",
        "    let tQuad := zAdd (zAdd (zMul (zMul apq eq) eq) (zMul (zMul 2 apqv) (zMul eq ev))) (zMul (zMul apv ev) ev)",
        "    corrErrLoop actDim apq apqv apv maxXlin eNext n (Nat.add k 1) (zAdd acc (zMul qScale (zAdd tLin tQuad)))",
        "",
        "def corrQuadDiffPair (sp : PlantSpec) (xc rad cNext : List Int) (jMat : List (List Int)) (eNext : List Int) (rho1 rho2 : Int) : Int × Int × Int :=",
        "  let pcQ := mulPGoQ sp cNext sp.actDim 0",
        "  let pcV := mulPGoV sp cNext sp.actDim 0",
        "  let pcNext := listAppend pcQ pcV",
        "  let pxc := mulP sp xc",
        "  let xcPxc := dotI xc pxc",
        "  let cTermVn := zMul qScale (dotI cNext pcNext)",
        "  let cTermD1 := zSub cTermVn (zMul rho1 xcPxc)",
        "  let cTermD2 := zSub cTermVn (zMul rho2 xcPxc)",
        "  let cols := transposeCols sp.dim (listDrop sp.actDim jMat)",
        "  let (linVn, linD1, linD2) := corrLinLoop sp.actDim pcQ pcV rho1 rho2 cols pxc rad 0 0 0 0",
        "  let (qVn5, qD15, qD25) := corrQuadOuter sp (zMul rho1 qScale) (zMul rho2 qScale) cols rad 0 0 0 0",
        "  let maxXlin := zipWith2 (fun cm row => zAdd (zAbs cm) (zDivCeil (dotAbsI row rad) qScaleNat)) cNext jMat",
        "  let errQ4 := corrErrLoop sp.actDim (zAbs sp.pQQ) (zAbs sp.pQV) (zAbs sp.pVV) maxXlin eNext sp.actDim 0 0",
        "  let vnUb := zAdd (zDivCeil (zAdd (zAdd cTermVn linVn) errQ4) q3Nat) (zDivCeil qVn5 q4Nat)",
        "  let d1Ub := zAdd (zDivCeil (zAdd (zAdd cTermD1 linD1) errQ4) q3Nat) (zDivCeil qD15 q4Nat)",
        "  let d2Ub := zAdd (zDivCeil (zAdd (zAdd cTermD2 linD2) errQ4) q3Nat) (zDivCeil qD25 q4Nat)",
        "  (d1Ub, d2Ub, vnUb)",
        "",
        "def checkTransTubeGo (sp : PlantSpec) (cNext : List Int) (jMat : List (List Int)) (eNext rad : List Int) (apq apqv apv limitQ3 baseQ3 rhoTQ : Int) : Nat → Nat → Bool",
        "  | 0, _ => true",
        "  | n + 1, k =>",
        "    let dk := Nat.add sp.actDim k",
        "    let rowQ := listGetRow jMat k",
        "    let rowV := listGetRow jMat dk",
        "    let j00 := listGetI rowQ k",
        "    let j01 := listGetI rowQ dk",
        "    let j10 := listGetI rowV k",
        "    let j11 := listGetI rowV dk",
        "    let pj00 := zAdd (zMul sp.pQQ j00) (zMul sp.pQV j10)",
        "    let pj01 := zAdd (zMul sp.pQQ j01) (zMul sp.pQV j11)",
        "    let pj10 := zAdd (zMul sp.pQV j00) (zMul sp.pVV j10)",
        "    let pj11 := zAdd (zMul sp.pQV j01) (zMul sp.pVV j11)",
        "    let a00 := zAdd (zMul j00 pj00) (zMul j10 pj10)",
        "    let a01 := zAdd (zMul j00 pj01) (zMul j10 pj11)",
        "    let a11 := zAdd (zMul j01 pj01) (zMul j11 pj11)",
        "    let m00 := zSub a00 (zMul rhoTQ sp.pQQ)",
        "    let m01 := zSub a01 (zMul rhoTQ sp.pQV)",
        "    let m11 := zSub a11 (zMul rhoTQ sp.pVV)",
        "    let nsdOk := zLe m00 0 && zLe m11 0 && zLe 0 (zSub (zMul m00 m11) (zMul m01 m01))",
        "    match nsdOk with",
        "    | false => false",
        "    | true =>",
        "      let wqNum := dotAbsSkip2Acc k dk rowQ rad 0 0",
        "      let wvNum := dotAbsSkip2Acc k dk rowV rad 0 0",
        "      let wq := zAdd (zAdd (zAbs (listGetI cNext k)) (zDivCeil wqNum qScaleNat)) (listGetI eNext k)",
        "      let wv := zAdd (zAdd (zAbs (listGetI cNext dk)) (zDivCeil wvNum qScaleNat)) (listGetI eNext dk)",
        "      let rk := listGetI rad k",
        "      let rdk := listGetI rad dk",
        "      let jzq := zDivCeil (zAdd (zMul (zAbs j00) rk) (zMul (zAbs j01) rdk)) qScaleNat",
        "      let jzv := zDivCeil (zAdd (zMul (zAbs j10) rk) (zMul (zAbs j11) rdk)) qScaleNat",
        "      let tLin := zMul 2 (zAdd (zAdd (zMul (zMul apq jzq) wq) (zMul apqv (zAdd (zMul jzq wv) (zMul jzv wq)))) (zMul (zMul apv jzv) wv))",
        "      let tQuad := zAdd (zAdd (zMul (zMul apq wq) wq) (zMul (zMul 2 apqv) (zMul wq wv))) (zMul (zMul apv wv) wv)",
        "      let vnextQ3 := zAdd baseQ3 (zAdd tLin tQuad)",
        "      match zLe vnextQ3 limitQ3 with",
        "      | false => false",
        "      | true => checkTransTubeGo sp cNext jMat eNext rad apq apqv apv limitQ3 baseQ3 rhoTQ n (Nat.add k 1)",
        "",
        "def checkTransTube (sp : PlantSpec) (cNext : List Int) (jMat : List (List Int)) (eNext rad : List Int) : Bool :=",
        "  let limitQ3 := zSub (zMul sp.tauTrans q2) sp.etaTransQ3",
        "  let baseQ3 := zMul (zMul sp.rhoTrans sp.tauTrans) qScale",
        "  let rhoTQ := zMul sp.rhoTrans qScale",
        "  checkTransTubeGo sp cNext jMat eNext rad (zAbs sp.pQQ) (zAbs sp.pQV) (zAbs sp.pVV) limitQ3 baseQ3 rhoTQ (Nat.sub sp.actDim 1) 1",
        "",
        "def checkSliceInRegion (actDim : Nat) (nextLo nextHi : List Int) : Bool :=",
        "  zLe sliceLoQ20 (listGetI nextLo 0) && zLe (listGetI nextHi 0) sliceHiQ20 &&",
        "  zLe sliceLoQ20 (listGetI nextLo actDim) && zLe (listGetI nextHi actDim) sliceHiQ20",
        "",
        "def checkLeafCore (sp : PlantSpec) (lf : LeafBox) (useIbp checkFwdInv : Bool) : Bool :=",
        "  let (lo, hi) := boxLoHi sp lf",
        "  let xc := zipWith2 (fun l h => zDivFloor (zAdd l h) 2) lo hi",
        "  let rad := zipWith3 (fun c l h => zMax (zSub c l) (zSub h c)) xc lo hi",
        "  let (vLo, vHi) := quadBoxBounds sp lo hi",
        "  let (cbfLo, cbfHi) := crownScalarBounds sp.cbfRes lo hi",
        "  let hLo := zAdd (zSub sp.rSafeSq vHi) cbfLo",
        "  let hHi := zAdd (zSub sp.rSafeSq vLo) cbfHi",
        "  match Nat.beq lf.kind 2 with",
        "  | true => zLe hHi (zNeg sp.etaCbf)",
        "  | false =>",
        "    let (cNext, jMat, eNext) := closedLoopStep sp lo hi useIbp",
        "    let nextLo := zipWith3 (fun cm row em => zSub cm (zAdd (zDivCeil (dotAbsI row rad) qScaleNat) em)) cNext jMat eNext",
        "    let nextHi := zipWith3 (fun cm row em => zAdd cm (zAdd (zDivCeil (dotAbsI row rad) qScaleNat) em)) cNext jMat eNext",
        "    let (clfXLo, clfXHi) := crownScalarBounds sp.clfRes lo hi",
        "    let (_, clfNHi) := crownScalarBounds sp.clfRes nextLo nextHi",
        "    let clfDiff := zSub clfNHi (zDivFloor (zMul sp.rho clfXLo) qScaleNat)",
        "    let (cbfNLo, _) := crownScalarBounds sp.cbfRes nextLo nextHi",
        "    let oneMinusG := zSub qScale sp.gammaCbf",
        "    let (dvQ, dvCbfQ, vnQ) := corrQuadDiffPair sp xc rad cNext jMat eNext sp.rho oneMinusG",
        "    let dvTot := zAdd dvQ clfDiff",
        "    let cbfResLb := zSub cbfNLo (zDivCeil (zMul oneMinusG cbfHi) qScaleNat)",
        "    let dhLb := zAdd (zSub (zDivFloor (zMul sp.gammaCbf sp.rSafeSq) qScaleNat) dvCbfQ) cbfResLb",
        "    let fwdOk := bcond checkFwdInv (checkSliceInRegion sp.actDim nextLo nextHi && checkTransTube sp cNext jMat eNext rad) true",
        "    match Nat.beq lf.kind 0 with",
        "    | true =>",
        "      let vTotHi := zAdd vHi clfXHi",
        "      let vNextTot := zAdd vnQ clfNHi",
        "      let hNextLo := zAdd (zSub sp.rSafeSq vnQ) cbfNLo",
        "      zLe vTotHi sp.vBallMax && zLe vNextTot sp.vBallMax && zLe sp.etaCbf hLo && zLe sp.etaCbf hNextLo && fwdOk",
        "    | false => zLe dvTot (zNeg sp.etaClf) && zLe sp.etaCbf dhLb && fwdOk",
        "",
        "def checkLeaf (sp : PlantSpec) (lf : LeafBox) (useIbp : Bool) : Bool :=",
        "  checkLeafCore sp lf useIbp true",
        "",
        "def checkLeafClfCbfOnly (sp : PlantSpec) (lf : LeafBox) (useIbp : Bool) : Bool :=",
        "  checkLeafCore sp lf useIbp false",
        "",
        "def checkLeafInRoot (lf : LeafBox) : Bool :=",
        "  zLe sliceLoQ20 lf.x0 && zLt lf.x0 lf.x1 && zLe lf.x1 sliceHiQ20 &&",
        "  zLe sliceLoQ20 lf.y0 && zLt lf.y0 lf.y1 && zLe lf.y1 sliceHiQ20",
        "",
        "def leavesDisjoint (a b : LeafBox) : Bool :=",
        "  zLe a.x1 b.x0 || zLe b.x1 a.x0 || zLe a.y1 b.y0 || zLe b.y1 a.y0",
        "",
        "def allDisjointWith (a : LeafBox) : List LeafBox → Bool",
        "  | [] => true",
        "  | b :: bs => match leavesDisjoint a b with | true => allDisjointWith a bs | false => false",
        "",
        "def allPairwiseDisjoint : List LeafBox → Bool",
        "  | [] => true",
        "  | a :: rest => match allDisjointWith a rest with | true => allPairwiseDisjoint rest | false => false",
        "",
        "def sumLeafAreaAcc : List LeafBox → Int → Int",
        "  | [], acc => acc",
        "  | lf :: rest, acc => sumLeafAreaAcc rest (zAdd acc (zMul (zSub lf.x1 lf.x0) (zSub lf.y1 lf.y0)))",
        "",
        "def sumLeafArea (lfs : List LeafBox) : Int := sumLeafAreaAcc lfs 0",
        "",
        "def checkPartition (lfs : List LeafBox) : Bool :=",
        "  let side := zSub sliceHiQ20 sliceLoQ20",
        "  let rootArea := zMul side side",
        "  listAll checkLeafInRoot lfs && zEq (sumLeafArea lfs) rootArea && allPairwiseDisjoint lfs",
        "",
        "def zeroMlp (m : MlpSpec) : MlpSpec :=",
        "  ⟨m.inDim, m.hidDim, m.outDim, listMap (fun r => listMap (fun _ => 0) r) m.w1, listMap (fun _ => 0) m.b1, listMap (fun r => listMap (fun _ => 0) r) m.w2, listMap (fun _ => 0) m.b2⟩",
        "",
        "def tamperIdx (delta : Int) : List Int → Nat → List Int",
        "  | [], _ => []",
        "  | x :: xs, n => match n with | 0 => zAdd x delta :: xs | k + 1 => x :: tamperIdx delta xs k",
        "",
        "def setIdx (val : Int) : List Int → Nat → List Int",
        "  | [], _ => []",
        "  | x :: xs, n => match n with | 0 => val :: xs | k + 1 => x :: setIdx val xs k",
        "",
        "def tamperRowCol (cIdx : Nat) (delta : Int) : List (List Int) → Nat → List (List Int)",
        "  | [], _ => []",
        "  | r :: rs, n => match n with | 0 => tamperIdx delta r cIdx :: rs | k + 1 => r :: tamperRowCol cIdx delta rs k",
        "",
        "def setRowCol (cIdx : Nat) (val : Int) : List (List Int) → Nat → List (List Int)",
        "  | [], _ => []",
        "  | r :: rs, n => match n with | 0 => setIdx val r cIdx :: rs | k + 1 => r :: setRowCol cIdx val rs k",
        "",
        "end Wave3KernelReplay",
        "",
    ])


def shard_plant_leaves(
    leaves: Sequence[Dict[str, Any]],
    leaves_per_shard: int,
) -> List[List[Dict[str, Any]]]:
    """Partition `leaves` into contiguous non-empty shards covering 100% of leaves."""
    if leaves_per_shard <= 0:
        raise ValueError("leaves_per_shard must be positive")
    if not leaves:
        raise ValueError("Cannot shard empty leaf list")
    return [list(leaves[i : i + leaves_per_shard]) for i in range(0, len(leaves), leaves_per_shard)]


def verify_shard_leaf_coverage(
    bundles: Mapping[str, PlantCertBundle],
    shard_plan: Mapping[str, Sequence[Sequence[Mapping[str, Any]]]],
) -> Tuple[bool, str]:
    """Fail-closed guard verifying that sharded leaf lists cover 100% of partition leaves with zero omissions."""
    for pname in PLANT_ORDER:
        if pname not in bundles or pname not in shard_plan:
            return False, f"missing_plant:{pname}"
        expected = list(bundles[pname].leaves)
        flattened: List[Mapping[str, Any]] = []
        for shard in shard_plan[pname]:
            if not shard:
                return False, f"empty_shard:{pname}"
            flattened.extend(shard)
        if len(flattened) != len(expected):
            return False, f"leaf_count_mismatch:{pname}:{len(flattened)}!={len(expected)}"
        for idx, (a, b) in enumerate(zip(flattened, expected)):
            if (
                int(a["x0_q20"]) != int(b["x0_q20"])
                or int(a["x1_q20"]) != int(b["x1_q20"])
                or int(a["y0_q20"]) != int(b["y0_q20"])
                or int(a["y1_q20"]) != int(b["y1_q20"])
                or str(a["status"]) != str(b["status"])
            ):
                return False, f"leaf_mismatch:{pname}:{idx}"
    return True, "full_100pct_leaf_coverage_ok"


def emit_wave3_sharded_lean4_certs(
    bundles: Mapping[str, PlantCertBundle],
    reports: Mapping[str, Mapping[str, Any]],
    *,
    leaves_per_shard_by_plant: Mapping[str, int] | None = None,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Emit 100%-leaf sharded pure-CIC_0 Lean v4.37.0 modules across all 3 unstable plants.

    Returns `(files_map, manifest)` where `files_map` maps `<Module>.lean` -> Lean source,
    and `manifest` enumerates every leaf shard, audit shard, and complete rollup theorem.
    """
    for pname in PLANT_ORDER:
        if not reports[pname]["ok"]:
            raise ValueError(f"Refusing to emit sharded Lean certs for unverified plant {pname}")

    lps_map = dict(DEFAULT_LEAVES_PER_SHARD_BY_PLANT)
    if leaves_per_shard_by_plant:
        lps_map.update(leaves_per_shard_by_plant)

    shard_plan: Dict[str, List[List[Dict[str, Any]]]] = {
        pname: shard_plant_leaves(bundles[pname].leaves, int(lps_map[pname]))
        for pname in PLANT_ORDER
    }
    cov_ok, cov_msg = verify_shard_leaf_coverage(bundles, shard_plan)
    if not cov_ok:
        raise ValueError(f"Shard coverage check failed: {cov_msg}")

    files: Dict[str, str] = {"Wave3KernelReplayCore.lean": emit_wave3_core_lean()}
    manifest_plants: Dict[str, Any] = {}
    all_export_targets: List[Dict[str, Any]] = []

    for pname in PLANT_ORDER:
        b = bundles[pname]
        rep = reports[pname]
        mut = rep["mutants"]
        pfx = PLANT_PREFIX[pname]
        mpfx = PLANT_MOD_PREFIX[pname]
        shards = shard_plan[pname]

        # 1. Per-plant Spec module
        spec_lines: List[str] = [
            "import Wave3KernelReplayCore",
            "",
            f"/-! Wave 3 {mpfx} Spec — Exact Q4.11 weights, pre-registered margins, and sharded partition leaves for {b.plant.label}. -/",
            "",
            "namespace Wave3KernelReplay",
            "",
            "set_option maxRecDepth 65536",
            "set_option maxHeartbeats 16000000",
            "",
        ]

        def _emit_mlp(def_name: str, m: Q411Mlp2) -> None:
            spec_lines.append(f"def {def_name} : MlpSpec where")
            spec_lines.append(f"  inDim := {m.in_dim}")
            spec_lines.append(f"  hidDim := {m.hid_dim}")
            spec_lines.append(f"  outDim := {m.out_dim}")
            spec_lines.append(f"  w1 := {_lmat(m.w1)}")
            spec_lines.append(f"  b1 := {_larr(m.b1)}")
            spec_lines.append(f"  w2 := {_lmat(m.w2)}")
            spec_lines.append(f"  b2 := {_larr(m.b2)}")
            spec_lines.append("")

        _emit_mlp(f"{pfx}Ctrl", b.ctrl)
        _emit_mlp(f"{pfx}ClfRes", b.clf_res)
        _emit_mlp(f"{pfx}CbfRes", b.cbf_res)

        spec_lines.extend([
            f"def {pfx}Spec : PlantSpec where",
            f"  dim := {b.plant.dim}",
            f"  actDim := {b.plant.act_dim}",
            f"  isCube := {'true' if b.plant.nl_kind == 'cube' else 'false'}",
            f"  kQ := {_li(b.plant.k_q_q20)}",
            f"  kNl := {_li(b.plant.k_nl_q20)}",
            f"  omegaNl := {_li(b.plant.omega_nl_q20)}",
            f"  kV := {_li(b.plant.k_v_q20)}",
            f"  kCpl := {_li(b.plant.k_cpl_q20)}",
            f"  cplShift := {b.plant.cpl_shift}",
            f"  bU := {_li(b.plant.b_u_q20)}",
            f"  pQQ := {_li(b.p_qq_q20)}",
            f"  pQV := {_li(b.p_qv_q20)}",
            f"  pVV := {_li(b.p_vv_q20)}",
            f"  rSafeSq := {_li(b.r_safe_sq_q20)}",
            f"  vBallMax := {_li(b.v_ball_max_q20)}",
            f"  rho := {_li(b.rho_q20)}",
            f"  gammaCbf := {_li(b.gamma_cbf_q20)}",
            f"  etaClf := {_li(b.eta_clf_q20)}",
            f"  etaCbf := {_li(b.eta_cbf_q20)}",
            f"  transRadQ := {_li(b.trans_rad_q_q20)}",
            f"  transRadV := {_li(b.trans_rad_v_q20)}",
            f"  rhoTrans := {_li(b.rho_trans_q20)}",
            f"  tauTrans := {_li(b.tau_trans_q20)}",
            f"  etaTransQ3 := {_li(b.eta_trans_q3)}",
            f"  ctrl := {pfx}Ctrl",
            f"  clfRes := {pfx}ClfRes",
            f"  cbfRes := {pfx}CbfRes",
            "",
        ])

        all_leaf_lits = [_lf_lit(lf) for lf in b.leaves]
        spec_lines.append(f"def {pfx}AllLeaves : List LeafBox := [")
        for i in range(0, len(all_leaf_lits), 4):
            chunk = ", ".join(all_leaf_lits[i : i + 4])
            comma = "," if i + 4 < len(all_leaf_lits) else ""
            spec_lines.append(f"  {chunk}{comma}")
        spec_lines.append("]")
        spec_lines.append("")

        shard_def_names: List[str] = []
        for s_idx, sh_leaves in enumerate(shards):
            s_name = f"{pfx}Shard{s_idx}Leaves"
            shard_def_names.append(s_name)
            sh_lits = [_lf_lit(lf) for lf in sh_leaves]
            spec_lines.append(f"def {s_name} : List LeafBox := [")
            for i in range(0, len(sh_lits), 4):
                chunk = ", ".join(sh_lits[i : i + 4])
                comma = "," if i + 4 < len(sh_lits) else ""
                spec_lines.append(f"  {chunk}{comma}")
            spec_lines.append("]")
            spec_lines.append("")

        spec_lines.append("end Wave3KernelReplay")
        spec_lines.append("")
        files[f"Wave3{mpfx}Spec.lean"] = "\n".join(spec_lines)

        # 2. Per-shard leaf verification modules (per-leaf theorems + listAll_cons so nanoda_lib frees TcCtx per leaf!)
        shard_mods: List[str] = []
        shard_thms: List[str] = []
        for s_idx, sh_leaves in enumerate(shards):
            mod_name = f"Wave3{mpfx}Shard{s_idx}"
            thm_short = f"{pfx}_shard_{s_idx}_forward_invariant_ok"
            thm_full = f"Wave3KernelReplay.{thm_short}"
            shard_mods.append(mod_name)
            shard_thms.append(thm_short)
            leaf_defs_and_thms: List[str] = []
            for l_idx, lf in enumerate(sh_leaves):
                lf_def = f"{pfx}S{s_idx}L{l_idx}"
                lf_thm = f"{pfx}_s{s_idx}_l{l_idx}_ok"
                leaf_defs_and_thms.append(f"def {lf_def} : LeafBox := {_lf_lit(lf)}")
                leaf_defs_and_thms.append(f"theorem {lf_thm} : checkLeaf {pfx}Spec {lf_def} false = true := rfl")
            cons_proof = "rfl"
            cons_list = "[]"
            for l_idx in range(len(sh_leaves) - 1, -1, -1):
                lf_def = f"{pfx}S{s_idx}L{l_idx}"
                lf_thm = f"{pfx}_s{s_idx}_l{l_idx}_ok"
                cons_proof = f"(listAll_cons (fun lf => checkLeaf {pfx}Spec lf false) {lf_def} ({cons_list}) {lf_thm} {cons_proof})"
                cons_list = f"{lf_def} :: ({cons_list})"
            files[f"{mod_name}.lean"] = "\n".join([
                f"import Wave3{mpfx}Spec",
                "",
                f"/-! Wave 3 {mpfx} Shard {s_idx} — Pure CIC_0 forward-invariance replay of {len(sh_leaves)} partition leaves for {b.plant.label}. -/",
                "",
                "namespace Wave3KernelReplay",
                "",
                "set_option maxRecDepth 65536",
                "set_option maxHeartbeats 16000000",
                "",
                *leaf_defs_and_thms,
                "",
                f"theorem {thm_short} : listAll (fun lf => checkLeaf {pfx}Spec lf false) {pfx}Shard{s_idx}Leaves = true :=",
                f"  {cons_proof}",
                "",
                "end Wave3KernelReplay",
                "",
            ])
            all_export_targets.append({
                "key": f"wave3_{pfx}_shard_{s_idx}",
                "plant": pname,
                "kind": "leaf_shard",
                "shard_index": s_idx,
                "leaf_count": len(sh_leaves),
                "module": mod_name,
                "decl": thm_full,
            })

        # 3. Per-plant Audit module (partition completeness + shard union == AllLeaves + IBP fail + 5/5 mutants incl. mutant_tube_escape!)
        audit_mod = f"Wave3{mpfx}Audit"
        ts_lf = b.leaves[rep["tightest_safe_idx"]]
        tu_lf = b.leaves[rep["tightest_unsafe_idx"]]
        m1_lf = b.leaves[mut["m1_leaf_idx"]]
        m2_lf = b.leaves[mut["m2_leaf_idx"]]
        m3_lf = b.leaves[mut["m3_pos_quad_idx"]]
        m5_lf = b.leaves[mut["m5_leaf_idx"]]
        k_c = b.plant.cpl_shift
        m1_delta = int(mut["m1_sign"]) * int(mut["m1_lsb"]) * Q_WEIGHT_STEP
        m1_idx = int(mut["m1_idx"])
        m2_r, m2_c, m2_s = mut["m2_coord"]
        m2_delta = int(m2_s) * int(mut["m2_lsb"]) * Q_WEIGHT_STEP

        if str(mut["m2_kind"]) == "w2":
            m2_spec_line = f"def {pfx}TamperWeight : PlantSpec := {{ {pfx}Spec with ctrl := {{ {pfx}Ctrl with w2 := tamperRowCol {m2_c} {_li(m2_delta)} {pfx}Ctrl.w2 {m2_r} }} }}"
        else:
            m2_spec_line = f"def {pfx}TamperWeight : PlantSpec := {{ {pfx}Spec with ctrl := {{ {pfx}Ctrl with w1 := tamperRowCol {m2_c} {_li(m2_delta)} {pfx}Ctrl.w1 {m2_r} }} }}"

        m5_w1_expr = f"setRowCol 0 0 (setRowCol 0 0 {pfx}Ctrl.w1 {2 * k_c}) {2 * k_c + 1}"
        audit_conjuncts = [
            f"checkPlantValid {pfx}Spec = true",
            f"checkPartition {pfx}AllLeaves = true",
            f"flattenShards [{', '.join(shard_def_names)}] = {pfx}AllLeaves",
            f"listLen {pfx}AllLeaves = {len(b.leaves)}",
            f"checkLeaf {pfx}Spec {pfx}TightestSafe true = false",
            f"checkLeaf {pfx}TamperBias {pfx}M1WitnessLeaf false = false",
            f"checkLeaf {pfx}TamperWeight {pfx}M2WitnessLeaf false = false",
            f"checkLeaf {pfx}DeadstickU0 {pfx}PosQuadSafe false = false",
            f"checkLeaf {pfx}Spec {pfx}ForgedUnsafeAsBall false = false",
            f"checkLeaf {pfx}MutantTubeEscape {pfx}TubeEscapeWitnessLeaf false = false",
        ]
        audit_proofs = [
            f"{pfx}_spec_and_schur_valid",
            f"{pfx}_partition_complete",
            f"{pfx}_shards_cover_all_leaves",
            f"{pfx}_leaf_count",
            f"{pfx}_naive_ibp_fails_witness",
            f"{pfx}_m1_bias_tamper_rejected",
            f"{pfx}_m2_weight_tamper_rejected",
            f"{pfx}_m3_deadstick_u0_rejected",
            f"{pfx}_m4_unsafe_breach_rejected",
            f"{pfx}_m5_tube_escape_rejected",
        ]
        extra_m5_line: List[str] = []
        if mut.get("m5_tube_escape_passes_clfcbf_only"):
            extra_m5_line.append(
                f"theorem {pfx}_m5_tube_escape_passes_clfcbf_only : checkLeafClfCbfOnly {pfx}MutantTubeEscape {pfx}TubeEscapeWitnessLeaf false = true := rfl"
            )
            audit_conjuncts.append(
                f"checkLeafClfCbfOnly {pfx}MutantTubeEscape {pfx}TubeEscapeWitnessLeaf false = true"
            )
            audit_proofs.append(f"{pfx}_m5_tube_escape_passes_clfcbf_only")

        files[f"{audit_mod}.lean"] = "\n".join([
            f"import Wave3{mpfx}Spec",
            "",
            f"/-! Wave 3 {mpfx} Audit — Partition completeness, 100% shard coverage, Naive IBP failure, and 5/5 tamper mutants for {b.plant.label}. -/",
            "",
            "namespace Wave3KernelReplay",
            "",
            "set_option maxRecDepth 65536",
            "set_option maxHeartbeats 16000000",
            "",
            f"def {pfx}TightestSafe : LeafBox := {_lf_lit(ts_lf)}",
            f"def {pfx}TightestUnsafe : LeafBox := {_lf_lit(tu_lf)}",
            f"def {pfx}M1WitnessLeaf : LeafBox := {_lf_lit(m1_lf)}",
            f"def {pfx}M2WitnessLeaf : LeafBox := {_lf_lit(m2_lf)}",
            f"def {pfx}PosQuadSafe : LeafBox := {_lf_lit(m3_lf)}",
            f"def {pfx}TubeEscapeWitnessLeaf : LeafBox := {_lf_lit(m5_lf)}",
            f"def {pfx}TamperBias : PlantSpec := {{ {pfx}Spec with ctrl := {{ {pfx}Ctrl with b2 := tamperIdx {_li(m1_delta)} {pfx}Ctrl.b2 {m1_idx} }} }}",
            m2_spec_line,
            f"def {pfx}DeadstickU0 : PlantSpec := {{ {pfx}Spec with ctrl := zeroMlp {pfx}Ctrl }}",
            f"def {pfx}ForgedUnsafeAsBall : LeafBox := {{ {pfx}TightestUnsafe with kind := 0 }}",
            f"def {pfx}MutantTubeEscape : PlantSpec := {{ {pfx}Spec with ctrl := {{ {pfx}Ctrl with w1 := {m5_w1_expr} }} }}",
            "",
            f"theorem {pfx}_spec_and_schur_valid : checkPlantValid {pfx}Spec = true := rfl",
            f"theorem {pfx}_partition_complete : checkPartition {pfx}AllLeaves = true := rfl",
            f"theorem {pfx}_shards_cover_all_leaves : flattenShards [{', '.join(shard_def_names)}] = {pfx}AllLeaves := rfl",
            f"theorem {pfx}_leaf_count : listLen {pfx}AllLeaves = {len(b.leaves)} := rfl",
            f"theorem {pfx}_naive_ibp_fails_witness : checkLeaf {pfx}Spec {pfx}TightestSafe true = false := rfl",
            f"theorem {pfx}_m1_bias_tamper_rejected : checkLeaf {pfx}TamperBias {pfx}M1WitnessLeaf false = false := rfl",
            f"theorem {pfx}_m2_weight_tamper_rejected : checkLeaf {pfx}TamperWeight {pfx}M2WitnessLeaf false = false := rfl",
            f"theorem {pfx}_m3_deadstick_u0_rejected : checkLeaf {pfx}DeadstickU0 {pfx}PosQuadSafe false = false := rfl",
            f"theorem {pfx}_m4_unsafe_breach_rejected : checkLeaf {pfx}Spec {pfx}ForgedUnsafeAsBall false = false := rfl",
            f"theorem {pfx}_m5_tube_escape_rejected : checkLeaf {pfx}MutantTubeEscape {pfx}TubeEscapeWitnessLeaf false = false := rfl",
            *extra_m5_line,
            "",
            f"theorem {pfx}_audit_cert :",
            "    " + " ∧\n    ".join(audit_conjuncts) + " :=",
            "  ⟨" + ", ".join(audit_proofs) + "⟩",
            "",
            "end Wave3KernelReplay",
            "",
        ])
        all_export_targets.append({
            "key": f"wave3_{pfx}_audit",
            "plant": pname,
            "kind": "audit_shard",
            "shard_index": -1,
            "leaf_count": len(b.leaves),
            "module": audit_mod,
            "decl": f"Wave3KernelReplay.{pfx}_audit_cert",
        })

        # 4. Per-plant Complete symbolic rollup module (proves `listAll checkLeaf AllLeaves = true` via `listAll_append`!)
        complete_mod = f"Wave3{mpfx}Complete"
        comp_imports = [f"import {audit_mod}"] + [f"import {m}" for m in shard_mods]
        # Build right-nested listAll_append chain matching `flattenShards [s0, s1, ..., s_{k-1}]`
        chain_expr = "rfl"
        for s_idx in range(len(shards) - 1, -1, -1):
            sh_thm = shard_thms[s_idx]
            rest_list = f"flattenShards [{', '.join(shard_def_names[s_idx + 1 :])}]"
            chain_expr = f"(listAll_append (fun lf => checkLeaf {pfx}Spec lf false) {pfx}Shard{s_idx}Leaves ({rest_list}) {sh_thm} {chain_expr})"
        files[f"{complete_mod}.lean"] = "\n".join([
            *comp_imports,
            "",
            f"/-! Wave 3 {mpfx} Complete — Symbolic pure CIC_0 composition: the checker accepts all {len(b.leaves)} partition leaves for {b.plant.label}. That the checker is right is not proved. -/",
            "",
            "namespace Wave3KernelReplay",
            "",
            f"theorem {pfx}_all_leaves_forward_invariant :",
            f"    listAll (fun lf => checkLeaf {pfx}Spec lf false) {pfx}AllLeaves = true :=",
            f"  Eq.subst (motive := fun l => listAll (fun lf => checkLeaf {pfx}Spec lf false) l = true)",
            f"    {pfx}_shards_cover_all_leaves",
            f"    {chain_expr}",
            "",
            f"theorem {pfx}_full_partition_forward_invariant_cert :",
            f"    checkPlantValid {pfx}Spec = true ∧",
            f"    checkPartition {pfx}AllLeaves = true ∧",
            f"    listAll (fun lf => checkLeaf {pfx}Spec lf false) {pfx}AllLeaves = true :=",
            f"  ⟨{pfx}_spec_and_schur_valid, {pfx}_partition_complete, {pfx}_all_leaves_forward_invariant⟩",
            "",
            "end Wave3KernelReplay",
            "",
        ])

        manifest_plants[pname] = {
            "prefix": pfx,
            "module_prefix": mpfx,
            "leaves_total": len(b.leaves),
            "shard_count": len(shards),
            "leaves_per_shard": int(lps_map[pname]),
            "spec_module": f"Wave3{mpfx}Spec",
            "audit_module": audit_mod,
            "audit_decl": f"Wave3KernelReplay.{pfx}_audit_cert",
            "complete_module": complete_mod,
            "complete_decl": f"Wave3KernelReplay.{pfx}_full_partition_forward_invariant_cert",
            "shard_modules": shard_mods,
            "shard_decls": [f"Wave3KernelReplay.{t}" for t in shard_thms],
            "spec_sha256": rep["spec_sha256"],
        }

    manifest = {
        "schema": SCHEMA_WAVE3_SHARDS_RECEIPT,
        "kernel_authority": KERNEL_AUTHORITY,
        "lean_version": LEAN_VERSION,
        "coverage_ok": cov_ok,
        "coverage_detail": cov_msg,
        "total_leaves": sum(len(bundles[p].leaves) for p in PLANT_ORDER),
        "total_leaf_shards": sum(len(shard_plan[p]) for p in PLANT_ORDER),
        "total_export_targets": len(all_export_targets),
        "plants": manifest_plants,
        "export_targets": all_export_targets,
    }
    return files, manifest


def emit_wave3_lean4_kernel_replay_cert(
    bundles: Dict[str, PlantCertBundle],
    reports: Dict[str, Dict[str, Any]],
) -> str:
    """Backwards-compatible single-string summary combining core + spec + audit + full leaf shards.

    For verification within Wasm/BDAG limits, use `emit_wave3_sharded_lean4_certs`.
    """
    files, _ = emit_wave3_sharded_lean4_certs(bundles, reports)
    # Concatenate cleanly with module headers stripped only for inspection convenience
    parts = [files["Wave3KernelReplayCore.lean"]]
    for pname in PLANT_ORDER:
        mpfx = PLANT_MOD_PREFIX[pname]
        parts.append(files[f"Wave3{mpfx}Spec.lean"])
        parts.append(files[f"Wave3{mpfx}Audit.lean"])
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Verification pipeline: Lean v4.37.0 and nanoda_lib check types, noetheron checks structure, hashes and flags
# ---------------------------------------------------------------------------

_NODE_KERNEL_3AXIS_RUNNER = r"""
const fs = require('node:fs');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');

const BROWSER_STACK_MB = (500 + 192) / 1024;

async function runInWorker({ wasmBytes, rawBytes, targetDecl }) {
  const { instance } = await WebAssembly.instantiate(wasmBytes, {
    env: { on_progress: () => {} },
  });
  const k = instance.exports;
  const enc = new TextEncoder();
  const dec = new TextDecoder();
  const tb = enc.encode(targetDecl);
  const ip = k.alloc(rawBytes.length);
  const tp = k.alloc(Math.max(1, tb.length));
  new Uint8Array(k.memory.buffer, ip, rawBytes.length).set(rawBytes);
  new Uint8Array(k.memory.buffer, tp, tb.length).set(tb);
  const t0 = performance.now();
  const packed = BigInt.asUintN(64, k.verify_ndjson(ip, rawBytes.length, tp, tb.length));
  const elapsedMs = performance.now() - t0;
  const peakMemBytes = k.memory.buffer.byteLength;
  const outPtr = Number(packed >> 32n);
  const outLen = Number(packed & 0xffffffffn);
  const report = JSON.parse(dec.decode(new Uint8Array(k.memory.buffer, outPtr, outLen).slice()));
  k.dealloc(ip, rawBytes.length);
  k.dealloc(tp, Math.max(1, tb.length));
  k.dealloc(outPtr, outLen);
  return {
    report,
    raw_bytes: rawBytes.length,
    peak_ram_mb: Math.round((peakMemBytes / (1000 * 1000)) * 100) / 100,
    wasm_elapsed_ms: Math.round(elapsedMs * 100) / 100,
  };
}

if (!isMainThread) {
  runInWorker(workerData).then(
    (res) => parentPort.postMessage({ ok: true, res }),
    (err) => parentPort.postMessage({ ok: false, err: String(err && err.stack ? err.stack : err) })
  );
} else {
  const [wasmPath, ndPath, targetDecl] = process.argv.slice(2);
  const wasmBytes = fs.readFileSync(wasmPath);
  const rawBytes = fs.readFileSync(ndPath);
  const w = new Worker(__filename, {
    workerData: { wasmBytes, rawBytes, targetDecl },
    resourceLimits: { stackSizeMb: BROWSER_STACK_MB },
  });
  w.once('message', (msg) => {
    if (!msg.ok) {
      process.stderr.write(msg.err + '\n');
      process.exit(1);
    }
    process.stdout.write(JSON.stringify(msg.res));
  });
  w.once('error', (err) => {
    process.stderr.write(String(err && err.stack ? err.stack : err) + '\n');
    process.exit(1);
  });
}
""".strip()


def _deterministic_gzip(raw: bytes) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=9, mtime=0) as gz:
        gz.write(raw)
    return buf.getvalue()


def _run_kernel_wasm_3axis(
    wasm_path: Path,
    ndjson_path: Path,
    target_decl: str,
    *,
    timeout_s: int = 60,
) -> Dict[str, Any]:
    node_bin = shutil.which("node")
    if not node_bin:
        raise RuntimeError("Node.js runtime not found for kernel.wasm 3-axis check")
    with tempfile.TemporaryDirectory(prefix="pp-w3-kwasm-") as td:
        script_p = Path(td) / "run_kernel_3axis.cjs"
        script_p.write_text(_NODE_KERNEL_3AXIS_RUNNER, encoding="utf-8")
        proc = subprocess.run(
            [node_bin, str(script_p), str(wasm_path), str(ndjson_path), target_decl],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_s,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"kernel.wasm 3-axis failed for {target_decl}: {(proc.stderr or proc.stdout)[:400]}")
    out = json.loads(proc.stdout)
    rep = out["report"]
    if rep.get("ok") is not True or rep.get("proves_target") is not True:
        raise RuntimeError(f"kernel.wasm ok/proves_target failed for {target_decl}: {rep.get('objection')}")
    chg = rep.get("changed_builtins")
    if not isinstance(chg, list) or len(chg) != 0:
        raise RuntimeError(f"kernel.wasm changed_builtins non-empty for {target_decl}: {chg!r}")
    if rep.get("axioms") or rep.get("zero_axioms") is not True:
        raise RuntimeError(f"kernel.wasm non-zero axioms for {target_decl}: {rep.get('axioms')}")
    raw_b = out.get("raw_bytes")
    ram_mb = out.get("peak_ram_mb")
    ms_v = out.get("wasm_elapsed_ms")
    if isinstance(raw_b, bool) or not isinstance(raw_b, int) or raw_b <= 0 or raw_b > WASM_RAW_MAX_BYTES:
        raise RuntimeError(f"kernel.wasm raw_bytes {raw_b!r} out of bounds for {target_decl}")
    if isinstance(ram_mb, bool) or not isinstance(ram_mb, (int, float)) or ram_mb <= 0 or float(ram_mb) > WASM_RAM_MAX_MB:
        raise RuntimeError(f"kernel.wasm peak_ram_mb {ram_mb!r} > {WASM_RAM_MAX_MB} for {target_decl}")
    if isinstance(ms_v, bool) or not isinstance(ms_v, (int, float)) or ms_v < 0 or float(ms_v) > WASM_TIME_MAX_MS:
        raise RuntimeError(f"kernel.wasm wasm_elapsed_ms {ms_v!r} > {WASM_TIME_MAX_MS} for {target_decl}")
    return out


def compile_and_verify_wave3_shards(
    bundles: Mapping[str, PlantCertBundle],
    reports: Mapping[str, Mapping[str, Any]],
    out_dir: Path,
    *,
    leaves_per_shard_by_plant: Mapping[str, int] | None = None,
    lean_bin: Path | None = None,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
    run_extra_lean_checkers: bool = True,
) -> Dict[str, Any]:
    """Compile all sharded pure-CIC_0 Lean v4.37.0 modules, export `.ndjson.gz` + `.bdag`,
    and cross-verify EVERY shard across:
      1. Stock Lean v4.37.0 empty-env (`CheckClosure.lean` + primitive-equation audit),
      2. Hardened `nanoda_lib 0.4.33` `kernel.wasm` (3-axis limits + 500 KB Chrome stack + `proves_target` + `changed_builtins == []`),
      3. `#![no_std]` `noetheron.wasm` (`rc == 0`, `flags == 0`, `bdag <= 2 MiB`),
      4. `guards/ndjson_pin.py --tier zero_axiom` + `guards/kernel_primitives.py`,
      5. Complete symbolic rollup modules (`Wave3<Plant>Complete.lean`) verified axiom-free in stock Lean v4.37.0.
    """
    lean = locate_lean(lean_bin)
    lean_dir = lean.parent
    leanexport = lean_dir / "leanexport"
    if not leanexport.is_file():
        raise RuntimeError(f"leanexport not found alongside {lean}")
    kwasm = kernel_wasm_path or resolve_default_kernel_wasm()
    nwasm = noetheron_wasm_path or resolve_default_noetheron_wasm()
    if kwasm is None or not kwasm.is_file():
        raise RuntimeError("Unable to locate hardened nanoda_lib kernel.wasm")
    if nwasm is None or not nwasm.is_file():
        raise RuntimeError("Unable to locate unmodified noetheron.wasm")

    files, manifest = emit_wave3_sharded_lean4_certs(
        bundles, reports, leaves_per_shard_by_plant=leaves_per_shard_by_plant
    )
    out_dir = out_dir.resolve()
    lean_out_dir = out_dir / "lean"
    closures_dir = out_dir / "closures"
    lean_out_dir.mkdir(parents=True, exist_ok=True)
    closures_dir.mkdir(parents=True, exist_ok=True)

    # Clean stale shard files from any prior run in out_dir
    for old_f in list(lean_out_dir.glob("Wave3*.lean")) + list(closures_dir.glob("wave3_*")):
        old_f.unlink(missing_ok=True)

    for fname, content in sorted(files.items()):
        assert_zero_pii(content, context=f"wave3_lean:{fname}")
        (lean_out_dir / fname).write_text(content, encoding="utf-8", newline="\n")

    con_ron = lean_dir / "con-ron"
    con_leche = lean_dir / "con-leche"

    with tempfile.TemporaryDirectory(prefix="pp-w3-build-") as td_s:
        td = Path(td_s)
        olean_dir = td / "oleans"
        olean_dir.mkdir()
        lean_check_build = td / "lean_check_build"
        lean_check_build.mkdir()
        runner = LeanRunner(lean, lean_check_build)

        env = {
            **os.environ,
            "PATH": f"{lean_dir}:{os.environ.get('PATH', '')}",
            "LEAN_PATH": str(olean_dir),
        }

        def _compile_mod(mod_name: str) -> float:
            t0 = time.perf_counter()
            src_p = lean_out_dir / f"{mod_name}.lean"
            out_p = olean_dir / f"{mod_name}.olean"
            cp = subprocess.run(
                [str(lean), f"--root={lean_out_dir}", "-o", str(out_p), str(src_p)],
                cwd=str(lean_out_dir),
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=180,
                check=False,
            )
            if cp.returncode != 0:
                raise RuntimeError(
                    f"Lean v{LEAN_VERSION} failed to compile {mod_name}.lean (rc={cp.returncode}):\n"
                    f"{(cp.stderr or cp.stdout)[:800]}"
                )
            return round(time.perf_counter() - t0, 3)

        compile_times: Dict[str, float] = {}
        compile_times["Wave3KernelReplayCore"] = _compile_mod("Wave3KernelReplayCore")
        with ThreadPoolExecutor(max_workers=4) as pool:
            spec_futs = {
                manifest["plants"][pname]["spec_module"]: pool.submit(
                    _compile_mod, manifest["plants"][pname]["spec_module"]
                )
                for pname in PLANT_ORDER
            }
            for mod_n, fut in spec_futs.items():
                compile_times[mod_n] = fut.result()
            shard_and_audit_mods: List[str] = []
            for pname in PLANT_ORDER:
                pinfo = manifest["plants"][pname]
                shard_and_audit_mods.extend(pinfo["shard_modules"])
                shard_and_audit_mods.append(pinfo["audit_module"])
            sa_futs = {m: pool.submit(_compile_mod, m) for m in shard_and_audit_mods}
            for mod_n, fut in sa_futs.items():
                compile_times[mod_n] = fut.result()
            comp_futs = {
                manifest["plants"][pname]["complete_module"]: pool.submit(
                    _compile_mod, manifest["plants"][pname]["complete_module"]
                )
                for pname in PLANT_ORDER
            }
            for mod_n, fut in comp_futs.items():
                compile_times[mod_n] = fut.result()

        # Verify zero axioms on all 3 complete symbolic rollup theorems directly via Lean
        complete_axiom_checks: Dict[str, List[str]] = {}
        for pname in PLANT_ORDER:
            pinfo = manifest["plants"][pname]
            probe_f = td / f"Probe_{pinfo['complete_module']}.lean"
            probe_f.write_text(
                f"import {pinfo['complete_module']}\n#print axioms {pinfo['complete_decl']}\n",
                encoding="utf-8",
            )
            cp = subprocess.run(
                [str(lean), str(probe_f)],
                cwd=str(td),
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=60,
                check=False,
            )
            out_txt = (cp.stdout or "") + "\n" + (cp.stderr or "")
            expected_msg = f"'{pinfo['complete_decl']}' does not depend on any axioms"
            if cp.returncode != 0 or expected_msg not in out_txt:
                raise RuntimeError(
                    f"Complete rollup {pinfo['complete_decl']} failed zero-axiom check: {out_txt[:400]}"
                )
            complete_axiom_checks[pname] = []

        # Export and check EVERY leaf shard and audit shard
        shard_receipts: List[Dict[str, Any]] = []
        for target in manifest["export_targets"]:
            key = target["key"]
            mod = target["module"]
            decl = target["decl"]

            pe = subprocess.run(
                [str(leanexport), mod, "--", decl],
                cwd=str(td),
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=120,
                check=False,
            )
            if pe.returncode != 0 or not pe.stdout.startswith(b'{"meta":'):
                raise RuntimeError(
                    f"leanexport failed for {key} ({mod} -- {decl}): {pe.stderr.decode('utf-8', 'replace')[:400]}"
                )
            raw_bytes = pe.stdout
            text = raw_bytes.decode("utf-8")

            # Stage 1: ndjson_pin --tier zero_axiom
            pin_rep = audit_closure(text.split("\n"), decl, tier="zero_axiom")
            if not pin_rep.get("policy_ok") or pin_rep.get("axioms_used") or pin_rep.get("quots_used") or pin_rep.get("opaques_used"):
                raise RuntimeError(f"ndjson_pin zero_axiom REJECTED {key}: {pin_rep}")

            # Stage 2: kernel_primitives
            prim = prepare_primitive_audit(text)
            if prim.violations or prim.string_literals:
                raise RuntimeError(f"kernel_primitives REJECTED {key}: violations={prim.violations} str={prim.string_literals}")

            # Write deterministic .ndjson.gz
            gz_bytes = _deterministic_gzip(raw_bytes)
            gz_path = closures_dir / f"{key}.ndjson.gz"
            gz_path.write_bytes(gz_bytes)

            # Stage 3 (Kernel 1): Stock Lean v4.37.0 empty-env CheckClosure.lean
            raw_tmp = td / f"{key}.ndjson"
            raw_tmp.write_text(prim.kernel_text, encoding="utf-8", newline="\n")
            check_pairs: List[Tuple[Path, str]] = []
            if prim.audit_targets:
                aud_tmp = td / f"{key}.audit.ndjson"
                aud_tmp.write_text(prim.audit_text, encoding="utf-8", newline="\n")
                check_pairs.append((aud_tmp, prim.audit_targets[-1]))
            check_pairs.append((raw_tmp, decl))
            lean_verdicts = runner.check(check_pairs)
            if len(lean_verdicts) != len(check_pairs):
                raise RuntimeError(
                    f"Stock Lean v{LEAN_VERSION} empty-env returned {len(lean_verdicts)} verdicts for {len(check_pairs)} targets on {key}"
                )
            for lv in lean_verdicts:
                if lv.get("accepted") is not True:
                    raise RuntimeError(f"Stock Lean v{LEAN_VERSION} empty-env REJECTED {key}: {lv}")
                if lv.get("axioms") != []:
                    raise RuntimeError(f"Stock Lean v{LEAN_VERSION} empty-env non-empty axioms on {key}: {lv.get('axioms')}")
                bup = lv.get("bool_universe_parameters")
                if isinstance(bup, bool) or bup != 0:
                    raise RuntimeError(f"Stock Lean v{LEAN_VERSION} empty-env unexpected bool_universe_parameters on {key}: {bup!r}")
            proof_verdict = lean_verdicts[-1]

            # Stage 4 (Kernel 2): Hardened nanoda_lib 0.4.33 kernel.wasm 3-axis + 500 KB Chrome stack
            raw_orig_tmp = td / f"{key}.orig.ndjson"
            raw_orig_tmp.write_bytes(raw_bytes)
            kw_out = _run_kernel_wasm_3axis(kwasm, raw_orig_tmp, decl)
            kw_rep = kw_out["report"]

            # Stage 5 (Kernel 3): Binary .bdag v0.1 + #![no_std] noetheron.wasm
            bdag_bytes, bdag_stats = export_ndjson_to_bdag(gz_path, mode="full")
            if len(bdag_bytes) > NOETHERON_BDAG_MAX_BYTES:
                raise RuntimeError(f"{key}: bdag_bytes {len(bdag_bytes)} > {NOETHERON_BDAG_MAX_BYTES}")
            bdag_path = closures_dir / f"{key}.bdag"
            bdag_path.write_bytes(bdag_bytes)
            nrec = verify_bdag_with_noetheron_wasm(bdag_bytes, noetheron_wasm_path=nwasm)
            nrc = nrec.get("rc")
            nflags = nrec.get("flags")
            if (
                nrec.get("ok") is not True
                or isinstance(nrc, bool) or nrc != 0
                or isinstance(nflags, bool) or nflags != 0
            ):
                raise RuntimeError(f"noetheron.wasm REJECTED {key}: {nrec}")

            # Optional Bonus Kernels 4 & 5: con-ron and con-leche from Lean v4.37.0 toolchain
            extra_checkers: Dict[str, str] = {}
            if run_extra_lean_checkers:
                for cname, cbin in (("con_ron", con_ron), ("con_leche", con_leche)):
                    if cbin.is_file():
                        cp_c = subprocess.run(
                            [str(cbin), "--verified", "--jobs=2", str(raw_orig_tmp)],
                            stdin=subprocess.DEVNULL,
                            capture_output=True,
                            text=True,
                            timeout=60,
                            check=False,
                        )
                        extra_checkers[cname] = "pass" if cp_c.returncode == 0 else f"rc={cp_c.returncode}"
                        if cp_c.returncode != 0:
                            raise RuntimeError(f"{cname} REJECTED {key}: {cp_c.stderr[:300]}")

            shard_receipts.append({
                "key": key,
                "plant": target["plant"],
                "kind": target["kind"],
                "shard_index": target["shard_index"],
                "leaf_count": target["leaf_count"],
                "module": mod,
                "decl": decl,
                "lean_compile_s": compile_times[mod],
                "raw_bytes": len(raw_bytes),
                "gz_bytes": len(gz_bytes),
                "gz_sha256": hashlib.sha256(gz_bytes).hexdigest(),
                "bdag_bytes": len(bdag_bytes),
                "bdag_sha256": hashlib.sha256(bdag_bytes).hexdigest(),
                "kernel_statement_and_type_cone_sha256": str(pin_rep["kernel_statement_and_type_cone_sha256"]),
                "primitives_law_checked": list(prim.law_checked),
                "primitives_deaccelerated": list(prim.deaccelerated),
                "lean_empty_env": {
                    "accepted": bool(proof_verdict["accepted"]),
                    "lean": str(proof_verdict["lean"]),
                    "axioms": list(proof_verdict["axioms"]),
                    "bool_universe_parameters": proof_verdict["bool_universe_parameters"],
                    "constants": int(proof_verdict["constants"]),
                    "kernel_ms": int(proof_verdict["kernel_ms"]),
                },
                "nanoda_kernel_wasm": {
                    "proves_target": bool(kw_rep["proves_target"]),
                    "zero_axioms": bool(kw_rep["zero_axioms"]),
                    "changed_builtins": list(kw_rep["changed_builtins"]),
                    "decls_checked": int(kw_rep["decls_checked"]),
                    "peak_ram_mb": float(kw_out["peak_ram_mb"]),
                    "wasm_elapsed_ms": float(kw_out["wasm_elapsed_ms"]),
                },
                "noetheron_wasm": {
                    "ok": bool(nrec["ok"]),
                    "rc": int(nrec["rc"]),
                    "flags": int(nrec["flags"]),
                    "h_sig_blake3": str(nrec["h_sig_blake3"]),
                    "wasm_elapsed_ms": float(nrec["wasm_elapsed_ms"]),
                },
                "extra_lean_checkers": extra_checkers,
            })

    receipt: Dict[str, Any] = {
        "schema": SCHEMA_WAVE3_SHARDS_RECEIPT,
        "kernel_authority": KERNEL_AUTHORITY,
        "lean_version": LEAN_VERSION,
        "kernel_wasm_sha256": hashlib.sha256(kwasm.read_bytes()).hexdigest(),
        "noetheron_wasm_sha256": hashlib.sha256(nwasm.read_bytes()).hexdigest(),
        "total_leaves_verified": sum(int(r["leaf_count"]) for r in shard_receipts if r["kind"] == "leaf_shard"),
        "total_leaf_shards": sum(1 for r in shard_receipts if r["kind"] == "leaf_shard"),
        "total_audit_shards": sum(1 for r in shard_receipts if r["kind"] == "audit_shard"),
        "all_shards_passed_3_kernels": len(shard_receipts) == len(manifest["export_targets"]),
        "max_raw_bytes": max(int(r["raw_bytes"]) for r in shard_receipts),
        "max_bdag_bytes": max(int(r["bdag_bytes"]) for r in shard_receipts),
        "max_peak_ram_mb": max(float(r["nanoda_kernel_wasm"]["peak_ram_mb"]) for r in shard_receipts),
        "max_wasm_elapsed_ms": max(float(r["nanoda_kernel_wasm"]["wasm_elapsed_ms"]) for r in shard_receipts),
        "max_noetheron_ms": max(float(r["noetheron_wasm"]["wasm_elapsed_ms"]) for r in shard_receipts),
        "complete_rollup_axioms": complete_axiom_checks,
        "plants": manifest["plants"],
        "shards": shard_receipts,
    }
    assert_zero_pii(json.dumps(receipt, sort_keys=True), context="wave3_shards_receipt")
    (out_dir / "wave3_verification_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return receipt


# ---------------------------------------------------------------------------
# Remote U3 Colab GPU Exporter Script (Pre-Registered Margins + Transverse Tube!)
# ---------------------------------------------------------------------------

def build_wave3_u3_gpu_exporter_script(
    *,
    sku_name: str,
    cu_hr: float,
    cu_cap: float = 12.0,
    max_hours: float = 1.5,
    fallback_reason: str = "",
    run_id: str = "wave3-ctrl-20261228",
    cegis_steps: int = 2400,
    remote_out_path: str = "/tmp/wave3_ctrl_export.json",
) -> str:
    preamble = _shared_telemetry_preamble(
        pool_key="u3",
        slot_label="U3",
        lanes=["CTRL-12D", "CTRL-16D", "CTRL-20D", "LEAN-REPLAY"],
        sku_name=sku_name,
        cu_hr=cu_hr,
        cu_cap=cu_cap,
        max_hours=max_hours,
        fallback_reason=fallback_reason,
        run_id=run_id,
    )
    body = f"""
REMOTE_OUT_PATH = {remote_out_path!r}
CEGIS_STEPS = {int(cegis_steps)}
print("[WAVE3-U3] Booting GPU Q4.11 STE-QAT + Pre-Registered Forward-Invariant CROWN Exporter (12D/16D/20D)...", flush=True)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(20261228)
np.random.seed(20261228)
print(f"[WAVE3-U3] PyTorch {{torch.__version__}} device={{DEVICE}} ({{torch.cuda.get_device_name(0) if DEVICE=='cuda' else 'cpu'}})", flush=True)

Q_SCALE = {Q_SCALE}
Q_WEIGHT_STEP = {Q_WEIGHT_STEP}
Q11_SCALE = {Q11_SCALE}
Q2 = Q_SCALE * Q_SCALE
Q3 = Q2 * Q_SCALE
Q4 = Q2 * Q2
Q6 = Q3 * Q3
DT_Q20 = {DT_Q20}
U_CLIP_Q20 = {U_CLIP_Q20}
SLICE_LO_Q20 = {SLICE_LO_Q20}
SLICE_HI_Q20 = {SLICE_HI_Q20}
TRANS_RAD_Q20 = {TRANS_RAD_Q20}

# Pre-registered margins & transverse-tube contract locked BEFORE training (NO post-hoc tightening!)
P_QQ_Q20 = {PREREGISTERED_P_QQ_Q20}
P_QV_Q20 = {PREREGISTERED_P_QV_Q20}
P_VV_Q20 = {PREREGISTERED_P_VV_Q20}
R_SAFE_Q20 = {PREREGISTERED_R_SAFE_SQ_Q20}
V_BALL_Q20 = {PREREGISTERED_V_BALL_MAX_Q20}
RHO_Q20 = {PREREGISTERED_RHO_Q20}
GAMMA_Q20 = {PREREGISTERED_GAMMA_CBF_Q20}
ETA_CLF_PREREG = {PREREGISTERED_ETA_CLF_Q20}
ETA_CBF_PREREG = {PREREGISTERED_ETA_CBF_Q20}
RHO_TRANS_Q20 = {PREREGISTERED_RHO_TRANS_Q20}
TAU_TRANS_Q20 = {PREREGISTERED_TAU_TRANS_Q20}
ETA_TRANS_Q3 = {PREREGISTERED_ETA_TRANS_Q3}
TRANS_RAD_Q_Q20 = {PREREGISTERED_TRANS_RAD_Q_Q20}
TRANS_RAD_V_Q20 = {PREREGISTERED_TRANS_RAD_V_Q20}

def ediv_floor(a, s): return a // s
def ediv_ceil(a, s): return (a + s - 1) // s
def iabs(x): return -x if x < 0 else x
def q11_from_float(x): return max(-16384, min(16383, int(round(max(-7.999, min(7.999, float(x))) * Q11_SCALE))))

def ste_q411(x):
    q = torch.round(torch.clamp(x, -7.999, 7.999) * float(Q11_SCALE)) / float(Q11_SCALE)
    return x + (q - x).detach()

PLANT_SPECS = {{
    "quadrotor3d12d": dict(label="12D Inverted-Hover Quadrotor", dim=12, act_dim=6, hid_dim=12, nl_kind="sin", k_q=1.65, k_nl=0.35, omega=1.8, k_v=0.18, k_cpl=0.22, cpl_shift=1, b_u=5.2, k_q_q20=1730150, k_nl_q20=367002, omega_q20=1887437, k_v_q20=188744, k_cpl_q20=230687, b_u_q20=5452595),
    "maglev3d16d": dict(label="16D Earnshaw-Repulsive MagLev", dim=16, act_dim=8, hid_dim=16, nl_kind="cube", k_q=1.85, k_nl=0.42, omega=1.0, k_v=0.20, k_cpl=0.18, cpl_shift=1, b_u=5.4, k_q_q20=1939866, k_nl_q20=440402, omega_q20=1048576, k_v_q20=209715, k_cpl_q20=188744, b_u_q20=5662310),
    "orbital20d": dict(label="20D L1/L2 Halo-Orbit", dim=20, act_dim=10, hid_dim=20, nl_kind="sin", k_q=1.55, k_nl=0.30, omega=1.6, k_v=0.16, k_cpl=0.15, cpl_shift=2, b_u=5.4, k_q_q20=1625293, k_nl_q20=314573, omega_q20=1677722, k_v_q20=167772, k_cpl_q20=157286, b_u_q20=5662310),
}}

class CompactQ411Net(nn.Module):
    def __init__(self, in_d, hid_d, out_d, *, zero_bias=False, nonneg_w2=False):
        super().__init__()
        self.in_d = in_d; self.hid_d = hid_d; self.out_d = out_d
        self.zero_bias = zero_bias; self.nonneg_w2 = nonneg_w2
        self.fc1 = nn.Linear(in_d, hid_d, bias=not zero_bias)
        self.fc2 = nn.Linear(hid_d, out_d, bias=not zero_bias)
        with torch.no_grad():
            nn.init.zeros_(self.fc1.weight); nn.init.zeros_(self.fc2.weight)
            if not zero_bias:
                nn.init.zeros_(self.fc1.bias); nn.init.zeros_(self.fc2.bias)

    def init_forward_invariant_split(self, sp, kp_init=1.65, kv_init=1.05):
        d = self.out_d
        kc = sp["k_cpl"] / sp["b_u"]
        with torch.no_grad():
            self.fc1.weight.zero_(); self.fc2.weight.zero_()
            if not self.zero_bias:
                self.fc1.bias.zero_(); self.fc2.bias.zero_()
            for k in range(d):
                cpl = (k - sp["cpl_shift"]) % d
                if k == 0:
                    # Principal slice DOF 0: genuine crossing ReLU kink for nonlinear compensation
                    self.fc1.weight[0, 0] = kp_init
                    self.fc1.weight[0, d] = kv_init
                    self.fc1.weight[0, cpl] = kc
                    self.fc1.weight[1, 0] = -kp_init
                    self.fc1.weight[1, d] = -kv_init
                    self.fc1.weight[1, cpl] = -kc
                    if not self.zero_bias:
                        self.fc1.bias[0] = 0.02
                        self.fc1.bias[1] = 0.02
                else:
                    # Transverse DOFs k>=1: shifted active ReLU pair with feedforward coupling cancellation
                    self.fc1.weight[2*k, k] = 0.5 * kp_init
                    self.fc1.weight[2*k, d+k] = 0.5 * kv_init
                    self.fc1.weight[2*k, cpl] = 0.5 * kc
                    self.fc1.weight[2*k+1, k] = -0.5 * kp_init
                    self.fc1.weight[2*k+1, d+k] = -0.5 * kv_init
                    self.fc1.weight[2*k+1, cpl] = -0.5 * kc
                    if not self.zero_bias:
                        self.fc1.bias[2*k] = 1.0
                        self.fc1.bias[2*k+1] = 1.0
                self.fc2.weight[k, 2*k] = -1.0
                self.fc2.weight[k, 2*k+1] = 1.0
            # Small smooth perturbation on DOF 0 so GPU STE-QAT learns nonlinear compensation
            self.fc1.weight[0:2, 0].add_(torch.randn(2, device=self.fc1.weight.device) * 0.04)
            self.fc1.weight[0:2, d].add_(torch.randn(2, device=self.fc1.weight.device) * 0.03)
            if not self.zero_bias:
                self.fc1.bias[0:2].add_(torch.randn(2, device=self.fc1.bias.device) * 0.015)

    def forward(self, x):
        w1 = ste_q411(self.fc1.weight)
        b1 = None if self.zero_bias else ste_q411(self.fc1.bias)
        w2_raw = torch.clamp(self.fc2.weight, min=0.0) if self.nonneg_w2 else self.fc2.weight
        w2 = ste_q411(w2_raw)
        b2 = None if self.zero_bias else ste_q411(self.fc2.bias)
        h = F.relu(F.linear(x, w1, b1))
        return F.linear(h, w2, b2)

    def export_q11(self):
        with torch.no_grad():
            w1 = [[q11_from_float(v) for v in row] for row in self.fc1.weight.detach().cpu().tolist()]
            b1 = [0] * self.hid_d if self.zero_bias else [q11_from_float(v) for v in self.fc1.bias.detach().cpu().tolist()]
            w2_t = torch.clamp(self.fc2.weight, min=0.0) if self.nonneg_w2 else self.fc2.weight
            w2 = [[q11_from_float(v) for v in row] for row in w2_t.detach().cpu().tolist()]
            b2 = [0] * self.out_d if self.zero_bias else [q11_from_float(v) for v in self.fc2.bias.detach().cpu().tolist()]
        return dict(in_dim=self.in_d, hid_dim=self.hid_d, out_dim=self.out_d, w1_q11=w1, b1_q11=b1, w2_q11=w2, b2_q11=b2)

def step_torch(sp, x, u):
    d = sp["act_dim"]; dt = 0.04
    q, v = x[:, :d], x[:, d:]
    nl = q * q * q if sp["nl_kind"] == "cube" else torch.sin(sp["omega"] * q)
    acc = sp["k_q"] * q + sp["k_nl"] * nl + sp["k_v"] * v + sp["k_cpl"] * torch.roll(q, sp["cpl_shift"], dims=1) + sp["b_u"] * u
    return torch.cat([q + dt * v, v + dt * acc], dim=1)

# Bit-exact integer CROWN + transverse-tube forward invariance verifier (mirrors host & Lean CIC_0!)
def crown_mlp_int(w1, b1, w2, b2, lo, hi):
    hid = len(w1); dim = len(lo); out_d = len(w2)
    xc = [ediv_floor(lo[i] + hi[i], 2) for i in range(dim)]
    rad = [max(xc[i] - lo[i], hi[i] - xc[i]) for i in range(dim)]
    lam_l = []; lam_u = []; off_u = []
    for j in range(hid):
        row = w1[j]; nl = b1[j] * Q_SCALE; nu = b1[j] * Q_SCALE
        for i in range(dim):
            w = row[i]
            if w >= 0: nl += w * lo[i]; nu += w * hi[i]
            else: nl += w * hi[i]; nu += w * lo[i]
        l1 = ediv_floor(nl, Q_SCALE); u1 = ediv_ceil(nu, Q_SCALE)
        if l1 >= 0: lam_l.append(Q_SCALE); lam_u.append(Q_SCALE); off_u.append(0)
        elif u1 <= 0: lam_l.append(0); lam_u.append(0); off_u.append(0)
        else:
            lu = ediv_floor(u1 * Q_SCALE, u1 - l1)
            ou1 = ediv_ceil(-lu * l1, Q_SCALE); ou2 = ediv_ceil(u1 * (Q_SCALE - lu), Q_SCALE)
            lam_u.append(lu); off_u.append(ou1 if ou1 >= ou2 else ou2); lam_l.append(lu)
    u_c = []; a_u = []; e_u = []; u_lo = []; u_hi = []
    for k in range(out_d):
        w2r = w2[k]; a_u_n = [0]*dim; a_l_n = [0]*dim; c_u_n = b2[k]*Q3; c_l_n = b2[k]*Q3
        for j in range(hid):
            w2v = w2r[j]
            if w2v == 0: continue
            w1r = w1[j]; b1j = b1[j]; luj = lam_u[j]; llj = lam_l[j]; ouj = off_u[j]
            if w2v > 0:
                c_u_n += w2v * (luj * Q_SCALE * b1j + Q2 * ouj); c_l_n += w2v * (llj * Q_SCALE * b1j)
                if luj:
                    fu = w2v * luj
                    for i in range(dim): a_u_n[i] += fu * w1r[i]
                if llj:
                    fl = w2v * llj
                    for i in range(dim): a_l_n[i] += fl * w1r[i]
            else:
                c_u_n += w2v * (llj * Q_SCALE * b1j); c_l_n += w2v * (luj * Q_SCALE * b1j + Q2 * ouj)
                if llj:
                    fu = w2v * llj
                    for i in range(dim): a_u_n[i] += fu * w1r[i]
                if luj:
                    fl = w2v * luj
                    for i in range(dim): a_l_n[i] += fl * w1r[i]
        ln = c_l_n; hn = c_u_n
        for i in range(dim):
            al = a_l_n[i]; au = a_u_n[i]
            ln += al * (lo[i] if al >= 0 else hi[i]); hn += au * (hi[i] if au >= 0 else lo[i])
        u_lo.append(ediv_floor(ln, Q3)); u_hi.append(ediv_ceil(hn, Q3))
        u0n = c_u_n + sum(a_u_n[i]*xc[i] for i in range(dim))
        l0n = c_l_n + sum(a_l_n[i]*xc[i] for i in range(dim))
        uck = ediv_floor(u0n + l0n, 2 * Q3)
        am = [ediv_floor(a_u_n[i] + a_l_n[i], 2 * Q2) for i in range(dim)]
        eu_n = iabs(u0n - uck*Q3) + sum(iabs(a_u_n[i] - am[i]*Q2)*rad[i] for i in range(dim))
        el_n = iabs(uck*Q3 - l0n) + sum(iabs(am[i]*Q2 - a_l_n[i])*rad[i] for i in range(dim))
        u_c.append(uck); a_u.append(am); e_u.append(ediv_ceil(max(eu_n, el_n), Q3) + 1)
    return u_c, a_u, e_u, u_lo, u_hi

def nl_enc_int(nl_kind, omega_q20, c, r):
    if nl_kind == "cube":
        f0 = ediv_floor(c*c*c, Q2); sl = ediv_floor(3*c*c, Q_SCALE); ac = iabs(c)
        return f0, sl, ediv_ceil(3*ac*r*r + r*r*r, Q2) + 2 + ediv_ceil(r, Q_SCALE)
    tc = ediv_floor(omega_q20 * c, Q_SCALE); rt = ediv_ceil(omega_q20 * r, Q_SCALE) + 1; atc = iabs(tc)
    tc2 = tc*tc; tc3 = tc2*tc; tc4 = tc2*tc2; tc5 = tc4*tc
    sin_c = tc - ediv_floor(tc3, 6*Q2) + ediv_floor(tc5, 120*Q4)
    cos_c = Q_SCALE - ediv_floor(tc2, 2*Q_SCALE) + ediv_floor(tc4, 24*Q3)
    sl = ediv_floor(omega_q20 * cos_c, Q_SCALE)
    atc6 = (atc*atc*atc)**2; atc7 = atc6 * atc
    err = ediv_ceil(atc7, 5040*Q6) + 2 + ediv_ceil(atc6*rt, 720*Q6) + ediv_ceil(2*rt, Q_SCALE) + ediv_ceil(rt*rt, 2*Q_SCALE) + 3 + ediv_ceil(r, Q_SCALE)
    return sin_c, sl, err

def quad_bounds_int(lo, hi, d, pqq, pqv, pvv):
    det = pqq * pvv - pqv * pqv; ls = 0; hs = 0
    for k in range(d):
        ql, qh = lo[k], hi[k]; vl, vh = lo[d+k], hi[d+k]
        vals = [pqq*ql*ql+2*pqv*ql*vl+pvv*vl*vl, pqq*ql*ql+2*pqv*ql*vh+pvv*vh*vh, pqq*qh*qh+2*pqv*qh*vl+pvv*vl*vl, pqq*qh*qh+2*pqv*qh*vh+pvv*vh*vh]
        hs += max(vals)
        qm = ql if ql > 0 else (-qh if qh < 0 else 0)
        vm = vl if vl > 0 else (-vh if vh < 0 else 0)
        c_lo = max(0, (det*qm*qm)//pvv, (det*vm*vm)//pqq)
        if pqv >= 0 and ((ql >= 0 and vl >= 0) or (qh <= 0 and vh <= 0)):
            c_lo = max(c_lo, min(vals))
        ls += c_lo
    return ediv_floor(ls, Q2), ediv_ceil(hs, Q2)

def corr_quad_pair_int(xc, rad, c_next, j_mat, e_next, d, pqq, pqv, pvv, r1, r2):
    dim = 2 * d
    def mp(v):
        o = [0]*dim
        for k in range(d): o[k] = pqq*v[k] + pqv*v[d+k]; o[d+k] = pqv*v[k] + pvv*v[d+k]
        return o
    pc = mp(c_next); px = mp(xc); xpx = sum(xc[i]*px[i] for i in range(dim))
    ct_v = Q_SCALE * sum(c_next[i]*pc[i] for i in range(dim))
    ct_1 = ct_v - r1 * xpx; ct_2 = ct_v - r2 * xpx
    lv = 0; l1 = 0; l2 = 0
    for i in range(dim):
        cpj = sum(pc[m]*j_mat[m][i] for m in range(dim) if j_mat[m][i])
        lv += iabs(2*cpj)*rad[i]; l1 += iabs(2*(cpj - r1*px[i]))*rad[i]; l2 += iabs(2*(cpj - r2*px[i]))*rad[i]
    pj = [[0]*dim for _ in range(dim)]
    for i in range(dim):
        for k in range(d):
            pj[k][i] = pqq*j_mat[k][i] + pqv*j_mat[d+k][i]; pj[d+k][i] = pqv*j_mat[k][i] + pvv*j_mat[d+k][i]
    qv5 = 0; q15 = 0; q25 = 0
    for i in range(dim):
        ri = rad[i]
        if ri == 0: continue
        for j in range(i, dim):
            rj = rad[j]
            if rj == 0: continue
            qvn = sum(pj[m][i]*j_mat[m][j] for m in range(dim) if j_mat[m][j])
            pij = (pqq if i < d else pvv) if i == j else (pqv if (i < d and j == i+d) else 0)
            qd1 = qvn - r1 * Q_SCALE * pij; qd2 = qvn - r2 * Q_SCALE * pij
            if i == j:
                rr = ri * ri
                if qvn > 0: qv5 += qvn * rr
                if qd1 > 0: q15 += qd1 * rr
                if qd2 > 0: q25 += qd2 * rr
            else:
                rr2 = 2 * ri * rj
                qv5 += iabs(qvn) * rr2; q15 += iabs(qd1) * rr2; q25 += iabs(qd2) * rr2
    mx = [iabs(c_next[m]) + ediv_ceil(sum(iabs(j_mat[m][i])*rad[i] for i in range(dim)), Q_SCALE) for m in range(dim)]
    apq, apqv, apv = iabs(pqq), iabs(pqv), iabs(pvv)
    eq4 = 0
    for k in range(d):
        mxq, mxv, eq, ev = mx[k], mx[d+k], e_next[k], e_next[d+k]
        eq4 += Q_SCALE * (2*(apq*mxq*eq + apqv*(mxq*ev + mxv*eq) + apv*mxv*ev) + (apq*eq*eq + 2*apqv*eq*ev + apv*ev*ev))
    return (
        ediv_ceil(ct_1 + l1 + eq4, Q3) + ediv_ceil(q15, Q4),
        ediv_ceil(ct_2 + l2 + eq4, Q3) + ediv_ceil(q25, Q4),
        ediv_ceil(ct_v + lv + eq4, Q3) + ediv_ceil(qv5, Q4),
    )

def check_trans_tube_int(d, dim, c_next, j_mat, e_next, rad, pqq, pqv, pvv):
    apq, apqv, apv = iabs(pqq), iabs(pqv), iabs(pvv)
    limit_q3 = TAU_TRANS_Q20 * Q2 - ETA_TRANS_Q3
    for k in range(1, d):
        j00, j01, j10, j11 = j_mat[k][k], j_mat[k][d+k], j_mat[d+k][k], j_mat[d+k][d+k]
        pj00 = pqq*j00 + pqv*j10; pj01 = pqq*j01 + pqv*j11
        pj10 = pqv*j00 + pvv*j10; pj11 = pqv*j01 + pvv*j11
        a00 = j00*pj00 + j10*pj10; a01 = j00*pj01 + j10*pj11; a11 = j01*pj01 + j11*pj11
        m00 = a00 - RHO_TRANS_Q20*Q_SCALE*pqq; m01 = a01 - RHO_TRANS_Q20*Q_SCALE*pqv; m11 = a11 - RHO_TRANS_Q20*Q_SCALE*pvv
        if not (m00 <= 0 and m11 <= 0 and m00*m11 - m01*m01 >= 0):
            return False
        wq = iabs(c_next[k]) + ediv_ceil(sum(iabs(j_mat[k][i])*rad[i] for i in range(dim) if i != k and i != d+k), Q_SCALE) + e_next[k]
        wv = iabs(c_next[d+k]) + ediv_ceil(sum(iabs(j_mat[d+k][i])*rad[i] for i in range(dim) if i != k and i != d+k), Q_SCALE) + e_next[d+k]
        jzq = ediv_ceil(iabs(j00)*rad[k] + iabs(j01)*rad[d+k], Q_SCALE)
        jzv = ediv_ceil(iabs(j10)*rad[k] + iabs(j11)*rad[d+k], Q_SCALE)
        ce = 2*(apq*jzq*wq + apqv*(jzq*wv + jzv*wq) + apv*jzv*wv) + (apq*wq*wq + 2*apqv*wq*wv + apv*wv*wv)
        if RHO_TRANS_Q20 * TAU_TRANS_Q20 * Q_SCALE + ce > limit_q3:
            return False
    return True

def eval_box_exact(sp, ctrl_q20, clf_q20, cbf_q20, x0, x1, y0, y1):
    dim = sp["dim"]; d = sp["act_dim"]
    lo = [-TRANS_RAD_Q_Q20]*d + [-TRANS_RAD_V_Q20]*d
    hi = [TRANS_RAD_Q_Q20]*d + [TRANS_RAD_V_Q20]*d
    lo[0], hi[0] = x0, x1; lo[d], hi[d] = y0, y1
    xc = [ediv_floor(lo[i]+hi[i], 2) for i in range(dim)]
    rad = [max(xc[i]-lo[i], hi[i]-xc[i]) for i in range(dim)]
    v_lo, v_hi = quad_bounds_int(lo, hi, d, P_QQ_Q20, P_QV_Q20, P_VV_Q20)
    _, _, _, cbf_lo_l, cbf_hi_l = crown_mlp_int(*cbf_q20, lo, hi)
    cbf_lo, cbf_hi = cbf_lo_l[0], cbf_hi_l[0]
    h_lo = R_SAFE_Q20 - v_hi + cbf_lo; h_hi = R_SAFE_Q20 - v_lo + cbf_hi
    if h_hi <= -ETA_CBF_PREREG:
        return "unsafe", dict(h_hi=h_hi, dv=None, dh=None)
    u_c, a_u, e_u, u_lo, u_hi = crown_mlp_int(*ctrl_q20, lo, hi)
    for k in range(d):
        if u_hi[k] <= U_CLIP_Q20 and u_lo[k] >= -U_CLIP_Q20: continue
        cl_lo = max(-U_CLIP_Q20, min(U_CLIP_Q20, u_lo[k])); cl_hi = max(-U_CLIP_Q20, min(U_CLIP_Q20, u_hi[k]))
        u_c[k] = ediv_floor(cl_lo + cl_hi, 2); a_u[k] = [0]*dim; e_u[k] = max(u_c[k]-cl_lo, cl_hi-u_c[k]) + 1
    c_next = [0]*dim; j_mat = [[0]*dim for _ in range(dim)]; e_next = [0]*dim
    for k in range(d):
        c_next[k] = xc[k] + ediv_floor(DT_Q20 * xc[d+k], Q_SCALE)
        j_mat[k][k] = Q_SCALE; j_mat[k][d+k] = DT_Q20; e_next[k] = 1
    j_round = 2 * sum(rad)
    for k in range(d):
        f0, fsl, ferr = nl_enc_int(sp["nl_kind"], sp["omega_q20"], xc[k], rad[k])
        cpl = (k - sp["cpl_shift"]) % d
        acc_c = ediv_floor(sp["k_q_q20"]*xc[k] + sp["k_nl_q20"]*f0 + sp["k_v_q20"]*xc[d+k] + sp["k_cpl_q20"]*xc[cpl] + sp["b_u_q20"]*u_c[k], Q_SCALE)
        c_next[d+k] = xc[d+k] + ediv_floor(DT_Q20 * acc_c, Q_SCALE)
        aj = [0]*dim
        aj[k] += sp["k_q_q20"] + ediv_floor(sp["k_nl_q20"]*fsl, Q_SCALE)
        aj[d+k] += sp["k_v_q20"]; aj[cpl] += sp["k_cpl_q20"]
        for i in range(dim):
            if a_u[k][i]: aj[i] += ediv_floor(sp["b_u_q20"]*a_u[k][i], Q_SCALE)
        for i in range(dim):
            j_mat[d+k][i] = ediv_floor(DT_Q20 * aj[i], Q_SCALE) + (Q_SCALE if i == d+k else 0)
        aerr = ediv_ceil(sp["k_nl_q20"]*ferr, Q_SCALE) + ediv_ceil(sp["b_u_q20"]*e_u[k], Q_SCALE) + 2 + ediv_ceil(rad[k], Q_SCALE)
        e_next[d+k] = ediv_ceil(DT_Q20 * aerr, Q_SCALE) + ediv_ceil(j_round, Q_SCALE) + 2
    nlo = [c_next[m] - (ediv_ceil(sum(iabs(j_mat[m][i])*rad[i] for i in range(dim)), Q_SCALE) + e_next[m]) for m in range(dim)]
    nhi = [c_next[m] + (ediv_ceil(sum(iabs(j_mat[m][i])*rad[i] for i in range(dim)), Q_SCALE) + e_next[m]) for m in range(dim)]
    slice_ok = (SLICE_LO_Q20 <= nlo[0] and nhi[0] <= SLICE_HI_Q20 and SLICE_LO_Q20 <= nlo[d] and nhi[d] <= SLICE_HI_Q20)
    trans_ok = check_trans_tube_int(d, dim, c_next, j_mat, e_next, rad, P_QQ_Q20, P_QV_Q20, P_VV_Q20)
    _, _, _, cx_lo, cx_hi = crown_mlp_int(*clf_q20, lo, hi)
    _, _, _, _, cn_hi = crown_mlp_int(*clf_q20, nlo, nhi)
    clf_diff = cn_hi[0] - ediv_floor(RHO_Q20 * cx_lo[0], Q_SCALE)
    _, _, _, cbn_lo, _ = crown_mlp_int(*cbf_q20, nlo, nhi)
    omg = Q_SCALE - GAMMA_Q20
    dv_q, dv_cbf_q, vn_q = corr_quad_pair_int(xc, rad, c_next, j_mat, e_next, d, P_QQ_Q20, P_QV_Q20, P_VV_Q20, RHO_Q20, omg)
    dv_tot = dv_q + clf_diff
    dh_lb = ediv_floor(GAMMA_Q20 * R_SAFE_Q20, Q_SCALE) - dv_cbf_q + (cbn_lo[0] - ediv_ceil(omg * cbf_hi, Q_SCALE))
    h_next_lo = R_SAFE_Q20 - vn_q + cbn_lo[0]
    if (v_hi + cx_hi[0]) <= V_BALL_Q20 and (vn_q + cn_hi[0]) <= V_BALL_Q20 and h_lo >= ETA_CBF_PREREG and h_next_lo >= ETA_CBF_PREREG and slice_ok and trans_ok:
        return "ball", dict(dv=dv_tot, dh=dh_lb, v_next=vn_q + cn_hi[0])
    if dv_tot <= -ETA_CLF_PREREG and dh_lb >= ETA_CBF_PREREG and slice_ok and trans_ok:
        return "safe", dict(dv=dv_tot, dh=dh_lb)
    return "split", dict(dv=dv_tot, dh=dh_lb, h_hi=h_hi)

def to_q20_tuple(q11_d):
    return (
        [[v*Q_WEIGHT_STEP for v in r] for r in q11_d["w1_q11"]],
        [v*Q_WEIGHT_STEP for v in q11_d["b1_q11"]],
        [[v*Q_WEIGHT_STEP for v in r] for r in q11_d["w2_q11"]],
        [v*Q_WEIGHT_STEP for v in q11_d["b2_q11"]],
    )

def train_and_export_plant(name, sp):
    dim = sp["dim"]; d = sp["act_dim"]; hid = sp["hid_dim"]
    print(f"[WAVE3-U3] Training {{name}} ({{dim}}D -> {{hid}} -> {{d}}) Q4.11 STE-QAT + Transverse-Tube CEGIS on {{DEVICE}}...", flush=True)
    pqq_f, pqv_f, pvv_f = 1.0, 0.25, 0.25
    r_safe_f = R_SAFE_Q20 / float(Q_SCALE)
    tau_f = TAU_TRANS_Q20 / float(Q_SCALE)

    ctrl = CompactQ411Net(dim, hid, d, zero_bias=False, nonneg_w2=False).to(DEVICE)
    ctrl.init_forward_invariant_split(sp, kp_init=1.65, kv_init=1.05)
    # Keep CLF/CBF residual MLPs compact & clean (zero-initialized small perturbations)
    clf_res = CompactQ411Net(dim, 4, 1, zero_bias=True, nonneg_w2=True).to(DEVICE)
    cbf_res = CompactQ411Net(dim, 4, 1, zero_bias=False, nonneg_w2=False).to(DEVICE)

    # Create mask keeping transverse block coupling-cancellation structure clean while optimizing DOF 0 nonlinearities
    trans_mask_w1 = torch.zeros_like(ctrl.fc1.weight)
    trans_mask_w1[0:2, 0] = 1.0
    trans_mask_w1[0:2, d] = 1.0
    trans_mask_w1[0:2, (0 - sp["cpl_shift"]) % d] = 1.0
    for k in range(1, d):
        cpl = (k - sp["cpl_shift"]) % d
        trans_mask_w1[2*k:2*k+2, k] = 1.0
        trans_mask_w1[2*k:2*k+2, d+k] = 1.0
        trans_mask_w1[2*k:2*k+2, cpl] = 1.0
    trans_mask_w2 = torch.zeros_like(ctrl.fc2.weight)
    for k in range(d):
        trans_mask_w2[k, 2*k:2*k+2] = 1.0

    opt = torch.optim.AdamW(list(ctrl.parameters()), lr=8e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CEGIS_STEPS, eta_min=5e-5)

    def eval_v_quad(x):
        q, v = x[:, :d], x[:, d:]
        return torch.sum(pqq_f * q * q + 2.0 * pqv_f * q * v + pvv_f * v * v, dim=1)

    def eval_v_trans(x):
        q, v = x[:, 1:d], x[:, d+1:]
        return pqq_f * q * q + 2.0 * pqv_f * q * v + pvv_f * v * v

    r_box_vec = torch.zeros((1, dim), device=DEVICE)
    r_box_vec[0, :d] = TRANS_RAD_Q_Q20 / float(Q_SCALE)
    r_box_vec[0, d:] = TRANS_RAD_V_Q20 / float(Q_SCALE)
    r_box_vec[0, 0] = 0.08
    r_box_vec[0, d] = 0.08

    def crown_eu_loss(net, x_b):
        w1 = ste_q411(net.fc1.weight)
        b1 = ste_q411(net.fc1.bias)
        w2 = ste_q411(net.fc2.weight)
        c1 = F.linear(x_b, w1, b1)
        rad1 = F.linear(r_box_vec, torch.abs(w1))
        l1 = c1 - rad1; u1 = c1 + rad1
        cross = (l1 < 0.0) & (u1 > 0.0)
        tri = torch.where(cross, (-l1 * u1) / torch.clamp(u1 - l1, min=1e-5), torch.zeros_like(l1))
        return F.linear(tri, torch.abs(w2)).mean()

    B = 4096
    for step in range(1, CEGIS_STEPS + 1):
        b_sl = int(B * 0.65); b_ad = B - b_sl
        x_sl = torch.zeros((b_sl, dim), device=DEVICE)
        x_sl[:, :d] = (torch.rand((b_sl, d), device=DEVICE) * 2.0 - 1.0) * (TRANS_RAD_Q_Q20 / float(Q_SCALE))
        x_sl[:, d:] = (torch.rand((b_sl, d), device=DEVICE) * 2.0 - 1.0) * (TRANS_RAD_V_Q20 / float(Q_SCALE))
        x_sl[:, 0] = (torch.rand(b_sl, device=DEVICE) * 2.0 - 1.0) * 0.95
        x_sl[:, d] = (torch.rand(b_sl, device=DEVICE) * 2.0 - 1.0) * 0.95

        x_ad = torch.zeros((b_ad, dim), device=DEVICE)
        x_ad[:, :d] = (torch.rand((b_ad, d), device=DEVICE) * 2.0 - 1.0) * (TRANS_RAD_Q_Q20 / float(Q_SCALE))
        x_ad[:, d:] = (torch.rand((b_ad, d), device=DEVICE) * 2.0 - 1.0) * (TRANS_RAD_V_Q20 / float(Q_SCALE))
        q_ad = (torch.rand(b_ad, device=DEVICE) * 2.0 - 1.0) * 0.85
        x_ad[:, 0] = q_ad
        x_ad[:, d] = -torch.sign(q_ad) * (0.05 + 0.70 * torch.rand(b_ad, device=DEVICE))
        x = torch.cat([x_sl, x_ad], dim=0)

        if step % 25 == 0:
            xa = x[:512].detach().clone().requires_grad_(True)
            for _ in range(3):
                ua = torch.clamp(ctrl(xa), -4.5, 4.5)
                xna = step_torch(sp, xa, ua)
                loss_a = (eval_v_quad(xna) - 0.96 * eval_v_quad(xa)).mean()
                g = torch.autograd.grad(loss_a, xa)[0]
                step_g = torch.zeros_like(xa)
                step_g[:, 0] = 0.05 * torch.sign(g[:, 0])
                step_g[:, d] = 0.05 * torch.sign(g[:, d])
                xa = torch.clamp(xa + step_g, -0.95, 0.95).detach().requires_grad_(True)
            x = torch.cat([x[512:], xa.detach()], dim=0)

        u = torch.clamp(ctrl(x), -4.5, 4.5)
        xn = step_torch(sp, x, u)
        vc = eval_v_quad(x); vn = eval_v_quad(xn)
        hc = r_safe_f - vc; hn = r_safe_f - vn
        vt_c = eval_v_trans(x); vt_n = eval_v_trans(xn)

        m_out = (vc > 0.03) & (vc < r_safe_f + 0.15)
        m_safe = vc < r_safe_f + 0.10
        loss_clf = F.relu(vn[m_out] - 0.955 * vc[m_out] + 0.003).mean() if m_out.any() else torch.tensor(0.0, device=DEVICE)
        loss_cbf = F.relu(-(hn - 0.875 * hc) + 0.003).mean()
        # Phase-slice forward containment loss: keep (q'_0, v'_0) strictly inside [-0.935, +0.935]^2
        loss_slice = (
            F.relu(torch.abs(xn[m_safe, 0]) - 0.935).mean()
            + F.relu(torch.abs(xn[m_safe, d]) - 0.935).mean()
        ) * 20.0 if m_safe.any() else torch.tensor(0.0, device=DEVICE)
        # Transverse-tube forward invariance loss (strict contraction V_k' <= 0.935 * V_k & <= 0.94 * tau)
        loss_trans = F.relu(vt_n - 0.935 * vt_c + 1e-6).mean() * 400.0 + F.relu(vt_n - 0.94 * tau_f).mean() * 400.0
        loss_u0 = (ctrl(torch.zeros((1, dim), device=DEVICE)) ** 2).mean()
        loss_u_sat = F.relu(torch.abs(ctrl(x)) - 3.9).pow(2).mean()
        loss_crown = crown_eu_loss(ctrl, x[:1024])
        # Anchor transverse biases near 1.0, keep DOF 0 kink crisp near 0.02, and cancel transverse coupling cleanly
        w1_q = ste_q411(ctrl.fc1.weight)
        b1_q = ste_q411(ctrl.fc1.bias)
        w2_q = ste_q411(ctrl.fc2.weight)
        cpl_terms = []
        zoff_terms = []
        for k_t in range(1, d):
            cpl_k = (k_t - sp["cpl_shift"]) % d
            eff_cpl = sp["k_cpl"] + sp["b_u"] * (w2_q[k_t, 2*k_t] * w1_q[2*k_t, cpl_k] + w2_q[k_t, 2*k_t+1] * w1_q[2*k_t+1, cpl_k])
            cpl_terms.append(eff_cpl * eff_cpl)
            zoff = w2_q[k_t, 2*k_t] * b1_q[2*k_t] + w2_q[k_t, 2*k_t+1] * b1_q[2*k_t+1]
            zoff_terms.append(zoff * zoff)
        loss_cpl_cancel = torch.stack(cpl_terms).mean() + torch.stack(zoff_terms).mean()
        loss_tbias = ((ctrl.fc1.bias[2:] - 1.0) ** 2).mean() + ((ctrl.fc1.bias[0:2] - 0.02) ** 2).mean() + (ctrl.fc2.bias ** 2).mean()
        loss = 6.0 * loss_clf + 3.0 * loss_cbf + 3.0 * loss_slice + 4.0 * loss_trans + 4.0 * loss_u0 + 2.0 * loss_u_sat + 6.0 * loss_crown + 2.0 * loss_tbias + 50.0 * loss_cpl_cancel
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(ctrl.parameters()), 1.5)
        opt.step()
        with torch.no_grad():
            ctrl.fc1.weight.mul_(trans_mask_w1)
            ctrl.fc2.weight.mul_(trans_mask_w2)
            ctrl.fc2.bias.zero_()
        sched.step()

    with torch.no_grad():
        xt = (torch.rand((65536, dim), device=DEVICE) * 2.0 - 1.0) * 0.78
        u0 = torch.zeros((65536, d), device=DEVICE)
        xnt = step_torch(sp, xt, u0)
        deadstick_div_pct = 100.0 * float((eval_v_quad(xnt) > eval_v_quad(xt)).float().mean().item())
        uc_eval = torch.clamp(ctrl(xt), -4.5, 4.5)
        xnc = step_torch(sp, xt, uc_eval)
        ctrl_contract_pct = 100.0 * float((eval_v_quad(xnc) < 0.96875 * eval_v_quad(xt)).float().mean().item())
    print(f"[WAVE3-U3] {{name}} trained: active_contract={{ctrl_contract_pct:.2f}}% vs deadstick_u0_div={{deadstick_div_pct:.2f}}%", flush=True)

    ctrl_d = ctrl.export_q11()
    clf_d = clf_res.export_q11()
    cbf_d = cbf_res.export_q11()
    ctrl_q20 = to_q20_tuple(ctrl_d)
    clf_q20 = to_q20_tuple(clf_d)
    cbf_q20 = to_q20_tuple(cbf_d)

    # Exact integer Back-Substituting CROWN BaB partition of [-0.95, +0.95]^2 at PRE-REGISTERED margins (NO post-hoc tightening!)
    n_grid = 8
    edges = [SLICE_LO_Q20 + ((SLICE_HI_Q20 - SLICE_LO_Q20) * i) // n_grid for i in range(n_grid + 1)]
    edges[0] = SLICE_LO_Q20; edges[-1] = SLICE_HI_Q20
    queue = [(edges[i], edges[i+1], edges[j], edges[j+1], 0) for i in range(n_grid) for j in range(n_grid)]
    leaves = []
    max_depth = 6
    while queue:
        x0, x1, y0, y1, dep = queue.pop(0)
        st, info = eval_box_exact(sp, ctrl_q20, clf_q20, cbf_q20, x0, x1, y0, y1)
        if st != "split":
            leaves.append(dict(x0_q20=x0, x1_q20=x1, y0_q20=y0, y1_q20=y1, status=st, dv_ub_q20=info.get("dv"), dh_lb_q20=info.get("dh"), h_hi_q20=info.get("h_hi")))
        elif dep < max_depth and (x1 - x0 > 4) and (y1 - y0 > 4):
            if (x1 - x0) >= (y1 - y0):
                xm = (x0 + x1) // 2
                queue.append((x0, xm, y0, y1, dep + 1)); queue.append((xm, x1, y0, y1, dep + 1))
            else:
                ym = (y0 + y1) // 2
                queue.append((x0, x1, y0, ym, dep + 1)); queue.append((x0, x1, ym, y1, dep + 1))
        else:
            leaves.append(dict(x0_q20=x0, x1_q20=x1, y0_q20=y0, y1_q20=y1, status="unknown", dv_ub_q20=info.get("dv"), dh_lb_q20=info.get("dh")))

    unk_cnt = sum(1 for lf in leaves if lf["status"] == "unknown")
    print(f"[WAVE3-U3] {{name}} CROWN BaB (PRE-REGISTERED margins): leaves={{len(leaves)}} (unknown={{unk_cnt}}) eta_clf={{ETA_CLF_PREREG}} eta_cbf={{ETA_CBF_PREREG}}", flush=True)

    emit_ws("ctrl_bab", {{
        "lane": "CTRL",
        "summary": f"Wave 3 GPU export {{name}}: {{len(leaves)}} exact Q4.11 forward-invariant CROWN leaves (unk={{unk_cnt}}, active={{ctrl_contract_pct:.1f}}%, u0_div={{deadstick_div_pct:.1f}}%)",
    }}, module="Wave3KernelReplay")

    return dict(
        plant=name,
        label=sp["label"],
        dim=dim,
        act_dim=d,
        hid_dim=hid,
        p_qq_q20=P_QQ_Q20,
        p_qv_q20=P_QV_Q20,
        p_vv_q20=P_VV_Q20,
        r_safe_sq_q20=R_SAFE_Q20,
        v_ball_max_q20=V_BALL_Q20,
        rho_q20=RHO_Q20,
        gamma_cbf_q20=GAMMA_Q20,
        eta_clf_q20=ETA_CLF_PREREG,
        eta_cbf_q20=ETA_CBF_PREREG,
        trans_rad_q20=TRANS_RAD_Q20,
        trans_rad_q_q20=TRANS_RAD_Q_Q20,
        trans_rad_v_q20=TRANS_RAD_V_Q20,
        rho_trans_q20=RHO_TRANS_Q20,
        tau_trans_q20=TAU_TRANS_Q20,
        eta_trans_q3=ETA_TRANS_Q3,
        ctrl=ctrl_d,
        clf_res=clf_d,
        cbf_res=cbf_d,
        deadstick_u0_div_pct=round(deadstick_div_pct, 2),
        active_ctrl_contract_pct=round(ctrl_contract_pct, 2),
        unknown_leaves=unk_cnt,
        leaves=leaves,
    )

results = {{}}
for pname in ("quadrotor3d12d", "maglev3d16d", "orbital20d"):
    if budget_exhausted():
        break
    results[pname] = train_and_export_plant(pname, PLANT_SPECS[pname])

hw = probe_gpu_hw()
export_doc = dict(
    schema={SCHEMA_WAVE3_EXPORT!r},
    run_id=RUN_ID,
    generated_at_utc=utc_now(),
    pool=SLOT_LABEL,
    sku=hw["gpu_name"] or SKU_NAME,
    cu_spent=est_cu(),
    elapsed_s=int(elapsed_s()),
    cegis_steps=CEGIS_STEPS,
    preregistered_margins=dict(
        rho_q20=RHO_Q20,
        gamma_cbf_q20=GAMMA_Q20,
        eta_clf_q20=ETA_CLF_PREREG,
        eta_cbf_q20=ETA_CBF_PREREG,
        rho_trans_q20=RHO_TRANS_Q20,
        tau_trans_q20=TAU_TRANS_Q20,
        eta_trans_q3=ETA_TRANS_Q3,
        trans_rad_q_q20=TRANS_RAD_Q_Q20,
        trans_rad_v_q20=TRANS_RAD_V_Q20,
    ),
    plants=results,
)
Path(REMOTE_OUT_PATH).write_text(json.dumps(export_doc, allow_nan=False), encoding="utf-8")
print(f"[WAVE3-U3] Exported {{REMOTE_OUT_PATH}} ({{Path(REMOTE_OUT_PATH).stat().st_size}} bytes) | CU={{est_cu()}}", flush=True)
"""
    return preamble + body


def bundle_from_export_plant_dict(d: Dict[str, Any]) -> PlantCertBundle:
    pname = str(d["plant"])
    if pname not in PLANTS:
        raise ValueError(f"Unknown plant: {pname}")
    return PlantCertBundle(
        plant=PLANTS[pname],
        ctrl=Q411Mlp2.from_compact_q11_dict(d["ctrl"]),
        clf_res=Q411Mlp2.from_compact_q11_dict(d["clf_res"]),
        cbf_res=Q411Mlp2.from_compact_q11_dict(d["cbf_res"]),
        p_qq_q20=int(d["p_qq_q20"]),
        p_qv_q20=int(d["p_qv_q20"]),
        p_vv_q20=int(d["p_vv_q20"]),
        r_safe_sq_q20=int(d["r_safe_sq_q20"]),
        v_ball_max_q20=int(d["v_ball_max_q20"]),
        rho_q20=int(d["rho_q20"]),
        gamma_cbf_q20=int(d["gamma_cbf_q20"]),
        eta_clf_q20=int(d["eta_clf_q20"]),
        eta_cbf_q20=int(d["eta_cbf_q20"]),
        trans_rad_q20=int(d.get("trans_rad_q20", TRANS_RAD_Q20)),
        leaves=tuple(d["leaves"]),
        trans_rad_q_q20=int(d.get("trans_rad_q_q20", PREREGISTERED_TRANS_RAD_Q_Q20)),
        trans_rad_v_q20=int(d.get("trans_rad_v_q20", PREREGISTERED_TRANS_RAD_V_Q20)),
        rho_trans_q20=int(d.get("rho_trans_q20", PREREGISTERED_RHO_TRANS_Q20)),
        tau_trans_q20=int(d.get("tau_trans_q20", PREREGISTERED_TAU_TRANS_Q20)),
        eta_trans_q3=int(d.get("eta_trans_q3", PREREGISTERED_ETA_TRANS_Q3)),
    )


def build_smoke_plant_bundle(plant_name: str = "quadrotor3d12d") -> PlantCertBundle:
    """Deterministic zero-dependency Q4.11 bundle with pre-registered margins & genuine forward invariance."""
    sp = PLANTS[plant_name]
    dim, d, hid = sp.dim, sp.act_dim, sp.hid_dim
    w1 = [[0] * dim for _ in range(hid)]
    b1 = [0] * hid
    w2 = [[0] * hid for _ in range(d)]
    b2 = [0] * d
    kp0 = quantize_float_to_q11(1.60) * Q_WEIGHT_STEP
    kv0 = quantize_float_to_q11(1.00) * Q_WEIGHT_STEP
    kc0 = quantize_float_to_q11(sp.k_cpl_q20 / sp.b_u_q20) * Q_WEIGHT_STEP
    kp_t = quantize_float_to_q11(0.80) * Q_WEIGHT_STEP
    kv_t = quantize_float_to_q11(0.50) * Q_WEIGHT_STEP
    kc_t = quantize_float_to_q11(0.5 * sp.k_cpl_q20 / sp.b_u_q20) * Q_WEIGHT_STEP
    b_kink0 = quantize_float_to_q11(0.02) * Q_WEIGHT_STEP
    b_trans = quantize_float_to_q11(1.00) * Q_WEIGHT_STEP

    for k in range(d):
        cpl = (k - sp.cpl_shift) % d
        if k == 0:
            w1[0][0] = kp0
            w1[0][d] = kv0
            w1[0][cpl] = kc0
            b1[0] = b_kink0
            w1[1][0] = -kp0
            w1[1][d] = -kv0
            w1[1][cpl] = -kc0
            b1[1] = b_kink0
        else:
            w1[2 * k][k] = kp_t
            w1[2 * k][d + k] = kv_t
            w1[2 * k][cpl] = kc_t
            b1[2 * k] = b_trans
            w1[2 * k + 1][k] = -kp_t
            w1[2 * k + 1][d + k] = -kv_t
            w1[2 * k + 1][cpl] = -kc_t
            b1[2 * k + 1] = b_trans
        w2[k][2 * k] = -Q_SCALE
        w2[k][2 * k + 1] = Q_SCALE

    ctrl = Q411Mlp2(
        dim, hid, d,
        tuple(tuple(r) for r in w1), tuple(b1),
        tuple(tuple(r) for r in w2), tuple(b2),
    )
    clf_res = Q411Mlp2(
        dim, 4, 1,
        tuple(tuple(0 for _ in range(dim)) for _ in range(4)),
        (0, 0, 0, 0),
        ((0, 0, 0, 0),),
        (0,),
    )
    cbf_res = Q411Mlp2(
        dim, 4, 1,
        tuple(tuple(0 for _ in range(dim)) for _ in range(4)),
        (0, 0, 0, 0),
        ((0, 0, 0, 0),),
        (0,),
    )
    base = PlantCertBundle(
        plant=sp,
        ctrl=ctrl,
        clf_res=clf_res,
        cbf_res=cbf_res,
        p_qq_q20=PREREGISTERED_P_QQ_Q20,
        p_qv_q20=PREREGISTERED_P_QV_Q20,
        p_vv_q20=PREREGISTERED_P_VV_Q20,
        r_safe_sq_q20=PREREGISTERED_R_SAFE_SQ_Q20,
        v_ball_max_q20=PREREGISTERED_V_BALL_MAX_Q20,
        rho_q20=PREREGISTERED_RHO_Q20,
        gamma_cbf_q20=PREREGISTERED_GAMMA_CBF_Q20,
        eta_clf_q20=PREREGISTERED_ETA_CLF_Q20,
        eta_cbf_q20=PREREGISTERED_ETA_CBF_Q20,
        trans_rad_q20=TRANS_RAD_Q20,
        leaves=(),
        trans_rad_q_q20=PREREGISTERED_TRANS_RAD_Q_Q20,
        trans_rad_v_q20=PREREGISTERED_TRANS_RAD_V_Q20,
        rho_trans_q20=PREREGISTERED_RHO_TRANS_Q20,
        tau_trans_q20=PREREGISTERED_TAU_TRANS_Q20,
        eta_trans_q3=PREREGISTERED_ETA_TRANS_Q3,
    )

    n_grid = 8
    edges = [SLICE_LO_Q20 + ((SLICE_HI_Q20 - SLICE_LO_Q20) * i) // n_grid for i in range(n_grid + 1)]
    edges[0] = SLICE_LO_Q20
    edges[-1] = SLICE_HI_Q20
    queue: List[Tuple[int, int, int, int, int]] = [
        (edges[i], edges[i + 1], edges[j], edges[j + 1], 0)
        for i in range(n_grid) for j in range(n_grid)
    ]
    leaves: List[Dict[str, Any]] = []
    while queue:
        x0, x1, y0, y1, dep = queue.pop(0)
        cand_u = {"x0_q20": x0, "x1_q20": x1, "y0_q20": y0, "y1_q20": y1, "status": "unsafe"}
        ru = verify_leaf_exact(base, cand_u, mode="crown")
        if ru["ok"]:
            leaves.append({**cand_u, "h_hi_q20": ru["h_hi_q20"]})
            continue
        cand_b = {"x0_q20": x0, "x1_q20": x1, "y0_q20": y0, "y1_q20": y1, "status": "ball"}
        rb = verify_leaf_exact(base, cand_b, mode="crown")
        if rb["ok"]:
            leaves.append({**cand_b, "dv_ub_q20": rb["dv_ub_q20"], "dh_lb_q20": rb["dh_lb_q20"]})
            continue
        cand_s = {"x0_q20": x0, "x1_q20": x1, "y0_q20": y0, "y1_q20": y1, "status": "safe"}
        rs = verify_leaf_exact(base, cand_s, mode="crown")
        if rs["ok"]:
            leaves.append({**cand_s, "dv_ub_q20": rs["dv_ub_q20"], "dh_lb_q20": rs["dh_lb_q20"]})
            continue
        if dep < 5 and (x1 - x0 > 4) and (y1 - y0 > 4):
            if (x1 - x0) >= (y1 - y0):
                xm = (x0 + x1) // 2
                queue.append((x0, xm, y0, y1, dep + 1))
                queue.append((xm, x1, y0, y1, dep + 1))
            else:
                ym = (y0 + y1) // 2
                queue.append((x0, x1, y0, ym, dep + 1))
                queue.append((x0, x1, ym, y1, dep + 1))
        else:
            leaves.append({**cand_s, "status": "unknown"})

    # Keep pre-registered margins unchanged (NO post-hoc tightening!).
    return PlantCertBundle(
        plant=sp,
        ctrl=ctrl,
        clf_res=clf_res,
        cbf_res=cbf_res,
        p_qq_q20=PREREGISTERED_P_QQ_Q20,
        p_qv_q20=PREREGISTERED_P_QV_Q20,
        p_vv_q20=PREREGISTERED_P_VV_Q20,
        r_safe_sq_q20=PREREGISTERED_R_SAFE_SQ_Q20,
        v_ball_max_q20=PREREGISTERED_V_BALL_MAX_Q20,
        rho_q20=PREREGISTERED_RHO_Q20,
        gamma_cbf_q20=PREREGISTERED_GAMMA_CBF_Q20,
        eta_clf_q20=PREREGISTERED_ETA_CLF_Q20,
        eta_cbf_q20=PREREGISTERED_ETA_CBF_Q20,
        trans_rad_q20=TRANS_RAD_Q20,
        leaves=tuple(leaves),
        trans_rad_q_q20=PREREGISTERED_TRANS_RAD_Q_Q20,
        trans_rad_v_q20=PREREGISTERED_TRANS_RAD_V_Q20,
        rho_trans_q20=PREREGISTERED_RHO_TRANS_Q20,
        tau_trans_q20=PREREGISTERED_TAU_TRANS_Q20,
        eta_trans_q3=PREREGISTERED_ETA_TRANS_Q3,
    )


def run_u3_gpu_export(
    *,
    out_export_json: Path,
    run_id: str,
    cegis_steps: int = 2400,
    cu_cap: float = 12.0,
    max_hours: float = 1.5,
) -> Dict[str, Any]:
    """Run U3 Colab GPU exporter using registered session `exp-eng-wave3-u3` and `paid_session.py` teardown."""
    ingest_token, sync_token = resolve_observatory_tokens()
    session = WAVE3_COLAB_SESSION
    remote_out = "/tmp/wave3_ctrl_export.json"
    with allocated_colab_session("u3", session, ["T4", "L4", "G4", "CPU"], cu_cap=cu_cap) as (slot, sku, fb):
        print(f"[WAVE3] Allocated {slot.upper()} session={session} sku={sku} ({SKU_CU_HR[sku]} CU/hr)", flush=True)
        script = build_wave3_u3_gpu_exporter_script(
            sku_name=f"{sku} ({slot.upper()})",
            cu_hr=SKU_CU_HR[sku],
            cu_cap=cu_cap,
            max_hours=max_hours,
            fallback_reason=fb,
            run_id=run_id,
            cegis_steps=cegis_steps,
            remote_out_path=remote_out,
        )
        rc = upload_and_exec_colab(
            slot=slot,
            session=session,
            script_text=script,
            ingest_token=ingest_token,
            sync_token=sync_token,
            tag=f"wave3_ctrl_{run_id}",
        )
        if rc != 0:
            raise RuntimeError(f"Wave 3 GPU export failed on {slot}/{session} (rc={rc})")
        out_export_json.parent.mkdir(parents=True, exist_ok=True)
        dl = subprocess.run(
            ["bitflux-colab", "--slot", slot, "--no-stream", "download", "-s", session, remote_out, str(out_export_json)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=90,
        )
        if dl.returncode != 0 or not out_export_json.is_file():
            raise RuntimeError(f"Failed downloading {remote_out} from {slot}/{session}: {dl.stderr}")
        return json.loads(out_export_json.read_text(encoding="utf-8"))


def build_lab_sweep_ctrl_payload(
    export_doc: Dict[str, Any],
    bundles: Dict[str, PlantCertBundle],
    reports: Dict[str, Dict[str, Any]],
    *,
    lean_verified: bool,
    lean_module: str = "Wave3KernelReplay",
    lean_elapsed_s: float = 0.0,
    shard_receipt: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Build scrubbed `#lab/sweep` Instrument 4 payload reflecting full-leaf sharded kernel verification."""
    systems_payload: Dict[str, Any] = {}
    total_leaves = 0
    for pname in PLANT_ORDER:
        b = bundles[pname]
        rep = reports[pname]
        raw_p = (export_doc.get("plants") or {}).get(pname) or {}
        total_leaves += rep["leaves_total"]
        bab_boxes = [
            {
                "x0": round(int(lf["x0_q20"]) / Q_SCALE, 5),
                "x1": round(int(lf["x1_q20"]) / Q_SCALE, 5),
                "y0": round(int(lf["y0_q20"]) / Q_SCALE, 5),
                "y1": round(int(lf["y1_q20"]) / Q_SCALE, 5),
                "status": str(lf["status"]),
            }
            for lf in b.leaves
        ]
        ibp_boxes = []
        for lf in b.leaves:
            st = str(lf["status"])
            if st == "safe":
                ri = verify_leaf_exact(b, lf, mode="ibp")
                st_i = "safe" if ri["ok"] else "unknown"
            else:
                st_i = st
            ibp_boxes.append({
                "x0": round(int(lf["x0_q20"]) / Q_SCALE, 5),
                "x1": round(int(lf["x1_q20"]) / Q_SCALE, 5),
                "y0": round(int(lf["y0_q20"]) / Q_SCALE, 5),
                "y1": round(int(lf["y1_q20"]) / Q_SCALE, 5),
                "status": st_i,
            })
        systems_payload[pname] = {
            "name": pname,
            "label": b.plant.label,
            "dim": b.plant.dim,
            "act_dim": b.plant.act_dim,
            "hid_dim": b.ctrl.hid_dim,
            "nl_kind": b.plant.nl_kind,
            "dt": round(b.plant.dt_q20 / Q_SCALE, 5),
            "u_clip": round(b.plant.u_clip_q20 / Q_SCALE, 4),
            "k_q": round(b.plant.k_q_q20 / Q_SCALE, 4),
            "k_nl": round(b.plant.k_nl_q20 / Q_SCALE, 4),
            "omega_nl": round(b.plant.omega_nl_q20 / Q_SCALE, 4),
            "k_v": round(b.plant.k_v_q20 / Q_SCALE, 4),
            "k_cpl": round(b.plant.k_cpl_q20 / Q_SCALE, 4),
            "cpl_shift": b.plant.cpl_shift,
            "b_u": round(b.plant.b_u_q20 / Q_SCALE, 4),
            "p_qq": round(b.p_qq_q20 / Q_SCALE, 4),
            "p_qv": round(b.p_qv_q20 / Q_SCALE, 4),
            "p_vv": round(b.p_vv_q20 / Q_SCALE, 4),
            "r_safe_sq": round(b.r_safe_sq_q20 / Q_SCALE, 4),
            "v_ball_max": round(b.v_ball_max_q20 / Q_SCALE, 4),
            "tau_trans": round(b.tau_trans_q20 / Q_SCALE, 6),
            "trans_rad_q": round(b.trans_rad_q_q20 / Q_SCALE, 5),
            "trans_rad_v": round(b.trans_rad_v_q20 / Q_SCALE, 5),
            "leaves_total": rep["leaves_total"],
            "leaves_safe": rep["leaves_safe"],
            "leaves_unsafe": rep["leaves_unsafe"],
            "leaves_ball": rep["leaves_ball"],
            "certified_pct": round(rep["crown_certified_pct"], 2),
            "forward_invariance_checked": bool(rep["forward_invariance_checked"]),
            "preregistered_contract_ok": bool(rep["preregistered_contract_ok"]),
            "crown_mean_ugap": rep["crown_mean_ugap"],
            "ibp_safe_passed": rep["ibp_safe_passed"],
            "ibp_safe_pct": rep["ibp_safe_pct"],
            "ibp_clfcbf_only_pct_at_preregistered_margin": rep["ibp_clfcbf_only_pct_at_preregistered_margin"],
            "ibp_mean_ugap": rep["ibp_mean_ugap"],
            "crown_vs_ibp_ugap_ratio": rep["crown_vs_ibp_ugap_ratio"],
            "deadstick_u0_div_pct": raw_p.get("deadstick_u0_div_pct"),
            "active_ctrl_contract_pct": raw_p.get("active_ctrl_contract_pct"),
            "mutants_killed": rep["mutants"]["killed"],
            "mutants_total": rep["mutants"]["total"],
            "mutants_killed_at_preregistered_margin": rep["mutants_killed_at_preregistered_margin"],
            "m5_tube_escape_killed": bool(rep["mutants"].get("m5_tube_escape_killed")),
            "leaves_next_state_in_region": rep["leaves_next_state_in_region"],
            "spec_sha256": rep["spec_sha256"],
            "ctrl_q11": b.ctrl.to_compact_q11_dict(),
            "bab_boxes": bab_boxes,
            "ibp_boxes": ibp_boxes,
        }

    q12 = systems_payload["quadrotor3d12d"]
    m16 = systems_payload["maglev3d16d"]
    o20 = systems_payload["orbital20d"]
    passed = sum(r["leaves_total"] - r["crown_failures"] for r in reports.values())
    killed = sum(r["mutants"]["killed"] for r in reports.values())
    planted = sum(r["mutants"]["total"] for r in reports.values())
    all_fwd = all(bool(r["forward_invariance_checked"]) for r in reports.values())
    if lean_verified and shard_receipt is not None and shard_receipt.get("all_shards_passed_3_kernels"):
        lean_leaves = int(shard_receipt["total_leaves_verified"])
    elif lean_verified and passed == total_leaves:
        lean_leaves = total_leaves
    else:
        lean_leaves = 0
    per_plant = " · ".join(
        f"{name} ({p['leaves_total']} leaves, {p['certified_pct']}%)"
        for name, p in (("12D Quad", q12), ("16D MagLev", m16), ("20D Orbital", o20))
    )
    fwd_phrase = (
        "On every safe/ball leaf the checker tests discrete-time CLF/CBF contraction, phase-slice containment and the transverse tube at margins fixed before the run. That the checker is right is not proved."
        if all_fwd
        else "Forward invariance is NOT established: the transverse tube is not checked on all leaves."
    )
    return {
        "status": "KERNEL_VERIFIED" if (lean_verified and lean_leaves == total_leaves and all_fwd) else "REPLAY_VERIFIED",
        "kernel_authority": 1 if (lean_verified and lean_leaves == total_leaves and all_fwd) else 0,
        "lean_toolchain": f"leanprover/lean4:v{LEAN_VERSION}",
        "lean_module": lean_module,
        "lean_axioms": 0,
        "lean_sorry": 0,
        "lean_compile_s": round(lean_elapsed_s, 2),
        "active_system": "quadrotor3d12d",
        "forward_invariance_checked": all_fwd,
        "preregistered_margins_locked": all(bool(r["preregistered_contract_ok"]) for r in reports.values()),
        "phase": (
            f"CROWN with margins fixed before the run: {per_plant} · {killed}/{planted} mutants killed "
            f"(incl. mutant_tube_escape) · checker accepts in Lean's kernel: {lean_leaves} of {total_leaves} leaves"
        ),
        "leaves_total": total_leaves,
        "leaves_checked_by_lean": lean_leaves,
        "certified_pct": round(100.0 * passed / max(1, total_leaves), 2),
        "cegis_steps": export_doc.get("cegis_steps"),
        "cegis_target": export_doc.get("cegis_steps"),
        "mutants_killed": killed,
        "mutants_total": planted,
        "bab_boxes": q12["bab_boxes"],
        "ibp_boxes": q12["ibp_boxes"],
        "systems": systems_payload,
        "readout": (
            f"Exact integer Q4.11 Back-Substituting CROWN passes {passed} of {total_leaves} leaves across 12D/16D/20D "
            f"at margins fixed before the run, with a smaller safe set than on 2026-12-21. The kernels of Lean v{LEAN_VERSION} and "
            f"nanoda_lib confirm that the checker accepts {lean_leaves} of them; an unsafe leaf only has to lie outside the safe set. {fwd_phrase} "
            f"At the same margins, naive IBP passes {q12['ibp_safe_pct']}%/"
            f"{m16['ibp_safe_pct']}%/{o20['ibp_safe_pct']}% of safe leaves "
            f"({q12['ibp_clfcbf_only_pct_at_preregistered_margin']}%/"
            f"{m16['ibp_clfcbf_only_pct_at_preregistered_margin']}%/"
            f"{o20['ibp_clfcbf_only_pct_at_preregistered_margin']}% on CLF/CBF-only)."
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave 3 GPU -> Sharded Pure-CIC_0 Lean v4.37.0 KernelReplay Loop")
    ap.add_argument("--mode", choices=("smoke", "gpu-export", "replay-emit", "verify-shards"), default="smoke")
    ap.add_argument("--export-json", type=Path, default=Path("/tmp/wave3_ctrl_export.json"))
    ap.add_argument("--certs-dir", type=Path, default=None)
    ap.add_argument("--report-out", type=Path, default=None)
    ap.add_argument("--run-id", default=time.strftime("wave3-ctrl-%Y%m%d-%H%M"))
    ap.add_argument("--cegis-steps", type=int, default=2400)
    args = ap.parse_args(argv)

    if args.mode == "smoke":
        bundles = {p: build_smoke_plant_bundle(p) for p in PLANT_ORDER}
        reports = {p: verify_plant_bundle_end_to_end(bundles[p]) for p in PLANT_ORDER}
        files, manifest = emit_wave3_sharded_lean4_certs(bundles, reports)
        for fname, src in files.items():
            assert_zero_pii(src, context=f"wave3_smoke:{fname}")
        shard_receipt = None
        if args.certs_dir is not None:
            shard_receipt = compile_and_verify_wave3_shards(bundles, reports, args.certs_dir)
        out = {
            "schema": SCHEMA_WAVE3_REPLAY,
            "mode": "smoke",
            "all_ok": all(r["ok"] for r in reports.values()),
            "reports": reports,
            "manifest": manifest,
            "shard_receipt": shard_receipt,
        }
        print(json.dumps(out, indent=2))
        return 0 if out["all_ok"] else 1

    if args.mode == "gpu-export":
        exit_on_sigterm()
        export_doc = run_u3_gpu_export(
            out_export_json=args.export_json,
            run_id=args.run_id,
            cegis_steps=args.cegis_steps,
        )
    else:
        export_doc = json.loads(args.export_json.read_text(encoding="utf-8"))

    bundles = {p: bundle_from_export_plant_dict(export_doc["plants"][p]) for p in PLANT_ORDER}
    reports = {p: verify_plant_bundle_end_to_end(bundles[p]) for p in PLANT_ORDER}
    all_ok = all(r["ok"] for r in reports.values())
    shard_receipt = None
    if all_ok and args.certs_dir is not None:
        if args.mode == "verify-shards" or args.mode == "gpu-export":
            shard_receipt = compile_and_verify_wave3_shards(bundles, reports, args.certs_dir)
        else:
            files, _ = emit_wave3_sharded_lean4_certs(bundles, reports)
            lean_dir = args.certs_dir / "lean"
            lean_dir.mkdir(parents=True, exist_ok=True)
            for fname, src in files.items():
                assert_zero_pii(src, context=f"wave3_lean:{fname}")
                (lean_dir / fname).write_text(src, encoding="utf-8", newline="\n")
    summary = {
        "schema": SCHEMA_WAVE3_REPLAY,
        "run_id": export_doc.get("run_id", args.run_id),
        "sku": export_doc.get("sku", ""),
        "cu_spent": export_doc.get("cu_spent", 0.0),
        "all_ok": all_ok,
        "reports": reports,
        "shard_receipt": shard_receipt,
    }
    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
