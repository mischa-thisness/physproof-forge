#!/usr/bin/env python3
"""ForgeFalsifier — Autonomous Tri-Ultra GPU Conjecture-Breaker & Pure-CIC_0 Counterexample Engine.

Pure Python >= 3.10 standard library core (`pyproject.toml` `dependencies = []`,
`KERNEL_AUTHORITY == 0`, zero PII / surnames / personal emails / local home paths / tokens).
All JAX GPU search runs strictly inside an ephemeral remote Colab script executed on idle
Colab `U2` (`--slot u2`, session `exp-falsifier-u2`, `JAX_ENABLE_X64=1` FP64 on `A100`
with `<= 12.0 CU` hard ceiling and dual-layer orphan-VM teardown).

Pipeline (Class-C GPU search -> Exact Rational/Algebraic Projection -> Class-A 0-Axiom CIC_0 Kernel):
  1. Hunt numerical counterexamples across 3 domains / 5 substantive mathematical conjectures:
       - Matrix Analysis (`loewner_square_nonmonotone`):
           False conjecture: forall A, B in Sym_2(R), 0 <= A <= B -> A^2 <= B^2.
       - Quantum Information (`i3322_qubit_ceiling_breach`):
           False conjecture: the 2-qubit maximum I_{3322} <= 1/4 holds across all finite-
           dimensional bipartite real projective quantum measurements (falsified over arbitrary
           dimension n by an exact rational 15-level staggered-block Pythagorean strategy,
           Pal & Vertesi PRA 82, 022116, 2010).
       - Quantum Information / Operator Theory (`kirkwood_dirac_positivity_breach`):
           False conjecture: forall density matrices rho >= 0 (Tr(rho)=1) and POVM effects
           0 <= E, F <= I, the real Kirkwood-Dirac quasiprobability Tr(rho E F) >= 0.
       - Symplectic Dynamics (`yoshida4_symplectic_stability_breach`):
           False conjecture: 4th-order symmetric Yoshida symplectic splitting S_4(h)
           (2*w1 + w0 = 1, 2*w1^3 + w0^3 = 0) stays linearly stable (|Tr(S_4(h))| <= 2)
           throughout Störmer-Verlet's stability window h in [0, 2].
       - Quantum Information (`werner_holevo_renyi5_multiplicativity_breach`):
           False conjecture: Rényi-5 minimum output entropy / max output 5-norm of the qutrit
           Werner-Holevo channel Phi_3 is multiplicative (Tr((Phi_3 x Phi_3)(rho_AB)^5) <=
           (max_sigma Tr(Phi_3(sigma)^5))^2 = (1/16)^2 = 1/256; breached by 43/10368 > 1/256,
           Werner & Holevo J. Math. Phys. 43, 4353, 2002).
  2. Snap continuous GPU violations via exact continued fractions + pure-stdlib LLL lattice
     basis reduction + exact stereographic rational sphere projection into exact integer /
     rational / Q(2^(1/3)) algebraic witnesses.
  3. Compile universal 0-axiom, zero-shortcut binary `Pos`/`BNat` `CIC_0` disproof certificates
     (`Conjecture -> False`, valid over every nontrivial ordered Q-algebra `Lifted.OrdRing`,
     including Q and R, with ZERO `Nat.add`/`Nat.mul`/`Nat.ble`/`Nat.beq` shortcuts and ZERO
     non-zero `natVal` literals) via `forge/cic0/`.
  4. Check every closure in six stages (the proof itself is type-checked by nanoda_lib and stock Lean only):
       - `guards/ndjson_pin.py --tier zero_axiom` (0 axioms, 0 Quot, 0 opaque, thm-only);
       - `guards/kernel_primitives.py` + `assert_zero_nat_shortcuts` (0 native Nat shortcuts);
       - Unmodified Rust `nanoda_lib 0.4.33` `kernel.wasm` (< 1 MiB raw, < 500 ms 1T);
       - Unmodified Rust `noetheron.wasm` via `forge/bdag_exporter.py` (structure,
         hashes and pure-CIC_0 flags, < 500 ms 1T; it does not type-check, so it is no evidence
         that the disproof is right);
       - Co-anchored with zero-Sorry binary Peano `.mm0`/`.mmb` + CakeML CNF/LPR via
         `forge/mm0_edag_coanchor.py`;
       - Second independent type checker: stock `Lean v4.37.0` C++ kernel (`CheckClosure.lean` empty-env
         0-axiom check + zero-Mathlib `RatFalsifier.lean` concrete Q instantiation).
  5. Exercise constructive tamper mutants fail-closed and stream live
     `[DISPATCH|breakthrough] COUNTEREXAMPLE KERNEL-VERIFIED` cards to
     `https://physproof.thisness.us/#live` (`room=lab`).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import datetime as dt
from fractions import Fraction
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Sequence

from campaigns.colab_runner import (
    COLAB_SKUS,
    FP64_ALLOWED_GPU_SKUS,
    MAX_GPU_TTL_MINUTES,
    CircuitBreakerTrippedError,
    SiblingSessionProtectionError,
    assert_safe_to_stop_session,
    is_protected_sibling_session,
    normalize_sku,
    render_in_vm_ttl_watchdog_script,
    validate_expedition_session_name,
)
from campaigns.fleet_arbiter import (
    PER_SLOT_RESERVE_FLOOR_CU,
    TENANT_PHYSPROOF,
    assert_cross_fleet_session_safe,
)
from campaigns.tri_ultra_swarm_runner import (
    list_slot_sessions,
    load_live_slot_states_from_bitflux,
)
from campaigns.paid_session import PaidSession, exit_on_sigterm, render_vm_watchdog
from forge.autophysis_stream import build_autophysis_payload, emit_autophysis_event
from forge.bdag_exporter import BDAG_MAGIC, export_ndjson_to_bdag
from functools import lru_cache
from forge.cic0.core import CicError, Decl, Env, Expr, L1, app as cic_app, const as cic_const
from forge.cic0.elab import Elaborator
from forge.cic0.export import export_closure
from forge.falsifier_lean_check import (
    FalsifierLeanCheckError,
    assert_lean_v437_verdict_clean,
    verify_falsifier_closure_with_lean,
)
from forge.lean_check import LeanCheckError, locate_lean
from forge.mm0_edag_coanchor import (
    MulLtClaim,
    build_bitblasted_cnf_and_lpr_for_cert,
    build_mm0_and_mmb,
)
from forge.nanoda_fastpath import (
    KernelRefusal,
    NanodaFastPathError,
    resolve_default_kernel_wasm,
    run_nanoda_kernel,
    verify_cic0_closure_with_nanoda,
)
from forge.werner_holevo_cic0 import (
    DEFAULT_BELL_WITNESS,
    WernerHolevoError,
    WernerHolevoWitness,
    assert_zero_nat_shortcuts,
    compile_werner_holevo_disproof,
    snap_werner_holevo_from_gpu,
    validate_werner_holevo_witness,
)
from guards.ndjson_pin import audit_closure
from guards.pple_receipt import assert_zero_pii

# ---------------------------------------------------------------------------
# Governance & Verification Constants (Fail-Closed)
# ---------------------------------------------------------------------------
SCHEMA_FALSIFIER_RECEIPT = "physproof-forge-falsifier/v1"
SCHEMA_FALSIFIER_WAVE2_RECEIPT = "physproof-forge-falsifier-wave2/v1"
KERNEL_AUTHORITY = 0

FALSIFIER_SLOT = "u2"
FALSIFIER_SESSION_NAME = "exp-falsifier-u2"
FALSIFIER_WAVE2_SESSION_NAME = "exp-eng-falsifier-u2"
FALSIFIER_MAX_CU_CAP: float = 12.0
FALSIFIER_WAVE2_MAX_CU_CAP: float = 240.0
FALSIFIER_WAVE2_TREASURY_FLOOR_CU: float = 3500.0
FALSIFIER_DEFAULT_TTL_MINUTES: int = 35
FALSIFIER_WAVE2_DEFAULT_TTL_MINUTES: int = 45
FALSIFIER_MAX_RAW_BYTES: int = 1024 * 1024  # < 1 MiB raw NDJSON
FALSIFIER_MAX_WASM_MS: float = 500.0        # < 500 ms 1T verification
FALSIFIER_LIVE_ROOM = "lab"

FALSIFIER_WAVE2_ALLOWED_PREFIXES: tuple[str, ...] = (
    "exp-eng-falsifier-",
    "exp-falsifier-",
)
FALSIFIER_WAVE2_PROTECTED_PREFIXES: tuple[str, ...] = (
    "pp-swarm-",
    "exp-sys-",
    "exp-eng-c3a-",
    "exp-eng-c2c4-",
    "exp-eng-wave3-",
    "exp-eng-bench-",
    "rung2-",
    "pi-lab-",
    "physproof",
    "pt-",
    "protopia-",
    "nb09",
    "nb10",
    "trailscan-",
    "vm-",
    "metal-",
)
I3322_WAVE2_MIN_DIM: int = 16
I3322_WAVE2_CEILING_NUM: int = 1001
I3322_WAVE2_CEILING_DEN: int = 4000

# Bitmask of forbidden non-CIC_0 flags in `noetheron-core-bdag`
# (CLASSICAL | QUOT | OPAQUE | PRUNED_BOUNDARY | CUSTOM_AXIOM)
NOETHERON_FORBIDDEN_CIC0_FLAGS = 0x003E

THEORY_DIR = Path(__file__).resolve().parent.parent / "forge" / "cic0" / "theory"

_SKU_TO_COLAB_FLAGS: dict[str, tuple[str, ...]] = {
    "a100": ("--gpu", "A100", "--high-mem"),
    "h100": ("--gpu", "H100"),
    "g4": ("--gpu", "G4"),
    "l4": ("--gpu", "L4"),
    "t4": ("--gpu", "T4"),
    "cpu-highram": ("--high-mem",),
}


class FalsifierError(ValueError):
    """Fail-closed exception for witness validation, governance, or verification failures."""


# ---------------------------------------------------------------------------
# Section 1: Pure-Stdlib Continued-Fraction + LLL Lattice & Stereographic Snapping
# ---------------------------------------------------------------------------
def snap_rational_cf(value: float, max_denominator: int = 256) -> Fraction:
    """Snap a finite float to the nearest exact rational via continued fractions."""
    if not math.isfinite(value):
        raise FalsifierError(f"Cannot snap non-finite float: {value!r}")
    if max_denominator < 1:
        raise FalsifierError(f"max_denominator must be >= 1, got {max_denominator}")
    return Fraction(value).limit_denominator(max_denominator)


def _vec_dot_q(u: Sequence[Fraction], v: Sequence[Fraction]) -> Fraction:
    return sum((a * b for a, b in zip(u, v)), Fraction(0))


def _gram_schmidt_q(basis: Sequence[Sequence[Fraction]]) -> tuple[list[list[Fraction]], list[list[Fraction]], list[Fraction]]:
    """Exact rational Gram-Schmidt orthogonalization over Q."""
    n = len(basis)
    dim = len(basis[0]) if n else 0
    ortho: list[list[Fraction]] = []
    mu: list[list[Fraction]] = [[Fraction(0)] * n for _ in range(n)]
    norms: list[Fraction] = []
    for i in range(n):
        v = list(basis[i])
        for j in range(i):
            if norms[j] == 0:
                mu[i][j] = Fraction(0)
            else:
                mu[i][j] = _vec_dot_q(basis[i], ortho[j]) / norms[j]
            v = [v[k] - mu[i][j] * ortho[j][k] for k in range(dim)]
        ortho.append(v)
        norms.append(_vec_dot_q(v, v))
    return ortho, mu, norms


def lll_reduce(
    basis: Sequence[Sequence[int | Fraction]],
    *,
    delta: Fraction = Fraction(3, 4),
    max_iters: int = 5000,
) -> list[list[Fraction]]:
    """Pure-stdlib exact Lenstra-Lenstra-Lovasz (LLL) lattice basis reduction over Q."""
    if not basis:
        return []
    b: list[list[Fraction]] = [[Fraction(x) for x in row] for row in basis]
    n = len(b)
    dim = len(b[0])
    ortho, mu, norms = _gram_schmidt_q(b)
    k = 1
    iters = 0
    while k < n and iters < max_iters:
        iters += 1
        # Size reduction
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > Fraction(1, 2):
                q_int = int(round(float(mu[k][j])))
                if q_int != 0:
                    b[k] = [b[k][c] - q_int * b[j][c] for c in range(dim)]
                    ortho, mu, norms = _gram_schmidt_q(b)
        # Lovasz condition
        if norms[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * norms[k - 1]:
            k += 1
        else:
            b[k], b[k - 1] = b[k - 1], b[k]
            ortho, mu, norms = _gram_schmidt_q(b)
            k = max(k - 1, 1)
    return b


def snap_vector_lll(
    values: Sequence[float],
    *,
    max_denominator: int = 64,
    scale_bits: int = 24,
) -> tuple[list[int], int]:
    """Simultaneous rational approximation of a float vector via LLL lattice reduction.

    Constructs the standard Lagarias simultaneous Diophantine approximation lattice:
      rows 0..d-1:  e_i * S
      row d:        [-round(v_0*S), ..., -round(v_{d-1}*S), S / M]
    Returns `(numerators, common_den)` with `1 <= common_den <= max_denominator`
    minimizing L-infinity error (falling back to CF common-denominator snapping if LLL
    exceeds `max_denominator`).
    """
    vals = [float(v) for v in values]
    if not vals:
        return [], 1
    if any(not math.isfinite(v) for v in vals):
        raise FalsifierError("Non-finite float encountered in snap_vector_lll")
    d = len(vals)
    scale = 1 << scale_bits
    scaled = [int(round(v * scale)) for v in vals]

    basis: list[list[Fraction]] = []
    for i in range(d):
        row = [Fraction(0)] * (d + 1)
        row[i] = Fraction(scale)
        basis.append(row)
    last_row = [Fraction(-s) for s in scaled] + [Fraction(scale, max(1, max_denominator))]
    basis.append(last_row)

    reduced = lll_reduce(basis)
    best_nums: list[int] | None = None
    best_den = 1
    best_err = float("inf")

    for row in reduced:
        q_exact = row[d] * max(1, max_denominator) / Fraction(scale)
        q_int = int(round(float(q_exact)))
        if q_int < 0:
            q_int = -q_int
            row = [-x for x in row]
        if 1 <= q_int <= max_denominator:
            nums = [int(round(v * q_int)) for v in vals]
            err = max(abs(nums[i] / q_int - vals[i]) for i in range(d))
            if err < best_err:
                best_err = err
                best_nums = nums
                best_den = q_int

    # Also test per-coordinate CF denominator candidates (often sharper for small d)
    for v in vals:
        q_cf = snap_rational_cf(v, max_denominator=max_denominator).denominator
        if 1 <= q_cf <= max_denominator:
            nums = [int(round(x * q_cf)) for x in vals]
            err = max(abs(nums[i] / q_cf - vals[i]) for i in range(d))
            if err < best_err:
                best_err = err
                best_nums = nums
                best_den = q_cf

    if best_nums is None:
        best_den = max_denominator
        best_nums = [int(round(v * best_den)) for v in vals]

    g = math.gcd(best_den, *best_nums)
    if g > 1:
        best_nums = [x // g for x in best_nums]
        best_den //= g
    return best_nums, best_den


def snap_unit_vector_stereographic(
    vec: Sequence[float],
    *,
    max_param_den: int = 32,
) -> tuple[list[int], int]:
    """Snap any unit vector `u in S^{n-1}(R)` to an EXACT rational unit vector `p / D`
    satisfying `sum(p_i^2) == D^2` identically via stereographic projection + LLL snapping.

    Chooses the coordinate pole furthest from +1 to keep stereographic coordinates bounded
    in `[-1, 1]` and avoid numerical blow-up near the north pole.
    """
    n = len(vec)
    if n < 2:
        raise FalsifierError("Unit vector dimension must be >= 2")
    raw = [float(x) for x in vec]
    norm = math.sqrt(sum(x * x for x in raw))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise FalsifierError("Cannot stereographically snap zero/non-finite vector")
    u = [x / norm for x in raw]

    # Pick pole index with smallest u[idx] (so 1 - u[idx] >= 1) to maximize conditioning
    pole_idx = min(range(n), key=lambda i: u[i])
    denom_pole = 1.0 - u[pole_idx]
    stereo = [u[i] / denom_pole for i in range(n) if i != pole_idx]

    p_nums, q = snap_vector_lll(stereo, max_denominator=max_param_den)
    sum_p2 = sum(p * p for p in p_nums)
    q2 = q * q
    D = sum_p2 + q2
    out = [0] * n
    out[pole_idx] = sum_p2 - q2
    j = 0
    for i in range(n):
        if i != pole_idx:
            out[i] = 2 * q * p_nums[j]
            j += 1

    g = math.gcd(D, *out)
    if g > 1:
        out = [x // g for x in out]
        D //= g
    if sum(x * x for x in out) != D * D:
        raise FalsifierError("Internal stereographic identity invariant violated")
    return out, D


# ---------------------------------------------------------------------------
# Section 2: Exact Witness Dataclasses & Fail-Closed Mathematical Validators
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LoewnerWitness:
    """Exact integer counterexample to Loewner monotonicity of X -> X^2 on Sym_2(R)."""

    # A = (1/den) * [[a00, a01], [a01, a11]], B = (1/den) * [[b00, b01], [b01, b11]]
    den: int
    a00: int
    a01: int
    a11: int
    b00: int
    b01: int
    b11: int
    vx: int
    vy: int


@dataclass(frozen=True)
class BlockProjectorSpec:
    """Compact exact integer specification of a symmetric block-diagonal `d x d` projector `P = (1/den) * M`.

    - `mode == "even"`: `(0,0) = corner`, followed by `(d-1)//2` 2x2 symmetric blocks at `(1,2), (3,4), ...`
    - `mode == "odd"`: `(d-1)//2` 2x2 symmetric blocks at `(0,1), (2,3), ...`, followed by `(d-1,d-1) = corner`
    """

    mode: str  # "even" | "odd"
    corner: int
    blocks: tuple[tuple[int, int, int], ...]  # ((a, b, d), ...)


@dataclass(frozen=True)
class I3322Witness:
    """Exact rational d-level (`d >= 12`, odd `d`, e.g. `d = 15`) counterexample to `I_{3322} <= 1/4`."""

    dim: int
    psi_den: int
    psi_diag: tuple[int, ...]  # length `dim`, sum(x^2) == psi_den^2
    a_den: int
    a_specs: tuple[BlockProjectorSpec, BlockProjectorSpec, BlockProjectorSpec]
    b_den: int
    b_specs: tuple[BlockProjectorSpec, BlockProjectorSpec, BlockProjectorSpec]
    # Optional explicit dense override (used by constructive tamper mutants to break block/projector invariants)
    a_mats_override: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None
    b_mats_override: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None


@dataclass(frozen=True)
class KirkwoodDiracWitness:
    """Exact rational counterexample to Kirkwood-Dirac quasiprobability positivity Tr(rho E F) >= 0."""

    rho_den: int
    rho: tuple[int, int, int]  # (a, b, d) for [[a, b], [b, d]]
    e_den: int
    e_mat: tuple[int, int, int]
    f_den: int
    f_mat: tuple[int, int, int]


@dataclass(frozen=True)
class Yoshida4Witness:
    """Exact rational step h = h_num / h_den in [0, 2] where exact Yoshida-4 has Tr(M4(h)) > 2."""

    h_num: int
    h_den: int


def _materialize_block_projector(dim: int, spec: BlockProjectorSpec) -> list[int]:
    """Materialize a `BlockProjectorSpec` into a dense row-major `dim x dim` integer matrix."""
    if dim < 3 or dim % 2 != 1:
        raise FalsifierError(f"Odd dimension >= 3 required for staggered block projector, got {dim}")
    expected_blks = (dim - 1) // 2
    if len(spec.blocks) != expected_blks:
        raise FalsifierError(f"Expected {expected_blks} 2x2 blocks for dim={dim}, got {len(spec.blocks)}")
    m = [0] * (dim * dim)
    if spec.mode == "even":
        m[0] = spec.corner
        for k, (a, b, d) in enumerate(spec.blocks):
            i = 1 + 2 * k
            m[i * dim + i] = a
            m[i * dim + (i + 1)] = b
            m[(i + 1) * dim + i] = b
            m[(i + 1) * dim + (i + 1)] = d
    elif spec.mode == "odd":
        for k, (a, b, d) in enumerate(spec.blocks):
            i = 2 * k
            m[i * dim + i] = a
            m[i * dim + (i + 1)] = b
            m[(i + 1) * dim + i] = b
            m[(i + 1) * dim + (i + 1)] = d
        m[(dim - 1) * dim + (dim - 1)] = spec.corner
    else:
        raise FalsifierError(f"Unknown block projector mode {spec.mode!r}")
    return m


def _mat_mul_int(dim: int, a: Sequence[int], b: Sequence[int]) -> list[int]:
    out = [0] * (dim * dim)
    for r in range(dim):
        r_off = r * dim
        for k in range(dim):
            ark = a[r_off + k]
            if ark == 0:
                continue
            k_off = k * dim
            for c in range(dim):
                bkc = b[k_off + c]
                if bkc != 0:
                    out[r_off + c] += ark * bkc
    return out


def _mat_trans_int(dim: int, a: Sequence[int]) -> list[int]:
    return [a[c * dim + r] for r in range(dim) for c in range(dim)]


def _sym2_sq_int(a: int, b: int, d: int) -> tuple[int, int, int]:
    return (a * a + b * b, a * b + b * d, b * b + d * d)


def _sym2_quad_int(a: int, b: int, d: int, vx: int, vy: int) -> int:
    return a * vx * vx + 2 * b * vx * vy + d * vy * vy


def _sym2_tr_triple_int(
    m1: tuple[int, int, int],
    m2: tuple[int, int, int],
    m3: tuple[int, int, int],
) -> int:
    a1, b1, d1 = m1
    a2, b2, d2 = m2
    a3, b3, d3 = m3
    p00 = a1 * a2 + b1 * b2
    p01 = a1 * b2 + b1 * d2
    p10 = b1 * a2 + d1 * b2
    p11 = b1 * b2 + d1 * d2
    return p00 * a3 + (p01 + p10) * b3 + p11 * d3


def validate_loewner_witness(w: LoewnerWitness) -> dict[str, Any]:
    """Fail-closed exact integer validation of a Loewner A <= B, A^2 </= B^2 counterexample."""
    if w.den < 1:
        raise FalsifierError(f"Loewner denominator must be >= 1, got {w.den}")
    # Check A >= 0 (strictly positive a00 > 0, det(A) >= 0)
    det_a = w.a00 * w.a11 - w.a01 * w.a01
    if w.a00 <= 0 or det_a < 0:
        raise FalsifierError(f"Loewner witness A is not certified PSD (a00={w.a00}, det_A={det_a})")
    # Check Delta = B - A >= 0
    da, db, dd = w.b00 - w.a00, w.b01 - w.a01, w.b11 - w.a11
    det_d = da * dd - db * db
    if da <= 0 or det_d < 0:
        raise FalsifierError(f"Loewner witness B - A is not certified PSD (da={da}, det_D={det_d})")
    # Compute v^T (B^2 - A^2) v (numerator over den^2)
    a2 = _sym2_sq_int(w.a00, w.a01, w.a11)
    b2 = _sym2_sq_int(w.b00, w.b01, w.b11)
    diff2 = (b2[0] - a2[0], b2[1] - a2[1], b2[2] - a2[2])
    q_val = _sym2_quad_int(diff2[0], diff2[1], diff2[2], w.vx, w.vy)
    if q_val >= 0:
        raise FalsifierError(
            f"Loewner witness fails to violate A^2 <= B^2: v^T(B^2-A^2)v * D^2 = {q_val} >= 0"
        )
    a2_q = _sym2_quad_int(a2[0], a2[1], a2[2], w.vx, w.vy)
    b2_q = _sym2_quad_int(b2[0], b2[1], b2[2], w.vx, w.vy)
    return {
        "conjecture_id": "loewner_square_nonmonotone",
        "domain": "Matrix Analysis",
        "det_a_scaled": det_a,
        "det_delta_scaled": det_d,
        "quad_b2_minus_a2_num": q_val,
        "quad_den": w.den * w.den,
        "quad_value_float": q_val / (w.den * w.den),
        "mm0_claim": MulLtClaim(
            name="falsifier_loewner_b2_lt_a2",
            a=b2_q,
            b=1,
            c=a2_q,
            d=1,
            description="Loewner counterexample exact quadratic breach v^T B^2 v < v^T A^2 v",
        ),
    }


def validate_i3322_witness(w: I3322Witness) -> dict[str, Any]:
    """Fail-closed exact rational validation of a d-level `I_{3322} > 1/4` quantum counterexample."""
    dim = int(w.dim)
    if dim < 3 or w.psi_den < 1 or w.a_den < 1 or w.b_den < 1 or len(w.psi_diag) != dim:
        raise FalsifierError("Invalid dimension, denominator, or state length in I3322Witness")
    frob_sq = sum(x * x for x in w.psi_diag)
    if frob_sq != w.psi_den * w.psi_den:
        raise FalsifierError(
            f"Bipartite state Psi is not unit norm: ||Psi||_F^2={frob_sq} != {w.psi_den**2}"
        )
    a_mats = (
        [list(m) for m in w.a_mats_override]
        if w.a_mats_override is not None
        else [_materialize_block_projector(dim, s) for s in w.a_specs]
    )
    b_mats = (
        [list(m) for m in w.b_mats_override]
        if w.b_mats_override is not None
        else [_materialize_block_projector(dim, s) for s in w.b_specs]
    )
    for label, d, mats in (("A", w.a_den, a_mats), ("B", w.b_den, b_mats)):
        if len(mats) != 3:
            raise FalsifierError(f"Expected 3 projectors for party {label}")
        for idx, m in enumerate(mats, start=1):
            if len(m) != dim * dim:
                raise FalsifierError(f"Invalid projector {label}{idx} size {len(m)} != {dim * dim}")
            if _mat_trans_int(dim, m) != list(m):
                raise FalsifierError(f"Projector {label}{idx} is not symmetric (P^T != P)")
            mm = _mat_mul_int(dim, m, m)
            dm = [d * x for x in m]
            if mm != dm:
                raise FalsifierError(f"Projector {label}{idx} is not idempotent (P^2 != P)")

    # Full dim x dim exact rational I_{3322} evaluation for Psi = diag(psi_diag) / psi_den
    dp2 = w.psi_den * w.psi_den
    def born_joint(am: Sequence[int], bm: Sequence[int]) -> Fraction:
        s = 0
        for i in range(dim):
            li = w.psi_diag[i]
            if li == 0:
                continue
            row_off = i * dim
            for j in range(dim):
                aij = am[row_off + j]
                bij = bm[row_off + j]
                if aij != 0 and bij != 0:
                    s += aij * bij * li * w.psi_diag[j]
        return Fraction(s, dp2 * w.a_den * w.b_den)

    def born_marg(pm: Sequence[int], pden: int) -> Fraction:
        s = sum(pm[i * dim + i] * w.psi_diag[i] * w.psi_diag[i] for i in range(dim))
        return Fraction(s, dp2 * pden)

    i3322 = (
        born_joint(a_mats[0], b_mats[0]) + born_joint(a_mats[0], b_mats[1]) + born_joint(a_mats[0], b_mats[2])
        + born_joint(a_mats[1], b_mats[0]) + born_joint(a_mats[1], b_mats[1]) - born_joint(a_mats[1], b_mats[2])
        + born_joint(a_mats[2], b_mats[0]) - born_joint(a_mats[2], b_mats[1])
        - born_marg(a_mats[0], w.a_den) - 2 * born_marg(b_mats[0], w.b_den) - born_marg(b_mats[1], w.b_den)
    )
    if i3322 <= Fraction(1, 4):
        raise FalsifierError(
            f"I3322 d={dim} witness does NOT exceed 2-qubit ceiling 1/4: {float(i3322):.10f} <= 0.25"
        )
    excess = i3322 - Fraction(1, 4)
    return {
        "conjecture_id": "i3322_qubit_ceiling_breach",
        "domain": "Quantum Information",
        "hilbert_dim": dim,
        "i3322_exact_num": i3322.numerator,
        "i3322_exact_den": i3322.denominator,
        "i3322_float": float(i3322),
        "excess_over_quarter": float(excess),
        "mm0_claim": MulLtClaim(
            name="falsifier_i3322_highdim_gt_quarter",
            a=1,
            b=i3322.denominator,
            c=4,
            d=i3322.numerator,
            description=f"Exact rational d={dim} projective I_{{3322}} violation exceeding 2-qubit ceiling 1/4",
        ),
    }


def validate_kirkwood_dirac_witness(w: KirkwoodDiracWitness) -> dict[str, Any]:
    """Fail-closed exact rational validation of a Kirkwood-Dirac Tr(rho E F) < 0 counterexample."""
    if w.rho_den < 1 or w.e_den < 1 or w.f_den < 1:
        raise FalsifierError("Kirkwood-Dirac denominators must be >= 1")
    ra, rb, rd = w.rho
    if ra + rd != w.rho_den:
        raise FalsifierError(f"Density matrix trace != 1: {ra}+{rd} != {w.rho_den}")
    det_r = ra * rd - rb * rb
    if ra <= 0 or det_r < 0:
        raise FalsifierError(f"Density matrix rho not certified PSD (ra={ra}, det={det_r})")
    for label, mat, d in (("E", w.e_mat, w.e_den), ("F", w.f_mat, w.f_den)):
        ma, mb, md = mat
        det_m = ma * md - mb * mb
        if ma <= 0 or det_m < 0:
            raise FalsifierError(f"POVM effect {label} not certified PSD (a={ma}, det={det_m})")
        ia, ib, id_ = d - ma, -mb, d - md
        det_im = ia * id_ - ib * ib
        if ia <= 0 or det_im < 0:
            raise FalsifierError(f"POVM complement I - {label} not certified PSD (a={ia}, det={det_im})")

    tr_num = _sym2_tr_triple_int(w.rho, w.e_mat, w.f_mat)
    tr_den = w.rho_den * w.e_den * w.f_den
    if tr_num >= 0:
        raise FalsifierError(
            f"Kirkwood-Dirac witness fails to produce negative quasiprobability: {tr_num}/{tr_den} >= 0"
        )
    # Split positive/negative parts for exact MulLtClaim: pos_sum < neg_sum
    pos_val = 0
    neg_val = -tr_num
    return {
        "conjecture_id": "kirkwood_dirac_positivity_breach",
        "domain": "Quantum Information",
        "rho_det_scaled": det_r,
        "kd_exact_num": tr_num,
        "kd_exact_den": tr_den,
        "kd_float": tr_num / tr_den,
        "mm0_claim": MulLtClaim(
            name="falsifier_kirkwood_dirac_negative",
            a=pos_val,
            b=1,
            c=neg_val,
            d=1,
            description="Kirkwood-Dirac full-rank qubit witness exact negative quasiprobability Tr(rho E F) < 0",
        ),
    }


def _cubic_add(x: tuple[int, int, int], y: tuple[int, int, int]) -> tuple[int, int, int]:
    return (x[0] + y[0], x[1] + y[1], x[2] + y[2])


def _cubic_sub(x: tuple[int, int, int], y: tuple[int, int, int]) -> tuple[int, int, int]:
    return (x[0] - y[0], x[1] - y[1], x[2] - y[2])


def _cubic_mul(x: tuple[int, int, int], y: tuple[int, int, int]) -> tuple[int, int, int]:
    # Multiply in Z[c] / (c^3 - 2)
    a0, a1, a2 = x
    b0, b1, b2 = y
    return (
        a0 * b0 + 2 * (a1 * b2 + a2 * b1),
        a0 * b1 + a1 * b0 + 2 * a2 * b2,
        a0 * b2 + a1 * b1 + a2 * b0,
    )


def _cubic_scale(k: int, x: tuple[int, int, int]) -> tuple[int, int, int]:
    return (k * x[0], k * x[1], k * x[2])


def _cmat2_mul(
    A: tuple[tuple[int, int, int], ...],
    B: tuple[tuple[int, int, int], ...],
) -> tuple[tuple[int, int, int], ...]:
    return (
        _cubic_add(_cubic_mul(A[0], B[0]), _cubic_mul(A[1], B[2])),
        _cubic_add(_cubic_mul(A[0], B[1]), _cubic_mul(A[1], B[3])),
        _cubic_add(_cubic_mul(A[2], B[0]), _cubic_mul(A[3], B[2])),
        _cubic_add(_cubic_mul(A[2], B[1]), _cubic_mul(A[3], B[3])),
    )


def _yoshida4_trace_excess_cubic(h_num: int, h_den: int) -> tuple[tuple[int, int, int], int]:
    """Compute exact `S^9 * (Tr(M4(h)) - 2)` in Z[2^(1/3)] with `S = 12 * h_den`."""
    S = 12 * h_den
    S2 = S * S
    S3 = S2 * S
    # half * w1 * h = p * (4 + 2c + c^2) / (12 q)
    # half * w0 * h = p * (-2 - 4c - 2c^2) / (12 q)
    ht1 = (4 * h_num, 2 * h_num, h_num)
    ht0 = (-2 * h_num, -4 * h_num, -2 * h_num)

    def s2_scaled(ht: tuple[int, int, int]) -> tuple[tuple[int, int, int], ...]:
        ht2 = _cubic_mul(ht, ht)
        ht3 = _cubic_mul(ht2, ht)
        m00 = _cubic_sub((S3, 0, 0), _cubic_scale(2 * S, ht2))
        m01 = _cubic_scale(2 * S2, ht)
        m10 = _cubic_sub(_cubic_scale(2, ht3), _cubic_scale(2 * S2, ht))
        return (m00, m01, m10, m00)

    M1 = s2_scaled(ht1)
    M0 = s2_scaled(ht0)
    M4 = _cmat2_mul(_cmat2_mul(M1, M0), M1)
    tr = _cubic_add(M4[0], M4[3])
    S9 = S3 * S3 * S3
    excess = _cubic_sub(tr, (2 * S9, 0, 0))
    return excess, S9


def validate_yoshida4_witness(w: Yoshida4Witness) -> dict[str, Any]:
    """Fail-closed exact algebraic Z[2^(1/3)] validation of a Yoshida-4 stability breach.

    Uses the exact closed-form symplectic monodromy identity over every ordered Q-algebra:
        Tr(M4(h)) - 2 = 2 * s * (c * (c - 1)^2 * s^2 + c * (4*c - 5) * s - (2 - c)^2)
    where `c^3 = 2`, `(2 - c) * w1 = 1`, `s = (w1 * h)^2 / 2`.
    Combined with the exact algebraic lower bound `c >= 5/4` (=> `w1 >= 4/3`, `4*(c-1) >= 1`,
    `4*(2-c) <= 3`), any rational step `h = p / q in (0, 2]` satisfying
        4 * p^2 >= 15 * q^2
    forces `3*s >= 10`, hence `16 * Q >= 3*(s - 3) >= 1` and strictly `Tr(M4(h)) > 2`.
    """
    if w.h_den < 1 or w.h_num < 1 or w.h_num > 2 * w.h_den:
        raise FalsifierError(
            f"Yoshida-4 step size h={w.h_num}/{w.h_den} outside Störmer-Verlet window (0, 2]"
        )
    p, q = w.h_num, w.h_den
    p2, q2 = p * p, q * q
    lhs_cert = 4 * p2
    rhs_cert = 15 * q2
    gap_cert = lhs_cert - rhs_cert
    if gap_cert < 0:
        raise FalsifierError(
            f"Yoshida-4 step h={p}/{q} not certified unstable by closed-form c>=5/4 criterion "
            f"(4*p^2 - 15*q^2 = {gap_cert} < 0)"
        )
    excess, S9 = _yoshida4_trace_excess_cubic(p, q)
    c_val = 2.0 ** (1.0 / 3.0)
    tr_float = 2.0 + (excess[0] + excess[1] * c_val + excess[2] * c_val * c_val) / S9
    # Certified exact lower bound from proof: Tr(M4(h)) - 2 = 2*s*Q >= (20/3)*(1/16) = 5/12
    return {
        "conjecture_id": "yoshida4_symplectic_stability_breach",
        "domain": "Symplectic Dynamics",
        "h_num": p,
        "h_den": q,
        "h_float": p / q,
        "trace_m4_float": tr_float,
        "excess_cubic_coeffs": list(excess),
        "scale_s9": S9,
        "certified_poly_gap": gap_cert,
        "mm0_claim": MulLtClaim(
            name="falsifier_yoshida4_step_criterion",
            a=15,
            b=q2,
            c=4,
            d=p2,
            description=f"Yoshida-4 step h={p}/{q} meets the instability criterion 15*q^2 < 4*p^2 (that it forces Tr(M4(h)) > 2 is proved in the CIC_0 closure, not here)",
        ),
    }


# ---------------------------------------------------------------------------
# Section 3: Zero-Shortcut Binary Pos/BNat Pure-CIC_0 Theory Loader (forge/cic0/)
# ---------------------------------------------------------------------------
FALSIFIER_CORE_THEORY_FILE = THEORY_DIR / "falsifier_core.cic0"


@lru_cache(maxsize=1)
def _load_base_elaborator() -> Elaborator:
    """Elaborate `base.cic0` + `algebra.cic0` + `falsifier_core.cic0` (cached, pure zero-shortcut CIC_0)."""
    el = Elaborator()
    for fname in ("base.cic0", "algebra.cic0", "falsifier_core.cic0"):
        el.load((THEORY_DIR / fname).read_text(encoding="utf-8"))
    return el


def _fresh_env() -> Env:
    base = _load_base_elaborator().env
    return Env(dict(base.decls), list(base.order), dict(base.implicit))


def _ff(name: str, *args: Expr) -> Expr:
    return cic_app(cic_const(f"ForgeFalsifier.{name}"), *args)


def _pos_expr(n: int) -> Expr:
    """Encode a positive integer into pure structural binary `ForgeFalsifier.Pos` (0 natVal literals)."""
    if n <= 0:
        raise FalsifierError(f"_pos_expr requires positive int, got {n}")
    bits = bin(n)[3:]  # strip leading '0b1'
    t = cic_const("ForgeFalsifier.Pos.xH")
    for ch in bits:
        t = _ff("Pos.xI" if ch == "1" else "Pos.xO", t)
    return t


def _bnat_expr(n: int) -> Expr:
    if n < 0:
        raise FalsifierError(f"_bnat_expr requires non-negative int, got {n}")
    if n == 0:
        return cic_const("ForgeFalsifier.BNat.zero")
    return _ff("BNat.pos", _pos_expr(n))


def _z_expr(val: int) -> Expr:
    if val == 0:
        return cic_const("ForgeFalsifier.z0")
    return _ff("Z.mk", _bnat_expr(val), _bnat_expr(0)) if val > 0 else _ff("Z.mk", _bnat_expr(0), _bnat_expr(-val))


def _zsym2_expr(a: int, b: int, d: int) -> Expr:
    return _ff("ZSym2.mk", _z_expr(a), _z_expr(b), _z_expr(d))


def _zvec2_expr(x: int, y: int) -> Expr:
    return _ff("ZVec2.mk", _z_expr(x), _z_expr(y))


def _zlist_expr(vals: Sequence[int]) -> Expr:
    out = cic_const("ForgeFalsifier.ZList.nil")
    for v in reversed(vals):
        out = _ff("ZList.cons", _z_expr(v), out)
    return out


def _zblklist_expr(blocks: Sequence[tuple[int, int, int]]) -> Expr:
    out = cic_const("ForgeFalsifier.ZBlkList.nil")
    for a, b, d in reversed(blocks):
        out = _ff("ZBlkList.cons", _zsym2_expr(a, b, d), out)
    return out


def _block_proj_fn_expr(spec: BlockProjectorSpec) -> Expr:
    if spec.mode == "even":
        return _ff("zBlkEven", _z_expr(spec.corner), _zblklist_expr(spec.blocks))
    if spec.mode == "odd":
        return _ff("zBlkOdd", _zblklist_expr(spec.blocks), _z_expr(spec.corner))
    raise FalsifierError(f"Unsupported block projector mode {spec.mode!r}")


def _bool_true_refl() -> Expr:
    return cic_app(cic_const("Eq.refl", [L1]), cic_const("Bool"), cic_const("Bool.true"))


def compile_loewner_disproof(w: LoewnerWitness) -> tuple[str, str, dict[str, Any]]:
    """Compile 0-axiom CIC_0 disproof of `LoewnerSquareConjecture` into lean4export NDJSON."""
    meta = validate_loewner_witness(w)
    da = w.b00 - w.a00
    env = _fresh_env()
    ns = "ForgeFalsifier.LoewnerSquare"
    decl_name = f"{ns}.disproved"
    env.add(Decl("def", f"{ns}.witnessA", (), cic_const("ForgeFalsifier.ZSym2"), _zsym2_expr(w.a00, w.a01, w.a11), height=1))
    env.add(Decl("def", f"{ns}.witnessB", (), cic_const("ForgeFalsifier.ZSym2"), _zsym2_expr(w.b00, w.b01, w.b11), height=1))
    env.add(Decl("def", f"{ns}.witnessV", (), cic_const("ForgeFalsifier.ZVec2"), _zvec2_expr(w.vx, w.vy), height=1))
    proof = _ff(
        "loewner_of_check",
        _pos_expr(w.den), _pos_expr(w.a00), _pos_expr(da),
        cic_const(f"{ns}.witnessA"), cic_const(f"{ns}.witnessB"), cic_const(f"{ns}.witnessV"),
        _bool_true_refl(),
    )
    env.add(Decl("thm", decl_name, (), cic_const("ForgeFalsifier.LoewnerRefutationClaim"), proof))
    return decl_name, export_closure(env, [decl_name]), meta


def compile_i3322_disproof(w: I3322Witness) -> tuple[str, str, dict[str, Any]]:
    """Compile 0-axiom CIC_0 disproof of arbitrary-dimension `I3322QubitCeilingConjecture`."""
    meta = validate_i3322_witness(w)
    if w.a_mats_override is not None or w.b_mats_override is not None:
        raise FalsifierError("Dense override matrices are strictly for tamper validation, not CIC_0 compilation")
    if w.a_den >= (1 << 62) or w.b_den >= (1 << 62) or w.psi_den >= (1 << 62):
        raise FalsifierError(
            f"I3322 common denominators exceed u64 BDAG literal range: dp={w.psi_den}, da={w.a_den}, db={w.b_den}"
        )
    env = _fresh_env()
    ns = "ForgeFalsifier.I3322HighDim"
    decl_name = f"{ns}.disproved"
    zlist_ty = cic_const("ForgeFalsifier.ZList")
    zblk_ty = cic_const("ForgeFalsifier.ZBlkList")
    env.add(Decl("def", f"{ns}.wLam", (), zlist_ty, _zlist_expr(w.psi_diag), height=1))
    a_blk_names: list[str] = []
    for idx, spec in enumerate(w.a_specs, start=1):
        bname = f"{ns}.wA{idx}Blks"
        env.add(Decl("def", bname, (), zblk_ty, _zblklist_expr(spec.blocks), height=1))
        a_blk_names.append(bname)
    b_blk_names: list[str] = []
    for idx, spec in enumerate(w.b_specs, start=1):
        bname = f"{ns}.wB{idx}Blks"
        env.add(Decl("def", bname, (), zblk_ty, _zblklist_expr(spec.blocks), height=1))
        b_blk_names.append(bname)
    if (
        w.a_specs[0].mode != "even"
        or w.a_specs[1].mode != "even"
        or w.a_specs[2].mode != "odd"
        or w.b_specs[0].mode != "odd"
        or w.b_specs[1].mode != "odd"
        or w.b_specs[2].mode != "even"
    ):
        raise FalsifierError("I3322 block specs must match staggered (even,even,odd; odd,odd,even) parity")
    proof = _ff(
        "i3322_of_check",
        _pos_expr(w.psi_den),
        _pos_expr(w.a_den),
        _pos_expr(w.b_den),
        cic_const(f"{ns}.wLam"),
        _z_expr(w.a_specs[0].corner), cic_const(a_blk_names[0]),
        _z_expr(w.a_specs[1].corner), cic_const(a_blk_names[1]),
        cic_const(a_blk_names[2]), _z_expr(w.a_specs[2].corner),
        cic_const(b_blk_names[0]), _z_expr(w.b_specs[0].corner),
        cic_const(b_blk_names[1]), _z_expr(w.b_specs[1].corner),
        _z_expr(w.b_specs[2].corner), cic_const(b_blk_names[2]),
        _bool_true_refl(),
    )
    env.add(Decl("thm", decl_name, (), cic_const("ForgeFalsifier.I3322RefutationClaim"), proof))
    return decl_name, export_closure(env, [decl_name]), meta


def compile_kirkwood_dirac_disproof(w: KirkwoodDiracWitness) -> tuple[str, str, dict[str, Any]]:
    """Compile 0-axiom CIC_0 disproof of `KirkwoodDiracPositivityConjecture` into lean4export NDJSON."""
    meta = validate_kirkwood_dirac_witness(w)
    env = _fresh_env()
    ns = "ForgeFalsifier.KirkwoodDirac"
    decl_name = f"{ns}.disproved"
    ie_a = w.e_den - w.e_mat[0]
    if_a = w.f_den - w.f_mat[0]
    zsym2_ty = cic_const("ForgeFalsifier.ZSym2")
    env.add(Decl("def", f"{ns}.wRho", (), zsym2_ty, _zsym2_expr(*w.rho), height=1))
    env.add(Decl("def", f"{ns}.wE", (), zsym2_ty, _zsym2_expr(*w.e_mat), height=1))
    env.add(Decl("def", f"{ns}.wF", (), zsym2_ty, _zsym2_expr(*w.f_mat), height=1))
    proof = _ff(
        "kd_of_check",
        _pos_expr(w.rho_den), _pos_expr(w.e_den), _pos_expr(w.f_den),
        _pos_expr(w.rho[0]), _pos_expr(w.e_mat[0]), _pos_expr(ie_a),
        _pos_expr(w.f_mat[0]), _pos_expr(if_a),
        cic_const(f"{ns}.wRho"), cic_const(f"{ns}.wE"), cic_const(f"{ns}.wF"),
        _bool_true_refl(),
    )
    env.add(Decl("thm", decl_name, (), cic_const("ForgeFalsifier.KirkwoodDiracRefutationClaim"), proof))
    return decl_name, export_closure(env, [decl_name]), meta


def compile_yoshida4_disproof(w: Yoshida4Witness) -> tuple[str, str, dict[str, Any]]:
    """Compile 0-axiom CIC_0 disproof of `Yoshida4StabilityConjecture` into lean4export NDJSON."""
    meta = validate_yoshida4_witness(w)
    env = _fresh_env()
    decl_name = "ForgeFalsifier.Yoshida4Stability.disproved"
    proof = _ff("yoshida4_of_check", _pos_expr(w.h_num), _pos_expr(w.h_den), _bool_true_refl())
    env.add(Decl("thm", decl_name, (), cic_const("ForgeFalsifier.Yoshida4RefutationClaim"), proof))
    return decl_name, export_closure(env, [decl_name]), meta


# ---------------------------------------------------------------------------
# Section 4: Six-Stage Verification (ndjson_pin + kernel_primitives
#            + nanoda_lib kernel.wasm + noetheron.wasm + mm0_edag_coanchor)
# ---------------------------------------------------------------------------
_NODE_NOETHERON_RUNNER = r"""
const fs = require('node:fs');

(async () => {
  const [wasmPath, bdagPath] = process.argv.slice(1);
  const wasmBytes = fs.readFileSync(wasmPath);
  const bdagBytes = fs.readFileSync(bdagPath);
  const { instance } = await WebAssembly.instantiate(wasmBytes);
  const ex = instance.exports;
  const cap = ex.noetheron_input_cap();
  if (bdagBytes.length === 0 || bdagBytes.length > cap) {
    process.stdout.write(JSON.stringify({ ok: false, rc: 1, reason: 'size_exceeds_cap', len: bdagBytes.length, cap }));
    return;
  }
  const mem = new Uint8Array(ex.memory.buffer);
  const ptr = ex.noetheron_input_ptr();
  const dptr = ex.noetheron_digest_ptr();
  mem.set(bdagBytes, ptr);
  const t0 = performance.now();
  const rc = ex.noetheron_verify_bdag(bdagBytes.length, 0);
  const elapsedMs = performance.now() - t0;
  const flags = ex.noetheron_last_flags();
  const digestHex = Buffer.from(mem.slice(dptr, dptr + 32)).toString('hex');
  process.stdout.write(JSON.stringify({
    ok: rc === 0,
    rc,
    flags,
    h_sig_blake3: digestHex,
    bdag_bytes: bdagBytes.length,
    wasm_elapsed_ms: Math.round(elapsedMs * 100) / 100,
  }));
})().catch((err) => {
  process.stderr.write(String(err && err.stack ? err.stack : err) + '\n');
  process.exit(1);
});
""".strip()


def resolve_default_noetheron_wasm(forge_repo: Path | None = None) -> Path | None:
    """Locate unmodified `physproof-live/public/noetheron.wasm` in sibling workspaces."""
    base = (forge_repo or Path(__file__).resolve().parent.parent).resolve()
    candidates = [
        base.parent / "physproof-live" / "public" / "noetheron.wasm",
        Path.home() / "Projects" / "physproof-live" / "public" / "noetheron.wasm",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def verify_bdag_with_noetheron_wasm(
    bdag_bytes: bytes,
    *,
    noetheron_wasm_path: Path | None = None,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Run unmodified Rust `noetheron.wasm` (`noetheron_verify_bdag(len, 0)`) on a `.bdag` blob.

    It checks the structure, the hashes and the pure-CIC_0 flags. It never type-checks, so it also
    accepts a well-formed closure whose proof is wrong.
    """
    wasm_p = noetheron_wasm_path or resolve_default_noetheron_wasm()
    if wasm_p is None or not wasm_p.is_file():
        raise FalsifierError("Unable to locate unmodified noetheron.wasm.")
    node_bin = shutil.which("node")
    if not node_bin:
        raise FalsifierError("Node.js runtime not found for noetheron.wasm verification.")
    with tempfile.TemporaryDirectory(prefix="pp-noetheron-") as td:
        bdag_p = Path(td) / "closure.bdag"
        bdag_p.write_bytes(bdag_bytes)
        proc = subprocess.run(
            [node_bin, "-e", _NODE_NOETHERON_RUNNER, str(wasm_p), str(bdag_p)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_s,
            check=False,
        )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise FalsifierError(
            f"noetheron.wasm process failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[:300]}"
        )
    out = json.loads(proc.stdout)
    if not out.get("ok") or out.get("rc") != 0:
        raise FalsifierError(f"noetheron.wasm REJECTED .bdag payload: {out}")
    flags = int(out.get("flags", 0))
    if (flags & NOETHERON_FORBIDDEN_CIC0_FLAGS) != 0:
        raise FalsifierError(
            f"noetheron.wasm detected non-pure-CIC_0 flags=0x{flags:04x} (forbidden mask 0x{NOETHERON_FORBIDDEN_CIC0_FLAGS:04x})"
        )
    out["noetheron_wasm_sha256"] = hashlib.sha256(wasm_p.read_bytes()).hexdigest()
    out["pure_cic0"] = True
    return out


def verify_falsification_certificate(
    *,
    conjecture_id: str,
    domain: str,
    decl_name: str,
    ndjson_text: str,
    mm0_claim: MulLtClaim,
    out_dir: Path | None = None,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
    check_lean: bool = True,
    check_rat: bool | None = None,
    require_lean: bool = False,
    lean_bin: Path | None = None,
) -> dict[str, Any]:
    """Run the full 6-stage fail-closed verification stack on a compiled zero-shortcut CIC_0 closure."""
    raw_bytes = ndjson_text.encode("utf-8")
    if len(raw_bytes) >= FALSIFIER_MAX_RAW_BYTES:
        raise FalsifierError(
            f"{conjecture_id}: raw NDJSON size {len(raw_bytes)} B >= {FALSIFIER_MAX_RAW_BYTES} B cap"
        )

    # Stage 1: Kernel-level NDJSON pin (`--tier zero_axiom`)
    pin_report = audit_closure(ndjson_text.split("\n"), decl_name, tier="zero_axiom")
    if not pin_report.get("policy_ok"):
        raise FalsifierError(
            f"{conjecture_id}: ndjson_pin --tier zero_axiom REJECTED {decl_name}: {pin_report.get('policy_violations')}"
        )
    if pin_report.get("axioms_used") or pin_report.get("quots_used") or pin_report.get("opaques_used"):
        raise FalsifierError(
            f"{conjecture_id}: non-zero axioms/quots/opaques in zero_axiom closure"
        )

    # Stage 2: Zero-shortcut binary arithmetic + kernel_primitives audit (ZERO Nat.add/mul/ble/beq/natVal)
    try:
        prim_report = assert_zero_nat_shortcuts(ndjson_text)
    except WernerHolevoError as exc:
        raise FalsifierError(f"{conjecture_id}: zero-nat-shortcut audit REJECTED: {exc}") from exc

    # Write temporary or persistent closure file for nanoda_lib + bdag export
    manage_tmp = out_dir is None
    tmp_ctx = tempfile.TemporaryDirectory(prefix=f"pp-falsifier-{conjecture_id}-") if manage_tmp else None
    try:
        work_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(out_dir)  # type: ignore[arg-type]
        work_dir.mkdir(parents=True, exist_ok=True)
        ndjson_gz_path = work_dir / f"{conjecture_id}.ndjson.gz"
        gz_bytes = gzip.compress(raw_bytes, compresslevel=9, mtime=0)
        ndjson_gz_path.write_bytes(gz_bytes)

        # Stage 3: Unmodified nanoda_lib 0.4.33 kernel.wasm independent typecheck
        nanoda_rec = verify_cic0_closure_with_nanoda(
            ndjson_gz_path,
            decl_name,
            kernel_wasm_path=kernel_wasm_path,
            tier="zero_axiom",
        )
        if float(nanoda_rec["wasm_elapsed_ms"]) >= FALSIFIER_MAX_WASM_MS:
            raise FalsifierError(
                f"{conjecture_id}: kernel.wasm 1T elapsed {nanoda_rec['wasm_elapsed_ms']} ms >= {FALSIFIER_MAX_WASM_MS} ms"
            )
        nanoda_direct = run_nanoda_kernel(
            ndjson_text,
            decl_name,
            kernel_wasm_path=kernel_wasm_path,
        )
        nanoda_rep = nanoda_direct.get("report") or {}
        nanoda_proves_target = bool(nanoda_rep.get("proves_target"))
        nanoda_changed_builtins = list(nanoda_rep.get("changed_builtins") or [])
        if nanoda_proves_target is not True:
            raise FalsifierError(
                f"{conjecture_id}: kernel.wasm did not confirm proves_target=True "
                f"(objection={nanoda_rep.get('objection')!r})"
            )
        if nanoda_changed_builtins:
            raise FalsifierError(
                f"{conjecture_id}: kernel.wasm reported non-empty changed_builtins={nanoda_changed_builtins!r}"
            )

        # Stage 4: Export to .bdag v0.1 + structure, hash and flag check in unmodified Rust noetheron.wasm (no type check)
        bdag_bytes, bdag_stats = export_ndjson_to_bdag(ndjson_gz_path, mode="full")
        if bdag_bytes[:4] != BDAG_MAGIC:
            raise FalsifierError(f"{conjecture_id}: invalid BDAG magic")
        if bdag_stats.uses_classical or bdag_stats.uses_quot:
            raise FalsifierError(f"{conjecture_id}: BDAG exporter flagged classical/quot taint")
        noetheron_rec = verify_bdag_with_noetheron_wasm(
            bdag_bytes,
            noetheron_wasm_path=noetheron_wasm_path,
        )
        if float(noetheron_rec["wasm_elapsed_ms"]) >= FALSIFIER_MAX_WASM_MS:
            raise FalsifierError(
                f"{conjecture_id}: noetheron.wasm 1T elapsed {noetheron_rec['wasm_elapsed_ms']} ms >= {FALSIFIER_MAX_WASM_MS} ms"
            )
        if out_dir is not None:
            (work_dir / f"{conjecture_id}.bdag").write_bytes(bdag_bytes)

        # Stage 5: Non-Lean co-anchors (`mm0-c` binary Peano `.mm0`+`.mmb` v1 + CakeML CNF/LPR)
        mm0_text, mmb_bytes = build_mm0_and_mmb([mm0_claim])
        if mmb_bytes[:4] != b"MM0B":
            raise FalsifierError(f"{conjecture_id}: invalid MMB v1 header")
        cnf_text, lpr_text = build_bitblasted_cnf_and_lpr_for_cert(
            mm0_claim.name,
            mm0_claim.a * mm0_claim.b,
            mm0_claim.c * mm0_claim.d,
        )
        if out_dir is not None:
            (work_dir / f"{conjecture_id}.mm0").write_text(mm0_text, encoding="utf-8", newline="\n")
            (work_dir / f"{conjecture_id}.mmb").write_bytes(mmb_bytes)
            (work_dir / f"{conjecture_id}.cnf").write_text(cnf_text, encoding="utf-8", newline="\n")
            (work_dir / f"{conjecture_id}.lpr").write_text(lpr_text, encoding="utf-8", newline="\n")
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    # Stage 6: Second independent type checker — stock Lean v4.37.0 C++ kernel (+ zero-Mathlib Rat bridge)
    lean_rec: dict[str, Any] | None = None
    if check_lean:
        lean_exe = lean_bin
        if lean_exe is None:
            try:
                lean_exe = locate_lean()
            except LeanCheckError as exc:
                if require_lean:
                    raise FalsifierError(f"{conjecture_id}: required stock Lean v4.37.0 not found: {exc}") from exc
                lean_exe = None
        if lean_exe is not None:
            use_rat = (conjecture_id != "yoshida4_symplectic_stability_breach") if check_rat is None else bool(check_rat)
            try:
                lean_rec = verify_falsifier_closure_with_lean(
                    ndjson_text,
                    decl_name,
                    check_rat=use_rat,
                    lean_bin=lean_exe,
                )
                assert_lean_v437_verdict_clean(lean_rec, decl_name)
            except FalsifierLeanCheckError as exc:
                raise FalsifierError(f"{conjecture_id}: stock Lean v4.37.0 REJECTED {decl_name}: {exc}") from exc

    receipt: dict[str, Any] = {
        "conjecture_id": conjecture_id,
        "domain": domain,
        "epistemic_class": "CLASS_A_KERNEL_VERIFIED",
        "kernel_authority": KERNEL_AUTHORITY,
        "decl": decl_name,
        "ndjson_pin_zero_axiom_ok": True,
        "kernel_primitives_ok": True,
        "zero_nat_shortcuts_ok": True,
        "kernel_primitives_law_checked": list(prim_report["law_checked"]),
        "nonzero_nat_literals": list(prim_report["nonzero_nat_literals"]),
        "axioms": list(nanoda_rec["axioms"]),
        "quots_used": list(nanoda_rec["quots_used"]),
        "opaques_used": list(nanoda_rec["opaques_used"]),
        "raw_bytes": int(nanoda_rec["raw_bytes"]),
        "gz_bytes": int(nanoda_rec["gz_bytes"]),
        "gz_sha256": str(nanoda_rec["gz_sha256"]),
        "kernel_statement_and_type_cone_sha256": str(nanoda_rec["kernel_statement_and_type_cone_sha256"]),
        "decls_checked": int(nanoda_rec["decls_checked"]),
        "nanoda_wasm_elapsed_ms": float(nanoda_rec["wasm_elapsed_ms"]),
        "nanoda_kernel_wasm_sha256": str(nanoda_rec["kernel_wasm_sha256"]),
        "nanoda_proves_target": nanoda_proves_target,
        "nanoda_changed_builtins": nanoda_changed_builtins,
        "noetheron_bdag_bytes": int(noetheron_rec["bdag_bytes"]),
        "noetheron_bdag_flags": int(noetheron_rec["flags"]),
        "noetheron_h_sig_blake3": str(noetheron_rec["h_sig_blake3"]),
        "noetheron_wasm_elapsed_ms": float(noetheron_rec["wasm_elapsed_ms"]),
        "noetheron_wasm_sha256": str(noetheron_rec["noetheron_wasm_sha256"]),
        "mm0_claim_name": mm0_claim.name,
        "mmb_bytes": len(mmb_bytes),
        "mmb_sha256": hashlib.sha256(mmb_bytes).hexdigest(),
        "lpr_lines": len(lpr_text.strip().splitlines()),
        "lean_v437_checked": bool(lean_rec is not None),
        "lean_v437_version": str(lean_rec["lean_version"]) if lean_rec is not None else None,
        "lean_v437_axioms": list(lean_rec["axioms"]) if lean_rec is not None else None,
        "lean_v437_kernel_ms": float(lean_rec["kernel_ms"]) if lean_rec is not None else None,
        "lean_rat_bridge_verified": bool(lean_rec["rat_bridge_verified"]) if lean_rec is not None else False,
        "lean_rat_axioms": (
            list(lean_rec["rat_axioms"])
            if (lean_rec is not None and lean_rec.get("rat_axioms") is not None)
            else None
        ),
    }
    assert_zero_pii(json.dumps(receipt, sort_keys=True), context=f"falsifier_cert_{conjecture_id}")
    return receipt


def assert_class_a_promotion_eligible(cert_receipt: dict[str, Any]) -> None:
    """Fail-closed Class-C -> Class-A promotion gate before emitting any breakthrough dispatch."""
    if cert_receipt.get("epistemic_class") != "CLASS_A_KERNEL_VERIFIED":
        raise FalsifierError(
            f"Refusing Class-A promotion for non-verified epistemic_class={cert_receipt.get('epistemic_class')!r}"
        )
    if not cert_receipt.get("ndjson_pin_zero_axiom_ok"):
        raise FalsifierError("Refusing Class-A promotion without ndjson_pin --tier zero_axiom pass")
    if not cert_receipt.get("kernel_primitives_ok"):
        raise FalsifierError("Refusing Class-A promotion without kernel_primitives pass")
    if cert_receipt.get("zero_nat_shortcuts_ok") is False:
        raise FalsifierError("Refusing Class-A promotion when zero_nat_shortcuts_ok is False")
    if cert_receipt.get("axioms") or cert_receipt.get("quots_used") or cert_receipt.get("opaques_used"):
        raise FalsifierError("Refusing Class-A promotion with non-empty axioms/quots/opaques")
    if cert_receipt.get("lean_v437_checked") and cert_receipt.get("lean_v437_axioms"):
        raise FalsifierError("Refusing Class-A promotion when stock Lean v4.37.0 reported non-empty axioms")
    if int(cert_receipt.get("raw_bytes", FALSIFIER_MAX_RAW_BYTES)) >= FALSIFIER_MAX_RAW_BYTES:
        raise FalsifierError("Refusing Class-A promotion: raw closure >= 1 MiB")
    if float(cert_receipt.get("nanoda_wasm_elapsed_ms", 1e9)) >= FALSIFIER_MAX_WASM_MS:
        raise FalsifierError("Refusing Class-A promotion: nanoda kernel.wasm exceeded 500 ms")
    if float(cert_receipt.get("noetheron_wasm_elapsed_ms", 1e9)) >= FALSIFIER_MAX_WASM_MS:
        raise FalsifierError("Refusing Class-A promotion: noetheron.wasm exceeded 500 ms")
    if (int(cert_receipt.get("noetheron_bdag_flags", 0xFF)) & NOETHERON_FORBIDDEN_CIC0_FLAGS) != 0:
        raise FalsifierError("Refusing Class-A promotion: noetheron.wasm reported non-CIC_0 flags")
    if cert_receipt.get("nanoda_proves_target") is False:
        raise FalsifierError("Refusing Class-A promotion when nanoda_proves_target is False")
    if cert_receipt.get("nanoda_changed_builtins"):
        raise FalsifierError(
            f"Refusing Class-A promotion with non-empty nanoda_changed_builtins={cert_receipt.get('nanoda_changed_builtins')!r}"
        )
    if not cert_receipt.get("noetheron_h_sig_blake3") or not cert_receipt.get("mmb_sha256"):
        raise FalsifierError("Refusing Class-A promotion without BLAKE3 H_sig and MMB co-anchor digest")


def _is_exact_int_not_bool(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def assert_wave2_triple_kernel_receipt(cert_receipt: dict[str, Any]) -> None:
    """Strict fail-closed Wave 2 receipt gate across Lean v4.37.0 + kernel.wasm + noetheron.wasm."""
    if not isinstance(cert_receipt, dict):
        raise FalsifierError(f"Wave 2 receipt must be a dict, got {type(cert_receipt).__name__}")
    ka = cert_receipt.get("kernel_authority")
    if isinstance(ka, bool) or ka != 0:
        raise FalsifierError(f"Wave 2 receipt requires kernel_authority == 0 (non-bool), got {ka!r}")
    rb = cert_receipt.get("raw_bytes")
    if isinstance(rb, bool) or not isinstance(rb, int) or rb <= 0 or rb >= FALSIFIER_MAX_RAW_BYTES:
        raise FalsifierError(f"Wave 2 receipt requires 0 < raw_bytes < {FALSIFIER_MAX_RAW_BYTES}, got {rb!r}")
    for ms_key in ("nanoda_wasm_elapsed_ms", "noetheron_wasm_elapsed_ms"):
        ms_val = cert_receipt.get(ms_key)
        if isinstance(ms_val, bool) or not isinstance(ms_val, (int, float)) or not math.isfinite(ms_val) or ms_val < 0.0 or ms_val >= FALSIFIER_MAX_WASM_MS:
            raise FalsifierError(f"Wave 2 receipt requires finite 0 <= {ms_key} < {FALSIFIER_MAX_WASM_MS}, got {ms_val!r}")
    assert_class_a_promotion_eligible(cert_receipt)
    if cert_receipt.get("nanoda_proves_target") is not True:
        raise FalsifierError("Wave 2 receipt requires nanoda_proves_target == True")
    changed_b = cert_receipt.get("nanoda_changed_builtins")
    if not isinstance(changed_b, list) or changed_b != []:
        raise FalsifierError(
            f"Wave 2 receipt requires nanoda_changed_builtins == [] list, got {changed_b!r}"
        )
    if cert_receipt.get("zero_nat_shortcuts_ok") is not True:
        raise FalsifierError("Wave 2 receipt requires zero_nat_shortcuts_ok == True")
    law_chk = cert_receipt.get("kernel_primitives_law_checked")
    if not isinstance(law_chk, list) or law_chk != []:
        raise FalsifierError(
            f"Wave 2 receipt forbids native Nat law_checked shortcuts: {law_chk!r}"
        )
    nz_lits = cert_receipt.get("nonzero_nat_literals")
    if not isinstance(nz_lits, list) or nz_lits != []:
        raise FalsifierError(
            f"Wave 2 receipt forbids non-zero natVal literals: {nz_lits!r}"
        )
    if cert_receipt.get("lean_v437_checked") is not True:
        raise FalsifierError("Wave 2 receipt requires stock Lean v4.37.0 empty-env check (lean_v437_checked == True)")
    if cert_receipt.get("lean_v437_version") != "4.37.0":
        raise FalsifierError(
            f"Wave 2 receipt requires lean_v437_version == '4.37.0', got {cert_receipt.get('lean_v437_version')!r}"
        )
    lean_ax = cert_receipt.get("lean_v437_axioms")
    if not isinstance(lean_ax, list) or lean_ax != []:
        raise FalsifierError(
            f"Wave 2 receipt requires 0 axioms in stock Lean v4.37.0, got {lean_ax!r}"
        )
    if cert_receipt.get("lean_rat_bridge_verified") is not True:
        raise FalsifierError("Wave 2 receipt requires concrete RatFalsifier.lean lift (lean_rat_bridge_verified == True)")
    rat_ax = cert_receipt.get("lean_rat_axioms")
    if not isinstance(rat_ax, list) or not all(isinstance(a, str) for a in rat_ax):
        raise FalsifierError(f"Wave 2 receipt requires string list lean_rat_axioms, got {rat_ax!r}")
    bad_rat = sorted(set(rat_ax) - {"propext", "Classical.choice", "Quot.sound"})
    if bad_rat:
        raise FalsifierError(f"Wave 2 receipt concrete Rat bridge depends on non-standard axioms: {bad_rat}")
    flags = cert_receipt.get("noetheron_bdag_flags")
    if isinstance(flags, bool) or not isinstance(flags, int) or flags != 0:
        raise FalsifierError(
            f"Wave 2 receipt requires integer noetheron_bdag_flags == 0, got {flags!r}"
        )


def tamper_loewner_witness_a_to_b_ndjson(valid_loewner_ndjson: str) -> str:
    """Give `witnessA` the definition body of `witnessB` in a valid Loewner NDJSON closure.

    Because zero-shortcut closures contain zero non-zero `natVal` literals, swapping `witnessA := witnessB`
    directly forges a well-typed but mathematically false `B^2 - A^2 = 0` claim whose `Eq.refl` proof
    every type checker (`kernel.wasm`, stock `Lean v4.37.0`) MUST reject. `noetheron.wasm` accepts it,
    because it checks only structure and hashes.
    """
    lines = valid_loewner_ndjson.splitlines()
    names: dict[int, str] = {0: ""}
    a_line_idx: int | None = None
    b_line_idx: int | None = None
    b_val_id: int | None = None
    for idx, ln in enumerate(lines):
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if "in" in rec and "str" in rec:
            pre = names.get(rec["str"]["pre"], "")
            s = rec["str"]["str"]
            names[int(rec["in"])] = f"{pre}.{s}" if pre else s
        elif "def" in rec:
            nm = names.get(int(rec["def"]["name"]), "")
            if nm == "ForgeFalsifier.LoewnerSquare.witnessA":
                a_line_idx = idx
            elif nm == "ForgeFalsifier.LoewnerSquare.witnessB":
                b_line_idx = idx
                b_val_id = int(rec["def"]["value"])
    if a_line_idx is None or b_line_idx is None or b_val_id is None:
        raise FalsifierError("Could not locate witnessA/witnessB definitions in Loewner NDJSON")
    rec_a = json.loads(lines[a_line_idx])
    rec_a["def"]["value"] = b_val_id
    # witnessB's body is recorded after witnessA. Without the move, witnessA would refer to a later
    # record and the file would be rejected as malformed before any kernel sees it.
    lines.insert(max(a_line_idx, b_line_idx) + 1, json.dumps(rec_a, sort_keys=True, separators=(",", ":")))
    del lines[a_line_idx]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Section 5: Constructive Tamper-Mutant Battery (Fail-Closed Rejection Proof)
# ---------------------------------------------------------------------------
def run_tamper_mutant_battery(
    *,
    valid_loewner_ndjson: str,
    valid_loewner_decl: str,
    valid_i3322_witness: I3322Witness,
    valid_kd_witness: KirkwoodDiracWitness,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Run 5 constructive tamper mutants and assert EVERY ONE is killed fail-closed."""
    results: list[dict[str, Any]] = []

    # Mutant 1: Commuting PSD pair where Loewner A^2 <= B^2 holds (no violation exists)
    m1_killed = False
    m1_reason = ""
    try:
        compile_loewner_disproof(LoewnerWitness(den=1, a00=1, a01=0, a11=2, b00=2, b01=0, b11=3, vx=1, vy=1))
    except (FalsifierError, CicError) as exc:
        m1_killed = True
        m1_reason = str(exc)[:180]
    results.append({
        "mutant_id": "tamper_loewner_commuting_no_breach",
        "killed": m1_killed,
        "reason": m1_reason,
    })

    # Mutant 2: Non-idempotent projector matrix (breaks P^2 = P to illegally cheat past I_{3322} = 1/4)
    m2_killed = False
    m2_reason = ""
    try:
        bad_a1_spec = valid_i3322_witness.a_specs[0]
        bad_blocks = ((bad_a1_spec.blocks[0][0] + 1, bad_a1_spec.blocks[0][1], bad_a1_spec.blocks[0][2]),) + bad_a1_spec.blocks[1:]
        bad_w = I3322Witness(
            dim=valid_i3322_witness.dim,
            psi_den=valid_i3322_witness.psi_den,
            psi_diag=valid_i3322_witness.psi_diag,
            a_den=valid_i3322_witness.a_den,
            a_specs=(
                BlockProjectorSpec(mode=bad_a1_spec.mode, corner=bad_a1_spec.corner, blocks=bad_blocks),
                valid_i3322_witness.a_specs[1],
                valid_i3322_witness.a_specs[2],
            ),
            b_den=valid_i3322_witness.b_den,
            b_specs=valid_i3322_witness.b_specs,
        )
        compile_i3322_disproof(bad_w)
    except (FalsifierError, CicError) as exc:
        m2_killed = True
        m2_reason = str(exc)[:180]
    results.append({
        "mutant_id": "tamper_i3322_non_projector_cheat",
        "killed": m2_killed,
        "reason": m2_reason,
    })

    # Mutant 3: Invalid POVM effect E >/= I (violates 0 <= E <= I to fake negative Tr(rho E F))
    m3_killed = False
    m3_reason = ""
    try:
        bad_e = (valid_kd_witness.e_den + 2, valid_kd_witness.e_mat[1], valid_kd_witness.e_mat[2])
        compile_kirkwood_dirac_disproof(
            KirkwoodDiracWitness(
                rho_den=valid_kd_witness.rho_den,
                rho=valid_kd_witness.rho,
                e_den=valid_kd_witness.e_den,
                e_mat=bad_e,
                f_den=valid_kd_witness.f_den,
                f_mat=valid_kd_witness.f_mat,
            )
        )
    except (FalsifierError, CicError) as exc:
        m3_killed = True
        m3_reason = str(exc)[:180]
    results.append({
        "mutant_id": "tamper_kd_non_povm_effect",
        "killed": m3_killed,
        "reason": m3_reason,
    })

    # Mutant 4: Linearly stable Yoshida-4 step h = 1 (|Tr(M4(1))| < 2)
    m4_killed = False
    m4_reason = ""
    try:
        compile_yoshida4_disproof(Yoshida4Witness(h_num=1, h_den=1))
    except (FalsifierError, CicError) as exc:
        m4_killed = True
        m4_reason = str(exc)[:180]
    results.append({
        "mutant_id": "tamper_yoshida4_stable_step",
        "killed": m4_killed,
        "reason": m4_reason,
    })

    # Mutant 5: Raw NDJSON witness tampering (`witnessA := witnessB`) + spoof94 custom axiom tested against kernels
    m5_killed = False
    m5_reason = ""
    try:
        # 5a: Swap witnessA's definition body with witnessB's (`A := B`, so `B^2 - A^2 = 0` and `rfl` fails!)
        tampered_ndjson = tamper_loewner_witness_a_to_b_ndjson(valid_loewner_ndjson)
        nanoda_rejected = False
        try:
            verify_falsification_certificate(
                conjecture_id="tamper_ndjson_witness_swap",
                domain="Matrix Analysis",
                decl_name=valid_loewner_decl,
                ndjson_text=tampered_ndjson,
                mm0_claim=MulLtClaim("t", 1, 1, 2, 1, "tamper"),
                kernel_wasm_path=kernel_wasm_path,
                noetheron_wasm_path=noetheron_wasm_path,
                check_lean=False,
            )
        except (FalsifierError, NanodaFastPathError) as exc:
            # Only a refusal by the kernel itself counts, not one by the checks that run before it.
            nanoda_rejected = isinstance(exc, KernelRefusal) or isinstance(exc.__cause__, KernelRefusal)
            m5_reason = f"{'nanoda_rejected' if nanoda_rejected else 'rejected_before_kernel'}={str(exc)[:100]}"

        # 5b: Inject a spoofed single-component dotted axiom (`Quot.sound`) into NDJSON -> bdag -> noetheron.wasm must reject!
        spoof_lines = [
            json.dumps({"meta": {"format": {"version": "3.1.0"}}}),
            json.dumps({"in": 1, "str": {"pre": 0, "str": "Quot.sound"}}),
            json.dumps({"in": 2, "str": {"pre": 0, "str": "ForgedRefutation"}}),
            json.dumps({"ie": 0, "sort": 0}),
            json.dumps({"axiom": {"name": 1, "levelParams": [], "type": 0}}),
            json.dumps({"thm": {"name": 2, "levelParams": [], "type": 0, "value": 0}}),
        ]
        noetheron_rejected = False
        with tempfile.TemporaryDirectory(prefix="pp-spoof94-") as td:
            sp_path = Path(td) / "spoof94.ndjson"
            sp_path.write_text("\n".join(spoof_lines) + "\n", encoding="utf-8")
            sp_bdag, _ = export_ndjson_to_bdag(sp_path, mode="full")
            try:
                verify_bdag_with_noetheron_wasm(sp_bdag, noetheron_wasm_path=noetheron_wasm_path)
            except FalsifierError as exc:
                noetheron_rejected = True
                m5_reason += f" | noetheron_rejected={str(exc)[:70]}"

        m5_killed = bool(nanoda_rejected and noetheron_rejected)
    except Exception as exc:
        m5_killed = False
        m5_reason = f"unexpected_error={exc}"

    results.append({
        "mutant_id": "tamper_kernel_ndjson_and_bdag_spoof94",
        "killed": m5_killed,
        "reason": m5_reason,
    })

    # Mutant 6: Separable product state |00> on Werner-Holevo d=3 Renyi-5 (saturates 1/256, no breach)
    m6_killed = False
    m6_reason = ""
    try:
        compile_werner_holevo_disproof(WernerHolevoWitness(w=(1, 0, 0, 0, 0, 0, 0, 0, 0)))
    except (WernerHolevoError, FalsifierError, CicError) as exc:
        m6_killed = True
        m6_reason = str(exc)[:180]
    results.append({
        "mutant_id": "tamper_werner_holevo_product_state",
        "killed": m6_killed,
        "reason": m6_reason,
    })

    # Mutant 7: Multiplicative Renyi-2 regime on Werner-Holevo d=3 (1/6 <= (1/2)^2 = 1/4, no breach)
    m7_killed = False
    m7_reason = ""
    try:
        validate_werner_holevo_witness(DEFAULT_BELL_WITNESS, p=2)
    except (WernerHolevoError, FalsifierError) as exc:
        m7_killed = True
        m7_reason = str(exc)[:180]
    results.append({
        "mutant_id": "tamper_werner_holevo_p2_multiplicative",
        "killed": m7_killed,
        "reason": m7_reason,
    })

    if not all(r["killed"] for r in results):
        survivors = [r["mutant_id"] for r in results if not r["killed"]]
        raise FalsifierError(f"Constructive tamper mutant(s) SURVIVED: {survivors}")
    return results


# ---------------------------------------------------------------------------
# Section 6: Colab U2 Governance, Ephemeral JAX FP64 GPU Hunter & Live Dispatch
# ---------------------------------------------------------------------------
def validate_falsifier_colab_plan(
    *,
    slot: str,
    session_name: str,
    sku: str,
    max_cu: float,
    ttl_minutes: int,
    requires_fp64: bool,
    slot_balance_cu: float,
    pre_existing_sessions: Sequence[str],
    fallback_skus: Sequence[str] = (),
) -> dict[str, Any]:
    """Fail-closed governance gate for Colab U2 ForgeFalsifier execution."""
    violations: list[str] = []
    clean_slot = (slot or "").strip().lower()
    if clean_slot != FALSIFIER_SLOT:
        violations.append(f"slot_must_be_u2: got {slot!r}")

    ok_name, name_err = validate_expedition_session_name(session_name)
    if not ok_name:
        violations.append(f"invalid_session_name: {name_err}")
    if is_protected_sibling_session(session_name):
        violations.append(f"protected_sibling_session: {session_name!r}")
    pre_lower = {s.strip().lower() for s in pre_existing_sessions if s.strip()}
    if session_name.strip().lower() in pre_lower:
        violations.append(f"session_already_active_collision: {session_name!r}")

    sku_key = normalize_sku(sku)
    sku_spec = COLAB_SKUS.get(sku_key)
    if sku_spec is None:
        violations.append(f"unknown_sku: {sku!r}")
    else:
        if requires_fp64 and sku_spec.is_accelerator and sku_key not in FP64_ALLOWED_GPU_SKUS:
            violations.append(
                f"fp64_sku_banned: {sku_key!r} is banned for JAX_ENABLE_X64=1; use a100 or h100"
            )
        if ttl_minutes < 1 or ttl_minutes > min(MAX_GPU_TTL_MINUTES, sku_spec.max_ttl_minutes):
            violations.append(f"ttl_out_of_bounds: {ttl_minutes}")
        # Any machine type of the fallback chain may be the one that runs.
        chain_rates = [sku_spec.cu_per_hr] + [
            COLAB_SKUS[s].cu_per_hr
            for s in map(normalize_sku, fallback_skus)
            if s in COLAB_SKUS and (not requires_fp64 or s in FP64_ALLOWED_GPU_SKUS)
        ]
        worst_cu = round((ttl_minutes / 60.0) * max(chain_rates), 4)
        if worst_cu > max_cu:
            violations.append(f"ttl_worst_cu_exceeds_cap: {worst_cu:.2f} > {max_cu:.2f}")

    if not math.isfinite(max_cu) or max_cu <= 0.0 or max_cu > FALSIFIER_MAX_CU_CAP:
        violations.append(f"max_cu_exceeds_expedition_cap: {max_cu!r} > {FALSIFIER_MAX_CU_CAP:.1f}")

    reserve_floor = PER_SLOT_RESERVE_FLOOR_CU.get(clean_slot, 1000.0)
    if not math.isfinite(slot_balance_cu) or (slot_balance_cu - max_cu) < reserve_floor:
        violations.append(
            f"u2_reserve_floor_breached: {slot_balance_cu:.2f} - {max_cu:.2f} < {reserve_floor:.2f}"
        )

    plan = {
        "ok": len(violations) == 0,
        "violations": violations,
        "slot": clean_slot,
        "session_name": session_name,
        "sku": sku_key,
        "max_cu": max_cu,
        "ttl_minutes": ttl_minutes,
        "requires_fp64": requires_fp64,
        "slot_balance_cu": slot_balance_cu,
        "pre_existing_sessions_count": len(pre_lower),
    }
    if violations:
        raise CircuitBreakerTrippedError(f"ForgeFalsifier preflight rejected: {violations}", violations)
    return plan


def build_colab_falsifier_gpu_script(
    *,
    output_path: str = "/content/forge_falsifier_u2_result.json",
    seed: int = 20261222,
    use_fp64: bool = True,
) -> str:
    """Emit the ephemeral remote Colab U2 JAX GPU conjecture-hunting worker script.

    NOTE: JAX runs strictly inside this remote Colab worker script; local `physproof-forge`
    remains 100% Python >= 3.10 standard library only (`pyproject.toml` `dependencies = []`).
    When `use_fp64=True` (A100/H100), sets `JAX_ENABLE_X64=1` and `jnp.float64`.
    When `use_fp64=False` (G4/L4/T4), sets `JAX_ENABLE_X64=0` and `jnp.float32` so the
    FP64 hardware precision lock is strictly respected; all Class-C GPU candidates are
    snapped locally into exact rational/Z[2^(1/3)] witnesses and 0-axiom CIC_0 proofs.
    """
    x64_env = "1" if use_fp64 else "0"
    x64_bool = "True" if use_fp64 else "False"
    dtype_str = "jnp.float64" if use_fp64 else "jnp.float32"
    eps_str = "1e-12" if use_fp64 else "1e-7"
    return f'''#!/usr/bin/env python3
"""Ephemeral Colab U2 JAX GPU Conjecture-Hunting Worker (ForgeFalsifier)."""
import json
import math
import os
import time

os.environ["JAX_ENABLE_X64"] = "{x64_env}"
import jax
jax.config.update("jax_enable_x64", {x64_bool})
import jax.numpy as jnp

DTYPE = {dtype_str}
EPS = {eps_str}
SEED = {int(seed)}
OUTPUT_PATH = {output_path!r}

t_global = time.perf_counter()
devices = [f"{{d.platform}}:{{d.device_kind}}" for d in jax.devices()]
print(f"[ForgeFalsifier] JAX={{jax.__version__}} x64={{jax.config.jax_enable_x64}} dtype={{DTYPE}} devices={{devices}}", flush=True)


def adam_optimize(loss_fn, init_params, lr=0.03, steps=500):
    val_and_grad = jax.jit(jax.vmap(jax.value_and_grad(loss_fn)))

    @jax.jit
    def step_fn(params, m, v, t):
        vals, grads = val_and_grad(params)
        m = 0.9 * m + 0.1 * grads
        v = 0.999 * v + 0.001 * (grads * grads)
        m_hat = m / (1.0 - 0.9 ** t)
        v_hat = v / (1.0 - 0.999 ** t)
        params = params - lr * m_hat / (jnp.sqrt(v_hat) + EPS)
        return params, m, v, vals

    m = jnp.zeros_like(init_params)
    v = jnp.zeros_like(init_params)
    params = init_params
    best_vals = jnp.full((init_params.shape[0],), jnp.inf, dtype=DTYPE)
    best_params = init_params
    for s in range(1, steps + 1):
        params, m, v, vals = step_fn(params, m, v, jnp.asarray(float(s), dtype=DTYPE))
        better = vals < best_vals
        best_vals = jnp.where(better, vals, best_vals)
        best_params = jnp.where(better[:, None], params, best_params)
    idx = int(jnp.argmin(best_vals))
    return float(best_vals[idx]), best_params[idx]


# ---------------------------------------------------------------------------
# 1. Matrix Analysis: Loewner Operator Non-Monotonicity of X -> X^2
# ---------------------------------------------------------------------------
def hunt_loewner(key):
    t0 = time.perf_counter()
    def make_mats(p):
        # Cholesky factors for strictly interior SPD A and Delta = B - A
        la00 = jnp.exp(jnp.clip(p[0], -2.0, 2.0)) + 0.2
        la10 = p[1]
        la11 = jnp.exp(jnp.clip(p[2], -2.0, 2.0)) + 0.2
        ld00 = jnp.exp(jnp.clip(p[3], -2.0, 2.0)) + 0.2
        ld10 = p[4]
        ld11 = jnp.exp(jnp.clip(p[5], -2.0, 2.0)) + 0.2
        A = jnp.array([[la00 * la00, la00 * la10], [la00 * la10, la10 * la10 + la11 * la11]], dtype=DTYPE)
        D = jnp.array([[ld00 * ld00, ld00 * ld10], [ld00 * ld10, ld10 * ld10 + ld11 * ld11]], dtype=DTYPE)
        B = A + D
        v = p[6:8]
        v = v / (jnp.linalg.norm(v) + EPS)
        return A, B, v

    def loss(p):
        A, B, v = make_mats(p)
        diff = B @ B - A @ A
        rayleigh = v @ diff @ v
        scale = jnp.sum(A * A) + jnp.sum(B * B) + 1.0
        return rayleigh / scale

    init = jax.random.normal(key, (4096, 8), dtype=DTYPE) * 0.8
    best_loss, best_p = adam_optimize(loss, init, lr=0.04, steps=450)
    A, B, v = make_mats(best_p)
    diff = B @ B - A @ A
    val = float(v @ diff @ v)
    elapsed = round(time.perf_counter() - t0, 3)
    print(f"[ForgeFalsifier] 1/4 Loewner hunted in {{elapsed}}s: v^T(B^2-A^2)v={{val:.8f}} (norm_loss={{best_loss:.6f}})", flush=True)
    return {{
        "A": [[float(A[0, 0]), float(A[0, 1])], [float(A[1, 0]), float(A[1, 1])]],
        "B": [[float(B[0, 0]), float(B[0, 1])], [float(B[1, 0]), float(B[1, 1])]],
        "v": [float(v[0]), float(v[1])],
        "violation_float": val,
        "normalized_loss": best_loss,
        "batch_size": 4096,
        "steps": 450,
        "elapsed_s": elapsed,
    }}


# ---------------------------------------------------------------------------
# 2. Quantum Information: High-Dimensional (d = 15) I_{{3322}} > 1/4 Breach
#    (Pal & Vertesi PRA 82, 022116, 2010 staggered block-diagonal Bell operator)
# ---------------------------------------------------------------------------
def hunt_i3322_highdim(key):
    t0 = time.perf_counter()
    dim = 15

    def build_tridiag_bell(c_inner):
        # c_full = [1.0, c_1, ..., c_{{dim-1}}, 0.0] (c_0 = 1, c_dim = 0)
        c_full = jnp.concatenate([
            jnp.ones((1,), dtype=DTYPE),
            c_inner,
            jnp.zeros((1,), dtype=DTYPE),
        ])
        c_prev = c_full[:-1]
        c_curr = c_full[1:]
        diag = c_prev * c_curr + 0.5 * (c_prev - c_curr) - 1.0
        diag = diag.at[dim - 1].add(0.5)
        s_off = 0.5 * jnp.sqrt(jnp.clip(1.0 - c_inner * c_inner, 1e-12, 1.0))
        M = jnp.diag(diag) + jnp.diag(s_off, k=1) + jnp.diag(s_off, k=-1)
        return M

    def neg_i3322_angles(theta):
        # Map unconstrained theta in R^{{14}} -> c in (-0.9999, 0.9999) via tanh
        c_inner = 0.9999 * jnp.tanh(theta)
        M = build_tridiag_bell(c_inner)
        evals = jnp.linalg.eigvalsh(M)
        return -evals[-1]

    init = jax.random.normal(key, (2048, dim - 1), dtype=DTYPE) * 0.6 + 1.3
    best_neg, best_theta = adam_optimize(neg_i3322_angles, init, lr=0.05, steps=500)
    # Fine polish from best trajectory
    k_p = jax.random.fold_in(key, 777)
    fine_init = best_theta[None, :] + 0.02 * jax.random.normal(k_p, (128, dim - 1), dtype=DTYPE)
    best_neg, best_theta = adam_optimize(neg_i3322_angles, fine_init, lr=0.004, steps=600)

    c_inner = 0.9999 * jnp.tanh(best_theta)
    M = build_tridiag_bell(c_inner)
    evals, evecs = jnp.linalg.eigh(M)
    best_val = float(evals[-1])
    lam = jnp.abs(evecs[:, -1])
    lam = lam / (jnp.linalg.norm(lam) + EPS)
    elapsed = round(time.perf_counter() - t0, 3)
    print(f"[ForgeFalsifier] 2/4 I3322 d={{dim}} hunted 2048+128 seeds in {{elapsed}}s: I3322={{best_val:.10f}} (excess=+{{best_val - 0.25:.8f}})", flush=True)
    return {{
        "dim": dim,
        "c_angles": [float(x) for x in c_inner],
        "lam": [float(x) for x in lam],
        "i3322_float": best_val,
        "excess_over_quarter": float(best_val - 0.25),
        "batch_size": 2048,
        "steps": 1100,
        "elapsed_s": elapsed,
    }}


# ---------------------------------------------------------------------------
# 3. Quantum Info / Operator Theory: Kirkwood-Dirac Quasiprobability Negativity
# ---------------------------------------------------------------------------
def hunt_kirkwood_dirac(key):
    t0 = time.perf_counter()
    # Parameterize interior full-rank real qubit density matrix rho = (I + r*(cos t X + sin t Z))/2
    # with r in [0.1, 0.92] and interior POVM effects E, F with eigenvalues in [0.05, 0.95]
    def bloch_mat(r, theta, c0=0.5):
        cx = 0.5 * r * jnp.cos(theta)
        sx = 0.5 * r * jnp.sin(theta)
        return jnp.array([[c0 + cx, sx], [sx, c0 - cx]], dtype=DTYPE)

    def make_triple(p):
        r_rho = 0.85 * jax.nn.sigmoid(p[0]) + 0.05
        t_rho = p[1]
        r_e = 0.85 * jax.nn.sigmoid(p[2]) + 0.05
        t_e = p[3]
        r_f = 0.85 * jax.nn.sigmoid(p[4]) + 0.05
        t_f = p[5]
        rho = bloch_mat(r_rho, t_rho, 0.5)
        E = bloch_mat(r_e, t_e, 0.5)
        F = bloch_mat(r_f, t_f, 0.5)
        return rho, E, F

    def loss(p):
        rho, E, F = make_triple(p)
        return jnp.trace(rho @ E @ F)

    init = jax.random.normal(key, (4096, 6), dtype=DTYPE) * 1.5
    best_val, best_p = adam_optimize(loss, init, lr=0.04, steps=450)
    rho, E, F = make_triple(best_p)
    elapsed = round(time.perf_counter() - t0, 3)
    print(f"[ForgeFalsifier] 3/4 Kirkwood-Dirac hunted in {{elapsed}}s: Tr(rho E F)={{best_val:.8f}} (full-rank interior)", flush=True)
    return {{
        "rho": [float(rho[0, 0]), float(rho[0, 1]), float(rho[1, 1])],
        "E": [float(E[0, 0]), float(E[0, 1]), float(E[1, 1])],
        "F": [float(F[0, 0]), float(F[0, 1]), float(F[1, 1])],
        "kd_float": float(best_val),
        "batch_size": 4096,
        "steps": 450,
        "elapsed_s": elapsed,
    }}


# ---------------------------------------------------------------------------
# 4. Symplectic Dynamics: 4th-Order Yoshida Linear Stability Boundary Breach
# ---------------------------------------------------------------------------
def hunt_yoshida4_stability():
    t0 = time.perf_counter()
    w1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
    w0 = 1.0 - 2.0 * w1

    @jax.jit
    def trace_m4(h):
        def s2(t):
            a = 1.0 - 0.5 * t * t
            return jnp.array([[a, t], [0.25 * t * t * t - t, a]], dtype=DTYPE)
        M1 = s2(w1 * h)
        M0 = s2(w0 * h)
        M4 = M1 @ M0 @ M1
        return M4[0, 0] + M4[1, 1]

    hs = jnp.linspace(0.001, 1.999, 65536, dtype=DTYPE)
    trs = jax.vmap(trace_m4)(hs)
    unstable_mask = jnp.abs(trs) > 2.0
    first_idx = int(jnp.argmax(unstable_mask))
    h_crit = float(hs[first_idx])
    # Pick a sharp strictly-interior instability target inside (1.94, 1.98) for clean snap (e.g. 39/20 < 2)
    target_h = float(min(1.96, max(1.948, h_crit + 0.382)))
    target_tr = float(trace_m4(jnp.asarray(target_h, dtype=DTYPE)))
    max_tr = float(jnp.max(jnp.abs(trs)))
    elapsed = round(time.perf_counter() - t0, 3)
    print(f"[ForgeFalsifier] 4/4 Yoshida-4 scanned 65536 steps in {{elapsed}}s: h_crit={{h_crit:.6f}}, h_target={{target_h:.6f}}, Tr={{target_tr:.8f}}", flush=True)
    return {{
        "w1": float(w1),
        "w0": float(w0),
        "h_crit": h_crit,
        "h_candidate": target_h,
        "trace_at_candidate": target_tr,
        "max_abs_trace_in_0_2": max_tr,
        "grid_points": 65536,
        "elapsed_s": elapsed,
    }}


# ---------------------------------------------------------------------------
# 5. Quantum Information: Werner-Holevo d = 3 Renyi-5 Multiplicativity Breach
# ---------------------------------------------------------------------------
def hunt_werner_holevo_renyi5(key):
    t0 = time.perf_counter()

    def neg_tr_y5(w):
        w = w / (jnp.linalg.norm(w) + EPS)
        W = w.reshape((3, 3))
        rhoA = W @ W.T
        rhoB = W.T @ W
        rho = jnp.outer(w, w)
        eye3 = jnp.eye(3, dtype=DTYPE)
        t1 = jnp.eye(9, dtype=DTYPE)
        t2 = jnp.kron(eye3, rhoB.T)
        t3 = jnp.kron(rhoA.T, eye3)
        t4 = rho.T
        Y = 0.25 * (t1 - t2 - t3 + t4)
        Y2 = Y @ Y
        Y4 = Y2 @ Y2
        return -jnp.trace(Y4 @ Y)

    init = jax.random.normal(key, (4096, 9), dtype=DTYPE)
    best_neg, best_w = adam_optimize(neg_tr_y5, init, lr=0.04, steps=350)
    best_w = best_w / (jnp.linalg.norm(best_w) + EPS)
    best_val = float(-best_neg)
    elapsed = round(time.perf_counter() - t0, 3)
    print(f"[ForgeFalsifier] 5/5 Werner-Holevo d=3 Renyi-5 hunted in {{elapsed}}s: Tr(Y^5)={{best_val:.10f}} (excess=+{{best_val - 1.0/256.0:.8f}})", flush=True)
    return {{
        "w": [float(x) for x in best_w],
        "tr_y5_float": best_val,
        "excess_over_1_256": float(best_val - 1.0 / 256.0),
        "batch_size": 4096,
        "steps": 350,
        "elapsed_s": elapsed,
    }}


root_key = jax.random.PRNGKey(SEED)
k1, k2, k3, k4 = jax.random.split(root_key, 4)

out = {{
    "schema": "physproof-forge-falsifier-gpu-raw/v1",
    "epistemic_class": "CLASS_C_NUMERICAL_CANDIDATE",
    "jax_version": jax.__version__,
    "jax_enable_x64": bool(jax.config.jax_enable_x64),
    "devices": devices,
    "seed": SEED,
    "loewner": hunt_loewner(k1),
    "i3322_highdim": hunt_i3322_highdim(k2),
    "kirkwood_dirac": hunt_kirkwood_dirac(k3),
    "yoshida4": hunt_yoshida4_stability(),
    "werner_holevo_renyi5": hunt_werner_holevo_renyi5(k4),
    "total_gpu_wall_s": round(time.perf_counter() - t_global, 3),
}}

with open(OUTPUT_PATH, "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2, sort_keys=True)
print("__PP_RESULT_JSON__:" + json.dumps(out, sort_keys=True), flush=True)
'''


# ---------------------------------------------------------------------------
# Section 7: Adaptive Exact Witness Snapping from GPU Float64 Candidates
# ---------------------------------------------------------------------------
def snap_loewner_from_gpu(raw: dict[str, Any]) -> LoewnerWitness:
    """Snap GPU float64 Loewner candidate `(A, B, v)` via LLL to an exact integer witness."""
    A = raw["A"]
    B = raw["B"]
    v = raw["v"]
    vec = [
        float(A[0][0]), float(A[0][1]), float(A[1][1]),
        float(B[0][0]), float(B[0][1]), float(B[1][1]),
    ]
    for max_den in (8, 16, 32, 64, 128):
        nums, den = snap_vector_lll(vec, max_denominator=max_den)
        v_nums, _ = snap_vector_lll([float(v[0]), float(v[1])], max_denominator=min(max_den, 32))
        if v_nums[0] == 0 and v_nums[1] == 0:
            v_nums = [1, 0]
        cand = LoewnerWitness(
            den=den,
            a00=nums[0], a01=nums[1], a11=nums[2],
            b00=nums[3], b01=nums[4], b11=nums[5],
            vx=v_nums[0], vy=v_nums[1],
        )
        try:
            validate_loewner_witness(cand)
            return cand
        except FalsifierError:
            continue
    raise FalsifierError("Failed to snap GPU Loewner candidate into a valid exact integer witness")


def _gaussian_pythagorean_pool(gaussian_primes: Sequence[tuple[int, int]]) -> tuple[int, list[tuple[int, int]]]:
    """Generate all `(c_num, s_num)` with `c_num^2 + s_num^2 == H^2` and `s_num >= 0`
    for `H = prod (re^2 + im^2)` using Gaussian integer arithmetic (100% pure stdlib)."""
    def gmul(z1: tuple[int, int], z2: tuple[int, int]) -> tuple[int, int]:
        return (z1[0] * z2[0] - z1[1] * z2[1], z1[0] * z2[1] + z1[1] * z2[0])

    cur = {(1, 0)}
    H = 1
    for re, im in gaussian_primes:
        p = re * re + im * im
        H *= p
        f_pos = gmul((re, im), (re, im))
        f_neg = (f_pos[0], -f_pos[1])
        f_triv = (p, 0)
        nxt: set[tuple[int, int]] = set()
        for z in cur:
            for f in (f_pos, f_neg, f_triv):
                nxt.add(gmul(z, f))
        cur = nxt

    triples: set[tuple[int, int]] = set()
    for x, y in cur:
        a, b = abs(x), abs(y)
        if a * a + b * b == H * H:
            for ca, sb in ((a, b), (b, a), (-a, b), (-b, a)):
                triples.add((ca, sb))
    return H, sorted(triples)


def _jacobi_top_eigenvector(M: Sequence[Sequence[float]], max_sweeps: int = 40) -> tuple[float, list[float]]:
    """Pure-stdlib exact-convergence symmetric Jacobi top eigenpair."""
    n = len(M)
    A = [list(row) for row in M]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(max_sweeps):
        changed = False
        for p in range(n):
            for q in range(p + 1, n):
                apq = A[p][q]
                if abs(apq) < 1e-14:
                    continue
                changed = True
                tau = (A[q][q] - A[p][p]) / (2.0 * apq)
                t = (1.0 / (tau + math.sqrt(1.0 + tau * tau))) if tau >= 0.0 else (-1.0 / (-tau + math.sqrt(1.0 + tau * tau)))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                for r in range(n):
                    if r != p and r != q:
                        arp, arq = A[r][p], A[r][q]
                        A[r][p] = A[p][r] = c * arp - s * arq
                        A[r][q] = A[q][r] = s * arp + c * arq
                app, aqq = A[p][p], A[q][q]
                A[p][p] = app - t * apq
                A[q][q] = aqq + t * apq
                A[p][q] = A[q][p] = 0.0
                for r in range(n):
                    vrp, vrq = V[r][p], V[r][q]
                    V[r][p] = c * vrp - s * vrq
                    V[r][q] = s * vrp + c * vrq
        if not changed:
            break
    best_i = max(range(n), key=lambda i: A[i][i])
    vec = [abs(V[r][best_i]) for r in range(n)]
    nrm = math.sqrt(sum(x * x for x in vec))
    return A[best_i][best_i], [x / nrm for x in vec]


def snap_i3322_from_gpu(raw: dict[str, Any]) -> I3322Witness:
    """Snap GPU continuous d-level `I_{3322}` angles into exact Gaussian-prime Pythagorean
    2x2-block projectors (`H = 5*13*17 = 1105`, `D = 2210`, or `32045`) and stereographic
    rational Schmidt state `|Psi>` (`sum lam_i^2 = D_psi^2`), verified strictly `> 1/4`.
    """
    dim = int(raw["dim"])
    if dim < 12 or dim % 2 != 1:
        raise FalsifierError(f"Expected odd dimension >= 12 for staggered I3322 snap, got {dim}")
    c_angles = [float(x) for x in raw["c_angles"]]
    if len(c_angles) != dim - 1:
        raise FalsifierError(f"Expected {dim - 1} c_angles for dim={dim}, got {len(c_angles)}")

    prime_pools = (
        ((2, 1), (3, 2), (4, 1)),          # H = 5*13*17 = 1105 (D = 2210, 12-bit!)
        ((2, 1), (3, 2), (4, 1), (5, 2)),  # H = 5*13*17*29 = 32045 (D = 64090, 16-bit)
    )
    for primes in prime_pools:
        H, triples = _gaussian_pythagorean_pool(primes)
        D = 2 * H
        c_sn = [H]
        s_sn = [0]
        for cf in c_angles:
            best_t = min(triples, key=lambda t: abs(t[0] / H - cf))
            c_sn.append(best_t[0])
            s_sn.append(best_t[1])
        c_sn.append(0)
        s_sn.append(H)

        # Solve top eigenvector for the exact snapped tridiagonal Bell operator M
        M = [[0.0] * dim for _ in range(dim)]
        for i in range(dim):
            k = i + 1
            ckm1, ck = c_sn[k - 1] / H, c_sn[k] / H
            M[i][i] = ckm1 * ck + 0.5 * (ckm1 - ck) - 1.0 + (0.5 if k == dim else 0.0)
            if i + 1 < dim:
                M[i][i + 1] = M[i + 1][i] = 0.5 * (s_sn[k] / H)
        ev, lam_opt = _jacobi_top_eigenvector(M)
        if ev <= 0.25:
            continue

        even_blks_pos = tuple((H - c_sn[k], s_sn[k], H + c_sn[k]) for k in range(2, dim, 2))
        even_blks_neg = tuple((H - c_sn[k], -s_sn[k], H + c_sn[k]) for k in range(2, dim, 2))
        even_blks_half = tuple((H, H, H) for _ in range(2, dim, 2))
        odd_blks_pos = tuple((H + c_sn[k], s_sn[k], H - c_sn[k]) for k in range(1, dim, 2))
        odd_blks_neg = tuple((H + c_sn[k], -s_sn[k], H - c_sn[k]) for k in range(1, dim, 2))
        odd_blks_half = tuple((H, H, H) for _ in range(1, dim, 2))

        a_specs = (
            BlockProjectorSpec(mode="even", corner=D, blocks=even_blks_pos),   # A1 (= A2_PV)
            BlockProjectorSpec(mode="even", corner=D, blocks=even_blks_neg),   # A2 (= A1_PV)
            BlockProjectorSpec(mode="odd", corner=D, blocks=odd_blks_half),    # A3 (= A3_PV)
        )
        b_specs = (
            BlockProjectorSpec(mode="odd", corner=D, blocks=odd_blks_pos),     # B1 (= B2_PV)
            BlockProjectorSpec(mode="odd", corner=0, blocks=odd_blks_neg),     # B2 (= B1_PV)
            BlockProjectorSpec(mode="even", corner=D, blocks=even_blks_half),  # B3 (= B3_PV)
        )

        for max_param_den in (48, 64, 96, 128, 192, 256):
            lam_int, lam_den = snap_unit_vector_stereographic(lam_opt, max_param_den=max_param_den)
            # Ensure u64-safe arithmetic in noetheron.wasm: 4 * 16 * D^2 * lam_den^2 < 2^62
            if 64 * D * D * lam_den * lam_den >= (1 << 62):
                continue
            cand = I3322Witness(
                dim=dim,
                psi_den=lam_den,
                psi_diag=tuple(lam_int),
                a_den=D,
                a_specs=a_specs,
                b_den=D,
                b_specs=b_specs,
            )
            try:
                validate_i3322_witness(cand)
                return cand
            except FalsifierError:
                continue
    raise FalsifierError("Failed to snap GPU high-dimensional I_{3322} candidate above 1/4 with u64-safe projectors")


def snap_kirkwood_dirac_from_gpu(raw: dict[str, Any]) -> KirkwoodDiracWitness:
    """Snap GPU float64 Kirkwood-Dirac candidate `(rho, E, F)` via LLL to exact rational witness."""
    rho = [float(x) for x in raw["rho"]]
    e_m = [float(x) for x in raw["E"]]
    f_m = [float(x) for x in raw["F"]]
    for max_den in (8, 12, 16, 24, 32, 64, 128):
        r_nums, r_den = snap_vector_lll([rho[0], rho[1]], max_denominator=max_den)
        ra, rb = r_nums[0], r_nums[1]
        rd = r_den - ra  # exact Tr(rho) == 1 by construction
        e_nums, e_den = snap_vector_lll(e_m, max_denominator=max_den)
        f_nums, f_den = snap_vector_lll(f_m, max_denominator=max_den)
        cand = KirkwoodDiracWitness(
            rho_den=r_den,
            rho=(ra, rb, rd),
            e_den=e_den,
            e_mat=(e_nums[0], e_nums[1], e_nums[2]),
            f_den=f_den,
            f_mat=(f_nums[0], f_nums[1], f_nums[2]),
        )
        try:
            validate_kirkwood_dirac_witness(cand)
            return cand
        except FalsifierError:
            continue
    raise FalsifierError("Failed to snap GPU Kirkwood-Dirac candidate into valid exact rational witness")


def snap_yoshida4_from_gpu(raw: dict[str, Any]) -> Yoshida4Witness:
    """Snap GPU float64 Yoshida-4 unstable step size `h` via continued fractions (preferring strictly interior h < 2)."""
    h_cand = float(raw["h_candidate"])
    for max_den in (8, 12, 16, 20, 24, 32):
        frac = snap_rational_cf(h_cand, max_denominator=max_den)
        if frac.numerator >= 2 * frac.denominator:
            continue
        cand = Yoshida4Witness(h_num=frac.numerator, h_den=frac.denominator)
        try:
            validate_yoshida4_witness(cand)
            return cand
        except FalsifierError:
            continue
    for max_den in (5, 8, 16, 32):
        frac = snap_rational_cf(h_cand, max_denominator=max_den)
        cand = Yoshida4Witness(h_num=frac.numerator, h_den=frac.denominator)
        try:
            validate_yoshida4_witness(cand)
            return cand
        except FalsifierError:
            continue
    raise FalsifierError("Failed to snap GPU Yoshida-4 candidate step size into certified unstable rational")


# ---------------------------------------------------------------------------
# Section 8: Live Breakthrough Dispatch & End-to-End U2 Execution
# ---------------------------------------------------------------------------
def emit_counterexample_breakthrough_dispatch(
    *,
    cert_receipt: dict[str, Any],
    summary: str,
    physics_note: str,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Fail-closed live `[DISPATCH|breakthrough] COUNTEREXAMPLE KERNEL-VERIFIED` card emitter."""
    assert_class_a_promotion_eligible(cert_receipt)
    cid = cert_receipt["conjecture_id"]
    domain = cert_receipt["domain"]
    lean_tag = (
        f" · Lean {cert_receipt['lean_v437_version']} {cert_receipt['lean_v437_kernel_ms']:.0f}ms"
        if cert_receipt.get("lean_v437_checked") and cert_receipt.get("lean_v437_kernel_ms") is not None
        else ""
    )
    shortcut_tag = " · 0 Nat shortcuts" if cert_receipt.get("zero_nat_shortcuts_ok") else ""
    delta = (
        f"{domain} · 0 axioms{shortcut_tag} · {cert_receipt['raw_bytes']} B · "
        f"nanoda {cert_receipt['nanoda_wasm_elapsed_ms']:.1f}ms · "
        f"noetheron {cert_receipt['noetheron_wasm_elapsed_ms']:.1f}ms{lean_tag}"
    )
    payload = build_autophysis_payload(
        room=FALSIFIER_LIVE_ROOM,
        trigger="breakthrough",
        title=f"COUNTEREXAMPLE KERNEL-VERIFIED: {cid}",
        summary=summary,
        module=cert_receipt["decl"],
        delta=delta,
        lab="quest",
        breakthrough=(
            f"0-axiom zero-shortcut CIC_0 disproof verified by nanoda_lib 0.4.33"
            f"{' + stock Lean v4.37.0' if cert_receipt.get('lean_v437_checked') else ''}; "
            f"structure and hashes checked by noetheron.wasm "
            f"(H_sig={cert_receipt['noetheron_h_sig_blake3'][:16]})"
        ),
        physics=physics_note,
        model=f"ForgeFalsifier (U2 {cert_receipt.get('allocated_sku', 'GPU').upper()} -> Pure CIC_0)",
    )
    return emit_autophysis_event(payload, room=FALSIFIER_LIVE_ROOM, dry_run=dry_run)


def _arm_u2_ttl_watchdog(
    *,
    session_name: str,
    sku: str,
    ttl_minutes: int,
    requires_fp64: bool,
    artifact_dir: Path,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> None:
    sh_script = render_in_vm_ttl_watchdog_script(
        session_name=session_name,
        sku=sku,
        ttl_minutes=ttl_minutes,
        requires_fp64=requires_fp64,
    )
    py_arm = (
        "import pathlib, subprocess\n"
        f"p = pathlib.Path('/tmp/pp_watchdog_{session_name.replace('-', '_')}.sh')\n"
        f"p.write_text({sh_script!r}, encoding='utf-8')\n"
        "p.chmod(0o755)\n"
        "subprocess.Popen(['bash', str(p)], start_new_session=True, "
        "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        f"print('WATCHDOG_ARMED ttl_minutes={ttl_minutes} sku={sku}')\n"
    )
    arm_file = artifact_dir / f"arm_watchdog_{session_name}.py"
    arm_file.write_text(py_arm, encoding="utf-8", newline="\n")
    proc = runner(
        [
            "bitflux-colab", "--slot", FALSIFIER_SLOT, "--no-stream",
            "exec", "-s", session_name, "-f", str(arm_file), "--timeout", "120",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to arm U2 TTL watchdog: {(proc.stderr or proc.stdout)[-300:]}")


def execute_live_u2_campaign(
    *,
    artifact_dir: Path,
    sku: str = "a100",
    fallback_skus: Sequence[str] = ("g4", "h100", "l4", "t4"),
    requires_fp64: bool = False,
    max_cu: float = FALSIFIER_MAX_CU_CAP,
    ttl_minutes: int = FALSIFIER_DEFAULT_TTL_MINUTES,
    live_dispatch: bool = True,
    seed: int = 20261222,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Execute the full live Colab U2 GPU -> Snap -> CIC_0 Kernel -> Breakthrough Dispatch run."""
    slots_before = load_live_slot_states_from_bitflux(runner=runner)
    u2_before = next((s for s in slots_before if s.slot == FALSIFIER_SLOT), None)
    if u2_before is None or not u2_before.authenticated:
        raise FalsifierError("Colab U2 slot is not authenticated in bitflux-colab.")
    pre_existing_u2 = list_slot_sessions(FALSIFIER_SLOT, runner=runner)

    # Validate preflight fail-closed
    preflight = validate_falsifier_colab_plan(
        slot=FALSIFIER_SLOT,
        session_name=FALSIFIER_SESSION_NAME,
        sku=sku,
        max_cu=max_cu,
        ttl_minutes=ttl_minutes,
        requires_fp64=requires_fp64,
        slot_balance_cu=u2_before.balance_cu,
        pre_existing_sessions=pre_existing_u2,
        fallback_skus=fallback_skus,
    )
    session = PaidSession(slot=FALSIFIER_SLOT, name=FALSIFIER_SESSION_NAME, runner=runner)
    session.check_before_start()

    artifact_dir.mkdir(parents=True, exist_ok=True)
    gpu_script_path = artifact_dir / "u2_forge_falsifier_worker.py"
    remote_result_path = "/content/forge_falsifier_u2_result.json"
    local_gpu_result_path = artifact_dir / "u2_forge_falsifier_result.json"

    allocated_sku = ""
    allocated_fp64 = False
    attempted_skus: list[dict[str, Any]] = []
    t_gpu0 = time.perf_counter()
    gpu_raw: dict[str, Any] = {}

    try:
        raw_candidates = (normalize_sku(sku),) + tuple(normalize_sku(s) for s in fallback_skus)
        candidates: list[str] = []
        for c in raw_candidates:
            if c not in candidates:
                candidates.append(c)
        for cand_sku in candidates:
            if requires_fp64 and cand_sku not in FP64_ALLOWED_GPU_SKUS and cand_sku != "cpu-highram":
                continue
            flags = _SKU_TO_COLAB_FLAGS.get(cand_sku)
            if not flags:
                continue
            try:
                p_new = session.new(flags)
            except subprocess.TimeoutExpired:
                session.stop_or_raise()
                attempted_skus.append({"sku": cand_sku, "status": "timeout"})
                continue
            if p_new.returncode == 0:
                allocated_sku = cand_sku
                allocated_fp64 = cand_sku in FP64_ALLOWED_GPU_SKUS
                attempted_skus.append({"sku": cand_sku, "status": "allocated"})
                break
            session.stop_or_raise()
            attempted_skus.append({
                "sku": cand_sku,
                "status": f"rc_{p_new.returncode}",
                "detail": ((p_new.stderr or "") + (p_new.stdout or ""))[-180:].strip(),
            })
        if not allocated_sku:
            raise RuntimeError(
                f"Unable to provision {FALSIFIER_SESSION_NAME} on U2 across {candidates}: {attempted_skus}"
            )

        # Emit worker script matched strictly to allocated hardware precision lock
        # (JAX_ENABLE_X64=1 ONLY on a100/h100; JAX_ENABLE_X64=0 FP32 on g4/l4/t4).
        gpu_script_path.write_text(
            build_colab_falsifier_gpu_script(
                output_path=remote_result_path,
                seed=seed,
                use_fp64=allocated_fp64,
            ),
            encoding="utf-8",
            newline="\n",
        )

        _arm_u2_ttl_watchdog(
            session_name=FALSIFIER_SESSION_NAME,
            sku=allocated_sku,
            ttl_minutes=ttl_minutes,
            requires_fp64=allocated_fp64,
            artifact_dir=artifact_dir,
            runner=runner,
        )

        env = dict(os.environ)
        env["PHYSPROOF_LIVE_ROOM"] = FALSIFIER_LIVE_ROOM
        if not live_dispatch:
            env["BITFLUX_NO_AUTOSTREAM"] = "1"

        precision_tag = "FP64" if allocated_fp64 else "FP32"
        p_exec = runner(
            [
                "bitflux-colab", "--slot", FALSIFIER_SLOT,
                "exec", "-s", FALSIFIER_SESSION_NAME,
                "-f", str(gpu_script_path),
                "--target", f"ForgeFalsifier U2 {allocated_sku.upper()} {precision_tag}",
                "--timeout", "1800",
            ],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=ttl_minutes * 60 + 120,
        )
        (artifact_dir / "u2_gpu_worker.log").write_text(
            (p_exec.stdout or "") + "\n--- STDERR ---\n" + (p_exec.stderr or ""),
            encoding="utf-8",
        )
        if p_exec.returncode != 0:
            raise RuntimeError(
                f"Remote U2 GPU worker failed (rc={p_exec.returncode}): "
                f"{((p_exec.stderr or '') + (p_exec.stdout or ''))[-500:]}"
            )

        p_dl = runner(
            [
                "bitflux-colab", "--slot", FALSIFIER_SLOT, "--no-stream",
                "download", "-s", FALSIFIER_SESSION_NAME,
                remote_result_path, str(local_gpu_result_path),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if p_dl.returncode == 0 and local_gpu_result_path.is_file():
            gpu_raw = json.loads(local_gpu_result_path.read_text(encoding="utf-8"))
        else:
            for ln in (p_exec.stdout or "").splitlines():
                if ln.startswith("__PP_RESULT_JSON__:"):
                    gpu_raw = json.loads(ln.split(":", 1)[1].strip())
                    local_gpu_result_path.write_text(
                        json.dumps(gpu_raw, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8",
                    )
                    break
        if not gpu_raw:
            raise RuntimeError("Failed to retrieve JSON results from U2 GPU worker.")
    finally:
        # The preflight refused if this name was already in use, so the session is ours to stop.
        assert_safe_to_stop_session(
            FALSIFIER_SESSION_NAME,
            pre_existing_sessions=pre_existing_u2,
            owned_sessions=(FALSIFIER_SESSION_NAME,),
        )
        assert_cross_fleet_session_safe(
            caller_tenant=TENANT_PHYSPROOF,
            target_session=FALSIFIER_SESSION_NAME,
            owned_sessions=(FALSIFIER_SESSION_NAME,),
            pre_existing_sessions=pre_existing_u2,
        )
        stop = session.stop()
        if not stop.confirmed:
            print(session.warning(stop), file=sys.stderr, flush=True)

    gpu_wall_s = round(time.perf_counter() - t_gpu0, 3)
    # The paid part is over. What cannot be read now is null in the receipt and loses no result.
    post_sessions_u2: tuple[str, ...] | None = None
    u2_after = None
    try:
        post_sessions_u2 = list_slot_sessions(FALSIFIER_SLOT, runner=runner)
        slots_after = load_live_slot_states_from_bitflux(runner=runner)
        u2_after = next((s for s in slots_after if s.slot == FALSIFIER_SLOT), None)
    except (RuntimeError, subprocess.SubprocessError, OSError, ValueError) as exc:
        print(f"Cannot read U2 after the run: {exc}", file=sys.stderr, flush=True)
    settled_u2_cu = round(max(0.0, u2_before.balance_cu - u2_after.balance_cu), 4) if u2_after else None
    sku_rate = COLAB_SKUS.get(allocated_sku, COLAB_SKUS["a100"]).cu_per_hr
    est_u2_cu = round(sku_rate * (gpu_wall_s / 3600.0), 4)

    # Phase 2: Snap all 5 GPU candidates to exact rational/algebraic witnesses & verify in kernels!
    loewner_w = snap_loewner_from_gpu(gpu_raw["loewner"])
    i3322_w = snap_i3322_from_gpu(gpu_raw["i3322_highdim"])
    kd_w = snap_kirkwood_dirac_from_gpu(gpu_raw["kirkwood_dirac"])
    yoshida_w = snap_yoshida4_from_gpu(gpu_raw["yoshida4"])
    wh_w = (
        snap_werner_holevo_from_gpu(gpu_raw["werner_holevo_renyi5"])
        if "werner_holevo_renyi5" in gpu_raw
        else DEFAULT_BELL_WITNESS
    )

    certs_dir = artifact_dir / "certs"
    certs_dir.mkdir(parents=True, exist_ok=True)
    verified_conjectures: list[dict[str, Any]] = []
    dispatches: list[dict[str, Any]] = []

    compiled_cases = [
        (
            compile_loewner_disproof(loewner_w),
            asdict(loewner_w),
            f"Falsified Loewner operator monotonicity of X->X^2 on Sym_2(R): GPU-hunted & LLL-snapped exact witness (D={loewner_w.den}) gives 0 <= A <= B with v^T(B^2-A^2)v < 0.",
            "Non-commuting PSD operator order breach (Lowner 1934) proven universally over every nontrivial ordered Q-algebra R with zero Nat shortcuts.",
        ),
        (
            compile_i3322_disproof(i3322_w),
            asdict(i3322_w),
            f"Falsified 2-qubit I_{{3322}} <= 1/4 ceiling over arbitrary dimension n: GPU-hunted & Pythagorean-snapped exact rational d={i3322_w.dim} projective strategy (D={i3322_w.a_den}, D_psi={i3322_w.psi_den}) achieves I_{{3322}} > 1/4.",
            "Pal-Vertesi (PRA 82, 022116, 2010) staggered-block high-dimensional quantum nonlocality surpassing the 2-qubit maximum 1/4, verified 0-axiom & zero-shortcut in CIC_0.",
        ),
        (
            compile_kirkwood_dirac_disproof(kd_w),
            asdict(kd_w),
            f"Falsified Kirkwood-Dirac quasiprobability positivity: GPU-hunted & LLL-snapped full-rank qubit state rho > 0 (Tr=1) & POVM effects 0 <= E,F <= I yield Tr(rho E F) < 0.",
            "Strict Kirkwood-Dirac quasiprobability negativity driving anomalous weak values & postselected quantum metrology.",
        ),
        (
            compile_yoshida4_disproof(yoshida_w),
            asdict(yoshida_w),
            f"Falsified 4th-order Yoshida symplectic stability over h in [0,2]: exact rational step h={yoshida_w.h_num}/{yoshida_w.h_den} gives Tr(M4(h)) > 2 for the exact irrational root w1=(2-2^(1/3))^-1.",
            "Exact Z[2^(1/3)] algebraic proof of hyperbolic symplectic monodromy instability inside Stormer-Verlet's (0,2) window.",
        ),
        (
            compile_werner_holevo_disproof(wh_w),
            asdict(wh_w),
            "Falsified Werner-Holevo d=3 Renyi-5 minimum output entropy multiplicativity: entangled two-qutrit Bell state yields Tr((Phi_3 x Phi_3)(rho_AB)^5) = 43/10368 > (1/16)^2 = 1/256.",
            "Werner-Holevo (J. Math. Phys. 43, 4353, 2002) quantum channel non-multiplicativity proved universally with zero spectral theorem, zero axioms, and zero Nat shortcuts.",
        ),
    ]

    loewner_ndjson_for_mutants = ""
    loewner_decl_for_mutants = ""

    for (decl_name, ndjson_text, meta), witness_dict, summary_txt, phys_note in compiled_cases:
        cid = meta["conjecture_id"]
        if cid == "loewner_square_nonmonotone":
            loewner_ndjson_for_mutants = ndjson_text
            loewner_decl_for_mutants = decl_name
        cert_rec = verify_falsification_certificate(
            conjecture_id=cid,
            domain=meta["domain"],
            decl_name=decl_name,
            ndjson_text=ndjson_text,
            mm0_claim=meta["mm0_claim"],
            out_dir=certs_dir,
        )
        assert_class_a_promotion_eligible(cert_rec)
        meta_clean = {k: v for k, v in meta.items() if k != "mm0_claim"}
        cert_rec["allocated_sku"] = allocated_sku
        cert_rec["witness"] = witness_dict
        cert_rec["exact_metrics"] = meta_clean
        verified_conjectures.append(cert_rec)

        disp = emit_counterexample_breakthrough_dispatch(
            cert_receipt=cert_rec,
            summary=summary_txt,
            physics_note=phys_note,
            dry_run=not live_dispatch,
        )
        dispatches.append({"conjecture_id": cid, "ok": bool(disp.get("ok")), "dry_run": not live_dispatch})

    # Phase 3: Constructive tamper-mutant battery
    mutants = run_tamper_mutant_battery(
        valid_loewner_ndjson=loewner_ndjson_for_mutants,
        valid_loewner_decl=loewner_decl_for_mutants,
        valid_i3322_witness=i3322_w,
        valid_kd_witness=kd_w,
    )

    receipt = {
        "schema": SCHEMA_FALSIFIER_RECEIPT,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kernel_authority": KERNEL_AUTHORITY,
        "slot": FALSIFIER_SLOT,
        "session_name": FALSIFIER_SESSION_NAME,
        "allocated_sku": allocated_sku,
        "attempted_skus": attempted_skus,
        "jax_version": gpu_raw.get("jax_version", ""),
        "jax_enable_x64": bool(gpu_raw.get("jax_enable_x64", False)),
        "gpu_devices": list(gpu_raw.get("devices") or []),
        "gpu_wall_s": gpu_wall_s,
        "u2_balance_before_cu": u2_before.balance_cu,
        "u2_balance_after_cu": u2_after.balance_cu if u2_after else None,
        "settled_u2_cu": settled_u2_cu,
        "estimated_u2_cu": est_u2_cu,
        "max_cu_cap": max_cu,
        "session_stopped_cleanly": stop.confirmed,
        "pre_existing_u2_sessions": list(pre_existing_u2),
        "post_stop_u2_sessions": None if post_sessions_u2 is None else list(post_sessions_u2),
        "preflight": preflight,
        "domains_covered": sorted({c["domain"] for c in verified_conjectures}),
        "falsified_count": len(verified_conjectures),
        "falsified_conjectures": verified_conjectures,
        "tamper_mutants": mutants,
        "tamper_mutants_killed": sum(1 for m in mutants if m["killed"]),
        "tamper_mutants_total": len(mutants),
        "live_dispatches": dispatches,
    }
    assert_zero_pii(json.dumps(receipt, sort_keys=True), context="forge_falsifier_receipt")
    (artifact_dir / "forge_falsifier_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return receipt


# ---------------------------------------------------------------------------
# Section 9: ForgeFalsifier Wave 2 — Multi-Domain Frontier Conjecture-Breaker
#   (5 Pure-CIC_0 Zero-Shortcut Targets Across 4 Domains + U2 Phase 2 GPU Hunt)
# ---------------------------------------------------------------------------
_MAGIC_P1_INT: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {
    "I": ((1, 0), (0, 1)),
    "X": ((0, 1), (1, 0)),
    "Z": ((1, 0), (0, -1)),
    "iY": ((0, 1), (-1, 0)),
}

MAGIC_PAULI2_NAMES: tuple[str, ...] = (
    "pII", "pIX", "pIZ", "pXI", "pXX", "pXZ", "pZI", "pZX", "pZZ", "pYY",
)

MAGIC_CANONICAL_24_STAB_SPECS: tuple[tuple[str, bool, str, bool], ...] = tuple(
    (g1, s1, g2, s2)
    for g1, g2 in (
        ("pZI", "pIZ"),
        ("pXI", "pIX"),
        ("pZI", "pIX"),
        ("pXI", "pIZ"),
        ("pXX", "pZZ"),
        ("pXZ", "pZX"),
    )
    for s1 in (True, False)
    for s2 in (True, False)
)


def _pauli2_mat4_int(name: str) -> list[list[int]]:
    if name not in MAGIC_PAULI2_NAMES:
        raise FalsifierError(f"Unknown real 2-qubit Pauli {name!r}")
    if name == "pYY":
        a, b = _MAGIC_P1_INT["iY"], _MAGIC_P1_INT["iY"]
        sign = -1
    else:
        a, b = _MAGIC_P1_INT[name[1]], _MAGIC_P1_INT[name[2]]
        sign = 1
    out = [[0] * 4 for _ in range(4)]
    for i in range(4):
        hi, lo = i >> 1, i & 1
        for j in range(4):
            hj, lj = j >> 1, j & 1
            out[i][j] = sign * a[hi][hj] * b[lo][lj]
    return out


def _mat4_mul_int(m1: Sequence[Sequence[int]], m2: Sequence[Sequence[int]]) -> list[list[int]]:
    return [
        [sum(m1[i][k] * m2[k][j] for k in range(4)) for j in range(4)]
        for i in range(4)
    ]


def _stab2_4scaled_mat4_int(p1: str, s1: bool, p2: str, s2: bool) -> list[list[int]]:
    eye = _pauli2_mat4_int("pII")
    m1 = _pauli2_mat4_int(p1)
    m2 = _pauli2_mat4_int(p2)
    c1 = 1 if s1 else -1
    c2 = 1 if s2 else -1
    sm1 = [[c1 * v for v in row] for row in m1]
    sm2 = [[c2 * v for v in row] for row in m2]
    prod = _mat4_mul_int(sm1, sm2)
    return [[eye[i][j] + sm1[i][j] + sm2[i][j] + prod[i][j] for j in range(4)] for i in range(4)]


@dataclass(frozen=True)
class KCBSWitness:
    """Exact rational 3D KCBS 5-cycle contextuality witness (`KCBS > 2`)."""
    v_den: int
    v: tuple[int, int, int]
    us: tuple[
        tuple[int, int, int],
        tuple[int, int, int],
        tuple[int, int, int],
        tuple[int, int, int],
        tuple[int, int, int],
    ]


@dataclass(frozen=True)
class MagicStab2Term:
    """One signed integer-weighted pure 2-qubit real stabilizer state term."""
    coeff: int
    p1: str
    s1: bool
    p2: str
    s2: bool


@dataclass(frozen=True)
class MagicSubMultWitness:
    """Exact Howard-Campbell Robustness of Magic sub-multiplicativity witness."""
    rho_den: int
    rho: tuple[int, int, int]  # (a, b, d) for Sym2 rho / rho_den
    coeff_den: int
    terms: tuple[MagicStab2Term, ...]


@dataclass(frozen=True)
class MatrixWord6Witness:
    """Exact integer 3x3 Cholesky factors (LA, LB) yielding A=LA LA^T, B=LB LB^T PSD with Tr(A^2 B^2 A B) < 0."""
    la: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]
    lb: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]


@dataclass(frozen=True)
class BCCQCALIVWitness:
    """Exact Pythagorean 3D BCC Weyl QCA momentum point refuting isotropic quadratic LIV in K^2 <= 1/4."""
    den: int
    cx: int
    sx: int
    cy: int
    sy: int
    cz: int
    sz: int


DEFAULT_KCBS_WITNESS = KCBSWitness(
    v_den=1,
    v=(0, 0, 1),
    us=((-1, 0, 1), (-13, 7, -13), (-5, 13, 12), (-5, -13, 12), (-13, -7, -13)),
)

DEFAULT_MAGIC_SUBMULT_WITNESS = MagicSubMultWitness(
    rho_den=20,
    rho=(17, 7, 3),
    coeff_den=100,
    terms=(
        MagicStab2Term(35, "pZI", True, "pIZ", True),
        MagicStab2Term(35, "pXI", True, "pIX", True),
        MagicStab2Term(35, "pZI", True, "pIX", True),
        MagicStab2Term(35, "pXI", True, "pIZ", True),
        MagicStab2Term(-3, "pXZ", True, "pZX", True),
        MagicStab2Term(-3, "pXX", True, "pZZ", True),
        MagicStab2Term(-17, "pXZ", False, "pZX", False),
        MagicStab2Term(-17, "pXX", False, "pZZ", False),
    ),
)

DEFAULT_WORD6_WITNESS = MatrixWord6Witness(
    la=((0, 0, 0), (0, 1, 0), (0, 0, 6)),
    lb=((120, 0, 0), (18, 26, 0), (-1, 3, 0)),
)

DEFAULT_BCC_QCA_LIV_WITNESS = BCCQCALIVWitness(
    den=41, cx=40, sx=9, cy=40, sy=9, cz=40, sz=9,
)

# Optimal d = 21 Pal-Vertesi cosine profile (`I_{3322} = 0.2502684575 > 1001/4000 = 0.25025`)
DEFAULT_I3322_D21_C_ANGLES: tuple[float, ...] = (
    0.92855, 0.9092, 0.900076, 0.894302, 0.890629, 0.887809, 0.885841,
    0.884727, 0.883219, 0.882567, 0.881522, 0.880713, 0.88014, 0.879805,
    0.879399, 0.878923, 0.877442, 0.870584, 0.831633, 0.632936,
)


def _dot3_int(a: Sequence[int], b: Sequence[int]) -> int:
    return int(a[0]) * int(b[0]) + int(a[1]) * int(b[1]) + int(a[2]) * int(b[2])


def _cross3_int(a: Sequence[int], b: Sequence[int]) -> tuple[int, int, int]:
    return (
        int(a[1]) * int(b[2]) - int(a[2]) * int(b[1]),
        int(a[2]) * int(b[0]) - int(a[0]) * int(b[2]),
        int(a[0]) * int(b[1]) - int(a[1]) * int(b[0]),
    )


def _reduce3_gcd(v: tuple[int, int, int]) -> tuple[int, int, int]:
    g = math.gcd(abs(v[0]), math.gcd(abs(v[1]), abs(v[2])))
    if g <= 1:
        return v
    return (v[0] // g, v[1] // g, v[2] // g)


def validate_kcbs_witness(w: KCBSWitness) -> dict[str, Any]:
    """Fail-closed exact rational validation of a 3D KCBS 5-cycle contextuality breach (`KCBS > 2`)."""
    if not _is_exact_int_not_bool(w.v_den) or w.v_den < 1:
        raise FalsifierError(f"KCBS state denominator must be >= 1, got {w.v_den}")
    if len(w.v) != 3 or len(w.us) != 5 or any(len(u) != 3 for u in w.us):
        raise FalsifierError("KCBS witness requires 3D state v and five 3D vectors u_0..u_4")
    if not all(_is_exact_int_not_bool(x) for x in w.v) or any(
        not _is_exact_int_not_bool(x) for u in w.us for x in u
    ):
        raise FalsifierError("KCBS witness coordinates must be exact non-bool integers")
    v_norm_sq = _dot3_int(w.v, w.v)
    if v_norm_sq != w.v_den * w.v_den:
        raise FalsifierError(f"KCBS state v is not unit norm: ||v||^2={v_norm_sq} != {w.v_den ** 2}")
    u_norms = [_dot3_int(u, u) for u in w.us]
    for idx, nsq in enumerate(u_norms):
        if nsq <= 0:
            raise FalsifierError(f"KCBS projector vector u_{idx} has zero norm")
    for idx in range(5):
        nxt = (idx + 1) % 5
        dot = _dot3_int(w.us[idx], w.us[nxt])
        if dot != 0:
            raise FalsifierError(
                f"KCBS 5-cycle orthogonality violated: u_{idx} . u_{nxt} = {dot} != 0"
            )
    kcbs_val = sum(
        Fraction(_dot3_int(w.v, w.us[i]) ** 2, v_norm_sq * u_norms[i])
        for i in range(5)
    )
    if kcbs_val <= Fraction(2, 1):
        raise FalsifierError(
            f"KCBS witness does NOT violate noncontextual bound 2: {float(kcbs_val):.10f} <= 2.0"
        )
    return {
        "conjecture_id": "kcbs_5cycle_contextuality_breach",
        "domain": "Quantum Nonlocality / Contextuality",
        "u_norm_sqs": u_norms,
        "kcbs_exact_num": kcbs_val.numerator,
        "kcbs_exact_den": kcbs_val.denominator,
        "kcbs_float": float(kcbs_val),
        "excess_over_2": float(kcbs_val - 2),
        "mm0_claim": MulLtClaim(
            name="falsifier_wave2_kcbs_gt_2",
            a=2,
            b=kcbs_val.denominator,
            c=1,
            d=kcbs_val.numerator,
            description=f"Exact 3D KCBS 5-cycle contextuality breach {kcbs_val.numerator}/{kcbs_val.denominator} > 2",
        ),
    }


def validate_magic_submult_witness(w: MagicSubMultWitness) -> dict[str, Any]:
    """Fail-closed exact rational validation of Howard-Campbell Robustness of Magic sub-multiplicativity."""
    if (
        not _is_exact_int_not_bool(w.rho_den)
        or not _is_exact_int_not_bool(w.coeff_den)
        or w.rho_den < 1
        or w.coeff_den < 1
    ):
        raise FalsifierError(
            f"Magic witness denominators must be >= 1, got rho_den={w.rho_den}, coeff_den={w.coeff_den}"
        )
    if len(w.rho) != 3 or not w.terms:
        raise FalsifierError("Magic witness requires Sym2 rho=(a,b,d) and non-empty 2-qubit stabilizer terms")
    if not all(_is_exact_int_not_bool(x) for x in w.rho):
        raise FalsifierError("Magic witness rho entries must be exact non-bool integers")
    ra, rb, rd = w.rho
    if ra <= 0:
        raise FalsifierError(f"Magic state rho is not strictly positive top-left: a={ra} <= 0")
    det_r = ra * rd - rb * rb
    if det_r < 0:
        raise FalsifierError(f"Magic state rho is not PSD: det(rho)*D^2 = {det_r} < 0")
    if ra + rd != w.rho_den:
        raise FalsifierError(f"Magic state rho does not have Tr(rho) == 1: {ra} + {rd} != {w.rho_den}")
    obs1_num = (ra - rd) + 2 * rb
    if obs1_num < 0:
        raise FalsifierError(f"Magic witness observable Tr((X+Z)rho) is negative: {obs1_num} < 0")

    sum_mat = [[0] * 4 for _ in range(4)]
    l1_num = 0
    for idx, term in enumerate(w.terms):
        if not _is_exact_int_not_bool(term.coeff):
            raise FalsifierError(f"Magic stabilizer term {idx} coeff must be exact non-bool int")
        if not isinstance(term.s1, bool) or not isinstance(term.s2, bool):
            raise FalsifierError(f"Magic stabilizer term {idx} signs s1/s2 must be booleans")
        if term.p1 == "pII" or term.p2 == "pII":
            raise FalsifierError(f"Magic stabilizer term {idx} uses identity Pauli pII")
        if term.p1 not in MAGIC_PAULI2_NAMES or term.p2 not in MAGIC_PAULI2_NAMES:
            raise FalsifierError(f"Magic stabilizer term {idx} uses invalid Pauli ({term.p1!r}, {term.p2!r})")
        if term.p1 == term.p2:
            raise FalsifierError(f"Magic stabilizer term {idx} uses duplicate Pauli generator {term.p1!r}")
        m1 = _pauli2_mat4_int(term.p1)
        m2 = _pauli2_mat4_int(term.p2)
        if _mat4_mul_int(m1, m2) != _mat4_mul_int(m2, m1):
            raise FalsifierError(
                f"Magic stabilizer term {idx} generators ({term.p1}, {term.p2}) do not commute"
            )
        st4 = _stab2_4scaled_mat4_int(term.p1, term.s1, term.p2, term.s2)
        for i in range(4):
            for j in range(4):
                sum_mat[i][j] += term.coeff * st4[i][j]
        l1_num += abs(term.coeff)

    # Check exact 4x4 Kronecker match: 4 * coeff_den * (rho (x) rho) == rho_den^2 * sum c_j (4 * S_j)
    rho2 = ((ra, rb), (rb, rd))
    lhs_scale = 4 * w.coeff_den
    rhs_scale = w.rho_den * w.rho_den
    for i in range(4):
        hi, lo = i >> 1, i & 1
        for j in range(4):
            hj, lj = j >> 1, j & 1
            kron_ij = rho2[hi][hj] * rho2[lo][lj]
            if lhs_scale * kron_ij != rhs_scale * sum_mat[i][j]:
                raise FalsifierError(
                    f"Magic stabilizer decomposition mismatch at ({i},{j}): "
                    f"{lhs_scale * kron_ij} != {rhs_scale * sum_mat[i][j]}"
                )

    lhs_gap = (w.rho_den * w.rho_den) * l1_num
    rhs_gap = w.coeff_den * obs1_num * obs1_num
    if lhs_gap >= rhs_gap:
        raise FalsifierError(
            f"Magic witness fails strict sub-multiplicativity R2 < R1^2: "
            f"dr^2*L1={lhs_gap} >= dc*obs1^2={rhs_gap}"
        )
    r1_lb = Fraction(obs1_num, w.rho_den)
    r2_ub = Fraction(l1_num, w.coeff_den)
    return {
        "conjecture_id": "magic_robustness_submult_breach",
        "domain": "Quantum Channels / Magic Polytopes",
        "term_count": len(w.terms),
        "r1_lower_bound_float": float(r1_lb),
        "r1_sq_lower_bound_float": float(r1_lb * r1_lb),
        "r2_upper_bound_float": float(r2_ub),
        "submult_gap_float": float(r1_lb * r1_lb - r2_ub),
        "dr2_l1_num": lhs_gap,
        "dc_obs2_num": rhs_gap,
        "mm0_claim": MulLtClaim(
            name="falsifier_wave2_magic_submult",
            a=w.rho_den * w.rho_den,
            b=l1_num,
            c=w.coeff_den,
            d=obs1_num * obs1_num,
            description=f"2-qubit Robustness of Magic sub-multiplicativity R2 <= {r2_ub} < {r1_lb * r1_lb} <= R1^2",
        ),
    }


def _mat3_gram_int(L: Sequence[Sequence[int]]) -> list[list[int]]:
    return [
        [sum(int(L[i][k]) * int(L[j][k]) for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def _mat3_mul_int(A: Sequence[Sequence[int]], B: Sequence[Sequence[int]]) -> list[list[int]]:
    return [
        [sum(int(A[i][k]) * int(B[k][j]) for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def validate_matrix_word6_witness(w: MatrixWord6Witness) -> dict[str, Any]:
    """Fail-closed exact integer validation of Hillar-Johnson / Klep-Schweighofer Tr(A^2 B^2 A B) < 0."""
    for label, M in (("LA", w.la), ("LB", w.lb)):
        if len(M) != 3 or any(len(row) != 3 for row in M):
            raise FalsifierError(f"MatrixWord6Witness {label} must be 3x3")
        if any(not _is_exact_int_not_bool(v) for row in M for v in row):
            raise FalsifierError(f"MatrixWord6Witness {label} entries must be exact non-bool integers")
    A = _mat3_gram_int(w.la)
    B = _mat3_gram_int(w.lb)
    A2 = _mat3_mul_int(A, A)
    B2 = _mat3_mul_int(B, B)
    W6 = _mat3_mul_int(_mat3_mul_int(_mat3_mul_int(A2, B2), A), B)
    tr_val = W6[0][0] + W6[1][1] + W6[2][2]
    if tr_val >= 0:
        raise FalsifierError(
            f"Matrix word-6 witness fails Tr(A^2 B^2 A B) < 0: trace={tr_val} >= 0"
        )
    # Split trace into positive and negative diagonal contributions for positive-integer MM0 claim
    pos_part = sum(max(0, W6[i][i]) for i in range(3)) + 1
    neg_part = sum(max(0, -W6[i][i]) for i in range(3)) + 1
    return {
        "conjecture_id": "matrix_word6_trace_negativity_breach",
        "domain": "Operator / Matrix Inequalities",
        "matrix_A": A,
        "matrix_B": B,
        "tr_a2b2ab_int": tr_val,
        "mm0_claim": MulLtClaim(
            name="falsifier_wave2_word6_trace_neg",
            a=pos_part,
            b=1,
            c=neg_part,
            d=1,
            description=f"Exact 3x3 PSD matrix word-6 trace negativity Tr(A^2 B^2 A B) = {tr_val} < 0",
        ),
    }


def validate_bcc_qca_liv_witness(w: BCCQCALIVWitness) -> dict[str, Any]:
    """Fail-closed exact Pythagorean validation of 3D BCC Weyl QCA quadratic-LIV breach in K^2 <= 1/4."""
    if any(not _is_exact_int_not_bool(v) for v in (w.den, w.cx, w.sx, w.cy, w.sy, w.cz, w.sz)):
        raise FalsifierError("BCC QCA witness fields must all be exact non-bool integers")
    if w.den < 1:
        raise FalsifierError(f"BCC QCA denominator must be >= 1, got {w.den}")
    d2 = w.den * w.den
    for axis, c, s in (("x", w.cx, w.sx), ("y", w.cy, w.sy), ("z", w.cz, w.sz)):
        if c * c + s * s != d2:
            raise FalsifierError(
                f"BCC QCA axis {axis} fails unit circle c^2 + s^2 = d^2: {c}^2 + {s}^2 != {d2}"
            )
        if c < 0:
            raise FalsifierError(f"BCC QCA axis {axis} outside positive-cosine IR branch: c_{axis}={c} < 0")
    k2_num = w.sx * w.sx + w.sy * w.sy + w.sz * w.sz
    if 4 * k2_num > d2:
        raise FalsifierError(
            f"BCC QCA point outside IR ball K^2 <= 1/4: 4*K^2*d^2 = {4 * k2_num} > {d2}"
        )
    d6 = d2 * d2 * d2
    disp_num = w.cx * w.cy * w.cz - w.sx * w.sy * w.sz
    one_minus_d2_num = d6 - disp_num * disp_num
    if one_minus_d2_num <= 0:
        raise FalsifierError(
            f"BCC QCA point is degenerate (1 - D^2 <= 0): d^6 - D_num^2 = {one_minus_d2_num}"
        )
    gx = -w.sx * w.cy * w.cz - w.cx * w.sy * w.sz
    gy = -w.cx * w.sy * w.cz - w.sx * w.cy * w.sz
    gz = -w.cx * w.cy * w.sz - w.sx * w.sy * w.cz
    grad2_num = gx * gx + gy * gy + gz * gz
    lhs_num = (d2 + k2_num) * one_minus_d2_num
    rhs_num = d2 * grad2_num
    if lhs_num >= rhs_num:
        raise FalsifierError(
            f"BCC QCA witness does NOT breach quadratic LIV bound ||grad D||^2 <= (1+K^2)(1-D^2): "
            f"lhs={lhs_num} >= rhs={rhs_num}"
        )
    k2_frac = Fraction(k2_num, d2)
    vg_sq_frac = Fraction(grad2_num, one_minus_d2_num)
    return {
        "conjecture_id": "bcc_qca_quadratic_liv_breach",
        "domain": "Discrete QCA / Lattice LIV",
        "den": w.den,
        "k2_float": float(k2_frac),
        "vg_sq_exact_num": vg_sq_frac.numerator,
        "vg_sq_exact_den": vg_sq_frac.denominator,
        "vg_sq_float": float(vg_sq_frac),
        "bound_1_plus_k2_float": float(1 + k2_frac),
        "excess_over_1_plus_k2": float(vg_sq_frac - (1 + k2_frac)),
        "mm0_claim": MulLtClaim(
            name="falsifier_wave2_bcc_qca_liv",
            a=d2 + k2_num,
            b=one_minus_d2_num,
            c=d2,
            d=grad2_num,
            description=f"3D BCC Weyl QCA quadratic-LIV breach v_g^2={float(vg_sq_frac):.6f} > 1+K^2={float(1 + k2_frac):.6f}",
        ),
    }


def validate_i3322_tightened_witness(w: I3322Witness) -> dict[str, Any]:
    """Fail-closed exact rational validation of Wave 2 tightened I_{3322} > 1001/4000 (`dim >= 16`)."""
    if not _is_exact_int_not_bool(w.dim) or w.dim < I3322_WAVE2_MIN_DIM:
        raise FalsifierError(
            f"Wave 2 tightened I3322 requires Hilbert dimension >= {I3322_WAVE2_MIN_DIM}, got {w.dim}"
        )
    base = validate_i3322_witness(w)
    num = int(base["i3322_exact_num"])
    den = int(base["i3322_exact_den"])
    if I3322_WAVE2_CEILING_DEN * num <= I3322_WAVE2_CEILING_NUM * den:
        raise FalsifierError(
            f"Wave 2 tightened I3322 witness does NOT exceed {I3322_WAVE2_CEILING_NUM}/{I3322_WAVE2_CEILING_DEN} "
            f"(= 0.25025): got {base['i3322_float']:.10f}"
        )
    excess_tight = Fraction(num, den) - Fraction(I3322_WAVE2_CEILING_NUM, I3322_WAVE2_CEILING_DEN)
    return {
        **base,
        "conjecture_id": "i3322_tightened_ceiling_breach",
        "domain": "Quantum Nonlocality / Contextuality",
        "ceiling_num": I3322_WAVE2_CEILING_NUM,
        "ceiling_den": I3322_WAVE2_CEILING_DEN,
        "excess_over_tight_ceiling": float(excess_tight),
        "mm0_claim": MulLtClaim(
            name="falsifier_wave2_i3322_gt_1001_4000",
            a=I3322_WAVE2_CEILING_NUM,
            b=den,
            c=I3322_WAVE2_CEILING_DEN,
            d=num,
            description=f"Exact rational d={w.dim} projective I_{{3322}} > 1001/4000 = 0.25025",
        ),
    }


@lru_cache(maxsize=8)
def _load_wave2_elaborator(theory_filename: str) -> Elaborator:
    """Elaborate `base.cic0` + `algebra.cic0` + `falsifier_core.cic0` + Wave 2 theory (cached)."""
    el = Elaborator()
    for fname in ("base.cic0", "algebra.cic0", "falsifier_core.cic0", theory_filename):
        el.load((THEORY_DIR / fname).read_text(encoding="utf-8"))
    return el


def _fresh_wave2_env(theory_filename: str) -> Env:
    base = _load_wave2_elaborator(theory_filename).env
    return Env(dict(base.decls), list(base.order), dict(base.implicit))


def _zvec3_expr(ns: str, vec: tuple[int, int, int]) -> Expr:
    return cic_app(cic_const(f"{ns}.ZVec3.mk"), _z_expr(vec[0]), _z_expr(vec[1]), _z_expr(vec[2]))


def _zmat3_expr(ns: str, M: tuple[tuple[int, int, int], ...]) -> Expr:
    rows = [
        cic_app(cic_const(f"{ns}.ZRow3.mk"), _z_expr(r[0]), _z_expr(r[1]), _z_expr(r[2]))
        for r in M
    ]
    return cic_app(cic_const(f"{ns}.ZMat3.mk"), rows[0], rows[1], rows[2])


def compile_kcbs_disproof(w: KCBSWitness) -> tuple[str, str, dict[str, Any]]:
    """Compile 0-axiom, zero-shortcut pure-CIC_0 disproof of `KCBSNoncontextualityConjecture`."""
    meta = validate_kcbs_witness(w)
    u_norms = meta["u_norm_sqs"]
    env = _fresh_wave2_env("falsifier_wave2_kcbs.cic0")
    ns = "ForgeFalsifier.Wave2KCBS"
    decl_name = f"{ns}.disproved"
    zvec3_ty = cic_const(f"{ns}.ZVec3")
    env.add(Decl("def", f"{ns}.wV", (), zvec3_ty, _zvec3_expr(ns, w.v), height=1))
    u_names: list[str] = []
    for idx, u in enumerate(w.us):
        uname = f"{ns}.wU{idx}"
        env.add(Decl("def", uname, (), zvec3_ty, _zvec3_expr(ns, u), height=1))
        u_names.append(uname)
    proof = cic_app(
        cic_const(f"{ns}.kcbs_of_check"),
        _pos_expr(w.v_den),
        _pos_expr(u_norms[0]), _pos_expr(u_norms[1]), _pos_expr(u_norms[2]),
        _pos_expr(u_norms[3]), _pos_expr(u_norms[4]),
        cic_const(f"{ns}.wV"),
        cic_const(u_names[0]), cic_const(u_names[1]), cic_const(u_names[2]),
        cic_const(u_names[3]), cic_const(u_names[4]),
        _bool_true_refl(),
    )
    env.add(Decl("thm", decl_name, (), cic_const(f"{ns}.KCBSRefutationClaim"), proof))
    return decl_name, export_closure(env, [decl_name]), meta


def compile_magic_submult_disproof(w: MagicSubMultWitness) -> tuple[str, str, dict[str, Any]]:
    """Compile 0-axiom, zero-shortcut pure-CIC_0 disproof of `MagicRobustnessMultiplicativityConjecture`."""
    meta = validate_magic_submult_witness(w)
    env = _fresh_wave2_env("falsifier_wave2_magic.cic0")
    ns = "ForgeFalsifier.Wave2Magic"
    decl_name = f"{ns}.disproved"
    xs = cic_const(f"{ns}.ZStabList.nil")
    for term in reversed(w.terms):
        t_expr = cic_app(
            cic_const(f"{ns}.ZStabTerm.mk"),
            _z_expr(term.coeff),
            cic_const(f"{ns}.Pauli2.{term.p1}"),
            cic_const("Bool.true" if term.s1 else "Bool.false"),
            cic_const(f"{ns}.Pauli2.{term.p2}"),
            cic_const("Bool.true" if term.s2 else "Bool.false"),
        )
        xs = cic_app(cic_const(f"{ns}.ZStabList.cons"), t_expr, xs)
    env.add(Decl("def", f"{ns}.wRho", (), cic_const("ForgeFalsifier.ZSym2"), _zsym2_expr(*w.rho), height=1))
    env.add(Decl("def", f"{ns}.wStabs", (), cic_const(f"{ns}.ZStabList"), xs, height=1))
    proof = cic_app(
        cic_const(f"{ns}.magic_submult_of_check"),
        _pos_expr(w.rho_den),
        _pos_expr(w.coeff_den),
        _pos_expr(w.rho[0]),
        cic_const(f"{ns}.wRho"),
        cic_const(f"{ns}.wStabs"),
        _bool_true_refl(),
    )
    env.add(Decl("thm", decl_name, (), cic_const(f"{ns}.MagicSubMultRefutationClaim"), proof))
    return decl_name, export_closure(env, [decl_name]), meta


def compile_matrix_word6_disproof(w: MatrixWord6Witness) -> tuple[str, str, dict[str, Any]]:
    """Compile 0-axiom, zero-shortcut pure-CIC_0 disproof of `MatrixWord6TracePositivityConjecture`."""
    meta = validate_matrix_word6_witness(w)
    env = _fresh_wave2_env("falsifier_wave2_word6.cic0")
    ns = "ForgeFalsifier.Wave2Word6"
    decl_name = f"{ns}.disproved"
    zmat3_ty = cic_const(f"{ns}.ZMat3")
    env.add(Decl("def", f"{ns}.wLA", (), zmat3_ty, _zmat3_expr(ns, w.la), height=1))
    env.add(Decl("def", f"{ns}.wLB", (), zmat3_ty, _zmat3_expr(ns, w.lb), height=1))
    proof = cic_app(
        cic_const(f"{ns}.word6_of_check"),
        cic_const(f"{ns}.wLA"),
        cic_const(f"{ns}.wLB"),
        _bool_true_refl(),
    )
    env.add(Decl("thm", decl_name, (), cic_const(f"{ns}.MatrixWord6RefutationClaim"), proof))
    return decl_name, export_closure(env, [decl_name]), meta


def compile_bcc_qca_liv_disproof(w: BCCQCALIVWitness) -> tuple[str, str, dict[str, Any]]:
    """Compile 0-axiom, zero-shortcut pure-CIC_0 disproof of `BCCWeylQCAQuadraticLIVConjecture`."""
    meta = validate_bcc_qca_liv_witness(w)
    env = _fresh_wave2_env("falsifier_wave2_qca_liv.cic0")
    ns = "ForgeFalsifier.Wave2QCALIV"
    decl_name = f"{ns}.disproved"
    proof = cic_app(
        cic_const(f"{ns}.bcc_qca_liv_of_check"),
        _pos_expr(w.den),
        _z_expr(w.cx), _z_expr(w.sx),
        _z_expr(w.cy), _z_expr(w.sy),
        _z_expr(w.cz), _z_expr(w.sz),
        _bool_true_refl(),
    )
    env.add(Decl("thm", decl_name, (), cic_const(f"{ns}.BCCWeylQCALIVRefutationClaim"), proof))
    return decl_name, export_closure(env, [decl_name]), meta


def compile_i3322_tightened_disproof(w: I3322Witness) -> tuple[str, str, dict[str, Any]]:
    """Compile 0-axiom, zero-shortcut pure-CIC_0 disproof of Wave 2 `I3322TightenedCeilingConjecture` (> 1001/4000)."""
    meta = validate_i3322_tightened_witness(w)
    if w.a_mats_override is not None or w.b_mats_override is not None:
        raise FalsifierError("Dense override matrices are strictly for tamper validation, not CIC_0 compilation")
    if w.a_den >= (1 << 62) or w.b_den >= (1 << 62) or w.psi_den >= (1 << 62):
        raise FalsifierError(
            f"Wave 2 I3322 denominators exceed u64 BDAG literal range: dp={w.psi_den}, da={w.a_den}, db={w.b_den}"
        )
    env = _fresh_wave2_env("falsifier_wave2_i3322_tight.cic0")
    ns = "ForgeFalsifier.Wave2I3322"
    decl_name = f"{ns}.disproved"
    zlist_ty = cic_const("ForgeFalsifier.ZList")
    zblk_ty = cic_const("ForgeFalsifier.ZBlkList")
    env.add(Decl("def", f"{ns}.wLam", (), zlist_ty, _zlist_expr(w.psi_diag), height=1))
    a_blk_names: list[str] = []
    for idx, spec in enumerate(w.a_specs, start=1):
        bname = f"{ns}.wA{idx}Blks"
        env.add(Decl("def", bname, (), zblk_ty, _zblklist_expr(spec.blocks), height=1))
        a_blk_names.append(bname)
    b_blk_names: list[str] = []
    for idx, spec in enumerate(w.b_specs, start=1):
        bname = f"{ns}.wB{idx}Blks"
        env.add(Decl("def", bname, (), zblk_ty, _zblklist_expr(spec.blocks), height=1))
        b_blk_names.append(bname)
    if (
        w.a_specs[0].mode != "even"
        or w.a_specs[1].mode != "even"
        or w.a_specs[2].mode != "odd"
        or w.b_specs[0].mode != "odd"
        or w.b_specs[1].mode != "odd"
        or w.b_specs[2].mode != "even"
    ):
        raise FalsifierError("Wave 2 I3322 block specs must match staggered (even,even,odd; odd,odd,even) parity")
    spec_expr = cic_app(
        cic_const(f"{ns}.I3322Spec.mk"),
        _pos_expr(w.psi_den), _pos_expr(w.a_den), _pos_expr(w.b_den),
        cic_const(f"{ns}.wLam"),
        _z_expr(w.a_specs[0].corner), cic_const(a_blk_names[0]),
        _z_expr(w.a_specs[1].corner), cic_const(a_blk_names[1]),
        cic_const(a_blk_names[2]), _z_expr(w.a_specs[2].corner),
        cic_const(b_blk_names[0]), _z_expr(w.b_specs[0].corner),
        cic_const(b_blk_names[1]), _z_expr(w.b_specs[1].corner),
        _z_expr(w.b_specs[2].corner), cic_const(b_blk_names[2]),
    )
    env.add(Decl("def", f"{ns}.wSpec", (), cic_const(f"{ns}.I3322Spec"), spec_expr, height=1))
    proof = cic_app(
        cic_const(f"{ns}.i3322_tight_of_check"),
        cic_const(f"{ns}.wSpec"),
        _bool_true_refl(),
    )
    env.add(Decl("thm", decl_name, (), cic_const(f"{ns}.I3322TightenedRefutationClaim"), proof))
    return decl_name, export_closure(env, [decl_name]), meta


# ---------------------------------------------------------------------------
# Wave 2 Exact Rational / Algebraic Snappers from Continuous GPU Candidates
# ---------------------------------------------------------------------------
def _perp_int_basis_3d(u: tuple[int, int, int]) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return two linearly independent integer vectors orthogonal to nonzero 3D integer vector u."""
    a, b, c = u
    cands: list[tuple[int, int, int]] = []
    if a != 0 or b != 0:
        cands.append(_reduce3_gcd((-b, a, 0)))
    if a != 0 or c != 0:
        cands.append(_reduce3_gcd((-c, 0, a)))
    if b != 0 or c != 0:
        cands.append(_reduce3_gcd((0, -c, b)))
    basis: list[tuple[int, int, int]] = []
    for vec in cands:
        if vec == (0, 0, 0):
            continue
        if not basis:
            basis.append(vec)
        elif _cross3_int(basis[0], vec) != (0, 0, 0):
            basis.append(vec)
            break
    if len(basis) != 2:
        raise FalsifierError(f"Failed to construct orthogonal integer basis for u={u}")
    return basis[0], basis[1]


def snap_kcbs_from_gpu(raw: dict[str, Any]) -> KCBSWitness:
    """Snap GPU continuous 3D KCBS 5-cycle `(v, u0, u2, u3)` into exact rational cyclic-orthogonal rays."""
    v_f = [float(x) for x in raw["v"]]
    u0_f = [float(x) for x in raw["u0"]]
    u2_f = [float(x) for x in raw["u2"]]
    u3_f = [float(x) for x in raw["u3"]]
    if any(len(vec) != 3 for vec in (v_f, u0_f, u2_f, u3_f)):
        raise FalsifierError("KCBS GPU candidate requires 3D vectors v, u0, u2, u3")

    for max_den in (8, 12, 16, 24, 32, 48):
        try:
            v_int, v_den = snap_unit_vector_stereographic(v_f, max_param_den=min(max_den, 16))
            u2_nums, _ = snap_vector_lll(u2_f, max_denominator=max_den)
            u2_i = _reduce3_gcd((int(u2_nums[0]), int(u2_nums[1]), int(u2_nums[2])))
            if u2_i == (0, 0, 0):
                continue
            e1, e2 = _perp_int_basis_3d(u2_i)
            # Project GPU u3 onto span{e1, e2} to get exact integer u3 perpendicular to u2
            g11 = float(_dot3_int(e1, e1))
            g12 = float(_dot3_int(e1, e2))
            g22 = float(_dot3_int(e2, e2))
            det_g = g11 * g22 - g12 * g12
            if abs(det_g) < 1e-12:
                continue
            r1 = sum(e1[k] * u3_f[k] for k in range(3))
            r2 = sum(e2[k] * u3_f[k] for k in range(3))
            alpha = (g22 * r1 - g12 * r2) / det_g
            beta = (-g12 * r1 + g11 * r2) / det_g
            ab_nums, _ = snap_vector_lll([alpha, beta], max_denominator=max_den)
            u3_i = _reduce3_gcd((
                ab_nums[0] * e1[0] + ab_nums[1] * e2[0],
                ab_nums[0] * e1[1] + ab_nums[1] * e2[1],
                ab_nums[0] * e1[2] + ab_nums[1] * e2[2],
            ))
            u0_nums, _ = snap_vector_lll(u0_f, max_denominator=max_den)
            u0_i = _reduce3_gcd((int(u0_nums[0]), int(u0_nums[1]), int(u0_nums[2])))
            u1_i = _reduce3_gcd(_cross3_int(u0_i, u2_i))
            u4_i = _reduce3_gcd(_cross3_int(u3_i, u0_i))
            cand = KCBSWitness(
                v_den=int(v_den),
                v=(int(v_int[0]), int(v_int[1]), int(v_int[2])),
                us=(u0_i, u1_i, u2_i, u3_i, u4_i),
            )
            validate_kcbs_witness(cand)
            return cand
        except FalsifierError:
            continue
    raise FalsifierError("Failed to snap GPU KCBS candidate into an exact rational 5-cycle with KCBS > 2")


def _exact_solve_magic_weights(
    rho: tuple[int, int, int],
    rho_den: int,
    c_floats: Sequence[float],
    max_free_den: int,
) -> tuple[int, tuple[MagicStab2Term, ...]] | None:
    """Solve exact rational 2-qubit stabilizer decomposition rho (x) rho = sum c_j S_j over active GPU support."""
    ra, rb, rd = rho
    rho2 = ((ra, rb), (rb, rd))
    # 10 upper-triangular symmetric entries of 4 * (rho (x) rho)
    sym_pairs = [(i, j) for i in range(4) for j in range(i, 4)]
    target = [
        Fraction(4 * rho2[i >> 1][j >> 1] * rho2[i & 1][j & 1], rho_den * rho_den)
        for i, j in sym_pairs
    ]
    # Order 24 canonical stabilizer states by descending |c_float| so GPU-active states become pivots
    ranked = sorted(range(len(MAGIC_CANONICAL_24_STAB_SPECS)), key=lambda idx: abs(c_floats[idx]), reverse=True)
    cols: list[list[Fraction]] = []
    for idx in range(len(MAGIC_CANONICAL_24_STAB_SPECS)):
        g1, s1, g2, s2 = MAGIC_CANONICAL_24_STAB_SPECS[idx]
        m = _stab2_4scaled_mat4_int(g1, s1, g2, s2)
        cols.append([Fraction(m[i][j]) for i, j in sym_pairs])

    # Build active support + greedy linearly independent pivot subset in ranked order
    pivots: list[int] = []
    basis_rref: list[list[Fraction]] = []
    pivot_rows: list[int] = []

    def _try_add_pivot(col_idx: int) -> bool:
        vec = list(cols[col_idx])
        for row_idx, rvec in zip(pivot_rows, basis_rref):
            factor = vec[row_idx]
            if factor != 0:
                vec = [vec[k] - factor * rvec[k] for k in range(len(vec))]
        new_row = next((k for k, v in enumerate(vec) if v != 0), None)
        if new_row is None:
            return False
        inv = Fraction(1, 1) / vec[new_row]
        basis_rref.append([v * inv for v in vec])
        pivot_rows.append(new_row)
        pivots.append(col_idx)
        return True

    for idx in ranked:
        _try_add_pivot(idx)
        if len(pivots) == len(sym_pairs):
            break

    # Fix non-pivot active weights (|c| > 0.015) to small snapped rationals; solve pivots exactly!
    free_vals: dict[int, Fraction] = {}
    rhs = list(target)
    for idx in ranked:
        if idx in pivots:
            continue
        if abs(c_floats[idx]) > 0.015:
            q = Fraction(float(c_floats[idx])).limit_denominator(max_free_den)
            if q != 0:
                free_vals[idx] = q
                for r in range(len(rhs)):
                    rhs[r] -= q * cols[idx][r]

    # Exact Fraction Gaussian elimination on A_pivots * x = rhs
    m_rows = len(sym_pairs)
    n_cols = len(pivots)
    aug = [[cols[pivots[c]][r] for c in range(n_cols)] + [rhs[r]] for r in range(m_rows)]
    r_cur = 0
    piv_col_for_row: list[int] = []
    for c in range(n_cols):
        piv = next((r for r in range(r_cur, m_rows) if aug[r][c] != 0), None)
        if piv is None:
            continue
        aug[r_cur], aug[piv] = aug[piv], aug[r_cur]
        scale = aug[r_cur][c]
        aug[r_cur] = [v / scale for v in aug[r_cur]]
        for r in range(m_rows):
            if r != r_cur and aug[r][c] != 0:
                f = aug[r][c]
                aug[r] = [aug[r][k] - f * aug[r_cur][k] for k in range(n_cols + 1)]
        piv_col_for_row.append(c)
        r_cur += 1

    # Check consistency on remaining rows
    for r in range(r_cur, m_rows):
        if aug[r][n_cols] != 0:
            return None

    sol: dict[int, Fraction] = dict(free_vals)
    for r, c in enumerate(piv_col_for_row):
        val = aug[r][n_cols]
        if val != 0:
            sol[pivots[c]] = val

    if not sol:
        return None
    common_den = 1
    for q in sol.values():
        common_den = math.lcm(common_den, q.denominator)
    if common_den > 100_000:
        return None
    terms: list[MagicStab2Term] = []
    for idx in sorted(sol.keys()):
        num = int(sol[idx] * common_den)
        if num == 0:
            continue
        g1, s1, g2, s2 = MAGIC_CANONICAL_24_STAB_SPECS[idx]
        terms.append(MagicStab2Term(coeff=num, p1=g1, s1=s1, p2=g2, s2=s2))
    if not terms:
        return None
    return common_den, tuple(terms)


def snap_magic_submult_from_gpu(raw: dict[str, Any]) -> MagicSubMultWitness:
    """Snap GPU Bloch `(x, z)` and 24-state real stabilizer weights into exact rational `MagicSubMultWitness`."""
    bx = float(raw["bloch_x"])
    bz = float(raw["bloch_z"])
    c_weights = [float(x) for x in raw["weights_24"]]
    if len(c_weights) != len(MAGIC_CANONICAL_24_STAB_SPECS):
        raise FalsifierError(
            f"Magic GPU candidate requires {len(MAGIC_CANONICAL_24_STAB_SPECS)} stabilizer weights, got {len(c_weights)}"
        )
    for max_rho_den in (10, 12, 16, 20, 24, 32):
        fx = snap_rational_cf(bx, max_denominator=max_rho_den)
        fz = snap_rational_cf(bz, max_denominator=max_rho_den)
        # rho = (I + fx X + fz Z) / 2
        d_common = math.lcm(fx.denominator, fz.denominator)
        rho_den = 2 * d_common
        x_int = int(fx * d_common)
        z_int = int(fz * d_common)
        ra = d_common + z_int
        rb = x_int
        rd = d_common - z_int
        if ra <= 0 or ra * rd - rb * rb < 0 or (ra - rd) + 2 * rb <= 0:
            continue
        for max_free_den in (20, 40, 50, 100):
            solved = _exact_solve_magic_weights((ra, rb, rd), rho_den, c_weights, max_free_den)
            if solved is None:
                continue
            c_den, terms = solved
            cand = MagicSubMultWitness(
                rho_den=rho_den,
                rho=(ra, rb, rd),
                coeff_den=c_den,
                terms=terms,
            )
            try:
                validate_magic_submult_witness(cand)
                return cand
            except FalsifierError:
                continue
    raise FalsifierError("Failed to snap GPU magic candidate into an exact sub-multiplicative witness")


def snap_matrix_word6_from_gpu(raw: dict[str, Any]) -> MatrixWord6Witness:
    """Snap GPU 3x3 Cholesky factors `(LA, LB)` into compact integer `MatrixWord6Witness` with Tr(A^2 B^2 A B) < 0."""
    la_f = [[float(v) for v in row] for row in raw["LA"]]
    lb_f = [[float(v) for v in row] for row in raw["LB"]]
    if len(la_f) != 3 or len(lb_f) != 3 or any(len(r) != 3 for r in la_f) or any(len(r) != 3 for r in lb_f):
        raise FalsifierError("Matrix word-6 GPU candidate requires 3x3 LA and LB matrices")

    def _norm_scale(M: list[list[float]]) -> float:
        return max(1e-9, max(abs(v) for row in M for v in row))

    sa = _norm_scale(la_f)
    sb = _norm_scale(lb_f)

    def _round_gcd(M: list[list[float]], s_norm: float, mult: int) -> tuple[tuple[int, int, int], ...]:
        ints = [[int(round((v / s_norm) * mult)) for v in row] for row in M]
        g = 0
        for row in ints:
            for v in row:
                g = math.gcd(g, abs(v))
        if g > 1:
            ints = [[v // g for v in row] for row in ints]
        return tuple((row[0], row[1], row[2]) for row in ints)  # type: ignore[return-value]

    for mult_a in (6, 8, 12, 16, 24, 32, 48, 64, 96, 128):
        la_i = _round_gcd(la_f, sa, mult_a)
        for mult_b in (16, 24, 32, 48, 64, 96, 128, 192, 256):
            lb_i = _round_gcd(lb_f, sb, mult_b)
            cand = MatrixWord6Witness(la=la_i, lb=lb_i)  # type: ignore[arg-type]
            try:
                validate_matrix_word6_witness(cand)
                return cand
            except FalsifierError:
                continue
    raise FalsifierError("Failed to snap GPU matrix word-6 candidate into exact integer Tr(A^2 B^2 A B) < 0")


def snap_bcc_qca_liv_from_gpu(raw: dict[str, Any]) -> BCCQCALIVWitness:
    """Snap GPU 3D Brillouin momentum `(kx, ky, kz)` via exact stereographic/Pythagorean triples."""
    kx, ky, kz = float(raw["kx"]), float(raw["ky"]), float(raw["kz"])
    ks = (kx, ky, kz)
    # Method 1: Small-hypotenuse Pythagorean pool (yields ultra-compact binary Pos denominators like d=41 or 25)
    for H in (25, 29, 37, 41, 53, 61, 65, 85):
        pairs: list[tuple[int, int]] = []
        for c in range(0, H + 1):
            s2 = H * H - c * c
            s = math.isqrt(s2)
            if s * s == s2:
                pairs.append((c, s))
                if s != 0:
                    pairs.append((c, -s))
        snapped = [
            min(pairs, key=lambda cs: (cs[0] / H - math.cos(kj)) ** 2 + (cs[1] / H - math.sin(kj)) ** 2)
            for kj in ks
        ]
        cand = BCCQCALIVWitness(
            den=H,
            cx=snapped[0][0], sx=snapped[0][1],
            cy=snapped[1][0], sy=snapped[1][1],
            cz=snapped[2][0], sz=snapped[2][1],
        )
        try:
            validate_bcc_qca_liv_witness(cand)
            return cand
        except FalsifierError:
            continue

    # Method 2: Stereographic half-angle tangent snapping t_j = tan(k_j / 2) = p_j / q_j
    for max_t_den in (6, 8, 10, 12, 16, 20, 24):
        triples: list[tuple[int, int, int]] = []
        for kj in ks:
            t_f = snap_rational_cf(math.tan(kj / 2.0), max_denominator=max_t_den)
            p, q = t_f.numerator, t_f.denominator
            c_n, s_n, d_n = q * q - p * p, 2 * p * q, q * q + p * p
            g = math.gcd(abs(c_n), math.gcd(abs(s_n), d_n))
            triples.append((c_n // g, s_n // g, d_n // g))
        den = math.lcm(triples[0][2], math.lcm(triples[1][2], triples[2][2]))
        if den > 1000:
            continue
        scaled = [(c * (den // d), s * (den // d)) for c, s, d in triples]
        cand = BCCQCALIVWitness(
            den=den,
            cx=scaled[0][0], sx=scaled[0][1],
            cy=scaled[1][0], sy=scaled[1][1],
            cz=scaled[2][0], sz=scaled[2][1],
        )
        try:
            validate_bcc_qca_liv_witness(cand)
            return cand
        except FalsifierError:
            continue
    raise FalsifierError("Failed to snap GPU 3D BCC QCA momentum into an exact Pythagorean quadratic-LIV breach")


def snap_i3322_tightened_from_gpu(raw: dict[str, Any]) -> I3322Witness:
    """Snap GPU high-dimensional (`d >= 16`) I_{3322} candidate strictly above `1001/4000 = 0.25025`."""
    dim = int(raw["dim"])
    if dim < I3322_WAVE2_MIN_DIM or dim % 2 != 1:
        raise FalsifierError(
            f"Wave 2 tightened I3322 snap requires odd dim >= {I3322_WAVE2_MIN_DIM}, got {dim}"
        )
    c_angles = [float(x) for x in raw["c_angles"]]
    if len(c_angles) != dim - 1:
        raise FalsifierError(f"Expected {dim - 1} c_angles for dim={dim}, got {len(c_angles)}")

    prime_pools = (
        ((2, 1), (3, 2), (4, 1)),          # H = 5*13*17 = 1105 (D = 2210, 12-bit!)
        ((2, 1), (3, 2), (4, 1), (5, 2)),  # H = 5*13*17*29 = 32045 (D = 64090, 16-bit)
    )
    best_cand: I3322Witness | None = None
    for primes in prime_pools:
        H, triples = _gaussian_pythagorean_pool(primes)
        D = 2 * H
        c_sn = [H]
        s_sn = [0]
        for cf_v in c_angles:
            best_t = min(triples, key=lambda t: abs(t[0] / H - cf_v))
            c_sn.append(best_t[0])
            s_sn.append(best_t[1])
        c_sn.append(0)
        s_sn.append(H)

        M = [[0.0] * dim for _ in range(dim)]
        for i in range(dim):
            k = i + 1
            ckm1, ck = c_sn[k - 1] / H, c_sn[k] / H
            M[i][i] = ckm1 * ck + 0.5 * (ckm1 - ck) - 1.0 + (0.5 if k == dim else 0.0)
            if i + 1 < dim:
                M[i][i + 1] = M[i + 1][i] = 0.5 * (s_sn[k] / H)
        ev, lam_opt = _jacobi_top_eigenvector(M)
        if ev <= I3322_WAVE2_CEILING_NUM / I3322_WAVE2_CEILING_DEN:
            continue

        even_blks_pos = tuple((H - c_sn[k], s_sn[k], H + c_sn[k]) for k in range(2, dim, 2))
        even_blks_neg = tuple((H - c_sn[k], -s_sn[k], H + c_sn[k]) for k in range(2, dim, 2))
        even_blks_half = tuple((H, H, H) for _ in range(2, dim, 2))
        odd_blks_pos = tuple((H + c_sn[k], s_sn[k], H - c_sn[k]) for k in range(1, dim, 2))
        odd_blks_neg = tuple((H + c_sn[k], -s_sn[k], H - c_sn[k]) for k in range(1, dim, 2))
        odd_blks_half = tuple((H, H, H) for _ in range(1, dim, 2))

        a_specs = (
            BlockProjectorSpec(mode="even", corner=D, blocks=even_blks_pos),
            BlockProjectorSpec(mode="even", corner=D, blocks=even_blks_neg),
            BlockProjectorSpec(mode="odd", corner=D, blocks=odd_blks_half),
        )
        b_specs = (
            BlockProjectorSpec(mode="odd", corner=D, blocks=odd_blks_pos),
            BlockProjectorSpec(mode="odd", corner=0, blocks=odd_blks_neg),
            BlockProjectorSpec(mode="even", corner=D, blocks=even_blks_half),
        )

        for max_param_den in (24, 32, 48, 64, 96, 128, 192, 256):
            lam_int, lam_den = snap_unit_vector_stereographic(lam_opt, max_param_den=max_param_den)
            if 64 * D * D * lam_den * lam_den >= (1 << 62):
                continue
            cand = I3322Witness(
                dim=dim,
                psi_den=lam_den,
                psi_diag=tuple(lam_int),
                a_den=D,
                a_specs=a_specs,
                b_den=D,
                b_specs=b_specs,
            )
            try:
                validate_i3322_tightened_witness(cand)
                if best_cand is None or cand.psi_den < best_cand.psi_den:
                    best_cand = cand
            except FalsifierError:
                continue
        if best_cand is not None:
            return best_cand
    raise FalsifierError(
        f"Failed to snap GPU d={dim} I_{{3322}} candidate above {I3322_WAVE2_CEILING_NUM}/{I3322_WAVE2_CEILING_DEN}"
    )


# ---------------------------------------------------------------------------
# Wave 2 Constructive Tamper-Mutant Battery (100% Fail-Closed Kill)
# ---------------------------------------------------------------------------
def tamper_wave2_word6_swap_lb_to_la_ndjson(valid_word6_ndjson: str) -> str:
    """Swap `wLB` to `wLA` inside a valid Wave 2 Word-6 NDJSON closure (forcing commuting A=B -> Tr(A^6) >= 0)."""
    lines = valid_word6_ndjson.splitlines()
    names: dict[int, str] = {0: ""}
    la_val_id: int | None = None
    lb_line_idx: int | None = None
    for idx, ln in enumerate(lines):
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if "in" in rec and "str" in rec:
            pre = names.get(rec["str"]["pre"], "")
            s = rec["str"]["str"]
            names[int(rec["in"])] = f"{pre}.{s}" if pre else s
        elif "def" in rec:
            nm = names.get(int(rec["def"]["name"]), "")
            if nm == "ForgeFalsifier.Wave2Word6.wLA":
                la_val_id = int(rec["def"]["value"])
            elif nm == "ForgeFalsifier.Wave2Word6.wLB":
                lb_line_idx = idx
    if la_val_id is None or lb_line_idx is None:
        raise FalsifierError("Could not locate wLA/wLB definitions in Wave 2 Word-6 NDJSON")
    rec_lb = json.loads(lines[lb_line_idx])
    rec_lb["def"]["value"] = la_val_id
    lines[lb_line_idx] = json.dumps(rec_lb, separators=(",", ":"))
    return "\n".join(lines) + "\n"


def run_wave2_tamper_mutant_battery(
    *,
    valid_word6_ndjson: str,
    valid_word6_decl: str = "ForgeFalsifier.Wave2Word6.disproved",
    valid_kcbs_witness: KCBSWitness = DEFAULT_KCBS_WITNESS,
    valid_magic_witness: MagicSubMultWitness = DEFAULT_MAGIC_SUBMULT_WITNESS,
    valid_qca_witness: BCCQCALIVWitness = DEFAULT_BCC_QCA_LIV_WITNESS,
    wave1_d15_i3322_witness: I3322Witness | None = None,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
    check_lean: bool = True,
) -> list[dict[str, Any]]:
    """Run all 7 Wave 2 constructive tamper mutants and fail closed if any single mutant survives."""
    results: list[dict[str, Any]] = []

    # Mutant 1: Break KCBS 5-cycle orthogonality (u0 . u1 != 0)
    m1_killed, m1_reason = False, ""
    try:
        bad_us = list(valid_kcbs_witness.us)
        bad_us[0] = (bad_us[0][0] + 1, bad_us[0][1], bad_us[0][2])
        validate_kcbs_witness(KCBSWitness(v_den=valid_kcbs_witness.v_den, v=valid_kcbs_witness.v, us=tuple(bad_us)))  # type: ignore[arg-type]
    except FalsifierError as exc:
        m1_killed, m1_reason = True, str(exc)[:180]
    results.append({"mutant_id": "tamper_wave2_kcbs_non_orthogonal", "killed": m1_killed, "reason": m1_reason})

    # Mutant 2: Valid orthogonal KCBS 5-cycle below classical bound 2 (v = (1,0,0) on standard basis cycle)
    m2_killed, m2_reason = False, ""
    try:
        classical_kcbs = KCBSWitness(
            v_den=1,
            v=(0, 0, 1),
            us=((1, 0, 0), (0, 1, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)),
        )
        validate_kcbs_witness(classical_kcbs)
    except FalsifierError as exc:
        m2_killed, m2_reason = True, str(exc)[:180]
    results.append({"mutant_id": "tamper_wave2_kcbs_classical_bound", "killed": m2_killed, "reason": m2_reason})

    # Mutant 3: Non-commuting Pauli generators (pXI, pZI) in 2-qubit magic stabilizer decomposition
    m3_killed, m3_reason = False, ""
    try:
        bad_terms = (MagicStab2Term(100, "pXI", True, "pZI", True),) + valid_magic_witness.terms[1:]
        validate_magic_submult_witness(
            MagicSubMultWitness(
                rho_den=valid_magic_witness.rho_den,
                rho=valid_magic_witness.rho,
                coeff_den=valid_magic_witness.coeff_den,
                terms=bad_terms,
            )
        )
    except FalsifierError as exc:
        m3_killed, m3_reason = True, str(exc)[:180]
    results.append({"mutant_id": "tamper_wave2_magic_non_commuting_pauli", "killed": m3_killed, "reason": m3_reason})

    # Mutant 4: Commuting diagonal PSD pair for Word-6 (Tr(A^2 B^2 A B) = Tr(A^3 B^3) >= 0)
    m4_killed, m4_reason = False, ""
    try:
        validate_matrix_word6_witness(
            MatrixWord6Witness(
                la=((1, 0, 0), (0, 2, 0), (0, 0, 3)),
                lb=((2, 0, 0), (0, 1, 0), (0, 0, 4)),
            )
        )
    except FalsifierError as exc:
        m4_killed, m4_reason = True, str(exc)[:180]
    results.append({"mutant_id": "tamper_wave2_word6_commuting_psd", "killed": m4_killed, "reason": m4_reason})

    # Mutant 5: BCC QCA coordinate-axis point (inside IR ball, v_g^2 = 1 <= 1 + K^2) AND out-of-IR-ball point (K^2 > 1/4, v_g^2 > 1 + K^2)
    m5a_killed, m5b_killed = False, False
    m5_reason = ""
    try:
        validate_bcc_qca_liv_witness(BCCQCALIVWitness(den=41, cx=40, sx=9, cy=41, sy=0, cz=41, sz=0))
    except FalsifierError as exc:
        m5a_killed = True
        m5_reason = f"axis={str(exc)[:85]}"
    try:
        validate_bcc_qca_liv_witness(BCCQCALIVWitness(den=37, cx=35, sx=12, cy=35, sy=12, cz=35, sz=12))
    except FalsifierError as exc:
        m5b_killed = True
        m5_reason += f" | out_of_ir={str(exc)[:85]}"
    results.append({
        "mutant_id": "tamper_wave2_qca_liv_axis_and_out_of_ir",
        "killed": bool(m5a_killed and m5b_killed),
        "reason": m5_reason,
    })

    # Mutant 6: Wave 1 d=15 I3322 witness (0.25005479) rejected by tightened Wave 2 ceiling 1001/4000
    m6_killed, m6_reason = False, ""
    try:
        w15 = wave1_d15_i3322_witness or snap_i3322_from_gpu(
            {
                "dim": 15,
                "c_angles": [
                    0.928, 0.909, 0.899, 0.894, 0.890, 0.887, 0.885,
                    0.883, 0.882, 0.881, 0.879, 0.871, 0.832, 0.633,
                ],
            }
        )
        validate_i3322_tightened_witness(w15)
    except FalsifierError as exc:
        m6_killed, m6_reason = True, str(exc)[:180]
    results.append({
        "mutant_id": "tamper_wave2_i3322_d15_below_tight_ceiling",
        "killed": m6_killed,
        "reason": m6_reason,
    })

    # Mutant 7: Swap wLB := wLA directly inside valid Word-6 NDJSON -> MUST be refused by kernel.wasm AND Lean v4.37.0!
    m7_killed, m7_reason = False, ""
    try:
        swapped_ndjson = tamper_wave2_word6_swap_lb_to_la_ndjson(valid_word6_ndjson)
        nanoda_refused = False
        try:
            run_nanoda_kernel(swapped_ndjson, valid_word6_decl, kernel_wasm_path=kernel_wasm_path)
        except (KernelRefusal, NanodaFastPathError) as exc:
            nanoda_refused = isinstance(exc, KernelRefusal)
            m7_reason = f"nanoda_refused={nanoda_refused}({str(exc)[:75]})"

        lean_refused = True
        if check_lean:
            try:
                lean_exe = locate_lean()
            except LeanCheckError:
                lean_exe = None
            if lean_exe is not None:
                lean_refused = False
                try:
                    verify_falsifier_closure_with_lean(
                        swapped_ndjson,
                        valid_word6_decl,
                        check_rat=False,
                        lean_bin=lean_exe,
                    )
                except FalsifierLeanCheckError as exc:
                    lean_refused = True
                    m7_reason += f" | lean_refused={str(exc)[:75]}"
        m7_killed = bool(nanoda_refused and lean_refused)
    except Exception as exc:
        m7_killed, m7_reason = False, f"unexpected_error={exc}"
    results.append({
        "mutant_id": "tamper_wave2_kernel_ndjson_swap_dual_refusal",
        "killed": m7_killed,
        "reason": m7_reason,
    })

    if not all(r["killed"] for r in results):
        survivors = [r["mutant_id"] for r in results if not r["killed"]]
        raise FalsifierError(f"Wave 2 constructive tamper mutant(s) SURVIVED: {survivors}")
    return results


# ---------------------------------------------------------------------------
# Wave 2 Colab U2 Phase 2 Governance, Multi-Domain GPU Hunter & Orchestrator
# ---------------------------------------------------------------------------
def is_wave2_protected_session(session_name: str) -> bool:
    """Return True if `session_name` belongs to a sibling/foreign swarm or non-falsifier lane."""
    clean = (session_name or "").strip().lower()
    if not clean:
        return True
    if any(clean.startswith(pref) for pref in FALSIFIER_WAVE2_PROTECTED_PREFIXES):
        return True
    if not any(clean.startswith(pref) for pref in FALSIFIER_WAVE2_ALLOWED_PREFIXES):
        return True
    return False


def assert_wave2_session_safe_to_stop(
    session_name: str,
    *,
    pre_existing_sessions: Sequence[str] = (),
    owned_sessions: Sequence[str] = (),
) -> None:
    """Fail-closed stop guard protecting `pp-swarm-*`, `exp-sys-*`, and all pre-existing sessions."""
    clean = (session_name or "").strip().lower()
    if is_wave2_protected_session(clean):
        raise SiblingSessionProtectionError(
            f"Refusing to stop protected/non-falsifier session {session_name!r}"
        )
    pre_set = {s.strip().lower() for s in pre_existing_sessions if s.strip()}
    if clean in pre_set:
        raise SiblingSessionProtectionError(
            f"Refusing to stop pre-existing session {session_name!r}"
        )
    owned_set = {s.strip().lower() for s in owned_sessions if s.strip()}
    if clean not in owned_set:
        raise SiblingSessionProtectionError(
            f"Refusing to stop unowned session {session_name!r} (owned={sorted(owned_set)})"
        )


def validate_wave2_colab_plan(
    *,
    slot: str,
    session_name: str,
    sku: str,
    max_cu: float,
    ttl_minutes: int,
    requires_fp64: bool,
    slot_balance_cu: float,
    pre_existing_sessions: Sequence[str],
    total_fleet_balance_cu: float | None = None,
    fallback_skus: Sequence[str] = (),
) -> dict[str, Any]:
    """Fail-closed governance gate for Colab U2 Phase 2 ForgeFalsifier Wave 2 (`<= 240 CU`)."""
    violations: list[str] = []
    clean_slot = (slot or "").strip().lower()
    if clean_slot != FALSIFIER_SLOT:
        violations.append(f"wave2_slot_must_be_u2: got {slot!r}")

    clean_name = (session_name or "").strip()
    if not clean_name or clean_name != clean_name.lower():
        violations.append(f"wave2_invalid_session_name: {session_name!r}")
    if is_wave2_protected_session(clean_name):
        violations.append(f"wave2_protected_or_disallowed_session: {session_name!r}")
    pre_lower = {s.strip().lower() for s in pre_existing_sessions if s.strip()}
    if clean_name.lower() in pre_lower:
        violations.append(f"wave2_session_already_active: {session_name!r}")

    if isinstance(max_cu, bool) or not isinstance(max_cu, (int, float)):
        violations.append(f"wave2_max_cu_invalid_type: {max_cu!r}")
    if isinstance(ttl_minutes, bool) or not isinstance(ttl_minutes, int):
        violations.append(f"wave2_ttl_invalid_type: {ttl_minutes!r}")
    if isinstance(slot_balance_cu, bool) or not isinstance(slot_balance_cu, (int, float)):
        violations.append(f"wave2_slot_balance_invalid_type: {slot_balance_cu!r}")
    if total_fleet_balance_cu is not None and (
        isinstance(total_fleet_balance_cu, bool) or not isinstance(total_fleet_balance_cu, (int, float))
    ):
        violations.append(f"wave2_fleet_balance_invalid_type: {total_fleet_balance_cu!r}")

    sku_key = normalize_sku(sku)
    sku_spec = COLAB_SKUS.get(sku_key)
    if sku_spec is None:
        violations.append(f"wave2_unknown_sku: {sku!r}")
    else:
        if bool(requires_fp64) and sku_spec.is_accelerator and sku_key not in FP64_ALLOWED_GPU_SKUS:
            violations.append(
                f"wave2_fp64_sku_banned: {sku_key!r} is banned for JAX_ENABLE_X64=1; use a100 or h100"
            )
        if not isinstance(ttl_minutes, bool) and isinstance(ttl_minutes, int):
            if ttl_minutes < 1 or ttl_minutes > min(MAX_GPU_TTL_MINUTES, sku_spec.max_ttl_minutes):
                violations.append(f"wave2_ttl_out_of_bounds: {ttl_minutes}")
            chain_rates = [sku_spec.cu_per_hr] + [
                COLAB_SKUS[s].cu_per_hr
                for s in map(normalize_sku, fallback_skus)
                if s in COLAB_SKUS and (not requires_fp64 or s in FP64_ALLOWED_GPU_SKUS)
            ]
            worst_cu = round((ttl_minutes / 60.0) * max(chain_rates), 4)
            if not isinstance(max_cu, bool) and isinstance(max_cu, (int, float)) and worst_cu > max_cu:
                violations.append(f"wave2_ttl_worst_cu_exceeds_cap: {worst_cu:.2f} > {max_cu:.2f}")

    if not isinstance(max_cu, bool) and isinstance(max_cu, (int, float)):
        if not math.isfinite(max_cu) or max_cu <= 0.0 or max_cu > FALSIFIER_WAVE2_MAX_CU_CAP:
            violations.append(f"wave2_max_cu_exceeds_cap: {max_cu!r} > {FALSIFIER_WAVE2_MAX_CU_CAP:.1f}")

    reserve_floor = PER_SLOT_RESERVE_FLOOR_CU.get(clean_slot, 1000.0)
    if (
        not isinstance(slot_balance_cu, bool)
        and isinstance(slot_balance_cu, (int, float))
        and not isinstance(max_cu, bool)
        and isinstance(max_cu, (int, float))
    ):
        if not math.isfinite(slot_balance_cu) or (slot_balance_cu - max_cu) < reserve_floor:
            violations.append(
                f"wave2_u2_reserve_floor_breached: {slot_balance_cu:.2f} - {max_cu:.2f} < {reserve_floor:.2f}"
            )
    if (
        total_fleet_balance_cu is not None
        and not isinstance(total_fleet_balance_cu, bool)
        and isinstance(total_fleet_balance_cu, (int, float))
        and not isinstance(max_cu, bool)
        and isinstance(max_cu, (int, float))
    ):
        if not math.isfinite(total_fleet_balance_cu) or (total_fleet_balance_cu - max_cu) < FALSIFIER_WAVE2_TREASURY_FLOOR_CU:
            violations.append(
                f"wave2_treasury_floor_breached: {total_fleet_balance_cu:.2f} - {max_cu:.2f} < {FALSIFIER_WAVE2_TREASURY_FLOOR_CU:.2f}"
            )

    plan = {
        "ok": len(violations) == 0,
        "violations": violations,
        "slot": clean_slot,
        "session_name": clean_name,
        "sku": sku_key,
        "max_cu": max_cu,
        "ttl_minutes": ttl_minutes,
        "requires_fp64": requires_fp64,
        "slot_balance_cu": slot_balance_cu,
        "total_fleet_balance_cu": total_fleet_balance_cu,
        "pre_existing_sessions_count": len(pre_lower),
    }
    if violations:
        raise CircuitBreakerTrippedError(f"ForgeFalsifier Wave 2 preflight rejected: {violations}", violations)
    return plan


def build_colab_wave2_falsifier_gpu_script(
    *,
    output_path: str = "/content/forge_falsifier_wave2_u2_result.json",
    seed: int = 20261227,
    use_fp64: bool = True,
    ttl_minutes: int = FALSIFIER_WAVE2_DEFAULT_TTL_MINUTES,
) -> str:
    """Emit the ephemeral remote Colab U2 JAX GPU worker script for all 5 Wave 2 targets."""
    x64_env = "1" if use_fp64 else "0"
    x64_bool = "True" if use_fp64 else "False"
    dtype_str = "jnp.float64" if use_fp64 else "jnp.float32"
    eps_str = "1e-12" if use_fp64 else "1e-7"
    watchdog_code = render_vm_watchdog(max(60, int(ttl_minutes) * 60))
    # Precompute the 24 real 2-qubit stabilizer 4x4 matrices (scaled by 4) as pure JSON literals
    stab24_mats = [
        _stab2_4scaled_mat4_int(g1, s1, g2, s2)
        for g1, s1, g2, s2 in MAGIC_CANONICAL_24_STAB_SPECS
    ]
    return f'''#!/usr/bin/env python3
"""Ephemeral Colab U2 JAX GPU Conjecture-Hunting Worker (ForgeFalsifier Wave 2)."""
import json
import math
import os
import time

# Arm detached in-VM TTL watchdog before allocating GPU compute
{watchdog_code}

os.environ["JAX_ENABLE_X64"] = "{x64_env}"
import jax
jax.config.update("jax_enable_x64", {x64_bool})
import jax.numpy as jnp

DTYPE = {dtype_str}
EPS = {eps_str}
SEED = {int(seed)}
OUTPUT_PATH = {output_path!r}
STAB24_4X = jnp.asarray({stab24_mats!r}, dtype=DTYPE) * 0.25

t_global = time.perf_counter()
devices = [f"{{d.platform}}:{{d.device_kind}}" for d in jax.devices()]
print(f"[ForgeFalsifier-W2] JAX={{jax.__version__}} x64={{jax.config.jax_enable_x64}} dtype={{DTYPE}} devices={{devices}}", flush=True)


def adam_optimize(loss_fn, init_params, lr=0.03, steps=600):
    val_and_grad = jax.jit(jax.vmap(jax.value_and_grad(loss_fn)))

    @jax.jit
    def step_fn(params, m, v, t):
        vals, grads = val_and_grad(params)
        grads = jnp.where(jnp.isfinite(grads), grads, 0.0)
        m = 0.9 * m + 0.1 * grads
        v = 0.999 * v + 0.001 * (grads * grads)
        m_hat = m / (1.0 - 0.9 ** t)
        v_hat = v / (1.0 - 0.999 ** t)
        params = params - lr * m_hat / (jnp.sqrt(v_hat) + EPS)
        return params, m, v, vals

    m = jnp.zeros_like(init_params)
    v = jnp.zeros_like(init_params)
    params = init_params
    best_vals = jnp.full((init_params.shape[0],), jnp.inf, dtype=DTYPE)
    best_params = init_params
    for s in range(1, steps + 1):
        params, m, v, vals = step_fn(params, m, v, jnp.asarray(float(s), dtype=DTYPE))
        better = jnp.isfinite(vals) & (vals < best_vals)
        best_vals = jnp.where(better, vals, best_vals)
        best_params = jnp.where(better[:, None], params, best_params)
    idx = int(jnp.argmin(best_vals))
    return float(best_vals[idx]), best_params[idx]


# ---------------------------------------------------------------------------
# 1. Quantum Contextuality: 3D KCBS 5-Cycle Violation (KCBS > 2 -> sqrt(5))
# ---------------------------------------------------------------------------
def hunt_kcbs_5cycle(key):
    t0 = time.perf_counter()

    def build_cycle(p):
        v = p[0:3]
        v = v / (jnp.linalg.norm(v) + EPS)
        u0 = p[3:6]
        u0 = u0 / (jnp.linalg.norm(u0) + EPS)
        u2 = p[6:9]
        u2 = u2 / (jnp.linalg.norm(u2) + EPS)
        w = p[9:12]
        # Guarantee u3 perp u2 via Gram-Schmidt, u1 = u0 x u2, u4 = u3 x u0
        u3 = w - jnp.dot(w, u2) * u2
        u3 = u3 / (jnp.linalg.norm(u3) + EPS)
        u1 = jnp.cross(u0, u2)
        u4 = jnp.cross(u3, u0)
        return v, u0, u1, u2, u3, u4

    def neg_kcbs(p):
        v, u0, u1, u2, u3, u4 = build_cycle(p)
        val = (
            (jnp.dot(v, u0) ** 2) / (jnp.dot(u0, u0) + EPS)
            + (jnp.dot(v, u1) ** 2) / (jnp.dot(u1, u1) + EPS)
            + (jnp.dot(v, u2) ** 2) / (jnp.dot(u2, u2) + EPS)
            + (jnp.dot(v, u3) ** 2) / (jnp.dot(u3, u3) + EPS)
            + (jnp.dot(v, u4) ** 2) / (jnp.dot(u4, u4) + EPS)
        )
        return -val

    init = jax.random.normal(key, (4096, 12), dtype=DTYPE)
    best_neg, best_p = adam_optimize(neg_kcbs, init, lr=0.04, steps=600)
    v, u0, u1, u2, u3, u4 = build_cycle(best_p)
    best_val = float(-best_neg)
    elapsed = round(time.perf_counter() - t0, 3)
    print(f"[ForgeFalsifier-W2] 1/5 KCBS hunted 4096 seeds in {{elapsed}}s: KCBS={{best_val:.8f}} (excess=+{{best_val - 2.0:.6f}})", flush=True)
    return {{
        "v": [float(x) for x in v],
        "u0": [float(x) for x in u0],
        "u1": [float(x) for x in u1],
        "u2": [float(x) for x in u2],
        "u3": [float(x) for x in u3],
        "u4": [float(x) for x in u4],
        "kcbs_float": best_val,
        "excess_over_2": float(best_val - 2.0),
        "batch_size": 4096,
        "steps": 600,
        "elapsed_s": elapsed,
    }}


# ---------------------------------------------------------------------------
# 2. Quantum Magic Polytopes: Howard-Campbell Robustness of Magic Sub-Mult
# ---------------------------------------------------------------------------
def hunt_magic_submult(key):
    t0 = time.perf_counter()
    # Optimize 1-qubit Bloch (r, theta) + 24 real 2-qubit stabilizer weights c_j
    def unpack(p):
        r = 0.90 * jax.nn.sigmoid(p[0]) + 0.08
        th = 0.5 * math.pi * jax.nn.sigmoid(p[1])
        bx = r * jnp.cos(th)
        bz = r * jnp.sin(th)
        c = p[2:26]
        return bx, bz, c

    def loss(p):
        bx, bz, c = unpack(p)
        rho = 0.5 * jnp.array([[1.0 + bz, bx], [bx, 1.0 - bz]], dtype=DTYPE)
        kron = jnp.kron(rho, rho)
        recon = jnp.tensordot(c, STAB24_4X, axes=([0], [0]))
        fit_err = jnp.sum((recon - kron) ** 2)
        l1 = jnp.sum(jnp.sqrt(c * c + 1e-6))
        obs1 = bx + bz
        return (l1 - obs1 * obs1) + 400.0 * fit_err

    init = jax.random.normal(key, (2048, 26), dtype=DTYPE) * 0.25
    best_loss, best_p = adam_optimize(loss, init, lr=0.025, steps=900)
    k_fine = jax.random.fold_in(key, 101)
    fine_init = best_p[None, :] + 0.01 * jax.random.normal(k_fine, (128, 26), dtype=DTYPE)
    best_loss, best_p = adam_optimize(loss, fine_init, lr=0.005, steps=800)
    bx, bz, c = unpack(best_p)
    rho = 0.5 * jnp.array([[1.0 + bz, bx], [bx, 1.0 - bz]], dtype=DTYPE)
    recon = jnp.tensordot(c, STAB24_4X, axes=([0], [0]))
    fit_rmse = float(jnp.sqrt(jnp.mean((recon - jnp.kron(rho, rho)) ** 2)))
    l1_val = float(jnp.sum(jnp.abs(c)))
    obs_sq = float((bx + bz) ** 2)
    elapsed = round(time.perf_counter() - t0, 3)
    print(f"[ForgeFalsifier-W2] 2/5 Magic hunted 2048+128 seeds in {{elapsed}}s: R2~={{l1_val:.6f}} vs R1^2>={{obs_sq:.6f}} (rmse={{fit_rmse:.2e}})", flush=True)
    return {{
        "bloch_x": float(bx),
        "bloch_z": float(bz),
        "weights_24": [float(x) for x in c],
        "r2_float": l1_val,
        "r1_sq_lb_float": obs_sq,
        "fit_rmse": fit_rmse,
        "batch_size": 2048,
        "steps": 1700,
        "elapsed_s": elapsed,
    }}


# ---------------------------------------------------------------------------
# 3. Operator / Matrix Inequalities: Hillar-Johnson Word-6 Tr(A^2 B^2 A B) < 0
# ---------------------------------------------------------------------------
def hunt_matrix_word6(key):
    t0 = time.perf_counter()

    def make_factors(p):
        # Lower-triangular 3x3 Cholesky factors LA (6 params), LB (6 params)
        LA = jnp.array([
            [p[0], 0.0, 0.0],
            [p[1], p[2], 0.0],
            [p[3], p[4], p[5]],
        ], dtype=DTYPE)
        LB = jnp.array([
            [p[6], 0.0, 0.0],
            [p[7], p[8], 0.0],
            [p[9], p[10], p[11]],
        ], dtype=DTYPE)
        return LA, LB

    def loss(p):
        LA, LB = make_factors(p)
        A = LA @ LA.T
        B = LB @ LB.T
        A2 = A @ A
        B2 = B @ B
        tr_val = jnp.trace(A2 @ B2 @ A @ B)
        denom = (jnp.sum(A * A) + EPS) ** 1.5 * (jnp.sum(B * B) + EPS) ** 1.5
        return tr_val / denom

    init = jax.random.normal(key, (8192, 12), dtype=DTYPE) * 1.5
    best_norm, best_p = adam_optimize(loss, init, lr=0.05, steps=900)
    k_fine = jax.random.fold_in(key, 202)
    fine_init = best_p[None, :] + 0.02 * jax.random.normal(k_fine, (256, 12), dtype=DTYPE)
    best_norm, best_p = adam_optimize(loss, fine_init, lr=0.01, steps=700)
    LA, LB = make_factors(best_p)
    A = LA @ LA.T
    B = LB @ LB.T
    tr_val = float(jnp.trace((A @ A) @ (B @ B) @ A @ B))
    elapsed = round(time.perf_counter() - t0, 3)
    print(f"[ForgeFalsifier-W2] 3/5 Matrix Word-6 hunted 8192+256 seeds in {{elapsed}}s: Tr(A^2 B^2 A B)={{tr_val:.6e}} (norm={{best_norm:.6e}})", flush=True)
    return {{
        "LA": [[float(LA[i, j]) for j in range(3)] for i in range(3)],
        "LB": [[float(LB[i, j]) for j in range(3)] for i in range(3)],
        "tr_a2b2ab_float": tr_val,
        "normalized_trace": best_norm,
        "batch_size": 8192,
        "steps": 1600,
        "elapsed_s": elapsed,
    }}


# ---------------------------------------------------------------------------
# 4. Discrete QCA / Lattice LIV: 3D BCC Weyl QCA Quadratic-LIV Breach (K^2 <= 1/4)
# ---------------------------------------------------------------------------
def hunt_bcc_qca_liv(key):
    t0 = time.perf_counter()

    def unpack_k(p):
        # Strictly inside positive-cosine IR ball sum sin^2(k_j) <= 0.24
        u = jax.nn.sigmoid(p)
        s_raw = 0.5 * u
        nrm = jnp.sqrt(jnp.sum(s_raw * s_raw) + EPS)
        scale = jnp.minimum(1.0, 0.48 / nrm)
        s = s_raw * scale
        return jnp.arcsin(jnp.clip(s, 0.0, 0.49))

    def loss(p):
        k = unpack_k(p)
        c = jnp.cos(k)
        s = jnp.sin(k)
        D = c[0] * c[1] * c[2] - s[0] * s[1] * s[2]
        gx = -s[0] * c[1] * c[2] - c[0] * s[1] * s[2]
        gy = -c[0] * s[1] * c[2] - s[0] * c[1] * s[2]
        gz = -c[0] * c[1] * s[2] - s[0] * s[1] * c[2]
        grad2 = gx * gx + gy * gy + gz * gz
        k2 = jnp.sum(s * s)
        vg2 = grad2 / (1.0 - D * D + 1e-8)
        return -(vg2 - (1.0 + k2))

    init = jax.random.normal(key, (4096, 3), dtype=DTYPE)
    best_neg, best_p = adam_optimize(loss, init, lr=0.05, steps=500)
    k = unpack_k(best_p)
    c, s = jnp.cos(k), jnp.sin(k)
    D = float(c[0] * c[1] * c[2] - s[0] * s[1] * s[2])
    gx = float(-s[0] * c[1] * c[2] - c[0] * s[1] * s[2])
    gy = float(-c[0] * s[1] * c[2] - s[0] * c[1] * s[2])
    gz = float(-c[0] * c[1] * s[2] - s[0] * s[1] * c[2])
    k2 = float(jnp.sum(s * s))
    vg2 = (gx * gx + gy * gy + gz * gz) / (1.0 - D * D)
    elapsed = round(time.perf_counter() - t0, 3)
    print(f"[ForgeFalsifier-W2] 4/5 BCC QCA LIV hunted 4096 seeds in {{elapsed}}s: v_g^2={{vg2:.6f}} > 1+K^2={{1.0 + k2:.6f}} (K^2={{k2:.6f}})", flush=True)
    return {{
        "kx": float(k[0]),
        "ky": float(k[1]),
        "kz": float(k[2]),
        "k2_float": k2,
        "vg_sq_float": vg2,
        "excess_over_1_plus_k2": float(vg2 - (1.0 + k2)),
        "batch_size": 4096,
        "steps": 500,
        "elapsed_s": elapsed,
    }}


# ---------------------------------------------------------------------------
# 5. Quantum Nonlocality: High-Dimensional (d = 21 >= 16) I_{{3322}} > 1001/4000
# ---------------------------------------------------------------------------
def hunt_i3322_d21(key):
    t0 = time.perf_counter()
    dim = 21

    def build_tridiag_bell(c_inner):
        c_full = jnp.concatenate([
            jnp.ones((1,), dtype=DTYPE),
            c_inner,
            jnp.zeros((1,), dtype=DTYPE),
        ])
        c_prev = c_full[:-1]
        c_curr = c_full[1:]
        diag = c_prev * c_curr + 0.5 * (c_prev - c_curr) - 1.0
        diag = diag.at[dim - 1].add(0.5)
        s_off = 0.5 * jnp.sqrt(jnp.clip(1.0 - c_inner * c_inner, 1e-12, 1.0))
        return jnp.diag(diag) + jnp.diag(s_off, k=1) + jnp.diag(s_off, k=-1)

    def neg_i3322(theta):
        c_inner = 0.9999 * jnp.tanh(theta)
        return -jnp.linalg.eigvalsh(build_tridiag_bell(c_inner))[-1]

    init = jax.random.normal(key, (2048, dim - 1), dtype=DTYPE) * 0.6 + 1.4
    best_neg, best_theta = adam_optimize(neg_i3322, init, lr=0.05, steps=600)
    k_p = jax.random.fold_in(key, 303)
    fine_init = best_theta[None, :] + 0.015 * jax.random.normal(k_p, (256, dim - 1), dtype=DTYPE)
    best_neg, best_theta = adam_optimize(neg_i3322, fine_init, lr=0.003, steps=800)

    c_inner = 0.9999 * jnp.tanh(best_theta)
    evals, evecs = jnp.linalg.eigh(build_tridiag_bell(c_inner))
    best_val = float(evals[-1])
    lam = jnp.abs(evecs[:, -1])
    lam = lam / (jnp.linalg.norm(lam) + EPS)
    elapsed = round(time.perf_counter() - t0, 3)
    print(f"[ForgeFalsifier-W2] 5/5 I3322 d={{dim}} hunted 2048+256 seeds in {{elapsed}}s: I3322={{best_val:.10f}} (excess over 1001/4000=+{{best_val - 0.25025:.8f}})", flush=True)
    return {{
        "dim": dim,
        "c_angles": [float(x) for x in c_inner],
        "lam": [float(x) for x in lam],
        "i3322_float": best_val,
        "excess_over_tight_ceiling": float(best_val - 0.25025),
        "batch_size": 2048,
        "steps": 1400,
        "elapsed_s": elapsed,
    }}


root_key = jax.random.PRNGKey(SEED)
k1, k2, k3, k4, k5 = jax.random.split(root_key, 5)

out = {{
    "schema": "physproof-forge-falsifier-wave2-gpu-raw/v1",
    "epistemic_class": "CLASS_C_NUMERICAL_CANDIDATE",
    "jax_version": jax.__version__,
    "jax_enable_x64": bool(jax.config.jax_enable_x64),
    "devices": devices,
    "seed": SEED,
    "kcbs_5cycle": hunt_kcbs_5cycle(k1),
    "magic_submult": hunt_magic_submult(k2),
    "matrix_word6": hunt_matrix_word6(k3),
    "bcc_qca_liv": hunt_bcc_qca_liv(k4),
    "i3322_d21": hunt_i3322_d21(k5),
    "total_gpu_wall_s": round(time.perf_counter() - t_global, 3),
}}

with open(OUTPUT_PATH, "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2, sort_keys=True)
print("__PP_W2_RESULT_JSON__:" + json.dumps(out, sort_keys=True), flush=True)
'''


def execute_live_u2_wave2_campaign(
    *,
    artifact_dir: Path,
    sku: str = "h100",
    fallback_skus: Sequence[str] = ("a100", "g4", "l4", "t4"),
    requires_fp64: bool = False,
    max_cu: float = FALSIFIER_WAVE2_MAX_CU_CAP,
    ttl_minutes: int = FALSIFIER_WAVE2_DEFAULT_TTL_MINUTES,
    session_name: str = FALSIFIER_WAVE2_SESSION_NAME,
    live_dispatch: bool = False,
    seed: int = 20261227,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Execute the full live Colab U2 Phase 2 Wave 2 GPU -> Snap -> Triple-Kernel CIC_0 campaign."""
    slots_before = load_live_slot_states_from_bitflux(runner=runner)
    u2_before = next((s for s in slots_before if s.slot == FALSIFIER_SLOT), None)
    if u2_before is None or not u2_before.authenticated:
        raise FalsifierError("Colab U2 slot is not authenticated in bitflux-colab.")
    total_fleet_cu = sum(s.balance_cu for s in slots_before if s.authenticated)
    pre_existing_u2 = list_slot_sessions(FALSIFIER_SLOT, runner=runner)

    preflight = validate_wave2_colab_plan(
        slot=FALSIFIER_SLOT,
        session_name=session_name,
        sku=sku,
        max_cu=max_cu,
        ttl_minutes=ttl_minutes,
        requires_fp64=requires_fp64,
        slot_balance_cu=u2_before.balance_cu,
        total_fleet_balance_cu=total_fleet_cu,
        pre_existing_sessions=pre_existing_u2,
        fallback_skus=fallback_skus,
    )
    session = PaidSession(slot=FALSIFIER_SLOT, name=session_name, runner=runner)
    session.check_before_start()

    artifact_dir.mkdir(parents=True, exist_ok=True)
    gpu_script_path = artifact_dir / "u2_forge_falsifier_wave2_worker.py"
    remote_result_path = "/content/forge_falsifier_wave2_u2_result.json"
    local_gpu_result_path = artifact_dir / "u2_forge_falsifier_wave2_result.json"

    allocated_sku = ""
    allocated_fp64 = False
    attempted_skus: list[dict[str, Any]] = []
    t_gpu0 = time.perf_counter()
    gpu_raw: dict[str, Any] = {}

    try:
        raw_candidates = (normalize_sku(sku),) + tuple(normalize_sku(s) for s in fallback_skus)
        candidates: list[str] = []
        for c in raw_candidates:
            if c not in candidates:
                candidates.append(c)
        for cand_sku in candidates:
            if requires_fp64 and cand_sku not in FP64_ALLOWED_GPU_SKUS and cand_sku != "cpu-highram":
                continue
            flags = _SKU_TO_COLAB_FLAGS.get(cand_sku)
            if not flags:
                continue
            try:
                p_new = session.new(flags)
            except subprocess.TimeoutExpired:
                session.stop_or_raise()
                attempted_skus.append({"sku": cand_sku, "status": "timeout"})
                continue
            if p_new.returncode == 0:
                allocated_sku = cand_sku
                allocated_fp64 = cand_sku in FP64_ALLOWED_GPU_SKUS
                attempted_skus.append({"sku": cand_sku, "status": "allocated"})
                break
            session.stop_or_raise()
            attempted_skus.append({
                "sku": cand_sku,
                "status": f"rc_{p_new.returncode}",
                "detail": ((p_new.stderr or "") + (p_new.stdout or ""))[-180:].strip(),
            })
        if not allocated_sku:
            raise RuntimeError(
                f"Unable to provision {session_name} on U2 across {candidates}: {attempted_skus}"
            )

        gpu_script_path.write_text(
            build_colab_wave2_falsifier_gpu_script(
                output_path=remote_result_path,
                seed=seed,
                use_fp64=allocated_fp64,
                ttl_minutes=ttl_minutes,
            ),
            encoding="utf-8",
            newline="\n",
        )

        env = dict(os.environ)
        env["PHYSPROOF_LIVE_ROOM"] = FALSIFIER_LIVE_ROOM
        if not live_dispatch:
            env["BITFLUX_NO_AUTOSTREAM"] = "1"

        precision_tag = "FP64" if allocated_fp64 else "FP32"
        p_exec = runner(
            [
                "bitflux-colab", "--slot", FALSIFIER_SLOT,
                "exec", "-s", session_name,
                "-f", str(gpu_script_path),
                "--target", f"ForgeFalsifier Wave 2 U2 {allocated_sku.upper()} {precision_tag}",
                "--timeout", "1800",
            ],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=ttl_minutes * 60 + 120,
        )
        (artifact_dir / "u2_wave2_gpu_worker.log").write_text(
            (p_exec.stdout or "") + "\n--- STDERR ---\n" + (p_exec.stderr or ""),
            encoding="utf-8",
        )
        if p_exec.returncode != 0:
            raise RuntimeError(
                f"Remote U2 Wave 2 GPU worker failed (rc={p_exec.returncode}): "
                f"{((p_exec.stderr or '') + (p_exec.stdout or ''))[-500:]}"
            )

        p_dl = runner(
            [
                "bitflux-colab", "--slot", FALSIFIER_SLOT, "--no-stream",
                "download", "-s", session_name,
                remote_result_path, str(local_gpu_result_path),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if p_dl.returncode == 0 and local_gpu_result_path.is_file():
            gpu_raw = json.loads(local_gpu_result_path.read_text(encoding="utf-8"))
        else:
            for ln in (p_exec.stdout or "").splitlines():
                if ln.startswith("__PP_W2_RESULT_JSON__:"):
                    gpu_raw = json.loads(ln.split(":", 1)[1].strip())
                    local_gpu_result_path.write_text(
                        json.dumps(gpu_raw, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8",
                    )
                    break
        if not gpu_raw:
            raise RuntimeError("Failed to retrieve JSON results from U2 Wave 2 GPU worker.")
    finally:
        assert_wave2_session_safe_to_stop(
            session_name,
            pre_existing_sessions=pre_existing_u2,
            owned_sessions=(session_name,),
        )
        stop = session.stop()
        if not stop.confirmed:
            print(session.warning(stop), file=sys.stderr, flush=True)

    gpu_wall_s = round(time.perf_counter() - t_gpu0, 3)
    post_sessions_u2: tuple[str, ...] | None = None
    u2_after = None
    try:
        post_sessions_u2 = list_slot_sessions(FALSIFIER_SLOT, runner=runner)
        slots_after = load_live_slot_states_from_bitflux(runner=runner)
        u2_after = next((s for s in slots_after if s.slot == FALSIFIER_SLOT), None)
    except (RuntimeError, subprocess.SubprocessError, OSError, ValueError) as exc:
        print(f"Cannot read U2 after Wave 2 run: {exc}", file=sys.stderr, flush=True)
    settled_u2_cu = round(max(0.0, u2_before.balance_cu - u2_after.balance_cu), 4) if u2_after else None
    sku_rate = COLAB_SKUS.get(allocated_sku, COLAB_SKUS["h100"]).cu_per_hr
    est_u2_cu = round(sku_rate * (gpu_wall_s / 3600.0), 4)

    # Phase 2: Exact rational/algebraic snapping from live GPU output -> Triple-Kernel CIC_0 proofs!
    kcbs_w = snap_kcbs_from_gpu(gpu_raw["kcbs_5cycle"])
    magic_w = snap_magic_submult_from_gpu(gpu_raw["magic_submult"])
    word6_w = snap_matrix_word6_from_gpu(gpu_raw["matrix_word6"])
    qca_w = snap_bcc_qca_liv_from_gpu(gpu_raw["bcc_qca_liv"])
    i3322_w = snap_i3322_tightened_from_gpu(gpu_raw["i3322_d21"])

    certs_dir = artifact_dir / "certs_wave2"
    certs_dir.mkdir(parents=True, exist_ok=True)
    verified_conjectures: list[dict[str, Any]] = []
    dispatches: list[dict[str, Any]] = []

    compiled_cases = [
        (
            compile_kcbs_disproof(kcbs_w),
            asdict(kcbs_w),
            f"Wave 2 KCBS 5-cycle contextuality disproof: exact 3D rational rays achieve KCBS={validate_kcbs_witness(kcbs_w)['kcbs_float']:.6f} > 2.",
            "Klyachko-Can-Binicioglu-Shumovsky (PRL 101, 020403, 2008) state-dependent quantum contextuality proved universally with 0 axioms and 0 Nat shortcuts.",
        ),
        (
            compile_magic_submult_disproof(magic_w),
            asdict(magic_w),
            f"Wave 2 Howard-Campbell Robustness of Magic sub-multiplicativity disproof: R2(rho (x) rho) <= {validate_magic_submult_witness(magic_w)['r2_upper_bound_float']:.4f} < {validate_magic_submult_witness(magic_w)['r1_sq_lower_bound_float']:.4f} <= R1(rho)^2.",
            "Howard & Campbell (PRL 118, 090501, 2017) magic-state resource sub-multiplicativity over exact 2-qubit real stabilizer polytope, verified 0-axiom in CIC_0.",
        ),
        (
            compile_matrix_word6_disproof(word6_w),
            asdict(word6_w),
            f"Wave 2 degree-6 PSD matrix word trace negativity disproof: explicit 3x3 integer Cholesky pair yields Tr(A^2 B^2 A B) = {validate_matrix_word6_witness(word6_w)['tr_a2b2ab_int']} < 0.",
            "Hillar-Johnson / Klep-Schweighofer sharp minimum degree-6, dimension-3 counterexample to BMV-type matrix word trace positivity.",
        ),
        (
            compile_bcc_qca_liv_disproof(qca_w),
            asdict(qca_w),
            f"Wave 2 3D BCC Weyl QCA quadratic-LIV disproof: exact Pythagorean momentum (d={qca_w.den}) in IR ball K^2 <= 1/4 gives v_g^2 > 1 + K^2.",
            "Aligned with CNL-20261227-2F80: exact rational lattice refutation of naive isotropic continuum-limit quadratic dispersion on the 3D BCC Weyl QCA.",
        ),
        (
            compile_i3322_tightened_disproof(i3322_w),
            asdict(i3322_w),
            f"Wave 2 tightened high-dimensional I_{{3322}} disproof: exact rational d={i3322_w.dim} projective strategy breaches 1001/4000 = 0.25025.",
            "Strengthens Wave 1 d=15 breach to d >= 16 and strictly > 1001/4000 with internal pure-CIC_0 implication to Wave 1 quarter ceiling.",
        ),
    ]

    word6_ndjson_for_mutants = ""
    word6_decl_for_mutants = ""

    for (decl_name, ndjson_text, meta), witness_dict, summary_txt, phys_note in compiled_cases:
        cid = meta["conjecture_id"]
        if cid == "matrix_word6_trace_negativity_breach":
            word6_ndjson_for_mutants = ndjson_text
            word6_decl_for_mutants = decl_name
        cert_rec = verify_falsification_certificate(
            conjecture_id=cid,
            domain=meta["domain"],
            decl_name=decl_name,
            ndjson_text=ndjson_text,
            mm0_claim=meta["mm0_claim"],
            out_dir=certs_dir,
            check_lean=True,
            check_rat=True,
            require_lean=True,
        )
        assert_wave2_triple_kernel_receipt(cert_rec)
        meta_clean = {k: v for k, v in meta.items() if k != "mm0_claim"}
        cert_rec["allocated_sku"] = allocated_sku
        cert_rec["witness"] = witness_dict
        cert_rec["exact_metrics"] = meta_clean
        verified_conjectures.append(cert_rec)

        disp = emit_counterexample_breakthrough_dispatch(
            cert_receipt=cert_rec,
            summary=summary_txt,
            physics_note=phys_note,
            dry_run=not live_dispatch,
        )
        dispatches.append({"conjecture_id": cid, "ok": bool(disp.get("ok")), "dry_run": not live_dispatch})

    mutants = run_wave2_tamper_mutant_battery(
        valid_word6_ndjson=word6_ndjson_for_mutants,
        valid_word6_decl=word6_decl_for_mutants,
        valid_kcbs_witness=kcbs_w,
        valid_magic_witness=magic_w,
        valid_qca_witness=qca_w,
        check_lean=True,
    )

    receipt = {
        "schema": SCHEMA_FALSIFIER_WAVE2_RECEIPT,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kernel_authority": KERNEL_AUTHORITY,
        "slot": FALSIFIER_SLOT,
        "session_name": session_name,
        "allocated_sku": allocated_sku,
        "attempted_skus": attempted_skus,
        "jax_version": gpu_raw.get("jax_version", ""),
        "jax_enable_x64": bool(gpu_raw.get("jax_enable_x64", False)),
        "gpu_devices": list(gpu_raw.get("devices") or []),
        "gpu_wall_s": gpu_wall_s,
        "u2_balance_before_cu": u2_before.balance_cu,
        "u2_balance_after_cu": u2_after.balance_cu if u2_after else None,
        "total_fleet_balance_before_cu": total_fleet_cu,
        "settled_u2_cu": settled_u2_cu,
        "estimated_u2_cu": est_u2_cu,
        "max_cu_cap": max_cu,
        "session_stopped_cleanly": stop.confirmed,
        "pre_existing_u2_sessions": list(pre_existing_u2),
        "post_stop_u2_sessions": None if post_sessions_u2 is None else list(post_sessions_u2),
        "preflight": preflight,
        "domains_covered": sorted({c["domain"] for c in verified_conjectures}),
        "falsified_count": len(verified_conjectures),
        "falsified_conjectures": verified_conjectures,
        "tamper_mutants": mutants,
        "tamper_mutants_killed": sum(1 for m in mutants if m["killed"]),
        "tamper_mutants_total": len(mutants),
        "live_dispatches": dispatches,
    }
    assert_zero_pii(json.dumps(receipt, sort_keys=True), context="forge_falsifier_wave2_receipt")
    (artifact_dir / "forge_falsifier_wave2_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="ForgeFalsifier — Autonomous Tri-Ultra GPU Conjecture-Breaker & Pure-CIC_0 Counterexample Engine"
    )
    ap.add_argument("--execute-u2", action="store_true", help="Execute live Wave 1 GPU hunt on Colab U2 (exp-falsifier-u2).")
    ap.add_argument("--execute-u2-wave2", action="store_true", help="Execute live Wave 2 GPU hunt on Colab U2 (exp-eng-falsifier-u2).")
    ap.add_argument("--sku", default="a100", help="Primary Colab GPU SKU on U2 (default: a100; falls back g4->h100->l4->t4 on HTTP 503).")
    ap.add_argument("--require-fp64", action="store_true", help="Require native FP64 GPU SKU (a100/h100 only; disables non-FP64 fallback).")
    ap.add_argument("--max-cu", type=float, default=FALSIFIER_MAX_CU_CAP, help="Hard CU cap (<= 12.0 Wave 1, <= 240.0 Wave 2).")
    ap.add_argument("--ttl-minutes", type=int, default=FALSIFIER_DEFAULT_TTL_MINUTES, help="In-VM TTL watchdog minutes.")
    ap.add_argument("--artifact-dir", default="", help="Output directory for receipts and closures.")
    ap.add_argument("--no-live-dispatch", action="store_true", help="Dry-run live breakthrough dispatches.")
    ap.add_argument("--seed", type=int, default=20261222, help="PRNG seed for remote JAX GPU hunt.")
    args = ap.parse_args(argv)

    out_dir = Path(args.artifact_dir) if args.artifact_dir else (Path.home() / ".cache" / "forge-falsifier")
    if args.execute_u2_wave2:
        exit_on_sigterm()
        w2_sku = "h100" if args.sku == "a100" else args.sku
        w2_cap = FALSIFIER_WAVE2_MAX_CU_CAP if args.max_cu == FALSIFIER_MAX_CU_CAP else args.max_cu
        receipt = execute_live_u2_wave2_campaign(
            artifact_dir=out_dir,
            sku=w2_sku,
            requires_fp64=args.require_fp64,
            max_cu=w2_cap,
            ttl_minutes=args.ttl_minutes,
            live_dispatch=not args.no_live_dispatch,
            seed=args.seed,
        )
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return 0 if receipt["session_stopped_cleanly"] else 1
    if args.execute_u2:
        exit_on_sigterm()
        receipt = execute_live_u2_campaign(
            artifact_dir=out_dir,
            sku=args.sku,
            requires_fp64=args.require_fp64,
            max_cu=args.max_cu,
            ttl_minutes=args.ttl_minutes,
            live_dispatch=not args.no_live_dispatch,
            seed=args.seed,
        )
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return 0 if receipt["session_stopped_cleanly"] else 1

    print("Dry-run: use --execute-u2 or --execute-u2-wave2 to run the live Colab U2 GPU falsifier campaign.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
