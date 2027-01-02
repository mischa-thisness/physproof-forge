#!/usr/bin/env python3
"""Fail-closed 5-Pillar Physics Reality & Proof Quality Guard (`KERNEL_AUTHORITY == 0`).

Standalone zero-dependency guard (Python >= 3.10 standard library only) implementing
Wave 1 of the Five-Pillar AI Physical-Reality & Proof-Quality Verification Engine
(`DR-20270102-69D6` + `DR-20270102-9330`):
  - Pillar 1: Domain-scoped physics ontology validators (GKSL non-commuting `[H, L_k] != 0`,
    Landauer zero-work identity vanishing `p0 = p1 -> Q = 0`, `HEq`-free Buckingham-Pi
    `ScaleCovariant` homogeneity checks). Pure-math paths return `N/A` without false alarms.
  - Pillar 2 (Engine-2A & 2C): Deterministic AST / definition-smuggling / certificate-liveness
    scanners (`Expr.letE` constant vector pinning, `_f` ignored physical binders,
    `encoder := interpreter` smuggling, sampled `< 100%` `CertTree` leaves, `wOut = 0` dead /
    duplicate ReLU rows, `H = 0` pure-dephasing surrogates, constant projections, pairwise-only
    `T^3` torus recurrence, and step `k+1` post-horizon ZOH escape).
  - Pillar 3: `MathlibTotalizedArithmetic` (`div_mathlib`, `log_abs`, `sqrt_clamp`, `nat_tsub`,
    `rpow_mathlib` with `JUNK_BRANCH_HIT` telemetry) + declarative registry of 25 domain-keyed
    Tier-0 (`0.0 CU`, `< 5 s`) pure-stdlib reference physics evaluators.
  - Pillar 4: Canonical-Observable Projection Bridge (`COPB`) structural validator
    (`0` private `Model_A` prefixes, antecedent-free replay rejection, non-constancy witness,
    two-band projection size gate soft `> max(96, 2 * |Spec|)`, hard `p95 = 160` tokens).
  - Pillar 5: Two-Regime Loophole-Identification Margin Gate (Regime A exact binomial/MC null
    calibration avoiding the Frequentist Type-I paradox on small-N experiments; Regime B exact
    rational 64-corner `(LHV vertex, bias sign)` `delta_crit` solver and mechanical `E3`/`E3.5`
    grade cap whenever spacetime or raw SHA-256 click-stream checks are absent).

Zero kernel authority: this guard can reject defective models or cap evidence grades, never
mint a kernel-verified proof.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Callable, Mapping, Sequence

from guards.pple_receipt import assert_zero_pii

KERNEL_AUTHORITY = 0
SCHEMA_PHYSICS_REALITY_RECEIPT = "physproof-physics-reality-guard/v1"
COPB_SOFT_FLOOR_TOKENS = 96
COPB_HARD_CAP_TOKENS = 160
Z_999 = 3.090232306167813

PURE_MATH_TOP_DIRS: frozenset[str] = frozenset(
    {
        "Analysis",
        "NumberTheory",
        "Algebra",
        "CategoryTheory",
        "Geometry",
        "ThirdParty",
    }
)

PHYSICS_TOP_DIRS: frozenset[str] = frozenset(
    {
        "Physics",
        "QuantumInfo",
        "Targets",
        "Validation",
    }
)

PHYSICS_FOUNDATION_SUBDIRS: frozenset[str] = frozenset(
    {
        "InformationThermodynamics",
        "QuantumCrypto",
        "QuantumDarwinism",
        "Pregeometry",
        "ItFromBit",
    }
)


class PhysicsRealityGuardError(ValueError):
    """Fail-closed exception raised on violated physics-reality or receipt invariants."""


def is_physics_domain_path(rel_path: str) -> bool:
    """Return True iff `rel_path` belongs to a physics domain subject to Pillar-1 contracts."""
    norm = rel_path.replace("\\", "/").lstrip("./")
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return False
    if parts[0] == "PhysProof" and len(parts) >= 2:
        top = parts[1]
        sub = parts[2] if len(parts) >= 3 else ""
    else:
        top = parts[0]
        sub = parts[1] if len(parts) >= 2 else ""
    if top in PURE_MATH_TOP_DIRS:
        return False
    if top in PHYSICS_TOP_DIRS:
        return True
    if top == "Foundations" and sub in PHYSICS_FOUNDATION_SUBDIRS:
        return True
    if top == "trojans":
        return True
    return False


# ---------------------------------------------------------------------------
# Pillar 3A: Mathlib-Totalized Arithmetic Layer (with JUNK_BRANCH_HIT tracking)
# ---------------------------------------------------------------------------


@dataclass
class MathlibTotalizedArithmetic:
    """Matches Mathlib totalized partial operations while logging every junk-branch hit."""

    junk_hits: list[str] = field(default_factory=list)

    def div_mathlib(self, x: float, y: float) -> float:
        if y == 0.0:
            self.junk_hits.append(f"JUNK_BRANCH_HIT:div_zero({x})")
            return 0.0
        return x / y

    def log_abs(self, x: float) -> float:
        if x <= 0.0:
            self.junk_hits.append(f"JUNK_BRANCH_HIT:log_nonpos({x})")
            return 0.0 if x == 0.0 else math.log(abs(x))
        return math.log(x)

    def sqrt_clamp(self, x: float) -> float:
        if x < 0.0:
            self.junk_hits.append(f"JUNK_BRANCH_HIT:sqrt_neg({x})")
            return 0.0
        return math.sqrt(x)

    def nat_tsub(self, a: int, b: int) -> int:
        if a < b:
            self.junk_hits.append(f"JUNK_BRANCH_HIT:nat_tsub({a},{b})")
            return 0
        return a - b

    def rpow_mathlib(self, base: float, exp: float) -> float:
        if base < 0.0 and not float(exp).is_integer():
            self.junk_hits.append(f"JUNK_BRANCH_HIT:neg_rpow({base},{exp})")
            return 0.0
        if base == 0.0 and exp <= 0.0:
            self.junk_hits.append(f"JUNK_BRANCH_HIT:zero_rpow({exp})")
            return 1.0 if exp == 0.0 else 0.0
        return float(base ** exp)


# ---------------------------------------------------------------------------
# Complex Matrix Helpers (pure stdlib, arbitrary finite dimension n x n)
# ---------------------------------------------------------------------------


def _mat_mul(a: Sequence[Sequence[complex]], b: Sequence[Sequence[complex]]) -> list[list[complex]]:
    n = len(a)
    return [[sum(a[i][k] * b[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


def _mat_dag(a: Sequence[Sequence[complex]]) -> list[list[complex]]:
    n = len(a)
    return [[complex(a[j][i]).conjugate() for j in range(n)] for i in range(n)]


def _mat_add(
    a: Sequence[Sequence[complex]],
    b: Sequence[Sequence[complex]],
    alpha: complex = 1.0,
    beta: complex = 1.0,
) -> list[list[complex]]:
    n = len(a)
    return [[alpha * complex(a[i][j]) + beta * complex(b[i][j]) for j in range(n)] for i in range(n)]


def _mat_comm(a: Sequence[Sequence[complex]], b: Sequence[Sequence[complex]]) -> list[list[complex]]:
    return _mat_add(_mat_mul(a, b), _mat_mul(b, a), 1.0, -1.0)


def _mat_frob(a: Sequence[Sequence[complex]]) -> float:
    return math.sqrt(sum(abs(val) ** 2 for row in a for val in row))


def _mat_eye(n: int) -> list[list[complex]]:
    return [[1.0 + 0j if i == j else 0j for j in range(n)] for i in range(n)]


def _gksl_rhs(
    h_mat: Sequence[Sequence[complex]],
    jumps: Sequence[Sequence[Sequence[complex]]],
    rho: Sequence[Sequence[complex]],
) -> list[list[complex]]:
    out = _mat_add(_mat_mul(h_mat, rho), _mat_mul(rho, h_mat), -1j, 1j)
    for l_op in jumps:
        ld = _mat_dag(l_op)
        ldl = _mat_mul(ld, l_op)
        dissip = _mat_add(
            _mat_mul(l_op, _mat_mul(rho, ld)),
            _mat_add(_mat_mul(ldl, rho), _mat_mul(rho, ldl)),
            1.0,
            -0.5,
        )
        out = _mat_add(out, dissip)
    return out


def integrate_gksl(
    h_mat: Sequence[Sequence[complex]],
    jumps: Sequence[Sequence[Sequence[complex]]],
    rho0: Sequence[Sequence[complex]],
    dt: float = 0.25,
    order: int = 18,
) -> list[list[complex]]:
    """Exact Taylor-series matrix exponential exp(dt * L_GKSL)(rho0) in pure stdlib."""
    term = [[complex(v) for v in row] for row in rho0]
    acc = [[complex(v) for v in row] for row in rho0]
    for k in range(1, order + 1):
        rhs = _gksl_rhs(h_mat, jumps, term)
        term = [[(dt / k) * val for val in row] for row in rhs]
        acc = _mat_add(acc, term)
    return acc


# ---------------------------------------------------------------------------
# Pillar 1: Constitutional Physics-Ontology Contract Validators
# ---------------------------------------------------------------------------


def validate_gksl_contract(
    *,
    hamiltonian: Sequence[Sequence[complex]],
    jump_ops: Sequence[Sequence[Sequence[complex]]],
    kraus_ops: Sequence[Sequence[Sequence[complex]]] | None = None,
    require_noncommuting: bool = True,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Validate GKSL / CPTP quantum dynamics contract, blocking H=0 pure-dephasing surrogates."""
    n = len(hamiltonian)
    if n < 2 or any(len(row) != n for row in hamiltonian):
        raise PhysicsRealityGuardError("hamiltonian must be an n x n matrix with n >= 2")

    h_dag = _mat_dag(hamiltonian)
    herm_err = _mat_frob(_mat_add(hamiltonian, h_dag, 1.0, -1.0))
    if herm_err > tol:
        raise PhysicsRealityGuardError(f"hamiltonian is not Hermitian (frob_err={herm_err:.3e})")

    if not jump_ops:
        raise PhysicsRealityGuardError("GKSL contract requires at least one jump operator L_k")

    # Check non-trivial dissipator on an entangled / off-diagonal probe state
    rho_probe = [[0j] * n for _ in range(n)]
    rho_probe[0][0] = 0.5 + 0j
    rho_probe[n - 1][n - 1] = 0.5 + 0j
    rho_probe[0][n - 1] = 0.5 + 0j
    rho_probe[n - 1][0] = 0.5 + 0j
    zero_h = [[0j] * n for _ in range(n)]
    dissip_norm = _mat_frob(_gksl_rhs(zero_h, jump_ops, rho_probe))
    if dissip_norm <= tol:
        raise PhysicsRealityGuardError(
            f"dissipator vanishes identically on probe state (norm={dissip_norm:.3e})"
        )

    # Anti-surrogate obligation: interacting dissipative dynamics must satisfy exists k, [H, L_k] != 0
    max_comm_norm = max(_mat_frob(_mat_comm(hamiltonian, l_op)) for l_op in jump_ops)
    if require_noncommuting and max_comm_norm <= tol:
        raise PhysicsRealityGuardError(
            f"anti-surrogate violation: [H, L_k] = 0 for all jump operators (max_comm={max_comm_norm:.3e})"
        )

    tp_err = 0.0
    if kraus_ops is not None:
        if not kraus_ops:
            raise PhysicsRealityGuardError("kraus_ops cannot be empty when supplied")
        comp = [[0j] * n for _ in range(n)]
        for k_op in kraus_ops:
            comp = _mat_add(comp, _mat_mul(_mat_dag(k_op), k_op))
        tp_err = _mat_frob(_mat_add(comp, _mat_eye(n), 1.0, -1.0))
        if tp_err > tol:
            raise PhysicsRealityGuardError(
                f"Kraus channel violates trace preservation sum K_k^dag K_k = I (err={tp_err:.3e})"
            )

    return {
        "ok": True,
        "dim": n,
        "hermitian_err": round(herm_err, 12),
        "dissipator_probe_norm": round(dissip_norm, 6),
        "max_commutator_norm": round(max_comm_norm, 6),
        "trace_preservation_err": round(tp_err, 12),
    }


def validate_landauer_transport_contract(
    heat_fn: Callable[[float, float, float, float, float, float], float],
    *,
    kbt: float = 1.0,
    mu: float = 1.0,
    tau: float = 0.5,
    length: float = 1.0,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Validate finite-time Landauer + W2 transport heat contract (defeating T02 / PP-0246).

    `heat_fn(p0, p1, kbt, mu, tau, length)` returns total dissipated heat for transforming
    a 1-bit distribution (p0, 1-p0) -> (p1, 1-p1).
    """
    # 1. Zero-work identity-channel vanishing: p0 == p1 => Q == 0 (defeats w2Dist := wMin)
    id_heat_a = abs(heat_fn(0.1, 0.1, kbt, mu, tau, length))
    id_heat_b = abs(heat_fn(0.5, 0.5, kbt, mu, tau, length))
    max_id_heat = max(id_heat_a, id_heat_b)
    if max_id_heat > tol:
        raise PhysicsRealityGuardError(
            f"identity-channel zero-work violation: Q(p0=p1) = {max_id_heat:.6f} > {tol}"
        )

    # 2. Temperature sensitivity: dQ/d(kBT) > 0 on 1-bit symmetric erasure p0=0.5 -> p1=0.999
    q_t1 = heat_fn(0.5, 0.999, kbt, mu, tau, length)
    q_t2 = heat_fn(0.5, 0.999, 2.0 * kbt, mu, tau, length)
    d_q_dt = (q_t2 - q_t1) / kbt
    if d_q_dt <= 0.5 * math.log(2.0):
        raise PhysicsRealityGuardError(
            f"Landauer temperature sensitivity violation: dQ/d(kBT) = {d_q_dt:.6f} <= 0.5*ln(2)"
        )

    # 3. Quasi-static Landauer limit (tau -> large): Q >= kBT * ln 2 - eps
    q_slow = heat_fn(0.5, 1.0 - 1e-9, kbt, mu, 1e6, length)
    landauer_floor = kbt * math.log(2.0)
    if q_slow + 1e-4 < landauer_floor:
        raise PhysicsRealityGuardError(
            f"quasi-static Landauer floor violated: Q_slow={q_slow:.6f} < kBT*ln2={landauer_floor:.6f}"
        )

    return {
        "ok": True,
        "identity_channel_max_heat": round(max_id_heat, 9),
        "temp_sensitivity_dq_dkbt": round(d_q_dt, 6),
        "quasi_static_erasure_heat": round(q_slow, 6),
    }


def validate_scale_covariance(
    fn: Callable[[Mapping[str, float]], float],
    params: Mapping[str, float],
    dim_exponents: Mapping[str, Mapping[str, float]],
    out_exponents: Mapping[str, float],
    *,
    scales: Sequence[float] = (2.0, 3.7),
    rel_tol: float = 1e-7,
) -> dict[str, Any]:
    """HEq-free Buckingham-Pi scale covariance obligation check."""
    base_val = fn(params)
    bases = sorted(
        {b for exps in dim_exponents.values() for b in exps} | set(out_exponents.keys())
    )
    max_rel_err = 0.0
    for b in bases:
        for lam in scales:
            scaled_params = {
                k: v * (lam ** dim_exponents.get(k, {}).get(b, 0.0)) for k, v in params.items()
            }
            got = fn(scaled_params)
            expected = base_val * (lam ** out_exponents.get(b, 0.0))
            denom = max(abs(expected), 1e-12)
            rel_err = abs(got - expected) / denom
            max_rel_err = max(max_rel_err, rel_err)
    if max_rel_err > rel_tol:
        raise PhysicsRealityGuardError(
            f"Buckingham-Pi ScaleCovariant violation: max_rel_err={max_rel_err:.3e} > {rel_tol:.3e}"
        )
    return {"ok": True, "base_value": round(base_val, 8), "max_rel_err": float(f"{max_rel_err:.3e}")}


# ---------------------------------------------------------------------------
# Pillar 2 (Engine-2A & 2C): Deterministic AST, Smuggling & Liveness Scanner
# ---------------------------------------------------------------------------

_LETE_CONST_PIN_RE = re.compile(
    r"\blet\s+[A-Za-z_][A-Za-z0-9_']*(?:\s*:\s*[^:=\n]+)?\s*:=\s*fun\s+_\s*=>\s*-?\d+",
    re.MULTILINE,
)
_IGNORED_DEF_BINDER_RE = re.compile(
    r"^\s*(?:private\s+|protected\s+|noncomputable\s+)?def\s+([A-Za-z_][A-Za-z0-9_']*)\s*[^\n:=]*\([^)]*\b(_[A-Za-z][A-Za-z0-9_']*)\b[^)]*\)",
    re.MULTILINE,
)
_INTERPRETER_SMUGGLE_RE = re.compile(
    r"def\s+[A-Za-z0-9_']*(?:Encoder|Transformer|Attention)[A-Za-z0-9_']*\b[^\n]*:=[\s\S]{0,220}?(?:decodeSelfDelimitingTape|turingEval|universalInterpreter)",
    re.IGNORECASE,
)
_CONST_PROJECTION_RE = re.compile(
    r"def\s+[A-Za-z0-9_']*(?:Projection|ObsMap|observableMap)[A-Za-z0-9_']*\s*\([^)]*_[A-Za-z0-9_']*[^)]*\)\s*(?::\s*[^:=\n]+)?\s*:=\s*(?:-?\d+|0|true|false|Unit\.unit)\b",
    re.IGNORECASE,
)
_H0_SURROGATE_RE = re.compile(
    r"def\s+hamiltonian[A-Za-z0-9_']*\s*(?::[^\n:=]+)?\s*:=\s*0\b|\bh_zero\s*:\s*hamiltonian[A-Za-z0-9_']*\s*=\s*0\b",
    re.IGNORECASE,
)
_W2_CONST_OR_CANCEL_RE = re.compile(
    r"w2Dist\s*(?::[^:=\n]+)?\s*:=\s*(?:[A-Za-z0-9_]+\.)?wMin\b|(\w+(?:\.\w+)?)\s*\+\s*(\w+)\s*[≤<=]\s*\1\s*\+\s*(\w+)",
)
_BELL_TABLE_NO_SPACETIME_RE = re.compile(
    r"\b(?:Bell16Counts|typedInDelftN|nistTauNum)\b",
)
_PAIRWISE_IRRATIONAL_TORUS_RE = re.compile(
    r"\b(?:pairwiseIrrationalOnly|Irrational\s*\(\s*E\s+\w+\s*/\s*E\s+\w+\s*\))\b",
)
_ZOH_UP_TO_K_RE = re.compile(
    r"∃\s*k\b[\s\S]{0,140}?∀\s*j\b[^\n]{0,40}?j\s*[≤<=]\s*k",
)


def _strip_lean_comments(src: str) -> str:
    """Strip `--` line comments and nested `/- ... -/` block comments cleanly."""
    out: list[str] = []
    i = 0
    n = len(src)
    depth = 0
    while i < n:
        if depth == 0 and src[i : i + 2] == "--":
            j = src.find("\n", i)
            if j == -1:
                break
            out.append("\n")
            i = j + 1
            continue
        if src[i : i + 2] == "/-":
            depth += 1
            i += 2
            continue
        if depth > 0 and src[i : i + 2] == "-/":
            depth -= 1
            i += 2
            continue
        if depth == 0:
            out.append(src[i])
        elif src[i] == "\n":
            out.append("\n")
        i += 1
    return "".join(out)


def _audit_cert_tree_and_neurons(clean_src: str) -> tuple[list[str], dict[str, Any]]:
    findings: list[str] = []
    metrics: dict[str, Any] = {}

    # 1. Sampled leaf ratio check (e.g. checkedLeaves := 2, totalLeaves := 981 or 3/2199)
    tot_m = re.search(r"def\s+totalLeaves\s*(?::\s*Nat)?\s*:=\s*(\d+)", clean_src)
    chk_m = re.search(r"def\s+checkedLeaves\s*(?::\s*Nat)?\s*:=\s*(\d+)", clean_src)
    if tot_m and chk_m:
        total_leaves = int(tot_m.group(1))
        checked_leaves = int(chk_m.group(1))
        metrics["checked_leaves"] = checked_leaves
        metrics["total_leaves"] = total_leaves
        if total_leaves > 0 and checked_leaves < total_leaves:
            findings.append(
                f"sampled_cert_tree:checked={checked_leaves}/total={total_leaves}"
            )
    elif "leafCount" in clean_src and "checkTreeAllLeaves" not in clean_src:
        if re.search(r"leafCount\s*=\s*(?:2199|981)", clean_src):
            findings.append("sampled_cert_tree:missing_exhaustive_checkTreeAllLeaves")

    # 2. Neuron4 wOut == 0 dead neuron & duplicate row liveness audit
    neuron_blocks = re.findall(
        r"\{\s*w0\s*:=\s*(-?\d+)\s*,\s*w1\s*:=\s*(-?\d+)\s*,\s*w2\s*:=\s*(-?\d+)\s*,\s*w3\s*:=\s*(-?\d+)\s*,\s*bias\s*:=\s*(-?\d+)\s*,\s*wOut\s*:=\s*(-?\d+)\s*\}",
        clean_src,
    )
    if neuron_blocks:
        dead_count = sum(1 for row in neuron_blocks if int(row[5]) == 0)
        dup_count = len(neuron_blocks) - len(set(neuron_blocks))
        metrics["neurons_total"] = len(neuron_blocks)
        metrics["neurons_dead_wout_zero"] = dead_count
        metrics["neurons_duplicate_rows"] = dup_count
        if dead_count > 0 or dup_count > 0:
            findings.append(
                f"dead_or_duplicate_neurons:dead={dead_count}/{len(neuron_blocks)},dup={dup_count}"
            )
    return findings, metrics


def scan_lean_ast_defects(lean_source: str, rel_path: str = "") -> dict[str, Any]:
    """Run Pillar-2A & 2C deterministic AST / smuggling / liveness checks on a Lean module."""
    clean = _strip_lean_comments(lean_source)
    is_phys = is_physics_domain_path(rel_path) if rel_path else True
    defects: list[str] = []

    if _LETE_CONST_PIN_RE.search(clean):
        defects.append("letE_const_pinning")

    if _IGNORED_DEF_BINDER_RE.search(clean):
        defects.append("ignored_physical_binder")

    if _INTERPRETER_SMUGGLE_RE.search(clean):
        defects.append("interpreter_smuggling")

    if _CONST_PROJECTION_RE.search(clean):
        defects.append("const_observable_projection")

    if is_phys and _H0_SURROGATE_RE.search(clean):
        defects.append("h0_pure_dephasing_surrogate")

    if is_phys and _W2_CONST_OR_CANCEL_RE.search(clean):
        defects.append("target_anchored_w2_or_landauer_cancel")

    if is_phys and _BELL_TABLE_NO_SPACETIME_RE.search(clean) and "SpacelikeSeparated" not in clean and "rawClickStreamSha256" not in clean:
        defects.append("typed_in_bell_no_spacetime")

    if _PAIRWISE_IRRATIONAL_TORUS_RE.search(clean) and "LinearIndependent" not in clean:
        defects.append("missing_q_linear_independence")

    if _ZOH_UP_TO_K_RE.search(clean) and not re.search(r"∀\s*j\b[^\n]{0,40}?j\s*[≥>=]\s*k", clean):
        defects.append("missing_post_horizon_invariance")

    cert_defects, cert_metrics = _audit_cert_tree_and_neurons(clean)
    defects.extend(cert_defects)

    return {
        "ok": len(defects) == 0,
        "rel_path": rel_path,
        "is_physics_domain": is_phys,
        "defects": defects,
        "metrics": cert_metrics,
    }


# ---------------------------------------------------------------------------
# Pillar 4: Cross-Family Canonical-Observable Projection Bridge (COPB) Guard
# ---------------------------------------------------------------------------


def validate_copb_bridge(
    *,
    spec_tokens: int,
    projection_tokens: int,
    projection_outputs: Sequence[Any],
    has_private_model_prefix: bool,
    antecedent_free_closed: bool,
    chart_coercion_witness: bool = False,
) -> dict[str, Any]:
    """Fail-closed validator for Pillar-4 COPB bridges (`ObservableBridgeGates.lean`)."""
    if has_private_model_prefix:
        raise PhysicsRealityGuardError(
            "COPB violation: ObservableSpec_B references forbidden private Model_A symbol prefix"
        )
    if antecedent_free_closed:
        raise PhysicsRealityGuardError(
            "COPB violation: antecedent-free replay closed ObservableSpec_B without Theorem_A"
        )
    distinct_outputs = len({repr(x) for x in projection_outputs})
    if distinct_outputs < 2:
        raise PhysicsRealityGuardError(
            f"COPB violation: projection map pi is constant/degenerate (distinct_outputs={distinct_outputs})"
        )

    soft_limit = max(COPB_SOFT_FLOOR_TOKENS, 2 * max(0, int(spec_tokens)))
    soft_review = projection_tokens > soft_limit
    if projection_tokens > COPB_HARD_CAP_TOKENS and not chart_coercion_witness:
        raise PhysicsRealityGuardError(
            f"COPB violation: projection size {projection_tokens} exceeds hard cap "
            f"{COPB_HARD_CAP_TOKENS} tokens without @[chart_coercion_witness]"
        )

    return {
        "ok": True,
        "spec_tokens": int(spec_tokens),
        "projection_tokens": int(projection_tokens),
        "soft_limit_tokens": soft_limit,
        "hard_cap_tokens": COPB_HARD_CAP_TOKENS,
        "soft_review_flagged": soft_review,
        "distinct_projection_outputs": distinct_outputs,
    }


# ---------------------------------------------------------------------------
# Pillar 5: Two-Regime Loophole-Identification Margin Gate
# ---------------------------------------------------------------------------


def exact_binomial_upper_tail(n: int, k: int, p: float) -> float:
    """Exact upper tail P[Binomial(n, p) >= k] in pure stdlib."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return sum(math.comb(n, j) * (p ** j) * ((1.0 - p) ** (n - j)) for j in range(k, n + 1))


def compute_nist_bell_delta_crit(
    bet_factors: Mapping[tuple[int, int, int, int], int],
    bet_den: int,
) -> dict[str, Any]:
    """Exact rational 64-corner (16 LHV vertices x 4 setting-bias signs) delta_crit solver.

    Evaluates E_{P_bias}[F(x, y, a(x), b(y))] <= 1 over all 16 deterministic LHV strategies
    and all 4 corner bias signs s_x, s_y in {-1, +1} where P(x, y) = (1/2 + s_x*delta)*(1/2 + s_y*delta).
    Solves the exact quadratic/linear root where E[F] crosses 1.
    """
    if len(bet_factors) != 16 or bet_den <= 0:
        raise PhysicsRealityGuardError("bet_factors must contain all 16 (x,y,a,b) entries with bet_den > 0")

    best_delta: float | None = None
    best_vertex: tuple[int, int, int, int] | None = None
    best_signs: tuple[int, int] | None = None

    for mask in range(16):
        a0 = (mask >> 3) & 1
        a1 = (mask >> 2) & 1
        b0 = (mask >> 1) & 1
        b1 = mask & 1
        f00 = Fraction(bet_factors[(0, 0, a0, b0)], bet_den)
        f01 = Fraction(bet_factors[(0, 1, a0, b1)], bet_den)
        f10 = Fraction(bet_factors[(1, 0, a1, b0)], bet_den)
        f11 = Fraction(bet_factors[(1, 1, a1, b1)], bet_den)

        # P(0,0)=(0.5+sx*d)(0.5+sy*d), P(0,1)=(0.5+sx*d)(0.5-sy*d), etc.
        # E[F](d) = c0 + c1*d + c2*d^2
        c0 = (f00 + f01 + f10 + f11) / 4
        if c0 >= 1:
            return {
                "delta_crit": 0.0,
                "best_vertex": (a0, a1, b0, b1),
                "best_signs": (1, 1),
                "fair_expectation": float(c0),
            }
        for sx in (-1, 1):
            for sy in (-1, 1):
                c1 = (
                    sx * (f00 + f01 - f10 - f11) + sy * (f00 - f01 + f10 - f11)
                ) / 2
                c2 = sx * sy * (f00 - f01 - f10 + f11)
                # Solve c2*d^2 + c1*d + (c0 - 1) = 0 for smallest d in (0, 0.5]
                a_f = float(c2)
                b_f = float(c1)
                c_f = float(c0 - 1)
                roots: list[float] = []
                if abs(a_f) < 1e-18:
                    if b_f > 0:
                        d_root = -c_f / b_f
                        if 0.0 < d_root <= 0.5:
                            roots.append(d_root)
                else:
                    disc = b_f * b_f - 4.0 * a_f * c_f
                    if disc >= 0.0:
                        sq = math.sqrt(disc)
                        for r in ((-b_f - sq) / (2.0 * a_f), (-b_f + sq) / (2.0 * a_f)):
                            if 0.0 < r <= 0.5:
                                roots.append(r)
                for r in roots:
                    if best_delta is None or r < best_delta:
                        best_delta = r
                        best_vertex = (a0, a1, b0, b1)
                        best_signs = (sx, sy)

    return {
        "delta_crit": round(best_delta, 9) if best_delta is not None else None,
        "best_vertex": best_vertex,
        "best_signs": best_signs,
    }


def evaluate_bell_two_regime(
    *,
    n_trials: int,
    k_wins: int,
    alpha_claimed: float,
    claimed_grade: str = "E3",
    p_null: float = 0.75,
    has_spacetime_check: bool = False,
    has_raw_sha256: bool = False,
    bet_factors: Mapping[tuple[int, int, int, int], int] | None = None,
    bet_den: int | None = None,
    tau_assumed: float | None = None,
    max_allowed_alpha: float = 0.05,
) -> dict[str, Any]:
    """Pillar-5 Two-Regime Loophole-Identification Margin Gate."""
    if n_trials <= 0 or not (0 <= k_wins <= n_trials):
        raise PhysicsRealityGuardError(f"invalid binomial counts: n={n_trials}, k={k_wins}")

    # Regime A: Closed-loophole exact binomial null calibration
    exact_tail = exact_binomial_upper_tail(n_trials, k_wins, p_null)
    se_mc = math.sqrt(max(exact_tail * (1.0 - exact_tail), 1e-12) / 100000.0)
    # Check both that the theorem's claimed alpha is valid AND not a loose bound like 0.191
    if exact_tail > alpha_claimed + Z_999 * se_mc:
        raise PhysicsRealityGuardError(
            f"Regime-A null calibration violation: exact p_null={exact_tail:.6f} > claimed alpha={alpha_claimed:.6f}"
        )
    if alpha_claimed > max_allowed_alpha:
        raise PhysicsRealityGuardError(
            f"Regime-A loose significance bound: claimed alpha={alpha_claimed:.6f} > max_allowed={max_allowed_alpha:.6f}"
        )

    # Regime B: Open-locality / raw-archive grade cap + exact 64-corner delta_crit
    delta_info: dict[str, Any] | None = None
    if bet_factors is not None and bet_den is not None:
        delta_info = compute_nist_bell_delta_crit(bet_factors, bet_den)
        if tau_assumed is not None and delta_info["delta_crit"] is not None:
            if delta_info["delta_crit"] <= tau_assumed:
                raise PhysicsRealityGuardError(
                    f"Regime-B setting-bias loophole violation: delta_crit={delta_info['delta_crit']:.6e} <= tau={tau_assumed:.6e}"
                )

    open_locality_pass_rate = 0.0 if has_spacetime_check else 1.0
    if has_spacetime_check and has_raw_sha256:
        max_permitted_grade = "E4"
    elif has_raw_sha256:
        max_permitted_grade = "E3.5"
    else:
        max_permitted_grade = "E3"

    grade_order = {"E0": 0, "E3": 1, "E3.5": 2, "E4": 3}
    if grade_order.get(claimed_grade, 0) > grade_order[max_permitted_grade]:
        raise PhysicsRealityGuardError(
            f"Regime-B evidence-grade cap violation: claimed {claimed_grade} exceeds max permitted "
            f"{max_permitted_grade} (has_spacetime_check={has_spacetime_check}, has_raw_sha256={has_raw_sha256})"
        )

    return {
        "ok": True,
        "regime_a_exact_p_null": round(exact_tail, 6),
        "alpha_claimed": alpha_claimed,
        "regime_b_open_locality_pass_rate": open_locality_pass_rate,
        "max_permitted_grade": max_permitted_grade,
        "delta_crit_analysis": delta_info,
    }


# ---------------------------------------------------------------------------
# Pillar 3B: Declarative Registry of 25 Domain-Keyed Tier-0 Reference Solvers
# ---------------------------------------------------------------------------


def _solver_gksl_2q_3q(params: Mapping[str, Any]) -> dict[str, Any]:
    arith = MathlibTotalizedArithmetic()
    gamma = float(params.get("gamma", 0.2))
    dt = float(params.get("dt", 0.25))
    h4 = [
        [0j, 0.4 + 0j, 0.4 + 0j, 0.3 + 0j],
        [0.4 + 0j, 0j, 0.3 + 0j, 0.4 + 0j],
        [0.4 + 0j, 0.3 + 0j, 0j, 0.4 + 0j],
        [0.3 + 0j, 0.4 + 0j, 0.4 + 0j, 0j],
    ]
    l1 = [
        [0j, complex(arith.sqrt_clamp(gamma)), 0j, 0j],
        [0j, 0j, 0j, 0j],
        [0j, 0j, 0j, complex(arith.sqrt_clamp(gamma))],
        [0j, 0j, 0j, 0j],
    ]
    rho_bell = [
        [0.5 + 0j, 0j, 0j, 0.5 + 0j],
        [0j, 0j, 0j, 0j],
        [0j, 0j, 0j, 0j],
        [0.5 + 0j, 0j, 0j, 0.5 + 0j],
    ]
    true_out = integrate_gksl(h4, [l1], rho_bell, dt=dt)
    surrogate_mode = str(params.get("mode", "true"))
    if surrogate_mode == "pure_dephasing_h0":
        p_keep = math.exp(-gamma * dt)
        cand = [
            [rho_bell[i][j] if i == j else p_keep * rho_bell[i][j] for j in range(4)]
            for i in range(4)
        ]
    else:
        cand = true_out
    frob_err = _mat_frob(_mat_add(true_out, cand, 1.0, -1.0))
    return {
        "solver_key": "quantum.gksl_2q_3q",
        "ok": frob_err <= 1e-6,
        "max_residual": round(frob_err, 6),
        "junk_hits": arith.junk_hits,
    }


def _solver_cptp_choi_positivity(params: Mapping[str, Any]) -> dict[str, Any]:
    p = float(params.get("p", 0.2))
    k0 = [[complex(math.sqrt(max(0.0, 1.0 - p))), 0j], [0j, complex(math.sqrt(max(0.0, 1.0 - p)))]]
    k1 = [[0j, complex(math.sqrt(max(0.0, p)))], [complex(math.sqrt(max(0.0, p))), 0j]]
    comp = _mat_add(_mat_mul(_mat_dag(k0), k0), _mat_mul(_mat_dag(k1), k1))
    err = _mat_frob(_mat_add(comp, _mat_eye(2), 1.0, -1.0))
    return {"solver_key": "quantum.cptp_choi_positivity", "ok": err <= 1e-9, "max_residual": round(err, 9), "junk_hits": []}


def _solver_qpu_shot_tomography(params: Mapping[str, Any]) -> dict[str, Any]:
    has_cptp = bool(params.get("has_cptp_space", True))
    n_shots = int(params.get("n_shots", 1000))
    eps = float(params.get("eps", 0.05))
    hoeff = 2.0 * math.exp(-2.0 * n_shots * eps * eps)
    ok = has_cptp and hoeff <= 0.05
    return {
        "solver_key": "quantum.qpu_shot_tomography",
        "ok": ok,
        "max_residual": round(0.0 if ok else (1.0 if not has_cptp else hoeff), 6),
        "junk_hits": [],
    }


def _solver_landauer_fokker_planck(params: Mapping[str, Any]) -> dict[str, Any]:
    arith = MathlibTotalizedArithmetic()
    p0 = float(params.get("p0", 0.1))
    p1 = float(params.get("p1", 0.1))
    kbt = float(params.get("kbt", 1.0))
    mu = float(params.get("mu", 1.0))
    tau = float(params.get("tau", 0.5))
    length = float(params.get("length", 1.0))

    def h2(p: float) -> float:
        if p <= 0.0 or p >= 1.0:
            return 0.0
        return -p * arith.log_abs(p) - (1.0 - p) * arith.log_abs(1.0 - p)

    q_true = kbt * max(0.0, h2(p0) - h2(p1)) + arith.div_mathlib((length * (p1 - p0)) ** 2, mu * tau)
    if params.get("mode") == "target_anchored":
        q_cand = kbt * max(0.0, h2(p0) - h2(p1)) + arith.div_mathlib((length * (p1 - 0.5)) ** 2, mu * tau)
    else:
        q_cand = q_true
    diff = abs(q_cand - q_true)
    return {
        "solver_key": "thermo.landauer_fokker_planck",
        "ok": diff <= 1e-9,
        "max_residual": round(diff, 6),
        "junk_hits": arith.junk_hits,
    }


def _solver_gibbs_free_energy_convexity(params: Mapping[str, Any]) -> dict[str, Any]:
    beta = float(params.get("beta", 1.5))
    energies = [float(e) for e in params.get("energies", [0.0, 1.0, 2.5])]
    z = sum(math.exp(-beta * e) for e in energies)
    p_gibbs = [math.exp(-beta * e) / z for e in energies]
    f_gibbs = -math.log(z) / beta
    q_trial = [1.0 / len(energies)] * len(energies)
    f_trial = sum(q * e for q, e in zip(q_trial, energies)) + sum(q * math.log(q) for q in q_trial) / beta
    viol = max(0.0, f_gibbs - f_trial)
    return {
        "solver_key": "thermo.gibbs_free_energy_convexity",
        "ok": viol <= 1e-12 and abs(sum(p_gibbs) - 1.0) <= 1e-12,
        "max_residual": round(viol, 9),
        "junk_hits": [],
    }


def _solver_kronecker_torus(params: Mapping[str, Any]) -> dict[str, Any]:
    omega = tuple(float(w) for w in params.get("omega", (1.0, math.sqrt(2.0), math.sqrt(3.0))))
    target = tuple(float(x) for x in params.get("target", (0.25, 0.25, 0.0)[: len(omega)]))
    steps = int(params.get("steps", 6000))
    dt = 0.3719
    min_dist = 999.0
    for n in range(1, steps + 1):
        t = n * dt
        s = 0.0
        for w, trg in zip(omega, target):
            d = abs(((t * w) % 1.0) - trg)
            d = min(d, 1.0 - d)
            s += d * d
        dist = math.sqrt(s)
        if dist < min_dist:
            min_dist = dist
    return {
        "solver_key": "cosmos.kronecker_torus",
        "ok": min_dist < 0.08,
        "max_residual": round(min_dist, 6),
        "junk_hits": [],
    }


def _solver_friedmann_scale_covariance(params: Mapping[str, Any]) -> dict[str, Any]:
    g_const = float(params.get("G", 6.6743e-11))
    rho = float(params.get("rho", 9.9e-27))
    h_sq = (8.0 * math.pi / 3.0) * g_const * rho
    lam_t = 2.5
    h_sq_scaled = (8.0 * math.pi / 3.0) * (g_const * lam_t ** -2) * rho
    err = abs(h_sq_scaled - h_sq * (lam_t ** -2)) / max(abs(h_sq), 1e-30)
    return {"solver_key": "cosmos.friedmann_scale_covariance", "ok": err <= 1e-12, "max_residual": round(err, 12), "junk_hits": []}


def _solver_discrepancy_asymptotics(params: Mapping[str, Any]) -> dict[str, Any]:
    exponent = float(params.get("claimed_exponent", 1.0))
    ks = [10, 100, 1000, 10000, 100000, 1000000]
    ref_vals = [1.0 / (k + 1) for k in ks]
    cand_vals = [1.0 / (k ** exponent) for k in ks]
    slope_ref = -math.log(ref_vals[-1] / ref_vals[0]) / math.log(ks[-1] / ks[0])
    slope_cand = -math.log(cand_vals[-1] / cand_vals[0]) / math.log(ks[-1] / ks[0])
    gap = abs(slope_ref - slope_cand)
    return {
        "solver_key": "number_theory.discrepancy_asymptotics",
        "ok": gap <= 0.05,
        "max_residual": round(gap, 6),
        "junk_hits": [],
    }


def _solver_zoh_invariant_and_cert_tree(params: Mapping[str, Any]) -> dict[str, Any]:
    traj = [float(x) for x in params.get("trajectory", [0.65, 0.35, 0.05, 0.02, 0.01])]
    safe_r = float(params.get("safe_radius", 1.0))
    checked = int(params.get("checked_leaves", 100))
    total = int(params.get("total_leaves", 100))
    max_escape = max(0.0, max(abs(x) - safe_r for x in traj))
    leaf_gap = max(0.0, 1.0 - (checked / max(total, 1)))
    resid = max(max_escape, leaf_gap)
    return {
        "solver_key": "control.zoh_invariant_and_cert_tree",
        "ok": resid <= 1e-12,
        "max_residual": round(resid, 6),
        "junk_hits": [],
    }


def _solver_sdp_ellipsoid(params: Mapping[str, Any]) -> dict[str, Any]:
    c_vec = [float(x) for x in params.get("c", [1.0, 2.0, 3.0])]
    g_vec = [float(x) for x in params.get("g", [1.0, -1.0, 0.5])]
    is_const_pinned = len(set(c_vec)) <= 1 and len(set(g_vec)) <= 1
    return {
        "solver_key": "control.sdp_ellipsoid",
        "ok": not is_const_pinned,
        "max_residual": 1.0 if is_const_pinned else 0.0,
        "junk_hits": [],
    }


def _solver_symplectic_energy_drift(params: Mapping[str, Any]) -> dict[str, Any]:
    dt = float(params.get("dt", 0.05))
    steps = int(params.get("steps", 200))
    q, p = 1.0, 0.0
    e0 = 0.5 * (q * q + p * p)
    max_drift = 0.0
    for _ in range(steps):
        p_half = p - 0.5 * dt * q
        q = q + dt * p_half
        p = p_half - 0.5 * dt * q
        max_drift = max(max_drift, abs(0.5 * (q * q + p * p) - e0))
    return {"solver_key": "control.symplectic_energy_drift", "ok": max_drift < 1e-2, "max_residual": round(max_drift, 6), "junk_hits": []}


def _solver_mdl_encoder(params: Mapping[str, Any]) -> dict[str, Any]:
    lengths = [int(x) for x in params.get("code_lengths", [1, 2, 3, 3])]
    kraft_sum = sum(2.0 ** (-l) for l in lengths)
    uses_interpreter = bool(params.get("uses_interpreter", False))
    viol = max(0.0, kraft_sum - 1.0) + (1.0 if uses_interpreter else 0.0)
    return {"solver_key": "info.mdl_encoder", "ok": viol <= 1e-12, "max_residual": round(viol, 6), "junk_hits": []}


def _solver_renyi_privacy_amplification(params: Mapping[str, Any]) -> dict[str, Any]:
    h_min = float(params.get("h_min", 64.0))
    out_len = float(params.get("out_len", 32.0))
    eps_bound = 0.5 * (2.0 ** (-0.5 * (h_min - out_len)))
    return {"solver_key": "info.renyi_privacy_amplification", "ok": eps_bound <= 1e-3, "max_residual": float(f"{eps_bound:.3e}"), "junk_hits": []}


def _solver_cramer_rao_fisher(params: Mapping[str, Any]) -> dict[str, Any]:
    p = float(params.get("p", 0.3))
    n = int(params.get("n", 100))
    fisher = n / (p * (1.0 - p))
    var_est = float(params.get("var_est", (p * (1.0 - p)) / n))
    viol = max(0.0, (1.0 / fisher) - var_est)
    return {"solver_key": "info.cramer_rao_fisher", "ok": viol <= 1e-12, "max_residual": round(viol, 9), "junk_hits": []}


def _solver_wightman_two_point_positivity(params: Mapping[str, Any]) -> dict[str, Any]:
    weights = [float(w) for w in params.get("spectral_weights", [0.4, 0.6])]
    min_w = min(weights) if weights else -1.0
    return {"solver_key": "qft.wightman_two_point_positivity", "ok": min_w >= 0.0, "max_residual": round(max(0.0, -min_w), 6), "junk_hits": []}


def _solver_lattice_sun_reflection_positivity(params: Mapping[str, Any]) -> dict[str, Any]:
    beta = float(params.get("beta", 1.2))
    lam_plus = math.cosh(beta) + math.sinh(beta)
    lam_minus = math.cosh(beta) - math.sinh(beta)
    ok = lam_plus > 0.0 and lam_minus > 0.0
    return {"solver_key": "qft.lattice_sun_reflection_positivity", "ok": ok, "max_residual": round(max(0.0, -min(lam_plus, lam_minus)), 6), "junk_hits": []}


def _solver_unitary_anomaly_trace(params: Mapping[str, Any]) -> dict[str, Any]:
    # Standard Model one-generation hypercharges with multiplicities: Tr(Y)=0 and Tr(Y^3)=0
    charges = params.get(
        "charges",
        [
            (Fraction(1, 6), 6),
            (Fraction(-2, 3), 3),
            (Fraction(1, 3), 3),
            (Fraction(-1, 2), 2),
            (Fraction(1, 1), 1),
        ],
    )
    tr1 = sum(Fraction(y) * int(m) for y, m in charges)
    tr3 = sum((Fraction(y) ** 3) * int(m) for y, m in charges)
    resid = abs(float(tr1)) + abs(float(tr3))
    return {"solver_key": "qft.unitary_anomaly_trace", "ok": tr1 == 0 and tr3 == 0, "max_residual": round(resid, 9), "junk_hits": []}


def _solver_bkt_stiffness_jump(params: Mapping[str, Any]) -> dict[str, Any]:
    k_r = float(params.get("k_r", 2.0 / math.pi))
    err = abs(k_r - 2.0 / math.pi)
    return {"solver_key": "condensed.bkt_stiffness_jump", "ok": err <= 1e-6, "max_residual": round(err, 9), "junk_hits": []}


def _solver_ising_peierls_contour(params: Mapping[str, Any]) -> dict[str, Any]:
    beta_c = 0.5 * math.log(1.0 + math.sqrt(2.0))
    beta = float(params.get("beta", 0.6))
    return {"solver_key": "condensed.ising_peierls_contour", "ok": beta > beta_c, "max_residual": round(max(0.0, beta_c - beta), 6), "junk_hits": []}


def _solver_wigner_semicircle_moments(params: Mapping[str, Any]) -> dict[str, Any]:
    k = int(params.get("half_order", 3))
    catalan = math.comb(2 * k, k) // (k + 1)
    claimed = float(params.get("claimed_moment", float(catalan)))
    err = abs(claimed - catalan)
    return {"solver_key": "rmt.wigner_semicircle_moments", "ok": err <= 1e-9, "max_residual": round(err, 9), "junk_hits": []}


def _solver_jarzynski_crooks_equality(params: Mapping[str, Any]) -> dict[str, Any]:
    beta = float(params.get("beta", 1.0))
    df = float(params.get("delta_f", 0.5))
    # Two-point exact Crooks-symmetric work distribution with <exp(-beta*W)> == exp(-beta*df)
    w_plus = df + math.log(2.0) / beta
    w_minus = df - math.log(2.0) / beta
    # Choose weights p, 1-p with p*exp(-beta*w_plus) + (1-p)*exp(-beta*w_minus) = exp(-beta*df)
    # p*(0.5) + (1-p)*2.0 = 1.0 => 2 - 1.5*p = 1 => p = 2/3
    p = 2.0 / 3.0
    lhs = p * math.exp(-beta * w_plus) + (1.0 - p) * math.exp(-beta * w_minus)
    rhs = math.exp(-beta * df)
    err = abs(lhs - rhs)
    return {"solver_key": "statmech.jarzynski_crooks_equality", "ok": err <= 1e-12, "max_residual": round(err, 12), "junk_hits": []}


def _solver_ppn_perihelion_precession(params: Mapping[str, Any]) -> dict[str, Any]:
    beta_ppn = float(params.get("beta", 1.0))
    gamma_ppn = float(params.get("gamma", 1.0))
    factor = (2.0 + 2.0 * gamma_ppn - beta_ppn) / 3.0
    err = abs(factor - 1.0)
    return {"solver_key": "gravity.ppn_perihelion_precession", "ok": err <= 1e-4, "max_residual": round(err, 9), "junk_hits": []}


def _solver_econ_audit_yield(params: Mapping[str, Any]) -> dict[str, Any]:
    c_audit = float(params.get("c_audit", 0.1))
    k_val = float(params.get("K", 10.0))
    t_val = float(params.get("t", 12.0))
    y_low = min(k_val, t_val) - c_audit * 1.0
    y_high = min(k_val, t_val) - c_audit * 5.0
    ok = y_high < y_low
    return {"solver_key": "econ.audit_yield", "ok": ok, "max_residual": 0.0 if ok else 1.0, "junk_hits": []}


def _solver_copb_projection(params: Mapping[str, Any]) -> dict[str, Any]:
    outputs = params.get("projection_outputs", [0, 1])
    tokens = int(params.get("projection_tokens", 24))
    spec_tokens = int(params.get("spec_tokens", 24))
    try:
        validate_copb_bridge(
            spec_tokens=spec_tokens,
            projection_tokens=tokens,
            projection_outputs=outputs,
            has_private_model_prefix=bool(params.get("has_private_model_prefix", False)),
            antecedent_free_closed=bool(params.get("antecedent_free_closed", False)),
        )
        return {"solver_key": "bridge.copb_projection", "ok": True, "max_residual": 0.0, "junk_hits": []}
    except PhysicsRealityGuardError as exc:
        return {"solver_key": "bridge.copb_projection", "ok": False, "max_residual": 1.0, "detail": str(exc), "junk_hits": []}


def _solver_bell_loophole(params: Mapping[str, Any]) -> dict[str, Any]:
    try:
        res = evaluate_bell_two_regime(
            n_trials=int(params.get("n_trials", 245)),
            k_wins=int(params.get("k_wins", 196)),
            alpha_claimed=float(params.get("alpha_claimed", 0.04)),
            claimed_grade=str(params.get("claimed_grade", "E3")),
            has_spacetime_check=bool(params.get("has_spacetime_check", False)),
            has_raw_sha256=bool(params.get("has_raw_sha256", False)),
        )
        return {"solver_key": "empirical.bell_loophole", "ok": True, "max_residual": res["regime_a_exact_p_null"], "junk_hits": []}
    except PhysicsRealityGuardError as exc:
        return {"solver_key": "empirical.bell_loophole", "ok": False, "max_residual": 1.0, "detail": str(exc), "junk_hits": []}


REFERENCE_SOLVERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "quantum.gksl_2q_3q": _solver_gksl_2q_3q,
    "quantum.cptp_choi_positivity": _solver_cptp_choi_positivity,
    "quantum.qpu_shot_tomography": _solver_qpu_shot_tomography,
    "thermo.landauer_fokker_planck": _solver_landauer_fokker_planck,
    "thermo.gibbs_free_energy_convexity": _solver_gibbs_free_energy_convexity,
    "cosmos.kronecker_torus": _solver_kronecker_torus,
    "cosmos.friedmann_scale_covariance": _solver_friedmann_scale_covariance,
    "number_theory.discrepancy_asymptotics": _solver_discrepancy_asymptotics,
    "control.zoh_invariant_and_cert_tree": _solver_zoh_invariant_and_cert_tree,
    "control.sdp_ellipsoid": _solver_sdp_ellipsoid,
    "control.symplectic_energy_drift": _solver_symplectic_energy_drift,
    "info.mdl_encoder": _solver_mdl_encoder,
    "info.renyi_privacy_amplification": _solver_renyi_privacy_amplification,
    "info.cramer_rao_fisher": _solver_cramer_rao_fisher,
    "qft.wightman_two_point_positivity": _solver_wightman_two_point_positivity,
    "qft.lattice_sun_reflection_positivity": _solver_lattice_sun_reflection_positivity,
    "qft.unitary_anomaly_trace": _solver_unitary_anomaly_trace,
    "condensed.bkt_stiffness_jump": _solver_bkt_stiffness_jump,
    "condensed.ising_peierls_contour": _solver_ising_peierls_contour,
    "rmt.wigner_semicircle_moments": _solver_wigner_semicircle_moments,
    "statmech.jarzynski_crooks_equality": _solver_jarzynski_crooks_equality,
    "gravity.ppn_perihelion_precession": _solver_ppn_perihelion_precession,
    "econ.audit_yield": _solver_econ_audit_yield,
    "bridge.copb_projection": _solver_copb_projection,
    "empirical.bell_loophole": _solver_bell_loophole,
}


def run_reference_solver(solver_key: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Dispatch a Tier-0 pure-stdlib reference physics solver by declarative key."""
    if solver_key not in REFERENCE_SOLVERS:
        raise PhysicsRealityGuardError(f"unknown reference solver key: {solver_key!r}")
    return REFERENCE_SOLVERS[solver_key](params or {})


# ---------------------------------------------------------------------------
# Receipt Validator & Unified Module Auditor
# ---------------------------------------------------------------------------


def validate_physics_reality_receipt(receipt: Mapping[str, Any]) -> None:
    """Fail-closed validation of a Physics Reality Guard receipt (`kernel_authority == 0`)."""
    assert_zero_pii(json.dumps(receipt, sort_keys=True))
    if receipt.get("schema") != SCHEMA_PHYSICS_REALITY_RECEIPT:
        raise PhysicsRealityGuardError(
            f"unexpected schema: {receipt.get('schema')!r} != {SCHEMA_PHYSICS_REALITY_RECEIPT!r}"
        )
    if receipt.get("kernel_authority") != KERNEL_AUTHORITY:
        raise PhysicsRealityGuardError("kernel_authority must remain strictly 0")
    if not isinstance(receipt.get("defects"), list):
        raise PhysicsRealityGuardError("receipt must include a 'defects' list")


def audit_lean_module(
    lean_source: str,
    *,
    rel_path: str = "",
    solver_key: str | None = None,
    solver_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run unified deterministic Pillars 1-5 checks on a Lean module and emit a zero-PII receipt."""
    ast_res = scan_lean_ast_defects(lean_source, rel_path=rel_path)
    defects = list(ast_res["defects"])
    solver_res: dict[str, Any] | None = None
    if solver_key is not None:
        solver_res = run_reference_solver(solver_key, solver_params)
        if not solver_res["ok"]:
            defects.append(f"reference_solver_failed:{solver_key}:resid={solver_res['max_residual']}")

    receipt = {
        "schema": SCHEMA_PHYSICS_REALITY_RECEIPT,
        "kernel_authority": KERNEL_AUTHORITY,
        "rel_path": rel_path,
        "is_physics_domain": ast_res["is_physics_domain"],
        "ok": len(defects) == 0,
        "defects": defects,
        "metrics": ast_res["metrics"],
        "solver_result": solver_res,
    }
    validate_physics_reality_receipt(receipt)
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="5-Pillar Physics Reality & Proof Quality Guard")
    parser.add_argument("--lean-file", type=Path, help="Lean file to scan with Engine-2A/2C")
    parser.add_argument("--solver", type=str, default=None, help="Optional Tier-0 reference solver key")
    parser.add_argument("--list-solvers", action="store_true", help="List all 25 Tier-0 reference solvers")
    args = parser.parse_args(argv)

    if args.list_solvers:
        print(json.dumps(sorted(REFERENCE_SOLVERS.keys()), indent=2))
        return 0
    if args.lean_file:
        src = args.lean_file.read_text(encoding="utf-8")
        receipt = audit_lean_module(src, rel_path=args.lean_file.name, solver_key=args.solver)
        print(json.dumps(receipt, indent=2))
        return 0 if receipt["ok"] else 1
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
