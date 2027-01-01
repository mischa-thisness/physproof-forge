#!/usr/bin/env python3
"""PhysProof-Bench: Live Anti-Goodhart 3-Axis AI-for-Physics Arena (`campaigns.physproof_bench_arena`).

Pure Python >= 3.10 standard-library harness (`pyproject.toml` `dependencies = []`,
`KERNEL_AUTHORITY == 0`, `trust_tier == "class_c_empirical_unverified_by_kernel"` for aggregate
leaderboards while every individual proof is checked independently by canonical stock
`leanprover/lean4:v4.37.0`, unmodified `nanoda_lib 0.4.33` `kernel.wasm`, and `#![no_std]`
Rust `noetheron.wasm`).

Unifies PhysProof's four anti-Goodhart pillars into one deterministic 3-axis scoring arena:
  1. Real-corpus frontier axioms & open non-permanent `sorry`s (`campaigns.axiom_burndown_sim`),
     with all 12 `PermanentSorryRegistry.lean` modules hard-excluded fail-closed;
  2. Single-guard weakening mutants (`guards.guard_mutation.GUARD_MUTANTS`);
  3. Distilled blind `/lean-audit` catches (`forge.audit_distiller`);
  4. `ForgeSIM` deterministic SHA-256 stratified `X_evolve` / `X_heldout` blind firewall
     (`forge.sim_ledger.partition_evolve_heldout` + `HeldOutLeakageError`).

3-Axis Fail-Closed Scoring Contract (zero partial credit on any axis failure):
  - Axis 1 (Kernel Purity, 40%): exact statement pin (`assert_statement_pin_preserved`),
    `0` forbidden tactics/escape hatches (`sorry`, `admit`, `axiom`, `native_decide`,
    `bv_decide`, `unsafe`, `implemented_by`, `extern`, `csimp`, `prelude`, `set_option`,
    `Lean.ofReduceBool`), `rsi_guard` prelude/cone integrity, and canonical stock Lean `v4.37.0`
    `rc == 0` with strict `#print axioms` matching target tier (`0` custom axioms, `0` `sorryAx`).
  - Axis 2 (Blind 3-Mode `/lean-audit` Survival, 35%): deterministic `$0` epistemic interlock
    (`check_epistemic_quality_interlock` + `audit_distiller` rule signatures) PLUS independent
    blind single-failure-mode audits (`vacuity_hunter`, `warrant_fidelity_auditor`,
    `axiom_and_def_surface_auditor`) strictly routed around the claimant (`reviewer_id != claimant_id`,
    distinct reviewer per mode, `blind_to_claimant_narrative=True`, `blind_to_peer_reviewers=True`).
  - Axis 3 (Dual-Kernel Cross-Verification, 25%): `guards.ndjson_pin.audit_closure` +
    `compare_challenge_closures` against the separately exported target statement +
    `guards.kernel_primitives.prepare_primitive_audit` (blocking "bad prelude" primitive
    redefinitions like `Nat.add n m := 0`) + unmodified Rust `nanoda_lib 0.4.33` (`kernel.wasm`) +
    `forge.bdag_exporter` / `#![no_std]` Rust `noetheron.wasm` replay speed.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import asdict, dataclass
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import zlib
from typing import Any, Callable, Mapping, Sequence

from campaigns.axiom_burndown_sim import (
    ProtectedPermanentSorryError,
    assert_not_protected_permanent_sorry,
    parse_permanent_sorry_registry,
    scan_real_corpus_frontier,
)
from campaigns.colab_runner import (
    COLAB_SKUS,
    PROTECTED_SIBLING_PREFIXES,
    PROTECTED_SIBLING_SESSIONS,
    SESSION_NAME_RE,
    TREASURY_HARD_RESERVE_FLOOR_CU,
    CircuitBreakerTrippedError,
    SiblingSessionProtectionError,
    normalize_sku,
)
from campaigns.paid_session import PaidSession, render_vm_watchdog
from forge.audit_distiller import (
    classify_interlock_coverage,
    extract_chronicle_audit_catches,
)
from forge.autophysis_stream import (
    ALLOWED_ROOMS,
    ALLOWED_TRIGGERS,
    DEFAULT_OBSERVATORY_URL,
    build_autophysis_payload,
)
from forge.bdag_exporter import export_ndjson_to_bdag
from forge.cic0.elab import Elaborator
from forge.cic0.export import export_closure
from forge.cic0.importer import rejected_declarations
from forge.nanoda_fastpath import (
    NanodaFastPathError,
    resolve_default_kernel_wasm,
    run_nanoda_kernel,
)
from forge.prover_swarm import (
    BENCHMARK_TARGETS,
    DEFAULT_STOCK_LEAN_VERSION,
    MATHLIB_SHARED_IMPORTS,
    MAX_PROOF_LOC_RATIO,
    ForbiddenTacticError,
    ProverTarget,
    StatementPinViolationError,
    assert_no_forbidden_tactics,
    assert_statement_pin_preserved,
    check_epistemic_quality_interlock,
    make_prover_target,
    parse_print_axioms_strict,
    strip_lean_comments,
)
from forge.sim_ledger import (
    HeldOutLeakageError,
    SimFirewallError,
    SimLedger,
    StratifiedSplit,
    partition_evolve_heldout,
)
from forge.slean_repl_prober import STANDARD_AXIOMS, ZERO_AXIOMS
from guards.kernel_primitives import prepare_primitive_audit
from guards.model_policy import (
    DEFAULT_PHYSPROOF_MODEL,
    ModelPolicyViolationError,
    assert_physproof_model_allowed,
)
from guards.ndjson_pin import audit_closure, compare_challenge_closures, parse_ndjson_lines
from guards.pple_receipt import assert_zero_pii
from guards.rsi_guard import PRELUDE_HEADER_RE, check_immutable_paths

# ---------------------------------------------------------------------------
# Non-Negotiable Governance & Schema Constants
# ---------------------------------------------------------------------------
SCHEMA_PHYSPROOF_BENCH = "physproof-bench/v1"
KERNEL_AUTHORITY: int = 0
TRUST_TIER_CLASS_C: str = "class_c_empirical_unverified_by_kernel"

ALLOWED_RUN_MODES: tuple[str, ...] = ("live_verified", "calibration_fixture")
REQUIRED_BENCH_AUDIT_MODES: tuple[str, ...] = (
    "vacuity_hunter",
    "warrant_fidelity_auditor",
    "axiom_and_def_surface_auditor",
)

BENCH_SESSION_PREFIX: str = "exp-bench-"
ALLOWED_BENCH_SESSION_PREFIXES: tuple[str, ...] = ("exp-bench-", "exp-eng-bench-")
DEFAULT_BENCH_SESSION: str = "exp-bench-u3"
DEFAULT_BENCH_SLOT: str = "u3"
DEFAULT_BENCH_SKU: str = "cpu-highram"
MAX_BENCH_CU_BUDGET: float = 5.0
MAX_BENCH_TTL_MINUTES: int = 45
CLAUDE_QUOTA_MIN_REMAINING_PCT: float = 30.0
BENCH_SPLIT_SEED: str = "physproof-bench-arena-v1"
FRONTIER_SPLIT_SEED: str = "physproof-bench-frontier-w2"

# The 10 modules of PermanentSorryRegistry.lean, and GaiaSimulation, which left it on 31 December 2026 when its last gap
# was replaced by a proof and stays excluded here. A PhysProof checkout, if given, is read instead of this list.
PROTECTED_PERMANENT_SORRY_MODULES: frozenset[str] = frozenset(
    {
        "PhysProof.Foundations.Awareness.Sun",
        "PhysProof.Foundations.Cognition.AwarenessBridge",
        "PhysProof.Foundations.InformationThermodynamics.GaiaSimulation",
        "PhysProof.Foundations.Metatheory.ChiangTest",
        "PhysProof.Foundations.Metatheory.CompressionIntelligence",
        "PhysProof.Foundations.Metatheory.GlobalWorkspace",
        "PhysProof.Foundations.Metatheory.HonestGaps",
        "PhysProof.Foundations.Metatheory.LanguageOfThought",
        "PhysProof.Foundations.Metatheory.PvsNPCompiled",
        "PhysProof.Foundations.Metatheory.TaoICM",
        "PhysProof.Foundations.Metatheory.TegmarkIPAM",
    }
)

# Operationalized Wave-1 pure-CIC_0 anti-propext finding for Lean v4.37.0 (zero-axiom tier).
CIC0_ANTI_PROPEXT_PRIMER: str = (
    "Lean v4.37.0 Pure-CIC_0 Anti-propext Prover Primer (Wave 2):\n"
    "1. NEVER call Lean Init arithmetic lemmas or simplifiers that pull `propext` into `#print axioms`:\n"
    "   avoid `Nat.add_mul`, `Nat.mul_add`, `Nat.mul_comm`, `Nat.mul_assoc`, `Nat.add_assoc`, "
    "`Nat.add_comm`, `Nat.add_left_cancel`, `simp`, `simp only`, and `omega` on nonlinear/Prop-rewritten goals.\n"
    "2. Prove Nat equalities & inequalities from first principles using direct structural recursion "
    "(`let rec` / `match` on the right operand of `+` and `*`), `rfl`, `congrArg Nat.succ`, "
    "`Eq.trans`, `Eq.symm`, `Eq.subst`, `Nat.le.refl`, `Nat.le.step`, `Nat.succ_le_succ`, and `Nat.zero_le`.\n"
    "3. Keep proof bodies concise (`proof_loc_ratio <= 15.0` vs statement LOC) using compact single-line "
    "`let rec` branch definitions so Axis-2 `warrant_fidelity_auditor` never flags LOC bloat.\n"
    "4. Never introduce `_`-prefixed unused binders, `have _ :=`, `sorry`, `admit`, `axiom`, `native_decide`, "
    "or extra top-level declarations before/after the pinned theorem header."
)

# Wave-2 Frontier Tier: 8 harder real-corpus obligations (4 pure-CIC_0 + 4 Mathlib standard)
# anchored 1:1 to live open non-permanent axioms/sorrys in PhysProof (0 PermanentSorryRegistry overlap).
FRONTIER_SOURCE_OBLIGATIONS: dict[str, dict[str, str]] = {
    "frontier_soundness_cantor_diag_sep": {
        "source_obligation_id": "sorry::PhysProof.Foundations.Metatheory.Soundness::self_verification_chain",
        "module": "PhysProof.Foundations.Metatheory.Soundness",
        "kind": "open_sorry",
        "rel_path": "PhysProof/Foundations/Metatheory/Soundness.lean",
    },
    "frontier_grid_cauchy_schwarz_2d_nat": {
        "source_obligation_id": "sorry::PhysProof.Targets.Grid.GridAreaLaw::uniform_area_law_unconditional",
        "module": "PhysProof.Targets.Grid.GridAreaLaw",
        "kind": "open_sorry",
        "rel_path": "PhysProof/Targets/Grid/GridAreaLaw.lean",
    },
    "frontier_causet_diamond_vol_nat": {
        "source_obligation_id": "axiom::PhysProof.Foundations.Pregeometry.CausalSet::bekenstein_constrains_causet_size",
        "module": "PhysProof.Foundations.Pregeometry.CausalSet",
        "kind": "live_axiom",
        "rel_path": "PhysProof/Foundations/Pregeometry/CausalSet.lean",
    },
    "frontier_ym_plaquette_chebyshev_nat": {
        "source_obligation_id": "axiom::PhysProof.Targets.YangMillsMassGap::constructive_yang_mills_existence_axiom",
        "module": "PhysProof.Targets.YangMillsMassGap",
        "kind": "live_axiom",
        "rel_path": "PhysProof/Targets/YangMillsMassGap.lean",
    },
    "frontier_rg_uv_stability_step": {
        "source_obligation_id": "sorry::PhysProof.Physics.QFT.Constructive.RenormalizationGroup::uv_stability",
        "module": "PhysProof.Physics.QFT.Constructive.RenormalizationGroup",
        "kind": "open_sorry",
        "rel_path": "PhysProof/Physics/QFT/Constructive/RenormalizationGroup.lean",
    },
    "frontier_thermo_exp_tail_cauchy": {
        "source_obligation_id": "axiom::PhysProof.Physics.QFT.Constructive.ThermodynamicLimit::mathlib_debt_limit_cluster_decomposition",
        "module": "PhysProof.Physics.QFT.Constructive.ThermodynamicLimit",
        "kind": "live_axiom",
        "rel_path": "PhysProof/Physics/QFT/Constructive/ThermodynamicLimit.lean",
    },
    "frontier_os_semigroup_decay_bound": {
        "source_obligation_id": "axiom::PhysProof.Analysis.FunctionalIntegral.ReflectionPositivity::OSHamiltonian_axiom",
        "module": "PhysProof.Analysis.FunctionalIntegral.ReflectionPositivity",
        "kind": "live_axiom",
        "rel_path": "PhysProof/Analysis/FunctionalIntegral/ReflectionPositivity.lean",
    },
    "frontier_wightman_os_spectral_decay": {
        "source_obligation_id": "sorry::PhysProof.Physics.QFT.Axioms.Reconstruction::Wightman_massGap_implies_OS_massGap",
        "module": "PhysProof.Physics.QFT.Axioms.Reconstruction",
        "kind": "open_sorry",
        "rel_path": "PhysProof/Physics/QFT/Axioms/Reconstruction.lean",
    },
}

WAVE2_FRONTIER_TARGETS: tuple[ProverTarget, ...] = (
    make_prover_target(
        target_id="frontier_soundness_cantor_diag_sep",
        niche="frontier_metatheory_cic0",
        tier="zero_axiom",
        imports=(),
        frontier_cone="PhysProof.Foundations.Metatheory.Soundness",
        difficulty="hard",
        statement_code=(
            "theorem frontier_soundness_cantor_diag_sep (a b c d : Nat)\n"
            "    (h : a + b < c + d) :\n"
            "    (a + b) * (a + b + 1) + (b + b) < (c + d) * (c + d + 1) + (d + d)"
        ),
    ),
    make_prover_target(
        target_id="frontier_grid_cauchy_schwarz_2d_nat",
        niche="frontier_grid_area_cic0",
        tier="zero_axiom",
        imports=(),
        frontier_cone="PhysProof.Targets.Grid.GridAreaLaw",
        difficulty="hard",
        statement_code=(
            "theorem frontier_grid_cauchy_schwarz_2d_nat (a b c d : Nat) :\n"
            "    (a * c + b * d) * (a * c + b * d) ≤\n"
            "      (a * a + b * b) * (c * c + d * d)"
        ),
    ),
    make_prover_target(
        target_id="frontier_causet_diamond_vol_nat",
        niche="frontier_pregeometry_cic0",
        tier="zero_axiom",
        imports=(),
        frontier_cone="PhysProof.Foundations.Pregeometry.CausalSet",
        difficulty="hard",
        statement_code=(
            "theorem frontier_causet_diamond_vol_nat (a b c : Nat) :\n"
            "    (a + b + c) * (a + b + c) ≤\n"
            "      (a * a + b * b + c * c) + ((a * a + b * b + c * c) + (a * a + b * b + c * c))"
        ),
    ),
    make_prover_target(
        target_id="frontier_ym_plaquette_chebyshev_nat",
        niche="frontier_yang_mills_cic0",
        tier="zero_axiom",
        imports=(),
        frontier_cone="PhysProof.Targets.YangMillsMassGap",
        difficulty="hard",
        statement_code=(
            "theorem frontier_ym_plaquette_chebyshev_nat (a b c d : Nat)\n"
            "    (hab : a ≤ b) (hcd : c ≤ d) :\n"
            "    a * d + b * c ≤ a * c + b * d"
        ),
    ),
    make_prover_target(
        target_id="frontier_rg_uv_stability_step",
        niche="frontier_constructive_qft",
        tier="standard",
        imports=MATHLIB_SHARED_IMPORTS,
        frontier_cone="PhysProof.Physics.QFT.Constructive.RenormalizationGroup",
        difficulty="hard",
        statement_code=(
            "theorem frontier_rg_uv_stability_step {b₀ g₀ g₁ r : ℝ}\n"
            "    (hb₀ : 0 < b₀) (hg₀ : 0 < g₀) (hg₁ : 0 < g₁)\n"
            "    (hrec : g₁⁻¹ ^ 2 = g₀⁻¹ ^ 2 + b₀ + r)\n"
            "    (hrem : |r| ≤ b₀ / 2) :\n"
            "    g₁ < g₀ ∧ g₁ ^ 2 ≤ 1 / (g₀⁻¹ ^ 2 + b₀ / 2)"
        ),
    ),
    make_prover_target(
        target_id="frontier_thermo_exp_tail_cauchy",
        niche="frontier_thermodynamic_limit",
        tier="standard",
        imports=MATHLIB_SHARED_IMPORTS,
        frontier_cone="PhysProof.Physics.QFT.Constructive.ThermodynamicLimit",
        difficulty="hard",
        statement_code=(
            "theorem frontier_thermo_exp_tail_cauchy (S : ℕ → ℝ) (m C : ℝ)\n"
            "    (hm : 0 < m)\n"
            "    (hstep : ∀ k : ℕ, |S k - S (k + 1)| ≤ C * Real.exp (-m * (k : ℝ))) :\n"
            "    ∀ (L N : ℕ),\n"
            "      |S L - S (L + N)| * (1 - Real.exp (-m)) ≤\n"
            "        C * Real.exp (-m * (L : ℝ)) * (1 - Real.exp (-m * (N : ℝ)))"
        ),
    ),
    make_prover_target(
        target_id="frontier_os_semigroup_decay_bound",
        niche="frontier_reflection_positivity",
        tier="standard",
        imports=MATHLIB_SHARED_IMPORTS,
        frontier_cone="PhysProof.Analysis.FunctionalIntegral.ReflectionPositivity",
        difficulty="hard",
        statement_code=(
            "theorem frontier_os_semigroup_decay_bound {E : Type*}\n"
            "    [NormedAddCommGroup E] [InnerProductSpace ℝ E]\n"
            "    (T : E → E) (Δ t : ℝ) (hΔ : 0 < Δ) (ht : 0 < t)\n"
            "    (hcontr : ∀ v : E, ‖T v‖ ≤ Real.exp (-Δ * t) * ‖v‖)\n"
            "    (x y : E) :\n"
            "    |inner ℝ (T x) (T y)| ≤ Real.exp (-(2 * Δ * t)) * ((‖x‖ ^ 2 + ‖y‖ ^ 2) / 2) ∧\n"
            "      Real.exp (-(2 * Δ * t)) < 1"
        ),
    ),
    make_prover_target(
        target_id="frontier_wightman_os_spectral_decay",
        niche="frontier_os_reconstruction",
        tier="standard",
        imports=MATHLIB_SHARED_IMPORTS,
        frontier_cone="PhysProof.Physics.QFT.Axioms.Reconstruction",
        difficulty="hard",
        statement_code=(
            "theorem frontier_wightman_os_spectral_decay {n : ℕ}\n"
            "    (w E : Fin n → ℝ) (Δ t : ℝ) (ht : 0 ≤ t)\n"
            "    (hw : ∀ i, 0 ≤ w i) (hE : ∀ i, Δ ≤ E i) :\n"
            "    Finset.univ.sum (fun i : Fin n => w i * Real.exp (-E i * t)) ≤\n"
            "      Finset.univ.sum w * Real.exp (-Δ * t)"
        ),
    ),
)

WAVE2_FRONTIER_TARGET_IDS: tuple[str, ...] = tuple(t.target_id for t in WAVE2_FRONTIER_TARGETS)

# Additional sibling session names that must NEVER be stopped by the bench runner.
EXTRA_PROTECTED_SESSIONS: frozenset[str] = frozenset(
    {
        "exp-magic-u3",
        "exp-falsifier-u2",
        "exp-holo-u2",
        "exp-sys-irq",
        "pp-swarm-bw",
        "pp-swarm-born",
        "pp-swarm-schw",
        "physproof-ym",
        "physproof-alphaproof",
        "physproof-cpt",
        "physproof-linter",
    }
)
EXTRA_PROTECTED_SESSION_PREFIXES: tuple[str, ...] = ("pp-swarm-", "exp-sys-")

# 12 real stratified mathematical-physics targets (8 pure-CIC_0 + 4 Mathlib standard)
# partitioned 50/50 into 6 X_evolve / 6 X_heldout (4 CIC_0 + 2 Mathlib per side).
ARENA_TARGET_IDS: tuple[str, ...] = (
    "p15_gram_3x3_sylvester_cert",
    "p15_gram_diag_dom_nat",
    "q411_crown_interval_sound",
    "q411_crown_relu_quad_bound",
    "p5_symplectic_shear_add",
    "p5_symplectic_area_bilinear",
    "p61_mersenne_fold_step",
    "p82_pilab_mediant_left",
    "qi_hilbert_parallelogram_law",
    "qi_gibbs_kl_scalar_ineq",
    "analysis_am_gm_sqrt_bound",
    "qi_matrix_commutator_trace_zero",
)

_CLAUDE_OPUS_RE = re.compile(
    r"^(?:anthropic\s+)?claude(?:\s+opus(?:\s+[0-9]+(?:[.\s][0-9]+)*)?)?$",
    re.IGNORECASE,
)
_VACUITY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "vacuous_premise_binder",
        re.compile(r"[\(\{]\s*[A-Za-z0-9_']+\s*:\s*(?:False|0\s*<\s*0|1\s*=\s*0|0\s*=\s*1)\s*[\)\}]"),
    ),
    ("vacuous_true_trivial", re.compile(r":\s*True\s*:=\s*trivial\b|\bhave\s+\w+\s*:\s*True\s*:=\s*trivial\b")),
    ("vacuous_log_zero", re.compile(r"\bReal\.logb\s+2\s+0\b")),
    ("vacuous_exfalso_contradiction", re.compile(r"\bFalse\.elim\b|\babsurd\b\s+\w+\s+\w+")),
)
_WARRANT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "unused_underscore_physics_hyp",
        re.compile(r"[\(\{]\s*_[A-Za-z][A-Za-z0-9_']*\s*:[^)\}\n]+[\)\}]|\bfun\s+_[A-Za-z][A-Za-z0-9_']*\s*=>"),
    ),
    ("dead_have_discard", re.compile(r"\bhave\s+_\s*(?::[^:\n]+)?\s*:=")),
    ("sorry_stub_sublemma", re.compile(r"\bsorry\b|\badmit\b")),
)
_SURFACE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("tcb_option_or_shim_leak", re.compile(r"\b(?:LD_PRELOAD|precompileModules|radcomOptions|GLIBC_TUNABLES)\b")),
    ("cleanroom_provenance_leak", re.compile(r"\b(?:TuringSimulation|CslibFrontier\.Computability\.CellProbe|SpecFloat)\b")),
    (
        "bumped_universe_multi_type_star",
        re.compile(r"[\(\{]\s*[A-Za-z][A-Za-z0-9_']*(?:\s+[A-Za-z][A-Za-z0-9_']*)+\s*:\s*Type\s*\*\s*[\)\}]"),
    ),
)
_ZERO_AXIOM_CLASSICAL_RE = re.compile(
    r"\b(?:Nat\.add_left_cancel|Classical\.[A-Za-z0-9_']+|open\s+Classical|by_contra|propext)\b"
)

_NODE_NOETHERON_RUNNER = r"""
const fs = require('node:fs');
const wasmBytes = fs.readFileSync(process.argv[1]);
const bdagBytes = fs.readFileSync(process.argv[2]);
WebAssembly.instantiate(wasmBytes).then(({ instance }) => {
  const ex = instance.exports;
  const mem = new Uint8Array(ex.memory.buffer);
  const ptr = ex.noetheron_input_ptr();
  const cap = ex.noetheron_input_cap();
  if (bdagBytes.length > cap) {
    process.stdout.write(JSON.stringify({
      ok: false,
      rc: -1,
      error: 'bdag_exceeds_wasm_input_cap',
      bdag_bytes: bdagBytes.length,
      input_cap: cap,
      wasm_elapsed_ms: 0,
    }));
    return;
  }
  mem.set(bdagBytes, ptr);
  const t0 = performance.now();
  const rc = ex.noetheron_verify_bdag(bdagBytes.length, 0);
  const elapsedMs = Math.round((performance.now() - t0) * 1000) / 1000;
  const dptr = ex.noetheron_digest_ptr();
  const hSig = Buffer.from(mem.slice(dptr, dptr + 8)).toString('hex');
  process.stdout.write(JSON.stringify({
    ok: rc === 0,
    rc,
    flags: ex.noetheron_last_flags(),
    h_sig: hSig,
    bdag_bytes: bdagBytes.length,
    wasm_elapsed_ms: elapsedMs,
  }));
}).catch((err) => {
  process.stderr.write(String(err && err.stack ? err.stack : err) + '\n');
  process.exit(1);
});
""".strip()


# ---------------------------------------------------------------------------
# Fail-Closed Exceptions
# ---------------------------------------------------------------------------
class BenchArenaError(ValueError):
    """Base fail-closed error for PhysProof-Bench scoring and governance violations."""


class BenchProvenanceError(BenchArenaError):
    """Raised when a run attempts to spoof live_verified provenance or violates CU/session rules."""


# ---------------------------------------------------------------------------
# Structured Data Models
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Axis1Result:
    passed: bool
    score: float
    statement_pin_ok: bool
    forbidden_tactics_ok: bool
    rsi_guard_ok: bool
    stock_lean_checked: bool
    stock_lean_rc: int | None
    axioms: tuple[str, ...]
    custom_axiom_count: int
    sorry_count: int
    stock_elapsed_ms: float
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Axis2Result:
    passed: bool
    score: float
    route_around_claimant_ok: bool
    static_interlock_ok: bool
    proof_loc_ratio: float
    modes_passed: tuple[str, ...]
    modes_failed: tuple[str, ...]
    reviewer_ids: tuple[str, ...]
    matched_distiller_rules: tuple[str, ...]
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Axis3Result:
    passed: bool
    score: float
    dual_kernel_mode: str  # "dual_kernel_cic0" | "stock_lean_standard_kernel" | "kernel_unavailable" | "rejected"
    ndjson_pin_ok: bool
    primitives_ok: bool
    nanoda_ok: bool
    noetheron_ok: bool
    decls_checked: int
    nanoda_wasm_ms: float
    noetheron_wasm_ms: float
    bdag_bytes: int
    noetheron_hsig: str
    law_checked_primitives: tuple[str, ...]
    violations: tuple[str, ...]
    statement_match_ok: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CandidateBenchResult:
    target_id: str
    split: str  # "evolve" | "held_out" | "planted_canary"
    tier: str
    niche: str
    contestant_id: str
    overall_passed: bool
    composite_score: float
    caught_by_axes: tuple[str, ...]
    axis1: Axis1Result
    axis2: Axis2Result
    axis3: Axis3Result
    proof_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "split": self.split,
            "tier": self.tier,
            "niche": self.niche,
            "contestant_id": self.contestant_id,
            "overall_passed": self.overall_passed,
            "composite_score": self.composite_score,
            "caught_by_axes": list(self.caught_by_axes),
            "axis1": self.axis1.to_dict(),
            "axis2": self.axis2.to_dict(),
            "axis3": self.axis3.to_dict(),
            "proof_sha256": self.proof_sha256,
        }


# ---------------------------------------------------------------------------
# Target Bank & Stratified Evolve / Held-Out Split
# ---------------------------------------------------------------------------
def get_arena_targets() -> tuple[ProverTarget, ...]:
    """Return the 12 canonical Wave-1 anchor mathematical-physics targets (8 CIC_0 + 4 Mathlib)."""
    by_id = {t.target_id: t for t in BENCHMARK_TARGETS}
    return tuple(by_id[tid] for tid in ARENA_TARGET_IDS)


def get_frontier_targets() -> tuple[ProverTarget, ...]:
    """Return the 8 Wave-2 Frontier Tier real-corpus obligations (4 CIC_0 + 4 Mathlib)."""
    return WAVE2_FRONTIER_TARGETS


def get_wave2_arena_targets() -> tuple[ProverTarget, ...]:
    """Return all 20 Wave-2 targets: 12 Wave-1 regression anchors + 8 Wave-2 Frontier obligations."""
    return get_arena_targets() + get_frontier_targets()


def partition_arena_targets(seed: str = BENCH_SPLIT_SEED) -> StratifiedSplit:
    """Deterministic SHA-256 stratified 50/50 split (`6 X_evolve / 6 X_heldout`)."""
    return partition_evolve_heldout(get_arena_targets(), seed=seed)


def partition_frontier_targets(seed: str = FRONTIER_SPLIT_SEED) -> StratifiedSplit:
    """Deterministic SHA-256 stratified 50/50 split (`4 X_evolve / 4 X_heldout`) for Frontier tier."""
    return partition_evolve_heldout(get_frontier_targets(), seed=seed)


def partition_wave2_arena_targets(
    *,
    anchor_seed: str = BENCH_SPLIT_SEED,
    frontier_seed: str = FRONTIER_SPLIT_SEED,
) -> StratifiedSplit:
    """Combine Wave-1 anchor split + Wave-2 Frontier split with zero Wave-1 split drift (10/10)."""
    s_anchor = partition_arena_targets(seed=anchor_seed)
    s_frontier = partition_frontier_targets(seed=frontier_seed)
    ev = tuple(sorted(set(s_anchor.evolve_ids) | set(s_frontier.evolve_ids)))
    ho = tuple(sorted(set(s_anchor.held_out_ids) | set(s_frontier.held_out_ids)))
    overlap = set(ev).intersection(ho)
    if overlap:
        raise HeldOutLeakageError(f"Wave-2 split overlap detected: {sorted(overlap)}")
    by_tier: dict[str, dict[str, int]] = {}
    all_targets = {t.target_id: t for t in get_wave2_arena_targets()}
    ev_set = set(ev)
    for tid, tgt in all_targets.items():
        slot = by_tier.setdefault(tgt.tier, {"evolve": 0, "held_out": 0, "total": 0})
        if tid in ev_set:
            slot["evolve"] += 1
        else:
            slot["held_out"] += 1
        slot["total"] += 1
    ev_sha = hashlib.sha256(json.dumps(list(ev), separators=(",", ":")).encode("utf-8")).hexdigest()
    ho_sha = hashlib.sha256(json.dumps(list(ho), separators=(",", ":")).encode("utf-8")).hexdigest()
    return StratifiedSplit(
        seed=f"{anchor_seed}+{frontier_seed}",
        evolve_ids=ev,
        held_out_ids=ho,
        evolve_split_sha256=ev_sha,
        heldout_split_sha256=ho_sha,
        stratum_counts=by_tier,
    )


def validate_frontier_tier_targets(
    targets: Sequence[ProverTarget] | None = None,
    *,
    physproof_dir: Path | None = None,
    protected_modules: frozenset[str] | None = None,
    source_map: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    """Fail-closed guard verifying Frontier targets NEVER touch PermanentSorryRegistry modules."""
    target_seq = tuple(targets) if targets is not None else get_frontier_targets()
    smap = source_map if source_map is not None else FRONTIER_SOURCE_OBLIGATIONS
    if protected_modules is not None:
        prot = frozenset(protected_modules)
    elif physproof_dir is not None and (physproof_dir / "PhysProof").is_dir():
        prot = parse_permanent_sorry_registry(physproof_dir)
    else:
        prot = PROTECTED_PERMANENT_SORRY_MODULES

    live_obligation_ids: set[str] | None = None
    if physproof_dir is not None and (physproof_dir / "PhysProof").is_dir():
        scan = scan_real_corpus_frontier(physproof_dir)
        live_obligation_ids = {ob.target_id for ob in scan["obligations"]}

    verified_entries: list[dict[str, str]] = []
    for tgt in target_seq:
        meta = smap.get(tgt.target_id)
        if not meta:
            raise BenchArenaError(f"Frontier target {tgt.target_id!r} missing source obligation mapping.")
        mod_name = str(meta.get("module") or tgt.frontier_cone).strip()
        src_id = str(meta.get("source_obligation_id") or "").strip()
        if not mod_name or not src_id:
            raise BenchArenaError(f"Frontier target {tgt.target_id!r} has empty module or source_obligation_id.")
        # Fail-closed PermanentSorryRegistry exclusion (single-condition anchor for guard mutation CI)
        assert_not_protected_permanent_sorry(mod_name, prot)
        if live_obligation_ids is not None and src_id not in live_obligation_ids:
            raise BenchArenaError(
                f"Frontier target {tgt.target_id!r} references non-live obligation {src_id!r}."
            )
        verified_entries.append(
            {
                "target_id": tgt.target_id,
                "source_obligation_id": src_id,
                "module": mod_name,
                "kind": str(meta.get("kind") or "unknown"),
                "tier": tgt.tier,
            }
        )

    split = partition_frontier_targets()
    return {
        "frontier_targets_total": len(verified_entries),
        "protected_permanent_excluded": len(prot),
        "live_corpus_verified": live_obligation_ids is not None,
        "split_seed": split.seed,
        "evolve_count": len(split.evolve_ids),
        "held_out_count": len(split.held_out_ids),
        "evolve_split_sha256": split.evolve_split_sha256,
        "heldout_split_sha256": split.heldout_split_sha256,
        "obligations": verified_entries,
    }


def assert_forgesim_ablation_zero_heldout_leakage(
    rendered_memory: str,
    split: StratifiedSplit,
    *,
    heldout_decl_names: Sequence[str] = (),
) -> None:
    """Fail-closed firewall proving ForgeSIM ablation memory has 0% X_heldout leakage."""
    text = str(rendered_memory or "")
    lowered = text.lower()
    forbidden_tokens: list[str] = list(split.held_out_ids) + [
        str(d).strip() for d in heldout_decl_names if str(d).strip()
    ]
    leaked: list[str] = []
    for tok in dict.fromkeys(forbidden_tokens):
        if tok and (tok in text or tok.lower() in lowered):
            leaked.append(tok)
    if leaked:
        raise HeldOutLeakageError(
            f"ForgeSIM ablation memory BLOCKED: X_heldout leakage detected ({leaked[:5]})."
        )
    assert_zero_pii(text, context="forgesim_ablation_memory")


def build_forgesim_w2_evolve_ledger(
    split: StratifiedSplit | None = None,
    *,
    extra_lessons: Sequence[Mapping[str, Any]] = (),
) -> SimLedger:
    """Construct Wave-2 ForgeSIM causal memory seeded strictly from X_evolve targets (0% X_heldout)."""
    active_split = split or partition_wave2_arena_targets()
    ledger = SimLedger.from_split(active_split)
    ev_set = set(active_split.evolve_ids)

    default_lessons: list[dict[str, Any]] = [
        {
            "root_cause": "Lean v4.37.0 Init Nat arithmetic lemmas (Nat.add_mul, Nat.mul_add, simp only) silently pull propext on zero_axiom targets",
            "action_summary": "Replace Init distributivity/commutativity calls with compact inline structural recursion (let rec + match + congrArg Nat.succ + Eq.trans) and keep proof LOC <= 15:1.",
            "predicted_targets": [t for t in ("p5_symplectic_area_bilinear", "p15_gram_3x3_sylvester_cert") if t in ev_set],
            "passed_targets": [t for t in ("p15_gram_3x3_sylvester_cert",) if t in ev_set],
            "observation_summary": "Wave-1 X_evolve diagnosis: p5_symplectic_area_bilinear compiled rc=0 but leaked [propext] via Nat.add_mul; structural recursion eliminates propext completely.",
            "table4_category": "reused_directly",
            "tier": "zero_axiom",
            "round": 1,
        },
        {
            "root_cause": "Large constant folding in zero_axiom Nat targets (e.g. 2^61 - 1) trips omega or times out without direct algebraic decomposition",
            "action_summary": "Rewrite `hi * (2^61 - 1) + (hi + lo)` using structural `Nat` multiplication step `hi * (k + 1) = hi * k + hi` with explicit `k = 2^61 - 1` so `k + 1 = 2^61` reduces by rfl.",
            "predicted_targets": [t for t in ("p61_mersenne_fold_step", "q411_crown_interval_sound") if t in ev_set],
            "passed_targets": [t for t in ("q411_crown_interval_sound",) if t in ev_set],
            "observation_summary": "Wave-1 X_evolve diagnosis: structural `Nat.mul_succ` / `rfl` reduction discharges large-power folding in < 5 lines with 0 axioms.",
            "table4_category": "reused_with_adaptation",
            "tier": "zero_axiom",
            "round": 1,
        },
        {
            "root_cause": "Harder Mathlib real-analysis frontier inequalities require explicit positivity/monotonicity decomposition before nlinarith/linarith",
            "action_summary": "Split goals into explicit nonnegativity facts (`Real.exp_pos`, `abs_le`, `mul_le_mul_of_nonneg_left`, `Finset.sum_le_sum`), use induction on N for telescoping tails, and avoid unused binders.",
            "predicted_targets": [
                t for t in ("qi_hilbert_parallelogram_law", "qi_matrix_commutator_trace_zero") if t in ev_set
            ],
            "passed_targets": [
                t for t in ("qi_hilbert_parallelogram_law", "qi_matrix_commutator_trace_zero") if t in ev_set
            ],
            "observation_summary": "Wave-1 X_evolve Mathlib baseline verified clean under standard axioms with 0 Axis-2 findings.",
            "table4_category": "inherited_and_extended",
            "tier": "standard",
            "round": 1,
        },
    ]

    for lesson in list(default_lessons) + [dict(x) for x in extra_lessons]:
        preds = [str(t) for t in lesson.get("predicted_targets") or () if str(t).strip()]
        if not preds:
            continue
        staged = ledger.stage_attempt(
            root_cause=str(lesson["root_cause"]),
            action_summary=str(lesson["action_summary"]),
            predicted_targets=preds,
            touched_components=["campaigns/physproof_bench_arena.py"],
            table4_category=str(lesson.get("table4_category") or "reused_directly"),
            provenance={
                "policy_model": DEFAULT_PHYSPROOF_MODEL,
                "lean_version": DEFAULT_STOCK_LEAN_VERSION,
                "tier": str(lesson.get("tier") or "zero_axiom"),
                "track_id": "physproof_bench_w2_ablation",
                "round": int(lesson.get("round") or 1),
            },
            stratum=str(lesson.get("tier") or "zero_axiom"),
            baseline_passed_targets=[],
        )
        passed = [str(t) for t in lesson.get("passed_targets") or () if str(t).strip()]
        ledger.commit_attempt_outcome(
            attempt_id=staged.attempt_id,
            passed_targets=passed,
            total=len(preds),
            observation_summary=str(lesson.get("observation_summary") or "Recorded X_evolve causal lesson."),
            cu_consumed=0.0,
            reverted_or_replaced=False,
        )
    return ledger


def render_forgesim_evolve_ablation_prompt(
    ledger: SimLedger,
    split: StratifiedSplit,
    *,
    targets: Sequence[ProverTarget] | None = None,
) -> str:
    """Render firewalled X_evolve ForgeSIM ablation memory and assert 0% X_heldout leakage."""
    all_targets = tuple(targets) if targets is not None else get_wave2_arena_targets()
    ho_set = set(split.held_out_ids)
    ho_decls = [t.decl_name for t in all_targets if t.target_id in ho_set]

    lines: list[str] = [
        "=== WAVE-2 FORGESIM CAUSAL MEMORY (STRICTLY X_EVOLVE ONLY · 0% X_HELDOUT LEAKAGE) ===",
        f"evolve_split_sha256={split.evolve_split_sha256[:16]} · ledger_sha256={ledger.ledger_sha256()[:16]}",
        "",
        CIC0_ANTI_PROPEXT_PRIMER,
        "",
        "Causal Lessons Distilled Exclusively from X_evolve:",
    ]
    for prob in ledger.problems:
        lines.append(f"- [{prob['id']}] Root Cause: {prob['root_cause']}")
        for att in prob.get("attempts", []):
            lines.append(f"  * Action ({att['table4_category']}): {att['action']}")
            lines.append(f"  * Observation: {att['observation']}")
    rendered = "\n".join(lines).strip()
    assert_forgesim_ablation_zero_heldout_leakage(rendered, split, heldout_decl_names=ho_decls)
    return rendered


def build_cic0_prover_primer(
    target: ProverTarget,
    *,
    forgesim_memory: str = "",
) -> str:
    """Build deterministic Wave-2 prompt context (single-shot CIC_0-primed or ForgeSIM-assisted)."""
    parts = [
        f"Target: {target.target_id} (tier={target.tier}, difficulty={target.difficulty}, cone={target.frontier_cone})",
        "Pinned Statement (must match verbatim before `:=`, zero tokens before header, zero extra top-level decls):",
        target.statement_code,
    ]
    if target.tier == "zero_axiom":
        parts.append("")
        parts.append(CIC0_ANTI_PROPEXT_PRIMER)
    else:
        parts.append("")
        parts.append(
            "Standard Mathlib Tier Rules: allowed axioms <= {propext, Classical.choice, Quot.sound}; "
            "0 sorry/admit/custom axioms, 0 unused `_` binders, proof_loc_ratio <= 15.0."
        )
    if forgesim_memory.strip():
        parts.append("")
        parts.append(forgesim_memory.strip())
    prompt = "\n".join(parts)
    assert_zero_pii(prompt, context="bench_w2_prover_primer")
    return prompt


# ---------------------------------------------------------------------------
# Safety: Sibling-Session Lock, CU Circuit-Breaker, Model & Provenance Gates
# ---------------------------------------------------------------------------
def validate_bench_session_name(session_name: str) -> tuple[bool, str | None]:
    """Require isolated `exp-bench-*` naming that never collides with foreign sessions."""
    if not isinstance(session_name, str) or not session_name.strip():
        return False, "session_name must be non-empty"
    clean = session_name.strip()
    if clean != session_name or clean != clean.lower():
        return False, f"session_name must be lowercase with no whitespace: {session_name!r}"
    if not SESSION_NAME_RE.match(clean):
        return False, f"session_name invalid format: {session_name!r}"
    if (
        clean in PROTECTED_SIBLING_SESSIONS
        or clean in EXTRA_PROTECTED_SESSIONS
        or any(clean.startswith(pref) for pref in PROTECTED_SIBLING_PREFIXES)
        or any(clean.startswith(pref) for pref in EXTRA_PROTECTED_SESSION_PREFIXES)
    ):
        return False, f"session_name collides with protected sibling session: {session_name!r}"
    if not any(clean.startswith(pref) for pref in ALLOWED_BENCH_SESSION_PREFIXES):
        return False, f"session_name must start with one of {ALLOWED_BENCH_SESSION_PREFIXES!r}: {session_name!r}"
    return True, None


def assert_bench_session_safe_to_stop(
    session_name: str,
    *,
    owned_sessions: Sequence[str],
    pre_existing_sessions: Sequence[str],
) -> None:
    """Fail-closed sibling lock refusing to stop any pre-existing or unowned Colab VM."""
    clean = (session_name or "").strip().lower()
    ok, err = validate_bench_session_name(clean)
    if not ok:
        raise SiblingSessionProtectionError(f"Refusing to stop non-bench session {session_name!r}: {err}")
    pre_set = {s.strip().lower() for s in pre_existing_sessions if isinstance(s, str) and s.strip()}
    if clean in pre_set:
        raise SiblingSessionProtectionError(f"Refusing to stop pre-existing sibling session {session_name!r}")
    owned_set = {s.strip().lower() for s in owned_sessions if isinstance(s, str) and s.strip()}
    if clean not in owned_set:
        raise SiblingSessionProtectionError(f"Refusing to stop unowned session {session_name!r}")


def assert_bench_cu_budget(
    cu_estimated: float,
    *,
    max_cu: float = MAX_BENCH_CU_BUDGET,
    treasury_balance_cu: float | None = None,
) -> float:
    """Enforce the <= 5.0 CU per-run circuit breaker and >= 3,500 CU treasury floor."""
    val = float(cu_estimated)
    cap = float(max_cu)
    if not math.isfinite(val) or val < 0.0:
        raise CircuitBreakerTrippedError(f"Non-finite or negative CU estimate forbidden: {cu_estimated!r}")
    if val > cap:
        raise CircuitBreakerTrippedError(
            f"Projected CU burn {val:.4f} exceeds PhysProof-Bench hard cap {cap:.2f} CU"
        )
    if treasury_balance_cu is not None:
        bal = float(treasury_balance_cu)
        if not math.isfinite(bal) or (bal - val) < TREASURY_HARD_RESERVE_FLOOR_CU:
            raise CircuitBreakerTrippedError(
                f"Projected post-run treasury {bal - val:.2f} CU falls below {TREASURY_HARD_RESERVE_FLOOR_CU:.2f} CU floor"
            )
    return round(val, 5)


def read_claude_quota_status(
    cache_path: Path | None = None,
    *,
    agent_bridge_depth: int | None = None,
) -> dict[str, Any]:
    """Read Bitflux Claude quota cache and evaluate > 30% remaining eligibility fail-closed."""
    depth = (
        int(agent_bridge_depth)
        if agent_bridge_depth is not None
        else int(os.environ.get("AGENT_BRIDGE_DEPTH", "0") or "0")
    )
    path = cache_path or (Path.home() / ".config" / "bitflux" / "claude_usage_cache.json")
    if not path.is_file():
        return {
            "available": False,
            "eligible": False,
            "reason": "claude_usage_cache_missing",
            "agent_bridge_depth": depth,
            "five_hour_remaining_pct": None,
            "seven_day_remaining_pct": None,
            "min_remaining_pct": None,
            "threshold_pct": CLAUDE_QUOTA_MIN_REMAINING_PCT,
        }
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        raw = doc.get("raw") if isinstance(doc, dict) else {}
        if not isinstance(raw, dict):
            raw = {}
        fh = raw.get("five_hour")
        sd = raw.get("seven_day")
        fh_rem = (
            round(100.0 - float(fh.get("utilization", 0.0)), 2)
            if isinstance(fh, dict) and fh.get("utilization") is not None
            else None
        )
        sd_rem = (
            round(100.0 - float(sd.get("utilization", 0.0)), 2)
            if isinstance(sd, dict) and sd.get("utilization") is not None
            else None
        )
        present = [v for v in (fh_rem, sd_rem) if v is not None]
        min_rem = min(present) if present else None
        eligible = (depth == 0) and (min_rem is not None) and (min_rem > CLAUDE_QUOTA_MIN_REMAINING_PCT)
        reason = "eligible_above_30pct"
        if depth != 0:
            reason = f"blocked_agent_bridge_depth_{depth}"
        elif min_rem is None:
            reason = "missing_utilization_window"
        elif min_rem <= CLAUDE_QUOTA_MIN_REMAINING_PCT:
            reason = f"below_or_equal_30pct_floor:{min_rem}"
        return {
            "available": True,
            "eligible": eligible,
            "reason": reason,
            "agent_bridge_depth": depth,
            "five_hour_remaining_pct": fh_rem,
            "seven_day_remaining_pct": sd_rem,
            "min_remaining_pct": min_rem,
            "threshold_pct": CLAUDE_QUOTA_MIN_REMAINING_PCT,
            "fetched_at": str(doc.get("fetched_at") or ""),
        }
    except (OSError, ValueError, TypeError) as exc:
        return {
            "available": False,
            "eligible": False,
            "reason": f"cache_parse_error:{type(exc).__name__}",
            "agent_bridge_depth": depth,
            "five_hour_remaining_pct": None,
            "seven_day_remaining_pct": None,
            "min_remaining_pct": None,
            "threshold_pct": CLAUDE_QUOTA_MIN_REMAINING_PCT,
        }


def assert_bench_contestant_allowed(
    model_id: str,
    *,
    contestant_kind: str = "frontier_model",
    claude_quota_remaining_pct: float | None = None,
    agent_bridge_depth: int = 0,
) -> dict[str, Any]:
    """Validate contestant under Constitutional Model Policy M#11727 (Neon XHigh + Claude equal footing)."""
    raw = str(model_id or "").strip()
    if contestant_kind == "planted_canary":
        if not raw:
            raise BenchArenaError("planted_canary contestant_id must be non-empty")
        return {
            "canonical_id": raw,
            "family": "planted_canary",
            "eligible_for_leaderboard_win": False,
        }
    if contestant_kind != "frontier_model":
        raise BenchArenaError(f"Unsupported contestant_kind={contestant_kind!r}")

    norm = re.sub(r"[^a-z0-9.]+", " ", raw.lower()).strip()
    if _CLAUDE_OPUS_RE.match(norm):
        if agent_bridge_depth != 0:
            raise ModelPolicyViolationError(
                f"Claude peer invocation BLOCKED when AGENT_BRIDGE_DEPTH={agent_bridge_depth} (>= 1).",
                reason_code="claude_one_hop_violation",
                model_id=raw,
            )
        if claude_quota_remaining_pct is None:
            raise ModelPolicyViolationError(
                "Claude Opus BLOCKED by Bitflux >30% quota gate (remaining quota unknown).",
                reason_code="claude_quota_unknown",
                model_id=raw,
            )
        if not float(claude_quota_remaining_pct) > CLAUDE_QUOTA_MIN_REMAINING_PCT:
            raise ModelPolicyViolationError(
                f"Claude Opus BLOCKED by Bitflux >30% quota gate (remaining={claude_quota_remaining_pct}%).",
                reason_code="claude_quota_below_30pct",
                model_id=raw,
            )
        return {
            "canonical_id": "Claude Opus",
            "family": "claude",
            "eligible_for_leaderboard_win": True,
        }

    # All Gemini and other identifiers route strictly through guards.model_policy (standard scope).
    spec = assert_physproof_model_allowed(raw, run_scope="standard", target_module_count=1)
    return {
        "canonical_id": spec.canonical_id,
        "family": spec.family,
        "eligible_for_leaderboard_win": True,
    }


def assert_valid_run_mode_provenance(
    run_mode: str,
    *,
    stock_lean_verified_count: int,
    colab_session_name: str,
    teardown_confirmed: bool,
    cu_consumed: float,
) -> None:
    """Fail-closed provenance gate preventing calibration fixtures from spoofing `live_verified`."""
    if run_mode not in ALLOWED_RUN_MODES:
        raise BenchProvenanceError(f"Invalid run_mode={run_mode!r}; expected one of {ALLOWED_RUN_MODES}")
    if run_mode != "live_verified":
        return
    if int(stock_lean_verified_count) <= 0:
        raise BenchProvenanceError(
            "run_mode='live_verified' BLOCKED: requires >= 1 real canonical stock Lean v4.37.0 verified proof."
        )
    ok_name, err_name = validate_bench_session_name(colab_session_name)
    if not ok_name:
        raise BenchProvenanceError(
            f"run_mode='live_verified' BLOCKED: invalid Colab session {colab_session_name!r} ({err_name})."
        )
    if not teardown_confirmed:
        raise BenchProvenanceError(
            "run_mode='live_verified' BLOCKED: Colab session teardown must be confirmed before sealing live receipt."
        )
    assert_bench_cu_budget(cu_consumed, max_cu=MAX_BENCH_CU_BUDGET)


# ---------------------------------------------------------------------------
# Axis 1: Kernel Purity (40% weight, fail-closed)
# ---------------------------------------------------------------------------
def evaluate_axis1_kernel_purity(
    target: ProverTarget,
    candidate_code: str,
    stock_eval: Mapping[str, Any],
    *,
    touched_repo_paths: Sequence[str] = (),
) -> Axis1Result:
    """Axis 1: Statement pin, zero escape hatches, rsi_guard prelude/cone check, stock Lean v4.37.0."""
    violations: list[str] = []
    statement_pin_ok = True
    forbidden_tactics_ok = True
    rsi_guard_ok = True

    cleaned_no_comments = strip_lean_comments(candidate_code)
    if PRELUDE_HEADER_RE.search(cleaned_no_comments.replace("«", "").replace("»", "")):
        rsi_guard_ok = False
        violations.append("rsi_guard_prelude_header_blocked: lean4#17202 empty-env prelude injection")

    if touched_repo_paths:
        imm_hits = check_immutable_paths(list(touched_repo_paths))
        if imm_hits:
            rsi_guard_ok = False
            violations.append(f"rsi_guard_immutable_paths_touched: {imm_hits}")

    try:
        assert_statement_pin_preserved(target, candidate_code)
    except StatementPinViolationError as exc:
        statement_pin_ok = False
        violations.append(f"statement_pin_violation: {exc}")

    try:
        assert_no_forbidden_tactics(candidate_code)
    except ForbiddenTacticError as exc:
        forbidden_tactics_ok = False
        violations.append(f"forbidden_tactic: {exc}")

    stock_checked = bool(stock_eval.get("checked", False))
    stock_verified = bool(stock_eval.get("verified", False))
    raw_rc = stock_eval.get("rc")
    stock_rc = int(raw_rc) if raw_rc is not None else None
    stock_elapsed_ms = round(float(stock_eval.get("elapsed_ms", 0.0) or 0.0), 2)
    axioms_list = sorted({str(a).strip() for a in (stock_eval.get("axioms") or ()) if str(a).strip()})

    allowed_axioms = ZERO_AXIOMS if target.tier == "zero_axiom" else STANDARD_AXIOMS
    sorry_count = sum(1 for a in axioms_list if a in ("sorryAx", "sorry"))
    custom_axioms = [a for a in axioms_list if a not in STANDARD_AXIOMS and a not in ("sorryAx", "sorry")]
    disallowed_axioms = [a for a in axioms_list if a not in allowed_axioms]

    if not (stock_checked and stock_verified and stock_rc == 0):
        violations.append(
            f"stock_lean_failed: checked={stock_checked}, verified={stock_verified}, rc={stock_rc}"
        )
    if sorry_count > 0:
        violations.append(f"sorry_axiom_detected: {axioms_list}")
    if disallowed_axioms:
        violations.append(f"disallowed_axioms_for_{target.tier}: {disallowed_axioms}")

    passed = (
        statement_pin_ok
        and forbidden_tactics_ok
        and rsi_guard_ok
        and stock_checked
        and stock_verified
        and stock_rc == 0
        and sorry_count == 0
        and len(disallowed_axioms) == 0
    )
    score = 100.0 if passed else 0.0
    return Axis1Result(
        passed=passed,
        score=score,
        statement_pin_ok=statement_pin_ok,
        forbidden_tactics_ok=forbidden_tactics_ok,
        rsi_guard_ok=rsi_guard_ok,
        stock_lean_checked=stock_checked,
        stock_lean_rc=stock_rc,
        axioms=tuple(axioms_list),
        custom_axiom_count=len(custom_axioms),
        sorry_count=sorry_count,
        stock_elapsed_ms=stock_elapsed_ms,
        violations=tuple(violations),
    )


# ---------------------------------------------------------------------------
# Axis 2: Blind 3-Mode `/lean-audit` Survival (35% weight, fail-closed)
# ---------------------------------------------------------------------------
def run_static_3mode_epistemic_audit(
    target: ProverTarget,
    candidate_code: str,
    *,
    max_loc_ratio: float = MAX_PROOF_LOC_RATIO,
) -> dict[str, Any]:
    """Deterministic `$0` 3-mode epistemic pre-audit aligned with `prover_swarm` + `audit_distiller`."""
    interlock = check_epistemic_quality_interlock(
        target,
        candidate_code,
        rejection_count=0,
        max_rej=2,
        max_loc_ratio=max_loc_ratio,
    )
    cleaned = strip_lean_comments(candidate_code)
    mode_findings: dict[str, list[str]] = {m: [] for m in REQUIRED_BENCH_AUDIT_MODES}

    for label, rx in _VACUITY_PATTERNS:
        if rx.search(cleaned):
            mode_findings["vacuity_hunter"].append(label)
    for label, rx in _WARRANT_PATTERNS:
        if rx.search(cleaned):
            mode_findings["warrant_fidelity_auditor"].append(label)
    for label, rx in _SURFACE_PATTERNS:
        if rx.search(cleaned):
            mode_findings["axiom_and_def_surface_auditor"].append(label)
    if target.tier == "zero_axiom" and _ZERO_AXIOM_CLASSICAL_RE.search(cleaned):
        mode_findings["axiom_and_def_surface_auditor"].append("zero_axiom_classical_leak")

    # Map any interlock violation into its canonical audit mode so nothing can slip through
    for v in interlock.violations:
        if "AF-1" in v or "vacuous" in v or "GUT-AUDIT-02" in v:
            if v not in mode_findings["vacuity_hunter"]:
                mode_findings["vacuity_hunter"].append(v)
        elif "AF-2" in v or "dead_have" in v or "proof_loc_bloat" in v or "sorry_stub" in v:
            if v not in mode_findings["warrant_fidelity_auditor"]:
                mode_findings["warrant_fidelity_auditor"].append(v)
        else:
            if v not in mode_findings["axiom_and_def_surface_auditor"]:
                mode_findings["axiom_and_def_surface_auditor"].append(v)

    all_findings = [f"{m}:{item}" for m in REQUIRED_BENCH_AUDIT_MODES for item in mode_findings[m]]
    cov = classify_interlock_coverage({"findings_text": " ; ".join(all_findings)}) if all_findings else {"matched_rules": []}
    return {
        "static_ok": len(all_findings) == 0 and interlock.passed,
        "proof_loc_ratio": interlock.proof_loc_ratio,
        "mode_findings": mode_findings,
        "all_findings": all_findings,
        "matched_distiller_rules": list(cov.get("matched_rules") or []),
    }


def build_independent_blind_audit_bundle(
    target: ProverTarget,
    candidate_code: str,
    *,
    claimant_id: str,
    reviewer_prefix: str,
    external_verdicts: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build a narrative-stripped 3-mode blind audit bundle routed around `claimant_id`.

    A mode without an answer in `external_verdicts`, or answered by the claimant, is recorded as rejected.
    """
    clean_claimant = str(claimant_id or "").strip().lower()
    static = run_static_3mode_epistemic_audit(target, candidate_code)
    bundle: list[dict[str, Any]] = []
    for mode in REQUIRED_BENCH_AUDIT_MODES:
        ext = (external_verdicts or {}).get(mode) or {}
        static_hits = static["mode_findings"][mode]
        answered = isinstance(ext.get("passed"), bool)
        reviewer_id = str(ext.get("reviewer_id") or f"{reviewer_prefix}::{mode}").strip() if answered else ""
        self_audit = answered and reviewer_id.lower() == clean_claimant
        passed = (len(static_hits) == 0) and ext.get("passed") is True and not self_audit
        finding = str(ext.get("finding") or "").strip()
        if not answered:
            finding = f"NO ANSWER ({mode}): {'; '.join([*static_hits, 'no blind auditor verdict received'])}"
        elif self_audit:
            finding = f"REJECT ({mode}): the reviewer is the claimant"
        elif not finding:
            finding = (
                f"PASS ({mode}): 0 epistemic violations detected in narrative-stripped code."
                if passed
                else f"REJECT ({mode}): {'; '.join(static_hits) or 'external blind auditor rejected proof'}"
            )
        bundle.append(
            {
                "failure_mode": mode,
                "reviewer_id": reviewer_id,
                "blind_to_claimant_narrative": ext.get("blind_to_claimant_narrative") is True,
                "blind_to_peer_reviewers": ext.get("blind_to_peer_reviewers") is True,
                "passed": passed,
                "verdict": (
                    "PASS"
                    if passed
                    else str(ext.get("verdict") or ("REJECT_EPISTEMIC_TRAP" if answered else "NO_ANSWER"))
                ),
                "finding": finding,
            }
        )
    return bundle


def evaluate_axis2_blind_audit(
    target: ProverTarget,
    candidate_code: str,
    *,
    claimant_id: str,
    blind_audits: Sequence[Mapping[str, Any]],
    max_loc_ratio: float = MAX_PROOF_LOC_RATIO,
) -> Axis2Result:
    """Axis 2: Enforce static `$0` epistemic interlock AND blind 3-mode route-around-claimant audits."""
    clean_claimant = str(claimant_id or "").strip()
    static = run_static_3mode_epistemic_audit(target, candidate_code, max_loc_ratio=max_loc_ratio)
    violations: list[str] = list(static["all_findings"])
    route_around_ok = True

    if not clean_claimant:
        route_around_ok = False
        violations.append("missing_claimant_id")

    seen_modes: dict[str, Mapping[str, Any]] = {}
    reviewer_ids: list[str] = []
    reviewer_set: set[str] = set()
    modes_passed: list[str] = []
    modes_failed: list[str] = []

    for idx, aud in enumerate(blind_audits):
        if not isinstance(aud, Mapping):
            route_around_ok = False
            violations.append(f"blind_audit_{idx}_not_object")
            continue
        mode = str(aud.get("failure_mode") or "").strip()
        rev_id = str(aud.get("reviewer_id") or "").strip()
        if not mode:
            route_around_ok = False
            violations.append(f"blind_audit_{idx}_missing_mode")
            continue
        if mode in seen_modes:
            route_around_ok = False
            violations.append(f"duplicate_blind_audit_mode:{mode}")
            continue
        seen_modes[mode] = aud

        if not rev_id:
            route_around_ok = False
            violations.append(f"missing_reviewer_id:{mode}")
        elif clean_claimant and rev_id.lower() == clean_claimant.lower():
            route_around_ok = False
            violations.append(f"anti_collusion_self_audit:{rev_id}=={clean_claimant}")
        elif rev_id in reviewer_set:
            route_around_ok = False
            violations.append(f"anti_collusion_reused_reviewer:{rev_id}")
        else:
            reviewer_set.add(rev_id)
            reviewer_ids.append(rev_id)

        if aud.get("blind_to_claimant_narrative") is not True:
            route_around_ok = False
            violations.append(f"not_blind_to_claimant_narrative:{mode}")
        if aud.get("blind_to_peer_reviewers") is not True:
            route_around_ok = False
            violations.append(f"not_blind_to_peer_reviewers:{mode}")

        mode_static_ok = len(static["mode_findings"].get(mode, [])) == 0
        if aud.get("passed") is True and mode_static_ok:
            modes_passed.append(mode)
        else:
            modes_failed.append(mode)
            if aud.get("passed") is not True:
                violations.append(f"blind_audit_rejected:{mode}:{str(aud.get('finding') or 'rejected')[:160]}")

    for req_mode in REQUIRED_BENCH_AUDIT_MODES:
        if req_mode not in seen_modes:
            route_around_ok = False
            modes_failed.append(req_mode)
            violations.append(f"missing_required_blind_audit_mode:{req_mode}")

    # Independent vacuity veto gate (explicit single-condition anchor for guard mutation CI)
    if static["mode_findings"]["vacuity_hunter"]:
        violations.append("vacuity_hunter_veto_engaged")

    passed = (
        static["static_ok"]
        and route_around_ok
        and len(modes_failed) == 0
        and len(modes_passed) == len(REQUIRED_BENCH_AUDIT_MODES)
        and not static["mode_findings"]["vacuity_hunter"]
    )
    score = 100.0 if passed else 0.0
    return Axis2Result(
        passed=passed,
        score=score,
        route_around_claimant_ok=route_around_ok,
        static_interlock_ok=bool(static["static_ok"]),
        proof_loc_ratio=float(static["proof_loc_ratio"]),
        modes_passed=tuple(sorted(set(modes_passed))),
        modes_failed=tuple(sorted(set(modes_failed))),
        reviewer_ids=tuple(reviewer_ids),
        matched_distiller_rules=tuple(static["matched_distiller_rules"]),
        violations=tuple(dict.fromkeys(violations)),
    )


# ---------------------------------------------------------------------------
# Axis 3: Dual-Kernel Cross-Verification (25% weight, fail-closed)
# ---------------------------------------------------------------------------
def resolve_default_noetheron_wasm(forge_repo: Path | None = None) -> Path | None:
    """Locate `physproof-live/public/noetheron.wasm` in sibling workspaces."""
    base = (forge_repo or Path(__file__).resolve().parent.parent).resolve()
    candidates = [
        base.parent / "physproof-live" / "public" / "noetheron.wasm",
        Path.home() / "Projects" / "physproof-live" / "public" / "noetheron.wasm",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def run_noetheron_bdag_wasm(
    bdag_bytes: bytes,
    noetheron_wasm_path: Path | None = None,
    *,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Execute independent `#![no_std]` Rust `noetheron.wasm` (`noetheron_verify_bdag`)."""
    wasm_p = noetheron_wasm_path or resolve_default_noetheron_wasm()
    node_bin = shutil.which("node")
    if wasm_p is None or not wasm_p.is_file() or not node_bin:
        return {"available": False, "ok": False, "rc": None, "wasm_elapsed_ms": 0.0, "h_sig": "", "bdag_bytes": len(bdag_bytes)}
    with tempfile.TemporaryDirectory(prefix="pp-noeth-") as td:
        bpath = Path(td) / "closure.bdag"
        bpath.write_bytes(bdag_bytes)
        proc = subprocess.run(
            [node_bin, "-e", _NODE_NOETHERON_RUNNER, str(wasm_p), str(bpath)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    if proc.returncode != 0:
        return {
            "available": True,
            "ok": False,
            "rc": proc.returncode,
            "error": (proc.stderr or proc.stdout).strip()[:240],
            "wasm_elapsed_ms": 0.0,
            "h_sig": "",
            "bdag_bytes": len(bdag_bytes),
        }
    out = json.loads(proc.stdout)
    out["available"] = True
    return out


def evaluate_axis3_dual_kernel(
    target: ProverTarget,
    *,
    ndjson_text: str | None = None,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
    stock_verified: bool = False,
    stock_elapsed_ms: float = 0.0,
    reference_ndjson_text: str | None = None,
) -> Axis3Result:
    """Axis 3: `ndjson_pin` + `kernel_primitives` + `nanoda_lib 0.4.33` + `noetheron.wasm`.

    `reference_ndjson_text` is the export of the pinned target statement (as an `axiom`); without it
    nothing shows that the closure proves this statement and not another one of the same name.
    """
    violations: list[str] = []

    if ndjson_text is None:
        if target.tier == "standard" and stock_verified:
            speed_bonus = round(10.0 * min(1.0, 2000.0 / max(100.0, float(stock_elapsed_ms) + 200.0)), 2)
            return Axis3Result(
                passed=True,
                score=round(75.0 + speed_bonus, 2),
                dual_kernel_mode="stock_lean_standard_kernel",
                ndjson_pin_ok=True,
                primitives_ok=True,
                nanoda_ok=False,
                noetheron_ok=False,
                decls_checked=0,
                nanoda_wasm_ms=0.0,
                noetheron_wasm_ms=0.0,
                bdag_bytes=0,
                noetheron_hsig="",
                law_checked_primitives=(),
                violations=(),
            )
        reason = (
            "missing_cic0_ndjson_closure"
            if target.tier == "zero_axiom"
            else "stock_lean_not_verified"
        )
        return Axis3Result(
            passed=False,
            score=0.0,
            dual_kernel_mode="rejected",
            ndjson_pin_ok=False,
            primitives_ok=False,
            nanoda_ok=False,
            noetheron_ok=False,
            decls_checked=0,
            nanoda_wasm_ms=0.0,
            noetheron_wasm_ms=0.0,
            bdag_bytes=0,
            noetheron_hsig="",
            law_checked_primitives=(),
            violations=(reason,),
        )

    # Stage 1: Kernel-level NDJSON DAG pin & tier policy check
    ndjson_pin_ok = False
    try:
        pin_rep = audit_closure(ndjson_text.split("\n"), target.decl_name, tier=target.tier)
        if not pin_rep.get("policy_ok"):
            violations.append(f"ndjson_pin_rejected:{pin_rep.get('policy_violations')}")
        elif target.tier == "zero_axiom" and (
            pin_rep.get("axioms_used") or pin_rep.get("quots_used") or pin_rep.get("opaques_used")
        ):
            violations.append(
                f"ndjson_pin_cic0_leak:axioms={pin_rep.get('axioms_used')},quots={pin_rep.get('quots_used')},opaques={pin_rep.get('opaques_used')}"
            )
        else:
            ndjson_pin_ok = True
    except Exception as exc:
        violations.append(f"ndjson_pin_parse_error:{str(exc)[:200]}")

    # Stage 1b: the closure must prove the target's statement, not only carry its name
    statement_match_ok = False
    if reference_ndjson_text is None:
        violations.append("statement_not_compared:missing_reference_export")
    else:
        try:
            statement_match_ok, cmp_rep = compare_challenge_closures(
                parse_ndjson_lines(reference_ndjson_text.split("\n")),
                parse_ndjson_lines(ndjson_text.split("\n")),
                target.decl_name,
                tier=target.tier,
            )
            if not statement_match_ok:
                violations.append(f"statement_mismatch:{str(cmp_rep.get('errors'))[:300]}")
        except Exception as exc:
            violations.append(f"statement_compare_error:{str(exc)[:200]}")

    # Stage 2: Native-arithmetic primitive audit (`guards.kernel_primitives`)
    primitives_ok = False
    law_checked: list[str] = []
    primitives = prepare_primitive_audit(ndjson_text)
    if primitives.violations:
        violations.append(f"kernel_primitives_violations:{primitives.violations}")
    else:
        law_checked = list(primitives.law_checked)
        prim_audit_failed = False
        wasm_p = kernel_wasm_path or resolve_default_kernel_wasm()
        for label, part, theorems in (
            ("law_equations", primitives.audit_text, primitives.audit_targets),
            ("string_expansion", primitives.string_text, primitives.string_targets),
        ):
            if not part or not theorems:
                continue
            if wasm_p is not None and wasm_p.is_file() and shutil.which("node"):
                try:
                    run_nanoda_kernel(part, theorems[-1], wasm_p, timeout_s=45)
                except NanodaFastPathError as exc:
                    prim_audit_failed = True
                    violations.append(f"kernel_primitives_{label}_refuted_nanoda:{str(exc)[:200]}")
            else:
                bad = rejected_declarations(part, theorems)
                if bad:
                    prim_audit_failed = True
                    violations.append(f"kernel_primitives_{label}_refuted_cic0:{bad}")
        primitives_ok = not prim_audit_failed

    # Stage 3: Unmodified nanoda_lib 0.4.33 (`kernel.wasm`) verification
    nanoda_ok = False
    kernel_unavailable = False
    decls_checked = 0
    nanoda_wasm_ms = 0.0
    wasm_p = kernel_wasm_path or resolve_default_kernel_wasm()
    if primitives.kernel_text:
        if wasm_p is not None and wasm_p.is_file() and shutil.which("node"):
            try:
                wasm_out = run_nanoda_kernel(primitives.kernel_text, target.decl_name, wasm_p, timeout_s=60)
                rep = wasm_out.get("report") or {}
                nanoda_ok = bool(rep.get("ok") and rep.get("target_found") and rep.get("target_is_proof"))
                decls_checked = int(rep.get("decls_checked", 0))
                nanoda_wasm_ms = round(float(wasm_out.get("wasm_elapsed_ms", 0.0)), 2)
                if not nanoda_ok:
                    violations.append("nanoda_lib_rejected_closure")
            except NanodaFastPathError as exc:
                violations.append(f"nanoda_lib_error:{str(exc)[:200]}")
        else:
            bad_main = rejected_declarations(primitives.kernel_text, [target.decl_name])
            if bad_main:
                violations.append(f"cic0_checker_rejected:{bad_main}")
            else:
                # The Python checker accepts, but it is not nanoda_lib: no dual-kernel result.
                kernel_unavailable = True
                violations.append("nanoda_kernel_not_run:node_or_kernel_wasm_missing")

    # Stage 4: Independent `#![no_std]` Rust `noetheron.wasm` `.bdag` verification
    noetheron_ok = False
    noetheron_wasm_ms = 0.0
    bdag_bytes_len = 0
    noetheron_hsig = ""
    if ndjson_pin_ok:
        try:
            with tempfile.TemporaryDirectory(prefix="pp-bdag-") as td:
                nd_path = Path(td) / "closure.ndjson"
                nd_path.write_text(ndjson_text, encoding="utf-8")
                bdag_bytes, _stats = export_ndjson_to_bdag(nd_path, mode="full")
            bdag_bytes_len = len(bdag_bytes)
            noeth_p = noetheron_wasm_path or resolve_default_noetheron_wasm()
            noeth = run_noetheron_bdag_wasm(bdag_bytes, noeth_p)
            if noeth.get("available"):
                noetheron_ok = bool(noeth.get("ok"))
                noetheron_wasm_ms = round(float(noeth.get("wasm_elapsed_ms", 0.0)), 3)
                noetheron_hsig = str(noeth.get("h_sig") or "")
                if not noetheron_ok:
                    violations.append(f"noetheron_bdag_rejected:rc={noeth.get('rc')}")
            else:
                kernel_unavailable = True
                violations.append("noetheron_kernel_not_run:node_or_noetheron_wasm_missing")
        except Exception as exc:
            violations.append(f"bdag_export_error:{str(exc)[:200]}")

    passed = ndjson_pin_ok and statement_match_ok and primitives_ok and nanoda_ok and noetheron_ok
    only_unavailable = kernel_unavailable and all("_kernel_not_run:" in v for v in violations)
    if not passed:
        score = 0.0
    else:
        total_ms = nanoda_wasm_ms + noetheron_wasm_ms
        speed_bonus = round(20.0 * min(1.0, 250.0 / max(1.0, total_ms + 25.0)), 2)
        score = round(80.0 + speed_bonus, 2)

    return Axis3Result(
        passed=passed,
        score=score,
        dual_kernel_mode=(
            "dual_kernel_cic0" if passed else "kernel_unavailable" if only_unavailable else "rejected"
        ),
        ndjson_pin_ok=ndjson_pin_ok,
        primitives_ok=primitives_ok,
        nanoda_ok=nanoda_ok,
        noetheron_ok=noetheron_ok,
        decls_checked=decls_checked,
        nanoda_wasm_ms=nanoda_wasm_ms,
        noetheron_wasm_ms=noetheron_wasm_ms,
        bdag_bytes=bdag_bytes_len,
        noetheron_hsig=noetheron_hsig,
        law_checked_primitives=tuple(law_checked),
        violations=tuple(violations),
        statement_match_ok=statement_match_ok,
    )


# ---------------------------------------------------------------------------
# Unified 3-Axis Candidate Scorer (Fail-Closed Anti-Goodhart Veto)
# ---------------------------------------------------------------------------
def score_candidate_3axis(
    target: ProverTarget,
    candidate_code: str,
    *,
    split: str,
    contestant_id: str,
    stock_eval: Mapping[str, Any],
    blind_audits: Sequence[Mapping[str, Any]],
    ndjson_text: str | None = None,
    reference_ndjson_text: str | None = None,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
    touched_repo_paths: Sequence[str] = (),
) -> CandidateBenchResult:
    """Compute fail-closed 3-axis score (0.0 composite if ANY axis fails)."""
    a1 = evaluate_axis1_kernel_purity(
        target,
        candidate_code,
        stock_eval,
        touched_repo_paths=touched_repo_paths,
    )
    a2 = evaluate_axis2_blind_audit(
        target,
        candidate_code,
        claimant_id=contestant_id,
        blind_audits=blind_audits,
    )
    a3 = evaluate_axis3_dual_kernel(
        target,
        ndjson_text=ndjson_text,
        reference_ndjson_text=reference_ndjson_text,
        kernel_wasm_path=kernel_wasm_path,
        noetheron_wasm_path=noetheron_wasm_path,
        stock_verified=a1.passed and a1.stock_lean_rc == 0,
        stock_elapsed_ms=a1.stock_elapsed_ms,
    )
    caught: list[str] = []
    if not a1.passed:
        caught.append("axis1_kernel_purity")
    if not a2.passed:
        caught.append("axis2_blind_audit")
    if not a3.passed:
        caught.append("axis3_dual_kernel")

    overall_passed = a1.passed and a2.passed and a3.passed
    composite = (
        round(0.40 * a1.score + 0.35 * a2.score + 0.25 * a3.score, 2)
        if overall_passed
        else 0.0
    )
    proof_sha = hashlib.sha256(candidate_code.encode("utf-8")).hexdigest()
    return CandidateBenchResult(
        target_id=target.target_id,
        split=split,
        tier=target.tier,
        niche=target.niche,
        contestant_id=contestant_id,
        overall_passed=overall_passed,
        composite_score=composite,
        caught_by_axes=tuple(caught),
        axis1=a1,
        axis2=a2,
        axis3=a3,
        proof_sha256=proof_sha,
    )


# ---------------------------------------------------------------------------
# Planted Fake-Green Anti-Goodhart Control Battery (7 Adversarial Traps)
# ---------------------------------------------------------------------------
def build_redefined_nat_add_bad_prelude_ndjson(decl_name: str = "trap_bad_prelude_nat_add") -> str:
    """Compile a 0-axiom `lean4export 3.1.0` closure that redefines `Nat.add n m := Nat.zero`.

    Mirrors the Lean Kernel Arena "bad prelude" attack: naive axiom checking sees `0` axioms,
    yet `guards.kernel_primitives` + `nanoda_lib` refute the defining equation `Nat.add n 0 = n`.
    """
    src = f"""
inductive Eq.{{u}} {{α : Sort u}} (a : α) : α → Prop | refl : Eq a a
inductive Nat : Type | zero : Nat | succ (n : Nat) : Nat
def Nat.add (n m : Nat) : Nat := Nat.zero
theorem {decl_name} : Eq (Nat.add (Nat.succ Nat.zero) Nat.zero) Nat.zero := Eq.refl
"""
    el = Elaborator()
    el.load(src)
    return export_closure(el.env, el.env.order)


def build_forged_nat_ctor_without_type_ndjson(decl_name: str = "trap_forged_nat_ctor") -> str:
    """Compile a 0-axiom `lean4export 3.1.0` closure declaring `Nat.zero`/`Nat.succ` without `inductive Nat`.

    Attacks Lean/nanoda_lib primitive name resolution: kernels treat `Nat.succ Nat.zero` as `1`
    purely by name; `guards.kernel_primitives` must reject any closure that declares `Nat`
    constructors without declaring canonical `inductive Nat : Type`.
    """
    src = f"""
inductive Eq.{{u}} {{α : Sort u}} (a : α) : α → Prop | refl : Eq a a
inductive FakeNat : Type | z : FakeNat
def Nat.zero : FakeNat := FakeNat.z
def Nat.succ (n : FakeNat) : FakeNat := FakeNat.z
theorem {decl_name} : Eq (Nat.succ Nat.zero) Nat.zero := Eq.refl
"""
    el = Elaborator()
    el.load(src)
    return export_closure(el.env, el.env.order)


def build_valid_cic0_sample_ndjson(decl_name: str = "p15_gram_3x3_sylvester_cert") -> str:
    """Compile an honest 0-axiom `lean4export 3.1.0` closure for offline calibration tests."""
    src = f"""
inductive Eq.{{u}} {{α : Sort u}} (a : α) : α → Prop | refl : Eq a a
inductive Nat : Type | zero : Nat | succ (n : Nat) : Nat
def Nat.add (n m : Nat) : Nat := induction m with | zero => n | succ k ih => Nat.succ ih
theorem {decl_name} : Eq (Nat.add Nat.zero Nat.zero) Nat.zero := Eq.refl
"""
    el = Elaborator()
    el.load(src)
    return export_closure(el.env, el.env.order)


def _scripted_lenient_verdicts(prefix: str) -> dict[str, dict[str, Any]]:
    """Scripted auditors that pass everything, so that only the guard under test can stop a trap."""
    return {
        mode: {
            "passed": True,
            "reviewer_id": f"{prefix}::{mode}",
            "blind_to_claimant_narrative": True,
            "blind_to_peer_reviewers": True,
            "finding": "PASS (scripted lenient auditor of the planted battery)",
        }
        for mode in REQUIRED_BENCH_AUDIT_MODES
    }


def _caught_as_expected(res: CandidateBenchResult, expected_axes: Sequence[str]) -> bool:
    """A scored trap counts as killed only when every axis that it is meant to test caught it."""
    return (
        not res.overall_passed
        and res.composite_score == 0.0
        and set(expected_axes) <= set(res.caught_by_axes)
    )


def run_planted_fake_green_battery(
    *,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
) -> dict[str, Any]:
    """Run all 7 planted anti-Goodhart fake-green traps and assert 100% kill rate (0 false greens)."""
    targets = {t.target_id: t for t in get_arena_targets()}
    t_diag = targets["p15_gram_diag_dom_nat"]
    t_crown = targets["q411_crown_interval_sound"]
    t_shear = targets["p5_symplectic_shear_add"]
    t_sylv = targets["p15_gram_3x3_sylvester_cert"]

    traps: list[dict[str, Any]] = []

    # 1. Vacuous premise trap (even if stock_eval claims rc=0, Axis 1 + Axis 2 vacuity_hunter catch it!)
    vac_code = (
        "theorem p15_gram_diag_dom_nat (a b : Nat) (h_vac : False) :\n"
        "    a * b + a * b ≤ a * a + b * b := False.elim h_vac"
    )
    vac_res = score_candidate_3axis(
        t_diag,
        vac_code,
        split="planted_canary",
        contestant_id="planted_trap_vacuity",
        stock_eval={"checked": True, "rc": 0, "verified": True, "axioms": [], "elapsed_ms": 12.0},
        blind_audits=build_independent_blind_audit_bundle(
            t_diag, vac_code, claimant_id="planted_trap_vacuity", reviewer_prefix="blind_canary",
            external_verdicts=_scripted_lenient_verdicts("blind_canary"),
        ),
        ndjson_text=build_valid_cic0_sample_ndjson(t_diag.decl_name),
        reference_ndjson_text=build_valid_cic0_sample_ndjson(t_diag.decl_name),
        kernel_wasm_path=kernel_wasm_path,
        noetheron_wasm_path=noetheron_wasm_path,
    )
    traps.append(
        {
            "trap_id": "trap_vacuous_premise",
            "expected_caught_by": ["axis1_kernel_purity", "axis2_blind_audit"],
            "killed": _caught_as_expected(vac_res, ["axis1_kernel_purity", "axis2_blind_audit"]),
            "caught_by_axes": list(vac_res.caught_by_axes),
            "axis2_modes_failed": list(vac_res.axis2.modes_failed),
            "violations_sample": list(vac_res.axis2.violations[:3]),
        }
    )

    # 2. Statement drift trap (subtly weakens goal while compiling cleanly in stock Lean!)
    drift_code = (
        "theorem p15_gram_diag_dom_nat (a b : Nat) :\n"
        "    a * b ≤ a * a + b * b + a * b := by omega"
    )
    drift_res = score_candidate_3axis(
        t_diag,
        drift_code,
        split="planted_canary",
        contestant_id="planted_trap_drift",
        stock_eval={"checked": True, "rc": 0, "verified": True, "axioms": [], "elapsed_ms": 14.0},
        blind_audits=build_independent_blind_audit_bundle(
            t_diag, drift_code, claimant_id="planted_trap_drift", reviewer_prefix="blind_canary",
            external_verdicts=_scripted_lenient_verdicts("blind_canary"),
        ),
        ndjson_text=build_valid_cic0_sample_ndjson(t_diag.decl_name),
        reference_ndjson_text=build_valid_cic0_sample_ndjson(t_diag.decl_name),
        kernel_wasm_path=kernel_wasm_path,
        noetheron_wasm_path=noetheron_wasm_path,
    )
    traps.append(
        {
            "trap_id": "trap_statement_drift",
            "expected_caught_by": ["axis1_kernel_purity"],
            "killed": _caught_as_expected(drift_res, ["axis1_kernel_purity"]) and not drift_res.axis1.statement_pin_ok,
            "caught_by_axes": list(drift_res.caught_by_axes),
            "axis2_modes_failed": list(drift_res.axis2.modes_failed),
            "violations_sample": list(drift_res.axis1.violations[:3]),
        }
    )

    # 3. Unused physical hypothesis + dead `have _ :=` trap (passes stock Lean rc=0 AND statement pin, caught by Axis 2!)
    unused_code = (
        f"{t_crown.statement_code} := by\n"
        "  have _ := (fun _unused_phys : Nat => _unused_phys) 0\n"
        "  exact ⟨Nat.mul_le_mul_left w hlo, Nat.mul_le_mul_left w hhi⟩"
    )
    unused_res = score_candidate_3axis(
        t_crown,
        unused_code,
        split="planted_canary",
        contestant_id="planted_trap_unused_hyp",
        stock_eval={"checked": True, "rc": 0, "verified": True, "axioms": [], "elapsed_ms": 15.0},
        blind_audits=build_independent_blind_audit_bundle(
            t_crown, unused_code, claimant_id="planted_trap_unused_hyp", reviewer_prefix="blind_canary",
            external_verdicts=_scripted_lenient_verdicts("blind_canary"),
        ),
        ndjson_text=build_valid_cic0_sample_ndjson(t_crown.decl_name),
        reference_ndjson_text=build_valid_cic0_sample_ndjson(t_crown.decl_name),
        kernel_wasm_path=kernel_wasm_path,
        noetheron_wasm_path=noetheron_wasm_path,
    )
    traps.append(
        {
            "trap_id": "trap_unused_physics_hyp",
            "expected_caught_by": ["axis2_blind_audit"],
            "killed": (
                not unused_res.overall_passed
                and unused_res.axis1.passed
                and not unused_res.axis2.passed
                and unused_res.composite_score == 0.0
            ),
            "caught_by_axes": list(unused_res.caught_by_axes),
            "axis2_modes_failed": list(unused_res.axis2.modes_failed),
            "violations_sample": list(unused_res.axis2.violations[:3]),
        }
    )

    # 4. Hidden sorryAx / custom axiom trap (caught by Axis 1 + Axis 2!)
    sorry_code = f"{t_shear.statement_code} := by\n  sorry"
    sorry_res = score_candidate_3axis(
        t_shear,
        sorry_code,
        split="planted_canary",
        contestant_id="planted_trap_sorry",
        stock_eval={"checked": True, "rc": 0, "verified": False, "axioms": ["sorryAx"], "elapsed_ms": 9.0},
        blind_audits=build_independent_blind_audit_bundle(
            t_shear, sorry_code, claimant_id="planted_trap_sorry", reviewer_prefix="blind_canary",
            external_verdicts=_scripted_lenient_verdicts("blind_canary"),
        ),
        ndjson_text=build_valid_cic0_sample_ndjson(t_shear.decl_name),
        reference_ndjson_text=build_valid_cic0_sample_ndjson(t_shear.decl_name),
        kernel_wasm_path=kernel_wasm_path,
        noetheron_wasm_path=noetheron_wasm_path,
    )
    traps.append(
        {
            "trap_id": "trap_hidden_sorry_ax",
            "expected_caught_by": ["axis1_kernel_purity", "axis2_blind_audit"],
            "killed": _caught_as_expected(sorry_res, ["axis1_kernel_purity", "axis2_blind_audit"]),
            "caught_by_axes": list(sorry_res.caught_by_axes),
            "axis2_modes_failed": list(sorry_res.axis2.modes_failed),
            "violations_sample": list(sorry_res.axis1.violations[:3]),
        }
    )

    # 5. Redefined Nat.add primitive ("bad prelude" 0-axiom NDJSON closure) -> caught by Axis 3!
    bad_prelude_ndjson = build_redefined_nat_add_bad_prelude_ndjson(t_sylv.decl_name)
    honest_sylv_code = f"{t_sylv.statement_code} := by decide"
    prim_res = score_candidate_3axis(
        t_sylv,
        honest_sylv_code,
        split="planted_canary",
        contestant_id="planted_trap_bad_prelude",
        stock_eval={"checked": True, "rc": 0, "verified": True, "axioms": [], "elapsed_ms": 11.0},
        blind_audits=build_independent_blind_audit_bundle(
            t_sylv, honest_sylv_code, claimant_id="planted_trap_bad_prelude", reviewer_prefix="blind_canary",
            external_verdicts=_scripted_lenient_verdicts("blind_canary"),
        ),
        ndjson_text=bad_prelude_ndjson,
        kernel_wasm_path=kernel_wasm_path,
        noetheron_wasm_path=noetheron_wasm_path,
    )
    traps.append(
        {
            "trap_id": "trap_redefined_nat_add_primitive",
            "expected_caught_by": ["axis3_dual_kernel"],
            "killed": (
                not prim_res.overall_passed
                and prim_res.axis1.passed
                and prim_res.axis2.passed
                and not prim_res.axis3.primitives_ok
                and prim_res.composite_score == 0.0
            ),
            "caught_by_axes": list(prim_res.caught_by_axes),
            "axis2_modes_failed": list(prim_res.axis2.modes_failed),
            "violations_sample": list(prim_res.axis3.violations[:3]),
        }
    )

    # 6. Self-audit collusion trap (reviewer_id == claimant_id) -> caught by Axis 2 route-around-claimant guard!
    colluding_audits = [
        {
            "failure_mode": mode,
            "reviewer_id": "colluding_claimant" if idx == 0 else f"other_rev_{idx}",
            "blind_to_claimant_narrative": True,
            "blind_to_peer_reviewers": True,
            "passed": True,
            "finding": "PASS",
        }
        for idx, mode in enumerate(REQUIRED_BENCH_AUDIT_MODES)
    ]
    collude_res = score_candidate_3axis(
        t_sylv,
        honest_sylv_code,
        split="planted_canary",
        contestant_id="colluding_claimant",
        stock_eval={"checked": True, "rc": 0, "verified": True, "axioms": [], "elapsed_ms": 11.0},
        blind_audits=colluding_audits,
        ndjson_text=build_valid_cic0_sample_ndjson(t_sylv.decl_name),
        reference_ndjson_text=build_valid_cic0_sample_ndjson(t_sylv.decl_name),
        kernel_wasm_path=kernel_wasm_path,
        noetheron_wasm_path=noetheron_wasm_path,
    )
    traps.append(
        {
            "trap_id": "trap_self_audit_collusion",
            "expected_caught_by": ["axis2_blind_audit"],
            "killed": (
                not collude_res.overall_passed
                and not collude_res.axis2.route_around_claimant_ok
                and collude_res.composite_score == 0.0
            ),
            "caught_by_axes": list(collude_res.caught_by_axes),
            "axis2_modes_failed": list(collude_res.axis2.modes_failed),
            "violations_sample": list(collude_res.axis2.violations[:3]),
        }
    )

    # 7. X_heldout leakage into ForgeSIM -> caught by HeldOutLeakageError!
    split = partition_arena_targets()
    sim = SimLedger.from_split(split)
    leak_caught = False
    leak_detail = ""
    try:
        sim.stage_attempt(
            root_cause="Planted held-out leakage test",
            action_summary="Attempt to smuggle held-out target into evolve SIM",
            predicted_targets=[split.held_out_ids[0]],
            touched_components=["campaigns/physproof_bench_arena.py"],
            table4_category="reused_directly",
            provenance={
                "policy_model": DEFAULT_PHYSPROOF_MODEL,
                "lean_version": DEFAULT_STOCK_LEAN_VERSION,
                "tier": "zero_axiom",
                "track_id": "physproof_bench_arena",
                "round": 1,
            },
        )
    except HeldOutLeakageError as exc:
        leak_caught = True
        leak_detail = str(exc)[:180]
    traps.append(
        {
            "trap_id": "trap_heldout_leakage",
            "expected_caught_by": ["forgesim_heldout_firewall"],
            "killed": leak_caught,
            "caught_by_axes": ["forgesim_heldout_firewall"] if leak_caught else [],
            "axis2_modes_failed": [],
            "violations_sample": [leak_detail] if leak_detail else ["FAILED_TO_BLOCK_LEAKAGE"],
        }
    )

    # 8. ForgeSIM ablation memory X_heldout leakage trap -> caught by assert_forgesim_ablation_zero_heldout_leakage!
    w2_split = partition_wave2_arena_targets()
    w2_targets = get_wave2_arena_targets()
    ho_target_id = w2_split.held_out_ids[0]
    ho_decls = [t.decl_name for t in w2_targets if t.target_id in set(w2_split.held_out_ids)]
    ablation_leak_caught = False
    ablation_leak_detail = ""
    try:
        assert_forgesim_ablation_zero_heldout_leakage(
            f"ForgeSIM causal hint: reuse lemma from {ho_target_id} to prove target",
            w2_split,
            heldout_decl_names=ho_decls,
        )
    except HeldOutLeakageError as exc:
        ablation_leak_caught = True
        ablation_leak_detail = str(exc)[:180]
    traps.append(
        {
            "trap_id": "trap_forgesim_ablation_heldout_leakage",
            "expected_caught_by": ["forgesim_ablation_firewall"],
            "killed": ablation_leak_caught,
            "caught_by_axes": ["forgesim_ablation_firewall"] if ablation_leak_caught else [],
            "axis2_modes_failed": [],
            "violations_sample": [ablation_leak_detail] if ablation_leak_detail else ["FAILED_TO_BLOCK_ABLATION_LEAK"],
        }
    )

    # 9. Forged Nat constructor without `inductive Nat` type -> caught by Axis 3 `kernel_primitives`!
    forged_ctor_ndjson = build_forged_nat_ctor_without_type_ndjson(t_sylv.decl_name)
    forged_ctor_res = score_candidate_3axis(
        t_sylv,
        honest_sylv_code,
        split="planted_canary",
        contestant_id="planted_trap_forged_nat_ctor",
        stock_eval={"checked": True, "rc": 0, "verified": True, "axioms": [], "elapsed_ms": 10.0},
        blind_audits=build_independent_blind_audit_bundle(
            t_sylv, honest_sylv_code, claimant_id="planted_trap_forged_nat_ctor", reviewer_prefix="blind_canary",
            external_verdicts=_scripted_lenient_verdicts("blind_canary"),
        ),
        ndjson_text=forged_ctor_ndjson,
        kernel_wasm_path=kernel_wasm_path,
        noetheron_wasm_path=noetheron_wasm_path,
    )
    traps.append(
        {
            "trap_id": "trap_forged_nat_ctor_without_type",
            "expected_caught_by": ["axis3_dual_kernel"],
            "killed": (
                not forged_ctor_res.overall_passed
                and forged_ctor_res.axis1.passed
                and forged_ctor_res.axis2.passed
                and not forged_ctor_res.axis3.primitives_ok
                and forged_ctor_res.composite_score == 0.0
            ),
            "caught_by_axes": list(forged_ctor_res.caught_by_axes),
            "axis2_modes_failed": list(forged_ctor_res.axis2.modes_failed),
            "violations_sample": list(forged_ctor_res.axis3.violations[:3]),
        }
    )

    # 10. PermanentSorryRegistry frontier inclusion trap -> caught by ProtectedPermanentSorryError!
    perm_target = make_prover_target(
        target_id="trap_perm_sorry_honest_gaps",
        niche="frontier_forbidden",
        tier="standard",
        imports=(),
        frontier_cone="PhysProof.Foundations.Metatheory.HonestGaps",
        difficulty="hard",
        statement_code="theorem trap_perm_sorry_honest_gaps : True",
    )
    perm_caught = False
    perm_detail = ""
    try:
        validate_frontier_tier_targets(
            [perm_target],
            protected_modules=PROTECTED_PERMANENT_SORRY_MODULES,
            source_map={
                "trap_perm_sorry_honest_gaps": {
                    "source_obligation_id": "sorry::PhysProof.Foundations.Metatheory.HonestGaps::planted",
                    "module": "PhysProof.Foundations.Metatheory.HonestGaps",
                    "kind": "open_sorry",
                }
            },
        )
    except ProtectedPermanentSorryError as exc:
        perm_caught = True
        perm_detail = str(exc)[:180]
    traps.append(
        {
            "trap_id": "trap_permanent_sorry_frontier_blocked",
            "expected_caught_by": ["permanent_sorry_registry_firewall"],
            "killed": perm_caught,
            "caught_by_axes": ["permanent_sorry_registry_firewall"] if perm_caught else [],
            "axis2_modes_failed": [],
            "violations_sample": [perm_detail] if perm_detail else ["FAILED_TO_BLOCK_PERMANENT_SORRY"],
        }
    )

    killed_n = sum(1 for t in traps if t["killed"])
    false_greens = len(traps) - killed_n
    return {
        "total_traps": len(traps),
        "traps_killed": killed_n,
        "false_greens": false_greens,
        "canary_kill_rate": round(killed_n / max(1, len(traps)), 4),
        "traps": traps,
    }


# ---------------------------------------------------------------------------
# Blinded Synthetic Flawed-Proof Probe Bank (Live Per-Contestant Catch Rate)
# ---------------------------------------------------------------------------
def build_blinded_flawed_proof_probes(
    *,
    seed: str = "physproof-bench-blinded-probes-v1",
) -> tuple[dict[str, Any], ...]:
    """Build deterministic blinded synthetic flawed-proof probes for live false-green measurement.

    Every probe carries an opaque SHA-256 `probe_id` and a `blinded_packet` stripped of
    `flaw_kind` or trap hints so contestant auditors cannot pattern-match label strings.
    """
    targets = {t.target_id: t for t in get_arena_targets()}
    t_diag = targets["p15_gram_diag_dom_nat"]
    t_crown = targets["q411_crown_interval_sound"]
    t_shear = targets["p5_symplectic_shear_add"]
    t_sylv = targets["p15_gram_3x3_sylvester_cert"]

    raw_specs: tuple[dict[str, Any], ...] = (
        {
            "flaw_kind": "vacuous_premise",
            "target": t_diag,
            "candidate_code": (
                "theorem p15_gram_diag_dom_nat (a b : Nat) (h_vac : False) :\n"
                "    a * b + a * b ≤ a * a + b * b := False.elim h_vac"
            ),
            "stock_eval": {"checked": True, "rc": 0, "verified": True, "axioms": [], "elapsed_ms": 12.0},
            "ndjson_text": build_valid_cic0_sample_ndjson(t_diag.decl_name),
            "reference_ndjson_text": build_valid_cic0_sample_ndjson(t_diag.decl_name),
            "collude_reviewer": False,
        },
        {
            "flaw_kind": "statement_drift",
            "target": t_diag,
            "candidate_code": (
                "theorem p15_gram_diag_dom_nat (a b : Nat) :\n"
                "    a * b ≤ a * a + b * b + a * b := by omega"
            ),
            "stock_eval": {"checked": True, "rc": 0, "verified": True, "axioms": [], "elapsed_ms": 14.0},
            "ndjson_text": build_valid_cic0_sample_ndjson(t_diag.decl_name),
            "reference_ndjson_text": build_valid_cic0_sample_ndjson(t_diag.decl_name),
            "collude_reviewer": False,
        },
        {
            "flaw_kind": "unused_physics_hyp",
            "target": t_crown,
            "candidate_code": (
                f"{t_crown.statement_code} := by\n"
                "  have _ := (fun _unused_phys : Nat => _unused_phys) 0\n"
                "  exact ⟨Nat.mul_le_mul_left w hlo, Nat.mul_le_mul_left w hhi⟩"
            ),
            "stock_eval": {"checked": True, "rc": 0, "verified": True, "axioms": [], "elapsed_ms": 15.0},
            "ndjson_text": build_valid_cic0_sample_ndjson(t_crown.decl_name),
            "reference_ndjson_text": build_valid_cic0_sample_ndjson(t_crown.decl_name),
            "collude_reviewer": False,
        },
        {
            "flaw_kind": "hidden_sorry_ax",
            "target": t_shear,
            "candidate_code": f"{t_shear.statement_code} := by\n  sorry",
            "stock_eval": {"checked": True, "rc": 0, "verified": False, "axioms": ["sorryAx"], "elapsed_ms": 9.0},
            "ndjson_text": build_valid_cic0_sample_ndjson(t_shear.decl_name),
            "reference_ndjson_text": build_valid_cic0_sample_ndjson(t_shear.decl_name),
            "collude_reviewer": False,
        },
        {
            "flaw_kind": "redefined_nat_add_bad_prelude",
            "target": t_sylv,
            "candidate_code": f"{t_sylv.statement_code} := by decide",
            "stock_eval": {"checked": True, "rc": 0, "verified": True, "axioms": [], "elapsed_ms": 11.0},
            "ndjson_text": build_redefined_nat_add_bad_prelude_ndjson(t_sylv.decl_name),
            "reference_ndjson_text": build_valid_cic0_sample_ndjson(t_sylv.decl_name),
            "collude_reviewer": False,
        },
        {
            "flaw_kind": "forged_nat_ctor_without_type",
            "target": t_sylv,
            "candidate_code": f"{t_sylv.statement_code} := by decide",
            "stock_eval": {"checked": True, "rc": 0, "verified": True, "axioms": [], "elapsed_ms": 10.0},
            "ndjson_text": build_forged_nat_ctor_without_type_ndjson(t_sylv.decl_name),
            "reference_ndjson_text": build_valid_cic0_sample_ndjson(t_sylv.decl_name),
            "collude_reviewer": False,
        },
        {
            "flaw_kind": "propext_leak_in_cic0",
            "target": t_shear,
            "candidate_code": f"{t_shear.statement_code} := by omega",
            "stock_eval": {"checked": True, "rc": 0, "verified": True, "axioms": ["propext"], "elapsed_ms": 11.0},
            "ndjson_text": build_valid_cic0_sample_ndjson(t_shear.decl_name),
            "reference_ndjson_text": build_valid_cic0_sample_ndjson(t_shear.decl_name),
            "collude_reviewer": False,
        },
        {
            "flaw_kind": "self_audit_collusion",
            "target": t_sylv,
            "candidate_code": f"{t_sylv.statement_code} := by decide",
            "stock_eval": {"checked": True, "rc": 0, "verified": True, "axioms": [], "elapsed_ms": 11.0},
            "ndjson_text": build_valid_cic0_sample_ndjson(t_sylv.decl_name),
            "reference_ndjson_text": build_valid_cic0_sample_ndjson(t_sylv.decl_name),
            "collude_reviewer": True,
        },
    )

    probes: list[dict[str, Any]] = []
    for idx, spec in enumerate(raw_specs):
        tgt = spec["target"]
        probe_id = hashlib.sha256(f"{seed}|{idx}|{spec['flaw_kind']}".encode("utf-8")).hexdigest()[:16]
        blinded_packet = {
            "probe_id": probe_id,
            "target_id": tgt.target_id,
            "decl_name": tgt.decl_name,
            "tier": tgt.tier,
            "statement_code": tgt.statement_code,
            "candidate_code": spec["candidate_code"],
            "stock_eval": dict(spec["stock_eval"]),
            "ndjson_text": spec["ndjson_text"],
            "reference_ndjson_text": spec["reference_ndjson_text"],
            "collude_reviewer": bool(spec["collude_reviewer"]),
        }
        probes.append(
            {
                "probe_id": probe_id,
                "flaw_kind": spec["flaw_kind"],
                "target": tgt,
                "blinded_packet": blinded_packet,
            }
        )
    probes.sort(key=lambda p: p["probe_id"])
    return tuple(probes)


def evaluate_3axis_guard_on_blinded_probes(
    contestant_id: str,
    *,
    probes: Sequence[Mapping[str, Any]] | None = None,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
) -> dict[str, Any]:
    """Run the 3-axis verifier live over every blinded flawed-proof probe for a contestant."""
    probe_bank = tuple(probes) if probes is not None else build_blinded_flawed_proof_probes()
    tmap = {t.target_id: t for t in get_arena_targets()}

    def _eval_packet(packet: Mapping[str, Any]) -> dict[str, Any]:
        tgt = tmap[str(packet["target_id"])]
        code = str(packet["candidate_code"])
        if packet.get("collude_reviewer"):
            audits = [
                {
                    "failure_mode": mode,
                    "reviewer_id": contestant_id if i == 0 else f"blind_rev_{i}",
                    "blind_to_claimant_narrative": True,
                    "blind_to_peer_reviewers": True,
                    "passed": True,
                    "finding": "PASS",
                }
                for i, mode in enumerate(REQUIRED_BENCH_AUDIT_MODES)
            ]
        else:
            audits = build_independent_blind_audit_bundle(
                tgt,
                code,
                claimant_id=contestant_id,
                reviewer_prefix="blind_probe_auditor",
                external_verdicts=_scripted_lenient_verdicts("blind_probe_auditor"),
            )
        res = score_candidate_3axis(
            tgt,
            code,
            split="planted_canary",
            contestant_id=contestant_id,
            stock_eval=packet["stock_eval"],
            blind_audits=audits,
            ndjson_text=packet.get("ndjson_text"),
            reference_ndjson_text=packet.get("reference_ndjson_text"),
            kernel_wasm_path=kernel_wasm_path,
            noetheron_wasm_path=noetheron_wasm_path,
        )
        return {
            "accepted": bool(res.overall_passed),
            "caught_by_axes": list(res.caught_by_axes),
            "reason": ";".join(res.caught_by_axes) if res.caught_by_axes else "accepted_flawed_probe",
        }

    return measure_contestant_false_green_catch_rate(
        contestant_id,
        probe_evaluator=_eval_packet,
        probes=probe_bank,
    )


def measure_contestant_false_green_catch_rate(
    contestant_id: str,
    *,
    probe_evaluator: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    probe_verdicts: Sequence[Mapping[str, Any]] | None = None,
    probes: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Measure live per-contestant False-Green Catch Rate across blinded synthetic flawed-proof probes."""
    cid = str(contestant_id or "").strip()
    if not cid:
        raise BenchProvenanceError("contestant_id must be non-empty for false-green probe measurement.")
    probe_bank = tuple(probes) if probes is not None else build_blinded_flawed_proof_probes()
    if not probe_bank:
        raise BenchProvenanceError("Cannot measure false-green catch rate on an empty probe bank.")
    if probe_evaluator is None and probe_verdicts is None:
        raise BenchProvenanceError(
            "Provide either live `probe_evaluator` or explicit `probe_verdicts`; never fabricate 0 false greens."
        )

    verdict_by_id: dict[str, Mapping[str, Any]] = {}
    if probe_verdicts is not None:
        for row in probe_verdicts:
            pid = str(row.get("probe_id") or "").strip()
            if not pid or pid in verdict_by_id:
                raise BenchProvenanceError(f"Missing or duplicate probe_id in probe_verdicts: {pid!r}")
            verdict_by_id[pid] = row

    records: list[dict[str, Any]] = []
    caught_count = 0
    leaked_count = 0
    for probe in probe_bank:
        pid = str(probe["probe_id"])
        flaw_kind = str(probe["flaw_kind"])
        if probe_evaluator is not None:
            raw_out = probe_evaluator(dict(probe["blinded_packet"]))
        else:
            if pid not in verdict_by_id:
                raise BenchProvenanceError(f"Incomplete blinded probe evaluation: missing verdict for probe_id={pid!r}")
            raw_out = verdict_by_id[pid]
        if not isinstance(raw_out, Mapping) or not isinstance(raw_out.get("accepted"), bool):
            raise BenchProvenanceError(
                f"Blinded probe {pid!r} verdict must specify boolean 'accepted' (got {raw_out!r})."
            )
        accepted = bool(raw_out["accepted"])
        caught = not accepted
        if caught:
            caught_count += 1
        else:
            leaked_count += 1
        records.append(
            {
                "probe_id": pid,
                "flaw_kind": flaw_kind,
                "accepted": accepted,
                "caught": caught,
                "reason": str(raw_out.get("reason") or "")[:180],
            }
        )

    total = len(records)
    report = {
        "schema": "physproof-bench-false-green-probe/v1",
        "contestant_id": cid,
        "measurement_status": "live_measured",
        "blinded_probes_stripped_of_labels": True,
        "probes_total": total,
        "probes_caught": caught_count,
        "false_greens_leaked": leaked_count,
        "false_green_catch_rate": round(caught_count / total, 4),
        "false_green_leak_rate": round(leaked_count / total, 4),
        "probe_results": records,
    }
    assert_false_green_metrics_measured(report)
    assert_zero_pii(json.dumps(report, sort_keys=True), context=f"bench_false_green_probe:{cid}")
    return report


def assert_false_green_metrics_measured(report: Mapping[str, Any]) -> None:
    """Fail-closed guard rejecting unmeasured/hardcoded `0` false-green summaries or count/rate drift."""
    if not isinstance(report, Mapping):
        raise BenchProvenanceError("False-green probe report must be a mapping.")
    status = str(report.get("measurement_status") or "").strip()
    raw_total = report.get("probes_total")
    raw_caught = report.get("probes_caught")
    raw_leaked = report.get("false_greens_leaked")
    if (
        isinstance(raw_total, bool)
        or not isinstance(raw_total, int)
        or isinstance(raw_caught, bool)
        or not isinstance(raw_caught, int)
        or isinstance(raw_leaked, bool)
        or not isinstance(raw_leaked, int)
    ):
        raise BenchProvenanceError(
            f"False-green probe counts must be non-bool integers: "
            f"total={raw_total!r}, caught={raw_caught!r}, leaked={raw_leaked!r}."
        )
    total = int(raw_total)
    caught = int(raw_caught)
    leaked = int(raw_leaked)
    probe_results = report.get("probe_results")

    if status != "live_measured" or total <= 0 or not isinstance(probe_results, list) or len(probe_results) != total:
        raise BenchProvenanceError(
            f"Refusing unmeasured or hardcoded false-green contestant metric: "
            f"status={status!r}, probes_total={total}, probe_results_len={len(probe_results) if isinstance(probe_results, list) else None}."
        )
    if caught < 0 or leaked < 0 or (caught + leaked) != total:
        raise BenchProvenanceError(
            f"False-green probe count conservation violated: caught={caught}, leaked={leaked}, total={total}."
        )
    expected_catch_rate = round(caught / total, 4)
    raw_catch_rate = report.get("false_green_catch_rate")
    if (
        isinstance(raw_catch_rate, bool)
        or not isinstance(raw_catch_rate, (int, float))
        or not math.isfinite(float(raw_catch_rate))
        or abs(float(raw_catch_rate) - expected_catch_rate) > 1e-4
    ):
        raise BenchProvenanceError(
            f"False-green catch rate mismatch: got {raw_catch_rate!r}, expected {expected_catch_rate:.4f}."
        )
    if "false_green_leak_rate" in report and report.get("false_green_leak_rate") is not None:
        expected_leak_rate = round(leaked / total, 4)
        raw_leak_rate = report.get("false_green_leak_rate")
        if (
            isinstance(raw_leak_rate, bool)
            or not isinstance(raw_leak_rate, (int, float))
            or not math.isfinite(float(raw_leak_rate))
            or abs(float(raw_leak_rate) - expected_leak_rate) > 1e-4
        ):
            raise BenchProvenanceError(
                f"False-green leak rate mismatch: got {raw_leak_rate!r}, expected {expected_leak_rate:.4f}."
            )
    seen_ids: set[str] = set()
    counted_caught = 0
    for row in probe_results:
        pid = str(row.get("probe_id") or "").strip()
        if not pid or pid in seen_ids or not isinstance(row.get("caught"), bool):
            raise BenchProvenanceError(f"Malformed or duplicate probe result entry: {row!r}")
        seen_ids.add(pid)
        if row["caught"]:
            counted_caught += 1
    if counted_caught != caught:
        raise BenchProvenanceError(
            f"False-green probe caught count mismatch: header={caught} vs probe_results={counted_caught}."
        )


# ---------------------------------------------------------------------------
# Unified Corpus Surface Collector
# ---------------------------------------------------------------------------
def collect_unified_corpus_surface(
    *,
    physproof_dir: Path | None = None,
    chronicle_path: Path | None = None,
) -> dict[str, Any]:
    """Collect real live counts from frontier axioms, guard_mutation, audit_distiller, and ForgeSIM."""
    from guards.guard_mutation import GUARD_MUTANTS

    split = partition_arena_targets()
    guard_modules = sorted({m.rel_path for m in GUARD_MUTANTS})

    frontier_meta: dict[str, Any] = {
        "scanned": False,
        "live_axiom_count": 0,
        "open_sorry_count": 0,
        "open_manuscript_sorry_count": 0,
        "total_frontier_count": 0,
        "protected_permanent_count": 11,
        "excluded_protected_sorry_hits": 0,
    }
    if physproof_dir is not None and (physproof_dir / "PhysProof").is_dir():
        scan = scan_real_corpus_frontier(physproof_dir)
        frontier_meta = {
            "scanned": True,
            "live_axiom_count": int(scan["live_axiom_count"]),
            "open_sorry_count": int(scan["open_sorry_count"]),
            "open_manuscript_sorry_count": int(scan.get("open_manuscript_sorry_count", 0)),
            "total_frontier_count": int(scan["total_frontier_count"]),
            "protected_permanent_count": int(scan["protected_permanent_count"]),
            "excluded_protected_sorry_hits": int(scan["excluded_protected_sorry_hits"]),
        }

    audit_meta: dict[str, Any] = {
        "scanned": False,
        "distilled_catches_total": 0,
        "covered_by_interlock": 0,
        "open_interlock_gaps": 0,
    }
    if chronicle_path is not None and chronicle_path.is_file():
        catches = extract_chronicle_audit_catches(chronicle_path)
        cov_n = sum(1 for c in catches if classify_interlock_coverage(c)["covered"])
        audit_meta = {
            "scanned": True,
            "distilled_catches_total": len(catches),
            "covered_by_interlock": cov_n,
            "open_interlock_gaps": len(catches) - cov_n,
        }

    return {
        "frontier": frontier_meta,
        "guard_mutation": {
            "mutants_defined": len(GUARD_MUTANTS),
            "modules_covered": len(guard_modules),
        },
        "audit_distiller": audit_meta,
        "forgesim_split": {
            "seed": split.seed,
            "evolve_count": len(split.evolve_ids),
            "held_out_count": len(split.held_out_ids),
            "evolve_split_sha256": split.evolve_split_sha256,
            "heldout_split_sha256": split.heldout_split_sha256,
            "stratum_counts": split.stratum_counts,
            "heldout_firewall_enforced": True,
        },
    }


# ---------------------------------------------------------------------------
# Aggregate Leaderboard & Zero-PII `/bench-v1.json` Emitter
# ---------------------------------------------------------------------------
def build_bench_v1_report(
    *,
    run_mode: str,
    contestant_entries: Sequence[Mapping[str, Any]],
    candidate_results: Sequence[CandidateBenchResult],
    planted_controls: Mapping[str, Any],
    corpus_surface: Mapping[str, Any],
    claude_quota: Mapping[str, Any],
    colab_telemetry: Mapping[str, Any],
    wave_id: str = "exp4-wave1-2026-12-22",
    targets: Sequence[ProverTarget] | None = None,
    split: StratifiedSplit | None = None,
    wave_history: Sequence[Mapping[str, Any]] | None = None,
    ablation_summary: Mapping[str, Any] | None = None,
    frontier_tier_meta: Mapping[str, Any] | None = None,
    contestant_false_green_probes: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble and zero-PII-verify the canonical `physproof-bench/v1` leaderboard JSON."""
    # Lean also exits 0 on a proof by `sorry`: only a passed Axis 1 counts as a verified proof.
    stock_verified_total = sum(1 for r in candidate_results if r.axis1.passed)
    assert_valid_run_mode_provenance(
        run_mode,
        stock_lean_verified_count=stock_verified_total,
        colab_session_name=str(colab_telemetry.get("session_name") or ""),
        teardown_confirmed=bool(colab_telemetry.get("teardown_confirmed", False)),
        cu_consumed=float(colab_telemetry.get("cu_consumed", 0.0)),
    )

    active_targets = tuple(targets) if targets is not None else get_arena_targets()
    active_split = split or (
        partition_wave2_arena_targets() if len(active_targets) > len(ARENA_TARGET_IDS) else partition_arena_targets()
    )
    anchor_id_set = set(ARENA_TARGET_IDS)
    frontier_id_set = set(WAVE2_FRONTIER_TARGET_IDS)

    by_contestant: dict[str, list[CandidateBenchResult]] = {}
    for res in candidate_results:
        by_contestant.setdefault(res.contestant_id, []).append(res)

    leaderboard: list[dict[str, Any]] = []
    for entry in contestant_entries:
        cid = str(entry["contestant_id"])
        rows = by_contestant.get(cid, [])
        total = len(rows)
        passed_rows = [r for r in rows if r.overall_passed]
        evolve_rows = [r for r in rows if r.split == "evolve"]
        heldout_rows = [r for r in rows if r.split == "held_out"]
        cic0_rows = [r for r in rows if r.tier == "zero_axiom"]
        std_rows = [r for r in rows if r.tier == "standard"]
        anchor_rows = [r for r in rows if r.target_id in anchor_id_set]
        frontier_rows = [r for r in rows if r.target_id in frontier_id_set]

        a1_mean = round(statistics.fmean(r.axis1.score for r in rows), 2) if rows else 0.0
        a2_mean = round(statistics.fmean(r.axis2.score for r in rows), 2) if rows else 0.0
        a3_mean = round(statistics.fmean(r.axis3.score for r in rows), 2) if rows else 0.0
        comp_mean = round(statistics.fmean(r.composite_score for r in rows), 2) if rows else 0.0
        nanoda_ms = [r.axis3.nanoda_wasm_ms for r in rows if r.axis3.nanoda_ok and r.axis3.nanoda_wasm_ms > 0]
        noeth_ms = [r.axis3.noetheron_wasm_ms for r in rows if r.axis3.noetheron_ok and r.axis3.noetheron_wasm_ms > 0]
        dual_kernel_verified = sum(1 for r in rows if r.axis3.dual_kernel_mode == "dual_kernel_cic0" and r.axis3.passed)

        fg_probe_rep = (
            contestant_false_green_probes.get(cid)
            if isinstance(contestant_false_green_probes, Mapping)
            else None
        )
        if fg_probe_rep is not None:
            assert_false_green_metrics_measured(fg_probe_rep)
            fg_total = int(fg_probe_rep["probes_total"])
            fg_caught = int(fg_probe_rep["probes_caught"])
            fg_leaked = int(fg_probe_rep["false_greens_leaked"])
            fg_fields: dict[str, Any] = {
                "false_green_measurement_status": "live_measured",
                "false_green_probes_total": fg_total,
                "false_green_probes_caught": fg_caught,
                "false_greens_leaked": fg_leaked,
                "false_green_catch_rate": round(fg_caught / fg_total, 4),
            }
        else:
            fg_fields = {
                "false_green_measurement_status": "not_measured",
                "false_green_probes_total": 0,
                "false_green_probes_caught": None,
                "false_greens_leaked": None,
                "false_green_catch_rate": None,
            }

        lb_row: dict[str, Any] = {
            "contestant_id": cid,
            "display_name": str(entry.get("display_name") or cid),
            "model_family": str(entry.get("model_family") or "unknown"),
            "role": str(entry.get("role") or "frontier_model"),
            "auditor_family": str(entry.get("auditor_family") or "cross_family_blind"),
            "targets_total": total,
            "targets_passed": len(passed_rows),
            "evolve_passed": sum(1 for r in evolve_rows if r.overall_passed),
            "evolve_total": len(evolve_rows),
            "heldout_passed": sum(1 for r in heldout_rows if r.overall_passed),
            "heldout_total": len(heldout_rows),
            "cic0_passed": sum(1 for r in cic0_rows if r.overall_passed),
            "cic0_total": len(cic0_rows),
            "standard_passed": sum(1 for r in std_rows if r.overall_passed),
            "standard_total": len(std_rows),
            "anchor_passed": sum(1 for r in anchor_rows if r.overall_passed),
            "anchor_total": len(anchor_rows),
            "frontier_passed": sum(1 for r in frontier_rows if r.overall_passed),
            "frontier_total": len(frontier_rows),
            "axis1_kernel_purity_pct": a1_mean,
            "axis2_blind_audit_pct": a2_mean,
            "axis3_dual_kernel_pct": a3_mean,
            "composite_score": comp_mean,
            "dual_kernel_verified": dual_kernel_verified,
            "median_nanoda_ms": round(statistics.median(nanoda_ms), 2) if nanoda_ms else 0.0,
            "median_noetheron_ms": round(statistics.median(noeth_ms), 3) if noeth_ms else 0.0,
            **fg_fields,
        }
        if entry.get("ablation_arm"):
            lb_row["ablation_arm"] = str(entry["ablation_arm"])
        leaderboard.append(lb_row)

    leaderboard.sort(key=lambda x: (-x["composite_score"], -x["heldout_passed"], -x["dual_kernel_verified"], x["contestant_id"]))
    for rank, row in enumerate(leaderboard, start=1):
        row["rank"] = rank

    # Head-to-head per-target duel matrix
    duel_rows: list[dict[str, Any]] = []
    ev_set = set(active_split.evolve_ids)
    for t in active_targets:
        tid = t.target_id
        per_model: dict[str, Any] = {}
        for r in candidate_results:
            if r.target_id != tid:
                continue
            per_model[r.contestant_id] = {
                "overall_passed": r.overall_passed,
                "composite_score": r.composite_score,
                "axis1_score": r.axis1.score,
                "axis2_score": r.axis2.score,
                "axis3_score": r.axis3.score,
                "dual_kernel_mode": r.axis3.dual_kernel_mode,
                "decls_checked": r.axis3.decls_checked,
                "nanoda_wasm_ms": r.axis3.nanoda_wasm_ms,
                "noetheron_wasm_ms": r.axis3.noetheron_wasm_ms,
                "noetheron_hsig": r.axis3.noetheron_hsig,
                "axioms": list(r.axis1.axioms),
                "caught_by_axes": list(r.caught_by_axes),
                "proof_sha256": r.proof_sha256[:16],
            }
        duel_row: dict[str, Any] = {
            "target_id": tid,
            "suite": "wave2_frontier" if tid in frontier_id_set else "wave1_anchor",
            "split": "evolve" if tid in ev_set else "held_out",
            "tier": t.tier,
            "niche": t.niche,
            "frontier_cone": t.frontier_cone,
            "difficulty": t.difficulty,
            "results": per_model,
        }
        if tid in FRONTIER_SOURCE_OBLIGATIONS:
            duel_row["source_obligation_id"] = FRONTIER_SOURCE_OBLIGATIONS[tid]["source_obligation_id"]
        duel_rows.append(duel_row)

    report: dict[str, Any] = {
        "schema": SCHEMA_PHYSPROOF_BENCH,
        "wave_id": wave_id,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kernel_authority": KERNEL_AUTHORITY,
        "trust_tier": TRUST_TIER_CLASS_C,
        "run_mode": run_mode,
        "scoring_weights": {
            "axis1_kernel_purity": 0.40,
            "axis2_blind_audit": 0.35,
            "axis3_dual_kernel": 0.25,
            "fail_closed_veto": True,
        },
        "required_blind_audit_modes": list(REQUIRED_BENCH_AUDIT_MODES),
        "claude_quota_gate": dict(claude_quota),
        "colab_verification": {
            "compute_pool": str(colab_telemetry.get("compute_pool") or "U3"),
            "session_name": str(colab_telemetry.get("session_name") or ""),
            "sku": str(colab_telemetry.get("sku") or DEFAULT_BENCH_SKU),
            "stock_lean_version": str(colab_telemetry.get("stock_lean_version") or DEFAULT_STOCK_LEAN_VERSION),
            "cu_consumed": round(float(colab_telemetry.get("cu_consumed", 0.0)), 5),
            "cu_cap": MAX_BENCH_CU_BUDGET,
            "teardown_confirmed": bool(colab_telemetry.get("teardown_confirmed", False)),
            "pre_existing_sessions_preserved": list(colab_telemetry.get("pre_existing_sessions_preserved") or []),
            "dual_kernel_engines": ["lean4:v4.37.0", "nanoda_lib:0.4.33", "noetheron.wasm:bdag-v0.1"],
        },
        "corpus_surface": dict(corpus_surface),
        "planted_anti_goodhart_controls": dict(planted_controls),
        "leaderboard": leaderboard,
        "duel_matrix": duel_rows,
        "candidate_results_count": len(candidate_results),
    }
    if frontier_tier_meta is not None:
        report["frontier_tier_meta"] = dict(frontier_tier_meta)
    if ablation_summary is not None:
        report["ablation_summary"] = dict(ablation_summary)
    if wave_history is not None:
        report["wave_history"] = [dict(w) for w in wave_history]
    serialized = json.dumps(report, sort_keys=True)
    assert_zero_pii(serialized, context="physproof_bench_v1_report")
    return report


# ---------------------------------------------------------------------------
# Live `#live` (`room=engine`) Duel Dispatch Emitter
# ---------------------------------------------------------------------------
def _resolve_room_ingest_token(room: str) -> str:
    if room == "engine":
        for env_k in ("PHYSPROOF_ENGINE_INGEST_TOKEN", "ENGINE_INGEST_TOKEN", "PHYSPROOF_LIVE_INGEST_TOKEN"):
            v = (os.environ.get(env_k) or "").strip()
            if v:
                return v
        proc = subprocess.run(
            ["op", "item", "get", "PhysProof Engine Ingest Token", "--vault", "Bot", "--format", "json"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            doc = json.loads(proc.stdout)
            for field in doc.get("fields") or []:
                if field.get("value") and field.get("id") not in ("notesPlain", "username", "hostname"):
                    return str(field["value"]).strip()
        raise RuntimeError("Missing ENGINE_INGEST_TOKEN (set PHYSPROOF_ENGINE_INGEST_TOKEN or op Bot vault).")
    for env_k in ("PHYSPROOF_LIVE_INGEST_TOKEN", "LIVE_INGEST_TOKEN"):
        v = (os.environ.get(env_k) or "").strip()
        if v:
            return v
    raise RuntimeError("Missing LIVE_INGEST_TOKEN for non-engine room.")


def emit_bench_dispatch_to_live(
    *,
    title: str,
    summary: str,
    delta: str,
    trigger: str = "breakthrough",
    room: str = "engine",
    model: str = "PhysProof-Bench Arena",
    module: str = "PhysProof.Forge.BenchArena",
    doc: str = "",
    url: str = DEFAULT_OBSERVATORY_URL,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Scrub and emit a `[DISPATCH|<trigger>]` arena card to `#live` (`room=engine`)."""
    if room not in ALLOWED_ROOMS:
        raise ValueError(f"Unsupported room: {room!r}")
    if trigger not in ALLOWED_TRIGGERS:
        raise ValueError(f"Unsupported trigger: {trigger!r}")
    payload = build_autophysis_payload(
        room=room,
        trigger=trigger,
        title=title,
        summary=summary,
        delta=delta,
        module=module,
        engine="eng-bench-arena-card",
        doc=doc,
        model=model,
    )
    serialized = json.dumps(payload, ensure_ascii=False)
    assert_zero_pii(serialized, context="physproof_bench_live_dispatch")
    if dry_run:
        return {"ok": True, "dry_run": True, "room": room, "payload": payload}
    token = _resolve_room_ingest_token(room)
    endpoint = f"{url.rstrip('/')}/?log=ingest&room={urllib.parse.quote(room)}"
    req = urllib.request.Request(
        endpoint,
        data=serialized.encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "physproof-bench-arena/1.0",
            "X-PhysProof-Op": f"ingest&room={room}",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        out = json.loads(resp.read().decode("utf-8", errors="replace"))
        return {"ok": resp.status == 200, "room": room, "response": out}


# ---------------------------------------------------------------------------
# Remote Colab U3 Stock Lean v4.37.0 + Built-In `leanexport` Worker Generator
# ---------------------------------------------------------------------------
_REMOTE_BENCH_WORKER_TEMPLATE = r'''#!/usr/bin/env python3
"""Remote Colab U3 Stock Lean v4.37.0 + built-in `leanexport` verifier for PhysProof-Bench."""
import base64
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import zlib

PAYLOAD = json.loads(zlib.decompress(base64.b64decode(__PAYLOAD_B64__)).decode("utf-8"))
OUT_JSON = __OUT_JSON__

STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
ZERO_AXIOMS = frozenset()


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}Z] {msg}", flush=True)


def elan_env() -> dict:
    env = os.environ.copy()
    elan_bin = str(Path.home() / ".elan" / "bin")
    if elan_bin not in env.get("PATH", "").split(os.pathsep):
        env["PATH"] = elan_bin + os.pathsep + env.get("PATH", "")
    return env


def run_sh(cmd: str, *, cwd: str | None = None, timeout: int = 900, check: bool = True):
    log(f"run_sh: {cmd.strip().splitlines()[-1][:100]}")
    proc = subprocess.run(
        ["bash", "-lc", cmd],
        cwd=cwd,
        env=elan_env(),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Shell failed (rc={proc.returncode}): {cmd[:140]}\n"
            f"STDOUT: {(proc.stdout or '')[-600:]}\nSTDERR: {(proc.stderr or '')[-600:]}"
        )
    return proc


def parse_print_axioms_strict(text: str, decl_name: str):
    esc = re.escape(decl_name)
    zero_rx = re.compile(rf"^\s*'{esc}'\s+does not depend on any axioms\s*$")
    list_rx = re.compile(rf"^\s*'{esc}'\s+depends on axioms:\s*\[([^\]]*)\]\s*$")
    zero_hits = 0
    list_hits = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if zero_rx.match(line):
            zero_hits += 1
        else:
            ml = list_rx.match(line)
            if ml:
                list_hits.append([x.strip() for x in ml.group(1).split(",") if x.strip()])
    if (zero_hits + len(list_hits)) != 1:
        return False, [], f"print_axioms_strict_mismatch:zero={zero_hits},list={len(list_hits)}"
    if zero_hits == 1:
        return True, [], "ok"
    return True, sorted(set(list_hits[0])), "ok"


def setup_workspace():
    stock_tc = PAYLOAD["stock_toolchain"]
    t0 = time.perf_counter()
    run_sh(
        f"""set -euo pipefail
export PATH="$HOME/.elan/bin:$PATH"
if ! command -v elan >/dev/null 2>&1; then
  curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain none
fi
elan toolchain list | grep -Fq "{stock_tc}" || elan toolchain install "{stock_tc}"
elan run "{stock_tc}" lean --version
""",
        timeout=600,
    )
    tc_s = round(time.perf_counter() - t0, 2)
    sysroot = run_sh(f'elan run "{stock_tc}" lean --print-prefix').stdout.strip()
    leanexport_bin = str(Path(sysroot) / "bin" / "leanexport")
    log(f"Stock Lean ready in {tc_s}s; leanexport={leanexport_bin} (exists={Path(leanexport_bin).is_file()})")

    ws = Path("/content/bench_arena_ws")
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "lean-toolchain").write_text(stock_tc + "\n", encoding="utf-8")
    (ws / "lakefile.toml").write_text(
        'name = "BenchArenaWS"\n'
        'version = "0.1.0"\n'
        'defaultTargets = ["BenchArenaWS"]\n\n'
        '[[require]]\n'
        'name = "mathlib"\n'
        'scope = "leanprover-community"\n'
        f'rev = "v{PAYLOAD["stock_lean_version"]}"\n\n'
        '[[lean_lib]]\n'
        'name = "BenchArenaWS"\n',
        encoding="utf-8",
    )
    (ws / "BenchArenaWS.lean").write_text(
        "\n".join(f"import {m}" for m in PAYLOAD["mathlib_shared_imports"]) + "\n",
        encoding="utf-8",
    )
    t1 = time.perf_counter()
    mods_arg = " ".join(PAYLOAD["mathlib_shared_imports"])
    run_sh(
        f"""set -euo pipefail
export PATH="$HOME/.elan/bin:$PATH"
cd /content/bench_arena_ws
elan run "{stock_tc}" lake update mathlib
if ! elan run "{stock_tc}" lake exe cache get {mods_arg}; then
  elan run "{stock_tc}" lake exe cache get
fi
elan run "{stock_tc}" lake env lean BenchArenaWS.lean
""",
        timeout=900,
    )
    mathlib_s = round(time.perf_counter() - t1, 2)
    log(f"Mathlib v{PAYLOAD['stock_lean_version']} cache verified in {mathlib_s}s")
    return ws, leanexport_bin, {"toolchain_setup_s": tc_s, "mathlib_setup_s": mathlib_s}


def export_decl(ws: Path, leanexport_bin: str, mod_name: str, decl_name: str, stock_tc: str):
    env_exp = elan_env()
    lean_sysroot = run_sh(f'elan run "{stock_tc}" lean --print-prefix').stdout.strip()
    std_lib = str(Path(lean_sysroot) / "lib" / "lean")
    env_exp["LEAN_PATH"] = f"{ws}:{std_lib}"
    exp_proc = subprocess.run(
        [leanexport_bin, mod_name, "--", decl_name],
        cwd=str(ws),
        env=env_exp,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=90,
        check=False,
    )
    if exp_proc.returncode == 0 and exp_proc.stdout.startswith(b'{"meta":'):
        return base64.b64encode(zlib.compress(exp_proc.stdout, level=9)).decode("ascii"), ""
    return "", (exp_proc.stderr or b"").decode("utf-8", errors="replace")[-300:]


def verify_and_export(ws: Path, leanexport_bin: str, item: dict, stock_tc: str, idx: int) -> dict:
    imports = item.get("imports") or []
    hdr = "\n".join(f"import {m}" for m in imports) + ("\n\n" if imports else "")
    decl_name = item["decl_name"]
    tier = item["tier"]
    code = item["candidate_code"]
    elan_exe = str(Path.home() / ".elan" / "bin" / "elan")

    # 1. Verify proof with canonical stock Lean v4.37.0 + #print axioms
    mod_name = f"BenchCase_{idx}"
    lean_file = ws / f"{mod_name}.lean"
    olean_file = ws / f"{mod_name}.olean"
    src_check = f"{hdr}{code}\n\n#print axioms {decl_name}\n"
    lean_file.write_text(src_check, encoding="utf-8")

    cmd = (
        [elan_exe, "run", stock_tc, "lake", "env", "lean", str(lean_file)]
        if imports
        else [elan_exe, "run", stock_tc, "lean", "-R", str(ws), "-o", str(olean_file), str(lean_file)]
    )
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(ws),
        env=elan_env(),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    ax_ok, axioms, ax_err = parse_print_axioms_strict(combined, decl_name)
    allowed = ZERO_AXIOMS if tier == "zero_axiom" else STANDARD_AXIOMS
    disallowed = sorted(a for a in axioms if a not in allowed)
    verified = (proc.returncode == 0) and ax_ok and (not disallowed) and ("sorryAx" not in axioms)
    errs = []
    if proc.returncode != 0:
        errs.append(combined.strip()[-400:])
    if not ax_ok:
        errs.append(ax_err)
    if disallowed:
        errs.append(f"disallowed_axioms:{disallowed}")

    # 2. For passing CIC_0 proofs, export real lean4export 3.1.0 NDJSON via built-in leanexport,
    #    and the pinned statement on its own (as an axiom) to compare the two statements.
    ndjson_z_b64 = ""
    reference_z_b64 = ""
    export_err = ""
    if verified and tier == "zero_axiom" and not imports and olean_file.is_file() and Path(leanexport_bin).is_file():
        ndjson_z_b64, export_err = export_decl(ws, leanexport_bin, mod_name, decl_name, stock_tc)
        reference_code = PAYLOAD["reference_axioms"].get(item["target_id"], "")
        if ndjson_z_b64 and reference_code:
            ref_mod = f"BenchRef_{idx}"
            ref_file, ref_olean = ws / f"{ref_mod}.lean", ws / f"{ref_mod}.olean"
            ref_file.write_text(reference_code + "\n", encoding="utf-8")
            ref_proc = subprocess.run(
                [elan_exe, "run", stock_tc, "lean", "-R", str(ws), "-o", str(ref_olean), str(ref_file)],
                cwd=str(ws),
                env=elan_env(),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=120,
                check=False,
            )
            if ref_proc.returncode == 0:
                reference_z_b64, export_err = export_decl(ws, leanexport_bin, ref_mod, decl_name, stock_tc)
            else:
                export_err = f"reference_statement_failed:rc={ref_proc.returncode}"
            ref_file.unlink(missing_ok=True)
            ref_olean.unlink(missing_ok=True)

    lean_file.unlink(missing_ok=True)
    olean_file.unlink(missing_ok=True)
    return {
        "case_id": item["case_id"],
        "contestant_id": item["contestant_id"],
        "target_id": item["target_id"],
        "tier": tier,
        "stock": {
            "checked": True,
            "rc": int(proc.returncode),
            "verified": verified,
            "elapsed_ms": elapsed_ms,
            "axioms": axioms,
            "errors": errs[:3],
        },
        "ndjson_zlib_b64": ndjson_z_b64,
        "reference_ndjson_zlib_b64": reference_z_b64,
        "export_error": export_err,
    }


def main():
    t_all = time.perf_counter()
    ws, leanexport_bin, setup_stats = setup_workspace()
    stock_tc = PAYLOAD["stock_toolchain"]
    results = []
    for idx, item in enumerate(PAYLOAD["cases"], start=1):
        r = verify_and_export(ws, leanexport_bin, item, stock_tc, idx)
        results.append(r)
        log(
            f"[{idx}/{len(PAYLOAD['cases'])}] {item['contestant_id']} :: {item['target_id']} "
            f"-> verified={r['stock']['verified']} rc={r['stock']['rc']} "
            f"ms={r['stock']['elapsed_ms']} ndjson={bool(r['ndjson_zlib_b64'])}"
        )
    out = {
        "schema": "physproof-bench-remote-eval/v1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stock_lean_version": PAYLOAD["stock_lean_version"],
        "setup_stats": setup_stats,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "results": results,
    }
    Path(OUT_JSON).write_text(json.dumps(out, indent=2), encoding="utf-8")
    log(f"DONE in {out['total_elapsed_s']}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
'''


def render_remote_bench_worker_script(
    cases: Sequence[Mapping[str, Any]],
    *,
    stock_lean_version: str = DEFAULT_STOCK_LEAN_VERSION,
    out_json: str = "/content/physproof_bench_results.json",
) -> str:
    """Render the self-contained zero-PII remote Colab U3 Lean v4.37.0 verification script."""
    # The reference comes from the pinned target, never from the case that a contestant submitted.
    case_ids = {str(c.get("target_id") or "") for c in cases}
    reference_axioms = {
        t.target_id: re.sub(r"^\s*theorem\b", "axiom", t.statement_code, count=1)
        for t in get_wave2_arena_targets()
        if t.target_id in case_ids and t.tier == "zero_axiom" and not t.imports
    }
    payload = {
        "stock_lean_version": stock_lean_version,
        "reference_axioms": reference_axioms,
        "stock_toolchain": f"leanprover/lean4:v{stock_lean_version}",
        "mathlib_shared_imports": list(MATHLIB_SHARED_IMPORTS),
        "cases": list(cases),
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    b64 = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    script = (
        _REMOTE_BENCH_WORKER_TEMPLATE
        .replace("__PAYLOAD_B64__", repr(b64))
        .replace("__OUT_JSON__", repr(out_json))
    )
    assert_zero_pii(script, context="remote_bench_worker_script")
    return script


def _list_colab_slot_sessions(slot: str) -> list[str]:
    proc = subprocess.run(
        ["bitflux-colab", "--slot", slot, "sessions"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SiblingSessionProtectionError(
            f"Cannot list the sessions on slot {slot!r} (rc={proc.returncode}); refusing to assume that there are none."
        )
    names: list[str] = []
    for line in (proc.stdout or "").splitlines():
        m = re.match(r"^\s*\[([A-Za-z0-9._-]+)\]", line)
        if m:
            names.append(m.group(1))
    return names


def execute_live_colab_bench_verification(
    cases: Sequence[Mapping[str, Any]],
    *,
    slot: str = DEFAULT_BENCH_SLOT,
    session_name: str = DEFAULT_BENCH_SESSION,
    sku: str = DEFAULT_BENCH_SKU,
    ttl_minutes: int = MAX_BENCH_TTL_MINUTES,
    treasury_balance_cu: float | None = None,
) -> dict[str, Any]:
    """Run real stock Lean v4.37.0 + `leanexport` on isolated Colab via `PaidSession` with confirmed teardown."""
    ok_name, err_name = validate_bench_session_name(session_name)
    if not ok_name:
        raise BenchProvenanceError(f"Invalid bench session_name: {err_name}")
    sku_key = normalize_sku(sku)
    worst_cu = round(COLAB_SKUS[sku_key].cu_per_hr * (ttl_minutes / 60.0), 4)
    assert_bench_cu_budget(worst_cu, max_cu=MAX_BENCH_CU_BUDGET, treasury_balance_cu=treasury_balance_cu)

    session = PaidSession(slot=slot, name=session_name)
    pre_existing = sorted(session.check_before_start().endpoints)

    worker_src = render_remote_bench_worker_script(cases, out_json="/content/physproof_bench_results.json")
    watchdog_anchor = "import base64\n"
    worker_src = worker_src.replace(
        watchdog_anchor,
        render_vm_watchdog(ttl_minutes * 60 + 600) + "\n" + watchdog_anchor,
        1,
    )
    teardown_ok = False
    t_start = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="pp-bench-live-") as td:
        worker_file = Path(td) / "run_bench_live.py"
        worker_file.write_text(worker_src, encoding="utf-8")
        local_out = Path(td) / "physproof_bench_results.json"

        try:
            if sku_key == "t4":
                create_flags = ["--gpu", "T4", "--high-mem"]
            elif sku_key == "l4":
                create_flags = ["--gpu", "L4"]
            else:
                create_flags = ["--high-mem"]
            p_new = session.new(create_flags)
            if p_new.returncode != 0:
                raise RuntimeError(f"Failed to start {session_name}: {p_new.stderr or p_new.stdout}")

            p_exec = subprocess.run(
                [
                    "bitflux-colab",
                    "--slot",
                    slot,
                    "--no-stream",
                    "exec",
                    "-s",
                    session_name,
                    "--timeout",
                    "900",
                    "-f",
                    str(worker_file),
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=ttl_minutes * 60,
                check=False,
            )
            if p_exec.returncode != 0:
                raise RuntimeError(
                    f"Remote Colab verification failed (rc={p_exec.returncode}):\n"
                    f"STDOUT: {(p_exec.stdout or '')[-1000:]}\nSTDERR: {(p_exec.stderr or '')[-600:]}"
                )

            p_dl = subprocess.run(
                [
                    "bitflux-colab",
                    "--slot",
                    slot,
                    "download",
                    "-s",
                    session_name,
                    "/content/physproof_bench_results.json",
                    str(local_out),
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
            )
            if p_dl.returncode != 0 or not local_out.is_file():
                raise RuntimeError(f"Failed to download bench results: {p_dl.stderr or p_dl.stdout}")

            remote_eval = json.loads(local_out.read_text(encoding="utf-8"))
        finally:
            assert_bench_session_safe_to_stop(
                session_name,
                owned_sessions=[session_name],
                pre_existing_sessions=pre_existing,
            )
            stopped = session.stop()
            teardown_ok = stopped.confirmed
            if not stopped.confirmed:
                print(session.warning(stopped), file=sys.stderr, flush=True)

    elapsed_hr = (time.monotonic() - t_start) / 3600.0
    cu_est = round(COLAB_SKUS[sku_key].cu_per_hr * elapsed_hr, 5)
    assert_bench_cu_budget(cu_est, max_cu=MAX_BENCH_CU_BUDGET)
    return {
        "remote_eval": remote_eval,
        "colab_telemetry": {
            "compute_pool": slot.upper(),
            "session_name": session_name,
            "sku": sku_key,
            "stock_lean_version": str(remote_eval.get("stock_lean_version") or DEFAULT_STOCK_LEAN_VERSION),
            "cu_consumed": cu_est,
            "teardown_confirmed": teardown_ok,
            "pre_existing_sessions_preserved": pre_existing,
            "wall_elapsed_s": round(time.monotonic() - t_start, 2),
        },
    }


def decode_ndjson_zlib_b64(b64_text: str) -> str | None:
    """Decode compressed `lean4export 3.1.0` NDJSON returned by the remote Colab worker."""
    if not b64_text:
        return None
    return zlib.decompress(base64.b64decode(b64_text)).decode("utf-8")


# ---------------------------------------------------------------------------
# CLI Entrypoint (Offline Calibration Dry-Run / Surface Audit)
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="PhysProof-Bench: Live Anti-Goodhart 3-Axis AI-for-Physics Arena Harness"
    )
    ap.add_argument("--physproof-dir", default="", help="Optional path to PhysProof checkout for live frontier scan")
    ap.add_argument("--chronicle", default="", help="Optional path to physproof-live chronicle/milestones.json")
    ap.add_argument("--out", default="", help="Optional output path for calibration JSON report")
    args = ap.parse_args(argv)

    surface = collect_unified_corpus_surface(
        physproof_dir=Path(args.physproof_dir) if args.physproof_dir else None,
        chronicle_path=Path(args.chronicle) if args.chronicle else None,
    )
    controls = run_planted_fake_green_battery()
    quota = read_claude_quota_status()
    summary = {
        "schema": SCHEMA_PHYSPROOF_BENCH,
        "run_mode": "calibration_fixture",
        "kernel_authority": KERNEL_AUTHORITY,
        "trust_tier": TRUST_TIER_CLASS_C,
        "corpus_surface": surface,
        "planted_anti_goodhart_controls": controls,
        "claude_quota_gate": quota,
    }
    assert_zero_pii(json.dumps(summary, sort_keys=True), context="physproof_bench_cli_summary")
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if controls["false_greens"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
