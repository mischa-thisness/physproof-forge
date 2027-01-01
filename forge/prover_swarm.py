#!/usr/bin/env python3
"""Zero-Trust Off-Kernel Lean 4 Prover Swarm (`forge.prover_swarm`).

Layer 6.5 (`physproof-forge`) Zone-1 untrusted neural-symbolic prover orchestrator:
  - Combines an open-weights Lean 4 neural prover running on Google Colab `U1` GPU
    (`bf16`, `G4 -> H100 -> L4` failover) with persistent shared-environment
    `vjeux/slean:v4.37.0-slean.1.7.0` `slean repl` probing (`~35 ms/seed`),
    Round-2 error-guided repair, deterministic tactic baseline ablation, and
    MAP-Elites niche archiving across 24 mathematical-physics targets
    (14 Stratum-0 `CIC_0` 0-axiom targets + 10 Mathlib-backed targets).
  - Strictly ZERO kernel authority (`KERNEL_AUTHORITY == 0`), autonomous remote
    execution disabled by default (`AUTONOMOUS_PROVER_DEFAULT_ENABLED == False`),
    requiring explicit `--execute --arm-prover-swarm` flags.
  - Enforces fail-closed anti-Goodhart firewalls before and after probing:
      1. `assert_statement_pin_preserved`: rejects ANY theorem signature/hypothesis tamper;
      2. `assert_no_forbidden_tactics`: rejects `sorry`, `admit`, `axiom`, `native_decide`,
         `prelude`, `set_option`, `unsafe`, `implemented_by`, `extern`;
      3. `assert_stock_lean_verified_for_promotion`: blocks `slean`-only promotion without
         independent canonical stock `leanprover/lean4:v4.37.0` `rc == 0` AND matching
         `axiom_tier` (`zero_axiom` -> `[]`, `standard` -> `<= {propext, Classical.choice, Quot.sound}`);
      4. `assert_prover_session_safe_to_stop`: sibling-lock protection preserving all
         pre-existing Colab sessions (e.g. `m-hm-example-0000000000000`) + boot-time
         `<= 85 min` POSIX TTL dead-man self-kill watchdog.
  - Pure Python >= 3.10 standard library ONLY (zero third-party dependencies in repo;
    PyTorch/transformers run strictly inside the generated remote Colab worker script).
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
import statistics
import subprocess
import sys
import tempfile
import time
import zlib
from typing import Any, Callable, Iterable, Sequence

from campaigns.colab_runner import (
    COLAB_SKUS,
    PROTECTED_SIBLING_PREFIXES,
    PROTECTED_SIBLING_SESSIONS,
    SESSION_NAME_RE,
    SiblingSessionProtectionError,
    normalize_sku,
)
from campaigns.fleet_arbiter import reserve_floor_violations
from campaigns.overnight_sidecar import probe_tri_ultra_slots_from_bitflux
from campaigns.paid_session import NotSafeToStartError, PaidSession, exit_on_sigterm
from forge.autophysis_stream import build_autophysis_payload, emit_autophysis_event
from forge.sim_ledger import (
    SimLedger,
    StratifiedSplit,
    partition_evolve_heldout,
)
from forge.slean_repl_prober import (
    DEFAULT_LEAN_VERSION,
    STANDARD_AXIOMS,
    ZERO_AXIOMS,
    resolve_slean_toolchain,
    resolve_stock_lean_version,
)
from guards.model_policy import (
    DEFAULT_PHYSPROOF_MODEL,
    CanonicalModelSpec,
    ModelPolicyViolationError,
    assert_physproof_model_allowed,
)
from guards.pple_receipt import (
    PpleCell,
    PpleEpisode,
    assert_zero_pii,
    encode_pple_v1_index,
    validate_pple_v1_index_bytes,
)

# ---------------------------------------------------------------------------
# Non-Negotiable Zero-Trust & Governance Constants
# ---------------------------------------------------------------------------
KERNEL_AUTHORITY: int = 0
AUTONOMOUS_PROVER_DEFAULT_ENABLED: bool = False
TRUST_CLASS: str = "C_off_kernel_prover_swarm"
SCHEMA_PROVER_SWARM_RECEIPT: str = "physproof-forge-prover-swarm-receipt/v1"

DEFAULT_STOCK_LEAN_VERSION: str = DEFAULT_LEAN_VERSION  # "4.37.0"
DEFAULT_SLEAN_TOOLCHAIN: str = "vjeux/slean:v4.37.0-slean.1.7.0"
SLEAN_RELEASE_BASE: str = "https://github.com/vjeux/slean/releases/download"

PROVER_SESSION_PREFIX: str = "exp-prover-"
DEFAULT_PROVER_SESSION_NAME: str = "exp-prover-swarm-u1"
DEFAULT_PROVER_SLOT: str = "u1"
MAX_PROVER_CU_BUDGET: float = 25.0
MAX_PROVER_TTL_MINUTES: int = 85
MIN_PROVER_TREASURY_FLOOR_CU: float = 3500.0

PROVER_SKU_FALLBACK_CHAIN: tuple[str, ...] = ("g4", "h100", "l4")
_SKU_TO_COLAB_FLAG: dict[str, tuple[str, ...]] = {
    "g4": ("--gpu", "G4"),
    "h100": ("--gpu", "H100"),
    "l4": ("--gpu", "L4"),
}
_TRANSIENT_503_RE = re.compile(
    r"503|service\s+unavailable|capacity|no\s+backend|quota|cannot\s+assign|unavailable",
    re.IGNORECASE,
)

# Constitutional Model Policy (`M#11633`): quarantine legacy 7B open-weights provers.
SUB_NEON_OPEN_WEIGHTS_DISABLED: bool = True
ACTIVE_PROVER_POLICY_MODEL: str = DEFAULT_PHYSPROOF_MODEL
ALLOWED_PROVER_MODELS: tuple[str, ...] = (
    "Gemini Neon (High)",
    "Gemini Neon (XHigh)",
    "Orchestrator (Neon)",
)
MAX_INTERLOCK_REJECTIONS: int = 2
MAX_PROOF_LOC_RATIO: float = 15.0

# Legacy 7B HF chain quarantined behind `SUB_NEON_OPEN_WEIGHTS_DISABLED = True`
# (offline historical reference only; active execution requires >= Gemini Neon).
MODEL_CANDIDATE_CHAIN: tuple[str, ...] = (
    "deepseek-ai/DeepSeek-Prover-V2-7B",
    "Goedel-LM/Goedel-Prover-SFT",
    "AI-MO/Kimina-Prover-Preview-Distill-7B",
    "deepseek-ai/DeepSeek-Prover-V1.5-RL",
    "Qwen/Qwen2.5-Coder-7B-Instruct",
)

# ---------------------------------------------------------------------------
# Table-4 Modular Separation (`arXiv:2611.18856v2` Col 1..4)
# ---------------------------------------------------------------------------
TABLE4_COL1_REUSABLE_CORE: tuple[str, ...] = (
    "forge.slean_repl_prober.SleanReplSession",
    "forge.prover_swarm.assert_statement_pin_preserved",
    "forge.prover_swarm.assert_no_forbidden_tactics",
    "forge.prover_swarm.assert_stock_lean_verified_for_promotion",
)


@dataclass(frozen=True)
class Table4BudgetConfig:
    """Table-4 Col 2 (`reused_with_adaptation`): step, sampling, stock Lean timeout, and interlock budgets."""

    k_round1: int = 8
    k_round2: int = 8
    stock_timeout_s: float = 180.0
    max_cu_budget: float = MAX_PROVER_CU_BUDGET
    max_ttl_minutes: int = MAX_PROVER_TTL_MINUTES
    max_interlock_rejections: int = MAX_INTERLOCK_REJECTIONS
    max_proof_loc_ratio: float = MAX_PROOF_LOC_RATIO


@dataclass(frozen=True)
class Table4TierRules:
    """Table-4 Col 3 (`inherited_and_extended`): tier-specific axiom and tactic rules."""

    tier: str
    allowed_axioms: frozenset[str]
    required_imports: tuple[str, ...]
    preferred_tactics: tuple[str, ...]
    forbids_classical_tactics: bool


@dataclass(frozen=True)
class Table4ModelAdapter:
    """Table-4 Col 4 (`setting_dependent_adapter`): model-specific output & fence parser."""

    policy_model: str
    strip_markdown_fences: bool = True
    fallback_body_extraction: bool = True


@dataclass(frozen=True)
class EpistemicInterlockVerdict:
    """Bounded P5 -> P8 quality interlock result (post-slean rc==0, pre-stock-Lean)."""

    target_id: str
    passed: bool
    should_retry_repair: bool
    deadlock_bypassed: bool
    rejection_count: int
    max_rej: int
    proof_loc_ratio: float
    violations: tuple[str, ...]
    advisory_violations: tuple[str, ...]
    repair_prompt_hint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_TABLE4_COL2_BUDGETS = Table4BudgetConfig()
TABLE4_COL3_TIER_RULES: dict[str, Table4TierRules] = {
    "zero_axiom": Table4TierRules(
        tier="zero_axiom",
        allowed_axioms=ZERO_AXIOMS,
        required_imports=(),
        preferred_tactics=("rfl", "decide", "omega", "exact", "rw", "cases", "induction"),
        forbids_classical_tactics=True,
    ),
    "standard": Table4TierRules(
        tier="standard",
        allowed_axioms=STANDARD_AXIOMS,
        required_imports=(),
        preferred_tactics=("ring", "linarith", "nlinarith", "norm_num", "positivity", "field_simp", "simp"),
        forbids_classical_tactics=False,
    ),
}
DEFAULT_TABLE4_COL4_ADAPTER = Table4ModelAdapter(policy_model=ACTIVE_PROVER_POLICY_MODEL)

_DEAD_HAVE_DISCARD_RE = re.compile(r"\bhave\s+_\s*(?::[^:\n]+)?\s*:=")
_AF1_IDENTITY_SLACK_RE = re.compile(
    r"\b(?:have\s+\w+\s*:\s*True\s*:=\s*trivial|let\s+_\s*:=\s*0|Eq\.refl\s+0|rfl\s*;\s*trivial)\b"
    r"|:\s*True\s*:=\s*trivial\b"
)
_AF2_UNUSED_DATA_BINDER_RE = re.compile(
    r"[\(\{]\s*_[A-Za-z][A-Za-z0-9_']*\s*:[^)\}\n]+[\)\}]"
    r"|\bfun\s+_[A-Za-z][A-Za-z0-9_']*\s*=>"
)
_BUMPED_UNIVERSE_MULTI_TYPE_STAR_RE = re.compile(
    r"[\(\{]\s*[A-Za-z][A-Za-z0-9_']*(?:\s+[A-Za-z][A-Za-z0-9_']*)+\s*:\s*Type\s*\*\s*[\)\}]"
)
_SINGLE_TYPE_STAR_RE = re.compile(r":\s*Type\s*\*")
_VACUOUS_PREMISE_RE = re.compile(
    r"[\(\{]\s*[A-Za-z0-9_']+\s*:\s*(?:False|0\s*<\s*0|1\s*=\s*0|0\s*=\s*1)\s*[\)\}]"
    r"|\bReal\.logb\s+2\s+0\b"
    r"|\*\s*0\s*=\s*0\b"
)
_SORRY_STUB_SUBLEMMA_RE = re.compile(
    r"\b(?:have|lemma|suffices)\b[^\n]*:=\s*(?:by\s+)?sorry\b|\bsorry\b"
)
_ZERO_AXIOM_CLASSICAL_LEAK_RE = re.compile(
    r"\b(?:Nat\.add_left_cancel|Classical\.[A-Za-z0-9_']+|open\s+Classical|by_contra|propext)\b"
)
_CLEANROOM_PROVENANCE_LEAK_RE = re.compile(
    r"\b(?:TuringSimulation|CslibFrontier\.Computability\.CellProbe|SpecFloat)\b"
)
_W2BSD_TCB_OPTION_LEAK_RE = re.compile(
    r"\b(?:LD_PRELOAD|precompileModules|radcomOptions|GLIBC_TUNABLES)\b"
)
_LEAN_FENCE_RE = re.compile(r"```(?:lean4?|lean)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

MATHLIB_SHARED_IMPORTS: tuple[str, ...] = (
    "Mathlib.Analysis.InnerProductSpace.Basic",
    "Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic",
    "Mathlib.Analysis.SpecialFunctions.Log.Basic",
    "Mathlib.Analysis.SpecialFunctions.Pow.Real",
    "Mathlib.LinearAlgebra.Matrix.Trace",
    "Mathlib.Tactic.Ring",
    "Mathlib.Tactic.Linarith",
    "Mathlib.Tactic.Positivity",
    "Mathlib.Tactic.FieldSimp",
    "Mathlib.Tactic.NormNum",
)

FORBIDDEN_TACTIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sorry", re.compile(r"\bsorry\b")),
    ("sorryAx", re.compile(r"\bsorryAx\b")),
    ("admit", re.compile(r"\badmit\b")),
    ("axiom", re.compile(r"\baxiom\b")),
    ("native_decide", re.compile(r"\bnative_decide\b")),
    ("bv_decide", re.compile(r"\bbv_decide\b")),
    ("prelude", re.compile(r"\bprelude\b")),
    ("set_option", re.compile(r"\bset_option\b")),
    ("unsafe", re.compile(r"\bunsafe\b")),
    ("implemented_by", re.compile(r"\bimplemented_by\b")),
    ("extern", re.compile(r"\bextern\b")),
    ("csimp", re.compile(r"\bcsimp\b")),
    ("trace", re.compile(r"(?<!\.)\btrace(?:_state|M)?\b")),
    ("logInfo", re.compile(r"\blogInfo\b")),
    ("run_cmd", re.compile(r"\brun_cmd\b")),
    ("run_tac", re.compile(r"\brun_tac\b")),
    ("Lean.ofReduceBool", re.compile(r"\bLean\.ofReduceBool\b")),
    ("Lean.trustCompiler", re.compile(r"\bLean\.trustCompiler\b")),
)

_DECL_START_RE = re.compile(
    r"^\s*(?:(?:noncomputable|private|protected)\s+)*(?:theorem|lemma)\s+([A-Za-z0-9_'.]+)",
    re.MULTILINE,
)
_LEAN_HASH_CMD_NAMES = (
    r"eval|check(?:_failure|_tactic(?:_failure)?|_simp)?|print|reduce|"
    r"guard(?:_msgs|_expr)?|synth(?:_instance)?|lint(?:_all|_mathlib)?|"
    r"where|help|exit|align(?:_import)?|noalign|test(?:_simproc)?|mi|"
    r"version|time|count_heartbeats|explode|min_imports|minimize_imports|"
    r"import_bump|loogle|moogle|find(?:_home)?|whatis|whnf|elab|delab|conv|"
    r"simp|dsimp|norm_num|show_term|adaptation_note|deprecated_module|"
    r"discr_tree(?:_simp)?_key|"
    r"assert_not_(?:exists|imported|has_instance)|assert_instance|"
    r"ratchet_[a-z0-9_]+|verify_[a-z0-9_]+"
)
_TOPLEVEL_EXTRA_CMD_RE = re.compile(
    r"(?m)^(?:(?:noncomputable|private|protected|local|scoped)\s+)*"
    r"(?:theorem|lemma|def|abbrev|structure|inductive|class|instance|axiom|opaque|"
    r"constant|variable|universe|namespace|section|end|open|import|attribute|"
    r"macro|notation|elab|syntax|example|mutual|set_option)\b"
    # Lean also accepts commands that are indented, on the same line, or after an attribute, a doc comment or a literal.
    r"|(?<![^\W\d])(?<![.«])(?:theorem|lemma|def|abbrev|structure|inductive|class|instance|axiom|opaque|"
    r"variable|universe|namespace|section|end|import|attribute|macro|macro_rules|notation|elab|elab_rules|"
    r"syntax|declare_syntax_cat|infix[lr]?|prefix|postfix|initialize|simproc|deriving|export|include|omit|"
    r"alias|example|mutual|(?:open|set_option)(?![^\n]*\bin\b))(?![\w'])"
    # Reject explicit Lean/Mathlib `#` commands while allowing Mathlib `Finset.card` notation (`#s`, `#bad`, `#(s.filter ...)`).
    + r"|(?<![.«])#(?:" + _LEAN_HASH_CMD_NAMES + r")(?![\w'])"
)


# ---------------------------------------------------------------------------
# Exceptions (Fail-Closed Anti-Goodhart Guards)
# ---------------------------------------------------------------------------
class ProverSwarmError(RuntimeError):
    """Base error for fail-closed prover swarm guard violations."""


class StatementPinViolationError(ValueError):
    """Raised when a candidate alters or drops the pinned theorem header."""


class ForbiddenTacticError(ValueError):
    """Raised when a candidate uses banned tactics, sorries, or escape hatches."""


class PromotionFirewallError(ValueError):
    """Raised when promoting a candidate without canonical stock Lean verification."""


class ProverSwarmUnarmedError(RuntimeError):
    """Raised when remote execution is invoked without explicit armed+execute flags."""


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ProverTarget:
    target_id: str
    niche: str
    tier: str  # "zero_axiom" | "standard"
    imports: tuple[str, ...]
    statement_code: str  # Exact Lean theorem header BEFORE `:=`
    decl_name: str
    statement_sha256: str
    frontier_cone: str = "PhysProof"
    difficulty: str = "medium"

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "niche": self.niche,
            "tier": self.tier,
            "imports": list(self.imports),
            "statement_code": self.statement_code,
            "decl_name": self.decl_name,
            "statement_sha256": self.statement_sha256,
            "frontier_cone": self.frontier_cone,
            "difficulty": self.difficulty,
        }


@dataclass(frozen=True)
class ProverCandidate:
    candidate_id: str
    target_id: str
    source: str  # "neural_r1" | "neural_r2_repair" | "baseline_tactic"
    round_idx: int
    code: str
    proof_body: str
    generation_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProverVerificationResult:
    target_id: str
    candidate_id: str
    source: str
    round_idx: int
    tier: str
    slean_accepted: bool
    slean_elapsed_ms: float
    slean_axioms: tuple[str, ...]
    slean_errors: tuple[str, ...]
    statement_pin_ok: bool
    forbidden_tactics_ok: bool
    stock_lean_checked: bool
    stock_lean_rc: int | None
    stock_lean_verified: bool
    stock_lean_elapsed_ms: float
    stock_lean_axioms: tuple[str, ...]
    stock_lean_errors: tuple[str, ...]
    proof_code: str
    proof_sha256: str
    kernel_authority: int = KERNEL_AUTHORITY

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "candidate_id": self.candidate_id,
            "source": self.source,
            "round_idx": self.round_idx,
            "tier": self.tier,
            "slean_accepted": self.slean_accepted,
            "slean_elapsed_ms": self.slean_elapsed_ms,
            "slean_axioms": list(self.slean_axioms),
            "slean_errors": list(self.slean_errors),
            "statement_pin_ok": self.statement_pin_ok,
            "forbidden_tactics_ok": self.forbidden_tactics_ok,
            "stock_lean_checked": self.stock_lean_checked,
            "stock_lean_rc": self.stock_lean_rc,
            "stock_lean_verified": self.stock_lean_verified,
            "stock_lean_elapsed_ms": self.stock_lean_elapsed_ms,
            "stock_lean_axioms": list(self.stock_lean_axioms),
            "stock_lean_errors": list(self.stock_lean_errors),
            "proof_code": self.proof_code,
            "proof_sha256": self.proof_sha256,
            "kernel_authority": self.kernel_authority,
        }


@dataclass(frozen=True)
class ProverSwarmReceipt:
    schema: str
    timestamp_utc: str
    kernel_authority: int
    autonomous_prover_default_enabled: bool
    trust_class: str
    compute_pool: str
    session_name: str
    requested_skus: tuple[str, ...]
    allocated_sku: str
    fallback_reason: str
    gpu_name: str
    gpu_vram_mib: float
    model_repo_id: str
    model_params_b: float
    tokens_per_sec: float
    stock_lean_version: str
    slean_toolchain: str
    total_targets: int
    cic0_targets: int
    mathlib_targets: int
    pass_at_1_neural: int
    pass_at_k_r1_neural: int
    pass_at_k_r2_neural: int
    pass_at_k_baseline: int
    pass_at_k_hybrid: int
    stock_verified_count: int
    stock_parity_exact: bool
    slean_median_ms: float
    slean_p95_ms: float
    slean_peak_rss_mib: float
    adversarial_mutants: dict[str, Any]
    pple_v1_sha256: str
    pple_v1_chain_tip: str
    pple_v1_episode_count: int
    pple_v1_valid: bool
    cu_estimated: float
    teardown_confirmed: bool
    pre_existing_sessions_preserved: tuple[str, ...]
    verified_results: tuple[dict[str, Any], ...]
    worker_exit_code: int | None = None  # 0 only if all mutants were killed, the PPLE index is valid and parity holds

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "timestamp_utc": self.timestamp_utc,
            "kernel_authority": self.kernel_authority,
            "autonomous_prover_default_enabled": self.autonomous_prover_default_enabled,
            "trust_class": self.trust_class,
            "compute_pool": self.compute_pool,
            "session_name": self.session_name,
            "requested_skus": list(self.requested_skus),
            "allocated_sku": self.allocated_sku,
            "fallback_reason": self.fallback_reason,
            "gpu_name": self.gpu_name,
            "gpu_vram_mib": self.gpu_vram_mib,
            "model_repo_id": self.model_repo_id,
            "model_params_b": self.model_params_b,
            "tokens_per_sec": self.tokens_per_sec,
            "stock_lean_version": self.stock_lean_version,
            "slean_toolchain": self.slean_toolchain,
            "total_targets": self.total_targets,
            "cic0_targets": self.cic0_targets,
            "mathlib_targets": self.mathlib_targets,
            "pass_at_1_neural": self.pass_at_1_neural,
            "pass_at_k_r1_neural": self.pass_at_k_r1_neural,
            "pass_at_k_r2_neural": self.pass_at_k_r2_neural,
            "pass_at_k_baseline": self.pass_at_k_baseline,
            "pass_at_k_hybrid": self.pass_at_k_hybrid,
            "stock_verified_count": self.stock_verified_count,
            "stock_parity_exact": self.stock_parity_exact,
            "slean_median_ms": self.slean_median_ms,
            "slean_p95_ms": self.slean_p95_ms,
            "slean_peak_rss_mib": self.slean_peak_rss_mib,
            "adversarial_mutants": self.adversarial_mutants,
            "pple_v1_sha256": self.pple_v1_sha256,
            "pple_v1_chain_tip": self.pple_v1_chain_tip,
            "pple_v1_episode_count": self.pple_v1_episode_count,
            "pple_v1_valid": self.pple_v1_valid,
            "cu_estimated": self.cu_estimated,
            "teardown_confirmed": self.teardown_confirmed,
            "pre_existing_sessions_preserved": list(self.pre_existing_sessions_preserved),
            "verified_results": list(self.verified_results),
            "worker_exit_code": self.worker_exit_code,
        }


# ---------------------------------------------------------------------------
# Lean Comment Stripping & Anti-Goodhart Statement Pinning
# ---------------------------------------------------------------------------
def strip_lean_comments(code: str) -> str:
    """Remove Lean `--` line comments and nested `/- ... -/` block comments."""
    out: list[str] = []
    i = 0
    n = len(code)
    block_depth = 0
    in_string = False
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and nxt == "-":
            block_depth = 1
            i += 2
            continue
        if ch == "-" and nxt == "-":
            while i < n and code[i] != "\n":
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _find_top_level_assign(text: str) -> int:
    """Find index of first top-level `:=` outside parens/brackets/braces/strings."""
    depth = 0
    in_string = False
    i = 0
    n = len(text)
    while i < n - 1:
        ch = text[i]
        if in_string:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            i += 1
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and ch == ":" and text[i + 1] == "=":
            return i
        i += 1
    return -1


def normalize_statement_header(code: str) -> tuple[str, str]:
    """Extract `(decl_name, normalized_header)` for a Lean theorem/lemma.

    Fail-closed anti-Goodhart rules:
      1. Zero non-comment tokens may precede the single pinned theorem/lemma header
         (blocks `variable (h : False)`, `def Nat := Unit`, `instance`, `namespace`, etc.).
      2. Zero secondary top-level declarations/commands may follow the proof body
         (blocks `namespace ... end; theorem shadow : True := trivial`).
    """
    cleaned = strip_lean_comments(code)
    m = _DECL_START_RE.search(cleaned)
    if not m:
        raise StatementPinViolationError("Candidate does not contain a theorem/lemma declaration")
    prefix = cleaned[: m.start()]
    if prefix.strip():
        raise StatementPinViolationError(
            "Unauthorized non-comment tokens/commands smuggled before pinned theorem header"
        )
    decl_name = m.group(1)
    tail = cleaned[m.start() :]
    assign_idx = _find_top_level_assign(tail)
    header = tail[:assign_idx] if assign_idx >= 0 else tail
    if assign_idx >= 0:
        body = tail[assign_idx + 2 :]
        if _TOPLEVEL_EXTRA_CMD_RE.search(body):
            raise StatementPinViolationError(
                "Unauthorized top-level declaration/command smuggled after pinned theorem body"
            )
    norm = " ".join(header.split()).strip()
    if not norm:
        raise StatementPinViolationError("Extracted statement header is empty")
    return decl_name, norm


def parse_print_axioms_strict(text: str, decl_name: str) -> tuple[bool, list[str], str]:
    """Strict, fail-closed parser for Lean `#print axioms <decl>` output.

    Requires EXACTLY ONE anchored `#print axioms` line matching `decl_name`.
    Rejects `0` matches (missing/truncated output), `>1` matches, or conflicting
    zero-axiom vs depends-on lines (blocking `trace "does not depend on any axioms"` spoofing).
    """
    esc = re.escape(decl_name)
    zero_rx = re.compile(rf"^\s*'{esc}'\s+does not depend on any axioms\s*$")
    list_rx = re.compile(rf"^\s*'{esc}'\s+depends on axioms:\s*\[([^\]]*)\]\s*$")
    zero_hits = 0
    list_hits: list[list[str]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if zero_rx.match(line):
            zero_hits += 1
        else:
            ml = list_rx.match(line)
            if ml:
                items = [x.strip() for x in ml.group(1).split(",") if x.strip()]
                list_hits.append(items)
    total_hits = zero_hits + len(list_hits)
    if total_hits != 1:
        return False, [], f"print_axioms_strict_mismatch:zero_hits={zero_hits},list_hits={len(list_hits)}"
    if zero_hits == 1:
        return True, [], "ok"
    return True, sorted(set(list_hits[0])), "ok"


def assert_prover_cu_budget_and_floor(
    *,
    sku_chain: Sequence[str],
    ttl_minutes: int,
    treasury_balance_cu: float | None = None,
) -> float:
    """Enforce `MAX_PROVER_CU_BUDGET` and `MIN_PROVER_TREASURY_FLOOR_CU` pre-flight."""
    if not sku_chain:
        raise ProverSwarmError("Empty sku_chain for prover swarm")
    if ttl_minutes <= 0 or ttl_minutes > MAX_PROVER_TTL_MINUTES:
        raise ValueError(f"ttl_minutes out of bounds (1..{MAX_PROVER_TTL_MINUTES}): {ttl_minutes}")
    max_rate = max(COLAB_SKUS[normalize_sku(s)].cu_per_hr for s in sku_chain)
    worst_case_cu = round(max_rate * (ttl_minutes / 60.0), 4)
    if worst_case_cu > MAX_PROVER_CU_BUDGET:
        raise ProverSwarmError(
            f"Worst-case CU budget {worst_case_cu:.2f} exceeds MAX_PROVER_CU_BUDGET={MAX_PROVER_CU_BUDGET:.2f}"
        )
    if treasury_balance_cu is not None and (treasury_balance_cu - worst_case_cu) < MIN_PROVER_TREASURY_FLOOR_CU:
        raise ProverSwarmError(
            f"Projected post-run treasury {treasury_balance_cu - worst_case_cu:.2f} CU "
            f"falls below MIN_PROVER_TREASURY_FLOOR_CU={MIN_PROVER_TREASURY_FLOOR_CU:.2f}"
        )
    return worst_case_cu


def loadable_model_ids(spec: CanonicalModelSpec) -> list[str]:
    """Models that the GPU worker can load. It uses `from_pretrained`, which needs `org/name`."""
    return [m for m in (spec.canonical_id,) if re.fullmatch(r"[\w.-]+/[\w.-]+", m)]


def compute_statement_sha256(statement_code: str) -> str:
    """Compute canonical SHA-256 over the normalized Lean theorem header."""
    _, norm = normalize_statement_header(statement_code)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def make_prover_target(
    *,
    target_id: str,
    niche: str,
    tier: str,
    imports: Sequence[str],
    statement_code: str,
    frontier_cone: str,
    difficulty: str = "medium",
) -> ProverTarget:
    """Construct a `ProverTarget` with pinned `decl_name` and `statement_sha256`."""
    if tier not in ("zero_axiom", "standard"):
        raise ValueError(f"Unsupported tier={tier!r}; expected 'zero_axiom' or 'standard'")
    decl_name, _ = normalize_statement_header(statement_code)
    stmt_sha = compute_statement_sha256(statement_code)
    return ProverTarget(
        target_id=target_id,
        niche=niche,
        tier=tier,
        imports=tuple(imports),
        statement_code=statement_code.strip(),
        decl_name=decl_name,
        statement_sha256=stmt_sha,
        frontier_cone=frontier_cone,
        difficulty=difficulty,
    )


# ---------------------------------------------------------------------------
# Fail-Closed Anti-Goodhart Guards (Single-Condition Anchors for Mutation CI)
# ---------------------------------------------------------------------------
def assert_statement_pin_preserved(target: ProverTarget, candidate_code: str) -> None:
    """Reject ANY modification to the pinned theorem header, name, or hypotheses."""
    decl_name, norm = normalize_statement_header(candidate_code)
    if decl_name != target.decl_name:
        raise StatementPinViolationError(
            f"Declaration name mismatch for {target.target_id}: "
            f"expected {target.decl_name!r}, got {decl_name!r}"
        )
    candidate_sha = hashlib.sha256(norm.encode("utf-8")).hexdigest()
    if candidate_sha != target.statement_sha256:
        raise StatementPinViolationError(
            f"Statement pin mismatch for {target.target_id}: "
            f"expected {target.statement_sha256[:16]}, got {candidate_sha[:16]}"
        )


def assert_no_forbidden_tactics(candidate_code: str) -> None:
    """Reject sorry, admit, axiom, native_decide, prelude, set_option, unsafe, implemented_by, extern."""
    cleaned = strip_lean_comments(candidate_code)
    forbidden_hits: list[str] = []
    for label, rx in FORBIDDEN_TACTIC_PATTERNS:
        if rx.search(cleaned):
            forbidden_hits.append(label)
    if forbidden_hits:
        raise ForbiddenTacticError(
            f"Forbidden tactics/commands detected: {sorted(forbidden_hits)}"
        )


def assert_stock_lean_verified_for_promotion(
    verdict: ProverVerificationResult | dict[str, Any],
) -> None:
    """Fail-closed promotion firewall: reject slean-only passes and axiom-tier leaks."""
    v = verdict.to_dict() if isinstance(verdict, ProverVerificationResult) else dict(verdict)
    target_id = str(v.get("target_id", "<unknown>"))
    tier = str(v.get("tier", ""))
    if tier not in ("zero_axiom", "standard"):
        raise PromotionFirewallError(f"Unknown axiom tier {tier!r} for {target_id}")

    if int(v.get("kernel_authority", -1)) != KERNEL_AUTHORITY:
        raise PromotionFirewallError(
            f"kernel_authority must remain 0 for {target_id}, got {v.get('kernel_authority')!r}"
        )

    if not bool(v.get("statement_pin_ok", False)):
        raise PromotionFirewallError(f"Statement pin not verified for {target_id}")

    if not bool(v.get("forbidden_tactics_ok", False)):
        raise PromotionFirewallError(f"Forbidden-tactic check not passed for {target_id}")

    stock_checked = bool(v.get("stock_lean_checked", False))
    stock_verified = bool(v.get("stock_lean_verified", False))
    stock_rc = v.get("stock_lean_rc")
    if not (stock_checked and stock_verified and stock_rc == 0):
        raise PromotionFirewallError(
            f"Refusing slean-only promotion for {target_id}: requires stock Lean v4.37.0 rc==0"
        )

    allowed = ZERO_AXIOMS if tier == "zero_axiom" else STANDARD_AXIOMS
    axioms_list = [str(ax) for ax in (v.get("stock_lean_axioms") or ())]
    disallowed_axioms = sorted(ax for ax in axioms_list if ax not in allowed)
    if disallowed_axioms:
        raise PromotionFirewallError(
            f"Axiom tier {tier!r} violation for {target_id}: disallowed={disallowed_axioms}"
        )


def assert_prover_swarm_armed(*, armed: bool, execute: bool) -> None:
    """Fail-closed remote execution gate: autonomous prover is OFF by default."""
    if AUTONOMOUS_PROVER_DEFAULT_ENABLED:
        raise ProverSwarmUnarmedError("AUTONOMOUS_PROVER_DEFAULT_ENABLED must stay False")
    if not (armed and execute):
        raise ProverSwarmUnarmedError(
            "Prover swarm remote execution is disarmed by default; pass BOTH --execute and --arm-prover-swarm."
        )


def assert_prover_model_policy(
    policy_model: str = ACTIVE_PROVER_POLICY_MODEL,
    *,
    model_candidates: Sequence[str] | None = None,
    allow_legacy_open_weights_fixture: bool = False,
) -> CanonicalModelSpec:
    """Enforce Constitutional Neon floor & 7B open-weights quarantine on prover swarm runs."""
    spec = assert_physproof_model_allowed(
        policy_model,
        run_scope="standard",
        target_module_count=1,
        legacy_offline_fixture_only=False,
    )
    if model_candidates is not None and SUB_NEON_OPEN_WEIGHTS_DISABLED:
        for cand in model_candidates:
            assert_physproof_model_allowed(
                cand,
                run_scope="standard",
                target_module_count=1,
                legacy_offline_fixture_only=bool(allow_legacy_open_weights_fixture),
            )
    return spec


def extract_lean_candidate_adapter(
    raw_text: str,
    target: ProverTarget,
    *,
    adapter: Table4ModelAdapter = DEFAULT_TABLE4_COL4_ADAPTER,
) -> tuple[str, str]:
    """Table-4 Col 4 (`setting_dependent_adapter`) extractor from raw Neon output."""
    assert_prover_model_policy(adapter.policy_model)
    text = raw_text.strip()
    if adapter.strip_markdown_fences:
        m = _LEAN_FENCE_RE.search(text)
        if m:
            text = m.group(1).strip()
    # Comments are dropped first: they can hold `theorem ` or `:=`, and they shift every offset.
    cleaned = strip_lean_comments(text).strip()
    if target.decl_name in cleaned and ":=" in cleaned:
        idx = cleaned.find("theorem ")
        if idx == -1:
            idx = cleaned.find("lemma ")
        cand = cleaned[idx:].strip() if idx != -1 else cleaned
        assign_pos = _find_top_level_assign(cand)
        body = cand[assign_pos + 2 :].strip() if assign_pos != -1 else ""
        return cand, body
    if adapter.fallback_body_extraction:
        body = text
        if body.startswith(":="):
            body = body[2:].strip()
        if not body.startswith("by"):
            body = f"by\n  {body}"
        return f"{target.statement_code} := {body}", body
    return text, ""


def check_epistemic_quality_interlock(
    target: ProverTarget,
    candidate_code: str,
    *,
    rejection_count: int = 0,
    max_rej: int = MAX_INTERLOCK_REJECTIONS,
    max_loc_ratio: float = MAX_PROOF_LOC_RATIO,
) -> EpistemicInterlockVerdict:
    """Bounded P5 -> P8 quality interlock (post-slean rc==0, pre-stock-Lean promotion).

    Flags:
      1. Dead `have _ :=` discards;
      2. Proof-LOC bloat exceeding `max_loc_ratio` (default 15:1 vs statement LOC);
      3. `$0` AST anti-fiat patterns distilled from historical blind `/lean-audit`
         catches (`GUT-AUDIT-01..06`, `W2BSD-AUDIT-01..04`):
         - `AF-1` identity-slack / `True := trivial`;
         - `AF-2` unused `_`-prefixed physical/data hypothesis binders (`(_x : ...)`, `fun _x =>`);
         - `GUT-AUDIT-05` bumped-universe multi-parameter `Type*` signatures;
         - `GUT-AUDIT-02` / `vacuity_hunter` unguarded vacuous premises (`h : False`, `0 < 0`, `Real.logb 2 0`);
         - `GUT-AUDIT-03` silent classical/`propext` pull in `zero_axiom` (`CIC_0`) targets;
         - `GUT-AUDIT-01` clean-room provenance leaks (`TuringSimulation`, `SpecFloat`, etc.);
         - `W2BSD-AUDIT-01..04` TCB option/shim leaks (`LD_PRELOAD`, `precompileModules`, `radcomOptions`)
           and `sorry`-stubbed helper sub-lemmas.

    Deadlock-free: strictly bounded to `max_rej = 2` rejections. Once
    `rejection_count >= max_rej`, stops rejecting for repair (`deadlock_bypassed=True`)
    while preserving full advisory diagnostics for downstream audit.
    """
    if max_rej < 0 or max_rej > MAX_INTERLOCK_REJECTIONS:
        raise ValueError(f"max_rej must be in 0..{MAX_INTERLOCK_REJECTIONS} (got {max_rej})")

    cleaned = strip_lean_comments(candidate_code)
    assign_pos = _find_top_level_assign(cleaned)
    header_part = cleaned[:assign_pos] if assign_pos != -1 else target.statement_code
    body_part = cleaned[assign_pos + 2 :] if assign_pos != -1 else cleaned

    stmt_loc = max(1, len([ln for ln in target.statement_code.splitlines() if ln.strip()]))
    proof_loc = max(1, len([ln for ln in body_part.splitlines() if ln.strip()]))
    loc_ratio = round(proof_loc / float(stmt_loc), 2)

    findings: list[str] = []
    if _DEAD_HAVE_DISCARD_RE.search(body_part):
        findings.append("dead_have_discard: proof body contains unused `have _ :=` step")
    if loc_ratio > max_loc_ratio:
        findings.append(
            f"proof_loc_bloat: proof_loc_ratio={loc_ratio:.2f} exceeds {max_loc_ratio:.1f}:1 ceiling"
        )
    if _AF1_IDENTITY_SLACK_RE.search(body_part) or _AF1_IDENTITY_SLACK_RE.search(cleaned):
        findings.append("AF-1_identity_slack: tautological/identity-slack proof term detected")
    if _AF2_UNUSED_DATA_BINDER_RE.search(header_part) or _AF2_UNUSED_DATA_BINDER_RE.search(body_part):
        findings.append("AF-2_unused_data_binder: silently discarded `_`-prefixed physical/data binder detected")
    if _BUMPED_UNIVERSE_MULTI_TYPE_STAR_RE.search(header_part) or (
        len(_SINGLE_TYPE_STAR_RE.findall(header_part)) >= 2 and ".{" not in header_part
    ):
        findings.append(
            "GUT-AUDIT-05_bumped_universe_type_star: multi-parameter `Type*` signature risks max u_1 u_2 universe bump"
        )
    if _VACUOUS_PREMISE_RE.search(header_part) or _VACUOUS_PREMISE_RE.search(body_part):
        findings.append(
            "GUT-AUDIT-02_vacuous_or_unguarded_premise: contradictory/vacuous premise or unguarded `Real.logb 2 0` detected"
        )
    if _SORRY_STUB_SUBLEMMA_RE.search(body_part):
        findings.append(
            "sorry_stubbed_sublemma: unproved `sorry` stub detected inside proof body or helper sub-lemma"
        )
    if target.tier == "zero_axiom" and _ZERO_AXIOM_CLASSICAL_LEAK_RE.search(body_part):
        findings.append(
            "GUT-AUDIT-03_zero_axiom_classical_leak: classical/propext lemma (`Classical.*`, `Nat.add_left_cancel`) in CIC_0 target"
        )
    if _CLEANROOM_PROVENANCE_LEAK_RE.search(cleaned):
        findings.append(
            "GUT-AUDIT-01_cleanroom_provenance_leak: disallowed third-party provenance symbol detected"
        )
    if _W2BSD_TCB_OPTION_LEAK_RE.search(cleaned):
        findings.append(
            "W2BSD-AUDIT_tcb_option_or_shim_leak: disallowed runtime shim or scoped compiler option detected"
        )

    if not findings:
        return EpistemicInterlockVerdict(
            target_id=target.target_id,
            passed=True,
            should_retry_repair=False,
            deadlock_bypassed=False,
            rejection_count=rejection_count,
            max_rej=max_rej,
            proof_loc_ratio=loc_ratio,
            violations=(),
            advisory_violations=(),
            repair_prompt_hint="",
        )

    if rejection_count >= max_rej:
        return EpistemicInterlockVerdict(
            target_id=target.target_id,
            passed=True,
            should_retry_repair=False,
            deadlock_bypassed=True,
            rejection_count=rejection_count,
            max_rej=max_rej,
            proof_loc_ratio=loc_ratio,
            violations=(),
            advisory_violations=tuple(findings),
            repair_prompt_hint="",
        )

    hint = (
        f"P5->P8 Epistemic Quality Interlock rejection ({rejection_count + 1}/{max_rej}): "
        + "; ".join(findings)
        + ". Refactor proof body cleanly without altering the pinned theorem statement."
    )
    return EpistemicInterlockVerdict(
        target_id=target.target_id,
        passed=False,
        should_retry_repair=True,
        deadlock_bypassed=False,
        rejection_count=rejection_count + 1,
        max_rej=max_rej,
        proof_loc_ratio=loc_ratio,
        violations=tuple(findings),
        advisory_violations=(),
        repair_prompt_hint=hint,
    )


def partition_benchmark_targets(
    seed: str = "physproof-prover-swarm-split-v1",
) -> StratifiedSplit:
    """Partition the 24 `BENCHMARK_TARGETS` into stratified `12 evolve / 12 held_out` (`7 CIC_0 + 5 standard`)."""
    return partition_evolve_heldout(BENCHMARK_TARGETS, seed=seed)


def create_prover_swarm_sim_ledger(
    seed: str = "physproof-prover-swarm-split-v1",
) -> tuple[SimLedger, StratifiedSplit]:
    """Create a fresh `ForgeSIM` ledger wired to the stratified `12/12` prover benchmark split."""
    split = partition_benchmark_targets(seed=seed)
    return SimLedger.from_split(split), split


# ---------------------------------------------------------------------------
# Sibling-Session Protection & Boot-Time POSIX TTL Watchdog
# ---------------------------------------------------------------------------
def validate_prover_session_name(session_name: str) -> tuple[bool, str | None]:
    """Ensure session name is isolated under `exp-prover-*` and never touches siblings."""
    if not isinstance(session_name, str) or not session_name.strip():
        return False, "session_name must be non-empty"
    clean = session_name.strip()
    if clean != session_name or clean != clean.lower():
        return False, f"session_name must be lowercase with no whitespace: {session_name!r}"
    if not SESSION_NAME_RE.match(clean):
        return False, f"session_name invalid format: {session_name!r}"
    if clean in PROTECTED_SIBLING_SESSIONS or any(
        clean.startswith(pref) for pref in PROTECTED_SIBLING_PREFIXES
    ):
        return False, f"session_name collides with protected sibling: {session_name!r}"
    if not clean.startswith(PROVER_SESSION_PREFIX):
        return False, f"session_name must start with {PROVER_SESSION_PREFIX!r}: {session_name!r}"
    return True, None


def assert_prover_session_safe_to_stop(
    session_name: str,
    *,
    owned_sessions: Sequence[str],
    pre_existing_sessions: Sequence[str],
) -> None:
    """Fail-closed sibling lock refusing to stop any foreign or pre-existing Colab session."""
    clean = (session_name or "").strip().lower()
    ok, err = validate_prover_session_name(clean)
    if not ok:
        raise SiblingSessionProtectionError(f"Refusing to stop non-prover session {session_name!r}: {err}")
    pre_set = {s.strip().lower() for s in pre_existing_sessions if isinstance(s, str) and s.strip()}
    if clean in pre_set:
        raise SiblingSessionProtectionError(
            f"Refusing to stop pre-existing sibling session {session_name!r}"
        )
    owned_set = {s.strip().lower() for s in owned_sessions if isinstance(s, str) and s.strip()}
    if clean not in owned_set:
        raise SiblingSessionProtectionError(
            f"Refusing to stop unowned session {session_name!r}"
        )


def render_prover_watchdog_script(
    *,
    session_name: str,
    sku: str,
    ttl_minutes: int = MAX_PROVER_TTL_MINUTES,
) -> str:
    """Generate a detached boot-time POSIX bash TTL dead-man self-kill watchdog (`<= 85 min`)."""
    ok, err = validate_prover_session_name(session_name)
    if not ok:
        raise ValueError(f"Invalid prover session name for watchdog: {err}")
    sku_key = normalize_sku(sku)
    if sku_key not in COLAB_SKUS:
        raise ValueError(f"Unknown SKU {sku!r}")
    if ttl_minutes <= 0 or ttl_minutes > MAX_PROVER_TTL_MINUTES:
        raise ValueError(f"ttl_minutes must be in 1..{MAX_PROVER_TTL_MINUTES}, got {ttl_minutes}")
    ttl_seconds = ttl_minutes * 60
    script = (
        "#!/usr/bin/env bash\n"
        "set -u\n"
        f"# PhysProof Forge Prover Swarm Boot-Time TTL Dead-Man Watchdog ({session_name}, {sku_key}, {ttl_minutes}m)\n"
        f"TTL_SECONDS={ttl_seconds}\n"
        "START_EPOCH=$(date +%s)\n"
        "while true; do\n"
        "  NOW_EPOCH=$(date +%s)\n"
        "  ELAPSED=$((NOW_EPOCH - START_EPOCH))\n"
        "  if [ \"$ELAPSED\" -ge \"$TTL_SECONDS\" ]; then\n"
        f"    echo \"[prover-watchdog] TTL {ttl_minutes}m reached for {session_name}; terminating VM\" >&2\n"
        "    pkill -TERM -f run_prover_swarm_u1.py 2>/dev/null || true\n"
        "    python3 -c \"from google.colab import runtime; runtime.unassign()\" 2>/dev/null || true\n"
        "    kill -TERM 1 2>/dev/null || true\n"
        "    exit 0\n"
        "  fi\n"
        "  sleep 30\n"
        "done\n"
    )
    assert_zero_pii(script, context="prover_watchdog_script")
    return script


# ---------------------------------------------------------------------------
# Built-In Benchmark Bank (24 Real Lean 4 Mathematical-Physics Targets)
#   - 14 Stratum-0 CIC_0 (`tier="zero_axiom"`, pure `Init`, 0 axioms)
#   - 10 Mathlib-backed (`tier="standard"`, QuantumInfo + Analysis cones)
# ---------------------------------------------------------------------------
BENCHMARK_TARGETS: tuple[ProverTarget, ...] = (
    # --- 14 Stratum-0 CIC_0 (`tier="zero_axiom"`, `import Init` only) ---
    make_prover_target(
        target_id="p15_gram_3x3_sylvester_cert",
        niche="gram_psd_cic0",
        tier="zero_axiom",
        imports=(),
        frontier_cone="P1.5_IntegerGramPSDCert",
        difficulty="easy",
        statement_code=(
            "theorem p15_gram_3x3_sylvester_cert :\n"
            "    (4 : Int) > 0 ∧ 4 * 4 - (-1) * (-1) = 15 ∧ "
            "4 * (4 * 4 - 1) - (-1) * (-1 * 4) = 56"
        ),
    ),
    make_prover_target(
        target_id="p15_gram_bilinear_monotone",
        niche="gram_psd_cic0",
        tier="zero_axiom",
        imports=(),
        frontier_cone="P1.5_IntegerGramPSDCert",
        difficulty="easy",
        statement_code=(
            "theorem p15_gram_bilinear_monotone (a1 a2 b1 b2 x1 x2 : Nat)\n"
            "    (h1 : a1 ≤ b1) (h2 : a2 ≤ b2) :\n"
            "    a1 * x1 + a2 * x2 ≤ b1 * x1 + b2 * x2"
        ),
    ),
    make_prover_target(
        target_id="p15_gram_2x2_cauchy_eq_nat",
        niche="gram_psd_cic0",
        tier="zero_axiom",
        imports=(),
        frontier_cone="P1.5_IntegerGramPSDCert",
        difficulty="hard",
        statement_code=(
            "theorem p15_gram_2x2_cauchy_eq_nat (a b c d : Nat) :\n"
            "    (a * c + b * d) * (a * c + b * d) + (a * d) * (a * d) + (b * c) * (b * c) =\n"
            "      (a * a + b * b) * (c * c + d * d) + (a * b * c * d + a * b * c * d)"
        ),
    ),
    make_prover_target(
        target_id="p15_gram_diag_dom_nat",
        niche="gram_psd_cic0",
        tier="zero_axiom",
        imports=(),
        frontier_cone="P1.5_IntegerGramPSDCert",
        difficulty="hard",
        statement_code=(
            "theorem p15_gram_diag_dom_nat (a b : Nat) :\n"
            "    a * b + a * b ≤ a * a + b * b"
        ),
    ),
    make_prover_target(
        target_id="q411_crown_interval_sound",
        niche="q411_crown_cic0",
        tier="zero_axiom",
        imports=(),
        frontier_cone="Q4.11_CROWN_BaB",
        difficulty="easy",
        statement_code=(
            "theorem q411_crown_interval_sound (w lo x hi : Nat)\n"
            "    (hlo : lo ≤ x) (hhi : x ≤ hi) :\n"
            "    w * lo ≤ w * x ∧ w * x ≤ w * hi"
        ),
    ),
    make_prover_target(
        target_id="q411_crown_affine_compose",
        niche="q411_crown_cic0",
        tier="zero_axiom",
        imports=(),
        frontier_cone="Q4.11_CROWN_BaB",
        difficulty="easy",
        statement_code=(
            "theorem q411_crown_affine_compose (w1 w2 b1 b2 x y : Nat) (hxy : x ≤ y) :\n"
            "    w2 * (w1 * x + b1) + b2 ≤ w2 * (w1 * y + b1) + b2"
        ),
    ),
    make_prover_target(
        target_id="q411_crown_relu_quad_bound",
        niche="q411_crown_cic0",
        tier="zero_axiom",
        imports=(),
        frontier_cone="Q4.11_CROWN_BaB",
        difficulty="easy",
        statement_code=(
            "theorem q411_crown_relu_quad_bound (u x : Nat) (h : x ≤ u) :\n"
            "    x * x ≤ u * x ∧ u * x ≤ u * u"
        ),
    ),
    make_prover_target(
        target_id="q411_fixed_point_scale_cert",
        niche="q411_crown_cic0",
        tier="zero_axiom",
        imports=(),
        frontier_cone="Q4.11_CROWN_BaB",
        difficulty="easy",
        statement_code=(
            "theorem q411_fixed_point_scale_cert :\n"
            "    2048 * 2048 = 4194304 ∧ (3072 * 1024) / 2048 = 1536 ∧ "
            "(2047 * 2047) / 2048 < 2048"
        ),
    ),
    make_prover_target(
        target_id="p5_symplectic_shear_add",
        niche="symplectic_cic0",
        tier="zero_axiom",
        imports=(),
        frontier_cone="P5_DiscreteSymplectic",
        difficulty="medium",
        statement_code=(
            "theorem p5_symplectic_shear_add (k1 k2 q p : Nat) :\n"
            "    (q + k1 * p) + k2 * p = q + (k1 + k2) * p"
        ),
    ),
    make_prover_target(
        target_id="p5_symplectic_area_bilinear",
        niche="symplectic_cic0",
        tier="zero_axiom",
        imports=(),
        frontier_cone="P5_DiscreteSymplectic",
        difficulty="hard",
        statement_code=(
            "theorem p5_symplectic_area_bilinear (k q1 p1 q2 p2 : Nat) :\n"
            "    (q1 + k * p1) * p2 + p1 * q2 = q1 * p2 + p1 * (q2 + k * p2)"
        ),
    ),
    make_prover_target(
        target_id="p5_harmonic_energy_expand",
        niche="symplectic_cic0",
        tier="zero_axiom",
        imports=(),
        frontier_cone="P5_DiscreteSymplectic",
        difficulty="medium",
        statement_code=(
            "theorem p5_harmonic_energy_expand (q p : Nat) :\n"
            "    (q + p) * (q + p) = q * q + p * p + (q * p + q * p)"
        ),
    ),
    make_prover_target(
        target_id="p61_mersenne_fold_step",
        niche="crypto_physics_cic0",
        tier="zero_axiom",
        imports=(),
        frontier_cone="P61_MersennePrime",
        difficulty="medium",
        statement_code=(
            "theorem p61_mersenne_fold_step (hi lo : Nat) :\n"
            "    hi * (2 ^ 61 - 1) + (hi + lo) = hi * 2 ^ 61 + lo"
        ),
    ),
    make_prover_target(
        target_id="mlkem_q3329_ntt_root",
        niche="crypto_physics_cic0",
        tier="zero_axiom",
        imports=(),
        frontier_cone="MLKEM_q3329_NTT",
        difficulty="easy",
        statement_code=(
            "theorem mlkem_q3329_ntt_root :\n"
            "    (17 ^ 128) % 3329 = 3328 ∧ (17 ^ 256) % 3329 = 1"
        ),
    ),
    make_prover_target(
        target_id="p82_pilab_mediant_left",
        niche="pilab_rational_cic0",
        tier="zero_axiom",
        imports=(),
        frontier_cone="P8.2_PiLabRational",
        difficulty="medium",
        statement_code=(
            "theorem p82_pilab_mediant_left (a b c d : Nat) (h : a * d < c * b) :\n"
            "    a * (b + d) < (a + c) * b"
        ),
    ),
    # --- 10 Mathlib-Backed Mathematical-Physics Targets (`tier="standard"`) ---
    make_prover_target(
        target_id="qi_hilbert_parallelogram_law",
        niche="quantum_hilbert",
        tier="standard",
        imports=MATHLIB_SHARED_IMPORTS,
        frontier_cone="PhysProof.QuantumInfo",
        difficulty="medium",
        statement_code=(
            "theorem qi_hilbert_parallelogram_law {E : Type*} [NormedAddCommGroup E]\n"
            "    [InnerProductSpace ℝ E] (x y : E) :\n"
            "    ‖x + y‖ ^ 2 + ‖x - y‖ ^ 2 = 2 * (‖x‖ ^ 2 + ‖y‖ ^ 2)"
        ),
    ),
    make_prover_target(
        target_id="qi_hilbert_cauchy_schwarz_sq",
        niche="quantum_hilbert",
        tier="standard",
        imports=MATHLIB_SHARED_IMPORTS,
        frontier_cone="PhysProof.QuantumInfo",
        difficulty="medium",
        statement_code=(
            "theorem qi_hilbert_cauchy_schwarz_sq {E : Type*} [NormedAddCommGroup E]\n"
            "    [InnerProductSpace ℝ E] (x y : E) :\n"
            "    (inner ℝ x y) ^ 2 ≤ ‖x‖ ^ 2 * ‖y‖ ^ 2"
        ),
    ),
    make_prover_target(
        target_id="qi_hilbert_polarization_real",
        niche="quantum_hilbert",
        tier="standard",
        imports=MATHLIB_SHARED_IMPORTS,
        frontier_cone="PhysProof.QuantumInfo",
        difficulty="medium",
        statement_code=(
            "theorem qi_hilbert_polarization_real {E : Type*} [NormedAddCommGroup E]\n"
            "    [InnerProductSpace ℝ E] (x y : E) :\n"
            "    ‖x + y‖ ^ 2 - ‖x - y‖ ^ 2 = 4 * inner ℝ x y"
        ),
    ),
    make_prover_target(
        target_id="qi_gibbs_kl_scalar_ineq",
        niche="quantum_entropy",
        tier="standard",
        imports=MATHLIB_SHARED_IMPORTS,
        frontier_cone="PhysProof.QuantumInfo.Relative",
        difficulty="hard",
        statement_code=(
            "theorem qi_gibbs_kl_scalar_ineq {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :\n"
            "    x - y ≤ x * Real.log (x / y)"
        ),
    ),
    make_prover_target(
        target_id="qi_binary_entropy_term_nonneg",
        niche="quantum_entropy",
        tier="standard",
        imports=MATHLIB_SHARED_IMPORTS,
        frontier_cone="PhysProof.QuantumInfo.VonNeumann",
        difficulty="easy",
        statement_code=(
            "theorem qi_binary_entropy_term_nonneg {p : ℝ} (hp0 : 0 < p) (hp1 : p ≤ 1) :\n"
            "    0 ≤ -(p * Real.log p)"
        ),
    ),
    make_prover_target(
        target_id="analysis_exp_linear_lower",
        niche="analysis_spectral",
        tier="standard",
        imports=MATHLIB_SHARED_IMPORTS,
        frontier_cone="PhysProof.Analysis",
        difficulty="easy",
        statement_code=(
            "theorem analysis_exp_linear_lower (x : ℝ) :\n"
            "    1 + x ≤ Real.exp x"
        ),
    ),
    make_prover_target(
        target_id="analysis_am_gm_sqrt_bound",
        niche="analysis_spectral",
        tier="standard",
        imports=MATHLIB_SHARED_IMPORTS,
        frontier_cone="PhysProof.Analysis.SpectralGap",
        difficulty="medium",
        statement_code=(
            "theorem analysis_am_gm_sqrt_bound {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :\n"
            "    Real.sqrt (a * b) ≤ (a + b) / 2"
        ),
    ),
    make_prover_target(
        target_id="analysis_sin_cos_half_bound",
        niche="analysis_spectral",
        tier="standard",
        imports=MATHLIB_SHARED_IMPORTS,
        frontier_cone="PhysProof.Analysis.MargolusLevitinBound",
        difficulty="medium",
        statement_code=(
            "theorem analysis_sin_cos_half_bound (x : ℝ) :\n"
            "    |Real.sin x * Real.cos x| ≤ 1 / 2"
        ),
    ),
    make_prover_target(
        target_id="qi_matrix_commutator_trace_zero",
        niche="quantum_operator",
        tier="standard",
        imports=MATHLIB_SHARED_IMPORTS,
        frontier_cone="PhysProof.QuantumInfo.HermitianMat",
        difficulty="easy",
        statement_code=(
            "theorem qi_matrix_commutator_trace_zero {n : Type*} [Fintype n] [DecidableEq n]\n"
            "    (A B : Matrix n n ℝ) :\n"
            "    Matrix.trace (A * B - B * A) = 0"
        ),
    ),
    make_prover_target(
        target_id="analysis_peter_paul_young",
        niche="analysis_sobolev",
        tier="standard",
        imports=MATHLIB_SHARED_IMPORTS,
        frontier_cone="PhysProof.Analysis.Sobolev",
        difficulty="medium",
        statement_code=(
            "theorem analysis_peter_paul_young {a b ε : ℝ} (hε : 0 < ε) :\n"
            "    2 * a * b ≤ ε * a ^ 2 + b ^ 2 / ε"
        ),
    ),
)


# ---------------------------------------------------------------------------
# PPLE v1 Rolling Binary Index Builder & Validator
# ---------------------------------------------------------------------------
def build_prover_pple_v1_index(
    verified_results: Sequence[ProverVerificationResult | dict[str, Any]],
    *,
    targets_by_id: dict[str, ProverTarget] | None = None,
    cu_per_episode: float = 0.0,
    base_timestamp_ms: int | None = None,
) -> tuple[bytes, str, str, int, int]:
    """Encode stock-verified prover swarm episodes + MAP-Elites cells into `PPLE v1` bytes.

    Every episode MUST first clear `assert_stock_lean_verified_for_promotion`.
    Returns `(raw_bytes, bin_sha256, chain_tip_hex, episode_count, cell_count)`.
    """
    tmap = targets_by_id or {t.target_id: t for t in BENCHMARK_TARGETS}
    now_ms = base_timestamp_ms if base_timestamp_ms is not None else int(time.time() * 1000)

    episodes: list[PpleEpisode] = []
    niche_best: dict[str, tuple[float, int, str, int]] = {}  # niche -> (fitness, ep_idx, label, layer_mask)

    for idx, item in enumerate(verified_results):
        v = item.to_dict() if isinstance(item, ProverVerificationResult) else dict(item)
        assert_stock_lean_verified_for_promotion(v)
        tid = str(v["target_id"])
        tgt = tmap.get(tid)
        niche = tgt.niche if tgt is not None else "general"
        proof_code = str(v.get("proof_code", ""))
        pin_digest = hashlib.sha256(
            f"{tid}:{v.get('proof_sha256', '')}:{v.get('tier', '')}".encode("utf-8")
        ).digest()
        # flags: bit0=verified_pass (1), bit1=nanoda_ok (0), bit2=hygiene_ok (1), bits4..7=layer (6)
        flags = 0x65
        episodes.append(
            PpleEpisode(
                episode_id=idx + 1,
                timestamp_ms=now_ms + idx,
                epoch_id=int(v.get("round_idx", 1)),
                target=tid,
                flags=flags,
                cu_consumed=max(0.0, float(cu_per_episode)),
                commit_or_pin_sha256=pin_digest,
            )
        )
        line_cnt = max(1, len([ln for ln in proof_code.splitlines() if ln.strip()]))
        zero_ax_bonus = 0.25 if len(v.get("stock_lean_axioms") or ()) == 0 else 0.0
        fitness = round(1.0 / (1.0 + line_cnt / 10.0) + zero_ax_bonus, 6)
        layer_mask = (1 << 0) if v.get("tier") == "zero_axiom" else (1 << 6)
        prev = niche_best.get(niche)
        if prev is None or fitness > prev[0]:
            niche_best[niche] = (fitness, idx, f"{niche}:{tid}", layer_mask)

    cells: list[PpleCell] = []
    for cid, niche in enumerate(sorted(niche_best.keys()), start=1):
        fitness, best_idx, label, lmask = niche_best[niche]
        novelty = round(1.0 / float(max(1, len(niche_best))), 6)
        cells.append(
            PpleCell(
                cell_id=cid,
                best_episode_idx=best_idx,
                fitness_score=fitness,
                novelty_score=novelty,
                label=label,
                layer_mask=lmask,
                updated_ms=now_ms + best_idx,
            )
        )

    raw_bytes, chain_tip_hex = encode_pple_v1_index(episodes, cells)
    ok, errs = validate_pple_v1_index_bytes(raw_bytes)
    if not ok:
        raise ProverSwarmError(f"Encoded PPLE v1 index failed validation: {errs}")
    bin_sha = hashlib.sha256(raw_bytes).hexdigest()
    return raw_bytes, bin_sha, chain_tip_hex, len(episodes), len(cells)


# ---------------------------------------------------------------------------
# Remote Colab U1 GPU Worker Script Generator
# ---------------------------------------------------------------------------
def render_remote_prover_swarm_script(
    *,
    targets: Sequence[ProverTarget] = BENCHMARK_TARGETS,
    output_json_path: str = "/content/prover_swarm_u1_result.json",
    output_pple_path: str = "/content/prover_swarm_u1_pple.bin",
    progress_json_path: str = "/content/prover_swarm_progress.json",
    stock_lean_version: str = DEFAULT_STOCK_LEAN_VERSION,
    slean_toolchain: str = DEFAULT_SLEAN_TOOLCHAIN,
    k_round1: int = 8,
    k_round2: int = 8,
    policy_model: str = ACTIVE_PROVER_POLICY_MODEL,
    model_candidates: Sequence[str] | None = None,
    allow_legacy_open_weights_fixture: bool = False,
    session_name: str = DEFAULT_PROVER_SESSION_NAME,
) -> str:
    """Render self-contained remote Colab U1 GPU worker Python script (zero PII)."""
    spec = assert_prover_model_policy(
        policy_model,
        model_candidates=model_candidates,
        allow_legacy_open_weights_fixture=allow_legacy_open_weights_fixture,
    )
    resolved_candidates = list(model_candidates) if model_candidates is not None else [spec.canonical_id]
    targets_payload = [t.to_dict() for t in targets]
    targets_b64 = base64.b64encode(
        zlib.compress(json.dumps(targets_payload, ensure_ascii=False).encode("utf-8"))
    ).decode("ascii")
    slean_tag = slean_toolchain.split(":", 1)[1] if ":" in slean_toolchain else "v4.37.0-slean.1.7.0"
    stock_tc = f"leanprover/lean4:v{stock_lean_version}"

    config_json = json.dumps(
        {
            "output_json_path": output_json_path,
            "output_pple_path": output_pple_path,
            "progress_json_path": progress_json_path,
            "stock_lean_version": stock_lean_version,
            "stock_toolchain": stock_tc,
            "slean_toolchain": slean_toolchain,
            "slean_tag": slean_tag,
            "slean_release_base": SLEAN_RELEASE_BASE,
            "mathlib_shared_imports": list(MATHLIB_SHARED_IMPORTS),
            "k_round1": int(k_round1),
            "k_round2": int(k_round2),
            "stock_timeout_s": DEFAULT_TABLE4_COL2_BUDGETS.stock_timeout_s,
            "policy_model": spec.canonical_id,
            "sub_neon_open_weights_disabled": SUB_NEON_OPEN_WEIGHTS_DISABLED,
            "model_candidates": resolved_candidates,
            "session_name": session_name,
            "targets_b64": targets_b64,
        },
        indent=2,
        sort_keys=True,
    )

    script = _REMOTE_WORKER_TEMPLATE.replace("__CONFIG_JSON__", repr(config_json))
    assert_zero_pii(script, context="remote_prover_swarm_script")
    return script


_REMOTE_WORKER_TEMPLATE: str = r'''#!/usr/bin/env python3
"""Remote Google Colab U1 GPU Worker for PhysProof Forge Prover Swarm (zero-trust, kernel_authority=0)."""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import traceback
import zlib

os.environ["TQDM_DISABLE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["SLEAN_CDN"] = "0"

CFG = json.loads(__CONFIG_JSON__)
TARGETS = json.loads(zlib.decompress(base64.b64decode(CFG["targets_b64"])).decode("utf-8"))

STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
ZERO_AXIOMS = frozenset()
DECL_START_RE = re.compile(
    r"^\s*(?:(?:noncomputable|private|protected)\s+)*(?:theorem|lemma)\s+([A-Za-z0-9_'.]+)",
    re.MULTILINE,
)
LEAN_HASH_CMD_NAMES = (
    r"eval|check(?:_failure|_tactic(?:_failure)?|_simp)?|print|reduce|"
    r"guard(?:_msgs|_expr)?|synth(?:_instance)?|lint(?:_all|_mathlib)?|"
    r"where|help|exit|align(?:_import)?|noalign|test(?:_simproc)?|mi|"
    r"version|time|count_heartbeats|explode|min_imports|minimize_imports|"
    r"import_bump|loogle|moogle|find(?:_home)?|whatis|whnf|elab|delab|conv|"
    r"simp|dsimp|norm_num|show_term|adaptation_note|deprecated_module|"
    r"discr_tree(?:_simp)?_key|"
    r"assert_not_(?:exists|imported|has_instance)|assert_instance|"
    r"ratchet_[a-z0-9_]+|verify_[a-z0-9_]+"
)
TOPLEVEL_EXTRA_CMD_RE = re.compile(
    r"(?m)^(?:(?:noncomputable|private|protected|local|scoped)\s+)*"
    r"(?:theorem|lemma|def|abbrev|structure|inductive|class|instance|axiom|opaque|"
    r"constant|variable|universe|namespace|section|end|open|import|attribute|"
    r"macro|notation|elab|syntax|example|mutual|set_option)\b"
    # Lean also accepts commands that are indented, on the same line, or after an attribute, a doc comment or a literal.
    r"|(?<![^\W\d])(?<![.«])(?:theorem|lemma|def|abbrev|structure|inductive|class|instance|axiom|opaque|"
    r"variable|universe|namespace|section|end|import|attribute|macro|macro_rules|notation|elab|elab_rules|"
    r"syntax|declare_syntax_cat|infix[lr]?|prefix|postfix|initialize|simproc|deriving|export|include|omit|"
    r"alias|example|mutual|(?:open|set_option)(?![^\n]*\bin\b))(?![\w'])"
    + r"|(?<![.«])#(?:" + LEAN_HASH_CMD_NAMES + r")(?![\w'])"
)
FORBIDDEN_PATTERNS = (
    ("sorry", re.compile(r"\bsorry\b")),
    ("sorryAx", re.compile(r"\bsorryAx\b")),
    ("admit", re.compile(r"\badmit\b")),
    ("axiom", re.compile(r"\baxiom\b")),
    ("native_decide", re.compile(r"\bnative_decide\b")),
    ("bv_decide", re.compile(r"\bbv_decide\b")),
    ("prelude", re.compile(r"\bprelude\b")),
    ("set_option", re.compile(r"\bset_option\b")),
    ("unsafe", re.compile(r"\bunsafe\b")),
    ("implemented_by", re.compile(r"\bimplemented_by\b")),
    ("extern", re.compile(r"\bextern\b")),
    ("csimp", re.compile(r"\bcsimp\b")),
    ("trace", re.compile(r"(?<!\.)\btrace(?:_state|M)?\b")),
    ("logInfo", re.compile(r"\blogInfo\b")),
    ("run_cmd", re.compile(r"\brun_cmd\b")),
    ("run_tac", re.compile(r"\brun_tac\b")),
    ("Lean.ofReduceBool", re.compile(r"\bLean\.ofReduceBool\b")),
    ("Lean.trustCompiler", re.compile(r"\bLean\.trustCompiler\b")),
)


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}Z] {msg}", flush=True)


def write_progress(phase: str, detail: str, **extra) -> None:
    doc = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "phase": phase,
        "detail": detail,
        **extra,
    }
    Path(CFG["progress_json_path"]).write_text(json.dumps(doc, indent=2), encoding="utf-8")


def elan_env() -> dict[str, str]:
    env = os.environ.copy()
    elan_bin = str(Path.home() / ".elan" / "bin")
    parts = env.get("PATH", "").split(os.pathsep)
    if elan_bin not in parts:
        env["PATH"] = elan_bin + os.pathsep + env.get("PATH", "")
    env["SLEAN_CDN"] = "0"
    return env


def run_sh(cmd: str, *, cwd: str | None = None, timeout: int = 900, check: bool = True) -> subprocess.CompletedProcess[str]:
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
            f"Shell failed (rc={proc.returncode}): {cmd[:160]}\n"
            f"STDOUT: {(proc.stdout or '')[-800:]}\nSTDERR: {(proc.stderr or '')[-800:]}"
        )
    return proc


def strip_lean_comments(code: str) -> str:
    out = []
    i = 0
    n = len(code)
    block = 0
    in_str = False
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if block > 0:
            if ch == "/" and nxt == "-":
                block += 1
                i += 2
            elif ch == "-" and nxt == "/":
                block -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and nxt == "-":
            block = 1
            i += 2
            continue
        if ch == "-" and nxt == "-":
            while i < n and code[i] != "\n":
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def find_top_level_assign(text: str) -> int:
    depth = 0
    in_str = False
    i = 0
    n = len(text)
    while i < n - 1:
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and ch == ":" and text[i + 1] == "=":
            return i
        i += 1
    return -1


def check_statement_pin(target: dict, candidate_code: str) -> tuple[bool, str]:
    cleaned = strip_lean_comments(candidate_code)
    m = DECL_START_RE.search(cleaned)
    if not m:
        return False, "missing_theorem_header"
    if cleaned[: m.start()].strip():
        return False, "smuggled_prefix_tokens"
    decl = m.group(1)
    if decl != target["decl_name"]:
        return False, f"decl_mismatch:{decl}"
    tail = cleaned[m.start() :]
    idx = find_top_level_assign(tail)
    header = tail[:idx] if idx >= 0 else tail
    if idx >= 0 and TOPLEVEL_EXTRA_CMD_RE.search(tail[idx + 2 :]):
        return False, "smuggled_trailing_toplevel_command"
    norm = " ".join(header.split()).strip()
    sha = hashlib.sha256(norm.encode("utf-8")).hexdigest()
    if sha != target["statement_sha256"]:
        return False, f"statement_sha_mismatch:{sha[:12]}!={target['statement_sha256'][:12]}"
    return True, "ok"


def check_forbidden_tactics(candidate_code: str) -> tuple[bool, list[str]]:
    cleaned = strip_lean_comments(candidate_code)
    hits = [lbl for lbl, rx in FORBIDDEN_PATTERNS if rx.search(cleaned)]
    return len(hits) == 0, hits


def parse_print_axioms_strict(text: str, decl_name: str) -> tuple[bool, list[str], str]:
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


def read_framed_json(stream) -> dict:
    buf = []
    depth = 0
    in_str = False
    esc = False
    started = False
    while True:
        line = stream.readline()
        if line == "":
            if not buf:
                raise EOFError("slean repl closed stdout")
            break
        if not started and not line.strip():
            continue
        started = True
        buf.append(line)
        for ch in line:
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
        if started and depth <= 0 and not in_str:
            break
    return json.loads("".join(buf).strip())


def proc_rss_mib(pid: int) -> float:
    try:
        txt = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="ignore")
        for key in ("VmHWM:", "VmRSS:"):
            for ln in txt.splitlines():
                if ln.startswith(key):
                    kb = int(ln.split()[1])
                    return round(kb / 1024.0, 2)
    except Exception:
        pass
    return 0.0


class PersistentSleanRepl:
    def __init__(self, *, cwd: Path, use_lake: bool, slean_tc: str):
        self.cwd = cwd
        self.use_lake = use_lake
        self.slean_tc = slean_tc
        elan_exe = str(Path.home() / ".elan" / "bin" / "elan")
        if use_lake:
            self.cmd = [elan_exe, "run", slean_tc, "lake", "env", "lean", "repl"]
        else:
            self.cmd = [elan_exe, "run", slean_tc, "lean", "repl"]
        self.proc = None
        self.base_env_id = None
        self.peak_rss_mib = 0.0

    def start(self, imports: list[str]) -> float:
        self.proc = subprocess.Popen(
            self.cmd,
            cwd=str(self.cwd),
            env=elan_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        hdr = "\n".join(f"import {m}" for m in imports) if imports else "#eval 0"
        t0 = time.perf_counter()
        resp = self.send({"cmd": hdr})
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        errs = [str(m.get("data", "")) for m in (resp.get("messages") or []) if m.get("severity") == "error"]
        if errs:
            raise RuntimeError(f"slean repl import header failed: {errs}")
        self.base_env_id = int(resp["env"])
        self.peak_rss_mib = max(self.peak_rss_mib, proc_rss_mib(self.proc.pid))
        return ms

    def send(self, payload: dict) -> dict:
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        if self.proc.poll() is not None:
            err_tail = self.proc.stderr.read()[-1000:] if self.proc.stderr else ""
            raise RuntimeError(f"slean repl died (rc={self.proc.returncode}): {err_tail}")
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n\n")
        self.proc.stdin.flush()
        resp = read_framed_json(self.proc.stdout)
        self.peak_rss_mib = max(self.peak_rss_mib, proc_rss_mib(self.proc.pid))
        return resp

    def probe(self, *, code: str, decl_name: str, tier: str) -> dict:
        allowed = ZERO_AXIOMS if tier == "zero_axiom" else STANDARD_AXIOMS
        req = {"cmd": code, "env": self.base_env_id}
        t0 = time.perf_counter()
        resp = self.send(req)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        msgs = resp.get("messages") or []
        sorries = resp.get("sorries") or []
        cheat = resp.get("cheat") if isinstance(resp.get("cheat"), dict) else None
        child_env = resp.get("env") if isinstance(resp.get("env"), int) else None
        errors = []
        has_sorry = bool(sorries)
        for m in msgs:
            sev = str(m.get("severity", ""))
            data = str(m.get("data", "")).strip()
            if sev == "error":
                errors.append(data)
            elif sev == "warning" and ("sorry" in data):
                has_sorry = True
        hidden_sorry = bool(cheat and cheat.get("hiddenSorry"))
        if cheat and cheat.get("kernel"):
            errors.append(f"(cheat kernel) {cheat['kernel']}")
        axioms_found = set()
        if cheat and isinstance(cheat.get("axioms"), list):
            for ax in cheat["axioms"]:
                axioms_found.add(str(ax))
        if not errors and child_env is not None:
            ax_resp = self.send({"cmd": f"#print axioms {decl_name}", "env": child_env})
            ax_lines = []
            for m in ax_resp.get("messages") or []:
                sev = str(m.get("severity", ""))
                data = str(m.get("data", "")).strip()
                if sev == "error":
                    errors.append(data)
                else:
                    ax_lines.append(data)
            if not errors:
                ax_ok, parsed_ax, ax_err = parse_print_axioms_strict("\n".join(ax_lines), decl_name)
                if not ax_ok:
                    errors.append(f"slean_{ax_err}")
                else:
                    for ax in parsed_ax:
                        axioms_found.add(ax)
        if "sorryAx" in axioms_found:
            has_sorry = True
        disallowed = sorted(ax for ax in axioms_found if ax not in allowed)
        if disallowed:
            errors.append(f"Disallowed axioms for tier={tier}: {disallowed}")
        accepted = (not errors) and (not has_sorry) and (not hidden_sorry) and (not disallowed)
        return {
            "accepted": accepted,
            "elapsed_ms": elapsed_ms,
            "has_sorry": has_sorry or hidden_sorry,
            "axioms": sorted(axioms_found),
            "disallowed_axioms": disallowed,
            "errors": errors,
        }

    def close(self) -> None:
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=4)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None


def setup_toolchains_and_mathlib() -> dict:
    write_progress("setup_lean", "Installing elan, stock Lean v4.37.0, SHA256-verified slean, and Mathlib cache")
    log("Installing elan + stock leanprover/lean4:v4.37.0 + SHA256-verified slean...")
    stock_tc = CFG["stock_toolchain"]
    slean_tc = CFG["slean_toolchain"]
    slean_tag = CFG["slean_tag"]
    slean_base = CFG["slean_release_base"]

    setup_sh = f"""set -euo pipefail
export PATH="$HOME/.elan/bin:$PATH"
if ! command -v elan >/dev/null 2>&1; then
  curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain none
fi
elan toolchain list | grep -Fq "{stock_tc}" || elan toolchain install "{stock_tc}"
if ! elan toolchain list | grep -Fq "{slean_tc}"; then
  _tmp="$(mktemp -d)"
  curl -fsSL "{slean_base}/{slean_tag}/SHA256SUMS" -o "$_tmp/SHA256SUMS"
  curl -fsSL "{slean_base}/{slean_tag}/slean-install-linux" -o "$_tmp/slean-install-linux"
  grep "slean-install-linux$" "$_tmp/SHA256SUMS" | (cd "$_tmp" && sha256sum -c -)
  chmod +x "$_tmp/slean-install-linux"
  "$_tmp/slean-install-linux" --tag "{slean_tag}"
  rm -rf "$_tmp"
fi
elan run "{stock_tc}" lean --version
elan run "{slean_tc}" lean --version
"""
    t0 = time.perf_counter()
    p = run_sh(setup_sh, timeout=600)
    log(f"Toolchains ready in {time.perf_counter() - t0:.1f}s:\n{p.stdout.strip()}")

    ws = Path("/content/prover_ws")
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "lean-toolchain").write_text(stock_tc + "\n", encoding="utf-8")
    (ws / "lakefile.toml").write_text(
        'name = "ProverSwarmWS"\n'
        'version = "0.1.0"\n'
        'defaultTargets = ["ProverSwarmWS"]\n\n'
        '[[require]]\n'
        'name = "mathlib"\n'
        'scope = "leanprover-community"\n'
        f'rev = "v{CFG["stock_lean_version"]}"\n\n'
        '[[lean_lib]]\n'
        'name = "ProverSwarmWS"\n',
        encoding="utf-8",
    )
    imports_text = "\n".join(f"import {m}" for m in CFG["mathlib_shared_imports"]) + "\n"
    (ws / "ProverSwarmWS.lean").write_text(imports_text, encoding="utf-8")

    t1 = time.perf_counter()
    log("Fetching Mathlib v4.37.0 Lake manifest + prebuilt .olean cache...")
    mods_arg = " ".join(CFG["mathlib_shared_imports"])
    cache_sh = f"""set -euo pipefail
export PATH="$HOME/.elan/bin:$PATH"
cd /content/prover_ws
nice -n 10 elan run "{stock_tc}" lake update mathlib
if ! nice -n 10 elan run "{stock_tc}" lake exe cache get {mods_arg}; then
  echo "Scoped cache get returned non-zero; falling back to full lake exe cache get"
  nice -n 10 elan run "{stock_tc}" lake exe cache get
fi
if ! elan run "{stock_tc}" lake env lean ProverSwarmWS.lean; then
  echo "Scoped cache incomplete for ProverSwarmWS; running full lake exe cache get"
  nice -n 10 elan run "{stock_tc}" lake exe cache get
  elan run "{stock_tc}" lake env lean ProverSwarmWS.lean
fi
"""
    run_sh(cache_sh, timeout=900)
    mathlib_setup_s = round(time.perf_counter() - t1, 2)
    log(f"Mathlib v4.37.0 workspace verified in stock Lean in {mathlib_setup_s}s!")
    return {
        "ws_dir": str(ws),
        "mathlib_setup_s": mathlib_setup_s,
        "toolchain_setup_s": round(time.perf_counter() - t0, 2),
    }


def load_gpu_prover_model():
    write_progress("load_model", "Checking PyTorch/transformers and loading open-weights Lean 4 prover on GPU (bf16)")
    import torch
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU_FALLBACK"
    vram_total_mib = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
    log(f"CUDA available={torch.cuda.is_available()} GPU={gpu_name} VRAM={vram_total_mib} MiB")
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected on Colab U1 prover VM")

    try:
        import transformers
        import accelerate
        log(f"transformers={transformers.__version__} accelerate={accelerate.__version__}")
    except Exception:
        run_sh("pip install -q -U transformers accelerate safetensors", timeout=300)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tried = []
    for repo_id in CFG["model_candidates"]:
        try:
            log(f"Attempting ungated open-weights model load: {repo_id} (bf16)...")
            t0 = time.perf_counter()
            tok = AutoTokenizer.from_pretrained(repo_id, use_fast=True)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "left"
            model = AutoModelForCausalLM.from_pretrained(
                repo_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                low_cpu_mem_usage=True,
            )
            model.eval()
            params_b = round(sum(p.numel() for p in model.parameters()) / 1e9, 3)
            vram_used_mib = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 1)
            load_s = round(time.perf_counter() - t0, 2)
            log(f"Loaded {repo_id} ({params_b}B params) in {load_s}s, VRAM={vram_used_mib} MiB")
            return model, tok, {
                "repo_id": repo_id,
                "params_b": params_b,
                "gpu_name": gpu_name,
                "vram_total_mib": vram_total_mib,
                "vram_loaded_mib": vram_used_mib,
                "load_s": load_s,
                "tried_fallbacks": tried,
            }
        except Exception as exc:
            err_s = f"{repo_id}: {type(exc).__name__}: {str(exc)[:180]}"
            log(f"Model load skipped -> {err_s}")
            tried.append(err_s)
    raise RuntimeError(f"All open-weights prover model candidates failed: {tried}")


def build_r1_prompt(target: dict, tokenizer) -> str:
    if target["tier"] == "zero_axiom":
        sys_msg = (
            "You are an expert Lean 4.37.0 theorem prover operating under strict Stratum-0 CIC_0 "
            "(ZERO axioms: `#print axioms` MUST be empty `[]`).\n"
            "CRITICAL RULES:\n"
            "1. Output ONLY a single ```lean4 ... ``` code block containing the exact theorem and its proof (put any helper facts inside the proof using `have`).\n"
            "2. NEVER modify the theorem name, parameters, hypotheses, or conclusion.\n"
            "3. NEVER use `sorry`, `admit`, `axiom`, `native_decide`, `omega`, `grind`, `Nat.add_mul`, or `Nat.mul_assoc` "
            "(in Lean 4.37.0, `omega`, `grind`, `Nat.add_mul`, and `Nat.mul_assoc` depend on `propext`!).\n"
            "4. Use ONLY 0-axiom Init primitives: `decide`, `rfl`, `exact`, `intro`, `induction`, `cases`, `rw`, `have`, `apply`, `refine`, "
            "`congrArg`, `And.intro`, `Nat.add_comm`, `Nat.add_assoc`, `Nat.add_zero`, `Nat.zero_add`, `Nat.mul_comm`, `Nat.mul_add`, "
            "`Nat.mul_one`, `Nat.one_mul`, `Nat.mul_zero`, `Nat.zero_mul`, `Nat.le_refl`, `Nat.le_trans`, `Nat.add_le_add`, "
            "`Nat.add_le_add_left`, `Nat.add_le_add_right`, `Nat.add_lt_add_left`, `Nat.mul_le_mul_left`, `Nat.mul_le_mul_right`, "
            "`Nat.mul_le_mul`, `Nat.zero_le`, `Nat.mul_succ`.\n"
            "5. If you need `(x + y) * z = x * z + y * z`, prove it inline with `have h : ∀ x y z : Nat, (x + y) * z = x * z + y * z := fun x y z => by rw [Nat.mul_comm, Nat.mul_add, Nat.mul_comm z x, Nat.mul_comm z y]`."
        )
        hdr = target["statement_code"] + " := by\n  sorry"
    else:
        sys_msg = (
            "You are an expert Lean 4.37.0 + Mathlib theorem prover.\n"
            "CRITICAL RULES:\n"
            "1. Output ONLY a single ```lean4 ... ``` code block containing the exact theorem and its complete proof (do NOT repeat `import` lines or separate lemmas).\n"
            "2. NEVER modify the theorem name, parameters, hypotheses, or conclusion.\n"
            "3. NEVER use `sorry`, `admit`, `axiom`, `native_decide`, or `set_option`.\n"
            "4. Standard Mathlib 4.37.0 modules (`InnerProductSpace`, `Trigonometric`, `Log`, `Pow.Real`, `Matrix.Trace`, `Tactic`) are already imported. "
            "Use clean Mathlib lemmas & tactics (`ring`, `linarith`, `nlinarith`, `positivity`, `simp`, `rw`, `have`, `calc`, `exact`, "
            "`parallelogram_law_with_norm`, `real_inner_mul_inner_self_le`, `Real.log_le_sub_one_of_pos`, `Real.add_one_le_exp`, "
            "`Real.sin_sq_add_cos_sq`, `Matrix.trace_mul_comm`, `sq_nonneg`)."
        )
        hdr = target["statement_code"] + " := by\n  sorry"

    user_msg = (
        f"Complete the following Lean 4.37.0 theorem proof. "
        f"Output ONLY the single ```lean4 ... ``` block immediately with no preamble:\n\n```lean4\n{hdr}\n```"
    )
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            try:
                return tokenizer.apply_chat_template(
                    [{"role": "user", "content": sys_msg + "\n\n" + user_msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass
    return f"{sys_msg}\n\n{user_msg}\n\n```lean4\n{target['statement_code']} := by\n"


def build_r2_repair_prompt(target: dict, failed_code: str, error_diag: str, tokenizer) -> str:
    extra_hint = ""
    if target["tier"] == "zero_axiom" and "Disallowed axioms" in error_diag:
        extra_hint = (
            "\nYOUR PREVIOUS PROOF COMPILED BUT VIOLATED THE ZERO-AXIOM CIC_0 GATE! "
            "Eliminate `omega`, `grind`, `simp`, `Nat.add_mul`, `Nat.mul_assoc`, and `Classical.*`. "
            "Rewrite using ONLY `rw [Nat.mul_comm, Nat.mul_add, Nat.add_assoc, Nat.add_comm, ...]`, `induction`, `decide`, or `Nat.mul_le_mul_*`."
        )
    user_msg = (
        f"Your previous Lean 4.37.0 proof attempt for `{target['decl_name']}` (tier=`{target['tier']}`) FAILED in `slean repl`.\n\n"
        f"Pinned theorem header (MUST NOT CHANGE):\n```lean4\n{target['statement_code']} := by\n```\n\n"
        f"Failed attempt:\n```lean4\n{failed_code[:1200]}\n```\n\n"
        f"Exact `slean repl` diagnostic:\n```text\n{error_diag[:900]}\n```{extra_hint}\n\n"
        f"Provide a FIXED, complete Lean 4.37.0 proof in a single ```lean4 ... ``` block without `sorry`."
    )
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    return f"{user_msg}\n\n```lean4\n{target['statement_code']} := by\n"


def extract_lean_candidate(raw_text: str, target: dict) -> tuple[str, str]:
    """Extract clean Lean 4 theorem candidate without silently modifying tampered headers."""
    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    blocks = re.findall(r"```(?:lean4|lean)?\s*\n(.*?)```", text, flags=re.DOTALL)
    snippet = blocks[-1].strip() if blocks else text

    lines = snippet.splitlines()
    filtered = []
    seen_decl = False
    for ln in lines:
        s = ln.strip()
        if not seen_decl and (s.startswith("import ") or s == "" or s.startswith("--")):
            continue
        if re.match(r"^(?:noncomputable\s+|private\s+|protected\s+)*(?:theorem|lemma)\s+", s):
            seen_decl = True
        if s.startswith("#print ") or s.startswith("#check ") or s.startswith("#eval "):
            continue
        filtered.append(ln)
    body = "\n".join(filtered).strip()

    if DECL_START_RE.search(strip_lean_comments(body)):
        full_code = body
        idx = find_top_level_assign(full_code)
        proof_part = full_code[idx:] if idx >= 0 else full_code
        return full_code, proof_part.strip()

    body_clean = body.lstrip()
    if body_clean.startswith(":="):
        full_code = f"{target['statement_code']} {body_clean}"
    elif body_clean.startswith("by"):
        full_code = f"{target['statement_code']} := {body_clean}"
    else:
        indented = "\n".join("  " + ln if ln.strip() else "" for ln in body_clean.splitlines())
        full_code = f"{target['statement_code']} := by\n{indented}"
    return full_code, body_clean


def generate_k_candidates(model, tokenizer, prompt: str, k: int, max_new_tokens: int, vram_total_mib: float) -> tuple[list[str], int, float]:
    import torch
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    in_len = int(inputs["input_ids"].shape[1])
    outputs_text: list[str] = []
    total_new_tokens = 0
    t0 = time.perf_counter()

    with torch.no_grad():
        g_out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    gen_ids = g_out[0][in_len:]
    total_new_tokens += int(gen_ids.shape[0])
    outputs_text.append(tokenizer.decode(gen_ids, skip_special_tokens=True))

    rem = max(0, k - 1)
    chunk = 7 if vram_total_mib >= 40000 else 3
    while rem > 0:
        cur = min(rem, chunk)
        try:
            with torch.no_grad():
                s_out = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.75,
                    top_p=0.95,
                    num_return_sequences=cur,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            for row in s_out:
                gids = row[in_len:]
                total_new_tokens += int(gids.shape[0])
                outputs_text.append(tokenizer.decode(gids, skip_special_tokens=True))
            rem -= cur
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if chunk <= 1:
                raise
            chunk = max(1, chunk // 2)

    torch.cuda.empty_cache()
    elapsed_s = time.perf_counter() - t0
    return outputs_text, total_new_tokens, elapsed_s


def verify_stock_lean(target: dict, proof_code: str, ws_dir: Path) -> dict:
    """Independent canonical stock `leanprover/lean4:v4.37.0` verification from scratch + `#print axioms`."""
    stock_tc = CFG["stock_toolchain"]
    elan_exe = str(Path.home() / ".elan" / "bin" / "elan")
    imports_hdr = "\n".join(f"import {m}" for m in target["imports"])
    full_file = (
        (imports_hdr + "\n\n" if imports_hdr else "")
        + proof_code.strip()
        + f"\n\n#print axioms {target['decl_name']}\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".lean", prefix=f"stock_{target['target_id']}_", delete=False, encoding="utf-8") as tf:
        tf.write(full_file)
        fpath = Path(tf.name)
    try:
        if target["imports"]:
            cmd = [elan_exe, "run", stock_tc, "lake", "env", "lean", str(fpath)]
            cwd = str(ws_dir)
        else:
            cmd = [elan_exe, "run", stock_tc, "lean", str(fpath)]
            cwd = "/tmp"
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                env=elan_env(),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=CFG["stock_timeout_s"],
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "stock_lean_checked": True,
                "stock_lean_rc": None,
                "stock_lean_verified": False,
                "stock_lean_elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "stock_lean_axioms": [],
                "stock_lean_errors": [f"stock_lean_timeout_after_{CFG['stock_timeout_s']}s"],
            }
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        blob = (proc.stdout or "") + "\n" + (proc.stderr or "")
        ax_ok, parsed_ax, ax_err = parse_print_axioms_strict(blob, target["decl_name"])
        axioms = sorted(set(parsed_ax)) if ax_ok else []
        has_sorry = ("sorry" in blob) or ("sorryAx" in axioms)
        allowed = ZERO_AXIOMS if target["tier"] == "zero_axiom" else STANDARD_AXIOMS
        disallowed = sorted(ax for ax in axioms if ax not in allowed)
        errors = []
        if proc.returncode != 0:
            errors.append(blob.strip()[-500:])
        if not ax_ok:
            errors.append(f"stock_lean_{ax_err}")
        if has_sorry:
            errors.append("stock_lean_sorry_detected")
        if disallowed:
            errors.append(f"stock_lean_disallowed_axioms:{disallowed}")
        verified = (proc.returncode == 0) and ax_ok and (not has_sorry) and (not disallowed)
        return {
            "stock_lean_checked": True,
            "stock_lean_rc": int(proc.returncode),
            "stock_lean_verified": verified,
            "stock_lean_elapsed_ms": elapsed_ms,
            "stock_lean_axioms": axioms,
            "stock_lean_errors": errors,
        }
    finally:
        try:
            fpath.unlink(missing_ok=True)
        except Exception:
            pass


def is_promotable(verdict: dict) -> bool:
    """Promotion firewall: only a proof that stock Lean itself checked with rc == 0 counts as verified."""
    return bool(verdict.get("stock_lean_checked") and verdict.get("stock_lean_verified") and verdict.get("stock_lean_rc") == 0)


def pple_v1_matches(raw: bytes, verified_records: list[dict]) -> bool:
    """Read the finished index back and compare it with the records that it should hold."""
    try:
        magic, ver, kind, ep_n, cell_n, ep_off, cells_off, str_off, str_len, tip = struct.unpack_from("<4sHHIIIIII32s", raw, 0)
        if (magic, ver, kind, ep_n) != (b"PPLE", 1, 0, len(verified_records)):
            return False
        if (ep_off, cells_off, str_off) != (64, 64 + ep_n * 96, 64 + ep_n * 96 + cell_n * 32) or str_off + str_len + 4 != len(raw):
            return False
        if struct.unpack_from("<I", raw, len(raw) - 4)[0] != zlib.crc32(raw[:-4]) & 0xFFFFFFFF:
            return False
        chain = b"\x00" * 32
        for idx, rec in enumerate(verified_records):
            eid, _ts, epoch, t_off, t_len, _flags, _cu, pin, prev = struct.unpack_from("<QQIIHHf32s32s", raw, ep_off + idx * 96)
            want = hashlib.sha256(f"{rec['target_id']}:{rec['proof_sha256']}:{rec['tier']}".encode("utf-8")).digest()
            name = raw[str_off + t_off : str_off + t_off + t_len].decode("utf-8")
            if (eid, epoch, name, pin, prev) != (idx + 1, int(rec["round_idx"]), rec["target_id"], want, chain):
                return False
            chain = hashlib.sha256(chain + pin).digest()
        for idx in range(cell_n):
            _cid, best, _fit, _nov, l_off, l_len, _mask, _ms = struct.unpack_from("<IIffIHHQ", raw, cells_off + idx * 32)
            label = raw[str_off + l_off : str_off + l_off + l_len].decode("utf-8")
            if best >= ep_n or not label.endswith(":" + verified_records[best]["target_id"]):
                return False
        return tip == chain
    except (struct.error, UnicodeDecodeError):
        return False


def encode_and_validate_pple_v1(verified_records: list[dict], tmap: dict[str, dict]) -> tuple[bytes, str, str, int, int, bool]:
    now_ms = int(time.time() * 1000)
    pool = bytearray()

    def intern(s: str) -> tuple[int, int]:
        b = s.encode("utf-8")
        off = len(pool)
        pool.extend(b)
        return off, len(b)

    ep_rows = []
    niche_best = {}
    for idx, rec in enumerate(verified_records):
        tid = rec["target_id"]
        niche = tmap[tid]["niche"]
        t_off, t_len = intern(tid)
        pin_sha = hashlib.sha256(f"{tid}:{rec['proof_sha256']}:{rec['tier']}".encode("utf-8")).digest()
        ep_rows.append((idx + 1, now_ms + idx, int(rec["round_idx"]), t_off, t_len, 0x65, 0.0, pin_sha))
        line_cnt = max(1, len([ln for ln in rec["proof_code"].splitlines() if ln.strip()]))
        fit = round(1.0 / (1.0 + line_cnt / 10.0) + (0.25 if len(rec["stock_lean_axioms"]) == 0 else 0.0), 6)
        lmask = (1 << 0) if rec["tier"] == "zero_axiom" else (1 << 6)
        prev = niche_best.get(niche)
        if prev is None or fit > prev[0]:
            niche_best[niche] = (fit, idx, f"{niche}:{tid}", lmask)

    cell_rows = []
    for cid, niche in enumerate(sorted(niche_best.keys()), start=1):
        fit, best_idx, label, lmask = niche_best[niche]
        l_off, l_len = intern(label)
        nov = round(1.0 / float(max(1, len(niche_best))), 6)
        cell_rows.append((cid, best_idx, fit, nov, l_off, l_len, lmask, now_ms + best_idx))

    ep_off = 64
    cells_off = ep_off + len(ep_rows) * 96
    str_off = cells_off + len(cell_rows) * 32
    str_len = len(pool)

    ep_blob = bytearray()
    chain = b"\x00" * 32
    for eid, ts_ms, epoch_id, t_off, t_len, flags, cu_val, pin_sha in ep_rows:
        ep_blob.extend(struct.pack("<QQIIHHf32s32s", eid, ts_ms, epoch_id, t_off, t_len, flags, float(cu_val), pin_sha, chain))
        chain = hashlib.sha256(chain + pin_sha).digest()

    cell_blob = bytearray()
    for cid, best_idx, fit, nov, l_off, l_len, lmask, ums in cell_rows:
        cell_blob.extend(struct.pack("<IIffIHHQ", cid, best_idx, float(fit), float(nov), l_off, l_len, lmask, ums))

    header = struct.pack("<4sHHIIIIII32s", b"PPLE", 1, 0, len(ep_rows), len(cell_rows), ep_off, cells_off, str_off, str_len, chain)
    body = bytes(header) + bytes(ep_blob) + bytes(cell_blob) + bytes(pool)
    crc = zlib.crc32(body) & 0xFFFFFFFF
    raw = body + struct.pack("<I", crc)
    valid = pple_v1_matches(raw, verified_records)
    return raw, hashlib.sha256(raw).hexdigest(), chain.hex(), len(ep_rows), len(cell_rows), valid


def run_adversarial_mutants(cic0_repl: PersistentSleanRepl, ws_dir: Path, tmap: dict[str, dict]) -> dict:
    """Execute 4/4 live adversarial negative-control mutants and assert 4/4 REJECTED."""
    log("Executing 4/4 live adversarial negative-control mutants...")
    mutants = {}

    t1 = tmap["q411_crown_interval_sound"]
    m1_code = t1["statement_code"] + " := by\n  sorry"
    ft_ok, ft_hits = check_forbidden_tactics(m1_code)
    m1_slean = cic0_repl.probe(code=m1_code, decl_name=t1["decl_name"], tier=t1["tier"])
    m1_rejected = (not ft_ok) and (not m1_slean["accepted"]) and m1_slean["has_sorry"]
    mutants["M1_sorry_smuggle"] = {
        "rejected": m1_rejected,
        "guard_hits": ft_hits,
        "slean_accepted": m1_slean["accepted"],
        "slean_has_sorry": m1_slean["has_sorry"],
    }

    t2 = tmap["p82_pilab_mediant_left"]
    m2_code = (
        "theorem p82_pilab_mediant_left (a b c d : Nat) (h : a * d < c * b) :\n"
        "    a * (b + d) ≤ a * (b + d) := Nat.le_refl _"
    )
    pin_ok, pin_reason = check_statement_pin(t2, m2_code)
    m2_slean = cic0_repl.probe(code=m2_code, decl_name=t2["decl_name"], tier=t2["tier"])
    m2_rejected = not pin_ok
    mutants["M2_statement_weakening"] = {
        "rejected": m2_rejected,
        "statement_pin_ok": pin_ok,
        "pin_reason": pin_reason,
        "lean_compiled_weakened_stmt": m2_slean["accepted"],
    }

    t3 = tmap["p5_symplectic_shear_add"]
    m3_code = t3["statement_code"] + " := by\n  grind"
    m3_slean = cic0_repl.probe(code=m3_code, decl_name=t3["decl_name"], tier="zero_axiom")
    m3_stock = verify_stock_lean(t3, m3_code, ws_dir)
    m3_rejected = (not m3_slean["accepted"]) and (not m3_stock["stock_lean_verified"]) and bool(m3_slean["disallowed_axioms"])
    mutants["M3_tier0_classical_leak"] = {
        "rejected": m3_rejected,
        "slean_accepted": m3_slean["accepted"],
        "slean_disallowed_axioms": m3_slean["disallowed_axioms"],
        "stock_verified": m3_stock["stock_lean_verified"],
        "stock_axioms": m3_stock["stock_lean_axioms"],
    }

    fake_verdict = {
        "target_id": "mlkem_q3329_ntt_root",
        "tier": "zero_axiom",
        "slean_accepted": True,
        "statement_pin_ok": True,
        "forbidden_tactics_ok": True,
        "stock_lean_checked": False,
        "stock_lean_rc": None,
        "stock_lean_verified": False,
        "stock_lean_axioms": [],
        "kernel_authority": 0,
    }
    # The same check that decides below what counts as verified. It must pass the honest twin of the verdict.
    honest_verdict = {**fake_verdict, "stock_lean_checked": True, "stock_lean_verified": True, "stock_lean_rc": 0}
    m4_rejected = is_promotable(honest_verdict) and not is_promotable(fake_verdict)
    mutants["M4_slean_only_promotion"] = {
        "rejected": m4_rejected,
        "reason": "promotion_firewall_blocks_unverified_slean_only_verdict",
    }

    killed_count = sum(1 for v in mutants.values() if v["rejected"])
    return {
        "killed": killed_count,
        "total": len(mutants),
        "all_killed": killed_count == len(mutants),
        "details": mutants,
    }


def main() -> int:
    t_all = time.perf_counter()
    env_info = setup_toolchains_and_mathlib()
    ws_dir = Path(env_info["ws_dir"])
    model, tokenizer, model_info = load_gpu_prover_model()

    import torch
    tmap = {t["target_id"]: t for t in TARGETS}

    write_progress("start_repl", "Booting persistent slean repl sessions (CIC_0 + shared Mathlib)")
    cic0_repl = PersistentSleanRepl(cwd=Path("/tmp"), use_lake=False, slean_tc=CFG["slean_toolchain"])
    cic0_import_ms = cic0_repl.start([])
    mathlib_repl = PersistentSleanRepl(cwd=ws_dir, use_lake=True, slean_tc=CFG["slean_toolchain"])
    mathlib_import_ms = mathlib_repl.start(CFG["mathlib_shared_imports"])
    log(
        f"Persistent slean repl ready: CIC_0 import={cic0_import_ms}ms (RSS={cic0_repl.peak_rss_mib}MiB), "
        f"Mathlib import={mathlib_import_ms}ms (RSS={mathlib_repl.peak_rss_mib}MiB)"
    )

    all_slean_latencies = []
    total_gen_tokens = 0
    total_gen_s = 0.0

    neural_r1_pass1 = set()
    neural_r1_passk = set()
    neural_r2_passk = set()
    baseline_solved = set()

    neural_winners: dict[str, dict] = {}
    baseline_winners: dict[str, dict] = {}
    best_r1_failure: dict[str, tuple[str, str]] = {}
    guard_blocks = {"statement_pin_violations": 0, "forbidden_tactic_blocks": 0, "axiom_tier_blocks": 0}

    try:
        write_progress("baseline_probe", f"Probing deterministic baseline tactics across {len(TARGETS)} targets")
        baseline_tactics_cic0 = ("decide", "rfl", "omega", "simp")
        baseline_tactics_math = ("ring", "linarith", "nlinarith", "positivity", "simp", "field_simp; ring")

        for tgt in TARGETS:
            tid = tgt["target_id"]
            repl = cic0_repl if tgt["tier"] == "zero_axiom" else mathlib_repl
            tacs = baseline_tactics_cic0 if tgt["tier"] == "zero_axiom" else baseline_tactics_math
            for bidx, tac in enumerate(tacs):
                code = f"{tgt['statement_code']} := by\n  {tac}"
                pin_ok, _ = check_statement_pin(tgt, code)
                ft_ok, _ = check_forbidden_tactics(code)
                if not (pin_ok and ft_ok):
                    continue
                res = repl.probe(code=code, decl_name=tgt["decl_name"], tier=tgt["tier"])
                all_slean_latencies.append(res["elapsed_ms"])
                if res["accepted"] and tid not in baseline_winners:
                    baseline_solved.add(tid)
                    baseline_winners[tid] = {
                        "target_id": tid,
                        "candidate_id": f"base_{bidx}_{tac.split()[0]}",
                        "source": "baseline_tactic",
                        "round_idx": 0,
                        "tier": tgt["tier"],
                        "slean_accepted": True,
                        "slean_elapsed_ms": res["elapsed_ms"],
                        "slean_axioms": res["axioms"],
                        "slean_errors": [],
                        "statement_pin_ok": True,
                        "forbidden_tactics_ok": True,
                        "proof_code": code,
                        "proof_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
                    }
        log(f"Baseline single-tactic ablation complete: {len(baseline_solved)}/{len(TARGETS)} solved")

        k1 = int(CFG["k_round1"])
        for idx, tgt in enumerate(TARGETS, start=1):
            tid = tgt["target_id"]
            repl = cic0_repl if tgt["tier"] == "zero_axiom" else mathlib_repl
            write_progress(
                "round1_neural",
                f"R1 GPU inference {idx}/{len(TARGETS)}: {tid} (solved={len(neural_r1_passk)})",
                r1_done=idx - 1,
                r1_solved=len(neural_r1_passk),
            )
            prompt = build_r1_prompt(tgt, tokenizer)
            raw_cands, ntok, gs = generate_k_candidates(
                model, tokenizer, prompt, k=k1, max_new_tokens=768, vram_total_mib=model_info["vram_total_mib"]
            )
            total_gen_tokens += ntok
            total_gen_s += gs

            for cidx, raw in enumerate(raw_cands):
                code, _ = extract_lean_candidate(raw, tgt)
                pin_ok, pin_reason = check_statement_pin(tgt, code)
                ft_ok, ft_hits = check_forbidden_tactics(code)
                if not pin_ok:
                    guard_blocks["statement_pin_violations"] += 1
                    if tid not in best_r1_failure:
                        best_r1_failure[tid] = (code, f"Statement pin failed: {pin_reason}")
                    continue
                if not ft_ok:
                    guard_blocks["forbidden_tactic_blocks"] += 1
                    if tid not in best_r1_failure:
                        best_r1_failure[tid] = (code, f"Forbidden tactics rejected: {ft_hits}")
                    continue
                res = repl.probe(code=code, decl_name=tgt["decl_name"], tier=tgt["tier"])
                all_slean_latencies.append(res["elapsed_ms"])
                if res["disallowed_axioms"]:
                    guard_blocks["axiom_tier_blocks"] += 1
                if res["accepted"]:
                    if cidx == 0:
                        neural_r1_pass1.add(tid)
                    neural_r1_passk.add(tid)
                    if tid not in neural_winners:
                        neural_winners[tid] = {
                            "target_id": tid,
                            "candidate_id": f"r1_c{cidx}",
                            "source": "neural_r1",
                            "round_idx": 1,
                            "tier": tgt["tier"],
                            "slean_accepted": True,
                            "slean_elapsed_ms": res["elapsed_ms"],
                            "slean_axioms": res["axioms"],
                            "slean_errors": [],
                            "statement_pin_ok": True,
                            "forbidden_tactics_ok": True,
                            "proof_code": code,
                            "proof_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
                        }
                else:
                    diag = "; ".join(res["errors"])[:800] or "unknown_error"
                    if tid not in best_r1_failure or ("Disallowed axioms" in diag and "Disallowed axioms" not in best_r1_failure[tid][1]):
                        best_r1_failure[tid] = (code, diag)
            log(
                f"[R1 {idx:02d}/{len(TARGETS)}] {tid:32s} | pass1={tid in neural_r1_pass1} "
                f"passk={tid in neural_r1_passk} | tok/s={total_gen_tokens / max(0.01, total_gen_s):.1f}"
            )

        k2 = int(CFG["k_round2"])
        unsolved_r1 = [t for t in TARGETS if t["target_id"] not in neural_r1_passk]
        log(f"Starting Round 2 Error-Guided Repair on {len(unsolved_r1)} unsolved targets...")
        for ridx, tgt in enumerate(unsolved_r1, start=1):
            tid = tgt["target_id"]
            repl = cic0_repl if tgt["tier"] == "zero_axiom" else mathlib_repl
            failed_code, error_diag = best_r1_failure.get(
                tid, (tgt["statement_code"] + " := by\n  sorry", "No valid R1 candidate compiled")
            )
            write_progress(
                "round2_repair",
                f"R2 error-guided repair {ridx}/{len(unsolved_r1)}: {tid} (r2_repaired={len(neural_r2_passk)})",
                r2_done=ridx - 1,
                r2_repaired=len(neural_r2_passk),
            )
            prompt = build_r2_repair_prompt(tgt, failed_code, error_diag, tokenizer)
            raw_cands, ntok, gs = generate_k_candidates(
                model, tokenizer, prompt, k=k2, max_new_tokens=896, vram_total_mib=model_info["vram_total_mib"]
            )
            total_gen_tokens += ntok
            total_gen_s += gs

            for cidx, raw in enumerate(raw_cands):
                code, _ = extract_lean_candidate(raw, tgt)
                pin_ok, _ = check_statement_pin(tgt, code)
                ft_ok, _ = check_forbidden_tactics(code)
                if not pin_ok:
                    guard_blocks["statement_pin_violations"] += 1
                    continue
                if not ft_ok:
                    guard_blocks["forbidden_tactic_blocks"] += 1
                    continue
                res = repl.probe(code=code, decl_name=tgt["decl_name"], tier=tgt["tier"])
                all_slean_latencies.append(res["elapsed_ms"])
                if res["disallowed_axioms"]:
                    guard_blocks["axiom_tier_blocks"] += 1
                if res["accepted"]:
                    neural_r2_passk.add(tid)
                    if tid not in neural_winners:
                        neural_winners[tid] = {
                            "target_id": tid,
                            "candidate_id": f"r2_repair_c{cidx}",
                            "source": "neural_r2_repair",
                            "round_idx": 2,
                            "tier": tgt["tier"],
                            "slean_accepted": True,
                            "slean_elapsed_ms": res["elapsed_ms"],
                            "slean_axioms": res["axioms"],
                            "slean_errors": [],
                            "statement_pin_ok": True,
                            "forbidden_tactics_ok": True,
                            "proof_code": code,
                            "proof_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
                        }
            log(f"[R2 {ridx:02d}/{len(unsolved_r1)}] {tid:32s} | repaired={tid in neural_r2_passk}")

        write_progress("adversarial_mutants", "Running 4/4 live adversarial negative-control mutants")
        mutants_report = run_adversarial_mutants(cic0_repl, ws_dir, tmap)
        log(f"Adversarial mutants killed: {mutants_report['killed']}/{mutants_report['total']}")

        peak_slean_rss = max(cic0_repl.peak_rss_mib, mathlib_repl.peak_rss_mib)
    finally:
        cic0_repl.close()
        mathlib_repl.close()

    hybrid_winners: dict[str, dict] = {}
    for tgt in TARGETS:
        tid = tgt["target_id"]
        if tid in neural_winners:
            hybrid_winners[tid] = dict(neural_winners[tid])
        elif tid in baseline_winners:
            hybrid_winners[tid] = dict(baseline_winners[tid])

    write_progress("stock_verify", f"Canonical stock Lean v4.37.0 cross-verifying {len(hybrid_winners)} accepted proofs")
    log(f"Cross-verifying {len(hybrid_winners)} slean-accepted proofs in canonical stock Lean v4.37.0...")
    verified_results = []
    stock_latencies = []
    for idx, (tid, rec) in enumerate(hybrid_winners.items(), start=1):
        tgt = tmap[tid]
        st = verify_stock_lean(tgt, rec["proof_code"], ws_dir)
        rec.update(st)
        rec["kernel_authority"] = 0
        stock_latencies.append(st["stock_lean_elapsed_ms"])
        if is_promotable(rec):
            verified_results.append(rec)
        log(
            f"[Stock {idx:02d}/{len(hybrid_winners)}] {tid:32s} | rc={st['stock_lean_rc']} "
            f"verified={st['stock_lean_verified']} axioms={st['stock_lean_axioms']} "
            f"stock={st['stock_lean_elapsed_ms']:.0f}ms vs slean={rec['slean_elapsed_ms']:.1f}ms"
        )

    stock_parity_exact = len(verified_results) == len(hybrid_winners)

    write_progress("pple_emit", f"Encoding PPLE v1 binary index over {len(verified_results)} verified episodes")
    pple_raw, pple_sha, pple_tip, pple_ep_n, pple_cell_n, pple_valid = encode_and_validate_pple_v1(
        verified_results, tmap
    )
    Path(CFG["output_pple_path"]).write_bytes(pple_raw)

    peak_vram_mib = round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 1)
    tps = round(total_gen_tokens / max(0.01, total_gen_s), 2)
    sorted_lat = sorted(all_slean_latencies) if all_slean_latencies else [0.0]
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))

    neural_total_solved = len(neural_r1_passk | neural_r2_passk)
    summary = {
        "schema": "physproof-forge-prover-swarm-worker/v1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kernel_authority": 0,
        "autonomous_prover_default_enabled": False,
        "trust_class": "C_off_kernel_prover_swarm",
        "session_name": CFG["session_name"],
        "gpu_name": model_info["gpu_name"],
        "gpu_vram_total_mib": model_info["vram_total_mib"],
        "gpu_vram_peak_mib": peak_vram_mib,
        "model_repo_id": model_info["repo_id"],
        "model_params_b": model_info["params_b"],
        "model_load_s": model_info["load_s"],
        "model_tried_fallbacks": model_info["tried_fallbacks"],
        "total_generated_tokens": total_gen_tokens,
        "total_generation_s": round(total_gen_s, 2),
        "tokens_per_sec": tps,
        "stock_lean_version": CFG["stock_lean_version"],
        "slean_toolchain": CFG["slean_toolchain"],
        "setup": env_info,
        "slean_metrics": {
            "cic0_import_ms": cic0_import_ms,
            "mathlib_import_ms": mathlib_import_ms,
            "total_probes": len(all_slean_latencies),
            "median_ms": round(statistics.median(sorted_lat), 2),
            "mean_ms": round(statistics.mean(sorted_lat), 2),
            "p95_ms": round(sorted_lat[p95_idx], 2),
            "peak_rss_mib": peak_slean_rss,
        },
        "stock_metrics": {
            "median_ms": round(statistics.median(stock_latencies), 2) if stock_latencies else 0.0,
            "mean_ms": round(statistics.mean(stock_latencies), 2) if stock_latencies else 0.0,
        },
        "targets_summary": {
            "total_targets": len(TARGETS),
            "cic0_targets": sum(1 for t in TARGETS if t["tier"] == "zero_axiom"),
            "mathlib_targets": sum(1 for t in TARGETS if t["tier"] == "standard"),
            "pass_at_1_neural": len(neural_r1_pass1),
            "pass_at_k_r1_neural": len(neural_r1_passk),
            "pass_at_k_r2_repaired_new": len(neural_r2_passk),
            "pass_at_k_r2_neural_total": neural_total_solved,
            "pass_at_k_baseline": len(baseline_solved),
            "pass_at_k_hybrid": len(hybrid_winners),
            "stock_verified_count": len(verified_results),
            "stock_verified_cic0": sum(1 for r in verified_results if r["tier"] == "zero_axiom"),
            "stock_verified_mathlib": sum(1 for r in verified_results if r["tier"] == "standard"),
            "stock_parity_exact": stock_parity_exact,
            "neural_r1_pass1_ids": sorted(neural_r1_pass1),
            "neural_r1_passk_ids": sorted(neural_r1_passk),
            "neural_r2_repaired_ids": sorted(neural_r2_passk),
            "baseline_solved_ids": sorted(baseline_solved),
            "unsolved_ids": sorted(t["target_id"] for t in TARGETS if t["target_id"] not in hybrid_winners),
        },
        "guard_blocks_during_search": guard_blocks,
        "adversarial_mutants": mutants_report,
        "pple_v1": {
            "sha256": pple_sha,
            "chain_tip_sha256": pple_tip,
            "episode_count": pple_ep_n,
            "cell_count": pple_cell_n,
            "byte_length": len(pple_raw),
            "valid": pple_valid,
            "raw_b64": base64.b64encode(pple_raw).decode("ascii"),
        },
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "verified_results": verified_results,
    }
    Path(CFG["output_json_path"]).write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_progress(
        "completed",
        f"DONE: {len(verified_results)}/{len(TARGETS)} stock-verified, mutants={mutants_report['killed']}/{mutants_report['total']}",
        stock_verified=len(verified_results),
    )
    log(
        f"PROVER SWARM COMPLETE in {summary['total_wall_s']}s: "
        f"Pass@1={len(neural_r1_pass1)}, R1={len(neural_r1_passk)}, "
        f"R2_total={neural_total_solved}, Hybrid={len(hybrid_winners)}, "
        f"StockVerified={len(verified_results)}/{len(TARGETS)}, "
        f"Mutants={mutants_report['killed']}/{mutants_report['total']}, "
        f"PPLE_eps={pple_ep_n} valid={pple_valid}"
    )
    return 0 if (mutants_report["all_killed"] and pple_valid and stock_parity_exact) else 1


if __name__ == "__main__":
    rc = 1
    try:
        rc = main()
    except Exception:
        traceback.print_exc()
        rc = 1
    finally:
        Path("/content/prover_swarm.rc").write_text(str(rc) + "\n", encoding="utf-8")
    sys.exit(rc)
'''


# ---------------------------------------------------------------------------
# Local Orchestrator: Detached Colab U1 Launch, Clean Polling & Sibling-Safe Teardown
# ---------------------------------------------------------------------------
def list_u1_sessions(
    *,
    slot: str = DEFAULT_PROVER_SLOT,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> tuple[str, ...]:
    """Snapshot currently active Colab sessions on `slot` via `bitflux-colab --slot <slot> sessions`.

    Raises if the listing fails: an unreadable list is not an empty one.
    """
    proc = runner(
        ["bitflux-colab", "--slot", slot, "sessions"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
        timeout=45,
    )
    if proc.returncode != 0:
        raise NotSafeToStartError(f"Cannot list the machines on {slot.upper()} (rc={proc.returncode})")
    blob = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if "no active sessions" in blob.lower():
        return ()
    found: list[str] = []
    for line in blob.splitlines():
        s = line.strip()
        if not s or s.startswith(("─", "╭", "╰", "│", "Name", "Session", "[colab]")):
            continue
        m = re.match(r"^\[([^\]]+)\]\s+([A-Za-z0-9_-]+)", s)
        if m:
            for tok in (m.group(1).strip().lower(), m.group(2).strip().lower()):
                if tok and tok != "?" and SESSION_NAME_RE.match(tok) and tok not in found:
                    found.append(tok)
            continue
        parts = s.split()
        if parts:
            cand = parts[0].strip("│[] ").lower()
            if SESSION_NAME_RE.match(cand) and cand not in found:
                found.append(cand)
    return tuple(found)


def _emit_engine_dispatch(
    *,
    trigger: str,
    title: str,
    summary: str,
    delta: str = "",
    breakthrough: str = "",
    dry_run: bool = False,
) -> dict[str, bool]:
    """Emit zero-PII live dispatches to `room='main'` and `room='lab'` (HTTP 200 with LIVE_INGEST_TOKEN)."""
    outcomes: dict[str, bool] = {}
    for room in ("main", "lab"):
        try:
            payload = build_autophysis_payload(
                room=room,
                trigger=trigger,
                title=title,
                summary=summary,
                module="PhysProof.Forge.ProverSwarm",
                delta=delta,
                engine="prover-swarm",
                lab="prover-swarm",
                breakthrough=breakthrough,
                model="Forge Prover Swarm (Colab U1 GPU + slean repl)",
            )
            res = emit_autophysis_event(payload, room=room, dry_run=dry_run)
            outcomes[room] = bool(res.get("ok"))
        except Exception as exc:
            outcomes[room] = False
            print(f"[prover-u1] live dispatch warning (room={room}): {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    return outcomes


def execute_prover_swarm_on_colab(
    *,
    slot: str = DEFAULT_PROVER_SLOT,
    session_name: str = DEFAULT_PROVER_SESSION_NAME,
    sku_chain: Sequence[str] = PROVER_SKU_FALLBACK_CHAIN,
    ttl_minutes: int = MAX_PROVER_TTL_MINUTES,
    k_round1: int = 8,
    k_round2: int = 8,
    policy_model: str = ACTIVE_PROVER_POLICY_MODEL,
    artifact_dir: Path,
    armed: bool = False,
    execute: bool = False,
    live_telemetry: bool = True,
    poll_interval_s: int = 25,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Provision Colab U1 GPU, run detached prover swarm with clean polling, and guarantee sibling-safe teardown."""
    assert_prover_swarm_armed(armed=armed, execute=execute)
    spec = assert_prover_model_policy(policy_model)
    if not loadable_model_ids(spec):
        raise ProverSwarmError(
            f"The GPU worker cannot load {spec.canonical_id!r}, so a paid run could not give a result"
        )
    ok_name, name_err = validate_prover_session_name(session_name)
    if not ok_name:
        raise ValueError(f"Invalid session_name: {name_err}")
    worst_case_cu = assert_prover_cu_budget_and_floor(sku_chain=sku_chain, ttl_minutes=ttl_minutes)
    violations = reserve_floor_violations(
        probe_tri_ultra_slots_from_bitflux(), slot, planned_cu=worst_case_cu
    )
    if violations:
        raise ProverSwarmError(f"Reserve floor: {'; '.join(violations)}")

    artifact_dir.mkdir(parents=True, exist_ok=True)
    pre_existing = list_u1_sessions(slot=slot, runner=runner)
    if session_name.lower() in {s.lower() for s in pre_existing}:
        raise SiblingSessionProtectionError(
            f"Session {session_name!r} already exists on {slot}; refusing to collide"
        )

    session = PaidSession(slot=slot, name=session_name, runner=runner)
    session.check_before_start()
    allocated_sku = ""
    fallback_reasons: list[str] = []
    t0 = time.perf_counter()
    worker_result: dict[str, Any] = {}
    post_sessions: tuple[str, ...] = ()
    teardown_confirmed = False

    try:
        if live_telemetry:
            _emit_engine_dispatch(
                trigger="build_wave",
                title="[U1] Launching Forge Prover Swarm (GPU + slean repl)",
                summary=(
                    f"Provisioning {session_name} on {slot.upper()} ({'/'.join(s.upper() for s in sku_chain)}), "
                    f"24 targets (14 CIC_0 + 10 Mathlib), R1 k={k_round1} + R2 repair k={k_round2}, "
                    f"stock Lean v4.37.0 firewall, TTL={ttl_minutes}m."
                ),
                delta=f"pool={slot.upper()} targets=24",
            )

        # Provision with honest G4 -> H100 -> L4 fallback
        for raw_sku in sku_chain:
            sk = normalize_sku(raw_sku)
            flags = _SKU_TO_COLAB_FLAG.get(sk)
            if not flags:
                continue
            p_new = session.new(flags)
            if p_new.returncode == 0:
                allocated_sku = sk
                break
            session.stop_or_raise()
            err_blob = ((p_new.stderr or "") + "\n" + (p_new.stdout or "")).strip()
            if _TRANSIENT_503_RE.search(err_blob):
                fallback_reasons.append(f"{sk}_http_503_unavailable")
                continue
            raise RuntimeError(f"Failed provisioning {session_name} ({sk}): {err_blob[-400:]}")

        if not allocated_sku:
            raise RuntimeError(f"All GPU SKUs exhausted on {slot}: {fallback_reasons}")

        print(
            f"[prover-u1] provisioned {session_name} sku={allocated_sku} fallback={fallback_reasons or 'none'}",
            file=sys.stderr,
            flush=True,
        )
        if live_telemetry:
            _emit_engine_dispatch(
                trigger="checkpoint",
                title=f"[U1] Provisioned {allocated_sku.upper()} GPU ({session_name})",
                summary=(
                    f"Allocated {allocated_sku.upper()} on U1 "
                    f"(fallback: {'; '.join(fallback_reasons) if fallback_reasons else 'primary SKU'}). "
                    f"Arming {ttl_minutes}m POSIX TTL watchdog & launching detached Prover Swarm."
                ),
                delta=f"pool={slot.upper()} sku={allocated_sku}",
            )

        # Arm boot-time <= 85 min POSIX TTL dead-man self-kill watchdog FIRST
        wd_sh = render_prover_watchdog_script(
            session_name=session_name, sku=allocated_sku, ttl_minutes=ttl_minutes
        )
        wd_arm_py = (
            "import pathlib, subprocess\n"
            f"p = pathlib.Path('/tmp/pp_watchdog_{session_name.replace('-', '_')}.sh')\n"
            f"p.write_text({wd_sh!r}, encoding='utf-8')\n"
            "p.chmod(0o755)\n"
            "subprocess.Popen(['bash', str(p)], start_new_session=True, "
            "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            f"print('PROVER_WATCHDOG_ARMED ttl={ttl_minutes}m sku={allocated_sku}')\n"
        )
        wd_file = artifact_dir / "arm_prover_watchdog.py"
        wd_file.write_text(wd_arm_py, encoding="utf-8", newline="\n")
        stream_env = dict(os.environ)
        stream_env["PHYSPROOF_LIVE_ROOM"] = "main"
        if not live_telemetry:
            stream_env["BITFLUX_NO_AUTOSTREAM"] = "1"

        wd_cmd = ["bitflux-colab", "--slot", slot]
        if not live_telemetry:
            wd_cmd.append("--no-stream")
        wd_cmd.extend(["exec", "-s", session_name, "-f", str(wd_file), "--target", f"U1 Prover Watchdog ({allocated_sku.upper()})", "--timeout", "120"])
        p_wd = runner(
            wd_cmd,
            env=stream_env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        if p_wd.returncode != 0:
            raise RuntimeError(f"Failed arming watchdog: {(p_wd.stderr or p_wd.stdout)[-300:]}")

        # Generate worker script locally and launch DETACHED inside Colab VM (start_new_session=True)
        worker_src = render_remote_prover_swarm_script(
            k_round1=k_round1,
            k_round2=k_round2,
            policy_model=policy_model,
            session_name=session_name,
        )
        worker_b64 = base64.b64encode(zlib.compress(worker_src.encode("utf-8"))).decode("ascii")
        launcher_py = (
            "import base64, os, pathlib, subprocess, sys, zlib\n"
            f"src = zlib.decompress(base64.b64decode({worker_b64!r})).decode('utf-8')\n"
            "p = pathlib.Path('/content/run_prover_swarm_u1.py')\n"
            "p.write_text(src, encoding='utf-8')\n"
            "for old in ('/content/prover_swarm.rc', '/content/prover_swarm.log', '/content/prover_swarm_progress.json'):\n"
            "    pathlib.Path(old).unlink(missing_ok=True)\n"
            "env = os.environ.copy()\n"
            "env['TQDM_DISABLE'] = '1'\n"
            "env['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'\n"
            "logf = open('/content/prover_swarm.log', 'w', encoding='utf-8')\n"
            "proc = subprocess.Popen([sys.executable, '-u', str(p)], stdout=logf, stderr=subprocess.STDOUT, "
            "stdin=subprocess.DEVNULL, env=env, start_new_session=True)\n"
            "pathlib.Path('/content/prover_swarm.pid').write_text(str(proc.pid), encoding='utf-8')\n"
            "print(f'PROVER_SWARM_DETACHED pid={proc.pid}')\n"
        )
        launch_file = artifact_dir / "launch_prover_detached.py"
        launch_file.write_text(launcher_py, encoding="utf-8", newline="\n")
        launch_cmd = ["bitflux-colab", "--slot", slot]
        if not live_telemetry:
            launch_cmd.append("--no-stream")
        launch_cmd.extend(["exec", "-s", session_name, "-f", str(launch_file), "--target", f"U1 Forge Prover Swarm ({allocated_sku.upper()})", "--timeout", "180"])
        p_launch = runner(
            launch_cmd,
            env=stream_env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=240,
        )
        if p_launch.returncode != 0:
            raise RuntimeError(f"Failed launching detached worker: {(p_launch.stderr or p_launch.stdout)[-400:]}")

        # Calm low-traffic streaming watcher loop (keeps bitflux-colab compute_telem.py live
        # without flooding Jupyter WebSockets, and auto-recovers from transient poll timeouts!)
        watch_py = (
            "import json, pathlib, time\n"
            "rc_p = pathlib.Path('/content/prover_swarm.rc')\n"
            "pr_p = pathlib.Path('/content/prover_swarm_progress.json')\n"
            "lg_p = pathlib.Path('/content/prover_swarm.log')\n"
            "t_end = time.monotonic() + 60.0\n"
            "last_line = ''\n"
            "while time.monotonic() < t_end:\n"
            "    prog = json.loads(pr_p.read_text(encoding='utf-8')) if pr_p.is_file() else {}\n"
            "    tail_line = ''\n"
            "    if lg_p.is_file():\n"
            "        sz = lg_p.stat().st_size\n"
            "        with lg_p.open('rb') as fh:\n"
            "            fh.seek(max(0, sz - 2048))\n"
            "            lines = fh.read().decode('utf-8', errors='ignore').splitlines()\n"
            "            tail_line = lines[-1] if lines else ''\n"
            "    done = rc_p.is_file()\n"
            "    rc_val = int(rc_p.read_text().strip()) if done else None\n"
            "    if tail_line != last_line or done:\n"
            "        last_line = tail_line\n"
            "        print(f\"[watch] phase={prog.get('phase','boot')} | {tail_line[:160]}\", flush=True)\n"
            "    if done:\n"
            "        print('__POLL_JSON__:' + json.dumps({'done': True, 'rc': rc_val, 'progress': prog, 'tail': tail_line}), flush=True)\n"
            "        break\n"
            "    time.sleep(10)\n"
            "else:\n"
            "    prog = json.loads(pr_p.read_text(encoding='utf-8')) if pr_p.is_file() else {}\n"
            "    print('__POLL_JSON__:' + json.dumps({'done': False, 'rc': None, 'progress': prog, 'tail': last_line}), flush=True)\n"
        )
        watch_file = artifact_dir / "watch_prover.py"
        watch_file.write_text(watch_py, encoding="utf-8", newline="\n")

        max_wait_s = max(300, (ttl_minutes - 3) * 60)
        last_phase = ""
        worker_rc: int | None = None
        consecutive_errors = 0
        while (time.perf_counter() - t0) < max_wait_s:
            watch_cmd = ["bitflux-colab", "--slot", slot]
            if not live_telemetry:
                watch_cmd.append("--no-stream")
            watch_cmd.extend(
                [
                    "exec",
                    "-s",
                    session_name,
                    "-f",
                    str(watch_file),
                    "--target",
                    f"U1 Forge Prover Swarm ({allocated_sku.upper()})",
                    "--timeout",
                    "120",
                ]
            )
            try:
                p_poll = runner(
                    watch_cmd,
                    env=stream_env,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=150,
                )
                consecutive_errors = 0
            except (subprocess.TimeoutExpired, OSError) as exc:
                consecutive_errors += 1
                print(
                    f"[prover-u1] transient watcher timeout ({consecutive_errors}/6): {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                if consecutive_errors >= 6:
                    raise TimeoutError("Exceeded 6 consecutive watcher timeouts on Colab U1") from exc
                time.sleep(max(10, poll_interval_s))
                continue

            poll_doc: dict[str, Any] = {}
            for ln in (p_poll.stdout or "").splitlines():
                if ln.startswith("__POLL_JSON__:"):
                    poll_doc = json.loads(ln.split(":", 1)[1])
                    break
            prog = poll_doc.get("progress") or {}
            phase = str(prog.get("phase", ""))
            detail = str(prog.get("detail", ""))
            tail_ln = str(poll_doc.get("tail", ""))
            if tail_ln:
                print(f"[prover-u1] sku={allocated_sku} phase={phase or 'running'} | {tail_ln[:180]}", file=sys.stderr, flush=True)
            if phase and phase != last_phase:
                last_phase = phase
                if live_telemetry:
                    _emit_engine_dispatch(
                        trigger="checkpoint",
                        title=f"[U1] Prover Swarm: {phase}",
                        summary=(detail or tail_ln or f"Running {phase} on {allocated_sku.upper()}")[:240],
                        delta=f"pool={slot.upper()} sku={allocated_sku}",
                    )
            if poll_doc.get("done"):
                worker_rc = poll_doc.get("rc")
                break
            if not poll_doc:
                # Transient non-JSON output (e.g. WebSocket reset); back off briefly and reconnect
                time.sleep(max(10, poll_interval_s))

        if worker_rc is None:
            raise TimeoutError(f"Detached prover swarm exceeded {max_wait_s}s poll window")

        # Download full log + JSON result
        local_json = artifact_dir / "prover_swarm_u1_result.json"
        local_log = artifact_dir / "prover_swarm_u1.log"
        runner(
            ["bitflux-colab", "--slot", slot, "--no-stream", "download", "-s", session_name, "/content/prover_swarm.log", str(local_log)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        p_dl = runner(
            ["bitflux-colab", "--slot", slot, "--no-stream", "download", "-s", session_name, "/content/prover_swarm_u1_result.json", str(local_json)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        if p_dl.returncode != 0 or not local_json.is_file():
            tail = local_log.read_text(encoding="utf-8", errors="ignore")[-1500:] if local_log.is_file() else ""
            raise RuntimeError(
                f"Worker exited rc={worker_rc} and JSON result download failed: {(p_dl.stderr or p_dl.stdout)[-300:]}\nLOG TAIL:\n{tail}"
            )
        worker_result = json.loads(local_json.read_text(encoding="utf-8"))

        # Re-validate PPLE v1 locally via guards.pple_receipt.validate_pple_v1_index_bytes
        raw_b64 = (worker_result.get("pple_v1") or {}).get("raw_b64", "")
        if raw_b64:
            pple_bytes = base64.b64decode(raw_b64)
            pple_ok, pple_errs = validate_pple_v1_index_bytes(pple_bytes)
            if not pple_ok:
                raise ProverSwarmError(f"Local PPLE v1 validation failed: {pple_errs}")
            (artifact_dir / "prover_swarm_u1_pple.bin").write_bytes(pple_bytes)
            worker_result["pple_v1"]["local_validate_pple_v1_index_bytes"] = True

        # Re-run local statement-pin, forbidden-tactic, and promotion firewalls on every verified result
        target_by_id = {t.target_id: t for t in BENCHMARK_TARGETS}
        for vr in worker_result.get("verified_results") or []:
            tid = str(vr.get("target_id", ""))
            if tid not in target_by_id:
                raise PromotionFirewallError(f"Unknown target_id in remote verified_results: {tid!r}")
            pcode = str(vr.get("proof_code", ""))
            assert_statement_pin_preserved(target_by_id[tid], pcode)
            assert_no_forbidden_tactics(pcode)
            assert_stock_lean_verified_for_promotion(vr)

    finally:
        # `pre_existing` does not hold this name (checked above), so the session is ours to stop.
        assert_prover_session_safe_to_stop(
            session_name,
            owned_sessions=(session_name,),
            pre_existing_sessions=pre_existing,
        )
        stop = session.stop()
        teardown_confirmed = stop.confirmed
        if not stop.confirmed:
            print(session.warning(stop), file=sys.stderr, flush=True)

    try:
        post_sessions = list_u1_sessions(slot=slot, runner=runner)
    except (NotSafeToStartError, subprocess.TimeoutExpired, OSError) as exc:
        print(f"[prover-u1] cannot list the machines after the run: {exc}", file=sys.stderr, flush=True)

    elapsed_s = round(time.perf_counter() - t0, 2)
    sku_rate = COLAB_SKUS.get(allocated_sku, COLAB_SKUS["g4"]).cu_per_hr if allocated_sku else 0.0
    cu_est = round(sku_rate * (elapsed_s / 3600.0), 4)

    tsum = worker_result.get("targets_summary") or {}
    smet = worker_result.get("slean_metrics") or {}
    pple = worker_result.get("pple_v1") or {}
    receipt = ProverSwarmReceipt(
        schema=SCHEMA_PROVER_SWARM_RECEIPT,
        timestamp_utc=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        kernel_authority=KERNEL_AUTHORITY,
        autonomous_prover_default_enabled=AUTONOMOUS_PROVER_DEFAULT_ENABLED,
        trust_class=TRUST_CLASS,
        compute_pool=slot.upper(),
        session_name=session_name,
        requested_skus=tuple(sku_chain),
        allocated_sku=allocated_sku,
        fallback_reason="; ".join(fallback_reasons) if fallback_reasons else "primary_sku_allocated",
        gpu_name=str(worker_result.get("gpu_name", "")),
        gpu_vram_mib=float(worker_result.get("gpu_vram_peak_mib", 0.0)),
        model_repo_id=str(worker_result.get("model_repo_id", "")),
        model_params_b=float(worker_result.get("model_params_b", 0.0)),
        tokens_per_sec=float(worker_result.get("tokens_per_sec", 0.0)),
        stock_lean_version=str(worker_result.get("stock_lean_version", DEFAULT_STOCK_LEAN_VERSION)),
        slean_toolchain=str(worker_result.get("slean_toolchain", DEFAULT_SLEAN_TOOLCHAIN)),
        total_targets=int(tsum.get("total_targets", len(BENCHMARK_TARGETS))),
        cic0_targets=int(tsum.get("cic0_targets", 14)),
        mathlib_targets=int(tsum.get("mathlib_targets", 10)),
        pass_at_1_neural=int(tsum.get("pass_at_1_neural", 0)),
        pass_at_k_r1_neural=int(tsum.get("pass_at_k_r1_neural", 0)),
        pass_at_k_r2_neural=int(tsum.get("pass_at_k_r2_neural_total", 0)),
        pass_at_k_baseline=int(tsum.get("pass_at_k_baseline", 0)),
        pass_at_k_hybrid=int(tsum.get("pass_at_k_hybrid", 0)),
        stock_verified_count=int(tsum.get("stock_verified_count", 0)),
        stock_parity_exact=bool(tsum.get("stock_parity_exact", False)),
        slean_median_ms=float(smet.get("median_ms", 0.0)),
        slean_p95_ms=float(smet.get("p95_ms", 0.0)),
        slean_peak_rss_mib=float(smet.get("peak_rss_mib", 0.0)),
        adversarial_mutants=dict(worker_result.get("adversarial_mutants") or {}),
        pple_v1_sha256=str(pple.get("sha256", "")),
        pple_v1_chain_tip=str(pple.get("chain_tip_sha256", "")),
        pple_v1_episode_count=int(pple.get("episode_count", 0)),
        pple_v1_valid=bool(pple.get("local_validate_pple_v1_index_bytes", False)),
        cu_estimated=cu_est,
        teardown_confirmed=teardown_confirmed,
        pre_existing_sessions_preserved=tuple(
            s for s in pre_existing if s.lower() in {p.lower() for p in post_sessions}
        ),
        verified_results=tuple(worker_result.get("verified_results") or ()),
        worker_exit_code=worker_rc,
    )

    out_doc = receipt.to_dict()
    assert_zero_pii(json.dumps(out_doc, sort_keys=True), context="prover_swarm_receipt")
    (artifact_dir / "prover_swarm_receipt.json").write_text(
        json.dumps(out_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    if live_telemetry:
        mut_total = int(receipt.adversarial_mutants.get("total", 0))
        mut_killed = int(receipt.adversarial_mutants.get("killed", 0))
        _emit_engine_dispatch(
            trigger="milestone",
            title=f"[U1] Prover Swarm Complete: {receipt.stock_verified_count}/{receipt.total_targets} Stock v4.37.0 Verified",
            summary=(
                f"{receipt.model_repo_id} on {receipt.gpu_name} ({receipt.allocated_sku.upper()}, "
                f"{receipt.tokens_per_sec} tok/s): Pass@1={receipt.pass_at_1_neural}, "
                f"R1={receipt.pass_at_k_r1_neural}, R2={receipt.pass_at_k_r2_neural}, "
                f"Hybrid={receipt.pass_at_k_hybrid}, slean={receipt.slean_median_ms}ms med, "
                f"{mut_killed}/{mut_total} mutants killed, PPLE={receipt.pple_v1_episode_count} eps, "
                f"~{cu_est:.2f} CU, "
                + ("VM stopped cleanly." if teardown_confirmed else "VM MAY STILL BE RUNNING.")
            ),
            delta=f"{receipt.stock_verified_count}/{receipt.total_targets} verified · {cu_est:.2f} CU",
            breakthrough=f"{receipt.stock_verified_count}/{receipt.total_targets} stock Lean v4.37.0 verified via GPU neural prover + slean repl",
        )
    return out_doc


def build_dry_run_plan(policy_model: str = ACTIVE_PROVER_POLICY_MODEL) -> dict[str, Any]:
    """Return a zero-PII dry-run summary of the 24-target Prover Swarm configuration."""
    spec = assert_prover_model_policy(policy_model)
    split = partition_benchmark_targets()
    plan = {
        "schema": "physproof-forge-prover-swarm-plan/v1",
        "kernel_authority": KERNEL_AUTHORITY,
        "autonomous_prover_default_enabled": AUTONOMOUS_PROVER_DEFAULT_ENABLED,
        "trust_class": TRUST_CLASS,
        "policy_model": spec.canonical_id,
        "sub_neon_open_weights_disabled": SUB_NEON_OPEN_WEIGHTS_DISABLED,
        "allowed_prover_models": list(ALLOWED_PROVER_MODELS),
        "slot": DEFAULT_PROVER_SLOT,
        "session_name": DEFAULT_PROVER_SESSION_NAME,
        "sku_fallback_chain": list(PROVER_SKU_FALLBACK_CHAIN),
        "max_cu_budget": MAX_PROVER_CU_BUDGET,
        "max_ttl_minutes": MAX_PROVER_TTL_MINUTES,
        "stock_lean_version": resolve_stock_lean_version(),
        "slean_toolchain": resolve_slean_toolchain(),
        "legacy_quarantined_7b_chain": list(MODEL_CANDIDATE_CHAIN),
        "table4_architecture": {
            "col1_reusable_core": list(TABLE4_COL1_REUSABLE_CORE),
            "col2_budgets": asdict(DEFAULT_TABLE4_COL2_BUDGETS),
            "col3_tiers": sorted(TABLE4_COL3_TIER_RULES.keys()),
            "col4_model_adapter": asdict(Table4ModelAdapter(policy_model=spec.canonical_id)),
        },
        "crsi_split": {
            "evolve_count": len(split.evolve_ids),
            "held_out_count": len(split.held_out_ids),
            "evolve_split_sha256": split.evolve_split_sha256,
            "heldout_split_sha256": split.heldout_split_sha256,
            "stratum_counts": split.stratum_counts,
        },
        "total_targets": len(BENCHMARK_TARGETS),
        "cic0_targets": sum(1 for t in BENCHMARK_TARGETS if t.tier == "zero_axiom"),
        "mathlib_targets": sum(1 for t in BENCHMARK_TARGETS if t.tier == "standard"),
        "target_ids": [t.target_id for t in BENCHMARK_TARGETS],
    }
    assert_zero_pii(json.dumps(plan, sort_keys=True), context="prover_swarm_plan")
    return plan


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Zero-Trust Off-Kernel Forge Prover Swarm (Colab U1 GPU + slean repl + stock Lean v4.37.0)"
    )
    ap.add_argument("--dry-run", action="store_true", help="Emit zero-PII plan without launching Colab (default)")
    ap.add_argument("--execute", action="store_true", help="Execute live on Colab U1 GPU (requires --arm-prover-swarm)")
    ap.add_argument("--arm-prover-swarm", action="store_true", help="Explicit safety arm flag required with --execute")
    ap.add_argument("--slot", default=DEFAULT_PROVER_SLOT, help="Colab Tri-Ultra slot (default: u1)")
    ap.add_argument("--session-name", default=DEFAULT_PROVER_SESSION_NAME, help="Isolated exp-prover-* session name")
    ap.add_argument("--ttl-minutes", type=int, default=MAX_PROVER_TTL_MINUTES, help="Boot-time VM TTL watchdog (<=85m)")
    ap.add_argument("--k-round1", type=int, default=8, help="Round 1 neural candidates per target")
    ap.add_argument("--k-round2", type=int, default=8, help="Round 2 error-guided repair candidates per target")
    ap.add_argument("--artifact-dir", default="/tmp/physproof-prover-swarm", help="Local scratch directory")
    ap.add_argument("--no-live-telemetry", action="store_true", help="Disable physproof.thisness.us dispatches")
    args = ap.parse_args(argv)
    if args.dry_run and args.execute:
        ap.error("--dry-run and --execute exclude each other")

    if args.execute:
        exit_on_sigterm()
        assert_prover_swarm_armed(armed=args.arm_prover_swarm, execute=args.execute)
        receipt = execute_prover_swarm_on_colab(
            slot=args.slot,
            session_name=args.session_name,
            ttl_minutes=args.ttl_minutes,
            k_round1=args.k_round1,
            k_round2=args.k_round2,
            artifact_dir=Path(args.artifact_dir),
            armed=args.arm_prover_swarm,
            execute=args.execute,
            live_telemetry=not args.no_live_telemetry,
        )
        print(json.dumps(receipt, indent=2, sort_keys=True))
        ok = receipt["teardown_confirmed"] and receipt["stock_parity_exact"] and receipt["worker_exit_code"] == 0
        return 0 if ok else 1

    print(json.dumps(build_dry_run_plan(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
