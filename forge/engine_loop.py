#!/usr/bin/env python3
"""Closed-Loop Frontier Engine Driver (`forge/engine_loop.py`).

Pure Python >= 3.10 standard-library module (`dependencies = []`,
`schema: "physproof-engine-loop/v1"`, `KERNEL_AUTHORITY == 0`,
`AUTONOMOUS_RSI_DEFAULT_ENABLED == False`, `SUB_NEON_OPEN_WEIGHTS_DISABLED == True`).

Wires the full Zone-1 off-kernel frontier proving & falsification pipeline with
strict fail-closed separation from every formal proof kernel:
  1. `guards.rsi_guard` v2 transitive dependency-cone pinning & `IMMUTABLE_PATHS` quarantine;
  2. `campaigns.axiom_burndown_sim` live open-frontier scan (hard-excluding all 11
     `PermanentSorryRegistry.lean` modules and deferring open manuscript-level targets
     such as `GridAreaLaw` unless explicitly opted in);
  3. `forge.falsifier_sim_hook` pre-proving immune screen (`falsify-before-prove` —
     suppresses Lean proving budget ONLY on Class-A 0-axiom counterexamples);
  4. Frontier-model candidate seed adapter strictly enforcing Constitutional Model
     Policy (`run_scope="standard"`: `Gemini Neon` / `Claude` frontier models only;
     active `7B` open-weights, `Flash`, `Argon`, `Carbon`, `Hydrogen`, `Helium`,
     and `"inherit"` unconditionally rejected);
  5. `forge.slean_repl_prober` persistent `slean` REPL (`~9-35 ms/seed`,
     `kernel_authority == 0`, `trust_class == "C_off_kernel_probe"`);
  6. `guards.saturation` information-saturation early stopper (`patience = 3` honest
     `P8` stop persisting failed attempts into `ForgeSIM` without weakening targets);
  7. Strict independent 3-kernel promotion gate requiring ALL FOUR:
       - Source v2 cone pin + immutable-path + tactic/interlock hygiene,
       - Canonical stock `Lean v4.37.0` verification (`rc == 0`, allowed axioms, `RootGates`),
       - Kernel NDJSON (`guards.ndjson_pin` + `guards.kernel_primitives`) +
         `nanoda_lib 0.4.33` (`proves_target == True`, `changed_builtins == []`,
         raw <= 25 MiB, verify <= 5,000 ms) + `#![no_std]` `noetheron.wasm`
         (`rc == 0`, `flags == 0`, non-empty BLAKE3 `h_sig`),
       - Independent blind 3-mode `/lean-audit` routed around the claimant
         (`vacuity_hunter`, `warrant_fidelity_auditor`, `axiom_and_def_surface_auditor`).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Mapping, Sequence

from campaigns.axiom_burndown_sim import (
    CLASSIFICATION_OPEN_MANUSCRIPT_LEVEL,
    FrontierObligation,
    ProtectedPermanentSorryError,
    assert_not_protected_permanent_sorry,
    parse_permanent_sorry_registry,
    scan_real_corpus_frontier,
)
from forge.falsifier_sim_hook import (
    STATUS_FALSIFIED_CLASS_A,
    SpeculativeObligation,
    assert_falsify_before_prove_gate,
    falsify_before_prove,
)
from forge.prover_swarm import (
    DEFAULT_STOCK_LEAN_VERSION,
    SUB_NEON_OPEN_WEIGHTS_DISABLED,
    ForbiddenTacticError,
    ProverTarget,
    StatementPinViolationError,
    assert_no_forbidden_tactics,
    assert_statement_pin_preserved,
    check_epistemic_quality_interlock,
)
from forge.sim_ledger import (
    HeldOutLeakageError,
    SimLedger,
    render_sim_for_optimizer,
)
from forge.slean_repl_prober import (
    STANDARD_AXIOMS,
    ZERO_AXIOMS,
    SeedSpec,
    probe_seed_batch,
)
from guards.kernel_primitives import prepare_primitive_audit
from guards.model_policy import (
    DEFAULT_PHYSPROOF_MODEL,
    ModelPolicyViolationError,
    assert_physproof_model_allowed,
)
from guards.ndjson_pin import (
    audit_closure,
    compare_challenge_closures,
    parse_ndjson_lines,
)
from guards.pple_receipt import assert_zero_pii
from guards.rsi_guard import (
    check_immutable_paths,
    compute_statement_and_defs_pin,
    is_immutable_path,
    verify_pin,
)
from guards.saturation import SaturationDecision, evaluate_wave2_saturation

SCHEMA_ENGINE_LOOP: str = "physproof-engine-loop/v1"
SCHEMA_ENGINE_ATTEMPT: str = "physproof-engine-attempt/v1"
TRUST_TIER_CLASS_C: str = "class_c_empirical_unverified_by_kernel"
KERNEL_AUTHORITY: int = 0
AUTONOMOUS_RSI_DEFAULT_ENABLED: bool = False
DEFAULT_SATURATION_PATIENCE: int = 3
MAX_WASM_RAW_BYTES: int = 25 * 1024 * 1024
MAX_WASM_VERIFY_MS: float = 5000.0

ALLOWED_GATE_VERDICTS: frozenset[str] = frozenset(
    {"pass", "fail", "skipped", "not_applicable"}
)
ALLOWED_TOKEN_ACCOUNTING_MODES: frozenset[str] = frozenset(
    {"exact_provider", "deterministic_utf8_div4_estimate"}
)
REQUIRED_ATTEMPT_GATE_KEYS: tuple[str, ...] = (
    "model_policy",
    "prefilter_statement_pin",
    "prefilter_forbidden_tactics",
    "prefilter_epistemic_interlock",
    "prober",
    "source_and_cone",
    "stock_lean_v4_37",
    "dual_kernel_cic0",
    "blind_3mode_audit",
)
PROMOTION_GATE_KEYS: tuple[str, ...] = (
    "source_and_cone",
    "stock_lean_v4_37",
    "dual_kernel_cic0",
    "blind_3mode_audit",
)

REQUIRED_ENGINE_AUDIT_MODES: tuple[str, ...] = (
    "vacuity_hunter",
    "warrant_fidelity_auditor",
    "axiom_and_def_surface_auditor",
)

_CLAUDE_FRONTIER_RE = re.compile(
    r"^claude(?:\s+(?:opus|sonnet)(?:\s+\d+(?:\.\d+)*)?)?$"
)
_INVALID_FIRST_UNJUSTIFIED_STEPS: frozenset[str] = frozenset(
    {"", "none", "n/a", "na", "null", "nil", "unknown", "tbd", "todo"}
)
_LOCAL_HOME_PATH_RE = re.compile(
    r"(?:file:///)?(?:/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s\"']+)"
)


class EngineLoopError(ValueError):
    """Fail-closed exception for closed-loop engine policy or contract violations."""


class AutonomousRsiDisabledError(EngineLoopError):
    """Fail-closed exception raised when autonomous RSI is invoked without explicit opt-in."""


class EnginePromotionGateError(EngineLoopError):
    """Fail-closed exception raised when a candidate fails any of the independent promotion gates."""


class AttemptReceiptError(EngineLoopError):
    """Fail-closed exception raised when a per-attempt receipt is incomplete, tampered, or non-zero-PII."""


def estimate_tokens_utf8_div4(text: str) -> int:
    """Deterministic stdlib token estimate (`ceil(len(utf8) / 4)`) reproducible from logged text."""
    raw = str(text or "").encode("utf-8")
    return 0 if not raw else (len(raw) + 3) // 4


def scrub_local_paths(text: str) -> str:
    """Replace local home directory prefixes in compiler diagnostics before zero-PII receipt checks."""
    return _LOCAL_HOME_PATH_RE.sub("<local_home>", str(text or ""))


@dataclass(frozen=True)
class CandidateSeed:
    """Untrusted Zone-1 proof candidate seed generated by an authorized frontier model."""

    seed_id: str
    candidate_code: str
    model_id: str
    first_unjustified_step: str
    rationale: str = ""
    prompt_text: str = ""
    prompt_sha256: str = ""
    sampling_seed: str | int = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    token_accounting_mode: str = "deterministic_utf8_div4_estimate"
    generation_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ThreeKernelEvidence:
    """Independent verification evidence bundle evaluated by `verify_three_kernel_promotion_gate`."""

    claimant_id: str
    stock_eval: Mapping[str, Any]
    root_gates_passed: bool = False
    ndjson_text: str | None = None
    reference_ndjson_text: str | None = None
    nanoda_report: Mapping[str, Any] | None = None
    noetheron_report: Mapping[str, Any] | None = None
    blind_audits: Sequence[Mapping[str, Any]] = ()


@dataclass(frozen=True)
class PromotionGateVerdict:
    """Fail-closed promotion verdict (never mints a proof; `kernel_authority == 0`)."""

    promoted: bool
    failed_gates: tuple[str, ...]
    violations: tuple[str, ...]
    gate_checks: dict[str, bool]
    proof_sha256: str
    kernel_authority: int = KERNEL_AUTHORITY

    def to_dict(self) -> dict[str, Any]:
        return {
            "promoted": self.promoted,
            "failed_gates": list(self.failed_gates),
            "violations": list(self.violations),
            "gate_checks": dict(self.gate_checks),
            "proof_sha256": self.proof_sha256,
            "kernel_authority": self.kernel_authority,
        }


@dataclass(frozen=True)
class EngineLoopConfig:
    """Execution configuration for `run_closed_loop_engine_episode`."""

    policy_model: str = DEFAULT_PHYSPROOF_MODEL
    max_rounds: int = 6
    saturation_patience: int = DEFAULT_SATURATION_PATIENCE
    autonomous_rsi_enabled: bool = AUTONOMOUS_RSI_DEFAULT_ENABLED
    operator_authorized_autonomous_rsi: bool = False
    allow_manuscript_targets: bool = False
    verify_falsifier_kernels: bool = True
    allow_claude_seeds: bool = True
    touched_components: tuple[str, ...] = ("forge/engine_loop.py",)


# ---------------------------------------------------------------------------
# Constitutional Policy & Autonomous-RSI Guards
# ---------------------------------------------------------------------------
def assert_autonomous_rsi_allowed(
    autonomous_rsi_enabled: bool,
    *,
    operator_authorized: bool = False,
) -> None:
    """Enforce `AUTONOMOUS_RSI_DEFAULT_ENABLED == False` fail-closed."""
    if AUTONOMOUS_RSI_DEFAULT_ENABLED:
        raise AutonomousRsiDisabledError(
            "Constitutional invariant violated: AUTONOMOUS_RSI_DEFAULT_ENABLED must remain False."
        )
    if autonomous_rsi_enabled and not operator_authorized:
        raise AutonomousRsiDisabledError(
            "Autonomous RSI execution is disabled by default (AUTONOMOUS_RSI_DEFAULT_ENABLED == False); "
            "explicit operator_authorized=True is required."
        )


def assert_engine_model_allowed(
    model_id: str,
    *,
    allow_claude: bool = True,
) -> dict[str, Any]:
    """Validate frontier seed model under Constitutional Model Policy (`standard` scope).

    Allows `Gemini Neon` (`XHigh` default, `High`/`Medium`/`Low`/`Orchestrator (Neon)`)
    and `Claude` (`Claude`, `Claude Opus`, `Claude Sonnet`). Rejects `Flash`, `Argon`,
    `Carbon`, `Hydrogen`, `Helium` (in standard scope), `"inherit"`, and active `7B`
    open-weights provers fail-closed while enforcing `SUB_NEON_OPEN_WEIGHTS_DISABLED == True`.
    """
    if not SUB_NEON_OPEN_WEIGHTS_DISABLED:
        raise ModelPolicyViolationError(
            "Constitutional invariant violated: SUB_NEON_OPEN_WEIGHTS_DISABLED must remain True.",
            reason_code="sub_neon_open_weights_enabled",
            model_id=str(model_id),
        )
    if not isinstance(model_id, str) or not model_id.strip():
        raise ModelPolicyViolationError(
            f"Blank or non-string frontier model_id forbidden: {model_id!r}",
            reason_code="ambiguous_or_blank_model",
            model_id="",
        )
    raw = model_id.strip()
    norm = re.sub(r"[^a-z0-9.]+", " ", raw.lower()).strip()
    if allow_claude and norm.startswith("claude"):
        if _CLAUDE_FRONTIER_RE.match(norm):
            return {
                "raw_model_id": raw,
                "canonical_id": "Claude Opus" if "opus" in norm else ("Claude Sonnet" if "sonnet" in norm else "Claude"),
                "family": "claude",
                "run_scope": "standard",
                "sub_neon_open_weights_disabled": SUB_NEON_OPEN_WEIGHTS_DISABLED,
            }
    spec = assert_physproof_model_allowed(raw, run_scope="standard", target_module_count=1)
    return {
        "raw_model_id": spec.raw_model_id,
        "canonical_id": spec.canonical_id,
        "family": spec.family,
        "run_scope": spec.run_scope,
        "sub_neon_open_weights_disabled": SUB_NEON_OPEN_WEIGHTS_DISABLED,
    }


# ---------------------------------------------------------------------------
# Stage 1 & 2: Cone Pinning & Live Frontier Discovery
# ---------------------------------------------------------------------------
def pin_target_cone(
    physproof_dir: Path,
    rel_path: str,
    decl_name: str,
    *,
    protected_modules: frozenset[str] | None = None,
    project_prefixes: tuple[str, ...] = ("PhysProof",),
) -> dict[str, Any]:
    """Pin a target's transitive v2 source cone after checking immutable & permanent-sorry locks."""
    if is_immutable_path(rel_path):
        raise EngineLoopError(f"Refusing to target quarantined immutable path {rel_path!r}.")
    mod_name = rel_path[:-5].replace("/", ".") if rel_path.endswith(".lean") else rel_path.replace("/", ".")
    prot = protected_modules if protected_modules is not None else parse_permanent_sorry_registry(physproof_dir)
    assert_not_protected_permanent_sorry(mod_name, prot)
    pin = compute_statement_and_defs_pin(
        physproof_dir,
        rel_path,
        decl_name,
        project_prefixes=project_prefixes,
    )
    return pin


def discover_frontier_targets(
    physproof_dir: Path,
    *,
    include_manuscript_level: bool = False,
) -> dict[str, Any]:
    """Scan live `PhysProof` open frontier, excluding all 11 permanent modules and tagging manuscript targets."""
    scan = scan_real_corpus_frontier(physproof_dir)
    protected = frozenset(scan["protected_permanent_modules"])
    obligations: list[FrontierObligation] = list(scan["obligations"])

    actionable: list[FrontierObligation] = []
    deferred_manuscript: list[FrontierObligation] = []
    for ob in obligations:
        if ob.kind == "open_sorry":
            assert_not_protected_permanent_sorry(ob.module, protected)
        if ob.classification == CLASSIFICATION_OPEN_MANUSCRIPT_LEVEL and not include_manuscript_level:
            deferred_manuscript.append(ob)
            continue
        actionable.append(ob)

    return {
        "protected_permanent_count": scan["protected_permanent_count"],
        "protected_permanent_modules": scan["protected_permanent_modules"],
        "open_sorry_count": scan["open_sorry_count"],
        "open_manuscript_sorry_count": scan["open_manuscript_sorry_count"],
        "open_manuscript_sorry_modules": scan["open_manuscript_sorry_modules"],
        "live_axiom_count": scan["live_axiom_count"],
        "actionable_count": len(actionable),
        "deferred_manuscript_count": len(deferred_manuscript),
        "actionable_obligations": actionable,
        "deferred_manuscript_obligations": deferred_manuscript,
    }


# ---------------------------------------------------------------------------
# Stage 3: Pre-Proving Immune Screen (`forge/falsifier_sim_hook.py`)
# ---------------------------------------------------------------------------
def run_pre_proving_immune_screen(
    obligation: SpeculativeObligation,
    *,
    sim_ledger: SimLedger | None = None,
    policy_model: str = DEFAULT_PHYSPROOF_MODEL,
    verify_kernels: bool = True,
    out_dir: Path | None = None,
    kernel_wasm_path: Path | None = None,
    noetheron_wasm_path: Path | None = None,
) -> dict[str, Any]:
    """Probe a speculative obligation before spending Lean proving budget.

    Never suppresses proving unless `falsify_before_prove` produces a verified
    `FALSIFIED_CLASS_A_BEFORE_PROVE` certificate clearing `assert_falsify_before_prove_gate`.
    """
    res = falsify_before_prove(
        obligation,
        sim_ledger=sim_ledger,
        policy_model=policy_model,
        verify_kernels=verify_kernels,
        out_dir=out_dir,
        kernel_wasm_path=kernel_wasm_path,
        noetheron_wasm_path=noetheron_wasm_path,
    )
    assert_falsify_before_prove_gate(res)
    return res


# ---------------------------------------------------------------------------
# Structured Zero-PII Per-Attempt Receipt Validation & Append-Only Logger
# ---------------------------------------------------------------------------
def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _is_nonneg_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and float(val) >= 0.0


def validate_attempt_receipt(
    receipt: Mapping[str, Any],
    *,
    allow_claude: bool = True,
) -> None:
    """Fail-closed validator for structured `physproof-engine-attempt/v1` records."""
    if not isinstance(receipt, Mapping):
        raise AttemptReceiptError("Attempt receipt must be a JSON object mapping.")
    if receipt.get("schema") != SCHEMA_ENGINE_ATTEMPT:
        raise AttemptReceiptError(
            f"Unsupported attempt receipt schema: {receipt.get('schema')!r} (expected {SCHEMA_ENGINE_ATTEMPT!r})"
        )
    ka = receipt.get("kernel_authority")
    if isinstance(ka, bool) or ka != KERNEL_AUTHORITY:
        raise AttemptReceiptError(f"Attempt receipt kernel_authority must equal 0 (got {ka!r})")

    for req_str in ("attempt_id", "episode_id", "timestamp_utc", "target_id", "decl_name", "split", "seed_id"):
        if not isinstance(receipt.get(req_str), str) or not str(receipt.get(req_str)).strip():
            raise AttemptReceiptError(f"Attempt receipt missing required non-empty string field {req_str!r}")
    if receipt.get("tier") not in ("zero_axiom", "standard"):
        raise AttemptReceiptError(f"Unsupported attempt tier: {receipt.get('tier')!r}")

    for idx_field in ("round_idx", "attempt_idx"):
        idx_val = receipt.get(idx_field)
        if isinstance(idx_val, bool) or not isinstance(idx_val, int) or idx_val < 1:
            raise AttemptReceiptError(f"Attempt receipt {idx_field!r} must be a positive int (got {idx_val!r})")

    prompt_text = receipt.get("prompt_text")
    prompt_sha256 = receipt.get("prompt_sha256")
    if not isinstance(prompt_text, str) or not prompt_text.strip():
        raise AttemptReceiptError("Attempt receipt requires non-empty prompt_text.")
    expected_prompt_sha = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
    if prompt_sha256 != expected_prompt_sha:
        raise AttemptReceiptError(
            f"Attempt receipt prompt_sha256 mismatch: got {prompt_sha256!r}, expected {expected_prompt_sha!r}"
        )

    assert_engine_model_allowed(str(receipt.get("model_id") or ""), allow_claude=allow_claude)

    seed_val = receipt.get("seed")
    seed_valid = (isinstance(seed_val, int) and not isinstance(seed_val, bool)) or (
        isinstance(seed_val, str) and bool(seed_val.strip())
    )
    if not seed_valid:
        raise AttemptReceiptError(f"Attempt receipt requires explicit non-empty seed (got {seed_val!r})")

    candidate_code = receipt.get("candidate_code")
    candidate_sha256 = receipt.get("candidate_sha256")
    if not isinstance(candidate_code, str):
        raise AttemptReceiptError("Attempt receipt candidate_code must be a string.")
    expected_cand_sha = hashlib.sha256(candidate_code.encode("utf-8")).hexdigest()
    if candidate_sha256 != expected_cand_sha:
        raise AttemptReceiptError(
            f"Attempt receipt candidate_sha256 mismatch: got {candidate_sha256!r}, expected {expected_cand_sha!r}"
        )

    tokens = receipt.get("tokens")
    if not isinstance(tokens, Mapping):
        raise AttemptReceiptError("Attempt receipt tokens must be a mapping.")
    pt = tokens.get("prompt_tokens")
    ct = tokens.get("completion_tokens")
    tt = tokens.get("total_tokens")
    if not (_is_nonneg_int(pt) and _is_nonneg_int(ct) and _is_nonneg_int(tt)):
        raise AttemptReceiptError(f"Attempt receipt token counts must be non-negative ints: {dict(tokens)!r}")
    if tt != pt + ct:
        raise AttemptReceiptError(
            f"Attempt receipt token sum mismatch: total_tokens={tt} != prompt_tokens({pt}) + completion_tokens({ct})"
        )
    if tokens.get("accounting_mode") not in ALLOWED_TOKEN_ACCOUNTING_MODES:
        raise AttemptReceiptError(f"Unsupported token accounting_mode: {tokens.get('accounting_mode')!r}")
    if not (_is_nonneg_int(tokens.get("prompt_chars")) and _is_nonneg_int(tokens.get("completion_chars"))):
        raise AttemptReceiptError("Attempt receipt tokens must include non-negative prompt_chars and completion_chars.")

    wall_ms = receipt.get("wall_time_ms")
    if not _is_nonneg_finite_number(wall_ms):
        raise AttemptReceiptError(f"Attempt receipt wall_time_ms must be finite and >= 0 (got {wall_ms!r})")
    timing_ms = receipt.get("timing_ms")
    if not isinstance(timing_ms, Mapping):
        raise AttemptReceiptError("Attempt receipt timing_ms must be a mapping.")
    for tkey in ("generation_ms", "prefilter_ms", "prober_ms", "kernel_eval_ms", "total_ms"):
        if not _is_nonneg_finite_number(timing_ms.get(tkey)):
            raise AttemptReceiptError(f"Attempt receipt timing_ms[{tkey!r}] invalid: {timing_ms.get(tkey)!r}")

    gate_verdicts = receipt.get("gate_verdicts")
    if not isinstance(gate_verdicts, Mapping):
        raise AttemptReceiptError("Attempt receipt gate_verdicts must be a mapping.")
    for gkey in REQUIRED_ATTEMPT_GATE_KEYS:
        gval = gate_verdicts.get(gkey)
        if gval not in ALLOWED_GATE_VERDICTS:
            raise AttemptReceiptError(
                f"Attempt receipt gate_verdicts[{gkey!r}] must be in {sorted(ALLOWED_GATE_VERDICTS)} (got {gval!r})"
            )

    promoted = receipt.get("promoted")
    if not isinstance(promoted, bool):
        raise AttemptReceiptError(f"Attempt receipt promoted must be bool (got {promoted!r})")
    failure_reason = receipt.get("failure_reason")
    if not isinstance(failure_reason, str):
        raise AttemptReceiptError("Attempt receipt failure_reason must be a string.")
    if promoted:
        bad_prom_gates = [
            gk for gk in ("model_policy", *PROMOTION_GATE_KEYS) if gate_verdicts.get(gk) != "pass"
        ]
        if bad_prom_gates:
            raise AttemptReceiptError(
                f"Promoted attempt receipt has non-pass promotion gates: {bad_prom_gates}"
            )
        if failure_reason.strip():
            raise AttemptReceiptError(
                f"Promoted attempt receipt must have empty failure_reason (got {failure_reason!r})"
            )
    else:
        if not failure_reason.strip():
            raise AttemptReceiptError("Failed attempt receipt must record a non-empty failure_reason.")

    assert_zero_pii(json.dumps(dict(receipt), sort_keys=True), context="engine_attempt_receipt")


def build_attempt_receipt(
    *,
    episode_id: str,
    target: ProverTarget,
    split_name: str,
    round_idx: int,
    attempt_idx: int,
    seed_id: str,
    model_id: str,
    seed: str | int,
    prompt_text: str,
    candidate_code: str,
    first_unjustified_step: str,
    gate_verdicts: Mapping[str, str],
    promoted: bool,
    failure_reason: str,
    violations: Sequence[str] = (),
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    token_accounting_mode: str = "deterministic_utf8_div4_estimate",
    generation_ms: float = 0.0,
    prefilter_ms: float = 0.0,
    prober_ms: float = 0.0,
    kernel_eval_ms: float = 0.0,
    total_ms: float | None = None,
    kernel_metrics: Mapping[str, Any] | None = None,
    allow_claude: bool = True,
) -> dict[str, Any]:
    """Construct, zero-PII scrub, and fail-closed validate one `physproof-engine-attempt/v1` record."""
    mspec = assert_engine_model_allowed(model_id, allow_claude=allow_claude)
    clean_prompt = scrub_local_paths(prompt_text)
    clean_code = str(candidate_code)
    pt = (
        int(prompt_tokens)
        if (prompt_tokens is not None and prompt_tokens > 0)
        else estimate_tokens_utf8_div4(clean_prompt)
    )
    ct = (
        int(completion_tokens)
        if (completion_tokens is not None and completion_tokens > 0)
        else estimate_tokens_utf8_div4(clean_code)
    )
    gen_ms = round(max(0.0, float(generation_ms)), 3)
    pre_ms = round(max(0.0, float(prefilter_ms)), 3)
    prb_ms = round(max(0.0, float(prober_ms)), 3)
    ker_ms = round(max(0.0, float(kernel_eval_ms)), 3)
    tot_ms = round(max(0.0, float(total_ms)) if total_ms is not None else (gen_ms + pre_ms + prb_ms + ker_ms), 3)

    clean_violations = [scrub_local_paths(str(v)) for v in violations]
    clean_failure = "" if promoted else scrub_local_paths(failure_reason).strip()
    attempt_id = f"{episode_id}:r{round_idx}:a{attempt_idx}:{seed_id}"

    rec: dict[str, Any] = {
        "schema": SCHEMA_ENGINE_ATTEMPT,
        "kernel_authority": KERNEL_AUTHORITY,
        "attempt_id": attempt_id,
        "episode_id": str(episode_id),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target_id": target.target_id,
        "decl_name": target.decl_name,
        "tier": target.tier,
        "split": str(split_name),
        "round_idx": int(round_idx),
        "attempt_idx": int(attempt_idx),
        "seed_id": str(seed_id),
        "seed": seed,
        "model_id": str(model_id),
        "model_canonical_id": mspec["canonical_id"],
        "prompt_text": clean_prompt,
        "prompt_sha256": hashlib.sha256(clean_prompt.encode("utf-8")).hexdigest(),
        "candidate_code": clean_code,
        "candidate_sha256": hashlib.sha256(clean_code.encode("utf-8")).hexdigest(),
        "first_unjustified_step": scrub_local_paths(str(first_unjustified_step or "")),
        "tokens": {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
            "prompt_chars": len(clean_prompt),
            "completion_chars": len(clean_code),
            "accounting_mode": str(token_accounting_mode),
        },
        "wall_time_ms": tot_ms,
        "timing_ms": {
            "generation_ms": gen_ms,
            "prefilter_ms": pre_ms,
            "prober_ms": prb_ms,
            "kernel_eval_ms": ker_ms,
            "total_ms": tot_ms,
        },
        "gate_verdicts": {k: str(gate_verdicts.get(k, "skipped")) for k in REQUIRED_ATTEMPT_GATE_KEYS},
        "promoted": bool(promoted),
        "failure_reason": clean_failure,
        "violations": clean_violations,
        "kernel_metrics": dict(kernel_metrics or {}),
    }
    validate_attempt_receipt(rec, allow_claude=allow_claude)
    return rec


class AttemptReceiptLog:
    """Append-only zero-PII structured per-attempt JSONL logger (pure stdlib, `kernel_authority == 0`)."""

    def __init__(self, jsonl_path: Path | None = None, *, allow_claude: bool = True) -> None:
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        self.allow_claude = allow_claude
        self._records: list[dict[str, Any]] = []

    @property
    def records(self) -> list[dict[str, Any]]:
        return list(self._records)

    def record(self, receipt: Mapping[str, Any]) -> dict[str, Any]:
        rec = dict(receipt)
        validate_attempt_receipt(rec, allow_claude=self.allow_claude)
        line = json.dumps(rec, sort_keys=True, ensure_ascii=False)
        assert_zero_pii(line, context="attempt_receipt_jsonl_line")
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self.jsonl_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(line + "\n")
                fh.flush()
        self._records.append(rec)
        return rec

    @classmethod
    def load_jsonl(cls, jsonl_path: Path, *, allow_claude: bool = True) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        raw_text = Path(jsonl_path).read_text(encoding="utf-8")
        for idx, line in enumerate(raw_text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise AttemptReceiptError(f"Invalid JSON at line {idx} of attempt log: {exc}") from exc
            validate_attempt_receipt(rec, allow_claude=allow_claude)
            records.append(rec)
        return records

    def summary(self) -> dict[str, Any]:
        return summarize_attempt_receipts(self._records)


def summarize_attempt_receipts(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute exact aggregate token, wall-time, gate, and failure-reason statistics over attempt logs."""
    prompt_toks = 0
    comp_toks = 0
    total_wall_ms = 0.0
    promoted_cnt = 0
    failure_reasons: dict[str, int] = {}
    gate_counts: dict[str, dict[str, int]] = {
        gk: {"pass": 0, "fail": 0, "skipped": 0, "not_applicable": 0}
        for gk in REQUIRED_ATTEMPT_GATE_KEYS
    }
    hasher = hashlib.sha256()
    for rec in records:
        toks = rec.get("tokens") or {}
        prompt_toks += int(toks.get("prompt_tokens", 0))
        comp_toks += int(toks.get("completion_tokens", 0))
        total_wall_ms += float(rec.get("wall_time_ms", 0.0))
        if rec.get("promoted") is True:
            promoted_cnt += 1
        else:
            fr = str(rec.get("failure_reason") or "unknown")[:120]
            failure_reasons[fr] = failure_reasons.get(fr, 0) + 1
        gv = rec.get("gate_verdicts") or {}
        for gk in REQUIRED_ATTEMPT_GATE_KEYS:
            val = str(gv.get(gk, "skipped"))
            if val in gate_counts[gk]:
                gate_counts[gk][val] += 1
        hasher.update(json.dumps(dict(rec), sort_keys=True, ensure_ascii=False).encode("utf-8"))
        hasher.update(b"\n")
    return {
        "total_attempts": len(records),
        "promoted_attempts": promoted_cnt,
        "failed_attempts": len(records) - promoted_cnt,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "total_tokens": prompt_toks + comp_toks,
        "total_wall_time_ms": round(total_wall_ms, 3),
        "gate_counts": gate_counts,
        "failure_reason_counts": dict(sorted(failure_reasons.items())),
        "attempts_sha256": hasher.hexdigest(),
    }


# ---------------------------------------------------------------------------
# Stage 4: Persistent `slean` REPL Fast Seed Prober (Zone-1 Untrusted Filter)
# ---------------------------------------------------------------------------
def validate_candidate_seed_detailed(
    target: ProverTarget,
    seed: CandidateSeed,
    *,
    allow_claude: bool = True,
) -> dict[str, Any]:
    """Pre-filter a candidate seed and return per-gate verdicts plus exact violations."""
    errs: list[str] = []
    assert_engine_model_allowed(seed.model_id, allow_claude=allow_claude)
    fus = str(seed.first_unjustified_step or "").strip()
    if fus.lower() in _INVALID_FIRST_UNJUSTIFIED_STEPS:
        errs.append("missing_concrete_first_unjustified_step")

    pin_ok = True
    try:
        assert_statement_pin_preserved(target, seed.candidate_code)
    except StatementPinViolationError as exc:
        pin_ok = False
        errs.append(f"statement_pin_violation:{exc}")

    tactics_ok = True
    try:
        assert_no_forbidden_tactics(seed.candidate_code)
    except ForbiddenTacticError as exc:
        tactics_ok = False
        errs.append(f"forbidden_tactic:{exc}")

    interlock = check_epistemic_quality_interlock(target, seed.candidate_code)
    interlock_ok = bool(interlock.passed)
    if not interlock_ok:
        errs.append(f"epistemic_interlock_rejected:{list(interlock.violations)}")

    return {
        "passed": len(errs) == 0,
        "errors": errs,
        "proof_loc_ratio": float(interlock.proof_loc_ratio),
        "gate_verdicts": {
            "model_policy": "pass",
            "prefilter_statement_pin": "pass" if pin_ok else "fail",
            "prefilter_forbidden_tactics": "pass" if tactics_ok else "fail",
            "prefilter_epistemic_interlock": "pass" if interlock_ok else "fail",
        },
    }


def validate_candidate_seed(
    target: ProverTarget,
    seed: CandidateSeed,
    *,
    allow_claude: bool = True,
) -> tuple[bool, list[str]]:
    """Pre-filter a candidate seed for model policy, `first_unjustified_step`, pin, and forbidden tactics."""
    det = validate_candidate_seed_detailed(target, seed, allow_claude=allow_claude)
    return bool(det["passed"]), list(det["errors"])


def probe_candidate_seeds_with_slean(
    target: ProverTarget,
    seeds: Sequence[CandidateSeed],
    *,
    slean_prober: Callable[[ProverTarget, Sequence[SeedSpec]], Mapping[str, Any]] | None = None,
    repo_dir: Path | None = None,
    use_lake: bool = False,
    slean_toolchain: str | None = None,
    repl_cmd: Sequence[str] | None = None,
    allow_claude: bool = True,
) -> dict[str, Any]:
    """Pre-screen seeds locally, then probe survivors in persistent `slean` REPL (`kernel_authority == 0`)."""
    prefilter_rejections: list[dict[str, Any]] = []
    prefilter_details: dict[str, dict[str, Any]] = {}
    valid_specs: list[SeedSpec] = []
    seed_by_id: dict[str, CandidateSeed] = {}

    for seed in seeds:
        t_pre0 = time.perf_counter()
        det = validate_candidate_seed_detailed(target, seed, allow_claude=allow_claude)
        det["prefilter_ms"] = round((time.perf_counter() - t_pre0) * 1000.0, 3)
        prefilter_details[seed.seed_id] = det
        if not det["passed"]:
            prefilter_rejections.append({"seed_id": seed.seed_id, "errors": list(det["errors"])})
            continue
        valid_specs.append(
            SeedSpec(seed_id=seed.seed_id, code=seed.candidate_code, decl_name=target.decl_name)
        )
        seed_by_id[seed.seed_id] = seed

    if not valid_specs:
        return {
            "trust_class": "C_off_kernel_probe",
            "kernel_authority": KERNEL_AUTHORITY,
            "requires_stock_lean_verification": True,
            "probed_count": 0,
            "prefilter_rejections": prefilter_rejections,
            "prefilter_details": prefilter_details,
            "accepted_seed_ids": [],
            "median_seed_ms": 0.0,
            "verdicts": [],
        }

    if slean_prober is not None:
        raw_probe = dict(slean_prober(target, valid_specs))
    else:
        raw_probe = probe_seed_batch(
            imports=target.imports,
            seeds=valid_specs,
            repo_dir=repo_dir,
            use_lake=use_lake,
            tier=target.tier,
            check_axioms=True,
            slean_toolchain=slean_toolchain,
            repl_cmd=repl_cmd,
        )

    accepted_ids = [
        str(sid) for sid in (raw_probe.get("accepted_seed_ids") or []) if str(sid) in seed_by_id
    ]
    return {
        "trust_class": "C_off_kernel_probe",
        "kernel_authority": KERNEL_AUTHORITY,
        "requires_stock_lean_verification": True,
        "probed_count": len(valid_specs),
        "prefilter_rejections": prefilter_rejections,
        "prefilter_details": prefilter_details,
        "accepted_seed_ids": accepted_ids,
        "median_seed_ms": float(raw_probe.get("median_seed_ms", 0.0)),
        "verdicts": list(raw_probe.get("verdicts") or []),
    }


# ---------------------------------------------------------------------------
# Stage 5: Independent 3-Kernel + Blind 3-Mode `/lean-audit` Promotion Gate
# ---------------------------------------------------------------------------
def _validate_blind_3mode_audits(
    claimant_id: str,
    blind_audits: Sequence[Mapping[str, Any]],
) -> tuple[bool, list[str]]:
    """Enforce blind 3-mode `/lean-audit` routed around the claimant fail-closed."""
    errs: list[str] = []
    claimant_norm = str(claimant_id or "").strip().lower()
    if not claimant_norm:
        errs.append("missing_claimant_id")
    if not isinstance(blind_audits, (list, tuple)) or not blind_audits:
        errs.append("missing_blind_audits")
        return False, errs

    seen_modes: set[str] = set()
    reviewer_ids: set[str] = set()
    for idx, aud in enumerate(blind_audits):
        if not isinstance(aud, Mapping):
            errs.append(f"blind_audit_not_mapping:{idx}")
            continue
        mode = str(aud.get("failure_mode") or "").strip()
        rev = str(aud.get("reviewer_id") or "").strip()
        rev_norm = rev.lower()
        if mode not in REQUIRED_ENGINE_AUDIT_MODES:
            errs.append(f"unknown_audit_mode:{mode!r}")
            continue
        if mode in seen_modes:
            errs.append(f"duplicate_audit_mode:{mode}")
        seen_modes.add(mode)
        if not rev:
            errs.append(f"missing_reviewer_id:{mode}")
        elif claimant_norm and rev_norm == claimant_norm:
            errs.append(f"anti_collusion_self_audit:{mode}:{rev}")
        elif rev_norm in reviewer_ids:
            errs.append(f"duplicate_reviewer_across_modes:{mode}:{rev}")
        else:
            reviewer_ids.add(rev_norm)
        if aud.get("blind_to_claimant_narrative") is not True:
            errs.append(f"unblinded_to_claimant:{mode}")
        if aud.get("blind_to_peer_reviewers") is not True:
            errs.append(f"unblinded_to_peers:{mode}")
        if aud.get("passed") is not True:
            errs.append(f"blind_audit_failed:{mode}")
        if not str(aud.get("finding") or "").strip():
            errs.append(f"empty_audit_finding:{mode}")

    for req_mode in REQUIRED_ENGINE_AUDIT_MODES:
        if req_mode not in seen_modes:
            errs.append(f"missing_required_audit_mode:{req_mode}")

    return len(errs) == 0, errs


def verify_three_kernel_promotion_gate(
    target: ProverTarget,
    candidate_code: str,
    evidence: ThreeKernelEvidence,
    *,
    repo_dir: Path | None = None,
    v2_pin: Mapping[str, Any] | None = None,
    touched_repo_paths: Sequence[str] = (),
    protected_modules: frozenset[str] | None = None,
) -> PromotionGateVerdict:
    """Fail-closed 3-kernel + v2-cone + blind 3-mode `/lean-audit` promotion gate.

    `slean` acceptance alone NEVER grants promotion (`kernel_authority == 0`).
    Every candidate MUST clear:
      1. `source_and_cone`: v2 cone pin, immutable path check, permanent-sorry check,
         statement pin, forbidden-tactic ban, and epistemic quality interlock;
      2. `stock_lean_v4_37`: canonical stock Lean `v4.37.0` (`checked`, `rc == 0`,
         `verified`, allowed axioms only, plus `root_gates_passed` for `standard` tier);
      3. `dual_kernel_cic0`: for `zero_axiom` (or whenever NDJSON is supplied):
         `ndjson_pin.audit_closure` + reference statement comparison + `kernel_primitives`
         + `nanoda_lib` (`proves_target is True`, `changed_builtins == []`, size/time caps)
         + `noetheron.wasm` (`ok is True`, `rc == 0`, `flags == 0`, non-empty `h_sig`);
      4. `blind_3mode_audit`: independent blind 3-mode `/lean-audit` routed around claimant.
    """
    violations: list[str] = []
    failed_gates: list[str] = []

    # --- Gate 1: Source, v2 Cone Pin & Immutable/Permanent-Sorry Firewalls ---
    g1_ok = True
    imm_hits = check_immutable_paths(list(touched_repo_paths))
    if imm_hits:
        g1_ok = False
        violations.append(f"immutable_paths_touched:{imm_hits}")

    if protected_modules is not None and target.frontier_cone:
        try:
            assert_not_protected_permanent_sorry(target.frontier_cone, protected_modules)
        except ProtectedPermanentSorryError as exc:
            g1_ok = False
            violations.append(f"protected_permanent_sorry:{exc}")

    if v2_pin is not None:
        if repo_dir is None:
            g1_ok = False
            violations.append("v2_pin_supplied_without_repo_dir")
        else:
            pin_ok, pin_errs = verify_pin(repo_dir, dict(v2_pin))
            if not pin_ok:
                g1_ok = False
                violations.extend(f"v2_cone_pin_drift:{e}" for e in pin_errs)

    try:
        assert_statement_pin_preserved(target, candidate_code)
    except StatementPinViolationError as exc:
        g1_ok = False
        violations.append(f"statement_pin_violation:{exc}")

    try:
        assert_no_forbidden_tactics(candidate_code)
    except ForbiddenTacticError as exc:
        g1_ok = False
        violations.append(f"forbidden_tactic:{exc}")

    interlock = check_epistemic_quality_interlock(target, candidate_code)
    if not interlock.passed:
        g1_ok = False
        violations.append(f"epistemic_interlock:{list(interlock.violations)}")

    if not g1_ok:
        failed_gates.append("source_and_cone")

    # --- Gate 2: Canonical Stock Lean v4.37.0 Verification ---
    g2_ok = True
    if target.tier not in ("zero_axiom", "standard"):
        g2_ok = False
        violations.append(f"unsupported_target_tier:{target.tier!r}")
    se = evidence.stock_eval or {}
    if se.get("checked") is not True or se.get("rc") != 0 or se.get("verified") is not True:
        g2_ok = False
        violations.append(
            f"stock_lean_not_verified:checked={se.get('checked')!r},rc={se.get('rc')!r},verified={se.get('verified')!r}"
        )
    allowed_axioms = ZERO_AXIOMS if target.tier == "zero_axiom" else STANDARD_AXIOMS
    raw_axioms = se.get("axioms") if isinstance(se, Mapping) else None
    if not isinstance(raw_axioms, (list, tuple)) or not all(isinstance(a, str) and a.strip() for a in raw_axioms):
        g2_ok = False
        violations.append("stock_lean_axioms_missing_or_malformed")
        axioms: tuple[str, ...] = ()
    else:
        axioms = tuple(raw_axioms) if isinstance(raw_axioms, (list, tuple)) else ()
    bad_axioms = sorted(a for a in axioms if a not in allowed_axioms)
    if "sorryAx" in axioms or bad_axioms:
        g2_ok = False
        violations.append(f"stock_lean_disallowed_axioms:{bad_axioms or ['sorryAx']}")
    if target.tier == "standard" and not evidence.root_gates_passed:
        g2_ok = False
        violations.append("standard_tier_requires_root_gates_passed")
    if not g2_ok:
        failed_gates.append("stock_lean_v4_37")

    # --- Gate 3: Independent Kernel NDJSON + Primitives + nanoda_lib + noetheron.wasm ---
    g3_ok = True
    require_dual_wasm = (target.tier != "standard") or (evidence.ndjson_text is not None)
    if require_dual_wasm:
        if not evidence.ndjson_text:
            g3_ok = False
            violations.append("missing_ndjson_closure_for_dual_kernel_gate")
        else:
            try:
                pin_rep = audit_closure(
                    evidence.ndjson_text.split("\n"),
                    target.decl_name,
                    tier=target.tier,
                )
                if not pin_rep.get("policy_ok"):
                    g3_ok = False
                    violations.append(f"ndjson_pin_failed:{pin_rep.get('policy_violations')}")
            except Exception as exc:
                g3_ok = False
                violations.append(f"ndjson_pin_error:{str(exc)[:180]}")

            if not evidence.reference_ndjson_text:
                g3_ok = False
                violations.append("missing_reference_ndjson_for_statement_comparison")
            else:
                try:
                    stmt_ok, cmp_rep = compare_challenge_closures(
                        parse_ndjson_lines(evidence.reference_ndjson_text.split("\n")),
                        parse_ndjson_lines(evidence.ndjson_text.split("\n")),
                        target.decl_name,
                        tier=target.tier,
                    )
                    if not stmt_ok:
                        g3_ok = False
                        violations.append(f"ndjson_statement_mismatch:{cmp_rep.get('errors')}")
                except Exception as exc:
                    g3_ok = False
                    violations.append(f"ndjson_compare_error:{str(exc)[:180]}")

            try:
                prim = prepare_primitive_audit(evidence.ndjson_text)
                if prim.violations:
                    g3_ok = False
                    violations.append(f"kernel_primitives_failed:{prim.violations}")
            except Exception as exc:
                g3_ok = False
                violations.append(f"kernel_primitives_error:{str(exc)[:180]}")

        # nanoda_lib 0.4.33 kernel.wasm MUST explicitly prove target with zero changed_builtins
        nanoda = evidence.nanoda_report or {}
        if nanoda.get("ok") is not True:
            g3_ok = False
            violations.append(f"nanoda_ok_not_true:{nanoda.get('ok')!r}")
        if nanoda.get("proves_target") is not True:
            g3_ok = False
            violations.append(f"nanoda_proves_target_not_true:{nanoda.get('proves_target')!r}")
        changed_b = nanoda.get("changed_builtins")
        if not isinstance(changed_b, (list, tuple)) or len(changed_b) != 0:
            g3_ok = False
            violations.append(f"nanoda_changed_builtins_nonempty:{changed_b!r}")
        raw_b = nanoda.get("raw_bytes")
        if isinstance(raw_b, bool) or not isinstance(raw_b, int) or raw_b <= 0 or raw_b > MAX_WASM_RAW_BYTES:
            g3_ok = False
            violations.append(f"nanoda_raw_bytes_out_of_bounds:{raw_b!r}")
        wasm_ms = nanoda.get("wasm_elapsed_ms")
        if (
            isinstance(wasm_ms, bool)
            or not isinstance(wasm_ms, (int, float))
            or not math.isfinite(float(wasm_ms))
            or float(wasm_ms) < 0.0
            or float(wasm_ms) > MAX_WASM_VERIFY_MS
        ):
            g3_ok = False
            violations.append(f"nanoda_elapsed_ms_out_of_bounds:{wasm_ms!r}")

        # #![no_std] noetheron.wasm independent BDAG check
        noeth = evidence.noetheron_report or {}
        noeth_rc = noeth.get("rc")
        noeth_flags = noeth.get("flags")
        if (
            noeth.get("ok") is not True
            or isinstance(noeth_rc, bool)
            or not isinstance(noeth_rc, int)
            or noeth_rc != 0
            or isinstance(noeth_flags, bool)
            or not isinstance(noeth_flags, int)
            or noeth_flags != 0
            or not str(noeth.get("h_sig") or "").strip()
        ):
            g3_ok = False
            violations.append(
                f"noetheron_wasm_failed:ok={noeth.get('ok')!r},rc={noeth_rc!r},flags={noeth_flags!r}"
            )

    if not g3_ok:
        failed_gates.append("dual_kernel_cic0")

    # --- Gate 4: Independent Blind 3-Mode `/lean-audit` Routed Around Claimant ---
    g4_ok, g4_errs = _validate_blind_3mode_audits(evidence.claimant_id, evidence.blind_audits)
    if not g4_ok:
        failed_gates.append("blind_3mode_audit")
        violations.extend(g4_errs)

    promoted = g1_ok and g2_ok and g3_ok and g4_ok
    return PromotionGateVerdict(
        promoted=promoted,
        failed_gates=tuple(failed_gates),
        violations=tuple(violations),
        gate_checks={
            "source_and_cone": g1_ok,
            "stock_lean_v4_37": g2_ok,
            "dual_kernel_cic0": g3_ok,
            "blind_3mode_audit": g4_ok,
        },
        proof_sha256=hashlib.sha256(candidate_code.encode("utf-8")).hexdigest(),
        kernel_authority=KERNEL_AUTHORITY,
    )


# ---------------------------------------------------------------------------
# Stage 6: Honest `patience = 3` Saturation Tracker (`guards/saturation.py`)
# ---------------------------------------------------------------------------
class ProverSaturationTracker:
    """Tracks frontier proof rounds and triggers honest `P8` stop on `patience = 3` saturation."""

    def __init__(self, *, patience: int = DEFAULT_SATURATION_PATIENCE, max_rounds: int = 12) -> None:
        if patience < 1:
            raise EngineLoopError(f"saturation patience must be >= 1 (got {patience})")
        self.patience = int(patience)
        self.max_rounds = int(max_rounds)
        self._entries: list[dict[str, Any]] = []

    def observe_round(
        self,
        *,
        progress_score: float,
        first_unjustified_step: str,
    ) -> SaturationDecision:
        fus = str(first_unjustified_step or "").strip()
        if fus.lower() in _INVALID_FIRST_UNJUSTIFIED_STEPS:
            fus = "unspecified_proof_obstruction"
        self._entries.append(
            {
                "log_b10_trial_adjusted": float(progress_score),
                "first_unjustified_step": fus,
            }
        )
        return evaluate_wave2_saturation(
            self._entries,
            patience=self.patience,
            min_log_b10_gain_nats=0.05,
            max_cumulative_trials=self.max_rounds,
            max_consecutive_same_obstruction=self.patience,
        )


# ---------------------------------------------------------------------------
# Stage 7: End-to-End Closed-Loop Frontier Engine Driver
# ---------------------------------------------------------------------------
def run_closed_loop_engine_episode(
    target: ProverTarget,
    *,
    config: EngineLoopConfig | None = None,
    candidate_generator: Callable[[ProverTarget, int, str], Sequence[CandidateSeed]],
    three_kernel_evaluator: Callable[[ProverTarget, CandidateSeed], ThreeKernelEvidence],
    slean_prober: Callable[[ProverTarget, Sequence[SeedSpec]], Mapping[str, Any]] | None = None,
    sim_ledger: SimLedger | None = None,
    split_name: str = "evolve",
    speculative_falsifier_obligation: SpeculativeObligation | None = None,
    repo_dir: Path | None = None,
    v2_pin: Mapping[str, Any] | None = None,
    touched_repo_paths: Sequence[str] = (),
    protected_modules: frozenset[str] | None = None,
    manuscript_level: bool = False,
    attempt_log: AttemptReceiptLog | None = None,
    episode_id: str | None = None,
    default_prompt_builder: Callable[[ProverTarget, int, str], str] | None = None,
    default_seed: str | int | None = None,
) -> dict[str, Any]:
    """Run one bounded closed-loop frontier engine episode with zero kernel authority."""
    cfg = config or EngineLoopConfig()
    assert_autonomous_rsi_allowed(
        cfg.autonomous_rsi_enabled,
        operator_authorized=cfg.operator_authorized_autonomous_rsi,
    )
    policy_spec = assert_engine_model_allowed(cfg.policy_model, allow_claude=cfg.allow_claude_seeds)
    resolved_episode_id = (
        str(episode_id).strip()
        if (episode_id is not None and str(episode_id).strip())
        else f"ep:{target.target_id}:{split_name}"
    )

    if protected_modules is not None and target.frontier_cone:
        assert_not_protected_permanent_sorry(target.frontier_cone, protected_modules)

    if manuscript_level and not cfg.allow_manuscript_targets:
        receipt = {
            "schema": SCHEMA_ENGINE_LOOP,
            "kernel_authority": KERNEL_AUTHORITY,
            "trust_tier": TRUST_TIER_CLASS_C,
            "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
            "sub_neon_open_weights_disabled": SUB_NEON_OPEN_WEIGHTS_DISABLED,
            "target_id": target.target_id,
            "outcome": "deferred_manuscript_level_target",
            "promoted": False,
            "rounds_executed": 0,
            "policy_model": policy_spec["canonical_id"],
            "reason": "Open manuscript-level target left honestly sorry'd (allow_manuscript_targets=False).",
        }
        assert_zero_pii(json.dumps(receipt, sort_keys=True), context="engine_loop_manuscript_defer")
        return receipt

    # Enforce X_heldout isolation: NEVER write held-out attempts into ForgeSIM!
    can_write_sim = sim_ledger is not None and split_name == "evolve"
    if sim_ledger is not None and split_name == "evolve" and target.target_id in sim_ledger._held_out_ids:
        raise HeldOutLeakageError(
            f"Refusing to run evolve-mode SIM episode on held-out target {target.target_id!r}."
        )

    # 1. Pre-proving immune screen (`forge/falsifier_sim_hook.py`)
    immune_screen: dict[str, Any] | None = None
    if speculative_falsifier_obligation is not None:
        immune_screen = run_pre_proving_immune_screen(
            speculative_falsifier_obligation,
            sim_ledger=sim_ledger if can_write_sim else None,
            policy_model=policy_spec["canonical_id"] if policy_spec["family"] != "claude" else DEFAULT_PHYSPROOF_MODEL,
            verify_kernels=cfg.verify_falsifier_kernels,
        )
        if immune_screen["status"] == STATUS_FALSIFIED_CLASS_A and immune_screen["should_invoke_prover"] is False:
            receipt = {
                "schema": SCHEMA_ENGINE_LOOP,
                "kernel_authority": KERNEL_AUTHORITY,
                "trust_tier": TRUST_TIER_CLASS_C,
                "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
                "sub_neon_open_weights_disabled": SUB_NEON_OPEN_WEIGHTS_DISABLED,
                "target_id": target.target_id,
                "split": split_name,
                "policy_model": policy_spec["canonical_id"],
                "outcome": "falsified_class_a_before_prove",
                "promoted": False,
                "saved_prover_budget": True,
                "rounds_executed": 0,
                "immune_screen": immune_screen,
                "round_history": [],
            }
            assert_zero_pii(json.dumps(receipt, sort_keys=True), context="engine_loop_falsified")
            return receipt

    # 2. Bounded `/theorem-solve` rounds with `slean` + 3-kernel gate + `patience = 3` saturation
    sim_model_for_ledger = (
        policy_spec["canonical_id"] if policy_spec["family"] != "claude" else DEFAULT_PHYSPROOF_MODEL
    )
    tracker = ProverSaturationTracker(patience=cfg.saturation_patience, max_rounds=cfg.max_rounds)
    round_history: list[dict[str, Any]] = []
    episode_attempts: list[dict[str, Any]] = []
    attempt_counter = 0
    outcome = "exhausted_round_budget"
    promoted_verdict: dict[str, Any] | None = None
    final_saturation: dict[str, Any] | None = None

    for round_idx in range(1, cfg.max_rounds + 1):
        sim_context = ""
        if can_write_sim and sim_ledger is not None:
            sim_context = render_sim_for_optimizer(
                sim_ledger,
                held_out_ids=sorted(sim_ledger._held_out_ids),
                current_policy_model=sim_model_for_ledger,
            )

        t_gen0 = time.perf_counter()
        seeds = list(candidate_generator(target, round_idx, sim_context))
        gen_batch_ms = round((time.perf_counter() - t_gen0) * 1000.0, 3)

        t_probe0 = time.perf_counter()
        probe = probe_candidate_seeds_with_slean(
            target,
            seeds,
            slean_prober=slean_prober,
            repo_dir=repo_dir,
            allow_claude=cfg.allow_claude_seeds,
        )
        probe_batch_ms = round((time.perf_counter() - t_probe0) * 1000.0, 3)
        seed_map = {s.seed_id: s for s in seeds}
        prefilter_details = probe.get("prefilter_details") or {}
        probe_verdict_by_id = {
            str(v.get("seed_id") or ""): v for v in (probe.get("verdicts") or []) if isinstance(v, Mapping)
        }
        accepted_set = set(probe["accepted_seed_ids"])

        round_verdicts: list[dict[str, Any]] = []
        round_promoted = False
        round_obstruction = (
            seeds[0].first_unjustified_step
            if seeds
            else f"no_candidate_seeds_round_{round_idx}"
        )

        # Evaluate 3-kernel promotion gate on prober-accepted candidates
        kernel_results_by_id: dict[str, tuple[PromotionGateVerdict, ThreeKernelEvidence, float]] = {}
        for sid in probe["accepted_seed_ids"]:
            cand = seed_map[sid]
            t_k0 = time.perf_counter()
            evidence = three_kernel_evaluator(target, cand)
            verdict = verify_three_kernel_promotion_gate(
                target,
                cand.candidate_code,
                evidence,
                repo_dir=repo_dir,
                v2_pin=v2_pin,
                touched_repo_paths=touched_repo_paths,
                protected_modules=protected_modules,
            )
            k_ms = round((time.perf_counter() - t_k0) * 1000.0, 3)
            kernel_results_by_id[sid] = (verdict, evidence, k_ms)
            vdict = verdict.to_dict()
            vdict["seed_id"] = sid
            round_verdicts.append(vdict)
            if verdict.promoted:
                round_promoted = True
                promoted_verdict = vdict
                break
            round_obstruction = ";".join(verdict.failed_gates) or cand.first_unjustified_step

        # Record structured zero-PII per-attempt receipt for EVERY candidate generated in this round
        per_seed_gen_ms = round(gen_batch_ms / max(1, len(seeds)), 3)
        for cand in seeds:
            attempt_counter += 1
            sid = cand.seed_id
            pre_det = prefilter_details.get(sid) or {}
            gmap: dict[str, str] = {k: "skipped" for k in REQUIRED_ATTEMPT_GATE_KEYS}
            for gk, gv in (pre_det.get("gate_verdicts") or {}).items():
                if gk in gmap:
                    gmap[gk] = str(gv)

            violations_list: list[str] = list(pre_det.get("errors") or [])
            k_metrics: dict[str, Any] = {
                "proof_loc_ratio": float(pre_det.get("proof_loc_ratio", 0.0)),
            }
            prb_ms = 0.0
            ker_ms = 0.0
            is_promoted = False
            fail_reason = ""

            if not pre_det.get("passed", False):
                fail_reason = f"prefilter_rejected:{violations_list[0]}" if violations_list else "prefilter_rejected"
            else:
                pv = probe_verdict_by_id.get(sid) or {}
                prb_ms = float(pv.get("elapsed_ms", probe_batch_ms / max(1, probe["probed_count"])))
                if sid in accepted_set:
                    gmap["prober"] = "pass"
                    if sid in kernel_results_by_id:
                        k_verdict, k_ev, ker_ms = kernel_results_by_id[sid]
                        for gk in PROMOTION_GATE_KEYS:
                            gmap[gk] = "pass" if k_verdict.gate_checks.get(gk) else "fail"
                        is_promoted = bool(k_verdict.promoted)
                        violations_list.extend(k_verdict.violations)
                        se = k_ev.stock_eval or {}
                        nanoda = k_ev.nanoda_report or {}
                        noeth = k_ev.noetheron_report or {}
                        k_metrics.update(
                            {
                                "stock_rc": se.get("rc"),
                                "stock_verified": se.get("verified"),
                                "stock_elapsed_ms": se.get("elapsed_ms"),
                                "axioms": list(se.get("axioms") or []) if isinstance(se.get("axioms"), (list, tuple)) else [],
                                "nanoda_ok": nanoda.get("ok"),
                                "nanoda_proves_target": nanoda.get("proves_target"),
                                "nanoda_decls_checked": nanoda.get("decls_checked"),
                                "nanoda_wasm_ms": nanoda.get("wasm_elapsed_ms"),
                                "noetheron_ok": noeth.get("ok"),
                                "noetheron_rc": noeth.get("rc"),
                                "noetheron_flags": noeth.get("flags"),
                                "noetheron_hsig": noeth.get("h_sig"),
                                "noetheron_wasm_ms": noeth.get("wasm_elapsed_ms"),
                            }
                        )
                        if not is_promoted:
                            fg = ",".join(k_verdict.failed_gates) or "promotion_gate"
                            first_v = k_verdict.violations[0] if k_verdict.violations else fg
                            fail_reason = f"promotion_gate_failed:{fg}:{first_v}"
                    else:
                        fail_reason = "not_evaluated_after_earlier_seed_promoted"
                else:
                    gmap["prober"] = "fail"
                    perrs = [str(e) for e in (pv.get("errors") or [])]
                    violations_list.extend(perrs)
                    if pv.get("axioms") is not None:
                        k_metrics["prober_axioms"] = list(pv.get("axioms") or [])
                    fail_reason = (
                        f"prober_rejected:{perrs[0]}" if perrs else "prober_rejected:seed_not_accepted"
                    )

            prompt_txt = cand.prompt_text.strip()
            if not prompt_txt:
                if default_prompt_builder is not None:
                    prompt_txt = str(default_prompt_builder(target, round_idx, sim_context))
                else:
                    prompt_txt = (
                        f"target={target.target_id} decl={target.decl_name} tier={target.tier} "
                        f"round={round_idx}\n{target.statement_code}"
                    )
                    if sim_context:
                        prompt_txt = f"{prompt_txt}\n\n[sim_context]\n{sim_context}"

            seed_val: str | int
            if isinstance(cand.sampling_seed, int) and not isinstance(cand.sampling_seed, bool):
                seed_val = cand.sampling_seed
            elif isinstance(cand.sampling_seed, str) and cand.sampling_seed.strip():
                seed_val = cand.sampling_seed.strip()
            elif default_seed is not None and (
                (isinstance(default_seed, int) and not isinstance(default_seed, bool))
                or (isinstance(default_seed, str) and default_seed.strip())
            ):
                seed_val = default_seed
            else:
                seed_val = f"round-{round_idx}:{sid}"

            att_rec = build_attempt_receipt(
                episode_id=resolved_episode_id,
                target=target,
                split_name=split_name,
                round_idx=round_idx,
                attempt_idx=attempt_counter,
                seed_id=sid,
                model_id=cand.model_id,
                seed=seed_val,
                prompt_text=prompt_txt,
                candidate_code=cand.candidate_code,
                first_unjustified_step=cand.first_unjustified_step,
                gate_verdicts=gmap,
                promoted=is_promoted,
                failure_reason=fail_reason,
                violations=violations_list,
                prompt_tokens=cand.prompt_tokens if cand.prompt_tokens > 0 else None,
                completion_tokens=cand.completion_tokens if cand.completion_tokens > 0 else None,
                token_accounting_mode=cand.token_accounting_mode,
                generation_ms=cand.generation_ms if cand.generation_ms > 0.0 else per_seed_gen_ms,
                prefilter_ms=float(pre_det.get("prefilter_ms", 0.0)),
                prober_ms=prb_ms,
                kernel_eval_ms=ker_ms,
                kernel_metrics=k_metrics,
                allow_claude=cfg.allow_claude_seeds,
            )
            if attempt_log is not None:
                attempt_log.record(att_rec)
            episode_attempts.append(att_rec)

        if not probe["accepted_seed_ids"]:
            if probe["prefilter_rejections"]:
                round_obstruction = str(probe["prefilter_rejections"][0]["errors"][0])[:160]
            elif probe["verdicts"]:
                errs = probe["verdicts"][0].get("errors") or []
                if errs:
                    round_obstruction = str(errs[0])[:160]

        progress_score = 1.0 if round_promoted else (0.5 if probe["accepted_seed_ids"] else 0.0)
        sat_dec = tracker.observe_round(
            progress_score=progress_score,
            first_unjustified_step=round_obstruction,
        )
        final_saturation = sat_dec.to_dict()

        if can_write_sim and sim_ledger is not None:
            staged = sim_ledger.stage_attempt(
                root_cause=f"Engine loop frontier target {target.target_id} ({target.tier})",
                action_summary=f"Round {round_idx}: probed {probe['probed_count']} seed(s) via slean + 3-kernel gate",
                predicted_targets=[target.target_id],
                touched_components=cfg.touched_components,
                table4_category="inherited_and_extended",
                provenance={
                    "policy_model": sim_model_for_ledger,
                    "lean_version": DEFAULT_STOCK_LEAN_VERSION,
                    "tier": target.tier,
                    "track_id": "engine_loop_v1",
                    "round": round_idx,
                },
                stratum=target.tier,
                baseline_passed_targets=[],
            )
            sim_ledger.commit_attempt_outcome(
                attempt_id=staged.attempt_id,
                passed_targets=[target.target_id] if round_promoted else [],
                total=max(1, len(sim_ledger._evolve_ids)),
                observation_summary=(
                    f"PROMOTED_3KERNEL_VERIFIED round={round_idx}"
                    if round_promoted
                    else f"P8_OBSTRUCTION round={round_idx} sat={sat_dec.status} first_unjustified_step={round_obstruction}"
                ),
                cu_consumed=0.0,
                reverted_or_replaced=not round_promoted,
            )

        round_history.append(
            {
                "round": round_idx,
                "seeds_generated": len(seeds),
                "slean_probed": probe["probed_count"],
                "slean_accepted_ids": list(probe["accepted_seed_ids"]),
                "slean_median_ms": probe["median_seed_ms"],
                "promotion_verdicts": round_verdicts,
                "first_unjustified_step": round_obstruction,
                "saturation": final_saturation,
            }
        )

        if round_promoted:
            outcome = "promoted_verified"
            break
        if sat_dec.saturated:
            outcome = "saturated_p8_handoff"
            break

    receipt = {
        "schema": SCHEMA_ENGINE_LOOP,
        "episode_id": resolved_episode_id,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kernel_authority": KERNEL_AUTHORITY,
        "trust_tier": TRUST_TIER_CLASS_C,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "sub_neon_open_weights_disabled": SUB_NEON_OPEN_WEIGHTS_DISABLED,
        "target_id": target.target_id,
        "decl_name": target.decl_name,
        "tier": target.tier,
        "split": split_name,
        "policy_model": policy_spec["canonical_id"],
        "outcome": outcome,
        "promoted": promoted_verdict is not None,
        "rounds_executed": len(round_history),
        "promoted_verdict": promoted_verdict,
        "saturation_state": final_saturation,
        "immune_screen": immune_screen,
        "round_history": round_history,
        "attempt_receipts": episode_attempts,
        "attempt_summary": summarize_attempt_receipts(episode_attempts),
        "sim_ledger_sha256": sim_ledger.ledger_sha256() if sim_ledger is not None else None,
    }
    assert_zero_pii(json.dumps(receipt, sort_keys=True), context="engine_loop_episode_receipt")
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Closed-loop PhysProof frontier engine driver (zero kernel authority, pure stdlib)."
    )
    ap.add_argument("--physproof-dir", required=True, help="Path to PhysProof checkout for frontier discovery")
    ap.add_argument("--policy-model", default=DEFAULT_PHYSPROOF_MODEL)
    ap.add_argument("--include-manuscript-level", action="store_true")
    ap.add_argument("--out", default="", help="Optional output JSON report path")
    args = ap.parse_args(argv)

    assert_autonomous_rsi_allowed(AUTONOMOUS_RSI_DEFAULT_ENABLED)
    model_spec = assert_engine_model_allowed(args.policy_model)
    frontier = discover_frontier_targets(
        Path(args.physproof_dir),
        include_manuscript_level=bool(args.include_manuscript_level),
    )
    summary = {
        "schema": SCHEMA_ENGINE_LOOP,
        "kernel_authority": KERNEL_AUTHORITY,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "sub_neon_open_weights_disabled": SUB_NEON_OPEN_WEIGHTS_DISABLED,
        "policy_model": model_spec["canonical_id"],
        "protected_permanent_count": frontier["protected_permanent_count"],
        "open_sorry_count": frontier["open_sorry_count"],
        "open_manuscript_sorry_count": frontier["open_manuscript_sorry_count"],
        "live_axiom_count": frontier["live_axiom_count"],
        "actionable_count": frontier["actionable_count"],
        "deferred_manuscript_count": frontier["deferred_manuscript_count"],
    }
    rendered = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    assert_zero_pii(rendered, context="engine_loop_cli_summary")
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
