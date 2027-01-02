#!/usr/bin/env python3
"""Round 8 TEACH Blind Exam, Low-DoF Abstention Gate, Freeze Manifest & Manual G2/G3 Harness.

Pure Python >= 3.10 standard-library module (`pyproject.toml` `[project].dependencies == []`,
`KERNEL_AUTHORITY == 0`, `EPISTEMIC_LABEL == "computed_not_proved"`,
`AUTONOMOUS_RSI_DEFAULT_ENABLED == False`). PyTorch is NEVER imported at module import time;
neural checkpoints are loaded lazily via `campaigns.r8_teach_models.load_premise_finder_from_checkpoint`
only when explicitly requested by CLI/runtime callers.

Implements the pre-registered Round 8 TEACH evaluation and generation-control protocol
(`docs/research/2027-01-01_r8_teach_plan.md` §3.2, §3.3, §4.1–§4.4, §5, §6.1, §7):
  1. Low-DoF `AbstentionGate` (`<= 2` scalar parameters — Plan C3 / §3.2):
       - `AbstentionGateConfig` + fail-closed `assert_low_dof_abstention_gate` rejecting
         `> 2` scalar tunable params or non-finite thresholds.
       - `detect_goal_namespaces` recognizing custom definitions in BOTH `PhysProof` and
         `TauCeti` namespaces alongside `Mathlib`.
       - `should_abstain` + `LowDofAbstentionGate` returning empty search packet `[]` on
         empty hits, low top-1 score, or narrow top-1/top-2 margin.
       - `calibrate_abstention_gate_on_practice` (`<= 36` hard-capped grid; identical
         procedure for both `neural_gated` and `two_step_gated`, fail-closed against
         exam/test split leakage).
  2. Pre-Evaluation Freeze Manifest (`build_teach_freeze_manifest`,
     `verify_teach_freeze_manifest` — Plan C5 / §4.2):
       - Locks `primary_model_arch`, `primary_seed_or_ensemble`, `primary_checkpoint_sha256`,
         `abstention_thresholds_sha256` (covering both `neural_gated` and `two_step_gated`),
         `vocab_sha256`, `ubiquitous_filter_sha256`, `tactic_meta_constants_sha256`,
         `practice_40_goals_sha256`, `sealed_exam_120_goals_sha256`,
         `kernel_authority == 0`, `epistemic_label == "computed_not_proved"`,
         `autonomous_rsi_default_enabled == False`, and
         `prover_model == "Gemini Neon (XHigh)"` (enforced via `guards.model_policy`).
  3. 4-Arm Interleaved Blind Exam Primitives (`TEACH-5` — Plan §4.3):
       - Exact 4-arm set `EXAM_ARMS = ("no_search", "two_step_ungated", "two_step_gated",
         "neural_gated")`, deterministic per-goal interleaved scheduler
         `build_interleaved_arm_schedule`, proof-stripped `format_retrieval_packet`,
         blinding-uniform `build_blind_prover_prompt`, fail-closed
         `assert_zero_extra_tool_calls` (only `finish` permitted),
         single-file read-only `LEAN_PATH` stock Lean `v4.37.0` verifier
         `TeachGoalLeanVerifier` (`LEAN_NUM_THREADS=6`, zero `lake build`, `#s`-safe
         statement-header SHA-256 pinning, multiline `#print axioms` verification), and
         `evaluate_t2_four_arm_results` with worst-case infrastructure-failure sensitivity
         routed through `evaluate_t1_t2_t3_gates`.
  4. Manual Generation `G2`/`G3` + `G2_ctrl`/`G3_ctrl` Builder & `T3` Evaluator (`TEACH-6`
     — Plan §4.4, §5):
       - `build_matched_generation_splits` enforcing `assert_disjoint_from_t3_eval`,
         exam-goal disjointness (`goal_names`, `modules`, `type_graph` SHA-256),
         `check_t3_generation_floor` (`>= 50` G2 / `>= 100` G3 cumulative), exact matched
         `(N_thm, N_have)` sampling from the held-out `Mathlib` reservoir, and fail-closed
         `assert_generation_parity`.
       - `evaluate_t3_generations` enforcing identical frozen pre-`G1` candidate index
         SHA-256, 10,000-resample paired bootstrap 95% CIs on `(G3 - G1)` and
         `(G3 - G3_ctrl)`, and routing through `evaluate_t1_t2_t3_gates`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import datetime as dt
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

from campaigns.r8_teach_baselines import (
    ALL_BASELINE_NAMES,
    BM25Finder,
    GoalRecord,
    HybridBM25NameFinder,
    MostUsedFinder,
    NameMatchFinder,
    PremiseRecord,
    SplitLeakageError,
    T2_ALPHA,
    T3_MIN_NEW_THEOREMS_G2,
    T3_MIN_NEW_THEOREMS_G3_CUMULATIVE,
    TwoStepSearchFinder,
    _is_forbidden_module,
    _strip_proof_body_from_statement,
    assert_no_test_split_leakage,
    check_t3_added_theorem_floor,
    coerce_goal_record,
    coerce_premise_record,
    deduplicate_t1_against_train,
    evaluate_t1_t2_t3_gates,
    exact_mcnemar_two_sided,
    extract_graph_constants,
    filter_tactic_meta_premises,
    module_clustered_bootstrap_ci,
    paired_bootstrap_ci,
    recall_at_k,
    select_t1_cutoff_commit,
)
from campaigns.r8_teach_extract import (
    SNAPSHOT_COMMIT,
    assert_disjoint_from_t3_eval,
    assert_module_allowed,
    assert_no_autogen_leakage,
    assert_no_sorry_ax,
    compute_normalized_type_graph_hash,
)
from campaigns.r8_teach_models import (
    SUPPORTED_ARCHS,
    _atomic_write_text,
    assert_generation_parity,
    check_t3_generation_floor,
    load_jsonl_records,
    load_premise_finder_from_checkpoint,
    load_tactic_meta_constants_from_dir,
    load_teach_dataset,
)
from forge.engine_loop import scrub_local_paths
from forge.engine_runner import (
    _shared_lean_slot_lock,
    format_raw_compiler_diagnostics,
    locate_stock_lean_toolchain_bin,
)
from forge.prover_swarm import (
    DEFAULT_STOCK_LEAN_VERSION,
    FORBIDDEN_TACTIC_PATTERNS,
    StatementPinViolationError,
    normalize_statement_header,
    strip_lean_comments,
)
from forge.slean_repl_prober import STANDARD_AXIOMS, ZERO_AXIOMS
from guards.model_policy import (
    DEFAULT_PHYSPROOF_MODEL,
    ModelPolicyViolationError,
    assert_physproof_model_allowed,
)
from guards.pple_receipt import assert_zero_pii

# ---------------------------------------------------------------------------
# Frozen Epistemic, Blinding & Protocol Constants
# ---------------------------------------------------------------------------
SCHEMA_R8_TEACH_EXAM: str = "physproof-r8-teach-exam/v1"
SCHEMA_TEACH_FREEZE_MANIFEST: str = "physproof-r8-teach-freeze-manifest/v1"
SCHEMA_T2_EVAL_REPORT: str = "physproof-r8-teach-t2-eval/v1"
SCHEMA_GEN_SPLITS_MANIFEST: str = "physproof-r8-teach-gen-splits/v1"
SCHEMA_T3_EVAL_REPORT: str = "physproof-r8-teach-t3-eval/v1"

KERNEL_AUTHORITY: int = 0
EPISTEMIC_LABEL: str = "computed_not_proved"
AUTONOMOUS_RSI_DEFAULT_ENABLED: bool = False
REQUIRED_PROVER_MODEL: str = DEFAULT_PHYSPROOF_MODEL  # "Gemini Neon (XHigh)"

MAX_ABSTENTION_SCALAR_PARAMS: int = 2
MAX_CALIBRATION_GRID_SIZE: int = 36
MAX_INFRA_RETRIES: int = 2
MAX_EXAM_ROUNDS: int = 3
DEFAULT_LEAN_NUM_THREADS: int = 6
DEFAULT_LEAN_TIMEOUT_S: int = 180

EXAM_ARMS: tuple[str, ...] = (
    "no_search",
    "two_step_ungated",
    "two_step_gated",
    "neural_gated",
)
CONTROL_ARMS: tuple[str, ...] = (
    "no_search",
    "two_step_ungated",
    "two_step_gated",
)
GATED_ARMS: tuple[str, ...] = ("two_step_gated", "neural_gated")
ALLOWED_PROVER_TOOLS: frozenset[str] = frozenset({"finish"})
ALLOWED_STRATA: frozenset[str] = frozenset({"physproof", "mathlib"})
SUPPORTED_PRIMARY_ARCHS: tuple[str, ...] = SUPPORTED_ARCHS

# Pre-registered SHA-256 goal locks from docs/research/2027-01-01_r8_teach_plan.md §6.1
LOCKED_PRACTICE_40_GOALS_SHA256: str = (
    "92c2c415b8431ec252d095699317371171fa7490a481680076ebea35b0695138"
)
LOCKED_SEALED_EXAM_120_GOALS_SHA256: str = (
    "3c1b497b78b38f8b88bf5bf51b27d46a85944eb1d1aa4bd85c371c25b0723191"
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_IMPORT_LINE_RE = re.compile(r"^(?:public\s+)?import\s+([A-Za-z0-9_.']+)\s*$")
_NS_IDENT_RE = re.compile(r"\b((?:PhysProof|TauCeti|Mathlib)(?:\.[A-Za-z_][A-Za-z0-9_']*)*)\b")
_OPEN_NS_RE = re.compile(r"\b(?:open|namespace)\s+([A-Za-z_][A-Za-z0-9_.']*)")

_FORBIDDEN_HIT_PROOF_KEYS: frozenset[str] = frozenset(
    {
        "proof_body",
        "proof_code",
        "proof_hint",
        "proof_hints",
        "tactic_hints",
        "solution",
        "original_proof",
        "reference_proof",
    }
)

FORBIDDEN_EXAM_TOKENS: tuple[tuple[str, re.Pattern[str]], ...] = FORBIDDEN_TACTIC_PATTERNS + (
    ("trustedArith", re.compile(r"\btrustedArith\b")),
    ("debug.skipKernelTC", re.compile(r"\bdebug\.skipKernelTC\b")),
    ("partial", re.compile(r"\bpartial\b")),
)

_ABSTENTION_ALLOWED_DICT_KEYS: frozenset[str] = frozenset(
    {
        "finder_name",
        "min_top1_score",
        "min_top1_top2_margin",
        "allow_custom_physproof_tauceti",
        "max_scalar_params",
        "extra_scalar_params",
    }
)


# ---------------------------------------------------------------------------
# Fail-Closed Exceptions
# ---------------------------------------------------------------------------
class TeachExamError(ValueError):
    """Base fail-closed error for Round 8 TEACH exam, freeze, and generation harness."""


class AbstentionGateError(TeachExamError):
    """Raised on >2-DoF abstention configs, non-finite thresholds, or oversized grids."""


class FreezeManifestError(TeachExamError):
    """Raised when the C5 pre-evaluation freeze manifest fails any lock or invariant."""


class BlindingViolationError(TeachExamError):
    """Raised when an exam attempt violates tool-blinding or proof-stripping rules."""


class GoalVerificationError(TeachExamError):
    """Raised on malformed Lean verification targets or Lean environment errors."""


class GenerationSplitError(TeachExamError):
    """Raised on exam/T3 contamination, insufficient reservoir, or generation mismatch."""


class CandidateIndexMismatchError(TeachExamError):
    """Raised when T3 evaluation does not use the identical frozen pre-G1 candidate index."""


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------
def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(obj)).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_HEX_RE.match(value.strip().lower()))


def _normalize_sha256(value: Any, *, field_name: str, exc_cls: type[Exception] = TeachExamError) -> str:
    if not isinstance(value, str):
        raise exc_cls(f"{field_name}: expected 64-hex SHA-256 string, got {type(value).__name__}.")
    cleaned = value.strip().lower()
    if not _SHA256_HEX_RE.match(cleaned):
        raise exc_cls(f"{field_name}: invalid 64-hex SHA-256 digest {value!r}.")
    return cleaned


def assert_strict_neon_xhigh(model_id: str, *, context: str = "r8_teach_exam") -> dict[str, Any]:
    """Fail-closed prover-model check enforcing canonical `Gemini Neon (XHigh)` under `standard` scope."""
    spec = assert_physproof_model_allowed(model_id, run_scope="standard")
    if spec.canonical_id != REQUIRED_PROVER_MODEL:
        raise ModelPolicyViolationError(
            f"{context}: requires exact canonical prover model {REQUIRED_PROVER_MODEL!r} "
            f"(got {spec.canonical_id!r}).",
            reason_code="r8_teach_requires_neon_xhigh",
            model_id=str(model_id),
        )
    return spec.to_dict()


# ---------------------------------------------------------------------------
# 1. Low-DoF AbstentionGate (<= 2 scalar parameters — C3, PLAN.md §3.2)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AbstentionGateConfig:
    """Low-DoF (`<= 2` scalar tunable parameter) abstention gate configuration."""

    finder_name: str
    min_top1_score: float = 0.0
    min_top1_top2_margin: float = 0.0
    allow_custom_physproof_tauceti: bool = True
    max_scalar_params: int = MAX_ABSTENTION_SCALAR_PARAMS
    extra_scalar_params: Mapping[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "finder_name": str(self.finder_name),
            "min_top1_score": float(self.min_top1_score),
            "min_top1_top2_margin": float(self.min_top1_top2_margin),
            "allow_custom_physproof_tauceti": bool(self.allow_custom_physproof_tauceti),
            "max_scalar_params": int(self.max_scalar_params),
        }
        if self.extra_scalar_params:
            payload["extra_scalar_params"] = {
                str(k): float(v) for k, v in sorted(self.extra_scalar_params.items())
            }
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AbstentionGateConfig":
        if not isinstance(data, Mapping):
            raise AbstentionGateError(f"AbstentionGateConfig expects a mapping, got {type(data).__name__}.")
        extra_map: dict[str, float] = {}
        raw_extra = data.get("extra_scalar_params")
        if isinstance(raw_extra, Mapping):
            for k, v in raw_extra.items():
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise AbstentionGateError(f"extra_scalar_params[{k!r}] must be numeric.")
                extra_map[str(k)] = float(v)
        elif raw_extra is not None:
            raise AbstentionGateError("extra_scalar_params must be a mapping when provided.")
        for k, v in data.items():
            if k not in _ABSTENTION_ALLOWED_DICT_KEYS:
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    extra_map[str(k)] = float(v)
                else:
                    raise AbstentionGateError(f"Unexpected AbstentionGateConfig key {k!r}.")
        cfg = cls(
            finder_name=str(data.get("finder_name", "")),
            min_top1_score=data.get("min_top1_score", 0.0),  # type: ignore[arg-type]
            min_top1_top2_margin=data.get("min_top1_top2_margin", 0.0),  # type: ignore[arg-type]
            allow_custom_physproof_tauceti=data.get("allow_custom_physproof_tauceti", True),  # type: ignore[arg-type]
            max_scalar_params=data.get("max_scalar_params", MAX_ABSTENTION_SCALAR_PARAMS),  # type: ignore[arg-type]
            extra_scalar_params=extra_map,
        )
        assert_low_dof_abstention_gate(cfg)
        return cfg


def assert_low_dof_abstention_gate(
    cfg: AbstentionGateConfig | Mapping[str, Any],
    *,
    context: str = "abstention_gate",
) -> dict[str, Any]:
    """Fail-closed low-DoF guard rejecting `> 2` scalar tunable params or non-finite thresholds."""
    if isinstance(cfg, Mapping):
        raw_extra = cfg.get("extra_scalar_params") or {}
        if not isinstance(raw_extra, Mapping):
            raise AbstentionGateError(f"{context}: extra_scalar_params must be a mapping.")
        extra_keys = set(str(k) for k in raw_extra.keys())
        for k in cfg.keys():
            if k not in _ABSTENTION_ALLOWED_DICT_KEYS:
                extra_keys.add(str(k))
        finder_name = cfg.get("finder_name")
        min_top1 = cfg.get("min_top1_score")
        min_margin = cfg.get("min_top1_top2_margin")
        allow_custom = cfg.get("allow_custom_physproof_tauceti", True)
        max_params = cfg.get("max_scalar_params", MAX_ABSTENTION_SCALAR_PARAMS)
    elif isinstance(cfg, AbstentionGateConfig):
        extra_keys = set(str(k) for k in (cfg.extra_scalar_params or {}).keys())
        finder_name = cfg.finder_name
        min_top1 = cfg.min_top1_score
        min_margin = cfg.min_top1_top2_margin
        allow_custom = cfg.allow_custom_physproof_tauceti
        max_params = cfg.max_scalar_params
    else:
        raise AbstentionGateError(
            f"{context}: expected AbstentionGateConfig or Mapping, got {type(cfg).__name__}."
        )

    if not isinstance(finder_name, str) or not finder_name.strip():
        raise AbstentionGateError(f"{context}: finder_name must be a non-empty string.")
    if not isinstance(allow_custom, bool):
        raise AbstentionGateError(
            f"{context}: allow_custom_physproof_tauceti must be a bool (got {allow_custom!r})."
        )
    if (
        isinstance(max_params, bool)
        or not isinstance(max_params, int)
        or max_params < 1
        or max_params > MAX_ABSTENTION_SCALAR_PARAMS
    ):
        raise AbstentionGateError(
            f"{context}: max_scalar_params must be in 1..{MAX_ABSTENTION_SCALAR_PARAMS} "
            f"(got {max_params!r})."
        )

    total_scalar_params = 2 + len(extra_keys)
    if total_scalar_params > max_params or total_scalar_params > MAX_ABSTENTION_SCALAR_PARAMS:
        raise AbstentionGateError(
            f"{context}: low-DoF violation: {total_scalar_params} scalar params exceed "
            f"cap {min(max_params, MAX_ABSTENTION_SCALAR_PARAMS)} (extra={sorted(extra_keys)})."
        )

    if isinstance(min_top1, bool) or not isinstance(min_top1, (int, float)) or not math.isfinite(float(min_top1)):
        raise AbstentionGateError(
            f"{context}: min_top1_score must be a finite float (got {min_top1!r})."
        )
    if (
        isinstance(min_margin, bool)
        or not isinstance(min_margin, (int, float))
        or not math.isfinite(float(min_margin))
        or float(min_margin) < 0.0
    ):
        raise AbstentionGateError(
            f"{context}: min_top1_top2_margin must be a finite non-negative float (got {min_margin!r})."
        )

    return {
        "ok": True,
        "finder_name": finder_name.strip(),
        "scalar_param_count": total_scalar_params,
        "max_scalar_params": max_params,
        "min_top1_score": float(min_top1),
        "min_top1_top2_margin": float(min_margin),
        "allow_custom_physproof_tauceti": allow_custom,
    }


def compute_abstention_config_sha256(
    cfg_or_bundle: AbstentionGateConfig | Mapping[str, Any],
) -> str:
    """Deterministic canonical SHA-256 over a single `AbstentionGateConfig` or multi-arm bundle."""
    if isinstance(cfg_or_bundle, AbstentionGateConfig):
        assert_low_dof_abstention_gate(cfg_or_bundle)
        canonical = cfg_or_bundle.to_dict()
    elif isinstance(cfg_or_bundle, Mapping):
        if "finder_name" in cfg_or_bundle:
            cfg = AbstentionGateConfig.from_dict(cfg_or_bundle)
            canonical = cfg.to_dict()
        else:
            if not cfg_or_bundle:
                raise AbstentionGateError("Abstention config bundle must be non-empty.")
            canonical = {}
            for arm_key in sorted(cfg_or_bundle.keys()):
                entry = cfg_or_bundle[arm_key]
                if isinstance(entry, AbstentionGateConfig):
                    assert_low_dof_abstention_gate(entry, context=f"abstention_bundle:{arm_key}")
                    canonical[str(arm_key)] = entry.to_dict()
                elif isinstance(entry, Mapping):
                    sub = entry.get("config", entry)
                    if not isinstance(sub, Mapping):
                        raise AbstentionGateError(f"abstention_bundle[{arm_key!r}] is not a mapping.")
                    canonical[str(arm_key)] = AbstentionGateConfig.from_dict(sub).to_dict()
                else:
                    raise AbstentionGateError(
                        f"abstention_bundle[{arm_key!r}] unsupported type {type(entry).__name__}."
                    )
    else:
        raise AbstentionGateError(
            f"Unsupported type for compute_abstention_config_sha256: {type(cfg_or_bundle).__name__}."
        )
    return _sha256_canonical(canonical)


def detect_goal_namespaces(
    goal: GoalRecord | Mapping[str, Any] | str,
    *,
    known_domain_constants: Iterable[str] = (),
) -> dict[str, Any]:
    """Recognize `PhysProof`, `TauCeti`, and `Mathlib` namespaces from a goal record or Lean code."""
    known_dom = {str(c).strip() for c in known_domain_constants if str(c).strip()}
    physproof_syms: set[str] = set()
    tauceti_syms: set[str] = set()
    mathlib_syms: set[str] = set()

    def _classify_symbol(sym: str) -> None:
        s = str(sym or "").strip()
        if not s:
            return
        if s == "PhysProof" or s.startswith("PhysProof."):
            physproof_syms.add(s)
        elif s == "TauCeti" or s.startswith("TauCeti."):
            tauceti_syms.add(s)
        elif s == "Mathlib" or s.startswith("Mathlib."):
            mathlib_syms.add(s)
        elif s in known_dom:
            if s.lower().startswith("tauceti"):
                tauceti_syms.add(s)
            else:
                physproof_syms.add(s)

    def _scan_text(text: str) -> None:
        if not text:
            return
        cleaned = strip_lean_comments(text)
        for m in _NS_IDENT_RE.finditer(cleaned):
            _classify_symbol(m.group(1))
        for m in _OPEN_NS_RE.finditer(cleaned):
            _classify_symbol(m.group(1))
        for line in cleaned.splitlines():
            m_imp = _IMPORT_LINE_RE.match(line.strip())
            if m_imp:
                _classify_symbol(m_imp.group(1))

    if isinstance(goal, str):
        _scan_text(goal)
    elif isinstance(goal, GoalRecord):
        _classify_symbol(goal.source_module)
        _classify_symbol(goal.full_name)
        for imp in goal.imports:
            _classify_symbol(imp)
        for c in goal.constants:
            _classify_symbol(c)
        if goal.expr_graph is not None:
            for c in extract_graph_constants(goal.expr_graph):
                _classify_symbol(c)
        _scan_text(goal.statement)
    elif isinstance(goal, Mapping):
        for key in ("source_module", "module", "full_name", "name"):
            val = goal.get(key)
            if isinstance(val, str):
                _classify_symbol(val)
        for key in ("imports", "module_imports", "constants", "goal_constants", "context_lines"):
            raw_seq = goal.get(key) or ()
            if isinstance(raw_seq, (list, tuple, set, frozenset)):
                for item in raw_seq:
                    if isinstance(item, str):
                        _classify_symbol(item)
                        _scan_text(item)
        for gkey in ("type_graph", "expr_graph", "expr"):
            graph = goal.get(gkey)
            if isinstance(graph, Mapping):
                for c in extract_graph_constants(graph):
                    _classify_symbol(c)
        for skey in ("statement", "statement_code", "goal_code", "goal_state", "type"):
            sval = goal.get(skey)
            if isinstance(sval, str):
                _scan_text(sval)
    else:
        for attr in ("source_module", "full_name", "statement_code", "statement"):
            val = getattr(goal, attr, None)
            if isinstance(val, str):
                _classify_symbol(val)
                _scan_text(val)
        for attr in ("imports", "context_lines", "constants"):
            seq = getattr(goal, attr, None)
            if isinstance(seq, (list, tuple, set, frozenset)):
                for item in seq:
                    if isinstance(item, str):
                        _classify_symbol(item)
                        _scan_text(item)

    namespaces: list[str] = []
    if physproof_syms:
        namespaces.append("PhysProof")
    if tauceti_syms:
        namespaces.append("TauCeti")
    if mathlib_syms:
        namespaces.append("Mathlib")
    return {
        "namespaces": sorted(namespaces),
        "has_physproof": bool(physproof_syms),
        "has_tauceti": bool(tauceti_syms),
        "has_mathlib": bool(mathlib_syms),
        "has_custom_domain": bool(physproof_syms or tauceti_syms),
        "physproof_symbols": sorted(physproof_syms),
        "tauceti_symbols": sorted(tauceti_syms),
        "mathlib_symbols": sorted(mathlib_syms),
    }


def _extract_hit_scores(hits: Sequence[Any]) -> list[tuple[str, float]]:
    parsed: list[tuple[str, float]] = []
    for idx, item in enumerate(hits):
        if isinstance(item, Mapping):
            name = str(item.get("name") or item.get("decl_name") or f"hit_{idx}").strip()
            raw_score = item.get("score")
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            name = str(item[0]).strip()
            raw_score = item[1]
        else:
            raise AbstentionGateError(
                f"Unsupported hit item at index {idx}: expected (name, score) or mapping."
            )
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            raise AbstentionGateError(f"Hit score at index {idx} must be numeric (got {raw_score!r}).")
        parsed.append((name, float(raw_score)))
    return parsed


def should_abstain(
    hits: Sequence[Any],
    goal: GoalRecord | Mapping[str, Any] | str,
    cfg: AbstentionGateConfig | Mapping[str, Any],
    *,
    known_domain_constants: Iterable[str] = (),
) -> tuple[bool, str]:
    """Decide whether to abstain (`[]`) using at most 2 scalar thresholds (C3).

    Abstains if:
      - `hits` is empty,
      - any top score is non-finite,
      - `not cfg.allow_custom_physproof_tauceti` on a `PhysProof`/`TauCeti` goal,
      - `top1_score < cfg.min_top1_score`, OR
      - `len(hits) >= 2` and `(top1_score - top2_score) < cfg.min_top1_top2_margin`.
    """
    norm = assert_low_dof_abstention_gate(cfg)
    min_top1 = float(norm["min_top1_score"])
    min_margin = float(norm["min_top1_top2_margin"])
    allow_custom = bool(norm["allow_custom_physproof_tauceti"])

    if not hits:
        return True, "empty_hits"

    parsed = _extract_hit_scores(hits)
    top1_score = parsed[0][1]
    if not math.isfinite(top1_score):
        return True, "non_finite_top1_score"

    ns_info = detect_goal_namespaces(goal, known_domain_constants=known_domain_constants)
    if (not allow_custom) and ns_info["has_custom_domain"]:
        return True, "custom_physproof_tauceti_disallowed"

    if top1_score < min_top1:
        return True, f"low_top1_score:{top1_score:.6g}<{min_top1:.6g}"

    if len(parsed) >= 2:
        top2_score = parsed[1][1]
        if not math.isfinite(top2_score):
            return True, "non_finite_top2_score"
        margin = top1_score - top2_score
        if margin < min_margin:
            return True, f"low_top1_top2_margin:{margin:.6g}<{min_margin:.6g}"

    if ns_info["has_physproof"] and ns_info["has_tauceti"]:
        return False, "pass_physproof_and_tauceti"
    if ns_info["has_physproof"]:
        return False, "pass_physproof"
    if ns_info["has_tauceti"]:
        return False, "pass_tauceti"
    if ns_info["has_mathlib"]:
        return False, "pass_mathlib"
    return False, "pass_general"


class LowDofAbstentionGate:
    """Uniform wrapper around any finder enforcing the `<= 2`-parameter `AbstentionGateConfig`."""

    def __init__(
        self,
        finder: Any,
        config: AbstentionGateConfig | Mapping[str, Any],
        *,
        known_domain_constants: Iterable[str] = (),
    ) -> None:
        self.finder = finder
        self.config = (
            config
            if isinstance(config, AbstentionGateConfig)
            else AbstentionGateConfig.from_dict(config)
        )
        assert_low_dof_abstention_gate(self.config)
        self.known_domain_constants = frozenset(known_domain_constants)
        self.name = f"{self.config.finder_name}_gated"

    def apply(
        self,
        hits: Sequence[Any],
        goal: GoalRecord | Mapping[str, Any] | str,
    ) -> tuple[list[Any], bool, str]:
        abstain, reason = should_abstain(
            hits,
            goal,
            self.config,
            known_domain_constants=self.known_domain_constants,
        )
        if abstain:
            return [], True, reason
        return list(hits), False, reason

    def rank(
        self,
        goal: GoalRecord | Mapping[str, Any],
        k: int = 10,
        *,
        allowed_candidates: Iterable[str] | None = None,
    ) -> list[tuple[str, float]]:
        raw = _invoke_finder(self.finder, goal, k=max(int(k), 2), allowed_candidates=allowed_candidates)
        kept, abstain, _reason = self.apply(raw, goal)
        if abstain:
            return []
        return list(kept[:k])


def _invoke_finder(
    finder: Any,
    goal: GoalRecord,
    *,
    k: int = 10,
    allowed_candidates: Iterable[str] | None = None,
) -> list[tuple[str, float]]:
    if hasattr(finder, "rank"):
        rank_fn = finder.rank
        if allowed_candidates is not None:
            try:
                sig = inspect.signature(rank_fn)
                if "allowed_candidates" in sig.parameters:
                    return list(rank_fn(goal, k=k, allowed_candidates=allowed_candidates))
            except (TypeError, ValueError):
                pass
        return list(rank_fn(goal, k=k))
    if callable(finder):
        return list(finder(goal, k))
    raise AbstentionGateError(f"Finder {type(finder).__name__} must define `.rank(goal, k=...)` or be callable.")


def _empirical_quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if q <= 0.0:
        return float(sorted_vals[0])
    if q >= 1.0:
        return float(sorted_vals[-1])
    pos = float(q) * float(len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - float(lo)
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def calibrate_abstention_gate_on_practice(
    finder: Any,
    practice_goals: Sequence[GoalRecord | Mapping[str, Any]],
    candidate_index: Sequence[PremiseRecord | Mapping[str, Any]] | None = None,
    *,
    score_quantiles: Sequence[float] = (0.0, 0.15, 0.30, 0.45, 0.60),
    margin_quantiles: Sequence[float] = (0.0, 0.10, 0.25, 0.40),
    utility_hit_gain: float = 1.0,
    utility_noise_cost: float = 0.35,
    k: int = 10,
    finder_name: str | None = None,
    forbidden_goal_ids: Iterable[str] | None = None,
    tactic_meta_constants: Iterable[str] | None = None,
    allow_custom_physproof_tauceti: bool = True,
) -> dict[str, Any]:
    """Calibrate the low-DoF (`<= 2`-param) abstention gate strictly on `practice` goals (C3).

    Hard-capped at `MAX_CALIBRATION_GRID_SIZE = 36` combinations (preventing high-DoF sweeps
    over `n = 40` practice goals) and works identically for both `neural_gated` and
    `two_step_gated`.
    """
    split_sha = assert_no_test_split_leakage(
        practice_goals,
        forbidden_goal_ids=forbidden_goal_ids,
        context="calibrate_abstention_gate_on_practice",
    )
    if not score_quantiles or not margin_quantiles:
        raise AbstentionGateError("score_quantiles and margin_quantiles must both be non-empty.")

    grid_size = len(score_quantiles) * len(margin_quantiles)
    if grid_size > MAX_CALIBRATION_GRID_SIZE:
        raise AbstentionGateError(
            f"Calibration grid size {grid_size} exceeds MAX_CALIBRATION_GRID_SIZE={MAX_CALIBRATION_GRID_SIZE} "
            f"(high-DoF grid sweeps over practice_40 are forbidden)."
        )

    for label, qs in (("score_quantiles", score_quantiles), ("margin_quantiles", margin_quantiles)):
        for q in qs:
            if isinstance(q, bool) or not isinstance(q, (int, float)) or not (0.0 <= float(q) <= 1.0):
                raise AbstentionGateError(f"{label} entries must lie in [0.0, 1.0] (got {q!r}).")

    if (
        isinstance(utility_hit_gain, bool)
        or not isinstance(utility_hit_gain, (int, float))
        or not math.isfinite(float(utility_hit_gain))
        or float(utility_hit_gain) <= 0.0
    ):
        raise AbstentionGateError(f"utility_hit_gain must be finite and > 0 (got {utility_hit_gain!r}).")
    if (
        isinstance(utility_noise_cost, bool)
        or not isinstance(utility_noise_cost, (int, float))
        or not math.isfinite(float(utility_noise_cost))
        or float(utility_noise_cost) < 0.0
    ):
        raise AbstentionGateError(f"utility_noise_cost must be finite and >= 0 (got {utility_noise_cost!r}).")

    resolved_name = (
        str(finder_name).strip()
        if finder_name
        else str(getattr(finder, "name", type(finder).__name__)).strip()
    )
    if not resolved_name:
        resolved_name = "finder"

    allowed_from_index: list[str] | None = None
    if candidate_index is not None:
        allowed_from_index = []
        seen_cands: set[str] = set()
        for raw_c in candidate_index:
            rec = coerce_premise_record(raw_c)
            if rec.module and _is_forbidden_module(rec.module):
                continue
            if rec.name and rec.name not in seen_cands:
                seen_cands.add(rec.name)
                allowed_from_index.append(rec.name)

    tm_set: frozenset[str] = frozenset(
        str(c).strip() for c in (tactic_meta_constants or ()) if str(c).strip()
    )
    if hasattr(finder, "tactic_meta_constants"):
        tm_set = tm_set | frozenset(getattr(finder, "tactic_meta_constants", ()))

    goals = [coerce_goal_record(g) for g in practice_goals]
    rows: list[dict[str, Any]] = []
    top1_scores: list[float] = []
    margins: list[float] = []

    for g in goals:
        if g.allowed_candidates is not None and allowed_from_index is not None:
            idx_set = set(allowed_from_index)
            goal_allowed: Iterable[str] | None = [c for c in g.allowed_candidates if c in idx_set]
        elif g.allowed_candidates is not None:
            goal_allowed = g.allowed_candidates
        else:
            goal_allowed = allowed_from_index

        hits = _invoke_finder(finder, g, k=max(int(k), 2), allowed_candidates=goal_allowed)
        parsed = _extract_hit_scores(hits)
        if parsed and math.isfinite(parsed[0][1]):
            top1_scores.append(parsed[0][1])
            if len(parsed) >= 2 and math.isfinite(parsed[1][1]):
                margins.append(max(0.0, parsed[0][1] - parsed[1][1]))

        filtered_gold, _dropped = filter_tactic_meta_premises(
            g.gold_premises,
            tactic_meta_constants=tm_set,
        )
        if filtered_gold and not g.has_sorry:
            rec = recall_at_k(parsed[:k], filtered_gold, k=k)
            util_if_shown = float(utility_hit_gain) * rec - float(utility_noise_cost) * (1.0 - rec)
            scorable = True
        else:
            rec = 0.0
            util_if_shown = 0.0
            scorable = False

        ns_info = detect_goal_namespaces(g)
        rows.append(
            {
                "goal": g,
                "hits": parsed,
                "recall": rec,
                "util_if_shown": util_if_shown,
                "scorable": scorable,
                "has_custom_domain": bool(ns_info["has_custom_domain"]),
            }
        )

    sorted_scores = sorted(top1_scores)
    sorted_margins = sorted(margins)
    cand_score_thresholds = [
        _empirical_quantile(sorted_scores, float(q)) for q in score_quantiles
    ]
    cand_margin_thresholds = [
        0.0 if float(q) <= 0.0 else max(0.0, _empirical_quantile(sorted_margins, float(q)))
        for q in margin_quantiles
    ]

    grid_pairs: list[tuple[float, float]] = [
        (round(s_thr, 8), round(m_thr, 8))
        for s_thr in cand_score_thresholds
        for m_thr in cand_margin_thresholds
    ]

    def _select_best(indices: Sequence[int]) -> tuple[tuple[float, float], float, int]:
        best_pair = grid_pairs[0]
        best_util = float("-inf")
        best_shown = len(indices) + 1
        for s_thr, m_thr in grid_pairs:
            cfg_try = AbstentionGateConfig(
                finder_name=resolved_name,
                min_top1_score=s_thr,
                min_top1_top2_margin=m_thr,
                allow_custom_physproof_tauceti=allow_custom_physproof_tauceti,
                max_scalar_params=MAX_ABSTENTION_SCALAR_PARAMS,
            )
            tot_u = 0.0
            shown = 0
            for idx in indices:
                r = rows[idx]
                abstain, _reason = should_abstain(r["hits"], r["goal"], cfg_try)
                if not abstain:
                    tot_u += float(r["util_if_shown"])
                    shown += 1
            if (tot_u > best_util + 1e-12) or (
                abs(tot_u - best_util) <= 1e-12 and shown < best_shown
            ):
                best_util = tot_u
                best_shown = shown
                best_pair = (s_thr, m_thr)
        return best_pair, best_util, best_shown

    all_indices = list(range(len(rows)))
    best_pair, best_util, _best_shown = _select_best(all_indices)

    # Leave-one-out CV utility on practice split
    loocv_util = 0.0
    if len(rows) >= 2:
        for held in range(len(rows)):
            fold_pair, _, _ = _select_best([i for i in range(len(rows)) if i != held])
            fold_cfg = AbstentionGateConfig(
                finder_name=resolved_name,
                min_top1_score=fold_pair[0],
                min_top1_top2_margin=fold_pair[1],
                allow_custom_physproof_tauceti=allow_custom_physproof_tauceti,
                max_scalar_params=MAX_ABSTENTION_SCALAR_PARAMS,
            )
            r_held = rows[held]
            abstain_h, _ = should_abstain(r_held["hits"], r_held["goal"], fold_cfg)
            if not abstain_h:
                loocv_util += float(r_held["util_if_shown"])
    else:
        loocv_util = best_util

    best_cfg = AbstentionGateConfig(
        finder_name=resolved_name,
        min_top1_score=best_pair[0],
        min_top1_top2_margin=best_pair[1],
        allow_custom_physproof_tauceti=allow_custom_physproof_tauceti,
        max_scalar_params=MAX_ABSTENTION_SCALAR_PARAMS,
    )
    assert_low_dof_abstention_gate(best_cfg, context="calibrate_abstention_gate_on_practice")
    cfg_sha = compute_abstention_config_sha256(best_cfg)

    abstained_count = 0
    shown_count = 0
    recalls_all: list[float] = []
    recalls_shown: list[float] = []
    recalls_ungated: list[float] = []
    custom_total = 0
    custom_abstained = 0
    other_total = 0
    other_abstained = 0
    always_show_util = 0.0

    for r in rows:
        if r["hits"]:
            always_show_util += float(r["util_if_shown"])
        abstain, _reason = should_abstain(r["hits"], r["goal"], best_cfg)
        if abstain:
            abstained_count += 1
        else:
            shown_count += 1
        if r["has_custom_domain"]:
            custom_total += 1
            if abstain:
                custom_abstained += 1
        else:
            other_total += 1
            if abstain:
                other_abstained += 1
        if r["scorable"]:
            recalls_ungated.append(float(r["recall"]))
            if abstain:
                recalls_all.append(0.0)
            else:
                recalls_all.append(float(r["recall"]))
                recalls_shown.append(float(r["recall"]))

    n_goals = len(rows)
    result: dict[str, Any] = {
        "schema": SCHEMA_R8_TEACH_EXAM,
        "epistemic_label": EPISTEMIC_LABEL,
        "kernel_authority": KERNEL_AUTHORITY,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "finder_name": resolved_name,
        "config": best_cfg.to_dict(),
        "config_sha256": cfg_sha,
        "practice_split_sha256": split_sha,
        "n_practice_goals": n_goals,
        "grid_size": grid_size,
        "max_calibration_grid_size": MAX_CALIBRATION_GRID_SIZE,
        "utility_hit_gain": float(utility_hit_gain),
        "utility_noise_cost": float(utility_noise_cost),
        "practice_abstain_rate": round(abstained_count / float(n_goals), 6) if n_goals else 0.0,
        "practice_abstained_count": abstained_count,
        "practice_shown_count": shown_count,
        "practice_utility": round(best_util, 6),
        "always_show_utility": round(always_show_util, 6),
        "loocv_utility": round(loocv_util, 6),
        "practice_recall_all": round(sum(recalls_all) / float(len(recalls_all)), 6) if recalls_all else 0.0,
        "practice_recall_when_shown": (
            round(sum(recalls_shown) / float(len(recalls_shown)), 6) if recalls_shown else 0.0
        ),
        "practice_recall_ungated": (
            round(sum(recalls_ungated) / float(len(recalls_ungated)), 6) if recalls_ungated else 0.0
        ),
        "domain_breakdown": {
            "physproof_tauceti_goals": custom_total,
            "physproof_tauceti_abstained": custom_abstained,
            "physproof_tauceti_abstain_rate": (
                round(custom_abstained / float(custom_total), 6) if custom_total else 0.0
            ),
            "mathlib_or_general_goals": other_total,
            "mathlib_or_general_abstained": other_abstained,
            "mathlib_or_general_abstain_rate": (
                round(other_abstained / float(other_total), 6) if other_total else 0.0
            ),
        },
    }
    assert_zero_pii(json.dumps(result, sort_keys=True), context="calibrate_abstention_gate_on_practice")
    return result


# ---------------------------------------------------------------------------
# 2. Pre-Evaluation Freeze Manifest (C5, PLAN.md §4.2)
# ---------------------------------------------------------------------------
REQUIRED_FREEZE_HASH_FIELDS: tuple[str, ...] = (
    "primary_checkpoint_sha256",
    "abstention_thresholds_sha256",
    "vocab_sha256",
    "ubiquitous_filter_sha256",
    "tactic_meta_constants_sha256",
    "practice_40_goals_sha256",
    "sealed_exam_120_goals_sha256",
)


def _coerce_abstention_entry(raw: AbstentionGateConfig | Mapping[str, Any], *, label: str) -> dict[str, Any]:
    if isinstance(raw, AbstentionGateConfig):
        assert_low_dof_abstention_gate(raw, context=label)
        return raw.to_dict()
    if isinstance(raw, Mapping):
        inner = raw.get("config", raw)
        if not isinstance(inner, Mapping):
            raise FreezeManifestError(f"{label}: expected config mapping.")
        return AbstentionGateConfig.from_dict(inner).to_dict()
    raise FreezeManifestError(f"{label}: unsupported abstention config type {type(raw).__name__}.")


def build_teach_freeze_manifest(
    *,
    primary_model_arch: str,
    primary_seed_or_ensemble: int | str | Mapping[str, Any],
    primary_checkpoint_sha256: str,
    neural_abstention_config: AbstentionGateConfig | Mapping[str, Any],
    two_step_abstention_config: AbstentionGateConfig | Mapping[str, Any],
    vocab_sha256: str,
    ubiquitous_filter_sha256: str,
    tactic_meta_constants_sha256: str,
    practice_40_goals_sha256: str,
    sealed_exam_120_goals_sha256: str,
    prover_model: str = REQUIRED_PROVER_MODEL,
    corpus_snapshot_commit: str = SNAPSHOT_COMMIT,
    locked_files: Mapping[str, str] | None = None,
    created_utc: str | None = None,
) -> dict[str, Any]:
    """Build and self-verify a canonical zero-PII C5 pre-evaluation freeze manifest."""
    arch = str(primary_model_arch or "").strip().lower()
    if arch not in SUPPORTED_PRIMARY_ARCHS:
        raise FreezeManifestError(
            f"Unsupported primary_model_arch={primary_model_arch!r}; expected one of {SUPPORTED_PRIMARY_ARCHS}."
        )

    model_spec = assert_strict_neon_xhigh(prover_model, context="build_teach_freeze_manifest")

    abst_bundle = {
        "neural_gated": _coerce_abstention_entry(neural_abstention_config, label="neural_gated"),
        "two_step_gated": _coerce_abstention_entry(two_step_abstention_config, label="two_step_gated"),
    }
    abst_sha = compute_abstention_config_sha256(abst_bundle)

    clean_locked_files: dict[str, str] = {}
    if locked_files:
        for k, rel_p in sorted(locked_files.items()):
            rel_s = str(rel_p).replace("\\", "/").strip()
            if not rel_s or rel_s.startswith("/") or ".." in Path(rel_s).parts:
                raise FreezeManifestError(
                    f"locked_files[{k!r}] must be a safe relative repo path (got {rel_p!r})."
                )
            clean_locked_files[str(k)] = rel_s

    manifest_core: dict[str, Any] = {
        "schema": SCHEMA_TEACH_FREEZE_MANIFEST,
        "created_utc": created_utc or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "corpus_snapshot_commit": str(corpus_snapshot_commit).strip().lower(),
        "primary_model_arch": arch,
        "primary_seed_or_ensemble": primary_seed_or_ensemble,
        "primary_checkpoint_sha256": _normalize_sha256(
            primary_checkpoint_sha256, field_name="primary_checkpoint_sha256", exc_cls=FreezeManifestError
        ),
        "abstention_thresholds_sha256": abst_sha,
        "abstention_configs": abst_bundle,
        "vocab_sha256": _normalize_sha256(
            vocab_sha256, field_name="vocab_sha256", exc_cls=FreezeManifestError
        ),
        "ubiquitous_filter_sha256": _normalize_sha256(
            ubiquitous_filter_sha256, field_name="ubiquitous_filter_sha256", exc_cls=FreezeManifestError
        ),
        "tactic_meta_constants_sha256": _normalize_sha256(
            tactic_meta_constants_sha256,
            field_name="tactic_meta_constants_sha256",
            exc_cls=FreezeManifestError,
        ),
        "practice_40_goals_sha256": _normalize_sha256(
            practice_40_goals_sha256, field_name="practice_40_goals_sha256", exc_cls=FreezeManifestError
        ),
        "sealed_exam_120_goals_sha256": _normalize_sha256(
            sealed_exam_120_goals_sha256,
            field_name="sealed_exam_120_goals_sha256",
            exc_cls=FreezeManifestError,
        ),
        "kernel_authority": KERNEL_AUTHORITY,
        "epistemic_label": EPISTEMIC_LABEL,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "prover_model": model_spec["canonical_id"],
        "exam_arms": list(EXAM_ARMS),
    }
    if clean_locked_files:
        manifest_core["locked_files"] = clean_locked_files

    manifest_sha = _sha256_canonical(manifest_core)
    manifest = dict(manifest_core)
    manifest["manifest_sha256"] = manifest_sha

    verify_teach_freeze_manifest(manifest, verify_files_on_disk=False)
    return manifest


def verify_teach_freeze_manifest(
    manifest: Mapping[str, Any],
    *,
    verify_files_on_disk: bool = True,
    file_paths: Mapping[str, Path | str] | None = None,
    base_dir: Path | None = None,
    enforce_plan_goal_locks: bool = False,
) -> dict[str, Any]:
    """Fail-closed verifier for the C5 pre-evaluation freeze manifest (Plan §4.2)."""
    if not isinstance(manifest, Mapping):
        raise FreezeManifestError("Freeze manifest must be a mapping.")

    if manifest.get("schema") != SCHEMA_TEACH_FREEZE_MANIFEST:
        raise FreezeManifestError(
            f"Unsupported freeze manifest schema {manifest.get('schema')!r} "
            f"(expected {SCHEMA_TEACH_FREEZE_MANIFEST!r})."
        )

    arch = str(manifest.get("primary_model_arch", "")).strip().lower()
    if arch not in SUPPORTED_PRIMARY_ARCHS:
        raise FreezeManifestError(
            f"Invalid primary_model_arch={manifest.get('primary_model_arch')!r}; "
            f"expected one of {SUPPORTED_PRIMARY_ARCHS}."
        )

    seed_spec = manifest.get("primary_seed_or_ensemble")
    if seed_spec is None or isinstance(seed_spec, bool) or (
        isinstance(seed_spec, (str, Mapping, list, tuple)) and len(seed_spec) == 0
    ):
        raise FreezeManifestError("primary_seed_or_ensemble must be non-empty.")

    # Epistemic & autonomous-RSI invariants
    ka = manifest.get("kernel_authority")
    ep_label = manifest.get("epistemic_label")
    auto_rsi = manifest.get("autonomous_rsi_default_enabled")
    if (
        isinstance(ka, bool)
        or ka != KERNEL_AUTHORITY
        or ep_label != EPISTEMIC_LABEL
        or auto_rsi is not False
    ):
        raise FreezeManifestError(
            f"Epistemic invariant violation in freeze manifest: kernel_authority={ka!r}, "
            f"epistemic_label={ep_label!r}, autonomous_rsi_default_enabled={auto_rsi!r}."
        )

    # Prover model constitutional policy check (`Gemini Neon (XHigh)` under `standard` scope)
    prover_model = manifest.get("prover_model")
    if not isinstance(prover_model, str) or not prover_model.strip():
        raise FreezeManifestError("Freeze manifest missing non-empty prover_model.")
    model_spec = assert_strict_neon_xhigh(prover_model, context="verify_teach_freeze_manifest")

    # Validate all required 64-hex SHA-256 digests
    normalized_hashes: dict[str, str] = {}
    for field_name in REQUIRED_FREEZE_HASH_FIELDS:
        normalized_hashes[field_name] = _normalize_sha256(
            manifest.get(field_name),
            field_name=field_name,
            exc_cls=FreezeManifestError,
        )

    if enforce_plan_goal_locks:
        if normalized_hashes["practice_40_goals_sha256"] != LOCKED_PRACTICE_40_GOALS_SHA256:
            raise FreezeManifestError(
                "practice_40_goals_sha256 does not match pre-registered PLAN.md §6.1 lock."
            )
        if normalized_hashes["sealed_exam_120_goals_sha256"] != LOCKED_SEALED_EXAM_120_GOALS_SHA256:
            raise FreezeManifestError(
                "sealed_exam_120_goals_sha256 does not match pre-registered PLAN.md §6.1 lock."
            )

    # Both `neural_gated` AND `two_step_gated` calibrated low-DoF configs MUST be locked!
    abst_configs = manifest.get("abstention_configs")
    if (
        not isinstance(abst_configs, Mapping)
        or "neural_gated" not in abst_configs
        or "two_step_gated" not in abst_configs
    ):
        raise FreezeManifestError(
            "Freeze manifest must include calibrated abstention_configs for BOTH "
            "`neural_gated` and `two_step_gated` (C3 control arm lock)."
        )
    for arm_key in sorted(abst_configs.keys()):
        assert_low_dof_abstention_gate(
            abst_configs[arm_key],
            context=f"freeze_manifest.abstention_configs.{arm_key}",
        )
    computed_abst_sha = compute_abstention_config_sha256(abst_configs)
    if computed_abst_sha != normalized_hashes["abstention_thresholds_sha256"]:
        raise FreezeManifestError(
            f"abstention_thresholds_sha256 mismatch: expected {normalized_hashes['abstention_thresholds_sha256']}, "
            f"computed {computed_abst_sha}."
        )

    # Self-integrity check on manifest_sha256 if present
    if "manifest_sha256" in manifest:
        expected_msha = _normalize_sha256(
            manifest.get("manifest_sha256"),
            field_name="manifest_sha256",
            exc_cls=FreezeManifestError,
        )
        core = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
        actual_msha = _sha256_canonical(core)
        if actual_msha != expected_msha:
            raise FreezeManifestError(
                f"manifest_sha256 mismatch: recorded {expected_msha}, computed {actual_msha}."
            )

    # Verify locked files on disk when requested
    verified_disk_files: list[str] = []
    if verify_files_on_disk:
        lock_key_to_hash_field = {
            "primary_checkpoint": "primary_checkpoint_sha256",
            "vocab": "vocab_sha256",
            "ubiquitous_filter": "ubiquitous_filter_sha256",
            "tactic_meta_constants": "tactic_meta_constants_sha256",
            "practice_40_goals": "practice_40_goals_sha256",
            "sealed_exam_120_goals": "sealed_exam_120_goals_sha256",
        }
        to_check: list[tuple[str, Path, str]] = []

        raw_locked_files = manifest.get("locked_files")
        if isinstance(raw_locked_files, Mapping):
            root = Path(base_dir) if base_dir is not None else Path.cwd()
            for lock_key, rel_str in sorted(raw_locked_files.items()):
                lk = str(lock_key)
                if lk not in lock_key_to_hash_field:
                    raise FreezeManifestError(f"Unknown locked_files key {lk!r}.")
                rel_s = str(rel_str).replace("\\", "/").strip()
                if not rel_s or rel_s.startswith("/") or ".." in Path(rel_s).parts:
                    raise FreezeManifestError(f"Unsafe locked_files path {rel_str!r} for {lk!r}.")
                to_check.append((lk, root / rel_s, normalized_hashes[lock_key_to_hash_field[lk]]))

        if file_paths is not None:
            for lock_key, raw_path in sorted(file_paths.items()):
                lk = str(lock_key)
                if lk not in lock_key_to_hash_field:
                    raise FreezeManifestError(f"Unknown file_paths lock key {lk!r}.")
                to_check.append((lk, Path(raw_path), normalized_hashes[lock_key_to_hash_field[lk]]))

        for lk, disk_path, expected_sha in to_check:
            if not disk_path.is_file():
                raise FreezeManifestError(
                    f"Locked file missing on disk for {lk!r}: {scrub_local_paths(str(disk_path))}."
                )
            actual_sha = _sha256_file(disk_path)
            if actual_sha != expected_sha:
                raise FreezeManifestError(
                    f"On-disk SHA-256 mismatch for {lk!r}: expected {expected_sha}, got {actual_sha}."
                )
            verified_disk_files.append(lk)

    assert_zero_pii(json.dumps(dict(manifest), sort_keys=True), context="verify_teach_freeze_manifest")
    return {
        "ok": True,
        "primary_model_arch": arch,
        "prover_model": model_spec["canonical_id"],
        "manifest_sha256": str(manifest.get("manifest_sha256") or _sha256_canonical(dict(manifest))),
        "abstention_thresholds_sha256": computed_abst_sha,
        "verified_disk_files": sorted(set(verified_disk_files)),
    }


# ---------------------------------------------------------------------------
# 3. 4-Arm Interleaved Blind Exam Primitives (TEACH-5, PLAN.md §4.3)
# ---------------------------------------------------------------------------
def build_interleaved_arm_schedule(
    goal_ids: Sequence[str],
    *,
    seed: int = 20270101,
) -> list[dict[str, Any]]:
    """Build deterministic per-goal shuffled 4-arm schedule (all 4 arms back-to-back per goal)."""
    if not goal_ids:
        raise TeachExamError("build_interleaved_arm_schedule requires at least one goal_id.")
    clean_ids: list[str] = []
    seen: set[str] = set()
    for idx, raw_gid in enumerate(goal_ids):
        gid = str(raw_gid or "").strip()
        if not gid:
            raise TeachExamError(f"Empty goal_id at index {idx}.")
        if gid in seen:
            raise TeachExamError(f"Duplicate goal_id {gid!r} in arm schedule.")
        seen.add(gid)
        clean_ids.append(gid)

    rng = random.Random(int(seed))
    schedule: list[dict[str, Any]] = []
    slot_idx = 0
    for g_idx, gid in enumerate(clean_ids):
        arms = list(EXAM_ARMS)
        rng.shuffle(arms)
        for arm_pos, arm in enumerate(arms):
            schedule.append(
                {
                    "slot_index": slot_idx,
                    "goal_index": g_idx,
                    "goal_id": gid,
                    "arm": arm,
                    "arm_order_in_goal": arm_pos,
                }
            )
            slot_idx += 1
    return schedule


def format_retrieval_packet(
    hits: Sequence[Any],
    *,
    max_k: int = 10,
    max_chars: int = 4500,
    premise_lookup: Mapping[str, PremiseRecord | Mapping[str, Any]] | None = None,
) -> str:
    """Format proof-stripped retrieval snippets identically across all search arms.

    Returns `""` when `hits` is empty (`no_search` or abstained goals) so token caps and
    blinding parity remain exact.
    """
    if isinstance(max_k, bool) or not isinstance(max_k, int) or max_k < 0:
        raise TeachExamError(f"max_k must be a non-negative int (got {max_k!r}).")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0:
        raise TeachExamError(f"max_chars must be a positive int (got {max_chars!r}).")
    if not hits or max_k == 0:
        return ""

    entries: list[str] = []
    for idx, raw_hit in enumerate(hits[:max_k], start=1):
        name = ""
        module = ""
        kind = "theorem"
        stmt = ""
        if isinstance(raw_hit, PremiseRecord):
            name = raw_hit.name
            module = raw_hit.module
            kind = raw_hit.kind
            stmt = raw_hit.statement
        elif isinstance(raw_hit, Mapping):
            leaked_keys = sorted(
                k for k in raw_hit.keys() if str(k) in _FORBIDDEN_HIT_PROOF_KEYS and raw_hit[k]
            )
            if leaked_keys:
                raise BlindingViolationError(
                    f"format_retrieval_packet: hit[{idx - 1}] carries forbidden proof key(s) {leaked_keys}."
                )
            name = str(raw_hit.get("name") or raw_hit.get("decl_name") or "").strip()
            module = str(raw_hit.get("module") or raw_hit.get("source_module") or "").strip()
            kind = str(raw_hit.get("kind") or "theorem").strip().lower()
            stmt = str(raw_hit.get("statement") or raw_hit.get("signature") or "").strip()
        elif isinstance(raw_hit, (tuple, list)) and len(raw_hit) >= 1:
            name = str(raw_hit[0]).strip()
            if premise_lookup is not None and name in premise_lookup:
                rec = coerce_premise_record(premise_lookup[name])
                module = rec.module
                kind = rec.kind
                stmt = rec.statement
        else:
            raise TeachExamError(f"Unsupported retrieval hit type at index {idx - 1}: {type(raw_hit).__name__}.")

        if not name:
            continue
        if not stmt and premise_lookup is not None and name in premise_lookup:
            rec = coerce_premise_record(premise_lookup[name])
            module = module or rec.module
            kind = rec.kind or kind
            stmt = rec.statement

        clean_stmt = _strip_proof_body_from_statement(stmt, kind) if stmt else name
        clean_stmt = " ".join(clean_stmt.split())
        if len(clean_stmt) > 360:
            clean_stmt = clean_stmt[:357].rstrip() + "..."
        mod_tag = f"[{module}] " if module else ""
        entries.append(f"{idx}. {mod_tag}{name} : {clean_stmt}" if clean_stmt != name else f"{idx}. {mod_tag}{name}")

    if not entries:
        return ""

    header = (
        f"[PREMISE_RETRIEVAL_PACKET count={len(entries)} proof_bodies_stripped=true]\n"
        "Candidate library declarations (signatures only; zero proof bodies):"
    )
    lines = [header]
    used_len = len(header)
    for line in entries:
        candidate_len = used_len + 1 + len(line)
        if candidate_len > max_chars:
            remaining = max_chars - used_len - 1
            if remaining >= 24:
                lines.append(line[: remaining - 3].rstrip() + "...")
            break
        lines.append(line)
        used_len = candidate_len

    packet = "\n".join(lines)
    if len(packet) > max_chars:
        packet = packet[: max_chars - 3].rstrip() + "..."
    assert_zero_pii(packet, context="format_retrieval_packet")
    return packet


def build_blind_prover_prompt(
    goal_code: str,
    retrieval_packet: str,
    *,
    round_idx: int,
    prior_error: str | None = None,
    goal_id: str | None = None,
    tier: str = "standard",
) -> str:
    """Build identical blind prover prompt wrapper across all 4 arms (only retrieval_packet differs)."""
    if not isinstance(goal_code, str) or not goal_code.strip():
        raise TeachExamError("build_blind_prover_prompt requires non-empty goal_code.")
    if isinstance(round_idx, bool) or not isinstance(round_idx, int) or round_idx < 1 or round_idx > MAX_EXAM_ROUNDS:
        raise TeachExamError(f"round_idx must be an integer in 1..{MAX_EXAM_ROUNDS} (got {round_idx!r}).")
    if tier not in ("standard", "zero_axiom"):
        raise TeachExamError(f"Unsupported tier {tier!r}; expected 'standard' or 'zero_axiom'.")

    if tier == "zero_axiom":
        axiom_rule = (
            "Axiom tier: `zero_axiom`. `#print axioms` MUST be strictly empty `[]` "
            "(`propext`, `Classical.choice`, `Quot.sound`, and `sorryAx` are all forbidden)."
        )
    else:
        axiom_rule = (
            "Axiom tier: `standard`. `#print axioms` MUST be a subset of "
            "`{propext, Classical.choice, Quot.sound}` with zero `sorryAx`."
        )

    goal_header = f"Goal ID: {goal_id}\n" if goal_id else ""
    parts: list[str] = [
        "[R8_TEACH_BLIND_EXAM_PROMPT_V1]",
        f"{goal_header}Round: {round_idx}/{MAX_EXAM_ROUNDS}",
        axiom_rule,
        "Strict Tool & Blinding Rules:",
        "- Do NOT invoke any external tools, shell commands, file reads, searches, or Lean commands.",
        "- Call ONLY the `finish` tool with your complete Lean 4 proof.",
        "- Preserve ALL `import` lines, namespace/section context lines, pinned theorem header, and closing `end` lines verbatim.",
        "- Do NOT add extra top-level declarations (`theorem`/`lemma`/`def`/`axiom`/`instance`/`variable`) or `set_option`.",
        "- Forbidden tokens: `sorry`, `admit`, `axiom`, `native_decide`, `bv_decide`, `trustedArith`, "
        "`unsafe`, `implemented_by`, `csimp`, `@[extern]`, `partial`, `debug.skipKernelTC`, `prelude`, `#eval`, `#check`, `#print`.",
        "",
        "Lean 4 goal stub to prove:",
        f"```lean\n{goal_code.strip()}\n```",
    ]

    clean_packet = str(retrieval_packet or "").strip()
    if clean_packet:
        parts.extend(["", "[RETRIEVED_PREMISES]", clean_packet])

    if round_idx >= 2 and prior_error is not None and str(prior_error).strip():
        clean_err = scrub_local_paths(str(prior_error)).strip()
        parts.extend(
            [
                "",
                f"[RAW_COMPILER_DIAGNOSTICS_ROUND_{round_idx - 1}]",
                clean_err,
            ]
        )

    prompt = "\n".join(parts) + "\n"
    assert_zero_pii(prompt, context="build_blind_prover_prompt")
    return prompt


def _extract_tool_names_from_record(rec: Any) -> list[str]:
    names: list[str] = []
    if isinstance(rec, str):
        s = rec.strip()
        if s:
            names.append(s)
        return names
    if not isinstance(rec, Mapping):
        raise BlindingViolationError(
            f"Unsupported transcript record type {type(rec).__name__}; expected mapping or str."
        )

    # Direct tool_name / tool field
    for k in ("tool_name", "tool"):
        val = rec.get(k)
        if isinstance(val, str) and val.strip():
            names.append(val.strip())

    # Event with explicit tool_call / tool_use type
    rtype = str(rec.get("type") or rec.get("event") or rec.get("kind") or "").strip().lower()
    if rtype in ("tool_call", "tool_use", "function_call", "call_tool"):
        nm = rec.get("name")
        if isinstance(nm, str) and nm.strip():
            names.append(nm.strip())

    # Nested `tool_calls` list (OpenAI / agent harness style)
    tc_list = rec.get("tool_calls")
    if isinstance(tc_list, Sequence) and not isinstance(tc_list, (str, bytes)):
        for tc in tc_list:
            if isinstance(tc, str) and tc.strip():
                names.append(tc.strip())
            elif isinstance(tc, Mapping):
                fn_obj = tc.get("function")
                if isinstance(fn_obj, Mapping) and isinstance(fn_obj.get("name"), str):
                    names.append(fn_obj["name"].strip())
                elif isinstance(tc.get("name"), str):
                    names.append(tc["name"].strip())
                elif isinstance(tc.get("tool_name"), str):
                    names.append(tc["tool_name"].strip())

    # Nested `functionCall` / `function_call`
    for fk in ("functionCall", "function_call"):
        fobj = rec.get(fk)
        if isinstance(fobj, Mapping) and isinstance(fobj.get("name"), str) and fobj["name"].strip():
            names.append(fobj["name"].strip())

    # Nested content blocks (Anthropic / Gemini message parts)
    content = rec.get("content")
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        for blk in content:
            if isinstance(blk, Mapping):
                btype = str(blk.get("type", "")).strip().lower()
                if btype in ("tool_use", "tool_call", "function_call"):
                    nm = blk.get("name")
                    if isinstance(nm, str) and nm.strip():
                        names.append(nm.strip())
                elif "functionCall" in blk and isinstance(blk["functionCall"], Mapping):
                    nm = blk["functionCall"].get("name")
                    if isinstance(nm, str) and nm.strip():
                        names.append(nm.strip())
    return names


def assert_zero_extra_tool_calls(
    transcript_records: Sequence[Any],
    *,
    allowed_tools: frozenset[str] = ALLOWED_PROVER_TOOLS,
    context: str = "blind_prover_transcript",
) -> dict[str, Any]:
    """Fail-closed mechanical blinding check rejecting ANY tool call other than `finish`."""
    if not isinstance(transcript_records, Sequence) or isinstance(transcript_records, (str, bytes)):
        raise BlindingViolationError(
            f"{context}: transcript_records must be a sequence (got {type(transcript_records).__name__})."
        )

    observed: list[str] = []
    disallowed: list[str] = []
    for rec in transcript_records:
        for tool_name in _extract_tool_names_from_record(rec):
            observed.append(tool_name)
            if tool_name not in allowed_tools:
                disallowed.append(tool_name)

    if disallowed:
        raise BlindingViolationError(
            f"{context}: blinding violation — disallowed tool call(s) {sorted(set(disallowed))} "
            f"(only {sorted(allowed_tools)} permitted)."
        )

    return {
        "ok": True,
        "checked_records": len(transcript_records),
        "observed_tools": sorted(set(observed)),
        "disallowed_tools": [],
    }


# ---------------------------------------------------------------------------
# Single-File Read-Only LEAN_PATH Stock Lean v4.37.0 Verifier
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TeachExamGoal:
    """One sealed or practice Lean 4 proving target verified by `TeachGoalLeanVerifier`."""

    goal_id: str
    theorem_name: str
    statement_code: str
    statement_header_sha256: str = ""
    imports: tuple[str, ...] = ()
    context_lines: tuple[str, ...] = ()
    close_namespaces: tuple[str, ...] = ()
    tier: str = "standard"
    stratum: str = "physproof"
    source_module: str = ""

    def __post_init__(self) -> None:
        if not self.statement_header_sha256 and self.statement_code.strip():
            _, norm_hdr = normalize_statement_header(self.statement_code)
            object.__setattr__(
                self,
                "statement_header_sha256",
                hashlib.sha256(norm_hdr.encode("utf-8")).hexdigest(),
            )

    def full_decl_name(self) -> str:
        ns_parts: list[str] = []
        for cl in self.context_lines:
            s = cl.strip()
            if s.startswith("namespace "):
                parts = s.split()
                if len(parts) >= 2:
                    ns_parts.append(parts[1])
        return ".".join(ns_parts + [self.theorem_name]) if ns_parts else self.theorem_name

    def render_lean_stub(self) -> str:
        lines: list[str] = []
        for imp in self.imports:
            lines.append(f"import {imp}")
        if self.imports and (self.context_lines or self.statement_code):
            lines.append("")
        for cl in self.context_lines:
            lines.append(cl.rstrip())
        stmt = self.statement_code.strip()
        if ":=" not in stmt:
            stmt = stmt + " := by\n  sorry"
        lines.append(stmt)
        for ns in self.close_namespaces:
            lines.append(f"end {ns}")
        return "\n".join(lines) + "\n"


def coerce_teach_exam_goal(goal: TeachExamGoal | Mapping[str, Any]) -> TeachExamGoal:
    if isinstance(goal, TeachExamGoal):
        return goal
    if not isinstance(goal, Mapping):
        raise GoalVerificationError(f"Unsupported goal type {type(goal).__name__}.")
    stmt = str(goal.get("statement_code") or goal.get("statement") or "").strip()
    thm_name = str(goal.get("theorem_name") or goal.get("decl_name") or "").strip()
    if not thm_name and stmt:
        thm_name, _ = normalize_statement_header(stmt)
    gid = str(goal.get("goal_id") or goal.get("id") or thm_name or "").strip()
    if not gid or not stmt or not thm_name:
        raise GoalVerificationError("TeachExamGoal requires non-empty goal_id, theorem_name, and statement_code.")
    return TeachExamGoal(
        goal_id=gid,
        theorem_name=thm_name,
        statement_code=stmt,
        statement_header_sha256=str(goal.get("statement_header_sha256") or ""),
        imports=tuple(str(x).strip() for x in (goal.get("imports") or ()) if str(x).strip()),
        context_lines=tuple(str(x) for x in (goal.get("context_lines") or ())),
        close_namespaces=tuple(str(x).strip() for x in (goal.get("close_namespaces") or ()) if str(x).strip()),
        tier=str(goal.get("tier") or "standard").strip(),
        stratum=str(goal.get("stratum") or "physproof").strip().lower(),
        source_module=str(goal.get("source_module") or goal.get("module") or "").strip(),
    )


def parse_print_axioms_multiline_strict(text: str, decl_name: str) -> tuple[bool, list[str], str]:
    """Fail-closed multiline parser for Lean v4.37.0 `#print axioms <decl>` output.

    Handles line-wrapped axiom lists (`[propext,\n Classical.choice,\n Quot.sound]`) while
    requiring EXACTLY ONE anchored declaration match (blocking trace/stdout spoofing).
    """
    esc = re.escape(decl_name)
    zero_rx = re.compile(rf"(?m)^\s*'{esc}'\s+does not depend on any axioms\s*$")
    list_rx = re.compile(rf"(?ms)^\s*'{esc}'\s+depends on axioms:\s*\[([^\]]*)\]")

    zero_hits = len(zero_rx.findall(text))
    list_matches = list_rx.findall(text)
    total_hits = zero_hits + len(list_matches)
    if total_hits != 1:
        return (
            False,
            [],
            f"print_axioms_strict_mismatch:decl={decl_name},zero_hits={zero_hits},list_hits={len(list_matches)}",
        )
    if zero_hits == 1:
        return True, [], "ok"
    raw_items = [x.strip() for x in list_matches[0].split(",") if x.strip()]
    return True, sorted(set(raw_items)), "ok"


def verify_axiom_tier(axioms: Sequence[str], tier: str) -> tuple[bool, list[str]]:
    """Verify `#print axioms` list strictly satisfies `zero_axiom` (`{}`) or `standard`."""
    if tier not in ("zero_axiom", "standard"):
        raise GoalVerificationError(f"Unsupported axiom tier {tier!r}.")
    allowed = ZERO_AXIOMS if tier == "zero_axiom" else STANDARD_AXIOMS
    disallowed = sorted({str(a).strip() for a in axioms if str(a).strip() and str(a).strip() not in allowed})
    if disallowed:
        return False, disallowed
    return True, []


def check_teach_candidate_structure_and_pin(
    goal: TeachExamGoal | Mapping[str, Any],
    candidate_code: str,
) -> dict[str, Any]:
    """Fail-closed static check: forbidden tokens, exact imports/context, `#s`-safe header pin."""
    g = coerce_teach_exam_goal(goal)
    errors: list[str] = []
    forbidden_hits: list[str] = []
    gate_verdicts: dict[str, str] = {
        "prefilter_forbidden_tokens": "fail",
        "prefilter_imports_and_context": "fail",
        "prefilter_statement_pin": "fail",
    }

    if not isinstance(candidate_code, str) or not candidate_code.strip():
        return {
            "passed": False,
            "gate_verdicts": gate_verdicts,
            "forbidden_hits": [],
            "errors": ["empty_candidate_code"],
        }

    cleaned = strip_lean_comments(candidate_code)

    # 1. Static forbidden tokens check (on comment-stripped Lean code)
    for tok_name, rx in FORBIDDEN_EXAM_TOKENS:
        if rx.search(cleaned):
            forbidden_hits.append(tok_name)
    if forbidden_hits:
        errors.append(f"forbidden_tokens:{','.join(sorted(set(forbidden_hits)))}")
    else:
        gate_verdicts["prefilter_forbidden_tokens"] = "pass"

    # 2. Exact imports, context_lines, and closing namespaces
    non_empty_lines = [ln.rstrip() for ln in cleaned.splitlines() if ln.strip()]
    expected_imports = [f"import {m}" for m in g.imports]
    expected_ctx = [c.strip() for c in g.context_lines]
    expected_close = [f"end {ns}" for ns in g.close_namespaces]

    imp_ok = True
    idx = 0
    cand_imports: list[str] = []
    while idx < len(non_empty_lines):
        m_imp = _IMPORT_LINE_RE.match(non_empty_lines[idx].strip())
        if not m_imp:
            break
        cand_imports.append(f"import {m_imp.group(1)}")
        idx += 1

    if cand_imports != expected_imports:
        imp_ok = False
        errors.append(f"imports_mismatch:expected={expected_imports},got={cand_imports}")

    if g.source_module and re.search(rf"\bimport\s+{re.escape(g.source_module)}\b", cleaned):
        imp_ok = False
        errors.append(f"forbidden_self_import:{g.source_module}")

    cand_ctx = [ln.strip() for ln in non_empty_lines[idx : idx + len(expected_ctx)]]
    if cand_ctx != expected_ctx:
        imp_ok = False
        errors.append(f"context_lines_mismatch:expected={expected_ctx},got={cand_ctx}")
    else:
        idx += len(expected_ctx)

    end_idx = len(non_empty_lines)
    if expected_close:
        tail_slice = [ln.strip() for ln in non_empty_lines[end_idx - len(expected_close) : end_idx]]
        if tail_slice != expected_close:
            imp_ok = False
            errors.append(f"close_namespaces_mismatch:expected={expected_close},got={tail_slice}")
        else:
            end_idx -= len(expected_close)

    if imp_ok:
        gate_verdicts["prefilter_imports_and_context"] = "pass"

    # 3. Exact pinned theorem header & `#s`-safe top-level command firewall (reusing forge.prover_swarm)
    if imp_ok and idx < end_idx:
        body_block = "\n".join(non_empty_lines[idx:end_idx])
        try:
            decl_name, norm_hdr = normalize_statement_header(body_block)
            hdr_sha = hashlib.sha256(norm_hdr.encode("utf-8")).hexdigest()
            if decl_name != g.theorem_name:
                errors.append(f"theorem_name_mismatch:expected={g.theorem_name},got={decl_name}")
            elif hdr_sha != g.statement_header_sha256:
                errors.append(
                    f"statement_header_sha256_mismatch:expected={g.statement_header_sha256[:16]},"
                    f"got={hdr_sha[:16]}"
                )
            else:
                gate_verdicts["prefilter_statement_pin"] = "pass"
        except StatementPinViolationError as exc:
            errors.append(f"statement_pin_violation:{exc}")
    elif imp_ok:
        errors.append("missing_theorem_body_between_context_and_end")

    passed = all(v == "pass" for v in gate_verdicts.values())
    return {
        "passed": passed,
        "gate_verdicts": gate_verdicts,
        "forbidden_hits": sorted(set(forbidden_hits)),
        "errors": errors,
    }


@dataclass
class TeachGoalLeanVerifier:
    """Read-only cached `LEAN_PATH` single-file stock Lean `v4.37.0` verifier (zero `lake build`)."""

    physproof_env_dir: Path
    lean_version: str = DEFAULT_STOCK_LEAN_VERSION
    timeout_s: int = DEFAULT_LEAN_TIMEOUT_S
    lean_num_threads: int = DEFAULT_LEAN_NUM_THREADS
    lock_dir: Path | None = None
    tmpdir: Path | None = None
    lean_bin_override: Path | None = None
    lean_path_override: str | None = None
    subprocess_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None
    _cached_lean_path: str | None = None
    _cached_lean_bin: Path | None = None

    def _run_proc(self, *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        runner = self.subprocess_runner or subprocess.run
        return runner(*args, **kwargs)

    def _ensure_lean_env(self) -> tuple[Path, str]:
        if self._cached_lean_bin is not None and self._cached_lean_path is not None:
            return self._cached_lean_bin, self._cached_lean_path

        if self.lean_bin_override is not None and self.lean_path_override is not None:
            self._cached_lean_bin = Path(self.lean_bin_override)
            self._cached_lean_path = str(self.lean_path_override)
            return self._cached_lean_bin, self._cached_lean_path

        lean_bin, _, _ = locate_stock_lean_toolchain_bin(self.lean_version)
        if self.lean_path_override is not None:
            self._cached_lean_bin = lean_bin
            self._cached_lean_path = str(self.lean_path_override)
            return self._cached_lean_bin, self._cached_lean_path

        lake_bin = lean_bin.parent / "lake"
        if not lake_bin.is_file():
            found = shutil.which("lake")
            if found:
                lake_bin = Path(found)
        if not lake_bin.is_file():
            raise GoalVerificationError(f"Stock `lake` binary not found next to {scrub_local_paths(str(lean_bin))}.")

        env = os.environ.copy()
        env["PATH"] = f"{lean_bin.parent}{os.pathsep}{env.get('PATH', '')}"
        env["LAKE_ARTIFACT_CACHE"] = "false"
        env["LAKE_RESTORE_ARTIFACTS"] = "false"
        env["LEAN_NUM_THREADS"] = str(self.lean_num_threads)
        tmp_p = self.tmpdir or Path(tempfile.gettempdir())
        tmp_p.mkdir(parents=True, exist_ok=True)
        env["TMPDIR"] = str(tmp_p)

        # Strictly read-only `lake env printenv LEAN_PATH` — NEVER invokes `lake build`.
        proc = self._run_proc(
            [str(lake_bin), "env", "printenv", "LEAN_PATH"],
            cwd=str(self.physproof_env_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0 or not (proc.stdout or "").strip():
            raise GoalVerificationError(
                f"Failed to query LEAN_PATH from {scrub_local_paths(str(self.physproof_env_dir))}: "
                f"rc={proc.returncode} {scrub_local_paths(proc.stderr or '')[-300:]}"
            )
        self._cached_lean_bin = lean_bin
        self._cached_lean_path = proc.stdout.strip()
        return self._cached_lean_bin, self._cached_lean_path

    def build_lean_subprocess_env(self, lean_bin: Path, lean_path: str, tmp_root: Path) -> dict[str, str]:
        env = os.environ.copy()
        env["PATH"] = f"{lean_bin.parent}{os.pathsep}{env.get('PATH', '')}"
        env["LEAN_PATH"] = lean_path
        env["LEAN_NUM_THREADS"] = str(self.lean_num_threads)
        env["TMPDIR"] = str(tmp_root)
        env["LAKE_ARTIFACT_CACHE"] = "false"
        env["LAKE_RESTORE_ARTIFACTS"] = "false"
        return env

    def verify_candidate(
        self,
        goal: TeachExamGoal | Mapping[str, Any],
        candidate_code: str,
    ) -> dict[str, Any]:
        """Run static anti-Goodhart pin check + single-file stock Lean v4.37.0 + `#print axioms`."""
        g = coerce_teach_exam_goal(goal)
        fdecl = g.full_decl_name()
        pre = check_teach_candidate_structure_and_pin(g, candidate_code)
        gate_verdicts: dict[str, str] = {
            **pre["gate_verdicts"],
            "stock_lean_v4_37": "skipped",
            "axiom_tier_check": "skipped",
        }
        if not pre["passed"]:
            diag = format_raw_compiler_diagnostics(
                prefilter_errors=pre["errors"],
                failure_reason=f"prefilter_failed:{pre['errors'][0]}",
            )
            return {
                "goal_id": g.goal_id,
                "verified": False,
                "rc": -1,
                "elapsed_ms": 0.0,
                "full_decl_name": fdecl,
                "tier": g.tier,
                "axioms": [],
                "gate_verdicts": gate_verdicts,
                "errors": list(pre["errors"]),
                "failure_reason": f"prefilter_failed:{pre['errors'][0]}",
                "raw_compiler_diagnostics": diag,
                "kernel_authority": KERNEL_AUTHORITY,
            }

        lean_bin, lean_path = self._ensure_lean_env()
        full_src = candidate_code.rstrip() + f"\n\n#print axioms {fdecl}\n"
        tmp_root = self.tmpdir or Path(tempfile.gettempdir())
        tmp_root.mkdir(parents=True, exist_ok=True)
        td = Path(tempfile.mkdtemp(prefix="pp-r8-teach-cand-", dir=str(tmp_root)))
        try:
            cand_file = td / f"{g.goal_id}.lean"
            cand_file.write_text(full_src, encoding="utf-8")
            env = self.build_lean_subprocess_env(lean_bin, lean_path, tmp_root)
            with _shared_lean_slot_lock(self.lock_dir):
                t0 = time.perf_counter()
                try:
                    proc = self._run_proc(
                        [
                            str(lean_bin),
                            "-DmaxSynthPendingDepth=3",
                            "-DmaxHeartbeats=500000",
                            str(cand_file),
                        ],
                        cwd=str(td),
                        env=env,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=self.timeout_s,
                        check=False,
                    )
                    rc = int(proc.returncode)
                    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
                except subprocess.TimeoutExpired:
                    rc = 124
                    combined = f"lean_timeout_after_{self.timeout_s}s"
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        finally:
            shutil.rmtree(td, ignore_errors=True)

        clean_out = scrub_local_paths(combined).strip()
        out_tail = clean_out if len(clean_out) <= 1400 else clean_out[:900] + "\n...\n" + clean_out[-450:]

        errors: list[str] = []
        ax_ok, axioms, ax_err = parse_print_axioms_multiline_strict(combined, fdecl)
        tier_ok, disallowed_axioms = verify_axiom_tier(axioms, g.tier)

        if rc == 0:
            gate_verdicts["stock_lean_v4_37"] = "pass"
        else:
            gate_verdicts["stock_lean_v4_37"] = "fail"
            errors.append(f"lean_nonzero_exit:{rc}")

        if rc == 0 and ax_ok and tier_ok:
            gate_verdicts["axiom_tier_check"] = "pass"
        else:
            gate_verdicts["axiom_tier_check"] = "fail" if rc == 0 else "skipped"
            if rc == 0 and not ax_ok:
                errors.append(ax_err)
            if rc == 0 and not tier_ok:
                errors.append(f"disallowed_axioms:{','.join(disallowed_axioms)}")

        verified = bool(
            pre["passed"]
            and rc == 0
            and ax_ok
            and tier_ok
        )
        failure_reason = "" if verified else (errors[0] if errors else "verification_failed")
        return {
            "goal_id": g.goal_id,
            "verified": verified,
            "rc": rc,
            "elapsed_ms": elapsed_ms,
            "full_decl_name": fdecl,
            "tier": g.tier,
            "axioms": axioms,
            "disallowed_axioms": disallowed_axioms,
            "gate_verdicts": gate_verdicts,
            "errors": errors,
            "failure_reason": failure_reason,
            "raw_compiler_diagnostics": out_tail,
            "lean_num_threads": self.lean_num_threads,
            "kernel_authority": KERNEL_AUTHORITY,
        }


# ---------------------------------------------------------------------------
# T2 4-Arm Blind Exam Evaluator (with Worst-Case Infra Sensitivity)
# ---------------------------------------------------------------------------
def _map_t2_classification_to_verdict(t2_classification: str) -> str:
    if t2_classification == "LEARNED_RETRIEVAL_WIN":
        return "YES"
    if t2_classification == "BEATS_OLD_SEARCH_NOT_NO_SEARCH":
        return "BEATS_OLD_SEARCH_NOT_NO_SEARCH"
    if t2_classification == "ABSTENTION_GATE_ONLY_GAIN":
        return "ABSTENTION_GATE_ONLY_GAIN"
    return "NO"


def _compute_paired_discordant(
    goal_ids: Sequence[str],
    solved_by_arm: Mapping[str, Mapping[str, bool]],
    treat_arm: str,
    ctrl_arm: str,
) -> tuple[int, int, int, int]:
    """Return `(b_wins, c_losses, both_solved, neither_solved)` for `treat_arm` vs `ctrl_arm`."""
    b_wins = 0
    c_losses = 0
    both = 0
    neither = 0
    for gid in goal_ids:
        t_ok = bool(solved_by_arm[treat_arm][gid])
        c_ok = bool(solved_by_arm[ctrl_arm][gid])
        if t_ok and not c_ok:
            b_wins += 1
        elif c_ok and not t_ok:
            c_losses += 1
        elif t_ok and c_ok:
            both += 1
        else:
            neither += 1
    return b_wins, c_losses, both, neither


def _summarize_tokens(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {"total": 0, "mean": 0.0, "median": 0.0}
    return {
        "total": int(sum(values)),
        "mean": round(sum(values) / float(len(values)), 2),
        "median": round(float(statistics.median(values)), 2),
    }


def _run_t2_gate_bundle(
    *,
    goal_ids: Sequence[str],
    phys_ids: Sequence[str],
    math_ids: Sequence[str],
    solved_by_arm: Mapping[str, Mapping[str, bool]],
    prover_model: str,
    alpha: float,
) -> dict[str, Any]:
    b_ns, c_ns, both_ns, neither_ns = _compute_paired_discordant(
        goal_ids, solved_by_arm, "neural_gated", "no_search"
    )
    b_ug, c_ug, both_ug, neither_ug = _compute_paired_discordant(
        goal_ids, solved_by_arm, "neural_gated", "two_step_ungated"
    )
    b_gt, c_gt, both_gt, neither_gt = _compute_paired_discordant(
        goal_ids, solved_by_arm, "neural_gated", "two_step_gated"
    )

    stratum_vs_controls: dict[str, dict[str, dict[str, int]]] = {"physproof": {}, "mathlib": {}}
    phys_nets: list[int] = []
    math_nets: list[int] = []
    for ctrl in CONTROL_ARMS:
        pb, pc, _, _ = _compute_paired_discordant(phys_ids, solved_by_arm, "neural_gated", ctrl)
        mb, mc, _, _ = _compute_paired_discordant(math_ids, solved_by_arm, "neural_gated", ctrl)
        p_net = pb - pc
        m_net = mb - mc
        stratum_vs_controls["physproof"][ctrl] = {"b_wins": pb, "c_losses": pc, "net_wins": p_net}
        stratum_vs_controls["mathlib"][ctrl] = {"b_wins": mb, "c_losses": mc, "net_wins": m_net}
        phys_nets.append(p_net)
        math_nets.append(m_net)

    # Conservative minimum net wins across ALL 3 controls (fail-closed stratum safety)
    min_phys_net = min(phys_nets) if phys_nets else 0
    min_math_net = min(math_nets) if math_nets else 0

    # Route cleanly through `evaluate_t1_t2_t3_gates` (exact McNemar + classification logic)
    gate_bundle = evaluate_t1_t2_t3_gates(
        t1_candidate_scores=[0.0, 0.0],
        t1_baseline_scores=[0.0, 0.0],
        t2_vs_no_search_b_wins=b_ns,
        t2_vs_no_search_c_losses=c_ns,
        t2_b_wins=b_ug,
        t2_c_losses=c_ug,
        t2_vs_gated_b_wins=b_gt,
        t2_vs_gated_c_losses=c_gt,
        t2_physproof_net_wins=min_phys_net,
        t2_mathlib_net_wins=min_math_net,
        g3_scores=[0.0, 0.0],
        g1_scores=[0.0, 0.0],
        g3_ctrl_scores=[0.0, 0.0],
        prover_model=prover_model,
        n_boot=100,
    )
    t2_gate = gate_bundle["t2_solve_rate_gate"]
    # Recompute with custom alpha if caller overrode T2_ALPHA
    if not math.isclose(float(alpha), T2_ALPHA, rel_tol=1e-12, abs_tol=1e-12):
        mc_ns = exact_mcnemar_two_sided(b_ns, c_ns, alpha=alpha)
        mc_ug = exact_mcnemar_two_sided(b_ug, c_ug, alpha=alpha)
        mc_gt = exact_mcnemar_two_sided(b_gt, c_gt, alpha=alpha)
        beats_ns = bool(mc_ns["meets_t2_gate"])
        beats_ug = bool(mc_ug["meets_t2_gate"])
        beats_gt = bool(mc_gt["meets_t2_gate"])
        stratum_ok = bool(min_phys_net > 0 and min_math_net >= 0)
        passed = bool(beats_ns and beats_ug and beats_gt and stratum_ok)
        if passed:
            cls_name = "LEARNED_RETRIEVAL_WIN"
        elif (beats_ug or beats_gt) and not beats_ns:
            cls_name = "BEATS_OLD_SEARCH_NOT_NO_SEARCH"
        elif beats_ns and beats_ug and not beats_gt:
            cls_name = "ABSTENTION_GATE_ONLY_GAIN"
        elif beats_ns and beats_ug and beats_gt and not stratum_ok:
            cls_name = "STRATUM_REGRESSION_BLOCKED"
        else:
            cls_name = "INCONCLUSIVE_OR_NO_GAIN"
        t2_gate = {
            **t2_gate,
            "vs_no_search": mc_ns,
            "vs_two_step_ungated": mc_ug,
            "vs_two_step_gated": mc_gt,
            "beats_no_search": beats_ns,
            "beats_two_step_ungated": beats_ug,
            "beats_two_step_gated": beats_gt,
            "stratum_ok": stratum_ok,
            "t2_classification": cls_name,
            "meets_t2_gate": passed,
        }

    t2_gate["vs_no_search"]["both_solved"] = both_ns
    t2_gate["vs_no_search"]["neither_solved"] = neither_ns
    t2_gate["vs_two_step_ungated"]["both_solved"] = both_ug
    t2_gate["vs_two_step_ungated"]["neither_solved"] = neither_ug
    t2_gate["vs_two_step_gated"]["both_solved"] = both_gt
    t2_gate["vs_two_step_gated"]["neither_solved"] = neither_gt

    verdict = _map_t2_classification_to_verdict(str(t2_gate["t2_classification"]))
    return {
        "verdict": verdict,
        "t2_classification": str(t2_gate["t2_classification"]),
        "meets_t2_gate": bool(t2_gate["meets_t2_gate"]),
        "t2_solve_rate_gate": t2_gate,
        "stratum_vs_controls": stratum_vs_controls,
    }


def evaluate_t2_four_arm_results(
    attempt_records: Sequence[Mapping[str, Any]],
    goals_meta: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    *,
    max_infra_retries: int = MAX_INFRA_RETRIES,
    alpha: float = T2_ALPHA,
    require_all_goals_complete: bool = True,
) -> dict[str, Any]:
    """Evaluate the 4-arm blind exam (`TEACH-5`) with blinding, model-policy & worst-case infra checks."""
    if isinstance(max_infra_retries, bool) or not isinstance(max_infra_retries, int) or max_infra_retries < 0:
        raise TeachExamError(f"max_infra_retries must be a non-negative int (got {max_infra_retries!r}).")

    # Normalize goals metadata
    meta_by_id: dict[str, dict[str, Any]] = {}
    if isinstance(goals_meta, Mapping):
        for gid, m in goals_meta.items():
            clean_gid = str(gid).strip()
            stratum = str((m or {}).get("stratum", "")).strip().lower()
            if not clean_gid or stratum not in ALLOWED_STRATA:
                raise TeachExamError(
                    f"Invalid goal metadata for {gid!r}: stratum must be in {sorted(ALLOWED_STRATA)}."
                )
            meta_by_id[clean_gid] = {"goal_id": clean_gid, "stratum": stratum, **dict(m)}
    else:
        for idx, m in enumerate(goals_meta):
            if not isinstance(m, Mapping):
                raise TeachExamError(f"goals_meta[{idx}] must be a mapping.")
            clean_gid = str(m.get("goal_id") or m.get("id") or "").strip()
            stratum = str(m.get("stratum", "")).strip().lower()
            if not clean_gid or stratum not in ALLOWED_STRATA:
                raise TeachExamError(
                    f"Invalid goals_meta[{idx}]: goal_id={clean_gid!r}, stratum={stratum!r} "
                    f"(expected stratum in {sorted(ALLOWED_STRATA)})."
                )
            if clean_gid in meta_by_id:
                raise TeachExamError(f"Duplicate goal_id {clean_gid!r} in goals_meta.")
            meta_by_id[clean_gid] = {"goal_id": clean_gid, "stratum": stratum, **dict(m)}

    if not meta_by_id:
        raise TeachExamError("evaluate_t2_four_arm_results requires non-empty goals_meta.")
    if not attempt_records:
        raise TeachExamError("evaluate_t2_four_arm_results requires non-empty attempt_records.")

    attempts_by_arm_goal: dict[str, dict[str, Mapping[str, Any]]] = {arm: {} for arm in EXAM_ARMS}
    for idx, rec in enumerate(attempt_records):
        if not isinstance(rec, Mapping):
            raise TeachExamError(f"attempt_records[{idx}] must be a mapping.")
        gid = str(rec.get("goal_id") or "").strip()
        arm = str(rec.get("arm") or "").strip()
        if gid not in meta_by_id:
            raise TeachExamError(f"attempt_records[{idx}]: unknown goal_id {gid!r}.")
        if arm not in attempts_by_arm_goal:
            raise TeachExamError(f"attempt_records[{idx}]: unknown arm {arm!r} (expected one of {EXAM_ARMS}).")
        if gid in attempts_by_arm_goal[arm]:
            raise TeachExamError(f"Duplicate attempt record for (goal_id={gid!r}, arm={arm!r}).")

        # 1. Fail-closed constitutional prover model check on EVERY attempt
        model_raw = rec.get("prover_model")
        if not isinstance(model_raw, str) or not model_raw.strip():
            raise ModelPolicyViolationError(
                f"attempt ({gid}, {arm}) missing prover_model.",
                reason_code="missing_prover_model",
                model_id="",
            )
        assert_strict_neon_xhigh(model_raw, context=f"t2_attempt:{gid}:{arm}")

        # 2. Fail-closed mechanical blinding check on EVERY attempt (`finish` only)
        if "transcript_records" in rec:
            transcript = rec["transcript_records"]
        elif "transcript" in rec:
            transcript = rec["transcript"]
        elif "tool_calls" in rec:
            transcript = rec["tool_calls"]
        else:
            raise BlindingViolationError(
                f"attempt ({gid}, {arm}) missing transcript/tool_calls audit record."
            )
        assert_zero_extra_tool_calls(transcript, context=f"t2_attempt:{gid}:{arm}")

        # 3. Fail-closed bounded infra retry check (`<= 2`)
        infra_retries = rec.get("infra_retries", 0)
        if isinstance(infra_retries, bool) or not isinstance(infra_retries, int) or infra_retries < 0:
            raise TeachExamError(
                f"attempt ({gid}, {arm}): infra_retries must be a non-negative int (got {infra_retries!r})."
            )
        if infra_retries > max_infra_retries:
            raise TeachExamError(
                f"attempt ({gid}, {arm}): infra_retries={infra_retries} exceeds max_infra_retries={max_infra_retries}."
            )

        infra_failed = bool(rec.get("infra_failed", rec.get("unresolved_infra_failure", False)))
        solved = bool(rec.get("solved", False))
        if infra_failed and solved:
            raise TeachExamError(
                f"attempt ({gid}, {arm}): contradictory record has both infra_failed=True and solved=True."
            )

        rounds_used = rec.get("rounds_used", 0 if infra_failed else 1)
        if isinstance(rounds_used, bool) or not isinstance(rounds_used, int) or not (0 <= rounds_used <= MAX_EXAM_ROUNDS):
            raise TeachExamError(
                f"attempt ({gid}, {arm}): rounds_used must be in 0..{MAX_EXAM_ROUNDS} (got {rounds_used!r})."
            )

        attempts_by_arm_goal[arm][gid] = rec

    all_goal_ids = sorted(meta_by_id.keys())
    if require_all_goals_complete:
        for arm in EXAM_ARMS:
            missing = sorted(set(all_goal_ids) - set(attempts_by_arm_goal[arm].keys()))
            if missing:
                raise TeachExamError(
                    f"Incomplete 4-arm exam results for arm {arm!r}: missing {len(missing)} goal(s) {missing[:8]}."
                )
        eval_goal_ids = all_goal_ids
    else:
        common = set(all_goal_ids)
        for arm in EXAM_ARMS:
            common &= set(attempts_by_arm_goal[arm].keys())
        eval_goal_ids = sorted(common)
        if not eval_goal_ids:
            raise TeachExamError("No goals have complete 4-arm attempts.")

    phys_ids = [gid for gid in eval_goal_ids if meta_by_id[gid]["stratum"] == "physproof"]
    math_ids = [gid for gid in eval_goal_ids if meta_by_id[gid]["stratum"] == "mathlib"]

    primary_solved: dict[str, dict[str, bool]] = {arm: {} for arm in EXAM_ARMS}
    worst_case_solved: dict[str, dict[str, bool]] = {arm: {} for arm in EXAM_ARMS}
    arm_summaries: dict[str, dict[str, Any]] = {}
    unresolved_infra_total = 0

    for arm in EXAM_ARMS:
        p_toks: list[int] = []
        c_toks: list[int] = []
        t_toks: list[int] = []
        retries_sum = 0
        infra_fail_count = 0
        abstained_total = 0
        abstained_phys = 0
        abstained_math = 0
        solved_total = 0
        solved_phys = 0
        solved_math = 0

        for gid in eval_goal_ids:
            rec = attempts_by_arm_goal[arm][gid]
            stratum = meta_by_id[gid]["stratum"]
            is_infra_fail = bool(rec.get("infra_failed", rec.get("unresolved_infra_failure", False)))
            is_solved = bool(rec.get("solved", False)) and (not is_infra_fail)
            primary_solved[arm][gid] = is_solved

            # Worst-case sensitivity: every unresolved infra failure counts AGAINST `neural_gated`
            # (unsolved) and FOR control arms (counted as solved for controls).
            if arm == "neural_gated":
                worst_case_solved[arm][gid] = False if is_infra_fail else is_solved
            else:
                worst_case_solved[arm][gid] = True if is_infra_fail else is_solved

            if is_infra_fail:
                infra_fail_count += 1
                unresolved_infra_total += 1
            retries_sum += int(rec.get("infra_retries", 0))

            if is_solved:
                solved_total += 1
                if stratum == "physproof":
                    solved_phys += 1
                else:
                    solved_math += 1

            is_abstained = bool(rec.get("abstained", False))
            if is_abstained:
                abstained_total += 1
                if stratum == "physproof":
                    abstained_phys += 1
                else:
                    abstained_math += 1

            pt = int(rec.get("prompt_tokens", 0) or 0)
            ct = int(rec.get("completion_tokens", 0) or 0)
            tt = int(rec.get("total_tokens", pt + ct) or (pt + ct))
            p_toks.append(pt)
            c_toks.append(ct)
            t_toks.append(tt)

        n_all = len(eval_goal_ids)
        n_phys = len(phys_ids)
        n_math = len(math_ids)
        arm_summaries[arm] = {
            "n_goals": n_all,
            "solved_count": solved_total,
            "solve_rate": round(solved_total / float(n_all), 6) if n_all else 0.0,
            "strata": {
                "physproof": {
                    "n_goals": n_phys,
                    "solved_count": solved_phys,
                    "solve_rate": round(solved_phys / float(n_phys), 6) if n_phys else 0.0,
                },
                "mathlib": {
                    "n_goals": n_math,
                    "solved_count": solved_math,
                    "solve_rate": round(solved_math / float(n_math), 6) if n_math else 0.0,
                },
            },
            "abstained_count": abstained_total,
            "abstention_rate": round(abstained_total / float(n_all), 6) if n_all else 0.0,
            "abstention_by_stratum": {
                "physproof": round(abstained_phys / float(n_phys), 6) if n_phys else 0.0,
                "mathlib": round(abstained_math / float(n_math), 6) if n_math else 0.0,
            },
            "infra_retries_total": retries_sum,
            "unresolved_infra_failures": infra_fail_count,
            "tokens": {
                "prompt": _summarize_tokens(p_toks),
                "completion": _summarize_tokens(c_toks),
                "total": _summarize_tokens(t_toks),
            },
        }

    primary_eval = _run_t2_gate_bundle(
        goal_ids=eval_goal_ids,
        phys_ids=phys_ids,
        math_ids=math_ids,
        solved_by_arm=primary_solved,
        prover_model=REQUIRED_PROVER_MODEL,
        alpha=alpha,
    )
    worst_case_eval = _run_t2_gate_bundle(
        goal_ids=eval_goal_ids,
        phys_ids=phys_ids,
        math_ids=math_ids,
        solved_by_arm=worst_case_solved,
        prover_model=REQUIRED_PROVER_MODEL,
        alpha=alpha,
    )

    infra_flips_pass = bool(
        unresolved_infra_total > 0
        and primary_eval["meets_t2_gate"]
        and not worst_case_eval["meets_t2_gate"]
    )
    # Fail-closed: unresolved infra hiccups can NEVER manufacture a false YES pass.
    if infra_flips_pass:
        final_verdict = worst_case_eval["verdict"]
        final_meets_t2_gate = False
    else:
        final_verdict = primary_eval["verdict"]
        final_meets_t2_gate = bool(primary_eval["meets_t2_gate"])

    report: dict[str, Any] = {
        "schema": SCHEMA_T2_EVAL_REPORT,
        "epistemic_label": EPISTEMIC_LABEL,
        "kernel_authority": KERNEL_AUTHORITY,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "prover_model": REQUIRED_PROVER_MODEL,
        "exam_arms": list(EXAM_ARMS),
        "n_goals": len(eval_goal_ids),
        "strata_counts": {"physproof": len(phys_ids), "mathlib": len(math_ids)},
        "blinding_zero_extra_tools_verified": True,
        "max_infra_retries": max_infra_retries,
        "unresolved_infra_failures_total": unresolved_infra_total,
        "arm_summaries": arm_summaries,
        "abstention_rates": {
            "two_step_gated": arm_summaries["two_step_gated"]["abstention_rate"],
            "neural_gated": arm_summaries["neural_gated"]["abstention_rate"],
        },
        "primary_verdict": primary_eval["verdict"],
        "worst_case_verdict": worst_case_eval["verdict"],
        "infra_sensitivity_flips_pass": infra_flips_pass,
        "verdict": final_verdict,
        "t2_classification": primary_eval["t2_classification"],
        "meets_t2_gate": final_meets_t2_gate,
        "comparisons": {
            "neural_gated_vs_no_search": primary_eval["t2_solve_rate_gate"]["vs_no_search"],
            "neural_gated_vs_two_step_ungated": primary_eval["t2_solve_rate_gate"]["vs_two_step_ungated"],
            "neural_gated_vs_two_step_gated": primary_eval["t2_solve_rate_gate"]["vs_two_step_gated"],
        },
        "stratum_vs_controls": primary_eval["stratum_vs_controls"],
        "t2_solve_rate_gate": primary_eval["t2_solve_rate_gate"],
        "worst_case_sensitivity": {
            "unresolved_infra_failures_total": unresolved_infra_total,
            "verdict": worst_case_eval["verdict"],
            "t2_classification": worst_case_eval["t2_classification"],
            "meets_t2_gate": worst_case_eval["meets_t2_gate"],
            "comparisons": {
                "neural_gated_vs_no_search": worst_case_eval["t2_solve_rate_gate"]["vs_no_search"],
                "neural_gated_vs_two_step_ungated": worst_case_eval["t2_solve_rate_gate"]["vs_two_step_ungated"],
                "neural_gated_vs_two_step_gated": worst_case_eval["t2_solve_rate_gate"]["vs_two_step_gated"],
            },
            "stratum_vs_controls": worst_case_eval["stratum_vs_controls"],
        },
    }
    assert_zero_pii(json.dumps(report, sort_keys=True), context="evaluate_t2_four_arm_results")
    return report


# ---------------------------------------------------------------------------
# 4. Manual Generation G2/G3 + G2_ctrl/G3_ctrl Builder & T3 Evaluator (TEACH-6)
# ---------------------------------------------------------------------------
def _record_graph_sha256(rec: Mapping[str, Any]) -> str:
    explicit = str(rec.get("type_graph_sha256", "")).strip().lower()
    if explicit:
        return explicit
    graph = rec.get("type_graph") or rec.get("expr_graph") or rec.get("have_goal_type_expr")
    if isinstance(graph, Mapping) and graph.get("nodes"):
        return compute_normalized_type_graph_hash(graph)
    return ""


def assert_disjoint_from_exam(
    records: Sequence[Mapping[str, Any]],
    *,
    exam_goal_names: Iterable[str] = (),
    exam_modules: Iterable[str] = (),
    exam_type_graph_hashes: Iterable[str] = (),
    context: str = "generation_splits",
) -> None:
    """Fail-closed guard blocking any exam goal name, module, or `type_graph` SHA-256 overlap."""
    ex_names = {str(x).strip() for x in exam_goal_names if str(x).strip()}
    ex_mods = {str(x).strip() for x in exam_modules if str(x).strip()}
    ex_hashes = {str(x).strip().lower() for x in exam_type_graph_hashes if str(x).strip()}
    if not (ex_names or ex_mods or ex_hashes):
        return

    violations: list[str] = []
    for idx, rec in enumerate(records):
        rname = str(rec.get("name") or rec.get("parent_theorem") or rec.get("goal_id") or f"rec_{idx}").strip()
        rmod = str(rec.get("module") or rec.get("source_module") or "").strip()
        if rname in ex_names:
            violations.append(f"exam_goal_name:{rname}")
        if rmod and rmod in ex_mods:
            violations.append(f"exam_module:{rmod} ({rname})")
        rhash = _record_graph_sha256(rec)
        if rhash and rhash in ex_hashes:
            violations.append(f"exam_type_graph_hash:{rhash[:16]} ({rname})")

    if violations:
        raise GenerationSplitError(
            f"{context}: sealed exam overlap detected ({len(violations)} violation(s)): {violations[:8]}"
        )


def _canonical_record_sort_key(rec: Mapping[str, Any]) -> tuple[str, str, int, str]:
    mod = str(rec.get("module") or rec.get("source_module") or "")
    name = str(rec.get("name") or rec.get("parent_theorem") or rec.get("goal_id") or "")
    step_idx = int(rec.get("step_index", rec.get("decl_index", 0)) or 0)
    rhash = _record_graph_sha256(rec)
    return (mod, name, step_idx, rhash)


def build_matched_generation_splits(
    base_train: Sequence[Mapping[str, Any]],
    new_proved_theorems: Sequence[Mapping[str, Any]],
    new_proved_haves: Sequence[Mapping[str, Any]],
    mathlib_reservoir_theorems: Sequence[Mapping[str, Any]],
    mathlib_reservoir_haves: Sequence[Mapping[str, Any]],
    t3_eval_manifest: Mapping[str, Any],
    *,
    exam_goal_names: Iterable[str] = (),
    exam_modules: Iterable[str] = (),
    exam_type_graph_hashes: Iterable[str] = (),
    generation: str = "G2",
    cumulative_added_theorems: int | None = None,
    seed: int = 20270101,
    batch_size: int = 64,
    lr: float = 1e-3,
    hard_negatives: int = 4,
    total_steps: int = 1000,
    min_g2: int = T3_MIN_NEW_THEOREMS_G2,
    min_g3: int = T3_MIN_NEW_THEOREMS_G3_CUMULATIVE,
) -> dict[str, Any]:
    """Build manual `G2`/`G3` and matched `Mathlib`-reservoir `G2_ctrl`/`G3_ctrl` splits (TEACH-6)."""
    if generation not in ("G2", "G3"):
        raise GenerationSplitError(f"generation must be 'G2' or 'G3' (got {generation!r}).")
    if AUTONOMOUS_RSI_DEFAULT_ENABLED is not False:
        raise GenerationSplitError("AUTONOMOUS_RSI_DEFAULT_ENABLED must remain False.")

    all_additions = (
        list(new_proved_theorems)
        + list(new_proved_haves)
        + list(mathlib_reservoir_theorems)
        + list(mathlib_reservoir_haves)
    )
    # 1. Hygiene checks on additions (zero sorryAx, zero autogen, allowed modules)
    for rec in all_additions:
        used = rec.get("used_theorems")
        if used is None:
            used = rec.get("used_theorems_in_have_proof") or ()
        assert_no_sorry_ax(
            used,
            uses_sorry_ax=bool(rec.get("uses_sorry_ax", rec.get("has_sorry", False))),
            context=f"{generation}_addition",
        )
        if used:
            assert_no_autogen_leakage(used, context=f"{generation}_addition")
        mod = str(rec.get("module") or "").strip()
        if mod:
            assert_module_allowed(mod, context=f"{generation}_addition")

    # 2. T3 eval contamination firewall (`goal_names`, `modules`, `donating_lanes`, `type_graph_hashes`)
    assert_disjoint_from_t3_eval(
        all_additions,
        t3_eval_manifest,
        context=f"build_matched_generation_splits:{generation}",
    )

    # 3. Sealed exam disjointness firewall (`goal_names`, `modules`, `type_graph_hashes`)
    combined_exam_names = list(exam_goal_names) + list(t3_eval_manifest.get("exam_goal_names", ()))
    combined_exam_mods = list(exam_modules) + list(t3_eval_manifest.get("exam_modules", ()))
    combined_exam_hashes = list(exam_type_graph_hashes) + list(
        t3_eval_manifest.get("exam_type_graph_hashes", ())
    )
    assert_disjoint_from_exam(
        list(base_train) + all_additions,
        exam_goal_names=combined_exam_names,
        exam_modules=combined_exam_mods,
        exam_type_graph_hashes=combined_exam_hashes,
        context=f"build_matched_generation_splits:{generation}",
    )

    # 4. Reservoir must be strictly disjoint from `base_train` (no recycling G1 training examples)
    base_names = {
        str(r.get("name") or "").strip()
        for r in base_train
        if str(r.get("name") or "").strip()
    }
    recycled = [
        str(r.get("name") or "")
        for r in mathlib_reservoir_theorems
        if str(r.get("name") or "").strip() in base_names
    ]
    if recycled:
        raise GenerationSplitError(
            f"{generation}: Mathlib reservoir overlaps base_train ({len(recycled)} record(s)): {recycled[:8]}"
        )

    # 5. Pre-registered minimum added-theorem floor (`>= 50` G2, `>= 100` cumulative G3)
    n_thm = len(new_proved_theorems)
    n_have = len(new_proved_haves)
    cum_thm = n_thm if cumulative_added_theorems is None else int(cumulative_added_theorems)
    floor_check = check_t3_generation_floor(
        generation,
        added_theorems_count=n_thm,
        cumulative_added_theorems=cum_thm,
        min_g2=min_g2,
        min_g3=min_g3,
    )
    ctrl_generation = f"{generation}_ctrl"

    if not floor_check["meets_floor"]:
        res_skip: dict[str, Any] = {
            "schema": SCHEMA_GEN_SPLITS_MANIFEST,
            "epistemic_label": EPISTEMIC_LABEL,
            "kernel_authority": KERNEL_AUTHORITY,
            "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
            "status": "not_tested_insufficient_new_theorems",
            "skip_gpu_training": True,
            "generation": generation,
            "ctrl_generation": ctrl_generation,
            "seed": int(seed),
            "added_theorems_count": n_thm,
            "added_haves_count": n_have,
            "cumulative_added_theorems": cum_thm,
            "floor_check": floor_check,
            "parity_verified": False,
            "treatment_extra_theorems": [],
            "treatment_extra_haves": [],
            "control_extra_theorems": [],
            "control_extra_haves": [],
        }
        assert_zero_pii(json.dumps(res_skip, sort_keys=True), context="build_matched_generation_splits_skip")
        return res_skip

    # 6. Exact matched `(N_thm, N_have)` selection from held-out Mathlib reservoir
    if len(mathlib_reservoir_theorems) < n_thm:
        raise GenerationSplitError(
            f"{generation}: Mathlib reservoir theorems ({len(mathlib_reservoir_theorems)}) "
            f"< required matched N_thm ({n_thm})."
        )
    if len(mathlib_reservoir_haves) < n_have:
        raise GenerationSplitError(
            f"{generation}: Mathlib reservoir haves ({len(mathlib_reservoir_haves)}) "
            f"< required matched N_have ({n_have})."
        )

    rng = random.Random(int(seed))
    sorted_res_thms = sorted(mathlib_reservoir_theorems, key=_canonical_record_sort_key)
    sorted_res_haves = sorted(mathlib_reservoir_haves, key=_canonical_record_sort_key)
    ctrl_thms = [dict(r) for r in rng.sample(sorted_res_thms, n_thm)] if n_thm > 0 else []
    ctrl_haves = [dict(r) for r in rng.sample(sorted_res_haves, n_have)] if n_have > 0 else []
    treat_thms = [dict(r) for r in sorted(new_proved_theorems, key=_canonical_record_sort_key)]
    treat_haves = [dict(r) for r in sorted(new_proved_haves, key=_canonical_record_sort_key)]

    treatment_ref_summary = {
        "generation": generation,
        "extra_theorems_count": len(treat_thms),
        "extra_haves_count": len(treat_haves),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "hard_negatives": int(hard_negatives),
        "total_steps": int(total_steps),
        "seed": int(seed),
    }

    # 7. Fail-closed generation parity verification between treatment and control
    assert_generation_parity(
        ctrl_generation,
        added_theorems_count=len(ctrl_thms),
        added_haves_count=len(ctrl_haves),
        max_steps=int(total_steps),
        batch_size=int(batch_size),
        lr=float(lr),
        hard_negatives=int(hard_negatives),
        seed=int(seed),
        reference_summary=treatment_ref_summary,
        context=f"build_matched_generation_splits:{ctrl_generation}",
    )

    treat_train = [dict(r) for r in base_train] + treat_thms
    ctrl_train = [dict(r) for r in base_train] + ctrl_thms

    result: dict[str, Any] = {
        "schema": SCHEMA_GEN_SPLITS_MANIFEST,
        "epistemic_label": EPISTEMIC_LABEL,
        "kernel_authority": KERNEL_AUTHORITY,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "status": "ready",
        "skip_gpu_training": False,
        "generation": generation,
        "ctrl_generation": ctrl_generation,
        "seed": int(seed),
        "base_train_count": len(base_train),
        "added_theorems_count": len(treat_thms),
        "added_haves_count": len(treat_haves),
        "ctrl_added_theorems_count": len(ctrl_thms),
        "ctrl_added_haves_count": len(ctrl_haves),
        "cumulative_added_theorems": cum_thm,
        "floor_check": floor_check,
        "parity_verified": True,
        "treatment_reference_summary": treatment_ref_summary,
        "treatment_extra_theorems_sha256": _sha256_canonical(treat_thms),
        "treatment_extra_haves_sha256": _sha256_canonical(treat_haves),
        "control_extra_theorems_sha256": _sha256_canonical(ctrl_thms),
        "control_extra_haves_sha256": _sha256_canonical(ctrl_haves),
        "treatment_train": treat_train,
        "control_train": ctrl_train,
        "treatment_extra_theorems": treat_thms,
        "treatment_extra_haves": treat_haves,
        "control_extra_theorems": ctrl_thms,
        "control_extra_haves": ctrl_haves,
    }
    assert_zero_pii(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k
                not in (
                    "treatment_train",
                    "control_train",
                    "treatment_extra_theorems",
                    "treatment_extra_haves",
                    "control_extra_theorems",
                    "control_extra_haves",
                )
            },
            sort_keys=True,
        ),
        context="build_matched_generation_splits",
    )
    return result


def evaluate_t3_generations(
    g1_scores: Sequence[float],
    g3_scores: Sequence[float],
    g3_ctrl_scores: Sequence[float],
    *,
    g2_added_theorems: int,
    g3_cumulative_added_theorems: int,
    t3_eval_goal_ids: Sequence[str],
    frozen_candidate_index_sha256: str,
    g3_candidate_index_sha256: str,
    t3_modules: Sequence[str] | None = None,
    n_boot: int = 10000,
    seed: int = 20270101,
    min_g2: int = T3_MIN_NEW_THEOREMS_G2,
    min_g3: int = T3_MIN_NEW_THEOREMS_G3_CUMULATIVE,
    legacy_unfiltered_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate `T3` (`G3` vs `G1` and `G3_ctrl`) on the identical frozen pre-`G1` candidate index."""
    frozen_sha = _normalize_sha256(
        frozen_candidate_index_sha256,
        field_name="frozen_candidate_index_sha256",
        exc_cls=CandidateIndexMismatchError,
    )
    g3_idx_sha = _normalize_sha256(
        g3_candidate_index_sha256,
        field_name="g3_candidate_index_sha256",
        exc_cls=CandidateIndexMismatchError,
    )
    if g3_idx_sha != frozen_sha:
        raise CandidateIndexMismatchError(
            f"T3 candidate index drift detected: g3_candidate_index_sha256 ({g3_idx_sha}) "
            f"!= frozen_candidate_index_sha256 ({frozen_sha}). T3 MUST score on the identical "
            "frozen pre-G1 candidate index."
        )

    if not t3_eval_goal_ids:
        raise TeachExamError("t3_eval_goal_ids must be non-empty.")
    clean_gids = [str(g).strip() for g in t3_eval_goal_ids]
    if any(not g for g in clean_gids) or len(set(clean_gids)) != len(clean_gids):
        raise TeachExamError("t3_eval_goal_ids must contain unique non-empty goal IDs.")
    n_eval = len(clean_gids)
    if not (len(g1_scores) == len(g3_scores) == len(g3_ctrl_scores) == n_eval):
        raise TeachExamError(
            f"T3 score lengths must equal len(t3_eval_goal_ids)={n_eval} "
            f"(got g1={len(g1_scores)}, g3={len(g3_scores)}, g3_ctrl={len(g3_ctrl_scores)})."
        )

    # Route cleanly through `evaluate_t1_t2_t3_gates` (10,000-resample paired bootstrap CIs + floor)
    gate_bundle = evaluate_t1_t2_t3_gates(
        t1_candidate_scores=[0.0, 0.0],
        t1_baseline_scores=[0.0, 0.0],
        t2_vs_no_search_b_wins=0,
        t2_vs_no_search_c_losses=0,
        t2_b_wins=0,
        t2_c_losses=0,
        t2_vs_gated_b_wins=0,
        t2_vs_gated_c_losses=0,
        t2_physproof_net_wins=0,
        t2_mathlib_net_wins=0,
        g3_scores=g3_scores,
        g1_scores=g1_scores,
        g3_ctrl_scores=g3_ctrl_scores,
        t3_modules=t3_modules,
        t3_g2_added_theorems=g2_added_theorems,
        t3_g3_cumulative_added_theorems=g3_cumulative_added_theorems,
        min_t3_g2_theorems=min_g2,
        min_t3_g3_theorems=min_g3,
        n_boot=n_boot,
        seed=seed,
    )
    t3_gate = gate_bundle["t3_self_improvement_gate"]
    status = str(t3_gate["status"])
    if status == "passed":
        verdict = "YES"
    elif status == "not_tested_insufficient_new_theorems":
        verdict = "not_tested_insufficient_new_theorems"
    else:
        verdict = "NO"

    report: dict[str, Any] = {
        "schema": SCHEMA_T3_EVAL_REPORT,
        "epistemic_label": EPISTEMIC_LABEL,
        "kernel_authority": KERNEL_AUTHORITY,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "n_t3_eval_goals": n_eval,
        "t3_eval_goal_ids_sha256": _sha256_canonical(clean_gids),
        "frozen_candidate_index_sha256": frozen_sha,
        "g3_candidate_index_sha256": g3_idx_sha,
        "candidate_index_frozen_verified": True,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "status": status,
        "verdict": verdict,
        "meets_t3_gate": bool(t3_gate["meets_t3_gate"]),
        "skip_gpu_training": bool(t3_gate["skip_gpu_training"]),
        "added_theorem_floor": t3_gate["added_theorem_floor"],
        "g3_vs_g1": t3_gate["g3_vs_g1"],
        "g3_vs_g3_ctrl": t3_gate["g3_vs_g3_ctrl"],
        "t3_self_improvement_gate": t3_gate,
    }
    if legacy_unfiltered_summary is not None:
        report["legacy_unfiltered_summary"] = dict(legacy_unfiltered_summary)

    assert_zero_pii(json.dumps(report, sort_keys=True), context="evaluate_t3_generations")
    return report


# ---------------------------------------------------------------------------
# CLI Helpers & Subcommands
# ---------------------------------------------------------------------------
def _parse_float_csv(raw: str) -> tuple[float, ...]:
    parts = [p.strip() for p in str(raw or "").split(",") if p.strip()]
    if not parts:
        raise AbstentionGateError(f"Expected comma-separated floats, got {raw!r}.")
    return tuple(float(p) for p in parts)


def _load_json_or_jsonl(path: Path) -> Any:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        return load_jsonl_records(path)
    return json.loads(text)


def _write_jsonl_atomic(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    lines = [json.dumps(dict(r), sort_keys=True, separators=(",", ":")) for r in records]
    payload = ("\n".join(lines) + "\n") if lines else ""
    _atomic_write_text(path, payload)


def _cmd_calibrate_gate(args: argparse.Namespace) -> int:
    finder_kind = str(args.finder).strip().lower()
    theorems, defs, _haves = load_teach_dataset(
        args.data_dir,
        include_haves=False,
        validate_records=True,
        compact_graphs=(finder_kind == "neural"),
    )
    tactic_meta_set = load_tactic_meta_constants_from_dir(args.data_dir)
    corpus = list(theorems) + list(defs)
    practice_goals = _load_json_or_jsonl(args.practice_jsonl)

    if finder_kind == "neural":
        if args.checkpoint is None:
            raise TeachExamError("--checkpoint is required when --finder neural.")
        finder: Any = load_premise_finder_from_checkpoint(
            args.checkpoint,
            corpus,
            earlier_theorems=None if args.disable_same_file_features else theorems,
            device=args.device,
            disable_same_file_features=args.disable_same_file_features,
            tactic_meta_constants=tactic_meta_set,
            expected_snapshot_commit=args.snapshot_commit,
        )
        fname = args.finder_name or "neural_gated"
    elif finder_kind == "two_step_search":
        finder = TwoStepSearchFinder(corpus, tactic_meta_constants=tactic_meta_set)
        fname = args.finder_name or "two_step_gated"
    elif finder_kind == "bm25":
        finder = BM25Finder(corpus, tactic_meta_constants=tactic_meta_set)
        fname = args.finder_name or "bm25_gated"
    elif finder_kind == "name_match":
        finder = NameMatchFinder(corpus, tactic_meta_constants=tactic_meta_set)
        fname = args.finder_name or "name_match_gated"
    elif finder_kind == "hybrid_bm25_name":
        finder = HybridBM25NameFinder(corpus, tactic_meta_constants=tactic_meta_set)
        fname = args.finder_name or "hybrid_bm25_name_gated"
    elif finder_kind == "most_used":
        finder = MostUsedFinder(corpus, tactic_meta_constants=tactic_meta_set)
        fname = args.finder_name or "most_used_gated"
    else:
        raise TeachExamError(f"Unsupported --finder {finder_kind!r}.")

    res = calibrate_abstention_gate_on_practice(
        finder,
        practice_goals,
        corpus,
        score_quantiles=_parse_float_csv(args.score_quantiles),
        margin_quantiles=_parse_float_csv(args.margin_quantiles),
        utility_hit_gain=args.utility_hit_gain,
        utility_noise_cost=args.utility_noise_cost,
        k=args.k,
        finder_name=fname,
        tactic_meta_constants=tactic_meta_set,
    )
    out_text = json.dumps(res, indent=2, sort_keys=True) + "\n"
    if args.out_json is not None:
        _atomic_write_text(args.out_json, out_text)
    print(out_text)
    return 0


def _resolve_sha_arg(explicit_sha: str | None, path: Path | None, field_name: str) -> str:
    if explicit_sha:
        return _normalize_sha256(explicit_sha, field_name=field_name, exc_cls=FreezeManifestError)
    if path is not None:
        if not path.is_file():
            raise FreezeManifestError(f"{field_name}: file not found: {scrub_local_paths(str(path))}")
        return _sha256_file(path)
    raise FreezeManifestError(f"{field_name}: provide either explicit SHA-256 or file path.")


def _cmd_freeze_manifest(args: argparse.Namespace) -> int:
    neural_abst = json.loads(args.neural_abstention_json.read_text(encoding="utf-8"))
    two_step_abst = json.loads(args.two_step_abstention_json.read_text(encoding="utf-8"))

    seed_raw = str(args.primary_seed_or_ensemble).strip()
    seed_val: int | str = int(seed_raw) if seed_raw.isdigit() else seed_raw

    locked_files: dict[str, str] = {}
    for entry in args.locked_file:
        if "=" not in entry:
            raise FreezeManifestError(f"--locked-file must have form key=relative/path (got {entry!r}).")
        k, v = entry.split("=", 1)
        locked_files[k.strip()] = v.strip()

    manifest = build_teach_freeze_manifest(
        primary_model_arch=args.primary_model_arch,
        primary_seed_or_ensemble=seed_val,
        primary_checkpoint_sha256=_resolve_sha_arg(
            args.primary_checkpoint_sha256, args.primary_checkpoint_path, "primary_checkpoint_sha256"
        ),
        neural_abstention_config=neural_abst,
        two_step_abstention_config=two_step_abst,
        vocab_sha256=_resolve_sha_arg(args.vocab_sha256, args.vocab_path, "vocab_sha256"),
        ubiquitous_filter_sha256=_resolve_sha_arg(
            args.ubiquitous_filter_sha256, args.ubiquitous_filter_path, "ubiquitous_filter_sha256"
        ),
        tactic_meta_constants_sha256=_resolve_sha_arg(
            args.tactic_meta_constants_sha256,
            args.tactic_meta_constants_path,
            "tactic_meta_constants_sha256",
        ),
        practice_40_goals_sha256=_resolve_sha_arg(
            args.practice_40_goals_sha256, args.practice_40_goals_path, "practice_40_goals_sha256"
        ),
        sealed_exam_120_goals_sha256=_resolve_sha_arg(
            args.sealed_exam_120_goals_sha256,
            args.sealed_exam_120_goals_path,
            "sealed_exam_120_goals_sha256",
        ),
        prover_model=args.prover_model,
        corpus_snapshot_commit=args.snapshot_commit,
        locked_files=locked_files or None,
    )
    out_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if args.out_json is not None:
        _atomic_write_text(args.out_json, out_text)
    print(out_text)
    return 0


def _cmd_verify_freeze(args: argparse.Namespace) -> int:
    manifest = json.loads(args.manifest_json.read_text(encoding="utf-8"))
    file_paths: dict[str, Path] = {}
    for entry in args.file_lock:
        if "=" not in entry:
            raise FreezeManifestError(f"--file-lock must have form key=path (got {entry!r}).")
        k, v = entry.split("=", 1)
        file_paths[k.strip()] = Path(v.strip())
    res = verify_teach_freeze_manifest(
        manifest,
        verify_files_on_disk=(not args.no_verify_files_on_disk),
        file_paths=file_paths or None,
        base_dir=args.base_dir,
        enforce_plan_goal_locks=args.enforce_plan_goal_locks,
    )
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


def _cmd_eval_t2(args: argparse.Namespace) -> int:
    attempts = _load_json_or_jsonl(args.attempts_jsonl)
    goals_meta = _load_json_or_jsonl(args.goals_meta_jsonl)
    report = evaluate_t2_four_arm_results(
        attempts,
        goals_meta,
        max_infra_retries=args.max_infra_retries,
        alpha=args.alpha,
        require_all_goals_complete=(not args.allow_incomplete_goals),
    )
    out_text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out_json is not None:
        _atomic_write_text(args.out_json, out_text)
    print(out_text)
    return 0


def _cmd_build_gen_splits(args: argparse.Namespace) -> int:
    base_train = _load_json_or_jsonl(args.base_train_jsonl)
    new_thms = _load_json_or_jsonl(args.new_proved_theorems_jsonl)
    new_haves = _load_json_or_jsonl(args.new_proved_haves_jsonl) if args.new_proved_haves_jsonl else []
    res_thms = _load_json_or_jsonl(args.mathlib_reservoir_theorems_jsonl)
    res_haves = (
        _load_json_or_jsonl(args.mathlib_reservoir_haves_jsonl)
        if args.mathlib_reservoir_haves_jsonl
        else []
    )
    t3_manifest = json.loads(args.t3_eval_manifest_json.read_text(encoding="utf-8"))
    exam_names: list[str] = []
    exam_mods: list[str] = []
    exam_hashes: list[str] = []
    if args.exam_goals_manifest_json is not None:
        ex_m = json.loads(args.exam_goals_manifest_json.read_text(encoding="utf-8"))
        exam_names = list(ex_m.get("goal_names", ()))
        exam_mods = list(ex_m.get("modules", ()))
        exam_hashes = list(ex_m.get("type_graph_hashes", ()))

    built = build_matched_generation_splits(
        base_train,
        new_thms,
        new_haves,
        res_thms,
        res_haves,
        t3_manifest,
        exam_goal_names=exam_names,
        exam_modules=exam_mods,
        exam_type_graph_hashes=exam_hashes,
        generation=args.generation,
        cumulative_added_theorems=args.cumulative_added_theorems,
        seed=args.seed,
        batch_size=args.batch_size,
        lr=args.lr,
        hard_negatives=args.hard_negatives,
        total_steps=args.total_steps,
    )

    summary = {
        k: v
        for k, v in built.items()
        if k
        not in (
            "treatment_train",
            "control_train",
            "treatment_extra_theorems",
            "treatment_extra_haves",
            "control_extra_theorems",
            "control_extra_haves",
        )
    }
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(
            args.out_dir / "gen_splits_manifest.json",
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
        )
        if built["status"] == "ready":
            _write_jsonl_atomic(args.out_dir / "treatment_extra_theorems.jsonl", built["treatment_extra_theorems"])
            _write_jsonl_atomic(args.out_dir / "treatment_extra_haves.jsonl", built["treatment_extra_haves"])
            _write_jsonl_atomic(args.out_dir / "control_extra_theorems.jsonl", built["control_extra_theorems"])
            _write_jsonl_atomic(args.out_dir / "control_extra_haves.jsonl", built["control_extra_haves"])

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_eval_t3(args: argparse.Namespace) -> int:
    payload = json.loads(args.scores_json.read_text(encoding="utf-8"))
    report = evaluate_t3_generations(
        payload["g1_scores"],
        payload["g3_scores"],
        payload["g3_ctrl_scores"],
        g2_added_theorems=int(payload["g2_added_theorems"]),
        g3_cumulative_added_theorems=int(payload["g3_cumulative_added_theorems"]),
        t3_eval_goal_ids=payload["t3_eval_goal_ids"],
        frozen_candidate_index_sha256=payload["frozen_candidate_index_sha256"],
        g3_candidate_index_sha256=payload["g3_candidate_index_sha256"],
        t3_modules=payload.get("t3_modules"),
        n_boot=args.n_boot,
        seed=args.seed,
        legacy_unfiltered_summary=payload.get("legacy_unfiltered_summary"),
    )
    out_text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out_json is not None:
        _atomic_write_text(args.out_json, out_text)
    print(out_text)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Round 8 TEACH low-DoF abstention calibration, C5 freeze manifest, 4-arm T2 exam, and G2/G3 T3 harness."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. calibrate-gate
    p_cal = sub.add_parser("calibrate-gate", help="Calibrate low-DoF (<=2 params) AbstentionGate on practice_40")
    p_cal.add_argument(
        "--finder",
        required=True,
        choices=("two_step_search", "neural", "bm25", "name_match", "hybrid_bm25_name", "most_used"),
    )
    p_cal.add_argument("--data-dir", type=Path, required=True)
    p_cal.add_argument("--practice-jsonl", type=Path, required=True)
    p_cal.add_argument("--checkpoint", type=Path, default=None)
    p_cal.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p_cal.add_argument("--disable-same-file-features", action="store_true")
    p_cal.add_argument("--snapshot-commit", default=SNAPSHOT_COMMIT)
    p_cal.add_argument("--finder-name", default=None)
    p_cal.add_argument("--k", type=int, default=10)
    p_cal.add_argument("--score-quantiles", default="0.0,0.15,0.30,0.45,0.60")
    p_cal.add_argument("--margin-quantiles", default="0.0,0.10,0.25,0.40")
    p_cal.add_argument("--utility-hit-gain", type=float, default=1.0)
    p_cal.add_argument("--utility-noise-cost", type=float, default=0.35)
    p_cal.add_argument("--out-json", type=Path, default=None)

    # 2. freeze-manifest
    p_frz = sub.add_parser("freeze-manifest", help="Build C5 pre-evaluation freeze manifest JSON (zero PII)")
    p_frz.add_argument("--primary-model-arch", required=True, choices=SUPPORTED_PRIMARY_ARCHS)
    p_frz.add_argument("--primary-seed-or-ensemble", required=True)
    p_frz.add_argument("--primary-checkpoint-sha256", default=None)
    p_frz.add_argument("--primary-checkpoint-path", type=Path, default=None)
    p_frz.add_argument("--neural-abstention-json", type=Path, required=True)
    p_frz.add_argument("--two-step-abstention-json", type=Path, required=True)
    p_frz.add_argument("--vocab-sha256", default=None)
    p_frz.add_argument("--vocab-path", type=Path, default=None)
    p_frz.add_argument("--ubiquitous-filter-sha256", default=None)
    p_frz.add_argument("--ubiquitous-filter-path", type=Path, default=None)
    p_frz.add_argument("--tactic-meta-constants-sha256", default=None)
    p_frz.add_argument("--tactic-meta-constants-path", type=Path, default=None)
    p_frz.add_argument("--practice-40-goals-sha256", default=None)
    p_frz.add_argument("--practice-40-goals-path", type=Path, default=None)
    p_frz.add_argument("--sealed-exam-120-goals-sha256", default=None)
    p_frz.add_argument("--sealed-exam-120-goals-path", type=Path, default=None)
    p_frz.add_argument("--prover-model", default=REQUIRED_PROVER_MODEL)
    p_frz.add_argument("--snapshot-commit", default=SNAPSHOT_COMMIT)
    p_frz.add_argument("--locked-file", action="append", default=[])
    p_frz.add_argument("--out-json", type=Path, default=None)

    # 3. verify-freeze
    p_vf = sub.add_parser("verify-freeze", help="Fail-closed verification of a C5 pre-evaluation freeze manifest")
    p_vf.add_argument("--manifest-json", type=Path, required=True)
    p_vf.add_argument("--base-dir", type=Path, default=None)
    p_vf.add_argument("--file-lock", action="append", default=[])
    p_vf.add_argument("--no-verify-files-on-disk", action="store_true")
    p_vf.add_argument("--enforce-plan-goal-locks", action="store_true")

    # 4. eval-t2
    p_t2 = sub.add_parser("eval-t2", help="Evaluate 4-arm blind exam results (TEACH-5 T2 + worst-case sensitivity)")
    p_t2.add_argument("--attempts-jsonl", type=Path, required=True)
    p_t2.add_argument("--goals-meta-jsonl", type=Path, required=True)
    p_t2.add_argument("--max-infra-retries", type=int, default=MAX_INFRA_RETRIES)
    p_t2.add_argument("--alpha", type=float, default=T2_ALPHA)
    p_t2.add_argument("--allow-incomplete-goals", action="store_true")
    p_t2.add_argument("--out-json", type=Path, default=None)

    # 5. build-gen-splits
    p_gs = sub.add_parser("build-gen-splits", help="Build manual G2/G3 + matched Mathlib G2_ctrl/G3_ctrl splits")
    p_gs.add_argument("--base-train-jsonl", type=Path, required=True)
    p_gs.add_argument("--new-proved-theorems-jsonl", type=Path, required=True)
    p_gs.add_argument("--new-proved-haves-jsonl", type=Path, default=None)
    p_gs.add_argument("--mathlib-reservoir-theorems-jsonl", type=Path, required=True)
    p_gs.add_argument("--mathlib-reservoir-haves-jsonl", type=Path, default=None)
    p_gs.add_argument("--t3-eval-manifest-json", type=Path, required=True)
    p_gs.add_argument("--exam-goals-manifest-json", type=Path, default=None)
    p_gs.add_argument("--generation", default="G2", choices=("G2", "G3"))
    p_gs.add_argument("--cumulative-added-theorems", type=int, default=None)
    p_gs.add_argument("--seed", type=int, default=20270101)
    p_gs.add_argument("--batch-size", type=int, default=64)
    p_gs.add_argument("--lr", type=float, default=1e-3)
    p_gs.add_argument("--hard-negatives", type=int, default=4)
    p_gs.add_argument("--total-steps", type=int, default=1000)
    p_gs.add_argument("--out-dir", type=Path, default=None)

    # 6. eval-t3
    p_t3 = sub.add_parser("eval-t3", help="Evaluate T3 generations (G3 vs G1 and G3_ctrl on frozen candidate index)")
    p_t3.add_argument("--scores-json", type=Path, required=True)
    p_t3.add_argument("--n-boot", type=int, default=10000)
    p_t3.add_argument("--seed", type=int, default=20270101)
    p_t3.add_argument("--out-json", type=Path, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.cmd == "calibrate-gate":
        return _cmd_calibrate_gate(args)
    if args.cmd == "freeze-manifest":
        return _cmd_freeze_manifest(args)
    if args.cmd == "verify-freeze":
        return _cmd_verify_freeze(args)
    if args.cmd == "eval-t2":
        return _cmd_eval_t2(args)
    if args.cmd == "build-gen-splits":
        return _cmd_build_gen_splits(args)
    if args.cmd == "eval-t3":
        return _cmd_eval_t3(args)
    parser.error(f"Unknown command: {args.cmd}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
