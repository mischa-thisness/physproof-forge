#!/usr/bin/env python3
"""ENGINE-1 Round 7: 40-Goal Benchmark Ablation & Pre-Registered Head-to-Head Harness.

Pure Python >= 3.10 standard-library module (`dependencies = []`,
`KERNEL_AUTHORITY == 0`, `AUTONOMOUS_RSI_DEFAULT_ENABLED == False`,
`SUB_NEON_OPEN_WEIGHTS_DISABLED == True`).

Reusable identically by:
  - Stage A (Practice-Half One-Change-at-a-Time Ablation on the 20 `practice` goals
    strictly via `forge.benchmark40.get_practice_goals()`), and
  - Stage B (Blind Referee single-shot head-to-head evaluation on the 20 sealed
    `held_out_test` goals via `forge.benchmark40.get_held_out_test_goals(sealed_eval_ack=True)`).

Implements:
  1. Single-file stock Lean `v4.37.0` verifier (`Benchmark40LeanVerifier`) with:
     - zero `lake build` invocations (uses cached `LEAN_PATH` from a read-only
       hydrated `PhysProof` `.lake` workspace + optional shared slot lock),
     - fail-closed static forbidden-token scan (`sorry`, `sorryAx`, `admit`, `axiom`,
       `native_decide`, `bv_decide`, `trustedArith`, `unsafe`, `implemented_by`,
       `csimp`, `@[extern]`, `partial`, `debug.skipKernelTC`, `prelude`,
       `Lean.ofReduceBool`, `Lean.trustCompiler`, `set_option`, etc.),
     - exact statement-header preservation (exact `imports`, exact `context_lines`,
       exact `close_namespaces`, pinned theorem `statement_header_sha256`, zero extra
       top-level declarations/commands),
     - multiline-safe strict `#print axioms <full_decl_name>` verification enforcing
       `axioms == []` for `zero_axiom` and `axioms <= {propext, Classical.choice, Quot.sound}`
       (zero `sorryAx`) for `standard`,
     - deterministic `utf8/4` token accounting and verbatim `compiler_only_repair`
       prompts via `forge.engine_runner.build_compiler_only_repair_prompt`;
  2. Three clean, toggleable, target-agnostic engine components (zero source-file leakage):
     - `lessons`: tier-conditional general lessons block (`zero_axiom` anti-`propext`
       rules vs `standard` Lean v4.37.0 Mathlib name & error-repair rules),
     - `compiled_search`: read-only public declaration-signature search strictly across
       `goal.imports` (refusing `goal.source_file`, `goal.source_module`, `Validation/`,
       `ThirdParty/`, and `goal.theorem_name`, and stripping all `theorem`/`lemma` proof
       bodies; top `K = 12` ranked by identifier overlap with `goal.statement_code`),
     - `counterexample_first`: concise pre-proof concrete boundary-case sanity check;
  3. Exact paired statistics (`exact_mcnemar_two_sided` on final and cold Round-1 solve
     rates, paired token/attempt ratios, Wilcoxon signed-rank summary) and fail-closed
     receipt & anti-leakage validation (`validate_engine1_receipt`).
"""
from __future__ import annotations

import argparse
from collections import deque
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
from typing import Any, Mapping, Sequence

from forge.benchmark40 import (
    DEFAULT_MANIFEST_PATH,
    Benchmark40Goal,
    get_held_out_test_goals,
    get_practice_goals,
    load_benchmark40_manifest,
)
from forge.engine_loop import (
    AUTONOMOUS_RSI_DEFAULT_ENABLED,
    KERNEL_AUTHORITY,
    SUB_NEON_OPEN_WEIGHTS_DISABLED,
    TRUST_TIER_CLASS_C,
    assert_autonomous_rsi_allowed,
    estimate_tokens_utf8_div4,
    scrub_local_paths,
)
from forge.engine_runner import (
    _shared_lean_slot_lock,
    build_compiler_only_repair_prompt,
    build_expected_compiler_only_repair_prompt,
    exact_mcnemar_two_sided,
    format_raw_compiler_diagnostics,
    locate_stock_lean_toolchain_bin,
)
from forge.prover_swarm import (
    DEFAULT_STOCK_LEAN_VERSION,
    StatementPinViolationError,
    normalize_statement_header,
    strip_lean_comments,
)
from forge.slean_repl_prober import STANDARD_AXIOMS, ZERO_AXIOMS
from guards.benchmark40_guard import (
    ALLOWED_DIFFICULTIES,
    HELD_OUT_SPLIT_SHA256,
    MANIFEST_SHA256,
    PRACTICE_SPLIT_SHA256,
    HeldOutSplitLeakageError,
    guard_practice_cache_write,
)
from guards.model_policy import (
    DEFAULT_PHYSPROOF_MODEL,
    ModelPolicyViolationError,
    assert_physproof_model_allowed,
)
from guards.pple_receipt import assert_zero_pii

SCHEMA_ENGINE1_CONFIG: str = "physproof-engine1-benchmark40-config/v1"
SCHEMA_ENGINE1_PROMPTS: str = "physproof-engine1-benchmark40-prompts/v1"
SCHEMA_ENGINE1_ATTEMPT: str = "physproof-engine1-benchmark40-attempt/v1"
SCHEMA_ENGINE1_COMPARISON: str = "physproof-engine1-benchmark40-comparison/v1"
SCHEMA_ENGINE1_RECEIPT: str = "physproof-engine1-benchmark40-receipt/v1"

REQUIRED_MODEL_ID: str = DEFAULT_PHYSPROOF_MODEL  # "Gemini Neon (XHigh)"
ALLOWED_SPLITS: tuple[str, ...] = ("practice", "held_out_test")
ALLOWED_COMPONENTS: tuple[str, ...] = ("lessons", "compiled_search", "counterexample_first")

DEFAULT_SEARCH_TOP_K: int = 12
DEFAULT_SEARCH_MAX_DEPTH: int = 3
DEFAULT_LEAN_TIMEOUT_S: int = 90
DEFAULT_ALPHA: float = 0.05

# Pre-registered Stage-B constants (frozen after Stage-A practice ablation before Stage-B starts).
# Token budgets calibrated empirically from the 20 practice goals (max 2-round frontier goal = 45,840 tok).
STAGE_B_PROTOCOL_ID: str = "r7-engine1-benchmark40-heldout-v1"
STAGE_B_MAX_ROUNDS: int = 3
STAGE_B_TOKEN_BUDGET_PER_GOAL: int = 120_000
STAGE_B_TOTAL_TOKEN_BUDGET: int = 1_200_000
STAGE_B_LEAN_TIMEOUT_S: int = 90
STAGE_B_ALPHA: float = 0.05

# Forbidden Lean tokens checked fail-closed on comment-stripped candidate code.
FORBIDDEN_CANDIDATE_TOKENS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sorry", re.compile(r"\bsorry\b")),
    ("sorryAx", re.compile(r"\bsorryAx\b")),
    ("admit", re.compile(r"\badmit\b")),
    ("axiom", re.compile(r"\baxiom\b")),
    ("native_decide", re.compile(r"\bnative_decide\b")),
    ("bv_decide", re.compile(r"\bbv_decide\b")),
    ("trustedArith", re.compile(r"\btrustedArith\b")),
    ("unsafe", re.compile(r"\bunsafe\b")),
    ("implemented_by", re.compile(r"\bimplemented_by\b")),
    ("csimp", re.compile(r"\bcsimp\b")),
    ("@[extern]", re.compile(r"@\[[^\]]*\bextern\b[^\]]*\]")),
    ("partial", re.compile(r"\bpartial\b")),
    ("debug.skipKernelTC", re.compile(r"\bdebug\.skipKernelTC\b")),
    ("prelude", re.compile(r"\bprelude\b")),
    ("Lean.ofReduceBool", re.compile(r"\bLean\.ofReduceBool\b")),
    ("Lean.trustCompiler", re.compile(r"\bLean\.trustCompiler\b")),
    ("set_option", re.compile(r"\bset_option\b")),
    ("run_cmd", re.compile(r"\brun_cmd\b")),
    ("run_tac", re.compile(r"\brun_tac\b")),
    ("trace_state", re.compile(r"\btrace_state\b")),
    ("logInfo", re.compile(r"\blogInfo\b")),
)

_LEAN_FENCE_RE = re.compile(r"```(?:lean4?|lean)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_IMPORT_LINE_RE = re.compile(r"^import\s+([A-Za-z0-9_.]+)\s*$")
_END_NS_RE = re.compile(r"^end\s+([A-Za-z0-9_.]+)\s*$")
_DECL_HEADER_LINE_RE = re.compile(
    r"^(?:@\[[^\]]+\]\s*)*(?:(private|protected|noncomputable|scoped|local)\s+)*"
    r"(theorem|lemma|def|abbrev|structure|inductive|class)\s+([A-Za-z_][A-Za-z0-9_'.]*)\b"
)
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_']*")

_STOP_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "theorem",
        "lemma",
        "def",
        "abbrev",
        "structure",
        "inductive",
        "class",
        "by",
        "sorry",
        "fun",
        "let",
        "in",
        "have",
        "show",
        "from",
        "where",
        "with",
        "match",
        "if",
        "then",
        "else",
        "do",
        "return",
        "Type",
        "Prop",
        "Sort",
        "Nat",
        "Int",
        "Real",
        "Complex",
        "Fin",
        "Set",
        "Filter",
        "Topology",
        "Fintype",
        "DecidableEq",
        "Nonempty",
        "True",
        "False",
        "And",
        "Or",
        "Not",
        "Eq",
        "Exists",
        "Forall",
        "of",
        "eq",
        "le",
        "lt",
        "ne",
        "add",
        "sub",
        "mul",
        "div",
        "pow",
        "sq",
        "zero",
        "one",
        "two",
        "pos",
        "nonneg",
        "neg",
        "exact",
        "apply",
        "rw",
        "simp",
        "intro",
        "rfl",
        "ext",
        "calc",
        "ring",
        "omega",
        "linarith",
        "nlinarith",
        "positivity",
        "proof",
        "omitted",
    }
)


class Engine1EvalError(ValueError):
    """Fail-closed exception for ENGINE-1 evaluation, anti-leakage, or receipt errors."""


@dataclass(frozen=True)
class ArmConfig:
    """Immutable configuration of one ENGINE-1 ablation or frozen Stage-B arm."""

    arm_id: str
    lessons: bool = False
    lessons_zero_axiom_only: bool = False
    compiled_search: bool = False
    counterexample_first: bool = False
    search_top_k: int = DEFAULT_SEARCH_TOP_K
    search_max_depth: int = DEFAULT_SEARCH_MAX_DEPTH
    search_expand_defs: bool = False

    def to_dict(self) -> dict[str, Any]:
        core = {
            "schema": SCHEMA_ENGINE1_CONFIG,
            "arm_id": self.arm_id,
            "lessons": bool(self.lessons),
            "lessons_zero_axiom_only": bool(self.lessons_zero_axiom_only),
            "compiled_search": bool(self.compiled_search),
            "counterexample_first": bool(self.counterexample_first),
            "search_top_k": int(self.search_top_k),
            "search_max_depth": int(self.search_max_depth),
            "search_expand_defs": bool(self.search_expand_defs),
        }
        canonical = json.dumps(core, sort_keys=True, separators=(",", ":"))
        core["config_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return core

    @property
    def config_sha256(self) -> str:
        return str(self.to_dict()["config_sha256"])


# Standard Stage-A ablation arms (one change at a time + practice-informed combo).
STANDARD_ARMS: dict[str, ArmConfig] = {
    "baseline": ArmConfig(arm_id="baseline"),
    "lessons": ArmConfig(arm_id="lessons", lessons=True),
    "compiled_search": ArmConfig(arm_id="compiled_search", compiled_search=True),
    "counterexample_first": ArmConfig(arm_id="counterexample_first", counterexample_first=True),
    "compiled_search_2hop_z0lessons": ArmConfig(
        arm_id="compiled_search_2hop_z0lessons",
        lessons=False,
        lessons_zero_axiom_only=True,
        compiled_search=True,
        counterexample_first=False,
        search_top_k=16,
        search_max_depth=DEFAULT_SEARCH_MAX_DEPTH,
        search_expand_defs=True,
    ),
    "lessons_search": ArmConfig(arm_id="lessons_search", lessons=True, compiled_search=True),
    "search_counterexample": ArmConfig(
        arm_id="search_counterexample",
        compiled_search=True,
        counterexample_first=True,
    ),
    "lessons_counterexample": ArmConfig(
        arm_id="lessons_counterexample",
        lessons=True,
        counterexample_first=True,
    ),
    "all_three": ArmConfig(
        arm_id="all_three",
        lessons=True,
        compiled_search=True,
        counterexample_first=True,
    ),
}

# Frozen Stage-B engine configuration selected strictly from Stage-A practice-half ablation
# (`14/20` final vs `10/20` baseline, `4-0` discordant pairs, `10/20` cold R1, `0.921x` tokens).
FROZEN_STAGE_B_ARM_ID: str = "compiled_search_2hop_z0lessons"
FROZEN_STAGE_B_ARM: ArmConfig = STANDARD_ARMS[FROZEN_STAGE_B_ARM_ID]
FROZEN_STAGE_B_CONFIG_SHA256: str = (
    "dc51f975eeb04357a7896a8f54d5e9bb644756fb155a794bf1ee5c5269f3585c"
)
if FROZEN_STAGE_B_ARM.config_sha256 != FROZEN_STAGE_B_CONFIG_SHA256:
    raise RuntimeError(
        "FROZEN_STAGE_B_CONFIG_SHA256 pin mismatch: frozen Stage-B arm was modified after freeze."
    )


def resolve_arm_config(arm_name: str) -> ArmConfig:
    key = str(arm_name or "").strip()
    if key == "frozen":
        return FROZEN_STAGE_B_ARM
    if key in STANDARD_ARMS:
        return STANDARD_ARMS[key]
    raise Engine1EvalError(
        f"Unknown arm {arm_name!r}; expected one of {sorted(STANDARD_ARMS.keys()) + ['frozen']}."
    )


def assert_strict_neon_xhigh(model_id: str) -> dict[str, Any]:
    """Fail-closed check enforcing canonical `Gemini Neon (XHigh)` under `standard` scope."""
    spec = assert_physproof_model_allowed(model_id, run_scope="standard")
    if spec.canonical_id != REQUIRED_MODEL_ID:
        raise ModelPolicyViolationError(
            f"ENGINE-1 requires exact canonical model {REQUIRED_MODEL_ID!r} (got {spec.canonical_id!r}).",
            reason_code="engine1_requires_neon_xhigh",
            model_id=str(model_id),
        )
    return spec.to_dict()


def full_decl_name(goal: Benchmark40Goal) -> str:
    """Resolve the fully qualified Lean declaration name for `#print axioms`."""
    ns_parts: list[str] = []
    for cl in goal.context_lines:
        s = cl.strip()
        if s.startswith("namespace "):
            parts = s.split()
            if len(parts) >= 2:
                ns_parts.append(parts[1])
    return ".".join(ns_parts + [goal.theorem_name]) if ns_parts else goal.theorem_name


def extract_lean_candidate_code(raw_text: str) -> str:
    """Extract raw Lean code cleanly from either plain Lean text or a single Markdown fence."""
    text = str(raw_text or "").strip()
    if not text:
        return ""
    m = _LEAN_FENCE_RE.search(text)
    if m:
        return m.group(1).strip() + "\n"
    return text + "\n"


def _find_top_level_assign(text: str) -> int:
    """Find first top-level `:=` outside delimiters, strings, and `let ... :=`."""
    depth = 0
    in_string = False
    in_let = 0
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
        elif depth == 0:
            if text[i : i + 4] == "let " and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
                in_let += 1
                i += 4
                continue
            if ch == ":" and text[i + 1] == "=":
                if in_let > 0:
                    in_let -= 1
                    i += 2
                    continue
                return i
        i += 1
    return -1


# ---------------------------------------------------------------------------
# Strict Multiline `#print axioms` Parser & Static Anti-Goodhart Gate
# ---------------------------------------------------------------------------
def parse_print_axioms_multiline_strict(text: str, decl_name: str) -> tuple[bool, list[str], str]:
    """Fail-closed multiline parser for Lean v4.37.0 `#print axioms <decl>` output.

    Handles Lean's line-wrapping of long axiom lists (`[propext,\n Classical.choice,\n Quot.sound]`)
    while still requiring EXACTLY ONE anchored declaration match (blocking spoofing).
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


def check_candidate_structure_and_pin(
    goal: Benchmark40Goal,
    candidate_code: str,
) -> dict[str, Any]:
    """Fail-closed static validation of forbidden tokens, exact imports/context, and pinned statement header."""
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

    # 1. Forbidden tokens check (on comment-stripped Lean code).
    for tok_name, rx in FORBIDDEN_CANDIDATE_TOKENS:
        if rx.search(cleaned):
            forbidden_hits.append(tok_name)
    if forbidden_hits:
        errors.append(f"forbidden_tokens:{','.join(forbidden_hits)}")
    else:
        gate_verdicts["prefilter_forbidden_tokens"] = "pass"

    # 2. Exact imports, context_lines, and closing namespaces check.
    non_empty_lines = [ln.rstrip() for ln in cleaned.splitlines() if ln.strip()]
    expected_imports = [f"import {m}" for m in goal.imports]
    expected_ctx = [c.strip() for c in goal.context_lines]
    expected_close = [f"end {ns}" for ns in goal.close_namespaces]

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
        errors.append(
            f"imports_mismatch:expected={expected_imports},got={cand_imports}"
        )

    # Also block any import of goal.source_module anywhere in the file.
    if goal.source_module and re.search(rf"\bimport\s+{re.escape(goal.source_module)}\b", cleaned):
        imp_ok = False
        errors.append(f"forbidden_self_import:{goal.source_module}")

    cand_ctx = [ln.strip() for ln in non_empty_lines[idx : idx + len(expected_ctx)]]
    if cand_ctx != expected_ctx:
        imp_ok = False
        errors.append(f"context_lines_mismatch:expected={expected_ctx},got={cand_ctx}")
    else:
        idx += len(expected_ctx)

    # Peel exact closing `end <ns>` lines from the bottom.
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

    # 3. Exact pinned theorem header & zero extra top-level declarations/commands.
    if imp_ok and idx < end_idx:
        body_block = "\n".join(non_empty_lines[idx:end_idx])
        try:
            decl_name, norm_hdr = normalize_statement_header(body_block)
            hdr_sha = hashlib.sha256(norm_hdr.encode("utf-8")).hexdigest()
            if decl_name != goal.theorem_name:
                errors.append(
                    f"theorem_name_mismatch:expected={goal.theorem_name},got={decl_name}"
                )
            elif hdr_sha != goal.statement_header_sha256:
                errors.append(
                    f"statement_header_sha256_mismatch:expected={goal.statement_header_sha256[:16]},"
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
        "forbidden_hits": forbidden_hits,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Engine Components (Target-Agnostic, Leakage-Free)
# ---------------------------------------------------------------------------
SHARED_TASK_HEADER_MARKER: str = "[ENGINE1_BENCHMARK40_SHARED_TASK_V1]"

LESSONS_ZERO_AXIOM_BLOCK: str = """[ENGINE_COMPONENT:LESSONS_ZERO_AXIOM]
General Lean v4.37.0 pure-CIC_0 (`zero_axiom`) proving rules:
- `#print axioms` MUST be strictly empty (`[]`): `propext`, `Classical.choice`, and `Quot.sound` are ALL forbidden.
- Avoid `simp`, `omega`, `by_contra`, `Classical.*`, and `Init` lemmas that pull in `propext` (notably `Nat.add_mul`, `Nat.mul_assoc`, `Nat.succ_ne_zero`, `Nat.add_left_cancel`, `Nat.le_antisymm`, `eq_iff_iff`, `Int.le_antisymm`).
- Prove using explicit structural recursion (`let rec`), `match`, `cases`, `induction`, `congrArg`, `Eq.rec`, `Eq.trans`, `Eq.symm`, `Nat.rec`, `Int.ofNat`/`Int.negSucc` pattern matching, and `ZeroAxiomKit` helpers already in scope.
- Use `decide` only on closed concrete facts whose decidability proof does not pull `propext`.
- Put any needed helper lemmas strictly inside the theorem body via `have` or `let rec` (never add top-level declarations outside the pinned theorem).
"""

LESSONS_STANDARD_BLOCK: str = """[ENGINE_COMPONENT:LESSONS_STANDARD]
General Lean v4.37.0 + Mathlib proving & error-repair rules:
- Common Mathlib v4.37.0 renames (avoid stale names):
  - `smul_apply`, `add_apply`, `sub_apply`, `neg_apply`, `zero_apply`, `sum_apply` (without `ContinuousLinearMap.` prefix); `one_apply_eq_self`, `mul_apply_eq_comp`.
  - `PiLp.single_apply`, `PiLp.norm_single`, `PiLp.proj_apply` (not `EuclideanSpace.*`).
  - `…_finsetSum` (`MeasureTheory.integral_finsetSum`, `continuous_finsetSum`, etc., not `…_finset_sum`).
  - `Set.sdiff_eq_empty` / `Set.sdiff_…` (not `Set.diff_…`).
  - `mul_le_mul_iff_of_pos_left` for `c * a ≤ c * b ↔ a ≤ b` (`mul_le_mul_left` multiplies on the right).
  - `Finset.card_filter_add_card_filter_not`; `IsClosed.submodule_topologicalClosure_eq`; `div_le_iff₀`, `Real.exp_lt_one_iff`, `mul_eq_one_comm`.
- Repair discipline:
  - When `rw` finds nothing despite matching surface syntax, align coercions, `Fin` indices, or `let`-bindings with `show`, `change`, or a typed `have`.
  - Replace failing bare `simp` with explicit `simp only [...]`; pass product facts (`mul_pos`, `sq_nonneg`) to `nlinarith [...]` after clearing denominators with `field_simp` or `ne_of_gt`.
  - State explicit types/measures/σ-algebras on intermediate `have` blocks in calculus, integrability, or continuity proofs to prevent metavariable stalls.
  - Before `positivity`/`norm_num` on heavy expressions, abstract subterms with `generalize` or a named `have`.
  - Put all helper steps strictly inside the theorem body via `have`/`let`/`suffices` (no extra top-level declarations).
"""

COUNTEREXAMPLE_FIRST_BLOCK: str = """[ENGINE_COMPONENT:COUNTEREXAMPLE_FIRST]
Pre-proof concrete boundary & counterexample check (perform silently before writing the Lean proof; do NOT add extra top-level declarations or comments that alter the pinned file structure):
1. Instantiate the smallest concrete boundary case (`n = 0, 1`, `x = 0` or `1`, `α = Fin 1` or `Fin 2`, `d = 1`, `a = b = 0`, trivial unitary/identity operator, etc.) and verify why the statement holds and where equality or domain boundaries become tight.
2. Check what happens if any single hypothesis is weakened or dropped — identify the exact role each hypothesis plays so none is overlooked or misapplied.
3. From that boundary check, decide the clean proof skeleton (direct definition unfolding + algebraic rewrite, structural induction/recursion on the minimal index, or monotonicity/limit sandwich) BEFORE emitting the complete Lean 4 file.
"""


def build_shared_task_prompt(goal: Benchmark40Goal) -> str:
    """Build the exact shared Round-1 task prompt identical across baseline and all engine arms."""
    if goal.tier == "zero_axiom":
        axiom_rule = (
            "Axiom tier: `zero_axiom` (pure CIC_0). `#print axioms` MUST be strictly empty `[]`. "
            "`propext`, `Classical.choice`, `Quot.sound`, and `sorryAx` are ALL forbidden."
        )
    else:
        axiom_rule = (
            "Axiom tier: `standard`. `#print axioms` MUST be a subset of "
            "`{propext, Classical.choice, Quot.sound}` with zero `sorryAx`."
        )

    stub = goal.render_lean_stub().rstrip()
    prompt = (
        f"{SHARED_TASK_HEADER_MARKER}\n"
        f"Goal ID: {goal.goal_id}\n"
        f"Difficulty: {goal.difficulty} | Area: {goal.area} | Theorem: {goal.theorem_name}\n"
        f"{axiom_rule}\n"
        f"Output requirements (enforced mechanically by stock Lean v4.37.0):\n"
        f"- Return ONLY the complete Lean 4 file replacing `sorry` with a full proof.\n"
        f"- Preserve the EXACT `import` lines, `context_lines`, pinned theorem header, and closing `end` lines verbatim.\n"
        f"- Do NOT add extra `import`s, extra top-level declarations (`lemma`/`def`/`axiom`/`instance`/`variable`), or `set_option`.\n"
        f"- Forbidden tokens: `sorry`, `admit`, `axiom`, `native_decide`, `bv_decide`, `trustedArith`, "
        f"`unsafe`, `implemented_by`, `csimp`, `@[extern]`, `partial`, `debug.skipKernelTC`, `prelude`.\n"
        f"- Place any helper steps inside the theorem proof body via `have`, `let`, `let rec`, or `suffices`.\n\n"
        f"Lean 4 stub to prove:\n"
        f"```lean\n{stub}\n```\n"
    )
    assert_zero_pii(prompt, context=f"shared_task_prompt:{goal.goal_id}")
    return prompt


def build_lessons_block(tier: str) -> str:
    """Return the tier-conditional general lessons block (`zero_axiom` vs `standard`)."""
    if tier == "zero_axiom":
        return LESSONS_ZERO_AXIOM_BLOCK.strip() + "\n"
    if tier == "standard":
        return LESSONS_STANDARD_BLOCK.strip() + "\n"
    raise Engine1EvalError(f"Unsupported tier {tier!r} for lessons block.")


def build_counterexample_first_block() -> str:
    """Return the target-agnostic pre-proof concrete boundary-check block."""
    return COUNTEREXAMPLE_FIRST_BLOCK.strip() + "\n"


# ---------------------------------------------------------------------------
# Component 2: Anti-Leakage Read-Only Compiled-Imports Declaration Search
# ---------------------------------------------------------------------------
def _extract_statement_identifiers(statement_code: str, theorem_name: str) -> tuple[list[str], set[str]]:
    """Extract ordered distinctive identifiers from `statement_code` (excluding theorem_name and stopwords)."""
    cleaned = strip_lean_comments(statement_code)
    assign_idx = _find_top_level_assign(cleaned)
    header = cleaned[:assign_idx] if assign_idx >= 0 else cleaned
    raw_tokens = _IDENT_RE.findall(header)
    ordered: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        if tok == theorem_name or tok in _STOP_IDENTIFIERS:
            continue
        if len(tok) <= 1 and tok.islower():
            continue
        if tok not in seen:
            seen.add(tok)
            ordered.append(tok)
    if not ordered:
        # Fallback when statement uses only core type names (e.g., `Nat`, `Int`, `Fin`).
        for tok in raw_tokens:
            if tok == theorem_name or len(tok) <= 1:
                continue
            if tok in ("Nat", "Int", "Fin", "Real", "Complex", "List", "Bool", "Finset"):
                if tok not in seen:
                    seen.add(tok)
                    ordered.append(tok)
    return ordered, seen


def _parse_public_declarations_no_proof_bodies(
    lean_text: str,
    *,
    module_name: str,
    excluded_decl_name: str,
    max_def_chars: int = 320,
    max_thm_chars: int = 280,
) -> list[dict[str, Any]]:
    """Extract public `theorem`/`lemma`/`def`/`abbrev`/`structure`/`inductive`/`class` signatures.

    Strictly strips ALL proof bodies after top-level `:=` for `theorem`/`lemma`.
    Skips `private` declarations and any declaration matching `excluded_decl_name`.
    """
    cleaned = strip_lean_comments(lean_text)
    lines = cleaned.splitlines()
    decls: list[dict[str, Any]] = []
    n = len(lines)
    i = 0
    while i < n:
        ln = lines[i]
        # Top-level declarations start at column 0 (no leading indentation).
        if not ln or ln[0].isspace():
            i += 1
            continue
        m = _DECL_HEADER_LINE_RE.match(ln)
        if not m:
            i += 1
            continue
        vis = (m.group(1) or "").strip()
        kind = m.group(2).strip()
        name = m.group(3).strip()
        if vis == "private" or name == excluded_decl_name or name.endswith(f".{excluded_decl_name}"):
            i += 1
            continue

        # Collect lines belonging to this declaration until the next column-0 declaration/command or blank gap.
        buf = [ln.strip()]
        j = i + 1
        while j < n and len(buf) < 18:
            nxt = lines[j]
            if not nxt.strip():
                break
            if not nxt[0].isspace():
                break
            buf.append(nxt.strip())
            j += 1
        raw_chunk = " ".join(buf)

        if kind in ("theorem", "lemma"):
            assign_idx = _find_top_level_assign(raw_chunk)
            sig = raw_chunk[:assign_idx].strip() if assign_idx >= 0 else raw_chunk.strip()
            if len(sig) > max_thm_chars:
                sig = sig[: max_thm_chars - 3].rstrip() + "..."
        else:
            # Strip any embedded tactic proofs (`:= by ...`) inside `def`/`structure` fields.
            sig = re.sub(r":=\s*by\b.*$", ":= <proof omitted>", raw_chunk.strip())
            if len(sig) > max_def_chars:
                sig = sig[: max_def_chars - 3].rstrip() + "..."

        # Extra defensive check: ensure zero proof tactics leaked into theorem/lemma signatures.
        if kind in ("theorem", "lemma") and ":=" in sig:
            sig = sig.split(":=", 1)[0].strip()

        decls.append(
            {
                "module": module_name,
                "kind": kind,
                "name": name,
                "signature": sig,
            }
        )
        i = j
    return decls


def _extract_module_imports(lean_text: str) -> list[str]:
    """Extract `import <Mod>` statements from the header of a Lean file."""
    out: list[str] = []
    for raw in lean_text.splitlines():
        s = raw.strip()
        if not s or s.startswith("--"):
            continue
        m = _IMPORT_LINE_RE.match(s)
        if m:
            out.append(m.group(1))
        elif out:
            break
    return out


def _resolve_module_source_path(
    module_name: str,
    *,
    physproof_src_dir: Path | None,
    mathlib_src_dir: Path | None,
) -> tuple[Path | None, str]:
    """Resolve `PhysProof.*` or `Mathlib.*` module name to its read-only `.lean` source file."""
    rel = Path(*module_name.split(".")).with_suffix(".lean")
    if module_name.startswith("PhysProof.") and physproof_src_dir is not None:
        cand = physproof_src_dir / rel
        if cand.is_file():
            return cand, "physproof"
    if module_name.startswith("Mathlib.") and mathlib_src_dir is not None:
        cand = mathlib_src_dir / rel
        if cand.is_file():
            return cand, "mathlib"
    return None, ""


def search_imported_declarations(
    goal: Benchmark40Goal,
    *,
    physproof_src_dir: Path | None,
    mathlib_src_dir: Path | None = None,
    top_k: int = DEFAULT_SEARCH_TOP_K,
    max_depth: int = DEFAULT_SEARCH_MAX_DEPTH,
    expand_defs: bool = False,
) -> dict[str, Any]:
    """Read-only declaration-signature search strictly across `goal.imports` (anti-leakage enforced).

    Hard invariants:
      - NEVER opens `goal.source_file` or `goal.source_module` (fails closed if ever encountered).
      - NEVER opens `PhysProof/Validation/*` or `PhysProof/ThirdParty/*`.
      - NEVER includes any declaration matching `goal.theorem_name`.
      - Strips ALL proof bodies from every `theorem`/`lemma` declaration (and `:= by` inside `def`).
      - Ranks top `K` public declarations deterministically by identifier overlap with `goal.statement_code`.
      - When `expand_defs=True`, runs a second pass strictly over the ALREADY-SCANNED declarations
        expanding identifiers from the top matched `def`/`abbrev`/`structure` signatures (e.g.,
        unfolding a wrapper `def` or named `Prop` predicate to surface theorems proving/using it).
    """
    ordered_ids, id_set = _extract_statement_identifiers(goal.statement_code, goal.theorem_name)
    forbidden_rel = goal.source_file.replace("\\", "/").strip()
    forbidden_mod = goal.source_module.strip()
    direct_imports = {imp.strip() for imp in goal.imports}

    queue: deque[tuple[str, int]] = deque()
    visited: set[str] = set()
    for imp in goal.imports:
        imp_clean = imp.strip()
        if imp_clean == forbidden_mod:
            raise Engine1EvalError(
                f"Anti-leakage violation: goal {goal.goal_id!r} directly imports its own source_module {forbidden_mod!r}."
            )
        queue.append((imp_clean, 0))

    scanned_modules: list[str] = []
    all_decls: list[tuple[dict[str, Any], int, str]] = []
    candidates: list[tuple[float, str, str, dict[str, Any]]] = []

    while queue:
        mod, depth = queue.popleft()
        if mod in visited:
            continue
        if mod == forbidden_mod:
            continue
        if mod.startswith("PhysProof.Validation.") or mod.startswith("PhysProof.ThirdParty."):
            continue
        visited.add(mod)

        src_path, origin = _resolve_module_source_path(
            mod,
            physproof_src_dir=physproof_src_dir,
            mathlib_src_dir=mathlib_src_dir,
        )
        if src_path is None:
            continue

        # Defensive path check against `goal.source_file`.
        norm_src = src_path.as_posix()
        if forbidden_rel and norm_src.endswith(forbidden_rel):
            raise Engine1EvalError(
                f"Anti-leakage violation: compiled_search attempted to open goal.source_file {forbidden_rel!r}."
            )

        try:
            text = src_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        scanned_modules.append(mod)

        # Follow transitive `PhysProof.*` imports strictly up to `max_depth` (never `Mathlib` deep fanout).
        if origin == "physproof" and depth < max_depth:
            for sub_imp in _extract_module_imports(text):
                if (
                    sub_imp.startswith("PhysProof.")
                    and sub_imp not in visited
                    and sub_imp != forbidden_mod
                    and not sub_imp.startswith("PhysProof.Validation.")
                    and not sub_imp.startswith("PhysProof.ThirdParty.")
                ):
                    queue.append((sub_imp, depth + 1))

        decls = _parse_public_declarations_no_proof_bodies(
            text,
            module_name=mod,
            excluded_decl_name=goal.theorem_name,
        )
        for d in decls:
            all_decls.append((d, depth, origin))
            dname = d["name"]
            short_name = dname.split(".")[-1]
            sig_idents = set(_IDENT_RE.findall(d["signature"])) - _STOP_IDENTIFIERS
            score = 0.0

            # 1. Exact definition / symbol match to goal statement identifiers.
            if short_name in id_set or dname in id_set:
                score += 120.0 if d["kind"] in ("def", "abbrev", "structure", "inductive", "class") else 55.0

            # 2. Compound-name component match (e.g. `su2Character_eq_...`, `tvDist_...`, `pi_div_four`).
            name_lower = short_name.lower()
            for sym in ordered_ids:
                sym_l = sym.lower()
                if len(sym_l) >= 2 and (
                    sym_l == name_lower
                    or name_lower.startswith(sym_l + "_")
                    or f"_{sym_l}_" in f"_{name_lower}_"
                ):
                    score += 22.0

            # 3. Signature identifier overlap.
            shared = id_set & sig_idents
            score += 5.0 * len(shared)

            if score <= 0.0:
                continue

            # 4. Priority boosts for direct imports & PhysProof library definitions.
            if depth == 0:
                score += 10.0
            elif depth == 1:
                score += 4.0
            if origin == "physproof":
                score += 12.0
            if d["kind"] in ("def", "abbrev", "structure", "inductive"):
                score += 6.0

            candidates.append((score, mod, dname, {**d, "depth": depth, "origin": origin, "score": round(score, 2)}))

    # Deterministic ranking: highest score first, then depth, module, name.
    candidates.sort(key=lambda item: (-item[0], item[3]["depth"], item[1], item[2]))

    pass1_limit = min(10, top_k) if expand_defs else top_k
    selected: list[dict[str, Any]] = []
    seen_sigs: set[tuple[str, str]] = set()
    for _score, mod, dname, rec in candidates:
        key = (mod, dname)
        if key in seen_sigs:
            continue
        seen_sigs.add(key)
        selected.append(rec)
        if len(selected) >= pass1_limit:
            break

    expanded_query_ids: list[str] = []
    if expand_defs and len(selected) < top_k:
        exp_set: set[str] = set()
        for h in selected[:6]:
            if h["kind"] in ("def", "abbrev", "structure", "inductive", "class"):
                sn = h["name"].split(".")[-1]
                if sn not in _STOP_IDENTIFIERS and sn != goal.theorem_name and len(sn) >= 3:
                    exp_set.add(sn)
                # Extract RHS distinctive identifiers from exact-matched definitions/abbrevs.
                if sn in id_set or h["name"] in id_set:
                    for tok in _IDENT_RE.findall(h["signature"]):
                        if tok not in _STOP_IDENTIFIERS and tok != goal.theorem_name and len(tok) >= 4:
                            exp_set.add(tok)
        exp_set -= id_set
        expanded_query_ids = sorted(exp_set)

        if exp_set:
            pass2_candidates: list[tuple[float, str, str, dict[str, Any]]] = []
            for d, depth, origin in all_decls:
                mod = d["module"]
                dname = d["name"]
                if (mod, dname) in seen_sigs:
                    continue
                short_name = dname.split(".")[-1]
                sig_idents = set(_IDENT_RE.findall(d["signature"])) - _STOP_IDENTIFIERS
                sc = 0.0
                if short_name in exp_set or dname in exp_set:
                    sc += 95.0 if d["kind"] in ("def", "abbrev", "structure", "inductive", "class") else 55.0
                name_lower = short_name.lower()
                for sym in expanded_query_ids:
                    sl = sym.lower()
                    if len(sl) >= 4 and (
                        sl == name_lower
                        or name_lower.startswith(sl + "_")
                        or f"_{sl}_" in f"_{name_lower}_"
                    ):
                        sc += 26.0
                shared2 = exp_set & sig_idents
                sc += 18.0 * len(shared2)
                if sc <= 0.0:
                    continue
                if mod in direct_imports:
                    sc += 14.0
                elif depth == 1:
                    sc += 4.0
                if origin == "physproof":
                    sc += 12.0
                pass2_candidates.append(
                    (sc, mod, dname, {**d, "depth": depth, "origin": origin, "score": round(sc, 2), "pass": 2})
                )
            pass2_candidates.sort(key=lambda item: (-item[0], item[3]["depth"], item[1], item[2]))
            for _sc, mod, dname, rec in pass2_candidates:
                key = (mod, dname)
                if key in seen_sigs:
                    continue
                seen_sigs.add(key)
                selected.append(rec)
                if len(selected) >= top_k:
                    break

        # If expansion still left free slots, backfill deterministically from Pass-1 tail.
        if len(selected) < top_k:
            for _score, mod, dname, rec in candidates:
                key = (mod, dname)
                if key in seen_sigs:
                    continue
                seen_sigs.add(key)
                selected.append(rec)
                if len(selected) >= top_k:
                    break

    return {
        "goal_id": goal.goal_id,
        "top_k": top_k,
        "max_depth": max_depth,
        "expand_defs": bool(expand_defs),
        "source_file_excluded": True,
        "source_module_excluded": True,
        "proof_bodies_stripped": True,
        "scanned_module_count": len(scanned_modules),
        "scanned_modules": scanned_modules,
        "query_identifiers": ordered_ids[:24],
        "expanded_identifiers": expanded_query_ids[:24],
        "hits": selected,
    }


def format_compiled_search_block(search_result: Mapping[str, Any]) -> str:
    """Render top-K imported declaration signatures cleanly for prompt inclusion."""
    hits = list(search_result.get("hits") or ())
    top_k = int(search_result.get("top_k", DEFAULT_SEARCH_TOP_K))
    lines = [
        f"[ENGINE_COMPONENT:COMPILED_IMPORT_SEARCH top_k={top_k} hits={len(hits)} "
        f"scanned_modules={int(search_result.get('scanned_module_count', 0))} proof_bodies_stripped=true]",
        "Relevant public declarations from the goal's declared imports (definitions & theorem signatures only; zero proof bodies):",
    ]
    if not hits:
        lines.append("(No matching imported declarations found.)")
    else:
        for idx, h in enumerate(hits, start=1):
            lines.append(f"{idx}. [{h['module']}] {h['signature']}")
    block = "\n".join(lines) + "\n"
    assert_zero_pii(block, context=f"compiled_search_block:{search_result.get('goal_id')}")
    return block


def build_round1_prompt(
    goal: Benchmark40Goal,
    arm: ArmConfig,
    *,
    physproof_src_dir: Path | None = None,
    mathlib_src_dir: Path | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build a Round-1 prompt for `(goal, arm)` plus zero-PII component metadata."""
    parts = [build_shared_task_prompt(goal).rstrip()]
    meta: dict[str, Any] = {
        "arm_id": arm.arm_id,
        "config_sha256": arm.config_sha256,
        "lessons_enabled": bool(arm.lessons),
        "lessons_zero_axiom_only": bool(arm.lessons_zero_axiom_only),
        "compiled_search_enabled": bool(arm.compiled_search),
        "search_expand_defs": bool(arm.search_expand_defs),
        "counterexample_first_enabled": bool(arm.counterexample_first),
    }

    if arm.lessons or (arm.lessons_zero_axiom_only and goal.tier == "zero_axiom"):
        parts.append(build_lessons_block(goal.tier).rstrip())

    if arm.compiled_search:
        sr = search_imported_declarations(
            goal,
            physproof_src_dir=physproof_src_dir,
            mathlib_src_dir=mathlib_src_dir,
            top_k=arm.search_top_k,
            max_depth=arm.search_max_depth,
            expand_defs=arm.search_expand_defs,
        )
        parts.append(format_compiled_search_block(sr).rstrip())
        meta["compiled_search_meta"] = {
            "scanned_module_count": sr["scanned_module_count"],
            "hit_count": len(sr["hits"]),
            "expand_defs": bool(sr.get("expand_defs", False)),
            "source_file_excluded": sr["source_file_excluded"],
            "source_module_excluded": sr["source_module_excluded"],
            "proof_bodies_stripped": sr["proof_bodies_stripped"],
            "hit_modules": sorted({str(h["module"]) for h in sr["hits"]}),
        }

    if arm.counterexample_first:
        parts.append(build_counterexample_first_block().rstrip())

    prompt = "\n\n".join(parts) + "\n"

    # Hard anti-leakage assertion: source_file, `import source_module`, and `[source_module]` search hits must NEVER appear.
    if (
        goal.source_file in prompt
        or f"import {goal.source_module}" in prompt
        or f"[{goal.source_module}]" in prompt
    ):
        raise Engine1EvalError(
            f"Anti-leakage violation: goal source_file/source_module leaked into prompt for {goal.goal_id!r}."
        )
    assert_zero_pii(prompt, context=f"round1_prompt:{arm.arm_id}:{goal.goal_id}")
    return prompt, meta


# ---------------------------------------------------------------------------
# Real Single-File Lean v4.37.0 Verifier (NO `lake build`)
# ---------------------------------------------------------------------------
def default_physproof_env_dir() -> Path:
    """Resolve the default read-only hydrated `PhysProof` `.lake` workspace."""
    env_override = os.environ.get("ENGINE1_PHYSPROOF_ENV_DIR", "").strip()
    if env_override:
        return Path(env_override)
    cand = Path.home() / ".cache" / "physproof-r7" / "wt" / "assume-5"
    if cand.is_dir():
        return cand
    return Path.home() / "Projects" / "PhysProof"


def default_physproof_src_dir() -> Path:
    """Resolve the default read-only `PhysProof` source directory for `compiled_search`."""
    env_override = os.environ.get("ENGINE1_PHYSPROOF_SRC_DIR", "").strip()
    if env_override:
        return Path(env_override)
    cand = Path.home() / ".cache" / "physproof-r7" / "wt" / "assume-5"
    if (cand / "PhysProof").is_dir():
        return cand
    return Path.home() / "Projects" / "PhysProof"


def default_mathlib_src_dir() -> Path | None:
    """Resolve the default read-only Mathlib `.lean` source root if present."""
    env_override = os.environ.get("ENGINE1_MATHLIB_SRC_DIR", "").strip()
    if env_override:
        p = Path(env_override)
        return p if p.is_dir() else None
    for cand in (
        Path.home() / ".cache" / "physproof-r5" / "base-lake" / "packages" / "mathlib",
        Path.home() / ".cache" / "physproof-r6" / "base-lake" / "packages" / "mathlib",
        default_physproof_env_dir() / ".lake" / "packages" / "mathlib",
    ):
        if (cand / "Mathlib").is_dir():
            return cand
    return None


def default_r6_lock_dir() -> Path | None:
    cand = Path.home() / ".cache" / "physproof-r6" / "locks"
    return cand if cand.is_dir() else None


def default_tmpdir() -> Path:
    env_tmp = os.environ.get("TMPDIR", "").strip()
    if env_tmp:
        p = Path(env_tmp)
        p.mkdir(parents=True, exist_ok=True)
        return p
    cand = Path.home() / ".cache" / "physproof-r7" / "tmp"
    if cand.parent.is_dir():
        cand.mkdir(parents=True, exist_ok=True)
        return cand
    return Path(tempfile.gettempdir())


@dataclass
class Benchmark40LeanVerifier:
    """Single-file stock Lean `v4.37.0` verifier using cached `LEAN_PATH` (zero `lake build`)."""

    physproof_env_dir: Path
    lean_version: str = DEFAULT_STOCK_LEAN_VERSION
    timeout_s: int = DEFAULT_LEAN_TIMEOUT_S
    lock_dir: Path | None = None
    tmpdir: Path | None = None
    _cached_lean_path: str | None = None
    _cached_lean_bin: Path | None = None

    def _ensure_lean_env(self) -> tuple[Path, str]:
        if self._cached_lean_bin is not None and self._cached_lean_path is not None:
            return self._cached_lean_bin, self._cached_lean_path

        lean_bin, _, _ = locate_stock_lean_toolchain_bin(self.lean_version)
        lake_bin = lean_bin.parent / "lake"
        if not lake_bin.is_file():
            found = shutil.which("lake")
            if found:
                lake_bin = Path(found)
        if not lake_bin.is_file():
            raise Engine1EvalError(f"Stock `lake` binary not found next to {lean_bin}.")

        env = os.environ.copy()
        env["PATH"] = f"{lean_bin.parent}{os.pathsep}{env.get('PATH', '')}"
        env["LAKE_ARTIFACT_CACHE"] = "false"
        env["LAKE_RESTORE_ARTIFACTS"] = "false"
        tmp_p = self.tmpdir or default_tmpdir()
        tmp_p.mkdir(parents=True, exist_ok=True)
        env["TMPDIR"] = str(tmp_p)

        proc = subprocess.run(
            [str(lake_bin), "env", "printenv", "LEAN_PATH"],
            cwd=str(self.physproof_env_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            raise Engine1EvalError(
                f"Failed to query LEAN_PATH from {scrub_local_paths(str(self.physproof_env_dir))}: "
                f"rc={proc.returncode} {scrub_local_paths(proc.stderr)[-300:]}"
            )
        self._cached_lean_bin = lean_bin
        self._cached_lean_path = proc.stdout.strip()
        return self._cached_lean_bin, self._cached_lean_path

    def verify_stub(self, goal: Benchmark40Goal) -> dict[str, Any]:
        """Verify that a proof-stripped stub (`:= by sorry`) typechecks in Lean v4.37.0."""
        lean_bin, lean_path = self._ensure_lean_env()
        fdecl = full_decl_name(goal)
        stub_src = goal.render_lean_stub().rstrip() + f"\n\n#print axioms {fdecl}\n"
        tmp_root = self.tmpdir or default_tmpdir()
        tmp_root.mkdir(parents=True, exist_ok=True)
        td = Path(tempfile.mkdtemp(prefix="pp-eng1-stub-", dir=str(tmp_root)))
        try:
            cand_file = td / f"{goal.goal_id}.lean"
            cand_file.write_text(stub_src, encoding="utf-8")
            env = os.environ.copy()
            env["PATH"] = f"{lean_bin.parent}{os.pathsep}{env.get('PATH', '')}"
            env["LEAN_PATH"] = lean_path
            env["TMPDIR"] = str(tmp_root)
            env["LAKE_ARTIFACT_CACHE"] = "false"
            env["LAKE_RESTORE_ARTIFACTS"] = "false"

            with _shared_lean_slot_lock(self.lock_dir):
                t0 = time.perf_counter()
                try:
                    proc = subprocess.run(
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

        ax_ok, axioms, ax_err = parse_print_axioms_multiline_strict(combined, fdecl)
        ok = (rc == 0) and ax_ok and ("sorryAx" in axioms)
        return {
            "goal_id": goal.goal_id,
            "difficulty": goal.difficulty,
            "tier": goal.tier,
            "full_decl_name": fdecl,
            "rc": rc,
            "ok": ok,
            "axioms": axioms,
            "axiom_parse_err": "" if ax_ok else ax_err,
            "elapsed_ms": elapsed_ms,
            "output_tail": scrub_local_paths(combined).strip()[-500:],
        }

    def verify_candidate(self, goal: Benchmark40Goal, candidate_code: str) -> dict[str, Any]:
        """Run full static anti-Goodhart checks + single-file stock Lean v4.37.0 + `#print axioms`."""
        fdecl = full_decl_name(goal)
        pre = check_candidate_structure_and_pin(goal, candidate_code)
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
                "verified": False,
                "rc": -1,
                "elapsed_ms": 0.0,
                "full_decl_name": fdecl,
                "axioms": [],
                "gate_verdicts": gate_verdicts,
                "errors": list(pre["errors"]),
                "failure_reason": f"prefilter_failed:{pre['errors'][0]}",
                "raw_compiler_diagnostics": diag,
            }

        lean_bin, lean_path = self._ensure_lean_env()
        full_src = candidate_code.rstrip() + f"\n\n#print axioms {fdecl}\n"
        tmp_root = self.tmpdir or default_tmpdir()
        tmp_root.mkdir(parents=True, exist_ok=True)
        td = Path(tempfile.mkdtemp(prefix="pp-eng1-cand-", dir=str(tmp_root)))
        try:
            cand_file = td / f"{goal.goal_id}.lean"
            cand_file.write_text(full_src, encoding="utf-8")
            env = os.environ.copy()
            env["PATH"] = f"{lean_bin.parent}{os.pathsep}{env.get('PATH', '')}"
            env["LEAN_PATH"] = lean_path
            env["TMPDIR"] = str(tmp_root)
            env["LAKE_ARTIFACT_CACHE"] = "false"
            env["LAKE_RESTORE_ARTIFACTS"] = "false"

            with _shared_lean_slot_lock(self.lock_dir):
                t0 = time.perf_counter()
                try:
                    proc = subprocess.run(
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
        # Keep concise focused compiler diagnostics (capped cleanly so repair prompts stay bounded).
        out_tail = clean_out if len(clean_out) <= 1400 else clean_out[:900] + "\n...\n" + clean_out[-450:]

        ax_ok, axioms, ax_err = parse_print_axioms_multiline_strict(combined, fdecl)
        allowed = ZERO_AXIOMS if goal.tier == "zero_axiom" else STANDARD_AXIOMS
        disallowed = sorted(a for a in axioms if a not in allowed)

        lean_ok = rc == 0
        axiom_ok = ax_ok and (not disallowed) and ("sorryAx" not in axioms)
        gate_verdicts["stock_lean_v4_37"] = "pass" if lean_ok else "fail"
        gate_verdicts["axiom_tier_check"] = "pass" if (lean_ok and axiom_ok) else "fail"

        errors: list[str] = []
        if not lean_ok:
            errors.append(f"lean_rc_{rc}")
        if not ax_ok:
            errors.append(ax_err)
        if disallowed:
            errors.append(f"disallowed_axioms:{disallowed}")
        if "sorryAx" in axioms:
            errors.append("sorryAx_detected")

        verified = lean_ok and axiom_ok
        failure_reason = "" if verified else (errors[0] if errors else "verification_failed")
        diag = format_raw_compiler_diagnostics(
            stock_raw_output_tail=out_tail,
            stock_errors=errors,
            failure_reason=failure_reason,
        )
        return {
            "verified": verified,
            "rc": rc,
            "elapsed_ms": elapsed_ms,
            "full_decl_name": fdecl,
            "axioms": axioms if ax_ok else [],
            "gate_verdicts": gate_verdicts,
            "errors": errors,
            "failure_reason": failure_reason,
            "raw_compiler_diagnostics": diag,
        }


# ---------------------------------------------------------------------------
# Attempt Recording, Paired Statistics & Pre-Registered Decision Classifier
# ---------------------------------------------------------------------------
def build_engine1_attempt_record(
    *,
    split: str,
    arm: ArmConfig,
    goal: Benchmark40Goal,
    round_idx: int,
    model_id: str,
    prompt_text: str,
    candidate_code: str,
    verify_result: Mapping[str, Any],
    component_meta: Mapping[str, Any] | None = None,
    aborted: bool = False,
    abort_reason: str = "",
) -> dict[str, Any]:
    """Construct one zero-PII `physproof-engine1-benchmark40-attempt/v1` attempt record."""
    mspec = assert_strict_neon_xhigh(model_id)
    if split not in ALLOWED_SPLITS:
        raise Engine1EvalError(f"Unsupported split {split!r}")
    if isinstance(round_idx, bool) or not isinstance(round_idx, int) or round_idx < 1:
        raise Engine1EvalError(f"round_idx must be an integer >= 1 (got {round_idx!r})")

    clean_prompt = scrub_local_paths(prompt_text)
    pt = estimate_tokens_utf8_div4(clean_prompt)
    ct = estimate_tokens_utf8_div4(candidate_code)
    rec = {
        "schema": SCHEMA_ENGINE1_ATTEMPT,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kernel_authority": KERNEL_AUTHORITY,
        "trust_tier": TRUST_TIER_CLASS_C,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "sub_neon_open_weights_disabled": SUB_NEON_OPEN_WEIGHTS_DISABLED,
        "split": split,
        "arm_id": arm.arm_id,
        "arm_config": arm.to_dict(),
        "target_id": goal.goal_id,
        "difficulty": goal.difficulty,
        "area": goal.area,
        "tier": goal.tier,
        "theorem_name": goal.theorem_name,
        "statement_header_sha256": goal.statement_header_sha256,
        "round_idx": round_idx,
        "model_id": model_id,
        "model_canonical_id": mspec["canonical_id"],
        "prompt_text": clean_prompt,
        "prompt_sha256": hashlib.sha256(clean_prompt.encode("utf-8")).hexdigest(),
        "candidate_code": candidate_code,
        "candidate_sha256": hashlib.sha256(candidate_code.encode("utf-8")).hexdigest(),
        "tokens": {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
            "accounting_mode": "deterministic_utf8_div4_estimate",
        },
        "verified": bool(verify_result.get("verified")) and not aborted,
        "aborted": bool(aborted),
        "abort_reason": scrub_local_paths(str(abort_reason or "")),
        "gate_verdicts": dict(verify_result.get("gate_verdicts") or {}),
        "failure_reason": scrub_local_paths(str(verify_result.get("failure_reason") or "")),
        "kernel_metrics": {
            "rc": verify_result.get("rc"),
            "elapsed_ms": float(verify_result.get("elapsed_ms", 0.0)),
            "full_decl_name": str(verify_result.get("full_decl_name") or full_decl_name(goal)),
            "axioms": list(verify_result.get("axioms") or ()),
            "errors": list(verify_result.get("errors") or ()),
            "raw_compiler_diagnostics": scrub_local_paths(
                str(verify_result.get("raw_compiler_diagnostics") or "")
            ),
        },
        "component_meta": dict(component_meta or {}),
    }
    assert_zero_pii(json.dumps(rec, sort_keys=True), context=f"engine1_attempt:{arm.arm_id}:{goal.goal_id}:r{round_idx}")
    return rec


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def append_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for rec in records:
            line = json.dumps(rec, sort_keys=True, ensure_ascii=False)
            assert_zero_pii(line, context=f"append_jsonl:{path.name}")
            fh.write(line + "\n")


def summarize_arm_attempts(
    goals: Sequence[Benchmark40Goal],
    attempts: Sequence[Mapping[str, Any]],
    *,
    arm_id: str,
    max_rounds: int,
    token_budget_per_goal: int | None = None,
    total_token_budget: int | None = None,
) -> dict[str, Any]:
    """Summarize and validate one arm's JSONL attempts across a fixed goal list."""
    goal_by_id = {g.goal_id: g for g in goals}
    by_goal: dict[str, list[dict[str, Any]]] = {g.goal_id: [] for g in goals}

    for rec in attempts:
        if rec.get("schema") != SCHEMA_ENGINE1_ATTEMPT:
            raise Engine1EvalError(f"Unexpected attempt schema: {rec.get('schema')!r}")
        assert_strict_neon_xhigh(str(rec.get("model_id") or ""))
        tid = str(rec["target_id"])
        if tid not in by_goal:
            raise Engine1EvalError(f"Attempt for unregistered goal_id {tid!r} in arm {arm_id!r}")
        if str(rec.get("arm_id")) != arm_id:
            raise Engine1EvalError(
                f"Arm ID mismatch in attempt log: expected {arm_id!r}, got {rec.get('arm_id')!r}"
            )
        # Anti-leakage check: source_file, `import source_module`, and `[source_module]` must never appear in prompt_text.
        g = goal_by_id[tid]
        ptxt = str(rec.get("prompt_text") or "")
        if (
            g.source_file in ptxt
            or f"import {g.source_module}" in ptxt
            or f"[{g.source_module}]" in ptxt
        ):
            raise Engine1EvalError(
                f"Anti-leakage violation: prompt for {tid!r} in arm {arm_id!r} references source_file/source_module."
            )
        by_goal[tid].append(dict(rec))

    per_goal: dict[str, dict[str, Any]] = {}
    round1_prompts: dict[str, str] = {}
    solved_count = 0
    cold_r1_count = 0
    aborted_count = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0
    total_attempts = 0
    total_wall_ms = 0.0

    for g in goals:
        g_atts = sorted(by_goal[g.goal_id], key=lambda r: int(r["round_idx"]))
        if len(g_atts) > max_rounds:
            raise Engine1EvalError(
                f"Arm {arm_id!r} exceeded max_rounds={max_rounds} on {g.goal_id!r}: got {len(g_atts)}"
            )
        for expected_r, rec in enumerate(g_atts, start=1):
            if int(rec["round_idx"]) != expected_r:
                raise Engine1EvalError(
                    f"Arm {arm_id!r} non-contiguous round_idx on {g.goal_id!r}: expected {expected_r}, got {rec['round_idx']}"
                )
        # Verbatim compiler-only repair enforcement for rounds >= 2.
        if len(g_atts) >= 2:
            r1_prompt = str(g_atts[0]["prompt_text"])
            for pos in range(1, len(g_atts)):
                prev_rec = g_atts[pos - 1]
                curr_rec = g_atts[pos]
                expected_repair = build_expected_compiler_only_repair_prompt(
                    prev_rec,
                    round1_prompt_text=r1_prompt,
                    next_round_idx=int(curr_rec["round_idx"]),
                )
                if str(curr_rec["prompt_text"]) != expected_repair:
                    raise Engine1EvalError(
                        f"Arm {arm_id!r} round-{curr_rec['round_idx']} prompt on {g.goal_id!r} "
                        f"failed verbatim compiler_only_repair verification."
                    )

        if g_atts:
            round1_prompts[g.goal_id] = str(g_atts[0]["prompt_text"])

        g_pt = sum(int(r["tokens"]["prompt_tokens"]) for r in g_atts)
        g_ct = sum(int(r["tokens"]["completion_tokens"]) for r in g_atts)
        g_tot = g_pt + g_ct
        if token_budget_per_goal is not None and g_tot > token_budget_per_goal:
            raise Engine1EvalError(
                f"Arm {arm_id!r} exceeded token_budget_per_goal ({token_budget_per_goal}) on {g.goal_id!r}: {g_tot}"
            )
        g_wall = round(sum(float(r["kernel_metrics"]["elapsed_ms"]) for r in g_atts), 2)
        solved = any(bool(r.get("verified")) and not bool(r.get("aborted")) for r in g_atts)
        cold_r1 = bool(g_atts) and bool(g_atts[0].get("verified")) and not bool(g_atts[0].get("aborted"))
        first_round = next(
            (int(r["round_idx"]) for r in g_atts if bool(r.get("verified")) and not bool(r.get("aborted"))),
            None,
        )
        n_aborted = sum(1 for r in g_atts if bool(r.get("aborted")))
        aborted_count += n_aborted
        if solved:
            solved_count += 1
        if cold_r1:
            cold_r1_count += 1

        total_prompt_tokens += g_pt
        total_completion_tokens += g_ct
        total_tokens += g_tot
        total_attempts += len(g_atts)
        total_wall_ms += g_wall

        per_goal[g.goal_id] = {
            "goal_id": g.goal_id,
            "difficulty": g.difficulty,
            "tier": g.tier,
            "area": g.area,
            "attempts": len(g_atts),
            "solved": solved,
            "cold_round1_solved": cold_r1,
            "first_solved_round": first_round,
            "prompt_tokens": g_pt,
            "completion_tokens": g_ct,
            "total_tokens": g_tot,
            "wall_time_ms": g_wall,
            "aborted_attempts": n_aborted,
            "last_failure_reason": "" if solved else (str(g_atts[-1].get("failure_reason") or "unsolved") if g_atts else "no_attempts"),
        }

    if total_token_budget is not None and total_tokens > total_token_budget:
        raise Engine1EvalError(
            f"Arm {arm_id!r} exceeded total_token_budget ({total_token_budget}): {total_tokens}"
        )

    by_diff: dict[str, dict[str, Any]] = {}
    for diff in ALLOWED_DIFFICULTIES:
        sub = [per_goal[g.goal_id] for g in goals if g.difficulty == diff]
        by_diff[diff] = {
            "total": len(sub),
            "solved": sum(1 for x in sub if x["solved"]),
            "cold_r1": sum(1 for x in sub if x["cold_round1_solved"]),
            "attempts": sum(x["attempts"] for x in sub),
            "total_tokens": sum(x["total_tokens"] for x in sub),
        }

    by_tier: dict[str, dict[str, Any]] = {}
    for tier in sorted({g.tier for g in goals}):
        sub = [per_goal[g.goal_id] for g in goals if g.tier == tier]
        by_tier[tier] = {
            "total": len(sub),
            "solved": sum(1 for x in sub if x["solved"]),
            "cold_r1": sum(1 for x in sub if x["cold_round1_solved"]),
            "attempts": sum(x["attempts"] for x in sub),
            "total_tokens": sum(x["total_tokens"] for x in sub),
        }

    n_goals = len(goals)
    return {
        "arm_id": arm_id,
        "total_goals": n_goals,
        "solved_count": solved_count,
        "solve_rate": round(solved_count / float(n_goals), 4) if n_goals else 0.0,
        "cold_r1_count": cold_r1_count,
        "cold_r1_rate": round(cold_r1_count / float(n_goals), 4) if n_goals else 0.0,
        "total_attempts": total_attempts,
        "aborted_attempts": aborted_count,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "total_tokens": total_tokens,
        "mean_tokens_per_goal": round(total_tokens / float(n_goals), 2) if n_goals else 0.0,
        "median_tokens_per_goal": round(
            statistics.median([per_goal[g.goal_id]["total_tokens"] for g in goals]), 2
        )
        if n_goals
        else 0.0,
        "total_wall_time_ms": round(total_wall_ms, 2),
        "by_difficulty": by_diff,
        "by_tier": by_tier,
        "per_goal": per_goal,
        "_round1_prompts": round1_prompts,
    }


def wilcoxon_signed_rank_summary(diffs: Sequence[float]) -> dict[str, Any]:
    """Pure-stdlib Wilcoxon signed-rank summary (`engine - baseline`) on non-zero paired differences."""
    nz = [float(d) for d in diffs if abs(float(d)) > 1e-12]
    n = len(nz)
    if n == 0:
        return {"n_nonzero": 0, "w_plus": 0.0, "w_minus": 0.0, "mean_diff": 0.0, "median_diff": 0.0}
    abs_sorted = sorted((abs(d), idx, d) for idx, d in enumerate(nz))
    ranks: dict[int, float] = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_sorted[j + 1][0] - abs_sorted[i][0]) <= 1e-12:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[abs_sorted[k][1]] = avg_rank
        i = j + 1
    w_plus = sum(ranks[idx] for idx, d in enumerate(nz) if d > 0)
    w_minus = sum(ranks[idx] for idx, d in enumerate(nz) if d < 0)
    return {
        "n_nonzero": n,
        "w_plus": round(w_plus, 3),
        "w_minus": round(w_minus, 3),
        "mean_diff": round(sum(diffs) / float(len(diffs)), 2),
        "median_diff": round(statistics.median(diffs), 2),
    }


def classify_stage_b_outcome(
    *,
    final_b_engine_only: int,
    final_c_baseline_only: int,
    r1_b_engine_only: int,
    r1_c_baseline_only: int,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, Any]:
    """Pre-registered Stage-B statistical decision rule for `n = 20` paired goals.

    Explicitly enforces:
      - `ENGINE_HELPS_FINAL`: `final_b > final_c` AND exact two-sided McNemar `p < alpha`
        (e.g. `6-0` -> `p = 0.03125`, `8-1` -> `p = 0.03906`).
      - `ENGINE_HELPS_COLD_R1_ONLY`: `final_b >= final_c` (not significant on final) AND
        `r1_b > r1_c` AND cold-R1 exact two-sided McNemar `p < alpha`.
      - `ENGINE_HURTS`: baseline significantly beats engine (`p < alpha`) on final (or on
        cold R1 when final is tied/worse).
      - `INCONCLUSIVE_NO_SIGNIFICANT_GAIN`: favorable raw imbalance (e.g. `4-1` -> `p = 0.375`,
        `5-0` -> `p = 0.0625`, `3-0` -> `p = 0.25`) with `p >= alpha` -> report honestly as
        *"no statistically significant improvement (could be chance)"*; do NOT claim a win.
      - `TIE_OR_NO_GAIN`: `b <= c` on primary (and secondary if tied) with `p >= alpha`.
    """
    final_mc = exact_mcnemar_two_sided(final_b_engine_only, final_c_baseline_only, alpha=alpha)
    r1_mc = exact_mcnemar_two_sided(r1_b_engine_only, r1_c_baseline_only, alpha=alpha)

    if final_b_engine_only > final_c_baseline_only and final_mc["significant_at_alpha"]:
        code = "ENGINE_HELPS_FINAL"
        plain = "Engine significantly beat baseline on final solve rate (paired exact McNemar p < 0.05)."
    elif final_c_baseline_only > final_b_engine_only and final_mc["significant_at_alpha"]:
        code = "ENGINE_HURTS"
        plain = "Baseline significantly beat engine on final solve rate (paired exact McNemar p < 0.05)."
    elif (
        final_b_engine_only >= final_c_baseline_only
        and r1_b_engine_only > r1_c_baseline_only
        and r1_mc["significant_at_alpha"]
    ):
        code = "ENGINE_HELPS_COLD_R1_ONLY"
        plain = "No significant final solve-rate difference, but engine significantly beat baseline on cold Round-1 solve rate (p < 0.05)."
    elif (
        final_c_baseline_only >= final_b_engine_only
        and r1_c_baseline_only > r1_b_engine_only
        and r1_mc["significant_at_alpha"]
    ):
        code = "ENGINE_HURTS"
        plain = "Baseline significantly beat engine on cold Round-1 solve rate (p < 0.05)."
    elif final_b_engine_only > final_c_baseline_only or (
        final_b_engine_only == final_c_baseline_only and r1_b_engine_only > r1_c_baseline_only
    ):
        code = "INCONCLUSIVE_NO_SIGNIFICANT_GAIN"
        plain = "Engine had more wins than baseline, but the difference is not statistically significant (p >= 0.05) and can be chance; do NOT claim a win."
    else:
        code = "TIE_OR_NO_GAIN"
        plain = "No improvement over baseline (tied or fewer wins, p >= 0.05)."

    return {
        "verdict_code": code,
        "plain_interpretation": plain,
        "final_mcnemar": final_mc,
        "cold_r1_mcnemar": r1_mc,
    }


def compare_arm_against_baseline(
    goals: Sequence[Benchmark40Goal],
    *,
    baseline_attempts: Sequence[Mapping[str, Any]],
    engine_attempts: Sequence[Mapping[str, Any]],
    engine_arm_id: str,
    max_rounds: int,
    token_budget_per_goal: int | None = None,
    total_token_budget: int | None = None,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, Any]:
    """Paired statistical comparison of `engine_arm_id` vs `baseline` with strict fairness checks."""
    base_sum = summarize_arm_attempts(
        goals,
        baseline_attempts,
        arm_id="baseline",
        max_rounds=max_rounds,
        token_budget_per_goal=token_budget_per_goal,
        total_token_budget=total_token_budget,
    )
    eng_sum = summarize_arm_attempts(
        goals,
        engine_attempts,
        arm_id=engine_arm_id,
        max_rounds=max_rounds,
        token_budget_per_goal=token_budget_per_goal,
        total_token_budget=total_token_budget,
    )

    base_r1 = base_sum.pop("_round1_prompts")
    eng_r1 = eng_sum.pop("_round1_prompts")
    for g in goals:
        bp = base_r1.get(g.goal_id, "")
        ep = eng_r1.get(g.goal_id, "")
        if bp and ep and bp.strip() not in ep:
            raise Engine1EvalError(
                f"Shared Round-1 task-block mismatch on {g.goal_id!r}: baseline prompt must appear verbatim inside {engine_arm_id!r} prompt."
            )

    final_both: list[str] = []
    final_eng_only: list[str] = []
    final_base_only: list[str] = []
    final_neither: list[str] = []
    r1_both: list[str] = []
    r1_eng_only: list[str] = []
    r1_base_only: list[str] = []
    r1_neither: list[str] = []
    token_diffs: list[float] = []
    attempt_diffs: list[float] = []
    per_goal_pairs: list[dict[str, Any]] = []

    for g in goals:
        bs = base_sum["per_goal"][g.goal_id]
        es = eng_sum["per_goal"][g.goal_id]
        if es["solved"] and bs["solved"]:
            final_both.append(g.goal_id)
        elif es["solved"] and not bs["solved"]:
            final_eng_only.append(g.goal_id)
        elif not es["solved"] and bs["solved"]:
            final_base_only.append(g.goal_id)
        else:
            final_neither.append(g.goal_id)

        if es["cold_round1_solved"] and bs["cold_round1_solved"]:
            r1_both.append(g.goal_id)
        elif es["cold_round1_solved"] and not bs["cold_round1_solved"]:
            r1_eng_only.append(g.goal_id)
        elif not es["cold_round1_solved"] and bs["cold_round1_solved"]:
            r1_base_only.append(g.goal_id)
        else:
            r1_neither.append(g.goal_id)

        token_diffs.append(float(es["total_tokens"] - bs["total_tokens"]))
        attempt_diffs.append(float(es["attempts"] - bs["attempts"]))
        per_goal_pairs.append(
            {
                "goal_id": g.goal_id,
                "difficulty": g.difficulty,
                "tier": g.tier,
                "baseline_solved": bs["solved"],
                "engine_solved": es["solved"],
                "baseline_cold_r1": bs["cold_round1_solved"],
                "engine_cold_r1": es["cold_round1_solved"],
                "baseline_attempts": bs["attempts"],
                "engine_attempts": es["attempts"],
                "baseline_tokens": bs["total_tokens"],
                "engine_tokens": es["total_tokens"],
                "baseline_last_failure": bs["last_failure_reason"],
                "engine_last_failure": es["last_failure_reason"],
            }
        )

    outcome = classify_stage_b_outcome(
        final_b_engine_only=len(final_eng_only),
        final_c_baseline_only=len(final_base_only),
        r1_b_engine_only=len(r1_eng_only),
        r1_c_baseline_only=len(r1_base_only),
        alpha=alpha,
    )

    tok_ratio = (
        round(eng_sum["total_tokens"] / float(base_sum["total_tokens"]), 4)
        if base_sum["total_tokens"] > 0
        else None
    )
    att_ratio = (
        round(eng_sum["total_attempts"] / float(base_sum["total_attempts"]), 4)
        if base_sum["total_attempts"] > 0
        else None
    )

    eng_arm_cfg = resolve_arm_config(engine_arm_id).to_dict()
    comp = {
        "schema": SCHEMA_ENGINE1_COMPARISON,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol_id": STAGE_B_PROTOCOL_ID,
        "kernel_authority": KERNEL_AUTHORITY,
        "trust_tier": TRUST_TIER_CLASS_C,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "sub_neon_open_weights_disabled": SUB_NEON_OPEN_WEIGHTS_DISABLED,
        "model_canonical_id": REQUIRED_MODEL_ID,
        "engine_arm_id": engine_arm_id,
        "engine_arm_config": eng_arm_cfg,
        "frozen_stage_b_arm_id": FROZEN_STAGE_B_ARM_ID,
        "frozen_stage_b_config_sha256": FROZEN_STAGE_B_CONFIG_SHA256,
        "max_rounds": max_rounds,
        "n_paired": len(goals),
        "baseline": base_sum,
        "engine": eng_sum,
        "final_contingency": {
            "both_solved": final_both,
            "engine_only": final_eng_only,
            "baseline_only": final_base_only,
            "neither_solved": final_neither,
            "delta": len(final_eng_only) - len(final_base_only),
        },
        "cold_r1_contingency": {
            "both_solved": r1_both,
            "engine_only": r1_eng_only,
            "baseline_only": r1_base_only,
            "neither_solved": r1_neither,
            "delta": len(r1_eng_only) - len(r1_base_only),
        },
        "outcome": outcome,
        "efficiency": {
            "token_ratio_engine_over_baseline": tok_ratio,
            "attempt_ratio_engine_over_baseline": att_ratio,
            "paired_token_diff_wilcoxon": wilcoxon_signed_rank_summary(token_diffs),
            "paired_attempt_diff_wilcoxon": wilcoxon_signed_rank_summary(attempt_diffs),
        },
        "per_goal_pairs": per_goal_pairs,
    }
    assert_zero_pii(json.dumps(comp, sort_keys=True), context=f"engine1_comparison:{engine_arm_id}")
    return comp


# ---------------------------------------------------------------------------
# Fail-Closed Receipt & Anti-Leakage Validator
# ---------------------------------------------------------------------------
def validate_engine1_receipt(
    receipt: Mapping[str, Any],
    *,
    manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed Gate-0 validator for any Stage-A ablation or Stage-B held-out receipt."""
    if not isinstance(receipt, Mapping):
        raise Engine1EvalError("Receipt must be a mapping.")
    if receipt.get("kernel_authority") != KERNEL_AUTHORITY:
        raise Engine1EvalError(f"Constitutional violation: kernel_authority must be {KERNEL_AUTHORITY}.")
    if receipt.get("autonomous_rsi_default_enabled") is not False:
        raise Engine1EvalError("Constitutional violation: autonomous_rsi_default_enabled must be False.")
    if receipt.get("sub_neon_open_weights_disabled") is not True:
        raise Engine1EvalError("Constitutional violation: sub_neon_open_weights_disabled must be True.")

    assert_strict_neon_xhigh(str(receipt.get("model_canonical_id") or ""))
    split = str(receipt.get("split") or "")
    if split not in ALLOWED_SPLITS:
        raise Engine1EvalError(f"Invalid receipt split: {split!r}")

    mf = manifest if manifest is not None else load_benchmark40_manifest(DEFAULT_MANIFEST_PATH, verify=True)

    # Anti-leakage: practice receipts MUST contain zero held_out_test goal IDs, theorems, or hashes.
    if split == "practice":
        guard_practice_cache_write(dict(receipt), manifest=mf, sink_name="engine1_practice_receipt")

    # Verify frozen Stage-B config pin parity on held-out receipts.
    if FROZEN_STAGE_B_ARM.config_sha256 != FROZEN_STAGE_B_CONFIG_SHA256:
        raise Engine1EvalError("Frozen Stage-B config SHA-256 mismatch.")

    # Verify McNemar recomputation parity on every comparison entry inside the receipt.
    comparisons = list(receipt.get("comparisons") or ())
    if "outcome" in receipt and "final_contingency" in receipt:
        comparisons.append(receipt)
    if not comparisons:
        raise Engine1EvalError("Receipt contains no paired comparison entries to validate.")

    for comp in comparisons:
        if split == "held_out_test":
            if str(comp.get("engine_arm_id") or "") != FROZEN_STAGE_B_ARM_ID:
                raise Engine1EvalError(
                    f"Stage-B held-out receipt must use frozen arm {FROZEN_STAGE_B_ARM_ID!r} "
                    f"(got {comp.get('engine_arm_id')!r})."
                )
            ecfg = comp.get("engine_arm_config")
            if isinstance(ecfg, Mapping):
                if str(ecfg.get("config_sha256") or "") != FROZEN_STAGE_B_CONFIG_SHA256:
                    raise Engine1EvalError(
                        f"Stage-B held-out engine_arm_config SHA-256 mismatch: expected "
                        f"{FROZEN_STAGE_B_CONFIG_SHA256}, got {ecfg.get('config_sha256')!r}."
                    )
            elif str(comp.get("frozen_stage_b_config_sha256") or "") != FROZEN_STAGE_B_CONFIG_SHA256:
                raise Engine1EvalError("Stage-B held-out receipt missing frozen config SHA-256 pin.")
            if not bool(comp.get("aborted_run")) and int(comp.get("max_rounds", 0)) != STAGE_B_MAX_ROUNDS:
                raise Engine1EvalError(
                    f"Stage-B held-out receipt must use max_rounds={STAGE_B_MAX_ROUNDS} "
                    f"(got {comp.get('max_rounds')!r})."
                )
        fc = comp["final_contingency"]
        rc = comp["cold_r1_contingency"]
        b_f = len(fc["engine_only"])
        c_f = len(fc["baseline_only"])
        b_r = len(rc["engine_only"])
        c_r = len(rc["baseline_only"])
        alpha = float(comp["outcome"]["final_mcnemar"]["alpha"])
        recomp = classify_stage_b_outcome(
            final_b_engine_only=b_f,
            final_c_baseline_only=c_f,
            r1_b_engine_only=b_r,
            r1_c_baseline_only=c_r,
            alpha=alpha,
        )
        if comp["outcome"]["final_mcnemar"] != recomp["final_mcnemar"]:
            raise Engine1EvalError("Final McNemar recomputation mismatch in receipt.")
        if comp["outcome"]["cold_r1_mcnemar"] != recomp["cold_r1_mcnemar"]:
            raise Engine1EvalError("Cold-R1 McNemar recomputation mismatch in receipt.")
        if comp["outcome"]["verdict_code"] != recomp["verdict_code"]:
            raise Engine1EvalError(
                f"Outcome verdict mismatch: recorded={comp['outcome']['verdict_code']!r}, "
                f"recomputed={recomp['verdict_code']!r}"
            )

    assert_zero_pii(json.dumps(dict(receipt), sort_keys=True), context="validate_engine1_receipt")
    return {
        "ok": True,
        "split": split,
        "validated_comparisons": len(comparisons),
        "kernel_authority": KERNEL_AUTHORITY,
        "model_canonical_id": REQUIRED_MODEL_ID,
    }


# ---------------------------------------------------------------------------
# Split Accessor Helper (Fail-Closed on Held-Out Split)
# ---------------------------------------------------------------------------
def load_split_goals(
    split: str,
    *,
    sealed_eval_ack: bool = False,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> tuple[Benchmark40Goal, ...]:
    if split == "practice":
        return get_practice_goals(path=manifest_path)
    if split == "held_out_test":
        return get_held_out_test_goals(sealed_eval_ack=bool(sealed_eval_ack), path=manifest_path)
    raise Engine1EvalError(f"Unsupported split {split!r}; expected one of {ALLOWED_SPLITS}.")


# ---------------------------------------------------------------------------
# CLI Entrypoint (Identical Workflow for Stage A and Stage B Blind Referee)
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    assert_autonomous_rsi_allowed(AUTONOMOUS_RSI_DEFAULT_ENABLED)
    ap = argparse.ArgumentParser(
        description="ENGINE-1 Round 7 40-goal benchmark ablation & blind head-to-head harness (pure stdlib, zero kernel authority)."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cfg = sub.add_parser("show-frozen-config", help="Print the frozen Stage-B engine config and SHA-256.")
    p_cfg.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)

    p_stubs = sub.add_parser("verify-stubs", help="Verify all 20 stubs of a split compile in stock Lean v4.37.0.")
    p_stubs.add_argument("--split", required=True, choices=ALLOWED_SPLITS)
    p_stubs.add_argument("--sealed-eval-ack", action="store_true")
    p_stubs.add_argument("--physproof-env-dir", type=Path, default=None)
    p_stubs.add_argument("--timeout-s", type=int, default=DEFAULT_LEAN_TIMEOUT_S)
    p_stubs.add_argument("--out-json", type=Path, default=None)

    p_exp = sub.add_parser("export-prompts", help="Export self-contained zero-leakage prompts for one arm & round.")
    p_exp.add_argument("--split", required=True, choices=ALLOWED_SPLITS)
    p_exp.add_argument("--sealed-eval-ack", action="store_true")
    p_exp.add_argument("--arm", required=True)
    p_exp.add_argument("--round", type=int, required=True)
    p_exp.add_argument("--prev-jsonl", type=Path, default=None, help="Required for round >= 2 (verbatim compiler repair).")
    p_exp.add_argument("--physproof-src-dir", type=Path, default=None)
    p_exp.add_argument("--mathlib-src-dir", type=Path, default=None)
    p_exp.add_argument("--out-json", type=Path, required=True)

    p_eval = sub.add_parser("eval-round", help="Verify candidate .lean files for one arm & round and append JSONL.")
    p_eval.add_argument("--split", required=True, choices=ALLOWED_SPLITS)
    p_eval.add_argument("--sealed-eval-ack", action="store_true")
    p_eval.add_argument("--arm", required=True)
    p_eval.add_argument("--round", type=int, required=True)
    p_eval.add_argument("--model", default=REQUIRED_MODEL_ID)
    p_eval.add_argument("--prompts-json", type=Path, required=True)
    p_eval.add_argument("--candidates-dir", type=Path, required=True)
    p_eval.add_argument("--out-jsonl", type=Path, required=True)
    p_eval.add_argument("--physproof-env-dir", type=Path, default=None)
    p_eval.add_argument("--timeout-s", type=int, default=DEFAULT_LEAN_TIMEOUT_S)

    p_cmp = sub.add_parser("compare-arms", help="Compute paired exact McNemar comparison of engine arm vs baseline.")
    p_cmp.add_argument("--split", required=True, choices=ALLOWED_SPLITS)
    p_cmp.add_argument("--sealed-eval-ack", action="store_true")
    p_cmp.add_argument("--engine-arm", required=True)
    p_cmp.add_argument("--baseline-jsonl", type=Path, required=True)
    p_cmp.add_argument("--engine-jsonl", type=Path, required=True)
    p_cmp.add_argument("--max-rounds", type=int, default=STAGE_B_MAX_ROUNDS)
    p_cmp.add_argument("--token-budget-per-goal", type=int, default=STAGE_B_TOKEN_BUDGET_PER_GOAL)
    p_cmp.add_argument("--total-token-budget", type=int, default=STAGE_B_TOTAL_TOKEN_BUDGET)
    p_cmp.add_argument("--out-json", type=Path, default=None)

    p_val = sub.add_parser("validate-receipt", help="Run fail-closed anti-leakage & McNemar parity check on receipt JSON.")
    p_val.add_argument("--receipt-json", type=Path, required=True)

    args = ap.parse_args(argv)

    if args.cmd == "show-frozen-config":
        doc = {
            "schema": SCHEMA_ENGINE1_CONFIG,
            "protocol_id": STAGE_B_PROTOCOL_ID,
            "kernel_authority": KERNEL_AUTHORITY,
            "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
            "sub_neon_open_weights_disabled": SUB_NEON_OPEN_WEIGHTS_DISABLED,
            "model_canonical_id": REQUIRED_MODEL_ID,
            "manifest_sha256": MANIFEST_SHA256,
            "practice_split_sha256": PRACTICE_SPLIT_SHA256,
            "heldout_split_sha256": HELD_OUT_SPLIT_SHA256,
            "baseline_arm": STANDARD_ARMS["baseline"].to_dict(),
            "frozen_engine_arm": FROZEN_STAGE_B_ARM.to_dict(),
            "frozen_stage_b_arm_id": FROZEN_STAGE_B_ARM_ID,
            "frozen_stage_b_config_sha256": FROZEN_STAGE_B_CONFIG_SHA256,
            "stage_b_limits": {
                "max_rounds": STAGE_B_MAX_ROUNDS,
                "token_budget_per_goal": STAGE_B_TOKEN_BUDGET_PER_GOAL,
                "total_token_budget": STAGE_B_TOTAL_TOKEN_BUDGET,
                "lean_timeout_s": STAGE_B_LEAN_TIMEOUT_S,
                "alpha": STAGE_B_ALPHA,
            },
        }
        rendered = json.dumps(doc, indent=2, sort_keys=True) + "\n"
        assert_zero_pii(rendered, context="show_frozen_config")
        sys.stdout.write(rendered)
        return 0

    if args.cmd == "verify-stubs":
        goals = load_split_goals(args.split, sealed_eval_ack=bool(args.sealed_eval_ack))
        verifier = Benchmark40LeanVerifier(
            physproof_env_dir=args.physproof_env_dir or default_physproof_env_dir(),
            timeout_s=int(args.timeout_s),
            lock_dir=default_r6_lock_dir(),
            tmpdir=default_tmpdir(),
        )
        rows = [verifier.verify_stub(g) for g in goals]
        passed = sum(1 for r in rows if r["ok"])
        out_doc = {
            "split": args.split,
            "total": len(rows),
            "passed": passed,
            "total_ms": round(sum(r["elapsed_ms"] for r in rows), 2),
            "median_ms": round(statistics.median([r["elapsed_ms"] for r in rows]), 2) if rows else 0.0,
            "max_ms": max((r["elapsed_ms"] for r in rows), default=0.0),
            "results": rows,
        }
        rendered = json.dumps(out_doc, indent=2, sort_keys=True) + "\n"
        assert_zero_pii(rendered, context="verify_stubs")
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(rendered, encoding="utf-8")
        sys.stdout.write(rendered)
        return 0 if passed == len(rows) else 1

    if args.cmd == "export-prompts":
        goals = load_split_goals(args.split, sealed_eval_ack=bool(args.sealed_eval_ack))
        arm = resolve_arm_config(args.arm)
        round_idx = int(args.round)
        if round_idx < 1:
            raise Engine1EvalError(f"round must be >= 1 (got {round_idx})")

        prompts_list: list[dict[str, Any]] = []
        if round_idx == 1:
            src_dir = args.physproof_src_dir or default_physproof_src_dir()
            mlib_dir = args.mathlib_src_dir or default_mathlib_src_dir()
            for g in goals:
                ptxt, meta = build_round1_prompt(
                    g,
                    arm,
                    physproof_src_dir=src_dir,
                    mathlib_src_dir=mlib_dir,
                )
                prompts_list.append(
                    {
                        "goal_id": g.goal_id,
                        "difficulty": g.difficulty,
                        "tier": g.tier,
                        "round_idx": 1,
                        "prompt_text": ptxt,
                        "prompt_tokens_est": estimate_tokens_utf8_div4(ptxt),
                        "component_meta": meta,
                    }
                )
        else:
            if args.prev_jsonl is None or not args.prev_jsonl.is_file():
                raise Engine1EvalError("--prev-jsonl is required for round >= 2.")
            prev_rows = load_jsonl(args.prev_jsonl)
            by_goal: dict[str, list[dict[str, Any]]] = {}
            for r in prev_rows:
                by_goal.setdefault(str(r["target_id"]), []).append(r)
            for g in goals:
                g_rows = sorted(by_goal.get(g.goal_id, []), key=lambda r: int(r["round_idx"]))
                if not g_rows:
                    raise Engine1EvalError(f"Missing prior attempt for {g.goal_id!r} in {args.prev_jsonl}")
                if any(bool(r.get("verified")) and not bool(r.get("aborted")) for r in g_rows):
                    continue
                if int(g_rows[-1]["round_idx"]) != round_idx - 1:
                    raise Engine1EvalError(
                        f"Expected last round {round_idx - 1} for {g.goal_id!r}, got {g_rows[-1]['round_idx']}"
                    )
                r1_prompt = str(g_rows[0]["prompt_text"])
                repair_prompt = build_expected_compiler_only_repair_prompt(
                    g_rows[-1],
                    round1_prompt_text=r1_prompt,
                    next_round_idx=round_idx,
                )
                prompts_list.append(
                    {
                        "goal_id": g.goal_id,
                        "difficulty": g.difficulty,
                        "tier": g.tier,
                        "round_idx": round_idx,
                        "prompt_text": repair_prompt,
                        "prompt_tokens_est": estimate_tokens_utf8_div4(repair_prompt),
                        "component_meta": dict(g_rows[0].get("component_meta") or {}),
                    }
                )

        doc = {
            "schema": SCHEMA_ENGINE1_PROMPTS,
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "split": args.split,
            "arm_id": arm.arm_id,
            "arm_config": arm.to_dict(),
            "round_idx": round_idx,
            "count": len(prompts_list),
            "prompts": prompts_list,
        }
        rendered = json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        assert_zero_pii(rendered, context=f"export_prompts:{arm.arm_id}:r{round_idx}")
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(rendered, encoding="utf-8")
        sys.stdout.write(
            json.dumps(
                {
                    "ok": True,
                    "arm_id": arm.arm_id,
                    "round_idx": round_idx,
                    "prompt_count": len(prompts_list),
                    "total_prompt_tokens_est": sum(int(p["prompt_tokens_est"]) for p in prompts_list),
                },
                indent=2,
            )
            + "\n"
        )
        return 0

    if args.cmd == "eval-round":
        assert_strict_neon_xhigh(args.model)
        goals = load_split_goals(args.split, sealed_eval_ack=bool(args.sealed_eval_ack))
        goal_by_id = {g.goal_id: g for g in goals}
        arm = resolve_arm_config(args.arm)
        pdoc = json.loads(args.prompts_json.read_text(encoding="utf-8"))
        if str(pdoc.get("arm_id")) != arm.arm_id or int(pdoc.get("round_idx", -1)) != int(args.round):
            raise Engine1EvalError("Prompts JSON arm_id/round_idx mismatch with CLI arguments.")

        verifier = Benchmark40LeanVerifier(
            physproof_env_dir=args.physproof_env_dir or default_physproof_env_dir(),
            timeout_s=int(args.timeout_s),
            lock_dir=default_r6_lock_dir(),
            tmpdir=default_tmpdir(),
        )
        records: list[dict[str, Any]] = []
        passed = 0
        for pitem in pdoc["prompts"]:
            gid = str(pitem["goal_id"])
            g = goal_by_id[gid]
            cand_path = args.candidates_dir / f"{gid}.lean"
            if not cand_path.is_file():
                vres = {
                    "verified": False,
                    "rc": -2,
                    "elapsed_ms": 0.0,
                    "full_decl_name": full_decl_name(g),
                    "axioms": [],
                    "gate_verdicts": {
                        "prefilter_forbidden_tokens": "fail",
                        "prefilter_imports_and_context": "fail",
                        "prefilter_statement_pin": "fail",
                        "stock_lean_v4_37": "skipped",
                        "axiom_tier_check": "skipped",
                    },
                    "errors": ["missing_candidate_file"],
                    "failure_reason": "missing_candidate_file",
                    "raw_compiler_diagnostics": "PREFILTER_ERRORS:\nmissing_candidate_file",
                }
                cand_code = ""
            else:
                cand_code = extract_lean_candidate_code(cand_path.read_text(encoding="utf-8"))
                vres = verifier.verify_candidate(g, cand_code)
            if vres["verified"]:
                passed += 1
            rec = build_engine1_attempt_record(
                split=args.split,
                arm=arm,
                goal=g,
                round_idx=int(args.round),
                model_id=args.model,
                prompt_text=str(pitem["prompt_text"]),
                candidate_code=cand_code,
                verify_result=vres,
                component_meta=dict(pitem.get("component_meta") or {}),
            )
            records.append(rec)

        append_jsonl(args.out_jsonl, records)
        summary = {
            "ok": True,
            "split": args.split,
            "arm_id": arm.arm_id,
            "round_idx": int(args.round),
            "evaluated": len(records),
            "passed": passed,
            "failed": len(records) - passed,
            "results": [
                {
                    "goal_id": r["target_id"],
                    "difficulty": r["difficulty"],
                    "tier": r["tier"],
                    "verified": r["verified"],
                    "rc": r["kernel_metrics"]["rc"],
                    "elapsed_ms": r["kernel_metrics"]["elapsed_ms"],
                    "tokens": r["tokens"]["total_tokens"],
                    "failure_reason": r["failure_reason"],
                }
                for r in records
            ],
        }
        rendered = json.dumps(summary, indent=2, sort_keys=True) + "\n"
        assert_zero_pii(rendered, context="eval_round_summary")
        sys.stdout.write(rendered)
        return 0

    if args.cmd == "compare-arms":
        goals = load_split_goals(args.split, sealed_eval_ack=bool(args.sealed_eval_ack))
        arm = resolve_arm_config(args.engine_arm)
        base_atts = load_jsonl(args.baseline_jsonl)
        eng_atts = load_jsonl(args.engine_jsonl)
        comp = compare_arm_against_baseline(
            goals,
            baseline_attempts=base_atts,
            engine_attempts=eng_atts,
            engine_arm_id=arm.arm_id,
            max_rounds=int(args.max_rounds),
            token_budget_per_goal=int(args.token_budget_per_goal),
            total_token_budget=int(args.total_token_budget),
        )
        comp["split"] = args.split
        validate_engine1_receipt(comp)
        rendered = json.dumps(comp, indent=2, sort_keys=True) + "\n"
        assert_zero_pii(rendered, context="compare_arms_output")
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(rendered, encoding="utf-8")
        sys.stdout.write(rendered)
        return 0

    if args.cmd == "validate-receipt":
        doc = json.loads(args.receipt_json.read_text(encoding="utf-8"))
        verdict = validate_engine1_receipt(doc)
        sys.stdout.write(json.dumps(verdict, indent=2, sort_keys=True) + "\n")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
