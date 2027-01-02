#!/usr/bin/env python3
"""Round 8 TEACH Premise-Retrieval Baselines, Name-Hidden Control, Abstention Gate & Stats.

Pure Python >= 3.10 standard-library harness (`pyproject.toml` dependencies = `[]`,
`KERNEL_AUTHORITY == 0`, `EPISTEMIC_LABEL == "computed_not_proved"`,
`AUTONOMOUS_RSI_DEFAULT_ENABLED == False`). Zero third-party imports, zero PII.

Implements:
  1. Six uniform premise-retrieval baselines
     (`.rank(goal_record, k=10, *, allowed_candidates=None) -> list[tuple[str, float]]`):
       - `BM25Finder`: classic Okapi BM25 (`k1=1.5, b=0.75`) over tokenized statement
         identifiers/symbols & `type_graph`/`expr_graph` constants (CamelCase + snake_case +
         dotted-name splitting; strips leading `theorem`/`lemma` header name from goal queries).
       - `NameMatchFinder`: identifier / qualified-namespace / symbol overlap + TF-IDF
         Jaccard similarity between goal tokens/graph constants and candidate names/modules
         (strips leading goal theorem header name).
       - `HybridBM25NameFinder`: practice-calibrated linear or RRF fusion of BM25 + NameMatch.
       - `TwoStepSearchFinder`: reproduces Round 7 ENGINE-1 two-step import search
         (1-hop import declarations + 2-hop RHS unfolded definitions/signatures + `type_graph`
         constant fallback).
       - `MostUsedFinder`: global training-snapshot popularity baseline aligned with
         `campaigns/r8_teach_extract.py` (29 `CORE_UBIQUITOUS_PRIMITIVES` + `> 5%` snapshot
         doc-freq cutoff + `Mathlib.Tactic*`/`Mathlib.Meta*` exclusion).
       - `SameFileTop10Finder`: causal same-file usage-frequency baseline ranking premises
         strictly by usage in earlier theorems of the same Lean file (`other.decl_index <
         query.decl_index`, deterministic tie-break by global count then alphabetical name;
         zero future-theorem leakage; returns `[]` gracefully on standalone exam files).
  2. Name-hidden ("anonymized") ablation wrapper (`anonymize_corpus_and_goal` /
     `anonymize_corpus_and_goals` + `verify_expr_graph_isomorphism`):
       - Deterministically maps every non-primitive constant across statements, constant
         lists, `const` nodes, `proj.type_name`, `fvar.name`, string `lit` values, and
         local binder names to opaque IDs (`C_000001..`, `L_000001..`, `v0..`), strips
         module/theorem/origin strings, deterministically shuffles `anon_corpus` order,
         and preserves strict `Expr` graph isomorphism.
  3. Abstention gate ("When to Show Nothing", `AbstentionGate`):
       - Wraps any baseline (including `TwoStepSearchFinder`) or neural finder; decides
         whether to show premises or abstain (`[]`) using scale-invariant confidence and
         `PhysProof`/`TauCeti` domain-constant fraction, with low-DoF 2-parameter calibration
         (`<= 25` candidate settings) evaluated via leave-one-out CV strictly on practice.
  4. Pre-registered exact statistical evaluators:
       - `recall_at_k`, `mrr`, `evaluate_finder` (excludes `gold == []`, `sorryAx`, and
         `Mathlib.Tactic*`/`Mathlib.Meta*` premises from primary Recall@k/MRR while also
         reporting the old unfiltered legacy counts and metrics)
       - `deduplicate_t1_against_train`, `assert_t1_type_graph_dedup`, `select_t1_cutoff_commit`,
         `check_t3_added_theorem_floor`
       - `paired_bootstrap_ci` and `module_clustered_bootstrap_ci` (theorem-level + module-clustered)
       - `exact_mcnemar_two_sided` (exact parity with Round 7 `5-1 -> 0.21875`, `6-0 -> 0.03125`)
       - `evaluate_t1_t2_t3_gates` (fail-closed T1 across all 6 baselines + `>= 25` files +
         `type_graph` dedup + tactic/meta filter; 4-arm T2 with `no_search` + `two_step_ungated` +
         `two_step_gated` + `neural_gated`; T3 `>= 50` G2 / `>= 100` G3 added-theorem floor +
         `g3 - g1 >= 0.03` & `g3 - g3_ctrl > 0` with paired 95% CIs > 0).
  5. Fail-closed anti-leakage firewall (`assert_no_test_split_leakage`, `SplitLeakageError`).
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import dataclass
import hashlib
import json
import math
import random
import re
from typing import Any, Iterable, Mapping, Sequence

from campaigns.r8_teach_extract import (
    SNAPSHOT_COMMIT,
    TACTIC_META_MODULE_PREFIXES,
    compute_normalized_type_graph_hash,
    is_tactic_meta_constant,
    is_tactic_meta_module,
)
from guards.model_policy import assert_physproof_model_allowed
from guards.pple_receipt import assert_zero_pii

SCHEMA_R8_TEACH_BASELINES: str = "physproof-r8-teach-baselines/v1"
KERNEL_AUTHORITY: int = 0
EPISTEMIC_LABEL: str = "computed_not_proved"
AUTONOMOUS_RSI_DEFAULT_ENABLED: bool = False

ALLOWED_CALIBRATION_SPLITS: frozenset[str] = frozenset({"train", "practice", "val", "dev"})
FORBIDDEN_CALIBRATION_SPLITS: frozenset[str] = frozenset(
    {"exam", "test", "held_out", "held_out_test", "sealed_exam"}
)
FORBIDDEN_GOAL_KEYS: frozenset[str] = frozenset(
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
# Unified exclusion with `campaigns/r8_teach_extract.py`: exclude `PhysProof.Validation*`,
# `Mathlib.Tactic*`, and `Mathlib.Meta*` (never dropping `PhysProof.ThirdParty.*`).
FORBIDDEN_MODULE_PREFIXES: tuple[str, ...] = (
    "PhysProof.Validation",
    *TACTIC_META_MODULE_PREFIXES,
)

DEF_LIKE_KINDS: frozenset[str] = frozenset({"def", "abbrev", "structure", "inductive", "class"})
DOMAIN_ORIGINS: frozenset[str] = frozenset({"physproof", "tauceti"})

# All 6 simple competitors required on T1 (BM25, NameMatch, BM25+Name, TwoStepSearch, MostUsed, SameFileTop10)
ALL_BASELINE_NAMES: tuple[str, ...] = (
    "bm25",
    "name_match",
    "hybrid_bm25_name",
    "two_step_search",
    "most_used",
    "same_file_top10",
)
ALL_BASELINE_DISPLAY_NAMES: dict[str, str] = {
    "bm25": "BM25",
    "name_match": "NameMatch",
    "hybrid_bm25_name": "BM25+Name",
    "two_step_search": "TwoStepSearch",
    "most_used": "MostUsed",
    "same_file_top10": "SameFileTop10",
}

# Pre-registered Round 8 TEACH thresholds, cutoffs, and arms (T1, T2, T3)
T1_MIN_DELTA: float = 0.05  # >= +5.0 percentage points
T1_SNAPSHOT_COMMIT: str = SNAPSHOT_COMMIT
T1_CUTOFF_ISO: str = "2027-01-04T00:00:00Z"
T1_CUTOFF_UNIX_TS: int = 1799020800
T1_MIN_DISTINCT_FILES: int = 25

T2_ALPHA: float = 0.05
T2_REQUIRED_ARMS: tuple[str, ...] = (
    "no_search",
    "two_step_ungated",
    "two_step_gated",
    "neural_gated",
)

T3_MIN_DELTA: float = 0.03  # >= +3.0 percentage points
T3_MIN_NEW_THEOREMS_G2: int = 50
T3_MIN_NEW_THEOREMS_G3_CUMULATIVE: int = 100
T3_NON_EXAM_DONATING_LANES: tuple[str, ...] = ("ORDER-5", "AREA-5", "AREA-6")

# Exact 29 core ubiquitous primitives aligned verbatim with `campaigns/r8_teach_extract.py`
CORE_UBIQUITOUS_PRIMITIVES: frozenset[str] = frozenset(
    {
        "Eq",
        "Eq.refl",
        "Eq.symm",
        "Eq.trans",
        "Eq.mp",
        "Eq.mpr",
        "Eq.ndrec",
        "Eq.rec",
        "congrArg",
        "congrFun",
        "congr",
        "propext",
        "Classical.choice",
        "Quot.sound",
        "id",
        "Function.comp",
        "And",
        "Or",
        "Not",
        "Iff",
        "Exists",
        "True",
        "False",
        "True.intro",
        "False.elim",
        "rfl",
        "of_eq_true",
        "eq_true",
        "id_eq",
    }
)
DEFAULT_UBIQUITOUS_PREMISES: frozenset[str] = CORE_UBIQUITOUS_PRIMITIVES
UBIQUITOUS_DOC_FREQ_THRESHOLD: float = 0.05  # > 5% of all theorems in snapshot

# Low-DoF 2-parameter abstention calibration grid (3 x 8 = 24 <= 25 settings)
ABSTENTION_DOMAIN_FRAC_GRID: tuple[float, ...] = (0.0, 0.05, 0.20)
ABSTENTION_CONFIDENCE_GRID: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.70)

# Shared anonymizer contract with `teach-1`: pure logical connectives only
# (`Nat`, `Int`, `Real`, `List`, etc. are anonymized to `C_000001`.. too!).
DEFAULT_PRIMITIVE_CONSTANTS: frozenset[str] = frozenset(
    {"Eq", "Iff", "And", "Or", "Not", "True", "False", "Exists", "HEq"}
)

# Lean surface syntax keywords preserved ONLY when parsing/rewriting statement text (not Expr const nodes)
_LEAN_SYNTAX_KEYWORDS: frozenset[str] = frozenset(
    {
        "theorem",
        "lemma",
        "def",
        "abbrev",
        "structure",
        "inductive",
        "class",
        "by",
        "fun",
        "forall",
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
        "Prop",
        "Type",
        "Sort",
    }
)

_STOP_TOKENS: frozenset[str] = frozenset(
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
        "forall",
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
        "omitted",
        "noncomputable",
        "private",
        "protected",
        "scoped",
        "local",
    }
)

_TWOSTEP_STOP_IDENTIFIERS: frozenset[str] = frozenset(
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

_ANON_CONST_RE = re.compile(r"^(?:C_\d{6}|C_UNK)$")
_ANON_LIT_RE = re.compile(r"^(?:L_\d{6}|L_UNK)$")
_ANON_BINDER_RE = re.compile(r"^v\d+$")
_UNICODE_SUB_SUP = r"\u2070-\u209f\u00b2\u00b3\u00b9"
_IDENT_START = r"[^\W\d]"
_IDENT_CONT = rf"(?:\w|'|[₀-₉⁰-⁹ₐ-ₜ{_UNICODE_SUB_SUP}])"
_IDENT_ATOM = rf"{_IDENT_START}{_IDENT_CONT}*"
_DOTTED_IDENT_RE = re.compile(rf"{_IDENT_ATOM}(?:\.{_IDENT_ATOM})*")
_SIMPLE_IDENT_RE = re.compile(_IDENT_ATOM)
_MATH_SYMBOL_RE = re.compile(
    r"(<->|->|<=|>=|!=|/\\|\\/|:=|[≤≥≠∀∃→↔∧∨¬∑∏∫∈∉⊆⊂∩∪‖⟨⟩⊗⊕∘∞#])"
)
_CAMEL_BOUNDARY_1_RE = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_BOUNDARY_2_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_DECL_HEADER_NAME_RE = re.compile(
    rf"^(\s*(?:@\[[^\]]+\]\s*)*(?:(?:noncomputable|private|protected|scoped|local)\s+)*"
    rf"(theorem|lemma|def|abbrev|structure|inductive|class)\s+)({_IDENT_ATOM}(?:\.{_IDENT_ATOM})*)"
)
_GOAL_THM_HEADER_RE = re.compile(
    rf"^\s*(?:@\[[^\]]+\]\s*)*(?:(?:noncomputable|private|protected|scoped|local)\s+)*"
    rf"(?:theorem|lemma)\s+{_IDENT_ATOM}(?:\.{_IDENT_ATOM})*\s*"
)
_BINDER_GROUP_RE = re.compile(rf"[\(\{{\[⦃]\s*({_IDENT_ATOM}(?:\s+{_IDENT_ATOM})*)\s*:")
_QUANTIFIER_BINDER_RE = re.compile(
    rf"(?:∀|∃|\bforall\b|\bfun\b)\s+({_IDENT_ATOM}(?:\s+{_IDENT_ATOM})*)(?:\s*[:,⇒]|=>)"
)
_LET_BINDER_RE = re.compile(rf"\blet\s+({_IDENT_ATOM})")
_STRING_LIT_RE = re.compile(r'"(?:\\.|[^"\\])*"')
_STANDALONE_NAT_LIT_RE = re.compile(r"(?<![\w.])\d+(?!\w)")


# ---------------------------------------------------------------------------
# Fail-Closed Exceptions & Anti-Leakage Firewall
# ---------------------------------------------------------------------------
class TeachBaselinesError(ValueError):
    """Base fail-closed error for Round 8 TEACH premise-retrieval harness."""


class SplitLeakageError(TeachBaselinesError):
    """Raised when exam/test data or proof fields leak into calibration or retrieval."""


def _is_forbidden_module(module_name: str) -> bool:
    mod = str(module_name or "").strip()
    return any(mod == pref or mod.startswith(pref + ".") for pref in FORBIDDEN_MODULE_PREFIXES)


def _infer_origin(module_name: str, decl_name: str = "", library: str = "") -> str:
    lib = str(library or "").strip().lower()
    if lib in ("physproof", "tauceti", "mathlib", "std", "init"):
        return lib
    mod = str(module_name or "").strip()
    name = str(decl_name or "").strip()
    if mod.startswith("PhysProof.") or mod == "PhysProof" or name.startswith("PhysProof."):
        return "physproof"
    if mod.startswith("TauCeti.") or mod == "TauCeti" or name.startswith("TauCeti."):
        return "tauceti"
    if mod.startswith("Mathlib.") or mod == "Mathlib" or name.startswith("Mathlib."):
        return "mathlib"
    if mod.startswith("Std.") or name.startswith("Std."):
        return "std"
    if mod.startswith("Init.") or name.startswith("Init."):
        return "init"
    return ""


def _is_domain_constant(const_name: str, known_domain_constants: frozenset[str] = frozenset()) -> bool:
    clean = str(const_name or "").strip()
    if not clean:
        return False
    return (
        clean.startswith("PhysProof.")
        or clean == "PhysProof"
        or clean.startswith("TauCeti.")
        or clean == "TauCeti"
        or clean in known_domain_constants
    )


def _strip_proof_body_from_statement(statement: str, kind: str) -> str:
    text = str(statement or "").strip()
    if not text:
        return ""
    if kind in ("theorem", "lemma") and ":=" in text:
        return text.split(":=", 1)[0].strip()
    if kind in DEF_LIKE_KINDS:
        return re.sub(r":=\s*by\b.*$", ":= <proof omitted>", text, flags=re.DOTALL).strip()
    return text


def _strip_goal_decl_header(statement: str) -> str:
    """Strip leading `theorem <name>` / `lemma <name>` so goal names never leak into queries."""
    text = str(statement or "").strip()
    if not text:
        return ""
    return _GOAL_THM_HEADER_RE.sub("", text, count=1).strip()


def extract_graph_constants(graph: Any) -> tuple[str, ...]:
    """Deterministically extract all constant/type names from a `type_graph`/`expr_graph`."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(val: Any) -> None:
        if isinstance(val, str):
            clean = val.strip()
            if clean and clean not in seen:
                seen.add(clean)
                found.append(clean)

    def _walk(obj: Any) -> None:
        if isinstance(obj, Mapping):
            kind = str(obj.get("kind") or obj.get("type") or obj.get("tag") or "").strip().lower()
            if kind in ("const", "constant", "const_ref") or "const" in obj or "const_name" in obj:
                for key in ("name", "const", "const_name", "value", "label"):
                    _add(obj.get(key))
            elif kind == "proj":
                _add(obj.get("type_name"))
            elif kind == "fvar":
                _add(obj.get("name"))
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _walk(item)

    if graph is not None:
        _walk(graph)
    return tuple(found)


def assert_no_test_split_leakage(
    records: Sequence[GoalRecord | Mapping[str, Any]],
    *,
    allowed_splits: frozenset[str] = ALLOWED_CALIBRATION_SPLITS,
    forbidden_goal_ids: Iterable[str] | None = None,
    context: str = "calibration",
) -> str:
    """Fail-closed anti-leakage guard blocking exam/test records from any calibration/training step.

    Returns a canonical SHA-256 digest over sorted `(goal_id, split)` pairs for audit receipts.
    """
    if not records:
        raise TeachBaselinesError(f"{context}: calibration split must be non-empty.")

    forbidden_ids = {str(g).strip() for g in (forbidden_goal_ids or ()) if str(g).strip()}
    pairs: list[tuple[str, str]] = []

    for idx, rec in enumerate(records):
        if isinstance(rec, Mapping):
            leaked_keys = sorted(k for k in rec.keys() if str(k) in FORBIDDEN_GOAL_KEYS and rec[k])
            if leaked_keys:
                raise SplitLeakageError(
                    f"{context}: record[{idx}] carries forbidden proof-leakage field(s) {leaked_keys}."
                )
            gid = str(rec.get("goal_id") or rec.get("id") or rec.get("name") or f"idx_{idx}").strip()
            split = str(rec.get("split", "")).strip().lower()
        elif isinstance(rec, GoalRecord):
            gid = rec.goal_id.strip()
            split = rec.split.strip().lower()
        else:
            raise TeachBaselinesError(
                f"{context}: unsupported record type {type(rec).__name__} at index {idx}."
            )

        if split in FORBIDDEN_CALIBRATION_SPLITS or split not in allowed_splits:
            raise SplitLeakageError(
                f"{context}: disallowed/test split leakage detected on goal {gid!r} "
                f"(split={split!r}, allowed={sorted(allowed_splits)})."
            )
        if gid in forbidden_ids:
            raise SplitLeakageError(
                f"{context}: goal {gid!r} belongs to forbidden_goal_ids (held-out exam overlap)."
            )
        pairs.append((gid, split))

    canonical = json.dumps(sorted(pairs), separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Immutable Corpus & Goal Records
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PremiseRecord:
    """One proof-stripped candidate theorem/definition in the retrieval corpus."""

    name: str
    module: str = ""
    kind: str = "theorem"
    statement: str = ""
    constants: tuple[str, ...] = ()
    rhs_constants: tuple[str, ...] = ()
    module_imports: tuple[str, ...] = ()
    decl_index: int | None = None
    expr_graph: Mapping[str, Any] | None = None
    usage_count: int = 0
    is_ubiquitous: bool = False
    origin: str = ""
    used_theorems: tuple[str, ...] = ()

    @property
    def short_name(self) -> str:
        return self.name.rsplit(".", 1)[-1] if self.name else ""

    @property
    def resolved_origin(self) -> str:
        return self.origin or _infer_origin(self.module, self.name)


@dataclass(frozen=True)
class GoalRecord:
    """One proof-stripped theorem goal queried against a premise finder."""

    goal_id: str
    statement: str = ""
    theorem_name: str = ""
    full_name: str = ""
    source_module: str = ""
    imports: tuple[str, ...] = ()
    constants: tuple[str, ...] = ()
    decl_index: int | None = None
    expr_graph: Mapping[str, Any] | None = None
    split: str = "practice"
    gold_premises: tuple[str, ...] = ()
    gold_premises_with_tactic_helpers: tuple[str, ...] = ()
    tier: str = "standard"
    allowed_candidates: tuple[str, ...] | None = None
    has_sorry: bool = False


def _normalize_decl_kind(raw_kind: str) -> str:
    k = str(raw_kind or "theorem").strip().lower()
    if k in ("thm", "theorem", "defn_prop"):
        return "theorem"
    if k == "lemma":
        return "lemma"
    if k in ("def", "defn", "definition"):
        return "def"
    return k or "theorem"


def _coerce_optional_decl_index(raw: Any, *, context: str) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise TeachBaselinesError(f"{context}: decl_index must be a non-negative int (got {raw!r}).")
    return int(raw)


def _merge_explicit_and_graph_constants(
    explicit: Sequence[str], expr_graph: Mapping[str, Any] | None
) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for c in explicit:
        clean = str(c).strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    if expr_graph is not None:
        for c in extract_graph_constants(expr_graph):
            if c not in seen:
                seen.add(c)
                out.append(c)
    return tuple(out)


def build_module_imports_map(
    records: Sequence[PremiseRecord | GoalRecord | Mapping[str, Any]],
) -> dict[str, tuple[str, ...]]:
    """Aggregate `module -> direct imports` from `theorems.jsonl` / `defs.jsonl` / record objects."""
    by_mod: dict[str, set[str]] = {}
    for rec in records:
        if isinstance(rec, PremiseRecord):
            mod = rec.module.strip()
            imps = rec.module_imports
        elif isinstance(rec, GoalRecord):
            mod = rec.source_module.strip()
            imps = rec.imports
        elif isinstance(rec, Mapping):
            mod = str(rec.get("module") or rec.get("source_module") or "").strip()
            raw_imps = rec.get("module_imports") or rec.get("imports") or ()
            imps = tuple(str(x).strip() for x in raw_imps if str(x).strip())
        else:
            continue
        if mod and imps:
            bucket = by_mod.setdefault(mod, set())
            for imp in imps:
                if imp and imp != mod:
                    bucket.add(imp)
    return {m: tuple(sorted(imps)) for m, imps in sorted(by_mod.items())}


def coerce_premise_record(obj: PremiseRecord | Mapping[str, Any]) -> PremiseRecord:
    """Normalize a `PremiseRecord` or dict (incl. `r8_teach_extract.py` records) into `PremiseRecord`."""
    if isinstance(obj, PremiseRecord):
        stmt = _strip_proof_body_from_statement(obj.statement, obj.kind)
        merged_consts = _merge_explicit_and_graph_constants(obj.constants, obj.expr_graph)
        if stmt != obj.statement or merged_consts != obj.constants:
            return PremiseRecord(
                name=obj.name,
                module=obj.module,
                kind=obj.kind,
                statement=stmt,
                constants=merged_consts,
                rhs_constants=obj.rhs_constants,
                module_imports=obj.module_imports,
                decl_index=obj.decl_index,
                expr_graph=obj.expr_graph,
                usage_count=obj.usage_count,
                is_ubiquitous=obj.is_ubiquitous,
                origin=obj.origin,
                used_theorems=obj.used_theorems,
            )
        return obj
    if not isinstance(obj, Mapping):
        raise TeachBaselinesError(f"Unsupported premise record type: {type(obj).__name__}")

    name = str(
        obj.get("name") or obj.get("full_name") or obj.get("decl_name") or obj.get("id") or ""
    ).strip()
    if not name:
        raise TeachBaselinesError("Premise record requires a non-empty 'name'.")
    module = str(obj.get("module") or obj.get("source_module") or "").strip()
    kind = _normalize_decl_kind(str(obj.get("kind") or obj.get("decl_kind") or "theorem"))
    raw_stmt = str(
        obj.get("statement")
        or obj.get("signature")
        or obj.get("type")
        or obj.get("type_str")
        or ""
    )
    stmt = _strip_proof_body_from_statement(raw_stmt, kind)
    expr_graph = obj.get("type_graph")
    if expr_graph is None:
        expr_graph = obj.get("expr_graph")
    if expr_graph is None:
        expr_graph = obj.get("expr")
    raw_consts = obj.get("constants") or obj.get("deps") or obj.get("used_constants") or ()
    consts = _merge_explicit_and_graph_constants(
        [str(c).strip() for c in raw_consts if str(c).strip()],
        expr_graph,
    )
    raw_rhs = obj.get("rhs_constants") or ()
    rhs_consts = tuple(dict.fromkeys(str(c).strip() for c in raw_rhs if str(c).strip()))
    raw_mod_imps = obj.get("module_imports") or obj.get("imports") or ()
    mod_imps = tuple(dict.fromkeys(str(x).strip() for x in raw_mod_imps if str(x).strip()))
    decl_idx = _coerce_optional_decl_index(obj.get("decl_index"), context=f"premise:{name}")
    usage_count = int(obj.get("usage_count", 0) or 0)
    is_ubiquitous = bool(obj.get("is_ubiquitous", False))
    origin = str(
        obj.get("origin") or _infer_origin(module, name, library=str(obj.get("library") or ""))
    ).strip()
    raw_used = obj.get("used_theorems")
    if raw_used is None:
        raw_used = obj.get("gold_premises") or ()
    used_theorems = tuple(dict.fromkeys(str(x).strip() for x in (raw_used or ()) if str(x).strip()))
    return PremiseRecord(
        name=name,
        module=module,
        kind=kind,
        statement=stmt,
        constants=consts,
        rhs_constants=rhs_consts,
        module_imports=mod_imps,
        decl_index=decl_idx,
        expr_graph=expr_graph,
        usage_count=usage_count,
        is_ubiquitous=is_ubiquitous,
        origin=origin,
        used_theorems=used_theorems,
    )


def coerce_goal_record(obj: GoalRecord | Mapping[str, Any] | Any) -> GoalRecord:
    """Normalize a `GoalRecord`, `r8_teach_extract.py` dict, or `Benchmark40Goal` (blocking proof leaks)."""
    if isinstance(obj, GoalRecord):
        merged_consts = _merge_explicit_and_graph_constants(obj.constants, obj.expr_graph)
        if merged_consts != obj.constants:
            return GoalRecord(
                goal_id=obj.goal_id,
                statement=obj.statement,
                theorem_name=obj.theorem_name,
                full_name=obj.full_name,
                source_module=obj.source_module,
                imports=obj.imports,
                constants=merged_consts,
                decl_index=obj.decl_index,
                expr_graph=obj.expr_graph,
                split=obj.split,
                gold_premises=obj.gold_premises,
                gold_premises_with_tactic_helpers=obj.gold_premises_with_tactic_helpers,
                tier=obj.tier,
                allowed_candidates=obj.allowed_candidates,
                has_sorry=obj.has_sorry,
            )
        return obj
    if isinstance(obj, Mapping):
        leaked = sorted(k for k in obj.keys() if str(k) in FORBIDDEN_GOAL_KEYS and obj[k])
        if leaked:
            raise SplitLeakageError(
                f"Goal record carries forbidden proof-leakage field(s): {leaked}."
            )
        full_name = str(obj.get("full_name") or obj.get("name") or "").strip()
        gid = str(obj.get("goal_id") or obj.get("id") or full_name or "goal").strip()
        stmt = str(
            obj.get("statement")
            or obj.get("statement_code")
            or obj.get("goal_state")
            or obj.get("type")
            or ""
        )
        thm_name = str(
            obj.get("theorem_name")
            or obj.get("decl_name")
            or (full_name.rsplit(".", 1)[-1] if full_name else "")
        ).strip()
        src_mod = str(obj.get("source_module") or obj.get("module") or "").strip()
        raw_imports = obj.get("imports") or obj.get("module_imports") or ()
        imports = tuple(dict.fromkeys(str(x).strip() for x in raw_imports if str(x).strip()))
        expr_graph = obj.get("type_graph")
        if expr_graph is None:
            expr_graph = obj.get("expr_graph")
        if expr_graph is None:
            expr_graph = obj.get("expr")
        raw_consts = obj.get("constants") or obj.get("goal_constants") or ()
        consts = _merge_explicit_and_graph_constants(
            [str(x).strip() for x in raw_consts if str(x).strip()],
            expr_graph,
        )
        decl_idx = _coerce_optional_decl_index(obj.get("decl_index"), context=f"goal:{gid}")
        split = str(obj.get("split") or "practice").strip().lower()
        raw_gold = (
            obj.get("gold_premises")
            if obj.get("gold_premises") is not None
            else (
                obj.get("gold")
                if obj.get("gold") is not None
                else obj.get("used_theorems", ())
            )
        )
        gold = tuple(str(x).strip() for x in (raw_gold or ()) if str(x).strip())
        raw_legacy_gold = (
            obj.get("gold_premises_with_tactic_helpers")
            if obj.get("gold_premises_with_tactic_helpers") is not None
            else obj.get("used_theorems_with_tactic_helpers")
        )
        legacy_gold = tuple(
            str(x).strip() for x in (raw_legacy_gold or ()) if str(x).strip()
        )
        tier = str(obj.get("tier") or "standard").strip()
        raw_allowed = obj.get("allowed_candidates")
        allowed_cands = (
            tuple(str(x).strip() for x in raw_allowed if str(x).strip())
            if raw_allowed is not None
            else None
        )
        axioms = tuple(str(x).strip() for x in (obj.get("axioms") or ()) if str(x).strip())
        has_sorry = bool(obj.get("has_sorry", False)) or ("sorryAx" in axioms) or ("sorryAx" in gold)
        return GoalRecord(
            goal_id=gid,
            statement=stmt,
            theorem_name=thm_name,
            full_name=full_name,
            source_module=src_mod,
            imports=imports,
            constants=consts,
            decl_index=decl_idx,
            expr_graph=expr_graph,
            split=split,
            gold_premises=gold,
            gold_premises_with_tactic_helpers=legacy_gold,
            tier=tier,
            allowed_candidates=allowed_cands,
            has_sorry=has_sorry,
        )

    # Duck-typed support for `forge.benchmark40.Benchmark40Goal`
    if hasattr(obj, "goal_id") and hasattr(obj, "statement_code"):
        return GoalRecord(
            goal_id=str(obj.goal_id),
            statement=str(obj.statement_code),
            theorem_name=str(getattr(obj, "theorem_name", "")),
            full_name="",
            source_module=str(getattr(obj, "source_module", "")),
            imports=tuple(str(x) for x in getattr(obj, "imports", ())),
            constants=(),
            decl_index=None,
            expr_graph=None,
            split=str(getattr(obj, "split", "practice")).strip().lower(),
            gold_premises=(),
            tier=str(getattr(obj, "tier", "standard")),
            allowed_candidates=None,
            has_sorry=False,
        )
    raise TeachBaselinesError(f"Unsupported goal record type: {type(obj).__name__}")


# ---------------------------------------------------------------------------
# Tokenization (CamelCase + snake_case + dotted-name splitting)
# ---------------------------------------------------------------------------
def _is_atomic_anon_token(tok: str) -> bool:
    return bool(
        _ANON_CONST_RE.match(tok) or _ANON_LIT_RE.match(tok) or _ANON_BINDER_RE.match(tok)
    )


def split_identifier_tokens(
    ident: str,
    *,
    include_full: bool = True,
    drop_stopwords: bool = True,
) -> list[str]:
    """Split a Lean identifier on dots, underscores, primes, and CamelCase boundaries.

    Preserves shared anonymizer atomic tokens (`C_000001`, `C_UNK`, `L_000001`, `L_UNK`,
    `v0`, ...) without splitting on `_`.
    """
    raw = str(ident or "").strip()
    if not raw:
        return []
    if _is_atomic_anon_token(raw):
        return [raw.lower()]

    tokens: list[str] = []
    if include_full:
        low_full = raw.lower()
        if not drop_stopwords or low_full not in _STOP_TOKENS:
            tokens.append(low_full)

    dot_parts = [p for p in raw.split(".") if p]
    if len(dot_parts) > 1:
        leaf_low = dot_parts[-1].lower()
        if not drop_stopwords or leaf_low not in _STOP_TOKENS:
            tokens.append(leaf_low)

    for seg in dot_parts:
        if _is_atomic_anon_token(seg):
            tokens.append(seg.lower())
            continue
        for sub in re.split(r"[_']+", seg):
            if not sub:
                continue
            camel_split = _CAMEL_BOUNDARY_2_RE.sub(r"\1 \2", _CAMEL_BOUNDARY_1_RE.sub(r"\1 \2", sub))
            for piece in camel_split.split():
                pl = piece.lower()
                if not pl:
                    continue
                if drop_stopwords and pl in _STOP_TOKENS:
                    continue
                tokens.append(pl)
    return tokens


def tokenize_lean_text(
    text: str,
    *,
    include_full_idents: bool = True,
    include_symbols: bool = True,
    drop_stopwords: bool = True,
) -> list[str]:
    """Tokenize a Lean statement/signature into identifiers, subtokens, and math symbols."""
    src = str(text or "")
    if not src:
        return []
    out: list[str] = []
    for m in _DOTTED_IDENT_RE.finditer(src):
        out.extend(
            split_identifier_tokens(
                m.group(0),
                include_full=include_full_idents,
                drop_stopwords=drop_stopwords,
            )
        )
    if include_symbols:
        for m in _MATH_SYMBOL_RE.finditer(src):
            out.append(m.group(0))
    return out


def extract_namespace_prefixes(names: Iterable[str]) -> set[str]:
    """Extract all non-empty lowercase dotted namespace prefixes from qualified names."""
    out: set[str] = set()
    for raw in names:
        clean = str(raw or "").strip()
        if not clean or "." not in clean:
            continue
        parts = [p.lower() for p in clean.split(".") if p]
        for end in range(1, len(parts)):
            out.add(".".join(parts[:end]))
    return out


def _extract_module_prefixes(module_name: str) -> set[str]:
    clean = str(module_name or "").strip()
    if not clean:
        return set()
    parts = [p.lower() for p in clean.split(".") if p]
    return {".".join(parts[:end]) for end in range(1, len(parts) + 1)}


def _extract_goal_exact_idents(goal: GoalRecord) -> set[str]:
    """Extract exact non-stopword identifiers/constants from goal body + constants + `type_graph`."""
    out: set[str] = set()
    for c in goal.constants:
        if c and c not in _STOP_TOKENS:
            out.add(c)
            if "." in c:
                out.add(c.rsplit(".", 1)[-1])
    stripped_stmt = _strip_goal_decl_header(goal.statement)
    for m in _DOTTED_IDENT_RE.finditer(stripped_stmt):
        tok = m.group(0)
        if tok in _STOP_TOKENS:
            continue
        if goal.theorem_name and tok == goal.theorem_name:
            continue
        if goal.full_name and tok == goal.full_name:
            continue
        out.add(tok)
        if "." in tok:
            out.add(tok.rsplit(".", 1)[-1])
    return out


# ---------------------------------------------------------------------------
# Base Finder & Six Simple Premise-Search Baselines
# ---------------------------------------------------------------------------
class BasePremiseFinder:
    """Common interface for all Round 8 TEACH premise finders.

    All six finders share identical default `exclude_source_module=False`, identical
    `PhysProof.Validation*` / `Mathlib.Tactic*` / `Mathlib.Meta*` hard exclusion,
    explicit `tactic_meta_constants` exclusion, and causal candidate-pool filtering via
    `allowed_candidates`.
    """

    name: str = "base"

    def __init__(
        self,
        corpus: Sequence[PremiseRecord | Mapping[str, Any]],
        *,
        exclude_source_module: bool = False,
        allowed_candidates: Iterable[str] | None = None,
        tactic_meta_constants: Iterable[str] | None = None,
    ) -> None:
        self.corpus: tuple[PremiseRecord, ...] = tuple(coerce_premise_record(p) for p in corpus)
        self.exclude_source_module: bool = bool(exclude_source_module)
        self.default_allowed_candidates: frozenset[str] | None = (
            frozenset(str(c).strip() for c in allowed_candidates if str(c).strip())
            if allowed_candidates is not None
            else None
        )
        self.tactic_meta_constants: frozenset[str] = frozenset(
            str(c).strip() for c in (tactic_meta_constants or ()) if str(c).strip()
        )

    def _resolve_allowed_pool(
        self,
        goal: GoalRecord,
        allowed_candidates: Iterable[str] | None = None,
    ) -> frozenset[str] | None:
        if allowed_candidates is not None:
            return frozenset(str(c).strip() for c in allowed_candidates if str(c).strip())
        if goal.allowed_candidates is not None:
            return frozenset(goal.allowed_candidates)
        return self.default_allowed_candidates

    def _is_excluded(
        self,
        cand: PremiseRecord,
        goal: GoalRecord,
        allowed_pool: frozenset[str] | None = None,
    ) -> bool:
        if _is_forbidden_module(cand.module) or _is_forbidden_module(cand.name):
            return True
        if cand.name in self.tactic_meta_constants:
            return True
        if allowed_pool is not None and cand.name not in allowed_pool:
            return True
        if goal.full_name and cand.name == goal.full_name:
            return True
        if goal.theorem_name:
            if cand.name == goal.theorem_name:
                return True
            if (
                "." not in goal.theorem_name
                and cand.short_name == goal.theorem_name
                and (not goal.source_module or cand.module == goal.source_module)
            ):
                return True
        if (
            goal.source_module
            and cand.module == goal.source_module
            and goal.decl_index is not None
            and cand.decl_index is not None
            and cand.decl_index >= goal.decl_index
        ):
            return True
        if self.exclude_source_module and goal.source_module and cand.module == goal.source_module:
            return True
        return False

    def rank(
        self,
        goal_record: GoalRecord | Mapping[str, Any],
        k: int = 10,
        *,
        allowed_candidates: Iterable[str] | None = None,
    ) -> list[tuple[str, float]]:
        raise NotImplementedError


class BM25Finder(BasePremiseFinder):
    """Classic Okapi BM25 (`k1=1.5, b=0.75`) over tokenized statement & `type_graph` constants."""

    name: str = "bm25"

    def __init__(
        self,
        corpus: Sequence[PremiseRecord | Mapping[str, Any]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        exclude_source_module: bool = False,
        allowed_candidates: Iterable[str] | None = None,
        tactic_meta_constants: Iterable[str] | None = None,
    ) -> None:
        super().__init__(
            corpus,
            exclude_source_module=exclude_source_module,
            allowed_candidates=allowed_candidates,
            tactic_meta_constants=tactic_meta_constants,
        )
        if k1 < 0.0 or not (0.0 <= b <= 1.0):
            raise TeachBaselinesError(f"Invalid BM25 parameters: k1={k1!r}, b={b!r}")
        self.k1: float = float(k1)
        self.b: float = float(b)

        self._doc_tfs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for rec in self.corpus:
            parts: list[str] = []
            if rec.statement:
                # Strip theorem/lemma declaration name from candidate signature too for symmetry
                parts.append(_strip_goal_decl_header(rec.statement) if rec.kind in ("theorem", "lemma") else rec.statement)
            if rec.constants:
                parts.append(" ".join(rec.constants))
            if not parts:
                parts.append(rec.name)
            toks = tokenize_lean_text(" ".join(parts))
            tf = Counter(toks)
            self._doc_tfs.append(tf)
            self._doc_lens.append(len(toks))
            for tok in tf:
                df[tok] += 1

        n_docs = len(self.corpus)
        self._avgdl: float = (sum(self._doc_lens) / float(n_docs)) if n_docs else 1.0
        if self._avgdl <= 0.0:
            self._avgdl = 1.0
        self._idf: dict[str, float] = {
            tok: math.log(((n_docs - freq + 0.5) / (freq + 0.5)) + 1.0)
            for tok, freq in df.items()
        }

    def rank(
        self,
        goal_record: GoalRecord | Mapping[str, Any],
        k: int = 10,
        *,
        allowed_candidates: Iterable[str] | None = None,
    ) -> list[tuple[str, float]]:
        if k <= 0 or not self.corpus:
            return []
        goal = coerce_goal_record(goal_record)
        allowed_pool = self._resolve_allowed_pool(goal, allowed_candidates)
        body_stmt = _strip_goal_decl_header(goal.statement)
        query_src = body_stmt + (" " + " ".join(goal.constants) if goal.constants else "")
        q_tokens = Counter(tokenize_lean_text(query_src))
        if not q_tokens:
            return []

        k1 = self.k1
        b = self.b
        avgdl = self._avgdl
        idf = self._idf

        scored: list[tuple[float, str]] = []
        for idx, cand in enumerate(self.corpus):
            if self._is_excluded(cand, goal, allowed_pool):
                continue
            tf = self._doc_tfs[idx]
            dl = self._doc_lens[idx]
            if dl == 0:
                continue
            denom_base = k1 * (1.0 - b + b * (dl / avgdl))
            score = 0.0
            for tok, qf in q_tokens.items():
                f = tf.get(tok, 0)
                if f <= 0:
                    continue
                tok_idf = idf.get(tok, 0.0)
                if tok_idf <= 0.0:
                    continue
                score += qf * tok_idf * ((f * (k1 + 1.0)) / (f + denom_base))
            if score > 0.0:
                scored.append((score, cand.name))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [(name, round(sc, 8)) for sc, name in scored[:k]]


class NameMatchFinder(BasePremiseFinder):
    """Identifier / qualified-namespace / symbol overlap + TF-IDF Jaccard over candidate names/modules."""

    name: str = "name_match"

    def __init__(
        self,
        corpus: Sequence[PremiseRecord | Mapping[str, Any]],
        *,
        w_jaccard: float = 0.55,
        w_ident: float = 0.30,
        w_namespace: float = 0.15,
        exclude_source_module: bool = False,
        allowed_candidates: Iterable[str] | None = None,
        tactic_meta_constants: Iterable[str] | None = None,
    ) -> None:
        super().__init__(
            corpus,
            exclude_source_module=exclude_source_module,
            allowed_candidates=allowed_candidates,
            tactic_meta_constants=tactic_meta_constants,
        )
        self.w_jaccard: float = float(w_jaccard)
        self.w_ident: float = float(w_ident)
        self.w_namespace: float = float(w_namespace)

        self._cand_toks: list[frozenset[str]] = []
        self._cand_ns: list[frozenset[str]] = []
        self._cand_short_lower: list[str] = []
        self._cand_name_lower: list[str] = []
        df: Counter[str] = Counter()

        for rec in self.corpus:
            name_toks = set(split_identifier_tokens(rec.name, include_full=True))
            if rec.module:
                name_toks.update(split_identifier_tokens(rec.module, include_full=True))
            ftoks = frozenset(name_toks)
            self._cand_toks.append(ftoks)
            ns = extract_namespace_prefixes([rec.name]) | _extract_module_prefixes(rec.module)
            self._cand_ns.append(frozenset(ns))
            self._cand_short_lower.append(rec.short_name.lower())
            self._cand_name_lower.append(rec.name.lower())
            for tok in ftoks:
                df[tok] += 1

        n_docs = len(self.corpus)
        self._idf: dict[str, float] = {
            tok: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0
            for tok, freq in df.items()
        }

    def rank(
        self,
        goal_record: GoalRecord | Mapping[str, Any],
        k: int = 10,
        *,
        allowed_candidates: Iterable[str] | None = None,
    ) -> list[tuple[str, float]]:
        if k <= 0 or not self.corpus:
            return []
        goal = coerce_goal_record(goal_record)
        allowed_pool = self._resolve_allowed_pool(goal, allowed_candidates)
        body_stmt = _strip_goal_decl_header(goal.statement)
        query_src = body_stmt + (" " + " ".join(goal.constants) if goal.constants else "")
        goal_toks = set(tokenize_lean_text(query_src, include_full_idents=True, include_symbols=False))
        goal_idents = _extract_goal_exact_idents(goal)
        goal_idents_lower = {g.lower() for g in goal_idents if len(g) >= 2}

        goal_ns = extract_namespace_prefixes(goal.constants)
        goal_ns |= extract_namespace_prefixes(m.group(0) for m in _DOTTED_IDENT_RE.finditer(body_stmt))
        for imp in goal.imports:
            goal_ns |= _extract_module_prefixes(imp)

        if not goal_toks and not goal_idents_lower and not goal_ns:
            return []

        idf = self._idf
        default_w = math.log(len(self.corpus) + 1.0) + 1.0

        scored: list[tuple[float, str]] = []
        for idx, cand in enumerate(self.corpus):
            if self._is_excluded(cand, goal, allowed_pool):
                continue
            ctoks = self._cand_toks[idx]
            cns = self._cand_ns[idx]
            cshort = self._cand_short_lower[idx]
            cfull = self._cand_name_lower[idx]

            # 1. Weighted TF-IDF Jaccard between goal body/graph tokens and candidate name/module tokens
            inter = goal_toks & ctoks
            if inter:
                union = goal_toks | ctoks
                num = sum(idf.get(t, default_w) for t in inter)
                den = sum(idf.get(t, default_w) for t in union)
                j_tfidf = (num / den) if den > 0.0 else 0.0
            else:
                j_tfidf = 0.0

            # 2. Exact identifier / compound snake_case symbol overlap
            ident_hits = 0.0
            if goal_idents_lower:
                for gi in goal_idents_lower:
                    if gi == cfull or gi == cshort:
                        ident_hits += 1.0
                    elif (
                        not _ANON_CONST_RE.match(gi.upper())
                        and len(gi) >= 3
                        and (cshort.startswith(gi + "_") or f"_{gi}_" in f"_{cshort}_")
                    ):
                        ident_hits += 0.65
                ident_score = min(1.0, ident_hits / max(1.0, min(4.0, float(len(goal_idents_lower)))))
            else:
                ident_score = 0.0

            # 3. Qualified-namespace Jaccard overlap
            if goal_ns and cns:
                ns_inter = len(goal_ns & cns)
                ns_score = ns_inter / float(len(goal_ns | cns)) if ns_inter else 0.0
            else:
                ns_score = 0.0

            total = (
                self.w_jaccard * j_tfidf
                + self.w_ident * ident_score
                + self.w_namespace * ns_score
            )
            if total > 0.0:
                scored.append((total, cand.name))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [(name, round(sc, 8)) for sc, name in scored[:k]]


class HybridBM25NameFinder(BasePremiseFinder):
    """Calibrated linear / Reciprocal-Rank-Fusion (RRF) combination of BM25 + NameMatch.

    Hyperparameters (`fusion_mode`, `alpha`, `rrf_k`) are tuned strictly on the practice split.
    """

    name: str = "hybrid_bm25_name"

    def __init__(
        self,
        corpus: Sequence[PremiseRecord | Mapping[str, Any]],
        *,
        fusion_mode: str = "rrf",
        alpha: float = 0.5,
        rrf_k: int = 60,
        k1: float = 1.5,
        b: float = 0.75,
        exclude_source_module: bool = False,
        allowed_candidates: Iterable[str] | None = None,
        tactic_meta_constants: Iterable[str] | None = None,
    ) -> None:
        super().__init__(
            corpus,
            exclude_source_module=exclude_source_module,
            allowed_candidates=allowed_candidates,
            tactic_meta_constants=tactic_meta_constants,
        )
        if fusion_mode not in ("rrf", "linear"):
            raise TeachBaselinesError(
                f"Unsupported fusion_mode={fusion_mode!r}; expected 'rrf' or 'linear'."
            )
        if not (0.0 <= float(alpha) <= 1.0):
            raise TeachBaselinesError(f"alpha must lie in [0, 1] (got {alpha!r})")
        if isinstance(rrf_k, bool) or int(rrf_k) < 1:
            raise TeachBaselinesError(f"rrf_k must be >= 1 (got {rrf_k!r})")

        self.fusion_mode: str = fusion_mode
        self.alpha: float = float(alpha)
        self.rrf_k: int = int(rrf_k)
        self.bm25 = BM25Finder(
            self.corpus,
            k1=k1,
            b=b,
            exclude_source_module=exclude_source_module,
            allowed_candidates=allowed_candidates,
            tactic_meta_constants=tactic_meta_constants,
        )
        self.name_match = NameMatchFinder(
            self.corpus,
            exclude_source_module=exclude_source_module,
            allowed_candidates=allowed_candidates,
            tactic_meta_constants=tactic_meta_constants,
        )
        self.calibrated: bool = False
        self.calibration_summary: dict[str, Any] = {}

    def _fuse(
        self,
        bm25_ranked: Sequence[tuple[str, float]],
        name_ranked: Sequence[tuple[str, float]],
        *,
        fusion_mode: str,
        alpha: float,
        rrf_k: int,
        k: int,
    ) -> list[tuple[str, float]]:
        if k <= 0:
            return []
        cand_names = {n for n, _ in bm25_ranked} | {n for n, _ in name_ranked}
        if not cand_names:
            return []

        scores: dict[str, float] = {}
        if fusion_mode == "rrf":
            b_ranks = {n: idx + 1 for idx, (n, _) in enumerate(bm25_ranked)}
            n_ranks = {n: idx + 1 for idx, (n, _) in enumerate(name_ranked)}
            for cname in cand_names:
                sb = (1.0 / (rrf_k + b_ranks[cname])) if cname in b_ranks else 0.0
                sn = (1.0 / (rrf_k + n_ranks[cname])) if cname in n_ranks else 0.0
                scores[cname] = alpha * sb + (1.0 - alpha) * sn
        else:
            b_max = max((s for _, s in bm25_ranked), default=0.0)
            n_max = max((s for _, s in name_ranked), default=0.0)
            b_map = {n: (s / b_max if b_max > 0.0 else 0.0) for n, s in bm25_ranked}
            n_map = {n: (s / n_max if n_max > 0.0 else 0.0) for n, s in name_ranked}
            for cname in cand_names:
                scores[cname] = alpha * b_map.get(cname, 0.0) + (1.0 - alpha) * n_map.get(cname, 0.0)

        ordered = sorted(
            ((sc, n) for n, sc in scores.items() if sc > 0.0),
            key=lambda item: (-item[0], item[1]),
        )
        return [(n, round(sc, 8)) for sc, n in ordered[:k]]

    def calibrate(
        self,
        practice_goals: Sequence[GoalRecord | Mapping[str, Any]],
        *,
        k: int = 10,
        metric: str = "recall",
        forbidden_goal_ids: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        """Grid-search `(fusion_mode, alpha, rrf_k)` strictly on the practice split (fail-closed)."""
        if metric not in ("recall", "mrr"):
            raise TeachBaselinesError(f"Unsupported metric={metric!r}; expected 'recall' or 'mrr'.")
        split_sha = assert_no_test_split_leakage(
            practice_goals,
            forbidden_goal_ids=forbidden_goal_ids,
            context="HybridBM25NameFinder.calibrate",
        )
        goals = [coerce_goal_record(g) for g in practice_goals]
        eligible = [g for g in goals if g.gold_premises and not g.has_sorry]
        if not eligible:
            raise TeachBaselinesError(
                "HybridBM25NameFinder.calibrate requires at least one non-empty-gold, non-sorry goal."
            )
        pool_k = max(k * 4, 64)
        precomputed = [
            (g, self.bm25.rank(g, k=pool_k), self.name_match.rank(g, k=pool_k))
            for g in eligible
        ]

        candidates: list[tuple[str, float, int]] = []
        for alpha_step in range(0, 11):
            alpha = round(alpha_step * 0.1, 2)
            candidates.append(("linear", alpha, 60))
            for rrf_k in (10, 30, 60):
                candidates.append(("rrf", alpha, rrf_k))

        best_key: tuple[float, float] = (-1.0, -1.0)
        best_cfg: tuple[str, float, int] = (self.fusion_mode, self.alpha, self.rrf_k)

        for fmode, alpha, rrf_k in candidates:
            recalls: list[float] = []
            mrrs: list[float] = []
            for g, b_res, n_res in precomputed:
                fused = self._fuse(b_res, n_res, fusion_mode=fmode, alpha=alpha, rrf_k=rrf_k, k=k)
                recalls.append(recall_at_k(fused, g.gold_premises, k=k))
                mrrs.append(mrr(fused, g.gold_premises))
            mean_rec = sum(recalls) / float(len(recalls))
            mean_m = sum(mrrs) / float(len(mrrs))
            key = (mean_rec, mean_m) if metric == "recall" else (mean_m, mean_rec)
            if key > best_key:
                best_key = key
                best_cfg = (fmode, alpha, rrf_k)

        self.fusion_mode, self.alpha, self.rrf_k = best_cfg
        self.calibrated = True
        self.calibration_summary = {
            "practice_split_sha256": split_sha,
            "n_practice_goals": len(eligible),
            "metric": metric,
            "k": int(k),
            "fusion_mode": self.fusion_mode,
            "alpha": self.alpha,
            "rrf_k": self.rrf_k,
            "best_primary_score": round(best_key[0], 6),
            "best_secondary_score": round(best_key[1], 6),
        }
        return dict(self.calibration_summary)

    def rank(
        self,
        goal_record: GoalRecord | Mapping[str, Any],
        k: int = 10,
        *,
        allowed_candidates: Iterable[str] | None = None,
    ) -> list[tuple[str, float]]:
        if k <= 0 or not self.corpus:
            return []
        pool_k = max(k * 4, 64)
        b_res = self.bm25.rank(goal_record, k=pool_k, allowed_candidates=allowed_candidates)
        n_res = self.name_match.rank(goal_record, k=pool_k, allowed_candidates=allowed_candidates)
        return self._fuse(
            b_res,
            n_res,
            fusion_mode=self.fusion_mode,
            alpha=self.alpha,
            rrf_k=self.rrf_k,
            k=k,
        )


class TwoStepSearchFinder(BasePremiseFinder):
    """Reproduces Round 7 ENGINE-1 two-step import declaration search (`expand_defs=True`).

    Pass 1 ranks reachable declarations from `goal.imports` (plus transitive `PhysProof.*` /
    `TauCeti.*` imports up to `max_depth`) matching goal statement / `type_graph` constants.
    Pass 2 unfolds top matched `def`/`abbrev`/`structure`/`inductive`/`class` signatures
    (and `type_graph` constants) to extract distinctive RHS identifiers and surfaces 2-hop
    theorems proving/using them.
    """

    name: str = "two_step_search"

    def __init__(
        self,
        corpus: Sequence[PremiseRecord | Mapping[str, Any]],
        *,
        module_imports: Mapping[str, Sequence[str]] | None = None,
        max_depth: int = 2,
        expand_defs: bool = True,
        pass1_fraction: float = 0.625,
        exclude_source_module: bool = False,
        allowed_candidates: Iterable[str] | None = None,
        strict_imports: bool = False,
        tactic_meta_constants: Iterable[str] | None = None,
    ) -> None:
        super().__init__(
            corpus,
            exclude_source_module=exclude_source_module,
            allowed_candidates=allowed_candidates,
            tactic_meta_constants=tactic_meta_constants,
        )
        # Auto-aggregate `module_imports` from corpus records (`theorems.jsonl` / `defs.jsonl`)
        merged_imps: dict[str, set[str]] = {
            m: set(imps) for m, imps in build_module_imports_map(self.corpus).items()
        }
        for m, imps in (module_imports or {}).items():
            m_clean = str(m).strip()
            if not m_clean:
                continue
            bucket = merged_imps.setdefault(m_clean, set())
            for x in imps:
                x_clean = str(x).strip()
                if x_clean and x_clean != m_clean:
                    bucket.add(x_clean)
        self.module_imports: dict[str, tuple[str, ...]] = {
            m: tuple(sorted(imps)) for m, imps in merged_imps.items()
        }
        self.max_depth: int = max(0, int(max_depth))
        self.expand_defs: bool = bool(expand_defs)
        self.pass1_fraction: float = float(pass1_fraction)
        self.strict_imports: bool = bool(strict_imports)

        self._by_module: dict[str, list[PremiseRecord]] = {}
        for rec in self.corpus:
            self._by_module.setdefault(rec.module, []).append(rec)

    def _extract_query_identifiers(self, goal: GoalRecord) -> tuple[list[str], set[str]]:
        ordered: list[str] = []
        seen: set[str] = set()
        body_stmt = _strip_goal_decl_header(goal.statement)
        raw_sources: list[str] = list(goal.constants)
        raw_sources.extend(_DOTTED_IDENT_RE.findall(body_stmt))
        for raw in raw_sources:
            for candidate in (raw, raw.rsplit(".", 1)[-1]) if "." in raw else (raw,):
                if (
                    not candidate
                    or candidate in _TWOSTEP_STOP_IDENTIFIERS
                    or candidate == goal.theorem_name
                    or candidate == goal.full_name
                ):
                    continue
                if len(candidate) == 1 and not candidate.isupper():
                    continue
                if candidate not in seen:
                    seen.add(candidate)
                    ordered.append(candidate)
        return ordered, seen

    def _reachable_decls(
        self,
        goal: GoalRecord,
        allowed_pool: frozenset[str] | None = None,
    ) -> tuple[list[tuple[PremiseRecord, int]], list[str]]:
        forbidden_mod = goal.source_module.strip()
        if forbidden_mod and any(imp.strip() == forbidden_mod for imp in goal.imports):
            raise SplitLeakageError(
                f"Anti-leakage violation: goal {goal.goal_id!r} directly imports its own "
                f"source_module {forbidden_mod!r}."
            )

        if not goal.imports:
            if self.strict_imports:
                return [], []
            decls = [
                (rec, 0)
                for rec in self.corpus
                if not self._is_excluded(rec, goal, allowed_pool)
            ]
            mods = sorted({rec.module for rec, _ in decls if rec.module})
            return decls, mods

        queue: deque[tuple[str, int]] = deque((imp.strip(), 0) for imp in goal.imports if imp.strip())
        visited: set[str] = set()
        scanned_modules: list[str] = []
        out: list[tuple[PremiseRecord, int]] = []

        # When causal `decl_index` is present and `exclude_source_module` is False,
        # also include earlier same-module declarations (`cand.decl_index < goal.decl_index`).
        if (
            not self.exclude_source_module
            and forbidden_mod
            and goal.decl_index is not None
            and not _is_forbidden_module(forbidden_mod)
        ):
            visited.add(forbidden_mod)
            scanned_modules.append(forbidden_mod)
            for rec in self._by_module.get(forbidden_mod, ()):
                if not self._is_excluded(rec, goal, allowed_pool):
                    out.append((rec, 0))

        while queue:
            mod, depth = queue.popleft()
            if mod in visited or _is_forbidden_module(mod):
                continue
            if self.exclude_source_module and forbidden_mod and mod == forbidden_mod:
                continue
            visited.add(mod)
            scanned_modules.append(mod)

            for rec in self._by_module.get(mod, ()):
                if not self._is_excluded(rec, goal, allowed_pool):
                    out.append((rec, depth))

            origin = _infer_origin(mod)
            if origin in DOMAIN_ORIGINS and depth < self.max_depth:
                for sub_imp in self.module_imports.get(mod, ()):
                    if (
                        _infer_origin(sub_imp) in DOMAIN_ORIGINS
                        and sub_imp not in visited
                        and not _is_forbidden_module(sub_imp)
                        and not (self.exclude_source_module and forbidden_mod and sub_imp == forbidden_mod)
                    ):
                        queue.append((sub_imp, depth + 1))

        return out, scanned_modules

    def _record_sig_idents(self, rec: PremiseRecord) -> set[str]:
        idents = set(_SIMPLE_IDENT_RE.findall(rec.statement)) | set(_DOTTED_IDENT_RE.findall(rec.statement))
        for c in rec.constants:
            idents.add(c)
            if "." in c:
                idents.add(c.rsplit(".", 1)[-1])
        return idents - _TWOSTEP_STOP_IDENTIFIERS

    def rank_with_trace(
        self,
        goal_record: GoalRecord | Mapping[str, Any],
        k: int = 10,
        *,
        allowed_candidates: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        """Execute 2-step search and return ranked list plus Pass-1/Pass-2 audit trace."""
        goal = coerce_goal_record(goal_record)
        if k <= 0 or not self.corpus:
            return {
                "goal_id": goal.goal_id,
                "ranked": [],
                "pass1_hits": [],
                "pass2_hits": [],
                "expanded_identifiers": [],
                "scanned_modules": [],
            }

        allowed_pool = self._resolve_allowed_pool(goal, allowed_candidates)
        ordered_ids, id_set = self._extract_query_identifiers(goal)
        all_decls, scanned_modules = self._reachable_decls(goal, allowed_pool)
        direct_imports = {imp.strip() for imp in goal.imports if imp.strip()}

        pass1_candidates: list[tuple[float, int, str, str, PremiseRecord]] = []
        for rec, depth in all_decls:
            short_name = rec.short_name
            sig_idents = self._record_sig_idents(rec)
            origin = rec.resolved_origin
            score = 0.0

            # 1. Exact symbol match
            if short_name in id_set or rec.name in id_set:
                score += 120.0 if rec.kind in DEF_LIKE_KINDS else 55.0

            # 2. Compound snake_case match
            name_lower = short_name.lower()
            for sym in ordered_ids:
                sym_l = sym.lower()
                if len(sym_l) >= 2 and (
                    sym_l == name_lower
                    or name_lower.startswith(sym_l + "_")
                    or f"_{sym_l}_" in f"_{name_lower}_"
                ):
                    score += 22.0

            # 3. Signature / `type_graph` constant overlap
            shared = id_set & sig_idents
            score += 5.0 * len(shared)

            if score <= 0.0:
                continue

            # 4. Priority boosts for direct imports & PhysProof/TauCeti definitions
            if depth == 0:
                score += 10.0
            elif depth == 1:
                score += 4.0
            if origin in DOMAIN_ORIGINS:
                score += 12.0
            if rec.kind in ("def", "abbrev", "structure", "inductive"):
                score += 6.0

            pass1_candidates.append((score, depth, rec.module, rec.name, rec))

        pass1_candidates.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))

        if self.expand_defs and k > 1:
            pass1_limit = max(1, min(10, int(math.ceil(k * self.pass1_fraction))))
            if pass1_limit >= k:
                pass1_limit = max(1, k - 1)
        else:
            pass1_limit = k

        selected: list[tuple[float, PremiseRecord, int]] = []
        seen_names: set[str] = set()
        pass1_hits: list[str] = []
        for sc, _depth, _mod, dname, rec in pass1_candidates:
            if dname in seen_names:
                continue
            seen_names.add(dname)
            selected.append((sc, rec, 1))
            pass1_hits.append(dname)
            if len(selected) >= pass1_limit:
                break

        expanded_query_ids: list[str] = []
        pass2_hits: list[str] = []

        if self.expand_defs and len(selected) < k:
            exp_set: set[str] = set()
            for _sc, h_rec, _p in selected[:6]:
                if h_rec.kind in DEF_LIKE_KINDS:
                    sn = h_rec.short_name
                    if sn not in _TWOSTEP_STOP_IDENTIFIERS and sn != goal.theorem_name and len(sn) >= 3:
                        exp_set.add(sn)
                    # Unfold RHS distinctive identifiers from matched definitions/abbrevs:
                    # includes `rhs_constants` from real `defs.jsonl` (whose `statement` is type-only!),
                    # plus `statement` and `constants` fallback.
                    rhs_tokens = set(_SIMPLE_IDENT_RE.findall(h_rec.statement)) | set(
                        _DOTTED_IDENT_RE.findall(h_rec.statement)
                    )
                    explicit_rhs: set[str] = set()
                    for c in h_rec.rhs_constants:
                        explicit_rhs.add(c)
                        if "." in c:
                            explicit_rhs.add(c.rsplit(".", 1)[-1])
                    for c in h_rec.constants:
                        rhs_tokens.add(c)
                        if "." in c:
                            rhs_tokens.add(c.rsplit(".", 1)[-1])
                    for tok in explicit_rhs:
                        if (
                            tok not in _TWOSTEP_STOP_IDENTIFIERS
                            and tok != goal.theorem_name
                            and tok != h_rec.short_name
                            and tok != h_rec.name
                        ):
                            exp_set.add(tok)
                    for tok in rhs_tokens:
                        if (
                            tok not in _TWOSTEP_STOP_IDENTIFIERS
                            and tok != goal.theorem_name
                            and tok != h_rec.short_name
                            and (len(tok) >= 4 or _ANON_CONST_RE.match(tok))
                        ):
                            exp_set.add(tok)
            exp_set -= id_set
            expanded_query_ids = sorted(exp_set)

            if exp_set:
                pass2_candidates: list[tuple[float, int, str, str, PremiseRecord]] = []
                for rec, depth in all_decls:
                    if rec.name in seen_names:
                        continue
                    short_name = rec.short_name
                    sig_idents = self._record_sig_idents(rec)
                    origin = rec.resolved_origin
                    sc2 = 0.0
                    if short_name in exp_set or rec.name in exp_set:
                        sc2 += 95.0 if rec.kind in DEF_LIKE_KINDS else 55.0
                    name_lower = short_name.lower()
                    for sym in expanded_query_ids:
                        sl = sym.lower()
                        if (len(sl) >= 4 or _ANON_CONST_RE.match(sym)) and (
                            sl == name_lower
                            or name_lower.startswith(sl + "_")
                            or f"_{sl}_" in f"_{name_lower}_"
                        ):
                            sc2 += 26.0
                    shared2 = exp_set & sig_idents
                    sc2 += 18.0 * len(shared2)
                    if sc2 <= 0.0:
                        continue
                    if rec.module in direct_imports or (not direct_imports and depth == 0):
                        sc2 += 14.0
                    elif depth == 1:
                        sc2 += 4.0
                    if origin in DOMAIN_ORIGINS:
                        sc2 += 12.0
                    pass2_candidates.append((sc2, depth, rec.module, rec.name, rec))

                pass2_candidates.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))
                for sc2, _depth, _mod, dname, rec in pass2_candidates:
                    if dname in seen_names:
                        continue
                    seen_names.add(dname)
                    selected.append((sc2, rec, 2))
                    pass2_hits.append(dname)
                    if len(selected) >= k:
                        break

            # Backfill deterministically from Pass-1 tail if Pass-2 left open slots
            if len(selected) < k:
                for sc, _depth, _mod, dname, rec in pass1_candidates:
                    if dname in seen_names:
                        continue
                    seen_names.add(dname)
                    selected.append((sc, rec, 1))
                    if len(selected) >= k:
                        break

        selected.sort(key=lambda item: (-item[0], item[1].name))
        ranked = [(rec.name, round(sc, 8)) for sc, rec, _p in selected[:k]]
        return {
            "goal_id": goal.goal_id,
            "ranked": ranked,
            "pass1_hits": pass1_hits,
            "pass2_hits": pass2_hits,
            "expanded_identifiers": expanded_query_ids[:32],
            "scanned_modules": scanned_modules,
        }

    def rank(
        self,
        goal_record: GoalRecord | Mapping[str, Any],
        k: int = 10,
        *,
        allowed_candidates: Iterable[str] | None = None,
    ) -> list[tuple[str, float]]:
        return self.rank_with_trace(goal_record, k=k, allowed_candidates=allowed_candidates)["ranked"]


class MostUsedFinder(BasePremiseFinder):
    """Popularity baseline aligned with `r8_teach_extract.py` (29 core primitives + >5% doc-freq cutoff)."""

    name: str = "most_used"

    def __init__(
        self,
        corpus: Sequence[PremiseRecord | Mapping[str, Any]],
        *,
        usage_counts: Mapping[str, int] | None = None,
        ubiquitous: frozenset[str] = CORE_UBIQUITOUS_PRIMITIVES,
        ubiquitous_manifest: Mapping[str, Any] | None = None,
        max_doc_freq_ratio: float = UBIQUITOUS_DOC_FREQ_THRESHOLD,
        n_train_docs: int | None = None,
        min_theorems_for_freq_filter: int = 20,
        exclude_source_module: bool = False,
        allowed_candidates: Iterable[str] | None = None,
        tactic_meta_constants: Iterable[str] | None = None,
    ) -> None:
        tm_set: set[str] = {str(c).strip() for c in (tactic_meta_constants or ()) if str(c).strip()}
        ubiq_set: set[str] = set(ubiquitous)
        if ubiquitous_manifest is not None:
            for key in ("dropped_all", "core_primitives", "freq_dropped", "tactic_meta_constants"):
                for item in ubiquitous_manifest.get(key) or ():
                    if isinstance(item, str) and item.strip():
                        ubiq_set.add(item.strip())
                        if key == "tactic_meta_constants":
                            tm_set.add(item.strip())
            if "doc_freq_threshold" in ubiquitous_manifest:
                max_doc_freq_ratio = float(ubiquitous_manifest["doc_freq_threshold"])

        super().__init__(
            corpus,
            exclude_source_module=exclude_source_module,
            allowed_candidates=allowed_candidates,
            tactic_meta_constants=tm_set,
        )

        self.ubiquitous: frozenset[str] = frozenset(ubiq_set)
        self.max_doc_freq_ratio: float = float(max_doc_freq_ratio)
        self.min_theorems_for_freq_filter: int = max(1, int(min_theorems_for_freq_filter))

        counts: dict[str, int] = {}
        if usage_counts is not None:
            for k_name, cnt in usage_counts.items():
                counts[str(k_name).strip()] = max(0, int(cnt))
        else:
            for rec in self.corpus:
                if rec.usage_count > 0:
                    counts[rec.name] = int(rec.usage_count)

        ranked_pool: list[tuple[float, PremiseRecord]] = []
        for rec in self.corpus:
            if rec.is_ubiquitous or rec.name in self.ubiquitous or rec.short_name in self.ubiquitous:
                continue
            cnt = counts.get(rec.name, 0) if usage_counts is not None else counts.get(rec.name, rec.usage_count)
            if cnt <= 0:
                continue
            if (
                n_train_docs is not None
                and n_train_docs >= self.min_theorems_for_freq_filter
                and (cnt / float(n_train_docs)) > self.max_doc_freq_ratio
            ):
                continue
            ranked_pool.append((float(cnt), rec))

        ranked_pool.sort(key=lambda item: (-item[0], item[1].name))
        self._ranked_pool: tuple[tuple[float, PremiseRecord], ...] = tuple(ranked_pool)
        self.train_split_sha256: str = ""

    @classmethod
    def from_training_goals(
        cls,
        corpus: Sequence[PremiseRecord | Mapping[str, Any]],
        train_goals: Sequence[GoalRecord | Mapping[str, Any]],
        *,
        forbidden_goal_ids: Iterable[str] | None = None,
        ubiquitous: frozenset[str] = CORE_UBIQUITOUS_PRIMITIVES,
        ubiquitous_manifest: Mapping[str, Any] | None = None,
        max_doc_freq_ratio: float = UBIQUITOUS_DOC_FREQ_THRESHOLD,
        min_theorems_for_freq_filter: int = 20,
        exclude_source_module: bool = False,
        allowed_candidates: Iterable[str] | None = None,
    ) -> MostUsedFinder:
        """Fit popularity counts strictly from training/practice goals (fail-closed anti-leakage)."""
        split_sha = assert_no_test_split_leakage(
            train_goals,
            forbidden_goal_ids=forbidden_goal_ids,
            context="MostUsedFinder.from_training_goals",
        )
        counts: Counter[str] = Counter()
        n_docs = 0
        for g_raw in train_goals:
            g = coerce_goal_record(g_raw)
            n_docs += 1
            for prem in set(g.gold_premises):
                counts[prem] += 1
        finder = cls(
            corpus,
            usage_counts=counts,
            ubiquitous=ubiquitous,
            ubiquitous_manifest=ubiquitous_manifest,
            max_doc_freq_ratio=max_doc_freq_ratio,
            n_train_docs=n_docs,
            min_theorems_for_freq_filter=min_theorems_for_freq_filter,
            exclude_source_module=exclude_source_module,
            allowed_candidates=allowed_candidates,
        )
        finder.train_split_sha256 = split_sha
        return finder

    def rank(
        self,
        goal_record: GoalRecord | Mapping[str, Any],
        k: int = 10,
        *,
        allowed_candidates: Iterable[str] | None = None,
    ) -> list[tuple[str, float]]:
        if k <= 0 or not self._ranked_pool:
            return []
        goal = coerce_goal_record(goal_record)
        allowed_pool = self._resolve_allowed_pool(goal, allowed_candidates)
        out: list[tuple[str, float]] = []
        for score, rec in self._ranked_pool:
            if self._is_excluded(rec, goal, allowed_pool):
                continue
            out.append((rec.name, round(score, 8)))
            if len(out) >= k:
                break
        return out


class SameFileTop10Finder(BasePremiseFinder):
    """6th simple baseline: ranks premises by usage frequency in strictly earlier theorems of the SAME Lean file.

    Causal ordering uses `other.decl_index < query.decl_index` (from `Lean.declRangeExt`),
    with deterministic tie-breaking by global training-snapshot usage count then alphabetical
    name (zero future-theorem leakage). At exam time (`T2`), standalone goal files with no
    strictly earlier theorems return `[]` gracefully (0-score fallback).
    """

    name: str = "same_file_top10"

    def __init__(
        self,
        corpus: Sequence[PremiseRecord | Mapping[str, Any]],
        *,
        earlier_theorems: Sequence[GoalRecord | PremiseRecord | Mapping[str, Any]] | None = None,
        global_usage_counts: Mapping[str, int] | None = None,
        ubiquitous: frozenset[str] = CORE_UBIQUITOUS_PRIMITIVES,
        ubiquitous_manifest: Mapping[str, Any] | None = None,
        exclude_source_module: bool = False,
        allowed_candidates: Iterable[str] | None = None,
        tactic_meta_constants: Iterable[str] | None = None,
    ) -> None:
        tm_set: set[str] = {str(c).strip() for c in (tactic_meta_constants or ()) if str(c).strip()}
        ubiq_set: set[str] = set(ubiquitous)
        if ubiquitous_manifest is not None:
            for key in ("dropped_all", "core_primitives", "freq_dropped", "tactic_meta_constants"):
                for item in ubiquitous_manifest.get(key) or ():
                    if isinstance(item, str) and item.strip():
                        ubiq_set.add(item.strip())
                        if key == "tactic_meta_constants":
                            tm_set.add(item.strip())
        super().__init__(
            corpus,
            exclude_source_module=exclude_source_module,
            allowed_candidates=allowed_candidates,
            tactic_meta_constants=tm_set,
        )
        self.ubiquitous: frozenset[str] = frozenset(ubiq_set)
        self._corpus_by_name: dict[str, PremiseRecord] = {rec.name: rec for rec in self.corpus}

        # Deterministic global tie-break counts from explicit map, PremiseRecord.usage_count, and corpus used_theorems.
        gcounts: Counter[str] = Counter()
        for rec in self.corpus:
            if rec.usage_count > 0:
                gcounts[rec.name] = max(gcounts[rec.name], int(rec.usage_count))
            for prem in set(rec.used_theorems):
                gcounts[prem] += 1
        if global_usage_counts is not None:
            for k_name, cnt in global_usage_counts.items():
                gcounts[str(k_name).strip()] = max(0, int(cnt))
        self.global_usage_counts: dict[str, int] = dict(gcounts)

        # Index per-module theorem premise histories: module -> list[(decl_index, name, used_theorems)]
        by_mod: dict[str, list[tuple[int, str, tuple[str, ...]]]] = {}
        seen_mod_decl: set[tuple[str, str]] = set()

        def _add_history(mod: str, name: str, decl_idx: int | None, used: Sequence[str], has_sorry: bool) -> None:
            m = mod.strip()
            n = name.strip()
            if not m or _is_forbidden_module(m) or decl_idx is None or has_sorry:
                return
            if (m, n) in seen_mod_decl:
                return
            cleaned_used = tuple(
                sorted(
                    {
                        str(p).strip()
                        for p in used
                        if str(p).strip()
                        and str(p).strip() not in self.ubiquitous
                        and not _is_forbidden_module(str(p).strip())
                        and not is_tactic_meta_constant(
                            str(p).strip(), tactic_meta_constants=self.tactic_meta_constants
                        )
                    }
                )
            )
            seen_mod_decl.add((m, n))
            by_mod.setdefault(m, []).append((int(decl_idx), n, cleaned_used))

        for rec in self.corpus:
            if rec.used_theorems:
                _add_history(
                    rec.module,
                    rec.name,
                    rec.decl_index,
                    rec.used_theorems,
                    has_sorry=("sorryAx" in rec.used_theorems),
                )

        for raw in earlier_theorems or ():
            if isinstance(raw, PremiseRecord):
                _add_history(
                    raw.module,
                    raw.name,
                    raw.decl_index,
                    raw.used_theorems,
                    has_sorry=("sorryAx" in raw.used_theorems),
                )
            elif isinstance(raw, GoalRecord):
                _add_history(
                    raw.source_module,
                    raw.full_name or raw.theorem_name or raw.goal_id,
                    raw.decl_index,
                    raw.gold_premises,
                    has_sorry=raw.has_sorry,
                )
            elif isinstance(raw, Mapping):
                mod = str(raw.get("module") or raw.get("source_module") or "")
                nm = str(raw.get("name") or raw.get("full_name") or raw.get("goal_id") or "")
                didx = _coerce_optional_decl_index(raw.get("decl_index"), context=f"same_file_history:{nm}")
                used_raw = (
                    raw.get("used_theorems")
                    if raw.get("used_theorems") is not None
                    else raw.get("gold_premises", ())
                )
                used_seq = [str(x).strip() for x in (used_raw or ()) if str(x).strip()]
                has_s = bool(raw.get("has_sorry", False) or raw.get("uses_sorry_ax", False) or ("sorryAx" in used_seq))
                _add_history(mod, nm, didx, used_seq, has_sorry=has_s)

        for m in by_mod:
            by_mod[m].sort(key=lambda item: (item[0], item[1]))
        self._file_history_by_module: dict[str, tuple[tuple[int, str, tuple[str, ...]], ...]] = {
            m: tuple(items) for m, items in by_mod.items()
        }

    def rank(
        self,
        goal_record: GoalRecord | Mapping[str, Any],
        k: int = 10,
        *,
        allowed_candidates: Iterable[str] | None = None,
    ) -> list[tuple[str, float]]:
        if k <= 0:
            return []
        goal = coerce_goal_record(goal_record)
        query_mod = goal.source_module.strip()
        if not query_mod or _is_forbidden_module(query_mod) or goal.decl_index is None:
            return []
        history = self._file_history_by_module.get(query_mod)
        if not history:
            return []

        allowed_pool = self._resolve_allowed_pool(goal, allowed_candidates)
        same_file_counts: Counter[str] = Counter()
        for other_decl_idx, other_name, other_used in history:
            # Strict causal guard: ONLY strictly earlier theorems of the SAME Lean file!
            if other_decl_idx >= goal.decl_index:
                continue
            if (goal.full_name and other_name == goal.full_name) or (
                goal.theorem_name and other_name == goal.theorem_name
            ):
                continue
            for prem in other_used:
                if prem in self.ubiquitous or prem in self.tactic_meta_constants:
                    continue
                if _is_forbidden_module(prem):
                    continue
                cand_rec = self._corpus_by_name.get(prem)
                if cand_rec is not None:
                    if cand_rec.is_ubiquitous or self._is_excluded(cand_rec, goal, allowed_pool):
                        continue
                else:
                    if allowed_pool is not None and prem not in allowed_pool:
                        continue
                    if (goal.full_name and prem == goal.full_name) or (
                        goal.theorem_name and prem == goal.theorem_name
                    ):
                        continue
                same_file_counts[prem] += 1

        if not same_file_counts:
            return []

        ranked = sorted(
            same_file_counts.items(),
            key=lambda kv: (-kv[1], -self.global_usage_counts.get(kv[0], 0), kv[0]),
        )
        return [(name, round(float(cnt), 8)) for name, cnt in ranked[:k]]


SameFileTop10 = SameFileTop10Finder


# ---------------------------------------------------------------------------
# Name-Hidden ("Anonymized") Ablation Wrapper (Zero-Leak M2)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AnonymizedBundle:
    """Output of `anonymize_corpus_and_goal` with bijective maps, stripped names, and shuffled corpus."""

    corpus: tuple[PremiseRecord, ...]
    goal: GoalRecord
    symbol_map: dict[str, str]
    inverse_map: dict[str, str]
    lit_map: dict[str, str]
    salt: str


@dataclass(frozen=True)
class AnonymizedMultiBundle:
    """Output of `anonymize_corpus_and_goals` across a shuffled corpus and multiple goals."""

    corpus: tuple[PremiseRecord, ...]
    goals: tuple[GoalRecord, ...]
    symbol_map: dict[str, str]
    inverse_map: dict[str, str]
    lit_map: dict[str, str]
    salt: str


def _extract_statement_binders_ordered(statement: str) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for rx in (_BINDER_GROUP_RE, _QUANTIFIER_BINDER_RE):
        for m in rx.finditer(statement):
            for tok in m.group(1).split():
                if _SIMPLE_IDENT_RE.fullmatch(tok) and tok not in seen:
                    seen.add(tok)
                    ordered.append(tok)
    for m in _LET_BINDER_RE.finditer(statement):
        tok = m.group(1)
        if tok not in seen:
            seen.add(tok)
            ordered.append(tok)
    return ordered


def _extract_statement_binders(statement: str) -> set[str]:
    return set(_extract_statement_binders_ordered(statement))


def _expr_node_kind(node: Mapping[str, Any]) -> str:
    return str(node.get("kind") or node.get("type") or node.get("tag") or "").strip().lower()


def _is_const_expr_node(node: Mapping[str, Any]) -> bool:
    kind = _expr_node_kind(node)
    if kind in ("const", "constant", "const_ref"):
        return True
    if "const" in node or "const_name" in node:
        return True
    return False


def _is_lit_node(node: Mapping[str, Any]) -> bool:
    return _expr_node_kind(node) == "lit"


def _lit_key(node: Mapping[str, Any], raw_val: str) -> str:
    lk = str(node.get("lit_kind") or ("nat" if raw_val.isdigit() else "str")).strip().lower()
    return f"{lk}:{raw_val}"


def _collect_expr_graph_symbols(
    graph: Any,
    const_out: set[str],
    lit_out: set[str],
    primitives: frozenset[str],
) -> None:
    if isinstance(graph, Mapping):
        kind = _expr_node_kind(graph)
        if _is_const_expr_node(graph):
            for key in ("name", "const", "const_name", "value", "label"):
                val = graph.get(key)
                if isinstance(val, str) and val.strip() and val.strip() not in primitives:
                    const_out.add(val.strip())
        elif kind == "proj":
            tname = graph.get("type_name")
            if isinstance(tname, str) and tname.strip() and tname.strip() not in primitives:
                const_out.add(tname.strip())
        elif kind == "fvar":
            for key in ("name", "fvar_name", "user_name"):
                val = graph.get(key)
                if isinstance(val, str) and val.strip() and val.strip() not in primitives:
                    const_out.add(val.strip())
        elif _is_lit_node(graph):
            for key in ("value", "val"):
                val = graph.get(key)
                if val is not None:
                    lit_out.add(_lit_key(graph, str(val)))
        for v in graph.values():
            _collect_expr_graph_symbols(v, const_out, lit_out, primitives)
    elif isinstance(graph, (list, tuple)):
        for item in graph:
            _collect_expr_graph_symbols(item, const_out, lit_out, primitives)


def _rewrite_expr_graph(
    graph: Any,
    symbol_map: Mapping[str, str],
    lit_map: Mapping[str, str],
    primitives: frozenset[str],
    binder_state: list[int] | None = None,
) -> Any:
    if binder_state is None:
        binder_state = [0]
    if isinstance(graph, Mapping):
        kind = _expr_node_kind(graph)
        is_const = _is_const_expr_node(graph)
        is_proj = kind == "proj"
        is_fvar = kind == "fvar"
        is_lit = _is_lit_node(graph)
        is_binder = kind in ("lam", "foralle", "lete")

        new_dict: dict[str, Any] = {}
        for k, v in graph.items():
            if is_const and k in ("name", "const", "const_name", "value", "label") and isinstance(v, str):
                clean = v.strip()
                new_dict[k] = clean if (clean in primitives or not clean) else symbol_map.get(clean, "C_UNK")
            elif is_proj and k == "type_name" and isinstance(v, str):
                clean = v.strip()
                new_dict[k] = clean if (clean in primitives or not clean) else symbol_map.get(clean, "C_UNK")
            elif is_fvar and k in ("name", "fvar_name", "user_name") and isinstance(v, str):
                clean = v.strip()
                new_dict[k] = clean if (clean in primitives or not clean) else symbol_map.get(clean, "C_UNK")
            elif is_lit and k in ("value", "val") and v is not None:
                new_dict[k] = lit_map.get(_lit_key(graph, str(v)), "L_UNK")
            elif is_binder and k in ("binder_name", "name", "var", "user_name") and isinstance(v, str):
                idx = binder_state[0]
                binder_state[0] += 1
                new_dict[k] = f"v{idx}"
            else:
                new_dict[k] = _rewrite_expr_graph(v, symbol_map, lit_map, primitives, binder_state)
        return new_dict
    if isinstance(graph, list):
        return [_rewrite_expr_graph(item, symbol_map, lit_map, primitives, binder_state) for item in graph]
    if isinstance(graph, tuple):
        return tuple(_rewrite_expr_graph(item, symbol_map, lit_map, primitives, binder_state) for item in graph)
    return graph


def _rewrite_statement_constants(
    statement: str,
    symbol_map: Mapping[str, str],
    lit_map: Mapping[str, str],
    primitives: frozenset[str],
    explicit_constants: frozenset[str],
    *,
    strip_decl_name: bool = True,
) -> str:
    text = str(statement or "")
    if not text:
        return ""

    # Strip/anonymize leading declaration name so theorem/lemma names cannot leak in text.
    m_hdr = _DECL_HEADER_NAME_RE.match(text)
    prefix = ""
    rest = text
    if m_hdr:
        lead, kind, decl_name = m_hdr.group(1), m_hdr.group(2), m_hdr.group(3)
        if strip_decl_name and kind in ("theorem", "lemma"):
            prefix = f"{lead}_"
        elif kind in DEF_LIKE_KINDS and decl_name in symbol_map:
            prefix = f"{lead}{symbol_map[decl_name]}"
        else:
            prefix = f"{lead}_"
        rest = text[m_hdr.end() :]

    # Anonymize embedded string literals and standalone numeric literals to `L_000001`.. (`L_UNK`)
    def _sub_str_lit(m: re.Match[str]) -> str:
        raw_inner = m.group(0)[1:-1]
        return f'"{lit_map.get(f"str:{raw_inner}", "L_UNK")}"'

    rest = _STRING_LIT_RE.sub(_sub_str_lit, rest)
    rest = _STANDALONE_NAT_LIT_RE.sub(
        lambda m: lit_map.get(f"nat:{m.group(0)}", "L_UNK"),
        rest,
    )

    preserved = primitives | _LEAN_SYNTAX_KEYWORDS
    # Alpha-rename EVERY local binder (including Unicode `α`, `ψ`, `L₁`, `⦃...⦄`) to `v0`, `v1`, ...
    ordered_binders = [
        b for b in _extract_statement_binders_ordered(rest)
        if b not in explicit_constants and b not in preserved and not _is_atomic_anon_token(b)
    ]
    binder_map: dict[str, str] = {b: f"v{idx}" for idx, b in enumerate(ordered_binders)}

    def _sub_ident(match: re.Match[str]) -> str:
        tok = match.group(0)
        if _is_atomic_anon_token(tok):
            return tok
        if tok in binder_map:
            return binder_map[tok]
        if tok in symbol_map:
            return symbol_map[tok]
        if tok in preserved:
            return tok
        return symbol_map.get(tok, "C_UNK")

    return prefix + _DOTTED_IDENT_RE.sub(_sub_ident, rest)


def anonymize_corpus_and_goals(
    corpus: Sequence[PremiseRecord | Mapping[str, Any]],
    goals: Sequence[GoalRecord | Mapping[str, Any]],
    *,
    primitive_constants: frozenset[str] = DEFAULT_PRIMITIVE_CONSTANTS,
    salt: str = "physproof-r8-anon/v1",
) -> AnonymizedMultiBundle:
    """Deterministically hide ALL non-primitive names, literals, binders, modules, and corpus order.

    Shared contract with `campaigns/r8_teach_extract.py` (V2-M2):
      - Pure logical connectives (`DEFAULT_PRIMITIVE_CONSTANTS`) preserved; all other constants
        (including `Nat`, `Int`, `Real`, `List`, `PhysProof.*`, `TauCeti.*`, `Mathlib.*`,
        `rhs_constants`, `proj.type_name`, `fvar.name`) map to 1-based 6-digit `C_000001`..
        (unknown `C_UNK`), ordered by `SHA-256(f"{salt}:{name}")`.
      - All literals (both `str` and `nat` `lit` nodes + statement literals) map to 1-based
        6-digit `L_000001`.. (unknown `L_UNK`), keyed by `"{lit_kind}:{raw_val}"`.
      - Local binder names (including Unicode `α`, `ψ`, `L₁`, `⦃...⦄`) alpha-renamed to `v0`, `v1`, ...
      - Module strings, `module_imports`, `decl_index`, theorem names, and `origin` tags stripped.
      - `anon_corpus` deterministically shuffled via `salt`-derived seed.
      - `Expr` graphs remain strictly structurally isomorphic.
    """
    norm_corpus = [coerce_premise_record(p) for p in corpus]
    norm_goals = [coerce_goal_record(g) for g in goals]
    primitives = frozenset(primitive_constants)
    stmt_preserved = primitives | _LEAN_SYNTAX_KEYWORDS

    # Pass 1: Collect explicit constant names & literals from records, `rhs_constants`, and Expr graphs.
    explicit_consts: set[str] = set()
    all_lits: set[str] = set()

    for rec in norm_corpus:
        if rec.name and rec.name not in primitives:
            explicit_consts.add(rec.name)
            if "." in rec.name and rec.short_name not in primitives:
                explicit_consts.add(rec.short_name)
        for c in (*rec.constants, *rec.rhs_constants):
            if c and c not in primitives:
                explicit_consts.add(c)
        if rec.expr_graph is not None:
            _collect_expr_graph_symbols(rec.expr_graph, explicit_consts, all_lits, primitives)
        for m in _STRING_LIT_RE.finditer(rec.statement):
            all_lits.add(f"str:{m.group(0)[1:-1]}")
        for m in _STANDALONE_NAT_LIT_RE.finditer(_STRING_LIT_RE.sub('""', rec.statement)):
            all_lits.add(f"nat:{m.group(0)}")

    for g in norm_goals:
        for c in g.constants:
            if c and c not in primitives:
                explicit_consts.add(c)
        for gp in g.gold_premises:
            if gp and gp not in primitives:
                explicit_consts.add(gp)
        if g.allowed_candidates is not None:
            for ac in g.allowed_candidates:
                if ac and ac not in primitives:
                    explicit_consts.add(ac)
        if g.expr_graph is not None:
            _collect_expr_graph_symbols(g.expr_graph, explicit_consts, all_lits, primitives)
        for m in _STRING_LIT_RE.finditer(g.statement):
            all_lits.add(f"str:{m.group(0)[1:-1]}")
        for m in _STANDALONE_NAT_LIT_RE.finditer(_STRING_LIT_RE.sub('""', g.statement)):
            all_lits.add(f"nat:{m.group(0)}")

    # Pass 2: Collect remaining non-primitive, non-binder identifiers from statements.
    all_consts: set[str] = set(explicit_consts)
    for stmt in [r.statement for r in norm_corpus] + [g.statement for g in norm_goals]:
        m_hdr = _DECL_HEADER_NAME_RE.match(stmt)
        body_stmt = stmt[m_hdr.end() :] if m_hdr else stmt
        body_no_lits = _STRING_LIT_RE.sub('""', body_stmt)
        binders = _extract_statement_binders(body_no_lits) - explicit_consts
        for m in _DOTTED_IDENT_RE.finditer(body_no_lits):
            tok = m.group(0)
            if tok in stmt_preserved or tok in binders:
                continue
            all_consts.add(tok)

    # Collapse unambiguous short-name aliases onto their unique qualified constant.
    short_to_fulls: dict[str, set[str]] = {}
    for c in all_consts:
        if "." in c:
            short_to_fulls.setdefault(c.rsplit(".", 1)[-1], set()).add(c)

    alias_to_canonical: dict[str, str] = {}
    canonical_consts: set[str] = set()
    for c in all_consts:
        if "." not in c and c in short_to_fulls and len(short_to_fulls[c]) == 1:
            alias_to_canonical[c] = next(iter(short_to_fulls[c]))
        else:
            canonical_consts.add(c)

    ordered_consts = sorted(
        canonical_consts,
        key=lambda c: (hashlib.sha256(f"{salt}:{c}".encode("utf-8")).hexdigest(), c),
    )
    symbol_map: dict[str, str] = {
        orig: f"C_{idx:06d}" for idx, orig in enumerate(ordered_consts, start=1)
    }
    inverse_map: dict[str, str] = {opaque: orig for orig, opaque in symbol_map.items()}
    for short_alias, full_canon in alias_to_canonical.items():
        symbol_map[short_alias] = symbol_map[full_canon]
    for short_name, fulls in short_to_fulls.items():
        if len(fulls) == 1 and short_name not in stmt_preserved and short_name not in symbol_map:
            symbol_map[short_name] = symbol_map[next(iter(fulls))]

    ordered_lits = sorted(
        all_lits,
        key=lambda s: (hashlib.sha256(f"{salt}:lit:{s}".encode("utf-8")).hexdigest(), s),
    )
    lit_map: dict[str, str] = {
        orig: f"L_{idx:06d}" for idx, orig in enumerate(ordered_lits, start=1)
    }
    frozen_explicit = frozenset(explicit_consts)

    anon_corpus: list[PremiseRecord] = []
    for rec in norm_corpus:
        anon_name = symbol_map.get(rec.name, "C_UNK") if rec.name not in primitives else rec.name
        anon_stmt = _rewrite_statement_constants(
            rec.statement,
            symbol_map,
            lit_map,
            primitives,
            frozen_explicit,
            strip_decl_name=True,
        )
        anon_consts = tuple(
            c if c in primitives else symbol_map.get(c, "C_UNK") for c in rec.constants
        )
        anon_rhs = tuple(
            c if c in primitives else symbol_map.get(c, "C_UNK") for c in rec.rhs_constants
        )
        anon_graph = (
            _rewrite_expr_graph(rec.expr_graph, symbol_map, lit_map, primitives)
            if rec.expr_graph is not None
            else None
        )
        anon_corpus.append(
            PremiseRecord(
                name=anon_name,
                module="",
                kind=rec.kind,
                statement=anon_stmt,
                constants=anon_consts,
                rhs_constants=anon_rhs,
                module_imports=(),
                decl_index=None,
                expr_graph=anon_graph,
                usage_count=rec.usage_count,
                is_ubiquitous=rec.is_ubiquitous,
                origin="",
            )
        )

    # Deterministically shuffle corpus order so index position cannot leak module/library grouping.
    shuffle_seed = int.from_bytes(
        hashlib.sha256(f"{salt}:corpus-shuffle".encode("utf-8")).digest()[:8], "big"
    )
    random.Random(shuffle_seed).shuffle(anon_corpus)

    anon_goals: list[GoalRecord] = []
    for g_idx, g in enumerate(norm_goals, start=1):
        anon_stmt = _rewrite_statement_constants(
            g.statement,
            symbol_map,
            lit_map,
            primitives,
            frozen_explicit,
            strip_decl_name=True,
        )
        anon_consts = tuple(
            c if c in primitives else symbol_map.get(c, "C_UNK") for c in g.constants
        )
        anon_gold = tuple(
            gp if gp in primitives else symbol_map.get(gp, "C_UNK") for gp in g.gold_premises
        )
        anon_allowed = (
            tuple(ac if ac in primitives else symbol_map.get(ac, "C_UNK") for ac in g.allowed_candidates)
            if g.allowed_candidates is not None
            else None
        )
        anon_graph = (
            _rewrite_expr_graph(g.expr_graph, symbol_map, lit_map, primitives)
            if g.expr_graph is not None
            else None
        )
        anon_goals.append(
            GoalRecord(
                goal_id=f"G_{g_idx:06d}",
                statement=anon_stmt,
                theorem_name="",
                full_name="",
                source_module="",
                imports=(),
                constants=anon_consts,
                decl_index=None,
                expr_graph=anon_graph,
                split=g.split,
                gold_premises=anon_gold,
                tier=g.tier,
                allowed_candidates=anon_allowed,
                has_sorry=g.has_sorry,
            )
        )

    return AnonymizedMultiBundle(
        corpus=tuple(anon_corpus),
        goals=tuple(anon_goals),
        symbol_map=symbol_map,
        inverse_map=inverse_map,
        lit_map=lit_map,
        salt=salt,
    )


def anonymize_corpus_and_goal(
    corpus: Sequence[PremiseRecord | Mapping[str, Any]],
    goal: GoalRecord | Mapping[str, Any],
    *,
    primitive_constants: frozenset[str] = DEFAULT_PRIMITIVE_CONSTANTS,
    salt: str = "physproof-r8-anon/v1",
) -> AnonymizedBundle:
    """Single-goal convenience wrapper around `anonymize_corpus_and_goals`."""
    multi = anonymize_corpus_and_goals(
        corpus,
        [goal],
        primitive_constants=primitive_constants,
        salt=salt,
    )
    return AnonymizedBundle(
        corpus=multi.corpus,
        goal=multi.goals[0],
        symbol_map=multi.symbol_map,
        inverse_map=multi.inverse_map,
        lit_map=multi.lit_map,
        salt=multi.salt,
    )


def verify_expr_graph_isomorphism(
    orig_graph: Any,
    anon_graph: Any,
    symbol_map: Mapping[str, str],
    *,
    lit_map: Mapping[str, str] | None = None,
    primitive_constants: frozenset[str] = DEFAULT_PRIMITIVE_CONSTANTS,
) -> bool:
    """Verify strict structural graph isomorphism between original and anonymized `Expr` graphs."""
    if type(orig_graph) is not type(anon_graph):
        return False
    if isinstance(orig_graph, Mapping):
        if set(orig_graph.keys()) != set(anon_graph.keys()):
            return False
        kind = _expr_node_kind(orig_graph)
        is_const = _is_const_expr_node(orig_graph)
        is_proj = kind == "proj"
        is_fvar = kind == "fvar"
        is_lit = _is_lit_node(orig_graph)
        is_binder = kind in ("lam", "foralle", "lete")

        for k in orig_graph:
            ov = orig_graph[k]
            av = anon_graph[k]
            if is_const and k in ("name", "const", "const_name", "value", "label") and isinstance(ov, str):
                clean = ov.strip()
                expected = clean if (clean in primitive_constants or not clean) else symbol_map.get(clean)
                if expected is None or av != expected:
                    return False
                if clean and clean not in primitive_constants and not _ANON_CONST_RE.match(str(av)):
                    return False
            elif is_proj and k == "type_name" and isinstance(ov, str):
                clean = ov.strip()
                expected = clean if (clean in primitive_constants or not clean) else symbol_map.get(clean)
                if expected is None or av != expected:
                    return False
                if clean and clean not in primitive_constants and not _ANON_CONST_RE.match(str(av)):
                    return False
            elif is_fvar and k in ("name", "fvar_name", "user_name") and isinstance(ov, str):
                clean = ov.strip()
                expected = clean if (clean in primitive_constants or not clean) else symbol_map.get(clean)
                if expected is None or av != expected:
                    return False
                if clean and clean not in primitive_constants and not _ANON_CONST_RE.match(str(av)):
                    return False
            elif is_lit and k in ("value", "val") and ov is not None:
                if not isinstance(av, str) or not _ANON_LIT_RE.match(av):
                    return False
                if lit_map is not None and av != lit_map.get(_lit_key(orig_graph, str(ov))):
                    return False
            elif is_binder and k in ("binder_name", "name", "var", "user_name") and isinstance(ov, str):
                if not isinstance(av, str) or not _ANON_BINDER_RE.match(av):
                    return False
            else:
                if not verify_expr_graph_isomorphism(
                    ov,
                    av,
                    symbol_map,
                    lit_map=lit_map,
                    primitive_constants=primitive_constants,
                ):
                    return False
        return True
    if isinstance(orig_graph, (list, tuple)):
        if len(orig_graph) != len(anon_graph):
            return False
        return all(
            verify_expr_graph_isomorphism(
                o,
                a,
                symbol_map,
                lit_map=lit_map,
                primitive_constants=primitive_constants,
            )
            for o, a in zip(orig_graph, anon_graph)
        )
    return bool(orig_graph == anon_graph)


# ---------------------------------------------------------------------------
# Abstention Gate ("When to Show Nothing", Low-DoF Scale-Invariant C3)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AbstentionFeatures:
    """Explicit retrieval-confidence and PhysProof/TauCeti domain features used by `AbstentionGate`."""

    physproof_or_tauceti_const_fraction: float
    top1_score: float
    top1_top5_margin: float
    top10_entropy: float
    top10_entropy_nats: float
    top1_zscore: float
    scale_invariant_confidence: float
    candidate_count: int

    @property
    def physproof_const_fraction(self) -> float:
        """Backward-compatible alias for `physproof_or_tauceti_const_fraction`."""
        return self.physproof_or_tauceti_const_fraction


@dataclass(frozen=True)
class AbstentionThresholds:
    """Low-DoF practice-calibrated thresholds governing premise display vs abstention.

    Calibration tunes ONLY the 2 scale-invariant parameters
    `(min_physproof_or_tauceti_const_fraction, min_confidence)` over `<= 25` candidate settings
    using leave-one-out CV. Optional explicit overrides (`min_top1_score`,
    `min_top1_top5_margin`, `max_top10_entropy`) remain available for manual diagnostics.
    """

    min_physproof_or_tauceti_const_fraction: float = 0.05
    min_confidence: float = 0.10
    min_top1_score: float | None = None
    min_top1_top5_margin: float | None = None
    max_top10_entropy: float | None = None


@dataclass(frozen=True)
class AbstentionDecision:
    """Full auditable decision returned by `AbstentionGate.decide`."""

    show_premises: bool
    abstained: bool
    reasons: tuple[str, ...]
    features: AbstentionFeatures
    ranked: tuple[tuple[str, float], ...]


def compute_abstention_features(
    goal_record: GoalRecord | Mapping[str, Any],
    raw_ranked: Sequence[tuple[str, float]],
    *,
    known_domain_constants: frozenset[str] = frozenset(),
    known_physproof_constants: frozenset[str] = frozenset(),
) -> AbstentionFeatures:
    """Extract domain (`PhysProof`/`TauCeti`) and scale-invariant confidence features."""
    goal = coerce_goal_record(goal_record)
    known = known_domain_constants | known_physproof_constants

    # 1. Fraction of PhysProof or TauCeti namespace constants in goal
    skip_non_domain = DEFAULT_PRIMITIVE_CONSTANTS | _LEAN_SYNTAX_KEYWORDS | _STOP_TOKENS
    consts: list[str] = []
    seen_c: set[str] = set()
    for c in goal.constants:
        if c and c not in skip_non_domain and c not in seen_c:
            seen_c.add(c)
            consts.append(c)
    if not consts:
        body = _strip_goal_decl_header(goal.statement)
        binders = _extract_statement_binders(body)
        for m in _DOTTED_IDENT_RE.finditer(body):
            tok = m.group(0)
            if tok in skip_non_domain or tok in binders:
                continue
            if tok not in seen_c:
                seen_c.add(tok)
                consts.append(tok)

    if consts:
        domain_hits = sum(1 for c in consts if _is_domain_constant(c, known))
        domain_frac = domain_hits / float(len(consts))
    elif goal.imports:
        domain_imps = sum(
            1 for imp in goal.imports if imp.startswith("PhysProof.") or imp.startswith("TauCeti.")
        )
        domain_frac = domain_imps / float(len(goal.imports))
    else:
        domain_frac = 0.0

    # 2. Smooth, unified, scale-invariant score distribution features (no discontinuity at 0)
    top10 = [float(s) for _, s in raw_ranked[:10]]
    n_cand = len(top10)
    if n_cand == 0:
        return AbstentionFeatures(
            physproof_or_tauceti_const_fraction=round(domain_frac, 6),
            top1_score=0.0,
            top1_top5_margin=0.0,
            top10_entropy=1.0,
            top10_entropy_nats=0.0,
            top1_zscore=0.0,
            scale_invariant_confidence=0.0,
            candidate_count=0,
        )

    top1 = top10[0]
    if n_cand >= 5:
        margin = top1 - top10[4]
    elif n_cand >= 2:
        margin = top1 - top10[-1]
    else:
        margin = top1

    if n_cand == 1:
        norm_entropy = 0.0
        entropy_nats = 0.0
        zscore = 1.0 if top1 > 0.0 else 0.0
        confidence = 1.0 if top1 > 0.0 else 0.0
    else:
        mean_s = sum(top10) / float(n_cand)
        var_s = sum((s - mean_s) ** 2 for s in top10) / float(n_cand)
        std_s = math.sqrt(var_s)
        zscore = ((top1 - mean_s) / std_s) if std_s > 1e-12 else 0.0

        # Smooth damped-z-score softmax: C^infinity across positive cosines and negative logits,
        # strictly scale-invariant (a * s -> identical probs), and immune to tiny jitter on flat scores.
        max_abs = max(abs(s) for s in top10)
        scale = math.hypot(std_s, 0.10 * max_abs)
        if scale <= 1e-12:
            probs = [1.0 / float(n_cand)] * n_cand
        else:
            z_damped = [(s - mean_s) / scale for s in top10]
            max_z = max(z_damped)
            exps = [math.exp(max(-700.0, min(700.0, z - max_z))) for z in z_damped]
            sum_e = sum(exps)
            probs = [e / sum_e for e in exps]

        entropy_nats = -sum(p * math.log(p) for p in probs if p > 0.0)
        norm_entropy = min(1.0, max(0.0, entropy_nats / math.log(float(n_cand))))
        prob_margin = (probs[0] - probs[4]) if n_cand >= 5 else (probs[0] - probs[-1])
        confidence = min(1.0, max(0.0, 0.5 * (1.0 - norm_entropy) + 0.5 * prob_margin))

    return AbstentionFeatures(
        physproof_or_tauceti_const_fraction=round(domain_frac, 6),
        top1_score=round(top1, 6),
        top1_top5_margin=round(margin, 6),
        top10_entropy=round(norm_entropy, 6),
        top10_entropy_nats=round(entropy_nats, 6),
        top1_zscore=round(zscore, 6),
        scale_invariant_confidence=round(confidence, 6),
        candidate_count=n_cand,
    )


class AbstentionGate:
    """Wraps ANY finder (baseline, `TwoStepSearchFinder`, or neural) and abstains (`[]`) when showing hurts."""

    name: str = "abstention_gate"

    def __init__(
        self,
        finder: Any,
        *,
        thresholds: AbstentionThresholds | None = None,
        known_domain_constants: Iterable[str] = (),
        known_physproof_constants: Iterable[str] = (),
    ) -> None:
        if not (hasattr(finder, "rank") or callable(finder)):
            raise TeachBaselinesError(
                "AbstentionGate requires a finder with `.rank(goal, k)` or a callable."
            )
        self.finder = finder
        self.thresholds: AbstentionThresholds = thresholds or AbstentionThresholds()
        known: set[str] = {
            str(c).strip()
            for c in (*known_domain_constants, *known_physproof_constants)
            if str(c).strip()
        }
        # Auto-harvest PhysProof + TauCeti symbols if the wrapped finder exposes `.corpus`
        if hasattr(finder, "corpus"):
            for rec in getattr(finder, "corpus", ()):
                if isinstance(rec, PremiseRecord) and rec.resolved_origin in DOMAIN_ORIGINS:
                    known.add(rec.name)
                    if rec.short_name:
                        known.add(rec.short_name)
        self.known_domain_constants: frozenset[str] = frozenset(known)
        self.known_physproof_constants: frozenset[str] = self.known_domain_constants
        self.calibrated: bool = False
        self.calibration_summary: dict[str, Any] = {}

    def _call_finder(
        self,
        goal_record: GoalRecord | Mapping[str, Any],
        k: int,
        *,
        allowed_candidates: Iterable[str] | None = None,
    ) -> list[tuple[str, float]]:
        if hasattr(self.finder, "rank"):
            if allowed_candidates is not None:
                try:
                    return list(self.finder.rank(goal_record, k=k, allowed_candidates=allowed_candidates))
                except TypeError:
                    allowed_set = {str(c).strip() for c in allowed_candidates if str(c).strip()}
                    raw = list(self.finder.rank(goal_record, k=max(k * 4, 64)))
                    return [(n, s) for n, s in raw if n in allowed_set][:k]
            return list(self.finder.rank(goal_record, k=k))
        raw = list(self.finder(goal_record, k))
        if allowed_candidates is not None:
            allowed_set = {str(c).strip() for c in allowed_candidates if str(c).strip()}
            return [(n, s) for n, s in raw if n in allowed_set][:k]
        return raw

    def decide(
        self,
        goal_record: GoalRecord | Mapping[str, Any],
        k: int = 10,
        *,
        allowed_candidates: Iterable[str] | None = None,
    ) -> AbstentionDecision:
        """Evaluate domain + scale-invariant confidence features and return auditable decision."""
        if k <= 0:
            feats = compute_abstention_features(
                goal_record, (), known_domain_constants=self.known_domain_constants
            )
            return AbstentionDecision(
                show_premises=False,
                abstained=True,
                reasons=("non_positive_k",),
                features=feats,
                ranked=(),
            )

        raw_ranked = self._call_finder(
            goal_record, max(k, 10), allowed_candidates=allowed_candidates
        )
        feats = compute_abstention_features(
            goal_record,
            raw_ranked,
            known_domain_constants=self.known_domain_constants,
        )
        thr = self.thresholds
        reasons: list[str] = []
        if not raw_ranked:
            reasons.append("no_candidates")
        if feats.physproof_or_tauceti_const_fraction < thr.min_physproof_or_tauceti_const_fraction:
            reasons.append("low_physproof_or_tauceti_const_fraction")
        if feats.scale_invariant_confidence < thr.min_confidence:
            reasons.append("low_scale_invariant_confidence")
        if thr.min_top1_score is not None and feats.top1_score < thr.min_top1_score:
            reasons.append("low_top1_score")
        if thr.min_top1_top5_margin is not None and feats.top1_top5_margin < thr.min_top1_top5_margin:
            reasons.append("low_top1_top5_margin")
        if thr.max_top10_entropy is not None and feats.top10_entropy > thr.max_top10_entropy:
            reasons.append("high_top10_entropy")

        should_show = len(reasons) == 0 and len(raw_ranked) > 0
        if not should_show:
            return AbstentionDecision(
                show_premises=False,
                abstained=True,
                reasons=tuple(reasons),
                features=feats,
                ranked=(),
            )
        return AbstentionDecision(
            show_premises=True,
            abstained=False,
            reasons=(),
            features=feats,
            ranked=tuple(raw_ranked[:k]),
        )

    def rank(
        self,
        goal_record: GoalRecord | Mapping[str, Any],
        k: int = 10,
        *,
        allowed_candidates: Iterable[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Uniform finder API: returns wrapped finder's top-k or `[]` when abstaining."""
        return list(self.decide(goal_record, k=k, allowed_candidates=allowed_candidates).ranked)

    def calibrate(
        self,
        practice_goals: Sequence[GoalRecord | Mapping[str, Any]],
        *,
        help_labels: Mapping[str, float] | None = None,
        k: int = 10,
        min_useful_recall: float = 0.5,
        harm_penalty: float = 0.5,
        forbidden_goal_ids: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        """Low-DoF 2-parameter calibration (`<= 25` settings) with Leave-One-Out CV on practice split."""
        split_sha = assert_no_test_split_leakage(
            practice_goals,
            forbidden_goal_ids=forbidden_goal_ids,
            context="AbstentionGate.calibrate",
        )
        goals = [coerce_goal_record(g) for g in practice_goals]
        rows: list[tuple[AbstentionFeatures, float]] = []
        for g in goals:
            raw = self._call_finder(g, max(k, 10))
            feats = compute_abstention_features(
                g, raw, known_domain_constants=self.known_domain_constants
            )
            if help_labels is not None:
                if g.goal_id not in help_labels:
                    raise TeachBaselinesError(
                        f"AbstentionGate.calibrate: missing help_labels entry for goal {g.goal_id!r}."
                    )
                util = float(help_labels[g.goal_id])
            else:
                if not g.gold_premises or g.has_sorry:
                    util = 0.0
                else:
                    rec = recall_at_k(raw, g.gold_premises, k=k)
                    if rec >= min_useful_recall:
                        util = 1.0
                    elif rec > 0.0:
                        util = 0.25
                    else:
                        util = -float(harm_penalty)
            rows.append((feats, util))

        # Fixed low-DoF 2-parameter grid: 3 domain-fraction thresholds x 8 confidence thresholds = 24 <= 25
        grid: list[tuple[float, float]] = [
            (min_dom, min_conf)
            for min_dom in ABSTENTION_DOMAIN_FRAC_GRID
            for min_conf in ABSTENTION_CONFIDENCE_GRID
        ]
        assert len(grid) <= 25

        def _shows(feats: AbstentionFeatures, min_dom: float, min_conf: float) -> bool:
            return (
                feats.candidate_count > 0
                and feats.physproof_or_tauceti_const_fraction >= min_dom
                and feats.scale_invariant_confidence >= min_conf
            )

        def _select_best(subset_indices: Iterable[int]) -> tuple[tuple[float, float], float, int]:
            best_u = float("-inf")
            best_shown = len(rows) + 1
            best_pair = grid[0]
            idxs = list(subset_indices)
            for min_dom, min_conf in grid:
                tot_u = 0.0
                shown = 0
                for idx in idxs:
                    feats, util = rows[idx]
                    if _shows(feats, min_dom, min_conf):
                        tot_u += util
                        shown += 1
                if (tot_u > best_u + 1e-12) or (abs(tot_u - best_u) <= 1e-12 and shown < best_shown):
                    best_u = tot_u
                    best_shown = shown
                    best_pair = (min_dom, min_conf)
            return best_pair, best_u, best_shown

        # Leave-one-out CV on practice split (unbiased out-of-sample utility estimate)
        n_rows = len(rows)
        loocv_utility = 0.0
        loocv_shown = 0
        if n_rows >= 2:
            for held in range(n_rows):
                fold_pair, _, _ = _select_best(i for i in range(n_rows) if i != held)
                h_feats, h_util = rows[held]
                if _shows(h_feats, fold_pair[0], fold_pair[1]):
                    loocv_utility += h_util
                    loocv_shown += 1
        else:
            pair0, u0, s0 = _select_best(range(n_rows))
            loocv_utility = u0
            loocv_shown = s0

        best_pair, best_in_sample_u, best_shown = _select_best(range(n_rows))
        best_thr = AbstentionThresholds(
            min_physproof_or_tauceti_const_fraction=best_pair[0],
            min_confidence=best_pair[1],
        )
        self.thresholds = best_thr
        self.calibrated = True
        always_show_util = sum(u for feats, u in rows if feats.candidate_count > 0)
        self.calibration_summary = {
            "practice_split_sha256": split_sha,
            "n_practice_goals": n_rows,
            "candidate_grid_size": len(grid),
            "cv_method": "leave_one_out",
            "always_show_utility": round(always_show_util, 6),
            "loocv_utility": round(loocv_utility, 6),
            "loocv_shown_count": loocv_shown,
            "calibrated_utility": round(best_in_sample_u, 6),
            "shown_count": best_shown,
            "abstained_count": n_rows - best_shown,
            "thresholds": {
                "min_physproof_or_tauceti_const_fraction": best_thr.min_physproof_or_tauceti_const_fraction,
                "min_confidence": best_thr.min_confidence,
            },
        }
        return dict(self.calibration_summary)


# ---------------------------------------------------------------------------
# Pre-Registered Statistical Evaluators (Exact, Stdlib-Only)
# ---------------------------------------------------------------------------
def _dedupe_ranked_names(ranked: Sequence[tuple[str, float] | str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in ranked:
        name = item[0] if isinstance(item, tuple) else str(item)
        if name and name not in seen:
            seen.add(name)
            out.append(name)
    return out


def recall_at_k(
    ranked: Sequence[tuple[str, float] | str],
    gold: Iterable[str],
    k: int = 10,
) -> float:
    """Compute Recall@k over deduplicated ranked premise names."""
    if k <= 0:
        return 0.0
    gold_set = {str(g).strip() for g in gold if str(g).strip()}
    if not gold_set:
        return 0.0
    top_k = set(_dedupe_ranked_names(ranked)[:k])
    return len(top_k & gold_set) / float(len(gold_set))


def mrr(
    ranked: Sequence[tuple[str, float] | str],
    gold: Iterable[str],
) -> float:
    """Compute Reciprocal Rank (MRR component) of the first gold premise in `ranked`."""
    gold_set = {str(g).strip() for g in gold if str(g).strip()}
    if not gold_set:
        return 0.0
    for idx, name in enumerate(_dedupe_ranked_names(ranked), start=1):
        if name in gold_set:
            return 1.0 / float(idx)
    return 0.0


def filter_tactic_meta_premises(
    premises: Iterable[str],
    *,
    tactic_meta_constants: frozenset[str] | set[str] | None = None,
    const_to_module: Mapping[str, str] | None = None,
) -> tuple[list[str], list[str]]:
    """Split a premise sequence into `(kept_premises, dropped_tactic_meta_premises)`."""
    kept: list[str] = []
    dropped: list[str] = []
    seen: set[str] = set()
    for raw in premises:
        clean = str(raw).strip()
        if not clean or clean in seen:
            continue
        seen.add(clean)
        if is_tactic_meta_constant(
            clean,
            tactic_meta_constants=tactic_meta_constants,
            const_to_module=const_to_module,
        ):
            dropped.append(clean)
        else:
            kept.append(clean)
    return kept, dropped


def _record_type_graph_hash(rec: Any) -> str:
    if isinstance(rec, Mapping):
        explicit = str(rec.get("type_graph_sha256", "")).strip().lower()
        if explicit:
            return explicit
        graph = rec.get("type_graph") or rec.get("expr_graph") or rec.get("have_goal_type_expr")
        if isinstance(graph, Mapping) and graph.get("nodes"):
            return compute_normalized_type_graph_hash(graph)
        return ""
    if isinstance(rec, (GoalRecord, PremiseRecord)):
        if isinstance(rec.expr_graph, Mapping) and rec.expr_graph.get("nodes"):
            return compute_normalized_type_graph_hash(rec.expr_graph)
    return ""


def collect_normalized_type_graph_hashes(records: Sequence[Any]) -> frozenset[str]:
    """Collect normalized `type_graph` SHA-256 hashes across a corpus/split."""
    out: set[str] = set()
    for rec in records:
        h = _record_type_graph_hash(rec)
        if h:
            out.add(h)
    return frozenset(out)


def deduplicate_t1_against_train(
    t1_records: Sequence[Any],
    train_records: Sequence[Any] = (),
    *,
    train_type_graph_hashes: Iterable[str] | None = None,
) -> tuple[list[Any], list[dict[str, str]]]:
    """Drop any T1 theorem whose normalized `type_graph` hash already appeared in training."""
    train_hashes: set[str] = {
        str(h).strip().lower() for h in (train_type_graph_hashes or ()) if str(h).strip()
    }
    train_hashes.update(collect_normalized_type_graph_hashes(train_records))

    kept: list[Any] = []
    dropped: list[dict[str, str]] = []
    for idx, rec in enumerate(t1_records):
        h = _record_type_graph_hash(rec)
        if h and h in train_hashes:
            if isinstance(rec, Mapping):
                gid = str(rec.get("name") or rec.get("goal_id") or f"t1_{idx}")
                mod = str(rec.get("module") or rec.get("source_module") or "")
            elif isinstance(rec, GoalRecord):
                gid = rec.full_name or rec.goal_id
                mod = rec.source_module
            else:
                gid = f"t1_{idx}"
                mod = ""
            dropped.append({"goal_id": gid, "module": mod, "type_graph_sha256": h})
        else:
            kept.append(rec)
    return kept, dropped


def assert_t1_type_graph_dedup(
    t1_records: Sequence[Any],
    train_records: Sequence[Any] = (),
    *,
    train_type_graph_hashes: Iterable[str] | None = None,
    context: str = "t1_eval",
) -> dict[str, Any]:
    """Fail-closed guard: reject any T1 record whose normalized `type_graph` hash overlaps training."""
    kept, dropped = deduplicate_t1_against_train(
        t1_records,
        train_records,
        train_type_graph_hashes=train_type_graph_hashes,
    )
    if dropped:
        raise SplitLeakageError(
            f"{context}: T1 type_graph overlap with training dataset ({len(dropped)} duplicate(s)): "
            f"{[d['goal_id'] for d in dropped[:8]]}"
        )
    return {
        "ok": True,
        "checked_count": len(kept),
        "overlap_count": 0,
    }


def select_t1_cutoff_commit(
    commit_history: Sequence[Mapping[str, Any]],
    *,
    min_distinct_files: int = T1_MIN_DISTINCT_FILES,
    cutoff_unix_ts: int = T1_CUTOFF_UNIX_TS,
    snapshot_commit: str = T1_SNAPSHOT_COMMIT,
    ubiquitous_premises: Iterable[str] = CORE_UBIQUITOUS_PRIMITIVES,
    tactic_meta_constants: Iterable[str] | None = None,
    const_to_module: Mapping[str, str] | None = None,
    train_records: Sequence[Any] = (),
    train_type_graph_hashes: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Deterministically apply the pre-registered T1 closing cutoff on post-snapshot `main` commits.

    Counts ONLY distinct non-Validation, non-Tactic/Meta `PhysProof` files touched strictly after
    `snapshot_commit` that retain `>= 1` **scorable theorem after ALL filters**:
      1. module allowed (excludes `PhysProof.Validation.*`, `Mathlib.Tactic*`, `Mathlib.Meta*`),
      2. `sorryAx`-free (no `has_sorry`, `uses_sorry_ax`, or `sorryAx` in gold/constants/axioms),
      3. non-empty gold premises after removing `ubiquitous_premises` (always including
         `CORE_UBIQUITOUS_PRIMITIVES`) AND `Mathlib.Tactic*`/`Mathlib.Meta*` constants, and
      4. not a normalized `type_graph` duplicate of the training set.

    Closes at the FIRST `main` commit reaching `>= min_distinct_files` (`25`) distinct scorable
    files OR `cutoff_unix_ts` (`2027-01-04T00:00:00Z`), whichever comes first — matching
    `evaluate_t1_t2_t3_gates` so T1 never closes early on touched files that lose all theorems
    after filtering. Fails closed with `status = "not_tested_insufficient_files"` if fewer than
    `min_distinct_files` distinct scorable files exist at the cutoff.
    """
    if isinstance(min_distinct_files, bool) or not isinstance(min_distinct_files, int) or min_distinct_files < 1:
        raise TeachBaselinesError(f"min_distinct_files must be a positive int (got {min_distinct_files!r}).")

    ubiq_set: frozenset[str] = CORE_UBIQUITOUS_PRIMITIVES | frozenset(
        str(c).strip() for c in ubiquitous_premises if str(c).strip()
    )
    tm_set: frozenset[str] = frozenset(
        str(c).strip() for c in (tactic_meta_constants or ()) if str(c).strip()
    )
    train_hashes: set[str] = {
        str(h).strip().lower() for h in (train_type_graph_hashes or ()) if str(h).strip()
    }
    train_hashes.update(collect_normalized_type_graph_hashes(train_records))

    touched_files: set[str] = set()
    scorable_files: set[str] = set()
    counted_files: set[str] = set()
    scorable_theorem_counts_by_file: Counter[str] = Counter()
    scorable_theorems_count = 0
    excluded_forbidden_module_count = 0
    excluded_sorry_count = 0
    excluded_empty_gold_count = 0
    excluded_train_type_graph_dup_count = 0

    closing_commit = ""
    closing_unix_ts: int | None = None
    commits_included = 0
    cutoff_reason = "reached_time_cutoff_insufficient_files"

    for row in commit_history:
        sha = str(row.get("commit", "")).strip().lower()
        if not sha or sha == snapshot_commit.lower():
            continue
        ts = int(row.get("unix_ts", 0))
        if ts > cutoff_unix_ts:
            break
        commits_included += 1
        closing_commit = sha
        closing_unix_ts = ts

        for mod in row.get("touched_files", row.get("new_non_validation_files", row.get("files", ()))):
            m = str(mod).strip()
            if m and not _is_forbidden_module(m):
                touched_files.add(m)

        raw_theorems = row.get("theorems", row.get("goals", row.get("new_theorems", ())))
        for raw_rec in raw_theorems:
            g = coerce_goal_record(raw_rec)
            mod = g.source_module.strip()
            if not mod or _is_forbidden_module(mod):
                excluded_forbidden_module_count += 1
                continue
            touched_files.add(mod)

            uses_sorry_raw = bool(raw_rec.get("uses_sorry_ax", False)) if isinstance(raw_rec, Mapping) else False
            raw_gold = list(g.gold_premises)
            if not raw_gold and isinstance(raw_rec, Mapping) and raw_rec.get("used_theorems_raw"):
                raw_gold = [str(x).strip() for x in raw_rec.get("used_theorems_raw", ()) if str(x).strip()]
            is_sorry = (
                bool(g.has_sorry)
                or uses_sorry_raw
                or ("sorryAx" in raw_gold)
                or ("sorryAx" in g.constants)
            )
            if is_sorry:
                excluded_sorry_count += 1
                continue

            tg_hash = _record_type_graph_hash(raw_rec)
            if tg_hash and tg_hash in train_hashes:
                excluded_train_type_graph_dup_count += 1
                continue

            non_ubiq_gold = [c for c in raw_gold if c not in ubiq_set]
            filtered_gold, _dropped_tm = filter_tactic_meta_premises(
                non_ubiq_gold,
                tactic_meta_constants=tm_set,
                const_to_module=const_to_module,
            )
            if len(filtered_gold) == 0:
                excluded_empty_gold_count += 1
                continue

            scorable_theorem_counts_by_file[mod] += 1
            scorable_theorems_count += 1
            scorable_files.add(mod)

        scorable_counts = row.get("scorable_file_counts")
        if isinstance(scorable_counts, Mapping):
            for mod, cnt in scorable_counts.items():
                m = str(mod).strip()
                if not m or _is_forbidden_module(m):
                    continue
                if isinstance(cnt, bool) or not isinstance(cnt, int) or cnt < 0:
                    raise TeachBaselinesError(
                        f"scorable_file_counts[{m!r}] must be a non-negative int (got {cnt!r})."
                    )
                touched_files.add(m)
                if cnt >= 1:
                    scorable_theorem_counts_by_file[m] += cnt
                    scorable_theorems_count += cnt
                    scorable_files.add(m)

        # Fail-closed: ONLY files retaining >= 1 scorable theorem after all filters count toward T1 cutoff.
        counted_files = scorable_files
        if len(counted_files) >= min_distinct_files:
            cutoff_reason = "reached_min_files"
            break

    sufficient = len(counted_files) >= min_distinct_files
    status = "ready" if sufficient else "not_tested_insufficient_files"
    unscorable_touched = sorted(touched_files - scorable_files)
    return {
        "status": status,
        "sufficient_files": sufficient,
        "cutoff_reason": cutoff_reason,
        "snapshot_commit": snapshot_commit,
        "cutoff_iso": T1_CUTOFF_ISO,
        "cutoff_unix_ts": cutoff_unix_ts,
        "min_distinct_files": min_distinct_files,
        "distinct_files_count": len(counted_files),
        "distinct_files": sorted(counted_files),
        "scorable_files_count": len(scorable_files),
        "scorable_files": sorted(scorable_files),
        "scorable_theorems_count": scorable_theorems_count,
        "scorable_theorems_by_file": dict(sorted(scorable_theorem_counts_by_file.items())),
        "touched_files_count": len(touched_files),
        "touched_files": sorted(touched_files),
        "unscorable_touched_files_count": len(unscorable_touched),
        "unscorable_touched_files": unscorable_touched,
        "excluded_forbidden_module_count": excluded_forbidden_module_count,
        "excluded_sorry_count": excluded_sorry_count,
        "excluded_empty_gold_count": excluded_empty_gold_count,
        "excluded_train_type_graph_dup_count": excluded_train_type_graph_dup_count,
        "commits_included": commits_included,
        "closing_commit": closing_commit,
        "closing_unix_ts": closing_unix_ts,
    }


def check_t3_added_theorem_floor(
    *,
    g2_added_theorems: int | None,
    g3_cumulative_added_theorems: int | None,
    min_g2: int = T3_MIN_NEW_THEOREMS_G2,
    min_g3: int = T3_MIN_NEW_THEOREMS_G3_CUMULATIVE,
) -> dict[str, Any]:
    """Fail-closed T3 floor check: requires >= 50 new theorems in G2 and >= 100 cumulative by G3."""
    if isinstance(g2_added_theorems, bool) or isinstance(g3_cumulative_added_theorems, bool):
        raise TeachBaselinesError("T3 added theorem counts must be integers, not bool.")
    g2_val = int(g2_added_theorems) if g2_added_theorems is not None else 0
    g3_val = int(g3_cumulative_added_theorems) if g3_cumulative_added_theorems is not None else 0
    meets_g2 = (g2_added_theorems is not None) and (g2_val >= int(min_g2))
    meets_g3 = (g3_cumulative_added_theorems is not None) and (g3_val >= int(min_g3))
    meets_floor = bool(meets_g2 and meets_g3)
    status = "ok" if meets_floor else "not_tested_insufficient_new_theorems"
    return {
        "status": status,
        "meets_floor": meets_floor,
        "skip_gpu_training": not meets_floor,
        "g2_added_theorems": g2_added_theorems,
        "g3_cumulative_added_theorems": g3_cumulative_added_theorems,
        "min_g2_theorems": int(min_g2),
        "min_g3_cumulative_theorems": int(min_g3),
        "meets_g2_floor": meets_g2,
        "meets_g3_floor": meets_g3,
    }


def evaluate_finder(
    finder: Any,
    goals: Sequence[GoalRecord | Mapping[str, Any]],
    *,
    k: int = 10,
    allowed_candidates_by_goal: Mapping[str, Iterable[str]] | None = None,
    tactic_meta_constants: Iterable[str] | None = None,
    const_to_module: Mapping[str, str] | None = None,
    filter_tactic_meta_gold: bool = True,
) -> dict[str, Any]:
    """Evaluate any finder, excluding `gold == []`, `sorryAx`, and `Mathlib.Tactic*`/`Mathlib.Meta*`.

    Always reports BOTH the primary filtered metrics/counts (tactic/meta excluded) AND the
    old unfiltered-for-tactic-helpers legacy counts/metrics (`legacy_unfiltered_*`).
    """
    norm_goals = [coerce_goal_record(g) for g in goals]
    if not norm_goals:
        raise TeachBaselinesError("evaluate_finder requires at least one goal.")

    tm_set: frozenset[str] = frozenset(
        str(c).strip() for c in (tactic_meta_constants or ()) if str(c).strip()
    )
    if hasattr(finder, "tactic_meta_constants"):
        tm_set = tm_set | frozenset(getattr(finder, "tactic_meta_constants", ()))

    recalls: list[float] = []
    mrrs: list[float] = []
    legacy_recalls: list[float] = []
    legacy_mrrs: list[float] = []
    evaluated_goal_ids: list[str] = []
    evaluated_modules: list[str] = []
    excluded_goal_ids: list[str] = []
    excluded_empty_gold_count = 0
    excluded_sorry_count = 0
    excluded_tactic_meta_module_count = 0
    tactic_meta_gold_dropped_total = 0
    filtered_gold_premise_count = 0
    legacy_unfiltered_gold_premise_count = 0
    abstained = 0

    for g in norm_goals:
        if g.source_module and is_tactic_meta_module(g.source_module):
            excluded_tactic_meta_module_count += 1
            excluded_goal_ids.append(g.goal_id)
            continue
        is_sorry = bool(g.has_sorry or ("sorryAx" in g.gold_premises) or ("sorryAx" in g.constants))
        if is_sorry:
            excluded_sorry_count += 1
            excluded_goal_ids.append(g.goal_id)
            continue

        legacy_gold = (
            list(g.gold_premises_with_tactic_helpers)
            if g.gold_premises_with_tactic_helpers
            else list(g.gold_premises)
        )
        if filter_tactic_meta_gold:
            filtered_gold, dropped_tm = filter_tactic_meta_premises(
                g.gold_premises,
                tactic_meta_constants=tm_set,
                const_to_module=const_to_module,
            )
            tactic_meta_gold_dropped_total += len(dropped_tm)
        else:
            filtered_gold = list(g.gold_premises)

        goal_allowed = (
            allowed_candidates_by_goal.get(g.goal_id)
            if allowed_candidates_by_goal is not None
            else None
        )
        preds: list[tuple[str, float]] | None = None
        if legacy_gold or filtered_gold:
            if hasattr(finder, "rank"):
                if goal_allowed is not None:
                    preds = finder.rank(g, k=k, allowed_candidates=goal_allowed)
                else:
                    preds = finder.rank(g, k=k)
            else:
                preds = finder(g, k)

        if legacy_gold:
            assert preds is not None
            legacy_unfiltered_gold_premise_count += len(legacy_gold)
            legacy_recalls.append(recall_at_k(preds, legacy_gold, k=k))
            legacy_mrrs.append(mrr(preds, legacy_gold))

        if len(filtered_gold) == 0:
            excluded_empty_gold_count += 1
            excluded_goal_ids.append(g.goal_id)
            continue

        assert preds is not None
        if not preds:
            abstained += 1
        filtered_gold_premise_count += len(filtered_gold)
        recalls.append(recall_at_k(preds, filtered_gold, k=k))
        mrrs.append(mrr(preds, filtered_gold))
        evaluated_goal_ids.append(g.goal_id)
        evaluated_modules.append(g.source_module or g.goal_id)

    n_eval = len(recalls)
    n_legacy = len(legacy_recalls)
    mean_rec = round(sum(recalls) / float(n_eval), 6) if n_eval else 0.0
    mean_m = round(sum(mrrs) / float(n_eval), 6) if n_eval else 0.0
    abst_rate = round(abstained / float(n_eval), 6) if n_eval else 0.0
    legacy_mean_rec = round(sum(legacy_recalls) / float(n_legacy), 6) if n_legacy else 0.0
    legacy_mean_m = round(sum(legacy_mrrs) / float(n_legacy), 6) if n_legacy else 0.0

    return {
        "finder": getattr(finder, "name", type(finder).__name__),
        "total_goals": len(norm_goals),
        "n_goals": n_eval,
        "excluded_empty_gold_count": excluded_empty_gold_count,
        "excluded_sorry_count": excluded_sorry_count,
        "excluded_tactic_meta_module_count": excluded_tactic_meta_module_count,
        "tactic_meta_filtered": bool(filter_tactic_meta_gold),
        "tactic_meta_gold_dropped_total": tactic_meta_gold_dropped_total,
        "filtered_gold_premise_count": filtered_gold_premise_count,
        "legacy_unfiltered_n_goals": n_legacy,
        "legacy_unfiltered_gold_premise_count": legacy_unfiltered_gold_premise_count,
        "legacy_unfiltered_mean_recall_at_k": legacy_mean_rec,
        "legacy_unfiltered_mean_mrr": legacy_mean_m,
        "excluded_goal_ids": excluded_goal_ids,
        "evaluated_goal_ids": evaluated_goal_ids,
        "evaluated_modules": evaluated_modules,
        "k": int(k),
        "mean_recall_at_k": mean_rec,
        "mean_mrr": mean_m,
        "abstention_rate": abst_rate,
        "per_goal_recall": recalls,
        "per_goal_mrr": mrrs,
    }


def _validate_paired_scores(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_boot: int,
    ci: float,
    fn_name: str,
) -> tuple[list[float], list[float]]:
    if len(scores_a) != len(scores_b) or len(scores_a) == 0:
        raise TeachBaselinesError(
            f"{fn_name} requires equal non-empty sequences "
            f"(got len_a={len(scores_a)}, len_b={len(scores_b)})."
        )
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 100:
        raise TeachBaselinesError(f"n_boot must be an integer >= 100 (got {n_boot!r}).")
    if isinstance(ci, bool) or not isinstance(ci, (int, float)) or not (0.0 < float(ci) < 1.0):
        raise TeachBaselinesError(f"ci must lie in (0, 1) (got {ci!r}).")

    vals_a: list[float] = []
    vals_b: list[float] = []
    for idx, (a, b) in enumerate(zip(scores_a, scores_b)):
        if isinstance(a, bool) or isinstance(b, bool):
            raise TeachBaselinesError(f"Boolean score not allowed at index {idx}.")
        fa, fb = float(a), float(b)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            raise TeachBaselinesError(f"Non-finite score at index {idx}: ({fa!r}, {fb!r}).")
        vals_a.append(fa)
        vals_b.append(fb)
    return vals_a, vals_b


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_boot: int = 10000,
    seed: int = 20270101,
    ci: float = 0.95,
    min_delta: float | None = None,
) -> dict[str, Any]:
    """Theorem-level paired percentile bootstrap CI on `mean(scores_a) - mean(scores_b)`."""
    vals_a, vals_b = _validate_paired_scores(
        scores_a, scores_b, n_boot=n_boot, ci=ci, fn_name="paired_bootstrap_ci"
    )
    n = len(vals_a)
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    mean_a = sum(vals_a) / float(n)
    mean_b = sum(vals_b) / float(n)
    obs_delta = sum(diffs) / float(n)

    rng = random.Random(int(seed))
    inv_n = 1.0 / float(n)
    boot_means = [sum(rng.choices(diffs, k=n)) * inv_n for _ in range(n_boot)]
    boot_means.sort()

    tail = (1.0 - float(ci)) / 2.0
    lo_idx = max(0, min(n_boot - 1, int(math.floor(tail * (n_boot - 1)))))
    hi_idx = max(0, min(n_boot - 1, int(math.ceil((1.0 - tail) * (n_boot - 1)))))
    ci_low = boot_means[lo_idx]
    ci_high = boot_means[hi_idx]

    result: dict[str, Any] = {
        "method": "paired_theorem_bootstrap",
        "n_pairs": n,
        "n_boot": n_boot,
        "seed": int(seed),
        "ci_level": float(ci),
        "mean_a": round(mean_a, 8),
        "mean_b": round(mean_b, 8),
        "observed_delta": round(obs_delta, 8),
        "observed_delta_pp": round(obs_delta * 100.0, 4),
        "ci_low": round(ci_low, 8),
        "ci_high": round(ci_high, 8),
        "ci_low_pp": round(ci_low * 100.0, 4),
        "ci_high_pp": round(ci_high * 100.0, 4),
        "ci_gt_zero": bool(ci_low > 0.0),
        "meets_t1_gate": bool(obs_delta >= T1_MIN_DELTA and ci_low > 0.0),
        "meets_t3_gate": bool(obs_delta >= T3_MIN_DELTA and ci_low > 0.0),
    }
    if min_delta is not None:
        result["min_delta"] = float(min_delta)
        result["meets_min_delta"] = bool(obs_delta >= float(min_delta) and ci_low > 0.0)
    return result


def module_clustered_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    modules: Sequence[str],
    *,
    n_boot: int = 10000,
    seed: int = 20270101,
    ci: float = 0.95,
    min_delta: float | None = None,
) -> dict[str, Any]:
    """Module-clustered paired 95% bootstrap CI resampling whole modules with replacement (M4)."""
    vals_a, vals_b = _validate_paired_scores(
        scores_a, scores_b, n_boot=n_boot, ci=ci, fn_name="module_clustered_bootstrap_ci"
    )
    if len(modules) != len(vals_a):
        raise TeachBaselinesError(
            f"module_clustered_bootstrap_ci requires len(modules) == len(scores) "
            f"(got {len(modules)} vs {len(vals_a)})."
        )

    clusters_map: dict[str, list[float]] = {}
    for idx, (a, b, mod) in enumerate(zip(vals_a, vals_b, modules)):
        m_clean = str(mod or "").strip()
        if not m_clean:
            raise TeachBaselinesError(
                f"module_clustered_bootstrap_ci: empty module label at index {idx}."
            )
        clusters_map.setdefault(m_clean, []).append(a - b)

    cluster_keys = sorted(clusters_map.keys())
    n_clusters = len(cluster_keys)
    if n_clusters < 2:
        raise TeachBaselinesError(
            f"module_clustered_bootstrap_ci requires >= 2 distinct modules (got {n_clusters})."
        )

    cluster_stats: list[tuple[float, int]] = [
        (sum(clusters_map[m]), len(clusters_map[m])) for m in cluster_keys
    ]
    n = len(vals_a)
    mean_a = sum(vals_a) / float(n)
    mean_b = sum(vals_b) / float(n)
    obs_delta = sum(a - b for a, b in zip(vals_a, vals_b)) / float(n)

    rng = random.Random(int(seed))
    boot_means: list[float] = []
    for _ in range(n_boot):
        drawn = rng.choices(cluster_stats, k=n_clusters)
        num = sum(s for s, _c in drawn)
        den = sum(c for _s, c in drawn)
        boot_means.append(num / float(den))
    boot_means.sort()

    tail = (1.0 - float(ci)) / 2.0
    lo_idx = max(0, min(n_boot - 1, int(math.floor(tail * (n_boot - 1)))))
    hi_idx = max(0, min(n_boot - 1, int(math.ceil((1.0 - tail) * (n_boot - 1)))))
    ci_low = boot_means[lo_idx]
    ci_high = boot_means[hi_idx]

    result: dict[str, Any] = {
        "method": "paired_module_clustered_bootstrap",
        "n_pairs": n,
        "n_clusters": n_clusters,
        "n_boot": n_boot,
        "seed": int(seed),
        "ci_level": float(ci),
        "mean_a": round(mean_a, 8),
        "mean_b": round(mean_b, 8),
        "observed_delta": round(obs_delta, 8),
        "observed_delta_pp": round(obs_delta * 100.0, 4),
        "ci_low": round(ci_low, 8),
        "ci_high": round(ci_high, 8),
        "ci_low_pp": round(ci_low * 100.0, 4),
        "ci_high_pp": round(ci_high * 100.0, 4),
        "ci_gt_zero": bool(ci_low > 0.0),
        "meets_t1_gate": bool(obs_delta >= T1_MIN_DELTA and ci_low > 0.0),
        "meets_t3_gate": bool(obs_delta >= T3_MIN_DELTA and ci_low > 0.0),
    }
    if min_delta is not None:
        result["min_delta"] = float(min_delta)
        result["meets_min_delta"] = bool(obs_delta >= float(min_delta) and ci_low > 0.0)
    return result


def exact_mcnemar_two_sided(
    b_wins: int,
    c_losses: int,
    *,
    alpha: float = T2_ALPHA,
) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test for T2 (parity with Round 7 `5-1 -> 0.21875`).

    Formula: `min(1.0, 2 * sum_{i=0}^{min(b, c)} binom(b + c, i) * 2^{-(b + c)})` (1.0 if b + c == 0).
    """
    if (
        isinstance(b_wins, bool)
        or not isinstance(b_wins, int)
        or b_wins < 0
        or isinstance(c_losses, bool)
        or not isinstance(c_losses, int)
        or c_losses < 0
    ):
        raise TeachBaselinesError(
            f"exact_mcnemar_two_sided requires non-negative integers (got b={b_wins!r}, c={c_losses!r})."
        )
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (0.0 < float(alpha) < 1.0):
        raise TeachBaselinesError(f"alpha must lie in (0, 1) (got {alpha!r}).")

    m = b_wins + c_losses
    if m == 0:
        p_val = 1.0
    else:
        k_min = min(b_wins, c_losses)
        tail_num = sum(math.comb(m, i) for i in range(k_min + 1))
        p_val = min(1.0, (2 * tail_num) / float(1 << m))

    return {
        "test": "paired_exact_mcnemar_two_sided",
        "b_wins": b_wins,
        "c_losses": c_losses,
        "discordant_pairs": m,
        "p_value_two_sided": round(p_val, 8),
        "alpha": float(alpha),
        "significant_at_alpha": bool(m > 0 and p_val < float(alpha)),
        "meets_t2_gate": bool(b_wins > c_losses and m > 0 and p_val < float(alpha)),
    }


def evaluate_t1_t2_t3_gates(
    *,
    t1_candidate_scores: Sequence[float],
    t1_baseline_scores: Sequence[float] | None = None,
    t1_baselines: Mapping[str, Sequence[float]] | None = None,
    t1_modules: Sequence[str] | None = None,
    min_t1_files: int = T1_MIN_DISTINCT_FILES,
    t1_type_graph_dedup_verified: bool = False,
    tactic_meta_filtered: bool = False,
    t1_legacy_unfiltered_summary: Mapping[str, Any] | None = None,
    t2_vs_no_search_b_wins: int,
    t2_vs_no_search_c_losses: int,
    t2_b_wins: int,
    t2_c_losses: int,
    t2_vs_gated_b_wins: int,
    t2_vs_gated_c_losses: int,
    t2_physproof_net_wins: int,
    t2_mathlib_net_wins: int,
    g3_scores: Sequence[float],
    g1_scores: Sequence[float],
    g3_ctrl_scores: Sequence[float],
    t3_modules: Sequence[str] | None = None,
    t3_g2_added_theorems: int | None = None,
    t3_g3_cumulative_added_theorems: int | None = None,
    min_t3_g2_theorems: int = T3_MIN_NEW_THEOREMS_G2,
    min_t3_g3_theorems: int = T3_MIN_NEW_THEOREMS_G3_CUMULATIVE,
    prover_model: str | None = None,
    n_boot: int = 10000,
    seed: int = 20270101,
) -> dict[str, Any]:
    """Bundle T1 (fail-closed all-6-baselines), T2 (4-arm), and T3 (floor + ctrl) into a Class-C receipt.

    Enforces fail-closed:
      - T1: `cand - base >= +5.0` pp AND both theorem-level and module-clustered 95% paired
        CIs > 0 against EVERY ONE of the 6 required baselines (`ALL_BASELINE_NAMES`), with
        `t1_modules` present and covering `>= min_t1_files` (`25` default; else
        `status = "not_tested_insufficient_files"`), `t1_type_graph_dedup_verified == True`,
        and `tactic_meta_filtered == True`.
      - T2 (4 interleaved arms: `no_search`, `two_step_ungated`, `two_step_gated`,
        `neural_gated`): exact two-sided McNemar `p < 0.05` against ALL THREE control arms
        (`no_search`, `two_step_ungated`, `two_step_gated`), plus stratum safety
        (`t2_physproof_net_wins > 0` and `t2_mathlib_net_wins >= 0`). Beating `two_step_*`
        without beating `no_search` at `p < 0.05` is classified `BEATS_OLD_SEARCH_NOT_NO_SEARCH`
        (`meets_t2_gate == False`); beating `no_search` and `two_step_ungated` without beating
        `two_step_gated` is classified `ABSTENTION_GATE_ONLY_GAIN` (`meets_t2_gate == False`).
      - T3 (`t3_self_improvement_gate`): requires `>= 50` newly proved theorems in `G2` and
        `>= 100` cumulative by `G3` (else `status = "not_tested_insufficient_new_theorems"` and
        `meets_t3_gate == False`), AND `g3 - g1 >= +3.0` pp with 95% paired CI > 0 AND
        `g3 - g3_ctrl > 0` with 95% paired CI > 0 (+ module-clustered CIs when `t3_modules` given).
      - Mandatory Class-C receipt invariants (`epistemic_label == "computed_not_proved"`,
        `kernel_authority == 0`, `autonomous_rsi_default_enabled == False`) and fail-closed
        model-policy enforcement when `prover_model` is provided.
    """
    model_policy_dict: dict[str, Any] | None = None
    canonical_model: str | None = None
    if prover_model is not None:
        spec = assert_physproof_model_allowed(prover_model, run_scope="standard")
        canonical_model = spec.canonical_id
        model_policy_dict = spec.to_dict()

    if isinstance(t2_physproof_net_wins, bool) or not isinstance(t2_physproof_net_wins, int):
        raise TeachBaselinesError(f"t2_physproof_net_wins must be int (got {t2_physproof_net_wins!r}).")
    if isinstance(t2_mathlib_net_wins, bool) or not isinstance(t2_mathlib_net_wins, int):
        raise TeachBaselinesError(f"t2_mathlib_net_wins must be int (got {t2_mathlib_net_wins!r}).")
    if isinstance(min_t1_files, bool) or not isinstance(min_t1_files, int) or min_t1_files < 1:
        raise TeachBaselinesError(f"min_t1_files must be a positive int (got {min_t1_files!r}).")

    # --- T1: Fail-closed retrieval gate (all 6 baselines + >=25 files + dedup + tactic/meta filter) ---
    if t1_baselines is not None:
        if not t1_baselines:
            raise TeachBaselinesError("t1_baselines mapping must be non-empty.")
        provided_baselines: dict[str, Sequence[float]] = {str(k): v for k, v in t1_baselines.items()}
    elif t1_baseline_scores is not None:
        provided_baselines = {"single_baseline": t1_baseline_scores}
    else:
        raise TeachBaselinesError(
            "evaluate_t1_t2_t3_gates requires `t1_baselines` covering all 6 ALL_BASELINE_NAMES."
        )

    t1_failure_reasons: list[str] = []
    required_baselines = set(ALL_BASELINE_NAMES)
    missing_baselines = sorted(required_baselines - set(provided_baselines.keys()))
    all_6_baselines_checked = len(missing_baselines) == 0
    if not all_6_baselines_checked:
        t1_failure_reasons.append(f"missing_required_baselines:{missing_baselines}")

    t1_modules_missing = t1_modules is None or len(t1_modules) == 0
    distinct_t1_files: list[str] = []
    if not t1_modules_missing:
        assert t1_modules is not None
        if len(t1_modules) != len(t1_candidate_scores):
            raise TeachBaselinesError(
                f"t1_modules length ({len(t1_modules)}) != t1_candidate_scores length ({len(t1_candidate_scores)})."
            )
        distinct_t1_files = sorted(
            {
                str(m).strip()
                for m in t1_modules
                if str(m).strip() and not _is_forbidden_module(str(m).strip())
            }
        )
    t1_distinct_files_count = len(distinct_t1_files)
    t1_sufficient_files = (not t1_modules_missing) and (t1_distinct_files_count >= min_t1_files)
    if t1_modules_missing:
        t1_failure_reasons.append("missing_t1_modules")
    elif not t1_sufficient_files:
        t1_failure_reasons.append(
            f"insufficient_t1_files:{t1_distinct_files_count}<{min_t1_files}"
        )

    if t1_type_graph_dedup_verified is not True:
        t1_failure_reasons.append("t1_type_graph_dedup_not_verified")
    if tactic_meta_filtered is not True:
        t1_failure_reasons.append("tactic_meta_not_filtered")

    per_baseline: dict[str, dict[str, Any]] = {}
    worst_name = ""
    worst_delta = float("inf")
    all_t1_ok = True
    can_cluster = (not t1_modules_missing) and (t1_distinct_files_count >= 2)
    for b_idx, (b_name, b_scores) in enumerate(sorted(provided_baselines.items())):
        ci_thm = paired_bootstrap_ci(
            t1_candidate_scores,
            b_scores,
            n_boot=n_boot,
            seed=seed + b_idx,
            min_delta=T1_MIN_DELTA,
        )
        ok_b = bool(ci_thm["meets_t1_gate"])
        entry: dict[str, Any] = dict(ci_thm)
        if can_cluster:
            assert t1_modules is not None
            ci_cl = module_clustered_bootstrap_ci(
                t1_candidate_scores,
                b_scores,
                t1_modules,
                n_boot=n_boot,
                seed=seed + 100 + b_idx,
                min_delta=T1_MIN_DELTA,
            )
            entry["module_clustered_ci"] = ci_cl
            ok_b = bool(ok_b and ci_cl["meets_t1_gate"])
        else:
            ok_b = False
        entry["passed"] = ok_b
        per_baseline[b_name] = entry
        if not ok_b:
            all_t1_ok = False
        if ci_thm["observed_delta"] < worst_delta:
            worst_delta = ci_thm["observed_delta"]
            worst_name = b_name

    t1_passed = bool(all_t1_ok)
    if not all_6_baselines_checked:
        t1_passed = False
    if not t1_sufficient_files:
        t1_passed = False
    if t1_type_graph_dedup_verified is not True:
        t1_passed = False
    if tactic_meta_filtered is not True:
        t1_passed = False

    if (not t1_modules_missing) and (not t1_sufficient_files):
        t1_status = "not_tested_insufficient_files"
    elif t1_modules_missing:
        t1_status = "not_tested_missing_modules"
    elif not all_6_baselines_checked:
        t1_status = "incomplete_baselines"
    elif t1_type_graph_dedup_verified is not True:
        t1_status = "unverified_type_graph_dedup"
    elif tactic_meta_filtered is not True:
        t1_status = "unfiltered_tactic_meta"
    elif t1_passed:
        t1_status = "passed"
    else:
        t1_status = "failed"

    t1: dict[str, Any] = {
        "status": t1_status,
        "n_baselines_checked": len(per_baseline),
        "required_baselines": list(ALL_BASELINE_NAMES),
        "missing_baselines": missing_baselines,
        "all_6_baselines_checked": all_6_baselines_checked,
        "t1_distinct_files_count": t1_distinct_files_count,
        "min_t1_files": min_t1_files,
        "t1_sufficient_files": t1_sufficient_files,
        "t1_type_graph_dedup_verified": bool(t1_type_graph_dedup_verified is True),
        "tactic_meta_filtered": bool(tactic_meta_filtered is True),
        "t1_cutoff_commit_start": T1_SNAPSHOT_COMMIT,
        "t1_cutoff_iso": T1_CUTOFF_ISO,
        "failure_reasons": t1_failure_reasons,
        "worst_baseline_name": worst_name,
        "worst_delta_pp": round(worst_delta * 100.0, 4),
        "beats_all_baselines": bool(all_t1_ok and all_6_baselines_checked),
        "meets_t1_gate": t1_passed,
        "per_baseline": per_baseline,
    }
    if t1_legacy_unfiltered_summary is not None:
        t1["legacy_unfiltered_summary"] = dict(t1_legacy_unfiltered_summary)

    # --- T2: 4-arm solve-rate gate (vs `no_search`, `two_step_ungated`, `two_step_gated` + stratum) ---
    mc_no_search = exact_mcnemar_two_sided(
        t2_vs_no_search_b_wins, t2_vs_no_search_c_losses, alpha=T2_ALPHA
    )
    mc_ungated = exact_mcnemar_two_sided(t2_b_wins, t2_c_losses, alpha=T2_ALPHA)
    mc_gated = exact_mcnemar_two_sided(t2_vs_gated_b_wins, t2_vs_gated_c_losses, alpha=T2_ALPHA)
    beats_no_search = bool(mc_no_search["meets_t2_gate"])
    beats_ungated = bool(mc_ungated["meets_t2_gate"])
    beats_gated = bool(mc_gated["meets_t2_gate"])
    stratum_ok = bool(t2_physproof_net_wins > 0 and t2_mathlib_net_wins >= 0)
    t2_passed = bool(beats_no_search and beats_ungated and beats_gated and stratum_ok)

    if t2_passed:
        t2_classification = "LEARNED_RETRIEVAL_WIN"
    elif (beats_ungated or beats_gated) and not beats_no_search:
        t2_classification = "BEATS_OLD_SEARCH_NOT_NO_SEARCH"
    elif beats_no_search and beats_ungated and not beats_gated:
        t2_classification = "ABSTENTION_GATE_ONLY_GAIN"
    elif beats_no_search and beats_ungated and beats_gated and not stratum_ok:
        t2_classification = "STRATUM_REGRESSION_BLOCKED"
    elif (
        (t2_vs_no_search_c_losses > t2_vs_no_search_b_wins and mc_no_search["significant_at_alpha"])
        or (t2_c_losses > t2_b_wins and mc_ungated["significant_at_alpha"])
        or (t2_vs_gated_c_losses > t2_vs_gated_b_wins and mc_gated["significant_at_alpha"])
    ):
        t2_classification = "PROVER_HURTS"
    else:
        t2_classification = "INCONCLUSIVE_OR_NO_GAIN"

    t2: dict[str, Any] = {
        "required_arms": list(T2_REQUIRED_ARMS),
        "vs_no_search": mc_no_search,
        "vs_two_step_ungated": mc_ungated,
        "vs_two_step_gated": mc_gated,
        "beats_no_search": beats_no_search,
        "beats_two_step_ungated": beats_ungated,
        "beats_two_step_gated": beats_gated,
        "t2_physproof_net_wins": t2_physproof_net_wins,
        "t2_mathlib_net_wins": t2_mathlib_net_wins,
        "stratum_ok": stratum_ok,
        "t2_classification": t2_classification,
        "meets_t2_gate": t2_passed,
    }

    # --- T3: Self-improvement gate (`>=50` G2 / `>=100` G3 floor + `g3 - g1 >= 0.03` + `g3 - g3_ctrl > 0`) ---
    t3_floor = check_t3_added_theorem_floor(
        g2_added_theorems=t3_g2_added_theorems,
        g3_cumulative_added_theorems=t3_g3_cumulative_added_theorems,
        min_g2=min_t3_g2_theorems,
        min_g3=min_t3_g3_theorems,
    )
    t3_vs_g1 = paired_bootstrap_ci(
        g3_scores, g1_scores, n_boot=n_boot, seed=seed + 1, min_delta=T3_MIN_DELTA
    )
    t3_vs_ctrl = paired_bootstrap_ci(
        g3_scores, g3_ctrl_scores, n_boot=n_boot, seed=seed + 2, min_delta=0.0
    )
    t3_ctrl_beats = bool(t3_vs_ctrl["observed_delta"] > 0.0 and t3_vs_ctrl["ci_gt_zero"])
    t3_passed = bool(t3_vs_g1["meets_t3_gate"] and t3_ctrl_beats)

    t3_gate: dict[str, Any] = {
        "status": "passed" if (t3_passed and t3_floor["meets_floor"]) else ("not_tested_insufficient_new_theorems" if not t3_floor["meets_floor"] else "failed"),
        "added_theorem_floor": t3_floor,
        "skip_gpu_training": t3_floor["skip_gpu_training"],
        "g3_vs_g1": t3_vs_g1,
        "g3_vs_g3_ctrl": t3_vs_ctrl,
        "beats_g1_by_3pp_ci_gt_zero": bool(t3_vs_g1["meets_t3_gate"]),
        "beats_g3_ctrl_ci_gt_zero": t3_ctrl_beats,
        "meets_t3_gate": t3_passed,
    }
    if t3_modules is not None:
        t3_g1_cl = module_clustered_bootstrap_ci(
            g3_scores, g1_scores, t3_modules, n_boot=n_boot, seed=seed + 101, min_delta=T3_MIN_DELTA
        )
        t3_ctrl_cl = module_clustered_bootstrap_ci(
            g3_scores, g3_ctrl_scores, t3_modules, n_boot=n_boot, seed=seed + 102, min_delta=0.0
        )
        t3_gate["g3_vs_g1_module_clustered_ci"] = t3_g1_cl
        t3_gate["g3_vs_g3_ctrl_module_clustered_ci"] = t3_ctrl_cl
        t3_passed = bool(
            t3_passed
            and t3_g1_cl["meets_t3_gate"]
            and t3_ctrl_cl["observed_delta"] > 0.0
            and t3_ctrl_cl["ci_gt_zero"]
        )
    if not t3_floor["meets_floor"]:
        t3_passed = False
    t3_gate["meets_t3_gate"] = t3_passed
    if t3_floor["meets_floor"]:
        t3_gate["status"] = "passed" if t3_passed else "failed"
    else:
        t3_gate["status"] = "not_tested_insufficient_new_theorems"

    report: dict[str, Any] = {
        "schema": SCHEMA_R8_TEACH_BASELINES,
        "epistemic_label": EPISTEMIC_LABEL,
        "kernel_authority": KERNEL_AUTHORITY,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "t1_retrieval_gate": t1,
        "t2_solve_rate_gate": t2,
        "t3_self_improvement_gate": t3_gate,
        "all_passed": bool(t1_passed and t2_passed and t3_passed),
    }
    if canonical_model is not None:
        report["prover_model"] = canonical_model
        report["prover_model_policy"] = model_policy_dict
    assert_zero_pii(json.dumps(report, sort_keys=True), context="r8_teach_t1_t2_t3_report")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Round 8 TEACH premise-retrieval baselines, anonymizer, abstention gate, and exact stats."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Emit schema, Class-C invariants, and exact McNemar reference checks (zero PII).",
    )
    args = parser.parse_args(argv)
    if not args.dry_run:
        parser.print_help()
        return 0

    summary = {
        "schema": SCHEMA_R8_TEACH_BASELINES,
        "epistemic_label": EPISTEMIC_LABEL,
        "kernel_authority": KERNEL_AUTHORITY,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "core_ubiquitous_primitives_count": len(CORE_UBIQUITOUS_PRIMITIVES),
        "ubiquitous_doc_freq_threshold": UBIQUITOUS_DOC_FREQ_THRESHOLD,
        "tactic_meta_module_prefixes": list(TACTIC_META_MODULE_PREFIXES),
        "t1_min_distinct_files": T1_MIN_DISTINCT_FILES,
        "t1_cutoff_iso": T1_CUTOFF_ISO,
        "t2_required_arms": list(T2_REQUIRED_ARMS),
        "t3_min_new_theorems_g2": T3_MIN_NEW_THEOREMS_G2,
        "t3_min_new_theorems_g3_cumulative": T3_MIN_NEW_THEOREMS_G3_CUMULATIVE,
        "abstention_grid_size": len(ABSTENTION_DOMAIN_FRAC_GRID) * len(ABSTENTION_CONFIDENCE_GRID),
        "finders": list(ALL_BASELINE_NAMES),
        "reference_mcnemar_5_1": exact_mcnemar_two_sided(5, 1),
        "reference_mcnemar_6_0": exact_mcnemar_two_sided(6, 0),
    }
    text = json.dumps(summary, indent=2, sort_keys=True)
    assert_zero_pii(text, context="r8_teach_baselines_cli")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
