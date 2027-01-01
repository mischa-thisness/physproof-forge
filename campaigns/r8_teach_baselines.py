#!/usr/bin/env python3
"""Round 8 TEACH Premise-Retrieval Baselines, Name-Hidden Control, Abstention Gate & Stats.

Pure Python >= 3.10 standard-library harness (`pyproject.toml` dependencies = `[]`,
`KERNEL_AUTHORITY == 0`). Zero third-party imports, zero PII.

Implements:
  1. Five uniform premise-retrieval baselines (`.rank(goal_record, k=10) -> list[tuple[str, float]]`):
       - `BM25Finder`: classic Okapi BM25 (`k1=1.5, b=0.75`) over tokenized statement
         identifiers/symbols (CamelCase + snake_case + dotted-name splitting).
       - `NameMatchFinder`: identifier / qualified-namespace / symbol overlap + TF-IDF
         Jaccard similarity between goal tokens and candidate theorem names/modules.
       - `HybridBM25NameFinder`: practice-calibrated linear or RRF fusion of BM25 + NameMatch.
       - `TwoStepSearchFinder`: reproduces Round 7 ENGINE-1 two-step import search
         (1-hop import declarations + 2-hop RHS unfolded definitions/signatures).
       - `MostUsedFinder`: global training-snapshot popularity baseline after ubiquitous filter.
  2. Name-hidden ("anonymized") ablation wrapper (`anonymize_corpus_and_goal` /
     `anonymize_corpus_and_goals` + `verify_expr_graph_isomorphism`):
       - Deterministically maps every non-primitive constant across statements, constant
         lists, and `Expr` graphs to opaque IDs (`C_00001`, `C_00002`, ...) while stripping
         module and theorem name strings and preserving strict `Expr` graph isomorphism.
  3. Abstention gate ("When to Show Nothing", `AbstentionGate`):
       - Wraps any baseline or neural finder; decides whether to show premises or abstain
         (`[]`) using four explicit features (`physproof_const_fraction`, `top1_score`,
         `top1_top5_margin`, `top10_entropy`), with thresholds calibrated strictly on
         the practice split.
  4. Pre-registered exact statistical evaluators:
       - `recall_at_k`, `mrr`, `evaluate_finder`
       - `paired_bootstrap_ci` for T1 (`>= +5.0` pp, 95% CI > 0) and T3 (`>= +3.0` pp, 95% CI > 0)
       - `exact_mcnemar_two_sided` for T2 (`p < 0.05`, exact parity with Round 7 `5-1 -> 0.21875`).
  5. Fail-closed anti-leakage firewall (`assert_no_test_split_leakage`, `SplitLeakageError`)
     blocking any `exam`/`test`/`held_out` record or leaked proof field from entering
     calibration, popularity counts, or retrieval inputs.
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
import sys
from typing import Any, Callable, Iterable, Mapping, Sequence

from guards.pple_receipt import assert_zero_pii

SCHEMA_R8_TEACH_BASELINES: str = "physproof-r8-teach-baselines/v1"
KERNEL_AUTHORITY: int = 0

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
FORBIDDEN_MODULE_PREFIXES: tuple[str, ...] = (
    "PhysProof.Validation.",
    "PhysProof.ThirdParty.",
)

DEF_LIKE_KINDS: frozenset[str] = frozenset({"def", "abbrev", "structure", "inductive", "class"})

# Pre-registered Round 8 TEACH thresholds (T1, T2, T3)
T1_MIN_DELTA: float = 0.05  # >= +5.0 percentage points
T3_MIN_DELTA: float = 0.03  # >= +3.0 percentage points
T2_ALPHA: float = 0.05

# Ubiquitous Lean / Mathlib plumbing constants filtered by `MostUsedFinder`
DEFAULT_UBIQUITOUS_PREMISES: frozenset[str] = frozenset(
    {
        "Eq",
        "Eq.refl",
        "Eq.mp",
        "Eq.mpr",
        "Eq.subst",
        "Eq.symm",
        "Eq.trans",
        "rfl",
        "congr",
        "congrArg",
        "congrFun",
        "id",
        "Function.comp",
        "OfNat.ofNat",
        "HAdd.hAdd",
        "HSub.hSub",
        "HMul.hMul",
        "HDiv.hDiv",
        "HPow.hPow",
        "HMod.hMod",
        "Neg.neg",
        "LE.le",
        "LT.lt",
        "GE.ge",
        "GT.gt",
        "Ne",
        "And",
        "And.intro",
        "And.left",
        "And.right",
        "Or",
        "Or.inl",
        "Or.inr",
        "Not",
        "Iff",
        "Iff.intro",
        "Iff.mp",
        "Iff.mpr",
        "True",
        "True.intro",
        "trivial",
        "False",
        "False.elim",
        "Exists",
        "Exists.intro",
        "HEq",
        "Classical.choice",
        "Classical.em",
        "propext",
        "Quot.sound",
        "Decidable.decide",
        "ite",
        "dite",
        "Prop",
        "Type",
        "Sort",
        "Nat",
        "Int",
        "Bool",
    }
)

# Core Lean logical/type/syntax primitives preserved by name-hidden anonymization
DEFAULT_PRIMITIVE_CONSTANTS: frozenset[str] = frozenset(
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
        "True",
        "False",
        "And",
        "Or",
        "Not",
        "Eq",
        "Ne",
        "Iff",
        "Exists",
        "HEq",
        "Nat",
        "Int",
        "Bool",
        "Unit",
        "PUnit",
        "Empty",
        "PEmpty",
        "Prod",
        "Sum",
        "Sigma",
        "Subtype",
        "List",
        "Option",
        "Char",
        "String",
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

_ANON_CONST_RE = re.compile(r"^C_\d{5,}$")
_DOTTED_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*")
_SIMPLE_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_']*")
_MATH_SYMBOL_RE = re.compile(
    r"(<->|->|<=|>=|!=|/\\|\\/|:=|[≤≥≠∀∃→↔∧∨¬∑∏∫∈∉⊆⊂∩∪‖⟨⟩⊗⊕∘∞ℝℂℕℤℚ#])"
)
_CAMEL_BOUNDARY_1_RE = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_BOUNDARY_2_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_DECL_HEADER_NAME_RE = re.compile(
    r"^(\s*(?:@\[[^\]]+\]\s*)*(?:(?:noncomputable|private|protected|scoped|local)\s+)*"
    r"(theorem|lemma|def|abbrev|structure|inductive|class)\s+)([A-Za-z_][A-Za-z0-9_'.]*)\b"
)
_BINDER_GROUP_RE = re.compile(r"[\(\{\[]\s*([A-Za-z_][A-Za-z0-9_'\s]*?)\s*:")
_QUANTIFIER_BINDER_RE = re.compile(r"(?:∀|∃|\bforall\b|\bfun\b)\s+([A-Za-z_][A-Za-z0-9_'\s]*?)(?:\s*[:,⇒]|=>)")
_LET_BINDER_RE = re.compile(r"\blet\s+([A-Za-z_][A-Za-z0-9_']*)\b")


# ---------------------------------------------------------------------------
# Fail-Closed Exceptions & Anti-Leakage Firewall
# ---------------------------------------------------------------------------
class TeachBaselinesError(ValueError):
    """Base fail-closed error for Round 8 TEACH premise-retrieval harness."""


class SplitLeakageError(TeachBaselinesError):
    """Raised when exam/test data or proof fields leak into calibration or retrieval."""


def _is_forbidden_module(module_name: str) -> bool:
    mod = str(module_name or "").strip()
    return any(mod.startswith(pref) for pref in FORBIDDEN_MODULE_PREFIXES)


def _infer_origin(module_name: str, decl_name: str = "") -> str:
    mod = str(module_name or "").strip()
    name = str(decl_name or "").strip()
    if mod.startswith("PhysProof.") or mod == "PhysProof" or name.startswith("PhysProof."):
        return "physproof"
    if mod.startswith("Mathlib.") or mod == "Mathlib" or name.startswith("Mathlib."):
        return "mathlib"
    if mod.startswith("Std.") or name.startswith("Std."):
        return "std"
    if mod.startswith("Init.") or name.startswith("Init."):
        return "init"
    return ""


def _strip_proof_body_from_statement(statement: str, kind: str) -> str:
    text = str(statement or "").strip()
    if not text:
        return ""
    if kind in ("theorem", "lemma") and ":=" in text:
        return text.split(":=", 1)[0].strip()
    if kind in DEF_LIKE_KINDS:
        return re.sub(r":=\s*by\b.*$", ":= <proof omitted>", text, flags=re.DOTALL).strip()
    return text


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
            gid = str(rec.get("goal_id") or rec.get("id") or f"idx_{idx}").strip()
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
    expr_graph: Mapping[str, Any] | None = None
    usage_count: int = 0
    is_ubiquitous: bool = False
    origin: str = ""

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
    statement: str
    theorem_name: str = ""
    full_name: str = ""
    source_module: str = ""
    imports: tuple[str, ...] = ()
    constants: tuple[str, ...] = ()
    expr_graph: Mapping[str, Any] | None = None
    split: str = "practice"
    gold_premises: tuple[str, ...] = ()
    tier: str = "standard"


def coerce_premise_record(obj: PremiseRecord | Mapping[str, Any]) -> PremiseRecord:
    """Normalize a `PremiseRecord` or dict into a proof-stripped `PremiseRecord`."""
    if isinstance(obj, PremiseRecord):
        stmt = _strip_proof_body_from_statement(obj.statement, obj.kind)
        if stmt != obj.statement:
            return PremiseRecord(
                name=obj.name,
                module=obj.module,
                kind=obj.kind,
                statement=stmt,
                constants=obj.constants,
                expr_graph=obj.expr_graph,
                usage_count=obj.usage_count,
                is_ubiquitous=obj.is_ubiquitous,
                origin=obj.origin,
            )
        return obj
    if not isinstance(obj, Mapping):
        raise TeachBaselinesError(f"Unsupported premise record type: {type(obj).__name__}")

    name = str(obj.get("name") or obj.get("full_name") or obj.get("decl_name") or obj.get("id") or "").strip()
    if not name:
        raise TeachBaselinesError("Premise record requires a non-empty 'name'.")
    module = str(obj.get("module") or obj.get("source_module") or "").strip()
    kind = str(obj.get("kind") or "theorem").strip()
    raw_stmt = str(
        obj.get("statement")
        or obj.get("signature")
        or obj.get("type")
        or obj.get("type_str")
        or ""
    )
    stmt = _strip_proof_body_from_statement(raw_stmt, kind)
    raw_consts = obj.get("constants") or obj.get("deps") or obj.get("used_constants") or ()
    consts = tuple(str(c).strip() for c in raw_consts if str(c).strip())
    expr_graph = obj.get("expr_graph")
    if expr_graph is None:
        expr_graph = obj.get("expr")
    usage_count = int(obj.get("usage_count", 0) or 0)
    is_ubiquitous = bool(obj.get("is_ubiquitous", False))
    origin = str(obj.get("origin") or _infer_origin(module, name)).strip()
    return PremiseRecord(
        name=name,
        module=module,
        kind=kind,
        statement=stmt,
        constants=consts,
        expr_graph=expr_graph,
        usage_count=usage_count,
        is_ubiquitous=is_ubiquitous,
        origin=origin,
    )


def coerce_goal_record(obj: GoalRecord | Mapping[str, Any] | Any) -> GoalRecord:
    """Normalize a `GoalRecord`, `Benchmark40Goal`-like object, or dict (blocking proof leakage)."""
    if isinstance(obj, GoalRecord):
        return obj
    if isinstance(obj, Mapping):
        leaked = sorted(k for k in obj.keys() if str(k) in FORBIDDEN_GOAL_KEYS and obj[k])
        if leaked:
            raise SplitLeakageError(
                f"Goal record carries forbidden proof-leakage field(s): {leaked}."
            )
        gid = str(obj.get("goal_id") or obj.get("id") or "goal").strip()
        stmt = str(
            obj.get("statement")
            or obj.get("statement_code")
            or obj.get("goal_state")
            or obj.get("type")
            or ""
        )
        thm_name = str(obj.get("theorem_name") or obj.get("decl_name") or "").strip()
        full_name = str(obj.get("full_name") or "").strip()
        src_mod = str(obj.get("source_module") or obj.get("module") or "").strip()
        imports = tuple(str(x).strip() for x in (obj.get("imports") or ()) if str(x).strip())
        consts = tuple(
            str(x).strip()
            for x in (obj.get("constants") or obj.get("goal_constants") or ())
            if str(x).strip()
        )
        expr_graph = obj.get("expr_graph")
        if expr_graph is None:
            expr_graph = obj.get("expr")
        split = str(obj.get("split") or "practice").strip().lower()
        gold = tuple(
            str(x).strip()
            for x in (obj.get("gold_premises") or obj.get("gold") or ())
            if str(x).strip()
        )
        tier = str(obj.get("tier") or "standard").strip()
        return GoalRecord(
            goal_id=gid,
            statement=stmt,
            theorem_name=thm_name,
            full_name=full_name,
            source_module=src_mod,
            imports=imports,
            constants=consts,
            expr_graph=expr_graph,
            split=split,
            gold_premises=gold,
            tier=tier,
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
            expr_graph=None,
            split=str(getattr(obj, "split", "practice")).strip().lower(),
            gold_premises=(),
            tier=str(getattr(obj, "tier", "standard")),
        )
    raise TeachBaselinesError(f"Unsupported goal record type: {type(obj).__name__}")


# ---------------------------------------------------------------------------
# Tokenization (CamelCase + snake_case + dotted-name splitting)
# ---------------------------------------------------------------------------
def split_identifier_tokens(
    ident: str,
    *,
    include_full: bool = True,
    drop_stopwords: bool = True,
) -> list[str]:
    """Split a Lean identifier on dots, underscores, primes, and CamelCase boundaries.

    Preserves opaque anonymized constant IDs (`C_00001`) as atomic tokens so name-hidden
    ablations never leak spurious shared `'c'` subtokens.
    """
    raw = str(ident or "").strip()
    if not raw:
        return []
    if _ANON_CONST_RE.match(raw):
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
        if _ANON_CONST_RE.match(seg):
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
    """Extract all non-empty lowercase dotted namespace prefixes from qualified names/modules."""
    out: set[str] = set()
    for raw in names:
        clean = str(raw or "").strip()
        if not clean or "." not in clean:
            continue
        parts = [p.lower() for p in clean.split(".") if p]
        for end in range(1, len(parts)):
            out.add(".".join(parts[:end]))
        # Also include full module string when called on module names
    return out


def _extract_module_prefixes(module_name: str) -> set[str]:
    clean = str(module_name or "").strip()
    if not clean:
        return set()
    parts = [p.lower() for p in clean.split(".") if p]
    return {".".join(parts[:end]) for end in range(1, len(parts) + 1)}


def _extract_goal_exact_idents(goal: GoalRecord) -> set[str]:
    """Extract exact non-stopword identifiers/constants from a goal statement + constants."""
    out: set[str] = set()
    for c in goal.constants:
        if c and c not in _STOP_TOKENS:
            out.add(c)
            if "." in c:
                out.add(c.rsplit(".", 1)[-1])
    for m in _DOTTED_IDENT_RE.finditer(goal.statement):
        tok = m.group(0)
        if tok in _STOP_TOKENS:
            continue
        if goal.theorem_name and tok == goal.theorem_name:
            continue
        out.add(tok)
        if "." in tok:
            out.add(tok.rsplit(".", 1)[-1])
    return out


# ---------------------------------------------------------------------------
# Base Finder & Five Simple Premise-Search Baselines
# ---------------------------------------------------------------------------
class BasePremiseFinder:
    """Common interface for all Round 8 TEACH premise finders."""

    name: str = "base"

    def __init__(
        self,
        corpus: Sequence[PremiseRecord | Mapping[str, Any]],
        *,
        exclude_source_module: bool = False,
    ) -> None:
        self.corpus: tuple[PremiseRecord, ...] = tuple(coerce_premise_record(p) for p in corpus)
        self.exclude_source_module: bool = bool(exclude_source_module)

    def _is_excluded(self, cand: PremiseRecord, goal: GoalRecord) -> bool:
        if _is_forbidden_module(cand.module) or _is_forbidden_module(cand.name):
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
        if self.exclude_source_module and goal.source_module and cand.module == goal.source_module:
            return True
        return False

    def rank(self, goal_record: GoalRecord | Mapping[str, Any], k: int = 10) -> list[tuple[str, float]]:
        raise NotImplementedError


class BM25Finder(BasePremiseFinder):
    """Classic Okapi BM25 (`k1=1.5, b=0.75`) over tokenized statement identifiers & symbols."""

    name: str = "bm25"

    def __init__(
        self,
        corpus: Sequence[PremiseRecord | Mapping[str, Any]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        exclude_source_module: bool = False,
    ) -> None:
        super().__init__(corpus, exclude_source_module=exclude_source_module)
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
                parts.append(rec.statement)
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

    def rank(self, goal_record: GoalRecord | Mapping[str, Any], k: int = 10) -> list[tuple[str, float]]:
        if k <= 0 or not self.corpus:
            return []
        goal = coerce_goal_record(goal_record)
        query_src = goal.statement + (" " + " ".join(goal.constants) if goal.constants else "")
        q_tokens = Counter(tokenize_lean_text(query_src))
        if not q_tokens:
            return []

        k1 = self.k1
        b = self.b
        avgdl = self._avgdl
        idf = self._idf

        scored: list[tuple[float, str]] = []
        for idx, cand in enumerate(self.corpus):
            if self._is_excluded(cand, goal):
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
    ) -> None:
        super().__init__(corpus, exclude_source_module=exclude_source_module)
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

    def rank(self, goal_record: GoalRecord | Mapping[str, Any], k: int = 10) -> list[tuple[str, float]]:
        if k <= 0 or not self.corpus:
            return []
        goal = coerce_goal_record(goal_record)
        query_src = goal.statement + (" " + " ".join(goal.constants) if goal.constants else "")
        goal_toks = set(tokenize_lean_text(query_src, include_full_idents=True, include_symbols=False))
        goal_idents = _extract_goal_exact_idents(goal)
        goal_idents_lower = {g.lower() for g in goal_idents if len(g) >= 2}

        goal_ns = extract_namespace_prefixes(goal.constants)
        goal_ns |= extract_namespace_prefixes(m.group(0) for m in _DOTTED_IDENT_RE.finditer(goal.statement))
        for imp in goal.imports:
            goal_ns |= _extract_module_prefixes(imp)

        if not goal_toks and not goal_idents_lower and not goal_ns:
            return []

        idf = self._idf
        default_w = math.log(len(self.corpus) + 1.0) + 1.0

        scored: list[tuple[float, str]] = []
        for idx, cand in enumerate(self.corpus):
            if self._is_excluded(cand, goal):
                continue
            ctoks = self._cand_toks[idx]
            cns = self._cand_ns[idx]
            cshort = self._cand_short_lower[idx]
            cfull = self._cand_name_lower[idx]

            # 1. Weighted TF-IDF Jaccard between goal tokens and candidate name/module tokens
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
    ) -> None:
        super().__init__(corpus, exclude_source_module=exclude_source_module)
        if fusion_mode not in ("rrf", "linear"):
            raise TeachBaselinesError(f"Unsupported fusion_mode={fusion_mode!r}; expected 'rrf' or 'linear'.")
        if not (0.0 <= float(alpha) <= 1.0):
            raise TeachBaselinesError(f"alpha must lie in [0, 1] (got {alpha!r})")
        if isinstance(rrf_k, bool) or int(rrf_k) < 1:
            raise TeachBaselinesError(f"rrf_k must be >= 1 (got {rrf_k!r})")

        self.fusion_mode: str = fusion_mode
        self.alpha: float = float(alpha)
        self.rrf_k: int = int(rrf_k)
        self.bm25 = BM25Finder(self.corpus, k1=k1, b=b, exclude_source_module=exclude_source_module)
        self.name_match = NameMatchFinder(self.corpus, exclude_source_module=exclude_source_module)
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

        ordered = sorted(((sc, n) for n, sc in scores.items() if sc > 0.0), key=lambda item: (-item[0], item[1]))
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
        pool_k = max(k * 4, 64)
        precomputed = [
            (g, self.bm25.rank(g, k=pool_k), self.name_match.rank(g, k=pool_k))
            for g in goals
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
            "n_practice_goals": len(goals),
            "metric": metric,
            "k": int(k),
            "fusion_mode": self.fusion_mode,
            "alpha": self.alpha,
            "rrf_k": self.rrf_k,
            "best_primary_score": round(best_key[0], 6),
            "best_secondary_score": round(best_key[1], 6),
        }
        return dict(self.calibration_summary)

    def rank(self, goal_record: GoalRecord | Mapping[str, Any], k: int = 10) -> list[tuple[str, float]]:
        if k <= 0 or not self.corpus:
            return []
        pool_k = max(k * 4, 64)
        b_res = self.bm25.rank(goal_record, k=pool_k)
        n_res = self.name_match.rank(goal_record, k=pool_k)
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

    Pass 1 ranks reachable declarations from `goal.imports` (plus transitive `PhysProof.*`
    imports up to `max_depth`) matching goal statement identifiers.
    Pass 2 unfolds top matched `def`/`abbrev`/`structure`/`inductive`/`class` signatures
    to extract distinctive RHS identifiers and surfaces 2-hop theorems proving/using them.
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
        exclude_source_module: bool = True,
        strict_imports: bool = False,
    ) -> None:
        super().__init__(corpus, exclude_source_module=exclude_source_module)
        self.module_imports: dict[str, tuple[str, ...]] = {
            str(m).strip(): tuple(str(x).strip() for x in imps if str(x).strip())
            for m, imps in (module_imports or {}).items()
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
        raw_sources: list[str] = list(goal.constants)
        raw_sources.extend(_DOTTED_IDENT_RE.findall(goal.statement))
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

    def _reachable_decls(self, goal: GoalRecord) -> tuple[list[tuple[PremiseRecord, int]], list[str]]:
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
                if not self._is_excluded(rec, goal)
            ]
            mods = sorted({rec.module for rec, _ in decls if rec.module})
            return decls, mods

        queue: deque[tuple[str, int]] = deque((imp.strip(), 0) for imp in goal.imports if imp.strip())
        visited: set[str] = set()
        scanned_modules: list[str] = []
        out: list[tuple[PremiseRecord, int]] = []

        while queue:
            mod, depth = queue.popleft()
            if mod in visited or (forbidden_mod and mod == forbidden_mod) or _is_forbidden_module(mod):
                continue
            visited.add(mod)
            scanned_modules.append(mod)

            for rec in self._by_module.get(mod, ()):
                if not self._is_excluded(rec, goal):
                    out.append((rec, depth))

            origin = _infer_origin(mod)
            if origin == "physproof" and depth < self.max_depth:
                for sub_imp in self.module_imports.get(mod, ()):
                    if (
                        sub_imp.startswith("PhysProof.")
                        and sub_imp not in visited
                        and sub_imp != forbidden_mod
                        and not _is_forbidden_module(sub_imp)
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
        self, goal_record: GoalRecord | Mapping[str, Any], k: int = 10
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

        ordered_ids, id_set = self._extract_query_identifiers(goal)
        all_decls, scanned_modules = self._reachable_decls(goal)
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

            # 3. Signature / constant overlap
            shared = id_set & sig_idents
            score += 5.0 * len(shared)

            if score <= 0.0:
                continue

            # 4. Priority boosts for direct imports & PhysProof definitions
            if depth == 0:
                score += 10.0
            elif depth == 1:
                score += 4.0
            if origin == "physproof":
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
                    # Unfold RHS distinctive identifiers from matched definitions/abbrevs
                    if sn in id_set or h_rec.name in id_set or h_rec.kind in DEF_LIKE_KINDS:
                        rhs_tokens = set(_SIMPLE_IDENT_RE.findall(h_rec.statement)) | set(
                            _DOTTED_IDENT_RE.findall(h_rec.statement)
                        )
                        for c in h_rec.constants:
                            rhs_tokens.add(c)
                            if "." in c:
                                rhs_tokens.add(c.rsplit(".", 1)[-1])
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
                    if origin == "physproof":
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

    def rank(self, goal_record: GoalRecord | Mapping[str, Any], k: int = 10) -> list[tuple[str, float]]:
        return self.rank_with_trace(goal_record, k=k)["ranked"]


class MostUsedFinder(BasePremiseFinder):
    """Popularity baseline returning globally most-frequently-used non-ubiquitous premises."""

    name: str = "most_used"

    def __init__(
        self,
        corpus: Sequence[PremiseRecord | Mapping[str, Any]],
        *,
        usage_counts: Mapping[str, int] | None = None,
        ubiquitous: frozenset[str] = DEFAULT_UBIQUITOUS_PREMISES,
        max_doc_freq_ratio: float = 0.80,
        n_train_docs: int | None = None,
        exclude_source_module: bool = False,
    ) -> None:
        super().__init__(corpus, exclude_source_module=exclude_source_module)
        self.ubiquitous: frozenset[str] = frozenset(ubiquitous)
        self.max_doc_freq_ratio: float = float(max_doc_freq_ratio)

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
                and n_train_docs >= 10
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
        ubiquitous: frozenset[str] = DEFAULT_UBIQUITOUS_PREMISES,
        max_doc_freq_ratio: float = 0.80,
        exclude_source_module: bool = False,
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
            max_doc_freq_ratio=max_doc_freq_ratio,
            n_train_docs=n_docs,
            exclude_source_module=exclude_source_module,
        )
        finder.train_split_sha256 = split_sha
        return finder

    def rank(self, goal_record: GoalRecord | Mapping[str, Any], k: int = 10) -> list[tuple[str, float]]:
        if k <= 0 or not self._ranked_pool:
            return []
        goal = coerce_goal_record(goal_record)
        out: list[tuple[str, float]] = []
        for score, rec in self._ranked_pool:
            if self._is_excluded(rec, goal):
                continue
            out.append((rec.name, round(score, 8)))
            if len(out) >= k:
                break
        return out


# ---------------------------------------------------------------------------
# Name-Hidden ("Anonymized") Ablation Wrapper
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AnonymizedBundle:
    """Output of `anonymize_corpus_and_goal` with bijective constant map & stripped names."""

    corpus: tuple[PremiseRecord, ...]
    goal: GoalRecord
    symbol_map: dict[str, str]
    inverse_map: dict[str, str]
    salt: str


@dataclass(frozen=True)
class AnonymizedMultiBundle:
    """Output of `anonymize_corpus_and_goals` across a shared corpus and multiple goals."""

    corpus: tuple[PremiseRecord, ...]
    goals: tuple[GoalRecord, ...]
    symbol_map: dict[str, str]
    inverse_map: dict[str, str]
    salt: str


def _extract_statement_binders(statement: str) -> set[str]:
    binders: set[str] = set()
    for rx in (_BINDER_GROUP_RE, _QUANTIFIER_BINDER_RE):
        for m in rx.finditer(statement):
            for tok in m.group(1).split():
                if _SIMPLE_IDENT_RE.fullmatch(tok):
                    binders.add(tok)
    for m in _LET_BINDER_RE.finditer(statement):
        binders.add(m.group(1))
    return binders


def _is_const_expr_node(node: Mapping[str, Any]) -> bool:
    kind = str(node.get("kind") or node.get("type") or node.get("tag") or "").strip().lower()
    if kind in ("const", "constant", "const_ref"):
        return True
    if "const" in node or "const_name" in node:
        return True
    return False


def _collect_expr_graph_constants(
    graph: Any,
    out: set[str],
    primitives: frozenset[str],
) -> None:
    if isinstance(graph, Mapping):
        if _is_const_expr_node(graph):
            for key in ("name", "const", "const_name", "value", "label"):
                val = graph.get(key)
                if isinstance(val, str) and val.strip() and val.strip() not in primitives:
                    out.add(val.strip())
        for v in graph.values():
            _collect_expr_graph_constants(v, out, primitives)
    elif isinstance(graph, (list, tuple)):
        for item in graph:
            _collect_expr_graph_constants(item, out, primitives)


def _rewrite_expr_graph(
    graph: Any,
    symbol_map: Mapping[str, str],
    primitives: frozenset[str],
) -> Any:
    if isinstance(graph, Mapping):
        is_const = _is_const_expr_node(graph)
        new_dict: dict[str, Any] = {}
        for k, v in graph.items():
            if is_const and k in ("name", "const", "const_name", "value", "label") and isinstance(v, str):
                clean = v.strip()
                if clean in primitives or not clean:
                    new_dict[k] = clean
                else:
                    new_dict[k] = symbol_map.get(clean, clean)
            else:
                new_dict[k] = _rewrite_expr_graph(v, symbol_map, primitives)
        return new_dict
    if isinstance(graph, list):
        return [_rewrite_expr_graph(item, symbol_map, primitives) for item in graph]
    if isinstance(graph, tuple):
        return tuple(_rewrite_expr_graph(item, symbol_map, primitives) for item in graph)
    return graph


def _rewrite_statement_constants(
    statement: str,
    symbol_map: Mapping[str, str],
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

    binders = _extract_statement_binders(rest) - explicit_constants

    def _sub(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok in symbol_map:
            return symbol_map[tok]
        if tok in primitives or tok in binders:
            return tok
        return symbol_map.get(tok, tok)

    return prefix + _DOTTED_IDENT_RE.sub(_sub, rest)


def anonymize_corpus_and_goals(
    corpus: Sequence[PremiseRecord | Mapping[str, Any]],
    goals: Sequence[GoalRecord | Mapping[str, Any]],
    *,
    primitive_constants: frozenset[str] = DEFAULT_PRIMITIVE_CONSTANTS,
    salt: str = "physproof-r8-anon/v1",
) -> AnonymizedMultiBundle:
    """Deterministically hide all non-primitive constant, module, and theorem names.

    Guarantees:
      - Every non-primitive constant appearing in corpus records, goal statements,
        `constants` lists, `gold_premises`, or `Expr` graphs maps consistently to one
        opaque ID `C_00001`, `C_00002`, ... sorted by `SHA-256(f"{salt}:{name}")`
        (destroying alphabetical/namespace adjacency leakage).
      - Module strings, theorem names, `source_module`, `imports`, and `origin` tags
        are stripped (`""` / `()`).
      - `Expr` graphs remain strictly structurally isomorphic.
    """
    norm_corpus = [coerce_premise_record(p) for p in corpus]
    norm_goals = [coerce_goal_record(g) for g in goals]
    primitives = frozenset(primitive_constants)

    # Pass 1: Collect explicit constant names first (never mistaken for local binders).
    explicit_consts: set[str] = set()
    for rec in norm_corpus:
        if rec.name and rec.name not in primitives:
            explicit_consts.add(rec.name)
            if "." in rec.name and rec.short_name not in primitives:
                explicit_consts.add(rec.short_name)
        for c in rec.constants:
            if c and c not in primitives:
                explicit_consts.add(c)
        if rec.expr_graph is not None:
            _collect_expr_graph_constants(rec.expr_graph, explicit_consts, primitives)

    for g in norm_goals:
        for c in g.constants:
            if c and c not in primitives:
                explicit_consts.add(c)
        for gp in g.gold_premises:
            if gp and gp not in primitives:
                explicit_consts.add(gp)
        if g.expr_graph is not None:
            _collect_expr_graph_constants(g.expr_graph, explicit_consts, primitives)

    # Pass 2: Collect remaining non-primitive, non-binder identifiers from statements.
    all_consts: set[str] = set(explicit_consts)
    for stmt in [r.statement for r in norm_corpus] + [g.statement for g in norm_goals]:
        m_hdr = _DECL_HEADER_NAME_RE.match(stmt)
        body_stmt = stmt[m_hdr.end() :] if m_hdr else stmt
        binders = _extract_statement_binders(body_stmt) - explicit_consts
        for m in _DOTTED_IDENT_RE.finditer(body_stmt):
            tok = m.group(0)
            if tok in primitives or tok in binders:
                continue
            all_consts.add(tok)

    # Collapse unambiguous short-name aliases onto their unique qualified constant so
    # `PhysProof.Quantum.bellOp` (in `constants`/`expr_graph`) and `bellOp` (in `statement`)
    # receive the exact same opaque ID `C_00xxx`.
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

    # Deterministic hash-salted ordering so opaque IDs cannot even leak alphabetical adjacency.
    ordered_consts = sorted(
        canonical_consts,
        key=lambda c: (hashlib.sha256(f"{salt}:{c}".encode("utf-8")).hexdigest(), c),
    )
    symbol_map: dict[str, str] = {
        orig: f"C_{idx:05d}" for idx, orig in enumerate(ordered_consts, start=1)
    }
    inverse_map: dict[str, str] = {opaque: orig for orig, opaque in symbol_map.items()}
    for short_alias, full_canon in alias_to_canonical.items():
        symbol_map[short_alias] = symbol_map[full_canon]
    for short_name, fulls in short_to_fulls.items():
        if len(fulls) == 1 and short_name not in primitives and short_name not in symbol_map:
            symbol_map[short_name] = symbol_map[next(iter(fulls))]
    frozen_explicit = frozenset(explicit_consts)

    anon_corpus: list[PremiseRecord] = []
    for rec in norm_corpus:
        anon_name = symbol_map.get(rec.name, rec.name)
        anon_stmt = _rewrite_statement_constants(
            rec.statement,
            symbol_map,
            primitives,
            frozen_explicit,
            strip_decl_name=True,
        )
        anon_consts = tuple(
            c if c in primitives else symbol_map.get(c, c) for c in rec.constants
        )
        anon_graph = (
            _rewrite_expr_graph(rec.expr_graph, symbol_map, primitives)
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
                expr_graph=anon_graph,
                usage_count=rec.usage_count,
                is_ubiquitous=rec.is_ubiquitous,
                origin="",
            )
        )

    anon_goals: list[GoalRecord] = []
    for g_idx, g in enumerate(norm_goals, start=1):
        anon_stmt = _rewrite_statement_constants(
            g.statement,
            symbol_map,
            primitives,
            frozen_explicit,
            strip_decl_name=True,
        )
        anon_consts = tuple(
            c if c in primitives else symbol_map.get(c, c) for c in g.constants
        )
        anon_gold = tuple(
            gp if gp in primitives else symbol_map.get(gp, gp) for gp in g.gold_premises
        )
        anon_graph = (
            _rewrite_expr_graph(g.expr_graph, symbol_map, primitives)
            if g.expr_graph is not None
            else None
        )
        anon_goals.append(
            GoalRecord(
                goal_id=f"G_{g_idx:05d}",
                statement=anon_stmt,
                theorem_name="",
                full_name="",
                source_module="",
                imports=(),
                constants=anon_consts,
                expr_graph=anon_graph,
                split=g.split,
                gold_premises=anon_gold,
                tier=g.tier,
            )
        )

    return AnonymizedMultiBundle(
        corpus=tuple(anon_corpus),
        goals=tuple(anon_goals),
        symbol_map=symbol_map,
        inverse_map=inverse_map,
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
        salt=multi.salt,
    )


def verify_expr_graph_isomorphism(
    orig_graph: Any,
    anon_graph: Any,
    symbol_map: Mapping[str, str],
    *,
    primitive_constants: frozenset[str] = DEFAULT_PRIMITIVE_CONSTANTS,
) -> bool:
    """Verify strict structural graph isomorphism between original and anonymized `Expr` graphs."""
    if type(orig_graph) is not type(anon_graph):
        return False
    if isinstance(orig_graph, Mapping):
        if set(orig_graph.keys()) != set(anon_graph.keys()):
            return False
        is_const = _is_const_expr_node(orig_graph)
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
            else:
                if not verify_expr_graph_isomorphism(
                    ov, av, symbol_map, primitive_constants=primitive_constants
                ):
                    return False
        return True
    if isinstance(orig_graph, (list, tuple)):
        if len(orig_graph) != len(anon_graph):
            return False
        return all(
            verify_expr_graph_isomorphism(o, a, symbol_map, primitive_constants=primitive_constants)
            for o, a in zip(orig_graph, anon_graph)
        )
    return bool(orig_graph == anon_graph)


# ---------------------------------------------------------------------------
# Abstention Gate ("When to Show Nothing")
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AbstentionFeatures:
    """Explicit retrieval-confidence and domain features used by `AbstentionGate`."""

    physproof_const_fraction: float
    top1_score: float
    top1_top5_margin: float
    top10_entropy: float
    top10_entropy_nats: float
    candidate_count: int


@dataclass(frozen=True)
class AbstentionThresholds:
    """Practice-calibrated threshold vector governing premise display vs abstention."""

    min_physproof_const_fraction: float = 0.05
    min_top1_score: float = 0.15
    min_top1_top5_margin: float = 0.02
    max_top10_entropy: float = 0.95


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
    known_physproof_constants: frozenset[str] = frozenset(),
) -> AbstentionFeatures:
    """Extract the four explicit abstention features from `(goal, raw_ranked)`."""
    goal = coerce_goal_record(goal_record)

    # 1. Fraction of PhysProof-namespace constants in goal
    consts: list[str] = []
    seen_c: set[str] = set()
    for c in goal.constants:
        if c and c not in DEFAULT_PRIMITIVE_CONSTANTS and c not in seen_c:
            seen_c.add(c)
            consts.append(c)
    if not consts:
        m_hdr = _DECL_HEADER_NAME_RE.match(goal.statement)
        body = goal.statement[m_hdr.end() :] if m_hdr else goal.statement
        binders = _extract_statement_binders(body)
        for m in _DOTTED_IDENT_RE.finditer(body):
            tok = m.group(0)
            if tok in DEFAULT_PRIMITIVE_CONSTANTS or tok in binders or tok in _STOP_TOKENS:
                continue
            if tok not in seen_c:
                seen_c.add(tok)
                consts.append(tok)

    if consts:
        pp_hits = sum(
            1
            for c in consts
            if c.startswith("PhysProof.") or c in known_physproof_constants
        )
        pp_frac = pp_hits / float(len(consts))
    elif goal.imports:
        pp_imps = sum(1 for imp in goal.imports if imp.startswith("PhysProof."))
        pp_frac = pp_imps / float(len(goal.imports))
    else:
        pp_frac = 0.0

    # 2. Top-1 confidence score & 3. Top-1 / Top-5 margin
    top10 = [float(s) for _, s in raw_ranked[:10]]
    n_cand = len(top10)
    if n_cand == 0:
        return AbstentionFeatures(
            physproof_const_fraction=round(pp_frac, 6),
            top1_score=0.0,
            top1_top5_margin=0.0,
            top10_entropy=1.0,
            top10_entropy_nats=0.0,
            candidate_count=0,
        )

    top1 = top10[0]
    if n_cand >= 5:
        margin = top1 - top10[4]
    elif n_cand >= 2:
        margin = top1 - top10[-1]
    else:
        margin = top1

    # 4. Normalized Shannon entropy of top-10 scores in [0, 1]
    if n_cand == 1:
        norm_entropy = 0.0
        entropy_nats = 0.0
    else:
        if all(s >= 0.0 for s in top10) and sum(top10) > 0.0:
            total_s = sum(top10)
            probs = [s / total_s for s in top10]
        else:
            max_s = max(top10)
            exps = [math.exp(max(-700.0, min(700.0, s - max_s))) for s in top10]
            sum_e = sum(exps)
            probs = [e / sum_e for e in exps]
        entropy_nats = -sum(p * math.log(p) for p in probs if p > 0.0)
        norm_entropy = min(1.0, max(0.0, entropy_nats / math.log(float(n_cand))))

    return AbstentionFeatures(
        physproof_const_fraction=round(pp_frac, 6),
        top1_score=round(top1, 6),
        top1_top5_margin=round(margin, 6),
        top10_entropy=round(norm_entropy, 6),
        top10_entropy_nats=round(entropy_nats, 6),
        candidate_count=n_cand,
    )


class AbstentionGate:
    """Wraps ANY premise finder (baseline or neural) and returns `[]` when showing premises hurts."""

    name: str = "abstention_gate"

    def __init__(
        self,
        finder: Any,
        *,
        thresholds: AbstentionThresholds | None = None,
        known_physproof_constants: Iterable[str] = (),
    ) -> None:
        if not (hasattr(finder, "rank") or callable(finder)):
            raise TeachBaselinesError("AbstentionGate requires a finder with `.rank(goal, k)` or a callable.")
        self.finder = finder
        self.thresholds: AbstentionThresholds = thresholds or AbstentionThresholds()
        known: set[str] = {str(c).strip() for c in known_physproof_constants if str(c).strip()}
        # Auto-harvest PhysProof-origin symbols if the wrapped finder exposes `.corpus`
        if hasattr(finder, "corpus"):
            for rec in getattr(finder, "corpus", ()):
                if isinstance(rec, PremiseRecord) and rec.resolved_origin == "physproof":
                    known.add(rec.name)
                    if rec.short_name:
                        known.add(rec.short_name)
        self.known_physproof_constants: frozenset[str] = frozenset(known)
        self.calibrated: bool = False
        self.calibration_summary: dict[str, Any] = {}

    def _call_finder(
        self, goal_record: GoalRecord | Mapping[str, Any], k: int
    ) -> list[tuple[str, float]]:
        if hasattr(self.finder, "rank"):
            return list(self.finder.rank(goal_record, k=k))
        return list(self.finder(goal_record, k))

    def decide(
        self, goal_record: GoalRecord | Mapping[str, Any], k: int = 10
    ) -> AbstentionDecision:
        """Evaluate abstention features and return full decision + gated ranking."""
        if k <= 0:
            feats = compute_abstention_features(
                goal_record, (), known_physproof_constants=self.known_physproof_constants
            )
            return AbstentionDecision(
                show_premises=False,
                abstained=True,
                reasons=("non_positive_k",),
                features=feats,
                ranked=(),
            )

        raw_ranked = self._call_finder(goal_record, max(k, 10))
        feats = compute_abstention_features(
            goal_record,
            raw_ranked,
            known_physproof_constants=self.known_physproof_constants,
        )
        thr = self.thresholds
        reasons: list[str] = []
        if not raw_ranked:
            reasons.append("no_candidates")
        if feats.physproof_const_fraction < thr.min_physproof_const_fraction:
            reasons.append("low_physproof_const_fraction")
        if feats.top1_score < thr.min_top1_score:
            reasons.append("low_top1_score")
        if feats.top1_top5_margin < thr.min_top1_top5_margin:
            reasons.append("low_top1_top5_margin")
        if feats.top10_entropy > thr.max_top10_entropy:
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

    def rank(self, goal_record: GoalRecord | Mapping[str, Any], k: int = 10) -> list[tuple[str, float]]:
        """Uniform finder API: returns wrapped finder's top-k or `[]` when abstaining."""
        return list(self.decide(goal_record, k=k).ranked)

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
        """Calibrate abstention thresholds strictly on the practice split (fail-closed)."""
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
                g, raw, known_physproof_constants=self.known_physproof_constants
            )
            if help_labels is not None:
                if g.goal_id not in help_labels:
                    raise TeachBaselinesError(
                        f"AbstentionGate.calibrate: missing help_labels entry for goal {g.goal_id!r}."
                    )
                util = float(help_labels[g.goal_id])
            else:
                rec = recall_at_k(raw, g.gold_premises, k=k)
                if rec >= min_useful_recall:
                    util = 1.0
                elif rec > 0.0:
                    util = 0.25
                else:
                    util = -float(harm_penalty)
            rows.append((feats, util))

        pp_grid = sorted({0.0, 0.05, 0.1, 0.2, 0.35} | {r[0].physproof_const_fraction for r in rows})
        top1_vals = sorted({0.0} | {r[0].top1_score for r in rows})
        margin_vals = sorted({0.0} | {r[0].top1_top5_margin for r in rows})
        ent_grid = sorted({0.70, 0.80, 0.88, 0.95, 1.0} | {r[0].top10_entropy for r in rows})

        # Keep grid bounded deterministically on larger practice splits
        def _thin(vals: list[float], cap: int = 8) -> list[float]:
            if len(vals) <= cap:
                return vals
            step = (len(vals) - 1) / float(cap - 1)
            return sorted({vals[int(round(i * step))] for i in range(cap)})

        pp_cands = _thin(pp_grid, 8)
        top1_cands = _thin(top1_vals, 8)
        margin_cands = _thin(margin_vals, 8)
        ent_cands = _thin(ent_grid, 8)

        best_util = float("-inf")
        best_shown = len(rows) + 1
        best_thr = self.thresholds

        for min_pp in pp_cands:
            for min_t1 in top1_cands:
                for min_m in margin_cands:
                    for max_e in ent_cands:
                        total_u = 0.0
                        shown = 0
                        for feats, util in rows:
                            if (
                                feats.candidate_count > 0
                                and feats.physproof_const_fraction >= min_pp
                                and feats.top1_score >= min_t1
                                and feats.top1_top5_margin >= min_m
                                and feats.top10_entropy <= max_e
                            ):
                                total_u += util
                                shown += 1
                        # Maximize practice utility; tie-break by more conservative abstention (fewer shown)
                        if (total_u > best_util + 1e-12) or (
                            abs(total_u - best_util) <= 1e-12 and shown < best_shown
                        ):
                            best_util = total_u
                            best_shown = shown
                            best_thr = AbstentionThresholds(
                                min_physproof_const_fraction=round(min_pp, 6),
                                min_top1_score=round(min_t1, 6),
                                min_top1_top5_margin=round(min_m, 6),
                                max_top10_entropy=round(max_e, 6),
                            )

        self.thresholds = best_thr
        self.calibrated = True
        always_show_util = sum(u for feats, u in rows if feats.candidate_count > 0)
        self.calibration_summary = {
            "practice_split_sha256": split_sha,
            "n_practice_goals": len(goals),
            "always_show_utility": round(always_show_util, 6),
            "calibrated_utility": round(best_util, 6),
            "shown_count": best_shown,
            "abstained_count": len(goals) - best_shown,
            "thresholds": {
                "min_physproof_const_fraction": best_thr.min_physproof_const_fraction,
                "min_top1_score": best_thr.min_top1_score,
                "min_top1_top5_margin": best_thr.min_top1_top5_margin,
                "max_top10_entropy": best_thr.max_top10_entropy,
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


def evaluate_finder(
    finder: Any,
    goals: Sequence[GoalRecord | Mapping[str, Any]],
    *,
    k: int = 10,
) -> dict[str, Any]:
    """Evaluate any finder over a list of goals, returning Recall@k, MRR, and per-goal arrays."""
    norm_goals = [coerce_goal_record(g) for g in goals]
    if not norm_goals:
        raise TeachBaselinesError("evaluate_finder requires at least one goal.")
    recalls: list[float] = []
    mrrs: list[float] = []
    abstained = 0
    for g in norm_goals:
        preds = finder.rank(g, k=k) if hasattr(finder, "rank") else finder(g, k)
        if not preds:
            abstained += 1
        recalls.append(recall_at_k(preds, g.gold_premises, k=k))
        mrrs.append(mrr(preds, g.gold_premises))
    n = float(len(norm_goals))
    return {
        "finder": getattr(finder, "name", type(finder).__name__),
        "n_goals": len(norm_goals),
        "k": int(k),
        "mean_recall_at_k": round(sum(recalls) / n, 6),
        "mean_mrr": round(sum(mrrs) / n, 6),
        "abstention_rate": round(abstained / n, 6),
        "per_goal_recall": recalls,
        "per_goal_mrr": mrrs,
    }


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_boot: int = 10000,
    seed: int = 20270101,
    ci: float = 0.95,
    min_delta: float | None = None,
) -> dict[str, Any]:
    """Paired percentile bootstrap CI on `mean(scores_a) - mean(scores_b)` for T1/T3 gates."""
    if len(scores_a) != len(scores_b) or len(scores_a) == 0:
        raise TeachBaselinesError(
            f"paired_bootstrap_ci requires equal non-empty sequences "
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
    t1_baseline_scores: Sequence[float],
    t2_b_wins: int,
    t2_c_losses: int,
    t3_candidate_scores: Sequence[float],
    t3_baseline_scores: Sequence[float],
    n_boot: int = 10000,
    seed: int = 20270101,
) -> dict[str, Any]:
    """Bundle T1, T2, and T3 pre-registered statistical verdicts into one zero-PII receipt."""
    t1 = paired_bootstrap_ci(t1_candidate_scores, t1_baseline_scores, n_boot=n_boot, seed=seed, min_delta=T1_MIN_DELTA)
    t2 = exact_mcnemar_two_sided(t2_b_wins, t2_c_losses, alpha=T2_ALPHA)
    t3 = paired_bootstrap_ci(t3_candidate_scores, t3_baseline_scores, n_boot=n_boot, seed=seed + 1, min_delta=T3_MIN_DELTA)
    report = {
        "schema": SCHEMA_R8_TEACH_BASELINES,
        "kernel_authority": KERNEL_AUTHORITY,
        "t1_retrieval_gate": t1,
        "t2_solve_rate_gate": t2,
        "t3_abstention_or_delta_gate": t3,
        "all_passed": bool(t1["meets_t1_gate"] and t2["meets_t2_gate"] and t3["meets_t3_gate"]),
    }
    assert_zero_pii(json.dumps(report, sort_keys=True), context="r8_teach_t1_t2_t3_report")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Round 8 TEACH premise-retrieval baselines, anonymizer, abstention gate, and exact stats."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Emit schema and exact McNemar reference checks (zero PII).",
    )
    args = parser.parse_args(argv)
    summary = {
        "schema": SCHEMA_R8_TEACH_BASELINES,
        "kernel_authority": KERNEL_AUTHORITY,
        "finders": [
            BM25Finder.name,
            NameMatchFinder.name,
            HybridBM25NameFinder.name,
            TwoStepSearchFinder.name,
            MostUsedFinder.name,
        ],
        "reference_mcnemar_5_1": exact_mcnemar_two_sided(5, 1),
        "reference_mcnemar_6_0": exact_mcnemar_two_sided(6, 0),
    }
    text = json.dumps(summary, indent=2, sort_keys=True)
    assert_zero_pii(text, context="r8_teach_baselines_cli")
    if args.dry_run or True:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
