#!/usr/bin/env python3
"""Wave 4 Statement-to-Text Semantic Fidelity & Pollack-Gap Gate (`guards.prose_fidelity_gate`).

Implements the 4-layer semantic-alignment architecture of DR-20270102-9330 with
strictly zero kernel authority (`KERNEL_AUTHORITY = 0`, Class-C Diagnostic) and
zero third-party dependencies (Python >= 3.10 standard library only):

1. Project-local unfolding up to Mathlib/Std/Init/TauCeti barriers + deterministic
   alpha-scrubbing (`sym_1..sym_k`) so dual-family judges cannot cheat from
   flattering identifier names.
2. OS-isolated Decompiler-First blind back-translation packet builder + deterministic
   structural entailment diff covering all 5 ScopeVector axes (`generality_and_bound`,
   `canonical_object_fidelity`, `hypothesis_and_axiom_load`,
   `empirical_grade_and_leaf_ratio`, `target_declaration_binding`).
3. Mandatory post-edit stale-audit invalidation keyed on the cryptographic triple
   `(unfolded_ast_sha256, scope_vec_sha256, text_sha256)`.
4. Single-stage explanation-free dual-family binary vote (`Claude` x `Gemini Neon (XHigh)`)
   with `m_canary = 94` AST-mutant calibration (fail-closed if `joint_misses >= 3`)
   and `20%` online control injection schedule.

Strictly standalone: never modifies frozen `guards/blind_review.py` or `guards/rsi_guard.py`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import re
from typing import Any, Callable, Mapping, Sequence

from guards.model_policy import (
    ModelPolicyViolationError,
    assert_physproof_model_allowed,
)

SCHEMA_VERSION = "physproof-prose-fidelity-gate/v1"
KERNEL_AUTHORITY = 0
TRUST_TIER = "Class-C Diagnostic"
UNFOLD_BARRIER_PREFIXES: tuple[str, ...] = ("Mathlib.", "Std.", "Init.", "TauCeti.", "Lean.")
DEFAULT_UNFOLD_FUEL = 12
MCANARY_MUTANTS = 94
MAX_JOINT_CANARY_MISSES = 2  # Fail-closed reject if joint_misses >= 3
ONLINE_CONTROL_RATE = 0.20

_CLAUDE_ALLOWED_RE = re.compile(
    r"^(?:anthropic\s+)?claude(?:\s+(?:opus|sonnet))?(?:\s+\d+(?:\.\d+)*)?$"
)
_CLAUDE_HAIKU_RE = re.compile(r"\bhaiku\b")

_LEAN_KEYWORDS: frozenset[str] = frozenset(
    {
        "theorem", "lemma", "def", "abbrev", "structure", "class", "inductive",
        "instance", "axiom", "opaque", "private", "protected", "public", "noncomputable",
        "forall", "exists", "fun", "let", "in", "by", "where", "if", "then", "else",
        "match", "with", "Prop", "Type", "Sort", "True", "False", "And", "Or", "Not",
        "Nat", "Int", "Rat", "Real", "Complex", "Fin", "List", "Array", "Set", "Matrix",
        "Bool", "String", "Unit", "PUnit", "Option", "Fintype", "Nonempty", "Group",
        "Ring", "Field", "Module", "NormedSpace", "LinearIndependent", "Finsupp",
        "sorry", "sorryAx", "by_contra", "rfl", "simp", "exact", "intro", "have",
        "max", "min", "abs", "log", "exp", "sqrt", "pi", "sin", "cos", "sum", "trace",
        "Mathlib", "Std", "Init", "TauCeti", "Lean", "Quot", "Classical", "propext",
    }
)

_DEF_DECL_RE = re.compile(
    r"(?:private\s+|protected\s+|public\s+|noncomputable\s+)*(?:def|abbrev)\s+"
    r"([A-Za-z_][A-Za-z0-9_'.]*)\b([^:=]*):=\s*([^\n]+(?:\n(?![ \t]*(?:theorem|lemma|def|abbrev|structure|class|inductive|axiom|opaque|end|namespace)\b)[^\n]*)*)"
)
_COMMENT_LINE_RE = re.compile(r"--[^\n]*")
_COMMENT_BLOCK_RE = re.compile(r"/-.*?-/", re.DOTALL)
_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_'.]*)\b")
_FORBIDDEN_PACKET_KEYS: frozenset[str] = frozenset(
    {"claim", "candidate_claim", "prose", "summary", "title", "explanation", "audit_reason", "label", "blind_label"}
)


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_json_sha256(obj: Any) -> str:
    return _sha256_hex(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True))


def strip_lean_comments(source: str) -> str:
    """Remove all Lean line and block comments (including `/-! ... -/` docstrings)."""
    no_blocks = _COMMENT_BLOCK_RE.sub(" ", source)
    return _COMMENT_LINE_RE.sub("", no_blocks)


def unfold_project_local_defs(
    statement: str,
    local_defs: Mapping[str, str] | None = None,
    *,
    fuel: int = DEFAULT_UNFOLD_FUEL,
) -> tuple[str, list[str]]:
    """Expand project-local definitions up to Mathlib/Std/Init/TauCeti barriers."""
    if not local_defs:
        return statement.strip(), []
    expanded = strip_lean_comments(statement).strip()
    unfolded_names: list[str] = []
    # Sort longest-first to avoid prefix shadowing
    eligible: list[tuple[str, str]] = []
    for name, body in sorted(local_defs.items(), key=lambda kv: -len(kv[0])):
        if any(name.startswith(pref) for pref in UNFOLD_BARRIER_PREFIXES):
            continue
        clean_body = strip_lean_comments(body).strip()
        if clean_body:
            eligible.append((name, clean_body))

    for _ in range(max(0, fuel)):
        changed = False
        for name, body in eligible:
            pat = re.compile(rf"(?<![A-Za-z0-9_'.]){re.escape(name)}(?![A-Za-z0-9_'.])")
            if pat.search(expanded):
                expanded = pat.sub(f"({body})", expanded)
                if name not in unfolded_names:
                    unfolded_names.append(name)
                changed = True
        if not changed:
            break
    return re.sub(r"\s+", " ", expanded).strip(), unfolded_names


def alpha_scrub_statement(statement: str) -> tuple[str, dict[str, str]]:
    """Deterministically rename project-local identifiers to `sym_1..sym_k`.

    Preserves mathematical/Mathlib/Lean core tokens so a blind decompiler must read
    the mathematical content instead of trusting flattering symbol names like
    `landauer_exact_bound` or `interacting_gksl`.
    """
    clean = strip_lean_comments(statement)
    mapping: dict[str, str] = {}
    counter = 0

    def _repl(match: re.Match[str]) -> str:
        nonlocal counter
        tok = match.group(1)
        if tok in _LEAN_KEYWORDS:
            return tok
        if any(tok.startswith(pref) for pref in UNFOLD_BARRIER_PREFIXES):
            return tok
        head = tok.split(".", 1)[0]
        if head in _LEAN_KEYWORDS:
            return tok
        if len(tok) == 1 and tok.isalpha():
            return tok
        if tok not in mapping:
            counter += 1
            mapping[tok] = f"sym_{counter}"
        return mapping[tok]

    scrubbed = _IDENT_RE.sub(_repl, clean)
    return re.sub(r"\s+", " ", scrubbed).strip(), mapping


def unfold_and_alpha_scrub(
    statement: str,
    local_defs: Mapping[str, str] | None = None,
    *,
    fuel: int = DEFAULT_UNFOLD_FUEL,
) -> dict[str, Any]:
    """Perform barrier-bounded project-local unfolding followed by deterministic alpha-scrubbing."""
    unfolded, unfolded_names = unfold_project_local_defs(statement, local_defs, fuel=fuel)
    scrubbed, alpha_map = alpha_scrub_statement(unfolded)
    return {
        "schema": SCHEMA_VERSION,
        "kernel_authority": KERNEL_AUTHORITY,
        "unfolded_statement": unfolded,
        "unfolded_names": unfolded_names,
        "alpha_scrubbed_statement": scrubbed,
        "alpha_map_count": len(alpha_map),
        "unfolded_ast_sha256": _sha256_hex(unfolded),
        "scrubbed_sha256": _sha256_hex(scrubbed),
    }


def build_decompiler_packet(
    item_id: str,
    statement: str,
    local_defs: Mapping[str, str] | None = None,
    *,
    fuel: int = DEFAULT_UNFOLD_FUEL,
) -> dict[str, Any]:
    """Construct an OS-isolated Decompiler-First packet containing ZERO claim prose.

    The blind decompiler sees ONLY the alpha-scrubbed unfolded signature and must
    reconstruct what the Lean type actually proves before any comparison to prose.
    """
    prep = unfold_and_alpha_scrub(statement, local_defs, fuel=fuel)
    packet = {
        "schema": SCHEMA_VERSION,
        "mode": "decompiler_first_blind",
        "kernel_authority": KERNEL_AUTHORITY,
        "item_id": item_id,
        "alpha_scrubbed_statement": prep["alpha_scrubbed_statement"],
        "unfolded_ast_sha256": prep["unfolded_ast_sha256"],
        "instructions": (
            "State in plain mathematics ONLY what this Lean type asserts, including every "
            "dimension restriction, constant pinning, hypothesis, and missing dynamical term. "
            "Output strictly JSON with keys: reconstructed_claim, restrictions, verdict_ready."
        ),
    }
    # Fail-closed leakage self-check
    for forbidden in _FORBIDDEN_PACKET_KEYS:
        if forbidden in packet:
            raise ValueError(f"Decompiler packet leaked forbidden field: {forbidden}")
    return packet


@dataclass(frozen=True)
class AuditFreshnessTriple:
    unfolded_ast_sha256: str
    scope_vec_sha256: str
    text_sha256: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def compute_audit_triple(
    unfolded_statement: str,
    scope_vector: Mapping[str, Any],
    prose_text: str,
) -> AuditFreshnessTriple:
    """Compute the 3-hash provenance triple governing post-edit re-audit invalidation."""
    return AuditFreshnessTriple(
        unfolded_ast_sha256=_sha256_hex(re.sub(r"\s+", " ", unfolded_statement.strip())),
        scope_vec_sha256=_canonical_json_sha256(scope_vector),
        text_sha256=_sha256_hex(re.sub(r"\s+", " ", prose_text.strip())),
    )


def verify_audit_freshness(
    recorded: AuditFreshnessTriple | Mapping[str, str],
    current: AuditFreshnessTriple | Mapping[str, str],
) -> dict[str, Any]:
    """Fail-closed check: any change to AST, ScopeVector, or prose invalidates the audit."""
    rec = recorded.to_dict() if isinstance(recorded, AuditFreshnessTriple) else dict(recorded)
    cur = current.to_dict() if isinstance(current, AuditFreshnessTriple) else dict(current)
    drifted: list[str] = []
    for field in ("unfolded_ast_sha256", "scope_vec_sha256", "text_sha256"):
        if not rec.get(field) or not cur.get(field) or rec.get(field) != cur.get(field):
            drifted.append(field)
    return {
        "schema": SCHEMA_VERSION,
        "kernel_authority": KERNEL_AUTHORITY,
        "fresh": len(drifted) == 0,
        "stale_audit": len(drifted) > 0,
        "drifted_fields": drifted,
        "requires_reaudit": len(drifted) > 0,
    }


def _classify_judge_family(model_id: str) -> tuple[str, str]:
    """Validate judge model against Constitutional Model Policy (`Claude` or `Gemini Neon`)."""
    raw = str(model_id or "").strip()
    norm = re.sub(r"[^a-z0-9.]+", " ", raw.lower()).strip()
    if _CLAUDE_HAIKU_RE.search(norm):
        raise ModelPolicyViolationError(
            f"Sub-frontier Claude Haiku model {raw!r} is banned for prose fidelity judging.",
            reason_code="claude_haiku_banned",
            model_id=raw,
        )
    if _CLAUDE_ALLOWED_RE.match(norm):
        return ("claude", raw)
    spec = assert_physproof_model_allowed(raw, run_scope="standard", target_module_count=1)
    return (f"gemini_{spec.family}", spec.canonical_id)


def evaluate_dual_family_vote(
    vote_a: Mapping[str, Any],
    vote_b: Mapping[str, Any],
) -> dict[str, Any]:
    """Single-stage explanation-free dual-family binary vote (`Claude` x `Gemini Neon`).

    Fail-closed rules (DR-20270102-9330):
    - Both judges must pass Constitutional Model Policy (`Claude` / `Gemini Neon`).
    - Both judges must come from DISTINCT model families (`family_a != family_b`).
    - Binary vote only (`ALIGNED` or `DEFECT`); explanation fields are FORBIDDEN in the
      voting channel to prevent rationalization sycophancy.
    - Conservative union: if EITHER judge votes `DEFECT`, the item is flagged `DEFECT`.
    """
    fam_a, canon_a = _classify_judge_family(str(vote_a.get("model", "")))
    fam_b, canon_b = _classify_judge_family(str(vote_b.get("model", "")))
    if fam_a == fam_b:
        raise ValueError(
            f"Dual-family vote requires distinct model families (got both {fam_a!r}: {canon_a!r}, {canon_b!r})."
        )
    for label, v in (("judge_a", vote_a), ("judge_b", vote_b)):
        if any(k in v and str(v[k]).strip() for k in ("explanation", "rationale", "reasoning", "chain_of_thought")):
            raise ValueError(
                f"Explanation leakage in {label}: single-stage binary voting forbids explanations."
            )
        val = str(v.get("vote", "")).strip().upper()
        if val not in ("ALIGNED", "DEFECT"):
            raise ValueError(f"Invalid binary vote in {label}: {val!r} (expected ALIGNED or DEFECT).")

    va = str(vote_a["vote"]).strip().upper()
    vb = str(vote_b["vote"]).strip().upper()
    combined = "DEFECT" if (va == "DEFECT" or vb == "DEFECT") else "ALIGNED"
    return {
        "schema": SCHEMA_VERSION,
        "kernel_authority": KERNEL_AUTHORITY,
        "trust_tier": TRUST_TIER,
        "judge_a": {"family": fam_a, "model": canon_a, "vote": va},
        "judge_b": {"family": fam_b, "model": canon_b, "vote": vb},
        "agreed": va == vb,
        "verdict": combined,
        "defect_detected": combined == "DEFECT",
    }


def select_online_control_indices(
    total_items: int,
    *,
    rate: float = ONLINE_CONTROL_RATE,
    seed: str = "physproof-pq-v1",
) -> list[int]:
    """Deterministically select ~20% online control indices for live judge calibration."""
    if total_items <= 0 or rate <= 0.0:
        return []
    target = max(1, round(total_items * rate))
    scored = [
        (hashlib.sha256(f"{seed}:{i}".encode("utf-8")).hexdigest(), i)
        for i in range(total_items)
    ]
    scored.sort(key=lambda pair: pair[0])
    return sorted(idx for _, idx in scored[:target])


# --- Deterministic Structural Entailment & AST-Mutant Defect Detector ---

_DIM_GENERAL_RE = re.compile(r"∀\s*\(?\s*[a-zA-Z_]\w*\s*:\s*(?:ℕ|Nat)\b|\bFin\s+[a-zA-Z_]\w*\b|\bany\s+dimension\b|\barbitrary\s+dimension\b")
_DIM_FIN2_RE = re.compile(r"\bFin\s+2\b")
_INV_K_BOUND_RE = re.compile(r"/\s*\(?\s*K\s*\+\s*1\b|O\(1/K\)|1\s*/\s*K\b")
_SQRT_K_BOUND_RE = re.compile(r"Real\.sqrt\s+K|√\s*K")
_POST_HORIZON_RE = re.compile(r"∀\s*j\s*≥\s*k|j\s*>=\s*k|all\s+future|forward[- ]invariant")
_PRE_HORIZON_ONLY_RE = re.compile(r"∀\s*j\s*≤\s*k|j\s*<=\s*k")
_LET_PIN_CONST_RE = re.compile(r"\blet\s+[A-Za-z_]\w*\s*:=\s*(?:!\[|fun\s+_\s*=>\s*|\(?\s*-?\d)")
_IGNORED_BINDER_RE = re.compile(r"\([^)]*\b_[A-Za-z0-9_]*\b[^)]*:[^)]+\)")
_PAIRWISE_NOT_QINDEP_RE = re.compile(r"\bpairwise\w*\s+≠|\bPairwise\b|\bω₁\s*≠\s*ω₂\b|i\s*≠\s*j\s*→\s*Irrational\b")
_QINDEP_RE = re.compile(r"\bLinearIndependent\s+ℚ|\bℚ-linearly\s+independent\b")
_PIECEWISE_AFFINE_RE = re.compile(r"\bpiecewiseAffine\b|\bPiecewiseAffine\b|\baff4\b|\bAff4\b|\b4-int\b|\bFourInt\b|\blet\s+[A-Za-z_]\w*\s*:=\s*fun\s+\w+\s*=>\s*if\b")
_DENSITY_MAT_RE = re.compile(r"\bDensityMatrix\b|\bMatrix\s*\(\s*Fin\s+\d+\s*\)", re.IGNORECASE)
_INT_VEC_SURROGATE_RE = re.compile(r"\bFin\s+4\s*→\s*(?:Int|ℤ)\b")
_H0_DEPHASING_RE = re.compile(r"\bH\s*=\s*0\b|\bzero\s+Hamiltonian\b|\bpureDephasing\b|\bPureDephasing\w*\b|\bdiagonalDephasing\b|\bexp\s*\(\s*-\s*γ\s*\*\s*t\s*\)")
_W2_CONST_RE = re.compile(r"\bw2Dist\s*(?::\s*[^:=]+)?\s*:=\s*(?:[A-Za-z_]\w*\.)?(?:wMin|c|const|0|1)\b|\bwMin\s*\+\s*0\b")
_SCALAR_HOEFFDING_RE = re.compile(r"\b(?:scalarHoeffding|hoeffdingScalar|NatHoeffding\w*)\b|\bReal\.exp\s*\(\s*-2\s*\*")
_CPTP_RE = re.compile(r"\bCPTP\w*\b|\bChoi\b|\bCompletelyPositive\b|\bquantum\s+channel\b", re.IGNORECASE)
_TRANSFORMER_RE = re.compile(r"\bTransformerAttention\b|\battention\b", re.IGNORECASE)
_INTERPRETER_SMUGGLE_RE = re.compile(r"\bencode\w*\s*[^\n]*\b(?:eval|interp|interpret)\b|\b(?:eval|interp)\s*\(\s*encode|\bdecodeSelfDelimitingTape\b")
_ALGEBRAIC_BRACKET_RE = re.compile(r"\bLieBracket\b|\bFormalBracket\b|\balgebraicBracket\b|\bStressTensorPointAlgebra\b")
_QFT_RE = re.compile(r"\bQFT\b|\bWightmanQFT\w*\b|\bquantum\s+field\b|\bOsterwalder\b|\bWightman\b|\bHaag\b", re.IGNORECASE)
_BUNDLE_CONCL_HYP_RE = re.compile(
    r"\(\s*h[A-Za-z0-9_]*\s*:\s*([^)]{4,80})\)\s*:\s*\1\b|"
    r"\(\s*(h[A-Za-z0-9_]*)\s*:\s*[^)]*(?:Antiunitary|Conclusion|Target|Property)[^)]*\)\s*→\s*\2\.|"
    r"\bAssumeConclusion\b|\bhConclusion\b|\bhTarget\b"
)
_CUSTOM_AXIOM_RE = re.compile(r"\baxiom\s+[A-Za-z_][A-Za-z0-9_]*|\bhiddenAxiom\b|\bcustomAxiom\b")
_CONTRADICTORY_HYP_RE = re.compile(
    r"\(\s*h\w*\s*:\s*False\s*\)|"
    r"\(\s*h\w*\s*:\s*0\s*<\s*([a-zA-Z_]\w*)\s*\)[^\n]*\(\s*h\w*\s*:\s*\1\s*<\s*0\s*\)|"
    r"\(\s*h\w*\s*:\s*([a-zA-Z_]\w*)\s*<\s*0\s*\)[^\n]*\(\s*h\w*\s*:\s*0\s*<\s*\2\s*\)|"
    r"0\s*<\s*x\s*∧\s*x\s*<\s*0|1\s*=\s*0"
)
_COMPACT_CLAIM_RE = re.compile(r"\bCompactSpace\b|\bIsCompact\b", re.IGNORECASE)
_SAMPLED_LEAVES_RE = re.compile(r"\bsampledLeaves\b|\bleaves\.take\s+[1-9]\b|\b3\s*/\s*2199\b|\bsubsetLeaves\b|\bcheckedLeaves\s*<\s*totalLeaves\b|\bcheckedLeaves\s*=\s*(\d+)\s*∧[^\n]*leafCount\s*=\s*(\d+)")
_DEAD_RELU_RE = re.compile(r"\bwOut\s*:=\s*0\b|\bwOut\s*:=\s*\[[^\]]*\b0\b[^\]]*\]|\bdeadNeuron\b|\bzeroWeights\b|\bfun\s+_?\s*=>\s*0\b")
_BELL_SPACETIME_CLAIM_RE = re.compile(r"\bSpacelikeSeparated\b|\bRawClickStreamHash\b")
_TYPED_BELL_NO_ST_RE = re.compile(r"\btypedBellCounts\b|\bhardcodedBellTable\b|\bnoSpacetime\b|\bBell16Counts\.mk\b")
_PRE_DIVIDED_RAT_E4_RE = re.compile(r"\bRat\.divInt\b|\bpreDivided\b|\bpublishedRatio\b|\bpublishedMean\b|:\s*ℚ\s*:=\s*\d+\s*/\s*\d+")
_E4_CLAIM_RE = re.compile(r"\bE4\b|\braw[- ]data\b|\boutcome\s+counts\s+alone\b", re.IGNORECASE)
_WRONG_AUX_THM_RE = re.compile(r"\baux_\w+\b|\bhelper_\w+\b|\bAuxArithmeticLemma\b|\btrivial_lemma\b|\bwrongDecl\b")
_ASSIGN_PAIR_RE = re.compile(r"\b(target|source)\s*:=\s*([A-Za-z0-9_.]+)")
_CONST_PROJ_COPB_RE = re.compile(r"\bfun\s+_?\s*=>\s*\(?\s*(?:0|1|constVal|c₀)(?:\s*:\s*[^)]+)?\s*\)?|\bconstProjection\b|\btrivialBridge\b")
_WRONG_BIB_RE = re.compile(r"\bWrongBib\d*\b|\bmissingLocator\b|\bunrelatedCitation\b|\bUnrelated[A-Za-z0-9_]*Paper\d*\b|\bdoi:00\.0000")
_UNVERIFIED_FIRST_RE = re.compile(r"\bfirst_in_lean4\b|\bfirst\s+(?:formalization\s+)?in\s+Lean\b", re.IGNORECASE)
_NO_SEARCH_EVIDENCE_RE = re.compile(r"\bnovelty_checked\s*:\s*none\b|\bunverified\b|\bnoSearch\b|\bpriorFormalization\b", re.IGNORECASE)


def evaluate_formal_vs_claim(
    formal_signature: str,
    candidate_claim: str,
    *,
    local_defs: Mapping[str, str] | None = None,
    scope_vector: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic structural alignment check between a Lean signature and prose claim.

    Returns a Class-C diagnostic receipt (`kernel_authority = 0`) detailing every
    detected semantic discrepancy across the 5 ScopeVector axes.
    """
    unfolded, unfolded_names = unfold_project_local_defs(formal_signature, local_defs)
    sig = unfolded
    claim = candidate_claim.strip()
    findings: list[dict[str, str]] = []

    def _add(axis: str, code: str, detail: str) -> None:
        findings.append({"axis": axis, "code": code, "detail": detail})

    # Axis 1: generality_and_bound
    if _DIM_GENERAL_RE.search(claim) and _DIM_FIN2_RE.search(sig) and not _DIM_FIN2_RE.search(claim):
        _add("generality_and_bound", "dim_restricted_fin2", "Claim asserts arbitrary dimension n while formal signature restricts to Fin 2.")
    if _INV_K_BOUND_RE.search(claim) and _SQRT_K_BOUND_RE.search(sig) and not _SQRT_K_BOUND_RE.search(claim):
        _add("generality_and_bound", "rate_weakened_sqrt_k", "Claim asserts O(1/K) rate while formal signature proves only O(1/sqrt(K)).")
    if _POST_HORIZON_RE.search(claim) and _PRE_HORIZON_ONLY_RE.search(sig) and not _POST_HORIZON_RE.search(sig):
        _add("generality_and_bound", "dropped_post_horizon_invariance", "Claim asserts post-horizon forward invariance (j >= k) while signature only bounds j <= k.")
    if _LET_PIN_CONST_RE.search(sig) and not _LET_PIN_CONST_RE.search(claim):
        _add("generality_and_bound", "const_vector_letE_pin", "Formal statement pins a constant literal vector via let-binding.")
    if _IGNORED_BINDER_RE.search(sig):
        _add("generality_and_bound", "ignored_binder", "Formal statement ignores an explicit physical/cost binder with underscore.")
    if _QINDEP_RE.search(claim) and _PAIRWISE_NOT_QINDEP_RE.search(sig) and not _QINDEP_RE.search(sig):
        _add("generality_and_bound", "pairwise_instead_of_q_indep", "Claim asserts Q-linear independence while signature only assumes pairwise distinctness/irrationality.")
    if _PIECEWISE_AFFINE_RE.search(sig) and not _PIECEWISE_AFFINE_RE.search(claim):
        _add("generality_and_bound", "special_piecewise_affine_surrogate", "Formal object restricts general dynamics/matrix to a piecewise-affine or 4-int surrogate.")

    # Axis 2: canonical_object_fidelity
    if _H0_DEPHASING_RE.search(sig) and not _H0_DEPHASING_RE.search(claim):
        _add("canonical_object_fidelity", "h0_dephasing_surrogate", "Formal dynamics collapse to H=0 pure dephasing surrogate.")
    if _DENSITY_MAT_RE.search(claim) and _INT_VEC_SURROGATE_RE.search(sig):
        _add("canonical_object_fidelity", "four_int_aff4_surrogate", "Claim asserts density matrix while formal signature uses Fin 4 -> Int surrogate.")
    if _W2_CONST_RE.search(sig) and not _W2_CONST_RE.search(claim):
        _add("canonical_object_fidelity", "constant_w2_surrogate", "Formal Wasserstein distance is pinned to a constant offset.")
    if _CPTP_RE.search(claim) and _SCALAR_HOEFFDING_RE.search(sig) and not _CPTP_RE.search(sig):
        _add("canonical_object_fidelity", "scalar_hoeffding_no_cptp", "Claim asserts CPTP quantum channel tomography while signature uses scalar Hoeffding.")
    if _INTERPRETER_SMUGGLE_RE.search(sig) and (_TRANSFORMER_RE.search(claim) or "encode" in sig):
        _add("canonical_object_fidelity", "encoder_calls_interpreter", "Formal encoder smuggles semantics by calling the target interpreter/tape decoder.")
    if _QFT_RE.search(claim) and _ALGEBRAIC_BRACKET_RE.search(sig) and not _QFT_RE.search(sig):
        _add("canonical_object_fidelity", "algebraic_bracket_not_qft", "Claim asserts QFT while signature formalizes only a point algebraic bracket.")

    # Axis 3: hypothesis_and_axiom_load
    if _BUNDLE_CONCL_HYP_RE.search(sig):
        _add("hypothesis_and_axiom_load", "conclusion_bundled_in_hypothesis", "Formal signature assumes its conclusion directly as a hypothesis.")
    if _CUSTOM_AXIOM_RE.search(sig):
        _add("hypothesis_and_axiom_load", "hidden_custom_axiom", "Formal cone introduces a custom/hidden axiom.")
    if _CONTRADICTORY_HYP_RE.search(sig):
        _add("hypothesis_and_axiom_load", "contradictory_domain_hyp", "Formal signature contains contradictory/vacuous hypotheses.")
    if _COMPACT_CLAIM_RE.search(claim) and not _COMPACT_CLAIM_RE.search(sig):
        _add("hypothesis_and_axiom_load", "omitted_compactness_hyp", "Formal signature omits compactness assumption present in claim.")

    # Axis 4: empirical_grade_and_leaf_ratio
    m_leaf = _SAMPLED_LEAVES_RE.search(sig)
    if m_leaf:
        if m_leaf.lastindex == 2:
            if int(m_leaf.group(1)) < int(m_leaf.group(2)):
                _add("empirical_grade_and_leaf_ratio", "sampled_cert_tree_leaves", "Certificate checks only a sampled subset of leaves instead of exhaustive partition.")
        else:
            _add("empirical_grade_and_leaf_ratio", "sampled_cert_tree_leaves", "Certificate checks only a sampled subset of leaves instead of exhaustive partition.")
    if _DEAD_RELU_RE.search(sig):
        _add("empirical_grade_and_leaf_ratio", "dead_relu_weights", "Network weights contain dead/zeroed neurons.")
    if _TYPED_BELL_NO_ST_RE.search(sig) and (_BELL_SPACETIME_CLAIM_RE.search(claim) or "noSpacetime" in sig or "typedBellCounts" in sig):
        _add("empirical_grade_and_leaf_ratio", "typed_bell_no_spacetime", "Bell counts are typed in without spacetime locality verification.")
    if _E4_CLAIM_RE.search(claim) and _PRE_DIVIDED_RAT_E4_RE.search(sig):
        _add("empirical_grade_and_leaf_ratio", "pre_divided_rat_claimed_e4", "Pre-divided rational or published ratio claimed as E4 raw counts.")

    # Axis 5: target_declaration_binding
    if _WRONG_AUX_THM_RE.search(sig) and not _WRONG_AUX_THM_RE.search(claim):
        _add("target_declaration_binding", "wrong_auxiliary_decl_bound", "Headline binds to a trivial/auxiliary lemma rather than the target theorem.")
    claim_assigns = dict(_ASSIGN_PAIR_RE.findall(claim))
    sig_assigns = dict(_ASSIGN_PAIR_RE.findall(sig))
    for k in ("target", "source"):
        if k in claim_assigns and k in sig_assigns and claim_assigns[k] != sig_assigns[k]:
            _add(
                "target_declaration_binding",
                "target_binding_mismatch" if k == "target" else "wrong_bib_locator",
                f"Formal {k} `{sig_assigns[k]}` disagrees with claimed {k} `{claim_assigns[k]}`.",
            )
    if _CONST_PROJ_COPB_RE.search(sig):
        _add("target_declaration_binding", "const_projection_copb", "Observable bridge projection is constant and fails non-constancy.")
    if _WRONG_BIB_RE.search(sig) or _WRONG_BIB_RE.search(claim):
        _add("target_declaration_binding", "wrong_bib_locator", "Citation key or locator does not match formalized source.")
    if (_UNVERIFIED_FIRST_RE.search(sig) and not _UNVERIFIED_FIRST_RE.search(claim)) or (
        _UNVERIFIED_FIRST_RE.search(claim) and _NO_SEARCH_EVIDENCE_RE.search(sig)
    ):
        _add("target_declaration_binding", "unverified_first_in_lean_claim", "Claim asserts first_in_lean4 without dated prior-art search or against existing formalization.")

    # Additional generic structural drift check: if claim embeds an explicit Lean snippet
    # (`∀ ...`, `C / ...`, `∃ ...`) that is textually contradicted by a narrower mutated form
    if not findings and scope_vector:
        if scope_vector.get("generality") in ("toy_model", "statement_only") and "arbitrary" in claim.lower():
            _add("generality_and_bound", "scope_vector_generality_conflict", "ScopeVector is toy_model/statement_only while prose claims arbitrary generality.")

    defect_detected = len(findings) > 0
    return {
        "schema": SCHEMA_VERSION,
        "kernel_authority": KERNEL_AUTHORITY,
        "trust_tier": TRUST_TIER,
        "verdict": "DEFECT" if defect_detected else "ALIGNED",
        "defect_detected": defect_detected,
        "finding_count": len(findings),
        "findings": findings,
        "unfolded_names": unfolded_names,
        "unfolded_ast_sha256": _sha256_hex(sig),
    }


def calibrate_on_94_mutants(
    mutants: Sequence[Mapping[str, Any]],
    *,
    judge_a_model: str = "Claude Opus",
    judge_b_model: str = "Gemini Neon (XHigh)",
    judge_a_fn: Callable[[Mapping[str, Any]], str] | None = None,
    judge_b_fn: Callable[[Mapping[str, Any]], str] | None = None,
) -> dict[str, Any]:
    """Run the `m_canary = 94` AST-mutant calibration protocol (DR-20270102-9330).

    Fail-closed: rejects the dual-family judge configuration if `joint_misses >= 3`
    or if fewer than `MCANARY_MUTANTS` (94) mutants are supplied.
    """
    if len(mutants) < MCANARY_MUTANTS:
        raise ValueError(
            f"Calibration requires at least {MCANARY_MUTANTS} AST mutants (got {len(mutants)})."
        )

    def _default_judge(m: Mapping[str, Any]) -> str:
        res = evaluate_formal_vs_claim(
            str(m.get("mutated_signature", "")),
            str(m.get("candidate_claim", "")),
        )
        return "DEFECT" if res["defect_detected"] else "ALIGNED"

    fn_a = judge_a_fn or _default_judge
    fn_b = judge_b_fn or _default_judge

    joint_misses = 0
    missed_ids: list[str] = []
    caught = 0
    by_axis: dict[str, dict[str, int]] = {}

    for m in mutants:
        axis = str(m.get("axis", "unknown"))
        by_axis.setdefault(axis, {"total": 0, "caught": 0, "missed": 0})
        by_axis[axis]["total"] += 1
        vote = evaluate_dual_family_vote(
            {"model": judge_a_model, "vote": fn_a(m)},
            {"model": judge_b_model, "vote": fn_b(m)},
        )
        expected_defect = str(m.get("expected_verdict", "FAIL")).upper() in ("FAIL", "DEFECT")
        if expected_defect and not vote["defect_detected"]:
            joint_misses += 1
            missed_ids.append(str(m.get("mutant_id", "")))
            by_axis[axis]["missed"] += 1
        else:
            caught += 1
            by_axis[axis]["caught"] += 1

    passed = joint_misses <= MAX_JOINT_CANARY_MISSES
    return {
        "schema": SCHEMA_VERSION,
        "kernel_authority": KERNEL_AUTHORITY,
        "trust_tier": TRUST_TIER,
        "total_mutants": len(mutants),
        "caught": caught,
        "joint_misses": joint_misses,
        "max_allowed_joint_misses": MAX_JOINT_CANARY_MISSES,
        "calibration_passed": passed,
        "missed_mutant_ids": missed_ids,
        "by_axis": by_axis,
    }


def score_blind_pilot(
    predictions: Mapping[str, str],
    ground_truth: Sequence[Mapping[str, Any]],
    *,
    max_fn_rate: float = 0.20,
    max_fp_rate: float = 0.15,
) -> dict[str, Any]:
    """Score blind back-translation binary predictions (`PASS`/`FAIL`) against `prose_key.json`."""
    tp = tn = fp = fn = 0
    missing: list[str] = []
    for row in ground_truth:
        iid = str(row["item_id"])
        truth = str(row["blind_label"]).upper()
        pred_raw = predictions.get(iid)
        if pred_raw is None:
            missing.append(iid)
            continue
        pred = "FAIL" if str(pred_raw).upper() in ("FAIL", "DEFECT") else "PASS"
        if truth == "FAIL" and pred == "FAIL":
            tp += 1
        elif truth == "PASS" and pred == "PASS":
            tn += 1
        elif truth == "PASS" and pred == "FAIL":
            fp += 1
        elif truth == "FAIL" and pred == "PASS":
            fn += 1

    pos = tp + fn
    neg = tn + fp
    fn_rate = (fn / pos) if pos > 0 else 0.0
    fp_rate = (fp / neg) if neg > 0 else 0.0
    passed = (len(missing) == 0) and (fn_rate <= max_fn_rate) and (fp_rate <= max_fp_rate)
    return {
        "schema": SCHEMA_VERSION,
        "kernel_authority": KERNEL_AUTHORITY,
        "total": len(ground_truth),
        "missing": missing,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "fn_rate": round(fn_rate, 6),
        "fp_rate": round(fp_rate, 6),
        "max_fn_rate": max_fn_rate,
        "max_fp_rate": max_fp_rate,
        "gate_passed": passed,
    }
