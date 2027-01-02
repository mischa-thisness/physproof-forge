#!/usr/bin/env python3
"""Round 8 TEACH-1: Module-by-Module Lean 4.37.0 Premise, Def & `have`-Step Extractor.

Extracts deterministic premise-selection training datasets from prebuilt Lean 4
(`leanprover/lean4:v4.37.0`) `.olean` / `.olean.private` files across `PhysProof`
(excluding `PhysProof.Validation.*`, including `PhysProof.ThirdParty.*`), `TauCeti`,
and `Mathlib` (excluding `Mathlib.Tactic.*` and `Mathlib.Meta.*` modules and
tactic-inserted helper constants), strictly module-by-module at `.exported` import
level inside a `MemoryMax=12G` / `MemorySwapMax=0` cgroup scope (preventing
whole-library 24 GB OOMs).

Architecture & Non-Negotiable Invariants:
  - Pure Python >= 3.10 standard library (`pyproject.toml` dependencies == `[]`).
  - Zero kernel authority (`KERNEL_AUTHORITY == 0`, Class C off-kernel data
    extraction pipeline; `EPISTEMIC_LABEL == "computed_not_proved"`).
  - Autonomous RSI remains off by default (`AUTONOMOUS_RSI_DEFAULT_ENABLED == False`).
  - Snapshot cut fixed at `PhysProof` commit `1ab3fce0f79c294402562f657bef16579d23e6bf`
    with pinned `lake-manifest.json` SHA-256 locking `TauCeti` and `mathlib`.
  - Prebuilt `.olean` caches are read-only; extracted datasets stay strictly local
    under `~/.cache/physproof-r8/teach-data/` and are never committed.
  - Declarations referencing `sorryAx` (directly or through looked-through helpers)
    and `Prop`-valued typeclass `instance` declarations are excluded from queries
    and target answers.
  - `isPropType` uses a separate `>= 256` binder telescope budget independent of
    definition-unfolding fuel so theorems/haves with `>= 10` binders are never dropped.
  - Every theorem record emits baseline-parity fields (`statement`, `constants`,
    `module_imports`) alongside `type_graph`, and `defs.jsonl` exports non-`Prop`
    `def`/`abbrev`/`structure`/`inductive`/`class` signatures + `rhs_constants`.
  - Auto-generated Lean constants are looked through recursively and NEVER emitted
    as target answers; the fixed ubiquitous-lemma filter drops the 29 core primitives,
    every constant appearing in strictly `> 5%` of the unified multi-library snapshot,
    and every premise defined in `Mathlib.Tactic.*` / `Mathlib.Meta.*` (`tactic_meta_constants`
    locked with SHA-256 inside `ubiquitous_filter.json`), while preserving
    `used_theorems_with_tactic_helpers` for secondary legacy reporting.
  - Dataset files are chunked to `<= 8 MiB` with per-chunk SHA-256 manifests and
    fail-closed reassembly verification for Colab transfer.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterable, Mapping, Sequence

from guards.pple_receipt import assert_zero_pii

# ---------------------------------------------------------------------------
# Frozen Pre-Registered Constants
# ---------------------------------------------------------------------------
SCHEMA_VERSION = "physproof-r8-teach-extract/v1"
CHUNKS_MANIFEST_SCHEMA = "physproof-r8-teach-chunks/v1"
EXTRACTION_STATE_SCHEMA = "physproof-r8-teach-state/v1"
UBIQUITOUS_FILTER_SCHEMA = "physproof-r8-teach-ubiquitous-filter/v1"
TACTIC_META_CONSTANTS_SCHEMA = "physproof-r8-teach-tactic-meta-constants/v1"
PROVENANCE_SCHEMA = "physproof-r8-teach-olean-provenance/v1"

SNAPSHOT_COMMIT = "1ab3fce0f79c294402562f657bef16579d23e6bf"
SNAPSHOT_COMMIT_ISO = "2027-01-01T11:42:34-08:00"
SNAPSHOT_COMMIT_UNIX_TS = 1798832554
SNAPSHOT_LAKE_MANIFEST_SHA256 = (
    "de01a3a34c36d3d9f083bfb0d469223c3ad5c9575bc095d72bac31216c4c7126"
)
SNAPSHOT_TAUCETI_REV = "5eceea9073037a033fd61c84f586d182422eb7f2"
SNAPSHOT_MATHLIB_REV = "b19a33db3379b26e9dd8e640ee93c4f0548fca0a"

KERNEL_AUTHORITY = 0
EPISTEMIC_LABEL = "computed_not_proved"
AUTONOMOUS_RSI_DEFAULT_ENABLED = False

MAX_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB hard upper bound per Colab upload chunk
DEFAULT_MEMORY_MAX_GIB = 12
DEFAULT_MEMORY_MAX = f"{DEFAULT_MEMORY_MAX_GIB}G"
DEFAULT_MEMORY_SWAP_MAX = "0"
DEFAULT_MAX_EXPR_NODES = 1024
DEFAULT_MAX_HAVE_STEPS_PER_THEOREM = 128
UBIQUITOUS_DOC_FREQ_THRESHOLD = 0.05  # > 5% of all theorems in unified snapshot

ALLOWED_LIBRARIES: frozenset[str] = frozenset({"PhysProof", "TauCeti", "Mathlib"})
TACTIC_META_MODULE_PREFIXES: tuple[str, ...] = ("Mathlib.Tactic", "Mathlib.Meta")
EXCLUDED_MODULE_PREFIXES: tuple[str, ...] = (
    "PhysProof.Validation",
    *TACTIC_META_MODULE_PREFIXES,
)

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

EXPR_NODE_KINDS: frozenset[str] = frozenset(
    {
        "const",
        "app",
        "lam",
        "forallE",
        "letE",
        "bvar",
        "sort",
        "lit",
        "proj",
        "fvar",
        "mvar",
        "truncated",
    }
)

EXPR_EDGE_TYPES: frozenset[str] = frozenset(
    {
        "app_fn",
        "app_arg",
        "forall_dom",
        "forall_body",
        "lam_dom",
        "lam_body",
        "let_type",
        "let_val",
        "let_body",
        "proj_struct",
    }
)

ALLOWED_HAVE_KINDS: frozenset[str] = frozenset({"letE", "app_lam", "letFun"})
ALLOWED_DEF_KINDS: frozenset[str] = frozenset(
    {"def", "abbrev", "structure", "inductive", "class", "opaque"}
)

# Shared anonymizer token contract (aligned 1:1 with teach-2):
# Pure logical connectives preserved verbatim; domain constants (Nat, Int, Real, List, ...)
# anonymized to 1-based 6-digit `C_000001`.. (`C_UNK`); literals to `L_000001`.. (`L_UNK`).
DEFAULT_PRIMITIVE_CONSTANTS: frozenset[str] = frozenset(
    {"Eq", "Iff", "And", "Or", "Not", "True", "False", "Exists", "HEq"}
)

# Exact component-level auto-generated rules (mirrored verbatim in Lean script).
_AUTOGEN_EXACT_COMPONENTS: frozenset[str] = frozenset(
    {
        "recOn",
        "casesOn",
        "brecOn",
        "binductionOn",
        "below",
        "ibelow",
        "noConfusion",
        "noConfusionType",
        "injEq",
        "inj",
        "sizeOf_spec",
        "ctorIdx",
        "splitter",
        "fun_cases",
        "congr_simp",
        "induct",
        "induct_unfolding",
        "mutual_induct",
        "aux",
        "_private",
    }
)

_AUTOGEN_PREFIXES: tuple[str, ...] = (
    "_proof_",
    "_private",
    "_hyg",
    "_aux",
    "_sunfold",
    "_unary",
    "_mutual",
    "_cstage",
    "_boxed",
    "_rarg",
    "_lambda_",
    "_closed_",
    "_unsafe_rec",
    "_simp_",
    "_elided",
    "_match_",
    "_sizeOf_",
    "_flat_ctor",
)

_AUTOGEN_COMPONENT_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"^eq_(?:\d+|def|unfold)$"),
    re.compile(r"^match_\d+$"),
    re.compile(r"^aux_?\d+$"),
)

_MEMORY_MAX_RE = re.compile(r"^(\d+)([KMGTP]?)$", re.IGNORECASE)
_COMMIT_HEX_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------
# Fail-Closed Exceptions
# ---------------------------------------------------------------------------
class TeachExtractError(ValueError):
    """Base error for TEACH-1 extraction and packaging fail-closed guards."""


class AutogenLeakageError(TeachExtractError):
    """Raised if a Lean auto-generated constant leaks into emitted answers."""


class SorryAxLeakageError(TeachExtractError):
    """Raised if a `sorryAx`-tainted theorem or proof answer leaks into dataset."""


class ExcludedModuleError(TeachExtractError):
    """Raised if a disallowed module (e.g. `PhysProof.Validation.*`, `Mathlib.Tactic.*`, `Mathlib.Meta.*`) is supplied."""


class TacticMetaLeakageError(TeachExtractError):
    """Raised if a `Mathlib.Tactic.*` or `Mathlib.Meta.*` premise leaks into emitted training/scoring targets."""


class SnapshotLeakageError(TeachExtractError):
    """Raised if training data references a missing or post-snapshot commit."""


class ProvenanceError(TeachExtractError):
    """Raised if `.olean` build provenance or `lake-manifest.json` lock fails."""


class SplitLeakageError(TeachExtractError):
    """Raised if train and validation splits share any Lean module."""


class T3ContaminationError(TeachExtractError):
    """Raised if G2/G3 additions overlap T3 eval goals, modules, lanes, or hashes."""


class MemoryScopeViolationError(TeachExtractError):
    """Raised if a local Lean extraction invocation lacks a valid MemoryMax scope."""


class ChunkIntegrityError(TeachExtractError):
    """Raised if dataset chunking, manifest validation, or reassembly fails."""


class ExprGraphValidationError(TeachExtractError):
    """Raised if a serialized Lean Expr graph, def record, or have-step is malformed."""


# ---------------------------------------------------------------------------
# Unified Module Allowlist (`PhysProof.Validation.*` & `Mathlib.{Tactic,Meta}.*` excluded)
# ---------------------------------------------------------------------------
def is_tactic_meta_module(module_name: str) -> bool:
    """Return True iff `module_name` is `Mathlib.Tactic`, `Mathlib.Meta`, or any submodule thereof."""
    if not isinstance(module_name, str):
        return False
    m = module_name.strip()
    if not m:
        return False
    return any(m == pref or m.startswith(pref + ".") for pref in TACTIC_META_MODULE_PREFIXES)


def is_tactic_meta_constant(
    name: str,
    *,
    tactic_meta_constants: frozenset[str] | set[str] | None = None,
    const_to_module: Mapping[str, str] | None = None,
) -> bool:
    """Return True iff `name` is a tactic/meta helper defined in `Mathlib.Tactic.*` or `Mathlib.Meta.*`.

    Checks in order:
      1. Explicit `tactic_meta_constants` membership (catches helpers living under non-`Mathlib.Tactic`
         namespaces such as `Nat.*` or `Ring.*` that are defined inside `Mathlib.Tactic.*` `.olean`s),
      2. `const_to_module` lookup against `is_tactic_meta_module`,
      3. Prefix fallback (`Mathlib.Tactic` / `Mathlib.Tactic.*` / `Mathlib.Meta` / `Mathlib.Meta.*`).
    """
    if not isinstance(name, str):
        return False
    s = name.strip()
    if not s:
        return False
    if tactic_meta_constants is not None and s in tactic_meta_constants:
        return True
    if const_to_module is not None:
        mod = const_to_module.get(s, "")
        if mod and is_tactic_meta_module(mod):
            return True
    return any(s == pref or s.startswith(pref + ".") for pref in TACTIC_META_MODULE_PREFIXES)


def assert_no_tactic_meta_leakage(
    answers: Sequence[str],
    *,
    tactic_meta_constants: frozenset[str] | set[str] | None = None,
    const_to_module: Mapping[str, str] | None = None,
    context: str = "theorem_answers",
) -> None:
    """Fail-closed guard: reject any emitted target answer defined in `Mathlib.Tactic.*` or `Mathlib.Meta.*`."""
    leaked_tactic_meta = [
        c
        for c in answers
        if is_tactic_meta_constant(
            c,
            tactic_meta_constants=tactic_meta_constants,
            const_to_module=const_to_module,
        )
    ]
    if leaked_tactic_meta:
        raise TacticMetaLeakageError(
            f"Mathlib.Tactic/Mathlib.Meta premise leakage in {context}: {leaked_tactic_meta[:8]}"
        )


def is_module_allowed(module_name: str) -> bool:
    """Return True iff `module_name` is permitted by the unified Round-8 TEACH allowlist.

    Excludes `PhysProof.Validation*`, `Mathlib.Tactic*`, and `Mathlib.Meta*` everywhere,
    while keeping `PhysProof.ThirdParty.*`, other `PhysProof.*`, `TauCeti.*`, and non-tactic/meta
    `Mathlib.*` included consistently across TEACH-1/2/3/5.
    """
    if not isinstance(module_name, str):
        return False
    m = module_name.strip()
    if not m:
        return False
    for pref in EXCLUDED_MODULE_PREFIXES:
        if m == pref or m.startswith(pref + "."):
            return False
    head = m.split(".", 1)[0]
    return head in ALLOWED_LIBRARIES


def assert_module_allowed(module_name: str, *, context: str = "module") -> None:
    """Fail-closed guard enforcing the unified TEACH module allowlist."""
    if not is_module_allowed(module_name):
        raise ExcludedModuleError(
            f"{context}: module {module_name!r} is excluded by unified TEACH allowlist "
            f"(excluded prefixes: {list(EXCLUDED_MODULE_PREFIXES)}; allowed roots: {sorted(ALLOWED_LIBRARIES)})"
        )


# ---------------------------------------------------------------------------
# Auto-Generated Constant Detection, `sorryAx` Guard & Look-Through Reference
# ---------------------------------------------------------------------------
def is_auto_generated_constant(name: str) -> bool:
    """Return True iff `name` is a Lean auto-generated or private auxiliary constant.

    Uses component-level matching so genuine mathematical theorems such as
    `Nat.eq_zero_of_le_zero` or `casimirLamoreauxTest_consistent` are NOT
    dropped, while `._proof_1`, `.eq_1`, `.eq_def`, `.match_1`, `.recOn`,
    `.casesOn`, `.brecOn`, `.noConfusion`, `.below`, `_private.*`, `.mk.injEq`,
    and compiler `.aux` / `._auxLemma` constants are always caught.
    """
    if not isinstance(name, str):
        return True
    s = name.strip()
    if not s:
        return True
    parts = s.split(".")
    for comp in parts:
        if not comp:
            return True
        if comp in _AUTOGEN_EXACT_COMPONENTS:
            return True
        if any(comp.startswith(pref) for pref in _AUTOGEN_PREFIXES):
            return True
        if any(rx.match(comp) for rx in _AUTOGEN_COMPONENT_RES):
            return True
    return False


def is_camel_case_inst_name(name: str) -> bool:
    """Return True iff the last component is Lean's camelCase `inst<Upper>...` convention.

    Explicitly requires an uppercase character immediately after `inst` so physics
    terms like `instanton_action_pos` or `instability_growth_rate` are NEVER matched.
    """
    if not isinstance(name, str) or not name.strip():
        return False
    lc = name.strip().rsplit(".", 1)[-1]
    return lc.startswith("inst") and len(lc) > 4 and lc[4].isupper()


def is_typeclass_instance_decl(
    name: str,
    decl_kind: str,
    instance_names: frozenset[str] | set[str],
) -> bool:
    """Pure-Python reference matching Lean's V2-M1 instance filter.

    - For theorems (`decl_kind == "thm"`): True ONLY if `name in instance_names`
      (preserves `instanton_*`, `instability_*`, and real theorems concluding
      `Finite`/`Nontrivial`/`IsProbabilityMeasure`).
    - For definitions (`decl_kind in {"defn", "defn_prop", "axiom"}`): True iff
      `name in instance_names` or `is_camel_case_inst_name(name)`.
    """
    if name in instance_names:
        return True
    if decl_kind == "thm":
        return False
    return is_camel_case_inst_name(name)


def assert_no_autogen_leakage(
    answers: Sequence[str],
    *,
    context: str = "theorem_answers",
) -> None:
    """Fail-closed guard: reject any emitted target answer that is auto-generated."""
    leaked = [c for c in answers if is_auto_generated_constant(c)]
    if leaked:
        raise AutogenLeakageError(
            f"Auto-generated constant leakage in {context}: {leaked[:8]}"
        )


def assert_no_sorry_ax(
    answers: Sequence[str],
    *,
    uses_sorry_ax: bool = False,
    context: str = "theorem_record",
) -> None:
    """Fail-closed guard: reject any record or answer list tainted by `sorryAx`."""
    has_sorry = bool(uses_sorry_ax) or any(
        c == "sorryAx" or c.endswith(".sorryAx") for c in answers
    )
    if has_sorry:
        raise SorryAxLeakageError(
            f"sorryAx leakage rejected in {context} (sorried theorems are excluded from TEACH training/T1)"
        )


def resolve_premises_with_lookthrough(
    direct_refs: Sequence[str],
    aux_used_map: Mapping[str, Sequence[str]],
    *,
    self_name: str = "",
    allowed_non_auto: frozenset[str] | set[str] | None = None,
    max_steps: int = 4096,
) -> tuple[list[str], list[str]]:
    """Pure-Python reference look-through resolver matching the Lean extractor.

    Recursively expands any auto-generated constant via `aux_used_map` (with
    cycle detection and bounded step budget), rejects `sorryAx` contamination,
    and never emits auto-generated constants as target answers.

    Returns `(resolved_sorted_answers, looked_through_sorted_autogen)`.
    """
    queue: list[str] = list(direct_refs)
    visited: set[str] = set()
    resolved: set[str] = set()
    looked_through: set[str] = set()
    steps = 0

    while queue and steps < max_steps:
        const = queue.pop()
        if not const or const == self_name or const in visited:
            continue
        if const == "sorryAx" or const.endswith(".sorryAx"):
            raise SorryAxLeakageError(
                f"sorryAx reached via look-through in {self_name or 'anon'}"
            )
        visited.add(const)
        steps += 1
        if is_auto_generated_constant(const):
            looked_through.add(const)
            for dep in aux_used_map.get(const, ()):
                if dep and dep not in visited:
                    queue.append(dep)
        else:
            if allowed_non_auto is None or const in allowed_non_auto:
                resolved.add(const)

    out_answers = sorted(resolved)
    assert_no_autogen_leakage(out_answers, context=f"lookthrough({self_name or 'anon'})")
    assert_no_sorry_ax(out_answers, context=f"lookthrough({self_name or 'anon'})")
    return out_answers, sorted(looked_through)


# ---------------------------------------------------------------------------
# Fixed Unified Multi-Library Ubiquitous-Lemma & Tactic/Meta Filter
# ---------------------------------------------------------------------------
def build_tactic_meta_constant_set(
    *,
    theorem_records: Sequence[Mapping[str, Any]] = (),
    def_records: Sequence[Mapping[str, Any]] = (),
    extra_constants: Iterable[str] = (),
    const_to_module: Mapping[str, str] | None = None,
    olean_dump_path: Path | None = None,
) -> tuple[tuple[str, ...], str]:
    """Build deterministic sorted `tactic_meta_constants` + SHA-256 across all sources.

    Collects every constant defined in a `Mathlib.Tactic*` or `Mathlib.Meta*` module
    from:
      1. `theorem_records` and `def_records` (`name -> module` map),
      2. optional `const_to_module` mapping,
      3. optional `extra_constants` (e.g. from Lean `.olean` scans),
      4. optional `olean_dump_path` JSON or JSONL emitted by `--dump-tactic-meta-constants`.
    """
    found: set[str] = set()
    for rec in (*theorem_records, *def_records):
        name = str(rec.get("name", "")).strip()
        mod = str(rec.get("module", "")).strip()
        if name and is_tactic_meta_module(mod):
            found.add(name)
    if const_to_module is not None:
        for name, mod in const_to_module.items():
            clean = str(name).strip()
            if clean and is_tactic_meta_module(str(mod)):
                found.add(clean)
    for c in extra_constants:
        clean = str(c).strip()
        if clean:
            found.add(clean)
    if olean_dump_path is not None:
        if not olean_dump_path.is_file():
            raise TeachExtractError(f"tactic/meta constants file not found: {olean_dump_path.name}")
        text = olean_dump_path.read_text(encoding="utf-8").strip()
        if text:
            parsed_single: Any = None
            if text.startswith("{"):
                try:
                    parsed_single = json.loads(text)
                except json.JSONDecodeError:
                    parsed_single = None
            if isinstance(parsed_single, Mapping):
                for c in parsed_single.get("tactic_meta_constants", ()):
                    if isinstance(c, str) and c.strip():
                        found.add(c.strip())
                c2m = parsed_single.get("const_to_module")
                if isinstance(c2m, Mapping):
                    for name, mod in c2m.items():
                        clean = str(name).strip()
                        if clean and is_tactic_meta_module(str(mod)):
                            found.add(clean)
                if "name" in parsed_single and is_tactic_meta_module(str(parsed_single.get("module", ""))):
                    found.add(str(parsed_single["name"]).strip())
            else:
                for ln in text.splitlines():
                    s = ln.strip()
                    if not s:
                        continue
                    if s.startswith("{"):
                        obj = json.loads(s)
                        nm = str(obj.get("name", "")).strip()
                        md = str(obj.get("module", "")).strip()
                        if nm and (not md or is_tactic_meta_module(md)):
                            found.add(nm)
                    else:
                        found.add(s)

    sorted_consts = tuple(sorted(found))
    canonical = json.dumps(list(sorted_consts), separators=(",", ":")).encode("utf-8")
    return sorted_consts, sha256_bytes(canonical)


@dataclass(frozen=True)
class UbiquitousFilterSpec:
    core_primitives: tuple[str, ...]
    doc_freq_threshold: float
    total_theorems: int
    min_theorems_for_freq_filter: int
    freq_filter_applied: bool
    libraries_included: tuple[str, ...]
    freq_dropped: tuple[str, ...]
    dropped_all: tuple[str, ...]
    top_doc_freqs: tuple[tuple[str, int], ...]
    tactic_meta_module_prefixes: tuple[str, ...] = TACTIC_META_MODULE_PREFIXES
    tactic_meta_constants: tuple[str, ...] = ()
    tactic_meta_constants_sha256: str = hashlib.sha256(b"[]").hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": UBIQUITOUS_FILTER_SCHEMA,
            "core_primitives": list(self.core_primitives),
            "core_primitives_count": len(self.core_primitives),
            "doc_freq_threshold": self.doc_freq_threshold,
            "total_theorems": self.total_theorems,
            "min_theorems_for_freq_filter": self.min_theorems_for_freq_filter,
            "freq_filter_applied": self.freq_filter_applied,
            "libraries_included": list(self.libraries_included),
            "freq_dropped": list(self.freq_dropped),
            "freq_dropped_count": len(self.freq_dropped),
            "tactic_meta_module_prefixes": list(self.tactic_meta_module_prefixes),
            "tactic_meta_constants": list(self.tactic_meta_constants),
            "tactic_meta_constants_count": len(self.tactic_meta_constants),
            "tactic_meta_constants_sha256": self.tactic_meta_constants_sha256,
            "total_dropped_count": len(self.dropped_all),
            "dropped_all": list(self.dropped_all),
            "top_doc_freqs": [{"name": n, "doc_freq": c} for n, c in self.top_doc_freqs],
        }

    def canonical_sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return sha256_bytes(payload)


def compute_ubiquitous_filter(
    theorem_records: Sequence[Mapping[str, Any]],
    *,
    def_records: Sequence[Mapping[str, Any]] = (),
    tactic_meta_constants: Iterable[str] = (),
    const_to_module: Mapping[str, str] | None = None,
    olean_dump_path: Path | None = None,
    doc_freq_threshold: float = UBIQUITOUS_DOC_FREQ_THRESHOLD,
    min_theorems_for_freq_filter: int = 1,
) -> UbiquitousFilterSpec:
    """Compute the deterministic ubiquitous-lemma + tactic/meta filter ONCE over a unified snapshot.

    Drops:
      1. Every constant in `CORE_UBIQUITOUS_PRIMITIVES`,
      2. Every constant appearing in strictly `> doc_freq_threshold` (default `> 5%`)
         of all theorems in `theorem_records` (across all included libraries:
         `PhysProof + TauCeti + Mathlib`) when
         `len(theorem_records) >= min_theorems_for_freq_filter`, AND
      3. Every constant defined in `Mathlib.Tactic.*` or `Mathlib.Meta.*` (via
         `tactic_meta_constants`, `const_to_module`, `.olean` scan dump, or prefix fallback).
    """
    if not (0.0 < doc_freq_threshold <= 1.0):
        raise TeachExtractError(
            f"doc_freq_threshold must be in (0, 1], got {doc_freq_threshold!r}"
        )
    base_tm, _ = build_tactic_meta_constant_set(
        theorem_records=theorem_records,
        def_records=def_records,
        extra_constants=tactic_meta_constants,
        const_to_module=const_to_module,
        olean_dump_path=olean_dump_path,
    )
    tm_set: set[str] = set(base_tm)

    total = len(theorem_records)
    counts: Counter[str] = Counter()
    libs: set[str] = set()
    for rec in theorem_records:
        raw_used = rec.get("used_theorems_raw", rec.get("used_theorems", ()))
        name = str(rec.get("name", "unknown"))
        assert_no_autogen_leakage(raw_used, context=f"ubiquitous_scan:{name}")
        assert_no_sorry_ax(
            raw_used,
            uses_sorry_ax=bool(rec.get("uses_sorry_ax", False)),
            context=f"ubiquitous_scan:{name}",
        )
        lib = rec.get("library") or classify_module_library(str(rec.get("module", "")))
        if lib:
            libs.add(str(lib))
        for c in set(raw_used):
            if is_tactic_meta_constant(c, tactic_meta_constants=tm_set, const_to_module=const_to_module):
                tm_set.add(c)
                continue
            if c not in CORE_UBIQUITOUS_PRIMITIVES:
                counts[c] += 1

    freq_applied = total >= min_theorems_for_freq_filter and total > 0
    if freq_applied:
        freq_dropped = sorted(
            c for c, cnt in counts.items() if (cnt / total) > doc_freq_threshold
        )
    else:
        freq_dropped = []

    tm_sorted = tuple(sorted(tm_set))
    tm_sha = sha256_bytes(json.dumps(list(tm_sorted), separators=(",", ":")).encode("utf-8"))
    dropped_all = sorted(CORE_UBIQUITOUS_PRIMITIVES | set(freq_dropped) | tm_set)
    top_df = tuple(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:25])
    return UbiquitousFilterSpec(
        core_primitives=tuple(sorted(CORE_UBIQUITOUS_PRIMITIVES)),
        doc_freq_threshold=doc_freq_threshold,
        total_theorems=total,
        min_theorems_for_freq_filter=min_theorems_for_freq_filter,
        freq_filter_applied=freq_applied,
        libraries_included=tuple(sorted(libs)),
        freq_dropped=tuple(freq_dropped),
        dropped_all=tuple(dropped_all),
        top_doc_freqs=top_df,
        tactic_meta_module_prefixes=TACTIC_META_MODULE_PREFIXES,
        tactic_meta_constants=tm_sorted,
        tactic_meta_constants_sha256=tm_sha,
    )


def save_ubiquitous_filter(spec: UbiquitousFilterSpec, out_path: Path) -> str:
    """Write canonical `ubiquitous_filter.json` and return its exact SHA-256."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(spec.to_dict(), sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    out_path.write_bytes(raw)
    return sha256_bytes(raw)


def load_ubiquitous_filter(path: Path, *, expected_sha256: str | None = None) -> tuple[dict[str, Any], str]:
    """Load and verify a frozen `ubiquitous_filter.json` file."""
    if not path.is_file():
        raise TeachExtractError(f"ubiquitous filter file not found: {path.name}")
    raw = path.read_bytes()
    actual_sha = sha256_bytes(raw)
    if expected_sha256 is not None and actual_sha != expected_sha256.lower():
        raise TeachExtractError(
            f"ubiquitous_filter.json SHA-256 mismatch ({actual_sha} != {expected_sha256})"
        )
    data = json.loads(raw.decode("utf-8"))
    if data.get("schema") != UBIQUITOUS_FILTER_SCHEMA:
        raise TeachExtractError(f"unexpected ubiquitous filter schema: {data.get('schema')!r}")
    core = set(data.get("core_primitives", ()))
    if not CORE_UBIQUITOUS_PRIMITIVES.issubset(core):
        raise TeachExtractError("loaded ubiquitous filter missing core primitives")
    if "tactic_meta_constants" in data:
        tm_list = data.get("tactic_meta_constants")
        if not isinstance(tm_list, list) or not all(isinstance(x, str) for x in tm_list):
            raise TeachExtractError("loaded ubiquitous filter has malformed tactic_meta_constants")
        expected_tm_sha = sha256_bytes(json.dumps(sorted(set(tm_list)), separators=(",", ":")).encode("utf-8"))
        recorded_tm_sha = str(data.get("tactic_meta_constants_sha256", ""))
        if recorded_tm_sha != expected_tm_sha:
            raise TeachExtractError(
                f"ubiquitous_filter tactic_meta_constants_sha256 mismatch ({recorded_tm_sha} != {expected_tm_sha})"
            )
    return data, actual_sha


def apply_ubiquitous_filter(
    answers: Sequence[str],
    dropped_set: frozenset[str] | set[str],
    *,
    tactic_meta_constants: frozenset[str] | set[str] | None = None,
    const_to_module: Mapping[str, str] | None = None,
    context: str = "filtered_answers",
) -> list[str]:
    """Filter ubiquitous + Mathlib.Tactic/Meta lemmas and enforce zero leakage."""
    assert_no_autogen_leakage(answers, context=context)
    assert_no_sorry_ax(answers, context=context)
    out = sorted(
        {
            c
            for c in answers
            if c not in dropped_set
            and not is_tactic_meta_constant(
                c,
                tactic_meta_constants=tactic_meta_constants,
                const_to_module=const_to_module,
            )
        }
    )
    assert_no_tactic_meta_leakage(
        out,
        tactic_meta_constants=tactic_meta_constants,
        const_to_module=const_to_module,
        context=context,
    )
    return out


# ---------------------------------------------------------------------------
# Structured Lean `Expr` Graph, Global Bijective Anonymization, Defs & Haves
# ---------------------------------------------------------------------------
def extract_constants_from_expr_graph(graph: Mapping[str, Any]) -> list[str]:
    """Deterministically collect all sorted unique constant names in an `Expr` graph."""
    validate_expr_graph(graph, context="extract_constants")
    found: set[str] = set()
    for node in graph["nodes"]:
        kind = node["kind"]
        if kind == "const":
            found.add(str(node["name"]))
        elif kind == "proj":
            found.add(str(node["type_name"]))
    return sorted(found)


def compute_normalized_type_graph_hash(graph: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 hash over canonicalized `type_graph` JSON."""
    validate_expr_graph(graph, context="type_graph_hash")
    canonical = json.dumps(
        {
            "root": graph["root"],
            "node_count": graph["node_count"],
            "edge_count": graph["edge_count"],
            "truncated": bool(graph.get("truncated", False)),
            "nodes": graph["nodes"],
            "edges": graph["edges"],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256_bytes(canonical)


def validate_expr_graph(graph: Mapping[str, Any], *, context: str = "expr_graph") -> None:
    """Validate deterministic typed-edge Lean `Expr` graph structure."""
    if not isinstance(graph, Mapping):
        raise ExprGraphValidationError(f"{context}: graph must be a mapping")
    nodes = graph.get("nodes")
    edges = graph.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise ExprGraphValidationError(f"{context}: nodes and edges must be lists")
    if len(nodes) == 0:
        raise ExprGraphValidationError(f"{context}: graph must contain at least 1 node")
    if graph.get("node_count") != len(nodes):
        raise ExprGraphValidationError(
            f"{context}: node_count mismatch ({graph.get('node_count')} != {len(nodes)})"
        )
    if graph.get("edge_count") != len(edges):
        raise ExprGraphValidationError(
            f"{context}: edge_count mismatch ({graph.get('edge_count')} != {len(edges)})"
        )
    if graph.get("root") != 0:
        raise ExprGraphValidationError(f"{context}: root must be 0, got {graph.get('root')!r}")

    n = len(nodes)
    for expected_id, node in enumerate(nodes):
        if not isinstance(node, Mapping):
            raise ExprGraphValidationError(f"{context}: node {expected_id} is not a mapping")
        if node.get("id") != expected_id:
            raise ExprGraphValidationError(
                f"{context}: non-contiguous node id {node.get('id')!r} at index {expected_id}"
            )
        kind = node.get("kind")
        if kind not in EXPR_NODE_KINDS:
            raise ExprGraphValidationError(f"{context}: unsupported node kind {kind!r}")
        if kind == "const":
            cname = node.get("name")
            if not isinstance(cname, str) or not cname.strip():
                raise ExprGraphValidationError(f"{context}: const node {expected_id} missing name")
        elif kind == "bvar":
            idx = node.get("idx")
            if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
                raise ExprGraphValidationError(f"{context}: bvar node {expected_id} invalid idx {idx!r}")
        elif kind == "proj":
            tname = node.get("type_name")
            pidx = node.get("idx")
            if not isinstance(tname, str) or not tname.strip():
                raise ExprGraphValidationError(f"{context}: proj node {expected_id} missing type_name")
            if isinstance(pidx, bool) or not isinstance(pidx, int) or pidx < 0:
                raise ExprGraphValidationError(f"{context}: proj node {expected_id} invalid idx {pidx!r}")

    for eidx, edge in enumerate(edges):
        if not isinstance(edge, (list, tuple)) or len(edge) != 3:
            raise ExprGraphValidationError(f"{context}: edge {eidx} must be [src, dst, edge_type]")
        src, dst, etype = edge
        if (
            isinstance(src, bool)
            or isinstance(dst, bool)
            or not isinstance(src, int)
            or not isinstance(dst, int)
            or not (0 <= src < n and 0 <= dst < n)
        ):
            raise ExprGraphValidationError(
                f"{context}: edge {eidx} has out-of-range node indices ({src!r}, {dst!r}) for n={n}"
            )
        if etype not in EXPR_EDGE_TYPES:
            raise ExprGraphValidationError(f"{context}: edge {eidx} unsupported edge type {etype!r}")


def build_global_anonymization_map(
    graphs: Sequence[Mapping[str, Any]],
    *,
    seed: int = 20270101,
    preserve_primitives: frozenset[str] = DEFAULT_PRIMITIVE_CONSTANTS,
) -> tuple[dict[str, str], dict[str, str]]:
    """Build deterministic shuffled global bijective maps `(const_map, lit_map)` across a corpus.

    Shared contract aligned with `teach-2`:
      - Pure logical connectives in `preserve_primitives` (`DEFAULT_PRIMITIVE_CONSTANTS`)
        are preserved verbatim; all domain constants (`Nat`, `Int`, `Real`, `List`, ...)
        are anonymized.
      - Constant tokens are 1-based 6-digit `C_000001`, `C_000002`, ... (unknown `C_UNK`).
      - Literal tokens (nat & string) are 1-based 6-digit `L_000001`, ... (unknown `L_UNK`).
    """
    consts: set[str] = set()
    lits: set[str] = set()
    for g in graphs:
        validate_expr_graph(g, context="build_global_anonymization_map")
        for node in g["nodes"]:
            k = node["kind"]
            if k == "const":
                cname = str(node["name"])
                if cname not in preserve_primitives:
                    consts.add(cname)
            elif k == "proj":
                tname = str(node["type_name"])
                if tname not in preserve_primitives:
                    consts.add(tname)
            elif k == "fvar" and "name" in node:
                fname = str(node["name"])
                if fname not in preserve_primitives:
                    consts.add(fname)
            elif k == "lit":
                lits.add(f"{node.get('lit_kind', 'unk')}:{node.get('value', '')}")

    rng = random.Random(seed)
    c_list = sorted(consts)
    l_list = sorted(lits)
    rng.shuffle(c_list)
    rng.shuffle(l_list)
    const_map = {raw: f"C_{i:06d}" for i, raw in enumerate(c_list, start=1)}
    lit_map = {raw: f"L_{i:06d}" for i, raw in enumerate(l_list, start=1)}
    return const_map, lit_map


def anonymize_expr_graph(
    graph: Mapping[str, Any],
    *,
    const_map: dict[str, str] | None = None,
    lit_map: dict[str, str] | None = None,
    allow_extend: bool = True,
    preserve_primitives: frozenset[str] = DEFAULT_PRIMITIVE_CONSTANTS,
) -> dict[str, Any]:
    """Strip domain constant, projection-type, fvar, literal, and binder identifiers.

    Shared contract aligned with `teach-2`:
      - Pure logical connectives in `preserve_primitives` (`DEFAULT_PRIMITIVE_CONSTANTS`)
        are preserved verbatim; domain constants (`Nat`, `Int`, `Real`, `List`, ...)
        map to 1-based 6-digit `C_000001`.. (`C_UNK` when `allow_extend=False`).
      - Numeric and string literals map to 1-based 6-digit `L_000001`.. (`L_UNK`).
    """
    validate_expr_graph(graph, context="anonymize_expr_graph")
    cmap: dict[str, str] = const_map if const_map is not None else {}
    lmap: dict[str, str] = lit_map if lit_map is not None else {}

    def anon_const(raw: str) -> str:
        if raw in preserve_primitives:
            return raw
        if raw in cmap:
            return cmap[raw]
        if not allow_extend:
            return "C_UNK"
        tok = f"C_{len(cmap) + 1:06d}"
        cmap[raw] = tok
        return tok

    def anon_lit(lit_kind: str, raw_val: str) -> str:
        key = f"{lit_kind}:{raw_val}"
        if key in lmap:
            return lmap[key]
        if not allow_extend:
            return "L_UNK"
        tok = f"L_{len(lmap) + 1:06d}"
        lmap[key] = tok
        return tok

    new_nodes: list[dict[str, Any]] = []
    for node in graph["nodes"]:
        copy = dict(node)
        copy.pop("binder_name", None)
        kind = copy["kind"]
        if kind == "const":
            copy["name"] = anon_const(str(copy["name"]))
        elif kind == "proj":
            copy["type_name"] = anon_const(str(copy["type_name"]))
        elif kind == "fvar" and "name" in copy:
            copy["name"] = anon_const(str(copy["name"]))
        elif kind == "lit":
            copy["value"] = anon_lit(str(copy.get("lit_kind", "unk")), str(copy.get("value", "")))
        new_nodes.append(copy)

    return {
        "root": graph["root"],
        "node_count": graph["node_count"],
        "edge_count": graph["edge_count"],
        "truncated": bool(graph.get("truncated", False)),
        "names_hidden": True,
        "nodes": new_nodes,
        "edges": [list(e) for e in graph["edges"]],
    }


def validate_def_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and canonicalize a non-`Prop` definition/type signature record (`defs.jsonl`)."""
    if not isinstance(rec, Mapping):
        raise ExprGraphValidationError("def record must be a mapping")
    name = rec.get("name")
    mod = rec.get("module")
    kind = rec.get("kind")
    stmt = rec.get("statement")
    if not isinstance(name, str) or not name.strip():
        raise ExprGraphValidationError("def record missing name")
    if is_auto_generated_constant(name):
        raise AutogenLeakageError(f"auto-generated def leaked into defs.jsonl: {name!r}")
    if not isinstance(mod, str) or not mod.strip():
        raise ExprGraphValidationError("def record missing module")
    assert_module_allowed(mod, context=f"def:{name}")
    if kind not in ALLOWED_DEF_KINDS:
        raise ExprGraphValidationError(f"def {name} invalid kind={kind!r}")
    if not isinstance(stmt, str) or not stmt.strip():
        raise ExprGraphValidationError(f"def {name} missing statement")
    consts = rec.get("constants")
    rhs = rec.get("rhs_constants")
    if not isinstance(consts, list) or not all(isinstance(x, str) for x in consts):
        raise ExprGraphValidationError(f"def {name} constants must be list[str]")
    if not isinstance(rhs, list) or not all(isinstance(x, str) for x in rhs):
        raise ExprGraphValidationError(f"def {name} rhs_constants must be list[str]")
    out = dict(rec)
    out.pop("record_type", None)
    decl_idx = rec.get("decl_index", 0)
    if isinstance(decl_idx, bool) or not isinstance(decl_idx, int) or decl_idx < 0:
        raise ExprGraphValidationError(f"def {name} invalid decl_index={decl_idx!r}")
    out["decl_index"] = decl_idx
    out["library"] = rec.get("library") or classify_module_library(mod)
    out["constants"] = sorted(set(consts))
    out["rhs_constants"] = sorted(set(rhs))
    return out


def validate_have_step(
    step: Mapping[str, Any],
    *,
    dropped_ubiquitous: frozenset[str] | set[str] | None = None,
    tactic_meta_constants: frozenset[str] | set[str] | None = None,
    const_to_module: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Validate and canonicalize an extracted intermediate `have` step record."""
    if not isinstance(step, Mapping):
        raise ExprGraphValidationError("have_step must be a mapping")
    parent = step.get("parent_theorem")
    mod = step.get("module")
    step_idx = step.get("step_index")
    have_kind = step.get("have_kind")
    if not isinstance(parent, str) or not parent.strip():
        raise ExprGraphValidationError("have_step missing parent_theorem")
    if not isinstance(mod, str) or not mod.strip():
        raise ExprGraphValidationError("have_step missing module")
    assert_module_allowed(mod, context=f"have_step:{parent}")
    if isinstance(step_idx, bool) or not isinstance(step_idx, int) or step_idx < 0:
        raise ExprGraphValidationError(f"have_step invalid step_index={step_idx!r}")
    if have_kind not in ALLOWED_HAVE_KINDS:
        raise ExprGraphValidationError(f"have_step invalid have_kind={have_kind!r}")

    ctx_count = step.get("local_ctx_binders_count", 0)
    if isinstance(ctx_count, bool) or not isinstance(ctx_count, int) or ctx_count < 0:
        raise ExprGraphValidationError(f"have_step invalid local_ctx_binders_count={ctx_count!r}")
    if "parent_decl_index" in step and step["parent_decl_index"] is not None:
        pdi = step["parent_decl_index"]
        if isinstance(pdi, bool) or not isinstance(pdi, int) or pdi < 0:
            raise ExprGraphValidationError(f"have_step invalid parent_decl_index={pdi!r}")

    hyps = step.get("local_hyps_exprs")
    if not isinstance(hyps, list):
        raise ExprGraphValidationError("have_step local_hyps_exprs must be a list")
    for idx, hyp in enumerate(hyps):
        if not isinstance(hyp, Mapping):
            raise ExprGraphValidationError(f"have_step hyp[{idx}] must be a mapping")
        bvar_idx = hyp.get("bvar_index")
        if isinstance(bvar_idx, bool) or not isinstance(bvar_idx, int) or bvar_idx < 0:
            raise ExprGraphValidationError(f"have_step hyp[{idx}] invalid bvar_index={bvar_idx!r}")
        validate_expr_graph(hyp.get("type_graph"), context=f"have_step:{parent}[{step_idx}].hyp[{idx}]")

    goal_graph = step.get("have_goal_type_expr")
    validate_expr_graph(goal_graph, context=f"have_step:{parent}[{step_idx}].goal")

    raw_used = step.get("used_theorems_in_have_proof")
    if not isinstance(raw_used, list) or not all(isinstance(x, str) for x in raw_used):
        raise ExprGraphValidationError("have_step used_theorems_in_have_proof must be a list[str]")
    assert_no_autogen_leakage(raw_used, context=f"have_step:{parent}[{step_idx}]")
    assert_no_sorry_ax(
        raw_used,
        uses_sorry_ax=bool(step.get("uses_sorry_ax", False)),
        context=f"have_step:{parent}[{step_idx}]",
    )

    used_filtered = (
        apply_ubiquitous_filter(
            raw_used,
            dropped_ubiquitous,
            tactic_meta_constants=tactic_meta_constants,
            const_to_module=const_to_module,
            context=f"have_step:{parent}[{step_idx}]",
        )
        if dropped_ubiquitous is not None
        else sorted(set(raw_used))
    )

    out = dict(step)
    out["library"] = step.get("library") or classify_module_library(mod)
    out["constants"] = sorted(set(step.get("constants") or extract_constants_from_expr_graph(goal_graph)))
    out["used_theorems_in_have_proof"] = used_filtered
    return out


# ---------------------------------------------------------------------------
# Fail-Closed Disjointness Guards (C1 & M3)
# ---------------------------------------------------------------------------
def assert_disjoint_modules(
    train_records: Sequence[Mapping[str, Any]],
    val_records: Sequence[Mapping[str, Any]],
    *,
    context: str = "train_val_split",
) -> None:
    """Fail-closed guard: enforce module-grouped splits so sibling theorems & haves never cross."""
    train_mods = {str(r.get("module", "")).strip() for r in train_records if r.get("module")}
    val_mods = {str(r.get("module", "")).strip() for r in val_records if r.get("module")}
    overlap = sorted(train_mods & val_mods)
    if overlap:
        raise SplitLeakageError(
            f"{context}: train/val split leaks {len(overlap)} shared module(s): {overlap[:8]}"
        )


def assert_disjoint_from_t3_eval(
    extra_records: Sequence[Mapping[str, Any]],
    t3_eval_manifest: Mapping[str, Any],
    *,
    context: str = "g2_g3_extra_records",
) -> None:
    """Fail-closed guard: block any G2/G3 record overlapping T3 eval goals, modules, lanes, or hashes."""
    eval_goals = {str(x).strip() for x in t3_eval_manifest.get("goal_names", ()) if str(x).strip()}
    eval_modules = {str(x).strip() for x in t3_eval_manifest.get("modules", ()) if str(x).strip()}
    eval_lanes = {str(x).strip().lower() for x in t3_eval_manifest.get("donating_lanes", ()) if str(x).strip()}
    eval_hashes = {str(x).strip().lower() for x in t3_eval_manifest.get("type_graph_hashes", ()) if str(x).strip()}

    violations: list[str] = []
    for idx, rec in enumerate(extra_records):
        rname = str(rec.get("name") or rec.get("parent_theorem") or f"rec_{idx}").strip()
        rmod = str(rec.get("module", "")).strip()
        rlane = str(rec.get("source_lane") or rec.get("lane") or "").strip().lower()

        if rname in eval_goals:
            violations.append(f"goal_name:{rname}")
        if rmod and rmod in eval_modules:
            violations.append(f"module:{rmod} ({rname})")
        if rlane and rlane in eval_lanes:
            violations.append(f"donating_lane:{rlane} ({rname})")

        rhash = str(rec.get("type_graph_sha256", "")).strip().lower()
        if not rhash:
            graph = rec.get("type_graph") or rec.get("have_goal_type_expr")
            if isinstance(graph, Mapping) and graph.get("nodes"):
                rhash = compute_normalized_type_graph_hash(graph)
        if rhash and rhash in eval_hashes:
            violations.append(f"type_graph_hash:{rhash[:16]} ({rname})")

    if violations:
        raise T3ContaminationError(
            f"{context}: T3 contamination detected ({len(violations)} overlap(s)): {violations[:8]}"
        )


# ---------------------------------------------------------------------------
# Snapshot & `.olean` Provenance Guards (C6)
# ---------------------------------------------------------------------------
def validate_snapshot_commit(
    commit_hash: str,
    *,
    expected_snapshot: str = SNAPSHOT_COMMIT,
    commit_unix_ts: int | None = None,
    physproof_repo: Path | None = None,
) -> str:
    """Fail-closed guard: reject missing, mismatched, or post-snapshot commits."""
    if not isinstance(commit_hash, str):
        raise SnapshotLeakageError("snapshot commit must be a 40-char lowercase hex string")
    cleaned = commit_hash.strip().lower()
    if not _COMMIT_HEX_RE.match(cleaned):
        raise SnapshotLeakageError(f"invalid git commit hash format: {commit_hash!r}")
    if commit_unix_ts is not None:
        if isinstance(commit_unix_ts, bool) or not isinstance(commit_unix_ts, int):
            raise SnapshotLeakageError(f"invalid commit_unix_ts: {commit_unix_ts!r}")
        if commit_unix_ts > SNAPSHOT_COMMIT_UNIX_TS:
            raise SnapshotLeakageError(
                f"post-snapshot commit timestamp {commit_unix_ts} > cut {SNAPSHOT_COMMIT_UNIX_TS} "
                f"({SNAPSHOT_COMMIT_ISO})"
            )
    if cleaned != expected_snapshot.lower():
        raise SnapshotLeakageError(
            f"commit {cleaned} does not match pinned TEACH snapshot {expected_snapshot}"
        )
    if physproof_repo is not None:
        proc = subprocess.run(
            ["git", "-C", str(physproof_repo), "merge-base", "--is-ancestor", cleaned, expected_snapshot],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise SnapshotLeakageError(
                f"git ancestry check failed for {cleaned} <= {expected_snapshot}: {proc.stderr.strip()}"
            )
    return cleaned


def verify_olean_provenance(
    physproof_repo: Path,
    base_lake_dir: Path,
    *,
    expected_commit: str = SNAPSHOT_COMMIT,
    expected_lake_manifest_sha256: str = SNAPSHOT_LAKE_MANIFEST_SHA256,
    sample_modules: Sequence[str] = (),
    require_olean_not_older_than_source: bool = False,
) -> dict[str, Any]:
    """Fail-closed `.olean` build provenance audit locking PhysProof + TauCeti + Mathlib.

    Verifies:
      1. `physproof_repo` contains `expected_commit` (`1ab3fce0f79c294402562f657bef16579d23e6bf`)
         and `HEAD` equals `expected_commit` (or `git show <expected_commit>:lake-manifest.json`
         matches `lake-manifest.json` on disk).
      2. `lake-manifest.json` SHA-256 matches `expected_lake_manifest_sha256`
         (pinning `TauCeti` and `mathlib` exact git revisions).
      3. Prebuilt `.olean` directories exist under `base_lake_dir` with non-zero `.olean`s,
         and records mtime bounds + any stale-vs-source modules (raising `ProvenanceError`
         if `require_olean_not_older_than_source=True` and any checked `.olean` is stale or missing).
    """
    physproof_repo = physproof_repo.resolve()
    base_lake_dir = base_lake_dir.resolve()
    if not physproof_repo.is_dir():
        raise ProvenanceError("physproof_repo directory does not exist")
    if not base_lake_dir.is_dir():
        raise ProvenanceError("base_lake_dir directory does not exist")

    head_proc = subprocess.run(
        ["git", "-C", str(physproof_repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if head_proc.returncode != 0:
        raise ProvenanceError(f"failed to resolve git HEAD in physproof_repo: {head_proc.stderr.strip()}")
    head_commit = head_proc.stdout.strip().lower()
    validate_snapshot_commit(head_commit, expected_snapshot=expected_commit, physproof_repo=physproof_repo)

    manifest_path = physproof_repo / "lake-manifest.json"
    if not manifest_path.is_file():
        raise ProvenanceError("lake-manifest.json missing in physproof_repo")
    manifest_sha = sha256_file(manifest_path)
    if manifest_sha != expected_lake_manifest_sha256.lower():
        raise ProvenanceError(
            f"lake-manifest.json SHA-256 mismatch ({manifest_sha} != {expected_lake_manifest_sha256})"
        )

    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    pkg_revs: dict[str, str] = {}
    for pkg in manifest_data.get("packages", []):
        if isinstance(pkg, Mapping) and pkg.get("name") and pkg.get("rev"):
            pkg_revs[str(pkg["name"])] = str(pkg["rev"])

    olean_root = base_lake_dir / "build" / "lib" / "lean" / "PhysProof"
    if not olean_root.is_dir():
        raise ProvenanceError("PhysProof prebuilt .olean directory missing under base_lake_dir")

    oleans = sorted(olean_root.rglob("*.olean"))
    if not oleans:
        raise ProvenanceError("no .olean files found under base_lake_dir/build/lib/lean/PhysProof")

    # V2-M3: Reject any allowed PhysProof .olean lacking a matching .lean source at expected_commit
    # (catches post-snapshot .olean caches containing modules newer than SNAPSHOT_COMMIT).
    lean_lib_root = base_lake_dir / "build" / "lib" / "lean"
    orphan_oleans: list[str] = []
    for ol_path in oleans:
        rel_no_ext = ol_path.relative_to(lean_lib_root).with_suffix("")
        mod_name = ".".join(rel_no_ext.parts)
        if not is_module_allowed(mod_name):
            continue
        expected_src = physproof_repo.joinpath(*rel_no_ext.parts).with_suffix(".lean")
        if not expected_src.is_file():
            orphan_oleans.append(mod_name)
    if orphan_oleans:
        raise ProvenanceError(
            f"post-snapshot / orphan PhysProof .olean(s) without matching source at {expected_commit}: "
            f"{orphan_oleans[:8]}"
        )

    # V2-M3: Verify base_lake_dir/packages/{TauCeti,mathlib} git HEADs whenever `.git` exists.
    verified_package_git_revs: dict[str, str] = {}
    for pkg_name, fallback_rev in (("TauCeti", SNAPSHOT_TAUCETI_REV), ("mathlib", SNAPSHOT_MATHLIB_REV)):
        expected_pkg_rev = pkg_revs.get(pkg_name, fallback_rev).lower()
        pkg_dir = base_lake_dir / "packages" / pkg_name
        if (pkg_dir / ".git").exists():
            p_head = subprocess.run(
                ["git", "-C", str(pkg_dir), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            )
            if p_head.returncode != 0:
                raise ProvenanceError(
                    f"failed to read git HEAD for package {pkg_name}: {p_head.stderr.strip()}"
                )
            actual_pkg_rev = p_head.stdout.strip().lower()
            if actual_pkg_rev != expected_pkg_rev:
                raise ProvenanceError(
                    f"package {pkg_name} git HEAD mismatch ({actual_pkg_rev} != {expected_pkg_rev})"
                )
            verified_package_git_revs[pkg_name] = actual_pkg_rev

    mtimes = [p.stat().st_mtime for p in oleans]
    stale_modules: list[str] = []
    missing_oleans: list[str] = []
    checked_modules = list(sample_modules)
    for mod in checked_modules:
        if classify_module_library(mod) != "PhysProof":
            continue
        rel_parts = mod.split(".")
        src_p = physproof_repo.joinpath(*rel_parts).with_suffix(".lean")
        ol_p = base_lake_dir.joinpath("build", "lib", "lean", *rel_parts).with_suffix(".olean")
        if not ol_p.is_file():
            missing_oleans.append(mod)
        elif src_p.is_file() and ol_p.stat().st_mtime + 1.0 < src_p.stat().st_mtime:
            stale_modules.append(mod)

    if missing_oleans:
        raise ProvenanceError(f"missing .olean files for modules: {missing_oleans[:8]}")
    if require_olean_not_older_than_source and stale_modules:
        raise ProvenanceError(
            f".olean files older than source .lean files for modules: {stale_modules[:8]}"
        )

    provenance = {
        "schema": PROVENANCE_SCHEMA,
        "physproof_commit": head_commit,
        "lake_manifest_sha256": manifest_sha,
        "tauceti_rev": pkg_revs.get("TauCeti", ""),
        "mathlib_rev": pkg_revs.get("mathlib", ""),
        "verified_package_git_revs": verified_package_git_revs,
        "physproof_olean_count": len(oleans),
        "orphan_olean_count": 0,
        "oldest_olean_mtime_unix": int(min(mtimes)),
        "newest_olean_mtime_unix": int(max(mtimes)),
        "checked_sample_modules": len(checked_modules),
        "stale_sample_modules_count": len(stale_modules),
        "stale_sample_modules": sorted(stale_modules)[:25],
    }
    assert_zero_pii(json.dumps(provenance, sort_keys=True), context="olean_provenance")
    return provenance


# ---------------------------------------------------------------------------
# Memory-Scope Command Builder & Fail-Closed Guard (with Shell Comment Stripping)
# ---------------------------------------------------------------------------
def _parse_memory_limit_bytes(val: str) -> int:
    m = _MEMORY_MAX_RE.match(val.strip())
    if not m:
        raise MemoryScopeViolationError(f"invalid MemoryMax syntax: {val!r}")
    num = int(m.group(1))
    unit = m.group(2).upper()
    scale = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4, "P": 1024**5}[unit]
    return num * scale


def _strip_shell_comments(script_text: str) -> str:
    """Remove `# ...` shell comments outside single/double quotes before token inspection."""
    cleaned_lines: list[str] = []
    for line in script_text.splitlines():
        in_single = False
        in_double = False
        escaped = False
        buf: list[str] = []
        for ch in line:
            if escaped:
                buf.append(ch)
                escaped = False
                continue
            if ch == "\\" and not in_single:
                buf.append(ch)
                escaped = True
                continue
            if ch == "'" and not in_double:
                in_single = not in_single
                buf.append(ch)
                continue
            if ch == '"' and not in_single:
                in_double = not in_double
                buf.append(ch)
                continue
            if ch == "#" and not in_single and not in_double:
                break
            buf.append(ch)
        cleaned_lines.append("".join(buf))
    return "\n".join(cleaned_lines)


def validate_memory_scoped_command(
    argv: Sequence[str],
    *,
    max_memory_gib: int = DEFAULT_MEMORY_MAX_GIB,
) -> None:
    """Fail-closed guard: require explicit `MemoryMax<=12G` + `MemorySwapMax=0` scope.

    Accepts either:
      1. Direct `systemd-run --user --scope -p MemoryMax=<N>G -p MemorySwapMax=0 ...`, or
      2. A wrapper script (such as `~/.cache/physproof-r8/run-heavy.sh`) whose
         non-comment executable text explicitly invokes `systemd-run --user --scope`
         with `MemoryMax=<N>G` (<= `max_memory_gib`) and `MemorySwapMax=0`.
    """
    if not argv or len(argv) < 2:
        raise MemoryScopeViolationError("extraction command is empty or missing target executable")

    max_bytes = max_memory_gib * (1024**3)
    cmd0 = str(argv[0])

    def _check_systemd_tokens(tokens: Sequence[str]) -> bool:
        joined = " ".join(tokens)
        if "systemd-run" not in joined or "--scope" not in joined:
            return False
        mem_matches = re.findall(r"MemoryMax=([0-9]+[KMGTP]?)", joined, re.IGNORECASE)
        swap_matches = re.findall(r"MemorySwapMax=([0-9]+[KMGTP]?)", joined, re.IGNORECASE)
        if not mem_matches or not swap_matches:
            return False
        mem_bytes = _parse_memory_limit_bytes(mem_matches[-1])
        swap_bytes = _parse_memory_limit_bytes(swap_matches[-1])
        if mem_bytes <= 0 or mem_bytes > max_bytes:
            raise MemoryScopeViolationError(
                f"MemoryMax={mem_matches[-1]} exceeds allowed ceiling {max_memory_gib}G"
            )
        if swap_bytes != 0:
            raise MemoryScopeViolationError(
                f"MemorySwapMax must be 0, got {swap_matches[-1]!r}"
            )
        return True

    if Path(cmd0).name == "systemd-run":
        if not _check_systemd_tokens([str(x) for x in argv]):
            raise MemoryScopeViolationError(
                f"systemd-run invocation missing --scope, MemoryMax<=12G, or MemorySwapMax=0: {argv!r}"
            )
        return

    wrapper_path = Path(cmd0)
    if wrapper_path.is_file():
        script_text = wrapper_path.read_text(encoding="utf-8", errors="replace")
        uncommented_text = _strip_shell_comments(script_text)
        if _check_systemd_tokens(uncommented_text.split()):
            return
        raise MemoryScopeViolationError(
            f"wrapper script {wrapper_path.name!r} does not enforce systemd-run --scope "
            f"MemoryMax<={max_memory_gib}G and MemorySwapMax=0"
        )

    raise MemoryScopeViolationError(
        f"unscoped local Lean invocation rejected (must use run-heavy.sh or systemd-run --scope "
        f"-p MemoryMax<={max_memory_gib}G -p MemorySwapMax=0): {cmd0!r}"
    )


def build_scoped_extract_command(
    lean_bin: Path | str,
    extractor_script: Path | str,
    *,
    out_jsonl: Path | str,
    modules: Sequence[str],
    extract_haves: bool = True,
    max_nodes: int = DEFAULT_MAX_EXPR_NODES,
    max_haves: int = DEFAULT_MAX_HAVE_STEPS_PER_THEOREM,
    run_heavy_script: Path | str | None = None,
    memory_max: str = DEFAULT_MEMORY_MAX,
) -> list[str]:
    """Build and fail-closed-validate a memory-scoped Lean single-module extract command."""
    if not modules:
        raise TeachExtractError("at least one module name is required")
    if len(modules) > 8:
        raise MemoryScopeViolationError(
            f"refusing large batch of {len(modules)} modules in one Lean process (max 8; use module-by-module)"
        )
    for m in modules:
        assert_module_allowed(str(m), context="build_scoped_extract_command")

    inner: list[str] = [
        str(lean_bin),
        "--run",
        str(extractor_script),
        "--out",
        str(out_jsonl),
        "--max-nodes",
        str(int(max_nodes)),
        "--max-haves",
        str(int(max_haves)),
    ]
    if extract_haves:
        inner.append("--extract-haves")
    inner.extend(str(m) for m in modules)

    if run_heavy_script is not None:
        argv = [str(run_heavy_script), *inner]
    else:
        argv = [
            "systemd-run",
            "--user",
            "--scope",
            "-q",
            "-p",
            f"MemoryMax={memory_max}",
            "-p",
            f"MemorySwapMax={DEFAULT_MEMORY_SWAP_MAX}",
            "--",
            *inner,
        ]

    validate_memory_scoped_command(argv)
    return argv


def build_scoped_tactic_meta_dump_command(
    lean_bin: Path | str,
    extractor_script: Path | str,
    *,
    out_jsonl: Path | str,
    modules_file: Path | str,
    run_heavy_script: Path | str | None = None,
    memory_max: str = DEFAULT_MEMORY_MAX,
) -> list[str]:
    """Build and validate a memory-scoped Lean `.olean` scan for `Mathlib.Tactic*`/`Mathlib.Meta*` constants."""
    inner: list[str] = [
        str(lean_bin),
        "--run",
        str(extractor_script),
        "--dump-tactic-meta-constants",
        "--out",
        str(out_jsonl),
        "--modules-file",
        str(modules_file),
    ]
    if run_heavy_script is not None:
        argv = [str(run_heavy_script), *inner]
    else:
        argv = [
            "systemd-run",
            "--user",
            "--scope",
            "-q",
            "-p",
            f"MemoryMax={memory_max}",
            "-p",
            f"MemorySwapMax={DEFAULT_MEMORY_SWAP_MAX}",
            "--",
            *inner,
        ]
    validate_memory_scoped_command(argv)
    return argv


# ---------------------------------------------------------------------------
# Embedded Lean 4.37.0 Single-Module Extractor Script
# ---------------------------------------------------------------------------
LEAN_EXTRACTOR_SOURCE = r'''import Lean
open Lean

namespace TeachExtract

private def isDigitsOnly (s : String) : Bool :=
  !s.isEmpty && s.all Char.isDigit

private def isAutoGenComponent (comp : String) : Bool :=
  if comp.isEmpty then true
  else if comp == "recOn" || comp == "casesOn" || comp == "brecOn" ||
          comp == "binductionOn" || comp == "below" || comp == "ibelow" ||
          comp == "noConfusion" || comp == "noConfusionType" ||
          comp == "injEq" || comp == "inj" || comp == "sizeOf_spec" ||
          comp == "ctorIdx" || comp == "splitter" || comp == "fun_cases" ||
          comp == "congr_simp" || comp == "induct" || comp == "induct_unfolding" ||
          comp == "mutual_induct" || comp == "aux" || comp == "_private" then
    true
  else if comp.startsWith "_proof_" || comp.startsWith "_private" ||
          comp.startsWith "_hyg" || comp.startsWith "_aux" ||
          comp.startsWith "_sunfold" || comp.startsWith "_unary" ||
          comp.startsWith "_mutual" || comp.startsWith "_cstage" ||
          comp.startsWith "_boxed" || comp.startsWith "_rarg" ||
          comp.startsWith "_lambda_" || comp.startsWith "_closed_" ||
          comp.startsWith "_unsafe_rec" || comp.startsWith "_simp_" ||
          comp.startsWith "_elided" || comp.startsWith "_match_" ||
          comp.startsWith "_sizeOf_" || comp.startsWith "_flat_ctor" then
    true
  else if comp == "eq_def" || comp == "eq_unfold" then
    true
  else if comp.startsWith "eq_" && isDigitsOnly (comp.drop 3).toString then
    true
  else if comp.startsWith "match_" && isDigitsOnly (comp.drop 6).toString then
    true
  else if comp.startsWith "aux_" && isDigitsOnly (comp.drop 4).toString then
    true
  else if comp.startsWith "aux" && isDigitsOnly (comp.drop 3).toString then
    true
  else
    false

private def isAutoGeneratedName (n : Name) : Bool :=
  let s := n.toString
  if s.isEmpty then true
  else (s.splitOn ".").any isAutoGenComponent

private def lastComponent (n : Name) : String :=
  match (n.toString.splitOn ".").reverse with
  | h :: _ => h
  | [] => ""

private def binderInfoStr : BinderInfo → String
  | .default => "default"
  | .implicit => "implicit"
  | .strictImplicit => "strictImplicit"
  | .instImplicit => "instImplicit"

private def levelSummary : Level → String
  | .zero => "Prop"
  | .succ .zero => "Type 0"
  | .succ (.succ .zero) => "Type 1"
  | .succ u => s!"Type({u})"
  | u => toString u

structure GraphState where
  nodes : Array Json := #[]
  edges : Array Json := #[]
  closedMemo : Std.HashMap Expr Nat := {}
  consts : NameSet := {}
  truncated : Bool := false
  maxNodes : Nat := 1024

private def pushEdge (src dst : Nat) (etype : String) : StateM GraphState Unit :=
  modify fun st =>
    { st with edges := st.edges.push (Json.arr #[toJson src, toJson dst, Json.str etype]) }

private partial def serializeExprAux (e0 : Expr) : StateM GraphState Nat := do
  let e := e0.consumeMData
  let st ← get
  if !e.hasLooseBVars then
    if let some existing := st.closedMemo[e]? then
      return existing
  if st.nodes.size >= st.maxNodes then
    if st.truncated && st.nodes.size > 0 then
      return st.nodes.size - 1
    let idx := st.nodes.size
    let node := Json.mkObj [("id", toJson idx), ("kind", Json.str "truncated")]
    modify fun s => { s with nodes := s.nodes.push node, truncated := true }
    return idx

  let idx := st.nodes.size
  modify fun s => { s with nodes := s.nodes.push Json.null }
  let nodeJson : Json ← match e with
    | .bvar bIdx =>
      pure <| Json.mkObj [
        ("id", toJson idx), ("kind", Json.str "bvar"), ("idx", toJson bIdx)
      ]
    | .fvar fv =>
      pure <| Json.mkObj [
        ("id", toJson idx), ("kind", Json.str "fvar"), ("name", Json.str fv.name.toString)
      ]
    | .mvar _ =>
      pure <| Json.mkObj [("id", toJson idx), ("kind", Json.str "mvar")]
    | .sort lvl =>
      pure <| Json.mkObj [
        ("id", toJson idx), ("kind", Json.str "sort"), ("level", Json.str (levelSummary lvl))
      ]
    | .const c _ =>
      modify fun s => { s with consts := s.consts.insert c }
      pure <| Json.mkObj [
        ("id", toJson idx), ("kind", Json.str "const"), ("name", Json.str c.toString)
      ]
    | .lit (.natVal v) =>
      pure <| Json.mkObj [
        ("id", toJson idx), ("kind", Json.str "lit"),
        ("lit_kind", Json.str "nat"), ("value", Json.str (toString v))
      ]
    | .lit (.strVal v) =>
      pure <| Json.mkObj [
        ("id", toJson idx), ("kind", Json.str "lit"),
        ("lit_kind", Json.str "str"), ("value", Json.str v)
      ]
    | .app fn arg =>
      let fnId ← serializeExprAux fn
      let argId ← serializeExprAux arg
      pushEdge idx fnId "app_fn"
      pushEdge idx argId "app_arg"
      pure <| Json.mkObj [("id", toJson idx), ("kind", Json.str "app")]
    | .lam _ dom body bi =>
      let domId ← serializeExprAux dom
      let bodyId ← serializeExprAux body
      pushEdge idx domId "lam_dom"
      pushEdge idx bodyId "lam_body"
      pure <| Json.mkObj [
        ("id", toJson idx), ("kind", Json.str "lam"),
        ("binder_info", Json.str (binderInfoStr bi))
      ]
    | .forallE _ dom body bi =>
      let domId ← serializeExprAux dom
      let bodyId ← serializeExprAux body
      pushEdge idx domId "forall_dom"
      pushEdge idx bodyId "forall_body"
      pure <| Json.mkObj [
        ("id", toJson idx), ("kind", Json.str "forallE"),
        ("binder_info", Json.str (binderInfoStr bi))
      ]
    | .letE _ ty val body nonDep =>
      let tyId ← serializeExprAux ty
      let valId ← serializeExprAux val
      let bodyId ← serializeExprAux body
      pushEdge idx tyId "let_type"
      pushEdge idx valId "let_val"
      pushEdge idx bodyId "let_body"
      pure <| Json.mkObj [
        ("id", toJson idx), ("kind", Json.str "letE"),
        ("non_dep", Json.bool nonDep)
      ]
    | .proj typeName pIdx structExpr =>
      modify fun s => { s with consts := s.consts.insert typeName }
      let sId ← serializeExprAux structExpr
      pushEdge idx sId "proj_struct"
      pure <| Json.mkObj [
        ("id", toJson idx), ("kind", Json.str "proj"),
        ("type_name", Json.str typeName.toString), ("idx", toJson pIdx)
      ]
    | .mdata _ inner =>
      let innerId ← serializeExprAux inner
      return innerId

  modify fun s =>
    let nodes' := s.nodes.set! idx nodeJson
    let memo' := if !e.hasLooseBVars && !s.truncated then s.closedMemo.insert e idx else s.closedMemo
    { s with nodes := nodes', closedMemo := memo' }
  return idx

private def serializeExprGraphWithConsts (e : Expr) (maxNodes : Nat := 1024) : Json × Array String :=
  let (_, st) := (serializeExprAux e).run { maxNodes := maxNodes }
  let gJson := Json.mkObj [
    ("root", toJson (0 : Nat)),
    ("node_count", toJson st.nodes.size),
    ("edge_count", toJson st.edges.size),
    ("truncated", Json.bool st.truncated),
    ("nodes", Json.arr st.nodes),
    ("edges", Json.arr st.edges)
  ]
  let constArr := (st.consts.toList.map Name.toString).toArray.qsort (· < ·)
  (gJson, constArr)

private def serializeExprGraph (e : Expr) (maxNodes : Nat := 1024) : Json :=
  (serializeExprGraphWithConsts e maxNodes).1

private def cleanBinderName (bn : Name) (depth : Nat) : String :=
  if bn.isAnonymous || bn.hasMacroScopes then
    s!"x{depth}"
  else
    bn.toString

private def wrapParens (need : Bool) (s : String) : String :=
  if need then s!"({s})" else s

private partial def prettyExprAux (binders : Array String) (e0 : Expr) (prec : Nat) (depth : Nat) : String :=
  if depth == 0 then "_"
  else
    let e := e0.consumeMData
    match e with
    | .bvar idx =>
      if idx < binders.size then binders[binders.size - 1 - idx]! else s!"#{idx}"
    | .fvar fv => fv.name.toString
    | .mvar _ => "?_"
    | .sort .zero => "Prop"
    | .sort (.succ .zero) => "Type"
    | .sort (.succ u) => s!"Type {u}"
    | .sort u => s!"Sort {u}"
    | .const c _ => c.toString
    | .lit (.natVal n) => toString n
    | .lit (.strVal s) => reprStr s
    | .proj _ idx s =>
      s!"{prettyExprAux binders s 2 (depth - 1)}.{idx}"
    | .forallE bn dom body bi =>
      if !body.hasLooseBVar 0 then
        let lhs := prettyExprAux binders dom 1 (depth - 1)
        let rhs := prettyExprAux (binders.push "_") body 0 (depth - 1)
        wrapParens (prec > 0) s!"{lhs} → {rhs}"
      else
        let bName := cleanBinderName bn binders.size
        let domStr := prettyExprAux binders dom 0 (depth - 1)
        let bodyStr := prettyExprAux (binders.push bName) body 0 (depth - 1)
        let binderTxt := match bi with
          | .implicit => s!"\{{bName} : {domStr}}"
          | .strictImplicit => s!"⦃{bName} : {domStr}⦄"
          | .instImplicit => s!"[{domStr}]"
          | .default => s!"({bName} : {domStr})"
        wrapParens (prec > 0) s!"∀ {binderTxt}, {bodyStr}"
    | .lam bn dom body _ =>
      let bName := cleanBinderName bn binders.size
      let domStr := prettyExprAux binders dom 0 (depth - 1)
      let bodyStr := prettyExprAux (binders.push bName) body 0 (depth - 1)
      wrapParens (prec > 0) s!"fun ({bName} : {domStr}) => {bodyStr}"
    | .letE bn ty val body _ =>
      let bName := cleanBinderName bn binders.size
      let tyStr := prettyExprAux binders ty 0 (depth - 1)
      let valStr := prettyExprAux binders val 0 (depth - 1)
      let bodyStr := prettyExprAux (binders.push bName) body 0 (depth - 1)
      wrapParens (prec > 0) s!"let {bName} : {tyStr} := {valStr}; {bodyStr}"
    | .app _ _ =>
      let head := e.getAppFn.consumeMData
      let args := e.getAppArgs
      match head with
      | .const c _ =>
        if c == ``Eq && args.size == 3 then
          wrapParens (prec > 0) s!"{prettyExprAux binders args[1]! 1 (depth - 1)} = {prettyExprAux binders args[2]! 1 (depth - 1)}"
        else if c == ``Ne && args.size == 3 then
          wrapParens (prec > 0) s!"{prettyExprAux binders args[1]! 1 (depth - 1)} ≠ {prettyExprAux binders args[2]! 1 (depth - 1)}"
        else if c == ``Not && args.size == 1 then
          wrapParens (prec > 1) s!"¬{prettyExprAux binders args[0]! 2 (depth - 1)}"
        else if c == ``And && args.size == 2 then
          wrapParens (prec > 0) s!"{prettyExprAux binders args[0]! 1 (depth - 1)} ∧ {prettyExprAux binders args[1]! 1 (depth - 1)}"
        else if c == ``Or && args.size == 2 then
          wrapParens (prec > 0) s!"{prettyExprAux binders args[0]! 1 (depth - 1)} ∨ {prettyExprAux binders args[1]! 1 (depth - 1)}"
        else if c == ``Iff && args.size == 2 then
          wrapParens (prec > 0) s!"{prettyExprAux binders args[0]! 1 (depth - 1)} ↔ {prettyExprAux binders args[1]! 1 (depth - 1)}"
        else if c == ``LE.le && args.size == 4 then
          wrapParens (prec > 0) s!"{prettyExprAux binders args[2]! 1 (depth - 1)} ≤ {prettyExprAux binders args[3]! 1 (depth - 1)}"
        else if c == ``LT.lt && args.size == 4 then
          wrapParens (prec > 0) s!"{prettyExprAux binders args[2]! 1 (depth - 1)} < {prettyExprAux binders args[3]! 1 (depth - 1)}"
        else if c == ``HAdd.hAdd && args.size == 6 then
          wrapParens (prec > 1) s!"{prettyExprAux binders args[4]! 2 (depth - 1)} + {prettyExprAux binders args[5]! 2 (depth - 1)}"
        else if c == ``HSub.hSub && args.size == 6 then
          wrapParens (prec > 1) s!"{prettyExprAux binders args[4]! 2 (depth - 1)} - {prettyExprAux binders args[5]! 2 (depth - 1)}"
        else if c == ``HMul.hMul && args.size == 6 then
          wrapParens (prec > 1) s!"{prettyExprAux binders args[4]! 2 (depth - 1)} * {prettyExprAux binders args[5]! 2 (depth - 1)}"
        else if c == ``OfNat.ofNat && args.size >= 2 then
          prettyExprAux binders args[1]! prec (depth - 1)
        else
          let renderedArgs := args.toList.take 12 |>.map (fun a => prettyExprAux binders a 2 (depth - 1))
          let joined := String.intercalate " " (c.toString :: renderedArgs)
          wrapParens (prec > 1) joined
      | _ =>
        let hStr := prettyExprAux binders head 2 (depth - 1)
        let renderedArgs := args.toList.take 8 |>.map (fun a => prettyExprAux binders a 2 (depth - 1))
        wrapParens (prec > 1) (String.intercalate " " (hStr :: renderedArgs))
    | .mdata _ inner => prettyExprAux binders inner prec depth

private def prettyExprCompact (e : Expr) (maxChars : Nat := 1500) : String :=
  let raw := prettyExprAux #[] e 0 40
  if raw.length > maxChars then
    (raw.take maxChars).toString ++ " ..."
  else
    raw

private def lookupConst (modConstants : Std.HashMap Name ConstantInfo) (env : Environment)
    (c : Name) : Option ConstantInfo :=
  match modConstants[c]? with
  | some ci => some ci
  | none => env.find? c

private def isKnownPropHead (c : Name) : Bool :=
  c == ``Eq || c == ``HEq || c == ``And || c == ``Or || c == ``Not ||
  c == ``Iff || c == ``Exists || c == ``True || c == ``False || c == ``Ne ||
  c == ``LE.le || c == ``LT.lt || c == ``GE.ge || c == ``GT.gt ||
  c == ``Membership.mem

private def typeAppliedReturnsProp (ty : Expr) (numArgs : Nat) : Bool := Id.run do
  let mut cur := ty.consumeMData
  let mut rem := numArgs
  while rem > 0 do
    match cur with
    | .forallE _ _ body _ =>
      cur := body.consumeMData
      rem := rem - 1
    | .letE _ _ _ body _ =>
      cur := body.consumeMData
    | _ => return false
  match cur with
  | .sort .zero => true
  | _ => false

private def typeEndsInProp (ty : Expr) : Bool := Id.run do
  let mut cur := ty.consumeMData
  let mut steps : Nat := 0
  while steps < 256 do
    steps := steps + 1
    match cur with
    | .forallE _ _ body _ => cur := body.consumeMData
    | .letE _ _ _ body _ => cur := body.consumeMData
    | .sort .zero => return true
    | _ => return false
  return false

private def typeResultHeadConst (ty : Expr) : Option Name := Id.run do
  let mut cur := ty.consumeMData
  let mut steps : Nat := 0
  while steps < 256 do
    steps := steps + 1
    match cur with
    | .forallE _ _ body _ => cur := body.consumeMData
    | .letE _ _ _ body _ => cur := body.consumeMData
    | _ => break
  match cur.getAppFn.consumeMData with
  | .const c _ => return some c
  | _ => return none

-- M1 FIX: Syntactic `.forallE` / `.letE` telescopes decrement `binderFuel` (256),
-- NEVER `unfoldFuel` (12), so theorems/haves with >= 10 binders are never dropped.
private partial def isPropType (modConstants : Std.HashMap Name ConstantInfo)
    (env : Environment) (localCtx : Array (Name × Expr × Bool))
    (ty0 : Expr) (unfoldFuel : Nat := 12) (binderFuel : Nat := 256) : Bool :=
  if unfoldFuel == 0 || binderFuel == 0 then false
  else
    let e := ty0.consumeMData
    match e with
    | .forallE bn dom body _ =>
      isPropType modConstants env (localCtx.push (bn, dom, false)) body unfoldFuel (binderFuel - 1)
    | .letE bn dom _ body _ =>
      isPropType modConstants env (localCtx.push (bn, dom, false)) body unfoldFuel (binderFuel - 1)
    | .sort _ => false
    | .lit _ => false
    | .lam _ _ _ _ => false
    | _ =>
      let fn := e.getAppFn.consumeMData
      let args := e.getAppArgs
      match fn with
      | .const c _ =>
        if isKnownPropHead c then
          true
        else if c == ``id && args.size >= 2 then
          isPropType modConstants env localCtx args[1]! (unfoldFuel - 1) binderFuel
        else if c == ``ite && args.size >= 4 then
          isPropType modConstants env localCtx args[3]! (unfoldFuel - 1) binderFuel
        else if c == ``dite && args.size >= 4 then
          match args[3]!.consumeMData with
          | .lam bn dom body _ =>
            isPropType modConstants env (localCtx.push (bn, dom, false)) body (unfoldFuel - 1) binderFuel
          | _ => false
        else
          match lookupConst modConstants env c with
          | some ci =>
            if typeAppliedReturnsProp ci.type args.size then
              true
            else
              match ci with
              | .defnInfo d =>
                if typeEndsInProp d.value then
                  Id.run do
                    let mut v := d.value.consumeMData
                    let mut r := args.size
                    let mut ok := true
                    while r > 0 && ok do
                      match v with
                      | .lam _ _ body _ =>
                        v := body.consumeMData
                        r := r - 1
                      | .forallE _ _ body _ =>
                        v := body.consumeMData
                        r := r - 1
                      | _ => ok := false
                    if ok && r == 0 then
                      return isPropType modConstants env localCtx v (unfoldFuel - 1) binderFuel
                    else
                      return false
                else
                  false
              | _ => false
          | none => false
      | .bvar bIdx =>
        if bIdx < localCtx.size then
          let (_, varTy, _) := localCtx[localCtx.size - 1 - bIdx]!
          typeAppliedReturnsProp varTy args.size
        else
          false
      | _ => false

private def isPropReturningLam (modConstants : Std.HashMap Name ConstantInfo)
    (env : Environment) (localCtx : Array (Name × Expr × Bool)) (e0 : Expr) : Bool := Id.run do
  let mut cur := e0.consumeMData
  let mut ctx := localCtx
  let mut steps : Nat := 0
  while steps < 256 do
    steps := steps + 1
    match cur with
    | .lam bn dom body _ =>
      ctx := ctx.push (bn, dom, false)
      cur := body.consumeMData
    | _ => break
  return isPropType modConstants env ctx cur 8 256

-- V2-M1 FIX: camelCase `inst<Upper>...` check ONLY (never drops `instanton_*` or `instability_*`).
private def isCamelCaseInstName (c : Name) : Bool :=
  let lc := lastComponent c
  if lc.startsWith "inst" then
    match lc.toList.drop 4 with
    | ch :: _ => ch.isUpper
    | [] => false
  else
    false

-- V2-M1 FIX:
--  * For `.thmInfo`: ONLY `instanceNames.contains c` marks a theorem as a typeclass instance
--    (never drops `instanton_*`, `instability_*`, or real theorems concluding `Finite`/`Nontrivial`/`IsProbabilityMeasure`).
--  * For `.defnInfo` / `.axiomInfo`: `instanceNames.contains c || isCamelCaseInstName c`.
private def isDefTypeclassInstance (instanceNames : NameSet) (c : Name) : Bool :=
  instanceNames.contains c || isCamelCaseInstName c

private def isPremiseCandidate (modConstants : Std.HashMap Name ConstantInfo)
    (env : Environment) (_classNames instanceNames : NameSet) (c : Name) : Bool :=
  if c == ``sorryAx then
    false
  else if instanceNames.contains c then
    false
  else
    match lookupConst modConstants env c with
    | some (.thmInfo _) => true
    | some (.axiomInfo a) =>
      isPropType modConstants env #[] a.type && !isDefTypeclassInstance instanceNames c
    | some (.defnInfo d) =>
      isPropType modConstants env #[] d.type && !isDefTypeclassInstance instanceNames c
    | _ => false

-- Returns `(usedTheorems, lookedThroughAutogen, usesSorryAx)`
private def resolveUsedTheorems (modConstants : Std.HashMap Name ConstantInfo)
    (env : Environment) (classNames instanceNames : NameSet)
    (selfName : Name) (e : Expr) : Array String × Array String × Bool := Id.run do
  let mut queue : Array Name := e.getUsedConstants
  let mut visited : NameSet := {}
  let mut used : NameSet := {}
  let mut looked : NameSet := {}
  let mut hasSorry : Bool := false
  let mut steps : Nat := 0
  while !queue.isEmpty && steps < 4096 do
    let c := queue.back!
    queue := queue.pop
    if c == ``sorryAx then
      hasSorry := true
      continue
    if visited.contains c || c == selfName then
      continue
    visited := visited.insert c
    steps := steps + 1
    if isAutoGeneratedName c then
      looked := looked.insert c
      if let some ci := lookupConst modConstants env c then
        if let some val := ci.value? then
          for u in val.getUsedConstants do
            if u == ``sorryAx then
              hasSorry := true
            else if !visited.contains u then
              queue := queue.push u
    else
      if isPremiseCandidate modConstants env classNames instanceNames c then
        used := used.insert c
  let usedArr := (used.toList.map Name.toString).toArray.qsort (· < ·)
  let lookedArr := (looked.toList.map Name.toString).toArray.qsort (· < ·)
  return (usedArr, lookedArr, hasSorry)

private def isSigDomProof (sigIsPropVar : Array Bool) (modConstants : Std.HashMap Name ConstantInfo)
    (env : Environment) (dom0 : Expr) : Bool := Id.run do
  let mut cur := dom0.consumeMData
  let mut depth : Nat := 0
  let mut steps : Nat := 0
  while steps < 256 do
    steps := steps + 1
    match cur with
    | .forallE _ _ body _ =>
      cur := body.consumeMData
      depth := depth + 1
    | .letE _ _ _ body _ =>
      cur := body.consumeMData
      depth := depth + 1
    | _ => break
  let fn := cur.getAppFn.consumeMData
  match fn with
  | .bvar bIdx =>
    if bIdx >= depth then
      let sIdx := bIdx - depth
      if sIdx < sigIsPropVar.size then
        return sigIsPropVar[sigIsPropVar.size - 1 - sIdx]!
    return false
  | _ =>
    return isPropType modConstants env #[] cur 6 256

private def proofArgMask (modConstants : Std.HashMap Name ConstantInfo) (env : Environment)
    (localCtx : Array (Name × Expr × Bool)) (head : Expr) (args : Array Expr) : Array Bool := Id.run do
  let headTy? : Option Expr :=
    match head with
    | .const c _ => (lookupConst modConstants env c).map ConstantInfo.type
    | .bvar bIdx =>
      if bIdx < localCtx.size then some localCtx[localCtx.size - 1 - bIdx]!.2.1 else none
    | _ => none
  let mut mask : Array Bool := Array.replicate args.size false
  let some headTy := headTy? | return mask
  let mut cur := headTy.consumeMData
  let mut sigIsPropVar : Array Bool := #[]
  for i in [:args.size] do
    match cur with
    | .forallE _ dom body bi =>
      let domC := dom.consumeMData
      let isTypeParam := match domC with
        | .sort _ => true
        | _ => false
      let argIsPropVar :=
        if domC == Expr.sort .zero then
          true
        else if isTypeParam then
          isPropType modConstants env localCtx args[i]! 6 256
        else
          let recDomEndsInSort : Bool := Id.run do
            let mut d := domC
            let mut k : Nat := 0
            while k < 32 do
              k := k + 1
              match d with
              | .forallE _ _ b _ => d := b.consumeMData
              | .sort _ => return true
              | _ => return false
            return false
          if recDomEndsInSort then
            isPropReturningLam modConstants env localCtx args[i]!
          else
            false
      let isProofArg :=
        if bi == .instImplicit || isTypeParam then
          false
        else
          isSigDomProof sigIsPropVar modConstants env domC
      mask := mask.set! i isProofArg
      sigIsPropVar := sigIsPropVar.push argIsPropVar
      cur := body.consumeMData
    | _ => break
  return mask

structure HaveStepRecord where
  stepIndex : Nat
  haveKind : String
  localCtxSize : Nat
  localHyps : Array Json
  goalGraph : Json
  goalConsts : Array String
  goalStatement : String
  usedTheorems : Array String

private def buildLocalHypsJson (localCtx : Array (Name × Expr × Bool))
    (maxHypNodes : Nat := 256) (maxHyps : Nat := 12) : Array Json := Id.run do
  let n := localCtx.size
  let mut propPositions : Array Nat := #[]
  for pos in [:n] do
    if localCtx[pos]!.2.2 then
      propPositions := propPositions.push pos
  let startIdx := if propPositions.size > maxHyps then propPositions.size - maxHyps else 0
  let mut out : Array Json := #[]
  for idx in [startIdx:propPositions.size] do
    let pos := propPositions[idx]!
    let (_, hTy, _) := localCtx[pos]!
    let bvarIdx := n - 1 - pos
    out := out.push <| Json.mkObj [
      ("pos", toJson pos),
      ("bvar_index", toJson bvarIdx),
      ("type_graph", serializeExprGraph hTy maxHypNodes)
    ]
  return out

structure HaveWalkState where
  steps : Array HaveStepRecord := #[]
  visited : Std.HashSet Expr := {}
  walkCount : Nat := 0
  maxWalkSteps : Nat := 4096

private partial def collectHaveStepsAux (modConstants : Std.HashMap Name ConstantInfo)
    (env : Environment) (classNames instanceNames : NameSet)
    (selfName : Name) (maxNodes maxHaves : Nat)
    (localCtx : Array (Name × Expr × Bool)) (e0 : Expr) (depth : Nat) :
    StateM HaveWalkState Unit := do
  let st ← get
  if depth == 0 || st.steps.size >= maxHaves || st.walkCount >= st.maxWalkSteps then
    return
  let e := e0.consumeMData
  if st.visited.contains e then
    return
  modify fun s => { s with visited := s.visited.insert e, walkCount := s.walkCount + 1 }
  let maxHypNodes := min maxNodes 256
  match e with
  | .lam bn ty body _ =>
    let p := isPropType modConstants env localCtx ty
    collectHaveStepsAux modConstants env classNames instanceNames selfName maxNodes maxHaves
      (localCtx.push (bn, ty, p)) body (depth - 1)
  | .letE bn ty val body _ =>
    let p := isPropType modConstants env localCtx ty
    if p then
      let (usedThms, _, hasSorry) := resolveUsedTheorems modConstants env classNames instanceNames selfName val
      if !hasSorry then
        let (gJson, gConsts) := serializeExprGraphWithConsts ty maxNodes
        let stNow ← get
        let recItem : HaveStepRecord := {
          stepIndex := stNow.steps.size
          haveKind := "letE"
          localCtxSize := localCtx.size
          localHyps := buildLocalHypsJson localCtx maxHypNodes 12
          goalGraph := gJson
          goalConsts := gConsts
          goalStatement := prettyExprCompact ty 800
          usedTheorems := usedThms
        }
        modify fun s => { s with steps := s.steps.push recItem }
      collectHaveStepsAux modConstants env classNames instanceNames selfName maxNodes maxHaves
        localCtx val (depth - 1)
      collectHaveStepsAux modConstants env classNames instanceNames selfName maxNodes maxHaves
        (localCtx.push (bn, ty, true)) body (depth - 1)
    else
      collectHaveStepsAux modConstants env classNames instanceNames selfName maxNodes maxHaves
        (localCtx.push (bn, ty, false)) body (depth - 1)
  | .app fn arg =>
    match fn.consumeMData with
    | .lam bn ty body _ =>
      let p := isPropType modConstants env localCtx ty
      if p then
        let (usedThms, _, hasSorry) := resolveUsedTheorems modConstants env classNames instanceNames selfName arg
        if !hasSorry then
          let (gJson, gConsts) := serializeExprGraphWithConsts ty maxNodes
          let stNow ← get
          let recItem : HaveStepRecord := {
            stepIndex := stNow.steps.size
            haveKind := "app_lam"
            localCtxSize := localCtx.size
            localHyps := buildLocalHypsJson localCtx maxHypNodes 12
            goalGraph := gJson
            goalConsts := gConsts
            goalStatement := prettyExprCompact ty 800
            usedTheorems := usedThms
          }
          modify fun s => { s with steps := s.steps.push recItem }
        collectHaveStepsAux modConstants env classNames instanceNames selfName maxNodes maxHaves
          localCtx arg (depth - 1)
        collectHaveStepsAux modConstants env classNames instanceNames selfName maxNodes maxHaves
          (localCtx.push (bn, ty, true)) body (depth - 1)
      else
        collectHaveStepsAux modConstants env classNames instanceNames selfName maxNodes maxHaves
          (localCtx.push (bn, ty, false)) body (depth - 1)
    | _ =>
      let head := e.getAppFn.consumeMData
      let args := e.getAppArgs
      if head.isConstOf `letFun && args.size >= 4 then
        match args[3]!.consumeMData with
        | .lam bn ty body _ =>
          let p := isPropType modConstants env localCtx ty
          if p then
            let val := args[2]!
            let (usedThms, _, hasSorry) := resolveUsedTheorems modConstants env classNames instanceNames selfName val
            if !hasSorry then
              let (gJson, gConsts) := serializeExprGraphWithConsts ty maxNodes
              let stNow ← get
              let recItem : HaveStepRecord := {
                stepIndex := stNow.steps.size
                haveKind := "letFun"
                localCtxSize := localCtx.size
                localHyps := buildLocalHypsJson localCtx maxHypNodes 12
                goalGraph := gJson
                goalConsts := gConsts
                goalStatement := prettyExprCompact ty 800
                usedTheorems := usedThms
              }
              modify fun s => { s with steps := s.steps.push recItem }
            collectHaveStepsAux modConstants env classNames instanceNames selfName maxNodes maxHaves
              localCtx val (depth - 1)
            collectHaveStepsAux modConstants env classNames instanceNames selfName maxNodes maxHaves
              (localCtx.push (bn, ty, true)) body (depth - 1)
          else
            collectHaveStepsAux modConstants env classNames instanceNames selfName maxNodes maxHaves
              (localCtx.push (bn, ty, false)) body (depth - 1)
        | _ => pure ()
      else
        let mask := proofArgMask modConstants env localCtx head args
        for i in [:args.size] do
          let sCur ← get
          if mask[i]! && sCur.steps.size < maxHaves && sCur.walkCount < sCur.maxWalkSteps then
            collectHaveStepsAux modConstants env classNames instanceNames selfName maxNodes maxHaves
              localCtx args[i]! (depth - 1)
  | _ => pure ()

private def collectHaveSteps (modConstants : Std.HashMap Name ConstantInfo)
    (env : Environment) (classNames instanceNames : NameSet)
    (selfName : Name) (maxNodes maxHaves : Nat)
    (val : Expr) : Array HaveStepRecord :=
  let (_, st) := (collectHaveStepsAux modConstants env classNames instanceNames selfName maxNodes maxHaves #[] val 192).run {}
  st.steps

private def nonAutoConstsOfExpr (selfName : Name) (e : Expr) : Array String := Id.run do
  let mut acc : NameSet := {}
  for c in e.getUsedConstants do
    if c != selfName && !isAutoGeneratedName c then
      acc := acc.insert c
  return (acc.toList.map Name.toString).toArray.qsort (· < ·)

private def readVmHwmKb : IO Nat := do
  try
    let txt ← IO.FS.readFile "/proc/self/status"
    for line in txt.splitOn "\n" do
      if line.startsWith "VmHWM:" then
        let digits := String.ofList (line.toList.filter Char.isDigit)
        if let some n := digits.toNat? then
          return n
    return 0
  catch _ =>
    return 0

private unsafe def collectClassesAndInstances (env : Environment)
    (parts : Array (ModuleData × CompactedRegion)) : NameSet × NameSet := Id.run do
  let mut classes : NameSet := {}
  let mut instances : NameSet := {}
  let scanMd (md : ModuleData) (cls insts : NameSet) : NameSet × NameSet := Id.run do
    let mut cSet := cls
    let mut iSet := insts
    for (extName, arr) in md.entries do
      if extName == `Lean.classExtension then
        for entry in arr do
          let ce : Lean.ClassEntry := unsafeCast entry
          cSet := cSet.insert ce.name
      else if extName == `Lean.Meta.instanceExtension then
        for entry in arr do
          let se : Lean.ScopedEnvExtension.Entry Lean.Meta.InstanceEntry := unsafeCast entry
          let ie := match se with
            | .global e => e
            | .scoped _ e => e
          if let some gn := ie.globalName? then
            iSet := iSet.insert gn
    return (cSet, iSet)
  for md in env.header.moduleData do
    let (c', i') := scanMd md classes instances
    classes := c'
    instances := i'
  for (md, _) in parts do
    let (c', i') := scanMd md classes instances
    classes := c'
    instances := i'
  return (classes, instances)

-- V2-C1 FIX: Extract exact source `(line, column)` positions from `Lean.declRangeExt` inside
-- `ModuleData.entries` (since `constNames` in Lean 4.37.0 uses PHashMap bucket order in `.private`
-- and `quickCmp` name order in `.exported`, NOT source elaboration order).
private unsafe def collectDeclPositions
    (parts : Array (ModuleData × CompactedRegion)) : Std.HashMap Name (Nat × Nat) := Id.run do
  let mut posMap : Std.HashMap Name (Nat × Nat) := {}
  for (md, _) in parts do
    for (extName, arr) in md.entries do
      if extName == `Lean.declRangeExt then
        for entry in arr do
          let pair : Name × Lean.DeclarationRanges := unsafeCast entry
          posMap := posMap.insert pair.1 (pair.2.range.pos.line, pair.2.range.pos.column)
  return posMap

private unsafe def extractOneModule (modNameStr : String) (extractHaves : Bool)
    (maxNodes maxHaves : Nat) (hOut : IO.FS.Handle) : IO Unit := do
  let t0 ← IO.monoMsNow
  let modName := modNameStr.toName
  let mFile ← findOLean modName
  let mut fnames := #[mFile]
  let sFile := OLeanLevel.server.adjustFileName mFile
  if (← sFile.pathExists) then
    fnames := fnames.push sFile
    let pFile := OLeanLevel.private.adjustFileName mFile
    if (← pFile.pathExists) then
      fnames := fnames.push pFile
  let parts ← readModuleDataParts fnames
  if h : parts.size = 0 then
    throw <| IO.userError s!"readModuleDataParts returned empty for {modNameStr}"
  else
    let (mod0, _) := parts[0]
    let directImportsArr := (mod0.imports.map (fun imp => imp.module.toString)).qsort (· < ·)
    let directImportsJson := Json.arr (directImportsArr.map Json.str)
    let env ←
      try
        let (_, s) ← importModulesCore mod0.imports (globalLevel := .exported) |>.run
        finalizeImport s mod0.imports {} 0 false false (level := .exported) (isModule := true)
      catch _ =>
        -- Non-`module` files importing non-`module` dependencies require private level;
        -- still isolated single-module inside MemoryMax=12G cgroup scope.
        let (_, s) ← importModulesCore mod0.imports (globalLevel := .private) |>.run
        finalizeImport s mod0.imports {} 0 false false (level := .private) (isModule := false)
    let (classNames, instanceNames) := collectClassesAndInstances env parts
    let posMap := collectDeclPositions parts
    let mut modConstants : Std.HashMap Name ConstantInfo := {}
    let mut fallbackOrder : Std.HashMap Name Nat := {}
    let mut nextFallback : Nat := 0
    for partPair in parts do
      let partMod := partPair.1
      for name in partMod.constNames, ci in partMod.constants do
        modConstants := modConstants.insert name ci
        if !fallbackOrder.contains name then
          fallbackOrder := fallbackOrder.insert name nextFallback
          nextFallback := nextFallback + 1

    -- V2-C1: Build exact 0-based source elaboration `decl_index` from `Lean.declRangeExt`
    -- `(line, column)` (falling back to prefix range, then deterministic fallback order).
    let fallbackMap := fallbackOrder
    let lookupPos (n : Name) : Nat × Nat :=
      match posMap[n]? with
      | some p => p
      | none =>
        match posMap[n.getPrefix]? with
        | some p => p
        | none => (1000000000, fallbackMap[n]?.getD 0)
    let orderEntries := modConstants.toList.toArray.qsort fun a b =>
      let pa := lookupPos a.1
      let pb := lookupPos b.1
      if pa.1 != pb.1 then Nat.blt pa.1 pb.1
      else if pa.2 != pb.2 then Nat.blt pa.2 pb.2
      else a.1.toString < b.1.toString
    let mut declIndexMap : Std.HashMap Name Nat := {}
    let mut nextDeclIdx : Nat := 0
    for (n, _) in orderEntries do
      declIndexMap := declIndexMap.insert n nextDeclIdx
      nextDeclIdx := nextDeclIdx + 1

    let sortedEntries := modConstants.toList.toArray.qsort (fun a b => a.1.toString < b.1.toString)
    let mut thmCount : Nat := 0
    let mut defCount : Nat := 0
    let mut haveCount : Nat := 0
    let mut skippedSorry : Nat := 0
    let mut skippedInstances : Nat := 0

    for (name, ci) in sortedEntries do
      if isAutoGeneratedName name then
        continue
      let declIdx := declIndexMap[name]?.getD 0
      match ci with
      | .thmInfo info =>
        if instanceNames.contains name then
          skippedInstances := skippedInstances + 1
          continue
        let (usedThms, lookedAuto, hasSorry) := resolveUsedTheorems modConstants env classNames instanceNames name info.value
        if hasSorry then
          skippedSorry := skippedSorry + 1
          continue
        let (typeGraph, typeConsts) := serializeExprGraphWithConsts info.type maxNodes
        let stmtStr := prettyExprCompact info.type 1500
        let recJson := Json.mkObj [
          ("record_type", Json.str "theorem"),
          ("module", Json.str modNameStr),
          ("name", Json.str name.toString),
          ("decl_index", toJson declIdx),
          ("decl_kind", Json.str "thm"),
          ("is_instance", Json.bool false),
          ("statement", Json.str stmtStr),
          ("constants", Json.arr (typeConsts.map Json.str)),
          ("module_imports", directImportsJson),
          ("type_graph", typeGraph),
          ("used_theorems_raw", Json.arr (usedThms.map Json.str)),
          ("looked_through_autogen", Json.arr (lookedAuto.map Json.str))
        ]
        hOut.putStrLn (Json.compress recJson)
        thmCount := thmCount + 1

        if extractHaves then
          let steps := collectHaveSteps modConstants env classNames instanceNames name maxNodes maxHaves info.value
          for st in steps do
            let hJson := Json.mkObj [
              ("record_type", Json.str "have_step"),
              ("module", Json.str modNameStr),
              ("parent_theorem", Json.str name.toString),
              ("parent_decl_index", toJson declIdx),
              ("step_index", toJson st.stepIndex),
              ("have_kind", Json.str st.haveKind),
              ("statement", Json.str st.goalStatement),
              ("constants", Json.arr (st.goalConsts.map Json.str)),
              ("local_ctx_binders_count", toJson st.localCtxSize),
              ("local_hyps_exprs", Json.arr st.localHyps),
              ("have_goal_type_expr", st.goalGraph),
              ("used_theorems_in_have_proof", Json.arr (st.usedTheorems.map Json.str))
            ]
            hOut.putStrLn (Json.compress hJson)
            haveCount := haveCount + 1

      | .defnInfo info =>
        if isDefTypeclassInstance instanceNames name then
          skippedInstances := skippedInstances + 1
          continue
        if isPropType modConstants env #[] info.type then
          let (usedThms, lookedAuto, hasSorry) := resolveUsedTheorems modConstants env classNames instanceNames name info.value
          if hasSorry then
            skippedSorry := skippedSorry + 1
            continue
          let (typeGraph, typeConsts) := serializeExprGraphWithConsts info.type maxNodes
          let stmtStr := prettyExprCompact info.type 1500
          let recJson := Json.mkObj [
            ("record_type", Json.str "theorem"),
            ("module", Json.str modNameStr),
            ("name", Json.str name.toString),
            ("decl_index", toJson declIdx),
            ("decl_kind", Json.str "defn_prop"),
            ("is_instance", Json.bool false),
            ("statement", Json.str stmtStr),
            ("constants", Json.arr (typeConsts.map Json.str)),
            ("module_imports", directImportsJson),
            ("type_graph", typeGraph),
            ("used_theorems_raw", Json.arr (usedThms.map Json.str)),
            ("looked_through_autogen", Json.arr (lookedAuto.map Json.str))
          ]
          hOut.putStrLn (Json.compress recJson)
          thmCount := thmCount + 1
        else
          let dKind := match info.hints with
            | .abbrev => "abbrev"
            | _ => "def"
          let typeConsts := nonAutoConstsOfExpr name info.type
          let rhsConsts := nonAutoConstsOfExpr name info.value
          let stmtStr := prettyExprCompact info.type 1500
          let dJson := Json.mkObj [
            ("record_type", Json.str "def"),
            ("module", Json.str modNameStr),
            ("name", Json.str name.toString),
            ("decl_index", toJson declIdx),
            ("kind", Json.str dKind),
            ("statement", Json.str stmtStr),
            ("constants", Json.arr (typeConsts.map Json.str)),
            ("rhs_constants", Json.arr (rhsConsts.map Json.str)),
            ("module_imports", directImportsJson)
          ]
          hOut.putStrLn (Json.compress dJson)
          defCount := defCount + 1

      | .inductInfo info =>
        let dKind :=
          if classNames.contains name then "class"
          else if info.ctors.length == 1 then "structure"
          else "inductive"
        let typeConsts := nonAutoConstsOfExpr name info.type
        let mut rhsSet : NameSet := {}
        for ctorName in info.ctors do
          if let some ctorCi := lookupConst modConstants env ctorName then
            for u in ctorCi.type.getUsedConstants do
              if u != name && !isAutoGeneratedName u then
                rhsSet := rhsSet.insert u
        let rhsConsts := (rhsSet.toList.map Name.toString).toArray.qsort (· < ·)
        let stmtStr := prettyExprCompact info.type 1500
        let dJson := Json.mkObj [
          ("record_type", Json.str "def"),
          ("module", Json.str modNameStr),
          ("name", Json.str name.toString),
          ("decl_index", toJson declIdx),
          ("kind", Json.str dKind),
          ("statement", Json.str stmtStr),
          ("constants", Json.arr (typeConsts.map Json.str)),
          ("rhs_constants", Json.arr (rhsConsts.map Json.str)),
          ("module_imports", directImportsJson)
        ]
        hOut.putStrLn (Json.compress dJson)
        defCount := defCount + 1

      | .opaqueInfo info =>
        let typeConsts := nonAutoConstsOfExpr name info.type
        let rhsConsts := nonAutoConstsOfExpr name info.value
        let stmtStr := prettyExprCompact info.type 1500
        let dJson := Json.mkObj [
          ("record_type", Json.str "def"),
          ("module", Json.str modNameStr),
          ("name", Json.str name.toString),
          ("decl_index", toJson declIdx),
          ("kind", Json.str "opaque"),
          ("statement", Json.str stmtStr),
          ("constants", Json.arr (typeConsts.map Json.str)),
          ("rhs_constants", Json.arr (rhsConsts.map Json.str)),
          ("module_imports", directImportsJson)
        ]
        hOut.putStrLn (Json.compress dJson)
        defCount := defCount + 1

      | _ => pure ()

    let elapsedMs := (← IO.monoMsNow) - t0
    let vmHwmKb ← readVmHwmKb
    let summaryJson := Json.mkObj [
      ("record_type", Json.str "module_summary"),
      ("module", Json.str modNameStr),
      ("olean_parts", toJson parts.size),
      ("imported_modules", toJson env.header.moduleNames.size),
      ("direct_imports", directImportsJson),
      ("module_constants", toJson modConstants.size),
      ("extracted_theorems", toJson thmCount),
      ("extracted_defs", toJson defCount),
      ("extracted_have_steps", toJson haveCount),
      ("skipped_sorry_theorems", toJson skippedSorry),
      ("skipped_instances", toJson skippedInstances),
      ("elapsed_ms", toJson elapsedMs),
      ("vm_hwm_kb", toJson vmHwmKb)
    ]
    hOut.putStrLn (Json.compress summaryJson)

private unsafe def dumpTacticMetaConstants (modules : Array String) (hOut : IO.FS.Handle) : IO Unit := do
  let mut seen : NameSet := {}
  for modNameStr in modules do
    let modName := modNameStr.toName
    let mFile ← findOLean modName
    let mut fnames := #[mFile]
    let sFile := OLeanLevel.server.adjustFileName mFile
    if (← sFile.pathExists) then
      fnames := fnames.push sFile
      let pFile := OLeanLevel.private.adjustFileName mFile
      if (← pFile.pathExists) then
        fnames := fnames.push pFile
    let parts ← readModuleDataParts fnames
    for partPair in parts do
      let partMod := partPair.1
      for name in partMod.constNames do
        if !isAutoGeneratedName name && !seen.contains name then
          seen := seen.insert name
          let recJson := Json.mkObj [
            ("name", Json.str name.toString),
            ("module", Json.str modNameStr)
          ]
          hOut.putStrLn (Json.compress recJson)

end TeachExtract

unsafe def main (args : List String) : IO Unit := do
  initSearchPath (← findSysroot)
  let mut outPath : String := ""
  let mut modulesFile : String := ""
  let mut dumpTacticMeta : Bool := false
  let mut extractHaves : Bool := false
  let mut maxNodes : Nat := 1024
  let mut maxHaves : Nat := 128
  let mut modules : Array String := #[]
  let mut i : Nat := 0
  let argv := args.toArray
  while i < argv.size do
    let a := argv[i]!
    if a == "--out" && i + 1 < argv.size then
      outPath := argv[i + 1]!
      i := i + 2
    else if a == "--modules-file" && i + 1 < argv.size then
      modulesFile := argv[i + 1]!
      i := i + 2
    else if a == "--dump-tactic-meta-constants" then
      dumpTacticMeta := true
      i := i + 1
    else if a == "--extract-haves" then
      extractHaves := true
      i := i + 1
    else if a == "--max-nodes" && i + 1 < argv.size then
      maxNodes := (argv[i + 1]!).toNat?.getD 1024
      i := i + 2
    else if a == "--max-haves" && i + 1 < argv.size then
      maxHaves := (argv[i + 1]!).toNat?.getD 128
      i := i + 2
    else
      modules := modules.push a
      i := i + 1
  if !modulesFile.isEmpty then
    let txt ← IO.FS.readFile modulesFile
    for rawLine in txt.splitOn "\n" do
      let s := String.ofList (rawLine.toList.filter (fun c => !c.isWhitespace))
      if !s.isEmpty then
        modules := modules.push s
  if outPath.isEmpty then
    throw <| IO.userError "missing --out <jsonl_path>"
  if modules.isEmpty then
    throw <| IO.userError "no target modules specified"
  let hOut ← IO.FS.Handle.mk outPath .write
  if dumpTacticMeta then
    TeachExtract.dumpTacticMetaConstants modules hOut
  else
    for m in modules do
      TeachExtract.extractOneModule m extractHaves maxNodes maxHaves hOut
  hOut.flush
'''


# ---------------------------------------------------------------------------
# LEAN_PATH Discovery & Module Enumeration (Read-Only Cache Access)
# ---------------------------------------------------------------------------
def resolve_lean_toolchain_bin(toolchain: str = "leanprover--lean4---v4.37.0") -> Path:
    """Locate the Lean 4.37.0 executable without mutating any cache."""
    cand = Path.home() / ".elan" / "toolchains" / toolchain / "bin" / "lean"
    if cand.is_file():
        return cand
    elan_bin = Path.home() / ".elan" / "bin" / "lean"
    if elan_bin.is_file():
        return elan_bin
    which_lean = shutil.which("lean")
    if which_lean:
        return Path(which_lean)
    raise TeachExtractError(f"Lean v4.37.0 executable not found (checked {toolchain} and PATH)")


def build_readonly_lean_path(base_lake_dir: Path) -> str:
    """Collect read-only `*/lib/lean` directories under `base_lake_dir` for LEAN_PATH."""
    base_lake_dir = base_lake_dir.resolve()
    if not base_lake_dir.is_dir():
        raise TeachExtractError(f"base-lake cache directory does not exist: {base_lake_dir.name}")
    lean_dirs: list[str] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        rp = p.resolve()
        if rp.is_dir() and rp not in seen:
            seen.add(rp)
            lean_dirs.append(str(rp))

    _add(base_lake_dir / "build" / "lib" / "lean")
    pkg_root = base_lake_dir / "packages"
    if pkg_root.is_dir():
        for pkg in sorted(pkg_root.iterdir()):
            if not pkg.is_dir():
                continue
            for sub in (
                pkg / ".lake" / "build" / "lib" / "lean",
                pkg / "isa" / ".lake" / "build" / "lib" / "lean",
                pkg / "silicon" / ".lake" / "build" / "lib" / "lean",
            ):
                _add(sub)
    if not lean_dirs:
        raise TeachExtractError("no lib/lean directories found under base-lake cache")
    return os.pathsep.join(lean_dirs)


def classify_module_library(module_name: str) -> str:
    """Return top-level library classification (`PhysProof`, `TauCeti`, `Mathlib`, or `Other`)."""
    head = module_name.split(".", 1)[0]
    if head in ALLOWED_LIBRARIES:
        return head
    return "Other"


def discover_modules_in_cache(
    base_lake_dir: Path,
    libraries: Sequence[str] = ("PhysProof", "TauCeti", "Mathlib"),
) -> list[str]:
    """Enumerate sorted allowed module names from read-only `.olean` trees.

    Automatically excludes `PhysProof.Validation.*` and includes `PhysProof.ThirdParty.*`.
    """
    for lib in libraries:
        if lib not in ALLOWED_LIBRARIES:
            raise TeachExtractError(f"unsupported library {lib!r}; expected subset of {sorted(ALLOWED_LIBRARIES)}")

    found: set[str] = set()
    search_roots: list[tuple[str, Path]] = []
    if "PhysProof" in libraries:
        search_roots.append(("PhysProof", base_lake_dir / "build" / "lib" / "lean" / "PhysProof"))
    if "TauCeti" in libraries:
        search_roots.append(("TauCeti", base_lake_dir / "packages" / "TauCeti" / ".lake" / "build" / "lib" / "lean" / "TauCeti"))
    if "Mathlib" in libraries:
        search_roots.append(("Mathlib", base_lake_dir / "packages" / "mathlib" / ".lake" / "build" / "lib" / "lean" / "Mathlib"))

    for lib, root in search_roots:
        if not root.is_dir():
            continue
        for olean in sorted(root.rglob("*.olean")):
            rel = olean.relative_to(root.parent).with_suffix("")
            mod = ".".join(rel.parts)
            if (mod.startswith(f"{lib}.") or mod == lib) and is_module_allowed(mod):
                found.add(mod)
    return sorted(found)


def discover_tactic_meta_modules_in_cache(base_lake_dir: Path) -> list[str]:
    """Enumerate all `Mathlib.Tactic*` and `Mathlib.Meta*` `.olean` module names in read-only cache."""
    mathlib_root = (
        base_lake_dir / "packages" / "mathlib" / ".lake" / "build" / "lib" / "lean" / "Mathlib"
    )
    if not mathlib_root.is_dir():
        return []
    found: set[str] = set()
    for sub_name in ("Tactic", "Meta"):
        top_olean = mathlib_root / f"{sub_name}.olean"
        if top_olean.is_file():
            found.add(f"Mathlib.{sub_name}")
        sub_dir = mathlib_root / sub_name
        if sub_dir.is_dir():
            for olean in sorted(sub_dir.rglob("*.olean")):
                rel = olean.relative_to(mathlib_root.parent).with_suffix("")
                mod = ".".join(rel.parts)
                if is_tactic_meta_module(mod):
                    found.add(mod)
    return sorted(found)


def dump_tactic_meta_constants_live(
    base_lake_dir: Path,
    out_json: Path,
    *,
    run_heavy_script: Path | None = None,
    lean_bin: Path | None = None,
    timeout_s: int = 180,
    batch_size: int = 200,
) -> dict[str, Any]:
    """Scan all `Mathlib.Tactic*` and `Mathlib.Meta*` `.olean` headers via `readModuleDataParts`.

    Avoids importing dependency trees (`importModulesCore` is NOT called), finishes in seconds
    inside the `MemoryMax=12G` cgroup scope, and catches 100% of tactic/meta helpers even when
    defined under non-`Mathlib.Tactic` namespaces (such as `Nat.*` or `Ring.*`).
    """
    modules = discover_tactic_meta_modules_in_cache(base_lake_dir)
    if not modules:
        raise TeachExtractError(
            "no Mathlib.Tactic* or Mathlib.Meta* .olean files found under base-lake cache"
        )
    lean_exe = lean_bin or resolve_lean_toolchain_bin()
    lean_path = build_readonly_lean_path(base_lake_dir)
    tmp_root = Path(os.environ.get("TMPDIR") or (Path.home() / ".cache" / "physproof-r8" / "tmp"))
    tmp_root.mkdir(parents=True, exist_ok=True)

    const_to_module: dict[str, str] = {}
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="r8-teach-tm-", dir=str(tmp_root)) as td:
        td_p = Path(td)
        script_path = td_p / "TeachExtractModule.lean"
        script_path.write_text(LEAN_EXTRACTOR_SOURCE, encoding="utf-8")
        env = os.environ.copy()
        env["PATH"] = f"{lean_exe.parent}{os.pathsep}{env.get('PATH', '')}"
        env["LEAN_PATH"] = lean_path
        env["LEAN_NUM_THREADS"] = "1"
        env["TMPDIR"] = str(tmp_root)

        step = max(1, int(batch_size))
        for b_idx, start in enumerate(range(0, len(modules), step)):
            batch = modules[start : start + step]
            mods_file = td_p / f"modules_{b_idx}.txt"
            mods_file.write_text("\n".join(batch) + "\n", encoding="utf-8")
            tmp_out = td_p / f"tactic_meta_{b_idx}.jsonl"
            argv = build_scoped_tactic_meta_dump_command(
                lean_exe,
                script_path,
                out_jsonl=tmp_out,
                modules_file=mods_file,
                run_heavy_script=run_heavy_script,
            )
            proc = subprocess.run(
                argv,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if proc.returncode != 0 or not tmp_out.is_file():
                combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
                raise TeachExtractError(
                    f"dump_tactic_meta_constants_live failed (rc={proc.returncode}): {combined[-800:]}"
                )
            with tmp_out.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    obj = json.loads(s)
                    nm = str(obj.get("name", "")).strip()
                    md = str(obj.get("module", "")).strip()
                    if nm and is_tactic_meta_module(md) and nm not in const_to_module:
                        const_to_module[nm] = md

    sorted_consts, tm_sha = build_tactic_meta_constant_set(const_to_module=const_to_module)
    payload: dict[str, Any] = {
        "schema": TACTIC_META_CONSTANTS_SCHEMA,
        "kernel_authority": KERNEL_AUTHORITY,
        "epistemic_label": EPISTEMIC_LABEL,
        "tactic_meta_module_prefixes": list(TACTIC_META_MODULE_PREFIXES),
        "scanned_modules_count": len(modules),
        "tactic_meta_constants_count": len(sorted_consts),
        "tactic_meta_constants_sha256": tm_sha,
        "tactic_meta_constants": list(sorted_consts),
        "const_to_module": dict(sorted(const_to_module.items())),
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    assert_zero_pii(text, context="tactic_meta_constants_dump")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_final = out_json.with_name(out_json.name + ".tmp")
    tmp_final.write_text(text, encoding="utf-8")
    os.replace(str(tmp_final), str(out_json))
    return payload


# ---------------------------------------------------------------------------
# Single-Module & Resumable Extraction Runner
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_single_module_live(
    module_name: str,
    *,
    base_lake_dir: Path,
    out_jsonl: Path,
    extract_haves: bool | None = None,
    max_nodes: int = DEFAULT_MAX_EXPR_NODES,
    max_haves: int = DEFAULT_MAX_HAVE_STEPS_PER_THEOREM,
    run_heavy_script: Path | None = None,
    lean_bin: Path | None = None,
    timeout_s: int = 300,
) -> dict[str, Any]:
    """Run the embedded Lean 4.37.0 extractor on one module inside a memory-capped scope."""
    assert_module_allowed(module_name, context="extract_single_module_live")
    if extract_haves is None:
        extract_haves = classify_module_library(module_name) == "PhysProof"

    lean_exe = lean_bin or resolve_lean_toolchain_bin()
    lean_path = build_readonly_lean_path(base_lake_dir)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    tmp_root = Path(os.environ.get("TMPDIR") or (Path.home() / ".cache" / "physproof-r8" / "tmp"))
    tmp_root.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="r8-teach-ext-", dir=str(tmp_root)) as td:
        script_path = Path(td) / "TeachExtractModule.lean"
        script_path.write_text(LEAN_EXTRACTOR_SOURCE, encoding="utf-8")
        tmp_out = Path(td) / "module_out.jsonl"

        argv = build_scoped_extract_command(
            lean_exe,
            script_path,
            out_jsonl=tmp_out,
            modules=[module_name],
            extract_haves=extract_haves,
            max_nodes=max_nodes,
            max_haves=max_haves,
            run_heavy_script=run_heavy_script,
        )

        env = os.environ.copy()
        env["PATH"] = f"{lean_exe.parent}{os.pathsep}{env.get('PATH', '')}"
        env["LEAN_PATH"] = lean_path
        env["LEAN_NUM_THREADS"] = "1"
        env["TMPDIR"] = str(tmp_root)

        proc = subprocess.run(
            argv,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if proc.returncode != 0 or not tmp_out.is_file():
            combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            return {
                "ok": False,
                "module": module_name,
                "returncode": proc.returncode,
                "wall_ms": wall_ms,
                "stderr_tail": combined[-1200:],
            }

        shutil.copyfile(tmp_out, out_jsonl)

    # Parse & validate extracted lines immediately (fail-closed)
    theorems = 0
    defs = 0
    haves = 0
    summary: dict[str, Any] = {}
    with out_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rtype = obj.get("record_type")
            if rtype == "theorem":
                validate_expr_graph(obj["type_graph"], context=f"{module_name}:{obj['name']}")
                assert_no_autogen_leakage(
                    obj["used_theorems_raw"],
                    context=f"{module_name}:{obj['name']}",
                )
                assert_no_sorry_ax(
                    obj["used_theorems_raw"],
                    context=f"{module_name}:{obj['name']}",
                )
                theorems += 1
            elif rtype == "def":
                validate_def_record(obj)
                defs += 1
            elif rtype == "have_step":
                validate_have_step(obj)
                haves += 1
            elif rtype == "module_summary":
                summary = obj

    return {
        "ok": True,
        "module": module_name,
        "library": classify_module_library(module_name),
        "extract_haves": extract_haves,
        "out_file": out_jsonl.name,
        "out_sha256": sha256_file(out_jsonl),
        "theorems": theorems,
        "defs": defs,
        "have_steps": haves,
        "skipped_sorry_theorems": summary.get("skipped_sorry_theorems", 0),
        "skipped_instances": summary.get("skipped_instances", 0),
        "wall_ms": wall_ms,
        "lean_elapsed_ms": summary.get("elapsed_ms", 0),
        "vm_hwm_kb": summary.get("vm_hwm_kb", 0),
        "olean_parts": summary.get("olean_parts", 0),
        "imported_modules": summary.get("imported_modules", 0),
    }


def extract_modules_resumable(
    modules: Sequence[str],
    *,
    base_lake_dir: Path,
    out_dir: Path,
    snapshot_commit: str = SNAPSHOT_COMMIT,
    run_heavy_script: Path | None = None,
    lean_bin: Path | None = None,
    extract_haves_for_physproof: bool = True,
    extract_haves_all: bool = False,
    extract_haves_modules: frozenset[str] | set[str] | None = None,
    max_nodes: int = DEFAULT_MAX_EXPR_NODES,
    max_haves: int = DEFAULT_MAX_HAVE_STEPS_PER_THEOREM,
    timeout_s: int = 300,
) -> dict[str, Any]:
    """Resumable module-by-module extraction driver with per-module checkpoints.

    Supports extracting `have` steps for `PhysProof`, for a pre-reserved held-out
    `Mathlib` reservoir (`extract_haves_modules`), or for all libraries (`extract_haves_all`).
    """
    validate_snapshot_commit(snapshot_commit)
    for mod in modules:
        assert_module_allowed(mod, context="extract_modules_resumable")

    out_dir.mkdir(parents=True, exist_ok=True)
    mods_dir = out_dir / "per_module"
    mods_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "extraction_state.json"

    state: dict[str, Any] = {
        "schema": EXTRACTION_STATE_SCHEMA,
        "physproof_snapshot_commit": snapshot_commit,
        "completed": {},
        "failed": {},
    }
    if state_path.is_file():
        loaded = json.loads(state_path.read_text(encoding="utf-8"))
        if loaded.get("physproof_snapshot_commit") != snapshot_commit:
            raise SnapshotLeakageError(
                f"existing state file snapshot {loaded.get('physproof_snapshot_commit')!r} != {snapshot_commit!r}"
            )
        state = loaded

    for mod in modules:
        safe_name = mod.replace(".", "__") + ".jsonl"
        mod_file = mods_dir / safe_name
        want_haves = (
            extract_haves_all
            or (extract_haves_modules is not None and mod in extract_haves_modules)
            or (extract_haves_for_physproof and classify_module_library(mod) == "PhysProof")
        )
        prev = state["completed"].get(mod)
        if (
            prev
            and mod_file.is_file()
            and sha256_file(mod_file) == prev.get("out_sha256")
            and bool(prev.get("extract_haves", False)) == bool(want_haves)
        ):
            continue

        res = extract_single_module_live(
            mod,
            base_lake_dir=base_lake_dir,
            out_jsonl=mod_file,
            extract_haves=want_haves,
            max_nodes=max_nodes,
            max_haves=max_haves,
            run_heavy_script=run_heavy_script,
            lean_bin=lean_bin,
            timeout_s=timeout_s,
        )
        if res["ok"]:
            state["completed"][mod] = res
            state["failed"].pop(mod, None)
        else:
            state["failed"][mod] = res
        state_path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return state


# ---------------------------------------------------------------------------
# Canonical Dataset Packager & Metadata Validator
# ---------------------------------------------------------------------------
def package_dataset(
    raw_theorem_records: Sequence[Mapping[str, Any]],
    raw_have_records: Sequence[Mapping[str, Any]],
    *,
    out_dir: Path,
    raw_def_records: Sequence[Mapping[str, Any]] = (),
    snapshot_commit: str = SNAPSHOT_COMMIT,
    snapshot_commit_unix_ts: int = SNAPSHOT_COMMIT_UNIX_TS,
    failed_modules: Sequence[str] = (),
    doc_freq_threshold: float = UBIQUITOUS_DOC_FREQ_THRESHOLD,
    min_theorems_for_freq_filter: int = 1,
    frozen_ubiquitous_filter_path: Path | None = None,
    tactic_meta_constants: Iterable[str] = (),
    tactic_meta_constants_path: Path | None = None,
    const_to_module: Mapping[str, str] | None = None,
    provenance: Mapping[str, Any] | None = None,
    allow_unverified_smoke: bool = False,
    max_chunk_bytes: int = MAX_CHUNK_BYTES,
) -> dict[str, Any]:
    """Package validated theorems, defs, and `have` steps into canonical JSONL + chunks.

    Requires verified `olean_provenance` by default (`allow_unverified_smoke=False`).
    Excludes `Mathlib.Tactic.*` and `Mathlib.Meta.*` modules and target premises while
    preserving `used_theorems_with_tactic_helpers` for secondary legacy reporting.
    """
    clean_commit = validate_snapshot_commit(
        snapshot_commit,
        commit_unix_ts=snapshot_commit_unix_ts,
    )
    if provenance is None and not allow_unverified_smoke:
        raise ProvenanceError(
            "canonical dataset packaging requires verified olean_provenance "
            "(pass --physproof-repo or explicit allow_unverified_smoke=True for local smoke tests)"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    checked_thms: list[dict[str, Any]] = []
    modules_seen: set[str] = set()
    for fallback_idx, raw in enumerate(raw_theorem_records):
        rec = dict(raw)
        rec_commit = rec.get("source_commit", clean_commit)
        validate_snapshot_commit(
            rec_commit,
            commit_unix_ts=rec.get("source_commit_unix_ts"),
        )
        name = str(rec.get("name", ""))
        if is_auto_generated_constant(name):
            raise AutogenLeakageError(f"auto-generated theorem declaration emitted as query: {name!r}")
        if rec.get("is_instance") is True:
            raise TeachExtractError(f"typeclass instance leaked into theorem records: {name!r}")
        mod = str(rec["module"])
        assert_module_allowed(mod, context=f"theorem:{name}")
        validate_expr_graph(rec["type_graph"], context=f"theorem:{name}")
        raw_used = list(rec.get("used_theorems_raw", rec.get("used_theorems", [])))
        assert_no_autogen_leakage(raw_used, context=f"theorem:{name}")
        assert_no_sorry_ax(
            raw_used,
            uses_sorry_ax=bool(rec.get("uses_sorry_ax", False)),
            context=f"theorem:{name}",
        )
        decl_idx = rec.get("decl_index", fallback_idx)
        if isinstance(decl_idx, bool) or not isinstance(decl_idx, int) or decl_idx < 0:
            raise ExprGraphValidationError(f"theorem {name} invalid decl_index={decl_idx!r}")
        modules_seen.add(mod)
        rec["decl_index"] = decl_idx
        rec["library"] = rec.get("library") or classify_module_library(mod)
        rec["source_commit"] = clean_commit
        rec["used_theorems_raw"] = sorted(set(raw_used))
        rec["constants"] = sorted(
            set(rec.get("constants") or extract_constants_from_expr_graph(rec["type_graph"]))
        )
        rec["statement"] = str(rec.get("statement") or name)
        rec["module_imports"] = sorted(set(str(x) for x in rec.get("module_imports", ())))
        checked_thms.append(rec)

    ubiq_path = out_dir / "ubiquitous_filter.json"
    if frozen_ubiquitous_filter_path is not None:
        ubiq_dict, ubiq_sha = load_ubiquitous_filter(frozen_ubiquitous_filter_path)
        dropped_set = frozenset(ubiq_dict.get("dropped_all", ()))
        tm_set = frozenset(ubiq_dict.get("tactic_meta_constants", ())) | frozenset(
            build_tactic_meta_constant_set(
                extra_constants=tactic_meta_constants,
                const_to_module=const_to_module,
                olean_dump_path=tactic_meta_constants_path,
            )[0]
        )
        shutil.copyfile(frozen_ubiquitous_filter_path, ubiq_path)
    else:
        ubiq_spec = compute_ubiquitous_filter(
            checked_thms,
            def_records=raw_def_records,
            tactic_meta_constants=tactic_meta_constants,
            const_to_module=const_to_module,
            olean_dump_path=tactic_meta_constants_path,
            doc_freq_threshold=doc_freq_threshold,
            min_theorems_for_freq_filter=min_theorems_for_freq_filter,
        )
        ubiq_dict = ubiq_spec.to_dict()
        ubiq_sha = save_ubiquitous_filter(ubiq_spec, ubiq_path)
        dropped_set = frozenset(ubiq_spec.dropped_all)
        tm_set = frozenset(ubiq_spec.tactic_meta_constants)

    legacy_dropped_set = CORE_UBIQUITOUS_PRIMITIVES | frozenset(ubiq_dict.get("freq_dropped", ()))
    total_filtered_premises = 0
    total_with_tactic_helpers_premises = 0
    total_tactic_meta_dropped = 0

    final_thms: list[dict[str, Any]] = []
    for rec in checked_thms:
        filtered = apply_ubiquitous_filter(
            rec["used_theorems_raw"],
            dropped_set,
            tactic_meta_constants=tm_set,
            const_to_module=const_to_module,
            context=f"theorem:{rec['name']}",
        )
        with_tactic_helpers = sorted(
            {c for c in rec["used_theorems_raw"] if c not in legacy_dropped_set}
        )
        dropped_tm_count = max(0, len(with_tactic_helpers) - len(filtered))
        total_filtered_premises += len(filtered)
        total_with_tactic_helpers_premises += len(with_tactic_helpers)
        total_tactic_meta_dropped += dropped_tm_count
        final_thms.append(
            {
                "library": rec["library"],
                "module": rec["module"],
                "name": rec["name"],
                "decl_index": rec["decl_index"],
                "decl_kind": rec.get("decl_kind", "thm"),
                "is_instance": False,
                "source_commit": clean_commit,
                "statement": rec["statement"],
                "constants": rec["constants"],
                "module_imports": rec["module_imports"],
                "type_graph": rec["type_graph"],
                "used_theorems": filtered,
                "used_theorems_with_tactic_helpers": with_tactic_helpers,
                "tactic_meta_dropped_count": dropped_tm_count,
                "used_theorems_unfiltered_count": len(rec["used_theorems_raw"]),
                "looked_through_autogen_count": len(rec.get("looked_through_autogen", ())),
            }
        )
    final_thms.sort(key=lambda r: (r["library"], r["module"], r["name"]))

    final_defs: list[dict[str, Any]] = []
    for fallback_d_idx, raw_d in enumerate(raw_def_records):
        rec_d = dict(raw_d)
        if "decl_index" not in rec_d:
            rec_d["decl_index"] = fallback_d_idx
        rec_commit = rec_d.get("source_commit", clean_commit)
        validate_snapshot_commit(
            rec_commit,
            commit_unix_ts=rec_d.get("source_commit_unix_ts"),
        )
        vd = validate_def_record(rec_d)
        vd["source_commit"] = clean_commit
        vd["module_imports"] = sorted(set(str(x) for x in vd.get("module_imports", ())))
        modules_seen.add(str(vd["module"]))
        final_defs.append(vd)
    final_defs.sort(key=lambda r: (r["library"], r["module"], r["name"]))

    final_haves: list[dict[str, Any]] = []
    for raw_h in raw_have_records:
        rec_h = dict(raw_h)
        rec_commit = rec_h.get("source_commit", clean_commit)
        validate_snapshot_commit(
            rec_commit,
            commit_unix_ts=rec_h.get("source_commit_unix_ts"),
        )
        validated_h = validate_have_step(
            rec_h,
            dropped_ubiquitous=dropped_set,
            tactic_meta_constants=tm_set,
            const_to_module=const_to_module,
        )
        validated_h["source_commit"] = clean_commit
        validated_h.pop("record_type", None)
        modules_seen.add(str(validated_h["module"]))
        final_haves.append(validated_h)
    final_haves.sort(key=lambda r: (r["module"], r["parent_theorem"], int(r["step_index"])))

    thms_path = out_dir / "theorems.jsonl"
    defs_path = out_dir / "defs.jsonl"
    haves_path = out_dir / "have_steps.jsonl"
    thms_bytes = "".join(
        json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in final_thms
    ).encode("utf-8")
    defs_bytes = "".join(
        json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in final_defs
    ).encode("utf-8")
    haves_bytes = "".join(
        json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in final_haves
    ).encode("utf-8")
    thms_path.write_bytes(thms_bytes)
    defs_path.write_bytes(defs_bytes)
    haves_path.write_bytes(haves_bytes)

    thms_sha = sha256_bytes(thms_bytes)
    defs_sha = sha256_bytes(defs_bytes)
    haves_sha = sha256_bytes(haves_bytes)
    canonical_sha = sha256_bytes(
        (
            f"{SCHEMA_VERSION}\n{clean_commit}\n"
            f"theorems.jsonl:{thms_sha}\n"
            f"defs.jsonl:{defs_sha}\n"
            f"have_steps.jsonl:{haves_sha}\n"
            f"ubiquitous_filter.json:{ubiq_sha}\n"
        ).encode("utf-8")
    )

    chunks_dir = out_dir / "chunks"
    thms_chunks = chunk_file(thms_path, chunks_dir / "theorems", max_chunk_bytes=max_chunk_bytes)
    defs_chunks = chunk_file(defs_path, chunks_dir / "defs", max_chunk_bytes=max_chunk_bytes)
    haves_chunks = chunk_file(haves_path, chunks_dir / "have_steps", max_chunk_bytes=max_chunk_bytes)

    metadata: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "kernel_authority": KERNEL_AUTHORITY,
        "epistemic_label": EPISTEMIC_LABEL,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "physproof_snapshot_commit": clean_commit,
        "physproof_snapshot_commit_iso": SNAPSHOT_COMMIT_ISO,
        "physproof_snapshot_commit_unix_ts": SNAPSHOT_COMMIT_UNIX_TS,
        "lake_manifest_sha256": SNAPSHOT_LAKE_MANIFEST_SHA256,
        "excluded_module_prefixes": list(EXCLUDED_MODULE_PREFIXES),
        "tactic_meta_module_prefixes": list(TACTIC_META_MODULE_PREFIXES),
        "tactic_meta_constants_count": int(ubiq_dict.get("tactic_meta_constants_count", 0)),
        "tactic_meta_constants_sha256": str(ubiq_dict.get("tactic_meta_constants_sha256", "")),
        "total_used_theorems_filtered": total_filtered_premises,
        "total_used_theorems_with_tactic_helpers": total_with_tactic_helpers_premises,
        "total_tactic_meta_premises_dropped": total_tactic_meta_dropped,
        "thirdparty_included": True,
        "total_modules": len(modules_seen),
        "failed_modules_count": len(failed_modules),
        "failed_modules": sorted(str(m) for m in failed_modules),
        "total_theorems": len(final_thms),
        "total_defs": len(final_defs),
        "total_have_steps": len(final_haves),
        "have_steps_with_premises": sum(
            1 for h in final_haves if len(h["used_theorems_in_have_proof"]) > 0
        ),
        "libraries": dict(sorted(Counter(r["library"] for r in final_thms).items())),
        "ubiquitous_filter": ubiq_dict,
        "ubiquitous_filter_sha256": ubiq_sha,
        "theorems_jsonl_bytes": len(thms_bytes),
        "theorems_jsonl_sha256": thms_sha,
        "defs_jsonl_bytes": len(defs_bytes),
        "defs_jsonl_sha256": defs_sha,
        "have_steps_jsonl_bytes": len(haves_bytes),
        "have_steps_jsonl_sha256": haves_sha,
        "canonical_dataset_sha256": canonical_sha,
        "max_chunk_bytes": max_chunk_bytes,
        "theorems_chunk_count": thms_chunks["chunk_count"],
        "defs_chunk_count": defs_chunks["chunk_count"],
        "have_steps_chunk_count": haves_chunks["chunk_count"],
    }
    if provenance is not None:
        metadata["olean_provenance"] = dict(provenance)
    else:
        metadata["unverified_smoke"] = True

    validate_dataset_metadata(metadata, allow_unverified_smoke=allow_unverified_smoke)
    meta_path = out_dir / "dataset_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata


def validate_dataset_metadata(
    metadata: Mapping[str, Any],
    *,
    allow_unverified_smoke: bool = False,
) -> None:
    """Fail-closed metadata validator enforcing epistemic, snapshot, provenance, and PII invariants."""
    if metadata.get("schema") != SCHEMA_VERSION:
        raise TeachExtractError(f"unexpected metadata schema: {metadata.get('schema')!r}")
    if metadata.get("kernel_authority") != KERNEL_AUTHORITY:
        raise TeachExtractError(
            f"kernel_authority must be 0, got {metadata.get('kernel_authority')!r}"
        )
    if metadata.get("epistemic_label") != EPISTEMIC_LABEL:
        raise TeachExtractError(
            f"epistemic_label must be {EPISTEMIC_LABEL!r}, got {metadata.get('epistemic_label')!r}"
        )
    if metadata.get("autonomous_rsi_default_enabled") is not False:
        raise TeachExtractError("autonomous_rsi_default_enabled must remain False")

    validate_snapshot_commit(
        str(metadata.get("physproof_snapshot_commit", "")),
        commit_unix_ts=metadata.get("physproof_snapshot_commit_unix_ts"),
    )

    prov = metadata.get("olean_provenance")
    if not allow_unverified_smoke:
        if not isinstance(prov, Mapping) or prov.get("schema") != PROVENANCE_SCHEMA:
            raise ProvenanceError(
                "dataset_metadata missing verified olean_provenance "
                "(pass allow_unverified_smoke=True only for local smoke checks)"
            )
        if prov.get("physproof_commit") != metadata.get("physproof_snapshot_commit"):
            raise ProvenanceError("olean_provenance.physproof_commit disagrees with snapshot commit")
        if prov.get("lake_manifest_sha256") != SNAPSHOT_LAKE_MANIFEST_SHA256:
            raise ProvenanceError("olean_provenance.lake_manifest_sha256 disagrees with pinned manifest")
        if int(prov.get("orphan_olean_count", -1)) != 0:
            raise ProvenanceError("olean_provenance reports nonzero or missing orphan_olean_count")

    uf = metadata.get("ubiquitous_filter")
    if not isinstance(uf, Mapping):
        raise TeachExtractError("metadata missing ubiquitous_filter")
    core = set(uf.get("core_primitives", ()))
    if not CORE_UBIQUITOUS_PRIMITIVES.issubset(core):
        missing = sorted(CORE_UBIQUITOUS_PRIMITIVES - core)
        raise TeachExtractError(f"ubiquitous_filter missing core primitives: {missing[:5]}")
    if float(uf.get("doc_freq_threshold", -1.0)) != UBIQUITOUS_DOC_FREQ_THRESHOLD:
        raise TeachExtractError(
            f"ubiquitous_filter doc_freq_threshold must be {UBIQUITOUS_DOC_FREQ_THRESHOLD}"
        )
    uf_sha = str(metadata.get("ubiquitous_filter_sha256", ""))
    if not _SHA256_HEX_RE.match(uf_sha):
        raise TeachExtractError(f"invalid ubiquitous_filter_sha256: {uf_sha!r}")
    tm_prefs = set(uf.get("tactic_meta_module_prefixes", ()))
    if not set(TACTIC_META_MODULE_PREFIXES).issubset(tm_prefs):
        raise TeachExtractError(
            f"ubiquitous_filter missing tactic_meta_module_prefixes {list(TACTIC_META_MODULE_PREFIXES)}"
        )
    tm_sha = str(uf.get("tactic_meta_constants_sha256", ""))
    if not _SHA256_HEX_RE.match(tm_sha):
        raise TeachExtractError(f"invalid tactic_meta_constants_sha256: {tm_sha!r}")

    max_cb = metadata.get("max_chunk_bytes")
    if isinstance(max_cb, bool) or not isinstance(max_cb, int) or max_cb <= 0 or max_cb > MAX_CHUNK_BYTES:
        raise ChunkIntegrityError(
            f"max_chunk_bytes={max_cb!r} must be in 1..{MAX_CHUNK_BYTES}"
        )

    serialized = json.dumps(dict(metadata), sort_keys=True)
    assert_zero_pii(serialized, context="r8_teach_dataset_metadata")


def load_per_module_records(
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Collect raw theorem, def & `have`-step records from completed per-module JSONLs."""
    state_path = out_dir / "extraction_state.json"
    if not state_path.is_file():
        raise TeachExtractError(f"missing extraction_state.json in {out_dir.name}")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    mods_dir = out_dir / "per_module"
    theorems: list[dict[str, Any]] = []
    defs: list[dict[str, Any]] = []
    haves: list[dict[str, Any]] = []
    for mod, info in sorted(state.get("completed", {}).items()):
        p = mods_dir / info["out_file"]
        if not p.is_file() or sha256_file(p) != info["out_sha256"]:
            raise ChunkIntegrityError(f"per-module JSONL missing or hash mismatch for {mod}")
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                rtype = obj.get("record_type")
                if rtype == "theorem":
                    theorems.append(obj)
                elif rtype == "def":
                    defs.append(obj)
                elif rtype == "have_step":
                    haves.append(obj)
    failed = sorted(state.get("failed", {}).keys())
    return theorems, defs, haves, failed


# ---------------------------------------------------------------------------
# <= 8 MiB Chunker & Fail-Closed Verified Reassembler
# ---------------------------------------------------------------------------
def chunk_file(
    source_path: Path,
    chunks_dir: Path,
    *,
    max_chunk_bytes: int = MAX_CHUNK_BYTES,
) -> dict[str, Any]:
    """Split `source_path` into chunks of strictly `<= max_chunk_bytes` + SHA-256 manifest."""
    if isinstance(max_chunk_bytes, bool) or not isinstance(max_chunk_bytes, int):
        raise ChunkIntegrityError(f"max_chunk_bytes must be int, got {max_chunk_bytes!r}")
    if max_chunk_bytes <= 0 or max_chunk_bytes > MAX_CHUNK_BYTES:
        raise ChunkIntegrityError(
            f"max_chunk_bytes={max_chunk_bytes} out of allowed range 1..{MAX_CHUNK_BYTES}"
        )
    if not source_path.is_file():
        raise ChunkIntegrityError(f"source file not found: {source_path.name}")

    chunks_dir.mkdir(parents=True, exist_ok=True)
    for old in chunks_dir.glob("chunk_*.part"):
        old.unlink()

    src_hasher = hashlib.sha256()
    total_size = 0
    chunk_entries: list[dict[str, Any]] = []

    with source_path.open("rb") as fh:
        idx = 0
        while True:
            buf = fh.read(max_chunk_bytes)
            if not buf:
                break
            src_hasher.update(buf)
            total_size += len(buf)
            cname = f"chunk_{idx:05d}.part"
            cpath = chunks_dir / cname
            cpath.write_bytes(buf)
            chunk_entries.append(
                {
                    "index": idx,
                    "filename": cname,
                    "size_bytes": len(buf),
                    "sha256": sha256_bytes(buf),
                }
            )
            idx += 1

    if not chunk_entries:
        cname = "chunk_00000.part"
        (chunks_dir / cname).write_bytes(b"")
        chunk_entries.append(
            {
                "index": 0,
                "filename": cname,
                "size_bytes": 0,
                "sha256": sha256_bytes(b""),
            }
        )

    manifest: dict[str, Any] = {
        "schema": CHUNKS_MANIFEST_SCHEMA,
        "source_filename": source_path.name,
        "source_size_bytes": total_size,
        "source_sha256": src_hasher.hexdigest(),
        "max_chunk_bytes": max_chunk_bytes,
        "chunk_count": len(chunk_entries),
        "chunks": chunk_entries,
    }
    manifest_path = chunks_dir / "chunks_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify_and_reassemble_chunks(
    chunks_dir: Path,
    out_path: Path,
    *,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Verify every chunk size + SHA-256 and reassemble deterministically (fail-closed)."""
    mpath = manifest_path or (chunks_dir / "chunks_manifest.json")
    if not mpath.is_file():
        raise ChunkIntegrityError(f"missing chunks manifest: {mpath.name}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if manifest.get("schema") != CHUNKS_MANIFEST_SCHEMA:
        raise ChunkIntegrityError(f"unexpected chunks manifest schema: {manifest.get('schema')!r}")

    max_cb = manifest.get("max_chunk_bytes")
    if isinstance(max_cb, bool) or not isinstance(max_cb, int) or max_cb <= 0 or max_cb > MAX_CHUNK_BYTES:
        raise ChunkIntegrityError(f"invalid max_chunk_bytes in manifest: {max_cb!r}")

    chunks = manifest.get("chunks")
    if not isinstance(chunks, list) or len(chunks) != manifest.get("chunk_count") or len(chunks) == 0:
        raise ChunkIntegrityError("manifest chunk list missing or chunk_count mismatch")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_name(out_path.name + ".reassemble.tmp")
    full_hasher = hashlib.sha256()
    total_written = 0

    try:
        with tmp_out.open("wb") as out_fh:
            for expected_idx, entry in enumerate(chunks):
                if entry.get("index") != expected_idx:
                    raise ChunkIntegrityError(
                        f"non-contiguous chunk index {entry.get('index')!r} != {expected_idx}"
                    )
                fname = str(entry.get("filename", ""))
                if not fname or "/" in fname or "\\" in fname or ".." in fname:
                    raise ChunkIntegrityError(f"unsafe chunk filename: {fname!r}")
                cpath = chunks_dir / fname
                if not cpath.is_file():
                    raise ChunkIntegrityError(f"missing chunk file: {fname}")
                raw = cpath.read_bytes()
                if len(raw) > max_cb:
                    raise ChunkIntegrityError(
                        f"chunk {fname} size {len(raw)} exceeds max_chunk_bytes={max_cb}"
                    )
                if len(raw) != entry.get("size_bytes"):
                    raise ChunkIntegrityError(
                        f"chunk {fname} size mismatch ({len(raw)} != {entry.get('size_bytes')})"
                    )
                actual_sha = sha256_bytes(raw)
                if actual_sha != entry.get("sha256"):
                    raise ChunkIntegrityError(
                        f"chunk {fname} SHA-256 mismatch ({actual_sha} != {entry.get('sha256')})"
                    )
                out_fh.write(raw)
                full_hasher.update(raw)
                total_written += len(raw)

        if total_written != manifest.get("source_size_bytes"):
            raise ChunkIntegrityError(
                f"reassembled size mismatch ({total_written} != {manifest.get('source_size_bytes')})"
            )
        actual_full_sha = full_hasher.hexdigest()
        if actual_full_sha != manifest.get("source_sha256"):
            raise ChunkIntegrityError(
                f"reassembled SHA-256 mismatch ({actual_full_sha} != {manifest.get('source_sha256')})"
            )
        tmp_out.replace(out_path)
    except Exception:
        if tmp_out.exists():
            tmp_out.unlink()
        raise

    return {
        "ok": True,
        "source_filename": manifest["source_filename"],
        "reassembled_size_bytes": total_written,
        "reassembled_sha256": actual_full_sha,
        "chunk_count": len(chunks),
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def _default_base_lake() -> Path:
    return Path.home() / ".cache" / "physproof-r6" / "base-lake"


def _default_out_dir() -> Path:
    return Path.home() / ".cache" / "physproof-r8" / "teach-data"


def _default_run_heavy() -> Path | None:
    cand = Path.home() / ".cache" / "physproof-r8" / "run-heavy.sh"
    return cand if cand.is_file() else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Round 8 TEACH-1 module-by-module Lean 4.37.0 premise, def & have-step extractor"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract", help="Extract theorems, defs & have-steps module-by-module and package")
    p_ext.add_argument("--module", action="append", default=[], help="Target Lean module name (repeatable)")
    p_ext.add_argument(
        "--libraries",
        nargs="+",
        default=None,
        choices=sorted(ALLOWED_LIBRARIES),
        help="Discover all allowed modules for listed libraries when --module is omitted",
    )
    p_ext.add_argument("--limit", type=int, default=0, help="Optional cap on number of modules")
    p_ext.add_argument("--base-lake", type=Path, default=_default_base_lake())
    p_ext.add_argument("--physproof-repo", type=Path, default=None, help="PhysProof checkout for mandatory provenance lock")
    p_ext.add_argument("--allow-unverified-smoke", action="store_true", help="Explicit opt-out from provenance lock for local smoke only")
    p_ext.add_argument("--out-dir", type=Path, default=_default_out_dir())
    p_ext.add_argument("--run-heavy", type=Path, default=_default_run_heavy())
    p_ext.add_argument("--snapshot-commit", default=SNAPSHOT_COMMIT)
    p_ext.add_argument("--extract-haves-all", action="store_true", help="Extract have-steps for Mathlib/TauCeti too")
    p_ext.add_argument("--max-nodes", type=int, default=DEFAULT_MAX_EXPR_NODES)
    p_ext.add_argument("--max-haves", type=int, default=DEFAULT_MAX_HAVE_STEPS_PER_THEOREM)
    p_ext.add_argument("--min-theorems-freq", type=int, default=100)
    p_ext.add_argument("--ubiquitous-filter-json", type=Path, default=None)
    p_ext.add_argument("--tactic-meta-constants", type=Path, default=None)
    p_ext.add_argument("--timeout-s", type=int, default=300)
    p_ext.add_argument("--no-package", action="store_true")

    p_pkg = sub.add_parser("package", help="Package completed per-module JSONLs into canonical dataset + chunks")
    p_pkg.add_argument("--out-dir", type=Path, default=_default_out_dir())
    p_pkg.add_argument("--physproof-repo", type=Path, default=None)
    p_pkg.add_argument("--allow-unverified-smoke", action="store_true")
    p_pkg.add_argument("--base-lake", type=Path, default=_default_base_lake())
    p_pkg.add_argument("--snapshot-commit", default=SNAPSHOT_COMMIT)
    p_pkg.add_argument("--min-theorems-freq", type=int, default=100)
    p_pkg.add_argument("--ubiquitous-filter-json", type=Path, default=None)
    p_pkg.add_argument("--tactic-meta-constants", type=Path, default=None)
    p_pkg.add_argument("--max-chunk-bytes", type=int, default=MAX_CHUNK_BYTES)

    p_tm = sub.add_parser(
        "dump-tactic-meta-constants",
        help="Fast .olean header scan dumping all constants defined in Mathlib.Tactic* and Mathlib.Meta*",
    )
    p_tm.add_argument("--base-lake", type=Path, default=_default_base_lake())
    p_tm.add_argument("--out-json", type=Path, required=True)
    p_tm.add_argument("--run-heavy", type=Path, default=_default_run_heavy())
    p_tm.add_argument("--batch-size", type=int, default=200)
    p_tm.add_argument("--timeout-s", type=int, default=180)

    p_prov = sub.add_parser("verify-provenance", help="Verify PhysProof commit + lake-manifest.json + base-lake .oleans")
    p_prov.add_argument("--physproof-repo", type=Path, required=True)
    p_prov.add_argument("--base-lake", type=Path, default=_default_base_lake())
    p_prov.add_argument("--require-fresh", action="store_true")

    p_ver = sub.add_parser("verify-chunks", help="Verify and reassemble <=8 MiB dataset chunks")
    p_ver.add_argument("--chunks-dir", type=Path, required=True)
    p_ver.add_argument("--out-file", type=Path, required=True)

    args = parser.parse_args(argv)

    if args.cmd == "dump-tactic-meta-constants":
        res = dump_tactic_meta_constants_live(
            args.base_lake,
            args.out_json,
            run_heavy_script=args.run_heavy,
            timeout_s=args.timeout_s,
            batch_size=args.batch_size,
        )
        summary = {k: v for k, v in res.items() if k not in ("tactic_meta_constants", "const_to_module")}
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.cmd == "verify-provenance":
        prov = verify_olean_provenance(
            args.physproof_repo,
            args.base_lake,
            require_olean_not_older_than_source=args.require_fresh,
        )
        print(json.dumps(prov, indent=2))
        return 0

    if args.cmd == "extract":
        if args.physproof_repo is None and not args.allow_unverified_smoke:
            raise ProvenanceError(
                "extract requires --physproof-repo for canonical provenance verification "
                "(pass --allow-unverified-smoke only for local smoke tests)"
            )
        modules: list[str] = list(args.module)
        if not modules:
            libs = args.libraries or ["PhysProof"]
            modules = discover_modules_in_cache(args.base_lake, libs)
        if args.limit > 0:
            modules = modules[: args.limit]
        prov: dict[str, Any] | None = None
        if args.physproof_repo is not None:
            prov = verify_olean_provenance(
                args.physproof_repo,
                args.base_lake,
                expected_commit=args.snapshot_commit,
                sample_modules=modules[:50],
            )
        state = extract_modules_resumable(
            modules,
            base_lake_dir=args.base_lake,
            out_dir=args.out_dir,
            snapshot_commit=args.snapshot_commit,
            run_heavy_script=args.run_heavy,
            extract_haves_all=args.extract_haves_all,
            max_nodes=args.max_nodes,
            max_haves=args.max_haves,
            timeout_s=args.timeout_s,
        )
        print(
            json.dumps(
                {
                    "completed_modules": len(state["completed"]),
                    "failed_modules": len(state["failed"]),
                    "failed_names": sorted(state["failed"].keys()),
                },
                indent=2,
            )
        )
        if not args.no_package:
            thms, defs, haves, failed = load_per_module_records(args.out_dir)
            meta = package_dataset(
                thms,
                haves,
                raw_def_records=defs,
                out_dir=args.out_dir,
                snapshot_commit=args.snapshot_commit,
                failed_modules=failed,
                min_theorems_for_freq_filter=args.min_theorems_freq,
                frozen_ubiquitous_filter_path=args.ubiquitous_filter_json,
                tactic_meta_constants_path=args.tactic_meta_constants,
                provenance=prov,
                allow_unverified_smoke=args.allow_unverified_smoke,
            )
            print(json.dumps(meta, indent=2))
        return 0 if not state["failed"] else 1

    if args.cmd == "package":
        if args.physproof_repo is None and not args.allow_unverified_smoke:
            raise ProvenanceError(
                "package requires --physproof-repo for canonical provenance verification "
                "(pass --allow-unverified-smoke only for local smoke tests)"
            )
        prov = None
        if args.physproof_repo is not None:
            prov = verify_olean_provenance(
                args.physproof_repo,
                args.base_lake,
                expected_commit=args.snapshot_commit,
            )
        thms, defs, haves, failed = load_per_module_records(args.out_dir)
        meta = package_dataset(
            thms,
            haves,
            raw_def_records=defs,
            out_dir=args.out_dir,
            snapshot_commit=args.snapshot_commit,
            failed_modules=failed,
            min_theorems_for_freq_filter=args.min_theorems_freq,
            frozen_ubiquitous_filter_path=args.ubiquitous_filter_json,
            tactic_meta_constants_path=args.tactic_meta_constants,
            provenance=prov,
            allow_unverified_smoke=args.allow_unverified_smoke,
            max_chunk_bytes=args.max_chunk_bytes,
        )
        print(json.dumps(meta, indent=2))
        return 0

    if args.cmd == "verify-chunks":
        res = verify_and_reassemble_chunks(args.chunks_dir, args.out_file)
        print(json.dumps(res, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
