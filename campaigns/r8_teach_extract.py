#!/usr/bin/env python3
"""Round 8 TEACH-1: Module-by-Module Lean 4.37.0 Premise & `have`-Step Extractor.

Extracts deterministic premise-selection training datasets from prebuilt Lean 4
(`leanprover/lean4:v4.37.0`) `.olean` / `.olean.private` files across `PhysProof`,
`TauCeti`, and `Mathlib`, strictly module-by-module at `.exported` import level
inside a `MemoryMax=12G` / `MemorySwapMax=0` cgroup scope (preventing whole-library
24 GB OOMs).

Architecture & Non-Negotiable Invariants:
  - Pure Python >= 3.10 standard library (`pyproject.toml` dependencies == `[]`).
  - Zero kernel authority (`KERNEL_AUTHORITY == 0`, Class C off-kernel data
    extraction pipeline; `EPISTEMIC_LABEL == "computed_not_proved"`).
  - Autonomous RSI remains off by default (`AUTONOMOUS_RSI_DEFAULT_ENABLED == False`).
  - Snapshot cut fixed at `PhysProof` commit `1ab3fce0f79c294402562f657bef16579d23e6bf`.
    Training records from any post-snapshot commit are rejected fail-closed.
  - Prebuilt `.olean` caches are read-only; extracted datasets stay strictly local
    under `~/.cache/physproof-r8/teach-data/` and are never committed.
  - Auto-generated Lean constants (`._proof_`, `.eq_<n>`, `.match_<n>`, `.recOn`,
    `.casesOn`, `.brecOn`, `.noConfusion`, `.below`, `_private`, `.mk.injEq`,
    compiler `aux`) are looked through recursively and NEVER emitted as answers.
  - Fixed ubiquitous-lemma filter drops the 29 pre-registered core kernel/logic
    primitives PLUS every constant appearing in strictly `> 5%` of snapshot theorems.
  - Dataset files are chunked to `<= 8 MiB` with per-chunk SHA-256 manifests and
    fail-closed reassembly verification for Colab transfer.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

from guards.pple_receipt import assert_zero_pii

# ---------------------------------------------------------------------------
# Frozen Pre-Registered Constants
# ---------------------------------------------------------------------------
SCHEMA_VERSION = "physproof-r8-teach-extract/v1"
CHUNKS_MANIFEST_SCHEMA = "physproof-r8-teach-chunks/v1"
EXTRACTION_STATE_SCHEMA = "physproof-r8-teach-state/v1"

SNAPSHOT_COMMIT = "1ab3fce0f79c294402562f657bef16579d23e6bf"
SNAPSHOT_COMMIT_ISO = "2027-01-01T11:42:34-08:00"
SNAPSHOT_COMMIT_UNIX_TS = 1798832554

KERNEL_AUTHORITY = 0
EPISTEMIC_LABEL = "computed_not_proved"
AUTONOMOUS_RSI_DEFAULT_ENABLED = False

MAX_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB hard upper bound per Colab upload chunk
DEFAULT_MEMORY_MAX_GIB = 12
DEFAULT_MEMORY_MAX = f"{DEFAULT_MEMORY_MAX_GIB}G"
DEFAULT_MEMORY_SWAP_MAX = "0"
DEFAULT_MAX_EXPR_NODES = 1024
DEFAULT_MAX_HAVE_STEPS_PER_THEOREM = 128
UBIQUITOUS_DOC_FREQ_THRESHOLD = 0.05  # > 5% of all theorems in snapshot

ALLOWED_LIBRARIES: frozenset[str] = frozenset({"PhysProof", "TauCeti", "Mathlib"})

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
)

_AUTOGEN_COMPONENT_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"^eq_(?:\d+|def|unfold)$"),
    re.compile(r"^match_\d+$"),
    re.compile(r"^aux_?\d+$"),
)

_MEMORY_MAX_RE = re.compile(r"^(\d+)([KMGTP]?)$", re.IGNORECASE)
_COMMIT_HEX_RE = re.compile(r"^[0-9a-f]{40}$")


# ---------------------------------------------------------------------------
# Fail-Closed Exceptions
# ---------------------------------------------------------------------------
class TeachExtractError(ValueError):
    """Base error for TEACH-1 extraction and packaging fail-closed guards."""


class AutogenLeakageError(TeachExtractError):
    """Raised if a Lean auto-generated constant leaks into emitted answers."""


class SnapshotLeakageError(TeachExtractError):
    """Raised if training data references a missing or post-snapshot commit."""


class MemoryScopeViolationError(TeachExtractError):
    """Raised if a local Lean extraction invocation lacks a valid MemoryMax scope."""


class ChunkIntegrityError(TeachExtractError):
    """Raised if dataset chunking, manifest validation, or reassembly fails."""


class ExprGraphValidationError(TeachExtractError):
    """Raised if a serialized Lean Expr graph or have-step record is malformed."""


# ---------------------------------------------------------------------------
# Auto-Generated Constant Detection & Pure-Python Look-Through Reference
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
    cycle detection and bounded step budget) and never emits auto-generated
    constants as target answers.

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
    return out_answers, sorted(looked_through)


# ---------------------------------------------------------------------------
# Fixed Ubiquitous-Lemma Filter
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class UbiquitousFilterSpec:
    core_primitives: tuple[str, ...]
    doc_freq_threshold: float
    total_theorems: int
    min_theorems_for_freq_filter: int
    freq_filter_applied: bool
    freq_dropped: tuple[str, ...]
    dropped_all: tuple[str, ...]
    top_doc_freqs: tuple[tuple[str, int], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "core_primitives": list(self.core_primitives),
            "core_primitives_count": len(self.core_primitives),
            "doc_freq_threshold": self.doc_freq_threshold,
            "total_theorems": self.total_theorems,
            "min_theorems_for_freq_filter": self.min_theorems_for_freq_filter,
            "freq_filter_applied": self.freq_filter_applied,
            "freq_dropped": list(self.freq_dropped),
            "freq_dropped_count": len(self.freq_dropped),
            "total_dropped_count": len(self.dropped_all),
            "top_doc_freqs": [{"name": n, "doc_freq": c} for n, c in self.top_doc_freqs],
        }


def compute_ubiquitous_filter(
    theorem_records: Sequence[Mapping[str, Any]],
    *,
    doc_freq_threshold: float = UBIQUITOUS_DOC_FREQ_THRESHOLD,
    min_theorems_for_freq_filter: int = 1,
) -> UbiquitousFilterSpec:
    """Compute the deterministic ubiquitous-lemma filter from a theorem snapshot.

    Drops:
      1. Every constant in `CORE_UBIQUITOUS_PRIMITIVES`, AND
      2. Every constant appearing in strictly `> doc_freq_threshold` (default `> 5%`)
         of all theorems in `theorem_records` (when `len(theorem_records) >= min_theorems_for_freq_filter`).
    """
    if not (0.0 < doc_freq_threshold <= 1.0):
        raise TeachExtractError(
            f"doc_freq_threshold must be in (0, 1], got {doc_freq_threshold!r}"
        )
    total = len(theorem_records)
    counts: Counter[str] = Counter()
    for rec in theorem_records:
        raw_used = rec.get("used_theorems_raw", rec.get("used_theorems", ()))
        assert_no_autogen_leakage(
            raw_used,
            context=f"ubiquitous_scan:{rec.get('name', 'unknown')}",
        )
        for c in set(raw_used):
            if c not in CORE_UBIQUITOUS_PRIMITIVES:
                counts[c] += 1

    freq_applied = total >= min_theorems_for_freq_filter and total > 0
    if freq_applied:
        freq_dropped = sorted(
            c for c, cnt in counts.items() if (cnt / total) > doc_freq_threshold
        )
    else:
        freq_dropped = []

    dropped_all = sorted(CORE_UBIQUITOUS_PRIMITIVES | set(freq_dropped))
    top_df = tuple(
        sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:25]
    )
    return UbiquitousFilterSpec(
        core_primitives=tuple(sorted(CORE_UBIQUITOUS_PRIMITIVES)),
        doc_freq_threshold=doc_freq_threshold,
        total_theorems=total,
        min_theorems_for_freq_filter=min_theorems_for_freq_filter,
        freq_filter_applied=freq_applied,
        freq_dropped=tuple(freq_dropped),
        dropped_all=tuple(dropped_all),
        top_doc_freqs=top_df,
    )


def apply_ubiquitous_filter(
    answers: Sequence[str],
    dropped_set: frozenset[str] | set[str],
    *,
    context: str = "filtered_answers",
) -> list[str]:
    """Filter ubiquitous lemmas and enforce zero auto-generated leakage."""
    assert_no_autogen_leakage(answers, context=context)
    return sorted({c for c in answers if c not in dropped_set})


# ---------------------------------------------------------------------------
# Structured Lean `Expr` Graph & `have`-Step Validation + Name-Hidden Ablation
# ---------------------------------------------------------------------------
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


def anonymize_expr_graph(graph: Mapping[str, Any]) -> dict[str, Any]:
    """Strip all constant/type identifiers for the all-names-hidden ablation.

    Preserves exact graph topology, edge types, de Bruijn indices, sort levels,
    binder info, and equality of repeated constants inside the graph by assigning
    deterministic local anonymous tokens `C0`, `C1`, ... in preorder appearance.
    """
    validate_expr_graph(graph, context="anonymize_expr_graph")
    name_map: dict[str, str] = {}

    def anon(raw: str) -> str:
        if raw not in name_map:
            name_map[raw] = f"C{len(name_map)}"
        return name_map[raw]

    new_nodes: list[dict[str, Any]] = []
    for node in graph["nodes"]:
        copy = dict(node)
        if copy["kind"] == "const":
            copy["name"] = anon(copy["name"])
        elif copy["kind"] == "proj":
            copy["type_name"] = anon(copy["type_name"])
        elif copy["kind"] == "fvar" and "name" in copy:
            copy["name"] = anon(str(copy["name"]))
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


def validate_have_step(
    step: Mapping[str, Any],
    *,
    dropped_ubiquitous: frozenset[str] | set[str] | None = None,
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
    if isinstance(step_idx, bool) or not isinstance(step_idx, int) or step_idx < 0:
        raise ExprGraphValidationError(f"have_step invalid step_index={step_idx!r}")
    if have_kind not in ALLOWED_HAVE_KINDS:
        raise ExprGraphValidationError(f"have_step invalid have_kind={have_kind!r}")

    ctx_count = step.get("local_ctx_binders_count", 0)
    if isinstance(ctx_count, bool) or not isinstance(ctx_count, int) or ctx_count < 0:
        raise ExprGraphValidationError(f"have_step invalid local_ctx_binders_count={ctx_count!r}")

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

    used_filtered = (
        apply_ubiquitous_filter(raw_used, dropped_ubiquitous, context=f"have_step:{parent}[{step_idx}]")
        if dropped_ubiquitous is not None
        else sorted(set(raw_used))
    )

    out = dict(step)
    out["used_theorems_in_have_proof"] = used_filtered
    return out


# ---------------------------------------------------------------------------
# Snapshot Provenance Guard (Reject Post-Snapshot Training Leakage)
# ---------------------------------------------------------------------------
def validate_snapshot_commit(
    commit_hash: str,
    *,
    expected_snapshot: str = SNAPSHOT_COMMIT,
    commit_unix_ts: int | None = None,
    physproof_repo: Path | None = None,
) -> str:
    """Fail-closed guard: reject missing, mismatched, or post-snapshot commits.

    Training data MUST come strictly from `expected_snapshot` (or an ancestor
    explicitly checked when `physproof_repo` is given and `commit_hash == expected_snapshot`).
    Any commit strictly newer than `SNAPSHOT_COMMIT_UNIX_TS` or not equal to
    `expected_snapshot` raises `SnapshotLeakageError`.
    """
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


# ---------------------------------------------------------------------------
# Memory-Scope Command Builder & Fail-Closed Guard
# ---------------------------------------------------------------------------
def _parse_memory_limit_bytes(val: str) -> int:
    m = _MEMORY_MAX_RE.match(val.strip())
    if not m:
        raise MemoryScopeViolationError(f"invalid MemoryMax syntax: {val!r}")
    num = int(m.group(1))
    unit = m.group(2).upper()
    scale = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4, "P": 1024**5}[unit]
    return num * scale


def validate_memory_scoped_command(
    argv: Sequence[str],
    *,
    max_memory_gib: int = DEFAULT_MEMORY_MAX_GIB,
) -> None:
    """Fail-closed guard: require explicit `MemoryMax<=12G` + `MemorySwapMax=0` scope.

    Accepts either:
      1. Direct `systemd-run --user --scope -p MemoryMax=<N>G -p MemorySwapMax=0 ...`, or
      2. A wrapper script (such as `~/.cache/physproof-r8/run-heavy.sh`) whose
         executable text explicitly invokes `systemd-run --user --scope` with
         `MemoryMax=<N>G` (<= `max_memory_gib`) and `MemorySwapMax=0`.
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
        if _check_systemd_tokens(script_text.split()):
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
          comp.startsWith "_elided" || comp.startsWith "_match_" then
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
  -- Reserve slot first so preorder DFS node IDs are strictly contiguous 0..N-1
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
      let sId ← serializeExprAux structExpr
      pushEdge idx sId "proj_struct"
      pure <| Json.mkObj [
        ("id", toJson idx), ("kind", Json.str "proj"),
        ("type_name", Json.str typeName.toString), ("idx", toJson pIdx)
      ]
    | .mdata _ inner =>
      -- unreachable due to consumeMData
      let innerId ← serializeExprAux inner
      return innerId

  modify fun s =>
    let nodes' := s.nodes.set! idx nodeJson
    let memo' := if !e.hasLooseBVars && !s.truncated then s.closedMemo.insert e idx else s.closedMemo
    { s with nodes := nodes', closedMemo := memo' }
  return idx

private def serializeExprGraph (e : Expr) (maxNodes : Nat := 1024) : Json :=
  let (_, st) := (serializeExprAux e).run { maxNodes := maxNodes }
  Json.mkObj [
    ("root", toJson (0 : Nat)),
    ("node_count", toJson st.nodes.size),
    ("edge_count", toJson st.edges.size),
    ("truncated", Json.bool st.truncated),
    ("nodes", Json.arr st.nodes),
    ("edges", Json.arr st.edges)
  ]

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
  while steps < 64 do
    steps := steps + 1
    match cur with
    | .forallE _ _ body _ => cur := body.consumeMData
    | .letE _ _ _ body _ => cur := body.consumeMData
    | .sort .zero => return true
    | _ => return false
  return false

private partial def isPropType (modConstants : Std.HashMap Name ConstantInfo)
    (env : Environment) (localCtx : Array (Name × Expr × Bool))
    (ty0 : Expr) (fuel : Nat := 10) : Bool :=
  if fuel == 0 then false
  else
    let e := ty0.consumeMData
    match e with
    | .forallE bn dom body _ =>
      isPropType modConstants env (localCtx.push (bn, dom, false)) body (fuel - 1)
    | .letE bn dom _ body _ =>
      isPropType modConstants env (localCtx.push (bn, dom, false)) body (fuel - 1)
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
          isPropType modConstants env localCtx args[1]! (fuel - 1)
        else if c == ``ite && args.size >= 4 then
          isPropType modConstants env localCtx args[3]! (fuel - 1)
        else if c == ``dite && args.size >= 4 then
          match args[3]!.consumeMData with
          | .lam bn dom body _ =>
            isPropType modConstants env (localCtx.push (bn, dom, false)) body (fuel - 1)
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
                  -- Unfold Prop-returning abbrev/predicate definition applied to args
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
                      return isPropType modConstants env localCtx v (fuel - 1)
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
  while steps < 32 do
    steps := steps + 1
    match cur with
    | .lam bn dom body _ =>
      ctx := ctx.push (bn, dom, false)
      cur := body.consumeMData
    | _ => break
  return isPropType modConstants env ctx cur 8

private def isPremiseCandidate (modConstants : Std.HashMap Name ConstantInfo)
    (env : Environment) (c : Name) : Bool :=
  match lookupConst modConstants env c with
  | some (.thmInfo _) => true
  | some (.axiomInfo a) => isPropType modConstants env #[] a.type
  | some (.defnInfo d) => isPropType modConstants env #[] d.type
  | _ => false

private def resolveUsedTheorems (modConstants : Std.HashMap Name ConstantInfo)
    (env : Environment) (selfName : Name) (e : Expr) : Array String × Array String := Id.run do
  let mut queue : Array Name := e.getUsedConstants
  let mut visited : NameSet := {}
  let mut used : NameSet := {}
  let mut looked : NameSet := {}
  let mut steps : Nat := 0
  while !queue.isEmpty && steps < 4096 do
    let c := queue.back!
    queue := queue.pop
    if visited.contains c || c == selfName then
      continue
    visited := visited.insert c
    steps := steps + 1
    if isAutoGeneratedName c then
      looked := looked.insert c
      if let some ci := lookupConst modConstants env c then
        if let some val := ci.value? then
          for u in val.getUsedConstants do
            if !visited.contains u then
              queue := queue.push u
    else
      if isPremiseCandidate modConstants env c then
        used := used.insert c
  let usedArr := (used.toList.map Name.toString).toArray.qsort (· < ·)
  let lookedArr := (looked.toList.map Name.toString).toArray.qsort (· < ·)
  return (usedArr, lookedArr)

private def isSigDomProof (sigIsPropVar : Array Bool) (modConstants : Std.HashMap Name ConstantInfo)
    (env : Environment) (dom0 : Expr) : Bool := Id.run do
  let mut cur := dom0.consumeMData
  let mut depth : Nat := 0
  let mut steps : Nat := 0
  while steps < 32 do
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
    return isPropType modConstants env #[] cur 6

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
          isPropType modConstants env localCtx args[i]! 6
        else
          -- Check motive : ... -> Sort u instantiated to a Prop-returning lambda
          let recDomEndsInSort : Bool := Id.run do
            let mut d := domC
            let mut k : Nat := 0
            while k < 16 do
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
    (env : Environment) (selfName : Name) (maxNodes maxHaves : Nat)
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
    collectHaveStepsAux modConstants env selfName maxNodes maxHaves
      (localCtx.push (bn, ty, p)) body (depth - 1)
  | .letE bn ty val body _ =>
    let p := isPropType modConstants env localCtx ty
    if p then
      let (usedThms, _) := resolveUsedTheorems modConstants env selfName val
      let stNow ← get
      let recItem : HaveStepRecord := {
        stepIndex := stNow.steps.size
        haveKind := "letE"
        localCtxSize := localCtx.size
        localHyps := buildLocalHypsJson localCtx maxHypNodes 12
        goalGraph := serializeExprGraph ty maxNodes
        usedTheorems := usedThms
      }
      modify fun s => { s with steps := s.steps.push recItem }
      collectHaveStepsAux modConstants env selfName maxNodes maxHaves
        localCtx val (depth - 1)
      collectHaveStepsAux modConstants env selfName maxNodes maxHaves
        (localCtx.push (bn, ty, true)) body (depth - 1)
    else
      collectHaveStepsAux modConstants env selfName maxNodes maxHaves
        (localCtx.push (bn, ty, false)) body (depth - 1)
  | .app fn arg =>
    match fn.consumeMData with
    | .lam bn ty body _ =>
      let p := isPropType modConstants env localCtx ty
      if p then
        let (usedThms, _) := resolveUsedTheorems modConstants env selfName arg
        let stNow ← get
        let recItem : HaveStepRecord := {
          stepIndex := stNow.steps.size
          haveKind := "app_lam"
          localCtxSize := localCtx.size
          localHyps := buildLocalHypsJson localCtx maxHypNodes 12
          goalGraph := serializeExprGraph ty maxNodes
          usedTheorems := usedThms
        }
        modify fun s => { s with steps := s.steps.push recItem }
        collectHaveStepsAux modConstants env selfName maxNodes maxHaves
          localCtx arg (depth - 1)
        collectHaveStepsAux modConstants env selfName maxNodes maxHaves
          (localCtx.push (bn, ty, true)) body (depth - 1)
      else
        collectHaveStepsAux modConstants env selfName maxNodes maxHaves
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
            let (usedThms, _) := resolveUsedTheorems modConstants env selfName val
            let stNow ← get
            let recItem : HaveStepRecord := {
              stepIndex := stNow.steps.size
              haveKind := "letFun"
              localCtxSize := localCtx.size
              localHyps := buildLocalHypsJson localCtx maxHypNodes 12
              goalGraph := serializeExprGraph ty maxNodes
              usedTheorems := usedThms
            }
            modify fun s => { s with steps := s.steps.push recItem }
            collectHaveStepsAux modConstants env selfName maxNodes maxHaves
              localCtx val (depth - 1)
            collectHaveStepsAux modConstants env selfName maxNodes maxHaves
              (localCtx.push (bn, ty, true)) body (depth - 1)
          else
            collectHaveStepsAux modConstants env selfName maxNodes maxHaves
              (localCtx.push (bn, ty, false)) body (depth - 1)
        | _ => pure ()
      else
        let mask := proofArgMask modConstants env localCtx head args
        for i in [:args.size] do
          let sCur ← get
          if mask[i]! && sCur.steps.size < maxHaves && sCur.walkCount < sCur.maxWalkSteps then
            collectHaveStepsAux modConstants env selfName maxNodes maxHaves
              localCtx args[i]! (depth - 1)
  | _ => pure ()

private def collectHaveSteps (modConstants : Std.HashMap Name ConstantInfo)
    (env : Environment) (selfName : Name) (maxNodes maxHaves : Nat)
    (val : Expr) : Array HaveStepRecord :=
  let (_, st) := (collectHaveStepsAux modConstants env selfName maxNodes maxHaves #[] val 192).run {}
  st.steps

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

private def extractOneModule (modNameStr : String) (extractHaves : Bool)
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
    let (_, s) ← importModulesCore mod0.imports (globalLevel := .exported) |>.run
    let env ← finalizeImport s mod0.imports {} 0 false false (level := .exported) (isModule := true)
    let mut modConstants : Std.HashMap Name ConstantInfo := {}
    for partPair in parts do
      let partMod := partPair.1
      for name in partMod.constNames, ci in partMod.constants do
        modConstants := modConstants.insert name ci

    let sortedEntries := modConstants.toList.toArray.qsort (fun a b => a.1.toString < b.1.toString)
    let mut thmCount : Nat := 0
    let mut haveCount : Nat := 0

    for (name, ci) in sortedEntries do
      if isAutoGeneratedName name then
        continue
      let (declKind?, ty, val?) : Option String × Expr × Option Expr :=
        match ci with
        | .thmInfo info => (some "thm", info.type, some info.value)
        | .defnInfo info =>
          if isPropType modConstants env #[] info.type then
            (some "defn_prop", info.type, some info.value)
          else
            (none, info.type, none)
        | _ => (none, ci.type, none)
      match declKind?, val? with
      | some declKind, some val =>
        let typeGraph := serializeExprGraph ty maxNodes
        let (usedThms, lookedAuto) := resolveUsedTheorems modConstants env name val
        let recJson := Json.mkObj [
          ("record_type", Json.str "theorem"),
          ("module", Json.str modNameStr),
          ("name", Json.str name.toString),
          ("decl_kind", Json.str declKind),
          ("type_graph", typeGraph),
          ("used_theorems_raw", Json.arr (usedThms.map Json.str)),
          ("looked_through_autogen", Json.arr (lookedAuto.map Json.str))
        ]
        hOut.putStrLn (Json.compress recJson)
        thmCount := thmCount + 1

        if extractHaves && declKind == "thm" then
          let steps := collectHaveSteps modConstants env name maxNodes maxHaves val
          for st in steps do
            let hJson := Json.mkObj [
              ("record_type", Json.str "have_step"),
              ("module", Json.str modNameStr),
              ("parent_theorem", Json.str name.toString),
              ("step_index", toJson st.stepIndex),
              ("have_kind", Json.str st.haveKind),
              ("local_ctx_binders_count", toJson st.localCtxSize),
              ("local_hyps_exprs", Json.arr st.localHyps),
              ("have_goal_type_expr", st.goalGraph),
              ("used_theorems_in_have_proof", Json.arr (st.usedTheorems.map Json.str))
            ]
            hOut.putStrLn (Json.compress hJson)
            haveCount := haveCount + 1
      | _, _ => pure ()

    let elapsedMs := (← IO.monoMsNow) - t0
    let vmHwmKb ← readVmHwmKb
    let summaryJson := Json.mkObj [
      ("record_type", Json.str "module_summary"),
      ("module", Json.str modNameStr),
      ("olean_parts", toJson parts.size),
      ("imported_modules", toJson env.header.moduleNames.size),
      ("module_constants", toJson modConstants.size),
      ("extracted_theorems", toJson thmCount),
      ("extracted_have_steps", toJson haveCount),
      ("elapsed_ms", toJson elapsedMs),
      ("vm_hwm_kb", toJson vmHwmKb)
    ]
    hOut.putStrLn (Json.compress summaryJson)

end TeachExtract

unsafe def main (args : List String) : IO Unit := do
  initSearchPath (← findSysroot)
  let mut outPath : String := ""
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
  if outPath.isEmpty then
    throw <| IO.userError "missing --out <jsonl_path>"
  if modules.isEmpty then
    throw <| IO.userError "no target modules specified"
  let hOut ← IO.FS.Handle.mk outPath .write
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
    """Enumerate sorted module names for requested libraries from read-only `.olean` trees."""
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
            if mod.startswith(f"{lib}.") or mod == lib:
                found.add(mod)
    return sorted(found)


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

        # Atomic move into final per-module output path
        shutil.copyfile(tmp_out, out_jsonl)

    # Parse & validate extracted lines immediately (fail-closed)
    theorems = 0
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
                theorems += 1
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
        "have_steps": haves,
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
    max_nodes: int = DEFAULT_MAX_EXPR_NODES,
    max_haves: int = DEFAULT_MAX_HAVE_STEPS_PER_THEOREM,
    timeout_s: int = 300,
) -> dict[str, Any]:
    """Resumable module-by-module extraction driver with per-module checkpoints."""
    validate_snapshot_commit(snapshot_commit)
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
        prev = state["completed"].get(mod)
        if prev and mod_file.is_file() and sha256_file(mod_file) == prev.get("out_sha256"):
            continue

        extract_haves = extract_haves_for_physproof and classify_module_library(mod) == "PhysProof"
        res = extract_single_module_live(
            mod,
            base_lake_dir=base_lake_dir,
            out_jsonl=mod_file,
            extract_haves=extract_haves,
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
    snapshot_commit: str = SNAPSHOT_COMMIT,
    snapshot_commit_unix_ts: int = SNAPSHOT_COMMIT_UNIX_TS,
    failed_modules: Sequence[str] = (),
    doc_freq_threshold: float = UBIQUITOUS_DOC_FREQ_THRESHOLD,
    min_theorems_for_freq_filter: int = 1,
    max_chunk_bytes: int = MAX_CHUNK_BYTES,
) -> dict[str, Any]:
    """Package validated theorems and `have` steps into canonical JSONL + chunks."""
    clean_commit = validate_snapshot_commit(
        snapshot_commit,
        commit_unix_ts=snapshot_commit_unix_ts,
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    # Validate each record's commit pin & structure before computing frequencies
    checked_thms: list[dict[str, Any]] = []
    modules_seen: set[str] = set()
    for raw in raw_theorem_records:
        rec = dict(raw)
        rec_commit = rec.get("source_commit", clean_commit)
        validate_snapshot_commit(
            rec_commit,
            commit_unix_ts=rec.get("source_commit_unix_ts"),
        )
        name = rec.get("name", "")
        if is_auto_generated_constant(name):
            raise AutogenLeakageError(f"auto-generated theorem declaration emitted as query: {name!r}")
        validate_expr_graph(rec["type_graph"], context=f"theorem:{name}")
        raw_used = list(rec.get("used_theorems_raw", rec.get("used_theorems", [])))
        assert_no_autogen_leakage(raw_used, context=f"theorem:{name}")
        mod = str(rec["module"])
        modules_seen.add(mod)
        rec["library"] = rec.get("library") or classify_module_library(mod)
        rec["source_commit"] = clean_commit
        rec["used_theorems_raw"] = sorted(set(raw_used))
        checked_thms.append(rec)

    ubiq = compute_ubiquitous_filter(
        checked_thms,
        doc_freq_threshold=doc_freq_threshold,
        min_theorems_for_freq_filter=min_theorems_for_freq_filter,
    )
    dropped_set = frozenset(ubiq.dropped_all)

    final_thms: list[dict[str, Any]] = []
    for rec in checked_thms:
        filtered = apply_ubiquitous_filter(
            rec["used_theorems_raw"],
            dropped_set,
            context=f"theorem:{rec['name']}",
        )
        final_thms.append(
            {
                "library": rec["library"],
                "module": rec["module"],
                "name": rec["name"],
                "decl_kind": rec.get("decl_kind", "thm"),
                "source_commit": clean_commit,
                "type_graph": rec["type_graph"],
                "used_theorems": filtered,
                "used_theorems_unfiltered_count": len(rec["used_theorems_raw"]),
                "looked_through_autogen_count": len(rec.get("looked_through_autogen", ())),
            }
        )
    final_thms.sort(key=lambda r: (r["library"], r["module"], r["name"]))

    final_haves: list[dict[str, Any]] = []
    for raw_h in raw_have_records:
        rec_h = dict(raw_h)
        rec_commit = rec_h.get("source_commit", clean_commit)
        validate_snapshot_commit(
            rec_commit,
            commit_unix_ts=rec_h.get("source_commit_unix_ts"),
        )
        validated_h = validate_have_step(rec_h, dropped_ubiquitous=dropped_set)
        validated_h["source_commit"] = clean_commit
        validated_h.pop("record_type", None)
        modules_seen.add(str(validated_h["module"]))
        final_haves.append(validated_h)
    final_haves.sort(key=lambda r: (r["module"], r["parent_theorem"], int(r["step_index"])))

    thms_path = out_dir / "theorems.jsonl"
    haves_path = out_dir / "have_steps.jsonl"
    thms_bytes = "".join(
        json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in final_thms
    ).encode("utf-8")
    haves_bytes = "".join(
        json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in final_haves
    ).encode("utf-8")
    thms_path.write_bytes(thms_bytes)
    haves_path.write_bytes(haves_bytes)

    thms_sha = sha256_bytes(thms_bytes)
    haves_sha = sha256_bytes(haves_bytes)
    canonical_sha = sha256_bytes(
        f"{SCHEMA_VERSION}\n{clean_commit}\ntheorems.jsonl:{thms_sha}\nhave_steps.jsonl:{haves_sha}\n".encode("utf-8")
    )

    chunks_dir = out_dir / "chunks"
    thms_chunks = chunk_file(
        thms_path,
        chunks_dir / "theorems",
        max_chunk_bytes=max_chunk_bytes,
    )
    haves_chunks = chunk_file(
        haves_path,
        chunks_dir / "have_steps",
        max_chunk_bytes=max_chunk_bytes,
    )

    metadata: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "kernel_authority": KERNEL_AUTHORITY,
        "epistemic_label": EPISTEMIC_LABEL,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "physproof_snapshot_commit": clean_commit,
        "physproof_snapshot_commit_iso": SNAPSHOT_COMMIT_ISO,
        "physproof_snapshot_commit_unix_ts": SNAPSHOT_COMMIT_UNIX_TS,
        "total_modules": len(modules_seen),
        "failed_modules_count": len(failed_modules),
        "failed_modules": sorted(str(m) for m in failed_modules),
        "total_theorems": len(final_thms),
        "total_have_steps": len(final_haves),
        "have_steps_with_premises": sum(
            1 for h in final_haves if len(h["used_theorems_in_have_proof"]) > 0
        ),
        "libraries": dict(sorted(Counter(r["library"] for r in final_thms).items())),
        "ubiquitous_filter": ubiq.to_dict(),
        "theorems_jsonl_bytes": len(thms_bytes),
        "theorems_jsonl_sha256": thms_sha,
        "have_steps_jsonl_bytes": len(haves_bytes),
        "have_steps_jsonl_sha256": haves_sha,
        "canonical_dataset_sha256": canonical_sha,
        "max_chunk_bytes": max_chunk_bytes,
        "theorems_chunk_count": thms_chunks["chunk_count"],
        "have_steps_chunk_count": haves_chunks["chunk_count"],
    }

    validate_dataset_metadata(metadata)
    meta_path = out_dir / "dataset_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata


def validate_dataset_metadata(metadata: Mapping[str, Any]) -> None:
    """Fail-closed metadata validator enforcing epistemic, snapshot, and PII invariants."""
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

    max_cb = metadata.get("max_chunk_bytes")
    if isinstance(max_cb, bool) or not isinstance(max_cb, int) or max_cb <= 0 or max_cb > MAX_CHUNK_BYTES:
        raise ChunkIntegrityError(
            f"max_chunk_bytes={max_cb!r} must be in 1..{MAX_CHUNK_BYTES}"
        )

    serialized = json.dumps(dict(metadata), sort_keys=True)
    assert_zero_pii(serialized, context="r8_teach_dataset_metadata")


def load_per_module_records(out_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Collect raw theorem & `have`-step records from completed per-module JSONL files."""
    state_path = out_dir / "extraction_state.json"
    if not state_path.is_file():
        raise TeachExtractError(f"missing extraction_state.json in {out_dir.name}")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    mods_dir = out_dir / "per_module"
    theorems: list[dict[str, Any]] = []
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
                elif rtype == "have_step":
                    haves.append(obj)
    failed = sorted(state.get("failed", {}).keys())
    return theorems, haves, failed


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
    # Remove any stale chunk files before writing fresh deterministic chunks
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

    # Handle 0-byte empty file cleanly (e.g., Mathlib run with 0 PhysProof have_steps)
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
        description="Round 8 TEACH-1 module-by-module Lean 4.37.0 premise & have-step extractor"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract", help="Extract theorems & have-steps module-by-module and package")
    p_ext.add_argument("--module", action="append", default=[], help="Target Lean module name (repeatable)")
    p_ext.add_argument(
        "--libraries",
        nargs="+",
        default=None,
        choices=sorted(ALLOWED_LIBRARIES),
        help="Discover all modules for listed libraries when --module is omitted",
    )
    p_ext.add_argument("--limit", type=int, default=0, help="Optional cap on number of modules")
    p_ext.add_argument("--base-lake", type=Path, default=_default_base_lake())
    p_ext.add_argument("--out-dir", type=Path, default=_default_out_dir())
    p_ext.add_argument("--run-heavy", type=Path, default=_default_run_heavy())
    p_ext.add_argument("--snapshot-commit", default=SNAPSHOT_COMMIT)
    p_ext.add_argument("--max-nodes", type=int, default=DEFAULT_MAX_EXPR_NODES)
    p_ext.add_argument("--max-haves", type=int, default=DEFAULT_MAX_HAVE_STEPS_PER_THEOREM)
    p_ext.add_argument("--min-theorems-freq", type=int, default=100)
    p_ext.add_argument("--timeout-s", type=int, default=300)
    p_ext.add_argument("--no-package", action="store_true")

    p_pkg = sub.add_parser("package", help="Package completed per-module JSONLs into canonical dataset + chunks")
    p_pkg.add_argument("--out-dir", type=Path, default=_default_out_dir())
    p_pkg.add_argument("--snapshot-commit", default=SNAPSHOT_COMMIT)
    p_pkg.add_argument("--min-theorems-freq", type=int, default=100)
    p_pkg.add_argument("--max-chunk-bytes", type=int, default=MAX_CHUNK_BYTES)

    p_ver = sub.add_parser("verify-chunks", help="Verify and reassemble <=8 MiB dataset chunks")
    p_ver.add_argument("--chunks-dir", type=Path, required=True)
    p_ver.add_argument("--out-file", type=Path, required=True)

    args = parser.parse_args(argv)

    if args.cmd == "extract":
        modules: list[str] = list(args.module)
        if not modules:
            libs = args.libraries or ["PhysProof"]
            modules = discover_modules_in_cache(args.base_lake, libs)
        if args.limit > 0:
            modules = modules[: args.limit]
        state = extract_modules_resumable(
            modules,
            base_lake_dir=args.base_lake,
            out_dir=args.out_dir,
            snapshot_commit=args.snapshot_commit,
            run_heavy_script=args.run_heavy,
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
            thms, haves, failed = load_per_module_records(args.out_dir)
            meta = package_dataset(
                thms,
                haves,
                out_dir=args.out_dir,
                snapshot_commit=args.snapshot_commit,
                failed_modules=failed,
                min_theorems_for_freq_filter=args.min_theorems_freq,
            )
            print(json.dumps(meta, indent=2))
        return 0 if not state["failed"] else 1

    if args.cmd == "package":
        thms, haves, failed = load_per_module_records(args.out_dir)
        meta = package_dataset(
            thms,
            haves,
            out_dir=args.out_dir,
            snapshot_commit=args.snapshot_commit,
            failed_modules=failed,
            min_theorems_for_freq_filter=args.min_theorems_freq,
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
