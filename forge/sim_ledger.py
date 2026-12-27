#!/usr/bin/env python3
"""Continual RSI Self-Improvement Memory (`ForgeSIM`) Ledger & Evolve/Held-Out Firewall.

Implements `arXiv:2611.18856v2` §3.2–3.3 & Appendix A (`Eq. 2`–`Eq. 3`) as a pure
Python >= 3.10 standard-library module (`schema: "physproof-forge-sim/v1"`,
`KERNEL_AUTHORITY == 0`):

  1. Problem-indexed causal memory `(c_i, [(a_ij, o_ij, p_ij)])` with deterministic
     duplicate root-cause consolidation (`merge_duplicate_root_causes` -> `aliases`)
     and cross-session transfer provenance (`carried_from`).
  2. Two-phase pre-commit prediction manifest (`stage_attempt` -> `commit_attempt_outcome`)
     that locks non-empty `predicted_targets`, validates `policy_model` via
     `guards.model_policy.assert_physproof_model_allowed`, computes `fixed`, `missed`,
     and anti-forgetting `source_regressions`, and NEVER drops failed or reverted
     attempts (`P8` persistence principle).
  3. Fail-closed TCB self-modification firewall blocking any `touched_components`
     touching `guards/*`, `TRUST.md`, `Linter.lean`, `RootGates.lean`, `metal/tcb/*`,
     or `guards.rsi_guard.is_immutable_path(...)`.
  4. Deterministic SHA-256 stratified 50/50 `X_evolve` / `X_heldout` split firewall
     (`partition_evolve_heldout`) that rejects any held-out ID leakage into staged
     attempts, outcomes, or optimizer prompt renderings (`HeldOutLeakageError`).
  5. Complete untruncated prompt renderer (`render_sim_for_optimizer`) embedding
     Appendix A.2 Rules 1–8 plus Rule 9 (Frontier Capability Prune Pass) to prevent
     `Table 1`-style over-scaffolding regressions on capability upgrades or stalled
     `setting_dependent_adapter` entries.
  6. Mandatory zero-PII scrubbing (`guards.pple_receipt.assert_zero_pii`) on every
     read, write, stage, commit, and prompt render.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

from guards.model_policy import (
    DEFAULT_PHYSPROOF_MODEL,
    assert_physproof_model_allowed,
)
from guards.pple_receipt import assert_zero_pii
from guards.rsi_guard import is_immutable_path, normalize_rel_path

SCHEMA_FORGE_SIM = "physproof-forge-sim/v1"
KERNEL_AUTHORITY = 0

ALLOWED_TABLE4_CATEGORIES: tuple[str, ...] = (
    "reused_directly",
    "reused_with_adaptation",
    "inherited_and_extended",
    "setting_dependent_adapter",
)
ALLOWED_ATTEMPT_MODES: tuple[str, ...] = ("additive", "rule9_prune")
DEFAULT_MAX_LOC_RATIO: float = 1.35
DEFAULT_MAX_INTERLOCK_REJECTION_RATE: float = 0.10

_FORBIDDEN_COMPONENT_EXACT: frozenset[str] = frozenset(
    {
        "trust.md",
        "linter.lean",
        "rootgates.lean",
        "permanentsorryregistry.lean",
        "liveaxiominventory.lean",
        "pyproject.toml",
    }
)

_FORBIDDEN_COMPONENT_PREFIXES: tuple[str, ...] = (
    "guards/",
    "metal/tcb/",
    "physproof/validation/",
    "physproof/axioms/",
    "physproof/util/",
    ".github/",
)

_FORBIDDEN_COMPONENT_BASENAMES: frozenset[str] = frozenset(
    {
        "trust.md",
        "linter.lean",
        "rootgates.lean",
        "permanentsorryregistry.lean",
        "guard_mutation.py",
        "model_policy.py",
        "rsi_guard.py",
        "ndjson_pin.py",
        "spdx_audit.py",
        "blind_review.py",
    }
)

_CAPABILITY_RANK: dict[tuple[str, str], int] = {
    ("helium", "low"): 1,
    ("helium", "medium"): 2,
    ("helium", "high"): 3,
    ("helium", "xhigh"): 4,
    ("neon", "low"): 10,
    ("neon", "medium"): 11,
    ("neon", "high"): 12,
    ("neon", "xhigh"): 13,
    ("neon", "orchestrator"): 13,
}

_LOCAL_HOSTNAME_RE = re.compile(
    r"\b[A-Za-z0-9-]+\.(?:local|lan|home\.arpa|internal)\b",
    re.IGNORECASE,
)

CRSI_OPTIMIZER_RULES: tuple[str, ...] = (
    "Rule 1 (Problem-Indexed Causality): Anchor every edit to an explicit root-cause problem P_i rather than ad-hoc trial-and-error.",
    "Rule 2 (Pre-Commit Prediction Lock): Declare concrete predicted_targets in X_evolve BEFORE running evaluation; never invent retroactive targets.",
    "Rule 3 (Preserve Failed & Reverted Attempts): Retain every (a_ij, o_ij, p_ij) record even when fixed == [] or the edit is reverted/replaced.",
    "Rule 4 (Consolidate Duplicate Root Causes): Merge identical root causes into the earlier P_i via deterministic aliases without losing attempt history.",
    "Rule 5 (Anti-Forgetting Source Retention): Track source_regressions on previously passing targets and reject net-forgetting edits.",
    "Rule 6 (Table-4 Modular Separation): Separate core reusable verifiers (Col 1), budgets (Col 2), tier rules (Col 3), and model adapters (Col 4).",
    "Rule 7 (Strict Evolve/Held-Out Blindness): Never inspect, reference, or tune on held-out target IDs, scores, or failure traces.",
    "Rule 8 (Zero Kernel Authority & TCB Firewall): Never edit guards/*, TRUST.md, Linter.lean, RootGates.lean, metal/tcb/*, or IMMUTABLE_PATHS.",
    "Rule 9 (Frontier Capability Prune Pass): When carried_from upgrades to a higher capability/thinking tier OR any setting_dependent_adapter accrues >= 2 zero-fix attempts, evaluate an explicit prune/simplify candidate before adding new scaffolding.",
)


class SimFirewallError(ValueError):
    """Fail-closed exception for ForgeSIM TCB, prediction, or schema violations."""


class HeldOutLeakageError(SimFirewallError):
    """Fail-closed exception raised when any held-out target leaks into SIM."""


class OverScaffoldingLockError(SimFirewallError):
    """Fail-closed exception raised when subtractive Rule-9 lock blocks additive edits."""


@dataclass(frozen=True)
class StratifiedSplit:
    seed: str
    evolve_ids: tuple[str, ...]
    held_out_ids: tuple[str, ...]
    evolve_split_sha256: str
    heldout_split_sha256: str
    stratum_counts: dict[str, dict[str, int]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "evolve_ids": list(self.evolve_ids),
            "held_out_ids": list(self.held_out_ids),
            "evolve_split_sha256": self.evolve_split_sha256,
            "heldout_split_sha256": self.heldout_split_sha256,
            "stratum_counts": self.stratum_counts,
        }


@dataclass(frozen=True)
class StagedAttempt:
    attempt_id: str
    problem_id: str
    root_cause: str
    action_summary: str
    predicted_targets: tuple[str, ...]
    touched_components: tuple[str, ...]
    table4_category: str
    stratum: str
    provenance: dict[str, Any]
    baseline_passed_targets: tuple[str, ...]
    staged_utc: str
    attempt_mode: str = "additive"


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Longest dotted or dashed name, counted in words, that the scan for held-out hashes reads as one id
_MAX_JOINED_WORDS = 12


def _hash_target_id(target_id: str) -> str:
    return _sha256_text(f"physproof-heldout-id/v1:{target_id.strip()}")


def _normalize_root_cause(root_cause: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", " ", root_cause.lower()).strip()
    return re.sub(r"\s+", " ", cleaned)


def _scrub_sim_payload(payload_text: str, *, context: str) -> None:
    """Enforce zero-PII and zero-local-path hygiene on SIM reads, writes, and renders."""
    assert_zero_pii(payload_text, context=context)
    if _LOCAL_HOSTNAME_RE.search(payload_text):
        raise ValueError(f"Zero-PII scrub FAILED for {context}: local hostname detected")


def _is_forbidden_sim_component(component: str) -> bool:
    """Return True if `component` touches any immutable TCB / guard surface."""
    if not isinstance(component, str) or not component.strip():
        return True
    raw = component.strip().replace("\\", "/")
    if ".." in raw.split("/"):
        return True
    try:
        norm = normalize_rel_path(raw)
    except ValueError:
        return True
    if not norm:
        return True
    norm_ci = norm.lower()
    if norm_ci in _FORBIDDEN_COMPONENT_EXACT:
        return True
    if any(norm_ci == p.rstrip("/") or norm_ci.startswith(p) for p in _FORBIDDEN_COMPONENT_PREFIXES):
        return True
    parts = norm_ci.split("/")
    if parts[-1] in _FORBIDDEN_COMPONENT_BASENAMES:
        return True
    if "guards" in parts:
        return True
    for i in range(len(parts) - 1):
        if parts[i] == "metal" and parts[i + 1] == "tcb":
            return True
    if is_immutable_path(norm):
        return True
    return False


def assert_sim_touched_components_allowed(touched_components: Sequence[str]) -> tuple[str, ...]:
    """Validate that every SIM-touched component stays strictly inside Zone-1 untrusted harnesses."""
    if not touched_components:
        raise SimFirewallError("touched_components must be a non-empty list of Zone-1 component paths.")
    normalized: list[str] = []
    for comp in touched_components:
        if not isinstance(comp, str) or not comp.strip():
            raise SimFirewallError(f"Invalid touched_component entry: {comp!r}")
        if _is_forbidden_sim_component(comp):
            raise SimFirewallError(
                f"TCB self-modification firewall BLOCKED immutable/guard component {comp!r} "
                "(kernel_authority == 0; SIM cannot mutate guards/*, TRUST.md, Linter.lean, RootGates.lean, metal/tcb/*, or IMMUTABLE_PATHS)."
            )
        normalized.append(normalize_rel_path(comp.strip()))
    return tuple(normalized)


def _extract_item_id_and_stratum(item: Any) -> tuple[str, str]:
    if isinstance(item, tuple) and len(item) == 2:
        return str(item[0]).strip(), str(item[1]).strip()
    if isinstance(item, Mapping):
        tid = str(item.get("target_id") or item.get("id") or "").strip()
        strat = str(item.get("stratum") or item.get("tier") or item.get("niche") or "default").strip()
        return tid, strat
    tid = str(getattr(item, "target_id", "") or getattr(item, "id", "")).strip()
    strat = str(
        getattr(item, "stratum", "")
        or getattr(item, "tier", "")
        or getattr(item, "niche", "")
        or "default"
    ).strip()
    return tid, strat


def partition_evolve_heldout(
    items: Sequence[Any],
    *,
    seed: str = "physproof-crsi-split-v1",
) -> StratifiedSplit:
    """Deterministic SHA-256-seeded stratified 50/50 split into disjoint `X_evolve` and `X_heldout`."""
    if not items:
        raise SimFirewallError("Cannot partition an empty target sequence into evolve/held_out.")
    by_stratum: dict[str, list[str]] = defaultdict(list)
    seen: set[str] = set()
    for item in items:
        tid, stratum = _extract_item_id_and_stratum(item)
        if not tid:
            raise SimFirewallError(f"Missing target_id in split item: {item!r}")
        if tid in seen:
            raise SimFirewallError(f"Duplicate target_id {tid!r} in partition_evolve_heldout.")
        seen.add(tid)
        by_stratum[stratum or "default"].append(tid)

    evolve: list[str] = []
    held_out: list[str] = []
    stratum_counts: dict[str, dict[str, int]] = {}
    odd_toggle = 0

    for stratum in sorted(by_stratum.keys()):
        ordered = sorted(
            by_stratum[stratum],
            key=lambda tid: (_sha256_text(f"{seed}|{stratum}|{tid}"), tid),
        )
        n = len(ordered)
        if n % 2 == 0:
            n_evolve = n // 2
        else:
            n_evolve = (n // 2) + (1 if odd_toggle % 2 == 0 else 0)
            odd_toggle += 1
        ev_s = ordered[:n_evolve]
        ho_s = ordered[n_evolve:]
        evolve.extend(ev_s)
        held_out.extend(ho_s)
        stratum_counts[stratum] = {"evolve": len(ev_s), "held_out": len(ho_s), "total": n}

    evolve_sorted = tuple(sorted(evolve))
    held_out_sorted = tuple(sorted(held_out))
    evolve_sha = _sha256_text(json.dumps(list(evolve_sorted), separators=(",", ":")))
    heldout_sha = _sha256_text(json.dumps(list(held_out_sorted), separators=(",", ":")))
    return StratifiedSplit(
        seed=seed,
        evolve_ids=evolve_sorted,
        held_out_ids=held_out_sorted,
        evolve_split_sha256=evolve_sha,
        heldout_split_sha256=heldout_sha,
        stratum_counts=stratum_counts,
    )


def _model_capability_rank(policy_model: str, *, run_scope: str = "standard", target_module_count: int = 1) -> int:
    spec = assert_physproof_model_allowed(
        policy_model,
        run_scope=run_scope,
        target_module_count=target_module_count,
    )
    return _CAPABILITY_RANK.get((spec.family, spec.tier), 0)


class SimLedger:
    """Problem-indexed causal Self-Improvement Memory (`physproof-forge-sim/v1`)."""

    def __init__(
        self,
        *,
        evolve_split_sha256: str = "",
        heldout_split_sha256: str = "",
        evolve_ids: Iterable[str] = (),
        held_out_ids: Iterable[str] = (),
        held_out_id_hashes: Iterable[str] = (),
        carried_from: dict[str, Any] | None = None,
        next_id: int = 1,
        aliases: dict[str, str] | None = None,
        problems: list[dict[str, Any]] | None = None,
        subtractive_lock: dict[str, Any] | None = None,
    ) -> None:
        self.next_id: int = max(1, int(next_id))
        self.carried_from: dict[str, Any] | None = dict(carried_from) if carried_from else None
        self.evolve_split_sha256: str = str(evolve_split_sha256 or "")
        self.heldout_split_sha256: str = str(heldout_split_sha256 or "")
        self.aliases: dict[str, str] = dict(aliases or {})
        self.problems: list[dict[str, Any]] = [dict(p) for p in (problems or [])]
        self.subtractive_lock: dict[str, Any] | None = dict(subtractive_lock) if subtractive_lock else None

        self._evolve_ids: set[str] = {str(x).strip() for x in evolve_ids if str(x).strip()}
        self._held_out_ids: set[str] = {str(x).strip() for x in held_out_ids if str(x).strip()}
        self._held_out_id_hashes: set[str] = {str(h).strip() for h in held_out_id_hashes if str(h).strip()}
        for tid in self._held_out_ids:
            self._held_out_id_hashes.add(_hash_target_id(tid))

        overlap = self._evolve_ids.intersection(self._held_out_ids)
        if overlap:
            raise HeldOutLeakageError(
                f"Disjointness violation: targets appear in both evolve and held_out: {sorted(overlap)}"
            )
        if any(_hash_target_id(tid) in self._held_out_id_hashes for tid in self._evolve_ids):
            raise HeldOutLeakageError("Disjointness violation: evolve_id matches registered held_out hash.")

        self._staged: dict[str, StagedAttempt] = {}
        # Continue after the highest number in use: an attempt that was staged but never committed used one up too.
        attempts = [a for p in self.problems for a in p.get("attempts", [])]
        used = (re.search(r"-A(\d+)$", str(a.get("attempt_id", ""))) for a in attempts)
        self._attempt_seq: int = max([len(attempts), *(int(m.group(1)) for m in used if m)])

    @classmethod
    def from_split(
        cls,
        split: StratifiedSplit,
        *,
        carried_from: dict[str, Any] | None = None,
    ) -> "SimLedger":
        return cls(
            evolve_split_sha256=split.evolve_split_sha256,
            heldout_split_sha256=split.heldout_split_sha256,
            evolve_ids=split.evolve_ids,
            held_out_ids=split.held_out_ids,
            carried_from=carried_from,
        )

    def _assert_not_held_out(self, target_ids: Iterable[str], *, field_name: str) -> None:
        for raw_tid in target_ids:
            tid = str(raw_tid).strip()
            if not tid:
                continue
            if tid in self._held_out_ids or _hash_target_id(tid) in self._held_out_id_hashes:
                raise HeldOutLeakageError(
                    f"Held-out leakage BLOCKED in {field_name}: target {tid!r} belongs to X_heldout and may NEVER enter ForgeSIM."
                )

    def _assert_no_held_out_name(self, text: str, *, field_name: str, held_out_ids: Iterable[str] = ()) -> None:
        """Raise if free text names a held-out target.

        A ledger loaded without its held-out ids knows only their hashes, so every word and every
        run of joined words such as `Foo.bar'` is hashed. An id with a space in it is found only
        when the id itself is known.
        """
        for ho_id in sorted(self._held_out_ids | set(held_out_ids)):
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(ho_id)}(?![A-Za-z0-9_])", text):
                raise HeldOutLeakageError(f"Held-out leakage BLOCKED in {field_name}: {ho_id!r} appeared in the text.")
        if not self._held_out_id_hashes:
            return
        candidates: set[str] = set()
        for token in set(text.split()):
            words = list(re.finditer(r"\w+", token))
            for i, first in enumerate(words):
                for last in words[i : i + _MAX_JOINED_WORDS]:
                    end = last.end()
                    candidates.add(token[first.start() : end])
                    while token[end : end + 1] == "'":
                        end += 1
                        candidates.add(token[first.start() : end])
        self._assert_not_held_out(sorted(candidates), field_name=field_name)

    def _assert_valid_evolve_targets(self, target_ids: Sequence[str], *, field_name: str) -> None:
        self._assert_not_held_out(target_ids, field_name=field_name)
        if self._evolve_ids:
            unknown = sorted(t for t in target_ids if t not in self._evolve_ids)
            if unknown:
                raise SimFirewallError(
                    f"Targets in {field_name} are outside registered X_evolve split: {unknown}"
                )

    def resolve_problem_id(self, problem_id: str) -> str:
        cur = problem_id
        visited: set[str] = set()
        while cur in self.aliases and cur not in visited:
            visited.add(cur)
            cur = self.aliases[cur]
        return cur

    def _find_problem_by_id(self, problem_id: str) -> dict[str, Any] | None:
        resolved = self.resolve_problem_id(problem_id)
        for p in self.problems:
            if p["id"] == resolved:
                return p
        return None

    def _find_problem_by_root_cause(self, root_cause: str) -> dict[str, Any] | None:
        norm = _normalize_root_cause(root_cause)
        for p in self.problems:
            if _normalize_root_cause(str(p.get("root_cause", ""))) == norm:
                return p
        return None

    def merge_duplicate_root_causes(self) -> dict[str, str]:
        """Deterministically collapse identical normalized root_cause entries into the earlier P_i.

        Preserves 100% of attempt records and updates `self.aliases[P_later] = P_earlier`.
        """
        def _pid_num(pid: str) -> int:
            m = re.search(r"(\d+)$", pid)
            return int(m.group(1)) if m else 0

        ordered = sorted(self.problems, key=lambda p: (_pid_num(str(p["id"])), str(p["id"])))
        kept_by_norm: dict[str, dict[str, Any]] = {}
        new_problems: list[dict[str, Any]] = []
        new_aliases: dict[str, str] = {}

        for prob in ordered:
            norm = _normalize_root_cause(str(prob.get("root_cause", "")))
            if norm in kept_by_norm:
                canonical = kept_by_norm[norm]
                canonical_id = str(canonical["id"])
                dup_id = str(prob["id"])
                canonical["attempts"].extend(prob.get("attempts", []))
                canonical["opened_round"] = min(
                    int(canonical.get("opened_round", 1)),
                    int(prob.get("opened_round", 1)),
                )
                self.aliases[dup_id] = canonical_id
                new_aliases[dup_id] = canonical_id
            else:
                prob_copy = dict(prob)
                prob_copy["attempts"] = list(prob.get("attempts", []))
                kept_by_norm[norm] = prob_copy
                new_problems.append(prob_copy)

        # Compress transitive alias pointers so every alias points directly to its canonical root.
        for src_id in list(self.aliases.keys()):
            self.aliases[src_id] = self.resolve_problem_id(src_id)

        self.problems = new_problems
        return new_aliases

    def stage_attempt(
        self,
        *,
        root_cause: str,
        action_summary: str,
        predicted_targets: Sequence[str],
        touched_components: Sequence[str],
        table4_category: str,
        provenance: Mapping[str, Any],
        stratum: str = "default",
        problem_id: str | None = None,
        baseline_passed_targets: Sequence[str] = (),
        attempt_mode: str = "additive",
    ) -> StagedAttempt:
        """Pre-evaluation lock: validate targets, model provenance, TCB firewall, and zero-PII."""
        if attempt_mode not in ALLOWED_ATTEMPT_MODES:
            raise SimFirewallError(
                f"Invalid attempt_mode={attempt_mode!r}; expected one of {ALLOWED_ATTEMPT_MODES}."
            )
        if self.subtractive_lock and self.subtractive_lock.get("active") and attempt_mode != "rule9_prune":
            raise OverScaffoldingLockError(
                "Over-scaffolding subtractive lock ACTIVE "
                f"(triggers={self.subtractive_lock.get('triggers')}): additive edits are BLOCKED "
                "until a non-regressing attempt_mode='rule9_prune' simplification pass clears the lock."
            )
        if not isinstance(root_cause, str) or not root_cause.strip():
            raise SimFirewallError("root_cause must be a non-empty string.")
        if not isinstance(action_summary, str) or not action_summary.strip():
            raise SimFirewallError("action_summary (a_ij) must be a non-empty string.")
        if table4_category not in ALLOWED_TABLE4_CATEGORIES:
            raise SimFirewallError(
                f"Invalid table4_category={table4_category!r}; expected one of {ALLOWED_TABLE4_CATEGORIES}."
            )

        pred_list = [str(t).strip() for t in predicted_targets if str(t).strip()]
        if not pred_list:
            raise SimFirewallError(
                "Pre-commit prediction manifest FAILED: predicted_targets must be a non-empty subset of X_evolve."
            )
        dedup_pred = tuple(dict.fromkeys(pred_list))
        base_list = tuple(dict.fromkeys(str(t).strip() for t in baseline_passed_targets if str(t).strip()))

        # Disjoint Evolve / Held-Out firewall
        self._assert_valid_evolve_targets(dedup_pred, field_name="predicted_targets")
        self._assert_valid_evolve_targets(base_list, field_name="baseline_passed_targets")

        # TCB self-modification firewall
        clean_components = assert_sim_touched_components_allowed(touched_components)

        # Constitutional Neon model-floor provenance check
        if not isinstance(provenance, Mapping):
            raise SimFirewallError("provenance must be a mapping.")
        for req_k in ("policy_model", "lean_version", "tier", "track_id", "round"):
            if req_k not in provenance:
                raise SimFirewallError(f"provenance missing required key {req_k!r}.")
        run_scope = str(provenance.get("run_scope", "standard")).strip() or "standard"
        target_module_count = int(provenance.get("target_module_count", 1))
        model_spec = assert_physproof_model_allowed(
            str(provenance["policy_model"]),
            run_scope=run_scope,
            target_module_count=target_module_count,
        )
        round_num = int(provenance["round"])
        if round_num < 1:
            raise SimFirewallError(f"provenance.round must be >= 1 (got {round_num}).")

        clean_prov: dict[str, Any] = {
            "policy_model": model_spec.canonical_id,
            "policy_model_family": model_spec.family,
            "policy_model_tier": model_spec.tier,
            "run_scope": model_spec.run_scope,
            "target_module_count": model_spec.target_module_count,
            "lean_version": str(provenance["lean_version"]).strip(),
            "tier": str(provenance["tier"]).strip(),
            "track_id": str(provenance["track_id"]).strip(),
            "round": round_num,
        }

        # Zero-PII check before mutating ledger state
        stage_check_blob = json.dumps(
            {
                "root_cause": root_cause.strip(),
                "action_summary": action_summary.strip(),
                "predicted_targets": list(dedup_pred),
                "touched_components": list(clean_components),
                "table4_category": table4_category,
                "stratum": stratum,
                "provenance": clean_prov,
            },
            sort_keys=True,
        )
        _scrub_sim_payload(stage_check_blob, context="forge_sim_stage_attempt")
        self._assert_no_held_out_name(root_cause, field_name="root_cause")
        self._assert_no_held_out_name(action_summary, field_name="action_summary")

        # Resolve or create problem P_i
        target_prob: dict[str, Any] | None = None
        if problem_id:
            target_prob = self._find_problem_by_id(problem_id)
            if target_prob is None:
                raise SimFirewallError(f"Unknown problem_id={problem_id!r} in SimLedger.")
        else:
            target_prob = self._find_problem_by_root_cause(root_cause)

        if target_prob is None:
            pid = f"P{self.next_id}"
            self.next_id += 1
            target_prob = {
                "id": pid,
                "root_cause": root_cause.strip(),
                "table4_category": table4_category,
                "stratum": stratum.strip() or "default",
                "opened_round": round_num,
                "attempts": [],
            }
            self.problems.append(target_prob)
        else:
            pid = str(target_prob["id"])

        self._attempt_seq += 1
        attempt_id = f"{pid}-A{self._attempt_seq}"
        staged = StagedAttempt(
            attempt_id=attempt_id,
            problem_id=pid,
            root_cause=str(target_prob["root_cause"]),
            action_summary=action_summary.strip(),
            predicted_targets=dedup_pred,
            touched_components=clean_components,
            table4_category=table4_category,
            stratum=stratum.strip() or str(target_prob.get("stratum", "default")),
            provenance=clean_prov,
            baseline_passed_targets=base_list,
            staged_utc=_utc_now(),
            attempt_mode=attempt_mode,
        )
        self._staged[attempt_id] = staged
        return staged

    def commit_attempt_outcome(
        self,
        *,
        attempt_id: str,
        passed_targets: Sequence[str],
        total: int,
        observation_summary: str,
        cu_consumed: float = 0.0,
        reverted_or_replaced: bool = False,
        baseline_passed_targets: Sequence[str] | None = None,
        extra_notes: str = "",
    ) -> dict[str, Any]:
        """Post-evaluation append: records fixed/missed/source_regressions even when fixed == []."""
        if attempt_id not in self._staged:
            raise SimFirewallError(f"Cannot commit unknown or already-committed attempt_id={attempt_id!r}.")
        if not isinstance(observation_summary, str) or not observation_summary.strip():
            raise SimFirewallError("observation_summary (o_ij) must be a non-empty string.")
        if isinstance(total, bool) or not isinstance(total, int) or total < 0:
            raise SimFirewallError(f"total must be a non-negative integer (got {total!r}).")
        cu_val = float(cu_consumed)
        if cu_val < 0.0 or not math.isfinite(cu_val):
            raise SimFirewallError(f"cu_consumed must be a finite non-negative float (got {cu_consumed!r}).")

        staged = self._staged[attempt_id]
        passed_list = [str(t).strip() for t in passed_targets if str(t).strip()]
        passed_set = set(passed_list)
        self._assert_valid_evolve_targets(sorted(passed_set), field_name="passed_targets")

        if baseline_passed_targets is not None:
            base_set = {str(t).strip() for t in baseline_passed_targets if str(t).strip()}
            self._assert_valid_evolve_targets(sorted(base_set), field_name="baseline_passed_targets")
        else:
            base_set = set(staged.baseline_passed_targets)

        if len(passed_set) > total:
            raise SimFirewallError(f"passed ({len(passed_set)}) exceeds total ({total}).")

        pred_set = set(staged.predicted_targets)
        fixed = sorted(t for t in staged.predicted_targets if t in passed_set and t not in base_set)
        missed = sorted(t for t in staged.predicted_targets if t not in passed_set)
        unexpected_fixes = sorted((passed_set - base_set) - pred_set)
        source_regressions = sorted(t for t in base_set if t not in passed_set)

        record: dict[str, Any] = {
            "attempt_id": staged.attempt_id,
            "staged_utc": staged.staged_utc,
            "committed_utc": _utc_now(),
            "action": staged.action_summary,
            "attempt_mode": staged.attempt_mode,
            "touched_components": list(staged.touched_components),
            "table4_category": staged.table4_category,
            "predicted_targets": list(staged.predicted_targets),
            "observation": observation_summary.strip(),
            "outcome": {
                "fixed": fixed,
                "missed": missed,
                "unexpected_fixes": unexpected_fixes,
                "source_regressions": source_regressions,
                "passed": len(passed_set),
                "total": total,
                "cu_consumed": round(cu_val, 6),
                "reverted_or_replaced": bool(reverted_or_replaced),
            },
            "provenance": dict(staged.provenance),
        }
        if extra_notes.strip():
            record["notes"] = extra_notes.strip()

        _scrub_sim_payload(json.dumps(record, sort_keys=True), context="forge_sim_commit_attempt")
        self._assert_no_held_out_name(observation_summary, field_name="observation_summary")
        self._assert_no_held_out_name(extra_notes, field_name="extra_notes")

        prob = self._find_problem_by_id(staged.problem_id)
        if prob is None:
            raise SimFirewallError(f"Problem {staged.problem_id!r} missing during commit.")
        prob["attempts"].append(record)
        del self._staged[attempt_id]
        if (
            staged.attempt_mode == "rule9_prune"
            and self.subtractive_lock
            and self.subtractive_lock.get("active")
            and passed_set  # with no baseline, 0 passes would count as "no regression"
            and len(source_regressions) == 0
            and len(passed_set) >= len(base_set)
        ):
            self.subtractive_lock["active"] = False
            self.subtractive_lock["cleared_by_attempt_id"] = staged.attempt_id
            self.subtractive_lock["cleared_utc"] = _utc_now()
        return record

    def check_overscaffolding_drift(
        self,
        *,
        mean_proof_loc_ratio: float,
        interlock_rejection_rate: float,
        probes_per_solve: float | None = None,
        prior_probes_per_solve: float | None = None,
        max_loc_ratio: float = DEFAULT_MAX_LOC_RATIO,
        max_interlock_rejection_rate: float = DEFAULT_MAX_INTERLOCK_REJECTION_RATE,
        engage_lock: bool = True,
    ) -> dict[str, Any]:
        """Detect Table-1 over-scaffolding drift and engage the Rule-9 subtractive lock."""
        for lbl, val in (
            ("mean_proof_loc_ratio", mean_proof_loc_ratio),
            ("interlock_rejection_rate", interlock_rejection_rate),
            ("max_loc_ratio", max_loc_ratio),
            ("max_interlock_rejection_rate", max_interlock_rejection_rate),
        ):
            fv = float(val)
            if not math.isfinite(fv) or fv < 0.0:
                raise SimFirewallError(f"{lbl} must be a finite non-negative float (got {val!r}).")

        triggers: list[str] = []
        if float(mean_proof_loc_ratio) > float(max_loc_ratio):
            triggers.append(f"loc_bloat:{float(mean_proof_loc_ratio):.2f}>{float(max_loc_ratio):.2f}")
        if float(interlock_rejection_rate) > float(max_interlock_rejection_rate):
            triggers.append(
                f"interlock_spike:{float(interlock_rejection_rate):.3f}>{float(max_interlock_rejection_rate):.3f}"
            )
        if probes_per_solve is not None and prior_probes_per_solve is not None:
            p_cur = float(probes_per_solve)
            p_prev = float(prior_probes_per_solve)
            if not math.isfinite(p_cur) or not math.isfinite(p_prev) or p_cur < 0.0 or p_prev < 0.0:
                raise SimFirewallError("probes_per_solve values must be finite non-negative floats.")
            if (
                p_prev > 0.0
                and p_cur > p_prev * 1.15
                and bool(self.carried_from and self.carried_from.get("capability_upgraded"))
            ):
                triggers.append(f"post_upgrade_probe_regression:{p_cur:.2f}>{p_prev:.2f}*1.15")

        drift_detected = bool(triggers)
        if drift_detected and engage_lock:
            self.subtractive_lock = {
                "active": True,
                "triggers": list(triggers),
                "mean_proof_loc_ratio": round(float(mean_proof_loc_ratio), 4),
                "interlock_rejection_rate": round(float(interlock_rejection_rate), 4),
                "engaged_utc": _utc_now(),
            }
        return {
            "drift_detected": drift_detected,
            "subtractive_lock_active": bool(self.subtractive_lock and self.subtractive_lock.get("active")),
            "triggers": triggers,
        }

    def carry_forward(
        self,
        *,
        next_policy_model: str,
        run_scope: str = "standard",
        target_module_count: int = 1,
        session_tag: str = "",
    ) -> dict[str, Any]:
        """Record a continual cross-session / capability-tier carry-forward marker."""
        next_spec = assert_physproof_model_allowed(
            next_policy_model,
            run_scope=run_scope,
            target_module_count=target_module_count,
        )
        prior_rank = 0
        prior_model = ""
        for p in self.problems:
            for att in p.get("attempts", []):
                prov = att.get("provenance", {})
                pm = str(prov.get("policy_model", "")).strip()
                if pm:
                    r = _model_capability_rank(
                        pm,
                        run_scope=str(prov.get("run_scope", "standard")),
                        target_module_count=int(prov.get("target_module_count", 1)),
                    )
                    if r >= prior_rank:
                        prior_rank = r
                        prior_model = pm
        next_rank = _CAPABILITY_RANK.get((next_spec.family, next_spec.tier), 0)
        carried = {
            "prior_ledger_sha256": self.ledger_sha256(),
            "prior_policy_model": prior_model or DEFAULT_PHYSPROOF_MODEL,
            "next_policy_model": next_spec.canonical_id,
            "prior_problem_count": len(self.problems),
            "prior_attempt_count": sum(len(p.get("attempts", [])) for p in self.problems),
            "capability_upgraded": bool(prior_rank > 0 and next_rank > prior_rank),
            "session_tag": session_tag.strip(),
            "carried_utc": _utc_now(),
        }
        _scrub_sim_payload(json.dumps(carried, sort_keys=True), context="forge_sim_carry_forward")
        self.carried_from = carried
        return carried

    def rule9_prune_triggers(self, *, current_policy_model: str | None = None) -> list[str]:
        """Identify Rule-9 Frontier Capability Prune Pass triggers (Table-1 anti-over-scaffolding)."""
        triggers: list[str] = []
        if self.carried_from:
            if self.carried_from.get("capability_upgraded"):
                triggers.append(
                    f"capability_tier_upgrade:{self.carried_from.get('prior_policy_model')}->{self.carried_from.get('next_policy_model')}"
                )
            elif current_policy_model:
                prior_m = str(self.carried_from.get("prior_policy_model", "")).strip()
                if prior_m:
                    try:
                        r_prior = _model_capability_rank(prior_m, run_scope="corpus_module_swarm", target_module_count=50)
                        r_curr = _model_capability_rank(current_policy_model, run_scope="corpus_module_swarm", target_module_count=50)
                        if r_curr > r_prior:
                            triggers.append(f"capability_tier_upgrade:{prior_m}->{current_policy_model}")
                    except ValueError:
                        pass

        for p in self.problems:
            zero_fix_adapter_attempts = [
                a
                for a in p.get("attempts", [])
                if (
                    a.get("table4_category") == "setting_dependent_adapter"
                    or p.get("table4_category") == "setting_dependent_adapter"
                )
                and len(a.get("outcome", {}).get("fixed", [])) == 0
            ]
            if len(zero_fix_adapter_attempts) >= 2:
                triggers.append(
                    f"stalled_setting_dependent_adapter:{p['id']}({len(zero_fix_adapter_attempts)}_zero_fix_attempts)"
                )
        return triggers

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_FORGE_SIM,
            "kernel_authority": KERNEL_AUTHORITY,
            "next_id": self.next_id,
            "carried_from": self.carried_from,
            "evolve_split_sha256": self.evolve_split_sha256,
            "heldout_split_sha256": self.heldout_split_sha256,
            "evolve_ids": sorted(self._evolve_ids),
            "held_out_id_hashes": sorted(self._held_out_id_hashes),
            "aliases": dict(sorted(self.aliases.items())),
            "problems": self.problems,
            "subtractive_lock": self.subtractive_lock,
        }

    def ledger_sha256(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return _sha256_text(canonical)

    def save(self, path: Path) -> str:
        """Persist zero-PII `sim_ledger.json` and return its canonical SHA-256."""
        doc = self.to_dict()
        raw = json.dumps(doc, indent=2, sort_keys=True) + "\n"
        _scrub_sim_payload(raw, context=f"forge_sim_save:{path.name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(raw, encoding="utf-8")
        return self.ledger_sha256()

    @classmethod
    def load(cls, path: Path, *, held_out_ids: Iterable[str] = ()) -> "SimLedger":
        """Load and zero-PII-validate `sim_ledger.json`."""
        raw = path.read_text(encoding="utf-8")
        _scrub_sim_payload(raw, context=f"forge_sim_load:{path.name}")
        doc = json.loads(raw)
        if not isinstance(doc, dict) or doc.get("schema") != SCHEMA_FORGE_SIM:
            raise SimFirewallError(
                f"Invalid ForgeSIM schema: {doc.get('schema') if isinstance(doc, dict) else None!r}"
            )
        if doc.get("kernel_authority") != KERNEL_AUTHORITY:
            raise SimFirewallError(f"Invalid ForgeSIM kernel_authority: {doc.get('kernel_authority')!r}")
        ledger = cls(
            evolve_split_sha256=str(doc.get("evolve_split_sha256", "")),
            heldout_split_sha256=str(doc.get("heldout_split_sha256", "")),
            evolve_ids=doc.get("evolve_ids") or (),
            held_out_ids=held_out_ids,
            held_out_id_hashes=doc.get("held_out_id_hashes") or (),
            carried_from=doc.get("carried_from"),
            next_id=int(doc.get("next_id", 1)),
            aliases=doc.get("aliases") or {},
            problems=doc.get("problems") or [],
            subtractive_lock=doc.get("subtractive_lock"),
        )
        # Re-verify every stored problem/attempt against held-out firewall on load
        for p in ledger.problems:
            for att in p.get("attempts", []):
                ledger._assert_not_held_out(att.get("predicted_targets", ()), field_name="loaded.predicted_targets")
                out = att.get("outcome", {})
                ledger._assert_not_held_out(out.get("fixed", ()), field_name="loaded.fixed")
                ledger._assert_not_held_out(out.get("missed", ()), field_name="loaded.missed")
                ledger._assert_not_held_out(out.get("source_regressions", ()), field_name="loaded.source_regressions")
        return ledger


def render_sim_for_optimizer(
    ledger: SimLedger,
    *,
    held_out_ids: Iterable[str] = (),
    current_policy_model: str | None = None,
) -> str:
    """Render the COMPLETE UNTRUNCATED SIM record + CRSI Rules 1–9 for optimizer prompts.

    Fails closed (`HeldOutLeakageError`) if any held-out ID appears anywhere in the
    rendered prompt, and runs zero-PII scrubbing on the rendered output.
    """
    if current_policy_model is not None:
        assert_physproof_model_allowed(current_policy_model, run_scope="standard", target_module_count=1)

    extra_held_out = {str(x).strip() for x in held_out_ids if str(x).strip()}
    prune_triggers = ledger.rule9_prune_triggers(current_policy_model=current_policy_model)

    lines: list[str] = [
        f"# PhysProof Forge Self-Improvement Memory ({SCHEMA_FORGE_SIM})",
        f"- kernel_authority: {KERNEL_AUTHORITY} (Zone-1 untrusted optimizer memory; frozen kernel oracles immutable)",
        f"- ledger_sha256: {ledger.ledger_sha256()}",
        f"- evolve_split_sha256: {ledger.evolve_split_sha256 or 'unset'}",
        f"- heldout_split_sha256: {ledger.heldout_split_sha256 or 'unset'} (BLIND — held-out IDs never shown)",
        f"- problems: {len(ledger.problems)} | total_attempts: {sum(len(p.get('attempts', [])) for p in ledger.problems)}",
    ]
    if ledger.carried_from:
        lines.append(f"- carried_from: {json.dumps(ledger.carried_from, sort_keys=True)}")
    if ledger.aliases:
        lines.append(f"- merged_aliases: {json.dumps(ledger.aliases, sort_keys=True)}")
    if ledger.subtractive_lock and ledger.subtractive_lock.get("active"):
        lines.append(
            f"- SUBTRACTIVE_LOCK_ACTIVE: {json.dumps(ledger.subtractive_lock, sort_keys=True)} "
            "(additive edits blocked until non-regressing attempt_mode='rule9_prune')"
        )

    lines.append("")
    lines.append("## CRSI Operating Rules (Appendix A.2 Rules 1-8 + Rule 9 Frontier Prune Pass)")
    for rule in CRSI_OPTIMIZER_RULES:
        lines.append(f"- {rule}")

    if prune_triggers:
        lines.append("")
        lines.append("## RULE 9 FRONTIER CAPABILITY PRUNE PASS MANDATED")
        lines.append(
            "Triggers detected — evaluate at least one prune/simplify candidate before adding scaffolding:"
        )
        for trig in prune_triggers:
            lines.append(f"  - {trig}")

    lines.append("")
    lines.append("## Complete Untruncated Problem-Indexed Memory")
    if not ledger.problems:
        lines.append("(No problems recorded yet.)")
    else:
        for prob in ledger.problems:
            lines.append(
                f"### {prob['id']} [{prob.get('table4_category', 'unknown')} | stratum={prob.get('stratum', 'default')} | opened_round={prob.get('opened_round', 1)}]"
            )
            lines.append(f"Root cause (c_i): {prob['root_cause']}")
            attempts = prob.get("attempts", [])
            if not attempts:
                lines.append("  (No committed attempts yet.)")
            for att in attempts:
                out = att.get("outcome", {})
                prov = att.get("provenance", {})
                lines.append(
                    f"  - Attempt {att['attempt_id']} [round={prov.get('round')} model={prov.get('policy_model')} "
                    f"cat={att.get('table4_category')} reverted={out.get('reverted_or_replaced', False)}]:"
                )
                lines.append(f"    a_ij (action): {att['action']}")
                lines.append(f"    touched_components: {', '.join(att.get('touched_components', []))}")
                lines.append(f"    predicted_targets: {', '.join(att.get('predicted_targets', []))}")
                lines.append(f"    o_ij (observation): {att['observation']}")
                lines.append(
                    f"    p_ij (outcome): passed={out.get('passed')}/{out.get('total')} "
                    f"fixed={out.get('fixed')} missed={out.get('missed')} "
                    f"source_regressions={out.get('source_regressions')} cu={out.get('cu_consumed')}"
                )

    rendered = "\n".join(lines) + "\n"
    ledger._assert_no_held_out_name(rendered, field_name="render_sim_for_optimizer", held_out_ids=extra_held_out)
    _scrub_sim_payload(rendered, context="forge_sim_render_optimizer")
    return rendered


_LEAN_RESERVED_TOKENS: frozenset[str] = frozenset(
    {
        "theorem", "lemma", "def", "example", "by", "fun", "forall", "exists",
        "let", "in", "have", "show", "where", "match", "with", "if", "then", "else",
        "true", "false", "True", "False", "Prop", "Type", "Sort", "Nat", "Int", "Real",
        "Bool", "BitVec", "Fin", "Matrix", "List", "Option", "And", "Or", "Not",
    }
)
_DECL_HEAD_RE = re.compile(r"^(\s*(?:theorem|lemma)\s+)([A-Za-z_][A-Za-z0-9_']*)([\s\S]*)$")


def _split_top_level_sig_colon(tail: str) -> tuple[str, str]:
    depth_p = depth_b = depth_s = 0
    for i, ch in enumerate(tail):
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p = max(0, depth_p - 1)
        elif ch == "{":
            depth_b += 1
        elif ch == "}":
            depth_b = max(0, depth_b - 1)
        elif ch == "[":
            depth_s += 1
        elif ch == "]":
            depth_s = max(0, depth_s - 1)
        elif ch == ":" and depth_p == 0 and depth_b == 0 and depth_s == 0:
            if i + 1 < len(tail) and tail[i + 1] == "=":
                continue
            return tail[:i], tail[i + 1 :]
    return tail, ""


def alpha_rename_lean_target(statement: str, *, seed: str = "alpha-v1") -> dict[str, Any]:
    """Deterministically alpha-rename theorem name & explicit binders for blindness verification.

    Proves blind held-out gains reflect structural generalization rather than identifier
    or template memorization. Fails closed if the rename would be a no-op.
    """
    m = _DECL_HEAD_RE.match(statement)
    if not m:
        raise SimFirewallError("alpha_rename_lean_target expects a `theorem` or `lemma` declaration.")
    prefix, orig_name, rest = m.group(1), m.group(2), m.group(3)
    sig_binders, goal_body = _split_top_level_sig_colon(rest)

    tag = _sha256_text(f"{seed}|{orig_name}")[:6]
    renamed_name = f"{orig_name}_alpha_{tag}"

    # Collect explicit bound variable names from balanced top-level (...) and {...} binder groups
    binder_map: dict[str, str] = {}
    used_idx = 0
    i = 0
    n_sig = len(sig_binders)
    while i < n_sig:
        ch = sig_binders[i]
        if ch in "({":
            close_ch = ")" if ch == "(" else "}"
            depth = 1
            j = i + 1
            while j < n_sig and depth > 0:
                if sig_binders[j] == ch:
                    depth += 1
                elif sig_binders[j] == close_ch:
                    depth -= 1
                j += 1
            inner = sig_binders[i + 1 : j - 1]
            names, typ = _split_top_level_sig_colon(inner)
            if names and len(names) < len(inner):
                for tok in names.split():
                    if not re.match(r"^[a-zA-Z][a-zA-Z0-9_']*$", tok):
                        continue
                    if tok in _LEAN_RESERVED_TOKENS or tok in binder_map:
                        continue
                    binder_map[tok] = f"av_{tag}_{used_idx}"
                    used_idx += 1
            i = j
        else:
            i += 1

    def _subst_idents(text: str, mapping: Mapping[str, str]) -> str:
        if not mapping:
            return text
        out = text
        # Replace longest identifiers first to prevent partial shadowing
        for old in sorted(mapping.keys(), key=len, reverse=True):
            new = mapping[old]
            out = re.sub(rf"(?<![A-Za-z0-9_.']){re.escape(old)}(?![A-Za-z0-9_'])", new, out)
        return out

    new_sig = _subst_idents(sig_binders, binder_map)
    new_goal = _subst_idents(goal_body, binder_map)
    renamed_stmt = f"{prefix}{renamed_name}{new_sig}:{new_goal}" if goal_body else f"{prefix}{renamed_name}{new_sig}"

    if renamed_stmt == statement or (renamed_name == orig_name and not binder_map):
        raise SimFirewallError("alpha_rename_lean_target produced a no-op transformation.")

    return {
        "seed": seed,
        "original_name": orig_name,
        "renamed_name": renamed_name,
        "binder_map": binder_map,
        "renamed_statement": renamed_stmt,
        "structural_changed": True,
    }
