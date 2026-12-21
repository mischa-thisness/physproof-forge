#!/usr/bin/env python3
"""Purity-Guided Overnight Discovery Runner (`kernel_authority == 0`).

Pure Python >= 3.10 standard library (zero third-party dependencies, zero PII /
local paths / hostnames / secret leakage).

Combines three fail-closed layers for bounded overnight PhysProof discovery:
  1. Deterministic Purity-Frontier Ranking: reads `grad-frontier.json` (and
     optional `meta.json`) to rank:
       (a) Highest-impact Zero-Mathlib graduation candidates (`<= 5` Mathlib /
           TauCeti blockers, strongly preferring `1-2` hop direct-leaf modules
           and high-leverage shared hygiene/tactic blockers);
       (b) Open `PhysProof` debt roots (e.g., `meta.json` `top_blast_module`
           `PhysProof.Geometry.FiberBundle.Connection`) and Phase-2 verified
           control / silicon / VMX targets.
  2. DeskPresence + Tri-Ultra Safety Gate: delegates directly to
     `campaigns.overnight_sidecar.build_sidecar_report` (fail-closed
     `DeskPresence` local GPU preemption, `U1`/`U2`/`U3` CU ledger arbitration,
     isolated `V:/forge-nightly/worktrees` confinement, and
     `AUTONOMOUS_RSI_DEFAULT_ENABLED == False`).
  3. Live Zero-PII `room=engine` Gate Stepper Telemetry: emits strictly
     quarantined in-flight status pulses to `POST /?room=engine` using
     `ENGINE_INGEST_TOKEN` (env `PHYSPROOF_ENGINE_INGEST_TOKEN` /
     `ENGINE_INGEST_TOKEN`, or headless 1Password Bot vault item
     `7ss3thftzcniou7ux27vzofo6y`, never echoed or logged).
"""
from __future__ import annotations

import argparse
from collections import Counter
import dataclasses
from dataclasses import dataclass
import datetime as dt
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Iterable

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from campaigns.fleet_arbiter import SharedFleetLedger, SlotPoolState
from campaigns.nightly_orchestrator import AUTONOMOUS_RSI_DEFAULT_ENABLED
from campaigns.overnight_sidecar import (
    DEFAULT_DESK_PRESENCE_URL,
    ISLAND_RESET_EPISODE_INTERVAL,
    DeskPresenceSnapshot,
    LocalGpuSnapshot,
    build_sidecar_report,
    maybe_island_reset_sim_ledger,
    probe_desk_presence,
    probe_local_gpu,
    probe_tri_ultra_slots_from_bitflux,
)
from forge.sim_ledger import SimLedger
from guards.model_policy import DEFAULT_PHYSPROOF_MODEL, assert_physproof_model_allowed
from guards.pple_receipt import assert_zero_pii

SCHEMA_PURITY_RUNNER_REPORT = "physproof-purity-overnight-report/v1"
SCHEMA_GRAD_FRONTIER = "physproof-grad-frontier/v1"
DEFAULT_LIVE_ENDPOINT = "https://physproof.thisness.us/"
DEFAULT_WORKTREE_ROOT = "V:/forge-nightly/worktrees"
DEFAULT_OP_ENGINE_TOKEN_ITEM_ID = "7ss3thftzcniou7ux27vzofo6y"
DEFAULT_OP_VAULT = "Bot"

MAX_GRADUATION_BLOCKERS = 5
MAX_INGEST_BYTES = 256 * 1024
MAX_INGEST_ROWS = 100
ALLOWED_ENGINE_EVENT_KINDS: frozenset[str] = frozenset({"thinking", "tool", "lean", "status"})

TRIVIAL_HYGIENE_BLOCKERS: frozenset[str] = frozenset(
    {
        "Mathlib.Util.AssertNoSorry",
        "Mathlib.Tactic",
        "Mathlib.Tactic.Linter.Lint",
        "Mathlib.Tactic.FinCases",
        "Mathlib.Tactic.IntervalCases",
        "Mathlib.Tactic.Ring",
        "Mathlib.Tactic.Linarith",
        "Mathlib.Tactic.NormNum",
        "Mathlib.Tactic.Positivity",
        "Mathlib.Tactic.Abel",
        "Mathlib.Tactic.GCongr",
        "Mathlib.Tactic.FieldSimp",
    }
)

HIGH_IMPACT_PREFIXES: tuple[str, ...] = (
    "PhysProof.Targets.",
    "PhysProof.Validation.",
    "PhysProof.Physics.",
    "PhysProof.QuantumInfo.",
    "PhysProof.Foundations.",
    "PhysProof.NeuralControl.",
)

SECONDARY_IMPACT_PREFIXES: tuple[str, ...] = (
    "PhysProof.Analysis.",
    "PhysProof.Algebra.",
    "PhysProof.Geometry.",
    "PhysProof.NumberTheory.",
    "PhysProof.Combinatorics.",
)

# Canonical Phase-2 and open PhysProof debt-root targets (zero PII).
PHASE2_AND_DEBT_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "target_id": "PhysProof.Geometry.FiberBundle.Connection",
        "category": "open_debt_root",
        "base_score": 175.0,
        "recommended_track": "T4_physproof_gut_pci_tauceti",
        "live_room": "main",
        "rationale": (
            "Highest blast-radius PhysProof debt root (2 sorrys + 2 smoothness placeholder axioms); "
            "directly retireable via TauCeti v4.37.0 PrincipalBundle.IsConnectionForm.Horizontal.Lift."
        ),
    },
    {
        "target_id": "PhysProof.NeuralControl.Quadrotor6DCert",
        "category": "phase2_target",
        "base_score": 162.0,
        "recommended_track": "T3_control_q411_sdp_crown_pcbm",
        "live_room": "control",
        "rationale": (
            "Phase-2 6D Planar Quadrotor Q4.11 cert (6->12->2, 16,726 leaves, rho=31/32, "
            "295-insn RV64 / 328-insn AArch64 .pcbm, 0 axioms) ready for PhysProof upstreaming."
        ),
    },
    {
        "target_id": "PhysProofOS.Stage0LratValidation",
        "category": "phase2_target",
        "base_score": 158.0,
        "recommended_track": "T6_rv64_soc_cegis_superopt",
        "live_room": "lean-os",
        "rationale": (
            "Phase-2 Pure-CIC_0 RV64GC binary translation-validation Proof #109 (35 insns, 0 branches, "
            "0 axioms) lockstep alignment with PhysProof v4.37.0."
        ),
    },
    {
        "target_id": "VerifiedMetal.Stage0.X86_64VmxVcg",
        "category": "phase2_target",
        "base_score": 155.0,
        "recommended_track": "T1_verified_metal_vcg_lrat",
        "live_room": "soc",
        "rationale": (
            "Phase-2 3-ISA x86-64 VMX EPT W^X + VT-d SLPT Stage-0 VCG (454 B .pcbm, 8/8 mutants killed, "
            "100k QF_ABV vs Z3 / 1M 3-ISA CDCL+LRAT)."
        ),
    },
    {
        "target_id": "PhysProof.NeuralControl.Lindblad2Q4DCert",
        "category": "phase2_target",
        "base_score": 150.0,
        "recommended_track": "T3_control_q411_sdp_crown_pcbm",
        "live_room": "control",
        "rationale": (
            "Phase-2 2-Qubit Lindblad Bell-manifold Q4.11 cert (4->8->2, 1,670 leaves, rho=15/16, "
            "235-insn RV64 / 262-insn AArch64 .pcbm, 0 axioms)."
        ),
    },
    {
        "target_id": "PhysProof.NeuralControl.Symplectic4DCert",
        "category": "phase2_target",
        "base_score": 146.0,
        "recommended_track": "T3_control_q411_sdp_crown_pcbm",
        "live_room": "control",
        "rationale": (
            "Phase-2 4D Symplectic Stormer-Verlet Q4.11 cert (4->8->1, 763 leaves, rho=31/32, h=3/16, "
            "201-insn RV64 / 232-insn AArch64 .pcbm, 0 axioms)."
        ),
    },
)

_LOCAL_HOSTNAME_RE = re.compile(
    r"\b[A-Za-z0-9-]+\.(?:local|lan|home\.arpa|internal)\b",
    re.IGNORECASE,
)
_BEARER_REDACT_RE = re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]{6,}", re.IGNORECASE)


class PurityRunnerError(RuntimeError):
    """Fail-closed error for purity-guided overnight discovery runner."""


@dataclass(frozen=True)
class PurityTarget:
    rank: int
    target_id: str
    category: str  # "zero_mathlib_graduation" | "open_debt_root" | "phase2_target"
    priority_score: float
    hop_tier: int
    direct_mathlib: int
    direct_tauceti: int
    transitive_mathlib: int
    transitive_tauceti: int
    total_blockers: int
    is_direct_leaf: bool
    blockers: tuple[str, ...]
    recommended_track: str
    live_room: str
    rationale: str


def _redact_secrets(text: str) -> str:
    return _BEARER_REDACT_RE.sub("Bearer [REDACTED]", text)


def _assert_clean_public_json(payload_text: str, context: str) -> None:
    assert_zero_pii(payload_text, context=context)
    if _LOCAL_HOSTNAME_RE.search(payload_text):
        raise ValueError(f"Zero-PII scrub FAILED for {context}: local hostname detected")


def load_grad_frontier(path: Path) -> dict[str, Any]:
    """Load and validate `physproof-live/public/data/grad-frontier.json`."""
    if not path.is_file():
        raise PurityRunnerError("grad-frontier.json not found")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PurityRunnerError(f"Failed to parse grad-frontier.json: {exc}") from None
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA_GRAD_FRONTIER:
        raise PurityRunnerError(
            f"Unsupported grad-frontier schema: {doc.get('schema') if isinstance(doc, dict) else None!r}"
        )
    if not isinstance(doc.get("ext_pool"), list) or not isinstance(doc.get("modules"), dict):
        raise PurityRunnerError("grad-frontier.json missing required ext_pool/modules tables")
    return doc


def load_optional_meta(path: Path | None) -> dict[str, Any] | None:
    """Optionally load `physproof-live/public/data/meta.json` if present."""
    if path is None or not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _domain_boost(mod_name: str) -> float:
    if mod_name.startswith(HIGH_IMPACT_PREFIXES):
        return 10.0
    if mod_name.startswith(SECONDARY_IMPACT_PREFIXES):
        return 5.0
    return 0.0


def _score_graduation_candidate(
    mod_name: str,
    dml: int,
    dtc: int,
    tml: int,
    ttc: int,
    blockers: tuple[str, ...],
    blocker_freq: Counter[str],
) -> tuple[float, bool, int]:
    total = tml + ttc
    dir_total = dml + dtc
    is_direct_leaf = (dir_total == total) and (dir_total > 0)

    if total == 1:
        hop_score = 120.0
    elif total == 2:
        hop_score = 95.0
    else:
        hop_score = max(10.0, 80.0 - 15.0 * (total - 2))

    direct_bonus = 25.0 if is_direct_leaf else round(10.0 * (dir_total / max(1, total)), 4)

    trivial_count = sum(1 for b in blockers if b in TRIVIAL_HYGIENE_BLOCKERS)
    if blockers and trivial_count == len(blockers):
        hygiene_bonus = 30.0
    else:
        hygiene_bonus = 8.0 * trivial_count

    shared_leverage = min(25.0, 0.2 * sum(blocker_freq.get(b, 0) for b in blockers))
    tauceti_penalty = 3.0 * ttc  # Prefer pure Mathlib hygiene removals over deep TauCeti manifold pulls
    score = hop_score + direct_bonus + hygiene_bonus + shared_leverage + _domain_boost(mod_name) - tauceti_penalty
    return round(score, 4), is_direct_leaf, trivial_count


def rank_purity_targets(
    grad_doc: dict[str, Any],
    meta_doc: dict[str, Any] | None = None,
    *,
    top_k: int = 5,
    max_blockers: int = MAX_GRADUATION_BLOCKERS,
) -> dict[str, Any]:
    """Deterministically rank Zero-Mathlib graduation candidates & open debt/Phase-2 targets."""
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if max_blockers < 1:
        raise ValueError(f"max_blockers must be >= 1, got {max_blockers}")

    ext_pool: list[str] = [str(x) for x in grad_doc.get("ext_pool") or []]
    modules_map: dict[str, Any] = grad_doc.get("modules") or {}

    # Pass 1: collect near-zero (1..max_blockers) modules & compute shared blocker frequencies.
    near_zero_rows: list[tuple[str, int, int, int, int, tuple[str, ...]]] = []
    blocker_freq: Counter[str] = Counter()
    one_hop_count = 0
    two_hop_count = 0

    for mod_name, entry in modules_map.items():
        if not isinstance(entry, list) or len(entry) < 5:
            continue
        try:
            dml, dtc, tml, ttc = int(entry[0]), int(entry[1]), int(entry[2]), int(entry[3])
        except (TypeError, ValueError):
            continue
        tot = tml + ttc
        if tot < 1 or tot > max_blockers:
            continue
        if tot == 1:
            one_hop_count += 1
        elif tot == 2:
            two_hop_count += 1
        raw_idxs = entry[4] if isinstance(entry[4], list) else []
        blockers = tuple(
            ext_pool[int(i)]
            for i in raw_idxs
            if isinstance(i, int) and 0 <= i < len(ext_pool)
        )
        for b in blockers:
            blocker_freq[b] += 1
        near_zero_rows.append((str(mod_name), dml, dtc, tml, ttc, blockers))

    # Pass 2: deterministic scoring and sorting of graduation candidates.
    scored_grad: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    for mod_name, dml, dtc, tml, ttc, blockers in near_zero_rows:
        tot = tml + ttc
        score, is_direct, triv_cnt = _score_graduation_candidate(
            mod_name, dml, dtc, tml, ttc, blockers, blocker_freq
        )
        hop_label = f"{tot}-blocker"
        leaf_label = "direct-leaf" if is_direct else "transitive"
        if triv_cnt == len(blockers) and blockers:
            reason = (
                f"Zero-Mathlib {hop_label} {leaf_label} candidate: all {len(blockers)} blocker(s) "
                f"are hygiene/tactic imports ({', '.join(blockers[:3])})."
            )
        else:
            reason = (
                f"Zero-Mathlib {hop_label} {leaf_label} candidate ({tml} Mathlib, {ttc} TauCeti; "
                f"blockers: {', '.join(blockers[:3]) or 'none'})."
            )
        sort_key = (-score, tot, -(dml + dtc), mod_name)
        scored_grad.append(
            (
                sort_key,
                {
                    "target_id": mod_name,
                    "category": "zero_mathlib_graduation",
                    "priority_score": score,
                    "hop_tier": tot,
                    "direct_mathlib": dml,
                    "direct_tauceti": dtc,
                    "transitive_mathlib": tml,
                    "transitive_tauceti": ttc,
                    "total_blockers": tot,
                    "is_direct_leaf": is_direct,
                    "blockers": blockers,
                    "recommended_track": "T4_physproof_gut_pci_tauceti",
                    "live_room": "main",
                    "rationale": reason,
                },
            )
        )

    scored_grad.sort(key=lambda item: item[0])
    grad_targets: list[PurityTarget] = [
        PurityTarget(rank=idx + 1, **row) for idx, (_, row) in enumerate(scored_grad[:top_k])
    ]

    # Pass 3: rank open PhysProof debt roots and Phase-2 targets (augmented by meta.json if present).
    stats = (meta_doc.get("stats") or {}) if isinstance(meta_doc, dict) else {}
    top_blast_mod = str(stats.get("top_blast_module") or "").strip()
    max_blast = int(stats.get("max_blast") or 0)
    total_sorrys = int(stats.get("total_sorrys") or 0)
    total_axioms = int(stats.get("total_custom_axioms") or 0)

    debt_rows: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    seen_debt: set[str] = set()
    for item in PHASE2_AND_DEBT_CATALOG:
        tid = str(item["target_id"])
        seen_debt.add(tid)
        score = float(item["base_score"])
        rationale = str(item["rationale"])
        mod_entry = modules_map.get(tid)
        if isinstance(mod_entry, list) and len(mod_entry) >= 5:
            dml, dtc, tml, ttc = int(mod_entry[0]), int(mod_entry[1]), int(mod_entry[2]), int(mod_entry[3])
            blockers = tuple(
                ext_pool[int(i)] for i in mod_entry[4] if isinstance(i, int) and 0 <= i < len(ext_pool)
            )
        else:
            dml = dtc = tml = ttc = 0
            blockers = ()

        if top_blast_mod and tid == top_blast_mod:
            score = round(score + min(20.0, max_blast * 0.15), 4)
            rationale = (
                f"meta.json top_blast_module (blast={max_blast}, repo sorrys={total_sorrys}, "
                f"axioms={total_axioms}): {rationale}"
            )
        debt_rows.append(
            (
                (-score, item["category"], tid),
                {
                    "target_id": tid,
                    "category": str(item["category"]),
                    "priority_score": round(score, 4),
                    "hop_tier": 0,
                    "direct_mathlib": dml,
                    "direct_tauceti": dtc,
                    "transitive_mathlib": tml,
                    "transitive_tauceti": ttc,
                    "total_blockers": tml + ttc,
                    "is_direct_leaf": (dml + dtc == tml + ttc and (tml + ttc) > 0),
                    "blockers": blockers,
                    "recommended_track": str(item["recommended_track"]),
                    "live_room": str(item["live_room"]),
                    "rationale": rationale,
                },
            )
        )

    if top_blast_mod and top_blast_mod not in seen_debt:
        score = round(180.0 + min(20.0, max_blast * 0.15), 4)
        debt_rows.append(
            (
                (-score, "open_debt_root", top_blast_mod),
                {
                    "target_id": top_blast_mod,
                    "category": "open_debt_root",
                    "priority_score": score,
                    "hop_tier": 0,
                    "direct_mathlib": 0,
                    "direct_tauceti": 0,
                    "transitive_mathlib": 0,
                    "transitive_tauceti": 0,
                    "total_blockers": 0,
                    "is_direct_leaf": False,
                    "blockers": (),
                    "recommended_track": "T4_physproof_gut_pci_tauceti",
                    "live_room": "main",
                    "rationale": f"Dynamic meta.json top_blast_module (blast={max_blast}).",
                },
            )
        )

    debt_rows.sort(key=lambda item: item[0])
    debt_targets: list[PurityTarget] = [
        PurityTarget(rank=idx + 1, **row) for idx, (_, row) in enumerate(debt_rows[:top_k])
    ]

    # Combined top-K attack queue: prioritize graduation candidates alongside top debt/Phase-2 roots.
    combined_pool = [dataclasses.asdict(t) for t in grad_targets] + [
        dataclasses.asdict(t) for t in debt_targets
    ]
    combined_pool.sort(key=lambda d: (-float(d["priority_score"]), d["category"], d["target_id"]))
    attack_queue: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in combined_pool:
        if row["target_id"] in seen_ids:
            continue
        seen_ids.add(row["target_id"])
        row_copy = dict(row)
        row_copy["rank"] = len(attack_queue) + 1
        attack_queue.append(row_copy)
        if len(attack_queue) >= top_k:
            break

    top_shared = [
        {"blocker": b, "near_zero_modules_blocked": cnt}
        for b, cnt in sorted(blocker_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
    ]

    summary_in = grad_doc.get("summary") or {}
    return {
        "schema": "physproof-purity-ranking/v1",
        "grad_frontier_head_sha": str(grad_doc.get("head_sha") or ""),
        "meta_head_sha": str(meta_doc.get("head_sha") or "") if isinstance(meta_doc, dict) else "",
        "max_blockers": max_blockers,
        "top_k": top_k,
        "frontier_summary": {
            "total_modules": int(summary_in.get("total_modules") or len(modules_map)),
            "zero_mathlib": int(summary_in.get("zero_mathlib") or 0),
            "near_zero_le5": len(near_zero_rows),
            "one_hop_candidates": one_hop_count,
            "two_hop_candidates": two_hop_count,
            "meta_total_sorrys": total_sorrys,
            "meta_total_custom_axioms": total_axioms,
            "meta_top_blast_module": top_blast_mod,
            "meta_max_blast": max_blast,
        },
        "top_shared_blockers": top_shared,
        "graduation_candidates": [dataclasses.asdict(t) for t in grad_targets],
        "debt_and_phase2_targets": [dataclasses.asdict(t) for t in debt_targets],
        "attack_queue": attack_queue,
    }


def build_gate_stepper_stages(
    sidecar_report: dict[str, Any],
    ranking: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build 5-stage `room=engine` Gate Stepper snapshot (strictly in-flight, kernel_authority=0)."""
    gate = sidecar_report.get("gate") or {}
    ready = bool(sidecar_report.get("ready_to_execute", False))
    top_q = ranking.get("attack_queue") or []
    lead_target = top_q[0]["target_id"] if top_q else "PhysProof.All"
    grad_cnt = int((ranking.get("frontier_summary") or {}).get("near_zero_le5") or 0)
    one_hop = int((ranking.get("frontier_summary") or {}).get("one_hop_candidates") or 0)

    return [
        {
            "step": "01 · BUILD",
            "status": "active" if ready else ("pass" if gate.get("worktree_root_ok") else "warn"),
            "detail": (
                f"Purity queue ranked ({len(top_q)} targets; {grad_cnt} near-zero <=5 / {one_hop} 1-hop) · "
                f"worktree={sidecar_report.get('worktree_label', 'worktrees')}"
            ),
        },
        {
            "step": "02 · VCG / FUZZ",
            "status": "pass" if gate.get("local_gpu_allowed") else "warn",
            "detail": (
                f"DeskPresence={gate.get('desk_presence_state', 'PRESENT')} · "
                f"local_gpu_allowed={bool(gate.get('local_gpu_allowed', False))} · "
                f"within_window={bool(gate.get('within_window', False))}"
            ),
        },
        {
            "step": "03 · LRAT GATE",
            "status": "pass" if not gate.get("preempt_required") else "warn",
            "detail": (
                f"Tri-Ultra pools={len(sidecar_report.get('tri_ultra_pools') or [])} · "
                f"planned_cu={((sidecar_report.get('night_shift_plan') or {}).get('planned_total_cu', 0.0))}"
            ),
        },
        {
            "step": "04 · LEAN / NANODA",
            "status": "active" if ready else "warn",
            "detail": f"Lead target={lead_target} · kernel_authority=0 (awaiting Lean 4 + nanoda_lib replay)",
        },
        {
            "step": "05 · ED25519 ATTEST",
            "status": "warn",
            "detail": "In-flight room=engine telemetry only; Class-A promotion requires air-gapped engine-attest",
        },
    ]


def build_purity_overnight_report(
    *,
    grad_doc: dict[str, Any],
    meta_doc: dict[str, Any] | None,
    desk: DeskPresenceSnapshot,
    gpu: LocalGpuSnapshot,
    slots: Iterable[SlotPoolState],
    worktree_root: str | Path,
    now_local: dt.datetime,
    armed_by_human: bool = AUTONOMOUS_RSI_DEFAULT_ENABLED,
    allow_outside_window: bool = False,
    top_k: int = 5,
    max_episodes: int = 32,
    max_total_cu: float = 60.0,
    ledger: SharedFleetLedger | None = None,
    sim_ledger_path: Path | None = None,
    policy_model: str = DEFAULT_PHYSPROOF_MODEL,
) -> dict[str, Any]:
    """Assemble and zero-PII-verify the combined Purity-Guided Overnight Discovery report."""
    model_spec = assert_physproof_model_allowed(policy_model, run_scope="standard", target_module_count=1)
    ranking = rank_purity_targets(grad_doc, meta_doc, top_k=top_k)
    sidecar = build_sidecar_report(
        desk=desk,
        gpu=gpu,
        slots=slots,
        worktree_root=worktree_root,
        now_local=now_local,
        armed_by_human=armed_by_human,
        allow_outside_window=allow_outside_window,
        max_episodes=max_episodes,
        max_total_cu=max_total_cu,
        ledger=ledger,
        policy_model=model_spec.canonical_id,
    )
    gate_stepper = build_gate_stepper_stages(sidecar, ranking)

    sim_meta: dict[str, Any] | None = None
    if sim_ledger_path is not None:
        if sim_ledger_path.is_file():
            sim_obj = SimLedger.load(sim_ledger_path)
            sim_obj.carry_forward(
                next_policy_model=model_spec.canonical_id,
                session_tag="purity_overnight_runner",
            )
            loaded_existing = True
        else:
            evolve_ids = [str(item["target_id"]) for item in ranking.get("attack_queue", [])]
            sim_obj = SimLedger(evolve_ids=evolve_ids)
            loaded_existing = False
        episode_total = len(ledger.entries) if ledger is not None else 0
        island_reset = maybe_island_reset_sim_ledger(
            sim_obj,
            episode_count=episode_total,
            policy_model=model_spec.canonical_id,
        )
        sim_sha = sim_obj.save(sim_ledger_path)
        sim_meta = {
            "loaded_existing": loaded_existing,
            "sim_ledger_sha256": sim_sha,
            "policy_model": model_spec.canonical_id,
            "problem_count": len(sim_obj.problems),
            "island_reset_triggered": island_reset,
            "island_reset_interval_episodes": ISLAND_RESET_EPISODE_INTERVAL,
            "rule9_prune_triggers": sim_obj.rule9_prune_triggers(
                current_policy_model=model_spec.canonical_id
            ),
        }

    report = {
        "schema": SCHEMA_PURITY_RUNNER_REPORT,
        "kernel_authority": 0,
        "trust_tier": "unverified_in_flight",
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "policy_model": model_spec.canonical_id,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ready_to_execute": bool(sidecar["ready_to_execute"] and len(ranking["attack_queue"]) > 0),
        "purity_ranking": ranking,
        "sidecar": sidecar,
        "gate_stepper": gate_stepper,
    }
    if sim_meta is not None:
        report["sim_memory"] = sim_meta
        report["sim_ledger_sha256"] = sim_meta["sim_ledger_sha256"]
    _assert_clean_public_json(json.dumps(report, sort_keys=True), context="purity_overnight_report")
    return report


def resolve_engine_ingest_token(
    *,
    allow_op_fallback: bool = True,
    op_item_id: str = DEFAULT_OP_ENGINE_TOKEN_ITEM_ID,
    op_vault: str = DEFAULT_OP_VAULT,
    runner_fn: Callable[..., Any] = subprocess.run,
) -> str:
    """Resolve `ENGINE_INGEST_TOKEN` from env or headless 1Password Bot vault (NEVER echoed)."""
    for env_key in ("PHYSPROOF_ENGINE_INGEST_TOKEN", "ENGINE_INGEST_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val

    if allow_op_fallback:
        op_exe = shutil.which("op") or shutil.which("op.exe")
        if op_exe:
            try:
                proc = runner_fn(
                    [
                        op_exe,
                        "item",
                        "get",
                        op_item_id,
                        "--vault",
                        op_vault,
                        "--fields",
                        "credential",
                        "--reveal",
                    ],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                tok = str(getattr(proc, "stdout", "") or "").strip()
                if getattr(proc, "returncode", 1) == 0 and tok:
                    return tok
            except (subprocess.SubprocessError, OSError):
                pass

    raise PurityRunnerError(
        "Missing ENGINE_INGEST_TOKEN (checked PHYSPROOF_ENGINE_INGEST_TOKEN, ENGINE_INGEST_TOKEN, "
        "and headless 1Password Bot vault item); never pass secrets on argv"
    )


def build_engine_room_url_and_headers(
    endpoint: str,
    token: str | None,
    *,
    op_mode: str = "query",
) -> tuple[str, dict[str, str]]:
    """Build exact `POST` URL & headers for `room=engine` ingest."""
    parsed = urllib.parse.urlsplit(endpoint)
    q = [(k, v) for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True) if k != "room"]
    if op_mode == "query":
        q.append(("room", "engine"))
        op_header = "ingest"
    elif op_mode == "header":
        op_header = "ingest&room=engine"
    else:
        raise ValueError(f"Unsupported op_mode: {op_mode!r} (expected 'query' or 'header')")

    url = urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path or "/", urllib.parse.urlencode(q), "")
    )
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "X-PhysProof-Op": op_header,
        "User-Agent": "physproof-forge-purity-runner/1.0",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return url, headers


def build_engine_telemetry_payload(
    report: dict[str, Any],
    *,
    session_id: str,
    active: bool = True,
    model: str = "PurityOvernightRunner",
) -> dict[str, Any]:
    """Construct a zero-PII `room=engine` Gate Stepper `IngestBatch` payload."""
    if not isinstance(session_id, str) or not session_id.strip():
        raise PurityRunnerError("session_id must be a non-empty string")
    ranking = report.get("purity_ranking") or {}
    queue = ranking.get("attack_queue") or []
    active_module = str(queue[0]["target_id"]) if queue else "PhysProof.All"
    ts_ms = int(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)

    events: list[dict[str, Any]] = []
    # 1. Gate Stepper summary pulse
    stages = report.get("gate_stepper") or []
    stage_brief = " | ".join(f"{s['step']}={str(s['status']).upper()}" for s in stages)
    events.append(
        {
            "kind": "status",
            "module": active_module,
            "ts": ts_ms,
            "text": (
                f"[PURITY-RUNNER|kernel_authority=0] ready={bool(report.get('ready_to_execute'))} "
                f"stepper=({stage_brief})"
            ),
        }
    )

    # 2. Top ranked targets (Zero-Mathlib graduation + debt/Phase-2)
    for idx, item in enumerate(queue[:10]):
        kind = "lean" if item.get("category") == "zero_mathlib_graduation" else "tool"
        blockers_list = list(item.get("blockers") or [])[:3]
        b_txt = ",".join(blockers_list) if blockers_list else "phase2/debt"
        events.append(
            {
                "kind": kind,
                "module": str(item["target_id"]),
                "ts": ts_ms + idx + 1,
                "text": (
                    f"[TARGET #{item['rank']}|{item['category']}] {item['target_id']} "
                    f"score={item['priority_score']} blockers={item['total_blockers']} ({b_txt}) "
                    f"track={item['recommended_track']}"
                ),
            }
        )

    # 3. Sidecar safety gate pulse
    sidecar = report.get("sidecar") or {}
    gate = sidecar.get("gate") or {}
    pools = sidecar.get("tri_ultra_pools") or []
    pool_txt = ", ".join(f"{p['compute_pool']}={p['spendable_cu']}CU" for p in pools)
    events.append(
        {
            "kind": "status",
            "module": active_module,
            "ts": ts_ms + len(events) + 1,
            "text": (
                f"[SIDECAR-GATE] desk={gate.get('desk_presence_state', 'PRESENT')} "
                f"local_gpu={bool(gate.get('local_gpu_allowed'))} "
                f"preempt={bool(gate.get('preempt_required'))} "
                f"worktree={sidecar.get('worktree_label', 'worktrees')} pools=[{pool_txt}]"
            ),
        }
    )

    if len(events) > MAX_INGEST_ROWS:
        raise PurityRunnerError(f"Telemetry batch exceeds {MAX_INGEST_ROWS} rows ({len(events)})")
    for ev in events:
        if ev["kind"] not in ALLOWED_ENGINE_EVENT_KINDS:
            raise PurityRunnerError(f"Invalid room=engine event kind: {ev['kind']!r}")

    batch = {
        "session_id": session_id.strip(),
        "active": bool(active),
        "active_module": active_module,
        "model": model.strip(),
        "events": events,
    }
    encoded = json.dumps(batch, ensure_ascii=False, separators=(",", ":"))
    if len(encoded.encode("utf-8")) > MAX_INGEST_BYTES:
        raise PurityRunnerError(f"Telemetry payload exceeds {MAX_INGEST_BYTES} B limit")
    _assert_clean_public_json(encoded, context="room_engine_telemetry_batch")
    return batch


def emit_engine_room_telemetry(
    *,
    report: dict[str, Any],
    endpoint: str = DEFAULT_LIVE_ENDPOINT,
    token: str | None = None,
    session_id: str | None = None,
    op_mode: str = "query",
    dry_run: bool = False,
    allow_op_fallback: bool = True,
    urlopen_fn: Callable[..., Any] = urllib.request.urlopen,
    timeout_s: int = 15,
) -> dict[str, Any]:
    """Emit zero-PII `room=engine` Gate Stepper telemetry (dry-run skips network & token)."""
    sid = session_id or f"purity-night-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d')}"
    batch = build_engine_telemetry_payload(report, session_id=sid, active=bool(report.get("ready_to_execute")))
    body_bytes = json.dumps(batch, ensure_ascii=False).encode("utf-8")

    if dry_run:
        url, headers = build_engine_room_url_and_headers(endpoint, token=None, op_mode=op_mode)
        return {
            "ok": True,
            "dry_run": True,
            "room": "engine",
            "url": url,
            "op_header": headers["X-PhysProof-Op"],
            "session_id": sid,
            "event_count": len(batch["events"]),
            "payload_bytes": len(body_bytes),
        }

    resolved_token = token.strip() if isinstance(token, str) and token.strip() else resolve_engine_ingest_token(
        allow_op_fallback=allow_op_fallback
    )
    url, headers = build_engine_room_url_and_headers(endpoint, resolved_token, op_mode=op_mode)
    req = urllib.request.Request(url, data=body_bytes, method="POST", headers=headers)
    try:
        with urlopen_fn(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            parsed_resp = json.loads(raw) if raw.strip() else {"ok": True}
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:240]
        raise PurityRunnerError(
            f"room=engine ingest HTTP {exc.code}: {_redact_secrets(err_body)}"
        ) from None
    except Exception as exc:
        raise PurityRunnerError(
            f"room=engine ingest network error: {_redact_secrets(str(exc)[:240])}"
        ) from None

    return {
        "ok": True,
        "dry_run": False,
        "room": "engine",
        "url": url,
        "op_header": headers["X-PhysProof-Op"],
        "session_id": sid,
        "event_count": len(batch["events"]),
        "payload_bytes": len(body_bytes),
        "response": parsed_resp,
    }


def _default_grad_frontier_path() -> Path:
    env_p = os.environ.get("PHYSPROOF_GRAD_FRONTIER", "").strip()
    if env_p:
        return Path(env_p)
    repo_root = Path(__file__).resolve().parent.parent
    return repo_root.parent / "physproof-live" / "public" / "data" / "grad-frontier.json"


def _default_meta_json_path() -> Path:
    env_p = os.environ.get("PHYSPROOF_META_JSON", "").strip()
    if env_p:
        return Path(env_p)
    repo_root = Path(__file__).resolve().parent.parent
    return repo_root.parent / "physproof-live" / "public" / "data" / "meta.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Purity-Guided Overnight Discovery Runner (Zero-Mathlib Frontier + DeskPresence Sidecar + room=engine Telemetry)"
    )
    parser.add_argument(
        "--grad-frontier",
        type=Path,
        default=_default_grad_frontier_path(),
        help="Path to physproof-live/public/data/grad-frontier.json",
    )
    parser.add_argument(
        "--meta-json",
        type=Path,
        default=_default_meta_json_path(),
        help="Optional path to physproof-live/public/data/meta.json",
    )
    parser.add_argument(
        "--worktree-root",
        default=os.environ.get("PHYSPROOF_NIGHTLY_WORKTREE_ROOT", DEFAULT_WORKTREE_ROOT),
        help="Isolated nightly worktree root (outside live repos)",
    )
    parser.add_argument(
        "--desk-presence-url",
        default=os.environ.get("DESK_PRESENCE_STATUS_URL", DEFAULT_DESK_PRESENCE_URL),
    )
    parser.add_argument("--endpoint", default=DEFAULT_LIVE_ENDPOINT)
    parser.add_argument("--dry-run", action="store_true", help="Rank & preflight without live execution")
    parser.add_argument(
        "--emit-telemetry",
        action="store_true",
        help="Emit zero-PII room=engine Gate Stepper telemetry (dry-run validates payload only)",
    )
    parser.add_argument(
        "--arm-bounded-night-shift",
        action="store_true",
        help="Explicitly arm a single bounded night-shift run (default OFF)",
    )
    parser.add_argument("--allow-outside-window", action="store_true")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-episodes", type=int, default=32)
    parser.add_argument("--max-cu", type=float, default=60.0)
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--sim-ledger", type=Path, default=None, help="Optional zero-PII ForgeSIM sim_ledger.json path")
    parser.add_argument("--policy-model", default=DEFAULT_PHYSPROOF_MODEL, help="Validated >= Neon policy model")
    parser.add_argument("--report-out", type=Path, default=None, help="Optional JSON report output path")
    args = parser.parse_args(argv)

    grad_doc = load_grad_frontier(args.grad_frontier)
    meta_doc = load_optional_meta(args.meta_json)

    desk = probe_desk_presence(args.desk_presence_url)
    gpu = probe_local_gpu()
    slots = probe_tri_ultra_slots_from_bitflux()
    ledger_path = Path.home() / ".config" / "bitflux" / "shared_cu_ledger.json"
    ledger = SharedFleetLedger(path=ledger_path) if ledger_path.is_file() else SharedFleetLedger()
    now_local = dt.datetime.now().astimezone()

    report = build_purity_overnight_report(
        grad_doc=grad_doc,
        meta_doc=meta_doc,
        desk=desk,
        gpu=gpu,
        slots=slots,
        worktree_root=args.worktree_root,
        now_local=now_local,
        armed_by_human=bool(args.arm_bounded_night_shift),
        allow_outside_window=bool(args.allow_outside_window),
        top_k=args.top_k,
        max_episodes=args.max_episodes,
        max_total_cu=args.max_cu,
        ledger=ledger,
        sim_ledger_path=args.sim_ledger,
        policy_model=args.policy_model,
    )

    if args.emit_telemetry:
        tel = emit_engine_room_telemetry(
            report=report,
            endpoint=args.endpoint,
            session_id=args.session_id,
            dry_run=bool(args.dry_run),
        )
        report["telemetry_dispatch"] = tel
        _assert_clean_public_json(json.dumps(report, sort_keys=True), context="purity_overnight_report_with_telemetry")

    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(rendered, encoding="utf-8")

    print(rendered, end="")
    if args.dry_run:
        return 0 if report["sidecar"]["gate"]["worktree_root_ok"] else 1
    return 0 if report["ready_to_execute"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
