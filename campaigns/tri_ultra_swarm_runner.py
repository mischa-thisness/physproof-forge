#!/usr/bin/env python3
"""Concurrent 3-Pool Tri-Ultra Colab GPU Swarm Orchestrator & 4-Channel Live Telemetry.

Pure Python >= 3.10 standard library (zero third-party dependencies, `kernel_authority == 0`,
zero PII / emails / surnames / local workstation paths / hostnames / raw tokens).

Coordinates simultaneous GPU runs across Google AI Ultra pools (`U1`, `U2`, `U3`) while
enforcing every ratified governance ratchet from `campaigns/fleet_arbiter.py` and
`campaigns/colab_runner.py`:
  - Per-run CU ceiling: `<= 25.0 CU` (`TRI_ULTRA_MAX_CU_PER_RUN`);
  - Hard swarm ceiling: `<= 100.0 CU` (inside `115.0 CU/day` `physproof_verified_metal`
    guaranteed fair-share while protecting `50.0 CU/day` for `pt_protopia`);
  - 3-pool reserve floor: `>= 5,500.0 CU` (`U1 >= 3,500`, `U2 >= 1,000`, `U3 >= 1,000`);
  - Strict FP64 hardware lock: `requires_fp64=True` allowed ONLY on `h100`, `a100`, or
    `cpu-highram` (`g4`, `l4`, `t4`, `tpu-v6e` fail closed);
  - Mutual sibling protection: snapshots pre-existing sessions across all 3 pools before
    launch and refuses to stop any foreign or pre-existing session;
  - Dual-layer orphan teardown: detached boot-time `<= 90 min` POSIX TTL dead-man self-kill
    watchdog inside every VM + caller `finally:` stop & post-stop verification;
  - 4-channel live dashboard sync:
      1. 500 ms live compute cards via `bitflux-colab` auto-wrapped `compute_telem.py`
         (`PHYSPROOF_LIVE_ROOM=control|lab`, `--target <label>`);
      2. Real-time room dispatches (`forge/autophysis_stream.py` `[DISPATCH|...]`);
      3. Append-only `#lab/quest` updates (`campaigns/quest_publisher.py`);
      4. Append-only `SharedFleetLedger` + zero-PII Bitflux telemetry events.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import dataclasses
from dataclasses import dataclass, field
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Iterable, Sequence

from campaigns.colab_runner import (
    ALLOWED_EXPEDITION_PREFIXES,
    COLAB_SKUS,
    FP64_ALLOWED_GPU_SKUS,
    MAX_CPU_TTL_MINUTES,
    MAX_GPU_TTL_MINUTES,
    SESSION_NAME_RE,
    CircuitBreakerTrippedError,
    SiblingSessionProtectionError,
    normalize_sku,
    render_in_vm_ttl_watchdog_script,
)
from campaigns.fleet_arbiter import (
    FIFO_HARVEST_SLOT_THRESHOLD_CU,
    PER_SLOT_RESERVE_FLOOR_CU,
    TENANT_PHYSPROOF,
    TRI_ULTRA_MAX_CU_PER_RUN,
    TRI_ULTRA_SLOTS,
    TRI_ULTRA_TOTAL_RESERVE_FLOOR_CU,
    FleetSpendEntry,
    SharedFleetLedger,
    SlotPoolState,
    assert_cross_fleet_session_safe,
    select_tri_ultra_slot,
)
from forge.autophysis_stream import (
    ALLOWED_ROOMS,
    build_autophysis_payload,
    emit_autophysis_event,
)
from campaigns.paid_session import (
    NotSafeToStartError,
    PaidSession,
    exit_on_sigterm,
)
from guards.pple_receipt import assert_zero_pii

SCHEMA_SWARM_PLAN = "physproof-tri-ultra-swarm-plan/v1"
SCHEMA_SWARM_RECEIPT = "physproof-tri-ultra-swarm-receipt/v1"

SWARM_HARD_CAP_CU: float = 100.0
DEFAULT_SWARM_TIMEOUT_S: int = 5400  # 90 min matching MAX_GPU_TTL_MINUTES
FP64_FALLBACK_CHAIN: tuple[str, ...] = ("h100", "a100", "cpu-highram")
FP32_GPU_FALLBACK_CHAIN: tuple[str, ...] = ("g4", "h100", "l4")

_SKU_TO_COLAB_FLAG: dict[str, tuple[str, ...]] = {
    "h100": ("--gpu", "H100"),
    "a100": ("--gpu", "A100", "--high-mem"),
    "g4": ("--gpu", "G4"),
    "l4": ("--gpu", "L4"),
    "t4": ("--gpu", "T4", "--high-mem"),
    "cpu-highram": ("--high-mem",),
}

_TRANSIENT_503_RE = re.compile(
    r"503|service\s+unavailable|capacity|no\s+backend|quota|cannot\s+assign|unavailable",
    re.IGNORECASE,
)
_SESSION_LINE_RE = re.compile(r"\b(exp-[a-z0-9-]+|[a-z0-9][a-z0-9-]{2,62})\b")


@dataclass(frozen=True)
class SwarmJobSpec:
    """Declarative specification for one bounded Colab job inside a 3-pool swarm wave."""

    job_id: str
    wave: int  # 1 or 2
    track: str  # "track_a_clfcbf" | "track_b_sbi18d"
    title: str
    preferred_slot: str  # "u1" | "u2" | "u3" | "auto"
    session_name: str
    sku: str
    fallback_skus: tuple[str, ...]
    estimated_cu: float
    ttl_minutes: int
    requires_fp64: bool
    live_room: str  # "control" | "lab" | "engine" | "main"
    target_label: str
    epistemic_class: str  # "candidate_for_class_a_kernel" | "class_c_empirical_quarantined"
    script_kind: str  # "u1_fp64_boed" | "u2_clfcbf_train_s0" | "u3_sbi_flow" | "u1_clfcbf_s1" | "u3_clfcbf_s2"
    remote_result_path: str


DEFAULT_SWARM_JOBS: tuple[SwarmJobSpec, ...] = (
    SwarmJobSpec(
        job_id="W1_U1_TRACK_B_FP64_BOED",
        wave=1,
        track="track_b_sbi18d",
        title="Track B: Strict-FP64 18D BlackJAX NUTS/NSS + CLASS/smelli + Differentiable IPM-BOED",
        preferred_slot="u1",
        session_name="exp-uv-fp64-u1-18d",
        sku="h100",
        fallback_skus=("a100", "cpu-highram"),
        estimated_cu=20.0,
        ttl_minutes=85,
        requires_fp64=True,
        live_room="lab",
        target_label="U1 TrackB 18D FP64 BOED",
        epistemic_class="class_c_empirical_quarantined",
        script_kind="u1_fp64_boed",
        remote_result_path="/content/track_b_u1_fp64_result.json",
    ),
    SwarmJobSpec(
        job_id="W1_U2_TRACK_A_CLFCBF_S0",
        wave=1,
        track="track_a_clfcbf",
        title="Track A: STE-QAT + PGD-CEGIS Neural CLF-CBF (8D Plaquette + 12D Quadrotor Shard 0)",
        preferred_slot="u2",
        session_name="exp-ctrl-clfcbf-u2-s0",
        sku="g4",
        fallback_skus=("h100", "l4"),
        estimated_cu=20.0,
        ttl_minutes=85,
        requires_fp64=False,
        live_room="control",
        target_label="U2 TrackA CLF-CBF 8D+12D S0",
        epistemic_class="candidate_for_class_a_kernel",
        script_kind="u2_clfcbf_train_s0",
        remote_result_path="/content/track_a_u2_s0_result.json",
    ),
    SwarmJobSpec(
        job_id="W1_U3_TRACK_B_SBI_FLOW",
        wave=1,
        track="track_b_sbi18d",
        title="Track B: 18D Real-Sim Bank + 5x Affine Coupling Ensemble + Flow Matching + SBC/TARP/OOD",
        preferred_slot="u3",
        session_name="exp-uv-sbi-u3-18d",
        sku="g4",
        fallback_skus=("h100", "l4"),
        estimated_cu=18.0,
        ttl_minutes=85,
        requires_fp64=False,
        live_room="lab",
        target_label="U3 TrackB 18D Neural SBI",
        epistemic_class="class_c_empirical_quarantined",
        script_kind="u3_sbi_flow",
        remote_result_path="/content/track_b_u3_sbi_result.json",
    ),
    SwarmJobSpec(
        job_id="W2_U1_TRACK_A_CLFCBF_S1_LEAN",
        wave=2,
        track="track_a_clfcbf",
        title="Track A: 12D Quadrotor Distributed BaB Shard 1 + Remote Lean v4.37.0 CIC_0 Check",
        preferred_slot="u1",
        session_name="exp-ctrl-clfcbf-u1-s1",
        sku="g4",
        fallback_skus=("h100", "l4"),
        estimated_cu=18.0,
        ttl_minutes=75,
        requires_fp64=False,
        live_room="control",
        target_label="U1 TrackA 12D S1 + Lean v4.37",
        epistemic_class="candidate_for_class_a_kernel",
        script_kind="u1_clfcbf_s1",
        remote_result_path="/content/track_a_u1_s1_result.json",
    ),
    SwarmJobSpec(
        job_id="W2_U3_TRACK_A_CLFCBF_S2",
        wave=2,
        track="track_a_clfcbf",
        title="Track A: 12D Quadrotor Distributed BaB Shard 2 (Parallel Completion)",
        preferred_slot="u3",
        session_name="exp-ctrl-clfcbf-u3-s2",
        sku="g4",
        fallback_skus=("l4", "h100"),
        estimated_cu=14.0,
        ttl_minutes=75,
        requires_fp64=False,
        live_room="control",
        target_label="U3 TrackA 12D S2 BaB",
        epistemic_class="candidate_for_class_a_kernel",
        script_kind="u3_clfcbf_s2",
        remote_result_path="/content/track_a_u3_s2_result.json",
    ),
)


def validate_swarm_job_fp64_sku(job: SwarmJobSpec) -> list[str]:
    """Fail-closed precision lock: reject FP64 jobs routed to non-FP64 GPU/TPU SKUs."""
    violations: list[str] = []
    candidate_skus = (job.sku,) + tuple(job.fallback_skus)
    for raw_sku in candidate_skus:
        sk = normalize_sku(raw_sku)
        spec = COLAB_SKUS.get(sk)
        if spec is None:
            violations.append(f"unknown_sku:{job.job_id}:{raw_sku}")
            continue
        if job.requires_fp64 and spec.is_accelerator and sk not in FP64_ALLOWED_GPU_SKUS:
            violations.append(f"fp64_sku_forbidden:{job.job_id}:{sk}")
    return violations


def validate_swarm_job_metadata(job: SwarmJobSpec) -> list[str]:
    """Validate session naming, TTL lease bounds, live room, and FP64 SKU precision lock."""
    violations: list[str] = []
    sname = (job.session_name or "").strip().lower()
    if not SESSION_NAME_RE.match(sname):
        violations.append(f"invalid_session_name:{job.job_id}:{job.session_name!r}")
    if not any(sname.startswith(p) for p in ALLOWED_EXPEDITION_PREFIXES):
        violations.append(f"session_prefix_not_expedition:{job.job_id}:{sname}")
    if job.live_room not in ALLOWED_ROOMS:
        violations.append(f"invalid_live_room:{job.job_id}:{job.live_room!r}")
    if not math.isfinite(job.estimated_cu) or job.estimated_cu <= 0.0:
        violations.append(f"invalid_estimated_cu:{job.job_id}:{job.estimated_cu!r}")
    elif job.estimated_cu > TRI_ULTRA_MAX_CU_PER_RUN:
        violations.append(
            f"per_run_cap_exceeded:{job.job_id}:{job.estimated_cu:.2f}>{TRI_ULTRA_MAX_CU_PER_RUN:.1f}"
        )
    sku_key = normalize_sku(job.sku)
    sku_spec = COLAB_SKUS.get(sku_key)
    max_ttl = (
        sku_spec.max_ttl_minutes
        if sku_spec is not None
        else (MAX_GPU_TTL_MINUTES if sku_key != "cpu-highram" else MAX_CPU_TTL_MINUTES)
    )
    if job.ttl_minutes <= 0 or job.ttl_minutes > max_ttl:
        violations.append(f"ttl_out_of_bounds:{job.job_id}:{job.ttl_minutes}>{max_ttl}")
    violations.extend(validate_swarm_job_fp64_sku(job))
    return violations


def plan_swarm_wave(
    *,
    jobs: Sequence[SwarmJobSpec] = DEFAULT_SWARM_JOBS,
    slots: Iterable[SlotPoolState],
    ledger: SharedFleetLedger | None = None,
    max_swarm_cu: float = SWARM_HARD_CAP_CU,
    utc_date: str | None = None,
    pre_existing_sessions_by_slot: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Build and fail-closed validate a concurrent 3-pool Tri-Ultra GPU swarm execution plan."""
    violations: list[str] = []
    if not math.isfinite(max_swarm_cu) or max_swarm_cu <= 0.0 or max_swarm_cu > SWARM_HARD_CAP_CU:
        violations.append(
            f"swarm_cap_out_of_bounds:{max_swarm_cu:.2f} (allowed (0, {SWARM_HARD_CAP_CU:.1f}])"
        )

    slot_list = list(slots)
    sim_ledger = SharedFleetLedger(entries=ledger.entries if ledger else ())
    target_day = utc_date or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    pre_map = {k.lower(): tuple(v) for k, v in (pre_existing_sessions_by_slot or {}).items()}

    seen_sessions: set[str] = set()
    planned_jobs: list[dict[str, Any]] = []
    total_estimated_cu = 0.0

    # Track live mutable balances across planned jobs so cumulative drain is checked honestly
    slot_balances: dict[str, SlotPoolState] = {s.slot.lower(): s for s in slot_list}

    for job in jobs:
        j_viols = validate_swarm_job_metadata(job)
        sname = job.session_name.strip().lower()
        if sname in seen_sessions:
            j_viols.append(f"duplicate_session_name:{sname}")
        seen_sessions.add(sname)

        # Reject colliding with any pre-existing session on any slot
        for sl_k, pre_list in pre_map.items():
            if sname in {p.lower() for p in pre_list}:
                j_viols.append(f"collides_with_pre_existing_session:{sl_k}:{sname}")

        verdict = select_tri_ultra_slot(
            tenant=TENANT_PHYSPROOF,
            session_name=sname,
            sku=job.sku,
            estimated_cu=job.estimated_cu,
            slots=slot_balances.values(),
            ledger=sim_ledger,
            utc_date=target_day,
            requires_fp64=job.requires_fp64,
            has_wan_download=False,
            preferred_slot=job.preferred_slot,
            allow_idle_work_steal=False,
        )
        if not verdict.ok:
            j_viols.extend(f"{job.job_id}:{v}" for v in verdict.violations)

        total_estimated_cu = round(total_estimated_cu + max(0.0, float(job.estimated_cu)), 6)
        if total_estimated_cu > max_swarm_cu:
            j_viols.append(
                f"swarm_cap_exceeded:{job.job_id}:{total_estimated_cu:.2f}>{max_swarm_cu:.2f}"
            )

        violations.extend(j_viols)
        chosen = verdict.chosen_slot
        if verdict.ok and chosen is not None and not j_viols:
            old_st = slot_balances[chosen]
            slot_balances[chosen] = SlotPoolState(
                slot=old_st.slot,
                authenticated=old_st.authenticated,
                balance_cu=round(old_st.balance_cu - job.estimated_cu, 6),
                active_sessions=old_st.active_sessions,
                live_burn_cu_hr=old_st.live_burn_cu_hr,
            )
            sim_ledger.append(
                FleetSpendEntry(
                    run_id=f"plan-{job.job_id.lower()}",
                    utc_date=target_day,
                    timestamp_utc=f"{target_day}T00:00:00Z",
                    tenant=TENANT_PHYSPROOF,
                    slot=chosen,
                    session_name=sname,
                    sku=normalize_sku(job.sku),
                    cu_spent=job.estimated_cu,
                    status="PLANNED",
                )
            )

        planned_jobs.append(
            {
                "job_id": job.job_id,
                "wave": job.wave,
                "track": job.track,
                "title": job.title,
                "session_name": sname,
                "chosen_slot": chosen,
                "compute_pool": verdict.compute_pool_badge,
                "sku": normalize_sku(job.sku),
                "fallback_skus": [normalize_sku(x) for x in job.fallback_skus],
                "requires_fp64": job.requires_fp64,
                "estimated_cu": job.estimated_cu,
                "ttl_minutes": job.ttl_minutes,
                "live_room": job.live_room,
                "target_label": job.target_label,
                "epistemic_class": job.epistemic_class,
                "status": "READY" if not j_viols else "BLOCKED",
                "violations": j_viols,
            }
        )

    plan = {
        "schema": SCHEMA_SWARM_PLAN,
        "utc_date": target_day,
        "kernel_authority": 0,
        "max_swarm_cu": max_swarm_cu,
        "total_estimated_cu": total_estimated_cu,
        "fifo_harvest_active": any(
            s.balance_cu > FIFO_HARVEST_SLOT_THRESHOLD_CU for s in slot_list if s.authenticated
        ),
        "remaining_treasury_after_plan_cu": round(
            sum(s.balance_cu for s in slot_balances.values() if s.authenticated), 4
        ),
        "reserve_floor_cu": TRI_ULTRA_TOTAL_RESERVE_FLOOR_CU,
        "ok": len(violations) == 0,
        "violations": violations,
        "jobs": planned_jobs,
    }
    assert_zero_pii(json.dumps(plan, sort_keys=True), context="tri_ultra_swarm_plan")
    return plan


def load_live_slot_states_from_bitflux(
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[SlotPoolState]:
    """Query live U1/U2/U3 CU balances from `bitflux-colab status --json` (zero PII stored)."""
    proc = runner(
        ["bitflux-colab", "status", "--json"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"bitflux-colab status --json failed (rc={proc.returncode})")
    doc = json.loads(proc.stdout)
    slot_key_map = {"primary": "u1", "secondary": "u2", "tertiary": "u3"}
    by_slot = (
        doc.get("by_slot")
        or doc.get("colab", {}).get("by_slot")
        or doc.get("treasury", {}).get("colab", {}).get("by_slot")
        or doc.get("slots")
        or {}
    )
    out: list[SlotPoolState] = []
    for raw_k, short_k in slot_key_map.items():
        info = by_slot.get(raw_k) or by_slot.get(short_k) or {}
        if not info:
            continue
        out.append(
            SlotPoolState(
                slot=short_k,
                authenticated=bool(info.get("authenticated", False)),
                balance_cu=float(info.get("balance_cu", 0.0)),
                active_sessions=(),
                live_burn_cu_hr=float(info.get("live_burn_cu_hr", 0.0)),
            )
        )
    if len(out) < 3:
        # Fallback to surplus_budget.json (zero-PII) if status --json uses a compact schema
        sb_path = Path.home() / ".config" / "bitflux" / "surplus_budget.json"
        if sb_path.is_file():
            sb = json.loads(sb_path.read_text(encoding="utf-8"))
            pools = sb.get("pools", {})
            out = []
            for badge, short_k in (("U1", "u1"), ("U2", "u2"), ("U3", "u3")):
                p = pools.get(badge, {})
                out.append(
                    SlotPoolState(
                        slot=short_k,
                        authenticated=bool(p.get("authenticated", False)),
                        balance_cu=float(p.get("balance_cu", 0.0)),
                        active_sessions=(),
                        live_burn_cu_hr=float(p.get("live_burn_cu_hr", 0.0)),
                    )
                )
    return out


def list_slot_sessions(
    slot: str,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> tuple[str, ...]:
    """Snapshot currently active session names/endpoints on `slot` (`u1`|`u2`|`u3`).

    Raises if the listing fails: an unreadable list is not an empty one.
    """
    proc = runner(
        ["bitflux-colab", "--slot", slot, "sessions"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
        timeout=45,
    )
    if proc.returncode != 0:
        raise NotSafeToStartError(f"Cannot list the machines on {slot.upper()} (rc={proc.returncode})")
    blob = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if "no active sessions" in blob.lower():
        return ()
    found: list[str] = []
    for line in blob.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("─", "╭", "╰", "│", "Name", "Session", "[colab]")):
            continue
        # Parse `[alias] endpoint | Hardware: ...`
        m_alias = re.match(r"^\[([^\]]+)\]\s+([A-Za-z0-9_-]+)", stripped)
        if m_alias:
            al = m_alias.group(1).strip().lower()
            ep = m_alias.group(2).strip().lower()
            for tok in (al, ep):
                if tok and tok != "?" and SESSION_NAME_RE.match(tok) and tok not in found:
                    found.append(tok)
            continue
        parts = stripped.split()
        if parts:
            cand = parts[0].strip("│[] ").lower()
            if SESSION_NAME_RE.match(cand) and cand not in found:
                found.append(cand)
    return tuple(found)


def emit_live_dashboard_dispatch(
    *,
    room: str,
    trigger: str,
    title: str,
    summary: str,
    module: str,
    delta: str = "",
    physics: str = "",
    breakthrough: str = "",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Send a zero-PII live dispatch banner to `https://physproof.thisness.us/#live`."""
    kwargs: dict[str, Any] = {
        "room": room,
        "trigger": trigger,
        "title": title,
        "summary": summary,
        "module": module,
        "delta": delta,
        "physics": physics,
        "breakthrough": breakthrough,
        "model": "Tri-Ultra 3-Pool GPU Swarm",
    }
    if room == "control":
        kwargs["engine"] = "control"
    elif room == "lab":
        kwargs["lab"] = "quest"
    else:
        kwargs["engine"] = "swarm"
    payload = build_autophysis_payload(**kwargs)
    return emit_autophysis_event(payload, room=room, dry_run=dry_run)


def probe_live_dashboards(*, dry_run: bool = False) -> dict[str, Any]:
    """Verify live HTTP 200 delivery to `https://physproof.thisness.us/` (`control` & `lab`)."""
    results: dict[str, Any] = {}
    for room, mod in (
        ("control", "PhysProof.NeuralControl.ClfCbfCrownND"),
        ("lab", "PhysProof.Wave2.SbiFlowBoed18D"),
    ):
        res = emit_live_dashboard_dispatch(
            room=room,
            trigger="checkpoint",
            title=f"Tri-Ultra 3-Pool GPU Swarm Live Handshake ({room})",
            summary=(
                "Zero-PII telemetry handshake verified prior to Wave 1 concurrent U1+U2+U3 "
                "GPU provisioning (kernel_authority=0, <=100 CU cap, 90m TTL watchdogs)."
            ),
            module=mod,
            delta="0.00 CU pre-flight",
            dry_run=dry_run,
        )
        results[room] = {"ok": bool(res.get("ok")), "dry_run": dry_run, "room": room}
    ok = all(v["ok"] for v in results.values())
    out = {"ok": ok, "dry_run": dry_run, "rooms": results}
    assert_zero_pii(json.dumps(out, sort_keys=True), context="probe_live_dashboards")
    return out


def _build_remote_script_for_job(
    job: SwarmJobSpec,
    *,
    artifact_dir: Path,
    extra_context: dict[str, Any] | None = None,
) -> Path:
    """Emit the ephemeral Colab Python script for `job` into `artifact_dir`."""
    ctx = extra_context or {}
    if job.script_kind == "u1_fp64_boed":
        from wave2.sbi_flow_boed_18d import build_u1_fp64_two_sampler_boed_script

        code = build_u1_fp64_two_sampler_boed_script(
            output_path=job.remote_result_path,
            session_name=job.session_name,
        )
    elif job.script_kind == "u3_sbi_flow":
        from wave2.sbi_flow_boed_18d import build_u3_sbi_flow_training_script

        code = build_u3_sbi_flow_training_script(
            output_path=job.remote_result_path,
            session_name=job.session_name,
        )
    elif job.script_kind == "u2_clfcbf_train_s0":
        from control.clf_cbf_crown_nd import build_colab_clfcbf_gpu_script

        code = build_colab_clfcbf_gpu_script(
            mode="train_and_shard0",
            output_path=job.remote_result_path,
            session_name=job.session_name,
            shard_index=0,
            num_shards=3,
        )
    elif job.script_kind == "u1_clfcbf_s1":
        from control.clf_cbf_crown_nd import build_colab_clfcbf_gpu_script

        code = build_colab_clfcbf_gpu_script(
            mode="bab_shard_and_lean_v437",
            output_path=job.remote_result_path,
            session_name=job.session_name,
            shard_index=1,
            num_shards=3,
            trained_bundle_b64=str(ctx.get("trained_12d_bundle_b64", "")),
            lean_certs_b64=dict(ctx.get("lean_certs_b64", {})),
        )
    elif job.script_kind == "u3_clfcbf_s2":
        from control.clf_cbf_crown_nd import build_colab_clfcbf_gpu_script

        code = build_colab_clfcbf_gpu_script(
            mode="bab_shard_only",
            output_path=job.remote_result_path,
            session_name=job.session_name,
            shard_index=2,
            num_shards=3,
            trained_bundle_b64=str(ctx.get("trained_12d_bundle_b64", "")),
        )
    else:
        raise ValueError(f"Unknown script_kind: {job.script_kind!r}")

    script_path = artifact_dir / f"{job.job_id.lower()}.py"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(code, encoding="utf-8", newline="\n")
    return script_path


def _provision_slot_with_failover(*, session: PaidSession, job: SwarmJobSpec) -> tuple[str, str]:
    """Provision `job.session_name` with fail-closed FP64-safe SKU failover."""
    viols = validate_swarm_job_fp64_sku(job)
    if viols:
        raise CircuitBreakerTrippedError("FP64 SKU lock tripped before provisioning", viols)

    candidates = (normalize_sku(job.sku),) + tuple(normalize_sku(x) for x in job.fallback_skus)
    fallback_reasons: list[str] = []
    for sk in candidates:
        flags = _SKU_TO_COLAB_FLAG.get(sk)
        if flags is None:
            continue
        proc = session.new(flags)
        if proc.returncode == 0:
            return sk, ("; ".join(fallback_reasons) if fallback_reasons else "primary_sku_allocated")
        session.stop_or_raise()
        err_blob = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
        if _TRANSIENT_503_RE.search(err_blob):
            fallback_reasons.append(f"{sk}_http_503_unavailable")
            continue
        raise RuntimeError(
            f"Colab provision failed on {session.slot} ({job.session_name}, {sk}): {err_blob[-300:]}"
        )
    raise RuntimeError(
        f"All candidate SKUs exhausted on {session.slot} for {job.session_name}: {fallback_reasons}"
    )


def _arm_in_vm_watchdog(
    *,
    slot: str,
    session_name: str,
    sku: str,
    ttl_minutes: int,
    requires_fp64: bool,
    artifact_dir: Path,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> None:
    """Deploy the detached boot-time POSIX TTL dead-man self-kill watchdog inside the VM."""
    sh_script = render_in_vm_ttl_watchdog_script(
        session_name=session_name,
        sku=sku,
        ttl_minutes=ttl_minutes,
        requires_fp64=requires_fp64,
    )
    py_arm = (
        "import pathlib, subprocess\n"
        f"p = pathlib.Path('/tmp/pp_watchdog_{session_name.replace('-', '_')}.sh')\n"
        f"p.write_text({sh_script!r}, encoding='utf-8')\n"
        "p.chmod(0o755)\n"
        "subprocess.Popen(['bash', str(p)], start_new_session=True, "
        "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        f"print('WATCHDOG_ARMED ttl_minutes={ttl_minutes} sku={sku}')\n"
    )
    arm_file = artifact_dir / f"arm_watchdog_{session_name}.py"
    arm_file.write_text(py_arm, encoding="utf-8", newline="\n")
    proc = runner(
        [
            "bitflux-colab",
            "--slot",
            slot,
            "--no-stream",
            "exec",
            "-s",
            session_name,
            "-f",
            str(arm_file),
            "--timeout",
            "120",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to arm in-VM watchdog on {slot}/{session_name}: {(proc.stderr or proc.stdout)[-300:]}"
        )


def _run_single_swarm_job(
    *,
    job: SwarmJobSpec,
    slot: str,
    pre_existing_sessions: tuple[str, ...],
    artifact_dir: Path,
    live_telemetry: bool,
    session: PaidSession,
    cancelled: threading.Event,
    extra_context: dict[str, Any] | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Execute one bounded Colab GPU job with live 500ms streaming and fail-safe `finally:` stop."""
    t0 = time.perf_counter()
    badge = slot.upper()
    allocated_sku = ""
    fallback_reason = ""
    local_result_path = artifact_dir / f"{job.job_id.lower()}_result.json"
    result_payload: dict[str, Any] = {}
    status = "FAILED"
    error_msg = ""

    try:
        assert_cross_fleet_session_safe(
            caller_tenant=TENANT_PHYSPROOF,
            target_session=job.session_name,
            owned_sessions=(job.session_name,),
            pre_existing_sessions=pre_existing_sessions,
        )
        session.check_before_start()
        if live_telemetry:
            emit_live_dashboard_dispatch(
                room=job.live_room,
                trigger="build_wave",
                title=f"[{badge}] Provisioning {job.target_label}",
                summary=f"Launching {job.session_name} ({job.sku.upper()}, TTL={job.ttl_minutes}m, cap={job.estimated_cu:.1f} CU).",
                module="PhysProof.Forge.TriUltraSwarm",
                delta=f"pool={badge} sku={job.sku}",
            )

        if cancelled.is_set():
            raise RuntimeError("swarm interrupted before the start")
        allocated_sku, fallback_reason = _provision_slot_with_failover(session=session, job=job)
        if cancelled.is_set():
            raise RuntimeError("swarm interrupted during the start")

        _arm_in_vm_watchdog(
            slot=slot,
            session_name=job.session_name,
            sku=allocated_sku,
            ttl_minutes=job.ttl_minutes,
            requires_fp64=job.requires_fp64,
            artifact_dir=artifact_dir,
            runner=runner,
        )

        script_path = _build_remote_script_for_job(
            job, artifact_dir=artifact_dir, extra_context=extra_context
        )

        env = dict(os.environ)
        env["PHYSPROOF_LIVE_ROOM"] = job.live_room
        if not live_telemetry:
            env["BITFLUX_NO_AUTOSTREAM"] = "1"

        exec_cmd = [
            "bitflux-colab",
            "--slot",
            slot,
            "exec",
            "-s",
            job.session_name,
            "-f",
            str(script_path),
            "--target",
            job.target_label,
            "--timeout",
            "1800",
        ]
        exec_proc = runner(
            exec_cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=min(DEFAULT_SWARM_TIMEOUT_S, job.ttl_minutes * 60 + 120),
        )
        log_path = artifact_dir / f"{job.job_id.lower()}.log"
        log_path.write_text(
            (exec_proc.stdout or "") + "\n--- STDERR ---\n" + (exec_proc.stderr or ""),
            encoding="utf-8",
        )
        if exec_proc.returncode != 0:
            raise RuntimeError(
                f"Remote GPU script exited {exec_proc.returncode}: "
                f"{((exec_proc.stderr or '') + (exec_proc.stdout or ''))[-500:]}"
            )

        # Download JSON result cleanly via colab download (or stdout marker fallback)
        dl_proc = runner(
            [
                "bitflux-colab",
                "--slot",
                slot,
                "--no-stream",
                "download",
                "-s",
                job.session_name,
                job.remote_result_path,
                str(local_result_path),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        if dl_proc.returncode == 0 and local_result_path.is_file():
            result_payload = json.loads(local_result_path.read_text(encoding="utf-8"))
        else:
            # Fallback: extract compact base64 result marker if emitted on stdout
            for line in (exec_proc.stdout or "").splitlines():
                if line.startswith("__PP_RESULT_JSON__:"):
                    result_payload = json.loads(line.split(":", 1)[1].strip())
                    local_result_path.write_text(
                        json.dumps(result_payload, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8",
                    )
                    break
            if not result_payload:
                raise RuntimeError(
                    f"Result download failed (rc={dl_proc.returncode}): {(dl_proc.stderr or dl_proc.stdout)[-300:]}"
                )

        status = "COMPLETED"
    except Exception as exc:
        error_msg = str(exc)[:500]
        status = "FAILED"
    finally:
        stop = session.stop()

    if not stop.confirmed:
        print(session.warning(stop), file=sys.stderr, flush=True)
        error_msg = f"{error_msg}; {session.warning(stop)}".lstrip("; ")[:800]
        if status == "COMPLETED":
            status = "STOP_UNCONFIRMED"

    elapsed_s = round(time.perf_counter() - t0, 3)
    billed_sku = allocated_sku or ("" if stop.confirmed else normalize_sku(job.sku))
    sku_rate = COLAB_SKUS.get(billed_sku, COLAB_SKUS["cpu-highram"]).cu_per_hr if billed_sku else 0.0
    est_cu_burned = round(sku_rate * (elapsed_s / 3600.0), 4)

    if live_telemetry:
        try:
            emit_live_dashboard_dispatch(
                room=job.live_room,
                trigger="milestone" if status == "COMPLETED" else "checkpoint",
                title=f"[{badge}] {status}: {job.target_label}",
                summary=(
                    f"Session {job.session_name} ({allocated_sku or job.sku}) finished in {elapsed_s:.1f}s "
                    f"(~{est_cu_burned:.2f} CU est, VM stopped cleanly)."
                    if status == "COMPLETED"
                    else f"Session {job.session_name} failed ({error_msg[:180]}); "
                    + ("VM stopped cleanly." if stop.confirmed else "VM MAY STILL BE RUNNING.")
                ),
                module="PhysProof.Forge.TriUltraSwarm",
                delta=f"pool={badge} sku={allocated_sku or job.sku} elapsed={elapsed_s:.1f}s",
            )
        except Exception as exc:
            # The result and the spend still have to be recorded.
            print(f"Live dispatch failed for {job.job_id}: {exc}", file=sys.stderr, flush=True)

    return {
        "job_id": job.job_id,
        "wave": job.wave,
        "track": job.track,
        "slot": slot,
        "compute_pool": badge,
        "session_name": job.session_name,
        "requested_sku": normalize_sku(job.sku),
        "allocated_sku": allocated_sku,
        "fallback_reason": fallback_reason,
        "requires_fp64": job.requires_fp64,
        "status": status,
        "stop_confirmed": stop.confirmed,
        "elapsed_s": elapsed_s,
        "estimated_cu_burned": est_cu_burned,
        "result_path": str(local_result_path.name) if local_result_path.is_file() else "",
        "error": error_msg,
        "result_summary": {
            k: v
            for k, v in result_payload.items()
            if k not in ("shards", "raw_draws", "trained_12d_bundle_b64", "tree", "leaves")
        }
        if isinstance(result_payload, dict)
        else {},
    }


def execute_swarm(
    *,
    jobs: Sequence[SwarmJobSpec] = DEFAULT_SWARM_JOBS,
    max_swarm_cu: float = SWARM_HARD_CAP_CU,
    artifact_dir: Path,
    ledger_path: Path | None = None,
    live_telemetry: bool = True,
) -> dict[str, Any]:
    """Execute validated Wave 1 -> Wave 2 concurrent 3-pool GPU swarm with zero-orphan teardown."""
    slots_before = load_live_slot_states_from_bitflux()
    pre_existing = {sl: list_slot_sessions(sl) for sl in TRI_ULTRA_SLOTS}
    ledger = SharedFleetLedger(path=ledger_path) if ledger_path else SharedFleetLedger()

    plan = plan_swarm_wave(
        jobs=jobs,
        slots=slots_before,
        ledger=ledger,
        max_swarm_cu=max_swarm_cu,
        pre_existing_sessions_by_slot=pre_existing,
    )
    if not plan["ok"]:
        raise CircuitBreakerTrippedError(
            f"Swarm pre-flight failed closed: {plan['violations']}",
            plan["violations"],
        )

    artifact_dir.mkdir(parents=True, exist_ok=True)
    slot_by_job = {j["job_id"]: j["chosen_slot"] for j in plan["jobs"]}
    all_runs: list[dict[str, Any]] = []
    extra_ctx: dict[str, Any] = {}
    cancelled = threading.Event()

    def record(rec: dict[str, Any]) -> None:
        """Write the spend down at once: a later error must not lose it."""
        all_runs.append(rec)
        now = dt.datetime.now(dt.timezone.utc)
        ledger.append(
            FleetSpendEntry(
                run_id=f"swarm-{rec['job_id'].lower()}-{int(time.time())}",
                utc_date=now.strftime("%Y-%m-%d"),
                timestamp_utc=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                tenant=TENANT_PHYSPROOF,
                slot=rec["slot"],
                session_name=rec["session_name"],
                sku=rec["allocated_sku"] or rec["requested_sku"],
                cu_spent=rec["estimated_cu_burned"],
                status=rec["status"],
            )
        )

    for wave_num in sorted({j.wave for j in jobs}):
        if not all(r["stop_confirmed"] for r in all_runs):
            break  # start nothing more while a machine may be running unnoticed
        wave_jobs = [j for j in jobs if j.wave == wave_num]
        sessions = {
            j.job_id: PaidSession(slot=str(slot_by_job[j.job_id]), name=j.session_name)
            for j in wave_jobs
        }
        with ThreadPoolExecutor(max_workers=min(3, len(wave_jobs))) as pool:
            futs = {
                pool.submit(
                    _run_single_swarm_job,
                    job=j,
                    slot=str(slot_by_job[j.job_id]),
                    pre_existing_sessions=pre_existing.get(str(slot_by_job[j.job_id]), ()),
                    artifact_dir=artifact_dir,
                    live_telemetry=live_telemetry,
                    session=sessions[j.job_id],
                    cancelled=cancelled,
                    extra_context=extra_ctx,
                )
                for j in wave_jobs
            }
            try:
                for fut in as_completed(futs):
                    record(fut.result())
                    futs.discard(fut)
            except BaseException:
                # Stopping the machines ends the remote jobs, so that the workers can return.
                cancelled.set()
                for session in sessions.values():
                    session.stop()
                for fut in as_completed(futs):
                    if fut.exception() is None:
                        record(fut.result())
                raise

        # Feed Wave 1 trained 12D weights + standalone Lean v4.37.0 files into Wave 2 cleanly.
        # The Lean files replay margins of the hand-written fixture. They say nothing about the
        # trained weights and are no closed-loop theorems (those: forge/lifted_theory.py).
        if wave_num == 1:
            import base64 as _b64
            import zlib as _zlib
            from control.clf_cbf_crown_nd import (
                audit_clfcbf_negative_controls,
                build_smoke_clfcbf_system,
                emit_lean4_clfcbf_cert,
                merge_and_verify_bab_shards,
            )

            s0_path = artifact_dir / "w1_u2_track_a_clfcbf_s0_result.json"
            if s0_path.is_file():
                s0_doc = json.loads(s0_path.read_text(encoding="utf-8"))
                if s0_doc.get("trained_12d_bundle_b64"):
                    extra_ctx["trained_12d_bundle_b64"] = s0_doc["trained_12d_bundle_b64"]
            lean_certs_b64: dict[str, str] = {}
            for sname, ns in (
                ("plaquette4q8d", "Plaquette4Q8DClfCbfCert"),
                ("quadrotor3d12d", "Quadrotor3D12DClfCbfCert"),
            ):
                sp, sh = build_smoke_clfcbf_system(sname)
                mg = merge_and_verify_bab_shards(sp, sh)
                ng = audit_clfcbf_negative_controls(sp, sh)
                src = emit_lean4_clfcbf_cert(sp, mg, ng)
                lean_certs_b64[ns] = _b64.b64encode(_zlib.compress(src.encode("utf-8"))).decode("ascii")
            extra_ctx["lean_certs_b64"] = lean_certs_b64

    # The runs are over and recorded. What cannot be read now is reported as null, not as zero.
    try:
        bal_after = {s.slot: s.balance_cu for s in load_live_slot_states_from_bitflux()}
    except Exception as exc:
        print(f"Cannot read the balances after the run: {exc}", file=sys.stderr, flush=True)
        bal_after = {}
    post_sessions: dict[str, tuple[str, ...] | None] = {}
    for sl in TRI_ULTRA_SLOTS:
        try:
            post_sessions[sl] = list_slot_sessions(sl)
        except Exception as exc:
            print(f"Cannot list {sl.upper()} after the run: {exc}", file=sys.stderr, flush=True)
            post_sessions[sl] = None

    bal_before = {s.slot: s.balance_cu for s in slots_before}
    settled_by_slot = {
        sl: round(max(0.0, bal_before[sl] - bal_after[sl]), 4)
        if sl in bal_before and sl in bal_after
        else None
        for sl in TRI_ULTRA_SLOTS
    }
    settled = [v for v in settled_by_slot.values() if v is not None]
    total_settled_cu = round(sum(settled), 4) if len(settled) == len(TRI_ULTRA_SLOTS) else None
    utc_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    receipt = {
        "schema": SCHEMA_SWARM_RECEIPT,
        "timestamp_utc": utc_iso,
        "kernel_authority": 0,
        "max_swarm_cu": max_swarm_cu,
        "balances_before_cu": bal_before,
        "balances_after_cu": bal_after,
        "settled_cu_by_slot": settled_by_slot,
        "total_settled_cu": total_settled_cu,
        "post_stop_active_sessions": post_sessions,
        "all_completed": len(all_runs) == len(jobs)
        and all(r["status"] == "COMPLETED" for r in all_runs),
        "runs": all_runs,
    }
    assert_zero_pii(json.dumps(receipt, sort_keys=True), context="tri_ultra_swarm_receipt")
    receipt_path = artifact_dir / "tri_ultra_swarm_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Tri-Ultra 3-Pool Concurrent Colab GPU Swarm Orchestrator (zero-dep stdlib)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate 3-pool swarm plan without provisioning Colab VMs (default).",
    )
    parser.add_argument(
        "--probe-dashboards",
        action="store_true",
        help="Send a 0.00 CU live HTTP 200 handshake to physproof.thisness.us (control + lab).",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute the live 3-pool GPU swarm (requires --confirm-swarm-cap <= 100.0).",
    )
    parser.add_argument(
        "--confirm-swarm-cap",
        type=float,
        default=None,
        help="Explicit hard CU ceiling (must be in (0, 100.0]) required for --execute.",
    )
    parser.add_argument(
        "--live-telemetry",
        action="store_true",
        help="Enable 500ms compute_telem.py auto-streaming & real-time room dispatches.",
    )
    parser.add_argument(
        "--artifact-dir",
        default="/tmp/physproof-tri-ultra-swarm",
        help="Local scratch directory for ephemeral Colab scripts & downloaded JSON shards.",
    )
    parser.add_argument(
        "--ledger",
        default="",
        help="Optional append-only SharedFleetLedger JSON path.",
    )
    args = parser.parse_args(argv)
    if args.dry_run and args.execute:
        parser.error("--dry-run and --execute exclude each other")

    if args.probe_dashboards:
        res = probe_live_dashboards(dry_run=False)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["ok"] else 1

    if args.execute:
        if args.confirm_swarm_cap is None:
            print(
                "REFUSED: --execute requires explicit --confirm-swarm-cap <CU> (<= 100.0).",
                file=sys.stderr,
            )
            return 2
        exit_on_sigterm()
        receipt = execute_swarm(
            max_swarm_cu=args.confirm_swarm_cap,
            artifact_dir=Path(args.artifact_dir),
            ledger_path=Path(args.ledger) if args.ledger else None,
            live_telemetry=bool(args.live_telemetry),
        )
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return 0 if receipt["all_completed"] else 1

    # Dry-run pre-flight against live balances. Without them the plan is refused.
    try:
        slots = load_live_slot_states_from_bitflux()
        pre_existing = {sl: list_slot_sessions(sl) for sl in TRI_ULTRA_SLOTS}
    except Exception as exc:
        print(f"Live balances or sessions are unknown: {exc}", file=sys.stderr)
        slots = []
        pre_existing = {}

    plan = plan_swarm_wave(
        slots=slots,
        max_swarm_cu=args.confirm_swarm_cap or SWARM_HARD_CAP_CU,
        pre_existing_sessions_by_slot=pre_existing,
    )
    print(json.dumps(plan, indent=2, sort_keys=True))
    return 0 if plan["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
