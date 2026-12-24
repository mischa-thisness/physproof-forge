#!/usr/bin/env python3
"""Zero-Trust 6-Track Overnight Discovery & Verification Orchestrator (`DR-20261217-28F2`).

Pure Python >= 3.10 standard library (`kernel_authority == 0`, zero third-party
dependencies, zero PII / emails / hostnames / local paths).

Schedules and pre-flights the 6 zero-trust discovery tracks across the Tri-Ultra
Colab pools (`U1`/`U2`/`U3`) and Dual-Host Native Extreme workstations while
preserving:
  - `AUTONOMOUS_RSI_DEFAULT_ENABLED == False` (unattended synthesis loops are
    fail-closed disabled unless explicitly armed with bounded episode & CU caps);
  - `kernel_authority == 0` (every output is untrusted Class-C or candidate
    witness material until replayed by Lean 4 / `nanoda_lib` / `stage0-lrat-check`);
  - Port Townsend Protopia shared fleet fair-share (`115 / 50 CU/day`) and
    cooperative local RTX 5090 `DeskPresence` lease arbitration.
"""
from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass
import json
from typing import Any, Iterable

from campaigns.fleet_arbiter import (
    GpuLeaseState,
    SharedFleetLedger,
    SlotPoolState,
    TENANT_PHYSPROOF,
    evaluate_local_gpu_lease,
    select_tri_ultra_slot,
)
from guards.pple_receipt import assert_zero_pii

AUTONOMOUS_RSI_DEFAULT_ENABLED: bool = False
MAX_BOUNDED_NIGHT_EPISODES: int = 64
MAX_BOUNDED_NIGHT_CU: float = 115.0
MAX_PARALLEL_LLM_WORKERS_PER_SLOT: int = 2


@dataclass(frozen=True)
class DiscoveryTrackSpec:
    track_id: str
    title: str
    target_repo: str
    live_room: str
    compute_surface: str  # "local_gpu" | "local_cpu_prover" | "colab_tri_ultra"
    host_role: str        # "win_rtx5090_extreme" | "mac_high_power" | "colab"
    colab_sku: str
    session_name: str
    estimated_cu: float
    requested_vram_gib: float
    requires_fp64: bool
    verification_oracle: str
    epistemic_class: str  # "candidate_for_class_a_kernel" | "class_c_empirical_quarantined"


DEFAULT_DISCOVERY_TRACKS: tuple[DiscoveryTrackSpec, ...] = (
    DiscoveryTrackSpec(
        track_id="T1_physproof_metal_vcg_lrat",
        title="PhysProof Metal Stage-0 VCG + LRAT Bare-Metal & Lrat0 CIC_0 Spine",
        target_repo="physproof-system",
        live_room="soc",
        compute_surface="local_cpu_prover",
        host_role="mac_high_power",
        colab_sku="cpu-highram",
        session_name="exp-metal-stage0-vcg-01",
        estimated_cu=0.0,
        requested_vram_gib=0.0,
        requires_fp64=False,
        verification_oracle="stage0-lrat-check + physproof-system PhysProofSoC.Lrat0 (0-axiom CIC_0)",
        epistemic_class="candidate_for_class_a_kernel",
    ),
    DiscoveryTrackSpec(
        track_id="T2_physproof_metal_smt_trace2fsm",
        title="PhysProof Metal Differential QF_ABV+LRAT Fuzzing & Trace2FSM Active L* .hcd",
        target_repo="physproof-system",
        live_room="lab",
        compute_surface="local_gpu",
        host_role="win_rtx5090_extreme",
        colab_sku="l4",
        session_name="exp-metal-smt-fsm-01",
        estimated_cu=4.66,
        requested_vram_gib=12.0,
        requires_fp64=False,
        verification_oracle="stage0-lrat-check + VMT1/HCD1 bounded conformance oracle",
        epistemic_class="candidate_for_class_a_kernel",
    ),
    DiscoveryTrackSpec(
        track_id="T3_control_q411_sdp_crown_pcbm",
        title="Higher-DOF Q4.11 Polytope alpha,beta/SDP-CROWN & Verified Metal .pcbm Controller",
        target_repo="physproof-forge",
        live_room="control",
        compute_surface="colab_tri_ultra",
        host_role="colab",
        colab_sku="g4",
        session_name="exp-ctrl-q411-g4-01",
        estimated_cu=15.08,
        requested_vram_gib=0.0,
        requires_fp64=False,
        verification_oracle="PhysProof exact Int64 Q4.11 Lean 4 kernel replay + stage0-vcg .pcbm",
        epistemic_class="candidate_for_class_a_kernel",
    ),
    DiscoveryTrackSpec(
        track_id="T4_physproof_gut_pci_tauceti",
        title="Lease-Coordinated PhysProof GUT-PCI, Tier0-CIC0-Silicon & TauCeti Zero-Sorry",
        target_repo="PhysProof",
        live_room="main",
        compute_surface="colab_tri_ultra",
        host_role="colab",
        colab_sku="cpu-highram",
        session_name="exp-w0-lean-gut-pci-01",
        estimated_cu=1.04,
        requested_vram_gib=0.0,
        requires_fp64=False,
        verification_oracle="Lean v4.37.0 kernel + 9 root linters + nanoda_lib 0.4.33",
        epistemic_class="candidate_for_class_a_kernel",
    ),
    DiscoveryTrackSpec(
        track_id="T5_wave2_uv_cosmology_lvk_fp64",
        title="FP64 BlackJAX Cosmology (C4), LVK Kerr Area (C2) & 6D/8D UV/BSM Nested Sweep",
        target_repo="physproof-forge",
        live_room="lab",
        compute_surface="colab_tri_ultra",
        host_role="colab",
        colab_sku="a100",
        session_name="exp-uv-fp64-a100-01",
        estimated_cu=17.66,
        requested_vram_gib=0.0,
        requires_fp64=True,
        verification_oracle="Two-sampler agreement + guards/pple_receipt.py Class-C quarantine",
        epistemic_class="class_c_empirical_quarantined",
    ),
    DiscoveryTrackSpec(
        track_id="T6_rv64_soc_cegis_superopt",
        title="RV64GC Basic-Block CEGIS Superoptimization & Pure-CIC_0 CMOS0/Lrat0 Synthesis",
        target_repo="physproof-system",
        live_room="lean-os",
        compute_surface="colab_tri_ultra",
        host_role="colab",
        colab_sku="l4",
        session_name="exp-soc-rv64-cegis-01",
        estimated_cu=4.66,
        requested_vram_gib=0.0,
        requires_fp64=False,
        verification_oracle="Lean v4.37.0 kernel + check_trust_surface.py + ndjson_pin zero_axiom",
        epistemic_class="candidate_for_class_a_kernel",
    ),
)


@dataclass(frozen=True)
class NightShiftArmConfig:
    armed_by_human: bool = AUTONOMOUS_RSI_DEFAULT_ENABLED
    max_episodes: int = 32
    max_total_cu: float = 60.0
    max_parallel_llm_workers_per_slot: int = 2
    desk_presence_state: str = "AWAY"
    foreign_interactive_vram_mib: float = 0.0
    utc_date: str = "2026-12-17"


def build_night_shift_plan(
    *,
    arm: NightShiftArmConfig,
    slots: Iterable[SlotPoolState],
    ledger: SharedFleetLedger | None = None,
    tracks: Iterable[DiscoveryTrackSpec] = DEFAULT_DISCOVERY_TRACKS,
    current_gpu_lease: GpuLeaseState | None = None,
) -> dict[str, Any]:
    """Build and fail-closed validate a zero-trust night-shift execution plan."""
    violations: list[str] = []
    if not arm.armed_by_human:
        violations.append("unarmed_night_shift:autonomous_rsi_default_enabled_is_false")
    if arm.max_episodes < 1 or arm.max_episodes > MAX_BOUNDED_NIGHT_EPISODES:
        violations.append(
            f"max_episodes_out_of_bounds:{arm.max_episodes} (allowed 1..{MAX_BOUNDED_NIGHT_EPISODES})"
        )
    if arm.max_total_cu <= 0.0 or arm.max_total_cu > MAX_BOUNDED_NIGHT_CU:
        violations.append(
            f"max_total_cu_out_of_bounds:{arm.max_total_cu:.2f} (allowed (0, {MAX_BOUNDED_NIGHT_CU:.1f}])"
        )
    if (
        arm.max_parallel_llm_workers_per_slot < 1
        or arm.max_parallel_llm_workers_per_slot > MAX_PARALLEL_LLM_WORKERS_PER_SLOT
    ):
        violations.append(
            f"llm_worker_fanout_exceeds_quota_guard:{arm.max_parallel_llm_workers_per_slot}>"
            f"{MAX_PARALLEL_LLM_WORKERS_PER_SLOT}"
        )

    sim_ledger = SharedFleetLedger(entries=ledger.entries if ledger else ())
    slot_tuple = tuple(slots)
    planned_tracks: list[dict[str, Any]] = []
    cum_planned_cu = 0.0

    for idx, tr in enumerate(tracks):
        if tr.compute_surface == "local_cpu_prover":
            planned_tracks.append(
                {
                    "track_id": tr.track_id,
                    "title": tr.title,
                    "target_repo": tr.target_repo,
                    "live_room": tr.live_room,
                    "surface": tr.compute_surface,
                    "host_role": tr.host_role,
                    "status": "READY" if not violations else "HELD",
                    "allocated_slot": None,
                    "estimated_cu": 0.0,
                    "verification_oracle": tr.verification_oracle,
                    "epistemic_class": tr.epistemic_class,
                }
            )
            continue

        if tr.compute_surface == "local_gpu":
            gpu_v = evaluate_local_gpu_lease(
                tenant=TENANT_PHYSPROOF,
                requested_vram_gib=tr.requested_vram_gib,
                host_role=tr.host_role,
                desk_presence_state=arm.desk_presence_state,
                foreign_interactive_vram_mib=arm.foreign_interactive_vram_mib,
                current_lease=current_gpu_lease,
            )
            if gpu_v.ok:
                planned_tracks.append(
                    {
                        "track_id": tr.track_id,
                        "title": tr.title,
                        "target_repo": tr.target_repo,
                        "live_room": tr.live_room,
                        "surface": "local_gpu_native_extreme",
                        "host_role": gpu_v.host_profile,
                        "power_mode": gpu_v.power_mode,
                        "status": "READY" if not violations else "HELD",
                        "allocated_slot": "LOCAL_RTX5090",
                        "estimated_cu": 0.0,
                        "granted_vram_gib": gpu_v.granted_vram_gib,
                        "verification_oracle": tr.verification_oracle,
                        "epistemic_class": tr.epistemic_class,
                    }
                )
                continue
            # Automatic spillover from busy/present local RTX 5090 to Tri-Ultra Colab!

        if cum_planned_cu + tr.estimated_cu > arm.max_total_cu:
            planned_tracks.append(
                {
                    "track_id": tr.track_id,
                    "title": tr.title,
                    "target_repo": tr.target_repo,
                    "live_room": tr.live_room,
                    "surface": "colab_tri_ultra",
                    "status": "DEFERRED_NIGHT_CU_CAP",
                    "allocated_slot": None,
                    "estimated_cu": tr.estimated_cu,
                    "verification_oracle": tr.verification_oracle,
                    "epistemic_class": tr.epistemic_class,
                }
            )
            continue

        alloc = select_tri_ultra_slot(
            tenant=TENANT_PHYSPROOF,
            session_name=tr.session_name,
            sku=tr.colab_sku,
            estimated_cu=tr.estimated_cu,
            slots=slot_tuple,
            ledger=sim_ledger,
            utc_date=arm.utc_date,
            requires_fp64=tr.requires_fp64,
        )
        if not alloc.ok or alloc.chosen_slot is None:
            planned_tracks.append(
                {
                    "track_id": tr.track_id,
                    "title": tr.title,
                    "target_repo": tr.target_repo,
                    "live_room": tr.live_room,
                    "surface": "colab_tri_ultra",
                    "status": "BLOCKED_PREFLIGHT",
                    "allocated_slot": None,
                    "estimated_cu": tr.estimated_cu,
                    "violations": list(alloc.violations),
                    "verification_oracle": tr.verification_oracle,
                    "epistemic_class": tr.epistemic_class,
                }
            )
            continue

        cum_planned_cu = round(cum_planned_cu + tr.estimated_cu, 6)
        from campaigns.fleet_arbiter import FleetSpendEntry

        sim_ledger.append(
            FleetSpendEntry(
                run_id=f"plan-{idx}",
                utc_date=arm.utc_date,
                timestamp_utc=f"{arm.utc_date}T09:00:00Z",
                tenant=TENANT_PHYSPROOF,
                slot=alloc.chosen_slot,
                session_name=tr.session_name,
                sku=tr.colab_sku,
                cu_spent=tr.estimated_cu,
                status="planned",
            )
        )
        planned_tracks.append(
            {
                "track_id": tr.track_id,
                "title": tr.title,
                "target_repo": tr.target_repo,
                "live_room": tr.live_room,
                "surface": "colab_tri_ultra",
                "colab_sku": tr.colab_sku,
                "status": "READY" if not violations else "HELD",
                "allocated_slot": alloc.compute_pool_badge,
                "estimated_cu": tr.estimated_cu,
                "fifo_harvest_active": alloc.fifo_harvest_active,
                "verification_oracle": tr.verification_oracle,
                "epistemic_class": tr.epistemic_class,
            }
        )

    plan_doc = {
        "schema": "physproof-tri-ultra-night-shift-plan/v1",
        "kernel_authority": 0,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "ok": len(violations) == 0,
        "violations": violations,
        "max_episodes": arm.max_episodes,
        "max_parallel_llm_workers_per_slot": arm.max_parallel_llm_workers_per_slot,
        "planned_total_cu": cum_planned_cu,
        "pt_protopia_reserved_cu": 50.0,
        "tracks": planned_tracks,
    }
    assert_zero_pii(json.dumps(plan_doc, sort_keys=True), context="night_shift_plan")
    return plan_doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zero-Trust 6-Track Tri-Ultra & Dual-Host Overnight Discovery Planner"
    )
    parser.add_argument(
        "--arm-bounded-night-shift",
        action="store_true",
        help="Explicitly arm a single bounded night-shift window (default is OFF)",
    )
    parser.add_argument("--max-episodes", type=int, default=32)
    parser.add_argument("--max-cu", type=float, default=60.0)
    parser.add_argument("--desk-presence", default="AWAY")
    parser.add_argument("--u1-cu", type=float, default=4994.17)
    parser.add_argument("--u2-cu", type=float, default=2500.0)
    parser.add_argument("--u3-cu", type=float, default=2500.0)
    args = parser.parse_args(argv)

    slots = (
        SlotPoolState(slot="u1", authenticated=True, balance_cu=args.u1_cu, active_sessions=("physproof-gut-pci",)),
        SlotPoolState(slot="u2", authenticated=True, balance_cu=args.u2_cu),
        SlotPoolState(slot="u3", authenticated=True, balance_cu=args.u3_cu),
    )
    arm = NightShiftArmConfig(
        armed_by_human=bool(args.arm_bounded_night_shift),
        max_episodes=args.max_episodes,
        max_total_cu=args.max_cu,
        desk_presence_state=args.desk_presence,
    )
    plan = build_night_shift_plan(arm=arm, slots=slots)
    print(json.dumps(plan, indent=2, sort_keys=True))
    return 0 if plan["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
