#!/usr/bin/env python3
"""Tri-Ultra (`U1`/`U2`/`U3`) + Port Townsend Protopia Shared Compute Fleet Arbiter.

Pure Python >= 3.10 standard library (zero third-party dependencies, `kernel_authority == 0`,
zero PII / emails / workstation hostnames / local user paths).

Coordinates the shared 3x Google AI Ultra 20X Colab pool (`~9,994 CU` banked,
`6,000-7,500 CU/mo` recurring inflow) and local Dual-Host Native Extreme compute
between two sovereign sibling research programs:

  1. `physproof_verified_metal`:
       - `PhysProof` (`Lean v4.37.0`), `physproof-system` (`Lean v4.37.0`),
         `physproof-forge` (Waves 0-3, `Q4.11` / `SDP`-CROWN, UV/BSM), and
         `Verified Metal` (`.pcbm` Stage-0 `VCG+LRAT`, `metal-smt` `QF_ABV`,
         `Trace2FSM` Active L* `.hcd`).
  2. `pt_protopia`:
       - Port Townsend Idle Compute Protopia Simulation (`DR-20261217-08E7`,
         `<= 16.0 GiB` local VRAM, opportunistic `G4`/`L4`/`TPU v6e` bursts).

Enforced Invariants:
  - Combined 3-pool reserve floor: `>= 5,500.0 CU` (`U1 >= 3,500.0`, `U2 >= 1,000.0`,
    `U3 >= 1,000.0`);
  - Daily fleet CU cap: `<= 165.0 CU/day` sustainable (`55.0 CU/slot/day`), unlocking
    `<= 220.0 CU/day` 90-day-FIFO harvest burst ONLY when at least one authenticated
    slot holds `> 4,500.0 CU`;
  - Guaranteed tenant daily fair-share: `115.0 CU/day` for `physproof_verified_metal`
    and `50.0 CU/day` for `pt_protopia`, with fail-closed anti-starvation protection
    and explicit late-window idle work-stealing;
  - Mutual sibling-session protection across all `physproof*`, `rung2-*`, `pi-lab-*`,
    `exp-*`, `vm-*`, `metal-*` AND `pt-*`, `protopia-*`, `nb09*`, `nb10*`, `trailscan-*`
    runtimes;
  - Hardware precision lock: `requires_fp64=True` routes strictly to `a100`/`h100`
    (`g4` `RTX PRO 6000 96GB` is enabled for `Q4.11`/FP32/discrete CROWN & SMT BaB,
    never for FP64), with automatic cross-slot `HTTP 503` failover across `U1 -> U2 -> U3`;
  - Cooperative local RTX 5090 (`0xE0` Native Extreme `175W`) + Apple Silicon High-Power
    host lease with instant `DeskPresence == PRESENT` and foreign-VRAM-PID (`> 512 MiB`)
    preemption.
"""
from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field
import datetime as dt
import json
import math
from pathlib import Path
import time
from typing import Any, Iterable

from campaigns.colab_runner import (
    COLAB_SKUS,
    FP64_ALLOWED_GPU_SKUS,
    SiblingSessionProtectionError,
    normalize_sku,
)
from campaigns.paid_session import merge_ledger_rows
from guards.pple_receipt import assert_zero_pii

SCHEMA_FLEET_LEDGER = "bitflux-tri-ultra-shared-ledger/v1"
SCHEMA_GPU_LEASE = "bitflux-cooperative-gpu-lease/v1"

TENANT_PHYSPROOF = "physproof_verified_metal"
TENANT_PT_PROTOPIA = "pt_protopia"
VALID_TENANTS: frozenset[str] = frozenset({TENANT_PHYSPROOF, TENANT_PT_PROTOPIA})

TRI_ULTRA_SLOTS: tuple[str, ...] = ("u1", "u2", "u3")
SLOT_BADGE: dict[str, str] = {"u1": "U1", "u2": "U2", "u3": "U3"}

PER_SLOT_RESERVE_FLOOR_CU: dict[str, float] = {
    "u1": 3500.0,
    "u2": 1000.0,
    "u3": 1000.0,
}
TRI_ULTRA_TOTAL_RESERVE_FLOOR_CU: float = 5500.0

SUSTAINABLE_DAILY_CAP_CU: float = 165.0
FIFO_HARVEST_DAILY_CAP_CU: float = 220.0
FIFO_HARVEST_SLOT_THRESHOLD_CU: float = 4500.0
TRI_ULTRA_MAX_CU_PER_RUN: float = 25.0

TENANT_GUARANTEED_DAILY_CU: dict[str, float] = {
    TENANT_PHYSPROOF: 115.0,
    TENANT_PT_PROTOPIA: 50.0,
}
WORK_STEAL_SIBLING_MIN_BUFFER_CU: float = 20.0

PHYSPROOF_SESSION_PREFIXES: tuple[str, ...] = (
    "physproof",
    "rung2-",
    "pi-lab-",
    "exp-",
    "vm-",
    "metal-",
)
PT_PROTOPIA_SESSION_PREFIXES: tuple[str, ...] = (
    "pt-",
    "protopia-",
    "nb09",
    "nb10",
    "trailscan-",
)

FOREIGN_PID_VRAM_PREEMPT_MIB: float = 512.0


@dataclass(frozen=True)
class SlotPoolState:
    slot: str  # "u1" | "u2" | "u3"
    authenticated: bool
    balance_cu: float
    active_sessions: tuple[str, ...] = ()
    live_burn_cu_hr: float = 0.0
    expiring_45d_cu: float = 0.0
    days_until_next_expiry: int | None = None

    @property
    def badge(self) -> str:
        return SLOT_BADGE[self.slot.strip().lower()]

    @property
    def reserve_floor_cu(self) -> float:
        return PER_SLOT_RESERVE_FLOOR_CU[self.slot.strip().lower()]

    @property
    def spendable_cu(self) -> float:
        if not self.authenticated or not math.isfinite(self.balance_cu):
            return 0.0
        return round(max(0.0, self.balance_cu - self.reserve_floor_cu), 6)


@dataclass(frozen=True)
class FleetSpendEntry:
    run_id: str
    utc_date: str
    timestamp_utc: str
    tenant: str
    slot: str
    session_name: str
    sku: str
    cu_spent: float
    status: str


class SharedFleetLedger:
    """Append-only cross-project CU spend ledger shared by PhysProof/VerifiedMetal & PT Protopia."""

    def __init__(self, path: Path | None = None, entries: Iterable[FleetSpendEntry] = ()) -> None:
        self.path = path
        self._entries: list[FleetSpendEntry] = list(entries)
        if path is not None and path.is_file():
            self._entries = self._read_entries(path)

    @staticmethod
    def _read_entries(path: Path) -> list[FleetSpendEntry]:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("schema") != SCHEMA_FLEET_LEDGER:
            raise ValueError(f"Unexpected fleet ledger schema: {doc.get('schema')!r}")
        return [
            FleetSpendEntry(
                run_id=str(r["run_id"]),
                utc_date=str(r["utc_date"]),
                timestamp_utc=str(r["timestamp_utc"]),
                tenant=str(r["tenant"]),
                slot=str(r["slot"]).lower(),
                session_name=str(r["session_name"]),
                sku=str(r["sku"]),
                cu_spent=float(r["cu_spent"]),
                status=str(r["status"]),
            )
            for r in doc.get("entries", [])
        ]

    @property
    def entries(self) -> tuple[FleetSpendEntry, ...]:
        return tuple(self._entries)

    def day_total_cu(self, utc_date: str) -> float:
        return round(sum(e.cu_spent for e in self._entries if e.utc_date == utc_date), 6)

    def day_tenant_cu(self, utc_date: str, tenant: str) -> float:
        return round(
            sum(e.cu_spent for e in self._entries if e.utc_date == utc_date and e.tenant == tenant),
            6,
        )

    def day_slot_cu(self, utc_date: str, slot: str) -> float:
        s = slot.strip().lower()
        return round(
            sum(e.cu_spent for e in self._entries if e.utc_date == utc_date and e.slot == s),
            6,
        )

    def append(self, entry: FleetSpendEntry) -> None:
        if entry.tenant not in VALID_TENANTS:
            raise ValueError(f"Unknown tenant {entry.tenant!r}")
        if entry.slot.strip().lower() not in PER_SLOT_RESERVE_FLOOR_CU:
            raise ValueError(f"Unknown slot {entry.slot!r}")
        if not math.isfinite(entry.cu_spent) or entry.cu_spent < 0.0:
            raise ValueError(f"Invalid cu_spent {entry.cu_spent!r}")
        raw = json.dumps(dataclasses.asdict(entry), sort_keys=True)
        assert_zero_pii(raw, context="shared_fleet_ledger_entry")
        if self.path is not None and self.path.is_file():
            # Another run may have written to the shared file since it was read.
            self._entries = merge_ledger_rows(self._entries, self._read_entries(self.path))
        self._entries.append(entry)
        if self.path is not None:
            self.save()

    def save(self) -> None:
        if self.path is None:
            return
        doc = {
            "schema": SCHEMA_FLEET_LEDGER,
            "append_only": True,
            "sustainable_daily_cap_cu": SUSTAINABLE_DAILY_CAP_CU,
            "fifo_harvest_daily_cap_cu": FIFO_HARVEST_DAILY_CAP_CU,
            "total_reserve_floor_cu": TRI_ULTRA_TOTAL_RESERVE_FLOOR_CU,
            "entries": [dataclasses.asdict(e) for e in self._entries],
        }
        payload = json.dumps(doc, indent=2, sort_keys=True) + "\n"
        assert_zero_pii(payload, context="shared_fleet_ledger")
        if self.path.is_file():
            prev = json.loads(self.path.read_text(encoding="utf-8"))
            prev_n = len(prev.get("entries", []))
            if len(self._entries) < prev_n:
                raise RuntimeError(f"SharedFleetLedger shrink forbidden ({prev_n} -> {len(self._entries)})")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(payload, encoding="utf-8", newline="\n")


def reserve_floor_violations(
    slots: Iterable[SlotPoolState], slot: str, *, planned_cu: float = 0.0
) -> list[str]:
    """Why `slot` may not start a machine that can cost `planned_cu`. Unknown balances refuse."""
    readable = {
        s.slot.strip().lower(): s.balance_cu
        for s in slots
        if s.authenticated and math.isfinite(s.balance_cu)
    }
    slot = slot.strip().lower()
    violations: list[str] = []
    total_after = sum(readable.values()) - planned_cu
    if total_after < TRI_ULTRA_TOTAL_RESERVE_FLOOR_CU:
        violations.append(
            f"tri_ultra_total_reserve_floor_breached:{total_after:.2f}<{TRI_ULTRA_TOTAL_RESERVE_FLOOR_CU:.2f}"
        )
    if slot not in readable:
        violations.append(f"balance_unknown:{slot}")
    elif readable[slot] - planned_cu < PER_SLOT_RESERVE_FLOOR_CU[slot]:
        violations.append(
            f"slot_reserve_floor_breached:{slot}:{readable[slot] - planned_cu:.2f}"
            f"<{PER_SLOT_RESERVE_FLOOR_CU[slot]:.2f}"
        )
    return violations


def classify_session_tenant(session_name: str) -> str | None:
    """Classify a Colab session name by owning tenant (`physproof_verified_metal` vs `pt_protopia`)."""
    clean = (session_name or "").strip().lower()
    if not clean:
        return None
    if any(clean.startswith(p) for p in PT_PROTOPIA_SESSION_PREFIXES):
        return TENANT_PT_PROTOPIA
    if any(clean.startswith(p) for p in PHYSPROOF_SESSION_PREFIXES):
        return TENANT_PHYSPROOF
    return None


def assert_cross_fleet_session_safe(
    *,
    caller_tenant: str,
    target_session: str,
    owned_sessions: Iterable[str] = (),
    pre_existing_sessions: Iterable[str] = (),
) -> None:
    """Fail-closed mutual sibling protection between PhysProof/VerifiedMetal and PT Protopia."""
    if caller_tenant not in VALID_TENANTS:
        raise ValueError(f"Invalid caller_tenant {caller_tenant!r}")
    clean = (target_session or "").strip().lower()
    if not clean:
        raise SiblingSessionProtectionError("Refusing to stop empty session name")

    owner = classify_session_tenant(clean)
    if owner is None or owner != caller_tenant:
        raise SiblingSessionProtectionError(
            f"Cross-fleet protection: tenant {caller_tenant!r} cannot stop foreign/sibling session {target_session!r} (owner={owner!r})"
        )
    pre_set = {s.strip().lower() for s in pre_existing_sessions if s and s.strip()}
    if clean in pre_set:
        raise SiblingSessionProtectionError(
            f"Cross-fleet protection: refusing to stop pre-existing session {target_session!r}"
        )
    owned_set = {s.strip().lower() for s in owned_sessions if s and s.strip()}
    if clean not in owned_set:
        raise SiblingSessionProtectionError(
            f"Cross-fleet protection: session {target_session!r} not in caller owned_sessions"
        )


@dataclass(frozen=True)
class SlotAllocationVerdict:
    ok: bool
    chosen_slot: str | None
    compute_pool_badge: str | None
    sku: str
    effective_daily_cap_cu: float
    fifo_harvest_active: bool
    total_treasury_cu: float
    projected_total_treasury_cu: float
    projected_day_total_cu: float
    projected_tenant_day_cu: float
    sibling_reserved_remaining_cu: float
    violations: tuple[str, ...]


def select_tri_ultra_slot(
    *,
    tenant: str,
    session_name: str,
    sku: str,
    estimated_cu: float,
    slots: Iterable[SlotPoolState],
    ledger: SharedFleetLedger,
    utc_date: str | None = None,
    requires_fp64: bool = False,
    has_wan_download: bool = False,
    preferred_slot: str = "auto",
    excluded_slots: Iterable[str] = (),
    allow_idle_work_steal: bool = False,
) -> SlotAllocationVerdict:
    """Evaluate 3-pool CU breakers, PT Protopia fair-share, FP64 SKU locks & HTTP 503 slot failover."""
    violations: list[str] = []
    if tenant not in VALID_TENANTS:
        violations.append(f"invalid_tenant:{tenant!r}")

    sku_key = normalize_sku(sku)
    sku_spec = COLAB_SKUS.get(sku_key)
    if sku_spec is None:
        violations.append(f"unknown_sku:{sku!r}")
        return SlotAllocationVerdict(
            ok=False,
            chosen_slot=None,
            compute_pool_badge=None,
            sku=sku_key,
            effective_daily_cap_cu=SUSTAINABLE_DAILY_CAP_CU,
            fifo_harvest_active=False,
            total_treasury_cu=0.0,
            projected_total_treasury_cu=0.0,
            projected_day_total_cu=0.0,
            projected_tenant_day_cu=0.0,
            sibling_reserved_remaining_cu=0.0,
            violations=tuple(violations),
        )

    if not math.isfinite(estimated_cu) or estimated_cu < 0.0:
        violations.append(f"invalid_estimated_cu:{estimated_cu!r}")
        est_cu = 0.0
    else:
        est_cu = float(estimated_cu)

    if est_cu > TRI_ULTRA_MAX_CU_PER_RUN:
        violations.append(
            f"per_run_cap_exceeded:{est_cu:.2f}>{TRI_ULTRA_MAX_CU_PER_RUN:.1f}"
        )

    # Hardware precision & WAN rules: G4 (96GB Blackwell) is valid for Q4.11/FP32/SMT, NEVER FP64!
    if requires_fp64 and sku_spec.is_accelerator and sku_key not in FP64_ALLOWED_GPU_SKUS:
        violations.append(
            f"fp64_sku_forbidden:{sku_key} (FP64 requires a100 or h100)"
        )
    if has_wan_download and not sku_spec.wan_download_allowed:
        violations.append(f"wan_download_gpu_forbidden:{sku_key}")

    slot_map: dict[str, SlotPoolState] = {}
    for st in slots:
        key = st.slot.strip().lower()
        if key in PER_SLOT_RESERVE_FLOOR_CU:
            slot_map[key] = st

    auth_slots = [s for s in slot_map.values() if s.authenticated and math.isfinite(s.balance_cu)]
    total_treasury = round(sum(s.balance_cu for s in auth_slots), 6)
    proj_total_treasury = round(total_treasury - est_cu, 6)

    if proj_total_treasury < TRI_ULTRA_TOTAL_RESERVE_FLOOR_CU:
        violations.append(
            f"tri_ultra_total_reserve_floor_breached:{proj_total_treasury:.2f}<{TRI_ULTRA_TOTAL_RESERVE_FLOOR_CU:.2f}"
        )

    fifo_harvest_active = any(s.balance_cu > FIFO_HARVEST_SLOT_THRESHOLD_CU for s in auth_slots)
    effective_daily_cap = (
        FIFO_HARVEST_DAILY_CAP_CU if fifo_harvest_active else SUSTAINABLE_DAILY_CAP_CU
    )

    target_day = utc_date or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    day_before = ledger.day_total_cu(target_day)
    tenant_before = ledger.day_tenant_cu(target_day, tenant) if tenant in VALID_TENANTS else 0.0
    proj_day_total = round(day_before + est_cu, 6)
    proj_tenant_day = round(tenant_before + est_cu, 6)

    if proj_day_total > effective_daily_cap:
        violations.append(
            f"fleet_daily_cap_exceeded:{proj_day_total:.2f}>{effective_daily_cap:.1f}"
        )

    # Cross-project fair-share & anti-starvation check (PhysProof+VerifiedMetal vs PT Protopia)
    sibling_tenant = (
        TENANT_PT_PROTOPIA if tenant == TENANT_PHYSPROOF else TENANT_PHYSPROOF
    )
    sibling_spent = ledger.day_tenant_cu(target_day, sibling_tenant)
    sibling_guarantee = TENANT_GUARANTEED_DAILY_CU[sibling_tenant]
    sibling_unspent_guarantee = max(0.0, sibling_guarantee - sibling_spent)

    all_active_sessions = [
        sess.strip().lower()
        for st in auth_slots
        for sess in st.active_sessions
        if sess.strip()
    ]
    if session_name.strip().lower() in all_active_sessions:
        violations.append(f"active_session_collision:{session_name!r}")

    sibling_has_active_vm = any(
        classify_session_tenant(sess) == sibling_tenant for sess in all_active_sessions
    )
    required_sibling_holdback = (
        min(sibling_unspent_guarantee, WORK_STEAL_SIBLING_MIN_BUFFER_CU)
        if (allow_idle_work_steal and not sibling_has_active_vm)
        else sibling_unspent_guarantee
    )
    fleet_headroom_after_run = round(effective_daily_cap - proj_day_total, 6)
    my_guarantee = TENANT_GUARANTEED_DAILY_CU.get(tenant, 0.0)

    if proj_tenant_day > my_guarantee and fleet_headroom_after_run < required_sibling_holdback:
        violations.append(
            f"sibling_fair_share_starvation:headroom_after={fleet_headroom_after_run:.2f}<"
            f"sibling_holdback={required_sibling_holdback:.2f}({sibling_tenant})"
        )

    # Select candidate slot respecting per-slot reserve floor & HTTP 503 failover exclusions
    excluded = {e.strip().lower() for e in excluded_slots if e and e.strip()}
    pref = preferred_slot.strip().lower()
    if pref not in {"auto", "u1", "u2", "u3"}:
        violations.append(f"invalid_preferred_slot:{preferred_slot!r}")

    viable_slots: list[SlotPoolState] = []
    for key in TRI_ULTRA_SLOTS:
        if key in excluded:
            continue
        if pref != "auto" and key != pref:
            continue
        st = slot_map.get(key)
        if st is None or not st.authenticated:
            continue
        if st.balance_cu - est_cu < st.reserve_floor_cu:
            continue
        viable_slots.append(st)

    if not viable_slots:
        violations.append(
            f"no_viable_slot_above_per_slot_floor:pref={pref},excluded={sorted(excluded)},est_cu={est_cu:.2f}"
        )
        chosen: SlotPoolState | None = None
    else:
        # Prefer FIFO-harvest slots (> 4,500 CU) first, then highest spendable headroom, then lowest live burn
        viable_slots.sort(
            key=lambda s: (
                1 if s.balance_cu > FIFO_HARVEST_SLOT_THRESHOLD_CU else 0,
                round(s.spendable_cu - ledger.day_slot_cu(target_day, s.slot), 4),
                -s.live_burn_cu_hr,
            ),
            reverse=True,
        )
        chosen = viable_slots[0]

    return SlotAllocationVerdict(
        ok=len(violations) == 0 and chosen is not None,
        chosen_slot=chosen.slot if chosen else None,
        compute_pool_badge=chosen.badge if chosen else None,
        sku=sku_key,
        effective_daily_cap_cu=effective_daily_cap,
        fifo_harvest_active=fifo_harvest_active,
        total_treasury_cu=total_treasury,
        projected_total_treasury_cu=proj_total_treasury,
        projected_day_total_cu=proj_day_total,
        projected_tenant_day_cu=proj_tenant_day,
        sibling_reserved_remaining_cu=round(required_sibling_holdback, 6),
        violations=tuple(violations),
    )


# ---------------------------------------------------------------------------
# Dual-Host Native Extreme & DeskPresence Cooperative GPU Lease
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LocalHostProfile:
    role: str
    power_mode: str
    gpu_tgp_watts: int
    vram_total_gib: float
    max_daemon_vram_gib: float
    cpu_worker_threads: int


HOST_PROFILES: dict[str, LocalHostProfile] = {
    "win_rtx5090_extreme": LocalHostProfile(
        role="win_rtx5090_extreme",
        power_mode="native_extreme_0xe0",
        gpu_tgp_watts=175,
        vram_total_gib=24.0,
        max_daemon_vram_gib=21.5,
        cpu_worker_threads=20,
    ),
    "mac_high_power": LocalHostProfile(
        role="mac_high_power",
        power_mode="macos_high_power",
        gpu_tgp_watts=60,
        vram_total_gib=36.0,
        max_daemon_vram_gib=24.0,
        cpu_worker_threads=12,
    ),
}


@dataclass(frozen=True)
class GpuLeaseState:
    holder_tenant: str | None = None
    holder_job_id: str = ""
    allocated_vram_gib: float = 0.0
    expires_epoch_s: float = 0.0


@dataclass(frozen=True)
class LocalGpuLeaseVerdict:
    ok: bool
    action: str  # "GRANT_NATIVE_EXTREME" | "YIELD_TO_SIBLING_LEASE" | "PREEMPT_USER_AT_DESK" | "PREEMPT_FOREIGN_VRAM_PID" | "REJECT_VRAM_BUDGET"
    host_profile: str
    power_mode: str
    granted_vram_gib: float
    reasons: tuple[str, ...]


def evaluate_local_gpu_lease(
    *,
    tenant: str,
    requested_vram_gib: float,
    host_role: str = "win_rtx5090_extreme",
    desk_presence_state: str = "AWAY",
    foreign_interactive_vram_mib: float = 0.0,
    current_lease: GpuLeaseState | None = None,
    now_epoch_s: float | None = None,
    explicit_foreground_override: bool = False,
) -> LocalGpuLeaseVerdict:
    """Arbitrate Native Extreme local GPU execution across DeskPresence, games, and PT Protopia."""
    if tenant not in VALID_TENANTS:
        raise ValueError(f"Unknown tenant {tenant!r}")
    profile = HOST_PROFILES.get(host_role)
    if profile is None:
        raise ValueError(f"Unknown host_role {host_role!r}; expected {sorted(HOST_PROFILES)}")

    reasons: list[str] = []
    presence = desk_presence_state.strip().upper()
    if presence == "PRESENT" and not explicit_foreground_override:
        return LocalGpuLeaseVerdict(
            ok=False,
            action="PREEMPT_USER_AT_DESK",
            host_profile=profile.role,
            power_mode=profile.power_mode,
            granted_vram_gib=0.0,
            reasons=("desk_presence_active_user_present",),
        )

    if not math.isfinite(foreign_interactive_vram_mib) or foreign_interactive_vram_mib < 0.0:
        return LocalGpuLeaseVerdict(
            ok=False,
            action="PREEMPT_FOREIGN_VRAM_PID",
            host_profile=profile.role,
            power_mode=profile.power_mode,
            granted_vram_gib=0.0,
            reasons=("invalid_foreign_vram_telemetry",),
        )
    if foreign_interactive_vram_mib > FOREIGN_PID_VRAM_PREEMPT_MIB and not explicit_foreground_override:
        return LocalGpuLeaseVerdict(
            ok=False,
            action="PREEMPT_FOREIGN_VRAM_PID",
            host_profile=profile.role,
            power_mode=profile.power_mode,
            granted_vram_gib=0.0,
            reasons=(f"foreign_pid_vram_mib:{foreign_interactive_vram_mib:.1f}>512.0",),
        )

    tenant_vram_cap = 16.0 if tenant == TENANT_PT_PROTOPIA else profile.max_daemon_vram_gib
    if not math.isfinite(requested_vram_gib) or requested_vram_gib <= 0.0 or requested_vram_gib > tenant_vram_cap:
        return LocalGpuLeaseVerdict(
            ok=False,
            action="REJECT_VRAM_BUDGET",
            host_profile=profile.role,
            power_mode=profile.power_mode,
            granted_vram_gib=0.0,
            reasons=(f"requested_vram_gib:{requested_vram_gib!r}>cap:{tenant_vram_cap:.1f}",),
        )

    now_s = time.time() if now_epoch_s is None else float(now_epoch_s)
    if (
        current_lease is not None
        and current_lease.holder_tenant is not None
        and current_lease.holder_tenant != tenant
        and current_lease.expires_epoch_s > now_s
    ):
        return LocalGpuLeaseVerdict(
            ok=False,
            action="YIELD_TO_SIBLING_LEASE",
            host_profile=profile.role,
            power_mode=profile.power_mode,
            granted_vram_gib=0.0,
            reasons=(
                f"active_sibling_lease:{current_lease.holder_tenant}:rem_s={current_lease.expires_epoch_s - now_s:.0f}",
            ),
        )

    reasons.append("native_extreme_lease_granted")
    return LocalGpuLeaseVerdict(
        ok=True,
        action="GRANT_NATIVE_EXTREME",
        host_profile=profile.role,
        power_mode=profile.power_mode,
        granted_vram_gib=round(requested_vram_gib, 3),
        reasons=tuple(reasons),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Tri-Ultra + Port Townsend Protopia Shared Compute Fleet Arbiter CLI"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_alloc = sub.add_parser("allocate", help="Select optimal Tri-Ultra Colab slot under shared caps")
    p_alloc.add_argument("--tenant", choices=sorted(VALID_TENANTS), default=TENANT_PHYSPROOF)
    p_alloc.add_argument("--session-name", required=True)
    p_alloc.add_argument("--sku", required=True, choices=sorted(COLAB_SKUS))
    p_alloc.add_argument("--estimated-cu", type=float, required=True)
    p_alloc.add_argument("--u1-cu", type=float, required=True, help="Current balance of U1")
    p_alloc.add_argument("--u2-cu", type=float, required=True, help="Current balance of U2")
    p_alloc.add_argument("--u3-cu", type=float, required=True, help="Current balance of U3")
    p_alloc.add_argument("--preferred-slot", default="auto")
    p_alloc.add_argument("--exclude-slot", action="append", default=[])
    p_alloc.add_argument("--requires-fp64", action="store_true")
    p_alloc.add_argument("--has-wan-download", action="store_true")
    p_alloc.add_argument("--allow-idle-work-steal", action="store_true")
    p_alloc.add_argument("--ledger", default=None)

    p_gpu = sub.add_parser("gpu-lease", help="Evaluate local Native Extreme GPU lease")
    p_gpu.add_argument("--tenant", choices=sorted(VALID_TENANTS), default=TENANT_PHYSPROOF)
    p_gpu.add_argument("--vram-gib", type=float, required=True)
    p_gpu.add_argument("--host-role", choices=sorted(HOST_PROFILES), default="win_rtx5090_extreme")
    p_gpu.add_argument("--desk-presence", default="AWAY")
    p_gpu.add_argument("--foreign-vram-mib", type=float, default=0.0)
    p_gpu.add_argument("--foreground-override", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "allocate":
        ledger = SharedFleetLedger(Path(args.ledger)) if args.ledger else SharedFleetLedger()
        slots = (
            SlotPoolState(slot="u1", authenticated=True, balance_cu=args.u1_cu),
            SlotPoolState(slot="u2", authenticated=True, balance_cu=args.u2_cu),
            SlotPoolState(slot="u3", authenticated=True, balance_cu=args.u3_cu),
        )
        verdict = select_tri_ultra_slot(
            tenant=args.tenant,
            session_name=args.session_name,
            sku=args.sku,
            estimated_cu=args.estimated_cu,
            slots=slots,
            ledger=ledger,
            requires_fp64=args.requires_fp64,
            has_wan_download=args.has_wan_download,
            preferred_slot=args.preferred_slot,
            excluded_slots=args.exclude_slot,
            allow_idle_work_steal=args.allow_idle_work_steal,
        )
        print(json.dumps(dataclasses.asdict(verdict), indent=2, sort_keys=True))
        return 0 if verdict.ok else 1

    if args.cmd == "gpu-lease":
        verdict = evaluate_local_gpu_lease(
            tenant=args.tenant,
            requested_vram_gib=args.vram_gib,
            host_role=args.host_role,
            desk_presence_state=args.desk_presence,
            foreign_interactive_vram_mib=args.foreign_vram_mib,
            explicit_foreground_override=args.foreground_override,
        )
        print(json.dumps(dataclasses.asdict(verdict), indent=2, sort_keys=True))
        return 0 if verdict.ok else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
