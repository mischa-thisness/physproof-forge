#!/usr/bin/env python3
"""DeskPresence-Gated Tri-Ultra & Native Extreme Overnight Fleet Sidecar.

Pure Python >= 3.10 standard library (`kernel_authority == 0`, zero third-party
dependencies, zero hardcoded PII / personal paths / workstation hostnames).

Safely supervises overnight `00:30-09:30` local-time bounded discovery windows
across the Tri-Ultra (`U1`/`U2`/`U3`) Colab fleet and local `RTX 5090 24 GB`
Native Extreme (`0xE0` `175W`) workstation while enforcing:

  1. Fail-closed `DeskPresence` (`GET /api/v1/status`) gating: if the user is
     `PRESENT`, DeskPresence is paused, or the daemon is unreachable, local GPU
     execution is blocked or preempted within `< 2.0 s` (`poll_interval_s <= 1.0`).
  2. Hardware thermal & foreign-VRAM protection: blocks/preempts local GPU work
     if `gpu_temp_c >= 86.0 C`, any non-sidecar compute PID uses `> 512 MiB`,
     or `nvidia-smi` cannot tell.
  3. Isolated worktree confinement: refuses `..` traversal or direct execution
     inside live user checkouts (requiring an isolated scratch root such as
     `V:/forge-nightly/worktrees`).
  4. Shared Tri-Ultra + Port Townsend Protopia CU ledger arbitration via
     `campaigns.fleet_arbiter` & `campaigns.nightly_orchestrator` with
     `AUTONOMOUS_RSI_DEFAULT_ENABLED == False` preserved fail-closed.
"""
from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass
import datetime as dt
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Iterable, Sequence

from campaigns.fleet_arbiter import (
    FOREIGN_PID_VRAM_PREEMPT_MIB,
    FleetSpendEntry,
    GpuLeaseState,
    SharedFleetLedger,
    SlotPoolState,
    TENANT_GUARANTEED_DAILY_CU,
    TENANT_PHYSPROOF,
    TENANT_PT_PROTOPIA,
    TRI_ULTRA_SLOTS,
    evaluate_local_gpu_lease,
)
from campaigns.lyapunov_swingup_discovery import run_lyapunov_swingup_replay
from campaigns.nightly_orchestrator import (
    AUTONOMOUS_RSI_DEFAULT_ENABLED,
    NightShiftArmConfig,
    build_night_shift_plan,
)
from campaigns.rtx5090_cegis_crypto import run_cegis_crypto_campaign
from forge.sim_ledger import SimLedger
from guards.model_policy import DEFAULT_PHYSPROOF_MODEL, assert_physproof_model_allowed
from guards.pple_receipt import assert_zero_pii

SCHEMA_SIDECAR_REPORT = "physproof-overnight-sidecar-report/v1"
ISLAND_RESET_EPISODE_INTERVAL = 25
DEFAULT_DESK_PRESENCE_URL = "http://127.0.0.1:18431/api/v1/status"
DEFAULT_LIVE_ENDPOINT = "https://physproof.thisness.us/"
DEFAULT_WINDOW_START_MIN = 30        # 00:30 local time
DEFAULT_WINDOW_END_MIN = 9 * 60 + 30  # 09:30 local time
MAX_SAFE_GPU_TEMP_C = 86.0
DEFAULT_PREEMPT_POLL_S = 1.0
MAX_PREEMPT_POLL_S = 1.5
FORBIDDEN_LIVE_CHECKOUT_MARKERS: tuple[str, ...] = (
    "projects/physproof",
    "projects/physproof-forge",
    "projects/physproof-system",
    "projects/physproof-live",
)


@dataclass(frozen=True)
class DeskPresenceSnapshot:
    reachable: bool
    normalized_state: str  # "AWAY" | "PRESENT"
    raw_proximity_state: str
    sleep_mode: bool
    displays_asleep: bool
    screen_locked: bool
    paused: bool
    idle_sec: float
    pixel_sleep_mode_flag: bool = False
    wireless_docked: bool = False
    audio_muted: bool = False
    require_bedtime_quiet_sync: bool = False
    qualification: str = "unqualified"


@dataclass(frozen=True)
class LocalGpuSnapshot:
    available: bool
    gpu_name: str
    used_vram_mib: float
    total_vram_mib: float
    temp_c: float
    power_w: float
    foreign_compute_vram_mib: float


@dataclass(frozen=True)
class SidecarGateVerdict:
    ok: bool
    local_gpu_allowed: bool
    preempt_required: bool
    desk_presence_state: str
    reasons: tuple[str, ...]
    worktree_root_ok: bool
    within_window: bool


def classify_desk_presence_payload(payload: dict[str, Any] | None) -> DeskPresenceSnapshot:
    """Fail-closed, bedside-charger-aware classification of DeskPresence `/api/v1/status` JSON.

    Because wireless charging (`pixel.wireless_docked`) near a desk/bed sets
    `proximity_state == "present_at_desk"`, phone/host Bedtime `sleep_mode`
    (`sleep_mode`, `sleep_mode_from_remote`, or `pixel.sleep_mode_flag`) and
    workstation `displays_asleep` / `screen_locked` strictly override proximity
    to yield `AWAY` (unless `paused == True`), and `sleep_mode` also flags
    `require_bedtime_quiet_sync` whenever audio is not muted or displays are awake.
    """
    if not isinstance(payload, dict) or not payload.get("ok"):
        return DeskPresenceSnapshot(
            reachable=False,
            normalized_state="PRESENT",
            raw_proximity_state="unreachable",
            sleep_mode=False,
            displays_asleep=False,
            screen_locked=False,
            paused=False,
            idle_sec=0.0,
            qualification="fail_closed_unreachable",
        )

    raw_state = str(payload.get("proximity_state") or "unknown").strip().lower()
    pixel_obj = payload.get("pixel") if isinstance(payload.get("pixel"), dict) else {}
    pixel_sleep_flag = bool(pixel_obj.get("sleep_mode_flag", False))
    remote_sleep = bool(payload.get("sleep_mode_from_remote", False))
    sleep_mode = bool(payload.get("sleep_mode", False)) or remote_sleep or pixel_sleep_flag
    wireless_docked = bool(pixel_obj.get("wireless_docked", False) or pixel_obj.get("raw_wireless_now", False))
    audio_muted = bool(payload.get("audio_muted", False))
    displays_asleep = bool(payload.get("displays_asleep", False))
    screen_locked = bool(payload.get("screen_locked", False))
    paused = bool(payload.get("paused", False))
    try:
        idle_sec = float(payload.get("idle_sec") or 0.0)
    except (TypeError, ValueError):
        idle_sec = 0.0

    # Priority order:
    # 1. Explicit manual pause -> fail-closed PRESENT.
    # 2. Phone/host sleep_mode -> strong AWAY (overrides present_at_desk & bedside wireless_docked).
    # 3. Displays off or screen locked -> AWAY (overrides bedside wireless_docked present_at_desk).
    # 4. Explicit proximity away states -> AWAY.
    # 5. Otherwise (monitors awake & unlocked, not in sleep_mode) -> PRESENT (fail-closed).
    require_quiet_sync = False
    if paused:
        normalized = "PRESENT"
        qualification = "fail_closed_paused"
    elif sleep_mode:
        normalized = "AWAY"
        qualification = "phone_sleep_mode"
        require_quiet_sync = not (audio_muted and displays_asleep)
    elif displays_asleep or screen_locked:
        normalized = "AWAY"
        qualification = "displays_off_or_locked"
    elif raw_state in {"away", "absent", "sleep_mode", "locked"}:
        normalized = "AWAY"
        qualification = "proximity_away"
    elif raw_state in {"present_at_desk", "present"}:
        normalized = "PRESENT"
        qualification = "active_desk_screen_on_docked" if wireless_docked else "active_desk_screen_on"
    else:
        normalized = "PRESENT"
        qualification = "fail_closed_unknown_state"

    return DeskPresenceSnapshot(
        reachable=True,
        normalized_state=normalized,
        raw_proximity_state=raw_state,
        sleep_mode=sleep_mode,
        displays_asleep=displays_asleep,
        screen_locked=screen_locked,
        paused=paused,
        idle_sec=round(idle_sec, 1),
        pixel_sleep_mode_flag=pixel_sleep_flag,
        wireless_docked=wireless_docked,
        audio_muted=audio_muted,
        require_bedtime_quiet_sync=require_quiet_sync,
        qualification=qualification,
    )


def probe_desk_presence(
    url: str = DEFAULT_DESK_PRESENCE_URL,
    *,
    timeout_s: float = 2.0,
) -> DeskPresenceSnapshot:
    """Query local DeskPresence REST API; fail-closed to PRESENT on any error."""
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if resp.status != 200:
                return classify_desk_presence_payload(None)
            payload = json.loads(resp.read().decode("utf-8"))
        return classify_desk_presence_payload(payload)
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return classify_desk_presence_payload(None)


def probe_local_gpu(*, ignore_pids: Iterable[int] = ()) -> LocalGpuSnapshot:
    """Probe local NVIDIA GPU telemetry via `nvidia-smi` without external Python packages.

    `available=False` means that nobody knows how hot or how busy the GPU is, so no job may use it.
    """
    ignored = {int(p) for p in ignore_pids}
    smi = shutil.which("nvidia-smi")
    if not smi:
        return LocalGpuSnapshot(
            available=False,
            gpu_name="none",
            used_vram_mib=0.0,
            total_vram_mib=0.0,
            temp_c=0.0,
            power_w=0.0,
            foreign_compute_vram_mib=0.0,
        )
    try:
        proc = subprocess.run(
            [
                smi,
                "--query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return LocalGpuSnapshot(False, "error", 0.0, 0.0, 0.0, 0.0, 0.0)
        first = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        name = parts[0] if len(parts) > 0 else "gpu"
        used_mib = _safe_float(parts[1]) if len(parts) > 1 else None
        total_mib = _safe_float(parts[2]) if len(parts) > 2 else None
        temp_c = _safe_float(parts[3]) if len(parts) > 3 else None
        power_w = _safe_float(parts[4]) if len(parts) > 4 else None
        if used_mib is None or temp_c is None:
            return LocalGpuSnapshot(False, "error", 0.0, 0.0, 0.0, 0.0, 0.0)

        foreign_mib = 0.0
        apps = subprocess.run(
            [smi, "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if apps.returncode != 0:
            return LocalGpuSnapshot(False, "error", 0.0, 0.0, 0.0, 0.0, 0.0)
        if apps.stdout.strip():
            for line in apps.stdout.strip().splitlines():
                cols = [c.strip() for c in line.split(",")]
                if len(cols) >= 2:
                    try:
                        pid = int(cols[0])
                    except ValueError:
                        continue
                    if pid in ignored or pid == os.getpid():
                        continue
                    mem = _safe_float(cols[1])
                    if mem is None:
                        # Not reported for this process: it may hold all the memory in use.
                        foreign_mib = used_mib
                        break
                    if mem > 0.0:
                        foreign_mib += mem

        return LocalGpuSnapshot(
            available=True,
            gpu_name=name,
            used_vram_mib=round(used_mib, 1),
            total_vram_mib=round(total_mib or 0.0, 1),
            temp_c=round(temp_c, 1),
            power_w=round(power_w or 0.0, 1),
            foreign_compute_vram_mib=round(foreign_mib, 1),
        )
    except (subprocess.SubprocessError, OSError, ValueError):
        return LocalGpuSnapshot(False, "error", 0.0, 0.0, 0.0, 0.0, 0.0)


def _safe_float(raw: str) -> float | None:
    """Return the number, or None if nvidia-smi gave none (for example `[N/A]`)."""
    try:
        v = float(raw.strip())
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def is_within_overnight_window(
    now_local: dt.datetime,
    *,
    start_minute: int = DEFAULT_WINDOW_START_MIN,
    end_minute: int = DEFAULT_WINDOW_END_MIN,
) -> bool:
    """Return True if local time falls within the overnight window (default 00:30-09:30)."""
    minute_of_day = now_local.hour * 60 + now_local.minute
    if start_minute <= end_minute:
        return start_minute <= minute_of_day < end_minute
    return minute_of_day >= start_minute or minute_of_day < end_minute


def validate_isolated_worktree_root(worktree_root: str | Path) -> tuple[bool, str]:
    """Fail-closed verification that nightly worktrees live strictly outside live checkouts."""
    raw = str(worktree_root or "").strip()
    if not raw:
        return False, "empty_worktree_root"
    norm_posix = raw.replace("\\", "/").lower()
    if "/../" in norm_posix or norm_posix.startswith("../") or norm_posix.endswith("/..") or norm_posix == "..":
        return False, "worktree_path_traversal_forbidden"
    for marker in FORBIDDEN_LIVE_CHECKOUT_MARKERS:
        if marker in norm_posix:
            return False, f"worktree_inside_live_checkout:{marker}"
    if "forge-nightly" not in norm_posix and "worktree" not in norm_posix:
        return False, "worktree_root_must_be_isolated_nightly_dir"
    return True, "ok"


def evaluate_sidecar_gate(
    *,
    desk: DeskPresenceSnapshot,
    gpu: LocalGpuSnapshot,
    worktree_root: str | Path,
    now_local: dt.datetime,
    allow_outside_window: bool = False,
    requested_vram_gib: float = 12.0,
    current_gpu_lease: GpuLeaseState | None = None,
) -> SidecarGateVerdict:
    """Evaluate all fail-closed safety gates before running or continuing an overnight job."""
    reasons: list[str] = []
    wt_ok, wt_reason = validate_isolated_worktree_root(worktree_root)
    if not wt_ok:
        reasons.append(wt_reason)

    in_window = is_within_overnight_window(now_local)
    if not in_window and not allow_outside_window:
        reasons.append("outside_overnight_window_0030_0930")

    preempt = False
    if desk.normalized_state != "AWAY":
        preempt = True
        reasons.append(f"desk_presence_not_away:{desk.raw_proximity_state}")

    if not gpu.available:
        preempt = True
        reasons.append("gpu_telemetry_unavailable")

    if gpu.available and gpu.temp_c >= MAX_SAFE_GPU_TEMP_C:
        preempt = True
        reasons.append(f"gpu_thermal_ceiling_exceeded:{gpu.temp_c:.1f}C>={MAX_SAFE_GPU_TEMP_C:.1f}C")

    if gpu.available and gpu.foreign_compute_vram_mib > FOREIGN_PID_VRAM_PREEMPT_MIB:
        preempt = True
        reasons.append(
            f"foreign_compute_vram_active:{gpu.foreign_compute_vram_mib:.1f}MiB>{FOREIGN_PID_VRAM_PREEMPT_MIB:.0f}MiB"
        )

    gpu_verdict = evaluate_local_gpu_lease(
        tenant=TENANT_PHYSPROOF,
        requested_vram_gib=requested_vram_gib,
        host_role="win_rtx5090_extreme",
        desk_presence_state=desk.normalized_state,
        foreign_interactive_vram_mib=gpu.foreign_compute_vram_mib,
        current_lease=current_gpu_lease,
    )
    local_gpu_allowed = wt_ok and (in_window or allow_outside_window) and (not preempt) and gpu_verdict.ok
    if not gpu_verdict.ok:
        for v in gpu_verdict.reasons:
            if v not in reasons:
                reasons.append(v)

    return SidecarGateVerdict(
        ok=wt_ok and (in_window or allow_outside_window),
        local_gpu_allowed=local_gpu_allowed,
        preempt_required=preempt,
        desk_presence_state=desk.normalized_state,
        reasons=tuple(reasons),
        worktree_root_ok=wt_ok,
        within_window=in_window,
    )


def watch_child_with_preemption(
    proc: subprocess.Popen[Any],
    *,
    poll_fn: Callable[[], tuple[DeskPresenceSnapshot, LocalGpuSnapshot]],
    poll_interval_s: float = DEFAULT_PREEMPT_POLL_S,
    max_runtime_s: float = 1800.0,
) -> dict[str, Any]:
    """Supervise a local GPU child process with `< 2 s` DeskPresence & thermal preemption."""
    interval = max(0.05, min(float(poll_interval_s), MAX_PREEMPT_POLL_S))
    started = time.monotonic()
    preempted = False
    preempt_reason = ""
    while True:
        rc = proc.poll()
        if rc is not None:
            return {
                "exit_code": rc,
                "preempted": preempted,
                "preempt_reason": preempt_reason,
                "elapsed_s": round(time.monotonic() - started, 3),
            }
        desk, gpu = poll_fn()
        if desk.normalized_state != "AWAY":
            preempted = True
            preempt_reason = f"desk_presence_preempt:{desk.raw_proximity_state}"
        elif not gpu.available:
            preempted = True
            preempt_reason = "gpu_telemetry_unavailable"
        elif gpu.temp_c >= MAX_SAFE_GPU_TEMP_C:
            preempted = True
            preempt_reason = f"gpu_thermal_preempt:{gpu.temp_c:.1f}C"
        elif gpu.foreign_compute_vram_mib > FOREIGN_PID_VRAM_PREEMPT_MIB:
            preempted = True
            preempt_reason = f"foreign_vram_preempt:{gpu.foreign_compute_vram_mib:.1f}MiB"
        elif (time.monotonic() - started) >= max_runtime_s:
            preempted = True
            preempt_reason = f"max_runtime_exceeded:{max_runtime_s:.0f}s"

        if preempted:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
            return {
                "exit_code": proc.returncode,
                "preempted": True,
                "preempt_reason": preempt_reason,
                "elapsed_s": round(time.monotonic() - started, 3),
            }
        time.sleep(interval)


def probe_tri_ultra_slots_from_bitflux(timeout_s: float = 15.0) -> tuple[SlotPoolState, ...]:
    """Read live anonymized `U1`/`U2`/`U3` CU balances & active sessions via `bitflux-colab`."""
    exe = shutil.which("bitflux-colab") or shutil.which("bitflux-colab.cmd")
    # An unreadable balance counts as none, so that nothing paid starts on a guess.
    unknown = tuple(
        SlotPoolState(slot=slot, authenticated=False, balance_cu=0.0) for slot in TRI_ULTRA_SLOTS
    )
    if not exe:
        return unknown
    try:
        proc = subprocess.run(
            [exe, "status", "--json"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return unknown
        doc = json.loads(proc.stdout)
        colab_doc = doc.get("colab") or {}
        by_slot = colab_doc.get("by_slot") or {}
        expiry_by_slot = (colab_doc.get("expiry_radar") or {}).get("by_slot") or {}
        key_map = (("u1", "primary"), ("u2", "secondary"), ("u3", "tertiary"))
        result: list[SlotPoolState] = []
        for slot_id, bf_key in key_map:
            info = by_slot.get(bf_key) or {}
            exp_info = expiry_by_slot.get(bf_key) or {}
            sess_raw = info.get("active_sessions") or []
            sess_names = tuple(
                str(s.get("name") or s.get("endpoint") or "")
                for s in sess_raw
                if isinstance(s, dict) and (s.get("name") or s.get("endpoint"))
            )
            active_cnt = int(info.get("active_sessions_count") or 0)
            if not sess_names and active_cnt > 0:
                sess_names = tuple(f"active-session-{idx + 1}" for idx in range(active_cnt))
            raw_days = exp_info.get("days_until_next_expiry")
            days_until = int(raw_days) if isinstance(raw_days, (int, float)) and not isinstance(raw_days, bool) else None
            result.append(
                SlotPoolState(
                    slot=slot_id,
                    authenticated=bool(info.get("authenticated", False)),
                    balance_cu=float(info.get("balance_cu") or 0.0),
                    active_sessions=sess_names,
                    live_burn_cu_hr=float(info.get("live_burn_cu_hr") or 0.0),
                    expiring_45d_cu=float(exp_info.get("expiring_45d_cu") or 0.0),
                    days_until_next_expiry=days_until,
                )
            )
        return tuple(result) if len(result) == 3 else unknown
    except (subprocess.SubprocessError, OSError, ValueError, KeyError):
        return unknown


def load_or_init_sidecar_sim_ledger(
    sim_ledger_path: Path | None,
    *,
    policy_model: str = DEFAULT_PHYSPROOF_MODEL,
    session_tag: str = "",
) -> tuple[SimLedger, dict[str, Any]]:
    """Load or initialize cross-session zero-PII `ForgeSIM` ledger across fresh-context night shifts."""
    spec = assert_physproof_model_allowed(policy_model, run_scope="standard", target_module_count=1)
    loaded_existing = False
    if sim_ledger_path is not None and sim_ledger_path.is_file():
        sim = SimLedger.load(sim_ledger_path)
        sim.carry_forward(next_policy_model=spec.canonical_id, session_tag=session_tag or "night_sidecar")
        loaded_existing = True
    else:
        sim = SimLedger(
            evolve_ids=(
                "E1_rtx5090_cegis_crypto",
                "E2_lyapunov_swingup_discovery",
                "E3_local_gpu_supervised",
            ),
        )
    meta = {
        "policy_model": spec.canonical_id,
        "loaded_existing": loaded_existing,
        "sim_ledger_sha256": sim.ledger_sha256(),
        "problem_count": len(sim.problems),
        "rule9_prune_triggers": sim.rule9_prune_triggers(current_policy_model=spec.canonical_id),
        "island_reset_interval_episodes": ISLAND_RESET_EPISODE_INTERVAL,
    }
    return sim, meta


def maybe_island_reset_sim_ledger(
    sim: SimLedger,
    *,
    episode_count: int,
    policy_model: str = DEFAULT_PHYSPROOF_MODEL,
) -> bool:
    """Carry forward `ForgeSIM` cleanly across 25-episode fresh-context island resets."""
    spec = assert_physproof_model_allowed(policy_model, run_scope="standard", target_module_count=1)
    if episode_count > 0 and episode_count % ISLAND_RESET_EPISODE_INTERVAL == 0:
        sim.carry_forward(
            next_policy_model=spec.canonical_id,
            session_tag=f"island_reset_ep_{episode_count}",
        )
        return True
    return False


def build_sidecar_report(
    *,
    desk: DeskPresenceSnapshot,
    gpu: LocalGpuSnapshot,
    slots: Iterable[SlotPoolState],
    worktree_root: str | Path,
    now_local: dt.datetime,
    armed_by_human: bool = AUTONOMOUS_RSI_DEFAULT_ENABLED,
    allow_outside_window: bool = False,
    max_episodes: int = 32,
    max_total_cu: float = 60.0,
    ledger: SharedFleetLedger | None = None,
    sim_ledger_path: Path | None = None,
    policy_model: str = DEFAULT_PHYSPROOF_MODEL,
) -> dict[str, Any]:
    """Assemble and zero-PII-verify the overnight sidecar preflight & dispatch report."""
    model_spec = assert_physproof_model_allowed(policy_model, run_scope="standard", target_module_count=1)
    sim_summary: dict[str, Any] | None = None
    if sim_ledger_path is not None:
        _, sim_summary = load_or_init_sidecar_sim_ledger(
            sim_ledger_path,
            policy_model=model_spec.canonical_id,
            session_tag="preflight",
        )
    gate = evaluate_sidecar_gate(
        desk=desk,
        gpu=gpu,
        worktree_root=worktree_root,
        now_local=now_local,
        allow_outside_window=allow_outside_window,
    )
    utc_date = now_local.astimezone(dt.timezone.utc).strftime("%Y-%m-%d")
    arm = NightShiftArmConfig(
        armed_by_human=bool(armed_by_human),
        max_episodes=max_episodes,
        max_total_cu=max_total_cu,
        desk_presence_state=desk.normalized_state,
        foreign_interactive_vram_mib=gpu.foreign_compute_vram_mib,
        utc_date=utc_date,
    )
    slot_tuple = tuple(slots)
    plan = build_night_shift_plan(arm=arm, slots=slot_tuple, ledger=ledger)

    # Anonymize path to drive/folder basename only (zero PII / zero home paths)
    wt_label = Path(str(worktree_root)).name or "worktrees"
    report = {
        "schema": SCHEMA_SIDECAR_REPORT,
        "kernel_authority": 0,
        "autonomous_rsi_default_enabled": AUTONOMOUS_RSI_DEFAULT_ENABLED,
        "policy_model": model_spec.canonical_id,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "local_time": now_local.strftime("%H:%M"),
        "worktree_label": wt_label,
        "gate": dataclasses.asdict(gate),
        "desk_presence": dataclasses.asdict(desk),
        "local_gpu": dataclasses.asdict(gpu),
        "tri_ultra_pools": [
            {
                "compute_pool": s.badge,
                "authenticated": s.authenticated,
                "balance_cu": round(s.balance_cu, 2),
                "spendable_cu": round(s.spendable_cu, 2),
                "active_sessions_count": len(s.active_sessions),
            }
            for s in slot_tuple
        ],
        "night_shift_plan": plan,
        "ready_to_execute": bool(gate.ok and plan["ok"]),
    }
    if sim_summary is not None:
        report["sim_memory"] = sim_summary
        report["sim_ledger_sha256"] = sim_summary["sim_ledger_sha256"]
    assert_zero_pii(json.dumps(report, sort_keys=True), context="overnight_sidecar_report")
    return report


def emit_live_heartbeat(
    *,
    summary: dict[str, Any],
    room: str = "engine",
    endpoint: str = DEFAULT_LIVE_ENDPOINT,
    timeout_s: float = 4.0,
) -> dict[str, Any]:
    """Best-effort zero-PII heartbeat to `physproof-live` (`room=engine` or `room=main`).

    Non-fatal when offline or when no `LIVE_INGEST_TOKEN` / `PHYSPROOF_LIVE_TOKEN`
    environment variable is configured. Never logs or returns secret tokens.
    """
    token = (
        os.environ.get("LIVE_INGEST_TOKEN", "").strip()
        or os.environ.get("PHYSPROOF_LIVE_TOKEN", "").strip()
        or os.environ.get("PHYSPROOF_SYNC_TOKEN", "").strip()
    )
    if not token:
        return {"sent": False, "room": room, "reason": "no_token_configured"}
    safe_room = room if room in {"engine", "main", "control", "lab"} else "engine"
    now_ms = int(time.time() * 1000)
    run_id = f"sidecar-night-{now_ms}"
    payload = {
        "session_id": run_id,
        "active": False,
        "model": "physproof-overnight-sidecar",
        "events": [
            {
                "ts": now_ms,
                "kind": "info",
                "text": (
                    f"[overnight-sidecar] executed={summary.get('executed')} ok={summary.get('ok')} "
                    f"episodes={len(summary.get('episodes', []))} "
                    f"desk={summary.get('desk_presence_state', 'UNKNOWN')}"
                ),
            }
        ],
    }
    raw = json.dumps(payload, sort_keys=True)
    assert_zero_pii(raw, context="overnight_sidecar_live_heartbeat")
    url = f"{endpoint.rstrip('/')}/?room={safe_room}"
    req = urllib.request.Request(
        url,
        data=raw.encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "X-PhysProof-Op": "ingest",
            "User-Agent": "physproof-overnight-sidecar/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return {"sent": 200 <= resp.status < 300, "room": safe_room, "http_status": resp.status}
    except (urllib.error.URLError, TimeoutError, OSError):
        return {"sent": False, "room": safe_room, "reason": "network_unavailable"}


def execute_bounded_night_shift(
    *,
    desk: DeskPresenceSnapshot,
    gpu: LocalGpuSnapshot,
    slots: Iterable[SlotPoolState],
    worktree_root: str | Path,
    now_local: dt.datetime,
    armed_by_human: bool = AUTONOMOUS_RSI_DEFAULT_ENABLED,
    execute_requested: bool = False,
    allow_outside_window: bool = False,
    max_episodes: int = 32,
    max_total_cu: float = 60.0,
    ledger: SharedFleetLedger | None = None,
    crypto_vectors: int = 10_000,
    lyapunov_systems: Sequence[str] | None = None,
    live_room: str = "engine",
    emit_heartbeat: bool = False,
    desk_poll_fn: Callable[[], tuple[DeskPresenceSnapshot, LocalGpuSnapshot]] | None = None,
    local_gpu_cmd: Sequence[str] | None = None,
    sim_ledger_path: Path | None = None,
    policy_model: str = DEFAULT_PHYSPROOF_MODEL,
) -> dict[str, Any]:
    """Run bounded zero-trust overnight discovery episodes behind fail-closed arming & DeskPresence gates."""
    model_spec = assert_physproof_model_allowed(policy_model, run_scope="standard", target_module_count=1)
    slot_tuple = tuple(slots)
    active_ledger = ledger if ledger is not None else SharedFleetLedger()
    preflight = build_sidecar_report(
        desk=desk,
        gpu=gpu,
        slots=slot_tuple,
        worktree_root=worktree_root,
        now_local=now_local,
        armed_by_human=armed_by_human,
        allow_outside_window=allow_outside_window,
        max_episodes=max_episodes,
        max_total_cu=max_total_cu,
        ledger=active_ledger,
        sim_ledger_path=sim_ledger_path,
        policy_model=model_spec.canonical_id,
    )

    if not armed_by_human or not execute_requested:
        out = {
            **preflight,
            "execution": {
                "executed": False,
                "ok": False,
                "status": "REFUSED_UNARMED",
                "reason": "execute_requires_both_arm_bounded_night_shift_and_execute",
                "desk_presence_state": desk.normalized_state,
                "local_gpu_used": False,
                "episodes": [],
            },
        }
        assert_zero_pii(json.dumps(out, sort_keys=True), context="overnight_sidecar_unarmed")
        return out

    if not preflight["gate"]["ok"] or not preflight["night_shift_plan"]["ok"]:
        reasons = list(preflight["gate"]["reasons"]) + list(preflight["night_shift_plan"]["violations"])
        out = {
            **preflight,
            "execution": {
                "executed": False,
                "ok": False,
                "status": "BLOCKED_BY_GATE",
                "reason": ";".join(reasons) or "preflight_gate_not_ok",
                "desk_presence_state": desk.normalized_state,
                "local_gpu_used": False,
                "episodes": [],
            },
        }
        assert_zero_pii(json.dumps(out, sort_keys=True), context="overnight_sidecar_blocked")
        return out

    t0 = time.perf_counter()
    episodes: list[dict[str, Any]] = []
    budget_left = max(0, int(max_episodes))

    # Episode 1: Pure-stdlib Constant-Time CEGIS Crypto Superoptimization (ChaCha20 + Poly1305 + P61)
    if budget_left > 0:
        budget_left -= 1
        cegis_res = run_cegis_crypto_campaign(vectors_per_primitive=crypto_vectors)
        episodes.append(
            {
                "episode_id": "E1_rtx5090_cegis_crypto",
                "surface": "local_cpu_stdlib",
                "epistemic_class": cegis_res["epistemic_class"],
                "ok": bool(cegis_res["ok"]),
                "total_vector_checks": cegis_res["total_vector_checks"],
                "mutants_killed": cegis_res["mutant_suite"]["killed"],
                "mutants_total": cegis_res["mutant_suite"]["total"],
                "pple_chain_tip_sha256": cegis_res["pple_v1"]["chain_tip_sha256"],
                "elapsed_s": cegis_res["elapsed_s"],
            }
        )

    # Episode 2: Pure-stdlib Exact Integer Aff4/Aff6 Non-Local Lyapunov Replay Verification
    if budget_left > 0:
        budget_left -= 1
        lyap_res = run_lyapunov_swingup_replay(systems=lyapunov_systems)
        episodes.append(
            {
                "episode_id": "E2_lyapunov_swingup_discovery",
                "surface": "local_cpu_stdlib",
                "epistemic_class": lyap_res["epistemic_class"],
                "compute_pool_origin": lyap_res["compute_pool"],
                "ok": bool(lyap_res["ok"]),
                "total_leaves_verified": lyap_res["total_leaves_verified"],
                "bundle_sha256": lyap_res["bundle_sha256"],
                "elapsed_s": lyap_res["elapsed_s"],
            }
        )

    # Optional Episode 3: Heavy Local GPU Subprocess (Strictly gated by DeskPresence==AWAY & < 2s preemption)
    local_gpu_used = False
    local_gpu_preempt: dict[str, Any] | None = None
    if local_gpu_cmd and budget_left > 0:
        if preflight["gate"]["local_gpu_allowed"]:
            budget_left -= 1
            local_gpu_used = True
            proc = subprocess.Popen(list(local_gpu_cmd))
            # The job's own memory is not foreign.
            poll_cb = desk_poll_fn or (lambda: (probe_desk_presence(), probe_local_gpu(ignore_pids=(proc.pid,))))
            local_gpu_preempt = watch_child_with_preemption(
                proc,
                poll_fn=poll_cb,
                poll_interval_s=DEFAULT_PREEMPT_POLL_S,
            )
            episodes.append(
                {
                    "episode_id": "E3_local_gpu_supervised",
                    "surface": "local_gpu_native_extreme",
                    "ok": (local_gpu_preempt["exit_code"] == 0) and (not local_gpu_preempt["preempted"]),
                    "preempted": local_gpu_preempt["preempted"],
                    "preempt_reason": local_gpu_preempt["preempt_reason"],
                    "elapsed_s": local_gpu_preempt["elapsed_s"],
                }
            )
        else:
            local_gpu_preempt = {
                "skipped": True,
                "reason": ";".join(preflight["gate"]["reasons"]) or "local_gpu_not_allowed",
            }

    all_ep_ok = bool(episodes) and all(bool(ep.get("ok")) for ep in episodes)
    utc_now = dt.datetime.now(dt.timezone.utc)
    utc_date = now_local.astimezone(dt.timezone.utc).strftime("%Y-%m-%d")

    # Record zero-PII run entry into shared fleet ledger (best-effort persistence if path is writable)
    ledger_persisted = False
    entry = FleetSpendEntry(
        run_id=f"night-sidecar-{utc_now.strftime('%Y%m%dT%H%M%SZ')}",
        utc_date=utc_date,
        timestamp_utc=utc_now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        tenant=TENANT_PHYSPROOF,
        slot="u2",
        session_name="exp-night-sidecar-local",
        sku="cpu-highram",
        cu_spent=0.0,
        status="completed_local_execute" if all_ep_ok else "failed_local_execute",
    )
    try:
        active_ledger.append(entry)
        ledger_persisted = active_ledger.path is not None
    except OSError:
        ledger_persisted = False

    pt_fair_share = {
        "physproof_guaranteed_cu_day": TENANT_GUARANTEED_DAILY_CU[TENANT_PHYSPROOF],
        "pt_protopia_guaranteed_cu_day": TENANT_GUARANTEED_DAILY_CU[TENANT_PT_PROTOPIA],
        "utc_date": utc_date,
        "today_physproof_cu": active_ledger.day_tenant_cu(utc_date, TENANT_PHYSPROOF),
        "today_pt_protopia_cu": active_ledger.day_tenant_cu(utc_date, TENANT_PT_PROTOPIA),
        "today_fleet_total_cu": active_ledger.day_total_cu(utc_date),
        "ledger_entries_count": len(active_ledger.entries),
        "ledger_persisted": ledger_persisted,
    }

    exec_block: dict[str, Any] = {
        "executed": True,
        "ok": all_ep_ok,
        "status": "COMPLETED" if all_ep_ok else "PARTIAL_OR_FAILED",
        "desk_presence_state": desk.normalized_state,
        "local_gpu_allowed": bool(preflight["gate"]["local_gpu_allowed"]),
        "local_gpu_used": local_gpu_used,
        "local_gpu_supervision": local_gpu_preempt,
        "episodes_run": len(episodes),
        "episodes": episodes,
        "pt_protopia_fair_share": pt_fair_share,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    if sim_ledger_path is not None:
        sim_obj, _ = load_or_init_sidecar_sim_ledger(
            sim_ledger_path,
            policy_model=model_spec.canonical_id,
            session_tag=f"night_shift_{utc_date}",
        )
        ep_ids = [str(ep["episode_id"]) for ep in episodes]
        passed_ids = [str(ep["episode_id"]) for ep in episodes if ep.get("ok")]
        if ep_ids:
            staged = sim_obj.stage_attempt(
                root_cause="Overnight bounded local discovery window verification",
                action_summary=f"Execute bounded night-shift episodes ({', '.join(ep_ids)})",
                predicted_targets=ep_ids,
                touched_components=["campaigns/overnight_sidecar.py"],
                table4_category="reused_directly",
                provenance={
                    "policy_model": model_spec.canonical_id,
                    "lean_version": "4.37.0",
                    "tier": "standard",
                    "track_id": "overnight_sidecar",
                    "round": max(1, len(sim_obj.problems) + 1),
                },
                stratum="overnight_sidecar",
            )
            sim_obj.commit_attempt_outcome(
                attempt_id=staged.attempt_id,
                passed_targets=passed_ids,
                total=len(ep_ids),
                observation_summary=f"Completed {len(passed_ids)}/{len(ep_ids)} bounded episodes (ok={all_ep_ok})",
                cu_consumed=0.0,
            )
            maybe_island_reset_sim_ledger(
                sim_obj,
                episode_count=len(active_ledger.entries),
                policy_model=model_spec.canonical_id,
            )
        sim_sha = sim_obj.save(sim_ledger_path)
        exec_block["sim_ledger_sha256"] = sim_sha
        exec_block["sim_problem_count"] = len(sim_obj.problems)
    if emit_heartbeat:
        exec_block["live_heartbeat"] = emit_live_heartbeat(summary=exec_block, room=live_room)

    result = {
        **preflight,
        "execution": exec_block,
    }
    assert_zero_pii(json.dumps(result, sort_keys=True), context="overnight_sidecar_execute_receipt")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="DeskPresence-Gated Tri-Ultra & Native Extreme Overnight Fleet Sidecar"
    )
    parser.add_argument(
        "--worktree-root",
        default=os.environ.get("PHYSPROOF_NIGHTLY_WORKTREE_ROOT", "V:/forge-nightly/worktrees"),
        help="Isolated nightly worktree root (outside live repos)",
    )
    parser.add_argument(
        "--desk-presence-url",
        default=os.environ.get("DESK_PRESENCE_STATUS_URL", DEFAULT_DESK_PRESENCE_URL),
    )
    parser.add_argument(
        "--arm-bounded-night-shift",
        action="store_true",
        help="Explicitly arm a single bounded night-shift run (default OFF)",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute bounded local discovery episodes (requires --arm-bounded-night-shift)",
    )
    parser.add_argument("--allow-outside-window", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Emit verified preflight report and exit")
    parser.add_argument("--max-episodes", type=int, default=32)
    parser.add_argument("--max-cu", type=float, default=60.0)
    parser.add_argument("--crypto-vectors", type=int, default=10_000)
    parser.add_argument("--live-room", default="engine", choices=("engine", "main", "control", "lab"))
    parser.add_argument("--emit-live-heartbeat", action="store_true")
    parser.add_argument("--ledger-path", default=None, help="Optional shared_cu_ledger.json path override")
    parser.add_argument("--sim-ledger", default=None, help="Optional zero-PII ForgeSIM sim_ledger.json persistence path")
    parser.add_argument("--policy-model", default=DEFAULT_PHYSPROOF_MODEL, help="Validated >= Neon policy model")
    parser.add_argument("--report-out", default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    desk = probe_desk_presence(args.desk_presence_url)
    gpu = probe_local_gpu()
    slots = probe_tri_ultra_slots_from_bitflux()
    ledger_path = Path(args.ledger_path) if args.ledger_path else (Path.home() / ".config" / "bitflux" / "shared_cu_ledger.json")
    ledger = SharedFleetLedger(path=ledger_path)
    sim_ledger_path = Path(args.sim_ledger) if args.sim_ledger else None
    now_local = dt.datetime.now().astimezone()

    if args.execute and not args.dry_run:
        report = execute_bounded_night_shift(
            desk=desk,
            gpu=gpu,
            slots=slots,
            worktree_root=args.worktree_root,
            now_local=now_local,
            armed_by_human=bool(args.arm_bounded_night_shift),
            execute_requested=True,
            allow_outside_window=bool(args.allow_outside_window),
            max_episodes=args.max_episodes,
            max_total_cu=args.max_cu,
            ledger=ledger,
            crypto_vectors=args.crypto_vectors,
            live_room=args.live_room,
            emit_heartbeat=bool(args.emit_live_heartbeat),
            sim_ledger_path=sim_ledger_path,
            policy_model=args.policy_model,
        )
    else:
        report = build_sidecar_report(
            desk=desk,
            gpu=gpu,
            slots=slots,
            worktree_root=args.worktree_root,
            now_local=now_local,
            armed_by_human=bool(args.arm_bounded_night_shift),
            allow_outside_window=bool(args.allow_outside_window),
            max_episodes=args.max_episodes,
            max_total_cu=args.max_cu,
            ledger=ledger,
            sim_ledger_path=sim_ledger_path,
            policy_model=args.policy_model,
        )

    if args.report_out:
        out_p = Path(args.report_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2, sort_keys=True))
    if args.dry_run:
        return 0 if report["gate"]["worktree_root_ok"] else 1
    if args.execute:
        ex = report.get("execution") or {}
        return 0 if (ex.get("executed") and ex.get("ok")) else 1
    return 0 if report["ready_to_execute"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
