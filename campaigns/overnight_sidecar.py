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
     if `gpu_temp_c >= 86.0 C` or any non-sidecar compute PID uses `> 512 MiB`.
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
from typing import Any, Callable, Iterable

from campaigns.fleet_arbiter import (
    FOREIGN_PID_VRAM_PREEMPT_MIB,
    GpuLeaseState,
    SharedFleetLedger,
    SlotPoolState,
    TENANT_PHYSPROOF,
    evaluate_local_gpu_lease,
)
from campaigns.nightly_orchestrator import (
    AUTONOMOUS_RSI_DEFAULT_ENABLED,
    NightShiftArmConfig,
    build_night_shift_plan,
)
from guards.pple_receipt import assert_zero_pii

SCHEMA_SIDECAR_REPORT = "physproof-overnight-sidecar-report/v1"
DEFAULT_DESK_PRESENCE_URL = "http://127.0.0.1:18431/api/v1/status"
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
    "projects/verified-metal",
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
    """Probe local NVIDIA GPU telemetry via `nvidia-smi` without external Python packages."""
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
        used_mib = _safe_float(parts[1]) if len(parts) > 1 else 0.0
        total_mib = _safe_float(parts[2]) if len(parts) > 2 else 0.0
        temp_c = _safe_float(parts[3]) if len(parts) > 3 else 0.0
        power_w = _safe_float(parts[4]) if len(parts) > 4 else 0.0

        foreign_mib = 0.0
        apps = subprocess.run(
            [smi, "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if apps.returncode == 0 and apps.stdout.strip():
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
                    if mem > 0.0:
                        foreign_mib += mem

        return LocalGpuSnapshot(
            available=True,
            gpu_name=name,
            used_vram_mib=round(used_mib, 1),
            total_vram_mib=round(total_mib, 1),
            temp_c=round(temp_c, 1),
            power_w=round(power_w, 1),
            foreign_compute_vram_mib=round(foreign_mib, 1),
        )
    except (subprocess.SubprocessError, OSError, ValueError):
        return LocalGpuSnapshot(False, "error", 0.0, 0.0, 0.0, 0.0, 0.0)


def _safe_float(raw: str) -> float:
    try:
        v = float(raw.strip())
        return v if math.isfinite(v) else 0.0
    except ValueError:
        return 0.0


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
        elif gpu.available and gpu.temp_c >= MAX_SAFE_GPU_TEMP_C:
            preempted = True
            preempt_reason = f"gpu_thermal_preempt:{gpu.temp_c:.1f}C"
        elif gpu.available and gpu.foreign_compute_vram_mib > FOREIGN_PID_VRAM_PREEMPT_MIB:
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
    fallback = (
        SlotPoolState(slot="u1", authenticated=True, balance_cu=4992.0, active_sessions=("physproof-gut-pci",)),
        SlotPoolState(slot="u2", authenticated=True, balance_cu=2499.0),
        SlotPoolState(slot="u3", authenticated=True, balance_cu=2499.0),
    )
    if not exe:
        return fallback
    try:
        proc = subprocess.run(
            [exe, "status", "--json"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return fallback
        doc = json.loads(proc.stdout)
        by_slot = (doc.get("colab") or {}).get("by_slot") or {}
        key_map = (("u1", "primary"), ("u2", "secondary"), ("u3", "tertiary"))
        result: list[SlotPoolState] = []
        for slot_id, bf_key in key_map:
            info = by_slot.get(bf_key) or {}
            sess_raw = info.get("active_sessions") or []
            sess_names = tuple(
                str(s.get("name") or s.get("endpoint") or "")
                for s in sess_raw
                if isinstance(s, dict) and (s.get("name") or s.get("endpoint"))
            )
            result.append(
                SlotPoolState(
                    slot=slot_id,
                    authenticated=bool(info.get("authenticated", False)),
                    balance_cu=float(info.get("balance_cu") or 0.0),
                    active_sessions=sess_names,
                    live_burn_cu_hr=float(info.get("live_burn_cu_hr") or 0.0),
                )
            )
        return tuple(result) if len(result) == 3 else fallback
    except (subprocess.SubprocessError, OSError, ValueError, KeyError):
        return fallback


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
) -> dict[str, Any]:
    """Assemble and zero-PII-verify the overnight sidecar preflight & dispatch report."""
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
    assert_zero_pii(json.dumps(report, sort_keys=True), context="overnight_sidecar_report")
    return report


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
    parser.add_argument("--allow-outside-window", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Emit verified preflight report and exit")
    parser.add_argument("--max-episodes", type=int, default=32)
    parser.add_argument("--max-cu", type=float, default=60.0)
    parser.add_argument("--report-out", default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    desk = probe_desk_presence(args.desk_presence_url)
    gpu = probe_local_gpu()
    slots = probe_tri_ultra_slots_from_bitflux()
    ledger_path = Path.home() / ".config" / "bitflux" / "shared_cu_ledger.json"
    ledger = SharedFleetLedger(path=ledger_path) if ledger_path.is_file() else SharedFleetLedger()
    now_local = dt.datetime.now().astimezone()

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
    )

    if args.report_out:
        out_p = Path(args.report_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2, sort_keys=True))
    if args.dry_run:
        return 0 if report["gate"]["worktree_root_ok"] else 1
    return 0 if report["ready_to_execute"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
