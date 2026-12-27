#!/usr/bin/env python3
"""Lane-B Colab GPU Campaign Runner, Circuit-Breakers & Dual-Layer Teardown (`CNL-20261214-15F6`).

Pure Python >= 3.10 standard library (zero third-party dependencies). Enforces the
ratified Lane-B compute governance contract across all 5 empirical physics campaigns
(`C1-C5`) and 4 measure bridges (`B1-B4`):

  1. Hard CU Circuit-Breakers:
       - `<= 15.0 CU` per single run abort;
       - `<= 25.0 CU/day` hard daily breaker;
       - `<= 40.0 CU` Waves 0-3 cumulative program ceiling;
       - `>= 3,500.00 CU` hard treasury reserve floor.
  2. Hardware & Precision Routing Locks:
       - `0%` daytime local workstation GPU load during `07:00-01:00` local time
         (overnight `01:00-07:00` optional only);
       - `0` GPUs/accelerators during raw WAN archive downloads (`cpu-highram` only);
       - Strict FP64 (`JAX_ENABLE_X64=1`, `dtype="float64"`) GPU routing to `a100`
         (`11.77 CU/hr`) or `h100` (`14.50 CU/hr`) ONLY (`t4`, `l4`, `g4`, `tpu-v6e`
         strictly banned for FP64).
  3. Sibling-Session Safety:
       - Mandatory `cloud_status` inspection before any session launch or stop;
       - All expedition sessions isolated under dedicated `exp-<lane>-*` names;
       - Fail-closed refusal (`SiblingSessionProtectionError`) to stop or modify
         foreign/sibling sessions (`rung2-pi-audit`, `pi-lab-num`, `physproof`, or
         any pre-existing session discovered via `cloud_status`).
  4. Dual-Layer Orphan-VM Teardown:
       - Layer 1: Detached boot-time in-VM POSIX `bash` TTL dead-man self-kill daemon
         (`<= 90 min` GPU/accelerator lease, `<= 120 min` CPU lease) armed immediately
         on boot before any payload executes;
       - Layer 2: Sibling-lock-aware caller `finally:` teardown wrapper (`cloud_stop_session`
         / `colab stop`) + append-only CU spend ledger + zero-PII `cloud_emit_event` hooks.
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
from dataclasses import dataclass, field
import datetime as dt
import json
import math
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol

from campaigns.paid_session import (
    LIST_TIMEOUT_S,
    STOP_ATTEMPTS,
    STOP_TIMEOUT_S,
    MachineMayBeRunningError,
    merge_ledger_rows,
    parse_sessions_listing,
)
from guards.pple_receipt import assert_zero_pii, find_pii_or_local_paths

# ---------------------------------------------------------------------------
# Ratified Charter Constants (`CNL-20261214-15F6`)
# ---------------------------------------------------------------------------
SCHEMA_LEDGER = "physproof-lane-b-spend-ledger/v1"
SCHEMA_EVENT = "physproof-lane-b-cloud-event/v1"

# One ledger for all five campaigns, because the daily and program caps apply to their sum.
DEFAULT_LEDGER_PATH = Path("out/lane_b_spend_ledger.jsonl")
LEGACY_LEDGER_PATHS: tuple[Path, ...] = (
    Path("out/wave2_spend_ledger.jsonl"),
    Path("out/wave3_spend_ledger.jsonl"),
)
# The client may ask four times for up to 120 s each, with pauses in between. Killing it earlier can
# leave a machine that nobody has a name for.
START_TIMEOUT_S = 600

LANE_B_MAX_CU_PER_RUN: float = 15.0
LANE_B_MAX_CU_PER_DAY: float = 25.0
LANE_B_MAX_CU_PROGRAM: float = 40.0
TREASURY_HARD_RESERVE_FLOOR_CU: float = 3500.0

MAX_GPU_TTL_MINUTES: int = 90
MAX_CPU_TTL_MINUTES: int = 120

DAYTIME_LOCAL_GPU_BAN_START_HOUR: int = 7   # 07:00 local time
DAYTIME_LOCAL_GPU_BAN_END_HOUR: int = 1     # 01:00 local time (ban is 07:00..23:59 and 00:00..00:59)

ALLOWED_EXPEDITION_PREFIXES: tuple[str, ...] = (
    "exp-w0-",
    "exp-c1-",
    "exp-c2-",
    "exp-c3a-",
    "exp-c3b-",
    "exp-c4-",
    "exp-c5-",
    "exp-b1-",
    "exp-b2-",
    "exp-b3-",
    "exp-b4-",
    "exp-ctrl-",
    "exp-metal-",
    "exp-uv-",
    "exp-soc-",
    "exp-falsifier-",
)

PROTECTED_SIBLING_SESSIONS: frozenset[str] = frozenset(
    {
        "rung2-pi-audit",
        "pi-lab-num",
        "physproof",
        "physproof-main",
        "physproof-cpt",
        "physproof-linter",
        "physproof-alphaproof",
        "protopia-sim",
        "physproof-metal",
    }
)

PROTECTED_SIBLING_PREFIXES: tuple[str, ...] = (
    "rung2-",
    "pi-lab-",
    "physproof",
    "pt-",
    "protopia-",
    "nb09",
    "nb10",
    "trailscan-",
    "vm-",
    "metal-",
)

SESSION_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{3,62}$")


class LaneBError(RuntimeError):
    """Base exception for fail-closed Lane-B Colab runner enforcement."""


class CircuitBreakerTrippedError(LaneBError):
    """Raised when any Lane-B CU, SKU, FP64, WAN, or local-GPU circuit-breaker trips."""

    def __init__(self, message: str, violations: list[str] | None = None) -> None:
        super().__init__(message)
        self.violations: list[str] = list(violations or [])


class SiblingSessionProtectionError(LaneBError):
    """Raised when an operation attempts to touch or stop a protected sibling Colab session."""


@dataclass(frozen=True)
class ColabSkuSpec:
    sku: str
    display_name: str
    cu_per_hr: float
    is_gpu: bool
    is_accelerator: bool
    fp64_allowed: bool
    wan_download_allowed: bool
    max_ttl_minutes: int
    banned_for_autonomous_rsi: bool = False


COLAB_SKUS: dict[str, ColabSkuSpec] = {
    "cpu-highram": ColabSkuSpec(
        sku="cpu-highram",
        display_name="Colab CPU High-RAM (8 vCPU, ~51 GiB)",
        cu_per_hr=0.26,
        is_gpu=False,
        is_accelerator=False,
        fp64_allowed=True,
        wan_download_allowed=True,
        max_ttl_minutes=MAX_CPU_TTL_MINUTES,
        banned_for_autonomous_rsi=False,
    ),
    "t4": ColabSkuSpec(
        sku="t4",
        display_name="Colab T4 16GB (FP64 banned)",
        cu_per_hr=1.96,
        is_gpu=True,
        is_accelerator=True,
        fp64_allowed=False,
        wan_download_allowed=False,
        max_ttl_minutes=MAX_GPU_TTL_MINUTES,
        banned_for_autonomous_rsi=True,
    ),
    "l4": ColabSkuSpec(
        sku="l4",
        display_name="Colab L4 24GB (int/FP32 discrete only; FP64 banned)",
        cu_per_hr=2.33,
        is_gpu=True,
        is_accelerator=True,
        fp64_allowed=False,
        wan_download_allowed=False,
        max_ttl_minutes=MAX_GPU_TTL_MINUTES,
        banned_for_autonomous_rsi=True,
    ),
    "tpu-v6e": ColabSkuSpec(
        sku="tpu-v6e",
        display_name="Colab TPU v6e-1 (software FP64 banned)",
        cu_per_hr=6.50,
        is_gpu=False,
        is_accelerator=True,
        fp64_allowed=False,
        wan_download_allowed=False,
        max_ttl_minutes=MAX_GPU_TTL_MINUTES,
        banned_for_autonomous_rsi=True,
    ),
    "g4": ColabSkuSpec(
        sku="g4",
        display_name="Colab G4 RTX PRO 6000 96GB (FP64 & autonomous RSI banned)",
        cu_per_hr=10.05,
        is_gpu=True,
        is_accelerator=True,
        fp64_allowed=False,
        wan_download_allowed=False,
        max_ttl_minutes=MAX_GPU_TTL_MINUTES,
        banned_for_autonomous_rsi=True,
    ),
    "a100": ColabSkuSpec(
        sku="a100",
        display_name="Colab A100 80GB (FP64 verified)",
        cu_per_hr=11.77,
        is_gpu=True,
        is_accelerator=True,
        fp64_allowed=True,
        wan_download_allowed=False,
        max_ttl_minutes=MAX_GPU_TTL_MINUTES,
        banned_for_autonomous_rsi=True,
    ),
    "h100": ColabSkuSpec(
        sku="h100",
        display_name="Colab H100 80GB (FP64 verified)",
        cu_per_hr=14.50,
        is_gpu=True,
        is_accelerator=True,
        fp64_allowed=True,
        wan_download_allowed=False,
        max_ttl_minutes=MAX_GPU_TTL_MINUTES,
        banned_for_autonomous_rsi=True,
    ),
}

FP64_ALLOWED_GPU_SKUS: frozenset[str] = frozenset({"a100", "h100"})
FP64_BANNED_SKUS: frozenset[str] = frozenset({"t4", "l4", "g4", "tpu-v6e"})


def normalize_sku(sku: str) -> str:
    return re.sub(r"[\s_]+", "-", sku.strip().lower())


def is_daytime_local_gpu_ban(local_hour: int) -> bool:
    """Return True during 07:00-01:00 local time when local RTX 5090 load MUST be 0%."""
    if not (0 <= local_hour <= 23):
        raise ValueError(f"local_hour must be in 0..23, got {local_hour!r}")
    return local_hour >= DAYTIME_LOCAL_GPU_BAN_START_HOUR or local_hour < DAYTIME_LOCAL_GPU_BAN_END_HOUR


def is_protected_sibling_session(session_name: str) -> bool:
    """Return True if `session_name` matches a protected sibling or non-expedition VM."""
    clean = session_name.strip().lower()
    if not clean:
        return True
    if clean in PROTECTED_SIBLING_SESSIONS:
        return True
    if any(clean.startswith(pref) for pref in PROTECTED_SIBLING_PREFIXES):
        return True
    if not any(clean.startswith(pref) for pref in ALLOWED_EXPEDITION_PREFIXES):
        return True
    return False


def validate_expedition_session_name(session_name: str) -> tuple[bool, str | None]:
    """Validate that a session name is strictly isolated under `exp-<lane>-*`."""
    if not isinstance(session_name, str) or not session_name.strip():
        return False, "session_name must be a non-empty string"
    clean = session_name.strip()
    if clean != session_name or clean != clean.lower():
        return False, f"session_name must be lowercase with no surrounding whitespace: {session_name!r}"
    if not SESSION_NAME_RE.match(clean):
        return False, f"session_name contains invalid characters or length: {session_name!r}"
    if clean in PROTECTED_SIBLING_SESSIONS or any(
        clean.startswith(pref) for pref in PROTECTED_SIBLING_PREFIXES
    ):
        return False, f"session_name collides with protected sibling session: {session_name!r}"
    if not any(clean.startswith(pref) for pref in ALLOWED_EXPEDITION_PREFIXES):
        return (
            False,
            f"session_name {session_name!r} MUST start with one of {ALLOWED_EXPEDITION_PREFIXES}",
        )
    return True, None


def assert_safe_to_stop_session(
    session_name: str,
    *,
    pre_existing_sessions: Iterable[str] = (),
    owned_sessions: Iterable[str] | None = None,
) -> None:
    """Fail-closed sibling-lock guard executed before ANY `cloud_stop_session` / `colab stop`."""
    clean = (session_name or "").strip().lower()
    if is_protected_sibling_session(clean):
        raise SiblingSessionProtectionError(
            f"Refusing to stop protected or non-expedition session {session_name!r}"
        )
    pre_set = {s.strip().lower() for s in pre_existing_sessions if isinstance(s, str) and s.strip()}
    if clean in pre_set:
        raise SiblingSessionProtectionError(
            f"Refusing to stop pre-existing sibling session {session_name!r} observed in cloud_status"
        )
    if owned_sessions is not None:
        owned_set = {s.strip().lower() for s in owned_sessions if isinstance(s, str) and s.strip()}
        if clean not in owned_set:
            raise SiblingSessionProtectionError(
                f"Refusing to stop session {session_name!r} not owned by this expedition runner"
            )


@dataclass(frozen=True)
class CloudStatusSnapshot:
    """Structured snapshot returned by `cloud_status` before launch or teardown."""

    active_sessions: tuple[str, ...]
    treasury_cu_balance: float
    # Machines that this computer has no name for: started elsewhere, or by a start that was cut off.
    unnamed_endpoints: tuple[str, ...] = ()
    observed_utc: str = field(
        default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    )


@dataclass(frozen=True)
class CampaignRunSpec:
    """Pre-flight specification for one Lane-B expedition Colab run."""

    campaign_id: str        # e.g. "W0", "C1", "C2", "C3a", "C3b", "C4", "C5", "B1"
    session_name: str       # e.g. "exp-c4-blackjax-nss-01"
    sku: str                # e.g. "cpu-highram", "l4", "a100", "h100"
    estimated_cu: float
    ttl_minutes: int
    requires_fp64: bool = False
    has_wan_download: bool = False
    jax_enable_x64: bool = True
    dtype: str = "float64"
    use_local_gpu: bool = False
    local_gpu_load_pct: float = 0.0
    local_hour: int | None = None
    utc_date: str | None = None
    enforce_ttl_within_run_cap: bool = False
    # The campaign's own cap, when it is lower than LANE_B_MAX_CU_PER_RUN.
    max_run_cu: float = LANE_B_MAX_CU_PER_RUN


@dataclass(frozen=True)
class PreflightVerdict:
    ok: bool
    violations: tuple[str, ...]
    sku: str
    cu_per_hr: float
    estimated_cu: float
    effective_ttl_minutes: int
    worst_case_ttl_cu: float
    projected_day_cu: float
    projected_program_cu: float
    projected_treasury_cu: float


@dataclass(frozen=True)
class SpendRecord:
    run_id: str
    utc_date: str
    timestamp_utc: str
    campaign_id: str
    session_name: str
    sku: str
    wall_s: float
    cu_spent: float
    status: str  # "completed" | "aborted_circuit_breaker" | "failed" | "stopped"
    notes: str = ""


class SpendLedger:
    """Append-only Lane-B CU spend ledger (per-day and Waves 0-3 program accounting)."""

    def __init__(
        self,
        path: Path | None = None,
        records: Iterable[SpendRecord] = (),
        *,
        also_counted: Iterable[SpendRecord] = (),
    ) -> None:
        self.path = path
        self._records: list[SpendRecord] = list(records)
        # Spend recorded in other files: counts towards the caps, is never written to this file.
        self._also_counted: tuple[SpendRecord, ...] = tuple(also_counted)
        if path is not None and path.is_file():
            self._records = self._read_records(path)

    @staticmethod
    def _read_records(path: Path) -> list[SpendRecord]:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("schema") != SCHEMA_LEDGER:
            raise ValueError(f"Unexpected spend ledger schema: {doc.get('schema')!r}")
        raw_recs = doc.get("records", [])
        if not isinstance(raw_recs, list):
            raise ValueError("Spend ledger 'records' must be a list")
        return [
            SpendRecord(
                run_id=str(r["run_id"]),
                utc_date=str(r["utc_date"]),
                timestamp_utc=str(r["timestamp_utc"]),
                campaign_id=str(r["campaign_id"]),
                session_name=str(r["session_name"]),
                sku=str(r["sku"]),
                wall_s=float(r["wall_s"]),
                cu_spent=float(r["cu_spent"]),
                status=str(r["status"]),
                notes=str(r.get("notes", "")),
            )
            for r in raw_recs
        ]

    @property
    def records(self) -> tuple[SpendRecord, ...]:
        return tuple(self._records)

    def _counted(self) -> list[SpendRecord]:
        return [*self._also_counted, *self._records]

    def program_cu_spent(self) -> float:
        return round(sum(r.cu_spent for r in self._counted()), 6)

    def day_cu_spent(self, utc_date: str | None = None) -> float:
        target_day = utc_date or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        return round(sum(r.cu_spent for r in self._counted() if r.utc_date == target_day), 6)

    def append(self, record: SpendRecord) -> None:
        if not math.isfinite(record.cu_spent) or record.cu_spent < 0.0:
            raise ValueError(f"SpendRecord.cu_spent must be finite and >= 0, got {record.cu_spent!r}")
        if not math.isfinite(record.wall_s) or record.wall_s < 0.0:
            raise ValueError(f"SpendRecord.wall_s must be finite and >= 0, got {record.wall_s!r}")
        serialized_rec = json.dumps(dataclasses.asdict(record), sort_keys=True)
        assert_zero_pii(serialized_rec, context="lane_b_spend_record")
        if self.path is not None and self.path.is_file():
            # Another campaign may have written to the shared file since it was read.
            self._records = merge_ledger_rows(self._records, self._read_records(self.path))
        self._records.append(record)
        if self.path is not None:
            self.save()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_LEDGER,
            "append_only": True,
            "program_cu_cap": LANE_B_MAX_CU_PROGRAM,
            "daily_cu_cap": LANE_B_MAX_CU_PER_DAY,
            "per_run_cu_cap": LANE_B_MAX_CU_PER_RUN,
            "reserve_floor_cu": TREASURY_HARD_RESERVE_FLOOR_CU,
            "program_cu_spent": self.program_cu_spent(),
            "record_count": len(self._records),
            "records": [dataclasses.asdict(r) for r in self._records],
        }

    def save(self) -> None:
        if self.path is None:
            return
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        assert_zero_pii(payload, context="lane_b_spend_ledger")
        # Never truncate an existing ledger on disk
        if self.path.is_file():
            prev = json.loads(self.path.read_text(encoding="utf-8"))
            prev_n = len(prev.get("records", [])) if isinstance(prev.get("records"), list) else 0
            if len(self._records) < prev_n:
                raise LaneBError(
                    f"Append-only ledger violation: attempted to shrink {prev_n} -> {len(self._records)}"
                )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(payload, encoding="utf-8", newline="\n")


def open_lane_b_ledger(path: Path = DEFAULT_LEDGER_PATH) -> SpendLedger:
    """Open the shared spend ledger, counting what earlier runs wrote to the per-wave files."""
    others = [
        p
        for p in (DEFAULT_LEDGER_PATH, *LEGACY_LEDGER_PATHS)
        if p.is_file() and p.resolve() != path.resolve()
    ]
    return SpendLedger(path, also_counted=[r for p in others for r in SpendLedger(p).records])


def evaluate_preflight(
    spec: CampaignRunSpec,
    *,
    status: CloudStatusSnapshot,
    ledger: SpendLedger,
) -> PreflightVerdict:
    """Fail-closed pre-flight check of EVERY Lane-B circuit-breaker & routing rule."""
    violations: list[str] = []

    # 1. Session isolation & sibling collision check
    ok_name, name_err = validate_expedition_session_name(spec.session_name)
    if not ok_name and name_err:
        violations.append(f"session_name: {name_err}")
    active_lower = {s.strip().lower() for s in status.active_sessions if s.strip()}
    if spec.session_name.strip().lower() in active_lower:
        violations.append(
            f"sibling_collision: session {spec.session_name!r} already active in cloud_status"
        )

    # 2. Local workstation GPU daytime ban (07:00-01:00 -> strictly 0% local RTX 5090 load)
    hour = (
        spec.local_hour
        if spec.local_hour is not None
        else dt.datetime.now().hour
    )
    if not (0 <= hour <= 23):
        violations.append(f"invalid_local_hour: {hour!r}")
    elif is_daytime_local_gpu_ban(hour):
        if spec.use_local_gpu:
            violations.append(
                f"daytime_local_gpu_ban: local RTX 5090 forbidden during 07:00-01:00 (hour={hour:02d})"
            )
        if not math.isfinite(spec.local_gpu_load_pct) or spec.local_gpu_load_pct > 0.0:
            violations.append(
                f"daytime_local_gpu_load_nonzero: local_gpu_load_pct={spec.local_gpu_load_pct!r} "
                f"must be 0.0 during 07:00-01:00 (hour={hour:02d})"
            )

    # 3. SKU validity & hardware routing locks
    sku_key = normalize_sku(spec.sku)
    sku_spec = COLAB_SKUS.get(sku_key)
    if sku_spec is None:
        violations.append(f"unknown_sku: {spec.sku!r} (allowed: {sorted(COLAB_SKUS)})")
        return PreflightVerdict(
            ok=False,
            violations=tuple(violations),
            sku=sku_key,
            cu_per_hr=0.0,
            estimated_cu=float(spec.estimated_cu) if math.isfinite(spec.estimated_cu) else 0.0,
            effective_ttl_minutes=0,
            worst_case_ttl_cu=0.0,
            projected_day_cu=ledger.day_cu_spent(spec.utc_date),
            projected_program_cu=ledger.program_cu_spent(),
            projected_treasury_cu=status.treasury_cu_balance,
        )

    if spec.has_wan_download and not sku_spec.wan_download_allowed:
        violations.append(
            f"wan_download_gpu_ban: raw WAN downloads require cpu-highram (0 GPUs), got sku={sku_key!r}"
        )

    if spec.requires_fp64:
        if sku_spec.is_accelerator and not sku_spec.fp64_allowed:
            violations.append(
                f"fp64_sku_misroute: sku={sku_key!r} banned for FP64; use a100 (11.77 CU/hr) or h100 (14.50 CU/hr)"
            )
        if not spec.jax_enable_x64:
            violations.append("fp64_env_violation: JAX_ENABLE_X64=1 required when requires_fp64=True")
        if spec.dtype.strip().lower() != "float64":
            violations.append(
                f"fp64_dtype_violation: dtype={spec.dtype!r} must be 'float64' when requires_fp64=True"
            )

    # 4. TTL watchdog lease ceiling (`<= 90 min` GPU/accelerator, `<= 120 min` CPU)
    if not isinstance(spec.ttl_minutes, int) or isinstance(spec.ttl_minutes, bool) or spec.ttl_minutes < 1:
        violations.append(f"invalid_ttl_minutes: must be positive int, got {spec.ttl_minutes!r}")
    elif spec.ttl_minutes > sku_spec.max_ttl_minutes:
        kind_lbl = "GPU/accelerator" if sku_spec.is_accelerator else "CPU"
        violations.append(
            f"ttl_exceeds_lease_cap: ttl_minutes={spec.ttl_minutes} exceeds {kind_lbl} cap "
            f"{sku_spec.max_ttl_minutes} min"
        )

    # 5. Numeric sanity & CU circuit-breakers
    est_cu = float(spec.estimated_cu)
    treasury = float(status.treasury_cu_balance)
    if not math.isfinite(est_cu) or est_cu < 0.0:
        violations.append(f"invalid_estimated_cu: {spec.estimated_cu!r}")
        est_cu = 0.0
    if not math.isfinite(treasury) or treasury < 0.0:
        violations.append(f"invalid_treasury_cu_balance: {status.treasury_cu_balance!r}")
        treasury = 0.0

    day_before = ledger.day_cu_spent(spec.utc_date)
    prog_before = ledger.program_cu_spent()
    proj_day = round(day_before + est_cu, 6)
    proj_prog = round(prog_before + est_cu, 6)
    proj_treasury = round(treasury - est_cu, 6)

    run_cap = min(LANE_B_MAX_CU_PER_RUN, float(spec.max_run_cu))
    if not math.isfinite(run_cap) or run_cap <= 0.0:
        violations.append(f"invalid_max_run_cu: {spec.max_run_cu!r}")
        run_cap = 0.0
    if est_cu > run_cap:
        violations.append(
            f"per_run_cu_cap_exceeded: estimated_cu={est_cu:.3f} > {run_cap:.2f} CU/run"
        )
    if proj_day > LANE_B_MAX_CU_PER_DAY:
        violations.append(
            f"daily_cu_cap_exceeded: projected_day_cu={proj_day:.3f} > {LANE_B_MAX_CU_PER_DAY:.1f} CU/day "
            f"(already_spent={day_before:.3f})"
        )
    if proj_prog > LANE_B_MAX_CU_PROGRAM:
        violations.append(
            f"program_cu_cap_exceeded: projected_program_cu={proj_prog:.3f} > {LANE_B_MAX_CU_PROGRAM:.1f} CU "
            f"(already_spent={prog_before:.3f})"
        )
    if treasury < TREASURY_HARD_RESERVE_FLOOR_CU or proj_treasury < TREASURY_HARD_RESERVE_FLOOR_CU:
        violations.append(
            f"treasury_reserve_floor_breached: projected_treasury={proj_treasury:.2f} CU "
            f"< {TREASURY_HARD_RESERVE_FLOOR_CU:.2f} CU floor (current={treasury:.2f})"
        )

    # Compute effective watchdog TTL clamped to both lease ceiling and remaining CU run/day/program headroom
    remaining_cu = max(
        0.0,
        min(
            run_cap,
            LANE_B_MAX_CU_PER_DAY - day_before,
            LANE_B_MAX_CU_PROGRAM - prog_before,
            treasury - TREASURY_HARD_RESERVE_FLOOR_CU,
        ),
    )
    max_cu_minutes = int(math.floor((remaining_cu / sku_spec.cu_per_hr) * 60.0))
    clamped_ttl = min(
        max(1, spec.ttl_minutes if isinstance(spec.ttl_minutes, int) else 1),
        sku_spec.max_ttl_minutes,
        max(1, max_cu_minutes),
    )
    worst_case_ttl_cu = round((clamped_ttl / 60.0) * sku_spec.cu_per_hr, 4)

    if spec.enforce_ttl_within_run_cap and isinstance(spec.ttl_minutes, int):
        raw_ttl_cu = (spec.ttl_minutes / 60.0) * sku_spec.cu_per_hr
        if raw_ttl_cu > run_cap:
            violations.append(
                f"ttl_worst_case_exceeds_run_cap: {spec.ttl_minutes}m on {sku_key} = "
                f"{raw_ttl_cu:.2f} CU > {run_cap:.2f} CU/run"
            )

    return PreflightVerdict(
        ok=len(violations) == 0,
        violations=tuple(violations),
        sku=sku_key,
        cu_per_hr=sku_spec.cu_per_hr,
        estimated_cu=round(est_cu, 6),
        effective_ttl_minutes=clamped_ttl,
        worst_case_ttl_cu=worst_case_ttl_cu,
        projected_day_cu=proj_day,
        projected_program_cu=proj_prog,
        projected_treasury_cu=proj_treasury,
    )


@dataclass(frozen=True)
class RuntimeBreakerVerdict:
    ok: bool
    action: str  # "CONTINUE" | "ABORT_AND_STOP_SESSION"
    tripped_breakers: tuple[str, ...]
    run_cu_spent: float
    day_cu_total: float
    program_cu_total: float
    treasury_remaining_cu: float


def check_runtime_budget(
    *,
    sku: str,
    elapsed_s: float,
    ledger: SpendLedger,
    treasury_start_cu: float,
    reported_cu_spent: float | None = None,
    utc_date: str | None = None,
    local_hour: int | None = None,
    local_gpu_load_pct: float = 0.0,
    max_run_cu: float = LANE_B_MAX_CU_PER_RUN,
) -> RuntimeBreakerVerdict:
    """Evaluate runtime heartbeat against all hard Lane-B CU & daytime GPU breakers."""
    sku_key = normalize_sku(sku)
    if sku_key not in COLAB_SKUS:
        raise ValueError(f"Unknown SKU {sku!r}")
    if not math.isfinite(elapsed_s) or elapsed_s < 0.0:
        raise ValueError(f"elapsed_s must be finite and >= 0, got {elapsed_s!r}")

    sku_spec = COLAB_SKUS[sku_key]
    wall_cu = (elapsed_s / 3600.0) * sku_spec.cu_per_hr
    run_cu = wall_cu
    if reported_cu_spent is not None:
        if not math.isfinite(reported_cu_spent) or reported_cu_spent < 0.0:
            raise ValueError(f"reported_cu_spent must be finite and >= 0, got {reported_cu_spent!r}")
        run_cu = max(wall_cu, float(reported_cu_spent))

    day_total = round(ledger.day_cu_spent(utc_date) + run_cu, 6)
    prog_total = round(ledger.program_cu_spent() + run_cu, 6)

    tripped: list[str] = []
    if not isinstance(treasury_start_cu, (int, float)) or isinstance(treasury_start_cu, bool) or not math.isfinite(treasury_start_cu) or treasury_start_cu < 0.0:
        tripped.append(f"invalid_treasury_start_cu:{treasury_start_cu!r}")
        treasury_rem = 0.0
    else:
        treasury_rem = round(float(treasury_start_cu) - run_cu, 6)
        if treasury_rem < TREASURY_HARD_RESERVE_FLOOR_CU:
            tripped.append(
                f"treasury_reserve_floor:{treasury_rem:.2f}<{TREASURY_HARD_RESERVE_FLOOR_CU:.2f}"
            )

    run_cap = min(LANE_B_MAX_CU_PER_RUN, max_run_cu)
    if run_cu > run_cap:
        tripped.append(f"per_run_cu_abort:{run_cu:.3f}>{run_cap:.2f}")
    if day_total > LANE_B_MAX_CU_PER_DAY:
        tripped.append(f"daily_cu_breaker:{day_total:.3f}>{LANE_B_MAX_CU_PER_DAY:.1f}")
    if prog_total > LANE_B_MAX_CU_PROGRAM:
        tripped.append(f"program_cu_breaker:{prog_total:.3f}>{LANE_B_MAX_CU_PROGRAM:.1f}")

    hour = local_hour if local_hour is not None else dt.datetime.now().hour
    if not isinstance(hour, int) or isinstance(hour, bool) or not (0 <= hour <= 23):
        tripped.append(f"invalid_local_hour:{hour!r}")
    elif not isinstance(local_gpu_load_pct, (int, float)) or isinstance(local_gpu_load_pct, bool) or not math.isfinite(local_gpu_load_pct) or local_gpu_load_pct < 0.0:
        tripped.append(f"invalid_local_gpu_load_pct:{local_gpu_load_pct!r}")
    elif is_daytime_local_gpu_ban(hour) and local_gpu_load_pct > 0.0:
        tripped.append(f"daytime_local_gpu_load:{local_gpu_load_pct:.1f}%@h{hour:02d}")

    return RuntimeBreakerVerdict(
        ok=len(tripped) == 0,
        action="CONTINUE" if not tripped else "ABORT_AND_STOP_SESSION",
        tripped_breakers=tuple(tripped),
        run_cu_spent=round(run_cu, 6),
        day_cu_total=day_total,
        program_cu_total=prog_total,
        treasury_remaining_cu=treasury_rem,
    )


# ---------------------------------------------------------------------------
# Layer-1 In-VM Detached Boot-Time TTL Self-Kill Watchdog Daemon
# ---------------------------------------------------------------------------
def render_in_vm_ttl_watchdog_script(
    *,
    session_name: str,
    sku: str,
    ttl_minutes: int,
    requires_fp64: bool = False,
    poll_interval_s: int = 30,
    campaign_pid_file: str | None = None,
) -> str:
    """Generate a detached boot-time POSIX bash TTL dead-man self-kill daemon script.

    Enforces `<= 90 min` for GPU/accelerator SKUs and `<= 120 min` for CPU SKUs.
    Even if the caller laptop loses Wi-Fi, sleeps, or crashes before `finally:` runs,
    this detached daemon kills the campaign process group and invokes
    `google.colab.runtime.unassign()` + `kill -TERM 1` at TTL expiry.
    """
    ok_name, err = validate_expedition_session_name(session_name)
    if not ok_name:
        raise ValueError(f"Invalid expedition session name for watchdog: {err}")
    sku_key = normalize_sku(sku)
    if sku_key not in COLAB_SKUS:
        raise ValueError(f"Unknown SKU for watchdog: {sku!r}")
    sku_spec = COLAB_SKUS[sku_key]
    if not isinstance(ttl_minutes, int) or isinstance(ttl_minutes, bool) or ttl_minutes < 1:
        raise ValueError(f"ttl_minutes must be positive int, got {ttl_minutes!r}")
    if ttl_minutes > sku_spec.max_ttl_minutes:
        raise ValueError(
            f"ttl_minutes={ttl_minutes} exceeds {sku_key} lease cap ({sku_spec.max_ttl_minutes} min)"
        )
    if poll_interval_s < 5 or poll_interval_s > 300:
        raise ValueError(f"poll_interval_s must be in 5..300, got {poll_interval_s!r}")

    ttl_seconds = ttl_minutes * 60
    safe_tag = re.sub(r"[^a-z0-9-]", "", session_name)
    daemon_script = f"/tmp/exp-ttl-watchdog-{safe_tag}.sh"
    pid_file = f"/tmp/exp-ttl-watchdog-{safe_tag}.pid"
    log_file = f"/tmp/exp-ttl-watchdog-{safe_tag}.log"
    sentinel_file = f"/tmp/exp-ttl-watchdog-{safe_tag}.expired"
    disarm_file = f"/tmp/exp-ttl-watchdog-{safe_tag}.disarm"
    job_pid_file = campaign_pid_file or f"/tmp/exp-job-{safe_tag}.pid"
    if not job_pid_file.startswith("/tmp/") or ".." in job_pid_file:
        raise ValueError(f"campaign_pid_file must stay strictly under /tmp/: {job_pid_file!r}")

    fp64_export = "export JAX_ENABLE_X64=1\nexport PHYSPROOF_FP64_STRICT=1\n" if requires_fp64 else ""

    script = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"# Lane-B Detached In-VM TTL Dead-Man Self-Kill Watchdog ({sku_key}, lease={ttl_minutes}m)\n"
        f"{fp64_export}"
        f"SESSION_NAME={shlex.quote(safe_tag)}\n"
        f"DAEMON_SCRIPT={shlex.quote(daemon_script)}\n"
        f"PID_FILE={shlex.quote(pid_file)}\n"
        f"LOG_FILE={shlex.quote(log_file)}\n"
        f"SENTINEL_FILE={shlex.quote(sentinel_file)}\n"
        f"DISARM_FILE={shlex.quote(disarm_file)}\n"
        f"JOB_PID_FILE={shlex.quote(job_pid_file)}\n"
        "rm -f \"$DISARM_FILE\" \"$SENTINEL_FILE\"\n"
        "cat > \"$DAEMON_SCRIPT\" <<'WATCHDOG_EOF'\n"
        "#!/usr/bin/env bash\n"
        "set -uo pipefail\n"
        f"SESSION_NAME={shlex.quote(safe_tag)}\n"
        f"SKU={shlex.quote(sku_key)}\n"
        f"TTL_SECONDS={ttl_seconds}\n"
        f"POLL_SECONDS={poll_interval_s}\n"
        f"LOG_FILE={shlex.quote(log_file)}\n"
        f"SENTINEL_FILE={shlex.quote(sentinel_file)}\n"
        f"DISARM_FILE={shlex.quote(disarm_file)}\n"
        f"JOB_PID_FILE={shlex.quote(job_pid_file)}\n"
        "START_EPOCH=$(date +%s)\n"
        "echo \"[ttl-watchdog] armed session=${SESSION_NAME} sku=${SKU} ttl_s=${TTL_SECONDS} start=${START_EPOCH}\" >> \"$LOG_FILE\"\n"
        "while true; do\n"
        "  if [ -f \"$DISARM_FILE\" ]; then\n"
        "    echo \"[ttl-watchdog] disarmed cleanly session=${SESSION_NAME} at $(date -u +%Y-%m-%dT%H:%M:%SZ)\" >> \"$LOG_FILE\"\n"
        "    exit 0\n"
        "  fi\n"
        "  NOW_EPOCH=$(date +%s)\n"
        "  ELAPSED=$(( NOW_EPOCH - START_EPOCH ))\n"
        "  if [ \"$ELAPSED\" -ge \"$TTL_SECONDS\" ]; then\n"
        "    echo \"EXPIRED session=${SESSION_NAME} sku=${SKU} elapsed_s=${ELAPSED} utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)\" > \"$SENTINEL_FILE\"\n"
        "    echo \"[ttl-watchdog] TTL EXPIRED (${ELAPSED}s >= ${TTL_SECONDS}s) — executing self-kill!\" >> \"$LOG_FILE\"\n"
        "    if [ -f \"$JOB_PID_FILE\" ]; then\n"
        "      JPID=$(cat \"$JOB_PID_FILE\" 2>/dev/null || true)\n"
        "      if [ -n \"$JPID\" ]; then\n"
        "        kill -TERM -- \"-${JPID}\" 2>/dev/null || kill -TERM \"$JPID\" 2>/dev/null || true\n"
        "        sleep 3\n"
        "        kill -KILL -- \"-${JPID}\" 2>/dev/null || kill -KILL \"$JPID\" 2>/dev/null || true\n"
        "      fi\n"
        "    fi\n"
        "    python3 -c 'from google.colab import runtime; runtime.unassign()' >> \"$LOG_FILE\" 2>&1 || true\n"
        "    sleep 2\n"
        "    kill -TERM 1 2>/dev/null || true\n"
        "    sleep 2\n"
        "    kill -KILL 1 2>/dev/null || true\n"
        "    exit 0\n"
        "  fi\n"
        "  REMAINING=$(( TTL_SECONDS - ELAPSED ))\n"
        "  STEP=$POLL_SECONDS\n"
        "  if [ \"$REMAINING\" -lt \"$STEP\" ]; then STEP=$REMAINING; fi\n"
        "  if [ \"$STEP\" -lt 1 ]; then STEP=1; fi\n"
        "  sleep \"$STEP\"\n"
        "done\n"
        "WATCHDOG_EOF\n"
        "chmod +x \"$DAEMON_SCRIPT\"\n"
        "nohup setsid bash \"$DAEMON_SCRIPT\" </dev/null >> \"$LOG_FILE\" 2>&1 &\n"
        "WD_PID=$!\n"
        "echo \"$WD_PID\" > \"$PID_FILE\"\n"
        "echo \"WATCHDOG_ARMED pid=${WD_PID} session=${SESSION_NAME} ttl_minutes="
        f"{ttl_minutes}\"\n"
    )
    assert_zero_pii(script, context="in_vm_ttl_watchdog_script")
    return script


def render_watchdog_disarm_script(session_name: str) -> str:
    """Return the POSIX command that disarms an armed in-VM TTL watchdog.

    For use by hand only. The runner never disarms: if its stop fails, the watchdog is what still
    ends the machine.
    """
    ok_name, err = validate_expedition_session_name(session_name)
    if not ok_name:
        raise ValueError(f"Invalid expedition session name for disarm: {err}")
    safe_tag = re.sub(r"[^a-z0-9-]", "", session_name)
    disarm_file = f"/tmp/exp-ttl-watchdog-{safe_tag}.disarm"
    return f"touch {shlex.quote(disarm_file)}"


# ---------------------------------------------------------------------------
# Backend Protocol & Sibling-Lock-Aware Runner with Dual-Layer Teardown
# ---------------------------------------------------------------------------
class ColabBackend(Protocol):
    def cloud_status(self) -> CloudStatusSnapshot: ...
    def start_session(self, session_name: str, sku: str) -> None: ...
    def exec_script(self, session_name: str, script: str) -> tuple[int, str]: ...
    def stop_session(self, session_name: str) -> None: ...
    def emit_event(self, event_type: str, payload: dict[str, Any]) -> None: ...


def build_cloud_event(
    event_type: str,
    *,
    campaign_id: str,
    session_name: str,
    sku: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a zero-PII `cloud_emit_event` telemetry payload."""
    ev = {
        "schema": SCHEMA_EVENT,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "event_type": event_type,
        "campaign_id": campaign_id,
        "session_name": session_name,
        "sku": normalize_sku(sku),
        "details": details or {},
    }
    serialized = json.dumps(ev, sort_keys=True)
    pii = find_pii_or_local_paths(serialized)
    if pii:
        raise ValueError(f"Zero-PII check failed on cloud event: {pii[:5]}")
    return ev


_COLAB_SESSION_LINE_RE = re.compile(r"^\s*\[([^\]]+)\]\s+")
_COLAB_BALANCE_RE = re.compile(r"Current\s+balance:\s*([0-9]+(?:\.[0-9]+)?)\s+compute\s+units", re.IGNORECASE)

_COLAB_START_FLAGS_BY_SKU: dict[str, tuple[str, ...]] = {
    "cpu-highram": ("--high-mem",),
    "t4": ("--gpu", "T4", "--high-mem"),
    "l4": ("--gpu", "L4"),
    "g4": ("--gpu", "G4"),
    "a100": ("--gpu", "A100", "--high-mem"),
    "h100": ("--gpu", "H100", "--high-mem"),
    "tpu-v6e": ("--tpu", "V6E1"),
}


def parse_colab_sessions_output(stdout: str) -> tuple[str, ...]:
    """Parse `colab sessions` output lines (`[<name>] <endpoint> | Hardware: ...`)."""
    names: set[str] = set()
    for line in stdout.splitlines():
        m = _COLAB_SESSION_LINE_RE.match(line)
        if m:
            sess = m.group(1).strip()
            if sess:
                names.add(sess)
    return tuple(sorted(names))


def parse_colab_usage_output(stdout: str) -> float:
    """Parse live treasury balance from `colab usage` (`Current balance: <float> compute units`)."""
    m = _COLAB_BALANCE_RE.search(stdout)
    if not m:
        raise LaneBError("Failed to parse live compute-unit balance from `colab usage` output")
    val = float(m.group(1))
    if not math.isfinite(val) or val < 0.0:
        raise LaneBError(f"Invalid non-finite compute-unit balance parsed from `colab usage`: {val!r}")
    return val


def build_colab_start_args(session_name: str, sku: str) -> list[str]:
    """Build exact `colab start` CLI flags matching the live `colab` binary."""
    ok_name, err = validate_expedition_session_name(session_name)
    if not ok_name:
        raise SiblingSessionProtectionError(f"Refusing to start invalid session: {err}")
    sku_key = normalize_sku(sku)
    flags = _COLAB_START_FLAGS_BY_SKU.get(sku_key)
    if flags is None:
        raise ValueError(f"Unsupported Colab SKU {sku!r}; expected one of {sorted(_COLAB_START_FLAGS_BY_SKU)}")
    return ["start", "-s", session_name, *flags]


def wrap_bash_for_colab_exec(bash_script: str) -> str:
    """Wrap a POSIX bash script inside Python for `colab exec` (which executes IPython/Python)."""
    b64 = base64.b64encode(bash_script.encode("utf-8")).decode("ascii")
    return (
        "import base64, subprocess, sys\n"
        f"_raw = base64.b64decode({b64!r})\n"
        "_proc = subprocess.run(['bash', '-s'], input=_raw, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)\n"
        "sys.stdout.write(_proc.stdout.decode('utf-8', errors='replace'))\n"
        "sys.stdout.flush()\n"
        "if _proc.returncode != 0:\n"
        "    raise RuntimeError(f'bash_exit={_proc.returncode}')\n"
    )


class CliColabBackend:
    """Subprocess wrapper around the live `colab` CLI (`sessions`, `usage`, `start`, `exec`, `stop`).

    Never logs tokens or local paths. Optional `event_sink` receives every
    `cloud_emit_event` dictionary (e.g. wired to `campaigns.quest_publisher`).
    """

    def __init__(
        self,
        *,
        colab_bin: str = "colab",
        slot: str | None = None,
        event_sink: Callable[[dict[str, Any]], None] | None = None,
        timeout_s: int = 120,
        runner_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self.colab_bin = colab_bin
        self.slot = slot.strip().lower() if slot else None
        if self.slot is not None and self.slot not in {"u1", "u2", "u3", "auto"}:
            raise ValueError(f"Unsupported Tri-Ultra Colab slot {slot!r}; expected u1|u2|u3|auto")
        self.event_sink = event_sink
        self.timeout_s = timeout_s
        self._runner_fn = runner_fn
        self._session_endpoints: dict[str, str] = {}

    def _run(
        self,
        args: list[str],
        *,
        stdin_text: str | None = None,
        timeout_s: int | None = None,
    ) -> subprocess.CompletedProcess[str]:
        slot_prefix = ["--slot", self.slot] if self.slot else []
        cmd = (
            [sys.executable, self.colab_bin, *slot_prefix, *args]
            if self.colab_bin.endswith(".py")
            else [self.colab_bin, *slot_prefix, *args]
        )
        return self._runner_fn(
            cmd,
            input=stdin_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s or self.timeout_s,
            check=False,
        )

    def cloud_status(self) -> CloudStatusSnapshot:
        sess_proc = self._run(["sessions"], timeout_s=LIST_TIMEOUT_S)
        if sess_proc.returncode != 0:
            raise LaneBError(f"colab sessions failed (rc={sess_proc.returncode})")
        listing = parse_sessions_listing(sess_proc.stdout)
        usage_proc = self._run(["usage"], timeout_s=LIST_TIMEOUT_S)
        if usage_proc.returncode != 0:
            raise LaneBError(f"colab usage failed (rc={usage_proc.returncode})")
        return CloudStatusSnapshot(
            active_sessions=parse_colab_sessions_output(sess_proc.stdout),
            treasury_cu_balance=parse_colab_usage_output(usage_proc.stdout),
            unnamed_endpoints=tuple(sorted(listing.unnamed)) if listing else (),
        )

    def start_session(self, session_name: str, sku: str) -> None:
        args = build_colab_start_args(session_name, sku)
        timeout_s = max(self.timeout_s, START_TIMEOUT_S)
        proc = self._run(args, timeout_s=timeout_s)
        if proc.returncode != 0 and "--high-mem" in args and normalize_sku(sku) in FP64_ALLOWED_GPU_SKUS:
            # Some Colab GPU backends reject --high-mem when standard high-VRAM shape is default
            fallback_args = [a for a in args if a != "--high-mem"]
            proc = self._run(fallback_args, timeout_s=timeout_s)
        if proc.returncode != 0:
            detail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-400:]
            raise LaneBError(
                f"colab start failed for {session_name} sku={sku} (rc={proc.returncode}): {detail}"
            )
        if self._runner_fn is subprocess.run:
            # Record created endpoint ID so stop_session can still terminate it if exec prunes local name
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            m_ep = re.search(r"\b(m-[a-z0-9-]+)\b", combined)
            if m_ep:
                self._session_endpoints[session_name] = m_ep.group(1)
            else:
                sess_p = self._run(["sessions"], timeout_s=LIST_TIMEOUT_S)
                if sess_p.returncode == 0:
                    for ln in (sess_p.stdout or "").splitlines():
                        if ln.strip().startswith(f"[{session_name}]"):
                            m2 = re.search(r"\b(m-[a-z0-9-]+)\b", ln)
                            if m2:
                                self._session_endpoints[session_name] = m2.group(1)
                                break
            # Wait briefly for fresh Colab kernel websocket readiness
            time.sleep(3.0)

    def exec_script(self, session_name: str, script: str) -> tuple[int, str]:
        ok_name, err = validate_expedition_session_name(session_name)
        if not ok_name:
            raise SiblingSessionProtectionError(f"Refusing to exec on invalid session: {err}")
        py_code = wrap_bash_for_colab_exec(script)
        proc = self._run(
            ["exec", "-s", session_name, "--timeout", str(self.timeout_s)],
            stdin_text=py_code,
        )
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")

    def upload_file(self, session_name: str, local_path: str | Path, remote_path: str) -> None:
        ok_name, err = validate_expedition_session_name(session_name)
        if not ok_name:
            raise SiblingSessionProtectionError(f"Refusing to upload to invalid session: {err}")
        proc = self._run(["upload", "-s", session_name, str(local_path), remote_path])
        if proc.returncode != 0:
            detail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-300:]
            raise LaneBError(
                f"colab upload failed for {session_name} -> {remote_path} (rc={proc.returncode}): {detail}"
            )

    def download_file(self, session_name: str, remote_path: str, local_path: str | Path) -> None:
        ok_name, err = validate_expedition_session_name(session_name)
        if not ok_name:
            raise SiblingSessionProtectionError(f"Refusing to download from invalid session: {err}")
        proc = self._run(["download", "-s", session_name, remote_path, str(local_path)])
        if proc.returncode != 0:
            detail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-300:]
            raise LaneBError(
                f"colab download failed for {session_name}:{remote_path} (rc={proc.returncode}): {detail}"
            )

    def stop_session(self, session_name: str) -> None:
        # Defense-in-depth sibling check even inside backend
        if is_protected_sibling_session(session_name):
            raise SiblingSessionProtectionError(
                f"Backend refused to stop protected sibling session {session_name!r}"
            )
        proc = self._run(["stop", "-s", session_name], timeout_s=STOP_TIMEOUT_S)
        ep = self._session_endpoints.get(session_name)
        if proc.returncode != 0 and ep:
            proc = self._run(["stop", "-s", ep], timeout_s=STOP_TIMEOUT_S)
        if proc.returncode != 0:
            detail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-300:]
            raise LaneBError(f"colab stop failed for {session_name} (rc={proc.returncode}): {detail}")

    def emit_event(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.event_sink is not None:
            self.event_sink({"event_type": event_type, **payload})


class LaneBCampaignRunner:
    """Orchestrates a Lane-B Colab run with circuit-breakers, TTL watchdog & sibling-safe teardown."""

    def __init__(
        self,
        *,
        backend: ColabBackend,
        ledger: SpendLedger,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.backend = backend
        self.ledger = ledger
        self._clock = clock
        self._owned_sessions: set[str] = set()
        self._pre_existing_sessions: set[str] = set()
        self._maybe_running: list[str] = []
        self.cu_spent = 0.0  # by all runs of this runner

    @property
    def owned_sessions(self) -> frozenset[str]:
        return frozenset(self._owned_sessions)

    def safe_stop_session(
        self,
        session_name: str,
        *,
        pre_existing_sessions: Iterable[str] | None = None,
    ) -> None:
        """Sibling-lock-aware caller teardown wrapper (`cloud_stop_session`)."""
        pre_set = (
            set(pre_existing_sessions)
            if pre_existing_sessions is not None
            else set(self._pre_existing_sessions)
        )
        assert_safe_to_stop_session(
            session_name,
            pre_existing_sessions=pre_set,
            owned_sessions=self._owned_sessions,
        )
        self.backend.stop_session(session_name)
        self._owned_sessions.discard(session_name.strip().lower())

    def raise_if_machine_may_be_running(self) -> None:
        """Raise if a stop could not be confirmed, so that the program ends with an error."""
        if self._maybe_running:
            raise MachineMayBeRunningError("; ".join(self._maybe_running))

    def _stop_and_confirm(
        self, session_name: str, before: CloudStatusSnapshot, *, start_unclear: bool
    ) -> str:
        """Stop the owned session. Returns "" if it is certainly gone, else what is known."""
        key = session_name.strip().lower()
        problem = ""
        for _ in range(STOP_ATTEMPTS):
            self._owned_sessions.add(key)
            try:
                self.safe_stop_session(session_name, pre_existing_sessions=before.active_sessions)
                if not start_unclear:
                    return ""
                problem = "stop reported success after an unclear start"
            except Exception as exc:
                # The text may hold local paths, which the ledger refuses, so only the type is kept.
                print(f"Stopping {session_name} failed: {exc}", file=sys.stderr, flush=True)
                problem = f"stop failed ({type(exc).__name__})"
            try:
                now = self.backend.cloud_status()
            except Exception as exc:
                problem += f"; listing failed ({type(exc).__name__})"
                continue
            if key in {s.strip().lower() for s in now.active_sessions}:
                problem += "; still listed"
                continue
            strangers = sorted(set(now.unnamed_endpoints) - set(before.unnamed_endpoints))
            if strangers:
                return f"new machine without a name: {', '.join(strangers)}"
            self._owned_sessions.discard(key)
            return ""
        return problem

    def run_campaign(
        self,
        spec: CampaignRunSpec,
        *,
        payload_fn: Callable[[str, Callable[[float | None], RuntimeBreakerVerdict]], dict[str, Any]],
    ) -> dict[str, Any]:
        """Execute a Lane-B campaign under full pre-flight, watchdog, runtime & `finally:` guards."""
        # 1. Inspect active sessions & live treasury via cloud_status BEFORE touching anything
        status = self.backend.cloud_status()
        pre_existing = tuple(status.active_sessions)
        self._pre_existing_sessions.update(s.strip().lower() for s in pre_existing)

        # 2. Pre-flight circuit-breaker validation
        verdict = evaluate_preflight(spec, status=status, ledger=self.ledger)
        if not verdict.ok:
            ev = build_cloud_event(
                "circuit_breaker_tripped",
                campaign_id=spec.campaign_id,
                session_name=spec.session_name,
                sku=spec.sku,
                details={
                    "phase": "preflight",
                    "violations": list(verdict.violations),
                    "estimated_cu": verdict.estimated_cu,
                    "treasury_cu_balance": status.treasury_cu_balance,
                },
            )
            self.backend.emit_event("circuit_breaker_tripped", ev)
            raise CircuitBreakerTrippedError(
                f"Lane-B pre-flight circuit-breaker tripped: {'; '.join(verdict.violations)}",
                violations=list(verdict.violations),
            )

        sku_key = verdict.sku
        sku_spec = COLAB_SKUS[sku_key]
        started_monotonic = self._clock()
        started = False
        start_refused = False
        run_status = "failed"
        run_notes = ""
        result_payload: dict[str, Any] = {}
        outcome: dict[str, Any] = {}
        reported_cu: float | None = None
        run_id = f"{spec.session_name}-{int(time.time())}"
        utc_date = spec.utc_date or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")

        def heartbeat(reported_cu_override: float | None = None) -> RuntimeBreakerVerdict:
            nonlocal reported_cu
            if reported_cu_override is not None:
                reported_cu = reported_cu_override
            elapsed_s = max(0.0, self._clock() - started_monotonic)
            rb = check_runtime_budget(
                sku=sku_key,
                elapsed_s=elapsed_s,
                ledger=self.ledger,
                treasury_start_cu=status.treasury_cu_balance,
                reported_cu_spent=reported_cu,
                utc_date=utc_date,
                local_hour=spec.local_hour,
                local_gpu_load_pct=spec.local_gpu_load_pct,
                max_run_cu=spec.max_run_cu,
            )
            hb_ev = build_cloud_event(
                "budget_heartbeat" if rb.ok else "circuit_breaker_tripped",
                campaign_id=spec.campaign_id,
                session_name=spec.session_name,
                sku=sku_key,
                details={
                    "phase": "runtime",
                    "elapsed_s": round(elapsed_s, 3),
                    "run_cu_spent": rb.run_cu_spent,
                    "day_cu_total": rb.day_cu_total,
                    "program_cu_total": rb.program_cu_total,
                    "treasury_remaining_cu": rb.treasury_remaining_cu,
                    "tripped_breakers": list(rb.tripped_breakers),
                },
            )
            self.backend.emit_event(hb_ev["event_type"], hb_ev)
            if not rb.ok:
                raise CircuitBreakerTrippedError(
                    f"Lane-B runtime circuit-breaker tripped: {'; '.join(rb.tripped_breakers)}",
                    violations=list(rb.tripped_breakers),
                )
            return rb

        try:
            # 3. Register ownership, then start the dedicated session. An interrupted or timed-out
            # start can leave a machine behind, so from here on the `finally:` block always stops it.
            self._owned_sessions.add(spec.session_name.strip().lower())
            try:
                self.backend.start_session(spec.session_name, sku_key)
            except LaneBError:
                start_refused = True
                raise
            started = True
            self.backend.emit_event(
                "run_started",
                build_cloud_event(
                    "run_started",
                    campaign_id=spec.campaign_id,
                    session_name=spec.session_name,
                    sku=sku_key,
                    details={
                        "run_id": run_id,
                        "estimated_cu": verdict.estimated_cu,
                        "effective_ttl_minutes": verdict.effective_ttl_minutes,
                        "requires_fp64": spec.requires_fp64,
                        "has_wan_download": spec.has_wan_download,
                    },
                ),
            )

            # 4. Arm Layer-1 detached boot-time in-VM TTL self-kill watchdog daemon BEFORE payload
            wd_script = render_in_vm_ttl_watchdog_script(
                session_name=spec.session_name,
                sku=sku_key,
                ttl_minutes=verdict.effective_ttl_minutes,
                requires_fp64=spec.requires_fp64,
            )
            rc, out = self.backend.exec_script(spec.session_name, wd_script)
            if rc != 0:
                raise LaneBError(
                    f"Failed to arm in-VM TTL watchdog on {spec.session_name} (rc={rc}): {out[:200]}"
                )
            self.backend.emit_event(
                "watchdog_armed",
                build_cloud_event(
                    "watchdog_armed",
                    campaign_id=spec.campaign_id,
                    session_name=spec.session_name,
                    sku=sku_key,
                    details={"ttl_minutes": verdict.effective_ttl_minutes},
                ),
            )

            # 5. Execute campaign workload
            result_payload = payload_fn(spec.session_name, heartbeat)
            heartbeat()
            # A payload that reports its own failure instead of raising did not complete.
            payload_ok = result_payload.get("ok") is not False
            run_status = "completed" if payload_ok else "failed"
            run_notes = "clean_completion" if payload_ok else "payload_reported_failure"
            outcome.update(
                {
                    "ok": payload_ok,
                    "run_id": run_id,
                    "session_name": spec.session_name,
                    "sku": sku_key,
                    "preflight": dataclasses.asdict(verdict),
                    "result": result_payload,
                }
            )
            return outcome
        except CircuitBreakerTrippedError as exc:
            run_status = "aborted_circuit_breaker"
            run_notes = "; ".join(exc.violations)[:240]
            raise
        except Exception as exc:
            run_status = "failed"
            run_notes = type(exc).__name__
            raise
        finally:
            elapsed_s = max(0.0, self._clock() - started_monotonic)
            wall_cu = (elapsed_s / 3600.0) * sku_spec.cu_per_hr
            final_cu = round(max(wall_cu, reported_cu or 0.0), 6)
            self.cu_spent += final_cu
            # The in-VM watchdog stays armed: if this stop fails, it still ends the machine.
            stop_err = self._stop_and_confirm(spec.session_name, status, start_unclear=not started)
            stop_ok = not stop_err
            if stop_err:
                if run_status == "completed":
                    run_status = "stop_unconfirmed"
                self._maybe_running.append(f"{spec.session_name} ({stop_err})")
                outcome["ok"] = False
                print(
                    f"MACHINE MAY STILL BE RUNNING (and billing): {self._maybe_running[-1]}",
                    file=sys.stderr,
                    flush=True,
                )
            outcome["stop_ok"] = stop_ok

            # A refused start that left nothing behind cost nothing, so it gets no ledger row.
            if not (start_refused and stop_ok):
                self.ledger.append(
                    SpendRecord(
                        run_id=run_id,
                        utc_date=utc_date,
                        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        campaign_id=spec.campaign_id,
                        session_name=spec.session_name,
                        sku=sku_key,
                        wall_s=round(elapsed_s, 3),
                        cu_spent=final_cu,
                        status=run_status,
                        notes=run_notes if stop_ok else f"{run_notes}; stop_err={stop_err}",
                    )
                )
                ended = "session_stopped" if stop_ok else "session_stop_failed"
                self.backend.emit_event(
                    ended,
                    build_cloud_event(
                        ended,
                        campaign_id=spec.campaign_id,
                        session_name=spec.session_name,
                        sku=sku_key,
                        details={
                            "run_id": run_id,
                            "status": run_status,
                            "wall_s": round(elapsed_s, 3),
                            "cu_spent": final_cu,
                            "stop_ok": stop_ok,
                            "program_cu_spent": self.ledger.program_cu_spent(),
                        },
                    ),
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Lane-B Colab GPU Campaign Runner, Circuit-Breakers & TTL Watchdog CLI"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight", help="Run fail-closed Lane-B pre-flight check")
    p_pre.add_argument("--campaign-id", required=True)
    p_pre.add_argument("--session-name", required=True)
    p_pre.add_argument("--sku", required=True, choices=sorted(COLAB_SKUS))
    p_pre.add_argument("--estimated-cu", type=float, required=True)
    p_pre.add_argument("--ttl-minutes", type=int, required=True)
    p_pre.add_argument("--treasury-cu", type=float, required=True)
    p_pre.add_argument("--active-session", action="append", default=[])
    p_pre.add_argument("--ledger", default=None)
    p_pre.add_argument("--requires-fp64", action="store_true")
    p_pre.add_argument("--has-wan-download", action="store_true")
    p_pre.add_argument("--dtype", default="float64")
    p_pre.add_argument("--no-jax-x64", action="store_true")
    p_pre.add_argument("--use-local-gpu", action="store_true")
    p_pre.add_argument("--local-gpu-load-pct", type=float, default=0.0)
    p_pre.add_argument("--local-hour", type=int, default=None)

    p_wd = sub.add_parser("render-watchdog", help="Print detached in-VM TTL self-kill daemon script")
    p_wd.add_argument("--session-name", required=True)
    p_wd.add_argument("--sku", required=True, choices=sorted(COLAB_SKUS))
    p_wd.add_argument("--ttl-minutes", type=int, required=True)
    p_wd.add_argument("--requires-fp64", action="store_true")
    p_wd.add_argument("--poll-interval-s", type=int, default=30)

    args = parser.parse_args(argv)
    if args.cmd == "preflight":
        ledger = SpendLedger(Path(args.ledger)) if args.ledger else SpendLedger()
        snap = CloudStatusSnapshot(
            active_sessions=tuple(args.active_session),
            treasury_cu_balance=args.treasury_cu,
        )
        spec = CampaignRunSpec(
            campaign_id=args.campaign_id,
            session_name=args.session_name,
            sku=args.sku,
            estimated_cu=args.estimated_cu,
            ttl_minutes=args.ttl_minutes,
            requires_fp64=args.requires_fp64,
            has_wan_download=args.has_wan_download,
            jax_enable_x64=not args.no_jax_x64,
            dtype=args.dtype,
            use_local_gpu=args.use_local_gpu,
            local_gpu_load_pct=args.local_gpu_load_pct,
            local_hour=args.local_hour,
        )
        verdict = evaluate_preflight(spec, status=snap, ledger=ledger)
        print(json.dumps(dataclasses.asdict(verdict), indent=2, sort_keys=True))
        return 0 if verdict.ok else 1

    if args.cmd == "render-watchdog":
        script = render_in_vm_ttl_watchdog_script(
            session_name=args.session_name,
            sku=args.sku,
            ttl_minutes=args.ttl_minutes,
            requires_fp64=args.requires_fp64,
            poll_interval_s=args.poll_interval_s,
        )
        sys.stdout.write(script)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
