#!/usr/bin/env python3
"""Round-6 Colab GPU Queue, 6,200 CU Cap, Checkpoint/Resume & Pilot-First Gate.

Pure Python >= 3.10 standard library (zero third-party dependencies, `KERNEL_AUTHORITY == 0`,
zero PII / emails / surnames / local paths / hostnames / live account balances).

Implements the dedicated Round-6 GPU budget governance & multi-session queue without altering
any legacy `campaigns/colab_runner.py` caps (`15/run`, `25/day`, `40/program`) or
`campaigns/fleet_arbiter.py` reserves (`3,500 U1 + 1,000 U2 + 1,000 U3 = 5,500 total`):

  1. Dedicated Round-6 Caps (Fail-Closed):
       - `<= 6,200.0 CU` total Round-6 GPU cap across all lanes + reserve;
       - `<= 25.0 CU` per single session;
       - `<= 90` minutes per single session (armed in-VM watchdog via `render_vm_watchdog`,
         computed from the post-fallback preflight & allocated SKU);
       - `<= 900.0 CU` per UTC day;
       - Per-lane ceilings summing to `6,200.0 CU` (`GPU-1: 1800`, `GPU-2: 1200`, `GPU-3: 800`,
         `GPU-4: 600`, `GPU-5: 500`, `GPU-6: 500`, `GPU-7: 200`, `GPU-8: 50`, `reserve: 550`);
         stopped-lane budget reallocation is forbidden (ceilings are ceilings; reserve draws
         from the 550 CU reserve row require an explicit written `reserve_reason` recorded
         in the receipt);
       - Strict preservation of `5,500.0 CU` reserves (`U1 >= 3,500`, `U2 >= 1,000`, `U3 >= 1,000`);
         unknown/unauthenticated balances fail closed.
  2. Single Canonical Ledger & Cross-Process Locking:
       - Real rentals strictly use ONE canonical absolute ledger path outside all git repos
         (`~/.cache/physproof-r6/r6_spend_ledger.json`); relative, in-repo, or alternate
         paths fail closed (`allow_test_ledger=True` is permitted for offline tests only and
         forbidden for real subprocess rentals);
       - Cross-process OS file lock (`fcntl.flock`) around every read, preflight, reservation,
         append, and settlement;
       - Durable pre-`new` reservations persisted to disk BEFORE `PaidSession.new`, so
         concurrent processes immediately see reserved CU and busy slots and a crashed process
         keeps its units reserved until explicitly settled.
  3. Quantitative Pilot-First Gate:
       - Every pilot (`is_pilot=True`) MUST pre-register `question`, `go_criterion`,
         `stop_criterion`, `metric_name`, `comparison_op` (`>=`, `>`, `<=`, `<`, `==`), and
         numeric `threshold`, and stay `<= 10.0 CU` cumulative for that lane;
       - The queue itself extracts `result[metric_name]` and evaluates the numeric comparison;
         a worker returning `verdict == "GO"` without passing the metric evaluates to `STOP`;
       - Any long run (`not is_pilot` or `> 10.0 CU`) is blocked unless a validated pilot
         receipt (`<= 10.0 CU`, `verdict == "GO"` with passing quantitative metric) exists.
  4. Account Priority, Concurrency & Hardware Precision Locks:
       - Account selection strictly prefers `U1 -> U2 -> U3`;
       - Up to `3` concurrent GPU machines (`<= 1` per account); any account with ANY
         running machine (named or unnamed `[?]`, or unreadable listing) is treated as busy;
       - Retry/fallback GPU selection: `H100 -> A100` for `fp64` (`64-bit` strictly `A100`/`H100`
         only), and `H100 -> A100 -> G4 -> L4` for `fp32` (`G4`/`L4` allowed for `fp32` only);
       - `T4` is NEVER in the `fp32` or `fp64` lane allowlists; it is accepted strictly for
         explicit `is_booking_test=True` jobs (`is_pilot=False`, `<= 2.0 CU`, `<= 35` min,
         `1` session), which can never count as a lane's `"GO"` pilot.
  5. Full Wall-Clock Accounting, Lossless Spend Booking, Balance Verification & Halt:
       - Wall-clock timer starts BEFORE `new` and stops ONLY AFTER `stop` is confirmed via
         both `PaidSession.stop` and live `sessions` listing;
       - Directly before EVERY `PaidSession.new` call (initial attempt, every fallback GPU
         type on the same account, every fallback account `U1 -> U2 -> U3`, and every
         resume/retry segment), re-reads `halted` from disk under `fcntl.flock`; if halted,
         cancels/settles the reservation cleanly and rents nothing (`R6QueueHaltedError`);
       - Pre-session unreadable balance (`usage` fails / returns `None` / non-finite / `< 0`
         or live status query fails) refuses to rent (`0` starts) and halts the shared ledger;
       - Every receipt (full and minimal) writes explicit boolean `balance_checked` (`true`
         when both pre- and post-session balances were read and did not exceed tolerance;
         `false` on unread balance or balance-drop-exceeded) AND `balance_drop_cu`
         (`round(pre - post, 6)` difference ONLY — never raw balances; `null` whenever
         either balance was unread); unreadable post-session balance books wall-clock units
         (or full reservation if stop unconfirmed), writes `balance_checked=false` and
         `balance_drop_cu=null`, and halts the shared ledger atomically under `fcntl.flock`;
       - Executed billed sessions (`not provision_unavailable`, `verdict != "NOT_RUN"`,
         `teardown_confirmed=True`, `units >= R6_ZERO_DROP_HALT_MIN_BOOKED_CU` [`0.05 CU`])
         with a confirmed `balance_drop_cu <= 0.0` book the receipt (`balance_checked=true`,
         `balance_drop_cu=0.0`) AND halt the shared ledger across all processes/accounts
         with `zero_balance_drop_on_billed_run` (requiring `unhalt --reviewed-by ...` with
         empty `sessions` before resuming); capacity refusals (`provision_unavailable=True`
         / `verdict == "NOT_RUN"`) with `balance_drop_cu == 0.0` do NOT halt;
       - Unconfirmed stops on EVERY path (timeout, hung start / unnamed `[?]` machine, failed
         start, interrupted start, end-of-session stop failure or machine still listed in
         `sessions`, idle reap failure) book the full reservation (`max(reserved_cu, wall_cu)`)
         AND halt the shared ledger across all processes and accounts (`U1`/`U2`/`U3`);
       - Lifting a halt requires the explicit `unhalt` subcommand / `unhalt_ledger(...)` API
         (invoked ONLY after posting to `MESSAGES.md` which machine or balance was checked),
         which first queries live `sessions` across `u1`/`u2`/`u3` and refuses unless the
         machine is gone (and no `[?]` or `exp-r6-*` machine remains; balance halts also
         require a non-empty zero-PII `--reviewed-by` reviewer and empty `sessions` on
         affected slots);
       - If full receipt validation fails (e.g. worker output contains PII/local path), spent
         units are ALWAYS booked first with a sanitized minimal receipt before raising.
  6. Provenance, `PaidSession`-Only Rental, Checkpoint/Resume & Single Telemetry Stream:
       - Paid runs refuse empty/placeholder commits and verify `input_hash` matches the actual
         worker script/payload SHA-256;
       - Rents strictly through `campaigns.paid_session.PaidSession`; stops ONLY owned
         `exp-r6-*` machines; reports foreign/unnamed (`[?]`) machines untouched;
       - Strictly at most ONE telemetry stream per run, labelled only `U1`, `U2`, or `U3`.
"""
from __future__ import annotations

import argparse
import base64
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
import contextlib
import dataclasses
from dataclasses import dataclass, field
import datetime as dt
import fcntl
import hashlib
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
import uuid

from campaigns.colab_runner import (
    COLAB_SKUS,
    PROTECTED_SIBLING_PREFIXES,
    PROTECTED_SIBLING_SESSIONS,
    SESSION_NAME_RE,
    CircuitBreakerTrippedError,
    LaneBError,
    SiblingSessionProtectionError,
    normalize_sku,
    parse_colab_usage_output,
)
from campaigns.fleet_arbiter import (
    PER_SLOT_RESERVE_FLOOR_CU,
    SLOT_BADGE,
    TRI_ULTRA_SLOTS,
    TRI_ULTRA_TOTAL_RESERVE_FLOOR_CU,
    SlotPoolState,
)
from campaigns.paid_session import (
    MachineMayBeRunningError,
    NotSafeToStartError,
    PaidSession,
    SlotListing,
    StopOutcome,
    exit_on_sigterm,
    merge_ledger_rows,
    render_vm_watchdog,
)
from campaigns.tri_ultra_swarm_runner import load_live_slot_states_from_bitflux
from forge.autophysis_stream import ALLOWED_ROOMS
from guards.pple_receipt import assert_zero_pii, find_pii_or_local_paths

_REAL_SUBPROCESS_RUN = subprocess.run

# ---------------------------------------------------------------------------
# Dedicated Round-6 GPU Governance Constants (Fail-Closed)
# ---------------------------------------------------------------------------
SCHEMA_R6_QUEUE_LEDGER = "physproof-r6-gpu-queue-ledger/v1"
SCHEMA_R6_JOB_RECEIPT_V1 = "physproof-r6-gpu-job-receipt/v1"
SCHEMA_R6_JOB_RECEIPT_V2 = "physproof-r6-gpu-job-receipt/v2"
SCHEMA_R6_JOB_RECEIPT = "physproof-r6-gpu-job-receipt/v3"
SCHEMA_R6_CHECKPOINT = "physproof-r6-gpu-checkpoint/v1"
SCHEMA_R6_PILOT_REG = "physproof-r6-gpu-pilot-registration/v1"
SCHEMA_R6_RESERVATION = "physproof-r6-gpu-reservation/v1"

KERNEL_AUTHORITY: int = 0

R6_TOTAL_CU_CAP: float = 6200.0
R6_MAX_CU_PER_SESSION: float = 25.0
R6_MAX_MINUTES_PER_SESSION: int = 90
R6_MAX_CU_PER_DAY: float = 900.0
R6_PILOT_MAX_CU: float = 10.0
R6_PILOT_RECOMMENDED_PLANNED_CU: float = 9.0

R6_BALANCE_DELTA_TOLERANCE_ABS_CU: float = 2.0
R6_BALANCE_DELTA_TOLERANCE_REL: float = 0.25
R6_ZERO_DROP_HALT_MIN_BOOKED_CU: float = 0.05

VALID_HALT_KINDS: frozenset[str] = frozenset(
    {
        "unconfirmed_stop",
        "balance_unreadable",
        "balance_drop_exceeded",
        "zero_balance_drop_on_billed_run",
        "manual",
    }
)
_FORBIDDEN_REVIEWER_PLACEHOLDERS: frozenset[str] = frozenset(
    {"", "none", "null", "n/a", "na", "unknown", "auto", "bot", "system", "tbd"}
)
_HALT_SLOT_RE = re.compile(r"\bslot=(u[123])\b", re.IGNORECASE)
_HALT_POOL_RE = re.compile(r"\bpool=(U[123])\b")
_HALT_SESSION_RE = re.compile(r"\bsession=(exp-r6-[a-z0-9-]+)\b")

R6_MAX_CONCURRENT_GPUS: int = 3
R6_MAX_GPUS_PER_ACCOUNT: int = 1
# Burn U1 first (earliest expiry), then U2, then U3.
R6_ACCOUNT_PRIORITY: tuple[str, ...] = ("u1", "u2", "u3")

R6_RESERVE_LANE: str = "reserve"
R6_WORK_LANES: tuple[str, ...] = (
    "GPU-1",
    "GPU-2",
    "GPU-3",
    "GPU-4",
    "GPU-5",
    "GPU-6",
    "GPU-7",
    "GPU-8",
)
R6_LANE_CEILINGS_CU: dict[str, float] = {
    "GPU-1": 1800.0,
    "GPU-2": 1200.0,
    "GPU-3": 800.0,
    "GPU-4": 600.0,
    "GPU-5": 500.0,
    "GPU-6": 500.0,
    "GPU-7": 200.0,
    "GPU-8": 50.0,
    "reserve": 550.0,
}
# If units get short, cut from the bottom of this order (GPU-8 first, GPU-4 last).
R6_LANE_PRIORITY_ORDER: tuple[str, ...] = (
    "GPU-4",
    "GPU-2",
    "GPU-1",
    "GPU-3",
    "GPU-5",
    "GPU-6",
    "GPU-7",
    "GPU-8",
)

PRECISION_FP64: str = "fp64"
PRECISION_FP32: str = "fp32"
VALID_PRECISIONS: frozenset[str] = frozenset({PRECISION_FP64, PRECISION_FP32})

# 64-bit work runs strictly on H100 and A100; 32-bit work may also fall back to G4 and L4.
# T4 is NEVER part of the FP32 or FP64 lane allowlists; it is accepted strictly for jobs
# explicitly marked `is_booking_test=True` (never a lane pilot, <= 2.0 CU, <= 35 min, 1 session).
R6_FP64_GPU_CHAIN: tuple[str, ...] = ("h100", "a100")
R6_FP32_GPU_CHAIN: tuple[str, ...] = ("h100", "a100", "g4", "l4")
R6_FP64_ALLOWED_SKUS: frozenset[str] = frozenset(R6_FP64_GPU_CHAIN)
R6_FP32_ALLOWED_SKUS: frozenset[str] = frozenset(R6_FP32_GPU_CHAIN)

R6_BOOKING_TEST_GPU_CHAIN: tuple[str, ...] = ("t4",)
R6_BOOKING_TEST_ALLOWED_SKUS: frozenset[str] = frozenset(R6_BOOKING_TEST_GPU_CHAIN)
R6_BOOKING_TEST_MAX_CU: float = 2.0
R6_BOOKING_TEST_MAX_MINUTES: int = 35
R6_BOOKING_TEST_MAX_SESSIONS: int = 1

R6_SKU_TO_COLAB_FLAGS: dict[str, tuple[str, ...]] = {
    "h100": ("--gpu", "H100"),
    "a100": ("--gpu", "A100", "--high-mem"),
    "g4": ("--gpu", "G4"),
    "l4": ("--gpu", "L4"),
    "t4": ("--gpu", "T4"),
}
# Try high-mem A100 first, then standard A100 when high-mem capacity is unavailable
# (strictly preserving the FP64 H100 -> A100 lock: never G4/L4/T4/TPU for FP64).
R6_SKU_COLAB_FLAG_CHAINS: dict[str, tuple[tuple[str, ...], ...]] = {
    "h100": (("--gpu", "H100"),),
    "a100": (("--gpu", "A100", "--high-mem"), ("--gpu", "A100")),
    "g4": (("--gpu", "G4"),),
    "l4": (("--gpu", "L4"),),
    "t4": (("--gpu", "T4"),),
}

R6_SESSION_PREFIX: str = "exp-r6-"
VALID_COMPUTE_POOL_LABELS: frozenset[str] = frozenset({"U1", "U2", "U3"})
VALID_PILOT_COMPARISON_OPS: frozenset[str] = frozenset({">=", ">", "<=", "<", "=="})
VALID_RECEIPT_VERDICTS: frozenset[str] = frozenset(
    {"GO", "STOP", "COMPLETED", "CHECKPOINTED", "FAILED", "ABORTED", "NOT_RUN"}
)
VALID_EPISTEMIC_LABELS: frozenset[str] = frozenset(
    {
        "computed_not_proved",
        "candidate_certificate_unverified",
        "candidate_counterexample_unverified",
    }
)
FORBIDDEN_RECEIPT_KEYS: frozenset[str] = frozenset(
    {
        "balance_cu",
        "balances",
        "slot_balances",
        "slot_balance",
        "slot_balance_cu",
        "pre_balance",
        "pre_balance_cu",
        "post_balance",
        "post_balance_cu",
        "balance_before",
        "balance_before_cu",
        "balance_after",
        "balance_after_cu",
        "account_balance",
        "account_balance_cu",
        "remaining_balance",
        "remaining_balance_cu",
        "raw_balance",
        "raw_balance_cu",
        "account_email",
        "email",
        "token",
        "bearer",
        "access_token",
        "refresh_token",
        "private_key",
        "signing_key",
    }
)
_FORBIDDEN_COMMIT_PLACEHOLDERS: frozenset[str] = frozenset(
    {"", "uncommitted", "unknown", "none", "null", "n/a", "na", "tbd", "dirty"}
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_SLUG_RE = re.compile(r"[^a-z0-9-]+")
_TRANSIENT_UNAVAILABLE_RE = re.compile(
    r"503|service\s+unavailable|capacity|no\s+backend|quota|cannot\s+assign|unavailable|exhausted",
    re.IGNORECASE,
)

# Per-path intra-process reentrant locks paired with OS `fcntl.flock` on `<ledger>.lock`.
_LEDGER_THREAD_LOCKS_GUARD = threading.Lock()
_LEDGER_THREAD_LOCKS: dict[str, threading.RLock] = {}
_LEDGER_LOCK_DEPTH: dict[tuple[str, int], int] = {}


def _get_ledger_thread_lock(resolved_key: str) -> threading.RLock:
    with _LEDGER_THREAD_LOCKS_GUARD:
        lk = _LEDGER_THREAD_LOCKS.get(resolved_key)
        if lk is None:
            lk = threading.RLock()
            _LEDGER_THREAD_LOCKS[resolved_key] = lk
        return lk


# ---------------------------------------------------------------------------
# Fail-Closed Exceptions
# ---------------------------------------------------------------------------
class R6QueueError(RuntimeError):
    """Base error for the Round-6 GPU queue."""


class R6BudgetExceededError(CircuitBreakerTrippedError):
    """Raised when a Round-6 total, daily, per-session, lane, or reserve budget cap trips."""


class R6QueueHaltedError(CircuitBreakerTrippedError):
    """Raised when the Round-6 queue halts fail-closed due to an unbooked balance drop."""


class R6PilotRequiredError(CircuitBreakerTrippedError):
    """Raised when a long run (> 10 CU or non-pilot) lacks a passing GO pilot receipt."""


class R6PrecisionLockError(CircuitBreakerTrippedError):
    """Raised when a GPU SKU violates the FP64 (A100/H100 only) or FP32 allowlist."""


class R6ForeignSessionError(SiblingSessionProtectionError):
    """Raised when code attempts to stop a foreign, pre-existing, or unnamed machine."""


class R6TelemetryViolationError(R6QueueError):
    """Raised when telemetry attempts > 1 stream per run, non-U1/U2/U3 label, or PII."""


class R6CheckpointError(R6QueueError):
    """Raised when a checkpoint file fails schema or SHA-256 integrity verification."""


class R6ReceiptValidationError(ValueError):
    """Raised when a per-job receipt or provenance is incomplete, mismatched, or contains PII."""


# ---------------------------------------------------------------------------
# Canonical Out-of-Repo Paths & Path Enforcement (MUST FIX 1)
# ---------------------------------------------------------------------------
def canonical_r6_ledger_path() -> Path:
    """Return the single canonical absolute Round-6 GPU spend ledger outside all repositories."""
    return (Path.home() / ".cache" / "physproof-r6" / "r6_spend_ledger.json").resolve()


def canonical_r6_state_dir() -> Path:
    """Return the default absolute Round-6 GPU queue state directory outside all repositories."""
    return (Path.home() / ".cache" / "physproof-r6" / "gpu_queue").resolve()


def _is_inside_git_repo(path: Path) -> bool:
    """Return True if `path` or any ancestor is a git repository or git worktree."""
    try:
        resolved = path.resolve()
    except OSError:
        return True
    for parent in (resolved, *resolved.parents):
        if (parent / ".git").exists():
            return True
    return False


def validate_r6_ledger_path(
    path: Path | None,
    *,
    allow_test_ledger: bool = False,
    canonical_path: Path | None = None,
) -> list[str]:
    """Enforce that real rentals use strictly the single canonical absolute ledger outside repos."""
    if not allow_test_ledger:
        if path is None:
            return ["r6_ledger_path_missing:in_memory_ledger_forbidden"]
        p = Path(path)
        errs: list[str] = []
        if not p.is_absolute():
            errs.append("r6_ledger_path_not_absolute")
        if _is_inside_git_repo(p):
            errs.append("r6_ledger_path_inside_git_repo")
        expected = (canonical_path or canonical_r6_ledger_path()).resolve()
        try:
            resolved = p.resolve()
        except OSError:
            errs.append("r6_ledger_path_unresolvable")
            return errs
        if resolved != expected:
            errs.append("r6_ledger_path_not_canonical")
        return errs
    return []


# ---------------------------------------------------------------------------
# Pure Helpers & Guard Validators
# ---------------------------------------------------------------------------
def compute_canonical_sha256(obj: Any) -> str:
    """Return canonical lowercase SHA-256 hex digest of any JSON-serializable object."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def compute_file_sha256(path: Path) -> str:
    """Return lowercase SHA-256 hex digest of a file's raw bytes."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def normalize_lane(lane: str) -> str:
    """Normalize a Round-6 lane id (e.g. `gpu-4` -> `GPU-4`, `reserve` -> `reserve`)."""
    raw = str(lane or "").strip()
    if raw.lower() == R6_RESERVE_LANE:
        return R6_RESERVE_LANE
    return raw.upper()


def _classify_unavailable_reason(blob: str) -> str:
    """Return a fixed zero-PII diagnostic tag for transient GPU unavailability."""
    low = (blob or "").lower()
    if "503" in low or "service unavailable" in low:
        return "http_503"
    if "quota" in low or "exhausted" in low:
        return "quota"
    if "capacity" in low or "no backend" in low or "cannot assign" in low:
        return "capacity"
    return "unavailable"


def resolve_candidate_skus(
    precision: str,
    preferred_skus: Sequence[str] = (),
    *,
    is_booking_test: bool = False,
) -> tuple[str, ...]:
    """Validate precision mode and return the ordered GPU retry/fallback chain.

    - `fp64`: strictly `H100 -> A100` (`A100` and `H100` only; `G4`, `L4`, `T4`, `TPU` rejected).
    - `fp32`: `H100 -> A100 -> G4 -> L4` (`G4` and `L4` permitted for `fp32` only; `T4` rejected).
    - `is_booking_test=True` with `fp32`: permits `T4` strictly for booking tests (defaults to `("t4",)`).
    """
    prec = str(precision or "").strip().lower()
    if prec not in VALID_PRECISIONS:
        raise R6PrecisionLockError(
            f"Unsupported precision {precision!r}; expected one of {sorted(VALID_PRECISIONS)}",
            [f"invalid_precision:{precision!r}"],
        )

    if not preferred_skus:
        if is_booking_test and prec == PRECISION_FP32:
            return R6_BOOKING_TEST_GPU_CHAIN
        return R6_FP64_GPU_CHAIN if prec == PRECISION_FP64 else R6_FP32_GPU_CHAIN

    allowed_skus = (
        (R6_FP32_ALLOWED_SKUS | R6_BOOKING_TEST_ALLOWED_SKUS)
        if is_booking_test
        else R6_FP32_ALLOWED_SKUS
    )
    seen: list[str] = []
    violations: list[str] = []
    for raw in preferred_skus:
        sk = normalize_sku(str(raw or ""))
        if sk not in COLAB_SKUS or sk not in allowed_skus:
            violations.append(f"unsupported_r6_gpu_sku:{raw!r}")
            continue
        if prec == PRECISION_FP64 and sk not in R6_FP64_ALLOWED_SKUS:
            violations.append(
                f"fp64_gpu_sku_forbidden:{sk} (64-bit jobs strictly require h100 or a100)"
            )
            continue
        if sk not in seen:
            seen.append(sk)

    if violations:
        raise R6PrecisionLockError(
            f"GPU precision/SKU lock violated: {'; '.join(violations)}",
            violations,
        )
    if not seen:
        raise R6PrecisionLockError("No valid GPU SKU candidates remain", ["empty_gpu_candidates"])
    return tuple(seen)


def compute_watchdog_ttl_seconds(
    *,
    ttl_minutes: int,
    remaining_cu: float,
    allocated_sku: str,
) -> int:
    """Compute the post-fallback in-VM watchdog TTL from remaining budget and allocated SKU."""
    sku_key = normalize_sku(allocated_sku)
    sku_spec = COLAB_SKUS.get(sku_key)
    sku_rate = sku_spec.cu_per_hr if sku_spec is not None else COLAB_SKUS["h100"].cu_per_hr
    max_cu_seconds = (
        int(math.floor((max(0.0, float(remaining_cu)) / sku_rate) * 3600.0))
        if sku_rate > 0
        else 60
    )
    return min(max(1, int(ttl_minutes)) * 60, max(10, max_cu_seconds))


def slot_has_any_running_machine(listing: SlotListing | None) -> bool:
    """Return True if an account listing is unreadable or shows ANY running machine (named or `[?]`)."""
    if listing is None:
        return True
    if listing.endpoints or listing.unnamed:
        return True
    return False


def make_r6_session_name(
    lane: str,
    slot: str,
    job_id: str,
    session_index: int = 0,
) -> str:
    """Construct a valid isolated `exp-r6-*` session name for one queue session."""
    lane_slug = _SAFE_SLUG_RE.sub("-", normalize_lane(lane).lower()).strip("-") or "gpu"
    slot_slug = _SAFE_SLUG_RE.sub("-", str(slot).strip().lower()).strip("-") or "u1"
    job_slug = _SAFE_SLUG_RE.sub("-", str(job_id).strip().lower()).strip("-") or "job"
    suffix = f"-s{max(0, int(session_index))}"
    prefix = f"{R6_SESSION_PREFIX}{lane_slug}-{slot_slug}-"
    max_job_len = max(4, 62 - len(prefix) - len(suffix))
    candidate = f"{prefix}{job_slug[:max_job_len].rstrip('-')}{suffix}"
    ok, err = validate_r6_session_name(candidate)
    if not ok:
        raise R6ForeignSessionError(f"Generated invalid Round-6 session name {candidate!r}: {err}")
    return candidate


def validate_r6_session_name(session_name: str) -> tuple[bool, str | None]:
    """Validate that a session name is strictly isolated under `exp-r6-*`."""
    if not isinstance(session_name, str) or not session_name.strip():
        return False, "session_name must be a non-empty string"
    clean = session_name.strip()
    if clean != session_name or clean != clean.lower():
        return False, f"session_name must be lowercase with no whitespace: {session_name!r}"
    if not SESSION_NAME_RE.match(clean):
        return False, f"session_name fails regex: {session_name!r}"
    if clean in PROTECTED_SIBLING_SESSIONS or any(
        clean.startswith(pref) for pref in PROTECTED_SIBLING_PREFIXES
    ):
        return False, f"session_name collides with protected sibling session: {session_name!r}"
    if not clean.startswith(R6_SESSION_PREFIX):
        return False, f"session_name must start with {R6_SESSION_PREFIX!r}: {session_name!r}"
    return True, None


def assert_safe_to_stop_r6_session(
    session_name: str,
    *,
    owned_sessions: Iterable[str],
    pre_existing_sessions: Iterable[str] = (),
) -> None:
    """Fail-closed guard ensuring the queue stops ONLY its own `exp-r6-*` machines."""
    clean = (session_name or "").strip().lower()
    ok_name, err = validate_r6_session_name(clean)
    if not ok_name:
        raise R6ForeignSessionError(
            f"Refusing to stop non-queue or foreign session {session_name!r}: {err}"
        )
    pre_set = {s.strip().lower() for s in pre_existing_sessions if isinstance(s, str) and s.strip()}
    if clean in pre_set:
        raise R6ForeignSessionError(
            f"Refusing to stop pre-existing session {session_name!r}"
        )
    owned_set = {s.strip().lower() for s in owned_sessions if isinstance(s, str) and s.strip()}
    if clean not in owned_set:
        raise R6ForeignSessionError(
            f"Refusing to stop foreign session {session_name!r} not owned by this R6 queue"
        )


def _walk_forbidden_keys(obj: Any, path: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).strip().lower()
            here = f"{path}.{k}" if path else str(k)
            if kl in FORBIDDEN_RECEIPT_KEYS:
                found.append(f"forbidden_key:{here}")
            found.extend(_walk_forbidden_keys(v, here))
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            found.extend(_walk_forbidden_keys(item, f"{path}[{i}]"))
    return found


def sanitize_validation_errors(errs: Sequence[str]) -> list[str]:
    """Strip any matched PII/path fragments from receipt validation error codes."""
    sanitized: list[str] = []
    for raw in errs:
        text = str(raw or "")
        if text.startswith("receipt_pii_detected:"):
            m = re.search(r"\[([a-z0-9_]+)\]", text)
            label = m.group(1) if m else "pii_redacted"
            code = f"receipt_pii_detected:{label}"
        else:
            code = text.split(":", 1)[0] if find_pii_or_local_paths(text) else text
        if find_pii_or_local_paths(code):
            code = "validation_error_redacted"
        sanitized.append(code)
    return sanitized


# ---------------------------------------------------------------------------
# Dataclasses: Pilot Registration, Job Spec, Receipt, Reservation, Balance Guard
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PilotRegistration:
    """Pre-registered quantitative pilot criteria written down before a lane's first GPU run."""

    lane: str
    question: str
    go_criterion: str
    stop_criterion: str
    metric_name: str = ""
    comparison_op: str = ""
    threshold: float | None = None
    max_pilot_cu: float = R6_PILOT_MAX_CU
    prereg_path: str = ""
    prereg_commit: str = ""
    schema: str = SCHEMA_R6_PILOT_REG

    def validate(self) -> list[str]:
        errs: list[str] = []
        ln = normalize_lane(self.lane)
        if ln not in R6_WORK_LANES:
            errs.append(f"invalid_pilot_lane:{self.lane!r}")
        if not isinstance(self.question, str) or not self.question.strip():
            errs.append("pilot_question_required")
        if not isinstance(self.go_criterion, str) or not self.go_criterion.strip():
            errs.append("pilot_go_criterion_required")
        if not isinstance(self.stop_criterion, str) or not self.stop_criterion.strip():
            errs.append("pilot_stop_criterion_required")
        if not isinstance(self.metric_name, str) or not self.metric_name.strip():
            errs.append("pilot_metric_name_required")
        elif self.metric_name.strip().lower() in FORBIDDEN_RECEIPT_KEYS:
            errs.append(f"pilot_metric_name_forbidden:{self.metric_name!r}")
        if not isinstance(self.comparison_op, str) or self.comparison_op not in VALID_PILOT_COMPARISON_OPS:
            errs.append(f"pilot_comparison_op_invalid:{self.comparison_op!r}")
        if not _is_finite_number(self.threshold):
            errs.append(f"pilot_threshold_invalid:{self.threshold!r}")
        if not _is_finite_number(self.max_pilot_cu) or self.max_pilot_cu <= 0.0:
            errs.append(f"invalid_pilot_max_cu:{self.max_pilot_cu!r}")
        elif float(self.max_pilot_cu) > R6_PILOT_MAX_CU:
            errs.append(f"pilot_max_cu_exceeds_cap:{float(self.max_pilot_cu):.2f}>{R6_PILOT_MAX_CU:.1f}")
        if not isinstance(self.prereg_path, str):
            errs.append("pilot_prereg_path_invalid")
        elif self.prereg_path.strip():
            pp = self.prereg_path.strip()
            if Path(pp).is_absolute() or ".." in Path(pp).parts:
                errs.append("pilot_prereg_path_must_be_repo_relative")
        if not isinstance(self.prereg_commit, str):
            errs.append("pilot_prereg_commit_invalid")
        elif self.prereg_commit.strip():
            pc = self.prereg_commit.strip()
            if pc.lower() in _FORBIDDEN_COMMIT_PLACEHOLDERS or any(ch.isspace() for ch in pc):
                errs.append("pilot_prereg_commit_invalid")
        serialized = json.dumps(dataclasses.asdict(self), sort_keys=True)
        pii = find_pii_or_local_paths(serialized)
        if pii:
            errs.append(f"pilot_pii_detected:{pii[0]}")
        return errs


def evaluate_pilot_quantitative_gate(
    reg: PilotRegistration | None,
    result: dict[str, Any],
) -> tuple[bool, float | None, str]:
    """Queue-side quantitative pilot evaluator.

    NEVER trusts a worker's self-reported `verdict == "GO"` or `pilot_go == True`.
    Extracts `result[reg.metric_name]` and evaluates `observed <op> threshold`.
    Any missing, non-numeric, boolean, or failing metric returns `(False, ...)`, i.e. `STOP`.
    """
    if reg is None:
        return False, None, "pilot_registration_missing"
    reg_errs = reg.validate()
    if reg_errs:
        return False, None, f"invalid_pilot_registration:{';'.join(reg_errs)}"
    if not isinstance(result, dict):
        return False, None, "pilot_result_not_dict"
    metric = reg.metric_name.strip()
    if metric not in result:
        return False, None, f"pilot_metric_missing:{metric}"
    raw_val = result.get(metric)
    if not _is_finite_number(raw_val):
        return False, None, f"pilot_metric_non_numeric:{metric}"
    observed = float(raw_val)
    thresh = float(reg.threshold)  # type: ignore[arg-type]
    op = reg.comparison_op
    if op == ">=":
        passed = observed >= thresh
    elif op == ">":
        passed = observed > thresh
    elif op == "<=":
        passed = observed <= thresh
    elif op == "<":
        passed = observed < thresh
    elif op == "==":
        passed = observed == thresh
    else:
        return False, observed, f"pilot_comparison_op_invalid:{op!r}"
    return passed, observed, f"{metric}={observed} {op} {thresh} -> {'GO' if passed else 'STOP'}"


@dataclass(frozen=True)
class R6JobSpec:
    """Declarative specification for one single- or multi-session Round-6 GPU job."""

    job_id: str
    lane: str
    title: str
    precision: str = PRECISION_FP64
    estimated_cu_per_session: float = 10.0
    ttl_minutes: int = 60
    max_sessions: int = 1
    is_pilot: bool = False
    seed: int = 0
    commit: str = ""
    input_hash: str = ""
    script_path: str = ""
    preferred_skus: tuple[str, ...] = ()
    live_room: str = "lab"
    epistemic_label: str = "computed_not_proved"
    remote_checkpoint_path: str = "/content/r6_checkpoint.json"
    remote_result_path: str = "/content/r6_result.json"
    pilot_registration: PilotRegistration | None = None
    allow_reserve_draw: bool = False
    reserve_reason: str = ""
    is_booking_test: bool = False


def validate_r6_job_provenance(
    job: R6JobSpec,
    *,
    commit: str | None = None,
) -> tuple[str, str, str, list[str]]:
    """Verify commit provenance and exact script/payload SHA-256 before any paid GPU run."""
    errs: list[str] = []
    resolved_commit = (commit if commit is not None else job.commit or "").strip()
    if (
        not resolved_commit
        or resolved_commit.lower() in _FORBIDDEN_COMMIT_PLACEHOLDERS
        or any(ch.isspace() for ch in resolved_commit)
    ):
        errs.append("empty_or_placeholder_commit")
    elif find_pii_or_local_paths(resolved_commit):
        errs.append("commit_pii_detected")

    worker_source = ""
    actual_hash = ""
    if job.script_path:
        p = Path(job.script_path)
        if not p.is_file():
            errs.append("worker_script_not_found")
        else:
            worker_source = p.read_text(encoding="utf-8")
            actual_hash = compute_file_sha256(p)
    else:
        worker_source = (
            "import json, os\n"
            "open(os.environ['R6_RESULT_PATH'], 'w').write(json.dumps({'ok': True}))\n"
        )
        actual_hash = compute_canonical_sha256(
            {
                "job_id": job.job_id,
                "lane": normalize_lane(job.lane),
                "seed": int(job.seed),
                "script_sha256": hashlib.sha256(worker_source.encode("utf-8")).hexdigest(),
            }
        )

    if job.input_hash:
        claimed = str(job.input_hash).strip().lower()
        if not _SHA256_HEX_RE.match(claimed):
            errs.append("invalid_input_hash_format")
        elif actual_hash and claimed != actual_hash:
            errs.append("input_hash_mismatch")

    return resolved_commit, worker_source, actual_hash, errs


@dataclass(frozen=True)
class R6JobReceipt:
    """Structured zero-PII per-session receipt written for every Round-6 GPU job."""

    job_id: str
    session_index: int
    utc_date: str
    timestamp_utc: str
    lane: str
    compute_pool: str  # "U1" | "U2" | "U3"
    is_pilot: bool
    commit: str
    seed: int
    input_hash: str
    machine_type: str
    precision: str
    minutes: float
    units: float
    result: dict[str, Any]
    verdict: str
    session_name: str
    teardown_confirmed: bool
    telemetry_streams_opened: int = 1
    epistemic_label: str = "computed_not_proved"
    kernel_authority: int = KERNEL_AUTHORITY
    pilot_question: str = ""
    pilot_go_criterion: str = ""
    pilot_stop_criterion: str = ""
    pilot_metric_name: str = ""
    pilot_comparison_op: str = ""
    pilot_threshold: float | None = None
    pilot_observed_value: float | None = None
    pilot_prereg_path: str = ""
    pilot_prereg_commit: str = ""
    reserve_draw: bool = False
    reserve_reason: str = ""
    balance_checked: bool = False
    balance_drop_cu: float | None = None
    is_booking_test: bool = False
    schema: str = SCHEMA_R6_JOB_RECEIPT

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> R6JobReceipt:
        raw_thresh = raw.get("pilot_threshold")
        raw_obs = raw.get("pilot_observed_value")
        if "balance_checked" in raw:
            if not isinstance(raw["balance_checked"], bool):
                raise ValueError(f"Invalid balance_checked value: {raw['balance_checked']!r}")
            bal_checked = raw["balance_checked"]
        else:
            bal_checked = False
        if "balance_drop_cu" in raw:
            raw_drop = raw["balance_drop_cu"]
            if raw_drop is None:
                bal_drop: float | None = None
            elif _is_finite_number(raw_drop):
                bal_drop = float(raw_drop)
            else:
                raise ValueError(f"Invalid balance_drop_cu value: {raw_drop!r}")
        else:
            bal_drop = None
        if "is_booking_test" in raw:
            if not isinstance(raw["is_booking_test"], bool):
                raise ValueError(f"Invalid is_booking_test value: {raw['is_booking_test']!r}")
            is_booking = raw["is_booking_test"]
        else:
            is_booking = False
        return cls(
            job_id=str(raw["job_id"]),
            session_index=int(raw["session_index"]),
            utc_date=str(raw["utc_date"]),
            timestamp_utc=str(raw["timestamp_utc"]),
            lane=normalize_lane(str(raw["lane"])),
            compute_pool=str(raw["compute_pool"]),
            is_pilot=bool(raw["is_pilot"]),
            commit=str(raw["commit"]),
            seed=int(raw["seed"]),
            input_hash=str(raw["input_hash"]),
            machine_type=normalize_sku(str(raw["machine_type"])),
            precision=str(raw["precision"]).strip().lower(),
            minutes=float(raw["minutes"]),
            units=float(raw["units"]),
            result=dict(raw["result"]) if isinstance(raw["result"], dict) else raw["result"],
            verdict=str(raw["verdict"]),
            session_name=str(raw["session_name"]),
            teardown_confirmed=bool(raw["teardown_confirmed"]),
            telemetry_streams_opened=int(raw.get("telemetry_streams_opened", 1)),
            epistemic_label=str(raw.get("epistemic_label", "computed_not_proved")),
            kernel_authority=int(raw.get("kernel_authority", KERNEL_AUTHORITY)),
            pilot_question=str(raw.get("pilot_question", "")),
            pilot_go_criterion=str(raw.get("pilot_go_criterion", "")),
            pilot_stop_criterion=str(raw.get("pilot_stop_criterion", "")),
            pilot_metric_name=str(raw.get("pilot_metric_name", "")),
            pilot_comparison_op=str(raw.get("pilot_comparison_op", "")),
            pilot_threshold=float(raw_thresh) if _is_finite_number(raw_thresh) else None,
            pilot_observed_value=float(raw_obs) if _is_finite_number(raw_obs) else None,
            pilot_prereg_path=str(raw.get("pilot_prereg_path", "")),
            pilot_prereg_commit=str(raw.get("pilot_prereg_commit", "")),
            reserve_draw=bool(raw.get("reserve_draw", False)),
            reserve_reason=str(raw.get("reserve_reason", "")),
            balance_checked=bal_checked,
            balance_drop_cu=bal_drop,
            is_booking_test=is_booking,
            schema=str(raw.get("schema", SCHEMA_R6_JOB_RECEIPT)),
        )


@dataclass(frozen=True)
class R6Reservation:
    """Durable pre-`new` budget & slot reservation persisted on disk before starting any VM."""

    reservation_id: str
    job_id: str
    session_index: int
    utc_date: str
    created_utc: str
    lane: str
    slot: str
    compute_pool: str
    reserved_cu: float
    is_pilot: bool
    session_name: str
    pid: int
    allow_reserve_draw: bool = False
    reserve_reason: str = ""
    is_booking_test: bool = False
    schema: str = SCHEMA_R6_RESERVATION

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> R6Reservation:
        slot_key = str(raw["slot"]).strip().lower()
        return cls(
            reservation_id=str(raw["reservation_id"]),
            job_id=str(raw["job_id"]),
            session_index=int(raw["session_index"]),
            utc_date=str(raw["utc_date"]),
            created_utc=str(raw["created_utc"]),
            lane=normalize_lane(str(raw["lane"])),
            slot=slot_key,
            compute_pool=str(raw.get("compute_pool", SLOT_BADGE.get(slot_key, slot_key.upper()))),
            reserved_cu=float(raw["reserved_cu"]),
            is_pilot=bool(raw.get("is_pilot", False)),
            session_name=str(raw["session_name"]),
            pid=int(raw.get("pid", 0)),
            allow_reserve_draw=bool(raw.get("allow_reserve_draw", False)),
            reserve_reason=str(raw.get("reserve_reason", "")),
            is_booking_test=bool(raw.get("is_booking_test", False)),
            schema=str(raw.get("schema", SCHEMA_R6_RESERVATION)),
        )


@dataclass(frozen=True)
class BalanceDeltaCheck:
    """Zero-balance result of comparing post-session account balance drop against booked CU."""

    checked: bool
    halted: bool
    compute_pool: str
    booked_cu: float
    balance_drop_cu: float | None
    allowed_max_drop_cu: float
    halt_reason: str = ""
    halt_kind: str = ""


def evaluate_balance_delta_guard(
    *,
    booked_cu: float,
    balance_before_cu: float | None,
    balance_after_cu: float | None,
    compute_pool: str,
    provision_unavailable: bool = False,
    verdict: str = "",
    teardown_confirmed: bool = True,
) -> BalanceDeltaCheck:
    """Compare live account balance drop against booked CU without ever retaining raw balances.

    Fail-closed:
      - If EITHER pre- or post-session balance is missing, non-finite, or negative,
        returns `checked=False, halted=True, balance_drop_cu=None` so the queue never silently
        skips the guard or confuses an unread balance with a measured `0.0` drop.
      - If measured drop exceeds booked CU + tolerance, returns `checked=True, halted=True`
        (`balance_drop_exceeded`).
      - On an executed billed session (`not provision_unavailable`, `verdict != "NOT_RUN"`,
        `teardown_confirmed=True`, `booked >= R6_ZERO_DROP_HALT_MIN_BOOKED_CU`), if the
        confirmed drop is `<= 0.0`, returns `checked=True, halted=True`
        (`zero_balance_drop_on_billed_run`) so the shared ledger stops all subsequent runs.
        Capacity refusals (`provision_unavailable=True` / `verdict == "NOT_RUN"`) with
        `0.0` balance drop do NOT halt.
    """
    booked = round(max(0.0, float(booked_cu)), 6)
    allowed = round(
        booked + max(R6_BALANCE_DELTA_TOLERANCE_ABS_CU, booked * R6_BALANCE_DELTA_TOLERANCE_REL),
        6,
    )
    before_ok = _is_finite_number(balance_before_cu) and float(balance_before_cu) >= 0.0  # type: ignore[arg-type]
    after_ok = _is_finite_number(balance_after_cu) and float(balance_after_cu) >= 0.0  # type: ignore[arg-type]
    if not (before_ok and after_ok):
        which = (
            "before_and_after"
            if (not before_ok and not after_ok)
            else ("before" if not before_ok else "after")
        )
        reason = f"balance_unreadable_{which}:pool={compute_pool}"
        return BalanceDeltaCheck(
            checked=False,
            halted=True,
            compute_pool=compute_pool,
            booked_cu=booked,
            balance_drop_cu=None,
            allowed_max_drop_cu=allowed,
            halt_reason=reason,
            halt_kind="balance_unreadable",
        )
    drop = round(float(balance_before_cu) - float(balance_after_cu), 6)  # type: ignore[arg-type]
    if drop == 0.0:
        drop = 0.0
    if drop > allowed:
        reason = (
            f"balance_drop_exceeded_booked:pool={compute_pool}:"
            f"drop={drop:.3f}>allowed={allowed:.3f}(booked={booked:.3f})"
        )
        return BalanceDeltaCheck(
            checked=True,
            halted=True,
            compute_pool=compute_pool,
            booked_cu=booked,
            balance_drop_cu=drop,
            allowed_max_drop_cu=allowed,
            halt_reason=reason,
            halt_kind="balance_drop_exceeded",
        )
    is_not_run = bool(provision_unavailable) or (str(verdict or "").strip().upper() == "NOT_RUN")
    if (
        not is_not_run
        and teardown_confirmed
        and booked >= R6_ZERO_DROP_HALT_MIN_BOOKED_CU
        and drop <= 0.0
    ):
        reason = (
            f"zero_balance_drop_on_billed_run:pool={compute_pool}:"
            f"drop={drop:.3f}(booked={booked:.3f})"
        )
        return BalanceDeltaCheck(
            checked=True,
            halted=True,
            compute_pool=compute_pool,
            booked_cu=booked,
            balance_drop_cu=drop,
            allowed_max_drop_cu=allowed,
            halt_reason=reason,
            halt_kind="zero_balance_drop_on_billed_run",
        )
    return BalanceDeltaCheck(
        checked=True,
        halted=False,
        compute_pool=compute_pool,
        booked_cu=booked,
        balance_drop_cu=drop,
        allowed_max_drop_cu=allowed,
        halt_reason="",
        halt_kind="",
    )


def _confirm_stop_with_sessions(
    session: PaidSession,
    stop_outcome: StopOutcome,
    baseline: SlotListing,
) -> tuple[bool, str, tuple[str, ...]]:
    """Confirm teardown via `stop_outcome` AND live `sessions` listing (fail-closed)."""
    found = session.listing()
    known = baseline.unnamed | set(baseline.endpoints.values())
    if not stop_outcome.confirmed:
        strangers: tuple[str, ...] = (
            tuple(sorted(found.unnamed - known)) if found is not None else ()
        )
        return False, stop_outcome.detail or "stop_unconfirmed", strangers
    if found is None:
        return False, f"{stop_outcome.detail}, post-stop sessions listing failed", ()
    if session.name.lower() in found.endpoints:
        return False, f"{stop_outcome.detail}, session still listed in sessions", ()
    strangers = tuple(sorted(found.unnamed - known))
    if strangers:
        return (
            False,
            f"{stop_outcome.detail}, new unnamed machine(s) listed: {', '.join(strangers)}",
            strangers,
        )
    return True, stop_outcome.detail, ()


def _merge_halt_details(
    existing: dict[str, Any] | None,
    incoming: dict[str, Any] | None,
) -> dict[str, Any]:
    """Losslessly merge zero-PII halt metadata across concurrent processes/slots."""
    a = dict(existing or {})
    b = dict(incoming or {})
    kinds = sorted(
        {str(k) for k in a.get("kinds", []) if str(k) in VALID_HALT_KINDS}
        | {str(k) for k in b.get("kinds", []) if str(k) in VALID_HALT_KINDS}
    )
    slots = sorted(
        {str(s).strip().lower() for s in a.get("affected_slots", []) if str(s).strip().lower() in PER_SLOT_RESERVE_FLOOR_CU}
        | {str(s).strip().lower() for s in b.get("affected_slots", []) if str(s).strip().lower() in PER_SLOT_RESERVE_FLOOR_CU}
    )
    seen_sess: dict[tuple[str, str], dict[str, Any]] = {}
    for src in (a.get("unconfirmed_sessions", []), b.get("unconfirmed_sessions", [])):
        if not isinstance(src, list):
            continue
        for item in src:
            if not isinstance(item, dict):
                continue
            sk = str(item.get("slot", "")).strip().lower()
            sn = str(item.get("session_name", "")).strip().lower()
            if sk not in PER_SLOT_RESERVE_FLOOR_CU or not sn:
                continue
            eps = sorted(
                {str(e).strip().lower() for e in item.get("unnamed_endpoints", []) if str(e).strip()}
            )
            key = (sk, sn)
            if key in seen_sess:
                prev_eps = set(seen_sess[key].get("unnamed_endpoints", []))
                seen_sess[key]["unnamed_endpoints"] = sorted(prev_eps | set(eps))
            else:
                seen_sess[key] = {
                    "slot": sk,
                    "session_name": sn,
                    "unnamed_endpoints": eps,
                    "path": str(item.get("path", "")).strip() or "unknown",
                }
    unconf_list = [seen_sess[k] for k in sorted(seen_sess)]
    halted_utc = str(b.get("halted_utc") or a.get("halted_utc") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    if not kinds and not slots and not unconf_list:
        return {}
    return {
        "kinds": kinds,
        "affected_slots": slots,
        "unconfirmed_sessions": unconf_list,
        "halted_utc": halted_utc,
    }


def _build_halt_payload(
    *,
    slot_key: str,
    pool_label: str,
    session_name: str,
    path_tag: str,
    stop_confirmed: bool,
    unnamed_endpoints: Sequence[str] = (),
    delta_check: BalanceDeltaCheck | None = None,
) -> tuple[str, dict[str, Any]]:
    """Construct zero-PII halt reason and structured halt metadata for ledger persistence."""
    kinds: list[str] = []
    reason_parts: list[str] = []
    unconfirmed_sessions: list[dict[str, Any]] = []
    clean_eps = sorted({str(e).strip().lower() for e in unnamed_endpoints if str(e).strip()})

    if not stop_confirmed:
        kinds.append("unconfirmed_stop")
        unconfirmed_sessions.append(
            {
                "slot": slot_key,
                "session_name": session_name,
                "unnamed_endpoints": clean_eps,
                "path": path_tag,
            }
        )
        part = f"unconfirmed_stop:path={path_tag}:pool={pool_label}:slot={slot_key}:session={session_name}"
        if clean_eps:
            part += f":unnamed={','.join(clean_eps)}"
        reason_parts.append(part)

    if delta_check is not None and delta_check.halted:
        if delta_check.halt_kind in VALID_HALT_KINDS:
            kinds.append(delta_check.halt_kind)
        else:
            kinds.append("balance_unreadable" if not delta_check.checked else "balance_drop_exceeded")
        base_r = delta_check.halt_reason or f"balance_guard_halted:pool={pool_label}"
        if f"slot={slot_key}" not in base_r:
            base_r = f"{base_r}:slot={slot_key}"
        reason_parts.append(base_r)

    reason = "; ".join(reason_parts) or f"queue_halted:pool={pool_label}:slot={slot_key}"
    details = _merge_halt_details(
        {},
        {
            "kinds": kinds or ["manual"],
            "affected_slots": [slot_key],
            "unconfirmed_sessions": unconfirmed_sessions,
            "halted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    assert_zero_pii(reason, context="r6_halt_reason")
    assert_zero_pii(json.dumps(details, sort_keys=True), context="r6_halt_details")
    return reason, details


REQUIRED_RECEIPT_FIELDS: tuple[str, ...] = (
    "commit",
    "seed",
    "input_hash",
    "machine_type",
    "minutes",
    "units",
    "result",
    "verdict",
    "compute_pool",
    "lane",
    "balance_checked",
    "balance_drop_cu",
    "is_booking_test",
)


def validate_r6_receipt(
    receipt: R6JobReceipt | dict[str, Any],
    *,
    allow_legacy_v1: bool = False,
    allow_legacy_v2: bool = False,
) -> list[str]:
    """Fail-closed validation of a Round-6 per-job receipt."""
    doc = receipt.to_dict() if isinstance(receipt, R6JobReceipt) else dict(receipt)
    errs: list[str] = []

    rec_schema = doc.get("schema")
    is_legacy_v1 = bool(allow_legacy_v1 and rec_schema == SCHEMA_R6_JOB_RECEIPT_V1)
    is_legacy_v2 = bool(allow_legacy_v2 and rec_schema == SCHEMA_R6_JOB_RECEIPT_V2)
    is_legacy_drop_exempt = bool(is_legacy_v1 or is_legacy_v2)

    for req in REQUIRED_RECEIPT_FIELDS:
        if req not in doc:
            if req == "balance_checked" and is_legacy_v1:
                continue
            if req == "balance_drop_cu" and is_legacy_drop_exempt:
                continue
            if req == "is_booking_test" and is_legacy_drop_exempt:
                continue
            errs.append(f"missing_receipt_field:{req}")

    if rec_schema != SCHEMA_R6_JOB_RECEIPT and not is_legacy_drop_exempt:
        errs.append(f"invalid_receipt_schema:{rec_schema!r}")
    if doc.get("kernel_authority") != 0:
        errs.append(f"nonzero_kernel_authority:{doc.get('kernel_authority')!r}")
    if doc.get("epistemic_label") not in VALID_EPISTEMIC_LABELS:
        errs.append(f"invalid_epistemic_label:{doc.get('epistemic_label')!r}")

    pool = str(doc.get("compute_pool", ""))
    if pool not in VALID_COMPUTE_POOL_LABELS:
        errs.append(f"invalid_compute_pool:{pool!r} (must be U1, U2, or U3)")

    lane = normalize_lane(str(doc.get("lane", "")))
    if lane not in R6_WORK_LANES and lane != R6_RESERVE_LANE:
        errs.append(f"invalid_receipt_lane:{doc.get('lane')!r}")

    commit = doc.get("commit")
    if (
        not isinstance(commit, str)
        or not commit.strip()
        or commit.strip().lower() in _FORBIDDEN_COMMIT_PLACEHOLDERS
        or any(ch.isspace() for ch in commit.strip())
    ):
        errs.append("empty_or_placeholder_commit")

    seed = doc.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        errs.append(f"invalid_seed:{seed!r}")

    ihash = str(doc.get("input_hash", ""))
    if not _SHA256_HEX_RE.match(ihash):
        errs.append(f"invalid_input_hash:{ihash!r}")

    is_booking = doc.get("is_booking_test", False if is_legacy_drop_exempt else None)
    if not isinstance(is_booking, bool):
        errs.append(f"invalid_is_booking_test:{is_booking!r}")
    if is_booking is True and doc.get("is_pilot") is True:
        errs.append("booking_test_cannot_be_pilot")

    mtype = normalize_sku(str(doc.get("machine_type", "")))
    allowed_receipt_skus = (
        (R6_FP32_ALLOWED_SKUS | R6_BOOKING_TEST_ALLOWED_SKUS)
        if is_booking is True
        else R6_FP32_ALLOWED_SKUS
    )
    if mtype not in allowed_receipt_skus:
        errs.append(f"invalid_machine_type:{doc.get('machine_type')!r}")

    prec = str(doc.get("precision", "")).strip().lower()
    if prec not in VALID_PRECISIONS:
        errs.append(f"invalid_receipt_precision:{doc.get('precision')!r}")
    elif prec == PRECISION_FP64 and mtype not in R6_FP64_ALLOWED_SKUS:
        errs.append(f"fp64_receipt_sku_violation:{mtype}")

    minutes = doc.get("minutes")
    if not _is_finite_number(minutes) or float(minutes) < 0.0:
        errs.append(f"invalid_minutes:{minutes!r}")

    units = doc.get("units")
    if not _is_finite_number(units) or float(units) < 0.0:
        errs.append(f"invalid_units:{units!r}")

    res_obj = doc.get("result")
    if not isinstance(res_obj, dict):
        errs.append("result_must_be_dict")

    verdict = str(doc.get("verdict", ""))
    if verdict not in VALID_RECEIPT_VERDICTS:
        errs.append(f"invalid_verdict:{verdict!r}")
    if is_booking is True and verdict == "GO":
        errs.append("booking_test_cannot_have_go_verdict")

    if (
        not is_legacy_v1
        and isinstance(res_obj, dict)
        and res_obj.get("provision_unavailable") is True
        and doc.get("teardown_confirmed") is True
    ):
        if verdict != "NOT_RUN":
            errs.append(f"provision_unavailable_must_use_not_run_verdict:{verdict!r}")

    if doc.get("reserve_draw") is True:
        r_reason = doc.get("reserve_reason", "")
        if not isinstance(r_reason, str) or not r_reason.strip():
            errs.append("reserve_draw_reason_required")

    if doc.get("is_pilot") is True:
        reg = PilotRegistration(
            lane=lane,
            question=str(doc.get("pilot_question", "")),
            go_criterion=str(doc.get("pilot_go_criterion", "")),
            stop_criterion=str(doc.get("pilot_stop_criterion", "")),
            metric_name=str(doc.get("pilot_metric_name", "")),
            comparison_op=str(doc.get("pilot_comparison_op", "")),
            threshold=doc.get("pilot_threshold"),
            prereg_path=str(doc.get("pilot_prereg_path", "")),
            prereg_commit=str(doc.get("pilot_prereg_commit", "")),
        )
        if not is_legacy_v1:
            pilot_reg_errs = reg.validate()
            if pilot_reg_errs:
                errs.extend(f"pilot_receipt_incomplete:{e}" for e in pilot_reg_errs)
        if verdict == "GO":
            passed, observed, detail = evaluate_pilot_quantitative_gate(
                reg, res_obj if isinstance(res_obj, dict) else {}
            )
            if not passed:
                errs.append(f"pilot_go_quantitative_gate_failed:{detail}")
            elif _is_finite_number(doc.get("pilot_observed_value")) and observed is not None:
                if float(doc["pilot_observed_value"]) != observed:
                    errs.append("pilot_observed_value_mismatch")

    streams = doc.get("telemetry_streams_opened", 1)
    if isinstance(streams, bool) or not isinstance(streams, int) or streams < 0 or streams > 1:
        errs.append(f"invalid_telemetry_stream_count:{streams!r}")

    bal_chk = doc.get("balance_checked")
    if not isinstance(bal_chk, bool):
        errs.append(f"invalid_balance_checked:{bal_chk!r}")

    bal_drop = doc.get("balance_drop_cu")
    if bal_drop is not None and not _is_finite_number(bal_drop):
        errs.append(f"invalid_balance_drop_cu:{bal_drop!r}")
    if not is_legacy_drop_exempt and bal_chk is True and not _is_finite_number(bal_drop):
        errs.append("balance_checked_requires_numeric_balance_drop_cu")

    errs.extend(_walk_forbidden_keys(doc))
    serialized = json.dumps(doc, sort_keys=True, ensure_ascii=True)
    pii = find_pii_or_local_paths(serialized)
    if pii:
        errs.append(f"receipt_pii_detected:{pii[0]}")
    return errs


def assert_valid_r6_receipt(
    receipt: R6JobReceipt | dict[str, Any],
    *,
    allow_legacy_v1: bool = False,
    allow_legacy_v2: bool = False,
) -> None:
    errs = validate_r6_receipt(
        receipt,
        allow_legacy_v1=allow_legacy_v1,
        allow_legacy_v2=allow_legacy_v2,
    )
    if errs:
        raise R6ReceiptValidationError(f"Invalid Round-6 GPU receipt: {'; '.join(errs)}")


def build_minimal_spend_receipt(
    *,
    job: R6JobSpec,
    session_index: int,
    utc_date: str,
    compute_pool: str,
    commit: str,
    input_hash: str,
    machine_type: str,
    precision: str,
    minutes: float,
    units: float,
    session_name: str,
    teardown_confirmed: bool,
    telemetry_streams_opened: int,
    validation_errors: Sequence[str],
    balance_checked: bool = False,
    balance_drop_cu: float | None = None,
    verdict_override: str | None = None,
    extra_flags: dict[str, Any] | None = None,
) -> R6JobReceipt:
    """Construct a guaranteed zero-PII minimal spend receipt so spent units are NEVER lost."""
    clean_codes = sanitize_validation_errors(validation_errors)
    clean_reason = ""
    if job.allow_reserve_draw:
        raw_reason = (job.reserve_reason or "").strip()
        if raw_reason and not find_pii_or_local_paths(raw_reason):
            clean_reason = raw_reason
        else:
            clean_reason = "reserve_draw_reason_redacted"
    result_body: dict[str, Any] = {}
    if clean_codes:
        result_body["receipt_validation_failed"] = True
        result_body["validation_error_codes"] = clean_codes
    if extra_flags:
        for k, v in extra_flags.items():
            if str(k).strip().lower() not in FORBIDDEN_RECEIPT_KEYS and not find_pii_or_local_paths(
                json.dumps({k: v}, sort_keys=True)
            ):
                result_body[k] = v
    if not teardown_confirmed:
        safe_verdict = "ABORTED"
    elif verdict_override == "NOT_RUN":
        safe_verdict = "NOT_RUN"
    else:
        safe_verdict = "FAILED"
    safe_label = (
        job.epistemic_label if job.epistemic_label in VALID_EPISTEMIC_LABELS else "computed_not_proved"
    )
    safe_streams = max(0, min(1, int(telemetry_streams_opened)))
    p_question = ""
    p_go = ""
    p_stop = ""
    p_metric = ""
    p_op = ""
    p_thresh: float | None = None
    p_prereg_path = ""
    p_prereg_commit = ""
    if job.is_pilot and job.pilot_registration is not None:
        reg = job.pilot_registration
        p_question = reg.question.strip()
        p_go = reg.go_criterion.strip()
        p_stop = reg.stop_criterion.strip()
        p_metric = reg.metric_name.strip()
        p_op = reg.comparison_op
        p_thresh = float(reg.threshold) if _is_finite_number(reg.threshold) else None
        p_prereg_path = reg.prereg_path.strip()
        p_prereg_commit = reg.prereg_commit.strip()
    safe_drop: float | None = None
    if _is_finite_number(balance_drop_cu):
        safe_drop = round(float(balance_drop_cu), 6)  # type: ignore[arg-type]
        if safe_drop == 0.0:
            safe_drop = 0.0
    minimal = R6JobReceipt(
        job_id=job.job_id,
        session_index=session_index,
        utc_date=utc_date,
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        lane=normalize_lane(job.lane),
        compute_pool=compute_pool,
        is_pilot=job.is_pilot,
        commit=commit,
        seed=int(job.seed),
        input_hash=input_hash,
        machine_type=normalize_sku(machine_type),
        precision=str(precision).strip().lower(),
        minutes=round(max(0.0, float(minutes)), 4),
        units=round(max(0.0, float(units)), 6),
        result=result_body,
        verdict=safe_verdict,
        session_name=session_name,
        teardown_confirmed=bool(teardown_confirmed),
        telemetry_streams_opened=safe_streams,
        epistemic_label=safe_label,
        kernel_authority=KERNEL_AUTHORITY,
        pilot_question=p_question,
        pilot_go_criterion=p_go,
        pilot_stop_criterion=p_stop,
        pilot_metric_name=p_metric,
        pilot_comparison_op=p_op,
        pilot_threshold=p_thresh,
        pilot_prereg_path=p_prereg_path,
        pilot_prereg_commit=p_prereg_commit,
        reserve_draw=bool(job.allow_reserve_draw),
        reserve_reason=clean_reason,
        balance_checked=bool(balance_checked),
        balance_drop_cu=safe_drop,
        is_booking_test=bool(job.is_booking_test),
    )
    assert_valid_r6_receipt(minimal)
    return minimal


# ---------------------------------------------------------------------------
# Telemetry Stream Contract (Exactly ONE stream per run, U1|U2|U3 only, Zero PII)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TelemetryStreamSpec:
    compute_pool: str  # strictly "U1" | "U2" | "U3"
    room: str
    target_label: str
    stream_enabled: bool
    stream_count: int


def build_telemetry_spec(
    *,
    slot: str,
    lane: str,
    job_id: str,
    sku: str,
    room: str = "lab",
    stream_enabled: bool = True,
) -> TelemetryStreamSpec:
    """Build and zero-PII verify a single telemetry stream spec labelled ONLY U1, U2, or U3."""
    slot_key = str(slot or "").strip().lower()
    pool_label = SLOT_BADGE.get(slot_key, str(slot or "").strip())
    if pool_label not in VALID_COMPUTE_POOL_LABELS:
        raise R6TelemetryViolationError(
            f"Telemetry pool label MUST be U1, U2, or U3; got {slot!r}"
        )
    if room not in ALLOWED_ROOMS:
        raise R6TelemetryViolationError(
            f"Invalid telemetry room {room!r}; allowed: {ALLOWED_ROOMS}"
        )
    ln = normalize_lane(lane)
    sk = normalize_sku(sku)
    safe_job = _SAFE_SLUG_RE.sub("-", str(job_id or "job").strip().lower()).strip("-")[:32] or "job"
    target_label = f"{pool_label} {ln} {sk.upper()} {safe_job}"

    spec = TelemetryStreamSpec(
        compute_pool=pool_label,
        room=room,
        target_label=target_label,
        stream_enabled=bool(stream_enabled),
        stream_count=1 if stream_enabled else 0,
    )
    serialized = json.dumps(dataclasses.asdict(spec), sort_keys=True)
    pii = find_pii_or_local_paths(serialized)
    if pii:
        raise R6TelemetryViolationError(f"Telemetry spec contains PII/local path: {pii[:3]}")
    return spec


class SingleTelemetryStreamGuard:
    """Enforces strictly <= 1 telemetry stream per `(job_id, session_index)` run."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._opened_runs: dict[tuple[str, int], TelemetryStreamSpec] = {}

    def acquire(self, run_key: tuple[str, int], spec: TelemetryStreamSpec) -> None:
        if spec.compute_pool not in VALID_COMPUTE_POOL_LABELS:
            raise R6TelemetryViolationError(
                f"Invalid telemetry compute_pool {spec.compute_pool!r}; expected U1|U2|U3"
            )
        if spec.stream_count < 0 or spec.stream_count > 1:
            raise R6TelemetryViolationError(
                f"Expected at most 1 telemetry stream per run, got {spec.stream_count}"
            )
        if not spec.stream_enabled:
            return
        with self._lock:
            if run_key in self._opened_runs:
                raise R6TelemetryViolationError(
                    f"Duplicate telemetry stream forbidden for run {run_key!r}"
                )
            self._opened_runs[run_key] = spec

    def opened_count(self, run_key: tuple[str, int]) -> int:
        with self._lock:
            return 1 if run_key in self._opened_runs else 0


# ---------------------------------------------------------------------------
# Checkpoint Persistence (SHA-256 Verified Multi-Session Continuation)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class R6CheckpointState:
    job_id: str
    lane: str
    status: str  # PENDING | RUNNING | CHECKPOINTED | COMPLETED | GO | STOP | FAILED | ABORTED
    sessions_completed: int = 0
    max_sessions: int = 1
    cumulative_units: float = 0.0
    cumulative_minutes: float = 0.0
    last_slot: str | None = None
    last_machine_type: str | None = None
    checkpoint_payload: dict[str, Any] = field(default_factory=dict)
    checkpoint_sha256: str = ""
    updated_utc: str = ""
    schema: str = SCHEMA_R6_CHECKPOINT

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def save_checkpoint_state(path: Path, state: R6CheckpointState) -> R6CheckpointState:
    """Persist a SHA-256 verified, zero-PII job checkpoint atomically."""
    if not isinstance(state.checkpoint_payload, dict):
        raise R6CheckpointError("checkpoint_payload must be a JSON object")
    digest = compute_canonical_sha256(state.checkpoint_payload)
    stamped = dataclasses.replace(
        state,
        lane=normalize_lane(state.lane),
        checkpoint_sha256=digest,
        updated_utc=state.updated_utc or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        schema=SCHEMA_R6_CHECKPOINT,
    )
    payload_text = json.dumps(stamped.to_dict(), indent=2, sort_keys=True) + "\n"
    assert_zero_pii(payload_text, context="r6_checkpoint_state")
    bad_keys = _walk_forbidden_keys(stamped.to_dict())
    if bad_keys:
        raise R6CheckpointError(f"Forbidden key in checkpoint state: {bad_keys[:3]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp_path.write_text(payload_text, encoding="utf-8", newline="\n")
    os.replace(tmp_path, path)
    return stamped


def load_checkpoint_state(path: Path) -> R6CheckpointState:
    """Load and verify a persisted Round-6 job checkpoint (fail-closed on hash mismatch)."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != SCHEMA_R6_CHECKPOINT:
        raise R6CheckpointError(f"Unexpected checkpoint schema: {doc.get('schema')!r}")
    payload = doc.get("checkpoint_payload", {})
    if not isinstance(payload, dict):
        raise R6CheckpointError("checkpoint_payload must be a dict")
    recorded_sha = str(doc.get("checkpoint_sha256", ""))
    expected_sha = compute_canonical_sha256(payload)
    if expected_sha != recorded_sha:
        raise R6CheckpointError(
            f"Checkpoint integrity SHA-256 mismatch for {doc.get('job_id')!r}: "
            f"expected {expected_sha}, recorded {recorded_sha}"
        )
    return R6CheckpointState(
        job_id=str(doc["job_id"]),
        lane=normalize_lane(str(doc["lane"])),
        status=str(doc["status"]),
        sessions_completed=int(doc.get("sessions_completed", 0)),
        max_sessions=int(doc.get("max_sessions", 1)),
        cumulative_units=float(doc.get("cumulative_units", 0.0)),
        cumulative_minutes=float(doc.get("cumulative_minutes", 0.0)),
        last_slot=doc.get("last_slot"),
        last_machine_type=doc.get("last_machine_type"),
        checkpoint_payload=payload,
        checkpoint_sha256=recorded_sha,
        updated_utc=str(doc.get("updated_utc", "")),
        schema=SCHEMA_R6_CHECKPOINT,
    )


# ---------------------------------------------------------------------------
# Cross-Process File-Locked Append-Only Round-6 Spend Ledger (MUST FIX 2)
# ---------------------------------------------------------------------------
class R6SpendLedger:
    """Append-only, `fcntl.flock`-locked Round-6 GPU CU spend, reservation & pilot ledger.

    Persists committed receipts (append-only), active pre-`new` reservations (so concurrent
    processes and crash recovery always see reserved CU and busy slots), and fail-closed
    queue halt state — strictly with zero PII and zero live account balances.
    """

    def __init__(
        self,
        path: Path | None = None,
        receipts: Iterable[R6JobReceipt] = (),
        reservations: Iterable[R6Reservation] = (),
    ) -> None:
        self.path = Path(path) if path is not None else None
        self._mem_lock = threading.RLock()
        self._receipts: list[R6JobReceipt] = []
        self._reservations: list[R6Reservation] = []
        self._halted: bool = False
        self._halt_reason: str = ""
        self._halt_details: dict[str, Any] = {}
        self._unhalt_history: list[dict[str, Any]] = []
        for r in receipts:
            assert_valid_r6_receipt(r)
            self._receipts.append(r)
        for res in reservations:
            self._reservations.append(res)
        if self.path is not None and self.path.is_file():
            with self.locked():
                self.reload_unlocked()

    @classmethod
    def open_canonical(cls) -> R6SpendLedger:
        """Open the single canonical Round-6 GPU spend ledger outside all repositories."""
        return cls(canonical_r6_ledger_path())

    @contextlib.contextmanager
    def locked(self) -> Iterator[None]:
        """Acquire intra-process thread lock and cross-process OS `fcntl.flock` on `<ledger>.lock`."""
        if self.path is None:
            with self._mem_lock:
                yield
            return
        resolved_key = str(self.path.resolve())
        tlock = _get_ledger_thread_lock(resolved_key)
        depth_key = (resolved_key, threading.get_ident())
        with tlock:
            depth = _LEDGER_LOCK_DEPTH.get(depth_key, 0)
            if depth > 0:
                _LEDGER_LOCK_DEPTH[depth_key] = depth + 1
                try:
                    yield
                finally:
                    _LEDGER_LOCK_DEPTH[depth_key] = depth
                return
            lock_path = self.path.parent / (self.path.name + ".lock")
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                _LEDGER_LOCK_DEPTH[depth_key] = 1
                try:
                    yield
                finally:
                    _LEDGER_LOCK_DEPTH.pop(depth_key, None)
                    fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    @staticmethod
    def _read_ledger_doc(
        path: Path,
    ) -> tuple[
        list[R6JobReceipt],
        list[R6Reservation],
        bool,
        str,
        dict[str, Any],
        list[dict[str, Any]],
    ]:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("schema") != SCHEMA_R6_QUEUE_LEDGER:
            raise ValueError(f"Unexpected R6 spend ledger schema: {doc.get('schema')!r}")
        raw_rows = doc.get("receipts", [])
        if not isinstance(raw_rows, list):
            raise ValueError("R6 spend ledger 'receipts' must be a list")
        out_receipts: list[R6JobReceipt] = []
        for row in raw_rows:
            if (
                isinstance(row, dict)
                and row.get("schema", SCHEMA_R6_JOB_RECEIPT) == SCHEMA_R6_JOB_RECEIPT
                and "balance_drop_cu" not in row
            ):
                raise R6ReceiptValidationError(
                    "Invalid Round-6 GPU receipt: missing_receipt_field:balance_drop_cu"
                )
            rec = R6JobReceipt.from_dict(row)
            assert_valid_r6_receipt(
                rec,
                allow_legacy_v1=(rec.schema == SCHEMA_R6_JOB_RECEIPT_V1),
                allow_legacy_v2=(rec.schema == SCHEMA_R6_JOB_RECEIPT_V2),
            )
            out_receipts.append(rec)

        raw_res = doc.get("reservations", [])
        if not isinstance(raw_res, list):
            raise ValueError("R6 spend ledger 'reservations' must be a list")
        out_res = [R6Reservation.from_dict(r) for r in raw_res]

        halted = bool(doc.get("halted", False))
        halt_reason = str(doc.get("halt_reason", ""))
        raw_details = doc.get("halt_details", {})
        if not isinstance(raw_details, dict):
            raise ValueError("R6 spend ledger 'halt_details' must be a dict")
        halt_details = _merge_halt_details({}, raw_details) if raw_details else {}
        raw_unhalt = doc.get("unhalt_history", [])
        if not isinstance(raw_unhalt, list):
            raise ValueError("R6 spend ledger 'unhalt_history' must be a list")
        unhalt_history = [dict(u) for u in raw_unhalt if isinstance(u, dict)]
        return out_receipts, out_res, halted, halt_reason, halt_details, unhalt_history

    def reload_unlocked(self) -> None:
        """Re-read on-disk ledger state; caller MUST hold `self.locked()`."""
        if self.path is None or not self.path.is_file():
            return
        receipts, reservations, halted, halt_reason, halt_details, unhalt_history = (
            self._read_ledger_doc(self.path)
        )
        self._receipts = receipts
        self._reservations = reservations
        self._halted = halted
        self._halt_reason = halt_reason
        self._halt_details = halt_details
        self._unhalt_history = unhalt_history

    def reload(self) -> None:
        """Acquire OS file lock and re-read on-disk ledger state."""
        with self.locked():
            self.reload_unlocked()

    def _merge_on_disk_unlocked(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        (
            on_disk_rec,
            on_disk_res,
            on_disk_halted,
            on_disk_reason,
            on_disk_details,
            on_disk_unhalt,
        ) = self._read_ledger_doc(self.path)
        known_json = [json.dumps(r.to_dict(), sort_keys=True) for r in self._receipts]
        disk_json = [json.dumps(r.to_dict(), sort_keys=True) for r in on_disk_rec]
        merged = merge_ledger_rows(disk_json, known_json)
        self._receipts = [R6JobReceipt.from_dict(json.loads(s)) for s in merged]
        # On-disk reservations, halt state & unhalt audit log are authoritative across processes
        self._reservations = list(on_disk_res)
        self._halted = on_disk_halted
        self._halt_reason = on_disk_reason
        self._halt_details = dict(on_disk_details)
        known_uh = [json.dumps(u, sort_keys=True) for u in self._unhalt_history]
        disk_uh = [json.dumps(u, sort_keys=True) for u in on_disk_unhalt]
        self._unhalt_history = [json.loads(s) for s in merge_ledger_rows(disk_uh, known_uh)]

    @property
    def receipts(self) -> tuple[R6JobReceipt, ...]:
        return tuple(self._receipts)

    @property
    def reservations(self) -> tuple[R6Reservation, ...]:
        return tuple(self._reservations)

    @property
    def halted(self) -> bool:
        return self._halted

    @property
    def halt_reason(self) -> str:
        return self._halt_reason

    @property
    def halt_details(self) -> dict[str, Any]:
        return dict(self._halt_details)

    @property
    def unhalt_history(self) -> tuple[dict[str, Any], ...]:
        return tuple(dict(u) for u in self._unhalt_history)

    def total_cu_spent(self) -> float:
        return round(sum(r.units for r in self._receipts), 6)

    def total_cu_reserved(self) -> float:
        return round(sum(res.reserved_cu for res in self._reservations), 6)

    def day_cu_spent(self, utc_date: str | None = None) -> float:
        target = utc_date or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        return round(sum(r.units for r in self._receipts if r.utc_date == target), 6)

    def day_cu_reserved(self, utc_date: str | None = None) -> float:
        target = utc_date or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        return round(sum(res.reserved_cu for res in self._reservations if res.utc_date == target), 6)

    def lane_cu_spent(self, lane: str) -> float:
        ln = normalize_lane(lane)
        return round(sum(r.units for r in self._receipts if r.lane == ln), 6)

    def lane_cu_reserved(self, lane: str) -> float:
        ln = normalize_lane(lane)
        return round(sum(res.reserved_cu for res in self._reservations if res.lane == ln), 6)

    def lane_pilot_cu_spent(self, lane: str) -> float:
        ln = normalize_lane(lane)
        return round(
            sum(r.units for r in self._receipts if r.lane == ln and r.is_pilot and not r.is_booking_test),
            6,
        )

    def lane_pilot_cu_reserved(self, lane: str) -> float:
        ln = normalize_lane(lane)
        return round(
            sum(
                res.reserved_cu
                for res in self._reservations
                if res.lane == ln and res.is_pilot and not res.is_booking_test
            ),
            6,
        )

    def slot_cu_reserved(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for res in self._reservations:
            out[res.slot] = round(out.get(res.slot, 0.0) + res.reserved_cu, 6)
        return out

    def reserved_slots(self) -> frozenset[str]:
        return frozenset(res.slot for res in self._reservations)

    def reserve_cu_drawn(self, *, include_reservations: bool = False) -> float:
        """Compute cumulative CU drawn from the `reserve` row across direct + overflow spend."""
        direct = self.lane_cu_spent(R6_RESERVE_LANE)
        overflow = sum(
            max(0.0, self.lane_cu_spent(ln) - R6_LANE_CEILINGS_CU[ln])
            for ln in R6_WORK_LANES
        )
        if not include_reservations:
            return round(direct + overflow, 6)
        direct_all = direct + self.lane_cu_reserved(R6_RESERVE_LANE)
        overflow_all = sum(
            max(
                0.0,
                (self.lane_cu_spent(ln) + self.lane_cu_reserved(ln)) - R6_LANE_CEILINGS_CU[ln],
            )
            for ln in R6_WORK_LANES
        )
        return round(direct_all + overflow_all, 6)

    def has_passing_pilot(self, lane: str) -> bool:
        """Return True strictly when a validated quantitative GO pilot receipt (`<= 10 CU`) exists."""
        ln = normalize_lane(lane)
        if ln not in R6_WORK_LANES:
            return False
        if self.lane_pilot_cu_spent(ln) > R6_PILOT_MAX_CU:
            return False
        for r in self._receipts:
            if r.is_booking_test or r.machine_type not in R6_FP32_ALLOWED_SKUS:
                continue
            if not (r.lane == ln and r.is_pilot and r.verdict == "GO" and r.units <= R6_PILOT_MAX_CU):
                continue
            reg = PilotRegistration(
                lane=ln,
                question=r.pilot_question,
                go_criterion=r.pilot_go_criterion,
                stop_criterion=r.pilot_stop_criterion,
                metric_name=r.pilot_metric_name,
                comparison_op=r.pilot_comparison_op,
                threshold=r.pilot_threshold,
            )
            passed, _obs, _detail = evaluate_pilot_quantitative_gate(reg, r.result)
            if passed:
                return True
        return False

    def append(self, receipt: R6JobReceipt) -> None:
        assert_valid_r6_receipt(receipt)
        with self.locked():
            self._merge_on_disk_unlocked()
            self._receipts.append(receipt)
            self.save_unlocked()

    def add_reservation_unlocked(self, reservation: R6Reservation) -> None:
        """Persist a pre-`new` reservation to disk; caller MUST hold `self.locked()`."""
        if not _is_finite_number(reservation.reserved_cu) or reservation.reserved_cu <= 0.0:
            raise ValueError(f"Invalid reservation CU: {reservation.reserved_cu!r}")
        if self.path is not None and self.path.is_file():
            self.reload_unlocked()
        if any(r.reservation_id == reservation.reservation_id for r in self._reservations):
            raise R6QueueError(f"Duplicate reservation id: {reservation.reservation_id!r}")
        self._reservations.append(reservation)
        self.save_unlocked()

    def add_reservation(self, reservation: R6Reservation) -> None:
        with self.locked():
            self.add_reservation_unlocked(reservation)

    def _apply_halt_unlocked(
        self,
        reason: str,
        halt_details: dict[str, Any] | None = None,
    ) -> None:
        clean = str(reason or "").strip() or "queue_halted"
        assert_zero_pii(clean, context="r6_halt_reason")
        if halt_details:
            assert_zero_pii(json.dumps(halt_details, sort_keys=True), context="r6_halt_details")
        if self._halted and self._halt_reason:
            if clean not in self._halt_reason:
                self._halt_reason = f"{self._halt_reason}; {clean}"
        else:
            self._halt_reason = clean
        self._halted = True
        self._halt_details = _merge_halt_details(self._halt_details, halt_details)

    def settle_reservation(
        self,
        reservation_id: str,
        *,
        receipt: R6JobReceipt,
        halt_reason: str | None = None,
        halt_details: dict[str, Any] | None = None,
    ) -> None:
        """Atomically book `receipt` (and optional halt state) and remove `reservation_id`."""
        assert_valid_r6_receipt(receipt)
        with self.locked():
            self._merge_on_disk_unlocked()
            self._receipts.append(receipt)
            self._reservations = [
                r for r in self._reservations if r.reservation_id != reservation_id
            ]
            if halt_reason:
                self._apply_halt_unlocked(halt_reason, halt_details)
            self.save_unlocked()

    def cancel_unused_reservation(self, reservation_id: str) -> None:
        """Release a reservation ONLY when `PaidSession.new` was never attempted (0 spend)."""
        with self.locked():
            if self.path is not None and self.path.is_file():
                self.reload_unlocked()
            self._reservations = [
                r for r in self._reservations if r.reservation_id != reservation_id
            ]
            self.save_unlocked()

    def halt(
        self,
        reason: str,
        *,
        halt_details: dict[str, Any] | None = None,
    ) -> None:
        """Persist fail-closed queue halt state across all processes sharing this ledger."""
        clean = str(reason or "").strip() or "queue_halted"
        assert_zero_pii(clean, context="r6_halt_reason")
        with self.locked():
            if self.path is not None and self.path.is_file():
                self.reload_unlocked()
            self._apply_halt_unlocked(clean, halt_details)
            self.save_unlocked()

    def _clear_halt_after_verification_unlocked(
        self,
        *,
        audit_entry: dict[str, Any],
    ) -> None:
        """Clear halt ONLY after `unhalt_ledger` has verified live `sessions` under lock."""
        assert_zero_pii(json.dumps(audit_entry, sort_keys=True), context="r6_unhalt_audit")
        self._halted = False
        self._halt_reason = ""
        self._halt_details = {}
        self._unhalt_history.append(dict(audit_entry))
        self.save_unlocked()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_R6_QUEUE_LEDGER,
            "append_only": True,
            "kernel_authority": KERNEL_AUTHORITY,
            "total_cu_cap": R6_TOTAL_CU_CAP,
            "max_cu_per_session": R6_MAX_CU_PER_SESSION,
            "max_minutes_per_session": R6_MAX_MINUTES_PER_SESSION,
            "max_cu_per_day": R6_MAX_CU_PER_DAY,
            "pilot_max_cu": R6_PILOT_MAX_CU,
            "lane_ceilings_cu": dict(R6_LANE_CEILINGS_CU),
            "total_cu_spent": self.total_cu_spent(),
            "total_cu_reserved": self.total_cu_reserved(),
            "receipt_count": len(self._receipts),
            "active_reservation_count": len(self._reservations),
            "halted": self._halted,
            "halt_reason": self._halt_reason,
            "halt_details": dict(self._halt_details),
            "unhalt_history": [dict(u) for u in self._unhalt_history],
            "receipts": [r.to_dict() for r in self._receipts],
            "reservations": [res.to_dict() for res in self._reservations],
        }

    def save_unlocked(self) -> None:
        """Atomically persist ledger JSON; caller MUST hold `self.locked()`."""
        if self.path is None:
            return
        doc = self.to_dict()
        bad_keys = _walk_forbidden_keys(doc)
        if bad_keys:
            raise R6QueueError(f"Forbidden key in R6 spend ledger: {bad_keys[:3]}")
        payload = json.dumps(doc, indent=2, sort_keys=True) + "\n"
        assert_zero_pii(payload, context="r6_spend_ledger")
        if self.path.is_file():
            prev = json.loads(self.path.read_text(encoding="utf-8"))
            prev_n = len(prev.get("receipts", [])) if isinstance(prev.get("receipts"), list) else 0
            if len(self._receipts) < prev_n:
                raise R6QueueError(
                    f"Append-only R6 ledger shrink forbidden ({prev_n} -> {len(self._receipts)})"
                )
            prev_uh = (
                len(prev.get("unhalt_history", []))
                if isinstance(prev.get("unhalt_history"), list)
                else 0
            )
            if len(self._unhalt_history) < prev_uh:
                raise R6QueueError(
                    f"Append-only R6 unhalt_history shrink forbidden ({prev_uh} -> {len(self._unhalt_history)})"
                )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(self.path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
        tmp_path.write_text(payload, encoding="utf-8", newline="\n")
        os.replace(tmp_path, self.path)

    def save(self) -> None:
        with self.locked():
            self.save_unlocked()

    def lane_summary(self) -> dict[str, dict[str, Any]]:
        return {
            ln: {
                "spent_cu": self.lane_cu_spent(ln),
                "reserved_cu": self.lane_cu_reserved(ln),
                "ceiling_cu": R6_LANE_CEILINGS_CU[ln],
                "pilot_cu": self.lane_pilot_cu_spent(ln),
                "pilot_go": self.has_passing_pilot(ln),
            }
            for ln in R6_WORK_LANES
        }


def assert_ledger_not_halted_before_new(
    ledger: R6SpendLedger,
    reservation_id: str,
    *,
    pool_label: str = "",
    candidate_sku: str = "",
    cancel_on_halt: bool = True,
) -> str | None:
    """Re-read halt state from disk under `fcntl.flock` directly before EVERY `PaidSession.new`.

    Fail-closed: acquires `ledger.locked()`, reloads the canonical ledger JSON from disk,
    and if `ledger.halted` is True:
      - when `cancel_on_halt=True`, atomically removes `reservation_id` under the SAME lock
        and raises `R6QueueHaltedError` BEFORE `session.new()` is ever called;
      - when `cancel_on_halt=False` (non-zero prior-attempt spend from an earlier unavailable
        GPU on the same slot must be booked via `settle_reservation`), returns the halt reason
        so the caller settles the reservation without calling `session.new()` and raises
        `R6QueueHaltedError`.
    Returns `None` only when the reloaded on-disk ledger is NOT halted.
    """
    with ledger.locked():
        ledger_path = ledger.path
        if ledger_path is not None and ledger_path.is_file():
            ledger.reload_unlocked()
        if not ledger.halted:
            return None
        halt_reason = ledger.halt_reason or "queue_halted"
        if cancel_on_halt:
            ledger._reservations = [
                r for r in ledger._reservations if r.reservation_id != reservation_id
            ]
            ledger.save_unlocked()
            ctx = f" ({pool_label}/{candidate_sku})" if (pool_label or candidate_sku) else ""
            raise R6QueueHaltedError(
                f"R6 queue halted before session.new{ctx}: {halt_reason}",
                [f"r6_queue_halted:{halt_reason}"],
            )
        return halt_reason


# ---------------------------------------------------------------------------
# Account Selection (U1 -> U2 -> U3) & Reserve Floor Enforcement
# ---------------------------------------------------------------------------
def select_r6_account_slot(
    *,
    slots: Iterable[SlotPoolState],
    planned_cu: float,
    busy_slots: Iterable[str] = (),
    excluded_slots: Iterable[str] = (),
) -> tuple[str | None, list[str]]:
    """Select the highest-priority viable account slot (`U1 -> U2 -> U3`) preserving 5,500 CU reserves.

    Enforces:
      - Up to 3 concurrent GPU machines (`<= 1` per account);
      - Any account with an active running machine (named or unnamed) is busy;
      - Total readable balance after `planned_cu` >= `5,500.0 CU` (`TRI_ULTRA_TOTAL_RESERVE_FLOOR_CU`);
      - Per-slot reserve floors: `U1 >= 3,500.0`, `U2 >= 1,000.0`, `U3 >= 1,000.0`;
      - Strict priority order `U1` first, then `U2`, then `U3` (never random or highest-balance).
    """
    violations: list[str] = []
    if not _is_finite_number(planned_cu) or float(planned_cu) < 0.0:
        return None, [f"invalid_planned_cu:{planned_cu!r}"]
    need_cu = float(planned_cu)

    busy = {s.strip().lower() for s in busy_slots if isinstance(s, str) and s.strip()}
    excluded = {s.strip().lower() for s in excluded_slots if isinstance(s, str) and s.strip()}

    slot_map: dict[str, SlotPoolState] = {}
    for st in slots:
        key = st.slot.strip().lower()
        if key in PER_SLOT_RESERVE_FLOOR_CU:
            slot_map[key] = st
            if st.active_sessions:
                busy.add(key)

    if len(busy) >= R6_MAX_CONCURRENT_GPUS:
        violations.append(
            f"max_concurrent_gpus_reached:{len(busy)}>={R6_MAX_CONCURRENT_GPUS}"
        )

    readable_balances: dict[str, float] = {
        k: float(st.balance_cu)
        for k, st in slot_map.items()
        if st.authenticated and _is_finite_number(st.balance_cu) and float(st.balance_cu) >= 0.0
    }
    if not readable_balances:
        violations.append("no_authenticated_slot_balances")
        return None, violations

    total_after = round(sum(readable_balances.values()) - need_cu, 6)
    if total_after < TRI_ULTRA_TOTAL_RESERVE_FLOOR_CU:
        violations.append(
            f"total_reserve_floor_breached:projected_total_below_{TRI_ULTRA_TOTAL_RESERVE_FLOOR_CU:.1f}"
        )

    chosen: str | None = None
    slot_reasons: list[str] = []
    for slot_key in R6_ACCOUNT_PRIORITY:
        if slot_key in busy:
            slot_reasons.append(f"{slot_key}:busy_max_1_gpu_per_account")
            continue
        if slot_key in excluded:
            slot_reasons.append(f"{slot_key}:excluded")
            continue
        bal = readable_balances.get(slot_key)
        if bal is None:
            slot_reasons.append(f"{slot_key}:balance_unknown_or_unauthenticated")
            continue
        floor_cu = PER_SLOT_RESERVE_FLOOR_CU[slot_key]
        if round(bal - need_cu, 6) < floor_cu:
            slot_reasons.append(f"{slot_key}:slot_reserve_floor_breached(<{floor_cu:.1f})")
            continue
        chosen = slot_key
        break

    if chosen is None:
        violations.append(
            f"no_viable_account_slot:({'; '.join(slot_reasons) or 'none'})"
        )
    if violations:
        return None, violations
    return chosen, []


# ---------------------------------------------------------------------------
# Fail-Closed Pre-Flight Gate
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class R6PreflightVerdict:
    ok: bool
    violations: tuple[str, ...]
    lane: str
    chosen_slot: str | None
    compute_pool: str | None
    candidate_skus: tuple[str, ...]
    precision: str
    planned_session_cu: float
    effective_ttl_minutes: int
    effective_ttl_seconds: int
    effective_lane_ceiling_cu: float
    projected_lane_cu: float
    projected_day_cu: float
    projected_total_cu: float
    reserves_preserved: bool
    pilot_verified: bool
    remaining_budget_cu: float = 0.0


def _evaluate_r6_preflight_locked(
    *,
    job: R6JobSpec,
    slots: Iterable[SlotPoolState],
    ledger: R6SpendLedger,
    utc_date: str | None = None,
    busy_slots: Iterable[str] = (),
    excluded_slots: Iterable[str] = (),
    stopped_lanes: Iterable[str] = (),
    inflight_total_cu: float = 0.0,
    inflight_day_cu: float = 0.0,
    inflight_lane_cu: float = 0.0,
    inflight_pilot_cu: float = 0.0,
    inflight_slot_cu: dict[str, float] | None = None,
    allow_test_ledger: bool = False,
) -> R6PreflightVerdict:
    """Evaluate every Round-6 cap inside the ledger's OS lock after reload."""
    violations: list[str] = []

    # 0a. Single canonical out-of-repo ledger path enforcement (MUST FIX 1)
    violations.extend(
        validate_r6_ledger_path(ledger.path, allow_test_ledger=allow_test_ledger)
    )

    # 0b. Fail-closed queue halt check (MUST FIX 4)
    if ledger.halted:
        violations.append(f"r6_queue_halted:{ledger.halt_reason or 'balance_discrepancy'}")

    # 0c. Stopped-lane budget reallocation is forbidden (SHOULD FIX 7)
    if any(str(s or "").strip() for s in stopped_lanes):
        violations.append("stopped_lane_reallocation_forbidden")

    lane = normalize_lane(job.lane)
    lane_valid = (lane in R6_WORK_LANES) or (job.is_booking_test and lane == R6_RESERVE_LANE)
    if not lane_valid:
        violations.append(f"invalid_lane:{job.lane!r} (expected one of {R6_WORK_LANES})")

    if job.is_booking_test and job.is_pilot:
        violations.append("booking_test_cannot_be_pilot")

    if job.live_room not in ALLOWED_ROOMS:
        violations.append(f"invalid_live_room:{job.live_room!r}")
    if job.epistemic_label not in VALID_EPISTEMIC_LABELS:
        violations.append(f"invalid_epistemic_label:{job.epistemic_label!r}")

    # 1. Precision & SKU allowlist check (FP64 strictly A100/H100; T4 strictly booking-test only)
    candidate_skus: tuple[str, ...] = ()
    prec = str(job.precision or "").strip().lower()
    try:
        candidate_skus = resolve_candidate_skus(
            prec, job.preferred_skus, is_booking_test=job.is_booking_test
        )
    except R6PrecisionLockError as exc:
        violations.extend(exc.violations or [str(exc)])

    # 2. Per-session CU ceiling (`<= 25.0 CU`, or `<= 2.0 CU` for booking tests)
    est_cu = 0.0
    if not _is_finite_number(job.estimated_cu_per_session) or float(job.estimated_cu_per_session) <= 0.0:
        violations.append(f"invalid_estimated_cu:{job.estimated_cu_per_session!r}")
    else:
        est_cu = float(job.estimated_cu_per_session)
        if est_cu > R6_MAX_CU_PER_SESSION:
            violations.append(
                f"session_cu_cap_exceeded:{est_cu:.3f}>{R6_MAX_CU_PER_SESSION:.1f}"
            )

    # 3. Per-session duration ceiling (`<= 90 minutes`, or `<= 35 minutes` for booking tests)
    ttl_min = 1
    if isinstance(job.ttl_minutes, bool) or not isinstance(job.ttl_minutes, int) or job.ttl_minutes < 1:
        violations.append(f"invalid_ttl_minutes:{job.ttl_minutes!r}")
    else:
        ttl_min = job.ttl_minutes
        if ttl_min > R6_MAX_MINUTES_PER_SESSION:
            violations.append(
                f"session_minutes_cap_exceeded:{ttl_min}>{R6_MAX_MINUTES_PER_SESSION}"
            )

    if isinstance(job.max_sessions, bool) or not isinstance(job.max_sessions, int) or job.max_sessions < 1:
        violations.append(f"invalid_max_sessions:{job.max_sessions!r}")

    if job.is_booking_test:
        if est_cu > R6_BOOKING_TEST_MAX_CU:
            violations.append(
                f"booking_test_cu_cap_exceeded:{est_cu:.3f}>{R6_BOOKING_TEST_MAX_CU:.1f}"
            )
        if ttl_min > R6_BOOKING_TEST_MAX_MINUTES:
            violations.append(
                f"booking_test_minutes_cap_exceeded:{ttl_min}>{R6_BOOKING_TEST_MAX_MINUTES}"
            )
        if (
            not isinstance(job.max_sessions, bool)
            and isinstance(job.max_sessions, int)
            and job.max_sessions > R6_BOOKING_TEST_MAX_SESSIONS
        ):
            violations.append(
                f"booking_test_max_sessions_exceeded:{job.max_sessions}>{R6_BOOKING_TEST_MAX_SESSIONS}"
            )

    # 4. Quantitative pilot-first gate (<= 10 CU pre-registered pilot; no long run without passing GO)
    reserved_lane_cu = ledger.lane_cu_reserved(lane) if lane in R6_WORK_LANES else 0.0
    reserved_pilot_cu = ledger.lane_pilot_cu_reserved(lane) if lane in R6_WORK_LANES else 0.0
    if lane == R6_RESERVE_LANE:
        lane_before = round(
            ledger.reserve_cu_drawn(include_reservations=True) + max(0.0, float(inflight_lane_cu)),
            6,
        )
    else:
        lane_before = round(
            (ledger.lane_cu_spent(lane) if lane in R6_WORK_LANES else 0.0)
            + reserved_lane_cu
            + max(0.0, float(inflight_lane_cu)),
            6,
        )
    pilot_before = round(
        (ledger.lane_pilot_cu_spent(lane) if lane in R6_WORK_LANES else 0.0)
        + reserved_pilot_cu
        + max(0.0, float(inflight_pilot_cu)),
        6,
    )
    pilot_verified = ledger.has_passing_pilot(lane) if lane in R6_WORK_LANES else False

    if job.is_pilot:
        if job.pilot_registration is None:
            violations.append(f"pilot_registration_missing:{lane}")
        else:
            reg_errs = job.pilot_registration.validate()
            if normalize_lane(job.pilot_registration.lane) != lane:
                reg_errs.append(f"pilot_registration_lane_mismatch:{job.pilot_registration.lane}!={lane}")
            violations.extend(reg_errs)
        projected_pilot_cu = round(pilot_before + est_cu, 6)
        if projected_pilot_cu > R6_PILOT_MAX_CU:
            violations.append(
                f"pilot_cu_cap_exceeded:{projected_pilot_cu:.3f}>{R6_PILOT_MAX_CU:.1f}"
            )

    requires_passing_pilot = (
        (not job.is_booking_test)
        and (
            (not job.is_pilot)
            or (est_cu > R6_PILOT_MAX_CU)
            or (round(lane_before + est_cu, 6) > R6_PILOT_MAX_CU)
        )
    )
    if requires_passing_pilot and not pilot_verified:
        violations.append(
            f"pilot_go_receipt_required:{lane} (long run blocked without <= {R6_PILOT_MAX_CU:.1f} CU GO pilot)"
        )

    # 5. Total (6,200 CU), Daily (900 CU/day), and Per-Lane ceilings (committed + durable reservations)
    target_day = utc_date or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    total_before = round(
        ledger.total_cu_spent() + ledger.total_cu_reserved() + max(0.0, float(inflight_total_cu)),
        6,
    )
    day_before = round(
        ledger.day_cu_spent(target_day)
        + ledger.day_cu_reserved(target_day)
        + max(0.0, float(inflight_day_cu)),
        6,
    )
    projected_total_cu = round(total_before + est_cu, 6)
    projected_day_cu = round(day_before + est_cu, 6)
    projected_lane_cu = round(lane_before + est_cu, 6)

    if projected_total_cu > R6_TOTAL_CU_CAP:
        violations.append(
            f"r6_total_cu_cap_exceeded:{projected_total_cu:.3f}>{R6_TOTAL_CU_CAP:.1f}"
        )
    if projected_day_cu > R6_MAX_CU_PER_DAY:
        violations.append(
            f"r6_daily_cu_cap_exceeded:{projected_day_cu:.3f}>{R6_MAX_CU_PER_DAY:.1f}"
        )

    base_ceiling = R6_LANE_CEILINGS_CU.get(lane, 0.0)
    effective_lane_ceiling = base_ceiling
    if job.allow_reserve_draw and lane in R6_WORK_LANES:
        reason_text = job.reserve_reason.strip() if isinstance(job.reserve_reason, str) else ""
        if not reason_text:
            violations.append("reserve_draw_reason_required")
        elif find_pii_or_local_paths(reason_text):
            violations.append("reserve_reason_pii_detected")
        else:
            reserve_rem = max(
                0.0,
                R6_LANE_CEILINGS_CU[R6_RESERVE_LANE]
                - ledger.reserve_cu_drawn(include_reservations=True),
            )
            effective_lane_ceiling = round(base_ceiling + reserve_rem, 6)

    if lane in R6_WORK_LANES and projected_lane_cu > effective_lane_ceiling:
        violations.append(
            f"r6_lane_ceiling_exceeded:{lane}:{projected_lane_cu:.3f}>{effective_lane_ceiling:.1f}"
        )
    if lane == R6_RESERVE_LANE and projected_lane_cu > effective_lane_ceiling:
        violations.append(
            f"r6_reserve_ceiling_exceeded:{projected_lane_cu:.3f}>{effective_lane_ceiling:.1f}"
        )

    # 6. Account priority selection (U1 -> U2 -> U3) & 5,500 CU / per-slot reserve floors
    reserved_by_slot = ledger.slot_cu_reserved()
    inflight_by_slot = inflight_slot_cu or {}
    combined_busy = set(busy_slots) | set(ledger.reserved_slots())
    adjusted_slots = [
        dataclasses.replace(
            st,
            balance_cu=round(
                st.balance_cu
                - max(0.0, float(reserved_by_slot.get(st.slot.strip().lower(), 0.0)))
                - max(0.0, float(inflight_by_slot.get(st.slot.strip().lower(), 0.0))),
                6,
            ),
        )
        if st.authenticated and _is_finite_number(st.balance_cu)
        else st
        for st in slots
    ]
    chosen_slot, slot_violations = select_r6_account_slot(
        slots=adjusted_slots,
        planned_cu=est_cu,
        busy_slots=combined_busy,
        excluded_slots=excluded_slots,
    )
    violations.extend(slot_violations)
    reserves_preserved = not any(
        "reserve_floor_breached" in v or "no_authenticated_slot_balances" in v
        for v in slot_violations
    )

    # 7. Clamp in-VM watchdog TTL so hardware burn never exceeds remaining session/daily/total/lane/pilot CU
    if candidate_skus:
        max_sku_rate = max(COLAB_SKUS[sk].cu_per_hr for sk in candidate_skus)
    else:
        max_sku_rate = COLAB_SKUS["h100"].cu_per_hr
    budget_bounds = [
        est_cu,
        R6_MAX_CU_PER_SESSION,
        R6_MAX_CU_PER_DAY - day_before,
        R6_TOTAL_CU_CAP - total_before,
        effective_lane_ceiling - lane_before if lane_valid else 0.0,
    ]
    if job.is_pilot:
        budget_bounds.append(R6_PILOT_MAX_CU - pilot_before)
    if job.is_booking_test:
        budget_bounds.append(R6_BOOKING_TEST_MAX_CU)
    remaining_cu = round(max(0.0, min(budget_bounds)), 6)
    max_cu_seconds = (
        int(math.floor((remaining_cu / max_sku_rate) * 3600.0)) if max_sku_rate > 0 else 60
    )
    clamped_seconds = min(ttl_min * 60, max(10, max_cu_seconds))
    clamped_minutes = max(1, min(ttl_min, int(math.ceil(clamped_seconds / 60.0))))

    ok = len(violations) == 0 and chosen_slot is not None
    return R6PreflightVerdict(
        ok=ok,
        violations=tuple(violations),
        lane=lane,
        chosen_slot=chosen_slot if ok else None,
        compute_pool=SLOT_BADGE[chosen_slot] if (ok and chosen_slot) else None,
        candidate_skus=candidate_skus,
        precision=prec,
        planned_session_cu=round(est_cu, 6),
        effective_ttl_minutes=clamped_minutes,
        effective_ttl_seconds=clamped_seconds,
        effective_lane_ceiling_cu=round(effective_lane_ceiling, 6),
        projected_lane_cu=projected_lane_cu,
        projected_day_cu=projected_day_cu,
        projected_total_cu=projected_total_cu,
        reserves_preserved=reserves_preserved,
        pilot_verified=pilot_verified,
        remaining_budget_cu=remaining_cu,
    )


def evaluate_r6_preflight(
    *,
    job: R6JobSpec,
    slots: Iterable[SlotPoolState],
    ledger: R6SpendLedger,
    utc_date: str | None = None,
    busy_slots: Iterable[str] = (),
    excluded_slots: Iterable[str] = (),
    stopped_lanes: Iterable[str] = (),
    inflight_total_cu: float = 0.0,
    inflight_day_cu: float = 0.0,
    inflight_lane_cu: float = 0.0,
    inflight_pilot_cu: float = 0.0,
    inflight_slot_cu: dict[str, float] | None = None,
    allow_test_ledger: bool = False,
) -> R6PreflightVerdict:
    """Lock & re-read the shared ledger, then evaluate every Round-6 cap, pilot gate & reserve floor."""
    with ledger.locked():
        if ledger.path is not None and ledger.path.is_file():
            ledger.reload_unlocked()
        return _evaluate_r6_preflight_locked(
            job=job,
            slots=slots,
            ledger=ledger,
            utc_date=utc_date,
            busy_slots=busy_slots,
            excluded_slots=excluded_slots,
            stopped_lanes=stopped_lanes,
            inflight_total_cu=inflight_total_cu,
            inflight_day_cu=inflight_day_cu,
            inflight_lane_cu=inflight_lane_cu,
            inflight_pilot_cu=inflight_pilot_cu,
            inflight_slot_cu=inflight_slot_cu,
            allow_test_ledger=allow_test_ledger,
        )


# ---------------------------------------------------------------------------
# Machine Inspection & Idle Owned Teardown (Never Stops Foreign/Unnamed)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SlotMachineReport:
    slot: str
    compute_pool: str
    listing_ok: bool
    owned_running: tuple[str, ...] = ()
    idle_owned: tuple[str, ...] = ()
    foreign_named: tuple[str, ...] = ()
    unnamed_endpoints: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def inspect_slot_machines(
    *,
    slot: str,
    owned_sessions: Iterable[str] = (),
    active_worker_sessions: Iterable[str] = (),
    runner: Callable[..., Any] | None = None,
) -> SlotMachineReport:
    """List machines on `slot` via `PaidSession`, reporting foreign/unnamed without stopping them."""
    slot_key = slot.strip().lower()
    badge = SLOT_BADGE.get(slot_key, slot_key.upper())
    probe = PaidSession(slot=slot_key, name=f"{R6_SESSION_PREFIX}probe-{slot_key}", runner=runner)
    found: SlotListing | None = probe.listing()
    if found is None:
        return SlotMachineReport(
            slot=slot_key,
            compute_pool=badge,
            listing_ok=False,
            warnings=(f"Cannot list machines on {badge}; refusing to stop anything.",),
        )

    owned_set = {s.strip().lower() for s in owned_sessions if isinstance(s, str) and s.strip()}
    active_set = {s.strip().lower() for s in active_worker_sessions if isinstance(s, str) and s.strip()}

    owned_running = tuple(sorted(name for name in found.endpoints if name in owned_set))
    idle_owned = tuple(sorted(name for name in owned_running if name not in active_set))
    foreign_named = tuple(sorted(name for name in found.endpoints if name not in owned_set))
    unnamed = tuple(sorted(found.unnamed))

    warnings: list[str] = []
    if foreign_named:
        warnings.append(
            f"{badge} has foreign named session(s) left untouched: {', '.join(foreign_named)}"
        )
    if unnamed:
        warnings.append(
            f"{badge} has unnamed machine(s) [?] left untouched (report only, never stopped): "
            f"{', '.join(unnamed)}"
        )
    return SlotMachineReport(
        slot=slot_key,
        compute_pool=badge,
        listing_ok=True,
        owned_running=owned_running,
        idle_owned=idle_owned,
        foreign_named=foreign_named,
        unnamed_endpoints=unnamed,
        warnings=tuple(warnings),
    )


# ---------------------------------------------------------------------------
# Explicit Live-Sessions-Verified Unhalt Command & API (V3 Hardening)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class R6UnhaltResult:
    """Structured zero-PII result of verifying live `sessions` before lifting a ledger halt."""

    ok: bool
    unhalted: bool
    already_clear: bool
    previous_halt_reason: str
    verified_slots: tuple[str, ...]
    violations: tuple[str, ...]
    slot_reports: dict[str, dict[str, Any]]
    reviewed_by: str = ""
    timestamp_utc: str = ""


def _infer_halt_scope(
    halt_reason: str,
    halt_details: dict[str, Any],
) -> tuple[set[str], set[str], list[dict[str, Any]]]:
    """Extract halt kinds, affected slots, and unconfirmed sessions from structured + legacy fields."""
    reason = str(halt_reason or "")
    reason_low = reason.lower()
    kinds = {
        str(k) for k in halt_details.get("kinds", []) if str(k) in VALID_HALT_KINDS
    }
    if "unconfirmed_stop" in reason_low:
        kinds.add("unconfirmed_stop")
    if "balance_unreadable" in reason_low:
        kinds.add("balance_unreadable")
    if "zero_balance_drop" in reason_low:
        kinds.add("zero_balance_drop_on_billed_run")
    if "balance_drop_exceeded" in reason_low or (
        "balance" in reason_low
        and "balance_unreadable" not in kinds
        and "zero_balance_drop_on_billed_run" not in kinds
    ):
        kinds.add("balance_drop_exceeded")

    affected_slots = {
        str(s).strip().lower()
        for s in halt_details.get("affected_slots", [])
        if str(s).strip().lower() in PER_SLOT_RESERVE_FLOOR_CU
    }
    for m in _HALT_SLOT_RE.finditer(reason):
        affected_slots.add(m.group(1).lower())
    for m in _HALT_POOL_RE.finditer(reason):
        affected_slots.add(m.group(1).lower())

    unconfirmed_sessions: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for item in halt_details.get("unconfirmed_sessions", []):
        if not isinstance(item, dict):
            continue
        sk = str(item.get("slot", "")).strip().lower()
        sn = str(item.get("session_name", "")).strip().lower()
        if sk in PER_SLOT_RESERVE_FLOOR_CU and sn:
            seen_pairs.add((sk, sn))
            affected_slots.add(sk)
            unconfirmed_sessions.append(dict(item))
    for m in _HALT_SESSION_RE.finditer(reason):
        sn = m.group(1).lower()
        for sk in (affected_slots or set(R6_ACCOUNT_PRIORITY)):
            if (sk, sn) not in seen_pairs:
                seen_pairs.add((sk, sn))
                unconfirmed_sessions.append(
                    {"slot": sk, "session_name": sn, "unnamed_endpoints": [], "path": "legacy"}
                )

    if not affected_slots:
        affected_slots = set(R6_ACCOUNT_PRIORITY)
    return kinds, affected_slots, unconfirmed_sessions


def unhalt_ledger(
    *,
    ledger: R6SpendLedger,
    runner: Callable[..., Any] | None = None,
    reviewed_by: str = "",
    allow_test_ledger: bool = False,
) -> R6UnhaltResult:
    """Explicitly lift a shared-ledger halt ONLY after live `sessions` confirms safety.

    Operational rule: only invoke `unhalt` after posting to `MESSAGES.md`
    which machine or balance was checked.

    Enforces:
      - Queries live `bitflux-colab --slot <slot> --no-stream sessions` across ALL THREE
        accounts (`u1`, `u2`, `u3`) under `ledger.locked()`;
      - Refuses if ANY account's `sessions` listing fails (`None`);
      - Refuses if ANY recorded unconfirmed session, ANY unnamed `[?]` machine, or ANY
        `exp-r6-*` session is still listed on any account;
      - For balance-unchecked / balance-drop / manual halts, ALSO requires a non-empty
        zero-PII `reviewed_by` name AND completely empty `sessions` on all affected slots;
      - Never mutates `halted=False` on failure; appends a zero-PII audit entry on success.
    """
    effective_runner = runner if runner is not None else subprocess.run
    if allow_test_ledger and effective_runner is _REAL_SUBPROCESS_RUN:
        raise R6BudgetExceededError(
            "allow_test_ledger=True is forbidden for real Colab unhalt checks",
            ["r6_test_ledger_forbidden_for_real_unhalt"],
        )
    ledger_errs = validate_r6_ledger_path(ledger.path, allow_test_ledger=allow_test_ledger)
    if ledger_errs:
        raise R6BudgetExceededError(
            f"Invalid Round-6 spend ledger path: {'; '.join(ledger_errs)}",
            ledger_errs,
        )

    now_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    clean_reviewer = str(reviewed_by or "").strip()

    with ledger.locked():
        ledger.reload_unlocked()
        if not ledger.halted:
            return R6UnhaltResult(
                ok=True,
                unhalted=False,
                already_clear=True,
                previous_halt_reason="",
                verified_slots=(),
                violations=(),
                slot_reports={},
                reviewed_by=clean_reviewer,
                timestamp_utc=now_utc,
            )

        prev_reason = ledger.halt_reason
        kinds, affected_slots, unconfirmed_sessions = _infer_halt_scope(
            prev_reason, ledger.halt_details
        )
        needs_balance_review = (
            ("balance_unreadable" in kinds)
            or ("balance_drop_exceeded" in kinds)
            or ("zero_balance_drop_on_billed_run" in kinds)
            or ("manual" in kinds)
            or ("balance" in prev_reason.lower())
            or (not kinds)
        )

        violations: list[str] = []
        slot_reports: dict[str, dict[str, Any]] = {}

        if clean_reviewer and find_pii_or_local_paths(clean_reviewer):
            violations.append("reviewer_pii_detected")

        for slot_key in R6_ACCOUNT_PRIORITY:
            probe = PaidSession(
                slot=slot_key,
                name=f"{R6_SESSION_PREFIX}unhalt-probe-{slot_key}",
                runner=effective_runner,
            )
            found = probe.listing()
            if found is None:
                slot_reports[slot_key] = {
                    "compute_pool": SLOT_BADGE[slot_key],
                    "listing_ok": False,
                    "named_sessions": [],
                    "unnamed_endpoints": [],
                }
                violations.append(f"sessions_listing_failed:{slot_key}")
                continue

            slot_reports[slot_key] = {
                "compute_pool": SLOT_BADGE[slot_key],
                "listing_ok": True,
                "named_sessions": sorted(found.endpoints.keys()),
                "unnamed_endpoints": sorted(found.unnamed),
            }

            unconfirmed_slot_blocked: list[str] = []
            for item in unconfirmed_sessions:
                if str(item.get("slot", "")).strip().lower() != slot_key:
                    continue
                sname = str(item.get("session_name", "")).strip().lower()
                if sname and sname in found.endpoints:
                    unconfirmed_slot_blocked.append(
                        f"unconfirmed_session_still_listed:{slot_key}:{sname}"
                    )
                for ep in item.get("unnamed_endpoints", []):
                    ep_low = str(ep).strip().lower()
                    if ep_low and ep_low in found.unnamed:
                        unconfirmed_slot_blocked.append(
                            f"unnamed_machine_still_listed:{slot_key}:{ep_low}"
                        )
            for ep in sorted(found.unnamed):
                tag = f"unnamed_machine_still_listed:{slot_key}:{ep}"
                if tag not in unconfirmed_slot_blocked:
                    unconfirmed_slot_blocked.append(tag)
            for name in sorted(found.endpoints):
                if name.startswith(R6_SESSION_PREFIX):
                    tag = f"r6_session_still_listed:{slot_key}:{name}"
                    if tag not in unconfirmed_slot_blocked:
                        unconfirmed_slot_blocked.append(tag)

            if unconfirmed_slot_blocked:
                violations.extend(unconfirmed_slot_blocked)

            if needs_balance_review and slot_key in affected_slots:
                if slot_has_any_running_machine(found):
                    violations.append(f"affected_slot_sessions_not_empty:{slot_key}")

        if needs_balance_review:
            if not clean_reviewer or clean_reviewer.lower() in _FORBIDDEN_REVIEWER_PLACEHOLDERS:
                violations.append("balance_halt_reviewer_required")

        if violations:
            return R6UnhaltResult(
                ok=False,
                unhalted=False,
                already_clear=False,
                previous_halt_reason=prev_reason,
                verified_slots=R6_ACCOUNT_PRIORITY,
                violations=tuple(violations),
                slot_reports=slot_reports,
                reviewed_by=clean_reviewer,
                timestamp_utc=now_utc,
            )

        audit_entry = {
            "timestamp_utc": now_utc,
            "previous_halt_reason": prev_reason,
            "reviewed_by": clean_reviewer,
            "verified_slots": list(R6_ACCOUNT_PRIORITY),
            "sessions_verified_clear": True,
        }
        ledger._clear_halt_after_verification_unlocked(audit_entry=audit_entry)
        return R6UnhaltResult(
            ok=True,
            unhalted=True,
            already_clear=False,
            previous_halt_reason=prev_reason,
            verified_slots=R6_ACCOUNT_PRIORITY,
            violations=(),
            slot_reports=slot_reports,
            reviewed_by=clean_reviewer,
            timestamp_utc=now_utc,
        )


def stop_idle_owned_machines(
    *,
    owned_sessions_by_slot: dict[str, dict[str, PaidSession]],
    active_worker_sessions: Iterable[str] = (),
    pre_existing_by_slot: dict[str, Iterable[str]] | None = None,
    runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Stop ONLY owned idle machines waiting for workers; report foreign/unnamed untouched."""
    reports: dict[str, dict[str, Any]] = {}
    stopped: list[str] = []
    unconfirmed: list[str] = []
    unconfirmed_details: list[dict[str, Any]] = []
    foreign_reported: dict[str, list[str]] = {}
    unnamed_reported: dict[str, list[str]] = {}
    pre_map = pre_existing_by_slot or {}

    for slot_key in R6_ACCOUNT_PRIORITY:
        owned_map = owned_sessions_by_slot.get(slot_key, {})
        rep = inspect_slot_machines(
            slot=slot_key,
            owned_sessions=owned_map.keys(),
            active_worker_sessions=active_worker_sessions,
            runner=runner,
        )
        reports[slot_key] = dataclasses.asdict(rep)
        if rep.foreign_named:
            foreign_reported[slot_key] = list(rep.foreign_named)
        if rep.unnamed_endpoints:
            unnamed_reported[slot_key] = list(rep.unnamed_endpoints)
        if not rep.listing_ok:
            continue

        for sname in rep.idle_owned:
            ps = owned_map.get(sname)
            if ps is None:
                continue
            assert_safe_to_stop_r6_session(
                sname,
                owned_sessions=owned_map.keys(),
                pre_existing_sessions=pre_map.get(slot_key, ()),
            )
            outcome: StopOutcome = ps.stop()
            stop_confirmed, stop_detail, strangers = _confirm_stop_with_sessions(
                ps, outcome, ps._baseline
            )
            if stop_confirmed:
                stopped.append(f"{slot_key}:{sname}")
                owned_map.pop(sname, None)
            else:
                unconfirmed.append(ps.warning(StopOutcome(False, stop_detail)))
                unconfirmed_details.append(
                    {
                        "slot": slot_key,
                        "compute_pool": SLOT_BADGE.get(slot_key, slot_key.upper()),
                        "session_name": sname,
                        "unnamed_endpoints": list(strangers),
                        "detail": stop_detail,
                    }
                )

    return {
        "stopped_idle_owned": stopped,
        "unconfirmed_stops": unconfirmed,
        "unconfirmed_details": unconfirmed_details,
        "foreign_named_reported": foreign_reported,
        "unnamed_reported": unnamed_reported,
        "reports": reports,
    }


# ---------------------------------------------------------------------------
# Remote Worker Wrapper Builder (Watchdog + Precision Env + Checkpoint IO)
# ---------------------------------------------------------------------------
def build_r6_remote_wrapper_script(
    *,
    job: R6JobSpec,
    worker_source: str,
    allocated_sku: str,
    session_index: int,
    ttl_seconds: int,
    compute_pool: str,
) -> str:
    """Wrap a user GPU worker script with detached in-VM watchdog, precision lock & checkpoint IO.

    Never embeds local workstation paths or live account balances.
    """
    if compute_pool not in VALID_COMPUTE_POOL_LABELS:
        raise R6TelemetryViolationError(f"Invalid compute_pool for wrapper: {compute_pool!r}")
    prec = str(job.precision).strip().lower()
    sku_key = normalize_sku(allocated_sku)
    if prec == PRECISION_FP64 and sku_key not in R6_FP64_ALLOWED_SKUS:
        raise R6PrecisionLockError(
            f"Refusing to emit FP64 remote wrapper for non-FP64 SKU {sku_key!r}",
            [f"fp64_wrapper_sku_forbidden:{sku_key}"],
        )
    if not job.is_booking_test and sku_key not in R6_FP32_ALLOWED_SKUS:
        raise R6PrecisionLockError(
            f"Refusing to emit non-booking remote wrapper for booking-only SKU {sku_key!r}",
            [f"booking_only_wrapper_sku_forbidden:{sku_key}"],
        )
    x64_val = "1" if prec == PRECISION_FP64 else "0"
    watchdog_src = render_vm_watchdog(max(10, int(ttl_seconds)))
    worker_b64 = base64.b64encode(worker_source.encode("utf-8")).decode("ascii")
    return (
        "#!/usr/bin/env python3\n"
        '"""Ephemeral Round-6 GPU Queue Worker Wrapper (kernel_authority == 0)."""\n'
        "import base64\n"
        "import os\n"
        "from pathlib import Path\n"
        "import subprocess\n"
        "import sys\n\n"
        "# Arm detached in-VM TTL watchdog immediately on boot\n"
        f"{watchdog_src}\n"
        "env = dict(os.environ)\n"
        f"env['JAX_ENABLE_X64'] = {x64_val!r}\n"
        f"env['R6_PRECISION'] = {prec!r}\n"
        f"env['R6_LANE'] = {normalize_lane(job.lane)!r}\n"
        f"env['R6_JOB_ID'] = {job.job_id!r}\n"
        f"env['R6_COMPUTE_POOL'] = {compute_pool!r}\n"
        f"env['R6_MACHINE_TYPE'] = {sku_key!r}\n"
        f"env['R6_SEED'] = {str(int(job.seed))!r}\n"
        f"env['R6_SESSION_INDEX'] = {str(int(session_index))!r}\n"
        f"env['R6_CHECKPOINT_PATH'] = {job.remote_checkpoint_path!r}\n"
        f"env['R6_RESULT_PATH'] = {job.remote_result_path!r}\n"
        "worker_path = Path('/content/r6_worker.py')\n"
        f"worker_path.write_bytes(base64.b64decode({worker_b64!r}))\n"
        "proc = subprocess.run([sys.executable, str(worker_path)], env=env, check=False)\n"
        "if proc.returncode != 0:\n"
        "    raise SystemExit(proc.returncode)\n"
    )


def _extract_marked_json(stdout: str, prefix: str) -> dict[str, Any] | None:
    for line in (stdout or "").splitlines():
        if line.startswith(prefix):
            raw = line.split(":", 1)[1].strip()
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
    return None


# ---------------------------------------------------------------------------
# Round-6 Multi-Session Checkpoint/Resume GPU Queue Orchestrator
# ---------------------------------------------------------------------------
class R6GpuQueue:
    """Multi-session Round-6 GPU queue with canonical ledger, OS locking, PaidSession & pilot gate."""

    def __init__(
        self,
        *,
        state_dir: Path | None = None,
        ledger: R6SpendLedger | None = None,
        runner: Callable[..., Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
        live_telemetry: bool = True,
        stopped_lanes: Iterable[str] = (),
        allow_test_ledger: bool = False,
        balance_reader: Callable[[str], float | None] | None = None,
    ) -> None:
        if any(str(s or "").strip() for s in stopped_lanes):
            raise R6BudgetExceededError(
                "Stopped-lane budget reallocation is forbidden for Round-6 GPU runs",
                ["stopped_lane_reallocation_forbidden"],
            )
        self.runner = runner if runner is not None else subprocess.run
        if allow_test_ledger and self.runner is _REAL_SUBPROCESS_RUN:
            raise R6BudgetExceededError(
                "allow_test_ledger=True is forbidden for real Colab rentals",
                ["r6_test_ledger_forbidden_for_real_rental"],
            )
        self.allow_test_ledger = bool(allow_test_ledger)
        self.state_dir = Path(state_dir) if state_dir is not None else canonical_r6_state_dir()
        self.checkpoints_dir = self.state_dir / "checkpoints"
        self.receipts_dir = self.state_dir / "receipts"
        self.ledger = ledger if ledger is not None else R6SpendLedger.open_canonical()
        ledger_errs = validate_r6_ledger_path(
            self.ledger.path, allow_test_ledger=self.allow_test_ledger
        )
        if ledger_errs:
            raise R6BudgetExceededError(
                f"Invalid Round-6 spend ledger path: {'; '.join(ledger_errs)}",
                ledger_errs,
            )
        self._clock = clock
        self.live_telemetry = bool(live_telemetry)
        self._balance_reader = balance_reader
        self.stream_guard = SingleTelemetryStreamGuard()
        self._lock = threading.Lock()
        self._busy_slots: set[str] = set()
        self._owned_sessions: dict[str, dict[str, PaidSession]] = {s: {} for s in R6_ACCOUNT_PRIORITY}
        self._pre_existing_sessions: dict[str, set[str]] = {s: set() for s in R6_ACCOUNT_PRIORITY}
        self._active_worker_sessions: set[str] = set()
        self._last_machine_reports: dict[str, SlotMachineReport] = {}

    @property
    def _inflight_total_cu(self) -> float:
        return self.ledger.total_cu_reserved()

    def checkpoint_path(self, job_id: str) -> Path:
        safe = _SAFE_SLUG_RE.sub("-", job_id.strip().lower()).strip("-") or "job"
        return self.checkpoints_dir / f"{safe}.json"

    def receipt_path(self, job_id: str, session_index: int) -> Path:
        safe = _SAFE_SLUG_RE.sub("-", job_id.strip().lower()).strip("-") or "job"
        return self.receipts_dir / f"{safe}_s{int(session_index):03d}.json"

    def _read_slot_balance(self, slot_key: str) -> float | None:
        """Read live CU balance for `slot_key` strictly in memory (never written to disk/repo)."""
        if self._balance_reader is not None:
            try:
                val = self._balance_reader(slot_key)
            except Exception:
                return None
            return float(val) if (_is_finite_number(val) and float(val) >= 0.0) else None
        try:
            proc = self.runner(
                ["bitflux-colab", "--slot", slot_key, "--no-stream", "usage"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=45,
            )
            if proc.returncode == 0 and (proc.stdout or "").strip():
                parsed = parse_colab_usage_output(proc.stdout)
                return float(parsed) if (_is_finite_number(parsed) and float(parsed) >= 0.0) else None
        except (subprocess.TimeoutExpired, OSError, LaneBError, ValueError, AssertionError):
            pass
        return None

    def _detect_live_busy_slots(
        self,
        *,
        excluded_slots: Iterable[str] = (),
    ) -> set[str]:
        """Treat any account with ANY running machine (named or `[?]`, or unreadable listing) as busy."""
        excl = {s.strip().lower() for s in excluded_slots}
        busy: set[str] = set()
        for slot_key in R6_ACCOUNT_PRIORITY:
            if slot_key in excl:
                continue
            probe = PaidSession(
                slot=slot_key,
                name=f"{R6_SESSION_PREFIX}busy-check-{slot_key}",
                runner=self.runner,
            )
            listing = probe.listing()
            if slot_has_any_running_machine(listing):
                busy.add(slot_key)
        return busy

    def enqueue(self, job: R6JobSpec) -> R6CheckpointState:
        """Register or load a job's durable checkpoint state before running."""
        cp_path = self.checkpoint_path(job.job_id)
        if cp_path.is_file():
            return load_checkpoint_state(cp_path)
        initial = R6CheckpointState(
            job_id=job.job_id,
            lane=normalize_lane(job.lane),
            status="PENDING",
            sessions_completed=0,
            max_sessions=job.max_sessions,
            cumulative_units=0.0,
            cumulative_minutes=0.0,
            checkpoint_payload={},
        )
        return save_checkpoint_state(cp_path, initial)

    def inspect_all_slots(self) -> dict[str, SlotMachineReport]:
        """Inspect U1/U2/U3 via PaidSession; report foreign/unnamed machines without stopping them."""
        out: dict[str, SlotMachineReport] = {}
        with self._lock:
            owned_snap = {s: tuple(m.keys()) for s, m in self._owned_sessions.items()}
            active_snap = tuple(self._active_worker_sessions)
        for slot_key in R6_ACCOUNT_PRIORITY:
            rep = inspect_slot_machines(
                slot=slot_key,
                owned_sessions=owned_snap.get(slot_key, ()),
                active_worker_sessions=active_snap,
                runner=self.runner,
            )
            out[slot_key] = rep
        with self._lock:
            self._last_machine_reports = dict(out)
        return out

    def reap_idle_machines(self) -> dict[str, Any]:
        """Stop ONLY idle owned machines waiting for workers; halt shared ledger if any stop is unconfirmed."""
        with self._lock:
            res = stop_idle_owned_machines(
                owned_sessions_by_slot=self._owned_sessions,
                active_worker_sessions=tuple(self._active_worker_sessions),
                pre_existing_by_slot={k: tuple(v) for k, v in self._pre_existing_sessions.items()},
                runner=self.runner,
            )
        res["halted"] = False
        if res["unconfirmed_details"]:
            merged_details: dict[str, Any] = {}
            reasons: list[str] = []
            for item in res["unconfirmed_details"]:
                r_part, d_part = _build_halt_payload(
                    slot_key=item["slot"],
                    pool_label=item["compute_pool"],
                    session_name=item["session_name"],
                    path_tag="reap_idle",
                    stop_confirmed=False,
                    unnamed_endpoints=item.get("unnamed_endpoints", ()),
                )
                reasons.append(r_part)
                merged_details = _merge_halt_details(merged_details, d_part)
            self.ledger.halt("; ".join(reasons), halt_details=merged_details)
            res["halted"] = True
        return res

    def _provision_with_retry_and_fallback(
        self,
        *,
        job: R6JobSpec,
        session_index: int,
        verdict: R6PreflightVerdict,
        slots: Sequence[SlotPoolState],
        utc_date: str,
        resolved_commit: str,
        input_hash: str,
    ) -> tuple[
        str,
        str,
        PaidSession,
        str,
        R6Reservation,
        R6PreflightVerdict,
        float,
        float,
        float,
        float,
        SlotListing,
    ]:
        """Rent strictly through `PaidSession` with durable pre-`new` reservations, pre-rental
        balance readability lock, live busy-slot detection, full wall-clock timing, SKU fallback
        (`H100->A100` / `+G4->L4` for fp32), and account failover (`U1 -> U2 -> U3`)."""
        excluded_slots: set[str] = set()
        attempts: list[str] = []
        lane = normalize_lane(job.lane)
        prior_attempt_s = 0.0
        prior_attempt_cu = 0.0
        recorded_unavailable_receipt = False
        last_unavail_meta: dict[str, Any] | None = None
        last_unavail_reason_tag = "unavailable"

        while True:
            live_busy = self._detect_live_busy_slots(excluded_slots=excluded_slots)
            with self.ledger.locked():
                if self.ledger.path is not None and self.ledger.path.is_file():
                    self.ledger.reload_unlocked()
                with self._lock:
                    proc_busy = set(self._busy_slots)
                step_verdict = _evaluate_r6_preflight_locked(
                    job=job,
                    slots=slots,
                    ledger=self.ledger,
                    utc_date=utc_date,
                    busy_slots=proc_busy | live_busy,
                    excluded_slots=excluded_slots,
                    allow_test_ledger=self.allow_test_ledger,
                )
                if not step_verdict.ok or step_verdict.chosen_slot is None:
                    if any("r6_queue_halted" in v for v in step_verdict.violations):
                        raise R6QueueHaltedError(
                            f"R6 preflight blocked {job.job_id}: {'; '.join(step_verdict.violations)}",
                            list(step_verdict.violations),
                        )
                    break
                slot_key = step_verdict.chosen_slot
                reserved_cu = step_verdict.planned_session_cu
                session_name = make_r6_session_name(job.lane, slot_key, job.job_id, session_index)
                reservation = R6Reservation(
                    reservation_id=f"res-{uuid.uuid4().hex[:12]}",
                    job_id=job.job_id,
                    session_index=session_index,
                    utc_date=utc_date,
                    created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    lane=lane,
                    slot=slot_key,
                    compute_pool=SLOT_BADGE[slot_key],
                    reserved_cu=reserved_cu,
                    is_pilot=job.is_pilot,
                    session_name=session_name,
                    pid=os.getpid(),
                    allow_reserve_draw=job.allow_reserve_draw,
                    reserve_reason=job.reserve_reason.strip() if job.allow_reserve_draw else "",
                    is_booking_test=bool(job.is_booking_test),
                )
                # Persist durable reservation BEFORE calling PaidSession / new (MUST FIX 2)
                self.ledger.add_reservation_unlocked(reservation)
                with self._lock:
                    self._busy_slots.add(slot_key)

            session = PaidSession(slot=slot_key, name=session_name, runner=self.runner)
            try:
                baseline = session.check_before_start()
            except NotSafeToStartError as exc:
                self.ledger.cancel_unused_reservation(reservation.reservation_id)
                with self._lock:
                    self._busy_slots.discard(slot_key)
                attempts.append(f"{slot_key}:check_failed:{type(exc).__name__}")
                excluded_slots.add(slot_key)
                continue

            # Belt-and-suspenders MUST FIX 5 check immediately before `new`
            if slot_has_any_running_machine(baseline):
                self.ledger.cancel_unused_reservation(reservation.reservation_id)
                with self._lock:
                    self._busy_slots.discard(slot_key)
                attempts.append(f"{slot_key}:busy_running_machine")
                excluded_slots.add(slot_key)
                continue

            balance_before_cu = self._read_slot_balance(slot_key)
            pool_label = SLOT_BADGE[slot_key]
            # V3 (a): Refuse to rent AND halt shared ledger if pre-session balance is unreadable
            if not (_is_finite_number(balance_before_cu) and float(balance_before_cu) >= 0.0):
                self.ledger.cancel_unused_reservation(reservation.reservation_id)
                with self._lock:
                    self._busy_slots.discard(slot_key)
                pre_halt_reason = (
                    f"balance_unreadable_before_session:pool={pool_label}:slot={slot_key}"
                )
                self.ledger.halt(
                    pre_halt_reason,
                    halt_details={
                        "kinds": ["balance_unreadable"],
                        "affected_slots": [slot_key],
                        "unconfirmed_sessions": [],
                        "halted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    },
                )
                raise R6QueueHaltedError(
                    f"Refusing to rent on {pool_label}: pre-session balance unreadable; queue halted",
                    [pre_halt_reason],
                )

            with self._lock:
                self._pre_existing_sessions[slot_key].update(baseline.endpoints.keys())
                self._owned_sessions[slot_key][session_name] = session

            allocated_sku = ""
            winning_t0 = 0.0
            slot_attempt_s = 0.0
            slot_attempt_cu = 0.0
            timed_out_and_settled = False
            last_attempted_sku = step_verdict.candidate_skus[0]
            last_attempt_t0 = 0.0

            try:
                sku_flag_attempts: list[tuple[str, tuple[str, ...]]] = [
                    (sk, fl)
                    for sk in step_verdict.candidate_skus
                    for fl in R6_SKU_COLAB_FLAG_CHAINS.get(sk, (R6_SKU_TO_COLAB_FLAGS[sk],))
                ]
                for attempt_idx, (cand_sku, flags) in enumerate(sku_flag_attempts):
                    # V3.1 (1): Re-read halt state from disk under OS flock directly before EVERY session.new
                    # (initial attempt on every account AND every fallback GPU type on the same account).
                    try:
                        if attempt_idx == 0:
                            assert_ledger_not_halted_before_new(
                                self.ledger,
                                reservation.reservation_id,
                                pool_label=pool_label,
                                candidate_sku=cand_sku,
                                cancel_on_halt=True,
                            )
                        else:
                            halt_before_fallback = assert_ledger_not_halted_before_new(
                                self.ledger,
                                reservation.reservation_id,
                                pool_label=pool_label,
                                candidate_sku=cand_sku,
                                cancel_on_halt=(slot_attempt_cu <= 0.0),
                            )
                            if halt_before_fallback is not None:
                                bal_after = self._read_slot_balance(slot_key)
                                delta_chk = evaluate_balance_delta_guard(
                                    booked_cu=slot_attempt_cu,
                                    balance_before_cu=balance_before_cu,
                                    balance_after_cu=bal_after,
                                    compute_pool=pool_label,
                                    provision_unavailable=True,
                                    verdict="NOT_RUN",
                                    teardown_confirmed=True,
                                )
                                bal_checked = bool(delta_chk.checked and not delta_chk.halted)
                                booked_cu = (
                                    round(max(slot_attempt_cu, delta_chk.balance_drop_cu), 6)
                                    if (
                                        delta_chk.halted
                                        and delta_chk.checked
                                        and delta_chk.balance_drop_cu is not None
                                    )
                                    else slot_attempt_cu
                                )
                                fb_halt_r: str | None = None
                                fb_halt_d: dict[str, Any] | None = None
                                if delta_chk.halted:
                                    fb_halt_r, fb_halt_d = _build_halt_payload(
                                        slot_key=slot_key,
                                        pool_label=pool_label,
                                        session_name=session_name,
                                        path_tag="provision_unavailable",
                                        stop_confirmed=True,
                                        delta_check=delta_chk,
                                    )
                                rec = build_minimal_spend_receipt(
                                    job=job,
                                    session_index=session_index,
                                    utc_date=utc_date,
                                    compute_pool=pool_label,
                                    commit=resolved_commit,
                                    input_hash=input_hash,
                                    machine_type=last_attempted_sku,
                                    precision=step_verdict.precision,
                                    minutes=round(slot_attempt_s / 60.0, 4),
                                    units=booked_cu,
                                    session_name=session_name,
                                    teardown_confirmed=True,
                                    telemetry_streams_opened=0,
                                    validation_errors=[],
                                    balance_checked=bal_checked,
                                    balance_drop_cu=delta_chk.balance_drop_cu,
                                    verdict_override="NOT_RUN",
                                    extra_flags={
                                        "provision_unavailable": True,
                                        "unavailable_reason_tag": last_unavail_reason_tag,
                                        "halted_before_fallback": True,
                                    },
                                )
                                self.ledger.settle_reservation(
                                    reservation.reservation_id,
                                    receipt=rec,
                                    halt_reason=fb_halt_r,
                                    halt_details=fb_halt_d,
                                )
                                raise R6QueueHaltedError(
                                    f"R6 queue halted before session.new ({pool_label}/{cand_sku}): {halt_before_fallback}",
                                    [f"r6_queue_halted:{halt_before_fallback}"],
                                )
                    except R6QueueHaltedError:
                        with self._lock:
                            self._owned_sessions[slot_key].pop(session_name, None)
                            self._busy_slots.discard(slot_key)
                        timed_out_and_settled = True
                        raise

                    last_attempted_sku = cand_sku
                    attempt_t0 = self._clock()
                    last_attempt_t0 = attempt_t0
                    try:
                        proc = session.new(flags)
                    except subprocess.TimeoutExpired:
                        stop_out = session.stop()
                        stop_confirmed, stop_detail, strangers = _confirm_stop_with_sessions(
                            session, stop_out, baseline
                        )
                        attempt_t1 = self._clock()
                        elapsed_s = max(0.0, attempt_t1 - attempt_t0)
                        sku_rate = COLAB_SKUS[cand_sku].cu_per_hr
                        wall_cu = round((elapsed_s / 3600.0) * sku_rate, 6)
                        if not stop_confirmed:
                            booked_cu = round(max(reserved_cu, wall_cu), 6)
                            bal_after = self._read_slot_balance(slot_key)
                            delta_chk = evaluate_balance_delta_guard(
                                booked_cu=booked_cu,
                                balance_before_cu=balance_before_cu,
                                balance_after_cu=bal_after,
                                compute_pool=pool_label,
                                provision_unavailable=True,
                                teardown_confirmed=False,
                            )
                            if (
                                delta_chk.halted
                                and delta_chk.checked
                                and delta_chk.balance_drop_cu is not None
                            ):
                                booked_cu = round(max(booked_cu, delta_chk.balance_drop_cu), 6)
                            bal_checked = bool(delta_chk.checked and not delta_chk.halted)
                            timeout_halt_reason, timeout_halt_details = _build_halt_payload(
                                slot_key=slot_key,
                                pool_label=pool_label,
                                session_name=session_name,
                                path_tag="provision_timeout",
                                stop_confirmed=False,
                                unnamed_endpoints=strangers,
                                delta_check=delta_chk,
                            )
                            rec = build_minimal_spend_receipt(
                                job=job,
                                session_index=session_index,
                                utc_date=utc_date,
                                compute_pool=pool_label,
                                commit=resolved_commit,
                                input_hash=input_hash,
                                machine_type=cand_sku,
                                precision=step_verdict.precision,
                                minutes=round(elapsed_s / 60.0, 4),
                                units=booked_cu,
                                session_name=session_name,
                                teardown_confirmed=False,
                                telemetry_streams_opened=0,
                                validation_errors=[],
                                balance_checked=bal_checked,
                                balance_drop_cu=delta_chk.balance_drop_cu,
                                extra_flags={"provision_timeout": True, "unconfirmed_stop": True},
                            )
                            self.ledger.settle_reservation(
                                reservation.reservation_id,
                                receipt=rec,
                                halt_reason=timeout_halt_reason,
                                halt_details=timeout_halt_details,
                            )
                            with self._lock:
                                self._busy_slots.discard(slot_key)
                            timed_out_and_settled = True
                            raise MachineMayBeRunningError(
                                session.warning(StopOutcome(False, stop_detail))
                            )

                        # Timeout confirmed stopped: book elapsed wall-clock & check post-session balance
                        bal_after = self._read_slot_balance(slot_key)
                        delta_chk = evaluate_balance_delta_guard(
                            booked_cu=wall_cu,
                            balance_before_cu=balance_before_cu,
                            balance_after_cu=bal_after,
                            compute_pool=pool_label,
                            provision_unavailable=True,
                            teardown_confirmed=True,
                        )
                        bal_checked = bool(delta_chk.checked and not delta_chk.halted)
                        booked_cu = (
                            round(max(wall_cu, delta_chk.balance_drop_cu), 6)
                            if (
                                delta_chk.halted
                                and delta_chk.checked
                                and delta_chk.balance_drop_cu is not None
                            )
                            else wall_cu
                        )
                        to_ok_halt_reason: str | None = None
                        to_ok_halt_details: dict[str, Any] | None = None
                        if delta_chk.halted:
                            to_ok_halt_reason, to_ok_halt_details = _build_halt_payload(
                                slot_key=slot_key,
                                pool_label=pool_label,
                                session_name=session_name,
                                path_tag="provision_timeout",
                                stop_confirmed=True,
                                delta_check=delta_chk,
                            )
                        rec = build_minimal_spend_receipt(
                            job=job,
                            session_index=session_index,
                            utc_date=utc_date,
                            compute_pool=pool_label,
                            commit=resolved_commit,
                            input_hash=input_hash,
                            machine_type=cand_sku,
                            precision=step_verdict.precision,
                            minutes=round(elapsed_s / 60.0, 4),
                            units=booked_cu,
                            session_name=session_name,
                            teardown_confirmed=True,
                            telemetry_streams_opened=0,
                            validation_errors=[],
                            balance_checked=bal_checked,
                            balance_drop_cu=delta_chk.balance_drop_cu,
                            extra_flags={"provision_timeout": True},
                        )
                        self.ledger.settle_reservation(
                            reservation.reservation_id,
                            receipt=rec,
                            halt_reason=to_ok_halt_reason,
                            halt_details=to_ok_halt_details,
                        )
                        with self._lock:
                            self._owned_sessions[slot_key].pop(session_name, None)
                            self._busy_slots.discard(slot_key)
                        timed_out_and_settled = True
                        if delta_chk.halted:
                            raise R6QueueHaltedError(
                                to_ok_halt_reason or delta_chk.halt_reason,
                                [to_ok_halt_reason or delta_chk.halt_reason],
                            )
                        attempts.append(f"{slot_key}:{cand_sku}:timeout")
                        excluded_slots.add(slot_key)
                        break

                    if proc.returncode == 0:
                        allocated_sku = cand_sku
                        winning_t0 = attempt_t0
                        break

                    stop_out = session.stop()
                    stop_confirmed, stop_detail, strangers = _confirm_stop_with_sessions(
                        session, stop_out, baseline
                    )
                    attempt_t1 = self._clock()
                    elapsed_s = max(0.0, attempt_t1 - attempt_t0)
                    sku_rate = COLAB_SKUS[cand_sku].cu_per_hr
                    wall_cu = round((elapsed_s / 3600.0) * sku_rate, 6)
                    if not stop_confirmed:
                        booked_cu = round(max(reserved_cu, wall_cu), 6)
                        bal_after = self._read_slot_balance(slot_key)
                        delta_chk = evaluate_balance_delta_guard(
                            booked_cu=booked_cu,
                            balance_before_cu=balance_before_cu,
                            balance_after_cu=bal_after,
                            compute_pool=pool_label,
                            provision_unavailable=True,
                            teardown_confirmed=False,
                        )
                        if (
                            delta_chk.halted
                            and delta_chk.checked
                            and delta_chk.balance_drop_cu is not None
                        ):
                            booked_cu = round(max(booked_cu, delta_chk.balance_drop_cu), 6)
                        bal_checked = bool(delta_chk.checked and not delta_chk.halted)
                        failed_halt_reason, failed_halt_details = _build_halt_payload(
                            slot_key=slot_key,
                            pool_label=pool_label,
                            session_name=session_name,
                            path_tag="provision_failed",
                            stop_confirmed=False,
                            unnamed_endpoints=strangers,
                            delta_check=delta_chk,
                        )
                        rec = build_minimal_spend_receipt(
                            job=job,
                            session_index=session_index,
                            utc_date=utc_date,
                            compute_pool=pool_label,
                            commit=resolved_commit,
                            input_hash=input_hash,
                            machine_type=cand_sku,
                            precision=step_verdict.precision,
                            minutes=round(elapsed_s / 60.0, 4),
                            units=booked_cu,
                            session_name=session_name,
                            teardown_confirmed=False,
                            telemetry_streams_opened=0,
                            validation_errors=[],
                            balance_checked=bal_checked,
                            balance_drop_cu=delta_chk.balance_drop_cu,
                            extra_flags={"provision_failed": True, "unconfirmed_stop": True},
                        )
                        self.ledger.settle_reservation(
                            reservation.reservation_id,
                            receipt=rec,
                            halt_reason=failed_halt_reason,
                            halt_details=failed_halt_details,
                        )
                        with self._lock:
                            self._busy_slots.discard(slot_key)
                        timed_out_and_settled = True
                        raise MachineMayBeRunningError(
                            session.warning(StopOutcome(False, stop_detail))
                        )

                    slot_attempt_s += elapsed_s
                    slot_attempt_cu = round(slot_attempt_cu + wall_cu, 6)
                    blob = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
                    if _TRANSIENT_UNAVAILABLE_RE.search(blob):
                        last_unavail_reason_tag = _classify_unavailable_reason(blob)
                        attempts.append(f"{slot_key}:{cand_sku}:unavailable")
                        continue
                    bal_after = self._read_slot_balance(slot_key)
                    delta_chk = evaluate_balance_delta_guard(
                        booked_cu=slot_attempt_cu,
                        balance_before_cu=balance_before_cu,
                        balance_after_cu=bal_after,
                        compute_pool=pool_label,
                        provision_unavailable=True,
                        teardown_confirmed=True,
                    )
                    bal_checked = bool(delta_chk.checked and not delta_chk.halted)
                    booked_cu = (
                        round(max(slot_attempt_cu, delta_chk.balance_drop_cu), 6)
                        if (
                            delta_chk.halted
                            and delta_chk.checked
                            and delta_chk.balance_drop_cu is not None
                        )
                        else slot_attempt_cu
                    )
                    fail_ok_halt_r: str | None = None
                    fail_ok_halt_d: dict[str, Any] | None = None
                    if delta_chk.halted:
                        fail_ok_halt_r, fail_ok_halt_d = _build_halt_payload(
                            slot_key=slot_key,
                            pool_label=pool_label,
                            session_name=session_name,
                            path_tag="provision_failed",
                            stop_confirmed=True,
                            delta_check=delta_chk,
                        )
                    rec = build_minimal_spend_receipt(
                        job=job,
                        session_index=session_index,
                        utc_date=utc_date,
                        compute_pool=pool_label,
                        commit=resolved_commit,
                        input_hash=input_hash,
                        machine_type=cand_sku,
                        precision=step_verdict.precision,
                        minutes=round(slot_attempt_s / 60.0, 4),
                        units=booked_cu,
                        session_name=session_name,
                        teardown_confirmed=True,
                        telemetry_streams_opened=0,
                        validation_errors=[],
                        balance_checked=bal_checked,
                        balance_drop_cu=delta_chk.balance_drop_cu,
                        extra_flags={"provision_exit_code": int(proc.returncode)},
                    )
                    self.ledger.settle_reservation(
                        reservation.reservation_id,
                        receipt=rec,
                        halt_reason=fail_ok_halt_r,
                        halt_details=fail_ok_halt_d,
                    )
                    with self._lock:
                        self._owned_sessions[slot_key].pop(session_name, None)
                        self._busy_slots.discard(slot_key)
                    timed_out_and_settled = True
                    if delta_chk.halted:
                        raise R6QueueHaltedError(
                            fail_ok_halt_r or delta_chk.halt_reason,
                            [fail_ok_halt_r or delta_chk.halt_reason],
                        )
                    raise R6QueueError(
                        f"PaidSession.new failed on {slot_key.upper()} ({cand_sku}, rc={proc.returncode})"
                    )
            except BaseException:
                if not timed_out_and_settled:
                    stop_confirmed = True
                    stop_msg = ""
                    int_strangers: tuple[str, ...] = ()
                    try:
                        if session.attempted:
                            stop_out = session.stop()
                            stop_confirmed, stop_detail, int_strangers = (
                                _confirm_stop_with_sessions(session, stop_out, baseline)
                            )
                            if not stop_confirmed:
                                stop_msg = session.warning(StopOutcome(False, stop_detail))
                    finally:
                        attempt_t1 = self._clock()
                        elapsed_s = max(0.0, attempt_t1 - last_attempt_t0) + slot_attempt_s
                        sku_rate = COLAB_SKUS[last_attempted_sku].cu_per_hr
                        wall_cu = round(
                            (max(0.0, attempt_t1 - last_attempt_t0) / 3600.0) * sku_rate
                            + slot_attempt_cu,
                            6,
                        )
                        booked_cu = (
                            round(max(reserved_cu, wall_cu), 6) if not stop_confirmed else wall_cu
                        )
                        bal_after = self._read_slot_balance(slot_key)
                        delta_chk = evaluate_balance_delta_guard(
                            booked_cu=booked_cu,
                            balance_before_cu=balance_before_cu,
                            balance_after_cu=bal_after,
                            compute_pool=pool_label,
                            provision_unavailable=True,
                            teardown_confirmed=stop_confirmed,
                        )
                        if (
                            delta_chk.halted
                            and delta_chk.checked
                            and delta_chk.balance_drop_cu is not None
                        ):
                            booked_cu = round(max(booked_cu, delta_chk.balance_drop_cu), 6)
                        bal_checked = bool(delta_chk.checked and not delta_chk.halted)
                        int_halt_reason: str | None = None
                        int_halt_details: dict[str, Any] | None = None
                        if (not stop_confirmed) or delta_chk.halted:
                            int_halt_reason, int_halt_details = _build_halt_payload(
                                slot_key=slot_key,
                                pool_label=pool_label,
                                session_name=session_name,
                                path_tag="provision_interrupted",
                                stop_confirmed=stop_confirmed,
                                unnamed_endpoints=int_strangers,
                                delta_check=delta_chk,
                            )
                        int_flags: dict[str, Any] = {"provision_interrupted": True}
                        if not stop_confirmed:
                            int_flags["unconfirmed_stop"] = True
                        rec = build_minimal_spend_receipt(
                            job=job,
                            session_index=session_index,
                            utc_date=utc_date,
                            compute_pool=pool_label,
                            commit=resolved_commit,
                            input_hash=input_hash,
                            machine_type=last_attempted_sku,
                            precision=step_verdict.precision,
                            minutes=round(elapsed_s / 60.0, 4),
                            units=booked_cu,
                            session_name=session_name,
                            teardown_confirmed=stop_confirmed,
                            telemetry_streams_opened=0,
                            validation_errors=[],
                            balance_checked=bal_checked,
                            balance_drop_cu=delta_chk.balance_drop_cu,
                            extra_flags=int_flags,
                        )
                        self.ledger.settle_reservation(
                            reservation.reservation_id,
                            receipt=rec,
                            halt_reason=int_halt_reason,
                            halt_details=int_halt_details,
                        )
                        with self._lock:
                            if stop_confirmed:
                                self._owned_sessions[slot_key].pop(session_name, None)
                            self._busy_slots.discard(slot_key)
                    if stop_msg:
                        print(stop_msg, file=sys.stderr, flush=True)
                raise

            if allocated_sku:
                return (
                    slot_key,
                    allocated_sku,
                    session,
                    session_name,
                    reservation,
                    step_verdict,
                    winning_t0,
                    float(balance_before_cu),  # type: ignore[arg-type]
                    prior_attempt_s + slot_attempt_s,
                    round(prior_attempt_cu + slot_attempt_cu, 6),
                    baseline,
                )

            if not timed_out_and_settled:
                bal_after = self._read_slot_balance(slot_key)
                delta_chk = evaluate_balance_delta_guard(
                    booked_cu=slot_attempt_cu,
                    balance_before_cu=balance_before_cu,
                    balance_after_cu=bal_after,
                    compute_pool=pool_label,
                    provision_unavailable=True,
                    verdict="NOT_RUN",
                    teardown_confirmed=True,
                )
                bal_checked = bool(delta_chk.checked and not delta_chk.halted)
                if delta_chk.halted:
                    booked_cu = (
                        round(max(slot_attempt_cu, delta_chk.balance_drop_cu), 6)
                        if (delta_chk.checked and delta_chk.balance_drop_cu is not None)
                        else slot_attempt_cu
                    )
                    unavail_halt_r, unavail_halt_d = _build_halt_payload(
                        slot_key=slot_key,
                        pool_label=pool_label,
                        session_name=session_name,
                        path_tag="provision_unavailable",
                        stop_confirmed=True,
                        delta_check=delta_chk,
                    )
                    rec = build_minimal_spend_receipt(
                        job=job,
                        session_index=session_index,
                        utc_date=utc_date,
                        compute_pool=pool_label,
                        commit=resolved_commit,
                        input_hash=input_hash,
                        machine_type=last_attempted_sku,
                        precision=step_verdict.precision,
                        minutes=round(slot_attempt_s / 60.0, 4),
                        units=booked_cu,
                        session_name=session_name,
                        teardown_confirmed=True,
                        telemetry_streams_opened=0,
                        validation_errors=[],
                        balance_checked=bal_checked,
                        balance_drop_cu=delta_chk.balance_drop_cu,
                        verdict_override="NOT_RUN",
                        extra_flags={
                            "provision_unavailable": True,
                            "unavailable_reason_tag": last_unavail_reason_tag,
                        },
                    )
                    self.ledger.settle_reservation(
                        reservation.reservation_id,
                        receipt=rec,
                        halt_reason=unavail_halt_r,
                        halt_details=unavail_halt_d,
                    )
                    with self._lock:
                        self._owned_sessions[slot_key].pop(session_name, None)
                        self._busy_slots.discard(slot_key)
                    raise R6QueueHaltedError(unavail_halt_r, [unavail_halt_r])
                if slot_attempt_cu > 0.0:
                    rec = build_minimal_spend_receipt(
                        job=job,
                        session_index=session_index,
                        utc_date=utc_date,
                        compute_pool=pool_label,
                        commit=resolved_commit,
                        input_hash=input_hash,
                        machine_type=last_attempted_sku,
                        precision=step_verdict.precision,
                        minutes=round(slot_attempt_s / 60.0, 4),
                        units=slot_attempt_cu,
                        session_name=session_name,
                        teardown_confirmed=True,
                        telemetry_streams_opened=0,
                        validation_errors=[],
                        balance_checked=bal_checked,
                        balance_drop_cu=delta_chk.balance_drop_cu,
                        verdict_override="NOT_RUN",
                        extra_flags={
                            "provision_unavailable": True,
                            "unavailable_reason_tag": last_unavail_reason_tag,
                        },
                    )
                    self.ledger.settle_reservation(reservation.reservation_id, receipt=rec)
                    recorded_unavailable_receipt = True
                else:
                    self.ledger.cancel_unused_reservation(reservation.reservation_id)
                    last_unavail_meta = {
                        "compute_pool": pool_label,
                        "machine_type": last_attempted_sku,
                        "precision": step_verdict.precision,
                        "minutes": round(slot_attempt_s / 60.0, 4),
                        "session_name": session_name,
                        "balance_checked": bal_checked,
                        "balance_drop_cu": delta_chk.balance_drop_cu,
                        "unavailable_reason_tag": last_unavail_reason_tag,
                    }
                with self._lock:
                    self._owned_sessions[slot_key].pop(session_name, None)
                    self._busy_slots.discard(slot_key)
                excluded_slots.add(slot_key)

        if (
            not recorded_unavailable_receipt
            and last_unavail_meta is not None
            and any(":unavailable" in a for a in attempts)
        ):
            not_run_rec = build_minimal_spend_receipt(
                job=job,
                session_index=session_index,
                utc_date=utc_date,
                compute_pool=last_unavail_meta["compute_pool"],
                commit=resolved_commit,
                input_hash=input_hash,
                machine_type=last_unavail_meta["machine_type"],
                precision=last_unavail_meta["precision"],
                minutes=last_unavail_meta["minutes"],
                units=0.0,
                session_name=last_unavail_meta["session_name"],
                teardown_confirmed=True,
                telemetry_streams_opened=0,
                validation_errors=[],
                balance_checked=last_unavail_meta["balance_checked"],
                balance_drop_cu=last_unavail_meta["balance_drop_cu"],
                verdict_override="NOT_RUN",
                extra_flags={
                    "provision_unavailable": True,
                    "unavailable_reason_tag": last_unavail_meta["unavailable_reason_tag"],
                },
            )
            self.ledger.append(not_run_rec)
            with self._lock:
                rp = self.receipt_path(job.job_id, session_index)
                rp.parent.mkdir(parents=True, exist_ok=True)
                rp.write_text(
                    json.dumps(not_run_rec.to_dict(), indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                    newline="\n",
                )

        raise R6QueueError(
            f"Unable to provision GPU for {job.job_id} ({job.precision}): {attempts or list(verdict.violations)}"
        )

    def run_job_session(
        self,
        job: R6JobSpec,
        *,
        slots: Sequence[SlotPoolState] | None = None,
        utc_date: str | None = None,
        commit: str | None = None,
    ) -> R6JobReceipt:
        """Execute one bounded session of `job` with checkpoint resume, PaidSession teardown & receipt."""
        target_day = utc_date or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        lane = normalize_lane(job.lane)

        # SHOULD FIX 8: Verify commit provenance & exact script/payload SHA-256 before renting
        resolved_commit, worker_source, input_hash, prov_errs = validate_r6_job_provenance(
            job, commit=commit
        )
        if prov_errs:
            raise R6ReceiptValidationError(
                f"R6 paid run provenance rejected for {job.job_id}: {'; '.join(prov_errs)}"
            )

        if slots is not None:
            live_slots = list(slots)
        else:
            try:
                live_slots = load_live_slot_states_from_bitflux(runner=self.runner)
            except Exception as exc:
                status_halt_reason = "balance_unreadable_before_session:status_query_failed"
                self.ledger.halt(
                    status_halt_reason,
                    halt_details={
                        "kinds": ["balance_unreadable"],
                        "affected_slots": list(R6_ACCOUNT_PRIORITY),
                        "unconfirmed_sessions": [],
                        "halted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    },
                )
                raise R6QueueHaltedError(
                    f"Refusing to rent: live slot balance query failed ({type(exc).__name__}); queue halted",
                    [status_halt_reason],
                ) from exc
        cp_state = self.enqueue(job)
        if cp_state.status in ("COMPLETED", "GO", "STOP"):
            raise R6QueueError(f"Job {job.job_id!r} already finished with status={cp_state.status!r}")
        if cp_state.sessions_completed >= job.max_sessions:
            raise R6QueueError(
                f"Job {job.job_id!r} reached max_sessions={job.max_sessions}"
            )
        session_index = cp_state.sessions_completed

        live_busy = self._detect_live_busy_slots()
        with self.ledger.locked():
            if self.ledger.path is not None and self.ledger.path.is_file():
                self.ledger.reload_unlocked()
            with self._lock:
                proc_busy = set(self._busy_slots)
            verdict = _evaluate_r6_preflight_locked(
                job=job,
                slots=live_slots,
                ledger=self.ledger,
                utc_date=target_day,
                busy_slots=proc_busy | live_busy,
                allow_test_ledger=self.allow_test_ledger,
            )

        if not verdict.ok:
            msg = f"R6 preflight blocked {job.job_id}: {'; '.join(verdict.violations)}"
            if any("r6_queue_halted" in v for v in verdict.violations):
                raise R6QueueHaltedError(msg, list(verdict.violations))
            if any(
                "booking_test_cannot_be_pilot" in v
                or "pilot_go_receipt_required" in v
                or "pilot_cu_cap_exceeded" in v
                or "pilot_registration" in v
                or "pilot_question" in v
                or "pilot_go_criterion" in v
                or "pilot_stop_criterion" in v
                or "pilot_metric" in v
                or "pilot_comparison" in v
                or "pilot_threshold" in v
                or "pilot_prereg" in v
                for v in verdict.violations
            ):
                raise R6PilotRequiredError(msg, list(verdict.violations))
            if any(
                "fp64_gpu_sku_forbidden" in v
                or "invalid_precision" in v
                or "unsupported_r6_gpu_sku" in v
                for v in verdict.violations
            ):
                raise R6PrecisionLockError(msg, list(verdict.violations))
            raise R6BudgetExceededError(msg, list(verdict.violations))

        (
            slot_key,
            allocated_sku,
            session,
            session_name,
            reservation,
            winning_verdict,
            session_t0,
            balance_before_cu,
            prior_attempt_s,
            prior_attempt_cu,
            baseline,
        ) = self._provision_with_retry_and_fallback(
            job=job,
            session_index=session_index,
            verdict=verdict,
            slots=live_slots,
            utc_date=target_day,
            resolved_commit=resolved_commit,
            input_hash=input_hash,
        )
        pool_label = SLOT_BADGE[slot_key]
        reserved_cu = reservation.reserved_cu

        # SHOULD FIX 9: Post-fallback watchdog timing from winning preflight & allocated SKU
        final_ttl_seconds = compute_watchdog_ttl_seconds(
            ttl_minutes=job.ttl_minutes,
            remaining_cu=max(0.0, winning_verdict.remaining_budget_cu - prior_attempt_cu),
            allocated_sku=allocated_sku,
        )

        result_payload: dict[str, Any] = {}
        next_checkpoint_payload: dict[str, Any] | None = None
        run_verdict = "FAILED"
        pilot_observed_val: float | None = None
        teardown_confirmed = False
        stop_warning = ""
        session_halt_reason: str | None = None
        delta_check = BalanceDeltaCheck(
            checked=False,
            halted=False,
            compute_pool=pool_label,
            booked_cu=0.0,
            balance_drop_cu=None,
            allowed_max_drop_cu=0.0,
        )
        receipt_validation_exc: R6ReceiptValidationError | None = None
        booked_receipt: R6JobReceipt | None = None

        try:
            telem_spec = build_telemetry_spec(
                slot=slot_key,
                lane=job.lane,
                job_id=job.job_id,
                sku=allocated_sku,
                room=job.live_room,
                stream_enabled=self.live_telemetry,
            )
            self.stream_guard.acquire((job.job_id, session_index), telem_spec)

            with self._lock:
                self._active_worker_sessions.add(session_name)

            with tempfile.TemporaryDirectory(prefix="r6-gpu-work-") as td:
                work_dir = Path(td)
                # Resume: upload verified checkpoint payload before worker starts
                if cp_state.status == "CHECKPOINTED" and cp_state.checkpoint_payload:
                    local_cp_in = work_dir / "checkpoint_in.json"
                    local_cp_in.write_text(
                        json.dumps(cp_state.checkpoint_payload, sort_keys=True),
                        encoding="utf-8",
                    )
                    up_proc = self.runner(
                        [
                            "bitflux-colab",
                            "--slot",
                            slot_key,
                            "--no-stream",
                            "upload",
                            "-s",
                            session_name,
                            str(local_cp_in),
                            job.remote_checkpoint_path,
                        ],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        check=False,
                        timeout=120,
                    )
                    if up_proc.returncode != 0:
                        raise R6CheckpointError(
                            f"Failed to upload resume checkpoint to {pool_label}/{session_name} (rc={up_proc.returncode})"
                        )

                wrapper_src = build_r6_remote_wrapper_script(
                    job=job,
                    worker_source=worker_source,
                    allocated_sku=allocated_sku,
                    session_index=session_index,
                    ttl_seconds=final_ttl_seconds,
                    compute_pool=pool_label,
                )
                wrapper_file = work_dir / "r6_wrapper.py"
                wrapper_file.write_text(wrapper_src, encoding="utf-8", newline="\n")

                env = dict(os.environ)
                env["PHYSPROOF_LIVE_ROOM"] = telem_spec.room
                env["PHYSPROOF_COMPUTE_POOL"] = telem_spec.compute_pool
                exec_cmd = ["bitflux-colab", "--slot", slot_key]
                if not telem_spec.stream_enabled:
                    exec_cmd.append("--no-stream")
                    env["BITFLUX_NO_AUTOSTREAM"] = "1"
                exec_cmd.extend(
                    [
                        "exec",
                        "-s",
                        session_name,
                        "-f",
                        str(wrapper_file),
                        "--target",
                        telem_spec.target_label,
                        "--timeout",
                        str(final_ttl_seconds),
                    ]
                )
                try:
                    exec_proc = self.runner(
                        exec_cmd,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        check=False,
                        timeout=final_ttl_seconds + 120,
                    )
                except subprocess.TimeoutExpired:
                    exec_proc = subprocess.CompletedProcess(
                        exec_cmd, 124, stdout="", stderr="exec_timeout"
                    )
                    result_payload = {**result_payload, "exec_timeout": True}

                # Download result JSON (--no-stream so no second telemetry stream opens)
                local_res = work_dir / "result_out.json"
                dl_res = self.runner(
                    [
                        "bitflux-colab",
                        "--slot",
                        slot_key,
                        "--no-stream",
                        "download",
                        "-s",
                        session_name,
                        job.remote_result_path,
                        str(local_res),
                    ],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                    timeout=120,
                )
                if dl_res.returncode == 0 and local_res.is_file():
                    loaded = json.loads(local_res.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        result_payload = loaded
                else:
                    marked = _extract_marked_json(exec_proc.stdout or "", "__R6_RESULT_JSON__:")
                    if marked is not None:
                        result_payload = marked

                # Download updated checkpoint payload if worker wrote one
                local_cp_out = work_dir / "checkpoint_out.json"
                dl_cp = self.runner(
                    [
                        "bitflux-colab",
                        "--slot",
                        slot_key,
                        "--no-stream",
                        "download",
                        "-s",
                        session_name,
                        job.remote_checkpoint_path,
                        str(local_cp_out),
                    ],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                    timeout=120,
                )
                if dl_cp.returncode == 0 and local_cp_out.is_file():
                    cp_loaded = json.loads(local_cp_out.read_text(encoding="utf-8"))
                    if isinstance(cp_loaded, dict):
                        next_checkpoint_payload = cp_loaded
                else:
                    marked_cp = _extract_marked_json(exec_proc.stdout or "", "__R6_CHECKPOINT_JSON__:")
                    if marked_cp is not None:
                        next_checkpoint_payload = marked_cp

                if exec_proc.returncode != 0:
                    run_verdict = "FAILED"
                    result_payload = {
                        **result_payload,
                        "exit_code": exec_proc.returncode,
                    }
                elif job.is_pilot:
                    raw_v = str(result_payload.get("verdict", "")).strip().upper()
                    if result_payload.get("checkpoint_needed") is True or raw_v == "CHECKPOINTED":
                        run_verdict = "CHECKPOINTED"
                    else:
                        # MUST FIX 6: Queue evaluates the quantitative pilot metric itself!
                        pilot_passed, pilot_observed_val, _pilot_detail = (
                            evaluate_pilot_quantitative_gate(job.pilot_registration, result_payload)
                        )
                        run_verdict = "GO" if pilot_passed else "STOP"
                else:
                    raw_v = str(result_payload.get("verdict", "")).strip().upper()
                    if job.is_booking_test and raw_v == "GO":
                        run_verdict = "COMPLETED"
                    elif raw_v in VALID_RECEIPT_VERDICTS and raw_v != "NOT_RUN":
                        run_verdict = raw_v
                    elif result_payload.get("checkpoint_needed") is True:
                        run_verdict = "CHECKPOINTED"
                    else:
                        run_verdict = "COMPLETED"
        finally:
            with self._lock:
                self._active_worker_sessions.discard(session_name)
                owned_keys = tuple(self._owned_sessions[slot_key].keys())
                pre_keys = tuple(self._pre_existing_sessions[slot_key])

            try:
                assert_safe_to_stop_r6_session(
                    session_name,
                    owned_sessions=owned_keys,
                    pre_existing_sessions=pre_keys,
                )
                stop_outcome = session.stop()
                teardown_confirmed, stop_detail, end_strangers = _confirm_stop_with_sessions(
                    session, stop_outcome, baseline
                )
                # MUST FIX 4: Stop wall-clock timer ONLY AFTER stop is confirmed/finished!
                session_t1 = self._clock()
                active_elapsed_s = max(0.0, session_t1 - session_t0)
                total_elapsed_s = active_elapsed_s + prior_attempt_s
                minutes = round(total_elapsed_s / 60.0, 4)
                sku_rate = COLAB_SKUS[allocated_sku].cu_per_hr
                wall_units = round((active_elapsed_s / 3600.0) * sku_rate + prior_attempt_cu, 6)
                rep_units = result_payload.get("units_override")
                units = (
                    round(max(wall_units, float(rep_units)), 6)
                    if _is_finite_number(rep_units) and float(rep_units) >= 0.0
                    else wall_units
                )
                if not teardown_confirmed:
                    stop_warning = session.warning(StopOutcome(False, stop_detail))
                    print(stop_warning, file=sys.stderr, flush=True)
                    # MUST FIX 4: Unconfirmed stop MUST book the FULL reservation!
                    units = round(max(reserved_cu, units), 6)
                    if run_verdict in ("COMPLETED", "GO", "CHECKPOINTED"):
                        run_verdict = "ABORTED"

                # MUST FIX 4 + V3 (a) + V3.2: Post-session live balance-delta cross-check (balances never persisted)
                balance_after_cu = self._read_slot_balance(slot_key)
                delta_check = evaluate_balance_delta_guard(
                    booked_cu=units,
                    balance_before_cu=balance_before_cu,
                    balance_after_cu=balance_after_cu,
                    compute_pool=pool_label,
                    provision_unavailable=False,
                    verdict=run_verdict,
                    teardown_confirmed=teardown_confirmed,
                )
                if (
                    delta_check.halted
                    and delta_check.checked
                    and delta_check.balance_drop_cu is not None
                ):
                    units = round(max(units, delta_check.balance_drop_cu), 6)
                balance_checked = bool(
                    delta_check.checked
                    and (
                        not delta_check.halted
                        or delta_check.halt_kind == "zero_balance_drop_on_billed_run"
                    )
                )

                reg = job.pilot_registration
                clean_result = {
                    k: v
                    for k, v in result_payload.items()
                    if str(k).strip().lower() not in FORBIDDEN_RECEIPT_KEYS and k != "units_override"
                }
                streams_opened = self.stream_guard.opened_count((job.job_id, session_index))
                candidate_receipt = R6JobReceipt(
                    job_id=job.job_id,
                    session_index=session_index,
                    utc_date=target_day,
                    timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    lane=lane,
                    compute_pool=pool_label,
                    is_pilot=job.is_pilot,
                    commit=resolved_commit,
                    seed=int(job.seed),
                    input_hash=input_hash,
                    machine_type=allocated_sku,
                    precision=winning_verdict.precision,
                    minutes=minutes,
                    units=units,
                    result=clean_result,
                    verdict=run_verdict,
                    session_name=session_name,
                    teardown_confirmed=teardown_confirmed,
                    telemetry_streams_opened=streams_opened,
                    epistemic_label=job.epistemic_label,
                    kernel_authority=KERNEL_AUTHORITY,
                    pilot_question=reg.question if reg else "",
                    pilot_go_criterion=reg.go_criterion if reg else "",
                    pilot_stop_criterion=reg.stop_criterion if reg else "",
                    pilot_metric_name=reg.metric_name.strip() if reg else "",
                    pilot_comparison_op=reg.comparison_op if reg else "",
                    pilot_threshold=float(reg.threshold) if (reg and _is_finite_number(reg.threshold)) else None,
                    pilot_observed_value=pilot_observed_val,
                    pilot_prereg_path=reg.prereg_path.strip() if reg else "",
                    pilot_prereg_commit=reg.prereg_commit.strip() if reg else "",
                    reserve_draw=bool(job.allow_reserve_draw),
                    reserve_reason=job.reserve_reason.strip() if job.allow_reserve_draw else "",
                    balance_checked=balance_checked,
                    balance_drop_cu=delta_check.balance_drop_cu,
                    is_booking_test=bool(job.is_booking_test),
                )
                receipt_errs = validate_r6_receipt(candidate_receipt)
                if not receipt_errs:
                    booked_receipt = candidate_receipt
                else:
                    # MUST FIX 3: Always book spent units FIRST with a cleaned minimal receipt!
                    booked_receipt = build_minimal_spend_receipt(
                        job=job,
                        session_index=session_index,
                        utc_date=target_day,
                        compute_pool=pool_label,
                        commit=resolved_commit,
                        input_hash=input_hash,
                        machine_type=allocated_sku,
                        precision=winning_verdict.precision,
                        minutes=minutes,
                        units=units,
                        session_name=session_name,
                        teardown_confirmed=teardown_confirmed,
                        telemetry_streams_opened=streams_opened,
                        validation_errors=receipt_errs,
                        balance_checked=balance_checked,
                        balance_drop_cu=delta_check.balance_drop_cu,
                    )
                    receipt_validation_exc = R6ReceiptValidationError(
                        "Invalid Round-6 GPU receipt (spend booked via minimal receipt): "
                        + "; ".join(sanitize_validation_errors(receipt_errs))
                    )

                session_halt_details: dict[str, Any] | None = None
                halt_for_unconfirmed_stop = not teardown_confirmed
                if halt_for_unconfirmed_stop or delta_check.halted:
                    session_halt_reason, session_halt_details = _build_halt_payload(
                        slot_key=slot_key,
                        pool_label=pool_label,
                        session_name=session_name,
                        path_tag="session_end",
                        stop_confirmed=not halt_for_unconfirmed_stop,
                        unnamed_endpoints=end_strangers,
                        delta_check=delta_check,
                    )

                self.ledger.settle_reservation(
                    reservation.reservation_id,
                    receipt=booked_receipt,
                    halt_reason=session_halt_reason,
                    halt_details=session_halt_details,
                )

                with self._lock:
                    rp = self.receipt_path(job.job_id, session_index)
                    rp.parent.mkdir(parents=True, exist_ok=True)
                    rp.write_text(
                        json.dumps(booked_receipt.to_dict(), indent=2, sort_keys=True) + "\n",
                        encoding="utf-8",
                        newline="\n",
                    )

                    effective_verdict = booked_receipt.verdict
                    new_sessions_completed = session_index + 1
                    if effective_verdict == "CHECKPOINTED" and new_sessions_completed < job.max_sessions:
                        next_status = "CHECKPOINTED"
                    elif effective_verdict == "CHECKPOINTED":
                        next_status = "STOPPED"
                    else:
                        next_status = effective_verdict

                    safe_cp_payload = cp_state.checkpoint_payload
                    if next_checkpoint_payload is not None:
                        cp_serialized = json.dumps(next_checkpoint_payload, sort_keys=True)
                        if not find_pii_or_local_paths(cp_serialized) and not _walk_forbidden_keys(
                            next_checkpoint_payload
                        ):
                            safe_cp_payload = next_checkpoint_payload

                    updated_cp = R6CheckpointState(
                        job_id=job.job_id,
                        lane=lane,
                        status=next_status,
                        sessions_completed=new_sessions_completed,
                        max_sessions=job.max_sessions,
                        cumulative_units=round(cp_state.cumulative_units + booked_receipt.units, 6),
                        cumulative_minutes=round(cp_state.cumulative_minutes + booked_receipt.minutes, 4),
                        last_slot=slot_key,
                        last_machine_type=allocated_sku,
                        checkpoint_payload=safe_cp_payload,
                    )
                    save_checkpoint_state(self.checkpoint_path(job.job_id), updated_cp)
            finally:
                with self._lock:
                    if teardown_confirmed:
                        self._owned_sessions[slot_key].pop(session_name, None)
                    self._busy_slots.discard(slot_key)

        if not teardown_confirmed:
            raise MachineMayBeRunningError(stop_warning)
        if delta_check.halted:
            halt_msg = session_halt_reason or delta_check.halt_reason
            raise R6QueueHaltedError(halt_msg, [halt_msg])
        if receipt_validation_exc is not None:
            raise receipt_validation_exc
        assert booked_receipt is not None
        return booked_receipt

    def drain(
        self,
        jobs: Sequence[R6JobSpec],
        *,
        slots: Sequence[SlotPoolState] | None = None,
        utc_date: str | None = None,
        max_workers: int = R6_MAX_CONCURRENT_GPUS,
    ) -> list[R6JobReceipt]:
        """Run queued jobs across up to 3 GPU accounts concurrently, continuing checkpointed jobs."""
        workers = max(1, min(int(max_workers), R6_MAX_CONCURRENT_GPUS))
        pending: list[R6JobSpec] = list(jobs)
        for j in pending:
            self.enqueue(j)

        receipts: list[R6JobReceipt] = []
        try:
            while pending:
                batch: list[R6JobSpec] = []
                deferred: list[R6JobSpec] = []
                for job in pending:
                    cp = load_checkpoint_state(self.checkpoint_path(job.job_id))
                    if cp.status in ("COMPLETED", "GO", "STOP", "FAILED", "ABORTED"):
                        continue
                    if len(batch) < workers:
                        batch.append(job)
                    else:
                        deferred.append(job)
                if not batch:
                    break

                next_round: list[R6JobSpec] = list(deferred)
                if len(batch) == 1:
                    rec = self.run_job_session(batch[0], slots=slots, utc_date=utc_date)
                    receipts.append(rec)
                    cp_after = load_checkpoint_state(self.checkpoint_path(batch[0].job_id))
                    if cp_after.status == "CHECKPOINTED":
                        next_round.insert(0, batch[0])
                else:
                    with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                        futs = {
                            pool.submit(
                                self.run_job_session,
                                job,
                                slots=slots,
                                utc_date=utc_date,
                            ): job
                            for job in batch
                        }
                        for fut in as_completed(futs):
                            job = futs[fut]
                            rec = fut.result()
                            receipts.append(rec)
                            cp_after = load_checkpoint_state(self.checkpoint_path(job.job_id))
                            if cp_after.status == "CHECKPOINTED":
                                next_round.append(job)

                pending = next_round
                # Stop any owned idle machines between batches; report foreign/unnamed untouched.
                self.reap_idle_machines()
        finally:
            self.reap_idle_machines()
        return receipts


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    exit_on_sigterm()
    parser = argparse.ArgumentParser(
        description="Round-6 GPU Queue, 6,200 CU Cap, Checkpoint/Resume & Pilot-First Gate CLI"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight", help="Check a Round-6 GPU job against all caps & reserves")
    p_pre.add_argument("--job-id", required=True)
    p_pre.add_argument("--lane", required=True, choices=(*R6_WORK_LANES, R6_RESERVE_LANE))
    p_pre.add_argument("--title", default="Round-6 GPU Job")
    p_pre.add_argument("--precision", choices=sorted(VALID_PRECISIONS), default=PRECISION_FP64)
    p_pre.add_argument("--estimated-cu", type=float, required=True)
    p_pre.add_argument("--ttl-minutes", type=int, default=60)
    p_pre.add_argument("--sku", action="append", default=[])
    p_pre.add_argument("--is-pilot", action="store_true")
    p_pre.add_argument("--is-booking-test", action="store_true")
    p_pre.add_argument("--pilot-question", default="")
    p_pre.add_argument("--pilot-go", default="")
    p_pre.add_argument("--pilot-stop", default="")
    p_pre.add_argument("--pilot-metric", default="")
    p_pre.add_argument("--pilot-op", default="")
    p_pre.add_argument("--pilot-threshold", type=float, default=None)
    p_pre.add_argument("--pilot-prereg-path", default="")
    p_pre.add_argument("--pilot-prereg-commit", default="")
    p_pre.add_argument("--allow-reserve-draw", action="store_true")
    p_pre.add_argument("--reserve-reason", default="")
    p_pre.add_argument("--ledger", default=None)
    p_pre.add_argument("--allow-test-ledger", action="store_true")
    p_pre.add_argument("--u1-cu", type=float, default=None)
    p_pre.add_argument("--u2-cu", type=float, default=None)
    p_pre.add_argument("--u3-cu", type=float, default=None)

    p_insp = sub.add_parser("inspect-machines", help="Report running, foreign & unnamed machines")
    p_insp.add_argument("--state-dir", default=None)
    p_insp.add_argument("--ledger", default=None)
    p_insp.add_argument("--allow-test-ledger", action="store_true")

    p_sum = sub.add_parser("summary", help="Print zero-PII Round-6 lane spend & pilot summary")
    p_sum.add_argument("--ledger", default=None)
    p_sum.add_argument("--allow-test-ledger", action="store_true")

    p_unh = sub.add_parser(
        "unhalt",
        help=(
            "Verify live sessions across U1/U2/U3 and explicitly lift a shared-ledger halt "
            "(only after posting to MESSAGES.md which machine or balance was checked)"
        ),
        description=(
            "Verify live sessions across U1/U2/U3 and explicitly lift a shared-ledger halt. "
            "Operational rule: only invoke unhalt after posting to MESSAGES.md which machine "
            "or balance was checked."
        ),
    )
    p_unh.add_argument(
        "--reviewed-by",
        default="",
        help="First-name/role reviewer label (required for balance-unchecked or balance-drop halts)",
    )
    p_unh.add_argument("--ledger", default=None)
    p_unh.add_argument("--allow-test-ledger", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "preflight":
        ledger_path = Path(args.ledger) if args.ledger else canonical_r6_ledger_path()
        ledger = R6SpendLedger(ledger_path)
        if args.u1_cu is not None and args.u2_cu is not None and args.u3_cu is not None:
            slots = [
                SlotPoolState(slot="u1", authenticated=True, balance_cu=args.u1_cu),
                SlotPoolState(slot="u2", authenticated=True, balance_cu=args.u2_cu),
                SlotPoolState(slot="u3", authenticated=True, balance_cu=args.u3_cu),
            ]
            live_busy: set[str] = set()
        else:
            slots = load_live_slot_states_from_bitflux()
            live_busy = set()
            for slot_key in R6_ACCOUNT_PRIORITY:
                probe = PaidSession(slot=slot_key, name=f"{R6_SESSION_PREFIX}cli-probe-{slot_key}")
                if slot_has_any_running_machine(probe.listing()):
                    live_busy.add(slot_key)
        reg = (
            PilotRegistration(
                lane=args.lane,
                question=args.pilot_question,
                go_criterion=args.pilot_go,
                stop_criterion=args.pilot_stop,
                metric_name=args.pilot_metric,
                comparison_op=args.pilot_op,
                threshold=args.pilot_threshold,
                prereg_path=args.pilot_prereg_path,
                prereg_commit=args.pilot_prereg_commit,
            )
            if args.is_pilot
            else None
        )
        job = R6JobSpec(
            job_id=args.job_id,
            lane=args.lane,
            title=args.title,
            precision=args.precision,
            estimated_cu_per_session=args.estimated_cu,
            ttl_minutes=args.ttl_minutes,
            is_pilot=args.is_pilot,
            is_booking_test=args.is_booking_test,
            preferred_skus=tuple(args.sku),
            pilot_registration=reg,
            allow_reserve_draw=args.allow_reserve_draw,
            reserve_reason=args.reserve_reason,
        )
        verdict = evaluate_r6_preflight(
            job=job,
            slots=slots,
            ledger=ledger,
            busy_slots=live_busy,
            allow_test_ledger=bool(args.allow_test_ledger),
        )
        out = dataclasses.asdict(verdict)
        assert_zero_pii(json.dumps(out, sort_keys=True), context="r6_preflight_cli")
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0 if verdict.ok else 1

    if args.cmd == "inspect-machines":
        st_dir = Path(args.state_dir) if args.state_dir else canonical_r6_state_dir()
        ledger = R6SpendLedger(Path(args.ledger)) if args.ledger else R6SpendLedger.open_canonical()
        queue = R6GpuQueue(
            state_dir=st_dir,
            ledger=ledger,
            allow_test_ledger=bool(args.allow_test_ledger),
        )
        reports = {k: dataclasses.asdict(v) for k, v in queue.inspect_all_slots().items()}
        assert_zero_pii(json.dumps(reports, sort_keys=True), context="r6_inspect_cli")
        print(json.dumps(reports, indent=2, sort_keys=True))
        return 0

    if args.cmd == "summary":
        ledger_path = Path(args.ledger) if args.ledger else canonical_r6_ledger_path()
        errs = validate_r6_ledger_path(ledger_path, allow_test_ledger=bool(args.allow_test_ledger))
        if errs:
            raise R6BudgetExceededError(f"Invalid Round-6 ledger path: {'; '.join(errs)}", errs)
        ledger = R6SpendLedger(ledger_path)
        doc = {
            "total_cu_spent": ledger.total_cu_spent(),
            "total_cu_reserved": ledger.total_cu_reserved(),
            "total_cu_cap": R6_TOTAL_CU_CAP,
            "reserve_cu_drawn": ledger.reserve_cu_drawn(),
            "halted": ledger.halted,
            "halt_reason": ledger.halt_reason,
            "halt_details": ledger.halt_details,
            "unhalt_count": len(ledger.unhalt_history),
            "lanes": ledger.lane_summary(),
        }
        assert_zero_pii(json.dumps(doc, sort_keys=True), context="r6_summary_cli")
        print(json.dumps(doc, indent=2, sort_keys=True))
        return 0

    if args.cmd == "unhalt":
        ledger_path = Path(args.ledger) if args.ledger else canonical_r6_ledger_path()
        ledger = R6SpendLedger(ledger_path)
        res = unhalt_ledger(
            ledger=ledger,
            reviewed_by=args.reviewed_by,
            allow_test_ledger=bool(args.allow_test_ledger),
        )
        out = dataclasses.asdict(res)
        assert_zero_pii(json.dumps(out, sort_keys=True), context="r6_unhalt_cli")
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0 if res.ok else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
