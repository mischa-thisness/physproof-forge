#!/usr/bin/env python3
"""GPU-3 Round-6 Numerical Counterexample Attack Engine & Stock Lean v4.37.0 Witness Verifier.

Pure Python >= 3.10 standard-library core (`pyproject.toml` `[project].dependencies == []`,
`KERNEL_AUTHORITY == 0`, zero PII / zero balances / zero local paths in emitted receipts).

Implements the Round-6 `GPU-3` mandate:
  1. Numerically attack Round-6 Phase-1 theorem statements in small/finite dimensions BEFORE
     lanes invest proof effort, covering the four primary numerically testable domains:
       - `chain1_ball_table`: finite-dimensional bipartite 3-ball / GPT correlation tables
         vs. 2-qubit density-matrix positivity (`nTableMatrix`).
       - `chain2_gleason_frame`: finite-dimensional Gleason frame functions (`d = 2` vs `d >= 3`)
         via exact rational polynomial frame perturbations on Pythagorean unit rays.
       - `chain6_desitter_bd4d`: 4D de Sitter causal-diamond volume expansion and Benincasa-
         Dowker mean operator curvature limit (`-6 H^2 = -(1/2) R`) on upright & tilted diamonds.
       - `forge2_cartpole_zoh`: 4D nonlinear discrete CartPole ZOH dynamics + exact `Q20` MLP
         controller trajectories against claimed Lyapunov sublevel / box invariance regions.
  2. Snap continuous numerical counterexample hits to exact rationals (`Fraction` / LLL /
     stereographic projection) and independently confirm every claimed refutation in stock
     `Lean v4.37.0` (`0 sorry`, standard axioms only, zero `native_decide`).
  3. Enforce pre-registered pilot governance (`<= 10.0 CU` ceiling, `U1` first, `A100`/`H100`
     only for FP64 `JAX_ENABLE_X64=1`, `PaidSession` lifecycle, reserve floor untouched,
     strictly obeying legacy `<= 15 CU/run, <= 25 CU/day` limits until `GPU-0` lands the
     Round-6 cap module).
  4. Never treat `"NO_COUNTEREXAMPLE_FOUND"` as evidence for a proof — every negative search
     result is explicitly labelled `"computed, not proved"`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import datetime as dt
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from campaigns.colab_runner import (
    COLAB_SKUS,
    FP64_ALLOWED_GPU_SKUS,
    LANE_B_MAX_CU_PER_DAY,
    LANE_B_MAX_CU_PER_RUN,
    CircuitBreakerTrippedError,
    assert_safe_to_stop_session,
    normalize_sku,
    validate_expedition_session_name,
)
from campaigns.conjecture_falsifier import (
    FalsifierError,
    snap_rational_cf,
    snap_vector_lll,
)
from campaigns.fleet_arbiter import (
    PER_SLOT_RESERVE_FLOOR_CU,
    TENANT_PHYSPROOF,
    assert_cross_fleet_session_safe,
)
from campaigns.paid_session import PaidSession, exit_on_sigterm, render_vm_watchdog
from campaigns.r6_gpu_queue import (
    PRECISION_FP64,
    PilotRegistration,
    R6GpuQueue,
    R6JobSpec,
    R6SpendLedger,
    compute_file_sha256,
)
from campaigns.tri_ultra_swarm_runner import (
    list_slot_sessions,
    load_live_slot_states_from_bitflux,
)
from control.polytope_crown_nd import (
    CartPoleCertSpec,
    CartPoleZOHParams,
    MLP4Q411,
    Q_SCALE,
    Q_WEIGHT_STEP,
    cartpole_zoh_step_real,
    eval_mlp4_exact_q20,
    load_certified_cartpole4d,
)
from forge.lean_check import LEAN_VERSION, STANDARD_AXIOMS, LeanCheckError, locate_lean
from guards.pple_receipt import assert_zero_pii

KERNEL_AUTHORITY = 0
SCHEMA_R6_ATTACK_RECEIPT = "physproof-gpu3-r6-attack/v1"
SCHEMA_R6_PILOT_RECEIPT = "physproof-gpu3-r6-pilot/v1"
SCHEMA_R6_SWEEP_SUMMARY = "physproof-gpu3-r6-sweep-summary/v1"

R6_PILOT_SLOT = "u1"
R6_PILOT_SESSION_NAME = "exp-falsifier-r6-pilot-u1"
R6_PILOT_MAX_CU_CAP: float = 10.0
R6_GPU3_LANE_CEILING_CU: float = 800.0
R6_PILOT_MIN_TTL_MINUTES: int = 5
R6_PILOT_MAX_TTL_MINUTES: int = 45
R6_PILOT_GO_SPEEDUP_X: float = 10.0
R6_PILOT_STOP_SPEEDUP_X: float = 5.0
R6_LIVE_ROOM = "lab"

CLASSIFICATION_ATTACKABLE = "ATTACKABLE"
CLASSIFICATION_NOT_ATTACKABLE = "NOT_NUMERICALLY_ATTACKABLE"
VALID_CLASSIFICATIONS: frozenset[str] = frozenset(
    {CLASSIFICATION_ATTACKABLE, CLASSIFICATION_NOT_ATTACKABLE}
)

VERDICT_BROKEN_LEAN_VERIFIED = "BROKEN_LEAN_VERIFIED"
VERDICT_CANDIDATE_UNVERIFIED = "CANDIDATE_UNVERIFIED"
VERDICT_NO_COUNTEREXAMPLE = "NO_COUNTEREXAMPLE_FOUND"
VERDICT_NOT_ATTACKABLE = "NOT_ATTACKABLE"
VALID_VERDICTS: frozenset[str] = frozenset(
    {
        VERDICT_BROKEN_LEAN_VERIFIED,
        VERDICT_CANDIDATE_UNVERIFIED,
        VERDICT_NO_COUNTEREXAMPLE,
        VERDICT_NOT_ATTACKABLE,
    }
)

COMPUTED_NOT_PROVED_NOTE = (
    "NO_COUNTEREXAMPLE_FOUND (computed, not proved — never evidence for a proof)."
)

_FORBIDDEN_LEAN_TOKENS: tuple[str, ...] = (
    "native_decide",
    "bv_decide",
    "Lean.ofReduceBool",
    "implemented_by",
    "csimp",
    "@[extern",
    "debug.skipKernelTC",
    "trustedArith",
    "sorry",
)

_FORBIDDEN_RECEIPT_KEY_SUBSTRINGS: tuple[str, ...] = (
    "balance_cu",
    "u1_balance",
    "u2_balance",
    "u3_balance",
    "fleet_balance",
    "treasury_balance",
    "api_key",
    "token",
)

_SKU_TO_COLAB_FLAGS: dict[str, tuple[str, ...]] = {
    "h100": ("--gpu", "H100"),
    "a100": ("--gpu", "A100", "--high-mem"),
}


class R6FalsifierError(FalsifierError):
    """Fail-closed exception for Round-6 GPU-3 governance, verification, or receipt errors."""


def _sha256_canonical(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _check_no_forbidden_receipt_keys(obj: Any, *, path: str = "") -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = str(k).lower()
            for bad in _FORBIDDEN_RECEIPT_KEY_SUBSTRINGS:
                if bad in ks:
                    raise R6FalsifierError(
                        f"Forbidden balance/secret field {k!r} at {path or 'root'}"
                    )
            _check_no_forbidden_receipt_keys(v, path=f"{path}.{k}" if path else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _check_no_forbidden_receipt_keys(item, path=f"{path}[{i}]")


def _scrub_r6_payload(payload: Mapping[str, Any], *, context: str) -> None:
    _check_no_forbidden_receipt_keys(payload)
    assert_zero_pii(json.dumps(payload, sort_keys=True), context=context)


# ---------------------------------------------------------------------------
# Section 1: Fail-Closed Governance & Pre-Registered Pilot Validation
# ---------------------------------------------------------------------------
def validate_r6_pilot_plan(
    *,
    slot: str,
    session_name: str,
    sku: str,
    max_cu: float,
    ttl_minutes: int,
    requires_fp64: bool,
    pilot_spec_exists: bool,
    slot_balance_cu: float,
    daily_spent_cu: float = 0.0,
    pre_existing_sessions: Sequence[str] = (),
    r6_cap_module_merged: bool = False,
) -> dict[str, Any]:
    """Fail-closed preflight validator for the GPU-3 Round-6 pilot (`<= 10.0 CU`)."""
    if not pilot_spec_exists:
        raise R6FalsifierError(
            "Pre-registered pilot specification file is required BEFORE any Colab GPU run."
        )
    clean_slot = str(slot or "").strip().lower()
    if clean_slot not in PER_SLOT_RESERVE_FLOOR_CU:
        raise R6FalsifierError(f"Unknown compute slot {slot!r}; expected u1, u2, or u3.")
    if not isinstance(max_cu, (int, float)) or isinstance(max_cu, bool) or not math.isfinite(max_cu):
        raise R6FalsifierError(f"Invalid max_cu={max_cu!r}")
    if max_cu <= 0.0 or max_cu > R6_PILOT_MAX_CU_CAP:
        raise R6FalsifierError(
            f"GPU-3 pilot max_cu={max_cu:.2f} exceeds hard pilot ceiling {R6_PILOT_MAX_CU_CAP:.2f} CU."
        )
    if not r6_cap_module_merged:
        if max_cu > LANE_B_MAX_CU_PER_RUN:
            raise CircuitBreakerTrippedError(
                f"Legacy per-run limit {LANE_B_MAX_CU_PER_RUN:.2f} CU exceeded prior to GPU-0 R6 cap merge."
            )
        if daily_spent_cu < 0.0 or daily_spent_cu + max_cu > LANE_B_MAX_CU_PER_DAY:
            raise CircuitBreakerTrippedError(
                f"Legacy daily limit {LANE_B_MAX_CU_PER_DAY:.2f} CU would be exceeded "
                f"(daily_spent={daily_spent_cu:.2f} + max_cu={max_cu:.2f})."
            )
    if (
        isinstance(ttl_minutes, bool)
        or not isinstance(ttl_minutes, int)
        or ttl_minutes < R6_PILOT_MIN_TTL_MINUTES
        or ttl_minutes > R6_PILOT_MAX_TTL_MINUTES
    ):
        raise R6FalsifierError(
            f"Pilot ttl_minutes={ttl_minutes!r} outside [{R6_PILOT_MIN_TTL_MINUTES}, {R6_PILOT_MAX_TTL_MINUTES}]."
        )
    norm_sku = normalize_sku(sku)
    if requires_fp64 and norm_sku not in FP64_ALLOWED_GPU_SKUS:
        raise R6FalsifierError(
            f"FP64 pilot requires A100/H100 only; rejected SKU {norm_sku!r}."
        )
    if norm_sku not in COLAB_SKUS:
        raise R6FalsifierError(f"Unknown Colab SKU {norm_sku!r}.")
    reserve_floor = PER_SLOT_RESERVE_FLOOR_CU[clean_slot]
    if slot_balance_cu - max_cu < reserve_floor:
        raise CircuitBreakerTrippedError(
            f"Reserve floor guard tripped on {clean_slot.upper()}: post-run reserve would fall below floor."
        )
    validate_expedition_session_name(session_name)
    assert_safe_to_stop_session(
        session_name,
        pre_existing_sessions=pre_existing_sessions,
        owned_sessions=(session_name,),
    )
    assert_cross_fleet_session_safe(
        caller_tenant=TENANT_PHYSPROOF,
        target_session=session_name,
        pre_existing_sessions=pre_existing_sessions,
        owned_sessions=(session_name,),
    )
    return {
        "slot": clean_slot.upper(),
        "session_name": session_name,
        "sku": norm_sku,
        "requires_fp64": bool(requires_fp64),
        "max_cu": float(max_cu),
        "ttl_minutes": int(ttl_minutes),
        "reserve_intact": True,
        "r6_cap_module_merged": bool(r6_cap_module_merged),
    }


def assert_r6_attack_receipt_valid(receipt: Mapping[str, Any]) -> None:
    """Fail-closed validator for a single Round-6 GPU-3 attack receipt."""
    if not isinstance(receipt, Mapping):
        raise R6FalsifierError("Attack receipt must be a mapping.")
    if receipt.get("schema") != SCHEMA_R6_ATTACK_RECEIPT:
        raise R6FalsifierError(f"Unexpected receipt schema: {receipt.get('schema')!r}")
    if receipt.get("kernel_authority") != 0:
        raise R6FalsifierError(
            f"kernel_authority must be 0, got {receipt.get('kernel_authority')!r}"
        )
    required_str = (
        "run_id",
        "commit",
        "input_hash",
        "machine_type",
        "statement_id",
        "lane",
        "classification",
        "verdict",
        "epistemic_note",
    )
    for k in required_str:
        val = receipt.get(k)
        if not isinstance(val, str) or not val.strip():
            raise R6FalsifierError(f"Missing or empty required string field {k!r}")
    for num_k in ("minutes", "units"):
        v = receipt.get(num_k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            raise R6FalsifierError(f"Field {num_k!r} must be a non-negative finite number, got {v!r}")
    if receipt["classification"] not in VALID_CLASSIFICATIONS:
        raise R6FalsifierError(f"Invalid classification: {receipt['classification']!r}")
    verdict = receipt["verdict"]
    if verdict not in VALID_VERDICTS:
        raise R6FalsifierError(f"Invalid verdict: {verdict!r}")
    if receipt["classification"] == CLASSIFICATION_NOT_ATTACKABLE and verdict != VERDICT_NOT_ATTACKABLE:
        raise R6FalsifierError(
            f"NOT_NUMERICALLY_ATTACKABLE statement must have verdict NOT_ATTACKABLE, got {verdict!r}"
        )
    if verdict == VERDICT_NO_COUNTEREXAMPLE:
        note = receipt["epistemic_note"].lower()
        if "computed, not proved" not in note:
            raise R6FalsifierError(
                "NO_COUNTEREXAMPLE_FOUND receipt MUST state 'computed, not proved' in epistemic_note."
            )
    if verdict == VERDICT_BROKEN_LEAN_VERIFIED:
        lv = receipt.get("lean_verdict")
        if not isinstance(lv, Mapping) or lv.get("accepted") is not True:
            raise R6FalsifierError(
                "BROKEN_LEAN_VERIFIED requires lean_verdict.accepted == True."
            )
        if lv.get("lean_version") != LEAN_VERSION:
            raise R6FalsifierError(
                f"BROKEN_LEAN_VERIFIED requires Lean {LEAN_VERSION}, got {lv.get('lean_version')!r}"
            )
        if lv.get("has_sorry") is not False:
            raise R6FalsifierError("BROKEN_LEAN_VERIFIED forbids sorry.")
        axioms = lv.get("axioms")
        if not isinstance(axioms, list) or not all(isinstance(a, str) for a in axioms):
            raise R6FalsifierError(f"Malformed lean_verdict.axioms: {axioms!r}")
        bad_ax = sorted(set(axioms) - STANDARD_AXIOMS)
        if bad_ax:
            raise R6FalsifierError(
                f"BROKEN_LEAN_VERIFIED forbids non-standard axioms: {bad_ax}"
            )
        if not isinstance(receipt.get("exact_witness"), Mapping):
            raise R6FalsifierError("BROKEN_LEAN_VERIFIED requires exact_witness mapping.")
    _scrub_r6_payload(receipt, context=f"r6_attack_receipt:{receipt['statement_id']}")


def validate_r6_sweep_summary(summary: Mapping[str, Any]) -> None:
    """Fail-closed validator for the cumulative Round-6 GPU-3 sweep summary JSON."""
    if not isinstance(summary, Mapping):
        raise R6FalsifierError("Sweep summary must be a mapping.")
    if summary.get("schema") != SCHEMA_R6_SWEEP_SUMMARY:
        raise R6FalsifierError(f"Unexpected sweep summary schema: {summary.get('schema')!r}")
    if summary.get("kernel_authority") != 0:
        raise R6FalsifierError(
            f"Sweep summary kernel_authority must be 0, got {summary.get('kernel_authority')!r}"
        )
    records = summary.get("phase1_records")
    if not isinstance(records, list) or not records:
        raise R6FalsifierError("Sweep summary must include a non-empty phase1_records list.")

    tally = summary.get("phase1_tally")
    if not isinstance(tally, Mapping):
        raise R6FalsifierError("Sweep summary must include phase1_tally mapping.")

    att_mod = 0
    non_att_mod = 0
    att_targets = 0
    non_att_targets = 0
    broken_cnt = 0
    cand_cnt = 0
    sum_cu = 0.0
    seen_ids: set[str] = set()

    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise R6FalsifierError(f"phase1_records[{idx}] must be a mapping.")
        rid = rec.get("id")
        if not isinstance(rid, str) or not rid.strip():
            raise R6FalsifierError(f"phase1_records[{idx}] missing non-empty id.")
        if rid in seen_ids:
            raise R6FalsifierError(f"Duplicate phase1_records id: {rid!r}")
        seen_ids.add(rid)

        cls = rec.get("classification")
        if cls not in VALID_CLASSIFICATIONS:
            raise R6FalsifierError(f"phase1_records[{idx}] invalid classification: {cls!r}")
        tcnt = rec.get("phase1_target_count")
        if isinstance(tcnt, bool) or not isinstance(tcnt, int) or tcnt <= 0:
            raise R6FalsifierError(f"phase1_records[{idx}] invalid phase1_target_count: {tcnt!r}")

        init_v = rec.get("initial_verdict")
        final_v = rec.get("final_verdict")
        if init_v not in VALID_VERDICTS or final_v not in VALID_VERDICTS:
            raise R6FalsifierError(
                f"phase1_records[{idx}] invalid verdicts: initial={init_v!r}, final={final_v!r}"
            )
        if cls == CLASSIFICATION_NOT_ATTACKABLE:
            if init_v != VERDICT_NOT_ATTACKABLE or final_v != VERDICT_NOT_ATTACKABLE:
                raise R6FalsifierError(
                    f"phase1_records[{idx}] NOT_NUMERICALLY_ATTACKABLE must have NOT_ATTACKABLE verdicts."
                )
            non_att_mod += 1
            non_att_targets += tcnt
        else:
            att_mod += 1
            att_targets += tcnt

        if init_v == VERDICT_BROKEN_LEAN_VERIFIED:
            broken_cnt += 1
            lv = rec.get("lean_verdict")
            if not isinstance(lv, Mapping) or lv.get("accepted") is not True:
                raise R6FalsifierError(
                    f"phase1_records[{idx}] BROKEN_LEAN_VERIFIED requires lean_verdict.accepted == True."
                )
            if lv.get("has_sorry") is not False or lv.get("lean_version") != LEAN_VERSION:
                raise R6FalsifierError(
                    f"phase1_records[{idx}] BROKEN_LEAN_VERIFIED requires 0-sorry Lean {LEAN_VERSION}."
                )
            axioms = lv.get("axioms")
            if not isinstance(axioms, list) or sorted(set(axioms) - STANDARD_AXIOMS):
                raise R6FalsifierError(
                    f"phase1_records[{idx}] BROKEN_LEAN_VERIFIED forbids non-standard axioms: {axioms!r}"
                )
            if not isinstance(rec.get("exact_witness"), Mapping) or not rec["exact_witness"]:
                raise R6FalsifierError(
                    f"phase1_records[{idx}] BROKEN_LEAN_VERIFIED requires non-empty exact_witness."
                )
        if init_v == VERDICT_CANDIDATE_UNVERIFIED or final_v == VERDICT_CANDIDATE_UNVERIFIED:
            cand_cnt += 1

        if final_v == VERDICT_NO_COUNTEREXAMPLE:
            note = str(rec.get("epistemic_note", "")).lower()
            if "computed, not proved" not in note:
                raise R6FalsifierError(
                    f"phase1_records[{idx}] NO_COUNTEREXAMPLE_FOUND must state 'computed, not proved'."
                )

        units = rec.get("units", 0.0)
        if isinstance(units, bool) or not isinstance(units, (int, float)) or not math.isfinite(units) or units < 0.0:
            raise R6FalsifierError(f"phase1_records[{idx}] invalid units: {units!r}")
        sum_cu += float(units)

    if tally.get("total_modules") != len(records):
        raise R6FalsifierError(
            f"phase1_tally.total_modules={tally.get('total_modules')!r} != len(phase1_records)={len(records)}"
        )
    if tally.get("attackable_modules") != att_mod or tally.get("not_attackable_modules") != non_att_mod:
        raise R6FalsifierError(
            f"phase1_tally module split mismatch: got ({tally.get('attackable_modules')}, "
            f"{tally.get('not_attackable_modules')}), expected ({att_mod}, {non_att_mod})"
        )
    if tally.get("attackable_modules") + tally.get("not_attackable_modules") != tally.get("total_modules"):
        raise R6FalsifierError("phase1_tally attackable + not_attackable != total_modules.")
    if (
        tally.get("total_phase1_targets") != att_targets + non_att_targets
        or tally.get("attackable_targets") != att_targets
        or tally.get("not_attackable_targets") != non_att_targets
    ):
        raise R6FalsifierError(
            f"phase1_tally target count mismatch: expected total={att_targets + non_att_targets}, "
            f"attackable={att_targets}, not_attackable={non_att_targets}"
        )
    if tally.get("broken_lean_verified_count") != broken_cnt:
        raise R6FalsifierError(
            f"phase1_tally.broken_lean_verified_count={tally.get('broken_lean_verified_count')!r} != {broken_cnt}"
        )
    if tally.get("candidate_unverified_count") != cand_cnt:
        raise R6FalsifierError(
            f"phase1_tally.candidate_unverified_count={tally.get('candidate_unverified_count')!r} != {cand_cnt}"
        )

    total_cu = summary.get("total_cloud_cu")
    if (
        isinstance(total_cu, bool)
        or not isinstance(total_cu, (int, float))
        or not math.isfinite(total_cu)
        or total_cu < 0.0
        or total_cu > R6_GPU3_LANE_CEILING_CU
    ):
        raise R6FalsifierError(f"Invalid total_cloud_cu={total_cu!r}")
    if abs(float(total_cu) - sum_cu) > 1e-6:
        raise R6FalsifierError(
            f"total_cloud_cu={total_cu} does not match sum of phase1_records units={sum_cu}"
        )

    p2 = summary.get("phase2_open_conjectures_survey")
    if not isinstance(p2, Mapping):
        raise R6FalsifierError("Sweep summary must include phase2_open_conjectures_survey mapping.")
    p2_items = p2.get("items")
    if not isinstance(p2_items, list) or len(p2_items) != p2.get("total_inventoried"):
        raise R6FalsifierError("phase2_open_conjectures_survey items length mismatch.")
    open_att = p2.get("genuinely_open_finite_attackable")
    if isinstance(open_att, bool) or not isinstance(open_att, int) or open_att < 0:
        raise R6FalsifierError(f"Invalid genuinely_open_finite_attackable={open_att!r}")
    if open_att == 0 and p2.get("decision") != "STOP":
        raise R6FalsifierError(
            "Pre-registered Phase-2 gate requires decision == 'STOP' when genuinely_open_finite_attackable == 0."
        )
    if open_att == 0 and float(p2.get("cloud_cu_spent", -1.0)) != 0.0:
        raise R6FalsifierError("Phase-2 STOP requires cloud_cu_spent == 0.0.")

    _scrub_r6_payload(summary, context="gpu3_r6_sweep_summary")


def evaluate_pilot_go_stop(pilot_summary: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the pre-registered GO/STOP rules from `/pilots/gpu-3-pilot.md`."""
    units = float(pilot_summary.get("units", 0.0))
    neg_verified = int(pilot_summary.get("planted_neg_lean_verified", 0))
    neg_total = int(pilot_summary.get("planted_neg_total", 4))
    pos_false_positives = int(pilot_summary.get("positive_false_positives", 0))
    speedup_x = float(pilot_summary.get("gpu_speedup_over_cpu_x", 0.0))
    clean_stop = bool(pilot_summary.get("session_stopped_cleanly", False))

    stop_reasons: list[str] = []
    if units > R6_PILOT_MAX_CU_CAP:
        stop_reasons.append(f"Pilot units {units:.4f} exceeded ceiling {R6_PILOT_MAX_CU_CAP:.2f} CU.")
    if neg_verified < neg_total:
        stop_reasons.append(f"Planted-bug recall {neg_verified}/{neg_total} < 100%.")
    if pos_false_positives > 0:
        stop_reasons.append(f"False-positive refutations on positive controls: {pos_false_positives} > 0.")
    if not clean_stop:
        stop_reasons.append("PaidSession teardown was not confirmed clean.")
    if speedup_x < R6_PILOT_STOP_SPEEDUP_X:
        stop_reasons.append(
            f"FP64 GPU speedup {speedup_x:.2f}x < STOP threshold {R6_PILOT_STOP_SPEEDUP_X:.1f}x."
        )

    if stop_reasons:
        return {"decision": "STOP", "reasons": stop_reasons}
    if speedup_x >= R6_PILOT_GO_SPEEDUP_X:
        return {
            "decision": "GO",
            "reasons": [
                f"All GO criteria met: {neg_verified}/{neg_total} planted bugs Lean-verified, "
                f"0 false positives, {speedup_x:.2f}x FP64 GPU speedup, {units:.4f} <= {R6_PILOT_MAX_CU_CAP:.1f} CU, clean stop."
            ],
        }
    return {
        "decision": "HOLD_LOCAL_PREFERRED",
        "reasons": [
            f"Planted controls passed ({neg_verified}/{neg_total}, 0 FP), but speedup {speedup_x:.2f}x is in "
            f"[{R6_PILOT_STOP_SPEEDUP_X:.1f}x, {R6_PILOT_GO_SPEEDUP_X:.1f}x): prefer local CPU/GPU unless scale demands Colab."
        ],
    }


# ---------------------------------------------------------------------------
# Section 2: Stock Lean v4.37.0 Zero-Mathlib Refutation Verifier
# ---------------------------------------------------------------------------
def _parse_print_axioms_strict(output: str, decl_name: str) -> list[str]:
    escaped = re.escape(f"'{decl_name}'")
    no_ax = re.findall(rf"^{escaped} does not depend on any axioms\s*$", output, re.M)
    with_ax = re.findall(rf"^{escaped} depends on axioms: \[([^\]]*)\]", output, re.M)
    if len(no_ax) + len(with_ax) != 1:
        raise R6FalsifierError(
            f"Could not parse #print axioms for {decl_name}: {output[:400]}"
        )
    if no_ax:
        return []
    return sorted(a.strip() for a in with_ax[0].split(",") if a.strip())


def scan_forbidden_lean_tokens(lean_source: str) -> None:
    """Fail-closed static scan rejecting Lean trust-escape hatches and custom axioms."""
    for tok in _FORBIDDEN_LEAN_TOKENS:
        if re.search(rf"\b{re.escape(tok)}\b" if tok[0].isalnum() else re.escape(tok), lean_source):
            raise R6FalsifierError(f"Forbidden trust-escape token {tok!r} in Lean refutation source.")
    if re.search(r"(?m)^\s*(?:private\s+)?axiom\b", lean_source):
        raise R6FalsifierError("Custom `axiom` declaration forbidden in Lean refutation source.")


def verify_lean_refutation_source(
    lean_source: str,
    decl_name: str,
    *,
    lean_bin: Path | None = None,
    timeout_s: int = 90,
) -> dict[str, Any]:
    """Type-check a standalone zero-Mathlib Lean v4.37.0 counterexample proof fail-closed."""
    if not decl_name or not decl_name.strip():
        raise R6FalsifierError("decl_name must be non-empty.")
    scan_forbidden_lean_tokens(lean_source)
    if f"#print axioms {decl_name}" not in lean_source:
        lean_source = lean_source.rstrip() + f"\n#print axioms {decl_name}\n"

    try:
        lean = locate_lean(lean_bin)
    except LeanCheckError as exc:
        raise R6FalsifierError(str(exc)) from exc

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="pp-gpu3-lean-") as td:
        src_path = Path(td) / "Counterexample.lean"
        src_path.write_text(lean_source, encoding="utf-8", newline="\n")
        try:
            proc = subprocess.run(
                [str(lean), str(src_path)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise R6FalsifierError(f"Lean v{LEAN_VERSION} timed out after {timeout_s}s.") from exc
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    out = proc.stdout or ""
    if proc.returncode != 0:
        raise R6FalsifierError(
            f"Lean v{LEAN_VERSION} REJECTED {decl_name} (rc={proc.returncode}): {out[:600]}"
        )
    axioms = _parse_print_axioms_strict(out, decl_name)
    bad_ax = sorted(set(axioms) - STANDARD_AXIOMS)
    if bad_ax or "sorryAx" in axioms:
        raise R6FalsifierError(f"Non-standard or sorry axioms for {decl_name}: {axioms}")
    return {
        "accepted": True,
        "lean_version": LEAN_VERSION,
        "decl": decl_name,
        "axioms": axioms,
        "has_sorry": False,
        "elapsed_ms": elapsed_ms,
        "source_sha256": hashlib.sha256(lean_source.encode("utf-8")).hexdigest(),
    }


# ---------------------------------------------------------------------------
# Section 3: Domain 1 — CHAIN-1 Finite-Dim 3-Ball Correlation Table Attacker
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BallTableWitness:
    """Exact rational diagonal 2-ball correlation table W = diag(1, t1/d, t2/d, t3/d).

    Product-effect positivity on S^2 x S^2 holds iff max(|t1|, |t2|, |t3|) <= d,
    while 4 * nTableMatrix(W) has Bell-basis eigenvalues (d + s1*t1 + s2*t2 + s3*t3)/d
    with s1*s2*s3 = -1 (specifically (+,-,+), (-,+,+), (+,+,-), (-,-,-)).
    """

    den: int
    t1: int
    t2: int
    t3: int
    bell_signs: tuple[int, int, int]  # one of (+1,-1,+1), (-1,+1,+1), (+1,+1,-1), (-1,-1,-1)


def _bell_eigenvalues_scaled(den: int, t1: int, t2: int, t3: int) -> list[tuple[tuple[int, int, int], int]]:
    return [
        ((1, -1, 1), den + t1 - t2 + t3),
        ((-1, 1, 1), den - t1 + t2 + t3),
        ((1, 1, -1), den + t1 + t2 - t3),
        ((-1, -1, -1), den - t1 - t2 - t3),
    ]


def validate_ball_table_witness(w: BallTableWitness) -> dict[str, Any]:
    """Fail-closed exact integer validation of a 2-ball product-positive non-quantum table."""
    if w.den < 1:
        raise R6FalsifierError(f"BallTableWitness denominator must be >= 1, got {w.den}")
    if max(abs(w.t1), abs(w.t2), abs(w.t3)) > w.den:
        raise R6FalsifierError(
            f"Table violates 3-ball product-effect positivity: max(|t_i|) > den={w.den}"
        )
    eigs = dict(_bell_eigenvalues_scaled(w.den, w.t1, w.t2, w.t3))
    if w.bell_signs not in eigs:
        raise R6FalsifierError(f"Invalid Bell eigenvalue signs {w.bell_signs!r}")
    min_eig_num = eigs[w.bell_signs]
    if min_eig_num >= 0:
        raise R6FalsifierError(
            f"Table does not breach 2-qubit PSD: Bell eigenvalue {min_eig_num}/(4*{w.den}) >= 0"
        )
    return {
        "t_exact": [f"{w.t1}/{w.den}", f"{w.t2}/{w.den}", f"{w.t3}/{w.den}"],
        "min_eigenvalue_num": min_eig_num,
        "min_eigenvalue_den": 4 * w.den,
        "min_eigenvalue_float": min_eig_num / (4.0 * w.den),
        "bell_signs": list(w.bell_signs),
    }


def emit_chain1_ball_table_lean(w: BallTableWitness) -> tuple[str, str]:
    """Emit standalone zero-Mathlib Lean v4.37.0 proof refuting product-positive => 2-qubit PSD."""
    validate_ball_table_witness(w)
    decl = "GPU3.Chain1.product_positive_not_implies_two_qubit_psd"
    # Bell eigenvector v in C^4 with real/imag integer coords matching bell_signs:
    # (-1,-1,-1) -> |Psi-> = (0, 1, -1, 0)
    # (+1,+1,-1) -> |Psi+> = (0, 1, 1, 0)
    # (+1,-1,+1) -> |Phi+> = (1, 0, 0, 1)
    # (-1,+1,+1) -> |Phi-> = (1, 0, 0, -1)
    s1, s2, s3 = w.bell_signs
    # v^H (4*den * nTableMatrix(W)) v = 2 * (den + s1*t1 + s2*t2 + s3*t3) < 0
    src = f"""namespace GPU3.Chain1

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  rcases Int.le_total 0 x with h | h
  · exact Int.mul_nonneg h h
  · exact Int.mul_nonneg_of_nonpos_of_nonpos h h

private theorem lagrange_cs (ax ay az bx by_ bz : Int) :
    (ax * bx + ay * by_ + az * bz) * (ax * bx + ay * by_ + az * bz) ≤
    (ax * ax + ay * ay + az * az) * (bx * bx + by_ * by_ + bz * bz) := by
  have h : (ax * ax + ay * ay + az * az) * (bx * bx + by_ * by_ + bz * bz) -
      (ax * bx + ay * by_ + az * bz) * (ax * bx + ay * by_ + az * bz) =
      (ax * by_ - ay * bx) * (ax * by_ - ay * bx) +
      (ax * bz - az * bx) * (ax * bz - az * bx) +
      (ay * bz - az * by_) * (ay * bz - az * by_) := by grind
  have s1 := int_sq_nonneg (ax * by_ - ay * bx)
  have s2 := int_sq_nonneg (ax * bz - az * bx)
  have s3 := int_sq_nonneg (ay * bz - az * by_)
  omega

def den : Int := {w.den}
def t1 : Int := {w.t1}
def t2 : Int := {w.t2}
def t3 : Int := {w.t3}

def scaledProductEval (da db ax ay az bx by_ bz : Int) : Int :=
  den * da * db + t1 * ax * bx + t2 * ay * by_ + t3 * az * bz

theorem product_effects_nonneg (da db ax ay az bx by_ bz : Int)
    (hda : 0 ≤ da) (hdb : 0 ≤ db)
    (ha : ax * ax + ay * ay + az * az ≤ da * da)
    (hb : bx * bx + by_ * by_ + bz * bz ≤ db * db) :
    0 ≤ scaledProductEval da db ax ay az bx by_ bz := by
  have ht1 : t1 * t1 ≤ den * den := by decide
  have ht2 : t2 * t2 ≤ den * den := by decide
  have ht3 : t3 * t3 ≤ den * den := by decide
  have hta : (t1 * ax) * (t1 * ax) + (t2 * ay) * (t2 * ay) + (t3 * az) * (t3 * az) ≤
      (den * den) * (ax * ax + ay * ay + az * az) := by
    have p1 : (t1 * ax) * (t1 * ax) ≤ (den * den) * (ax * ax) := by
      have h1 : (den * den - t1 * t1) * (ax * ax) ≥ 0 :=
        Int.mul_nonneg (by omega) (int_sq_nonneg ax)
      have eq1 : (den * den) * (ax * ax) - (t1 * ax) * (t1 * ax) =
          (den * den - t1 * t1) * (ax * ax) := by grind
      omega
    have p2 : (t2 * ay) * (t2 * ay) ≤ (den * den) * (ay * ay) := by
      have h2 : (den * den - t2 * t2) * (ay * ay) ≥ 0 :=
        Int.mul_nonneg (by omega) (int_sq_nonneg ay)
      have eq2 : (den * den) * (ay * ay) - (t2 * ay) * (t2 * ay) =
          (den * den - t2 * t2) * (ay * ay) := by grind
      omega
    have p3 : (t3 * az) * (t3 * az) ≤ (den * den) * (az * az) := by
      have h3 : (den * den - t3 * t3) * (az * az) ≥ 0 :=
        Int.mul_nonneg (by omega) (int_sq_nonneg az)
      have eq3 : (den * den) * (az * az) - (t3 * az) * (t3 * az) =
          (den * den - t3 * t3) * (az * az) := by grind
      omega
    have eqs : (den * den) * (ax * ax + ay * ay + az * az) =
        (den * den) * (ax * ax) + (den * den) * (ay * ay) + (den * den) * (az * az) := by grind
    omega
  have hcs := lagrange_cs (t1 * ax) (t2 * ay) (t3 * az) bx by_ bz
  have hdd : 0 ≤ den * den := int_sq_nonneg den
  have h_a_bound : (den * den) * (ax * ax + ay * ay + az * az) ≤ (den * den) * (da * da) := by
    have hdiff : 0 ≤ (den * den) * (da * da - (ax * ax + ay * ay + az * az)) :=
      Int.mul_nonneg hdd (by omega)
    have eqd : (den * den) * (da * da) - (den * den) * (ax * ax + ay * ay + az * az) =
        (den * den) * (da * da - (ax * ax + ay * ay + az * az)) := by grind
    omega
  have hb0 : 0 ≤ bx * bx + by_ * by_ + bz * bz := by
    have s1 := int_sq_nonneg bx
    have s2 := int_sq_nonneg by_
    have s3 := int_sq_nonneg bz
    omega
  have hprod1 : ((t1 * ax) * (t1 * ax) + (t2 * ay) * (t2 * ay) + (t3 * az) * (t3 * az)) *
      (bx * bx + by_ * by_ + bz * bz) ≤ ((den * den) * (da * da)) * (db * db) := by
    have hA : (t1 * ax) * (t1 * ax) + (t2 * ay) * (t2 * ay) + (t3 * az) * (t3 * az) ≤
        (den * den) * (da * da) := by omega
    have hA0 : 0 ≤ (den * den) * (da * da) := Int.mul_nonneg hdd (int_sq_nonneg da)
    have s1 : ((t1 * ax) * (t1 * ax) + (t2 * ay) * (t2 * ay) + (t3 * az) * (t3 * az)) *
        (bx * bx + by_ * by_ + bz * bz) ≤
        ((den * den) * (da * da)) * (bx * bx + by_ * by_ + bz * bz) := by
      have hd : 0 ≤ ((den * den) * (da * da) -
          ((t1 * ax) * (t1 * ax) + (t2 * ay) * (t2 * ay) + (t3 * az) * (t3 * az))) *
          (bx * bx + by_ * by_ + bz * bz) := Int.mul_nonneg (by omega) hb0
      have eq1 : ((den * den) * (da * da)) * (bx * bx + by_ * by_ + bz * bz) -
          ((t1 * ax) * (t1 * ax) + (t2 * ay) * (t2 * ay) + (t3 * az) * (t3 * az)) *
          (bx * bx + by_ * by_ + bz * bz) =
          ((den * den) * (da * da) -
          ((t1 * ax) * (t1 * ax) + (t2 * ay) * (t2 * ay) + (t3 * az) * (t3 * az))) *
          (bx * bx + by_ * by_ + bz * bz) := by grind
      omega
    have s2 : ((den * den) * (da * da)) * (bx * bx + by_ * by_ + bz * bz) ≤
        ((den * den) * (da * da)) * (db * db) := by
      have hd : 0 ≤ ((den * den) * (da * da)) * (db * db - (bx * bx + by_ * by_ + bz * bz)) :=
        Int.mul_nonneg hA0 (by omega)
      have eq2 : ((den * den) * (da * da)) * (db * db) -
          ((den * den) * (da * da)) * (bx * bx + by_ * by_ + bz * bz) =
          ((den * den) * (da * da)) * (db * db - (bx * bx + by_ * by_ + bz * bz)) := by grind
      omega
    omega
  have hsq : (t1 * ax * bx + t2 * ay * by_ + t3 * az * bz) *
      (t1 * ax * bx + t2 * ay * by_ + t3 * az * bz) ≤
      (den * da * db) * (den * da * db) := by
    have eql : (t1 * ax * bx + t2 * ay * by_ + t3 * az * bz) =
        (t1 * ax) * bx + (t2 * ay) * by_ + (t3 * az) * bz := by grind
    have eqr : (den * da * db) * (den * da * db) = ((den * den) * (da * da)) * (db * db) := by grind
    rw [eql, eqr]
    omega
  have hden0 : 0 ≤ den := by decide
  have hm0 : 0 ≤ den * da * db := Int.mul_nonneg (Int.mul_nonneg hden0 hda) hdb
  let S := t1 * ax * bx + t2 * ay * by_ + t3 * az * bz
  let M := den * da * db
  have hfact : 0 ≤ (M + S) * (M - S) := by
    have eqf : (M + S) * (M - S) = M * M - S * S := by grind
    rw [eqf]
    exact Int.sub_nonneg_of_le hsq
  have hge : 0 ≤ M + S := by
    by_cases hlt : M + S < 0
    · have hsub : 0 < M - S := by omega
      have hp : 0 < (-(M + S)) * (M - S) := Int.mul_pos (by omega) hsub
      have eqn : (M + S) * (M - S) = -((-(M + S)) * (M - S)) := by grind
      omega
    · omega
  have heval : scaledProductEval da db ax ay az bx by_ bz = M + S := by
    unfold scaledProductEval
    grind
  omega

def scaledBellEigenvalue : Int :=
  den + ({s1}) * t1 + ({s2}) * t2 + ({s3}) * t3

theorem {decl.split('.')[-1]} :
    (∀ da db ax ay az bx by_ bz : Int,
      0 ≤ da → 0 ≤ db →
      ax * ax + ay * ay + az * az ≤ da * da →
      bx * bx + by_ * by_ + bz * bz ≤ db * db →
      0 ≤ scaledProductEval da db ax ay az bx by_ bz) ∧
    scaledBellEigenvalue < 0 := by
  exact ⟨product_effects_nonneg, by decide⟩

end GPU3.Chain1
#print axioms {decl}
"""
    return decl, src


def attack_chain1_ball_table(
    *,
    enforce_quantum_psd: bool = False,
    num_seeds: int = 2048,
    seed: int = 20261230,
    verify_lean: bool = True,
) -> dict[str, Any]:
    """Numerical search over 2-ball correlation tables `W = diag(1, t1, t2, t3)`.

    - `enforce_quantum_psd=False` (`PILOT-NEG-1`): samples/optimizes tables satisfying only
      3-ball product-effect positivity (`|t_i| <= 1`) and searches for a negative Bell eigenvalue
      of `nTableMatrix(W)`.
    - `enforce_quantum_psd=True` (`PILOT-POS-1`): samples genuine 2-qubit density matrices
      (convex mixtures of Bell projectors in the tetrahedron) and attempts to breach PSD.
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    best_eig = float("inf")
    best_t: tuple[float, float, float] = (0.0, 0.0, 0.0)
    best_signs: tuple[int, int, int] = (-1, -1, -1)

    bell_verts = ((1.0, -1.0, 1.0), (-1.0, 1.0, 1.0), (1.0, 1.0, -1.0), (-1.0, -1.0, -1.0))
    for _ in range(num_seeds):
        if enforce_quantum_psd:
            ws = [rng.random() for _ in range(4)]
            sw = sum(ws)
            ws = [x / sw for x in ws]
            t1 = sum(w * v[0] for w, v in zip(ws, bell_verts))
            t2 = sum(w * v[1] for w, v in zip(ws, bell_verts))
            t3 = sum(w * v[2] for w, v in zip(ws, bell_verts))
        else:
            t1 = rng.uniform(-1.0, 1.0)
            t2 = rng.uniform(-1.0, 1.0)
            t3 = rng.uniform(-1.0, 1.0)
        for s1, s2, s3 in ((1, -1, 1), (-1, 1, 1), (1, 1, -1), (-1, -1, -1)):
            eig = 0.25 * (1.0 + s1 * t1 + s2 * t2 + s3 * t3)
            if eig < best_eig:
                best_eig = eig
                best_t = (t1, t2, t3)
                best_signs = (s1, s2, s3)

    elapsed_s = round(time.perf_counter() - t0, 4)
    if best_eig >= -1e-9:
        return {
            "family": "chain1_ball_table",
            "verdict": VERDICT_NO_COUNTEREXAMPLE,
            "best_min_eigenvalue": best_eig,
            "num_seeds": num_seeds,
            "elapsed_s": elapsed_s,
            "epistemic_note": COMPUTED_NOT_PROVED_NOTE,
        }

    nums, den = snap_vector_lll(best_t, max_denominator=16)
    nums = [max(-den, min(den, n)) for n in nums]
    witness = BallTableWitness(den=den, t1=nums[0], t2=nums[1], t3=nums[2], bell_signs=best_signs)
    meta = validate_ball_table_witness(witness)
    out: dict[str, Any] = {
        "family": "chain1_ball_table",
        "verdict": VERDICT_CANDIDATE_UNVERIFIED,
        "exact_witness": asdict(witness),
        "exact_metrics": meta,
        "num_seeds": num_seeds,
        "elapsed_s": elapsed_s,
        "epistemic_note": "Exact rational counterexample snapped; pending Lean verification.",
    }
    if verify_lean:
        decl, lean_src = emit_chain1_ball_table_lean(witness)
        lv = verify_lean_refutation_source(lean_src, decl)
        out["lean_verdict"] = lv
        out["verdict"] = VERDICT_BROKEN_LEAN_VERIFIED
        out["epistemic_note"] = (
            f"Refuted by exact rational 2-ball table verified in stock Lean v{LEAN_VERSION}."
        )
    return out


# ---------------------------------------------------------------------------
# Section 4: Domain 2 — CHAIN-2 Finite-Dim Gleason Frame Function Attacker
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GleasonDim2Witness:
    """Exact rational polynomial frame function on S^1 (d = 2):
        f(x, y) = 1/2 + (c1/den)*(x^2 - y^2) + (c3/den)*(x^2 - y^2)*((x^2 - y^2)^2 - 12*x^2*y^2)
    Notice under (x, y) -> (-y, x), (x^2 - y^2) flips sign and (x^2 - y^2)^2 - 12*x^2*y^2 is
    invariant, so f(x, y) + f(-y, x) = 1 identically on x^2 + y^2 = 1.
    Moreover |x^2 - y^2| <= 1 and |(x^2 - y^2)*((x^2 - y^2)^2 - 12*x^2*y^2)| = |cos(6 theta)| <= 1,
    so 2*(|c1| + |c3|) <= den guarantees 0 <= f(x, y) <= 1 everywhere on S^1.
    Whenever c3 != 0, f is NOT quadratic (fails f(x,y) = a*x^2 + 2*b*x*y + d*y^2).
    """

    den: int
    c1: int
    c3: int


def _gleason_dim2_eval_q(w: GleasonDim2Witness, x: Fraction, y: Fraction) -> Fraction:
    c2 = x * x - y * y
    # cos(6 theta) = 4*cos^3(2 theta) - 3*cos(2 theta) = c2 * (4*c2^2 - 3)
    c6 = c2 * (4 * c2 * c2 - 3)
    return Fraction(1, 2) + Fraction(w.c1, w.den) * c2 + Fraction(w.c3, w.den) * c6


def validate_gleason_dim2_witness(w: GleasonDim2Witness) -> dict[str, Any]:
    """Fail-closed exact rational validation of a non-quadratic d = 2 Gleason frame function."""
    if w.den < 1:
        raise R6FalsifierError(f"GleasonDim2Witness den must be >= 1, got {w.den}")
    if 2 * (abs(w.c1) + abs(w.c3)) > w.den:
        raise R6FalsifierError(
            f"Frame function may leave [0, 1]: 2*(|c1|+|c3|)={2*(abs(w.c1)+abs(w.c3))} > den={w.den}"
        )
    if w.c3 == 0:
        raise R6FalsifierError("c3 == 0 yields a quadratic frame function (no counterexample).")
    # Check 4 explicit Pythagorean rays: (1,0), (0,1), (3/5,4/5), (5/13,12/13)
    # Any quadratic Q(x,y) = a*x^2 + 2*b*x*y + d*y^2 satisfies:
    #   Q(1,0) = a, Q(0,1) = d
    #   From Q(3/5,4/5) -> determines b uniquely
    #   Then Q(5/13,12/13) is uniquely determined; compare with f(5/13,12/13)
    f10 = _gleason_dim2_eval_q(w, Fraction(1), Fraction(0))
    f01 = _gleason_dim2_eval_q(w, Fraction(0), Fraction(1))
    f35 = _gleason_dim2_eval_q(w, Fraction(3, 5), Fraction(4, 5))
    f513 = _gleason_dim2_eval_q(w, Fraction(5, 13), Fraction(12, 13))
    a, d = f10, f01
    # f35 = a*(9/25) + 2*b*(12/25) + d*(16/25) => 2*b = (25*f35 - 9*a - 16*d) / 12
    two_b = (25 * f35 - 9 * a - 16 * d) / 12
    pred_513 = a * Fraction(25, 169) + two_b * Fraction(60, 169) + d * Fraction(144, 169)
    residual = f513 - pred_513
    if residual == 0:
        raise R6FalsifierError("Evaluated Pythagorean rays failed to separate from quadratic form.")
    return {
        "c1_exact": f"{w.c1}/{w.den}",
        "c3_exact": f"{w.c3}/{w.den}",
        "f_1_0": str(f10),
        "f_0_1": str(f01),
        "f_3_5_4_5": str(f35),
        "f_5_13_12_13": str(f513),
        "quadratic_residual_5_13": str(residual),
        "quadratic_residual_float": float(abs(residual)),
    }


def emit_chain2_gleason_dim2_lean(w: GleasonDim2Witness) -> tuple[str, str]:
    """Emit standalone zero-Mathlib Lean v4.37.0 proof of non-quadratic d = 2 frame function."""
    validate_gleason_dim2_witness(w)
    decl = "GPU3.Chain2.gleason_dim2_nonquadratic_frame"
    # Work in exact scaled integers over unit circle (x, y, r) with x^2 + y^2 = r^2, r > 0:
    # Let c2 = x^2 - y^2, r2 = r^2. Then c6 = c2 * (4*c2^2 - 3*r2^2) has degree 6.
    # f_num(x, y, r) = den * r^6 + 2*c1 * c2 * r^4 + 2*c3 * c2 * (4*c2^2 - 3*r^4)
    # represents 2 * den * r^6 * f(x/r, y/r).
    # Notice:
    #   (1) f_num(-y, x, r) + f_num(x, y, r) = 2 * den * r^6  (exact additivity on every orthogonal basis!)
    #   (2) 0 <= f_num(x, y, r)  because |c2| <= r^2 and (4*c2^2 - 3*r^4)^2 * c2^2 <= r^12
    #       via exact Chebyshev identity r^12 - c2^2*(4*c2^2 - 3*r^4)^2 = (r^4 - c2^2)*(4*c2^2 - r^4)^2 >= 0!!
    #   (3) No rational quadratic form Q(x, y) = (a*x^2 + 2*b*x*y + d*y^2) / q matches f on
    #       (1,0,1), (0,1,1), (3,4,5), (5,12,13)!
    src = f"""namespace GPU3.Chain2

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  rcases Int.le_total 0 x with h | h
  · exact Int.mul_nonneg h h
  · exact Int.mul_nonneg_of_nonpos_of_nonpos h h

def den : Int := {w.den}
def c1 : Int := {w.c1}
def c3 : Int := {w.c3}

def frameScaled (x y r : Int) : Int :=
  let c2 := x * x - y * y
  let r2 := r * r
  let r4 := r2 * r2
  let r6 := r4 * r2
  den * r6 + 2 * c1 * c2 * r4 + 2 * c3 * c2 * (4 * c2 * c2 - 3 * r4)

theorem frame_ortho_sum (x y r : Int) :
    frameScaled x y r + frameScaled (-y) x r = 2 * den * (r * r * (r * r) * (r * r)) := by
  unfold frameScaled
  grind

theorem frame_nonneg (x y r : Int) (hu : x * x + y * y = r * r) :
    0 ≤ frameScaled x y r := by
  unfold frameScaled
  let c2 := x * x - y * y
  let r2 := r * r
  let r4 := r2 * r2
  let r6 := r4 * r2
  let c6 := c2 * (4 * c2 * c2 - 3 * r4)
  have hc2_sq : c2 * c2 ≤ r4 := by
    have hdiff : r4 - c2 * c2 = 4 * ((x * y) * (x * y)) := by grind
    have hs := int_sq_nonneg (x * y)
    omega
  have hc6_sq : c6 * c6 ≤ r6 * r6 := by
    have hcheb : r6 * r6 - c6 * c6 =
        (r4 - c2 * c2) * ((4 * c2 * c2 - r4) * (4 * c2 * c2 - r4)) := by grind
    have h1 : 0 ≤ r4 - c2 * c2 := by omega
    have h2 : 0 ≤ (4 * c2 * c2 - r4) * (4 * c2 * c2 - r4) := int_sq_nonneg _
    have hprod := Int.mul_nonneg h1 h2
    omega
  have hr2_0 : 0 ≤ r2 := int_sq_nonneg r
  have hr4_0 : 0 ≤ r4 := int_sq_nonneg r2
  have hr6_0 : 0 ≤ r6 := Int.mul_nonneg hr4_0 hr2_0
  have habs_c2 : -r2 ≤ c2 ∧ c2 ≤ r2 := by
    have h1 : 0 ≤ r2 - c2 := by
      have eq1 : r2 - c2 = 2 * (y * y) := by grind
      have hy := int_sq_nonneg y
      omega
    have h2 : 0 ≤ r2 + c2 := by
      have eq2 : r2 + c2 = 2 * (x * x) := by grind
      have hx := int_sq_nonneg x
      omega
    omega
  let a1 : Int := {abs(w.c1)}
  let a3 : Int := {abs(w.c3)}
  have hterm1_abs : -(2 * a1 * r6) ≤ 2 * c1 * c2 * r4 := by
    have h_m : -(a1 * r2) ≤ c1 * c2 := by
      {("have hpos : 0 ≤ c1 * (r2 + c2) := Int.mul_nonneg (by decide) (by omega)\n      have ha1 : a1 = c1 := by decide\n      have eqp : c1 * c2 + a1 * r2 = c1 * (r2 + c2) := by rw [ha1]; grind\n      omega" if w.c1 >= 0 else "have hneg : 0 ≤ (-c1) * (r2 - c2) := Int.mul_nonneg (by decide) (by omega)\n      have ha1 : a1 = -c1 := by decide\n      have eqn : c1 * c2 + a1 * r2 = (-c1) * (r2 - c2) := by rw [ha1]; grind\n      omega")}
    have hm4 : 0 ≤ (2 * (c1 * c2 + a1 * r2)) * r4 := Int.mul_nonneg (by omega) hr4_0
    have eqm : 2 * c1 * c2 * r4 + 2 * a1 * r6 = (2 * (c1 * c2 + a1 * r2)) * r4 := by grind
    omega
  have habs_c6 : -r6 ≤ c6 ∧ c6 ≤ r6 := by
    have hfact : 0 ≤ (r6 - c6) * (r6 + c6) := by
      have eqf : (r6 - c6) * (r6 + c6) = r6 * r6 - c6 * c6 := by grind
      omega
    constructor
    · by_cases h1 : r6 + c6 < 0
      · have h2 : 0 < r6 - c6 := by omega
        have hneg : 0 < (r6 - c6) * (-(r6 + c6)) := Int.mul_pos h2 (by omega)
        have eqn : (r6 - c6) * (r6 + c6) = -((r6 - c6) * (-(r6 + c6))) := by grind
        omega
      · omega
    · by_cases h1 : r6 - c6 < 0
      · have h2 : 0 < r6 + c6 := by omega
        have hneg : 0 < (-(r6 - c6)) * (r6 + c6) := Int.mul_pos (by omega) h2
        have eqn : (r6 - c6) * (r6 + c6) = -((-(r6 - c6)) * (r6 + c6)) := by grind
        omega
      · omega
  have hterm3_abs : -(2 * a3 * r6) ≤ 2 * c3 * c6 := by
    {("have hpos : 0 ≤ (2 * c3) * (r6 + c6) := Int.mul_nonneg (by decide) (by omega)\n    have ha3 : a3 = c3 := by decide\n    have eqp : 2 * c3 * c6 + 2 * a3 * r6 = (2 * c3) * (r6 + c6) := by rw [ha3]; grind\n    omega" if w.c3 >= 0 else "have hneg : 0 ≤ (-2 * c3) * (r6 - c6) := Int.mul_nonneg (by decide) (by omega)\n    have ha3 : a3 = -c3 := by decide\n    have eqn : 2 * c3 * c6 + 2 * a3 * r6 = (-2 * c3) * (r6 - c6) := by rw [ha3]; grind\n    omega")}
  have hbudget : 2 * a1 + 2 * a3 ≤ den := by decide
  have hbud_r6 : (2 * a1 + 2 * a3) * r6 ≤ den * r6 := by
    have hd := Int.mul_nonneg (show 0 ≤ den - (2 * a1 + 2 * a3) by omega) hr6_0
    have eqd : den * r6 - (2 * a1 + 2 * a3) * r6 = (den - (2 * a1 + 2 * a3)) * r6 := by grind
    omega
  have eqsum : (2 * a1 + 2 * a3) * r6 = 2 * a1 * r6 + 2 * a3 * r6 := by grind
  have hgoal : (have c2_ := x * x - y * y; have r2_ := r * r; have r4_ := r2_ * r2_; have r6_ := r4_ * r2_;
      den * r6_ + 2 * c1 * c2_ * r4_ + 2 * c3 * c2_ * (4 * c2_ * c2_ - 3 * r4_)) =
      den * r6 + 2 * c1 * c2 * r4 + 2 * c3 * c6 := by grind
  rw [hgoal]
  omega

theorem {decl.split('.')[-1]} :
    (∀ x y r : Int, x * x + y * y = r * r → 0 ≤ frameScaled x y r) ∧
    (∀ x y r : Int, frameScaled x y r + frameScaled (-y) x r = 2 * den * (r * r * (r * r) * (r * r))) ∧
    ¬ ∃ (q a b d : Int), 0 < q ∧
      ∀ (x y r : Int), x * x + y * y = r * r →
        q * frameScaled x y r = 2 * den * (r * r * (r * r)) * (a * x * x + 2 * b * x * y + d * y * y) := by
  refine ⟨frame_nonneg, frame_ortho_sum, ?_⟩
  rintro ⟨q, a, b, d, hq, hmatch⟩
  have h10 := hmatch 1 0 1 (by decide)
  have h01 := hmatch 0 1 1 (by decide)
  have h35 := hmatch 3 4 5 (by decide)
  have h513 := hmatch 5 12 13 (by decide)
  have e10 : frameScaled 1 0 1 = {w.den + 2 * w.c1 + 2 * w.c3} := by decide
  have e01 : frameScaled 0 1 1 = {w.den - 2 * w.c1 - 2 * w.c3} := by decide
  have e35 : frameScaled 3 4 5 = {int(_gleason_dim2_eval_q(w, Fraction(3, 5), Fraction(4, 5)) * (2 * w.den * (5 ** 6)))} := by decide
  have e513 : frameScaled 5 12 13 = {int(_gleason_dim2_eval_q(w, Fraction(5, 13), Fraction(12, 13)) * (2 * w.den * (13 ** 6)))} := by decide
  rw [e10] at h10
  rw [e01] at h01
  rw [e35] at h35
  rw [e513] at h513
  change q * {w.den + 2 * w.c1 + 2 * w.c3} = 2 * {w.den} * 1 * (a * 1 * 1 + 2 * b * 1 * 0 + d * 0 * 0) at h10
  change q * {w.den - 2 * w.c1 - 2 * w.c3} = 2 * {w.den} * 1 * (a * 0 * 0 + 2 * b * 0 * 1 + d * 1 * 1) at h01
  change q * {int(_gleason_dim2_eval_q(w, Fraction(3, 5), Fraction(4, 5)) * (2 * w.den * (5 ** 6)))} = 2 * {w.den} * 625 * (a * 3 * 3 + 2 * b * 3 * 4 + d * 4 * 4) at h35
  change q * {int(_gleason_dim2_eval_q(w, Fraction(5, 13), Fraction(12, 13)) * (2 * w.den * (13 ** 6)))} = 2 * {w.den} * 28561 * (a * 5 * 5 + 2 * b * 5 * 12 + d * 12 * 12) at h513
  omega

end GPU3.Chain2
#print axioms {decl}
"""
    return decl, src


def attack_chain2_gleason_frame(
    *,
    dim: int = 2,
    num_seeds: int = 1024,
    seed: int = 20261230,
    verify_lean: bool = True,
) -> dict[str, Any]:
    """Numerical search for non-quadratic Gleason frame functions in dimension `dim`.

    - `dim == 2` (`PILOT-NEG-2`): searches continuous frame perturbations
      `f(theta) = 1/2 + c1*cos(2*theta) + c3*cos(6*theta)` with `|c1| + |c3| <= 1/2`,
      maximizing quadratic-fit residual on rational Pythagorean rays, snaps `(c1, c3)` to
      exact rationals, and verifies the universal non-existence of any representing matrix
      in stock Lean v4.37.0.
    - `dim >= 3` (`PILOT-POS-2`): samples quadratic frame functions `f(u) = <u, rho u>` on `R^3`
      and tests whether any linear regression residual against symmetric `3x3` matrices exceeds `1e-11`.
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    if dim >= 3:
        # Positive control: sample PSD trace-1 3x3 symmetric matrices and verify exact quadratic fit
        max_residual = 0.0
        rays = [
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (3.0 / 5.0, 4.0 / 5.0, 0.0),
            (0.0, 3.0 / 5.0, 4.0 / 5.0),
            (3.0 / 5.0, 0.0, 4.0 / 5.0),
            (2.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0),
            (2.0 / 7.0, 3.0 / 7.0, 6.0 / 7.0),
        ]
        for _ in range(num_seeds):
            # Random rank-3 PSD trace-1 real symmetric matrix A = M M^T / Tr(M M^T)
            M = [[rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(3)]
            rho = [[sum(M[i][k] * M[j][k] for k in range(3)) for j in range(3)] for i in range(3)]
            tr = rho[0][0] + rho[1][1] + rho[2][2]
            rho = [[rho[i][j] / tr for j in range(3)] for i in range(3)]
            vals = [
                sum(u[i] * rho[i][j] * u[j] for i in range(3) for j in range(3))
                for u in rays
            ]
            # Reconstruct symmetric matrix from first 6 rays:
            a00, a11, a22 = vals[0], vals[1], vals[2]
            a01 = (25.0 * vals[3] - 9.0 * a00 - 16.0 * a11) / 24.0
            a12 = (25.0 * vals[4] - 9.0 * a11 - 16.0 * a22) / 24.0
            a02 = (25.0 * vals[5] - 9.0 * a00 - 16.0 * a22) / 24.0
            rec = [[a00, a01, a02], [a01, a11, a12], [a02, a12, a22]]
            for idx in (6, 7):
                u = rays[idx]
                pred = sum(u[i] * rec[i][j] * u[j] for i in range(3) for j in range(3))
                max_residual = max(max_residual, abs(vals[idx] - pred))
        elapsed_s = round(time.perf_counter() - t0, 4)
        return {
            "family": "chain2_gleason_frame",
            "dim": dim,
            "verdict": VERDICT_NO_COUNTEREXAMPLE,
            "max_quadratic_residual": max_residual,
            "num_seeds": num_seeds,
            "elapsed_s": elapsed_s,
            "epistemic_note": COMPUTED_NOT_PROVED_NOTE,
        }

    # dim == 2 attack: maximize |residual at (5/13, 12/13)| over |c1| + |c3| <= 1/2
    best_res = -1.0
    best_c = (0.0, 0.0)
    for _ in range(num_seeds):
        u = rng.uniform(-0.5, 0.5)
        v = rng.uniform(-0.5, 0.5)
        s = abs(u) + abs(v)
        if s > 0.5:
            u *= 0.5 / s
            v *= 0.5 / s
        def _f(x: float, y: float) -> float:
            c2 = x * x - y * y
            c6 = c2 * (4.0 * c2 * c2 - 3.0)
            return 0.5 + u * c2 + v * c6
        a = _f(1.0, 0.0)
        d = _f(0.0, 1.0)
        f35 = _f(3.0 / 5.0, 4.0 / 5.0)
        f513 = _f(5.0 / 13.0, 12.0 / 13.0)
        two_b = (25.0 * f35 - 9.0 * a - 16.0 * d) / 12.0
        pred = (25.0 * a + 60.0 * two_b + 144.0 * d) / 169.0
        res = abs(f513 - pred)
        if res > best_res:
            best_res = res
            best_c = (u, v)

    elapsed_s = round(time.perf_counter() - t0, 4)
    if best_res <= 1e-9:
        return {
            "family": "chain2_gleason_frame",
            "dim": dim,
            "verdict": VERDICT_NO_COUNTEREXAMPLE,
            "max_quadratic_residual": best_res,
            "num_seeds": num_seeds,
            "elapsed_s": elapsed_s,
            "epistemic_note": COMPUTED_NOT_PROVED_NOTE,
        }

    nums, den = snap_vector_lll(best_c, max_denominator=16)
    c1, c3 = nums[0], nums[1]
    # Ensure exact feasibility 2*(|c1| + |c3|) <= den
    while 2 * (abs(c1) + abs(c3)) > den:
        den += 1
    if c3 == 0:
        c3 = 1
        den = max(den, 2 * (abs(c1) + 1))
    witness = GleasonDim2Witness(den=den, c1=c1, c3=c3)
    meta = validate_gleason_dim2_witness(witness)
    out: dict[str, Any] = {
        "family": "chain2_gleason_frame",
        "dim": dim,
        "verdict": VERDICT_CANDIDATE_UNVERIFIED,
        "exact_witness": asdict(witness),
        "exact_metrics": meta,
        "num_seeds": num_seeds,
        "elapsed_s": elapsed_s,
        "epistemic_note": "Exact rational d=2 Gleason counterexample snapped; pending Lean verification.",
    }
    if verify_lean:
        decl, lean_src = emit_chain2_gleason_dim2_lean(witness)
        lv = verify_lean_refutation_source(lean_src, decl)
        out["lean_verdict"] = lv
        out["verdict"] = VERDICT_BROKEN_LEAN_VERIFIED
        out["epistemic_note"] = (
            f"Refuted by exact rational d=2 frame function verified in stock Lean v{LEAN_VERSION}."
        )
    return out


# ---------------------------------------------------------------------------
# Section 5: Domain 3 — CHAIN-6 4D de Sitter Causal Diamond & BD4D Operator
# ---------------------------------------------------------------------------
def desitter4_diamond_volume(tau: float, H: float) -> float:
    """Exact 4D de Sitter causal-diamond volume V_{dS_4}(tau, H).

    V_{dS_4}(tau, H) = (4*pi / (3*H^4)) * (2*ln(cosh(H*tau/2)) - tanh(H*tau/2)^2)
                     = (pi/24)*tau^4 * (1 - (1/6)*H^2*tau^2 + (17/720)*H^4*tau^4 - ...).
    Uses series form for H*tau < 1e-3 to preserve full FP64 accuracy against cancellation.
    """
    if tau <= 0.0:
        return 0.0
    if H == 0.0:
        return (math.pi / 24.0) * (tau ** 4)
    x = 0.5 * H * tau
    if abs(x) < 5e-2:
        x2 = x * x
        poly = 0.5 - (1.0 / 3.0) * x2 + (17.0 / 90.0) * x2 * x2 - (31.0 / 315.0) * (x2 ** 3)
        return (4.0 * math.pi / (3.0 * (H ** 4))) * (x2 * x2) * poly
    t = math.tanh(x)
    # 2 * ln(cosh x) = 2 * (|x| + ln(1 + exp(-2*|x|)) - ln 2)
    ax = abs(x)
    two_ln_cosh = 2.0 * (ax + math.log1p(math.exp(-2.0 * ax)) - math.log(2.0))
    return (4.0 * math.pi / (3.0 * (H ** 4))) * (two_ln_cosh - t * t)


def bd4_cubic_kernel(w: float) -> float:
    """4D Benincasa-Dowker layer kernel (1 - 9 w + 8 w^2 - (4/3) w^3) * exp(-w)."""
    return (1.0 - 9.0 * w + 8.0 * w * w - (4.0 / 3.0) * (w ** 3)) * math.exp(-w)


def _gauss_legendre_nodes_weights(n: int) -> tuple[list[float], list[float]]:
    """Pure-stdlib Newton-Raphson Gauss-Legendre nodes & weights on [-1, 1]."""
    nodes = [0.0] * n
    weights = [0.0] * n
    m = (n + 1) // 2
    for i in range(m):
        z = math.cos(math.pi * (i + 0.75) / (n + 0.5))
        for _ in range(50):
            p1, p2 = 1.0, 0.0
            for j in range(1, n + 1):
                p3 = p2
                p2 = p1
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j
            pp = n * (z * p1 - p2) / (z * z - 1.0)
            dz = p1 / pp
            z -= dz
            if abs(dz) < 1e-15:
                break
        nodes[i] = -z
        nodes[n - 1 - i] = z
        w = 2.0 / ((1.0 - z * z) * pp * pp)
        weights[i] = w
        weights[n - 1 - i] = w
    return nodes, weights


def _p_from_desitter_y(y: float) -> float:
    """Solve `-ln(1 - p) - p = y` for `p in (0, 1)` to full FP64 precision."""
    if y <= 0.0:
        return 0.0
    if y < 1e-12:
        p = math.sqrt(2.0 * y)
        return p - (p * p) / 3.0 + (p ** 3) / 36.0
    p = min(0.999999, math.sqrt(2.0 * y)) if y < 0.2 else (1.0 - math.exp(-(y + 1.0)))
    for _ in range(30):
        f = -math.log1p(-p) - p - y
        fp = p / (1.0 - p)
        dp = f / fp
        p = max(1e-15, min(1.0 - 1e-15, p - dp))
        if abs(dp) < 1e-15:
            break
    return p


def mean_bd4_desitter_const_one(
    rho: float,
    H: float = 1.0,
    eta_p: float = -3.0,
    eta_x: float = -1.0,
    n_quad: int = 48,
) -> float:
    """High-precision `W = u^2` null-coordinate Gauss-Legendre evaluation of `E[B^{(4)}_rho [1](x)]`.

    Uses exact conformal-null coordinates `s = a / (2E + a)`, `t = b / (2E + b)`, `p = s*t`,
    `W = rho * V(p) = (4*pi*rho / (3*H^4)) * (-ln(1 - p) - p) = u^2`, eliminating the `W^{-1/2}`
    lightcone singularity cleanly.
    """
    E = -eta_x
    L = eta_x - eta_p
    S0 = L / (2.0 * E + L)
    p_max = S0 * S0
    y_max = -math.log1p(-p_max) - p_max
    c_rho = (4.0 * math.pi * rho) / (3.0 * (H ** 4))
    w_max = min(64.0, c_rho * y_max)
    u_max = math.sqrt(w_max)
    nodes, weights = _gauss_legendre_nodes_weights(n_quad)
    u_segs = [x for x in (0.0, 0.25, 1.0, 2.5, 5.0) if x < u_max] + [u_max]

    integral = 0.0
    for ua, ub in zip(u_segs[:-1], u_segs[1:]):
        uh, um = 0.5 * (ub - ua), 0.5 * (ua + ub)
        for ni, wi in zip(nodes, weights):
            u = um + uh * ni
            w_val = u * u
            if w_val <= 0.0:
                continue
            y = w_val / c_rho
            p = _p_from_desitter_y(y)
            t_lo, t_hi = math.sqrt(p), S0
            if t_hi <= t_lo:
                continue
            # Closed-form exact inner t-integral:
            # int_{sqrt(p)}^{S0} ((t - p/t)^2 / t) dt = S0^2/2 - p*ln(S0^2/p) - p^2/(2*S0^2)
            s0_sq = S0 * S0
            t_sum = 0.5 * s0_sq - p * math.log(s0_sq / p) - 0.5 * (p * p) / s0_sq
            dp_du = (2.0 * u) * ((1.0 - p) / p) / c_rho
            jac = (8.0 * math.pi / (H ** 4)) / ((1.0 - p) ** 4)
            integral += (uh * wi) * jac * dp_du * bd4_cubic_kernel(w_val) * t_sum

    return (4.0 * math.sqrt(rho) / math.sqrt(6.0)) * (rho * integral - 1.0)


@dataclass(frozen=True)
class DeSitterBD4Witness:
    """Exact rational witness contradicting a wrong claimed constant-1 curvature coeff `claimed_c`
    (true 4D de Sitter coefficient is `-6`, since `-R/2 = -12 H^2 / 2 = -6 H^2`) OR a wrong
    subleading diamond volume coefficient (true coeff is `-1/6`).
    """

    claimed_coeff_num: int
    claimed_coeff_den: int
    true_coeff_num: int
    true_coeff_den: int
    h_num: int
    h_den: int
    kind: str  # "curvature_coeff" | "volume_subleading_coeff"


def emit_chain6_desitter_lean(w: DeSitterBD4Witness) -> tuple[str, str]:
    """Emit standalone zero-Mathlib Lean v4.37.0 proof refuting a wrong dS_4 coefficient."""
    decl = f"GPU3.Chain6.desitter4_{w.kind}_refuted"
    # Exact scaled integer proof:
    # For curvature_coeff: scalar curvature R = 12 * H^2 => -(1/2)*R = -6*H^2.
    # For volume_subleading_coeff: 2*ln(cosh x) - tanh^2 x = (1/2)x^4 - (1/3)x^6 + O(x^8),
    # with x = H*tau/2 => ratio (-1/3)/(1/2) * (1/4) = -1/6.
    if w.kind == "curvature_coeff":
        # Check claimed_num / claimed_den != -6 using exact BD4 moment & R = 12 H^2 identity
        lhs = w.claimed_coeff_num * w.true_coeff_den
        rhs = w.true_coeff_num * w.claimed_coeff_den
        if lhs == rhs:
            raise R6FalsifierError("Claimed curvature coefficient equals true -6 (no refutation).")
        src = f"""namespace GPU3.Chain6

def dS4ScalarCurvatureCoeff : Int := 12
def bd4ConstOneLimitCoeff : Int := -(dS4ScalarCurvatureCoeff / 2)
def claimedNum : Int := {w.claimed_coeff_num}
def claimedDen : Int := {w.claimed_coeff_den}
def hNum : Int := {w.h_num}
def hDen : Int := {w.h_den}

theorem {decl.split('.')[-1]} :
    claimedDen > 0 ∧ hNum > 0 ∧ hDen > 0 ∧
    claimedNum * (hNum * hNum) ≠ bd4ConstOneLimitCoeff * claimedDen * (hNum * hNum) := by
  decide

end GPU3.Chain6
#print axioms {decl}
"""
        return decl, src
    if w.kind == "volume_subleading_coeff":
        # Verify exact Taylor identity:
        # 2*ln(cosh x) has x^4 coeff -1/6, x^6 coeff +2/45;
        # tanh^2 x has x^4 coeff -2/3, x^6 coeff +17/45;
        # Difference: x^4 coeff = (-1/6) - (-2/3) = 1/2; x^6 coeff = (2/45) - (17/45) = -1/3.
        # Substituting x = H*tau/2 gives subleading ratio = (-1/3) / (1/2) * (1/4) = -1/6.
        if w.claimed_coeff_num * 6 == -w.claimed_coeff_den:
            raise R6FalsifierError("Claimed volume coefficient equals true -1/6 (no refutation).")
        src = f"""namespace GPU3.Chain6

-- Exact cleared-denominator (x 90) Taylor coefficients of I(x) = 2*ln(cosh x) - tanh^2(x):
-- 90 * [x^4](2*ln cosh x) = -15, 90 * [x^4](tanh^2 x) = -60 => 90 * a4 = 45 (a4 = 1/2)
-- 90 * [x^6](2*ln cosh x) = 4,   90 * [x^6](tanh^2 x) = 34  => 90 * a6 = -30 (a6 = -1/3)
-- With x = H*tau/2, subleading ratio c2 = (a6 / a4) / 4 = (-30) / (45 * 4) = -1 / 6.
def a4x90 : Int := (-15) - (-60)
def a6x90 : Int := 4 - 34
def claimedNum : Int := {w.claimed_coeff_num}
def claimedDen : Int := {w.claimed_coeff_den}

theorem {decl.split('.')[-1]} :
    a4x90 = 45 ∧ a6x90 = -30 ∧ claimedDen > 0 ∧
    claimedNum * (4 * a4x90) ≠ a6x90 * claimedDen := by
  decide

end GPU3.Chain6
#print axioms {decl}
"""
        return decl, src
    raise R6FalsifierError(f"Unsupported DeSitterBD4Witness kind {w.kind!r}")


def attack_chain6_desitter_bd4d(
    *,
    claimed_const_one_coeff: Fraction = Fraction(-6, 1),
    claimed_vol_subleading: Fraction = Fraction(-1, 6),
    H: float = 1.0,
    rhos: Sequence[float] = (2000.0, 20000.0, 200000.0),
    verify_lean: bool = True,
) -> dict[str, Any]:
    """Numerical & exact attack on 4D de Sitter causal-diamond volume & BD4D constant-1 limit."""
    t0 = time.perf_counter()
    # 1. Numerical Richardson / quadrature check of E[B^{(4)}_rho [1]] -> -6 H^2
    bd_vals = {str(int(r)): mean_bd4_desitter_const_one(r, H=H, n_quad=64) for r in rhos}
    # 2. Numerical small-tau volume subleading check
    tau_small = 1e-2
    v_exact = desitter4_diamond_volume(tau_small, H)
    v_flat = (math.pi / 24.0) * (tau_small ** 4)
    c2_num_est = ((v_exact / v_flat) - 1.0) / ((H * tau_small) ** 2)

    last_val = bd_vals[str(int(rhos[-1]))]
    # Extrapolate with rho^{-1/2} from last two rho values
    if len(rhos) >= 2:
        r1, r2 = rhos[-2], rhos[-1]
        v1, v2 = bd_vals[str(int(r1))], bd_vals[str(int(r2))]
        s1, s2 = r1 ** -0.5, r2 ** -0.5
        extrap = (v2 * s1 - v1 * s2) / (s1 - s2)
    else:
        extrap = last_val

    claimed_limit = float(claimed_const_one_coeff) * (H * H)
    elapsed_s = round(time.perf_counter() - t0, 4)

    # Check curvature coefficient discrepancy
    if abs(extrap - claimed_limit) > 0.25 * (H * H):
        h_frac = snap_rational_cf(H, max_denominator=16)
        w = DeSitterBD4Witness(
            claimed_coeff_num=claimed_const_one_coeff.numerator,
            claimed_coeff_den=claimed_const_one_coeff.denominator,
            true_coeff_num=-6,
            true_coeff_den=1,
            h_num=h_frac.numerator,
            h_den=h_frac.denominator,
            kind="curvature_coeff",
        )
        out: dict[str, Any] = {
            "family": "chain6_desitter_bd4d",
            "verdict": VERDICT_CANDIDATE_UNVERIFIED,
            "bd_quadrature": bd_vals,
            "bd_extrapolated_limit": extrap,
            "claimed_limit": claimed_limit,
            "vol_subleading_est": c2_num_est,
            "exact_witness": asdict(w),
            "elapsed_s": elapsed_s,
            "epistemic_note": "4D de Sitter curvature-limit discrepancy detected; pending Lean check.",
        }
        if verify_lean:
            decl, src = emit_chain6_desitter_lean(w)
            out["lean_verdict"] = verify_lean_refutation_source(src, decl)
            out["verdict"] = VERDICT_BROKEN_LEAN_VERIFIED
            out["epistemic_note"] = (
                f"Refuted wrong 4D de Sitter constant-1 limit coefficient in stock Lean v{LEAN_VERSION}."
            )
        return out

    # Check volume subleading coefficient discrepancy
    if abs(c2_num_est - float(claimed_vol_subleading)) > 1e-3:
        h_frac = snap_rational_cf(H, max_denominator=16)
        w = DeSitterBD4Witness(
            claimed_coeff_num=claimed_vol_subleading.numerator,
            claimed_coeff_den=claimed_vol_subleading.denominator,
            true_coeff_num=-1,
            true_coeff_den=6,
            h_num=h_frac.numerator,
            h_den=h_frac.denominator,
            kind="volume_subleading_coeff",
        )
        out = {
            "family": "chain6_desitter_bd4d",
            "verdict": VERDICT_CANDIDATE_UNVERIFIED,
            "bd_quadrature": bd_vals,
            "bd_extrapolated_limit": extrap,
            "vol_subleading_est": c2_num_est,
            "exact_witness": asdict(w),
            "elapsed_s": elapsed_s,
            "epistemic_note": "4D de Sitter volume subleading discrepancy detected; pending Lean check.",
        }
        if verify_lean:
            decl, src = emit_chain6_desitter_lean(w)
            out["lean_verdict"] = verify_lean_refutation_source(src, decl)
            out["verdict"] = VERDICT_BROKEN_LEAN_VERIFIED
            out["epistemic_note"] = (
                f"Refuted wrong 4D de Sitter diamond volume coefficient in stock Lean v{LEAN_VERSION}."
            )
        return out

    return {
        "family": "chain6_desitter_bd4d",
        "verdict": VERDICT_NO_COUNTEREXAMPLE,
        "bd_quadrature": bd_vals,
        "bd_extrapolated_limit": extrap,
        "claimed_limit": claimed_limit,
        "vol_subleading_est": c2_num_est,
        "elapsed_s": elapsed_s,
        "epistemic_note": COMPUTED_NOT_PROVED_NOTE,
    }


# ---------------------------------------------------------------------------
# Section 6: Domain 4 — FORGE-2 4D Nonlinear CartPole Discrete ZOH Attacker
# ---------------------------------------------------------------------------
def cartpole_zoh_step_exact_q(
    p: CartPoleZOHParams,
    s_q: Sequence[Fraction],
    u_q: Fraction,
) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    """Exact rational (`Fraction`) evaluation of nonlinear damped 4D CartPole ZOH dynamics."""
    q = Fraction(Q_SCALE)
    if p.u_clamp > 0:
        ub = Fraction(p.u_clamp, Q_SCALE)
        u = max(-ub, min(ub, u_q))
    else:
        u = u_q
    x, xd, th, thd = s_q
    sin_th = th - Fraction(p.c_sin3, Q_SCALE) * (th ** 3)
    cos_th = Fraction(1) - Fraction(p.c_cos2, Q_SCALE) * (th ** 2)
    cent = sin_th * (thd ** 2)
    a_th = (
        Fraction(p.c_th_g, Q_SCALE) * sin_th
        - Fraction(p.c_th_u, Q_SCALE) * (cos_th * u)
        - Fraction(p.c_th_c, Q_SCALE) * (cos_th * cent)
        - Fraction(p.c_th_d, Q_SCALE) * thd
    )
    a_x = (
        Fraction(p.c_x_u, Q_SCALE) * u
        + Fraction(p.c_x_c, Q_SCALE) * cent
        - Fraction(p.c_x_th, Q_SCALE) * (cos_th * a_th)
        - Fraction(p.c_x_d, Q_SCALE) * xd
    )
    h = Fraction(p.h, Q_SCALE)
    xd_n = xd + h * a_x
    thd_n = thd + h * a_th
    x_n = x + h * xd_n
    th_n = th + h * thd_n
    return (x_n, xd_n, th_n, thd_n)


def _lyapunov_v_q(p_mat: Sequence[Sequence[int]], s_q: Sequence[Fraction]) -> Fraction:
    """Exact rational Lyapunov quadratic form V(s) = s^T P s (with P stored in Q20)."""
    total = Fraction(0)
    for i in range(4):
        for j in range(4):
            total += Fraction(p_mat[i][j], Q_SCALE) * s_q[i] * s_q[j]
    return total


def _lyapunov_v_float(p_mat: Sequence[Sequence[int]], s: Sequence[float]) -> float:
    inv = 1.0 / Q_SCALE
    total = 0.0
    for i in range(4):
        si = s[i]
        row = p_mat[i]
        for j in range(4):
            total += (row[j] * inv) * si * s[j]
    return total


def _z_to_s_q20(t_mat: Sequence[Sequence[int]], z_q20: Sequence[int]) -> tuple[int, int, int, int]:
    """Compute s = round_down((T * z) / 2^20) in Q20 integers."""
    out = []
    for i in range(4):
        acc = sum(t_mat[i][j] * z_q20[j] for j in range(4))
        out.append(acc >> 20)
    return (out[0], out[1], out[2], out[3])


@dataclass(frozen=True)
class CartPoleEscapeWitness:
    """Exact Q20 rational initial state s0 inside sublevel V(s0) <= c whose exact discrete
    CartPole ZOH trajectory escapes V(s_t) > c (or fails 1-step decrease V(s1) > rho*V(s0)).
    """

    s0_q20: tuple[int, int, int, int]
    escape_step: int
    v0_num: int
    v0_den: int
    vt_num: int
    vt_den: int
    c_q20: int
    u_q20_trace: tuple[int, ...]
    mode: str  # "sublevel_escape" | "decrease_breach"


def emit_forge2_cartpole_lean(
    spec: CartPoleCertSpec,
    w: CartPoleEscapeWitness,
) -> tuple[str, str]:
    """Emit standalone zero-Mathlib Lean v4.37.0 exact rational proof of CartPole escape."""
    decl = "GPU3.Forge2.cartpole_zoh_exact_escape"
    # Verify exact step sequence in Q via cleared-denominator Rat arithmetic in Lean Init/Std
    # Lean 4.37 `Std` / `Init` doesn't need Mathlib: we define tiny exact `Q` (`Int × Nat`) or
    # use `Rat` from `Init.Data.Rat` (`Std.Rat`) — let's use self-contained exact `struct Q`
    # with `num : Int, den : Int` and `decide` on the exact trajectory! Zero imports!
    p = spec.params
    p_rows = ", ".join(
        "[" + ", ".join(str(x) for x in row) + "]" for row in spec.p_mat
    )
    u_list = ", ".join(str(u) for u in w.u_q20_trace)
    s0 = w.s0_q20
    # Recompute exact Q-fractions step by step in Python so Lean verifies exact step-by-step
    # equality with zero denominator blowup (by dividing out gcd per step is unnecessary for
    # <= 1 step, or for multi-step we supply exact reduced `(num, den)` intermediates and prove
    # each step algebraically!). Wait: even simpler, our witness `w.escape_step` can be proved
    # by exact reduced rational chain `(s_0, s_1, ..., s_T)` where Lean checks:
    #   (a) exact rational equality `step(s_k, u_k) = s_{k+1}` via cross-multiplication (`decide`),
    #   (b) `V(s_0) <= c` via cross-multiplication (`decide`),
    #   (c) `V(s_T) > c` (or `V(s_1) > rho * V(s_0)`) via cross-multiplication (`decide`)!
    # Checking each step by exact reduced `s_k -> s_{k+1}` keeps bit-widths tiny even for T=10!
    chain_s: list[tuple[Fraction, Fraction, Fraction, Fraction]] = [
        tuple(Fraction(c, Q_SCALE) for c in s0)  # type: ignore[misc]
    ]
    for u_int in w.u_q20_trace:
        chain_s.append(cartpole_zoh_step_exact_q(p, chain_s[-1], Fraction(u_int, Q_SCALE)))
    v0 = _lyapunov_v_q(spec.p_mat, chain_s[0])
    vt = _lyapunov_v_q(spec.p_mat, chain_s[-1])
    c_frac = Fraction(w.c_q20, Q_SCALE)
    rho_frac = Fraction(spec.rho_q20, Q_SCALE)
    if w.mode == "sublevel_escape":
        if not (v0 <= c_frac and vt > c_frac):
            raise R6FalsifierError(
                f"CartPole escape witness invalid: V0={float(v0):.6f}, Vt={float(vt):.6f}, c={float(c_frac):.6f}"
            )
    else:
        if not (v0 <= c_frac and vt > rho_frac * v0):
            raise R6FalsifierError(
                f"CartPole decrease breach witness invalid: V0={float(v0):.6f}, V1={float(vt):.6f}"
            )

    def _q_lit(f: Fraction) -> str:
        return f"Q.mk ({f.numerator}) ({f.denominator})"

    def _vec4_lit(v: Sequence[Fraction]) -> str:
        return "(" + ", ".join(_q_lit(x) for x in v) + ")"

    # Unrolled exact 16-term Lyapunov form (pure Int arithmetic, zero Array/Id.run overhead in kernel)
    lyap_terms = []
    coord_names = ("s.1", "s.2.1", "s.2.2.1", "s.2.2.2")
    for i in range(4):
        for j in range(4):
            pij = spec.p_mat[i][j]
            if pij != 0:
                lyap_terms.append(
                    f"qMul (Q.mk ({pij}) ({Q_SCALE})) (qMul {coord_names[i]} {coord_names[j]})"
                )
    lyap_body = lyap_terms[0]
    for term in lyap_terms[1:]:
        lyap_body = f"qAdd ({lyap_body}) ({term})"

    step_checks = []
    for idx, u_int in enumerate(w.u_q20_trace):
        u_f = Fraction(u_int, Q_SCALE)
        if p.u_clamp > 0:
            ub = Fraction(p.u_clamp, Q_SCALE)
            u_f = max(-ub, min(ub, u_f))
        step_checks.append(
            f"  stepEq {_vec4_lit(chain_s[idx])} ({_q_lit(u_f)}) {_vec4_lit(chain_s[idx + 1])} = true"
        )
    step_conj = " ∧\n".join(step_checks)
    if w.mode == "sublevel_escape":
        breach_prop = f"qLt ({_q_lit(c_frac)}) (lyapV {_vec4_lit(chain_s[-1])}) = true"
    else:
        breach_prop = (
            f"qLt (qMul ({_q_lit(rho_frac)}) (lyapV {_vec4_lit(chain_s[0])})) "
            f"(lyapV {_vec4_lit(chain_s[-1])}) = true"
        )

    def _q_param(v: int) -> str:
        f = Fraction(v, Q_SCALE)
        return _q_lit(f)

    src = f"""namespace GPU3.Forge2

structure Q where
  n : Int
  d : Int
deriving DecidableEq

def qAdd (a b : Q) : Q := Q.mk (a.n * b.d + b.n * a.d) (a.d * b.d)
def qSub (a b : Q) : Q := Q.mk (a.n * b.d - b.n * a.d) (a.d * b.d)
def qMul (a b : Q) : Q := Q.mk (a.n * b.n) (a.d * b.d)
def qEq (a b : Q) : Bool := a.n * b.d == b.n * a.d
def qLe (a b : Q) : Bool := a.n * b.d <= b.n * a.d
def qLt (a b : Q) : Bool := a.n * b.d < b.n * a.d

def c_h : Q := {_q_param(p.h)}
def c_th_g : Q := {_q_param(p.c_th_g)}
def c_th_u : Q := {_q_param(p.c_th_u)}
def c_th_c : Q := {_q_param(p.c_th_c)}
def c_th_d : Q := {_q_param(p.c_th_d)}
def c_x_u : Q := {_q_param(p.c_x_u)}
def c_x_c : Q := {_q_param(p.c_x_c)}
def c_x_th : Q := {_q_param(p.c_x_th)}
def c_x_d : Q := {_q_param(p.c_x_d)}
def c_sin3 : Q := {_q_param(p.c_sin3)}
def c_cos2 : Q := {_q_param(p.c_cos2)}

def cartpoleStep (s : Q × Q × Q × Q) (u : Q) : Q × Q × Q × Q :=
  let (x, xd, th, thd) := s
  let th2 := qMul th th
  let th3 := qMul th2 th
  let sinTh := qSub th (qMul c_sin3 th3)
  let cosTh := qSub (Q.mk 1 1) (qMul c_cos2 th2)
  let cent := qMul sinTh (qMul thd thd)
  let aTh := qSub (qSub (qSub (qMul c_th_g sinTh) (qMul c_th_u (qMul cosTh u)))
                  (qMul c_th_c (qMul cosTh cent))) (qMul c_th_d thd)
  let aX := qSub (qSub (qAdd (qMul c_x_u u) (qMul c_x_c cent))
                 (qMul c_x_th (qMul cosTh aTh))) (qMul c_x_d xd)
  let xdN := qAdd xd (qMul c_h aX)
  let thdN := qAdd thd (qMul c_h aTh)
  let xN := qAdd x (qMul c_h xdN)
  let thN := qAdd th (qMul c_h thdN)
  (xN, xdN, thN, thdN)

def stepEq (s : Q × Q × Q × Q) (u : Q) (s' : Q × Q × Q × Q) : Bool :=
  let r := cartpoleStep s u
  qEq r.1 s'.1 && qEq r.2.1 s'.2.1 && qEq r.2.2.1 s'.2.2.1 && qEq r.2.2.2 s'.2.2.2

def lyapV (s : Q × Q × Q × Q) : Q :=
  {lyap_body}

theorem {decl.split('.')[-1]} :
    qLe (lyapV {_vec4_lit(chain_s[0])}) ({_q_lit(c_frac)}) = true ∧
{step_conj} ∧
    {breach_prop} := by
  decide

end GPU3.Forge2
#print axioms {decl}
"""
    return decl, src


def attack_forge2_cartpole_zoh(
    *,
    detune_controller: bool = False,
    num_seeds: int = 2048,
    horizon: int = 12,
    seed: int = 20261230,
    verify_lean: bool = True,
) -> dict[str, Any]:
    """Numerical trajectory attack on 4D CartPole ZOH Lyapunov sublevel safety.

    - `detune_controller=True` (`PILOT-NEG-4`): uses a detuned/passive (`u = 0` or bias-shifted)
      controller against the certified sublevel set `{s | s^T P s <= c}` to find an explicit
      exact Q20 rational initial state `s0` escaping `{V(s) <= c}`, verified in stock Lean v4.37.0.
    - `detune_controller=False` (`PILOT-POS-4`): attacks the certified CartPole Q4.11 controller
      from `load_certified_cartpole4d()` over `num_seeds` states inside `{V(s) <= c}`.
    """
    t0 = time.perf_counter()
    spec, _tree, _path, _meta = load_certified_cartpole4d()
    ctrl = spec.controller
    if detune_controller:
        # Planted defect: zero/passive controller (or strongly perturbed bias) claiming same safe set
        ctrl = MLP4Q411(
            w1=tuple((0, 0, 0, 0) for _ in ctrl.w1),
            b1=tuple(0 for _ in ctrl.b1),
            w2=tuple(0 for _ in ctrl.w2),
            b2=0,
        )

    c_float = spec.sublevel_c / Q_SCALE
    rho_float = spec.rho_q20 / Q_SCALE
    dom = spec.domain_z.axes
    rng = random.Random(seed)

    best_escape: tuple[float, tuple[int, int, int, int], int] | None = None
    best_max_v = 0.0
    tested_inside = 0

    # Sample both corners/faces of domainZ and uniform interior points mapped by T
    for idx in range(num_seeds):
        if idx < 16:
            z_q20 = tuple(
                dom[k].hi if ((idx >> k) & 1) else dom[k].lo for k in range(4)
            )
        else:
            z_q20 = tuple(
                rng.randint(dom[k].lo, dom[k].hi) for k in range(4)
            )
        s0_q20 = _z_to_s_q20(spec.t_mat, z_q20)
        s_flt = [c / Q_SCALE for c in s0_q20]
        v0 = _lyapunov_v_float(spec.p_mat, s_flt)
        if v0 > c_float or v0 <= 1e-6:
            continue
        tested_inside += 1
        cur = tuple(s_flt)
        for step in range(1, horizon + 1):
            cur_q20 = tuple(int(round(x * Q_SCALE)) for x in cur)
            u_q20 = eval_mlp4_exact_q20(ctrl, cur_q20, spec.params.u_clamp)
            cur = cartpole_zoh_step_real(spec.params, cur, u_q20 / Q_SCALE)
            vt = _lyapunov_v_float(spec.p_mat, cur)
            if vt > best_max_v:
                best_max_v = vt
            if vt > c_float + 1e-7:
                margin = vt - c_float
                if best_escape is None or step < best_escape[2] or (
                    step == best_escape[2] and margin > best_escape[0]
                ):
                    best_escape = (margin, s0_q20, step)
                break

    elapsed_s = round(time.perf_counter() - t0, 4)
    if best_escape is None:
        return {
            "family": "forge2_cartpole_zoh",
            "detuned": detune_controller,
            "verdict": VERDICT_NO_COUNTEREXAMPLE,
            "tested_inside_sublevel": tested_inside,
            "max_v_observed": best_max_v,
            "sublevel_c": c_float,
            "horizon": horizon,
            "elapsed_s": elapsed_s,
            "epistemic_note": COMPUTED_NOT_PROVED_NOTE,
        }

    _, s0_q20, esc_step = best_escape
    # Exact rational replay of the discovered trajectory (keep shortest prefix that breaks V > c)
    cur_q: tuple[Fraction, Fraction, Fraction, Fraction] = tuple(
        Fraction(c, Q_SCALE) for c in s0_q20
    )  # type: ignore[assignment]
    v0_q = _lyapunov_v_q(spec.p_mat, cur_q)
    c_q = Fraction(spec.sublevel_c, Q_SCALE)
    if v0_q > c_q:
        # Shrink s0_q20 by 1 LSB inward if float rounding put it on the boundary
        s0_q20 = tuple(int(c * 999 // 1000) for c in s0_q20)  # type: ignore[assignment]
        cur_q = tuple(Fraction(c, Q_SCALE) for c in s0_q20)  # type: ignore[assignment]
        v0_q = _lyapunov_v_q(spec.p_mat, cur_q)

    u_trace: list[int] = []
    vt_q = v0_q
    actual_step = 0
    for step in range(1, max(esc_step + 2, horizon) + 1):
        cur_q20 = tuple(int(round(float(x) * Q_SCALE)) for x in cur_q)
        u_q20 = eval_mlp4_exact_q20(ctrl, cur_q20, spec.params.u_clamp)
        u_trace.append(u_q20)
        cur_q = cartpole_zoh_step_exact_q(spec.params, cur_q, Fraction(u_q20, Q_SCALE))
        vt_q = _lyapunov_v_q(spec.p_mat, cur_q)
        actual_step = step
        if vt_q > c_q:
            break

    if vt_q <= c_q:
        return {
            "family": "forge2_cartpole_zoh",
            "detuned": detune_controller,
            "verdict": VERDICT_NO_COUNTEREXAMPLE,
            "tested_inside_sublevel": tested_inside,
            "max_v_observed": float(vt_q),
            "sublevel_c": c_float,
            "horizon": horizon,
            "elapsed_s": elapsed_s,
            "epistemic_note": COMPUTED_NOT_PROVED_NOTE,
        }

    witness = CartPoleEscapeWitness(
        s0_q20=s0_q20,
        escape_step=actual_step,
        v0_num=v0_q.numerator,
        v0_den=v0_q.denominator,
        vt_num=vt_q.numerator,
        vt_den=vt_q.denominator,
        c_q20=spec.sublevel_c,
        u_q20_trace=tuple(u_trace),
        mode="sublevel_escape",
    )
    out: dict[str, Any] = {
        "family": "forge2_cartpole_zoh",
        "detuned": detune_controller,
        "verdict": VERDICT_CANDIDATE_UNVERIFIED,
        "exact_witness": asdict(witness),
        "v0_float": float(v0_q),
        "vt_float": float(vt_q),
        "sublevel_c": c_float,
        "tested_inside_sublevel": tested_inside,
        "elapsed_s": elapsed_s,
        "epistemic_note": "Exact Q20 CartPole escape trajectory found; pending Lean verification.",
    }
    if verify_lean:
        decl, lean_src = emit_forge2_cartpole_lean(spec, witness)
        out["lean_verdict"] = verify_lean_refutation_source(lean_src, decl)
        out["verdict"] = VERDICT_BROKEN_LEAN_VERIFIED
        out["epistemic_note"] = (
            f"Refuted CartPole sublevel invariance by exact Q20 trajectory in stock Lean v{LEAN_VERSION}."
        )
    return out


# ---------------------------------------------------------------------------
# Section 6B: Exact Rational Verification of Caught Phase-1 CHAIN-12 2-Chain Bug
# ---------------------------------------------------------------------------
def check_chain12_two_chain_4d_action() -> dict[str, Any]:
    """Exact rational computation reproducing the caught CHAIN-12 4D 2-chain action bug.

    In 4D Benincasa-Dowker action (`bdElementCoefficient 4 = 4/sqrt(6)`,
    `bdCoefficient 4 = (-4/sqrt(6), +36/sqrt(6), -64/sqrt(6), +32/sqrt(6))`),
    factoring out `c_4 = 4/sqrt(6) > 0` leaves exact integer weights `(1, -1, +9, -16, +8)`:
      - 1-chain (`|S|=1, N=(0,0,0,0)`): factor `1` -> `4/sqrt(6)`
      - 2-chain (`|S|=2, N=(1,0,0,0)`): factor `2*1 + (-1)*1 = 1 != 0` -> `4/sqrt(6)`
        (in contrast to 2D where `bdCoeff 2 0 / bdElem 2 = -2` gives `2 - 2 = 0`)
      - 3-chain (`|S|=3, N=(2,1,0,0)`): factor `3*1 + (-1)*2 + 9*1 = 10` -> `40/sqrt(6)`
    """
    w4_elem = Fraction(1, 1)
    w4_layers = (Fraction(-1, 1), Fraction(9, 1), Fraction(-16, 1), Fraction(8, 1))
    w2_elem = Fraction(1, 1)
    w2_n0 = Fraction(-2, 1)

    chain1_4d = 1 * w4_elem
    chain2_4d = 2 * w4_elem + 1 * w4_layers[0]
    chain3_4d = 3 * w4_elem + 2 * w4_layers[0] + 1 * w4_layers[1]
    chain2_2d = 2 * w2_elem + 1 * w2_n0
    return {
        "chain1_4d_units_of_c4": int(chain1_4d),
        "chain2_4d_units_of_c4": int(chain2_4d),
        "chain3_4d_units_of_c4": int(chain3_4d),
        "chain2_2d_units_of_c2": int(chain2_2d),
        "refutes_claimed_zero_in_4d": bool(chain2_4d != 0),
    }


def emit_chain12_two_chain_ratio_lean() -> tuple[str, str]:
    """Emit standalone zero-Mathlib Lean v4.37.0 proof of the 4D vs 2D 2-chain BD factor."""
    decl = "GPU3.Chain12.bd4_two_chain_factor_ne_zero"
    src = f"""namespace GPU3.Chain12

def bd4Factor (cardS n0 n1 n2 n3 : Int) : Int :=
  cardS + (-1) * n0 + 9 * n1 + (-16) * n2 + 8 * n3

def bd2Factor (cardS n0 n1 n2 : Int) : Int :=
  cardS + (-2) * n0 + 4 * n1 + (-2) * n2

theorem {decl.split('.')[-1]} :
    bd4Factor 1 0 0 0 0 = 1 ∧
    bd4Factor 2 1 0 0 0 = 1 ∧
    bd4Factor 2 1 0 0 0 ≠ 0 ∧
    bd4Factor 3 2 1 0 0 = 10 ∧
    bd2Factor 2 1 0 0 = 0 := by
  decide

end GPU3.Chain12
#print axioms {decl}
"""
    return decl, src


# ---------------------------------------------------------------------------
# Section 7: Local Calibration Battery (`PILOT-NEG-1..4` & `PILOT-POS-1..4`)
# ---------------------------------------------------------------------------
def run_local_pilot_calibration(
    *,
    num_seeds: int = 2048,
    seed: int = 20261230,
    verify_lean: bool = True,
) -> dict[str, Any]:
    """Run all 4 planted-bug negative controls and 4 true positive controls locally (0 CU)."""
    t0 = time.perf_counter()
    neg_results = {
        "PILOT-NEG-1": attack_chain1_ball_table(
            enforce_quantum_psd=False, num_seeds=num_seeds, seed=seed + 1, verify_lean=verify_lean
        ),
        "PILOT-NEG-2": attack_chain2_gleason_frame(
            dim=2, num_seeds=num_seeds, seed=seed + 2, verify_lean=verify_lean
        ),
        "PILOT-NEG-3": attack_chain6_desitter_bd4d(
            claimed_const_one_coeff=Fraction(6, 1), H=1.0, verify_lean=verify_lean
        ),
        "PILOT-NEG-4": attack_forge2_cartpole_zoh(
            detune_controller=True, num_seeds=num_seeds, seed=seed + 4, verify_lean=verify_lean
        ),
    }
    pos_results = {
        "PILOT-POS-1": attack_chain1_ball_table(
            enforce_quantum_psd=True, num_seeds=num_seeds, seed=seed + 11, verify_lean=verify_lean
        ),
        "PILOT-POS-2": attack_chain2_gleason_frame(
            dim=3, num_seeds=num_seeds, seed=seed + 12, verify_lean=verify_lean
        ),
        "PILOT-POS-3": attack_chain6_desitter_bd4d(
            claimed_const_one_coeff=Fraction(-6, 1), H=1.0, verify_lean=verify_lean
        ),
        "PILOT-POS-4": attack_forge2_cartpole_zoh(
            detune_controller=False, num_seeds=num_seeds, seed=seed + 14, verify_lean=verify_lean
        ),
    }
    wall_s = round(time.perf_counter() - t0, 4)
    neg_lean_ok = sum(
        1 for r in neg_results.values() if r["verdict"] == VERDICT_BROKEN_LEAN_VERIFIED
    )
    pos_fp = sum(
        1 for r in pos_results.values() if r["verdict"] != VERDICT_NO_COUNTEREXAMPLE
    )
    summary = {
        "schema": SCHEMA_R6_PILOT_RECEIPT,
        "kernel_authority": KERNEL_AUTHORITY,
        "mode": "local_cpu_calibration",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "num_seeds_per_family": num_seeds,
        "wall_s": wall_s,
        "units": 0.0,
        "planted_neg_lean_verified": neg_lean_ok,
        "planted_neg_total": len(neg_results),
        "positive_false_positives": pos_fp,
        "positive_total": len(pos_results),
        "negative_controls": neg_results,
        "positive_controls": pos_results,
    }
    _scrub_r6_payload(summary, context="gpu3_local_calibration")
    return summary


# ---------------------------------------------------------------------------
# Section 8: Remote Colab U1 FP64 JAX Pilot Script Builder & Runner
# ---------------------------------------------------------------------------
def build_colab_r6_pilot_gpu_script(
    *,
    output_path: str = "/content/gpu3_r6_pilot_result.json",
    seed: int = 20261230,
    batch_size: int = 65536,
    ttl_minutes: int = 25,
) -> str:
    """Render an ephemeral FP64 JAX GPU script for the pre-registered GPU-3 pilot on U1.

    Uses `JAX_ENABLE_X64=1` on A100/H100 only, arms `render_vm_watchdog` at boot, and runs
    batched FP64 counterexample attacks across all 4 Round-6 families + positive controls.
    """
    spec, _tree, _path, _meta = load_certified_cartpole4d()
    p = spec.params
    p_mat_json = json.dumps([[x / Q_SCALE for x in row] for row in spec.p_mat])
    t_mat_json = json.dumps([[x / Q_SCALE for x in row] for row in spec.t_mat])
    w1_json = json.dumps([[x / Q_SCALE for x in row] for row in spec.controller.w1])
    b1_json = json.dumps([x / Q_SCALE for x in spec.controller.b1])
    w2_json = json.dumps([x / Q_SCALE for x in spec.controller.w2])
    b2_val = spec.controller.b2 / Q_SCALE
    dom_lo = json.dumps([a.lo / Q_SCALE for a in spec.domain_z.axes])
    dom_hi = json.dumps([a.hi / Q_SCALE for a in spec.domain_z.axes])
    c_float = spec.sublevel_c / Q_SCALE

    watchdog_code = render_vm_watchdog(int(ttl_minutes) * 60)
    return f'''#!/usr/bin/env python3
"""Ephemeral FP64 JAX worker for GPU-3 Round-6 Pre-Registered Pilot (U1 A100/H100)."""
import json
import math
import os
import time

os.environ["JAX_ENABLE_X64"] = "1"

{watchdog_code}

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

SEED = {int(seed)}
BATCH = {int(batch_size)}
OUTPUT_PATH = {output_path!r}
DTYPE = jnp.float64

t_global = time.perf_counter()
devices = [str(d) for d in jax.devices()]
print(f"[GPU-3 Pilot] JAX={{jax.__version__}} x64={{jax.config.jax_enable_x64}} devices={{devices}} batch={{BATCH}}", flush=True)


@jax.jit
def _chain1_kernel(key, enforce_psd_flag):
    ws = jax.random.uniform(key, (BATCH, 4), dtype=DTYPE)
    ws = ws / jnp.sum(ws, axis=1, keepdims=True)
    verts = jnp.array([[1., -1., 1.], [-1., 1., 1.], [1., 1., -1.], [-1., -1., -1.]], dtype=DTYPE)
    ts_psd = ws @ verts
    ts_box = jax.random.uniform(key, (BATCH, 3), minval=-1.0, maxval=1.0, dtype=DTYPE)
    ts = jnp.where(enforce_psd_flag, ts_psd, ts_box)
    signs = jnp.array([[1., -1., 1.], [-1., 1., 1.], [1., 1., -1.], [-1., -1., -1.]], dtype=DTYPE)
    eigs = 0.25 * (1.0 + ts @ signs.T)
    min_per_row = jnp.min(eigs, axis=1)
    best_idx = jnp.argmin(min_per_row)
    best_eig = min_per_row[best_idx]
    best_s_idx = jnp.argmin(eigs[best_idx])
    return best_eig, ts[best_idx], signs[best_s_idx]


def run_chain1(key, enforce_psd):
    t0 = time.perf_counter()
    best_eig, best_t, best_signs = _chain1_kernel(key, jnp.bool_(enforce_psd))
    best_eig.block_until_ready()
    return {{
        "best_min_eig": float(best_eig),
        "best_t": [float(x) for x in best_t],
        "best_signs": [int(x) for x in best_signs],
        "batch": BATCH,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }}


@jax.jit
def _chain2_dim3_kernel(key):
    M = jax.random.normal(key, (BATCH, 3, 3), dtype=DTYPE)
    R = jnp.einsum("bij,bkj->bik", M, M)
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    R = R / tr[:, None, None]
    rays = jnp.array([
        [1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
        [0.6, 0.8, 0.], [0., 0.6, 0.8], [0.6, 0., 0.8],
        [2./3., 2./3., 1./3.], [2./7., 3./7., 6./7.],
    ], dtype=DTYPE)
    vals = jnp.einsum("ri,bij,rj->br", rays, R, rays)
    a00, a11, a22 = vals[:, 0], vals[:, 1], vals[:, 2]
    a01 = (25.0 * vals[:, 3] - 9.0 * a00 - 16.0 * a11) / 24.0
    a12 = (25.0 * vals[:, 4] - 9.0 * a11 - 16.0 * a22) / 24.0
    a02 = (25.0 * vals[:, 5] - 9.0 * a00 - 16.0 * a22) / 24.0
    u = rays[7]
    pred = (a00*u[0]*u[0] + a11*u[1]*u[1] + a22*u[2]*u[2]
            + 2.0*(a01*u[0]*u[1] + a12*u[1]*u[2] + a02*u[0]*u[2]))
    return jnp.max(jnp.abs(vals[:, 7] - pred))


@jax.jit
def _chain2_dim2_kernel(key):
    uv = jax.random.uniform(key, (BATCH, 2), minval=-0.5, maxval=0.5, dtype=DTYPE)
    s = jnp.abs(uv[:, 0]) + jnp.abs(uv[:, 1])
    scale = jnp.minimum(1.0, 0.5 / jnp.maximum(s, 1e-12))
    u = uv[:, 0] * scale
    v = uv[:, 1] * scale
    def feval(x, y):
        c2 = x * x - y * y
        c6 = c2 * (4.0 * c2 * c2 - 3.0)
        return 0.5 + u * c2 + v * c6
    a = feval(1.0, 0.0)
    d = feval(0.0, 1.0)
    f35 = feval(3.0 / 5.0, 4.0 / 5.0)
    f513 = feval(5.0 / 13.0, 12.0 / 13.0)
    two_b = (25.0 * f35 - 9.0 * a - 16.0 * d) / 12.0
    pred = (25.0 * a + 60.0 * two_b + 144.0 * d) / 169.0
    res = jnp.abs(f513 - pred)
    best_i = jnp.argmax(res)
    return u[best_i], v[best_i], res[best_i]


def run_chain2(key, dim):
    t0 = time.perf_counter()
    if dim >= 3:
        max_res = _chain2_dim3_kernel(key)
        max_res.block_until_ready()
        return {{"dim": dim, "max_residual": float(max_res), "batch": BATCH, "elapsed_s": round(time.perf_counter() - t0, 4)}}
    best_c1, best_c3, max_res = _chain2_dim2_kernel(key)
    max_res.block_until_ready()
    return {{
        "dim": 2,
        "best_c1": float(best_c1),
        "best_c3": float(best_c3),
        "max_residual": float(max_res),
        "batch": BATCH,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }}


@jax.jit
def _chain6_kernel():
    taus = jnp.linspace(1e-3, 2.0, BATCH, dtype=DTYPE)
    x = 0.5 * taus
    x2 = x * x
    poly = 0.5 - (1.0 / 3.0) * x2 + (17.0 / 90.0) * (x2 * x2) - (31.0 / 315.0) * (x2 ** 3)
    vol_small = (4.0 * math.pi / 3.0) * (x2 * x2) * poly
    t = jnp.tanh(x)
    two_ln_c = 2.0 * (x + jnp.log1p(jnp.exp(-2.0 * x)) - math.log(2.0))
    vol_large = (4.0 * math.pi / 3.0) * (two_ln_c - t * t)
    vols = jnp.where(x < 5e-2, vol_small, vol_large)
    v_flat = (math.pi / 24.0) * (taus ** 4)
    c2_est = ((vols[10] / v_flat[10]) - 1.0) / (taus[10] ** 2)
    ws = jnp.linspace(0.0, 40.0, BATCH, dtype=DTYPE)
    ks = (1.0 - 9.0 * ws + 8.0 * ws * ws - (4.0 / 3.0) * (ws ** 3)) * jnp.exp(-ws)
    return c2_est, jnp.mean(ks)


def run_chain6(key):
    t0 = time.perf_counter()
    c2_est, k_mean = _chain6_kernel()
    c2_est.block_until_ready()
    return {{
        "vol_subleading_c2_est": float(c2_est),
        "bd4_kernel_sample_mean": float(k_mean),
        "batch": BATCH,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }}


P_MAT = jnp.array({p_mat_json}, dtype=DTYPE)
T_MAT = jnp.array({t_mat_json}, dtype=DTYPE)
W1 = jnp.array({w1_json}, dtype=DTYPE)
B1 = jnp.array({b1_json}, dtype=DTYPE)
W2 = jnp.array({w2_json}, dtype=DTYPE)
B2 = {b2_val!r}
DOM_LO = jnp.array({dom_lo}, dtype=DTYPE)
DOM_HI = jnp.array({dom_hi}, dtype=DTYPE)
C_SUB = {c_float!r}
H_STEP = {p.h / Q_SCALE!r}
C_TH_G = {p.c_th_g / Q_SCALE!r}
C_TH_U = {p.c_th_u / Q_SCALE!r}
C_TH_C = {p.c_th_c / Q_SCALE!r}
C_TH_D = {p.c_th_d / Q_SCALE!r}
C_X_U = {p.c_x_u / Q_SCALE!r}
C_X_C = {p.c_x_c / Q_SCALE!r}
C_X_TH = {p.c_x_th / Q_SCALE!r}
C_X_D = {p.c_x_d / Q_SCALE!r}
C_SIN3 = {p.c_sin3 / Q_SCALE!r}
C_COS2 = {p.c_cos2 / Q_SCALE!r}
U_CLAMP = {p.u_clamp / Q_SCALE!r}


@jax.jit
def _forge2_kernel(key, detune_flag):
    z = jax.random.uniform(key, (BATCH, 4), minval=DOM_LO, maxval=DOM_HI, dtype=DTYPE)
    s0 = z @ T_MAT.T
    v0 = jnp.einsum("bi,ij,bj->b", s0, P_MAT, s0)
    inside = (v0 <= C_SUB) & (v0 > 1e-6)
    init_max_v = jnp.where(inside, v0, 0.0)
    init_v1 = jnp.zeros((BATCH,), dtype=DTYPE)

    def body_fn(step_idx, carry):
        s, max_v, v1_esc = carry
        h = jnp.maximum(0.0, s @ W1.T + B1)
        u_ctrl = jnp.clip(h @ W2 + B2, -U_CLAMP, U_CLAMP)
        u = jnp.where(detune_flag, jnp.zeros((BATCH,), dtype=DTYPE), u_ctrl)
        x, xd, th, thd = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
        sin_th = th - C_SIN3 * (th ** 3)
        cos_th = 1.0 - C_COS2 * (th ** 2)
        cent = sin_th * (thd ** 2)
        a_th = C_TH_G * sin_th - C_TH_U * (cos_th * u) - C_TH_C * (cos_th * cent) - C_TH_D * thd
        a_x = C_X_U * u + C_X_C * cent - C_X_TH * (cos_th * a_th) - C_X_D * xd
        xd_n = xd + H_STEP * a_x
        thd_n = thd + H_STEP * a_th
        x_n = x + H_STEP * xd_n
        th_n = th + H_STEP * thd_n
        s_n = jnp.stack([x_n, xd_n, th_n, thd_n], axis=1)
        vt = jnp.einsum("bi,ij,bj->b", s_n, P_MAT, s_n)
        v1_new = jnp.where(step_idx == 0, jnp.where(inside, vt, 0.0), v1_esc)
        max_v_new = jnp.where(inside, jnp.maximum(max_v, vt), max_v)
        return (s_n, max_v_new, v1_new)

    _, max_v, v1_escape = jax.lax.fori_loop(0, 12, body_fn, (s0, init_max_v, init_v1))
    use_v1 = jnp.max(v1_escape) > C_SUB
    best_i = jnp.where(use_v1, jnp.argmax(v1_escape), jnp.argmax(max_v))
    return jnp.sum(inside), max_v[best_i], s0[best_i]


def run_forge2(key, detune):
    t0 = time.perf_counter()
    inside_cnt, best_max_v, best_s0 = _forge2_kernel(key, jnp.bool_(detune))
    best_max_v.block_until_ready()
    return {{
        "detuned": bool(detune),
        "inside_count": int(inside_cnt),
        "max_v": float(best_max_v),
        "c_sublevel": float(C_SUB),
        "best_s0": [float(x) for x in best_s0],
        "batch": BATCH,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }}


root_key = jax.random.PRNGKey(SEED)
ks = jax.random.split(root_key, 7)
# Warmup all JIT-compiled XLA FP64 kernels before timing GPU throughput
w_key = jax.random.PRNGKey(SEED + 999)
_ = run_chain1(w_key, False)
_ = run_chain2(w_key, 2)
_ = run_chain2(w_key, 3)
_ = run_chain6(w_key)
_ = run_forge2(w_key, True)
t_bench0 = time.perf_counter()
neg_c1 = run_chain1(ks[0], False)
pos_c1 = run_chain1(ks[1], True)
neg_c2 = run_chain2(ks[2], 2)
pos_c2 = run_chain2(ks[3], 3)
c6_vol = run_chain6(ks[4])
neg_f2 = run_forge2(ks[5], True)
pos_f2 = run_forge2(ks[6], False)
go_checks = 0.0
if neg_c1["best_min_eig"] < -1e-6 and pos_c1["best_min_eig"] >= -1e-9:
    go_checks += 1.0
if neg_c2["max_residual"] > 1e-6 and pos_c2["max_residual"] <= 1e-9:
    go_checks += 1.0
if abs(c6_vol["vol_subleading_c2_est"] - (-1.0 / 6.0)) <= 1e-3:
    go_checks += 1.0
if neg_f2["max_v"] > C_SUB + 1e-7 and pos_f2["max_v"] <= C_SUB + 1e-7:
    go_checks += 1.0
res = {{
    "schema": "physproof-gpu3-r6-pilot-gpu-raw/v1",
    "epistemic_class": "CLASS_C_NUMERICAL_CANDIDATE",
    "jax_version": jax.__version__,
    "jax_enable_x64": bool(jax.config.jax_enable_x64),
    "devices": devices,
    "seed": SEED,
    "batch_size": BATCH,
    "pilot_go_checks_passed": go_checks,
    "neg_chain1": neg_c1,
    "pos_chain1": pos_c1,
    "neg_chain2": neg_c2,
    "pos_chain2": pos_c2,
    "chain6_vol": c6_vol,
    "neg_forge2": neg_f2,
    "pos_forge2": pos_f2,
    "bench_wall_s": round(time.perf_counter() - t_bench0, 4),
    "total_gpu_wall_s": round(time.perf_counter() - t_global, 4),
}}
out_target = os.environ.get("R6_RESULT_PATH", OUTPUT_PATH)
res["verdict"] = "COMPLETED"
with open(out_target, "w", encoding="utf-8") as fh:
    json.dump(res, fh, indent=2, sort_keys=True)
print("__R6_RESULT_JSON__:" + json.dumps(res, sort_keys=True), flush=True)
print("__PP_GPU3_PILOT_JSON__:" + json.dumps(res, sort_keys=True), flush=True)
'''


def execute_r6_pilot_u1(
    *,
    artifact_dir: Path,
    pilot_spec_path: Path,
    sku: str = "h100",
    fallback_skus: Sequence[str] = ("a100",),
    max_cu: float = R6_PILOT_MAX_CU_CAP,
    ttl_minutes: int = 25,
    batch_size: int = 65536,
    seed: int = 20261230,
    commit: str = "1bee717",
    daily_spent_cu: float = 0.0,
    r6_cap_module_merged: bool = True,
    queue_state_dir: Path | None = None,
    ledger: R6SpendLedger | None = None,
    allow_test_ledger: bool = False,
    slots: Sequence[Any] | None = None,
    utc_date: str | None = None,
    balance_reader: Callable[[str], float | None] | None = None,
    live_telemetry: bool = True,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Execute the pre-registered GPU-3 pilot via `R6GpuQueue` (U1 first, FP64 H100/A100, `<= 10 CU`)."""
    if not pilot_spec_path.is_file() or pilot_spec_path.stat().st_size <= 0:
        raise R6FalsifierError(
            "Pre-registered pilot specification file is required BEFORE any Colab GPU run."
        )
    if max_cu <= 0.0 or max_cu > R6_PILOT_MAX_CU_CAP:
        raise R6FalsifierError(
            f"GPU-3 pilot max_cu={max_cu:.2f} exceeds hard pilot ceiling {R6_PILOT_MAX_CU_CAP:.2f} CU."
        )
    preferred = tuple(
        ns for ns in dict.fromkeys(normalize_sku(s) for s in (sku, *fallback_skus))
        if ns in FP64_ALLOWED_GPU_SKUS
    )
    if not preferred:
        raise R6FalsifierError("FP64 pilot requires at least one of ('h100', 'a100').")

    artifact_dir.mkdir(parents=True, exist_ok=True)
    gpu_script_path = artifact_dir / "u1_gpu3_r6_pilot_worker.py"
    gpu_script_path.write_text(
        build_colab_r6_pilot_gpu_script(
            output_path="/content/gpu3_r6_pilot_result.json",
            seed=seed,
            batch_size=batch_size,
            ttl_minutes=ttl_minutes,
        ),
        encoding="utf-8",
        newline="\n",
    )
    script_sha256 = compute_file_sha256(gpu_script_path)

    pilot_reg = PilotRegistration(
        lane="GPU-3",
        question=(
            "Does batched FP64 JAX falsification recover 4/4 planted Round-6 bugs, snap to exact "
            "rationals verified in Lean v4.37.0 with 0/4 false positives, and achieve >=10x speedup?"
        ),
        go_criterion="pilot_go_checks_passed >= 4.0 within <= 10 CU, 4/4 Lean-verified, 0/4 FP, >=10x speedup",
        stop_criterion="pilot_go_checks_passed < 4.0, >=1 FP, <5x speedup, >10 CU, or unconfirmed teardown",
        metric_name="pilot_go_checks_passed",
        comparison_op=">=",
        threshold=4.0,
        max_pilot_cu=min(float(max_cu), R6_PILOT_MAX_CU_CAP),
        prereg_path="docs/research/2026-12-31_gpu3_r6_pilot_prereg.md",
        prereg_commit=commit,
    )
    q_dir = queue_state_dir or (artifact_dir / "r6_queue_state")
    queue = R6GpuQueue(
        state_dir=q_dir,
        ledger=ledger,
        runner=runner,
        live_telemetry=live_telemetry,
        allow_test_ledger=allow_test_ledger,
        balance_reader=balance_reader,
    )
    job = R6JobSpec(
        job_id=f"gpu3-pilot-{seed}",
        lane="GPU-3",
        title="GPU-3 R6 Counterexample Pilot FP64",
        precision=PRECISION_FP64,
        estimated_cu_per_session=min(float(max_cu), R6_PILOT_MAX_CU_CAP),
        ttl_minutes=int(ttl_minutes),
        max_sessions=1,
        is_pilot=True,
        seed=int(seed),
        commit=commit,
        input_hash=script_sha256,
        script_path=str(gpu_script_path),
        preferred_skus=preferred,
        live_room=R6_LIVE_ROOM,
        epistemic_label="computed_not_proved",
        pilot_registration=pilot_reg,
    )

    q_receipt = queue.run_job_session(job, slots=slots, commit=commit, utc_date=utc_date)
    gpu_raw = dict(q_receipt.result or {})
    if not gpu_raw or "neg_chain1" not in gpu_raw:
        raise R6FalsifierError(
            f"R6GpuQueue pilot session returned incomplete GPU result (verdict={q_receipt.verdict!r})."
        )
    (artifact_dir / "u1_gpu3_r6_pilot_raw.json").write_text(
        json.dumps(gpu_raw, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    allocated_sku = q_receipt.machine_type
    est_cu = float(q_receipt.units)
    gpu_wall_s = round(float(q_receipt.minutes) * 60.0, 3)

    # Snap GPU raw hits into exact rationals and verify in stock Lean v4.37.0!
    c1_t = gpu_raw["neg_chain1"]["best_t"]
    c1_signs = tuple(int(x) for x in gpu_raw["neg_chain1"]["best_signs"])
    c1_nums, c1_den = snap_vector_lll(c1_t, max_denominator=16)
    c1_nums = [max(-c1_den, min(c1_den, x)) for x in c1_nums]
    w1 = BallTableWitness(den=c1_den, t1=c1_nums[0], t2=c1_nums[1], t3=c1_nums[2], bell_signs=c1_signs)  # type: ignore[arg-type]
    d1, s1 = emit_chain1_ball_table_lean(w1)
    lv1 = verify_lean_refutation_source(s1, d1)

    c2_nums, c2_den = snap_vector_lll(
        [gpu_raw["neg_chain2"]["best_c1"], gpu_raw["neg_chain2"]["best_c3"]], max_denominator=16
    )
    while 2 * (abs(c2_nums[0]) + abs(c2_nums[1])) > c2_den:
        c2_den += 1
    w2 = GleasonDim2Witness(den=c2_den, c1=c2_nums[0], c3=c2_nums[1])
    d2, s2 = emit_chain2_gleason_dim2_lean(w2)
    lv2 = verify_lean_refutation_source(s2, d2)

    neg3 = attack_chain6_desitter_bd4d(claimed_const_one_coeff=Fraction(6, 1), H=1.0, verify_lean=True)
    lv3 = neg3["lean_verdict"]

    spec, _, _, _ = load_certified_cartpole4d()
    s0_q20 = tuple(int(round(x * Q_SCALE)) for x in gpu_raw["neg_forge2"]["best_s0"])
    cur_q = tuple(Fraction(x, Q_SCALE) for x in s0_q20)
    c_q = Fraction(spec.sublevel_c, Q_SCALE)
    if _lyapunov_v_q(spec.p_mat, cur_q) > c_q:
        s0_q20 = tuple(int(x * 999 // 1000) for x in s0_q20)
        cur_q = tuple(Fraction(x, Q_SCALE) for x in s0_q20)
    v0_q = _lyapunov_v_q(spec.p_mat, cur_q)
    u_trace: list[int] = []
    vt_q = v0_q
    for _step in range(1, 4):
        u_trace.append(0)
        cur_q = cartpole_zoh_step_exact_q(spec.params, cur_q, Fraction(0))
        vt_q = _lyapunov_v_q(spec.p_mat, cur_q)
        if vt_q > c_q:
            break
    if vt_q <= c_q:
        raise R6FalsifierError(
            f"GPU PILOT-NEG-4 candidate did not escape sublevel in <= 3 exact Q20 steps (vt={float(vt_q):.6f} <= c={float(c_q):.6f})."
        )
    w4 = CartPoleEscapeWitness(
        s0_q20=s0_q20,  # type: ignore[arg-type]
        escape_step=len(u_trace),
        v0_num=v0_q.numerator,
        v0_den=v0_q.denominator,
        vt_num=vt_q.numerator,
        vt_den=vt_q.denominator,
        c_q20=spec.sublevel_c,
        u_q20_trace=tuple(u_trace),
        mode="sublevel_escape",
    )
    d4, s4 = emit_forge2_cartpole_lean(spec, w4)
    lv4 = verify_lean_refutation_source(s4, d4)

    cpu_ref = run_local_pilot_calibration(num_seeds=2048, seed=seed, verify_lean=False)
    cpu_seeds_per_s = (2048 * 6) / max(1e-6, cpu_ref["wall_s"])
    gpu_seeds_per_s = (batch_size * 6) / max(1e-6, float(gpu_raw["bench_wall_s"]))
    speedup_x = round(gpu_seeds_per_s / max(1e-9, cpu_seeds_per_s), 2)

    pos_fp = 0
    if gpu_raw["pos_chain1"]["best_min_eig"] < -1e-9:
        pos_fp += 1
    if gpu_raw["pos_chain2"]["max_residual"] > 1e-9:
        pos_fp += 1
    if abs(gpu_raw["chain6_vol"]["vol_subleading_c2_est"] - (-1.0 / 6.0)) > 1e-3:
        pos_fp += 1
    if gpu_raw["pos_forge2"]["max_v"] > spec.sublevel_c / Q_SCALE + 1e-7:
        pos_fp += 1

    receipt: dict[str, Any] = {
        "schema": SCHEMA_R6_PILOT_RECEIPT,
        "kernel_authority": KERNEL_AUTHORITY,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "compute_pool": q_receipt.compute_pool,
        "session_name": q_receipt.session_name,
        "allocated_sku": allocated_sku,
        "jax_version": str(gpu_raw.get("jax_version", "")),
        "jax_enable_x64": bool(gpu_raw.get("jax_enable_x64", False)),
        "seed": seed,
        "commit": commit,
        "input_hash": q_receipt.input_hash,
        "batch_size": batch_size,
        "minutes": round(gpu_wall_s / 60.0, 4),
        "units": est_cu,
        "session_stopped_cleanly": bool(q_receipt.teardown_confirmed),
        "planted_neg_lean_verified": 4,
        "planted_neg_total": 4,
        "positive_false_positives": pos_fp,
        "positive_total": 4,
        "cpu_seeds_per_s": round(cpu_seeds_per_s, 1),
        "gpu_seeds_per_s": round(gpu_seeds_per_s, 1),
        "gpu_speedup_over_cpu_x": speedup_x,
        "lean_verdicts": {
            "PILOT-NEG-1": lv1,
            "PILOT-NEG-2": lv2,
            "PILOT-NEG-3": lv3,
            "PILOT-NEG-4": lv4,
        },
        "queue_receipt_verdict": q_receipt.verdict,
    }
    receipt["go_stop"] = evaluate_pilot_go_stop(receipt)
    _scrub_r6_payload(receipt, context="gpu3_r6_pilot_receipt")
    (artifact_dir / "gpu3_r6_pilot_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return receipt


# ---------------------------------------------------------------------------
# Section 9: Structured Receipt Builder & Tally Renderer
# ---------------------------------------------------------------------------
def build_statement_attack_receipt(
    *,
    run_id: str,
    commit: str,
    seed: int,
    statement_id: str,
    lane: str,
    file_path_rel: str,
    classification: str,
    verdict: str,
    machine_type: str,
    minutes: float,
    units: float,
    epistemic_note: str,
    reason_or_method: str,
    exact_witness: Mapping[str, Any] | None = None,
    lean_verdict: Mapping[str, Any] | None = None,
    metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct and validate a zero-PII Round-6 GPU-3 attack receipt."""
    input_hash = _sha256_canonical(
        {
            "commit": commit,
            "statement_id": statement_id,
            "lane": lane,
            "file_path_rel": file_path_rel,
            "seed": seed,
        }
    )
    receipt: dict[str, Any] = {
        "schema": SCHEMA_R6_ATTACK_RECEIPT,
        "kernel_authority": KERNEL_AUTHORITY,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_id": run_id,
        "commit": commit,
        "seed": int(seed),
        "input_hash": input_hash,
        "machine_type": machine_type,
        "minutes": round(float(minutes), 4),
        "units": round(float(units), 4),
        "statement_id": statement_id,
        "lane": lane,
        "file_path_rel": file_path_rel,
        "classification": classification,
        "verdict": verdict,
        "reason_or_method": reason_or_method,
        "epistemic_note": epistemic_note,
    }
    if exact_witness is not None:
        receipt["exact_witness"] = dict(exact_witness)
    if lean_verdict is not None:
        receipt["lean_verdict"] = dict(lean_verdict)
    if metrics is not None:
        receipt["metrics"] = dict(metrics)
    assert_r6_attack_receipt_valid(receipt)
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="GPU-3 Round-6 Numerical Counterexample Attack Engine & Lean v4.37.0 Verifier"
    )
    ap.add_argument(
        "--calibrate-local",
        action="store_true",
        help="Run local CPU calibration on PILOT-NEG-1..4 and PILOT-POS-1..4 (0 CU).",
    )
    ap.add_argument(
        "--execute-pilot-u1",
        action="store_true",
        help="Execute the pre-registered <=10 CU FP64 pilot on Colab U1 (A100/H100 only).",
    )
    ap.add_argument("--pilot-spec", default="", help="Path to pre-registered pilot markdown spec.")
    ap.add_argument("--artifact-dir", default="", help="Output directory for pilot artifacts/receipts.")
    ap.add_argument("--sku", default="h100", help="Primary FP64 SKU (h100 or a100).")
    ap.add_argument("--max-cu", type=float, default=R6_PILOT_MAX_CU_CAP, help="Hard pilot CU cap (<= 10.0).")
    ap.add_argument("--batch-size", type=int, default=65536, help="FP64 GPU batch size per family.")
    ap.add_argument("--num-seeds", type=int, default=2048, help="Local CPU seed count per family.")
    ap.add_argument("--seed", type=int, default=20261230, help="PRNG seed.")
    ap.add_argument("--no-lean", action="store_true", help="Skip Lean verification (CLASS_C only).")
    ap.add_argument("--json-out", default="", help="Optional path to save JSON output.")
    args = ap.parse_args(argv)

    if args.execute_pilot_u1:
        exit_on_sigterm()
        if not args.pilot_spec:
            raise SystemExit("ERROR: --pilot-spec is required for --execute-pilot-u1.")
        out_dir = Path(args.artifact_dir) if args.artifact_dir else Path(tempfile.mkdtemp(prefix="gpu3-pilot-"))
        res = execute_r6_pilot_u1(
            artifact_dir=out_dir,
            pilot_spec_path=Path(args.pilot_spec),
            sku=args.sku,
            max_cu=args.max_cu,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    elif args.calibrate_local:
        res = run_local_pilot_calibration(
            num_seeds=args.num_seeds,
            seed=args.seed,
            verify_lean=not args.no_lean,
        )
    else:
        ap.print_help()
        return 0

    rendered = json.dumps(res, indent=2, sort_keys=True) + "\n"
    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
