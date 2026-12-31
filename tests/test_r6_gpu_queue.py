"""Unit & FakeColab tests for Round-6 GPU Queue, 6,200 CU Cap, Checkpoint/Resume & Pilot Gate."""
from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

from campaigns import colab_runner, fleet_arbiter, r6_gpu_queue
from campaigns.fleet_arbiter import (
    PER_SLOT_RESERVE_FLOOR_CU,
    TRI_ULTRA_TOTAL_RESERVE_FLOOR_CU,
    SlotPoolState,
)
from campaigns.paid_session import MachineMayBeRunningError, PaidSession
from campaigns.r6_gpu_queue import (
    KERNEL_AUTHORITY,
    PRECISION_FP32,
    PRECISION_FP64,
    R6_ACCOUNT_PRIORITY,
    R6_FP32_GPU_CHAIN,
    R6_FP64_GPU_CHAIN,
    R6_LANE_CEILINGS_CU,
    R6_LANE_PRIORITY_ORDER,
    R6_MAX_CONCURRENT_GPUS,
    R6_MAX_CU_PER_DAY,
    R6_MAX_CU_PER_SESSION,
    R6_MAX_GPUS_PER_ACCOUNT,
    R6_MAX_MINUTES_PER_SESSION,
    R6_PILOT_MAX_CU,
    R6_PILOT_RECOMMENDED_PLANNED_CU,
    R6_SKU_COLAB_FLAG_CHAINS,
    R6_TOTAL_CU_CAP,
    R6_WORK_LANES,
    SCHEMA_R6_JOB_RECEIPT,
    SCHEMA_R6_JOB_RECEIPT_V1,
    PilotRegistration,
    R6BudgetExceededError,
    R6CheckpointError,
    R6CheckpointState,
    R6ForeignSessionError,
    R6GpuQueue,
    R6JobReceipt,
    R6JobSpec,
    R6PilotRequiredError,
    R6PrecisionLockError,
    R6QueueError,
    R6QueueHaltedError,
    R6ReceiptValidationError,
    R6Reservation,
    R6SpendLedger,
    R6TelemetryViolationError,
    R6UnhaltResult,
    SingleTelemetryStreamGuard,
    assert_safe_to_stop_r6_session,
    assert_valid_r6_receipt,
    build_r6_remote_wrapper_script,
    build_telemetry_spec,
    canonical_r6_ledger_path,
    canonical_r6_state_dir,
    compute_canonical_sha256,
    compute_file_sha256,
    compute_watchdog_ttl_seconds,
    evaluate_balance_delta_guard,
    evaluate_pilot_quantitative_gate,
    evaluate_r6_preflight,
    inspect_slot_machines,
    load_checkpoint_state,
    make_r6_session_name,
    resolve_candidate_skus,
    save_checkpoint_state,
    select_r6_account_slot,
    slot_has_any_running_machine,
    unhalt_ledger,
    validate_r6_job_provenance,
    validate_r6_ledger_path,
    validate_r6_receipt,
)
from guards.pple_receipt import find_pii_or_local_paths
from tests.fake_colab import FakeColab
from tests.import_scan import third_party_imports

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_DAY = "2026-12-31"
TEST_NEXT_DAY = "2027-01-01"
TEST_HASH = compute_canonical_sha256({"input": "r6-test"})


def _healthy_slots(u1: float = 5500.0, u2: float = 2500.0, u3: float = 2500.0) -> tuple[SlotPoolState, ...]:
    return (
        SlotPoolState(slot="u1", authenticated=True, balance_cu=u1),
        SlotPoolState(slot="u2", authenticated=True, balance_cu=u2),
        SlotPoolState(slot="u3", authenticated=True, balance_cu=u3),
    )


def _pilot_reg(
    lane: str = "GPU-4",
    *,
    metric_name: str = "exact_match_rate",
    comparison_op: str = ">=",
    threshold: float = 1.0,
) -> PilotRegistration:
    return PilotRegistration(
        lane=lane,
        question="Does (5,10,5) layered sum match exact reference within 10 CU?",
        go_criterion="exact_match_rate >= 1.0 on (5,10,5) in <= 20 min on A100/H100",
        stop_criterion="exact_match_rate < 1.0 or > 10 CU required for pilot",
        metric_name=metric_name,
        comparison_op=comparison_op,
        threshold=threshold,
    )


def _make_receipt(
    *,
    job_id: str = "job-1",
    session_index: int = 0,
    utc_date: str = TEST_DAY,
    lane: str = "GPU-4",
    compute_pool: str = "U1",
    is_pilot: bool = False,
    units: float = 10.0,
    minutes: float = 40.0,
    machine_type: str = "h100",
    precision: str = PRECISION_FP64,
    verdict: str = "COMPLETED",
    pilot_question: str = "",
    pilot_go_criterion: str = "",
    pilot_stop_criterion: str = "",
    pilot_metric_name: str = "",
    pilot_comparison_op: str = "",
    pilot_threshold: float | None = None,
    pilot_observed_value: float | None = None,
    reserve_draw: bool = False,
    reserve_reason: str = "",
    balance_checked: bool = True,
    result: dict | None = None,
) -> R6JobReceipt:
    return R6JobReceipt(
        job_id=job_id,
        session_index=session_index,
        utc_date=utc_date,
        timestamp_utc=f"{utc_date}T12:00:00Z",
        lane=lane,
        compute_pool=compute_pool,
        is_pilot=is_pilot,
        commit="bc1e31c",
        seed=42,
        input_hash=TEST_HASH,
        machine_type=machine_type,
        precision=precision,
        minutes=minutes,
        units=units,
        result=result if result is not None else {"value": 123},
        verdict=verdict,
        session_name=make_r6_session_name(lane, compute_pool.lower(), job_id, session_index),
        teardown_confirmed=True,
        telemetry_streams_opened=1,
        epistemic_label="computed_not_proved",
        kernel_authority=0,
        pilot_question=pilot_question,
        pilot_go_criterion=pilot_go_criterion,
        pilot_stop_criterion=pilot_stop_criterion,
        pilot_metric_name=pilot_metric_name,
        pilot_comparison_op=pilot_comparison_op,
        pilot_threshold=pilot_threshold,
        pilot_observed_value=pilot_observed_value,
        reserve_draw=reserve_draw,
        reserve_reason=reserve_reason,
        balance_checked=balance_checked,
    )


def _go_pilot_receipt(lane: str = "GPU-4", units: float = 5.0, utc_date: str = "2026-12-30") -> R6JobReceipt:
    reg = _pilot_reg(lane)
    return _make_receipt(
        job_id=f"pilot-{lane.lower()}",
        utc_date=utc_date,
        lane=lane,
        is_pilot=True,
        units=units,
        minutes=20.0,
        verdict="GO",
        pilot_question=reg.question,
        pilot_go_criterion=reg.go_criterion,
        pilot_stop_criterion=reg.stop_criterion,
        pilot_metric_name=reg.metric_name,
        pilot_comparison_op=reg.comparison_op,
        pilot_threshold=reg.threshold,
        pilot_observed_value=1.0,
        result={"exact_match_rate": 1.0},
    )


class TestR6GpuQueueConstantsAndIsolation(unittest.TestCase):
    def test_stdlib_only_zero_third_party_imports(self) -> None:
        bad = third_party_imports(
            REPO_ROOT / "campaigns" / "r6_gpu_queue.py",
            own=("campaigns", "guards", "forge"),
        )
        self.assertEqual(bad, set())

    def test_legacy_caps_and_reserves_unchanged(self) -> None:
        self.assertEqual(colab_runner.LANE_B_MAX_CU_PER_RUN, 15.0)
        self.assertEqual(colab_runner.LANE_B_MAX_CU_PER_DAY, 25.0)
        self.assertEqual(colab_runner.LANE_B_MAX_CU_PROGRAM, 40.0)
        self.assertEqual(colab_runner.TREASURY_HARD_RESERVE_FLOOR_CU, 3500.0)
        self.assertEqual(fleet_arbiter.PER_SLOT_RESERVE_FLOOR_CU, {"u1": 3500.0, "u2": 1000.0, "u3": 1000.0})
        self.assertEqual(fleet_arbiter.TRI_ULTRA_TOTAL_RESERVE_FLOOR_CU, 5500.0)

    def test_lane_ceilings_match_charter_and_sum_to_6200(self) -> None:
        self.assertEqual(KERNEL_AUTHORITY, 0)
        self.assertEqual(R6_TOTAL_CU_CAP, 6200.0)
        self.assertEqual(R6_MAX_CU_PER_SESSION, 25.0)
        self.assertEqual(R6_MAX_MINUTES_PER_SESSION, 90)
        self.assertEqual(R6_MAX_CU_PER_DAY, 900.0)
        self.assertEqual(R6_PILOT_MAX_CU, 10.0)
        self.assertEqual(R6_MAX_CONCURRENT_GPUS, 3)
        self.assertEqual(R6_MAX_GPUS_PER_ACCOUNT, 1)
        self.assertEqual(R6_ACCOUNT_PRIORITY, ("u1", "u2", "u3"))
        self.assertEqual(
            R6_LANE_CEILINGS_CU,
            {
                "GPU-1": 1800.0,
                "GPU-2": 1200.0,
                "GPU-3": 800.0,
                "GPU-4": 600.0,
                "GPU-5": 500.0,
                "GPU-6": 500.0,
                "GPU-7": 200.0,
                "GPU-8": 50.0,
                "reserve": 550.0,
            },
        )
        self.assertEqual(sum(R6_LANE_CEILINGS_CU.values()), R6_TOTAL_CU_CAP)
        self.assertEqual(
            R6_LANE_PRIORITY_ORDER,
            ("GPU-4", "GPU-2", "GPU-1", "GPU-3", "GPU-5", "GPU-6", "GPU-7", "GPU-8"),
        )


class TestR6BudgetCapsBothSides(unittest.TestCase):
    def test_positive_exact_boundaries_all_caps_pass(self) -> None:
        # 1. Exact 25.0 CU/session, 90 min/session, 900.0 CU/day, 5500.0 total reserve, 3500.0 U1 floor
        day_ledger = R6SpendLedger(
            receipts=[
                _go_pilot_receipt("GPU-1", units=5.0, utc_date="2026-12-29"),
                _make_receipt(job_id="d1", lane="GPU-1", units=875.0, utc_date=TEST_DAY),
            ]
        )
        job_25_90 = R6JobSpec(
            job_id="exact-25-90-day",
            lane="GPU-1",
            title="Exact boundary check",
            precision=PRECISION_FP64,
            estimated_cu_per_session=25.0,
            ttl_minutes=90,
            commit="bc1e31c",
        )
        v1 = evaluate_r6_preflight(
            job=job_25_90,
            slots=_healthy_slots(u1=3525.0, u2=1000.0, u3=1000.0),
            ledger=day_ledger,
            utc_date=TEST_DAY,
            allow_test_ledger=True,
        )
        self.assertTrue(v1.ok, v1.violations)
        self.assertEqual(v1.chosen_slot, "u1")
        self.assertEqual(v1.compute_pool, "U1")
        self.assertEqual(v1.projected_day_cu, 900.0)
        self.assertEqual(v1.effective_ttl_minutes, 90)
        self.assertTrue(v1.reserves_preserved)

        # 2. Exact 6,200.0 CU total boundary (across previous days so daily < 900)
        total_ledger = R6SpendLedger(
            receipts=[
                _go_pilot_receipt("GPU-1", units=5.0, utc_date="2026-12-20"),
                _make_receipt(job_id="t1", lane="GPU-2", units=1200.0, utc_date="2026-12-21"),
                _make_receipt(job_id="t2", lane="GPU-3", units=800.0, utc_date="2026-12-22"),
                _make_receipt(job_id="t3", lane="GPU-4", units=600.0, utc_date="2026-12-23"),
                _make_receipt(job_id="t4", lane="GPU-5", units=500.0, utc_date="2026-12-24"),
                _make_receipt(job_id="t5", lane="GPU-6", units=500.0, utc_date="2026-12-25"),
                _make_receipt(job_id="t6", lane="GPU-7", units=200.0, utc_date="2026-12-26"),
                _make_receipt(job_id="t7", lane="GPU-8", units=50.0, utc_date="2026-12-27"),
                _make_receipt(job_id="t8", lane="reserve", units=550.0, utc_date="2026-12-28", reserve_draw=True, reserve_reason="Lost session repeats"),
                _make_receipt(job_id="t9", lane="GPU-1", units=1770.0, utc_date="2026-12-29"),
            ]
        )
        v2 = evaluate_r6_preflight(
            job=job_25_90,
            slots=_healthy_slots(),
            ledger=total_ledger,
            utc_date=TEST_DAY,
            allow_test_ledger=True,
        )
        self.assertTrue(v2.ok, v2.violations)
        self.assertEqual(v2.projected_total_cu, 6200.0)
        self.assertEqual(v2.projected_lane_cu, 1800.0)

        # 3. Exact GPU-8 50.0 CU lane ceiling boundary
        g8_ledger = R6SpendLedger(
            receipts=[
                _go_pilot_receipt("GPU-8", units=5.0, utc_date="2026-12-29"),
                _make_receipt(job_id="g8-prev", lane="GPU-8", units=20.0, utc_date="2026-12-29"),
            ]
        )
        v3 = evaluate_r6_preflight(
            job=R6JobSpec(
                job_id="g8-exact-50",
                lane="GPU-8",
                title="Exact GPU-8 ceiling",
                precision=PRECISION_FP64,
                estimated_cu_per_session=25.0,
                ttl_minutes=90,
                commit="bc1e31c",
            ),
            slots=_healthy_slots(),
            ledger=g8_ledger,
            utc_date=TEST_DAY,
            allow_test_ledger=True,
        )
        self.assertTrue(v3.ok, v3.violations)
        self.assertEqual(v3.projected_lane_cu, 50.0)

    def test_negative_total_cap_6200_exceeded_blocked(self) -> None:
        ledger2 = R6SpendLedger(
            receipts=[
                _go_pilot_receipt("GPU-1", units=5.0, utc_date="2026-12-20"),
                _make_receipt(job_id="t1", lane="GPU-2", units=1200.0, utc_date="2026-12-21"),
                _make_receipt(job_id="t2", lane="GPU-3", units=800.0, utc_date="2026-12-22"),
                _make_receipt(job_id="t3", lane="GPU-4", units=600.0, utc_date="2026-12-23"),
                _make_receipt(job_id="t4", lane="GPU-5", units=500.0, utc_date="2026-12-24"),
                _make_receipt(job_id="t5", lane="GPU-6", units=500.0, utc_date="2026-12-25"),
                _make_receipt(job_id="t6", lane="GPU-7", units=200.0, utc_date="2026-12-26"),
                _make_receipt(job_id="t7", lane="GPU-8", units=50.0, utc_date="2026-12-27"),
                _make_receipt(job_id="t8", lane="reserve", units=560.0, utc_date="2026-12-28", reserve_draw=True, reserve_reason="Repeats"),
                _make_receipt(job_id="t9", lane="GPU-1", units=1765.0, utc_date="2026-12-29"),
            ]
        )
        self.assertEqual(ledger2.total_cu_spent(), 6180.0)
        self.assertEqual(ledger2.lane_cu_spent("GPU-1"), 1770.0)
        verdict = evaluate_r6_preflight(
            job=R6JobSpec(
                job_id="over-6200",
                lane="GPU-1",
                title="Exceeds 6200 total",
                precision=PRECISION_FP64,
                estimated_cu_per_session=20.01,
                ttl_minutes=60,
                commit="bc1e31c",
            ),
            slots=_healthy_slots(),
            ledger=ledger2,
            utc_date=TEST_DAY,
            allow_test_ledger=True,
        )
        self.assertFalse(verdict.ok)
        self.assertTrue(any("r6_total_cu_cap_exceeded" in v for v in verdict.violations), verdict.violations)
        self.assertEqual(len(verdict.violations), 1)

    def test_negative_session_cu_cap_25_exceeded_blocked(self) -> None:
        ledger = R6SpendLedger(receipts=[_go_pilot_receipt("GPU-1", units=5.0)])
        verdict = evaluate_r6_preflight(
            job=R6JobSpec(
                job_id="over-25-cu",
                lane="GPU-1",
                title="Exceeds 25 CU/session",
                precision=PRECISION_FP64,
                estimated_cu_per_session=25.01,
                ttl_minutes=60,
                commit="bc1e31c",
            ),
            slots=_healthy_slots(),
            ledger=ledger,
            utc_date=TEST_DAY,
            allow_test_ledger=True,
        )
        self.assertFalse(verdict.ok)
        self.assertTrue(any("session_cu_cap_exceeded" in v for v in verdict.violations), verdict.violations)
        self.assertEqual(len(verdict.violations), 1)

    def test_negative_session_minutes_cap_90_exceeded_blocked(self) -> None:
        ledger = R6SpendLedger(receipts=[_go_pilot_receipt("GPU-1", units=5.0)])
        verdict = evaluate_r6_preflight(
            job=R6JobSpec(
                job_id="over-90-min",
                lane="GPU-1",
                title="Exceeds 90 min/session",
                precision=PRECISION_FP64,
                estimated_cu_per_session=20.0,
                ttl_minutes=91,
                commit="bc1e31c",
            ),
            slots=_healthy_slots(),
            ledger=ledger,
            utc_date=TEST_DAY,
            allow_test_ledger=True,
        )
        self.assertFalse(verdict.ok)
        self.assertTrue(any("session_minutes_cap_exceeded" in v for v in verdict.violations), verdict.violations)
        self.assertEqual(len(verdict.violations), 1)

        for bad_ttl in (0, -5, True):
            v_bad = evaluate_r6_preflight(
                job=R6JobSpec(
                    job_id="bad-ttl",
                    lane="GPU-1",
                    title="Invalid ttl",
                    estimated_cu_per_session=10.0,
                    ttl_minutes=bad_ttl,  # type: ignore[arg-type]
                    commit="bc1e31c",
                ),
                slots=_healthy_slots(),
                ledger=ledger,
                utc_date=TEST_DAY,
                allow_test_ledger=True,
            )
            self.assertFalse(v_bad.ok)

    def test_negative_daily_cap_900_exceeded_blocked(self) -> None:
        ledger = R6SpendLedger(
            receipts=[
                _go_pilot_receipt("GPU-1", units=5.0, utc_date="2026-12-29"),
                _make_receipt(job_id="day-bulk", lane="GPU-1", units=880.0, utc_date=TEST_DAY),
            ]
        )
        job = R6JobSpec(
            job_id="over-900-day",
            lane="GPU-1",
            title="Exceeds 900/day",
            precision=PRECISION_FP64,
            estimated_cu_per_session=20.01,
            ttl_minutes=60,
            commit="bc1e31c",
        )
        v_blocked = evaluate_r6_preflight(
            job=job,
            slots=_healthy_slots(),
            ledger=ledger,
            utc_date=TEST_DAY,
            allow_test_ledger=True,
        )
        self.assertFalse(v_blocked.ok)
        self.assertTrue(any("r6_daily_cu_cap_exceeded" in v for v in v_blocked.violations), v_blocked.violations)
        self.assertEqual(len(v_blocked.violations), 1)

        v_next = evaluate_r6_preflight(
            job=job,
            slots=_healthy_slots(),
            ledger=ledger,
            utc_date=TEST_NEXT_DAY,
            allow_test_ledger=True,
        )
        self.assertTrue(v_next.ok, v_next.violations)

    def test_negative_lane_ceiling_exceeded_blocked_and_reserve_reallocation(self) -> None:
        ledger = R6SpendLedger(
            receipts=[
                _go_pilot_receipt("GPU-8", units=5.0, utc_date="2026-12-29"),
                _make_receipt(job_id="g8-run", lane="GPU-8", units=35.0, utc_date="2026-12-29"),
            ]
        )
        # GPU-8 ceiling is 50.0; 40.0 + 10.01 = 50.01 > 50.0 blocked without reserve draw
        job_default = R6JobSpec(
            job_id="g8-over-50",
            lane="GPU-8",
            title="Over GPU-8 ceiling",
            precision=PRECISION_FP64,
            estimated_cu_per_session=10.01,
            ttl_minutes=45,
            commit="bc1e31c",
            allow_reserve_draw=False,
        )
        v_blocked = evaluate_r6_preflight(
            job=job_default,
            slots=_healthy_slots(),
            ledger=ledger,
            utc_date=TEST_DAY,
            allow_test_ledger=True,
        )
        self.assertFalse(v_blocked.ok)
        self.assertTrue(any("r6_lane_ceiling_exceeded" in v for v in v_blocked.violations), v_blocked.violations)
        self.assertEqual(len(v_blocked.violations), 1)

        # SHOULD FIX 7: reserve draw requires explicit written reserve_reason and NEVER reallocates stopped lanes
        job_reserve_no_reason = dataclasses.replace(job_default, allow_reserve_draw=True, reserve_reason="")
        v_no_reason = evaluate_r6_preflight(
            job=job_reserve_no_reason,
            slots=_healthy_slots(),
            ledger=ledger,
            utc_date=TEST_DAY,
            allow_test_ledger=True,
        )
        self.assertFalse(v_no_reason.ok)
        self.assertIn("reserve_draw_reason_required", v_no_reason.violations)
        self.assertEqual(v_no_reason.effective_lane_ceiling_cu, 50.0)

        job_reserve_ok = dataclasses.replace(
            job_default,
            allow_reserve_draw=True,
            reserve_reason="Retry after transient Colab preemption",
        )
        v_ok = evaluate_r6_preflight(
            job=job_reserve_ok,
            slots=_healthy_slots(),
            ledger=ledger,
            utc_date=TEST_DAY,
            allow_test_ledger=True,
        )
        self.assertTrue(v_ok.ok, v_ok.violations)
        self.assertEqual(v_ok.effective_lane_ceiling_cu, 600.0)

        # Stopped lane reallocation is strictly forbidden (GPU-1's 1,800 CU stays unused!)
        v_stopped = evaluate_r6_preflight(
            job=job_reserve_ok,
            slots=_healthy_slots(),
            ledger=ledger,
            utc_date=TEST_DAY,
            stopped_lanes=("GPU-1",),
            allow_test_ledger=True,
        )
        self.assertFalse(v_stopped.ok)
        self.assertIn("stopped_lane_reallocation_forbidden", v_stopped.violations)
        self.assertEqual(v_stopped.effective_lane_ceiling_cu, 600.0)


class TestR6ReservesPriorityAndConcurrency(unittest.TestCase):
    def test_positive_single_viable_slot_selected(self) -> None:
        slots = _healthy_slots(u1=5000.0, u2=2000.0, u3=2000.0)
        chosen, viols = select_r6_account_slot(
            slots=slots, planned_cu=20.0, busy_slots=("u1", "u3")
        )
        self.assertEqual(chosen, "u2")
        self.assertEqual(viols, [])

    def test_negative_u1_first_priority_order_enforced(self) -> None:
        slots = _healthy_slots(u1=3600.0, u2=3000.0, u3=3500.0)
        c1, v1 = select_r6_account_slot(slots=slots, planned_cu=25.0)
        self.assertEqual((c1, v1), ("u1", []))

        c2, v2 = select_r6_account_slot(slots=slots, planned_cu=25.0, busy_slots=("u1",))
        self.assertEqual((c2, v2), ("u2", []))

        c3, v3 = select_r6_account_slot(slots=slots, planned_cu=25.0, busy_slots=("u1", "u2"))
        self.assertEqual((c3, v3), ("u3", []))

    def test_negative_total_reserve_5500_breach_blocked(self) -> None:
        slots = _healthy_slots(u1=3525.0, u2=1000.0, u3=990.0)
        chosen, viols = select_r6_account_slot(slots=slots, planned_cu=25.0)
        self.assertIsNone(chosen)
        self.assertTrue(any("total_reserve_floor_breached" in v for v in viols), viols)

        unknown_slots = (
            SlotPoolState(slot="u1", authenticated=False, balance_cu=9000.0),
            SlotPoolState(slot="u2", authenticated=False, balance_cu=9000.0),
            SlotPoolState(slot="u3", authenticated=False, balance_cu=9000.0),
        )
        c_unk, v_unk = select_r6_account_slot(slots=unknown_slots, planned_cu=10.0)
        self.assertIsNone(c_unk)
        self.assertTrue(any("no_authenticated_slot_balances" in v for v in v_unk), v_unk)

    def test_negative_per_slot_reserve_3500_1000_1000_breach_blocked(self) -> None:
        slots = _healthy_slots(u1=3510.0, u2=2500.0, u3=2500.0)
        chosen_only_u1, viols_u1 = select_r6_account_slot(
            slots=slots, planned_cu=25.0, excluded_slots=("u2", "u3")
        )
        self.assertIsNone(chosen_only_u1)
        self.assertTrue(any("slot_reserve_floor_breached" in v for v in viols_u1), viols_u1)

        chosen_auto, viols_auto = select_r6_account_slot(slots=slots, planned_cu=25.0)
        self.assertEqual((chosen_auto, viols_auto), ("u2", []))

        slots_u2_low = _healthy_slots(u1=4000.0, u2=1010.0, u3=1010.0)
        c_u2, v_u2 = select_r6_account_slot(
            slots=slots_u2_low, planned_cu=20.0, busy_slots=("u1",)
        )
        self.assertIsNone(c_u2)
        self.assertTrue(any("u2:slot_reserve_floor_breached" in v for v in v_u2), v_u2)
        self.assertTrue(any("u3:slot_reserve_floor_breached" in v for v in v_u2), v_u2)

    def test_negative_max_three_concurrent_gpus_and_one_per_account(self) -> None:
        slots = _healthy_slots()
        chosen, viols = select_r6_account_slot(
            slots=slots, planned_cu=10.0, busy_slots=("u1", "u2", "u3")
        )
        self.assertIsNone(chosen)
        self.assertTrue(any("max_concurrent_gpus_reached" in v for v in viols), viols)

        chosen2, viols2 = select_r6_account_slot(
            slots=slots, planned_cu=10.0, busy_slots=("u1",), excluded_slots=("u2", "u3")
        )
        self.assertIsNone(chosen2)
        self.assertTrue(any("u1:busy_max_1_gpu_per_account" in v for v in viols2), viols2)


class TestR6PrecisionAndPilotGates(unittest.TestCase):
    def test_positive_fp64_h100_a100_and_fp32_full_chain_allowed(self) -> None:
        self.assertEqual(resolve_candidate_skus(PRECISION_FP64), R6_FP64_GPU_CHAIN)
        self.assertEqual(resolve_candidate_skus(PRECISION_FP64), ("h100", "a100"))
        self.assertEqual(resolve_candidate_skus(PRECISION_FP64, ("a100", "h100")), ("a100", "h100"))
        self.assertEqual(resolve_candidate_skus(PRECISION_FP32), R6_FP32_GPU_CHAIN)
        self.assertEqual(resolve_candidate_skus(PRECISION_FP32), ("h100", "a100", "g4", "l4"))
        self.assertEqual(resolve_candidate_skus(PRECISION_FP32, ("g4", "l4")), ("g4", "l4"))

    def test_negative_fp64_rejects_g4_l4_t4_tpu(self) -> None:
        for bad_sku in ("g4", "l4", "t4", "tpu-v6e", "cpu-highram", "b200"):
            with self.subTest(fp64_sku=bad_sku):
                with self.assertRaises(R6PrecisionLockError):
                    resolve_candidate_skus(PRECISION_FP64, (bad_sku,))
        with self.assertRaises(R6PrecisionLockError):
            resolve_candidate_skus(PRECISION_FP64, ("h100", "g4"))
        with self.assertRaises(R6PrecisionLockError):
            resolve_candidate_skus(PRECISION_FP64, ("a100", "l4"))

        for bad_fp32 in ("t4", "tpu-v6e", "cpu-highram"):
            with self.assertRaises(R6PrecisionLockError):
                resolve_candidate_skus(PRECISION_FP32, (bad_fp32,))

        job = R6JobSpec(job_id="w1", lane="GPU-4", title="fp64", precision=PRECISION_FP64, commit="bc1e31c")
        with self.assertRaises(R6PrecisionLockError):
            build_r6_remote_wrapper_script(
                job=job,
                worker_source="print(1)",
                allocated_sku="g4",
                session_index=0,
                ttl_seconds=600,
                compute_pool="U1",
            )

    def test_positive_registered_pilot_passes_and_go_unlocks_long_run(self) -> None:
        empty_ledger = R6SpendLedger()
        pilot_job = R6JobSpec(
            job_id="gpu4-pilot",
            lane="GPU-4",
            title="Layered order (5,10,5) pilot",
            precision=PRECISION_FP64,
            estimated_cu_per_session=10.0,
            ttl_minutes=40,
            is_pilot=True,
            commit="bc1e31c",
            pilot_registration=_pilot_reg("GPU-4"),
        )
        v_pilot = evaluate_r6_preflight(
            job=pilot_job,
            slots=_healthy_slots(),
            ledger=empty_ledger,
            utc_date=TEST_DAY,
            allow_test_ledger=True,
        )
        self.assertTrue(v_pilot.ok, v_pilot.violations)

        go_ledger = R6SpendLedger(receipts=[_go_pilot_receipt("GPU-4", units=10.0)])
        long_job = R6JobSpec(
            job_id="gpu4-long",
            lane="GPU-4",
            title="Layered order (6,12,6) full run",
            precision=PRECISION_FP64,
            estimated_cu_per_session=25.0,
            ttl_minutes=90,
            is_pilot=False,
            commit="bc1e31c",
        )
        v_long = evaluate_r6_preflight(
            job=long_job,
            slots=_healthy_slots(),
            ledger=go_ledger,
            utc_date=TEST_DAY,
            allow_test_ledger=True,
        )
        self.assertTrue(v_long.ok, v_long.violations)
        self.assertTrue(v_long.pilot_verified)

    def test_negative_long_run_blocked_without_go_pilot(self) -> None:
        long_job = R6JobSpec(
            job_id="gpu5-long-no-pilot",
            lane="GPU-5",
            title="Long run without pilot",
            precision=PRECISION_FP64,
            estimated_cu_per_session=15.0,
            ttl_minutes=60,
            is_pilot=False,
            commit="bc1e31c",
        )
        v_none = evaluate_r6_preflight(
            job=long_job,
            slots=_healthy_slots(),
            ledger=R6SpendLedger(),
            utc_date=TEST_DAY,
            allow_test_ledger=True,
        )
        self.assertFalse(v_none.ok)
        self.assertTrue(any("pilot_go_receipt_required" in v for v in v_none.violations), v_none.violations)
        self.assertEqual(len(v_none.violations), 1)

        reg5 = _pilot_reg("GPU-5")
        stop_ledger = R6SpendLedger(
            receipts=[
                _make_receipt(
                    job_id="p5",
                    lane="GPU-5",
                    is_pilot=True,
                    units=6.0,
                    verdict="STOP",
                    pilot_question=reg5.question,
                    pilot_go_criterion=reg5.go_criterion,
                    pilot_stop_criterion=reg5.stop_criterion,
                    pilot_metric_name=reg5.metric_name,
                    pilot_comparison_op=reg5.comparison_op,
                    pilot_threshold=reg5.threshold,
                    pilot_observed_value=0.2,
                    result={"exact_match_rate": 0.2},
                )
            ]
        )
        v_stop = evaluate_r6_preflight(
            job=long_job,
            slots=_healthy_slots(),
            ledger=stop_ledger,
            utc_date=TEST_DAY,
            allow_test_ledger=True,
        )
        self.assertFalse(v_stop.ok)
        self.assertTrue(any("pilot_go_receipt_required" in v for v in v_stop.violations), v_stop.violations)

        other_lane_ledger = R6SpendLedger(receipts=[_go_pilot_receipt("GPU-4", units=5.0)])
        v_other = evaluate_r6_preflight(
            job=long_job,
            slots=_healthy_slots(),
            ledger=other_lane_ledger,
            utc_date=TEST_DAY,
            allow_test_ledger=True,
        )
        self.assertFalse(v_other.ok)
        self.assertTrue(any("pilot_go_receipt_required" in v for v in v_other.violations), v_other.violations)

    def test_negative_pilot_over_10_cu_or_unregistered_blocked(self) -> None:
        go_ledger = R6SpendLedger(receipts=[_go_pilot_receipt("GPU-4", units=6.0)])
        second_pilot_over = R6JobSpec(
            job_id="gpu4-pilot-2",
            lane="GPU-4",
            title="Second pilot pushing over 10 CU",
            precision=PRECISION_FP64,
            estimated_cu_per_session=4.01,
            ttl_minutes=20,
            is_pilot=True,
            commit="bc1e31c",
            pilot_registration=_pilot_reg("GPU-4"),
        )
        v_over = evaluate_r6_preflight(
            job=second_pilot_over,
            slots=_healthy_slots(),
            ledger=go_ledger,
            utc_date=TEST_DAY,
            allow_test_ledger=True,
        )
        self.assertFalse(v_over.ok)
        self.assertTrue(any("pilot_cu_cap_exceeded" in v for v in v_over.violations), v_over.violations)
        self.assertEqual(len(v_over.violations), 1)

        big_pilot = R6JobSpec(
            job_id="gpu4-pilot-big",
            lane="GPU-4",
            title="Oversized pilot",
            precision=PRECISION_FP64,
            estimated_cu_per_session=10.01,
            ttl_minutes=45,
            is_pilot=True,
            commit="bc1e31c",
            pilot_registration=_pilot_reg("GPU-4"),
        )
        v_big = evaluate_r6_preflight(
            job=big_pilot,
            slots=_healthy_slots(),
            ledger=R6SpendLedger(),
            utc_date=TEST_DAY,
            allow_test_ledger=True,
        )
        self.assertFalse(v_big.ok)
        self.assertTrue(any("pilot_cu_cap_exceeded" in v for v in v_big.violations), v_big.violations)

        unreg_pilot = R6JobSpec(
            job_id="gpu4-pilot-unreg",
            lane="GPU-4",
            title="Missing registration",
            precision=PRECISION_FP64,
            estimated_cu_per_session=5.0,
            ttl_minutes=20,
            is_pilot=True,
            commit="bc1e31c",
            pilot_registration=None,
        )
        v_unreg = evaluate_r6_preflight(
            job=unreg_pilot,
            slots=_healthy_slots(),
            ledger=R6SpendLedger(),
            utc_date=TEST_DAY,
            allow_test_ledger=True,
        )
        self.assertFalse(v_unreg.ok)
        self.assertTrue(any("pilot_registration_missing" in v for v in v_unreg.violations), v_unreg.violations)


class TestR6TelemetryReceiptsCheckpointsAndForeignSafety(unittest.TestCase):
    def test_positive_single_telemetry_stream_and_receipt_validation(self) -> None:
        guard = SingleTelemetryStreamGuard()
        spec = build_telemetry_spec(
            slot="u1", lane="GPU-4", job_id="job-pos", sku="h100", room="lab", stream_enabled=True
        )
        self.assertEqual(spec.compute_pool, "U1")
        self.assertEqual(spec.stream_count, 1)
        guard.acquire(("job-pos", 0), spec)
        self.assertEqual(guard.opened_count(("job-pos", 0)), 1)

        rec = _make_receipt(job_id="job-pos", lane="GPU-4", compute_pool="U1", units=12.5, minutes=50.0)
        assert_valid_r6_receipt(rec)
        doc = rec.to_dict()
        for key in (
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
        ):
            self.assertIn(key, doc)

        with tempfile.TemporaryDirectory() as td:
            cp_path = Path(td) / "cp.json"
            saved = save_checkpoint_state(
                cp_path,
                R6CheckpointState(
                    job_id="job-pos",
                    lane="GPU-4",
                    status="CHECKPOINTED",
                    sessions_completed=1,
                    max_sessions=3,
                    checkpoint_payload={"iter": 100, "mod_primes": [2147483647]},
                ),
            )
            loaded = load_checkpoint_state(cp_path)
            self.assertEqual(loaded.checkpoint_sha256, saved.checkpoint_sha256)
            self.assertEqual(loaded.checkpoint_payload, {"iter": 100, "mod_primes": [2147483647]})

    def test_negative_duplicate_telemetry_stream_rejected(self) -> None:
        guard = SingleTelemetryStreamGuard()
        spec = build_telemetry_spec(
            slot="u2", lane="GPU-2", job_id="job-dup", sku="a100", room="control", stream_enabled=True
        )
        guard.acquire(("job-dup", 0), spec)
        with self.assertRaises(R6TelemetryViolationError):
            guard.acquire(("job-dup", 0), spec)

    def test_negative_invalid_telemetry_pool_label_and_pii_rejected(self) -> None:
        bad_email = "researcher" + "@gmail.com"
        for bad_slot in ("u4", "primary", bad_email, ""):
            with self.subTest(bad_slot=bad_slot):
                with self.assertRaises(R6TelemetryViolationError):
                    build_telemetry_spec(
                        slot=bad_slot, lane="GPU-4", job_id="job-x", sku="h100", room="lab"
                    )
        with self.assertRaises(R6TelemetryViolationError):
            build_telemetry_spec(slot="u1", lane="GPU-4", job_id="job-x", sku="h100", room="invalid-room")

    def test_negative_receipt_rejects_pii_balances_missing_fields_and_proved_claim(self) -> None:
        base = _make_receipt(job_id="rec-bad", lane="GPU-4").to_dict()
        bad_pii_email = {**base, "result": {"note": "contact " + "alice" + "@gmail.com"}}
        self.assertTrue(any("receipt_pii_detected" in e for e in validate_r6_receipt(bad_pii_email)))
        bad_pii_path = {**base, "result": {"path": "/home/" + "alice/secret"}}
        self.assertTrue(any("receipt_pii_detected" in e for e in validate_r6_receipt(bad_pii_path)))

        bad_bal = {**base, "result": {"balance_cu": 9999.0}}
        self.assertTrue(any("forbidden_key" in e for e in validate_r6_receipt(bad_bal)))

        bad_proved = {**base, "epistemic_label": "proved"}
        self.assertTrue(any("invalid_epistemic_label" in e for e in validate_r6_receipt(bad_proved)))
        bad_ka = {**base, "kernel_authority": 1}
        self.assertTrue(any("nonzero_kernel_authority" in e for e in validate_r6_receipt(bad_ka)))

        bad_streams = {**base, "telemetry_streams_opened": 2}
        self.assertTrue(any("invalid_telemetry_stream_count" in e for e in validate_r6_receipt(bad_streams)))

        bad_fp64 = {**base, "precision": PRECISION_FP64, "machine_type": "g4"}
        self.assertTrue(any("fp64_receipt_sku_violation" in e for e in validate_r6_receipt(bad_fp64)))

        missing_commit = dict(base)
        del missing_commit["commit"]
        with self.assertRaises(R6ReceiptValidationError):
            assert_valid_r6_receipt(missing_commit)

    def test_negative_tampered_checkpoint_sha256_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cp_path = Path(td) / "cp.json"
            save_checkpoint_state(
                cp_path,
                R6CheckpointState(
                    job_id="job-tamper",
                    lane="GPU-4",
                    status="CHECKPOINTED",
                    sessions_completed=1,
                    max_sessions=3,
                    checkpoint_payload={"step": 10},
                ),
            )
            doc = json.loads(cp_path.read_text(encoding="utf-8"))
            doc["checkpoint_payload"]["step"] = 999
            cp_path.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(R6CheckpointError):
                load_checkpoint_state(cp_path)

    def test_positive_owned_r6_session_may_be_stopped(self) -> None:
        sname = make_r6_session_name("GPU-4", "u1", "sum-6-12-6", 0)
        assert_safe_to_stop_r6_session(
            sname,
            owned_sessions=(sname,),
            pre_existing_sessions=("physproof", "exp-c1-other"),
        )

    def test_negative_foreign_and_preexisting_sessions_never_stopped(self) -> None:
        owned_name = make_r6_session_name("GPU-4", "u1", "mine", 0)
        other_r6_name = make_r6_session_name("GPU-5", "u1", "someone-else", 0)

        with self.assertRaises(R6ForeignSessionError):
            assert_safe_to_stop_r6_session(other_r6_name, owned_sessions=(owned_name,))

        with self.assertRaises(R6ForeignSessionError):
            assert_safe_to_stop_r6_session(
                owned_name, owned_sessions=(owned_name,), pre_existing_sessions=(owned_name,)
            )

        for foreign in ("physproof", "rung2-pi-audit", "exp-c1-bell", "pt-sim", "m-s-1", "?"):
            with self.subTest(foreign=foreign):
                with self.assertRaises(R6ForeignSessionError):
                    assert_safe_to_stop_r6_session(foreign, owned_sessions=(owned_name, foreign))


class TestR6AdversarialReviewFixesBothSides(unittest.TestCase):
    """Positive & negative controls for all 9 adversarial review findings (MUST FIX 1-6, SHOULD FIX 7-9)."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.cloud = FakeColab()
        self.cloud.balances = {"u1": 5500.0, "u2": 2500.0, "u3": 2500.0}

    # --- MUST FIX 1: Single canonical absolute ledger outside repos ---
    def test_fix1_positive_canonical_ledger_outside_repos_shared_across_folders(self) -> None:
        canon = (self.tmp / "canonical_cache" / "r6_spend_ledger.json").resolve()
        with mock.patch.object(r6_gpu_queue, "canonical_r6_ledger_path", return_value=canon):
            led = R6SpendLedger.open_canonical()
            led.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
            self.assertEqual(validate_r6_ledger_path(led.path, allow_test_ledger=False), [])

            # Two queues in two different state folders default to the SAME canonical ledger!
            q_a = R6GpuQueue(state_dir=self.tmp / "folder_a", runner=self.cloud.run, live_telemetry=False)
            q_b = R6GpuQueue(state_dir=self.tmp / "folder_b", runner=self.cloud.run, live_telemetry=False)
            self.assertEqual(q_a.ledger.path.resolve(), canon)
            self.assertEqual(q_b.ledger.path.resolve(), canon)

            job = R6JobSpec(
                job_id="canon-ok",
                lane="GPU-4",
                title="Canonical ledger test",
                estimated_cu_per_session=20.0,
                ttl_minutes=60,
                commit="bc1e31c",
            )
            v = evaluate_r6_preflight(
                job=job,
                slots=_healthy_slots(),
                ledger=q_b.ledger,
                utc_date=TEST_DAY,
                allow_test_ledger=False,
            )
            self.assertTrue(v.ok, v.violations)

    def test_fix1_negative_two_folders_relative_and_in_repo_ledgers_blocked(self) -> None:
        canon = (self.tmp / "canonical_cache" / "r6_spend_ledger.json").resolve()
        with mock.patch.object(r6_gpu_queue, "canonical_r6_ledger_path", return_value=canon):
            # Probe 1: folder A has 889.2 CU today; folder B tries to use a separate file -> BOTH blocked!
            led_a = R6SpendLedger(self.tmp / "a.json")
            led_a.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
            for i in range(36):
                led_a.append(_make_receipt(job_id=f"a-{i}", lane="GPU-2", units=24.7, utc_date=TEST_DAY))
            led_b = R6SpendLedger(self.tmp / "b.json")
            led_b.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))

            job = R6JobSpec(
                job_id="probe1",
                lane="GPU-4",
                title="Probe 1",
                estimated_cu_per_session=20.0,
                ttl_minutes=60,
                commit="bc1e31c",
            )
            vb = evaluate_r6_preflight(
                job=job, slots=_healthy_slots(), ledger=led_b, utc_date=TEST_DAY, allow_test_ledger=False
            )
            self.assertFalse(vb.ok)
            self.assertIn("r6_ledger_path_not_canonical", vb.violations)

            # Relative path, inside-git-repo (dir and worktree .git file), and in-memory ledger all fail closed!
            fake_repo = self.tmp / "fake_repo"
            (fake_repo / ".git").mkdir(parents=True)
            fake_wt = self.tmp / "fake_wt"
            fake_wt.mkdir(parents=True)
            (fake_wt / ".git").write_text("gitdir: ../fake_repo/.git\n", encoding="utf-8")

            self.assertIn(
                "r6_ledger_path_not_absolute",
                validate_r6_ledger_path(Path("out/r6_gpu_queue/ledger.json"), allow_test_ledger=False),
            )
            self.assertIn(
                "r6_ledger_path_inside_git_repo",
                validate_r6_ledger_path(fake_repo / "out" / "r6_spend_ledger.json", allow_test_ledger=False),
            )
            self.assertIn(
                "r6_ledger_path_inside_git_repo",
                validate_r6_ledger_path(fake_wt / "out" / "r6_spend_ledger.json", allow_test_ledger=False),
            )
            self.assertTrue(
                any("r6_ledger_path_missing" in e for e in validate_r6_ledger_path(None, allow_test_ledger=False))
            )

            # R6GpuQueue rejects non-canonical ledger unless allow_test_ledger=True
            with self.assertRaises(R6BudgetExceededError):
                R6GpuQueue(state_dir=self.tmp / "q_bad", ledger=led_b, runner=self.cloud.run, allow_test_ledger=False)

            # Real subprocess rentals NEVER accept allow_test_ledger=True
            with self.assertRaises(R6BudgetExceededError):
                R6GpuQueue(state_dir=self.tmp / "q_real", ledger=led_b, runner=None, allow_test_ledger=True)

            # And when both folder A and folder B share the canonical ledger, folder A's spend blocks folder B!
            q_a = R6GpuQueue(state_dir=self.tmp / "fa", runner=self.cloud.run, live_telemetry=False)
            q_a.ledger.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
            for i in range(36):
                q_a.ledger.append(_make_receipt(job_id=f"c-{i}", lane="GPU-2", units=24.7, utc_date=TEST_DAY))
            q_b = R6GpuQueue(state_dir=self.tmp / "fb", runner=self.cloud.run, live_telemetry=False)
            v_shared = evaluate_r6_preflight(
                job=job, slots=_healthy_slots(), ledger=q_b.ledger, utc_date=TEST_DAY, allow_test_ledger=False
            )
            self.assertFalse(v_shared.ok)
            self.assertTrue(any("r6_daily_cu_cap_exceeded" in v for v in v_shared.violations), v_shared.violations)

    # --- MUST FIX 2: Cross-process OS file lock + reload before preflight + durable pre-new reservation ---
    def test_fix2_positive_locked_multiprocess_append_and_reservation_settlement(self) -> None:
        ledger_path = self.tmp / "mp_ledger.json"
        base = R6SpendLedger(ledger_path)
        base.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))

        # Two separate OS processes concurrently appending 15 receipts each -> zero lost receipts!
        worker_code = "\n".join(
            [
                "import sys",
                "from pathlib import Path",
                "from campaigns.r6_gpu_queue import R6SpendLedger, R6JobReceipt, compute_canonical_sha256",
                "p = Path(sys.argv[1])",
                "tag = sys.argv[2]",
                "h = compute_canonical_sha256({'k': tag})",
                "led = R6SpendLedger(p)",
                "for i in range(15):",
                "    led.append(R6JobReceipt(",
                "        job_id=f'{tag}-{i}', session_index=0, utc_date='2026-12-31',",
                "        timestamp_utc='2026-12-31T00:00:00Z', lane='GPU-4', compute_pool='U1',",
                "        is_pilot=False, commit='bc1e31c', seed=i, input_hash=h, machine_type='h100',",
                "        precision='fp64', minutes=1.0, units=1.0, result={'i': i}, verdict='COMPLETED',",
                "        session_name=f'exp-r6-gpu-4-u1-{tag}-{i}-s0', teardown_confirmed=True",
                "    ))",
            ]
        )
        env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
        p1 = subprocess.Popen([sys.executable, "-c", worker_code, str(ledger_path), "p1"], env=env)
        p2 = subprocess.Popen([sys.executable, "-c", worker_code, str(ledger_path), "p2"], env=env)
        self.assertEqual(p1.wait(timeout=30), 0)
        self.assertEqual(p2.wait(timeout=30), 0)

        reloaded = R6SpendLedger(ledger_path)
        self.assertEqual(len(reloaded.receipts), 1 + 30)
        self.assertEqual(reloaded.total_cu_spent(), 35.0)
        self.assertEqual(reloaded.reservations, ())

    def test_fix2_negative_stale_process_reloads_and_sees_pre_new_durable_reservation(self) -> None:
        # Probe 2: Process 2 opened the ledger before Process 1 paid 889.2 CU today
        ledger_path = self.tmp / "shared.json"
        l1 = R6SpendLedger(ledger_path)
        l1.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
        l2 = R6SpendLedger(ledger_path)
        for i in range(36):
            l1.append(_make_receipt(job_id=f"p1-{i}", lane="GPU-2", units=24.7, utc_date=TEST_DAY))

        job = R6JobSpec(
            job_id="p2-job",
            lane="GPU-4",
            title="Stale process check",
            estimated_cu_per_session=20.0,
            ttl_minutes=60,
            commit="bc1e31c",
        )
        v2 = evaluate_r6_preflight(
            job=job, slots=_healthy_slots(), ledger=l2, utc_date=TEST_DAY, allow_test_ledger=True
        )
        self.assertFalse(v2.ok)
        self.assertEqual(l2.day_cu_spent(TEST_DAY), 889.2)
        self.assertTrue(any("r6_daily_cu_cap_exceeded" in v for v in v2.violations), v2.violations)

        # Deterministic OS fcntl.flock check: while parent holds ledger.locked(),
        # another OS process attempting non-blocking LOCK_EX MUST fail with BlockingIOError!
        lock_file = ledger_path.parent / (ledger_path.name + ".lock")
        probe_flock = "\n".join(
            [
                "import fcntl, os, sys",
                "fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o600)",
                "try:",
                "    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)",
                "    sys.exit(0)",
                "except BlockingIOError:",
                "    sys.exit(42)",
                "finally:",
                "    os.close(fd)",
            ]
        )
        with l1.locked():
            rc_flock = subprocess.run([sys.executable, "-c", probe_flock, str(lock_file)], check=False).returncode
        self.assertEqual(rc_flock, 42, "OS fcntl.flock MUST block concurrent processes")

        # Durable pre-`new` reservation on disk: visible to a second process BEFORE `new` finishes
        res_ledger_path = self.tmp / "res_ledger.json"
        l_run = R6SpendLedger(res_ledger_path)
        l_run.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
        l_run.append(_make_receipt(job_id="prior-day", lane="GPU-2", units=870.0, utc_date=TEST_DAY))

        seen_during_new: dict[str, object] = {}
        real_run = self.cloud.run

        def spy_new(cmd, **kwargs):
            words = [str(x) for x in cmd]
            if "new" in words:
                # Another process reads the ledger file right when `new` is called!
                other_proc_view = R6SpendLedger(res_ledger_path)
                seen_during_new["reserved_cu"] = other_proc_view.total_cu_reserved()
                seen_during_new["reserved_slots"] = set(other_proc_view.reserved_slots())
                other_verdict = evaluate_r6_preflight(
                    job=R6JobSpec(
                        job_id="p2-concurrent",
                        lane="GPU-4",
                        title="Concurrent over-900",
                        estimated_cu_per_session=15.0,
                        ttl_minutes=60,
                        commit="bc1e31c",
                    ),
                    slots=_healthy_slots(),
                    ledger=other_proc_view,
                    utc_date=TEST_DAY,
                    allow_test_ledger=True,
                )
                seen_during_new["other_ok"] = other_verdict.ok
                seen_during_new["other_violations"] = other_verdict.violations
            return real_run(cmd, **kwargs)

        self.cloud.on_exec = lambda s, a, i: (0, '__R6_RESULT_JSON__:{"verdict":"COMPLETED"}\n')
        self.cloud.on_transfer = lambda s, a: (1, "none")
        q = R6GpuQueue(
            state_dir=self.tmp / "q_res",
            ledger=l_run,
            runner=spy_new,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        q.run_job_session(job, slots=_healthy_slots(), utc_date=TEST_DAY)
        self.assertEqual(seen_during_new["reserved_cu"], 20.0)
        self.assertEqual(seen_during_new["reserved_slots"], {"u1"})
        self.assertFalse(seen_during_new["other_ok"])
        self.assertTrue(
            any("r6_daily_cu_cap_exceeded" in v for v in seen_during_new["other_violations"])
        )
        # After settlement, reservation is cleared cleanly
        self.assertEqual(R6SpendLedger(res_ledger_path).total_cu_reserved(), 0.0)

        # Crashed process leaves reservation persisted on disk, blocking subsequent runs until settled
        crash_ledger = R6SpendLedger(self.tmp / "crash_ledger.json")
        crash_ledger.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
        crash_ledger.append(_make_receipt(job_id="c-day", lane="GPU-2", units=870.0, utc_date=TEST_DAY))
        crash_ledger.add_reservation(
            R6Reservation(
                reservation_id="res-crashed",
                job_id="crashed-job",
                session_index=0,
                utc_date=TEST_DAY,
                created_utc="2026-12-31T00:00:00Z",
                lane="GPU-4",
                slot="u1",
                compute_pool="U1",
                reserved_cu=20.0,
                is_pilot=False,
                session_name="exp-r6-gpu-4-u1-crashed-s0",
                pid=99999,
            )
        )
        fresh_after_crash = R6SpendLedger(self.tmp / "crash_ledger.json")
        v_crash = evaluate_r6_preflight(
            job=R6JobSpec(
                job_id="after-crash",
                lane="GPU-4",
                title="After crash",
                estimated_cu_per_session=15.0,
                ttl_minutes=60,
                commit="bc1e31c",
            ),
            slots=_healthy_slots(),
            ledger=fresh_after_crash,
            utc_date=TEST_DAY,
            allow_test_ledger=True,
        )
        self.assertFalse(v_crash.ok)
        self.assertTrue(any("r6_daily_cu_cap_exceeded" in v for v in v_crash.violations), v_crash.violations)

    # --- MUST FIX 3: Never lose spending on receipt validation error ---
    def test_fix3_positive_clean_result_books_full_receipt_and_clears_reservation(self) -> None:
        clk = [0.0]

        def on_exec(slot, args, stdin):
            clk[0] += 600.0
            return 0, '__R6_RESULT_JSON__:{"verdict":"COMPLETED","sum":42}\n'

        self.cloud.on_exec = on_exec
        self.cloud.on_transfer = lambda s, a: (1, "none")
        led = R6SpendLedger(self.tmp / "f3_pos.json")
        led.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
        q = R6GpuQueue(
            state_dir=self.tmp / "q_f3_pos",
            ledger=led,
            runner=self.cloud.run,
            clock=lambda: clk[0],
            live_telemetry=False,
            allow_test_ledger=True,
        )
        rec = q.run_job_session(
            R6JobSpec(job_id="clean-1", lane="GPU-4", title="Clean", estimated_cu_per_session=20.0, ttl_minutes=80, commit="bc1e31c"),
            slots=_healthy_slots(),
            utc_date=TEST_DAY,
        )
        self.assertEqual(rec.verdict, "COMPLETED")
        self.assertEqual(rec.result, {"verdict": "COMPLETED", "sum": 42})
        self.assertAlmostEqual(rec.units, 14.5 / 6.0, places=5)
        self.assertEqual(q._inflight_total_cu, 0.0)

    def test_fix3_negative_pii_worker_result_still_books_full_hour_with_clean_minimal_receipt(self) -> None:
        # Probe 3: worker runs 1 hour on H100 and prints a local home path in result JSON
        clk = [0.0]

        def on_exec(slot, args, stdin):
            clk[0] += 3600.0
            local_log = "/home/" + "someone/run.log"
            return 0, f'__R6_RESULT_JSON__:{{"verdict":"COMPLETED","log":"{local_log}"}}\n'

        self.cloud.on_exec = on_exec
        self.cloud.on_transfer = lambda s, a: (1, "none")
        led_path = self.tmp / "f3_neg.json"
        led = R6SpendLedger(led_path)
        led.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
        before = led.total_cu_spent()

        q = R6GpuQueue(
            state_dir=self.tmp / "q_f3_neg",
            ledger=led,
            runner=self.cloud.run,
            clock=lambda: clk[0],
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(R6ReceiptValidationError):
            q.run_job_session(
                R6JobSpec(job_id="pii-1", lane="GPU-4", title="PII result", estimated_cu_per_session=20.0, ttl_minutes=80, commit="bc1e31c"),
                slots=_healthy_slots(),
                utc_date=TEST_DAY,
            )

        # Full 1-hour H100 burn (14.5 CU) MUST be booked on disk, machine stopped, inflight == 0, ZERO PII!
        self.assertAlmostEqual(led.total_cu_spent() - before, 14.5, places=3)
        self.assertEqual(self.cloud.running(), [])
        self.assertEqual(q._inflight_total_cu, 0.0)
        last = led.receipts[-1]
        self.assertEqual(last.verdict, "FAILED")
        self.assertTrue(last.result.get("receipt_validation_failed"))
        self.assertEqual(find_pii_or_local_paths(led_path.read_text(encoding="utf-8")), [])

    # --- MUST FIX 4: Full wall-clock timing, unconfirmed stop full reservation & balance-delta halt ---
    def test_fix4_positive_full_wallclock_before_new_to_after_stop_and_normal_balance_delta(self) -> None:
        # Probe 4: new=240s, exec=60s, stop=240s -> receipt MUST report 9.0 minutes!
        clk = [0.0]
        self.cloud.on_exec = lambda s, a, i: (0, '__R6_RESULT_JSON__:{"verdict":"COMPLETED"}\n')
        self.cloud.on_transfer = lambda s, a: (1, "none")
        real_run = self.cloud.run

        def slow(cmd, **kwargs):
            words = [str(x) for x in cmd]
            if "new" in words or "stop" in words:
                clk[0] += 240.0
            if "exec" in words:
                clk[0] += 60.0
                # Simulate realistic balance drop matching 9 min H100 (~2.175 CU)
                self.cloud.balances["u1"] = round(float(self.cloud.balances["u1"]) - 2.2, 4)
            return real_run(cmd, **kwargs)

        led = R6SpendLedger(self.tmp / "f4_pos.json")
        led.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
        q = R6GpuQueue(
            state_dir=self.tmp / "q_f4_pos",
            ledger=led,
            runner=slow,
            clock=lambda: clk[0],
            live_telemetry=False,
            allow_test_ledger=True,
        )
        rec = q.run_job_session(
            R6JobSpec(job_id="wall-9m", lane="GPU-4", title="9-min wallclock", estimated_cu_per_session=20.0, ttl_minutes=80, commit="bc1e31c"),
            slots=_healthy_slots(),
            utc_date=TEST_DAY,
        )
        self.assertEqual(rec.minutes, 9.0)
        self.assertAlmostEqual(rec.units, round((540.0 / 3600.0) * 14.5, 6), places=5)
        self.assertFalse(led.halted)

    def test_fix4_negative_unconfirmed_stop_books_full_reservation_and_balance_drop_halts_queue(self) -> None:
        # 4a: Unconfirmed stop MUST book FULL reservation (20.0 CU), even when exec took 60s!
        clk = [0.0]
        self.cloud.on_exec = lambda s, a, i: (0, '__R6_RESULT_JSON__:{"verdict":"COMPLETED"}\n')
        self.cloud.on_transfer = lambda s, a: (1, "none")
        self.cloud.stop_mode = "fail"
        led_unconf = R6SpendLedger(self.tmp / "f4_unconf.json")
        led_unconf.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
        before_u = led_unconf.total_cu_spent()

        q_unconf = R6GpuQueue(
            state_dir=self.tmp / "q_f4_unconf",
            ledger=led_unconf,
            runner=self.cloud.run,
            clock=lambda: clk[0],
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(MachineMayBeRunningError):
            q_unconf.run_job_session(
                R6JobSpec(job_id="unconf-1", lane="GPU-4", title="Unconfirmed stop", estimated_cu_per_session=20.0, ttl_minutes=80, commit="bc1e31c"),
                slots=_healthy_slots(),
                utc_date=TEST_DAY,
            )
        self.assertEqual(round(led_unconf.total_cu_spent() - before_u, 4), 20.0)
        self.assertEqual(led_unconf.receipts[-1].verdict, "ABORTED")
        self.assertFalse(led_unconf.receipts[-1].teardown_confirmed)

        # 4b: Large unbooked account balance drop MUST halt queue fail-closed with ZERO raw balances saved!
        cloud_drop = FakeColab()
        cloud_drop.balances = {"u1": 5500.0, "u2": 2500.0, "u3": 2500.0}
        cloud_drop.on_transfer = lambda s, a: (1, "none")

        def exec_huge_drop(slot, args, stdin):
            # 1 min clock, but account balance mysteriously drops by 35.0 CU!
            cloud_drop.balances[slot] = round(float(cloud_drop.balances[slot]) - 35.0, 4)
            return 0, '__R6_RESULT_JSON__:{"verdict":"COMPLETED"}\n'

        cloud_drop.on_exec = exec_huge_drop
        led_halt_path = self.tmp / "f4_halt.json"
        led_halt = R6SpendLedger(led_halt_path)
        led_halt.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
        q_halt = R6GpuQueue(
            state_dir=self.tmp / "q_f4_halt",
            ledger=led_halt,
            runner=cloud_drop.run,
            clock=lambda: 0.0,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(R6QueueHaltedError):
            q_halt.run_job_session(
                R6JobSpec(job_id="drop-1", lane="GPU-4", title="Balance leak", estimated_cu_per_session=20.0, ttl_minutes=80, commit="bc1e31c"),
                slots=_healthy_slots(),
                utc_date=TEST_DAY,
            )
        # Queue is now halted on disk and blocks any subsequent job across processes; zero raw balances on disk!
        reloaded = R6SpendLedger(led_halt_path)
        self.assertTrue(reloaded.halted)
        self.assertIn("balance_drop_exceeded_booked", reloaded.halt_reason)
        self.assertGreaterEqual(reloaded.receipts[-1].units, 35.0)
        raw_text = led_halt_path.read_text(encoding="utf-8")
        self.assertNotIn("5500", raw_text)
        self.assertNotIn("5465", raw_text)

        v_after_halt = evaluate_r6_preflight(
            job=R6JobSpec(job_id="after-halt", lane="GPU-4", title="After halt", estimated_cu_per_session=10.0, ttl_minutes=60, commit="bc1e31c"),
            slots=_healthy_slots(),
            ledger=reloaded,
            utc_date=TEST_DAY,
            allow_test_ledger=True,
        )
        self.assertFalse(v_after_halt.ok)
        self.assertTrue(any("r6_queue_halted" in v for v in v_after_halt.violations), v_after_halt.violations)

        # 4c: Timed-out `new` where stop confirms nothing running STILL books elapsed timeout wall-clock
        cloud_to = FakeColab()
        cloud_to.balances = {"u1": 5500.0, "u2": 2500.0, "u3": 2500.0}
        cloud_to.on_exec = lambda s, a, i: (0, '__R6_RESULT_JSON__:{"verdict":"COMPLETED"}\n')
        cloud_to.on_transfer = lambda s, a: (1, "none")
        to_clk = [0.0]
        to_real = cloud_to.run

        def timeout_u1_clean(cmd, **kwargs):
            words = [str(x) for x in cmd]
            if "new" in words and "--slot" in words and words[words.index("--slot") + 1] == "u1":
                to_clk[0] += 330.0
                raise subprocess.TimeoutExpired(cmd, 330)
            return to_real(cmd, **kwargs)

        led_to = R6SpendLedger(self.tmp / "f4_to.json")
        led_to.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
        q_to = R6GpuQueue(
            state_dir=self.tmp / "q_f4_to",
            ledger=led_to,
            runner=timeout_u1_clean,
            clock=lambda: to_clk[0],
            live_telemetry=False,
            allow_test_ledger=True,
        )
        rec_u2 = q_to.run_job_session(
            R6JobSpec(job_id="to-1", lane="GPU-4", title="Timeout U1 then U2", estimated_cu_per_session=20.0, ttl_minutes=80, commit="bc1e31c"),
            slots=_healthy_slots(),
            utc_date=TEST_DAY,
        )
        self.assertEqual(rec_u2.compute_pool, "U2")
        timeout_recs = [r for r in led_to.receipts if r.result.get("provision_timeout")]
        self.assertEqual(len(timeout_recs), 1)
        self.assertAlmostEqual(timeout_recs[0].minutes, 5.5, places=3)
        self.assertGreater(timeout_recs[0].units, 1.0)

    # --- MUST FIX 5: Treat any account with ANY running VM (named or unnamed) as busy ---
    def test_fix5_positive_free_u1_account_is_used_first(self) -> None:
        self.cloud.on_exec = lambda s, a, i: (0, '__R6_RESULT_JSON__:{"verdict":"COMPLETED"}\n')
        self.cloud.on_transfer = lambda s, a: (1, "none")
        led = R6SpendLedger(receipts=[_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30")])
        q = R6GpuQueue(
            state_dir=self.tmp / "q_f5_pos",
            ledger=led,
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        rec = q.run_job_session(
            R6JobSpec(job_id="free-u1", lane="GPU-4", title="Free U1", estimated_cu_per_session=15.0, ttl_minutes=60, commit="bc1e31c"),
            slots=_healthy_slots(),
            utc_date=TEST_DAY,
        )
        self.assertEqual(rec.compute_pool, "U1")
        self.assertEqual([s for s, _ in self.cloud.started()], ["u1"])

    def test_fix5_negative_account_with_named_or_unnamed_vm_treated_as_busy(self) -> None:
        # Probe 5a: Foreign named machine running on U1 -> MUST skip U1 and start on U2!
        c1 = FakeColab()
        c1.balances = {"u1": 5500.0, "u2": 2500.0, "u3": 2500.0}
        c1.named["u1"]["someone-elses"] = "m-s-99"
        c1.on_exec = lambda s, a, i: (0, '__R6_RESULT_JSON__:{"verdict":"COMPLETED"}\n')
        c1.on_transfer = lambda s, a: (1, "none")
        q1 = R6GpuQueue(
            state_dir=self.tmp / "q_f5_named",
            ledger=R6SpendLedger(receipts=[_go_pilot_receipt("GPU-4")]),
            runner=c1.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        r1 = q1.run_job_session(
            R6JobSpec(job_id="busy-named", lane="GPU-4", title="U1 busy named", estimated_cu_per_session=15.0, ttl_minutes=60, commit="bc1e31c"),
            slots=_healthy_slots(),
            utc_date=TEST_DAY,
        )
        self.assertEqual(r1.compute_pool, "U2")
        self.assertEqual([s for s, _ in c1.started()], ["u2"])
        self.assertEqual(c1.running(), ["u1:someone-elses"])

        # Probe 5b: Unnamed machine [?] running on U1 -> MUST skip U1 and start on U2!
        c2 = FakeColab()
        c2.balances = {"u1": 5500.0, "u2": 2500.0, "u3": 2500.0}
        c2.unnamed["u1"].add("m-s-unnamed-77")
        c2.on_exec = lambda s, a, i: (0, '__R6_RESULT_JSON__:{"verdict":"COMPLETED"}\n')
        c2.on_transfer = lambda s, a: (1, "none")
        q2 = R6GpuQueue(
            state_dir=self.tmp / "q_f5_unnamed",
            ledger=R6SpendLedger(receipts=[_go_pilot_receipt("GPU-4")]),
            runner=c2.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        r2 = q2.run_job_session(
            R6JobSpec(job_id="busy-unnamed", lane="GPU-4", title="U1 busy unnamed", estimated_cu_per_session=15.0, ttl_minutes=60, commit="bc1e31c"),
            slots=_healthy_slots(),
            utc_date=TEST_DAY,
        )
        self.assertEqual(r2.compute_pool, "U2")
        self.assertEqual([s for s, _ in c2.started()], ["u2"])
        self.assertEqual(c2.running(), ["u1:?m-s-unnamed-77"])

        # Probe 5c: All 3 accounts have running machines -> blocked with 0 starts!
        c3 = FakeColab()
        c3.named["u1"]["other-1"] = "m-s-1"
        c3.unnamed["u2"].add("m-s-2")
        c3.named["u3"]["other-3"] = "m-s-3"
        q3 = R6GpuQueue(
            state_dir=self.tmp / "q_f5_allbusy",
            ledger=R6SpendLedger(receipts=[_go_pilot_receipt("GPU-4")]),
            runner=c3.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(R6BudgetExceededError):
            q3.run_job_session(
                R6JobSpec(job_id="all-busy", lane="GPU-4", title="All busy", estimated_cu_per_session=15.0, ttl_minutes=60, commit="bc1e31c"),
                slots=_healthy_slots(),
                utc_date=TEST_DAY,
            )
        self.assertEqual(c3.started(), [])
        self.assertTrue(slot_has_any_running_machine(None))

    # --- MUST FIX 6: Quantitative Pilot Gate checked by the queue itself ---
    def test_fix6_positive_quantitative_pilot_metric_passes_and_opens_lane(self) -> None:
        # Test all 5 comparison operators directly
        for op, obs, thresh in ((">=", 1.0, 1.0), (">", 0.51, 0.5), ("<=", 0.05, 0.05), ("<", 0.04, 0.05), ("==", 42, 42)):
            reg = _pilot_reg("GPU-4", metric_name="score", comparison_op=op, threshold=thresh)
            passed, val, _ = evaluate_pilot_quantitative_gate(reg, {"score": obs})
            self.assertTrue(passed, f"op={op} obs={obs} thresh={thresh}")
            self.assertEqual(val, float(obs))

        # End-to-end: worker emits numeric metric (even without self-declared verdict="GO") -> queue sets GO!
        self.cloud.on_exec = lambda s, a, i: (0, '__R6_RESULT_JSON__:{"exact_match_rate":1.0}\n')
        self.cloud.on_transfer = lambda s, a: (1, "none")
        led = R6SpendLedger()
        q = R6GpuQueue(
            state_dir=self.tmp / "q_f6_pos",
            ledger=led,
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        rec = q.run_job_session(
            R6JobSpec(
                job_id="pilot-quant-ok",
                lane="GPU-4",
                title="Quantitative pilot pass",
                estimated_cu_per_session=8.0,
                ttl_minutes=30,
                is_pilot=True,
                commit="bc1e31c",
                pilot_registration=_pilot_reg("GPU-4", metric_name="exact_match_rate", comparison_op=">=", threshold=1.0),
            ),
            slots=_healthy_slots(),
            utc_date=TEST_DAY,
        )
        self.assertEqual(rec.verdict, "GO")
        self.assertEqual(rec.pilot_observed_value, 1.0)
        self.assertTrue(led.has_passing_pilot("GPU-4"))

    def test_fix6_negative_pilot_go_without_passing_metric_evaluates_to_stop(self) -> None:
        # Probe 8: Worker prints ONLY {"verdict": "GO"} with no metric -> MUST become STOP!
        c1 = FakeColab()
        c1.balances = {"u1": 5500.0, "u2": 2500.0, "u3": 2500.0}
        c1.on_exec = lambda s, a, i: (0, '__R6_RESULT_JSON__:{"verdict":"GO"}\n')
        c1.on_transfer = lambda s, a: (1, "none")
        q1 = R6GpuQueue(
            state_dir=self.tmp / "q_f6_nom",
            ledger=R6SpendLedger(),
            runner=c1.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        r1 = q1.run_job_session(
            R6JobSpec(
                job_id="pilot-no-num",
                lane="GPU-4",
                title="Worker prints GO without metric",
                estimated_cu_per_session=8.0,
                ttl_minutes=30,
                is_pilot=True,
                commit="bc1e31c",
                pilot_registration=_pilot_reg("GPU-4"),
            ),
            slots=_healthy_slots(),
            utc_date=TEST_DAY,
        )
        self.assertEqual(r1.verdict, "STOP")
        self.assertFalse(q1.ledger.has_passing_pilot("GPU-4"))

        # Worker prints {"verdict": "GO", "exact_match_rate": 0.9} (below 1.0 threshold) -> STOP!
        c2 = FakeColab()
        c2.balances = {"u1": 5500.0, "u2": 2500.0, "u3": 2500.0}
        c2.on_exec = lambda s, a, i: (0, '__R6_RESULT_JSON__:{"verdict":"GO","exact_match_rate":0.9}\n')
        c2.on_transfer = lambda s, a: (1, "none")
        q2 = R6GpuQueue(
            state_dir=self.tmp / "q_f6_low",
            ledger=R6SpendLedger(),
            runner=c2.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        r2 = q2.run_job_session(
            R6JobSpec(
                job_id="pilot-low",
                lane="GPU-4",
                title="Worker prints GO with failing metric",
                estimated_cu_per_session=8.0,
                ttl_minutes=30,
                is_pilot=True,
                commit="bc1e31c",
                pilot_registration=_pilot_reg("GPU-4"),
            ),
            slots=_healthy_slots(),
            utc_date=TEST_DAY,
        )
        self.assertEqual(r2.verdict, "STOP")
        self.assertFalse(q2.ledger.has_passing_pilot("GPU-4"))

        # Non-numeric / boolean metric value rejected
        reg = _pilot_reg("GPU-4")
        for bad_val in (True, False, "1.0", None, float("nan")):
            passed, _, _ = evaluate_pilot_quantitative_gate(reg, {"exact_match_rate": bad_val})
            self.assertFalse(passed)

        # PilotRegistration missing metric_name, invalid comparison_op, or None threshold rejected
        bad_reg = PilotRegistration(
            lane="GPU-4",
            question="Q",
            go_criterion="G",
            stop_criterion="S",
            metric_name="",
            comparison_op="!=",
            threshold=None,
        )
        errs = bad_reg.validate()
        self.assertIn("pilot_metric_name_required", errs)
        self.assertTrue(any("pilot_comparison_op_invalid" in e for e in errs))
        self.assertTrue(any("pilot_threshold_invalid" in e for e in errs))

        # Hand-crafted GO receipt without quantitative metric rejected by receipt validator
        forged_go = _make_receipt(
            job_id="forged-go",
            lane="GPU-4",
            is_pilot=True,
            units=5.0,
            verdict="GO",
            pilot_question="Q",
            pilot_go_criterion="G",
            pilot_stop_criterion="S",
            result={"verdict": "GO"},
        )
        self.assertTrue(any("pilot_go_quantitative_gate_failed" in e for e in validate_r6_receipt(forged_go)))

    # --- SHOULD FIX 7: Drop stopped-lane reallocation & require written reserve_reason ---
    def test_fix7_positive_reserve_draw_with_written_reason_recorded_in_receipt(self) -> None:
        self.cloud.on_exec = lambda s, a, i: (0, '__R6_RESULT_JSON__:{"verdict":"COMPLETED"}\n')
        self.cloud.on_transfer = lambda s, a: (1, "none")
        led = R6SpendLedger(
            receipts=[
                _go_pilot_receipt("GPU-8", units=5.0, utc_date="2026-12-29"),
                _make_receipt(job_id="g8-prior", lane="GPU-8", units=40.0, utc_date="2026-12-29"),
            ]
        )
        q = R6GpuQueue(
            state_dir=self.tmp / "q_f7_pos",
            ledger=led,
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        rec = q.run_job_session(
            R6JobSpec(
                job_id="g8-retry",
                lane="GPU-8",
                title="GPU-8 repeat from reserve",
                estimated_cu_per_session=15.0,
                ttl_minutes=60,
                commit="bc1e31c",
                allow_reserve_draw=True,
                reserve_reason="Repeat after lost calibration session",
            ),
            slots=_healthy_slots(),
            utc_date=TEST_DAY,
        )
        self.assertEqual(rec.verdict, "COMPLETED")
        self.assertTrue(rec.reserve_draw)
        self.assertEqual(rec.reserve_reason, "Repeat after lost calibration session")

    def test_fix7_negative_stopped_lane_reallocation_dropped_and_missing_reserve_reason_blocked(self) -> None:
        # Probe 6: GPU-1 (1,800 CU) stays strictly unused; never offered to GPU-2 or GPU-3!
        rs = [_go_pilot_receipt("GPU-2"), _go_pilot_receipt("GPU-3")]
        v_g2 = evaluate_r6_preflight(
            job=R6JobSpec(
                job_id="p6-g2",
                lane="GPU-2",
                title="Probe 6 GPU-2",
                estimated_cu_per_session=20.0,
                ttl_minutes=60,
                commit="bc1e31c",
                allow_reserve_draw=True,
                reserve_reason="",
            ),
            slots=_healthy_slots(),
            ledger=R6SpendLedger(receipts=rs),
            utc_date="2027-01-05",
            stopped_lanes=("GPU-1",),
            allow_test_ledger=True,
        )
        self.assertFalse(v_g2.ok)
        self.assertEqual(v_g2.effective_lane_ceiling_cu, 1200.0)
        self.assertIn("stopped_lane_reallocation_forbidden", v_g2.violations)
        self.assertIn("reserve_draw_reason_required", v_g2.violations)

        # Even with a valid reserve_reason, GPU-2 ceiling is at most 1200 + 550 = 1750 (NEVER 3550!),
        # and once 550 reserve is consumed, GPU-3 gets strictly 800.0!
        spent_g2_over = [
            _make_receipt(job_id=f"g2-{i}", lane="GPU-2", units=25.0, utc_date="2027-01-01")
            for i in range(70)
        ]  # 1,750 CU on GPU-2 -> 550 CU reserve fully exhausted
        v_g3 = evaluate_r6_preflight(
            job=R6JobSpec(
                job_id="p6-g3",
                lane="GPU-3",
                title="Probe 6 GPU-3",
                estimated_cu_per_session=20.0,
                ttl_minutes=60,
                commit="bc1e31c",
                allow_reserve_draw=True,
                reserve_reason="Retry after preemption",
            ),
            slots=_healthy_slots(),
            ledger=R6SpendLedger(receipts=rs + spent_g2_over),
            utc_date="2027-01-05",
            allow_test_ledger=True,
        )
        self.assertEqual(v_g3.effective_lane_ceiling_cu, 800.0)

        with self.assertRaises(R6BudgetExceededError):
            R6GpuQueue(
                state_dir=self.tmp / "q_f7_stopped",
                ledger=R6SpendLedger(),
                runner=self.cloud.run,
                stopped_lanes=("GPU-1",),
                allow_test_ledger=True,
            )

        bad_rec = _make_receipt(job_id="no-reason", lane="GPU-4", reserve_draw=True, reserve_reason="")
        self.assertIn("reserve_draw_reason_required", validate_r6_receipt(bad_rec))

    # --- SHOULD FIX 8: Refuse empty commit & verify input_hash matches script ---
    def test_fix8_positive_valid_commit_and_matching_script_sha256_passes(self) -> None:
        script = self.tmp / "good_worker.py"
        script.write_text("print('ok')\n", encoding="utf-8")
        good_hash = compute_file_sha256(script)
        job = R6JobSpec(
            job_id="prov-ok",
            lane="GPU-4",
            title="Valid provenance",
            estimated_cu_per_session=15.0,
            ttl_minutes=60,
            commit="bc1e31c",
            script_path=str(script),
            input_hash=good_hash,
        )
        resolved_commit, _src, actual_hash, errs = validate_r6_job_provenance(job)
        self.assertEqual(errs, [])
        self.assertEqual(resolved_commit, "bc1e31c")
        self.assertEqual(actual_hash, good_hash)

        self.cloud.on_exec = lambda s, a, i: (0, '__R6_RESULT_JSON__:{"verdict":"COMPLETED"}\n')
        self.cloud.on_transfer = lambda s, a: (1, "none")
        q = R6GpuQueue(
            state_dir=self.tmp / "q_f8_pos",
            ledger=R6SpendLedger(receipts=[_go_pilot_receipt("GPU-4")]),
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        rec = q.run_job_session(job, slots=_healthy_slots(), utc_date=TEST_DAY)
        self.assertEqual(rec.commit, "bc1e31c")
        self.assertEqual(rec.input_hash, good_hash)

    def test_fix8_negative_empty_commit_or_wrong_input_hash_refused_before_renting(self) -> None:
        # Probe 7: empty commit & wrong input_hash MUST both fail closed with 0 machines started!
        script = self.tmp / "w.py"
        script.write_text("print(1)", encoding="utf-8")
        q = R6GpuQueue(
            state_dir=self.tmp / "q_f8_neg",
            ledger=R6SpendLedger(receipts=[_go_pilot_receipt("GPU-4")]),
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        for bad_commit in ("", "   ", "uncommitted", "unknown", "dirty"):
            with self.subTest(bad_commit=bad_commit):
                with self.assertRaises(R6ReceiptValidationError):
                    q.run_job_session(
                        R6JobSpec(
                            job_id="bad-commit",
                            lane="GPU-4",
                            title="Bad commit",
                            estimated_cu_per_session=15.0,
                            ttl_minutes=60,
                            commit=bad_commit,
                            script_path=str(script),
                        ),
                        slots=_healthy_slots(),
                        utc_date=TEST_DAY,
                    )

        # Wrong input_hash (0*64) for existing script -> refused!
        with self.assertRaises(R6ReceiptValidationError):
            q.run_job_session(
                R6JobSpec(
                    job_id="bad-hash",
                    lane="GPU-4",
                    title="Wrong hash",
                    estimated_cu_per_session=15.0,
                    ttl_minutes=60,
                    commit="bc1e31c",
                    script_path=str(script),
                    input_hash="0" * 64,
                ),
                slots=_healthy_slots(),
                utc_date=TEST_DAY,
            )
        self.assertEqual(self.cloud.started(), [])

    # --- SHOULD FIX 9: Post-fallback watchdog timing ---
    def test_fix9_positive_direct_h100_watchdog_matches_h100_budget_ttl(self) -> None:
        wrapper_seen: list[str] = []
        timeout_seen: list[int] = []

        def on_exec(slot, args, stdin):
            wrapper_seen.append(Path(args[args.index("-f") + 1]).read_text(encoding="utf-8"))
            timeout_seen.append(int(args[args.index("--timeout") + 1]))
            return 0, '__R6_RESULT_JSON__:{"verdict":"COMPLETED"}\n'

        self.cloud.on_exec = on_exec
        self.cloud.on_transfer = lambda s, a: (1, "none")
        q = R6GpuQueue(
            state_dir=self.tmp / "q_f9_pos",
            ledger=R6SpendLedger(receipts=[_go_pilot_receipt("GPU-4")]),
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        q.run_job_session(
            R6JobSpec(
                job_id="wd-h100",
                lane="GPU-4",
                title="Direct H100",
                precision=PRECISION_FP64,
                estimated_cu_per_session=10.0,
                ttl_minutes=90,
                commit="bc1e31c",
            ),
            slots=_healthy_slots(),
            utc_date=TEST_DAY,
        )
        expected_h100_s = compute_watchdog_ttl_seconds(ttl_minutes=90, remaining_cu=10.0, allocated_sku="h100")
        self.assertEqual(timeout_seen, [expected_h100_s])
        self.assertIn(f"sleep {expected_h100_s};", wrapper_seen[0])

    def test_fix9_negative_post_fallback_watchdog_uses_post_fallback_preflight_and_sku(self) -> None:
        # H100 unavailable on U1 -> falls back to A100 on U1 AND U1 fails -> U2 A100!
        # Meanwhile, while U1 was being tried, another process spent daily CU so post-fallback
        # remaining_budget_cu AND allocated_sku ("a100") BOTH differ from the first preflight!
        wrapper_seen: list[str] = []
        timeout_seen: list[int] = []
        self.cloud.unavailable = lambda slot, args: ("H100" in args) or (slot == "u1")

        def on_exec(slot, args, stdin):
            wrapper_seen.append(Path(args[args.index("-f") + 1]).read_text(encoding="utf-8"))
            timeout_seen.append(int(args[args.index("--timeout") + 1]))
            return 0, '__R6_RESULT_JSON__:{"verdict":"COMPLETED"}\n'

        self.cloud.on_exec = on_exec
        self.cloud.on_transfer = lambda s, a: (1, "none")

        led_path = self.tmp / "f9_neg.json"
        led = R6SpendLedger(led_path)
        led.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))

        q = R6GpuQueue(
            state_dir=self.tmp / "q_f9_neg",
            ledger=led,
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        rec = q.run_job_session(
            R6JobSpec(
                job_id="wd-fb",
                lane="GPU-4",
                title="Fallback to A100",
                precision=PRECISION_FP64,
                estimated_cu_per_session=10.0,
                ttl_minutes=90,
                commit="bc1e31c",
            ),
            slots=_healthy_slots(),
            utc_date=TEST_DAY,
        )
        self.assertEqual(rec.machine_type, "a100")
        self.assertEqual(rec.compute_pool, "U2")
        stale_h100_s = compute_watchdog_ttl_seconds(ttl_minutes=90, remaining_cu=10.0, allocated_sku="h100")
        post_fb_a100_s = compute_watchdog_ttl_seconds(ttl_minutes=90, remaining_cu=10.0, allocated_sku="a100")
        self.assertNotEqual(stale_h100_s, post_fb_a100_s)
        self.assertEqual(timeout_seen, [post_fb_a100_s])
        self.assertIn(f"sleep {post_fb_a100_s};", wrapper_seen[0])
        self.assertNotIn(f"sleep {stale_h100_s};", wrapper_seen[0])

        # Also test failed-attempt burn subtracting from post-fallback H100 -> A100 watchdog budget
        c_burn = FakeColab()
        c_burn.balances = {"u1": 5500.0, "u2": 2500.0, "u3": 2500.0}
        c_burn.unavailable = lambda slot, args: "H100" in args
        burn_clk = [0.0]
        burn_real = c_burn.run

        def slow_503(cmd, **kwargs):
            words = [str(x) for x in cmd]
            if "new" in words and "H100" in words:
                burn_clk[0] += 240.0  # 4 min burn (~0.966667 CU) before H100 503 fails
            return burn_real(cmd, **kwargs)

        burn_timeouts: list[int] = []

        def on_exec_burn(slot, args, stdin):
            burn_timeouts.append(int(args[args.index("--timeout") + 1]))
            return 0, '__R6_RESULT_JSON__:{"verdict":"COMPLETED"}\n'

        c_burn.on_exec = on_exec_burn
        c_burn.on_transfer = lambda s, a: (1, "none")
        q_burn = R6GpuQueue(
            state_dir=self.tmp / "q_f9_burn",
            ledger=R6SpendLedger(receipts=[_go_pilot_receipt("GPU-4")]),
            runner=slow_503,
            clock=lambda: burn_clk[0],
            live_telemetry=False,
            allow_test_ledger=True,
        )
        q_burn.run_job_session(
            R6JobSpec(
                job_id="wd-burn",
                lane="GPU-4",
                title="Fallback with prior burn",
                precision=PRECISION_FP64,
                estimated_cu_per_session=10.0,
                ttl_minutes=90,
                commit="bc1e31c",
            ),
            slots=_healthy_slots(),
            utc_date=TEST_DAY,
        )
        prior_cu = round((240.0 / 3600.0) * 14.5, 6)
        expected_tight = compute_watchdog_ttl_seconds(
            ttl_minutes=90, remaining_cu=round(10.0 - prior_cu, 6), allocated_sku="a100"
        )
        self.assertEqual(burn_timeouts, [expected_tight])
        self.assertLess(burn_timeouts[0], post_fb_a100_s)


class TestR6GpuQueueEndToEndWithFakeColab(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.cloud = FakeColab()
        self.cloud.balances = {"u1": 5500.0, "u2": 2500.0, "u3": 2500.0}

    def test_pilot_then_multi_session_checkpoint_resume_end_to_end(self) -> None:
        uploaded_checkpoints: list[dict] = []
        raw_commands: list[list[str]] = []

        def spy_run(cmd, **kwargs):
            raw_commands.append([str(c) for c in cmd])
            return self.cloud.run(cmd, **kwargs)

        exec_calls = 0

        def on_exec(slot: str, args: list[str], stdin: str) -> tuple[int, str]:
            nonlocal exec_calls
            exec_calls += 1
            if exec_calls == 1:
                return 0, '__R6_RESULT_JSON__:{"exact_match_rate":1.0,"matched_5_10_5":true}\n'
            if exec_calls == 2:
                return 0, (
                    '__R6_RESULT_JSON__:{"verdict":"CHECKPOINTED","checkpoint_needed":true,"primes_done":2}\n'
                    '__R6_CHECKPOINT_JSON__:{"primes_done":2,"partial_mod":[17,29]}\n'
                )
            return 0, '__R6_RESULT_JSON__:{"verdict":"COMPLETED","primes_done":4,"sum_mod":42}\n'

        def on_transfer(slot: str, args: list[str]) -> tuple[int, str]:
            if args[0] == "upload":
                local_path = Path(args[3])
                uploaded_checkpoints.append(json.loads(local_path.read_text(encoding="utf-8")))
                return 0, "uploaded"
            return 1, "not found"

        self.cloud.on_exec = on_exec
        self.cloud.on_transfer = on_transfer

        clock_t = [0.0]

        def fake_clock() -> float:
            clock_t[0] += 600.0
            return clock_t[0]

        queue = R6GpuQueue(
            state_dir=self.tmp / "queue_state",
            ledger=R6SpendLedger(self.tmp / "queue_ledger.json"),
            runner=spy_run,
            clock=fake_clock,
            live_telemetry=True,
            allow_test_ledger=True,
        )

        long_job = R6JobSpec(
            job_id="gpu4-6-12-6",
            lane="GPU-4",
            title="Layered order (6,12,6) exact modular sum",
            precision=PRECISION_FP64,
            estimated_cu_per_session=20.0,
            ttl_minutes=80,
            max_sessions=2,
            is_pilot=False,
            seed=20261231,
            commit="bc1e31c",
        )
        with self.assertRaises(R6PilotRequiredError):
            queue.run_job_session(long_job, utc_date=TEST_DAY)
        self.assertEqual(self.cloud.started(), [])

        pilot_job = R6JobSpec(
            job_id="gpu4-pilot-5-10-5",
            lane="GPU-4",
            title="Pilot (5,10,5)",
            precision=PRECISION_FP64,
            estimated_cu_per_session=8.0,
            ttl_minutes=30,
            is_pilot=True,
            seed=20261231,
            commit="bc1e31c",
            pilot_registration=_pilot_reg("GPU-4"),
        )
        pilot_receipt = queue.run_job_session(pilot_job, utc_date=TEST_DAY)
        self.assertEqual(pilot_receipt.verdict, "GO")
        self.assertEqual(pilot_receipt.compute_pool, "U1")
        self.assertEqual(pilot_receipt.machine_type, "h100")
        self.assertEqual(pilot_receipt.telemetry_streams_opened, 1)
        self.assertTrue(pilot_receipt.teardown_confirmed)
        self.assertEqual(self.cloud.running(), [])

        streaming_cmds = [c for c in raw_commands if "--no-stream" not in c and "status" not in c]
        self.assertEqual(len(streaming_cmds), 1)
        self.assertIn("exec", streaming_cmds[0])

        receipts = queue.drain([long_job], utc_date=TEST_DAY, max_workers=1)
        self.assertEqual(len(receipts), 2)
        self.assertEqual([r.session_index for r in receipts], [0, 1])
        self.assertEqual([r.verdict for r in receipts], ["CHECKPOINTED", "COMPLETED"])
        self.assertEqual(uploaded_checkpoints, [{"primes_done": 2, "partial_mod": [17, 29]}])
        self.assertEqual(self.cloud.running(), [])

        cp_final = load_checkpoint_state(queue.checkpoint_path(long_job.job_id))
        self.assertEqual(cp_final.status, "COMPLETED")
        self.assertEqual(cp_final.sessions_completed, 2)

    def test_gpu_sku_fallback_fp64_vs_fp32_and_account_failover(self) -> None:
        self.cloud.on_exec = lambda slot, args, stdin: (0, '__R6_RESULT_JSON__:{"verdict":"COMPLETED"}\n')
        self.cloud.on_transfer = lambda slot, args: (1, "none")

        self.cloud.unavailable = lambda slot, args: ("H100" in args) or (slot == "u1" and "A100" in args)
        ledger = R6SpendLedger(receipts=[_go_pilot_receipt("GPU-4"), _go_pilot_receipt("GPU-1")])
        queue = R6GpuQueue(
            state_dir=self.tmp / "q_fallback",
            ledger=ledger,
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        r_fp64 = queue.run_job_session(
            R6JobSpec(
                job_id="fp64-fb",
                lane="GPU-4",
                title="FP64 fallback",
                precision=PRECISION_FP64,
                estimated_cu_per_session=15.0,
                ttl_minutes=60,
                commit="bc1e31c",
            ),
            utc_date=TEST_DAY,
        )
        self.assertEqual(r_fp64.compute_pool, "U2")
        self.assertEqual(r_fp64.machine_type, "a100")
        started_gpus_fp64 = [a[a.index("--gpu") + 1] for _, a in self.cloud.started() if "--gpu" in a]
        self.assertNotIn("G4", started_gpus_fp64)
        self.assertNotIn("L4", started_gpus_fp64)
        self.assertEqual(self.cloud.running(), [])

        self.cloud.calls.clear()
        self.cloud.unavailable = lambda slot, args: any(g in args for g in ("H100", "A100", "G4"))
        r_fp32 = queue.run_job_session(
            R6JobSpec(
                job_id="fp32-fb",
                lane="GPU-1",
                title="FP32 fallback to L4",
                precision=PRECISION_FP32,
                estimated_cu_per_session=15.0,
                ttl_minutes=60,
                commit="bc1e31c",
            ),
            utc_date=TEST_DAY,
        )
        self.assertEqual(r_fp32.compute_pool, "U1")
        self.assertEqual(r_fp32.machine_type, "l4")
        started_gpus_fp32 = [a[a.index("--gpu") + 1] for _, a in self.cloud.started() if "--gpu" in a]
        self.assertEqual(started_gpus_fp32, ["H100", "A100", "A100", "G4", "L4"])
        self.assertEqual(self.cloud.running(), [])

    def test_idle_owned_machine_stopped_while_foreign_and_unnamed_only_reported(self) -> None:
        owned_name = make_r6_session_name("GPU-4", "u1", "idle-job", 0)
        self.cloud.named["u1"]["physproof"] = "m-s-foreign"
        self.cloud.unnamed["u1"].add("m-s-unnamed")

        ps = PaidSession(slot="u1", name=owned_name, runner=self.cloud.run)
        ps.check_before_start()
        self.assertEqual(ps.new(["--gpu", "H100"]).returncode, 0)
        self.assertEqual(
            self.cloud.running(),
            sorted(["u1:physproof", f"u1:{owned_name}", "u1:?m-s-unnamed"]),
        )

        queue = R6GpuQueue(
            state_dir=self.tmp / "q_idle",
            ledger=R6SpendLedger(),
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        queue._owned_sessions["u1"][owned_name] = ps
        queue._pre_existing_sessions["u1"].add("physproof")

        reap = queue.reap_idle_machines()
        self.assertEqual(reap["stopped_idle_owned"], [f"u1:{owned_name}"])
        self.assertEqual(reap["foreign_named_reported"], {"u1": ["physproof"]})
        self.assertEqual(reap["unnamed_reported"], {"u1": ["m-s-unnamed"]})
        self.assertEqual(self.cloud.running(), ["u1:?m-s-unnamed", "u1:physproof"])
        stop_targets = [a[a.index("-s") + 1] for _, a in self.cloud.commands("stop")]
        self.assertEqual(stop_targets, [owned_name])

    def test_concurrent_three_accounts_one_gpu_per_account_u1_u2_u3(self) -> None:
        barrier = threading.Barrier(3, timeout=10.0)
        active_slots_seen: list[str] = []
        mu = threading.Lock()

        def on_exec(slot: str, args: list[str], stdin: str) -> tuple[int, str]:
            with mu:
                active_slots_seen.append(slot)
            barrier.wait()
            return 0, '__R6_RESULT_JSON__:{"verdict":"COMPLETED"}\n'

        self.cloud.on_exec = on_exec
        self.cloud.on_transfer = lambda slot, args: (1, "none")

        ledger = R6SpendLedger(
            receipts=[
                _go_pilot_receipt("GPU-1"),
                _go_pilot_receipt("GPU-2"),
                _go_pilot_receipt("GPU-4"),
            ]
        )
        queue = R6GpuQueue(
            state_dir=self.tmp / "q_conc",
            ledger=ledger,
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        jobs = [
            R6JobSpec(job_id=f"c-{i}", lane=ln, title=f"Job {i}", estimated_cu_per_session=15.0, ttl_minutes=60, commit="bc1e31c")
            for i, ln in enumerate(("GPU-1", "GPU-2", "GPU-4"))
        ]
        receipts = queue.drain(jobs, utc_date=TEST_DAY, max_workers=3)
        self.assertEqual(len(receipts), 3)
        self.assertEqual(set(active_slots_seen), {"u1", "u2", "u3"})
        self.assertEqual({r.compute_pool for r in receipts}, {"U1", "U2", "U3"})
        self.assertEqual(self.cloud.running(), [])

    def test_hung_start_reports_unnamed_machine_and_books_full_reservation(self) -> None:
        self.cloud.create_s = lambda slot, args: 10_000.0
        ledger = R6SpendLedger(receipts=[_go_pilot_receipt("GPU-4")])
        before = ledger.total_cu_spent()
        queue = R6GpuQueue(
            state_dir=self.tmp / "q_hang",
            ledger=ledger,
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(MachineMayBeRunningError) as ctx:
            queue.run_job_session(
                R6JobSpec(job_id="hung-1", lane="GPU-4", title="Hung start", estimated_cu_per_session=15.0, ttl_minutes=60, commit="bc1e31c"),
                utc_date=TEST_DAY,
            )
        self.assertIn("m-s-1", str(ctx.exception))
        self.assertEqual(self.cloud.running(), ["u1:?m-s-1"])
        self.assertEqual(len(self.cloud.started()), 1)
        # MUST FIX 4: full 15.0 CU reservation booked on unnamed-machine hang!
        self.assertEqual(round(ledger.total_cu_spent() - before, 4), 15.0)
        self.assertEqual(ledger.total_cu_reserved(), 0.0)

    def test_failed_stop_raises_machine_may_be_running_and_records_unconfirmed_receipt(self) -> None:
        self.cloud.on_exec = lambda slot, args, stdin: (0, '__R6_RESULT_JSON__:{"verdict":"COMPLETED"}\n')
        self.cloud.on_transfer = lambda slot, args: (1, "none")
        self.cloud.stop_mode = "fail"
        ledger = R6SpendLedger(receipts=[_go_pilot_receipt("GPU-4")])
        queue = R6GpuQueue(
            state_dir=self.tmp / "q_failstop",
            ledger=ledger,
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(MachineMayBeRunningError):
            queue.run_job_session(
                R6JobSpec(job_id="failstop-1", lane="GPU-4", title="Fail stop", estimated_cu_per_session=15.0, ttl_minutes=60, commit="bc1e31c"),
                utc_date=TEST_DAY,
            )
        last = queue.ledger.receipts[-1]
        self.assertFalse(last.teardown_confirmed)
        self.assertEqual(last.verdict, "ABORTED")
        self.assertEqual(last.units, 15.0)

    def test_script_path_hashed_without_leaking_local_path_and_interrupted_start_cleaned(self) -> None:
        script_file = self.tmp / "worker_script.py"
        script_file.write_text("print('hello-r6')\n", encoding="utf-8")
        wrapper_seen: list[str] = []

        def on_exec(slot: str, args: list[str], stdin: str) -> tuple[int, str]:
            f_idx = args.index("-f") + 1
            wrapper_seen.append(Path(args[f_idx]).read_text(encoding="utf-8"))
            return 0, '__R6_RESULT_JSON__:{"verdict":"COMPLETED","n":7}\n'

        self.cloud.on_exec = on_exec
        self.cloud.on_transfer = lambda slot, args: (1, "none")

        ledger = R6SpendLedger(receipts=[_go_pilot_receipt("GPU-4")])
        queue = R6GpuQueue(
            state_dir=self.tmp / "q_script",
            ledger=ledger,
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        rec = queue.run_job_session(
            R6JobSpec(
                job_id="script-job",
                lane="GPU-4",
                title="External script job",
                precision=PRECISION_FP64,
                estimated_cu_per_session=15.0,
                ttl_minutes=60,
                script_path=str(script_file),
                commit="bc1e31c",
            ),
            utc_date=TEST_DAY,
        )
        self.assertEqual(rec.verdict, "COMPLETED")
        self.assertEqual(len(rec.input_hash), 64)
        self.assertEqual(len(wrapper_seen), 1)
        self.assertNotIn(str(script_file), wrapper_seen[0])
        self.assertNotIn(str(script_file), json.dumps(rec.to_dict()))
        self.assertEqual(self.cloud.running(), [])

        def interrupted_run(cmd, **kwargs):
            done = self.cloud.run(cmd, **kwargs)
            if "new" in [str(c) for c in cmd]:
                raise KeyboardInterrupt
            return done

        queue_int = R6GpuQueue(
            state_dir=self.tmp / "q_interrupt",
            ledger=R6SpendLedger(receipts=[_go_pilot_receipt("GPU-4")]),
            runner=interrupted_run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(KeyboardInterrupt):
            queue_int.run_job_session(
                R6JobSpec(
                    job_id="int-job",
                    lane="GPU-4",
                    title="Interrupted start",
                    estimated_cu_per_session=15.0,
                    ttl_minutes=60,
                    commit="bc1e31c",
                ),
                utc_date=TEST_DAY,
            )
        self.assertEqual(self.cloud.running(), [])

    def test_cli_preflight_summary_and_inspect_machines(self) -> None:
        ledger_path = self.tmp / "cli_ledger.json"
        ledger = R6SpendLedger(ledger_path)
        ledger.append(_go_pilot_receipt("GPU-4", units=5.0))

        self.cloud.named["u1"]["physproof"] = "m-s-other"
        self.cloud.unnamed["u2"].add("m-s-mystery")

        with self.cloud.installed():
            # Without --allow-test-ledger, non-canonical --ledger fails closed!
            out_fail = io.StringIO()
            with contextlib.redirect_stdout(out_fail):
                rc_fail = r6_gpu_queue.main(
                    [
                        "preflight",
                        "--job-id",
                        "cli-job-bad",
                        "--lane",
                        "GPU-4",
                        "--precision",
                        "fp64",
                        "--estimated-cu",
                        "20",
                        "--ttl-minutes",
                        "80",
                        "--ledger",
                        str(ledger_path),
                    ]
                )
            self.assertEqual(rc_fail, 1)
            self.assertIn("r6_ledger_path_not_canonical", json.loads(out_fail.getvalue())["violations"])

            # With --allow-test-ledger, U1 (named) and U2 (unnamed) are busy so U3 is chosen!
            out_pre = io.StringIO()
            with contextlib.redirect_stdout(out_pre):
                rc_pre = r6_gpu_queue.main(
                    [
                        "preflight",
                        "--job-id",
                        "cli-job",
                        "--lane",
                        "GPU-4",
                        "--precision",
                        "fp64",
                        "--estimated-cu",
                        "20",
                        "--ttl-minutes",
                        "80",
                        "--ledger",
                        str(ledger_path),
                        "--allow-test-ledger",
                    ]
                )
            self.assertEqual(rc_pre, 0, out_pre.getvalue())
            pre_doc = json.loads(out_pre.getvalue())
            self.assertTrue(pre_doc["ok"])
            self.assertEqual(pre_doc["chosen_slot"], "u3")

            out_insp = io.StringIO()
            with contextlib.redirect_stdout(out_insp):
                rc_insp = r6_gpu_queue.main(
                    [
                        "inspect-machines",
                        "--state-dir",
                        str(self.tmp / "st"),
                        "--ledger",
                        str(ledger_path),
                        "--allow-test-ledger",
                    ]
                )
            self.assertEqual(rc_insp, 0)
            insp_doc = json.loads(out_insp.getvalue())
            self.assertEqual(insp_doc["u1"]["foreign_named"], ["physproof"])
            self.assertEqual(insp_doc["u2"]["unnamed_endpoints"], ["m-s-mystery"])

            out_sum = io.StringIO()
            with contextlib.redirect_stdout(out_sum):
                rc_sum = r6_gpu_queue.main(["summary", "--ledger", str(ledger_path), "--allow-test-ledger"])
            self.assertEqual(rc_sum, 0)
            sum_doc = json.loads(out_sum.getvalue())
            self.assertEqual(sum_doc["total_cu_spent"], 5.0)
            self.assertTrue(sum_doc["lanes"]["GPU-4"]["pilot_go"])


class TestR6V3BalanceAndUnconfirmedStopHardening(unittest.TestCase):
    """Positive & negative tests for GPU-0 V3 (Claude 16:53 PT & 19:57 PT mandatory fixes)."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.cloud = FakeColab()
        self.cloud.balances = {"u1": 5500.0, "u2": 2500.0, "u3": 2500.0}
        self.cloud.on_exec = lambda s, a, i: (0, '__R6_RESULT_JSON__:{"verdict":"COMPLETED"}\n')
        self.cloud.on_transfer = lambda s, a: (1, "none")

    def _job(self, job_id: str = "v3-job", lane: str = "GPU-4", cu: float = 15.0, **kw) -> R6JobSpec:
        return R6JobSpec(
            job_id=job_id,
            lane=lane,
            title=f"V3 test {job_id}",
            precision=PRECISION_FP64,
            estimated_cu_per_session=cu,
            ttl_minutes=60,
            commit="bc1e31c",
            **kw,
        )

    # --- V3 (a) Positive: readable pre/post balance sets balance_checked=True ---
    def test_v3_a_positive_readable_pre_and_post_balance_sets_balance_checked_true(self) -> None:
        self.assertEqual(R6_PILOT_RECOMMENDED_PLANNED_CU, 9.0)
        self.assertLessEqual(R6_PILOT_RECOMMENDED_PLANNED_CU, R6_PILOT_MAX_CU)

        chk = evaluate_balance_delta_guard(
            booked_cu=5.0, balance_before_cu=5500.0, balance_after_cu=5494.5, compute_pool="U1"
        )
        self.assertTrue(chk.checked)
        self.assertFalse(chk.halted)

        clk = [0.0]

        def on_exec(slot, args, stdin):
            clk[0] += 1200.0  # 20 min H100 (~4.833333 CU)
            self.cloud.balances[slot] = round(float(self.cloud.balances[slot]) - 4.9, 4)
            return 0, '__R6_RESULT_JSON__:{"exact_match_rate":1.0}\n'

        self.cloud.on_exec = on_exec
        led_path = self.tmp / "v3_a_pos.json"
        led = R6SpendLedger(led_path)
        q = R6GpuQueue(
            state_dir=self.tmp / "q_v3_a_pos",
            ledger=led,
            runner=self.cloud.run,
            clock=lambda: clk[0],
            live_telemetry=False,
            allow_test_ledger=True,
        )
        rec = q.run_job_session(
            self._job(
                "pilot-9cu",
                lane="GPU-4",
                cu=R6_PILOT_RECOMMENDED_PLANNED_CU,
                is_pilot=True,
                pilot_registration=_pilot_reg("GPU-4"),
            ),
            slots=_healthy_slots(),
            utc_date=TEST_DAY,
        )
        self.assertEqual(rec.verdict, "GO")
        self.assertTrue(rec.balance_checked)
        self.assertTrue(rec.teardown_confirmed)
        self.assertFalse(led.halted)
        receipt_doc = json.loads(q.receipt_path("pilot-9cu", 0).read_text(encoding="utf-8"))
        self.assertIs(receipt_doc["balance_checked"], True)

        # Backwards compatibility: legacy V1/V2 receipts on disk (both GO and pre-V3 FAILED
        # provision_unavailable without balance_checked or pilot fields) load cleanly and survive re-save!
        legacy_path = self.tmp / "legacy_v2_ledger.json"
        doc = led.to_dict()
        doc["receipts"][0]["schema"] = SCHEMA_R6_JOB_RECEIPT_V1
        del doc["receipts"][0]["balance_checked"]
        legacy_unavail = dict(doc["receipts"][0])
        legacy_unavail.update(
            {
                "job_id": "gpu2-pilot-01",
                "lane": "GPU-2",
                "verdict": "FAILED",
                "units": 0.537308,
                "pilot_question": "",
                "pilot_go_criterion": "",
                "pilot_stop_criterion": "",
                "pilot_metric_name": "",
                "pilot_comparison_op": "",
                "pilot_threshold": None,
                "pilot_observed_value": None,
                "result": {"provision_unavailable": True},
                "schema": SCHEMA_R6_JOB_RECEIPT_V1,
            }
        )
        doc["receipts"].append(legacy_unavail)
        doc.pop("halt_details", None)
        doc.pop("unhalt_history", None)
        legacy_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        loaded_legacy = R6SpendLedger(legacy_path)
        self.assertIs(loaded_legacy.receipts[0].balance_checked, False)
        self.assertTrue(loaded_legacy.has_passing_pilot("GPU-4"))
        self.assertFalse(loaded_legacy.has_passing_pilot("GPU-2"))
        # Append a new V3 receipt and reload a second time -> legacy v1 rows still load cleanly!
        loaded_legacy.append(_make_receipt(job_id="v3-after-legacy", lane="GPU-4", units=1.0))
        reloaded_legacy = R6SpendLedger(legacy_path)
        self.assertEqual(len(reloaded_legacy.receipts), 3)
        self.assertEqual(reloaded_legacy.receipts[2].schema, SCHEMA_R6_JOB_RECEIPT)

    # --- V3 (a) Negative 1: unreadable balance BEFORE renting refuses to rent & halts shared ledger ---
    def test_v3_a_negative_pre_session_unreadable_balance_refuses_rent_and_halts_ledger(self) -> None:
        # 1. `usage` fails (returns None) on chosen slot U1 -> MUST NOT rent (0 starts) and MUST halt!
        self.cloud.balances["u1"] = None
        led_path = self.tmp / "v3_pre_unreadable.json"
        led = R6SpendLedger(led_path)
        led.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
        q = R6GpuQueue(
            state_dir=self.tmp / "q_v3_pre",
            ledger=led,
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(R6QueueHaltedError):
            q.run_job_session(self._job("pre-fail"), slots=_healthy_slots(), utc_date=TEST_DAY)

        self.assertEqual(self.cloud.started(), [])
        reloaded = R6SpendLedger(led_path)
        self.assertEqual(reloaded.total_cu_reserved(), 0.0)
        self.assertTrue(reloaded.halted)
        self.assertIn("balance_unreadable_before_session", reloaded.halt_reason)
        self.assertEqual(reloaded.halt_details.get("kinds"), ["balance_unreadable"])
        self.assertEqual(reloaded.halt_details.get("affected_slots"), ["u1"])

        # Second queue / account U2 is NOW blocked by the persisted shared-ledger halt!
        self.cloud.balances["u1"] = 5500.0
        q2 = R6GpuQueue(
            state_dir=self.tmp / "q_v3_pre_2",
            ledger=R6SpendLedger(led_path),
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(R6QueueHaltedError):
            q2.run_job_session(self._job("pre-fail-2"), slots=_healthy_slots(), utc_date=TEST_DAY)
        self.assertEqual(self.cloud.started(), [])

        # 2. Non-finite / negative / raising balance_reader also refuses to rent and halts!
        for idx, bad_reader in enumerate(
            (
                lambda _s: float("nan"),
                lambda _s: float("inf"),
                lambda _s: -10.0,
                lambda _s: (_ for _ in ()).throw(RuntimeError("boom")),
            )
        ):
            p_bad = self.tmp / f"v3_pre_bad_{idx}.json"
            l_bad = R6SpendLedger(p_bad)
            l_bad.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
            c_bad = FakeColab()
            q_bad = R6GpuQueue(
                state_dir=self.tmp / f"q_pre_bad_{idx}",
                ledger=l_bad,
                runner=c_bad.run,
                live_telemetry=False,
                allow_test_ledger=True,
                balance_reader=bad_reader,
            )
            with self.assertRaises(R6QueueHaltedError):
                q_bad.run_job_session(self._job(f"bad-pre-{idx}"), slots=_healthy_slots(), utc_date=TEST_DAY)
            self.assertEqual(c_bad.started(), [])
            self.assertTrue(R6SpendLedger(p_bad).halted)

        # 3. `status --json` failure when `slots=None` refuses to rent and halts!
        c_stat = FakeColab()
        c_stat.balances["u2"] = None
        p_stat = self.tmp / "v3_pre_status.json"
        l_stat = R6SpendLedger(p_stat)
        l_stat.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
        q_stat = R6GpuQueue(
            state_dir=self.tmp / "q_pre_status",
            ledger=l_stat,
            runner=c_stat.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(R6QueueHaltedError):
            q_stat.run_job_session(self._job("stat-fail"), slots=None, utc_date=TEST_DAY)
        self.assertEqual(c_stat.started(), [])
        self.assertTrue(R6SpendLedger(p_stat).halted)

    # --- V3 (a) Negative 2: unreadable balance AFTER session books wall-clock, writes balance_checked=False, halts all ---
    def test_v3_a_negative_post_session_unreadable_balance_books_wallclock_sets_false_and_halts_all(self) -> None:
        # Direct guard unit check: unreadable post-session balance MUST return checked=False, halted=True!
        d_unr = evaluate_balance_delta_guard(
            booked_cu=7.25, balance_before_cu=5500.0, balance_after_cu=None, compute_pool="U1"
        )
        self.assertFalse(d_unr.checked)
        self.assertTrue(d_unr.halted)
        self.assertIn("balance_unreadable_after", d_unr.halt_reason)

        clk = [0.0]

        def on_exec_then_break_usage(slot, args, stdin):
            clk[0] += 1800.0  # 30 min H100 = 7.25 CU
            # Post-session balance becomes unreadable while the session ran!
            self.cloud.balances[slot] = None
            return 0, '__R6_RESULT_JSON__:{"verdict":"COMPLETED","n":1}\n'

        self.cloud.on_exec = on_exec_then_break_usage
        led_path = self.tmp / "v3_post_unreadable.json"
        led = R6SpendLedger(led_path)
        led.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
        before_cu = led.total_cu_spent()

        q = R6GpuQueue(
            state_dir=self.tmp / "q_v3_post",
            ledger=led,
            runner=self.cloud.run,
            clock=lambda: clk[0],
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(R6QueueHaltedError):
            q.run_job_session(self._job("post-unr", cu=20.0), slots=_healthy_slots(), utc_date=TEST_DAY)

        reloaded = R6SpendLedger(led_path)
        self.assertAlmostEqual(reloaded.total_cu_spent() - before_cu, 7.25, places=4)
        self.assertEqual(reloaded.total_cu_reserved(), 0.0)
        last = reloaded.receipts[-1]
        self.assertTrue(last.teardown_confirmed)
        self.assertIs(last.balance_checked, False)
        self.assertTrue(reloaded.halted)
        self.assertIn("balance_unreadable_after", reloaded.halt_reason)
        self.assertEqual(reloaded.halt_details.get("kinds"), ["balance_unreadable"])
        receipt_doc = json.loads(q.receipt_path("post-unr", 0).read_text(encoding="utf-8"))
        self.assertIs(receipt_doc["balance_checked"], False)

        # Even if a worker also leaks PII in result JSON, minimal spend receipt records balance_checked=False & halts!
        c_pii = FakeColab()
        c_pii.balances = {"u1": 5500.0, "u2": 2500.0, "u3": 2500.0}
        c_pii.on_transfer = lambda s, a: (1, "none")
        pii_clk = [0.0]

        def exec_pii_and_unr(slot, args, stdin):
            pii_clk[0] += 600.0
            c_pii.balances[slot] = None
            bad_p = "/home/" + "alice/out.log"
            return 0, f'__R6_RESULT_JSON__:{{"verdict":"COMPLETED","log":"{bad_p}"}}\n'

        c_pii.on_exec = exec_pii_and_unr
        p_pii = self.tmp / "v3_post_pii.json"
        l_pii = R6SpendLedger(p_pii)
        l_pii.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
        q_pii = R6GpuQueue(
            state_dir=self.tmp / "q_post_pii",
            ledger=l_pii,
            runner=c_pii.run,
            clock=lambda: pii_clk[0],
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(R6QueueHaltedError):
            q_pii.run_job_session(self._job("post-pii", cu=20.0), slots=_healthy_slots(), utc_date=TEST_DAY)
        rel_pii = R6SpendLedger(p_pii)
        self.assertIs(rel_pii.receipts[-1].balance_checked, False)
        self.assertTrue(rel_pii.halted)
        self.assertEqual(find_pii_or_local_paths(p_pii.read_text(encoding="utf-8")), [])

        # Second process trying to rent on U2 MUST be blocked by the persisted halt!
        c_proc2 = FakeColab()
        c_proc2.named["u1"]["other"] = "m-s-99"
        q_proc2 = R6GpuQueue(
            state_dir=self.tmp / "q_v3_post_p2",
            ledger=R6SpendLedger(led_path),
            runner=c_proc2.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(R6QueueHaltedError):
            q_proc2.run_job_session(self._job("post-p2"), slots=_healthy_slots(), utc_date=TEST_DAY)
        self.assertEqual(c_proc2.started(), [])

    # --- V3 (a) Negative 3: receipt validation enforces explicit boolean balance_checked ---
    def test_v3_a_negative_receipt_missing_or_non_bool_balance_checked_rejected(self) -> None:
        base = _make_receipt(job_id="bc-check", lane="GPU-4", balance_checked=True).to_dict()
        missing = dict(base)
        del missing["balance_checked"]
        errs_missing = validate_r6_receipt(missing)
        self.assertIn("missing_receipt_field:balance_checked", errs_missing)
        self.assertTrue(any("invalid_balance_checked" in e for e in errs_missing))

        for bad_val in (None, 1, 0, "true", "false"):
            errs_bad = validate_r6_receipt({**base, "balance_checked": bad_val})
            self.assertTrue(any("invalid_balance_checked" in e for e in errs_bad), (bad_val, errs_bad))
            with self.assertRaises(ValueError):
                R6JobReceipt.from_dict({**base, "balance_checked": bad_val})

    # --- V3 (b) Positive: confirmed stop does not halt ledger & allows subsequent run on U2 ---
    def test_v3_b_positive_confirmed_stop_does_not_halt_and_allows_next_run_on_u2(self) -> None:
        led_path = self.tmp / "v3_b_pos.json"
        led = R6SpendLedger(led_path)
        led.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
        q1 = R6GpuQueue(
            state_dir=self.tmp / "q_v3_b_pos1",
            ledger=led,
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        r1 = q1.run_job_session(self._job("ok-u1"), slots=_healthy_slots(), utc_date=TEST_DAY)
        self.assertTrue(r1.teardown_confirmed)
        self.assertTrue(r1.balance_checked)
        self.assertEqual(r1.compute_pool, "U1")
        self.assertFalse(R6SpendLedger(led_path).halted)

        self.cloud.named["u1"]["other-job"] = "m-s-99"
        q2 = R6GpuQueue(
            state_dir=self.tmp / "q_v3_b_pos2",
            ledger=R6SpendLedger(led_path),
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        r2 = q2.run_job_session(self._job("ok-u2"), slots=_healthy_slots(), utc_date=TEST_DAY)
        self.assertTrue(r2.teardown_confirmed)
        self.assertTrue(r2.balance_checked)
        self.assertEqual(r2.compute_pool, "U2")
        self.assertFalse(R6SpendLedger(led_path).halted)

    # --- V3 (b) Negative 1: unconfirmed stop at session end (stop fail OR still listed in sessions) halts ALL processes ---
    def test_v3_b_negative_unconfirmed_stop_session_end_halts_shared_ledger_across_processes(self) -> None:
        # 1a. `stop_mode="fail"` on U1 -> books full reservation, halts ledger, blocks separate OS process on U2!
        self.cloud.stop_mode = "fail"
        led_path = self.tmp / "v3_b_end_fail.json"
        led = R6SpendLedger(led_path)
        led.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
        before_cu = led.total_cu_spent()

        q1 = R6GpuQueue(
            state_dir=self.tmp / "q_v3_end_fail",
            ledger=led,
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(MachineMayBeRunningError):
            q1.run_job_session(self._job("end-fail", cu=20.0), slots=_healthy_slots(), utc_date=TEST_DAY)

        rel = R6SpendLedger(led_path)
        self.assertAlmostEqual(rel.total_cu_spent() - before_cu, 20.0, places=4)
        self.assertFalse(rel.receipts[-1].teardown_confirmed)
        self.assertTrue(rel.halted)
        self.assertIn("unconfirmed_stop:path=session_end", rel.halt_reason)
        self.assertIn("slot=u1", rel.halt_reason)
        self.assertIn(rel.receipts[-1].session_name, rel.halt_reason)
        self.assertEqual(find_pii_or_local_paths(led_path.read_text(encoding="utf-8")), [])

        # Real cross-process OS check: Process 2 opens the SAME ledger and tries to rent on U2 -> BLOCKED!
        proc2_code = "\n".join(
            [
                "import sys",
                "from pathlib import Path",
                "from campaigns.fleet_arbiter import SlotPoolState",
                "from campaigns.r6_gpu_queue import R6GpuQueue, R6JobSpec, R6QueueHaltedError, R6SpendLedger",
                "from tests.fake_colab import FakeColab",
                "p = Path(sys.argv[1])",
                "c = FakeColab()",
                "c.named['u1']['occupied'] = 'm-s-1'",
                "q = R6GpuQueue(state_dir=p.parent / 'p2', ledger=R6SpendLedger(p), runner=c.run, live_telemetry=False, allow_test_ledger=True)",
                "slots = [SlotPoolState(slot=s, authenticated=True, balance_cu=b) for s, b in (('u1',5500.0),('u2',2500.0),('u3',2500.0))]",
                "try:",
                "    q.run_job_session(R6JobSpec(job_id='p2-u2', lane='GPU-4', title='t', estimated_cu_per_session=15.0, ttl_minutes=60, commit='bc1e31c'), slots=slots, utc_date='2026-12-31')",
                "    sys.exit(99)",
                "except R6QueueHaltedError:",
                "    assert c.started() == [], c.started()",
                "    sys.exit(0)",
            ]
        )
        env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
        p2 = subprocess.run(
            [sys.executable, "-c", proc2_code, str(led_path)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(p2.returncode, 0, p2.stdout + p2.stderr)

        # 1b. `stop` falsely returns rc=0 while machine is STILL listed in `sessions`!
        c_ghost = FakeColab()
        c_ghost.balances = {"u1": 5500.0, "u2": 2500.0, "u3": 2500.0}
        c_ghost.on_exec = lambda s, a, i: (0, '__R6_RESULT_JSON__:{"verdict":"COMPLETED"}\n')
        c_ghost.on_transfer = lambda s, a: (1, "none")
        real_ghost_run = c_ghost.run

        def ghost_stop_run(cmd, **kwargs):
            words = [str(w) for w in cmd]
            if "stop" in words:
                # Pretend stop returned rc=0 without removing the VM from `sessions`!
                return subprocess.CompletedProcess(cmd, 0, stdout="stopped", stderr="")
            return real_ghost_run(cmd, **kwargs)

        p_ghost = self.tmp / "v3_b_ghost.json"
        l_ghost = R6SpendLedger(p_ghost)
        l_ghost.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
        q_ghost = R6GpuQueue(
            state_dir=self.tmp / "q_v3_ghost",
            ledger=l_ghost,
            runner=ghost_stop_run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(MachineMayBeRunningError):
            q_ghost.run_job_session(self._job("ghost-1", cu=20.0), slots=_healthy_slots(), utc_date=TEST_DAY)
        rel_ghost = R6SpendLedger(p_ghost)
        self.assertTrue(rel_ghost.halted)
        self.assertFalse(rel_ghost.receipts[-1].teardown_confirmed)
        self.assertEqual(rel_ghost.receipts[-1].units, 20.0)
        self.assertIn("unconfirmed_stop:path=session_end", rel_ghost.halt_reason)

    # --- V3 (b) Negative 2: hung start / timeout leaving unnamed [?] machine halts shared ledger ---
    def test_v3_b_negative_unconfirmed_stop_provision_timeout_hung_start_halts_shared_ledger(self) -> None:
        self.cloud.create_s = lambda slot, args: 10_000.0
        led_path = self.tmp / "v3_b_timeout.json"
        led = R6SpendLedger(led_path)
        led.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
        q = R6GpuQueue(
            state_dir=self.tmp / "q_v3_timeout",
            ledger=led,
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(MachineMayBeRunningError):
            q.run_job_session(self._job("hung-v3", cu=15.0), slots=_healthy_slots(), utc_date=TEST_DAY)

        rel = R6SpendLedger(led_path)
        self.assertTrue(rel.halted)
        self.assertIn("unconfirmed_stop:path=provision_timeout", rel.halt_reason)
        self.assertEqual(rel.receipts[-1].units, 15.0)
        self.assertFalse(rel.receipts[-1].teardown_confirmed)
        self.assertEqual(rel.halt_details["unconfirmed_sessions"][0]["unnamed_endpoints"], ["m-s-1"])

        # Blocked on U2 as well!
        q2 = R6GpuQueue(
            state_dir=self.tmp / "q_v3_timeout_2",
            ledger=R6SpendLedger(led_path),
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(R6QueueHaltedError):
            q2.run_job_session(self._job("hung-v3-2"), slots=_healthy_slots(), utc_date=TEST_DAY)

    # --- V3 (b) Negative 3: failed start with unconfirmed stop halts shared ledger ---
    def test_v3_b_negative_unconfirmed_stop_provision_failed_halts_shared_ledger(self) -> None:
        real_run = self.cloud.run

        def fail_new_and_leave_running(cmd, **kwargs):
            words = [str(w) for w in cmd]
            if "new" in words:
                slot = words[words.index("--slot") + 1]
                sname = words[words.index("-s") + 1]
                self.cloud.named[slot][sname] = "m-s-fail-1"
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="internal error")
            return real_run(cmd, **kwargs)

        self.cloud.stop_mode = "fail"
        led_path = self.tmp / "v3_b_prov_fail.json"
        led = R6SpendLedger(led_path)
        led.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
        q = R6GpuQueue(
            state_dir=self.tmp / "q_v3_prov_fail",
            ledger=led,
            runner=fail_new_and_leave_running,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(MachineMayBeRunningError):
            q.run_job_session(self._job("pfail-v3", cu=15.0), slots=_healthy_slots(), utc_date=TEST_DAY)

        rel = R6SpendLedger(led_path)
        self.assertTrue(rel.halted)
        self.assertIn("unconfirmed_stop:path=provision_failed", rel.halt_reason)
        self.assertEqual(rel.receipts[-1].units, 15.0)
        self.assertFalse(rel.receipts[-1].teardown_confirmed)

        q2 = R6GpuQueue(
            state_dir=self.tmp / "q_v3_prov_fail_2",
            ledger=R6SpendLedger(led_path),
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(R6QueueHaltedError):
            q2.run_job_session(self._job("pfail-v3-2"), slots=_healthy_slots(), utc_date=TEST_DAY)

    # --- V3 (b) Negative 4: interrupted start with unconfirmed stop halts shared ledger ---
    def test_v3_b_negative_unconfirmed_stop_provision_interrupted_halts_shared_ledger(self) -> None:
        self.cloud.stop_mode = "fail"

        def interrupted_run(cmd, **kwargs):
            done = self.cloud.run(cmd, **kwargs)
            if "new" in [str(c) for c in cmd]:
                raise KeyboardInterrupt
            return done

        led_path = self.tmp / "v3_b_prov_int.json"
        led = R6SpendLedger(led_path)
        led.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
        q = R6GpuQueue(
            state_dir=self.tmp / "q_v3_prov_int",
            ledger=led,
            runner=interrupted_run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(KeyboardInterrupt):
            q.run_job_session(self._job("pint-v3", cu=15.0), slots=_healthy_slots(), utc_date=TEST_DAY)

        rel = R6SpendLedger(led_path)
        self.assertTrue(rel.halted)
        self.assertIn("unconfirmed_stop:path=provision_interrupted", rel.halt_reason)
        self.assertEqual(rel.receipts[-1].units, 15.0)
        self.assertFalse(rel.receipts[-1].teardown_confirmed)

        q2 = R6GpuQueue(
            state_dir=self.tmp / "q_v3_prov_int_2",
            ledger=R6SpendLedger(led_path),
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(R6QueueHaltedError):
            q2.run_job_session(self._job("pint-v3-2"), slots=_healthy_slots(), utc_date=TEST_DAY)

    # --- V3 (b) Negative 5: idle-machine reap with unconfirmed stop halts shared ledger ---
    def test_v3_b_negative_reap_idle_unconfirmed_stop_halts_shared_ledger(self) -> None:
        owned_name = make_r6_session_name("GPU-4", "u1", "idle-stuck", 0)
        ps = PaidSession(slot="u1", name=owned_name, runner=self.cloud.run)
        ps.check_before_start()
        self.assertEqual(ps.new(["--gpu", "H100"]).returncode, 0)
        self.cloud.stop_mode = "fail"

        led_path = self.tmp / "v3_b_reap.json"
        led = R6SpendLedger(led_path)
        led.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
        q = R6GpuQueue(
            state_dir=self.tmp / "q_v3_reap",
            ledger=led,
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        q._owned_sessions["u1"][owned_name] = ps
        reap = q.reap_idle_machines()
        self.assertTrue(reap["halted"])
        self.assertEqual(len(reap["unconfirmed_stops"]), 1)

        rel = R6SpendLedger(led_path)
        self.assertTrue(rel.halted)
        self.assertIn("unconfirmed_stop:path=reap_idle", rel.halt_reason)
        with self.assertRaises(R6QueueHaltedError):
            q.run_job_session(self._job("after-reap"), slots=_healthy_slots(), utc_date=TEST_DAY)

    # --- V3 (b) Positive: explicit sessions-verified unhalt succeeds once machine is gone ---
    def test_v3_b_positive_unhalt_succeeds_after_sessions_confirms_machine_gone_and_reviewer_for_balance(self) -> None:
        # 1. Unconfirmed-stop halt -> machine removed -> unhalt API lifts halt and re-enables runs!
        self.cloud.stop_mode = "fail"
        led_path = self.tmp / "v3_unhalt_pos.json"
        led = R6SpendLedger(led_path)
        led.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
        q = R6GpuQueue(
            state_dir=self.tmp / "q_unhalt_pos",
            ledger=led,
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(MachineMayBeRunningError):
            q.run_job_session(self._job("unh-1", cu=15.0), slots=_healthy_slots(), utc_date=TEST_DAY)
        self.assertTrue(R6SpendLedger(led_path).halted)

        # Operator stops the leftover machine so `sessions` confirms it is gone
        self.cloud.named["u1"].clear()
        self.cloud.stop_mode = "ok"

        res = unhalt_ledger(ledger=R6SpendLedger(led_path), runner=self.cloud.run, allow_test_ledger=True)
        self.assertIsInstance(res, R6UnhaltResult)
        self.assertTrue(res.ok, res.violations)
        self.assertTrue(res.unhalted)
        self.assertFalse(res.already_clear)
        self.assertEqual(res.verified_slots, ("u1", "u2", "u3"))

        after = R6SpendLedger(led_path)
        self.assertFalse(after.halted)
        self.assertEqual(after.halt_reason, "")
        self.assertEqual(len(after.unhalt_history), 1)
        rec_next = q.run_job_session(self._job("unh-after", cu=15.0), slots=_healthy_slots(), utc_date=TEST_DAY)
        self.assertEqual(rec_next.verdict, "COMPLETED")
        self.assertTrue(rec_next.balance_checked)

        # 2. Balance-unchecked halt -> CLI `unhalt --reviewed-by claude` succeeds once `sessions` is empty!
        bal_path = self.tmp / "v3_unhalt_bal_pos.json"
        bal_led = R6SpendLedger(bal_path)
        bal_led.halt(
            "balance_unreadable_after:pool=U1:slot=u1",
            halt_details={"kinds": ["balance_unreadable"], "affected_slots": ["u1"], "unconfirmed_sessions": []},
        )
        with self.cloud.installed():
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = r6_gpu_queue.main(
                    ["unhalt", "--reviewed-by", "claude", "--ledger", str(bal_path), "--allow-test-ledger"]
                )
        self.assertEqual(rc, 0, out.getvalue())
        cli_doc = json.loads(out.getvalue())
        self.assertTrue(cli_doc["ok"])
        self.assertTrue(cli_doc["unhalted"])
        self.assertEqual(cli_doc["reviewed_by"], "claude")
        bal_after = R6SpendLedger(bal_path)
        self.assertFalse(bal_after.halted)
        self.assertEqual(bal_after.unhalt_history[-1]["reviewed_by"], "claude")

    # --- V3 (b) Negative 6: unhalt REFUSES while machine or unnamed [?] is listed or listing fails ---
    def test_v3_b_negative_unhalt_refused_while_machine_or_unnamed_listed_or_listing_fails(self) -> None:
        # 1. Machine still listed in `sessions` on U1 -> unhalt MUST REFUSE!
        self.cloud.stop_mode = "fail"
        led_path = self.tmp / "v3_unhalt_neg.json"
        led = R6SpendLedger(led_path)
        led.append(_go_pilot_receipt("GPU-4", units=5.0, utc_date="2026-12-30"))
        q = R6GpuQueue(
            state_dir=self.tmp / "q_unhalt_neg",
            ledger=led,
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(MachineMayBeRunningError):
            q.run_job_session(self._job("still-there", cu=15.0), slots=_healthy_slots(), utc_date=TEST_DAY)

        res_still = unhalt_ledger(ledger=R6SpendLedger(led_path), runner=self.cloud.run, allow_test_ledger=True)
        self.assertFalse(res_still.ok)
        self.assertFalse(res_still.unhalted)
        self.assertTrue(
            any("unconfirmed_session_still_listed:u1:" in v for v in res_still.violations),
            res_still.violations,
        )
        self.assertTrue(R6SpendLedger(led_path).halted)

        # CLI `unhalt` also exits 1 while machine is still listed!
        with self.cloud.installed():
            out_cli = io.StringIO()
            with contextlib.redirect_stdout(out_cli):
                rc_cli = r6_gpu_queue.main(["unhalt", "--ledger", str(led_path), "--allow-test-ledger"])
        self.assertEqual(rc_cli, 1)
        self.assertTrue(R6SpendLedger(led_path).halted)

        # 2. Named session removed, but unnamed [?] machine remains on U1 -> unhalt MUST REFUSE!
        self.cloud.named["u1"].clear()
        self.cloud.unnamed["u1"].add("m-s-mystery-1")
        res_unnamed = unhalt_ledger(ledger=R6SpendLedger(led_path), runner=self.cloud.run, allow_test_ledger=True)
        self.assertFalse(res_unnamed.ok)
        self.assertIn("unnamed_machine_still_listed:u1:m-s-mystery-1", res_unnamed.violations)
        self.assertTrue(R6SpendLedger(led_path).halted)

        # 3. `sessions` listing fails (503) -> unhalt MUST REFUSE!
        self.cloud.unnamed["u1"].clear()
        self.cloud.listing_mode = "fail"
        res_listfail = unhalt_ledger(ledger=R6SpendLedger(led_path), runner=self.cloud.run, allow_test_ledger=True)
        self.assertFalse(res_listfail.ok)
        self.assertTrue(any("sessions_listing_failed" in v for v in res_listfail.violations))
        self.assertTrue(R6SpendLedger(led_path).halted)

        # 4. Real subprocess runner forbids allow_test_ledger=True
        with self.assertRaises(R6BudgetExceededError):
            unhalt_ledger(ledger=R6SpendLedger(led_path), runner=None, allow_test_ledger=True)

    # --- V3 (b) Negative 7: balance-unchecked halt unhalt requires reviewer AND empty sessions ---
    def test_v3_b_negative_unhalt_balance_halt_requires_reviewer_and_empty_sessions(self) -> None:
        bal_path = self.tmp / "v3_unhalt_bal_neg.json"
        bal_led = R6SpendLedger(bal_path)
        bal_led.halt(
            "balance_unreadable_after:pool=U1:slot=u1",
            halt_details={"kinds": ["balance_unreadable"], "affected_slots": ["u1"], "unconfirmed_sessions": []},
        )

        # Missing or placeholder reviewer refused even when sessions is empty!
        for bad_rev in ("", "   ", "none", "auto", "bot", "unknown"):
            res = unhalt_ledger(
                ledger=R6SpendLedger(bal_path),
                runner=self.cloud.run,
                reviewed_by=bad_rev,
                allow_test_ledger=True,
            )
            self.assertFalse(res.ok, bad_rev)
            self.assertIn("balance_halt_reviewer_required", res.violations)
            self.assertTrue(R6SpendLedger(bal_path).halted)

        # PII in reviewer refused!
        res_pii = unhalt_ledger(
            ledger=R6SpendLedger(bal_path),
            runner=self.cloud.run,
            reviewed_by="alice" + "@gmail.com",
            allow_test_ledger=True,
        )
        self.assertFalse(res_pii.ok)
        self.assertIn("reviewer_pii_detected", res_pii.violations)
        self.assertTrue(R6SpendLedger(bal_path).halted)

        # Valid reviewer STILL refused if affected slot `sessions` is non-empty!
        self.cloud.named["u1"]["other-vm"] = "m-s-77"
        res_nonempty = unhalt_ledger(
            ledger=R6SpendLedger(bal_path),
            runner=self.cloud.run,
            reviewed_by="claude",
            allow_test_ledger=True,
        )
        self.assertFalse(res_nonempty.ok)
        self.assertIn("affected_slot_sessions_not_empty:u1", res_nonempty.violations)
        self.assertTrue(R6SpendLedger(bal_path).halted)

        # CLI without --reviewed-by exits 1 and keeps ledger halted!
        self.cloud.named["u1"].clear()
        with self.cloud.installed():
            out_cli = io.StringIO()
            with contextlib.redirect_stdout(out_cli):
                rc_cli = r6_gpu_queue.main(["unhalt", "--ledger", str(bal_path), "--allow-test-ledger"])
        self.assertEqual(rc_cli, 1)
        self.assertTrue(R6SpendLedger(bal_path).halted)

    # --- V3 field finding (#256): A100 --high-mem fallback to standard A100 strictly keeping FP64 lock ---
    def test_v3_fp64_a100_high_mem_fallback_to_standard_a100_keeps_fp64_lock(self) -> None:
        self.assertEqual(
            R6_SKU_COLAB_FLAG_CHAINS["a100"],
            (("--gpu", "A100", "--high-mem"), ("--gpu", "A100")),
        )
        # H100 unavailable AND A100 --high-mem unavailable, but standard A100 IS available on U1!
        self.cloud.unavailable = lambda slot, args: ("H100" in args) or ("--high-mem" in args)
        led = R6SpendLedger(receipts=[_go_pilot_receipt("GPU-2", units=5.0, utc_date="2026-12-30")])
        q = R6GpuQueue(
            state_dir=self.tmp / "q_a100_std",
            ledger=led,
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        rec = q.run_job_session(self._job("a100-std", lane="GPU-2", cu=9.0), slots=_healthy_slots(), utc_date=TEST_DAY)
        self.assertEqual(rec.compute_pool, "U1")
        self.assertEqual(rec.machine_type, "a100")
        self.assertTrue(rec.balance_checked)
        self.assertTrue(rec.teardown_confirmed)
        started_flags = [a for _, a in self.cloud.started()]
        self.assertEqual(len(started_flags), 3)
        self.assertIn("H100", started_flags[0])
        self.assertIn("A100", started_flags[1])
        self.assertIn("--high-mem", started_flags[1])
        self.assertIn("A100", started_flags[2])
        self.assertNotIn("--high-mem", started_flags[2])
        for fl in started_flags:
            for forbidden in ("G4", "L4", "T4", "V5E1", "V6E1"):
                self.assertNotIn(forbidden, fl)

    # --- V3 (c) Positive: complete pilot registration & prereg written into EVERY pilot receipt ---
    def test_v3_c_positive_complete_pilot_registration_written_into_full_and_minimal_receipts(self) -> None:
        reg = PilotRegistration(
            lane="GPU-2",
            question="Does 6D CartPole controller achieve 4/4 lift checks in <= 9 CU?",
            go_criterion="pilot_go_checks_passed >= 4.0",
            stop_criterion="pilot_go_checks_passed < 4.0 or > 10 CU",
            metric_name="pilot_go_checks_passed",
            comparison_op=">=",
            threshold=4.0,
            prereg_path="docs/research/2026-12-30_gpu2_fp64_pilot_prereg.md",
            prereg_commit="72d22d1",
        )
        self.cloud.on_exec = lambda s, a, i: (0, '__R6_RESULT_JSON__:{"pilot_go_checks_passed":4.0}\n')
        led_path = self.tmp / "v3_c_pos.json"
        led = R6SpendLedger(led_path)
        q = R6GpuQueue(
            state_dir=self.tmp / "q_v3_c_pos",
            ledger=led,
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        rec = q.run_job_session(
            self._job("gpu2-pilot-full", lane="GPU-2", cu=9.0, is_pilot=True, pilot_registration=reg),
            slots=_healthy_slots(),
            utc_date=TEST_DAY,
        )
        self.assertEqual(rec.verdict, "GO")
        self.assertEqual(rec.pilot_question, reg.question)
        self.assertEqual(rec.pilot_go_criterion, reg.go_criterion)
        self.assertEqual(rec.pilot_stop_criterion, reg.stop_criterion)
        self.assertEqual(rec.pilot_metric_name, "pilot_go_checks_passed")
        self.assertEqual(rec.pilot_comparison_op, ">=")
        self.assertEqual(rec.pilot_threshold, 4.0)
        self.assertEqual(rec.pilot_observed_value, 4.0)
        self.assertEqual(rec.pilot_prereg_path, "docs/research/2026-12-30_gpu2_fp64_pilot_prereg.md")
        self.assertEqual(rec.pilot_prereg_commit, "72d22d1")
        assert_valid_r6_receipt(rec)

        # Also check non-pilot minimal receipt path stays unaffected (positive control for minimal pilot-copy mutant)
        non_pilot_rec = _make_receipt(job_id="np-ok", lane="GPU-2", is_pilot=False, verdict="FAILED")
        assert_valid_r6_receipt(non_pilot_rec)

    # --- V3 (c) Negative 1: preflight/queue refuses any pilot missing required registration fields ---
    def test_v3_c_negative_incomplete_pilot_registration_refused_before_renting(self) -> None:
        base_reg = PilotRegistration(
            lane="GPU-2",
            question="Q?",
            go_criterion="m >= 4",
            stop_criterion="m < 4",
            metric_name="m",
            comparison_op=">=",
            threshold=4.0,
            prereg_path="docs/research/2026-12-30_gpu2_fp64_pilot_prereg.md",
            prereg_commit="72d22d1",
        )
        bad_regs = [
            dataclasses.replace(base_reg, question=""),
            dataclasses.replace(base_reg, go_criterion="   "),
            dataclasses.replace(base_reg, stop_criterion=""),
            dataclasses.replace(base_reg, metric_name=""),
            dataclasses.replace(base_reg, comparison_op=""),
            dataclasses.replace(base_reg, threshold=None),
            dataclasses.replace(base_reg, prereg_path="/etc/passwd"),
            dataclasses.replace(base_reg, prereg_path="../escape.md"),
            dataclasses.replace(base_reg, prereg_commit="uncommitted"),
        ]
        q = R6GpuQueue(
            state_dir=self.tmp / "q_v3_c_neg",
            ledger=R6SpendLedger(),
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        for idx, bad_reg in enumerate(bad_regs):
            with self.subTest(idx=idx, bad_reg=bad_reg):
                with self.assertRaises(R6PilotRequiredError):
                    q.run_job_session(
                        self._job(
                            f"bad-pilot-{idx}",
                            lane="GPU-2",
                            cu=9.0,
                            is_pilot=True,
                            pilot_registration=bad_reg,
                        ),
                        slots=_healthy_slots(),
                        utc_date=TEST_DAY,
                    )
        self.assertEqual(self.cloud.started(), [])

    # --- V3 (c) Negative 2: validate_r6_receipt rejects ANY pilot receipt (even STOP/NOT_RUN/FAILED) lacking pilot fields ---
    def test_v3_c_negative_pilot_receipt_missing_fields_rejected_on_all_verdicts_and_minimal_preserves_fields(self) -> None:
        reg = PilotRegistration(
            lane="GPU-2",
            question="Does CartPole lift pass 4/4 checks?",
            go_criterion="pilot_go_checks_passed >= 4.0",
            stop_criterion="pilot_go_checks_passed < 4.0",
            metric_name="pilot_go_checks_passed",
            comparison_op=">=",
            threshold=4.0,
            prereg_path="docs/research/2026-12-30_gpu2_fp64_pilot_prereg.md",
            prereg_commit="72d22d1",
        )
        # 1. Direct receipt validation: non-GO pilot receipts (STOP, NOT_RUN, FAILED, ABORTED) MUST still carry all 6 fields!
        for verdict in ("STOP", "NOT_RUN", "FAILED", "ABORTED"):
            for missing_field, bad_val in (
                ("pilot_question", ""),
                ("pilot_go_criterion", ""),
                ("pilot_stop_criterion", ""),
                ("pilot_metric_name", ""),
                ("pilot_comparison_op", ""),
                ("pilot_threshold", None),
            ):
                rec = _make_receipt(
                    job_id=f"inc-{verdict}-{missing_field}",
                    lane="GPU-2",
                    is_pilot=True,
                    units=0.5,
                    verdict=verdict,
                    pilot_question=reg.question,
                    pilot_go_criterion=reg.go_criterion,
                    pilot_stop_criterion=reg.stop_criterion,
                    pilot_metric_name=reg.metric_name,
                    pilot_comparison_op=reg.comparison_op,
                    pilot_threshold=reg.threshold,
                    result={"provision_unavailable": True} if verdict == "NOT_RUN" else {"m": 0.0},
                )
                doc = rec.to_dict()
                doc[missing_field] = bad_val
                errs = validate_r6_receipt(doc)
                self.assertTrue(
                    any("pilot_receipt_incomplete:" in e for e in errs),
                    (verdict, missing_field, errs),
                )

        # 2. End-to-end minimal receipt (e.g. worker prints PII in result JSON on a pilot):
        # booked minimal receipt MUST preserve all pilot registration & prereg fields!
        c_pii = FakeColab()
        c_pii.balances = {"u1": 5500.0, "u2": 2500.0, "u3": 2500.0}
        c_pii.on_transfer = lambda s, a: (1, "none")
        bad_p = "/home/" + "alice/leak.log"
        c_pii.on_exec = lambda s, a, i: (0, f'__R6_RESULT_JSON__:{{"pilot_go_checks_passed":4.0,"log":"{bad_p}"}}\n')
        p_led = self.tmp / "v3_c_min.json"
        l_min = R6SpendLedger(p_led)
        q_min = R6GpuQueue(
            state_dir=self.tmp / "q_v3_c_min",
            ledger=l_min,
            runner=c_pii.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(R6ReceiptValidationError):
            q_min.run_job_session(
                self._job("pilot-pii-min", lane="GPU-2", cu=9.0, is_pilot=True, pilot_registration=reg),
                slots=_healthy_slots(),
                utc_date=TEST_DAY,
            )
        saved = R6SpendLedger(p_led).receipts[-1]
        self.assertTrue(saved.is_pilot)
        self.assertEqual(saved.pilot_question, reg.question)
        self.assertEqual(saved.pilot_go_criterion, reg.go_criterion)
        self.assertEqual(saved.pilot_stop_criterion, reg.stop_criterion)
        self.assertEqual(saved.pilot_metric_name, reg.metric_name)
        self.assertEqual(saved.pilot_comparison_op, reg.comparison_op)
        self.assertEqual(saved.pilot_threshold, 4.0)
        self.assertEqual(saved.pilot_prereg_path, reg.prereg_path)
        self.assertEqual(saved.pilot_prereg_commit, reg.prereg_commit)

    # --- V3 (d) Positive & Negative: capacity unavailability records NOT_RUN (never FAILED/GO), keeps lane locked, preserves pilot fields ---
    def test_v3_d_positive_not_run_receipt_valid_and_normal_worker_failure_stays_failed(self) -> None:
        reg = PilotRegistration(
            lane="GPU-2",
            question="Does CartPole lift pass 4/4 checks?",
            go_criterion="pilot_go_checks_passed >= 4.0",
            stop_criterion="pilot_go_checks_passed < 4.0",
            metric_name="pilot_go_checks_passed",
            comparison_op=">=",
            threshold=4.0,
            prereg_path="docs/research/2026-12-30_gpu2_fp64_pilot_prereg.md",
            prereg_commit="72d22d1",
        )
        not_run_rec = _make_receipt(
            job_id="pilot-nr-ok",
            lane="GPU-2",
            is_pilot=True,
            units=0.5,
            verdict="NOT_RUN",
            pilot_question=reg.question,
            pilot_go_criterion=reg.go_criterion,
            pilot_stop_criterion=reg.stop_criterion,
            pilot_metric_name=reg.metric_name,
            pilot_comparison_op=reg.comparison_op,
            pilot_threshold=reg.threshold,
            result={"provision_unavailable": True},
        )
        assert_valid_r6_receipt(not_run_rec)

        # Normal non-zero worker exit (NOT capacity unavailability) stays FAILED!
        self.cloud.on_exec = lambda s, a, i: (1, "worker crashed")
        led = R6SpendLedger(self.tmp / "v3_d_pos.json")
        q = R6GpuQueue(
            state_dir=self.tmp / "q_v3_d_pos",
            ledger=led,
            runner=self.cloud.run,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        rec = q.run_job_session(
            self._job("pilot-crash", lane="GPU-2", cu=9.0, is_pilot=True, pilot_registration=reg),
            slots=_healthy_slots(),
            utc_date=TEST_DAY,
        )
        self.assertEqual(rec.verdict, "FAILED")
        self.assertFalse(led.has_passing_pilot("GPU-2"))

    def test_v3_d_negative_capacity_unavailable_records_not_run_with_pilot_fields_and_keeps_long_runs_locked(self) -> None:
        reg = PilotRegistration(
            lane="GPU-2",
            question="Does CartPole lift pass 4/4 checks?",
            go_criterion="pilot_go_checks_passed >= 4.0",
            stop_criterion="pilot_go_checks_passed < 4.0",
            metric_name="pilot_go_checks_passed",
            comparison_op=">=",
            threshold=4.0,
            prereg_path="docs/research/2026-12-30_gpu2_fp64_pilot_prereg.md",
            prereg_commit="72d22d1",
        )
        # 1. All GPUs unavailable across U1/U2/U3 with wait time (mirrors real gpu-2 Step-1 trial!)
        clk = [0.0]
        self.cloud.unavailable = lambda slot, args: True
        real_run = self.cloud.run

        def slow_unavail(cmd, **kwargs):
            words = [str(w) for w in cmd]
            if "new" in words:
                clk[0] += 45.0
            return real_run(cmd, **kwargs)

        led_path = self.tmp / "v3_d_unavail.json"
        led = R6SpendLedger(led_path)
        q = R6GpuQueue(
            state_dir=self.tmp / "q_v3_d_unavail",
            ledger=led,
            runner=slow_unavail,
            clock=lambda: clk[0],
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(R6QueueError):
            q.run_job_session(
                self._job("gpu2-pilot-cap", lane="GPU-2", cu=9.0, is_pilot=True, pilot_registration=reg),
                slots=_healthy_slots(),
                utc_date=TEST_DAY,
            )

        reloaded = R6SpendLedger(led_path)
        self.assertGreaterEqual(len(reloaded.receipts), 1)
        for rec in reloaded.receipts:
            self.assertEqual(rec.verdict, "NOT_RUN")
            self.assertNotEqual(rec.verdict, "FAILED")
            self.assertNotEqual(rec.verdict, "GO")
            self.assertTrue(rec.result.get("provision_unavailable"))
            self.assertTrue(rec.teardown_confirmed)
            self.assertTrue(rec.balance_checked)
            self.assertGreater(rec.units, 0.0)
            self.assertEqual(rec.pilot_question, reg.question)
            self.assertEqual(rec.pilot_go_criterion, reg.go_criterion)
            self.assertEqual(rec.pilot_stop_criterion, reg.stop_criterion)
            self.assertEqual(rec.pilot_metric_name, reg.metric_name)
            self.assertEqual(rec.pilot_comparison_op, reg.comparison_op)
            self.assertEqual(rec.pilot_threshold, 4.0)
            self.assertEqual(rec.pilot_prereg_path, reg.prereg_path)
            self.assertEqual(rec.pilot_prereg_commit, reg.prereg_commit)
        # Long runs MUST stay locked after NOT_RUN!
        self.assertFalse(reloaded.has_passing_pilot("GPU-2"))
        v_long = evaluate_r6_preflight(
            job=self._job("gpu2-long-after-not-run", lane="GPU-2", cu=15.0, is_pilot=False),
            slots=_healthy_slots(),
            ledger=reloaded,
            utc_date=TEST_DAY,
            allow_test_ledger=True,
        )
        self.assertFalse(v_long.ok)
        self.assertTrue(any("pilot_go_receipt_required" in v for v in v_long.violations))

        # 2. Zero-clock instant 503 across all accounts ALSO records a clean NOT_RUN receipt!
        p_zero = self.tmp / "v3_d_zero.json"
        l_zero = R6SpendLedger(p_zero)
        q_zero = R6GpuQueue(
            state_dir=self.tmp / "q_v3_d_zero",
            ledger=l_zero,
            runner=self.cloud.run,
            clock=lambda: 0.0,
            live_telemetry=False,
            allow_test_ledger=True,
        )
        with self.assertRaises(R6QueueError):
            q_zero.run_job_session(
                self._job("gpu2-pilot-zero", lane="GPU-2", cu=9.0, is_pilot=True, pilot_registration=reg),
                slots=_healthy_slots(),
                utc_date=TEST_DAY,
            )
        rel_zero = R6SpendLedger(p_zero)
        self.assertEqual(len(rel_zero.receipts), 1)
        self.assertEqual(rel_zero.receipts[0].verdict, "NOT_RUN")
        self.assertEqual(rel_zero.receipts[0].pilot_question, reg.question)
        self.assertFalse(rel_zero.has_passing_pilot("GPU-2"))

        # 3. Receipt validator rejects provision_unavailable with verdict FAILED, GO, COMPLETED, or STOP!
        for bad_verdict in ("FAILED", "GO", "COMPLETED", "STOP"):
            bad_doc = _make_receipt(
                job_id=f"bad-unavail-{bad_verdict}",
                lane="GPU-2",
                is_pilot=True,
                units=0.5,
                verdict=bad_verdict,
                pilot_question=reg.question,
                pilot_go_criterion=reg.go_criterion,
                pilot_stop_criterion=reg.stop_criterion,
                pilot_metric_name=reg.metric_name,
                pilot_comparison_op=reg.comparison_op,
                pilot_threshold=reg.threshold,
                result={"provision_unavailable": True, "pilot_go_checks_passed": 4.0},
            ).to_dict()
            errs = validate_r6_receipt(bad_doc)
            self.assertTrue(
                any("provision_unavailable_must_use_not_run_verdict" in e for e in errs),
                (bad_verdict, errs),
            )


if __name__ == "__main__":
    unittest.main()
