"""Unit & FakeColab tests for Round-6 GPU Queue, 6,200 CU Cap, Checkpoint/Resume & Pilot Gate."""
from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest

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
    R6_TOTAL_CU_CAP,
    R6_WORK_LANES,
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
    R6ReceiptValidationError,
    R6SpendLedger,
    R6TelemetryViolationError,
    SingleTelemetryStreamGuard,
    assert_safe_to_stop_r6_session,
    assert_valid_r6_receipt,
    build_r6_remote_wrapper_script,
    build_telemetry_spec,
    compute_canonical_sha256,
    evaluate_r6_preflight,
    inspect_slot_machines,
    load_checkpoint_state,
    make_r6_session_name,
    resolve_candidate_skus,
    save_checkpoint_state,
    select_r6_account_slot,
    validate_r6_receipt,
)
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


def _pilot_reg(lane: str = "GPU-4") -> PilotRegistration:
    return PilotRegistration(
        lane=lane,
        question="Does (5,10,5) layered sum match exact reference within 10 CU?",
        go_criterion="Exact match on (5,10,5) in <= 20 min on A100/H100",
        stop_criterion="Mismatch or > 10 CU required for pilot",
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
        )
        v1 = evaluate_r6_preflight(
            job=job_25_90,
            slots=_healthy_slots(u1=3525.0, u2=1000.0, u3=1000.0),
            ledger=day_ledger,
            utc_date=TEST_DAY,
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
                _make_receipt(job_id="t8", lane="reserve", units=550.0, utc_date="2026-12-28"),
                _make_receipt(job_id="t9", lane="GPU-1", units=1770.0, utc_date="2026-12-29"),
            ]
        )
        v2 = evaluate_r6_preflight(
            job=job_25_90,
            slots=_healthy_slots(),
            ledger=total_ledger,
            utc_date=TEST_DAY,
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
            ),
            slots=_healthy_slots(),
            ledger=g8_ledger,
            utc_date=TEST_DAY,
        )
        self.assertTrue(v3.ok, v3.violations)
        self.assertEqual(v3.projected_lane_cu, 50.0)

    def test_negative_total_cap_6200_exceeded_blocked(self) -> None:
        # Total spent = 6,180.0 (across prior days; GPU-1 has plenty of lane headroom left)
        ledger = R6SpendLedger(
            receipts=[
                _go_pilot_receipt("GPU-1", units=5.0, utc_date="2026-12-20"),
                _make_receipt(job_id="t1", lane="GPU-2", units=1200.0, utc_date="2026-12-21"),
                _make_receipt(job_id="t2", lane="GPU-3", units=800.0, utc_date="2026-12-22"),
                _make_receipt(job_id="t3", lane="GPU-4", units=600.0, utc_date="2026-12-23"),
                _make_receipt(job_id="t4", lane="GPU-5", units=500.0, utc_date="2026-12-24"),
                _make_receipt(job_id="t5", lane="GPU-6", units=500.0, utc_date="2026-12-25"),
                _make_receipt(job_id="t6", lane="GPU-7", units=200.0, utc_date="2026-12-26"),
                _make_receipt(job_id="t7", lane="GPU-8", units=50.0, utc_date="2026-12-27"),
                _make_receipt(job_id="t8", lane="reserve", units=550.0, utc_date="2026-12-28"),
                _make_receipt(job_id="t9", lane="GPU-1", units=1775.0, utc_date="2026-12-29"),
            ]
        )
        # Lane GPU-1 is 1780 + 20.01 = 1800.01? Keep lane below 1800 by putting 555 on reserve & 1770 on GPU-1 -> total=6180, GPU-1=1775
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
                _make_receipt(job_id="t8", lane="reserve", units=560.0, utc_date="2026-12-28"),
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
            ),
            slots=_healthy_slots(),
            ledger=ledger2,
            utc_date=TEST_DAY,
        )
        self.assertFalse(verdict.ok)
        self.assertTrue(any("r6_total_cu_cap_exceeded" in v for v in verdict.violations), verdict.violations)
        self.assertEqual(len(verdict.violations), 1)
        self.assertEqual(ledger.total_cu_spent(), 6180.0)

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
            ),
            slots=_healthy_slots(),
            ledger=ledger,
            utc_date=TEST_DAY,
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
            ),
            slots=_healthy_slots(),
            ledger=ledger,
            utc_date=TEST_DAY,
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
                ),
                slots=_healthy_slots(),
                ledger=ledger,
                utc_date=TEST_DAY,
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
        )
        v_blocked = evaluate_r6_preflight(
            job=job,
            slots=_healthy_slots(),
            ledger=ledger,
            utc_date=TEST_DAY,
        )
        self.assertFalse(v_blocked.ok)
        self.assertTrue(any("r6_daily_cu_cap_exceeded" in v for v in v_blocked.violations), v_blocked.violations)
        self.assertEqual(len(v_blocked.violations), 1)

        # Next UTC day passes cleanly
        v_next = evaluate_r6_preflight(
            job=job,
            slots=_healthy_slots(),
            ledger=ledger,
            utc_date=TEST_NEXT_DAY,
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
            allow_reserve_draw=False,
        )
        v_blocked = evaluate_r6_preflight(
            job=job_default,
            slots=_healthy_slots(),
            ledger=ledger,
            utc_date=TEST_DAY,
        )
        self.assertFalse(v_blocked.ok)
        self.assertTrue(any("r6_lane_ceiling_exceeded" in v for v in v_blocked.violations), v_blocked.violations)
        self.assertEqual(len(v_blocked.violations), 1)

        # Explicit reserve draw unlocks headroom from the 550 CU reserve row
        job_reserve = dataclasses.replace(job_default, allow_reserve_draw=True)
        v_ok = evaluate_r6_preflight(
            job=job_reserve,
            slots=_healthy_slots(),
            ledger=ledger,
            utc_date=TEST_DAY,
        )
        self.assertTrue(v_ok.ok, v_ok.violations)
        self.assertEqual(v_ok.effective_lane_ceiling_cu, 600.0)

        # Stopped lane unused ceiling also reallocates when reserve draw is enabled
        v_stopped = evaluate_r6_preflight(
            job=job_reserve,
            slots=_healthy_slots(),
            ledger=ledger,
            utc_date=TEST_DAY,
            stopped_lanes=("GPU-7",),
        )
        self.assertTrue(v_stopped.ok, v_stopped.violations)
        self.assertEqual(v_stopped.effective_lane_ceiling_cu, 800.0)


class TestR6ReservesPriorityAndConcurrency(unittest.TestCase):
    def test_positive_single_viable_slot_selected(self) -> None:
        # Pure positive control: U1 and U3 busy -> only U2 is selectable regardless of scan order or floors
        slots = _healthy_slots(u1=5000.0, u2=2000.0, u3=2000.0)
        chosen, viols = select_r6_account_slot(
            slots=slots, planned_cu=20.0, busy_slots=("u1", "u3")
        )
        self.assertEqual(chosen, "u2")
        self.assertEqual(viols, [])

    def test_negative_u1_first_priority_order_enforced(self) -> None:
        # U2 and U3 have MORE spendable CU than U1, yet U1 MUST be chosen first!
        slots = _healthy_slots(u1=3600.0, u2=3000.0, u3=3500.0)
        c1, v1 = select_r6_account_slot(slots=slots, planned_cu=25.0)
        self.assertEqual((c1, v1), ("u1", []))

        # Once U1 is busy, U2 MUST be chosen before U3 (even though U3 has more CU!)
        c2, v2 = select_r6_account_slot(slots=slots, planned_cu=25.0, busy_slots=("u1",))
        self.assertEqual((c2, v2), ("u2", []))

        # Once U1 and U2 are busy, U3 is chosen
        c3, v3 = select_r6_account_slot(slots=slots, planned_cu=25.0, busy_slots=("u1", "u2"))
        self.assertEqual((c3, v3), ("u3", []))

    def test_negative_total_reserve_5500_breach_blocked(self) -> None:
        # U1 is locally above 3500 (3525 - 25 = 3500), so ONLY the 5,500 total floor catches 5515 - 25 = 5490!
        slots = _healthy_slots(u1=3525.0, u2=1000.0, u3=990.0)
        chosen, viols = select_r6_account_slot(slots=slots, planned_cu=25.0)
        self.assertIsNone(chosen)
        self.assertTrue(any("total_reserve_floor_breached" in v for v in viols), viols)

        # Unauthenticated / unknown balances also fail closed
        unknown_slots = (
            SlotPoolState(slot="u1", authenticated=False, balance_cu=9000.0),
            SlotPoolState(slot="u2", authenticated=False, balance_cu=9000.0),
            SlotPoolState(slot="u3", authenticated=False, balance_cu=9000.0),
        )
        c_unk, v_unk = select_r6_account_slot(slots=unknown_slots, planned_cu=10.0)
        self.assertIsNone(c_unk)
        self.assertTrue(any("no_authenticated_slot_balances" in v for v in v_unk), v_unk)

    def test_negative_per_slot_reserve_3500_1000_1000_breach_blocked(self) -> None:
        # Total is 8510 (well above 5500), but U1 is 3510 - 25 = 3485 < 3500 -> U1 MUST be rejected!
        slots = _healthy_slots(u1=3510.0, u2=2500.0, u3=2500.0)
        chosen_only_u1, viols_u1 = select_r6_account_slot(
            slots=slots, planned_cu=25.0, excluded_slots=("u2", "u3")
        )
        self.assertIsNone(chosen_only_u1)
        self.assertTrue(any("slot_reserve_floor_breached" in v for v in viols_u1), viols_u1)

        # Without exclusions, U1 is skipped due to its 3500 floor and U2 is picked cleanly
        chosen_auto, viols_auto = select_r6_account_slot(slots=slots, planned_cu=25.0)
        self.assertEqual((chosen_auto, viols_auto), ("u2", []))

        # U2 floor 1,000 and U3 floor 1,000 also enforced individually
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

        # 1 GPU per account: busy u1 cannot get a second GPU even if u2/u3 excluded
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
        # Mixed list containing even one G4 or L4 for FP64 must fail closed
        with self.assertRaises(R6PrecisionLockError):
            resolve_candidate_skus(PRECISION_FP64, ("h100", "g4"))
        with self.assertRaises(R6PrecisionLockError):
            resolve_candidate_skus(PRECISION_FP64, ("a100", "l4"))

        # FP32 still rejects T4 and TPU
        for bad_fp32 in ("t4", "tpu-v6e", "cpu-highram"):
            with self.assertRaises(R6PrecisionLockError):
                resolve_candidate_skus(PRECISION_FP32, (bad_fp32,))

        # Remote wrapper builder also refuses FP64 on G4/L4
        job = R6JobSpec(job_id="w1", lane="GPU-4", title="fp64", precision=PRECISION_FP64)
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
            pilot_registration=_pilot_reg("GPU-4"),
        )
        v_pilot = evaluate_r6_preflight(
            job=pilot_job,
            slots=_healthy_slots(),
            ledger=empty_ledger,
            utc_date=TEST_DAY,
        )
        self.assertTrue(v_pilot.ok, v_pilot.violations)

        # Once pilot finishes with verdict == "GO" (<= 10 CU), long runs up to 25 CU/session unlock
        go_ledger = R6SpendLedger(receipts=[_go_pilot_receipt("GPU-4", units=10.0)])
        long_job = R6JobSpec(
            job_id="gpu4-long",
            lane="GPU-4",
            title="Layered order (6,12,6) full run",
            precision=PRECISION_FP64,
            estimated_cu_per_session=25.0,
            ttl_minutes=90,
            is_pilot=False,
        )
        v_long = evaluate_r6_preflight(
            job=long_job,
            slots=_healthy_slots(),
            ledger=go_ledger,
            utc_date=TEST_DAY,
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
        )
        # 1. No pilot at all
        v_none = evaluate_r6_preflight(
            job=long_job,
            slots=_healthy_slots(),
            ledger=R6SpendLedger(),
            utc_date=TEST_DAY,
        )
        self.assertFalse(v_none.ok)
        self.assertTrue(any("pilot_go_receipt_required" in v for v in v_none.violations), v_none.violations)
        self.assertEqual(len(v_none.violations), 1)

        # 2. Pilot existed but returned STOP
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
                )
            ]
        )
        v_stop = evaluate_r6_preflight(
            job=long_job, slots=_healthy_slots(), ledger=stop_ledger, utc_date=TEST_DAY
        )
        self.assertFalse(v_stop.ok)
        self.assertTrue(any("pilot_go_receipt_required" in v for v in v_stop.violations), v_stop.violations)

        # 3. Another lane's GO pilot does NOT unlock GPU-5
        other_lane_ledger = R6SpendLedger(receipts=[_go_pilot_receipt("GPU-4", units=5.0)])
        v_other = evaluate_r6_preflight(
            job=long_job, slots=_healthy_slots(), ledger=other_lane_ledger, utc_date=TEST_DAY
        )
        self.assertFalse(v_other.ok)
        self.assertTrue(any("pilot_go_receipt_required" in v for v in v_other.violations), v_other.violations)

    def test_negative_pilot_over_10_cu_or_unregistered_blocked(self) -> None:
        # Even when a GO pilot of 6.0 CU already exists, another pilot of 4.01 CU breaches 10.0 CU pilot cap!
        go_ledger = R6SpendLedger(receipts=[_go_pilot_receipt("GPU-4", units=6.0)])
        second_pilot_over = R6JobSpec(
            job_id="gpu4-pilot-2",
            lane="GPU-4",
            title="Second pilot pushing over 10 CU",
            precision=PRECISION_FP64,
            estimated_cu_per_session=4.01,
            ttl_minutes=20,
            is_pilot=True,
            pilot_registration=_pilot_reg("GPU-4"),
        )
        v_over = evaluate_r6_preflight(
            job=second_pilot_over,
            slots=_healthy_slots(),
            ledger=go_ledger,
            utc_date=TEST_DAY,
        )
        self.assertFalse(v_over.ok)
        self.assertTrue(any("pilot_cu_cap_exceeded" in v for v in v_over.violations), v_over.violations)
        self.assertEqual(len(v_over.violations), 1)

        # Single pilot > 10.0 CU also blocked
        big_pilot = R6JobSpec(
            job_id="gpu4-pilot-big",
            lane="GPU-4",
            title="Oversized pilot",
            precision=PRECISION_FP64,
            estimated_cu_per_session=10.01,
            ttl_minutes=45,
            is_pilot=True,
            pilot_registration=_pilot_reg("GPU-4"),
        )
        v_big = evaluate_r6_preflight(
            job=big_pilot, slots=_healthy_slots(), ledger=R6SpendLedger(), utc_date=TEST_DAY
        )
        self.assertFalse(v_big.ok)
        self.assertTrue(any("pilot_cu_cap_exceeded" in v for v in v_big.violations), v_big.violations)

        # Pilot missing registration criteria blocked
        unreg_pilot = R6JobSpec(
            job_id="gpu4-pilot-unreg",
            lane="GPU-4",
            title="Missing registration",
            precision=PRECISION_FP64,
            estimated_cu_per_session=5.0,
            ttl_minutes=20,
            is_pilot=True,
            pilot_registration=None,
        )
        v_unreg = evaluate_r6_preflight(
            job=unreg_pilot, slots=_healthy_slots(), ledger=R6SpendLedger(), utc_date=TEST_DAY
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

        # PII leak (email and local home path)
        bad_pii_email = {**base, "result": {"note": "contact " + "alice" + "@gmail.com"}}
        self.assertTrue(any("receipt_pii_detected" in e for e in validate_r6_receipt(bad_pii_email)))
        bad_pii_path = {**base, "result": {"path": "/home/" + "alice/secret"}}
        self.assertTrue(any("receipt_pii_detected" in e for e in validate_r6_receipt(bad_pii_path)))

        # Forbidden live balance key
        bad_bal = {**base, "result": {"balance_cu": 9999.0}}
        self.assertTrue(any("forbidden_key" in e for e in validate_r6_receipt(bad_bal)))

        # Claiming "proved" or nonzero kernel authority
        bad_proved = {**base, "epistemic_label": "proved"}
        self.assertTrue(any("invalid_epistemic_label" in e for e in validate_r6_receipt(bad_proved)))
        bad_ka = {**base, "kernel_authority": 1}
        self.assertTrue(any("nonzero_kernel_authority" in e for e in validate_r6_receipt(bad_ka)))

        # Duplicate telemetry stream count > 1
        bad_streams = {**base, "telemetry_streams_opened": 2}
        self.assertTrue(any("invalid_telemetry_stream_count" in e for e in validate_r6_receipt(bad_streams)))

        # FP64 receipt on G4
        bad_fp64 = {**base, "precision": PRECISION_FP64, "machine_type": "g4"}
        self.assertTrue(any("fp64_receipt_sku_violation" in e for e in validate_r6_receipt(bad_fp64)))

        # Missing required field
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

        # Unowned exp-r6-* session MUST be refused
        with self.assertRaises(R6ForeignSessionError):
            assert_safe_to_stop_r6_session(other_r6_name, owned_sessions=(owned_name,))

        # Pre-existing session MUST be refused even if passed in owned_sessions
        with self.assertRaises(R6ForeignSessionError):
            assert_safe_to_stop_r6_session(
                owned_name, owned_sessions=(owned_name,), pre_existing_sessions=(owned_name,)
            )

        # Protected sibling, legacy expedition, and unnamed endpoints MUST be refused
        for foreign in ("physproof", "rung2-pi-audit", "exp-c1-bell", "pt-sim", "m-s-1", "?"):
            with self.subTest(foreign=foreign):
                with self.assertRaises(R6ForeignSessionError):
                    assert_safe_to_stop_r6_session(foreign, owned_sessions=(owned_name, foreign))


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
                # Pilot run succeeds with verdict GO
                return 0, '__R6_RESULT_JSON__:{"verdict":"GO","matched_5_10_5":true}\n'
            if exec_calls == 2:
                # Long job session 0 checkpoints and asks to continue
                return 0, (
                    '__R6_RESULT_JSON__:{"verdict":"CHECKPOINTED","checkpoint_needed":true,"primes_done":2}\n'
                    '__R6_CHECKPOINT_JSON__:{"primes_done":2,"partial_mod":[17,29]}\n'
                )
            # Long job session 1 finishes after checkpoint upload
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
            clock_t[0] += 600.0  # 10 min per step
            return clock_t[0]

        queue = R6GpuQueue(
            state_dir=self.tmp / "queue_state",
            runner=spy_run,
            clock=fake_clock,
            live_telemetry=True,
        )

        # 1. Long run before pilot MUST fail closed with zero machines started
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

        # 2. Pre-registered pilot (<= 10 CU) runs on U1 H100, returns GO, stops cleanly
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

        # Verify ONLY the worker `exec` command omitted `--no-stream` (exactly 1 stream per run!)
        streaming_cmds = [c for c in raw_commands if "--no-stream" not in c and "status" not in c]
        self.assertEqual(len(streaming_cmds), 1)
        self.assertIn("exec", streaming_cmds[0])

        # 3. Multi-session long job automatically runs session 0 -> checkpoint -> upload -> session 1 -> completed!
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

        # FP64: H100 unavailable everywhere, A100 unavailable on U1 -> falls back to U2 A100 (NEVER G4/L4!)
        self.cloud.unavailable = lambda slot, args: ("H100" in args) or (slot == "u1" and "A100" in args)
        ledger = R6SpendLedger(receipts=[_go_pilot_receipt("GPU-4"), _go_pilot_receipt("GPU-1")])
        queue = R6GpuQueue(
            state_dir=self.tmp / "q_fallback",
            ledger=ledger,
            runner=self.cloud.run,
            live_telemetry=False,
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

        # FP32: H100, A100, G4 unavailable on U1 -> falls back to L4 on U1!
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
        self.assertEqual(started_gpus_fp32, ["H100", "A100", "G4", "L4"])
        self.assertEqual(self.cloud.running(), [])

    def test_idle_owned_machine_stopped_while_foreign_and_unnamed_only_reported(self) -> None:
        # Set up one idle owned exp-r6 machine, one foreign named machine, and one unnamed machine on U1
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

        queue = R6GpuQueue(state_dir=self.tmp / "q_idle", runner=self.cloud.run, live_telemetry=False)
        queue._owned_sessions["u1"][owned_name] = ps
        queue._pre_existing_sessions["u1"].add("physproof")

        reap = queue.reap_idle_machines()
        self.assertEqual(reap["stopped_idle_owned"], [f"u1:{owned_name}"])
        self.assertEqual(reap["foreign_named_reported"], {"u1": ["physproof"]})
        self.assertEqual(reap["unnamed_reported"], {"u1": ["m-s-unnamed"]})
        # Foreign and unnamed machines MUST remain running untouched!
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

    def test_hung_start_reports_unnamed_machine_and_stops_nothing_foreign(self) -> None:
        self.cloud.create_s = lambda slot, args: 10_000.0
        ledger = R6SpendLedger(receipts=[_go_pilot_receipt("GPU-4")])
        queue = R6GpuQueue(
            state_dir=self.tmp / "q_hang",
            ledger=ledger,
            runner=self.cloud.run,
            live_telemetry=False,
        )
        with self.assertRaises(MachineMayBeRunningError) as ctx:
            queue.run_job_session(
                R6JobSpec(job_id="hung-1", lane="GPU-4", title="Hung start", estimated_cu_per_session=15.0, ttl_minutes=60, commit="bc1e31c"),
                utc_date=TEST_DAY,
            )
        self.assertIn("m-s-1", str(ctx.exception))
        # Unnamed machine reported, NOT stopped, and only ONE start attempted!
        self.assertEqual(self.cloud.running(), ["u1:?m-s-1"])
        self.assertEqual(len(self.cloud.started()), 1)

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
        )
        with self.assertRaises(MachineMayBeRunningError):
            queue.run_job_session(
                R6JobSpec(job_id="failstop-1", lane="GPU-4", title="Fail stop", estimated_cu_per_session=15.0, ttl_minutes=60, commit="bc1e31c"),
                utc_date=TEST_DAY,
            )
        last = queue.ledger.receipts[-1]
        self.assertFalse(last.teardown_confirmed)
        self.assertEqual(last.verdict, "ABORTED")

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

        # Interrupted `new` still stops the newly started machine cleanly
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
                    ]
                )
            self.assertEqual(rc_pre, 0, out_pre.getvalue())
            self.assertTrue(json.loads(out_pre.getvalue())["ok"])

            out_insp = io.StringIO()
            with contextlib.redirect_stdout(out_insp):
                rc_insp = r6_gpu_queue.main(["inspect-machines", "--state-dir", str(self.tmp / "st")])
            self.assertEqual(rc_insp, 0)
            insp_doc = json.loads(out_insp.getvalue())
            self.assertEqual(insp_doc["u1"]["foreign_named"], ["physproof"])
            self.assertEqual(insp_doc["u2"]["unnamed_endpoints"], ["m-s-mystery"])

            out_sum = io.StringIO()
            with contextlib.redirect_stdout(out_sum):
                rc_sum = r6_gpu_queue.main(["summary", "--ledger", str(ledger_path)])
            self.assertEqual(rc_sum, 0)
            sum_doc = json.loads(out_sum.getvalue())
            self.assertEqual(sum_doc["total_cu_spent"], 5.0)
            self.assertTrue(sum_doc["lanes"]["GPU-4"]["pilot_go"])


if __name__ == "__main__":
    unittest.main()
