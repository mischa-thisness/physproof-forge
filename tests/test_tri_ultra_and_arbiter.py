"""Unit & mutation-killing tests for Tri-Ultra + PT Protopia Fleet Arbiter & Nightly Orchestrator."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from campaigns.colab_runner import CliColabBackend, SiblingSessionProtectionError, is_protected_sibling_session
from campaigns.fleet_arbiter import (
    FleetSpendEntry,
    GpuLeaseState,
    SharedFleetLedger,
    SlotPoolState,
    TENANT_PHYSPROOF,
    TENANT_PT_PROTOPIA,
    assert_cross_fleet_session_safe,
    evaluate_local_gpu_lease,
    select_tri_ultra_slot,
)
from campaigns.nightly_orchestrator import (
    AUTONOMOUS_RSI_DEFAULT_ENABLED,
    NightShiftArmConfig,
    build_night_shift_plan,
)


class TestTriUltraFleetArbiter(unittest.TestCase):
    def _live_slots(
        self,
        u1: float = 4994.17,
        u2: float = 2500.0,
        u3: float = 2500.0,
        u1_active: tuple[str, ...] = ("physproof-gut-pci",),
        u2_active: tuple[str, ...] = (),
    ) -> tuple[SlotPoolState, ...]:
        return (
            SlotPoolState(slot="u1", authenticated=True, balance_cu=u1, active_sessions=u1_active, live_burn_cu_hr=0.26),
            SlotPoolState(slot="u2", authenticated=True, balance_cu=u2, active_sessions=u2_active),
            SlotPoolState(slot="u3", authenticated=True, balance_cu=u3),
        )

    def test_valid_tri_ultra_allocation_g4_q411_and_http503_failover(self) -> None:
        ledger = SharedFleetLedger()
        # 1. Non-FP64 Q4.11 CROWN BaB on G4 (96GB Blackwell) picks U1 first (FIFO harvest > 4,500 CU!)
        v1 = select_tri_ultra_slot(
            tenant=TENANT_PHYSPROOF,
            session_name="exp-ctrl-q411-g4-01",
            sku="g4",
            estimated_cu=10.05,
            slots=self._live_slots(),
            ledger=ledger,
            utc_date="2026-12-17",
            requires_fp64=False,
        )
        self.assertTrue(v1.ok, v1.violations)
        self.assertEqual(v1.chosen_slot, "u1")
        self.assertEqual(v1.compute_pool_badge, "U1")
        self.assertTrue(v1.fifo_harvest_active)
        self.assertAlmostEqual(v1.effective_daily_cap_cu, 220.0)

        # 2. Cross-slot HTTP 503 failover: if U1 is excluded due to stockout, automatically routes to U2/U3!
        v2 = select_tri_ultra_slot(
            tenant=TENANT_PHYSPROOF,
            session_name="exp-uv-fp64-a100-01",
            sku="a100",
            estimated_cu=11.77,
            slots=self._live_slots(),
            ledger=ledger,
            utc_date="2026-12-17",
            requires_fp64=True,
            excluded_slots=("u1",),
        )
        self.assertTrue(v2.ok, v2.violations)
        self.assertIn(v2.chosen_slot, {"u2", "u3"})

    def test_combined_5500_cu_reserve_floor_enforced(self) -> None:
        # Even if U2 alone has 1020 CU (>= 1000 per-slot floor), total < 5500 CU must fail closed!
        low_total_slots = (
            SlotPoolState(slot="u1", authenticated=True, balance_cu=3400.0),
            SlotPoolState(slot="u2", authenticated=True, balance_cu=1050.0),
            SlotPoolState(slot="u3", authenticated=True, balance_cu=1040.0),
        )
        v = select_tri_ultra_slot(
            tenant=TENANT_PHYSPROOF,
            session_name="exp-ctrl-low-total",
            sku="l4",
            estimated_cu=5.0,
            slots=low_total_slots,
            ledger=SharedFleetLedger(),
            utc_date="2026-12-17",
        )
        self.assertFalse(v.ok)
        self.assertTrue(any("tri_ultra_total_reserve_floor_breached" in x for x in v.violations), v.violations)

    def test_per_slot_reserve_floor_enforced_even_when_total_above_5500(self) -> None:
        # Total = 3499 + 1002 + 2500 = 7001 (> 5500), but preferred_slot='u2' with 5.0 CU breaches U2's 1000 CU floor!
        slots = self._live_slots(u1=3550.0, u2=1002.0, u3=2500.0)
        v = select_tri_ultra_slot(
            tenant=TENANT_PHYSPROOF,
            session_name="exp-ctrl-u2-floor",
            sku="l4",
            estimated_cu=5.0,
            slots=slots,
            ledger=SharedFleetLedger(),
            utc_date="2026-12-17",
            preferred_slot="u2",
        )
        self.assertFalse(v.ok)
        self.assertTrue(any("no_viable_slot_above_per_slot_floor" in x for x in v.violations), v.violations)

    def test_sustainable_165_cap_blocks_220_fifo_burst_when_no_slot_above_4500(self) -> None:
        # All slots <= 4,500 CU -> cap must be 165.0 CU/day (NOT 220.0 CU/day!)
        slots = self._live_slots(u1=4200.0, u2=2500.0, u3=2500.0)
        ledger = SharedFleetLedger(
            entries=[
                FleetSpendEntry("r1", "2026-12-17", "2026-12-17T01:00:00Z", TENANT_PHYSPROOF, "u1", "exp-ctrl-1", "g4", 110.0, "completed"),
                FleetSpendEntry("r2", "2026-12-17", "2026-12-17T02:00:00Z", TENANT_PT_PROTOPIA, "u2", "pt-nb09-1", "g4", 50.0, "completed"),
            ]
        )
        v = select_tri_ultra_slot(
            tenant=TENANT_PHYSPROOF,
            session_name="exp-ctrl-over-165",
            sku="l4",
            estimated_cu=10.0,  # 160 + 10 = 170 > 165 sustainable cap
            slots=slots,
            ledger=ledger,
            utc_date="2026-12-17",
        )
        self.assertFalse(v.ok)
        self.assertFalse(v.fifo_harvest_active)
        self.assertTrue(any("fleet_daily_cap_exceeded" in x for x in v.violations), v.violations)

    def test_pt_protopia_50cu_fair_share_reservation_prevents_starvation(self) -> None:
        # Sustainable 165 CU/day mode (no slot > 4500): PhysProof already spent 112 CU, PT Protopia spent 0 CU.
        # A 15 CU PhysProof request would push PhysProof to 127 CU, leaving only 38 CU (< 50 CU PT reservation)!
        slots = self._live_slots(u1=4400.0, u2=2500.0, u3=2500.0)
        ledger = SharedFleetLedger(
            entries=[
                FleetSpendEntry("r1", "2026-12-17", "2026-12-17T01:00:00Z", TENANT_PHYSPROOF, "u1", "exp-ctrl-1", "g4", 112.0, "completed"),
            ]
        )
        v_block = select_tri_ultra_slot(
            tenant=TENANT_PHYSPROOF,
            session_name="exp-ctrl-starve-pt",
            sku="a100",
            estimated_cu=15.0,
            slots=slots,
            ledger=ledger,
            utc_date="2026-12-17",
            requires_fp64=True,
            allow_idle_work_steal=False,
        )
        self.assertFalse(v_block.ok)
        self.assertTrue(any("sibling_fair_share_starvation" in x for x in v_block.violations), v_block.violations)

        # With explicit idle work-steal enabled when PT Protopia has 0 active VMs, 15 CU leaves 38 CU (>= 20 CU buffer) -> allowed!
        v_steal = select_tri_ultra_slot(
            tenant=TENANT_PHYSPROOF,
            session_name="exp-ctrl-steal-ok",
            sku="a100",
            estimated_cu=15.0,
            slots=slots,
            ledger=ledger,
            utc_date="2026-12-17",
            requires_fp64=True,
            allow_idle_work_steal=True,
        )
        self.assertTrue(v_steal.ok, v_steal.violations)

    def test_mutual_sibling_session_protection_blocks_stopping_pt_protopia(self) -> None:
        for pt_sess in ("pt-nb09-optix", "protopia-fluid-01", "nb10-hydro", "trailscan-02"):
            self.assertTrue(is_protected_sibling_session(pt_sess))
            with self.assertRaises(SiblingSessionProtectionError):
                assert_cross_fleet_session_safe(
                    caller_tenant=TENANT_PHYSPROOF,
                    target_session=pt_sess,
                    owned_sessions=(pt_sess,),
                )
        with self.assertRaises(SiblingSessionProtectionError):
            assert_cross_fleet_session_safe(
                caller_tenant=TENANT_PT_PROTOPIA,
                target_session="physproof-gut-pci",
                owned_sessions=("physproof-gut-pci",),
            )

    def test_fp64_rejects_g4_blackwell_while_allowing_a100_h100(self) -> None:
        v_bad = select_tri_ultra_slot(
            tenant=TENANT_PHYSPROOF,
            session_name="exp-uv-bad-g4",
            sku="g4",
            estimated_cu=10.05,
            slots=self._live_slots(),
            ledger=SharedFleetLedger(),
            requires_fp64=True,
        )
        self.assertFalse(v_bad.ok)
        self.assertTrue(any("fp64_sku_forbidden:g4" in x for x in v_bad.violations), v_bad.violations)

    def test_native_extreme_dual_host_lease_away_and_pt_cooperative_yield(self) -> None:
        # 1. User AWAY, 0 foreign VRAM -> grants Native Extreme 0xE0 175W on RTX 5090
        v_grant = evaluate_local_gpu_lease(
            tenant=TENANT_PHYSPROOF,
            requested_vram_gib=18.0,
            host_role="win_rtx5090_extreme",
            desk_presence_state="AWAY",
            foreign_interactive_vram_mib=0.0,
        )
        self.assertTrue(v_grant.ok, v_grant.reasons)
        self.assertEqual(v_grant.action, "GRANT_NATIVE_EXTREME")
        self.assertEqual(v_grant.power_mode, "native_extreme_0xe0")

        # 2. Apple Silicon High Power mode lease
        v_mac = evaluate_local_gpu_lease(
            tenant=TENANT_PHYSPROOF,
            requested_vram_gib=12.0,
            host_role="mac_high_power",
            desk_presence_state="AWAY",
        )
        self.assertTrue(v_mac.ok, v_mac.reasons)
        self.assertEqual(v_mac.power_mode, "macos_high_power")

        # 3. Active PT Protopia lease causes cooperative yield instead of NVML panic
        active_pt = GpuLeaseState(
            holder_tenant=TENANT_PT_PROTOPIA,
            holder_job_id="pt-taichi-01",
            allocated_vram_gib=14.0,
            expires_epoch_s=2000.0,
        )
        v_yield = evaluate_local_gpu_lease(
            tenant=TENANT_PHYSPROOF,
            requested_vram_gib=10.0,
            desk_presence_state="AWAY",
            current_lease=active_pt,
            now_epoch_s=1500.0,
        )
        self.assertFalse(v_yield.ok)
        self.assertEqual(v_yield.action, "YIELD_TO_SIBLING_LEASE")

    def test_desk_presence_present_and_foreign_vram_preempt_immediately(self) -> None:
        v_desk = evaluate_local_gpu_lease(
            tenant=TENANT_PHYSPROOF,
            requested_vram_gib=8.0,
            desk_presence_state="PRESENT",
        )
        self.assertFalse(v_desk.ok)
        self.assertEqual(v_desk.action, "PREEMPT_USER_AT_DESK")

        v_game = evaluate_local_gpu_lease(
            tenant=TENANT_PHYSPROOF,
            requested_vram_gib=8.0,
            desk_presence_state="AWAY",
            foreign_interactive_vram_mib=1024.0,
        )
        self.assertFalse(v_game.ok)
        self.assertEqual(v_game.action, "PREEMPT_FOREIGN_VRAM_PID")

    def test_shared_ledger_roundtrip_and_cli_slot_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fleet.json"
            led = SharedFleetLedger(p)
            led.append(
                FleetSpendEntry(
                    "r1",
                    "2026-12-17",
                    "2026-12-17T08:00:00Z",
                    TENANT_PHYSPROOF,
                    "u2",
                    "exp-metal-smt-01",
                    "l4",
                    2.33,
                    "completed",
                )
            )
            reloaded = SharedFleetLedger(p)
            self.assertEqual(len(reloaded.entries), 1)
            self.assertAlmostEqual(reloaded.day_slot_cu("2026-12-17", "u2"), 2.33)

        recorded_cmds: list[list[str]] = []

        def _fake_run(cmd: list[str], **_kw):
            recorded_cmds.append(cmd)
            import subprocess
            return subprocess.CompletedProcess(cmd, 0, stdout="Current balance: 2500.0 compute units\n", stderr="")

        backend = CliColabBackend(colab_bin="bitflux-colab.py", slot="u2", runner_fn=_fake_run)
        snap = backend.cloud_status()
        self.assertAlmostEqual(snap.treasury_cu_balance, 2500.0)
        self.assertIn("--slot", recorded_cmds[0])
        self.assertIn("u2", recorded_cmds[0])


class TestNightlyOrchestrator(unittest.TestCase):
    def _slots(self) -> tuple[SlotPoolState, ...]:
        return (
            SlotPoolState("u1", True, 4994.17, ("physproof-gut-pci",)),
            SlotPoolState("u2", True, 2500.0),
            SlotPoolState("u3", True, 2500.0),
        )

    def test_armed_bounded_6_track_night_shift_plan_succeeds(self) -> None:
        self.assertFalse(AUTONOMOUS_RSI_DEFAULT_ENABLED)
        plan = build_night_shift_plan(
            arm=NightShiftArmConfig(
                armed_by_human=True,
                max_episodes=24,
                max_total_cu=60.0,
                max_parallel_llm_workers_per_slot=2,
                desk_presence_state="AWAY",
            ),
            slots=self._slots(),
        )
        self.assertTrue(plan["ok"], plan["violations"])
        self.assertEqual(plan["kernel_authority"], 0)
        self.assertEqual(len(plan["tracks"]), 6)
        ready_ids = [t["track_id"] for t in plan["tracks"] if t["status"] == "READY"]
        self.assertEqual(len(ready_ids), 6)

    def test_unarmed_default_fails_closed_and_llm_fanout_capped(self) -> None:
        plan_unarmed = build_night_shift_plan(
            arm=NightShiftArmConfig(),  # default armed_by_human == False
            slots=self._slots(),
        )
        self.assertFalse(plan_unarmed["ok"])
        self.assertIn("unarmed_night_shift:autonomous_rsi_default_enabled_is_false", plan_unarmed["violations"])

        plan_fanout = build_night_shift_plan(
            arm=NightShiftArmConfig(armed_by_human=True, max_parallel_llm_workers_per_slot=5),
            slots=self._slots(),
        )
        self.assertFalse(plan_fanout["ok"])
        self.assertTrue(any("llm_worker_fanout_exceeds_quota_guard" in v for v in plan_fanout["violations"]))


if __name__ == "__main__":
    unittest.main()
