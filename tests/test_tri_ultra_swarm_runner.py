"""Zero-dependency unit & negative-control tests for `campaigns/tri_ultra_swarm_runner.py`."""
from __future__ import annotations

from dataclasses import replace
import unittest

from campaigns.colab_runner import SiblingSessionProtectionError
from campaigns.fleet_arbiter import (
    TENANT_PHYSPROOF,
    SlotPoolState,
    assert_cross_fleet_session_safe,
)
from campaigns.tri_ultra_swarm_runner import (
    DEFAULT_SWARM_JOBS,
    SWARM_HARD_CAP_CU,
    plan_swarm_wave,
    probe_live_dashboards,
    validate_swarm_job_fp64_sku,
)


def _healthy_slots() -> list[SlotPoolState]:
    return [
        SlotPoolState(slot="u1", authenticated=True, balance_cu=4980.11),
        SlotPoolState(slot="u2", authenticated=True, balance_cu=2492.38),
        SlotPoolState(slot="u3", authenticated=True, balance_cu=2499.11),
    ]


class TestTriUltraSwarmRunner(unittest.TestCase):
    def test_default_3pool_plan_valid_and_harvests_u1(self) -> None:
        plan = plan_swarm_wave(
            jobs=DEFAULT_SWARM_JOBS,
            slots=_healthy_slots(),
            max_swarm_cu=SWARM_HARD_CAP_CU,
            utc_date="2026-12-20",
        )
        self.assertTrue(plan["ok"], msg=f"violations={plan['violations']}")
        self.assertTrue(plan["fifo_harvest_active"])
        self.assertLessEqual(plan["total_estimated_cu"], SWARM_HARD_CAP_CU)
        self.assertGreater(plan["remaining_treasury_after_plan_cu"], 5500.0)
        pools = {j["compute_pool"] for j in plan["jobs"]}
        self.assertEqual(pools, {"U1", "U2", "U3"})
        # Track B strict FP64 job must land on U1 with H100
        u1_fp64 = [j for j in plan["jobs"] if j["job_id"] == "W1_U1_TRACK_B_FP64_BOED"][0]
        self.assertEqual(u1_fp64["chosen_slot"], "u1")
        self.assertEqual(u1_fp64["sku"], "h100")

    def test_fp64_on_g4_or_l4_rejected_fail_closed(self) -> None:
        bad_g4 = replace(DEFAULT_SWARM_JOBS[0], sku="g4", fallback_skus=("l4",))
        viols = validate_swarm_job_fp64_sku(bad_g4)
        self.assertTrue(
            any("fp64_sku_forbidden" in v for v in viols),
            msg=f"Expected fp64_sku_forbidden, got {viols}",
        )
        # Also verify fallback list cannot sneak a non-FP64 GPU past the guard
        bad_fb = replace(DEFAULT_SWARM_JOBS[0], sku="h100", fallback_skus=("g4", "cpu-highram"))
        viols_fb = validate_swarm_job_fp64_sku(bad_fb)
        self.assertTrue(any("fp64_sku_forbidden" in v for v in viols_fb))

    def test_swarm_cap_and_per_run_cap_enforced(self) -> None:
        over_run = replace(DEFAULT_SWARM_JOBS[1], estimated_cu=30.0)
        plan_run = plan_swarm_wave(
            jobs=(over_run,),
            slots=_healthy_slots(),
            max_swarm_cu=100.0,
            utc_date="2026-12-20",
        )
        self.assertFalse(plan_run["ok"])
        self.assertTrue(any("per_run_cap_exceeded" in v for v in plan_run["violations"]))

        plan_cap = plan_swarm_wave(
            jobs=DEFAULT_SWARM_JOBS,
            slots=_healthy_slots(),
            max_swarm_cu=50.0,
            utc_date="2026-12-20",
        )
        self.assertFalse(plan_cap["ok"])
        self.assertTrue(any("swarm_cap_exceeded" in v for v in plan_cap["violations"]))

    def test_sibling_preexisting_collision_and_stop_refused(self) -> None:
        plan = plan_swarm_wave(
            jobs=DEFAULT_SWARM_JOBS,
            slots=_healthy_slots(),
            max_swarm_cu=100.0,
            utc_date="2026-12-20",
            pre_existing_sessions_by_slot={"u1": ("exp-uv-fp64-u1-18d",)},
        )
        self.assertFalse(plan["ok"])
        self.assertTrue(any("collides_with_pre_existing_session" in v for v in plan["violations"]))
        with self.assertRaises(SiblingSessionProtectionError):
            assert_cross_fleet_session_safe(
                caller_tenant=TENANT_PHYSPROOF,
                target_session="pt-protopia-gpu-01",
                owned_sessions=("exp-uv-fp64-u1-18d",),
                pre_existing_sessions=("weakbsd-replay",),
            )

    def test_dry_run_dashboard_probe_zero_pii(self) -> None:
        res = probe_live_dashboards(dry_run=True)
        self.assertTrue(res["ok"])
        self.assertTrue(res["rooms"]["control"]["ok"])
        self.assertTrue(res["rooms"]["lab"]["ok"])


if __name__ == "__main__":
    unittest.main()
