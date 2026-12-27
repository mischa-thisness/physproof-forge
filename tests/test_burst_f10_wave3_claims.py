"""The wave 3 report says what the leaf checks do not show."""

from __future__ import annotations

import unittest

from campaigns.wave3_kernel_replay_loop import (
    PLANT_ORDER,
    SEARCH_MARGIN_Q20,
    build_lab_sweep_ctrl_payload,
    build_smoke_plant_bundle,
    build_wave3_u3_gpu_exporter_script,
    verify_plant_bundle_end_to_end,
)


class TestBurstF10Wave3Claims(unittest.TestCase):
    def test_report_and_payload_name_the_limits(self) -> None:
        bundle = build_smoke_plant_bundle("quadrotor3d12d")
        report = verify_plant_bundle_end_to_end(bundle)
        # The tightened margin leaves the worst leaf no slack, so it kills mutants that the search margin does not.
        self.assertEqual(bundle.eta_clf_q20, -report["tightest_dv_ub_q20"])
        self.assertGreater(bundle.eta_clf_q20, SEARCH_MARGIN_Q20)
        self.assertEqual(report["mutants"]["killed"], 4)
        self.assertEqual(report["mutants_killed_at_search_margin"], 2)
        self.assertGreater(report["ibp_safe_pct_at_search_margin"], report["ibp_safe_pct"])
        # The leaf checks do not show that the next state stays in the region that the leaves cover.
        self.assertFalse(report["forward_invariance_checked"])
        self.assertLess(report["leaves_next_state_in_region"], report["leaves_safe"] + report["leaves_ball"])

        payload = build_lab_sweep_ctrl_payload(
            {"plants": {}}, dict.fromkeys(PLANT_ORDER, bundle), dict.fromkeys(PLANT_ORDER, report), lean_verified=False
        )
        self.assertIn("12/12 mutants killed (6/12 at the search margin)", payload["phase"])
        self.assertIn("does not prove that later states stay", payload["readout"])
        # A missing measurement stays missing.
        self.assertIsNone(payload["systems"]["maglev3d16d"]["deadstick_u0_div_pct"])

    def test_exporter_uses_the_same_search_margin(self) -> None:
        script = build_wave3_u3_gpu_exporter_script(
            sku_name="T4", cu_hr=1.0, cu_cap=1.0, max_hours=1.0, fallback_reason="", run_id="r", cegis_steps=1,
            remote_out_path="/tmp/out.json",
        )
        compile(script, "exporter", "exec")
        self.assertIn(f"eta_clf_init = {SEARCH_MARGIN_Q20}\n", script)


if __name__ == "__main__":
    unittest.main()
