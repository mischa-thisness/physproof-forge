"""The wave 3 report keeps the margins fixed before the run, says what is not proved, and leaves missing measurements missing."""

from __future__ import annotations

import unittest

from campaigns.wave3_kernel_replay_loop import (
    PLANT_ORDER,
    PREREGISTERED_ETA_CBF_Q20,
    PREREGISTERED_ETA_CLF_Q20,
    SEARCH_MARGIN_Q20,
    build_lab_sweep_ctrl_payload,
    build_smoke_plant_bundle,
    build_wave3_u3_gpu_exporter_script,
    verify_plant_bundle_end_to_end,
)


class TestBurstF10Wave3Claims(unittest.TestCase):
    def test_report_and_payload_enforce_preregistered_margins_and_forward_invariance(self) -> None:
        bundle = build_smoke_plant_bundle("quadrotor3d12d")
        report = verify_plant_bundle_end_to_end(bundle)
        # The margins are fixed before search (no post-hoc tightening to the worst leaf).
        self.assertEqual(bundle.eta_clf_q20, PREREGISTERED_ETA_CLF_Q20)
        self.assertEqual(bundle.eta_cbf_q20, PREREGISTERED_ETA_CBF_Q20)
        self.assertEqual(bundle.eta_clf_q20, SEARCH_MARGIN_Q20)
        self.assertTrue(report["preregistered_contract_ok"])
        self.assertEqual(report["mutants"]["killed"], 5)
        self.assertEqual(report["mutants_killed_at_preregistered_margin"], 5)
        self.assertTrue(report["mutants"]["m5_tube_escape_killed"])
        # Every active (safe/ball) leaf passes both the slice containment and the transverse-tube check.
        self.assertTrue(report["forward_invariance_checked"])
        self.assertEqual(report["leaves_next_state_in_region"], report["leaves_safe"] + report["leaves_ball"])

        payload = build_lab_sweep_ctrl_payload(
            {"plants": {}}, dict.fromkeys(PLANT_ORDER, bundle), dict.fromkeys(PLANT_ORDER, report), lean_verified=False
        )
        self.assertIn("15/15 mutants killed", payload["phase"])
        self.assertIn("0 of", payload["phase"])
        self.assertIn("the transverse tube at margins fixed before the run", payload["readout"])
        self.assertIn("That the checker is right is not proved.", payload["readout"])
        self.assertNotIn("noetheron", payload["readout"])
        self.assertNotIn("3-kernel", payload["phase"])
        # A missing measurement stays missing.
        self.assertIsNone(payload["systems"]["maglev3d16d"]["deadstick_u0_div_pct"])

    def test_exporter_uses_preregistered_margins_with_no_posthoc_tightening(self) -> None:
        script = build_wave3_u3_gpu_exporter_script(
            sku_name="T4", cu_hr=1.0, cu_cap=1.0, max_hours=1.0, fallback_reason="", run_id="r", cegis_steps=1,
            remote_out_path="/tmp/out.json",
        )
        compile(script, "exporter", "exec")
        self.assertIn(f"ETA_CLF_PREREG = {PREREGISTERED_ETA_CLF_Q20}\n", script)
        self.assertIn(f"ETA_CBF_PREREG = {PREREGISTERED_ETA_CBF_Q20}\n", script)
        self.assertNotIn("eta_clf_tight", script)


if __name__ == "__main__":
    unittest.main()
