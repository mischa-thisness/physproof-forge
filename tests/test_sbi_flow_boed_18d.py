"""Zero-dependency unit & negative-control tests for `wave2/sbi_flow_boed_18d.py`."""
from __future__ import annotations

import copy
import unittest

from wave2.sbi_flow_boed_18d import (
    build_prospective_oed_commitment_bundle,
    build_sbi18d_class_c_pple_receipt,
    build_smoke_track_b_reports,
    validate_fp64_two_sampler_and_boed,
    validate_sbi18d_calibration_report,
)


class TestSbiFlowBoed18D(unittest.TestCase):
    def test_smoke_18d_calibration_fp64_and_oed_lock_pass(self) -> None:
        sbi, fp64 = build_smoke_track_b_reports()
        ok_s, errs_s = validate_sbi18d_calibration_report(sbi)
        self.assertTrue(ok_s, msg=f"sbi errs={errs_s}")
        ok_f, errs_f = validate_fp64_two_sampler_and_boed(fp64)
        self.assertTrue(ok_f, msg=f"fp64 errs={errs_f}")

        oed = build_prospective_oed_commitment_bundle(
            boed_rankings=fp64["ipm_boed_rankings"],
            pre_reg_timestamp_utc=1797790000,
            holdout_release_utc=1814400000,
        )
        self.assertTrue(oed["ok"])
        self.assertEqual(len(oed["commitment_sha256"]), 64)
        self.assertEqual(oed["mm0_coanchor"]["mmb_magic"], "MM0B")

        receipt = build_sbi18d_class_c_pple_receipt(
            sbi_report=sbi, fp64_report=fp64, oed_bundle=oed
        )
        self.assertTrue(receipt["ok"])
        self.assertGreater(receipt["pple_v1_bytes"], 0)

    def test_overconfident_ood_misspecification_rejected(self) -> None:
        sbi, _ = build_smoke_track_b_reports()
        bad = copy.deepcopy(sbi)
        bad["estimators"]["cfm_flow_matching"]["misspecification_gate"]["ood_exact_ll_rejection_rate"] = 0.42
        ok, errs = validate_sbi18d_calibration_report(bad)
        self.assertFalse(ok)
        self.assertTrue(
            any("ood_misspecification_gate_failed" in e for e in errs),
            msg=f"Expected ood_misspecification_gate_failed, got {errs}",
        )

    def test_physics_cross_check_that_did_not_run_is_refused(self) -> None:
        _, fp64 = build_smoke_track_b_reports()
        for key in ("smelli_global_obs", "max_dchi2_drift", "class_rd_dn0_mpc", "class_rd_dn030_mpc"):
            bad = copy.deepcopy(fp64)
            bad["smelli_class_audit"][key] = None
            _, errs = validate_fp64_two_sampler_and_boed(bad)
            self.assertEqual(errs, [f"physics_cross_check_not_run:{key}"])

    def test_class_c_mislabeling_as_class_a_rejected(self) -> None:
        sbi, _ = build_smoke_track_b_reports()
        bad = copy.deepcopy(sbi)
        bad["epistemic_class"] = "class_a_kernel_proved"
        ok, errs = validate_sbi18d_calibration_report(bad)
        self.assertFalse(ok)
        self.assertTrue(
            any("class_c_quarantine_violation" in e for e in errs),
            msg=f"Expected class_c_quarantine_violation, got {errs}",
        )

    def test_fp64_banned_sku_and_nonconverged_sampler_rejected(self) -> None:
        _, fp64 = build_smoke_track_b_reports()
        bad_sku = copy.deepcopy(fp64)
        bad_sku["allocated_sku"] = "g4"
        ok, errs = validate_fp64_two_sampler_and_boed(bad_sku)
        self.assertFalse(ok)
        self.assertTrue(any("fp64_sku_violation" in e for e in errs))

        bad_rhat = copy.deepcopy(fp64)
        bad_rhat["two_sampler"]["max_split_rhat"] = 1.18
        ok2, errs2 = validate_fp64_two_sampler_and_boed(bad_rhat)
        self.assertFalse(ok2)
        self.assertTrue(any("two_sampler_rhat_exceeded" in e for e in errs2))

    def test_retroactive_preregistration_timestamp_rejected(self) -> None:
        _, fp64 = build_smoke_track_b_reports()
        with self.assertRaises(ValueError):
            build_prospective_oed_commitment_bundle(
                boed_rankings=fp64["ipm_boed_rankings"],
                pre_reg_timestamp_utc=1820000000,
                holdout_release_utc=1814400000,
            )

    def test_u1_boed_script_uses_uncapped_real_smelli_wet_api_and_mutant_diagnostics(self) -> None:
        import ast
        from wave2.sbi_flow_boed_18d import build_u1_fp64_two_sampler_boed_script

        src = build_u1_fp64_two_sampler_boed_script(output_path="out.json", session_name="exp-uv-fp64-u1")
        ast.parse(src)
        self.assertIn('eft="WET", basis="flavio"', src)
        self.assertIn("fast_likelihood_quarks.yaml", src)
        self.assertIn("dchi2_whitened_fp64", src)
        self.assertIn("mutant_diagnostics", src)
        self.assertNotIn("* 0.1", src)
        self.assertNotIn("min(1.5", src)


if __name__ == "__main__":
    unittest.main()
