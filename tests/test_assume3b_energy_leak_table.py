"""Unit tests for ASSUME-3b energy-leak-into-Lambda budget and published-limit table."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
import tempfile
import unittest

from campaigns.assume3b_energy_leak_table import (
    ALLOWED_SECTORS,
    CUTOFF_REDSHIFTS,
    JPS_2016_PLANCK2015,
    PLANCK_2018_BASELINE,
    CandidateBVerdict,
    PublishedBound,
    build_opened_published_bounds,
    csl_heating_rate_s_inv,
    dual_integrate_sector,
    main,
    run_campaign,
    validate_bound_provenance,
    validate_cosmology_params,
    validate_cutoff_redshift,
    validate_five_question_verdict,
    validate_integrator_parity,
    validate_model_independence_flag,
    validate_sign_convention,
    verify_analytic_benchmarks,
    verify_planted_signal_controls,
)


class TestAssume3bEnergyLeakTable(unittest.TestCase):
    def test_positive_baseline_campaign_and_parity(self) -> None:
        res = run_campaign(simpson_steps=1000, gl4_panels=250, include_sensitivity=False)
        self.assertEqual(res["schema"], "physproof-assume3b-energy-leak/v1")
        self.assertEqual(res["epistemic_status"], "computed_not_proved")
        self.assertEqual(res["kernel_authority"], 0)
        self.assertTrue(res["verification"]["analytic_benchmarks"]["all_passed"])
        self.assertTrue(res["verification"]["planted_signal_controls"]["all_passed"])
        self.assertLess(res["verification"]["max_integrator_rel_diff"], 1.0e-6)
        self.assertTrue(res["verification"]["integrator_target_met_1e_6"])

        # Planck 2018 age sanity check (13.797 +/- 0.023 Gyr in arXiv:1807.06209 Table 1)
        self.assertAlmostEqual(res["baseline_cosmology"]["computed_age_gyr"], 13.795, delta=0.02)

        # Every bound must explicitly carry model_independent=False and opened arXiv citations
        bounds = res["published_mechanism_bounds"]
        self.assertGreaterEqual(len(bounds), 10)
        for entry in bounds:
            self.assertFalse(entry["model_independent"])
            self.assertGreaterEqual(len(entry["citations"]), 1)
            if entry["energy_flow"] == "gain":
                self.assertLessEqual(entry["reference_signed_share"], 0.0)
                self.assertEqual(entry["reference_outcome"], "excluded_wrong_sign")
            else:
                self.assertGreaterEqual(entry["reference_signed_share"], 0.0)

        # Candidate B verdict must fail at Q3
        self.assertEqual(res["candidate_b_verdict"]["status"], "fails_at_Q3")
        self.assertEqual(res["candidate_b_verdict"]["failed_question"], 3)

    def test_analytic_benchmarks_and_planted_controls(self) -> None:
        analytic = verify_analytic_benchmarks()
        self.assertTrue(analytic["all_passed"])
        self.assertLess(analytic["max_rel_err"], 1.0e-10)
        self.assertEqual(len(analytic["cases"]), 5)

        planted = verify_planted_signal_controls(PLANCK_2018_BASELINE)
        self.assertTrue(planted["all_passed"])
        self.assertAlmostEqual(planted["zero_leak_share"], 0.0, places=15)
        self.assertAlmostEqual(planted["planted_loss_share"], 1.0, places=12)
        self.assertAlmostEqual(planted["planted_gain_share"], -1.0, places=12)

    def test_full_resolution_jps_replication_and_sector_numbers(self) -> None:
        res = run_campaign()
        self.assertLess(res["verification"]["max_integrator_rel_diff"], 1.0e-9)

        # Direct replication of Josset-Perez-Sudarsky arXiv:1604.04183 Eq. (10) & Eq. (13)
        jps = res["jps_1604_04183_replication"]
        self.assertAlmostEqual(jps["eq10_baryons_zh_7e11_numerical_s_inv"] / 4.3e-31, 1.0065, places=3)
        self.assertAlmostEqual(jps["eq13_photons_cs_zdec_1100_md_approx_s_inv"] / 6.0e-19, 1.071, places=2)

        # Baseline Planck 2018 baryons at z_hadron = 7e11 -> ~4.16e-31 s^-1
        xi_b_zh = res["sector_xi_needed"]["baryons"]["z_hadron"]["xi_needed_s_inv"]
        self.assertGreater(xi_b_zh, 4.10e-31)
        self.assertLess(xi_b_zh, 4.22e-31)

        # White-noise coherent CSL (arXiv:2202.01343) has wrong sign and ~3.94% magnitude at z_hadron
        by_id = {e["bound_id"]: e for e in res["published_mechanism_bounds"]}
        csl = by_id["baryons_csl_white_coherent"]
        self.assertFalse(csl["sign_matches_positive_lambda"])
        self.assertAlmostEqual(csl["reference_signed_share"], -0.0394, places=3)

        # Causal-set photon diffusion (arXiv:0810.5591) at z_rec = 1100: ~0.14% endothermic, ~0.27% exo mag
        pcs = by_id["photons_causal_set_endothermic"]
        self.assertTrue(pcs["sign_matches_positive_lambda"])
        self.assertAlmostEqual(pcs["reference_signed_share"], 0.00143, places=4)
        pcs_exo = by_id["photons_causal_set_exothermic_mag"]
        self.assertFalse(pcs_exo["sign_matches_positive_lambda"])
        self.assertAlmostEqual(pcs_exo["reference_abs_share"], 0.00271, places=4)

        # Dark matter & neutrinos remain open for constant-rate leaks
        self.assertEqual(by_id["dm_dcdm_eftofboss_lifetime"]["reference_outcome"], "open_permits_100pct_lambda")
        self.assertEqual(by_id["neutrinos_planck_neff_disappearance"]["reference_outcome"], "open_permits_100pct_lambda")
        # Late-time unimodular step (arXiv:2211.07424) is tightly constrained (< 3%)
        self.assertLess(by_id["dm_unimodular_late_step"]["reference_abs_share"], 0.035)

        # Verify monotonicity in z_max: larger cutoff -> smaller xi_needed
        for sec in ALLOWED_SECTORS:
            xis = [res["sector_xi_needed"][sec][k]["xi_needed_s_inv"] for k, _, _ in CUTOFF_REDSHIFTS]
            for i in range(len(xis) - 1):
                self.assertGreater(xis[i], xis[i + 1])

    def test_csl_heating_rate_conversion(self) -> None:
        # Adler arXiv:quant-ph/0605072 Eq. (12): for GRW lambda=1e-16 s^-1, r_C=1e-7 m -> lambda/r_C^2 = 1e-2
        xi_grw = csl_heating_rate_s_inv(1.0e-2)
        self.assertAlmostEqual(xi_grw, 3.317e-34, delta=1.0e-36)
        with self.assertRaises(ValueError):
            csl_heating_rate_s_inv(-1.0)

    def test_cli_writes_deterministic_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "out1.json"
            p2 = Path(td) / "out2.json"
            rc1 = main(["--json-out", str(p1), "--simpson-steps", "1000", "--gl4-panels", "250"])
            rc2 = main(["--json-out", str(p2), "--simpson-steps", "1000", "--gl4-panels", "250"])
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            raw1 = p1.read_text(encoding="utf-8")
            raw2 = p2.read_text(encoding="utf-8")
            self.assertEqual(raw1, raw2)
            parsed = json.loads(raw1)
            self.assertEqual(parsed["kernel_authority"], 0)

    # ------------------------------------------------------------------
    # Negative Tests for Every Fail-Closed Guard (paired with GuardMutants)
    # ------------------------------------------------------------------
    def test_negative_physical_parameters_rejected(self) -> None:
        bad_h0 = dataclasses.replace(PLANCK_2018_BASELINE, h0_km_s_mpc=0.0)
        with self.assertRaises(ValueError):
            validate_cosmology_params(bad_h0)

        bad_nan_h0 = dataclasses.replace(PLANCK_2018_BASELINE, h0_km_s_mpc=math.nan)
        with self.assertRaises(ValueError):
            validate_cosmology_params(bad_nan_h0)

        bad_ol = dataclasses.replace(PLANCK_2018_BASELINE, omega_lambda=1.2)
        with self.assertRaises(ValueError):
            validate_cosmology_params(bad_ol)

        with self.assertRaises(ValueError):
            validate_cutoff_redshift(0.0)
        with self.assertRaises(ValueError):
            validate_cutoff_redshift(-10.0)
        with self.assertRaises(ValueError):
            validate_cutoff_redshift(math.inf)

    def test_negative_integrator_parity_discrepancy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_integrator_parity(1.0, 1.0001, max_rel_diff=1.0e-5, label="synthetic_mismatch")
        # Sanity check that tiny discrepancy passes
        diff = validate_integrator_parity(1.0, 1.0 + 1.0e-9, max_rel_diff=1.0e-5, label="ok")
        self.assertLess(diff, 1.0e-8)

    def test_negative_missing_or_invalid_citation_rejected(self) -> None:
        valid = build_opened_published_bounds(PLANCK_2018_BASELINE)[0]
        no_cite = dataclasses.replace(valid, citations=())
        with self.assertRaises(ValueError):
            validate_bound_provenance(no_cite)

        bad_cite = dataclasses.replace(valid, citations=("unverified-memory-citation",))
        with self.assertRaises(ValueError):
            validate_bound_provenance(bad_cite)

        no_mech = dataclasses.replace(valid, mechanism="   ")
        with self.assertRaises(ValueError):
            validate_bound_provenance(no_mech)

    def test_negative_model_independent_conflation_rejected(self) -> None:
        valid = build_opened_published_bounds(PLANCK_2018_BASELINE)[0]
        conflated = dataclasses.replace(valid, model_independent=True)
        with self.assertRaises(ValueError):
            validate_model_independence_flag(conflated)

    def test_negative_sign_conflation_rejected(self) -> None:
        bounds = build_opened_published_bounds(PLANCK_2018_BASELINE)
        gain_bound = next(b for b in bounds if b.energy_flow == "gain")
        loss_bound = next(b for b in bounds if b.energy_flow == "loss")

        # Counting an energy-gain / heating mechanism (e.g. CSL) as positive Lambda growth must fail
        with self.assertRaises(ValueError):
            validate_sign_convention(gain_bound, +0.0394)

        # Counting an energy-loss mechanism as negative Lambda growth must fail
        with self.assertRaises(ValueError):
            validate_sign_convention(loss_bound, -0.0014)

    def test_negative_free_constant_pass_verdict_rejected(self) -> None:
        bogus_pass = CandidateBVerdict(
            candidate="B",
            status="passes",
            failed_question=None,
            one_line_verdict="bogus pass",
            questions={},
        )
        with self.assertRaises(ValueError):
            validate_five_question_verdict(bogus_pass, max_cutoff_span_ratio=1.0e12)

    def test_jps_preset_validates_and_integrates(self) -> None:
        validate_cosmology_params(JPS_2016_PLANCK2015)
        r = dual_integrate_sector("baryons", 7.0e11, JPS_2016_PLANCK2015, simpson_steps=2000, gl4_panels=500)
        self.assertLess(r["integrator_rel_diff"], 1.0e-8)


if __name__ == "__main__":
    unittest.main()
