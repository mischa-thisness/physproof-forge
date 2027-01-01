"""Unit tests and positive/negative guard controls for ASSUME-4b (`campaigns/cq_gravity_window.py`).

Pure Python stdlib only (`unittest`). Every one of the 8 fail-closed guards in
`campaigns/cq_gravity_window.py` has a dedicated positive control (exercising valid
data through the exact guarded function) and negative control (killed by
`guards/guard_mutation.py`).
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from campaigns import cq_gravity_window as cq


class TestCQGravityWindowComputation(unittest.TestCase):
    """End-to-end deterministic recomputation, Table I audit, models, sensitivities, and cross-checks."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.receipt = cq.build_campaign_receipt()
        cls.raw = cls.receipt["raw_computed_output"]

    def test_deterministic_receipt_and_sha256_reproducibility(self) -> None:
        receipt2 = cq.build_campaign_receipt()
        self.assertEqual(self.receipt["raw_output_sha256"], receipt2["raw_output_sha256"])
        self.assertEqual(len(self.receipt["raw_output_sha256"]), 64)
        self.assertEqual(self.receipt["kernel_authority"], 0)
        self.assertEqual(self.receipt["evidence_class"], "C")
        self.assertEqual(self.receipt["epistemic_status"], "computed_not_proved")
        self.assertEqual(self.receipt["compute_units_used"], 0.0)
        self.assertEqual(self.receipt["preregistration_plan_path"], cq.PREREG_PLAN_PATH)
        self.assertEqual(self.receipt["preregistration_commit_sha"], cq.PREREG_COMMIT_SHA)

    def test_all_46_table1_rows_and_prr_vs_arxiv_edition_audit(self) -> None:
        ts = self.raw["table1_summary"]
        self.assertEqual(ts["total_experiments"], 46)
        self.assertEqual(ts["direct_earth_modern_count"], 41)
        self.assertEqual(ts["differential_or_off_earth_count"], 4)
        self.assertEqual(ts["cavendish_baseline_count"], 1)
        self.assertEqual(ts["best_direct_earth"], "Gisler '22")
        self.assertEqual(ts["best_all_incl_differential"], "Asenbaum '17")
        # Zero >2% FOM discrepancies across all 46 PRR 6, 033076 rows
        self.assertEqual(ts["prr_fom_audit_flagged_ids"], [])
        # PRR updated Monteiro '20 N, leaving only Cavendish 1798 order-of-magnitude benchmark flagged vs molar mass
        self.assertEqual(ts["prr_n_molar_flagged_ids"], ["cavendish_1798"])
        self.assertIn("monteiro_20", ts["arxiv_v1_n_molar_flagged_ids"])

        diff = self.raw["sensitivities"]["prr_vs_arxiv_edition_diff"]
        self.assertEqual(diff["only_changed_row"], "Monteiro '20")
        self.assertAlmostEqual(diff["prr_2024_fom"], 24.6, places=1)
        self.assertAlmostEqual(diff["arxiv_v1_fom"], 197.0, places=1)
        self.assertAlmostEqual(diff["recomputed_prr_fom"], 24.6721, delta=1e-3)

    def test_dual_formula_parity_under_1e_10(self) -> None:
        summary = self.raw["dual_formula_summary"]
        self.assertGreaterEqual(summary["total_checks"], 115)
        self.assertLess(summary["max_rel_diff"], cq.DUAL_FORMULA_MAX_REL_DIFF)

    def test_model_verdicts_and_surviving_windows(self) -> None:
        by_model = {m["model_id"]: m for m in self.raw["model_evaluations"]}
        # Excluded ultra-local continuous models
        self.assertEqual(by_model["V1a"]["verdict"], "excluded")
        self.assertEqual(by_model["V1b"]["verdict"], "excluded")
        self.assertLess(by_model["V1b"]["decades_cavendish"], -30.0)
        self.assertLess(by_model["V1b"]["decades_direct_earth"], -45.0)

        # Ultra-local discrete jump: published scale vs exact SI nucleon scale
        self.assertEqual(
            by_model["V2_published_scale"]["verdict"],
            "conditionally_excluded_if_differential_valid",
        )
        self.assertAlmostEqual(by_model["V2_published_scale"]["decades_cavendish"], 24.0, places=6)
        self.assertAlmostEqual(by_model["V2_published_scale"]["decades_direct_earth"], 9.473, delta=0.01)
        self.assertLess(by_model["V2_published_scale"]["decades_all_incl_diff"], 0.0)

        self.assertEqual(by_model["V2_exact_si_nucleon"]["verdict"], "survives_window_open")
        self.assertGreater(by_model["V2_exact_si_nucleon"]["decades_all_incl_diff"], 1.0)

        # Non-local continuous (Diosi-Penrose / Laplacian): published scale survives in both subsets
        self.assertEqual(by_model["V3_published_scale"]["verdict"], "survives_window_open")
        self.assertAlmostEqual(by_model["V3_published_scale"]["decades_cavendish"], 26.0, places=6)
        self.assertAlmostEqual(by_model["V3_published_scale"]["decades_direct_earth"], 11.473, delta=0.01)
        self.assertAlmostEqual(by_model["V3_published_scale"]["decades_all_incl_diff"], 1.383, delta=0.01)

        # Exact SI at 1 fm shifts V3 to conditional (re-opens at material nuclear radius)
        self.assertEqual(
            by_model["V3_exact_si_1fm"]["verdict"],
            "conditionally_excluded_if_differential_valid",
        )

        # Relativistic / localized / GPSL / two-oscillator models stay cleanly quarantined
        for ext_id in (
            "V4a_matter_localized_laplacian_phi",
            "V4b_relativistic_covariant_3p1",
            "V4c_gpsl_discrete_jump_stable_vacuum",
            "V4d_resonant_two_oscillator_subclass",
        ):
            self.assertEqual(by_model[ext_id]["verdict"], "model_outside_fom_scope")

    def test_smearing_and_coherence_sensitivities(self) -> None:
        sweep = self.raw["sensitivities"]["r_n_smearing_sweep"]
        self.assertEqual(len(sweep), 7)
        # Moving from 1 fm to 10 fm widens V2 by exactly 4 decades and V3 by exactly 3 decades
        r1 = sweep[0]
        r10 = sweep[3]
        self.assertAlmostEqual(
            r10["v2_gisler_mavg_decades_vs_1e_25"] - r1["v2_gisler_mavg_decades_vs_1e_25"],
            4.0,
            places=6,
        )
        self.assertAlmostEqual(
            r10["v3_gisler_decades_vs_1e_35"] - r1["v3_gisler_decades_vs_1e_35"],
            3.0,
            places=6,
        )

        # Pedalino '25 172 kDa Na tightens V2 lower bound by ~35.1x (1.55 decades) over Gerlich '11
        coh = {c["benchmark_id"]: c for c in self.raw["sensitivities"]["coherence_lower_bound_updates"]}
        ped = coh["pedalino_25_na172kda"]
        self.assertTrue(ped["center_of_mass_superposition"])
        self.assertAlmostEqual(ped["v2_tightening_factor_over_gerlich"], 35.09, delta=0.2)
        self.assertAlmostEqual(ped["v2_direct_gisler_decades_pub_scale"], 7.93, delta=0.02)
        # Bild '23 must stay flagged as NOT center-of-mass translation
        self.assertFalse(coh["bild_23_hbar_caveat"]["center_of_mass_superposition"])

    def test_thermal_floors_and_assume4a_assume6_crosschecks(self) -> None:
        gis_th = self.raw["thermal_and_closure_targets"]["thermal_benchmarks"]["gisler_22"]
        self.assertTrue(gis_th["thermally_limited"])
        self.assertAlmostEqual(gis_th["measured_over_thermal_fom_ratio"], 1.061, delta=0.02)

        # ASSUME-4a witnesses: saturating ratio == 1.0, subthreshold == 0.5
        witnesses = self.raw["crosschecks"]["assume4a_normalization_reconciliation"]["witnesses"]
        self.assertEqual(len(witnesses), 3)
        for w in witnesses:
            self.assertAlmostEqual(w["saturating_ratio_rhs_over_lhs"], 1.0, places=10)
            self.assertAlmostEqual(w["subthreshold_ratio_rhs_over_lhs"], 0.5, places=10)

        # ASSUME-6 parity
        a6 = self.raw["crosschecks"]["assume6_candidate_d_alignment"]
        self.assertTrue(a6["all_five_scalars_exact_parity"])
        self.assertAlmostEqual(a6["gisler22_fom_m2_s3"], 0.29729, delta=1e-4)
        self.assertAlmostEqual(a6["direct_improvement_decades_over_cavendish"], 14.5268, delta=1e-3)

        # Synthetic positive/negative controls
        self.assertTrue(self.raw["synthetic_controls"]["all_controls_passed"])

    def test_cli_json_and_out_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_file = Path(td) / "receipt.json"
            proc = subprocess.run(
                [sys.executable, "-m", "campaigns.cq_gravity_window", "--json", "--out", str(out_file)],
                capture_output=True,
                text=True,
                check=True,
            )
            parsed_stdout = json.loads(proc.stdout)
            parsed_file = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(parsed_stdout["raw_output_sha256"], self.receipt["raw_output_sha256"])
            self.assertEqual(parsed_file["raw_output_sha256"], self.receipt["raw_output_sha256"])


class TestCQGravityWindowGuards(unittest.TestCase):
    """Dedicated positive & negative controls for all 8 fail-closed guards (guard_mutation targets)."""

    # --- Positive controls (must STILL PASS under every single guard mutation) ---

    def test_positive_dual_formula_parity(self) -> None:
        chk = cq.DualFormulaCheck(
            check_id="pos_parity",
            scope="unit",
            quantity="FOM",
            unit="m^2 s^-3",
            formula_a_desc="a",
            formula_b_desc="b",
            value_a=0.2972903225806451,
            value_b=0.2972903225806451,
            rel_diff=0.0,
        )
        cq.validate_dual_formula_check(chk)

    def test_positive_model_window_evaluations(self) -> None:
        # Valid excluded (V1b), valid conditional (V2), valid surviving (V3)
        ev_excl = cq.ModelWindowEvaluation(
            "V1b", "Ultra-local cont", "continuous", "D_2", "kg^2 s m^-3", "f",
            1e-41, 1e-56, 1e-66, 1e-9, -32.0, -47.0, -57.0, 1e45, "Gisler '22", "Asenbaum '17",
            "excluded", "ok", ("arXiv:2403.08912",),
        )
        ev_cond = cq.ModelWindowEvaluation(
            "V2_published_scale", "Ultra-local disc", "discrete", "(l_P^3/m_P) D_2", "kg s", "f",
            1e-1, 3e-16, 2.4e-26, 1e-25, 24.0, 9.5, -0.6, 1e-10, "Gisler '22", "Asenbaum '17",
            "conditionally_excluded_if_differential_valid", "ok", ("arXiv:2403.08912",),
        )
        ev_surv = cq.ModelWindowEvaluation(
            "V3_published_scale", "Non-local cont", "continuous", "l_P^2 D_2", "kg^2 s m^-1", "f",
            1e-9, 3e-24, 2.4e-34, 1e-35, 26.0, 11.5, 1.4, 1e-12, "Gisler '22", "Asenbaum '17",
            "survives_window_open", "ok", ("arXiv:2403.08912",),
        )
        cq.validate_model_window_evaluation(ev_excl)
        cq.validate_model_window_evaluation(ev_cond)
        cq.validate_model_window_evaluation(ev_surv)

    def test_positive_full_receipt_validation(self) -> None:
        receipt = cq.build_campaign_receipt()
        cq.validate_receipt(receipt)

    def test_positive_assume4a_tradeoff(self) -> None:
        da = (cq.G_SI * 9e-5 / (2.5e-3**2)) - (cq.G_SI * 9e-5 / (3.5e-3**2))
        m2 = 9e-5
        df = m2 * da
        d2_4a = 1e-24
        d0 = (df**2) / (4.0 * d2_4a)
        res = cq.validate_assume4a_tradeoff_check(
            delta_a_ms2=da,
            m2_kg=m2,
            d2_4a_momentum_rate=d2_4a,
            gamma_decoherence_s_inv=0.5 * d0,
            d2_opp_half_convention=0.5 * d2_4a,
            d0_lindblad_rate=d0,
            d1_drift_coupling=df,
            expect_saturated_or_valid=True,
        )
        self.assertAlmostEqual(res["ratio_rhs_to_lhs"], 1.0, places=10)

    def test_positive_physical_inputs(self) -> None:
        cq.validate_positive_physical_inputs(
            mass_kg=9.3e-15,
            nuclei_n=2.79e11,
            sqrt_sf_n_rthz=9.6e-21,
            r_n_m=1.0e-15,
            coherence_mass_kg=1.0e-24,
            coherence_lambda_s_inv=10.0,
        )

    # --- Negative controls (MUST FAIL when respective guard is mutated/disabled) ---

    def test_negative_guard1_dual_formula_mismatch_rejected(self) -> None:
        bad = cq.DualFormulaCheck(
            check_id="neg_parity",
            scope="unit",
            quantity="FOM",
            unit="m^2 s^-3",
            formula_a_desc="a",
            formula_b_desc="b",
            value_a=1.0,
            value_b=1.01,
            rel_diff=0.01,
        )
        with self.assertRaises(cq.CQWindowGuardError):
            cq.validate_dual_formula_check(bad)

    def test_negative_guard2_differential_only_unconditional_excluded_rejected(self) -> None:
        # Direct Earth upper (3e-16) >= lower (1e-25), only differential (2.4e-26) < lower:
        # claiming unconditional "excluded" MUST be rejected!
        bad_ev = cq.ModelWindowEvaluation(
            "V2_published_scale", "Ultra-local disc", "discrete", "(l_P^3/m_P) D_2", "kg s", "f",
            1e-1, 3e-16, 2.4e-26, 1e-25, 24.0, 9.5, -0.6, 1e-10, "Gisler '22", "Asenbaum '17",
            "excluded", "bad", ("arXiv:2403.08912",),
        )
        with self.assertRaises(cq.CQWindowGuardError):
            cq.validate_model_window_evaluation(bad_ev)

    def test_negative_guard3_survives_with_inverted_window_rejected(self) -> None:
        # Both direct (1e-56) and all (1e-66) < lower (1e-9), yet claiming survives_window_open:
        bad_ev = cq.ModelWindowEvaluation(
            "V1b", "Ultra-local cont", "continuous", "D_2", "kg^2 s m^-3", "f",
            1e-41, 1e-56, 1e-66, 1e-9, -32.0, -47.0, -57.0, 1e45, "Gisler '22", "Asenbaum '17",
            "survives_window_open", "bad", ("arXiv:2403.08912",),
        )
        with self.assertRaises(cq.CQWindowGuardError):
            cq.validate_model_window_evaluation(bad_ev)

    def test_negative_guard4_epistemic_class_c_violation_rejected(self) -> None:
        receipt = copy.deepcopy(cq.build_campaign_receipt())
        receipt["kernel_authority"] = 1
        with self.assertRaises(cq.CQWindowGuardError):
            cq.validate_receipt(receipt)

        receipt2 = copy.deepcopy(cq.build_campaign_receipt())
        receipt2["evidence_class"] = "A"
        with self.assertRaises(cq.CQWindowGuardError):
            cq.validate_receipt(receipt2)

    def test_negative_guard5_missing_prereg_link_rejected(self) -> None:
        receipt = copy.deepcopy(cq.build_campaign_receipt())
        receipt["preregistration_commit_sha"] = ""
        with self.assertRaises(cq.CQWindowGuardError):
            cq.validate_receipt(receipt)

    def test_negative_guard6_tampered_receipt_sha256_rejected(self) -> None:
        receipt = copy.deepcopy(cq.build_campaign_receipt())
        receipt["raw_output_sha256"] = "0" * 64
        with self.assertRaises(cq.CQWindowGuardError):
            cq.validate_receipt(receipt)

    def test_negative_guard7_assume4a_subthreshold_rejected(self) -> None:
        da = (cq.G_SI * 9e-5 / (2.5e-3**2)) - (cq.G_SI * 9e-5 / (3.5e-3**2))
        m2 = 9e-5
        df = m2 * da
        d2_4a = 1e-24
        # Subthreshold generator: D0 = df^2 / (8 * D2_4a) -> product is half of Delta_a^2 / 8!
        d0_sub = (df**2) / (8.0 * d2_4a)
        with self.assertRaises(cq.CQWindowGuardError):
            cq.validate_assume4a_tradeoff_check(
                delta_a_ms2=da,
                m2_kg=m2,
                d2_4a_momentum_rate=d2_4a,
                gamma_decoherence_s_inv=0.5 * d0_sub,
                d2_opp_half_convention=0.5 * d2_4a,
                d0_lindblad_rate=d0_sub,
                d1_drift_coupling=df,
                expect_saturated_or_valid=True,
            )

    def test_negative_guard8_nonpositive_physical_input_rejected(self) -> None:
        with self.assertRaises(cq.CQWindowGuardError):
            cq.validate_positive_physical_inputs(
                mass_kg=-1.0e-15,
                nuclei_n=2.79e11,
                sqrt_sf_n_rthz=9.6e-21,
            )
        with self.assertRaises(cq.CQWindowGuardError):
            cq.validate_positive_physical_inputs(
                mass_kg=1.0e-15,
                nuclei_n=0.0,
                sqrt_sf_n_rthz=9.6e-21,
            )


if __name__ == "__main__":
    unittest.main()
