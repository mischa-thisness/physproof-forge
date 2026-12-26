"""Unit tests for Wave 1C PR-1C.2 (ArbBall OED) & PR-1C.3 (5-Standard Metrology + JL/AGM Defeaters)."""
from __future__ import annotations

import unittest

from forge.metrology_edag import (
    KERNEL_AUTHORITY_METROLOGY,
    build_canonical_wave1c_metrology_bundle,
    parse_codata_2022_covariance,
    parse_hepdata_101_table,
    parse_hs3_workspace,
)
from wave2.ipm_boed_fp64 import (
    ArbBallExact,
    empirical_bernstein_dyadic_lb,
    run_autophysis_arbball_oed_suite,
)


class TestAutophysisOedAndMetrology(unittest.TestCase):
    def test_arbball_exact_arithmetic_and_positivity(self) -> None:
        a = ArbBallExact(mid=100, rad=10, exp=-10)
        b = ArbBallExact(mid=50, rad=5, exp=-10)
        self.assertTrue(a.strictly_positive())
        self.assertEqual(a.add_same_exp(b), ArbBallExact(150, 15, -10))
        self.assertEqual(a.sub_same_exp(b), ArbBallExact(50, 15, -10))
        prod = a.mul(b)
        self.assertEqual(prod.mid, 5000)
        self.assertEqual(prod.rad, 100 * 5 + 50 * 10 + 10 * 5)
        self.assertEqual(prod.exp, -20)
        zero_crossing = ArbBallExact(mid=5, rad=10, exp=-10)
        self.assertFalse(zero_crossing.strictly_positive())

    def test_empirical_bernstein_rejects_degenerate_and_bounds_positive(self) -> None:
        S = 1 << 20
        with self.assertRaises(ValueError):
            empirical_bernstein_dyadic_lb([100], scale_exp=-20, range_b_scaled=S)
        # Tightly concentrated high values give strictly positive lower bound
        ball = empirical_bernstein_dyadic_lb([900000] * 128, scale_exp=-20, range_b_scaled=S, log_inv_delta_scaled=6 * S)
        self.assertTrue(ball.strictly_positive())
        # Zero samples never produce a positive lower bound
        zero_ball = empirical_bernstein_dyadic_lb([0] * 128, scale_exp=-20, range_b_scaled=S, log_inv_delta_scaled=6 * S)
        self.assertFalse(zero_ball.strictly_positive())

    def test_autophysis_oed_suite_never_promotes_made_up_samples(self) -> None:
        rep = run_autophysis_arbball_oed_suite()
        self.assertEqual(rep["neural_surrogates_in_e4"], 0)
        self.assertEqual(rep["copyleft_bytes"], 0)
        self.assertEqual(rep["synthetic_nulls_tested"], 100)
        self.assertEqual(rep["synthetic_null_false_positives"], 0)
        self.assertFalse(rep["wp25_muon_g2_null_control"]["class_a_promoted"])
        self.assertEqual(rep["wp25_muon_g2_null_control"]["verdict"], "HOLD_CLASS_C")
        self.assertEqual(rep["prospective_witnesses_class_a_eligible"], 0)
        self.assertTrue(rep["g2_oed_gate_pass"])
        for edag in rep["witness_edags"]:
            self.assertEqual(edag["schema"], "noetheron-edag/v0.1")
            self.assertTrue(edag["synthetic_samples"])
            self.assertEqual(edag["epistemic_class_code"], "0x0005")
            self.assertGreater(edag["eig_lo_scaled"], 0)

    def test_canonical_5_standard_metrology_and_agm_defeaters(self) -> None:
        self.assertEqual(KERNEL_AUTHORITY_METROLOGY, 0)
        bundle = build_canonical_wave1c_metrology_bundle()
        self.assertEqual(bundle["schema"], "noetheron-edag/v0.1")
        self.assertEqual(len(bundle["edag_nodes"]), 7)
        self.assertEqual(len(bundle["justification_logic"]["claims"]), 7)
        defeaters = {d["branch_label"]: d for d in bundle["justification_logic"]["defeaters"]}
        # Rb-Cs alpha (~5.49 sigma) and tau_n (~4.46 sigma) must trigger isCounter=True quarantine
        self.assertTrue(defeaters["Rb87_vs_Cs133_alpha_inv"]["isCounter"])
        self.assertGreater(defeaters["Rb87_vs_Cs133_alpha_inv"]["tension_sigma"], 5.0)
        self.assertTrue(defeaters["UCNtau_Bottle_vs_NIST_Beam_tau_n"]["isCounter"])
        self.assertGreater(defeaters["UCNtau_Bottle_vs_NIST_Beam_tau_n"]["tension_sigma"], 4.0)
        # WP25 muon g-2 (~0.59 sigma) must stay consistent (isCounter=False)
        self.assertFalse(defeaters["FNAL2025_vs_WP25_muon_g2_control"]["isCounter"])
        self.assertLess(defeaters["FNAL2025_vs_WP25_muon_g2_control"]["tension_sigma"], 1.0)
        self.assertEqual(bundle["hs3_workspace"]["source_standard"], "HS3-0.2.0")
        self.assertEqual(bundle["codata_2022_covariance"]["source_standard"], "NIST-CODATA-2022")

    def test_metrology_fail_closed_guards(self) -> None:
        with self.assertRaises(ValueError):
            parse_hepdata_101_table({"doi": "", "dependent_variables": []})
        with self.assertRaises(ValueError):
            parse_hs3_workspace({"metadata": {}})
        with self.assertRaises(ValueError):
            parse_codata_2022_covariance(
                {
                    "constants": ["a", "b"],
                    "values": ["1", "2"],
                    "uncertainties": ["0.1", "0.2"],
                    "correlation_matrix": [["1", "0.5"], ["-0.5", "1"]],
                }
            )


if __name__ == "__main__":
    unittest.main()
