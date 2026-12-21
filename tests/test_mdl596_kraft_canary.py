import unittest

from campaigns.mdl596_kraft_canary import (
    KERNEL_AUTHORITY,
    TRUST_TIER,
    enforce_eq9_kraft_supermartingale_gate,
    enforce_eq10_blowup_detected,
    enforce_lpsi_codebook_kraft_separation,
    enforce_occam_controls_gate,
    evaluate_eq9_vs_eq10_fin2,
    evaluate_lpsi_codebook_kraft_mirror,
    evaluate_occam_fail_closed_controls,
    run_mdl596_kraft_canary_suite,
    validate_live_origin,
)


class TestMdl596KraftCanary(unittest.TestCase):
    def test_kernel_authority_zero_and_class_c_quarantine(self) -> None:
        self.assertEqual(KERNEL_AUTHORITY, 0)
        self.assertEqual(TRUST_TIER, "class_c_empirical_unverified_by_kernel")

    def test_full_canary_suite_passes_and_kills_all_three_mutants(self) -> None:
        rep = run_mdl596_kraft_canary_suite(trials=2000, steps=32, seed=20261221)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["kernel_authority"], 0)
        self.assertEqual(len(rep["canaries"]), 3)
        self.assertTrue(all(c["verdict"] == "KILLED" for c in rep["canaries"]))

        eq10 = rep["eq9_vs_eq10"]["eq10_refuted"]
        self.assertAlmostEqual(eq10["kraft_sum"], 2.0 ** 0.4, places=6)
        self.assertFalse(eq10["kraft_valid"])
        self.assertEqual(eq10["empirical_ville_fpr"], 1.0)

        eq9_dirac = rep["eq9_vs_eq10"]["eq9_dirac_apples_to_apples"]
        self.assertTrue(eq9_dirac["kraft_valid"])
        self.assertAlmostEqual(eq9_dirac["kraft_sum"], 1.0, places=6)

        eq9 = rep["eq9_vs_eq10"]["eq9_elbo"]
        self.assertTrue(eq9["kraft_valid"])
        self.assertGreater(eq9["max_step_e1"], 1.25)
        self.assertLessEqual(eq9["kraft_sum"], 1.0)
        self.assertLessEqual(eq9["empirical_ville_fpr"], 0.05)

        lpsi = rep["lpsi_codebook"]
        self.assertAlmostEqual(lpsi["unheadered_kraft_sum"], 2.5, places=6)
        self.assertFalse(lpsi["unheadered_kraft_valid"])
        self.assertAlmostEqual(lpsi["fixed_mn_slice_kraft_sum"], 2.5 / 3.0, places=6)
        self.assertTrue(lpsi["fixed_mn_slice_kraft_valid"])
        self.assertTrue(lpsi["lpsi_kraft_valid"])
        self.assertLess(lpsi["lpsi_kraft_sum"], 1.0)

        lpsi3 = rep["lpsi_codebook_m3n3"]
        self.assertFalse(lpsi3["unheadered_kraft_valid"])
        self.assertTrue(lpsi3["fixed_mn_slice_kraft_valid"])
        self.assertTrue(lpsi3["lpsi_kraft_valid"])

    def test_fail_closed_gates_reject_weakened_and_nan_reports(self) -> None:
        eq_rep = evaluate_eq9_vs_eq10_fin2(trials=500, steps=16, seed=7)

        for field, bad_val in [
            ("kraft_sum", 1.25),
            ("kraft_sum", float("nan")),
            ("max_step_e1", 0.95),
            ("exact_expected_e1", 1.05),
            ("exact_expected_e1", float("nan")),
            ("empirical_ville_fpr", 0.12),
            ("empirical_ville_fpr", float("nan")),
        ]:
            bad_eq9 = {
                **eq_rep,
                "eq9_elbo": {**eq_rep["eq9_elbo"], field: bad_val},
            }
            with self.assertRaises(ValueError):
                enforce_eq9_kraft_supermartingale_gate(bad_eq9)

        for field, bad_val in [
            ("exact_expected_e1", 1.05),
            ("max_step_e1", 0.99),
            ("empirical_ville_fpr", 0.12),
            ("empirical_ville_fpr", float("nan")),
        ]:
            bad_bayes = {
                **eq_rep,
                "bayes_martingale": {**eq_rep["bayes_martingale"], field: bad_val},
            }
            with self.assertRaises(ValueError):
                enforce_eq9_kraft_supermartingale_gate(bad_bayes)

        for patch in [
            {"kraft_sum": 0.99, "kraft_valid": True},
            {"kraft_sum": float("nan"), "kraft_valid": False},
            {"empirical_ville_fpr": 0.50},
            {"empirical_ville_fpr": float("nan")},
        ]:
            bad_eq10 = {**eq_rep, "eq10_refuted": {**eq_rep["eq10_refuted"], **patch}}
            with self.assertRaises(ValueError):
                enforce_eq10_blowup_detected(bad_eq10)

        lpsi_rep = evaluate_lpsi_codebook_kraft_mirror(alphabet_size=2, length=2)
        for patch in [
            {"unheadered_kraft_sum": 0.95, "unheadered_kraft_valid": True},
            {"unheadered_kraft_sum": float("nan"), "unheadered_kraft_valid": False},
            {"fixed_mn_slice_kraft_sum": 1.2, "fixed_mn_slice_kraft_valid": False},
            {"fixed_mn_slice_kraft_sum": float("nan"), "fixed_mn_slice_kraft_valid": True},
            {"lpsi_kraft_sum": 1.2, "lpsi_kraft_valid": False},
            {"lpsi_kraft_sum": float("nan"), "lpsi_kraft_valid": True},
        ]:
            with self.assertRaises(ValueError):
                enforce_lpsi_codebook_kraft_separation({**lpsi_rep, **patch})

        with self.assertRaises(ValueError):
            enforce_occam_controls_gate({"all_passed": False, "controls": {"vocab_size_none_rejected": False}})

        with self.assertRaises(ValueError):
            evaluate_eq9_vs_eq10_fin2(trials=10, steps=5, seed=1)

    def test_origin_validation_accepts_trusted_host(self) -> None:
        self.assertEqual(
            validate_live_origin("https://physproof.thisness.us/"),
            "https://physproof.thisness.us",
        )

    def test_origin_validation_blocks_exfiltration_hosts_and_schemes(self) -> None:
        for bad_origin in [
            "http://physproof.thisness.us",
            "file:///etc/passwd",
            "https://evil.example.com",
            "https://user:pass@physproof.thisness.us",
            "https://physproof.thisness.us/?foo=bar",
        ]:
            with self.assertRaises(ValueError):
                validate_live_origin(bad_origin)

    def test_occam_fail_closed_controls_all_pass(self) -> None:
        ctrl = evaluate_occam_fail_closed_controls()
        self.assertTrue(ctrl["all_passed"])
        self.assertEqual(len(ctrl["controls"]), 5)


if __name__ == "__main__":
    unittest.main()
