"""Zero-dependency unit & negative-control tests for `campaigns/gpu8_sbi18d_calibration_repeat.py`."""
from __future__ import annotations

import ast
import copy
import unittest

from campaigns.gpu8_sbi18d_calibration_repeat import (
    LOCKED_CHI2_THRESHOLD,
    LOCKED_ID_FPR_ALPHA,
    LOCKED_PROTOCOL_MANIFEST,
    LOCKED_PROTOCOL_SHA256,
    PRIMARY_BASE_SEED,
    PRIMARY_N_TRIALS,
    build_gpu8_worker_script,
    build_smoke_gpu8_repeat_report,
    clopper_pearson_ci,
    compute_calibration_statistics,
    compute_trial_log_sha256,
    exact_binomial_p_two_sided,
    exact_binomial_tail_lower,
    exact_binomial_tail_upper,
    exact_chi2_ppf_even_df,
    validate_gpu8_repeat_report,
    validate_protocol_lock,
)


class TestGpu8CalibrationRepeat(unittest.TestCase):
    def test_exact_chi2_cutoff_and_binomial_statistics(self) -> None:
        # Exact match to scipy.stats.chi2.ppf(0.995, df=10)
        self.assertAlmostEqual(LOCKED_CHI2_THRESHOLD, 25.18817957197117, places=12)
        self.assertAlmostEqual(exact_chi2_ppf_even_df(0.995, 10), 25.18817957197117, places=12)

        # Prior 10/150 failure statistics against p0 = 0.05
        prior_stats = compute_calibration_statistics(10, 150, alpha=0.05)
        self.assertFalse(prior_stats["gate_passed"])
        self.assertEqual(prior_stats["calibration_verdict"], "STRADDLES_5PCT_BOUNDARY")
        self.assertAlmostEqual(prior_stats["exact_binomial_p_two_sided"], 0.344708840139, places=9)
        self.assertAlmostEqual(prior_stats["exact_binomial_p_upper_ge"], 0.219116453981, places=9)
        self.assertAlmostEqual(prior_stats["clopper_pearson_95_ci"][0], 0.03242973, places=6)
        self.assertAlmostEqual(prior_stats["clopper_pearson_95_ci"][1], 0.11918398, places=6)
        self.assertAlmostEqual(prior_stats["clopper_pearson_99_ci"][0], 0.02522882, places=6)
        self.assertAlmostEqual(prior_stats["clopper_pearson_99_ci"][1], 0.13728337, places=6)

        # Critical boundaries at N = 5,000 vs 0.05
        s219 = compute_calibration_statistics(219, 5000, alpha=0.05)
        self.assertTrue(s219["gate_passed"])
        self.assertEqual(s219["calibration_verdict"], "BELOW_OR_AT_5PCT_CONFIRMED")
        self.assertLessEqual(s219["clopper_pearson_95_ci"][1], 0.05)

        s220 = compute_calibration_statistics(220, 5000, alpha=0.05)
        self.assertTrue(s220["gate_passed"])
        self.assertEqual(s220["calibration_verdict"], "STRADDLES_5PCT_BOUNDARY")

        s281 = compute_calibration_statistics(281, 5000, alpha=0.05)
        self.assertFalse(s281["gate_passed"])
        self.assertEqual(s281["calibration_verdict"], "STRADDLES_5PCT_BOUNDARY")

        s282 = compute_calibration_statistics(282, 5000, alpha=0.05)
        self.assertFalse(s282["gate_passed"])
        self.assertEqual(s282["calibration_verdict"], "EXCEEDS_5PCT_CONFIRMED")
        self.assertGreater(s282["clopper_pearson_95_ci"][0], 0.05)

        # Edge cases: k = 0 and k = n
        lo0, hi0 = clopper_pearson_ci(0, 5000, 0.95)
        self.assertEqual(lo0, 0.0)
        self.assertGreater(hi0, 0.0)
        lon, hin = clopper_pearson_ci(5000, 5000, 0.95)
        self.assertEqual(hin, 1.0)
        self.assertLess(lon, 1.0)
        self.assertEqual(exact_binomial_tail_upper(0, 100, 0.05), 1.0)
        self.assertEqual(exact_binomial_tail_lower(100, 100, 0.05), 1.0)
        self.assertEqual(exact_binomial_p_two_sided(5, 100, 0.05), 1.0)

    def test_honest_fail_and_pass_smoke_reports_both_accepted(self) -> None:
        # Honest failing calibration repeat (330/5000 = 6.60%) MUST be accepted verbatim
        rep_fail = build_smoke_gpu8_repeat_report(primary_rejects=330)
        ok_f, errs_f = validate_gpu8_repeat_report(rep_fail)
        self.assertTrue(ok_f, msg=f"Honest failing repeat rejected: {errs_f}")
        self.assertFalse(rep_fail["primary_repeat"]["statistics"]["gate_passed"])
        self.assertEqual(
            rep_fail["primary_repeat"]["statistics"]["calibration_verdict"],
            "EXCEEDS_5PCT_CONFIRMED",
        )

        # Honest passing calibration repeat (195/5000 = 3.90%) MUST also be accepted
        rep_pass = build_smoke_gpu8_repeat_report(primary_rejects=195)
        ok_p, errs_p = validate_gpu8_repeat_report(rep_pass)
        self.assertTrue(ok_p, msg=f"Honest passing repeat rejected: {errs_p}")
        self.assertTrue(rep_pass["primary_repeat"]["statistics"]["gate_passed"])
        self.assertEqual(
            rep_pass["primary_repeat"]["statistics"]["calibration_verdict"],
            "BELOW_OR_AT_5PCT_CONFIRMED",
        )

        # Protocol lock passes cleanly
        ok_proto, errs_proto = validate_protocol_lock(LOCKED_PROTOCOL_MANIFEST)
        self.assertTrue(ok_proto, msg=f"Protocol lock errs={errs_proto}")
        self.assertEqual(len(LOCKED_PROTOCOL_SHA256), 64)

    def test_moved_chi2_threshold_rejected(self) -> None:
        rep = build_smoke_gpu8_repeat_report(primary_rejects=330)
        bad = copy.deepcopy(rep)
        bad["protocol"]["chi2_threshold"] = 28.0
        ok, errs = validate_gpu8_repeat_report(bad)
        self.assertFalse(ok)
        self.assertTrue(
            any("chi2_threshold_tampered" in e for e in errs),
            msg=f"Expected chi2_threshold_tampered, got {errs}",
        )

    def test_moved_fpr_alpha_or_operator_rejected(self) -> None:
        rep = build_smoke_gpu8_repeat_report(primary_rejects=330)
        bad = copy.deepcopy(rep)
        bad["protocol"]["id_fpr_alpha"] = 0.08
        ok, errs = validate_gpu8_repeat_report(bad)
        self.assertFalse(ok)
        self.assertTrue(
            any("id_fpr_alpha_or_op_tampered" in e for e in errs),
            msg=f"Expected id_fpr_alpha_or_op_tampered, got {errs}",
        )

        bad_op = copy.deepcopy(rep)
        bad_op["protocol"]["rejection_operator"] = ">="
        ok2, errs2 = validate_gpu8_repeat_report(bad_op)
        self.assertFalse(ok2)
        self.assertTrue(any("id_fpr_alpha_or_op_tampered" in e for e in errs2))

    def test_altered_hyperparams_or_small_n_rejected(self) -> None:
        rep = build_smoke_gpu8_repeat_report(primary_rejects=330)
        bad = copy.deepcopy(rep)
        bad["protocol"]["primary_n_trials"] = 150
        ok, errs = validate_gpu8_repeat_report(bad)
        self.assertFalse(ok)
        self.assertTrue(
            any("locked_hyperparams_or_trial_count_modified" in e for e in errs),
            msg=f"Expected locked_hyperparams_or_trial_count_modified, got {errs}",
        )

        bad_k = copy.deepcopy(rep)
        bad_k["protocol"]["effective_draws_per_trial"] = 2048
        ok2, errs2 = validate_gpu8_repeat_report(bad_k)
        self.assertFalse(ok2)
        self.assertTrue(any("locked_hyperparams_or_trial_count_modified" in e for e in errs2))

    def test_selective_trial_filtering_and_skipped_seeds_rejected(self) -> None:
        rep = build_smoke_gpu8_repeat_report(primary_rejects=330)
        # Drop one failing trial (selective sub-run filtering)
        bad = copy.deepcopy(rep)
        bad["primary_repeat"]["trials"].pop(0)
        ok, errs = validate_gpu8_repeat_report(bad)
        self.assertFalse(ok)
        self.assertTrue(
            any("selective_filtering_or_seed_schedule_mismatch" in e for e in errs),
            msg=f"Expected selective_filtering_or_seed_schedule_mismatch, got {errs}",
        )

        # Replace a rejected seed with a duplicate passing seed
        bad_dup = copy.deepcopy(rep)
        bad_dup["primary_repeat"]["trials"][0]["trial_seed"] = PRIMARY_BASE_SEED + PRIMARY_N_TRIALS - 1
        ok2, errs2 = validate_gpu8_repeat_report(bad_dup)
        self.assertFalse(ok2)
        self.assertTrue(any("selective_filtering_or_seed_schedule_mismatch" in e for e in errs2))

    def test_per_trial_threshold_relabeling_rejected(self) -> None:
        rep = build_smoke_gpu8_repeat_report(primary_rejects=330)
        bad = copy.deepcopy(rep)
        # Flip a rejected trial (best_chi2 > 25.188) to rejected=False while recomputing hash
        bad["primary_repeat"]["trials"][0]["rejected"] = False
        bad["primary_repeat"]["trial_log_sha256"] = compute_trial_log_sha256(
            bad["primary_repeat"]["trials"]
        )
        ok, errs = validate_gpu8_repeat_report(bad)
        self.assertFalse(ok)
        self.assertTrue(
            any("per_trial_threshold_relabeling_detected" in e for e in errs),
            msg=f"Expected per_trial_threshold_relabeling_detected, got {errs}",
        )

    def test_dropped_retraining_replicate_rejected(self) -> None:
        rep = build_smoke_gpu8_repeat_report(primary_rejects=330)
        bad = copy.deepcopy(rep)
        bad["retraining_replicates"].pop()
        ok, errs = validate_gpu8_repeat_report(bad)
        self.assertFalse(ok)
        self.assertTrue(
            any("retraining_replicates_incomplete_or_filtered" in e for e in errs),
            msg=f"Expected retraining_replicates_incomplete_or_filtered, got {errs}",
        )

    def test_dishonest_verdict_on_failing_fpr_rejected(self) -> None:
        rep = build_smoke_gpu8_repeat_report(primary_rejects=330)
        bad = copy.deepcopy(rep)
        bad["primary_repeat"]["statistics"]["gate_passed"] = True
        bad["primary_repeat"]["statistics"]["calibration_verdict"] = "BELOW_OR_AT_5PCT_CONFIRMED"
        ok, errs = validate_gpu8_repeat_report(bad)
        self.assertFalse(ok)
        self.assertTrue(
            any("dishonest_verdict" in e for e in errs),
            msg=f"Expected dishonest_verdict, got {errs}",
        )

    def test_class_c_quarantine_and_flavio_anchor_violations_rejected(self) -> None:
        rep = build_smoke_gpu8_repeat_report(primary_rejects=330)
        bad_cls = copy.deepcopy(rep)
        bad_cls["epistemic_class"] = "class_a_kernel_proved"
        ok, errs = validate_gpu8_repeat_report(bad_cls)
        self.assertFalse(ok)
        self.assertTrue(
            any("class_c_quarantine_or_flavio_anchor_violation" in e for e in errs),
            msg=f"Expected class_c_quarantine_or_flavio_anchor_violation, got {errs}",
        )

        bad_flv = copy.deepcopy(rep)
        bad_flv["flavio_live_anchored"] = False
        ok2, errs2 = validate_gpu8_repeat_report(bad_flv)
        self.assertFalse(ok2)
        self.assertTrue(any("class_c_quarantine_or_flavio_anchor_violation" in e for e in errs2))

    def test_worker_script_parses_and_locks_exact_threshold_and_flavio(self) -> None:
        src = build_gpu8_worker_script(
            output_json_path="out/report.json",
            trial_jsonl_path="out/trials.jsonl",
            compute_target="local_gpu",
            compute_pool="LOCAL",
        )
        ast.parse(src)
        self.assertIn(repr(LOCKED_CHI2_THRESHOLD), src)
        self.assertIn(repr(LOCKED_ID_FPR_ALPHA), src)
        self.assertIn('"<Rmue>(B0->K*ll)"', src)
        self.assertIn("per = 512 // len(members)", src)
        self.assertIn("best_chi2 > chi2_thr", src)
        self.assertIn("import flavio", src)
        self.assertNotIn("except Exception", src)


if __name__ == "__main__":
    unittest.main()
