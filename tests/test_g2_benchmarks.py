"""Zero-dependency unit tests & negative controls for Gate G2-Phase2 benchmark modules."""
from __future__ import annotations

import copy
import unittest
from dataclasses import asdict

from guards.pple_receipt import REQUIRED_CLASS_C_TRUST_TIER
from wave2.benchmarks.colab_class_smelli_bench import (
    COLAB_CPU_HIGH_RAM_CU_PER_HR,
    GATE_G2_MAX_CU_PER_EPISODE,
    SCHEMA_VERSION as COLAB_SCHEMA,
    project_episode_cu,
    validate_colab_bench_report,
)
from wave2.benchmarks.rtx5090_sbi_calibration import (
    SCHEMA_VERSION as SBI_SCHEMA,
    evaluate_suite_gates,
    validate_sbi_calibration_report,
)


def _sample_colab_report() -> dict:
    proj = project_episode_cu(
        class_parallel_ms_per_eval=220.0,
        smelli_fork_quarks_ms_per_eval=140.0,
        smelli_global_ms_per_eval=650.0,
        candl_eval_ms=0.05,
        init_overhead_s=20.0,
        workers=8,
    )
    return {
        "schema": COLAB_SCHEMA,
        "generated_utc": "2026-12-09T00:00:00Z",
        "trust_tier": REQUIRED_CLASS_C_TRUST_TIER,
        "gpl_code_copied_to_repo": False,
        "environment": {"os": "Linux", "cpu_count": 8, "workers_used": 8},
        "class_bench": {"ok": True, "version": "3.4.5"},
        "smelli_bench": {"ok": True, "version": "2.4.3"},
        "candl_bench": {"ok": True, "package_name": "candl-like", "version": "2.2.0", "reference_chisq": 695.587041},
        "cost_projection": asdict(proj),
    }


def _sample_sbi_suite(name: str = "smeft_4d_wet_lhc") -> dict:
    suite = {
        "name": name,
        "ndim": 4,
        "obs_dim": 10,
        "n_train": 20000,
        "k_screen": 512,
        "sbc": {
            "num_runs": 250,
            "num_posterior_samples": 500,
            "ks_pvals": [0.42, 0.31, 0.58, 0.27],
            "min_ks_pval": 0.27,
            "median_ks_pval": 0.365,
            "c2st_ranks_mean": 0.508,
            "c2st_dap_mean": 0.502,
        },
        "tarp": {
            "num_runs": 300,
            "num_posterior_samples": 500,
            "expected_coverage": {"0.50": 0.49, "0.68": 0.67, "0.90": 0.91, "0.95": 0.955},
            "max_abs_ecp_error": 0.01,
            "atc": -0.002,
            "ks_pval": 0.72,
        },
        "recall_gate": {
            "n_eval": 200,
            "exact_ll_mode_recall": 0.995,
            "exact_ll_tight_dchi2_le_2_recall": 0.96,
            "posterior_95_hpd_coverage": 0.955,
            "screening_99_recall": 0.99,
            "median_dchi2_best_minus_true": -2.1,
        },
        "misspecification_gate": {
            "n_ood": 100,
            "dof_residual": 6,
            "chi2_gof_threshold": 21.955,
            "chi2_gof_alpha": 0.005,
            "chi2_gof_dof": 8,
            "id_median_min_chi2": 5.8,
            "ood_median_min_chi2": 82.4,
            "id_false_rejection_rate": 0.01,
            "ood_exact_ll_rejection_rate": 1.0,
            "raw_npe_ood_to_id_std_ratio": 1.15,
        },
    }
    suite["gate_verdict"] = asdict(evaluate_suite_gates(suite))
    return suite


def _sample_sbi_report() -> dict:
    return {
        "schema": SBI_SCHEMA,
        "generated_utc": "2026-12-09T00:00:00Z",
        "trust_tier": REQUIRED_CLASS_C_TRUST_TIER,
        "cu_consumed": 0.0,
        "environment": {
            "os": "Windows",
            "cuda_available": True,
            "device": "cuda",
            "gpu_name": "NVIDIA GeForce RTX 5090 Laptop GPU",
            "sbi_version": "0.28.0",
        },
        "suites": [_sample_sbi_suite("smeft_4d_wet_lhc"), _sample_sbi_suite("coupled_12d_smeft_cosmo")],
        "gate_g2_sbi_pass": True,
        "total_wall_s": 55.2,
    }


class TestColabBenchmarkProjectionAndFirewall(unittest.TestCase):
    def test_episode_cu_projection_exact_and_gate_pass(self) -> None:
        proj = project_episode_cu(
            class_parallel_ms_per_eval=250.0,
            smelli_fork_quarks_ms_per_eval=100.0,
            smelli_global_ms_per_eval=500.0,
            candl_eval_ms=0.05,
            init_overhead_s=25.0,
            class_evals_per_episode=2000,
            smelli_quarks_modes_per_episode=256,
            smelli_global_modes_per_episode=16,
            candl_evals_per_episode=20000,
            workers=8,
        )
        expected_wall = 500.0 + (25.6 + 8.0) + 1.0 + 25.0
        expected_cu = (expected_wall / 3600.0) * COLAB_CPU_HIGH_RAM_CU_PER_HR
        self.assertAlmostEqual(proj.total_wall_s, expected_wall, places=3)
        self.assertAlmostEqual(proj.projected_cu_per_episode, expected_cu, places=5)
        self.assertTrue(proj.gate_g2_pass)
        self.assertGreater(proj.headroom_factor, 10.0)

    def test_episode_cu_exceeding_cap_fails_closed(self) -> None:
        proj = project_episode_cu(
            class_parallel_ms_per_eval=15000.0,
            smelli_fork_quarks_ms_per_eval=1000.0,
            smelli_global_ms_per_eval=5000.0,
            candl_eval_ms=1.0,
            class_evals_per_episode=2000,
        )
        self.assertGreater(proj.projected_cu_per_episode, GATE_G2_MAX_CU_PER_EPISODE)
        self.assertFalse(proj.gate_g2_pass)

    def test_negative_latency_raises(self) -> None:
        with self.assertRaises(ValueError):
            project_episode_cu(
                class_parallel_ms_per_eval=-1.0,
                smelli_fork_quarks_ms_per_eval=10.0,
                smelli_global_ms_per_eval=10.0,
                candl_eval_ms=0.1,
            )

    def test_colab_report_validator_pass_and_negative_controls(self) -> None:
        rep = _sample_colab_report()
        ok, errs = validate_colab_bench_report(rep)
        self.assertTrue(ok, errs)

        bad_candl = copy.deepcopy(rep)
        bad_candl["candl_bench"]["package_name"] = "candl"
        ok_c, errs_c = validate_colab_bench_report(bad_candl)
        self.assertFalse(ok_c)
        self.assertTrue(any("candl-like" in e for e in errs_c), errs_c)

        bad_gpl = copy.deepcopy(rep)
        bad_gpl["gpl_code_copied_to_repo"] = True
        ok_g, _ = validate_colab_bench_report(bad_gpl)
        self.assertFalse(ok_g)

        bad_cu = copy.deepcopy(rep)
        bad_cu["cost_projection"]["projected_cu_per_episode"] = 1.75
        bad_cu["cost_projection"]["gate_g2_pass"] = False
        ok_u, _ = validate_colab_bench_report(bad_cu)
        self.assertFalse(ok_u)

        bad_pii = copy.deepcopy(rep)
        bad_pii["environment"]["leak"] = r"C:\Users\alice\secret"
        ok_p, errs_p = validate_colab_bench_report(bad_pii)
        self.assertFalse(ok_p)
        self.assertTrue(any("zero-PII" in e for e in errs_p), errs_p)


class TestRtx5090SbiCalibrationGates(unittest.TestCase):
    def test_sbi_report_validator_passes_healthy_report(self) -> None:
        rep = _sample_sbi_report()
        ok, errs = validate_sbi_calibration_report(rep)
        self.assertTrue(ok, errs)

    def test_recall_below_95_rejected(self) -> None:
        rep = _sample_sbi_report()
        rep["suites"][0]["recall_gate"]["exact_ll_mode_recall"] = 0.91
        v = evaluate_suite_gates(rep["suites"][0])
        self.assertFalse(v.recall_gate_pass)
        self.assertFalse(v.all_gates_pass)
        ok, _ = validate_sbi_calibration_report(rep)
        self.assertFalse(ok)

    def test_tarp_miscalibration_rejected(self) -> None:
        rep = _sample_sbi_report()
        rep["suites"][0]["tarp"]["max_abs_ecp_error"] = 0.14
        v = evaluate_suite_gates(rep["suites"][0])
        self.assertFalse(v.tarp_calibration_pass)
        ok, _ = validate_sbi_calibration_report(rep)
        self.assertFalse(ok)

    def test_sbc_rank_collapse_rejected(self) -> None:
        rep = _sample_sbi_report()
        rep["suites"][0]["sbc"]["median_ks_pval"] = 0.001
        v = evaluate_suite_gates(rep["suites"][0])
        self.assertFalse(v.sbc_uniformity_pass)
        ok, _ = validate_sbi_calibration_report(rep)
        self.assertFalse(ok)

    def test_ood_misspecification_leak_rejected(self) -> None:
        rep = _sample_sbi_report()
        rep["suites"][0]["misspecification_gate"]["ood_exact_ll_rejection_rate"] = 0.80
        v = evaluate_suite_gates(rep["suites"][0])
        self.assertFalse(v.misspecification_gate_pass)
        ok, _ = validate_sbi_calibration_report(rep)
        self.assertFalse(ok)

    def test_nonzero_cu_or_wrong_trust_tier_rejected(self) -> None:
        rep = _sample_sbi_report()
        rep["cu_consumed"] = 0.2
        ok1, _ = validate_sbi_calibration_report(rep)
        self.assertFalse(ok1)

        rep2 = _sample_sbi_report()
        rep2["trust_tier"] = "class_a_kernel_verified"
        ok2, _ = validate_sbi_calibration_report(rep2)
        self.assertFalse(ok2)


if __name__ == "__main__":
    unittest.main()
