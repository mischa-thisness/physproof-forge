"""Zero-dependency stdlib unit tests for wave2/charm_loop_fp64_audit.py.

Verifies:
  1. Pure Python >= 3.10 stdlib-only invariant (AST check: zero third-party imports).
  2. Positive non-factorizable charm-loop GLS profiling (`delta C9^had(q^2) = a0 + a1*q^2/m_B^2`)
     across `rho_had in [-0.8, 0.0]` and LFUV charm-cancellation physics.
  3. Strict-FP64 vs IEEE-754 binary32 (`FP32`) covariance inversion & residual failure detection.
  4. All 4/4 (>= 3/3) planted statistical/covariance negative-control mutant kills.
  5. Two-sampler KS/quantile agreement & C4 Delta N_eff constraint validators (positive + negative).
  6. `guards/pple_receipt.py` Class-C quarantine, FP64 SKU governance, and zero-PII enforcement.
"""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import random
import unittest

from guards.pple_receipt import (
    REQUIRED_CLASS_C_TRUST_TIER,
    find_pii_or_local_paths,
    validate_wave2_class_c_receipt,
)
from wave2.charm_loop_fp64_audit import (
    EPISTEMIC_CLASS_C_QUARANTINED,
    M_B_SQ_GEV2,
    SMELLI_GLOBAL_568_CHARM_SWEEP,
    VERIFIED_U1_C4_NEFF,
    VERIFIED_U1_TWO_SAMPLER_3D,
    VERIFIED_U1_TWO_SAMPLER_4D,
    assert_no_fp32_truncation_residual,
    audit_covariance_fp64_vs_fp32,
    build_charm_loop_class_c_receipt,
    build_charm_nuisance_prior_cov,
    compute_two_sample_ks_stdlib,
    profile_charm_loop_gls_stdlib,
    round_ieee754_fp32,
    run_charm_loop_mutant_suite,
    validate_c4_neff_constraint,
    validate_charm_loop_class_c_receipt,
    validate_two_sampler_agreement,
)


class TestStdlibPurityAndFp64Precision(unittest.TestCase):
    def test_module_uses_strictly_stdlib_imports_only(self) -> None:
        mod_path = Path(__file__).resolve().parent.parent / "wave2" / "charm_loop_fp64_audit.py"
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        banned = {"numpy", "jax", "scipy", "torch", "blackjax", "flavio", "wilson", "smelli", "classy", "pyhf"}
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertTrue(
            imported.isdisjoint(banned),
            f"Forbidden third-party import(s) found in wave2/charm_loop_fp64_audit.py: {imported & banned}",
        )

    def test_fp64_vs_fp32_detects_multiscale_covariance_breakdown(self) -> None:
        # Multi-scale flavor covariance spanning BR(B0->mumu) ~ 1e-10 (var ~ 1e-20) and P5' ~ O(1)
        s_br = 1.55e-10
        s_p5 = 0.134
        s_fl = 0.048
        cov = [
            [s_br * s_br, 0.0, 0.0],
            [0.0, s_p5 * s_p5, 0.22 * s_p5 * s_fl],
            [0.0, 0.22 * s_p5 * s_fl, s_fl * s_fl],
        ]
        audit = audit_covariance_fp64_vs_fp32(cov, labels=["BR(B0->mumu)", "<P5p>[4,6]", "<FL>[4,6]"])
        self.assertTrue(audit["passed"])
        self.assertLess(audit["corr_inv_res_f64"], 1e-13)
        self.assertGreater(audit["diag_variance_span"], 1e17)
        # In binary32, s_br^2 ~ 2.4e-20 alongside s_p5^2 ~ 0.018 causes severe raw FP32 error
        self.assertTrue(audit["fp32_degradation_detected"])
        self.assertGreater(audit["raw_inv_res_f32"], 1e-7)

        # Direct FP32 residual guard passes FP64 residual and rejects FP32 residual
        assert_no_fp32_truncation_residual(audit["corr_inv_res_f64"])
        with self.assertRaisesRegex(ValueError, "fp32_truncation_residual_violation"):
            assert_no_fp32_truncation_residual(4.742685e-5)

        # Exact IEEE-754 binary32 rounding loses 1e-15 precision around 1.0
        self.assertEqual(round_ieee754_fp32(1.0 + 1e-15), 1.0)


class TestCharmLoopGlsProfiling(unittest.TestCase):
    def test_charm_loop_profiling_absorbs_pull_and_lfuv_breaks_degeneracy(self) -> None:
        # Synthetic 4-observable b->sll system: 3 muon-only q^2-binned observables + 1 LFUV R_K*
        # True shift combines C9_mu = -0.45 and charm a0 = -0.35, a1 = +0.25
        q2_bins = [1.5, 3.0, 5.0, 3.5]
        x_q2 = [q / M_B_SQ_GEV2 for q in q2_bins]
        g_c9 = [-0.25, -0.30, -0.35, 0.22]
        # Charm is lepton-universal -> affects muon-only bins identically to C9_mu, cancels in R_K* (idx 3)!
        g_univ = [-0.25, -0.30, -0.35, 0.0]
        obs_sm = [0.20, -0.40, -0.76, 1.00]
        c9_true, a0_true, a1_true = -0.45, -0.35, 0.25
        obs_exp = [
            obs_sm[i] + g_c9[i] * c9_true + g_univ[i] * (a0_true + a1_true * x_q2[i])
            for i in range(4)
        ]
        sigs = [0.06, 0.07, 0.08, 0.045]
        cov = [[sigs[i] * sigs[i] if i == j else 0.0 for j in range(4)] for i in range(4)]
        cov[1][2] = cov[2][1] = 0.18 * sigs[1] * sigs[2]

        # Sweep rho_had in [-0.8, 0.0]
        for rho in (-0.8, -0.6, -0.4, -0.2, 0.0):
            prof = profile_charm_loop_gls_stdlib(
                obs_exp=obs_exp,
                obs_sm=obs_sm,
                obs_cov=cov,
                grad_c9_mu=g_c9,
                grad_c9_univ=g_univ,
                q2_over_mb2=x_q2,
                sigma_a0=0.30,
                sigma_a1=0.50,
                rho_had=rho,
            )
            self.assertGreater(prof["dchi2_unprofiled_improvement"], prof["dchi2_profiled_u1_over_sm_charm"])
            self.assertLess(prof["posterior_corr_c9_a0"], 0.0)
            self.assertGreater(prof["u1_profiled_std_c9"], 0.0)

        # Compare against muon-only subset (no LFUV R_K*): LFUV strictly shrinks C9_mu uncertainty!
        prof_with_lfuv = profile_charm_loop_gls_stdlib(
            obs_exp=obs_exp,
            obs_sm=obs_sm,
            obs_cov=cov,
            grad_c9_mu=g_c9,
            grad_c9_univ=g_univ,
            q2_over_mb2=x_q2,
            rho_had=-0.60,
        )
        prof_muon_only = profile_charm_loop_gls_stdlib(
            obs_exp=obs_exp[:3],
            obs_sm=obs_sm[:3],
            obs_cov=[r[:3] for r in cov[:3]],
            grad_c9_mu=g_c9[:3],
            grad_c9_univ=g_univ[:3],
            q2_over_mb2=x_q2[:3],
            rho_had=-0.60,
        )
        self.assertLess(prof_with_lfuv["u1_profiled_std_c9"], prof_muon_only["u1_profiled_std_c9"])
        self.assertLess(abs(prof_with_lfuv["posterior_corr_c9_a0"]), abs(prof_muon_only["posterior_corr_c9_a0"]))

    def test_zeroed_charm_nuisance_and_degenerate_rho_rejected_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "charm_nuisance_zeroed_violation"):
            build_charm_nuisance_prior_cov(0.0, 0.50, -0.60)
        with self.assertRaisesRegex(ValueError, "charm_nuisance_zeroed_violation"):
            build_charm_nuisance_prior_cov(0.30, 0.0, -0.60)
        with self.assertRaisesRegex(ValueError, "charm_nuisance_degenerate_rho"):
            build_charm_nuisance_prior_cov(0.30, 0.50, -0.9999)


class TestMutantSuiteAndTwoSamplerValidation(unittest.TestCase):
    def test_mutant_suite_kills_all_four_statistical_and_covariance_mutants(self) -> None:
        res = run_charm_loop_mutant_suite()
        self.assertTrue(res["clean_block_passed"])
        self.assertTrue(res["transposed_corr_matrix_killed"])
        self.assertTrue(res["zeroed_charm_loop_nuisance_killed"])
        self.assertTrue(res["fp32_truncation_injection_killed"])
        self.assertTrue(res["non_converged_sampler_killed"])
        self.assertGreaterEqual(res["killed_count"], 3)
        self.assertTrue(res["all_mutants_killed"])

    def test_two_sample_ks_stdlib_accuracy(self) -> None:
        rng = random.Random(20261217)
        a = [rng.gauss(-0.43, 0.15) for _ in range(1500)]
        b_same = [rng.gauss(-0.43, 0.15) for _ in range(1500)]
        b_shift = [rng.gauss(-0.10, 0.15) for _ in range(1500)]

        self.assertEqual(compute_two_sample_ks_stdlib(a, a), 0.0)
        self.assertLess(compute_two_sample_ks_stdlib(a, b_same), 0.06)
        self.assertGreater(compute_two_sample_ks_stdlib(a, b_shift), 0.50)

        # Weighted IS equivalence check
        ks_w = compute_two_sample_ks_stdlib(a, a, weights_b=[1.0] * len(a))
        self.assertLess(ks_w, 1e-12)

    def test_verified_u1_two_sampler_and_c4_neff_pass_and_reject_tampering(self) -> None:
        ok3, errs3 = validate_two_sampler_agreement(VERIFIED_U1_TWO_SAMPLER_3D)
        self.assertTrue(ok3, f"3D two-sampler failed: {errs3}")
        ok4, errs4 = validate_two_sampler_agreement(VERIFIED_U1_TWO_SAMPLER_4D)
        self.assertTrue(ok4, f"4D two-sampler failed: {errs4}")
        ok_c4, errs_c4 = validate_c4_neff_constraint(VERIFIED_U1_C4_NEFF)
        self.assertTrue(ok_c4, f"C4 Delta N_eff failed: {errs_c4}")

        # Tampered C4 violating Delta N_eff <= 0.30 bound rejected
        bad_c4 = copy.deepcopy(VERIFIED_U1_C4_NEFF)
        bad_c4["delta_neff_95cl_upper_physical_ge0"] = 0.48
        ok_bad, errs_bad = validate_c4_neff_constraint(bad_c4)
        self.assertFalse(ok_bad)
        self.assertTrue(any("c4_delta_neff_bound_violation" in e for e in errs_bad))

        # Tampered two-sampler with < 8,000 draws or R-hat >= 1.01 rejected
        bad_s = copy.deepcopy(VERIFIED_U1_TWO_SAMPLER_3D)
        bad_s["total_nuts_draws"] = 4000
        bad_s["max_split_rhat"] = 1.04
        ok_bs, errs_bs = validate_two_sampler_agreement(bad_s)
        self.assertFalse(ok_bs)
        self.assertTrue(any("two_sampler_draws_violation" in e for e in errs_bs))
        self.assertTrue(any("two_sampler_rhat_violation" in e for e in errs_bs))


class TestClassCQuarantineAndZeroPiiReceipt(unittest.TestCase):
    def test_emitted_pple_class_c_receipt_passes_all_validators_and_zero_pii(self) -> None:
        receipt = build_charm_loop_class_c_receipt()
        self.assertEqual(receipt["epistemic_class"], EPISTEMIC_CLASS_C_QUARANTINED)
        self.assertEqual(receipt["trust_tier"], REQUIRED_CLASS_C_TRUST_TIER)
        self.assertEqual(receipt["kernel_authority"], 0)
        self.assertEqual(receipt["empirical_class_c_gauntlet"]["u1_lmu_ltau_verdict"], "HOLD")
        self.assertEqual(len(SMELLI_GLOBAL_568_CHARM_SWEEP), 6)

        ok_pple, errs_pple = validate_wave2_class_c_receipt(receipt)
        self.assertTrue(ok_pple, f"guards.pple_receipt rejected receipt: {errs_pple}")

        ok_full, errs_full = validate_charm_loop_class_c_receipt(receipt)
        self.assertTrue(ok_full, f"charm_loop validator rejected receipt: {errs_full}")

        # Zero PII check on serialized receipt
        self.assertEqual(find_pii_or_local_paths(json.dumps(receipt, sort_keys=True)), [])

    def test_receipt_validator_rejects_class_a_spoof_banned_skus_and_pii(self) -> None:
        base = build_charm_loop_class_c_receipt()

        # 1. Forged Class-A epistemic label rejected
        forged = copy.deepcopy(base)
        forged["epistemic_class"] = "class_a_lean_kernel_proved"
        ok, errs = validate_charm_loop_class_c_receipt(forged)
        self.assertFalse(ok)
        self.assertTrue(any("class_c_epistemic_violation" in e for e in errs))

        # 2. Non-zero kernel_authority rejected
        bad_auth = copy.deepcopy(base)
        bad_auth["kernel_authority"] = 1
        ok, errs = validate_charm_loop_class_c_receipt(bad_auth)
        self.assertFalse(ok)
        self.assertTrue(any("kernel_authority_violation" in e for e in errs))

        # 3. Banned FP64 SKUs (T4/L4/G4/TPU) rejected
        for banned_sku in ("t4", "l4", "g4", "tpu-v6e"):
            bad_sku = copy.deepcopy(base)
            bad_sku["empirical_class_c_gauntlet"]["sku"] = banned_sku
            ok, errs = validate_charm_loop_class_c_receipt(bad_sku)
            self.assertFalse(ok, f"Banned SKU {banned_sku} unexpectedly passed")
            self.assertTrue(any("fp64_sku_violation" in e for e in errs))

        # 4. Float32 probe downgrade rejected
        bad_f32 = copy.deepcopy(base)
        bad_f32["empirical_class_c_gauntlet"]["probe_dtype"] = "float32"
        ok, errs = validate_charm_loop_class_c_receipt(bad_f32)
        self.assertFalse(ok)
        self.assertTrue(any("fp64_precision_violation" in e for e in errs))

        # 5. Blank first_unjustified_step rejected
        blank_fus = copy.deepcopy(base)
        blank_fus["first_unjustified_step"] = "none"
        ok, errs = validate_charm_loop_class_c_receipt(blank_fus)
        self.assertFalse(ok)
        self.assertTrue(any("first_unjustified_step" in e for e in errs))

        # 6. Local path / PII injection rejected
        pii_leak = copy.deepcopy(base)
        pii_leak["saturation_state"]["reason"] = "Leaked path C:\\Users\\alice\\secret"
        ok, errs = validate_charm_loop_class_c_receipt(pii_leak)
        self.assertFalse(ok)
        self.assertTrue(any("zero" in e.lower() and "pii" in e.lower() for e in errs))


if __name__ == "__main__":
    unittest.main()
