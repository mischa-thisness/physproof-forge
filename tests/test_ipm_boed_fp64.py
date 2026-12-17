"""Zero-dependency stdlib unit tests for wave2/ipm_boed_fp64.py.

Verifies:
  1. Pure Python >= 3.10 stdlib-only invariant (AST check: zero NumPy/JAX/SciPy imports).
  2. Strict Class-C quarantine labels & FP64 SKU/precision fail-closed guards.
  3. Planted DESI/flavour covariance-transpose & non-PSD negative-control rejection.
  4. IPM-BOED Schur-complement Fisher EIG, D-optimality & optimal design ranking invariants.
  5. Exact rational/integer E4 raw-data certificate verifiers & zero-Mathlib `import Init`
     Lean 4 emitters for `LandauerRawTrajectoryCert` and `AlphaRecoilTabletopCert`.
"""
from __future__ import annotations

import ast
import copy
from fractions import Fraction
from pathlib import Path
import unittest

from guards.pple_receipt import REQUIRED_CLASS_C_TRUST_TIER, find_pii_or_local_paths
from wave2.ipm_boed_fp64 import (
    ALPHA_AE_FAN_2023_QED,
    ALPHA_CODATA_2022_WORLD,
    ALPHA_CS133_PARKER_2018,
    ALPHA_MUTANT_ZERO_TENSION_CS133,
    ALPHA_MUTANT_ZERO_TENSION_RB87,
    ALPHA_RB87_MOREL_2020,
    EPISTEMIC_CLASS_A_CANDIDATE_E4,
    EPISTEMIC_CLASS_C_EMPIRICAL,
    LANDAUER_MUTANT_CONTROLS,
    LANDAUER_PUBLISHED_TRAJECTORIES,
    LN2_HI_1E6,
    LN2_LO_1E6,
    AlphaInvMeasurementSpec,
    LandauerTrajectorySpec,
    build_alpha_recoil_e4_certificate_bundle,
    build_landauer_e4_certificate_bundle,
    build_lane2_class_c_summary,
    check_four_way_alpha_tension,
    check_landauer_trajectory,
    compute_ipm_boed_design_metrics_stdlib,
    consistent_within_n_sigma,
    exact_pairwise_tension_sq_fraction,
    exact_three_way_chi2_fraction,
    exceeds_tension_tenth_sigma,
    global_three_way_chi2_exceeds,
    is_sub_landauer_violation,
    render_alpha_recoil_tabletop_cert_lean,
    render_landauer_raw_trajectory_cert_lean,
    run_planted_covariance_mutant_suite,
    validate_covariance_matrix_stdlib,
    validate_desi_flavour_typed_covariance,
    validate_lane2_class_c_payload,
    verify_ln2_rational_bracket,
)


class TestStdlibPurityAndClassCQuarantine(unittest.TestCase):
    def test_module_uses_strictly_stdlib_imports_only(self) -> None:
        mod_path = Path(__file__).resolve().parent.parent / "wave2" / "ipm_boed_fp64.py"
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        banned_third_party = {"numpy", "jax", "scipy", "torch", "blackjax", "flavio", "wilson", "pyhf"}
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertTrue(
            imported.isdisjoint(banned_third_party),
            f"Forbidden third-party import(s) found in wave2/ipm_boed_fp64.py: {imported & banned_third_party}",
        )

    def test_lane2_summary_stamps_class_c_quarantine_and_passes_validator(self) -> None:
        summary = build_lane2_class_c_summary()
        self.assertEqual(summary["epistemic_class"], EPISTEMIC_CLASS_C_EMPIRICAL)
        self.assertEqual(summary["trust_tier"], REQUIRED_CLASS_C_TRUST_TIER)
        self.assertEqual(summary["kernel_authority"], 0)
        self.assertTrue(summary["jax_x64_enabled"])
        self.assertEqual(summary["probe_dtype"], "float64")
        self.assertEqual(summary["sibling_session_untouched"], "physproof-gut-pci")

        ok, errs = validate_lane2_class_c_payload(summary)
        self.assertTrue(ok, f"Expected valid Class-C summary, got errors: {errs}")

    def test_class_c_validator_rejects_quarantine_or_sku_downgrades(self) -> None:
        base = build_lane2_class_c_summary()

        # 1. Forged Class-A epistemic label rejected
        forged_class = copy.deepcopy(base)
        forged_class["epistemic_class"] = "CLASS_A_KERNEL_PROVED"
        ok, errs = validate_lane2_class_c_payload(forged_class)
        self.assertFalse(ok)
        self.assertTrue(any("class_c_quarantine_violation" in e for e in errs))

        # 2. Non-zero kernel authority rejected
        bad_auth = copy.deepcopy(base)
        bad_auth["kernel_authority"] = 1
        ok, errs = validate_lane2_class_c_payload(bad_auth)
        self.assertFalse(ok)
        self.assertTrue(any("kernel_authority_violation" in e for e in errs))

        # 3. Banned FP64 SKUs (T4/L4/G4/TPU) rejected
        for banned_sku in ("t4", "l4", "g4", "tpu-v6e"):
            bad_sku = copy.deepcopy(base)
            bad_sku["sku"] = banned_sku
            ok, errs = validate_lane2_class_c_payload(bad_sku)
            self.assertFalse(ok, f"Banned FP64 SKU {banned_sku} unexpectedly passed")
            self.assertTrue(any("fp64_sku_violation" in e for e in errs))

        # 4. Float32 downgrade rejected
        bad_fp32 = copy.deepcopy(base)
        bad_fp32["probe_dtype"] = "float32"
        ok, errs = validate_lane2_class_c_payload(bad_fp32)
        self.assertFalse(ok)
        self.assertTrue(any("fp64_precision_violation" in e for e in errs))

        # 5. Blank first_unjustified_step rejected
        blank_fus = copy.deepcopy(base)
        blank_fus["first_unjustified_step"] = "none"
        ok, errs = validate_lane2_class_c_payload(blank_fus)
        self.assertFalse(ok)
        self.assertTrue(any("missing_first_unjustified_step" in e for e in errs))


class TestCovarianceTransposeMutants(unittest.TestCase):
    def test_planted_covariance_mutant_suite_kills_all_three_mutants(self) -> None:
        res = run_planted_covariance_mutant_suite()
        self.assertTrue(res["clean_block_passed"])
        self.assertTrue(res["asymmetric_cov_transpose_rejected"])
        self.assertTrue(res["sign_flipped_nonpsd_rejected"])
        self.assertTrue(res["desi_flavour_row_transpose_rejected"])
        self.assertTrue(res["all_mutants_killed"])

    def test_direct_covariance_guard_rejects_asymmetry_nonpsd_and_nan(self) -> None:
        clean = [[0.04, 0.01], [0.01, 0.09]]
        audit = validate_covariance_matrix_stdlib(clean, labels=["a", "b"])
        self.assertTrue(audit["passed"])

        # Asymmetric transpose mutant
        asym = [[0.04, 0.02], [0.01, 0.09]]
        with self.assertRaisesRegex(ValueError, "cov_guard_transpose_asymmetry"):
            validate_covariance_matrix_stdlib(asym)

        # Sign-flipped/indefinite non-PSD mutant (|rho| = 1.1 > 1)
        non_psd = [[1.0, -1.1], [-1.1, 1.0]]
        with self.assertRaisesRegex(ValueError, "cov_guard_degenerate_correlation"):
            validate_covariance_matrix_stdlib(non_psd)

        # 3x3 valid pairwise |rho| < 1 but globally non-PSD (Cholesky fails!)
        # Correlations: rho01 = 0.8, rho02 = 0.8, rho12 = -0.8 -> det = 1 - 3*0.64 - 2*0.512 = -1.944 < 0
        global_non_psd = [
            [1.0, 0.8, 0.8],
            [0.8, 1.0, -0.8],
            [0.8, -0.8, 1.0],
        ]
        with self.assertRaisesRegex(ValueError, "cov_guard_non_psd"):
            validate_covariance_matrix_stdlib(global_non_psd)

        # NaN entry rejected
        with self.assertRaisesRegex(ValueError, "cov_guard_non_finite"):
            validate_covariance_matrix_stdlib([[1.0, float("nan")], [0.0, 1.0]])

    def test_desi_z233_value_only_swap_rejected_even_with_matching_diag(self) -> None:
        # Even if diagonal sigmas match, swapping DM and DH central values violates DM > 3*DH!
        rows = [
            ("DESI_Lya_z2.330_DM_over_rs", 8.632, 0.531),
            ("DESI_Lya_z2.330_DH_over_rs", 38.988, 0.101),
        ]
        cov = [
            [0.531**2, -0.431 * 0.531 * 0.101],
            [-0.431 * 0.531 * 0.101, 0.101**2],
        ]
        with self.assertRaisesRegex(ValueError, "cov_guard_desi_z233_transpose"):
            validate_desi_flavour_typed_covariance(rows, cov, [r[0] for r in rows])


class TestIpmBoedInvariants(unittest.TestCase):
    def test_lfuv_q5_beats_collinear_muon_only_in_schur_marginalized_eig(self) -> None:
        # Correlated prior on (C9_NP, C10_NP, delta_C9_charm) matching HMC rho = -0.60
        prior_cov = [
            [0.435**2, 0.0, -0.60 * 0.435 * 0.293],
            [0.0, 0.250**2, 0.0],
            [-0.60 * 0.435 * 0.293, 0.0, 0.293**2],
        ]
        # Design A: Pure LFUV observable (Q_5 / R_K*) — sensitive to C9_NP, ZERO charm contamination
        lfuv_metrics = compute_ipm_boed_design_metrics_stdlib(
            prior_cov_3d=prior_cov,
            jacobian_rows=[(0.30, 0.0, 0.0)],
            sigmas=[0.035],
        )
        # Design B: Muon-only angular bin — identically sensitive to C9_NP and delta_C9_charm (collinear!)
        collinear_metrics = compute_ipm_boed_design_metrics_stdlib(
            prior_cov_3d=prior_cov,
            jacobian_rows=[(0.30, 0.0, 0.30)],
            sigmas=[0.035],
        )
        self.assertGreater(
            lfuv_metrics["eig_c9_marginalized_nats"],
            collinear_metrics["eig_c9_marginalized_nats"],
        )
        self.assertGreater(
            lfuv_metrics["schur_fisher_gain_c9"],
            collinear_metrics["schur_fisher_gain_c9"],
        )
        self.assertLess(lfuv_metrics["var_c9_post"], prior_cov[0][0])
        self.assertLess(collinear_metrics["var_c9_post"], prior_cov[0][0])

    def test_ipm_boed_ranking_invariants_and_tamper_rejection(self) -> None:
        summary = build_lane2_class_c_summary()
        rankings = summary["ipm_boed_rankings"]
        self.assertEqual(len(rankings), 5)
        self.assertEqual(rankings[0]["design_id"], "belle2_rkstar_q2_angular")
        self.assertEqual(rankings[1]["design_id"], "lhcb_upgrade2_bsmumu_p5p")
        self.assertEqual(summary["optimal_design_xi_star"]["design_id"], "belle2_rkstar_q2_angular")

        # Tamper test: swap rank #5 to #1 -> rejected fail-closed
        tampered = copy.deepcopy(summary)
        tampered["ipm_boed_rankings"][0], tampered["ipm_boed_rankings"][4] = (
            tampered["ipm_boed_rankings"][4],
            tampered["ipm_boed_rankings"][0],
        )
        ok, errs = validate_lane2_class_c_payload(tampered)
        self.assertFalse(ok)
        self.assertTrue(len(errs) >= 1)


class TestPureInitE4Certificates(unittest.TestCase):
    def test_landauer_raw_trajectory_e4_cert_and_sub_landauer_mutant_rejection(self) -> None:
        ln2_bracket = verify_ln2_rational_bracket()
        self.assertTrue(ln2_bracket["bracket_verified"])
        self.assertEqual(ln2_bracket["ln2_lo_1e6"], LN2_LO_1E6)
        self.assertEqual(ln2_bracket["ln2_hi_1e6"], LN2_HI_1E6)

        bundle = build_landauer_e4_certificate_bundle()
        self.assertEqual(bundle["cert_id"], "LandauerRawTrajectoryCert")
        self.assertEqual(bundle["epistemic_class"], EPISTEMIC_CLASS_A_CANDIDATE_E4)
        self.assertEqual(bundle["kernel_authority"], 0)
        self.assertTrue(bundle["requires_independent_lean_kernel_check"])
        self.assertTrue(bundle["all_published_passed"])
        self.assertTrue(bundle["all_mutants_rejected"])
        self.assertGreater(bundle["combined_asymptotic_mean_kbt"], LN2_HI_1E6 / 1_000_000.0)

        # Direct check on individual trajectories & sub-Landauer negative controls
        for traj in LANDAUER_PUBLISHED_TRAJECTORIES:
            self.assertTrue(check_landauer_trajectory(traj))
            self.assertFalse(is_sub_landauer_violation(traj, 1))
        for mut in LANDAUER_MUTANT_CONTROLS:
            self.assertFalse(check_landauer_trajectory(mut))
        self.assertTrue(is_sub_landauer_violation(LANDAUER_MUTANT_CONTROLS[0], 5))

        # Pure-Init zero-Mathlib zero-sorry zero-PII Lean 4 checks
        lean_src = bundle["lean_source"]
        self.assertTrue(lean_src.startswith("import Init\n"))
        self.assertNotIn("Mathlib", lean_src)
        self.assertNotIn("sorry", lean_src)
        self.assertEqual(find_pii_or_local_paths(lean_src), [])

        # Fail-closed emission: attempting to emit cert for sub-Landauer candidate raises ValueError
        bad_candidate = LandauerTrajectorySpec(
            label="Bad_SubLandauer",
            citation="invalid",
            doi="control:bad",
            w_mean_1e6=600_000,
            sigma_1e6=20_000,
            n_trajectories=500,
            is_finite_time=False,
        )
        with self.assertRaises(ValueError):
            render_landauer_raw_trajectory_cert_lean(
                trajectories=(bad_candidate, LANDAUER_PUBLISHED_TRAJECTORIES[0]),
            )

    def test_alpha_recoil_tabletop_e4_cert_and_zero_tension_mutant_rejection(self) -> None:
        # Exact rational z^2 for Morel Rb-87 (137.035999206(11)) vs Parker Cs-133 (137.035999046(27))
        z2_rb_cs = exact_pairwise_tension_sq_fraction(ALPHA_RB87_MOREL_2020, ALPHA_CS133_PARKER_2018)
        self.assertEqual(z2_rb_cs, Fraction(512, 17))
        self.assertTrue(exceeds_tension_tenth_sigma(ALPHA_RB87_MOREL_2020, ALPHA_CS133_PARKER_2018, 54))
        self.assertTrue(exceeds_tension_tenth_sigma(ALPHA_CS133_PARKER_2018, ALPHA_AE_FAN_2023_QED, 38))
        self.assertTrue(exceeds_tension_tenth_sigma(ALPHA_RB87_MOREL_2020, ALPHA_AE_FAN_2023_QED, 21))
        self.assertTrue(consistent_within_n_sigma(ALPHA_AE_FAN_2023_QED, ALPHA_CODATA_2022_WORLD, 1))

        # Exact 3-way independent global chi^2 = 963200 / 31051 > 31 (2 dof)
        chi2_3 = exact_three_way_chi2_fraction(
            ALPHA_RB87_MOREL_2020,
            ALPHA_CS133_PARKER_2018,
            ALPHA_AE_FAN_2023_QED,
        )
        self.assertEqual(chi2_3, Fraction(963_200, 31_051))
        self.assertTrue(
            global_three_way_chi2_exceeds(
                ALPHA_RB87_MOREL_2020,
                ALPHA_CS133_PARKER_2018,
                ALPHA_AE_FAN_2023_QED,
                31,
            )
        )

        # Full 4-way check passes real dataset & rejects planted zero-tension mutant
        self.assertTrue(
            check_four_way_alpha_tension(
                ALPHA_RB87_MOREL_2020,
                ALPHA_CS133_PARKER_2018,
                ALPHA_AE_FAN_2023_QED,
                ALPHA_CODATA_2022_WORLD,
            )
        )
        self.assertFalse(
            check_four_way_alpha_tension(
                ALPHA_MUTANT_ZERO_TENSION_RB87,
                ALPHA_MUTANT_ZERO_TENSION_CS133,
                ALPHA_AE_FAN_2023_QED,
                ALPHA_CODATA_2022_WORLD,
            )
        )

        bundle = build_alpha_recoil_e4_certificate_bundle()
        self.assertEqual(bundle["cert_id"], "AlphaRecoilTabletopCert")
        self.assertEqual(bundle["epistemic_class"], EPISTEMIC_CLASS_A_CANDIDATE_E4)
        self.assertEqual(bundle["kernel_authority"], 0)
        self.assertTrue(bundle["four_way_tension_passed"])
        self.assertTrue(bundle["zero_tension_mutant_rejected"])
        self.assertGreater(bundle["rb87_vs_cs133_sigma"], 5.48)
        self.assertEqual(bundle["global_3way_chi2_rat"], [963_200, 31_051])

        lean_src = bundle["lean_source"]
        self.assertTrue(lean_src.startswith("import Init\n"))
        self.assertNotIn("Mathlib", lean_src)
        self.assertNotIn("sorry", lean_src)
        self.assertEqual(find_pii_or_local_paths(lean_src), [])

        # Fail-closed emission: attempting to emit cert for zero-tension pair raises ValueError
        collapsed = AlphaInvMeasurementSpec(
            label="Collapsed",
            citation="invalid",
            doi="control:collapsed",
            val_1e9=137_035_999_166,
            sigma_1e9=11,
        )
        with self.assertRaises(ValueError):
            render_alpha_recoil_tabletop_cert_lean(rb=collapsed, cs=collapsed)


if __name__ == "__main__":
    unittest.main()
