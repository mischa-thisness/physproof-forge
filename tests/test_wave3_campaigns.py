"""Zero-dependency unit tests for Wave 3 campaign modules (C4 JAX Cosmology & C2 LVK Kerr Area)."""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from campaigns.c2_lvk_kerr_area import (
    C2_LVK_ARCHIVES,
    DisjointInspiralRingdownGate,
    O4B_GR_CONCORDANCE_DISCLOSURE,
    assemble_c2_witness,
    assert_consistent_source_frame,
    build_c2_attribution_manifest,
    build_c2_cpu_staging_script,
    build_c2_gpu_fp64_script,
    compute_malmquist_weights,
    convert_detector_to_source_mass,
    evaluate_kerr_area_posterior,
    kerr_area_delta_km2,
    kerr_area_dimensionless_factor_rat_bracket,
    kerr_area_physical_km2,
    validate_c2_archive_surface,
    validate_disjoint_inspiral_ringdown_gate,
    verify_c2_embedded_syntax,
)
from campaigns.c4_jax_cosmology import (
    C4_ALLOWED_RUNTIME_PACKAGES,
    DESI_DR2_G6_CANONICAL_BAO,
    assemble_c4_witness,
    build_c4_attribution_manifest,
    build_c4_cpu_staging_script,
    build_c4_gpu_fp64_script,
    build_desi_dr2_canonical_covariance,
    build_desi_dr3_precommitment_manifest,
    compute_delta_mzp_conditioned_ellipsoid,
    evaluate_prior_reversal_sensitivity,
    exact_rational_ldlt,
    exact_rational_mahalanobis_sq,
    load_typed_desi_bao_vector,
    make_desi_dr2_file_order_rows,
    make_planted_desi_z233_transpose_mutant,
    validate_c4_dataset_surface,
    validate_c4_package,
    verify_c4_embedded_syntax,
)
from campaigns.colab_runner import CliColabBackend, SiblingSessionProtectionError


class TestC4JaxCosmology(unittest.TestCase):
    def test_spdx_package_and_surface_firewall(self) -> None:
        # Permissive C4 packages pass
        self.assertEqual(validate_c4_package("candl-like==2.2.0"), "candl-like")
        self.assertEqual(validate_c4_package("blackjax==1.7.1"), "blackjax")
        self.assertEqual(validate_c4_package("anesthetic==2.16.0"), "anesthetic")
        self.assertGreaterEqual(len(C4_ALLOWED_RUNTIME_PACKAGES), 7)

        # PyPI naming collision `candl` and GPLv3 `cosmopower-jax` MUST fail closed!
        with self.assertRaisesRegex(ValueError, "c4_banned_package"):
            validate_c4_package("candl==0.0.7")
        with self.assertRaisesRegex(ValueError, "c4_banned_package"):
            validate_c4_package("cosmopower-jax==0.5.8")
        with self.assertRaisesRegex(ValueError, "c4_banned_package"):
            validate_c4_package("cobaya")

        # spdx=null catalogs allowed strictly on ephemeral_tmp, NEVER on physproof_cc0 or r2_public
        tier_ephem = validate_c4_dataset_surface(
            dataset_id="pantheon_plus",
            spdx=None,
            source_ref="https://github.com/PantheonPlusSH0ES/DataRelease",
            target_surface="ephemeral_tmp",
        )
        self.assertEqual(tier_ephem, "SPDX_NULL_EPHEMERAL_TMP_ONLY")
        with self.assertRaisesRegex(ValueError, "c4_ephemeral_tmp_escape"):
            validate_c4_dataset_surface(
                dataset_id="des_sn5yr",
                spdx=None,
                source_ref="https://github.com/des-science/DES-SN5YR",
                target_surface="physproof_cc0",
            )
        with self.assertRaisesRegex(ValueError, "c4_non_cc0_surface_violation"):
            validate_c4_dataset_surface(
                dataset_id="act_dr6_zenodo_19771461",
                spdx="CC-BY-4.0",
                source_ref="https://zenodo.org/records/19771461",
                target_surface="r2_public",
            )
        with self.assertRaisesRegex(ValueError, "c4_spdx_hard_blocked"):
            validate_c4_dataset_surface(
                dataset_id="blocked_nc_nd",
                spdx="CC-BY-NC-ND-4.0",
                source_ref="https://zenodo.org/records/11399276",
                target_surface="ephemeral_tmp",
            )

    def test_typed_desi_dr2_bao_aligns_swapped_lya_and_kills_transpose_mutant(self) -> None:
        # Real DESI DR2 file lists Lya z=2.330 as (DH_over_rs, DM_over_rs)
        file_rows = make_desi_dr2_file_order_rows()
        canonical_cov = build_desi_dr2_canonical_covariance()
        # Permute canonical_cov rows/cols 11 <-> 12 to mimic real file-order covariance
        file_cov = [row[:] for row in canonical_cov]
        file_cov[11], file_cov[12] = file_cov[12], file_cov[11]
        for row in file_cov:
            row[11], row[12] = row[12], row[11]

        loaded = load_typed_desi_bao_vector(file_rows, raw_covariance=file_cov)
        self.assertEqual(loaded["n_points"], 13)
        self.assertTrue(loaded["lya_file_order_swapped_and_aligned"])
        self.assertEqual(loaded["lya_raw_order"], ["DH_over_rs", "DM_over_rs"])
        # Aligned values and covariance MUST match canonical Gate G6 tab:alphas exactly!
        self.assertAlmostEqual(loaded["aligned_values"][11], 38.988, places=6)
        self.assertAlmostEqual(loaded["aligned_values"][12], 8.632, places=6)
        self.assertAlmostEqual(loaded["aligned_covariance"][11][11], 0.531 ** 2, places=8)
        self.assertAlmostEqual(loaded["aligned_covariance"][12][12], 0.101 ** 2, places=8)

        # Planted positional-loader transpose mutant (Lya DM=8.632, DH=38.988) MUST fail closed!
        mutant = make_planted_desi_z233_transpose_mutant()
        with self.assertRaisesRegex(ValueError, "c4_desi_lya_dh_dm_transpose_detected"):
            load_typed_desi_bao_vector(mutant)

    def test_rational_ldlt_delta_mzp_ellipsoid_and_prior_reversal(self) -> None:
        # Exact rational LDL^T verifies PSD and rejects indefinite covariance fail-closed
        good_cov = [[Fraction(4, 1), Fraction(2, 1)], [Fraction(2, 1), Fraction(5, 1)]]
        low, diag = exact_rational_ldlt(good_cov)
        self.assertEqual(diag, [Fraction(4, 1), Fraction(4, 1)])
        self.assertEqual(low[1][0], Fraction(1, 2))
        mah = exact_rational_mahalanobis_sq([Fraction(2, 1), Fraction(3, 1)], good_cov)
        # L y = [2, 3] -> y = [2, 2], d^2 = 4/4 + 4/4 = 2
        self.assertEqual(mah["mahalanobis_sq_rat"], [2, 1])

        bad_non_psd = [[Fraction(1, 1), Fraction(2, 1)], [Fraction(2, 1), Fraction(1, 1)]]
        with self.assertRaisesRegex(ValueError, "c4_non_psd_covariance"):
            exact_rational_ldlt(bad_non_psd)

        # Delta M_zp ablation on DESI DR2 + CMB + DESY5 benchmark centroid (-0.752, -0.86)
        ell = compute_delta_mzp_conditioned_ellipsoid(
            w0_mean=-0.752,
            wa_mean=-0.860,
            sigma_w0=0.057,
            sigma_wa=0.215,
            rho_w0_wa=-0.82,
            dw0_per_mag=5.2,
            dwa_per_mag=-16.0,
        )
        by_shift = {r["delta_mzp_mag"]: r for r in ell["ablation_grid"]}
        # Unshifted DESY5 excludes LambdaCDM beyond 2-sigma, while -0.04 mag shift pulls it sharply down!
        self.assertFalse(by_shift[0.0]["lcdm_inside_2sigma_2dof"])
        self.assertLess(
            by_shift[-0.04]["mahalanobis_sq_float"],
            by_shift[0.0]["mahalanobis_sq_float"],
        )
        self.assertIsNotNone(ell["critical_delta_mzp_star_mag"])
        self.assertTrue(ell["within_efstathiou_systematic_band"])

        # Prior-reversal sensitivity sweep catches sign flip across +-1 decade prior widths
        rev = evaluate_prior_reversal_sensitivity(
            log_z_lcdm_by_prior={"narrow_minus1dec": -100.0, "nominal": -100.0, "wide_plus1dec": -100.0},
            log_z_w0wa_by_prior={"narrow_minus1dec": -98.2, "nominal": -99.4, "wide_plus1dec": -101.8},
            d_g_w0wa_by_prior={"narrow_minus1dec": 1.4, "nominal": 1.9, "wide_plus1dec": 2.1},
        )
        self.assertTrue(rev["prior_reversal_detected"])
        self.assertEqual(rev["verdict"], "PRIOR_SENSITIVE_HOLD")

    def test_desi_dr3_precommitment_and_c4_scripts_compile(self) -> None:
        man = build_desi_dr3_precommitment_manifest()
        self.assertEqual(man["causal_status"], "ProspectivePreCommitted")
        self.assertEqual(len(man["manifest_sha256"]), 64)
        self.assertEqual(len(DESI_DR2_G6_CANONICAL_BAO), 13)
        verify_c4_embedded_syntax(build_c4_cpu_staging_script())
        verify_c4_embedded_syntax(build_c4_gpu_fp64_script())


class TestC2LvkKerrArea(unittest.TestCase):
    def test_kerr_area_spin_anti_monotonicity_and_schwarzschild_proxy_counterexample(self) -> None:
        # Spin anti-monotonicity: higher |chi| strictly decreases horizon area at fixed M
        a_schw = kerr_area_physical_km2(30.0, 0.0)
        a_mid = kerr_area_physical_km2(30.0, 0.68)
        a_ext = kerr_area_physical_km2(30.0, 1.0)
        self.assertAlmostEqual(a_schw, 2.0 * a_ext, places=6)
        self.assertGreater(a_schw, a_mid)
        self.assertGreater(a_mid, a_ext)

        # Super-extremal spin |chi| > 1 MUST fail closed
        with self.assertRaisesRegex(ValueError, "c2_super_extremal_spin"):
            kerr_area_physical_km2(30.0, 1.01)

        # Exact KerrAreaSpinBridge counterexample: M1=M2=1, chi1=chi2=0, Mf=1.5, chif=1.0
        self.assertLess(kerr_area_delta_km2(1.0, 0.0, 1.0, 0.0, 1.5, 1.0), 0.0)

        # GW250114-like merger (33.6, 0.05) + (32.2, 0.05) -> (62.7, 0.68) has strongly positive Delta A
        da_gw = kerr_area_delta_km2(33.6, 0.05, 32.2, 0.05, 62.7, 0.68)
        self.assertGreater(da_gw, 100_000.0)

        # Rational bracket contains true 1 + sqrt(1 - 0.68^2)
        lo, hi = kerr_area_dimensionless_factor_rat_bracket(Fraction(68, 100))
        true_fac = 1.0 + math.sqrt(1.0 - 0.68 ** 2)
        self.assertLessEqual(float(lo), true_fac)
        self.assertGreaterEqual(float(hi), true_fac)

    def test_disjoint_inspiral_ringdown_gate_rejects_full_imr_tautology(self) -> None:
        # Valid disjoint gate matching KerrAreaSpinBridge.gw250114NominalDisjointGate
        ok_gate = DisjointInspiralRingdownGate(
            inspiral_start_s=-2.0,
            inspiral_end_s=-0.001,
            ringdown_start_s=0.006,
            ringdown_end_s=0.100,
            post_transient_gap_s=0.006,
        )
        res = validate_disjoint_inspiral_ringdown_gate(ok_gate)
        self.assertTrue(res["disjoint_verified"])
        self.assertGreater(res["actual_separation_s"], 0.006)

        # Planted overlapping / full-IMR shared window MUST fail closed!
        overlap_gate = DisjointInspiralRingdownGate(
            inspiral_start_s=-2.0,
            inspiral_end_s=0.005,
            ringdown_start_s=0.004,
            ringdown_end_s=0.100,
            post_transient_gap_s=0.0,
        )
        with self.assertRaisesRegex(ValueError, "c2_full_imr_tautology_overlap"):
            validate_disjoint_inspiral_ringdown_gate(overlap_gate)

        # Planted full_imr waveform label MUST fail closed even with disjoint timestamps!
        imr_label_gate = DisjointInspiralRingdownGate(
            inspiral_start_s=-2.0,
            inspiral_end_s=-0.001,
            ringdown_start_s=0.010,
            ringdown_end_s=0.100,
            post_transient_gap_s=0.006,
            inspiral_mode="full_imr",
        )
        with self.assertRaisesRegex(ValueError, "c2_full_imr_mode_banned"):
            validate_disjoint_inspiral_ringdown_gate(imr_label_gate)

    def test_malmquist_reweighting_and_planted_delta_a_negative_mutant(self) -> None:
        # Non-uniform P_det shifts posterior odds toward harder-to-detect lower-P_det samples
        malm = compute_malmquist_weights([1.0, 1.0], [0.25, 0.75])
        self.assertAlmostEqual(malm["normalized_weights"][0], 0.75, places=6)
        self.assertAlmostEqual(malm["normalized_weights"][1], 0.25, places=6)

        # Blind-region P_det == 0 or P_det < 0 MUST fail closed!
        with self.assertRaisesRegex(ValueError, "c2_malmquist_blind_region_pdet"):
            compute_malmquist_weights([1.0, 1.0], [0.5, 0.0])
        with self.assertRaisesRegex(ValueError, "c2_malmquist_blind_region_pdet"):
            compute_malmquist_weights([1.0, 1.0], [0.5, -0.1])

        gate = DisjointInspiralRingdownGate(
            inspiral_start_s=-2.0,
            inspiral_end_s=-0.001,
            ringdown_start_s=0.006,
            ringdown_end_s=0.100,
            post_transient_gap_s=0.006,
        )
        # Positive GW250114-like disjoint posterior passes and embeds O4b GR concordance disclosure
        insp_ok = [(33.6, 0.05, 32.2, 0.05), (34.0, 0.08, 31.8, 0.04), (33.1, 0.03, 32.5, 0.06)]
        rd_ok = [(62.7, 0.68), (63.1, 0.67), (62.2, 0.69)]
        ev_ok = evaluate_kerr_area_posterior(
            gate=gate,
            inspiral_samples=insp_ok,
            ringdown_samples=rd_ok,
            p_det=[0.85, 0.80, 0.90],
            require_area_theorem_pass=True,
        )
        self.assertTrue(ev_ok["area_theorem_consistent"])
        self.assertEqual(ev_ok["p_delta_a_positive_malmquist"], 1.0)
        self.assertEqual(ev_ok["o4b_gr_concordance_disclosure"]["zenodo_id"], O4B_GR_CONCORDANCE_DISCLOSURE["zenodo_id"])

        # Planted Delta A < 0 Hawking area violation mutant MUST fail closed when asserted!
        rd_bad = [(42.0, 0.95), (41.5, 0.96), (40.0, 0.98)]
        with self.assertRaisesRegex(ValueError, "c2_hawking_area_violation"):
            evaluate_kerr_area_posterior(
                gate=gate,
                inspiral_samples=insp_ok,
                ringdown_samples=rd_bad,
                p_det=[0.85, 0.80, 0.90],
                require_area_theorem_pass=True,
            )

    def test_c2_spdx_surfaces_attribution_and_scripts_compile(self) -> None:
        self.assertEqual(len(C2_LVK_ARCHIVES), 4)
        self.assertEqual(
            validate_c2_archive_surface("gw250114_gwosc_strain", target_surface="physproof_cc0"),
            "CC0_PUBLIC_DOMAIN",
        )
        with self.assertRaisesRegex(ValueError, "c2_non_cc0_surface_violation"):
            validate_c2_archive_surface("zenodo_17602505", target_surface="physproof_cc0")
        with self.assertRaisesRegex(ValueError, "c2_non_cc0_surface_violation"):
            validate_c2_archive_surface("zenodo_16740117", target_surface="r2_public")
        attr = build_c2_attribution_manifest({})
        self.assertTrue(attr["zero_bundled_raw_data"])
        self.assertEqual(len(attr["archives"]), 4)
        verify_c2_embedded_syntax(build_c2_cpu_staging_script())
        verify_c2_embedded_syntax(build_c2_gpu_fp64_script())

    def test_wave3_witness_assemblers_and_transfer_sibling_guards(self) -> None:
        # C4 attribution & witness assembly (zero PII, planted transpose mutant verified caught)
        attr4 = build_c4_attribution_manifest({"union3_v1_0_1": {"sha256": "a" * 64, "bytes": 123}})
        self.assertTrue(attr4["zero_bundled_raw_data"])
        self.assertEqual(len(attr4["primary_datasets"]), 4)

        w4 = assemble_c4_witness(
            stage_manifest={"packages": {"blackjax": "1.7.1"}, "checks": {"desi_dr2_live_bao": {"n_points": 13}}},
            gpu_results={"device": "NVIDIA A100-SXM4-80GB", "dtype": "float64", "nss_runs": []},
            stage_run_meta={"sku": "cpu-highram", "cu_spent": 0.01},
            gpu_run_meta={"sku": "a100", "cu_spent": 0.50},
        )
        self.assertTrue(w4["desi_dr2_typed_bao_audit"]["planted_z233_transpose_mutant_rejected"])
        self.assertEqual(w4["desi_dr3_precommitment"]["causal_status"], "ProspectivePreCommitted")

        # C2 witness assembly verifies all 4 negative controls + O4b disclosure
        w2 = assemble_c2_witness(
            stage_manifest={},
            gpu_results={"device": "NVIDIA A100-SXM4-80GB", "dtype": "float64", "t0_sweeps": []},
            stage_run_meta={"sku": "cpu-highram", "cu_spent": 0.01},
            gpu_run_meta={"sku": "a100", "cu_spent": 0.25},
        )
        self.assertTrue(all(w2["negative_controls"].values()))
        self.assertEqual(w2["o4b_gr_concordance_disclosure"]["zenodo_id"], 24860081)

        # CliColabBackend upload/download MUST refuse sibling sessions fail-closed!
        be = CliColabBackend()
        with self.assertRaises(SiblingSessionProtectionError):
            be.upload_file("physproof", "x", "/tmp/x")
        with self.assertRaises(SiblingSessionProtectionError):
            be.download_file("rung2-pi-audit", "/tmp/x", "x")
        with self.assertRaises(SiblingSessionProtectionError):
            be.stop_session("pi-lab-num")

    def test_c2_unconditional_detector_to_source_frame_guard(self) -> None:
        # Unconditional detector->source conversion handles late-t0 masses < 65 Msun without a threshold jump
        self.assertAlmostEqual(convert_detector_to_source_mass(64.331, 0.08558), 59.259566, places=5)
        with self.assertRaisesRegex(ValueError, "c2_invalid_redshift"):
            convert_detector_to_source_mass(64.331, -0.01)
        with self.assertRaisesRegex(ValueError, "c2_invalid_bh_mass"):
            convert_detector_to_source_mass(0.0, 0.08558)

        # Uniform converted source frame passes; mixed detector/source frames fail closed!
        assert_consistent_source_frame([
            {"t0_tag": "rd220_t0_12M", "frame": "detector_converted_to_source"},
            {"t0_tag": "rd220_t0_15M", "frame": "detector_converted_to_source"},
        ])
        with self.assertRaisesRegex(ValueError, "c2_mixed_mass_frame_violation"):
            assert_consistent_source_frame([
                {"t0_tag": "rd220_t0_12M", "frame": "detector_converted_to_source"},
                {"t0_tag": "rd220_t0_15M", "frame": "source"},
            ])
        with self.assertRaisesRegex(ValueError, "c2_mixed_mass_frame_violation"):
            assemble_c2_witness(
                stage_manifest={
                    "disjoint_posteriors_extracted": {
                        "ringdown_files": [
                            {"t0_tag": "rd220_t0_12M", "frame": "detector_converted_to_source"},
                            {"t0_tag": "rd220_t0_15M", "frame": "source"},
                        ]
                    }
                },
                gpu_results={"device": "cpu", "dtype": "float64", "t0_sweeps": []},
                stage_run_meta={"sku": "cpu-highram", "cu_spent": 0.05},
                gpu_run_meta={"sku": "cpu-highram", "cu_spent": 0.001},
            )
        # Ensure retired > 65.0 detector-frame heuristic never returns in staging script!
        s1 = build_c2_cpu_staging_script()
        self.assertNotIn("> 65.0", s1)

    def test_c4_gpu_script_emits_live_split_rhat_and_bulk_ess(self) -> None:
        s2 = build_c4_gpu_fp64_script()
        verify_c4_embedded_syntax(s2)
        self.assertIn("def _split_rhat_ess(", s2)
        self.assertIn("nuts_split_rhat_max", s2)
        self.assertIn("nuts_bulk_ess_min", s2)
        self.assertIn("nss_kish_ess", s2)


if __name__ == "__main__":
    unittest.main()
