"""Zero-dependency unit tests for GPU-6 (`campaigns/gw250114_disjoint_area.py`)."""

from __future__ import annotations

import math
import unittest

from campaigns.c2_lvk_kerr_area import kerr_area_physical_km2
from campaigns.gw250114_disjoint_area import (
    DEFAULT_BOOTSTRAP_SEED,
    FIXED_COMPOSITE_PRIOR_P_GROW,
    GW250114_ARCHIVES,
    RETIRED_C2_FIXED_A_INIT_KM2,
    FixedDecisionRule,
    SameClockDisjointWindow,
    assert_epistemic_grade_ceiling,
    assert_nondegenerate_premerger_posterior,
    build_gpu6_attribution_manifest,
    classify_area_growth_verdict,
    compute_empirical_bf_grow,
    compute_exact_pairwise_area_stats,
    compute_pairwise_area_bootstrap,
    compute_weighted_mixture_area_stats,
    compute_weighted_mixture_bootstrap,
    evaluate_disjoint_gw250114_pair,
    geom_det_to_source_km2_scale,
    kerr_area_geom_msun2,
    make_gw250114_same_clock_window,
    onesided_gaussian_sigma_from_prob,
    run_gpu6_negative_controls,
    validate_bootstrap_config,
    validate_common_area_frame_and_units,
    validate_fixed_decision_rule,
    validate_gw250114_spdx_surface,
    validate_same_clock_disjoint_window,
)


def _deterministic_spread(center: float, half_span: float, n: int) -> list[float]:
    return [center + half_span * ((2.0 * i) / (n - 1) - 1.0) for i in range(n)]


class TestGpu6Gw250114DisjointArea(unittest.TestCase):
    def test_kerr_area_geom_and_redshift_scaling(self) -> None:
        a_geom = kerr_area_geom_msun2(62.7, 0.68)
        a_phys = kerr_area_physical_km2(62.7, 0.68)
        self.assertAlmostEqual(a_geom * geom_det_to_source_km2_scale(0.0), a_phys, places=6)
        self.assertAlmostEqual(
            kerr_area_geom_msun2(30.0, 0.0),
            2.0 * kerr_area_geom_msun2(30.0, 1.0),
            places=6,
        )
        with self.assertRaisesRegex(ValueError, "gw250114_invalid_mass"):
            kerr_area_geom_msun2(0.0, 0.5)
        with self.assertRaisesRegex(ValueError, "gw250114_super_extremal_spin"):
            kerr_area_geom_msun2(60.0, 1.01)
        with self.assertRaisesRegex(ValueError, "gw250114_invalid_redshift"):
            geom_det_to_source_km2_scale(-0.01)

    def test_onesided_gaussian_sigma_helper(self) -> None:
        # P_grow = 0.999886 corresponds to ~3.686 one-sided Gaussian sigma, NOT 4.31!
        z_999886 = onesided_gaussian_sigma_from_prob(0.999886)
        self.assertIsNotNone(z_999886)
        self.assertAlmostEqual(z_999886, 3.6858, places=3)
        self.assertAlmostEqual(onesided_gaussian_sigma_from_prob(0.5), 0.0, places=9)
        self.assertAlmostEqual(onesided_gaussian_sigma_from_prob(0.95), 1.64485, places=4)
        self.assertAlmostEqual(onesided_gaussian_sigma_from_prob(0.05), -1.64485, places=4)
        self.assertIsNone(onesided_gaussian_sigma_from_prob(1.0))
        self.assertIsNone(onesided_gaussian_sigma_from_prob(0.0))

    def test_nondegenerate_premerger_guard_kills_fixed_constant_shortcut(self) -> None:
        good_init = _deterministic_spread(129_000.0, 22_000.0, 120)
        chk = assert_nondegenerate_premerger_posterior(good_init)
        self.assertGreater(chk["rel_std"], 0.05)

        # Retired fixed-constant shortcut (237,223.1 km^2, zero uncertainty) MUST fail closed!
        with self.assertRaisesRegex(ValueError, "gw250114_degenerate_premerger_posterior"):
            assert_nondegenerate_premerger_posterior([RETIRED_C2_FIXED_A_INIT_KM2] * 200)

        # Near-degenerate jitter (< 1e-4 relative std) MUST fail closed!
        tiny_jitter = _deterministic_spread(237_223.1, 1.0, 200)
        with self.assertRaisesRegex(ValueError, "gw250114_degenerate_premerger_posterior"):
            assert_nondegenerate_premerger_posterior(tiny_jitter)

        # Too few samples MUST fail closed!
        with self.assertRaisesRegex(ValueError, "gw250114_degenerate_premerger_posterior"):
            assert_nondegenerate_premerger_posterior(_deterministic_spread(129_000.0, 20_000.0, 12))

        # Non-positive sample MUST fail closed!
        bad_init = _deterministic_spread(129_000.0, 20_000.0, 80)
        bad_init[0] = -10.0
        with self.assertRaisesRegex(ValueError, "gw250114_invalid_area_samples"):
            assert_nondegenerate_premerger_posterior(bad_init)

    def test_same_clock_disjoint_window_rejects_mixed_clocks_and_overlaps(self) -> None:
        # Valid same-clock window (-40 t_M vs +10.5 t_Mf -> 17.6985 ms gap on geocenter, H1, L1)
        for clock in ("geocenter", "H1", "L1"):
            win = make_gw250114_same_clock_window(t_lt_M=-40.0, t_gt_Mf=10.5, clock_frame=clock)
            cert = validate_same_clock_disjoint_window(win)
            self.assertTrue(cert["disjoint_verified"])
            self.assertEqual(cert["verification_scope"], "declared_code_config_only_not_raw_file_timestamps")
            self.assertEqual(cert["clock_frame"], clock)
            self.assertAlmostEqual(cert["actual_gap_ms"], 17.6985, places=3)

        # Mixed-clock bug (H1 peak vs geocenter t_0) MUST fail closed!
        mixed = SameClockDisjointWindow(
            inspiral_clock_frame="H1",
            ringdown_clock_frame="geocenter",
            inspiral_start_s=1420878139.8,
            inspiral_end_s=1420878141.220459,
            ringdown_start_s=1420878141.235932,
            ringdown_end_s=1420878141.835932,
            required_gap_s=0.010,
        )
        with self.assertRaisesRegex(ValueError, "gw250114_mixed_clock_frame"):
            validate_same_clock_disjoint_window(mixed)

        # Touching same-clock window (t_<=0M vs t_>=0M) MUST fail closed!
        with self.assertRaisesRegex(ValueError, "gw250114_window_overlap_or_insufficient_gap"):
            validate_same_clock_disjoint_window(make_gw250114_same_clock_window(t_lt_M=0.0, t_gt_Mf=0.0))

        # Full-IMR mode label MUST fail closed even with disjoint timestamps!
        imr_win = make_gw250114_same_clock_window(
            t_lt_M=-40.0, t_gt_Mf=10.5, inspiral_mode="nrsur7dq4_full"
        )
        with self.assertRaisesRegex(ValueError, "gw250114_full_imr_mode_banned"):
            validate_same_clock_disjoint_window(imr_win)

    def test_common_frame_and_units_guard(self) -> None:
        ok = validate_common_area_frame_and_units(
            inspiral_frame="detector_frame",
            ringdown_frame="detector_frame",
            inspiral_units="geom_msun2",
            ringdown_units="geom_msun2",
        )
        self.assertEqual(ok["frame"], "detector_frame")
        with self.assertRaisesRegex(ValueError, "gw250114_frame_or_unit_mismatch"):
            validate_common_area_frame_and_units(
                inspiral_frame="source_frame",
                ringdown_frame="detector_frame",
                inspiral_units="km2",
                ringdown_units="km2",
            )
        with self.assertRaisesRegex(ValueError, "gw250114_frame_or_unit_mismatch"):
            validate_common_area_frame_and_units(
                inspiral_frame="detector_frame",
                ringdown_frame="detector_frame",
                inspiral_units="km2",
                ringdown_units="geom_msun2",
            )

    def test_exact_pairwise_convolution_matches_bruteforce_and_catches_shortcut_flip(self) -> None:
        a_init = _deterministic_spread(130_000.0, 20_000.0, 60)
        a_final = _deterministic_spread(185_000.0, 35_000.0, 70)
        stats = compute_exact_pairwise_area_stats(a_init, a_final, a_init_fixed_shortcut=130_000.0)

        # Brute-force all 4,200 pairs explicitly
        diffs = sorted(af - ai for af in a_final for ai in a_init)
        fracs = sorted((af - ai) / ai for af in a_final for ai in a_init)
        n_pairs = len(diffs)
        self.assertEqual(stats["n_exact_pairs"], n_pairs)

        bf_p_grow = sum(1 for d in diffs if d > 0.0) / float(n_pairs)
        bf_mean_d = sum(diffs) / float(n_pairs)
        bf_std_d = math.sqrt(sum((d - bf_mean_d) ** 2 for d in diffs) / float(n_pairs))
        bf_mean_r = sum(fracs) / float(n_pairs)
        bf_std_r = math.sqrt(sum((r - bf_mean_r) ** 2 for r in fracs) / float(n_pairs))

        self.assertAlmostEqual(stats["p_grow_exact"], bf_p_grow, places=7)
        self.assertAlmostEqual(stats["x_diff_sigma"], bf_mean_d / bf_std_d, places=3)
        self.assertAlmostEqual(stats["x_frac_sigma"], bf_mean_r / bf_std_r, places=3)

        # Overlap draw counts match brute force
        max_ai = max(a_init)
        min_af = min(a_final)
        self.assertEqual(
            stats["n_ringdown_below_max_premerger"],
            sum(1 for af in a_final if af < max_ai),
        )
        self.assertEqual(
            stats["n_ringdown_le_max_premerger"],
            sum(1 for af in a_final if af <= max_ai),
        )
        self.assertEqual(
            stats["n_premerger_above_min_ringdown"],
            sum(1 for ai in a_init if ai > min_af),
        )

        # Exact linear-interpolated quantiles match brute-force sorted Cartesian product to < 1e-3!
        def lin_q(sorted_arr: list[float], q: float) -> float:
            pos = q * (len(sorted_arr) - 1)
            lo = int(math.floor(pos))
            hi = min(len(sorted_arr) - 1, lo + 1)
            frac = pos - lo
            return sorted_arr[lo] * (1.0 - frac) + sorted_arr[hi] * frac

        self.assertAlmostEqual(stats["delta_a_median"], lin_q(diffs, 0.50), places=3)
        self.assertAlmostEqual(stats["delta_a_ci90"][0], lin_q(diffs, 0.05), places=3)
        self.assertAlmostEqual(stats["delta_a_ci90"][1], lin_q(diffs, 0.95), places=3)
        self.assertAlmostEqual(stats["frac_delta_a_median"], lin_q(fracs, 0.50), places=5)
        self.assertAlmostEqual(stats["frac_delta_a_ci90"][0], lin_q(fracs, 0.05), places=5)
        self.assertAlmostEqual(stats["frac_delta_a_ci90"][1], lin_q(fracs, 0.95), places=5)

        # Width inflation must strictly exceed 1 when pre-merger has uncertainty
        self.assertGreater(stats["shortcut_comparison"]["ci90_width_inflation_ratio"], 1.10)

        # Late-t0 scenario where fixed-constant shortcut falsely reports lo90 > 0, while full posterior crosses 0!
        a_final_late = _deterministic_spread(162_000.0, 26_000.0, 80)  # q05 ~ 138,600 > 130,000
        a_init_wide = _deterministic_spread(130_000.0, 25_000.0, 80)   # q95 ~ 152,500
        late_stats = compute_exact_pairwise_area_stats(
            a_init_wide, a_final_late, a_init_fixed_shortcut=130_000.0
        )
        self.assertGreater(late_stats["shortcut_comparison"]["delta_a_fixed_ci90"][0], 0.0)
        self.assertLessEqual(late_stats["delta_a_ci90"][0], 0.0)
        self.assertTrue(late_stats["shortcut_comparison"]["shortcut_false_positive_ci90_flip"])

    def test_no_overlap_bf_uses_smaller_sample_never_pair_count(self) -> None:
        # Strictly separated lists: N_i = 400, N_f = 250 -> n_pairs = 100,000, n_eff = 250
        a_init = _deterministic_spread(120_000.0, 15_000.0, 400)
        a_final = _deterministic_spread(220_000.0, 20_000.0, 250)
        stats = compute_exact_pairwise_area_stats(a_init, a_final)
        prior_odds = FIXED_COMPOSITE_PRIOR_P_GROW / (1.0 - FIXED_COMPOSITE_PRIOR_P_GROW)
        expected_smaller_bound = 250.0 / prior_odds

        self.assertEqual(stats["violating_pairs"], 0)
        self.assertEqual(stats["n_ringdown_below_max_premerger"], 0)
        self.assertTrue(stats["no_overlap_in_samples"])
        self.assertTrue(stats["bf_is_lower_bound"])
        self.assertEqual(stats["bf_bound_n_eff"], 250)
        self.assertAlmostEqual(stats["bf_grow"], expected_smaller_bound, places=2)
        self.assertIn("no overlap in the samples", stats["bf_display"])
        # Must NEVER approach pair-count inflation (100,000 / prior_odds ~ 54,375)
        self.assertLess(stats["bf_grow"], expected_smaller_bound + 1.0)
        self.assertIsNone(stats["p_grow_gaussian_onesided_sigma"])

        # Direct negative checks on compute_empirical_bf_grow
        with self.assertRaisesRegex(ValueError, "gw250114_invalid_n_eff_override"):
            compute_empirical_bf_grow(
                grow_pairs=400 * 250,
                n_init=400,
                n_final=250,
                p_prior_grow=FIXED_COMPOSITE_PRIOR_P_GROW,
                n_eff_override=300,  # exceeds min(400, 250)
            )
        with self.assertRaisesRegex(ValueError, "gw250114_invalid_grow_pairs"):
            compute_empirical_bf_grow(
                grow_pairs=400 * 250 + 1,
                n_init=400,
                n_final=250,
                p_prior_grow=FIXED_COMPOSITE_PRIOR_P_GROW,
            )

    def test_bootstrap_reproducibility_intervals_and_config_guards(self) -> None:
        a_init = _deterministic_spread(130_000.0, 22_000.0, 80)
        a_final = _deterministic_spread(175_000.0, 30_000.0, 70)
        stats = compute_exact_pairwise_area_stats(a_init, a_final)

        b1 = compute_pairwise_area_bootstrap(a_init, a_final, n_bootstrap=250, seed=DEFAULT_BOOTSTRAP_SEED)
        b2 = compute_pairwise_area_bootstrap(a_init, a_final, n_bootstrap=250, seed=DEFAULT_BOOTSTRAP_SEED)
        self.assertEqual(b1, b2)  # exact deterministic fixed-seed reproducibility

        # Bootstrap 95% CIs bracket exact point estimates cleanly
        self.assertLessEqual(b1["p_grow_ci95"][0], stats["p_grow_exact"])
        self.assertGreaterEqual(b1["p_grow_ci95"][1], stats["p_grow_exact"])
        self.assertLessEqual(b1["x_diff_ci95"][0], stats["x_diff_sigma"])
        self.assertGreaterEqual(b1["x_diff_ci95"][1], stats["x_diff_sigma"])
        self.assertIsNotNone(b1["bf_grow_ci90"][0])
        self.assertLessEqual(b1["bf_grow_ci95"][0], stats["bf_grow"])

        # Zero-overlap samples -> every bootstrap replicate hits no-overlap -> None BF CI endpoints
        a_final_sep = _deterministic_spread(230_000.0, 15_000.0, 70)
        b_sep = compute_pairwise_area_bootstrap(a_init, a_final_sep, n_bootstrap=200, seed=DEFAULT_BOOTSTRAP_SEED)
        self.assertEqual(b_sep["n_no_overlap_replicates"], 200)
        self.assertTrue(b_sep["bf_ci90_lo_no_overlap"])
        self.assertTrue(b_sep["bf_ci90_hi_no_overlap"])
        self.assertIsNone(b_sep["bf_grow_ci90"][0])
        self.assertIsNone(b_sep["bf_grow_ci90"][1])

        # Fail-closed bootstrap config guards
        with self.assertRaisesRegex(ValueError, "gw250114_invalid_bootstrap_replicates"):
            validate_bootstrap_config(n_bootstrap=50, seed=DEFAULT_BOOTSTRAP_SEED)
        with self.assertRaisesRegex(ValueError, "gw250114_invalid_bootstrap_replicates"):
            validate_bootstrap_config(n_bootstrap=True, seed=DEFAULT_BOOTSTRAP_SEED)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "gw250114_invalid_bootstrap_seed"):
            validate_bootstrap_config(n_bootstrap=250, seed=-1)
        with self.assertRaisesRegex(ValueError, "gw250114_invalid_bootstrap_seed"):
            validate_bootstrap_config(n_bootstrap=250, seed=False)  # type: ignore[arg-type]

    def test_weighted_mixture_matches_duplication_without_inflating_pairs(self) -> None:
        a_init = _deterministic_spread(128_000.0, 20_000.0, 80)
        comp_rd = _deterministic_spread(180_000.0, 30_000.0, 120)
        comp_pr = _deterministic_spread(192_000.0, 28_000.0, 60)

        mix = compute_weighted_mixture_area_stats(a_init, [comp_rd, comp_pr], [0.5, 0.5])
        dup = compute_exact_pairwise_area_stats(a_init, comp_rd + comp_pr + comp_pr)

        # Point estimates match equal-pipeline weighting identically, while n_final stays 180 (not 240)!
        self.assertEqual(mix["n_final"], 180)
        self.assertEqual(mix["n_exact_pairs"], 80 * 180)
        self.assertAlmostEqual(mix["p_grow_exact"], dup["p_grow_exact"], places=7)
        self.assertAlmostEqual(mix["x_diff_sigma"], dup["x_diff_sigma"], places=3)
        self.assertAlmostEqual(mix["x_frac_sigma"], dup["x_frac_sigma"], places=3)
        self.assertAlmostEqual(mix["bf_grow"], dup["bf_grow"], places=2)
        self.assertAlmostEqual(mix["mixture_kish_n_eff_final"], 1.0 / (0.25 / 120.0 + 0.25 / 60.0), places=2)

        # Stratified bootstrap preserves true component sizes [120, 60]
        mboot = compute_weighted_mixture_bootstrap(
            a_init, [comp_rd, comp_pr], [0.5, 0.5], n_bootstrap=200, seed=DEFAULT_BOOTSTRAP_SEED
        )
        self.assertEqual(mboot["component_sizes"], [120, 60])
        self.assertLessEqual(mboot["p_grow_ci95"][0], mix["p_grow_exact"])
        self.assertGreaterEqual(mboot["p_grow_ci95"][1], mix["p_grow_exact"])

        # Negative tests: invalid weights MUST fail closed
        with self.assertRaisesRegex(ValueError, "gw250114_invalid_mixture_weights"):
            compute_weighted_mixture_area_stats(a_init, [comp_rd, comp_pr], [0.6, 0.6])
        with self.assertRaisesRegex(ValueError, "gw250114_invalid_mixture_weights"):
            compute_weighted_mixture_area_stats(a_init, [comp_rd, comp_pr], [1.0, 0.0])

    def test_fixed_decision_rule_and_verdict_classification(self) -> None:
        rule_220 = FixedDecisionRule(model_family="220", t0_valid_min_M=10.5)
        validate_fixed_decision_rule(rule_220)

        # Need >= 184 draws for honest smaller-sample no-overlap BF >= 100 at p_prior=0.6478
        a_init = _deterministic_spread(128_000.0, 18_000.0, 250)
        a_final_strong = _deterministic_spread(220_000.0, 25_000.0, 250)
        st_strong = compute_exact_pairwise_area_stats(a_init, a_final_strong)
        self.assertEqual(
            classify_area_growth_verdict(st_strong, t0_M=10.5, rule=rule_220)["verdict"],
            "STRONG_GROWTH",
        )
        # Early t0 < 10.5M MUST be tagged PRE_VALIDITY_TRANSIENT even with huge Delta A!
        self.assertEqual(
            classify_area_growth_verdict(st_strong, t0_M=3.0, rule=rule_220)["verdict"],
            "PRE_VALIDITY_TRANSIENT",
        )

        # Broad late-time posterior straddling zero -> INCONCLUSIVE_BROAD
        a_final_broad = _deterministic_spread(145_000.0, 45_000.0, 100)
        st_broad = compute_exact_pairwise_area_stats(a_init, a_final_broad)
        self.assertEqual(
            classify_area_growth_verdict(st_broad, t0_M=20.0, rule=rule_220)["verdict"],
            "INCONCLUSIVE_BROAD",
        )

        # Area decrease -> TENSION_DECREASE
        a_final_shrink = _deterministic_spread(80_000.0, 12_000.0, 100)
        st_shrink = compute_exact_pairwise_area_stats(a_init, a_final_shrink)
        self.assertEqual(
            classify_area_growth_verdict(st_shrink, t0_M=12.0, rule=rule_220)["verdict"],
            "TENSION_DECREASE",
        )

        # Weakening fixed thresholds MUST fail closed!
        with self.assertRaisesRegex(ValueError, "gw250114_decision_rule_weakened"):
            validate_fixed_decision_rule(FixedDecisionRule(model_family="220", t0_valid_min_M=6.0))
        with self.assertRaisesRegex(ValueError, "gw250114_decision_rule_weakened"):
            validate_fixed_decision_rule(
                FixedDecisionRule(model_family="220+221", t0_valid_min_M=6.0, strong_x_diff_min=2.0)
            )

    def test_spdx_surface_pickle_ban_and_epistemic_grade_ceiling(self) -> None:
        self.assertEqual(len(GW250114_ARCHIVES), 3)
        self.assertEqual(
            validate_gw250114_spdx_surface("zenodo_16877102", target_surface="forge_runtime"),
            "CC_BY_4_RUNTIME_ONLY",
        )
        self.assertEqual(
            validate_gw250114_spdx_surface("zenodo_17018009", target_surface="forge_runtime"),
            "PERMISSIVE_RUNTIME",
        )
        self.assertEqual(
            validate_gw250114_spdx_surface("gw250114_gwosc_strain", target_surface="physproof_cc0"),
            "CC0_PUBLIC_DOMAIN",
        )
        with self.assertRaisesRegex(ValueError, "gw250114_non_cc0_surface_violation"):
            validate_gw250114_spdx_surface("zenodo_16877102", target_surface="physproof_cc0")
        with self.assertRaisesRegex(ValueError, "gw250114_non_cc0_surface_violation"):
            validate_gw250114_spdx_surface("zenodo_17018009", target_surface="r2_public")
        with self.assertRaisesRegex(ValueError, "gw250114_pickle_forbidden"):
            validate_gw250114_spdx_surface("zenodo_16877102", target_surface="forge_runtime", allow_pickle=True)

        # Epistemic grade ceiling: E3.5 allowed, E4 rejected, kernel_authority != 0 rejected
        assert_epistemic_grade_ceiling("E3.5")
        assert_epistemic_grade_ceiling("E3")
        with self.assertRaisesRegex(ValueError, "gw250114_grade_ceiling_exceeded"):
            assert_epistemic_grade_ceiling("E4")
        with self.assertRaisesRegex(ValueError, "gw250114_kernel_authority_violation"):
            assert_epistemic_grade_ceiling("E3.5", kernel_authority=1)

    def test_positive_controls_clean_disjoint_pipeline(self) -> None:
        """Pure positive-control path for guard mutation testing (valid inputs only)."""
        self.assertEqual(
            validate_gw250114_spdx_surface("zenodo_16877102", target_surface="forge_runtime", allow_pickle=False),
            "CC_BY_4_RUNTIME_ONLY",
        )
        assert_epistemic_grade_ceiling("E3.5", kernel_authority=0)
        validate_bootstrap_config(n_bootstrap=200, seed=DEFAULT_BOOTSTRAP_SEED)
        win = make_gw250114_same_clock_window(t_lt_M=-40.0, t_gt_Mf=10.5, clock_frame="geocenter")
        rule = FixedDecisionRule(model_family="220", t0_valid_min_M=10.5)
        a_init = _deterministic_spread(128_000.0, 20_000.0, 250)
        a_final = _deterministic_spread(220_000.0, 25_000.0, 250)
        res = evaluate_disjoint_gw250114_pair(
            window=win,
            a_init=a_init,
            a_final=a_final,
            t0_M=10.5,
            rule=rule,
            aux_redshift_z=0.085579,
            include_bootstrap=True,
            n_bootstrap=200,
            bootstrap_seed=DEFAULT_BOOTSTRAP_SEED,
        )
        self.assertEqual(res["epistemic_grade"], "E3.5")
        self.assertEqual(res["decision"]["verdict"], "STRONG_GROWTH")
        self.assertTrue(res["stats"]["no_overlap_in_samples"])
        self.assertEqual(res["stats"]["bf_bound_n_eff"], 250)
        self.assertGreater(res["aux_source_km2"]["delta_a_ci90_km2"][0], 0.0)
        mix = compute_weighted_mixture_area_stats(
            a_init, [a_final[:150], a_final[150:]], [0.5, 0.5]
        )
        self.assertEqual(mix["n_final"], 250)

    def test_end_to_end_evaluate_pair_negative_controls_and_attribution(self) -> None:
        win = make_gw250114_same_clock_window(t_lt_M=-40.0, t_gt_Mf=10.5, clock_frame="geocenter")
        rule = FixedDecisionRule(model_family="220", t0_valid_min_M=10.5)
        res = evaluate_disjoint_gw250114_pair(
            window=win,
            a_init=_deterministic_spread(128_000.0, 20_000.0, 250),
            a_final=_deterministic_spread(220_000.0, 25_000.0, 250),
            t0_M=10.5,
            rule=rule,
            aux_redshift_z=0.085579,
            include_bootstrap=True,
            n_bootstrap=200,
            bootstrap_seed=DEFAULT_BOOTSTRAP_SEED,
        )
        self.assertEqual(res["epistemic_grade"], "E3.5")
        self.assertEqual(res["decision"]["verdict"], "STRONG_GROWTH")
        self.assertIn("aux_source_km2", res)
        self.assertIn("bootstrap", res)
        self.assertGreater(res["aux_source_km2"]["delta_a_ci90_km2"][0], 0.0)

        controls = run_gpu6_negative_controls()
        self.assertEqual(len(controls), 11)
        self.assertTrue(all(controls.values()), f"Negative controls failed: {controls}")

        attr = build_gpu6_attribution_manifest({})
        self.assertTrue(attr["zero_bundled_raw_data"])
        self.assertEqual(attr["epistemic_grade_ceiling"], "E3.5")
        self.assertEqual(len(attr["archives"]), 3)


if __name__ == "__main__":
    unittest.main()
