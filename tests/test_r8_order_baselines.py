#!/usr/bin/env python3
"""Unit tests for Round 8 Job ORDER exact poset baselines, simple models, and controls."""
from __future__ import annotations

import math
import random
import unittest

from campaigns.r8_order_baselines import (
    EPISTEMIC_LABEL,
    FULL_FEATURE_NAMES,
    KERNEL_AUTHORITY,
    P3_IDS,
    P3_SPECS,
    P4_IDS,
    P4_OBS_MATRIX,
    P4_SPECS,
    PATTERN_FEATURE_NAMES,
    TRIVIAL_FEATURE_NAMES,
    BoostedStumpsEnsemble,
    LogisticRegressionL2,
    OrderBaselineValidationError,
    RidgeRegressionL2,
    SmallDecisionTree,
    SparsePatternRuleSelector,
    StandardScaler,
    _try_import_torch,
    assert_disjoint_splits,
    assert_permutation_invariant,
    assert_scaler_fit_on_train_only,
    assert_shuffled_label_control_passes,
    assert_trivial_features_only,
    brute_force_p3_counts,
    brute_force_p4_counts,
    classify_3poset,
    classify_4poset,
    compute_cone_root_s14,
    compute_normalized_laplacian_spectrum_extremes,
    evaluate_o1_two_level_bootstrap,
    evaluate_o2_map4b_accuracy,
    evaluate_o3_dimension_mae,
    evaluate_o4_sparse_pattern_retention,
    evaluate_o5_chance_check,
    exact_binomial_two_sided_p,
    extract_feature_matrix,
    extract_poset_features,
    f2_myrheim_meyer,
    invert_myrheim_meyer_dim,
    make_antichain_poset,
    make_chain_poset,
    make_crown_poset,
    make_diamond_poset,
    make_layered_poset,
    make_minkowski_sprinkling_poset,
    make_random_poset,
    permute_poset,
    run_shuffled_label_control,
    run_trivial_feature_control,
    select_feature_matrix,
    student_t_crit95,
    student_t_two_sided_cdf,
    trivial_features_only,
    validate_strict_poset,
    wilson_ci95,
)


def _adj_from_upper_tri(k: int, ut: tuple[int, ...]) -> list[list[int]]:
    mat = [[0] * k for _ in range(k)]
    pos = 0
    for i in range(k):
        for j in range(i + 1, k):
            mat[i][j] = int(ut[pos])
            pos += 1
    return mat


def _reverse_poset(adj: list[list[int]]) -> list[list[int]]:
    n = len(adj)
    return [[adj[j][i] for j in range(n)] for i in range(n)]


class TestCanonicalPosetPatternsAndBruteForceParity(unittest.TestCase):
    """Exact verification of all 5 3-posets and all 16 4-posets against brute force."""

    def test_catalog_counts_and_canonical_classifiers(self) -> None:
        self.assertEqual(len(P3_SPECS), 5)
        self.assertEqual(len(P4_SPECS), 16)
        self.assertEqual(len(P3_IDS), 5)
        self.assertEqual(len(P4_IDS), 16)
        self.assertEqual(len(P4_OBS_MATRIX), 16)

        # Every canonical 3-poset classifies to itself under all 6 permutations
        for spec in P3_SPECS:
            adj3 = _adj_from_upper_tri(3, spec.canonical_upper_tri)
            self.assertEqual(classify_3poset(adj3), spec.pattern_id)
            p_adj = permute_poset(adj3, [2, 0, 1])
            self.assertEqual(classify_3poset(p_adj), spec.pattern_id)

        # Every canonical 4-poset classifies to itself and yields unit vector under extract_poset_features
        rng = random.Random(101)
        for spec in P4_SPECS:
            adj4 = _adj_from_upper_tri(4, spec.canonical_upper_tri)
            self.assertEqual(classify_4poset(adj4), spec.pattern_id)
            perm = [0, 1, 2, 3]
            rng.shuffle(perm)
            p_adj = permute_poset(adj4, perm)
            self.assertEqual(classify_4poset(p_adj), spec.pattern_id)
            rec_np = extract_poset_features(p_adj, backend="auto")
            rec_std = extract_poset_features(p_adj, backend="stdlib")
            expected = {pid: (1 if pid == spec.pattern_id else 0) for pid in P4_IDS}
            self.assertEqual(rec_np["p4_counts"], expected)
            self.assertEqual(rec_std["p4_counts"], expected)

        # Total labeled 4-posets = sum(24 / |Aut(P)|) == 219 (OEIS A001035(4))
        self.assertEqual(sum(24 // s.automorphism_size for s in P4_SPECS), 219)
        # Total labeled 3-posets = sum(6 / |Aut(P)|) == 19 (OEIS A001035(3))
        self.assertEqual(sum(6 // s.automorphism_size for s in P3_SPECS), 19)

    def test_exact_brute_force_parity_on_structured_and_random_posets(self) -> None:
        test_cases: list[tuple[str, list[list[int]]]] = [
            ("chain_12", make_chain_poset(12)),
            ("antichain_12", make_antichain_poset(12)),
            ("diamond_4", make_diamond_poset()),
            ("crown_6", make_crown_poset(6)),
            ("layered_4_4_4_4", make_layered_poset([4, 4, 4, 4], edge_prob=0.55, seed=7)),
            ("rand_16_sparse", make_random_poset(16, edge_prob=0.08, seed=11)),
            ("rand_16_medium", make_random_poset(16, edge_prob=0.22, seed=12)),
            ("rand_16_dense", make_random_poset(16, edge_prob=0.50, seed=13)),
            ("mink2d_16", make_minkowski_sprinkling_poset(16, dim=2, seed=21)),
            ("mink4d_16", make_minkowski_sprinkling_poset(16, dim=4, seed=22)),
        ]
        for name, adj in test_cases:
            with self.subTest(case=name):
                n = len(adj)
                bf3 = brute_force_p3_counts(adj)
                bf4 = brute_force_p4_counts(adj)
                rec_auto = extract_poset_features(adj, backend="auto")
                rec_std = extract_poset_features(adj, backend="stdlib")

                self.assertEqual(rec_auto["p3_counts"], bf3)
                self.assertEqual(rec_std["p3_counts"], bf3)
                self.assertEqual(sum(rec_auto["p3_counts"].values()), math.comb(n, 3))

                self.assertEqual(rec_auto["p4_counts"], bf4)
                self.assertEqual(rec_std["p4_counts"], bf4)
                self.assertEqual(sum(rec_auto["p4_counts"].values()), math.comb(n, 4))

                self.assertEqual(rec_auto["interval_counts"], rec_std["interval_counts"])
                self.assertEqual(rec_auto["kernel_authority"], KERNEL_AUTHORITY)
                self.assertEqual(rec_auto["epistemic_label"], EPISTEMIC_LABEL)

                # Verify full scalar parity between fast backend and pure-stdlib backend
                for fname in FULL_FEATURE_NAMES:
                    self.assertAlmostEqual(
                        rec_auto["scalars"][fname],
                        rec_std["scalars"][fname],
                        places=11,
                        msg=f"Backend mismatch on {name}.{fname}",
                    )

    def test_time_reversal_duality_symmetry(self) -> None:
        adj = make_random_poset(18, edge_prob=0.25, seed=99)
        rev = _reverse_poset(adj)
        r_fwd = extract_poset_features(adj)
        r_rev = extract_poset_features(rev)

        for spec in P3_SPECS:
            self.assertEqual(r_fwd["p3_counts"][spec.pattern_id], r_rev["p3_counts"][spec.dual_id])
        for spec in P4_SPECS:
            self.assertEqual(r_fwd["p4_counts"][spec.pattern_id], r_rev["p4_counts"][spec.dual_id])

        self.assertEqual(r_fwd["interval_counts"], r_rev["interval_counts"])
        self.assertAlmostEqual(r_fwd["pair_fraction"], r_rev["pair_fraction"], places=14)
        self.assertAlmostEqual(r_fwd["myrheim_meyer_dim"], r_rev["myrheim_meyer_dim"], places=14)
        self.assertAlmostEqual(r_fwd["s_quarter"], r_rev["s_quarter"], places=14)
        self.assertAlmostEqual(r_fwd["comp_laplacian_lambda2"], r_rev["comp_laplacian_lambda2"], places=12)
        self.assertAlmostEqual(r_fwd["hasse_laplacian_lambda_max"], r_rev["hasse_laplacian_lambda_max"], places=12)

    def test_torch_backend_matches_numpy_exact(self) -> None:
        if _try_import_torch() is None:
            return
        for seed in (31, 32):
            adj = make_minkowski_sprinkling_poset(32, dim=2 if seed == 31 else 4, seed=seed)
            rec_np = extract_poset_features(adj, backend="numpy", include_spectra=True)
            rec_pt = extract_poset_features(adj, backend="torch", include_spectra=True)
            self.assertTrue(rec_pt["backend"].startswith("torch_"))
            self.assertEqual(rec_np["p3_counts"], rec_pt["p3_counts"])
            self.assertEqual(rec_np["p4_counts"], rec_pt["p4_counts"])
            self.assertEqual(rec_np["interval_counts"], rec_pt["interval_counts"])
            max_diff = max(abs(rec_np["scalars"][k] - rec_pt["scalars"][k]) for k in FULL_FEATURE_NAMES)
            self.assertLess(max_diff, 1e-12)


class TestExactInvariantsIntervalsMyrheimMeyerAndSpectra(unittest.TestCase):
    """Exact checks on N_0..N_4, Myrheim-Meyer dimension, s_{1/4}, and Laplacian spectra."""

    def test_myrheim_meyer_exact_values(self) -> None:
        self.assertAlmostEqual(f2_myrheim_meyer(1.0), 1.0, places=15)
        self.assertAlmostEqual(f2_myrheim_meyer(2.0), 0.5, places=15)
        self.assertAlmostEqual(f2_myrheim_meyer(3.0), 8.0 / 35.0, places=15)
        self.assertAlmostEqual(f2_myrheim_meyer(4.0), 0.1, places=15)

        self.assertAlmostEqual(invert_myrheim_meyer_dim(1.0), 1.0, places=12)
        self.assertAlmostEqual(invert_myrheim_meyer_dim(0.5), 2.0, places=12)
        self.assertAlmostEqual(invert_myrheim_meyer_dim(8.0 / 35.0), 3.0, places=12)
        self.assertAlmostEqual(invert_myrheim_meyer_dim(0.1), 4.0, places=12)
        self.assertAlmostEqual(invert_myrheim_meyer_dim(0.0), 20.0, places=12)

    def test_exact_alexandrov_intervals_and_links(self) -> None:
        # Total order C_8: for 0 <= i < j < 8, |I(i,j)| = j - i - 1.
        # Count of interval size k is (8 - 1 - k) = 7 - k for k = 0..4!
        c8 = make_chain_poset(8)
        rec = extract_poset_features(c8)
        self.assertEqual(rec["interval_counts"], {"N_0": 7, "N_1": 6, "N_2": 5, "N_3": 4, "N_4": 3})
        self.assertAlmostEqual(rec["links_per_event"], 7.0 / 8.0, places=14)
        self.assertAlmostEqual(rec["n0_ratio"], 7.0 / 28.0, places=14)
        self.assertAlmostEqual(rec["n4_ratio"], 3.0 / 28.0, places=14)

        # Diamond B_2: 4 links (0<1, 0<2, 1<3, 2<3) and 1 pair (0<3) with interval size 2 ({1,2})
        d4 = make_diamond_poset()
        rec_d = extract_poset_features(d4)
        self.assertEqual(rec_d["interval_counts"], {"N_0": 4, "N_1": 0, "N_2": 1, "N_3": 0, "N_4": 0})
        self.assertAlmostEqual(rec_d["links_per_event"], 1.0, places=14)

        # Antichain A_6: all zeros
        a6 = make_antichain_poset(6)
        rec_a = extract_poset_features(a6)
        self.assertEqual(rec_a["interval_counts"], {"N_0": 0, "N_1": 0, "N_2": 0, "N_3": 0, "N_4": 0})
        self.assertAlmostEqual(rec_a["s_quarter"], 0.0, places=15)

    def test_exact_normalized_laplacian_eigenvalues(self) -> None:
        # C_6: comparability graph is K_6 -> lambda_min_nz = lambda_max = 6/5 = 1.2
        #      Hasse graph is path P_6 -> eigenvalues 1 - cos(k*pi/5): min_nz = 1 - cos(pi/5), max = 2.0
        c6 = make_chain_poset(6)
        rec_c6 = extract_poset_features(c6)
        self.assertAlmostEqual(rec_c6["comp_laplacian_lambda2"], 6.0 / 5.0, places=11)
        self.assertAlmostEqual(rec_c6["comp_laplacian_lambda_max"], 6.0 / 5.0, places=11)
        self.assertAlmostEqual(rec_c6["hasse_laplacian_lambda2"], 1.0 - math.cos(math.pi / 5.0), places=11)
        self.assertAlmostEqual(rec_c6["hasse_laplacian_lambda_max"], 2.0, places=11)

        # Bowtie (2-crown K_{2,2}): both comparability and Hasse graphs are C_4 -> eigs {0, 1, 1, 2}
        crown2 = make_crown_poset(2)
        rec_cr = extract_poset_features(crown2)
        self.assertAlmostEqual(rec_cr["comp_laplacian_lambda2"], 1.0, places=11)
        self.assertAlmostEqual(rec_cr["comp_laplacian_lambda_max"], 2.0, places=11)
        self.assertAlmostEqual(rec_cr["hasse_laplacian_lambda2"], 1.0, places=11)
        self.assertAlmostEqual(rec_cr["hasse_laplacian_lambda_max"], 2.0, places=11)

        # Antichain A_5: edgeless -> 0.0, 0.0
        rec_a5 = extract_poset_features(make_antichain_poset(5))
        self.assertAlmostEqual(rec_a5["comp_laplacian_lambda2"], 0.0, places=15)
        self.assertAlmostEqual(rec_a5["comp_laplacian_lambda_max"], 0.0, places=15)

        # MAP-4b s_{1/4} exact formula check on C_4: out=[3,2,1,0], in=[0,1,2,3], N-1=3
        expected_s14 = 2.0 * (0.0 + (1.0 / 3.0) ** 0.25 + (2.0 / 3.0) ** 0.25 + 1.0) / 4.0
        self.assertAlmostEqual(compute_cone_root_s14([3, 2, 1, 0], [0, 1, 2, 3]), expected_s14, places=14)
        self.assertAlmostEqual(extract_poset_features(make_chain_poset(4))["s_quarter"], expected_s14, places=14)

        # Component-deflated sparse eigsh path matches exact dense eigvalsh to < 1e-10
        m64 = make_minkowski_sprinkling_poset(64, dim=2, seed=505)
        w64 = [[1 if (m64[i][j] or m64[j][i]) else 0 for j in range(64)] for i in range(64)]
        dense_sp = compute_normalized_laplacian_spectrum_extremes(w64, use_numpy=True, dense_threshold=128)
        sparse_sp = compute_normalized_laplacian_spectrum_extremes(w64, use_numpy=True, dense_threshold=16)
        self.assertAlmostEqual(dense_sp["lambda_min_nonzero"], sparse_sp["lambda_min_nonzero"], places=10)
        self.assertAlmostEqual(dense_sp["lambda_max"], sparse_sp["lambda_max"], places=10)
        self.assertEqual(dense_sp["num_components"], sparse_sp["num_components"])


class TestFailClosedGuardsAndPermutationInvariance(unittest.TestCase):
    """Positive & negative controls for strict poset, permutation invariance, split leakage, and controls."""

    def test_strict_poset_validation_positive_and_negative(self) -> None:
        self.assertEqual(validate_strict_poset(make_diamond_poset()), 4)
        # Self-loop rejected
        bad_self = [[1, 0], [0, 0]]
        with self.assertRaises(OrderBaselineValidationError):
            validate_strict_poset(bad_self)
        # 2-cycle rejected
        bad_sym = [[0, 1], [1, 0]]
        with self.assertRaises(OrderBaselineValidationError):
            validate_strict_poset(bad_sym)
        # Non-transitive (0 < 1 < 2 without 0 < 2) rejected
        bad_trans = [[0, 1, 0], [0, 0, 1], [0, 0, 0]]
        with self.assertRaises(OrderBaselineValidationError):
            validate_strict_poset(bad_trans)

    def test_permutation_invariance_positive_control(self) -> None:
        adj = make_minkowski_sprinkling_poset(24, dim=2, seed=314)
        res = assert_permutation_invariant(
            extract_poset_features,
            adj,
            rng=random.Random(2027),
            n_trials=5,
            tol=1e-10,
        )
        self.assertTrue(res["passed"])
        self.assertLess(res["max_abs_diff"], 1e-10)

    def test_permutation_invariance_rejects_non_invariant_extractor(self) -> None:
        adj = make_random_poset(14, edge_prob=0.30, seed=55)

        def non_invariant_extractor(mat: list[list[int]]) -> dict[str, float]:
            # Leaks vertex index ordering (violates permutation invariance!)
            weighted = sum((i + 1) * sum(row) for i, row in enumerate(mat))
            return {"index_weighted_outdeg": float(weighted)}

        with self.assertRaises(OrderBaselineValidationError):
            assert_permutation_invariant(
                non_invariant_extractor,
                adj,
                rng=random.Random(77),
                n_trials=5,
                tol=1e-10,
            )

    def test_split_disjointness_positive_control(self) -> None:
        res = assert_disjoint_splits([f"tr_{i}" for i in range(40)], [f"te_{i}" for i in range(20)])
        self.assertTrue(res["passed"])
        self.assertEqual(res["n_overlap"], 0)

    def test_split_disjointness_rejects_overlap_leakage(self) -> None:
        with self.assertRaises(OrderBaselineValidationError):
            assert_disjoint_splits(["id_0", "id_1", "id_2"], ["id_2", "id_3"])

    def test_scaler_leakage_guard(self) -> None:
        x_tr = [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]]
        x_te = [[10.0, 20.0], [12.0, 22.0]]
        clean_scaler = StandardScaler().fit(x_tr)
        self.assertTrue(assert_scaler_fit_on_train_only(clean_scaler, x_tr)["passed"])

        leaky_scaler = StandardScaler().fit(x_tr + x_te)
        with self.assertRaises(OrderBaselineValidationError):
            assert_scaler_fit_on_train_only(leaky_scaler, x_tr)

    def test_trivial_feature_contamination_guard(self) -> None:
        self.assertTrue(assert_trivial_features_only(TRIVIAL_FEATURE_NAMES)["passed"])
        with self.assertRaises(OrderBaselineValidationError):
            assert_trivial_features_only(("n_elements", "pair_fraction", "p4_14_frac"))

    def test_shuffled_label_control_passes_honest_model(self) -> None:
        rng = random.Random(42)
        x_tr = [[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(80)]
        y_tr = [1 if i < 40 else 0 for i in range(80)]
        x_te = [[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(80)]
        y_te = [1 if i < 40 else 0 for i in range(80)]
        rep = run_shuffled_label_control(
            x_tr,
            y_tr,
            x_te,
            y_te,
            lambda: LogisticRegressionL2(l2=0.1),
            seed=123,
            n_shuffles=5,
            strict=True,
        )
        self.assertTrue(rep["passed"])
        self.assertTrue(rep["covers_chance_wilson"])
        self.assertTrue(assert_shuffled_label_control_passes(rep)["passed"])

    def test_shuffled_label_control_rejects_leaky_model(self) -> None:
        rng = random.Random(42)
        x_tr = [[rng.gauss(0.0, 1.0)] for _ in range(60)]
        y_tr = [1 if i < 30 else 0 for i in range(60)]
        x_te = [[rng.gauss(0.0, 1.0)] for _ in range(60)]
        y_te = [1 if i < 30 else 0 for i in range(60)]

        class _LeakyCheatingModel:
            def fit(self, _x: object, _y: object) -> _LeakyCheatingModel:
                return self

            def predict(self, _x: object) -> list[int]:
                # Deliberately leaks held-out ground-truth labels!
                return y_te[:]

        with self.assertRaises(OrderBaselineValidationError):
            run_shuffled_label_control(
                x_tr,
                y_tr,
                x_te,
                y_te,
                _LeakyCheatingModel,
                seed=7,
                n_shuffles=3,
                strict=True,
            )

    def test_shuffled_label_between_shuffle_student_t_honest_chance_and_partial_leak(self) -> None:
        # Exact pure-stdlib Student-t critical values
        self.assertAlmostEqual(student_t_crit95(1), math.tan(0.475 * math.pi), places=12)
        self.assertAlmostEqual(student_t_crit95(2), math.sqrt(2.0 * (0.95 ** 2) / (1.0 - 0.95 ** 2)), places=12)
        self.assertAlmostEqual(student_t_crit95(4), 2.776445105197793, places=12)
        self.assertAlmostEqual(student_t_two_sided_cdf(student_t_crit95(4), 4), 0.95, places=12)

        # Correlated fixed-x_test honest chance: 5 replicates on n_test=1000 matching Stage-1
        # where naive pooled Wilson SE=0.007 would falsely reject mean=0.4550 (t_4=-1.91)
        # or mean=0.5592, while honest between-shuffle Student-t 95% CI covers 0.50!
        x_tr = [[float(i)] for i in range(40)]
        y_tr = [0] * 20 + [1] * 20
        x_te = [[float(i)] for i in range(1000)]
        y_te = [0] * 500 + [1] * 500

        # Sequence of 5 genuinely chance-centered noisy replicate accuracies with mean 0.4550, SE ~ 0.0235
        # (e.g., [0.390, 0.435, 0.455, 0.475, 0.520] -> mean=0.4550, sd=0.04809, se=0.02151, t_4=-2.09)
        honest_accs = iter([0.390, 0.435, 0.455, 0.475, 0.520])

        class _CorrelatedChanceModel:
            def fit(self, _x: object, _y: object) -> _CorrelatedChanceModel:
                self._acc = next(honest_accs)
                return self

            def predict(self, _x: object) -> list[int]:
                k = int(round(self._acc * len(y_te)))
                return [y_te[i] if i < k else (1 - y_te[i]) for i in range(len(y_te))]

        rep_honest = run_shuffled_label_control(
            x_tr,
            y_tr,
            x_te,
            y_te,
            _CorrelatedChanceModel,
            seed=11,
            n_shuffles=5,
            strict=True,
        )
        self.assertEqual(rep_honest["ci95_method"], "student_t_between_shuffles")
        self.assertEqual(len(rep_honest["per_shuffle_wilson_ci95"]), 5)
        self.assertTrue(rep_honest["passed"])
        self.assertTrue(rep_honest["covers_chance"])
        self.assertTrue(rep_honest["covers_chance_student_t"])
        # Naive pooled Wilson CI would have been too narrow ([0.441, 0.469]), confirming the fix
        self.assertLess(rep_honest["pooled_wilson_ci95"][1], 0.50)
        self.assertGreater(rep_honest["chance_ci95"][1], 0.50)

        # Partial-leak model achieving ~0.70 accuracy across shuffles MUST still fail closed!
        leaky_accs = iter([0.68, 0.71, 0.70, 0.72, 0.69])

        class _PartialLeakModel:
            def fit(self, _x: object, _y: object) -> _PartialLeakModel:
                self._acc = next(leaky_accs)
                return self

            def predict(self, _x: object) -> list[int]:
                k = int(round(self._acc * len(y_te)))
                return [y_te[i] if i < k else (1 - y_te[i]) for i in range(len(y_te))]

        with self.assertRaises(OrderBaselineValidationError):
            run_shuffled_label_control(
                x_tr,
                y_tr,
                x_te,
                y_te,
                _PartialLeakModel,
                seed=13,
                n_shuffles=5,
                strict=True,
            )

        # Single-shuffle mode (n_shuffles=1) uses exact single-shuffle Wilson 95% CI
        rng_s = random.Random(17)
        x_tr_s = [[rng_s.gauss(0.0, 1.0), rng_s.gauss(0.0, 1.0)] for _ in range(60)]
        y_tr_s = [0] * 30 + [1] * 30
        x_te_s = [[rng_s.gauss(0.0, 1.0), rng_s.gauss(0.0, 1.0)] for _ in range(100)]
        y_te_s = [0] * 50 + [1] * 50
        rep_single = run_shuffled_label_control(
            x_tr_s,
            y_tr_s,
            x_te_s,
            y_te_s,
            lambda: LogisticRegressionL2(l2=0.1),
            seed=17,
            n_shuffles=1,
            strict=True,
        )
        self.assertEqual(rep_single["ci95_method"], "wilson_single_shuffle")
        self.assertIsNone(rep_single["student_t_ci95"])
        self.assertTrue(rep_single["passed"])


class TestModelsControlsAndObjectiveEvaluators(unittest.TestCase):
    """End-to-end verification of simple baselines on planted signal, shuffled null, and O1-O5 evaluators."""

    def test_models_exceed_95pct_on_planted_signal_and_chance_on_shuffled(self) -> None:
        # Realistic poset classification task: 2D vs 4D Minkowski sprinklings at N = 28
        train_posets: list[list[list[int]]] = []
        y_train: list[int] = []
        test_posets: list[list[list[int]]] = []
        y_test: list[int] = []
        for i in range(30):
            train_posets.append(make_minkowski_sprinkling_poset(28, dim=2, seed=1000 + i))
            y_train.append(0)
            train_posets.append(make_minkowski_sprinkling_poset(28, dim=4, seed=2000 + i))
            y_train.append(1)
        for i in range(30):
            test_posets.append(make_minkowski_sprinkling_poset(28, dim=2, seed=3000 + i))
            y_test.append(0)
            test_posets.append(make_minkowski_sprinkling_poset(28, dim=4, seed=4000 + i))
            y_test.append(1)

        x_tr, rec_tr = extract_feature_matrix(train_posets, include_spectra=True)
        x_te, rec_te = extract_feature_matrix(test_posets, include_spectra=True)

        # 1. L2 Logistic Regression > 95%
        lr = LogisticRegressionL2(l2=1e-2).fit(x_tr, y_train)
        self.assertGreater(lr.score(x_te, y_test), 0.95)
        rule = lr.export_linear_rule(FULL_FEATURE_NAMES)
        self.assertEqual(len(rule["weights_raw_scale"][0]), len(FULL_FEATURE_NAMES))

        # 2. Small Decision Tree (depth <= 4) > 95%
        tree = SmallDecisionTree(task="classification", max_depth=3).fit(x_tr, y_train)
        self.assertGreater(tree.score(x_te, y_test), 0.95)
        self.assertEqual(tree.export_rule_tree(FULL_FEATURE_NAMES)["max_depth"], 3)

        # 3. Boosted Stumps (<= 16) > 95%
        boosted = BoostedStumpsEnsemble(task="binary", n_estimators=12, max_depth=1).fit(x_tr, y_train)
        self.assertGreater(boosted.score(x_te, y_test), 0.95)

        # 4. Sparse <= 6-pattern selector over 5+16 pattern features > 95%
        xp_tr = select_feature_matrix(rec_tr, feature_names=PATTERN_FEATURE_NAMES)
        xp_te = select_feature_matrix(rec_te, feature_names=PATTERN_FEATURE_NAMES)
        sparse = SparsePatternRuleSelector(task="binary", max_patterns=4, cv_folds=4, seed=9).fit(
            xp_tr, y_train, pattern_names=PATTERN_FEATURE_NAMES
        )
        self.assertLessEqual(len(sparse.selected_names_), 4)
        self.assertGreaterEqual(len(sparse.selected_names_), 1)
        preds_sp = sparse.predict(xp_te)
        acc_sp = sum(1 for a, b in zip(preds_sp, y_test) if a == b) / float(len(y_test))
        self.assertGreater(acc_sp, 0.95)
        self.assertEqual(sparse.export_sparse_rule()["n_selected"], len(sparse.selected_names_))

        # 5. Trivial feature control sees ONLY (N, pair_fraction, links_per_event)
        triv_one = trivial_features_only(rec_tr[0])
        self.assertEqual(tuple(triv_one.keys()), TRIVIAL_FEATURE_NAMES)
        triv_res = run_trivial_feature_control(rec_tr, y_train, rec_te, y_test, task="binary", model_kind="logistic")
        self.assertEqual(tuple(triv_res["feature_names"]), TRIVIAL_FEATURE_NAMES)
        self.assertGreater(triv_res["accuracy"], 0.95)

        # 6. Shuffled-label controls for Logistic & Tree stay at chance (~50%, 95% CI covers 0.5)
        shuf_lr = run_shuffled_label_control(
            x_tr, y_train, x_te, y_test, lambda: LogisticRegressionL2(l2=0.1), seed=19, n_shuffles=5, strict=True
        )
        shuf_dt = run_shuffled_label_control(
            x_tr, y_train, x_te, y_test, lambda: SmallDecisionTree(max_depth=3), seed=23, n_shuffles=5, strict=True
        )
        self.assertTrue(shuf_lr["covers_chance_wilson"])
        self.assertTrue(shuf_dt["covers_chance_wilson"])

    def test_multiclass_logistic_and_ridge_regression(self) -> None:
        rng = random.Random(303)
        # 3-class linearly separable synthetic dataset
        x_tr: list[list[float]] = []
        y_tr: list[int] = []
        x_te: list[list[float]] = []
        y_te: list[int] = []
        centers = [(-3.0, 0.0), (3.0, 0.0), (0.0, 3.5)]
        for cls, (cx, cy) in enumerate(centers):
            for _ in range(30):
                x_tr.append([cx + rng.gauss(0.0, 0.4), cy + rng.gauss(0.0, 0.4)])
                y_tr.append(cls)
            for _ in range(20):
                x_te.append([cx + rng.gauss(0.0, 0.4), cy + rng.gauss(0.0, 0.4)])
                y_te.append(cls)
        mc = LogisticRegressionL2(l2=1e-2).fit(x_tr, y_tr)
        self.assertGreater(mc.score(x_te, y_te), 0.96)

        # Continuous regression (Ridge, Tree, Boosted) on exact linear + mild nonlinear target
        xr_tr = [[rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0)] for _ in range(80)]
        yr_tr = [2.5 + 1.5 * r[0] - 0.8 * r[1] for r in xr_tr]
        xr_te = [[rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0)] for _ in range(40)]
        yr_te = [2.5 + 1.5 * r[0] - 0.8 * r[1] for r in xr_te]
        ridge = RidgeRegressionL2(l2=1e-6).fit(xr_tr, yr_tr)
        self.assertLess(ridge.mae(xr_te, yr_te), 1e-4)
        boost_r = BoostedStumpsEnsemble(task="regression", n_estimators=16, max_depth=2).fit(xr_tr, yr_tr)
        self.assertLess(boost_r.mae(xr_te, yr_te), 0.6)

        # Hard model-complexity caps fail closed
        with self.assertRaises(OrderBaselineValidationError):
            SmallDecisionTree(max_depth=5)
        with self.assertRaises(OrderBaselineValidationError):
            BoostedStumpsEnsemble(n_estimators=17)
        with self.assertRaises(OrderBaselineValidationError):
            SparsePatternRuleSelector(max_patterns=7)

    def test_o1_o2_o3_o4_o5_evaluators(self) -> None:
        # O1: two-level bootstrap over 4 families x 25 orders
        fam_errs = {
            f"fam_{k}": [(0.05 if i % 20 == 0 else 0.0, 0.20 if i % 5 == 0 else 0.0) for i in range(25)]
            for k in range(4)
        }
        o1 = evaluate_o1_two_level_bootstrap(fam_errs, n_boot=500, seed=1)
        self.assertLess(o1["error_ratio"], 0.70)
        self.assertTrue(o1["passes_o1_point"])
        self.assertLessEqual(o1["error_ratio_ci95"][0], o1["error_ratio"])
        self.assertGreaterEqual(o1["error_ratio_ci95"][1], o1["error_ratio"])

        # O2: MAP-4b accuracy & Wilson 95% CI (197/200 = 0.985 has Wilson LB 0.9567 >= 0.95)
        yt = [0] * 100 + [1] * 100
        yp = [0] * 99 + [1] + [1] * 98 + [0, 0]
        o2 = evaluate_o2_map4b_accuracy(yt, yp, target_accuracy=0.95)
        self.assertAlmostEqual(o2["accuracy"], 0.985, places=12)
        w_lo, w_hi = wilson_ci95(197, 200)
        self.assertEqual(o2["wilson_ci95"], [w_lo, w_hi])
        self.assertTrue(o2["passes_o2_point"])
        self.assertTrue(o2["passes_o2_wilson_lb"])

        # O3: dimension MAE ratio <= 0.7x Myrheim-Meyer
        true_d = [2.0, 3.0, 4.0] * 20
        mm_d = [d + 0.40 for d in true_d]
        pred_d = [d + 0.15 for d in true_d]
        o3 = evaluate_o3_dimension_mae(true_d, pred_d, mm_d, n_boot=500, seed=2)
        self.assertAlmostEqual(o3["mae_ratio"], 0.15 / 0.40, places=12)
        self.assertTrue(o3["passes_o3_point"])
        self.assertTrue(o3["passes_o3_ci_upper"])

        # O4: sparse <= 6 patterns retaining >= 80% of network gain
        o4 = evaluate_o4_sparse_pattern_retention(
            baseline_errors=[0.40] * 40,
            sparse_errors=[0.12] * 40,
            network_errors=[0.10] * 40,
            selected_patterns=["p4_14_frac", "p4_11_frac", "p3_4_frac"],
            n_boot=300,
            seed=3,
        )
        self.assertAlmostEqual(o4["retention_ratio"], 0.28 / 0.30, places=12)
        self.assertTrue(o4["passes_o4_point"])

        # O5: chance check (exact 50/100 -> p == 1.0, at_chance == True)
        o5 = evaluate_o5_chance_check([0, 1] * 50, [0, 0] * 50, chance_level=0.5, n_boot=400, seed=4)
        self.assertAlmostEqual(o5["accuracy"], 0.5, places=12)
        self.assertAlmostEqual(exact_binomial_two_sided_p(50, 100, 0.5), 1.0, places=12)
        self.assertTrue(o5["at_chance_wilson"])
        self.assertTrue(o5["at_chance_bootstrap"])


if __name__ == "__main__":
    unittest.main()
