#!/usr/bin/env python3
"""Pure-stdlib unit tests for Round 8 ORDER-4 & O4-DISTILL (`campaigns/r8_order_adversarial.py`).

Verifies every fail-closed guard, Amendment #4 non-spacetime structural certificate,
exact k = 5 poset pattern count against O(N^5) brute-force oracle, O4 short-rule grammar
validation, 0-FP certificates on genuine spacetime sprinklings, and deterministic replay
without requiring NumPy or PyTorch.
"""
from __future__ import annotations

import random
import unittest

from campaigns import r8_order_adversarial as adv
from campaigns import r8_order_worlds_train as worlds


def _make_bipartite_py(nb: int, nt: int, p: float, seed: int) -> list[list[int]]:
    n = nb + nt
    rng = random.Random(seed)
    mat = [[0] * n for _ in range(n)]
    for i in range(nb):
        for j in range(nb, n):
            if rng.random() < p:
                mat[i][j] = 1
    return mat


def _make_kr3_py(n0: int, n1: int, n2: int, p01: float, p12: float, seed: int) -> list[list[int]]:
    n = n0 + n1 + n2
    rng = random.Random(seed)
    mat = [[0] * n for _ in range(n)]
    for i in range(n0):
        for j in range(n0, n0 + n1):
            if rng.random() < p01:
                mat[i][j] = 1
    for j in range(n0, n0 + n1):
        for k in range(n0 + n1, n):
            if rng.random() < p12:
                mat[j][k] = 1
    # Exact transitive closure L0 -> L2
    for i in range(n0):
        for j in range(n0, n0 + n1):
            if mat[i][j]:
                for k in range(n0 + n1, n):
                    if mat[j][k]:
                        mat[i][k] = 1
    return mat


def _make_chain_py(n: int) -> list[list[int]]:
    return [[1 if i < j else 0 for j in range(n)] for i in range(n)]


def _make_disconnected_two_chains_py(n1: int, n2: int) -> list[list[int]]:
    n = n1 + n2
    mat = [[0] * n for _ in range(n)]
    for i in range(n1):
        for j in range(i + 1, n1):
            mat[i][j] = 1
    for i in range(n1, n):
        for j in range(i + 1, n):
            mat[i][j] = 1
    return mat


def _make_post_bottleneck_py(e0: int, e1: int, e2: int) -> list[list[int]]:
    """Two universal interior posts p1 < p2 separating antichain eras E0, E1, E2."""
    n = e0 + 1 + e1 + 1 + e2
    mat = [[0] * n for _ in range(n)]
    cuts = [e0, e0 + 1, e0 + 1 + e1, e0 + 1 + e1 + 1, n]
    blocks = [(0, cuts[0]), (cuts[0], cuts[1]), (cuts[1], cuts[2]), (cuts[2], cuts[3]), (cuts[3], cuts[4])]
    for b_idx in range(len(blocks)):
        s1, t1 = blocks[b_idx]
        for b2_idx in range(b_idx + 1, len(blocks)):
            s2, t2 = blocks[b2_idx]
            for i in range(s1, t1):
                for j in range(s2, t2):
                    mat[i][j] = 1
    return mat


class TestK5ExactPatterns(unittest.TestCase):
    """Exact O(N^5) brute-force parity for all 7 k = 5 poset counts (stdlib + permutation invariance)."""

    def test_exact_k5_matches_brute_force_and_permutation_invariance(self) -> None:
        # Test across multiple non-trivial 10-element strict posets (chains, KR-3, post bottleneck, random DAG closure)
        posets = [
            _make_chain_py(9),
            _make_kr3_py(3, 3, 4, 0.7, 0.7, seed=101),
            _make_post_bottleneck_py(3, 3, 2),
            _make_disconnected_two_chains_py(5, 5),
        ]
        # Add a transitive closure of a random 10-node DAG
        rng = random.Random(2027)
        dag = [[1 if (i < j and rng.random() < 0.35) else 0 for j in range(10)] for i in range(10)]
        for k in range(10):
            for i in range(10):
                if dag[i][k]:
                    for j in range(10):
                        if dag[k][j]:
                            dag[i][j] = 1
        posets.append(dag)

        for idx, mat in enumerate(posets):
            bf = adv.brute_force_k5_counts(mat)
            fast = adv.extract_k5_counts_stdlib(mat, validate=True)["counts"]
            self.assertEqual(fast, bf, f"k=5 count mismatch on poset #{idx}: fast={fast} vs bf={bf}")

            # Verify exact permutation invariance of extract_o4_pattern_features
            n = len(mat)
            perm = list(range(n))
            random.Random(900 + idx).shuffle(perm)
            inv = [0] * n
            for old_i, new_i in enumerate(perm):
                inv[new_i] = old_i
            pmat = [[mat[inv[i]][inv[j]] for j in range(n)] for i in range(n)]
            f_orig = adv.extract_o4_pattern_features(mat, validate=True, backend="stdlib")
            f_perm = adv.extract_o4_pattern_features(pmat, validate=True, backend="stdlib")
            for k_name, v_orig in f_orig.items():
                self.assertAlmostEqual(v_orig, f_perm[k_name], places=12, msg=f"Permutation drift on {k_name}")


class TestAmendment4Certificates(unittest.TestCase):
    """Positive & negative fail-closed tests for Amendment #4 non-spacetime certificates."""

    def test_positive_all_four_certificates_pass_valid_constructions(self) -> None:
        # Family A: bipartite (h <= 2, c3 == 0, f2 >= 0.08)
        bip = _make_bipartite_py(12, 12, p=0.65, seed=11)
        r_a = adv.verify_non_spacetime_certificate(bip, "cert_bipartite_high_f2", validate_poset=True)
        self.assertTrue(r_a["passed"])
        self.assertLessEqual(r_a["height"], 2)
        self.assertEqual(r_a["c3"], 0)
        self.assertGreaterEqual(r_a["f2"], adv.CERT_BIPARTITE_MIN_F2)

        # Family B: KR-3 (h <= 3, c4 == 0, f2 >= 0.12)
        kr3 = _make_kr3_py(8, 8, 8, p01=0.6, p12=0.6, seed=22)
        r_b = adv.verify_non_spacetime_certificate(kr3, "cert_kr3_high_f2", validate_poset=True)
        self.assertTrue(r_b["passed"])
        self.assertLessEqual(r_b["height"], 3)
        self.assertEqual(r_b["c4"], 0)
        self.assertGreaterEqual(r_b["f2"], adv.CERT_KR3_MIN_F2)

        # Family C (withdrawn post-audit as general non-spacetime; legacy single-region replay only)
        disc = _make_disconnected_two_chains_py(10, 10)
        r_c = adv.verify_non_spacetime_certificate(
            disc,
            "cert_disconnected_high_f2",
            min_comp_size=8,
            validate_poset=True,
            allow_single_region_only=True,
        )
        self.assertTrue(r_c["passed"])
        self.assertTrue(r_c["withdrawn_as_non_spacetime"])
        self.assertGreaterEqual(r_c["n_components"], 2)
        self.assertGreaterEqual(r_c["top_component_sizes"][1], 8)

        # Family D: interior universal post bottleneck (>= 2 interior universal posts, f2 >= 0.10)
        post = _make_post_bottleneck_py(6, 6, 6)
        r_d = adv.verify_non_spacetime_certificate(
            post, "cert_post_bottleneck", min_post_margin=5, validate_poset=True
        )
        self.assertTrue(r_d["passed"])
        self.assertGreaterEqual(r_d["interior_post_count"], 2)

    def test_negative_withdrawn_bare_h_le_6_rejected_fail_closed(self) -> None:
        mat = _make_bipartite_py(8, 8, p=0.5, seed=33)
        for bad_name in ("bare_h_le_6", "height_le_6", "h_le_6", "bounded_height_6"):
            with self.assertRaisesRegex(adv.OrderAdversarialGuardError, "Amendment #4"):
                adv.verify_non_spacetime_certificate(mat, bad_name)

    def test_negative_withdrawn_disconnected_rejected_by_default(self) -> None:
        disc = _make_disconnected_two_chains_py(10, 10)
        with self.assertRaisesRegex(adv.OrderAdversarialGuardError, "withdrawn"):
            adv.verify_non_spacetime_certificate(disc, "cert_disconnected_high_f2", min_comp_size=8)
        self.assertNotIn("cert_disconnected_high_f2", adv.ACTIVE_CERT_FAMILIES)
        self.assertIn("cert_disconnected_high_f2", adv.WITHDRAWN_SINGLE_REGION_CERT_FAMILIES)

    def test_negative_non_posets_rejected_fail_closed(self) -> None:
        # 1) Self-loop
        m_self = _make_bipartite_py(6, 6, p=0.6, seed=41)
        m_self[0][0] = 1
        with self.assertRaises(adv.OrderAdversarialGuardError):
            adv.verify_non_spacetime_certificate(m_self, "cert_bipartite_high_f2")

        # 2) Symmetric 2-cycle
        m_cyc = _make_bipartite_py(6, 6, p=0.6, seed=42)
        m_cyc[0][6] = 1
        m_cyc[6][0] = 1
        with self.assertRaises(adv.OrderAdversarialGuardError):
            adv.verify_non_spacetime_certificate(m_cyc, "cert_bipartite_high_f2")

        # 3) Transitivity violation (0 < 6 < 12 without 0 < 12)
        m_tr = _make_kr3_py(5, 5, 5, p01=1.0, p12=1.0, seed=43)
        m_tr[0][14] = 0
        with self.assertRaises(adv.OrderAdversarialGuardError):
            adv.verify_non_spacetime_certificate(m_tr, "cert_kr3_high_f2")

    def test_negative_certificate_structural_violations_rejected(self) -> None:
        # Bipartite rejects h == 3 (has 3-chain)
        kr3 = _make_kr3_py(6, 6, 6, p01=0.8, p12=0.8, seed=51)
        with self.assertRaises(adv.OrderAdversarialGuardError):
            adv.verify_non_spacetime_certificate(kr3, "cert_bipartite_high_f2")

        # Bipartite rejects low f2 (< 0.08)
        sparse_bip = _make_bipartite_py(10, 10, p=0.02, seed=52)
        with self.assertRaises(adv.OrderAdversarialGuardError):
            adv.verify_non_spacetime_certificate(sparse_bip, "cert_bipartite_high_f2")

        # KR-3 rejects height 4 (4-chain)
        ch = _make_chain_py(12)
        with self.assertRaises(adv.OrderAdversarialGuardError):
            adv.verify_non_spacetime_certificate(ch, "cert_kr3_high_f2")

        # Disconnected (legacy single-region replay) rejects connected chain & tiny 2nd component
        with self.assertRaises(adv.OrderAdversarialGuardError):
            adv.verify_non_spacetime_certificate(
                ch, "cert_disconnected_high_f2", min_comp_size=4, allow_single_region_only=True
            )
        tiny_sec = _make_disconnected_two_chains_py(16, 2)
        with self.assertRaises(adv.OrderAdversarialGuardError):
            adv.verify_non_spacetime_certificate(
                tiny_sec, "cert_disconnected_high_f2", min_comp_size=4, allow_single_region_only=True
            )

        # Post bottleneck rejects boundary tips violating interior margin
        tip_only = _make_post_bottleneck_py(1, 14, 1)
        with self.assertRaises(adv.OrderAdversarialGuardError):
            adv.verify_non_spacetime_certificate(tip_only, "cert_post_bottleneck", min_post_margin=4)

        # Trap-1 f2 mismatch rejected fail-closed
        bip = _make_bipartite_py(12, 12, p=0.65, seed=55)
        with self.assertRaises(adv.OrderAdversarialGuardError):
            adv.verify_non_spacetime_certificate(bip, "cert_bipartite_high_f2", target_f2=0.10, f2_tol=0.008)

    def test_zero_fp_certificates_on_genuine_spacetime_sprinklings(self) -> None:
        # Pure-stdlib check across 16 genuine 2D/3D/4D spacetimes at N = 48 (scaled min_comp=10, min_post_margin=4)
        adjs = []
        for idx, (fam, dim, reg) in enumerate(
            [
                ("flat", 2, "double_cone"),
                ("flat", 3, "double_cone"),
                ("flat", 4, "double_cone"),
                ("flat", 3, "box"),
                ("ds", 2, "double_cone"),
                ("ds", 3, "ball"),
                ("ds", 4, "double_cone"),
                ("ads", 3, "double_cone"),
            ]
        ):
            curv = 0.0 if fam == "flat" else 1.0
            seed = worlds.derive_world_seed(f"test_cert_sp_{fam}", 48, "val", idx, dim=dim, region=reg)
            pseed = worlds.derive_world_seed(f"test_cert_sp_perm_{fam}", 48, "val", idx, dim=dim, region=reg)
            s = worlds.generate_spacetime_order(fam, 48, dim, reg, seed, curvature=curv, backend="python", verify_poset=True)
            inp = worlds.to_model_input(s, pseed, output_backend="python", verify_poset=True)
            adjs.append(inp.adj)
        audit = adv.audit_certificates_on_spacetimes(adjs, min_comp_size=10, min_post_margin=4)
        self.assertTrue(audit["all_certificates_zero_fp"], f"Unexpected spacetime FP: {audit}")


class TestO4ShortRuleGrammarGuard(unittest.TestCase):
    """Positive & negative fail-closed tests for O4 <=6-pattern short-rule grammar."""

    def test_positive_valid_linear_and_tree_o4_rules(self) -> None:
        lin_rule = {
            "rule_type": "linear",
            "patterns": ["pair_fraction", "p3_4_frac", "p4_14_frac", "c5_frac"],
            "weights": {"pair_fraction": 1.2, "p3_4_frac": -0.8, "p4_14_frac": 2.5, "c5_frac": -1.0},
            "bias": 0.15,
        }
        v_lin = adv.validate_o4_short_rule(lin_rule, strict_k5_only=True)
        self.assertTrue(v_lin["passed"])
        self.assertEqual(v_lin["n_floats"], 5)

        tree_rule = {
            "rule_type": "tree",
            "patterns": ["p4_04_frac", "c5_frac", "p4_07_frac"],
            "tree": {
                "leaf": False,
                "feature": "p4_04_frac",
                "threshold": 0.05,
                "le": {
                    "leaf": False,
                    "feature": "c5_frac",
                    "threshold": 0.01,
                    "le": {"leaf": True, "prob": 0.15},
                    "gt": {"leaf": True, "prob": 0.85},
                },
                "gt": {
                    "leaf": False,
                    "feature": "p4_07_frac",
                    "threshold": 0.04,
                    "le": {"leaf": True, "prob": 0.25},
                    "gt": {"leaf": True, "prob": 0.75},
                },
            },
        }
        v_tr = adv.validate_o4_short_rule(tree_rule, strict_k5_only=True)
        self.assertTrue(v_tr["passed"])
        self.assertEqual(v_tr["tree_depth"], 2)
        self.assertEqual(v_tr["n_splits"], 3)

        # Deterministic stdlib scoring on a strict poset
        mat = _make_kr3_py(5, 5, 5, p01=0.6, p12=0.6, seed=77)
        p1 = adv.score_o4_short_rule_adj(lin_rule, mat, strict_k5_only=True, backend="stdlib")
        p2 = adv.score_o4_short_rule_adj(lin_rule, mat, strict_k5_only=True, backend="stdlib")
        self.assertEqual(p1, p2)
        self.assertGreaterEqual(p1, 0.0)
        self.assertLessEqual(p1, 1.0)

        pt1 = adv.score_o4_short_rule_adj(tree_rule, mat, strict_k5_only=True, backend="stdlib")
        self.assertIn(pt1, (0.15, 0.25, 0.75, 0.85))

    def test_negative_exceeding_6_patterns_rejected(self) -> None:
        bad_7_tree = {
            "rule_type": "tree",
            "patterns": ["pair_fraction", "p3_0_frac", "p3_1_frac", "p3_2_frac", "p3_3_frac", "p3_4_frac", "c5_frac"],
            "tree": {
                "leaf": False,
                "feature": "pair_fraction",
                "threshold": 0.2,
                "le": {"leaf": True, "prob": 0.2},
                "gt": {"leaf": True, "prob": 0.8},
            },
        }
        with self.assertRaisesRegex(adv.OrderAdversarialGuardError, "pattern budget exceeded"):
            adv.validate_o4_short_rule(bad_7_tree, strict_k5_only=True)

    def test_negative_forbidden_global_or_spectral_features_rejected(self) -> None:
        for bad_feat in ("comp_laplacian_lambda2", "hasse_laplacian_lambda_max", "n_elements", "height", "s_quarter"):
            bad_rule = {
                "rule_type": "linear",
                "patterns": ["pair_fraction", bad_feat],
                "weights": {"pair_fraction": 1.0, bad_feat: 1.0},
                "bias": 0.0,
            }
            with self.assertRaises(adv.OrderAdversarialGuardError):
                adv.validate_o4_short_rule(bad_rule, strict_k5_only=False)

        # Interval ratio rejected when strict_k5_only=True, allowed when strict_k5_only=False
        int_rule = {
            "rule_type": "linear",
            "patterns": ["pair_fraction", "n0_ratio"],
            "weights": {"pair_fraction": 1.0, "n0_ratio": -2.0},
            "bias": 0.0,
        }
        with self.assertRaises(adv.OrderAdversarialGuardError):
            adv.validate_o4_short_rule(int_rule, strict_k5_only=True)
        self.assertTrue(adv.validate_o4_short_rule(int_rule, strict_k5_only=False)["passed"])

    def test_negative_tree_depth_gt_3_rejected(self) -> None:
        leaf = {"leaf": True, "prob": 0.5}
        d4 = {
            "leaf": False,
            "feature": "pair_fraction",
            "threshold": 0.2,
            "le": {
                "leaf": False,
                "feature": "p3_4_frac",
                "threshold": 0.1,
                "le": {
                    "leaf": False,
                    "feature": "p4_14_frac",
                    "threshold": 0.02,
                    "le": {
                        "leaf": False,
                        "feature": "c5_frac",
                        "threshold": 0.005,
                        "le": leaf,
                        "gt": leaf,
                    },
                    "gt": leaf,
                },
                "gt": leaf,
            },
            "gt": leaf,
        }
        bad_tree = {
            "rule_type": "tree",
            "patterns": ["pair_fraction", "p3_4_frac", "p4_14_frac", "c5_frac"],
            "tree": d4,
        }
        with self.assertRaises(adv.OrderAdversarialGuardError):
            adv.validate_o4_short_rule(bad_tree, strict_k5_only=True)


class TestGenotypeDeterminism(unittest.TestCase):
    """Pure-stdlib genotype sampling & mutation determinism across all 4 certified families."""

    def test_deterministic_genotype_and_mutation_replay(self) -> None:
        for fam in adv.CERT_FAMILIES:
            g1 = adv.random_genotype(fam, random.Random(20270401), n_pts=256, target_f2=0.22)
            g2 = adv.random_genotype(fam, random.Random(20270401), n_pts=256, target_f2=0.22)
            self.assertEqual(g1, g2)
            m1 = adv.mutate_genotype(g1, random.Random(20270402), n_pts=256, target_f2=0.22)
            m2 = adv.mutate_genotype(g2, random.Random(20270402), n_pts=256, target_f2=0.22)
            self.assertEqual(m1, m2)


if __name__ == "__main__":
    unittest.main()
