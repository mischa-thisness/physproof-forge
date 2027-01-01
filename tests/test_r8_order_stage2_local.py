#!/usr/bin/env python3
"""Unit tests & fail-closed guards for campaigns.r8_order_stage2_local (Round 8 ORDER Stage 2)."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import random
import tempfile
import unittest

from campaigns import r8_order_baselines as baselines
from campaigns import r8_order_stage2_local as s2
from campaigns import r8_order_worlds_train as worlds

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestStage2LocalHygieneAndGuards(unittest.TestCase):
    def test_zero_third_party_top_level_imports_and_no_local_paths(self) -> None:
        src = (REPO_ROOT / "campaigns" / "r8_order_stage2_local.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = {"numpy", "torch", "scipy", "sklearn", "networkx", "jax", "pandas"}
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        self.assertTrue(top_imports.isdisjoint(forbidden), f"Forbidden imports: {sorted(top_imports & forbidden)}")
        self.assertNotIn("/home/", src)
        self.assertNotIn("/Users/", src)
        self.assertEqual(s2.KERNEL_AUTHORITY, 0)
        self.assertEqual(s2.EPISTEMIC_BANNER, "computed, not proved")
        self.assertEqual(sum(s2.STAGE2_O1_TRAIN_COUNTS.values()), 4000)
        self.assertEqual(sum(s2.STAGE2_O1_VAL_COUNTS.values()), 1000)
        self.assertEqual(s2.STAGE2_O2_SIZES, (256, 512, 1024, 1280, 1650, 2048))

    def test_trap4_loader_blocks_sealed_exam_and_wrong_sha(self) -> None:
        with self.assertRaises(s2.Stage2LocalError):
            s2.load_trap4_twin_module("r8_order_exam_worlds.py")
        with self.assertRaises(s2.Stage2LocalError):
            s2.load_trap4_twin_module("test_r8_order_exam_worlds.py")
        with self.assertRaises(s2.Stage2LocalError):
            s2.load_trap4_twin_module("random_file.py")
        with tempfile.TemporaryDirectory() as td:
            fake_t4 = Path(td) / "trap4_twin_generators.py"
            fake_t4.write_text("# wrong content\n", encoding="utf-8")
            with self.assertRaises(s2.Stage2LocalError):
                s2.load_trap4_twin_module(fake_t4, expected_sha256=s2.EXPECTED_TRAP4_SHA256)

    def test_frozen_order2_serialization_roundtrip_exact_parity(self) -> None:
        """All serialized ORDER-2 classifiers & regressors must match live models to < 1e-12."""
        rng = random.Random(202702)
        recs = []
        y_bin = []
        y_reg = []
        for idx in range(24):
            if idx % 2 == 0:
                dim = 2 + (idx // 2) % 4
                s = worlds.generate_spacetime_order("flat", 24, dim, "double_cone", 500 + idx, backend="python")
                y_bin.append(1)
                y_reg.append(float(dim))
            else:
                s = worlds.generate_layered_order(24, 3, 600 + idx, matched=True, target_f2=0.25, backend="python")
                y_bin.append(0)
                y_reg.append(3.0)
            inp = worlds.to_model_input(s, rng, output_backend="python", verify_poset=True)
            recs.append(baselines.extract_poset_features(inp.adj, include_spectra=True, backend="stdlib"))

        x_full = baselines.select_feature_matrix(recs, baselines.FULL_FEATURE_NAMES)
        x_pat = baselines.select_feature_matrix(recs, baselines.PATTERN_FEATURE_NAMES)

        lr = baselines.LogisticRegressionL2(l2=0.1).fit(x_full, y_bin)
        tr = baselines.SmallDecisionTree(task="classification", max_depth=3).fit(x_full, y_bin)
        bst = baselines.BoostedStumpsEnsemble(task="binary", n_estimators=6, max_depth=2).fit(x_full, y_bin)
        sp = baselines.SparsePatternRuleSelector(task="binary", max_patterns=3, cv_folds=3, seed=7).fit(
            x_pat, y_bin, pattern_names=baselines.PATTERN_FEATURE_NAMES
        )
        rg = baselines.RidgeRegressionL2(l2=0.1).fit(x_full, y_reg)
        tr_r = baselines.SmallDecisionTree(task="regression", max_depth=3).fit(x_full, y_reg)
        bst_r = baselines.BoostedStumpsEnsemble(task="regression", n_estimators=6, max_depth=2).fit(x_full, y_reg)

        checks = [
            (s2.serialize_order2_model(lr, baselines.FULL_FEATURE_NAMES), [p[1] for p in lr.predict_proba(x_full)]),
            (s2.serialize_order2_model(tr, baselines.FULL_FEATURE_NAMES), [p[1] for p in tr.predict_proba(x_full)]),
            (s2.serialize_order2_model(bst, baselines.FULL_FEATURE_NAMES), [p[1] for p in bst.predict_proba(x_full)]),
            (s2.serialize_order2_model(sp, baselines.PATTERN_FEATURE_NAMES), [p[1] for p in sp.predict_proba(x_pat)]),
            (s2.serialize_order2_model(rg, baselines.FULL_FEATURE_NAMES), rg.predict(x_full)),
            (s2.serialize_order2_model(tr_r, baselines.FULL_FEATURE_NAMES), tr_r.predict(x_full)),
            (s2.serialize_order2_model(bst_r, baselines.FULL_FEATURE_NAMES), bst_r.predict(x_full)),
        ]
        for spec, expected in checks:
            # Round-trip through JSON string to prove strict JSON serializability
            reloaded = json.loads(json.dumps(spec))
            got = s2.score_frozen_order2_model(reloaded, recs)
            max_diff = max(abs(a - b) for a, b in zip(expected, got))
            self.assertLess(max_diff, 1e-12, f"Mismatch for {spec['kind']}: {max_diff:.3e}")

    def test_o2_order2_eval_mini_pure_python(self) -> None:
        rng = random.Random(919)
        cal_y, cal_recs, test_y, test_recs = [], [], [], []
        for idx in range(10):
            for cls_y, fam, curv in ((0, "flat", 0.0), (1, "ds", 1.5)):
                s_c = worlds.generate_spacetime_order(fam, 20, 4, "double_cone", 7000 + idx * 2 + cls_y, curvature=curv, backend="python")
                cal_y.append(cls_y)
                cal_recs.append(baselines.extract_poset_features(worlds.to_model_input(s_c, rng).adj, backend="stdlib"))
                s_t = worlds.generate_spacetime_order(fam, 20, 4, "double_cone", 8000 + idx * 2 + cls_y, curvature=curv, backend="python")
                test_y.append(cls_y)
                test_recs.append(baselines.extract_poset_features(worlds.to_model_input(s_t, rng).adj, backend="stdlib"))
        rep = s2.evaluate_o2_order2_for_size(cal_y, cal_recs, test_y, test_recs, n_pts=20)
        for key in ("f2_map4b", "s_quarter", "logistic_l2_0p1_35", "logistic_l2_1p0_35", "patterns_21_lr_1p0", "boosted_stumps_16_35", "sparse_patterns_le6"):
            self.assertIn(key, rep["metrics"])
            self.assertIn(key, rep["models"])

    def test_cli_defaults_and_holm_bonferroni(self) -> None:
        args = s2.build_cli_parser().parse_args([])
        self.assertEqual(args.o2_m_cal, 500)
        self.assertEqual(args.o2_m_test, 500)
        self.assertEqual(args.o3_steps, 800)
        self.assertEqual(args.twin_pairs, 2000)
        self.assertEqual(args.twin_train_pairs, 500)
        self.assertEqual(s2.O5_TWIN_MIN_EVAL_ORDERS, 4000)
        adj = s2.holm_bonferroni_adjust({"a": 0.02, "b": 0.10, "c": 0.50})
        self.assertAlmostEqual(adj["a"], 0.06, places=12)
        self.assertAlmostEqual(adj["b"], 0.20, places=12)
        self.assertAlmostEqual(adj["c"], 0.50, places=12)

    def test_evaluate_o5_dual_equivalence_amended_rule_and_legacy_field(self) -> None:
        # Amended O5 (2027-01-01): whole 95% CI inside [0.45, 0.55] WITHOUT requiring covers 0.50, n_eval >= 4,000
        res_amended = s2.evaluate_o5_dual_equivalence(
            accuracy=0.520,
            acc_ci95=[0.504, 0.536],
            roc_auc=0.522,
            auc_ci95=[0.504, 0.540],
            n_eval=4000,
        )
        self.assertTrue(res_amended["strict_o5_band_pass"])
        self.assertTrue(res_amended["amended_o5_pass"])
        self.assertFalse(res_amended["acc_covers_050"])
        self.assertFalse(res_amended["auc_covers_050"])
        self.assertTrue(res_amended["acc_ci_within_band"])
        self.assertTrue(res_amended["auc_ci_within_band"])
        self.assertTrue(res_amended["sample_size_sufficient"])
        self.assertFalse(res_amended["legacy_o5_v1_pass"])

        # Fails when sample size is below 4,000 (e.g. old 1,000-order twin size)
        res_small = s2.evaluate_o5_dual_equivalence(
            accuracy=0.505,
            acc_ci95=[0.480, 0.530],
            roc_auc=0.505,
            auc_ci95=[0.480, 0.530],
            n_eval=1000,
        )
        self.assertFalse(res_small["sample_size_sufficient"])
        self.assertFalse(res_small["strict_o5_band_pass"])
        self.assertFalse(res_small["amended_o5_pass"])
        self.assertTrue(res_small["legacy_o5_v1_pass"])

        # Fails when either CI crosses [0.45, 0.55] even if it covers 0.50
        res_wide = s2.evaluate_o5_dual_equivalence(
            accuracy=0.510,
            acc_ci95=[0.490, 0.530],
            roc_auc=0.520,
            auc_ci95=[0.489, 0.551],
            n_eval=4000,
        )
        self.assertFalse(res_wide["strict_o5_band_pass"])
        self.assertFalse(res_wide["amended_o5_pass"])
        self.assertFalse(res_wide["legacy_o5_v1_pass"])

        # Passes both amended and legacy v1 when covering 0.50 inside [0.45, 0.55] at n_eval=4,000
        res_both = s2.evaluate_o5_dual_equivalence(
            accuracy=0.502,
            acc_ci95=[0.486, 0.518],
            roc_auc=0.503,
            auc_ci95=[0.485, 0.521],
            n_eval=4000,
        )
        self.assertTrue(res_both["strict_o5_band_pass"])
        self.assertTrue(res_both["amended_o5_pass"])
        self.assertTrue(res_both["legacy_o5_v1_pass"])

    def test_atomic_write_json_no_tmp_leftover_and_preserves_existing_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "state.json"
            sha1 = s2.atomic_write_json(p, {"v": 1})
            self.assertEqual(json.loads(p.read_text(encoding="utf-8")), {"v": 1})
            self.assertEqual([x.name for x in Path(td).iterdir()], ["state.json"])

            # Non-serializable payload must fail without corrupting existing file or leaving .tmp
            with self.assertRaises(TypeError):
                s2.atomic_write_json(p, {"bad": object()})
            self.assertEqual(s2.compute_file_sha256(p), sha1)
            self.assertEqual([x.name for x in Path(td).iterdir()], ["state.json"])


if __name__ == "__main__":
    unittest.main()
