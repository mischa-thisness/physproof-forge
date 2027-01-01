#!/usr/bin/env python3
"""Unit tests & fail-closed guards for campaigns.r8_order_stage1_pilot (Round 8 ORDER Stage 1)."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import random
import tempfile
import unittest

from campaigns import r8_order_baselines as baselines
from campaigns import r8_order_stage1_pilot as pilot
from campaigns import r8_order_worlds_train as worlds

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestStage1PilotHygieneAndGuards(unittest.TestCase):
    def test_zero_third_party_top_level_imports_and_no_local_paths(self) -> None:
        src = (REPO_ROOT / "campaigns" / "r8_order_stage1_pilot.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = {"numpy", "torch", "scipy", "sklearn", "networkx", "jax", "pandas"}
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        self.assertTrue(
            top_imports.isdisjoint(forbidden),
            f"Forbidden top-level imports: {sorted(top_imports & forbidden)}",
        )
        self.assertNotIn("/home/", src)
        self.assertNotIn("/Users/", src)
        self.assertEqual(pilot.KERNEL_AUTHORITY, 0)
        self.assertEqual(pilot.EPISTEMIC_BANNER, "computed, not proved")
        self.assertEqual(pilot.EPISTEMIC_CODE, "computed_not_proved")
        self.assertEqual(sum(pilot.STAGE1_TRAIN_COUNTS.values()), 1000)
        self.assertEqual(sum(pilot.STAGE1_VAL_COUNTS.values()), 1000)

    def test_trap4_loader_blocks_sealed_exam_files(self) -> None:
        with self.assertRaises(pilot.Stage1PilotError):
            pilot.load_trap4_twin_module("r8_order_exam_worlds.py")
        with self.assertRaises(pilot.Stage1PilotError):
            pilot.load_trap4_twin_module("some/dir/test_r8_order_exam_worlds.py")
        with self.assertRaises(pilot.Stage1PilotError):
            pilot.load_trap4_twin_module("other_random_script.py")
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "trap4_twin_generators.py"
            with self.assertRaises(pilot.Stage1PilotError):
                pilot.load_trap4_twin_module(missing)

    def test_holm_bonferroni_and_o5_dual_equivalence(self) -> None:
        adj = pilot.holm_bonferroni_adjust({"a": 0.01, "b": 0.04, "c": 0.20})
        self.assertAlmostEqual(adj["a"], 0.03, places=12)
        self.assertAlmostEqual(adj["b"], 0.08, places=12)
        self.assertAlmostEqual(adj["c"], 0.20, places=12)

        # Strictly inside [0.45, 0.55] and covering 0.50 -> passes both strict and point checks
        ok = pilot.evaluate_o5_dual_equivalence(
            accuracy=0.502,
            acc_ci95=[0.471, 0.533],
            roc_auc=0.498,
            auc_ci95=[0.465, 0.531],
        )
        self.assertTrue(ok["strict_o5_band_pass"])
        self.assertTrue(ok["covers_050_and_point_in_band"])

        # Real leak (accuracy 0.85, AUC 0.92) -> fails both checks
        leak = pilot.evaluate_o5_dual_equivalence(
            accuracy=0.85,
            acc_ci95=[0.80, 0.89],
            roc_auc=0.92,
            auc_ci95=[0.89, 0.95],
        )
        self.assertFalse(leak["strict_o5_band_pass"])
        self.assertFalse(leak["covers_050_and_point_in_band"])

    def test_binary_eval_and_bootstrap_auc(self) -> None:
        y = [1, 1, 1, 1, 0, 0, 0, 0]
        scores = [2.0, 1.5, 0.8, -0.2, -1.0, -0.5, 0.4, -2.0]
        fams = ["flat", "flat", "ds", "ds", "layered", "layered", "lattice", "lattice"]
        rep = pilot.evaluate_binary_predictions(y, scores, threshold=0.0, families=fams)
        self.assertEqual(rep["n_total"], 8)
        self.assertEqual(rep["n_correct"], 6)
        self.assertAlmostEqual(rep["accuracy"], 0.75, places=12)
        self.assertAlmostEqual(rep["class_balanced_macro_error"], 0.25, places=12)
        self.assertIn("flat", rep["per_family"])
        self.assertIn("layered", rep["per_family"])

        auc_rep = pilot.bootstrap_roc_auc_ci(
            [-1.0, -0.5, 0.4, -2.0], [2.0, 1.5, 0.8, -0.2], n_boot=200, seed=42
        )
        self.assertGreater(auc_rep["auc"], 0.8)
        self.assertLessEqual(auc_rep["ci95_lo"], auc_rep["auc"])
        self.assertGreaterEqual(auc_rep["ci95_hi"], auc_rep["auc"])

    def test_atomic_write_json_and_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "pilot_out.json"
            digest = pilot.atomic_write_json(p, {"kernel_authority": 0, "epistemic_banner": "computed, not proved"})
            self.assertEqual(len(digest), 64)
            self.assertEqual(digest, pilot.compute_file_sha256(p))
            loaded = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(loaded["kernel_authority"], 0)

    def test_cli_parser_defaults(self) -> None:
        parser = pilot.build_cli_parser()
        args = parser.parse_args([])
        self.assertEqual(args.o2_m_cal, 100)
        self.assertEqual(args.o2_m_test, 200)
        self.assertEqual(args.twin_pairs, 300)
        self.assertEqual(args.workers, 8)

    def test_stage1_receipt_hygiene_and_epistemic_labels(self) -> None:
        receipt = (REPO_ROOT / "docs" / "research" / "2027-01-01_r8_order_stage1_pilot_receipt.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("computed, not proved", receipt)
        self.assertIn("KERNEL_AUTHORITY == 0", receipt)
        self.assertIn("d2e64042698433b8399c4d0ac69e2896ae499fbe6e71f217dcea306c32f9f713", receipt)
        self.assertNotIn("/home/", receipt)
        self.assertNotIn("/Users/", receipt)


class TestStage1PilotEndToEndPurePython(unittest.TestCase):
    def test_audit_stream_traps_clean_and_detects_f2_mismatch(self) -> None:
        items = list(worlds.iter_balanced_training_batch(32, 8, "val", 202901, matched=True, backend="python"))
        inputs = [inp for inp, _ in items]
        infos = [info for _, info in items]
        rep = pilot.audit_stream_traps(inputs, infos, split="val", n_pts=32)
        self.assertTrue(rep["trap5_strict_poset"]["passed"])
        self.assertTrue(rep["trap2_metadata_stripped"]["passed"])
        self.assertTrue(rep["trap2_order_leak"]["passed"])
        self.assertTrue(rep["trap3_valid_labels"]["passed"])
        self.assertIn("pooled_f2_separability", rep["trap1_matched_f2"])

        # Negative control: inject a deliberate +0.25 f2 shift on fakes -> must flag strict_passed=False without crashing
        bad_infos = []
        for info in infos:
            d = dict(info)
            if d["label"] == 0:
                d["f2"] = min(0.99, float(d["f2"]) + 0.25)
            bad_infos.append(d)
        bad_rep = pilot.audit_stream_traps(inputs, bad_infos, split="val", n_pts=32)
        self.assertFalse(bad_rep["trap1_matched_f2"]["strict_passed"])
        self.assertIsNotNone(bad_rep["trap1_matched_f2"]["error"])

    def test_o2_baselines_evaluation_pure_python_mini(self) -> None:
        n_pts = 20
        rng = random.Random(314)
        cal_y, cal_recs = [], []
        test_y, test_recs = [], []
        for idx in range(12):
            for cls_y, fam, curv in ((0, "flat", 0.0), (1, "ds", 1.5)):
                s_cal = worlds.generate_spacetime_order(
                    fam, n_pts, 4, "double_cone", 8000 + idx * 2 + cls_y, curvature=curv, backend="python"
                )
                inp_cal = worlds.to_model_input(s_cal, rng, output_backend="python", verify_poset=True)
                cal_y.append(cls_y)
                cal_recs.append(baselines.extract_poset_features(inp_cal.adj, include_spectra=True, backend="stdlib"))

                s_te = worlds.generate_spacetime_order(
                    fam, n_pts, 4, "double_cone", 9000 + idx * 2 + cls_y, curvature=curv, backend="python"
                )
                inp_te = worlds.to_model_input(s_te, rng, output_backend="python", verify_poset=True)
                test_y.append(cls_y)
                test_recs.append(baselines.extract_poset_features(inp_te.adj, include_spectra=True, backend="stdlib"))

        rep = pilot.evaluate_o2_baselines_for_size(
            {
                "n_elements": n_pts,
                "cal_y": cal_y,
                "cal_recs": cal_recs,
                "test_y": test_y,
                "test_recs": test_recs,
            }
        )
        for key in (
            "f2_map4b",
            "s_quarter",
            "logistic_l2_0p1_35",
            "logistic_l2_1p0_35",
            "boosted_stumps_16_35",
            "sparse_patterns_le6",
            "logistic_l2_1p0_patterns21",
        ):
            self.assertIn(key, rep)
            self.assertGreaterEqual(rep[key]["accuracy"], 0.0)
            self.assertLessEqual(rep[key]["accuracy"], 1.0)
            self.assertIn("roc_auc", rep[key])


if __name__ == "__main__":
    unittest.main()
