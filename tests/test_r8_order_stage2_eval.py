#!/usr/bin/env python3
"""Unit tests & fail-closed guards for campaigns.r8_order_stage2_eval (Amendment #8 & O1 H2H)."""
from __future__ import annotations

import ast
from pathlib import Path
import random
import unittest

from campaigns import r8_order_stage2_eval as s2e

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestStage2EvalHygieneAndControls(unittest.TestCase):
    def test_zero_third_party_top_level_imports_no_local_paths_and_fixed_seeds(self) -> None:
        src = (REPO_ROOT / "campaigns" / "r8_order_stage2_eval.py").read_text(encoding="utf-8")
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
        self.assertEqual(s2e.KERNEL_AUTHORITY, 0)
        self.assertEqual(s2e.EPISTEMIC_BANNER, "computed, not proved")
        # Verify pre-registered seeds match Plan Amendment #8 verbatim
        self.assertEqual(s2e.JOINT_SHUFFLE_SEED, 20270501)
        self.assertEqual(s2e.PLANTED_LEAK_SEED, 20270502)
        self.assertEqual(s2e.O2_NULL_4000_SEED, 20270503)

    def test_joint_shuffled_split_is_balanced_disjoint_and_deterministic(self) -> None:
        ids = [f"item_{i}" for i in range(600)]
        sp1 = s2e.build_joint_shuffled_split(ids, n_train=200, n_eval=400, seed=s2e.JOINT_SHUFFLE_SEED)
        sp2 = s2e.build_joint_shuffled_split(ids, n_train=200, n_eval=400, seed=s2e.JOINT_SHUFFLE_SEED)
        self.assertEqual(sp1["train_idx"], sp2["train_idx"])
        self.assertEqual(sp1["eval_idx"], sp2["eval_idx"])
        self.assertEqual(sp1["y_train"], sp2["y_train"])
        self.assertEqual(sp1["y_eval"], sp2["y_eval"])
        self.assertEqual(sp1["disjoint_splits"]["n_overlap"], 0)
        self.assertEqual(sp1["y_train"].count(0), 100)
        self.assertEqual(sp1["y_train"].count(1), 100)
        self.assertEqual(sp1["y_eval"].count(0), 200)
        self.assertEqual(sp1["y_eval"].count(1), 200)
        self.assertEqual(len(set(sp1["train_idx"]) | set(sp1["eval_idx"])), 600)

        with self.assertRaises(s2e.Stage2EvalError):
            s2e.build_joint_shuffled_split(["dup", "dup", "a", "b"], n_train=2, n_eval=2, seed=1)

    def test_clean_joint_shuffle_passes_and_planted_leak_fails_on_synthetic_order2(self) -> None:
        """Pure-stdlib end-to-end check on 600 strongly clustered synthetic feature vectors:
        even when X has strong real group structure, joint shuffling stays near 0.50 while
        injecting the shuffled label as an extra feature decisively fails [0.45, 0.55].
        """
        rng = random.Random(42)
        x_pool = []
        ids = []
        for i in range(600):
            # Two strongly separated real clusters in feature space (offset ±3.0)
            mu = 3.0 if i < 300 else -3.0
            x_pool.append([mu + rng.gauss(0.0, 0.5), -0.5 * mu + rng.gauss(0.0, 0.5), rng.gauss(0.0, 1.0)])
            ids.append(f"syn_{i}")

        clean = s2e.evaluate_joint_shuffled_order2_pair(
            x_pool, ids, n_train=200, n_eval=400, seed=s2e.JOINT_SHUFFLE_SEED, plant_leak=False, min_n_eval=400
        )
        for mname, m in clean["models"].items():
            # On n=400, clean joint shuffle must stay right around 0.50 (unlike train-only shuffle!)
            self.assertGreater(m["accuracy"], 0.40, f"{mname} unexpected deviation")
            self.assertLess(m["accuracy"], 0.60, f"{mname} unexpected deviation")
            self.assertGreater(m["roc_auc"], 0.40)
            self.assertLess(m["roc_auc"], 0.60)

        leaked = s2e.evaluate_joint_shuffled_order2_pair(
            x_pool, ids, n_train=200, n_eval=400, seed=s2e.PLANTED_LEAK_SEED, plant_leak=True, min_n_eval=400
        )
        for mname, m in leaked["models"].items():
            self.assertGreater(m["accuracy"], 0.99, f"{mname} failed to catch planted leak")
            self.assertGreater(m["roc_auc"], 0.99, f"{mname} failed to catch planted leak")
            self.assertFalse(m["equivalence"]["amended_o5_pass"], f"{mname} must FAIL amended O5 on planted leak")

    def test_summarize_worst_fake_and_real(self) -> None:
        pf = {
            "flat": {"label": 1, "n": 50, "n_correct": 45, "error_rate": 0.10},
            "ds": {"label": 1, "n": 50, "n_correct": 49, "error_rate": 0.02},
            "layered": {"label": 0, "n": 50, "n_correct": 50, "error_rate": 0.00},
            "lattice": {"label": 0, "n": 50, "n_correct": 30, "error_rate": 0.40},
        }
        s = s2e.summarize_worst_fake_and_real(pf)
        self.assertEqual(s["worst_fake_family"], "lattice")
        self.assertAlmostEqual(s["worst_fake_fpr"], 0.40)
        self.assertEqual(s["worst_fake_errors"], 20)
        self.assertEqual(s["worst_real_family"], "flat")
        self.assertAlmostEqual(s["worst_real_fnr"], 0.10)

    def test_plan_amendment8_documents_seeds_and_scope_verbatim(self) -> None:
        plan = (REPO_ROOT / "docs" / "research" / "2027-01-01_r8_order_plan.md").read_text(encoding="utf-8")
        for token in (
            "Amendment 8",
            "2027-01-02T01:10Z",
            "2027-01-02T00:38:01Z",
            "81eb5f03457409a47e89ca0ada8ad60648aedae2",
            "JOINT_SHUFFLE_SEED = 20270501",
            "PLANTED_LEAK_SEED = 20270502",
            "O2_NULL_4000_SEED = 20270503",
            "With jointly shuffled labels, this control finds labels that leak through the pipeline or orders that stand in both halves.",
            "Only the twins (Trap 4) test that",
            "0.27–0.67",
            "0.5350",
            "[0.5063, 0.5424]",
        ):
            self.assertIn(token, plan, f"Missing mandatory Amendment #8 text in plan: {token!r}")

    def test_inject_poset_planted_leak_preserves_strict_partial_order(self) -> None:
        from campaigns import r8_order_worlds_train as worlds

        s = worlds.generate_spacetime_order("flat", 24, 4, "double_cone", 777, backend="python")
        inp = worlds.to_model_input(s, 888, output_backend="python", verify_poset=True)
        # Only run numpy test if numpy is available in this interpreter
        try:
            import numpy as np  # noqa: F401
        except ImportError:
            return
        leaked_0 = s2e.inject_poset_planted_leak(inp.adj, 0, verify_poset=True)
        leaked_1 = s2e.inject_poset_planted_leak(inp.adj, 1, verify_poset=True)
        self.assertEqual(int(leaked_1.sum(axis=0).max()), 23)
        self.assertLess(int(leaked_0.sum(axis=0).max()), 23)


if __name__ == "__main__":
    unittest.main()
