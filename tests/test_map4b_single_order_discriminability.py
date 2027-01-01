"""Unit tests for campaigns.map4b_single_order_discriminability (MAP-4b local RTX 5090)."""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import sys
import unittest

from campaigns import map4b_single_order_discriminability as mod

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_clean_map4b_receipt() -> dict:
    return {
        "schema": mod.SCHEMA_MAP4B_RESULT,
        "kernel_authority": 0,
        "epistemic_label": mod.MAP4B_EPISTEMIC_BANNER,
        "epistemic_code": mod.MAP4B_EPISTEMIC_CODE,
        "cloud_cu_spent": 0.0,
        "plan_path": mod.MAP4B_PLAN_PATH,
        "plan_commit": mod.MAP4B_PLAN_COMMIT,
        "seed_domain": mod.MAP4B_SEED_DOMAIN,
        "available_ram_gib_at_start": 40.0,
        "device_info": {"gpu_name": "Test Local GPU", "compute_cap": "12.0", "vram_gib": 24.0},
        "elapsed_seconds": 42.0,
        "m_cal_per_class": 200,
        "m_test_per_class": 500,
        "primary_h_tau": 0.50,
        "primary_verdict": "YES",
        "volume_matching_check": {
            "passed": True,
            "n_gl": 64,
            "max_rel_err": 1.2e-14,
            "threshold": mod.MAX_VOLUME_MATCH_REL_ERR,
            "rows": [],
        },
        "oracle_crosscheck": {
            "passed": True,
            "max_int_diff": 0,
            "max_rel_fp64_diff": 2.0e-16,
            "cases": [{"n_dots": 80, "max_int_diff": 0}],
        },
        "fp64_parity_check": {
            "passed": True,
            "n_elements": 65536,
            "max_int_diff": 0,
            "cases": [{"n_dots": 65536, "max_int_diff": 0}],
        },
        "seed_audit": {
            "passed": True,
            "cal_count": 800,
            "test_count": 2000,
            "cal_duplicates": 0,
            "test_duplicates": 0,
            "overlap_count": 0,
        },
        "null_control": {
            "passed": True,
            "h_tau": 0.0,
            "max_abs_dev_from_half": 0.012,
            "allowed_max_abs_dev": mod.MAX_NULL_ABS_DEV_FROM_HALF,
            "cells": [
                {"n_dots": 80, "metrics": {"f2": {"test_accuracy": 0.512, "wilson_ci95_low": 0.481}}},
                {"n_dots": 640, "metrics": {"f2": {"test_accuracy": 0.493, "wilson_ci95_low": 0.462}}},
            ],
        },
        "planted_signal_control": {
            "passed": True,
            "checks": [
                {
                    "h_tau": 1.50,
                    "n_dots": 2560,
                    "test_accuracy": 0.999,
                    "wilson_ci95_low": 0.994,
                    "wilson_ci95_high": 0.9999,
                    "passed": True,
                }
            ],
        },
        "curvatures": {
            "0.50": {
                "h_tau": 0.50,
                "is_primary_headline": True,
                "n95_summary": {
                    "f2": {
                        "metric": "f2",
                        "target_accuracy": 0.95,
                        "n95_grid_point": 40960,
                        "n95_wilson_lb": 49152,
                        "n95_interp": 39800.0,
                        "n95_ci95_low": 36000.0,
                        "n95_ci95_high": 44000.0,
                    }
                },
                "cells": [
                    {
                        "n_dots": 32768,
                        "metrics": {
                            "f2": {
                                "test_accuracy": 0.931,
                                "wilson_ci95_low": 0.914,
                                "wilson_ci95_high": 0.945,
                            }
                        },
                    },
                    {
                        "n_dots": 40960,
                        "metrics": {
                            "f2": {
                                "test_accuracy": 0.954,
                                "wilson_ci95_low": 0.939,
                                "wilson_ci95_high": 0.965,
                            }
                        },
                    },
                    {
                        "n_dots": 49152,
                        "metrics": {
                            "f2": {
                                "test_accuracy": 0.969,
                                "wilson_ci95_low": 0.956,
                                "wilson_ci95_high": 0.978,
                            }
                        },
                    },
                    {
                        "n_dots": 65536,
                        "metrics": {
                            "f2": {
                                "test_accuracy": 0.985,
                                "wilson_ci95_low": 0.975,
                                "wilson_ci95_high": 0.991,
                            }
                        },
                    },
                ],
            }
        },
        "nonfinite_count": 0,
    }


def _bruteforce_on3(points: list[tuple[float, float, float, float]]) -> dict:
    n = len(points)
    rel = [[False] * n for _ in range(n)]
    for i in range(n):
        ti, xi, yi, zi = points[i]
        for j in range(i + 1, n):
            tj, xj, yj, zj = points[j]
            dt = tj - ti
            if dt > 0.0 and dt * dt > (xj - xi) ** 2 + (yj - yi) ** 2 + (zj - zi) ** 2:
                rel[i][j] = True
    out_deg = [sum(1 for j in range(i + 1, n) if rel[i][j]) for i in range(n)]
    in_deg = [sum(1 for i in range(j) if rel[i][j]) for j in range(n)]
    n_links = 0
    n_1int = 0
    c3 = 0
    for i in range(n):
        for j in range(i + 1, n):
            if not rel[i][j]:
                continue
            mid = sum(1 for k in range(i + 1, j) if rel[i][k] and rel[k][j])
            c3 += mid
            if mid == 0:
                n_links += 1
            elif mid == 1:
                n_1int += 1
    return {
        "out_degrees": out_deg,
        "in_degrees": in_deg,
        "c2_pairs": sum(out_deg),
        "c3_chains": c3,
        "n_links": n_links,
        "n_1intervals": n_1int,
    }


class TestMap4bSingleOrderDiscriminability(unittest.TestCase):
    def test_zero_third_party_top_level_imports_and_epistemic_constants(self) -> None:
        mod_path = REPO_ROOT / "campaigns" / "map4b_single_order_discriminability.py"
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        own = {"campaigns", "guards", "forge", "control", "wave2"}
        third: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top not in sys.stdlib_module_names and top not in own:
                        third.add(top)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top not in sys.stdlib_module_names and top not in own:
                    third.add(top)
        self.assertEqual(third, set(), f"Unexpected top-level third-party imports: {third}")
        self.assertEqual(mod.KERNEL_AUTHORITY, 0)
        self.assertEqual(mod.MAP4B_EPISTEMIC_BANNER, "computed, not proved")

    def test_exact_4d_volume_matching_and_continuum_integrals(self) -> None:
        vol_chk = mod.verify_volume_matching_table(sorted(mod.DEFAULT_CURVATURE_GRIDS.keys()), n_gl=48)
        self.assertTrue(vol_chk["passed"])
        self.assertLessEqual(vol_chk["max_rel_err"], 1e-12)

        flat = mod.exact_continuum_diamond_invariants(0.0)
        self.assertAlmostEqual(flat["p2"], 0.1, places=14)
        self.assertAlmostEqual(flat["p3"], 1.0 / 350.0, places=14)
        self.assertAlmostEqual(flat["zeta1"], 0.01, places=14)
        self.assertAlmostEqual(flat["d_mm"], 4.0, places=10)

        # Positive curvature strictly increases p2 with small-chi slope 1/75
        small = mod.exact_continuum_diamond_invariants(0.10, n_gl=48)
        self.assertAlmostEqual((small["p2"] - 0.1) / 0.01, 1.0 / 75.0, places=5)
        prim = mod.exact_continuum_diamond_invariants(0.50, n_gl=48)
        self.assertGreater(prim["p2"], 0.103)
        self.assertLess(prim["d_mm"], 4.0)
        self.assertAlmostEqual(prim["n95_pred_f2"], 39815.0, delta=5.0)

    def test_cpu_reference_matches_bruteforce_on3_exact(self) -> None:
        for geom, h_tau in (("flat", 0.0), ("ds", 0.50), ("ds", 1.50)):
            seed = mod.derive_sprinkling_seed("unit_test", h_tau, 64, "verify", geom, 0)
            if geom == "flat":
                pts = mod.sample_flat4_diamond_stdlib(64, mod.matched_flat_diamond_length(0.50), seed)
            else:
                pts = mod.sample_desitter4_diamond_stdlib(64, h_tau, seed)
            bf = _bruteforce_on3(pts)
            ref = mod.verify_single_order_cpu_reference(pts, compute_intervals=True, return_edges=True)
            self.assertEqual(ref["out_degrees"], bf["out_degrees"])
            self.assertEqual(ref["in_degrees"], bf["in_degrees"])
            self.assertEqual(ref["c2_pairs"], bf["c2_pairs"])
            self.assertEqual(ref["c3_chains"], bf["c3_chains"])
            self.assertEqual(ref["n_links"], bf["n_links"])
            self.assertEqual(ref["n_1intervals"], bf["n_1intervals"])
            self.assertEqual(len(ref["edges"]), bf["c2_pairs"])

    def test_seed_disjointness_classifier_wilson_and_n95_summary(self) -> None:
        cal_s = [mod.derive_sprinkling_seed("primary", 0.50, 80, "cal", "flat", i) for i in range(50)]
        test_s = [mod.derive_sprinkling_seed("primary", 0.50, 80, "test", "flat", i) for i in range(50)]
        ok = mod.audit_seed_disjointness(cal_s, test_s)
        self.assertTrue(ok["passed"])
        bad_ov = mod.audit_seed_disjointness(cal_s, test_s + [cal_s[0]])
        self.assertFalse(bad_ov["passed"])
        self.assertEqual(bad_ov["overlap_count"], 1)

        lo, hi = mod.wilson_ci95(965, 1000)
        self.assertGreater(lo, 0.95)
        self.assertLess(hi, 0.98)

        # Clean synthetic separation
        ev = mod.evaluate_one_sided_classifier(
            [0.09, 0.10, 0.11, 0.10],
            [0.14, 0.15, 0.16, 0.15],
            [0.095, 0.105, 0.100, 0.110],
            [0.145, 0.155, 0.150, 0.160],
            higher_is_pos=True,
            analytic_threshold=0.125,
        )
        self.assertEqual(ev["test_accuracy"], 1.0)
        self.assertEqual(ev["roc_auc"], 1.0)
        self.assertEqual(ev["analytic_oracle_accuracy"], 1.0)

        doc = _make_clean_map4b_receipt()
        s = mod.summarize_n95_curve(doc["curvatures"]["0.50"]["cells"], metric_key="f2")
        self.assertEqual(s["n95_grid_point"], 40960)
        self.assertEqual(s["n95_wilson_lb"], 49152)
        self.assertGreater(s["n95_interp"], 32768.0)
        self.assertLess(s["n95_interp"], 40960.0)

    def test_validate_map4b_receipt_accepts_clean_receipt(self) -> None:
        doc = _make_clean_map4b_receipt()
        self.assertEqual(mod.validate_map4b_receipt(doc), [])
        mod.assert_valid_map4b_receipt(doc)

    def test_validate_receipt_rejects_nonzero_kernel_authority_and_bad_epistemic_label(self) -> None:
        d1 = _make_clean_map4b_receipt()
        d1["kernel_authority"] = 1
        with self.assertRaises(mod.Map4bValidationError):
            mod.assert_valid_map4b_receipt(d1)

        d2 = _make_clean_map4b_receipt()
        d2["epistemic_label"] = "proved"
        with self.assertRaises(mod.Map4bValidationError):
            mod.assert_valid_map4b_receipt(d2)

    def test_validate_receipt_rejects_nonzero_cloud_cu(self) -> None:
        doc = _make_clean_map4b_receipt()
        doc["cloud_cu_spent"] = 0.5
        with self.assertRaises(mod.Map4bValidationError):
            mod.assert_valid_map4b_receipt(doc)

    def test_validate_receipt_rejects_volume_matching_and_oracle_fp64_failures(self) -> None:
        d1 = _make_clean_map4b_receipt()
        d1["volume_matching_check"]["max_rel_err"] = 1e-6
        with self.assertRaises(mod.Map4bValidationError):
            mod.assert_valid_map4b_receipt(d1)

        d2 = _make_clean_map4b_receipt()
        d2["oracle_crosscheck"]["max_int_diff"] = 1
        with self.assertRaises(mod.Map4bValidationError):
            mod.assert_valid_map4b_receipt(d2)

        d3 = _make_clean_map4b_receipt()
        d3["fp64_parity_check"]["max_int_diff"] = 2
        with self.assertRaises(mod.Map4bValidationError):
            mod.assert_valid_map4b_receipt(d3)

    def test_validate_receipt_rejects_seed_overlap_and_duplicates(self) -> None:
        d1 = _make_clean_map4b_receipt()
        d1["seed_audit"]["overlap_count"] = 1
        with self.assertRaises(mod.Map4bValidationError):
            mod.assert_valid_map4b_receipt(d1)

        d2 = _make_clean_map4b_receipt()
        d2["seed_audit"]["cal_duplicates"] = 2
        with self.assertRaises(mod.Map4bValidationError):
            mod.assert_valid_map4b_receipt(d2)

    def test_validate_receipt_rejects_null_control_out_of_band(self) -> None:
        d1 = _make_clean_map4b_receipt()
        d1["null_control"]["cells"][0]["metrics"]["f2"]["test_accuracy"] = 0.62
        with self.assertRaises(mod.Map4bValidationError):
            mod.assert_valid_map4b_receipt(d1)

        d2 = _make_clean_map4b_receipt()
        d2["null_control"]["passed"] = False
        with self.assertRaises(mod.Map4bValidationError):
            mod.assert_valid_map4b_receipt(d2)

    def test_validate_receipt_rejects_weak_planted_signal_control(self) -> None:
        doc = _make_clean_map4b_receipt()
        doc["planted_signal_control"]["checks"][0]["test_accuracy"] = 0.91
        doc["planted_signal_control"]["checks"][0]["wilson_ci95_low"] = 0.88
        with self.assertRaises(mod.Map4bValidationError):
            mod.assert_valid_map4b_receipt(doc)

    def test_validate_receipt_rejects_n95_claim_without_wilson_ci_or_grid_support(self) -> None:
        # Claiming n95_wilson_lb = 40960 where wilson_ci95_low is only 0.939 < 0.95 MUST fail!
        d1 = _make_clean_map4b_receipt()
        d1["curvatures"]["0.50"]["n95_summary"]["f2"]["n95_wilson_lb"] = 40960
        with self.assertRaises(mod.Map4bValidationError):
            mod.assert_valid_map4b_receipt(d1)

        # Claiming n95_grid_point = 32768 where test_accuracy is 0.931 < 0.95 MUST fail!
        d2 = _make_clean_map4b_receipt()
        d2["curvatures"]["0.50"]["n95_summary"]["f2"]["n95_grid_point"] = 32768
        with self.assertRaises(mod.Map4bValidationError):
            mod.assert_valid_map4b_receipt(d2)

    def test_validate_receipt_rejects_nonfinite_and_pii_or_local_paths(self) -> None:
        d1 = _make_clean_map4b_receipt()
        d1["nonfinite_count"] = 1
        with self.assertRaises(mod.Map4bValidationError):
            mod.assert_valid_map4b_receipt(d1)

        d2 = _make_clean_map4b_receipt()
        d2["note"] = "/" + "Users" + "/alice/private/out.json"
        with self.assertRaises(mod.Map4bValidationError):
            mod.assert_valid_map4b_receipt(d2)

    def test_committed_raw_output_receipt_passes_fail_closed_validation(self) -> None:
        receipt_path = REPO_ROOT / "docs" / "research" / "2026-12-31_map4b_single_order_raw_output.json"
        if not receipt_path.is_file():
            self.skipTest("Committed MAP-4b raw output JSON not present in isolated mutant stage")
        doc = json.loads(receipt_path.read_text(encoding="utf-8"))
        mod.assert_valid_map4b_receipt(doc)
        self.assertEqual(doc["cloud_cu_spent"], 0.0)
        self.assertEqual(doc["kernel_authority"], 0)
        self.assertEqual(doc["epistemic_label"], "computed, not proved")


if __name__ == "__main__":
    unittest.main()
