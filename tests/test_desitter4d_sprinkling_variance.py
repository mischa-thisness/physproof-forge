"""Unit tests for campaigns.desitter4d_sprinkling_variance (GPU-5 local 4D de Sitter)."""
from __future__ import annotations

import ast
import copy
import math
from pathlib import Path
import random
import sys
import unittest

from campaigns import desitter4d_sprinkling_variance as mod

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_clean_local_receipt() -> dict:
    return {
        "schema": mod.SCHEMA_GPU5_RESULT,
        "kernel_authority": 0,
        "epistemic_label": mod.GPU5_EPISTEMIC_BANNER,
        "epistemic_code": mod.GPU5_EPISTEMIC_CODE,
        "cloud_cu_spent": 0.0,
        "protocol_path": mod.GPU5_PROTOCOL_PATH,
        "protocol_commit": mod.GPU5_PROTOCOL_COMMIT,
        "seed": 20261230,
        "elapsed_seconds": 12.3,
        "device_info": {"gpu_name": "Test Local GPU", "compute_cap": "12.0", "vram_gib": 24.0},
        "oracle_crosscheck": {
            "passed": True,
            "max_int_diff": 0,
            "max_rel_fp64_diff": 1e-14,
            "cases": [{"n": 280, "diff_outdeg": 0}],
        },
        "fp64_parity_check": {
            "passed": True,
            "n_elements": 27947,
            "max_int_diff": 0,
        },
        "filter_equivalence_check": {
            "passed": True,
            "n_elements": 27947,
            "unsmeared_int_diff": 0,
            "cut500_int_diff": 0,
            "rel_diff_eps_0p1": 1e-14,
        },
        "chain6_calibration": {
            "max_abs_z_layers": 1.4,
            "max_abs_z_unsmeared": 1.1,
            "max_abs_z_smeared": 1.8,
            "rel_err_smeared_anchor": 0.015,
        },
        "nonfinite_count": 0,
        "summaries": {},
    }


def _bruteforce_on3(points: list[tuple[float, float, float, float]], in_k: list[bool]) -> dict:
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
    hist_all: dict[int, int] = {}
    hist_k: dict[int, int] = {}
    for i in range(n):
        for j in range(i + 1, n):
            if not rel[i][j]:
                continue
            cnt = sum(1 for k in range(i + 1, j) if rel[i][k] and rel[k][j])
            hist_all[cnt] = hist_all.get(cnt, 0) + 1
            if in_k[j]:
                hist_k[cnt] = hist_k.get(cnt, 0) + 1
    return {"out_degrees": out_deg, "hist_all": hist_all, "hist_interior": hist_k}


class TestDesitter4DSprinklingVariance(unittest.TestCase):
    def test_zero_third_party_top_level_imports_and_kernel_authority_zero(self) -> None:
        mod_path = REPO_ROOT / "campaigns" / "desitter4d_sprinkling_variance.py"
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
        self.assertEqual(mod.GPU5_EPISTEMIC_BANNER, "computed, not proved")

    def test_exact_geometry_volume_interior_cylinder_and_monotone_sigma_inversion(self) -> None:
        v_d = mod.desitter4_upright_volume(H=1.0, p0=-2.0, x0=-1.0)
        expected_v_d = (4.0 * math.pi / 3.0) * (math.log(9.0 / 8.0) - 1.0 / 9.0)
        self.assertAlmostEqual(v_d, expected_v_d, places=15)
        self.assertAlmostEqual(v_d, 0.027947292182311, places=12)

        v_k = mod.desitter4_interior_cylinder_volume()
        expected_v_k = (4.0 * math.pi / 9.0) * (0.12 ** 3) * (1.25 ** -3 - 1.45 ** -3)
        self.assertAlmostEqual(v_k, expected_v_k, places=15)
        self.assertGreater(v_k, 0.0)
        self.assertLess(v_k, v_d)

        for target_v in (1e-8, 1e-5, 1e-3, v_d):
            sig = mod.invert_desitter4_sigma_for_volume(target_v, H=1.0)
            reconstructed = (4.0 * math.pi / 3.0) * (math.log1p(sig) - sig / (1.0 + sig))
            self.assertAlmostEqual(reconstructed, target_v, delta=1e-14 * max(1.0, target_v))

        self.assertEqual(mod.invert_desitter4_sigma_for_volume(0.0), 0.0)
        self.assertGreater(mod.safe_chernoff_rho_vol_cutoff(3), 75.0)
        with self.assertRaises(ValueError):
            mod.desitter4_diamond_volume(0.0, (-2.0, 0.0, 0.0, 0.0), (-1.0, 0.0, 0.0, 0.0))

    def test_exact_time_cdf_matches_volume_antiderivative_and_endpoints(self) -> None:
        tm = -1.5
        w_lo = mod.desitter4_time_cdf_antideriv(tm, -2.0) - mod.desitter4_time_cdf_antideriv(-2.0, -2.0)
        w_hi = mod.desitter4_time_cdf_antideriv(tm, -1.0) - mod.desitter4_time_cdf_antideriv(-1.0, -1.0)
        v_from_cdf = (4.0 * math.pi / 3.0) * (w_lo + w_hi)
        self.assertAlmostEqual(v_from_cdf, mod.desitter4_upright_volume(), places=13)

        self.assertAlmostEqual(mod.invert_desitter4_time_cdf(0.0), -2.0, places=10)
        self.assertAlmostEqual(mod.invert_desitter4_time_cdf(1.0), -1.0, places=10)
        t_prev = -2.0
        for u in (0.01, 0.1, 0.3659, 0.5, 0.85, 0.99):
            t_cur = mod.invert_desitter4_time_cdf(u)
            self.assertGreater(t_cur, t_prev)
            self.assertLess(t_cur, -1.0)
            t_prev = t_cur

    def test_chain6_calibration_exact_expectations_match_lean_3dp_targets(self) -> None:
        for rho, target_3dp in mod.CHAIN6_CALIBRATION_TARGETS_3DP.items():
            info = mod.exact_expected_bd4_const_one_and_layers(rho, order=48)
            val = info["expected_bd4_const_one"]
            self.assertAlmostEqual(val, target_3dp, delta=0.001)
            self.assertEqual(len(info["expected_layer_counts"]), 4)
            for nk in info["expected_layer_counts"]:
                self.assertGreater(nk, 0.0)
            self.assertEqual(info["continuum_limit"], -6.0)

    def test_f4_smear_weight_exact_poisson_expectation_identity(self) -> None:
        # Exact identity: E_{n ~ Poisson(lam)}[f_4(n, eps)] == layerKernel(eps * lam)
        for lam in (0.5, 2.5, 10.0, 40.0):
            for eps in (1.0, 0.5, 0.2, 0.1, 0.02):
                xi = eps * lam
                exact = math.exp(-xi) * (1.0 - 9.0 * xi + 8.0 * xi * xi - (4.0 / 3.0) * xi * xi * xi)
                n_max = int(lam + 12.0 * math.sqrt(max(lam, 1.0)) + 40)
                total = 0.0
                for n in range(n_max + 1):
                    p_n = math.exp(-lam + n * math.log(lam) - math.lgamma(n + 1))
                    total += p_n * mod.f4_smear_weight(n, eps)
                self.assertAlmostEqual(total, exact, delta=1e-11)

        with self.assertRaises(ValueError):
            mod.f4_smear_weight(0, 0.0)
        with self.assertRaises(ValueError):
            mod.f4_smear_weight(0, 1.5)

    def test_bitparallel_stdlib_matches_bruteforce_on3_exact(self) -> None:
        rng = random.Random(20261230)
        pts = mod.sample_desitter4_poisson_sprinkling(5e3, rng, fixed_n=90)
        in_k = [mod.is_in_interior_cylinder(p) for p in pts]
        ref = _bruteforce_on3(pts, in_k)
        bp = mod.bitparallel_count_intervals_stdlib(pts, in_k)
        self.assertEqual(bp["n_elements"], 90)
        self.assertEqual(bp["out_degrees"], ref["out_degrees"])
        self.assertEqual(bp["hist_all"], ref["hist_all"])
        self.assertEqual(bp["hist_interior"], ref["hist_interior"])

        # Check operator & action evaluations remain finite across unsmeared & smeared eps
        for eps in (1.0, 0.2, 0.05):
            op = mod.eval_bd4_tip_operator(bp["out_degrees"], None, 1.0, 5e3, eps)
            s_bd, i_eh = mod.eval_bd4_action_from_histogram(bp["n_elements"], bp["hist_all"], 5e3, eps)
            self.assertTrue(math.isfinite(op))
            self.assertTrue(math.isfinite(s_bd))
            self.assertTrue(math.isfinite(i_eh))

    def test_summarize_samples_and_power_law_1d_2d_exact_recovery(self) -> None:
        vals = [-6.4, -6.1, -6.0, -5.9, -5.6, -6.2, -5.8, -6.0]
        s = mod.summarize_samples(vals, exact_mean=-6.0, continuum_limit=-6.0)
        self.assertEqual(s["n_realizations"], 8)
        self.assertAlmostEqual(s["sample_mean"], -6.0, places=12)
        self.assertAlmostEqual(s["z_score"], 0.0, places=12)
        self.assertEqual(s["sign_accuracy"], 1.0)
        self.assertEqual(s["epistemic_label"], "computed, not proved")

        # Synthetic exact power law: SD = 1.7 * rho^0.75 * eps^1.25 -> alpha_c = 0.60
        pts_2d = []
        for rho in (1e4, 1e5, 1e6, 1e7):
            for eps in (1.0, 0.1, 0.01, 1e-3):
                pts_2d.append((rho, eps, 1.7 * (rho ** 0.75) * (eps ** 1.25)))
        fit2 = mod.fit_power_law_2d(pts_2d)
        self.assertAlmostEqual(fit2["prefactor_A"], 1.7, places=10)
        self.assertAlmostEqual(fit2["gamma_rho"], 0.75, places=10)
        self.assertAlmostEqual(fit2["beta_eps"], 1.25, places=10)
        self.assertAlmostEqual(fit2["alpha_critical"], 0.60, places=10)
        self.assertAlmostEqual(fit2["r2"], 1.0, places=12)

        fit1 = mod.fit_power_law_1d([(1e3, 2.0 * (1e3 ** 0.75)), (1e5, 2.0 * (1e5 ** 0.75)), (1e7, 2.0 * (1e7 ** 0.75))])
        self.assertAlmostEqual(fit1["slope"], 0.75, places=10)
        self.assertAlmostEqual(fit1["prefactor_A"], 2.0, places=10)

    def test_validate_gpu5_local_receipt_accepts_clean_zero_cu_receipt(self) -> None:
        doc = _make_clean_local_receipt()
        self.assertEqual(mod.validate_gpu5_local_receipt(doc), [])
        mod.assert_valid_gpu5_local_receipt(doc)

    def test_validate_gpu5_local_receipt_rejects_bad_epistemic_label_and_nonzero_kernel_authority(self) -> None:
        doc1 = _make_clean_local_receipt()
        doc1["kernel_authority"] = 1
        with self.assertRaises(mod.Gpu5ValidationError):
            mod.assert_valid_gpu5_local_receipt(doc1)

        doc2 = _make_clean_local_receipt()
        doc2["epistemic_label"] = "proved"
        with self.assertRaises(mod.Gpu5ValidationError):
            mod.assert_valid_gpu5_local_receipt(doc2)

    def test_validate_gpu5_local_receipt_rejects_nonzero_cloud_cu(self) -> None:
        doc = _make_clean_local_receipt()
        doc["cloud_cu_spent"] = 0.25
        with self.assertRaises(mod.Gpu5ValidationError):
            mod.assert_valid_gpu5_local_receipt(doc)

    def test_validate_gpu5_local_receipt_rejects_failed_oracle_fp64_and_filter_gates(self) -> None:
        doc1 = _make_clean_local_receipt()
        doc1["oracle_crosscheck"]["max_int_diff"] = 1
        with self.assertRaises(mod.Gpu5ValidationError):
            mod.assert_valid_gpu5_local_receipt(doc1)

        doc2 = _make_clean_local_receipt()
        doc2["fp64_parity_check"]["max_int_diff"] = 2
        with self.assertRaises(mod.Gpu5ValidationError):
            mod.assert_valid_gpu5_local_receipt(doc2)

        doc3 = _make_clean_local_receipt()
        doc3["filter_equivalence_check"]["unsmeared_int_diff"] = 1
        with self.assertRaises(mod.Gpu5ValidationError):
            mod.assert_valid_gpu5_local_receipt(doc3)

    def test_validate_gpu5_local_receipt_rejects_calibration_z_and_anchor_rel_err_exceeded(self) -> None:
        doc1 = _make_clean_local_receipt()
        doc1["chain6_calibration"]["max_abs_z_unsmeared"] = 4.2
        with self.assertRaises(mod.Gpu5ValidationError):
            mod.assert_valid_gpu5_local_receipt(doc1)

        doc2 = _make_clean_local_receipt()
        doc2["chain6_calibration"]["rel_err_smeared_anchor"] = 0.25
        with self.assertRaises(mod.Gpu5ValidationError):
            mod.assert_valid_gpu5_local_receipt(doc2)

    def test_validate_gpu5_local_receipt_rejects_nonfinite_and_pii_or_local_paths(self) -> None:
        doc1 = _make_clean_local_receipt()
        doc1["nonfinite_count"] = 1
        with self.assertRaises(mod.Gpu5ValidationError):
            mod.assert_valid_gpu5_local_receipt(doc1)

        doc2 = _make_clean_local_receipt()
        doc2["note"] = "/" + "Users" + "/alice/private/out.json"
        with self.assertRaises(mod.Gpu5ValidationError):
            mod.assert_valid_gpu5_local_receipt(doc2)

    def test_analyze_campaign_scaling_end_to_end_on_synthetic_summaries(self) -> None:
        summaries = {}
        for label, rho in (("rho_1e4", 1e4), ("rho_1e5", 1e5), ("rho_1e6", 1e6), ("N_1e5", 3.578e6)):
            tip1 = {}
            for eps in (1.0, 0.2, 0.1, 0.05, 0.01):
                ek = f"{eps:.8g}"
                sd = 2.0 * (rho ** 0.75) * (eps ** 1.25)
                tip1[ek] = {
                    "n_realizations": 100,
                    "sample_mean": -5.5,
                    "sample_sd": sd,
                    "iqr": 1.35 * sd,
                    "rmse_to_continuum": sd,
                    "excess_kurtosis": 0.0,
                    "sign_accuracy": 0.9,
                }
            summaries[label] = {"rho": rho, "tip_op1": tip1}
        res = mod.analyze_campaign_scaling({"summaries": summaries})
        self.assertEqual(res["epistemic_label"], "computed, not proved")
        self.assertAlmostEqual(res["power_law_2d_fits"]["tip_op1"]["alpha_critical"], 0.60, places=6)
        self.assertAlmostEqual(res["unsmeared_1d_fits"]["tip_op1"]["slope"], 0.75, places=6)

    def test_committed_summary_receipt_passes_fail_closed_validation(self) -> None:
        import json

        receipt_path = REPO_ROOT / "docs" / "research" / "2026-12-30_gpu5_desitter4d_variance_summary.json"
        if not receipt_path.is_file():
            self.skipTest("Committed summary receipt not staged in isolated mutant copy")
        doc = json.loads(receipt_path.read_text(encoding="utf-8"))
        mod.assert_valid_gpu5_local_receipt(doc)
        self.assertEqual(doc["cloud_cu_spent"], 0.0)
        self.assertEqual(doc["kernel_authority"], 0)
        self.assertEqual(doc["epistemic_label"], "computed, not proved")


if __name__ == "__main__":
    unittest.main()
