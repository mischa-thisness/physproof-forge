"""Unit tests and positive/negative guard controls for campaigns.map6_layered_order_sums_n24."""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import unittest

from campaigns import map6_layered_order_sums_n24 as mod

REPO_ROOT = Path(__file__).resolve().parent.parent


def _valid_map6_pilot() -> dict:
    return {
        "cpu_oracle_n3_to_n12_exact": True,
        "max_cpu_oracle_diff": 0,
        "r6_parity_n3_to_n20_exact": True,
        "max_r6_parity_diff": 0,
        "dual_engine_sos_vs_direct_exact": True,
        "max_dual_engine_diff": 0,
        "orbit_weight_checksums_verified": True,
        "projected_n21_to_n22_s": 120.0,
    }


def _valid_map6_receipt() -> dict:
    return {
        "schema": mod.SCHEMA_MAP6_RECEIPT,
        "kernel_authority": 0,
        "epistemic_label": mod.EPISTEMIC_LABEL,
        "b6_status": "missing",
        "cloud_cu_spent": 0.0,
        "plan_path": mod.MAP6_PLAN_PATH,
        "plan_commit": mod.MAP6_PLAN_COMMIT,
        "wall_time_s": 420.5,
        "n_max_all3_completed": 23,
        "n_max_pi_completed": 24,
        "check_primes_verified": True,
        "orbit_weight_checksums_verified": True,
        "mod8_histograms_and_inversion_verified": True,
        "cpu_oracle_n3_to_n12_verified": True,
        "max_cpu_oracle_diff": 0,
        "r6_parity_n3_to_n20_verified": True,
        "max_r6_parity_diff": 0,
        "dual_engine_parity_verified": True,
        "max_dual_engine_diff": 0,
    }


class TestMap6ExactArithmeticAndGuards(unittest.TestCase):
    def test_verify_crt_primes_mod8_positive_and_negative(self) -> None:
        prod = mod.verify_crt_primes_mod8()
        self.assertGreater(prod, 2 * (1 << 144))
        bad_primes = list(mod.CRT_30BIT_MOD8_PRIMES)
        bad_primes[0] = (1073741789, 2, 4)  # not == 1 (mod 8)
        with self.assertRaisesRegex(mod.Map6GuardError, "Invalid 30-bit mod-8 prime"):
            mod.verify_crt_primes_mod8(bad_primes)

    def test_crt_reconstruct_positive_control(self) -> None:
        vals = [0, 1, -1, 123456789012345678901234567890, -(1 << 140) + 777, (1 << 144) - 1]
        for v in vals:
            rems = [v % p for p, _, _ in mod.CRT_30BIT_MOD8_PRIMES]
            rec = mod.crt_reconstruct_signed_mod8(rems, expected_abs_bound=1 << 144)
            self.assertEqual(rec, v)

    def test_crt_reconstruct_rejects_check_prime_mismatch(self) -> None:
        v = -98765432109876543210987654321
        rems = [v % p for p, _, _ in mod.CRT_30BIT_MOD8_PRIMES]
        rems[6] = (rems[6] + 1) % mod.CRT_30BIT_MOD8_PRIMES[6][0]
        with self.assertRaisesRegex(mod.Map6GuardError, "check-prime mismatch"):
            mod.crt_reconstruct_signed_mod8(rems, expected_abs_bound=1 << 144)

    def test_crt_reconstruct_rejects_abs_bound_violation(self) -> None:
        v = 5000
        rems = [v % p for p, _, _ in mod.CRT_30BIT_MOD8_PRIMES]
        with self.assertRaisesRegex(mod.Map6GuardError, "exceeds exact bound"):
            mod.crt_reconstruct_signed_mod8(rems, expected_abs_bound=1000)

    def test_algebraic_coords_and_roots7_roundtrip_positive_control(self) -> None:
        h = mod.pure_python_cpu_oracle_mod8(2, 3, 2)
        self.assertEqual(sum(h), 1 << (3 * 4))
        # Evaluate at all 7 roots mod every prime, invert back, and recover exact mod-8 histogram!
        coords_by_p = []
        for p, w8, iv in mod.CRT_30BIT_MOD8_PRIMES:
            roots = [p - 1, iv, p - iv, w8, pow(w8, 3, p), pow(w8, 5, p), pow(w8, 7, p)]
            rvals = [sum(h[r] * pow(q, r, p) for r in range(8)) % p for q in roots]
            coords_by_p.append(mod.roots7_to_algebraic_coords_mod_p(rvals, p, w8, iv))
        exact_coords = [
            mod.crt_reconstruct_signed_mod8(
                [coords_by_p[pi][k] for pi in range(7)],
                expected_abs_bound=1 << 12,
            )
            for k in range(7)
        ]
        rec_h = mod.algebraic_coords_to_mod8_hist(
            exact_coords[0], exact_coords[1], exact_coords[2], exact_coords[3:7], 2, 3, 2
        )
        self.assertEqual(rec_h, h)

    def test_algebraic_coords_rejects_mod4_divisibility_violation(self) -> None:
        h = mod.pure_python_cpu_oracle_mod8(1, 2, 1)
        z_pi = sum(h[r] if r % 2 == 0 else -h[r] for r in range(8))
        x_pi2 = (h[0] + h[4]) - (h[2] + h[6])
        y_pi2 = (h[1] + h[5]) - (h[3] + h[7])
        z4 = [h[0] - h[4], h[1] - h[5], h[2] - h[6], h[3] - h[7]]
        # Perturb x_pi2 by +1 -> breaks mod-4 divisibility!
        with self.assertRaisesRegex(mod.Map6GuardError, "Mod-4 divisibility check FAILED"):
            mod.algebraic_coords_to_mod8_hist(z_pi, x_pi2 + 1, y_pi2, z4, 1, 2, 1)

    def test_verify_mod8_histogram_rejects_bad_total_and_negative(self) -> None:
        h = mod.pure_python_cpu_oracle_mod8(1, 2, 1)
        mod.verify_mod8_histogram(h, 1, 2, 1)
        bad_tot = list(h)
        bad_tot[0] += 1
        with self.assertRaisesRegex(mod.Map6GuardError, "total mismatch"):
            mod.verify_mod8_histogram(bad_tot, 1, 2, 1)
        bad_neg = list(h)
        bad_neg[0] = -1
        bad_neg[1] += 1
        with self.assertRaisesRegex(mod.Map6GuardError, "Invalid or negative bin"):
            mod.verify_mod8_histogram(bad_neg, 1, 2, 1)

    def test_binomial_inversion_positive_control(self) -> None:
        by_b = {b: mod.pure_python_cpu_oracle_mod8(2, b, 2) for b in (1, 2, 3)}
        full_by_b = mod.layered_to_full_mod8_histograms(by_b, 2, 2)
        pi_by_b = {b: sum(v if r % 2 == 0 else -v for r, v in enumerate(h)) for b, h in by_b.items()}
        full_pi_scalar = mod.layered_to_full_pi_scalar(pi_by_b, 2, 2)
        for b in (1, 2, 3):
            self.assertEqual(sum(full_by_b[b]), (3 ** b) * (3 ** b))
            z_pi_from_hist = sum(v if r % 2 == 0 else -v for r, v in enumerate(full_by_b[b]))
            self.assertEqual(z_pi_from_hist, full_pi_scalar[b])

    def test_binomial_inversion_rejects_negative_count(self) -> None:
        by_b = {b: mod.pure_python_cpu_oracle_mod8(2, b, 2) for b in (1, 2, 3)}
        bad_by_b = {b: list(h) for b, h in by_b.items()}
        bad_by_b[1] = [0] * 8
        bad_by_b[1][0] = 16
        with self.assertRaisesRegex(mod.Map6GuardError, "Negative binomial-inverted full count"):
            mod.layered_to_full_mod8_histograms(bad_by_b, 2, 2)

    def test_trend_classification_rules_and_canonical_k_layer_counts(self) -> None:
        falling = {18: 0.75, 19: 0.74, 20: 0.72, 21: 0.70, 22: 0.68, 23: 0.66}
        cancels = {21: 0.05, 22: 0.04, 23: 0.03}
        v_fall = mod.classify_coupling_trend(falling, cancels, 23)
        self.assertEqual(v_fall["verdict"], "KEEPS_FALLING")
        self.assertTrue(v_fall["strong_cross_size_cancellation"])

        rising = {18: 0.86, 19: 0.87, 20: 0.88, 21: 0.89, 22: 0.90, 23: 0.91}
        v_rise = mod.classify_coupling_trend(rising, {21: 0.7, 22: 0.7, 23: 0.7}, 23)
        self.assertEqual(v_rise["verdict"], "RISING")
        self.assertFalse(v_rise["strong_cross_size_cancellation"])

        flat = {18: 0.76, 19: 0.76, 20: 0.76, 21: 0.759, 22: 0.761, 23: 0.760}
        v_flat = mod.classify_coupling_trend(flat, {21: 0.3, 22: 0.3, 23: 0.3}, 23)
        self.assertEqual(v_flat["verdict"], "LEVELS_OFF")

        kl = mod.compute_canonical_k_layer_counts(max_n=12, max_k=6)
        self.assertEqual(int(kl["by_n"]["3"]["L3_full"]), 6)
        self.assertEqual(int(kl["by_n"]["4"]["L3_full"]), 84)
        self.assertEqual(int(kl["by_n"]["5"]["L3_full"]), 1110)

    def test_ptx_source_sanity_and_zero_float_ops(self) -> None:
        ptx = mod.build_map6_ptx_source()
        self.assertIn(".version 8.0", ptx)
        self.assertIn(".visible .entry sos_all3_shared(", ptx)
        self.assertIn(".visible .entry direct_mat_ref_gpu(", ptx)
        self.assertIn(".visible .entry sos_large_b_global(", ptx)
        self.assertNotIn(".f32", ptx)
        self.assertNotIn(".f64", ptx)
        self.assertNotIn("/" + "home/", ptx)


class TestMap6PilotAndReceiptGuards(unittest.TestCase):
    def test_pilot_gate_positive_control(self) -> None:
        mod.validate_map6_pilot_gate(_valid_map6_pilot())

    def test_pilot_gate_rejects_cpu_oracle_failure(self) -> None:
        bad = _valid_map6_pilot()
        bad["max_cpu_oracle_diff"] = 1
        with self.assertRaisesRegex(mod.Map6GuardError, "Non-zero CPU oracle diff"):
            mod.validate_map6_pilot_gate(bad)

    def test_pilot_gate_rejects_r6_parity_failure(self) -> None:
        bad = _valid_map6_pilot()
        bad["max_r6_parity_diff"] = 2
        with self.assertRaisesRegex(mod.Map6GuardError, "Non-zero Round-6 parity diff"):
            mod.validate_map6_pilot_gate(bad)

    def test_pilot_gate_rejects_dual_engine_failure(self) -> None:
        bad = _valid_map6_pilot()
        bad["max_dual_engine_diff"] = 3
        with self.assertRaisesRegex(mod.Map6GuardError, "Non-zero dual-engine diff"):
            mod.validate_map6_pilot_gate(bad)

    def test_receipt_positive_control(self) -> None:
        mod.validate_map6_receipt(_valid_map6_receipt())

    def test_receipt_rejects_nonzero_kernel_authority(self) -> None:
        bad = _valid_map6_receipt()
        bad["kernel_authority"] = 1
        with self.assertRaisesRegex(mod.Map6GuardError, "kernel_authority"):
            mod.validate_map6_receipt(bad)

    def test_receipt_rejects_wrong_epistemic_label(self) -> None:
        bad = _valid_map6_receipt()
        bad["epistemic_label"] = "proved"
        with self.assertRaisesRegex(mod.Map6GuardError, "epistemic_label"):
            mod.validate_map6_receipt(bad)

    def test_receipt_rejects_nonzero_cloud_cu(self) -> None:
        bad = _valid_map6_receipt()
        bad["cloud_cu_spent"] = 0.5
        with self.assertRaisesRegex(mod.Map6GuardError, "cloud_cu_spent"):
            mod.validate_map6_receipt(bad)

    def test_receipt_rejects_wall_time_over_budget(self) -> None:
        bad = _valid_map6_receipt()
        bad["wall_time_s"] = mod.MAP6_MAX_WALL_TIME_S + 10.0
        with self.assertRaisesRegex(mod.Map6GuardError, "wall-clock ceiling"):
            mod.validate_map6_receipt(bad)

    def test_receipt_rejects_empty_plan_commit(self) -> None:
        bad = _valid_map6_receipt()
        bad["plan_commit"] = "   "
        with self.assertRaisesRegex(mod.Map6GuardError, "plan_commit"):
            mod.validate_map6_receipt(bad)

    def test_receipt_rejects_pii_leak(self) -> None:
        bad = _valid_map6_receipt()
        bad["note"] = "leak " + "/" + "Users" + "/alice/secret.txt"
        with self.assertRaisesRegex(ValueError, "Zero-PII scrub FAILED"):
            mod.validate_map6_receipt(bad)


class TestMap6CommittedRawOutput(unittest.TestCase):
    def test_committed_map6_raw_output_valid_and_matches_round6(self) -> None:
        raw_path = REPO_ROOT / "docs" / "research" / "2026-12-31_map6_layered_order_sums_raw_output.json"
        r6_path = REPO_ROOT / "docs" / "research" / "2026-12-31_gpu4_local_rtx5090_k6_and_n20_summary.json"
        if not raw_path.is_file():
            self.skipTest("Committed MAP-6 raw output not present in isolated mutation stage")
        doc = json.loads(raw_path.read_text(encoding="utf-8"))
        mod.validate_map6_receipt(doc)
        mod.validate_map6_pilot_gate(doc["pilot_summary"])
        self.assertEqual(doc["b6_status"], "missing")
        self.assertEqual(doc["plan_commit"], mod.MAP6_PLAN_COMMIT)
        max_diff, _ = mod.verify_round6_parity(doc["multinomial_totals_mod8"], r6_path)
        self.assertEqual(max_diff, 0)
        # Re-verify every n = 3..n_max_all3_completed full/layered total matches exact L3_full count!
        kl = doc["canonical_k_layer_counts_n1_to_n24"]["by_n"]
        for n in range(3, doc["n_max_all3_completed"] + 1):
            row = doc["multinomial_totals_mod8"][str(n)]
            self.assertEqual(row["full_total_orders"], kl[str(n)]["L3_full"])
            self.assertEqual(sum(int(x) for x in row["full_mod8_hist"]), int(row["full_total_orders"]))
            self.assertEqual(sum(int(x) for x in row["layered_mod8_hist"]), int(row["layered_total_orders"]))


if __name__ == "__main__":
    unittest.main()
