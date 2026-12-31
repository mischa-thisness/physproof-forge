"""Unit tests and positive/negative guard controls for campaigns.layered_order_sums (GPU-4)."""
from __future__ import annotations

import json
import math
import unittest

from campaigns.layered_order_sums import (
    CALIBRATION_K_PI,
    CRT_30BIT_PRIMES,
    CRT_30BIT_RECON_COUNT,
    EPISTEMIC_LABEL,
    GPU4_PILOT_REGISTRATION,
    NTT_20BIT_PRIMES,
    NTT_20BIT_RECON_COUNT,
    OEIS_LABELLED_POSETS,
    LayeredOrderCrtError,
    LayeredOrderGuardError,
    bd4_interval_weight,
    brute_layered_mod64_histogram,
    crt_reconstruct_and_verify,
    enumerate_labelled_posets_small,
    eval_mod64_histogram_at_33_couplings,
    exact_layered_mod64_histogram_stdlib,
    exact_layered_sum_pi_stdlib,
    layered_to_full_mod64_histograms,
    render_gpu4_colab_worker_script,
    validate_gpu4_budget,
    validate_gpu4_receipt,
    validate_gpu4_session_name,
    validate_gpu4_sku,
    verify_mod64_histogram,
)
from campaigns.r6_gpu_queue import evaluate_pilot_quantitative_gate


class TestLayeredOrderGuards(unittest.TestCase):
    def test_valid_64bit_skus_accepted(self) -> None:
        self.assertEqual(validate_gpu4_sku("h100"), "h100")
        self.assertEqual(validate_gpu4_sku("A100"), "a100")

    def test_banned_64bit_skus_rejected(self) -> None:
        for bad in ("t4", "l4", "g4", "tpu-v6e"):
            with self.assertRaisesRegex(LayeredOrderGuardError, "Banned 64-bit GPU SKU"):
                validate_gpu4_sku(bad, requires_64bit=True)

    def test_unknown_sku_rejected(self) -> None:
        with self.assertRaisesRegex(LayeredOrderGuardError, "Unsupported GPU-4 SKU"):
            validate_gpu4_sku("v100-mystery", requires_64bit=True)

    def test_valid_session_name_accepted(self) -> None:
        self.assertEqual(validate_gpu4_session_name("exp-gpu4-pilot"), "exp-gpu4-pilot")
        self.assertEqual(validate_gpu4_session_name("exp-gpu4-k6-u1"), "exp-gpu4-k6-u1")

    def test_protected_sibling_session_rejected(self) -> None:
        with self.assertRaisesRegex(LayeredOrderGuardError, "protected sibling"):
            validate_gpu4_session_name("physproof-main")
        with self.assertRaisesRegex(LayeredOrderGuardError, "protected sibling"):
            validate_gpu4_session_name("rung2-pi-audit")

    def test_wrong_prefix_session_rejected(self) -> None:
        with self.assertRaisesRegex(LayeredOrderGuardError, "must match"):
            validate_gpu4_session_name("exp-other-run")

    def test_budget_positive_controls(self) -> None:
        d_pilot = validate_gpu4_budget(
            estimated_cu=10.0,
            mode="pilot",
            sku="h100",
            slot="u1",
            slot_balance_cu=5000.0,
            total_balance_cu=8000.0,
            queue_cap_active=False,
        )
        self.assertEqual(d_pilot.sku, "h100")
        self.assertEqual(d_pilot.effective_run_cap_cu, 10.0)

        d_legacy = validate_gpu4_budget(
            estimated_cu=15.0,
            mode="k6_pi",
            sku="a100",
            slot="u1",
            day_spent_cu=10.0,
            slot_balance_cu=5000.0,
            total_balance_cu=8000.0,
            queue_cap_active=False,
        )
        self.assertEqual(d_legacy.effective_run_cap_cu, 15.0)

        d_queue = validate_gpu4_budget(
            estimated_cu=25.0,
            mode="k6_pi",
            sku="h100",
            slot="u2",
            lane_spent_cu=575.0,
            slot_balance_cu=1200.0,
            total_balance_cu=6000.0,
            queue_cap_active=True,
        )
        self.assertEqual(d_queue.lane_after_cu, 600.0)

    def test_pilot_cap_rejects_above_10_cu(self) -> None:
        with self.assertRaisesRegex(LayeredOrderGuardError, "pilot cap"):
            validate_gpu4_budget(
                estimated_cu=10.5,
                mode="pilot",
                sku="h100",
                slot="u1",
                slot_balance_cu=5000.0,
                total_balance_cu=8000.0,
            )

    def test_legacy_run_cap_rejects_above_15_cu(self) -> None:
        with self.assertRaisesRegex(LayeredOrderGuardError, "legacy per-run cap"):
            validate_gpu4_budget(
                estimated_cu=16.0,
                mode="k6_pi",
                sku="a100",
                slot="u1",
                slot_balance_cu=5000.0,
                total_balance_cu=8000.0,
                queue_cap_active=False,
            )

    def test_legacy_day_cap_rejects_above_25_cu(self) -> None:
        with self.assertRaisesRegex(LayeredOrderGuardError, "legacy daily cap"):
            validate_gpu4_budget(
                estimated_cu=12.0,
                mode="k6_pi",
                sku="a100",
                slot="u1",
                day_spent_cu=14.0,
                slot_balance_cu=5000.0,
                total_balance_cu=8000.0,
                queue_cap_active=False,
            )

    def test_session_cap_rejects_above_25_cu(self) -> None:
        with self.assertRaisesRegex(LayeredOrderGuardError, "per-session cap"):
            validate_gpu4_budget(
                estimated_cu=26.0,
                mode="k6_pi",
                sku="h100",
                slot="u1",
                slot_balance_cu=5000.0,
                total_balance_cu=8000.0,
                queue_cap_active=True,
            )

    def test_lane_ceiling_rejects_above_600_cu(self) -> None:
        with self.assertRaisesRegex(LayeredOrderGuardError, "GPU-4 ceiling"):
            validate_gpu4_budget(
                estimated_cu=10.0,
                mode="k6_pi",
                sku="h100",
                slot="u1",
                lane_spent_cu=595.0,
                slot_balance_cu=5000.0,
                total_balance_cu=8000.0,
                queue_cap_active=True,
            )

    def test_unknown_balance_rejected(self) -> None:
        with self.assertRaisesRegex(LayeredOrderGuardError, "Verified slot and total balances"):
            validate_gpu4_budget(
                estimated_cu=2.0,
                mode="pilot",
                sku="h100",
                slot="u1",
                slot_balance_cu=None,
                total_balance_cu=8000.0,
            )

    def test_slot_reserve_floor_rejects_breach(self) -> None:
        with self.assertRaisesRegex(LayeredOrderGuardError, "reserve floor"):
            validate_gpu4_budget(
                estimated_cu=5.0,
                mode="pilot",
                sku="h100",
                slot="u1",
                slot_balance_cu=3502.0,
                total_balance_cu=9000.0,
            )

    def test_total_reserve_floor_rejects_breach(self) -> None:
        with self.assertRaisesRegex(LayeredOrderGuardError, "combined reserve floor"):
            validate_gpu4_budget(
                estimated_cu=5.0,
                mode="pilot",
                sku="h100",
                slot="u1",
                slot_balance_cu=4000.0,
                total_balance_cu=5502.0,
            )

    def test_receipt_validation_positive(self) -> None:
        good = {
            "schema": "physproof-gpu4-layered-order-sums/v1",
            "kernel_authority": 0,
            "epistemic_label": EPISTEMIC_LABEL,
            "check_primes_verified": True,
            "verdict": "GO",
        }
        validate_gpu4_receipt(good)

    def test_receipt_rejects_nonzero_kernel_authority(self) -> None:
        bad_ka = {
            "schema": "physproof-gpu4-layered-order-sums/v1",
            "kernel_authority": 1,
            "epistemic_label": EPISTEMIC_LABEL,
            "check_primes_verified": True,
            "verdict": "GO",
        }
        with self.assertRaisesRegex(LayeredOrderGuardError, "kernel_authority"):
            validate_gpu4_receipt(bad_ka)

    def test_receipt_rejects_wrong_epistemic_label(self) -> None:
        bad_ep = {
            "schema": "physproof-gpu4-layered-order-sums/v1",
            "kernel_authority": 0,
            "epistemic_label": "proved",
            "check_primes_verified": True,
            "verdict": "GO",
        }
        with self.assertRaisesRegex(LayeredOrderGuardError, "epistemic_label"):
            validate_gpu4_receipt(bad_ep)

    def test_receipt_rejects_unverified_check_primes(self) -> None:
        bad_chk = {
            "schema": "physproof-gpu4-layered-order-sums/v1",
            "kernel_authority": 0,
            "epistemic_label": EPISTEMIC_LABEL,
            "check_primes_verified": False,
            "verdict": "GO",
        }
        with self.assertRaisesRegex(LayeredOrderGuardError, "check_primes_verified"):
            validate_gpu4_receipt(bad_chk)

    def test_receipt_rejects_pii_leak(self) -> None:
        bad_pii = {
            "schema": "physproof-gpu4-layered-order-sums/v1",
            "kernel_authority": 0,
            "epistemic_label": EPISTEMIC_LABEL,
            "check_primes_verified": True,
            "note": "leak /Users/alice/secret.txt",
        }
        with self.assertRaisesRegex(ValueError, "Zero-PII scrub FAILED"):
            validate_gpu4_receipt(bad_pii)


class TestLayeredOrderMathAndCrt(unittest.TestCase):
    def test_crt_reconstruct_and_check_primes(self) -> None:
        val = CALIBRATION_K_PI[5]
        rems = [val % p for p in CRT_30BIT_PRIMES]
        rec = crt_reconstruct_and_verify(
            rems,
            CRT_30BIT_PRIMES,
            num_recon_primes=CRT_30BIT_RECON_COUNT,
            signed=True,
            expected_abs_bound=1 << 100,
        )
        self.assertEqual(rec, val)

    def test_crt_requires_check_prime(self) -> None:
        rems = [42 % p for p in CRT_30BIT_PRIMES[:5]]
        with self.assertRaisesRegex(LayeredOrderCrtError, "check prime"):
            crt_reconstruct_and_verify(rems, CRT_30BIT_PRIMES[:5], num_recon_primes=5)

    def test_crt_rejects_corrupted_check_prime(self) -> None:
        val = CALIBRATION_K_PI[4]
        rems = [val % p for p in CRT_30BIT_PRIMES]
        rems[-1] = (rems[-1] + 1) % CRT_30BIT_PRIMES[-1]
        with self.assertRaisesRegex(LayeredOrderCrtError, "check-prime mismatch"):
            crt_reconstruct_and_verify(rems, CRT_30BIT_PRIMES, num_recon_primes=CRT_30BIT_RECON_COUNT)

    def test_histogram_positive_control(self) -> None:
        lay, _ = brute_layered_mod64_histogram(1, 2, 1)
        verify_mod64_histogram(lay, 1, 2, 1)

    def test_histogram_rejects_negative_count(self) -> None:
        lay, _ = brute_layered_mod64_histogram(1, 2, 1)
        bad_neg = list(lay)
        bad_neg[0] = -1
        bad_neg[1] += 1
        with self.assertRaisesRegex(LayeredOrderCrtError, "Negative count"):
            verify_mod64_histogram(bad_neg, 1, 2, 1)

    def test_histogram_rejects_total_mismatch(self) -> None:
        lay, _ = brute_layered_mod64_histogram(1, 2, 1)
        bad_sum = list(lay)
        bad_sum[0] += 1
        with self.assertRaisesRegex(LayeredOrderCrtError, "Histogram total mismatch"):
            verify_mod64_histogram(bad_sum, 1, 2, 1)

    def test_bd4_weights_match_lean_theorem(self) -> None:
        self.assertEqual([bd4_interval_weight(k) for k in range(6)], [-1, 9, -16, 8, 0, 0])

    def test_calibration_k1_k2_k3_stdlib(self) -> None:
        for k in (1, 2, 3):
            self.assertEqual(exact_layered_sum_pi_stdlib(k, 2 * k, k), CALIBRATION_K_PI[k])

    def test_ntt_crt_matches_brute_force_and_binomial_inversion(self) -> None:
        # Test small (a, b, c) covering a=1, a=2, a=3 and a=4 paths!
        for a, b, c in ((1, 2, 1), (1, 3, 2), (2, 2, 2), (2, 3, 2), (3, 2, 3)):
            lay_brute, full_brute = brute_layered_mod64_histogram(a, b, c)
            lay_ntt = exact_layered_mod64_histogram_stdlib(a, b, c)
            self.assertEqual(lay_ntt, lay_brute, f"NTT mismatch for {(a, b, c)}")

        # Also check a=4 path against brute force on (4, 1, 4): 2^8 = 256 orders
        lay_brute_4, _ = brute_layered_mod64_histogram(4, 1, 4)
        lay_ntt_4 = exact_layered_mod64_histogram_stdlib(4, 1, 4)
        self.assertEqual(lay_ntt_4, lay_brute_4)

        # Verify exact polynomial binomial inversion layered -> full on (a=2, c=2, b=0..3)
        lay_by_b = {}
        full_ref = {}
        for b in range(0, 4):
            lb, fb = brute_layered_mod64_histogram(2, b, 2)
            lay_by_b[b] = lb
            full_ref[b] = fb
        inv_full = layered_to_full_mod64_histograms(lay_by_b, 2, 2)
        for b in range(0, 4):
            self.assertEqual(inv_full[b], full_ref[b], f"Binomial inversion mismatch at b={b}")

    def test_33_coupling_decimal_evaluation_exact_angles(self) -> None:
        lay, _ = brute_layered_mod64_histogram(2, 2, 2)
        c33 = eval_mod64_histogram_at_33_couplings(lay)
        self.assertEqual(len(c33), 33)
        self.assertEqual(int(c33[0]["exact_int"]), 256)
        # Verify theta = pi matches exact_layered_sum_pi_stdlib(2, 2, 2)
        self.assertEqual(int(c33[32]["exact_int"]), exact_layered_sum_pi_stdlib(2, 2, 2))
        self.assertIn("exact_gaussian_int", c33[16])

    def test_small_poset_enumeration_matches_oeis_and_full3(self) -> None:
        for n in (1, 2, 3, 4):
            st = enumerate_labelled_posets_small(n)
            self.assertEqual(st["all"]["count"], OEIS_LABELLED_POSETS[n])
            if n == 3:
                self.assertEqual(st["height_3_full"]["count"], 6)
                # Full 3-layer on n=3: 6 chains 0<1<2 (each has 2 links, 1 interval of size 1 => M = 3 - 2 + 9 = 10, even => Z(pi)=+6)
                z_pi_full3 = sum(cnt if (m % 2 == 0) else -cnt for m, cnt in st["height_3_full"]["M_hist"].items())
                self.assertEqual(z_pi_full3, 6)
            if n == 4:
                self.assertEqual(st["height_3_full"]["count"], 84)
                # Cross-check full3 on n=4 against binomial-inverted layered histograms!
                # Partitions of 4 with a,b,c>=1: (1,1,2)x12, (2,1,1)x12, (1,2,1)x12
                expected_hist = [0] * 64
                for a, b, c in ((1, 1, 2), (2, 1, 1), (1, 2, 1)):
                    mult = math.factorial(4) // (math.factorial(a) * math.factorial(b) * math.factorial(c))
                    _, fb = brute_layered_mod64_histogram(a, b, c)
                    for r in range(64):
                        expected_hist[r] += mult * fb[r]
                actual_hist = [0] * 64
                for m, cnt in st["height_3_full"]["M_hist"].items():
                    actual_hist[m % 64] += cnt
                self.assertEqual(actual_hist, expected_hist)

    def test_render_worker_scripts_compile_and_zero_pii(self) -> None:
        for mode in ("pilot", "k6_pi", "sweep_n20"):
            src = render_gpu4_colab_worker_script(mode=mode)
            compile(src, f"gpu4_{mode}.py", "exec")
            # Zero PII / zero hardcoded account balances
            self.assertNotIn("/home/", src)
            self.assertNotIn("@gmail", src)
            if mode == "pilot":
                self.assertIn('out["projected_k6_full_int8_s"]', src)

    def test_r6_v2_pilot_registration_quantitative_gate(self) -> None:
        self.assertEqual(GPU4_PILOT_REGISTRATION.validate(), [])
        self.assertEqual(GPU4_PILOT_REGISTRATION.metric_name, "projected_k6_full_int8_s")
        self.assertEqual(GPU4_PILOT_REGISTRATION.comparison_op, "<=")
        self.assertEqual(GPU4_PILOT_REGISTRATION.threshold, 7200.0)
        self.assertEqual(GPU4_PILOT_REGISTRATION.prereg_path, "docs/research/2026-12-30_gpu4_fp64_pilot_prereg.md")
        self.assertEqual(GPU4_PILOT_REGISTRATION.prereg_commit, "d99a7f3")
        passed_go, obs_go, _ = evaluate_pilot_quantitative_gate(
            GPU4_PILOT_REGISTRATION, {"projected_k6_full_int8_s": 120.5, "verdict": "GO"}
        )
        self.assertTrue(passed_go)
        self.assertEqual(obs_go, 120.5)
        passed_slow, _, _ = evaluate_pilot_quantitative_gate(
            GPU4_PILOT_REGISTRATION, {"projected_k6_full_int8_s": 7201.0, "verdict": "GO"}
        )
        self.assertFalse(passed_slow)
        passed_missing, _, _ = evaluate_pilot_quantitative_gate(
            GPU4_PILOT_REGISTRATION, {"verdict": "GO"}
        )
        self.assertFalse(passed_missing)


if __name__ == "__main__":
    unittest.main()
