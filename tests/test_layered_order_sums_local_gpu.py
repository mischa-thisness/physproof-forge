"""Unit tests and positive/negative guard controls for campaigns.layered_order_sums_local_gpu."""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import unittest

from campaigns.layered_order_sums import (
    CALIBRATION_K_PI,
    CRT_30BIT_PRIMES,
    CRT_30BIT_RECON_COUNT,
    EPISTEMIC_LABEL,
    NTT_20BIT_PRIMES,
    crt_reconstruct_and_verify,
    verify_mod64_histogram,
)
from campaigns.layered_order_sums_local_gpu import (
    BASE128_LIMB_MAX,
    BASE128_LIMB_MIN,
    LOCAL_PILOT_MAX_PROJECTED_K6_S,
    LOCAL_PROTOCOL_COMMIT,
    MAX_20BIT_NTT_PRIME,
    SCHEMA_LOCAL_GPU_RECEIPT,
    LocalGpuGuardError,
    build_ptx_layered_orders_source,
    decompose_centered_base128,
    recombine_centered_base128,
    validate_local_gpu_receipt,
    validate_local_pilot_gate,
)


def _valid_pilot_payload() -> dict:
    return {
        "calibration_k1_to_k5": {
            str(k): {"exact_Z_pi": str(CALIBRATION_K_PI[k])} for k in (1, 2, 3, 4, 5)
        },
        "crosscheck_k5_b1_vs_s8_exact": True,
        "crosscheck_k6_200_orbits_b1_vs_s8_exact": True,
        "ntt_k5_3limb_exact_match": True,
        "projected_k6_full_s": 427.44,
    }


def _valid_local_receipt() -> dict:
    return {
        "schema": SCHEMA_LOCAL_GPU_RECEIPT,
        "kernel_authority": 0,
        "epistemic_label": EPISTEMIC_LABEL,
        "cloud_cu_spent": 0.0,
        "check_primes_verified": True,
        "cross_engine_parity_verified": True,
        "protocol_commit": LOCAL_PROTOCOL_COMMIT,
        "verdict": "GO",
    }


class TestCenteredBase128ExactArithmetic(unittest.TestCase):
    def test_decompose_recombine_exact_across_all_ntt_primes(self) -> None:
        for p, _omega in NTT_20BIT_PRIMES:
            for val in (0, 1, 2, 63, 64, 127, 128, p // 2 - 1, p // 2, p // 2 + 1, p - 2, p - 1):
                x0, x1, x2 = decompose_centered_base128(val, p)
                self.assertGreaterEqual(x0, BASE128_LIMB_MIN)
                self.assertLessEqual(x0, BASE128_LIMB_MAX)
                self.assertGreaterEqual(x1, BASE128_LIMB_MIN)
                self.assertLessEqual(x1, BASE128_LIMB_MAX)
                self.assertGreaterEqual(x2, BASE128_LIMB_MIN)
                self.assertLessEqual(x2, BASE128_LIMB_MAX)
                rec = (x0 + 128 * x1 + 16384 * x2) % p
                self.assertEqual(rec, val % p)

    def test_three_limb_dot_product_matches_exact_modular_dot(self) -> None:
        rng = random.Random(20261231)
        for p, _omega in NTT_20BIT_PRIMES:
            a_vec = [rng.randrange(p) for _ in range(64)]
            b_vec = [rng.randrange(p) for _ in range(64)]
            expected = sum(a * b for a, b in zip(a_vec, b_vec)) % p

            a_limbs = [decompose_centered_base128(v, p) for v in a_vec]
            b_limbs = [decompose_centered_base128(v, p) for v in b_vec]

            s0 = sum(al[0] * bl[0] for al, bl in zip(a_limbs, b_limbs))
            s1 = sum(al[0] * bl[1] + al[1] * bl[0] for al, bl in zip(a_limbs, b_limbs))
            s2 = sum(
                al[0] * bl[2] + al[1] * bl[1] + al[2] * bl[0]
                for al, bl in zip(a_limbs, b_limbs)
            )
            s3 = sum(al[1] * bl[2] + al[2] * bl[1] for al, bl in zip(a_limbs, b_limbs))
            s4 = sum(al[2] * bl[2] for al, bl in zip(a_limbs, b_limbs))

            actual = recombine_centered_base128(s0, s1, s2, s3, s4, p)
            self.assertEqual(actual, expected)

    def test_decompose_rejects_out_of_range_prime(self) -> None:
        with self.assertRaisesRegex(LocalGpuGuardError, "2 < prime < 2\\^20"):
            decompose_centered_base128(17, MAX_20BIT_NTT_PRIME + 1)
        with self.assertRaisesRegex(LocalGpuGuardError, "2 < prime < 2\\^20"):
            decompose_centered_base128(17, 2)


class TestLocalPilotGateGuards(unittest.TestCase):
    def test_pilot_gate_positive_control(self) -> None:
        validate_local_pilot_gate(_valid_pilot_payload())

    def test_pilot_gate_rejects_calibration_mismatch(self) -> None:
        bad = _valid_pilot_payload()
        bad["calibration_k1_to_k5"]["5"]["exact_Z_pi"] = str(CALIBRATION_K_PI[5] + 1)
        with self.assertRaisesRegex(LocalGpuGuardError, "calibration mismatch at k=5"):
            validate_local_pilot_gate(bad)

    def test_pilot_gate_rejects_failed_k5_b1_vs_s8(self) -> None:
        bad = _valid_pilot_payload()
        bad["crosscheck_k5_b1_vs_s8_exact"] = False
        with self.assertRaisesRegex(LocalGpuGuardError, "b1-vs-s8 cross-check on \\(5,10,5\\)"):
            validate_local_pilot_gate(bad)

    def test_pilot_gate_rejects_failed_k6_200_orbits_b1_vs_s8(self) -> None:
        bad = _valid_pilot_payload()
        bad["crosscheck_k6_200_orbits_b1_vs_s8_exact"] = False
        with self.assertRaisesRegex(LocalGpuGuardError, "200-orbit"):
            validate_local_pilot_gate(bad)

    def test_pilot_gate_rejects_failed_ntt_k5(self) -> None:
        bad = _valid_pilot_payload()
        bad["ntt_k5_3limb_exact_match"] = False
        with self.assertRaisesRegex(LocalGpuGuardError, "3-limb NTT cross-check"):
            validate_local_pilot_gate(bad)

    def test_pilot_gate_rejects_nonfinite_projection(self) -> None:
        for bad_val in (float("nan"), float("inf"), True, "fast"):
            bad = _valid_pilot_payload()
            bad["projected_k6_full_s"] = bad_val
            with self.assertRaisesRegex(LocalGpuGuardError, "finite projected_k6_full_s"):
                validate_local_pilot_gate(bad)

    def test_pilot_gate_rejects_slow_or_nonpositive_projection(self) -> None:
        for bad_val in (0.0, -5.0, LOCAL_PILOT_MAX_PROJECTED_K6_S + 0.1):
            bad = _valid_pilot_payload()
            bad["projected_k6_full_s"] = bad_val
            with self.assertRaisesRegex(LocalGpuGuardError, "GO ceiling"):
                validate_local_pilot_gate(bad)


class TestLocalGpuReceiptGuards(unittest.TestCase):
    def test_local_receipt_positive_control(self) -> None:
        validate_local_gpu_receipt(_valid_local_receipt())

    def test_local_receipt_rejects_wrong_schema(self) -> None:
        bad = _valid_local_receipt()
        bad["schema"] = "physproof-wrong/v0"
        with self.assertRaisesRegex(LocalGpuGuardError, "Unexpected receipt schema"):
            validate_local_gpu_receipt(bad)

    def test_local_receipt_rejects_nonzero_kernel_authority(self) -> None:
        bad = _valid_local_receipt()
        bad["kernel_authority"] = 1
        with self.assertRaisesRegex(LocalGpuGuardError, "kernel_authority"):
            validate_local_gpu_receipt(bad)

    def test_local_receipt_rejects_wrong_epistemic_label(self) -> None:
        bad = _valid_local_receipt()
        bad["epistemic_label"] = "proved"
        with self.assertRaisesRegex(LocalGpuGuardError, "epistemic_label"):
            validate_local_gpu_receipt(bad)

    def test_local_receipt_rejects_nonzero_cloud_cu(self) -> None:
        bad = _valid_local_receipt()
        bad["cloud_cu_spent"] = 0.25
        with self.assertRaisesRegex(LocalGpuGuardError, "cloud_cu_spent == 0.0"):
            validate_local_gpu_receipt(bad)

    def test_local_receipt_rejects_unverified_check_primes(self) -> None:
        bad = _valid_local_receipt()
        bad["check_primes_verified"] = False
        with self.assertRaisesRegex(LocalGpuGuardError, "check_primes_verified"):
            validate_local_gpu_receipt(bad)

    def test_local_receipt_rejects_unverified_cross_engine(self) -> None:
        bad = _valid_local_receipt()
        bad["cross_engine_parity_verified"] = False
        with self.assertRaisesRegex(LocalGpuGuardError, "cross_engine_parity_verified"):
            validate_local_gpu_receipt(bad)

    def test_local_receipt_rejects_empty_protocol_commit(self) -> None:
        bad = _valid_local_receipt()
        bad["protocol_commit"] = "   "
        with self.assertRaisesRegex(LocalGpuGuardError, "protocol_commit"):
            validate_local_gpu_receipt(bad)

    def test_local_receipt_rejects_pii_leak(self) -> None:
        bad = _valid_local_receipt()
        bad["note"] = "leak " + "/" + "Users" + "/alice/secret.txt"
        with self.assertRaisesRegex(ValueError, "Zero-PII scrub FAILED"):
            validate_local_gpu_receipt(bad)


class TestPtxSourceSanity(unittest.TestCase):
    def test_ptx_source_contains_exact_integer_tensor_core_kernels_and_zero_pii(self) -> None:
        ptx = build_ptx_layered_orders_source()
        self.assertIn(".version 8.0", ptx)
        for entry in (
            ".visible .entry pi_b1_twolimb_fused(",
            ".visible .entry pi_s8_perprime_ref(",
            ".visible .entry prep_ntt_a_3limb(",
            ".visible .entry ntt_s8_3limb_fused(",
        ):
            self.assertIn(entry, ptx)
        self.assertIn("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc", ptx)
        self.assertIn("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32", ptx)
        # Strictly zero floating-point MMA instructions or PII
        self.assertNotIn(".f32", ptx)
        self.assertNotIn(".f64", ptx)
        self.assertNotIn("/" + "home/", ptx)
        self.assertNotIn("@" + "gmail", ptx)


class TestCommittedLocalGpuSummary(unittest.TestCase):
    def test_committed_k6_and_n20_summary_valid_and_crosschecked(self) -> None:
        docs_dir = Path(__file__).resolve().parent.parent / "docs" / "research"
        summary = json.loads(
            (docs_dir / "2026-12-31_gpu4_local_rtx5090_k6_and_n20_summary.json").read_text(encoding="utf-8")
        )
        cpu_summary = json.loads(
            (docs_dir / "2026-12-30_gpu4_layered_order_sums_cpu_summary.json").read_text(encoding="utf-8")
        )
        validate_local_gpu_receipt(summary)
        self.assertEqual(summary["cloud_cu_spent"], 0.0)
        self.assertEqual(summary["verdict"], "COMPLETED")
        self.assertEqual(summary["sweep_n20_remaining7_gpu"]["total_unique_triples"], 615)

        # Verify k=1..5 calibration exact match
        for k in (1, 2, 3, 4, 5):
            self.assertEqual(
                int(summary["diagonal_k1_to_k6_pi"][str(k)]["exact_Z_layered_pi"]),
                CALIBRATION_K_PI[k],
            )

        # Re-verify k=6 CRT reconstruction and 2 independent 30-bit check primes directly
        k6 = summary["diagonal_k1_to_k6_pi"]["6"]
        z6_re = crt_reconstruct_and_verify(
            k6["residues_30bit"],
            CRT_30BIT_PRIMES,
            num_recon_primes=CRT_30BIT_RECON_COUNT,
            signed=True,
            expected_abs_bound=1 << 144,
        )
        self.assertEqual(str(z6_re), k6["exact_Z_layered_pi"])
        self.assertEqual(z6_re, -23996650312442801767162718208)

        # Verify k=5 mod-64 histogram invariants and theta=pi match
        h5 = [int(x) for x in summary["diagonal_k1_to_k5_33_couplings"]["5"]["layered_mod64_hist"]]
        verify_mod64_histogram(h5, 5, 10, 5)
        self.assertEqual(
            sum(v if (r % 2 == 0) else -v for r, v in enumerate(h5)),
            CALIBRATION_K_PI[5],
        )

        # Cross-check exact parity against committed CPU summary (n=3..20 pi and n=3..18 all 33 couplings)
        for n in range(3, 21):
            sn = str(n)
            row = summary["multinomial_totals_n3_to_n20_33_couplings"][sn]
            cpu_pi = cpu_summary["multinomial_totals_n3_to_n20_pi"][sn]
            self.assertEqual(row["full_couplings"][32]["exact_int"], cpu_pi["full3_Z_pi"])
            self.assertEqual(row["layered_couplings"][32]["exact_int"], cpu_pi["layered_Z_pi"])
            self.assertEqual(row["full_total_orders"], cpu_pi["full3_count"])
            self.assertEqual(row["layered_total_orders"], cpu_pi["layered_weighted_count"])
            if n <= 18:
                cpu_33 = cpu_summary["multinomial_totals_n3_to_n18_33_couplings"][sn]
                for j in range(33):
                    self.assertEqual(row["full_couplings"][j]["abs"], cpu_33["full_couplings"][j]["abs"])
                    self.assertEqual(row["layered_couplings"][j]["abs"], cpu_33["layered_couplings"][j]["abs"])


if __name__ == "__main__":
    unittest.main()
