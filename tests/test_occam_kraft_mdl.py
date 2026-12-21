"""Deterministic stdlib-only unit tests for Kraft-valid MDL & codebook entropy in `wave2/occam.py`."""
from __future__ import annotations

import itertools
import math
import unittest

from wave2.occam import (
    compute_clean_room_mdl,
    elias_gamma_bits,
    exact_discrete_codebook_entropy_bits,
    kraft_valid_codebook_code_bits,
    prefix_free_bdag_code_bits,
    verify_kraft_sum,
)


class TestOccamKraftMDL(unittest.TestCase):
    def test_elias_gamma_kraft_sum_strictly_bounded_by_one(self) -> None:
        lengths = [float(elias_gamma_bits(n)) for n in range(1, 256)]
        ok, ksum = verify_kraft_sum(lengths)
        self.assertTrue(ok)
        self.assertLess(ksum, 1.0)
        self.assertEqual(elias_gamma_bits(1), 1)
        self.assertEqual(elias_gamma_bits(2), 3)
        self.assertEqual(elias_gamma_bits(4), 5)
        with self.assertRaises(ValueError):
            elias_gamma_bits(0)
        with self.assertRaises(TypeError):
            elias_gamma_bits(True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            elias_gamma_bits(2.5)  # type: ignore[arg-type]

    def test_prefix_free_ast_enumeration_kraft_sum_le_one(self) -> None:
        vocab_size = 3
        lengths: list[float] = []
        for length in range(0, 6):
            for seq in itertools.product(range(vocab_size), repeat=length):
                lengths.append(prefix_free_bdag_code_bits(ast_tokens=seq, vocab_size=vocab_size))
        ok, ksum = verify_kraft_sum(lengths)
        self.assertTrue(ok)
        self.assertLess(ksum, 1.0)
        self.assertAlmostEqual(
            prefix_free_bdag_code_bits(ast_tokens=[], vocab_size=4),
            1.0,
            places=12,
        )

    def test_prefix_free_ast_rejects_missing_or_invalid_vocab_size(self) -> None:
        with self.assertRaises(ValueError):
            prefix_free_bdag_code_bits(ast_tokens=[0, 1], vocab_size=None)
        with self.assertRaises(ValueError):
            prefix_free_bdag_code_bits(ast_tokens=[0], vocab_size=1)
        with self.assertRaises(ValueError):
            prefix_free_bdag_code_bits(ast_tokens=[0, 3], vocab_size=3)
        with self.assertRaises(TypeError):
            prefix_free_bdag_code_bits(ast_tokens="01", vocab_size=4)  # type: ignore[arg-type]

    def test_prefix_free_bdag_bytes_kraft_sum_le_one(self) -> None:
        lengths: list[float] = [prefix_free_bdag_code_bits(bdag_bytes=b"")]
        for b in range(256):
            lengths.append(prefix_free_bdag_code_bits(bdag_bytes=bytes([b])))
        ok, ksum = verify_kraft_sum(lengths)
        self.assertTrue(ok)
        self.assertAlmostEqual(ksum, 0.5 + 0.125, places=12)

    def test_exact_discrete_codebook_entropy_and_kraft_typeclass_header(self) -> None:
        total_bits, hb, n = exact_discrete_codebook_entropy_bits([4, 4])
        self.assertEqual(n, 8)
        self.assertAlmostEqual(hb, 1.0, places=12)
        self.assertAlmostEqual(total_bits, 8.0, places=12)

        # Counterexample showing raw N*H_b(p_hat) without L^Psi violates Kraft on M=2, N=2 (sum = 2.5 > 1),
        # while kraft_valid_codebook_code_bits (N*H_b(p_hat) + L^Psi) strictly satisfies Kraft <= 1.
        raw_lengths: list[float] = []
        kraft_lengths: list[float] = []
        for seq in itertools.product((0, 1), repeat=2):
            counts = [seq.count(0), seq.count(1)]
            raw_b, _, _ = exact_discrete_codebook_entropy_bits(counts)
            k_b, _, hdr_b, _, _ = kraft_valid_codebook_code_bits(counts)
            self.assertGreater(hdr_b, 0.0)
            raw_lengths.append(raw_b)
            kraft_lengths.append(k_b)
        raw_ok, raw_ksum = verify_kraft_sum(raw_lengths)
        kraft_ok, kraft_ksum = verify_kraft_sum(kraft_lengths)
        self.assertFalse(raw_ok)
        self.assertAlmostEqual(raw_ksum, 2.5, places=12)
        self.assertTrue(kraft_ok)
        self.assertLess(kraft_ksum, 1.0)

    def test_jensen_log_marginal_counterexample_violates_kraft(self) -> None:
        ok, ksum = verify_kraft_sum([0.6, 0.6])
        self.assertFalse(ok)
        self.assertAlmostEqual(ksum, 2.0 ** 0.4, places=12)
        self.assertGreater(ksum, 1.0)

    def test_compute_clean_room_mdl_fixed_hypothesis_and_bayesian_logz_savi_eligible(self) -> None:
        bdag = b"\x01\x02\x03"
        res_fixed = compute_clean_room_mdl(
            max_log_likelihood=-10.0,
            n_free_params=0,
            n_observations=100,
            bdag_bytes=bdag,
            codebook_counts=[4, 4],
            require_kraft_valid=True,
            null_log_likelihood=-40.0,
        )
        self.assertEqual(res_fixed["trust_tier"], "class_c_empirical_unverified_by_kernel")
        self.assertTrue(res_fixed["kraft_valid"])
        self.assertTrue(res_fixed["savi_evalue_eligible"])
        self.assertEqual(res_fixed["grammar_encoding"], "prefix_free_bdag")
        self.assertAlmostEqual(
            res_fixed["grammar_bits"],
            prefix_free_bdag_code_bits(bdag_bytes=bdag),
            places=5,
        )
        k_bits, emp_bits, hdr_bits, _, _ = kraft_valid_codebook_code_bits([4, 4])
        self.assertAlmostEqual(res_fixed["codebook_entropy_bits"], emp_bits, places=5)
        self.assertAlmostEqual(res_fixed["codebook_typeclass_header_bits"], hdr_bits, places=5)
        self.assertAlmostEqual(res_fixed["codebook_total_bits"], k_bits, places=5)
        self.assertIsNotNone(res_fixed["savi_log2_evalue_bound"])

        res_bayes = compute_clean_room_mdl(
            max_log_likelihood=-10.0,
            n_free_params=2,
            n_observations=100,
            ast_tokens=[0, 1],
            ast_vocab_size=16,
            require_kraft_valid=True,
            null_log_likelihood=-40.0,
            log_marginal_evidence=-14.5,
        )
        self.assertTrue(res_bayes["kraft_valid"])
        self.assertTrue(res_bayes["savi_evalue_eligible"])
        self.assertIsNotNone(res_bayes["savi_log2_evalue_bound"])

    def test_compute_clean_room_mdl_quarantines_bic_k_gt_zero_and_unverified_bits(self) -> None:
        # k > 0 without Bayesian log_marginal_evidence uses asymptotic BIC -> NOT SAVI-eligible.
        res_bic = compute_clean_room_mdl(
            max_log_likelihood=-10.0,
            n_free_params=2,
            n_observations=100,
            bdag_bytes=b"\x01\x02",
            require_kraft_valid=True,
            null_log_likelihood=-40.0,
        )
        self.assertTrue(res_bic["kraft_valid"])
        self.assertFalse(res_bic["savi_evalue_eligible"])
        self.assertIsNone(res_bic["savi_log2_evalue_bound"])

        # Raw prefix_code_bits=0.0 is unverified and rejected under require_kraft_valid=True.
        unverified = compute_clean_room_mdl(
            max_log_likelihood=-10.0,
            n_free_params=0,
            n_observations=100,
            prefix_code_bits=0.0,
            require_kraft_valid=False,
            null_log_likelihood=-20.0,
        )
        self.assertFalse(unverified["kraft_valid"])
        self.assertFalse(unverified["savi_evalue_eligible"])
        self.assertIsNone(unverified["savi_log2_evalue_bound"])
        with self.assertRaises(ValueError):
            compute_clean_room_mdl(
                max_log_likelihood=-10.0,
                n_free_params=0,
                n_observations=100,
                prefix_code_bits=0.0,
                require_kraft_valid=True,
            )

    def test_compute_clean_room_mdl_legacy_fallback_and_input_validation(self) -> None:
        legacy = compute_clean_room_mdl(
            max_log_likelihood=-10.0,
            n_free_params=0,
            n_observations=50,
            operator_grammar_depth=4,
            null_log_likelihood=-20.0,
        )
        self.assertFalse(legacy["kraft_valid"])
        self.assertFalse(legacy["savi_evalue_eligible"])
        self.assertEqual(legacy["grammar_encoding"], "legacy_non_kraft_depth_fallback")
        self.assertIsNone(legacy["savi_log2_evalue_bound"])

        with self.assertRaises(ValueError):
            compute_clean_room_mdl(
                max_log_likelihood=-10.0,
                n_free_params=0,
                n_observations=50,
                operator_grammar_depth=4,
                require_kraft_valid=True,
            )
        with self.assertRaises(ValueError):
            compute_clean_room_mdl(
                max_log_likelihood=-10.0,
                n_free_params=0,
                n_observations=50,
                prefix_code_bits=3.0,
                bdag_bytes=b"\x01",
            )
        with self.assertRaises(ValueError):
            compute_clean_room_mdl(
                max_log_likelihood=float("nan"),
                n_free_params=0,
                n_observations=50,
                bdag_bytes=b"\x01",
            )
        with self.assertRaises(ValueError):
            compute_clean_room_mdl(
                max_log_likelihood=-10.0,
                n_free_params=0,
                n_observations=50,
                bdag_bytes=b"\x01",
                fisher_diag_eigenvalues=[float("nan")],
            )
        with self.assertRaises(ValueError):
            compute_clean_room_mdl(
                max_log_likelihood=-10.0,
                n_free_params=-1,
                n_observations=50,
                bdag_bytes=b"\x01",
            )
        with self.assertRaises(ValueError):
            compute_clean_room_mdl(
                max_log_likelihood=-10.0,
                n_free_params=0,
                n_observations=0,
                bdag_bytes=b"\x01",
            )


if __name__ == "__main__":
    unittest.main()
