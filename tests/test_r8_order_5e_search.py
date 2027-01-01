"""Unit tests for ORDER-5e 4-event 2D poset flatness search & exact SOS verifier.

Pure Python >= 3.10 standard library only (zero numpy/scipy/torch dependency).
"""
from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import unittest

from campaigns import r8_order_5e_search as mod
from guards.pple_receipt import find_pii_or_local_paths


class TestR8Order5eSearch(unittest.TestCase):
    def test_epistemic_metadata(self) -> None:
        self.assertEqual(mod.KERNEL_AUTHORITY, 0)
        self.assertEqual(mod.EPISTEMIC_LABEL, "computed_not_proved")
        self.assertEqual(mod.EPISTEMIC_BANNER, "computed, not proved")

    def test_poset_catalog_16_classes_and_w_star(self) -> None:
        cat = mod.build_poset_catalog()
        self.assertEqual(cat["num_perms"], 24)
        self.assertEqual(cat["num_classes"], 16)
        self.assertEqual(sum(c["size"] for c in cat["classes"]), 24)
        # w_star = +2 on 7 parity-uniform classes (8 perms), -1 on 9 classes (16 perms)
        pos_classes = [c for c in cat["classes"] if c["w_star"] == 2]
        neg_classes = [c for c in cat["classes"] if c["w_star"] == -1]
        self.assertEqual(len(pos_classes), 7)
        self.assertEqual(len(neg_classes), 9)
        self.assertEqual(sum(c["size"] for c in pos_classes), 8)
        self.assertEqual(sum(c["size"] for c in neg_classes), 16)
        # Bergsma-Dassios separated pairing splits exactly class 1 ({3421, 4231, 4312})
        splits = [c for c in cat["classes"] if c["bd_tau_star_splits_class"]]
        self.assertEqual(len(splits), 1)
        self.assertEqual(sorted(splits[0]["patterns"]), ["3421", "4231", "4312"])

    def test_symbolic_nullspace_dimensions(self) -> None:
        cat = mod.build_poset_catalog()
        sym = mod.exact_symbolic_nullspace_analysis(cat["cls_of_perm"])
        self.assertEqual(sym["grad_nullspace_dim"], 9)
        self.assertEqual(sym["zero_m_aa_subspace_dim"], 3)
        # Leading G^2 weight M_SS(x,y) for Tr(T_Z^4) - 1/9 is constant 64/3? Check constant (x,y coeffs = 0)!
        poly = sym["leading_m_ss_poly_coeffs_xy"]["Tr(T_Z^4)-1/9"]
        self.assertGreater(Fraction(poly[0][0]), 0)
        self.assertEqual(Fraction(poly[1][0]), 0)
        self.assertEqual(Fraction(poly[0][1]), 0)
        self.assertEqual(Fraction(poly[1][1]), 0)
        # Leading M_SS for tau^2 and K4 vanish identically
        for key in ("tau^2", "K4"):
            for row in sym["leading_m_ss_poly_coeffs_xy"][key]:
                for entry in row:
                    self.assertEqual(Fraction(entry), 0)

    def test_bernoulli_lemmas_exact(self) -> None:
        res = mod.verify_bernoulli_lemmas_exact(num_triples=60)
        self.assertGreaterEqual(res["lemma_1abd_exact_triples_passed"], 50)
        self.assertGreaterEqual(res["lemma_1c_exact_pairs_passed"], 90)

    def test_exact_rational_sos_identity_checkerboards(self) -> None:
        m3 = [
            [Fraction(1, 18), Fraction(2, 18), Fraction(3, 18)],
            [Fraction(4, 18), Fraction(1, 18), Fraction(1, 18)],
            [Fraction(1, 18), Fraction(3, 18), Fraction(2, 18)],
        ]
        r3 = mod.verify_exact_sos_identity_rational(m3, "test_3x3")
        self.assertEqual(r3["exact_diff"], "0")
        self.assertEqual(r3["lhs_exact"], "161/8748")
        self.assertTrue(r3["I_mean_equals_3tau_minus_2rho_div_12"])

        m4 = [
            [Fraction(7, 40), Fraction(2, 40), Fraction(1, 40), Fraction(0, 40)],
            [Fraction(1, 40), Fraction(0, 40), Fraction(6, 40), Fraction(3, 40)],
            [Fraction(2, 40), Fraction(5, 40), Fraction(0, 40), Fraction(3, 40)],
            [Fraction(0, 40), Fraction(3, 40), Fraction(3, 40), Fraction(4, 40)],
        ]
        r4 = mod.verify_exact_sos_identity_rational(m4, "test_4x4")
        self.assertEqual(r4["exact_diff"], "0")
        self.assertEqual(r4["lhs_exact"], "8729/480000")
        self.assertTrue(r4["I_dxdy_ne_I_dmu"])
        self.assertTrue(r4["completed_square_cross_term_nonneg"])

    def test_exact_uniform_gives_zero(self) -> None:
        m2_unif = [[Fraction(1, 4), Fraction(1, 4)], [Fraction(1, 4), Fraction(1, 4)]]
        r = mod.verify_exact_sos_identity_rational(m2_unif, "unif_2x2")
        self.assertEqual(r["lhs_exact"], "0")
        self.assertEqual(r["exact_diff"], "0")

    def test_exact_only_receipt_schema_and_zero_pii(self) -> None:
        receipt = mod.build_receipt(run_numerical=False, use_gpu=False)
        self.assertEqual(receipt["schema"], mod.SCHEMA_ORDER5E_RECEIPT)
        self.assertEqual(receipt["epistemic_label"], "computed_not_proved")
        self.assertEqual(receipt["kernel_authority"], 0)
        self.assertEqual(receipt["verdict"], "POSITIVE_CANDIDATE_WITH_ELEMENTARY_SOS_PROOF_READY_FOR_LEAN")
        self.assertIsNone(receipt["numerical_suite"])
        self.assertEqual(find_pii_or_local_paths(json.dumps(receipt)), [])

    def test_committed_raw_receipt_if_present(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        receipt_path = repo_root / "campaigns" / "receipts" / "r8_order_5e_raw.json"
        if not receipt_path.exists():
            return
        raw = receipt_path.read_text(encoding="utf-8")
        self.assertEqual(find_pii_or_local_paths(raw), [])
        data = json.loads(raw)
        self.assertEqual(data["epistemic_label"], "computed_not_proved")
        self.assertEqual(data["kernel_authority"], 0)
        self.assertEqual(data["exact_rational_suite"]["analytical_extremes_M_and_W"]["exact_diff"], "0")
        if data["numerical_suite"] is not None:
            adv = data["numerical_suite"]["adversarial_sinkhorn_attacks"]
            self.assertFalse(adv["target_Tr4_minus_1_9"]["refuted_negative"])
            self.assertGreater(adv["target_Tr4_minus_1_9"]["min_value"], 0.0)


if __name__ == "__main__":
    unittest.main()
