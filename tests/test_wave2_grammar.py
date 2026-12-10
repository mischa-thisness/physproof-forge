"""Zero-dependency unit tests for wave2/grammar.py & wave2/emit_theory_cert.py."""
from __future__ import annotations

import unittest

from wave2.emit_theory_cert import default_mvw2_planted_controls, render_theory_cert_lean
from wave2.grammar import (
    WP25_MUON_RESIDUAL_1E12,
    check_anomalies,
    check_contract,
    check_positivity,
    refuted_outside_nsigma,
)


class TestWave2GrammarAndEmitter(unittest.TestCase):
    def test_all_four_planted_controls_exact_mirror(self) -> None:
        candidate, mutants = default_mvw2_planted_controls("Mvw2Pilot")
        # Control 1: SM Null passes
        self.assertTrue(check_contract(candidate))
        self.assertEqual(len(mutants), 3)

        # Control 2: Anomalous hypercharge rejected
        self.assertFalse(check_anomalies(mutants[0][1].fermions))
        self.assertFalse(check_contract(mutants[0][1]))

        # Control 3: Positivity sign-flip rejected
        self.assertFalse(check_positivity(mutants[1][1].positivity))
        self.assertFalse(check_contract(mutants[1][1]))

        # Control 4: Obsolete WP20 +249e-11 BSM shift refuted >3 sigma by active WP25
        self.assertFalse(check_contract(mutants[2][1]))
        self.assertTrue(refuted_outside_nsigma(2490, WP25_MUON_RESIDUAL_1E12, 3))

    def test_lean_emitter_enforces_pure_init_and_zero_forbidden_tactics(self) -> None:
        candidate, mutants = default_mvw2_planted_controls("Mvw2Pilot")
        lean_src = render_theory_cert_lean("Mvw2Pilot", candidate, mutants)
        self.assertIn("import PhysProof.Targets.TheoryCerts.Contract", lean_src)
        self.assertNotIn("import Mathlib", lean_src)
        self.assertNotIn("native_decide", lean_src)
        self.assertNotIn("sorry", lean_src)
        self.assertNotIn("grind", lean_src)
        self.assertIn("assert_pure_kernel cert_bundle_all_controls_pass", lean_src)
        # Single-line module header <= 100 chars
        doc_lines = [ln for ln in lean_src.splitlines() if ln.startswith("/-!")]
        self.assertEqual(len(doc_lines), 1)
        self.assertLessEqual(len(doc_lines[0]), 100)

    def test_su3_cubic_anomaly_and_higher_irrep_rejected(self) -> None:
        from wave2.grammar import SM_ONE_GEN_FERMIONS, WeylFermionSpec, su3_cubic_anomaly_sum

        self.assertEqual(su3_cubic_anomaly_sum(SM_ONE_GEN_FERMIONS), 0)
        # Lone chiral color triplet (3, 1, Y=0) breaks [SU(3)_C]^3 (+1 != 0)
        chiral_triplet = SM_ONE_GEN_FERMIONS + (WeylFermionSpec(su3_rep=3, su2_dim=1, y6=0),)
        self.assertEqual(su3_cubic_anomaly_sum(chiral_triplet), 1)
        self.assertFalse(check_anomalies(chiral_triplet))
        # Unsupported higher irreps (su2_dim=3 or su3_rep=6) fail closed rather than contributing 0
        weak_triplet = SM_ONE_GEN_FERMIONS + (WeylFermionSpec(su3_rep=1, su2_dim=3, y6=6),)
        self.assertFalse(check_anomalies(weak_triplet))


if __name__ == "__main__":
    unittest.main()
