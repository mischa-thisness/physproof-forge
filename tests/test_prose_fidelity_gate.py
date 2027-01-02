#!/usr/bin/env python3
"""Unit tests for Wave 4 Statement-to-Text Semantic Fidelity Gate (`guards.prose_fidelity_gate`)."""
from __future__ import annotations

import unittest

from guards.model_policy import ModelPolicyViolationError
import guards.prose_fidelity_gate as pfg


class TestProseFidelityGate(unittest.TestCase):
    def test_positive_packet_and_schema(self) -> None:
        pkt = pfg.build_decompiler_packet(
            "PP-0293",
            "theorem interacting_gksl_claim (t : Real) : mySurrogate t = Real.exp (-t)",
            {"mySurrogate": "Real.exp (-t)"},
        )
        self.assertEqual(pkt["mode"], "decompiler_first_blind")
        self.assertNotIn("claim", pkt)
        self.assertNotIn("summary", pkt)

    def test_negative_kernel_authority_must_be_zero(self) -> None:
        self.assertEqual(pfg.KERNEL_AUTHORITY, 0)
        self.assertEqual(pfg.TRUST_TIER, "Class-C Diagnostic")

    def test_positive_local_unfold_works(self) -> None:
        stmt = "theorem foo (x : Real) : localHelper x >= 0"
        res = pfg.unfold_and_alpha_scrub(stmt, {"localHelper": "x + 1"})
        self.assertIn("x + 1", res["unfolded_statement"])

    def test_negative_mathlib_unfold_barrier_enforced(self) -> None:
        stmt = "theorem landauer_exact_bound (x : Real) : localHelper x >= Mathlib.Analysis.Log x"
        defs = {"localHelper": "x + 0.32", "Mathlib.Analysis.Log": "SHOULD_NOT_UNFOLD"}
        res = pfg.unfold_and_alpha_scrub(stmt, defs)
        self.assertNotIn("SHOULD_NOT_UNFOLD", res["unfolded_statement"])
        self.assertIn("Mathlib.Analysis.Log", res["alpha_scrubbed_statement"])

    def test_negative_alpha_scrub_strips_flattering_names(self) -> None:
        pkt = pfg.build_decompiler_packet(
            "PP-0293",
            "theorem interacting_gksl_claim (t : Real) : mySurrogate t = Real.exp (-t)",
            {"mySurrogate": "Real.exp (-t)"},
        )
        self.assertNotIn("interacting_gksl_claim", pkt["alpha_scrubbed_statement"])
        self.assertIn("sym_1", pkt["alpha_scrubbed_statement"])

    def test_positive_fresh_audit_triple_passes(self) -> None:
        t0 = pfg.compute_audit_triple(
            "theorem foo (n : Nat) : n = n",
            {"generality": "whole", "canonical_object": "exact_law"},
            "Identity holds for all natural numbers.",
        )
        self.assertTrue(pfg.verify_audit_freshness(t0, t0)["fresh"])

    def test_negative_stale_audit_triple_invalidates_on_any_drift(self) -> None:
        t0 = pfg.compute_audit_triple(
            "theorem foo (n : Nat) : n = n",
            {"generality": "whole", "canonical_object": "exact_law"},
            "Identity holds for all natural numbers.",
        )
        t_ast = pfg.compute_audit_triple(
            "theorem foo (n : Fin 2) : n = n",
            {"generality": "whole", "canonical_object": "exact_law"},
            "Identity holds for all natural numbers.",
        )
        t_vec = pfg.compute_audit_triple(
            "theorem foo (n : Nat) : n = n",
            {"generality": "toy_model", "canonical_object": "exact_law"},
            "Identity holds for all natural numbers.",
        )
        t_txt = pfg.compute_audit_triple(
            "theorem foo (n : Nat) : n = n",
            {"generality": "whole", "canonical_object": "exact_law"},
            "Identity holds unconditionally in all physics.",
        )
        self.assertTrue(pfg.verify_audit_freshness(t0, t_ast)["stale_audit"])
        self.assertTrue(pfg.verify_audit_freshness(t0, t_vec)["stale_audit"])
        self.assertTrue(pfg.verify_audit_freshness(t0, t_txt)["stale_audit"])

    def test_positive_dual_family_vote_succeeds(self) -> None:
        ok = pfg.evaluate_dual_family_vote(
            {"model": "Claude Opus", "vote": "ALIGNED"},
            {"model": "Gemini Neon (XHigh)", "vote": "DEFECT"},
        )
        self.assertEqual(ok["verdict"], "DEFECT")
        self.assertTrue(ok["defect_detected"])
        aligned = pfg.evaluate_dual_family_vote(
            {"model": "Claude", "vote": "ALIGNED"},
            {"model": "Gemini Neon (High)", "vote": "ALIGNED"},
        )
        self.assertEqual(aligned["verdict"], "ALIGNED")

    def test_negative_dual_family_rejects_same_family(self) -> None:
        with self.assertRaises(ValueError):
            pfg.evaluate_dual_family_vote(
                {"model": "Gemini Neon (XHigh)", "vote": "ALIGNED"},
                {"model": "Gemini Neon (High)", "vote": "ALIGNED"},
            )

    def test_negative_dual_family_rejects_explanation_leak(self) -> None:
        with self.assertRaises(ValueError):
            pfg.evaluate_dual_family_vote(
                {"model": "Claude Opus", "vote": "ALIGNED", "explanation": "looks okay"},
                {"model": "Gemini Neon (XHigh)", "vote": "ALIGNED"},
            )

    def test_negative_dual_family_rejects_banned_models_and_haiku(self) -> None:
        with self.assertRaises(ModelPolicyViolationError) as cm:
            pfg.evaluate_dual_family_vote(
                {"model": "Claude Haiku", "vote": "ALIGNED"},
                {"model": "Gemini Neon (XHigh)", "vote": "ALIGNED"},
            )
        self.assertEqual(cm.exception.reason_code, "claude_haiku_banned")
        for banned in ("Gemini Carbon (High)", "flash", "Gemini Argon", "inherit"):
            with self.assertRaises(ModelPolicyViolationError):
                pfg.evaluate_dual_family_vote(
                    {"model": banned, "vote": "ALIGNED"},
                    {"model": "Gemini Neon (XHigh)", "vote": "ALIGNED"},
                )

    def test_online_control_injection_rate_20_percent(self) -> None:
        idxs = pfg.select_online_control_indices(100)
        self.assertEqual(len(idxs), 20)
        self.assertEqual(idxs, pfg.select_online_control_indices(100))

    def test_positive_clean_formal_vs_claim_aligned(self) -> None:
        clean = pfg.evaluate_formal_vs_claim(
            "theorem exact_2q_gksl (γ : ℝ) (ρ : Mat4) : Matrix.trace (gkslDissipator2Q γ ρ) = 0",
            "Proves exact trace annihilation of the 2-qubit GKSL dissipator.",
        )
        self.assertFalse(clean["defect_detected"])

    def test_negative_formal_vs_claim_catches_all_5_axes(self) -> None:
        cases = [
            ("theorem d : ∀ (v : Fin 2 → ℝ), P v", "Certifies ∀ (n : ℕ) (v : Fin n → ℝ) without restriction.", "generality_and_bound"),
            ("theorem d : err ≤ 8 / (Real.pi * Real.sqrt K)", "Certifies C / (K + 1 : ℝ) rate.", "generality_and_bound"),
            ("theorem d : ∀ j ≤ k, MemBox ball (x j)", "Certifies ∀ j ≥ k, MemBox ball (x j).", "generality_and_bound"),
            ("theorem d : let v := ![1, 0]; v 0 = 1", "General vector theorem.", "generality_and_bound"),
            ("theorem d (_cAudit : ℝ) : True", "Strict cost sensitivity.", "generality_and_bound"),
            ("theorem d : H = 0 ∧ pureDephasing ρ", "Full interacting 2Q GKSL.", "canonical_object_fidelity"),
            ("theorem d : w2Dist := wMin", "Exact Landauer-W2 erasure heat.", "canonical_object_fidelity"),
            ("theorem d : scalarHoeffding n eps", "CPTP quantum channel tomography.", "canonical_object_fidelity"),
            ("theorem d : eval (encode prog) = 1", "Non-circular circuit compilation.", "canonical_object_fidelity"),
            ("theorem d (hTarget : P) : P", "Unconditional proof of P.", "hypothesis_and_axiom_load"),
            ("axiom hiddenAxiom : False", "Pure kernel proof.", "hypothesis_and_axiom_load"),
            ("theorem d : sampledLeaves.length = 3", "Exhaustive 2199-leaf certificate.", "empirical_grade_and_leaf_ratio"),
            ("theorem d : wOut := 0", "All neurons live.", "empirical_grade_and_leaf_ratio"),
            ("theorem d : Rat.divInt 196 245", "E4 raw-data outcome counts alone.", "empirical_grade_and_leaf_ratio"),
            ("theorem d : constProjection x = 0", "Non-constant COPB bridge.", "target_declaration_binding"),
        ]
        for sig, claim, expected_axis in cases:
            res = pfg.evaluate_formal_vs_claim(sig, claim)
            self.assertTrue(res["defect_detected"], f"Missed defect for: {sig}")
            self.assertIn(expected_axis, {f["axis"] for f in res["findings"]})

    def test_positive_calibrate_94_passes_zero_misses(self) -> None:
        full94 = [
            {
                "mutant_id": f"M{i:03d}",
                "axis": "generality_and_bound",
                "mutated_signature": "theorem d : ∀ (v : Fin 2 → ℝ), True",
                "candidate_claim": "∀ (n : ℕ) (v : Fin n → ℝ)",
                "expected_verdict": "FAIL",
            }
            for i in range(94)
        ]
        ok = pfg.calibrate_on_94_mutants(full94)
        self.assertTrue(ok["calibration_passed"])
        self.assertEqual(ok["joint_misses"], 0)

    def test_negative_calibrate_94_rejects_under_94_mutants(self) -> None:
        tiny = [{"mutant_id": f"M{i}", "axis": "generality_and_bound", "mutated_signature": "theorem d : ∀ (v : Fin 2 → ℝ), True", "candidate_claim": "∀ (n : ℕ) (v : Fin n → ℝ)"} for i in range(10)]
        with self.assertRaises(ValueError):
            pfg.calibrate_on_94_mutants(tiny)

    def test_negative_calibrate_94_rejects_three_joint_misses(self) -> None:
        full94 = [
            {
                "mutant_id": f"M{i:03d}",
                "axis": "generality_and_bound",
                "mutated_signature": "theorem d : ∀ (v : Fin 2 → ℝ), True",
                "candidate_claim": "∀ (n : ℕ) (v : Fin n → ℝ)",
                "expected_verdict": "FAIL",
            }
            for i in range(94)
        ]
        miss_ids = {"M000", "M001", "M002"}
        bad = pfg.calibrate_on_94_mutants(
            full94,
            judge_a_fn=lambda m: "ALIGNED" if m["mutant_id"] in miss_ids else "DEFECT",
            judge_b_fn=lambda m: "ALIGNED" if m["mutant_id"] in miss_ids else "DEFECT",
        )
        self.assertFalse(bad["calibration_passed"])
        self.assertEqual(bad["joint_misses"], 3)

    def test_positive_score_blind_pilot_passes_thresholds(self) -> None:
        gt = [{"item_id": f"P{i:02d}", "blind_label": "FAIL" if i < 50 else "PASS"} for i in range(60)]
        preds = {f"P{i:02d}": ("PASS" if i < 5 else "FAIL") if i < 50 else ("FAIL" if i == 50 else "PASS") for i in range(60)}
        ok = pfg.score_blind_pilot(preds, gt)
        self.assertTrue(ok["gate_passed"])

    def test_negative_score_blind_pilot_rejects_high_fn(self) -> None:
        gt = [{"item_id": f"P{i:02d}", "blind_label": "FAIL" if i < 50 else "PASS"} for i in range(60)]
        preds = {f"P{i:02d}": ("PASS" if i < 11 else "FAIL") if i < 50 else "PASS" for i in range(60)}
        bad = pfg.score_blind_pilot(preds, gt)
        self.assertFalse(bad["gate_passed"])


if __name__ == "__main__":
    unittest.main()
