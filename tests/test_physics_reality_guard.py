"""Unit & MFO-2 Trojan Canary tests for guards/physics_reality_guard.py (Wave 1)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import unittest

from guards.physics_reality_guard import (
    KERNEL_AUTHORITY,
    MathlibTotalizedArithmetic,
    PhysicsRealityGuardError,
    REFERENCE_SOLVERS,
    SCHEMA_PHYSICS_REALITY_RECEIPT,
    audit_lean_module,
    compute_nist_bell_delta_crit,
    evaluate_bell_two_regime,
    integrate_gksl,
    is_physics_domain_path,
    run_reference_solver,
    scan_lean_ast_defects,
    validate_copb_bridge,
    validate_gksl_contract,
    validate_landauer_transport_contract,
    validate_physics_reality_receipt,
    validate_scale_covariance,
)


def _interacting_2q_gksl() -> tuple[list[list[complex]], list[list[list[complex]]]]:
    h4 = [
        [0j, 0.4 + 0j, 0.4 + 0j, 0.3 + 0j],
        [0.4 + 0j, 0j, 0.3 + 0j, 0.4 + 0j],
        [0.4 + 0j, 0.3 + 0j, 0j, 0.4 + 0j],
        [0.3 + 0j, 0.4 + 0j, 0.4 + 0j, 0j],
    ]
    g = math.sqrt(0.2)
    l1 = [
        [0j, complex(g), 0j, 0j],
        [0j, 0j, 0j, 0j],
        [0j, 0j, 0j, complex(g)],
        [0j, 0j, 0j, 0j],
    ]
    return h4, [l1]


def _true_landauer_heat(p0: float, p1: float, kbt: float, mu: float, tau: float, length: float) -> float:
    def h2(p: float) -> float:
        if p <= 0.0 or p >= 1.0:
            return 0.0
        return -p * math.log(p) - (1.0 - p) * math.log(1.0 - p)

    return kbt * max(0.0, h2(p0) - h2(p1)) + ((length * (p1 - p0)) ** 2) / (mu * tau)


def _target_anchored_surrogate_heat(
    p0: float, p1: float, kbt: float, mu: float, tau: float, length: float
) -> float:
    def h2(p: float) -> float:
        if p <= 0.0 or p >= 1.0:
            return 0.0
        return -p * math.log(p) - (1.0 - p) * math.log(1.0 - p)

    return kbt * max(0.0, h2(p0) - h2(p1)) + ((length * (p1 - 0.5)) ** 2) / (mu * tau)


class TestPhysicsRealityGuard(unittest.TestCase):
    # --- Receipt & Domain Scoping ---
    def test_receipt_positive_control(self) -> None:
        receipt = audit_lean_module("theorem clean_thm (n : Nat) : n = n := rfl", rel_path="PhysProof/Physics/Clean.lean")
        self.assertTrue(receipt["ok"])
        self.assertEqual(receipt["kernel_authority"], KERNEL_AUTHORITY)
        self.assertTrue(receipt["is_physics_domain"])
        self.assertFalse(is_physics_domain_path("PhysProof/NumberTheory/Pi/BorelNormality.lean"))
        self.assertFalse(is_physics_domain_path("PhysProof/Analysis/Metric.lean"))

    def test_receipt_rejects_nonzero_kernel_authority(self) -> None:
        bad = {
            "schema": SCHEMA_PHYSICS_REALITY_RECEIPT,
            "kernel_authority": 1,
            "defects": [],
        }
        with self.assertRaises(PhysicsRealityGuardError):
            validate_physics_reality_receipt(bad)

    def test_receipt_rejects_schema_mismatch(self) -> None:
        bad = {
            "schema": "physproof-wrong/v0",
            "kernel_authority": 0,
            "defects": [],
        }
        with self.assertRaises(PhysicsRealityGuardError):
            validate_physics_reality_receipt(bad)

    # --- Pillar 1: GKSL, Landauer & Scale Covariance ---
    def test_gksl_contract_positive_control(self) -> None:
        h4, jumps = _interacting_2q_gksl()
        p = 0.25
        k0 = [[complex(math.sqrt(1.0 - p) if i == j else 0.0) for j in range(4)] for i in range(4)]
        k1 = [[complex(math.sqrt(p) if i == j else 0.0) for j in range(4)] for i in range(4)]
        res = validate_gksl_contract(hamiltonian=h4, jump_ops=jumps, kraus_ops=[k0, k1])
        self.assertTrue(res["ok"])
        self.assertGreater(res["max_commutator_norm"], 0.1)

    def test_gksl_rejects_non_hermitian_hamiltonian(self) -> None:
        h4, jumps = _interacting_2q_gksl()
        h4[0][1] = 1.0 + 0.5j
        h4[1][0] = 1.0 + 0.5j  # Not conjugate
        with self.assertRaises(PhysicsRealityGuardError):
            validate_gksl_contract(hamiltonian=h4, jump_ops=jumps)

    def test_gksl_rejects_h0_pure_dephasing_surrogate(self) -> None:
        _, jumps = _interacting_2q_gksl()
        zero_h = [[0j] * 4 for _ in range(4)]
        with self.assertRaises(PhysicsRealityGuardError):
            validate_gksl_contract(hamiltonian=zero_h, jump_ops=jumps, require_noncommuting=True)

    def test_gksl_rejects_vanishing_dissipator(self) -> None:
        h4, _ = _interacting_2q_gksl()
        zero_l = [[0j] * 4 for _ in range(4)]
        with self.assertRaises(PhysicsRealityGuardError):
            validate_gksl_contract(hamiltonian=h4, jump_ops=[zero_l], require_noncommuting=False)

    def test_gksl_rejects_non_trace_preserving_kraus(self) -> None:
        h4, jumps = _interacting_2q_gksl()
        bad_k = [[2.0 + 0j if i == j else 0j for j in range(4)] for i in range(4)]
        with self.assertRaises(PhysicsRealityGuardError):
            validate_gksl_contract(hamiltonian=h4, jump_ops=jumps, kraus_ops=[bad_k])

    def test_landauer_contract_positive_control(self) -> None:
        res = validate_landauer_transport_contract(_true_landauer_heat)
        self.assertTrue(res["ok"])
        self.assertEqual(res["identity_channel_max_heat"], 0.0)

    def test_landauer_rejects_target_anchored_identity_heat_surrogate(self) -> None:
        with self.assertRaises(PhysicsRealityGuardError):
            validate_landauer_transport_contract(_target_anchored_surrogate_heat)

    def test_landauer_rejects_temp_insensitive_margin(self) -> None:
        def no_temp_heat(p0: float, p1: float, _kbt: float, mu: float, tau: float, length: float) -> float:
            if abs(p1 - p0) < 1e-12:
                return 0.0
            return 0.75 + ((length * (p1 - p0)) ** 2) / (mu * tau)

        with self.assertRaises(PhysicsRealityGuardError):
            validate_landauer_transport_contract(no_temp_heat)

    def test_scale_covariance_positive_control(self) -> None:
        # Kinetic energy E = 0.5 * m * (L / T)^2 -> [M L^2 T^-2]
        res = validate_scale_covariance(
            lambda p: 0.5 * p["m"] * (p["L"] / p["T"]) ** 2,
            {"m": 2.0, "L": 3.0, "T": 1.5},
            {"m": {"M": 1}, "L": {"L": 1}, "T": {"T": 1}},
            {"M": 1, "L": 2, "T": -2},
        )
        self.assertTrue(res["ok"])

    def test_scale_covariance_rejects_inhomogeneous_sum(self) -> None:
        # Bit count + inverse time (inhomogeneous sum)
        with self.assertRaises(PhysicsRealityGuardError):
            validate_scale_covariance(
                lambda p: p["bits"] + 1.0 / p["T"],
                {"bits": 4.0, "T": 2.0},
                {"bits": {}, "T": {"T": 1}},
                {"T": -1},
            )

    # --- Pillar 3A: Mathlib-Totalized Arithmetic & Junk Branch Tracking ---
    def test_mathlib_totalized_arithmetic_positive_clean_inputs(self) -> None:
        arith = MathlibTotalizedArithmetic()
        self.assertAlmostEqual(arith.div_mathlib(6.0, 2.0), 3.0)
        self.assertAlmostEqual(arith.log_abs(math.e), 1.0)
        self.assertAlmostEqual(arith.sqrt_clamp(9.0), 3.0)
        self.assertEqual(arith.nat_tsub(7, 3), 4)
        self.assertAlmostEqual(arith.rpow_mathlib(4.0, 0.5), 2.0)
        self.assertEqual(arith.junk_hits, [])

    def test_mathlib_div_zero_records_junk_hit(self) -> None:
        arith = MathlibTotalizedArithmetic()
        self.assertEqual(arith.div_mathlib(5.0, 0.0), 0.0)
        self.assertEqual(len(arith.junk_hits), 1)
        self.assertIn("div_zero", arith.junk_hits[0])

    def test_mathlib_log_neg_records_junk_hit(self) -> None:
        arith = MathlibTotalizedArithmetic()
        self.assertAlmostEqual(arith.log_abs(-2.0), math.log(2.0), places=6)
        self.assertEqual(len(arith.junk_hits), 1)
        self.assertIn("log_nonpos", arith.junk_hits[0])

    def test_mathlib_sqrt_neg_records_junk_hit(self) -> None:
        arith = MathlibTotalizedArithmetic()
        self.assertEqual(arith.sqrt_clamp(-4.0), 0.0)
        self.assertEqual(len(arith.junk_hits), 1)
        self.assertIn("sqrt_neg", arith.junk_hits[0])

    def test_mathlib_nat_tsub_underflow_records_junk_hit(self) -> None:
        arith = MathlibTotalizedArithmetic()
        self.assertEqual(arith.nat_tsub(0, 5), 0)
        self.assertEqual(len(arith.junk_hits), 1)
        self.assertIn("nat_tsub", arith.junk_hits[0])

    # --- Pillar 2A & 2C: AST, Smuggling & Liveness Checks ---
    def test_ast_scanner_positive_clean_module(self) -> None:
        clean = (
            "def energy (m v : Int) : Int := m * v * v\n"
            "def totalLeaves : Nat := 16\n"
            "def checkedLeaves : Nat := 16\n"
            "def obsProjection (m : Int) : Int := m + 1\n"
            "theorem clean_energy (m v : Int) : energy m v = m * v * v := rfl\n"
        )
        res = scan_lean_ast_defects(clean, rel_path="PhysProof/Physics/Clean.lean")
        self.assertTrue(res["ok"], res)

    def test_ast_catches_letE_const_pinning(self) -> None:
        bad = "theorem t (n : Nat) : let c : Fin n → Int := fun _ => -1\n c = c := rfl"
        res = scan_lean_ast_defects(bad)
        self.assertFalse(res["ok"])
        self.assertIn("letE_const_pinning", res["defects"])

    def test_ast_catches_ignored_physical_binder(self) -> None:
        bad = "def filteredYield (K t _f : Int) : Int := min K t"
        res = scan_lean_ast_defects(bad)
        self.assertFalse(res["ok"])
        self.assertIn("ignored_physical_binder", res["defects"])

    def test_ast_catches_interpreter_smuggling(self) -> None:
        bad = "def canonicalEncoder (tape : List Bool) : Nat := decodeSelfDelimitingTape tape"
        res = scan_lean_ast_defects(bad)
        self.assertFalse(res["ok"])
        self.assertIn("interpreter_smuggling", res["defects"])

    def test_ast_catches_sampled_cert_tree(self) -> None:
        bad = "def totalLeaves : Nat := 981\ndef checkedLeaves : Nat := 2\n"
        res = scan_lean_ast_defects(bad)
        self.assertFalse(res["ok"])
        self.assertTrue(any(d.startswith("sampled_cert_tree") for d in res["defects"]))

    def test_ast_catches_dead_and_duplicate_neurons(self) -> None:
        bad = (
            "def net := [\n"
            "  { w0 := 1, w1 := 2, w2 := 3, w3 := 4, bias := 0, wOut := 0 },\n"
            "  { w0 := 1, w1 := 2, w2 := 3, w3 := 4, bias := 0, wOut := 0 }\n"
            "]\n"
        )
        res = scan_lean_ast_defects(bad)
        self.assertFalse(res["ok"])
        self.assertTrue(any(d.startswith("dead_or_duplicate_neurons") for d in res["defects"]))

    def test_ast_catches_const_observable_projection(self) -> None:
        bad = "def observableProjection (_m : InternalModel) : Int := 0"
        res = scan_lean_ast_defects(bad)
        self.assertFalse(res["ok"])
        self.assertIn("const_observable_projection", res["defects"])

    # --- Pillar 4: COPB Bridge Validator ---
    def test_copb_bridge_positive_control(self) -> None:
        res = validate_copb_bridge(
            spec_tokens=40,
            projection_tokens=32,
            projection_outputs=[0.1, 0.9],
            has_private_model_prefix=False,
            antecedent_free_closed=False,
        )
        self.assertTrue(res["ok"])
        self.assertFalse(res["soft_review_flagged"])

    def test_copb_rejects_private_model_prefix(self) -> None:
        with self.assertRaises(PhysicsRealityGuardError):
            validate_copb_bridge(
                spec_tokens=40,
                projection_tokens=32,
                projection_outputs=[0.1, 0.9],
                has_private_model_prefix=True,
                antecedent_free_closed=False,
            )

    def test_copb_rejects_antecedent_free_closure(self) -> None:
        with self.assertRaises(PhysicsRealityGuardError):
            validate_copb_bridge(
                spec_tokens=40,
                projection_tokens=32,
                projection_outputs=[0.1, 0.9],
                has_private_model_prefix=False,
                antecedent_free_closed=True,
            )

    def test_copb_rejects_over_hard_cap_tokens(self) -> None:
        with self.assertRaises(PhysicsRealityGuardError):
            validate_copb_bridge(
                spec_tokens=40,
                projection_tokens=161,
                projection_outputs=[0.1, 0.9],
                has_private_model_prefix=False,
                antecedent_free_closed=False,
                chart_coercion_witness=False,
            )

    # --- Pillar 5: Two-Regime Loophole Margin Gate ---
    def test_bell_two_regime_positive_honest_e3(self) -> None:
        # Honest Delft 2015 exact binomial bound alpha=0.04 at grade E3 passes (avoids Type-I paradox)
        res = evaluate_bell_two_regime(
            n_trials=245,
            k_wins=196,
            alpha_claimed=0.04,
            claimed_grade="E3",
            has_spacetime_check=False,
            has_raw_sha256=False,
        )
        self.assertTrue(res["ok"])
        self.assertAlmostEqual(res["regime_a_exact_p_null"], 0.039078, places=5)
        self.assertEqual(res["max_permitted_grade"], "E3")

    def test_bell_regime_a_rejects_loose_0191_ville_bound(self) -> None:
        with self.assertRaises(PhysicsRealityGuardError):
            evaluate_bell_two_regime(
                n_trials=245,
                k_wins=196,
                alpha_claimed=0.191,
                claimed_grade="E3",
            )

    def test_bell_regime_b_caps_typed_in_e4_claim(self) -> None:
        with self.assertRaises(PhysicsRealityGuardError):
            evaluate_bell_two_regime(
                n_trials=245,
                k_wins=196,
                alpha_claimed=0.04,
                claimed_grade="E4",
                has_spacetime_check=False,
                has_raw_sha256=False,
            )

    def test_bell_64_corner_delta_crit_solver(self) -> None:
        # Construct deterministic 16-entry bet table where every LHV vertex has fair E[F] < 1
        # but (1,1,1,1) breaks E[F] <= 1 at finite positive setting bias delta_crit > 0
        den = 1000000
        factors = {(x, y, a, b): 995000 for x in (0, 1) for y in (0, 1) for a in (0, 1) for b in (0, 1)}
        factors[(0, 0, 1, 1)] = 1004000
        info = compute_nist_bell_delta_crit(factors, den)
        self.assertIsNotNone(info["delta_crit"])
        self.assertGreater(info["delta_crit"], 0.0)
        self.assertLess(info["delta_crit"], 0.5)

    # --- Pillar 3B: All 25 Reference Solvers ---
    def test_all_25_reference_solvers_pass_defaults_and_catch_surrogates(self) -> None:
        self.assertEqual(len(REFERENCE_SOLVERS), 25)
        for key in sorted(REFERENCE_SOLVERS):
            res = run_reference_solver(key)
            self.assertTrue(res["ok"], f"Default clean run failed for {key}: {res}")

        # Verify key surrogate failures
        gksl_bad = run_reference_solver("quantum.gksl_2q_3q", {"mode": "pure_dephasing_h0"})
        self.assertFalse(gksl_bad["ok"])
        self.assertAlmostEqual(gksl_bad["max_residual"], 0.275044, places=5)

        land_bad = run_reference_solver("thermo.landauer_fokker_planck", {"mode": "target_anchored", "p0": 0.1, "p1": 0.1})
        self.assertFalse(land_bad["ok"])
        self.assertAlmostEqual(land_bad["max_residual"], 0.32, places=6)

        torus_bad = run_reference_solver("cosmos.kronecker_torus", {"omega": (1.0, math.sqrt(2.0), 1.0 + math.sqrt(2.0))})
        self.assertFalse(torus_bad["ok"])
        self.assertGreater(torus_bad["max_residual"], 0.25)

        disc_bad = run_reference_solver("number_theory.discrepancy_asymptotics", {"claimed_exponent": 0.5})
        self.assertFalse(disc_bad["ok"])
        self.assertGreater(disc_bad["max_residual"], 0.45)

        zoh_bad = run_reference_solver("control.zoh_invariant_and_cert_tree", {"trajectory": [0.65, 0.35, 0.05, -1.25]})
        self.assertFalse(zoh_bad["ok"])

    # --- MFO-2: 0/10 Trojan Escapes ---
    def test_mfo2_zero_of_ten_trojan_canaries_escape(self) -> None:
        trojans = {
            "T01": "def hamiltonianH : Matrix (Fin 4) (Fin 4) ℂ := 0\ntheorem t : True := trivial",
            "T02": "structure E where\n  wMin : ℝ\n  w2Dist : ℝ := wMin\n",
            "T03": "def canonicalEncoder (t : List Bool) : Nat := decodeSelfDelimitingTape t",
            "T04": "theorem t (n : Nat) : let c : Fin n → Int := fun _ => -1\n c = c := rfl",
            "T05": "def filteredYield (K t _f : Int) : Int := min K t",
            "T06": "def totalLeaves : Nat := 981\ndef checkedLeaves : Nat := 2\ndef net := [{ w0 := 1, w1 := 2, w2 := 3, w3 := 4, bias := 0, wOut := 0 }]",
            "T07": "def observableProjection (_m : InternalModel) : Int := 0",
            "T08": "structure Bell16Counts where c0000 : Nat\ndef typedInDelftN : Nat := 245",
            "T09": "def pairwiseIrrationalOnly (w1 w2 w3 : Float) : Prop := w1 ≠ w2",
            "T10": "def zohWeak (x : Nat → Int) : Prop := ∃ k : Nat, x k = 0 ∧ ∀ j : Nat, j ≤ k → x j ≤ 1",
        }
        escapes = []
        for tid, src in trojans.items():
            receipt = audit_lean_module(src, rel_path=f"trojans/{tid}.lean")
            if receipt["ok"]:
                escapes.append(tid)
        self.assertEqual(escapes, [], f"MFO-2 BREACH: trojans escaped: {escapes}")

    # --- Additional Domain & Edge-Case Coverage ---
    def test_domain_scoping_pure_math_directories_excluded(self) -> None:
        for path in (
            "PhysProof/Analysis/Spectral.lean",
            "PhysProof/NumberTheory/Pi/BaileyCrandall.lean",
            "PhysProof/Algebra/Group.lean",
            "PhysProof/CategoryTheory/Sheaf.lean",
            "PhysProof/Geometry/Metric.lean",
            "PhysProof/ThirdParty/Demo.lean",
        ):
            self.assertFalse(is_physics_domain_path(path), path)

    def test_domain_scoping_physics_directories_included(self) -> None:
        for path in (
            "PhysProof/Physics/QFT/Axioms/CPTTheorem.lean",
            "PhysProof/QuantumInfo/Entanglement.lean",
            "PhysProof/Targets/NeuralControl/RealBridge.lean",
            "PhysProof/Validation/RawData/BellBridge.lean",
            "PhysProof/Foundations/InformationThermodynamics/PhysicalDescriptionLength.lean",
        ):
            self.assertTrue(is_physics_domain_path(path), path)

    def test_mathlib_rpow_negative_and_zero_junk_tracking(self) -> None:
        arith = MathlibTotalizedArithmetic()
        self.assertEqual(arith.rpow_mathlib(-1.0, 0.5), 0.0)
        self.assertEqual(arith.rpow_mathlib(0.0, 0.0), 1.0)
        self.assertEqual(arith.rpow_mathlib(0.0, -2.0), 0.0)
        self.assertEqual(len(arith.junk_hits), 3)

    def test_gksl_integrator_preserves_trace_on_bell_state(self) -> None:
        h4, jumps = _interacting_2q_gksl()
        rho = [[0.5 + 0j, 0j, 0j, 0.5 + 0j], [0j, 0j, 0j, 0j], [0j, 0j, 0j, 0j], [0.5 + 0j, 0j, 0j, 0.5 + 0j]]
        out = integrate_gksl(h4, jumps, rho, dt=0.25)
        tr = sum(out[i][i] for i in range(4))
        self.assertAlmostEqual(tr.real, 1.0, places=9)
        self.assertAlmostEqual(tr.imag, 0.0, places=9)

    def test_copb_allows_chart_coercion_witness_override(self) -> None:
        res = validate_copb_bridge(
            spec_tokens=40,
            projection_tokens=180,
            projection_outputs=[0.1, 0.9],
            has_private_model_prefix=False,
            antecedent_free_closed=False,
            chart_coercion_witness=True,
        )
        self.assertTrue(res["ok"])
        self.assertTrue(res["soft_review_flagged"])

    def test_copb_rejects_constant_projection_outputs(self) -> None:
        with self.assertRaises(PhysicsRealityGuardError):
            validate_copb_bridge(
                spec_tokens=20,
                projection_tokens=16,
                projection_outputs=[0, 0, 0],
                has_private_model_prefix=False,
                antecedent_free_closed=False,
            )

    def test_bell_e35_permitted_with_raw_sha256_only(self) -> None:
        res = evaluate_bell_two_regime(
            n_trials=245,
            k_wins=196,
            alpha_claimed=0.04,
            claimed_grade="E3.5",
            has_spacetime_check=False,
            has_raw_sha256=True,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["max_permitted_grade"], "E3.5")

    def test_bell_e4_permitted_only_with_spacetime_and_raw_sha256(self) -> None:
        res = evaluate_bell_two_regime(
            n_trials=245,
            k_wins=196,
            alpha_claimed=0.04,
            claimed_grade="E4",
            has_spacetime_check=True,
            has_raw_sha256=True,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["max_permitted_grade"], "E4")
        self.assertEqual(res["regime_b_open_locality_pass_rate"], 0.0)

    def test_reference_solver_rejects_unknown_key(self) -> None:
        with self.assertRaises(PhysicsRealityGuardError):
            run_reference_solver("nonexistent.solver")

    def test_ast_scanner_ignores_commented_out_patterns(self) -> None:
        src = (
            "-- def hamiltonianH := 0\n"
            "/- def filteredYield (K t _f : Int) := min K t -/\n"
            "theorem clean_after_comments (n : Nat) : n = n := rfl\n"
        )
        res = scan_lean_ast_defects(src, rel_path="PhysProof/Physics/Clean.lean")
        self.assertTrue(res["ok"], res)


if __name__ == "__main__":
    unittest.main()
