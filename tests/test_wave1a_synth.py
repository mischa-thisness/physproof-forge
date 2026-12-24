"""Unit tests for Wave 1A Alpha-CROWN and SDP-CROWN Off-Kernel Dual-Witness Synthesizers."""
from __future__ import annotations

import pathlib
import unittest
from dataclasses import replace
from fractions import Fraction

from control.alpha_crown_synth import (
    Q_SCALE,
    SAMPLE_CROSSING_UNIT,
    SAMPLE_WIDE_CROSSING,
    Aff2,
    Aff2Bounds,
    aff_bounds_add,
    aff_bounds_add_const,
    aff_bounds_scale,
    aff_lower,
    aff_relu,
    aff_relu_upper_secant,
    aff_relu_with_alpha,
    aff_scale,
    aff_upper,
    aff_v,
    aff_x,
    build_demo_crossing_mlp,
    check_alpha_relu_witness,
    check_mlp_alpha_witness,
    ediv_ceil,
    ediv_floor,
    eval_mlp_alpha_bounds,
    is_valid_alpha_slope,
    optimize_alpha_slopes,
    verify_lean_kernel_parity as verify_alpha_lean_parity,
)
from control.q411_crown import DyadicLayer, DyadicMLP, QBox1, QBox2
from control.sdp_crown_synth import (
    WITNESS_4NEURON_1LSB_TAMPER,
    WITNESS_4NEURON_SDP,
    RatBallWitness,
    check_rat_ball_witness,
    exact_dual_margin_rational,
    int_phi,
    make_1lsb_tamper,
    synthesize_rat_ball_witness,
    verify_lean_kernel_parity as verify_sdp_lean_parity,
)
from guards.pple_receipt import find_pii_or_local_paths


class TestAlphaCrownSynth(unittest.TestCase):
    def test_dyadic_ediv_exact_invariants(self) -> None:
        for a in (-3 * Q_SCALE - 7, -Q_SCALE - 1, -Q_SCALE, -1, 0, 1, Q_SCALE, 10 * Q_SCALE + 3):
            for s in (1, 2, 11, 2048, Q_SCALE):
                qf = ediv_floor(a, s)
                self.assertLessEqual(s * qf, a)
                self.assertLess(a, s * (qf + 1))
                qc = ediv_ceil(a, s)
                self.assertLessEqual(a, s * qc)
                self.assertLess(s * (qc - 1), a)

    def test_lean_alpha_crown_kernel_parity(self) -> None:
        parity = verify_alpha_lean_parity()
        self.assertTrue(parity["ok"])
        self.assertTrue(parity["alpha_outside_unit_rejected_neg"])
        self.assertTrue(parity["alpha_outside_unit_rejected_gt1"])

        # Exact integer match with AlphaCrown.lean theorems
        unit = parity["sample_crossing_unit"]
        self.assertEqual(unit["sym_chord_lower"], -524290)
        self.assertEqual(unit["alpha0_lower"], -2)
        self.assertEqual(unit["alpha0_upper"], 1048579)
        self.assertTrue(unit["beats_symmetric_chord"])
        self.assertTrue(unit["tamper_min_lo_plus_1_rejected"])
        self.assertTrue(unit["tamper_max_hi_minus_1_rejected"])

        # Wide crossing upper-soundness regression: [-qScale, 10*qScale]
        wide = parity["sample_wide_crossing"]
        self.assertEqual(wide["pre_lower"], -Q_SCALE)
        self.assertEqual(wide["pre_upper"], 10 * Q_SCALE)
        self.assertEqual(wide["alpha0_upper"], 10485763)
        self.assertGreaterEqual(wide["alpha0_upper"], 10 * Q_SCALE)
        self.assertTrue(wide["upper_sound_regression_ok"])
        self.assertTrue(wide["tamper_max_hi_minus_1_rejected"])

        # Out-of-range slopes strictly rejected
        self.assertFalse(is_valid_alpha_slope(-1))
        self.assertFalse(is_valid_alpha_slope(Q_SCALE + 1))
        self.assertTrue(is_valid_alpha_slope(0))
        self.assertTrue(is_valid_alpha_slope(Q_SCALE))
        self.assertIsNone(aff_relu_with_alpha(Q_SCALE, 0, SAMPLE_CROSSING_UNIT, -1))
        self.assertIsNone(aff_relu_with_alpha(Q_SCALE, 0, SAMPLE_CROSSING_UNIT, Q_SCALE + 1))

    def test_alpha_relu_numerical_enclosure_soundness(self) -> None:
        cases = [
            (Q_SCALE, 0, SAMPLE_CROSSING_UNIT),
            (Q_SCALE, 0, SAMPLE_WIDE_CROSSING),
            (Q_SCALE, Q_SCALE // 2, Aff2Bounds.of_aff2(Aff2(131072, Q_SCALE, -Q_SCALE, 512))),
            (Q_SCALE // 2, Q_SCALE, Aff2Bounds.of_aff2(Aff2(-2 * Q_SCALE, 3 * Q_SCALE, Q_SCALE, 1024))),
        ]
        for rx, rv, b in cases:
            for alpha in (0, Q_SCALE // 4, Q_SCALE // 2, (3 * Q_SCALE) // 4, Q_SCALE):
                out = aff_relu_with_alpha(rx, rv, b, alpha)
                self.assertIsNotNone(out)
                assert out is not None
                lo_r = out.lower(rx, rv) / Q_SCALE
                hi_r = out.upper(rx, rv) / Q_SCALE
                self.assertLessEqual(lo_r, hi_r)
                self.assertTrue(
                    check_alpha_relu_witness(rx, rv, b, alpha, out.lower(rx, rv), out.upper(rx, rv))
                )
                for ix in range(-5, 6):
                    dx = (rx * ix) / (5.0 * Q_SCALE)
                    for iv in range(-5, 6):
                        dv = (rv * iv) / (5.0 * Q_SCALE)
                        z = (b.lo.c0 + b.lo.cx * dx + b.lo.cv * dv) / Q_SCALE
                        for e_sign in (-1.0, 0.0, 1.0):
                            z_p = z + e_sign * (b.lo.err / Q_SCALE)
                            y = max(0.0, z_p)
                            self.assertLessEqual(lo_r - 1e-12, y)
                            self.assertLessEqual(y, hi_r + 1e-12)

    def test_aff_bounds_scale_negative_swaps_endpoints(self) -> None:
        b = Aff2Bounds(Aff2(-Q_SCALE, Q_SCALE // 2, 0, 10), Aff2(2 * Q_SCALE, Q_SCALE // 2, 0, 20))
        scaled = aff_bounds_scale(Q_SCALE, 0, -Q_SCALE, b)
        self.assertEqual(scaled.lo, aff_scale(Q_SCALE, 0, -Q_SCALE, b.hi))
        self.assertEqual(scaled.hi, aff_scale(Q_SCALE, 0, -Q_SCALE, b.lo))
        shifted = aff_bounds_add_const(aff_bounds_add(b, Aff2Bounds.const(Q_SCALE)), -Q_SCALE)
        self.assertEqual(shifted, b)

    def test_optimize_alpha_slopes_multi_layer_all_objectives(self) -> None:
        box, mlp = build_demo_crossing_mlp()
        rx, rv = box.x.radius(), box.v.radius()
        ax, av = aff_x(box), aff_v(box)

        for objective in ("min_width", "maximize_lower", "minimize_upper"):
            res = optimize_alpha_slopes(rx, rv, mlp, ax, av, objective=objective, backend="stdlib")
            self.assertTrue(res.all_witnesses_verified)
            self.assertTrue(res.beats_symmetric_chord, f"failed to beat symmetric chord on {objective}")
            self.assertGreater(len(res.crossing_indices), 0)
            self.assertTrue(all(0 <= a <= Q_SCALE for a in res.alphas))
            self.assertTrue(all(res.tamper_controls.values()), f"tamper failed: {res.tamper_controls}")
            self.assertIn("import PhysProof.Targets.NeuralControl.KernelReplay.AlphaCrown", res.lean_snippet)
            self.assertIn("by\n  decide", res.lean_snippet)
            self.assertIn("assert_pure_kernel", res.lean_snippet)
            self.assertNotIn("sorry", res.lean_snippet)
            self.assertNotIn("import Mathlib", res.lean_snippet)

    def test_optimize_alpha_selects_nonzero_slope_when_cancelling(self) -> None:
        # Network computes: ReLU(x + 0.5) - ReLU(-x + 0.5) -> positive correlation benefits alpha=1
        box = QBox2(QBox1(-Q_SCALE, Q_SCALE), QBox1(0, 0))
        rx, rv = box.x.radius(), box.v.radius()
        ax, av = aff_x(box), aff_v(box)
        # Single neuron: out = -1.0 * ReLU(x + 0.25) + 0.75 * ReLU(x + 0.25) -> let's use 2-layer cancel:
        # Layer 1: h0 = ReLU(x + 0.25) [range -0.75..1.25], h1 = ReLU(x + 2.0) [active = x + 2.0]
        # Out: h0 - h1 = ReLU(x + 0.25) - (x + 2.0).
        # With alpha0 = 1: lo(h0) = x + 0.25, so h0 - h1 has lo = -1.75 (cancels x completely!).
        # With alpha0 = 0: lo(h0) = 0, so lo(h0 - h1) = 0 - (1 + 2) = -3.0!
        mlp = DyadicMLP(
            hidden=[
                DyadicLayer(
                    weights=[[Q_SCALE, 0], [Q_SCALE, 0]],
                    bias=[Q_SCALE // 4, 2 * Q_SCALE],
                )
            ],
            out_weights=[Q_SCALE, -Q_SCALE],
            out_bias=0,
        )
        res = optimize_alpha_slopes(rx, rv, mlp, ax, av, objective="maximize_lower", backend="stdlib")
        self.assertTrue(res.all_witnesses_verified)
        self.assertTrue(res.beats_symmetric_chord)
        # Verify alpha0 strictly exceeds alpha=0 baseline by > 1.0 in Q20
        zero_eval = eval_mlp_alpha_bounds(rx, rv, mlp, Aff2Bounds.of_aff2(ax), Aff2Bounds.of_aff2(av), [0, 0])
        assert zero_eval is not None
        zero_lo = zero_eval[0].lower(rx, rv)
        self.assertGreater(res.alphas[0], Q_SCALE // 2)
        self.assertGreater(res.alpha_lower, zero_lo + Q_SCALE)
        self.assertTrue(
            check_mlp_alpha_witness(
                rx, rv, mlp, Aff2Bounds.of_aff2(ax), Aff2Bounds.of_aff2(av), res.alphas, res.alpha_lower, res.alpha_upper
            )
        )


class TestSdpCrownSynth(unittest.TestCase):
    def test_lean_sdp_crown_kernel_parity(self) -> None:
        parity = verify_sdp_lean_parity()
        self.assertTrue(parity["ok"])
        self.assertTrue(parity["sdpCrown_4neuron_witness_ok"])
        self.assertTrue(parity["sdpCrown_1lsb_dual_tamper_rejected"])
        self.assertTrue(parity["nonpositive_param_guards_ok"])
        self.assertTrue(check_rat_ball_witness(WITNESS_4NEURON_SDP))
        self.assertFalse(check_rat_ball_witness(WITNESS_4NEURON_1LSB_TAMPER))
        for i in range(4):
            self.assertEqual(int_phi(WITNESS_4NEURON_SDP, i), -1024)

    def test_synthesize_recovers_exact_4neuron_lean_fixture(self) -> None:
        res = synthesize_rat_ball_witness(
            scale=2048,
            c=(-2048, -2048, -2048, -2048),
            xhat=(0, 0, 0, 0),
            g=(-1024, -1024, -1024, -1024),
            rho_sq_num=2048 * 2048,
            backend="stdlib",
        )
        self.assertEqual(res.witness, WITNESS_4NEURON_SDP)
        self.assertEqual(res.tampered_witness, WITNESS_4NEURON_1LSB_TAMPER)
        self.assertTrue(res.witness_verified)
        self.assertTrue(res.tamper_1lsb_rejected)
        self.assertEqual(res.certified_margin, Fraction(-1, 1))
        self.assertLess(res.snapping_gap, 1e-9)

    def test_synthesize_asymmetric_shifted_and_off_origin_balls(self) -> None:
        instances = [
            # Ball containing origin (||xhat||^2 < rhoSqNum)
            dict(
                scale=2048,
                c=(-3072, -2048, -1536, -2560, -1024, -3584),
                xhat=(512, -256, 768, -512, 384, -640),
                g=(-1024, -1280, -768, -1536, -512, -1792),
                rho_sq_num=3 * 2048 * 2048,
                max_margin_den=None,
            ),
            # Ball NOT containing origin (||xhat||^2 > rhoSqNum)
            dict(
                scale=2048,
                c=(-4096, -2048, -3072, -1024),
                xhat=(3072, -2048, 2560, -1536),
                g=(-2048, -1024, -1536, -512),
                rho_sq_num=2048 * 2048,
                max_margin_den=2048,
            ),
        ]
        for idx, kw in enumerate(instances):
            res = synthesize_rat_ball_witness(**kw, backend="stdlib", lean_name=f"synthCase{idx}")
            self.assertTrue(res.witness_verified)
            self.assertTrue(res.tamper_1lsb_rejected)
            self.assertTrue(check_rat_ball_witness(res.witness))
            self.assertFalse(check_rat_ball_witness(res.tampered_witness))
            self.assertLess(res.snapping_gap, 1e-3)

            # Check near-optimality against 0.5x and 2x perturbed lambda
            w = res.witness
            opt_m = exact_dual_margin_rational(
                w.scale, w.c, w.xhat, w.g, w.rho_sq_num, w.lam_num, w.lam_den
            )
            half_m = exact_dual_margin_rational(
                w.scale, w.c, w.xhat, w.g, w.rho_sq_num, w.lam_num, w.lam_den * 2
            )
            dbl_m = exact_dual_margin_rational(
                w.scale, w.c, w.xhat, w.g, w.rho_sq_num, w.lam_num * 2, w.lam_den
            )
            self.assertGreaterEqual(opt_m, half_m)
            self.assertGreaterEqual(opt_m, dbl_m)

            # Verify emitted pure-Init Lean v4.37.0 snippet
            self.assertIn("import PhysProof.Targets.NeuralControl.SDPCrown.RatKernel", res.lean_snippet)
            self.assertIn("checkRatBallWitness", res.lean_snippet)
            self.assertIn("by\n  decide", res.lean_snippet)
            self.assertIn("assert_pure_kernel", res.lean_snippet)
            self.assertNotIn("import Mathlib", res.lean_snippet)
            self.assertNotIn("sorry", res.lean_snippet)

    def test_make_1lsb_tamper_handles_slack_witness(self) -> None:
        slack_w = replace(WITNESS_4NEURON_SDP, margin_num=-2, margin_den=1)
        self.assertTrue(check_rat_ball_witness(slack_w))
        tampered = make_1lsb_tamper(slack_w)
        self.assertFalse(check_rat_ball_witness(tampered))


class TestWave1aHygiene(unittest.TestCase):
    def test_zero_pii_and_local_paths_in_wave1a_files(self) -> None:
        repo = pathlib.Path(__file__).resolve().parent.parent
        for rel in (
            "control/alpha_crown_synth.py",
            "control/sdp_crown_synth.py",
            "tests/test_wave1a_synth.py",
        ):
            txt = (repo / rel).read_text(encoding="utf-8")
            hits = find_pii_or_local_paths(txt)
            self.assertEqual(hits, [], f"Zero-PII violation in {rel}: {hits}")


if __name__ == "__main__":
    unittest.main()
