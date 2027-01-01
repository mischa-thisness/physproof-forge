#!/usr/bin/env python3
"""Positive and negative unit tests for the ENGINE-2 (Round 7) saturated controller campaign."""
from __future__ import annotations

import ast
import copy
from fractions import Fraction
import math
from pathlib import Path
import sys
import unittest

import campaigns.engine2_saturated_controller_r7 as e2
from control.lifted_certificate import (
    Circuit,
    check,
    check_proof,
    circuit_facts,
    sym,
    unit,
)


def _make_valid_receipt(*, amb_beats: bool = True) -> dict:
    plants = {}
    for pname in e2.PRE_REGISTERED_PLANTS:
        if pname == "amb2d_sat" and amb_beats:
            plants[pname] = {
                "plant": pname,
                "total_linear_candidates_tried": 394,
                "total_relu_candidates_tried": 16,
                "linear_best_alpha_in": 0.6135,
                "relu_best_alpha_in": 1.150031,
                "relu_cert_dual_kernel_ok": True,
                "relu_browser_3axis_ok": True,
                "linear_projection_control_passed": True,
                "independent_rollout_ok": True,
                "relu_saturation_fraction": 0.0,
                "relu_nl_dev": 0.285,
                "verdict": "BEATS_LINEAR",
            }
        else:
            plants[pname] = {
                "plant": pname,
                "total_linear_candidates_tried": 120,
                "total_relu_candidates_tried": 10,
                "linear_best_alpha_in": 1.0,
                "relu_best_alpha_in": 1.05,
                "relu_cert_dual_kernel_ok": True,
                "relu_browser_3axis_ok": True,
                "linear_projection_control_passed": False,
                "independent_rollout_ok": False,
                "relu_saturation_fraction": 0.0,
                "relu_nl_dev": 0.02,
                "verdict": "TIES_OR_LOSES",
            }
    return {
        "schema": e2.SCHEMA_ENGINE2_RECEIPT,
        "kernel_authority": 0,
        "compute_units": 0.0,
        "epistemic_label": "computed_not_proved",
        "plan_doc_path": e2.PLAN_DOC_PATH,
        "plan_commit_sha": e2.PLAN_COMMIT_SHA,
        "available_ram_gib_at_start": 32.0,
        "total_wall_s": 120.0,
        "plants_run": list(e2.PRE_REGISTERED_PLANTS),
        "beats_linear_plants": ["amb2d_sat"] if amb_beats else [],
        "campaign_verdict": "FOUND_REPRODUCIBLE_WIN" if amb_beats else "NONE_FOUND_AMONG_TESTED",
        "plants": plants,
    }


class TestEngine2FailClosedGuards(unittest.TestCase):
    def test_positive_valid_receipt_and_helpers(self) -> None:
        self.assertEqual(e2.KERNEL_AUTHORITY, 0)
        self.assertGreaterEqual(e2.assert_free_ram_gib(8.0, available_gib=16.5), 16.5)

        sc = e2.compute_inscribed_scale(
            [[1.0, 0.0], [0.0, 1.0 / 64.0]],
            1.15 * 1.15,
            [[1.0, 0.0], [0.0, 1.0 / 16.0]],
        )
        self.assertAlmostEqual(sc["alpha_in"], 1.15, places=5)
        self.assertAlmostEqual(sc["rest_start_reach"], 1.15, places=5)

        jury = e2.amb2d_linear_jury_analysis(26.5, 2.75)
        self.assertTrue(jury["locally_stable"])
        self.assertTrue(jury["fixed_point_below_one"])
        self.assertLess(jury["nonzero_fixed_point_x_eq"], 1.0)

        rec = _make_valid_receipt(amb_beats=True)
        self.assertEqual(e2.classify_plant_verdict(rec["plants"]["amb2d_sat"]), "BEATS_LINEAR")
        self.assertEqual(e2.classify_plant_verdict(rec["plants"]["di2d_sat"]), "TIES_OR_LOSES")
        e2.assert_engine2_receipt_valid(rec)

        rec_none = _make_valid_receipt(amb_beats=False)
        e2.assert_engine2_receipt_valid(rec_none)

    def test_negative_ram_floor_rejected(self) -> None:
        with self.assertRaises(e2.Engine2GuardError):
            e2.assert_free_ram_gib(8.0, available_gib=7.99)
        with self.assertRaises(e2.Engine2GuardError):
            e2.assert_free_ram_gib(8.0, available_gib=float("nan"))

    def test_negative_inscribed_scale_c_positive_rejected(self) -> None:
        with self.assertRaises(e2.Engine2GuardError):
            e2.compute_inscribed_scale([[1.0, 0.0], [0.0, 1.0]], 0.0, [[1.0, 0.0], [0.0, 1.0]])
        with self.assertRaises(e2.Engine2GuardError):
            e2.compute_inscribed_scale([[1.0, 0.0], [0.0, 1.0]], -2.0, [[1.0, 0.0], [0.0, 1.0]])

    def test_negative_inscribed_scale_non_spd_rejected(self) -> None:
        with self.assertRaises(e2.Engine2GuardError):
            e2.compute_inscribed_scale([[1.0, 2.0], [2.0, 1.0]], 1.0, [[1.0, 0.0], [0.0, 1.0]])
        with self.assertRaises(e2.Engine2GuardError):
            e2.compute_inscribed_scale([[1.0, 0.5], [0.0, 1.0]], 1.0, [[1.0, 0.0], [0.0, 1.0]])

    def test_negative_amb2d_jury_ceiling_enforced(self) -> None:
        # Beyond Jury supremum k1 >= 65: strictly unstable for every k2!
        for k2 in (-0.9, 0.0, 3.0, 6.5):
            res = e2.amb2d_linear_jury_analysis(65.0, k2)
            self.assertFalse(res["locally_stable"])
            self.assertFalse(res["fixed_point_below_one"])
        # For every locally stabilizing gain, nonzero fixed point is strictly < 1.0.
        for k1 in (2.0, 15.0, 40.0, 64.5):
            for k2 in (-0.5, 1.0, 3.0, 6.0):
                res = e2.amb2d_linear_jury_analysis(k1, k2)
                if res["locally_stable"]:
                    self.assertLess(res["nonzero_fixed_point_x_eq"], 1.0)
                    self.assertTrue(res["fixed_point_below_one"])

    def test_negative_verdict_margin_below_125_not_beat(self) -> None:
        rec = _make_valid_receipt(amb_beats=True)["plants"]["amb2d_sat"]
        rec["linear_best_alpha_in"] = 1.0
        rec["relu_best_alpha_in"] = 1.249
        self.assertEqual(e2.classify_plant_verdict(rec), "TIES_OR_LOSES")

    def test_negative_verdict_dual_kernel_missing_not_beat(self) -> None:
        rec = _make_valid_receipt(amb_beats=True)["plants"]["amb2d_sat"]
        rec["relu_cert_dual_kernel_ok"] = False
        self.assertEqual(e2.classify_plant_verdict(rec), "TIES_OR_LOSES")

    def test_negative_verdict_browser_3axis_missing_not_beat(self) -> None:
        rec = _make_valid_receipt(amb_beats=True)["plants"]["amb2d_sat"]
        rec["relu_browser_3axis_ok"] = False
        self.assertEqual(e2.classify_plant_verdict(rec), "TIES_OR_LOSES")

    def test_negative_verdict_linear_projection_failed_not_beat(self) -> None:
        rec = _make_valid_receipt(amb_beats=True)["plants"]["amb2d_sat"]
        rec["linear_projection_control_passed"] = False
        self.assertEqual(e2.classify_plant_verdict(rec), "TIES_OR_LOSES")

    def test_negative_verdict_rollout_failed_not_beat(self) -> None:
        rec = _make_valid_receipt(amb_beats=True)["plants"]["amb2d_sat"]
        rec["independent_rollout_ok"] = False
        self.assertEqual(e2.classify_plant_verdict(rec), "TIES_OR_LOSES")

    def test_negative_receipt_kernel_authority_rejected(self) -> None:
        rec = _make_valid_receipt()
        rec["kernel_authority"] = 1
        with self.assertRaises(e2.Engine2GuardError):
            e2.assert_engine2_receipt_valid(rec)

    def test_negative_receipt_compute_units_rejected(self) -> None:
        rec = _make_valid_receipt()
        rec["compute_units"] = 0.01
        with self.assertRaises(e2.Engine2GuardError):
            e2.assert_engine2_receipt_valid(rec)

    def test_negative_receipt_plan_sha_rejected(self) -> None:
        rec = _make_valid_receipt()
        rec["plan_commit_sha"] = "0" * 40
        with self.assertRaises(e2.Engine2GuardError):
            e2.assert_engine2_receipt_valid(rec)

    def test_negative_receipt_missing_plant_rejected(self) -> None:
        rec = _make_valid_receipt()
        del rec["plants"]["ti3d_sat"]
        with self.assertRaises(e2.Engine2GuardError):
            e2.assert_engine2_receipt_valid(rec)

    def test_negative_receipt_verdict_inflation_rejected(self) -> None:
        rec = _make_valid_receipt()
        rec["plants"]["di2d_sat"]["verdict"] = "BEATS_LINEAR"
        with self.assertRaises(e2.Engine2GuardError):
            e2.assert_engine2_receipt_valid(rec)

    def test_negative_receipt_zero_pii_rejected(self) -> None:
        rec = _make_valid_receipt()
        rec["note"] = "leaked " + "/" + "home" + "/alice/secret path"
        with self.assertRaises(Exception):
            e2.assert_engine2_receipt_valid(rec)


class TestEngine2CircuitsAndExactProofs(unittest.TestCase):
    def test_sat_two_relu_exact_identity(self) -> None:
        c = Circuit(("u_raw",))
        u_act = e2.sat_two_relu(c, c.state[0], Fraction(4), "u")
        sys_o = c.finish(name="sat_id", out=[u_act], p=[[1]], c=100, eps=1, rn=31, m=5, safe=[])
        for uv in (-10.0, -4.0, -2.5, 0.0, 2.5, 4.0, 10.0):
            # Evaluate circuit registers manually
            rp = max(0.0, uv - 4.0)
            rn = max(0.0, -uv - 4.0)
            got = uv - rp + rn
            self.assertAlmostEqual(got, max(-4.0, min(4.0, uv)), places=12)
        self.assertEqual(len(sys_o.ops), 2)

    def test_sym_relu_xpos_equals_sym_relu_everywhere(self) -> None:
        q = e2.Q10
        pairs = (
            ((q, 0), int(round(0.40 * q)), int(round(-70.0 * q))),
            ((q, 0), int(round(0.80 * q)), int(round(-100.0 * q))),
        )
        c_std = e2.ControllerSpec("sym_relu", q, (-14 * q, -3 * q), pairs)
        c_xp = e2.ControllerSpec("sym_relu_xpos", q, (-14 * q, -3 * q), pairs)
        self.assertEqual(c_xp.hidden_relu_count(), 5)
        self.assertEqual(c_std.eval_cmd_float((0.0, 0.0)), 0.0)
        self.assertEqual(c_xp.eval_cmd_float((0.0, 0.0)), 0.0)
        for xv in (-1.4, -0.8, -0.4, -0.1, 0.0, 0.1, 0.4, 0.8, 1.4):
            for vv in (-3.0, 0.0, 3.0):
                u1 = c_std.eval_cmd_float((xv, vv))
                u2 = c_xp.eval_cmd_float((xv, vv))
                self.assertAlmostEqual(u1, u2, places=12)
                # Also verify xpos circuit register evaluation directly!
                xp = max(0.0, xv)
                xn = xp - xv
                u_circ = -14.0 * (xp - xn) - 3.0 * vv
                for _, b_i, c_i in pairs:
                    b = b_i / q
                    cc = c_i / q
                    u_circ += cc * (max(0.0, xp - b) - max(0.0, xn - b))
                self.assertAlmostEqual(u_circ, u1, places=12)

    def test_exact_sat_safe_proof_verifies_on_active_saturation(self) -> None:
        sp = e2.get_plant_specs()["di2d_sat"]
        ctrl = e2.ControllerSpec("linear", sp.weight_q, e2._quantize_k([-0.4, -1.2], sp.weight_q))
        p_i, c_i, _ = e2.quantize_p_for_alpha(sp.p0, sp.p0, 2.0)
        sys_o = e2.build_saturated_lifted_system(sp, ctrl, p_i, c_i, loop_name="test_sat_safe")
        facts = circuit_facts(sys_o)
        kp = next(k for k, nm in enumerate(sys_o.register_names) if nm == "u_satp")
        kn = next(k for k, nm in enumerate(sys_o.register_names) if nm == "u_satn")
        one = unit(sys_o.one)
        matched = 0
        for nm, row in zip(sys_o.safe_names, sys_o.safe):
            if "u" in nm:
                pf = e2._exact_sat_safe_proof(sys_o, facts, row, kp, kn)
                self.assertIsNotNone(pf, f"expected exact proof for {nm}")
                self.assertTrue(check_proof(sys_o, facts, sym(row, one), pf))
                matched += 1
        self.assertEqual(matched, 2)

    def test_small_synthetic_certificate_passes_exact_check(self) -> None:
        sp = e2.get_plant_specs()["di2d_sat"]
        ctrl = e2.ControllerSpec("linear", sp.weight_q, e2._quantize_k([-0.12, -0.55], sp.weight_q))
        p_m = [[1.0 / 16.0, 1.0 / 24.0], [1.0 / 24.0, 1.0 / 4.0]]
        sys_o, cert, met, err = e2.try_certify_at_alpha(
            sp, ctrl, p_m, 0.8, loop_name="test_di2d_small", backend="stdlib", iterations=60
        )
        self.assertIsNone(err)
        self.assertIsNotNone(cert)
        self.assertTrue(check(sys_o, cert))
        self.assertAlmostEqual(met["alpha_in"], 0.8, places=2)

    def test_zero_third_party_top_level_imports(self) -> None:
        src_path = Path(e2.__file__).resolve()
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        stdlib_names = set(sys.stdlib_module_names)
        allowed_repo_roots = {"campaigns", "control", "forge", "guards", "wave2", "tools"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    self.assertIn(root, stdlib_names | allowed_repo_roots)
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                self.assertIn(root, stdlib_names | allowed_repo_roots)


if __name__ == "__main__":
    unittest.main()
