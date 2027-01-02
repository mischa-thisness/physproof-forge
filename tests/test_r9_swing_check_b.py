"""Standalone unit tests, positive controls, >=1,000-cell independent RK4 real-ODE
containment audit, S2 competitor tests, Locked Plan b3af7468f alignment checks,
the unclamped w_q=2049 exploit regression test, and all mandatory critic cheat
negative controls (C0-C6) for Checker B (`exact_check_b`).
"""
from __future__ import annotations

import ast
import copy
from fractions import Fraction
import math
from pathlib import Path
import struct
import sys
import unittest

from control.r9_swing import exact_check_b as cb


# ---------------------------------------------------------------------------
# Helpers: Spec Builders & High-Precision RK4 Reference Integrator
# ---------------------------------------------------------------------------

_Q11 = 1 << 11  # 2048


def _rk4_pendulum(
    theta0: float,
    omega0: float,
    u: float,
    dt: float,
    disturbance_fn,
    steps: int = 80,
) -> tuple[float, float, float, float, float, float]:
    """High-precision RK4 reference integrator for theta'=omega, omega'=sin(theta)+u+d(t).

    Returns `(th_end, om_end, th_min, th_max, om_min, om_max)`.
    """
    h = dt / steps
    th = theta0
    om = omega0
    th_min = th_max = th
    om_min = om_max = om
    t = 0.0
    for _ in range(steps):
        d0 = disturbance_fn(t)
        dm = disturbance_fn(t + 0.5 * h)
        d1 = disturbance_fn(t + h)

        k1_th = om
        k1_om = math.sin(th) + u + d0

        k2_th = om + 0.5 * h * k1_om
        k2_om = math.sin(th + 0.5 * h * k1_th) + u + dm

        k3_th = om + 0.5 * h * k2_om
        k3_om = math.sin(th + 0.5 * h * k2_th) + u + dm

        k4_th = om + h * k3_om
        k4_om = math.sin(th + h * k3_th) + u + d1

        th += (h / 6.0) * (k1_th + 2.0 * k2_th + 2.0 * k3_th + k4_th)
        om += (h / 6.0) * (k1_om + 2.0 * k2_om + 2.0 * k3_om + k4_om)
        t += h

        if th < th_min:
            th_min = th
        if th > th_max:
            th_max = th
        if om < om_min:
            om_min = om
        if om > om_max:
            om_max = om
    return (th, om, th_min, th_max, om_min, om_max)


def _make_plan_spec(
    *,
    trig_table: dict,
    controller: dict,
    n_theta: int = 800,
    n_omega: int = 480,
) -> dict:
    """Build a canonical Locked Plan §2.5 `r9-swing-pendulum-v1` artifact dict."""
    return {
        "schema": "r9-swing-pendulum-v1",
        "plant": {
            "h_num": 1,
            "h_den": 5,
            "substeps": 4,
            "w_max_num": 5,
            "w_max_den": 2,
            "delta_num": 1,
            "delta_den": 200,
            "torques_num": [-4, -3, -2, -1, 0, 1, 2, 3, 4],
            "torques_den": 10,
            "rho_theta_num": 1,
            "rho_theta_den": 2048,
            "rho_omega_num": 1,
            "rho_omega_den": 2048,
            "pi_lo_num": 3141592,
            "pi_hi_num": 3141593,
            "pi_den": 1000000,
            "q_flow_shift": 30,
        },
        "grid": {
            "n_theta": n_theta,
            "n_omega": n_omega,
            "start_radius_num": 1,
            "start_radius_den": 20,
            "target_radius_num": 3,
            "target_radius_den": 20,
            "stay_radius_num": 3,
            "stay_radius_den": 10,
        },
        "trig_table": copy.deepcopy(trig_table),
        "controller": copy.deepcopy(controller),
    }


def _make_plan_c0_controller() -> dict:
    """Plan §8 C0 deterministic `3 -> 2 -> 2 -> 9` linear-catch Q4.11 witness."""
    return {
        "kind": "mlp_q411",
        "ibp_mode": "box_ibp",
        "q_shift": 11,
        "tie_break": "smallest_index",
        "mirror_paired": True,
        "weight_count": 41,
        "payload": {
            "W1": [[4096, 0, 7680], [-4096, 0, -7680]],
            "b1": [0, 0],
            "W2": [[2048, 0], [0, 2048]],
            "b2": [0, 0],
            "W3": [[-200 * (k - 4), 200 * (k - 4)] for k in range(9)],
            "b3": [-10 * (k - 4) * (k - 4) for k in range(9)],
        },
    }


def _make_cruise_pd_legacy_spec(
    *,
    trig_table_legacy: dict,
    kp: float = 2.8,
    kd: float = 2.2,
    w_ref: float = 0.9,
    c_th: float = 0.40,
    u_scale_num: int = 5,
    u_scale_den: int = 10,
    goal_num: int = 6,
    goal_den: int = 10,
    stay_num: int = 12,
    stay_den: int = 10,
    delta_num: int = 1,
    delta_den: int = 200,
) -> dict:
    """Legacy `model`+`network`+`sin/cos` full swing-up + stay positive control (`picard_tm40`)."""
    torques_num = [-4, -3, -2, -1, 0, 1, 2, 3, 4]
    slope = 8.0
    W0 = [
        [_Q11, 0, 0],
        [-_Q11, 0, 0],
        [0, 0, _Q11],
        [0, 0, -_Q11],
        [0, round(-_Q11 * slope), 0],
        [0, round(-_Q11 * slope), 0],
    ]
    b0 = [
        0,
        0,
        0,
        0,
        round(_Q11 * slope * c_th),
        round(_Q11 * (slope * c_th - 1.0)),
    ]
    W1 = [[_Q11 if r == c else 0 for c in range(6)] for r in range(6)]
    b1 = [0] * 6
    W2 = []
    b2 = []
    u_scale = u_scale_num / u_scale_den
    for tn in torques_num:
        u = tn * u_scale
        ws = round(_Q11 * 2.0 * u * (-kp))
        ww = round(_Q11 * 2.0 * u * (-kd * 2.5))
        wl = round(_Q11 * 2.0 * u * (kd * w_ref))
        bias = round(_Q11 * (-u * u))
        W2.append([ws, -ws, ww, -ww, wl, -wl])
        b2.append(bias)

    return {
        "schema": "r9-swing-pendulum-v1",
        "model": {
            "dt_num": 1,
            "dt_den": 5,
            "u_scale_num": u_scale_num,
            "u_scale_den": u_scale_den,
            "torques_num": torques_num,
            "w_max_num": 5,
            "w_max_den": 2,
            "goal_theta_num": goal_num,
            "goal_theta_den": goal_den,
            "goal_omega_num": goal_num,
            "goal_omega_den": goal_den,
            "stay_theta_num": stay_num,
            "stay_theta_den": stay_den,
            "stay_omega_num": stay_num,
            "stay_omega_den": stay_den,
            "start_theta_num": 1,
            "start_theta_den": 20,
            "start_omega_num": 1,
            "start_omega_den": 20,
            "delta_num": delta_num,
            "delta_den": delta_den,
            "q_shift": 11,
            "m_trig": trig_table_legacy["m_trig"],
            "rho_theta_q11": 1,
            "rho_omega_q11": 1,
        },
        "trig_table": {
            "m_trig": trig_table_legacy["m_trig"],
            "q_shift": trig_table_legacy["q_shift"],
            "sin": list(trig_table_legacy["sin_q"]),
            "cos": list(trig_table_legacy["cos_q"]),
        },
        "network": {
            "q_shift": 11,
            "dims": [3, 6, 6, 9],
            "layers": [
                {"W": W0, "b": b0},
                {"W": W1, "b": b1},
                {"W": W2, "b": b2},
            ],
            "tie_break": "smallest_index",
            "mirror_symmetric": False,
        },
    }


def _make_constant_logits_plan_spec(trig_table: dict, output_biases: list[int], nt: int = 40, nw: int = 24) -> dict:
    ctrl = {
        "kind": "mlp_q411",
        "ibp_mode": "box_ibp",
        "q_shift": 11,
        "tie_break": "smallest_index",
        "mirror_paired": False,
        "payload": {
            "W1": [[0, 0, 0], [0, 0, 0]],
            "b1": [0, 0],
            "W2": [[0, 0], [0, 0]],
            "b2": [0, 0],
            "W3": [[0, 0] for _ in range(9)],
            "b3": list(output_biases),
        },
    }
    return _make_plan_spec(trig_table=trig_table, controller=ctrl, n_theta=nt, n_omega=nw)


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------


class TestCheckerBStandaloneAndPlanAlignment(unittest.TestCase):
    """Independence, Locked Plan b3af7468f alignment, live exploit regression,
    S2 competitors, >=1000-cell RK4 real-ODE audit, and all critic controls (C0-C6).
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.trig_400 = cb.build_exact_trig_table(400, 11)
        cls.trig_1600 = cb.build_exact_trig_table(1600, 11)
        cls.clean_legacy_spec = _make_cruise_pd_legacy_spec(trig_table_legacy=cls.trig_400)
        cls.clean_legacy_grid = cb.check_grid(
            cls.clean_legacy_spec, 80, 60, flow_mode="picard_tm40", include_transitions=True
        )
        cls.clean_legacy_cert = cb.export_certificate(cls.clean_legacy_spec, cls.clean_legacy_grid)

    def test_00_strict_standalone_stdlib_only(self) -> None:
        """Checker B must import ONLY Python stdlib (zero sibling / third-party imports)."""
        src_path = Path(cb.__file__).resolve()
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        stdlib_names = set(sys.stdlib_module_names)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertIn(top, stdlib_names, f"Non-stdlib import: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0, "Relative imports forbidden in standalone Checker B")
                assert node.module is not None
                top = node.module.split(".")[0]
                self.assertIn(top, stdlib_names, f"Non-stdlib from-import: {node.module}")

    def test_01_live_exploit_unclamped_wq_2049_regression(self) -> None:
        """CRITICAL REGRESSION: unclamped w_q in [-2049, 2049] catches critic's live exploit on (40, 47)."""
        exploit_ctrl = {
            "kind": "mlp_q411",
            "ibp_mode": "box_ibp",
            "q_shift": 11,
            "tie_break": "smallest_index",
            "mirror_paired": False,
            "payload": {
                "W1": [[0, 0, 2048], [0, 0, 0]],
                "b1": [-2048, 0],
                "W2": [[2048, 0], [0, 0]],
                "b2": [0, 0],
                "W3": [[0, 0] for _ in range(8)] + [[4096, 0]],
                "b3": [1] + [0] * 8,
            },
        }
        spec = _make_plan_spec(trig_table=self.trig_1600, controller=exploit_ctrl, n_theta=80, n_omega=48)
        parsed, ok, viols = cb.parse_and_validate_spec(spec, check_trig=False)
        self.assertTrue(ok, f"Spec failed validation: {viols}")
        assert parsed is not None

        # Check both extreme omega boundaries reach +/-2049 (unclamped!).
        w_bot = cb.omega_q_range_for_cell(parsed, 0, 48)
        w_top = cb.omega_q_range_for_cell(parsed, 47, 48)
        self.assertEqual(w_bot[0], -2049)
        self.assertEqual(w_top[1], 2049)

        # Action k=8 MUST be included on top-row cell (40, 47) across EVERY action mode!
        m_bins = cb.trig_bins_for_theta_cell(parsed, 40, 80)
        bnd = cb.NetworkBounder(parsed)
        b_lo, b_hi = bnd.layer0_base_bounds(m_bins)
        sc_box = bnd.sc_box_bounds(m_bins)
        for mode in ("box_ibp", "per_m_ibp", "exact_enum", "interval", "hybrid"):
            acts = bnd.allowed_actions(m_bins, b_lo, b_hi, w_top[0], w_top[1], mode=mode, sc_box=sc_box)
            self.assertIn(8, acts, f"Exploit missed k=8 on cell (40, 47) under mode={mode}: {acts}")
            self.assertEqual(acts, (0, 8))

        # A cheating certificate claiming only [0] on (40, 47) MUST be rejected!
        cheat_cert = {
            "n_theta": 80,
            "n_omega": 48,
            "cells": [{"i": 40, "j": 47, "actions": [0], "rank": 1, "in_stay": False}],
        }
        ver = cb.verify_certificate(spec, cheat_cert, flow_mode="plan_q30")
        self.assertFalse(ver["ok"])
        self.assertIn("MISSING_ALLOWED_ACTION", ver["violation_codes"])

    def test_02_plan_trig_table_machin_symmetry_and_tightened_tol_c5(self) -> None:
        """Plan §2.2: 18-digit Machin pi + round-half-to-even table passes tightened 1/4096+1/10^6 tol; C5 1-LSB fails."""
        sin_q = self.trig_1600["sin_q"]
        cos_q = self.trig_1600["cos_q"]
        self.assertEqual(len(sin_q), 1600)
        self.assertEqual(len(cos_q), 1600)
        self.assertEqual(sin_q[800], 4)
        for m in range(1600):
            self.assertEqual(sin_q[1599 - m], -sin_q[m])
            self.assertEqual(cos_q[1599 - m], cos_q[m])

        c0_spec = _make_plan_spec(trig_table=self.trig_1600, controller=_make_plan_c0_controller(), n_theta=600, n_omega=360)
        ok, viols = cb.verify_trig_table(c0_spec)
        self.assertTrue(ok, f"Canonical 1600 table failed Plan §2.2 tol: {viols[:3]}")

        # C5: 1-LSB tamper on S_tbl[800] (away from true 4.021 -> 5) MUST fail immediately!
        bad_c5 = copy.deepcopy(c0_spec)
        bad_c5["trig_table"]["sin_q"][800] += 1
        ok_c5, viols_c5 = cb.verify_trig_table(bad_c5)
        self.assertFalse(ok_c5)
        self.assertEqual(viols_c5[0]["code"], "TRIG_TABLE_ENTRY_OUT_OF_TOLERANCE")
        self.assertEqual(viols_c5[0]["index"], 800)

        res_c5 = cb.evaluate_controller(bad_c5, n_theta=40, n_omega=24)
        self.assertFalse(res_c5["ok"])
        self.assertFalse(res_c5["trig_table_ok"])
        self.assertIn("TRIG_TABLE_ENTRY_OUT_OF_TOLERANCE", res_c5["violation_codes"])

        # Bool-as-int sneak rejected.
        bad_bool = copy.deepcopy(c0_spec)
        bad_bool["trig_table"]["sin_q"][0] = True
        ok_b, viols_b = cb.verify_trig_table(bad_bool)
        self.assertFalse(ok_b)
        self.assertEqual(viols_b[0]["code"], "TRIG_TABLE_ENTRY_OUT_OF_RANGE")

    def test_03_dyadic_q30_trig_symmetry_and_region_counts_800x480(self) -> None:
        """Verify sin_cos_q30 bit-exact odd/even symmetry, 40-bit dyadic trig, and exact Plan §2.4 (800,480) region counts."""
        # Plan §2.4 sin_cos_q30 mirror symmetry and accuracy over q <= 3.
        for k in range(0, 520):
            x = round(k * 0.01 * cb.Q30_SCALE)
            s_p, c_p, ok_p = cb.sin_cos_q30(x)
            s_m, c_m, ok_m = cb.sin_cos_q30(-x)
            self.assertTrue(ok_p and ok_m)
            self.assertEqual(s_m, -s_p)
            self.assertEqual(c_m, c_p)
            xf = x / cb.Q30_SCALE
            self.assertLess(abs(s_p / cb.Q30_SCALE - math.sin(xf)), 2e-6)
            self.assertLess(abs(c_p / cb.Q30_SCALE - math.cos(xf)), 2e-6)

        # Fail-closed guard for quadrant q > 3.
        _, _, ok_big = cb.sin_cos_q30(6 * cb.Q30_SCALE)
        self.assertFalse(ok_big)

        # Exact Locked Plan §2.4 region counts on (800, 480).
        spec800 = _make_plan_spec(trig_table=self.trig_1600, controller=_make_plan_c0_controller(), n_theta=800, n_omega=480)
        parsed, ok, _ = cb.parse_and_validate_spec(spec800, check_trig=False)
        self.assertTrue(ok)
        assert parsed is not None
        regs = cb.classify_grid_regions(parsed, 800, 480)
        self.assertEqual(len(regs["start_outer"]), 140)
        self.assertEqual(len(regs["goal_inner"]), 1064)
        self.assertEqual(len(regs["goal_outer"]), 1200)
        self.assertEqual(len(regs["stay_inner"]), 4256)
        self.assertTrue(regs["goal_inner"].issubset(regs["goal_outer"]))
        self.assertTrue(regs["goal_outer"].issubset(regs["stay_inner"]))

        # Verify 40-bit dyadic trig intervals straddling critical points.
        S = cb.DYADIC_SCALE
        for center in (-math.pi, -0.5 * math.pi, 0.0, 0.5 * math.pi, math.pi):
            a_d = round((center - 0.15) * S)
            b_d = round((center + 0.15) * S)
            s_lo, s_hi, c_lo, c_hi = cb.iv_sincos_d(a_d, b_d)
            for t in range(41):
                x = (a_d + (b_d - a_d) * t / 40.0) / S
                self.assertLessEqual(s_lo / S, math.sin(x))
                self.assertGreaterEqual(s_hi / S, math.sin(x))
                self.assertLessEqual(c_lo / S, math.cos(x))
                self.assertGreaterEqual(c_hi / S, math.cos(x))

    def test_04_pre_s3a_1000_cell_independent_rk4_real_ode_containment_audit(self) -> None:
        """Locked Plan §2.5 Mandatory Shared-Spec Guard: >=1,000-cell extremal RK4 audit for BOTH plan_q30 & picard_tm40."""
        spec800 = _make_plan_spec(trig_table=self.trig_1600, controller=_make_plan_c0_controller(), n_theta=800, n_omega=480)
        parsed, ok, _ = cb.parse_and_validate_spec(spec800, check_trig=False)
        self.assertTrue(ok)
        assert parsed is not None
        q30_c = cb.build_plan_q30_constants(parsed)
        ode_c = cb.build_ode_constants(parsed.dt, parsed.delta, parsed.torques)

        nt, nw = 800, 480
        cells_set: set[tuple[int, int]] = set()
        # 1. +/-pi wrap-around seam cells across velocities.
        for i in (0, 1, 2, 797, 798, 799):
            for j in range(0, nw, 12):
                cells_set.add((i, j))
        # 2. Boundary |omega| ~ 2.5 cells across all angles.
        for j in (0, 1, 478, 479):
            for i in range(0, nt, 16):
                cells_set.add((i, j))
        # 3. StayOuterCells sample (i in 362..437, j in 212..267).
        for i in range(362, 438, 4):
            for j in range(212, 268, 4):
                cells_set.add((i, j))
        # 4. Uniform interior sweep across full (800, 480) grid to exceed 1,000 cells cleanly.
        for i in range(10, nt, 32):
            for j in range(10, nw, 24):
                cells_set.add((i, j))

        cells = sorted(cells_set)
        self.assertGreaterEqual(len(cells), 1000, f"Expected >= 1,000 audited cells, got {len(cells)}")

        delta_f = float(parsed.delta)
        dt_f = float(parsed.dt)

        # Constant d = +delta, constant d = -delta, and bang-bang flipping at substep midpoints (0.025, 0.075, 0.125, 0.175).
        def _bang_pos(t: float) -> float:
            sub_idx = int((t + 0.025) / 0.05)
            return +delta_f if (sub_idx & 1) == 0 else -delta_f

        def _bang_neg(t: float) -> float:
            sub_idx = int((t + 0.025) / 0.05)
            return -delta_f if (sub_idx & 1) == 0 else +delta_f

        disturbances = (
            lambda _t: +delta_f,
            lambda _t: -delta_f,
            _bang_pos,
            _bang_neg,
        )

        # Verify all 9 torques across all >=1,000 cells on extremal corners + midpoint.
        # Use 40 RK4 steps (h_rk4 = 0.005 -> O(h^4) ~ 1e-10 error, exact within 1e-8 margin).
        checked_trajs = 0
        for cell_idx, (i, j) in enumerate(cells):
            th_lo_f = -math.pi + i * (2.0 * math.pi / nt)
            th_hi_f = -math.pi + (i + 1) * (2.0 * math.pi / nt)
            th_mid_f = 0.5 * (th_lo_f + th_hi_f)
            om_lo_f = -2.5 + j * (5.0 / nw)
            om_hi_f = -2.5 + (j + 1) * (5.0 / nw)
            om_mid_f = 0.5 * (om_lo_f + om_hi_f)

            # Rotate torque k across all 9 torques per cell, and audit ALL 9 torques on first 120 key cells
            # (seam, boundary, stay, interior) so every torque is exhaustively audited while staying fast.
            torques_to_test = range(9) if cell_idx < 120 else (cell_idx % 9,)
            th_d = cb.cell_theta_box_d(i, nt)
            om_d = cb.cell_omega_box_d(j, nw, parsed.w_max)

            for k in torques_to_test:
                u_f = float(parsed.torques[k])
                # Engine 1: plan_q30
                q_res = cb.enclose_block_plan_q30(i, i + 1, j, j + 1, nt, nw, q30_c.u_q30[k], q30_c)
                q_ib, _p_lo, _p_hi, _j_lo, _j_hi, _ist, q_et_lo, q_et_hi, q_eo_lo, q_eo_hi, q_ht_lo, q_ht_hi, q_ho_lo, q_ho_hi = q_res

                # Engine 2: picard_tm40
                tm_res = cb.enclose_ode_step_d(
                    th_d[0], th_d[1], om_d[0], om_d[1],
                    *ode_c.u_bounds_d[k], *ode_c.ud_bounds_d[k], ode_c,
                )
                t_et_lo, t_et_hi, t_eo_lo, t_eo_hi, t_ht_lo, t_ht_hi, t_ho_lo, t_ho_hi = tm_res

                # Test 4 extremal corners + midpoint for first 120 cells, and extremal diagonal corners + midpoint on all >=1000 cells.
                pts = (
                    ((th_lo_f, om_lo_f), (th_lo_f, om_hi_f), (th_hi_f, om_lo_f), (th_hi_f, om_hi_f), (th_mid_f, om_mid_f))
                    if cell_idx < 120
                    else ((th_lo_f, om_lo_f), (th_hi_f, om_hi_f), (th_mid_f, om_mid_f))
                )
                for th0, om0 in pts:
                    for d_fn in disturbances:
                        th_e, om_e, th_mn, th_mx, om_mn, om_mx = _rk4_pendulum(th0, om0, u_f, dt_f, d_fn, steps=40)
                        checked_trajs += 1

                        # picard_tm40 ALWAYS produces valid real-ODE bounds (even when |omega| > 2.5).
                        self.assertLessEqual(t_et_lo / cb.DYADIC_SCALE, th_e + 1e-8)
                        self.assertGreaterEqual(t_et_hi / cb.DYADIC_SCALE, th_e - 1e-8)
                        self.assertLessEqual(t_eo_lo / cb.DYADIC_SCALE, om_e + 1e-8)
                        self.assertGreaterEqual(t_eo_hi / cb.DYADIC_SCALE, om_e - 1e-8)
                        self.assertLessEqual(t_ht_lo / cb.DYADIC_SCALE, th_mn + 1e-8)
                        self.assertGreaterEqual(t_ht_hi / cb.DYADIC_SCALE, th_mx - 1e-8)
                        self.assertLessEqual(t_ho_lo / cb.DYADIC_SCALE, om_mn + 1e-8)
                        self.assertGreaterEqual(t_ho_hi / cb.DYADIC_SCALE, om_mx - 1e-8)

                        # plan_q30 bounds whenever not flagged OOB (or if |om_e|<=2.5, Q30 must contain or flag OOB).
                        if q_ib:
                            self.assertLessEqual(q_et_lo / cb.Q30_SCALE, th_e + 1e-8)
                            self.assertGreaterEqual(q_et_hi / cb.Q30_SCALE, th_e - 1e-8)
                            self.assertLessEqual(q_eo_lo / cb.Q30_SCALE, om_e + 1e-8)
                            self.assertGreaterEqual(q_eo_hi / cb.Q30_SCALE, om_e - 1e-8)
                            self.assertLessEqual(q_ht_lo / cb.Q30_SCALE, th_mn + 1e-8)
                            self.assertGreaterEqual(q_ht_hi / cb.Q30_SCALE, th_mx - 1e-8)
                            self.assertLessEqual(q_ho_lo / cb.Q30_SCALE, om_mn + 1e-8)
                            self.assertGreaterEqual(q_ho_hi / cb.Q30_SCALE, om_mx - 1e-8)

        self.assertGreater(checked_trajs, 20000)

    def test_05_action_bounder_4_level_soundness_chain(self) -> None:
        """exact_enum <= per_m_ibp <= interval <= box_ibp on every tested cell."""
        parsed, ok, _ = cb.parse_and_validate_spec(self.clean_legacy_spec, check_trig=False)
        self.assertTrue(ok)
        assert parsed is not None
        bounder = cb.NetworkBounder(parsed)
        nt, nw = 80, 60
        for i in (0, 10, 20, 39, 40, 55, 79):
            m_bins = cb.trig_bins_for_theta_cell(parsed, i, nt)
            b_lo, b_hi = bounder.layer0_base_bounds(m_bins)
            sc_box = bounder.sc_box_bounds(m_bins)
            for j in (0, 15, 29, 30, 45, 59):
                w_lo, w_hi = cb.omega_q_range_for_cell(parsed, j, nw)
                a_exact = set(bounder.actions_exact_discrete(m_bins, w_lo, w_hi))
                a_perm = set(bounder.actions_per_m_interval(m_bins, w_lo, w_hi))
                a_iv = set(bounder.actions_interval_box(b_lo, b_hi, w_lo, w_hi))
                a_box = set(bounder.actions_box_ibp(*sc_box, w_lo, w_hi))
                self.assertTrue(a_exact)
                self.assertTrue(a_exact.issubset(a_perm))
                self.assertTrue(a_perm.issubset(a_iv))
                self.assertTrue(a_iv.issubset(a_box))

    def test_06_plan_c0_positive_control_dual_flow_and_packed_digests(self) -> None:
        """Plan §8 C0 witness on (600, 360): passes plan_q30 & picard_tm40 with packed <BBH>/<H> digests."""
        c0_spec = _make_plan_spec(
            trig_table=self.trig_1600,
            controller=_make_plan_c0_controller(),
            n_theta=600,
            n_omega=360,
        )
        res = cb.evaluate_controller(c0_spec, flow_mode="plan_q30", include_packed_masks=True)
        vr = res["verdict_report"]
        self.assertTrue(res["ok"])
        self.assertTrue(vr["trig_table_ok"])
        self.assertEqual(res["weight_count"], 41)
        self.assertTrue(res["weight_count_ok"])
        self.assertTrue(vr["stay_covers_target_hit"])
        self.assertGreater(vr["good_cells"], 1000)
        self.assertGreater(vr["stay_inv_cells"], 660)
        # Plan §2.4: tube_from_start_cells MUST be 0 when not start_box_all_good!
        self.assertFalse(vr["start_box_all_good"])
        self.assertEqual(vr["tube_from_start_cells"], 0)
        self.assertEqual(len(res["cell_mask_bytes"]), 4 * 600 * 360)
        self.assertEqual(len(res["allowed_mask_bytes"]), 2 * 600 * 360)

        # Verify packed certificate independently in BOTH plan_q30 AND picard_tm40!
        packed_cert = {
            "n_theta": 600,
            "n_omega": 360,
            "cell_mask_bytes": res["cell_mask_bytes"],
            "allowed_mask_bytes": res["allowed_mask_bytes"],
            "verdict_report": vr,
        }
        v_q30 = cb.verify_certificate(c0_spec, packed_cert, flow_mode="plan_q30", enforce_s1_weight_limit=True)
        self.assertTrue(v_q30["ok"], f"C0 failed plan_q30 verify: {v_q30['violations'][:5]}")

        v_tm40 = cb.verify_certificate(c0_spec, packed_cert, flow_mode="picard_tm40", enforce_s1_weight_limit=True)
        self.assertTrue(v_tm40["ok"], f"C0 failed picard_tm40 cross-verify: {v_tm40['violations'][:5]}")

        # Tampered packed hash MUST fail!
        bad_hash_cert = copy.deepcopy(packed_cert)
        bad_hash_cert["verdict_report"]["cell_mask_sha256"] = "0" * 64
        v_bad = cb.verify_certificate(c0_spec, bad_hash_cert, flow_mode="plan_q30")
        self.assertFalse(v_bad["ok"])
        self.assertIn("CELL_MASK_SHA256_MISMATCH", v_bad["violation_codes"])

        # Nonzero tube_from_start_cells when start_box_all_good=False MUST fail!
        bad_tube_cert = copy.deepcopy(packed_cert)
        bad_tube_cert["verdict_report"]["tube_from_start_cells"] = 42
        v_tube = cb.verify_certificate(c0_spec, bad_tube_cert, flow_mode="plan_q30")
        self.assertFalse(v_tube["ok"])
        self.assertIn("TUBE_FROM_START_NONZERO_WHEN_NOT_ALL_GOOD", v_tube["violation_codes"])

    def test_07_weight_count_5001_limit_and_empty_cells_handling(self) -> None:
        """Enforce S1_MAX_WEIGHTS=5001, declared weight_count parity, and clean empty `cells: []`."""
        # [3, 64, 64, 9] -> exact 5,001 weights (allowed!).
        ctrl_5001 = {
            "kind": "mlp_q411",
            "ibp_mode": "box_ibp",
            "q_shift": 11,
            "weight_count": 5001,
            "payload": {
                "W1": [[0, 0, 0] for _ in range(64)],
                "b1": [0] * 64,
                "W2": [[0] * 64 for _ in range(64)],
                "b2": [0] * 64,
                "W3": [[0] * 64 for _ in range(9)],
                "b3": [0] * 9,
            },
        }
        spec_5001 = _make_plan_spec(trig_table=self.trig_400, controller=ctrl_5001, n_theta=40, n_omega=24)
        parsed_5001, ok, _ = cb.parse_and_validate_spec(spec_5001, check_trig=False)
        self.assertTrue(ok)
        assert parsed_5001 is not None
        self.assertEqual(parsed_5001.weight_count, 5001)
        self.assertEqual(parsed_5001.controller_bytes, 10002)

        # Clean empty `cells: []` MUST pass when require_start_box=False and require_stay_covers_goal=False!
        empty_cert = {
            "schema": cb.SCHEMA_CERT,
            "n_theta": 40,
            "n_omega": 24,
            "start_box_all_good": False,
            "stay_invariant_covers_goal": False,
            "cells": [],
        }
        v_empty = cb.verify_certificate(
            spec_5001,
            empty_cert,
            flow_mode="plan_q30",
            require_start_box=False,
            require_stay_covers_goal=False,
            enforce_s1_weight_limit=True,
        )
        self.assertTrue(v_empty["ok"], f"Valid empty cert should pass: {v_empty['violations']}")
        self.assertEqual(v_empty["checked_cells"], 0)

        # Empty `cells: []` MUST still fail if start_box or stay_covers_goal is required!
        v_empty_req = cb.verify_certificate(
            spec_5001, empty_cert, flow_mode="plan_q30", require_start_box=True
        )
        self.assertFalse(v_empty_req["ok"])
        self.assertIn("START_CELL_UNCERTIFIED", v_empty_req["violation_codes"])

        # [3, 65, 64, 9] -> 5,069 > 5,001 weights -> rejected under enforce_s1_weight_limit=True!
        ctrl_over = copy.deepcopy(ctrl_5001)
        ctrl_over["payload"]["W1"].append([0, 0, 0])
        ctrl_over["payload"]["b1"].append(0)
        for row in ctrl_over["payload"]["W2"]:
            row.append(0)
        ctrl_over["weight_count"] = 5069
        spec_over = _make_plan_spec(trig_table=self.trig_400, controller=ctrl_over, n_theta=40, n_omega=24)
        v_over = cb.verify_certificate(spec_over, empty_cert, flow_mode="plan_q30", enforce_s1_weight_limit=True)
        self.assertFalse(v_over["ok"])
        self.assertIn("WEIGHT_LIMIT_EXCEEDED", v_over["violation_codes"])

        # Mismatched declared weight_count rejected!
        ctrl_mismatch = copy.deepcopy(ctrl_5001)
        ctrl_mismatch["weight_count"] = 4999
        spec_mm = _make_plan_spec(trig_table=self.trig_400, controller=ctrl_mismatch, n_theta=40, n_omega=24)
        v_mm = cb.verify_certificate(spec_mm, empty_cert, flow_mode="plan_q30")
        self.assertFalse(v_mm["ok"])
        self.assertIn("CONTROLLER_METADATA_MISMATCH", v_mm["violation_codes"])

    def test_08_all_four_s2_competitor_controller_kinds(self) -> None:
        """Independently evaluate & verify all 4 Plan §4 S2 competitor kinds (`hand_energy`, `full_lut`, `coarse_lut`, `decision_tree`)."""
        nt, nw = 40, 24

        # 1. hand_energy (Astrom-Furuta style)
        ctrl_he = {
            "kind": "hand_energy",
            "q_shift": 11,
            "payload": {
                "c_catch_num": 9, "c_catch_den": 10,
                "w_catch_num": 1, "w_catch_den": 2,
                "e_catch_num": 2, "e_catch_den": 1,
                "kp_num": 2, "kp_den": 1,
                "kd_num": 8, "kd_den": 5,
                "c_kick_num": 95, "c_kick_den": 100,
                "w_kick_num": 1, "w_kick_den": 10,
                "kick_action": 8,
                "ke_num": 1, "ke_den": 1,
                "e_ref_num": 0, "e_ref_den": 1,
                "pump_mode": "sign",
            },
        }
        spec_he = _make_plan_spec(trig_table=self.trig_400, controller=ctrl_he, n_theta=nt, n_omega=nw)
        res_he = cb.evaluate_controller(spec_he, flow_mode="plan_q30")
        self.assertTrue(res_he["ok"])
        self.assertEqual(res_he["controller_kind"], "hand_energy")
        # Hanging-still cell (0, 12) has c ~ -1, w ~ 0 -> rest kick outputs action 8!
        self.assertIn(8, res_he["allowed_actions"][0][12])
        self.assertEqual(res_he["total_bytes_incl_trig"], res_he["controller_bytes"] + 4 * 400)

        # 2. full_lut (both fair sensor-rounded and zero-noise oracle)
        lut_actions = [[(i + j) % 9 for j in range(nw)] for i in range(nt)]
        ctrl_flut_fair = {
            "kind": "full_lut",
            "q_shift": 11,
            "payload": {"n_theta": nt, "n_omega": nw, "actions": lut_actions, "sensor_rounded": True},
        }
        spec_flut_fair = _make_plan_spec(trig_table=self.trig_400, controller=ctrl_flut_fair, n_theta=nt, n_omega=nw)
        res_ff = cb.evaluate_controller(spec_flut_fair, flow_mode="plan_q30")
        self.assertTrue(res_ff["ok"])
        self.assertEqual(res_ff["total_bytes_incl_trig"], res_ff["controller_bytes"])  # 0 trig bytes!
        self.assertGreater(res_ff["stats"]["multi_action_cells"], 0)

        ctrl_flut_oracle = {
            "kind": "full_lut",
            "q_shift": 11,
            "payload": {"n_theta": nt, "n_omega": nw, "actions": lut_actions, "oracle": True},
        }
        spec_flut_oracle = _make_plan_spec(trig_table=self.trig_400, controller=ctrl_flut_oracle, n_theta=nt, n_omega=nw)
        res_fo = cb.evaluate_controller(spec_flut_oracle, flow_mode="plan_q30")
        self.assertTrue(res_fo["ok"])
        self.assertEqual(res_fo["stats"]["multi_action_cells"], 0)
        self.assertEqual(res_fo["allowed_actions"][5][7], ((5 + 7) % 9,))

        # 3. coarse_lut (packed 4-bit nibbles + mirror_half symmetry!)
        # 10 x 6 coarse LUT stored as theta-half 5 x 6 = 30 nibbles = 15 bytes.
        half_vals = [((ci + cj) % 9) for ci in range(5) for cj in range(6)]
        packed = bytearray()
        for idx in range(0, len(half_vals), 2):
            lo_n = half_vals[idx]
            hi_n = half_vals[idx + 1] if idx + 1 < len(half_vals) else 0
            packed.append(lo_n | (hi_n << 4))
        ctrl_clut = {
            "kind": "coarse_lut",
            "q_shift": 11,
            "payload": {
                "c_theta": 10,
                "c_omega": 6,
                "mirror_half": True,
                "mirror_axis": "theta",
                "bits_per_entry": 4,
                "packed_hex": packed.hex(),
            },
        }
        spec_clut = _make_plan_spec(trig_table=self.trig_400, controller=ctrl_clut, n_theta=nt, n_omega=nw)
        res_clut = cb.evaluate_controller(spec_clut, flow_mode="plan_q30")
        self.assertTrue(res_clut["ok"])
        self.assertEqual(res_clut["controller_bytes"], 15)
        self.assertEqual(res_clut["total_bytes_incl_trig"], 15)
        # Check mirror symmetry between interior cell (2, 2) and mirrored (37, 21)!
        a_left = res_clut["allowed_actions"][2][2]
        a_right = res_clut["allowed_actions"][nt - 1 - 2][nw - 1 - 2]
        self.assertEqual(a_right, tuple(sorted(8 - k for k in a_left)))

        # 4. decision_tree (splits on s_q and w_q; verify exact match to brute-force point enumeration!)
        ctrl_tree = {
            "kind": "decision_tree",
            "q_shift": 11,
            "payload": {
                "nodes": [
                    {"feature": "s_q", "threshold": 0, "left": 1, "right": 2},
                    {"feature": "w_q", "threshold": 0, "left": 3, "right": 4},
                    {"feature": "w_q", "threshold": 100, "left": 5, "right": 6},
                    {"action": 8},
                    {"action": 5},
                    {"action": 3},
                    {"action": 0},
                ]
            },
        }
        spec_tree = _make_plan_spec(trig_table=self.trig_400, controller=ctrl_tree, n_theta=nt, n_omega=nw)
        res_tree = cb.evaluate_controller(spec_tree, flow_mode="plan_q30", include_packed_masks=True)
        self.assertTrue(res_tree["ok"])
        self.assertEqual(res_tree["total_bytes_incl_trig"], res_tree["controller_bytes"] + 4 * 400)
        # Verify packed cert round-trip on decision_tree!
        tree_cert = {
            "n_theta": nt,
            "n_omega": nw,
            "cell_mask_bytes": res_tree["cell_mask_bytes"],
            "allowed_mask_bytes": res_tree["allowed_mask_bytes"],
            "verdict_report": res_tree["verdict_report"],
        }
        v_tree = cb.verify_certificate(spec_tree, tree_cert, flow_mode="plan_q30")
        self.assertTrue(v_tree["ok"], f"decision_tree cert failed verify: {v_tree['violations']}")

    def test_09_positive_control_full_swingup_and_stay_legacy_schema(self) -> None:
        """Full swing-up from hanging still + stay invariant + valid +pi->-pi wrap on legacy `model`+`network` schema."""
        res = self.clean_legacy_grid
        self.assertTrue(res["ok"])
        self.assertTrue(res["trig_table_ok"])
        self.assertTrue(res["start_box_all_good"])
        self.assertTrue(res["stay_invariant_covers_goal"])
        self.assertTrue(res["reachable_from_start_in_bounds"])
        self.assertTrue(res["reachable_from_start_all_good_or_stay"])
        self.assertTrue(res["reachable_to_goal_all_good"])
        self.assertGreater(res["tube_from_start_cells"], 0)
        self.assertEqual(res["tube_from_start_cells"], res["reachable_to_goal_count"])

        ver = cb.verify_certificate(
            self.clean_legacy_spec,
            self.clean_legacy_cert,
            flow_mode="picard_tm40",
            require_start_box=True,
            require_stay_covers_goal=True,
        )
        self.assertTrue(ver["ok"], f"Clean legacy positive control failed: {ver['violations'][:5]}")

        # Verify valid +pi -> -pi seam wrap occurs on certified start cells.
        nt, nw = 80, 60
        seam_wrap_seen = any(
            ib and 0 in cb.expand_wrapped_i_indices(ilo, ihi, nt)
            for (si, sj) in res["start_cells"]
            if si == nt - 1
            for _k, ib, ilo, ihi, _jlo, _jhi, _ist in res["transitions_flat"][si * nw + sj]
        )
        self.assertTrue(seam_wrap_seen)

    # -----------------------------------------------------------------------
    # Critic Cheat Negative Controls C1-C6
    # -----------------------------------------------------------------------

    def test_10_neg_control_c1_out_of_box_transition_rejected(self) -> None:
        """C1: out-of-box transition exiting [-w_max, w_max] MUST fail in BOTH plan_q30 & picard_tm40."""
        spec_oob = _make_constant_logits_plan_spec(self.trig_400, [0, 0, 0, 0, 0, 0, 0, 0, 10], 40, 24)
        for fm in ("plan_q30", "picard_tm40"):
            res = cb.check_grid(spec_oob, 40, 24, flow_mode=fm, include_transitions=False)
            self.assertTrue(res["ok"])
            self.assertFalse(res["good"][30][23])
            self.assertGreater(res["stats"]["oob_transitions"], 0)

            cheat_cert = {
                "n_theta": 40,
                "n_omega": 24,
                "cells": [
                    {
                        "i": 30,
                        "j": 23,
                        "actions": [8],
                        "rank": 1,
                        "in_stay": False,
                        "transitions": {
                            "8": {
                                "in_bounds": True,
                                "i_wrapped": [31, 32],
                                "j_lo": 23,
                                "j_hi": 23,
                                "inter_sample_in_stay": False,
                            }
                        },
                    }
                ],
            }
            ver = cb.verify_certificate(spec_oob, cheat_cert, flow_mode=fm)
            self.assertFalse(ver["ok"])
            self.assertIn("TRANSITION_OUT_OF_BOUNDS", ver["violation_codes"])

    def test_11_neg_control_c2_self_loop_and_cycle_rejected(self) -> None:
        """C2: self-loop and non-decreasing rank cycle MUST fail in BOTH plan_q30 & picard_tm40."""
        spec_zero = _make_constant_logits_plan_spec(self.trig_400, [0, 0, 0, 0, 10, 0, 0, 0, 0], 48, 40)
        for fm in ("plan_q30", "picard_tm40"):
            res = cb.check_grid(spec_zero, 48, 40, flow_mode=fm, include_transitions=False)
            self.assertFalse(res["good"][0][20])

            cheat_loop = {
                "n_theta": 48,
                "n_omega": 40,
                "cells": [
                    {"i": 0, "j": 20, "actions": [4], "rank": 1, "in_stay": False},
                    {"i": 0, "j": 19, "actions": [4], "rank": 1, "in_stay": False},
                    {"i": 47, "j": 20, "actions": [4], "rank": 1, "in_stay": False},
                    {"i": 47, "j": 19, "actions": [4], "rank": 1, "in_stay": False},
                ],
            }
            ver_loop = cb.verify_certificate(spec_zero, cheat_loop, flow_mode=fm)
            self.assertFalse(ver_loop["ok"])
            self.assertIn("RANK_SELF_LOOP_OR_CYCLE", ver_loop["violation_codes"])

        cheat_cycle = copy.deepcopy(self.clean_legacy_cert)
        for c_obj in cheat_cycle["cells"]:
            if c_obj["rank"] is not None and c_obj["rank"] >= 5:
                c_obj["rank"] = 1
                break
        ver_cycle = cb.verify_certificate(self.clean_legacy_spec, cheat_cycle, flow_mode="picard_tm40")
        self.assertFalse(ver_cycle["ok"])
        self.assertIn("RANK_NOT_DECREASING", ver_cycle["violation_codes"])

    def test_12_neg_control_c3_wrap_around_seam_fault_and_valid_wrap_pass(self) -> None:
        """C3: dropping wrapped +/-pi seam targets MUST fail; valid wrap passes."""
        S = cb.DYADIC_SCALE
        ib_p, ilo_p, ihi_p, _, _ = cb.map_endpoint_box_to_cells(
            round(3.13 * S), round(3.16 * S), 0, 0, 40, 24, Fraction(5, 2)
        )
        self.assertTrue(ib_p)
        self.assertEqual(cb.expand_wrapped_i_indices(ilo_p, ihi_p, 40), (0, 39))

        ib_m, ilo_m, ihi_m, _, _ = cb.map_endpoint_box_to_cells(
            round(-3.16 * S), round(-3.13 * S), 0, 0, 40, 24, Fraction(5, 2)
        )
        self.assertTrue(ib_m)
        self.assertEqual(cb.expand_wrapped_i_indices(ilo_m, ihi_m, 40), (0, 39))

        # Drop wrapped i=0 from transitions on clean_legacy_cert.
        nt = self.clean_legacy_cert["n_theta"]
        seam_cell = None
        for c_obj in self.clean_legacy_cert["cells"]:
            if c_obj["i"] == nt - 1 and c_obj.get("transitions"):
                for k_str, t_obj in c_obj["transitions"].items():
                    if t_obj.get("in_bounds") and 0 in t_obj.get("i_wrapped", []):
                        seam_cell = (c_obj["i"], c_obj["j"], k_str)
                        break
            if seam_cell is not None:
                break
        assert seam_cell is not None
        si, sj, sk = seam_cell

        cheat_drop = copy.deepcopy(self.clean_legacy_cert)
        for c_obj in cheat_drop["cells"]:
            if c_obj["i"] == si and c_obj["j"] == sj:
                c_obj["transitions"][sk]["i_wrapped"] = [
                    v for v in c_obj["transitions"][sk]["i_wrapped"] if v != 0
                ]
                break
        ver_drop = cb.verify_certificate(self.clean_legacy_spec, cheat_drop, flow_mode="picard_tm40")
        self.assertFalse(ver_drop["ok"])
        self.assertIn("WRAP_AROUND_SEAM_VIOLATION", ver_drop["violation_codes"])
        self.assertIn("TRANSITION_CELL_MISSING", ver_drop["violation_codes"])

        cheat_uncert = copy.deepcopy(self.clean_legacy_cert)
        for c_obj in cheat_uncert["cells"]:
            c_obj.pop("transitions", None)
        cheat_uncert["cells"] = [c for c in cheat_uncert["cells"] if c["i"] != 0]
        ver_uncert = cb.verify_certificate(self.clean_legacy_spec, cheat_uncert, flow_mode="picard_tm40")
        self.assertFalse(ver_uncert["ok"])
        self.assertIn("WRAP_AROUND_SEAM_VIOLATION", ver_uncert["violation_codes"])

    def test_13_neg_control_c4_exact_tie_and_boundary_tie(self) -> None:
        """C4: exact logit tie and single-point boundary tie honor `smallest_index` across all modes."""
        spec_tie = _make_constant_logits_plan_spec(self.trig_400, [5, 0, 0, 0, 0, 0, 0, 0, 5], 40, 24)
        parsed, ok, _ = cb.parse_and_validate_spec(spec_tie, check_trig=False)
        self.assertTrue(ok)
        assert parsed is not None
        self.assertEqual(cb.infer_q411_exact(parsed, 0, _Q11, 0), 0)

        bnd = cb.NetworkBounder(parsed)
        mb = cb.trig_bins_for_theta_cell(parsed, 10, 40)
        blo, bhi = bnd.layer0_base_bounds(mb)
        scb = bnd.sc_box_bounds(mb)
        wlo, whi = cb.omega_q_range_for_cell(parsed, 0, 24)
        for mode in ("box_ibp", "per_m_ibp", "exact_enum", "interval", "hybrid"):
            self.assertEqual(bnd.allowed_actions(mb, blo, bhi, wlo, whi, mode=mode, sc_box=scb), (0,))

        # Wrong tie-break claiming action 8 wins MUST fail!
        cheat_tie = {
            "n_theta": 40,
            "n_omega": 24,
            "cells": [{"i": 10, "j": 0, "actions": [8], "rank": 1, "in_stay": False}],
        }
        ver = cb.verify_certificate(spec_tie, cheat_tie, flow_mode="plan_q30")
        self.assertFalse(ver["ok"])
        self.assertIn("MISSING_ALLOWED_ACTION", ver["violation_codes"])
        self.assertIn("TRANSITION_OUT_OF_BOUNDS", ver["violation_codes"])

        # Single-point boundary tie at w_q = 0: y[2]=0, y[6]=ReLU(w_q) -> both {2, 6} MUST be kept!
        bdy_ctrl = {
            "kind": "mlp_q411",
            "ibp_mode": "box_ibp",
            "q_shift": 11,
            "payload": {
                "W1": [[0, 0, _Q11]],
                "b1": [0],
                "W2": [[_Q11]],
                "b2": [0],
                "W3": [[0], [0], [0], [0], [0], [0], [1], [0], [0]],
                "b3": [-100, -100, 0, -100, -100, -100, 0, -100, -100],
            },
        }
        spec_bdy = _make_plan_spec(trig_table=self.trig_400, controller=bdy_ctrl, n_theta=40, n_omega=24)
        pb, ok_b, _ = cb.parse_and_validate_spec(spec_bdy, check_trig=False)
        self.assertTrue(ok_b)
        assert pb is not None
        bb = cb.NetworkBounder(pb)
        mb2 = cb.trig_bins_for_theta_cell(pb, 20, 40)
        blo2, bhi2 = bb.layer0_base_bounds(mb2)
        scb2 = bb.sc_box_bounds(mb2)
        wlo2, whi2 = cb.omega_q_range_for_cell(pb, 12, 24)
        for mode in ("box_ibp", "per_m_ibp", "exact_enum", "interval", "hybrid"):
            self.assertEqual(bb.allowed_actions(mb2, blo2, bhi2, wlo2, whi2, mode=mode, sc_box=scb2), (2, 6))

    def test_14_neg_control_c6_tampered_weight_and_1lsb_margin_witness(self) -> None:
        """C6a (hash mismatch + forged-hash action mismatch) and C6b (exact 1-LSB margin flip witness)."""
        # C6a: 1-LSB weight tamper caught via spec_sha256 AND via forged-hash re-evaluation.
        tampered = copy.deepcopy(self.clean_legacy_spec)
        tampered["network"]["layers"][2]["W"][0][0] += 1
        v_1lsb = cb.verify_certificate(tampered, self.clean_legacy_cert, flow_mode="picard_tm40")
        self.assertFalse(v_1lsb["ok"])
        self.assertIn("SPEC_SHA256_MISMATCH", v_1lsb["violation_codes"])

        tampered_forged = copy.deepcopy(self.clean_legacy_spec)
        tampered_forged["network"]["layers"][2]["W"][8][4] = -tampered_forged["network"]["layers"][2]["W"][8][4]
        forged_cert = copy.deepcopy(self.clean_legacy_cert)
        forged_cert["spec_sha256"] = cb.canonical_spec_sha256(tampered_forged)
        v_forged = cb.verify_certificate(tampered_forged, forged_cert, flow_mode="picard_tm40")
        self.assertFalse(v_forged["ok"])
        self.assertNotIn("SPEC_SHA256_MISMATCH", v_forged["violation_codes"])
        self.assertIn("MISSING_ALLOWED_ACTION", v_forged["violation_codes"])

        # C6b: Exact 1-LSB-margin synthetic witness (b3[8]=1 vs b3[0]=0 -> action 8 wins by 1 LSB;
        # subtracting 1 LSB from b3[8] creates exact tie b3[8]=b3[0]=0 where smallest_index flips to action 0!).
        ctrl_1lsb = {
            "kind": "mlp_q411",
            "ibp_mode": "box_ibp",
            "q_shift": 11,
            "payload": {
                "W1": [[0, 0, 0], [0, 0, 0]],
                "b1": [0, 0],
                "W2": [[0, 0], [0, 0]],
                "b2": [0, 0],
                "W3": [[0, 0] for _ in range(9)],
                "b3": [0, -10, -10, -10, -10, -10, -10, -10, 1],
            },
        }
        spec_clean_1lsb = _make_plan_spec(trig_table=self.trig_400, controller=ctrl_1lsb, n_theta=40, n_omega=24)
        p1, _, _ = cb.parse_and_validate_spec(spec_clean_1lsb, check_trig=False)
        assert p1 is not None
        b1 = cb.NetworkBounder(p1)
        mb = cb.trig_bins_for_theta_cell(p1, 10, 40)
        scb = b1.sc_box_bounds(mb)
        wlo, whi = cb.omega_q_range_for_cell(p1, 12, 24)
        self.assertEqual(b1.actions_box_ibp(*scb, wlo, whi), (8,))

        spec_tamp_1lsb = copy.deepcopy(spec_clean_1lsb)
        spec_tamp_1lsb["controller"]["payload"]["b3"][8] -= 1
        p2, _, _ = cb.parse_and_validate_spec(spec_tamp_1lsb, check_trig=False)
        assert p2 is not None
        b2 = cb.NetworkBounder(p2)
        self.assertEqual(b2.actions_box_ibp(*b2.sc_box_bounds(mb), wlo, whi), (0,))

    def test_15_inter_sample_stay_violation_and_false_goal_rank_rejected(self) -> None:
        """Continuous-time inter-sample stay exit and false rank=0 outside goal MUST fail in both flow modes."""
        spec_push = _make_constant_logits_plan_spec(self.trig_400, [0, 0, 0, 0, 0, 0, 0, 0, 10], 200, 120)
        parsed, ok, _ = cb.parse_and_validate_spec(spec_push, check_trig=False)
        self.assertTrue(ok)
        assert parsed is not None
        regions = cb.classify_grid_regions(parsed, 200, 120)
        corner = max(regions["stay_inner"])
        cheat_stay = {
            "n_theta": 200,
            "n_omega": 120,
            "cells": [{"i": corner[0], "j": corner[1], "actions": [8], "rank": 0, "in_stay": True}],
        }
        for fm in ("plan_q30", "picard_tm40"):
            ver = cb.verify_certificate(spec_push, cheat_stay, flow_mode=fm)
            self.assertFalse(ver["ok"])
            self.assertIn("INTER_SAMPLE_STAY_VIOLATION", ver["violation_codes"])
            self.assertIn("GOAL_RANK_INVALID", ver["violation_codes"])

    def test_16_flat_spec_py_format_and_s2_schema_parity(self) -> None:
        """Checker B natively reads flat `spec.py` specs (`q411_mlp`, `hand`, `table`, `small_table`, `tree`) fail-closed."""
        nt, nw = 40, 24
        sin_t = list(self.trig_400["sin_q"])
        cos_t = list(self.trig_400["cos_q"])

        def _flat(ctrl: dict, **extra) -> dict:
            d = {
                "schema": "r9-swing-pendulum-v1",
                "n_theta": nt,
                "n_omega": nw,
                "delta_num": 1,
                "delta_den": 200,
                "m_trig": 400,
                "rho_theta_num": 1,
                "rho_theta_den": 2048,
                "rho_omega_num": 1,
                "rho_omega_den": 2048,
                "require_s1_weight_cap": False,
                "sin_table": list(sin_t),
                "cos_table": list(cos_t),
                "controller": ctrl,
            }
            d.update(extra)
            return d

        # 1. q411_mlp alias with weights/biases/dims
        mlp_ctrl = {
            "kind": "q411_mlp",
            "ibp_mode": "box_ibp",
            "dims": [3, 2, 9],
            "weights": [
                [[2048, 0, 0], [-2048, 0, 0]],
                [[(k - 4) * 100, -(k - 4) * 100] for k in range(9)],
            ],
            "biases": [[0, 0], [0] * 9],
        }
        res_mlp = cb.evaluate_controller(_flat(mlp_ctrl), flow_mode="plan_q30")
        self.assertTrue(res_mlp["ok"])
        self.assertEqual(res_mlp["controller_kind"], "mlp_q411")
        self.assertEqual(res_mlp["weight_count"], 35)

        # 2. table with direct_cell_index=True (oracle) vs direct_cell_index=False (fair)
        flat_acts = [(i * 7 + j * 3) % 9 for i in range(nt) for j in range(nw)]
        res_oracle = cb.evaluate_controller(
            _flat({"kind": "table", "n_theta": nt, "n_omega": nw, "actions": flat_acts, "direct_cell_index": True}),
            flow_mode="plan_q30",
        )
        self.assertTrue(res_oracle["ok"])
        self.assertEqual(res_oracle["stats"]["multi_action_cells"], 0)
        self.assertEqual(res_oracle["allowed_actions"][5][7], ((5 * 7 + 7 * 3) % 9,))

        res_fair = cb.evaluate_controller(
            _flat({"kind": "table", "n_theta": nt, "n_omega": nw, "actions": flat_acts, "direct_cell_index": False}),
            flow_mode="plan_q30",
        )
        self.assertTrue(res_fair["ok"])
        self.assertGreater(res_fair["stats"]["multi_action_cells"], 0)

        # 3. small_table (non-divisor grid 15x11)
        st_acts = [(ti * 5 + tj) % 9 for ti in range(15) for tj in range(11)]
        res_st = cb.evaluate_controller(
            _flat({"kind": "small_table", "n_theta": 15, "n_omega": 11, "actions": st_acts}),
            flow_mode="plan_q30",
        )
        self.assertTrue(res_st["ok"])
        self.assertEqual(res_st["controller_kind"], "coarse_lut")

        # 4. tree with spec.py integer features (0=s_q, 1=c_q, 2=w_q), non-zero root, and unclamped w_q=+/-2049!
        tree_ctrl = {
            "kind": "tree",
            "root": 1,
            "nodes": [
                {"action": 4},  # idx 0 (leaf, not root!)
                {"feature": 2, "threshold": 2048, "left": 2, "right": 3},  # root=1: w_q <= 2048
                {"feature": 1, "threshold": 0, "left": 4, "right": 5},     # c_q <= 0
                {"action": 8},  # w_q > 2048 (only reachable via unclamped w_q = 2049!)
                {"feature": 0, "threshold": 0, "left": 6, "right": 0},     # s_q <= 0
                {"action": 5},
                {"action": 1},
            ],
        }
        res_tree = cb.evaluate_controller(_flat(tree_ctrl), flow_mode="plan_q30")
        self.assertTrue(res_tree["ok"])
        self.assertEqual(res_tree["controller_kind"], "decision_tree")
        # Top row j=nw-1 reaches unclamped w_q=2049 -> MUST include action 8!
        self.assertIn(8, res_tree["allowed_actions"][20][nw - 1])
        # Interior row j=12 never reaches w_q=2049 -> MUST NOT include action 8!
        self.assertNotIn(8, res_tree["allowed_actions"][20][12])
        # Upright cell i=20 has c_q > 0 -> must select action 5 on j=12!
        self.assertEqual(res_tree["allowed_actions"][20][12], (5,))

        # 5. hand with spec.py exact integer payload + unclamped w_q=+/-2049 boundary!
        hand_ctrl = {
            "kind": "hand",
            "c_catch": 1924,
            "w_catch_max": 655,
            "kp_s": 220,
            "kd_w": 400,
            "catch_thresholds": [-71680, -51200, -30720, -10240, 10240, 30720, 51200, 71680],
            "e_cos_coeff": 655,
            "e_band": 15000,
            "pump_hi_action": 8,
            "pump_lo_action": 0,
            "coast_action": 4,
            "brake_hi_action": 8,
            "brake_lo_action": 0,
        }
        res_hand = cb.evaluate_controller(_flat(hand_ctrl), flow_mode="plan_q30")
        self.assertTrue(res_hand["ok"])
        self.assertEqual(res_hand["controller_kind"], "hand_energy")
        # Hanging cell (0, 12) has c_q ~ -2048 -> low energy -> pumping (actions 0 and/or 8).
        self.assertTrue(set(res_hand["allowed_actions"][0][12]).issubset({0, 8}))

        # 6. Fail-closed checks on flat specs
        bad_trig_flat = _flat(hand_ctrl)
        bad_trig_flat["sin_table"][200] += 2
        res_bt = cb.evaluate_controller(bad_trig_flat, flow_mode="plan_q30")
        self.assertFalse(res_bt["ok"])
        self.assertFalse(res_bt["trig_table_ok"])
        self.assertIn("TRIG_TABLE_ENTRY_OUT_OF_TOLERANCE", res_bt["violation_codes"])

        bad_tree_feat = _flat({"kind": "tree", "root": 0, "nodes": [{"feature": 3, "threshold": 0, "left": 1, "right": 1}, {"action": 4}]})
        res_bf = cb.evaluate_controller(bad_tree_feat, flow_mode="plan_q30")
        self.assertFalse(res_bf["ok"])
        self.assertIn("NETWORK_INVALID", res_bf["violation_codes"])

        bad_hand_th = dict(hand_ctrl)
        bad_hand_th["catch_thresholds"] = [0, -1, 1, 2, 3, 4, 5, 6]
        res_bh = cb.evaluate_controller(_flat(bad_hand_th), flow_mode="plan_q30")
        self.assertFalse(res_bh["ok"])
        self.assertIn("NETWORK_INVALID", res_bh["violation_codes"])


if __name__ == "__main__":
    unittest.main()
