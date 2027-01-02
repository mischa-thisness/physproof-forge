"""Standalone unit tests, positive controls, trajectory containment checks, and
all 6 mandatory critic-cheat negative controls for Checker B (`exact_check_b`).
"""
from __future__ import annotations

import ast
import copy
from fractions import Fraction
import math
from pathlib import Path
import sys
import unittest

from control.r9_swing import exact_check_b as cb


# ---------------------------------------------------------------------------
# Helpers: Analytical Q4.11 Spec Builders & High-Precision RK4 Reference
# ---------------------------------------------------------------------------

_Q11 = 1 << 11  # 2048


def _rk4_pendulum(
    theta0: float,
    omega0: float,
    u: float,
    dt: float,
    disturbance_fn,
    steps: int = 200,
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


def _make_cruise_pd_spec(
    *,
    trig_table: dict,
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
    rho_theta_q11: int = 1,
    rho_omega_q11: int = 1,
) -> dict:
    """Build a valid `r9-swing-pendulum-v1` spec with a 3-layer Q4.11 `[3,6,6,9]` MLP.

    Outside the top (`cos(theta) < c_th`), the clamped-ramp ReLU feature
    `ReLU(8*(c_th - cos)) - ReLU(8*(c_th - cos) - 1)` adds `+kd * w_ref` so the
    pendulum lifts monotonically from hanging still (`theta = +-pi`, crossing
    the `+pi -> -pi` wrap-around seam) into the upright PD stabilization basin.
    """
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
            "m_trig": trig_table["m_trig"],
            "rho_theta_q11": rho_theta_q11,
            "rho_omega_q11": rho_omega_q11,
        },
        "trig_table": copy.deepcopy(trig_table),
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


def _make_default_r9_pd_spec(trig_table_1600: dict, kp: float = 2.0, kd: float = 1.6) -> dict:
    """Build a spec with verbatim default `r9-swing-pendulum-v1` physics constants."""
    torques_num = [-4, -3, -2, -1, 0, 1, 2, 3, 4]
    W0 = [
        [_Q11, 0, 0],
        [-_Q11, 0, 0],
        [0, _Q11, 0],
        [0, -_Q11, 0],
        [0, 0, _Q11],
        [0, 0, -_Q11],
    ]
    b0 = [0] * 6
    W1 = [[_Q11 if r == c else 0 for c in range(6)] for r in range(6)]
    b1 = [0] * 6
    W2 = []
    b2 = []
    for tn in torques_num:
        u = tn * 0.1
        ws = round(_Q11 * 10.0 * u * (-kp))
        ww = round(_Q11 * 10.0 * u * (-kd * 2.5))
        bias = round(_Q11 * (-5.0 * u * u))
        W2.append([ws, -ws, 0, 0, ww, -ww])
        b2.append(bias)

    return {
        "schema": "r9-swing-pendulum-v1",
        "model": {
            "dt_num": 1,
            "dt_den": 5,
            "u_scale_num": 1,
            "u_scale_den": 10,
            "torques_num": torques_num,
            "w_max_num": 5,
            "w_max_den": 2,
            "goal_theta_num": 3,
            "goal_theta_den": 20,
            "goal_omega_num": 3,
            "goal_omega_den": 20,
            "stay_theta_num": 3,
            "stay_theta_den": 10,
            "stay_omega_num": 3,
            "stay_omega_den": 10,
            "start_theta_num": 1,
            "start_theta_den": 20,
            "start_omega_num": 1,
            "start_omega_den": 20,
            "delta_num": 1,
            "delta_den": 200,
            "q_shift": 11,
            "m_trig": 1600,
            "rho_theta_q11": 1,
            "rho_omega_q11": 1,
        },
        "trig_table": copy.deepcopy(trig_table_1600),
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


def _make_constant_logits_spec(trig_table: dict, output_biases: list[int]) -> dict:
    """Build a valid 3-layer Q4.11 `[3, 2, 2, 9]` network with exact constant logits `b << 11`."""
    return {
        "schema": "r9-swing-pendulum-v1",
        "model": {
            "dt_num": 1,
            "dt_den": 5,
            "u_scale_num": 1,
            "u_scale_den": 10,
            "torques_num": [-4, -3, -2, -1, 0, 1, 2, 3, 4],
            "w_max_num": 5,
            "w_max_den": 2,
            "goal_theta_num": 3,
            "goal_theta_den": 20,
            "goal_omega_num": 3,
            "goal_omega_den": 20,
            "stay_theta_num": 3,
            "stay_theta_den": 10,
            "stay_omega_num": 3,
            "stay_omega_den": 10,
            "start_theta_num": 1,
            "start_theta_den": 20,
            "start_omega_num": 1,
            "start_omega_den": 20,
            "delta_num": 1,
            "delta_den": 200,
            "q_shift": 11,
            "m_trig": trig_table["m_trig"],
            "rho_theta_q11": 1,
            "rho_omega_q11": 1,
        },
        "trig_table": copy.deepcopy(trig_table),
        "network": {
            "q_shift": 11,
            "dims": [3, 2, 2, 9],
            "layers": [
                {"W": [[0, 0, 0], [0, 0, 0]], "b": [0, 0]},
                {"W": [[0, 0], [0, 0]], "b": [0, 0]},
                {"W": [[0, 0] for _ in range(9)], "b": list(output_biases)},
            ],
            "tie_break": "smallest_index",
            "mirror_symmetric": False,
        },
    }


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------


class TestCheckerBStandaloneAndMath(unittest.TestCase):
    """Independence, stdlib purity, exact arithmetic, trig, and ODE containment tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.trig_400 = cb.build_exact_trig_table(400, 11)
        cls.trig_1600 = cb.build_exact_trig_table(1600, 11)
        cls.clean_spec = _make_cruise_pd_spec(trig_table=cls.trig_400)
        cls.clean_grid = cb.check_grid(cls.clean_spec, 80, 60, include_transitions=True)
        cls.clean_cert = cb.export_certificate(cls.clean_spec, cls.clean_grid)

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

    def test_01_dyadic_floor_ceil_and_trig_enclosure_soundness(self) -> None:
        """Verify dyadic bit-shift floor/ceil and trig enclosures contain true values everywhere."""
        S = cb.DYADIC_SCALE
        # Test floor/ceil on negative, zero, positive rationals.
        for num in (-17, -4, -1, 0, 1, 4, 17):
            for den in (1, 2, 3, 5, 7):
                f = Fraction(num, den)
                lo = cb._frac_floor_d(f)
                hi = cb._frac_ceil_d(f)
                self.assertLessEqual(Fraction(lo, S), f)
                self.assertGreaterEqual(Fraction(hi, S), f)
                self.assertLessEqual(hi - lo, 1)

        # Verify pt_sincos_d and iv_sincos_d across [-2*pi, 2*pi] including critical points.
        test_angles = [
            -2 * math.pi,
            -1.5 * math.pi,
            -math.pi,
            -0.5 * math.pi,
            -0.25 * math.pi,
            0.0,
            0.25 * math.pi,
            0.5 * math.pi,
            math.pi,
            1.5 * math.pi,
            2 * math.pi,
        ]
        for k in range(-200, 201):
            test_angles.append(k * 0.0314)
        for x in test_angles:
            x_d = round(x * S)
            x_exact = x_d / S
            s_lo, s_hi, c_lo, c_hi = cb.pt_sincos_d(x_d)
            self.assertLessEqual(s_lo / S, math.sin(x_exact))
            self.assertGreaterEqual(s_hi / S, math.sin(x_exact))
            self.assertLessEqual(c_lo / S, math.cos(x_exact))
            self.assertGreaterEqual(c_hi / S, math.cos(x_exact))
            self.assertLess(s_hi - s_lo, round(2e-5 * S))
            self.assertLess(c_hi - c_lo, round(2e-5 * S))

        # Test intervals straddling critical points (-pi, -pi/2, 0, pi/2, pi).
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

    def test_02_exact_trig_table_verification_1600(self) -> None:
        """All 1600 entries of default Q4.11 trig table pass exact rational verification."""
        spec_1600 = _make_default_r9_pd_spec(self.trig_1600)
        ok, viols = cb.verify_trig_table(spec_1600)
        self.assertTrue(ok, f"Expected clean 1600-entry trig table to pass, got {viols[:3]}")
        self.assertEqual(viols, [])

    def test_03_ode_trajectory_containment_corners_and_worst_case_disturbance(self) -> None:
        """High-precision RK4 trajectories at cell corners + d=+-delta/bang-bang stay inside Checker B bounds."""
        dt = Fraction(1, 5)
        delta = Fraction(1, 200)
        dt_f = float(dt)
        delta_f = float(delta)
        torques = [Fraction(k, 10) for k in (-4, -2, 0, 2, 4)]

        # Test boxes spanning upright (0), side (+-pi/2), bottom (+-pi seam), high speed (+-2.0).
        boxes = [
            ((Fraction(0), Fraction(1, 20)), (Fraction(0), Fraction(1, 20))),
            ((Fraction(-3, 20), Fraction(-1, 10)), (Fraction(1, 10), Fraction(3, 20))),
            ((Fraction(3, 2), Fraction(31, 20)), (Fraction(-2), Fraction(-19, 10))),
            ((Fraction(-31, 10), Fraction(-3)), (Fraction(19, 10), Fraction(2))),
            ((Fraction(31, 10), Fraction(315, 100)), (Fraction(1), Fraction(11, 10))),
        ]
        disturbances = [
            lambda _t: +delta_f,
            lambda _t: -delta_f,
            lambda _t: 0.0,
            lambda t: +delta_f if t < 0.1 else -delta_f,
            lambda t: -delta_f if t < 0.1 else +delta_f,
        ]

        for th_box, om_box in boxes:
            for u in torques:
                enc = cb.enclose_ode_step_frac(th_box, om_box, u, dt, delta)
                et_lo, et_hi = float(enc["end_theta"][0]), float(enc["end_theta"][1])
                eo_lo, eo_hi = float(enc["end_omega"][0]), float(enc["end_omega"][1])
                tt_lo, tt_hi = float(enc["tube_theta"][0]), float(enc["tube_theta"][1])
                to_lo, to_hi = float(enc["tube_omega"][0]), float(enc["tube_omega"][1])

                th_pts = [float(th_box[0]), 0.5 * (float(th_box[0]) + float(th_box[1])), float(th_box[1])]
                om_pts = [float(om_box[0]), 0.5 * (float(om_box[0]) + float(om_box[1])), float(om_box[1])]
                for th0 in th_pts:
                    for om0 in om_pts:
                        for d_fn in disturbances:
                            th_e, om_e, th_mn, th_mx, om_mn, om_mx = _rk4_pendulum(
                                th0, om0, float(u), dt_f, d_fn, steps=200
                            )
                            self.assertLessEqual(et_lo, th_e + 1e-10)
                            self.assertGreaterEqual(et_hi, th_e - 1e-10)
                            self.assertLessEqual(eo_lo, om_e + 1e-10)
                            self.assertGreaterEqual(eo_hi, om_e - 1e-10)
                            self.assertLessEqual(tt_lo, th_mn + 1e-10)
                            self.assertGreaterEqual(tt_hi, th_mx - 1e-10)
                            self.assertLessEqual(to_lo, om_mn + 1e-10)
                            self.assertGreaterEqual(to_hi, om_mx - 1e-10)

    def test_04_action_bounder_hierarchy_and_exact_oracle_agreement(self) -> None:
        """exact <= per_m_interval <= interval_box on every tested cell, and hybrid agrees."""
        parsed, ok, _ = cb.parse_and_validate_spec(self.clean_spec, check_trig=False)
        self.assertTrue(ok)
        assert parsed is not None
        bounder = cb.NetworkBounder(parsed)
        nt, nw = 80, 60
        for i in (0, 10, 20, 39, 40, 55, 79):
            m_bins = cb.trig_bins_for_theta_cell(parsed, i, nt)
            b_lo, b_hi = bounder.layer0_base_bounds(m_bins)
            for j in (0, 15, 29, 30, 45, 59):
                w_lo, w_hi = cb.omega_q_range_for_cell(parsed, j, nw)
                a_exact = set(bounder.actions_exact_discrete(m_bins, w_lo, w_hi))
                a_perm = set(bounder.actions_per_m_interval(m_bins, w_lo, w_hi))
                a_box = set(bounder.actions_interval_box(b_lo, b_hi, w_lo, w_hi))
                a_hyb = set(
                    bounder.allowed_actions(
                        m_bins, b_lo, b_hi, w_lo, w_hi, mode="hybrid", exact_enum_threshold=10000
                    )
                )
                self.assertTrue(a_exact)
                self.assertTrue(a_exact.issubset(a_perm))
                self.assertTrue(a_perm.issubset(a_box))
                self.assertEqual(a_hyb, a_exact)

    # -----------------------------------------------------------------------
    # Clean-Case Positive Controls (MUST PASS!)
    # -----------------------------------------------------------------------

    def test_05_positive_control_full_swingup_and_stay_certificate(self) -> None:
        """Clean-case positive control: full swing-up from hanging still + stay invariant + wrap pass."""
        res = self.clean_grid
        self.assertTrue(res["ok"])
        self.assertTrue(res["trig_table_ok"])
        self.assertTrue(res["start_box_all_good"])
        self.assertTrue(res["stay_invariant_covers_goal"])
        self.assertTrue(res["reachable_from_start_in_bounds"])
        self.assertTrue(res["reachable_from_start_all_good_or_stay"])
        self.assertTrue(res["reachable_to_goal_all_good"])
        self.assertGreater(res["reachable_from_start_count"], 0)
        self.assertGreater(res["good_count"], 1000)
        self.assertGreater(res["stay_count"], 500)
        self.assertIsNotNone(res["max_start_steps"])
        self.assertGreater(res["max_start_steps"], 5)
        self.assertEqual(len(res["cell_digest_sha256"]), 64)

        # Verify certificate round-trip passes with ZERO violations.
        ver = cb.verify_certificate(
            self.clean_spec,
            self.clean_cert,
            require_start_box=True,
            require_stay_covers_goal=True,
        )
        self.assertTrue(ver["ok"], f"Clean positive control failed verify_certificate: {ver['violations'][:5]}")
        self.assertEqual(ver["violation_codes"], [])
        self.assertEqual(ver["violations"], [])

        # Confirm valid wrap-around across +pi -> -pi actually occurs on certified start cells!
        nt, nw = 80, 60
        seam_wrap_seen = False
        for (si, sj) in res["start_cells"]:
            if si == nt - 1:
                for _k, ib, ilo, ihi, _jlo, _jhi, _ist in res["transitions_flat"][si * nw + sj]:
                    self.assertTrue(ib)
                    wrapped = cb.expand_wrapped_i_indices(ilo, ihi, nt)
                    if 0 in wrapped:
                        seam_wrap_seen = True
        self.assertTrue(seam_wrap_seen, "Positive control should exercise valid +pi -> -pi wrap-around")

    def test_06_positive_control_default_r9_physics_stay_invariant(self) -> None:
        """Default `r9-swing-pendulum-v1` physics (`|u|<=0.4, goal=0.15, stay=0.30, m_trig=1600`) certifies stay invariance."""
        spec_1600 = _make_default_r9_pd_spec(self.trig_1600, kp=2.0, kd=1.6)
        parsed, ok, viols = cb.parse_and_validate_spec(spec_1600, check_trig=True)
        self.assertTrue(ok, f"Default spec validation failed: {viols}")
        assert parsed is not None

        # Verify continuous-time stay-at-top invariant covers 100% of goal_outer at (600, 360).
        nt, nw = 600, 360
        ode_c = cb.build_ode_constants(parsed.dt, parsed.delta, parsed.torques)
        bounder = cb.NetworkBounder(parsed)
        regions = cb.classify_grid_regions(parsed, nt, nw)
        stay_in = regions["stay_inner"]
        goal_out = regions["goal_outer"]
        self.assertGreater(len(goal_out), 0)

        succ: dict[tuple[int, int], set[tuple[int, int]]] = {}
        acts_map: dict[tuple[int, int], tuple[int, ...]] = {}
        cand: set[tuple[int, int]] = set()
        for (i, j) in stay_in:
            th_d = cb.cell_theta_box_d(i, nt)
            om_d = cb.cell_omega_box_d(j, nw, parsed.w_max)
            mb = cb.trig_bins_for_theta_cell(parsed, i, nt)
            blo, bhi = bounder.layer0_base_bounds(mb)
            wlo, whi = cb.omega_q_range_for_cell(parsed, j, nw)
            acts = bounder.allowed_actions(mb, blo, bhi, wlo, whi, mode="hybrid")
            acts_map[(i, j)] = acts
            ok_cell = True
            tgts: set[tuple[int, int]] = set()
            for k in acts:
                out = cb.enclose_ode_step_d(
                    th_d[0], th_d[1], om_d[0], om_d[1],
                    *ode_c.u_bounds_d[k], *ode_c.ud_bounds_d[k], ode_c,
                )
                ib, ilo, ihi, jlo, jhi = cb.map_endpoint_box_to_cells(
                    out[0], out[1], out[2], out[3], nt, nw, parsed.w_max
                )
                if not ib or not cb.tube_in_stay_box(
                    out[4], out[5], out[6], out[7], parsed.stay_theta, parsed.stay_omega
                ):
                    ok_cell = False
                    break
                for ti in cb.expand_wrapped_i_indices(ilo, ihi, nt):
                    for tj in range(jlo, jhi + 1):
                        tgts.add((ti, tj))
            if ok_cell:
                cand.add((i, j))
                succ[(i, j)] = tgts

        S = set(cand)
        while True:
            bad = [c for c in S if not succ[c].issubset(S)]
            if not bad:
                break
            S.difference_update(bad)

        self.assertTrue(goal_out.issubset(S), "Default physics stay invariant must cover 100% of goal_outer")
        # Build stay-only certificate and verify independently via verify_certificate!
        stay_cert = {
            "schema": cb.SCHEMA_CERT,
            "spec_sha256": cb.canonical_spec_sha256(spec_1600),
            "n_theta": nt,
            "n_omega": nw,
            "start_box_all_good": False,
            "stay_invariant_covers_goal": True,
            "cells": [
                {
                    "i": i,
                    "j": j,
                    "actions": list(acts_map[(i, j)]),
                    "rank": None,
                    "in_stay": True,
                }
                for (i, j) in sorted(S)
            ],
        }
        ver = cb.verify_certificate(spec_1600, stay_cert, require_start_box=False, require_stay_covers_goal=True)
        self.assertTrue(ver["ok"], f"Default-physics stay cert failed verify_certificate: {ver['violations'][:5]}")
        self.assertEqual(ver["stay_cells_verified"], len(S))

    # -----------------------------------------------------------------------
    # 6 Mandatory Critic Cheat Negative Controls (EVERY FAULT MUST FAIL!)
    # -----------------------------------------------------------------------

    def test_07_neg_control_1_out_of_box_transition_rejected(self) -> None:
        """Critic cheat #1: out-of-box transition exiting [-w_max, w_max] MUST fail."""
        # Constant max positive torque (+0.4) at top of omega range (j = n_omega - 1, omega ~ +2.5)
        # pushes omega > 2.5 (strictly out of [-w_max, w_max]).
        spec_oob = _make_constant_logits_spec(self.trig_400, [0, 0, 0, 0, 0, 0, 0, 0, 10])
        nt, nw = 40, 24
        res = cb.check_grid(spec_oob, nt, nw, include_transitions=True)
        self.assertTrue(res["ok"])
        # Cell at theta ~ +pi/2 (i=30, sin=+1) and max omega (j=23, omega in [2.29, 2.5]) MUST exit w_max!
        self.assertFalse(res["good"][30][23])
        self.assertGreater(res["stats"]["oob_transitions"], 0)

        # Cheat certificate claiming cell (30, 23) has finite rank=1 and in_bounds=True -> MUST FAIL!
        cheat_cert = {
            "schema": cb.SCHEMA_CERT,
            "spec_sha256": cb.canonical_spec_sha256(spec_oob),
            "n_theta": nt,
            "n_omega": nw,
            "start_box_all_good": False,
            "stay_invariant_covers_goal": False,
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
        ver = cb.verify_certificate(spec_oob, cheat_cert)
        self.assertFalse(ver["ok"])
        self.assertIn("TRANSITION_OUT_OF_BOUNDS", ver["violation_codes"])

    def test_08_neg_control_2_self_loop_and_cycle_rejected(self) -> None:
        """Critic cheat #2: self-loop and multi-cell cycle claiming finite rank MUST fail."""
        # Zero torque (action 4) at hanging-down equilibrium (theta ~ +-pi, omega ~ 0):
        # cell (0, 12) on (40, 24) stays around bottom (self-loop / cycle) and NEVER reaches upright goal.
        spec_zero = _make_constant_logits_spec(self.trig_400, [0, 0, 0, 0, 10, 0, 0, 0, 0])
        nt, nw = 48, 40
        res = cb.check_grid(spec_zero, nt, nw, include_transitions=True)
        self.assertTrue(res["ok"])
        self.assertFalse(res["good"][0][20], "Self-looping hanging cell must not be good in check_grid")
        self.assertIsNone(res["steps"][0][20])

        # Cheat 2a: Self-loop cell (0, 20) claiming rank=1 -> MUST FAIL with RANK_SELF_LOOP_OR_CYCLE!
        cheat_self_loop = {
            "schema": cb.SCHEMA_CERT,
            "spec_sha256": cb.canonical_spec_sha256(spec_zero),
            "n_theta": nt,
            "n_omega": nw,
            "start_box_all_good": False,
            "stay_invariant_covers_goal": False,
            "cells": [
                {"i": 0, "j": 20, "actions": [4], "rank": 1, "in_stay": False},
                {"i": 0, "j": 19, "actions": [4], "rank": 1, "in_stay": False},
                {"i": 47, "j": 20, "actions": [4], "rank": 1, "in_stay": False},
                {"i": 47, "j": 19, "actions": [4], "rank": 1, "in_stay": False},
            ],
        }
        ver_loop = cb.verify_certificate(spec_zero, cheat_self_loop)
        self.assertFalse(ver_loop["ok"])
        self.assertIn("RANK_SELF_LOOP_OR_CYCLE", ver_loop["violation_codes"])

        # Cheat 2b: Multi-cell cycle where non-goal cells assign alternating ranks 2 and 1 -> MUST FAIL!
        cheat_cycle = copy.deepcopy(self.clean_cert)
        # Pick a ranked cell with rank > 2 and lower its rank below one of its successors.
        tampered_rank = False
        for c_obj in cheat_cycle["cells"]:
            if c_obj["rank"] is not None and c_obj["rank"] >= 5:
                c_obj["rank"] = 1
                tampered_rank = True
                break
        self.assertTrue(tampered_rank)
        ver_cycle = cb.verify_certificate(self.clean_spec, cheat_cycle)
        self.assertFalse(ver_cycle["ok"])
        self.assertIn("RANK_NOT_DECREASING", ver_cycle["violation_codes"])

    def test_09_neg_control_3_wrap_around_seam_fault_and_valid_wrap_pass(self) -> None:
        """Critic cheat #3: wrap-around seam omission MUST fail; valid wrap-around MUST pass."""
        S = cb.DYADIC_SCALE
        # Direct unit test of valid wrap-around across BOTH +pi and -pi seams.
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

        # Valid wrap pass already confirmed on clean_cert; verify seam cell exists.
        nt = self.clean_cert["n_theta"]
        seam_cell = None
        for c_obj in self.clean_cert["cells"]:
            if c_obj["i"] == nt - 1 and c_obj.get("transitions"):
                for k_str, t_obj in c_obj["transitions"].items():
                    if t_obj.get("in_bounds") and 0 in t_obj.get("i_wrapped", []):
                        seam_cell = (c_obj["i"], c_obj["j"], k_str)
                        break
            if seam_cell is not None:
                break
        self.assertIsNotNone(seam_cell, "Clean cert must contain a valid +pi -> -pi wrap cell")
        assert seam_cell is not None
        si, sj, sk = seam_cell

        # Cheat 3a: Drop wrapped target i=0 from transitions (simulates clamping instead of wrapping).
        cheat_drop_wrap = copy.deepcopy(self.clean_cert)
        for c_obj in cheat_drop_wrap["cells"]:
            if c_obj["i"] == si and c_obj["j"] == sj:
                t_obj = c_obj["transitions"][sk]
                t_obj["i_wrapped"] = [v for v in t_obj["i_wrapped"] if v != 0]
                break
        ver_drop = cb.verify_certificate(self.clean_spec, cheat_drop_wrap)
        self.assertFalse(ver_drop["ok"])
        self.assertIn("WRAP_AROUND_SEAM_VIOLATION", ver_drop["violation_codes"])
        self.assertIn("TRANSITION_CELL_MISSING", ver_drop["violation_codes"])

        # Cheat 3b: Even without explicit transitions dict, dropping wrapped target cell (0, j') MUST fail!
        cheat_uncert_wrap = copy.deepcopy(self.clean_cert)
        for c_obj in cheat_uncert_wrap["cells"]:
            c_obj.pop("transitions", None)
        cheat_uncert_wrap["cells"] = [c for c in cheat_uncert_wrap["cells"] if c["i"] != 0]
        ver_uncert = cb.verify_certificate(self.clean_spec, cheat_uncert_wrap)
        self.assertFalse(ver_uncert["ok"])
        self.assertIn("WRAP_AROUND_SEAM_VIOLATION", ver_uncert["violation_codes"])
        self.assertIn("TARGET_CELL_UNCERTIFIED", ver_uncert["violation_codes"])

    def test_10_neg_control_4_exact_tie_between_two_torques(self) -> None:
        """Critic cheat #4: exact logit tie must honor `smallest_index`; wrong tie-break MUST fail."""
        # Case 4a: Exact constant tie between action 0 (u=-0.4) and action 8 (u=+0.4), both logit 5<<11.
        # Under `smallest_index`, action 0 MUST win and action 8 is ruled out.
        spec_tie = _make_constant_logits_spec(self.trig_400, [5, 0, 0, 0, 0, 0, 0, 0, 5])
        parsed, ok, _ = cb.parse_and_validate_spec(spec_tie, check_trig=True)
        self.assertTrue(ok)
        assert parsed is not None
        self.assertEqual(cb.infer_q411_exact(parsed, 0, _Q11, 0), 0)

        bounder = cb.NetworkBounder(parsed)
        m_bins = cb.trig_bins_for_theta_cell(parsed, 10, 40)
        b_lo, b_hi = bounder.layer0_base_bounds(m_bins)
        w_lo, w_hi = cb.omega_q_range_for_cell(parsed, 0, 24)
        for mode in ("interval", "per_m_interval", "exact", "hybrid"):
            self.assertEqual(
                bounder.allowed_actions(m_bins, b_lo, b_hi, w_lo, w_hi, mode=mode),
                (0,),
                f"Mode {mode} failed smallest_index tie-break",
            )

        # Cheat 4a: At cell (10, 0) (theta ~ -pi/2, sin = -1, omega ~ -2.5), action 0 (u=-0.4) drives
        # omega < -2.5 (OOB!), whereas action 8 (u=+0.4) would brake. Claiming action 8 wins MUST FAIL!
        cheat_wrong_tie = {
            "schema": cb.SCHEMA_CERT,
            "spec_sha256": cb.canonical_spec_sha256(spec_tie),
            "n_theta": 40,
            "n_omega": 24,
            "start_box_all_good": False,
            "stay_invariant_covers_goal": False,
            "cells": [
                {"i": 10, "j": 0, "actions": [8], "rank": 1, "in_stay": False},
            ],
        }
        ver_tie = cb.verify_certificate(spec_tie, cheat_wrong_tie)
        self.assertFalse(ver_tie["ok"])
        self.assertIn("MISSING_ALLOWED_ACTION", ver_tie["violation_codes"])
        self.assertIn("TRANSITION_OUT_OF_BOUNDS", ver_tie["violation_codes"])

        # Case 4b: Single-point boundary tie: y[2] = 0, y[6] = w_q (with w_q >= 0 on j=12..23).
        # At w_q = 0 (exact tie!), smallest_index picks 2; for w_q > 0, picks 6!
        # So on a cell whose w_range includes 0 and positive ints, BOTH {2, 6} MUST be allowed!
        spec_bdy = _make_constant_logits_spec(self.trig_400, [-100] * 9)
        spec_bdy["network"] = {
            "q_shift": 11,
            "dims": [3, 1, 1, 9],
            "layers": [
                {"W": [[0, 0, _Q11]], "b": [0]},  # z0 = ReLU(w_q)
                {"W": [[_Q11]], "b": [0]},         # z1 = ReLU(w_q)
                {
                    "W": [[0], [0], [0], [0], [0], [0], [1], [0], [0]],
                    "b": [-100, -100, 0, -100, -100, -100, 0, -100, -100],
                },
            ],
            "tie_break": "smallest_index",
            "mirror_symmetric": False,
        }
        parsed_bdy, ok_b, _ = cb.parse_and_validate_spec(spec_bdy, check_trig=False)
        self.assertTrue(ok_b)
        assert parsed_bdy is not None
        self.assertEqual(cb.infer_q411_exact(parsed_bdy, 0, _Q11, 0), 2)
        self.assertEqual(cb.infer_q411_exact(parsed_bdy, 0, _Q11, 1), 6)
        b_bdy = cb.NetworkBounder(parsed_bdy)
        mb = cb.trig_bins_for_theta_cell(parsed_bdy, 20, 40)
        blo, bhi = b_bdy.layer0_base_bounds(mb)
        # Cell j=12 covers omega in [0, 5/24], so w_range includes 0 and positive integers.
        wlo, whi = cb.omega_q_range_for_cell(parsed_bdy, 12, 24)
        self.assertLessEqual(wlo, 0)
        self.assertGreater(whi, 0)
        for mode in ("interval", "per_m_interval", "exact", "hybrid"):
            self.assertEqual(
                b_bdy.allowed_actions(mb, blo, bhi, wlo, whi, mode=mode),
                (2, 6),
                f"Mode {mode} dropped smaller-index tie winner at w_q=0",
            )

    def test_11_neg_control_5_corrupted_sin_table_entry_rejected(self) -> None:
        """Critic cheat #5: corrupting 1 single `sin` table entry MUST reject the entire check."""
        bad_spec = copy.deepcopy(self.clean_spec)
        bad_spec["trig_table"]["sin"][123] += 2  # Exceeds 1/4096 + 1/100000

        # Both check_grid and verify_certificate MUST reject completely!
        res_bad = cb.check_grid(bad_spec, 80, 60, include_transitions=False)
        self.assertFalse(res_bad["ok"])
        self.assertFalse(res_bad["trig_table_ok"])
        self.assertFalse(res_bad["start_box_all_good"])
        self.assertFalse(res_bad["stay_invariant_covers_goal"])
        self.assertIn("TRIG_TABLE_ENTRY_OUT_OF_TOLERANCE", res_bad["violation_codes"])

        ver_bad = cb.verify_certificate(bad_spec, self.clean_cert)
        self.assertFalse(ver_bad["ok"])
        self.assertFalse(ver_bad["trig_table_ok"])
        self.assertIn("TRIG_TABLE_ENTRY_OUT_OF_TOLERANCE", ver_bad["violation_codes"])

        # Also test 1-entry corruption on 1600-entry default table & boolean-as-int sneak.
        bad_1600 = _make_default_r9_pd_spec(self.trig_1600)
        bad_1600["trig_table"]["sin"][800] -= 2
        ok_1600, viols_1600 = cb.verify_trig_table(bad_1600)
        self.assertFalse(ok_1600)
        self.assertEqual(viols_1600[0]["code"], "TRIG_TABLE_ENTRY_OUT_OF_TOLERANCE")
        self.assertEqual(viols_1600[0]["index"], 800)

        bad_bool = copy.deepcopy(self.clean_spec)
        bad_bool["trig_table"]["sin"][0] = True  # bool is a subclass of int in Python!
        ok_bool, viols_bool = cb.verify_trig_table(bad_bool)
        self.assertFalse(ok_bool)
        self.assertEqual(viols_bool[0]["code"], "TRIG_TABLE_ENTRY_OUT_OF_RANGE")

    def test_12_neg_control_6_tampered_weight_in_certified_network_rejected(self) -> None:
        """Critic cheat #6: tampering 1 weight in a certified network MUST fail (with AND without spec_sha256)."""
        # 6a: 1-LSB tamper on a single output weight with original certificate -> hash mismatch!
        tampered_1lsb = copy.deepcopy(self.clean_spec)
        tampered_1lsb["network"]["layers"][2]["W"][0][0] += 1
        ver_1lsb = cb.verify_certificate(tampered_1lsb, self.clean_cert)
        self.assertFalse(ver_1lsb["ok"])
        self.assertIn("SPEC_SHA256_MISMATCH", ver_1lsb["violation_codes"])

        # 6b: Harder adversary! Tamper 1 single weight AND forge/update `spec_sha256` to match
        # the tampered network! Checker B MUST still catch it by re-evaluating the network!
        tampered_forged = copy.deepcopy(self.clean_spec)
        # Flip sign of 1 single weight in output layer (row 8, col 4 = lift feature for max torque)
        tampered_forged["network"]["layers"][2]["W"][8][4] = -tampered_forged["network"]["layers"][2]["W"][8][4]
        forged_cert = copy.deepcopy(self.clean_cert)
        forged_cert["spec_sha256"] = cb.canonical_spec_sha256(tampered_forged)

        ver_forged = cb.verify_certificate(tampered_forged, forged_cert)
        self.assertFalse(ver_forged["ok"])
        self.assertNotIn("SPEC_SHA256_MISMATCH", ver_forged["violation_codes"])
        self.assertIn("MISSING_ALLOWED_ACTION", ver_forged["violation_codes"])

    def test_13_inter_sample_stay_violation_and_false_goal_rank_rejected(self) -> None:
        """Continuous-time inter-sample stay exit and false rank=0 outside goal MUST fail."""
        # Constant positive torque (+0.4) at corner of stay_inner (+theta, +omega near +0.3)
        # drives the continuous-time trajectory outside |theta|<=0.3, |omega|<=0.3 during [0, 0.2].
        spec_push = _make_constant_logits_spec(self.trig_400, [0, 0, 0, 0, 0, 0, 0, 0, 10])
        parsed, ok, _ = cb.parse_and_validate_spec(spec_push, check_trig=False)
        self.assertTrue(ok)
        assert parsed is not None
        nt, nw = 200, 120
        regions = cb.classify_grid_regions(parsed, nt, nw)
        # Pick the top-rightmost cell inside stay_inner (largest theta, largest omega).
        corner = max(regions["stay_inner"])
        cheat_stay = {
            "schema": cb.SCHEMA_CERT,
            "spec_sha256": cb.canonical_spec_sha256(spec_push),
            "n_theta": nt,
            "n_omega": nw,
            "start_box_all_good": False,
            "stay_invariant_covers_goal": False,
            "cells": [
                {"i": corner[0], "j": corner[1], "actions": [8], "rank": 0, "in_stay": True},
            ],
        }
        ver = cb.verify_certificate(spec_push, cheat_stay)
        self.assertFalse(ver["ok"])
        self.assertIn("INTER_SAMPLE_STAY_VIOLATION", ver["violation_codes"])
        self.assertIn("GOAL_RANK_INVALID", ver["violation_codes"])


if __name__ == "__main__":
    unittest.main()
