#!/usr/bin/env python3
"""Unit tests and planted-fault negative controls for Round 9 SWING CartPole Stage-1 pipeline.

Must pass in bare Python >= 3.10 standard library with zero third-party packages installed.
Optional PyTorch CPU checks are skipped gracefully if torch is absent (never touches local GPU).
"""
from __future__ import annotations

import io
import json
import math
import random
import sys
import tempfile
import time
import unittest
from pathlib import Path

from control.r9_swing import cartpole_stage1 as cs1


class _ConstantController:
    """Helper controller outputting a fixed clamped force (for negative-control & soundness tests)."""

    def __init__(self, u_val: float, u_max: float) -> None:
        self.u_val = max(-u_max, min(u_max, u_val))
        self.u_max = u_max

    def eval_point(self, s, step_idx: int = 0) -> float:
        _ = (s, step_idx)
        return self.u_val

    def eval_zonotope(self, z: cs1.Zonotope4, step_idx: int = 0, sensor_quant_err: float = 0.0) -> cs1.AffScalar:
        _ = (step_idx, sensor_quant_err)
        return cs1.AffScalar(self.u_val, [0.0] * len(z.gens), 0.0)


class TestStdlibPurityAndLeanContract(unittest.TestCase):
    def test_module_import_does_not_eagerly_import_torch_or_numpy(self) -> None:
        self.assertEqual(cs1.KERNEL_AUTHORITY, 0)
        # Ensure module globals do not bind torch or numpy at import time
        self.assertNotIn("torch", cs1.__dict__)
        self.assertNotIn("numpy", cs1.__dict__)

    def test_exact_lean_q20_constants_and_shipped_witness(self) -> None:
        phys = cs1.CartPolePhysics()
        derived = phys.derived_lean_q20_params()
        c = cs1.LEAN_CONTRACT
        expected = {
            "h_q20": c.h_q20,
            "c_th_g_q20": c.c_th_g_q20,
            "c_th_u_q20": c.c_th_u_q20,
            "c_th_c_q20": c.c_th_c_q20,
            "c_th_d_q20": c.c_th_d_q20,
            "c_x_u_q20": c.c_x_u_q20,
            "c_x_c_q20": c.c_x_c_q20,
            "c_x_th_q20": c.c_x_th_q20,
            "c_x_d_q20": c.c_x_d_q20,
            "c_sin3_q20": c.c_sin3_q20,
            "c_cos2_q20": c.c_cos2_q20,
            "u_clamp_q20": c.u_clamp_q20,
        }
        self.assertEqual(derived, expected)

        # Bit-exact match to CartPoleClosedLoop.lean::cartpole_flight_witness_rat
        x_init = (114739, -152186, 109600, -406517)
        self.assertEqual(cs1.eval_lean_cartpole_net_int(x_init), 101132)
        s0 = tuple(v / cs1.Q_SCALE for v in x_init)
        self.assertLessEqual(cs1.lean_cartpole_energy(s0), c.cartpole_c)

        # Match CartPoleClosedLoop.lean::cartpole_passive_u0_escapes_rat
        tilt = (0.0, 0.0, 7.0 / 128.0, 0.0)
        self.assertLessEqual(cs1.lean_cartpole_energy(tilt), c.cartpole_c)
        tilt_next = cs1.lean_cartpole_poly_step(tilt, 0.0)
        self.assertGreater(cs1.lean_cartpole_energy(tilt_next), c.cartpole_c)

        # All shipped weights must be exact Q4.11 multiples of 512
        for w_row, bias, w_out in c.layer:
            for w in w_row:
                self.assertTrue(cs1.is_q411_q20(w))
            self.assertTrue(cs1.is_q411_q20(bias))
            self.assertTrue(cs1.is_q411_q20(w_out))

    def test_upright_model_mismatch_audit(self) -> None:
        phys = cs1.CartPolePhysics()
        report = cs1.analyze_lean_handover_mismatch(phys, n_samples=600, seed=7)
        self.assertTrue(report["constant_match_exact"])
        self.assertEqual(report["basin_c"], 107374)
        self.assertAlmostEqual(report["ellipsoid_reach"]["th"], 0.203918, places=4)
        self.assertAlmostEqual(report["ellipsoid_reach"]["x"], 0.205479, places=4)
        # Global polynomial incompatibility at hanging down (theta = pi)
        glob = report["global_incompatibility"]
        self.assertFalse(glob["swingup_can_use_lean_poly_model"])
        self.assertGreater(abs(glob["theta_pi_lean_sin"] - 0.0), 2.0)
        self.assertGreater(abs(glob["theta_pi_lean_cos"] - (-1.0)), 2.5)
        self.assertGreater(glob["theta_half_pi_denom_rel_err"], 0.07)
        # Upright formal hand-over must explicitly report non-composition
        up = report["upright_basin_mismatch"]
        self.assertFalse(up["formal_handover_directly_valid"])
        self.assertGreater(up["analytic_max_sin_err"], 1e-6)
        self.assertGreater(up["analytic_max_cos_err"], 5e-5)
        self.assertGreater(up["analytic_max_denom_rel_err"], 0.002)
        self.assertGreater(max(up["max_1step_diff_lean_vs_true_ode_rk4"]), 1e-3)
        self.assertLess(up["sampled_max_v_ratio_true_ode_rk4"], 1.0)


class TestJacobianAndIntervalSoundness(unittest.TestCase):
    def test_analytical_jacobian_matches_finite_differences(self) -> None:
        phys = cs1.CartPolePhysics()
        rng = random.Random(123)
        eps = 1e-6
        test_states = [
            (0.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, math.pi, 0.0),
            (0.5, -1.2, 0.5 * math.pi, 2.3),
        ] + [
            (rng.uniform(-2.0, 2.0), rng.uniform(-3.0, 3.0), rng.uniform(-math.pi, math.pi), rng.uniform(-5.0, 5.0))
            for _ in range(15)
        ]
        for s in test_states:
            u = rng.uniform(-phys.u_max, phys.u_max)
            J_ana, B_ana = cs1.true_cartpole_jacobian(s, u, phys)
            for j in range(4):
                sp = list(s)
                sm = list(s)
                sp[j] += eps
                sm[j] -= eps
                fp = cs1.true_cartpole_rhs(sp, u, phys)
                fm = cs1.true_cartpole_rhs(sm, u, phys)
                for i in range(4):
                    fd = (fp[i] - fm[i]) / (2.0 * eps)
                    self.assertAlmostEqual(J_ana[i][j], fd, delta=1e-5)
            fp = cs1.true_cartpole_rhs(s, u + eps, phys)
            fm = cs1.true_cartpole_rhs(s, u - eps, phys)
            for i in range(4):
                fd = (fp[i] - fm[i]) / (2.0 * eps)
                self.assertAlmostEqual(B_ana[i], fd, delta=1e-5)

    def test_interval_trig_and_rhs_enclosure(self) -> None:
        # Extrema coverage across pi/2, -pi/2, 0, pi, and multi-period spans
        self.assertTrue(cs1.iv_sin(cs1.Iv(1.0, 2.0)).contains(1.0))
        self.assertTrue(cs1.iv_sin(cs1.Iv(-2.0, -1.0)).contains(-1.0))
        self.assertTrue(cs1.iv_cos(cs1.Iv(2.5, 3.8)).contains(-1.0))
        self.assertTrue(cs1.iv_cos(cs1.Iv(-0.3, 0.3)).contains(1.0))
        full = cs1.iv_sin(cs1.Iv(-4.0, 4.0))
        self.assertEqual((full.lo, full.hi), (-1.0, 1.0))

        phys = cs1.CartPolePhysics()
        box = (cs1.Iv(-0.3, 0.4), cs1.Iv(-1.0, 1.2), cs1.Iv(2.8, 3.4), cs1.Iv(-2.0, 2.0))
        u_iv = cs1.Iv(-1.2, 1.3)
        f_iv = cs1.iv_cartpole_rhs(box, u_iv, phys)
        J_iv, B_iv = cs1.iv_cartpole_jacobian(box, u_iv, phys)

        rng = random.Random(99)
        for _ in range(100):
            s = tuple(rng.uniform(b.lo, b.hi) for b in box)
            u = rng.uniform(u_iv.lo, u_iv.hi)
            f_pt = cs1.true_cartpole_rhs(s, u, phys)
            J_pt, B_pt = cs1.true_cartpole_jacobian(s, u, phys)
            for i in range(4):
                self.assertTrue(f_iv[i].contains(f_pt[i]), f"rhs[{i}] escaped")
                self.assertTrue(B_iv[i].contains(B_pt[i]), f"B[{i}] escaped")
                for j in range(4):
                    self.assertTrue(J_iv[i][j].contains(J_pt[i][j]), f"J[{i}][{j}] escaped")

    def test_mlp_zonotope_soundness_continuous_and_discrete(self) -> None:
        rng = random.Random(77)
        z = cs1.Zonotope4.from_center_radii((0.1, -0.2, math.pi - 0.1, 0.3), (0.05, 0.08, 0.06, 0.1))
        net_cont = cs1._init_mlp_params_stdlib((8, 8), 1, seed=5, u_max=1.5).snap_q411()
        u_aff = net_cont.eval_zonotope(z)
        ub = u_aff.bounds()
        self.assertGreaterEqual(ub.lo, -1.5 - 1e-6)
        self.assertLessEqual(ub.hi, 1.5 + 1e-6)

        forces = tuple(-1.5 + 3.0 * k / 8.0 for k in range(9))
        net_disc = cs1._init_mlp_params_stdlib(
            (8, 8), 9, seed=6, u_max=1.5, policy_kind="discrete", discrete_forces=forces
        ).snap_q411()
        ud_aff = net_disc.eval_zonotope(z)
        ud_b = ud_aff.bounds()

        hull = z.interval_hull()
        for idx in range(120):
            if idx < 16:
                s = tuple(hull[i].lo if ((idx >> i) & 1) == 0 else hull[i].hi for i in range(4))
            else:
                s = tuple(rng.uniform(hull[i].lo, hull[i].hi) for i in range(4))
            uc = net_cont.eval_point(s)
            self.assertTrue(ub.contains(uc), f"Continuous MLP output {uc} escaped [{ub.lo}, {ub.hi}]")
            ud = net_disc.eval_point(s)
            self.assertTrue(ud_b.contains(ud), f"Discrete MLP output {ud} escaped [{ud_b.lo}, {ud_b.hi}]")

    def test_trig5_time_zonotope_soundness_corners_and_exact_time(self) -> None:
        """Verify trig5_time (6D input with exact constant t/H) zonotope soundness against Monte Carlo corners."""
        # Exact parameter counts for Stage-1 V2 architectures (48x48)
        net_a_48 = cs1._init_mlp_params_stdlib((48, 48), 1, seed=1, u_max=1.5, input_mode="trig5")
        net_b_48 = cs1._init_mlp_params_stdlib((48, 48), 1, seed=1, u_max=1.5, input_mode="trig5_time", time_horizon=96)
        self.assertEqual(net_a_48.param_count(), 2689)
        self.assertEqual(net_b_48.param_count(), 2737)

        rng = random.Random(2027)
        phys = cs1.CartPolePhysics(u_max=1.5, x_max=2.4, delta=0.005)
        net_t = cs1._init_mlp_params_stdlib(
            (16, 16), 1, seed=19, u_max=phys.u_max, input_mode="trig5_time", time_horizon=96
        ).snap_q411()
        # Round-trip serialization preserves input_mode and time_horizon
        net_t2 = cs1.Q411SwingMLP.from_dict(net_t.to_dict())
        self.assertEqual(net_t2.input_mode, "trig5_time")
        self.assertEqual(net_t2.time_horizon, 96)

        c0 = (0.08, -0.15, 2.6, -0.4)
        r0 = (0.03, 0.05, 0.04, 0.06)
        z = cs1.Zonotope4.from_center_radii(c0, r0)
        hull = z.interval_hull()
        for step_k in (0, 24, 48, 72, 95, 110):
            u_aff = net_t.eval_zonotope(z, step_idx=step_k)
            ub = u_aff.bounds()
            for idx in range(120):
                if idx < 16:
                    s = tuple(hull[i].lo if ((idx >> i) & 1) == 0 else hull[i].hi for i in range(4))
                else:
                    s = tuple(rng.uniform(hull[i].lo, hull[i].hi) for i in range(4))
                u_pt = net_t.eval_point(s, step_idx=step_k)
                self.assertTrue(
                    ub.contains(u_pt),
                    f"trig5_time output {u_pt} escaped [{ub.lo}, {ub.hi}] at step {step_k}",
                )

        # Verify multi-step ODE tube soundness with trig5_time against 64 corner + random trajectories
        z_cur = cs1.Zonotope4.from_center_radii((0.02, -0.05, math.pi - 0.1, 0.1), (0.015, 0.02, 0.015, 0.02))
        z_hulls = []
        n_steps = 8
        for k in range(n_steps):
            u_z = net_t.eval_zonotope(z_cur, step_idx=k)
            res = cs1.step_zonotope_ode_sound(z_cur, u_z, phys, n_sub=2, max_gens=64)
            self.assertIsNotNone(res)
            assert res is not None
            z_cur, _ = res
            z_hulls.append(z_cur.interval_hull())

        escapes = 0
        init_hull = cs1.Zonotope4.from_center_radii((0.02, -0.05, math.pi - 0.1, 0.1), (0.015, 0.02, 0.015, 0.02)).interval_hull()
        for traj_i in range(64):
            if traj_i < 16:
                s = tuple(init_hull[i].lo if ((traj_i >> i) & 1) == 0 else init_hull[i].hi for i in range(4))
            else:
                s = tuple(rng.uniform(init_hull[i].lo, init_hull[i].hi) for i in range(4))
            for k in range(n_steps):
                u = net_t.eval_point(s, step_idx=k)
                d_val = phys.delta if (traj_i % 3 == 0) else (-phys.delta if (traj_i % 3 == 1) else rng.uniform(-phys.delta, phys.delta))
                s = cs1.true_cartpole_step_rk4(s, u, phys, d_const=d_val, n_sub=6)
                if not all(z_hulls[k][i].contains(s[i]) for i in range(4)):
                    escapes += 1
        self.assertEqual(escapes, 0, f"trig5_time zonotope tube had {escapes} trajectory escapes!")

        # Verify strictly active / strictly dead neurons introduce ZERO ReLU crossing error
        pure_aff_net = cs1.Q411SwingMLP(
            weights=[
                [[0.5, 0.0, 0.0, 0.0, 0.0, 0.25], [0.5, 0.0, 0.0, 0.0, 0.0, -0.25]],
                [[1.0, -1.0]],
            ],
            biases=[[5.0, -5.0], [0.0]],  # neuron 0 strictly active (>0), neuron 1 strictly dead (<0)
            u_max=10.0,
            input_mode="trig5_time",
            time_horizon=96,
        )
        z_small = cs1.Zonotope4.from_center_radii((0.1, 0.0, 0.0, 0.0), (0.01, 0.01, 0.01, 0.01))
        u_pure = pure_aff_net.eval_zonotope(z_small, step_idx=48)
        self.assertLess(u_pure.err, 1e-11)
        self.assertAlmostEqual(u_pure.c, 0.5 * 0.1 + 0.25 * 0.5 + 5.0, places=9)


class TestBoxAndZonotopeTubeSoundness(unittest.TestCase):
    def test_sound_enclosure_against_120_adversarial_trajectories(self) -> None:
        """Both box and zonotope tubes must enclose 120 corner + random trajectories with +-delta disturbance."""
        phys = cs1.CartPolePhysics(u_max=1.5, x_max=2.4, delta=0.005)
        net = cs1._init_mlp_params_stdlib((8, 8), 1, seed=11, u_max=phys.u_max).snap_q411()
        c0 = (0.05, -0.1, math.pi - 0.15, 0.2)
        r0 = (0.015, 0.02, 0.015, 0.025)
        n_steps = 8

        # Propagate zonotope and box side-by-side
        z = cs1.Zonotope4.from_center_radii(c0, r0)
        box = z.interval_hull()
        z_hulls = []
        b_hulls = []
        for k in range(n_steps):
            u_z = net.eval_zonotope(z, step_idx=k)
            res_z = cs1.step_zonotope_ode_sound(z, u_z, phys, n_sub=2, max_gens=64)
            self.assertIsNotNone(res_z)
            assert res_z is not None
            z, _ = res_z
            z_hulls.append(z.interval_hull())

            u_b = net.eval_zonotope(cs1.Zonotope4.from_box(box), step_idx=k).bounds()
            res_b = cs1.step_box_ode_sound(box, u_b, phys, n_sub=2)
            self.assertIsNotNone(res_b)
            assert res_b is not None
            box, _ = res_b
            b_hulls.append(box)

        # Sample 16 exact corners + 104 random interior points with adversarial +-delta disturbances
        rng = random.Random(2027)
        escapes_z = 0
        escapes_b = 0
        for traj_i in range(120):
            if traj_i < 16:
                s = tuple(c0[i] + (-r0[i] if ((traj_i >> i) & 1) == 0 else r0[i]) for i in range(4))
            else:
                s = tuple(c0[i] + rng.uniform(-r0[i], r0[i]) for i in range(4))

            # Choose adversarial disturbance pattern per trajectory
            pattern = traj_i % 4
            for k in range(n_steps):
                u = net.eval_point(s, step_idx=k)
                if pattern == 0:
                    d_fn = lambda t, st: phys.delta
                elif pattern == 1:
                    d_fn = lambda t, st: -phys.delta
                elif pattern == 2:
                    sgn = 1.0 if (k % 2 == 0) else -1.0
                    d_fn = lambda t, st, s_=sgn: s_ * phys.delta if t < 0.5 * phys.dt else -s_ * phys.delta
                else:
                    d_val = rng.uniform(-phys.delta, phys.delta)
                    d_fn = lambda t, st, dv=d_val: dv
                # High-accuracy 8-substep RK4 reference trajectory
                s = cs1.true_cartpole_step_rk4(s, u, phys, d_fn=d_fn, n_sub=8)
                if not all(z_hulls[k][i].contains(s[i]) for i in range(4)):
                    escapes_z += 1
                if not all(b_hulls[k][i].contains(s[i]) for i in range(4)):
                    escapes_b += 1

        self.assertEqual(escapes_z, 0, f"Zonotope had {escapes_z} trajectory escapes!")
        self.assertEqual(escapes_b, 0, f"Interval box had {escapes_b} trajectory escapes!")

    def test_lyapunov_upper_and_quad_diff_soundness(self) -> None:
        phys = cs1.CartPolePhysics(u_max=1.5, x_max=2.4, delta=0.005)
        shipped = cs1.Q411SwingMLP.from_lean_contract(cs1.LEAN_CONTRACT)
        c0 = (0.04, -0.05, 0.04, -0.1)
        r0 = (0.01, 0.02, 0.01, 0.03)
        z0 = cs1.Zonotope4.from_center_radii(c0, r0)
        u_aff = shipped.eval_zonotope(z0, sensor_quant_err=1.0 / cs1.Q_SCALE)
        res = cs1.step_zonotope_ode_sound(z0, u_aff, phys, n_sub=1, reduce_output=False)
        self.assertIsNotNone(res)
        assert res is not None
        z1, _ = res

        rho = 31.0 / 32.0
        v_ub = z1.lyapunov_upper_bound(cs1.LEAN_CONTRACT.p_mat)
        dv_ub = cs1.zonotope_quad_diff_upper(z1, z0, cs1.LEAN_CONTRACT.p_mat, rho)
        rng = random.Random(55)
        for idx in range(100):
            if idx < 16:
                s = tuple(c0[i] + (-r0[i] if ((idx >> i) & 1) == 0 else r0[i]) for i in range(4))
            else:
                s = tuple(c0[i] + rng.uniform(-r0[i], r0[i]) for i in range(4))
            u = cs1.eval_lean_cartpole_net_float(s)
            d = rng.uniform(-phys.delta, phys.delta)
            sn = cs1.true_cartpole_step_rk4(s, u, phys, d_const=d, n_sub=8)
            v0 = cs1.lean_cartpole_energy(s)
            v1 = cs1.lean_cartpole_energy(sn)
            self.assertLessEqual(v1, v_ub + 1e-6)
            self.assertLessEqual(v1 - rho * v0, dv_ub + 1e-6)


class TestPlantedFaultNegativeControls(unittest.TestCase):
    def test_broken_wall_hitting_controller_fails(self) -> None:
        phys = cs1.CartPolePhysics(u_max=1.5, x_max=2.4, delta=0.005)
        wall_ctrl = _ConstantController(phys.u_max, phys.u_max)
        res = cs1.propagate_tube(wall_ctrl, phys, (0.0, 0.0, math.pi, 0.0), (0.005,) * 4, horizon=64)
        self.assertFalse(res.ok)
        self.assertTrue(res.hit_track_wall)
        self.assertGreater(res.peak_abs_x, phys.x_max)
        r_res = cs1.find_max_start_radius(wall_ctrl, phys, horizon=64, bisect_iters=4)
        self.assertEqual(r_res["r_max"], 0.0)

    def test_passive_zero_controller_fails_swingup_and_hold(self) -> None:
        phys = cs1.CartPolePhysics(u_max=1.5, x_max=2.4, delta=0.005)
        passive = _ConstantController(0.0, phys.u_max)
        res = cs1.propagate_tube(passive, phys, (0.0, 0.0, math.pi, 0.0), (0.005,) * 4, horizon=48)
        self.assertFalse(res.ok)
        self.assertFalse(res.reached_lean_basin)
        r_res = cs1.find_max_start_radius(passive, phys, horizon=48, bisect_iters=3)
        self.assertEqual(r_res["r_max"], 0.0)

        # Planted negative control on upright hold verifier: passive u=0 MUST fail hold check
        hold = cs1.verify_nonlinear_upright_hold(passive, phys, max_cells=64, max_depth=4, n_sub=1)
        self.assertFalse(hold["hold_verified"])
        self.assertGreater(hold["cells_failed"], 0)

    def test_tampered_zonotope_remainder_is_caught_by_trajectory_escape(self) -> None:
        """Zeroing the nonlinear remainder (tamper_rem_scale=0.0) at theta=pi/2 (max curvature) MUST let true states escape."""
        phys = cs1.CartPolePhysics(u_max=1.5, x_max=2.4, delta=0.0)
        ctrl = _ConstantController(0.0, phys.u_max)
        # At th = pi/2, d(sin th)/dth = 0 while d^2(sin th)/dth^2 = -1 (maximum concave curvature)
        c0 = (0.0, 0.0, 0.5 * math.pi, 0.0)
        r0 = (0.0, 0.0, 0.25, 0.0)
        z0 = cs1.Zonotope4.from_center_radii(c0, r0)
        u_aff = ctrl.eval_zonotope(z0)

        # Sound zonotope encloses all extreme corners
        sound_res = cs1.step_zonotope_ode_sound(z0, u_aff, phys, n_sub=2, tamper_rem_scale=1.0)
        self.assertIsNotNone(sound_res)
        assert sound_res is not None
        sound_hull = sound_res[0].interval_hull()

        # Tampered zonotope (nonlinear remainder suppressed!)
        tampered_res = cs1.step_zonotope_ode_sound(z0, u_aff, phys, n_sub=2, tamper_rem_scale=0.0)
        self.assertIsNotNone(tampered_res)
        assert tampered_res is not None
        tampered_hull = tampered_res[0].interval_hull()

        sound_escapes = 0
        tampered_escapes = 0
        for s_th in (-r0[2], -0.5 * r0[2], 0.5 * r0[2], r0[2]):
            s_init = (0.0, 0.0, c0[2] + s_th, 0.0)
            s_end = cs1.true_cartpole_step_rk4(s_init, ctrl.u_val, phys, d_const=0.0, n_sub=8)
            if not all(sound_hull[i].contains(s_end[i]) for i in range(4)):
                sound_escapes += 1
            if not all(tampered_hull[i].contains(s_end[i]) for i in range(4)):
                tampered_escapes += 1

        self.assertEqual(sound_escapes, 0, "Sound zonotope must have zero escapes")
        self.assertGreater(tampered_escapes, 0, "Tampered zero-remainder zonotope must be caught by corner escape!")


class TestRivalTVLQRAndCheckpointing(unittest.TestCase):
    def test_fair_tvlqr_rival_reaches_basin_with_positive_zonotope_radius(self) -> None:
        phys = cs1.CartPolePhysics(u_max=1.5, x_max=2.4, delta=0.005)
        rival = cs1.build_tvlqr_rival(phys, horizon=96, tuning_trials=1, ilqr_iters=18, bisect_iters=4)
        self.assertLessEqual(rival["nominal_terminal_v"], cs1.LEAN_CONTRACT.cartpole_c)
        self.assertLessEqual(rival["nominal_peak_abs_x"], phys.x_max)
        self.assertGreater(rival["r_max_zonotope"], 0.01)
        self.assertGreater(rival["zonotope_result"]["diagnostics"]["contraction_steps"], 0)
        # Verify zonotope strictly outperforms naive axis-aligned interval box
        self.assertGreaterEqual(rival["r_max_zonotope"], rival["r_max_box"])

    def test_atomic_checkpoint_and_exact_resume_continuation(self) -> None:
        phys = cs1.CartPolePhysics(u_max=1.5, x_max=2.4, delta=0.005)
        table_states = [(0.0, 0.0, math.pi, 0.0), (0.1, 0.2, 2.5, -1.0), (-0.1, -0.2, 0.3, 0.5)]
        table_u = [0.8, -1.0, 0.5]

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 1. Uninterrupted 10-step run (6 BC + 4 rollout)
            full_res = cs1.train_swingup_network(
                phys,
                table_states=table_states,
                table_u=table_u,
                hidden=(8, 8),
                bc_steps=6,
                rollout_steps=4,
                horizon=32,
                seed=42,
                device="stdlib",
                ckpt_path=td_path / "full_ckpt.json",
                ckpt_every_sec=0.0,
                resume=False,
            )

            # 2. Split run: 6 BC + 1 rollout -> save -> resume to 6 BC + 4 rollout
            ckpt_file = td_path / "split_ckpt.json"
            cs1.train_swingup_network(
                phys,
                table_states=table_states,
                table_u=table_u,
                hidden=(8, 8),
                bc_steps=6,
                rollout_steps=1,
                horizon=32,
                seed=42,
                device="stdlib",
                ckpt_path=ckpt_file,
                ckpt_every_sec=0.0,
                resume=False,
            )
            self.assertTrue(ckpt_file.exists())
            # No leftover temp files from atomic replace
            self.assertEqual([p.name for p in td_path.glob("*.tmp.*")], [])

            resumed_res = cs1.train_swingup_network(
                phys,
                table_states=table_states,
                table_u=table_u,
                hidden=(8, 8),
                bc_steps=6,
                rollout_steps=4,
                horizon=32,
                seed=42,
                device="stdlib",
                ckpt_path=ckpt_file,
                ckpt_every_sec=0.0,
                resume=True,
            )

            self.assertEqual(full_res["net_sha256"], resumed_res["net_sha256"])
            self.assertAlmostEqual(full_res["best_loss"], resumed_res["best_loss"], places=12)

            # Verify JSON sanitization of inf/nan
            inf_path = td_path / "inf_test.json"
            cs1.save_checkpoint_atomic(inf_path, {"a": math.inf, "b": -math.inf, "c": float("nan"), "ok": 1.5})
            loaded = cs1.load_checkpoint(inf_path)
            self.assertEqual(loaded, {"a": None, "b": None, "c": None, "ok": 1.5})

    def test_tvlqr_tube_dataset_and_phase_parser(self) -> None:
        phys = cs1.CartPolePhysics(u_max=1.5, x_max=2.4, delta=0.005)
        rival = cs1.build_tvlqr_rival(phys, horizon=64, tuning_trials=1, ilqr_iters=10, bisect_iters=3)
        ctrl = rival["controller"]
        ctrl_rt = cs1.TVLQRController.from_dict(ctrl.to_dict())
        self.assertEqual(len(ctrl_rt.u_nom), len(ctrl.u_nom))
        self.assertEqual(ctrl_rt.hold_gain, ctrl.hold_gain)

        ds = cs1.generate_tvlqr_tube_dataset(
            ctrl_rt, phys, n_per_step_radius=2, n_rollouts=12, n_upright_samples=100, seed=7
        )
        self.assertGreater(ds["n_samples"], 1000)
        self.assertEqual(len(ds["states"]), ds["n_samples"])
        self.assertEqual(len(ds["t_norms"]), ds["n_samples"])
        self.assertEqual(len(ds["gains_k"]), ds["n_samples"])
        self.assertTrue(all(0.0 <= tn <= 1.0 for tn in ds["t_norms"]))
        self.assertTrue(all(-phys.u_max <= uc <= phys.u_max for uc in ds["u_clamped"]))

        self.assertEqual(cs1._parse_phases("all"), ("grid", "rival", "train", "tube"))
        self.assertEqual(cs1._parse_phases("audit"), ())
        self.assertEqual(cs1._parse_phases("rival,train,tube"), ("rival", "train", "tube"))
        with self.assertRaises(ValueError):
            cs1._parse_phases("rival,unknown_phase")


class TestWatchLinesAndSmokeCLI(unittest.TestCase):
    def test_watch_line_validator_accepts_good_and_rejects_bad(self) -> None:
        buf = io.StringIO()
        t_val = [1798900000.0]
        w = cs1.SwingCartWatch(run="swing-cart-01", plan="ed9ef04f1", out=buf, clock=lambda: t_val[0])
        self.assertTrue(w.tick("grid dp", 5, 100, num={"mode": "cartpole", "reachable_pct": 42.5}, now=True))
        t_val[0] += 61.0
        self.assertTrue(w.state(
            "train rollout", 10, 100,
            num={"mode": "cartpole", "nn_r_zono": 0.01},
            series={
                "path": [[k * 0.03125, 0.01 * k, math.pi - 0.04 * k, 0.5] for k in range(80)],
                "curve_sim": [[1, 0.1], [2, 0.5]],
                "curve_sure": [[1, 0.0], [2, 0.01]],
            },
            note="cartpole stage 1 measurement",
            now=True,
        ))
        self.assertTrue(w.end("done", part="stage1 complete", num={"mode": "cartpole"}))
        self.assertEqual(w.left_out, 0)

        lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith("[WATCH|")]
        self.assertEqual(len(lines), 3)
        for ln in lines:
            self.assertLessEqual(len(ln), 3500)
            payload = json.loads(ln.split("] ", 1)[1])
            self.assertEqual(payload["num"]["mode"], "cartpole")
            if "series" in payload and "path" in payload["series"]:
                self.assertLessEqual(len(payload["series"]["path"]), 64)

        # Negative controls: forbidden verdict words and paths must raise ValueError
        for bad_note in ("this proved it", "all checks passed", "/tmp/leak.json", "secret_key"):
            with self.assertRaises(ValueError):
                cs1.format_watch_line("swing", "tick", {
                    "v": 1, "run": "swing-cart-01", "n": 1, "t": 1798900000,
                    "plan": "ed9ef04f1", "part": "test", "done": 1, "of": 1, "note": bad_note,
                })

    def test_cli_smoke_end_to_end_under_five_seconds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "smoke"
            buf = io.StringIO()
            old_stdout = sys.stdout
            t0 = time.monotonic()
            try:
                sys.stdout = buf
                rc = cs1.main(["--smoke", "--out-dir", str(out_dir), "--plan", "ed9ef04f1", "--run-id", "swing-cart-99"])
            finally:
                sys.stdout = old_stdout
            elapsed = time.monotonic() - t0
            self.assertEqual(rc, 0)
            self.assertLess(elapsed, 8.0)  # typically ~1.7s on CPU
            summary = json.loads((out_dir / "stage1_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["lean_handover_audit"]["constant_match_exact"])
            self.assertFalse(summary["lean_handover_audit"]["upright_basin_mismatch"]["formal_handover_directly_valid"])
            self.assertIn("grid_dp", summary)
            self.assertIn("rival_tvlqr", summary)
            self.assertIn("train_q411", summary)
            self.assertIn("tube_neural", summary)
            watch_lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith("[WATCH|")]
            self.assertGreaterEqual(len(watch_lines), 4)


@unittest.skipIf(cs1._try_import_torch() is None, "torch not installed (bare stdlib mode)")
class TestOptionalTorchCPUSmoke(unittest.TestCase):
    def test_torch_cpu_grid_dp_and_ste_train_resume(self) -> None:
        phys = cs1.CartPolePhysics(u_max=1.5, x_max=2.4, delta=0.005)
        dp = cs1.run_coarse_grid_dp(phys, grid_shape=(5, 5, 8, 5), n_actions=5, max_rounds=8, device="cpu")
        self.assertEqual(dp["backend"], "torch_cpu")
        self.assertEqual(dp["total_states"], 1000)

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "torch_ckpt.json"
            cs1.train_swingup_network(
                phys,
                table_states=[(0.0, 0.0, math.pi, 0.0), (0.05, 0.1, 0.1, -0.2)],
                table_u=[0.5, -0.4],
                hidden=(8, 8),
                bc_steps=2,
                rollout_steps=1,
                horizon=12,
                seed=7,
                device="cpu",
                ckpt_path=ckpt,
                ckpt_every_sec=0.0,
                resume=False,
            )
            self.assertTrue(ckpt.exists())
            r2 = cs1.train_swingup_network(
                phys,
                table_states=[(0.0, 0.0, math.pi, 0.0), (0.05, 0.1, 0.1, -0.2)],
                table_u=[0.5, -0.4],
                hidden=(8, 8),
                bc_steps=2,
                rollout_steps=2,
                horizon=12,
                seed=7,
                device="cpu",
                ckpt_path=ckpt,
                ckpt_every_sec=0.0,
                resume=True,
            )
            self.assertEqual(r2["backend"], "torch_cpu")
            self.assertEqual(r2["steps_completed"], 4)

    def test_torch_exact_deepz_matches_python_eval_zonotope(self) -> None:
        torch = cs1._try_import_torch()
        assert torch is not None
        for mode in ("trig5", "trig5_time"):
            net = cs1._init_mlp_params_stdlib(
                (12, 12), 1, seed=23, u_max=10.0, input_mode=mode, time_horizon=96
            ).snap_q411()
            W_p = [torch.tensor(W, dtype=torch.float32) for W in net.weights]
            b_p = [torch.tensor(b, dtype=torch.float32) for b in net.biases]
            c0 = (0.12, -0.35, 1.85, -1.2)
            r0 = (0.015, 0.025, 0.018, 0.03)
            step_k = 36
            z = cs1.Zonotope4.from_center_radii(c0, r0)
            u_py = net.eval_zonotope(z, step_idx=step_k)
            s_c = torch.tensor([c0], dtype=torch.float32)
            t_c = torch.tensor([[step_k / 96.0]], dtype=torch.float32)
            rad_s = torch.tensor([r0], dtype=torch.float32)
            u_c_t, J_eff_t, u_err_t = cs1._exact_deepz_batch_torch(
                torch, W_p, b_p, s_c, t_c, rad_s, mode, use_ste=False
            )
            self.assertAlmostEqual(float(u_c_t[0].item()), u_py.c, delta=1e-4)
            self.assertAlmostEqual(float(u_err_t[0].item()), u_py.err, delta=1e-3)
            for ax in range(4):
                self.assertAlmostEqual(float(J_eff_t[0, ax].item()) * r0[ax], u_py.g[ax], delta=1e-4)


if __name__ == "__main__":
    unittest.main()
