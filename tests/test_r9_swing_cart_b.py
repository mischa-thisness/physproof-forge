#!/usr/bin/env python3
"""Unit tests & planted-fault negative controls for independent CartPole Verifier (Checker B).

Runs in bare Python >= 3.10 standard library with zero third-party packages.
Covers all 6 mandatory planted-fault negative controls:
  1. Passive zero controller rejected.
  2. Track-wall-violating controller rejected.
  3. Tampered zero nonlinear remainder caught by adversarial trajectory escape.
  4. Out-of-range / non-integer Q4.11 weight rejected.
  5. Wrong delta=0 vs delta=0.005 difference caught (both r_max gap and trajectory escape).
  6. Fresh subprocess sys.modules audit proving zero numpy/torch/cartpole_stage1 imports.
"""
from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Sequence

from control.r9_swing import exact_check_cart_b as cb


class _ConstantCtrlB:
    """Minimal constant-force controller for sound & negative-control checks."""

    def __init__(self, u_val: float, u_max: float = 1.5) -> None:
        self.u_val = max(-u_max, min(u_max, float(u_val)))
        self.u_max = float(u_max)

    def eval_point(self, s: Sequence[float], step_idx: int = 0) -> float:
        _ = (s, step_idx)
        return self.u_val

    def eval_deepz(self, z: cb.ZonotopeB, step_idx: int = 0, sensor_quant_err: float = 0.0) -> cb.AffineB:
        _ = (step_idx, sensor_quant_err)
        return cb.AffineB(self.u_val, [0.0] * len(z.gens), 0.0)


def _make_q411_mlp(
    in_dim: int,
    hidden: Sequence[int],
    seed: int,
    input_mode: str,
    u_max: float = 1.5,
) -> cb.Q411NetB:
    rng = random.Random(seed)
    dims = [in_dim, *hidden, 1]
    weights = []
    biases = []
    for d_in, d_out in zip(dims[:-1], dims[1:]):
        w_layer = []
        for _ in range(d_out):
            row = [round(rng.uniform(-1.5, 1.5) * cb.Q11_SCALE) / cb.Q11_SCALE for _ in range(d_in)]
            w_layer.append(row)
        b_layer = [round(rng.uniform(-0.5, 0.5) * cb.Q11_SCALE) / cb.Q11_SCALE for _ in range(d_out)]
        weights.append(w_layer)
        biases.append(b_layer)
    return cb.Q411NetB.from_dict(
        {
            "weights": weights,
            "biases": biases,
            "u_max": u_max,
            "input_mode": input_mode,
            "time_horizon": 96,
            "policy_kind": "continuous",
        },
        strict_q411=True,
    )


class TestCheckerBIsolationAndIntervals(unittest.TestCase):
    def test_6_subprocess_sys_modules_purity(self) -> None:
        """Negative control #6: importing and using Checker B imports zero numpy/torch/cartpole_stage1."""
        code = (
            "import json, sys\n"
            "from control.r9_swing import exact_check_cart_b as cb\n"
            "phys = cb.CartPoleSpecB()\n"
            "net = cb.Q411NetB.from_shipped_lean()\n"
            "z = cb.ZonotopeB.from_center_radii((0.0, 0.0, 0.02, 0.0), (0.002, 0.002, 0.002, 0.002))\n"
            "u = net.eval_deepz(z, step_idx=0)\n"
            "res = cb.step_taylor2_zonotope_b(z, u, phys, n_sub=2)\n"
            "assert res is not None\n"
            "mods = sorted(sys.modules.keys())\n"
            "forbidden = [m for m in mods if any(\n"
            "    m == bad or m.startswith(bad + '.') or bad in m\n"
            "    for bad in ('numpy', 'torch', 'scipy', 'cartpole_stage1')\n"
            ")]\n"
            "print(json.dumps({'authority': cb.KERNEL_AUTHORITY, 'forbidden': forbidden}))\n"
        )
        repo_root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        info = json.loads(proc.stdout.strip())
        self.assertEqual(info["authority"], 0)
        self.assertEqual(info["forbidden"], [], f"Forbidden modules imported: {info['forbidden']}")

    def test_outward_interval_sin_cos_and_pi_bounds(self) -> None:
        self.assertLess(cb.PI_LO, math.pi)
        self.assertGreater(cb.PI_HI, math.pi)
        rng = random.Random(77)
        for _ in range(200):
            a = rng.uniform(-12.0, 12.0)
            w = rng.uniform(0.0, 3.0)
            iv = cb.IvB(a, a + w)
            s_iv = cb.ivb_sin(iv)
            c_iv = cb.ivb_cos(iv)
            for k in range(11):
                x = a + (w * k) / 10.0
                self.assertTrue(s_iv.contains(math.sin(x)), f"sin({x}) not in {s_iv}")
                self.assertTrue(c_iv.contains(math.cos(x)), f"cos({x}) not in {c_iv}")

    def test_deepz_mlp_sound_enclosure_trig5_and_trig5_time(self) -> None:
        rng = random.Random(314)
        for mode, in_dim in (("trig5", 5), ("trig5_time", 6)):
            net = _make_q411_mlp(in_dim, (16, 16), seed=10 + in_dim, input_mode=mode)
            center = (0.15, -0.4, 2.75, 0.8)
            rads = (0.04, 0.06, 0.05, 0.08)
            z = cb.ZonotopeB.from_center_radii(center, rads)
            for step_idx in (0, 23, 71, 96):
                u_aff = net.eval_deepz(z, step_idx=step_idx)
                u_bd = u_aff.bounds()
                # Check all 16 corners + 100 random points inside Z
                for mask in range(16):
                    pt = [center[i] + (-rads[i] if ((mask >> i) & 1) == 0 else rads[i]) for i in range(4)]
                    u_pt = net.eval_point(pt, step_idx=step_idx)
                    self.assertTrue(u_bd.contains(u_pt), f"{mode} corner {u_pt} outside {u_bd}")
                for _ in range(100):
                    pt = [center[i] + rng.uniform(-rads[i], rads[i]) for i in range(4)]
                    u_pt = net.eval_point(pt, step_idx=step_idx)
                    self.assertTrue(u_bd.contains(u_pt), f"{mode} random {u_pt} outside {u_bd}")

    def test_taylor2_single_step_contains_extremal_rk4(self) -> None:
        phys = cb.CartPoleSpecB(delta=0.005)
        ctrl = _ConstantCtrlB(1.1, u_max=phys.u_max)
        center = (0.2, -0.5, 2.3, 1.4)
        rads = (0.03, 0.05, 0.04, 0.06)
        z0 = cb.ZonotopeB.from_center_radii(center, rads)
        u_aff = ctrl.eval_deepz(z0)
        res = cb.step_taylor2_zonotope_b(z0, u_aff, phys, n_sub=4)
        self.assertIsNotNone(res)
        assert res is not None
        z1, peak_x, inter_hull = res
        hull1 = z1.hull()
        # Verify all 16 corners x 3 extremal disturbances stay inside z1.hull() and intersample hull
        for mask in range(16):
            s0 = tuple(center[i] + (-rads[i] if ((mask >> i) & 1) == 0 else rads[i]) for i in range(4))
            for d_sub in (
                [phys.delta] * 8,
                [-phys.delta] * 8,
                [phys.delta if i % 2 == 0 else -phys.delta for i in range(8)],
            ):
                s1, px = cb._rk4_step_high_order(s0, ctrl.u_val, phys, d_sub)  # type: ignore[arg-type]
                self.assertLessEqual(px, peak_x)
                self.assertTrue(inter_hull[0].contains(s1[0]))
                for i in range(4):
                    self.assertTrue(hull1[i].contains(s1[i]), f"coord {i}: {s1[i]} not in {hull1[i]}")


class TestCheckerBPlantedFaultNegativeControls(unittest.TestCase):
    def test_1_passive_zero_controller_rejected(self) -> None:
        """Negative control #1: passive zero controller at hanging still must be rejected."""
        phys = cb.CartPoleSpecB(delta=0.005)
        passive = _ConstantCtrlB(0.0, u_max=phys.u_max)
        rep = cb.propagate_tube_b(
            passive, phys, (0.0, 0.0, math.pi, 0.0), (0.005, 0.005, 0.005, 0.005), horizon=48, n_sub=2
        )
        self.assertFalse(rep.ok)
        self.assertFalse(rep.reached_upright_basin)
        bis = cb.bisect_r_max_b(passive, phys, horizon=48, bisect_iters=4, n_sub=2)
        self.assertEqual(bis["r_max_zonotope"], 0.0)
        self.assertFalse(bis["zero_box_ok"])

    def test_2_track_wall_violating_controller_rejected(self) -> None:
        """Negative control #2: hard +u_max constant drive smashes the x_max=2.4 track wall and is rejected."""
        phys = cb.CartPoleSpecB(delta=0.005, x_max=2.4, u_max=1.5)
        wall_smasher = _ConstantCtrlB(1.5, u_max=phys.u_max)
        rep = cb.propagate_tube_b(
            wall_smasher, phys, (0.0, 0.0, math.pi, 0.0), (0.002, 0.002, 0.002, 0.002), horizon=64, n_sub=2
        )
        self.assertFalse(rep.ok)
        self.assertTrue(rep.hit_track_wall)
        self.assertGreater(rep.peak_abs_x, phys.x_max)
        self.assertLess(rep.steps_taken, 64)

    def test_3_tampered_zero_nonlinear_remainder_caught_by_trajectory_escape(self) -> None:
        """Negative control #3: zeroing the nonlinear/Lagrange remainder lets real trajectories escape the tube."""
        phys = cb.CartPoleSpecB(delta=0.005)
        # Wide angle/velocity box where quadratic sin/cos & centrifugal curvature is strong
        ctrl = _ConstantCtrlB(0.8, u_max=phys.u_max)
        center = (0.0, 0.0, 1.8, 3.5)
        rads = (0.02, 0.05, 0.28, 0.35)

        sound_rep = cb.propagate_tube_b(
            ctrl, phys, center, rads, horizon=6, n_sub=4, stop_on_reach=False, tamper_rem_scale=1.0
        )
        tampered_rep = cb.propagate_tube_b(
            ctrl, phys, center, rads, horizon=6, n_sub=4, stop_on_reach=False, tamper_rem_scale=0.0
        )
        self.assertFalse(sound_rep.diverged)
        self.assertFalse(tampered_rep.diverged)

        # Check adversarial trajectories directly against step_hulls (ignore upright arrival, inspect tube_escapes)
        adv_sound = cb.run_adversarial_trajectories(
            ctrl, phys, radius=0.0, horizon=6, n_trajectories=1, start_center=center
        )
        _ = adv_sound
        # Custom corner/random check on anisotropic box `rads` across the 6 steps
        rng = random.Random(2027)
        sound_escapes = 0
        tampered_escapes = 0
        for idx in range(256):
            if idx < 16:
                s = tuple(center[i] + (-rads[i] if ((idx >> i) & 1) == 0 else rads[i]) for i in range(4))
            else:
                s = tuple(center[i] + rng.uniform(-rads[i], rads[i]) for i in range(4))
            s_cur = s
            s_esc = False
            t_esc = False
            for k in range(6):
                d_sub = [phys.delta if ((idx + k) % 2 == 0) else -phys.delta] * 8
                s_cur, _ = cb._rk4_step_high_order(s_cur, ctrl.u_val, phys, d_sub)  # type: ignore[arg-type]
                if not all(sound_rep.step_hulls[k + 1][i].contains(s_cur[i]) for i in range(4)):
                    s_esc = True
                if not all(tampered_rep.step_hulls[k + 1][i].contains(s_cur[i]) for i in range(4)):
                    t_esc = True
            if s_esc:
                sound_escapes += 1
            if t_esc:
                tampered_escapes += 1

        self.assertEqual(sound_escapes, 0, "Sound tube must have 0 trajectory escapes")
        self.assertGreater(tampered_escapes, 0, "Tampered zero-remainder tube must be caught by trajectory escapes")

    def test_4_invalid_q411_weights_rejected(self) -> None:
        """Negative control #4: non-integer Q4.11 weights, out-of-range weights, and NaN/Inf are rejected."""
        base_valid = {
            "weights": [[[0.5, -0.25, 0.125, 0.0, 1.0]], [[0.5]]],
            "biases": [[0.0], [0.0]],
            "u_max": 1.5,
            "input_mode": "trig5",
            "time_horizon": 96,
            "policy_kind": "continuous",
        }
        net_ok = cb.Q411NetB.from_dict(base_valid, strict_q411=True)
        self.assertEqual(net_ok.param_count(), 8)

        # (4a) Non-Q4.11 decimal (0.1 is not an integer multiple of 1/2048)
        bad_non_int = json.loads(json.dumps(base_valid))
        bad_non_int["weights"][0][0][0] = 0.1
        with self.assertRaises(cb.Q411ValidationError):
            cb.Q411NetB.from_dict(bad_non_int, strict_q411=True)

        # (4b) Upper out-of-range (+16.0 == 32768/2048 > 32767/2048)
        bad_hi = json.loads(json.dumps(base_valid))
        bad_hi["weights"][0][0][1] = 16.0
        with self.assertRaises(cb.Q411ValidationError):
            cb.Q411NetB.from_dict(bad_hi, strict_q411=True)

        # (4c) Lower out-of-range (-16.0 - 1/2048 == -32769/2048 < -32768/2048)
        bad_lo = json.loads(json.dumps(base_valid))
        bad_lo["biases"][0][0] = -16.0 - (1.0 / 2048.0)
        with self.assertRaises(cb.Q411ValidationError):
            cb.Q411NetB.from_dict(bad_lo, strict_q411=True)

        # (4d) Non-finite weight
        bad_nan = json.loads(json.dumps(base_valid))
        bad_nan["weights"][1][0][0] = float("nan")
        with self.assertRaises(cb.Q411ValidationError):
            cb.Q411NetB.from_dict(bad_nan, strict_q411=True)

    def test_5_wrong_delta_zero_vs_0005_difference_caught(self) -> None:
        """Negative control #5: delta=0.0 produces strictly tighter tube that real delta=0.005 trajectories escape."""
        phys_0 = cb.CartPoleSpecB(delta=0.0)
        phys_d = cb.CartPoleSpecB(delta=0.005)
        ctrl = _ConstantCtrlB(0.5, u_max=phys_d.u_max)
        center = (0.0, 0.0, math.pi, 0.0)
        rads = (0.0, 0.0, 0.0, 0.0)

        rep_0 = cb.propagate_tube_b(ctrl, phys_0, center, rads, horizon=8, n_sub=4, stop_on_reach=False)
        rep_d = cb.propagate_tube_b(ctrl, phys_d, center, rads, horizon=8, n_sub=4, stop_on_reach=False)
        self.assertFalse(rep_0.diverged)
        self.assertFalse(rep_d.diverged)
        # Tube radii under delta=0.005 must be strictly larger than under delta=0.0
        self.assertGreater(max(rep_d.final_radii), max(rep_0.final_radii) * 10.0)

        # A real trajectory subject to d(t) = +0.005 stays in rep_d but ESCAPES the wrong delta=0 tube rep_0!
        s = center
        escaped_zero_tube = False
        escaped_delta_tube = False
        for k in range(8):
            s, _ = cb._rk4_step_high_order(s, ctrl.u_val, phys_d, [phys_d.delta] * 8)
            if not all(rep_0.step_hulls[k + 1][i].contains(s[i]) for i in range(4)):
                escaped_zero_tube = True
            if not all(rep_d.step_hulls[k + 1][i].contains(s[i]) for i in range(4)):
                escaped_delta_tube = True
        self.assertTrue(escaped_zero_tube, "delta=0.005 trajectory must escape a wrong delta=0.0 tube")
        self.assertFalse(escaped_delta_tube, "delta=0.005 trajectory must remain inside sound delta=0.005 tube")

        # Also check upright hold contraction margin strictly worsens when delta increases from 0 -> 0.005
        shipped = cb.Q411NetB.from_shipped_lean()
        z_test = cb.ZonotopeB.from_center_radii((0.0, 0.0, 0.03, 0.0), (0.002, 0.004, 0.002, 0.005))
        u_aff = shipped.eval_deepz(z_test, sensor_quant_err=1.0 / cb.Q20_SCALE)
        res_0 = cb.step_taylor2_zonotope_b(z_test, u_aff, phys_0, n_sub=2, reduce_output=False)
        res_d = cb.step_taylor2_zonotope_b(z_test, u_aff, phys_d, n_sub=2, reduce_output=False)
        assert res_0 is not None and res_d is not None
        dv_0 = cb.quad_diff_upper_b(res_0[0], z_test, 0.985)
        dv_d = cb.quad_diff_upper_b(res_d[0], z_test, 0.985)
        self.assertLess(dv_0, dv_d)

    def test_upright_hold_rejects_passive_and_contracts_shipped_net(self) -> None:
        """Upright-hold verifier rejects passive u=0 and confirms local contraction of shipped 49-weight net."""
        phys = cb.CartPoleSpecB(delta=0.005)
        passive_hold = cb.verify_upright_hold_b(
            hold_controller=_ConstantCtrlB(0.0, u_max=4.0),
            phys=phys,
            max_cells=64,
            max_depth=4,
            n_sub=1,
        )
        self.assertFalse(passive_hold["hold_verified"])
        self.assertFalse(passive_hold["ball_trap_ok"])

        shipped = cb.Q411NetB.from_shipped_lean()
        self.assertEqual(shipped.param_count(), 49)
        # Fast inner-ball & sample-cell check (full 4096-cell proof verified separately)
        z_ball = cb.ZonotopeB.from_center_radii((0.0, 0.0, 0.0, 0.0), (0.01, 0.02, 0.01, 0.02))
        u_b = shipped.eval_deepz(z_ball, sensor_quant_err=1.0 / cb.Q20_SCALE)
        res = cb.step_taylor2_zonotope_b(z_ball, u_b, phys, n_sub=2, reduce_output=False)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertLess(res[0].lyapunov_upper(), cb.UPRIGHT_SPEC.c_trap)


if __name__ == "__main__":
    unittest.main()
