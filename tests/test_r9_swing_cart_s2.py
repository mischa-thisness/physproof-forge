#!/usr/bin/env python3
"""Unit & smoke tests for Round 9 SWING CartPole Stage-2 differentiable DeepZ pipeline.

Must pass in bare Python >= 3.10 standard library with zero third-party packages installed.
Optional PyTorch CPU micro-smoke test verifies differentiable DeepZ autograd when torch is present
(never touches GPU and never runs full Stage 2 training).
"""
from __future__ import annotations

import io
import json
import math
import re
import tempfile
import unittest
from pathlib import Path

from control.r9_swing import cartpole_stage1 as cs1
from control.r9_swing import cartpole_stage2 as cs2
from control.r9_swing import exact_check_cart_b as cb

_WATCH_LINE_RE = re.compile(r"^\[WATCH\|([a-z]+)\|([a-z]+)\] (\{.*\})$")
_WATCH_BAD_TEXT_RE = re.compile(
    r"[/\\@]|://|token|secret|passw|\bkeys?\b|\b(?:passed|proved|confirmed|refuted|verdict|first ever)\b",
    re.I,
)


class TestStage2StdlibPurityAndCurriculum(unittest.TestCase):
    def test_module_does_not_eagerly_import_torch_or_numpy(self) -> None:
        self.assertEqual(cs2.KERNEL_AUTHORITY, 0)
        self.assertNotIn("torch", cs2.__dict__)
        self.assertNotIn("numpy", cs2.__dict__)
        self.assertEqual(cs2.DEFAULT_SEEDS, (101, 202, 303))
        self.assertEqual(cs2.DEFAULT_CURRICULUM, (0.005, 0.015, 0.025, 0.035))

    def test_target_architecture_weight_counts(self) -> None:
        net_time = cs1._init_mlp_params_stdlib(
            (48, 48), 1, seed=101, u_max=1.5, input_mode="trig5_time", time_horizon=96
        ).snap_q411()
        net_auto = cs1._init_mlp_params_stdlib(
            (48, 48), 1, seed=101, u_max=1.5, input_mode="trig5", time_horizon=96
        ).snap_q411()
        self.assertEqual(net_time.param_count(), 2737)
        self.assertEqual(net_auto.param_count(), 2689)
        self.assertLessEqual(net_time.param_count(), 3000)
        self.assertLessEqual(net_auto.param_count(), 3000)
        # Both must pass strict Q4.11 validation in Checker B
        cb_time = cb.Q411NetB.from_dict(net_time.to_dict(), strict_q411=True)
        cb_auto = cb.Q411NetB.from_dict(net_auto.to_dict(), strict_q411=True)
        self.assertEqual(cb_time.param_count(), 2737)
        self.assertEqual(cb_auto.param_count(), 2689)

    def test_progressive_radius_curriculum_progression_and_roundtrip(self) -> None:
        curr = cs2.RadiusCurriculum(stages=(0.005, 0.015, 0.025, 0.035), patience_advance=2)
        self.assertAlmostEqual(curr.current_radius, 0.005)
        self.assertFalse(curr.update_surrogate(0.80, hit_wall=False))
        self.assertTrue(curr.update_surrogate(0.75, hit_wall=False))
        self.assertAlmostEqual(curr.current_radius, 0.015)

        # Wall hit resets streak
        self.assertFalse(curr.update_surrogate(0.70, hit_wall=True))
        self.assertEqual(curr.streak_pass, 0)

        # Exact probe certifying 0.026 jumps straight to 0.035 stage
        self.assertTrue(curr.update_exact_probe(0.026))
        self.assertAlmostEqual(curr.current_radius, 0.035)
        self.assertAlmostEqual(curr.best_r_cert, 0.026)

        reloaded = cs2.RadiusCurriculum.from_dict(curr.to_dict())
        self.assertEqual(reloaded.to_dict(), curr.to_dict())

    def test_smooth_tvlqr_teacher_preserves_horizon_and_finite_gains(self) -> None:
        phys = cs1.CartPolePhysics(u_max=1.5, x_max=2.4, delta=0.005)
        riv = cs1.build_tvlqr_rival(phys, horizon=16, tuning_trials=1, ilqr_iters=3, bisect_iters=2)
        tv = riv["controller"]
        sm = cs2._compute_smooth_tvlqr_teacher(tv, phys)
        self.assertEqual(len(sm.u_nom), len(tv.u_nom))
        self.assertEqual(len(sm.gains_K), len(tv.gains_K))
        self.assertEqual(sm.hold_gain, tv.hold_gain)
        for K in sm.gains_K:
            self.assertTrue(all(math.isfinite(v) for v in K))


class TestStage2SmokeResumeDualVerifyAndWatch(unittest.TestCase):
    def test_smoke_pipeline_dual_verify_resume_and_watch_lines(self) -> None:
        """Fast pure-stdlib smoke run verifying both models, multi-seed, resume, dual-check, and watch lines."""
        phys = cs1.CartPolePhysics(u_max=1.5, x_max=2.4, delta=0.005)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "s2_smoke"
            watch_buf = io.StringIO()
            watch = cs1.SwingCartWatch(
                run="swing-cart-s2-smoke",
                plan="0ef1770ce",
                out=watch_buf,
                clock=lambda: 1798900000.0,
                tick_s=0.0,
                state_s=0.0,
            )

            res = cs2.run_stage2_pipeline(
                phys=phys,
                models=("trig5_time", "trig5"),
                seeds=(101, 202),
                hidden=(8, 8),
                horizon=20,
                warmup_steps=2,
                tube_steps=2,
                curriculum_radii=(0.005, 0.015, 0.025, 0.035),
                rival_trials=1,
                ilqr_iters=4,
                bisect_iters=3,
                n_sub_b=2,
                n_adv_trajectories=24,
                hold_continuation_steps=4,
                verify_hold=False,
                device="stdlib",
                out_dir=out_dir,
                ckpt_every_sec=0.0,
                resume=False,
                watch=watch,
                eval_probes=False,
            )

            self.assertEqual(res["schema"], "r9-swing-cart-stage2/v1")
            self.assertEqual(res["status"], "computed_not_proved")
            self.assertEqual(res["checkpoint_rule"], "final_step_q411")
            self.assertEqual(len(res["runs"]), 4)
            self.assertIn("trig5_time", res["aggregates"])
            self.assertIn("trig5", res["aggregates"])

            for mode in ("trig5_time", "trig5"):
                for seed in (101, 202):
                    rk = f"{mode}_s{seed}"
                    self.assertIn(rk, res["runs"])
                    self.assertEqual(res["runs"][rk]["checkpoint_rule"], "final_step_q411")
                    dv = res["runs"][rk]["dual_verification"]
                    self.assertEqual(dv["checker_b_bisection"]["checker_id"], "cartpole_checker_b")
                    self.assertIn("r_max_stage1", dv)
                    self.assertIn("r_max_checker_b", dv)
                    self.assertIn("r_dual_both_ok", dv)
                    self.assertIn("stage1_at_dual", dv)
                    self.assertIn("checker_b_at_dual", dv)
                    expected_dual = min(dv["r_max_stage1"], dv["r_max_checker_b"]) if dv["r_dual_both_ok"] else 0.0
                    self.assertEqual(dv["r_max_dual"], expected_dual)
                    self.assertEqual(dv["adversarial_trajectories"]["n_trajectories"], 80)
                    self.assertTrue((out_dir / f"stage2_q411_{rk}.json").exists())
                    self.assertTrue((out_dir / f"stage2_ckpt_{rk}.json").exists())
                    self.assertTrue((out_dir / f"stage2_eval_{rk}.json").exists())

            # Validate EVERY emitted watch line strictly (0 bad lines)
            lines = [ln for ln in watch_buf.getvalue().splitlines() if ln.strip()]
            self.assertGreaterEqual(len(lines), 5)
            for ln in lines:
                self.assertLessEqual(len(ln), 3500)
                m = _WATCH_LINE_RE.match(ln)
                self.assertIsNotNone(m, f"Malformed watch line: {ln}")
                assert m is not None
                job, kind, raw_json = m.groups()
                self.assertEqual(job, "swing")
                self.assertIn(kind, ("tick", "state", "end"))
                payload = json.loads(raw_json)
                # Re-validate through format_watch_line (strict watch_line.py rules)
                reformatted = cs1.format_watch_line(job, kind, payload)
                self.assertTrue(reformatted.startswith(f"[WATCH|{job}|{kind}] "))
                for fld in ("part", "note"):
                    if fld in payload:
                        self.assertIsNone(_WATCH_BAD_TEXT_RE.search(str(payload[fld])), f"Forbidden text in {ln}")

            # Verify --resume reloads completed evals + resumes an incomplete seed cleanly
            (out_dir / "stage2_eval_trig5_s202.json").unlink()
            ckpt_path = out_dir / "stage2_ckpt_trig5_s202.json"
            ck = cs1.load_checkpoint(ckpt_path)
            ck["step_done"] = 2
            ck["completed"] = False
            cs1.save_checkpoint_atomic(ckpt_path, ck)

            res_resumed = cs2.run_stage2_pipeline(
                phys=phys,
                models=("trig5_time", "trig5"),
                seeds=(101, 202),
                hidden=(8, 8),
                horizon=20,
                warmup_steps=2,
                tube_steps=2,
                curriculum_radii=(0.005, 0.015, 0.025, 0.035),
                rival_json_path=out_dir / "rival_tvlqr.json",
                bisect_iters=3,
                n_sub_b=2,
                n_adv_trajectories=24,
                hold_continuation_steps=4,
                verify_hold=False,
                device="stdlib",
                out_dir=out_dir,
                ckpt_every_sec=0.0,
                resume=True,
                watch=None,
                eval_probes=False,
            )
            self.assertEqual(len(res_resumed["runs"]), 4)
            # Completed run sha256 must be untouched by resume
            self.assertEqual(
                res_resumed["runs"]["trig5_time_s101"]["dual_verification"]["net_sha256"],
                res["runs"]["trig5_time_s101"]["dual_verification"]["net_sha256"],
            )
            self.assertTrue((out_dir / "stage2_eval_trig5_s202.json").exists())

    def test_optional_torch_diff_deepz_autograd_cpu_smoke(self) -> None:
        """If PyTorch is installed, verify differentiable multi-step DeepZ backprop produces finite gradients."""
        torch_mod = cs1._try_import_torch()
        if torch_mod is None:
            self.skipTest("PyTorch not installed in stdlib-only environment")

        phys = cs1.CartPolePhysics(u_max=1.5, x_max=2.4, delta=0.005)
        P_norm = torch_mod.tensor(cs1.LEAN_CONTRACT.p_mat, dtype=torch_mod.float32) / float(cs1.LEAN_CONTRACT.cartpole_c)
        for mode, in_dim in (("trig5_time", 6), ("trig5", 5)):
            torch_mod.manual_seed(101)
            dims = [in_dim, 12, 12, 1]
            W_params = [
                (torch_mod.randn((d_out, d_in), dtype=torch_mod.float32) * 0.2).requires_grad_(True)
                for d_in, d_out in zip(dims[:-1], dims[1:])
            ]
            b_params = [
                torch_mod.zeros((d_out,), dtype=torch_mod.float32, requires_grad=True)
                for d_out in dims[1:]
            ]
            roll = cs2._diff_deepz_tube_rollout_torch(
                torch_mod, W_params, b_params, phys, P_norm,
                r_init=0.005, horizon=12, input_mode=mode, use_ste=True,
                n_sub=1, max_gens=72, bptt_decay=0.90,
            )
            loss = roll["loss"]
            self.assertTrue(math.isfinite(float(loss.item())))
            loss.backward()
            grad_norms = [float(p.grad.norm().item()) for p in W_params + b_params if p.grad is not None]
            self.assertEqual(len(grad_norms), len(W_params) + len(b_params))
            self.assertTrue(all(math.isfinite(g) for g in grad_norms))
            self.assertGreater(sum(grad_norms), 0.0)

    def test_optional_torch_aff_clamp_width_cap_and_batch_parity(self) -> None:
        """Verify affine clamp strictly caps u_err <= u_max on wide crossing zonotopes
        and _exact_deepz_zono_batch_torch matches _diff_deepz_mlp_step_torch in the linear regime.
        """
        torch_mod = cs1._try_import_torch()
        if torch_mod is None:
            self.skipTest("PyTorch not installed in stdlib-only environment")

        torch_mod.manual_seed(7)
        u_max = 1.5
        W_big = [
            torch_mod.randn((16, 6), dtype=torch_mod.float32) * 3.0,
            torch_mod.randn((16, 16), dtype=torch_mod.float32) * 3.0,
            torch_mod.randn((1, 16), dtype=torch_mod.float32) * 3.0,
        ]
        b_big = [torch_mod.zeros((16,)), torch_mod.zeros((16,)), torch_mod.zeros((1,))]
        c = torch_mod.tensor([0.1, -0.2, 2.5, 0.3], dtype=torch_mod.float32)
        G = torch_mod.eye(4, dtype=torch_mod.float32) * 0.8
        u_c, u_g, u_err, _, _ = cs2._diff_deepz_mlp_step_torch(
            torch_mod, W_big, b_big, c, G, 0.5, "trig5_time", u_max, use_ste=False
        )
        rad = float((u_g.abs().sum() + u_err).item())
        self.assertLessEqual(float(u_err.item()), u_max + 1e-5)
        self.assertLessEqual(rad, u_max + 1e-5)
        self.assertLessEqual(abs(float(u_c.item())), u_max + 1e-5)

        # Unclamped parity between batched and single-zonotope DeepZ passes
        W_sm = [
            torch_mod.randn((12, 6), dtype=torch_mod.float32) * 0.1,
            torch_mod.randn((12, 12), dtype=torch_mod.float32) * 0.1,
            torch_mod.randn((1, 12), dtype=torch_mod.float32) * 0.1,
        ]
        b_sm = [torch_mod.zeros((12,)), torch_mod.zeros((12,)), torch_mod.zeros((1,))]
        G_sm = torch_mod.eye(4, dtype=torch_mod.float32) * 0.02
        uc1, ug1, ue1, _, _ = cs2._diff_deepz_mlp_step_torch(
            torch_mod, W_sm, b_sm, c, G_sm, 0.25, "trig5_time", u_max, use_ste=False
        )
        ucb, ugb, ueb, _, _ = cs2._exact_deepz_zono_batch_torch(
            torch_mod, W_sm, b_sm, c.unsqueeze(0), G_sm.unsqueeze(0),
            torch_mod.tensor([0.25], dtype=torch_mod.float32), "trig5_time", use_ste=False
        )
        self.assertAlmostEqual(float(uc1.item()), float(ucb[0].item()), places=5)
        self.assertAlmostEqual(float(ue1.item()), float(ueb[0].item()), places=5)
        self.assertLess(float((ug1 - ugb[0]).abs().max().item()), 1e-5)


if __name__ == "__main__":
    unittest.main()
