"""Zero-dependency unit tests for Wave 3 GPU -> Lean v4.37.0 KernelReplay Loop."""

from __future__ import annotations

import math
import unittest

from campaigns.wave3_kernel_replay_loop import (
    LEAN_LEAVES_PER_PLANT,
    PLANTS,
    PLANT_ORDER,
    Q_SCALE,
    Q_WEIGHT_STEP,
    build_lab_sweep_ctrl_payload,
    build_smoke_plant_bundle,
    build_wave3_u3_gpu_exporter_script,
    check_partition_completeness,
    crown_mlp_affine_bounds,
    emit_wave3_lean4_kernel_replay_cert,
    naive_ibp_mlp_bounds,
    nonlinear_coord_enclosure_q20,
    verify_plant_bundle_end_to_end,
)
from guards.pple_receipt import find_pii_or_local_paths


class TestWave3KernelReplayLoop(unittest.TestCase):
    def test_nonlinear_coord_enclosure_soundness(self) -> None:
        # Verify sin(1.8 * q) and q^3 pure-integer affine enclosures against dense real sampling
        for nl_kind, omega_f, omega_q20 in [
            ("sin", 1.8, 1887437),
            ("sin", 1.6, 1677722),
            ("cube", 1.0, Q_SCALE),
        ]:
            for c_f in (-0.85, -0.35, 0.0, 0.42, 0.88):
                r_f = 0.08
                c_q = int(round(c_f * Q_SCALE))
                r_q = int(round(r_f * Q_SCALE))
                f0, sl, err = nonlinear_coord_enclosure_q20(nl_kind, omega_q20, c_q, r_q)
                for step in range(-20, 21):
                    d_f = r_f * (step / 20.0)
                    q_f = c_f + d_f
                    exact = (q_f ** 3) if nl_kind == "cube" else math.sin(omega_f * q_f)
                    approx = (f0 / Q_SCALE) + (sl / Q_SCALE) * d_f
                    self.assertLessEqual(
                        abs(exact - approx),
                        (err / Q_SCALE) + 1e-6,
                        f"{nl_kind} unsound at c={c_f}, q={q_f}",
                    )

    def test_crown_bounds_sound_vs_eval_q20(self) -> None:
        b = build_smoke_plant_bundle("quadrotor3d12d")
        lf = b.leaves[0]
        lo = [-b.trans_rad_q20] * b.plant.dim
        hi = [b.trans_rad_q20] * b.plant.dim
        lo[0], hi[0] = lf["x0_q20"], lf["x1_q20"]
        lo[6], hi[6] = lf["y0_q20"], lf["y1_q20"]
        u_c, a_u, e_u, u_lo, u_hi, _ = crown_mlp_affine_bounds(b.ctrl, lo, hi)
        ibp_lo, ibp_hi = naive_ibp_mlp_bounds(b.ctrl, lo, hi)
        xc = [(lo[i] + hi[i]) // 2 for i in range(b.plant.dim)]
        for sx in (-1, 0, 1):
            for sy in (-1, 0, 1):
                pt = list(xc)
                pt[0] = lo[0] if sx < 0 else (hi[0] if sx > 0 else xc[0])
                pt[6] = lo[6] if sy < 0 else (hi[6] if sy > 0 else xc[6])
                val = b.ctrl.eval_q20(pt)
                for k in range(b.plant.act_dim):
                    self.assertGreaterEqual(val[k], u_lo[k] - 2)
                    self.assertLessEqual(val[k], u_hi[k] + 2)
                    self.assertGreaterEqual(val[k], ibp_lo[k] - 2)
                    self.assertLessEqual(val[k], ibp_hi[k] + 2)
                    lin_est = u_c[k] + sum(a_u[k][i] * (pt[i] - xc[i]) for i in range(b.plant.dim)) // Q_SCALE
                    self.assertLessEqual(abs(val[k] - lin_est), e_u[k] + 2)

    def test_all_three_unstable_plants_exact_replay_mutants_and_lean_emit(self) -> None:
        bundles = {p: build_smoke_plant_bundle(p) for p in PLANT_ORDER}
        reports = {p: verify_plant_bundle_end_to_end(bundles[p]) for p in PLANT_ORDER}
        for p in PLANT_ORDER:
            rep = reports[p]
            self.assertTrue(rep["ok"], f"{p} failed replay: {rep}")
            self.assertEqual(rep["crown_failures"], 0)
            self.assertEqual(rep["crown_certified_pct"], 100.0)
            self.assertTrue(rep["partition_ok"])
            self.assertTrue(rep["mutants"]["ok"])
            self.assertEqual(rep["mutants"]["killed"], 4)
            # Back-substituting CROWN dramatically outperforms Naive IBP
            self.assertLess(rep["ibp_safe_pct"], 30.0)
            self.assertGreater(rep["crown_vs_ibp_ugap_ratio"], 5.0)

        lean_src = emit_wave3_lean4_kernel_replay_cert(bundles, reports)
        self.assertIn("import PhysProof.Util.ZeroAxiomKit", lean_src)
        self.assertIn("assert_zero_axioms wave3_unstable_12d_16d_20d_crown_kernel_replay_cert", lean_src)
        self.assertNotIn("sorry", lean_src)
        self.assertNotIn("native_decide", lean_src)
        self.assertNotIn("axiom ", lean_src)
        self.assertEqual(find_pii_or_local_paths(lean_src), [])

        # Verify lab-sweep payload structure & zero PII
        payload = build_lab_sweep_ctrl_payload({"plants": {}}, bundles, reports, lean_verified=True)
        self.assertEqual(payload["kernel_authority"], 1)
        self.assertEqual(payload["mutants_killed"], 12)
        self.assertEqual(payload["leaves_checked_by_lean"], 21)
        quadrants = [ln for ln in lean_src.splitlines() if "QuadrantSafeLeaves : List LeafBox :=" in ln]
        self.assertEqual([3 + ln.count("⟨") for ln in quadrants], [LEAN_LEAVES_PER_PLANT] * 3)
        self.assertEqual(set(payload["systems"].keys()), set(PLANT_ORDER))
        for p in PLANT_ORDER:
            self.assertIn("ctrl_q11", payload["systems"][p])
            self.assertIn("ibp_boxes", payload["systems"][p])

        # The public text follows the inputs
        for r in reports.values():
            r["mutants"]["killed"] = 0
            r["crown_failures"] = r["leaves_total"]
        payload = build_lab_sweep_ctrl_payload({"plants": {}}, bundles, reports, lean_verified=False)
        self.assertEqual((payload["certified_pct"], payload["leaves_checked_by_lean"]), (0.0, 0))
        self.assertIn("0/12 mutants killed", payload["phase"])
        self.assertIn("Lean's kernel checks 0 of them", payload["readout"])
        self.assertIsNone(payload["cegis_steps"])

    def test_partition_completeness_valid_positive(self) -> None:
        b = build_smoke_plant_bundle("quadrotor3d12d")
        ok, detail = check_partition_completeness(b.leaves)
        self.assertTrue(ok, detail)

    def test_partition_completeness_rejects_overlap_and_gap(self) -> None:
        b = build_smoke_plant_bundle("quadrotor3d12d")
        # Drop 1 leaf -> gap rejected
        ok_gap, msg_gap = check_partition_completeness(b.leaves[:-1])
        self.assertFalse(ok_gap)
        self.assertIn("area_mismatch", msg_gap)
        # Construct equal-area overlapping leaves -> overlap rejected even when total area == root_area!
        pair = None
        for i in range(len(b.leaves)):
            ai = (b.leaves[i]["x1_q20"] - b.leaves[i]["x0_q20"]) * (b.leaves[i]["y1_q20"] - b.leaves[i]["y0_q20"])
            for j in range(i + 1, len(b.leaves)):
                aj = (b.leaves[j]["x1_q20"] - b.leaves[j]["x0_q20"]) * (b.leaves[j]["y1_q20"] - b.leaves[j]["y0_q20"])
                if ai == aj:
                    pair = (i, j)
                    break
            if pair is not None:
                break
        self.assertIsNotNone(pair, "Expected at least two equal-area leaves")
        i, j = pair
        overlapped = list(b.leaves)
        overlapped[j] = dict(b.leaves[i])
        ok_ov, msg_ov = check_partition_completeness(overlapped)
        self.assertFalse(ok_ov)
        self.assertIn("overlap_leaves", msg_ov)
        ok_dup, _ = check_partition_completeness(list(b.leaves) + [b.leaves[0]])
        self.assertFalse(ok_dup)

    def test_remote_script_uses_ephemeral_token_file_not_cli_env(self) -> None:
        src = build_wave3_u3_gpu_exporter_script(sku_name="T4 (U3)", cu_hr=1.96, run_id="test-w3")
        self.assertIn("/tmp/.pp_obs_tok.json", src)
        self.assertIn("unlink(missing_ok=True)", src)
        self.assertEqual(find_pii_or_local_paths(src), [])
        # Syntax-valid Python script
        compile(src, "<wave3_u3_gpu_exporter>", "exec")


if __name__ == "__main__":
    unittest.main()
