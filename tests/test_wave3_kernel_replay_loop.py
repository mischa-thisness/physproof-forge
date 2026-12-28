"""Zero-dependency unit tests for Wave 3 GPU -> Sharded Pure-CIC_0 Lean v4.37.0 KernelReplay Loop."""

from __future__ import annotations

from dataclasses import replace
import math
import unittest

from campaigns.wave3_kernel_replay_loop import (
    KERNEL_AUTHORITY,
    PLANT_ORDER,
    PREREGISTERED_ETA_CBF_Q20,
    PREREGISTERED_ETA_CLF_Q20,
    Q_SCALE,
    TRANS_RAD_Q20,
    WAVE3_COLAB_SESSION,
    build_lab_sweep_ctrl_payload,
    build_mutant_tube_escape_ctrl,
    build_smoke_plant_bundle,
    build_wave3_u3_gpu_exporter_script,
    check_partition_completeness,
    check_preregistered_contract,
    crown_mlp_affine_bounds,
    emit_wave3_sharded_lean4_certs,
    leaf_box_lo_hi,
    naive_ibp_mlp_bounds,
    nonlinear_coord_enclosure_q20,
    shard_plant_leaves,
    verify_leaf_exact,
    verify_plant_bundle_end_to_end,
    verify_shard_leaf_coverage,
)
from guards.pple_receipt import find_pii_or_local_paths


class TestWave3KernelReplayLoop(unittest.TestCase):
    def test_kernel_authority_is_zero(self) -> None:
        self.assertEqual(KERNEL_AUTHORITY, 0)

    def test_nonlinear_coord_enclosure_soundness(self) -> None:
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
        lo, hi = leaf_box_lo_hi(b, lf)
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

    def test_preregistered_contract_positive(self) -> None:
        b = build_smoke_plant_bundle("quadrotor3d12d")
        ok, msg = check_preregistered_contract(b)
        self.assertTrue(ok, msg)
        self.assertEqual(b.eta_clf_q20, PREREGISTERED_ETA_CLF_Q20)
        self.assertEqual(b.eta_cbf_q20, PREREGISTERED_ETA_CBF_Q20)
        self.assertLessEqual(b.trans_rad_q_q20, TRANS_RAD_Q20)
        self.assertLessEqual(b.trans_rad_v_q20, TRANS_RAD_Q20)

    def test_preregistered_contract_rejects_posthoc_tightening_and_schur_violation(self) -> None:
        b = build_smoke_plant_bundle("quadrotor3d12d")
        # Post-hoc tightening of CLF margin MUST fail closed!
        tightened = replace(b, eta_clf_q20=PREREGISTERED_ETA_CLF_Q20 + 128)
        ok_t, msg_t = check_preregistered_contract(tightened)
        self.assertFalse(ok_t)
        self.assertIn("margin_not_preregistered", msg_t)
        rep_t = verify_plant_bundle_end_to_end(tightened)
        self.assertFalse(rep_t["ok"])
        self.assertFalse(rep_t["preregistered_contract_ok"])

        # Transverse radius exceeding TRANS_RAD_Q20 MUST fail closed!
        wide_tube = replace(b, trans_rad_v_q20=TRANS_RAD_Q20 + 1)
        ok_w, msg_w = check_preregistered_contract(wide_tube)
        self.assertFalse(ok_w)
        self.assertIn("trans_rad_exceeds_limit", msg_w)

        # Too-small box violating Schur-complement ellipse containment MUST fail closed!
        small_q = replace(b, trans_rad_q_q20=100)
        ok_s, msg_s = check_preregistered_contract(small_q)
        self.assertFalse(ok_s)
        self.assertIn("schur_q_containment_failed", msg_s)

    def test_transverse_tube_forward_invariance_positive(self) -> None:
        b = build_smoke_plant_bundle("quadrotor3d12d")
        active = 0
        for lf in b.leaves:
            r = verify_leaf_exact(b, lf, mode="crown", check_forward_invariance=True)
            self.assertTrue(r["ok"], f"Valid leaf failed: {lf} -> {r}")
            if lf["status"] in ("safe", "ball"):
                active += 1
                self.assertTrue(r["trans_tube_ok"])
                self.assertTrue(r["slice_in_region"])
                self.assertTrue(r["next_state_in_region"])
        self.assertGreater(active, 0)

    def test_mutant_tube_escape_rejected_fail_closed(self) -> None:
        for pname in PLANT_ORDER:
            b = build_smoke_plant_bundle(pname)
            rep = verify_plant_bundle_end_to_end(b)
            m5_idx = rep["mutants"]["m5_leaf_idx"]
            m5_leaf = b.leaves[m5_idx]
            m5_bundle = replace(b, ctrl=build_mutant_tube_escape_ctrl(b.plant, b.ctrl))
            # Legacy 1-step CLF/CBF-only check falsely passes on this outer leaf...
            r_legacy = verify_leaf_exact(m5_bundle, m5_leaf, mode="crown", check_forward_invariance=False)
            self.assertTrue(r_legacy["ok"], f"{pname}: expected mutant_tube_escape to pass legacy CLF/CBF-only check")
            # ...whereas the upgraded forward-invariance check MUST reject it fail-closed!
            r_full = verify_leaf_exact(m5_bundle, m5_leaf, mode="crown", check_forward_invariance=True)
            self.assertFalse(r_full["ok"], f"{pname}: mutant_tube_escape MUST be rejected fail-closed")
            self.assertFalse(r_full["trans_tube_ok"])

    def test_slice_containment_rejects_slice_escape(self) -> None:
        b = build_smoke_plant_bundle("quadrotor3d12d")
        # Construct a leaf sitting on the upper boundary with positive velocity so q'_0 > SLICE_HI_Q20
        escaping_leaf = {
            "x0_q20": 950000,
            "x1_q20": 996147,
            "y0_q20": 500000,
            "y1_q20": 700000,
            "status": "safe",
        }
        r = verify_leaf_exact(b, escaping_leaf, mode="crown", check_forward_invariance=True)
        self.assertFalse(r["slice_in_region"])
        self.assertFalse(r["ok"])

    def test_full_leaf_sharded_coverage_positive(self) -> None:
        bundles = {p: build_smoke_plant_bundle(p) for p in PLANT_ORDER}
        plan = {p: shard_plant_leaves(bundles[p].leaves, 16) for p in PLANT_ORDER}
        ok, msg = verify_shard_leaf_coverage(bundles, plan)
        self.assertTrue(ok, msg)

    def test_full_leaf_sharded_coverage_rejects_dropped_leaf(self) -> None:
        bundles = {p: build_smoke_plant_bundle(p) for p in PLANT_ORDER}
        plan = {p: shard_plant_leaves(bundles[p].leaves, 16) for p in PLANT_ORDER}
        # Drop a single leaf from a non-empty shard (reintroducing subset sampling) -> MUST fail closed!
        plan["quadrotor3d12d"][0] = plan["quadrotor3d12d"][0][:-1]
        ok, msg = verify_shard_leaf_coverage(bundles, plan)
        self.assertFalse(ok)
        self.assertIn("leaf_count_mismatch", msg)

    def test_all_three_unstable_plants_exact_replay_mutants_and_sharded_lean_emit(self) -> None:
        bundles = {p: build_smoke_plant_bundle(p) for p in PLANT_ORDER}
        reports = {p: verify_plant_bundle_end_to_end(bundles[p]) for p in PLANT_ORDER}
        total_leaves = 0
        for p in PLANT_ORDER:
            rep = reports[p]
            total_leaves += rep["leaves_total"]
            self.assertTrue(rep["ok"], f"{p} failed replay: {rep}")
            self.assertTrue(rep["preregistered_contract_ok"])
            self.assertTrue(rep["forward_invariance_checked"])
            self.assertEqual(rep["crown_failures"], 0)
            self.assertEqual(rep["crown_certified_pct"], 100.0)
            self.assertTrue(rep["partition_ok"])
            self.assertTrue(rep["mutants"]["ok"])
            self.assertEqual(rep["mutants"]["killed"], 5)
            self.assertTrue(rep["mutants"]["m5_tube_escape_killed"])
            self.assertTrue(rep["mutants"]["m5_tube_escape_passes_clfcbf_only"])
            # Naive IBP collapses completely at the pre-registered margins
            self.assertEqual(rep["ibp_safe_pct"], 0.0)
            self.assertLess(rep["ibp_clfcbf_only_pct_at_preregistered_margin"], 25.0)
            self.assertGreater(rep["crown_vs_ibp_ugap_ratio"], 5.0)

        files, manifest = emit_wave3_sharded_lean4_certs(bundles, reports)
        self.assertTrue(manifest["coverage_ok"])
        self.assertEqual(manifest["total_leaves"], total_leaves)
        self.assertIn("Wave3KernelReplayCore.lean", files)
        for fname, src in files.items():
            self.assertNotIn("sorry", src, fname)
            self.assertNotIn("native_decide", src, fname)
            self.assertNotIn("axiom ", src, fname)
            self.assertEqual(find_pii_or_local_paths(src), [], fname)

        # Verify 100% leaf coverage in lab-sweep payload (no 21-leaf subset cap!)
        payload = build_lab_sweep_ctrl_payload({"plants": {}}, bundles, reports, lean_verified=True)
        self.assertEqual(payload["kernel_authority"], 1)
        self.assertEqual(payload["mutants_killed"], 15)
        self.assertEqual(payload["leaves_checked_by_lean"], total_leaves)
        self.assertTrue(payload["forward_invariance_checked"])
        self.assertTrue(payload["preregistered_margins_locked"])
        self.assertEqual(set(payload["systems"].keys()), set(PLANT_ORDER))
        for p in PLANT_ORDER:
            self.assertIn("ctrl_q11", payload["systems"][p])
            self.assertIn("ibp_boxes", payload["systems"][p])

        # Public text honestly follows inputs when verification fails
        for r in reports.values():
            r["mutants"]["killed"] = 0
            r["crown_failures"] = r["leaves_total"]
            r["forward_invariance_checked"] = False
        payload_fail = build_lab_sweep_ctrl_payload({"plants": {}}, bundles, reports, lean_verified=False)
        self.assertEqual((payload_fail["certified_pct"], payload_fail["leaves_checked_by_lean"]), (0.0, 0))
        self.assertIn("0/15 mutants killed", payload_fail["phase"])
        self.assertIn("accepts 0 of them", payload_fail["readout"])
        self.assertIn("Forward invariance is NOT established", payload_fail["readout"])
        self.assertIsNone(payload_fail["cegis_steps"])

    def test_partition_completeness_valid_positive(self) -> None:
        b = build_smoke_plant_bundle("quadrotor3d12d")
        ok, detail = check_partition_completeness(b.leaves)
        self.assertTrue(ok, detail)

    def test_partition_completeness_rejects_overlap_and_gap(self) -> None:
        b = build_smoke_plant_bundle("quadrotor3d12d")
        ok_gap, msg_gap = check_partition_completeness(b.leaves[:-1])
        self.assertFalse(ok_gap)
        self.assertIn("area_mismatch", msg_gap)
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

    def test_remote_script_uses_ephemeral_token_file_and_preregistered_margins(self) -> None:
        self.assertEqual(WAVE3_COLAB_SESSION, "exp-eng-wave3-u3")
        src = build_wave3_u3_gpu_exporter_script(sku_name="T4 (U3)", cu_hr=1.96, run_id="test-w3")
        self.assertIn("/tmp/.pp_obs_tok.json", src)
        self.assertIn("unlink(missing_ok=True)", src)
        self.assertIn(f"ETA_CLF_PREREG = {PREREGISTERED_ETA_CLF_Q20}", src)
        self.assertIn(f"ETA_CBF_PREREG = {PREREGISTERED_ETA_CBF_Q20}", src)
        self.assertNotIn("eta_clf_tight", src)
        self.assertEqual(find_pii_or_local_paths(src), [])
        compile(src, "<wave3_u3_gpu_exporter>", "exec")


if __name__ == "__main__":
    unittest.main()
