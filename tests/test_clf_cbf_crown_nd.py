"""Zero-dependency unit & negative-control tests for `control/clf_cbf_crown_nd.py`."""
from __future__ import annotations

from dataclasses import replace
import unittest

from control.clf_cbf_crown_nd import (
    CLFCBF_SYSTEM_NAMES,
    AffNBounds,
    ClfCbfLeaf,
    Q_SCALE,
    Q_WEIGHT_STEP,
    QBox1,
    QBoxN,
    affnb_relu_alpha,
    audit_clfcbf_negative_controls,
    build_smoke_clfcbf_system,
    check_unsafe_barrier_separation,
    emit_clfcbf_mm0_and_lpr_coanchor,
    emit_lean4_clfcbf_cert,
    lower_clfcbf_to_dual_isa_pcbm,
    merge_and_verify_bab_shards,
    verify_clfcbf_system_end_to_end,
)
from control.polytope_crown_6d import (
    AffN,
    affn_lower,
    affn_upper,
    verify_pcbm_v1_aarch64_stage0_vcg,
    verify_pcbm_v1_rv64im_stage0_vcg,
)


class TestClfCbfCrownND(unittest.TestCase):
    def test_affn_bounds_alpha_crown_soundness_8d_and_12d(self) -> None:
        for dim in (8, 12):
            radii = (4096,) * dim
            coeffs = tuple(Q_SCALE // 2 if i == 0 else Q_SCALE // 16 for i in range(dim))
            a = AffN(0, coeffs, 16)
            for alpha in (0, Q_SCALE // 4, Q_SCALE // 2, Q_SCALE):
                b = affnb_relu_alpha(radii, AffNBounds.of_affn(a), alpha)
                lo_v = affn_lower(radii, b.lo)
                hi_v = affn_upper(radii, b.hi)
                self.assertLessEqual(lo_v, hi_v)
                self.assertGreaterEqual(hi_v, 0)

    def test_plaquette8d_and_quadrotor12d_end_to_end_pass(self) -> None:
        for sname in CLFCBF_SYSTEM_NAMES:
            spec, shards = build_smoke_clfcbf_system(sname)
            rep = verify_clfcbf_system_end_to_end(spec, shards)
            self.assertTrue(rep["ok"], msg=f"{sname} failed: {rep}")
            self.assertEqual(rep["kernel_authority"], 0)
            self.assertEqual(rep["num_shards"], 2)
            self.assertGreater(rep["total_leaves"], 0)
            self.assertTrue(rep["negative_controls"]["ctrl_1lsb_tamper_rejected"])
            self.assertTrue(rep["negative_controls"]["cbf_1lsb_tamper_rejected"])
            self.assertTrue(rep["negative_controls"]["passive_u0_rejected"])
            self.assertTrue(rep["negative_controls"]["unsafe_breach_rejected"])
            self.assertEqual(rep["mm0_coanchor"]["mmb_magic"], "MM0B")
            self.assertTrue(rep["pcbm_dual_isa"]["ok"])

            # Verify Lean v4.37.0 emitted code has zero Mathlib, zero sorry, zero native_decide
            merge = merge_and_verify_bab_shards(spec, shards)
            neg = audit_clfcbf_negative_controls(spec, shards)
            lean_src = emit_lean4_clfcbf_cert(spec, merge, neg)
            self.assertIn("import Init", lean_src)
            self.assertNotIn("Mathlib", lean_src)
            self.assertNotIn("sorry", lean_src)
            self.assertNotIn("native_decide", lean_src)

    def test_missing_bab_shard_gap_rejected_fail_closed(self) -> None:
        spec, shards = build_smoke_clfcbf_system("quadrotor3d12d")
        # Drop shard 1 so half the 12D domain is missing
        rep = merge_and_verify_bab_shards(spec, (shards[0],))
        self.assertFalse(rep["ok"])
        self.assertTrue(
            any("shard_completeness_gap" in e for e in rep["errors"]),
            msg=f"Expected shard_completeness_gap, got {rep['errors']}",
        )

    def test_unsafe_barrier_separation_valid_box_passes(self) -> None:
        spec, _ = build_smoke_clfcbf_system("plaquette4q8d")
        unsafe_box = QBoxN((QBox1(40_000, 50_000),) + spec.domain_z.axes[1:])
        sep_ok, h_hi = check_unsafe_barrier_separation(spec, unsafe_box)
        self.assertTrue(sep_ok, msg=f"Expected valid unsafe separation, h_hi={h_hi}")
        self.assertLessEqual(h_hi, -spec.eta_cbf_q20)

    def test_unsafe_barrier_separation_breach_rejected(self) -> None:
        spec, _ = build_smoke_clfcbf_system("plaquette4q8d")
        # Poison CBF bias so unsafe region U has h > 0 (barrier fails to separate U!)
        bad_cbf = replace(spec.cbf_net, b2=(Q_SCALE // 2,))
        bad_spec = replace(spec, cbf_net=bad_cbf)
        unsafe_box = QBoxN((QBox1(40_000, 50_000),) + spec.domain_z.axes[1:])
        sep_ok, h_hi = check_unsafe_barrier_separation(bad_spec, unsafe_box)
        self.assertFalse(sep_ok, msg=f"Expected unsafe barrier breach rejection, h_hi={h_hi}")

    def test_weakened_cbf_margin_1lsb_bypass_fails_closed(self) -> None:
        spec, shards = build_smoke_clfcbf_system("plaquette4q8d")
        # Artificially weaken eta_cbf_q20 to 1 so 1-LSB CBF bias shift (+512) no longer trips any leaf
        weak_spec = replace(spec, eta_cbf_q20=1)
        neg = audit_clfcbf_negative_controls(weak_spec, shards)
        self.assertFalse(
            neg["ok"],
            msg="Expected audit_clfcbf_negative_controls to fail when 1-LSB CBF tamper slips through",
        )

    def test_pcbm_adversarial_bitflip_rejected(self) -> None:
        spec, _ = build_smoke_clfcbf_system("quadrotor3d12d")
        pcbm = lower_clfcbf_to_dual_isa_pcbm(spec)
        self.assertTrue(pcbm["ok"])
        rv_raw = bytearray(pcbm["rv64im"]["pcbm_raw"])
        rv_raw[-4] ^= 0x01
        self.assertFalse(verify_pcbm_v1_rv64im_stage0_vcg(bytes(rv_raw)).get("ok"))
        a64_raw = bytearray(pcbm["aarch64"]["pcbm_raw"])
        a64_raw[-4] ^= 0x01
        self.assertFalse(verify_pcbm_v1_aarch64_stage0_vcg(bytes(a64_raw)).get("ok"))


if __name__ == "__main__":
    unittest.main()
