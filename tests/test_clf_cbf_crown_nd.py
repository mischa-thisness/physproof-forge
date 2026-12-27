"""Zero-dependency unit & negative-control tests for `control/clf_cbf_crown_nd.py`."""
from __future__ import annotations

from dataclasses import replace
import random
import re
import unittest
from unittest import mock

from control import clf_cbf_crown_nd
from control.clf_cbf_crown_nd import (
    CLFCBF_STEP_AFF_REGISTRY,
    CLFCBF_SYSTEM_NAMES,
    AffNBounds,
    Q_SCALE,
    QBox1,
    QBoxN,
    _first_overlap,
    affnb_relu_alpha,
    audit_clfcbf_negative_controls,
    build_smoke_clfcbf_system,
    check_unsafe_barrier_separation,
    emit_lean4_clfcbf_cert,
    lower_clfcbf_to_dual_isa_pcbm,
    merge_and_verify_bab_shards,
    verify_clfcbf_system_end_to_end,
)
from control.polytope_crown_6d import (
    AffN,
    _a64_movz,
    affn_const,
    affn_lower,
    affn_upper,
    verify_pcbm_v1_aarch64_stage0_vcg,
    verify_pcbm_v1_rv64im_stage0_vcg,
)


class TestClfCbfCrownND(unittest.TestCase):
    def test_affn_bounds_alpha_crown_soundness_8d_and_12d(self) -> None:
        def linear_part(f: AffN, x: tuple[int, ...]) -> int:
            return f.c0 * Q_SCALE + sum(c * xi for c, xi in zip(f.coeffs, x))

        rng = random.Random(0)
        for dim in (8, 12):
            radii = (4096,) * dim
            points = [(0,) * dim, radii, tuple(-r for r in radii)]
            points += [tuple(rng.randint(-r, r) for r in radii) for _ in range(200)]
            coeffs = tuple(Q_SCALE // 2 if i == 0 else Q_SCALE // 16 for i in range(dim))
            a = AffN(0, coeffs, 16)
            for alpha in (0, Q_SCALE // 4, Q_SCALE // 2, Q_SCALE):
                b = affnb_relu_alpha(radii, AffNBounds.of_affn(a), alpha)
                lo_v = affn_lower(radii, b.lo)
                hi_v = affn_upper(radii, b.hi)
                self.assertLessEqual(lo_v, hi_v)
                self.assertGreaterEqual(hi_v, 0)
                self.assertLess(affn_lower(radii, a), 0)
                self.assertGreater(affn_upper(radii, a), 0)
                # At every sampled point the two bounds must enclose the ReLU of the neuron (all values times Q)
                for x in points:
                    value = linear_part(a, x)
                    for err in (-a.err, 0, a.err):
                        relu = max(0, value + err * Q_SCALE)
                        self.assertLessEqual(linear_part(b.lo, x) - b.lo.err * Q_SCALE, relu, (dim, alpha, x))
                        self.assertGreaterEqual(linear_part(b.hi, x) + b.hi.err * Q_SCALE, relu, (dim, alpha, x))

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
            vectors = rep["pcbm_dual_isa"]["differential_vectors_checked"]
            self.assertEqual(rep["pcbm_dual_isa"]["differential_matches"], {"rv64im": vectors, "aarch64": vectors})
            # The report says what this is not
            self.assertIs(rep["closed_loop_theorem"], False)
            self.assertEqual(rep["epistemic_class"], "class_c_empirical_quarantined")
            self.assertIn("leave the box", rep["first_unjustified_step"])

            # Verify Lean v4.37.0 emitted code has zero Mathlib, zero sorry, zero native_decide
            merge = merge_and_verify_bab_shards(spec, shards)
            neg = audit_clfcbf_negative_controls(spec, shards)
            lean_src = emit_lean4_clfcbf_cert(spec, merge, neg)
            self.assertIn("import Init", lean_src)
            self.assertNotIn("Mathlib", lean_src)
            self.assertNotIn("sorry", lean_src)
            self.assertNotIn("native_decide", lean_src)
            self.assertIn("NOT a theorem about the closed loop", lean_src)
            self.assertIsNone(re.search(r"theorem \w+ :\s*\((true|false)\) = true", lean_src), "vacuous theorem")

    def test_one_step_leaves_the_checked_box(self) -> None:
        """Why the leaf checks alone do not give safety of trajectories."""
        for sname in CLFCBF_SYSTEM_NAMES:
            spec, _ = build_smoke_clfcbf_system(sname)
            axis = spec.unsafe_axes[0]
            state = tuple(spec.unsafe_coord_limit_q20 if i == axis else 0 for i in range(spec.dim))
            self.assertTrue(QBoxN(tuple(QBox1(v, v) for v in state)).subset(spec.domain_z))
            radii = (0,) * spec.dim
            command = [affn_const(spec.dim, v) for v in spec.controller.eval_q20(state)]
            after = CLFCBF_STEP_AFF_REGISTRY[sname](radii, spec.params, [affn_const(spec.dim, v) for v in state], command)
            outside = [
                i for i, (v, ax) in enumerate(zip(after, spec.domain_z.axes))
                if affn_lower(radii, v) > ax.hi or affn_upper(radii, v) < ax.lo
            ]
            self.assertTrue(outside, sname)

    def test_duplicated_leaf_cannot_hide_a_gap(self) -> None:
        spec, shards = build_smoke_clfcbf_system("plaquette4q8d")
        leaves = list(shards[1].leaves)
        volume = lambda lf: lf.box_z.axes[0].hi - lf.box_z.axes[0].lo  # the other axes are equal
        i, j = next(
            (i, j) for i in range(len(leaves)) for j in range(i + 1, len(leaves))
            if volume(leaves[i]) == volume(leaves[j]) and leaves[i].kind == leaves[j].kind
        )
        leaves[i] = leaves[j]  # same total volume, but one box is now missing
        rep = merge_and_verify_bab_shards(spec, (shards[0], replace(shards[1], leaves=tuple(leaves))))
        self.assertFalse(rep["ok"])
        self.assertTrue(any("leaf_overlap" in e for e in rep["errors"]), rep["errors"])

    def test_overlap_is_found_among_many_leaves(self) -> None:
        cell = lambda x, y, size=10: QBoxN((QBox1(10 * x, 10 * x + size), QBox1(10 * y, 10 * y + 10)))
        grid = [cell(x, y) for x in range(40) for y in range(40)]
        self.assertGreater(len(grid), 1024)
        self.assertIsNone(_first_overlap(grid))
        self.assertEqual(_first_overlap(grid + [cell(17, 23, 11)]), (17 * 40 + 23, 1600))

    def test_leaves_with_missing_axes_are_errors(self) -> None:
        spec, shards = build_smoke_clfcbf_system("plaquette4q8d")
        leaves = shards[0].leaves
        for k, axes in ((0, 0), (0, 7), (len(leaves) - 1, 7)):
            with self.subTest(leaf=k, axes=axes):
                cut = replace(leaves[k], box_z=QBoxN(leaves[k].box_z.axes[:axes]))
                rep = merge_and_verify_bab_shards(spec, (replace(shards[0], leaves=(*leaves[:k], cut, *leaves[k + 1 :])), *shards[1:]))
                self.assertFalse(rep["ok"])
                self.assertIn(f"shard_0_leaf_{k}_outside_subbox", rep["errors"])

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

    def test_machine_code_that_computes_something_else_is_not_ok(self) -> None:
        """Both envelopes verify, but without the sign mask in X25 the AArch64 results are wrong."""
        spec, _ = build_smoke_clfcbf_system("quadrotor3d12d")
        with mock.patch.object(clf_cbf_crown_nd, "_a64_movn", lambda rd, imm16, hw=0: _a64_movz(rd, 0)):
            pcbm = lower_clfcbf_to_dual_isa_pcbm(spec)
        self.assertTrue(pcbm["rv64im"]["ok"] and pcbm["aarch64"]["ok"])
        self.assertEqual(pcbm["differential_matches"]["rv64im"], pcbm["differential_vectors_checked"])
        self.assertLess(pcbm["differential_matches"]["aarch64"], pcbm["differential_vectors_checked"])
        self.assertFalse(pcbm["ok"])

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
