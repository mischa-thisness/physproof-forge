"""Pure-stdlib unit tests for N-DOF Polytope CROWN exact integer verifier, Lean 4 emitter, and Verified Metal .pcbm RV64IM lowering."""
from __future__ import annotations

import ast
import copy
import random
import struct
import sys
import unittest
from pathlib import Path

from control.polytope_crown_nd import (
    CAP_WX_STRICT,
    EMBEDDED_CERT_SHA256,
    ISA_RV64GC,
    MLP4Q411,
    PCBM_HEADER_SIZE,
    Q_SCALE,
    Q_WEIGHT_STEP,
    QBox1,
    QBoxN,
    VMP1_PROOF_SIZE,
    aff4_quad_diff_upper_q20,
    affn_clamp,
    affn_lower,
    affn_mul,
    affn_polytope_state,
    affn_relu,
    affn_upper,
    audit_negative_controls,
    cartpole_zoh_step_aff,
    cartpole_zoh_step_real,
    check_ball_trap,
    check_leaf_path,
    check_spec_valid,
    ediv_ceil,
    ediv_floor,
    emit_lean4_cartpole_cert,
    emit_verified_metal_pcbm_zoh,
    eval_mlp4_aff,
    eval_mlp4_exact_q20,
    is_q4_11_int,
    is_spd_4x4_int,
    load_certified_cartpole4d,
    quad_lyap_zbox_lower_q20,
    quad_lyap_zbox_upper_q20,
    quantize_q4_11,
    simulate_rv64im_zoh,
    to_real,
    verify_pcbm_v1_and_stage0_vcg,
    verify_tree_exact,
)


class TestPolytopeCrownND(unittest.TestCase):
    def test_zero_third_party_imports_in_module(self) -> None:
        mod_path = Path(__file__).resolve().parent.parent / "control" / "polytope_crown_nd.py"
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        stdlib = set(sys.stdlib_module_names)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertIn(top, stdlib, f"Non-stdlib import found: {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                self.assertIn(top, stdlib, f"Non-stdlib from-import found: {node.module}")

    def test_ediv_and_q411_invariants(self) -> None:
        for a in (-10_000_000, -513, -512, -1, 0, 1, 512, 10_000_000):
            for s in (2, 512, 2048, Q_SCALE):
                fl = ediv_floor(a, s)
                self.assertLessEqual(s * fl, a)
                self.assertLess(a, s * (fl + 1))
                ce = ediv_ceil(a, s)
                self.assertLessEqual(a, s * ce)
                self.assertLess(s * (ce - 1), a)
        for v in (-15.5, -0.0005, 0.0, 1.25, 15.999):
            q = quantize_q4_11(v)
            self.assertTrue(is_q4_11_int(q))
            self.assertEqual(q % Q_WEIGHT_STEP, 0)
            self.assertFalse(is_q4_11_int(q + 1))

    def test_sylvester_spd_4x4_exact(self) -> None:
        ident = [[Q_SCALE if i == j else 0 for j in range(4)] for i in range(4)]
        self.assertTrue(is_spd_4x4_int(ident))
        # Asymmetric rejected
        asym = [r[:] for r in ident]
        asym[0][1] = 100
        self.assertFalse(is_spd_4x4_int(asym))
        # Indefinite rejected
        indef = [r[:] for r in ident]
        indef[3][3] = -Q_SCALE
        self.assertFalse(is_spd_4x4_int(indef))
        # Negative definite rejected
        neg = [[-x for x in r] for r in ident]
        self.assertFalse(is_spd_4x4_int(neg))

    def test_aff4_soundness_enclosure_over_cartpole_step_and_lyapunov(self) -> None:
        spec, _, _, _ = load_certified_cartpole4d()
        pz = spec.pz_q3()
        # Test sound enclosure over a non-trivial 4D parallelotope box straddling nonlinear dynamics
        box = QBoxN(
            (
                QBox1(65536, 131072),
                QBox1(-65536, 65536),
                QBox1(65536, 131072),
                QBox1(-65536, 65536),
            )
        )
        r = box.radii()
        s_aff = affn_polytope_state(spec.t_mat, box)
        u_raw = eval_mlp4_aff(r, spec.controller, s_aff)
        u_aff = affn_clamp(r, spec.params.u_clamp, u_raw)
        s_nxt_aff = cartpole_zoh_step_aff(r, spec.params, s_aff, u_aff)
        dv_up_real = to_real(aff4_quad_diff_upper_q20(r, spec.p_mat, s_nxt_aff, s_aff, spec.rho_q20))
        v_lo_real = to_real(quad_lyap_zbox_lower_q20(box, pz, spec.lam_min_q20))
        v_hi_real = to_real(quad_lyap_zbox_upper_q20(box, pz))

        s_nxt_lo = [to_real(affn_lower(r, a)) for a in s_nxt_aff]
        s_nxt_hi = [to_real(affn_upper(r, a)) for a in s_nxt_aff]
        u_lo = to_real(affn_lower(r, u_aff))
        u_hi = to_real(affn_upper(r, u_aff))

        # Check all 16 vertices + 64 random interior points
        rng = random.Random(20261217)
        samples = []
        for mask in range(16):
            samples.append(
                [to_real(box.axes[k].hi if ((mask >> k) & 1) else box.axes[k].lo) for k in range(4)]
            )
        for _ in range(64):
            samples.append([rng.uniform(to_real(ax.lo), to_real(ax.hi)) for ax in box.axes])

        t_real = [[to_real(x) for x in row] for row in spec.t_mat]
        p_real = [[to_real(x) for x in row] for row in spec.p_mat]
        rho_real = to_real(spec.rho_q20)

        for z in samples:
            s = [sum(t_real[i][k] * z[k] for k in range(4)) for i in range(4)]
            # Exact real neural output
            h_vals = [
                max(0.0, sum(to_real(w) * si for w, si in zip(row, s)) + to_real(b))
                for row, b in zip(spec.controller.w1, spec.controller.b1)
            ]
            u_val = sum(to_real(w) * hv for w, hv in zip(spec.controller.w2, h_vals)) + to_real(spec.controller.b2)
            u_bnd = to_real(spec.params.u_clamp)
            u_clamped = max(-u_bnd, min(u_bnd, u_val))
            self.assertLessEqual(u_lo - 1e-9, u_clamped)
            self.assertLessEqual(u_clamped, u_hi + 1e-9)

            s_nxt = cartpole_zoh_step_real(spec.params, s, u_clamped)
            for idx in range(4):
                self.assertLessEqual(s_nxt_lo[idx] - 1e-9, s_nxt[idx])
                self.assertLessEqual(s_nxt[idx], s_nxt_hi[idx] + 1e-9)

            v_cur = sum(s[i] * p_real[i][j] * s[j] for i in range(4) for j in range(4))
            v_nxt = sum(s_nxt[i] * p_real[i][j] * s_nxt[j] for i in range(4) for j in range(4))
            self.assertLessEqual(v_lo_real - 1e-9, v_cur)
            self.assertLessEqual(v_cur, v_hi_real + 1e-9)
            self.assertLessEqual(v_nxt - rho_real * v_cur, dv_up_real + 1e-9)

        # Also check standalone affn_mul & affn_relu pointwise enclosure across all 80 sample points
        prod = affn_mul(r, s_aff[0], s_aff[2])
        rel = affn_relu(r, s_aff[1])
        prod_lo, prod_hi = to_real(affn_lower(r, prod)), to_real(affn_upper(r, prod))
        rel_lo, rel_hi = to_real(affn_lower(r, rel)), to_real(affn_upper(r, rel))
        for z in samples:
            s = [sum(t_real[i][k] * z[k] for k in range(4)) for i in range(4)]
            self.assertLessEqual(prod_lo - 1e-9, s[0] * s[2])
            self.assertLessEqual(s[0] * s[2], prod_hi + 1e-9)
            self.assertLessEqual(rel_lo - 1e-9, max(0.0, s[1]))
            self.assertLessEqual(max(0.0, s[1]), rel_hi + 1e-9)

    def test_cartpole4d_certified_lyapunov_all_leaves_and_ball_trap(self) -> None:
        spec, tree, tight_path, meta = load_certified_cartpole4d()
        self.assertEqual(meta["compute_pool"], "U2")
        self.assertEqual(EMBEDDED_CERT_SHA256, "d475a47a4d9ebb263b642fa5a89513582097df78c3329a970e8821b9cb28f21f")
        self.assertTrue(check_spec_valid(spec))
        self.assertLess(spec.rho_q20, Q_SCALE)

        trap_ok, v_cur_up, v_nxt_up = check_ball_trap(spec)
        self.assertTrue(trap_ok)
        self.assertLessEqual(v_cur_up, spec.c_trap)
        self.assertLessEqual(v_nxt_up, spec.c_trap)
        self.assertLess(v_nxt_up, v_cur_up)

        # Independent exact integer replay of 100% of all 2,199 leaves
        self.assertEqual(tree.leaf_count(), 2199)
        counts = tree.counts_by_kind()
        self.assertEqual(counts["decrease"], 2036)
        self.assertEqual(counts["outsideSublevel"], 162)
        self.assertEqual(counts["insideBall"], 1)
        self.assertTrue(verify_tree_exact(spec, tree))
        self.assertTrue(check_leaf_path(spec, tight_path))

    def test_negative_controls_1lsb_tamper_and_passive_u0(self) -> None:
        spec, tree, tight_path, _ = load_certified_cartpole4d()
        neg = audit_negative_controls(spec, tree, tight_path)
        self.assertTrue(neg["clean_tightest_ok"])
        self.assertEqual(neg["clean_tightest_dv_q20"], -spec.eta_q20)

        # (a) 1-LSB (-1/2048) bias tamper rejected on tightest leaf AND full tree
        self.assertTrue(neg["bias_1lsb_minus_leaf_rejected"])
        self.assertTrue(neg["bias_1lsb_minus_tree_rejected"])
        self.assertGreater(neg["bias_1lsb_minus_leaf_dv_q20"], -spec.eta_q20)
        # 1-LSB (-1/2048) weight tampers rejected across majority of hidden neurons
        self.assertGreaterEqual(neg["weight_1lsb_minus_leaf_rejected"], 5)
        self.assertGreaterEqual(neg["weight_1lsb_minus_tree_rejected"], 5)

        # (b) Passive u = 0 fails Lyapunov decrease (proving neural controller is essential)
        self.assertTrue(neg["passive_u0_leaf_rejected"])
        self.assertTrue(neg["passive_u0_tree_rejected"])
        self.assertGreater(neg["passive_u0_leaf_dv_q20"], 0)

    def test_emit_lean4_cartpole_cert_zero_mathlib_and_fail_closed(self) -> None:
        spec, tree, tight_path, _ = load_certified_cartpole4d()
        lean_src = emit_lean4_cartpole_cert(spec, tree, tight_path)
        self.assertTrue(lean_src.startswith("import Init\n"))
        import_lines = [ln.strip() for ln in lean_src.splitlines() if ln.strip().startswith("import ")]
        self.assertEqual(import_lines, ["import Init"])
        self.assertIn("theorem cartpole_spec_valid : checkSpecValid4 cartpoleSpec = true := by", lean_src)
        self.assertIn("theorem cartpole_ball_trap_ok : checkBallTrap4 cartpoleSpec = true := by", lean_src)
        self.assertIn("theorem cartpole_tightest_leaf_ok :", lean_src)
        self.assertIn("theorem cartpole_1lsb_tamper_rejected :", lean_src)
        self.assertIn("theorem cartpole_passive_u0_rejected :", lean_src)
        self.assertIn("theorem cartpole_cert_leaf_count : cartpoleCertTree.leafCount = 2199 := by", lean_src)

        # Fail-closed: tampered 1-LSB spec must be refused by emitter
        bad_spec = copy.deepcopy(spec)
        object.__setattr__(
            bad_spec,
            "controller",
            MLP4Q411(
                spec.controller.w1,
                spec.controller.b1,
                spec.controller.w2,
                spec.controller.b2 - Q_WEIGHT_STEP,
            ),
        )
        with self.assertRaises(ValueError):
            emit_lean4_cartpole_cert(bad_spec, tree, tight_path)

    def test_verified_metal_pcbm_rv64im_zoh_lowering_and_mutants(self) -> None:
        spec, _, _, _ = load_certified_cartpole4d()
        bundle = emit_verified_metal_pcbm_zoh(spec)
        self.assertEqual(bundle["isa"], "RV64IM")
        self.assertEqual(bundle["isa_id"], ISA_RV64GC)
        self.assertEqual(bundle["cap_flags"], CAP_WX_STRICT)
        self.assertEqual(bundle["dynamic_branches"], 0)
        self.assertEqual(bundle["backward_loops"], 0)
        self.assertEqual(bundle["heap_bytes"], 0)
        self.assertEqual(bundle["proof_size_bytes"], VMP1_PROOF_SIZE)
        self.assertEqual(bundle["wcet_cycles"], bundle["instruction_count"])
        self.assertEqual(
            bundle["pcbm_size_bytes"],
            PCBM_HEADER_SIZE + bundle["text_size_bytes"] + VMP1_PROOF_SIZE,
        )
        self.assertTrue(bundle["stage0_vcg"]["ok"])

        # Bit-for-bit RV64IM fixed-point equivalence over 256 random + saturating 4D states
        rng = random.Random(20261217)
        for idx in range(256):
            scale = 2.5 if idx >= 200 else 0.4
            s_q20 = [int(round(rng.uniform(-scale, scale) * Q_SCALE)) for _ in range(4)]
            py_u = eval_mlp4_exact_q20(spec.controller, s_q20, spec.params.u_clamp)
            rv_a0, rv_arena = simulate_rv64im_zoh(bundle["words"], s_q20)
            self.assertEqual(rv_a0, py_u)
            self.assertEqual(rv_arena, py_u)

        # Negative binary mutant 1: 1-bit flip in .text fails payload CRC32 / VMP1 binding
        raw = bytearray(bundle["pcbm_bytes"])
        raw[PCBM_HEADER_SIZE] ^= 0x01
        self.assertFalse(verify_pcbm_v1_and_stage0_vcg(bytes(raw))["ok"])

        # Negative binary mutant 2: privileged MRET injection fails Stage-0 VCG even with valid CRCs
        mret_words = list(bundle["words"])
        mret_words[-3] = 0x3020_0073  # MRET
        # Reconstruct .pcbm with recomputed CRCs to ensure Stage-0 VCG catches the privileged insn itself
        from control.polytope_crown_nd import crc32_ieee

        bad_text = b"".join(struct.pack("<I", w) for w in mret_words)
        hdr_prefix = bundle["pcbm_bytes"][:64]
        proof = bytearray(bundle["pcbm_bytes"][PCBM_HEADER_SIZE + bundle["text_size_bytes"] :])
        struct.pack_into("<I", proof, 24, crc32_ieee(bad_text))
        struct.pack_into("<I", proof, 32, crc32_ieee(bytes(proof[:32]) + bytes(proof[36:])))
        h_crc = crc32_ieee(hdr_prefix)
        p_crc = crc32_ieee(bad_text + bytes(proof))
        bad_pcbm = hdr_prefix + struct.pack("<II", h_crc, p_crc) + bad_text + bytes(proof)
        vcg_bad = verify_pcbm_v1_and_stage0_vcg(bad_pcbm)
        self.assertFalse(vcg_bad["ok"])
        self.assertIn("forbidden_or_unknown_insn", vcg_bad["error"])


if __name__ == "__main__":
    unittest.main()
