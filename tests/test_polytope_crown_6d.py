"""Pure-stdlib unit tests for N-DOF (N in {2, 4, 6}) Polytope CROWN exact integer verifier,
zero-Mathlib Lean v4.37.0 certificate emitter, and Verified Metal Dual-ISA (RV64IM + AArch64)
`.pcbm` v1 lowering across 6D Quadrotor, 4D Symplectic Verlet, and 2-Qubit Lindblad controllers.
"""
from __future__ import annotations

import ast
import copy
import itertools
import random
import re
import struct
import sys
import unittest
from pathlib import Path

from control.polytope_crown_6d import (
    CAP_WX_STRICT,
    EMBEDDED_PHASE2_SHA256,
    ISA_AARCH64,
    ISA_RV64GC,
    MLPNQ411,
    PCBM_HEADER_SIZE,
    Q4,
    Q_SCALE,
    Q_WEIGHT_STEP,
    STEP_REAL_REGISTRY,
    SYSTEM_NAMES,
    VMP1_PROOF_SIZE,
    QBox1,
    QBoxN,
    affn_clamp,
    affn_coord,
    affn_lower,
    affn_mul,
    affn_polytope_state,
    affn_quad_diff_upper_q20,
    affn_relu,
    affn_upper,
    audit_negative_controls_nd,
    check_ball_trap_nd,
    check_leaf_path_nd,
    check_spec_valid_nd,
    compute_pz_exact_nd,
    crc32_ieee,
    ediv_ceil,
    ediv_floor,
    emit_dual_isa_pcbm_bundle,
    emit_lean4_system_cert,
    eval_mlpn_aff,
    eval_mlpn_exact_q20,
    is_q4_11_int,
    is_spd_nxn_int,
    load_all_certified_systems,
    load_certified_system,
    quad_lyap_zbox_lower_q20_nd,
    quad_lyap_zbox_upper_q20_nd,
    quantize_q4_11,
    simulate_aarch64_zoh_nd,
    simulate_rv64im_zoh_nd,
    symplectic4d_passive_symplectic_error,
    tamper_spec_bias_1lsb,
    tamper_spec_weight_1lsb,
    to_real,
    verify_pcbm_v1_aarch64_stage0_vcg,
    verify_pcbm_v1_rv64im_stage0_vcg,
    verify_tree_exact_nd,
)


def _rebuild_pcbm_with_mutated_text(bundle: dict, bad_words: list[int]) -> bytes:
    bad_text = b"".join(struct.pack("<I", w) for w in bad_words)
    hdr_prefix = bundle["pcbm_bytes"][:64]
    proof = bytearray(bundle["pcbm_bytes"][PCBM_HEADER_SIZE + bundle["text_size_bytes"] :])
    struct.pack_into("<I", proof, 24, crc32_ieee(bad_text))
    struct.pack_into("<I", proof, 32, crc32_ieee(bytes(proof[:32]) + bytes(proof[36:])))
    h_crc = crc32_ieee(hdr_prefix)
    p_crc = crc32_ieee(bad_text + bytes(proof))
    return hdr_prefix + struct.pack("<II", h_crc, p_crc) + bad_text + bytes(proof)


class TestPolytopeCrown6D(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.all_systems = load_all_certified_systems()

    def test_zero_third_party_imports_and_zero_pii(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        mod_path = repo_root / "control" / "polytope_crown_6d.py"
        src = mod_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        stdlib = set(sys.stdlib_module_names)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertIn(top, stdlib, f"Non-stdlib import found: {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                self.assertIn(top, stdlib, f"Non-stdlib from-import found: {node.module}")

        # Zero-PII check across module & test file (skipping the opaque base64 payload lines)
        non_b64_src = src.split("EMBEDDED_PHASE2_ZLIB_B64")[0]
        test_src = Path(__file__).read_text(encoding="utf-8")
        pii_patterns = (
            r"[A-Za-z]:\\Users\\",
            r"/Users/[A-Za-z0-9._-]+",
            r"[\w.+-]+@gmail\.com",
            r"\b100\.(?:6[4-9]|[7-9]\d|1[0-2]\d)\.\d+\.\d+\b",
            r"\bm-legion-win\b",
            r"\bm-book\b",
        )
        for label, blob in (("control/polytope_crown_6d.py", non_b64_src), ("tests/test_polytope_crown_6d.py", test_src)):
            for pat in pii_patterns:
                if label.endswith("test_polytope_crown_6d.py") and "pii_patterns" in blob:
                    # Check lines outside this pattern list literal
                    filtered = "\n".join(
                        ln for ln in blob.splitlines() if "pii_patterns" not in ln and not ln.strip().startswith('r"')
                    )
                    self.assertIsNone(re.search(pat, filtered), f"PII pattern {pat} matched in {label}")
                else:
                    self.assertIsNone(re.search(pat, blob), f"PII pattern {pat} matched in {label}")

    def test_ediv_q411_and_bareiss_spd_for_n2_n4_n6(self) -> None:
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
            self.assertFalse(is_q4_11_int(q + 1))
        # Out-of-range Q4.11 saturation bounds rejected
        self.assertFalse(is_q4_11_int(32768 * Q_WEIGHT_STEP))
        self.assertFalse(is_q4_11_int(-32769 * Q_WEIGHT_STEP))

        for n in (2, 4, 6):
            # Diagonally dominant correlated SPD matrix
            spd = [[4 * Q_SCALE if i == j else (Q_SCALE // 4 if abs(i - j) == 1 else 0) for j in range(n)] for i in range(n)]
            self.assertTrue(is_spd_nxn_int(spd))
            # Asymmetric rejected
            asym = [r[:] for r in spd]
            asym[0][1] += 17
            self.assertFalse(is_spd_nxn_int(asym))
            # Indefinite rejected
            indef = [r[:] for r in spd]
            indef[n - 1][n - 1] = -Q_SCALE
            self.assertFalse(is_spd_nxn_int(indef))
            # Singular rejected
            sing = [r[:] for r in spd]
            sing[0] = [0] * n
            for r in range(n):
                sing[r][0] = 0
            self.assertFalse(is_spd_nxn_int(sing))

    def test_aff2_soundness_enclosure(self) -> None:
        box2 = QBoxN((QBox1(-65536, 131072), QBox1(32768, 163840)))
        r = box2.radii()
        x0 = affn_coord(box2, 0)
        x1 = affn_coord(box2, 1)
        prod = affn_mul(r, x0, x1)
        rel = affn_relu(r, x0)
        p_lo, p_hi = to_real(affn_lower(r, prod)), to_real(affn_upper(r, prod))
        r_lo, r_hi = to_real(affn_lower(r, rel)), to_real(affn_upper(r, rel))
        rng = random.Random(20261217)
        for mask in range(4):
            z0 = to_real(box2.axes[0].hi if (mask & 1) else box2.axes[0].lo)
            z1 = to_real(box2.axes[1].hi if (mask & 2) else box2.axes[1].lo)
            self.assertLessEqual(p_lo - 1e-9, z0 * z1)
            self.assertLessEqual(z0 * z1, p_hi + 1e-9)
            self.assertLessEqual(r_lo - 1e-9, max(0.0, z0))
            self.assertLessEqual(max(0.0, z0), r_hi + 1e-9)
        for _ in range(64):
            z0 = rng.uniform(to_real(box2.axes[0].lo), to_real(box2.axes[0].hi))
            z1 = rng.uniform(to_real(box2.axes[1].lo), to_real(box2.axes[1].hi))
            self.assertLessEqual(p_lo - 1e-9, z0 * z1)
            self.assertLessEqual(z0 * z1, p_hi + 1e-9)
            self.assertLessEqual(r_lo - 1e-9, max(0.0, z0))
            self.assertLessEqual(max(0.0, z0), r_hi + 1e-9)

    def test_affn_soundness_enclosure_across_all_three_systems(self) -> None:
        from control.polytope_crown_6d import STEP_AFF_REGISTRY

        rng = random.Random(20261217)
        for nm in SYSTEM_NAMES:
            spec, _, _, _ = self.all_systems[nm]
            dim = spec.dim
            pz = spec.pz_q3()
            # Build a nontrivial box inside domain_z straddling origin on some axes and offset on axis 0
            axes = [QBox1(spec.ball_z.axes[0].hi, spec.domain_z.axes[0].hi // 2)]
            for k in range(1, dim):
                axes.append(QBox1(-spec.ball_z.axes[k].hi, spec.ball_z.axes[k].hi))
            box = QBoxN(tuple(axes))
            r = box.radii()
            s_aff = affn_polytope_state(spec.t_mat, box)
            u_raw = eval_mlpn_aff(r, spec.controller, s_aff)
            u_aff = tuple(affn_clamp(r, bnd, ui) for ui, bnd in zip(u_raw, spec.u_clamps_q20))
            s_nxt_aff = STEP_AFF_REGISTRY[nm](r, spec.params, s_aff, u_aff)
            dv_up_real = to_real(affn_quad_diff_upper_q20(r, spec.p_mat, s_nxt_aff, s_aff, spec.rho_q20))
            v_lo_real = to_real(quad_lyap_zbox_lower_q20_nd(box, pz, spec.lam_min_q20))
            v_hi_real = to_real(quad_lyap_zbox_upper_q20_nd(box, pz))

            # The bound is the largest value over all corners. The function steps from corner to corner, so compare it
            # with the plain sum at each corner, also for a matrix that is not symmetric and a box with a flat axis.
            skew = [[rng.randint(-(2**30), 2**30) for _ in range(dim)] for _ in range(dim)]
            flat = QBoxN((QBox1(axes[0].lo, axes[0].lo), *axes[1:]))
            for bx, mat in ((box, pz), (box, skew), (flat, skew)):
                corners = itertools.product(*((a.lo, a.hi) for a in bx.axes))
                exact = max(sum(c[i] * mat[i][j] * c[j] for i in range(dim) for j in range(dim)) for c in corners)
                self.assertEqual(quad_lyap_zbox_upper_q20_nd(bx, mat), -(-exact // Q4))

            s_nxt_lo = [to_real(affn_lower(r, a)) for a in s_nxt_aff]
            s_nxt_hi = [to_real(affn_upper(r, a)) for a in s_nxt_aff]
            u_lo = [to_real(affn_lower(r, ui)) for ui in u_aff]
            u_hi = [to_real(affn_upper(r, ui)) for ui in u_aff]

            samples = []
            for mask in range(1 << dim):
                samples.append(
                    [to_real(box.axes[k].hi if ((mask >> k) & 1) else box.axes[k].lo) for k in range(dim)]
                )
            for _ in range(64):
                samples.append([rng.uniform(to_real(ax.lo), to_real(ax.hi)) for ax in box.axes])

            t_real = [[to_real(x) for x in row] for row in spec.t_mat]
            p_real = [[to_real(x) for x in row] for row in spec.p_mat]
            rho_real = to_real(spec.rho_q20)
            step_real = STEP_REAL_REGISTRY[nm]

            for z in samples:
                s = [sum(t_real[i][k] * z[k] for k in range(dim)) for i in range(dim)]
                h_vals = [
                    max(0.0, sum(to_real(w) * si for w, si in zip(row, s)) + to_real(b))
                    for row, b in zip(spec.controller.w1, spec.controller.b1)
                ]
                u_clamped = []
                for m in range(spec.controller.out_dim):
                    uv = sum(to_real(w) * hv for w, hv in zip(spec.controller.w2[m], h_vals)) + to_real(spec.controller.b2[m])
                    ub = to_real(spec.u_clamps_q20[m])
                    uc = max(-ub, min(ub, uv)) if ub > 0 else uv
                    self.assertLessEqual(u_lo[m] - 1e-9, uc, f"{nm} u[{m}] lower violated")
                    self.assertLessEqual(uc, u_hi[m] + 1e-9, f"{nm} u[{m}] upper violated")
                    u_clamped.append(uc)

                s_nxt = step_real(spec.params, s, u_clamped)
                for idx in range(dim):
                    self.assertLessEqual(s_nxt_lo[idx] - 1e-9, s_nxt[idx], f"{nm} s_nxt[{idx}] lower violated")
                    self.assertLessEqual(s_nxt[idx], s_nxt_hi[idx] + 1e-9, f"{nm} s_nxt[{idx}] upper violated")

                v_cur = sum(s[i] * p_real[i][j] * s[j] for i in range(dim) for j in range(dim))
                v_nxt = sum(s_nxt[i] * p_real[i][j] * s_nxt[j] for i in range(dim) for j in range(dim))
                self.assertLessEqual(v_lo_real - 1e-9, v_cur)
                self.assertLessEqual(v_cur, v_hi_real + 1e-9)
                self.assertLessEqual(v_nxt - rho_real * v_cur, dv_up_real + 1e-9, f"{nm} dv_up violated")

        # Verify passive Stormer-Verlet integrator preserves the symplectic 2-form J^T Omega J = Omega
        symp_spec = self.all_systems["symplectic4d"][0]
        for pt in ([0.0, 0.0, 0.0, 0.0], [0.2, -0.15, 0.3, -0.25], [-0.35, 0.18, -0.4, 0.22]):
            self.assertLess(symplectic4d_passive_symplectic_error(symp_spec.params, pt), 1e-9)

    def test_all_three_systems_certified_bab_replay_and_ball_trap(self) -> None:
        self.assertEqual(
            EMBEDDED_PHASE2_SHA256,
            "2ccb6d1022f2cb98e6be6e732c262cd3449d86958eda412493c1275a99ff5843",
        )
        expected = {
            "quadrotor6d": (6, 12, 2, 16726, 31 * Q_SCALE // 32),
            "symplectic4d": (4, 8, 1, 763, 31 * Q_SCALE // 32),
            "lindblad2q4d": (4, 8, 2, 1670, 15 * Q_SCALE // 16),
        }
        for nm, (dim, hid, outd, leaves, rho_exp) in expected.items():
            spec, tree, tpath, meta = load_certified_system(nm)
            self.assertEqual(meta["compute_pool"], "U2")
            self.assertEqual(spec.dim, dim)
            self.assertEqual(spec.controller.hidden_dim, hid)
            self.assertEqual(spec.controller.out_dim, outd)
            self.assertEqual(spec.rho_q20, rho_exp)
            self.assertLess(spec.rho_q20, Q_SCALE)
            self.assertTrue(check_spec_valid_nd(spec))

            trap_ok, v_cur_up, v_nxt_up = check_ball_trap_nd(spec)
            self.assertTrue(trap_ok)
            self.assertLessEqual(v_cur_up, spec.c_trap)
            self.assertLessEqual(v_nxt_up, spec.c_trap)

            self.assertEqual(tree.leaf_count(), leaves)
            self.assertTrue(verify_tree_exact_nd(spec, tree))
            self.assertTrue(check_leaf_path_nd(spec, tpath))

    def test_negative_controls_1lsb_passive_and_out_of_range_saturation(self) -> None:
        for nm in SYSTEM_NAMES:
            spec, tree, tpath, _ = self.all_systems[nm]
            neg = audit_negative_controls_nd(spec, tree, tpath, full_weight_tree_sweep=(nm != "quadrotor6d"))
            self.assertTrue(neg["clean_tightest_ok"], f"{nm} clean tightest failed")
            self.assertEqual(neg["clean_tightest_dv_q20"], -spec.eta_q20)

            # (a) 1-LSB (+/-1/2048) bias tamper rejected on tightest leaf (at least one sign) AND BOTH signs on full tree
            self.assertTrue(
                neg["bias_1lsb_minus_leaf_rejected"] or neg["bias_1lsb_plus_leaf_rejected"],
                f"{nm} 1-LSB bias tamper not rejected on tightest leaf",
            )
            self.assertTrue(neg["bias_1lsb_minus_tree_rejected"], f"{nm} -1LSB bias tree not rejected")
            self.assertTrue(neg["bias_1lsb_plus_tree_rejected"], f"{nm} +1LSB bias tree not rejected")

            # (b) 1-LSB (-1/2048) output weight tamper rejected on tightest leaf AND on tree
            self.assertGreaterEqual(neg["weight_1lsb_minus_leaf_rejected"], 1, f"{nm} 1-LSB weight tamper not rejected")
            # For quadrotor6d, verify at least one specific weight tamper rejects the full tree cleanly
            if nm == "quadrotor6d":
                rejected_any = any(
                    not verify_tree_exact_nd(tamper_spec_weight_1lsb(spec, 0, j, -1), tree)
                    for j in range(4)
                )
                self.assertTrue(rejected_any, "quadrotor6d 1-LSB weight tamper not rejected on full tree")
            else:
                self.assertGreaterEqual(neg["weight_1lsb_minus_tree_rejected"], 2)

            # (c) Passive u = 0 / uncontrolled decoherence rejected with strictly positive dv > 0
            self.assertTrue(neg["passive_u0_leaf_rejected"], f"{nm} passive u=0 not rejected on leaf")
            self.assertTrue(neg["passive_u0_tree_rejected"], f"{nm} passive u=0 not rejected on tree")
            self.assertGreater(neg["passive_u0_leaf_dv_q20"], 0)

            # (d) Out-of-range Q4.11 saturation & invalid domain/sublevel rejected fail-closed
            bad_w = copy.deepcopy(spec)
            object.__setattr__(
                bad_w,
                "controller",
                MLPNQ411(
                    spec.controller.in_dim,
                    spec.controller.out_dim,
                    spec.controller.w1,
                    spec.controller.b1,
                    spec.controller.w2,
                    tuple(32768 * Q_WEIGHT_STEP for _ in spec.controller.b2),
                ),
            )
            self.assertFalse(check_spec_valid_nd(bad_w))

            bad_sub = copy.deepcopy(spec)
            object.__setattr__(bad_sub, "sublevel_c", spec.sublevel_c * 4)
            self.assertFalse(check_spec_valid_nd(bad_sub))

            bad_rho = copy.deepcopy(spec)
            object.__setattr__(bad_rho, "rho_q20", Q_SCALE)
            self.assertFalse(check_spec_valid_nd(bad_rho))

    def test_dual_isa_pcbm_rv64im_and_aarch64_parity_and_mutants(self) -> None:
        for nm in SYSTEM_NAMES:
            spec, _, _, _ = self.all_systems[nm]
            dual = emit_dual_isa_pcbm_bundle(spec)
            rv = dual["rv64im"]
            a64 = dual["aarch64"]

            self.assertEqual(rv["isa"], "RV64IM")
            self.assertEqual(rv["isa_id"], ISA_RV64GC)
            self.assertEqual(a64["isa"], "AArch64")
            self.assertEqual(a64["isa_id"], ISA_AARCH64)

            for bnd in (rv, a64):
                self.assertEqual(bnd["cap_flags"], CAP_WX_STRICT)
                self.assertEqual(bnd["dynamic_branches"], 0)
                self.assertEqual(bnd["backward_loops"], 0)
                self.assertEqual(bnd["heap_bytes"], 0)
                self.assertEqual(bnd["proof_size_bytes"], VMP1_PROOF_SIZE)
                self.assertEqual(bnd["wcet_cycles"], bnd["instruction_count"])
                self.assertEqual(
                    bnd["pcbm_size_bytes"],
                    PCBM_HEADER_SIZE + bnd["text_size_bytes"] + VMP1_PROOF_SIZE,
                )
                self.assertTrue(bnd["stage0_vcg"]["ok"])

            # Bit-for-bit 256/256 differential parity across RV64IM, AArch64, and Python Q20 reference
            rng = random.Random(20261217 + spec.dim * 101 + spec.controller.out_dim)
            for idx in range(256):
                scale = 2.5 if idx >= 200 else 0.4
                s_q20 = [int(round(rng.uniform(-scale, scale) * Q_SCALE)) for _ in range(spec.dim)]
                ref = eval_mlpn_exact_q20(spec.controller, s_q20, spec.u_clamps_q20)

                rv_reg, rv_arena = simulate_rv64im_zoh_nd(rv["words"], s_q20, spec.dim, spec.controller.out_dim)
                self.assertEqual(rv_reg, ref, f"{nm} RV64IM reg mismatch at vector {idx}")
                self.assertEqual(rv_arena, ref, f"{nm} RV64IM arena mismatch at vector {idx}")

                a64_reg, a64_arena = simulate_aarch64_zoh_nd(a64["words"], s_q20, spec.dim, spec.controller.out_dim)
                self.assertEqual(a64_reg, ref, f"{nm} AArch64 reg mismatch at vector {idx}")
                self.assertEqual(a64_arena, ref, f"{nm} AArch64 arena mismatch at vector {idx}")

            # Binary mutant 1: 1-bit flip in .text rejected on BOTH RV64IM and AArch64
            rv_flip = bytearray(rv["pcbm_bytes"])
            rv_flip[PCBM_HEADER_SIZE] ^= 0x01
            self.assertFalse(verify_pcbm_v1_rv64im_stage0_vcg(bytes(rv_flip))["ok"])

            a64_flip = bytearray(a64["pcbm_bytes"])
            a64_flip[PCBM_HEADER_SIZE] ^= 0x01
            self.assertFalse(verify_pcbm_v1_aarch64_stage0_vcg(bytes(a64_flip))["ok"])

            # Binary mutant 2: Privileged MRET (RV64) and ERET (AArch64) injection caught even with valid CRCs
            rv_mret = list(rv["words"])
            rv_mret[-3] = 0x3020_0073  # MRET
            rv_bad = verify_pcbm_v1_rv64im_stage0_vcg(_rebuild_pcbm_with_mutated_text(rv, rv_mret))
            self.assertFalse(rv_bad["ok"])
            self.assertIn("forbidden_or_unknown_insn", rv_bad["error"])

            a64_eret = list(a64["words"])
            a64_eret[-4] = 0xD69F_03E0  # ERET
            a64_bad = verify_pcbm_v1_aarch64_stage0_vcg(_rebuild_pcbm_with_mutated_text(a64, a64_eret))
            self.assertFalse(a64_bad["ok"])
            self.assertIn("forbidden_or_unknown_a64_insn", a64_bad["error"])

    def test_emit_lean4_certs_zero_mathlib_and_fail_closed(self) -> None:
        for nm in SYSTEM_NAMES:
            spec, tree, tpath, _ = self.all_systems[nm]
            lean_src = emit_lean4_system_cert(spec, tree, tpath, include_full_tree_def=True)
            self.assertTrue(lean_src.startswith("import Init\n"))
            import_lines = [ln.strip() for ln in lean_src.splitlines() if ln.strip().startswith("import ")]
            self.assertEqual(import_lines, ["import Init"])
            self.assertNotIn("sorry", lean_src.lower().replace("0 sorry", ""))
            self.assertNotIn("native_decide", lean_src.replace("0 native_decide", ""))
            for thm in (
                f"theorem {nm}_spec_valid :",
                f"theorem {nm}_ball_trap_ok :",
                f"theorem {nm}_tightest_leaf_ok :",
                f"theorem {nm}_1lsb_tamper_rejected :",
                f"theorem {nm}_passive_u0_rejected :",
                f"theorem {nm}_cert_leaf_count : systemCertTree.leafCount = {tree.leaf_count()} := by",
            ):
                self.assertIn(thm, lean_src)

            # Fail-closed refusal on 1-LSB bias tamper
            tampered = tamper_spec_bias_1lsb(spec, out_idx=0, sign=-1)
            with self.assertRaises(ValueError):
                emit_lean4_system_cert(tampered, tree, tpath)


if __name__ == "__main__":
    unittest.main()
