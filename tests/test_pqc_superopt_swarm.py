#!/usr/bin/env python3
"""Hermetic stdlib unit tests for `campaigns/pqc_superopt_swarm.py` (14 tests)."""
from __future__ import annotations

import json
import unittest

from campaigns.pqc_superopt_swarm import (
    KERNEL_AUTHORITY,
    MASK51,
    MLKEM_MONT_BOUND,
    MLKEM_Q,
    RV_A0,
    RV_A1,
    RV_RET_WORD,
    SUPPORTED_ISAS,
    SUPPORTED_PQC_PRIMITIVES,
    X25519_PRIME,
    PqcInsn,
    PqcKernelProgram,
    assemble_rv64im_words,
    build_mlkem_montgomery_program,
    build_pqc_pair,
    build_x25519_carry_fold_program,
    decode_and_exec_rv64im,
    emit_pqc_mm0_coanchor,
    emit_smtlib2_equivalence,
    execute_pqc_program,
    generate_keccak_chi_vectors,
    generate_keccak_theta_vectors,
    generate_mlkem_barrett_vectors,
    generate_mlkem_mont_vectors,
    generate_mlkem_ntt_vectors,
    generate_x25519_cswap_vectors,
    generate_x25519_fold_vectors,
    int_to_x25519_limbs,
    ref_mlkem_montgomery_reduce,
    run_pqc_superopt_campaign,
    to_signed64,
    to_u64,
    verify_mlkem_montgomery_exact,
    verify_pqc_constant_time,
    verify_pqc_mutant_suite,
    verify_pqc_program,
    verify_x25519_fold_exact,
    x25519_val,
)
from guards.pple_receipt import assert_zero_pii


class TestPqcSuperoptSwarm(unittest.TestCase):
    def test_mlkem_montgomery_fips203_vectors_and_congruence(self) -> None:
        vecs = generate_mlkem_mont_vectors(256)
        # Explicit FIPS 203 corner checks: a=20 -> 51, a=1 -> 169, a=2285 (R mod q) -> 1
        self.assertEqual(to_signed64(ref_mlkem_montgomery_reduce((20,))[0]), 51)
        self.assertEqual(to_signed64(ref_mlkem_montgomery_reduce((1,))[0]), 169)
        self.assertEqual(to_signed64(ref_mlkem_montgomery_reduce((2285,))[0]), 1)
        for isa in SUPPORTED_ISAS:
            base, opt = build_pqc_pair("mlkem_montgomery_reduce", isa)
            res_b = verify_mlkem_montgomery_exact(base, vecs)
            res_o = verify_mlkem_montgomery_exact(opt, vecs)
            self.assertTrue(res_b.ok, f"baseline failed on {isa}: {res_b.failure_reason}")
            self.assertTrue(res_o.ok, f"superopt failed on {isa}: {res_o.failure_reason}")
            self.assertLess(opt.instruction_count, base.instruction_count)

    def test_mlkem_barrett_centered_residues_all_isas(self) -> None:
        vecs = generate_mlkem_barrett_vectors(512)
        for isa in SUPPORTED_ISAS:
            base, opt = build_pqc_pair("mlkem_barrett_reduce", isa)
            res_o = verify_pqc_program(opt, vecs)
            self.assertTrue(res_o.ok, f"barrett failed on {isa}: {res_o.failure_reason}")
            # Verify exact centered boundaries: 1664 -> 1664, 1665 -> -1664, -1665 -> 1664
            self.assertEqual(to_signed64(execute_pqc_program(opt, (1664,))[0]), 1664)
            self.assertEqual(to_signed64(execute_pqc_program(opt, (1665,))[0]), -1664)
            self.assertEqual(to_signed64(execute_pqc_program(opt, (to_u64(-1665),))[0]), 1664)
            self.assertLess(opt.instruction_count, base.instruction_count)

    def test_mlkem_ntt_butterfly_twiddle_identities(self) -> None:
        vecs = generate_mlkem_ntt_vectors(256)
        for isa in SUPPORTED_ISAS:
            base, opt = build_pqc_pair("mlkem_ntt_butterfly", isa)
            res_o = verify_pqc_program(opt, vecs)
            self.assertTrue(res_o.ok, f"ntt failed on {isa}: {res_o.failure_reason}")
            # Twiddle zeta = -1103 == 17 * 2^16 (mod 3329) -> t == 17 * v (mod 3329)
            u_out, v_out = execute_pqc_program(opt, (100, 1, to_u64(-1103)))
            u_s, v_s = to_signed64(u_out), to_signed64(v_out)
            self.assertEqual((u_s - (100 + 17)) % MLKEM_Q, 0)
            self.assertEqual((v_s - (100 - 17)) % MLKEM_Q, 0)
            self.assertLess(opt.instruction_count, base.instruction_count)

    def test_x25519_cswap_rfc7748_branchless_exact(self) -> None:
        vecs = generate_x25519_cswap_vectors(256)
        for isa in SUPPORTED_ISAS:
            base, opt = build_pqc_pair("x25519_cswap_limb", isa)
            res_o = verify_pqc_program(opt, vecs)
            self.assertTrue(res_o.ok, f"cswap failed on {isa}: {res_o.failure_reason}")
            self.assertEqual(execute_pqc_program(opt, (9, 1, 0)), (9, 1))
            self.assertEqual(execute_pqc_program(opt, (9, 1, 1)), (1, 9))
            self.assertLess(opt.instruction_count, base.instruction_count)
        rv_base, rv_opt = build_pqc_pair("x25519_cswap_limb", "RV64IM")
        self.assertEqual(rv_base.rv64_word_count_with_ret, 10)
        self.assertEqual(rv_opt.rv64_word_count_with_ret, 6)

    def test_x25519_carry_fold_25519_boundaries_and_canonical(self) -> None:
        vecs = generate_x25519_fold_vectors(256)
        for isa in SUPPORTED_ISAS:
            base, opt = build_pqc_pair("x25519_carry_fold_25519", isa)
            self.assertTrue(verify_x25519_fold_exact(base, vecs[:64]).ok)
            self.assertTrue(verify_x25519_fold_exact(opt, vecs).ok)
            # Exact prime boundary 2^255 - 19 -> 0; 2^255 - 1 -> 18; 2^255 -> 19
            self.assertEqual(execute_pqc_program(opt, int_to_x25519_limbs(X25519_PRIME)), (0, 0, 0, 0, 0))
            self.assertEqual(execute_pqc_program(opt, (MASK51,) * 5), (18, 0, 0, 0, 0))
            self.assertEqual(execute_pqc_program(opt, (0, 0, 0, 0, 1 << 51)), (19, 0, 0, 0, 0))
            self.assertEqual(x25519_val(execute_pqc_program(opt, int_to_x25519_limbs(X25519_PRIME - 1))), X25519_PRIME - 1)
            self.assertLess(opt.instruction_count, base.instruction_count)

    def test_keccak_chi_row_and_theta_fips202_exact(self) -> None:
        chi_vecs = generate_keccak_chi_vectors(256)
        theta_vecs = generate_keccak_theta_vectors(256)
        for isa in SUPPORTED_ISAS:
            b_chi, o_chi = build_pqc_pair("keccak_chi_row", isa)
            self.assertTrue(verify_pqc_program(o_chi, chi_vecs).ok)
            self.assertLess(o_chi.instruction_count, b_chi.instruction_count)
            b_th, o_th = build_pqc_pair("keccak_theta_d_step", isa)
            self.assertTrue(verify_pqc_program(o_th, theta_vecs).ok)
            # Verify MSB bit-63 wraparound under ROTL64(_, 1)
            c_out, d_out = execute_pqc_program(o_th, (1 << 63, 0, 0, 0, 0, 0))
            self.assertEqual(c_out, 1 << 63)
            self.assertEqual(d_out, 1)
            self.assertLess(o_th.instruction_count, b_th.instruction_count)
        # Verify AArch64 BIC and x86_64 ANDN hit exact 40% reduction (20 -> 12 insns)
        for isa in ("AArch64", "x86_64"):
            b_chi, o_chi = build_pqc_pair("keccak_chi_row", isa)
            self.assertEqual((b_chi.instruction_count, o_chi.instruction_count), (20, 12))

    def test_rv64im_machine_word_assembler_and_decoder_parity(self) -> None:
        generators = {
            "mlkem_montgomery_reduce": generate_mlkem_mont_vectors,
            "mlkem_barrett_reduce": generate_mlkem_barrett_vectors,
            "mlkem_ntt_butterfly": generate_mlkem_ntt_vectors,
            "x25519_cswap_limb": generate_x25519_cswap_vectors,
            "x25519_carry_fold_25519": generate_x25519_fold_vectors,
            "keccak_chi_row": generate_keccak_chi_vectors,
            "keccak_theta_d_step": generate_keccak_theta_vectors,
        }
        for prim in SUPPORTED_PQC_PRIMITIVES:
            base, opt = build_pqc_pair(prim, "RV64IM")
            vecs = generators[prim](32)
            for prog in (base, opt):
                words = assemble_rv64im_words(prog, include_ret=True)
                self.assertEqual(words[-1], RV_RET_WORD)
                for v in vecs:
                    got_ir = execute_pqc_program(prog, v)
                    got_rv = decode_and_exec_rv64im(words, prog.in_regs, v, prog.out_regs)
                    self.assertEqual(got_rv, got_ir, f"RV64IM word mismatch for {prim}/{prog.variant}")

    def test_ct_static_taint_guard_positive_all_21_kernels(self) -> None:
        for prim in SUPPORTED_PQC_PRIMITIVES:
            for isa in SUPPORTED_ISAS:
                base, opt = build_pqc_pair(prim, isa)
                for prog in (base, opt):
                    ct = verify_pqc_constant_time(prog)
                    self.assertTrue(ct.ok, f"CT failed for {prim}/{isa}/{prog.variant}: {ct.violations}")
                    self.assertEqual(ct.branch_count, 0)
                    self.assertEqual(ct.secret_memory_accesses, 0)
                    self.assertEqual(ct.var_latency_ops, 0)
                    self.assertEqual(ct.secret_shift_ops, 0)
                    self.assertEqual(ct.callee_saved_clobbers, 0)

    def test_ct_static_taint_guard_rejects_branches_mem_div_secret_shift_and_callee_clobber(self) -> None:
        # 1. Secret branch
        p_br = PqcKernelProgram("test", "RV64IM", "neg", 32, (RV_A0,), (RV_A0,), (RV_A0,),
                                (PqcInsn("BLT", -1, RV_A0, 0, -1, 8),))
        self.assertFalse(verify_pqc_constant_time(p_br).ok)
        self.assertEqual(verify_pqc_constant_time(p_br).branch_count, 1)
        # 2. Secret memory load
        p_ld = PqcKernelProgram("test", "RV64IM", "neg", 32, (RV_A0,), (RV_A0,), (RV_A0,),
                                (PqcInsn("LD", RV_A1, RV_A0, -1, -1, 0),))
        self.assertFalse(verify_pqc_constant_time(p_ld).ok)
        self.assertEqual(verify_pqc_constant_time(p_ld).secret_memory_accesses, 1)
        # 3. Variable-latency DIVU
        p_div = PqcKernelProgram("test", "RV64IM", "neg", 32, (RV_A0, RV_A1), (RV_A0,), (RV_A0,),
                                 (PqcInsn("DIVU", RV_A0, RV_A0, RV_A1),))
        self.assertFalse(verify_pqc_constant_time(p_div).ok)
        self.assertEqual(verify_pqc_constant_time(p_div).var_latency_ops, 1)
        # 4. Secret-dependent shift amount
        p_sh = PqcKernelProgram("test", "RV64IM", "neg", 32, (RV_A0, RV_A1), (RV_A0,), (RV_A1,),
                                (PqcInsn("SLL64", RV_A0, RV_A0, RV_A1),))
        self.assertFalse(verify_pqc_constant_time(p_sh).ok)
        self.assertEqual(verify_pqc_constant_time(p_sh).secret_shift_ops, 1)
        # 5. Callee-saved s0 (x8) clobber
        p_cs = PqcKernelProgram("test", "RV64IM", "neg", 32, (RV_A0,), (RV_A0,), (RV_A0,),
                                (PqcInsn("ADDI64", 8, RV_A0, -1, -1, 1),))
        self.assertFalse(verify_pqc_constant_time(p_cs).ok)
        self.assertEqual(verify_pqc_constant_time(p_cs).callee_saved_clobbers, 1)

    def test_mlkem_montgomery_guard_rejects_wrong_qinv_3328(self) -> None:
        bad = build_mlkem_montgomery_program("RV64IM", superoptimized=True, qinv=3328, variant="mutant:qinv3328")
        res = verify_mlkem_montgomery_exact(bad, [(20,), (100,)])
        self.assertFalse(res.ok)
        self.assertIn("mlkem_montgomery_congruence_violation", res.failure_reason)

    def test_x25519_fold_guard_rejects_wrong_fold_const_17(self) -> None:
        bad = build_x25519_carry_fold_program("RV64IM", superoptimized=True, fold_const=17, variant="mutant:fold17")
        res = verify_x25519_fold_exact(bad, [int_to_x25519_limbs(X25519_PRIME)])
        self.assertFalse(res.ok)
        self.assertIn("x25519_field_congruence_or_canonical_violation", res.failure_reason)

    def test_five_pqc_mutants_all_killed_fail_closed(self) -> None:
        rep = verify_pqc_mutant_suite()
        self.assertTrue(rep["all_killed"])
        self.assertEqual(rep["total"], 5)
        self.assertEqual(rep["killed"], 5)
        self.assertEqual(rep["survived"], 0)

    def test_smtlib2_balanced_parens_and_mm0_coanchor_valid(self) -> None:
        for prim in SUPPORTED_PQC_PRIMITIVES:
            for isa in SUPPORTED_ISAS:
                base, opt = build_pqc_pair(prim, isa)
                smt = emit_smtlib2_equivalence(base, opt)
                self.assertIn("(set-logic QF_BV)", smt)
                self.assertIn("(check-sat)", smt)
                depth = 0
                for ch in smt:
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        self.assertGreaterEqual(depth, 0)
                self.assertEqual(depth, 0, f"Unbalanced SMT-LIB2 parens for {prim}/{isa}")
        mm0 = emit_pqc_mm0_coanchor()
        self.assertEqual(mm0["claim_count"], 5)
        self.assertTrue(mm0["mmb_magic_ok"])
        self.assertGreater(mm0["mmb_bytes"], 1000)

    def test_full_campaign_pple_v1_zero_pii_and_zero_kernel_authority(self) -> None:
        receipt = run_pqc_superopt_campaign(vectors_per_primitive=128)
        self.assertTrue(receipt["ok"])
        self.assertEqual(receipt["kernel_authority"], 0)
        self.assertEqual(KERNEL_AUTHORITY, 0)
        self.assertEqual(len(receipt["kernels"]), 21)
        self.assertTrue(receipt["pple_v1"]["validated"])
        self.assertEqual(receipt["pple_v1"]["episode_count"], 21)
        self.assertEqual(receipt["pple_v1"]["cell_count"], 21)
        self.assertEqual(receipt["mutant_suite"]["killed"], 5)
        assert_zero_pii(json.dumps(receipt, sort_keys=True), context="test_pqc_receipt")

    def test_aarch64_immediate_encoding_and_negative_reg_rejected(self) -> None:
        # Non-encodable ARMv8-A immediate 0x2000000 in ADDI64 must fail closed
        bad_imm = PqcKernelProgram(
            "mlkem_barrett_reduce",
            "AArch64",
            "neg:bad_imm",
            3,
            (0,),
            (0,),
            (0,),
            (PqcInsn("ADDI64", 1, 1, -1, -1, 0x2000000),),
        )
        ct_bad = verify_pqc_constant_time(bad_imm)
        self.assertFalse(ct_bad.ok)
        self.assertTrue(any("aarch64_addsub_imm12_oob" in v for v in ct_bad.violations))

        # Negative register index (< -1) must fail closed
        bad_reg = PqcKernelProgram(
            "mlkem_barrett_reduce",
            "RV64IM",
            "neg:bad_reg",
            32,
            (RV_A0,),
            (RV_A0,),
            (RV_A0,),
            (PqcInsn("ADD64", RV_A0, -2, RV_A0),),
        )
        ct_reg = verify_pqc_constant_time(bad_reg)
        self.assertFalse(ct_reg.ok)
        self.assertTrue(any("register_oob" in v for v in ct_reg.violations))


if __name__ == "__main__":
    unittest.main()
