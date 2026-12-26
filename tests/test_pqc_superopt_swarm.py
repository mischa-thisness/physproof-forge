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

    def test_cross_isa_system_sim_transfer_from_rv64im_seed_passes_churn_and_23_mutants(self) -> None:
        from pathlib import Path
        import tempfile
        from campaigns.pqc_superopt_swarm import (
            SCHEMA_SYSTEM_SIM,
            apply_cross_isa_system_sim_transfer,
            evaluate_cross_isa_repair_churn_gate,
        )
        from guards.model_policy import ModelPolicyViolationError

        # Construct a realistic deterministic RV64IM SystemSIM seed covering 7 targets (SYS-P2 & SYS-P5)
        seed_doc = {
            "schema": SCHEMA_SYSTEM_SIM,
            "kernel_authority": 0,
            "policy_model": "Gemini Neon (High)",
            "canonical_root_causes": ["SYS-P1", "SYS-P2", "SYS-P3", "SYS-P4", "SYS-P5", "SYS-P6"],
            "carried_from": None,
            "repair_churn_gate": evaluate_cross_isa_repair_churn_gate(total_attempts=10, repair_attempts=3),
            "problems": [
                {
                    "id": "SYS-P2",
                    "code": "POST_CODEGEN_CT_VIOLATION",
                    "layer": "L2-OS/metal",
                    "root_cause": "Post-codegen constant-time violation.",
                    "opened_round": 1,
                    "attempts": [
                        {
                            "attempt_id": "SYS-P2-A1",
                            "target": "ct_eq64",
                            "round": 1,
                            "policy_model": "Gemini Neon (High)",
                            "action": "CEGIS iter 1",
                            "observation": "Refuted candidate",
                            "touched_components": ["os/scripts/rv64_cegis_superopt.py"],
                            "predicted_targets": ["ct_eq64"],
                            "outcome": {
                                "fixed": [],
                                "missed": ["ct_eq64"],
                                "source_regressions": [],
                                "ct_ok": False,
                                "abi_ok": True,
                                "wasm_bytes_delta": 0,
                                "reverted_or_replaced": True,
                                "is_repair_attempt": False,
                            },
                        },
                        {
                            "attempt_id": "SYS-P2-A2",
                            "target": "ct_eq64",
                            "round": 2,
                            "policy_model": "Gemini Neon (High)",
                            "action": "CEGIS iter 2",
                            "observation": "Verified branchless winner",
                            "touched_components": ["os/scripts/rv64_cegis_superopt.py"],
                            "predicted_targets": ["ct_eq64"],
                            "outcome": {
                                "fixed": ["ct_eq64"],
                                "missed": [],
                                "source_regressions": [],
                                "ct_ok": True,
                                "abi_ok": True,
                                "wasm_bytes_delta": 0,
                                "reverted_or_replaced": False,
                                "is_repair_attempt": False,
                            },
                        },
                        {
                            "attempt_id": "SYS-P2-A3",
                            "target": "ct_is_zero64",
                            "round": 2,
                            "policy_model": "Gemini Neon (High)",
                            "action": "CEGIS iter 2 repair",
                            "observation": "Refuted candidate",
                            "touched_components": ["os/scripts/rv64_cegis_superopt.py"],
                            "predicted_targets": ["ct_is_zero64"],
                            "outcome": {
                                "fixed": [],
                                "missed": ["ct_is_zero64"],
                                "source_regressions": [],
                                "ct_ok": False,
                                "abi_ok": True,
                                "wasm_bytes_delta": 0,
                                "reverted_or_replaced": True,
                                "is_repair_attempt": True,
                            },
                        },
                    ],
                },
                {
                    "id": "SYS-P5",
                    "code": "CROSS_ISA_PCBM_IDIOM_TRANSFER",
                    "layer": "L1-metal",
                    "root_cause": "Cross-ISA idiom transfer.",
                    "opened_round": 1,
                    "attempts": [
                        {
                            "attempt_id": f"SYS-P5-A{i}",
                            "target": tname,
                            "round": 1,
                            "policy_model": "Gemini Neon (High)",
                            "action": f"RV64IM seed {tname}",
                            "observation": "Verified winner",
                            "touched_components": ["os/scripts/rv64_cegis_superopt.py"],
                            "predicted_targets": [tname],
                            "outcome": {
                                "fixed": [tname],
                                "missed": [],
                                "source_regressions": [],
                                "ct_ok": True,
                                "abi_ok": True,
                                "wasm_bytes_delta": 0,
                                "reverted_or_replaced": False,
                                "is_repair_attempt": False,
                            },
                        }
                        for i, tname in enumerate(
                            ("wc_mac_block_p61", "p61_mul", "p61_mod_reduce", "p61_add_mod", "ct_select64"),
                            start=1,
                        )
                    ],
                },
            ],
        }

        with tempfile.TemporaryDirectory() as td:
            seed_p = Path(td) / "rv64_seed_sim.json"
            out_p = Path(td) / "cross_isa_sim.json"
            seed_p.write_text(json.dumps(seed_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

            receipt = run_pqc_superopt_campaign(
                vectors_per_primitive=64,
                carried_system_sim_path=seed_p,
                system_sim_out_path=out_p,
                policy_model="Gemini Neon (XHigh)",
            )
            self.assertTrue(receipt["ok"])
            self.assertIn("system_sim_transfer", receipt)
            xfer = receipt["system_sim_transfer"]
            self.assertEqual(xfer["schema"], SCHEMA_SYSTEM_SIM)
            self.assertEqual(xfer["kernel_authority"], 0)
            self.assertEqual(xfer["source_isa"], "RV64IM")
            self.assertEqual(xfer["target_isas"], ["AArch64", "x86_64"])
            self.assertEqual(xfer["prior_rv64_targets_count"], 7)
            self.assertEqual(xfer["transfer_verified_kernels"], 14)
            self.assertEqual(xfer["wasm_bytes_delta"], 0)
            self.assertEqual(xfer["pqc_mutants_killed"], 5)
            gate = xfer["repair_churn_gate"]
            self.assertTrue(gate["ok"])
            self.assertLessEqual(gate["repair_churn_ratio"], 0.40)
            # The seed has no hardware-mutant counts and this campaign runs none.
            for key in ("mutant_retention_rate", "rtl_killed", "cmos_killed", "forged_lrat_killed"):
                self.assertIsNone(gate[key], key)
            self.assertTrue(out_p.is_file())
            written = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertEqual(written["carried_from"]["source_isa"], "RV64IM")
            self.assertEqual(written["policy_model"], "Gemini Neon (XHigh)")
            assert_zero_pii(out_p.read_text(encoding="utf-8"), context="test_cross_isa_sim_out")

            # Banned model fails closed on cross-ISA transfer
            with self.assertRaises(ModelPolicyViolationError):
                run_pqc_superopt_campaign(
                    vectors_per_primitive=32,
                    carried_system_sim_path=seed_p,
                    policy_model="flash",
                )

            # Survived hardware mutant fails closed
            with self.assertRaises(ValueError):
                apply_cross_isa_system_sim_transfer(
                    carried_system_sim_path=seed_p,
                    kernels=receipt["kernels"],
                    mutant_suite=receipt["mutant_suite"],
                    policy_model="Gemini Neon (High)",
                    rtl_killed=10,
                )
            measured = apply_cross_isa_system_sim_transfer(
                carried_system_sim_path=seed_p,
                kernels=receipt["kernels"],
                mutant_suite=receipt["mutant_suite"],
                rtl_killed=11,
                cmos_killed=6,
                forged_lrat_killed=6,
            )
            self.assertEqual(measured["repair_churn_gate"]["mutant_retention_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
