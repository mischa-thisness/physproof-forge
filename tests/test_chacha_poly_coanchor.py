"""Unit tests for Lane 2 RFC 8439 ChaCha20-Poly1305 SMT-LIB2 / MM0-MMB co-anchors
and pure-stdlib RV64IM `.pcbm` v1 + `VMP1` lowering of AcrobotHybrid4D & Toffoli3Q6D."""

from __future__ import annotations

import struct
import unittest

from campaigns.lyapunov_swingup_discovery import (
    MLPNQ411MultiOut,
    frontier_spec_from_payload,
    load_embedded_frontier_bundle,
)
from control.polytope_crown_6d import (
    CAP_WX_STRICT,
    ISA_RV64GC,
    PCBM_HEADER_SIZE,
    PCBM_MAGIC,
    PCBM_VERSION_1,
    VMP1_PROOF_SIZE,
    verify_pcbm_v1_rv64im_stage0_vcg,
)
from forge.mm0_edag_coanchor import (
    CANONICAL_COANCHOR_CLAIMS,
    CHACHA_POLY_AND_FRONTIER_MM0_CLAIMS,
    POLY1305_PRIME_P130,
    build_bitblasted_cnf_and_lpr_for_cert,
    build_chacha_poly_and_frontier_mm0_mmb,
    build_chacha_poly_smtlib,
    emit_and_verify_frontier_pcbm_suite,
    emit_frontier_rv64im_pcbm,
    eval_frontier_controller_exact_q20,
    simulate_frontier_rv64im_zoh,
    verify_frontier_rv64im_pcbm_parity,
)
from tests.test_bdag_and_mm0_coanchor import refutes


def _balanced_parens(text: str) -> bool:
    depth = 0
    for line in text.splitlines():
        code = line.split(";", 1)[0]
        for ch in code:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    return False
    return depth == 0


class TestChaChaPolyCoanchor(unittest.TestCase):
    def test_chacha_poly_smtlib_obligations_well_formed(self) -> None:
        smt = build_chacha_poly_smtlib()
        expected_keys = {
            "chacha20_qr_equiv",
            "chacha20_rfc8439_vec",
            "poly1305_mask_select_equiv",
            "poly1305_boundary_2_130_m5",
        }
        self.assertEqual(set(smt.keys()), expected_keys)
        for name, txt in smt.items():
            self.assertIn("(set-logic QF_BV)", txt, name)
            self.assertIn("(check-sat)", txt, name)
            self.assertTrue(_balanced_parens(txt), f"Unbalanced parens in {name}")

        # Verify RFC 8439 Section 2.1.1 official test vector constants
        vec = smt["chacha20_rfc8439_vec"]
        for tok in ("11111111", "01020304", "9b8d6f43", "01234567", "ea2a92f4", "cb1cf8ce", "4581472e", "5881c4bb"):
            self.assertIn(tok, vec.lower())

        # Verify Poly1305 2^130 - 5 boundary constants
        bnd = smt["poly1305_boundary_2_130_m5"]
        for tok in ("03fffffb", "03ffffff", "04000000"):
            self.assertIn(tok, bnd.lower())

    def test_chacha_poly_and_frontier_mm0_mmb_v1(self) -> None:
        self.assertEqual(len(CANONICAL_COANCHOR_CLAIMS), 10)
        self.assertEqual(POLY1305_PRIME_P130, (1 << 130) - 5)
        self.assertEqual(len(CHACHA_POLY_AND_FRONTIER_MM0_CLAIMS), 9)

        mm0_text, mmb_bytes = build_chacha_poly_and_frontier_mm0_mmb()
        self.assertIn("delimiter $ ( ) $;", mm0_text)
        self.assertEqual(mmb_bytes[:4], b"MM0B")
        self.assertEqual(mmb_bytes[4], 1)
        self.assertEqual(mmb_bytes[5], 2)
        num_terms, num_thms = struct.unpack_from("<II", mmb_bytes, 8)
        self.assertEqual(num_terms, 7)
        self.assertEqual(num_thms, 28 + len(CHACHA_POLY_AND_FRONTIER_MM0_CLAIMS))

        for cl in CHACHA_POLY_AND_FRONTIER_MM0_CLAIMS:
            self.assertIn(f"theorem {cl.name}:", mm0_text)
            self.assertLess(cl.a * cl.b, cl.c * cl.d, cl.name)
            cnf, lpr = build_bitblasted_cnf_and_lpr_for_cert(cl.name, cl.a * cl.b, cl.c * cl.d)
            self.assertTrue(refutes(cnf, lpr), cl.name)

    def test_acrobot_hybrid4d_rv64im_pcbm_256_parity_and_tamper(self) -> None:
        bundle = load_embedded_frontier_bundle()
        spec, _, _ = frontier_spec_from_payload(bundle["systems"]["acrobot_hybrid4d"])
        res = verify_frontier_rv64im_pcbm_parity(spec, sample_count=256)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["states_tested"], 256)
        self.assertEqual(res["states_bit_exact"], 256)
        self.assertGreater(res["tamper_1lsb_diverged_states"], 0)
        self.assertTrue(res["tamper_1bit_pcbm_rejected"])

        art = res["artifact"]
        self.assertEqual(art["in_dim"], 4)
        self.assertEqual(art["hidden_dim"], 8)
        self.assertEqual(art["out_dim"], 1)
        self.assertEqual(art["isa_id"], ISA_RV64GC)
        self.assertEqual(art["cap_flags"], CAP_WX_STRICT)
        self.assertEqual(art["dynamic_branches"], 0)
        self.assertEqual(art["backward_loops"], 0)
        self.assertEqual(art["heap_bytes"], 0)
        self.assertEqual(art["proof_size_bytes"], VMP1_PROOF_SIZE)
        raw = art["pcbm_bytes"]
        self.assertEqual(raw[:4], PCBM_MAGIC)
        self.assertEqual(struct.unpack_from("<I", raw, 4)[0], PCBM_VERSION_1)
        self.assertEqual(len(raw), PCBM_HEADER_SIZE + art["text_size_bytes"] + VMP1_PROOF_SIZE)

        # Header CRC & VMP1 proof tamper MUST fail closed
        bad_hdr = bytearray(raw)
        bad_hdr[24] ^= 0x01
        self.assertFalse(verify_pcbm_v1_rv64im_stage0_vcg(bytes(bad_hdr))["ok"])

        bad_vmp = bytearray(raw)
        bad_vmp[-1] ^= 0x01
        self.assertFalse(verify_pcbm_v1_rv64im_stage0_vcg(bytes(bad_vmp))["ok"])

    def test_toffoli3q6d_rv64im_pcbm_256_parity_and_tamper(self) -> None:
        bundle = load_embedded_frontier_bundle()
        spec, _, _ = frontier_spec_from_payload(bundle["systems"]["toffoli3q6d"])
        res = verify_frontier_rv64im_pcbm_parity(spec, sample_count=256)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["states_tested"], 256)
        self.assertEqual(res["states_bit_exact"], 256)
        self.assertGreater(res["tamper_1lsb_diverged_states"], 0)
        self.assertTrue(res["tamper_1bit_pcbm_rejected"])

        art = res["artifact"]
        self.assertEqual(art["in_dim"], 6)
        self.assertEqual(art["hidden_dim"], 12)
        self.assertEqual(art["out_dim"], 3)
        self.assertEqual(art["dynamic_branches"], 0)
        self.assertEqual(art["backward_loops"], 0)
        self.assertTrue(art["stage0_vcg"]["ok"])

        # Explicitly verify 3-channel clamping & bit-exactness across sampled states
        for s in res["states"]:
            expected = eval_frontier_controller_exact_q20(spec.controller, spec.u_clamps_q20, s)
            reg_outs, arena_outs = simulate_frontier_rv64im_zoh(art["words"], s, 6, 3)
            self.assertEqual(len(reg_outs), 3)
            self.assertEqual(reg_outs, expected)
            self.assertEqual(arena_outs, expected)
            for u_m, bnd in zip(reg_outs, spec.u_clamps_q20):
                self.assertLessEqual(abs(u_m), bnd)

    def test_frontier_pcbm_suite_and_rejects_non_q411(self) -> None:
        suite = emit_and_verify_frontier_pcbm_suite(sample_count=256)
        self.assertTrue(suite["ok"])
        self.assertEqual(set(suite["systems"].keys()), {"acrobot_hybrid4d", "toffoli3q6d"})

        bundle = load_embedded_frontier_bundle()
        spec, _, _ = frontier_spec_from_payload(bundle["systems"]["acrobot_hybrid4d"])
        bad_ctrl = MLPNQ411MultiOut(
            in_dim=4,
            out_dim=1,
            w1=spec.controller.w1,
            b1=spec.controller.b1,
            w2=spec.controller.w2,
            b2=(1,),  # Not a multiple of Q_WEIGHT_STEP (512)
        )
        object.__setattr__(spec, "controller", bad_ctrl)
        with self.assertRaises(ValueError):
            emit_frontier_rv64im_pcbm(spec)


if __name__ == "__main__":
    unittest.main()
