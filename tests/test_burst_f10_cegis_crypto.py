"""Crypto kernels: constants must fit one instruction, and samples are not called a proof."""

from __future__ import annotations

from dataclasses import replace
import json
import unittest

from campaigns.rtx5090_cegis_crypto import (
    MASK26,
    P61_PRIME,
    SUPPORTED_ISAS,
    CryptoInsn,
    _build_p61_program,
    _build_poly1305_program,
    immediate_is_encodable,
    run_cegis_crypto_campaign,
    verify_constant_time_program,
)


class TestBurstF10CegisCrypto(unittest.TestCase):
    def test_encodable_immediates(self) -> None:
        for isa, op, imm, expected in (
            ("RV64IM", "ANDI64", 2047, True),
            ("RV64IM", "ANDI64", 2048, False),
            ("RV64IM", "ANDI64", MASK26, False),
            ("RV64IM", "SUBI64", 2048, True),
            ("RV64IM", "SUBI64", 1 << 26, False),
            ("RV64IM", "MULI64", 5, False),
            ("RV64IM", "MOVI", 1 << 26, True),
            ("RV64IM", "MOVI", P61_PRIME, False),
            ("AArch64", "ANDI64", P61_PRIME, True),
            ("AArch64", "ANDI64", 5, False),
            ("AArch64", "ANDI64", 0, False),
            ("AArch64", "ANDI64", 0x5555555555555555, True),
            ("AArch64", "SUBI64", 1 << 26, False),
            ("AArch64", "ADDI64", 0xFFF000, True),
            ("AArch64", "MOVI", 1 << 26, True),
            ("x86_64", "ANDI64", MASK26, True),
            ("x86_64", "ANDI64", P61_PRIME, False),
            ("x86_64", "MOVI", P61_PRIME, True),
            ("x86_64", "SHR64I", 64, False),
        ):
            with self.subTest(isa=isa, op=op, imm=imm):
                self.assertIs(immediate_is_encodable(isa, op, imm), expected)

    def test_verifier_rejects_a_constant_that_does_not_fit(self) -> None:
        prog = _build_p61_program("RV64IM")
        self.assertTrue(verify_constant_time_program(prog).ok)
        bad = replace(prog, insns=(*prog.insns, CryptoInsn("ANDI64", 0, 0, -1, P61_PRIME)))
        verdict = verify_constant_time_program(bad)
        self.assertFalse(verdict.ok)
        self.assertIn("immediate_not_encodable", verdict.violations[0])

    def test_constant_loads_are_counted(self) -> None:
        counts = {
            isa: (_build_poly1305_program(isa).instruction_count, _build_p61_program(isa).instruction_count)
            for isa in SUPPORTED_ISAS
        }
        self.assertEqual(counts, {"RV64IM": (55, 16), "AArch64": (53, 12), "x86_64": (51, 13)})

    def test_receipt_claims_samples_only(self) -> None:
        with self.assertRaises(ValueError):
            run_cegis_crypto_campaign(vectors_per_primitive=1)
        receipt = run_cegis_crypto_campaign(vectors_per_primitive=64)
        self.assertTrue(receipt["ok"])
        self.assertNotIn('"verified"', json.dumps(receipt["kernels"]))
        for kernel in receipt["kernels"]:
            self.assertEqual((kernel["vectors_checked"], kernel["equivalence_proved"]), (64, False))


if __name__ == "__main__":
    unittest.main()
