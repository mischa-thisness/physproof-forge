"""The Python `.pcbm` checkers must reject what the Rust verifier rejects, and constants must be exact."""
from __future__ import annotations

import struct
import unittest

from control import polytope_crown_6d as c6
from control import polytope_crown_nd as c4

RV_EXIT = [c6._rv_addi(17, 0, 93), c6._rv_ecall()]


def _build(isa: int, words: list[int], *, wcet: int | None = None, base: int, size: int) -> bytes:
    text = b"".join(struct.pack("<I", w) for w in words)
    return c6._pack_pcbm_v1_vmp1(isa, text, len(words) if wcet is None else wcet, base, size)[0]


class TestBurstF12Pcbm(unittest.TestCase):
    def test_store_into_own_code_is_rejected(self) -> None:
        # T1 = 0x8002_0000 (the code page), then SD zero into it.
        words = [c6._rv_lui(6, 0x4001_0000), c6._rv_slli(6, 6, 1), c6._rv_sd(6, 0, 0), *RV_EXIT]
        raw = _build(c6.ISA_RV64GC, words, base=c6.RV64_UMODE_CODE_BASE, size=0x10000)
        for verify in (c6.verify_pcbm_v1_rv64im_stage0_vcg, c4.verify_pcbm_v1_and_stage0_vcg):
            self.assertEqual(verify(raw), {"ok": False, "error": "store_code_overlap_at_2"})
        # A load from the same place stays allowed, as in Rust.
        words[2] = c6._rv_ld(7, 6, 0)
        raw = _build(c6.ISA_RV64GC, words, base=c6.RV64_UMODE_CODE_BASE, size=0x10000)
        for verify in (c6.verify_pcbm_v1_rv64im_stage0_vcg, c4.verify_pcbm_v1_and_stage0_vcg):
            self.assertTrue(verify(raw)["ok"])

    def test_aarch64_store_into_own_code_is_rejected(self) -> None:
        for insn, ok in ((c6._a64_strx(0, 9, 0), False), (c6._a64_ldrx(0, 9, 0), True)):
            words = [
                c6._a64_movz(9, c6.A64_EL0_CODE_BASE >> 16, 1),
                insn,
                c6._a64_movz(8, 93),
                0xD400_0001,
            ]
            raw = _build(c6.ISA_AARCH64, words, base=c6.A64_EL0_CODE_BASE, size=0x10000)
            res = c6.verify_pcbm_v1_aarch64_stage0_vcg(raw)
            self.assertEqual(res["ok"], ok, res)
            if not ok:
                self.assertEqual(res["error"], "store_code_overlap_at_1")

    def test_header_limits_match_rust(self) -> None:
        base, size = c6.RV64_UMODE_ARENA_BASE, c6.RV64_UMODE_ARENA_SIZE
        nop = c6._rv_addi(0, 0, 0)
        cap_words = c6.PCBM_MAX_TEXT_SIZE // 4
        cases = [
            (dict(words=RV_EXIT, base=base, size=size), None),
            (dict(words=[nop] * (cap_words - 2) + RV_EXIT, base=base, size=size), None),
            (dict(words=[nop] * (cap_words - 1) + RV_EXIT, base=base, size=size), "invalid_text_geometry"),
            (dict(words=RV_EXIT, wcet=1_000_000, base=base, size=size), None),
            (dict(words=RV_EXIT, wcet=1_000_001, base=base, size=size), "invalid_wcet"),
            (dict(words=RV_EXIT, wcet=0, base=base, size=size), "invalid_wcet"),
            (dict(words=RV_EXIT, base=base, size=0), "invalid_arena_window"),
            (dict(words=RV_EXIT, base=(1 << 64) - 8, size=8), "invalid_arena_window"),
            (dict(words=RV_EXIT, base=(1 << 64) - 8, size=7), None),
        ]
        for kw, error in cases:
            raw = _build(c6.ISA_RV64GC, **kw)
            for verify in (c6.verify_pcbm_v1_rv64im_stage0_vcg, c4.verify_pcbm_v1_and_stage0_vcg):
                self.assertEqual(verify(raw).get("error"), error)

    def test_rv64_constants_are_exact_up_to_int32_max(self) -> None:
        top = 1 << 31
        values = [-top, -top + 1, -2049, -2048, 0, 2047, 2048, top - 4097, top - 2049, top - 2048]
        values += [top - 2047, top - 1025, top - 2, top - 1]
        for emit in (c6._emit_rv_const_i32, c4._emit_const_i32):
            for val in values:
                words = [c6._rv_lui(6, 0x4001_8000), c6._rv_slli(6, 6, 1)]
                emit(words, 10, val)
                words += [c6._rv_sd(6, 10, 8), *RV_EXIT]
                regs, arena = c6.simulate_rv64im_zoh_nd(words, [0], 1, 1)
                self.assertEqual((regs, arena), ((val,), (val,)))
        with self.assertRaises(ValueError):
            c6._emit_rv_const_i32([], 10, top)


if __name__ == "__main__":
    unittest.main()
