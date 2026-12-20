"""Unit tests for stdlib `forge/bdag_exporter.py` and `forge/mm0_edag_coanchor.py`."""

from __future__ import annotations

import gzip
import json
import struct
import tempfile
import unittest
from pathlib import Path

from forge.bdag_exporter import BDAG_MAGIC, export_ndjson_to_bdag
from forge.mm0_edag_coanchor import (
    CANONICAL_COANCHOR_CLAIMS,
    build_bitblasted_cnf_and_lpr_for_cert,
    build_bv_decide_retired_smtlib,
    build_mm0_and_mmb,
)


class TestBdagAndMm0Coanchor(unittest.TestCase):
    def test_mm0_and_mmb_v1_zero_sorry_emission(self) -> None:
        mm0_text, mmb_bytes = build_mm0_and_mmb(CANONICAL_COANCHOR_CLAIMS)
        self.assertIn("delimiter $ ( ) $;", mm0_text)
        self.assertIn("theorem cosmology_union3_ldlt_gt_3sigma:", mm0_text)
        self.assertIn("theorem nist_bell_2015_holdout_1945_excess:", mm0_text)
        self.assertIn("theorem cmos0_sky130_nmos_rail_drop_lt_voh:", mm0_text)
        self.assertIn("theorem autophysis_oed_rb_cs_549sigma_tension:", mm0_text)
        self.assertEqual(mmb_bytes[:4], b"MM0B")
        self.assertEqual(mmb_bytes[4], 1)  # version 1
        self.assertEqual(mmb_bytes[5], 2)  # 2 sorts: nat, wff
        num_terms, num_thms = struct.unpack_from("<II", mmb_bytes, 8)
        self.assertEqual(num_terms, 7)
        self.assertEqual(num_thms, 28 + len(CANONICAL_COANCHOR_CLAIMS))

    def test_cake_lpr_and_smtlib_bv_decide_obligations(self) -> None:
        smt = build_bv_decide_retired_smtlib()
        self.assertEqual(len(smt), 8)
        for name, txt in smt.items():
            self.assertIn("(set-logic QF_BV)", txt, name)
            self.assertIn("(check-sat)", txt, name)

        for cl in CANONICAL_COANCHOR_CLAIMS:
            cnf, lpr = build_bitblasted_cnf_and_lpr_for_cert(cl.name, cl.a * cl.b, cl.c * cl.d)
            self.assertIn("p cnf 3 4", cnf)
            self.assertEqual(lpr.strip(), "5 0 1 2 3 4 0")

    def test_bdag_exporter_full_and_pruned_and_rejects_96_dual_key(self) -> None:
        lines = [
            json.dumps({"meta": {"format": {"version": "3.1.0"}}}),
            json.dumps({"in": 1, "str": {"pre": 0, "str": "Init"}}),
            json.dumps({"in": 2, "str": {"pre": 1, "str": "Bool"}}),
            json.dumps({"in": 3, "str": {"pre": 0, "str": "MyTheorem"}}),
            json.dumps({"ie": 0, "sort": 0}),
            json.dumps({"axiom": {"name": 2, "levelParams": [], "type": 0}}),
            json.dumps({"thm": {"name": 3, "levelParams": [], "type": 0, "value": 0}}),
        ]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.ndjson.gz"
            p.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode("utf-8")))
            blob_full, st_full = export_ndjson_to_bdag(p, mode="full")
            self.assertEqual(blob_full[:4], BDAG_MAGIC)
            self.assertEqual(st_full.num_decls, 2)
            self.assertFalse(st_full.requires_heuristic_is_def_eq)

            blob_pruned, st_pruned = export_ndjson_to_bdag(p, mode="pruned")
            self.assertEqual(blob_pruned[:4], BDAG_MAGIC)
            self.assertEqual(st_pruned.num_pruned_init, 1)

            # nanoda_lib #96 dual-key line MUST be rejected fail-closed!
            p_bad = Path(td) / "bad96.ndjson"
            p_bad.write_text(
                "\n".join(lines[:-1] + [json.dumps({"def": {"name": 3, "type": 0, "value": 0}, "thm": {"name": 3, "type": 0, "value": 0}})]) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                export_ndjson_to_bdag(p_bad, mode="full")


if __name__ == "__main__":
    unittest.main()
