"""Unit tests for `forge.nanoda_fastpath` (`ndjson_pin --tier zero_axiom` + `nanoda_lib` Wasm)."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import tempfile
import unittest

from forge.nanoda_fastpath import (
    SCHEMA_NANODA_FASTPATH,
    NanodaFastPathError,
    resolve_default_kernel_wasm,
    verify_cic0_closure_with_nanoda,
)


def _write_pure_cic0_id_prop_closure(path: Path) -> str:
    """Write a minimal valid lean4export 3.1.0 pure-CIC_0 closure: `thm IdProp : ∀ P : Prop, P → P`."""
    # Name 1 = "IdProp", 2 = "P", 3 = "h"
    # Level 0 = zero (implicit in lean4export 3.1.0)
    # Expr 0 = sort 0 (Prop)
    # Expr 1 = bvar 0
    # Expr 2 = bvar 1
    # Expr 3 = forallE(h : bvar 0, bvar 1)   [under P : Prop, P -> P]
    # Expr 4 = forallE(P : Prop, Expr 3)     [∀ P : Prop, P → P]
    # Expr 5 = lam(h : bvar 0, bvar 0)       [fun h : P => h]
    # Expr 6 = lam(P : Prop, Expr 5)         [fun (P : Prop) (h : P) => h]
    lines = [
        json.dumps({"meta": {"format": {"version": "3.1.0"}, "exporter": {"name": "lean4export", "version": "3.1.0"}, "lean": {"version": "4.37.0", "githash": "0" * 40}}}),
        json.dumps({"in": 1, "str": {"pre": 0, "str": "IdProp"}}),
        json.dumps({"in": 2, "str": {"pre": 0, "str": "P"}}),
        json.dumps({"in": 3, "str": {"pre": 0, "str": "h"}}),
        json.dumps({"ie": 0, "sort": 0}),
        json.dumps({"ie": 1, "bvar": 0}),
        json.dumps({"ie": 2, "bvar": 1}),
        json.dumps({"ie": 3, "forallE": {"name": 3, "type": 1, "body": 2, "binderInfo": "default"}}),
        json.dumps({"ie": 4, "forallE": {"name": 2, "type": 0, "body": 3, "binderInfo": "default"}}),
        json.dumps({"ie": 5, "lam": {"name": 3, "type": 1, "body": 1, "binderInfo": "default"}}),
        json.dumps({"ie": 6, "lam": {"name": 2, "type": 0, "body": 5, "binderInfo": "default"}}),
        json.dumps({"thm": {"name": 1, "levelParams": [], "type": 4, "value": 6}}),
    ]
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return "IdProp"


class TestNanodaFastPath(unittest.TestCase):
    def test_verifies_real_cic0_closure_with_nanoda_wasm(self) -> None:
        wasm_p = resolve_default_kernel_wasm()
        if wasm_p is None:
            self.skipTest("physproof-live kernel.wasm not present locally")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "id_prop_cic0.ndjson.gz"
            decl = _write_pure_cic0_id_prop_closure(p)
            rec = verify_cic0_closure_with_nanoda(p, decl, kernel_wasm_path=wasm_p)
            self.assertEqual(rec["schema"], SCHEMA_NANODA_FASTPATH)
            self.assertEqual(rec["kernel_authority"], 0)
            self.assertTrue(rec["verify_ready"])
            self.assertEqual(rec["decl"], "IdProp")
            self.assertEqual(rec["axioms"], [])
            self.assertEqual(rec["quots_used"], [])
            self.assertEqual(rec["opaques_used"], [])
            self.assertEqual(rec["decls_checked"], 1)
            self.assertEqual(len(rec["kernel_statement_and_type_cone_sha256"]), 64)

    def test_rejects_non_zero_axiom_tier_and_axiom_smuggling_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1. Valid CIC_0 closure MUST STILL FAIL if caller requests non-zero_axiom tier!
            p_good = Path(td) / "good_cic0.ndjson.gz"
            decl = _write_pure_cic0_id_prop_closure(p_good)
            with self.assertRaisesRegex(NanodaFastPathError, r"requires tier='zero_axiom'"):
                verify_cic0_closure_with_nanoda(p_good, decl, tier="kernel_pure")

            # 2. Axiom smuggling (propext) MUST fail closed under zero_axiom tier
            p_bad = Path(td) / "bad_axiom.ndjson.gz"
            lines = [
                json.dumps({"meta": {"format": {"version": "3.1.0"}, "exporter": {"name": "lean4export", "version": "3.1.0"}, "lean": {"version": "4.37.0", "githash": "0" * 40}}}),
                json.dumps({"in": 1, "str": {"pre": 0, "str": "propext"}}),
                json.dumps({"in": 2, "str": {"pre": 0, "str": "BadThm"}}),
                json.dumps({"ie": 0, "sort": 0}),
                json.dumps({"ie": 1, "const": {"name": 1, "us": []}}),
                json.dumps({"axiom": {"name": 1, "levelParams": [], "type": 0}}),
                json.dumps({"thm": {"name": 2, "levelParams": [], "type": 0, "value": 1}}),
            ]
            with gzip.open(p_bad, "wt", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")

            with self.assertRaises(NanodaFastPathError):
                verify_cic0_closure_with_nanoda(p_bad, "BadThm", tier="zero_axiom")


if __name__ == "__main__":
    unittest.main()
