"""Unit tests for `forge.nanoda_fastpath` (`ndjson_pin --tier zero_axiom` + `nanoda_lib` Wasm)."""
from __future__ import annotations

from contextlib import redirect_stderr
import gzip
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from forge.nanoda_fastpath import (
    SCHEMA_NANODA_FASTPATH,
    NanodaFastPathError,
    main,
    resolve_default_kernel_wasm,
    verify_cic0_closure_with_nanoda,
)
from guards.kernel_primitives import LAWS
from tests.test_kernel_primitives import BASIC, HONEST, LOGIC, NAT, STRINGS, closure, definition, with_literal

SAME = "theorem same (P : Prop) (h : P) : P := h"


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

    def _verify(self, text: str, decl: str, kernel=None):
        """`kernel` stands in for the real one, so that the other stages are also tested where it is missing."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "closure.ndjson"
            p.write_text(text, encoding="utf-8")
            if kernel is None:
                return verify_cic0_closure_with_nanoda(p, decl)
            located = mock.patch("forge.nanoda_fastpath.locate_kernel", return_value=("node", Path(__file__)))
            with located, mock.patch("forge.nanoda_fastpath.run_nanoda_kernel", kernel):
                return verify_cic0_closure_with_nanoda(p, decl)

    def test_honest_closure_passes_all_stages(self) -> None:
        text = closure(LOGIC, NAT, *HONEST.values(), "theorem two : Nat.add 1 1 = 2 := rfl")
        seen = {}

        def kernel(checked, decl, *_):
            seen[decl] = checked
            return {"report": {"ok": True, "decls_checked": 1}}

        receipt = self._verify(text, "two", kernel)
        self.assertEqual(seen["two"], text)
        self.assertEqual((receipt["verify_ready"], receipt["primitives"]["law_checked"]), (True, list(LAWS)))

    def test_unreadable_files_are_refused(self) -> None:
        good = closure(LOGIC, NAT, SAME)
        half = json.dumps({"in": good.count('"in":') + 1, "str": {"pre": 0, "str": "\ud800"}})
        for what, data in {
            "bytes": b"\xff\xfe" + good.encode(),
            "byte order mark": b"\xef\xbb\xbf" + good.encode(),
            "text": b"hello",
            "nothing": b"",
            "list": b"[1]",
            "nesting": good.encode() + b"[" * 100_000,
            "half a character": good.encode() + half.encode(),
            "another theorem": closure(LOGIC, NAT).encode(),
            "missing": None,
        }.items():
            with self.subTest(what), tempfile.TemporaryDirectory() as td:
                p = Path(td) / "closure.ndjson"
                if data is not None:
                    p.write_bytes(data)
                with redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(main(["--ndjson", str(p), "--decl", "same"]), 1)
                self.assertRegex(err.getvalue(), "^REJECTED .*(closure.ndjson|unreadable export)")

    def test_refuses_a_nat_that_does_not_fit_number_literals(self) -> None:
        text = closure(LOGIC, "inductive Nat : Type", SAME)
        with self.assertRaisesRegex(NanodaFastPathError, "Nat has the constructors"):
            self._verify(text, "same")

    def test_quoted_names_are_refused(self) -> None:
        # One name part for ndjson_pin, two for the kernel: the receipt could be about another theorem
        text = closure(LOGIC, SAME).replace('"str":"same"', '"str":"sa.me"')
        with self.assertRaisesRegex(NanodaFastPathError, "read quoted names differently"):
            self._verify(text, "«sa.me»")

    def test_missing_kernel_is_not_blamed_on_the_file(self) -> None:
        text = closure(LOGIC, NAT, *HONEST.values(), "theorem two : Nat.add 1 1 = 2 := rfl")
        with mock.patch("forge.nanoda_fastpath.resolve_default_kernel_wasm", return_value=None):
            with self.assertRaisesRegex(NanodaFastPathError, "^Unable to locate"):
                self._verify(text, "two")

    def test_kernel_that_does_not_answer(self) -> None:
        text = closure(LOGIC, NAT, "def Nat.mod (n m : Nat) : Nat := n", SAME)
        stuck = mock.patch("subprocess.run", side_effect=subprocess.TimeoutExpired("node", 60))
        with mock.patch("shutil.which", return_value="node"), stuck, self.assertRaisesRegex(
            NanodaFastPathError, "no answer about same in 60 s .without native arithmetic for Nat.mod"
        ), tempfile.TemporaryDirectory() as td:
            closure_path, wasm = Path(td) / "closure.ndjson", Path(td) / "kernel.wasm"
            closure_path.write_text(text, encoding="utf-8")
            wasm.write_bytes(b"")
            verify_cic0_closure_with_nanoda(closure_path, "same", kernel_wasm_path=wasm)

    def test_kernel_has_to_accept_the_arithmetic_first(self) -> None:
        text = closure(LOGIC, NAT, *HONEST.values(), "theorem two : Nat.add 1 1 = 2 := rfl")
        seen = []

        def kernel(checked, decl, *_):
            seen.append(decl)
            if decl.startswith("_forge_audit."):
                raise NanodaFastPathError("refuted")
            return {"report": {"ok": True, "decls_checked": 1}}

        with self.assertRaisesRegex(NanodaFastPathError, "not confirm the definitions of .*'Nat.add'.*refuted"):
            self._verify(text, "two", kernel)
        self.assertEqual(seen, ["_forge_audit.Nat.mod.law2"])
        if resolve_default_kernel_wasm() is not None:
            receipt = self._verify(text, "two")
            self.assertEqual(receipt["primitives"]["law_checked"], list(LAWS))
            self.assertRegex(receipt["kernel_wasm_sha256"], "^[0-9a-f]{64}$")
            with self.assertRaisesRegex(NanodaFastPathError, "not confirm the definitions"):
                self._verify(closure(LOGIC, NAT, definition("Nat.add", 1), "theorem zero : Nat.add 0 0 = 0 := rfl"), "zero")

    def test_kernel_has_to_accept_string_literals_too(self) -> None:
        text = closure(LOGIC, NAT, *BASIC.values(), STRINGS, "inductive String : Type | ofList (l : List Char) : String", SAME)
        seen = []

        def kernel(checked, decl, *_):
            seen.append(decl)
            if decl.startswith("_forge_audit.String."):
                raise NanodaFastPathError("refuted")
            return {"report": {"ok": True, "decls_checked": 1}}

        with self.assertRaisesRegex(NanodaFastPathError, "not confirm the definitions of the string functions: refuted"):
            self._verify(with_literal(text), "same", kernel)
        self.assertEqual(seen, ["_forge_audit.Nat.ble.law3", "_forge_audit.String.law1"])
        self.assertTrue(self._verify(text, "same", lambda *_: {"report": {"ok": True, "decls_checked": 1}})["verify_ready"])


if __name__ == "__main__":
    unittest.main()
