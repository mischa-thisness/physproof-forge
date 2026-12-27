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

from forge.cic0.core import PROP, Decl, app, bvar, const, pi
from forge.cic0.elab import Elaborator
from forge.cic0.export import export_closure
from forge.nanoda_fastpath import (
    SCHEMA_NANODA_FASTPATH,
    NanodaFastPathError,
    main,
    verify_cic0_closure_with_nanoda,
)
from guards.kernel_primitives import LAWS, counting_probe, prepare_primitive_audit
from tests.test_kernel_primitives import (
    BASIC, HONEST, LOGIC, NAT, STRINGS, closure, definition, missing_kernel, needs_kernel, with_literal,
)

SAME = "theorem same (P : Prop) (h : P) : P := h"
# What Node.js answers: its exit code and its error message
ACCEPTED, REFUSED = (0, ""), (1, "RuntimeError: unreachable\n    at wasm://wasm/0")


def sound_kernel(text: str) -> tuple[int, str]:
    """Stands in for a kernel that knows a forged proof when it sees one, or rather the one of the self-test."""
    return REFUSED if text == counting_probe(honest=False)[0] else ACCEPTED


def forged_variables() -> str:
    """Proves ``anything : ∀ p, p`` with a kernel that numbers open variables with 16 bits and starts again at 0.

    ``Left8 p`` and ``Right8 p`` put 65,535 unused variables in front of ``p``. After them ``b`` gets the number that ``a``
    has, so ``a → b`` looks like ``a → a``. The file itself nests no more than 257 variables.
    """
    many = "x " * 255
    el = Elaborator()
    el.load(f"""
    inductive True : Prop | intro : True
    def Left0 (p : Prop) : Prop := ∀ ({many}: Prop), p
    def Right0 (p : Prop) : Prop := ∀ ({many}: Prop), p
    theorem enter0 (p : Prop) (h : p) : Left0 p := fun {many}=> h
    theorem leave0 (p : Prop) (h : Right0 p) : p := h {"True " * 255}""")
    for k in range(8):
        el.load(f"""
        def Left{k + 1} (p : Prop) : Prop := ∀ (x : Prop), Left{k} (Left{k} p)
        def Right{k + 1} (p : Prop) : Prop := ∀ (x : Prop), Right{k} (Right{k} p)
        theorem enter{k + 1} (p : Prop) (h : p) : Left{k + 1} p := fun x => enter{k} (Left{k} p) (enter{k} p h)
        theorem leave{k + 1} (p : Prop) (h : Right{k + 1} p) : p := leave{k} p (leave{k} (Right{k} p) (h True))""")
    el.load("""
    def Same (a : Prop) : Prop := ∀ (b : Prop), a → a
    def Other (a : Prop) : Prop := ∀ (b : Prop), a → b
    theorem honest (a : Prop) : Left8 (Same a) := enter8 (Same a) (fun b h => h)""")
    false_claim = pi("a", PROP, app(const("Right8"), app(const("Other"), bvar(0))))
    el.env.add(Decl("thm", "false_step", (), false_claim, const("honest")))
    el.load("""theorem anything (p : Prop) : p :=
      have all : Other True := leave8 (Other True) (false_step True); all p True.intro""")
    return export_closure(el.env, ["anything"])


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
    @needs_kernel
    def test_verifies_real_cic0_closure_with_nanoda_wasm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "id_prop_cic0.ndjson.gz"
            decl = _write_pure_cic0_id_prop_closure(p)
            rec = verify_cic0_closure_with_nanoda(p, decl)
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
        def stuck(text):
            if "counting-probe" in text:
                return sound_kernel(text)
            raise subprocess.TimeoutExpired("node", 60)

        text = closure(LOGIC, NAT, "def Nat.mod (n m : Nat) : Nat := n", SAME)
        with self.assertRaisesRegex(NanodaFastPathError, "no answer about same in 60 s .without native arithmetic for Nat.mod"):
            self._verify_with_node(stuck, text)

    def _verify_with_node(self, answer, *texts: str) -> None:
        """Look for the theorem ``same`` in each text, one after the other. ``answer`` stands in for Node.js."""
        def run(command, **_):
            code, error = answer(Path(command[-2]).read_text(encoding="utf-8"))
            report = {"ok": True, "target_found": True, "target_is_proof": True, "axioms": [], "decls_checked": 1}
            return subprocess.CompletedProcess(command, code, "" if code else json.dumps({"report": report}), error)

        node = mock.patch("shutil.which", return_value="node"), mock.patch("subprocess.run", side_effect=run)
        with node[0], node[1], tempfile.TemporaryDirectory() as td:
            closure_path, wasm = Path(td) / "closure.ndjson", Path(td) / "kernel.wasm"
            wasm.write_bytes(b"")
            for text in texts:
                closure_path.write_text(text, encoding="utf-8")
                verify_cic0_closure_with_nanoda(closure_path, "same", kernel_wasm_path=wasm)

    def test_a_sound_kernel_is_tested_once(self) -> None:
        asked = []

        def kernel(text):
            asked.append(text)
            return sound_kernel(text)

        text = closure(LOGIC, NAT, SAME)
        self._verify_with_node(kernel, text, text)
        self.assertEqual(asked, [counting_probe(honest=False)[0], counting_probe(honest=True)[0], text, text])

    def test_a_kernel_that_accepts_everything_is_noticed(self) -> None:
        with self.assertRaisesRegex(NanodaFastPathError, "^kernel.wasm accepts a forged proof"):
            self._verify_with_node(lambda text: ACCEPTED, closure(LOGIC, NAT, SAME))

    def test_a_kernel_that_refuses_everything_is_noticed(self) -> None:
        with self.assertRaisesRegex(NanodaFastPathError, "^kernel.wasm refuses an honest proof"):
            self._verify_with_node(lambda text: REFUSED, closure(LOGIC, NAT, SAME))

    def test_a_crash_in_the_self_test_is_no_refusal(self) -> None:
        def out_of_stack(text):
            return ACCEPTED if sound_kernel(text) == ACCEPTED else (1, "RangeError: Maximum call stack size exceeded")

        with self.assertRaisesRegex(NanodaFastPathError, "^kernel.wasm does not finish its self-test: .* RangeError"):
            self._verify_with_node(out_of_stack, closure(LOGIC, NAT, SAME))

    def test_miscounted_variables_prove_nothing(self) -> None:
        text = forged_variables()
        self.assertEqual(prepare_primitive_audit(text).violations, [])  # nothing in the file gives it away
        old_build = "kernel.wasm accepts a forged proof"
        if missing_kernel() and old_build not in missing_kernel():
            self.skipTest(missing_kernel())
        with self.assertRaisesRegex(NanodaFastPathError, f"^{old_build}|REJECTED anything .*unreachable"):
            self._verify(text, "anything")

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

    @needs_kernel
    def test_real_kernel_checks_the_arithmetic(self) -> None:
        text = closure(LOGIC, NAT, *HONEST.values(), "theorem two : Nat.add 1 1 = 2 := rfl")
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
