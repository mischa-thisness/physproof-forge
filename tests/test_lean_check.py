"""The second check with Lean's own kernel, and the theorems about the real numbers.

Most tests need no Lean: they compare the Lean text with the theory, and run the driver with a
stand-in for the program. The others run where Lean v4.37.0 is installed, those over the real numbers
only if the environment variable ``FORGE_MATHLIB`` names a built Mathlib.
"""
from __future__ import annotations

import io
import json
import os
import re
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
from unittest import mock

from control.lifted_certificate import Certificate
from control.lifted_search import find_certificate
from control.lifted_systems import CERTIFIED_LOOPS
from forge.cic0.core import L1, PROP, Decl, app, bvar, const, lam, lit, pi, show
from forge.cic0.elab import Elaborator
from forge.cic0.export import export_closure
from forge.cic0.importer import read_closure
from forge.lean_check import LEAN_DIR, LEAN_VERSION, LeanCheckError, LeanRunner, check_file, locate_lean, main, mathlib_folders
from forge.lifted_theory import PIN, PUBLISHED, THEORY_DIR, ClaimMismatch, compiled_theory, export_certificate, export_claim
from forge.lifted_theory import export_theory, statement_pin, theorem_name
from guards.kernel_primitives import prepare_primitive_audit
from tests.test_kernel_primitives import LOGIC, NAT, with_literal
from tests.test_lifted_certificate import toy

try:
    LEAN = locate_lean()
except LeanCheckError:
    LEAN = None
MATHLIB = os.environ.get("FORGE_MATHLIB", "")
needs_lean = unittest.skipUnless(LEAN, f"Lean {LEAN_VERSION} is not installed")
needs_mathlib = unittest.skipUnless(LEAN and MATHLIB, "FORGE_MATHLIB does not name a built Mathlib")

SYSTEM = toy(eps=64, error=F(1, 8), idle=True)  # needs everything a certificate can consist of
STANDARD = "[propext,\n Classical.choice,\n Quot.sound]"


@lru_cache(maxsize=1)
def certificate() -> Certificate:
    return find_certificate(SYSTEM)


def lean_text(name: str) -> str:
    return (LEAN_DIR / f"{name}.lean").read_text(encoding="utf-8")


def without_comments(text: str) -> str:
    return re.sub(r"--[^\n]*", "", re.sub(r"/-.*?-/", "", text, flags=re.S))


class Files(unittest.TestCase):
    def file(self, text: str, name: str = "toy") -> Path:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / f"{name}.ndjson"
        path.write_text(text, encoding="utf-8", newline="\n")
        return path


class TestLeanText(unittest.TestCase):
    def compare_with_theory(self, text: str) -> list:
        """Compile Lean text with the Forge's own compiler: the names whose types differ from the theory's."""
        el = Elaborator()
        el.load((THEORY_DIR / "base.cic0").read_text(encoding="utf-8"))
        before = set(el.env.decls)
        el.load(f"namespace Lifted\n{text}\nend Lifted\n")
        theory = compiled_theory().env.decls
        new = [n for n in el.env.decls if n not in before]
        self.assertGreater(len(new), 25)
        return [n for n in new if n not in theory or show(el.env.decls[n].type) != show(theory[n].type)]

    def test_the_lean_structures_are_those_of_the_theory(self) -> None:
        text = without_comments(lean_text("OrdRing"))
        text = text[text.index("structure CSemi") : text.index("@[reducible]")]
        self.assertEqual(self.compare_with_theory(text), [])
        # ... and a changed law is noticed
        weaker = text.replace("le (toCSemi.add a c) (toCSemi.add b c)", "le (toCSemi.add a c) (toCSemi.add a c)")
        self.assertNotEqual(weaker, text)
        self.assertIn("Lifted.OrdRing.add_le_add", self.compare_with_theory(weaker))
        # The rational-number bridge and CartPole closed-loop proof repeat the same structures.
        rat = without_comments(lean_text("RatFalsifier"))
        self.assertEqual(self.compare_with_theory(rat[rat.index("structure CSemi") : rat.index("private def ratHalf")]), [])
        cp = without_comments(lean_text("CartPoleClosedLoop"))
        self.assertEqual(self.compare_with_theory(cp[cp.index("structure CSemi") : cp.index("def rpow")]), [])

    def test_the_lean_data_types_are_those_of_the_theory(self) -> None:
        text = without_comments(lean_text("RealLoops"))
        self.assertEqual(self.compare_with_theory(text[text.index("inductive Row :") : text.index("end Lifted")]), [])

    def test_no_way_around_the_kernel(self) -> None:
        forbidden = (
            r"\bsorry\b", r"\badmit\b", r"^\s*axiom\b", r"\bnative_decide\b", r"WithoutChecking", r"\bskipKernelTC\b", r"\bdoCheck\b",
            r"\bunsafe\s+(def|theorem)\b", r"^\s*prelude\b", r"\b(implemented_by|extern)\b", r"\bset_option\b",
        )
        files = sorted(LEAN_DIR.glob("*.lean"))
        self.assertEqual(
            [p.stem for p in files],
            ["CartPoleClosedLoop", "CheckClosure", "ClosureReader", "OrdRing", "RatFalsifier", "RealFalsifier", "RealLoops"],
        )
        for path in files:
            for pattern in forbidden:
                self.assertIsNone(re.search(pattern, without_comments(path.read_text(encoding="utf-8")), re.M), (path.name, pattern))

    def test_bool_has_no_universe_parameters(self) -> None:
        """Lean's kernel would be unsound with a `Bool.true.{u}` (lean4#17202)."""
        decls = read_closure(export_theory()).decls
        for name in ("Bool", "Bool.false", "Bool.true", "Nat", "Nat.zero", "Nat.succ", "Nat.add", "Nat.mul", "Nat.pow", "Nat.ble", "Nat.beq"):
            self.assertEqual(decls[name].lparams, (), name)


class StandIn(LeanRunner):
    """Lean's answers without Lean: everything is fine unless a test says otherwise."""

    def __init__(self, real: bool = True, code: int = 0, assumed: str = STANDARD, **changes):
        self.libraries, self.code, self.assumed, self.changes, self.files = [Path("Mathlib")] if real else [], code, assumed, changes, []

    def run(self, *args: str, env=None) -> tuple:
        if env:
            return self.code, f"253 records added, 61 already known to Lean\n'RealLoops.{Path(env['LIFTED_FILE']).stem}' depends on axioms: {self.assumed}\n"
        lines = []
        for path, theorem in zip(args[2::2], args[3::2]):
            self.files.append(Path(path).read_text(encoding="utf-8"))
            answer = {
                "accepted": True, "axioms": [], "bool_universe_parameters": 0, "constants": 389, "kernel_ms": 1500, "lean": LEAN_VERSION,
                "lean_commit": "8ace68f", "statement": f"Lifted.Claim {theorem.removesuffix('.safe')}.system", "theorem": theorem, "theorems": 14,
            }
            lines.append(json.dumps({**answer, **(self.changes if theorem.startswith("Lifted") else {})}))
        return self.code, "\n".join(lines) + "\n"


class TestDriver(Files):
    @classmethod
    def setUpClass(cls) -> None:
        cls.system, cls.text = SYSTEM, export_certificate(SYSTEM, certificate())

    def check(self, runner: LeanRunner, text: str | None = None) -> dict:
        return check_file(runner, self.file(text or self.text), "toy", self.system)

    def test_accepted_file(self) -> None:
        runner = StandIn()
        receipt = self.check(runner)
        self.assertEqual((receipt["axioms"], receipt["kernel_authority"], receipt[PIN]), ([], 0, statement_pin(self.system, "toy")))
        self.assertEqual(receipt["real_numbers"], {"theorem": "RealLoops.toy", "axioms": ["Classical.choice", "Quot.sound", "propext"]})
        # Lean saw the equations of the arithmetic first, then this very file
        self.assertEqual(runner.files, [prepare_primitive_audit(self.text).audit_text, self.text])
        self.assertIsNone(self.check(StandIn(real=False))["real_numbers"])

    def answers(self, runner: LeanRunner) -> list:
        return runner.check([(self.file("audit"), "_forge_audit.Nat.ble.law3"), (self.file("proof"), theorem_name("toy"))])

    def test_lean_does_not_accept(self) -> None:
        self.assertEqual(len(self.answers(StandIn())), 2)
        with self.assertRaisesRegex(LeanCheckError, "REJECTED Lifted.Loops.toy.safe: type mismatch"):
            self.answers(StandIn(accepted=False, reason="type mismatch"))
        with self.assertRaisesRegex(LeanCheckError, "stopped with code 1"):
            self.answers(StandIn(code=1))

    def test_unexpected_answers(self) -> None:
        for changes in ({"axioms": ["propext"]}, {"bool_universe_parameters": 1}, {"lean": "4.36.0"}):
            with self.subTest(changes), self.assertRaisesRegex(LeanCheckError, "unexpected answer"):
                self.answers(StandIn(**changes))
        with self.assertRaisesRegex(LeanCheckError, "of 2 files"):
            self.answers(StandIn(theorem="Lifted.Loops.other.safe"))
        silent = StandIn()
        silent.run = lambda *args, env=None: (0, "uncaught exception: out of memory")
        with self.assertRaisesRegex(LeanCheckError, "out of memory"):
            self.answers(silent)

    def test_lean_must_read_the_same_statement(self) -> None:
        with self.assertRaisesRegex(LeanCheckError, "another statement: True"):
            self.check(StandIn(statement="True"))

    def test_a_file_with_another_claim_never_gets_to_lean(self) -> None:
        el = Elaborator()
        el.load(LOGIC + "theorem Lifted.Loops.toy.safe : Bool.true = Bool.true := rfl")
        runner = StandIn()
        with self.assertRaises(ClaimMismatch):
            self.check(runner, export_closure(el.env, [theorem_name("toy")]))
        self.assertEqual(runner.files, [])

    def test_redefined_primitives_are_refused(self) -> None:
        runner, audit = StandIn(), prepare_primitive_audit(self.text)
        audit.violations.append("Nat has the constructors []")
        with mock.patch("forge.lean_check.prepare_primitive_audit", return_value=audit):
            with self.assertRaisesRegex(LeanCheckError, "kernel primitives REJECTED toy"):
                self.check(runner)
        self.assertEqual(runner.files, [])

    def test_strings_are_refused(self) -> None:
        """Their check is a text of its own, and nobody would have run it."""
        runner, audit = StandIn(), prepare_primitive_audit(self.text)
        self.assertEqual(audit.string_text, "")
        audit.string_text = "the expansion of string literals"
        with mock.patch("forge.lean_check.prepare_primitive_audit", return_value=audit):
            with self.assertRaisesRegex(LeanCheckError, "string literals are not accepted"):
                self.check(runner)
        self.assertEqual(runner.files, [])

    def test_only_the_axioms_of_lean_itself(self) -> None:
        for axioms in ("[propext, sorryAx]", "[propext, Classical.choice, Quot.sound, RealLoops.trust_me]"):
            with self.subTest(axioms), self.assertRaisesRegex(LeanCheckError, "sorryAx|trust_me"):
                StandIn(assumed=axioms).real_theorem_axioms(Path("toy.ndjson"))
        with self.assertRaisesRegex(LeanCheckError, "no theorem about the real numbers"):
            StandIn(assumed="unknown").real_theorem_axioms(Path("toy.ndjson"))

    def test_only_the_pinned_version(self) -> None:
        for version, found in ((f"Lean (version {LEAN_VERSION}, x86_64)", True), ("Lean (version 4.36.0, x86_64)", False), ("", False)):
            with self.subTest(version), mock.patch("forge.lean_check.subprocess.run", return_value=mock.Mock(stdout=version)):
                if found:
                    self.assertEqual(locate_lean(Path("lean")), Path("lean"))
                else:
                    with self.assertRaisesRegex(LeanCheckError, "no Lean"):
                        locate_lean(Path("lean"))

    def test_mathlib_has_to_be_built_and_of_the_same_version(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            built = Path(td) / ".lake" / "build" / "lib" / "lean"
            with self.assertRaisesRegex(LeanCheckError, "not built"):
                mathlib_folders(Path(td))
            (built / "Mathlib" / "Basic" / "Real").mkdir(parents=True)
            (built / "Mathlib" / "Basic" / "Real" / "Basic.olean").touch()
            (Path(td) / "lean-toolchain").write_text("leanprover/lean4:v4.36.0\n", encoding="utf-8")
            with self.assertRaisesRegex(LeanCheckError, "belongs to"):
                mathlib_folders(Path(td))
            (Path(td) / "lean-toolchain").write_text(f"leanprover/lean4:v{LEAN_VERSION}\n", encoding="utf-8")
            self.assertEqual(mathlib_folders(Path(td)), [built])


class TestCommandLine(unittest.TestCase):
    """The command with two toy loops and a stand-in for Lean."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.texts = {loop: export_certificate(SYSTEM, certificate(), loop) for loop in ("first", "second")}
        cls.pins = {loop: statement_pin(SYSTEM, loop) for loop in cls.texts}

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        for loop, text in self.texts.items():
            (self.dir / f"{loop}.ndjson").write_text(text, encoding="utf-8", newline="\n")
        for patch in (
            mock.patch.dict(CERTIFIED_LOOPS, {loop: lambda: SYSTEM for loop in self.pins}, clear=True),
            mock.patch.dict(PUBLISHED, self.pins, clear=True),
            mock.patch("forge.lean_check.ProcessPoolExecutor", ThreadPoolExecutor),
            mock.patch("forge.lean_check.locate_lean"),
            mock.patch("forge.lean_check.LeanRunner", lambda lean, build, mathlib: StandIn(real=mathlib is not None)),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def run_command(self, *args: str) -> tuple:
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            code = main(["--dir", str(self.dir), *args])
        return code, [line for line in out.getvalue().splitlines() if line.split()[0] in self.pins], err.getvalue()

    def test_one_line_per_loop(self) -> None:
        code, rows, errors = self.run_command("--mathlib", ".")
        self.assertEqual((code, errors, len(rows)), (0, "", 2))
        self.assertRegex(rows[0], rf"^first +accepted \(1\.5 s\) +{self.pins['first'][:16]} +yes +proved \(Classical")
        details = json.loads((self.dir / "second.lean_check.json").read_text(encoding="utf-8"))
        self.assertEqual((details["loop"], details[PIN]), ("second", self.pins["second"]))
        self.assertRegex(self.run_command()[1][0], "not checked$")

    def test_a_rejected_loop_does_not_hide_the_others(self) -> None:
        self.run_command()
        (self.dir / "first.ndjson").write_text("not json\n", encoding="utf-8")
        code, rows, errors = self.run_command()
        self.assertEqual((code, [row.split()[0] for row in rows]), (1, ["second"]))
        self.assertRegex(errors, r"^first +REJECTED ")
        self.assertEqual([p.name for p in self.dir.glob("*.json")], ["second.lean_check.json"])  # none from the first run

    def test_another_claim_than_the_published_one(self) -> None:
        with mock.patch.dict(PUBLISHED, {"second": self.pins["first"]}):
            code, rows, _ = self.run_command()
        self.assertEqual((code, [row.split()[5] for row in rows]), (1, ["yes", "NO"]))


@needs_lean
class TestWithLean(Files):
    @classmethod
    def setUpClass(cls) -> None:
        build = tempfile.TemporaryDirectory()
        cls.addClassCleanup(build.cleanup)
        cls.addClassCleanup(os.chdir, os.getcwd())
        os.chdir(build.name)  # it must not matter where the command is started
        cls.runner = LeanRunner(LEAN, Path(build.name))
        cls.system, cls.cert = SYSTEM, certificate()
        cls.text = export_certificate(cls.system, cls.cert)

    def refused(self, text: str, why: str, theorem: str = theorem_name("toy")) -> None:
        with self.assertRaisesRegex(LeanCheckError, why):
            self.runner.check([(self.file(text), theorem)])

    def changed(self, name: str, change) -> str:
        """The good file after ``change(record)`` for the inductive type ``name``."""
        records = [json.loads(line) for line in self.text.splitlines()]
        me = next(r["in"] for r in records if r.get("str") == {"pre": 0, "str": name})
        change(next(r["inductive"] for r in records if "inductive" in r and r["inductive"]["types"][0]["name"] == me))
        return "".join(json.dumps(r) + "\n" for r in records)

    def test_accepts_the_certificate(self) -> None:
        receipt = check_file(self.runner, self.file(self.text), "toy", self.system)
        self.assertEqual((receipt["axioms"], receipt["bool_universe_parameters"], receipt["arithmetic_equations"]), ([], 0, 14))

    def test_rejects_wrong_certificates(self) -> None:
        term, *others = self.cert.main.terms
        wrong_number = replace(self.cert, main=replace(self.cert.main, terms=((term[0], term[1] + 1, *term[2:]), *others)))
        for cert in (wrong_number, replace(self.cert, steps=()), replace(self.cert, safe=())):
            self.refused(export_certificate(self.system, cert), "the kernel rejects Lifted.Loops.toy.safe")

    def test_the_kernel_derives_recursors_itself(self) -> None:
        def swap(record: dict) -> None:
            first, second = record["recs"][0]["rules"]
            first["rhs"], second["rhs"] = second["rhs"], first["rhs"]

        self.refused(self.changed("Bool", swap), "the kernel derives another Bool.rec than the file")

    def test_bool_with_a_universe_parameter(self) -> None:
        def add_level(record: dict) -> None:
            for x in record["types"] + record["ctors"]:
                x["levelParams"] = [1]

        self.refused(self.changed("Bool", add_level), "Bool has universe parameters")

    def test_a_statement_without_proof(self) -> None:
        self.refused(export_claim(self.system), "declarations of kind axiom are not accepted")

    def test_the_reader_knows_no_strings(self) -> None:
        self.refused(with_literal(self.text), "terms of kind strVal are not accepted")

    def test_the_audit_notices_a_redefined_addition(self) -> None:
        """Lean's kernel adds natively as well, so it needs the audit just as nanoda_lib does."""
        el = Elaborator()
        el.load(LOGIC + NAT + "def Nat.add (n m : Nat) : Nat := Nat.zero")
        nat, two = const("Nat"), lit(2)
        equal = app(const("Eq", [L1]), nat, app(const("Nat.add"), lit(1), lit(1)), two)
        el.env.add(Decl("thm", "lie", (), equal, app(const("Eq.refl", [L1]), nat, two)))
        text = export_closure(el.env, ["lie"])
        self.assertTrue(self.runner.check([(self.file(text), "lie")])[0]["accepted"])
        audit = prepare_primitive_audit(text)
        self.refused(audit.audit_text, "the kernel rejects _forge_audit.Nat.add", audit.audit_targets[-1])

    def test_lean_goes_by_names_even_without_nat(self) -> None:
        """Here ``Nat.zero`` is false and every sum is true, but Lean's kernel knows that 0 + 0 is 0."""
        el, zero = Elaborator(), const("Nat.zero")
        el.load("""
        inductive Nat.zero : Prop
        def Nat.add (n m : Prop) : Prop := ∀ (p : Prop), p → p
        theorem use (n m : Prop) (P : Prop → Prop) (h : P (Nat.add n m)) : P (∀ (p : Prop), p → p) := h""")
        false_step = app(const("use"), zero, zero, lam("r", PROP, pi("h", bvar(0), zero)), lam("h", zero, bvar(0)))
        el.env.add(Decl("thm", "lie", (), zero, app(false_step, lam("p", PROP, lam("h", bvar(0), bvar(0))))))
        text = export_closure(el.env, ["lie"])
        self.assertTrue(self.runner.check([(self.file(text), "lie")])[0]["accepted"])
        self.assertIn("Nat.add is declared but Nat is not", prepare_primitive_audit(text).violations)


@needs_mathlib
class TestRealNumbers(Files):
    @classmethod
    def setUpClass(cls) -> None:
        build = tempfile.TemporaryDirectory()
        cls.addClassCleanup(build.cleanup)
        cls.runner = LeanRunner(LEAN, Path(build.name), Path(MATHLIB))

    def test_the_claim_over_the_real_numbers(self) -> None:
        path = self.file(export_certificate(SYSTEM, certificate()))
        self.assertEqual(self.runner.real_theorem_axioms(path), ["Classical.choice", "Quot.sound", "propext"])

    def test_files_that_do_not_fit(self) -> None:
        """Another meaning under a name of the theory, and a name that belongs to someone else."""
        for source, why in (
            ("namespace Lifted\nstructure CSemi : Type 1 where\n  car : Type\nend Lifted", "Lifted.CSemi differs|Lifted.CSemi.mk differs"),
            ("def RealLoops.trust : Bool := Bool.true", "RealLoops.trust is not a name of the theory"),
        ):
            el = Elaborator()
            el.load(LOGIC + source)
            with self.assertRaisesRegex(LeanCheckError, why):
                self.runner.real_theorem_axioms(self.file(export_closure(el.env, list(el.env.order)[-1:])))


if __name__ == "__main__":
    unittest.main()
