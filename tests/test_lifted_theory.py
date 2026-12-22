"""The general theorem, the claims about the registered loops, and what both of them mean."""
from __future__ import annotations

import gzip
import io
import json
import random
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path
from unittest import mock

from control.lifted_certificate import explain_check, lyapunov, next_state, run_circuit
from control.lifted_search import find_certificate
from control.lifted_systems import CERTIFIED_LOOPS
from forge.cic0.core import show
from forge.cic0.elab import Elaborator
from forge.cic0.export import export_closure
from forge.cic0.importer import read_closure, rejected_declarations
from forge.lifted_theory import (
    PIN, PUBLISHED, THEOREM, ClaimMismatch, check_loop_file, compare_with_claim, compiled_theory, export_certificate,
    export_claim, export_theory, main, statement_pin, theorem_name,
)
from forge.nanoda_fastpath import NanodaFastPathError, resolve_default_kernel_wasm, run_nanoda_kernel
from guards.ndjson_pin import audit_closure
from tests.cic_semantics import Interpreter, failing_laws, rational_numbers, truth
from tests.test_kernel_primitives import LOGIC
from tests.test_lifted_certificate import toy

needs_kernel = unittest.skipUnless(resolve_default_kernel_wasm(), "kernel.wasm is not available")

# Fingerprint of the general theorem with every definition it uses; those of the loops are in PUBLISHED
THEORY_PIN = "8cfabe4f409bdf7800ddef4e2290627a290a5e7e443d3bb27bdd1bbbe365f083"


class TestTheorem(unittest.TestCase):
    def test_axiom_free_and_accepted_by_the_python_checker(self) -> None:
        text = export_theory()
        report = audit_closure(text.splitlines(), THEOREM, tier="zero_axiom")
        self.assertTrue(report["policy_ok"], report["policy_violations"])
        self.assertEqual(report["axioms_used"], [])
        self.assertEqual(report[PIN], THEORY_PIN)
        theorems = [d.name for d in read_closure(text).decls.values() if d.kind == "thm"]
        self.assertGreater(len(theorems), 100)
        self.assertEqual(rejected_declarations(text, theorems), [])

    @needs_kernel
    def test_accepted_by_the_kernel(self) -> None:
        self.assertEqual(run_nanoda_kernel(export_theory(), THEOREM)["report"]["axioms"], [])


class TestMeaning(unittest.TestCase):
    """Evaluate the definitions of the exported statement on rational numbers."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.theory = Interpreter(compiled_theory().env)

    def test_rational_numbers_satisfy_the_assumed_laws(self) -> None:
        """If a law were mistyped, no ring might satisfy all of them and every claim would be empty."""
        rng = random.Random(0)
        draw = lambda name: [rng.randrange(6)] if name == "n" else [F(rng.randrange(-6, 7), 2)]
        def violated(**changes) -> set:
            ring = rational_numbers(**changes)
            return {
                law for _ in range(300)
                for law in failing_laws(self.theory, "Lifted.CSemi", ring[1], draw) + failing_laws(self.theory, "Lifted.OrdRing", ring, draw)
            }

        self.assertEqual(violated(), set())
        # ... and the check notices rings that are none
        self.assertEqual(violated(relu=lambda a: a), {"relu_nonneg"})
        self.assertEqual(violated(relu=abs), {"relu_or"})
        self.assertEqual(violated(half=F(1, 3)), {"half_add"})
        self.assertIn("mul_nonneg", violated(mul=lambda a: lambda b: -a * b))

    def simulate(self, system, loop, state, noise, steps):
        """Trajectory according to the theorem's own definitions, compared with the exact simulator."""
        it = Interpreter(read_closure(export_claim(system, loop)))
        ring, value = rational_numbers(), it.constant(f"Lifted.Loops.{loop}.system")
        start = lambda i: state[i] if i < system.n else F(0)
        disturbance = lambda k: lambda r: noise[k].get(r - system.n - 1, F(0))
        self.assertTrue(truth(it.constant("Lifted.adm")(ring)(it.constant("Lifted.scale")(value)(ring))(value[3])(system.n + 1)(disturbance(0)), None))
        now = list(state)
        for k in range(steps):
            s = it.constant("Lifted.traj")(value)(ring)(start)(disturbance)(k)
            self.assertEqual([s(i) for i in range(system.n)], now)
            self.assertEqual(it.constant("Lifted.energy")(value)(ring)(s), lyapunov(system, now))
            z = run_circuit(system, now, noise[k])
            env = it.constant("Lifted.env")(value)(ring)(s)(disturbance(k))
            self.assertEqual([env(i) for i in range(system.dim)], z)
            now = next_state(system, z)

    def test_definitions_reproduce_the_simulated_loops(self) -> None:
        rng = random.Random(1)
        for loop in ("quadrotor3d12d_robust", "plaquette4q8d", "quadrotor6d"):
            system = CERTIFIED_LOOPS[loop]()
            noise = [
                {i: F(rng.randrange(op.lo, op.hi + 1), 2**system.e) for i, op in enumerate(system.ops) if op.kind == "inp"}
                for _ in range(3)
            ]
            self.simulate(system, loop, [F(rng.randrange(-60, 61), 1024) for _ in range(system.n)], noise, 3)

    def test_the_claim_itself_is_true_of_good_loops_and_false_of_bad_ones(self) -> None:
        def claim(system) -> bool:
            it = Interpreter(read_closure(export_claim(system, "toy")))
            samples = {
                "R": [rational_numbers()],
                "s": [lambda i, v=v: F(v, 4) if i == 0 else F(0) for v in (-5, -4, 1, 4)],  # -5/4 is outside the region
                "W": [lambda k, w=w: lambda r: w for w in (F(1, 32), F(1, 8), F(-1, 8))],
                "k": range(4),
                "i": range(3),
            }
            return truth(it.constant("Lifted.Claim")(it.constant("Lifted.Loops.toy.system")), samples.__getitem__)

        self.assertTrue(claim(toy()))
        self.assertTrue(claim(toy(eps=64, error=F(1, 8))))
        self.assertFalse(claim(toy(growth=F(9))))  # leaves the region
        self.assertFalse(claim(toy(rate=(3, 3))))  # decays more slowly than claimed
        self.assertFalse(claim(toy(error=F(1, 8))))  # a disturbed loop does not reach the origin
        good = toy()
        self.assertFalse(claim(replace(good, safe=(((good.one, 1), (good.register(0), -2)),))))  # a safety row that fails


class TestClaims(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.system = toy(eps=64, error=F(1, 8), idle=True)  # needs everything a certificate can consist of
        cls.cert = find_certificate(cls.system)
        cls.text = export_certificate(cls.system, cls.cert)

    def file(self, text: str) -> Path:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "loop.ndjson"
        path.write_text(text, encoding="utf-8")
        return path

    def test_certificate_states_the_claim(self) -> None:
        report = compare_with_claim(self.text, self.system, "toy")
        self.assertEqual(report["axioms_used"], [])
        self.assertEqual(report[PIN], statement_pin(self.system, "toy"))

    def test_published_fingerprints(self) -> None:
        receipt = Path(__file__).resolve().parent.parent / "docs" / "research" / "lifted_closed_loop_theorems_receipt.md"
        published = receipt.read_text(encoding="utf-8")
        self.assertIn(THEORY_PIN, published)
        self.assertEqual({loop: statement_pin(system(), loop) for loop, system in CERTIFIED_LOOPS.items()}, PUBLISHED)
        for loop, pin in PUBLISHED.items():
            self.assertRegex(published, rf"`{loop}`.*`{pin}`")

    def test_a_hollow_file_is_not_a_certificate(self) -> None:
        """Right theorem name, zero axioms, accepted by any kernel, and it says nothing about the loop."""
        el = Elaborator()
        el.load(LOGIC + "theorem Lifted.Loops.toy.safe : Bool.true = Bool.true := rfl")
        hollow = export_closure(el.env, [theorem_name("toy")])
        self.assertTrue(audit_closure(hollow.splitlines(), theorem_name("toy"), tier="zero_axiom")["policy_ok"])
        self.assertEqual(rejected_declarations(hollow, [theorem_name("toy")]), [])
        with self.assertRaisesRegex(ClaimMismatch, "statement_mismatch"):
            compare_with_claim(hollow, self.system, "toy")
        with self.assertRaises(ClaimMismatch):
            check_loop_file(self.file(hollow), "toy", self.system)

    def test_a_certificate_for_another_loop_is_not_accepted(self) -> None:
        neuron = self.system.ops[0]
        i, w = neuron.a[0]
        other = replace(self.system, ops=(replace(neuron, a=((i, w + 1),)),) + self.system.ops[1:])
        with self.assertRaisesRegex(ClaimMismatch, "type_cone_mismatch.*Lifted.Loops.toy.system"):
            compare_with_claim(self.text, other, "toy")

    def test_a_statement_without_proof_is_not_accepted(self) -> None:
        with self.assertRaises(ClaimMismatch):
            compare_with_claim(export_claim(self.system), self.system, "toy")
        with self.assertRaises(ClaimMismatch):
            compare_with_claim("not json", self.system, "toy")

    def test_the_kernel_receipt_must_be_about_the_compared_statement(self) -> None:
        path, pin = self.file(self.text), statement_pin(self.system, "toy")
        with mock.patch("forge.lifted_theory.verify_cic0_closure_with_nanoda") as kernel:
            kernel.return_value = {PIN: pin}
            self.assertEqual(check_loop_file(path, "toy", self.system), {PIN: pin})
            kernel.return_value = {PIN: "0" * 64}
            with self.assertRaisesRegex(ClaimMismatch, "changed while it was being checked"):
                check_loop_file(path, "toy", self.system)

    def test_compressed_files(self) -> None:
        path = self.file("").with_suffix(".ndjson.gz")
        path.write_bytes(gzip.compress(self.text.encode("utf-8")))
        with mock.patch("forge.lifted_theory.verify_cic0_closure_with_nanoda", return_value={PIN: statement_pin(self.system, "toy")}):
            check_loop_file(path, "toy", self.system)
        path.write_bytes(self.text.encode("utf-8"))
        with self.assertRaisesRegex(NanodaFastPathError, "not a gzip file"):
            check_loop_file(path, "toy", self.system)

    def test_command_line_rejects(self) -> None:
        with redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["--loop", "quadrotor3d12d", "--check", str(self.file(self.text))]), 1)
        self.assertRegex(err.getvalue(), r"^quadrotor3d12d +REJECTED ")
        self.assertNotIn("accepted (", out.getvalue())

    def wrong_certificates(self) -> dict:
        term, *others = self.cert.main.terms
        return {
            "no bounds": replace(self.cert, steps=()),
            "no safety proofs": replace(self.cert, safe=()),
            "a wrong number": replace(self.cert, main=replace(self.cert.main, terms=((term[0], term[1] + 1, *term[2:]), *others))),
        }

    def test_the_exported_certificate_passes_the_formal_checker(self) -> None:
        """The proof consists of the computation `check system certificate = true`. Here it is without a kernel."""
        def checked(cert) -> tuple:
            env = read_closure(export_certificate(self.system, cert))
            self.assertEqual(
                show(env.decls[theorem_name("toy")].value),
                "Lifted.safe_of_check Lifted.Loops.toy.system Lifted.Loops.toy.certificate (Eq.refl Bool Bool.true)",
            )
            check, system, certificate = map(
                Interpreter(env).constant, ("Lifted.check", "Lifted.Loops.toy.system", "Lifted.Loops.toy.certificate")
            )
            return check(system)(certificate)

        self.assertEqual((checked(self.cert), explain_check(self.system, self.cert)), (("Bool.true",), []))
        for what, cert in self.wrong_certificates().items():
            with self.subTest(what):
                self.assertEqual(checked(cert), ("Bool.false",))

    @needs_kernel
    def test_kernel_accepts_the_certificate(self) -> None:
        receipt = check_loop_file(self.file(self.text), "toy", self.system)
        self.assertEqual((receipt["axioms"], receipt["decl"]), ([], theorem_name("toy")))

    @needs_kernel
    def test_kernel_rejects_a_wrong_certificate_for_the_right_claim(self) -> None:
        for what, cert in self.wrong_certificates().items():
            with self.subTest(what):
                wrong = export_certificate(self.system, cert)
                compare_with_claim(wrong, self.system, "toy")  # the statement is fine, so only the kernel can tell
                with self.assertRaises(NanodaFastPathError):
                    check_loop_file(self.file(wrong), "toy", self.system)


class TestCommandLine(unittest.TestCase):
    """The command with two toy loops instead of the registered ones and a stand-in for the kernel."""

    def setUp(self) -> None:
        system = toy()
        self.pins = {loop: statement_pin(system, loop) for loop in ("first", "second")}
        self.rejected = {}  # loop -> what the kernel has to say
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name) / "new"

        def kernel(path: Path, decl: str, kernel_wasm_path=None) -> dict:
            if path.stem in self.rejected:
                raise NanodaFastPathError(self.rejected[path.stem])
            return {PIN: self.pins[path.stem], "axioms": [], "decl": decl, "wasm_elapsed_ms": 1234.5}

        for patch in (
            mock.patch.dict(CERTIFIED_LOOPS, {loop: lambda: system for loop in self.pins}, clear=True),
            mock.patch.dict(PUBLISHED, self.pins, clear=True),
            mock.patch("forge.lifted_theory.ProcessPoolExecutor", ThreadPoolExecutor),
            mock.patch("forge.lifted_theory.locate_kernel"),
            mock.patch("forge.lifted_theory.verify_cic0_closure_with_nanoda", side_effect=kernel),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def run_command(self, *args: str) -> tuple:
        """Exit code, the output line of each loop, and the error output."""
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            code = main(["--out-dir", str(self.out), *args])
        rows = [line.split() for line in out.getvalue().splitlines()]
        return code, [row for row in rows if row[0] in self.pins], err.getvalue()

    def row(self, loop: str, published: str = "yes") -> list:
        return [loop, "accepted", "(1.2", "s)", self.pins[loop][:16], published]

    def test_one_line_per_loop(self) -> None:
        self.assertEqual(self.run_command(), (0, [self.row("first"), self.row("second")], ""))
        details = json.loads((self.out / "second.receipt.json").read_text(encoding="utf-8"))
        self.assertEqual((details["loop"], details["file"], details[PIN]), ("second", "second.ndjson", self.pins["second"]))
        # checking a file prints the same line and writes nothing
        before = sorted(self.out.iterdir())
        given = ("--loop", "first", "--check", str(self.out / "first.ndjson"))
        self.assertEqual(self.run_command(*given), (0, [self.row("first")], ""))
        self.assertEqual(sorted(self.out.iterdir()), before)

    def test_a_rejected_loop_does_not_hide_the_others(self) -> None:
        self.run_command()
        self.rejected["first"] = "wrong\nsecond\x1b[1A accepted"
        code, rows, errors = self.run_command()
        self.assertEqual((code, rows), (1, [self.row("second")]))
        self.assertEqual(errors, f"{'first':<24}REJECTED  wrong second [1A accepted\n")  # one line, whatever the message says
        self.assertEqual([p.name for p in sorted(self.out.glob("*.json"))], ["second.receipt.json"])  # no details from the first run

    def test_another_claim_than_the_published_one(self) -> None:
        for published in ({"first": self.pins["first"], "second": self.pins["first"]}, {"first": self.pins["first"]}):
            with self.subTest(published), mock.patch.dict(PUBLISHED, published, clear=True):
                code, rows, errors = self.run_command()
                self.assertEqual((code, rows), (1, [self.row("first"), self.row("second", "NO")]))
                self.assertIn("differs from the published one", errors)

    def test_a_missing_kernel_is_noticed_before_the_search(self) -> None:
        with mock.patch("forge.lifted_theory.locate_kernel", side_effect=NanodaFastPathError("no kernel here")):
            with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as stopped:
                main(["--out-dir", str(self.out)])
        self.assertEqual(stopped.exception.code, 2)
        self.assertIn("no kernel here", err.getvalue())
        self.assertFalse(self.out.exists())


class TestTwelveDimensions(unittest.TestCase):
    """The whole pipeline on the largest loop (about ten seconds)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.loop = "quadrotor3d12d"
        cls.system = CERTIFIED_LOOPS[cls.loop]()
        cls.cert = find_certificate(cls.system)
        cls.text = export_certificate(cls.system, cls.cert)

    def test_search_finds_a_certificate_for_the_claim(self) -> None:
        self.assertEqual(explain_check(self.system, self.cert), [])
        self.assertEqual(compare_with_claim(self.text, self.system, self.loop)["axioms_used"], [])

    @needs_kernel
    def test_kernel_accepts_it(self) -> None:
        self.assertEqual(run_nanoda_kernel(self.text, theorem_name(self.loop))["report"]["axioms"], [])


if __name__ == "__main__":
    unittest.main()
