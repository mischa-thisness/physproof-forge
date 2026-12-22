"""Tests for `guards.kernel_primitives`: closures cannot redefine what a kernel computes natively.

The audit closures are judged by the Python checker in `forge/cic0`, which never computes natively,
so these tests need no `kernel.wasm`. Where the wasm kernel is present it has to agree.
"""
from __future__ import annotations

import json
import unittest

from forge.cic0.core import L1, CicError, Decl, app, const, lit
from forge.cic0.elab import Elaborator
from forge.cic0.export import export_closure
from forge.cic0.importer import rejected_declarations
from forge.nanoda_fastpath import NanodaFastPathError, resolve_default_kernel_wasm, run_nanoda_kernel
from guards.kernel_primitives import LAWS, UNVERIFIED, prepare_primitive_audit

LOGIC = """
inductive Eq.{u} {α : Sort u} (a : α) : α → Prop | refl : Eq a a
inductive Bool : Type | false : Bool | true : Bool
"""
NAT = "inductive Nat : Type | zero : Nat | succ (n : Nat) : Nat\n"
# One case per equation in LAWS: what belongs there, and something else that could stand there.
RECURSION = "def {} (n m : Nat) : Nat := induction m with | zero => {} | succ k ih => {}"
COMPARISON = """def {} (n : Nat) : Nat → Bool := induction n with
      | zero => fun m => (induction m with | zero => {} | succ j x => {})
      | succ k ih => fun m => (induction m with | zero => {} | succ j x => {})"""
CASES = {
    "Nat.add": (RECURSION, ("n", "Nat.succ ih"), ("Nat.succ n", "ih")),
    "Nat.sub": (RECURSION, ("n", "Nat.pred ih"), ("Nat.zero", "ih")),
    "Nat.mul": (RECURSION, ("Nat.zero", "Nat.add ih n"), ("n", "ih")),
    "Nat.pow": (RECURSION, ("Nat.succ Nat.zero", "Nat.mul ih n"), ("n", "ih")),
    "Nat.beq": (COMPARISON, ("Bool.true", "Bool.false", "Bool.false", "ih j"), ("Bool.false", "Bool.true", "Bool.true", "Bool.true")),
    "Nat.ble": (COMPARISON, ("Bool.true", "Bool.true", "Bool.false", "ih j"), ("Bool.false", "Bool.false", "Bool.true", "Bool.true")),
}


def definition(function: str, wrong_case: int | None = None) -> str:
    """The honest definition, or one that is wrong in a single case."""
    frame, right, wrong = CASES[function]
    return frame.format(function, *(wrong[k] if k == wrong_case else right[k] for k in range(len(right))))


PRED = "def Nat.pred (n : Nat) : Nat := induction n with | zero => Nat.zero | succ k ih => k"
HONEST = {"Nat.pred": PRED, **{function: definition(function) for function in CASES}}
# Structural recursion the way Lean compiles it: every value below m is collected in nested pairs.
LEAN_STYLE = """
structure PProd (α β : Type) : Type where
  fst : α
  snd : β
inductive PUnit : Type | unit : PUnit
def Nat.below (C : Nat → Type) (t : Nat) : Type := induction t with | zero => PUnit | succ n ih => PProd (C n) ih
def Nat.pairs (C : Nat → Type) (F : ∀ (t : Nat), Nat.below C t → C t) (t : Nat) : PProd (C t) (Nat.below C t) :=
  induction t with
  | zero => PProd.mk (F Nat.zero PUnit.unit) PUnit.unit
  | succ n ih => PProd.mk (F (Nat.succ n) ih) ih
def Nat.brecOn (C : Nat → Type) (t : Nat) (F : ∀ (t : Nat), Nat.below C t → C t) : C t := PProd.fst (Nat.pairs C F t)
"""
# function: result, what it recurses on, the case zero, the case succ k, where `ih a` calls the function with k
LEAN_STYLE_FUNCTIONS = {
    "add": ("Nat", "m", "a", "Nat.succ (ih a)"),
    "sub": ("Nat", "m", "a", "Nat.pred (ih a)"),
    "mul": ("Nat", "m", "Nat.zero", "Nat.add (ih a) a"),
    "pow": ("Nat", "m", "1", "Nat.mul (ih a) a"),
    "beq": ("Bool", "n", "(induction a with | zero => Bool.true | succ j x => Bool.false)",
            "(induction a with | zero => Bool.false | succ j x => ih j)"),
    "ble": ("Bool", "n", "(induction a with | zero => Bool.true | succ j x => Bool.true)",
            "(induction a with | zero => Bool.false | succ j x => ih j)"),
}
LEAN_STYLE += HONEST["Nat.pred"] + "".join(f"""
def Nat.{name}Step (t : Nat) : Nat.below (fun x => Nat → {result}) t → Nat → {result} :=
  induction t with
  | zero => fun f a => {zero}
  | succ k x => fun f a => have ih : Nat → {result} := PProd.fst f; {succ}
def Nat.{name} (n m : Nat) : {result} :=
  have go : Nat → {result} := Nat.brecOn (fun x => Nat → {result}) {on} Nat.{name}Step; go {"n" if on == "m" else "m"}
""" for name, (result, on, zero, succ) in LEAN_STYLE_FUNCTIONS.items())


def closure(*parts: str, extra: tuple[Decl, ...] = ()) -> str:
    """Compile a prelude and export all of it. ``extra`` declarations are added unchecked."""
    el = Elaborator()
    for part in parts:
        el.load(part)
    for d in extra:
        el.env.add(d)
    return export_closure(el.env, el.env.order)


def refuted(text: str) -> list[str]:
    """Law theorems of the audit closure that do not hold. The wasm kernel must agree if present."""
    audit = prepare_primitive_audit(text)
    if audit.violations:
        raise AssertionError(audit.violations)
    bad = rejected_declarations(audit.audit_text, audit.audit_targets)
    if resolve_default_kernel_wasm() is not None and audit.audit_text:
        try:
            run_nanoda_kernel(audit.audit_text, audit.audit_targets[-1])
            accepted = True
        except NanodaFastPathError:
            accepted = False
        if accepted != (not bad):
            raise AssertionError(f"kernel.wasm {accepted=} but the Python checker rejects {bad}")
    return bad


def names(text: str) -> set[str]:
    out = [""]
    for rec in map(json.loads, text.splitlines()):
        if "in" in rec:
            out.append(f"{out[rec['str']['pre']]}.{rec['str']['str']}".lstrip("."))
    return set(out)


class TestKernelPrimitives(unittest.TestCase):
    def test_honest_preludes_pass(self) -> None:
        for name, text in (("theory", closure(LOGIC, NAT, *HONEST.values())), ("lean", closure(LOGIC, NAT, LEAN_STYLE)), ("logic", closure(LOGIC))):
            with self.subTest(name):
                self.assertEqual(refuted(text), [])
                self.assertEqual(prepare_primitive_audit(text).kernel_text, text)

    def test_every_equation_is_asked(self) -> None:
        for definitions in (HONEST.values(), [LEAN_STYLE]):
            audit = prepare_primitive_audit(closure(LOGIC, NAT, *definitions))
            self.assertEqual(audit.law_checked, list(LAWS))
            self.assertEqual(len(audit.audit_targets), sum(len(laws) for laws in LAWS.values()))
        self.assertEqual(prepare_primitive_audit(closure(LOGIC)).audit_text, "")

    def test_redefined_arithmetic_is_refuted(self) -> None:
        """Each equation is needed: whoever breaks a single one is caught by exactly that one."""
        for function, (_, right, _) in CASES.items():
            for case in range(len(right)):
                with self.subTest(function, case=case):
                    bad = refuted(closure(LOGIC, NAT, *{**HONEST, function: definition(function, case)}.values()))
                    self.assertEqual([b.partition(":")[0] for b in bad], [f"_forge_audit.{function}.law{case}"])

    def test_new_names_are_really_new(self) -> None:
        # Nat.add is missing here. Its stand-in must not be a function that suits the fake Nat.mul.
        fakes = ("def Nat.add_as_defined_here (n m : Nat) : Nat := 0", "def Nat.mul (n m : Nat) : Nat := 0")
        audit = prepare_primitive_audit(closure(LOGIC, NAT, *fakes))
        self.assertEqual((audit.violations, audit.law_checked), ([], ["Nat.mul"]))
        with self.assertRaisesRegex(CicError, "Nat.add_as_defined_here_ is used before it is declared"):
            rejected_declarations(audit.audit_text, audit.audit_targets)

    def test_audit_closure_leaves_nothing_to_native_arithmetic(self) -> None:
        # Otherwise the kernel would "prove" ground equations such as 0 = 0 by its own arithmetic.
        audit = prepare_primitive_audit(closure(LOGIC, NAT, *HONEST.values()))
        self.assertEqual(names(audit.audit_text) & {*LAWS, *UNVERIFIED}, set())

    def test_other_native_functions_lose_their_name(self) -> None:
        others = [f"Nat.{f}" for f in "div mod gcd land lor xor shiftLeft shiftRight log2".split()]
        audit = prepare_primitive_audit(closure(LOGIC, NAT, *(f"def {f} (n m : Nat) : Nat := n" for f in others)))
        self.assertEqual((audit.violations, audit.deaccelerated), ([], others))
        self.assertEqual(names(audit.kernel_text) & set(others), set())

    def test_division_by_name_only(self) -> None:
        fake_div = "def Nat.div (n m : Nat) : Nat := Nat.zero"
        two = lit(2)
        eq = app(const("Eq", [L1]), const("Nat"), app(const("Nat.div"), lit(4), two), two)
        claim = Decl("thm", "four_over_two", (), eq, app(const("Eq.refl", [L1]), const("Nat"), two))
        text = closure(LOGIC, NAT, fake_div, extra=(claim,))
        audit = prepare_primitive_audit(text)
        self.assertEqual((audit.violations, audit.deaccelerated), ([], ["Nat.div"]))
        self.assertNotIn("Nat.div", names(audit.kernel_text))
        self.assertIn("Nat.div_as_defined_here", names(audit.kernel_text))
        if resolve_default_kernel_wasm() is not None:
            run_nanoda_kernel(text, "four_over_two")  # the kernel alone is fooled ...
            with self.assertRaises(NanodaFastPathError):  # ... but not by the audited text
                run_nanoda_kernel(audit.kernel_text, "four_over_two")

    def test_nat_must_have_its_two_constructors(self) -> None:
        for source, problem in {
            "inductive Nat : Type": "Nat has the constructors",
            "inductive Nat : Type | zero : Nat": "Nat has the constructors",
            "inductive Nat : Type | zero : Nat | succ (n : Nat) : Nat | omega : Nat": "Nat has the constructors",
            "inductive Nat : Type | zero (n : Nat) : Nat | succ (n : Nat) : Nat": "Nat.zero has the wrong type",
            "inductive Nat : Type | zero : Nat | succ (n m : Nat) : Nat": "Nat.succ has the wrong type",
            "inductive Nat : Type | zero : Nat | succ (n : Bool) : Nat": "Nat.succ has the wrong type",
            "inductive Nat (P : Prop) : Type | zero : Nat P | succ (n : Nat P) : Nat P": "Nat is not in Type",
            "inductive Nat : Prop | zero : Nat | succ (n : Nat) : Nat": "Nat is not in Type",  # so that 0 = 1
            "def Nat : Type := Bool": "Nat is not an inductive type",
        }.items():
            with self.subTest(source):
                self.assertIn(problem, " ".join(prepare_primitive_audit(closure(LOGIC, source)).violations))
        lines = closure(LOGIC, NAT).splitlines()
        both = json.loads(lines[-1])
        both["inductive"]["types"] *= 2
        self.assertIn("of its own", " ".join(prepare_primitive_audit("\n".join([*lines[:-1], json.dumps(both)])).violations))
        no_nat = closure("inductive Eq.{u} {α : Sort u} (a : α) : α → Prop | refl : Eq a a").splitlines()
        no_nat.append(json.dumps({"ie": sum('"ie"' in x for x in no_nat), "natVal": "5"}))
        self.assertIn("Nat is not declared", " ".join(prepare_primitive_audit("\n".join(no_nat)).violations))

    def test_bool_must_have_its_two_constructors(self) -> None:
        source = "inductive Bool : Type | false : Bool | true : Bool | maybe : Bool"
        self.assertRegex(" ".join(prepare_primitive_audit(closure(source)).violations), "Bool has the constructors")

    def test_string_literals_need_their_expansion(self) -> None:
        def with_literal(text: str) -> str:
            lines = text.splitlines()
            lines.append(json.dumps({"ie": sum('"ie"' in x for x in lines), "strVal": "hi"}))
            return "\n".join(lines) + "\n"

        empty = with_literal(closure(NAT, "inductive String : Type"))
        self.assertIn("is used but not declared", " ".join(prepare_primitive_audit(empty).violations))
        char = "inductive Char : Type | ofNat (n : Nat) : Char\n"
        lists = "inductive List.{u} (α : Type u) : Type u | nil : List α | cons (x : α) (l : List α) : List α\n"
        good = with_literal(closure(NAT, char, lists, "inductive String : Type | ofList (l : List Char) : String"))
        audit = prepare_primitive_audit(good)
        self.assertEqual((audit.violations, audit.string_literals), ([], True))
        self.assertEqual(refuted(good), [])
        bad = with_literal(closure(NAT, char, lists, "inductive String : Type | ofList (n : Nat) : String"))
        self.assertEqual(len(refuted(bad)), 2)
        # U+2028 ends a line for Python's splitlines(), but not in this file format
        self.assertEqual(refuted(good.replace('"hi"', '"h\u2028i"')), [])

    def test_unreadable_exports_are_refused(self) -> None:
        lines = closure(LOGIC, NAT).splitlines()
        self.assertEqual(prepare_primitive_audit("\n".join(lines)).violations, [])
        two_in_one = json.dumps({**json.loads(lines[-1]), "thm": {"name": 1, "type": 0, "value": 0, "levelParams": []}})
        self.assertIn("unreadable", prepare_primitive_audit("not json").violations[0])
        term = next(json.loads(line) for line in lines if '"ie"' in line)
        for what, bad in {
            "declared twice": lines + [lines[-1]],
            "two declarations in one record": lines[:-1] + [two_in_one],
            "wrong number": lines[:2] + ['{"in":7,"str":{"pre":0,"str":"x"}}'] + lines[2:],
            "one term, two numbers": lines + [json.dumps({**term, "ie": sum('"ie"' in line for line in lines)})],
        }.items():
            with self.subTest(what):
                self.assertIn("malformed, misnumbered or repeated", prepare_primitive_audit("\n".join(bad)).violations[0])

    def test_files_that_can_be_read_in_two_ways(self) -> None:
        # Nat.div is renamed, so the kernel sees a rewritten text. It must not hide what was wrong before.
        lines = closure(LOGIC, NAT, "def Nat.div (n m : Nat) : Nat := n").split("\n")
        last = max(i for i, line in enumerate(lines) if '"def"' in line)
        value = json.loads(lines[last])["def"]["value"]
        self.assertEqual(prepare_primitive_audit("\n".join(lines)).violations, [])
        for new in (f'"value":0,"value":{value}', '"value":-1', '"value":true', '"value":null', '"value":99999', f'"value":{value}.0'):
            with self.subTest(new):
                bad = lines[last].replace(f'"value":{value}', new)
                self.assertNotEqual(bad, lines[last])
                violations = prepare_primitive_audit("\n".join([*lines[:last], bad, *lines[last + 1 :]])).violations
                self.assertRegex(violations[0], "repeated key|reference to nothing")


if __name__ == "__main__":
    unittest.main()
