"""The proof compiler in ``forge/cic0`` and the Python type checker that stands in for a kernel in CI."""
from __future__ import annotations

import json
import unittest

from forge.cic0.core import L0, L1, TYPE, CicError, Decl, app, bvar, const, lam, let, lit, lsucc, pi, proj, sort
from forge.cic0.elab import Elaborator
from forge.cic0.export import export_closure
from forge.cic0.importer import read_closure, rejected_declarations
from forge.nanoda_fastpath import NanodaFastPathError, resolve_default_kernel_wasm, run_nanoda_kernel

PRELUDE = """
inductive Eq.{u} {α : Sort u} (a : α) : α → Prop | refl : Eq a a
inductive False : Prop
inductive True : Prop | intro : True
inductive Exists.{u} {α : Sort u} (p : α → Prop) : Prop | intro (w : α) (h : p w) : Exists p
inductive And (a b : Prop) : Prop | intro (left : a) (right : b) : And a b
inductive Or (a b : Prop) : Prop | inl (h : a) : Or a b | inr (h : b) : Or a b
inductive Bool : Type | false : Bool | true : Bool
inductive Nat : Type | zero : Nat | succ (n : Nat) : Nat
def Nat.add (n m : Nat) : Nat := induction m with | zero => n | succ k ih => Nat.succ ih
theorem Eq.symm.{u} {α : Sort u} {a b : α} (h : a = b) : b = a := induction h with | refl => rfl
theorem Eq.trans.{u} {α : Sort u} {a b c : α} (h : a = b) (g : b = c) : a = c := induction g with | refl => h
theorem rwr.{u} {α : Sort u} {a b : α} (h : a = b) (P : α → Prop) : P b → P a := induction h with | refl => fun x => x
theorem congrArg.{u, v} {α : Sort u} {β : Sort v} (f : α → β) {a b : α} (h : a = b) : f a = f b :=
  induction h with | refl => rfl
structure Pair : Type where
  fst : Nat
  snd : Bool
def some (n : Nat) : Exists (fun (x : Nat) => True) := Exists.intro n True.intro
theorem same : some 0 = some 1 := rfl
structure Point : Type where
  x : Nat
  y : Nat
inductive Tag : Prop | mk (n : Nat) : Tag
theorem tags : Tag.mk 0 = Tag.mk 1 := rfl
inductive Chain : Type | link (head : Nat) (rest : Chain) : Chain
def five (n : Nat) (h : 0 = n) : Nat := induction h with | refl => 5
"""
GOOD = {
    "induction": "theorem t (n : Nat) : Nat.add 0 n = n := induction n with | zero => rfl | succ k ih => congrArg Nat.succ ih",
    "rewriting": "theorem t (a b c : Nat) (h : a = b) (g : b = c) : Nat.succ a = Nat.succ c := rw [h, g]; rfl",
    "backwards": "theorem t (a b : Nat) (h : a = b) : Nat.succ b = Nat.succ a := rw [← h]; rfl",
    "have, let, pairs": """theorem t (P Q : Prop) (f : P → Q) (p : P) : P ∧ (Q ∨ False) :=
        have q : Q := f p; let r := q; ⟨p, Or.inl r⟩""",
    "computation": "theorem t : Nat.add 2 3 = 5 := rfl",
    "proofs of one statement are equal": "theorem t (P : Prop) (p q : P) : p = q := rfl",
    "a structure is its fields": "theorem t (p : Pair) : Pair.mk p.fst p.snd = p := rfl",
    "a function is its graph": "theorem t (f : Nat → Nat) : (fun (x : Nat) => f x) = f := rfl",
    "nothing follows from False": "theorem t (P : Prop) (h : False) : P := induction h with",
}
WRONG = {
    "false equation": ("theorem t : Nat.add 2 2 = 5 := rfl", "t"),
    "wrong direction": ("theorem t (a b : Nat) (h : a = b) : b = a := h", "mismatch|expected"),
    "missing case": ("def t (n : Nat) : Nat := induction n with | zero => 0", "succ|case"),
    "unknown name": ("theorem t : 1 = 1 := magic", "magic"),
    "itself": ("theorem t : False := t", "unknown"),
    "type in type": ("def t : Type := Type", "mismatch|expected"),
    "computing with an equation that may be false": ("theorem t (n : Nat) (h : 0 = n) : five n h = 5 := rfl", "not definitionally equal"),
    "case given twice": ("def t (n : Nat) : Nat := induction n with | zero => 0 | zero => 1 | succ k ih => k", "twice"),
    # as in Lean: (False ∧ P) ∨ True, which has the cases inl and inr
    "and before or": ("theorem t (P : Prop) (h : False ∧ P ∨ True) : False := induction h with | intro a b => a", "missing case inl"),
}
# The compiler does not look at universes here. That is fine as long as the checker does.
MISSED = "def t (P Q : Prop) (h : P ∨ Q) : Bool := induction h with | inl p => Bool.true | inr q => Bool.false"
NAT, FALSE, eq = const("Nat"), const("False"), lambda a, b, u=L1: app(const("Eq", [u]), const("Nat"), a, b)
refl = lambda a, u=L1: app(const("Eq.refl", [u]), const("Nat"), a)
PAIR, SOME, U = const("Pair"), app(const("Exists", [L1]), NAT, lam("x", NAT, const("True"))), ("p", "u")
TRUE, trivial, POINT, CHAIN = const("True"), const("True.intro"), const("Point"), const("Chain")
# Something that would be a proof of False, if anybody looked no further than its first field
HALF = proj("And", 0, app(const("And.intro"), FALSE, TRUE, trivial, trivial))
ILL_TYPED = app(lam("n", NAT, TRUE), trivial)  # computes to True, but True.intro is no number
# "All members of all types in `Sort u` are equal": true for u = 0, where members are proofs, false for u = 1
EQUAL = pi("α", sort(U), pi("a", bvar(0), pi("b", bvar(1), app(const("Eq", [U]), bvar(2), bvar(1), bvar(0)))))
PROOF = lam("α", sort(L0), lam("a", bvar(0), lam("b", bvar(1), app(const("Eq.refl", [L0]), bvar(2), bvar(1)))))
WITNESS = lambda some, of, one, other, same: app(
    const("congrArg", [L0, L1]), some, NAT, lam("h", some, proj(of, 0, bvar(0))), one, other, const(same)
)
# Terms the compiler would never produce, added behind its back. The last declaration is to blame.
FORGED = {
    "false equation": Decl("thm", "t", (), eq(lit(1), lit(2)), refl(lit(1))),
    "wrong universe": Decl("thm", "t", (), eq(lit(1), lit(1), lsucc(L1)), refl(lit(1), lsucc(L1))),
    "wrong argument": Decl("thm", "t", (), eq(lit(1), lit(1)), app(refl(lit(1)), lit(1))),
    "loose variable": Decl("thm", "t", (), eq(lit(1), lit(1)), bvar(0)),
    "function of the wrong type": Decl("thm", "t", (), pi("x", NAT, FALSE), lam("x", FALSE, bvar(0))),
    "statement that is no type": Decl("thm", "t", (), lit(1), lit(1)),
    "type in type": Decl("def", "t", (), TYPE, TYPE, height=1),
    "proposition as its own proof": Decl("thm", "t", (), FALSE, FALSE),
    "universe parameter out of nowhere": Decl(
        "thm", "t", (), app(const("Eq", [lsucc(lsucc(U))]), sort(lsucc(U)), sort(U), sort(U)),
        app(const("Eq.refl", [lsucc(lsucc(U))]), sort(lsucc(U)), sort(U)),
    ),
    "theorem about data": Decl("thm", "t", (), NAT, lit(1)),
    "third field of a pair": Decl("def", "t", (), pi("p", PAIR, NAT), lam("p", PAIR, proj("Pair", 2, bvar(0))), height=1),
    "field of another structure": Decl("def", "t", (), pi("p", PAIR, NAT), lam("p", PAIR, proj("And", 0, bvar(0))), height=1),
    # `some 0` and `some 1` are equal as proofs, so reading their witness would give 0 = 1
    "data that a proof is about": Decl(
        "thm", "t", (), eq(lit(0), lit(1)), WITNESS(SOME, "Exists", app(const("some"), lit(0)), app(const("some"), lit(1)), "same")
    ),
    "data in a proof": Decl(
        "thm", "t", (), eq(lit(0), lit(1)), WITNESS(const("Tag"), "Tag", app(const("Tag.mk"), lit(0)), app(const("Tag.mk"), lit(1)), "tags")
    ),
    "sort of propositions as a proposition": Decl("def", "t", (), sort(L0), sort(L0), height=1),
    "sort of a function type": Decl("def", "t", (), TYPE, pi("x", TYPE, NAT), height=1),
    "field of a wrong pair": Decl("thm", "t", (), FALSE, HALF),
    "result of a let": Decl("thm", "t", (), FALSE, let("x", NAT, lit(0), HALF)),
    "type of a let": Decl("thm", "t", (), TRUE, let("h", FALSE, trivial, bvar(0))),
    "ill-typed statement": Decl("thm", "t", (), ILL_TYPED, trivial),
    "ill-typed argument type": Decl("thm", "t", (), pi("h", TRUE, TRUE), lam("h", ILL_TYPED, bvar(0))),
    "ill-typed function type": Decl("def", "t", (), sort(L0), pi("h", ILL_TYPED, TRUE), height=1),
    "proposition used as a function": Decl("thm", "t", (), FALSE, app(FALSE, lit(0))),
    "first case of an alternative": Decl("thm", "t", (), FALSE, proj("Or", 0, app(const("Or.inr"), FALSE, TRUE, trivial))),
    "proof about data in a proof": Decl(
        "thm", "t", (), eq(lit(5), lit(5)),
        proj("Exists", 1, app(const("Exists.intro", [L1]), NAT, lam("x", NAT, eq(bvar(0), bvar(0))), lit(5), refl(lit(5)))),
    ),
    "one universe too many": Decl("def", "t", (), TYPE, const("Nat", [L0]), height=1),
    "one universe parameter twice": Decl("def", "t", ("u", "u"), sort(L0), TRUE, height=1),
    "a recursive type is not its fields": Decl(
        "thm", "t", (),
        pi("c", CHAIN, app(const("Eq", [L1]), CHAIN, app(const("Chain.link"), proj("Chain", 0, bvar(0)), proj("Chain", 1, bvar(0))), bvar(0))),
        lam("c", CHAIN, app(const("Eq.refl", [L1]), CHAIN, bvar(0))),
    ),
    "number and constructor": Decl("thm", "t", (), eq(lit(5), const("Nat.zero")), refl(lit(5))),
    "two fields of one structure": Decl(
        "thm", "t", (), pi("p", POINT, eq(proj("Point", 0, bvar(0)), proj("Point", 1, bvar(0)))),
        lam("p", POINT, refl(proj("Point", 0, bvar(0)))),
    ),
    "constant at another universe": (
        Decl("def", "All", ("u",), sort(L0), EQUAL, height=1),
        Decl("thm", "proofs", (), const("All", [L0]), PROOF),
        Decl("thm", "t", (), const("All", [L1]), const("proofs")),
    ),
    "function at another universe": (
        Decl("def", "All", ("u",), pi("n", NAT, sort(L0)), lam("n", NAT, EQUAL), height=1),
        Decl("thm", "proofs", (), app(const("All", [L0]), lit(0)), PROOF),
        Decl("thm", "t", (), app(const("All", [L1]), lit(0)), const("proofs")),
    ),
}


def compiled(source: str = "", *extra: Decl) -> str:
    el = Elaborator()
    el.load(PRELUDE + source)
    for d in extra:
        el.env.add(d)
    return export_closure(el.env, el.env.order)


def kernel_accepts(text: str) -> bool:
    """Does every declaration check? The target is an honest theorem, because only proofs can be targets."""
    try:
        run_nanoda_kernel(text, "Eq.symm")
        return True
    except NanodaFastPathError:
        return False


class TestCompiler(unittest.TestCase):
    def test_language(self) -> None:
        for what, source in GOOD.items():
            with self.subTest(what):
                text = compiled(source)
                self.assertEqual(rejected_declarations(text, ["t"]), [])
                if resolve_default_kernel_wasm():
                    self.assertTrue(kernel_accepts(text))

    def test_wrong_proofs_do_not_compile(self) -> None:
        for what, (source, message) in WRONG.items():
            with self.subTest(what), self.assertRaisesRegex(CicError, rf"\[t\] line \d+: .*({message})"):
                compiled(source)
        with self.assertRaisesRegex(CicError, "duplicate declaration same"):
            compiled("theorem same : True := True.intro")

    def test_compiling_leaves_nothing_behind(self) -> None:
        """Universes found for one file must not be taken for those of the next."""
        same = "def same_as.{u} {α : Sort u} (a : α) : α := a\n"
        for source in ("def t : Nat := same_as 5", "def t : Type := same_as Nat", "theorem t : True := same_as True.intro") * 2:
            with self.subTest(source):
                compiled(same + source)

    def test_export_can_be_read_back(self) -> None:
        text = compiled(GOOD["have, let, pairs"])
        env = read_closure(text)
        self.assertEqual(export_closure(env, env.order), text)


class TestPythonChecker(unittest.TestCase):
    """Wherever the kernel is available, both have to agree."""

    def assertRejected(self, text: str, culprit: str = "t") -> None:
        self.assertEqual([line.partition(":")[0] for line in rejected_declarations(text, ["Eq.symm"])], [culprit])
        if resolve_default_kernel_wasm():
            self.assertFalse(kernel_accepts(text))

    def test_forged_terms(self) -> None:
        self.assertEqual(rejected_declarations(compiled("", Decl("thm", "t", (), eq(lit(1), lit(1)), refl(lit(1)))), ["t"]), [])
        for what, decls in FORGED.items():
            with self.subTest(what):
                self.assertRejected(compiled("", *(decls if isinstance(decls, tuple) else [decls])))

    def test_no_data_out_of_a_disjunction(self) -> None:
        self.assertRejected(compiled(MISSED))

    def test_a_proof_is_worth_what_it_cites(self) -> None:
        citing = Decl("thm", "t", (), FALSE, const("s"))
        for what, s in {"assumption": Decl("axiom", "s", (), FALSE), "wrong lemma": Decl("thm", "s", (), FALSE, lit(1))}.items():
            with self.subTest(what):
                self.assertRejected(compiled("", s, citing), "s")

    def test_theorems_have_to_be_there(self) -> None:
        text = compiled("def d : Nat := 1")
        self.assertEqual(rejected_declarations(text, ["d", "e"]), ["d: not a theorem of this file", "e: not a theorem of this file"])

    def test_files_that_can_be_read_in_two_ways(self) -> None:
        lines = compiled().split("\n")
        numeral = next(i for i, line in enumerate(lines) if "natVal" in line)
        value = json.loads(lines[numeral])["natVal"]
        for what, i, old, new in (
            ("number", numeral, '"natVal":"', '"natVal":"-'),
            ("number of another type", numeral, f'"natVal":"{value}"', f'"natVal":{value}'),
            ("reference to the last entry", 1, '"pre":0', '"pre":-1'),
            ("numbering", 1, '"in":1', '"in":2'),
            ("dot in a name", 1, '"str":"', '"str":"a.'),
            ("two values", 1, '"pre":0', '"pre":1,"pre":0'),
        ):
            with self.subTest(what), self.assertRaises(CicError):
                self.assertIn(old, lines[i])
                rejected_declarations("\n".join([*lines[:i], lines[i].replace(old, new), *lines[i + 1 :]]), [])

    def test_circular_proofs(self) -> None:
        for decls in ([Decl("thm", "t", (), FALSE, const("t"))],
                      [Decl("thm", "s", (), FALSE, const("t")), Decl("thm", "t", (), FALSE, const("s"))]):
            text = compiled("", *decls)
            with self.assertRaisesRegex(CicError, "before it is declared"):
                rejected_declarations(text, ["t"])
            if resolve_default_kernel_wasm():
                self.assertFalse(kernel_accepts(text))


if __name__ == "__main__":
    unittest.main()
