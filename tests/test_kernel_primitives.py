"""Tests for `guards.kernel_primitives`: closures cannot redefine what a kernel computes natively.

The audit closures are judged by the Python checker in `forge/cic0`, which never computes natively,
so these tests need no `kernel.wasm`. Where the wasm kernel is present and passes its self-test, it has to agree.
"""
from __future__ import annotations

from functools import lru_cache, wraps
import json
import unittest

from forge.cic0.core import APP, L0, L1, PI, PROP, CicError, Decl, app, bvar, const, lam, lit, pi
from forge.cic0.elab import Elaborator
from forge.cic0.export import export_closure
from forge.cic0.importer import read_closure, rejected_declarations
from forge.nanoda_fastpath import NanodaFastPathError, locate_kernel, run_nanoda_kernel
from guards.kernel_primitives import LAWS, PARTS, UNVERIFIED, counting_probe, prepare_primitive_audit

LOGIC = """
inductive Eq.{u} {α : Sort u} (a : α) : α → Prop | refl : Eq a a
inductive Bool : Type | false : Bool | true : Bool
"""
NAT = "inductive Nat : Type | zero : Nat | succ (n : Nat) : Nat\n"
# One case per equation in LAWS: what belongs there, and something else that could stand there.
RECURSION = "def {} (n m : Nat) : Nat := induction m with | zero => {} | succ k ih => {}"
SHIFT = """def {} (n m : Nat) : Nat :=
      have go : Nat → Nat := induction m with | zero => fun a => {} | succ k ih => fun a => {}; go n"""
COMPARISON = """def {} (n : Nat) : Nat → Bool := induction n with
      | zero => fun m => (induction m with | zero => {} | succ j x => {})
      | succ k ih => fun m => (induction m with | zero => {} | succ j x => {})"""
CASES = {
    "Nat.add": (RECURSION, ("n", "Nat.succ ih"), ("Nat.succ n", "ih")),
    "Nat.sub": (RECURSION, ("n", "Nat.pred ih"), ("Nat.zero", "ih")),
    "Nat.mul": (RECURSION, ("Nat.zero", "Nat.add ih n"), ("n", "ih")),
    "Nat.pow": (RECURSION, ("Nat.succ Nat.zero", "Nat.mul ih n"), ("n", "ih")),
    "Nat.shiftLeft": (SHIFT, ("a", "ih (Nat.mul 2 a)"), ("Nat.succ a", "ih a")),
    "Nat.beq": (COMPARISON, ("Bool.true", "Bool.false", "Bool.false", "ih j"), ("Bool.false", "Bool.true", "Bool.true", "Bool.true")),
    "Nat.ble": (COMPARISON, ("Bool.true", "Bool.true", "Bool.false", "ih j"), ("Bool.false", "Bool.false", "Bool.true", "Bool.true")),
}


def definition(function: str, wrong_case: int | None = None) -> str:
    """The honest definition, or one that is wrong in a single case."""
    frame, right, wrong = {**CASES, **DIVISION}[function][:3]
    return frame.format(function, *(wrong[k] if k == wrong_case else right[k] for k in range(len(right))))


# What Lean's division is built from: decisions, the order of the numbers, a loop with a bounded number of steps.
DIVISION_PARTS = """
inductive False : Prop
inductive True : Prop | intro : True
theorem False.elim (p : Prop) (h : False) : p := induction h with
def Not (p : Prop) : Prop := p → False
def Bool.Reflects (b : Bool) (p : Prop) : Prop := induction b with | false => Not p | true => p
inductive Decidable (p : Prop) : Type | intro (decide : Bool) (reflects : Bool.Reflects decide p) : Decidable p
def Decidable.decide (p : Prop) (d : Decidable p) : Bool := induction d with | intro b r => b
theorem Decidable.reflects_decide (p : Prop) (d : Decidable p) : Bool.Reflects (Decidable.decide p d) p :=
  induction d with | intro b r => r
def Bool.choose.{u} (α : Sort u) (c : Prop) (t : c → α) (e : Not c → α) (b : Bool) : Bool.Reflects b c → α :=
  induction b with | false => e | true => t
def dite.{u} (α : Sort u) (c : Prop) (d : Decidable c) (t : c → α) (e : Not c → α) : α :=
  Bool.choose α c t e (Decidable.decide c d) (Decidable.reflects_decide c d)
def ite.{u} (α : Sort u) (c : Prop) (d : Decidable c) (t e : α) : α := dite α c d (fun h => t) (fun h => e)

inductive Nat.le (n : Nat) : Nat → Prop | refl : Nat.le n n | step (m : Nat) (h : Nat.le n m) : Nat.le n (Nat.succ m)
def Nat.isSucc (n : Nat) : Prop := induction n with | zero => False | succ k x => True
theorem Nat.isSucc_of_lt (n m : Nat) (h : Nat.le (Nat.succ n) m) : Nat.isSucc m :=
  induction h with | refl => True.intro | step k g ih => True.intro
theorem Nat.zero_le (n : Nat) : Nat.le Nat.zero n :=
  induction n with | zero => Nat.le.refl | succ k ih => Nat.le.step k ih
theorem Nat.succ_le_succ (n m : Nat) (h : Nat.le n m) : Nat.le (Nat.succ n) (Nat.succ m) :=
  induction h with | refl => Nat.le.refl | step k g ih => Nat.le.step (Nat.succ k) ih
theorem Nat.le_trans (a b c : Nat) (h : Nat.le a b) (g : Nat.le b c) : Nat.le a c :=
  induction g with | refl => h | step k g ih => Nat.le.step k ih
theorem Nat.pred_le (n : Nat) : Nat.le (Nat.pred n) n :=
  induction n with | zero => Nat.le.refl | succ k ih => Nat.le.step k Nat.le.refl
theorem Nat.pred_le_pred (n m : Nat) (h : Nat.le n m) : Nat.le (Nat.pred n) (Nat.pred m) :=
  induction h with
  | refl => Nat.le.refl
  | step k g ih => Nat.le_trans (Nat.pred n) (Nat.pred k) k ih (Nat.pred_le k)
theorem Nat.reflects_succ (n m : Nat) (b : Bool) : Bool.Reflects b (Nat.le n m) → Bool.Reflects b (Nat.le (Nat.succ n) (Nat.succ m)) :=
  induction b with
  | false => fun h g => h (Nat.pred_le_pred (Nat.succ n) (Nat.succ m) g)
  | true => fun h => Nat.succ_le_succ n m h
theorem Nat.ble_reflects (n : Nat) : ∀ (m : Nat), Bool.Reflects (Nat.ble n m) (Nat.le n m) :=
  induction n with
  | zero => fun m => (induction m with | zero => Nat.zero_le Nat.zero | succ j x => Nat.zero_le (Nat.succ j))
  | succ k ih => fun m => (induction m with
    | zero => Nat.isSucc_of_lt k Nat.zero
    | succ j x => Nat.reflects_succ k j (Nat.ble k j) (ih j))
def Nat.decLe (n m : Nat) : Decidable (Nat.le n m) := Decidable.intro (Nat.ble n m) (Nat.ble_reflects n m)
def Nat.decLt (n m : Nat) : Decidable (Nat.le (Nat.succ n) m) := Nat.decLe (Nat.succ n) m
theorem Nat.lt_succ_self (n : Nat) : Nat.le (Nat.succ n) (Nat.succ n) := Nat.le.refl
theorem Nat.sub_le (n m : Nat) : Nat.le (Nat.sub n m) n :=
  induction m with
  | zero => Nat.le.refl
  | succ k ih => Nat.le_trans (Nat.pred (Nat.sub n k)) (Nat.sub n k) n (Nat.pred_le (Nat.sub n k)) ih
theorem Nat.sub_lt_succ (n m : Nat) : Nat.le (Nat.succ (Nat.sub (Nat.succ n) (Nat.succ m))) (Nat.succ n) :=
  Nat.succ_le_succ (Nat.pred (Nat.sub (Nat.succ n) m)) n (Nat.pred_le_pred (Nat.sub (Nat.succ n) m) (Nat.succ n) (Nat.sub_le (Nat.succ n) m))
theorem Nat.sub_lt (n m : Nat) : Nat.isSucc n → Nat.isSucc m → Nat.le (Nat.succ (Nat.sub n m)) n :=
  induction n with
  | zero => fun a b => False.elim (Nat.le (Nat.succ (Nat.sub Nat.zero m)) Nat.zero) a
  | succ i x => (induction m with
    | zero => fun a b => False.elim (Nat.le (Nat.succ (Nat.sub (Nat.succ i) Nat.zero)) (Nat.succ i)) b
    | succ j y => fun a b => Nat.sub_lt_succ i j)
theorem Nat.div_rec_fuel_lemma (x y k : Nat) (hy : Nat.le (Nat.succ Nat.zero) y) (h : Nat.le y x)
    (hk : Nat.le (Nat.succ x) (Nat.succ k)) : Nat.le (Nat.succ (Nat.sub x y)) k :=
  Nat.le_trans (Nat.succ (Nat.sub x y)) x k
    (Nat.sub_lt x y (Nat.isSucc_of_lt Nat.zero x (Nat.le_trans (Nat.succ Nat.zero) y x hy h)) (Nat.isSucc_of_lt Nat.zero y hy))
    (Nat.pred_le_pred (Nat.succ x) (Nat.succ k) hk)
"""
LOOP = """def {} (y : Nat) (hy : Nat.le (Nat.succ Nat.zero) y) (k : Nat) : ∀ (x : Nat), Nat.le (Nat.succ x) k → Nat :=
  induction k with
  | zero => fun x h => 7
  | succ k again => fun x h => dite Nat (Nat.le y x) (Nat.decLe y x)
    (fun r => have rest : Nat := again (Nat.sub x y) (Nat.div_rec_fuel_lemma x y k hy r h); {}) (fun r => {})
"""
# As in CASES, and which theorem of the audit closure notices
DIVISION = {
    "Nat.div": (
        LOOP.format("Nat.div.go", "{1}", "{2}") + """def Nat.div (n m : Nat) : Nat :=
      dite Nat (Nat.le (Nat.succ Nat.zero) m) (Nat.decLt Nat.zero m)
        (fun hy => have q : Nat := Nat.div.go m hy (Nat.succ n) n (Nat.lt_succ_self n); {4}) (fun h => {3})""",
        ("Nat.succ rest", "Nat.zero", "Nat.zero", "q"), ("rest", "x", "n", "n"),
        ("quot.go", "quot.go", "Nat.div.law0", "Nat.div.law1"),
    ),
    "Nat.mod": (
        LOOP.format("Nat.modCore.go", "{1}", "{2}") + """def Nat.modCore (n m : Nat) : Nat :=
      dite Nat (Nat.le (Nat.succ Nat.zero) m) (Nat.decLt Nat.zero m)
        (fun hy => Nat.modCore.go m hy (Nat.succ n) n (Nat.lt_succ_self n)) (fun h => {3})
    def Nat.mod (n m : Nat) : Nat := induction n with
      | zero => {4}
      | succ k ih => ite Nat (Nat.le m (Nat.succ k)) (Nat.decLe m (Nat.succ k)) (Nat.modCore (Nat.succ k) m) ({5})""",
        ("rest", "x", "n", "Nat.zero", "Nat.succ k"), ("Nat.succ rest", "Nat.zero", "Nat.zero", "m", "k"),
        ("rest.go Nat.mod.law2", "rest.go Nat.mod.law2", "Nat.mod.law1", "Nat.mod.law0", "Nat.mod.law2"),
    ),
}


PRED = "def Nat.pred (n : Nat) : Nat := induction n with | zero => Nat.zero | succ k ih => k"
BASIC = {"Nat.pred": PRED, **{function: definition(function) for function in CASES}}
HONEST = {**BASIC, "parts of division": DIVISION_PARTS, **{function: definition(function) for function in DIVISION}}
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
    "shiftLeft": ("Nat", "m", "a", "ih (Nat.mul 2 a)"),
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
LEAN_STYLE += "\n".join([DIVISION_PARTS, *(definition(function) for function in DIVISION)])
STRINGS = """
inductive Char : Type | ofNat (n : Nat) : Char
inductive List.{u} (α : Type u) : Type u | nil : List α | cons (x : α) (l : List α) : List α
"""


@lru_cache(maxsize=None)
def missing_kernel() -> str:
    """Why `kernel.wasm` cannot give a second opinion here. Empty if it can."""
    try:
        locate_kernel()
    except NanodaFastPathError as exc:
        return str(exc)
    return ""


def needs_kernel(test):
    """Skip a test where there is no `kernel.wasm`, or only one that fails its self-test."""
    @wraps(test)
    def run(self):
        if missing_kernel():
            self.skipTest(missing_kernel())
        test(self)

    return run


def closure(*parts: str, extra: tuple[Decl, ...] = ()) -> str:
    """Compile a prelude and export all of it. ``extra`` declarations are added unchecked."""
    el = Elaborator()
    for part in parts:
        el.load(part)
    for d in extra:
        el.env.add(d)
    return export_closure(el.env, el.env.order)


def forged_successor() -> str:
    """Proves ``anything : ∀ p, p`` with a kernel that takes ``Nat.succ Nat.zero`` for 1 because of the names.

    ``Nat.succ.{u} q`` says that any two elements of any ``A : Sort u`` are equal. For u = 0 they are proofs, and that is
    true. For u = 1 they can be ``True`` and ``False``, but the kernel ignores the universe level: 1 is 1.
    """
    el, zero = Elaborator(), const("Nat.zero")
    all_equal = lambda level: app(const("Nat.succ", [level]), bvar(0))
    el.load("""
    inductive True : Prop | intro : True
    inductive Nat.zero : Prop
    def Nat.succ.{u} (q : Prop) : Prop := ∀ (A : Sort u) (a b : A) (P : A → Prop), P a → P b
    theorem proofs (q A : Prop) (a b : A) (P : A → Prop) (h : P a) : P b := h""")
    el.env.add(Decl("thm", "at_zero", (), pi("q", PROP, all_equal(L0)), const("proofs")))
    el.env.add(Decl("def", "AtOne", (), pi("q", PROP, PROP), lam("q", PROP, all_equal(L1)), height=2))
    el.load("theorem use (q : Prop) (h : AtOne q) (p : Prop) : p := h Prop True p (fun r => r) True.intro")
    # Only here q becomes Nat.zero, and what holds for u = 0 is passed on as if it held for u = 1
    false_step = app(const("use"), zero, app(const("at_zero"), zero))
    el.env.add(Decl("thm", "anything", (), pi("p", PROP, bvar(0)), false_step))
    return export_closure(el.env, ["anything"])


def refuted(text: str) -> list[str]:
    """Theorems of the audit closures that do not hold. The wasm kernel must agree if there is a sound one."""
    audit = prepare_primitive_audit(text)
    if audit.violations:
        raise AssertionError(audit.violations)
    refuted_here = []
    for part, theorems in ((audit.audit_text, audit.audit_targets), (audit.string_text, audit.string_targets)):
        if not part:
            continue
        bad = rejected_declarations(part, theorems)
        refuted_here += bad
        if not missing_kernel():
            try:
                run_nanoda_kernel(part, theorems[-1])
                accepted = True
            except NanodaFastPathError:
                accepted = False
            if accepted != (not bad):
                raise AssertionError(f"kernel.wasm {accepted=} but the Python checker rejects {bad}")
    return refuted_here


def name_table(text: str) -> list[str]:
    out = [""]
    for rec in map(json.loads, text.splitlines()):
        if "in" in rec:
            out.append(f"{out[rec['str']['pre']]}.{rec['str']['str']}".lstrip("."))
    return out


def constants(text: str) -> set[str]:
    """What an export defines or refers to. ``Nat.div`` may still occur as the first part of ``Nat.div.go``."""
    table = name_table(text)
    return {table[rec[k]["name"]] for rec in map(json.loads, text.splitlines()) for k in ("const", "def", "thm") if k in rec}


def with_literal(text: str, name: str = "") -> str:
    """Add a string literal to an export and, if there is a name, declare that name as this literal."""
    table, literal = name_table(text), text.count('"ie":')
    lines = [{"ie": literal, "strVal": "hi"}]
    parts = name.split(".") if name else []
    for k, part in enumerate(parts):
        if ".".join(parts[: k + 1]) not in table:
            lines.append({"in": len(table), "str": {"pre": table.index(".".join(parts[:k])), "str": part}})
            table.append(".".join(parts[: k + 1]))
    if name:
        me = table.index(name)
        lines.append({"def": {"all": [me], "hints": "abbrev", "levelParams": [], "name": me, "safety": "safe", "type": 0, "value": literal}})
    return text + "".join(json.dumps(line) + "\n" for line in lines)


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
                    bad = refuted(closure(LOGIC, NAT, *{**BASIC, function: definition(function, case)}.values()))
                    self.assertEqual([b.partition(":")[0] for b in bad], [f"_forge_audit.{function}.law{case}"])

    def test_redefined_division_is_refuted(self) -> None:
        for function, (_, _, _, caught_by) in DIVISION.items():
            for case, expected in enumerate(caught_by):
                with self.subTest(function, case=case):
                    bad = refuted(closure(LOGIC, NAT, *{**HONEST, function: definition(function, case)}.values()))
                    self.assertEqual([b.partition(":")[0] for b in bad], [f"_forge_audit.{name}" for name in expected.split()])

    def test_equations_hold_for_native_arithmetic(self) -> None:
        """The kernel says that a file obeys the equations. That the native functions do is checked here."""
        native = {
            "Nat.add": int.__add__, "Nat.sub": lambda a, b: max(a - b, 0), "Nat.mul": int.__mul__, "Nat.pow": pow,
            "Nat.shiftLeft": int.__lshift__,
            "Nat.beq": int.__eq__, "Nat.ble": int.__le__, "s": lambda a: a + 1, "p": lambda a: max(a - 1, 0),
            "Nat.div": lambda a, b: a // b if b else 0, "Nat.mod": lambda a, b: a % b if b else a,
            "quot": lambda k, x, y: 1 + native["quot"](k - 1, x - y, y) if k and y <= x else 0,
            "rest": lambda k, x, y: native["rest"](k - 1, x - y, y) if k and y <= x else x,
        }

        def value(t, n: int, m: int):
            if isinstance(t, tuple):
                return native[t[0]](*(value(x, n, m) for x in t[1:]))
            return {"n": n, "m": m, "0": 0, "true": True, "false": False}[t]

        for function, laws in LAWS.items():
            for left, right in laws:
                self.assertEqual(left[0], function)
                for n in range(12):
                    for m in range(12):
                        self.assertEqual(value(left, n, m), value(right, n, m), (left, n, m))

    def test_verified_division_stays_fast(self) -> None:
        # Real exports divide numbers for which the kernel cannot take the file's own definition.
        big, seven = lit(10**12), lit(7)
        claims = []
        for function, result in (("Nat.div", 10**12 // 7), ("Nat.mod", 10**12 % 7)):
            eq = app(const("Eq", [L1]), const("Nat"), app(const(function), big, seven), lit(result))
            claims.append(Decl("thm", f"big{function[3:]}", (), eq, app(const("Eq.refl", [L1]), const("Nat"), lit(result))))
        text = closure(LOGIC, NAT, *HONEST.values(), extra=tuple(claims))
        audit = prepare_primitive_audit(text)
        self.assertEqual((audit.deaccelerated, audit.kernel_text), ([], text))
        if not missing_kernel():
            for claim in claims:
                run_nanoda_kernel(audit.kernel_text, claim.name)

    def test_division_built_differently_loses_its_name(self) -> None:
        # The proof is about Nat.div.go. Without it nothing is known about Nat.div, so it must not stay native.
        text = closure(LOGIC, NAT, *HONEST.values()).replace('"str":"go"', '"str":"loop"')
        audit = prepare_primitive_audit(text)
        self.assertEqual((audit.violations, audit.deaccelerated), ([], list(PARTS)))
        self.assertEqual(constants(audit.kernel_text) & set(PARTS), set())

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
        self.assertEqual(constants(audit.audit_text) & {*LAWS, *UNVERIFIED}, set())

    def test_other_native_functions_lose_their_name(self) -> None:
        others = [f"Nat.{f}" for f in "div mod gcd land lor xor shiftRight log2".split()]
        audit = prepare_primitive_audit(closure(LOGIC, NAT, *(f"def {f} (n m : Nat) : Nat := n" for f in others)))
        self.assertEqual((audit.violations, audit.deaccelerated), ([], others))
        self.assertEqual(constants(audit.kernel_text) & set(others), set())

    def test_division_by_name_only(self) -> None:
        fake_div = "def Nat.div (n m : Nat) : Nat := Nat.zero"
        two = lit(2)
        eq = app(const("Eq", [L1]), const("Nat"), app(const("Nat.div"), lit(4), two), two)
        claim = Decl("thm", "four_over_two", (), eq, app(const("Eq.refl", [L1]), const("Nat"), two))
        text = closure(LOGIC, NAT, fake_div, extra=(claim,))
        audit = prepare_primitive_audit(text)
        self.assertEqual((audit.violations, audit.deaccelerated), ([], ["Nat.div"]))
        self.assertNotIn("Nat.div", constants(audit.kernel_text))
        self.assertIn("Nat.div_as_defined_here", constants(audit.kernel_text))
        if not missing_kernel():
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

    def test_special_names_need_their_type(self) -> None:
        text = forged_successor()
        self.assertEqual([bad.partition(":")[0] for bad in rejected_declarations(text, ["anything"])], ["anything"])
        if not missing_kernel():
            run_nanoda_kernel(text, "anything")  # the kernel alone is fooled
        self.assertEqual(
            prepare_primitive_audit(text).violations, [f"Nat.{name} is declared but Nat is not" for name in ("zero", "succ")]
        )
        for name in ("Nat.zero", "Nat.succ", "Bool.false", "Bool.true", *LAWS, *UNVERIFIED):
            with self.subTest(name):
                alone = closure(f"theorem {name} (P : Prop) (h : P) : P := h")
                owner = name.partition(".")[0]
                self.assertEqual(prepare_primitive_audit(alone).violations, [f"{name} is declared but {owner} is not"])

    def test_counting_probe_tells_a_kernel_that_miscounts(self) -> None:
        for bits in (2, 5, 8):  # small enough for the Python checker, which knows its variables by themselves
            for honest in (True, False):
                with self.subTest(bits=bits, honest=honest):
                    text, theorem = counting_probe(honest, bits)
                    self.assertEqual(rejected_declarations(text, [theorem]) == [], honest)
        # The kernel's numbers have 16 bits. With one variable more or less, even one that starts again at 0 would refuse.
        definitions = read_closure(counting_probe(honest=False)[0]).decls

        @lru_cache(maxsize=None)
        def variables(name: str) -> int:
            """How many unused variables a definition puts in front of p."""
            term, found = definitions[name].value.b, 0
            while term.k in (APP, PI):
                found += variables(term.a.a) if term.k == APP else 1
                term = term.b
            return found

        self.assertEqual([variables("Left8"), variables("Right8")], [2**16 - 1] * 2)

    def test_bool_must_have_its_two_constructors(self) -> None:
        source = "inductive Bool : Type | false : Bool | true : Bool | maybe : Bool"
        self.assertRegex(" ".join(prepare_primitive_audit(closure(source)).violations), "Bool has the constructors")

    def test_string_literals_need_their_expansion(self) -> None:
        empty = with_literal(closure(NAT, "inductive String : Type"))
        self.assertIn("is used but not declared", " ".join(prepare_primitive_audit(empty).violations))
        good = with_literal(closure(NAT, STRINGS, "inductive String : Type | ofList (l : List Char) : String"))
        audit = prepare_primitive_audit(good)
        self.assertEqual((audit.violations, audit.string_literals), ([], True))
        self.assertEqual(refuted(good), [])
        bad = with_literal(closure(NAT, STRINGS, "inductive String : Type | ofList (n : Nat) : String"))
        self.assertEqual(len(refuted(bad)), 2)
        # U+2028 ends a line for Python's splitlines(), but not in this file format
        self.assertEqual(refuted(good.replace('"hi"', '"h\u2028i"')), [])

    def test_string_check_uses_verified_arithmetic_only(self) -> None:
        # Lean's Char rests on comparisons such as this one, which nobody can do by counting.
        ble = app(const("Nat.ble"), lit(55296), lit(1114112))
        fact = app(const("Eq", [L1]), const("Bool"), ble, const("Bool.true"))
        valid = Decl("thm", "valid", (), fact, app(const("Eq.refl", [L1]), const("Bool"), const("Bool.true")))
        el = Elaborator()
        for part in (LOGIC, NAT, *BASIC.values(), "def Nat.gcd (n m : Nat) : Nat := n", STRINGS):
            el.load(part)
        el.env.add(valid)
        el.load("""def because {p : Prop} (n : Nat) (h : p) : Nat := n
            inductive String : Type | make (l : List Char) (n : Nat) : String
            def String.ofList (l : List Char) : String := String.make l (because (Nat.gcd 1 1) valid)""")
        audit = prepare_primitive_audit(with_literal(export_closure(el.env, el.env.order)))
        self.assertEqual((audit.violations, audit.string_literals), ([], True))
        self.assertEqual(constants(audit.string_text) & {*LAWS, *UNVERIFIED}, {"Nat.ble"})
        self.assertEqual(constants(audit.audit_text) & {*LAWS, *UNVERIFIED}, set())
        self.assertIn("Nat.ble", audit.law_checked)
        if not missing_kernel():
            run_nanoda_kernel(audit.string_text, audit.string_targets[-1])

    def test_numbers_and_strings_are_not_defined_with_string_literals(self) -> None:
        # The equations would rest on the expansion of literals, whose check rests on the equations.
        texts = "inductive String : Type | ofList (l : List Char) : String"
        add = with_literal(closure(NAT, STRINGS, texts), "Nat.add")
        of_list = with_literal(closure(NAT, STRINGS, "inductive String : Type"), "String.ofList")
        for text in (add, of_list):
            self.assertIn("defined with string literals", " ".join(prepare_primitive_audit(text).violations))
        self.assertEqual(prepare_primitive_audit(with_literal(closure(NAT, STRINGS, texts), "other")).violations, [])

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
        # This Nat.div is renamed, so the kernel sees a rewritten text. It must not hide what was wrong before.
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
