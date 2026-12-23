/-
Concrete rational-number (`Rat`) instantiation of `ForgeFalsifier` pure-`CIC_0` disproof closures
using zero-Mathlib stock Lean v4.37.0 (`Init`/`Std` `Rat`, importing only `ClosureReader`).

`Lifted.CSemi` and `Lifted.OrdRing` match `forge/cic0/theory/algebra.cic0` field-for-field and
under the same names. When `RatFalsifier.lean` imports a closure, Lean's kernel checks every
overlapping core/algebra declaration via `ClosureReader.agrees` and re-checks every `Lifted.*`
and `ForgeFalsifier.*` declaration against Lean's own `Nat`, `Bool`, `Eq`, and `Exists`.

Environment variables:
  FALSIFIER_FILE : path to the compiled `lean4export 3.1.0` NDJSON closure
  FALSIFIER_DECL : target refutation theorem name (e.g. `ForgeFalsifier.LoewnerSquare.disproved`)

Defines `RatFalsifier.concrete_disproof : <Conjecture> Lifted.ratOrdRing → False` and prints its
axioms via `#print axioms RatFalsifier.concrete_disproof`.
-/
import ClosureReader

namespace Lifted

structure CSemi : Type 1 where
  car : Type
  zero : car
  one : car
  add : car → car → car
  mul : car → car → car
  ofNat : Nat → car
  add_assoc : ∀ (a b c : car), add (add a b) c = add a (add b c)
  add_comm : ∀ (a b : car), add a b = add b a
  zero_add : ∀ (a : car), add zero a = a
  mul_assoc : ∀ (a b c : car), mul (mul a b) c = mul a (mul b c)
  mul_comm : ∀ (a b : car), mul a b = mul b a
  one_mul : ∀ (a : car), mul one a = a
  mul_add : ∀ (a b c : car), mul a (add b c) = add (mul a b) (mul a c)
  mul_zero : ∀ (a : car), mul a zero = zero
  ofNat_zero : ofNat 0 = zero
  ofNat_succ : ∀ (n : Nat), ofNat (Nat.succ n) = add (ofNat n) one

structure OrdRing : Type 1 where
  toCSemi : CSemi
  neg : toCSemi.car → toCSemi.car
  half : toCSemi.car
  le : toCSemi.car → toCSemi.car → Prop
  relu : toCSemi.car → toCSemi.car
  add_neg : ∀ (a : toCSemi.car), toCSemi.add a (neg a) = toCSemi.zero
  half_add : toCSemi.add half half = toCSemi.one
  le_refl : ∀ (a : toCSemi.car), le a a
  le_trans : ∀ (a b c : toCSemi.car), le a b → le b c → le a c
  add_le_add : ∀ (a b c : toCSemi.car), le a b → le (toCSemi.add a c) (toCSemi.add b c)
  mul_nonneg : ∀ (a b : toCSemi.car), le toCSemi.zero a → le toCSemi.zero b → le toCSemi.zero (toCSemi.mul a b)
  sq_nonneg : ∀ (a : toCSemi.car), le toCSemi.zero (toCSemi.mul a a)
  relu_nonneg : ∀ (a : toCSemi.car), le toCSemi.zero (relu a)
  le_relu : ∀ (a : toCSemi.car), le a (relu a)
  relu_or : ∀ (a : toCSemi.car), relu a = toCSemi.zero ∨ relu a = a

private def ratHalf : Rat := (2 : Rat)⁻¹

private theorem rat_two_ne_zero : (2 : Rat) ≠ 0 := by decide

private theorem rat_half_add : ratHalf + ratHalf = 1 := by
  unfold ratHalf
  have h1 : (2 : Rat)⁻¹ + (2 : Rat)⁻¹ = (1 + 1) * (2 : Rat)⁻¹ := by
    rw [Rat.mul_comm (1 + 1), Rat.mul_add, Rat.mul_comm _ 1, Rat.one_mul]
  rw [h1]
  have h2 : (1 : Rat) + 1 = 2 := (Rat.natCast_add 1 1).symm
  rw [h2, Rat.mul_inv_cancel 2 rat_two_ne_zero]

private theorem rat_sq_nonneg (a : Rat) : (0 : Rat) ≤ a * a := by
  rcases @Rat.le_total 0 a with h | h
  · exact Rat.mul_nonneg h h
  · have hn : (0 : Rat) ≤ -a := by
      have h1 := (Rat.add_le_add_right (c := -a)).mpr h
      rw [Rat.add_neg_cancel, Rat.zero_add] at h1
      exact h1
    have hmul := Rat.mul_nonneg hn hn
    rw [Rat.neg_mul, Rat.mul_neg, Rat.neg_neg] at hmul
    exact hmul

/-- Concrete piecewise rectifier `max x 0` over `Rat`. -/
def ratRelu (x : Rat) : Rat := if 0 ≤ x then x else 0

theorem rat_relu_nonneg (a : Rat) : (0 : Rat) ≤ ratRelu a := by
  unfold ratRelu
  split
  · assumption
  · exact Rat.le_refl

theorem rat_le_relu (a : Rat) : a ≤ ratRelu a := by
  unfold ratRelu
  split
  · exact Rat.le_refl
  · next h =>
    rcases @Rat.le_total 0 a with h1 | h2
    · exact False.elim (h h1)
    · exact h2

theorem rat_relu_or (a : Rat) : ratRelu a = 0 ∨ ratRelu a = a := by
  unfold ratRelu
  split
  · exact Or.inr rfl
  · exact Or.inl rfl

/-- The rational numbers with their usual `0`, `1`, `+`, `*`, and `Nat` cast. -/
@[reducible] def ratSemi : CSemi where
  car := Rat
  zero := 0
  one := 1
  add x y := x + y
  mul x y := x * y
  ofNat n := (n : Rat)
  add_assoc := Rat.add_assoc
  add_comm := Rat.add_comm
  zero_add := Rat.zero_add
  mul_assoc := Rat.mul_assoc
  mul_comm := Rat.mul_comm
  one_mul := Rat.one_mul
  mul_add := Rat.mul_add
  mul_zero := Rat.mul_zero
  ofNat_zero := rfl
  ofNat_succ n := Rat.natCast_add n 1

/-- The rational numbers as a concrete ordered ring with `half = 2⁻¹` and `ratRelu`. -/
@[reducible] def ratOrdRing : OrdRing where
  toCSemi := ratSemi
  neg x := -x
  half := ratHalf
  le x y := x ≤ y
  relu := ratRelu
  add_neg := Rat.add_neg_cancel
  half_add := rat_half_add
  le_refl _ := Rat.le_refl
  le_trans _ _ _ := Rat.le_trans
  add_le_add _ _ c h := (Rat.add_le_add_right (c := c)).mpr h
  mul_nonneg _ _ := Rat.mul_nonneg
  sq_nonneg := rat_sq_nonneg
  relu_nonneg := rat_relu_nonneg
  le_relu := rat_le_relu
  relu_or := rat_relu_or

end Lifted

namespace RatFalsifier

theorem rat_not_one_le_zero : (1 : Rat) ≤ 0 → False := by decide

private theorem one_le_natCast_succ (k : Nat) : (1 : Rat) ≤ ((Nat.succ k : Nat) : Rat) := by
  induction k with
  | zero => exact Rat.le_refl
  | succ m ih =>
    rw [Rat.natCast_add (Nat.succ m) 1]
    have h01 : (0 : Rat) ≤ 1 := by decide
    have hstep := (Rat.add_le_add_right (c := ((Nat.succ m : Nat) : Rat))).mpr h01
    rw [Rat.zero_add, Rat.add_comm] at hstep
    exact Rat.le_trans ih hstep

theorem rat_div_succ : ∀ (k : Nat), Exists (fun y : Rat => (Nat.succ k : Rat) * y = 1) := by
  intro k
  refine ⟨((Nat.succ k : Nat) : Rat)⁻¹, Rat.mul_inv_cancel _ ?_⟩
  intro h
  have h1 := one_le_natCast_succ k
  rw [h] at h1
  exact rat_not_one_le_zero h1

/-- Import a `ForgeFalsifier` closure on top of Lean's environment using `ClosureReader` primitives.
Only new names beneath `Lifted` or `ForgeFalsifier` are permitted; every pre-existing Lean/Lifted
declaration is checked with `ClosureReader.agrees`. -/
def importFalsifierClosure (path : System.FilePath) : Lean.CoreM (Nat × Nat) := do
  let records ← ClosureReader.readClosure path
  let isTheory (n : Lean.Name) : Bool := (`Lifted).isPrefixOf n || (`ForgeFalsifier).isPrefixOf n
  let mut lemmas : Lean.NameSet := {}
  for r in records do
    if let .plain _ (.thmInfo v) := r then
      unless isTheory v.name do lemmas := lemmas.insert v.name
  let mut added := 0
  for r in records do
    let r := r.rename (ClosureReader.newName lemmas)
    let env ← Lean.getEnv
    if r.infos.any fun i => env.contains i.name then
      for new in r.infos do
        let some known := env.find? new.name | throwError "Lean has only a part of {new.name}"
        unless ClosureReader.agrees env known new do
          throwError "Lean's {new.name} differs from the one in the file"
    else
      for new in r.infos do
        unless isTheory new.name do throwError "{new.name} is not a name of the theory"
      Lean.addDecl r.decl
      if let some n := ClosureReader.disagreement? (← Lean.getEnv).toKernelEnv r then
        throwError "{n} was not accepted as it stands in the file"
      added := added + 1
  return (added, records.size - added)

end RatFalsifier

open Lean Elab Command in
run_cmd liftCoreM do
  let some path ← IO.getEnv "FALSIFIER_FILE" | throwError "FALSIFIER_FILE is not set"
  let (added, known) ← RatFalsifier.importFalsifierClosure path
  logInfo m!"{added} records added, {known} already known to Lean"

open Lean Elab Command Meta in
run_cmd do
  let some declStr ← IO.getEnv "FALSIFIER_DECL" | throwError "FALSIFIER_DECL is not set"
  let declName := declStr.toName
  let env ← getEnv
  let some (.thmInfo _) := env.find? declName | throwError "expected theorem {declName}"
  let (val, ty) ← liftTermElabM do
    let v := mkAppN (.const declName []) #[
      .const ``Lifted.ratOrdRing [],
      .const ``RatFalsifier.rat_not_one_le_zero [],
      .const ``RatFalsifier.rat_div_succ []
    ]
    let ty ← inferType v
    let tyWhnf ← whnf ty
    match tyWhnf with
    | .forallE _ dom (.const ``False []) _ =>
      unless ← isProp dom do throwError "expected Prop conjecture domain, got {dom}"
      pure (v, tyWhnf)
    | _ => throwError "expected refutation type (Conjecture → False), got {tyWhnf}"
  liftCoreM <| addDecl (.thmDecl {
    name := `RatFalsifier.concrete_disproof
    levelParams := []
    type := ty
    value := val
  })
  logInfo m!"concrete_disproof : {ty}"
  elabCommand (← `(#print axioms $(mkIdent `RatFalsifier.concrete_disproof)))
