/-
Concrete real-number (`ℝ`) instantiation of `ForgeFalsifier` pure-`CIC_0` disproof closures on top
of Mathlib v4.37.0 (`OrdRing` + `ClosureReader` + `Mathlib.Analysis.SpecialFunctions.Pow.Real` for
`2 ^ (1 / 3 : ℝ)` in `Yoshida4RefutationClaim`).

Supports both ordered-Q-algebra refutations (`FALSIFIER_MODE=ordring`, the default: Loewner,
Kirkwood-Dirac, high-dimensional `I_{3322}`) and algebraic `ℚ(2^(1/3))` refutations
(`FALSIFIER_MODE=yoshida4`: 4th-order Yoshida symplectic stability breach).

Environment variables:
  FALSIFIER_FILE : path to the compiled `lean4export 3.1.0` NDJSON closure
  FALSIFIER_DECL : target refutation theorem name
  FALSIFIER_MODE : `ordring` (default) or `yoshida4`

Defines `RealFalsifier.concrete_disproof : <Conjecture> Lifted.realOrdRing → False` and prints its
axioms via `#print axioms RealFalsifier.concrete_disproof`.
-/
import OrdRing
import ClosureReader
import Mathlib.Analysis.SpecialFunctions.Pow.Real

namespace RealFalsifier

theorem real_not_one_le_zero : (1 : ℝ) ≤ 0 → False :=
  not_le.mpr zero_lt_one

theorem real_div_succ : ∀ (k : Nat), Exists (fun y : ℝ => ((Nat.succ k : Nat) : ℝ) * y = 1) :=
  fun k => ⟨((Nat.succ k : Nat) : ℝ)⁻¹, mul_inv_cancel₀ (Nat.cast_ne_zero.mpr (Nat.succ_ne_zero k))⟩

/-- Real cube root of `2`, witnessing `c * c * c = 2` for `Yoshida4RefutationClaim`. -/
theorem exists_cbrt_two : Exists (fun c : ℝ => c * c * c = (2 : ℝ)) := by
  refine ⟨(2 : ℝ) ^ ((1 : ℝ) / 3), ?_⟩
  have hpow : ((2 : ℝ) ^ ((1 : ℝ) / 3)) ^ (3 : ℕ) = (2 : ℝ) := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
    norm_num
  simpa [pow_succ, pow_zero, one_mul] using hpow

/-- Eliminate the `c^3 = R.ofNat 2` hypothesis of `Yoshida4RefutationClaim` over `ℝ`. -/
theorem apply_yoshida4 {P : Prop}
    (h : ∀ (c : ℝ), c * c * c = Lifted.realOrdRing.toCSemi.ofNat 2 → P → False) :
    P → False := by
  rcases exists_cbrt_two with ⟨c, hc⟩
  have hc' : c * c * c = Lifted.realOrdRing.toCSemi.ofNat 2 := by
    change c * c * c = ((2 : ℕ) : ℝ)
    rw [Nat.cast_ofNat]
    exact hc
  exact h c hc'

/-- Import a `ForgeFalsifier` closure on top of Mathlib using `ClosureReader` primitives.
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

end RealFalsifier

open Lean Elab Command in
run_cmd liftCoreM do
  let some path ← IO.getEnv "FALSIFIER_FILE" | throwError "FALSIFIER_FILE is not set"
  let (added, known) ← RealFalsifier.importFalsifierClosure path
  logInfo m!"{added} records added, {known} already known to Lean"

open Lean Elab Command Meta in
run_cmd do
  let some declStr ← IO.getEnv "FALSIFIER_DECL" | throwError "FALSIFIER_DECL is not set"
  let mode := (← IO.getEnv "FALSIFIER_MODE").getD "ordring"
  let declName := declStr.toName
  let env ← getEnv
  let some (.thmInfo _) := env.find? declName | throwError "expected theorem {declName}"
  let (val, ty) ← liftTermElabM do
    let base := mkAppN (.const declName []) #[
      .const ``Lifted.realOrdRing [],
      .const ``RealFalsifier.real_not_one_le_zero [],
      .const ``RealFalsifier.real_div_succ []
    ]
    let v ← match mode with
      | "ordring" => pure base
      | "yoshida4" => mkAppM ``RealFalsifier.apply_yoshida4 #[base]
      | other => throwError "unsupported FALSIFIER_MODE: {other} (expected ordring or yoshida4)"
    let ty ← inferType v
    let tyWhnf ← whnf ty
    match tyWhnf with
    | .forallE _ dom (.const ``False []) _ =>
      unless ← isProp dom do throwError "expected Prop conjecture domain, got {dom}"
      pure (v, tyWhnf)
    | _ => throwError "expected refutation type (Conjecture → False), got {tyWhnf}"
  liftCoreM <| addDecl (.thmDecl {
    name := `RealFalsifier.concrete_disproof
    levelParams := []
    type := ty
    value := val
  })
  logInfo m!"concrete_disproof : {ty}"
  elabCommand (← `(#print axioms $(mkIdent `RealFalsifier.concrete_disproof)))
