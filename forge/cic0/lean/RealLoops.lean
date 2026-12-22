/-
A closed-loop theorem of `forge/lifted_theory.py` as an ordinary Lean theorem about real numbers.

`Safe` below says in plain Lean what is claimed about a loop. The proof file is then loaded on top
of Mathlib, where Lean's kernel checks it once more, now against Lean's own `Nat`, and its theorem
is applied to the real numbers.

The environment variable `LIFTED_FILE` names the proof file, `<loop>.ndjson`. The result is the
theorem `RealLoops.<loop>`, and the last message lists its axioms.
-/
import OrdRing
import ClosureReader

namespace Lifted

/-! ### Data: the same types as in `forge/cic0/theory/system.cic0` -/

/-- A linear form `Σ (p − n)·z i`. -/
inductive Row : Type
  | nil : Row
  | cons (i p n : Nat) (t : Row) : Row

inductive Rows : Type
  | nil : Rows
  | cons (a : Row) (t : Rows) : Rows

/-- One operation of a loop: a rectifier, a product, or an unknown disturbance between two bounds. -/
inductive Op : Type
  | relu (a : Row) : Op
  | mul (a b : Row) : Op
  | inp (lp ln hp hn : Nat) : Op

inductive Ops : Type
  | nil : Ops
  | cons (o : Op) (t : Ops) : Ops

/-- A closed loop with `n` states, the energy matrix `P`, and the numbers of the claim. -/
structure Sys : Type where
  n : Nat
  e : Nat
  ops : Ops
  next : Rows
  P : Rows
  c : Nat
  eps : Nat
  rn : Nat
  m : Nat
  safe : Rows

end Lifted

/-! ### The claim, in ordinary Lean -/

namespace RealLoops

open Lifted

/-- The value of a linear form. -/
def value : Row → (ℕ → ℝ) → ℝ
  | .nil, _ => 0
  | .cons i p n t, z => ((p : ℝ) - n) * z i + value t z

/-- Row number `i`, or zero past the end. -/
def row : Rows → ℕ → Row
  | .nil, _ => .nil
  | .cons a _, 0 => a
  | .cons _ t, i + 1 => row t i

/-- The result of one operation. All forms are scaled by `d`, and `w` is the disturbance. -/
noncomputable def result (d : ℝ) (z : ℕ → ℝ) (w : ℝ) : Op → ℝ
  | .relu a => max (d * value a z) 0
  | .mul a b => (d * value a z) * (d * value b z)
  | .inp .. => w

/-- Run the operations and store their results in `z r`, `z (r + 1)`, ... -/
noncomputable def run (d : ℝ) : Ops → (ℕ → ℝ) → ℕ → (ℕ → ℝ) → ℕ → ℝ
  | .nil, z, _, _ => z
  | .cons o t, z, r, w => run d t (Function.update z r (result d z (w r) o)) (r + 1) w

/-- Every disturbance lies between its bounds. -/
def Allowed (d : ℝ) : Ops → ℕ → (ℕ → ℝ) → Prop
  | .nil, _, _ => True
  | .cons (.inp lp ln hp hn) t, r, w => (((lp : ℝ) - ln) * d ≤ w r ∧ w r ≤ ((hp : ℝ) - hn) * d) ∧ Allowed d t (r + 1) w
  | .cons _ t, r, w => Allowed d t (r + 1) w

/-- `Σ x i · (P x) i`, from row `i` on. -/
def quadratic (x : ℕ → ℝ) : Rows → ℕ → ℝ
  | .nil, _ => 0
  | .cons a t, i => x i * value a x + quadratic x t (i + 1)

variable (S : Sys)

noncomputable def scale : ℝ := (1 / 2) ^ S.e

/-- The energy `xᵀ P x`. -/
def energy (x : ℕ → ℝ) : ℝ := quadratic x S.P 0

/-- All values computed in one step: the state, the constant 1, and the result of each operation. -/
noncomputable def values (x w : ℕ → ℝ) : ℕ → ℝ := run (scale S) S.ops (Function.update x S.n 1) (S.n + 1) w

/-- The next state. -/
noncomputable def step (x w : ℕ → ℝ) : ℕ → ℝ := fun i => scale S * value (row S.next i) (values S x w)

/-- The state after `k` steps from `x` under the disturbances `W 0`, `W 1`, ... -/
noncomputable def state (x : ℕ → ℝ) (W : ℕ → ℕ → ℝ) : ℕ → ℕ → ℝ
  | 0 => x
  | k + 1 => step S (state x W k) (W k)

/-- From every state with energy at most `c`, under every allowed disturbance and after any number of
steps: the energy is at most `c`, it has decayed to the final level `eps` at the rate `rn / 2 ^ m`, and
every row of `safe` (the limits on states and commands) is nonnegative. -/
def Safe : Prop :=
  ∀ (x : ℕ → ℝ) (W : ℕ → ℕ → ℝ), (∀ k, Allowed (scale S) S.ops (S.n + 1) (W k)) → energy S x ≤ S.c → ∀ k,
    energy S (state S x W k) ≤ S.c
    ∧ energy S (state S x W k) ≤ S.eps + ((S.rn : ℝ) / 2 ^ S.m) ^ k * (energy S x - S.eps)
    ∧ ∀ i, 0 ≤ value (row S.safe i) (values S (state S x W k) (W k))

end RealLoops

/-! ### The proof file -/

open Lean Elab Command in
run_cmd liftCoreM do
  let some path ← IO.getEnv "LIFTED_FILE" | throwError "LIFTED_FILE is not set"
  let (added, known) ← ClosureReader.importClosure path
  logInfo m!"{added} records added, {known} already known to Lean"

/-! ### Over the real numbers, the claim of the file is `Safe` -/

namespace RealLoops

open Lifted

theorem lin_eq (a : Row) (z : ℕ → ℝ) : lin realOrdRing a z = value a z := by
  induction a with
  | nil => rfl
  | cons i p n t ih =>
    change ((p : ℝ) + -(n : ℝ)) * z i + lin realOrdRing t z = ((p : ℝ) - n) * z i + value t z
    rw [ih, sub_eq_add_neg]

theorem nth_eq (L : Rows) (i : ℕ) : nth L i = row L i := by
  induction L generalizing i with
  | nil => rfl
  | cons a t ih => cases i with
    | zero => rfl
    | succ j => exact ih j

theorem upd_eq (z : ℕ → ℝ) (r : ℕ) (v : ℝ) : upd realOrdRing z r v = Function.update z r v := by
  funext i
  change Lifted.cond (Nat.beq i r) v (z i) = _
  by_cases h : i = r
  · subst h
    rw [Nat.beq_refl, Function.update_self]
    rfl
  · rw [Bool.eq_false_iff.mpr fun e => h (Nat.eq_of_beq_eq_true e), Function.update_of_ne h]
    rfl

theorem opval_eq (d : ℝ) (o : Op) (z : ℕ → ℝ) (w : ℝ) : opval realOrdRing d o z w = result d z w o := by
  cases o with
  | relu a => exact congrArg (fun y : ℝ => max (d * y) 0) (lin_eq a z)
  | mul a b => exact congrArg₂ (fun x y : ℝ => (d * x) * (d * y)) (lin_eq a z) (lin_eq b z)
  | inp => rfl

theorem run_eq (d : ℝ) (ops : Ops) (z : ℕ → ℝ) (r : ℕ) (w : ℕ → ℝ) :
    Lifted.run realOrdRing d ops z r w = run d ops z r w := by
  induction ops generalizing z r with
  | nil => rfl
  | cons o t ih =>
    change Lifted.run realOrdRing d t (upd realOrdRing z r (opval realOrdRing d o z (w r))) (r + 1) w = _
    rw [ih, opval_eq, upd_eq]
    rfl

theorem adm_of_allowed (d : ℝ) (ops : Ops) (r : ℕ) (w : ℕ → ℝ) (h : Allowed d ops r w) : adm realOrdRing d ops r w := by
  induction ops generalizing r with
  | nil => trivial
  | cons o t ih => cases o with
    | relu a => exact ⟨trivial, ih _ h⟩
    | mul a b => exact ⟨trivial, ih _ h⟩
    | inp lp ln hp hn =>
      obtain ⟨⟨low, high⟩, rest⟩ := h
      rw [sub_eq_add_neg] at low high
      exact ⟨⟨low, high⟩, ih _ rest⟩

theorem quad_eq (x : ℕ → ℝ) (P : Rows) (i : ℕ) : quad realOrdRing x P i = quadratic x P i := by
  induction P generalizing i with
  | nil => rfl
  | cons a t ih => exact congrArg₂ (fun u v : ℝ => x i * u + v) (lin_eq a x) (ih (i + 1))

theorem rpow_eq (x : ℝ) (k : ℕ) : rpow realOrdRing x k = x ^ k := by
  induction k with
  | zero => exact (pow_zero x).symm
  | succ j ih => exact (congrArg (fun y : ℝ => y * x) ih).trans (pow_succ x j).symm

variable (S : Sys)

theorem scale_eq : Lifted.scale S realOrdRing = scale S := rpow_eq (1 / 2) S.e

theorem energy_eq (x : ℕ → ℝ) : Lifted.energy S realOrdRing x = energy S x := quad_eq x S.P 0

theorem rate_eq : rate S realOrdRing = (S.rn : ℝ) / 2 ^ S.m := by
  change (S.rn : ℝ) * rpow realOrdRing (1 / 2 : ℝ) S.m = _
  rw [rpow_eq, one_div, inv_pow, div_eq_mul_inv]

theorem env_eq (x w : ℕ → ℝ) : env S realOrdRing x w = values S x w := by
  change Lifted.run realOrdRing (Lifted.scale S realOrdRing) S.ops (upd realOrdRing x S.n (1 : ℝ)) (S.n + 1) w = _
  rw [scale_eq, run_eq, upd_eq]
  rfl

theorem step_eq (x w : ℕ → ℝ) : Lifted.step S realOrdRing x w = step S x w := by
  funext i
  change (Lifted.scale S realOrdRing : ℝ) * lin realOrdRing (nth S.next i) (env S realOrdRing x w) = _
  rw [scale_eq, env_eq, lin_eq, nth_eq]
  rfl

theorem traj_eq (x : ℕ → ℝ) (W : ℕ → ℕ → ℝ) (k : ℕ) : traj S realOrdRing x W k = state S x W k := by
  induction k with
  | zero => rfl
  | succ j ih =>
    change Lifted.step S realOrdRing (traj S realOrdRing x W j) (W j) = _
    rw [ih, step_eq]
    rfl

theorem safe_of_claim (h : Claim S) : Safe S := by
  intro x W allowed start k
  have admissible (j : ℕ) : adm realOrdRing (Lifted.scale S realOrdRing) S.ops (S.n + 1) (W j) := by
    rw [scale_eq]
    exact adm_of_allowed _ _ _ _ (allowed j)
  have start' : (Lifted.energy S realOrdRing x : ℝ) ≤ S.c := by rw [energy_eq]; exact start
  obtain ⟨inside, decay, limits⟩ := h realOrdRing x W admissible start' k
  refine ⟨?_, ?_, fun i => ?_⟩
  · rw [← energy_eq, ← traj_eq]
    exact inside
  · rw [← energy_eq, ← traj_eq, ← energy_eq, ← rate_eq, ← rpow_eq, sub_eq_add_neg]
    exact decay
  · rw [← nth_eq, ← traj_eq, ← env_eq, ← lin_eq]
    exact limits i

end RealLoops

open Lean Elab Command in
run_cmd do
  let some path ← IO.getEnv "LIFTED_FILE" | throwError "LIFTED_FILE is not set"
  let some loop := (path : System.FilePath).fileStem | throwError "LIFTED_FILE is not a file"
  let named (n : Name) := mkIdent (n ++ .mkSimple loop)
  let part (field : Name) := mkIdent (`Lifted.Loops ++ .mkSimple loop ++ field)
  elabCommand (← `(theorem $(named `RealLoops) : RealLoops.Safe $(part `system) := RealLoops.safe_of_claim _ $(part `safe)))
  elabCommand (← `(#print axioms $(named `RealLoops)))
