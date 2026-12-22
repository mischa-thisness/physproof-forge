/-
The real numbers satisfy the laws that the closed-loop theorems assume.

`CSemi` and `OrdRing` are the structures of `forge/cic0/theory/algebra.cic0`, field by field and
under the same names. When `RealLoops.lean` imports a proof file, Lean's kernel compares them with
the ones in the file. They are written so that `forge/cic0` can read them too: the test suite
compiles this text and compares it with the theory, also where no Lean is installed.
-/
import Mathlib.Basic.Real.Basic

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

/-- The real numbers with their usual `0`, `1`, `+` and `*`. -/
@[reducible] noncomputable def realSemi : CSemi where
  car := ℝ
  zero := 0
  one := 1
  add x y := x + y
  mul x y := x * y
  ofNat n := (n : ℝ)
  add_assoc := _root_.add_assoc
  add_comm := _root_.add_comm
  zero_add := _root_.zero_add
  mul_assoc := _root_.mul_assoc
  mul_comm := _root_.mul_comm
  one_mul := _root_.one_mul
  mul_add := _root_.mul_add
  mul_zero := MulZeroClass.mul_zero
  ofNat_zero := Nat.cast_zero
  ofNat_succ := Nat.cast_succ

/-- The real numbers with their usual order, `1/2`, and `max x 0` as rectifier. -/
@[reducible] noncomputable def realOrdRing : OrdRing where
  toCSemi := realSemi
  neg := fun x : ℝ => -x
  half := (1 / 2 : ℝ)
  le := fun x y : ℝ => x ≤ y
  relu := fun x : ℝ => (max x 0 : ℝ)
  add_neg := fun x : ℝ => add_neg_cancel x
  half_add := add_halves (1 : ℝ)
  le_refl := fun x : ℝ => _root_.le_refl x
  le_trans := fun _ _ _ : ℝ => _root_.le_trans
  add_le_add := fun a b c : ℝ => fun h => show a + c ≤ b + c by gcongr
  mul_nonneg := fun _ _ : ℝ => _root_.mul_nonneg
  sq_nonneg := fun x : ℝ => mul_self_nonneg x
  relu_nonneg := fun x : ℝ => le_max_right x 0
  le_relu := fun x : ℝ => le_max_left x 0
  relu_or := fun x : ℝ => (max_choice x 0).symm

end Lifted
