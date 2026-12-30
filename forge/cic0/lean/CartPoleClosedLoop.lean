/-
Phase-1 Statement Specification: Closed-loop safety of the shipped 4 -> 8 -> 1 Q4.11 CartPole
integer controller (with Euclidean floor rounding and ±4 output clamp) on the idealised
damped nonlinear discrete-time CartPole ZOH model (`h = 1/32 s`, polynomial sin/cos, constant
upright inertia denominator), proved via `Lifted.safe_of_check` with zero Mathlib (`import Init`).

Model limits (explicit): idealised discrete-time ZOH plant using cubic sin and quadratic cos
approximations and constant upright inertia denominator; ideal Q20 quantized sensors
(|x_j * 2^-20 - s_j| <= 2^-20); ideal motor; exact discrete time steps (h = 1/32 s); no
inter-sample motion, delays, friction, rail stops, or unmodelled external forces.
-/
import Init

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

def rpow (R : OrdRing) (x : R.toCSemi.car) : Nat → R.toCSemi.car
  | 0 => R.toCSemi.one
  | k + 1 => R.toCSemi.mul (rpow R x k) x

def ratHalf : Rat := (2 : Rat)⁻¹

def ratRelu (x : Rat) : Rat := if 0 ≤ x then x else 0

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

private theorem rat_relu_nonneg (a : Rat) : (0 : Rat) ≤ ratRelu a := by
  unfold ratRelu
  split
  · assumption
  · exact Rat.le_refl

private theorem rat_le_relu (a : Rat) : a ≤ ratRelu a := by
  unfold ratRelu
  split
  · exact Rat.le_refl
  · next h =>
    rcases @Rat.le_total 0 a with h1 | h2
    · exact False.elim (h h1)
    · exact h2

private theorem rat_relu_or (a : Rat) : ratRelu a = 0 ∨ ratRelu a = a := by
  unfold ratRelu
  split
  · exact Or.inr rfl
  · exact Or.inl rfl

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

namespace CartPoleClosedLoop

open Lifted

/-! ### Part 1: Shipped integer network contract (bit-for-bit identical to `PhysProofOS.CartPoleBytecode`) -/

abbrev In4 := Int × Int × Int × Int

def reluInt (a : Int) : Int := if 0 < a then a else 0

def dot4 (w x : In4) : Int := w.1 * x.1 + w.2.1 * x.2.1 + w.2.2.1 * x.2.2.1 + w.2.2.2 * x.2.2.2

def U_CLAMP : Int := 4194304

def B2 : Int := 0

def layer : List (In4 × Int × Int) := [
  ((602624, 579584, 2448896, 607744), 681472, 1514496),
  ((-602624, -579584, -2449408, -607744), 681472, -1514496),
  ((542208, 432128, 2066944, 463872), 681472, 1513984),
  ((-542208, -432128, -2066944, -463872), 681472, -1513984),
  ((74752, 105984, 1452032, 334336), -116224, 279552),
  ((-85504, -106496, -1451520, -333824), -116736, -279552),
  ((312832, 179712, 839680, 386048), -116736, 277504),
  ((-312832, -179712, -839680, -386048), -116736, -277504)]

def hiddenSum (x : In4) : Int :=
  layer.foldl (fun acc n => acc + n.2.2 * reluInt (dot4 n.1 x / 2 ^ 20 + n.2.1)) 0

def rawNet (x : In4) : Int := hiddenSum x / 2 ^ 20 + B2

def clampU (u : Int) : Int := if u < -U_CLAMP then -U_CLAMP else if U_CLAMP < u then U_CLAMP else u

def cartpoleNet (x : In4) : Int := clampU (rawNet x)

structure Box where
  lo : In4
  hi : In4

def InBox (b : Box) (x : In4) : Prop :=
  b.lo.1 ≤ x.1 ∧ x.1 ≤ b.hi.1 ∧ b.lo.2.1 ≤ x.2.1 ∧ x.2.1 ≤ b.hi.2.1 ∧
  b.lo.2.2.1 ≤ x.2.2.1 ∧ x.2.2.1 ≤ b.hi.2.2.1 ∧ b.lo.2.2.2 ≤ x.2.2.2 ∧ x.2.2.2 ≤ b.hi.2.2.2

/-- Exact outward box `certBox` from `PhysProofOS.CartPoleBytecode`. -/
def certBox : Box :=
  ⟨(-358590, -1747678, -334374, -1536047), (358590, 1747678, 334374, 1536047)⟩

/-- Exact flight initial state from `PhysProofOS.CartPoleBytecode` and `flight.rs`. -/
def xInit : In4 := (114739, -152186, 109600, -406517)

/-! ### Part 2: Idealised 4D nonlinear damped CartPole ZOH dynamics over any `OrdRing` -/

abbrev State4 (R : OrdRing) := R.toCSemi.car × R.toCSemi.car × R.toCSemi.car × R.toCSemi.car

def ofInt (R : OrdRing) : Int → R.toCSemi.car
  | Int.ofNat n => R.toCSemi.ofNat n
  | Int.negSucc n => R.neg (R.toCSemi.ofNat (n + 1))

def subR (R : OrdRing) (a b : R.toCSemi.car) : R.toCSemi.car := R.toCSemi.add a (R.neg b)

def q20 (R : OrdRing) : R.toCSemi.car := rpow R R.half 20

def toPhys (R : OrdRing) (z : Int) : R.toCSemi.car := R.toCSemi.mul (ofInt R z) (q20 R)

/-- Idealised nonlinear damped 4D CartPole ZOH step (`h = 1/32 s`), matching
`control/polytope_crown_nd.py::cartpole_zoh_step_real` and `CartPole4DCert.lean::cartpoleSpec.params`. -/
def cartpoleStep (R : OrdRing) (s : State4 R) (u : R.toCSemi.car) : State4 R :=
  let add := R.toCSemi.add
  let mul := R.toCSemi.mul
  let sub := subR R
  let c := toPhys R
  let x := s.1
  let xd := s.2.1
  let th := s.2.2.1
  let thd := s.2.2.2
  let th2 := mul th th
  let th3 := mul th2 th
  let sinTh := sub th (mul (c 174763) th3)
  let cosTh := sub R.toCSemi.one (mul (c 524288) th2)
  let thd2 := mul thd thd
  let cent := mul sinTh thd2
  let aTh :=
    sub (sub (sub (mul (c 16541926) sinTh)
                  (mul (c 15345015) (mul cosTh u)))
             (mul (c 76725) (mul cosTh cent)))
        (mul (c 76725) thd)
  let aX :=
    sub (sub (add (mul (c 9532509) u)
                  (mul (c 47663) cent))
             (mul (c 47663) (mul cosTh aTh)))
        (mul (c 95325) xd)
  let h := c 32768
  let xdN := add xd (mul h aX)
  let thdN := add thd (mul h aTh)
  let xN := add x (mul h xdN)
  let thN := add th (mul h thdN)
  (xN, xdN, thN, thdN)

/-- Exact published Lyapunov quadratic form `V(s) = s^T P s` (`P = cartpoleSpec.pMat`). -/
def cartpoleEnergy (R : OrdRing) (s : State4 R) : R.toCSemi.car :=
  let add := R.toCSemi.add
  let mul := R.toCSemi.mul
  let n := R.toCSemi.ofNat
  let x := s.1
  let xd := s.2.1
  let th := s.2.2.1
  let thd := s.2.2.2
  let row0 := add (mul (n 9801984) x) (add (mul (n 4996352) xd) (add (mul (n 14606848) th) (mul (n 3572480) thd)))
  let row1 := add (mul (n 4996352) x) (add (mul (n 3449344) xd) (add (mul (n 10136320) th) (mul (n 2495744) thd)))
  let row2 := add (mul (n 14606848) x) (add (mul (n 10136320) xd) (add (mul (n 33554432) th) (mul (n 7666176) thd)))
  let row3 := add (mul (n 3572480) x) (add (mul (n 2495744) xd) (add (mul (n 7666176) th) (mul (n 1899008) thd)))
  add (mul x row0) (add (mul xd row1) (add (mul th row2) (mul thd row3)))

/-- Exact ideal (unrounded) pre-clamp 4 -> 8 -> 1 ReLU network over `R`. -/
def idealNet (R : OrdRing) (s : State4 R) : R.toCSemi.car :=
  let add := R.toCSemi.add
  let mul := R.toCSemi.mul
  let c := toPhys R
  layer.foldl (fun acc nr =>
    let pre := add (add (add (add (mul (c nr.1.1) s.1) (mul (c nr.1.2.1) s.2.1))
                             (mul (c nr.1.2.2.1) s.2.2.1))
                        (mul (c nr.1.2.2.2) s.2.2.2))
                   (c nr.2.1)
    add acc (mul (c nr.2.2) (R.relu pre)))
    R.toCSemi.zero

def CARTPOLE_C : Nat := 107374
def CARTPOLE_EPS : Nat := 1073
def CARTPOLE_RN : Nat := 31
def CARTPOLE_M : Nat := 5

def decayRate (R : OrdRing) : R.toCSemi.car :=
  R.toCSemi.mul (R.toCSemi.ofNat CARTPOLE_RN) (rpow R R.half CARTPOLE_M)

/-- Ideal Q20 quantized sensor: every coordinate reading is within `2^-20` of the physical state. -/
def SensorQuantized (R : OrdRing) (s : State4 R) (x : In4) : Prop :=
  let d := q20 R
  R.le (subR R s.1 d) (toPhys R x.1) ∧ R.le (toPhys R x.1) (R.toCSemi.add s.1 d) ∧
  R.le (subR R s.2.1 d) (toPhys R x.2.1) ∧ R.le (toPhys R x.2.1) (R.toCSemi.add s.2.1 d) ∧
  R.le (subR R s.2.2.1 d) (toPhys R x.2.2.1) ∧ R.le (toPhys R x.2.2.1) (R.toCSemi.add s.2.2.1 d) ∧
  R.le (subR R s.2.2.2 d) (toPhys R x.2.2.2) ∧ R.le (toPhys R x.2.2.2) (R.toCSemi.add s.2.2.2 d)

/-- Certified physical coordinate box:
`|x| <= 851/4096` (~0.2078 m), `|xd| <= 1817/2048` (~0.8872 m/s),
`|th| <= 211/1024` (~0.2061 rad), `|thd| <= 2691/2048` (~1.3140 rad/s). -/
def InSafeBox (R : OrdRing) (s : State4 R) : Prop :=
  let lx := R.toCSemi.mul (R.toCSemi.ofNat 851) (rpow R R.half 12)
  let lxd := R.toCSemi.mul (R.toCSemi.ofNat 1817) (rpow R R.half 11)
  let lth := R.toCSemi.mul (R.toCSemi.ofNat 211) (rpow R R.half 10)
  let lthd := R.toCSemi.mul (R.toCSemi.ofNat 2691) (rpow R R.half 11)
  R.le (R.neg lx) s.1 ∧ R.le s.1 lx ∧
  R.le (R.neg lxd) s.2.1 ∧ R.le s.2.1 lxd ∧
  R.le (R.neg lth) s.2.2.1 ∧ R.le s.2.2.1 lth ∧
  R.le (R.neg lthd) s.2.2.2 ∧ R.le s.2.2.2 lthd

/-! ### Part 3: Main Phase-1 Theorem Statements (typed `sorry` pending Critic & GPU-3 review) -/

/-- Exact rounding error of the shipped integer network before clamping is within `+-1/1024`
(worst-case bound `65095823 / 2^41 < 1/33781`), and clamping matches the two-ReLU idiom identically. -/
theorem cartpoleNet_rounding_and_clamp (R : OrdRing) (hNontriv : ¬ R.le R.toCSemi.one R.toCSemi.zero)
    (s : State4 R) (x : In4)
    (hS : SensorQuantized R s x) :
    let d := subR R (toPhys R (rawNet x)) (idealNet R s)
    let epsU := rpow R R.half 10
    let u4 := R.toCSemi.ofNat 4
    let u8 := R.toCSemi.ofNat 8
    R.le (R.neg epsU) d ∧ R.le d epsU ∧
    toPhys R (cartpoleNet x) =
      subR R u4 (R.relu (subR R u8 (R.relu (R.toCSemi.add (R.toCSemi.add (idealNet R s) d) u4)))) := by
  sorry

/-- **FORGE-2 Headline (generic nontrivial `OrdRing`, covering both `Rat` and `ℝ`).**
If the initial state starts in `{V(s) <= 107374}`, the sensor quantizes each state within `+-2^-20`,
the controller computes `cartpoleNet` on `certBox`, and the idealised cart-pole model steps under
the resulting force (`h = 1/32 s`), then for all time `k`:
  1. `V(S k) <= 107374` (forward invariance),
  2. `V(S k) <= 1073 + (31/32)^k * (V(S 0) - 1073)` (geometric Lyapunov decay to `< 1%` of `c`),
  3. `InSafeBox R (S k)` (explicit bounded physical state),
  4. `InBox certBox (X k)` (sensor reading stays inside `CartPoleBytecode.certBox`),
  5. `U k = cartpoleNet (X k) ∧ -4194304 <= rawNet (X k) ∧ rawNet (X k) <= 4194304 ∧ -4194304 <= U k ∧ U k <= 4194304` (both pre-clamp and clamped actuator outputs stay within ±4). -/
theorem cartpole_closed_loop_safe (R : OrdRing) (hNontriv : ¬ R.le R.toCSemi.one R.toCSemi.zero)
    (S : Nat → State4 R) (X : Nat → In4) (U : Nat → Int)
    (hInit : R.le (cartpoleEnergy R (S 0)) (R.toCSemi.ofNat CARTPOLE_C))
    (hSensor : ∀ k, SensorQuantized R (S k) (X k))
    (hCtrl : ∀ k, InBox certBox (X k) → U k = cartpoleNet (X k))
    (hDyn : ∀ k, S (k + 1) = cartpoleStep R (S k) (toPhys R (U k))) :
    ∀ k,
      R.le (cartpoleEnergy R (S k)) (R.toCSemi.ofNat CARTPOLE_C) ∧
      R.le (cartpoleEnergy R (S k))
        (R.toCSemi.add (R.toCSemi.ofNat CARTPOLE_EPS)
          (R.toCSemi.mul (rpow R (decayRate R) k)
            (subR R (cartpoleEnergy R (S 0)) (R.toCSemi.ofNat CARTPOLE_EPS)))) ∧
      InSafeBox R (S k) ∧
      InBox certBox (X k) ∧
      U k = cartpoleNet (X k) ∧
      -U_CLAMP ≤ rawNet (X k) ∧ rawNet (X k) ≤ U_CLAMP ∧
      -U_CLAMP ≤ U k ∧ U k ≤ U_CLAMP := by
  sorry

/-! ### Part 4: Concrete `Rat` specialization (zero-Mathlib, directly composable with `OPEN-1` `Core64`) -/

abbrev State4Rat := Rat × Rat × Rat × Rat

def cartpoleStepRat (s : State4Rat) (u : Rat) : State4Rat :=
  cartpoleStep ratOrdRing s u

def cartpoleEnergyRat (s : State4Rat) : Rat :=
  cartpoleEnergy ratOrdRing s

def SensorQuantizedRat (s : State4Rat) (x : In4) : Prop :=
  SensorQuantized ratOrdRing s x

def InSafeBoxRat (s : State4Rat) : Prop :=
  InSafeBox ratOrdRing s

theorem exists_sensorQuantized_rat (s : State4Rat) : ∃ x : In4, SensorQuantizedRat s x := by
  sorry

theorem cartpole_closed_loop_safe_rat
    (S : Nat → State4Rat) (X : Nat → In4) (U : Nat → Int)
    (hInit : cartpoleEnergyRat (S 0) ≤ (CARTPOLE_C : Rat))
    (hSensor : ∀ k, SensorQuantizedRat (S k) (X k))
    (hCtrl : ∀ k, InBox certBox (X k) → U k = cartpoleNet (X k))
    (hDyn : ∀ k, S (k + 1) = cartpoleStepRat (S k) ((U k : Rat) / (2 ^ 20 : Rat))) :
    ∀ k,
      cartpoleEnergyRat (S k) ≤ (CARTPOLE_C : Rat) ∧
      cartpoleEnergyRat (S k) ≤ (CARTPOLE_EPS : Rat) + ((31 : Rat) / 32) ^ k * (cartpoleEnergyRat (S 0) - (CARTPOLE_EPS : Rat)) ∧
      InSafeBoxRat (S k) ∧
      InBox certBox (X k) ∧
      U k = cartpoleNet (X k) ∧
      -U_CLAMP ≤ rawNet (X k) ∧ rawNet (X k) ≤ U_CLAMP ∧
      -U_CLAMP ≤ U k ∧ U k ≤ U_CLAMP := by
  sorry

/-! ### Part 5: Non-trivial witness & passive `u = 0` negative control -/

def floorSensorRat (s : State4Rat) : In4 :=
  (Rat.floor (s.1 * (2 ^ 20 : Rat)),
   Rat.floor (s.2.1 * (2 ^ 20 : Rat)),
   Rat.floor (s.2.2.1 * (2 ^ 20 : Rat)),
   Rat.floor (s.2.2.2 * (2 ^ 20 : Rat)))

def flightState0Rat : State4Rat :=
  ((xInit.1 : Rat) / (2 ^ 20 : Rat),
   (xInit.2.1 : Rat) / (2 ^ 20 : Rat),
   (xInit.2.2.1 : Rat) / (2 ^ 20 : Rat),
   (xInit.2.2.2 : Rat) / (2 ^ 20 : Rat))

def flightTrajRat : Nat → State4Rat
  | 0 => flightState0Rat
  | k + 1 =>
    let s := flightTrajRat k
    let u := cartpoleNet (floorSensorRat s)
    cartpoleStepRat s ((u : Rat) / (2 ^ 20 : Rat))

/-- Non-trivial witness: the committed flight initial state `xInit` lies strictly inside `{V <= c}`,
all hypotheses of `cartpole_closed_loop_safe_rat` hold for `flightTrajRat`, and `u_0 = 101132 != 0`. -/
theorem cartpole_flight_witness_rat :
    cartpoleEnergyRat (flightTrajRat 0) ≤ (CARTPOLE_C : Rat) ∧
    (∀ k, SensorQuantizedRat (flightTrajRat k) (floorSensorRat (flightTrajRat k))) ∧
    cartpoleNet (floorSensorRat (flightTrajRat 0)) = 101132 ∧
    (∀ k, cartpoleEnergyRat (flightTrajRat k) ≤ (CARTPOLE_C : Rat) ∧ InSafeBoxRat (flightTrajRat k)) := by
  sorry

/-- Negative control: with passive `u = 0`, the tilting state `(0, 0, 7/128, 0)` starts inside
`{V <= 107374}` (`V = 100352`) and leaves `{V <= 107374}` in one step (`V > 126182`). -/
def tiltStateRat : State4Rat := (0, 0, (7 : Rat) / 128, 0)

theorem cartpole_passive_u0_escapes_rat :
    cartpoleEnergyRat tiltStateRat ≤ (CARTPOLE_C : Rat) ∧
    (CARTPOLE_C : Rat) < cartpoleEnergyRat (cartpoleStepRat tiltStateRat 0) := by
  sorry

end CartPoleClosedLoop
