import Init

/-! Wave 3 Neural Control Core — Pure CIC_0 Q4.11 CROWN, transverse-tube forward invariance, and partition checker. -/

namespace Wave3KernelReplay

set_option maxRecDepth 65536
set_option maxHeartbeats 16000000

def qScale : Int := 1048576
def qScaleNat : Nat := 1048576
def qWeightStep : Int := 512
def qWeightStepNat : Nat := 512
def q2 : Int := 1099511627776
def q3 : Int := 1152921504606846976
def q2Nat : Nat := 1099511627776
def q3Nat : Nat := 1152921504606846976
def q4Nat : Nat := Nat.mul q2Nat q2Nat
def q6Nat : Nat := Nat.mul q3Nat q3Nat
def dtQ20 : Int := 41943
def uClipQ20 : Int := 4718592
def sliceLoQ20 : Int := (-996147 : Int)
def sliceHiQ20 : Int := 996147
def transRadMaxQ20 : Int := 15729
def preregRhoQ20 : Int := 1032192
def preregGammaCbfQ20 : Int := 131072
def preregEtaClfQ20 : Int := 512
def preregEtaCbfQ20 : Int := 512
def preregRhoTransQ20 : Int := 996147
def preregTauTransQ20 : Int := 44
def preregEtaTransQ3 : Int := 1099511627776

def zNeg : Int → Int
  | Int.ofNat 0 => Int.ofNat 0
  | Int.ofNat (n + 1) => Int.negSucc n
  | Int.negSucc n => Int.ofNat (n + 1)

def zSubNat (m n : Nat) : Int :=
  match Nat.ble n m with
  | true => Int.ofNat (Nat.sub m n)
  | false => Int.negSucc (Nat.sub (Nat.sub n m) 1)

def zAdd (a b : Int) : Int :=
  match a with
  | Int.ofNat 0 => b
  | Int.ofNat m =>
    match b with
    | Int.ofNat 0 => a
    | Int.ofNat n => Int.ofNat (Nat.add m n)
    | Int.negSucc n => zSubNat m (Nat.add n 1)
  | Int.negSucc m =>
    match b with
    | Int.ofNat 0 => a
    | Int.ofNat n => zSubNat n (Nat.add m 1)
    | Int.negSucc n => Int.negSucc (Nat.add (Nat.add m n) 1)

def zSub (a b : Int) : Int := zAdd a (zNeg b)

def zMul (a b : Int) : Int :=
  match a with
  | Int.ofNat 0 => Int.ofNat 0
  | Int.ofNat m =>
    match b with
    | Int.ofNat 0 => Int.ofNat 0
    | Int.ofNat n => Int.ofNat (Nat.mul m n)
    | Int.negSucc n => Int.negSucc (Nat.sub (Nat.mul m (Nat.add n 1)) 1)
  | Int.negSucc m =>
    match b with
    | Int.ofNat 0 => Int.ofNat 0
    | Int.ofNat n => Int.negSucc (Nat.sub (Nat.mul (Nat.add m 1) n) 1)
    | Int.negSucc n => Int.ofNat (Nat.mul (Nat.add m 1) (Nat.add n 1))

def zIsZero : Int → Bool
  | Int.ofNat 0 => true
  | Int.ofNat (_ + 1) => false
  | Int.negSucc _ => false

def zEq (a b : Int) : Bool :=
  match a with
  | Int.ofNat m =>
    match b with
    | Int.ofNat n => Nat.beq m n
    | Int.negSucc _ => false
  | Int.negSucc m =>
    match b with
    | Int.ofNat _ => false
    | Int.negSucc n => Nat.beq m n

def zLe (a b : Int) : Bool :=
  match a with
  | Int.ofNat m =>
    match b with
    | Int.ofNat n => Nat.ble m n
    | Int.negSucc _ => false
  | Int.negSucc m =>
    match b with
    | Int.ofNat _ => true
    | Int.negSucc n => Nat.ble n m

def zLt (a b : Int) : Bool :=
  match a with
  | Int.ofNat m =>
    match b with
    | Int.ofNat n => Nat.ble (Nat.add m 1) n
    | Int.negSucc _ => false
  | Int.negSucc m =>
    match b with
    | Int.ofNat _ => true
    | Int.negSucc n => Nat.ble (Nat.add n 1) m

def zAbs : Int → Int
  | Int.ofNat n => Int.ofNat n
  | Int.negSucc n => Int.ofNat (Nat.add n 1)

def bcond {α : Type} (c : Bool) (t f : α) : α :=
  match c with | true => t | false => f

def zMax (a b : Int) : Int := bcond (zLe a b) b a
def zMin (a b : Int) : Int := bcond (zLe a b) a b

def zDivFloor (a : Int) (s : Nat) : Int :=
  match a with
  | Int.ofNat n => Int.ofNat (Nat.div n s)
  | Int.negSucc n => Int.negSucc (Nat.div n s)

def zDivCeil (a : Int) (s : Nat) : Int :=
  zDivFloor (zAdd a (Int.ofNat (Nat.sub s 1))) s

def zModZero (a : Int) (s : Nat) : Bool :=
  match a with
  | Int.ofNat n => Nat.beq (Nat.mod n s) 0
  | Int.negSucc n => Nat.beq (Nat.mod (Nat.add n 1) s) 0

def isQ411 (w : Int) : Bool :=
  zModZero w qWeightStepNat && zLe (zNeg (zMul 32768 qWeightStep)) w && zLe w (zMul 32767 qWeightStep)

def listMap {α β : Type} (f : α → β) : List α → List β
  | [] => []
  | x :: xs => f x :: listMap f xs

def listAppend {α : Type} : List α → List α → List α
  | [], ys => ys
  | x :: xs, ys => x :: listAppend xs ys

def flattenShards {α : Type} : List (List α) → List α
  | [] => []
  | s :: rest => listAppend s (flattenShards rest)

def listAll {α : Type} (p : α → Bool) : List α → Bool
  | [] => true
  | x :: xs => match p x with | true => listAll p xs | false => false

theorem listAll_cons_step {α : Type} (p : α → Bool) (xs : List α) (hxs : listAll p xs = true) :
    ∀ (b : Bool), b = true → (match b with | true => listAll p xs | false => false) = true
  | true, _ => hxs
  | false, hf => Bool.noConfusion hf

theorem listAll_cons {α : Type} (p : α → Bool) (x : α) (xs : List α) (hx : p x = true) (hxs : listAll p xs = true) :
    listAll p (x :: xs) = true := listAll_cons_step p xs hxs (p x) hx

theorem listAll_append_step {α : Type} (p : α → Bool) (xs ys : List α) (ih : listAll p xs = true → listAll p (listAppend xs ys) = true) :
    ∀ (b : Bool), (match b with | true => listAll p xs | false => false) = true →
    (match b with | true => listAll p (listAppend xs ys) | false => false) = true
  | true, hxs => ih hxs
  | false, hf => Bool.noConfusion hf

theorem listAll_append {α : Type} (p : α → Bool) :
    ∀ (xs ys : List α), listAll p xs = true → listAll p ys = true → listAll p (listAppend xs ys) = true
  | [], _, _, hy => hy
  | x :: xs, ys, hxy, hy => listAll_append_step p xs ys (fun hxs => listAll_append p xs ys hxs hy) (p x) hxy

def listLenAcc {α : Type} : List α → Nat → Nat
  | [], acc => acc
  | _ :: xs, acc => listLenAcc xs (Nat.add acc 1)

def listLen {α : Type} (xs : List α) : Nat := listLenAcc xs 0

def listGetI : List Int → Nat → Int
  | [], _ => 0
  | x :: tl, n => match n with | 0 => x | k + 1 => listGetI tl k

def listGetRow : List (List Int) → Nat → List Int
  | [], _ => []
  | r :: tl, n => match n with | 0 => r | k + 1 => listGetRow tl k

def zipWith2 {α β γ : Type} (f : α → β → γ) : List α → List β → List γ
  | [], _ => []
  | a :: as, bs => match bs with | [] => [] | b :: bs' => f a b :: zipWith2 f as bs'

def zipWith3 {α β γ δ : Type} (f : α → β → γ → δ) : List α → List β → List γ → List δ
  | [], _, _ => []
  | a :: as, bs, cs =>
    match bs with
    | [] => []
    | b :: bs' =>
      match cs with
      | [] => []
      | c :: cs' => f a b c :: zipWith3 f as bs' cs'

def sumIAcc : List Int → Int → Int
  | [], acc => acc
  | x :: xs, acc => sumIAcc xs (zAdd acc x)

def sumI (xs : List Int) : Int := sumIAcc xs 0

def dotIAcc : List Int → List Int → Int → Int
  | [], _, acc => acc
  | a :: as, bs, acc =>
    match bs with
    | [] => acc
    | b :: bs' =>
      match zIsZero a with
      | true => dotIAcc as bs' acc
      | false =>
        match zIsZero b with
        | true => dotIAcc as bs' acc
        | false => dotIAcc as bs' (zAdd acc (zMul a b))

def dotI (a b : List Int) : Int := dotIAcc a b 0

def dotAbsIAcc : List Int → List Int → Int → Int
  | [], _, acc => acc
  | a :: as, bs, acc =>
    match bs with
    | [] => acc
    | b :: bs' =>
      match zIsZero a with
      | true => dotAbsIAcc as bs' acc
      | false =>
        match zIsZero b with
        | true => dotAbsIAcc as bs' acc
        | false => dotAbsIAcc as bs' (zAdd acc (zMul (zAbs a) b))

def dotAbsI (a b : List Int) : Int := dotAbsIAcc a b 0

def dotAbsSkip2Acc (s1 s2 : Nat) : List Int → List Int → Nat → Int → Int
  | [], _, _, acc => acc
  | a :: as, bs, i, acc =>
    match bs with
    | [] => acc
    | b :: bs' =>
      match Nat.beq i s1 || Nat.beq i s2 with
      | true => dotAbsSkip2Acc s1 s2 as bs' (Nat.add i 1) acc
      | false =>
        match zIsZero a with
        | true => dotAbsSkip2Acc s1 s2 as bs' (Nat.add i 1) acc
        | false => dotAbsSkip2Acc s1 s2 as bs' (Nat.add i 1) (zAdd acc (zMul (zAbs a) b))

def scaleAddVec (fac : Int) (src dst : List Int) : List Int :=
  match zIsZero fac with
  | true => dst
  | false => zipWith2 (fun s d => match zIsZero s with | true => d | false => zAdd d (zMul fac s)) src dst

def zerosI : Nat → List Int
  | 0 => []
  | n + 1 => 0 :: zerosI n

structure MlpSpec where
  inDim : Nat
  hidDim : Nat
  outDim : Nat
  w1 : List (List Int)
  b1 : List Int
  w2 : List (List Int)
  b2 : List Int

structure PlantSpec where
  dim : Nat
  actDim : Nat
  isCube : Bool
  kQ : Int
  kNl : Int
  omegaNl : Int
  kV : Int
  kCpl : Int
  cplShift : Nat
  bU : Int
  pQQ : Int
  pQV : Int
  pVV : Int
  rSafeSq : Int
  vBallMax : Int
  rho : Int
  gammaCbf : Int
  etaClf : Int
  etaCbf : Int
  transRadQ : Int
  transRadV : Int
  rhoTrans : Int
  tauTrans : Int
  etaTransQ3 : Int
  ctrl : MlpSpec
  clfRes : MlpSpec
  cbfRes : MlpSpec

structure LeafBox where
  x0 : Int
  x1 : Int
  y0 : Int
  y1 : Int
  kind : Nat

def allQ411List (xs : List Int) : Bool := listAll isQ411 xs
def allQ411Mat (m : List (List Int)) : Bool := listAll allQ411List m

def checkMlpValid (m : MlpSpec) (nonnegW2 zeroBias : Bool) : Bool :=
  Nat.beq (listLen m.w1) m.hidDim && Nat.beq (listLen m.b1) m.hidDim &&
  Nat.beq (listLen m.w2) m.outDim && Nat.beq (listLen m.b2) m.outDim &&
  listAll (fun r => Nat.beq (listLen r) m.inDim) m.w1 &&
  listAll (fun r => Nat.beq (listLen r) m.hidDim) m.w2 &&
  allQ411Mat m.w1 && allQ411List m.b1 && allQ411Mat m.w2 && allQ411List m.b2 &&
  bcond nonnegW2 (listAll (fun r => listAll (fun v => zLe 0 v) r) m.w2) true &&
  bcond zeroBias (listAll zIsZero m.b1 && listAll zIsZero m.b2) true

def checkPlantValid (sp : PlantSpec) : Bool :=
  let detP := zSub (zMul sp.pQQ sp.pVV) (zMul sp.pQV sp.pQV)
  Nat.beq sp.dim (Nat.mul 2 sp.actDim) &&
  isQ411 sp.pQQ && isQ411 sp.pQV && isQ411 sp.pVV &&
  zLt 0 sp.pQQ && zLt 0 sp.pVV && zLt 0 detP &&
  zEq sp.rho preregRhoQ20 && zEq sp.gammaCbf preregGammaCbfQ20 &&
  zEq sp.etaClf preregEtaClfQ20 && zEq sp.etaCbf preregEtaCbfQ20 &&
  zEq sp.rhoTrans preregRhoTransQ20 && zEq sp.tauTrans preregTauTransQ20 &&
  zEq sp.etaTransQ3 preregEtaTransQ3 &&
  zLt 0 sp.transRadQ && zLe sp.transRadQ transRadMaxQ20 &&
  zLt 0 sp.transRadV && zLe sp.transRadV transRadMaxQ20 &&
  zLe (zMul (zMul sp.pVV sp.tauTrans) q2) (zMul detP (zMul sp.transRadQ sp.transRadQ)) &&
  zLe (zMul (zMul sp.pQQ sp.tauTrans) q2) (zMul detP (zMul sp.transRadV sp.transRadV)) &&
  checkMlpValid sp.ctrl false false &&
  checkMlpValid sp.clfRes true true &&
  checkMlpValid sp.cbfRes false false

def boxLoHiGo (actDim : Nat) (rQ rV : Int) (lf : LeafBox) : Nat → Nat → List Int × List Int
  | 0, _ => ([], [])
  | n + 1, i =>
    let (ls, hs) := boxLoHiGo actDim rQ rV lf n (Nat.add i 1)
    let (l, h) :=
      match Nat.beq i 0 with
      | true => (lf.x0, lf.x1)
      | false =>
        match Nat.beq i actDim with
        | true => (lf.y0, lf.y1)
        | false =>
          match Nat.ble (Nat.add i 1) actDim with
          | true => (zNeg rQ, rQ)
          | false => (zNeg rV, rV)
    (l :: ls, h :: hs)

def boxLoHi (sp : PlantSpec) (lf : LeafBox) : List Int × List Int :=
  boxLoHiGo sp.actDim sp.transRadQ sp.transRadV lf sp.dim 0

def layer1PreGo : List Int → List Int → List Int → Int → Int → Int × Int
  | [], _, _, nl, nu => (zDivFloor nl qScaleNat, zDivCeil nu qScaleNat)
  | w :: rw, ls, hs, nl, nu =>
    match ls with
    | [] => (zDivFloor nl qScaleNat, zDivCeil nu qScaleNat)
    | l :: rl =>
      match hs with
      | [] => (zDivFloor nl qScaleNat, zDivCeil nu qScaleNat)
      | h :: rh =>
        match zIsZero w with
        | true => layer1PreGo rw rl rh nl nu
        | false =>
          match zLe 0 w with
          | true => layer1PreGo rw rl rh (zAdd nl (zMul w l)) (zAdd nu (zMul w h))
          | false => layer1PreGo rw rl rh (zAdd nl (zMul w h)) (zAdd nu (zMul w l))

def layer1Pre (row lo hi : List Int) (b : Int) : Int × Int :=
  let bs := zMul b qScale
  layer1PreGo row lo hi bs bs

def reluRelax (l1 u1 : Int) : Int × Int :=
  match zLe 0 l1 with
  | true => (qScale, 0)
  | false =>
    match zLe u1 0 with
    | true => (0, 0)
    | false =>
      let denom := zSub u1 l1
      let denomNat := match denom with | Int.ofNat n => n | Int.negSucc _ => 1
      let lu := zDivFloor (zMul u1 qScale) denomNat
      let ou1 := zDivCeil (zMul (zNeg lu) l1) qScaleNat
      let ou2 := zDivCeil (zMul u1 (zSub qScale lu)) qScaleNat
      (lu, zMax ou1 ou2)

def crownAccum : List Int → List (List Int) → List Int → List (Int × Int) → List Int → Int → Int → List Int × Int × Int
  | [], _, _, _, aV, cL, cU => (aV, cL, cU)
  | w2 :: wt, w1s, b1s, rs, aV, cL, cU =>
    match w1s with
    | [] => (aV, cL, cU)
    | w1r :: w1t =>
      match b1s with
      | [] => (aV, cL, cU)
      | b1j :: b1t =>
        match rs with
        | [] => (aV, cL, cU)
        | (lj, ouj) :: rt =>
          match zIsZero w2 with
          | true => crownAccum wt w1t b1t rt aV cL cU
          | false =>
            let wl := zMul w2 lj
            let aV' := scaleAddVec wl w1r aV
            let baseC := zMul (zMul wl qScale) b1j
            let offC := zMul w2 (zMul q2 ouj)
            match zLt 0 w2 with
            | true => crownAccum wt w1t b1t rt aV' (zAdd cL baseC) (zAdd cU (zAdd baseC offC))
            | false => crownAccum wt w1t b1t rt aV' (zAdd cL (zAdd baseC offC)) (zAdd cU baseC)

def crownConcrLoHiAcc : List Int → List Int → List Int → Int → Int → Int × Int
  | [], _, _, accL, accU => (accL, accU)
  | a :: at_, ls, hs, accL, accU =>
    match ls with
    | [] => (accL, accU)
    | l :: lt =>
      match hs with
      | [] => (accL, accU)
      | h :: ht =>
        match zIsZero a with
        | true => crownConcrLoHiAcc at_ lt ht accL accU
        | false =>
          match zLe 0 a with
          | true => crownConcrLoHiAcc at_ lt ht (zAdd accL (zMul a l)) (zAdd accU (zMul a h))
          | false => crownConcrLoHiAcc at_ lt ht (zAdd accL (zMul a h)) (zAdd accU (zMul a l))

def crownErrAcc : List Int → List Int → List Int → Int → Int
  | [], _, _, acc => acc
  | a :: at_, ams, rs, acc =>
    match ams with
    | [] => acc
    | am :: amt =>
      match rs with
      | [] => acc
      | r :: rt =>
        let d := zSub a (zMul am q2)
        match zIsZero d with
        | true => crownErrAcc at_ amt rt acc
        | false => crownErrAcc at_ amt rt (zAdd acc (zMul (zAbs d) r))

def crownEvalOut (m : MlpSpec) (lo hi xc rad : List Int) (rels : List (Int × Int)) : List (List Int) → List Int → List Int × List (List Int) × List Int × List Int × List Int
  | [], _ => ([], [], [], [], [])
  | w2Row :: w2Tl, b2s =>
    match b2s with
    | [] => ([], [], [], [], [])
    | b2k :: b2Tl =>
      let z := zerosI m.inDim
      let b2q3 := zMul b2k q3
      let (aV, cL, cU) := crownAccum w2Row m.w1 m.b1 rels z b2q3 b2q3
      let (loNum, hiNum) := crownConcrLoHiAcc aV lo hi cL cU
      let uLo := zDivFloor loNum q3Nat
      let uHi := zDivCeil hiNum q3Nat
      let dotA := dotI aV xc
      let u0 := zAdd cU dotA
      let l0 := zAdd cL dotA
      let uc := zDivFloor (zAdd u0 l0) (Nat.mul 2 q3Nat)
      let aMid := listMap (fun a => zDivFloor a q2Nat) aV
      let ucQ3 := zMul uc q3
      let errRem := crownErrAcc aV aMid rad 0
      let errU := zAdd (zAbs (zSub u0 ucQ3)) errRem
      let errL := zAdd (zAbs (zSub ucQ3 l0)) errRem
      let ek := zAdd (zDivCeil (zMax errU errL) q3Nat) 1
      let (ucs, aus, eus, ulos, uhis) := crownEvalOut m lo hi xc rad rels w2Tl b2Tl
      (uc :: ucs, aMid :: aus, ek :: eus, uLo :: ulos, uHi :: uhis)

def crownMlp (m : MlpSpec) (lo hi : List Int) : List Int × List (List Int) × List Int × List Int × List Int :=
  let xc := zipWith2 (fun l h => zDivFloor (zAdd l h) 2) lo hi
  let rad := zipWith3 (fun c l h => zMax (zSub c l) (zSub h c)) xc lo hi
  let rels := zipWith2 (fun row b => let (l1, u1) := layer1Pre row lo hi b; reluRelax l1 u1) m.w1 m.b1
  crownEvalOut m lo hi xc rad rels m.w2 m.b2

def crownScalarBounds (m : MlpSpec) (lo hi : List Int) : Int × Int :=
  let rels := zipWith2 (fun row b => let (l1, u1) := layer1Pre row lo hi b; reluRelax l1 u1) m.w1 m.b1
  let w2Row := listGetRow m.w2 0
  let b2k := listGetI m.b2 0
  let b2q3 := zMul b2k q3
  let (aV, cL, cU) := crownAccum w2Row m.w1 m.b1 rels (zerosI m.inDim) b2q3 b2q3
  let (loNum, hiNum) := crownConcrLoHiAcc aV lo hi cL cU
  (zDivFloor loNum q3Nat, zDivCeil hiNum q3Nat)

def ibpMlp (m : MlpSpec) (lo hi : List Int) : List Int × List Int :=
  let hs := zipWith2 (fun row b => let (l1, u1) := layer1Pre row lo hi b; (zMax 0 l1, zMax 0 u1)) m.w1 m.b1
  let hLo := listMap Prod.fst hs
  let hHi := listMap Prod.snd hs
  let outs := zipWith2 (fun row b => layer1Pre row hLo hHi b) m.w2 m.b2
  (listMap Prod.fst outs, listMap Prod.snd outs)

def nlCoordEnc (isCube : Bool) (omega c r : Int) : Int × Int × Int :=
  match isCube with
  | true =>
    let c2 := zMul c c
    let f0 := zDivFloor (zMul c2 c) q2Nat
    let sl := zDivFloor (zMul 3 c2) qScaleNat
    let ac := zAbs c
    let r2 := zMul r r
    let rem := zDivCeil (zAdd (zMul (zMul 3 ac) r2) (zMul r2 r)) q2Nat
    (f0, sl, zAdd (zAdd rem 2) (zDivCeil r qScaleNat))
  | false =>
    let tc := zDivFloor (zMul omega c) qScaleNat
    let rt := zAdd (zDivCeil (zMul omega r) qScaleNat) 1
    let atc := zAbs tc
    let tc2 := zMul tc tc
    let tc3 := zMul tc2 tc
    let tc4 := zMul tc2 tc2
    let tc5 := zMul tc4 tc
    let sinC := zAdd (zSub tc (zDivFloor tc3 (Nat.mul 6 q2Nat))) (zDivFloor tc5 (Nat.mul 120 q4Nat))
    let cosC := zAdd (zSub qScale (zDivFloor tc2 (Nat.mul 2 qScaleNat))) (zDivFloor tc4 (Nat.mul 24 q3Nat))
    let sl := zDivFloor (zMul omega cosC) qScaleNat
    let atc3 := zMul (zMul atc atc) atc
    let atc6 := zMul atc3 atc3
    let atc7 := zMul atc6 atc
    let eSin := zAdd (zDivCeil atc7 (Nat.mul 5040 q6Nat)) 2
    let eCos := zAdd (zDivCeil (zMul atc6 rt) (Nat.mul 720 q6Nat)) (zDivCeil (zMul 2 rt) qScaleNat)
    let eLag := zAdd (zDivCeil (zMul rt rt) (Nat.mul 2 qScaleNat)) 1
    (sinC, sl, zAdd (zAdd (zAdd (zAdd eSin eCos) eLag) 2) (zDivCeil r qScaleNat))

def clampCtrl (uc : Int) (au : List Int) (eu ulo uhi : Int) (dim : Nat) : Int × List Int × Int :=
  match zLe uhi uClipQ20 && zLe (zNeg uClipQ20) ulo with
  | true => (uc, au, eu)
  | false =>
    let clLo := zMax (zNeg uClipQ20) (zMin uClipQ20 ulo)
    let clHi := zMax (zNeg uClipQ20) (zMin uClipQ20 uhi)
    let mid := zDivFloor (zAdd clLo clHi) 2
    (mid, zerosI dim, zAdd (zMax (zSub mid clLo) (zSub clHi mid)) 1)

def clampCtrlList (dim : Nat) : List Int → List (List Int) → List Int → List Int → List Int → List Int × List (List Int) × List Int
  | [], _, _, _, _ => ([], [], [])
  | x :: xt, b, c, d, e =>
    match b with
    | [] => ([], [], [])
    | y :: yt =>
      match c with
      | [] => ([], [], [])
      | z :: zt =>
        match d with
        | [] => ([], [], [])
        | u :: ut =>
          match e with
          | [] => ([], [], [])
          | v :: vt =>
            let (x', y', z') := clampCtrl x y z u v dim
            let (rx, ry, rz) := clampCtrlList dim xt yt zt ut vt
            (x' :: rx, y' :: ry, z' :: rz)

def mkQRow (k actDim : Nat) : Nat → Nat → List Int
  | 0, _ => []
  | r + 1, i => bcond (Nat.beq i k) qScale (bcond (Nat.beq i (Nat.add actDim k)) dtQ20 0) :: mkQRow k actDim r (Nat.add i 1)

def buildQRows (sp : PlantSpec) (xc : List Int) : Nat → Nat → List Int × List (List Int) × List Int
  | 0, _ => ([], [], [])
  | n + 1, k =>
    let ck := zAdd (listGetI xc k) (zDivFloor (zMul dtQ20 (listGetI xc (Nat.add sp.actDim k))) qScaleNat)
    let (cs, js, es) := buildQRows sp xc n (Nat.add k 1)
    (ck :: cs, mkQRow k sp.actDim sp.dim 0 :: js, 1 :: es)

def mkVRow (sp : PlantSpec) (k cplIdx : Nat) (nlSl : Int) : Nat → Nat → List Int → List Int
  | 0, _, _ => []
  | r + 1, i, auRem =>
    let aui := match auRem with | x :: _ => x | [] => 0
    let auTl := match auRem with | _ :: tl => tl | [] => []
    let a0 := bcond (Nat.beq i k) (zAdd sp.kQ nlSl) 0
    let a1 := bcond (Nat.beq i (Nat.add sp.actDim k)) sp.kV 0
    let a2 := bcond (Nat.beq i cplIdx) sp.kCpl 0
    let a3 := bcond (zIsZero aui) 0 (zDivFloor (zMul sp.bU aui) qScaleNat)
    let s := zAdd (zAdd a0 a1) (zAdd a2 a3)
    let val := zAdd (bcond (zIsZero s) 0 (zDivFloor (zMul dtQ20 s) qScaleNat)) (bcond (Nat.beq i (Nat.add sp.actDim k)) qScale 0)
    val :: mkVRow sp k cplIdx nlSl r (Nat.add i 1) auTl

def buildVRows (sp : PlantSpec) (xc rad uC eU : List Int) (aU : List (List Int)) (jRound : Int) : Nat → Nat → List Int × List (List Int) × List Int
  | 0, _ => ([], [], [])
  | n + 1, k =>
    let qk := listGetI xc k
    let vk := listGetI xc (Nat.add sp.actDim k)
    let rk := listGetI rad k
    let (f0, fSl, fErr) := nlCoordEnc sp.isCube sp.omegaNl qk rk
    let cplIdx := Nat.mod (Nat.sub (Nat.add k sp.actDim) sp.cplShift) sp.actDim
    let uck := listGetI uC k
    let euk := listGetI eU k
    let auk := listGetRow aU k
    let accNum := zAdd (zAdd (zMul sp.kQ qk) (zMul sp.kNl f0)) (zAdd (zMul sp.kV vk) (zAdd (zMul sp.kCpl (listGetI xc cplIdx)) (zMul sp.bU uck)))
    let ck := zAdd vk (zDivFloor (zMul dtQ20 (zDivFloor accNum qScaleNat)) qScaleNat)
    let nlSl := zDivFloor (zMul sp.kNl fSl) qScaleNat
    let accErr := zAdd (zAdd (zDivCeil (zMul sp.kNl fErr) qScaleNat) (zDivCeil (zMul sp.bU euk) qScaleNat)) (zAdd 2 (zDivCeil rk qScaleNat))
    let ek := zAdd (zAdd (zDivCeil (zMul dtQ20 accErr) qScaleNat) (zDivCeil jRound qScaleNat)) 2
    let (cs, js, es) := buildVRows sp xc rad uC eU aU jRound n (Nat.add k 1)
    (ck :: cs, mkVRow sp k cplIdx nlSl sp.dim 0 auk :: js, ek :: es)

def closedLoopStep (sp : PlantSpec) (lo hi : List Int) (useIbp : Bool) : List Int × List (List Int) × List Int :=
  let xc := zipWith2 (fun l h => zDivFloor (zAdd l h) 2) lo hi
  let rad := zipWith3 (fun c l h => zMax (zSub c l) (zSub h c)) xc lo hi
  let (uC, aU, eU) :=
    match useIbp with
    | true =>
      let (ulos, uhis) := ibpMlp sp.ctrl lo hi
      let trips := zipWith2 (fun ul uh =>
        let clLo := zMax (zNeg uClipQ20) (zMin uClipQ20 ul)
        let clHi := zMax (zNeg uClipQ20) (zMin uClipQ20 uh)
        let mid := zDivFloor (zAdd clLo clHi) 2
        (mid, zerosI sp.dim, zAdd (zMax (zSub mid clLo) (zSub clHi mid)) 1)) ulos uhis
      (listMap (fun t => t.1) trips, listMap (fun t => t.2.1) trips, listMap (fun t => t.2.2) trips)
    | false =>
      let (ucs0, aus0, eus0, ulos0, uhis0) := crownMlp sp.ctrl lo hi
      clampCtrlList sp.dim ucs0 aus0 eus0 ulos0 uhis0
  let jRound := zMul 2 (sumI rad)
  let (cQ, jQ, eQ) := buildQRows sp xc sp.actDim 0
  let (cV, jV, eV) := buildVRows sp xc rad uC eU aU jRound sp.actDim 0
  (listAppend cQ cV, listAppend jQ jV, listAppend eQ eV)

def quadBoxBoundsGo (sp : PlantSpec) (lo hi : List Int) (det : Int) (pVVNat pQQNat : Nat) : Nat → Nat → Int → Int → Int × Int
  | 0, _, loS, hiS => (zDivFloor loS q2Nat, zDivCeil hiS q2Nat)
  | n + 1, k, loS, hiS =>
    let ql := listGetI lo k
    let qh := listGetI hi k
    let vl := listGetI lo (Nat.add sp.actDim k)
    let vh := listGetI hi (Nat.add sp.actDim k)
    let pql2 := zMul sp.pQQ (zMul ql ql)
    let pqh2 := zMul sp.pQQ (zMul qh qh)
    let pvl2 := zMul sp.pVV (zMul vl vl)
    let pvh2 := zMul sp.pVV (zMul vh vh)
    let pqv2 := zMul 2 sp.pQV
    let v1 := zAdd (zAdd pql2 (zMul pqv2 (zMul ql vl))) pvl2
    let v2 := zAdd (zAdd pql2 (zMul pqv2 (zMul ql vh))) pvh2
    let v3 := zAdd (zAdd pqh2 (zMul pqv2 (zMul qh vl))) pvl2
    let v4 := zAdd (zAdd pqh2 (zMul pqv2 (zMul qh vh))) pvh2
    let mx := zMax (zMax v1 v2) (zMax v3 v4)
    let mn := zMin (zMin v1 v2) (zMin v3 v4)
    let qm := bcond (zLt 0 ql) ql (bcond (zLt qh 0) (zNeg qh) 0)
    let vm := bcond (zLt 0 vl) vl (bcond (zLt vh 0) (zNeg vh) 0)
    let lbQ := zDivFloor (zMul det (zMul qm qm)) pVVNat
    let lbV := zDivFloor (zMul det (zMul vm vm)) pQQNat
    let cLo0 := zMax 0 (zMax lbQ lbV)
    let sameSign := zLe 0 sp.pQV && ((zLe 0 ql && zLe 0 vl) || (zLe qh 0 && zLe vh 0))
    let cLo := bcond sameSign (zMax cLo0 mn) cLo0
    quadBoxBoundsGo sp lo hi det pVVNat pQQNat n (Nat.add k 1) (zAdd loS cLo) (zAdd hiS mx)

def quadBoxBounds (sp : PlantSpec) (lo hi : List Int) : Int × Int :=
  let det := zSub (zMul sp.pQQ sp.pVV) (zMul sp.pQV sp.pQV)
  let pVVNat := match sp.pVV with | Int.ofNat n => n | Int.negSucc _ => 1
  let pQQNat := match sp.pQQ with | Int.ofNat n => n | Int.negSucc _ => 1
  quadBoxBoundsGo sp lo hi det pVVNat pQQNat sp.actDim 0 0 0

def mulPGoQ (sp : PlantSpec) (vec : List Int) : Nat → Nat → List Int
  | 0, _ => []
  | n + 1, k => zAdd (zMul sp.pQQ (listGetI vec k)) (zMul sp.pQV (listGetI vec (Nat.add sp.actDim k))) :: mulPGoQ sp vec n (Nat.add k 1)

def mulPGoV (sp : PlantSpec) (vec : List Int) : Nat → Nat → List Int
  | 0, _ => []
  | n + 1, k => zAdd (zMul sp.pQV (listGetI vec k)) (zMul sp.pVV (listGetI vec (Nat.add sp.actDim k))) :: mulPGoV sp vec n (Nat.add k 1)

def mulP (sp : PlantSpec) (vec : List Int) : List Int :=
  listAppend (mulPGoQ sp vec sp.actDim 0) (mulPGoV sp vec sp.actDim 0)

def headCol : List (List Int) → List Int
  | [] => []
  | r :: rs =>
    match r with
    | [] => 0 :: headCol rs
    | x :: _ => x :: headCol rs

def tailRows : List (List Int) → List (List Int)
  | [] => []
  | r :: rs =>
    match r with
    | [] => [] :: tailRows rs
    | _ :: xs => xs :: tailRows rs

def transposeCols : Nat → List (List Int) → List (List Int)
  | 0, _ => []
  | n + 1, rs => headCol rs :: transposeCols n (tailRows rs)

def qDotV (m : Nat) (idx : Nat) (col : List Int) : Int :=
  match Nat.ble (Nat.add idx 1) m with
  | true => zMul qScale (listGetI col idx)
  | false => zMul dtQ20 (listGetI col (Nat.sub idx m))

def qDotQ (m : Nat) (i j : Nat) : Int :=
  match Nat.beq i j with
  | true =>
    match Nat.ble (Nat.add i 1) m with
    | true => zMul qScale qScale
    | false => zMul dtQ20 dtQ20
  | false =>
    match Nat.ble (Nat.add i 1) m && Nat.beq j (Nat.add i m) with
    | true => zMul qScale dtQ20
    | false => 0

def corrPEntryUpper (sp : PlantSpec) (i j : Nat) : Int :=
  bcond (Nat.beq i j) (bcond (Nat.ble (Nat.add i 1) sp.actDim) sp.pQQ sp.pVV)
    (bcond (Nat.ble (Nat.add i 1) sp.actDim && Nat.beq j (Nat.add i sp.actDim)) sp.pQV 0)

def corrLinLoop (m : Nat) (pcQ pcV : List Int) (rho1 rho2 : Int) : List (List Int) → List Int → List Int → Nat → Int → Int → Int → Int × Int × Int
  | [], _, _, _, lv, ld1, ld2 => (lv, ld1, ld2)
  | col :: restCols, pxs, rads, i, lv, ld1, ld2 =>
    match pxs with
    | [] => (lv, ld1, ld2)
    | pxi :: pt =>
      match rads with
      | [] => (lv, ld1, ld2)
      | ri :: rt =>
        let cpj := zAdd (qDotV m i pcQ) (dotI pcV col)
        let lv' := zAdd lv (zMul (zAbs (zMul 2 cpj)) ri)
        let ld1' := zAdd ld1 (zMul (zAbs (zMul 2 (zSub cpj (zMul rho1 pxi)))) ri)
        let ld2' := zAdd ld2 (zMul (zAbs (zMul 2 (zSub cpj (zMul rho2 pxi)))) ri)
        corrLinLoop m pcQ pcV rho1 rho2 restCols pt rt (Nat.add i 1) lv' ld1' ld2'

def corrQuadInner (sp : PlantSpec) (r1Q r2Q : Int) (i : Nat) (colI : List Int) (ri : Int) : List (List Int) → List Int → Nat → Int → Int → Int → Int × Int × Int
  | [], _, _, av, ad1, ad2 => (av, ad1, ad2)
  | colJ :: restCols, rads, j, av, ad1, ad2 =>
    match rads with
    | [] => (av, ad1, ad2)
    | rj :: rt =>
      let qvn := zAdd (zAdd (zMul sp.pQQ (qDotQ sp.actDim i j)) (zMul sp.pQV (zAdd (qDotV sp.actDim i colJ) (qDotV sp.actDim j colI)))) (zMul sp.pVV (dotI colI colJ))
      let pij := corrPEntryUpper sp i j
      let qd1 := zSub qvn (zMul r1Q pij)
      let qd2 := zSub qvn (zMul r2Q pij)
      let rr2 := zMul 2 (zMul ri rj)
      corrQuadInner sp r1Q r2Q i colI ri restCols rt (Nat.add j 1)
        (zAdd av (zMul (zAbs qvn) rr2))
        (zAdd ad1 (zMul (zAbs qd1) rr2))
        (zAdd ad2 (zMul (zAbs qd2) rr2))

def corrQuadOuter (sp : PlantSpec) (r1Q r2Q : Int) : List (List Int) → List Int → Nat → Int → Int → Int → Int × Int × Int
  | [], _, _, av, ad1, ad2 => (av, ad1, ad2)
  | colI :: restCols, rads, i, av, ad1, ad2 =>
    match rads with
    | [] => (av, ad1, ad2)
    | ri :: rt =>
      let qvn := zAdd (zAdd (zMul sp.pQQ (qDotQ sp.actDim i i)) (zMul sp.pQV (zMul 2 (qDotV sp.actDim i colI)))) (zMul sp.pVV (dotI colI colI))
      let pij := corrPEntryUpper sp i i
      let qd1 := zSub qvn (zMul r1Q pij)
      let qd2 := zSub qvn (zMul r2Q pij)
      let rr := zMul ri ri
      let av1 := bcond (zLt 0 qvn) (zAdd av (zMul qvn rr)) av
      let ad1_1 := bcond (zLt 0 qd1) (zAdd ad1 (zMul qd1 rr)) ad1
      let ad2_1 := bcond (zLt 0 qd2) (zAdd ad2 (zMul qd2 rr)) ad2
      let (av2, ad1_2, ad2_2) := corrQuadInner sp r1Q r2Q i colI ri restCols rt (Nat.add i 1) av1 ad1_1 ad2_1
      corrQuadOuter sp r1Q r2Q restCols rt (Nat.add i 1) av2 ad1_2 ad2_2

def listDrop {α : Type} : Nat → List α → List α
  | 0, xs => xs
  | _ + 1, [] => []
  | n + 1, _ :: xs => listDrop n xs

def corrErrLoop (actDim : Nat) (apq apqv apv : Int) (maxXlin eNext : List Int) : Nat → Nat → Int → Int
  | 0, _, acc => acc
  | n + 1, k, acc =>
    let mxq := listGetI maxXlin k
    let mxv := listGetI maxXlin (Nat.add actDim k)
    let eq := listGetI eNext k
    let ev := listGetI eNext (Nat.add actDim k)
    let tLin := zMul 2 (zAdd (zAdd (zMul (zMul apq mxq) eq) (zMul apqv (zAdd (zMul mxq ev) (zMul mxv eq)))) (zMul (zMul apv mxv) ev))
    let tQuad := zAdd (zAdd (zMul (zMul apq eq) eq) (zMul (zMul 2 apqv) (zMul eq ev))) (zMul (zMul apv ev) ev)
    corrErrLoop actDim apq apqv apv maxXlin eNext n (Nat.add k 1) (zAdd acc (zMul qScale (zAdd tLin tQuad)))

def corrQuadDiffPair (sp : PlantSpec) (xc rad cNext : List Int) (jMat : List (List Int)) (eNext : List Int) (rho1 rho2 : Int) : Int × Int × Int :=
  let pcQ := mulPGoQ sp cNext sp.actDim 0
  let pcV := mulPGoV sp cNext sp.actDim 0
  let pcNext := listAppend pcQ pcV
  let pxc := mulP sp xc
  let xcPxc := dotI xc pxc
  let cTermVn := zMul qScale (dotI cNext pcNext)
  let cTermD1 := zSub cTermVn (zMul rho1 xcPxc)
  let cTermD2 := zSub cTermVn (zMul rho2 xcPxc)
  let cols := transposeCols sp.dim (listDrop sp.actDim jMat)
  let (linVn, linD1, linD2) := corrLinLoop sp.actDim pcQ pcV rho1 rho2 cols pxc rad 0 0 0 0
  let (qVn5, qD15, qD25) := corrQuadOuter sp (zMul rho1 qScale) (zMul rho2 qScale) cols rad 0 0 0 0
  let maxXlin := zipWith2 (fun cm row => zAdd (zAbs cm) (zDivCeil (dotAbsI row rad) qScaleNat)) cNext jMat
  let errQ4 := corrErrLoop sp.actDim (zAbs sp.pQQ) (zAbs sp.pQV) (zAbs sp.pVV) maxXlin eNext sp.actDim 0 0
  let vnUb := zAdd (zDivCeil (zAdd (zAdd cTermVn linVn) errQ4) q3Nat) (zDivCeil qVn5 q4Nat)
  let d1Ub := zAdd (zDivCeil (zAdd (zAdd cTermD1 linD1) errQ4) q3Nat) (zDivCeil qD15 q4Nat)
  let d2Ub := zAdd (zDivCeil (zAdd (zAdd cTermD2 linD2) errQ4) q3Nat) (zDivCeil qD25 q4Nat)
  (d1Ub, d2Ub, vnUb)

def checkTransTubeGo (sp : PlantSpec) (cNext : List Int) (jMat : List (List Int)) (eNext rad : List Int) (apq apqv apv limitQ3 baseQ3 rhoTQ : Int) : Nat → Nat → Bool
  | 0, _ => true
  | n + 1, k =>
    let dk := Nat.add sp.actDim k
    let rowQ := listGetRow jMat k
    let rowV := listGetRow jMat dk
    let j00 := listGetI rowQ k
    let j01 := listGetI rowQ dk
    let j10 := listGetI rowV k
    let j11 := listGetI rowV dk
    let pj00 := zAdd (zMul sp.pQQ j00) (zMul sp.pQV j10)
    let pj01 := zAdd (zMul sp.pQQ j01) (zMul sp.pQV j11)
    let pj10 := zAdd (zMul sp.pQV j00) (zMul sp.pVV j10)
    let pj11 := zAdd (zMul sp.pQV j01) (zMul sp.pVV j11)
    let a00 := zAdd (zMul j00 pj00) (zMul j10 pj10)
    let a01 := zAdd (zMul j00 pj01) (zMul j10 pj11)
    let a11 := zAdd (zMul j01 pj01) (zMul j11 pj11)
    let m00 := zSub a00 (zMul rhoTQ sp.pQQ)
    let m01 := zSub a01 (zMul rhoTQ sp.pQV)
    let m11 := zSub a11 (zMul rhoTQ sp.pVV)
    let nsdOk := zLe m00 0 && zLe m11 0 && zLe 0 (zSub (zMul m00 m11) (zMul m01 m01))
    match nsdOk with
    | false => false
    | true =>
      let wqNum := dotAbsSkip2Acc k dk rowQ rad 0 0
      let wvNum := dotAbsSkip2Acc k dk rowV rad 0 0
      let wq := zAdd (zAdd (zAbs (listGetI cNext k)) (zDivCeil wqNum qScaleNat)) (listGetI eNext k)
      let wv := zAdd (zAdd (zAbs (listGetI cNext dk)) (zDivCeil wvNum qScaleNat)) (listGetI eNext dk)
      let rk := listGetI rad k
      let rdk := listGetI rad dk
      let jzq := zDivCeil (zAdd (zMul (zAbs j00) rk) (zMul (zAbs j01) rdk)) qScaleNat
      let jzv := zDivCeil (zAdd (zMul (zAbs j10) rk) (zMul (zAbs j11) rdk)) qScaleNat
      let tLin := zMul 2 (zAdd (zAdd (zMul (zMul apq jzq) wq) (zMul apqv (zAdd (zMul jzq wv) (zMul jzv wq)))) (zMul (zMul apv jzv) wv))
      let tQuad := zAdd (zAdd (zMul (zMul apq wq) wq) (zMul (zMul 2 apqv) (zMul wq wv))) (zMul (zMul apv wv) wv)
      let vnextQ3 := zAdd baseQ3 (zAdd tLin tQuad)
      match zLe vnextQ3 limitQ3 with
      | false => false
      | true => checkTransTubeGo sp cNext jMat eNext rad apq apqv apv limitQ3 baseQ3 rhoTQ n (Nat.add k 1)

def checkTransTube (sp : PlantSpec) (cNext : List Int) (jMat : List (List Int)) (eNext rad : List Int) : Bool :=
  let limitQ3 := zSub (zMul sp.tauTrans q2) sp.etaTransQ3
  let baseQ3 := zMul (zMul sp.rhoTrans sp.tauTrans) qScale
  let rhoTQ := zMul sp.rhoTrans qScale
  checkTransTubeGo sp cNext jMat eNext rad (zAbs sp.pQQ) (zAbs sp.pQV) (zAbs sp.pVV) limitQ3 baseQ3 rhoTQ (Nat.sub sp.actDim 1) 1

def checkSliceInRegion (actDim : Nat) (nextLo nextHi : List Int) : Bool :=
  zLe sliceLoQ20 (listGetI nextLo 0) && zLe (listGetI nextHi 0) sliceHiQ20 &&
  zLe sliceLoQ20 (listGetI nextLo actDim) && zLe (listGetI nextHi actDim) sliceHiQ20

def checkLeafCore (sp : PlantSpec) (lf : LeafBox) (useIbp checkFwdInv : Bool) : Bool :=
  let (lo, hi) := boxLoHi sp lf
  let xc := zipWith2 (fun l h => zDivFloor (zAdd l h) 2) lo hi
  let rad := zipWith3 (fun c l h => zMax (zSub c l) (zSub h c)) xc lo hi
  let (vLo, vHi) := quadBoxBounds sp lo hi
  let (cbfLo, cbfHi) := crownScalarBounds sp.cbfRes lo hi
  let hLo := zAdd (zSub sp.rSafeSq vHi) cbfLo
  let hHi := zAdd (zSub sp.rSafeSq vLo) cbfHi
  match Nat.beq lf.kind 2 with
  | true => zLe hHi (zNeg sp.etaCbf)
  | false =>
    let (cNext, jMat, eNext) := closedLoopStep sp lo hi useIbp
    let nextLo := zipWith3 (fun cm row em => zSub cm (zAdd (zDivCeil (dotAbsI row rad) qScaleNat) em)) cNext jMat eNext
    let nextHi := zipWith3 (fun cm row em => zAdd cm (zAdd (zDivCeil (dotAbsI row rad) qScaleNat) em)) cNext jMat eNext
    let (clfXLo, clfXHi) := crownScalarBounds sp.clfRes lo hi
    let (_, clfNHi) := crownScalarBounds sp.clfRes nextLo nextHi
    let clfDiff := zSub clfNHi (zDivFloor (zMul sp.rho clfXLo) qScaleNat)
    let (cbfNLo, _) := crownScalarBounds sp.cbfRes nextLo nextHi
    let oneMinusG := zSub qScale sp.gammaCbf
    let (dvQ, dvCbfQ, vnQ) := corrQuadDiffPair sp xc rad cNext jMat eNext sp.rho oneMinusG
    let dvTot := zAdd dvQ clfDiff
    let cbfResLb := zSub cbfNLo (zDivCeil (zMul oneMinusG cbfHi) qScaleNat)
    let dhLb := zAdd (zSub (zDivFloor (zMul sp.gammaCbf sp.rSafeSq) qScaleNat) dvCbfQ) cbfResLb
    let fwdOk := bcond checkFwdInv (checkSliceInRegion sp.actDim nextLo nextHi && checkTransTube sp cNext jMat eNext rad) true
    match Nat.beq lf.kind 0 with
    | true =>
      let vTotHi := zAdd vHi clfXHi
      let vNextTot := zAdd vnQ clfNHi
      let hNextLo := zAdd (zSub sp.rSafeSq vnQ) cbfNLo
      zLe vTotHi sp.vBallMax && zLe vNextTot sp.vBallMax && zLe sp.etaCbf hLo && zLe sp.etaCbf hNextLo && fwdOk
    | false => zLe dvTot (zNeg sp.etaClf) && zLe sp.etaCbf dhLb && fwdOk

def checkLeaf (sp : PlantSpec) (lf : LeafBox) (useIbp : Bool) : Bool :=
  checkLeafCore sp lf useIbp true

def checkLeafClfCbfOnly (sp : PlantSpec) (lf : LeafBox) (useIbp : Bool) : Bool :=
  checkLeafCore sp lf useIbp false

def checkLeafInRoot (lf : LeafBox) : Bool :=
  zLe sliceLoQ20 lf.x0 && zLt lf.x0 lf.x1 && zLe lf.x1 sliceHiQ20 &&
  zLe sliceLoQ20 lf.y0 && zLt lf.y0 lf.y1 && zLe lf.y1 sliceHiQ20

def leavesDisjoint (a b : LeafBox) : Bool :=
  zLe a.x1 b.x0 || zLe b.x1 a.x0 || zLe a.y1 b.y0 || zLe b.y1 a.y0

def allDisjointWith (a : LeafBox) : List LeafBox → Bool
  | [] => true
  | b :: bs => match leavesDisjoint a b with | true => allDisjointWith a bs | false => false

def allPairwiseDisjoint : List LeafBox → Bool
  | [] => true
  | a :: rest => match allDisjointWith a rest with | true => allPairwiseDisjoint rest | false => false

def sumLeafAreaAcc : List LeafBox → Int → Int
  | [], acc => acc
  | lf :: rest, acc => sumLeafAreaAcc rest (zAdd acc (zMul (zSub lf.x1 lf.x0) (zSub lf.y1 lf.y0)))

def sumLeafArea (lfs : List LeafBox) : Int := sumLeafAreaAcc lfs 0

def checkPartition (lfs : List LeafBox) : Bool :=
  let side := zSub sliceHiQ20 sliceLoQ20
  let rootArea := zMul side side
  listAll checkLeafInRoot lfs && zEq (sumLeafArea lfs) rootArea && allPairwiseDisjoint lfs

def zeroMlp (m : MlpSpec) : MlpSpec :=
  ⟨m.inDim, m.hidDim, m.outDim, listMap (fun r => listMap (fun _ => 0) r) m.w1, listMap (fun _ => 0) m.b1, listMap (fun r => listMap (fun _ => 0) r) m.w2, listMap (fun _ => 0) m.b2⟩

def tamperIdx (delta : Int) : List Int → Nat → List Int
  | [], _ => []
  | x :: xs, n => match n with | 0 => zAdd x delta :: xs | k + 1 => x :: tamperIdx delta xs k

def setIdx (val : Int) : List Int → Nat → List Int
  | [], _ => []
  | x :: xs, n => match n with | 0 => val :: xs | k + 1 => x :: setIdx val xs k

def tamperRowCol (cIdx : Nat) (delta : Int) : List (List Int) → Nat → List (List Int)
  | [], _ => []
  | r :: rs, n => match n with | 0 => tamperIdx delta r cIdx :: rs | k + 1 => r :: tamperRowCol cIdx delta rs k

def setRowCol (cIdx : Nat) (val : Int) : List (List Int) → Nat → List (List Int)
  | [], _ => []
  | r :: rs, n => match n with | 0 => setIdx val r cIdx :: rs | k + 1 => r :: setRowCol cIdx val rs k

end Wave3KernelReplay
