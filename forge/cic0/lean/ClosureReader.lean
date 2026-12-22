/-
Read a `lean4export 3.1.0` closure and hand every declaration to Lean's own kernel.

`lean4export` only goes from Lean to the file. This is the way back, for the files of
`forge/lifted_theory.py`. The reader is not trusted with proofs: it only builds terms, and the
kernel (`addDeclCore`) type-checks each declaration. It refuses everything those files do not
need: axioms, `Quot`, opaque and unsafe declarations, strings.

The kernel derives constructors and recursors itself. The ones in the file are only compared.
-/
import Lean

open Lean

namespace ClosureReader

/-- What a file declares, in file order. The kernel never sees `ctors` and `recs`. -/
inductive Record where
  | plain (decl : Declaration) (info : ConstantInfo)
  | inductive (decl : Declaration) (types : List InductiveVal) (ctors : List ConstructorVal) (recs : List RecursorVal)

def Record.infos : Record → List ConstantInfo
  | .plain _ i => [i]
  | .inductive _ ts cs rs => ts.map .inductInfo ++ cs.map .ctorInfo ++ rs.map .recInfo

def Record.decl : Record → Declaration
  | .plain d _ => d
  | .inductive d .. => d

structure Tables where
  names : Array Name := #[.anonymous]
  levels : Array Level := #[.zero]
  exprs : Array Expr := #[]
  records : Array Record := #[]

abbrev R := Except String

def at! (what : String) (xs : Array α) (j : Json) : R α := do
  let i ← j.getNat?
  match xs[i]? with
  | some x => pure x
  | none => throw s!"reference to {what} {i}, which does not exist yet"

def each (j : Json) (f : Json → R α) : R (List α) := do (← j.getArr?).toList.mapM f

def field (j : Json) (key : String) : R Json := j.getObjVal? key

def flag (j : Json) (key : String) : R Bool := do (← field j key).getBool?
def number (j : Json) (key : String) : R Nat := do (← field j key).getNat?

namespace Tables

def name (t : Tables) (j : Json) (key : String) : R Name := do at! "name" t.names (← field j key)
def expr (t : Tables) (j : Json) (key : String) : R Expr := do at! "term" t.exprs (← field j key)
def nameList (t : Tables) (j : Json) (key : String) : R (List Name) := do each (← field j key) (at! "name" t.names)

def readName (t : Tables) (kind : String) (x : Json) : R Name := do
  let pre ← t.name x "pre"
  match kind with
  | "str" => return .str pre (← (← field x "str").getStr?)
  | "num" => return .num pre (← number x "i")
  | k => throw s!"unknown kind of name {k}"

def readLevel (t : Tables) (kind : String) (x : Json) : R Level := do
  let pair (make : Level → Level → Level) : R Level := do
    match ← each x (at! "level" t.levels) with
    | [a, b] => return make a b
    | _ => throw s!"{kind} needs two levels"
  match kind with
  | "succ" => return .succ (← at! "level" t.levels x)
  | "param" => return .param (← at! "name" t.names x)
  | "max" => pair .max
  | "imax" => pair .imax
  | k => throw s!"unknown kind of level {k}"

def binderInfo (x : Json) : R BinderInfo := do
  match ← (← field x "binderInfo").getStr? with
  | "default" => return .default
  | "implicit" => return .implicit
  | "strictImplicit" => return .strictImplicit
  | "instImplicit" => return .instImplicit
  | k => throw s!"unknown binder {k}"

def readExpr (t : Tables) (kind : String) (x : Json) : R Expr := do
  match kind with
  | "bvar" => return .bvar (← x.getNat?)
  | "sort" => return .sort (← at! "level" t.levels x)
  | "const" => return .const (← t.name x "name") (← each (← field x "us") (at! "level" t.levels))
  | "app" => return .app (← t.expr x "fn") (← t.expr x "arg")
  | "lam" => return .lam (← t.name x "name") (← t.expr x "type") (← t.expr x "body") (← binderInfo x)
  | "forallE" => return .forallE (← t.name x "name") (← t.expr x "type") (← t.expr x "body") (← binderInfo x)
  | "letE" => return .letE (← t.name x "name") (← t.expr x "type") (← t.expr x "value") (← t.expr x "body") (← flag x "nondep")
  | "proj" => return .proj (← t.name x "typeName") (← number x "idx") (← t.expr x "struct")
  | "natVal" =>
    let digits ← x.getStr?
    unless !digits.isEmpty && digits.all Char.isDigit do throw s!"not a number: {digits}"
    return .lit (.natVal digits.toNat!)
  | k => throw s!"terms of kind {k} are not accepted"

def readConstant (t : Tables) (x : Json) : R ConstantVal :=
  return { name := ← t.name x "name", levelParams := ← t.nameList x "levelParams", type := ← t.expr x "type" }

def readInductive (t : Tables) (x : Json) : R Record := do
  let part {α : Type} (key : String) (read : Json → R α) : R (List α) := do each (← field x key) read
  let safe (y : Json) : R Unit := do if ← flag y "isUnsafe" then throw "unsafe declarations are not accepted"
  let types ← part "types" fun y => do
    safe y
    return ({ (← t.readConstant y) with
      numParams := ← number y "numParams", numIndices := ← number y "numIndices", all := ← t.nameList y "all"
      ctors := ← t.nameList y "ctors", numNested := ← number y "numNested", isRec := ← flag y "isRec"
      isUnsafe := false, isReflexive := ← flag y "isReflexive" } : InductiveVal)
  let ctors ← part "ctors" fun y => do
    safe y
    return ({ (← t.readConstant y) with
      induct := ← t.name y "induct", cidx := ← number y "cidx", numParams := ← number y "numParams"
      numFields := ← number y "numFields", isUnsafe := false } : ConstructorVal)
  let recs ← part "recs" fun y => do
    safe y
    let rules ← each (← field y "rules") fun r =>
      return { ctor := ← t.name r "ctor", nfields := ← number r "nfields", rhs := ← t.expr r "rhs" }
    return ({ (← t.readConstant y) with
      all := ← t.nameList y "all", numParams := ← number y "numParams", numIndices := ← number y "numIndices"
      numMotives := ← number y "numMotives", numMinors := ← number y "numMinors", rules, k := ← flag y "k"
      isUnsafe := false } : RecursorVal)
  let some first := types.head? | throw "an inductive record without a type"
  let given ← types.mapM fun ty => do
    let mine ← ty.ctors.mapM fun c => match ctors.find? (·.name == c) with
      | some i => pure { name := c, type := i.type : Constructor }
      | none => throw s!"constructor {c} is missing"
    return { name := ty.name, type := ty.type, ctors := mine : InductiveType }
  return .inductive (.inductDecl first.levelParams first.numParams given false) types ctors recs

def readRecord (t : Tables) (kind : String) (x : Json) : R Record := do
  match kind with
  | "inductive" => t.readInductive x
  | "thm" =>
    let v : TheoremVal := { (← t.readConstant x) with value := ← t.expr x "value", all := ← t.nameList x "all" }
    return .plain (.thmDecl v) (.thmInfo v)
  | "def" =>
    unless (← (← field x "safety").getStr?) == "safe" do throw "unsafe declarations are not accepted"
    let hint ← field x "hints"
    let hints ← match hint with
      | .str "abbrev" => pure ReducibilityHints.abbrev
      | .str "opaque" => pure ReducibilityHints.opaque
      | _ => pure (ReducibilityHints.regular (← number hint "regular").toUInt32)
    let v : DefinitionVal :=
      { (← t.readConstant x) with value := ← t.expr x "value", hints, safety := .safe, all := ← t.nameList x "all" }
    return .plain (.defnDecl v) (.defnInfo v)
  | k => throw s!"declarations of kind {k} are not accepted"

/-- One line of the file. Entries must be numbered without gaps. -/
def step (t : Tables) (line : String) : R Tables := do
  let fields := (← (← Json.parse line).getObj?).toList
  let numbered (tag : String) (size : Nat) : R (String × Json) := do
    let [(_, i)] := fields.filter (·.1 == tag) | throw "malformed record"
    let [entry] := fields.filter (·.1 != tag) | throw "malformed record"
    unless (← i.getNat?) == size do throw s!"{tag} {i.compress} is out of order"
    return entry
  if fields.any (·.1 == "in") then
    let (k, x) ← numbered "in" t.names.size
    return { t with names := t.names.push (← t.readName k x) }
  else if fields.any (·.1 == "il") then
    let (k, x) ← numbered "il" t.levels.size
    return { t with levels := t.levels.push (← t.readLevel k x) }
  else if fields.any (·.1 == "ie") then
    let (k, x) ← numbered "ie" t.exprs.size
    return { t with exprs := t.exprs.push (← t.readExpr k x) }
  else
    let [(k, x)] := fields | throw "malformed record"
    if k == "meta" then return t
    return { t with records := t.records.push (← t.readRecord k x) }

end Tables

/-- All declarations of a closure. -/
def readClosure (path : System.FilePath) : IO (Array Record) := do
  let mut t : Tables := {}
  let mut row := 0
  for line in (← IO.FS.readFile path).splitOn "\n" do
    row := row + 1
    unless line.isEmpty do
      match t.step line with
      | .ok next => t := next
      | .error e => throw <| .userError s!"line {row}: {e}"
  return t.records

/-- Compare what the kernel made of a declaration with what the file says about it. -/
def disagreement? (env : Kernel.Environment) (r : Record) : Option Name :=
  (r.infos.find? fun given => match env.find? given.name, given with
    | some (.inductInfo a), .inductInfo b => a != b
    | some (.ctorInfo a), .ctorInfo b => a != b
    | some (.recInfo a), .recInfo b => a != b
    | some (.thmInfo a), .thmInfo b => a != b
    | some (.defnInfo a), .defnInfo b => a != b
    | _, _ => true).map (·.name)

end ClosureReader

/-! ### Importing into an environment that already has Lean's own `Nat`

`RealLoops.lean` loads the files on top of Mathlib. What Lean already knows is not added again, but
has to agree with the file. The kernel then checks everything else against Lean's own version. -/

namespace ClosureReader

/-- Lean defines these by structural recursion and the files by the recursor, so the two are equal but
not by unfolding. Only the types are compared. Nothing rests on that: all proofs that use these
functions are checked again, now with Lean's definition. -/
def natFunctions : List Name := [`Nat.add, `Nat.mul, `Nat.pow, `Nat.ble, `Nat.beq]

/-- General lemmas such as `Eq.trans` differ from Lean's in the order of their arguments. -/
def newName (lemmas : NameSet) (n : Name) : Name := if lemmas.contains n then `Lifted.Core ++ n else n

def Record.rename (f : Name → Name) (r : Record) : Record :=
  let term (e : Expr) : Expr := e.replace fun
    | .const n us => if f n == n then none else some (.const (f n) us)
    | _ => none
  match r with
  | .plain (.thmDecl v) _ =>
    let v := { v with name := f v.name, type := term v.type, value := term v.value, all := v.all.map f }
    .plain (.thmDecl v) (.thmInfo v)
  | .plain (.defnDecl v) _ =>
    let v := { v with name := f v.name, type := term v.type, value := term v.value, all := v.all.map f }
    .plain (.defnDecl v) (.defnInfo v)
  | other => other

/-- Does a constant that Lean already has mean the same as the one in the file? -/
def agrees (env : Environment) (known new : ConstantInfo) : Bool :=
  let levels := new.levelParams.map Level.param
  let same (a b : Expr) : Bool :=
    let a := a.instantiateLevelParams known.levelParams levels
    a == b || Kernel.isDefEqGuarded env {} a b
  known.levelParams.length == new.levelParams.length && same known.type new.type && match known, new with
    | .inductInfo a, .inductInfo b => a.numParams == b.numParams && a.numIndices == b.numIndices && a.ctors == b.ctors
    | .ctorInfo a, .ctorInfo b => a.induct == b.induct && a.cidx == b.cidx && a.numFields == b.numFields
    | .recInfo a, .recInfo b => a.numMotives == b.numMotives && a.numMinors == b.numMinors && a.k == b.k
    | .defnInfo a, .defnInfo b => natFunctions.contains a.name || same a.value b.value
    -- Lean stores the projection to a law of a structure as a theorem, the files as a definition
    | .thmInfo _, .thmInfo _ | .thmInfo _, .defnInfo _ => true
    | _, _ => false

/-- Add a closure to the current environment. Returns how many records were added and how many Lean had.
New names are only accepted below `Lifted`, so a file cannot slip its own definitions into others' names. -/
def importClosure (path : System.FilePath) : CoreM (Nat × Nat) := do
  let records ← readClosure path
  let mut lemmas : NameSet := {}
  for r in records do
    if let .plain _ (.thmInfo v) := r then
      unless (`Lifted).isPrefixOf v.name do lemmas := lemmas.insert v.name
  let mut added := 0
  for r in records do
    let r := r.rename (newName lemmas)
    let env ← getEnv
    if r.infos.any fun i => env.contains i.name then
      for new in r.infos do
        let some known := env.find? new.name | throwError "Lean has only a part of {new.name}"
        unless agrees env known new do throwError "Lean's {new.name} differs from the one in the file"
    else
      for new in r.infos do
        unless (`Lifted).isPrefixOf new.name do throwError "{new.name} is not a name of the theory"
      addDecl r.decl
      if let some n := disagreement? (← getEnv).toKernelEnv r then throwError "{n} was not accepted as it stands in the file"
      added := added + 1
  return (added, records.size - added)

end ClosureReader
