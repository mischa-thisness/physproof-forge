/-
Have Lean's kernel check complete `lean4export` closures, each in an environment of its own that
starts out empty:

    lean --run CheckClosure.lean FILE THEOREM [FILE THEOREM ...]

Prints one JSON object per file. The exit code is 0 only if every file is accepted.
-/
import ClosureReader

open Lean ClosureReader

/-- The kernel knows these by name and assumes that they have no universe parameters. When it compares
terms with `Bool.true` it ignores the levels, so a file with a `Bool.true.{u}` could prove `False`
(lean4#17202, still so in v4.37.0). -/
def knownByName : List Name :=
  [`Bool, `Bool.false, `Bool.true, `Nat, `Nat.zero, `Nat.succ, `Nat.add, `Nat.sub, `Nat.mul, `Nat.pow, `Nat.div,
   `Nat.mod, `Nat.gcd, `Nat.beq, `Nat.ble, `Nat.land, `Nat.lor, `Nat.xor, `Nat.shiftLeft, `Nat.shiftRight, `Nat.log2]

def check (path : System.FilePath) (goal : Name) : IO Json := do
  let records ← readClosure path
  for info in records.toList.flatMap Record.infos do
    if knownByName.contains info.name && !info.levelParams.isEmpty then
      throw <| .userError s!"{info.name} has universe parameters"
  let mut env := (← mkEmptyEnvironment).toKernelEnv
  let t0 ← IO.monoMsNow
  for r in records do
    let names := ", ".intercalate (r.infos.map (toString ·.name))
    match env.addDeclCore 0 0 r.decl none with
    | .ok next => env := next
    | .error e => throw <| .userError s!"the kernel rejects {names}: {← (e.toMessageData {}).toString}"
    if let some n := disagreement? env r then
      throw <| .userError s!"the kernel derives another {n} than the file"
  let elapsed := (← IO.monoMsNow) - t0
  -- What the kernel now holds must be exactly what the file declared, and nothing may be assumed
  let declared := records.toList.flatMap Record.infos
  let held := env.constants.fold (fun (n : Nat) _ _ => n + 1) 0
  unless held == declared.length do throw <| .userError s!"{held} constants instead of {declared.length}"
  if env.constants.fold (fun b _ c => b || c matches .axiomInfo _ | .quotInfo _ | .opaqueInfo _) false then
    throw <| .userError "something is assumed, not proved"
  let some (.thmInfo thm) := env.find? goal | throw <| .userError s!"no theorem {goal}"
  return Json.mkObj [
    ("accepted", true), ("axioms", Json.arr #[]), ("theorem", toString goal), ("statement", toString thm.type),
    ("records", records.size), ("constants", held),
    ("theorems", (declared.filter (· matches .thmInfo _)).length),
    ("bool_universe_parameters", (env.find? `Bool.true).elim Json.null fun c => c.levelParams.length),
    ("kernel_ms", elapsed)]

def main (args : List String) : IO UInt32 := do
  let mut code := 0
  let mut rest := args
  repeat
    let path :: goal :: more := rest | break
    rest := more
    let verdict ← try check path goal.toName catch e =>
      pure <| Json.mkObj [("accepted", false), ("theorem", goal), ("reason", toString e)]
    unless verdict.getObjValD "accepted" == true do code := 1
    IO.println <| (verdict.mergeObj <| Json.mkObj [("lean", versionString), ("lean_commit", Lean.githash)]).compress
  unless rest.isEmpty && !args.isEmpty do throw <| .userError "usage: CheckClosure.lean FILE THEOREM [FILE THEOREM ...]"
  return code
