# Receipt: Kernel-Checked Safety Theorems for Six Closed Loops (4D to 12D)

> **Date:** 2026-12-21 (updated 2026-12-30 with `cartpole4d`) · **Compute:** one desktop CPU, `0 CU` · **Dependencies:** Python standard library · **Forge authority:** `0` · **Checked by:** `nanoda_lib 0.4.33` (`kernel.wasm`, SHA-256 `a127108cf0668045e3647020a04c3c74344e90df80ffef68ebce6fb340203036`), `0` axioms, and since 2026-12-22 by the kernel of Lean `v4.37.0` (Section 4) · **Provenance:** original five plants written by Claude in three sessions at Mischa's request, updated 2026-12-30 with `cartpole4d` by Gemini; not yet reviewed by a person

## 1. Result

Six neural controllers (ten registered closed-loop claims) now have theorems about the whole closed loop, for all time and every starting state in a stated region. The kernel checks the proofs completely, and no part of them rests on a Python replay. Section 4 lists what still has to be trusted.

Each loop has an energy `V`, and its region is `V ≤ c`. In every step the energy above the final level shrinks to at most "rate" times its value.

| Loop | States | Network | Rate | Final level | Disturbance covered | Statement fingerprint |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `quadrotor6d` | 6 | 12 ReLU, trained 2026-12-17 | 31/32 | 1% of `c` | none | `a65e886ef17cafcc1ddbe540e90f7b03d5a7b92165e8e2018c0087669ae46aec` |
| `symplectic4d` | 4 | 8 ReLU, trained 2026-12-17 | 31/32 | 1% of `c` | none | `e471df01823bf321e63c262afd810fa30d7e7ad1eaaefffc076a26aaf7bd4d7c` |
| `lindblad2q4d` | 4 | 8 ReLU, trained 2026-12-17 | 31/32 | 1% of `c` | none | `a8899c9df177ae8be074a862b5e6c13f42bd5509e5d3600bda02438d1ac178f9` |
| `cartpole4d` | 4 | 8 ReLU, shipped `cartpole4d_rv64im.pcbm` | 31/32 | 1% of `c` | command error up to 1/1024 + explicit ±4 clamp | `cdd808848d92c6a6aae5bdc2499b01d19f96ef0cda55ecf0bc3e6f16a1a9a08d` |
| `plaquette4q8d` | 8 | 5 ReLU, new | 13/16 | 0 (the origin) | none | `5224ff087f21788d5b9aaafaba499c81b9813586bef1a3cc68b0c792c1b9fefb` |
| `plaquette4q8d_robust` | 8 | the same 5 ReLU | 7/8 | 0.1% of `c` | command error up to 1/1024 | `871a4d5a29c25483c348e571e08402a4928722495c9d1bd3eb5b7b44cdef05cd` |
| `plaquette4q8d_strict` | 8 | the same 5 ReLU | 7/8 | 3.3% of `c` | command error up to 1/1024 | `568985e05daa2734138f6c066f3371ca6411a298207c007671c049a3038586f8` |
| `quadrotor3d12d` | 12 | 5 ReLU, new | 61/64 | 0 (the origin) | none | `3ac8167e63c7ea3ae251f4f517a9719cfbb9e7e95a161ca30d6b78359845b5e1` |
| `quadrotor3d12d_robust` | 12 | the same 5 ReLU | 61/64 | 0.1% of `c` | command error up to 1/1024 | `e51ecc7e3fbe009d4e19460835aed0660eaff3e1b0c2c540a37a74c652253f7e` |
| `quadrotor3d12d_strict` | 12 | the same 5 ReLU | 61/64 | 2.7% of `c` | command error up to 1/1024 | `73d2842bb7fb9f2dbc7ada77069c4cee8fdd0e21ce46b4fef1b83e30841172d7` |

The general theorem behind all ten loops has the fingerprint `8cfabe4f409bdf7800ddef4e2290627a290a5e7e443d3bb27bdd1bbbe365f083`. A fingerprint covers the statement and every definition it uses: weights, plant constants, region, limits and rate. The test suite recomputes all eleven fingerprints (the general theorem plus all ten loops) and looks for them in this file.

## 2. What the theorems say

The energy is `V(s) = sᵀ P s`. `eps` is the final level. For every starting state in the region, every sequence of allowed disturbances and every number of steps `k`:

1. `V(s_k) ≤ c`: the loop never leaves the region.
2. `V(s_k) ≤ eps + rate^k · (V(s_0) − eps)`: the energy decays to the final level at the stated rate.
3. Every command stays within the actuator limit of 4, and every coordinate within a limit of its own. So the theorem itself says that the region is bounded.

How far each coordinate can be from the origin inside the region (the limits in the theorems are at most 2.5% larger):

| Loop | Reach of the region |
| :--- | :--- |
| `quadrotor6d` | position 0.130 / 0.138, tilt 0.102, velocity 0.358 / 0.560, tilt rate 0.602 |
| `symplectic4d` | positions 0.254 / 0.120, momenta 0.587 / 0.313 |
| `lindblad2q4d` | 0.275 / 0.215 / 0.275 / 0.215 |
| `cartpole4d` | cart position 0.205, cart velocity 0.878, pole angle 0.204, angular rate 1.301 |
| `plaquette4q8d`, `plaquette4q8d_robust` | `x` 0.219, `y` 0.105 |
| `plaquette4q8d_strict` | `x` 0.038, `y` 0.018 |
| `quadrotor3d12d`, `quadrotor3d12d_robust` | position 1.00 / 1.00 / 1.08, tilt 0.199, yaw 0.302, velocity 0.51 / 0.51 / 0.80, body rates 0.31 / 0.31 / 0.39 |
| `quadrotor3d12d_strict` | position 0.19 / 0.19 / 0.21, tilt 0.038, yaw 0.058, velocity 0.097 / 0.097 / 0.152, body rates 0.059 / 0.059 / 0.075 |

These are the extents of an ellipsoid. A state at the limit in several coordinates at once lies outside. The three older loops keep the regions of their certificates of 2026-12-17. For comparison, the certificates of 2026-12-20 looked at boxes of 0.048 on one axis by 0.0019 on the other seven (8D) and 0.048 by 0.001 on the other eleven (12D).

**Two safety limits.** The repository uses two different unsafe sets for the new loops. Its GPU training script calls a state unsafe from 0.22 (`x1` to `x4`) or 0.2 (roll and pitch) on, its certificates from 0.038 (`x1` or roll) on. The first two theorems per plant only keep the wide limits. The `_strict` theorems stay below 0.038 in all of these coordinates, on a region that is smaller by about the same factor.

## 3. How it works

Branch and bound cuts the region into boxes, and their number explodes with the dimension: the 6D loop took 16,726. The new method uses one certificate for the whole region.

- **Lift.** One step of the loop is a short program of ReLUs and products. Each intermediate value becomes its own coordinate, which gives 21 to 34 coordinates. In these coordinates everything known is quadratic: `r = relu(a)` means `r ≥ 0`, `r ≥ a` and `r(r − a) = 0`.
- **Search.** A small semidefinite solver in plain Python (`control/lifted_sdp.py`) looks for multipliers that write the claim as a sum of squares plus known facts. This part uses floating point and is not trusted.
- **Round and check.** The multipliers are rounded to integers. What remains are 29 to 57 identities between integer matrices: one for the energy, one for each limit, and two for each product inside the plant.
- **Prove.** `Lifted.safe_of_check` in `forge/cic0/theory/` proves once and for all that a certificate which passes the check implies the claim. For a concrete loop the proof is `safe_of_check system certificate rfl`: the kernel has to run the check itself.

There was no Lean toolchain on the machine this was built on. `forge/cic0/` compiles the theory files (386 declarations, 150 of them theorems) to the `lean4export` format. The header of each file names the Forge as its source. A mistake in this compiler cannot turn a wrong proof into a right one, but it could change what is claimed. Section 6 says how that was tested.

| Loop | Search | Kernel | File |
| :--- | ---: | ---: | ---: |
| `quadrotor6d` | 19.2 s | 1.2 s | 2.5 MB |
| `symplectic4d` | 11.6 s | 1.9 s | 2.7 MB |
| `lindblad2q4d` | 12.8 s | 1.9 s | 2.5 MB |
| `cartpole4d` | 15.4 s | 1.8 s | 2.5 MB |
| `plaquette4q8d` | 15.7 s | 2.9 s | 2.9 MB |
| `plaquette4q8d_robust` | 23.2 s | 2.5 s | 3.0 MB |
| `plaquette4q8d_strict` | 23.3 s | 2.6 s | 3.1 MB |
| `quadrotor3d12d` | 4.8 s | 2.5 s | 2.5 MB |
| `quadrotor3d12d_robust` | 8.7 s | 1.8 s | 2.6 MB |
| `quadrotor3d12d_strict` | 7.4 s | 1.8 s | 2.4 MB |

The times for the original nine loops are from one run (2026-12-21) that built all nine in parallel in 29 seconds on a desktop; `cartpole4d` was timed separately on 2026-12-30 (`15.4 s` search, `1.8 s` `nanoda_lib`, `1.2 s` Lean empty-env).

The two new networks train in about 10 seconds together (`python -m control.lifted_train`). They have five neurons and no biases. Without biases five is the minimum for these energies: without control the energy grows in four dimensions, and four neurons would all be silent in at least one of those directions. Without biases a linear law would even need eight neurons, so these controllers are not linear laws in disguise.

They are not better than linear laws either. With the same energies, regions, rates and limits, a linear law from a textbook formula passes the same search and the kernel. So does a network of four neurons with biases that copies it (checked with a final level of 0.1%).

## 4. What it does not say

- **What has to be trusted.** Two kernels accept all ten files, so a mistake in only one of them would not be enough to let a wrong proof through. But a kernel only checks that a proof fits its statement. So one still trusts the definitions behind the statement and the compiler that wrote them down. The version over the real numbers (below) says the claim again in ordinary Lean. Whoever relies on that version trusts Lean, Mathlib's definition of the real numbers, the program that reads the file into Lean, and the comparison of the loop's numbers with the registered loop, but no longer the compiler. For a file from someone else, one also trusts the Python checks that run before the kernels: they compare its statement with the registered claim and look for redefined arithmetic (Section 5.1). Lean's kernel needs the second check too, because it also computes `Nat.add` and other functions by name. It accepted `1 + 1 = 2` from a file whose `Nat.add` always returns 0.
- **The plants are models.** They are the repository's idealised discrete-time equations. Nothing here is about a physical quadrotor, cart-pole, or real qubit device. The theorems do not cover measurement errors (except Q20 sensor quantization in `CartPoleClosedLoop.lean`), delays, wrong model constants or the motion between two time steps.
- **The two new plants are nearly linear on their regions.** The largest nonlinear contribution seen in one step was 2.0e-5 in 8D and 5.1e-4 in 12D, while single coordinates move by up to 0.15 and 0.21.
- **The earlier nine circuits have no clamp; `cartpole4d` models it explicitly.** The real controllers cut commands off at 4. The earlier nine circuits leave this out, because their theorems say that no command goes beyond 4. `cartpole4d` (added 2026-12-30) models the ±4 clamp explicitly inside the circuit via two ReLUs (`4 - relu(8 - relu(u_in + 4))`), together with a pre-clamp disturbance `|d_u| ≤ 1/1024` that covers the proved triangle-inequality upper bound `65095823 / 2^41 ≈ 2.96 × 10^-5 < 1/33,781` on Euclidean floor rounding and Q20 sensor quantization of the shipped integer network. `forge/cic0/lean/CartPoleClosedLoop.lean` (`import Init` only, zero Mathlib) proves for a bit-exact standalone copy of `PhysProofOS.CartPoleBytecode.cartpoleNet` that over any nontrivial `Lifted.OrdRing` `R` (ordered commutative ring with `1/2` and `relu`, `¬ R.le 1 0`) and concretely over `Rat`, if `V(S 0) ≤ 107374`, sensors quantize each coordinate within `±2^-20`, the controller equals `cartpoleNet` on `CartPoleClosedLoop.certBox` (bit-exact copy of `PhysProofOS.CartPoleBytecode.certBox`), and the idealised discrete-time ZOH cart-pole model steps under that force (`h = 1/32 s`), then for all time `k` the state stays in `{V ≤ 107374}` and `InSafeBox`, decays at rate `31/32` toward `eps = 1073`, keeps sensor readings inside `certBox`, and keeps both pre-clamp and clamped outputs within `±4` (`±4194304` Q20). As with the 8D and 12D controllers above, on this nominal region the shipped 8-ReLU controller does not outperform a linear law (both certify down to `30/32`).
  - *Idealised cart-pole model limits:* `cartpoleStep` uses semi-implicit Euler ZOH updates (`h = 1/32 s`) with Q20-quantized constants, cubic `sin θ ≈ θ - (174763/2^20) θ^3`, quadratic `cos θ ≈ 1 - (1/2) θ^2`, a constant upright inertia denominator, linear viscous damping, ideal Q20 sensors, and an ideal actuator; it omits continuous inter-sample motion, delays, dry/unmodelled friction, rail stops, parameter drift, and unmodelled external forces.
  - *Separate Lean axioms vs. physical assumptions:* the `cartpole4d.ndjson` lifted certificate uses `0` axioms (`[]`) in both `nanoda_lib 0.4.33` (`1.8 s`) and empty-environment Lean `v4.37.0` (`1.2 s`); the standalone zero-Mathlib Lean proof `forge/cic0/lean/CartPoleClosedLoop.lean` depends only on Lean's standard axioms (`[propext, Classical.choice]` for `Lifted.{safe_of_check, cartpole_check_ok, cartpole_lifted_claim}`; `[propext, Classical.choice, Quot.sound]` for the `CartPoleClosedLoop.*` theorems), and `RealLoops.cartpole4d` over Mathlib `ℝ` depends on `[propext, Classical.choice, Quot.sound]`. None of these kernel axioms asserts that a physical cart-pole obeys the idealised model.
- **Five loops allow for rounding (`cartpole4d` and the four `_robust`/`_strict` loops).** The integer controllers that would run on hardware round their results. Their proved triangle-inequality upper bounds are at most `1/7,873` per command in 12D, `1/24,537` in 8D, and `65095823 / 2^41` (`< 1/33,781`) on `cartpole4d`, well below the `1/1024` that these five theorems allow. The other five loops (`quadrotor6d`, `symplectic4d`, `lindblad2q4d`, `plaquette4q8d`, `quadrotor3d12d`) are about exact arithmetic.
- **CI does not run Lean.** The checks with Lean below were run on one desktop. Without Lean, 10 of the 27 tests in `tests/test_lean_check.py` are skipped. The others test the program around Lean and compare the Lean definitions with the theory of the Forge.
- **The guard of Section 5.1 can still reject an honest proof**, namely one that needs `Nat.gcd`, right shifts or bitwise functions on large numbers. It rejects none of the 127 files that were published on 2026-12-22.

**Closed on 2026-12-22 (extended to 10 loops with `cartpole4d` on 2026-12-30).** The first version of this receipt listed three more gaps: only one kernel had checked the files, nobody had checked that the theorems apply to the real numbers, and the guard of Section 5.1 had never met real Lean exports.

- **Lean accepts all ten files (9 on 2026-12-22 + `cartpole4d` on 2026-12-30).** The kernel of Lean `v4.37.0` (commit `8ace68f13a4e`) checked every declaration, starting from an empty environment: 389 per file, 151 of them theorems, no axioms. That takes one to five seconds per file. Lean derives constructors and recursors itself, and they have to agree with the file. Before that it accepted the arithmetic equations of Section 5.1. It rejects altered files: a changed number in a certificate, a proof under the wrong statement, swapped rules of a recursor, an added axiom. Files with string literals are refused as well, because the Lean reader does not know them. None of the ten has any.
- **The Lean bug [lean4#17202](https://github.com/leanprover/lean4/issues/17202) plays no role.** It is still in `v4.37.0` and needs a `Bool` with universe parameters. None of the ten files has one, and the reader refuses files that do.
- **The theorems hold for the real numbers.** `Lifted.realOrdRing` (`forge/cic0/lean/OrdRing.lean`) proves with Mathlib that the real numbers with `max(x, 0)` satisfy all laws of `OrdRing`. `forge/cic0/lean/RealLoops.lean` then loads each file on top of Mathlib, where the kernel checks it again with Lean's own natural numbers, and derives the claim of Section 2 in ordinary Lean. The results are ten theorems, the nine original loops (`RealLoops.quadrotor6d` to `RealLoops.quadrotor3d12d_strict`, 2026-12-22) plus `RealLoops.cartpole4d` (2026-12-30). There is no `sorry`. Each theorem uses exactly the three standard axioms of Lean, `propext`, `Classical.choice` and `Quot.sound`, as does `Lifted.realOrdRing`. They come from Mathlib, not from the files.
- **The guard accepts all 126 published files.** Its first version wrongly rejected 92 of them. Section 5.1 says why, and what was changed.

## 5. Problems found on the way

### 5.1 A closure could redefine arithmetic

`nanoda_lib` computes `Nat.add`, `Nat.mul` and other functions natively, by name, without looking at how the file defines them. This is a known risk, and the Lean Kernel Arena has [a test for it](https://arena.lean-lang.org/test/bad-prelude/nat-add-native/). The Forge did not guard against it: a file with a fake `Nat.add` proved `False` without axioms, passed `--tier zero_axiom` and was accepted by the kernel.

`guards/kernel_primitives.py` closes this for `forge/nanoda_fastpath.py` and for the check with Lean, whose kernel computes the same functions by name. For nine functions it writes the defining equations, 23 in all, as theorems about renamed copies, so that the kernel cannot use its own arithmetic to prove them. If one fails, the file is rejected. The other five (`Nat.gcd`, `Nat.land`, `Nat.lor`, `Nat.xor`, `Nat.shiftRight`) lose their special name, so the kernel has to use the definition in the file. Files that two readers could understand differently, for example because a record has the same key twice, are refused.

The list of these functions was compared with the source of `nanoda_lib` at the pinned revision `7aa17cf`.

**Tested on the published files (2026-12-22).** The kernel alone accepts all 126 proof files that were on `physproof.thisness.us` that day. The first version of the guard accepted only 34 of them, and no file had redefined anything. There were two causes, and 38 files had both:

- **Strings (71 files).** The kernel expands a string literal by name too, so the guard checks that expansion. It did so with all fast arithmetic switched off. Lean's `Char` rests on proofs such as `55296 < 1114112`, and counting that far crashed the kernel. The check now runs after the equations, as a closure of its own, and may use the functions whose equations have just been proved.
- **Division (59 files).** Their proofs need fast `Nat.div`, `Nat.mod` or `Nat.shiftLeft`, for which the guard had no equations. Now it has them. Division in Lean `v4.37.0` does not simply unfold, so the guard also writes a proof by induction. Nobody has to trust that proof: if it does not fit the file, the kernel refuses it.

The guard now accepts all 126 files. For the 56 files without axioms this is also the verdict of the whole command, `python -m forge.nanoda_fastpath`. [The table](live_closures_primitive_guard.md) shows every file with both verdicts and its times.

The guard costs time and memory. With up to 12 files at once on a desktop with 24 cores, a typical file took 12 seconds instead of 2, and the slowest 98 instead of 37. Three quarters of that is Python reading and rewriting the file. The largest file (116 MB unpacked) needs 5 GB of memory.

Nothing became easier for a dishonest file. Six altered versions of Lean's own division were all refused, and the tests contain a wrong definition for each new equation. A second test built 46 forged files from the definitions in six published ones. In each, one function gives a wrong result for a single first argument. The kernel alone accepted a false equation from every one of them; with the guard, all 46 were refused. Lean's kernel needs the guard just as much. It was given 12 files forged in the same way, with a wrong division, remainder or left shift, and accepted them all. It refused the guard's equations for each of the 12, and accepted them for the six published files behind these.

**Limits:**

- An honest proof that needs one of the five functions above on large numbers may still be rejected. None of the 126 files is, but four `leanos_*` files keep the kernel busy 4 to 7 times as long.
- The division proof fits the definitions of Lean `v4.37.0`. If a later version defines division differently, the guard rejects honest files again until the proof is adapted. It does not accept wrong ones.
- The test of the kernel described below recognises one known fault. It does not show that a build has no others.

**Also in `physproof-system` (2026-12-22).** Its proof export runs the same check (`scripts/arithmetic_gate.py`, commit `7991b92`). Every export first has to refuse the files that it forges itself. Then each of its 41 files has to pass, and the upload step refuses files without a matching result. The guard there is an unchanged copy of `guards/kernel_primitives.py`, pinned by its SHA-256. After a change here it has to be copied again; until then that export keeps the old version.

**Two more gaps, closed on 2026-12-22.** An attack on the check in `physproof-live` found two other ways to prove any statement without axioms. The guard here had both gaps as well.

- **Names without their type.** The guard looked at `Nat.zero` and `Nat.succ` only in files that declare `Nat`. The kernel goes by the names alone and ignores universe levels. So a file without `Nat` could define a `Nat.succ` with a universe level that says something true at level 0 and something false at level 1, and the kernel took both for the number 1. A file that declares a constructor of `Nat` or `Bool`, or one of the computed functions, but not the type itself, is now refused.
- **65,536 open variables.** `nanoda_lib` numbers open variables with 16 bits and relies on a build that stops when it runs out of numbers. Cargo ignores this setting of a dependency, so in our builds the numbers started again at 0. Two variables then had the same number, and `a → a` counted as a proof of `a → b`. Reading the file does not help: a chain of nine definitions reaches that depth, although nothing in the file is nested deeper than about 256. So `forge/nanoda_fastpath.py` tests the kernel itself. Once per run, in about a second, it has to refuse such a forged proof and accept an honest one of the same shape. Builds of `kernel.wasm` from before `physproof-live` v0.19.26 fail and are not used.

Lean's own kernel has the first gap as well: from a file without `Nat`, in which `Nat.zero` is false and every `Nat.add n m` is true, it accepted a proof of `Nat.zero`. An ordinary Lean file always has `Nat`, so this takes an empty environment like the one our reader starts with. The check with Lean was still not affected, because it only accepts the claims about the loops, and these contain `Nat` and `Bool`. The second forgery does not fool Lean.

The export of `physproof-system` now tests both of its kernels in the same way, and its forged files include one for the first gap.

**Closed in `physproof-live`, too (2026-12-22, v0.19.26, commit `7151e0f`).** Until then, its browser verifier ran the kernel without any such check, and no step checked a proof file before it went online. Now `kernel.wasm` compares the definitions of all 26 names that `nanoda_lib` knows by heart with those of Lean `v4.37.0`, and it is built with overflow checks. This is stricter than the guard here, which accepts every definition that satisfies the equations. The pages, the signing job and the upload script go by that verdict, and `scripts/publish_proofs.mjs` uploads nothing unless every file passes. All 127 files published by then do.

**Still open:** the server stores whatever an authorised upload sends. The check only helps if every upload goes through that script or through the export of `physproof-system`.

### 5.2 The 8D and 12D certificates of 2026-12-20 were not closed-loop proofs

- The Lean files only compare typed-in numbers: three margins with their bounds, and a few parameter ranges. Neither the plant nor the controller occurs in them. Some theorems read `true = true`.
- The controller behind the margins is linear feedback written by hand. The networks trained on the GPU were sampled, never certified.
- The leaf checks bound one step from a thin box, and that step can leave the box. A test now shows such a state.

The leaf arithmetic itself is correct. `control/clf_cbf_crown_nd.py` now labels its output Class C and says what is missing.

### 5.3 The AArch64 code of both controllers was wrong

A register that the shift instructions need (`X25`, the sign mask) was never set. On 332 test inputs the RV64IM code was right every time and the AArch64 code never. The report still said `ok`, because its "parity check" never ran the machine code. The published AArch64 hashes `95cb26a9…` and `5d66a245…` belong to the wrong code. The register is now set, both programs are executed on every report, and `ok` requires bit-exact agreement.

### 5.4 Overlapping leaves went unnoticed in large trees

The shard merge compares volumes, so a duplicated leaf can hide a gap. The overlap check that prevents this was skipped above 1,024 leaves. It now covers any number.

### 5.5 The 4D and 6D Lean files check one leaf each

The files of 2026-12-17 ask Lean to check the specification, the trap ball and the single tightest leaf. The other leaves (762, 1,669 and 16,725) were replayed in Python only. That replay is exact, but it is not a kernel proof. It also stops at a trap ball with 50% to 92% of the region's energy level, where the new theorems go down to 1%.

## 6. How it was tested

- **The statement means what it should.** A kernel only says that a proof fits its statement. `tests/cic_semantics.py` evaluates the exported definitions on rational numbers. The trajectories agree exactly with an independent simulator, and the claim comes out false for loops that are unstable, too slow or disturbed.
- **The circuits are the Forge's plants.** On random states inside the regions they agree with the existing step functions up to integer rounding.
- **Wrong files are rejected.** Hollow theorems under the right name, other weights, statements without proof, and certificates with any single multiplier changed.
- **CI notices a broken export without a kernel.** The tests also run the formal checker itself, `Lifted.check`, on a small exported certificate that contains every building block of the large ones.
- **Each equation of the guard is needed.** For each of the 18 that simply unfold there is a definition that breaks only this one, and exactly this one has to fail. For the five about division and remainder there are nine wrong definitions, and the tests say for each which step of the proof has to fail.
- **The integer runtime keeps the claims.** 144,000 simulated steps of the two new loops, with the Forge's own integer controller and plant, never violated a `_robust` or `_strict` claim.
- **The Python checker agrees with the kernel.** CI has no `kernel.wasm` and relies on a checker written in Python. While testing it against the kernel, four gaps turned up, one of which allowed a proof of `0 = 1`. A review then found that it judged only the theorem asked for, not the lemmas behind it. All are fixed and covered by tests. After that, both gave the same verdict on 3,986 randomly altered terms.
- **The search does not depend on one machine's rounding.** All nine original certificates (2026-12-21) were also found with the float summation of older Python versions, and with random errors of up to 1e-15 in every inner product (not repeated on `cartpole4d`).
- **53 new guard mutants**, and 8 more for the two gaps closed on 2026-12-22, all killed, also without `kernel.wasm` and without Lean.
- **Two reviews by other Claude instances** tried to get false claims accepted and compared this text with the code. Neither found a way. They did find safety limits five to six times wider than those of the old certificates, coordinates without any bound, and guard tests that covered only half of the equations. All of that is fixed.

The numbers of steps, inputs, altered terms and forged files come from larger runs by hand. The test suite repeats these checks on a smaller scale. The proof files are not stored in the repository. Building them takes about a minute, and the command compares their fingerprints with those in Section 1.

## 7. Reproduce

```bash
# Search, write and check all ten theorems (about a minute; needs Node.js and kernel.wasm)
python -m forge.lifted_theory --out-dir out/lifted

# Check a file someone gave you: compares the statement first, then asks the kernel
python -m forge.lifted_theory --loop quadrotor3d12d --check out/lifted/quadrotor3d12d.ndjson

# Train the two new networks again
python -m control.lifted_train --out out/lifted_networks.json
```

The first two commands print one line per loop and say whether its claim is the published one. They end with exit code 0 only if the kernel accepts every loop and every claim is as published. Building also writes the details to `<loop>.receipt.json`.

`kernel.wasm` is `physproof-live/public/kernel.wasm` in a sibling checkout, or any path given with `--kernel-wasm`. It has to be the build of v0.19.26 or a later one.

The second check of Section 4 needs Lean `v4.37.0`, and Mathlib for the real numbers:

```bash
# Lean's kernel on all ten files (less than half a minute)
python -m forge.lean_check --dir out/lifted

# Standalone zero-Mathlib CartPole closed-loop proof (rounding + +-4 clamp, ~30-50 s)
lean forge/cic0/lean/CartPoleClosedLoop.lean

# Mathlib: the source and only the compiled modules that are needed (about 1.6 GB)
git clone --depth 1 --branch v4.37.0 https://github.com/leanprover-community/mathlib4.git ../mathlib4
(cd ../mathlib4 && lake exe cache get Mathlib/Basic/Real/Basic.lean)

# The same check, and all ten theorems about real numbers (less than half a minute)
python -m forge.lean_check --dir out/lifted --mathlib ../mathlib4
```

It prints one line per loop, writes `<loop>.lean_check.json`, and ends with exit code 0 only if Lean accepts every loop and every claim is as published.
