# GPU-7 Exact Receipt: 3- to 5-Qubit Magic-State Robustness LP Certificates (`0.00 CU`)

- **Date:** 2026-12-31
- **Repository:** `mischa-thisness/physproof-forge` (`KERNEL_AUTHORITY == 0`, pure Python standard library verifier, `pyproject.toml` `dependencies = []`)
- **Cloud Spend:** `0.00 CU` (zero Colab rentals; certificate search ran locally on an RTX 5090 Laptop GPU in `105.55 s`, followed by independent pure-stdlib exact exhaustive verification in `8.05 s`)
- **Certificate Archive:** `docs/research/2026-12-31_gpu7_magic_3q_5q_exact_certificates.json` (`800,009` bytes, SHA-256 `5c95fadc8e9eaa1f8b26728f308903011a31be32132388d41bfe191de5f7771a`)
- **Reproduce Independent Verification (Zero Third-Party Dependencies):**
  ```bash
  python3 -m campaigns.magic_polytope_cert --verify-exact-bundle docs/research/2026-12-31_gpu7_magic_3q_5q_exact_certificates.json
  ```

---

## 1. Epistemic Boundary (What Is Verified and What Is Not)

- **Checked by a small pure-stdlib exact-arithmetic checker, NOT by Lean or `kernel.wasm`:** Every certificate in the `24`-state bundle is checked by `guards/magic_farkas_guard.py::verify_exact_rom_certificate` and `validate_exact_magic_bundle` strictly in Python standard-library exact `int`, `fractions.Fraction`, and `QuadRat` (`a + b*sqrt(d)`, `d in {1, 2, 3}`) arithmetic with **zero floating-point trust** and **zero symmetry assumptions inside the verifier**. This is an off-kernel (`KERNEL_AUTHORITY == 0`) exact-arithmetic certificate check — **not** a Lean `v4.37.0` or `nanoda_lib` `kernel.wasm` proof (within the existing repository, only `1q |H>`, `1q |T>`, `2q |CS>`, `3q |CCZ>`, and qutrit `|Strange>` have pure-`CIC_0` `kernel.wasm` closures in `campaigns/magic_polytope_cert.py`).
- **What the checker verifies for every state `rho` on `n in {3, 4, 5}` qubits:**
  1. The `4^n`-component target Pauli expectation vector `b_k = Tr(P_k rho)` matches the independent exact amplitude/Kronecker construction in `campaigns/magic_polytope_cert.py::build_exact_state_target`, has `b_0 == 1`, and satisfies exact quantum purity `sum_k b_k^2 == 2^n`.
  2. **Exact Primal Upper Bound (`RoM(rho) <= U`):** Every support entry carries `n` signed non-identity Pauli generators checked fail-closed for pairwise symplectic commutativity and full `F_2` rank `n`; the exact weights satisfy `sum_j w_j == 1` and exact `4^n`-dimensional Pauli reconstruction `sum_j w_j Tr(P_k s_j) == b_k` for every `k in 0..(4^n - 1)`, yielding `U = sum_j |w_j|`.
  3. **Exact Exhaustive Dual Lower Bound (`RoM(rho) >= L`):** The rational operator `W = (1 / y_den) * sum_k y_num[k] P_k` satisfies `max_{s in stab(n)} |Tr(W s)| <= 1` checked **exhaustively** via exact arbitrary-precision Python integer Walsh–Hadamard transform over **every** pure `n`-qubit stabilizer state enumerated by the canonical Dehaene–De Moor RREF bijection (`135` Lagrangian subspaces / `1,080` states at `n = 3`; `2,295` / `36,720` at `n = 4`; `75,735` / `2,423,520` at `n = 5` — cross-checked identically against H/S/CNOT Clifford-gate BFS for `n = 1, 2, 3`). The lower bound is `L = |sum_k y_num[k] b_k| / y_den`.
  4. **Exact Zero Duality Gap (`gap == U - L == 0`):** All `24/24` archived certificates attain exact strong duality `L == U` (`gap == 0`) with zero rounding error.
- **Role of the untrusted solver (`campaigns/magic_polytope_solver.py`):** Stabilizer-polytope symmetry compression, local RTX 5090 FP64 batched WHT column generation, HiGHS simplex/IPM, multi-prime CRT + Wang reconstruction, and symmetry-orbit primal averaging are used **strictly inside the untrusted witness finder**. None of those routines are trusted by the verifier.
- **Open Frontier Item Left Uncertified:** A 25th catalog state, `5q_cccz1234_cs45` (low-symmetry 5-qubit `CCCZ_0123 CS_34 |+++++>`), is retained in `MAGIC_STATE_CATALOG` but omitted from the certified bundle because its compressed LP did not polish to an exact zero-gap dual within the solver budget.

---

## 2. Comparison Against Heinrich & Gross (`arXiv:1807.10296v3`) and Howard & Campbell (`arXiv:1609.07488v2`)

Both primary references were opened directly from arXiv TeX sources (zero `anc/` code or data copied; 100% clean-room implementation):
- **Heinrich & Gross (`arXiv:1807.10296v3`, *Quantum* 3, 132, 2019):** Table 1 enumerates `|stab(1..5)| = 6, 60, 1080, 36720, 2423520` and symmetry-projected vertex counts for `|H>^{\otimes n}` (`2, 4, 8, 13, 32`) and `|T>^{\otimes n}` (`2, 4, 6, 12, 22`); Figs. 7–8 report **5-decimal floating-point** Robustness-of-Magic values ONLY for `|H>^{\otimes 1..5}` (`1.41422, 1.74754, 2.21896, 2.86274, 3.68705`) and `|T>^{\otimes 1..5}` (`1.73206, 2.23206, 3.09808, 4.33100, 6.04494`), with zero exact symbolic formulas and zero exact rational primal+dual certificates. Their paper does not tabulate `|CCZ>`, `|Hoggar>`, `|J_{U_2}>`, `|CCCZ>`, `|CCCCZ>`, `|CS>^{\otimes 2}`, `|CS> \otimes |CCZ>`, `|H> \otimes |CCZ>`, W states, Dicke states, or CS-ring / overlapping-CCZ states.
- **Howard & Campbell (`arXiv:1609.07488v2`, *PRL* 118, 090501, 2017):** Eqs. (45)–(57) and Table III give exact symbolic formulas for `|H>^{\otimes 1..4}` and `|T>^{\otimes 1..4}`, numerical `R(|H>^{\otimes 5}) \approx 3.68705` (noting in Eq. 49 no neat symbolic expression was written), and multi-qubit values `|CS> = 11/5`, `|CCZ> = 23/9`, `|Hoggar> = 19/5`, and `|J_{U_2}> = 23/5` (without machine-checkable exact full-polytope primal+dual certificate files).
- **Convention note on `|H>`:** Following Heinrich & Gross Eq. (11), `|H>` here denotes `T|+>` with Bloch vector `(1, 1, 0)/sqrt(2)`, which is Clifford-equivalent to the Hadamard eigenstate `(1, 0, 1)/sqrt(2)` and has identical Robustness of Magic for every `n`. `|T>` denotes the state with Bloch vector `(1, 1, 1)/sqrt(3)`.

> **Added in the review, 31 December 2026.** "Not in H&G or H&C" means these two papers only. It is not a claim that a value is new. Hamaguchi, Hamada and Yoshioka (*Handbook for Quantifying Robustness of Magic*, Quantum 8, 1461 (2024), arXiv:2311.01362) compute this measure numerically for arbitrary states of up to `7` qubits, and that work was not compared here.
>
> **Order of the qubits.** For states built from amplitudes, `b[0]` in the program is the rightmost letter of a Pauli string. So `4q_ccz123_cs34` is stored with its qubits in reverse order. Its value does not depend on the order.
>
> **A second program** (not in this repository) listed all stabilizer groups in another way, by applying Clifford gates until no new group appeared, and checked both bounds of all `24` states in exact arithmetic with the same result. It also rebuilt `22` of the `24` states from their definitions; `3q_hoggar` and `4q_choi_u2` were not rebuilt.

### Classification of the `24` Certified States (`6` `n=3`, `10` `n=4`, `8` `n=5`)

1. **`6` Heinrich & Gross (`1807.10296`) Calibrations & Exact-Certificate Upgrades (`in_hg = 1`):**
   - `3q_h_tensor3`, `3q_t_tensor3`, `4q_h_tensor4`, `4q_t_tensor4`: match both H&G Figs. 7–8 and H&C Eqs. (45)–(48) identically, upgraded to standalone exact zero-gap primal+dual certificates verified over all `1,080` / `36,720` states.
   - **`5q_h_tensor5` (`(1075 + 1701*sqrt(2)) / 944 = 3.68705219...`):** Upgrades H&G Fig. 7's 5-decimal `3.68705` and H&C Eq. (49)'s numerical-only value to an exact closed-form `Q(sqrt(2))` value with an exact zero-gap primal (`499` states) + exhaustive dual (`y_den = 1888`) certificate over all `2,423,520` 5-qubit stabilizer states.
   - **`5q_t_tensor5` (`(105 + 72*sqrt(3)) / 38 = 6.04493837...`):** Upgrades H&G Fig. 8's 5-decimal `6.04494` to an exact closed-form `Q(sqrt(3))` value with an exact zero-gap primal (`3,726` states across `6` symmetry orbits) + exhaustive dual (`y_den = 456`) certificate over all `2,423,520` 5-qubit stabilizer states.
2. **`3` Howard & Campbell (`1609.07488`) Multi-Qubit States Absent from H&G (`in_hg = 0, in_hc = 1`):**
   - `3q_ccz` (`23/9`, also proved in `kernel.wasm` on `main`), `3q_hoggar` (`19/5`), and `4q_choi_u2` (`23/5`), each with exact zero-gap full-polytope primal+dual certificates.
3. **`15` States Absent from Both Heinrich & Gross (`1807.10296`) and Howard & Campbell (`1609.07488`) (`in_hg = 0, in_hc = 0`):**
   - **3 qubits (`2` not in either paper):** `3q_w3 = 5/3` (`supp = 3`, `y_den = 3`), `3q_cs_tri = 11/5` (`supp = 10`, `y_den = 5`).
   - **4 qubits (`7` not in either paper):** `4q_cccz = 7/2`, `4q_cs_tensor2 = 79/19` (strict submultiplicativity vs `(11/5)^2 = 121/25`: exact gap `324/475`), `4q_w4 = 23/9`, `4q_dicke_4_2 = 5/3` (`supp = 3`, `y_den = 6`), `4q_cs_ring4 = 23/9`, `4q_ccz123_cs34 = 4`, `4q_h_otimes_ccz = (55 + 106*sqrt(2))/63` (strict submultiplicativity vs `(23/9)*sqrt(2)`).
   - **5 qubits (`6` not in either paper):** `5q_ccccz = 43/12`, `5q_cs_otimes_ccz = 320/63` (strict submultiplicativity vs `(11/5)*(23/9) = 253/45`: exact gap `19/35`), `5q_w5 = 31/9`, `5q_dicke_5_2 = 3` (`supp = 12`, `y_den = 408`), `5q_ccz123_ccz345 = 53/13`, `5q_cs_ring5 = 117/32`.

---

## 3. Complete Verified Certificate Table (`24/24` Exact Zero-Gap Strong Duality)

Every row below matches `docs/research/2026-12-31_gpu7_magic_3q_5q_exact_certificates.json` and pure-stdlib `verify_exact_magic_bundle` output verbatim (`gap = 0` on all `24` rows):

| `state_id` | `n` | Field | Scope vs H&G / H&C | Exact `RoM` (`L = U`, `gap = 0`) | Decimal (8 dp) | Primal Supp | Dual `y_den` | `d_orb` | CG Iters | Solver `t` (s) |
| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `3q_ccz` | 3 | `Q` | H&C upgrade (not H&G; `kernel.wasm` on `main`) | `23/9` | `2.55555556` | `38` | `9` | `13` | `3` | `0.28` |
| `3q_hoggar` | 3 | `Q` | H&C Eq. 53 upgrade (not H&G) | `19/5` | `3.80000000` | `64` | `5` | `64` | `2` | `0.04` |
| `3q_h_tensor3` | 3 | `Q_sqrt2` | H&G Fig. 7 / H&C calibration + exact cert | `(1/3 + 4/3*sqrt(2))` | `2.21895142` | `26` | `12` | `4` | `2` | `0.01` |
| `3q_t_tensor3` | 3 | `Q_sqrt3` | H&G Fig. 8 / H&C calibration + exact cert | `(1/2 + 3/2*sqrt(3))` | `3.09807621` | `51` | `12` | `4` | `1` | `0.01` |
| `3q_w3` | 3 | `Q` | Not in H&G or H&C | `5/3` | `1.66666667` | `3` | `3` | `6` | `1` | `0.01` |
| `3q_cs_tri` | 3 | `Q` | Not in H&G or H&C | `11/5` | `2.20000000` | `10` | `5` | `10` | `2` | `0.01` |
| `4q_h_tensor4` | 4 | `Q_sqrt2` | H&G Fig. 7 / H&C calibration + exact cert | `(3/5 + 8/5*sqrt(2))` | `2.86274170` | `80` | `20` | `5` | `4` | `0.05` |
| `4q_t_tensor4` | 4 | `Q_sqrt3` | H&G Fig. 8 / H&C calibration + exact cert | `(13/11 + 20/11*sqrt(3))` | `4.33100147` | `202` | `66` | `5` | `3` | `0.19` |
| `4q_choi_u2` | 4 | `Q` | H&C Eq. 57 upgrade (not H&G) | `23/5` | `4.60000000` | `256` | `10` | `136` | `6` | `0.80` |
| `4q_cccz` | 4 | `Q` | Not in H&G or H&C | `7/2` | `3.50000000` | `241` | `9` | `22` | `4` | `0.75` |
| `4q_cs_tensor2` | 4 | `Q` | Not in H&G or H&C | `79/19` | `4.15789474` | `134` | `76` | `31` | `7` | `0.15` |
| `4q_w4` | 4 | `Q` | Not in H&G or H&C | `23/9` | `2.55555556` | `43` | `18` | `10` | `3` | `0.04` |
| `4q_dicke_4_2` | 4 | `Q` | Not in H&G or H&C | `5/3` | `1.66666667` | `3` | `6` | `7` | `1` | `0.03` |
| `4q_cs_ring4` | 4 | `Q` | Not in H&G or H&C | `23/9` | `2.55555556` | `27` | `36` | `31` | `5` | `0.07` |
| `4q_ccz123_cs34` | 4 | `Q` | Not in H&G or H&C | `4` | `4.00000000` | `227` | `8` | `160` | `12` | `1.59` |
| `4q_h_otimes_ccz` | 4 | `Q_sqrt2` | Not in H&G or H&C | `(55/63 + 106/63*sqrt(2))` | `3.25248631` | `154` | `63` | `40` | `5` | `0.15` |
| `5q_h_tensor5` | 5 | `Q_sqrt2` | H&G Fig. 7 / H&C Eq. 49 exact symbolic upgrade | `(1075/944 + 1701/944*sqrt(2))` | `3.68705219` | `499` | `1888` | `6` | `7` | `2.00` |
| `5q_t_tensor5` | 5 | `Q_sqrt3` | H&G Fig. 8 exact symbolic upgrade | `(105/38 + 36/19*sqrt(3))` | `6.04493837` | `3726` | `456` | `6` | `4` | `2.38` |
| `5q_ccccz` | 5 | `Q` | Not in H&G or H&C | `43/12` | `3.58333333` | `48` | `11298` | `34` | `14` | `10.87` |
| `5q_cs_otimes_ccz` | 5 | `Q` | Not in H&G or H&C | `320/63` | `5.07936508` | `809` | `126` | `200` | `84` | `54.73` |
| `5q_w5` | 5 | `Q` | Not in H&G or H&C | `31/9` | `3.44444444` | `90` | `360` | `14` | `4` | `0.45` |
| `5q_dicke_5_2` | 5 | `Q` | Not in H&G or H&C | `3` | `3.00000000` | `12` | `408` | `14` | `4` | `0.39` |
| `5q_ccz123_ccz345` | 5 | `Q` | Not in H&G or H&C | `53/13` | `4.07692308` | `102` | `731720770560` | `123` | `71` | `18.26` |
| `5q_cs_ring5` | 5 | `Q` | Not in H&G or H&C | `117/32` | `3.65625000` | `177` | `32` | `68` | `26` | `2.39` |

### Notable Certified Patterns Across `n = 3..5`

- **Exact 5-qubit tensor-power symbolic forms:** `R(|H>^{\otimes 5}) = (1075 + 1701*sqrt(2))/944` and `R(|T>^{\otimes 5}) = (105 + 72*sqrt(3))/38`, closing the 5-decimal numerical values of Heinrich & Gross Figs. 7–8 (`3.68705` and `6.04494`) and Howard & Campbell Eq. (49) with exact zero-gap primal+dual certificates verified across all `2,423,520` stabilizer states.
- **Clifford-hierarchy `|C^{n-1}Z>` exact sequence:** `|CS> = 11/5` (`n=2`), `|CCZ> = 23/9` (`n=3`), `|CCCZ> = 7/2` (`n=4`), `|CCCCZ> = 43/12` (`n=5`).
- **W-state and Dicke-state exact values:** `|W_3> = 5/3`, `|W_4> = 23/9`, `|W_5> = 31/9`; `|D_4^2> = 5/3` (attained by only `3` stabilizer states out of `36,720`), `|D_5^2> = 3` (attained by only `12` stabilizer states out of `2,423,520`).
- **Exact strict submultiplicativity witnesses:**
  - `R(|CS>^{\otimes 2}) = 79/19 < (11/5)^2 = 121/25` (exact gap `324/475 = 0.68210526...`).
  - `R(|CS> \otimes |CCZ>) = 320/63 < (11/5)*(23/9) = 253/45` (exact gap `19/35 = 0.54285714...`).
  - `R(|H> \otimes |CCZ>) = (55 + 106*sqrt(2))/63 < (23/9)*sqrt(2)` (`3.25248631... < 3.61410133...`).
- **CS-cycle sequence:** `|CS_tri> = 11/5` (`n=3`), `|CS_ring4> = 23/9` (`n=4`), `|CS_ring5> = 117/32` (`n=5`).
