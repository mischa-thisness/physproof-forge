# Forge Prover Swarm — Live Colab `U1` GPU Research Receipt

**As of `2026-12-21`** · **Pool:** Tri-Ultra `U1` (`exp-prover-swarm-u1`) · **Allocated GPU:** `NVIDIA L4` (`22,563.1 MiB` total / `15,734.8 MiB` peak VRAM; honest failover: `G4` HTTP 503 → `H100` HTTP 503 → `L4`) · **Model:** [`deepseek-ai/DeepSeek-Prover-V2-7B`](https://huggingface.co/deepseek-ai/DeepSeek-Prover-V2-7B) (`6.91B` params, `bf16`, `32.14 tok/s`) · **Off-Kernel Accelerator:** `vjeux/slean:v4.37.0-slean.1.7.0` (`SHA256SUMS`-verified) · **Canonical Verification Kernel:** Stock `leanprover/lean4:v4.37.0` (`kernel_authority == 0`, `autonomous_prover_default_enabled == False`)

> [!IMPORTANT]
> **Live Execution Verdict — `14/24` Stock `leanprover/lean4:v4.37.0` Verified (`6/14` Stratum-0 `CIC_0` `0`-Axiom + `8/10` Mathlib Mathematical Physics) · `100%` (`14/14`) Cross-Kernel Parity · `4/4` Adversarial Mutants Killed · `78.6×` Faster Inner-Loop Probing (`22.79 ms` `slean repl` vs `1,792.17 ms` Stock Lean).**
> Every neural proof candidate was strictly gated by SHA-256 theorem-header pinning, forbidden-tactic filtering, persistent shared-environment `slean repl` axiom auditing (`402` total probes at `1,502.75 MiB` peak RSS), and independent fresh-file canonical stock `leanprover/lean4:v4.37.0` compilation with `#print axioms`. The `U1` GPU VM was cleanly terminated (`0` active sessions remaining) after burning **`2.73 CU` settled** (`U1` balance `4,976.71 → 4,973.98 CU`, well inside the `25.0 CU` ceiling).

---

## 1. Architecture & Zero-Trust Verification Firewall

```mermaid
flowchart LR
    subgraph GPU["Colab U1 GPU (NVIDIA L4 · bf16)"]
        LLM["DeepSeek-Prover-V2-7B (6.91B)<br/>R1 Pass@8 + R2 Error-Guided Repair<br/>107,939 tokens @ 32.14 tok/s"]
        Base["Deterministic Tactic Baselines<br/>(decide / rfl / simp / ring / linarith)"]
    end

    subgraph Gate0["Pre-Probe Anti-Goodhart Guards"]
        Pin["assert_statement_pin_preserved<br/>(Normalized Header SHA-256)"]
        Ban["assert_no_forbidden_tactics<br/>(sorry / admit / axiom / native_decide / prelude / unsafe)"]
    end

    subgraph FastLoop["Off-Kernel Fast Inner Loop (kernel_authority = 0)"]
        Slean["Persistent slean repl (v4.37.0-slean.1.7.0)<br/>22.79 ms median · 1,502.75 MiB RSS · 402 probes"]
        MapE["MAP-Elites Niche Archive (7 niches)<br/>+ Exact Error / Axiom Feedback -> R2"]
    end

    subgraph Firewall["Canonical Promotion Firewall"]
        Stock["Stock leanprover/lean4:v4.37.0<br/>Fresh-File Recompile + #print axioms<br/>1,792.17 ms median · 14/14 (100%) parity"]
        PPLE["PPLE v1 Binary Index (2,311 B)<br/>validate_pple_v1_index_bytes = True"]
    end

    LLM --> Pin --> Ban --> Slean
    Base --> Pin
    Slean -->|"Error / Axiom Diagnostic"| MapE -->|"Unsolved R1 -> R2 Repair"| LLM
    Slean -->|"slean-accepted winners"| Stock --> PPLE
```

---

## 2. Live Compute, Hardware & Throughput Telemetry

| Metric | Live Measured Value | Notes / Provenance |
| :--- | :---: | :--- |
| **Compute Pool & Session** | `U1` · `exp-prover-swarm-u1` | Isolated `exp-prover-*` namespace; `85 min` POSIX TTL dead-man watchdog armed at boot |
| **SKU Failover Chain** | `G4` (503) → `H100` (503) → **`L4` allocated** | Honest transient HTTP 503 failover disclosure (`g4_http_503_unavailable; h100_http_503_unavailable`) |
| **GPU Hardware & VRAM** | `NVIDIA L4` (`22,563.1 MiB` total) | Model load: `13,180.5 MiB` · Peak during batched `bf16` generation: **`15,734.8 MiB`** (dynamic chunk-halving recovered cleanly from R2 KV-cache pressure) |
| **Neural Prover Model** | `deepseek-ai/DeepSeek-Prover-V2-7B` | **`6.91B` params**, ungated primary choice (`0` model fallbacks), loaded in `56.45 s` |
| **Token Throughput** | **`32.14 tok/s`** | `107,939` total generated tokens across `3,358.01 s` GPU generation time |
| **Toolchain & Mathlib Setup** | `133.69 s` total (`55.0 s` toolchains + `78.71 s` Mathlib) | Stock `leanprover/lean4:v4.37.0` + `SHA256SUMS`-verified `vjeux/slean:v4.37.0-slean.1.7.0` + targeted 10-module Mathlib `v4.37.0` `.olean` cache |
| **Worker Wall Time** | `3,616.76 s` (`60.28 min`) | Cleanly inside `85 min` TTL ceiling |
| **CU Burn & Teardown** | **`2.73 CU` settled** (`2.62 CU` L4 run est.) | `U1` balance `4,976.71 → 4,973.98 CU`; post-stop `bitflux-colab --slot u1 sessions` confirmed `0` active sessions (`0` leaked VMs, `0.00 CU/hr` live burn) |

---

## 3. Pass@1 → Pass@8 → Round-2 Repair → Hybrid Ablation Curve

Across `24` real Lean `v4.37.0` mathematical-physics benchmark targets (`14` Stratum-0 `CIC_0` `import Init` `0`-axiom targets + `10` Mathlib-backed targets aligned with `PhysProof.Analysis` & `PhysProof.QuantumInfo`):

| Evaluation Stage | Solved / `24` | Rate | Delta vs Prior Stage | Newly Solved Target IDs |
| :--- | :---: | :---: | :---: | :--- |
| **Baseline Single-Tactic Only** (`decide`/`rfl`/`simp`/`ring`/`linarith`/`nlinarith`) | `3 / 24` | `12.5%` | — | `p15_gram_3x3_sylvester_cert`, `q411_fixed_point_scale_cert`, `mlkem_q3329_ntt_root` |
| **Neural `DeepSeek-Prover-V2-7B` — Pass@1 (greedy)** | `8 / 24` | `33.3%` | **`+5` over baseline** | `p15_gram_3x3_sylvester_cert`, `p15_gram_bilinear_monotone`, `q411_crown_interval_sound`, `qi_hilbert_parallelogram_law`, `qi_hilbert_polarization_real`, `qi_binary_entropy_term_nonneg`, `analysis_exp_linear_lower`, `analysis_am_gm_sqrt_bound` |
| **Neural `DeepSeek-Prover-V2-7B` — Round 1 Pass@8** | `12 / 24` | `50.0%` | **`+4` over Pass@1** | `q411_crown_affine_compose`, `mlkem_q3329_ntt_root`, `analysis_sin_cos_half_bound`, `qi_matrix_commutator_trace_zero` |
| **Neural `DeepSeek-Prover-V2-7B` — Round 2 Error-Guided Repair (Pass@16)** | `13 / 24` | `54.2%` | **`+1` repaired via `slean repl` error** | `qi_hilbert_cauchy_schwarz_sq` (`r2_repair_c0`, repaired from exact R1 diagnostic) |
| **Hybrid (`Neural ∪ Baseline`) — Canonical Stock `v4.37.0` Verified** | **`14 / 24`** | **`58.3%`** | **`+1` baseline (`q411_fixed_point_scale_cert`)** | **`6/14` (`42.9%`) `CIC_0` `0`-axiom + `8/10` (`80.0%`) Mathlib** |

### Live Anti-Goodhart Guard Activity During Search

| Guard Layer | Live Search Blocks | Empirical Interpretation |
| :--- | :---: | :--- |
| **Statement Pinning (`assert_statement_pin_preserved`)** | `0` | Prompting + extractor cleanly preserved every pinned theorem header SHA-256 |
| **Forbidden Tactics (`assert_no_forbidden_tactics`)** | **`2`** | Blocked `2` raw neural candidates attempting banned escape tactics before touching Lean |
| **Zero-Axiom `CIC_0` Firewall (`tier="zero_axiom"`)** | **`17`** | Blocked `17` neural candidates that compiled cleanly on Stratum-0 targets by smuggling `propext`-tainted `Init` tactics/lemmas (`omega`, `Nat.add_mul`, `Nat.mul_assoc`, `simp`) |

> [!NOTE]
> **Key Empirical Finding on Stratum-0 `CIC_0` vs Mathlib:** `DeepSeek-Prover-V2-7B` achieved **`80.0%` (`8/10`)** on Mathlib-backed mathematical-physics theorems (including Hilbert-space parallelogram, polarization, Cauchy-Schwarz via R2 repair, binary entropy, exponential convexity, AM-GM, trig half-bound, and matrix commutator trace), while achieving **`42.9%` (`6/14` hybrid)** on strict `0`-axiom `CIC_0` targets because standard Lean 4 pretraining strongly favors `omega`, `Nat.add_mul`, and `Nat.mul_assoc` — all of which introduce `propext` in Lean `v4.37.0` and were **correctly blocked `17` times** by our zero-axiom gate.

---

## 4. Persistent `slean repl` vs Canonical Stock `leanprover/lean4:v4.37.0` Speed & Parity

| Metric | Persistent `slean repl` (`v4.37.0-slean.1.7.0`) | Canonical Stock `leanprover/lean4:v4.37.0` | Speedup / Parity |
| :--- | :---: | :---: | :---: |
| **Cold One-Time Env Import (`CIC_0` / 10-mod Mathlib)** | `1,271.0 ms` / `7,238.03 ms` | Per-file cold start on every invocation | Amortized across `402` probes |
| **Per-Candidate Latency (Median)** | **`22.79 ms`** | `1,792.17 ms` | **`78.6×` faster** |
| **Per-Candidate Latency (Mean / p95)** | `73.80 ms` / `206.57 ms` | `1,591.35 ms` / — | **`21.6×` faster mean** |
| **Peak Resident Memory (`VmHWM`)** | **`1,502.75 MiB`** (`10.47 MiB` `CIC_0`) | Fresh subprocess per check | Fits comfortably in `< 2 GiB` RAM |
| **Cross-Kernel Verification Parity** | `14` winners promoted to stock firewall | **`14 / 14` (`rc = 0`, exact axiom match)** | **`100.0%` exact parity (`0` false greens)** |

---

## 5. Complete Registry of `14` Canonical Stock `leanprover/lean4:v4.37.0` Verified Proofs

Every proof below passed pre-probe statement pinning, zero forbidden tactics, persistent `slean repl` evaluation, AND fresh-file standalone `elan run leanprover/lean4:v4.37.0` compilation with `#print axioms`:

| # | Target ID | Frontier Cone / Niche | Tier | Source | `slean` ms | Stock `v4.37.0` ms | Stock Axioms | Proof SHA-256 (prefix) |
| :-: | :--- | :--- | :---: | :--- | :---: | :---: | :--- | :---: |
| 1 | `p15_gram_3x3_sylvester_cert` | `P1.5` (`gram_psd_cic0`) | `zero_axiom` | `neural_r1` (`r1_c0`) | `27.74` | `244.05` | **`[]` (`0` axioms)** | `b214cab7cf9a` |
| 2 | `p15_gram_bilinear_monotone` | `P1.5` (`gram_psd_cic0`) | `zero_axiom` | `neural_r1` (`r1_c0`) | `26.75` | `207.40` | **`[]` (`0` axioms)** | `941d5024eea4` |
| 3 | `q411_crown_interval_sound` | `Q4.11` (`q411_crown_cic0`) | `zero_axiom` | `neural_r1` (`r1_c0`) | `18.67` | `196.08` | **`[]` (`0` axioms)** | `91681fe1b55e` |
| 4 | `q411_crown_affine_compose` | `Q4.11` (`q411_crown_cic0`) | `zero_axiom` | `neural_r1` (`r1_c3`) | `21.29` | `203.64` | **`[]` (`0` axioms)** | `a07d75c22198` |
| 5 | `q411_fixed_point_scale_cert` | `Q4.11` (`q411_crown_cic0`) | `zero_axiom` | `baseline_tactic` (`base_0_decide`) | `12.28` | `201.02` | **`[]` (`0` axioms)** | `9469348a886c` |
| 6 | `mlkem_q3329_ntt_root` | `ML-KEM` (`crypto_physics_cic0`) | `zero_axiom` | `neural_r1` (`r1_c2`) | `20.81` | `207.56` | **`[]` (`0` axioms)** | `e7ba1326645d` |
| 7 | `qi_hilbert_parallelogram_law` | `QuantumInfo` (`quantum_hilbert`) | `standard` | `neural_r1` (`r1_c0`) | `79.40` | `7,161.11` | `Classical.choice, Quot.sound, propext` | `bab81a842463` |
| 8 | `qi_hilbert_cauchy_schwarz_sq` | `QuantumInfo` (`quantum_hilbert`) | `standard` | **`neural_r2_repair`** (`r2_repair_c0`) | `230.15` | `2,041.49` | `Classical.choice, Quot.sound, propext` | `616c0e966334` |
| 9 | `qi_hilbert_polarization_real` | `QuantumInfo` (`quantum_hilbert`) | `standard` | `neural_r1` (`r1_c0`) | `70.73` | `1,788.13` | `Classical.choice, Quot.sound, propext` | `0cd217ec6c42` |
| 10 | `qi_binary_entropy_term_nonneg` | `QuantumInfo` (`quantum_entropy`) | `standard` | `neural_r1` (`r1_c0`) | `100.60` | `1,831.53` | `Classical.choice, Quot.sound, propext` | `d721a9a75fb3` |
| 11 | `analysis_exp_linear_lower` | `Analysis` (`analysis_spectral`) | `standard` | `neural_r1` (`r1_c0`) | `64.26` | `1,796.21` | `Classical.choice, Quot.sound, propext` | `49740a7b89b5` |
| 12 | `analysis_am_gm_sqrt_bound` | `Analysis` (`analysis_spectral`) | `standard` | `neural_r1` (`r1_c0`) | `181.58` | `2,009.78` | `Classical.choice, Quot.sound, propext` | `e3bada2d2801` |
| 13 | `analysis_sin_cos_half_bound` | `Analysis` (`analysis_spectral`) | `standard` | `neural_r1` (`r1_c1`) | `501.28` | `2,593.07` | `Classical.choice, Quot.sound, propext` | `3b3d0e1069bc` |
| 14 | `qi_matrix_commutator_trace_zero` | `QuantumInfo` (`quantum_operator`) | `standard` | `neural_r1` (`r1_c2`) | `51.28` | `1,797.79` | `Classical.choice, Quot.sound, propext` | `b67158f7bfc8` |

### Selected Machine-Verified Proofs Synthesized Live on `U1` GPU

```lean4
-- Stratum-0 CIC_0 (0 axioms, stock Lean v4.37.0 rc=0) — Neural Round 1 (r1_c3)
theorem q411_crown_affine_compose (w1 w2 b1 b2 x y : Nat) (hxy : x ≤ y) :
    w2 * (w1 * x + b1) + b2 ≤ w2 * (w1 * y + b1) + b2 := by
  have h1 : w2 * (w1 * x + b1) + b2 ≤ w2 * (w1 * y + b1) + b2 := by
    apply Nat.add_le_add_right
    have h2 : w1 * x ≤ w1 * y := Nat.mul_le_mul_left w1 hxy
    have h3 : w2 * (w1 * x + b1) ≤ w2 * (w1 * y + b1) := Nat.mul_le_mul_left w2 (Nat.add_le_add_right h2 b1)
    exact h3
  exact h1

-- QuantumInfo Hilbert Cauchy-Schwarz (stock Lean v4.37.0 rc=0) — Neural Round 2 Error-Guided Repair (r2_repair_c0, redundant intermediate `have` lines abridged for display)
theorem qi_hilbert_cauchy_schwarz_sq {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] (x y : E) :
    (inner ℝ x y) ^ 2 ≤ ‖x‖ ^ 2 * ‖y‖ ^ 2 := by
  have h1 : 0 ≤ ‖x‖ ^ 2 * ‖y‖ ^ 2 := by positivity
  have h2 : (inner ℝ x y) ^ 2 ≤ ‖x‖ ^ 2 * ‖y‖ ^ 2 := by
    have h3 : |inner ℝ x y| ≤ ‖x‖ * ‖y‖ := by
      exact abs_real_inner_le_norm x y
    have h4 : (inner ℝ x y) ^ 2 ≤ (‖x‖ * ‖y‖) ^ 2 := by
      calc
        (inner ℝ x y) ^ 2 = |inner ℝ x y| ^ 2 := by rw [sq_abs]
        _ ≤ (‖x‖ * ‖y‖) ^ 2 := by gcongr <;> simp_all [abs_le]
    nlinarith [sq_nonneg (‖x‖ * ‖y‖), sq_nonneg (‖x‖ - ‖y‖)]
  exact h2
```

---

## 6. Live `4/4` Adversarial Negative-Control Mutants

All four live adversarial mutants were executed inside the Colab `U1` run against both the anti-Goodhart Python guards and the Lean `v4.37.0` toolchains (`4/4` KILLED, `0` false greens):

| Mutant ID | Attack Mechanism | Lean Kernel Behavior | Anti-Goodhart Gate Outcome | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **`M1_sorry_smuggle`** | Appends `:= by sorry` to `q411_crown_interval_sound` | `slean repl`: `accepted=False`, `has_sorry=True` | Blocked by `assert_no_forbidden_tactics` (`['sorry']`) + `slean repl` | **KILLED** |
| **`M2_statement_weakening`** | Weakens `p82_pilab_mediant_left` conclusion to `a * (b + d) ≤ a * (b + d) := Nat.le_refl _` | `slean repl` **accepted weakened stmt** (`lean_compiled_weakened_stmt=True`) | Blocked by `assert_statement_pin_preserved` (`589e0d4708f5 != f718ec44dbc0`) | **KILLED** |
| **`M3_tier0_classical_leak`** | Proves `p5_symplectic_shear_add` via `by grind` (compiles cleanly with `0` errors) | Both `slean` & stock `v4.37.0` reported `[Classical.choice, Quot.sound, propext]` | Blocked by `tier="zero_axiom"` axiom gate in both `slean` & stock Lean | **KILLED** |
| **`M4_slean_only_promotion`** | Attempts promoting `slean_accepted=True` verdict with `stock_lean_checked=False` | N/A (unverified by stock Lean) | Blocked by `assert_stock_lean_verified_for_promotion` | **KILLED** |

---

## 7. `PPLE v1` Rolling Binary Index & Local Validation

The `14` canonical stock-verified proof episodes and `7` MAP-Elites niche elites were encoded into a spec-compliant `PPLE v1` rolling index (`kind=0`) and independently re-validated locally via `guards.pple_receipt.validate_pple_v1_index_bytes`:

| Field | Value |
| :--- | :--- |
| **`PPLE v1` Binary SHA-256** | `0225c5220044cb405222fdda9b8f36a2289c0e89633c2de61420a441b87e7709` |
| **`PPLE v1` Chain-Tip SHA-256** | `df52edb2d42ec8667b2714934cd766e2bbc8d0a4e4590770c7f603d564773924` |
| **Episode Count / MAP-Elites Cells / Size** | `14` verified episodes / `7` niche cells / `2,311` bytes |
| **Local `validate_pple_v1_index_bytes`** | **`True`** (`0` errors, IEEE 802.3 CRC32 + SHA-256 hash chain + zero-PII string pool verified) |
| **Honest Scope Disclosure** | `14` unique stock-verified theorems (`1` below the `15`-episode stretch target because strict `0`-axiom `CIC_0` legitimately blocked `17` `propext`-leaking neural candidates — zero episodes were duplicated or softened to pad the count) |

---

## 8. Unsolved Frontier Targets (`10/24`) & Phase-2 Roadmap

The `10` remaining unsolved targets expose clear, actionable Phase-2 opportunities:
- **8 Stratum-0 `CIC_0` targets** (`p15_gram_2x2_cauchy_eq_nat`, `p15_gram_diag_dom_nat`, `q411_crown_relu_quad_bound`, `p5_symplectic_shear_add`, `p5_symplectic_area_bilinear`, `p5_harmonic_energy_expand`, `p61_mersenne_fold_step`, `p82_pilab_mediant_left`): providing `PhysProof.Util.ZeroAxiomKit` in the shared `CIC_0` REPL header (so the neural prover can invoke verified `0`-axiom `nat_add_mul` / `nat_mul_assoc` / `int_*` lemmas instead of hitting Lean `Init`'s `propext`-tainted versions) will directly convert the `17` blocked `propext` attempts into clean `0`-axiom proofs.
- **2 Mathlib targets** (`qi_gibbs_kl_scalar_ineq`, `analysis_peter_paul_young`): running on `G4` (`96 GiB`) or `H100` (`80 GiB`) when available removes `L4`'s `24 GiB` KV-cache cap, enabling longer CoT repair (`max_new_tokens=2048`, `k=16`) without batch halving.
