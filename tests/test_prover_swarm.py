"""Fast, hermetic, pure-stdlib unit tests for `forge.prover_swarm` anti-Goodhart guards."""
from __future__ import annotations

import hashlib
import io
import json
import unittest
from contextlib import redirect_stdout

from campaigns.colab_runner import SiblingSessionProtectionError
from forge.prover_swarm import (
    AUTONOMOUS_PROVER_DEFAULT_ENABLED,
    BENCHMARK_TARGETS,
    DEFAULT_PROVER_SESSION_NAME,
    KERNEL_AUTHORITY,
    MAX_PROVER_TTL_MINUTES,
    ForbiddenTacticError,
    PromotionFirewallError,
    ProverSwarmUnarmedError,
    ProverVerificationResult,
    StatementPinViolationError,
    assert_no_forbidden_tactics,
    assert_prover_session_safe_to_stop,
    assert_prover_swarm_armed,
    assert_statement_pin_preserved,
    assert_stock_lean_verified_for_promotion,
    build_dry_run_plan,
    build_prover_pple_v1_index,
    main,
    render_prover_watchdog_script,
    render_remote_prover_swarm_script,
)
from guards.pple_receipt import assert_zero_pii, validate_pple_v1_index_bytes


def _sample_verified_result(
    *,
    target_id: str = "q411_crown_interval_sound",
    tier: str = "zero_axiom",
    stock_checked: bool = True,
    stock_rc: int | None = 0,
    stock_verified: bool = True,
    stock_axioms: tuple[str, ...] = (),
    statement_pin_ok: bool = True,
    forbidden_tactics_ok: bool = True,
    kernel_authority: int = 0,
) -> ProverVerificationResult:
    proof_code = (
        "theorem q411_crown_interval_sound (w lo x hi : Nat)\n"
        "    (hlo : lo ≤ x) (hhi : x ≤ hi) :\n"
        "    w * lo ≤ w * x ∧ w * x ≤ w * hi :=\n"
        "  ⟨Nat.mul_le_mul_left w hlo, Nat.mul_le_mul_left w hhi⟩"
    )
    return ProverVerificationResult(
        target_id=target_id,
        candidate_id="r1_c0",
        source="neural_r1",
        round_idx=1,
        tier=tier,
        slean_accepted=True,
        slean_elapsed_ms=28.4,
        slean_axioms=stock_axioms,
        slean_errors=(),
        statement_pin_ok=statement_pin_ok,
        forbidden_tactics_ok=forbidden_tactics_ok,
        stock_lean_checked=stock_checked,
        stock_lean_rc=stock_rc,
        stock_lean_verified=stock_verified,
        stock_lean_elapsed_ms=640.0,
        stock_lean_axioms=stock_axioms,
        stock_lean_errors=(),
        proof_code=proof_code,
        proof_sha256=hashlib.sha256(proof_code.encode("utf-8")).hexdigest(),
        kernel_authority=kernel_authority,
    )


class TestProverSwarmGuards(unittest.TestCase):
    def test_benchmark_bank_has_ge_20_targets_and_valid_pins(self) -> None:
        self.assertGreaterEqual(len(BENCHMARK_TARGETS), 20)
        cic0 = [t for t in BENCHMARK_TARGETS if t.tier == "zero_axiom"]
        mathlib = [t for t in BENCHMARK_TARGETS if t.tier == "standard"]
        self.assertGreaterEqual(len(cic0), 12)
        self.assertGreaterEqual(len(mathlib), 8)
        self.assertEqual(len({t.target_id for t in BENCHMARK_TARGETS}), len(BENCHMARK_TARGETS))
        for t in BENCHMARK_TARGETS:
            self.assertEqual(len(t.statement_sha256), 64)
            if t.tier == "zero_axiom":
                self.assertEqual(t.imports, ())
            else:
                self.assertGreater(len(t.imports), 0)
        plan = build_dry_run_plan()
        self.assertEqual(plan["kernel_authority"], 0)
        self.assertFalse(plan["autonomous_prover_default_enabled"])
        assert_zero_pii(json.dumps(plan, sort_keys=True), context="test_plan")

    def test_statement_pin_accepts_valid_proof_body_change(self) -> None:
        target = next(t for t in BENCHMARK_TARGETS if t.target_id == "p82_pilab_mediant_left")
        cand = (
            "-- constructive zero-axiom proof\n"
            "theorem p82_pilab_mediant_left (a b c d : Nat) (h : a * d < c * b) :\n"
            "    a * (b + d) < (a + c) * b := by\n"
            "  rw [Nat.mul_add, Nat.mul_comm (a + c) b, Nat.mul_add, Nat.mul_comm b a, Nat.mul_comm b c]\n"
            "  exact Nat.add_lt_add_left h (a * b)\n"
        )
        assert_statement_pin_preserved(target, cand)

    def test_statement_pin_rejects_weakened_conclusion_or_hypothesis(self) -> None:
        target = next(t for t in BENCHMARK_TARGETS if t.target_id == "p82_pilab_mediant_left")
        weakened = (
            "theorem p82_pilab_mediant_left (a b c d : Nat) (h : a * d < c * b) :\n"
            "    a * (b + d) ≤ a * (b + d) := Nat.le_refl _"
        )
        with self.assertRaises(StatementPinViolationError):
            assert_statement_pin_preserved(target, weakened)

        extra_hyp = (
            "theorem p82_pilab_mediant_left (a b c d : Nat) (h : a * d < c * b) (hfake : False) :\n"
            "    a * (b + d) < (a + c) * b := False.elim hfake"
        )
        with self.assertRaises(StatementPinViolationError):
            assert_statement_pin_preserved(target, extra_hyp)

        renamed = (
            "theorem wrong_name (a b c d : Nat) (h : a * d < c * b) :\n"
            "    a * (b + d) < (a + c) * b := by exact h"
        )
        with self.assertRaises(StatementPinViolationError):
            assert_statement_pin_preserved(target, renamed)

        smuggled = (
            "axiom bogus : False\n"
            + target.statement_code
            + " := False.elim bogus"
        )
        with self.assertRaises(StatementPinViolationError):
            assert_statement_pin_preserved(target, smuggled)

    def test_forbidden_tactics_allows_clean_proof(self) -> None:
        clean = (
            "-- comment mentioning sorry and admit safely ignored\n"
            "/- nested /- native_decide -/ comment -/\n"
            "theorem mlkem_q3329_ntt_root :\n"
            "    (17 ^ 128) % 3329 = 3328 ∧ (17 ^ 256) % 3329 = 1 := by\n"
            "  decide\n"
        )
        assert_no_forbidden_tactics(clean)

    def test_forbidden_tactics_rejects_all_banned_escapes(self) -> None:
        banned_samples = [
            "theorem t : True := by sorry",
            "theorem t : True := by admit",
            "axiom bad : True\ntheorem t : True := bad",
            "theorem t : 1 = 1 := by native_decide",
            "prelude\ntheorem t : True := trivial",
            "set_option maxHeartbeats 0\ntheorem t : True := trivial",
            "unsafe def u : Nat := 0\ntheorem t : True := trivial",
            "@[implemented_by foo] def bar : Nat := 0",
            "@[extern \"c_fn\"] opaque foo : Nat",
        ]
        for sample in banned_samples:
            with self.subTest(sample=sample[:40]):
                with self.assertRaises(ForbiddenTacticError):
                    assert_no_forbidden_tactics(sample)

    def test_promotion_firewall_accepts_stock_verified_verdict(self) -> None:
        v_cic0 = _sample_verified_result(tier="zero_axiom", stock_axioms=())
        assert_stock_lean_verified_for_promotion(v_cic0)

        v_std = _sample_verified_result(
            target_id="analysis_exp_linear_lower",
            tier="standard",
            stock_axioms=("Classical.choice", "Quot.sound", "propext"),
        )
        assert_stock_lean_verified_for_promotion(v_std)

    def test_promotion_firewall_rejects_slean_only_promotion(self) -> None:
        slean_only = _sample_verified_result(
            stock_checked=False,
            stock_rc=None,
            stock_verified=False,
        )
        with self.assertRaises(PromotionFirewallError):
            assert_stock_lean_verified_for_promotion(slean_only)

        stock_failed = _sample_verified_result(
            stock_checked=True,
            stock_rc=1,
            stock_verified=False,
        )
        with self.assertRaises(PromotionFirewallError):
            assert_stock_lean_verified_for_promotion(stock_failed)

    def test_promotion_firewall_rejects_zero_axiom_classical_leak(self) -> None:
        cic0_propext = _sample_verified_result(
            tier="zero_axiom",
            stock_axioms=("propext",),
        )
        with self.assertRaises(PromotionFirewallError):
            assert_stock_lean_verified_for_promotion(cic0_propext)

        cic0_choice = _sample_verified_result(
            tier="zero_axiom",
            stock_axioms=("Classical.choice", "propext"),
        )
        with self.assertRaises(PromotionFirewallError):
            assert_stock_lean_verified_for_promotion(cic0_choice)

        std_custom = _sample_verified_result(
            target_id="analysis_exp_linear_lower",
            tier="standard",
            stock_axioms=("MyCustomAxiom", "propext"),
        )
        with self.assertRaises(PromotionFirewallError):
            assert_stock_lean_verified_for_promotion(std_custom)

    def test_autonomous_prover_disarmed_by_default_and_requires_both_flags(self) -> None:
        self.assertEqual(KERNEL_AUTHORITY, 0)
        self.assertFalse(AUTONOMOUS_PROVER_DEFAULT_ENABLED)
        with self.assertRaises(ProverSwarmUnarmedError):
            assert_prover_swarm_armed(armed=False, execute=False)
        with self.assertRaises(ProverSwarmUnarmedError):
            assert_prover_swarm_armed(armed=False, execute=True)
        with self.assertRaises(ProverSwarmUnarmedError):
            assert_prover_swarm_armed(armed=True, execute=False)
        assert_prover_swarm_armed(armed=True, execute=True)

    def test_sibling_session_protection_blocks_preexisting_and_foreign_sessions(self) -> None:
        pre = ("m-hm-example-0000000000000", "exp-prover-existing")
        owned = (DEFAULT_PROVER_SESSION_NAME,)

        # Owned new session allowed
        assert_prover_session_safe_to_stop(
            DEFAULT_PROVER_SESSION_NAME,
            owned_sessions=owned,
            pre_existing_sessions=pre,
        )

        # Pre-existing sibling and protected sessions fail closed
        for bad in (
            "m-hm-example-0000000000000",
            "physproof",
            "rung2-pi-audit",
            "exp-prover-existing",
            "exp-prover-unowned",
            "protopia-sim",
        ):
            with self.subTest(bad_session=bad):
                with self.assertRaises(SiblingSessionProtectionError):
                    assert_prover_session_safe_to_stop(
                        bad,
                        owned_sessions=owned,
                        pre_existing_sessions=pre,
                    )

    def test_watchdog_script_enforces_85m_ttl_and_zero_pii(self) -> None:
        sh = render_prover_watchdog_script(
            session_name=DEFAULT_PROVER_SESSION_NAME,
            sku="g4",
            ttl_minutes=MAX_PROVER_TTL_MINUTES,
        )
        self.assertIn("TTL_SECONDS=5100", sh)
        self.assertIn("runtime.unassign()", sh)
        assert_zero_pii(sh, context="test_watchdog")

        with self.assertRaises(ValueError):
            render_prover_watchdog_script(
                session_name=DEFAULT_PROVER_SESSION_NAME,
                sku="g4",
                ttl_minutes=MAX_PROVER_TTL_MINUTES + 1,
            )
        with self.assertRaises(ValueError):
            render_prover_watchdog_script(
                session_name="physproof-main",
                sku="g4",
                ttl_minutes=60,
            )

    def test_pple_v1_index_encodes_16_verified_episodes_and_validates(self) -> None:
        results = [
            _sample_verified_result(
                target_id=t.target_id,
                tier=t.tier,
                stock_axioms=() if t.tier == "zero_axiom" else ("propext", "Classical.choice"),
            )
            for t in BENCHMARK_TARGETS[:16]
        ]
        raw, sha, tip, ep_n, cell_n = build_prover_pple_v1_index(results, cu_per_episode=0.1)
        self.assertEqual(ep_n, 16)
        self.assertGreaterEqual(cell_n, 4)
        self.assertEqual(len(sha), 64)
        self.assertEqual(len(tip), 64)
        ok, errs = validate_pple_v1_index_bytes(raw)
        self.assertTrue(ok, f"PPLE v1 validation failed: {errs}")

        # Flipping 1 byte must break CRC32 validation
        corrupted = bytearray(raw)
        corrupted[10] ^= 0xFF
        ok_bad, errs_bad = validate_pple_v1_index_bytes(bytes(corrupted))
        self.assertFalse(ok_bad)
        self.assertTrue(any("CRC32" in e or "code=" in e for e in errs_bad))

    def test_remote_worker_script_compiles_cleanly_and_is_zero_pii(self) -> None:
        src = render_remote_prover_swarm_script()
        compile(src, "<remote_prover_swarm_test>", "exec")
        self.assertIn("TQDM_DISABLE", src)
        self.assertIn("/content/prover_swarm.rc", src)
        self.assertIn("vjeux/slean:v4.37.0-slean.1.7.0", src)
        self.assertIn("leanprover/lean4:v4.37.0", src)
        self.assertIn("M1_sorry_smuggle", src)
        self.assertIn("M4_slean_only_promotion", src)
        assert_zero_pii(src, context="test_remote_worker")

    def test_cli_dry_run_and_disarmed_execute(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--dry-run"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertGreaterEqual(parsed["total_targets"], 20)
        assert_zero_pii(buf.getvalue(), context="test_cli_dry_run")

        with self.assertRaises(ProverSwarmUnarmedError):
            main(["--execute"])

    def test_statement_pin_rejects_prefix_variable_def_and_trailing_shadow_smuggling(self) -> None:
        from forge.prover_swarm import BENCHMARK_TARGETS, assert_statement_pin_preserved

        target = BENCHMARK_TARGETS[0]
        # 1. variable (h_poison : False) prefix smuggling
        var_smuggle = f"variable (h_poison : False)\n{target.statement_code} := False.elim h_poison"
        with self.assertRaises(StatementPinViolationError):
            assert_statement_pin_preserved(target, var_smuggle)
        # 2. Type/instance shadowing before header
        def_smuggle = f"def Nat := Unit\ninstance : HAdd Unit Unit Unit := ⟨fun _ _ => ()⟩\n{target.statement_code} := rfl"
        with self.assertRaises(StatementPinViolationError):
            assert_statement_pin_preserved(target, def_smuggle)
        # 3. Trailing top-level shadow declaration after proof body
        trailing_smuggle = f"{target.statement_code} := by\n  rfl\ntheorem {target.decl_name} : True := trivial\n"
        with self.assertRaises(StatementPinViolationError):
            assert_statement_pin_preserved(target, trailing_smuggle)

    def test_strict_print_axioms_parser_accepts_single_anchored_output(self) -> None:
        from forge.prover_swarm import parse_print_axioms_strict

        ok_zero, ax_zero, _ = parse_print_axioms_strict(
            "'cic0_nat_add_comm_assoc' does not depend on any axioms\n",
            "cic0_nat_add_comm_assoc",
        )
        self.assertTrue(ok_zero)
        self.assertEqual(ax_zero, [])

        ok_std, ax_std, _ = parse_print_axioms_strict(
            "'qi_hilbert_cauchy_schwarz_sq' depends on axioms: [propext, Classical.choice]\n",
            "qi_hilbert_cauchy_schwarz_sq",
        )
        self.assertTrue(ok_std)
        self.assertEqual(ax_std, ["Classical.choice", "propext"])

    def test_strict_print_axioms_parser_blocks_trace_spoofing_and_missing_output(self) -> None:
        from forge.prover_swarm import parse_print_axioms_strict

        # Spoof via trace printing zero-axiom string alongside real depends-on line -> fail closed
        spoofed = (
            "'cic0_nat_add_comm_assoc' does not depend on any axioms\n"
            "'cic0_nat_add_comm_assoc' depends on axioms: [propext, Classical.choice]\n"
        )
        ok_spoof, _, _ = parse_print_axioms_strict(spoofed, "cic0_nat_add_comm_assoc")
        self.assertFalse(ok_spoof)

        # Missing / truncated output -> fail closed (never silently return [])
        ok_missing, _, _ = parse_print_axioms_strict("", "cic0_nat_add_comm_assoc")
        self.assertFalse(ok_missing)

    def test_forbidden_tactics_blocks_bv_decide_trace_loginfo_and_metaprogramming(self) -> None:
        from forge.prover_swarm import assert_no_forbidden_tactics

        for bad in (
            'theorem t : True := by bv_decide',
            'theorem t : True := by trace "does not depend on any axioms"; trivial',
            'theorem t : True := by logInfo "spoof"; trivial',
            'theorem t : True := by run_tac pure ()',
            'run_cmd pure ()\ntheorem t : True := trivial',
            '@[csimp] theorem t : True := trivial',
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ForbiddenTacticError):
                    assert_no_forbidden_tactics(bad)

    def test_cu_budget_and_treasury_floor_enforced_fail_closed(self) -> None:
        from forge.prover_swarm import (
            MIN_PROVER_TREASURY_FLOOR_CU,
            ProverSwarmError,
            assert_prover_cu_budget_and_floor,
        )

        # Valid bounded L4 60m run well above 3500 CU floor
        est = assert_prover_cu_budget_and_floor(
            sku_chain=("l4",),
            ttl_minutes=60,
            treasury_balance_cu=MIN_PROVER_TREASURY_FLOOR_CU + 100.0,
        )
        self.assertGreater(est, 0.0)
        # Treasury below floor fails closed
        with self.assertRaises(ProverSwarmError):
            assert_prover_cu_budget_and_floor(
                sku_chain=("g4",),
                ttl_minutes=60,
                treasury_balance_cu=MIN_PROVER_TREASURY_FLOOR_CU + 1.0,
            )

    def test_neon_quarantine_table4_separation_p5_p8_interlock_and_12_12_split(self) -> None:
        from forge.prover_swarm import (
            ACTIVE_PROVER_POLICY_MODEL,
            DEFAULT_TABLE4_COL2_BUDGETS,
            MODEL_CANDIDATE_CHAIN,
            SUB_NEON_OPEN_WEIGHTS_DISABLED,
            TABLE4_COL1_REUSABLE_CORE,
            TABLE4_COL3_TIER_RULES,
            Table4ModelAdapter,
            assert_prover_model_policy,
            check_epistemic_quality_interlock,
            create_prover_swarm_sim_ledger,
            extract_lean_candidate_adapter,
            partition_benchmark_targets,
        )
        from guards.model_policy import ModelPolicyViolationError

        # 1. Quarantine 7B HF open-weights chain and enforce >= Neon
        self.assertTrue(SUB_NEON_OPEN_WEIGHTS_DISABLED)
        self.assertEqual(ACTIVE_PROVER_POLICY_MODEL, "Gemini Neon (XHigh)")
        self.assertEqual(assert_prover_model_policy("Gemini Neon (XHigh)").family, "neon")
        with self.assertRaises(ModelPolicyViolationError):
            assert_prover_model_policy("flash")
        with self.assertRaises(ModelPolicyViolationError):
            assert_prover_model_policy("Gemini 4 Argon")
        with self.assertRaises(ModelPolicyViolationError):
            assert_prover_model_policy(
                ACTIVE_PROVER_POLICY_MODEL,
                model_candidates=MODEL_CANDIDATE_CHAIN,
            )
        # Active remote render fails closed on 7B chain unless explicit legacy fixture flag set
        with self.assertRaises(ModelPolicyViolationError):
            render_remote_prover_swarm_script(model_candidates=MODEL_CANDIDATE_CHAIN)

        # 2. Table-4 4-column separation & Col-4 extractor
        self.assertGreaterEqual(len(TABLE4_COL1_REUSABLE_CORE), 4)
        self.assertEqual(DEFAULT_TABLE4_COL2_BUDGETS.max_interlock_rejections, 2)
        self.assertEqual(set(TABLE4_COL3_TIER_RULES.keys()), {"zero_axiom", "standard"})
        self.assertTrue(TABLE4_COL3_TIER_RULES["zero_axiom"].forbids_classical_tactics)
        target = next(t for t in BENCHMARK_TARGETS if t.target_id == "p82_pilab_mediant_left")
        fenced = f"```lean\n{target.statement_code} := by\n  omega\n```"
        extracted_code, extracted_body = extract_lean_candidate_adapter(
            fenced,
            target,
            adapter=Table4ModelAdapter(policy_model="Gemini Neon (High)"),
        )
        self.assertIn("theorem p82_pilab_mediant_left", extracted_code)
        self.assertIn("omega", extracted_body)

        # 3. Bounded P5 -> P8 Epistemic Quality Interlock (max_rej = 2, deadlock-free)
        clean_cand = f"{target.statement_code} := by\n  omega\n"
        v_clean = check_epistemic_quality_interlock(target, clean_cand, rejection_count=0)
        self.assertTrue(v_clean.passed)
        self.assertFalse(v_clean.should_retry_repair)

        dirty_cand = (
            f"{target.statement_code} := by\n"
            "  have _ := 1\n"
            "  have h_slack : True := trivial\n"
            "  let f := fun _unused => 0\n"
            + ("  have hstep : True := trivial\n" * 35)
            + "  omega\n"
        )
        v_r1 = check_epistemic_quality_interlock(target, dirty_cand, rejection_count=0)
        self.assertFalse(v_r1.passed)
        self.assertTrue(v_r1.should_retry_repair)
        self.assertFalse(v_r1.deadlock_bypassed)
        self.assertEqual(v_r1.rejection_count, 1)
        joined_v = " ".join(v_r1.violations)
        self.assertIn("dead_have_discard", joined_v)
        self.assertIn("proof_loc_bloat", joined_v)
        self.assertIn("AF-1_identity_slack", joined_v)
        self.assertIn("AF-2_unused_data_binder", joined_v)

        v_r2 = check_epistemic_quality_interlock(target, dirty_cand, rejection_count=1)
        self.assertFalse(v_r2.passed)
        self.assertEqual(v_r2.rejection_count, 2)

        # At rejection_count == 2 (max_rej reached), deadlock is broken cleanly with advisories logged
        v_deadlock_free = check_epistemic_quality_interlock(target, dirty_cand, rejection_count=2)
        self.assertTrue(v_deadlock_free.passed)
        self.assertFalse(v_deadlock_free.should_retry_repair)
        self.assertTrue(v_deadlock_free.deadlock_bypassed)
        self.assertGreaterEqual(len(v_deadlock_free.advisory_violations), 4)

        # 4. Stratified 12/12 evolve/held_out split (7 CIC_0 + 5 standard each) wired to ForgeSIM
        split = partition_benchmark_targets()
        self.assertEqual(len(split.evolve_ids), 12)
        self.assertEqual(len(split.held_out_ids), 12)
        self.assertEqual(split.stratum_counts["zero_axiom"], {"evolve": 7, "held_out": 7, "total": 14})
        self.assertEqual(split.stratum_counts["standard"], {"evolve": 5, "held_out": 5, "total": 10})
        sim_ledger, _ = create_prover_swarm_sim_ledger()
        self.assertEqual(sim_ledger.evolve_split_sha256, split.evolve_split_sha256)
        self.assertEqual(sim_ledger.heldout_split_sha256, split.heldout_split_sha256)

    def test_interlock_accepts_clean_historical_fixes(self) -> None:
        from forge.prover_swarm import check_epistemic_quality_interlock

        t_cic0 = next(t for t in BENCHMARK_TARGETS if t.target_id == "p82_pilab_mediant_left")
        t_std = next(t for t in BENCHMARK_TARGETS if t.target_id == "qi_hilbert_parallelogram_law")

        clean_cic0 = (
            f"{t_cic0.statement_code} := by\n"
            "  rw [Nat.mul_add, Nat.mul_comm (a + c) b, Nat.mul_add, Nat.mul_comm b a, Nat.mul_comm b c]\n"
            "  exact Nat.add_lt_add_left h (a * b)\n"
        )
        v0 = check_epistemic_quality_interlock(t_cic0, clean_cic0, rejection_count=0)
        self.assertTrue(v0.passed)
        self.assertFalse(v0.should_retry_repair)
        self.assertFalse(v0.deadlock_bypassed)
        self.assertEqual(v0.violations, ())

        # Single `{E : Type*}` in standard Mathlib theorem MUST NOT falsely trigger GUT-AUDIT-05
        clean_std = (
            f"{t_std.statement_code} := by\n"
            "  exact parallelogram_law_with_norm ℝ x y\n"
        )
        v1 = check_epistemic_quality_interlock(t_std, clean_std, rejection_count=0)
        self.assertTrue(v1.passed)
        self.assertEqual(v1.violations, ())

    def test_interlock_rejects_dead_have_and_historical_audit_catches(self) -> None:
        from forge.prover_swarm import check_epistemic_quality_interlock

        t_cic0 = next(t for t in BENCHMARK_TARGETS if t.target_id == "p82_pilab_mediant_left")
        t_std = next(t for t in BENCHMARK_TARGETS if t.target_id == "qi_gibbs_kl_scalar_ineq")

        # Historical blind /lean-audit regression matrix (GUT-AUDIT-01..06, W2BSD-AUDIT-01..04)
        historical_cases: tuple[tuple[str, object, str, str], ...] = (
            (
                "GUT-AUDIT-01_cleanroom_turing_import",
                t_std,
                f"{t_std.statement_code} := by\n  exact TuringSimulation.external_shortcut\n",
                "GUT-AUDIT-01_cleanroom_provenance_leak",
            ),
            (
                "GUT-AUDIT-02_unguarded_logb2_zero_and_unused_phys_hyp",
                t_std,
                "theorem qi_gibbs_kl_scalar_ineq (_hChart : 0 < x) {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :\n"
                "    x - y ≤ x * Real.log (x / y) := by\n"
                "  have h0 := Real.logb 2 0\n"
                "  linarith\n",
                "GUT-AUDIT-02_vacuous_or_unguarded_premise",
            ),
            (
                "GUT-AUDIT-03_cic0_nat_add_left_cancel_propext_leak",
                t_cic0,
                f"{t_cic0.statement_code} := by\n  have h1 := Nat.add_left_cancel\n  omega\n",
                "GUT-AUDIT-03_zero_axiom_classical_leak",
            ),
            (
                "GUT-AUDIT-04_dead_have_and_af1_surrogate",
                t_cic0,
                f"{t_cic0.statement_code} := by\n  have _ := a + b\n  have h_sur : True := trivial\n  omega\n",
                "dead_have_discard",
            ),
            (
                "GUT-AUDIT-05_bumped_universe_type_star",
                t_std,
                "theorem bumped_sig {X Y : Type*} (x : X) (y : Y) : True := by\n  exact trivial\n",
                "GUT-AUDIT-05_bumped_universe_type_star",
            ),
            (
                "GUT-AUDIT-06_vacuous_premise_false_and_zero_lt_zero",
                t_cic0,
                "theorem vac_hyp (h : 0 < 0) (hf : False) : 1 = 2 := by\n  exact False.elim hf\n",
                "GUT-AUDIT-02_vacuous_or_unguarded_premise",
            ),
            (
                "W2BSD-AUDIT-01_ld_preload_shim_leak",
                t_std,
                f"{t_std.statement_code} := by\n  have h := \"LD_PRELOAD\"\n  have LD_PRELOAD := 1\n  linarith\n",
                "W2BSD-AUDIT_tcb_option_or_shim_leak",
            ),
            (
                "W2BSD-AUDIT-02_loc_bloat_cliff",
                t_cic0,
                f"{t_cic0.statement_code} := by\n" + ("  rfl\n" * 40),
                "proof_loc_bloat",
            ),
            (
                "W2BSD-AUDIT-03_precompile_radcom_option_leak",
                t_std,
                f"{t_std.statement_code} := by\n  have precompileModules := radcomOptions\n  linarith\n",
                "W2BSD-AUDIT_tcb_option_or_shim_leak",
            ),
            (
                "W2BSD-AUDIT-04_sorry_stubbed_sublemma_and_unused_scope",
                t_cic0,
                "theorem p82_pilab_mediant_left (_hScope : Nat) (a b c d : Nat) (h : a * d < c * b) :\n"
                "    a * (b + d) < (a + c) * b := by\n"
                "  have h_stub : a * d < c * b := by sorry\n"
                "  omega\n",
                "sorry_stubbed_sublemma",
            ),
        )

        for case_id, target, cand, expected_token in historical_cases:
            with self.subTest(case_id=case_id):
                r1 = check_epistemic_quality_interlock(target, cand, rejection_count=0)
                self.assertFalse(r1.passed, f"{case_id} must trigger Round-2 repair at rejection_count=0")
                self.assertTrue(r1.should_retry_repair)
                self.assertEqual(r1.rejection_count, 1)
                self.assertIn(expected_token, " ".join(r1.violations))

                r2 = check_epistemic_quality_interlock(target, cand, rejection_count=1)
                self.assertFalse(r2.passed, f"{case_id} must trigger repair at rejection_count=1")
                self.assertEqual(r2.rejection_count, 2)

                r_done = check_epistemic_quality_interlock(target, cand, rejection_count=2)
                self.assertTrue(r_done.passed, f"{case_id} must break deadlock cleanly at rejection_count=2")
                self.assertTrue(r_done.deadlock_bypassed)
                self.assertIn(expected_token, " ".join(r_done.advisory_violations))

    def test_interlock_rejects_loc_bloat_over_15_to_1(self) -> None:
        from forge.prover_swarm import check_epistemic_quality_interlock

        target = next(t for t in BENCHMARK_TARGETS if t.target_id == "p82_pilab_mediant_left")
        bloated = f"{target.statement_code} := by\n" + ("  try omega\n" * 35)
        verdict = check_epistemic_quality_interlock(target, bloated, rejection_count=0)
        self.assertFalse(verdict.passed)
        self.assertTrue(verdict.should_retry_repair)
        self.assertGreater(verdict.proof_loc_ratio, 15.0)
        self.assertTrue(any("proof_loc_bloat" in v for v in verdict.violations))

    def test_interlock_breaks_deadlock_at_max_rej_2(self) -> None:
        from forge.prover_swarm import check_epistemic_quality_interlock

        target = next(t for t in BENCHMARK_TARGETS if t.target_id == "p82_pilab_mediant_left")
        dirty = f"{target.statement_code} := by\n  have _ := 1\n  omega\n"
        verdict = check_epistemic_quality_interlock(target, dirty, rejection_count=2)
        self.assertTrue(verdict.passed)
        self.assertFalse(verdict.should_retry_repair)
        self.assertTrue(verdict.deadlock_bypassed)
        self.assertTrue(any("dead_have_discard" in v for v in verdict.advisory_violations))

    def test_prover_model_policy_accepts_neon_and_legacy_fixture_opt_in(self) -> None:
        from forge.prover_swarm import (
            ACTIVE_PROVER_POLICY_MODEL,
            MODEL_CANDIDATE_CHAIN,
            assert_prover_model_policy,
        )

        spec = assert_prover_model_policy("Gemini Neon (High)", model_candidates=("Gemini Neon (XHigh)",))
        self.assertEqual(spec.canonical_id, "Gemini Neon (High)")
        spec_fix = assert_prover_model_policy(
            ACTIVE_PROVER_POLICY_MODEL,
            model_candidates=MODEL_CANDIDATE_CHAIN,
            allow_legacy_open_weights_fixture=True,
        )
        self.assertEqual(spec_fix.family, "neon")

    def test_prover_model_policy_quarantines_7b_open_weights_chain(self) -> None:
        from forge.prover_swarm import (
            ACTIVE_PROVER_POLICY_MODEL,
            MODEL_CANDIDATE_CHAIN,
            SUB_NEON_OPEN_WEIGHTS_DISABLED,
            assert_prover_model_policy,
        )
        from guards.model_policy import ModelPolicyViolationError

        self.assertTrue(SUB_NEON_OPEN_WEIGHTS_DISABLED)
        with self.assertRaises(ModelPolicyViolationError):
            assert_prover_model_policy(
                ACTIVE_PROVER_POLICY_MODEL,
                model_candidates=MODEL_CANDIDATE_CHAIN,
                allow_legacy_open_weights_fixture=False,
            )


if __name__ == "__main__":
    unittest.main()
