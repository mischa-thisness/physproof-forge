"""Positive & negative unit tests for `forge.engine_runner` (Local Verifier & Paired-McNemar H2H Harness)."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

from campaigns.physproof_bench_arena import resolve_default_noetheron_wasm
from forge.engine_loop import (
    AUTONOMOUS_RSI_DEFAULT_ENABLED,
    KERNEL_AUTHORITY,
    REQUIRED_ATTEMPT_GATE_KEYS,
    REQUIRED_ENGINE_AUDIT_MODES,
    AttemptReceiptLog,
    CandidateSeed,
    EngineLoopConfig,
    build_attempt_receipt,
    run_closed_loop_engine_episode,
)
from forge.engine_runner import (
    OPEN_BENCHMARK_TARGET_IDS,
    SCHEMA_HEAD_TO_HEAD_PROTOCOL,
    SCHEMA_HEAD_TO_HEAD_REPORT,
    HeadToHeadFairnessError,
    LocalThreeKernelVerifier,
    _extract_candidate_diagnostics,
    build_compiler_only_repair_prompt,
    build_expected_compiler_only_repair_prompt,
    create_head_to_head_protocol,
    evaluate_head_to_head_comparison,
    exact_mcnemar_two_sided,
    format_raw_compiler_diagnostics,
    get_open_benchmark_targets,
    locate_stock_lean_toolchain_bin,
    validate_head_to_head_protocol,
)
from forge.nanoda_fastpath import resolve_default_kernel_wasm
from forge.prover_swarm import make_prover_target
from forge.sim_ledger import HeldOutLeakageError
from guards.pple_receipt import assert_zero_pii


def _make_unseen_targets():
    return (
        make_prover_target(
            target_id="unseen_nat_add_zero",
            niche="unseen_cic0",
            tier="zero_axiom",
            imports=(),
            frontier_cone="UnseenEval",
            difficulty="easy",
            statement_code="theorem unseen_nat_add_zero (n : Nat) : n + 0 = n",
        ),
        make_prover_target(
            target_id="unseen_nat_zero_add",
            niche="unseen_cic0",
            tier="zero_axiom",
            imports=(),
            frontier_cone="UnseenEval",
            difficulty="easy",
            statement_code="theorem unseen_nat_zero_add (n : Nat) : 0 + n = n",
        ),
    )


def _blind_audits(claimant_id: str) -> list[dict]:
    return [
        {
            "failure_mode": mode,
            "reviewer_id": f"independent_auditor_{idx}_{mode}",
            "blind_to_claimant_narrative": True,
            "blind_to_peer_reviewers": True,
            "passed": True,
            "finding": f"PASS ({mode}): clean zero-axiom proof",
        }
        for idx, mode in enumerate(REQUIRED_ENGINE_AUDIT_MODES)
    ]


def _make_attempt(
    target,
    *,
    arm: str,
    round_idx: int,
    attempt_idx: int,
    solved: bool,
    model_id: str = "Gemini Neon (XHigh)",
    prompt_text: str | None = None,
    prompt_tokens: int = 20,
    completion_tokens: int = 10,
    raw_diag: str = "EngineCand.lean:2:2: error: type mismatch",
    axioms: list[str] | None = None,
):
    gates = {k: "pass" for k in REQUIRED_ATTEMPT_GATE_KEYS}
    gates["blind_3mode_audit"] = "skipped"
    if not solved:
        gates["stock_lean_v4_37"] = "fail"
        gates["dual_kernel_cic0"] = "fail"
    return build_attempt_receipt(
        episode_id=f"h2h:{arm}:{target.target_id}",
        target=target,
        split_name="unseen_eval",
        round_idx=round_idx,
        attempt_idx=attempt_idx,
        seed_id=f"{arm}_s{round_idx}",
        model_id=model_id,
        seed=round_idx * 100 + attempt_idx,
        prompt_text=prompt_text if prompt_text is not None else f"Prove {target.decl_name} cleanly (no propext).",
        candidate_code=f"{target.statement_code} := by\n  rfl",
        first_unjustified_step="verify Nat identity",
        gate_verdicts=gates,
        promoted=False,
        failure_reason="blind_audit_pending_under_kernel_only_rule" if solved else "stock_lean_failed:type_mismatch",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        kernel_metrics={
            "axioms": list(axioms) if axioms is not None else ([] if solved else ["propext"]),
            "raw_compiler_diagnostics": raw_diag,
        },
    )


class TestEngineRunner(unittest.TestCase):
    def test_pure_stdlib_and_open_benchmark_targets(self) -> None:
        mod_path = Path(__file__).resolve().parent.parent / "forge" / "engine_runner.py"
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        stdlib = set(sys.stdlib_module_names)
        allowed_local = {"campaigns", "forge", "guards"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".")[0], stdlib | allowed_local)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertIn(node.module.split(".")[0], stdlib | allowed_local)

        self.assertEqual(KERNEL_AUTHORITY, 0)
        self.assertIs(AUTONOMOUS_RSI_DEFAULT_ENABLED, False)
        targets = get_open_benchmark_targets()
        self.assertEqual(tuple(t.target_id for t in targets), OPEN_BENCHMARK_TARGET_IDS)
        self.assertEqual(len(targets), 4)
        self.assertTrue(all(t.tier == "zero_axiom" for t in targets))

    def test_extract_candidate_diagnostics_prioritizes_errors_over_warnings(self) -> None:
        sample = (
            "warning: EngineStdCand.lean:1:0: imports `Mathlib.Tactic.FieldSimp` from package `mathlib`\n"
            "warning: EngineStdCand.lean:2:0: another module warning\n"
            "EngineStdCand.lean:14:4: error: tactic 'ring' failed\n"
            "  a b : ℝ\n"
            "  ⊢ a + b = b + a\n"
        )
        diag = _extract_candidate_diagnostics(sample, "EngineStdCand.lean", max_chars=240)
        self.assertIn("error: tactic 'ring' failed", diag)
        self.assertNotIn("imports `Mathlib.Tactic.FieldSimp`", diag)

    def test_positive_head_to_head_protocol_and_honest_comparison(self) -> None:
        t1, t2 = _make_unseen_targets()
        proto = create_head_to_head_protocol(
            protocol_id="r6-h2h-unit-demo",
            model_id="Gemini Neon (XHigh)",
            targets=[t1, t2],
            total_token_budget=500,
            token_budget_per_target=300,
            max_attempts_per_target=3,
            success_rule="kernel_verified_strict",
            excluded_evolve_ids=["p5_symplectic_area_bilinear"],
            required_prompt_substrings_by_tier={"zero_axiom": ["propext"]},
            forbidden_prompt_substrings=["Strategy:"],
            require_shared_round1_task_block=True,
            compiler_only_repair=True,
        )
        self.assertEqual(proto["schema"], SCHEMA_HEAD_TO_HEAD_PROTOCOL)
        self.assertEqual(proto["statistical_test"], "paired_exact_mcnemar_two_sided")
        validate_head_to_head_protocol(proto)

        # Verify exact paired McNemar reference values
        self.assertEqual(exact_mcnemar_two_sided(0, 0)["p_value_two_sided"], 1.0)
        self.assertEqual(exact_mcnemar_two_sided(2, 0)["p_value_two_sided"], 0.5)
        self.assertEqual(exact_mcnemar_two_sided(4, 0)["p_value_two_sided"], 0.125)
        self.assertEqual(exact_mcnemar_two_sided(1, 1)["p_value_two_sided"], 1.0)
        self.assertAlmostEqual(exact_mcnemar_two_sided(6, 0)["p_value_two_sided"], 0.03125)
        self.assertTrue(exact_mcnemar_two_sided(6, 0)["significant_at_alpha"])
        self.assertFalse(exact_mcnemar_two_sided(4, 0)["significant_at_alpha"])

        # Case 1: Single worker beats engine_loop (honest negative delta!)
        base1 = f"Prove {t1.decl_name} cleanly (no propext)."
        base2 = f"Prove {t2.decl_name} cleanly (no propext)."
        loop_t2_r1 = _make_attempt(
            t2,
            arm="engine_loop",
            round_idx=1,
            attempt_idx=2,
            solved=False,
            prompt_text=base2 + "\n[SIM rules]",
            raw_diag=format_raw_compiler_diagnostics(
                stock_errors=["EngineCand.lean:2:2: error: type mismatch"],
                stock_raw_output_tail="EngineCand.lean:2:2: error: type mismatch",
            ),
            axioms=["propext"],
        )
        exact_repair_p = build_expected_compiler_only_repair_prompt(
            loop_t2_r1,
            round1_prompt_text=loop_t2_r1["prompt_text"],
            next_round_idx=2,
        )
        self.assertIn(f"[AUTOMATED_COMPILER_REPAIR_ROUND=2 TARGET={t2.target_id}]", exact_repair_p)
        self.assertIn("RAW_KERNEL_DIAGNOSTICS:", exact_repair_p)
        loop_atts = [
            _make_attempt(
                t1,
                arm="engine_loop",
                round_idx=1,
                attempt_idx=1,
                solved=True,
                prompt_text=base1 + "\n[SIM rules]",
            ),
            loop_t2_r1,
            _make_attempt(
                t2,
                arm="engine_loop",
                round_idx=2,
                attempt_idx=3,
                solved=False,
                prompt_text=exact_repair_p,
            ),
        ]
        single_atts = [
            _make_attempt(t1, arm="single_worker", round_idx=1, attempt_idx=1, solved=True, prompt_text=base1),
            _make_attempt(t2, arm="single_worker", round_idx=1, attempt_idx=2, solved=True, prompt_text=base2),
        ]
        rep = evaluate_head_to_head_comparison(
            proto,
            engine_loop_attempts=loop_atts,
            single_worker_attempts=single_atts,
        )
        self.assertEqual(rep["schema"], SCHEMA_HEAD_TO_HEAD_REPORT)
        self.assertEqual(rep["solved_delta"], -1)
        self.assertEqual(rep["verdict"], "single_worker_ahead")
        self.assertEqual(rep["paired_contingency"]["both_solved"], ["unseen_nat_add_zero"])
        self.assertEqual(rep["paired_contingency"]["single_worker_only"], ["unseen_nat_zero_add"])
        self.assertEqual(rep["engine_loop"]["outcome_breakdown"]["compiler_or_gate_refused_attempts"], 2)
        self.assertEqual(rep["engine_loop"]["outcome_breakdown"]["compiled_lacking_audit_attempts"], 1)
        self.assertEqual(rep["engine_loop"]["outcome_breakdown"]["fully_promoted_attempts"], 0)
        st = rep["statistical_test"]
        self.assertEqual(st["method"], "paired_exact_mcnemar_two_sided")
        self.assertEqual(st["overall_solved"]["mcnemar_exact"]["b_engine_loop_only"], 0)
        self.assertEqual(st["overall_solved"]["mcnemar_exact"]["c_single_worker_only"], 1)
        self.assertEqual(st["overall_solved"]["mcnemar_exact"]["p_value_two_sided"], 1.0)
        self.assertIn("zero_axiom", st["by_tier"])
        assert_zero_pii(json.dumps(rep, sort_keys=True), context="test_h2h_positive")

    def test_negative_head_to_head_fairness_guards_fail_closed(self) -> None:
        t1, t2 = _make_unseen_targets()

        # 0. exact_mcnemar_two_sided rejects negative/bool discordant counts
        for bad_b, bad_c in ((-1, 0), (0, -2), (True, 0)):
            with self.assertRaises(HeadToHeadFairnessError):
                exact_mcnemar_two_sided(bad_b, bad_c)  # type: ignore[arg-type]

        # 1. Held-out overlap with ForgeSIM X_evolve MUST raise HeldOutLeakageError
        with self.assertRaises(HeldOutLeakageError):
            create_head_to_head_protocol(
                protocol_id="r6-h2h-leak",
                model_id="Gemini Neon (XHigh)",
                targets=[t1, t2],
                total_token_budget=500,
                max_attempts_per_target=3,
                excluded_evolve_ids=[t1.target_id],
            )

        proto = create_head_to_head_protocol(
            protocol_id="r6-h2h-neg",
            model_id="Gemini Neon (XHigh)",
            targets=[t1, t2],
            total_token_budget=100,
            max_attempts_per_target=2,
            excluded_evolve_ids=["p5_symplectic_area_bilinear"],
            required_prompt_substrings_by_tier={"zero_axiom": ["propext"]},
            forbidden_prompt_substrings=["Strategy:"],
            require_shared_round1_task_block=True,
        )

        # 2. Tampered protocol_sha256 MUST fail closed
        tampered = dict(proto, total_token_budget=999999)
        with self.assertRaises(HeadToHeadFairnessError):
            validate_head_to_head_protocol(tampered)

        # 3. Model mismatch between arm and protocol MUST fail closed
        loop_bad_model = [
            _make_attempt(t1, arm="engine_loop", round_idx=1, attempt_idx=1, solved=True, model_id="Claude Opus"),
            _make_attempt(t2, arm="engine_loop", round_idx=1, attempt_idx=2, solved=True),
        ]
        single_ok = [
            _make_attempt(t1, arm="single_worker", round_idx=1, attempt_idx=1, solved=True),
            _make_attempt(t2, arm="single_worker", round_idx=1, attempt_idx=2, solved=True),
        ]
        with self.assertRaises(HeadToHeadFairnessError):
            evaluate_head_to_head_comparison(
                proto,
                engine_loop_attempts=loop_bad_model,
                single_worker_attempts=single_ok,
            )

        # 4. Budget overshoot MUST fail closed (isolated from shared-prompt guard)
        loop_over_budget = [
            _make_attempt(
                t1,
                arm="engine_loop",
                round_idx=1,
                attempt_idx=1,
                solved=True,
                prompt_tokens=90,
                completion_tokens=25,
            ),
            _make_attempt(
                t2,
                arm="engine_loop",
                round_idx=1,
                attempt_idx=2,
                solved=True,
                prompt_tokens=10,
                completion_tokens=10,
            ),
        ]
        with self.assertRaises(HeadToHeadFairnessError):
            evaluate_head_to_head_comparison(
                proto,
                engine_loop_attempts=loop_over_budget,
                single_worker_attempts=single_ok,
            )

        # 5. Forbidden per-target Strategy hint MUST fail closed (isolated: identical prompts in both arms)
        strat_prompt = f"Prove {t1.decl_name} (no propext). Strategy: use rfl."
        single_with_strategy = [
            _make_attempt(t1, arm="single_worker", round_idx=1, attempt_idx=1, solved=True, prompt_text=strat_prompt),
            _make_attempt(t2, arm="single_worker", round_idx=1, attempt_idx=2, solved=True),
        ]
        loop_with_strategy = [
            _make_attempt(t1, arm="engine_loop", round_idx=1, attempt_idx=1, solved=True, prompt_text=strat_prompt),
            _make_attempt(t2, arm="engine_loop", round_idx=1, attempt_idx=2, solved=True),
        ]
        with self.assertRaises(HeadToHeadFairnessError):
            evaluate_head_to_head_comparison(
                proto,
                engine_loop_attempts=loop_with_strategy,
                single_worker_attempts=single_with_strategy,
            )

        # 5b. Missing required tier rule substring MUST fail closed (isolated: identical prompts in both arms)
        missing_rule_prompt = f"Prove {t1.decl_name} cleanly."
        single_missing_rule = [
            _make_attempt(t1, arm="single_worker", round_idx=1, attempt_idx=1, solved=True, prompt_text=missing_rule_prompt),
            _make_attempt(t2, arm="single_worker", round_idx=1, attempt_idx=2, solved=True),
        ]
        loop_missing_rule = [
            _make_attempt(t1, arm="engine_loop", round_idx=1, attempt_idx=1, solved=True, prompt_text=missing_rule_prompt),
            _make_attempt(t2, arm="engine_loop", round_idx=1, attempt_idx=2, solved=True),
        ]
        with self.assertRaises(HeadToHeadFairnessError):
            evaluate_head_to_head_comparison(
                proto,
                engine_loop_attempts=loop_missing_rule,
                single_worker_attempts=single_missing_rule,
            )

        # 6. Divergent Round-1 task block between arms MUST fail closed
        loop_ok = [
            _make_attempt(t1, arm="engine_loop", round_idx=1, attempt_idx=1, solved=True),
            _make_attempt(t2, arm="engine_loop", round_idx=1, attempt_idx=2, solved=True),
        ]
        single_divergent = [
            _make_attempt(
                t1,
                arm="single_worker",
                round_idx=1,
                attempt_idx=1,
                solved=True,
                prompt_text=f"Different task block for {t1.decl_name} (no propext).",
            ),
            _make_attempt(t2, arm="single_worker", round_idx=1, attempt_idx=2, solved=True),
        ]
        with self.assertRaises(HeadToHeadFairnessError):
            evaluate_head_to_head_comparison(
                proto,
                engine_loop_attempts=loop_ok,
                single_worker_attempts=single_divergent,
            )

        # 7. Exact verbatim compiler-only repair check: appending even one extra hint line MUST fail closed
        proto_repair = create_head_to_head_protocol(
            protocol_id="r6-h2h-neg-repair",
            model_id="Gemini Neon (XHigh)",
            targets=[t1, t2],
            total_token_budget=500,
            max_attempts_per_target=3,
            excluded_evolve_ids=["p5_symplectic_area_bilinear"],
            required_prompt_substrings_by_tier={"zero_axiom": ["propext"]},
            forbidden_prompt_substrings=["Strategy:"],
            require_shared_round1_task_block=True,
            compiler_only_repair=True,
        )
        t2_r1_fail = _make_attempt(t2, arm="engine_loop", round_idx=1, attempt_idx=2, solved=False)
        exact_r2 = build_expected_compiler_only_repair_prompt(
            t2_r1_fail,
            round1_prompt_text=t2_r1_fail["prompt_text"],
            next_round_idx=2,
        )
        loop_with_extra_hint = [
            _make_attempt(t1, arm="engine_loop", round_idx=1, attempt_idx=1, solved=True),
            t2_r1_fail,
            _make_attempt(
                t2,
                arm="engine_loop",
                round_idx=2,
                attempt_idx=3,
                solved=True,
                prompt_text=exact_r2 + "\nExtra prose hint: try induction on n.\n",
            ),
        ]
        with self.assertRaises(HeadToHeadFairnessError):
            evaluate_head_to_head_comparison(
                proto_repair,
                engine_loop_attempts=loop_with_extra_hint,
                single_worker_attempts=single_ok,
            )

        # 8. Non-contiguous round_idx (e.g., repeated round_idx=1) MUST fail closed (isolated from compiler_only_repair)
        proto_no_repair = create_head_to_head_protocol(
            protocol_id="r6-h2h-neg-round-idx",
            model_id="Gemini Neon (XHigh)",
            targets=[t1, t2],
            total_token_budget=500,
            max_attempts_per_target=3,
            excluded_evolve_ids=["p5_symplectic_area_bilinear"],
        )
        loop_dup_round1 = [
            _make_attempt(t1, arm="engine_loop", round_idx=1, attempt_idx=1, solved=True),
            _make_attempt(t2, arm="engine_loop", round_idx=1, attempt_idx=2, solved=False),
            _make_attempt(t2, arm="engine_loop", round_idx=1, attempt_idx=3, solved=True),
        ]
        with self.assertRaises(HeadToHeadFairnessError):
            evaluate_head_to_head_comparison(
                proto_no_repair,
                engine_loop_attempts=loop_dup_round1,
                single_worker_attempts=single_ok,
            )

    def test_real_local_three_kernel_cic0_episode_end_to_end(self) -> None:
        try:
            lean_bin, leanexport_bin, _ = locate_stock_lean_toolchain_bin()
        except Exception as exc:
            self.skipTest(f"Lean v4.37.0 toolchain unavailable: {exc}")
        if not lean_bin.is_file() or not leanexport_bin.is_file():
            self.skipTest("lean or leanexport binary unavailable")
        if not shutil.which("node") or resolve_default_kernel_wasm() is None or resolve_default_noetheron_wasm() is None:
            self.skipTest("node / kernel.wasm / noetheron.wasm unavailable")

        t1, _ = _make_unseen_targets()
        verifier = LocalThreeKernelVerifier()
        code = f"{t1.statement_code} := by\n  rfl"

        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "real_cic0.jsonl"
            log = AttemptReceiptLog(jsonl_path=log_path)
            receipt = run_closed_loop_engine_episode(
                t1,
                config=EngineLoopConfig(policy_model="Gemini Neon (XHigh)", max_rounds=2),
                candidate_generator=lambda tgt, rnd, _ctx: [
                    CandidateSeed(
                        seed_id=f"real_r{rnd}",
                        candidate_code=code,
                        model_id="Gemini Neon (XHigh)",
                        first_unjustified_step="definitional Nat.add_zero via rfl",
                        prompt_text=f"Prove {tgt.decl_name} in pure CIC_0.",
                        sampling_seed=f"local-real-seed-{rnd}",
                    )
                ],
                slean_prober=verifier.make_slean_compatible_prober(),
                three_kernel_evaluator=verifier.make_three_kernel_evaluator(
                    claimant_id="gemini_neon_xhigh",
                    blind_audits_provider=lambda _t, _s: _blind_audits("gemini_neon_xhigh"),
                    root_gates_passed=True,
                ),
                attempt_log=log,
                episode_id="ep-local-real-cic0",
            )
            self.assertTrue(receipt["promoted"])
            self.assertEqual(receipt["outcome"], "promoted_verified")
            loaded = AttemptReceiptLog.load_jsonl(log_path)
            self.assertEqual(len(loaded), 1)
            att = loaded[0]
            self.assertTrue(att["promoted"])
            self.assertEqual(att["kernel_metrics"]["axioms"], [])
            self.assertTrue(att["kernel_metrics"]["nanoda_proves_target"])
            self.assertEqual(att["kernel_metrics"]["noetheron_rc"], 0)
            self.assertEqual(att["kernel_metrics"]["noetheron_flags"], 0)
            self.assertTrue(bool(att["kernel_metrics"]["noetheron_hsig"]))


if __name__ == "__main__":
    unittest.main()
