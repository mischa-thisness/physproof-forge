"""Positive & negative unit tests for `forge.engine_loop` (Closed-Loop Frontier Engine Driver)."""
from __future__ import annotations

import ast
import dataclasses
import json
from pathlib import Path
import sys
import tempfile
import unittest

from campaigns.axiom_burndown_sim import ProtectedPermanentSorryError
from campaigns.physproof_bench_arena import (
    build_redefined_nat_add_bad_prelude_ndjson,
    build_valid_cic0_sample_ndjson,
)
from forge.engine_loop import (
    AUTONOMOUS_RSI_DEFAULT_ENABLED,
    KERNEL_AUTHORITY,
    REQUIRED_ATTEMPT_GATE_KEYS,
    REQUIRED_ENGINE_AUDIT_MODES,
    SCHEMA_ENGINE_ATTEMPT,
    SCHEMA_ENGINE_LOOP,
    SUB_NEON_OPEN_WEIGHTS_DISABLED,
    AttemptReceiptError,
    AttemptReceiptLog,
    AutonomousRsiDisabledError,
    CandidateSeed,
    EngineLoopConfig,
    EngineLoopError,
    ThreeKernelEvidence,
    assert_autonomous_rsi_allowed,
    assert_engine_model_allowed,
    build_attempt_receipt,
    discover_frontier_targets,
    pin_target_cone,
    run_closed_loop_engine_episode,
    scrub_local_paths,
    validate_attempt_receipt,
    verify_three_kernel_promotion_gate,
)
from forge.falsifier_sim_hook import SpeculativeObligation
from forge.prover_swarm import make_prover_target
from forge.sim_ledger import HeldOutLeakageError, SimLedger, partition_evolve_heldout
from guards.model_policy import ModelPolicyViolationError
from guards.pple_receipt import assert_zero_pii


def _blind_audits(claimant_id: str, *, collide_first: bool = False, passed: bool = True) -> list[dict]:
    out = []
    for idx, mode in enumerate(REQUIRED_ENGINE_AUDIT_MODES):
        rev_id = claimant_id if (collide_first and idx == 0) else f"blind_auditor_{idx}_{mode}"
        out.append(
            {
                "failure_mode": mode,
                "reviewer_id": rev_id,
                "blind_to_claimant_narrative": True,
                "blind_to_peer_reviewers": True,
                "passed": passed,
                "finding": "PASS: clean formal proof" if passed else "FAIL: defect found",
            }
        )
    return out


def _make_sample_target() -> object:
    return make_prover_target(
        target_id="engine_demo_cic0",
        niche="engine_demo",
        tier="zero_axiom",
        imports=(),
        frontier_cone="PhysProof.Targets.Demo",
        difficulty="medium",
        statement_code="theorem engine_demo_cic0 (n : Nat) : n + 0 = n",
    )


def _valid_evidence(target, *, claimant_id: str = "gemini_neon_xhigh") -> ThreeKernelEvidence:
    ndjson = build_valid_cic0_sample_ndjson(target.decl_name)
    return ThreeKernelEvidence(
        claimant_id=claimant_id,
        stock_eval={"checked": True, "rc": 0, "verified": True, "axioms": [], "elapsed_ms": 14.0},
        root_gates_passed=True,
        ndjson_text=ndjson,
        reference_ndjson_text=ndjson,
        nanoda_report={
            "ok": True,
            "proves_target": True,
            "changed_builtins": [],
            "raw_bytes": len(ndjson.encode("utf-8")),
            "wasm_elapsed_ms": 18.5,
        },
        noetheron_report={
            "ok": True,
            "rc": 0,
            "flags": 0,
            "h_sig": "a" * 64,
            "wasm_elapsed_ms": 1.4,
        },
        blind_audits=_blind_audits(claimant_id),
    )


class TestEngineLoop(unittest.TestCase):
    def test_pure_stdlib_and_constitutional_defaults(self) -> None:
        mod_path = Path(__file__).resolve().parent.parent / "forge" / "engine_loop.py"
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
        self.assertIs(SUB_NEON_OPEN_WEIGHTS_DISABLED, True)

    def test_positive_closed_loop_promotion_all_three_kernels(self) -> None:
        target = _make_sample_target()
        other = make_prover_target(
            target_id="engine_demo_heldout",
            niche="engine_demo",
            tier="zero_axiom",
            imports=(),
            frontier_cone="PhysProof.Targets.Demo",
            difficulty="medium",
            statement_code="theorem engine_demo_heldout (n : Nat) : 0 + n = n",
        )
        split = partition_evolve_heldout([target, other], seed="engine-loop-test-split")
        evolve_target = target if target.target_id in split.evolve_ids else other
        ledger = SimLedger.from_split(split)

        code = f"{evolve_target.statement_code} := by\n  rfl"

        def gen(tgt, rnd, _sim_ctx):
            return [
                CandidateSeed(
                    seed_id=f"s_{rnd}",
                    candidate_code=code,
                    model_id="Gemini Neon (XHigh)" if rnd == 1 else "Claude Opus",
                    first_unjustified_step="Verify rfl closes Nat.add_zero definitionally without propext",
                )
            ]

        def slean(_tgt, specs):
            return {
                "accepted_seed_ids": [specs[0].seed_id],
                "median_seed_ms": 11.4,
                "verdicts": [{"seed_id": specs[0].seed_id, "accepted": True, "errors": []}],
            }

        def eval_3k(tgt, _seed):
            return _valid_evidence(tgt, claimant_id="gemini_neon_xhigh")

        # Also validate Claude frontier seed adapter acceptance
        claude_spec = assert_engine_model_allowed("Claude Opus")
        self.assertEqual(claude_spec["family"], "claude")
        neon_spec = assert_engine_model_allowed("Gemini Neon (XHigh)")
        self.assertEqual(neon_spec["family"], "neon")

        receipt = run_closed_loop_engine_episode(
            evolve_target,
            config=EngineLoopConfig(policy_model="Gemini Neon (XHigh)", max_rounds=4),
            candidate_generator=gen,
            three_kernel_evaluator=eval_3k,
            slean_prober=slean,
            sim_ledger=ledger,
            split_name="evolve",
        )
        self.assertEqual(receipt["schema"], SCHEMA_ENGINE_LOOP)
        self.assertEqual(receipt["kernel_authority"], 0)
        self.assertIs(receipt["autonomous_rsi_default_enabled"], False)
        self.assertEqual(receipt["outcome"], "promoted_verified")
        self.assertTrue(receipt["promoted"])
        self.assertEqual(receipt["rounds_executed"], 1)
        self.assertTrue(all(receipt["promoted_verdict"]["gate_checks"].values()))
        assert_zero_pii(json.dumps(receipt, sort_keys=True), context="test_engine_loop_positive")

    def test_negative_autonomous_rsi_disabled_by_default(self) -> None:
        assert_autonomous_rsi_allowed(False)
        with self.assertRaises(AutonomousRsiDisabledError):
            assert_autonomous_rsi_allowed(True, operator_authorized=False)

        target = _make_sample_target()
        with self.assertRaises(AutonomousRsiDisabledError):
            run_closed_loop_engine_episode(
                target,
                config=EngineLoopConfig(autonomous_rsi_enabled=True, operator_authorized_autonomous_rsi=False),
                candidate_generator=lambda _t, _r, _s: [],
                three_kernel_evaluator=lambda t, _s: _valid_evidence(t),
            )

    def test_negative_banned_models_and_sub_neon_rejected(self) -> None:
        for bad_model in (
            "flash",
            "Gemini 2.5 Flash",
            "Gemini 4 Argon",
            "Gemini Carbon (High)",
            "Gemini Helium (High)",
            "Hydrogen",
            "inherit",
            "deepseek-prover-v2-7b",
            "kimina-prover-7b",
            "claude-haiku-4",
            "",
        ):
            with self.subTest(bad_model=bad_model):
                with self.assertRaises(ModelPolicyViolationError):
                    assert_engine_model_allowed(bad_model)

    def test_negative_three_kernel_gate_rejects_proves_target_false_and_nonempty_builtins(self) -> None:
        target = _make_sample_target()
        code = f"{target.statement_code} := by\n  rfl"
        base_ev = _valid_evidence(target)

        # 1. `ok: True` without `proves_target: True` MUST fail closed!
        bad_proves = ThreeKernelEvidence(
            claimant_id=base_ev.claimant_id,
            stock_eval=base_ev.stock_eval,
            root_gates_passed=True,
            ndjson_text=base_ev.ndjson_text,
            reference_ndjson_text=base_ev.reference_ndjson_text,
            nanoda_report={**dict(base_ev.nanoda_report or {}), "proves_target": False},
            noetheron_report=base_ev.noetheron_report,
            blind_audits=base_ev.blind_audits,
        )
        v1 = verify_three_kernel_promotion_gate(target, code, bad_proves)
        self.assertFalse(v1.promoted)
        self.assertIn("dual_kernel_cic0", v1.failed_gates)
        self.assertTrue(any("nanoda_proves_target_not_true" in x for x in v1.violations))

        # 2. Non-empty `changed_builtins` MUST fail closed!
        bad_builtins = ThreeKernelEvidence(
            claimant_id=base_ev.claimant_id,
            stock_eval=base_ev.stock_eval,
            root_gates_passed=True,
            ndjson_text=base_ev.ndjson_text,
            reference_ndjson_text=base_ev.reference_ndjson_text,
            nanoda_report={**dict(base_ev.nanoda_report or {}), "changed_builtins": ["Nat.add"]},
            noetheron_report=base_ev.noetheron_report,
            blind_audits=base_ev.blind_audits,
        )
        v2 = verify_three_kernel_promotion_gate(target, code, bad_builtins)
        self.assertFalse(v2.promoted)
        self.assertIn("dual_kernel_cic0", v2.failed_gates)
        self.assertTrue(any("nanoda_changed_builtins_nonempty" in x for x in v2.violations))

        # 3. Redefined Nat.add bad prelude MUST fail closed!
        bad_nd = build_redefined_nat_add_bad_prelude_ndjson(target.decl_name)
        bad_prelude = ThreeKernelEvidence(
            claimant_id=base_ev.claimant_id,
            stock_eval=base_ev.stock_eval,
            root_gates_passed=True,
            ndjson_text=bad_nd,
            reference_ndjson_text=base_ev.reference_ndjson_text,
            nanoda_report=base_ev.nanoda_report,
            noetheron_report=base_ev.noetheron_report,
            blind_audits=base_ev.blind_audits,
        )
        v3 = verify_three_kernel_promotion_gate(target, code, bad_prelude)
        self.assertFalse(v3.promoted)
        self.assertIn("dual_kernel_cic0", v3.failed_gates)

        # 4. nanoda_report `ok=False` with `proves_target=True`, `changed_builtins=""`,
        #    `raw_bytes=True`, `wasm_elapsed_ms=-5.0` or `False` MUST all fail closed!
        for label, bad_patch in (
            ("ok_false", {"ok": False}),
            ("empty_str_builtins", {"changed_builtins": ""}),
            ("bool_raw_bytes", {"raw_bytes": True}),
            ("neg_elapsed", {"wasm_elapsed_ms": -5.0}),
            ("bool_elapsed", {"wasm_elapsed_ms": False}),
        ):
            with self.subTest(nanoda_case=label):
                ev_bad = ThreeKernelEvidence(
                    claimant_id=base_ev.claimant_id,
                    stock_eval=base_ev.stock_eval,
                    root_gates_passed=True,
                    ndjson_text=base_ev.ndjson_text,
                    reference_ndjson_text=base_ev.reference_ndjson_text,
                    nanoda_report={**dict(base_ev.nanoda_report or {}), **bad_patch},
                    noetheron_report=base_ev.noetheron_report,
                    blind_audits=base_ev.blind_audits,
                )
                vb = verify_three_kernel_promotion_gate(target, code, ev_bad)
                self.assertFalse(vb.promoted)
                self.assertIn("dual_kernel_cic0", vb.failed_gates)

        # 5. Missing/None stock_eval["axioms"] MUST fail closed (never treated as 0 axioms)!
        for bad_ax in (None, "propext", [123], [""]):
            with self.subTest(stock_axioms=bad_ax):
                se_bad = dict(base_ev.stock_eval)
                if bad_ax is None:
                    se_bad.pop("axioms", None)
                else:
                    se_bad["axioms"] = bad_ax
                ev_ax = ThreeKernelEvidence(
                    claimant_id=base_ev.claimant_id,
                    stock_eval=se_bad,
                    root_gates_passed=True,
                    ndjson_text=base_ev.ndjson_text,
                    reference_ndjson_text=base_ev.reference_ndjson_text,
                    nanoda_report=base_ev.nanoda_report,
                    noetheron_report=base_ev.noetheron_report,
                    blind_audits=base_ev.blind_audits,
                )
                vax = verify_three_kernel_promotion_gate(target, code, ev_ax)
                self.assertFalse(vax.promoted)
                self.assertIn("stock_lean_v4_37", vax.failed_gates)

        # 6. Unsupported target.tier MUST fail closed even with root_gates_passed=False & ndjson_text=None!
        bogus_target = dataclasses.replace(target, tier="bogus_tier")
        ev_bogus = ThreeKernelEvidence(
            claimant_id=base_ev.claimant_id,
            stock_eval=base_ev.stock_eval,
            root_gates_passed=False,
            ndjson_text=None,
            reference_ndjson_text=None,
            nanoda_report=None,
            noetheron_report=None,
            blind_audits=base_ev.blind_audits,
        )
        vt = verify_three_kernel_promotion_gate(bogus_target, code, ev_bogus)
        self.assertFalse(vt.promoted)
        self.assertFalse(vt.gate_checks["stock_lean_v4_37"])
        self.assertTrue(any("unsupported_target_tier" in x for x in vt.violations))

        # 7. Bool rc/flags in noetheron_report (`False == 0`) MUST fail closed!
        for bad_noeth in ({"rc": False}, {"flags": False}):
            with self.subTest(noeth_bool=bad_noeth):
                ev_nb = ThreeKernelEvidence(
                    claimant_id=base_ev.claimant_id,
                    stock_eval=base_ev.stock_eval,
                    root_gates_passed=True,
                    ndjson_text=base_ev.ndjson_text,
                    reference_ndjson_text=base_ev.reference_ndjson_text,
                    nanoda_report=base_ev.nanoda_report,
                    noetheron_report={**dict(base_ev.noetheron_report or {}), **bad_noeth},
                    blind_audits=base_ev.blind_audits,
                )
                vnb = verify_three_kernel_promotion_gate(target, code, ev_nb)
                self.assertFalse(vnb.promoted)
                self.assertIn("dual_kernel_cic0", vnb.failed_gates)

    def test_negative_three_kernel_gate_rejects_blind_audit_collusion_and_noetheron_flags(self) -> None:
        target = _make_sample_target()
        code = f"{target.statement_code} := by\n  rfl"
        base_ev = _valid_evidence(target)

        # 1. Self-audit collusion (reviewer_id == claimant_id) MUST fail closed
        colluding_ev = ThreeKernelEvidence(
            claimant_id=base_ev.claimant_id,
            stock_eval=base_ev.stock_eval,
            root_gates_passed=True,
            ndjson_text=base_ev.ndjson_text,
            reference_ndjson_text=base_ev.reference_ndjson_text,
            nanoda_report=base_ev.nanoda_report,
            noetheron_report=base_ev.noetheron_report,
            blind_audits=_blind_audits(base_ev.claimant_id, collide_first=True),
        )
        vc = verify_three_kernel_promotion_gate(target, code, colluding_ev)
        self.assertFalse(vc.promoted)
        self.assertIn("blind_3mode_audit", vc.failed_gates)
        self.assertTrue(any("anti_collusion_self_audit" in x for x in vc.violations))

        # 2. Non-zero noetheron flags MUST fail closed
        flagged_noeth = ThreeKernelEvidence(
            claimant_id=base_ev.claimant_id,
            stock_eval=base_ev.stock_eval,
            root_gates_passed=True,
            ndjson_text=base_ev.ndjson_text,
            reference_ndjson_text=base_ev.reference_ndjson_text,
            nanoda_report=base_ev.nanoda_report,
            noetheron_report={**dict(base_ev.noetheron_report or {}), "flags": 2},
            blind_audits=base_ev.blind_audits,
        )
        vn = verify_three_kernel_promotion_gate(target, code, flagged_noeth)
        self.assertFalse(vn.promoted)
        self.assertIn("dual_kernel_cic0", vn.failed_gates)

    def test_negative_patience3_saturation_honest_p8_stop(self) -> None:
        target = _make_sample_target()
        code = f"{target.statement_code} := by\n  rfl"
        calls = {"n": 0}

        def gen(tgt, rnd, _sim_ctx):
            calls["n"] += 1
            return [
                CandidateSeed(
                    seed_id=f"s_{rnd}",
                    candidate_code=code,
                    model_id="Gemini Neon (XHigh)",
                    first_unjustified_step="irreducible_spectral_gap_lemma_missing",
                )
            ]

        def slean_fail(_tgt, specs):
            return {
                "accepted_seed_ids": [],
                "median_seed_ms": 14.0,
                "verdicts": [
                    {"seed_id": specs[0].seed_id, "accepted": False, "errors": ["irreducible_spectral_gap_lemma_missing"]}
                ],
            }

        receipt = run_closed_loop_engine_episode(
            target,
            config=EngineLoopConfig(max_rounds=8, saturation_patience=3),
            candidate_generator=gen,
            three_kernel_evaluator=lambda t, _s: _valid_evidence(t),
            slean_prober=slean_fail,
        )
        self.assertEqual(receipt["outcome"], "saturated_p8_handoff")
        self.assertFalse(receipt["promoted"])
        self.assertEqual(receipt["rounds_executed"], 3)
        self.assertEqual(calls["n"], 3)
        self.assertTrue(receipt["saturation_state"]["saturated"])
        self.assertTrue(receipt["saturation_state"]["should_handoff_to_human"])

    def test_cone_pin_immutable_permanent_sorry_and_manuscript_deferral(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            reg = repo / "PhysProof" / "Validation" / "PermanentSorryRegistry.lean"
            reg.parent.mkdir(parents=True, exist_ok=True)
            mods = [f"`PhysProof.Foundations.Metatheory.Perm{i}" for i in range(1, 12)]
            reg.write_text(
                "meta def permanentSorryModules : List Lean.Name := [\n  " + ",\n  ".join(mods) + "\n]\n",
                encoding="utf-8",
            )
            gal = repo / "PhysProof" / "Targets" / "Grid" / "GridAreaLaw.lean"
            gal.parent.mkdir(parents=True, exist_ok=True)
            gal.write_text("theorem uniform_area_law_unconditional : True := by\n  sorry\n", encoding="utf-8")
            demo = repo / "PhysProof" / "Physics" / "Demo.lean"
            demo.parent.mkdir(parents=True, exist_ok=True)
            demo.write_text("axiom demo_open_ax : True\ntheorem demo_t : True := by\n  trivial\n", encoding="utf-8")

            # Discover frontier defers GridAreaLaw by default
            f = discover_frontier_targets(repo, include_manuscript_level=False)
            self.assertEqual(f["protected_permanent_count"], 11)
            self.assertEqual(f["deferred_manuscript_count"], 1)
            self.assertEqual(f["actionable_count"], 1)

            # Cone pin succeeds on mutable non-permanent module
            pin = pin_target_cone(repo, "PhysProof/Physics/Demo.lean", "demo_t")
            self.assertEqual(pin["schema"], "physproof-rsi-pin/v2")

            # Immutable path rejected fail-closed
            with self.assertRaises(EngineLoopError):
                pin_target_cone(repo, "PhysProof/Validation/RootGates.lean", "x")

            # Protected permanent-sorry module rejected fail-closed
            with self.assertRaises(ProtectedPermanentSorryError):
                pin_target_cone(repo, "PhysProof/Foundations/Metatheory/Perm1.lean", "x")

        # Pre-proving immune screen Class-C (verify_kernels=False) MUST NOT suppress prover
        target = _make_sample_target()
        invoked = {"gen": 0}
        loewner_ob = SpeculativeObligation(
            obligation_id="engine_demo_cic0",
            family="loewner_square",
            candidate_params={
                "den": 1,
                "a00": 1, "a01": 0, "a11": 0,
                "b00": 2, "b01": 1, "b11": 1,
                "vx": 1, "vy": -2,
            },
            description="Speculative Loewner monotonicity obligation",
        )

        def gen_once(tgt, _r, _s):
            invoked["gen"] += 1
            return [
                CandidateSeed(
                    seed_id="s1",
                    candidate_code=f"{tgt.statement_code} := by\n  rfl",
                    model_id="Gemini Neon (XHigh)",
                    first_unjustified_step="check definitional equality",
                )
            ]

        res_class_c = run_closed_loop_engine_episode(
            target,
            config=EngineLoopConfig(verify_falsifier_kernels=False, max_rounds=1),
            candidate_generator=gen_once,
            three_kernel_evaluator=lambda t, _s: _valid_evidence(t),
            slean_prober=lambda _t, specs: {"accepted_seed_ids": [specs[0].seed_id], "median_seed_ms": 9.5, "verdicts": []},
            speculative_falsifier_obligation=loewner_ob,
        )
        self.assertEqual(invoked["gen"], 1)
        self.assertTrue(res_class_c["promoted"])

        # Held-out leakage check into SIM fails closed
        other = make_prover_target(
            target_id="engine_demo_other",
            niche="engine_demo",
            tier="zero_axiom",
            imports=(),
            frontier_cone="PhysProof.Targets.Demo",
            difficulty="medium",
            statement_code="theorem engine_demo_other (n : Nat) : 0 + n = n",
        )
        split = partition_evolve_heldout([target, other], seed="engine-loop-leak-test")
        ho_target = target if target.target_id in split.held_out_ids else other
        ledger = SimLedger.from_split(split)
        with self.assertRaises(HeldOutLeakageError):
            run_closed_loop_engine_episode(
                ho_target,
                candidate_generator=gen_once,
                three_kernel_evaluator=lambda t, _s: _valid_evidence(t),
                sim_ledger=ledger,
                split_name="evolve",
            )

    def test_positive_attempt_receipt_logging_jsonl_roundtrip_in_episode(self) -> None:
        target = _make_sample_target()
        good_code = f"{target.statement_code} := by\n  rfl"
        bad_code = f"{target.statement_code} := by\n  sorry"

        def gen(tgt, rnd, _sim_ctx):
            if rnd == 1:
                return [
                    CandidateSeed(
                        seed_id="r1_bad",
                        candidate_code=bad_code,
                        model_id="Gemini Neon (XHigh)",
                        first_unjustified_step="placeholder sorry rejected by prefilter",
                        prompt_text=f"Prove {tgt.decl_name} in round 1.",
                        sampling_seed=101,
                    )
                ]
            return [
                CandidateSeed(
                    seed_id="r2_good",
                    candidate_code=good_code,
                    model_id="Gemini Neon (XHigh)",
                    first_unjustified_step="definitional equality via rfl",
                    prompt_text=f"Repair {tgt.decl_name} in round 2 without sorry.",
                    sampling_seed=202,
                )
            ]

        def slean(_tgt, specs):
            return {
                "accepted_seed_ids": [specs[0].seed_id],
                "median_seed_ms": 8.5,
                "verdicts": [{"seed_id": specs[0].seed_id, "accepted": True, "elapsed_ms": 8.5, "errors": []}],
            }

        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "attempts.jsonl"
            log = AttemptReceiptLog(jsonl_path=log_path)
            receipt = run_closed_loop_engine_episode(
                target,
                config=EngineLoopConfig(max_rounds=3),
                candidate_generator=gen,
                three_kernel_evaluator=lambda t, _s: _valid_evidence(t),
                slean_prober=slean,
                attempt_log=log,
                episode_id="ep-attempt-log-demo",
            )
            self.assertTrue(receipt["promoted"])
            self.assertEqual(receipt["rounds_executed"], 2)
            self.assertEqual(len(receipt["attempt_receipts"]), 2)
            self.assertEqual(receipt["attempt_summary"]["total_attempts"], 2)
            self.assertEqual(receipt["attempt_summary"]["promoted_attempts"], 1)
            self.assertEqual(receipt["attempt_summary"]["failed_attempts"], 1)
            self.assertGreater(receipt["attempt_summary"]["total_tokens"], 0)

            loaded = AttemptReceiptLog.load_jsonl(log_path)
            self.assertEqual(len(loaded), 2)
            r1, r2 = loaded
            self.assertEqual(r1["schema"], SCHEMA_ENGINE_ATTEMPT)
            self.assertFalse(r1["promoted"])
            self.assertEqual(r1["seed"], 101)
            self.assertEqual(r1["gate_verdicts"]["prefilter_forbidden_tactics"], "fail")
            self.assertIn("forbidden_tactic", r1["failure_reason"])
            self.assertTrue(r2["promoted"])
            self.assertEqual(r2["seed"], 202)
            self.assertEqual(r2["failure_reason"], "")
            for gk in REQUIRED_ATTEMPT_GATE_KEYS:
                self.assertIn(gk, r2["gate_verdicts"])
            self.assertEqual(
                scrub_local_paths("/home/exampleuser/Projects/PhysProof/Foo.lean"),
                "<local_home>/Projects/PhysProof/Foo.lean",
            )

    def test_negative_attempt_receipt_validation_fail_closed(self) -> None:
        target = _make_sample_target()
        code = f"{target.statement_code} := by\n  rfl"
        all_pass = {k: "pass" for k in REQUIRED_ATTEMPT_GATE_KEYS}
        base_ok = build_attempt_receipt(
            episode_id="ep-neg-test",
            target=target,
            split_name="evolve",
            round_idx=1,
            attempt_idx=1,
            seed_id="s1",
            model_id="Gemini Neon (XHigh)",
            seed=42,
            prompt_text="Prove engine_demo_cic0 without axioms.",
            candidate_code=code,
            first_unjustified_step="check definitional rfl",
            gate_verdicts=all_pass,
            promoted=True,
            failure_reason="",
        )
        validate_attempt_receipt(base_ok)

        # 1. Tampered prompt_sha256 MUST fail closed
        bad_prompt_sha = dict(base_ok, prompt_sha256="0" * 64)
        with self.assertRaises(AttemptReceiptError):
            validate_attempt_receipt(bad_prompt_sha)

        # 2. Missing / blank / bool seed MUST fail closed
        for bad_seed in ("", "   ", None, True):
            with self.subTest(bad_seed=bad_seed):
                with self.assertRaises(AttemptReceiptError):
                    validate_attempt_receipt(dict(base_ok, seed=bad_seed))

        # 3. Token sum mismatch MUST fail closed
        bad_toks = dict(base_ok["tokens"], total_tokens=base_ok["tokens"]["total_tokens"] + 5)
        with self.assertRaises(AttemptReceiptError):
            validate_attempt_receipt(dict(base_ok, tokens=bad_toks))

        # 4. Failed attempt with empty failure_reason MUST fail closed
        bad_fail_reason = dict(base_ok, promoted=False, failure_reason="   ")
        with self.assertRaises(AttemptReceiptError):
            validate_attempt_receipt(bad_fail_reason)

        # 5. Promoted=True with a failing promotion gate MUST fail closed
        bad_gates = dict(all_pass, dual_kernel_cic0="fail")
        with self.assertRaises(AttemptReceiptError):
            validate_attempt_receipt(dict(base_ok, promoted=True, gate_verdicts=bad_gates))

        # 6. PII / local home path leak MUST fail closed
        pii_prompt = "Read /home/alice/secret/file.lean"
        pii_rec = dict(
            base_ok,
            prompt_text=pii_prompt,
            prompt_sha256=__import__("hashlib").sha256(pii_prompt.encode("utf-8")).hexdigest(),
        )
        with self.assertRaises(ValueError):
            validate_attempt_receipt(pii_rec)


if __name__ == "__main__":
    unittest.main()
