"""Unit tests for `forge.sim_ledger` (`ForgeSIM` CRSI memory & evolve/held-out firewall)."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from forge.sim_ledger import (
    ALLOWED_TABLE4_CATEGORIES,
    KERNEL_AUTHORITY,
    SCHEMA_FORGE_SIM,
    HeldOutLeakageError,
    OverScaffoldingLockError,
    SimFirewallError,
    SimLedger,
    alpha_rename_lean_target,
    assert_sim_touched_components_allowed,
    partition_evolve_heldout,
    render_sim_for_optimizer,
)
from guards.model_policy import ModelPolicyViolationError


def _sample_items() -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for i in range(1, 15):
        items.append((f"T_CIC0_{i:02d}", "zero_axiom"))
    for i in range(1, 11):
        items.append((f"T_STD_{i:02d}", "standard"))
    return items


def _valid_prov(model: str = "Gemini Neon (High)", round_num: int = 1) -> dict[str, object]:
    return {
        "policy_model": model,
        "lean_version": "4.37.0",
        "tier": "zero_axiom",
        "track_id": "T4_prover_swarm",
        "round": round_num,
    }


class TestSimLedger(unittest.TestCase):
    def test_stratified_split_determinism_and_disjointness(self) -> None:
        items = _sample_items()
        s1 = partition_evolve_heldout(items, seed="seed-v1")
        s2 = partition_evolve_heldout(items, seed="seed-v1")
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1.evolve_ids), 12)
        self.assertEqual(len(s1.held_out_ids), 12)
        self.assertEqual(s1.stratum_counts["zero_axiom"], {"evolve": 7, "held_out": 7, "total": 14})
        self.assertEqual(s1.stratum_counts["standard"], {"evolve": 5, "held_out": 5, "total": 10})
        self.assertTrue(set(s1.evolve_ids).isdisjoint(s1.held_out_ids))
        self.assertEqual(len(s1.evolve_split_sha256), 64)
        self.assertEqual(len(s1.heldout_split_sha256), 64)

    def test_stage_commit_merge_carry_and_untruncated_render(self) -> None:
        split = partition_evolve_heldout(_sample_items())
        ledger = SimLedger.from_split(split)
        ev0, ev1, ev2 = split.evolve_ids[:3]

        # Attempt 1: fixes ev0, misses ev1
        s1 = ledger.stage_attempt(
            root_cause="Missing omega normalization before bitvec shift",
            action_summary="Add canonical bv_omega tactic pre-step in Col 3 zero_axiom rules",
            predicted_targets=[ev0, ev1],
            touched_components=["forge/prover_swarm.py"],
            table4_category="inherited_and_extended",
            provenance=_valid_prov("Gemini Neon (High)", round_num=1),
            stratum="zero_axiom",
            baseline_passed_targets=[],
        )
        c1 = ledger.commit_attempt_outcome(
            attempt_id=s1.attempt_id,
            passed_targets=[ev0],
            total=12,
            observation_summary="ev0 passed in 31 ms; ev1 hit heartbeat limit",
            cu_consumed=0.12,
        )
        self.assertEqual(c1["outcome"]["fixed"], [ev0])
        self.assertEqual(c1["outcome"]["missed"], [ev1])
        self.assertEqual(c1["outcome"]["source_regressions"], [])

        # Attempt 2: zero-fix & reverted attempt MUST still persist (P8) and track source_regressions
        s2 = ledger.stage_attempt(
            root_cause="Markdown fence parser drops multi-line proof block",
            action_summary="Tighten Col 4 fence regex on triple backticks",
            predicted_targets=[ev1, ev2],
            touched_components=["forge/prover_swarm.py"],
            table4_category="setting_dependent_adapter",
            provenance=_valid_prov("Gemini Neon (High)", round_num=2),
            stratum="zero_axiom",
            baseline_passed_targets=[ev0],
        )
        c2 = ledger.commit_attempt_outcome(
            attempt_id=s2.attempt_id,
            passed_targets=[],
            total=12,
            observation_summary="Over-strict fence parser broke ev0 and fixed 0 targets; reverted",
            cu_consumed=0.05,
            reverted_or_replaced=True,
        )
        self.assertEqual(c2["outcome"]["fixed"], [])
        self.assertEqual(c2["outcome"]["source_regressions"], [ev0])
        self.assertTrue(c2["outcome"]["reverted_or_replaced"])

        # Attempt 3: second zero-fix on same setting_dependent_adapter triggers Rule 9!
        s3 = ledger.stage_attempt(
            root_cause="Markdown fence parser drops multi-line proof block",
            action_summary="Fallback strip before first tactic keyword",
            predicted_targets=[ev1],
            touched_components=["forge/prover_swarm.py"],
            table4_category="setting_dependent_adapter",
            provenance=_valid_prov("Gemini Neon (High)", round_num=3),
            stratum="zero_axiom",
            baseline_passed_targets=[ev0],
        )
        ledger.commit_attempt_outcome(
            attempt_id=s3.attempt_id,
            passed_targets=[ev0],
            total=12,
            observation_summary="Still 0 new fixes on ev1",
            cu_consumed=0.04,
            reverted_or_replaced=True,
        )

        # Manually add duplicate problem to test deterministic merge_duplicate_root_causes
        ledger.problems.append(
            {
                "id": "P9",
                "root_cause": "missing  omega normalization before bitvec shift!!!",
                "table4_category": "inherited_and_extended",
                "stratum": "zero_axiom",
                "opened_round": 4,
                "attempts": [{"attempt_id": "P9-A99", "action": "dup", "observation": "ok", "outcome": {"fixed": []}}],
            }
        )
        merged = ledger.merge_duplicate_root_causes()
        self.assertEqual(merged, {"P9": "P1"})
        self.assertEqual(ledger.aliases["P9"], "P1")
        self.assertEqual(ledger.resolve_problem_id("P9"), "P1")
        p1 = next(p for p in ledger.problems if p["id"] == "P1")
        self.assertEqual(len(p1["attempts"]), 2)

        # Carry forward to higher capability tier (High -> XHigh)
        carried = ledger.carry_forward(next_policy_model="Gemini Neon (XHigh)", session_tag="wave-2")
        self.assertTrue(carried["capability_upgraded"])

        rendered = render_sim_for_optimizer(ledger, held_out_ids=split.held_out_ids)
        self.assertIn("RULE 9 FRONTIER CAPABILITY PRUNE PASS MANDATED", rendered)
        self.assertIn("capability_tier_upgrade", rendered)
        self.assertIn("stalled_setting_dependent_adapter:P2", rendered)
        self.assertIn("P9-A99", rendered)
        self.assertIn(ev0, rendered)
        for ho_id in split.held_out_ids:
            self.assertNotIn(ho_id, rendered)

        # Save & reload preserves schema, hashes, and zero-PII
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sim_ledger.json"
            sha = ledger.save(p)
            self.assertEqual(len(sha), 64)
            reloaded = SimLedger.load(p, held_out_ids=split.held_out_ids)
            self.assertEqual(reloaded.ledger_sha256(), sha)
            self.assertEqual(reloaded.to_dict()["schema"], SCHEMA_FORGE_SIM)
            self.assertEqual(reloaded.to_dict()["kernel_authority"], KERNEL_AUTHORITY)

    def test_heldout_leakage_rejected_fail_closed(self) -> None:
        split = partition_evolve_heldout(_sample_items())
        ledger = SimLedger.from_split(split)
        ho0 = split.held_out_ids[0]
        ev0 = split.evolve_ids[0]

        # 1. Held-out target in predicted_targets fails closed
        with self.assertRaises(HeldOutLeakageError):
            ledger.stage_attempt(
                root_cause="Bad attempt referencing held-out",
                action_summary="Tune on held-out",
                predicted_targets=[ho0],
                touched_components=["forge/prover_swarm.py"],
                table4_category="reused_with_adaptation",
                provenance=_valid_prov(),
            )

        # 2. Held-out target in passed_targets on commit fails closed
        staged = ledger.stage_attempt(
            root_cause="Legit evolve problem",
            action_summary="Refine tactic order",
            predicted_targets=[ev0],
            touched_components=["forge/prover_swarm.py"],
            table4_category="reused_directly",
            provenance=_valid_prov(),
        )
        with self.assertRaises(HeldOutLeakageError):
            ledger.commit_attempt_outcome(
                attempt_id=staged.attempt_id,
                passed_targets=[ev0, ho0],
                total=12,
                observation_summary="Accidental held-out pass leaked",
            )

        # 3. Held-out target still rejected after save/reload even WITHOUT passing held_out_ids explicitly!
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sim_ledger.json"
            ledger.save(p)
            reloaded = SimLedger.load(p)
            with self.assertRaises(HeldOutLeakageError):
                reloaded.stage_attempt(
                    root_cause="Post-reload held-out probe",
                    action_summary="Leak check",
                    predicted_targets=[ho0],
                    touched_components=["forge/prover_swarm.py"],
                    table4_category="reused_directly",
                    provenance=_valid_prov(),
                )

        # 4. Held-out ID text leaked into root_cause fails closed in stage_attempt and in render_sim_for_optimizer
        bad_ledger = SimLedger.from_split(split)
        leaky = f"Leaky mention of {ho0} in prose"
        clean = {
            "action_summary": "Attempt",
            "predicted_targets": [ev0],
            "touched_components": ["forge/prover_swarm.py"],
            "table4_category": "reused_directly",
            "provenance": _valid_prov(),
        }
        with self.assertRaises(HeldOutLeakageError):
            bad_ledger.stage_attempt(root_cause=leaky, **clean)
        st = bad_ledger.stage_attempt(root_cause="Clean prose", **clean)
        bad_ledger.commit_attempt_outcome(
            attempt_id=st.attempt_id,
            passed_targets=[ev0],
            total=12,
            observation_summary="done",
        )
        bad_ledger.problems[0]["root_cause"] = leaky  # as an older version stored it
        with self.assertRaises(HeldOutLeakageError):
            render_sim_for_optimizer(bad_ledger)

    def test_tcb_and_immutable_components_rejected_fail_closed(self) -> None:
        split = partition_evolve_heldout(_sample_items())
        ledger = SimLedger.from_split(split)
        ev0 = split.evolve_ids[0]

        forbidden_paths = [
            "guards/rsi_guard.py",
            "guards/model_policy.py",
            "TRUST.md",
            "PhysProof/Linter.lean",
            "PhysProof/Validation/RootGates.lean",
            "PhysProof/Validation/PermanentSorryRegistry.lean",
            "metal/tcb/stage0-lrat-check/src/lib.rs",
            "../TRUST.md",
            "PhysProof/Foundations/ItFromBit/GapCorrectness.lean",
            ".github/workflows/ci.yml",
        ]
        for bad_path in forbidden_paths:
            with self.assertRaises(SimFirewallError, msg=f"Must block {bad_path!r}"):
                assert_sim_touched_components_allowed([bad_path])
            with self.assertRaises(SimFirewallError, msg=f"stage_attempt must block {bad_path!r}"):
                ledger.stage_attempt(
                    root_cause="Attempted TCB edit",
                    action_summary="Weaken guard",
                    predicted_targets=[ev0],
                    touched_components=[bad_path],
                    table4_category="reused_directly",
                    provenance=_valid_prov(),
                )

    def test_pii_scrub_enforced_on_stage_commit_save_and_load(self) -> None:
        split = partition_evolve_heldout(_sample_items())
        ledger = SimLedger.from_split(split)
        ev0 = split.evolve_ids[0]

        for pii_text in (
            "Failed under /home/alice/Projects/PhysProof",
            "Contact user@gmail.com for logs",
            "Host box.tailnet.ts.net timed out",
        ):
            with self.assertRaises(ValueError):
                ledger.stage_attempt(
                    root_cause=pii_text,
                    action_summary="Safe action",
                    predicted_targets=[ev0],
                    touched_components=["forge/prover_swarm.py"],
                    table4_category="reused_directly",
                    provenance=_valid_prov(),
                )

        # Tampered on-disk file with PII must fail closed on load
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "dirty_sim.json"
            p.write_text(
                '{"schema":"physproof-forge-sim/v1","kernel_authority":0,"problems":[{"id":"P1","root_cause":"/Users/bob/secret"}]}',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                SimLedger.load(p)

    def test_empty_predicted_targets_and_banned_model_rejected(self) -> None:
        split = partition_evolve_heldout(_sample_items())
        ledger = SimLedger.from_split(split)
        ev0 = split.evolve_ids[0]

        with self.assertRaises(SimFirewallError):
            ledger.stage_attempt(
                root_cause="No prediction given",
                action_summary="Blind tweak",
                predicted_targets=[],
                touched_components=["forge/prover_swarm.py"],
                table4_category="reused_directly",
                provenance=_valid_prov(),
            )

        for banned in ("flash", "Gemini 4 Argon", "Gemini Carbon (High)", "inherit"):
            with self.assertRaises(ModelPolicyViolationError):
                ledger.stage_attempt(
                    root_cause="Banned model provenance",
                    action_summary="Run cheap model",
                    predicted_targets=[ev0],
                    touched_components=["forge/prover_swarm.py"],
                    table4_category="reused_directly",
                    provenance=_valid_prov(banned),
                )

        self.assertEqual(len(ALLOWED_TABLE4_CATEGORIES), 4)

    def test_overscaffolding_subtractive_lock_engages_blocks_additive_and_clears_on_rule9_prune(self) -> None:
        split = partition_evolve_heldout(_sample_items())
        ledger = SimLedger.from_split(split)
        ev0, ev1 = split.evolve_ids[:2]

        # Healthy run does NOT engage lock
        ok_drift = ledger.check_overscaffolding_drift(
            mean_proof_loc_ratio=1.08,
            interlock_rejection_rate=0.0,
        )
        self.assertFalse(ok_drift["drift_detected"])
        self.assertFalse(ok_drift["subtractive_lock_active"])

        # Seed baseline attempt + upgrade capability tier
        s0 = ledger.stage_attempt(
            root_cause="Initial CIC_0 tactic chain",
            action_summary="Add baseline tactic",
            predicted_targets=[ev0],
            touched_components=["forge/prover_swarm.py"],
            table4_category="reused_directly",
            provenance=_valid_prov("Gemini Neon (High)", round_num=1),
        )
        ledger.commit_attempt_outcome(
            attempt_id=s0.attempt_id,
            passed_targets=[ev0],
            total=12,
            observation_summary="ev0 verified",
        )
        ledger.carry_forward(next_policy_model="Gemini Neon (XHigh)", session_tag="wave3-upgrade")

        # Trigger over-scaffolding drift (LOC bloat + interlock spike + post-upgrade probe regression)
        drift = ledger.check_overscaffolding_drift(
            mean_proof_loc_ratio=1.48,
            interlock_rejection_rate=0.17,
            probes_per_solve=5.2,
            prior_probes_per_solve=1.8,
        )
        self.assertTrue(drift["drift_detected"])
        self.assertTrue(drift["subtractive_lock_active"])
        self.assertEqual(len(drift["triggers"]), 3)
        self.assertIn("SUBTRACTIVE_LOCK_ACTIVE", render_sim_for_optimizer(ledger))

        # Additive attempts are now BLOCKED fail-closed
        with self.assertRaises(OverScaffoldingLockError):
            ledger.stage_attempt(
                root_cause="More scaffolding",
                action_summary="Add redundant adapter",
                predicted_targets=[ev1],
                touched_components=["forge/prover_swarm.py"],
                table4_category="setting_dependent_adapter",
                provenance=_valid_prov("Gemini Neon (XHigh)", round_num=2),
                attempt_mode="additive",
            )

        # Rule-9 prune attempt is allowed and clears the lock when non-regressing
        prune_staged = ledger.stage_attempt(
            root_cause="Rule-9 prune pass after Neon XHigh upgrade",
            action_summary="Remove bloated adapter scaffolding",
            predicted_targets=[ev1],
            touched_components=["forge/prover_swarm.py"],
            table4_category="reused_with_adaptation",
            provenance=_valid_prov("Gemini Neon (XHigh)", round_num=2),
            baseline_passed_targets=[ev0],
            attempt_mode="rule9_prune",
        )
        ledger.commit_attempt_outcome(
            attempt_id=prune_staged.attempt_id,
            passed_targets=[ev0, ev1],
            total=12,
            observation_summary="Pruned scaffolding cleanly; 0 regressions",
        )
        self.assertFalse(ledger.subtractive_lock["active"])
        self.assertEqual(ledger.subtractive_lock["cleared_by_attempt_id"], prune_staged.attempt_id)

        # Additive attempts succeed again after clearing
        after = ledger.stage_attempt(
            root_cause="Post-prune clean refinement",
            action_summary="Targeted lemma hint",
            predicted_targets=[ev1],
            touched_components=["forge/prover_swarm.py"],
            table4_category="reused_directly",
            provenance=_valid_prov("Gemini Neon (XHigh)", round_num=3),
            attempt_mode="additive",
        )
        self.assertTrue(after.attempt_id)

    def test_alpha_rename_lean_target_preserves_structure_and_rejects_invalid_decl(self) -> None:
        stmt = "theorem q411_scale (x y : Int) (hx : 0 <= x) : x + y = y + x"
        r1 = alpha_rename_lean_target(stmt, seed="alpha-w3")
        r2 = alpha_rename_lean_target(stmt, seed="alpha-w3")
        self.assertEqual(r1, r2)
        self.assertNotEqual(r1["renamed_name"], "q411_scale")
        self.assertIn("x", r1["binder_map"])
        self.assertIn("y", r1["binder_map"])
        self.assertIn("hx", r1["binder_map"])
        self.assertNotEqual(r1["renamed_statement"], stmt)
        self.assertIn(r1["binder_map"]["x"], r1["renamed_statement"])
        self.assertIn(r1["binder_map"]["y"], r1["renamed_statement"])
        # Dotted projections must not be corrupted
        stmt_dot = "theorem mat_tr (M : Matrix (Fin 2) (Fin 2) Real) : Matrix.trace M = Matrix.trace M"
        rd = alpha_rename_lean_target(stmt_dot, seed="alpha-w3")
        self.assertIn("Matrix.trace", rd["renamed_statement"])
        self.assertIn(rd["binder_map"]["M"], rd["renamed_statement"])
        # Invalid non-theorem input fails closed
        with self.assertRaises(SimFirewallError):
            alpha_rename_lean_target("def not_a_theorem := 1")


if __name__ == "__main__":
    unittest.main()
