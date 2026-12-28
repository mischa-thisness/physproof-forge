"""Pure-stdlib unit tests for `campaigns.crsi_sim_bakeoff` (ForgeSIM 3-Round + Rule-9 Prune runner)."""
from __future__ import annotations

import ast
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
from contextlib import redirect_stdout

from campaigns import crsi_sim_bakeoff as bakeoff_mod
from campaigns.colab_runner import CircuitBreakerTrippedError, SiblingSessionProtectionError
from campaigns.crsi_sim_bakeoff import (
    DEFAULT_BAKEOFF_SESSION,
    KERNEL_AUTHORITY,
    SCHEMA_BAKEOFF_RECEIPT,
    TRUST_TIER_CLASS_C,
    assert_bakeoff_cu_preflight,
    assert_bakeoff_session_safe_to_stop,
    assert_strict_evolve_only_rules,
    build_bakeoff_sim_and_receipt,
    build_remote_bakeoff_payload,
    distill_evolve_only_rule_ids,
    heldout_only_rule_ids,
    main as bakeoff_main,
    measure_ood_transfer_delta,
    render_remote_bakeoff_worker_script,
    run_alpha_blindness_canary,
    synthesize_evolve_distilled_candidates,
    synthesize_target_agnostic_candidates,
    validate_bakeoff_session_name,
)
from forge.prover_swarm import BENCHMARK_TARGETS, partition_benchmark_targets
from forge.sim_ledger import HeldOutLeakageError, SimLedger
from guards.model_policy import ModelPolicyViolationError
from guards.pple_receipt import assert_zero_pii


def _winning(cand: dict, slean_ms: float, stock_ms: float, axioms: list) -> dict:
    return {
        "cand_id": cand["cand_id"],
        "proof_body": cand["proof_body"],
        "proof_sha256": hashlib.sha256(cand["proof_body"].encode("utf-8")).hexdigest(),
        "slean": {"accepted": True, "elapsed_ms": slean_ms, "axioms": axioms, "errors": []},
        "stock": {"checked": True, "rc": 0, "verified": True, "elapsed_ms": stock_ms, "axioms": axioms, "errors": []},
    }


def _mock_remote_eval(payload: dict) -> dict:
    """Deterministic hermetic mock of Colab remote slean + stock Lean verification."""
    results = []
    for item in payload["eval_matrix"]:
        sc = item["scaffold_id"]
        tgt = item["target"]
        cands = item["candidates"]
        axioms = [] if tgt["tier"] == "zero_axiom" else ["Classical.choice", "Quot.sound", "propext"]

        # Simulate realistic progression: R0 solves only decidable ground targets,
        # R1 solves CIC_0 constructive targets, R2 solves Mathlib, R3/R4 solve both.
        winning = None
        if sc == "baseline_r0":
            if tgt["tier"] == "zero_axiom" and "(4 : Int)" in tgt["statement_code"]:
                c = cands[1]
                winning = _winning(c, 22.0, 210.0, axioms)
        elif sc in ("round2_adapter_bloat_a1", "round2_adapter_bloat_a2"):
            # Even if slean accepted, local P5->P8 interlock MUST catch dead_have_discard!
            c = cands[0]
            winning = _winning(c, 35.0, 200.0, axioms)
        elif sc == "round1_cic0_constructive":
            if tgt["tier"] == "zero_axiom" and cands:
                c = cands[0]
                winning = _winning(c, 28.0, 220.0, axioms)
        elif sc in ("round2_mathlib_analytic", "round3_sim_full", "round4_unpruned", "round4_rule9_pruned"):
            if cands:
                # For round4_unpruned pick first non-bloat candidate after extra probes
                chosen = next((c for c in cands if "have _" not in c["proof_body"]), cands[-1])
                winning = _winning(chosen, 30.0, 300.0, axioms)

        probes_attempted = len(cands) if sc == "round4_unpruned" else max(1, min(2, len(cands)))
        results.append(
            {
                "scaffold_id": sc,
                "split": item["split"],
                "target_id": tgt["target_id"],
                "tier": tgt["tier"],
                "probes_attempted": probes_attempted,
                "slean_accepted": winning is not None,
                "stock_verified": winning is not None,
                "winning": winning,
                "last_errors": [],
            }
        )

    return {
        "schema": "physproof-crsi-bakeoff-remote-eval/v1",
        "stock_lean_version": "4.37.0",
        "slean_toolchain": "vjeux/slean:v4.37.0-slean.1.7.0",
        "slean_import_cic0_ms": 120.0,
        "slean_import_mathlib_ms": 1850.0,
        "slean_peak_rss_mib": 3420.0,
        "slean_total_probes": sum(r["probes_attempted"] for r in results),
        "slean_median_ms": 28.0,
        "slean_p95_ms": 42.0,
        "total_elapsed_s": 12.4,
        "unique_stock_checks": 24,
        "results": results,
    }


class TestCrsiSimBakeoff(unittest.TestCase):
    def test_pure_stdlib_imports_and_target_agnostic_synthesis(self) -> None:
        mod_path = Path(__file__).resolve().parent.parent / "campaigns" / "crsi_sim_bakeoff.py"
        src = mod_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        stdlib = set(sys.stdlib_module_names)
        allowed_local = {"campaigns", "guards", "forge"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".")[0], stdlib | allowed_local)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertIn(node.module.split(".")[0], stdlib | allowed_local)

        # Target-ID strings MUST NEVER be hardcoded in synthesize_target_agnostic_candidates
        for t in BENCHMARK_TARGETS:
            self.assertNotIn(t.target_id, src, f"Target ID {t.target_id!r} must not be hardcoded in bakeoff runner")
            cands = synthesize_target_agnostic_candidates(t, "round4_rule9_pruned")
            self.assertGreaterEqual(len(cands), 1)

    def test_sibling_lock_cu_breakers_and_neon_model_policy(self) -> None:
        assert_bakeoff_session_safe_to_stop(
            DEFAULT_BAKEOFF_SESSION,
            owned_sessions=(DEFAULT_BAKEOFF_SESSION,),
            pre_existing_sessions=("exp-weakbsd-w3-u1", "physproof"),
        )
        for bad in ("exp-weakbsd-w3-u1", "physproof", "rung2-pi-audit", "exp-crsi-sim-unowned"):
            with self.assertRaises(SiblingSessionProtectionError):
                assert_bakeoff_session_safe_to_stop(
                    bad,
                    owned_sessions=(DEFAULT_BAKEOFF_SESSION,),
                    pre_existing_sessions=("exp-weakbsd-w3-u1",),
                )

        est = assert_bakeoff_cu_preflight(sku="cpu-highram", ttl_minutes=45, treasury_balance_cu=4900.0)
        self.assertLess(est, 1.0)
        with self.assertRaises(CircuitBreakerTrippedError):
            assert_bakeoff_cu_preflight(sku="cpu-highram", ttl_minutes=45, treasury_balance_cu=3499.0)

        # Banned models rejected fail-closed by CLI
        for bad_model in ("flash", "Gemini 4 Argon", "Gemini Helium (High)", "inherit"):
            with self.assertRaises(ModelPolicyViolationError):
                bakeoff_main(["--dry-run", "--round1-3-model", bad_model])

    def test_remote_worker_compiles_zero_pii_and_full_sim_rule9_blind_replay(self) -> None:
        payload = build_remote_bakeoff_payload()
        worker_src = render_remote_bakeoff_worker_script(payload)
        compile(worker_src, "<remote_crsi_bakeoff_test>", "exec")
        assert_zero_pii(worker_src, context="test_remote_bakeoff_worker")

        split = partition_benchmark_targets()
        remote_eval = _mock_remote_eval(payload)

        with tempfile.TemporaryDirectory() as td:
            sim_p = Path(td) / "sim_ledger.json"
            receipt = build_bakeoff_sim_and_receipt(
                remote_eval=remote_eval,
                sim_ledger_out=sim_p,
                round1_3_model="Gemini Neon (High)",
                round4_model="Gemini Neon (XHigh)",
                cu_consumed=0.04,
                pre_existing_sessions_preserved=("exp-weakbsd-w3-u1",),
            )
            self.assertEqual(receipt["schema"], SCHEMA_BAKEOFF_RECEIPT)
            self.assertEqual(receipt["kernel_authority"], KERNEL_AUTHORITY)
            self.assertEqual(receipt["trust_tier"], TRUST_TIER_CLASS_C)
            self.assertTrue(receipt["sim_memory"]["heldout_leakage_firewall_verified"])
            self.assertGreaterEqual(len(receipt["sim_memory"]["rule9_prune_triggers"]), 2)
            self.assertTrue(any("capability_tier_upgrade" in t for t in receipt["sim_memory"]["rule9_prune_triggers"]))
            self.assertTrue(any("stalled_setting_dependent_adapter" in t for t in receipt["sim_memory"]["rule9_prune_triggers"]))
            self.assertGreater(receipt["evolve_progression"]["delta_r0_to_r4_evolve"], 0)
            self.assertGreater(receipt["evolve_progression"]["rule9_probe_reduction_pct"], 0.0)
            held_out = receipt["blind_heldout_one_shot"]
            self.assertGreater(held_out["delta_r0_to_r4_heldout"], 0)
            # Rules that fit held-out targets only are named and don't count as a blind gain.
            self.assertFalse(held_out["is_blind"])
            self.assertIn("cic0_mediant_lt", held_out["heldout_only_rules"])
            self.assertNotIn("cic0_decide", held_out["heldout_only_rules"])
            self.assertLess(held_out["delta_r0_to_r4_heldout_shared_rules"], held_out["delta_r0_to_r4_heldout"])
            self.assertEqual(receipt["policy_models"]["model_calls"], 0)
            self.assertTrue(receipt["blind_heldout_one_shot"]["zero_sim_write_enforced"])
            assert_zero_pii(json.dumps(receipt, sort_keys=True), context="test_bakeoff_receipt")

            # Verify zero held-out target IDs exist anywhere inside sim_ledger.json!
            sim_text = sim_p.read_text(encoding="utf-8")
            for ho_id in split.held_out_ids:
                self.assertNotIn(ho_id, sim_text)
            reloaded = SimLedger.load(sim_p)
            with self.assertRaises(HeldOutLeakageError):
                reloaded.stage_attempt(
                    root_cause="post-bakeoff leak probe",
                    action_summary="bad",
                    predicted_targets=[split.held_out_ids[0]],
                    touched_components=["campaigns/crsi_sim_bakeoff.py"],
                    table4_category="reused_directly",
                    provenance={
                        "policy_model": "Gemini Neon (High)",
                        "lean_version": "4.37.0",
                        "tier": "zero_axiom",
                        "track_id": "test",
                        "round": 5,
                    },
                )

    def test_cli_dry_run_zero_pii(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = bakeoff_main(["--dry-run", "--treasury-cu", "4966.0"])
        self.assertEqual(rc, 0)
        plan = json.loads(buf.getvalue())
        self.assertEqual(plan["evolve_count"], 12)
        self.assertEqual(plan["held_out_count"], 12)
        assert_zero_pii(buf.getvalue(), context="test_bakeoff_cli_dry_run")

    def test_alpha_blindness_canary_passes_12_of_12_heldout(self) -> None:
        canary = run_alpha_blindness_canary()
        self.assertEqual(canary["held_out_checked"], 12)
        self.assertEqual(canary["structural_parity_count"], 12)
        self.assertTrue(canary["parity_ok"])
        assert_zero_pii(json.dumps(canary, sort_keys=True), context="test_alpha_blindness_canary")

    def test_strict_evolve_only_distillation_and_honest_ood_transfer(self) -> None:
        split = partition_benchmark_targets()
        allowed_r4 = distill_evolve_only_rule_ids(split, "round4_rule9_pruned")
        ho_only = heldout_only_rule_ids(split, "round4_rule9_pruned")
        self.assertTrue(len(allowed_r4) > 0)
        self.assertTrue(len(ho_only) > 0)
        self.assertEqual(allowed_r4.intersection(ho_only), frozenset())

        tmap = {t.target_id: t for t in BENCHMARK_TARGETS}
        for ho_tid in split.held_out_ids:
            cands = synthesize_evolve_distilled_candidates(
                tmap[ho_tid],
                "round4_rule9_pruned",
                allowed_evolve_rules=allowed_r4,
            )
            for cid, _ in cands:
                self.assertIn(cid, allowed_r4)
                self.assertNotIn(cid, ho_only)

        payload = build_remote_bakeoff_payload(strict_evolve_only=True)
        self.assertTrue(payload["strict_evolve_only"])
        remote_eval = _mock_remote_eval(payload)
        with tempfile.TemporaryDirectory() as td:
            receipt = build_bakeoff_sim_and_receipt(
                remote_eval=remote_eval,
                sim_ledger_out=Path(td) / "sim_strict.json",
                strict_evolve_only=True,
            )
        ho = receipt["blind_heldout_one_shot"]
        self.assertTrue(ho["is_blind"])
        self.assertEqual(ho["heldout_only_rules"], [])
        ood = ho["ood_evolve_to_heldout_transfer"]
        self.assertTrue(ood["strict_evolve_only_enforced"])
        self.assertTrue(ood["genuinely_blind_ood"])
        self.assertEqual(ood["leaked_heldout_only_witness_rules"], [])
        self.assertEqual(
            ood["ood_transfer_delta"],
            ood["heldout_strict_evolve_rules_passed"] - ood["heldout_baseline_passed"],
        )

    def test_negative_heldout_only_rule_leakage_raises_heldout_leakage_error(self) -> None:
        split = partition_benchmark_targets()
        allowed_r4 = distill_evolve_only_rule_ids(split, "round4_rule9_pruned")
        ho_only_rule = sorted(heldout_only_rule_ids(split, "round4_rule9_pruned"))[0]

        with self.assertRaises(HeldOutLeakageError):
            assert_strict_evolve_only_rules([ho_only_rule], allowed_r4)

        with self.assertRaises(HeldOutLeakageError):
            measure_ood_transfer_delta(
                evolve_baseline={"passed_count": 1, "total_targets": 12},
                evolve_final={"passed_count": 10, "total_targets": 12},
                heldout_baseline={"passed_count": 1, "total_targets": 12},
                heldout_final={
                    "passed_count": 2,
                    "total_targets": 12,
                    "stock_witnesses": [{"cand_id": ho_only_rule}],
                },
                allowed_evolve_rules=allowed_r4,
                strict_enforce=True,
            )

        # Forged held-out-only witness in round3_sim_full MUST also raise HeldOutLeakageError under strict_evolve_only=True
        strict_payload = build_remote_bakeoff_payload(strict_evolve_only=True)
        tampered_eval = _mock_remote_eval(strict_payload)
        for row in tampered_eval["results"]:
            if row["scaffold_id"] == "round3_sim_full" and row["split"] == "held_out" and row.get("winning"):
                row["winning"]["cand_id"] = "FORGED_HELDOUT_ONLY_R3_RULE"
                break
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(HeldOutLeakageError):
                build_bakeoff_sim_and_receipt(
                    remote_eval=tampered_eval,
                    sim_ledger_out=Path(td) / "sim_r3_leak.json",
                    strict_evolve_only=True,
                )

    def test_execute_forwards_strict_evolve_only_and_registered_engine_sessions(self) -> None:
        for good in ("exp-crsi-sim-bakeoff-u1", "exp-eng-bench-u1", "exp-eng-prover-u3"):
            ok, err = validate_bakeoff_session_name(good)
            self.assertTrue(ok, f"Expected {good!r} allowed, got {err}")
        for bad in ("pp-swarm-bw", "pp-swarm-born", "exp-sys-irq", "exp-sys-other"):
            ok, _ = validate_bakeoff_session_name(bad)
            self.assertFalse(ok, f"Expected protected sibling {bad!r} rejected")

        captured: dict[str, object] = {}

        def fake_exec(**kwargs):
            captured.update(kwargs)
            return {"teardown_confirmed": True}

        with mock.patch.object(bakeoff_mod, "execute_live_colab_bakeoff", side_effect=fake_exec):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = bakeoff_main(
                    [
                        "--execute",
                        "--strict-evolve-only",
                        "--session",
                        "exp-eng-bench-u1",
                        "--treasury-cu",
                        "4900.0",
                    ]
                )
        self.assertEqual(rc, 0)
        self.assertIs(captured.get("strict_evolve_only"), True)
        self.assertEqual(captured.get("session_name"), "exp-eng-bench-u1")


if __name__ == "__main__":
    unittest.main()
