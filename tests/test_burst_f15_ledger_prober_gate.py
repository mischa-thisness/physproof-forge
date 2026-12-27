"""ForgeSIM ledger, the slean REPL prober, the clean-room gate and the kernel verdicts of two CIC_0 certificates."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from forge import werner_holevo_cic0, ym_cic0_cert
from forge.nanoda_fastpath import KernelRefusal, NanodaFastPathError
from forge.sim_ledger import HeldOutLeakageError, SimFirewallError, SimLedger, render_sim_for_optimizer
from forge.slean_repl_prober import SeedSpec, extract_first_decl_name, parse_axioms_of_decl, probe_seed_batch
from guards.blind_review import REQUIRED_WAVE2_AUDIT_MODES, evaluate_wave2_promotion_gate


class TestSimLedger(unittest.TestCase):
    def stage(self, ledger: SimLedger, **changes: object) -> str:
        fields = {
            "root_cause": "missing lemma",
            "action_summary": "add a hint",
            "predicted_targets": ["ev_one"],
            "touched_components": ["forge/prover_swarm.py"],
            "table4_category": "reused_directly",
            "provenance": {
                "policy_model": "Gemini Neon (High)",
                "lean_version": "4.37.0",
                "tier": "zero_axiom",
                "track_id": "t",
                "round": 1,
            },
        }
        return ledger.stage_attempt(**{**fields, **changes}).attempt_id

    def commit(self, ledger: SimLedger, attempt_id: str, passed: tuple[str, ...] = (), **changes: object) -> dict:
        fields = {"passed_targets": passed, "total": 2, "observation_summary": "ran"}
        return ledger.commit_attempt_outcome(attempt_id=attempt_id, **{**fields, **changes})

    def test_prune_that_passes_nothing_keeps_the_lock(self) -> None:
        ledger = SimLedger(evolve_ids=["ev_one"])
        ledger.check_overscaffolding_drift(mean_proof_loc_ratio=9.0, interlock_rejection_rate=0.0)
        self.commit(ledger, self.stage(ledger, attempt_mode="rule9_prune"))
        self.assertTrue(ledger.subtractive_lock["active"])
        self.commit(ledger, self.stage(ledger, attempt_mode="rule9_prune"), ("ev_one",))
        self.assertFalse(ledger.subtractive_lock["active"])

    def test_attempt_ids_stay_unique_after_a_reload(self) -> None:
        ledger = SimLedger(evolve_ids=["ev_one"])
        self.stage(ledger)
        self.commit(ledger, self.stage(ledger))
        with tempfile.TemporaryDirectory() as td:
            ledger.save(Path(td) / "sim.json")
            ledger = SimLedger.load(Path(td) / "sim.json")
        self.commit(ledger, self.stage(ledger))
        ids = [a["attempt_id"] for p in ledger.problems for a in p["attempts"]]
        self.assertEqual(ids, ["P1-A2", "P1-A3"])

    def test_infinite_cost_is_refused(self) -> None:
        ledger = SimLedger(evolve_ids=["ev_one"])
        attempt_id = self.stage(ledger)
        for bad in (float("inf"), float("nan"), -1.0):
            with self.assertRaises(SimFirewallError):
                self.commit(ledger, attempt_id, cu_consumed=bad)

    def test_held_out_names_in_free_text_are_found_by_hash_alone(self) -> None:
        for name in ("ho_secret", "Foo.bar-2'", "a/b.lean"):
            known = SimLedger(evolve_ids=["ev_one"], held_out_ids=[name])
            text = f"see ({name}), then retry"
            clean = known.to_dict()
            for field in ("root_cause", "action_summary"):
                with self.assertRaises(HeldOutLeakageError):
                    self.stage(known, **{field: text})
            self.assertEqual(known.to_dict(), clean)
            attempt_id = self.stage(known)
            for field in ("observation_summary", "extra_notes"):
                with self.assertRaises(HeldOutLeakageError):
                    self.commit(known, attempt_id, **{field: text})
            self.commit(known, attempt_id)
            document = known.to_dict()
            document["problems"][0]["root_cause"] = text  # as written by an older version
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "sim.json"
                path.write_text(json.dumps(document), encoding="utf-8")
                loaded = SimLedger.load(path)
            with self.assertRaises(HeldOutLeakageError):
                render_sim_for_optimizer(loaded)


REPL = r"""
import json, sys, time
env = 0
for line in sys.stdin:
    if not line.strip():
        continue
    cmd = json.loads(line)["cmd"]
    messages = []
    if "spin" in cmd:
        time.sleep(600)
    if "noisy" in cmd:
        sys.stderr.write("x" * 2_000_000)
        sys.stderr.flush()
    if cmd.startswith("#print axioms "):
        name = cmd.split()[-1]
        if name != "silent":
            data = f"'{name}' does not depend on any axioms"
            messages = [{"severity": "info", "data": data}] * (2 if name == "twice" else 1)
    else:
        env += 1
    print(json.dumps({"messages": messages, "env": env}), flush=True)
"""


class TestSleanReplProber(unittest.TestCase):
    def probe(self, *codes: str, **options: object) -> dict:
        seeds = [SeedSpec(f"s{i}", code) for i, code in enumerate(codes)]
        command = [sys.executable, "-u", "-c", REPL]
        return probe_seed_batch(imports=["Init"], seeds=seeds, use_lake=False, tier="zero_axiom", repl_cmd=command, **options)

    def test_a_seed_whose_axioms_are_not_known_is_refused(self) -> None:
        report = self.probe(
            "@[simp] theorem fine : True := trivial",
            "example : True := trivial",
            "theorem silent : True := trivial",
            "theorem twice : True := trivial",
        )
        self.assertEqual(report["accepted_seed_ids"], ["s0"])
        for verdict in report["verdicts"][1:]:
            self.assertIn("axioms not checked", verdict["errors"][0])

    def test_name_and_reply_are_read_strictly(self) -> None:
        self.assertEqual(extract_first_decl_name("@[simp, norm_cast]\nprivate theorem t : True := trivial"), "t")
        self.assertEqual(parse_axioms_of_decl("'A.t' depends on axioms: [propext,\n Quot.sound]", "t"), ["propext", "Quot.sound"])
        for text in ("", "'u' does not depend on any axioms", "'t' depends on axioms: []"):
            self.assertIsNone(parse_axioms_of_decl(text, "t"))

    def test_an_endless_seed_and_a_full_stderr_do_not_stop_the_batch(self) -> None:
        report = self.probe(
            "theorem spin : True := trivial",
            "theorem noisy : True := trivial",
            "theorem last : True := trivial",
            seed_timeout_s=5.0,
        )
        self.assertEqual(sorted(report["accepted_seed_ids"]), ["s1", "s2"])
        self.assertIn("no answer in 5 s", report["verdicts"][0]["errors"][0])


class TestCleanRoomGate(unittest.TestCase):
    def test_reproduction_must_be_of_the_promoted_claim(self) -> None:
        audits = [
            {
                "failure_mode": mode,
                "reviewer_id": f"reviewer-{mode}",
                "blind_to_claimant_narrative": True,
                "blind_to_peer_reviewers": True,
                "passed": True,
                "finding": "none",
            }
            for mode in REQUIRED_WAVE2_AUDIT_MODES
        ]
        repro = {
            "reproducer_id": "cleanroom",
            "from_spec_only": True,
            "spec_sha256": "a" * 64,
            "independent_sampler": "dynesty",
            "claimant_log_b10": 50.0,
            "reproduced_log_b10": 50.1,
            "mode_l2_distance": 0.0,
            "passed": True,
        }

        def gate(spec: str = "a" * 64, **changes: object) -> dict:
            return evaluate_wave2_promotion_gate(
                claimant_id="claimant",
                real_log_b10_trial_adjusted=50.0,
                mdl_prefers="BSM",
                prior_sign_flip=False,
                blind_audits=audits,
                clean_room_reproduction={**repro, **changes},
                candidate_spec_sha256=spec,
            )

        self.assertEqual(gate()["validation_errors"], [])
        for other in (
            gate(claimant_log_b10=0.1, reproduced_log_b10=0.1),
            gate(claimant_log_b10=float("nan")),
            gate(spec_sha256="x"),
            gate(spec=""),
        ):
            self.assertFalse(other["promotion_allowed"])


class TestCertificates(unittest.TestCase):
    def mutant_3(self, nanoda: Exception, noetheron: Exception) -> dict:
        with (
            mock.patch.object(werner_holevo_cic0, "_tamper_witness_pos_in_ndjson", return_value=""),
            mock.patch.object(werner_holevo_cic0, "verify_werner_holevo_certificate", side_effect=nanoda),
            mock.patch.object(werner_holevo_cic0, "verify_bdag_with_noetheron_wasm", side_effect=noetheron),
        ):
            return werner_holevo_cic0.run_werner_holevo_tamper_mutants(valid_ndjson="")[2]

    def test_a_missing_kernel_kills_no_mutant(self) -> None:
        refused = werner_holevo_cic0.NoetheronRefusal("refused")
        wrapped = NanodaFastPathError("refused, with a hint")
        wrapped.__cause__ = KernelRefusal("refused")
        for nanoda in (KernelRefusal("refused"), wrapped):
            self.assertTrue(self.mutant_3(nanoda, refused)["killed"])
        error = werner_holevo_cic0.WernerHolevoError
        for nanoda, noetheron in (
            (NanodaFastPathError("Node.js runtime not found"), refused),
            (error("elapsed 900 ms >= 500 ms"), refused),
            (KernelRefusal("refused"), error("Node.js runtime not found")),
        ):
            with self.assertRaisesRegex(error, "SURVIVED"):
                self.mutant_3(nanoda, noetheron)

    def test_results_without_wilson_loops_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for results in ({"su2_4d": {"renamed": []}}, {"hardware": {}}):
                with self.assertRaisesRegex(ValueError, "no su2_4d"):
                    ym_cic0_cert.build_from_wave2_results(results, Path(td))
            empty = Path(td) / "empty.json"
            empty.write_text("{}", encoding="utf-8")
            with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                ym_cic0_cert.main(["--results-json", str(empty), "--out-dir", td])


if __name__ == "__main__":
    unittest.main()
