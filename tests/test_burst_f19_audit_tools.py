"""Helium audit, dossier merger, charm-loop receipt and verdict card must not report what they did not see."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import helium_static_audit as hsa  # noqa: E402
import merge_dossier_delta as mdd  # noqa: E402
from wave2 import emit_theory_cert as etc  # noqa: E402
from wave2.charm_loop_fp64_audit import (  # noqa: E402
    VERIFIED_U1_C4_NEFF,
    build_charm_loop_class_c_receipt,
    validate_c4_neff_constraint,
)

CLEAN = {"defect_detected": False, "severity": "none", "defect_class": "clean",
         "target_decl": "", "first_unjustified_step": "", "evidence": ""}
DEFECT = {**CLEAN, "defect_detected": True, "severity": "tier0_critical", "defect_class": "scalar_fiat"}


def _item(i: int, band: str = "B1") -> dict:
    return {
        "item_id": f"cone_{i:03d}", "module": f"PhysProof.M{i}", "modules": [f"PhysProof.M{i}"],
        "band": band, "primary_pillar": "qft", "risk_priority": 100 - i,
        "code_with_proofs": f"-- === MODULE: PhysProof.M{i} ===\ntheorem t{i} (h : 1 = 1 := by rfl) : 1 = 1 := by\n  rfl",
        "code_signatures_only": f"theorem t{i} (h : 1 = 1 := by rfl) : 1 = 1\ndef a : Nat := 1",
    }


class _FakeAgy:
    """Stands in for the model CLI: counts the calls and answers by mode."""

    def __init__(self, *, turns: int = 1, reproducer: dict = CLEAN, one_conversation: bool = False) -> None:
        self.calls = 0
        self.turns = turns
        self.reproducer = reproducer
        self.one_conversation = one_conversation

    async def __call__(self, *, prompt: str, model: str, effort: str, **_: object) -> dict:
        self.calls += 1
        if "(`pass1_solo`)" in prompt:
            result = CLEAN
        else:
            result = self.reproducer if "(`reproducer_seat`)" in prompt else DEFECT
        return {"result": result, "model": model, "effort": effort, "num_turns": self.turns,
                "conversation_id": "c0" if self.one_conversation else f"c{self.calls}"}


class TestBlindGateMeasures(unittest.TestCase):
    def _batch(self, items: list[dict], fake: _FakeAgy, cache: str) -> dict:
        with mock.patch.object(hsa, "run_agy_single_turn", fake):
            return asyncio.run(hsa.run_batch_audit(items, cache_root=Path(cache), sha="x", run_pass1=False))

    def test_single_turn_passes_and_nine_turns_or_shared_conversation_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            good = self._batch([_item(1)], _FakeAgy(), td + "/a")
            self.assertEqual(good["blind_gate_errors"], {})
            nine = self._batch([_item(1)], _FakeAgy(turns=9), td + "/b")
            self.assertIn("cone_001", nine["blind_gate_errors"])
            # The same answers read back from the checkpoints are measured again.
            again = self._batch([_item(1)], _FakeAgy(), td + "/b")
            self.assertIn("cone_001", again["blind_gate_errors"])
            shared = self._batch([_item(1)], _FakeAgy(one_conversation=True), td + "/c")
            self.assertIn("conversation_id", " ".join(shared["blind_gate_errors"]["cone_001"]))

    def test_packet_with_comments_or_proof_is_refused_before_any_call(self) -> None:
        for key, extra in (
            ("code_with_proofs", "\n-- the author says this is fine"),
            ("code_signatures_only", "\n/-- the author says this is fine -/"),
            ("code_signatures_only", "\ntheorem u : 1 = 1 := by\n  rfl"),
        ):
            item = _item(1)
            item[key] += extra
            fake = _FakeAgy()
            with tempfile.TemporaryDirectory() as td, self.assertRaises(ValueError):
                self._batch([item], fake, td)
            self.assertEqual(fake.calls, 0)

    def test_repository_benchmarks_are_accepted(self) -> None:
        for name in ("vacuity_m0_36.json", "vacuity_m0_holdout_12.json"):
            for it in json.loads((REPO_ROOT / "benchmarks" / name).read_text(encoding="utf-8"))["items"]:
                self.assertFalse(hsa._has_lean_comment(it["code_with_proofs"]), it["item_id"])
                self.assertFalse(hsa._has_lean_comment(it["code_signatures_only"]), it["item_id"])
                self.assertFalse(hsa._has_theorem_proof(it["code_signatures_only"]), it["item_id"])


class TestSweepCounts(unittest.TestCase):
    def _sweep(self, fake: _FakeAgy, td: str, n: int, **kw: object) -> dict:
        with mock.patch.object(hsa, "run_agy_single_turn", fake):
            return asyncio.run(
                hsa.run_corpus_cone_sweep([_item(i) for i in range(1, n + 1)], cache_root=Path(td), sha="x", **kw)
            )

    def test_refuted_findings_are_not_confirmed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake = _FakeAgy(reproducer=CLEAN)
            sweep = self._sweep(fake, td, 3, pass2_count=3)
        self.assertEqual(len(sweep["reproducer_run_ids"]), 3)
        self.assertEqual(sweep["reproducer_confirmed_ids"], [])
        self.assertEqual(sweep["total_llm_runs"], fake.calls)

    def test_escalated_reproducer_runs_are_counted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake = _FakeAgy(reproducer=DEFECT)
            sweep = self._sweep(fake, td, 10, pass2_count=2, spotcheck_fraction=0.25)
        self.assertTrue(sweep["dissent_triggered"])
        self.assertEqual(len(sweep["escalated_cone_ids"]), 6)
        self.assertEqual(len(sweep["reproducer_confirmed_ids"]), 10)
        self.assertEqual(sweep["total_llm_runs"], fake.calls)
        digest = hsa.format_g5_triage_digest(sweep, [_item(i) for i in range(1, 11)])
        self.assertIn("`10` runs, `10` confirmed", digest)


class TestSourcesOfTheSweep(unittest.TestCase):
    def test_unreadable_module_stops_the_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            slicer, repo = Path(td) / "s", Path(td) / "r"
            (slicer / "c1").mkdir(parents=True)
            repo.mkdir()
            (slicer / "c1" / "context_packet.md").write_text("# packet\n", encoding="utf-8")
            (slicer / "cones_index.json").write_text(
                json.dumps([{"cone_id": "c1", "modules": ["PhysProof.Gone"]}]), encoding="utf-8")
            for rev in (None, "no-such-revision"):
                with self.assertRaisesRegex(RuntimeError, "PhysProof.Gone"):
                    hsa.build_cone_item_packets(slicer_dir=slicer, physproof_dir=repo, git_rev=rev)

    def test_ledger_controls_are_not_claims(self) -> None:
        entry = 'headline_scope PhysProof.foo\n  (source := "s")\n  (grade := {})\n  (axioms := [])\n\n'
        with tempfile.TemporaryDirectory() as td:
            ledger = Path(td) / "PhysProof" / "Validation" / "HeadlineScopeLedger.lean"
            ledger.parent.mkdir(parents=True)
            ledger.write_text(
                entry.format("toy_model") + "/--\nerror: headline_scope failed: 'PhysProof.foo' is graded whole\n-/\n"
                "#guard_msgs (whitespace := lax) in\n" + entry.format("whole"),
                encoding="utf-8",
            )
            claims = hsa._load_headline_claims(Path(td), None)
        self.assertEqual(list(claims), ["PhysProof.foo"])
        self.assertEqual(len(claims["PhysProof.foo"]), 1)
        self.assertIn("toy_model", claims["PhysProof.foo"][0])

    def test_label_is_the_commit_that_is_read(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            git = ["git", "-C", td, "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
            subprocess.run([*git, "init", "-q"], check=True)
            (Path(td) / "a").write_text("1", encoding="utf-8")
            subprocess.run([*git, "add", "a"], check=True)
            subprocess.run([*git, "commit", "-q", "-m", "a"], check=True)
            head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
            self.assertEqual(hsa._commit_label(Path(td), "HEAD"), head[:8])
            (Path(td) / "a").write_text("2", encoding="utf-8")
            self.assertEqual(hsa._commit_label(Path(td), None), head[:8] + "-dirty")


class _FakeVd:
    """The few helpers of physproof-live/scripts/verify_dossiers.py that the merger calls."""

    import re as _re
    STD_TACTIC_OR_KW_ALLOWLIST: frozenset = frozenset()
    STD_EXTERNAL_PREFIXES = ("Mathlib.",)
    PROSE_BACKTICK_RE = _re.compile(r"`([^`]+)`")

    @staticmethod
    def _extract_tokens(text: str) -> set[str]:
        return set(text.lower().split())

    @staticmethod
    def _decl_exists(name: str, all_decls: set[str], m_decls: set[str]) -> bool:
        return name in all_decls or name in m_decls

    @staticmethod
    def _decl_exists_in_mod(name: str, mod: str, m_decls: set[str]) -> bool:
        return name in m_decls


class _FakeMv2:
    padding = 0

    @classmethod
    def wire_compact_dossier(cls, doc: dict) -> dict:
        return {**doc, "padding": "x" * cls.padding}


def _merge(delta: dict, *, tier: str = "E1") -> dict:
    lock = {
        "k:origin": {"status": "verified", "resolved": {"title": "origin", "year": 1973}},
        "k:direct": {"status": "verified", "resolved": {"title": "direct", "year": 2014}},
        "k:own": {"status": "manual_primary_source", "resolved": {"title": "own"}},
    }
    skel = {
        "module": "PhysProof.Foo", "coverage_tier": "standard", "decl_count": 1, "default_tactics": ["simp"],
        "default_bib_key": "PhysProof2026", "default_headline_decl": None, "fingerprints": {},
        "epistemic_audit": {"headline_scope_grade": "clauses", "permanent_sorry_protected": False,
                            "adversarial_guards": []},
        "provenance": {"upstream_code": None}, "locked_empirical_tier": tier, "e3_kernel_witnesses": [],
        "corpus_validation_links": [], "bridge_locked_b3": False, "bridge_locked_b0": True,
        "bridge": {"tier": "B0", "status": "none", "target_layer": "none", "target_symbol": None,
                   "rationale": None, "lean_sketch": None},
        "default_unification_pci": {"physics_weight": 1.0, "computation_weight": 0.0, "information_weight": 0.0,
                                    "unification_role": "domain_theorem", "primary_pillar": "qft"},
        "license_signal": "x", "explorer_hooks": {"wasm_proof_keys": []},
    }
    return mdd.merge_one_module(
        skel, delta, vd=_FakeVd, mv2=_FakeMv2, all_decls={"PhysProof.foo"},
        decls_by_mod={"PhysProof.Foo": {"PhysProof.foo"}}, companion_decls=set(), mod_metrics={"PhysProof.Foo": {}},
        lock_entries=lock,
        bib_to_canon={"Origin1973": "k:origin", "Direct2014": "k:direct", "PhysProof2026": "k:own"},
        glossary_ids=set(), omnibus_dois=set(),
    )


class TestDossierMerger(unittest.TestCase):
    LIT = {
        "bib_keys": ["Origin1973", "Direct2014", "PhysProof2026"],
        "lineage": {
            "origin": {"bib_key": "Origin1973", "ref": "Sec. 1", "role": "Origin of the bound"},
            "direct_formalized_source": {"bib_key": "Direct2014", "ref": "J. 16, 1", "role": "Source of the proof"},
        },
        "ecosystem_parity": {"novelty_class": "independent_reformalization"},
    }

    def test_missing_findings_are_refused_or_named_as_missing(self) -> None:
        with self.assertRaisesRegex(mdd.IncompleteDeltaError, "novelty_class"):
            _merge({})
        first = {**self.LIT, "ecosystem_parity": {"novelty_class": "first_known_formalization"}}
        with self.assertRaisesRegex(mdd.IncompleteDeltaError, "survey"):
            _merge({"literature": first})
        with self.assertRaisesRegex(mdd.IncompleteDeltaError, "measured_value, agreement_sigma"):
            _merge({"literature": self.LIT,
                    "empirical": {"benchmarks": [{"bib_key": "Direct2014", "experiment": "E"}]}})
        doc = _merge({"literature": self.LIT, "empirical": {"benchmarks": [
            {"bib_key": "Direct2014", "experiment": "E", "measured_value": "1.0", "agreement_sigma": "0.4 sigma"}]}})
        bench = doc["empirical"]["benchmarks"][0]
        self.assertEqual(bench["year"], 2014)  # from the citation lock
        self.assertEqual(set(bench["error_budget"].values()), {"not_stated"})
        self.assertEqual(doc["literature"]["ecosystem_parity"]["physlib_physlean"], "Not surveyed.")

    def test_direct_source_keeps_its_paper_over_the_byte_cap(self) -> None:
        with mock.patch.object(_FakeMv2, "padding", 5000):
            lit = _merge({"literature": self.LIT}, tier="E0")["literature"]
        self.assertEqual(lit["lineage"]["direct_formalized_source"]["bib_key"], "Direct2014")
        self.assertTrue({"Origin1973", "Direct2014"} <= set(lit["bib_keys"]))

    def test_module_without_counterfactuals_or_headline_does_not_crash(self) -> None:
        doc = _merge({"literature": self.LIT}, tier="E0")
        self.assertEqual(doc["counterfactuals"][0]["formal_binder"], "foo")


class TestCharmLoop(unittest.TestCase):
    def test_missing_or_nan_values_fail(self) -> None:
        self.assertTrue(validate_c4_neff_constraint(VERIFIED_U1_C4_NEFF)[0])
        for key in ("class_vs_jax_max_rel_err", "delta_rd_at_0p30_mpc"):
            missing = {k: v for k, v in VERIFIED_U1_C4_NEFF.items() if k != key}
            for bad in (missing, {**missing, key: float("nan")}):
                self.assertFalse(validate_c4_neff_constraint(bad)[0], (key, bad.get(key)))

    def test_receipt_gives_no_hash_for_a_file_it_did_not_read(self) -> None:
        self.assertEqual(build_charm_loop_class_c_receipt()["lean_class_a_certificate"]["source_sha256"], "")


class TestTheoryCert(unittest.TestCase):
    def _card(self, pple: dict) -> str:
        occam = {"nautilus_1x": {"log_b10": -1.0, "d_g_anesthetic": 1.0}, "two_sampler_drift_nats": 0.1,
                 "two_sampler_gate_pass": True, "profile_dchi2": 1.0, "clean_room_mdl": {"mdl_prefers": "SM_NULL"},
                 "prior_decade_sweep": {"prior_0_1x_log_b10": -1.0, "prior_10_0x_log_b10": -1.0,
                                        "sign_flip_detected": False}}
        return etc.render_human_verdict_card(
            theory_id="T", grammar_summary={"operator_class_count": 1, "elapsed_ms": 1.0},
            null_occam=occam, real_occam=occam,
            smelli_audit={"max_abs_dchi2_drift": 0.1, "modes_audited": 1, "elapsed_s": 1.0, "gate_k2_pass": True},
            planted_controls={"passed": 4, "total": 4},
            nanoda_report={"nanoda_verify_ms": 1.0, "ndjson_raw_mib": 1.0, "node_rss_mb": 1.0, "axioms": [],
                           "gate_g1_wasm_pass": True},
            pple_edge_report=pple, trial_info={"cumulative_trials": 1, "look_elsewhere_penalty_nats": 0.0},
            receipt_trust_tier="tier",
        )

    def test_pple_result_counts_for_row_and_verdict(self) -> None:
        self.assertIn("GATE G1-MVW2 CLEARED", self._card({"validate_pple_rc": 0, "bytes": 1}))
        missing = etc.verify_pple_with_edge_wasm(b"", Path("/nonexistent/edge.wasm"))
        for pple in (missing, {"validate_pple_rc": 7, "bytes": 1}):
            card = self._card(pple)
            self.assertNotIn("CLEARED", card)
            row = next(ln for ln in card.splitlines() if ln.startswith("| **7."))
            self.assertTrue(row.endswith("| `FAIL` |"), row)

    def _kernel_gate(self, **report: object) -> bool:
        def fake_run(cmd: list, **_: object) -> subprocess.CompletedProcess:
            if len(cmd) > 1 and cmd[1] == "-e":
                out = json.dumps({"verify_ms": 1.0, "raw_bytes": 1, "raw_mib": 0.1, "rss_mb": 50.0,
                                  "report": {"ok": True, "axioms": [], **report}})
                return subprocess.CompletedProcess(cmd, 0, out, "")
            return subprocess.CompletedProcess(cmd, 0, b"", b"")

        with tempfile.TemporaryDirectory() as td:
            wasm = Path(td) / "kernel.wasm"
            wasm.write_bytes(b"")
            with mock.patch.object(etc, "_find_lean_toolchain_bin", return_value=Path(td)), \
                    mock.patch.object(etc.subprocess, "run", fake_run):
                return etc.verify_cert_with_local_lean_and_nanoda_wasm(
                    physproof_repo=Path(td), theory_id="T", kernel_wasm_path=wasm)["gate_g1_wasm_pass"]

    def test_kernel_gate_needs_a_proof_of_the_target(self) -> None:
        self.assertTrue(self._kernel_gate(target_found=True, target_is_proof=True))
        self.assertFalse(self._kernel_gate(target_found=True, target_is_proof=False))
        self.assertFalse(self._kernel_gate(target_found=False, target_is_proof=False))
        self.assertFalse(self._kernel_gate())


if __name__ == "__main__":
    unittest.main()
