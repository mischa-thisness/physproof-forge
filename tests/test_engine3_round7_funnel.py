"""Unit tests and positive/negative fail-closed guard controls for ENGINE-3 Round 7 funnel counter."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from campaigns import engine3_round7_funnel as mod

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sample_funnel_jsonl_bytes(*, include_machine_stop: bool = False) -> bytes:
    rows: list[dict] = [
        {
            "ts_utc": "2026-12-31T22:13:00Z",
            "lane": "GAME-1",
            "statement": "example_claim_one",
            "event": "drafted",
            "is_control": False,
            "detail": "draft PASSED",
        },
        {
            "ts_utc": "2026-12-31T22:26:00Z",
            "lane": "BATCH-1-CTRL",
            "statement": "faulty_control_a",
            "event": "control_caught",
            "is_control": True,
            "detail": "2/2 critics caught faulty control for real reason",
        },
        {
            "ts_utc": "2026-12-31T22:26:00Z",
            "lane": "BATCH-1-CTRL",
            "statement": "sound_control_a",
            "event": "control_sound_passed",
            "is_control": True,
            "detail": "2/2 critics passed sound control",
        },
        {
            "ts": "2026-12-31T22:29:00Z",
            "lane": "GAPS-B1",
            "statement": "example_claim_two",
            "event": "sent_back_by_critic",
            "is_control": False,
            "detail": "Q3 undefined domain and Q5 name mismatch: 2/2 critics flagged",
        },
        {
            "time": "2026-12-31T22:30:00Z",
            "lane": "GAPS-B1",
            "statement": "example_claim_three",
            "event": "critics_ok",
            "batch": "0a8cc7",
            "critics_counted": "2/2",
        },
        {
            "ts": "2026-12-31T22:31:00Z",
            "lane": "controls",
            "statement": "batch_0a8cc7_controls",
            "event": "control_judged",
            "critics_counted": "2/2",
            "cumulative": "4/4",
        },
        {
            "ts": "2026-12-31T22:35:00Z",
            "lane": "MAP-2b",
            "statement": "example_claim_four",
            "event": "pin changed",
            "detail": "Added missing parens around equivalence",
        },
        {
            "ts": "2026-12-31T22:40:00Z",
            "lane": "GAME-1",
            "statement": "example_claim_one",
            "event": "proved",
            "detail": "done PASSED",
        },
        {
            "ts": "2026-12-31T22:45:00Z",
            "lane": "ASSUME-7",
            "statement": "example_claim_five",
            "event": "sent_back_by_blind_reader",
            "details": "Blind reader caught hardcoded factor",
        },
        {
            "ts": "2026-12-31T22:46:00Z",
            "lane": "GAME-1",
            "statement": "example_claim_one",
            "event": "blind_audit_pass",
            "note": "5/5 modes PASS",
        },
        {
            "ts": "2026-12-31T22:47:00Z",
            "lane": "GAME-1",
            "statement": "example_claim_one",
            "event": "handed over",
            "detail": "Part 1 posted",
        },
        {
            "ts": "2026-12-31T22:48:00Z",
            "lane": "VOLUME-2",
            "statement": "example_claim_six",
            "event": "passed_statement",
            "detail": "Statement approved before proving",
        },
        {
            "ts": "2026-12-31T22:50:00Z",
            "lane": "ASSUME-2a",
            "statement": "example_claim_seven",
            "event": "passed_with_addition_requested",
            "note": "Passed with sharp addition",
        },
    ]
    if include_machine_stop:
        rows.insert(
            1,
            {
                "ts": "2026-12-31T22:15:00Z",
                "lane": "GAME-1",
                "statement": "machine_stopped_claim",
                "event": "stopped_by_machine",
                "is_control": False,
                "detail": "pre-draft probe rejected empty statement",
            },
        )
    return ("\n".join(json.dumps(r) for r in rows) + "\n").encode("utf-8")


def _valid_payload(*, include_machine_stop: bool = False) -> dict:
    return mod.build_funnel_payload_from_bytes(
        _sample_funnel_jsonl_bytes(include_machine_stop=include_machine_stop),
        validate=True,
    )


class TestEngine3ParserAndAggregation(unittest.TestCase):
    def test_spelling_variants_and_control_separation_end_to_end(self) -> None:
        raw = _sample_funnel_jsonl_bytes(include_machine_stop=False)
        payload = mod.build_funnel_payload_from_bytes(raw, validate=True)

        self.assertEqual(payload["source_log_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(payload["kernel_authority"], 0)
        self.assertEqual(payload["epistemic_label"], "computed_not_proved")
        self.assertTrue(payload["controls_counted_apart"])
        self.assertEqual(payload["unmapped_events"], 0)
        self.assertEqual(payload["unmapped_event_types"], [])

        # 13 rows total = 10 project + 3 control
        self.assertEqual(payload["totals"]["total_events"], 13)
        self.assertEqual(payload["totals"]["project_events"], 10)
        self.assertEqual(payload["totals"]["control_events"], 3)

        # Normalized variants
        canon = payload["project_counts_by_canonical_event"]
        self.assertEqual(canon["drafted"], 1)
        self.assertEqual(canon["stopped_by_machine"], 0)
        self.assertEqual(canon["sent_back_by_critic"], 1)
        self.assertEqual(canon["critic_ok"], 1)
        self.assertEqual(canon["pin_changed"], 1)
        self.assertEqual(canon["proved"], 1)
        self.assertEqual(canon["sent_back_by_blind_reader"], 1)
        self.assertEqual(canon["blind_audit_passed"], 1)
        self.assertEqual(canon["handed_over"], 1)
        self.assertEqual(canon["statement_approved"], 1)
        self.assertEqual(canon["passed"], 1)

        # Controls block kept strictly apart
        ctrl = payload["controls"]
        self.assertTrue(ctrl["counted_apart"])
        self.assertEqual(ctrl["total_control_events"], 3)
        self.assertEqual(ctrl["direct_faulty_controls_caught"], 1)
        self.assertEqual(ctrl["direct_sound_controls_passed"], 1)
        self.assertEqual(ctrl["direct_batch_judged_rows"], 1)
        self.assertEqual(ctrl["logged_cumulative_controls_passed"], 4)
        self.assertEqual(ctrl["logged_cumulative_controls_total"], 4)

        # Q1-Q7 critic question breakdown
        self.assertEqual(
            payload["critic_by_question"],
            {"Q1": 0, "Q2": 0, "Q3": 1, "Q4": 0, "Q5": 1, "Q6": 0, "Q7": 0, "untagged": 0},
        )
        self.assertEqual(payload["plain_examples"]["stopped_by_machine"]["status"], "none_logged")

    def test_untagged_critic_sendback_and_nonzero_machine_stop(self) -> None:
        raw_rows = [
            {"ts": "2026-12-31T22:00:00Z", "lane": "MAP-1a", "event": "drafted"},
            {"ts": "2026-12-31T22:01:00Z", "lane": "MAP-1a", "event": "stopped by the machine"},
            {
                "ts": "2026-12-31T22:02:00Z",
                "lane": "MAP-1a",
                "event": "sent_back_by_critic",
                "detail": "missing assumption with no question code",
            },
            {"ts": "2026-12-31T22:03:00Z", "lane": "MAP-1a", "event": "proved"},
            {"ts": "2026-12-31T22:04:00Z", "lane": "MAP-1a", "event": "passed"},
        ]
        raw = ("\n".join(json.dumps(r) for r in raw_rows) + "\n").encode("utf-8")
        payload = mod.build_funnel_payload_from_bytes(raw, validate=True)
        self.assertEqual(payload["refute_funnel"]["stopped_by_machine"], 1)
        self.assertEqual(payload["plain_examples"]["stopped_by_machine"]["status"], "observed")
        self.assertEqual(payload["critic_by_question"]["untagged"], 1)
        self.assertEqual(payload["critic_events_by_question"]["untagged"], 1)

    def test_cli_roundtrip_and_zero_source_path_storage(self) -> None:
        raw = _sample_funnel_jsonl_bytes()
        with tempfile.TemporaryDirectory(prefix="pp-engine3-cli-") as td:
            in_p = Path(td) / "funnel.jsonl"
            out_p = Path(td) / "out.json"
            in_p.write_bytes(raw)
            rc = mod.main(["--in", str(in_p), "--out", str(out_p)])
            self.assertEqual(rc, 0)
            written = json.loads(out_p.read_text(encoding="utf-8"))
            mod.validate_round7_funnel_payload(written)
            self.assertEqual(written["source_log_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertNotIn(str(in_p), json.dumps(written))

    def test_unrecognized_event_in_input_jsonl_fails_closed(self) -> None:
        bad_raw = (json.dumps({"ts": "2026-12-31T22:00:00Z", "lane": "GAME-1", "event": "bogus_event"}) + "\n").encode()
        with self.assertRaisesRegex(mod.Engine3FunnelGuardError, "Unmapped-events guard FAILED"):
            mod.build_funnel_payload_from_bytes(bad_raw, validate=True)


class TestEngine3FailClosedGuards(unittest.TestCase):
    # --- Guard 1: assert_zero_leak_funnel_output ---
    def test_zero_leak_positive_control(self) -> None:
        mod.assert_zero_leak_funnel_output(_valid_payload())

    def test_zero_leak_rejects_paths_emails_and_ips(self) -> None:
        for leak in (
            "see ~/private/log.jsonl",
            "temp file at /tmp/run123.txt",
            "contact ops@example.org",
            "server 203.0.113.42 responded",
            "windows C:\\Projects\\secret.txt",
            "linux /home/alice/secret.txt",
            "mac /Users/alice/secret.txt",
        ):
            bad = copy.deepcopy(_valid_payload())
            bad["accounting_notes"].append(leak)
            with self.assertRaisesRegex(mod.Engine3FunnelGuardError, "Zero-leak guard FAILED"):
                mod.assert_zero_leak_funnel_output(bad)

    def test_zero_leak_rejects_hostnames_and_account_slots(self) -> None:
        for leak in (
            "built on m-legion workstation",
            "synced from m-book",
            "pushed to m-zima",
            "ran on U2 compute pool",
            "using tertiary account budget",
            "secondary slot active",
            "primary account quota",
        ):
            bad = copy.deepcopy(_valid_payload())
            bad["accounting_notes"].append(leak)
            with self.assertRaisesRegex(mod.Engine3FunnelGuardError, "Zero-leak guard FAILED"):
                mod.assert_zero_leak_funnel_output(bad)

    def test_zero_leak_rejects_tokens_and_raw_thoughts(self) -> None:
        for leak in (
            "Authorization: Bearer tok_example_999",
            "key sk-abcdef123456",
            "token ghp_1234567890abcdef",
            "raw PLANNER_RESPONSE excerpt",
            "copied from transcript_full.jsonl",
            "<thought>internal scratch</thought>",
        ):
            bad = copy.deepcopy(_valid_payload())
            bad["accounting_notes"].append(leak)
            with self.assertRaisesRegex(mod.Engine3FunnelGuardError, "Zero-leak guard FAILED"):
                mod.assert_zero_leak_funnel_output(bad)

    def test_zero_leak_rejects_external_work_and_closed_lane_phrases(self) -> None:
        for leak in (
            "neutral flag sent on closed lane",
            "window_recomputation paused cleanly",
            "this lane needs claude to inspect",
            "possible mistake in preprint arXiv:2501.00001",
        ):
            bad = copy.deepcopy(_valid_payload())
            bad["accounting_notes"].append(leak)
            with self.assertRaisesRegex(mod.Engine3FunnelGuardError, "Zero-leak guard FAILED"):
                mod.assert_zero_leak_funnel_output(bad)

    # --- Guard 2: assert_controls_separated ---
    def test_controls_separated_positive_control(self) -> None:
        mod.assert_controls_separated(_valid_payload())

    def test_controls_separated_rejects_apart_flag_false(self) -> None:
        bad = copy.deepcopy(_valid_payload())
        bad["controls_counted_apart"] = False
        with self.assertRaisesRegex(mod.Engine3FunnelGuardError, "controls_counted_apart"):
            mod.assert_controls_separated(bad)

    def test_controls_separated_rejects_total_partition_mismatch(self) -> None:
        bad = copy.deepcopy(_valid_payload())
        bad["totals"]["total_events"] += 1
        with self.assertRaisesRegex(mod.Engine3FunnelGuardError, "total_events"):
            mod.assert_controls_separated(bad)

    def test_controls_separated_rejects_control_event_in_project_counts(self) -> None:
        bad = copy.deepcopy(_valid_payload())
        bad["project_counts_by_canonical_event"]["control_caught"] = 1
        bad["project_counts_by_raw_event"]["control_caught"] = 1
        bad["totals"]["project_events"] += 1
        bad["totals"]["total_events"] += 1
        with self.assertRaisesRegex(mod.Engine3FunnelGuardError, "polluted project counts"):
            mod.assert_controls_separated(bad)

    # --- Guard 3: assert_no_unmapped_events ---
    def test_no_unmapped_events_positive_control(self) -> None:
        mod.assert_no_unmapped_events(_valid_payload())

    def test_no_unmapped_events_rejects_nonzero_count(self) -> None:
        bad = copy.deepcopy(_valid_payload())
        bad["unmapped_events"] = 1
        with self.assertRaisesRegex(mod.Engine3FunnelGuardError, "expected unmapped_events == 0"):
            mod.assert_no_unmapped_events(bad)

    def test_no_unmapped_events_rejects_unrecognized_raw_key(self) -> None:
        bad = copy.deepcopy(_valid_payload())
        bad["project_counts_by_raw_event"]["mystery_unknown_event"] = 1
        with self.assertRaisesRegex(mod.Engine3FunnelGuardError, "absent from RAW_EVENT_TO_CANONICAL"):
            mod.assert_no_unmapped_events(bad)

    # --- Guard 4: assert_plain_examples_valid ---
    def test_plain_examples_positive_control(self) -> None:
        mod.assert_plain_examples_valid(_valid_payload())

    def test_plain_examples_rejects_extra_or_missing_category(self) -> None:
        bad = copy.deepcopy(_valid_payload())
        bad["plain_examples"]["extra_stage"] = copy.deepcopy(bad["plain_examples"]["drafted"])
        with self.assertRaisesRegex(mod.Engine3FunnelGuardError, "required REFUTE category keys mismatch"):
            mod.assert_plain_examples_valid(bad)

    def test_plain_examples_rejects_fabricated_zero_count_example(self) -> None:
        bad = copy.deepcopy(_valid_payload(include_machine_stop=False))
        bad["plain_examples"]["stopped_by_machine"]["status"] = "observed"
        bad["plain_examples"]["stopped_by_machine"]["plain_text"] = (
            "A fabricated machine stop blocked a draft statement before review."
        )
        with self.assertRaisesRegex(mod.Engine3FunnelGuardError, "zero-count category"):
            mod.assert_plain_examples_valid(bad)

    def test_plain_examples_rejects_lean_identifiers_lane_codes_paths_or_outsiders(self) -> None:
        for polluted in (
            "A draft in MAP-9 failed before proving.",
            "The theorem sorry_lemma failed to compile.",
            "Check PhysProof/Foundations/Test.lean for details.",
            "A paper by an outside author was checked.",
        ):
            bad = copy.deepcopy(_valid_payload())
            bad["plain_examples"]["drafted"]["plain_text"] = polluted
            with self.assertRaisesRegex(mod.Engine3FunnelGuardError, "forbidden Lean identifier"):
                mod.assert_plain_examples_valid(bad)

    # --- Guard 5: assert_epistemic_metadata ---
    def test_epistemic_metadata_positive_control(self) -> None:
        mod.assert_epistemic_metadata(_valid_payload())

    def test_epistemic_metadata_rejects_nonzero_kernel_authority(self) -> None:
        bad = copy.deepcopy(_valid_payload())
        bad["kernel_authority"] = 1
        with self.assertRaisesRegex(mod.Engine3FunnelGuardError, "kernel_authority"):
            mod.assert_epistemic_metadata(bad)

    def test_epistemic_metadata_rejects_wrong_epistemic_label(self) -> None:
        bad = copy.deepcopy(_valid_payload())
        bad["epistemic_label"] = "kernel_proved"
        with self.assertRaisesRegex(mod.Engine3FunnelGuardError, "epistemic_label"):
            mod.assert_epistemic_metadata(bad)

    def test_epistemic_metadata_rejects_bad_sha256(self) -> None:
        bad = copy.deepcopy(_valid_payload())
        bad["source_log_sha256"] = "not-a-valid-sha256"
        with self.assertRaisesRegex(mod.Engine3FunnelGuardError, "source_log_sha256"):
            mod.assert_epistemic_metadata(bad)

    def test_epistemic_metadata_rejects_source_path_key(self) -> None:
        bad = copy.deepcopy(_valid_payload())
        bad["source_log_path"] = "funnel.jsonl"
        with self.assertRaisesRegex(mod.Engine3FunnelGuardError, "forbidden path key"):
            mod.assert_epistemic_metadata(bad)


class TestEngine3CommittedSnapshot(unittest.TestCase):
    def test_committed_round7_funnel_snapshot_passes_all_guards(self) -> None:
        snap_path = REPO_ROOT / "docs" / "research" / "2026-12-31_engine3_round7_funnel.json"
        if not snap_path.is_file():
            self.skipTest("Committed ENGINE-3 funnel JSON not present in isolated mutation stage")
        doc = json.loads(snap_path.read_text(encoding="utf-8"))
        mod.validate_round7_funnel_payload(doc)
        self.assertEqual(doc["schema"], mod.SCHEMA_ENGINE3_ROUND7_FUNNEL)
        self.assertEqual(doc["totals"]["total_events"], doc["totals"]["project_events"] + doc["totals"]["control_events"])
        self.assertGreater(doc["totals"]["project_events"], 0)
        self.assertGreater(doc["totals"]["control_events"], 0)


if __name__ == "__main__":
    unittest.main()
