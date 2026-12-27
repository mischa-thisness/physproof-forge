"""Unit tests for campaigns/quest_publisher.py (append-only #lab/quest & room=lab)."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from typing import Any

from campaigns.quest_publisher import (
    AppendOnlyViolationError,
    QuestPublisherError,
    SCHEMA_LAB_QUEST,
    build_room_lab_batches,
    emit_lab_room_events,
    main as quest_pub_main,
    merge_lab_quest_append_only,
    publish_r2_lab_json,
    validate_lab_quest_document,
    verify_append_only_transition,
)


def _sample_quest_doc() -> dict[str, Any]:
    return {
        "schema": SCHEMA_LAB_QUEST,
        "version": "1.0.0",
        "append_only": True,
        "updated_at_utc": "2026-12-14T03:00:00Z",
        "charter_id": "CNL-20261214-15F6",
        "cu_budget": {
            "spent_cu": 0.095,
            "cap_cu": 40.0,
            "daily_cap_cu": 25.0,
            "per_run_cap_cu": 15.0,
            "reserve_floor_cu": 3500.0,
            "reserve_current_cu": 5018.84,
            "active_skus": [
                {"sku": "cpu-highram", "cu_per_hr": 0.26, "status": "idle", "role": "W0 plumbing"}
            ],
        },
        "waves": [
            {
                "id": "W0",
                "name": "Plumbing & Quarantine",
                "status": "active",
                "cu_budget": 0.5,
                "cu_spent": 0.095,
                "gate": "GW0",
                "items": [],
            }
        ],
        "solved": [
            {
                "id": "solved-hensen-2015-e4",
                "seq": 1,
                "timestamp_utc": "2026-12-08T12:00:00Z",
                "wave": "W0",
                "title": "Hensen 2015 Bell E4 Discharge",
                "plain_english": "Machine-checked anytime-valid Ville e-process for Hensen 2015.",
                "equation": "W_N >= 25.6",
                "module": "PhysProof.Validation.RawData.BellBridge",
                "decl": "hensen2015_e4_certificate",
                "axioms": ["propext"],
                "commit_sha": "c750a328b7ece7bacb123fe3f58daa8aff041bb8",
                "etier": 4,
                "causal_status": "RetrospectiveCanonical",
                "kernel_scope": "Init-only DyadicLBInt Ville fold",
                "off_kernel_scope": "None (100% raw count reduction)",
                "proof_key": "hensen2015_e4",
                "proof_url": "/proof-hensen2015_e4.ndjson.gz",
                "gz_bytes": 420131,
                "verify_ms": 132.6,
            }
        ],
        "blockers": [
            {
                "id": "blocker-g2-nist-0111",
                "seq": 1,
                "timestamp_utc": "2026-12-14T01:00:00Z",
                "wave": "W0",
                "gate": "G2",
                "title": "NIST 01_11 Run 4 Rate-Training Trap",
                "severity": "critical",
                "what_broke": "01_11 flagged rate training only with RNG bias.",
                "how_broken_through": "Quarantined 01_11 as calibration prefix for PRL Table S-I holdouts.",
                "metric_before": "Training-set leakage risk",
                "metric_after": "Strict cross-run K=1 Ville predictability",
                "artifact_ref": "CNL-20261214-15F6",
            }
        ],
        "discoveries": [
            {
                "id": "disc-b1-rb-cs-split",
                "seq": 1,
                "timestamp_utc": "2026-12-14T01:30:00Z",
                "wave": "W1",
                "bridge_or_campaign": "B1",
                "title": "Rb-87 vs Cs-133 Fine-Structure Constant Recoil Split",
                "headline_stat": "5.49 sigma direct recoil tension",
                "sigma_pull": "5.49 sigma",
                "e_value_or_bf": "N/A",
                "plain_english": "Electron g-2 sits between Rb and Cs recoil measurements.",
                "etier": 5,
                "causal_status": "RetrospectiveCanonical",
                "kernel_scope": "Dual-branch 5-loop QED polynomial inversion",
                "off_kernel_scope": "Published recoil & Penning trap inputs",
                "primary_refs": ["10.1103/PhysRevLett.130.071801"],
                "status": "scoped_wave1",
            }
        ],
        "entries": [
            {
                "seq": 1,
                "id": "entry-w0-launch",
                "timestamp_utc": "2026-12-14T02:50:00Z",
                "wave": "W0",
                "actor": "forge-colab-gpu",
                "kind": "gate",
                "title": "Wave 0 Plumbing Initialized",
                "summary": "Lane-B circuit-breakers, G0-SPDX firewall, and append-only publisher live.",
                "cu_delta": 0.0,
                "commit_sha": "29ca48f",
            }
        ],
    }


class _DummyResp:
    def __init__(self, body: dict[str, Any]) -> None:
        self._buf = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._buf

    def __enter__(self) -> "_DummyResp":
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


class TestQuestPublisher(unittest.TestCase):
    def test_valid_quest_doc_and_append_only_merge(self) -> None:
        base = _sample_quest_doc()
        ok, errs = validate_lab_quest_document(base)
        self.assertTrue(ok, errs)

        merged = merge_lab_quest_append_only(
            base,
            cu_budget_patch={"spent_cu": 0.15},
            new_entries=[
                {
                    "id": "entry-w0-launch",  # duplicate -> idempotently ignored
                    "wave": "W0",
                    "actor": "forge-colab-gpu",
                    "kind": "info",
                    "title": "Should Not Overwrite",
                    "summary": "Ignored duplicate",
                    "cu_delta": 99.0,
                    "commit_sha": "0000000",
                },
                {
                    "id": "entry-w0-gw0-ready",
                    "wave": "W0",
                    "actor": "forge-colab-gpu",
                    "kind": "gate",
                    "title": "Wave 0 Forge Suite Passing",
                    "summary": "All circuit-breakers and G0-SPDX guards verified.",
                    "cu_delta": 0.0,
                    "commit_sha": "29ca48f",
                },
            ],
        )
        self.assertEqual(len(merged["entries"]), 2)
        self.assertEqual(merged["entries"][0]["title"], "Wave 0 Plumbing Initialized")
        self.assertEqual(merged["entries"][1]["seq"], 2)
        self.assertEqual(merged["cu_budget"]["spent_cu"], 0.15)

    def test_truncation_or_reordering_rejected_fail_closed(self) -> None:
        base = _sample_quest_doc()
        shrunk = json.loads(json.dumps(base))
        shrunk["entries"] = []
        ok, errs = verify_append_only_transition(base, shrunk)
        self.assertFalse(ok)
        self.assertTrue(any("shrunk from 1 to 0" in e for e in errs), errs)

        mutated = json.loads(json.dumps(base))
        mutated["solved"][0]["id"] = "tampered-id"
        ok2, errs2 = verify_append_only_transition(base, mutated)
        self.assertFalse(ok2)
        self.assertTrue(any("append_only_violation" in e for e in errs2), errs2)

        with self.assertRaises(AppendOnlyViolationError):
            publish_r2_lab_json(
                target_file="head/lab-quest.json",
                doc=shrunk,
                token="secret-should-never-leak",
                previous_doc=base,
                dry_run=True,
            )

    def test_room_lab_batch_splitting_headers_and_token_redaction(self) -> None:
        events = [
            {"kind": "colab", "module": "PhysProof.Validation.RawData.MicroKernel", "text": f"event #{i}"}
            for i in range(195)
        ]
        batches = build_room_lab_batches(
            session_id="exp-w0-test-01",
            events=events,
            max_rows=90,
        )
        self.assertEqual(len(batches), 3)
        self.assertEqual(sum(len(b["events"]) for b in batches), 195)

        captured: list[tuple[str, dict[str, str], dict[str, Any]]] = []

        def fake_urlopen(req: Any, timeout: int = 15) -> _DummyResp:
            captured.append(
                (req.full_url, dict(req.header_items()), json.loads(req.data.decode("utf-8")))
            )
            return _DummyResp({"ok": True, "ingested": 1})

        res = emit_lab_room_events(
            token="super-secret-token-xyz",
            session_id="exp-w0-test-01",
            events=[{"kind": "gate", "module": "PhysProof.Validation.RootGates", "text": "GW0 check"}],
            op_mode="query",
            urlopen_fn=fake_urlopen,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(len(captured), 1)
        url, hdrs, body = captured[0]
        self.assertIn("room=lab", url)
        self.assertEqual(hdrs["X-physproof-op"], "ingest")
        # The room knows no kind "gate", so the category travels in the text.
        self.assertEqual(body["events"][0]["kind"], "status")
        self.assertEqual(body["events"][0]["text"], "[gate] GW0 check")

        # Also supports header op_mode="header" (X-PhysProof-Op: ingest&room=lab)
        res_hdr = emit_lab_room_events(
            token="super-secret-token-xyz",
            session_id="exp-w0-test-01",
            events=[{"kind": "info", "module": "PhysProof.Validation.RootGates", "text": "header mode"}],
            op_mode="header",
            urlopen_fn=fake_urlopen,
        )
        self.assertTrue(res_hdr["ok"])
        self.assertEqual(captured[1][1]["X-physproof-op"], "ingest&room=lab")

        # Secret token MUST be redacted if HTTP error occurs
        def failing_urlopen(_req: Any, timeout: int = 15) -> Any:
            raise urllib.error.HTTPError(
                "https://physproof.thisness.us/?room=lab",
                401,
                "Unauthorized",
                hdrs={},  # type: ignore[arg-type]
                fp=io.BytesIO(b"Rejected Bearer super-secret-token-xyz"),
            )

        with self.assertRaises(QuestPublisherError) as ctx:
            emit_lab_room_events(
                token="super-secret-token-xyz",
                session_id="exp-w0-test-01",
                events=[{"kind": "info", "module": "PhysProof", "text": "test"}],
                urlopen_fn=failing_urlopen,
            )
        self.assertNotIn("super-secret-token-xyz", str(ctx.exception))
        self.assertIn("[REDACTED]", str(ctx.exception))

    def test_put_r2_lab_quest_and_pii_rejection(self) -> None:
        base = _sample_quest_doc()
        captured: list[tuple[str, dict[str, str], bytes]] = []

        def fake_urlopen(req: Any, timeout: int = 20) -> _DummyResp:
            captured.append((req.get_method(), dict(req.header_items()), req.data))
            return _DummyResp({"ok": True, "file": "head/lab-quest.json"})

        res = publish_r2_lab_json(
            target_file="head/lab-quest.json",
            doc=base,
            token="tok-1234567890",
            physproof_sha="c750a328b7ece7bacb123fe3f58daa8aff041bb8",
            urlopen_fn=fake_urlopen,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(captured[0][0], "PUT")
        self.assertEqual(captured[0][1]["X-physproof-file"], "head/lab-quest.json")
        self.assertEqual(captured[0][1]["X-physproof-sha"], "c750a328b7ece7bacb123fe3f58daa8aff041bb8")

        # PII in lab-quest or room=lab events MUST fail closed before sending
        bad_doc = json.loads(json.dumps(base))
        bad_doc["entries"][0]["summary"] = "Saved under C:\\Users\\alice\\private"
        with self.assertRaises(QuestPublisherError):
            publish_r2_lab_json(
                target_file="head/lab-quest.json",
                doc=bad_doc,
                token="tok-1234567890",
                dry_run=True,
            )

        with self.assertRaises(ValueError):
            build_room_lab_batches(
                session_id="exp-w0-pii",
                events=[{"kind": "info", "module": "PhysProof", "text": "Host workstation-01.local leak"}],
            )

        # CLI dry-run smoke test
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "lab-quest.json"
            p.write_text(json.dumps(base), encoding="utf-8")
            rc = quest_pub_main(["put-shard", "--target", "head/lab-quest.json", "--file", str(p), "--dry-run"])
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
