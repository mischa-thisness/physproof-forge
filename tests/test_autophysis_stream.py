"""Unit tests & adversarial PII negative controls for forge/autophysis_stream.py."""
from __future__ import annotations

import json
import unittest

from forge.autophysis_stream import (
    build_autophysis_payload,
    emit_autophysis_event,
    main as autophysis_stream_main,
)


class TestAutophysisStream(unittest.TestCase):
    def test_positive_dry_run_payload_and_cli(self) -> None:
        payload = build_autophysis_payload(
            room="lab",
            trigger="checkpoint",
            title="Autophysis G2-Chart Mutant Gauntlet",
            summary="Killed 39/40 planted dimensional mutants across 50 Physics modules.",
            delta="39/40 mutants · 0 d=0",
            lab="quest",
            doc="physproof:docs/blueprints/2026-12-19_noetheron_autophysis_epistemology_master_plan.md",
            physics="UnitChart rank <= 4 preserves alpha ~ 1/137.036",
        )
        self.assertEqual(payload["active"], False)
        ev = payload["events"][0]
        self.assertIn("[DISPATCH|checkpoint]", ev["text"])
        self.assertIn("lab=quest", ev["text"])
        res = emit_autophysis_event(payload, room="lab", dry_run=True)
        self.assertTrue(res["ok"])
        self.assertTrue(res["dry_run"])

        rc = autophysis_stream_main(
            [
                "--room",
                "engine",
                "--trigger",
                "breakthrough",
                "--title",
                "Class C -> Class A OED Promotion",
                "--summary",
                "Dual-checked ArbBall g_LB > 0 witness in Lean and mm0-c.",
                "--engine",
                "engine",
                "--dry-run",
            ]
        )
        self.assertEqual(rc, 0)

    def test_negative_pii_and_missing_link_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_autophysis_payload(
                room="lab",
                trigger="checkpoint",
                title="Leaked path",
                summary="Read file at C:\\Users\\Alice\\secret.txt",
                lab="quest",
            )
        with self.assertRaises(ValueError):
            build_autophysis_payload(
                room="lab",
                trigger="checkpoint",
                title="Leaked token",
                summary="Bearer ghp_0123456789abcdef0123456789abcdef0123",
                lab="quest",
            )
        with self.assertRaises(ValueError):
            build_autophysis_payload(
                room="lab",
                trigger="checkpoint",
                title="No link",
                summary="Missing required destination link",
            )
        # Also test direct emit_autophysis_event PII firewall
        bad_payload = {
            "session_id": "s",
            "events": [{"text": "email leak alice@gmail.com"}],
        }
        with self.assertRaises(ValueError):
            emit_autophysis_event(bad_payload, room="lab", dry_run=True)


if __name__ == "__main__":
    unittest.main()
