"""The quest publisher keeps old entries whole, sends kinds the room knows and names the real refusal."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import unittest
import urllib.error
from typing import Any
from unittest import mock

from campaigns import mdl596_kraft_canary
from campaigns.overnight_combo_a_sweep import _shared_telemetry_preamble
from campaigns.quest_publisher import (
    AppendOnlyViolationError,
    QuestPublisherError,
    build_room_lab_batches,
    publish_r2_lab_json,
    verify_append_only_transition,
)


def _doc() -> dict[str, Any]:
    return {
        "schema": "ppl-lab-quest-v1",
        "append_only": True,
        "updated_at_utc": "2026-12-14T03:00:00Z",
        "charter_id": "TEST",
        "cu_budget": {
            "spent_cu": 0.0, "cap_cu": 1.0, "daily_cap_cu": 1.0, "per_run_cap_cu": 1.0, "reserve_floor_cu": 1.0,
        },
        "waves": [],
        "entries": [{"id": "e1", "seq": 1, "summary": "old text"}],
        "solved": [],
        "blockers": [],
        "discoveries": [],
    }


def _refuse(body: dict[str, Any]) -> Any:
    def fake_urlopen(_req: Any, timeout: int = 20) -> Any:
        raise urllib.error.HTTPError(
            "https://example.invalid/", 409, "Conflict", hdrs=None, fp=io.BytesIO(json.dumps(body).encode())  # type: ignore[arg-type]
        )

    return fake_urlopen


class TestBurstF10QuestPublisher(unittest.TestCase):
    def test_rewriting_an_old_entry_is_no_append(self) -> None:
        base = _doc()
        self.assertEqual(verify_append_only_transition(base, copy.deepcopy(base)), (True, []))
        for change in ({"summary": "new text"}, {"extra": 1}):
            cand = copy.deepcopy(base)
            cand["entries"][0].update(change)
            ok, errs = verify_append_only_transition(base, cand)
            self.assertFalse(ok)
            self.assertIn("rewritten", errs[0])
        cand = copy.deepcopy(base)
        del cand["entries"][0]["summary"]
        self.assertFalse(verify_append_only_transition(base, cand)[0])

    def test_unknown_kinds_reach_the_room_as_status_with_their_category(self) -> None:
        events = [{"kind": "solved", "text": "done"}, {"kind": "lean", "text": "built"}]
        sent = build_room_lab_batches(session_id="s", events=events)[0]["events"]
        self.assertEqual([(e["kind"], e["text"]) for e in sent], [("status", "[solved] done"), ("lean", "built")])

    def test_release_only_file_is_not_called_an_append_only_conflict(self) -> None:
        def put(body: dict[str, Any]) -> None:
            publish_r2_lab_json(
                target_file="head/lab-quest.json", doc=_doc(), token="t", urlopen_fn=_refuse(body)
            )

        with self.assertRaises(QuestPublisherError) as ctx:
            put({"error": "only_a_site_release_changes_this_file"})
        self.assertNotIsInstance(ctx.exception, AppendOnlyViolationError)
        self.assertIn("public/data/lab-quest.json", str(ctx.exception))
        with self.assertRaises(AppendOnlyViolationError):
            put({"error": "append_only_violation"})

    def test_sweep_uploads_do_not_retry_a_release_only_file(self) -> None:
        refuse = _refuse({"error": "only_a_site_release_changes_this_file"})
        puts: list[str] = []

        def urlopen(req: Any, timeout: int = 20) -> Any:
            if isinstance(req, str):
                return contextlib.nullcontext(io.BytesIO(b"{}"))
            puts.append(req.get_method())
            return refuse(req)

        report = mdl596_kraft_canary.run_mdl596_kraft_canary_suite()
        with (
            mock.patch.object(mdl596_kraft_canary, "_resolve_op_secret", lambda _label: "t"),
            mock.patch("urllib.request.urlopen", urlopen),
            self.assertRaisesRegex(RuntimeError, "only a site release"),
        ):
            mdl596_kraft_canary.publish_canary_to_live_sweep(report)
        self.assertEqual(puts, ["PUT"])

        source = _shared_telemetry_preamble(
            pool_key="u1", slot_label="U1", lanes=[], sku_name="CPU", cu_hr=0.1, cu_cap=1.0, max_hours=1.0,
            fallback_reason="", run_id="r",
        )
        start = source.index("def put_lane_snapshot")
        names = {
            "json": json, "urllib": urllib, "time": mock.Mock(), "random": mock.Mock(), "RUN_ID": "r",
            "OBS_URL": "https://example.invalid", "SYNC_TOKEN": "t",
            "utc_now": str, "pool_meta": lambda *_a: {}, "_sanitize_json_val": lambda v: v,
        }
        exec(source[start : source.index("\ndef ", start)], names)
        puts.clear()
        with mock.patch("urllib.request.urlopen", urlopen), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertFalse(names["put_lane_snapshot"]("u1_c2", "RUNNING", "s", {}))
        self.assertEqual(puts, ["PUT"])
        self.assertIn("only_a_site_release", out.getvalue())


if __name__ == "__main__":
    unittest.main()
