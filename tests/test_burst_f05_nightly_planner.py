"""The night planner must not report tracks as ready against made-up balances, spend or dates."""

from __future__ import annotations

import contextlib
import datetime as dt
import io
import json
from pathlib import Path
import tempfile
import unittest

from campaigns import nightly_orchestrator as nightly
from campaigns.fleet_arbiter import TENANT_PHYSPROOF, FleetSpendEntry, SharedFleetLedger

BALANCES = ["--u1-cu", "4000", "--u2-cu", "2500", "--u3-cu", "2500"]


class TestNightlyPlannerState(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ledger = Path(tmp.name) / "ledger.json"

    def _write_ledger(self, spent_today: float) -> None:
        now = dt.datetime.now(dt.timezone.utc)
        SharedFleetLedger(
            path=self.ledger,
            entries=[
                FleetSpendEntry(
                    run_id="earlier",
                    utc_date=now.strftime("%Y-%m-%d"),
                    timestamp_utc=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    tenant=TENANT_PHYSPROOF,
                    slot="u1",
                    session_name="exp-earlier",
                    sku="l4",
                    cu_spent=spent_today,
                    status="done",
                )
            ],
        ).save()

    def _colab_statuses(self, *flags: str) -> set[str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            nightly.main(["--arm-bounded-night-shift", "--ledger", str(self.ledger), *flags])
        tracks = json.loads(out.getvalue())["tracks"]
        return {t["status"] for t in tracks if t["surface"] == "colab_tri_ultra"}

    def test_pools_without_a_given_balance_are_not_ready(self) -> None:
        self._write_ledger(0.0)
        self.assertEqual(self._colab_statuses(), {"BLOCKED_PREFLIGHT"})
        self.assertEqual(self._colab_statuses(*BALANCES), {"READY"})

    def test_todays_spend_counts_against_the_daily_cap(self) -> None:
        self._write_ledger(500.0)
        self.assertEqual(self._colab_statuses(*BALANCES), {"BLOCKED_PREFLIGHT"})

    def test_missing_ledger_is_an_error(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            self._colab_statuses(*BALANCES)
        self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
