"""The swarm runner refuses an unreadable machine list and plans against the given ledger."""

from __future__ import annotations

import contextlib
import datetime as dt
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from campaigns import tri_ultra_swarm_runner as swarm
from campaigns.fleet_arbiter import TENANT_PHYSPROOF, FleetSpendEntry, SharedFleetLedger, SlotPoolState
from campaigns.paid_session import NotSafeToStartError


def _runner(rc: int, out: str = "", err: str = ""):
    return lambda cmd, **_kw: subprocess.CompletedProcess(cmd, rc, stdout=out, stderr=err)


class TestBurstF10TriUltraSwarm(unittest.TestCase):
    def test_only_a_real_listing_counts(self) -> None:
        self.assertEqual(swarm.list_slot_sessions("u1", _runner(0, "No active sessions.\n")), ())
        self.assertEqual(
            swarm.list_slot_sessions("u1", _runner(0, "[weakbsd-replay] gpu-abc1 | Hardware: H100\n[?] m-xyz2\n", "warning: old client\n")),
            ("weakbsd-replay", "gpu-abc1", "m-xyz2"),
        )
        for rc, out, err in ((1, "", "error: login"), (0, "", "error: token expired"), (0, "", "")):
            with self.assertRaises(NotSafeToStartError):
                swarm.list_slot_sessions("u1", _runner(rc, out, err))

    def test_dry_run_checks_the_daily_cap_against_the_ledger(self) -> None:
        slots = [
            SlotPoolState(slot=s, authenticated=True, balance_cu=b)
            for s, b in (("u1", 4980.0), ("u2", 2492.0), ("u3", 2499.0))
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fleet.json"
            now = dt.datetime.now(dt.timezone.utc)
            SharedFleetLedger(path=path).append(
                FleetSpendEntry(
                    run_id="r", utc_date=now.strftime("%Y-%m-%d"), timestamp_utc=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    tenant=TENANT_PHYSPROOF, slot="u1", session_name="exp-a", sku="h100", cu_spent=5000.0, status="COMPLETED",
                )
            )
            codes = []
            for extra in ([], ["--ledger", str(path)]):
                out = io.StringIO()
                with (
                    mock.patch.object(swarm, "load_live_slot_states_from_bitflux", lambda: slots),
                    mock.patch.object(swarm, "list_slot_sessions", lambda _slot: ()),
                    contextlib.redirect_stdout(out),
                ):
                    codes.append(swarm.main(["--dry-run", *extra]))
            self.assertEqual(codes, [0, 1])
            self.assertIn("fleet_daily_cap_exceeded", json.dumps(json.loads(out.getvalue())["violations"]))


if __name__ == "__main__":
    unittest.main()
