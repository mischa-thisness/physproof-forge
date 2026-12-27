"""Runner: a payload that reports failure. Falsifier: witness swap, stated checkers, Yoshida-4 co-anchor claim."""
from __future__ import annotations

import gzip
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from campaigns import colab_runner
from campaigns import conjecture_falsifier as cf
from forge.nanoda_fastpath import KernelRefusal, run_nanoda_kernel
from tests.test_conjecture_falsifier import _clean_class_a_receipt, _sample_loewner_witness
from tests.test_paid_machine_safety import _InTempDir


class TestPayloadFailure(_InTempDir):
    def _run(self, result: dict) -> tuple[dict, colab_runner.SpendRecord]:
        with self.cloud.installed():
            ledger = colab_runner.SpendLedger(self.tmp / "ledger.jsonl")
            runner = colab_runner.LaneBCampaignRunner(
                backend=colab_runner.CliColabBackend(timeout_s=900), ledger=ledger
            )
            spec = colab_runner.CampaignRunSpec(
                campaign_id="C5", session_name="exp-c5-x", sku="cpu-highram", estimated_cu=0.1,
                ttl_minutes=60, local_hour=12,
            )
            return runner.run_campaign(spec, payload_fn=lambda name, heartbeat: result), ledger.records[-1]

    def test_reported_failure_is_not_a_clean_completion(self) -> None:
        res, row = self._run({"rc": 1, "ok": False})
        self.assertFalse(res["ok"])
        self.assertTrue(res["stop_ok"])
        self.assertEqual((row.status, row.notes), ("failed", "payload_reported_failure"))

    def test_success_with_or_without_an_ok_flag(self) -> None:
        for result in ({"rc": 0, "ok": True}, {"x": 1}):
            with self.subTest(result=result):
                res, row = self._run(result)
                self.assertTrue(res["ok"])
                self.assertEqual((row.status, row.notes), ("completed", "clean_completion"))


class TestFalsifierClaims(unittest.TestCase):
    def test_yoshida_co_anchor_depends_on_the_step(self) -> None:
        for p, q in ((31, 16), (2, 1)):
            claim = cf.validate_yoshida4_witness(cf.Yoshida4Witness(h_num=p, h_den=q))["mm0_claim"]
            self.assertEqual((claim.a * claim.b, claim.c * claim.d), (15 * q * q, 4 * p * p))
            self.assertLess(claim.a * claim.b, claim.c * claim.d)

    def test_dispatch_names_noetheron_only_as_structure_check(self) -> None:
        with mock.patch.object(cf, "emit_autophysis_event", side_effect=lambda payload, **kw: payload):
            sent = cf.emit_counterexample_breakthrough_dispatch(
                cert_receipt=_clean_class_a_receipt(), summary="s", physics_note="p", dry_run=True
            )
        text = str(sent)
        self.assertIn("structure and hashes checked by noetheron.wasm", text)
        self.assertNotIn("0.4.33 + noetheron", text)

    @unittest.skipUnless(
        cf.resolve_default_kernel_wasm() and cf.resolve_default_noetheron_wasm(),
        "Requires kernel.wasm and noetheron.wasm in a sibling physproof-live checkout",
    )
    def test_witness_swap_is_well_formed_and_only_a_type_checker_refuses_it(self) -> None:
        decl, valid, _ = cf.compile_loewner_disproof(_sample_loewner_witness())
        swapped = cf.tamper_loewner_witness_a_to_b_ndjson(valid)
        self.assertEqual(len(swapped.splitlines()), len(valid.splitlines()))
        cf.assert_zero_nat_shortcuts(swapped)
        run_nanoda_kernel(valid, decl)
        with self.assertRaises(KernelRefusal):
            run_nanoda_kernel(swapped, decl)
        with tempfile.TemporaryDirectory(prefix="pp-f03-") as td:
            path = Path(td) / "swapped.ndjson.gz"
            path.write_bytes(gzip.compress(swapped.encode("utf-8")))
            bdag, _ = cf.export_ndjson_to_bdag(path, mode="full")
        self.assertTrue(cf.verify_bdag_with_noetheron_wasm(bdag)["ok"])


if __name__ == "__main__":
    unittest.main()
