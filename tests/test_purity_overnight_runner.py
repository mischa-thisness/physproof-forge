"""Pure-stdlib unit tests for campaigns.purity_overnight_runner."""
from __future__ import annotations

import ast
import datetime as dt
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import urllib.error

from campaigns.fleet_arbiter import SlotPoolState
from campaigns.overnight_sidecar import (
    DeskPresenceSnapshot,
    LocalGpuSnapshot,
    classify_desk_presence_payload,
)
from campaigns.purity_overnight_runner import (
    DEFAULT_OP_ENGINE_TOKEN_ITEM_ID,
    SCHEMA_PURITY_RUNNER_REPORT,
    PurityRunnerError,
    build_engine_room_url_and_headers,
    build_engine_telemetry_payload,
    build_purity_overnight_report,
    emit_engine_room_telemetry,
    load_grad_frontier,
    main as runner_main,
    rank_purity_targets,
    resolve_engine_ingest_token,
)


def _sample_grad_doc() -> dict:
    return {
        "schema": "physproof-grad-frontier/v1",
        "head_sha": "a" * 40,
        "summary": {
            "total_modules": 8,
            "zero_mathlib": 1,
            "near_zero_le5": 5,
            "light_6_20": 1,
            "deep_gt20": 1,
            "unique_mathlib_imported": 8,
            "unique_tauceti_imported": 2,
        },
        "ext_pool": [
            "Mathlib.Util.AssertNoSorry",
            "Mathlib.Tactic",
            "Mathlib.Data.Real.Basic",
            "Mathlib.Analysis.Complex.Basic",
            "Mathlib.Topology.MetricSpace.Pseudo.Defs",
            "TauCeti.Geometry.Lie.Basic",
        ],
        "modules": {
            # Already Zero-Mathlib -> excluded
            "PhysProof.Validation.PureAlready": [0, 0, 0, 0, []],
            # 1-blocker direct leaf hygiene target (highest impact target!)
            "PhysProof.Targets.CleanOneHop": [1, 0, 1, 0, [0]],
            # 1-blocker direct leaf hygiene target in Analysis
            "PhysProof.Analysis.CleanOneHopB": [1, 0, 1, 0, [0]],
            # 2-blocker direct leaf (hygiene + real)
            "PhysProof.Physics.TwoHopMixed": [2, 0, 2, 0, [0, 2]],
            # 3-blocker transitive
            "PhysProof.Algebra.ThreeHopTrans": [1, 0, 3, 0, [1, 2, 3]],
            # 5-blocker with TauCeti
            "PhysProof.Geometry.FiveHopTau": [2, 1, 4, 1, [1, 2, 3, 4, 5]],
            # >5 blockers -> excluded from near-zero graduation
            "PhysProof.Geometry.FiberBundle.Connection": [4, 2, 22, 10, [1, 2, 3, 4, 5]],
            "PhysProof.Physics.DeepEight": [3, 0, 8, 0, [1, 2, 3, 4]],
        },
    }


def _sample_meta_doc() -> dict:
    return {
        "schema": "ppl3",
        "head_sha": "b" * 40,
        "stats": {
            "total_sorrys": 40,
            "total_custom_axioms": 74,
            "max_blast": 109,
            "top_blast_module": "PhysProof.Geometry.FiberBundle.Connection",
        },
    }


def _sample_slots() -> tuple[SlotPoolState, ...]:
    return (
        SlotPoolState(slot="u1", authenticated=True, balance_cu=4992.5, active_sessions=("physproof-gut-pci",)),
        SlotPoolState(slot="u2", authenticated=True, balance_cu=2498.6),
        SlotPoolState(slot="u3", authenticated=True, balance_cu=2499.1),
    )


def _away_desk() -> DeskPresenceSnapshot:
    return classify_desk_presence_payload(
        {
            "ok": True,
            "proximity_state": "sleep_mode",
            "sleep_mode": True,
            "displays_asleep": True,
            "screen_locked": False,
            "paused": False,
            "idle_sec": 3600.0,
        }
    )


def _present_desk() -> DeskPresenceSnapshot:
    return classify_desk_presence_payload(
        {
            "ok": True,
            "proximity_state": "present",
            "sleep_mode": False,
            "displays_asleep": False,
            "screen_locked": False,
            "paused": False,
            "idle_sec": 3.0,
        }
    )


def _cool_gpu() -> LocalGpuSnapshot:
    return LocalGpuSnapshot(
        available=True,
        gpu_name="RTX 5090 Laptop GPU",
        used_vram_mib=2100.0,
        total_vram_mib=24463.0,
        temp_c=49.0,
        power_w=17.0,
        foreign_compute_vram_mib=0.0,
    )


class TestPurityOvernightRunner(unittest.TestCase):
    def test_pure_stdlib_imports_only(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        mod_path = repo_root / "campaigns" / "purity_overnight_runner.py"
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        stdlib = set(sys.stdlib_module_names)
        allowed_local = {"campaigns", "guards", "forge"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertIn(top, stdlib | allowed_local, f"Unexpected import: {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                self.assertIn(top, stdlib | allowed_local, f"Unexpected from-import: {node.module}")

    def test_deterministic_graduation_and_debt_ranking(self) -> None:
        doc = _sample_grad_doc()
        meta = _sample_meta_doc()
        r1 = rank_purity_targets(doc, meta, top_k=5)

        # Re-order dict keys in reverse to prove 100% deterministic ranking
        doc_rev = dict(doc)
        doc_rev["modules"] = dict(reversed(list(doc["modules"].items())))
        r2 = rank_purity_targets(doc_rev, meta, top_k=5)
        self.assertEqual(r1, r2)

        grads = r1["graduation_candidates"]
        self.assertEqual(len(grads), 5)
        # 1-hop hygiene target in PhysProof.Targets.* must rank #1 over Analysis 1-hop and 2..5 hop modules
        self.assertEqual(grads[0]["target_id"], "PhysProof.Targets.CleanOneHop")
        self.assertEqual(grads[1]["target_id"], "PhysProof.Analysis.CleanOneHopB")
        self.assertEqual(grads[2]["target_id"], "PhysProof.Physics.TwoHopMixed")
        self.assertEqual(grads[3]["target_id"], "PhysProof.Algebra.ThreeHopTrans")
        self.assertEqual(grads[4]["target_id"], "PhysProof.Geometry.FiveHopTau")

        # 0-blocker and >5-blocker modules MUST be excluded from graduation_candidates
        grad_ids = {g["target_id"] for g in grads}
        self.assertNotIn("PhysProof.Validation.PureAlready", grad_ids)
        self.assertNotIn("PhysProof.Physics.DeepEight", grad_ids)
        self.assertNotIn("PhysProof.Geometry.FiberBundle.Connection", grad_ids)

        # Open debt root boosted by meta.json top_blast_module must lead debt_and_phase2_targets
        debts = r1["debt_and_phase2_targets"]
        self.assertEqual(debts[0]["target_id"], "PhysProof.Geometry.FiberBundle.Connection")
        self.assertIn("blast=109", debts[0]["rationale"])
        self.assertIn("PhysProof.NeuralControl.Quadrotor6DCert", {d["target_id"] for d in debts})
        self.assertEqual(r1["frontier_summary"]["one_hop_candidates"], 2)
        self.assertEqual(r1["frontier_summary"]["two_hop_candidates"], 1)

    def test_sidecar_integration_desk_presence_and_fail_closed_arming(self) -> None:
        now_night = dt.datetime(2026, 12, 18, 2, 45, tzinfo=dt.timezone.utc)
        # Unarmed default MUST fail closed
        unarmed = build_purity_overnight_report(
            grad_doc=_sample_grad_doc(),
            meta_doc=_sample_meta_doc(),
            desk=_away_desk(),
            gpu=_cool_gpu(),
            slots=_sample_slots(),
            worktree_root="V:/forge-nightly/worktrees",
            now_local=now_night,
            armed_by_human=False,
            top_k=5,
        )
        self.assertEqual(unarmed["schema"], SCHEMA_PURITY_RUNNER_REPORT)
        self.assertEqual(unarmed["kernel_authority"], 0)
        self.assertFalse(unarmed["autonomous_rsi_default_enabled"])
        self.assertFalse(unarmed["ready_to_execute"])
        self.assertEqual(len(unarmed["gate_stepper"]), 5)

        # Armed + AWAY + isolated worktree + overnight window -> ready_to_execute=True
        armed = build_purity_overnight_report(
            grad_doc=_sample_grad_doc(),
            meta_doc=_sample_meta_doc(),
            desk=_away_desk(),
            gpu=_cool_gpu(),
            slots=_sample_slots(),
            worktree_root="V:/forge-nightly/worktrees",
            now_local=now_night,
            armed_by_human=True,
            top_k=5,
        )
        self.assertTrue(armed["ready_to_execute"])
        self.assertTrue(armed["sidecar"]["gate"]["local_gpu_allowed"])
        self.assertEqual(len(armed["sidecar"]["tri_ultra_pools"]), 3)

        # DeskPresence PRESENT blocks local GPU while preserving fail-closed safety
        present_rep = build_purity_overnight_report(
            grad_doc=_sample_grad_doc(),
            meta_doc=_sample_meta_doc(),
            desk=_present_desk(),
            gpu=_cool_gpu(),
            slots=_sample_slots(),
            worktree_root="V:/forge-nightly/worktrees",
            now_local=now_night,
            armed_by_human=True,
            top_k=5,
        )
        self.assertFalse(present_rep["sidecar"]["gate"]["local_gpu_allowed"])
        self.assertTrue(present_rep["sidecar"]["gate"]["preempt_required"])

        # Live checkout path violates worktree confinement -> ready_to_execute=False
        bad_wt = build_purity_overnight_report(
            grad_doc=_sample_grad_doc(),
            meta_doc=_sample_meta_doc(),
            desk=_away_desk(),
            gpu=_cool_gpu(),
            slots=_sample_slots(),
            worktree_root="D:/Projects/physproof-forge",
            now_local=now_night,
            armed_by_human=True,
            top_k=5,
        )
        self.assertFalse(bad_wt["sidecar"]["gate"]["worktree_root_ok"])
        self.assertFalse(bad_wt["ready_to_execute"])

    def test_token_resolution_env_and_headless_op_never_echoed(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"PHYSPROOF_ENGINE_INGEST_TOKEN": "tok-primary-123456", "ENGINE_INGEST_TOKEN": "tok-secondary"},
            clear=False,
        ):
            self.assertEqual(resolve_engine_ingest_token(allow_op_fallback=False), "tok-primary-123456")

        env_clean = {
            k: v
            for k, v in os.environ.items()
            if k not in ("PHYSPROOF_ENGINE_INGEST_TOKEN", "ENGINE_INGEST_TOKEN")
        }
        with mock.patch.dict(os.environ, env_clean, clear=True):
            # Fallback to ENGINE_INGEST_TOKEN
            os.environ["ENGINE_INGEST_TOKEN"] = "tok-fallback-987654"
            self.assertEqual(resolve_engine_ingest_token(allow_op_fallback=False), "tok-fallback-987654")
            del os.environ["ENGINE_INGEST_TOKEN"]

            # Fallback to headless 1Password Bot vault item with stdin=DEVNULL
            captured: dict = {}

            def fake_run(cmd, **kwargs):
                captured["cmd"] = cmd
                captured["kwargs"] = kwargs
                return subprocess.CompletedProcess(cmd, 0, stdout="op-secret-value-xyz\n", stderr="")

            with mock.patch("campaigns.purity_overnight_runner.shutil.which", return_value="/usr/bin/op"):
                tok = resolve_engine_ingest_token(allow_op_fallback=True, runner_fn=fake_run)
            self.assertEqual(tok, "op-secret-value-xyz")
            self.assertIn(DEFAULT_OP_ENGINE_TOKEN_ITEM_ID, captured["cmd"])
            self.assertIn("--vault", captured["cmd"])
            self.assertIn("Bot", captured["cmd"])
            self.assertEqual(captured["kwargs"].get("stdin"), subprocess.DEVNULL)

            # Missing env and unavailable op fails closed
            with mock.patch("campaigns.purity_overnight_runner.shutil.which", return_value=None):
                with self.assertRaises(PurityRunnerError):
                    resolve_engine_ingest_token(allow_op_fallback=True)

    def test_room_engine_telemetry_dry_run_live_post_and_secret_redaction(self) -> None:
        now_night = dt.datetime(2026, 12, 18, 2, 45, tzinfo=dt.timezone.utc)
        report = build_purity_overnight_report(
            grad_doc=_sample_grad_doc(),
            meta_doc=_sample_meta_doc(),
            desk=_away_desk(),
            gpu=_cool_gpu(),
            slots=_sample_slots(),
            worktree_root="V:/forge-nightly/worktrees",
            now_local=now_night,
            armed_by_human=True,
            top_k=5,
        )

        # Query & header URL modes
        q_url, q_hdrs = build_engine_room_url_and_headers("https://physproof.thisness.us/", "secret-tok", op_mode="query")
        self.assertEqual(q_url, "https://physproof.thisness.us/?room=engine")
        self.assertEqual(q_hdrs["X-PhysProof-Op"], "ingest")
        self.assertEqual(q_hdrs["Authorization"], "Bearer secret-tok")

        h_url, h_hdrs = build_engine_room_url_and_headers("https://physproof.thisness.us/", "secret-tok", op_mode="header")
        self.assertEqual(h_url, "https://physproof.thisness.us/")
        self.assertEqual(h_hdrs["X-PhysProof-Op"], "ingest&room=engine")

        # Dry-run makes zero network calls and requires no token
        dry_res = emit_engine_room_telemetry(
            report=report,
            session_id="purity-test-dry",
            dry_run=True,
            urlopen_fn=lambda *a, **kw: self.fail("urlopen must not be called in dry_run"),
        )
        self.assertTrue(dry_res["ok"])
        self.assertTrue(dry_res["dry_run"])
        self.assertEqual(dry_res["room"], "engine")
        self.assertGreaterEqual(dry_res["event_count"], 3)

        # Mocked live POST sends valid zero-PII JSON to room=engine
        sent: dict = {}

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return b'{"ok":true,"room":"engine"}'

        def fake_urlopen(req, timeout=15):
            sent["url"] = req.full_url
            sent["method"] = req.get_method()
            sent["headers"] = dict(req.header_items())
            sent["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp()

        live_tok = "engine-live-supersecret-token"
        live_res = emit_engine_room_telemetry(
            report=report,
            token=live_tok,
            session_id="purity-test-live",
            dry_run=False,
            urlopen_fn=fake_urlopen,
        )
        self.assertTrue(live_res["ok"])
        self.assertFalse(live_res["dry_run"])
        self.assertEqual(sent["url"], "https://physproof.thisness.us/?room=engine")
        self.assertEqual(sent["method"], "POST")
        self.assertEqual(sent["headers"]["X-physproof-op"], "ingest")
        self.assertEqual(sent["headers"]["Authorization"], f"Bearer {live_tok}")
        self.assertNotIn(live_tok, json.dumps(live_res))
        self.assertNotIn(live_tok, json.dumps(sent["body"]))

        # HTTP error MUST redact any echoed Bearer token
        def fake_err(req, timeout=15):
            raise urllib.error.HTTPError(
                req.full_url,
                401,
                "Unauthorized",
                {},
                io.BytesIO(f"rejected Bearer {live_tok}".encode("utf-8")),
            )

        with self.assertRaises(PurityRunnerError) as ctx:
            emit_engine_room_telemetry(
                report=report,
                token=live_tok,
                session_id="purity-test-err",
                dry_run=False,
                urlopen_fn=fake_err,
            )
        self.assertNotIn(live_tok, str(ctx.exception))
        self.assertIn("Bearer [REDACTED]", str(ctx.exception))

        # PII in session_id MUST fail closed
        bad_sid = "C:" + "\\Users\\demo\\leak"
        with self.assertRaises(ValueError):
            build_engine_telemetry_payload(report, session_id=bad_sid)

    def test_cli_dry_run_with_report_out(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            grad_p = td_p / "grad-frontier.json"
            meta_p = td_p / "meta.json"
            out_p = td_p / "purity-report.json"
            grad_p.write_text(json.dumps(_sample_grad_doc()), encoding="utf-8")
            meta_p.write_text(json.dumps(_sample_meta_doc()), encoding="utf-8")

            loaded = load_grad_frontier(grad_p)
            self.assertEqual(loaded["schema"], "physproof-grad-frontier/v1")

            buf = io.StringIO()
            with (
                mock.patch("campaigns.purity_overnight_runner.probe_desk_presence", return_value=_away_desk()),
                mock.patch("campaigns.purity_overnight_runner.probe_local_gpu", return_value=_cool_gpu()),
                mock.patch("campaigns.purity_overnight_runner.probe_tri_ultra_slots_from_bitflux", return_value=_sample_slots()),
                mock.patch("sys.stdout", buf),
            ):
                rc = runner_main(
                    [
                        "--grad-frontier",
                        str(grad_p),
                        "--meta-json",
                        str(meta_p),
                        "--dry-run",
                        "--emit-telemetry",
                        "--allow-outside-window",
                        "--top-k",
                        "5",
                        "--report-out",
                        str(out_p),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(out_p.is_file())
            written = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertEqual(written["schema"], SCHEMA_PURITY_RUNNER_REPORT)
            self.assertEqual(written["kernel_authority"], 0)
            self.assertTrue(written["telemetry_dispatch"]["dry_run"])
            self.assertEqual(written["telemetry_dispatch"]["room"], "engine")
            self.assertEqual(len(written["purity_ranking"]["attack_queue"]), 5)

    def test_purity_runner_persists_sim_ledger_and_enforces_neon_floor(self) -> None:
        from guards.model_policy import ModelPolicyViolationError

        now_night = dt.datetime(2026, 12, 18, 2, 45, tzinfo=dt.timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            sim_p = Path(td) / "purity_sim.json"
            r1 = build_purity_overnight_report(
                grad_doc=_sample_grad_doc(),
                meta_doc=_sample_meta_doc(),
                desk=_away_desk(),
                gpu=_cool_gpu(),
                slots=_sample_slots(),
                worktree_root="V:/forge-nightly/worktrees",
                now_local=now_night,
                armed_by_human=False,
                sim_ledger_path=sim_p,
                policy_model="Gemini Neon (High)",
            )
            self.assertTrue(sim_p.is_file())
            self.assertFalse(r1["sim_memory"]["loaded_existing"])
            self.assertEqual(len(r1["sim_ledger_sha256"]), 64)
            self.assertFalse(r1["autonomous_rsi_default_enabled"])

            r2 = build_purity_overnight_report(
                grad_doc=_sample_grad_doc(),
                meta_doc=_sample_meta_doc(),
                desk=_away_desk(),
                gpu=_cool_gpu(),
                slots=_sample_slots(),
                worktree_root="V:/forge-nightly/worktrees",
                now_local=now_night,
                armed_by_human=False,
                sim_ledger_path=sim_p,
                policy_model="Gemini Neon (XHigh)",
            )
            self.assertTrue(r2["sim_memory"]["loaded_existing"])

            with self.assertRaises(ModelPolicyViolationError):
                build_purity_overnight_report(
                    grad_doc=_sample_grad_doc(),
                    meta_doc=_sample_meta_doc(),
                    desk=_away_desk(),
                    gpu=_cool_gpu(),
                    slots=_sample_slots(),
                    worktree_root="V:/forge-nightly/worktrees",
                    now_local=now_night,
                    policy_model="Gemini 4 Argon",
                )


if __name__ == "__main__":
    unittest.main()
