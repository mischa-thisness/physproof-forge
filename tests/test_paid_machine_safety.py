"""No paid machine may be left running unnoticed. All tests run against `tests.fake_colab`."""
from __future__ import annotations

import contextlib
import dataclasses
import io
import itertools
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from campaigns import colab_runner, overnight_combo_a_sweep, overnight_wave2_gpu_sweep, wave3_kernel_replay_loop
from campaigns import c1_nist_bell, c2_lvk_kerr_area, c3a_cern_dimuon, c4_jax_cosmology, c5_qpu_shots
from campaigns import conjecture_falsifier, fleet_arbiter, overnight_sidecar, tri_ultra_swarm_runner
from campaigns import crsi_sim_bakeoff, metal_smt_silicon_fuzz, purity_graduation_worker, weakbsd_replay_runner
from control import clf_cbf_crown_nd
from forge import prover_swarm
from tests.fake_colab import REAL_RUN, FakeColab
from tests.test_purity_graduation_worker import _make_mini_physproof
from tools import provision_gcp_billing_killswitch


def _outcome(fn, *args, **kwargs) -> tuple[object, str]:
    """Run a program entry point. Returns (exit code or exception name, everything printed)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            code: object = fn(*args, **kwargs)
        except SystemExit as exc:
            code = exc.code
        except BaseException as exc:
            code = type(exc).__name__
            print(exc, file=out)
    return code or 0, out.getvalue()


class _InTempDir(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
        os.chdir(tmp.name)
        self.tmp = Path(tmp.name)
        self.cloud = FakeColab()


class TestPaidSession(_InTempDir):
    def _session(self):
        from campaigns.paid_session import PaidSession

        session = PaidSession(slot="u1", name="exp-ctrl-x", runner=self.cloud.run)
        session.check_before_start()
        return session

    def test_normal_run_stops_the_machine(self) -> None:
        session = self._session()
        self.assertEqual(session.new(["--high-mem"]).returncode, 0)
        self.assertEqual(self.cloud.running(), ["u1:exp-ctrl-x"])
        self.assertTrue(session.stop().confirmed)
        self.assertEqual(self.cloud.running(), [])

    def test_machine_left_by_a_killed_start_is_reported_and_not_stopped(self) -> None:
        self.cloud.create_s = lambda slot, args: 10_000
        session = self._session()
        with self.assertRaises(subprocess.TimeoutExpired):
            session.new([])
        outcome = session.stop()
        self.assertFalse(outcome.confirmed)
        self.assertIn("m-s-1", outcome.detail)
        self.assertEqual(self.cloud.running(), ["u1:?m-s-1"])

    def test_unnamed_machine_that_ran_before_is_not_blamed_on_this_start(self) -> None:
        self.cloud.unnamed["u1"].add("m-s-sibling")
        self.cloud.unavailable = lambda slot, args: True
        session = self._session()
        self.assertNotEqual(session.new([]).returncode, 0)
        self.assertTrue(session.stop().confirmed)
        self.assertEqual(self.cloud.running(), ["u1:?m-s-sibling"])

    def test_failed_stop_or_unreadable_listing_is_never_confirmed(self) -> None:
        for stop_mode, listing_mode in (("fail", "ok"), ("hang", "ok"), ("fail", "fail"), ("hang", "hang")):
            with self.subTest(stop=stop_mode, listing=listing_mode):
                self.cloud = FakeColab()
                session = self._session()
                session.new([])
                self.cloud.stop_mode, self.cloud.listing_mode = stop_mode, listing_mode
                self.assertFalse(session.stop().confirmed)

    def test_start_is_refused_when_listing_fails_or_name_already_runs(self) -> None:
        from campaigns.paid_session import NotSafeToStartError

        self.cloud.listing_mode = "fail"
        with self.assertRaises(NotSafeToStartError):
            self._session()
        self.cloud.listing_mode = "ok"
        self.cloud.named["u1"]["exp-ctrl-x"] = "m-s-other"
        with self.assertRaises(NotSafeToStartError):
            self._session()
        self.assertEqual(self.cloud.running(), ["u1:exp-ctrl-x"])

    def test_watchdog_gives_the_machine_back_and_not_only_the_worker(self) -> None:
        """Runs the real watchdog with a fake `google.colab`, `sleep` and `kill`."""
        from campaigns.paid_session import render_vm_watchdog

        source = render_vm_watchdog(7)
        compile(source, "<watchdog>", "exec")
        pkg = self.tmp / "google" / "colab"
        pkg.mkdir(parents=True)
        (self.tmp / "google" / "__init__.py").write_text("")
        (pkg / "__init__.py").write_text("")
        log = (self.tmp / "log").as_posix()  # the shell on Windows eats backslashes
        (pkg / "runtime.py").write_text(f"def unassign():\n    open({log!r}, 'a').write('unassign\\n')\n")
        shell = f"sleep() {{ echo sleep $1 >> '{log}'; }}; kill() {{ echo kill $* >> '{log}'; }}; "
        seen: list[list[str]] = []
        with mock.patch.object(subprocess, "Popen", lambda cmd, **kw: seen.append((cmd, kw))):
            exec(source, {})
        cmd, kw = seen[0]
        self.assertTrue(kw["start_new_session"])
        env = {**kw["env"], "PYTHONPATH": str(self.tmp)}
        subprocess.run(["sh", "-c", shell + cmd[2]], env=env, check=True, timeout=20)
        lines = Path(log).read_text().splitlines()
        self.assertEqual(lines[:3], ["sleep 7", f"kill -9 {os.getpid()}", "unassign"])
        self.assertIn("kill -KILL 1", lines)

    def test_sigterm_still_runs_the_cleanup(self) -> None:
        code = (
            "import signal\n"
            "from campaigns.paid_session import exit_on_sigterm\n"
            "exit_on_sigterm()\n"
            "try:\n    signal.raise_signal(signal.SIGTERM)\n"
            "finally:\n    print('cleaned up')\n"
        )
        repo = Path(__file__).resolve().parent.parent
        done = subprocess.run([sys.executable, "-c", code], cwd=repo, capture_output=True, text=True, timeout=20)
        self.assertEqual((done.returncode, done.stdout.strip()), (143, "cleaned up"))


class TestLaneBRunner(_InTempDir):
    def _run(self, payload=lambda name, heartbeat: {"x": 1}, **spec):
        with self.cloud.installed():
            backend = colab_runner.CliColabBackend(timeout_s=900)
            self.ledger = colab_runner.SpendLedger(self.tmp / "ledger.jsonl")
            self.runner = colab_runner.LaneBCampaignRunner(backend=backend, ledger=self.ledger)
            fields = {
                "campaign_id": "C1", "session_name": "exp-c1-x", "sku": "a100", "estimated_cu": 1.0,
                "ttl_minutes": 60, "local_hour": 12, **spec,
            }
            return self.runner.run_campaign(colab_runner.CampaignRunSpec(**fields), payload_fn=payload)

    def test_failed_stop_is_not_a_success_and_leaves_the_watchdog_armed(self) -> None:
        """A3: the watchdog was disarmed first, and the result said ok."""
        scripts: list[str] = []
        self.cloud.on_exec = lambda slot, args, stdin: (scripts.append(stdin), (0, "WATCHDOG_ARMED"))[1]
        self.cloud.stop_mode = "fail"
        res = self._run()
        self.assertEqual(self.cloud.running(), ["u1:exp-c1-x"])
        self.assertEqual(len(scripts), 1, "only the script that arms the watchdog may run")
        self.assertFalse(res["ok"])
        self.assertNotEqual(self.ledger.records[-1].status, "completed")
        self.assertIn("stop", self.ledger.records[-1].notes)
        with self.assertRaises(RuntimeError):
            self.runner.raise_if_machine_may_be_running()

    def test_interrupted_start_is_cleaned_up_and_recorded(self) -> None:
        """A4: the machine only counted as ours after `start` had returned."""
        def interrupted(cmd, **kwargs):
            done = self.cloud.run(cmd, **kwargs)
            if "start" in cmd:
                raise KeyboardInterrupt
            return done

        with self.cloud.installed(), mock.patch.object(subprocess, "run", interrupted):
            backend = colab_runner.CliColabBackend(timeout_s=900, runner_fn=interrupted)
            ledger = colab_runner.SpendLedger()
            runner = colab_runner.LaneBCampaignRunner(backend=backend, ledger=ledger)
            spec = colab_runner.CampaignRunSpec(
                campaign_id="C1", session_name="exp-c1-x", sku="a100", estimated_cu=1.0,
                ttl_minutes=60, local_hour=12,
            )
            with self.assertRaises(KeyboardInterrupt):
                runner.run_campaign(spec, payload_fn=lambda name, hb: {})
        self.assertEqual(self.cloud.running(), [])
        self.assertEqual(len(ledger.records), 1)

    def test_timed_out_start_with_unnamed_machine_is_reported(self) -> None:
        self.cloud.create_s = lambda slot, args: 10_000
        code, printed = _outcome(self._run)
        self.assertEqual(code, "TimeoutExpired")
        self.assertIn("MACHINE MAY STILL BE RUNNING", printed)
        self.assertIn("m-s-1", self.ledger.records[-1].notes)

    def test_refused_start_costs_nothing_and_adds_no_row(self) -> None:
        self.cloud.unavailable = lambda slot, args: True
        code, _ = _outcome(self._run)
        self.assertEqual(code, "LaneBError")
        self.assertEqual(self.ledger.records, ())
        self.runner.raise_if_machine_may_be_running()

    def test_campaign_cap_limits_estimate_and_lease(self) -> None:
        """C2: C2 and C4 name a cap of 4.5 and 3 CU, and 15 CU was what the code enforced."""
        status = colab_runner.CloudStatusSnapshot(active_sessions=(), treasury_cu_balance=5000.0)
        base = {
            "campaign_id": "C4", "session_name": "exp-c4-x", "sku": "a100", "ttl_minutes": 45,
            "local_hour": 12, "max_run_cu": 2.75,
        }
        ledger = colab_runner.SpendLedger()
        ok = colab_runner.evaluate_preflight(
            colab_runner.CampaignRunSpec(estimated_cu=2.5, **base), status=status, ledger=ledger
        )
        self.assertTrue(ok.ok, ok.violations)
        self.assertLessEqual(ok.effective_ttl_minutes / 60 * 11.77, 2.75)
        over = colab_runner.evaluate_preflight(
            colab_runner.CampaignRunSpec(estimated_cu=2.8, **base), status=status, ledger=ledger
        )
        self.assertFalse(over.ok)
        running = colab_runner.check_runtime_budget(
            sku="a100", elapsed_s=900, ledger=ledger, treasury_start_cu=5000.0, local_hour=12, max_run_cu=2.75
        )
        self.assertFalse(running.ok)

    def test_all_five_campaigns_share_one_ledger(self) -> None:
        """C1: two ledger files gave the daily and the program cap twice."""
        self.cloud.on_exec = lambda slot, args, stdin: (1, "no result")
        old = self.tmp / "out" / "wave2_spend_ledger.jsonl"
        colab_runner.SpendLedger(old).append(self._record("old", 24.9))
        for module, argv in (
            (c1_nist_bell, ["run-colab", "--out-raw", "r", "--out-cert", "c"]),
            (c2_lvk_kerr_area, ["run-colab"]),
            (c4_jax_cosmology, ["run-colab"]),
            (c5_qpu_shots, ["run-colab", "--out-raw", "r", "--out-witness", "w", "--out-attribution", "a"]),
        ):
            with self.subTest(module=module.__name__), self.cloud.installed():
                code, printed = _outcome(module.main, argv)
                self.assertEqual(code, "CircuitBreakerTrippedError", printed)
                self.assertIn("daily", printed)
        self.assertEqual(self.cloud.started(), [])

    def _record(self, run_id: str, cu: float):
        today = colab_runner.dt.datetime.now(colab_runner.dt.timezone.utc).strftime("%Y-%m-%d")
        return colab_runner.SpendRecord(
            run_id=run_id, utc_date=today, timestamp_utc="t", campaign_id="C1", session_name="exp-c1-x",
            sku="l4", wall_s=1.0, cu_spent=cu, status="completed",
        )

    def test_two_runs_do_not_overwrite_each_others_rows(self) -> None:
        path = self.tmp / "shared.jsonl"
        first, second = colab_runner.SpendLedger(path), colab_runner.SpendLedger(path)
        for i in range(3):
            first.append(self._record(f"a{i}", 4.0))
            second.append(self._record(f"b{i}", 4.0))
        self.assertEqual(colab_runner.SpendLedger(path).program_cu_spent(), 24.0)

    def test_campaign_program_fails_when_the_stop_fails(self) -> None:
        raw = "C1_REDUCTION_JSON_BEGIN\n{}\nC1_REDUCTION_JSON_END"
        self.cloud.on_exec = lambda slot, args, stdin: (0, raw)
        self.cloud.stop_mode = "hang"
        cert = {"holdouts": {}, "negative_control_lhv_uniform": {"pass_no_false_violation": True}}
        with self.cloud.installed(), mock.patch.object(
            c1_nist_bell, "synthesize_c1_certificate_bundle", return_value=cert
        ):
            code, _ = _outcome(c1_nist_bell.main, ["run-colab", "--out-raw", "r", "--out-cert", "c"])
        self.assertEqual(code, "MachineMayBeRunningError")
        self.assertTrue((self.tmp / "c").is_file(), "the result is still saved")

    def test_c5_downloads_on_a_cpu_machine_only(self) -> None:
        """C3: the default was a GPU, declared as "no download" although the script downloads."""
        self.cloud.on_exec = lambda slot, args, stdin: (1, "")
        argv = ["run-colab", "--out-raw", "r", "--out-witness", "w", "--out-attribution", "a"]
        for extra in ([], ["--sku", "l4"]):
            with self.cloud.installed():
                code, _ = _outcome(c5_qpu_shots.main, argv + extra)
            self.assertNotEqual(code, 0)
        self.assertEqual([a for _, a in self.cloud.started() if "--gpu" in a], [])
        self.assertEqual(len(self.cloud.started()), 1)


class TestOvernightSweeps(_InTempDir):
    def _main(self, module, *argv: str) -> tuple[object, str]:
        with (
            self.cloud.installed(),
            mock.patch.dict(os.environ, {"LIVE_INGEST_TOKEN": "x", "SYNC_TOKEN": "y"}),
            mock.patch.object(sys, "argv", ["prog", *argv]),
        ):
            return _outcome(module.main)

    SWEEPS = (
        (overnight_combo_a_sweep, ("--lane", "u1")),
        (overnight_wave2_gpu_sweep, ("--lane", "u3_ctrl")),
        (wave3_kernel_replay_loop, ("--mode", "gpu-export")),
    )

    def test_normal_run_stops_its_machine_and_leaves_others_alone(self) -> None:
        self.cloud.named["u1"]["physproof"] = "m-s-other"
        code, printed = self._main(overnight_combo_a_sweep, "--lane", "u1")
        self.assertEqual(code, 0, printed)
        self.assertEqual(self.cloud.running(), ["u1:physproof"])

    def test_no_machine_is_forgotten_after_a_slow_start(self) -> None:
        """A1: a slow `new` was given up after 35 s and its machine kept billing."""
        self.cloud.create_s = lambda slot, args: 60.0
        code, printed = self._main(overnight_combo_a_sweep, "--lane", "u1")
        self.assertEqual((code, self.cloud.running()), (0, []), printed)

    def test_hung_start_ends_with_an_error_and_starts_nothing_more(self) -> None:
        self.cloud.create_s = lambda slot, args: 10_000
        for module, argv in self.SWEEPS:
            with self.subTest(module=module.__name__):
                self.cloud.calls.clear()
                code, printed = self._main(module, *argv)
                self.assertEqual(code, "MachineMayBeRunningError")
                self.assertIn("MACHINE MAY STILL BE RUNNING", printed)
                self.assertEqual(len(self.cloud.started()), 1)

    def test_unavailable_machine_type_falls_back(self) -> None:
        self.cloud.unavailable = lambda slot, args: "H100" in args or slot == "u1"
        code, printed = self._main(overnight_combo_a_sweep, "--lane", "u1")
        self.assertEqual((code, self.cloud.running()), (0, []), printed)
        self.assertEqual(self.cloud.started()[-1], ("u3", ["new", "-s", "exp-sweep-c2c4-u1", "--gpu", "A100", "--high-mem"]))

    def test_failed_stop_gives_a_failing_exit(self) -> None:
        """A2: the return code of the only stop was ignored."""
        for mode in ("fail", "hang"):
            for module, argv in self.SWEEPS[:2]:
                with self.subTest(mode=mode, module=module.__name__):
                    self.cloud = FakeColab()
                    self.cloud.stop_mode = mode
                    code, _ = self._main(module, *argv)
                    self.assertEqual(code, "MachineMayBeRunningError")

    def test_worker_script_gives_the_machine_back_at_the_time_limit(self) -> None:
        script = overnight_combo_a_sweep.build_u1_c2c4_worker_script(sku_name="H100", cu_hr=14.5, max_hours=2.0)
        compile(script, "<worker>", "exec")
        self.assertIn("runtime.unassign()", script)
        self.assertIn("sleep 7440", script)

    def test_low_or_unknown_balance_starts_nothing(self) -> None:
        """C4: the 5,500 CU floor was only printed."""
        for balances in ({"u1": 3510.0, "u2": 2490.0, "u3": 2490.0}, {"u1": None, "u2": None, "u3": None}):
            for module, argv in self.SWEEPS:
                if module is wave3_kernel_replay_loop:
                    balances = {**balances, "u3": balances["u3"] and 1005.0}
                if module is overnight_wave2_gpu_sweep:
                    balances = {**balances, "u3": balances["u3"] and 1005.0}
                with self.subTest(module=module.__name__, balances=balances):
                    self.cloud = FakeColab()
                    self.cloud.balances = dict(balances)
                    code, _ = self._main(module, *argv)
                    self.assertEqual(code, "RuntimeError")
                    self.assertEqual(self.cloud.started(), [])


class TestGpuSwarm(_InTempDir):
    def setUp(self) -> None:
        super().setUp()

        def transfer(slot: str, args: list[str]) -> tuple[int, str]:
            if args[0] == "download":
                Path(args[-1]).write_text("{}")
            return 0, ""

        self.cloud.on_transfer = transfer
        # Slow local proofs between the waves, which have nothing to do with the machines.
        for name, value in (("merge_and_verify_bab_shards", {}), ("audit_clfcbf_negative_controls", {}), ("emit_lean4_clfcbf_cert", "")):
            patcher = mock.patch.object(clf_cbf_crown_nd, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _main(self, *extra: str) -> tuple[object, str]:
        argv = ["--execute", "--confirm-swarm-cap", "100", "--artifact-dir", "art", "--ledger", "fleet.json"]
        with self.cloud.installed():
            return _outcome(tri_ultra_swarm_runner.main, argv + list(extra))

    def _rows(self):
        return fleet_arbiter.SharedFleetLedger(self.tmp / "fleet.json").entries

    def test_normal_run_stops_all_machines_and_records_them(self) -> None:
        code, printed = self._main()
        self.assertEqual((code, self.cloud.running()), (0, []), printed)
        self.assertEqual([r.status for r in self._rows()], ["COMPLETED"] * 5)

    def test_hung_start_is_reported_and_the_second_wave_does_not_start(self) -> None:
        """A5: after a timed-out `new` no stop was sent, and wave 2 started more machines."""
        self.cloud.create_s = lambda slot, args: 10_000
        code, printed = self._main()
        self.assertEqual(code, 1)
        self.assertIn("MACHINE MAY STILL BE RUNNING", printed)
        self.assertEqual(len(self.cloud.started()), 3)
        self.assertEqual({a[2] for _, a in self.cloud.commands("stop")}, {a[2] for _, a in self.cloud.started()})
        self.assertEqual([r.status for r in self._rows()], ["FAILED"] * 3)

    def test_failed_or_hung_stop_is_not_completed(self) -> None:
        """B1: the job counted as completed, and a hung stop lost ledger and receipt."""
        for mode in ("fail", "hang"):
            with self.subTest(mode=mode):
                self.cloud.stop_mode = mode
                code, printed = self._main()
                self.assertEqual(code, 1)
                self.assertNotIn("VM stopped cleanly", printed)
                self.assertTrue((self.tmp / "art" / "tri_ultra_swarm_receipt.json").is_file())
                self.assertNotIn("COMPLETED", [r.status for r in self._rows()])
                self.assertEqual(len(self.cloud.started()), 3)
            self.setUp()

    def test_unreadable_listing_starts_nothing(self) -> None:
        self.cloud.listing_mode = "fail"
        code, _ = self._main()
        self.assertNotEqual(code, 0)
        self.assertEqual(self.cloud.started(), [])

    def test_telemetry_error_after_the_run_keeps_the_ledger(self) -> None:
        """C7"""
        def emit(**kwargs):
            if kwargs["trigger"] != "build_wave":
                raise OSError("telemetry is down")
            return {"ok": True}

        with mock.patch.object(tri_ultra_swarm_runner, "emit_live_dashboard_dispatch", emit):
            code, printed = self._main("--live-telemetry")
        self.assertEqual((code, self.cloud.running()), (0, []), printed)
        self.assertEqual(len(self._rows()), 5)

    def test_missing_balance_is_not_reported_as_spent(self) -> None:
        """E: a slot without an answer was reported as 2490 CU spent."""
        def execute(slot: str, args: list[str], stdin: str) -> tuple[int, str]:
            self.cloud.balances = {"u1": None, "u2": None, "u3": None}
            return 0, ""

        self.cloud.on_exec = execute
        self._main()
        receipt = json.loads((self.tmp / "art" / "tri_ultra_swarm_receipt.json").read_text())
        self.assertEqual(receipt["settled_cu_by_slot"], {"u1": None, "u2": None, "u3": None})

    def test_dry_run_never_starts_a_machine(self) -> None:
        """D: --dry-run was ignored next to --execute."""
        code, _ = self._main("--dry-run")
        self.assertEqual((code, self.cloud.started()), (2, []))

    def test_dry_run_does_not_invent_balances(self) -> None:
        self.cloud.balances = {"u1": None, "u2": None, "u3": None}
        with self.cloud.installed():
            code, printed = _outcome(tri_ultra_swarm_runner.main, ["--dry-run"])
        self.assertEqual(code, 1)
        self.assertNotIn("4980", printed)

    def test_interrupt_stops_the_machines(self) -> None:
        def interrupted(futures):
            futures = list(futures)
            if not self.interrupted:
                self.interrupted = True
                raise SystemExit(143)
            return iter(futures)

        self.interrupted = False
        with mock.patch.object(tri_ultra_swarm_runner, "as_completed", interrupted):
            code, _ = self._main()
        self.assertEqual((code, self.cloud.running()), (143, []))
        self.assertEqual(len(self._rows()), 3)


class TestProverSwarm(_InTempDir):
    def _main(self, *extra: str, loadable: bool = True) -> tuple[object, str]:
        def execute(slot: str, args: list[str], stdin: str) -> tuple[int, str]:
            if "watch_prover.py" in args[args.index("-f") + 1]:
                return 0, '__POLL_JSON__:{"done": true, "rc": 0}'
            return 0, ""

        def transfer(slot: str, args: list[str]) -> tuple[int, str]:
            Path(args[-1]).write_text('{"targets_summary": {"stock_parity_exact": true}}')
            return 0, ""

        self.cloud.on_exec, self.cloud.on_transfer = execute, transfer
        argv = ["--execute", "--arm-prover-swarm", "--artifact-dir", "art", "--no-live-telemetry", *extra]
        with self.cloud.installed(), contextlib.ExitStack() as stack:
            if loadable:
                stack.enter_context(mock.patch.object(prover_swarm, "loadable_model_ids", lambda spec: ["org/model"], create=True))
            return _outcome(prover_swarm.main, argv)

    def test_normal_run_stops_the_machine(self) -> None:
        code, printed = self._main()
        self.assertEqual((code, self.cloud.running(), len(self.cloud.started())), (0, [], 1), printed)

    def test_no_paid_run_without_a_loadable_model(self) -> None:
        """F: the only model name the worker got was not a model id, so every paid run was lost."""
        code, _ = self._main(loadable=False)
        self.assertEqual((code, self.cloud.started()), ("ProverSwarmError", []))

    def test_hung_start_is_reported(self) -> None:
        """A6"""
        self.cloud.create_s = lambda slot, args: 10_000
        code, printed = self._main()
        self.assertNotEqual(code, 0)
        self.assertIn("MACHINE MAY STILL BE RUNNING", printed)
        self.assertEqual(len(self.cloud.started()), 1)

    def test_failed_stop_with_failed_listing_is_not_a_teardown(self) -> None:
        """B2: a listing that failed was read as proof that the machine was gone."""
        with mock.patch.object(prover_swarm, "render_prover_watchdog_script", break_after_start_factory(self.cloud)):
            code, printed = self._main()
        self.assertEqual(code, 1)
        receipt = json.loads((self.tmp / "art" / "prover_swarm_receipt.json").read_text())
        self.assertFalse(receipt["teardown_confirmed"])
        self.assertIn("MACHINE MAY STILL BE RUNNING", printed)

    def test_low_or_unknown_balance_starts_nothing(self) -> None:
        """C8"""
        for u1 in (3510.0, None):
            self.cloud.balances["u1"] = u1
            code, _ = self._main()
            self.assertEqual((code, self.cloud.started()), ("ProverSwarmError", []))

    def test_dry_run_never_starts_a_machine(self) -> None:
        """D"""
        code, _ = self._main("--dry-run")
        self.assertEqual((code, self.cloud.started()), (2, []))


@dataclasses.dataclass
class _Witness:
    den: int = 1
    dim: int = 1
    a_den: int = 1
    psi_den: int = 1
    h_num: int = 1
    h_den: int = 1


class TestConjectureFalsifier(_InTempDir):
    def _main(self, *extra: str) -> tuple[object, str]:
        def transfer(slot: str, args: list[str]) -> tuple[int, str]:
            keys = ("loewner", "i3322_highdim", "kirkwood_dirac", "yoshida4")
            Path(args[-1]).write_text(json.dumps({k: {} for k in keys}))
            return 0, ""

        cf = conjecture_falsifier
        # The proofs after the paid part have their own tests.
        no_proofs = {
            "snap_loewner_from_gpu": _Witness(),
            "snap_i3322_from_gpu": _Witness(),
            "snap_kirkwood_dirac_from_gpu": _Witness(),
            "snap_yoshida4_from_gpu": _Witness(),
            "verify_falsification_certificate": {"domain": "x"},
            "assert_class_a_promotion_eligible": None,
            "emit_counterexample_breakthrough_dispatch": {"ok": True},
            "run_tamper_mutant_battery": [],
        }
        compiled = ("decl", "{}", {"conjecture_id": "x", "domain": "x", "mm0_claim": None})
        no_proofs |= {n: compiled for n in vars(cf) if n.startswith("compile_") and n.endswith("_disproof")}
        self.cloud.on_transfer = transfer
        with self.cloud.installed(), contextlib.ExitStack() as stack:
            for name, value in no_proofs.items():
                stack.enter_context(mock.patch.object(cf, name, side_effect=lambda *a, _v=value, **k: _v))
            return _outcome(cf.main, ["--execute-u2", "--artifact-dir", "art", "--no-live-dispatch", *extra])

    def test_normal_run_stops_the_machine(self) -> None:
        code, printed = self._main()
        self.assertEqual((code, self.cloud.running(), len(self.cloud.started())), (0, [], 1), printed)

    def test_slow_start_is_awaited_and_stopped(self) -> None:
        """A7: `new` was killed after 28 s, up to five times, and nothing was stopped."""
        self.cloud.create_s = lambda slot, args: 60.0
        code, printed = self._main()
        self.assertEqual((code, self.cloud.running(), len(self.cloud.started())), (0, [], 1), printed)

    def test_hung_start_is_reported_and_starts_nothing_more(self) -> None:
        self.cloud.create_s = lambda slot, args: 10_000
        code, printed = self._main()
        self.assertEqual((code, len(self.cloud.started())), ("MachineMayBeRunningError", 1))
        self.assertIn("m-s-1", printed)

    def test_failed_stop_gives_a_failing_exit(self) -> None:
        """B3"""
        with mock.patch.object(
            conjecture_falsifier, "render_in_vm_ttl_watchdog_script", break_after_start_factory(self.cloud)
        ):
            code, printed = self._main()
        self.assertEqual(code, 1)
        receipt = json.loads((self.tmp / "art" / "forge_falsifier_receipt.json").read_text())
        self.assertFalse(receipt["session_stopped_cleanly"])

    def test_cap_covers_the_most_expensive_fallback(self) -> None:
        """C5: 60 minutes on an a100 is 11.8 CU, and on the h100 fallback 14.5, with a cap of 12."""
        code, _ = self._main("--ttl-minutes", "60")
        self.assertEqual((code, self.cloud.started()), ("CircuitBreakerTrippedError", []))


def break_after_start_factory(cloud: FakeColab):
    """Stands in for rendering the watchdog: from then on, stop and listing fail."""
    def render(**kwargs) -> str:
        cloud.stop_mode = cloud.listing_mode = "fail"
        return "true"

    return render


def _axioms(names: str) -> str:
    return f"'{weakbsd_replay_runner.WEAKBSD_MAIN_THEOREM}' depends on axioms: [{names}]\n"


class TestWeakBSDReplay(_InTempDir):
    NAME = "exp-weakbsd-replay-u1"

    def setUp(self) -> None:
        super().setUp()
        self.clock = 0.0
        self.poll: dict = {"rc": 0, "status": "PASSED", "built_oleans": 10, "used_gib": 1.0, "ram_gib": 47.0,
                           "axioms_excerpt": _axioms("propext,\n Classical.choice,\n Quot.sound")}
        self.token_reads = 0
        setup = {"proj_dir": "/p", "ram_gib": 47.0, "cpus": 24, "mathlib_oleans": 1, "setup_dt_s": 1.0,
                 "radcom_audit": {"ok": True}}
        restore = {"restored_oleans": 10, "bytes": 1, "sha256_match": True, "dt_s": 1.0}

        def token(**kwargs):
            self.token_reads += 1
            if self.token_reads > 1:
                raise weakbsd_replay_runner.WeakBSDReplayError("op: not signed in")
            return "t"

        fakes = {
            "resolve_gcs_sa_json_from_host": lambda **k: {"client_email": "x"},
            "resolve_engine_ingest_token": token,
            "setup_weakbsd_vm": lambda *a, **k: setup,
            "restore_checkpoint_from_gcs": lambda *a, **k: restore,
            "count_target_cone_modules": lambda *a, **k: {"cone_total": 20},
            "launch_detached_full_replay": lambda *a, **k: {"pid": 1},
            "poll_vm_status": lambda *a, **k: self.poll,
            "upload_and_verify_checkpoint": lambda *a, **k: {"ok": True},
            "emit_engine_rollup": lambda *a, **k: {"ok": True},
        }
        for name, fake in fakes.items():
            patcher = mock.patch.object(weakbsd_replay_runner, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _sleep(self, seconds: float) -> None:
        self.clock += seconds
        if self.clock > 60 * 3600:
            raise RuntimeError("still going after 60 hours")

    def _main(self, *argv: str) -> tuple[object, str]:
        with self.cloud.installed(), mock.patch.object(time, "sleep", self._sleep), \
                mock.patch.object(time, "time", lambda: self.clock):
            return _outcome(weakbsd_replay_runner.main, list(argv))

    def _resume(self) -> tuple[object, str]:
        return self._main("resume-full", "--run-id", "run-0001", "--gcs-bucket", "bucket-x", "--resume-run-id", "run-0000",
                          "--receipt", "r.json")

    def _watch(self) -> tuple[object, str]:
        self.cloud.named["u1"][self.NAME] = "m-s-tpu"
        return self._main("watch", "--run-id", "run-0001", "--gcs-bucket", "bucket-x", "--receipt", "r.json")

    def test_normal_resume_stops_the_machine(self) -> None:
        code, printed = self._resume()
        self.assertEqual((code, self.cloud.running(), len(self.cloud.started())), (0, [], 1), printed)

    def test_replay_that_rests_on_other_axioms_has_not_passed(self) -> None:
        for answer in (_axioms("propext, sorryAx"), "", _axioms("propext").replace("weakBSD", "other")):
            with self.subTest(answer):
                self.token_reads = 0
                self.poll["axioms_excerpt"] = answer
                code, _ = self._watch()
                self.assertEqual(code, 1)
                self.assertEqual(json.loads(Path("r.json").read_text())["status"], "AXIOM_AUDIT_FAILED")

    def test_slow_or_failed_start_is_cleaned_up_or_reported(self) -> None:
        canary = ("g2-1-canary", "--gcs-bucket", "bucket-x", "--receipt", "r.json")
        for name, run in (("resume", self._resume), ("canary", lambda: self._main(*canary))):
            with self.subTest(name):
                self.cloud, self.token_reads = FakeColab(), 0
                self.cloud.create_s = lambda slot, args: 10_000
                code, printed = run()
                self.assertNotEqual(code, 0)
                self.assertIn("MACHINE MAY STILL BE RUNNING", printed)
                self.assertIn("m-s-1", printed)

    def test_start_is_refused_when_the_listing_fails(self) -> None:
        self.cloud.listing_mode = "fail"
        code, _ = self._resume()
        self.assertNotEqual(code, 0)
        self.assertEqual(self.cloud.started(), [])

    def test_invalid_run_id_is_refused_before_the_start(self) -> None:
        code, _ = self._main("resume-full", "--run-id", "r1", "--gcs-bucket", "bucket-x", "--resume-run-id",
                             "run-0000", "--receipt", "r.json")
        self.assertNotEqual(code, 0)
        self.assertEqual(self.cloud.started(), [])

    def test_second_secret_lookup_cannot_leave_the_machine(self) -> None:
        code, printed = self._resume()
        self.assertEqual((code, self.cloud.running(), self.token_reads), (0, [], 1), printed)

    def test_failed_stop_is_not_a_success(self) -> None:
        for mode in ("fail", "hang"):
            with self.subTest(mode):
                self.cloud, self.token_reads = FakeColab(), 0
                self.cloud.stop_mode = mode
                code, printed = self._watch()
                self.assertNotEqual(code, 0)
                self.assertIn("MACHINE MAY STILL BE RUNNING", printed)
                self.assertFalse(json.loads(Path("r.json").read_text())["teardown"]["ok"])

    def test_watcher_gives_up_when_every_poll_fails(self) -> None:
        self.poll = {"error": "poll_rc=1"}
        code, _ = self._watch()
        self.assertNotEqual(code, 0)
        self.assertEqual(self.cloud.running(), [])
        self.assertLess(self.clock, 3600)

    def test_time_cap_also_holds_while_polls_fail(self) -> None:
        good = {**self.poll, "rc": None}
        weakbsd_replay_runner.poll_vm_status = lambda *a, **k: (
            good if self.clock < 9.95 * 3600 else {"error": "poll_rc=1"}
        )
        code, _ = self._watch()
        self.assertNotEqual(code, 0)
        self.assertEqual(self.cloud.running(), [])
        self.assertLess(self.clock, 10.05 * 3600)

    def test_telemetry_or_checkpoint_failure_does_not_end_the_run(self) -> None:
        def down(*args, **kwargs):
            raise OSError("HTTP 503")

        polls = iter([{**self.poll, "rc": None, "built_oleans": 20}] * 60 + [self.poll] * 9)
        weakbsd_replay_runner.poll_vm_status = lambda *a, **k: next(polls)
        for name in ("emit_engine_rollup", "upload_and_verify_checkpoint"):
            setattr(weakbsd_replay_runner, name, down)
        code, printed = self._watch()
        self.assertEqual((code, self.cloud.running()), (0, []), printed)
        self.assertGreater(self.clock, 60 * 60)


class _OnGoogleCloud(_InTempDir):
    """A fake `gcloud` whose VMs, one name per zone, exist until they are deleted."""

    def setUp(self) -> None:
        super().setUp()
        self.vms: set[str] = set()
        self.gcloud: list[str] = []
        self.create = "ok"  # ok, timeout, sigterm, fail_after_create
        self.delete = "ok"  # ok, fail, hang
        self.ssh_hangs: set[int] = set()
        self.ssh_n = 0
        self.cloud.on_other = self._gcloud

    def _gcloud(self, words: list[str], **kwargs):
        def done(rc: int, out: str = "", err: str = ""):
            return subprocess.CompletedProcess(words, rc, stdout=out, stderr=err)

        verb = words[4] if words[3] == "instances" else words[3]
        self.gcloud.append(verb)
        if verb == "list":
            return done(0, out=json.dumps([{"status": "RUNNING"} for _ in self.vms]))
        zone = next(w for w in words if w.startswith("--zone="))
        if verb == "create":
            if self.create == "stockout":
                return done(1, err="ZONE_RESOURCE_POOL_EXHAUSTED")
            if self.create == "exists":
                self.vms.add("somebody else's")
                return done(1, err="The resource already exists")
            self.vms.add(zone)
            if self.create == "timeout":
                raise subprocess.TimeoutExpired(words, kwargs["timeout"])
            if self.create == "sigterm":
                signal.raise_signal(signal.SIGTERM)
            return done(1, err="connection lost") if self.create == "fail_after_create" else done(0)
        if verb == "delete":
            if self.delete == "hang":
                raise subprocess.TimeoutExpired(words, kwargs["timeout"])
            if self.delete == "fail":
                return done(1, err="HTTP 503")
            if zone not in self.vms:
                return done(1, err="The resource was not found")
            self.vms.remove(zone)
            return done(0)
        if verb == "scp":
            if Path(words[-4]).is_dir():
                for name in ("metal_smt_result", "rtl_fault_result", "host_meta"):
                    (Path(words[-4]) / f"{name}.json").write_text("{}")
            return done(0)
        if any("run_lane3" in w for w in words):
            return done(0, out="LANE3_REMOTE_ALL_DONE")
        self.ssh_n += 1
        if self.ssh_n in self.ssh_hangs:
            raise subprocess.TimeoutExpired(words, kwargs["timeout"])
        return done(0, out="SSH_READY") if self.ssh_n < 3 else done(1)


class TestWeakBSDOnGoogleCloud(_OnGoogleCloud):
    """`gce-highmem-verify` against a fake `gcloud`."""

    def setUp(self) -> None:
        super().setUp()
        for name in ("resolve_gcs_sa_json_from_host", "resolve_engine_ingest_token", "mint_gcs_v4_signed_url"):
            patcher = mock.patch.object(weakbsd_replay_runner, name, lambda *a, **k: "")
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(weakbsd_replay_runner, "resolve_gcs_sa_json_from_host", lambda **k: {"a": "b"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def _verify(self, *more: str) -> tuple[object, str]:
        self.ssh_n = 0
        clock = itertools.count(0, 5)
        with self.cloud.installed(), mock.patch.object(time, "time", lambda: float(next(clock))):
            return _outcome(
                weakbsd_replay_runner.main,
                ["gce-highmem-verify", "--gcloud-config", "cfg", "--vm-name", "exp-weakbsd-t1", "--gcs-bucket",
                 "bucket-x", "--source-run-id", "run-0000", "--expected-sha256", "a" * 64, "--receipt", "r.json", *more],
            )

    CREDIT = ("--gcp-credit-usd", "10")

    def test_run_that_can_cost_more_than_the_cap_is_refused(self) -> None:
        code, printed = self._verify()
        self.assertNotEqual(code, 0)
        self.assertEqual(self.gcloud, [], printed)
        self.assertIn("$7.35", printed)

    def test_interrupted_or_failed_create_deletes_the_vm(self) -> None:
        for how in ("timeout", "sigterm", "fail_after_create"):
            with self.subTest(how):
                self.vms, self.create = set(), how
                code, printed = self._verify(*self.CREDIT)
                self.assertNotEqual(code, 0)
                self.assertEqual(self.vms, set(), printed)

    def test_vm_of_somebody_else_is_not_deleted(self) -> None:
        self.create = "exists"
        code, _ = self._verify(*self.CREDIT)
        self.assertNotEqual(code, 0)
        self.assertEqual(self.gcloud, ["create"])

    def test_no_capacity_tries_every_zone(self) -> None:
        self.create = "stockout"
        self._verify(*self.CREDIT)
        self.assertEqual(self.gcloud.count("create"), 8)

    def test_failed_delete_is_reported(self) -> None:
        for how in ("fail", "hang"):
            with self.subTest(how):
                self.delete = how
                code, printed = self._verify(*self.CREDIT)
                self.assertNotEqual(code, 0)
                self.assertIn("MACHINE MAY STILL BE RUNNING", printed)
                self.assertFalse(json.loads(Path("r.json").read_text())["teardown"]["ok"])

    def test_one_hanging_ssh_call_does_not_end_the_run(self) -> None:
        self.ssh_hangs = {1}
        _, printed = self._verify(*self.CREDIT)
        self.assertGreater(self.ssh_n, 2)
        self.assertIn("Hardware probe failed", printed)
        self.assertEqual(self.vms, set())


class TestSiliconFuzzer(_OnGoogleCloud):
    def setUp(self) -> None:
        super().setUp()
        self.receipts: list[dict] = []
        fakes = {
            "stage_clean_campaign_tarball": lambda repo, path: {},
            "assemble_verified_receipt": lambda **k: (self.receipts.append(k["run_result"]) or k["run_result"], b""),
        }
        for name, fake in fakes.items():
            patcher = mock.patch.object(metal_smt_silicon_fuzz, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

        def transfer(slot, args):
            if args[0] == "download":
                Path(args[-1]).write_text("{}")
            return 0, ""

        self.cloud.on_exec = lambda slot, args, stdin: (0, "LANE3_REMOTE_ALL_DONE")
        self.cloud.on_transfer = transfer

    def _main(self, *more: str) -> tuple[object, str]:
        self.ssh_n = 0
        with self.cloud.installed():
            return _outcome(
                metal_smt_silicon_fuzz.main,
                ["--execute", "--no-stream", "--gcp-config", "ultra-tertiary", "--verified-credits-usd", "50", *more],
            )

    def test_normal_run_deletes_the_vm(self) -> None:
        code, printed = self._main()
        self.assertEqual((code, self.vms, self.gcloud.count("create")), (0, set(), 1), printed)
        self.assertTrue(self.receipts[0]["teardown"]["verified_zero_orphan_vms"])

    def test_interrupted_or_failed_create_deletes_the_vm(self) -> None:
        for how in ("timeout", "sigterm", "fail_after_create"):
            with self.subTest(how):
                self.vms, self.create = set(), how
                _, printed = self._main()
                self.assertEqual(self.vms, set(), printed)

    def test_failed_delete_is_reported(self) -> None:
        self.delete = "fail"
        code, printed = self._main()
        self.assertNotEqual(code, 0)
        self.assertIn("MACHINE MAY STILL BE RUNNING", printed)

    def test_colab_fallback_stops_its_machine_or_says_so(self) -> None:
        self.create = "stockout"
        code, printed = self._main()
        self.assertEqual((code, self.cloud.running(), len(self.cloud.started())), (0, [], 1), printed)
        for stop_mode, listing_mode in (("fail", "ok"), ("fail", "fail_later")):
            with self.subTest(stop=stop_mode, listing=listing_mode):
                self.receipts.clear()
                self.cloud.named["u3"].clear()
                self.cloud.stop_mode, self.cloud.listing_mode = stop_mode, "ok"
                if listing_mode == "fail_later":
                    exec_ok = self.cloud.on_exec
                    self.cloud.on_exec = lambda *a: setattr(self.cloud, "listing_mode", "fail") or exec_ok(*a)
                code, printed = self._main()
                self.assertNotEqual(code, 0)
                self.assertIn("MACHINE MAY STILL BE RUNNING", printed)
                self.assertEqual(self.receipts, [])

    def test_colab_fallback_can_be_switched_off(self) -> None:
        self.create = "stockout"
        code, printed = self._main("--no-allow-colab-fallback")
        self.assertNotEqual(code, 0)
        self.assertIn("GCP_SPOT_UNAVAILABLE", printed)
        self.assertEqual(self.cloud.started(), [])

    def test_query_count_that_would_be_refused_later_starts_nothing(self) -> None:
        code, _ = self._main("--queries", "10")
        self.assertNotEqual(code, 0)
        self.assertEqual(self.gcloud, [])


class TestSimulatorBakeoff(_InTempDir):
    def setUp(self) -> None:
        super().setUp()
        patcher = mock.patch.object(
            crsi_sim_bakeoff,
            "build_bakeoff_sim_and_receipt",
            lambda **k: {"teardown_confirmed": k["teardown_confirmed"]},
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.worker = ""

        def execute(slot, args, stdin):
            self.worker = Path(args[args.index("-f") + 1]).read_text()
            return 0, ""

        def transfer(slot, args):
            Path(args[-1]).write_text("{}")
            return 0, ""

        self.cloud.on_exec, self.cloud.on_transfer = execute, transfer

    def _main(self, *more: str) -> tuple[object, str]:
        with self.cloud.installed():
            return _outcome(crsi_sim_bakeoff.main, ["--execute", "--receipt-out", "r.json", *more])

    def test_normal_run_stops_the_machine_and_arms_the_watchdog(self) -> None:
        code, printed = self._main()
        self.assertEqual((code, self.cloud.running(), len(self.cloud.started())), (0, [], 1), printed)
        self.assertIn("runtime.unassign()", self.worker)
        compile(self.worker, "<worker>", "exec")

    def test_failed_stop_is_not_a_success(self) -> None:
        for mode in ("fail", "hang"):
            with self.subTest(mode):
                self.cloud.named["u1"].clear()
                self.cloud.stop_mode = mode
                code, printed = self._main()
                self.assertNotEqual(code, 0)
                self.assertIn("MACHINE MAY STILL BE RUNNING", printed)
                self.assertFalse(json.loads(Path("r.json").read_text())["teardown_confirmed"])

    def test_slow_start_is_reported(self) -> None:
        self.cloud.create_s = lambda slot, args: 10_000
        code, printed = self._main()
        self.assertNotEqual(code, 0)
        self.assertIn("MACHINE MAY STILL BE RUNNING", printed)

    def test_nothing_starts_on_an_unknown_or_low_balance_or_unreadable_list(self) -> None:
        for name, change in {
            "unknown": lambda c: c.balances.update(u1=None),
            "low": lambda c: c.balances.update(u1=3000.0),
            "listing": lambda c: setattr(c, "listing_mode", "fail"),
        }.items():
            with self.subTest(name):
                self.cloud = FakeColab()
                change(self.cloud)
                code, _ = self._main()
                self.assertNotEqual(code, 0)
                self.assertEqual(self.cloud.started(), [])

    def test_dry_run_with_execute_is_refused(self) -> None:
        code, _ = self._main("--dry-run")
        self.assertEqual((code, self.cloud.started()), (2, []))


class TestPurityJob(_InTempDir):
    """The nightly job. Its machine is started and stopped by `physproof-colab.py`, which is faked too."""

    def setUp(self) -> None:
        super().setUp()
        _make_mini_physproof(self.tmp / "src" / "PhysProof")
        for name in ("check_lean_hygiene.py", "physproof-colab.py"):
            (self.tmp / name).write_text("")
        self.hygiene_rc = 0
        self.build = "ok"  # ok, killed while the machine starts
        self.stop = "ok"  # ok, fail, hang, gone
        self.cloud.on_other = self._other
        self.runs = 0

    def _other(self, words: list[str], **kwargs):
        if words[0] == "git":
            return REAL_RUN(words, **kwargs)
        line = " ".join(words)
        if "check_lean_hygiene.py" in line:
            return subprocess.CompletedProcess(words, self.hygiene_rc, stdout="", stderr="")
        slot, name = words[words.index("--slot") + 1], words[words.index("-s") + 1]
        if words[-1] == "stop":
            if self.stop == "hang":
                raise subprocess.TimeoutExpired(words, kwargs["timeout"])
            if self.stop == "ok":
                self.cloud.named[slot].pop(name, None)
            return subprocess.CompletedProcess(words, 0 if self.stop == "ok" else 1, stdout="", stderr="")
        self.runs += 1
        if self.build == "killed":
            self.cloud.unnamed[slot].add("m-s-late")
            raise subprocess.TimeoutExpired(words, kwargs["timeout"])
        if self.stop != "gone":
            self.cloud.named[slot][name] = "m-s-purity"
        return subprocess.CompletedProcess(words, 0, stdout="ok", stderr="")

    def _main(self, *more: str) -> tuple[object, str]:
        argv = ["--source-repo", str(self.tmp / "src" / "PhysProof"), "--worktree-dir", str(self.tmp / f"wt-{self.stop}" / "PhysProof"),
                "--hygiene-script", "check_lean_hygiene.py", "--colab-script", "physproof-colab.py",
                "--rejected-cache", "rejected.json", "--report-out", "report.json", "--event-log", "events.jsonl",
                "--execute", *more]
        with self.cloud.installed(), mock.patch.object(purity_graduation_worker, "probe_desk_presence", lambda u: None):
            return _outcome(purity_graduation_worker.main, argv)

    def test_normal_run(self) -> None:
        code, printed = self._main()
        self.assertEqual((code, self.cloud.running(), self.runs), (0, [], 1), printed)

    def test_failed_stop_is_not_a_success_and_keeps_the_records(self) -> None:
        self.cloud.stop_mode = "fail"
        for mode in ("fail", "hang"):
            with self.subTest(mode):
                self.stop = mode
                code, printed = self._main()
                self.assertEqual(code, 3)
                self.assertIn("MACHINE MAY STILL BE RUNNING", printed)
                self.assertFalse(json.loads(Path("events.jsonl").read_text().splitlines()[-1])["colab_stopped"])
                self.assertTrue(Path("report.json").is_file())

    def test_second_way_to_stop_is_tried(self) -> None:
        self.stop = "fail"
        code, printed = self._main()
        self.assertEqual((code, self.cloud.running()), (0, []), printed)

    def test_machine_that_is_already_gone_counts_as_stopped(self) -> None:
        self.stop = "gone"
        code, printed = self._main()
        self.assertEqual((code, self.cloud.running()), (0, []), printed)

    def test_machine_left_by_a_killed_start_is_reported(self) -> None:
        self.build = "killed"
        code, printed = self._main()
        self.assertEqual(code, 3)
        self.assertIn("m-s-late", printed)

    def test_failed_document_check_starts_nothing_and_asks_for_no_retry(self) -> None:
        self.hygiene_rc = 1
        code, _ = self._main()
        self.assertEqual((code, self.runs), (3, 0))

    def test_floor_of_the_chosen_account_counts(self) -> None:
        self.cloud.balances.update(u1=6000.0, u2=5.0)
        code, _ = self._main("--slot", "u2")
        self.assertNotEqual(code, 0)
        self.assertEqual(self.runs, 0)


class TestBillingKillSwitch(_InTempDir):
    """`provision` and `status` against a fake `gcloud` and a fake budget service."""

    TOPIC = "projects/p1/topics/billing-cap-alerts"

    def setUp(self) -> None:
        super().setUp()
        self.functions = {"p1": {"state": "ACTIVE", "serviceConfig": {"environmentVariables": {"MAX_NET_USD": "1.0"}}}}
        self.projects = ["p1"]
        self.budgets: list[dict] = []
        self.writes: list[tuple[str, str]] = []
        self.cloud.on_other = self._gcloud
        patcher = mock.patch.object(provision_gcp_billing_killswitch, "_rest_json", self._rest)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _gcloud(self, words: list[str], **kwargs):
        rc, out = 0, {}
        if words[1:3] == ["functions", "describe"]:
            project = next(w for w in words if w.startswith("--project=")).split("=")[1]
            rc, out = (0, self.functions[project]) if project in self.functions else (1, {})
        elif words[1:4] == ["billing", "accounts", "list"]:
            out = [{"open": True}]
        elif words[1:3] == ["projects", "list"]:
            out = [{"projectId": p, "lifecycleState": "ACTIVE"} for p in self.projects]
        elif words[1:3] == ["projects", "describe"]:
            out = {"projectNumber": "7"}
        return subprocess.CompletedProcess(words, rc, stdout=json.dumps(out), stderr="")

    def _rest(self, method: str, url: str, *, body=None, **kwargs):
        if method == "GET":
            # One budget per page.
            n = int(url.partition("pageToken=")[2] or 0)
            more = {"nextPageToken": str(n + 1)} if n + 1 < len(self.budgets) else {}
            return {"budgets": self.budgets[n : n + 1], **more}
        self.writes.append((method, body["displayName"]))
        if method == "PATCH":
            next(b for b in self.budgets if b["name"] in url).update(body)
        else:
            self.budgets.append({**body, "name": f"billingAccounts/A/budgets/{len(self.budgets)}"})
        return {}

    def _main(self, *argv: str) -> tuple[object, dict]:
        with self.cloud.installed():
            code, printed = _outcome(provision_gcp_billing_killswitch.main, list(argv))
        return code, json.loads(printed)

    def _provision(self) -> tuple[object, dict]:
        return self._main("provision", "--project", "p1", "--billing-account", "A")

    def test_second_run_changes_nothing(self) -> None:
        code, _ = self._provision()
        self.assertEqual((code, [m for m, _ in self.writes]), (0, ["POST", "POST"]))
        self.writes.clear()
        self.assertEqual((self._provision()[0], self.writes), (0, []))

    def test_function_that_is_not_active_is_not_a_success(self) -> None:
        self.functions["p1"]["state"] = "FAILED"
        code, printed = self._provision()
        self.assertNotEqual(code, 0)
        self.assertFalse(printed["ok"])

    def test_existing_budget_that_cannot_fire_the_switch_is_repaired(self) -> None:
        for broken in ({"notificationsRule": {}}, {"amount": {"specifiedAmount": {"units": "500"}}}):
            with self.subTest(broken):
                self.budgets.clear()
                self._provision()
                self.budgets[0].update(broken)
                self.writes.clear()
                code, _ = self._provision()
                self.assertEqual((code, self.writes), (0, [("PATCH", "p1-1usd-net-cap")]))
                self.assertEqual(self.budgets[0]["notificationsRule"]["pubsubTopic"], self.TOPIC)
                self.assertEqual(self.budgets[0]["amount"]["specifiedAmount"]["units"], "1")

    def _status(self) -> str:
        return self._main("status", "--slot", "U1:cfg")[1]["slots"][0]["status"]

    def test_status_says_protected_only_if_every_project_is(self) -> None:
        self.assertEqual(self._status(), "active_protected_1usd_cap")
        self.projects = ["p1", "p2"]
        self.assertNotEqual(self._status(), "active_protected_1usd_cap")
        self.projects = ["p1"]
        for change in ({"state": "FAILED"}, {"serviceConfig": {"environmentVariables": {"MAX_NET_USD": "0"}}}):
            with self.subTest(change):
                self.functions["p1"] = {**self.functions["p1"], **change}
                self.assertNotEqual(self._status(), "active_protected_1usd_cap")


class TestBalancesAndFleetLedger(_InTempDir):
    def test_unreadable_status_gives_no_balance(self) -> None:
        """E: without an answer the probe returned 4992, 2499 and 2499 CU as if they were read."""
        self.cloud.balances = {"u1": None, "u2": None, "u3": None}
        with self.cloud.installed():
            unknown = overnight_sidecar.probe_tri_ultra_slots_from_bitflux()
        self.assertEqual([(s.authenticated, s.balance_cu) for s in unknown], [(False, 0.0)] * 3)
        self.cloud.balances = {"u1": 4000.0, "u2": 2000.0, "u3": 2000.0}
        with self.cloud.installed():
            known = overnight_sidecar.probe_tri_ultra_slots_from_bitflux()
        self.assertEqual([s.balance_cu for s in known], [4000.0, 2000.0, 2000.0])

    def test_two_runs_do_not_overwrite_each_others_rows(self) -> None:
        """C6: rows were lost, so the daily cap was checked against too little."""
        def entry(run_id: str):
            return fleet_arbiter.FleetSpendEntry(
                run_id=run_id, utc_date="2026-12-26", timestamp_utc="t", tenant=fleet_arbiter.TENANT_PHYSPROOF,
                slot="u1", session_name="exp-x", sku="l4", cu_spent=4.0, status="completed",
            )

        path = self.tmp / "fleet.json"
        first, second = fleet_arbiter.SharedFleetLedger(path), fleet_arbiter.SharedFleetLedger(path)
        for _ in range(3):
            first.append(entry("a"))
            second.append(entry("b"))
        self.assertEqual(fleet_arbiter.SharedFleetLedger(path).day_total_cu("2026-12-26"), 24.0)

    def _floor(self, balances: dict, slot: str) -> list[str]:
        slots = [
            fleet_arbiter.SlotPoolState(slot=s, authenticated=b is not None, balance_cu=b or 0.0)
            for s, b in balances.items()
        ]
        return fleet_arbiter.reserve_floor_violations(slots, slot, planned_cu=10.0)

    def test_floor_lets_a_slot_with_enough_balance_start(self) -> None:
        self.assertEqual(self._floor({"u1": 4000.0, "u2": 1010.0, "u3": 2000.0}, "u2"), [])

    def test_floor_refuses_an_unknown_or_low_balance(self) -> None:
        self.assertEqual(self._floor({"u1": 6000.0, "u2": None, "u3": 2000.0}, "u2"), ["balance_unknown:u2"])
        low = self._floor({"u1": 6000.0, "u2": 1009.0, "u3": 2000.0}, "u2")
        self.assertEqual(low, ["slot_reserve_floor_breached:u2:999.00<1000.00"])

    def test_planning_command_needs_real_balances(self) -> None:
        code, _ = _outcome(
            fleet_arbiter.main, ["allocate", "--session-name", "exp-x", "--sku", "l4", "--estimated-cu", "1"]
        )
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
