"""Unit tests for Lane-B Colab Campaign Runner, Circuit-Breakers & Dual-Layer Teardown."""
from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

from campaigns.colab_runner import (
    COLAB_SKUS,
    FP64_ALLOWED_GPU_SKUS,
    FP64_BANNED_SKUS,
    LANE_B_MAX_CU_PER_DAY,
    LANE_B_MAX_CU_PER_RUN,
    LANE_B_MAX_CU_PROGRAM,
    MAX_CPU_TTL_MINUTES,
    MAX_GPU_TTL_MINUTES,
    TREASURY_HARD_RESERVE_FLOOR_CU,
    CampaignRunSpec,
    CircuitBreakerTrippedError,
    CliColabBackend,
    CloudStatusSnapshot,
    LaneBCampaignRunner,
    LaneBError,
    SiblingSessionProtectionError,
    SpendLedger,
    SpendRecord,
    assert_safe_to_stop_session,
    build_colab_start_args,
    check_runtime_budget,
    evaluate_preflight,
    is_daytime_local_gpu_ban,
    is_protected_sibling_session,
    main as colab_runner_main,
    parse_colab_sessions_output,
    parse_colab_usage_output,
    render_in_vm_ttl_watchdog_script,
    render_watchdog_disarm_script,
    validate_expedition_session_name,
    wrap_bash_for_colab_exec,
)


class _FakeColabBackend:
    """In-memory fake backend recording every start/exec/stop/event call."""

    def __init__(
        self,
        *,
        active_sessions: tuple[str, ...] = ("rung2-pi-audit", "pi-lab-num"),
        treasury_cu: float = 5018.84,
        fail_watchdog: bool = False,
    ) -> None:
        self.active_sessions = list(active_sessions)
        self.treasury_cu = treasury_cu
        self.fail_watchdog = fail_watchdog
        self.started: list[tuple[str, str]] = []
        self.executed: list[tuple[str, str]] = []
        self.stopped: list[str] = []
        self.events: list[tuple[str, dict[str, Any]]] = []

    def cloud_status(self) -> CloudStatusSnapshot:
        return CloudStatusSnapshot(
            active_sessions=tuple(self.active_sessions),
            treasury_cu_balance=self.treasury_cu,
        )

    def start_session(self, session_name: str, sku: str) -> None:
        self.started.append((session_name, sku))
        self.active_sessions.append(session_name)

    def exec_script(self, session_name: str, script: str) -> tuple[int, str]:
        self.executed.append((session_name, script))
        if self.fail_watchdog and "WATCHDOG_ARMED" in script:
            return 1, "simulated watchdog boot failure"
        return 0, "ok"

    def stop_session(self, session_name: str) -> None:
        self.stopped.append(session_name)
        if session_name in self.active_sessions:
            self.active_sessions.remove(session_name)

    def emit_event(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, payload))


class TestLaneBCircuitBreakersAndRouting(unittest.TestCase):
    def _clean_status(self, treasury: float = 5018.84) -> CloudStatusSnapshot:
        return CloudStatusSnapshot(
            active_sessions=("rung2-pi-audit", "pi-lab-num"),
            treasury_cu_balance=treasury,
        )

    def test_sku_rates_and_fp64_allowlist_match_charter(self) -> None:
        self.assertAlmostEqual(COLAB_SKUS["cpu-highram"].cu_per_hr, 0.26)
        self.assertAlmostEqual(COLAB_SKUS["l4"].cu_per_hr, 2.33)
        self.assertAlmostEqual(COLAB_SKUS["a100"].cu_per_hr, 11.77)
        self.assertAlmostEqual(COLAB_SKUS["h100"].cu_per_hr, 14.50)
        self.assertEqual(FP64_ALLOWED_GPU_SKUS, frozenset({"a100", "h100"}))
        self.assertEqual(FP64_BANNED_SKUS, frozenset({"t4", "l4", "g4", "tpu-v6e"}))

    def test_valid_preflight_passes_cpu_l4_and_fp64_a100_h100(self) -> None:
        ledger = SpendLedger()
        status = self._clean_status()

        # CPU High-RAM WAN download allowed
        v_cpu = evaluate_preflight(
            CampaignRunSpec(
                campaign_id="C3a",
                session_name="exp-c3a-cern-xrdcp-01",
                sku="cpu-highram",
                estimated_cu=0.25,
                ttl_minutes=120,
                has_wan_download=True,
                local_hour=14,
            ),
            status=status,
            ledger=ledger,
        )
        self.assertTrue(v_cpu.ok, v_cpu.violations)
        self.assertEqual(v_cpu.effective_ttl_minutes, 120)

        # L4 discrete/FP32 non-FP64 non-WAN allowed
        v_l4 = evaluate_preflight(
            CampaignRunSpec(
                campaign_id="C5",
                session_name="exp-c5-qpu-shots-01",
                sku="l4",
                estimated_cu=0.70,
                ttl_minutes=90,
                requires_fp64=False,
                has_wan_download=False,
                local_hour=15,
            ),
            status=status,
            ledger=ledger,
        )
        self.assertTrue(v_l4.ok, v_l4.violations)
        self.assertEqual(v_l4.effective_ttl_minutes, 90)

        # A100 & H100 FP64 allowed with JAX_ENABLE_X64=1 & float64
        for sku in ("a100", "h100"):
            v_gpu = evaluate_preflight(
                CampaignRunSpec(
                    campaign_id="C4",
                    session_name=f"exp-c4-blackjax-{sku}",
                    sku=sku,
                    estimated_cu=3.0,
                    ttl_minutes=90,
                    requires_fp64=True,
                    jax_enable_x64=True,
                    dtype="float64",
                    local_hour=12,
                ),
                status=status,
                ledger=ledger,
            )
            self.assertTrue(v_gpu.ok, v_gpu.violations)
            # Effective TTL is also clamped to remain within 15.0 CU/run!
            self.assertLessEqual(v_gpu.worst_case_ttl_cu, LANE_B_MAX_CU_PER_RUN)

    def test_fp64_misroute_rejects_t4_l4_g4_tpu_and_non_x64(self) -> None:
        ledger = SpendLedger()
        status = self._clean_status()
        for bad_sku in ("t4", "l4", "g4", "tpu-v6e"):
            v = evaluate_preflight(
                CampaignRunSpec(
                    campaign_id="C4",
                    session_name=f"exp-c4-bad-{bad_sku}",
                    sku=bad_sku,
                    estimated_cu=1.0,
                    ttl_minutes=30,
                    requires_fp64=True,
                    local_hour=10,
                ),
                status=status,
                ledger=ledger,
            )
            self.assertFalse(v.ok)
            self.assertTrue(any("fp64_sku_misroute" in x for x in v.violations), v.violations)

        # Missing JAX_ENABLE_X64 or float32 dtype on A100 must fail
        v_env = evaluate_preflight(
            CampaignRunSpec(
                campaign_id="C2",
                session_name="exp-c2-bad-dtype",
                sku="a100",
                estimated_cu=2.0,
                ttl_minutes=30,
                requires_fp64=True,
                jax_enable_x64=False,
                dtype="float32",
                local_hour=10,
            ),
            status=status,
            ledger=ledger,
        )
        self.assertFalse(v_env.ok)
        joined = "\n".join(v_env.violations)
        self.assertIn("fp64_env_violation", joined)
        self.assertIn("fp64_dtype_violation", joined)

    def test_wan_download_rejects_all_gpus_and_accelerators(self) -> None:
        ledger = SpendLedger()
        status = self._clean_status()
        for gpu_sku in ("t4", "l4", "g4", "a100", "h100", "tpu-v6e"):
            v = evaluate_preflight(
                CampaignRunSpec(
                    campaign_id="C3a",
                    session_name=f"exp-c3a-wan-{gpu_sku}",
                    sku=gpu_sku,
                    estimated_cu=0.5,
                    ttl_minutes=30,
                    has_wan_download=True,
                    local_hour=10,
                ),
                status=status,
                ledger=ledger,
            )
            self.assertFalse(v.ok)
            self.assertTrue(any("wan_download_gpu_ban" in x for x in v.violations), v.violations)

    def test_cu_circuit_breakers_per_run_daily_program_and_reserve_floor(self) -> None:
        status = self._clean_status(treasury=5018.84)

        # 1. Per-run cap (> 15.0 CU)
        v_run = evaluate_preflight(
            CampaignRunSpec(
                campaign_id="C2",
                session_name="exp-c2-over-run",
                sku="h100",
                estimated_cu=15.01,
                ttl_minutes=60,
                requires_fp64=True,
                local_hour=10,
            ),
            status=status,
            ledger=SpendLedger(),
        )
        self.assertFalse(v_run.ok)
        self.assertTrue(any("per_run_cu_cap_exceeded" in x for x in v_run.violations))

        # 2. Daily cap (> 25.0 CU/day)
        day_ledger = SpendLedger(
            records=[
                SpendRecord("r1", "2026-12-14", "2026-12-14T10:00:00Z", "C4", "exp-c4-a", "a100", 3600, 14.0, "completed"),
                SpendRecord("r2", "2026-12-14", "2026-12-14T11:00:00Z", "C2", "exp-c2-a", "a100", 2400, 9.0, "completed"),
            ]
        )
        v_day = evaluate_preflight(
            CampaignRunSpec(
                campaign_id="C2",
                session_name="exp-c2-over-day",
                sku="a100",
                estimated_cu=2.5,
                ttl_minutes=30,
                requires_fp64=True,
                utc_date="2026-12-14",
                local_hour=10,
            ),
            status=status,
            ledger=day_ledger,
        )
        self.assertFalse(v_day.ok)
        self.assertTrue(any("daily_cu_cap_exceeded" in x for x in v_day.violations))

        # 3. Program cap (> 40.0 CU across multiple days)
        prog_ledger = SpendLedger(
            records=[
                SpendRecord("r1", "2026-12-12", "2026-12-12T10:00:00Z", "C1", "exp-c1-a", "l4", 3600, 15.0, "completed"),
                SpendRecord("r2", "2026-12-13", "2026-12-13T10:00:00Z", "C4", "exp-c4-a", "a100", 3600, 15.0, "completed"),
                SpendRecord("r3", "2026-12-14", "2026-12-14T10:00:00Z", "C2", "exp-c2-a", "a100", 2400, 8.5, "completed"),
            ]
        )
        v_prog = evaluate_preflight(
            CampaignRunSpec(
                campaign_id="C2",
                session_name="exp-c2-over-prog",
                sku="a100",
                estimated_cu=2.0,
                ttl_minutes=30,
                requires_fp64=True,
                utc_date="2026-12-15",
                local_hour=10,
            ),
            status=status,
            ledger=prog_ledger,
        )
        self.assertFalse(v_prog.ok)
        self.assertTrue(any("program_cu_cap_exceeded" in x for x in v_prog.violations))

        # 4. Reserve floor (< 3,500.00 CU)
        low_status = self._clean_status(treasury=3501.0)
        v_floor = evaluate_preflight(
            CampaignRunSpec(
                campaign_id="C4",
                session_name="exp-c4-low-treasury",
                sku="a100",
                estimated_cu=2.0,
                ttl_minutes=20,
                requires_fp64=True,
                local_hour=10,
            ),
            status=low_status,
            ledger=SpendLedger(),
        )
        self.assertFalse(v_floor.ok)
        self.assertTrue(any("treasury_reserve_floor_breached" in x for x in v_floor.violations))

    def test_daytime_local_rtx5090_ban_and_overnight_window(self) -> None:
        for h in list(range(7, 24)) + [0]:
            self.assertTrue(is_daytime_local_gpu_ban(h), f"hour {h} must be banned")
        for h in range(1, 7):
            self.assertFalse(is_daytime_local_gpu_ban(h), f"hour {h} should allow overnight")

        status = self._clean_status()
        v_day = evaluate_preflight(
            CampaignRunSpec(
                campaign_id="W0",
                session_name="exp-w0-local-gpu-violation",
                sku="cpu-highram",
                estimated_cu=0.1,
                ttl_minutes=30,
                use_local_gpu=True,
                local_gpu_load_pct=12.5,
                local_hour=14,
            ),
            status=status,
            ledger=SpendLedger(),
        )
        self.assertFalse(v_day.ok)
        joined = "\n".join(v_day.violations)
        self.assertIn("daytime_local_gpu_ban", joined)
        self.assertIn("daytime_local_gpu_load_nonzero", joined)

        # Overnight 03:00 permits optional local GPU
        v_night = evaluate_preflight(
            CampaignRunSpec(
                campaign_id="W0",
                session_name="exp-w0-overnight-ok",
                sku="cpu-highram",
                estimated_cu=0.1,
                ttl_minutes=30,
                use_local_gpu=True,
                local_gpu_load_pct=45.0,
                local_hour=3,
            ),
            status=status,
            ledger=SpendLedger(),
        )
        self.assertTrue(v_night.ok, v_night.violations)

    def test_ttl_watchdog_lease_caps_and_script_contents(self) -> None:
        # Reject > 90 min GPU and > 120 min CPU
        with self.assertRaises(ValueError):
            render_in_vm_ttl_watchdog_script(
                session_name="exp-c4-too-long",
                sku="h100",
                ttl_minutes=MAX_GPU_TTL_MINUTES + 1,
                requires_fp64=True,
            )
        with self.assertRaises(ValueError):
            render_in_vm_ttl_watchdog_script(
                session_name="exp-w0-cpu-too-long",
                sku="cpu-highram",
                ttl_minutes=MAX_CPU_TTL_MINUTES + 1,
            )
        # Reject protected sibling session names
        with self.assertRaises(ValueError):
            render_in_vm_ttl_watchdog_script(
                session_name="rung2-pi-audit",
                sku="cpu-highram",
                ttl_minutes=30,
            )

        gpu_script = render_in_vm_ttl_watchdog_script(
            session_name="exp-c4-blackjax-01",
            sku="h100",
            ttl_minutes=60,
            requires_fp64=True,
        )
        self.assertIn("nohup setsid bash", gpu_script)
        self.assertIn("TTL_SECONDS=3600", gpu_script)
        self.assertIn("export JAX_ENABLE_X64=1", gpu_script)
        self.assertIn("google.colab import runtime; runtime.unassign()", gpu_script)
        self.assertIn("kill -TERM 1", gpu_script)
        self.assertIn("WATCHDOG_ARMED", gpu_script)

        cpu_script = render_in_vm_ttl_watchdog_script(
            session_name="exp-c3a-xrdcp-01",
            sku="cpu-highram",
            ttl_minutes=120,
            requires_fp64=False,
        )
        self.assertIn("TTL_SECONDS=7200", cpu_script)
        self.assertNotIn("JAX_ENABLE_X64", cpu_script)

        disarm = render_watchdog_disarm_script("exp-c3a-xrdcp-01")
        self.assertIn("/tmp/exp-ttl-watchdog-exp-c3a-xrdcp-01.disarm", disarm)

    def test_sibling_session_preservation_fail_closed(self) -> None:
        for protected in ("rung2-pi-audit", "pi-lab-num", "physproof", "physproof-main", "random-vm"):
            self.assertTrue(is_protected_sibling_session(protected))
            ok, _ = validate_expedition_session_name(protected)
            self.assertFalse(ok)
            with self.assertRaises(SiblingSessionProtectionError):
                assert_safe_to_stop_session(protected)

        # Even a valid exp-* name observed in pre_existing_sessions MUST NOT be stopped!
        with self.assertRaises(SiblingSessionProtectionError):
            assert_safe_to_stop_session(
                "exp-c1-foreign",
                pre_existing_sessions=("exp-c1-foreign", "rung2-pi-audit"),
                owned_sessions={"exp-c1-mine"},
            )

        # Runner refuses to stop sibling sessions even if called directly
        backend = _FakeColabBackend(active_sessions=("rung2-pi-audit", "pi-lab-num"))
        runner = LaneBCampaignRunner(backend=backend, ledger=SpendLedger())
        for sib in ("rung2-pi-audit", "pi-lab-num", "physproof"):
            with self.assertRaises(SiblingSessionProtectionError):
                runner.safe_stop_session(sib)
        self.assertEqual(backend.stopped, [])
        self.assertEqual(backend.active_sessions, ["rung2-pi-audit", "pi-lab-num"])

    def test_runner_dual_layer_teardown_and_runtime_breaker_preserve_siblings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ledger_path = Path(td) / "spend_ledger.json"
            ledger = SpendLedger(ledger_path)
            backend = _FakeColabBackend(
                active_sessions=("rung2-pi-audit", "pi-lab-num"),
                treasury_cu=5018.84,
            )
            fake_time = [1000.0]
            runner = LaneBCampaignRunner(
                backend=backend,
                ledger=ledger,
                clock=lambda: fake_time[0],
            )

            spec = CampaignRunSpec(
                campaign_id="C1",
                session_name="exp-c1-nist-1945",
                sku="l4",
                estimated_cu=0.30,
                ttl_minutes=45,
                local_hour=11,
                utc_date="2026-12-14",
            )

            def payload(session_name: str, hb):
                self.assertEqual(session_name, "exp-c1-nist-1945")
                fake_time[0] += 360.0  # 6 min on L4 -> 0.233 CU
                rb = hb()
                self.assertTrue(rb.ok)
                return {"blocks": 1}

            res = runner.run_campaign(spec, payload_fn=payload)
            self.assertTrue(res["ok"])
            # Watchdog armed BEFORE payload & never disarmed; ONLY exp-c1-nist-1945 stopped!
            self.assertEqual(backend.stopped, ["exp-c1-nist-1945"])
            self.assertEqual(backend.active_sessions, ["rung2-pi-audit", "pi-lab-num"])
            self.assertTrue(any("WATCHDOG_ARMED" in s for _, s in backend.executed))
            self.assertFalse(any("touch " in s and ".disarm" in s for _, s in backend.executed))
            ev_types = [t for t, _ in backend.events]
            self.assertIn("run_started", ev_types)
            self.assertIn("watchdog_armed", ev_types)
            self.assertIn("budget_heartbeat", ev_types)
            self.assertIn("session_stopped", ev_types)
            self.assertGreater(ledger.program_cu_spent(), 0.2)
            self.assertTrue(ledger_path.is_file())

            # Runtime circuit-breaker trip MUST abort AND still trigger finally: teardown!
            spec_trip = CampaignRunSpec(
                campaign_id="C2",
                session_name="exp-c2-runaway-h100",
                sku="h100",
                estimated_cu=4.0,
                ttl_minutes=60,
                requires_fp64=True,
                local_hour=11,
                utc_date="2026-12-14",
            )

            def runaway_payload(_sess: str, hb):
                fake_time[0] += 4000.0  # > 1.11 hr on H100 = 16.11 CU > 15.0 CU/run!
                hb()
                return {}

            with self.assertRaises(CircuitBreakerTrippedError):
                runner.run_campaign(spec_trip, payload_fn=runaway_payload)
            self.assertEqual(backend.stopped, ["exp-c1-nist-1945", "exp-c2-runaway-h100"])
            self.assertEqual(backend.active_sessions, ["rung2-pi-audit", "pi-lab-num"])
            self.assertTrue(any(t == "circuit_breaker_tripped" for t, _ in backend.events))
            self.assertEqual(ledger.records[-1].status, "aborted_circuit_breaker")

            # Reloading ledger from disk preserves append-only records
            reloaded = SpendLedger(ledger_path)
            self.assertEqual(len(reloaded.records), 2)

    def test_runtime_breaker_checks_reserve_floor_and_cli_preflight(self) -> None:
        rb = check_runtime_budget(
            sku="a100",
            elapsed_s=1800.0,  # 5.885 CU
            ledger=SpendLedger(),
            treasury_start_cu=TREASURY_HARD_RESERVE_FLOOR_CU + 2.0,
            local_hour=12,
        )
        self.assertFalse(rb.ok)
        self.assertEqual(rb.action, "ABORT_AND_STOP_SESSION")
        self.assertTrue(any("treasury_reserve_floor" in x for x in rb.tripped_breakers))

        # CLI preflight returns 0 on valid spec and 1 on invalid FP64 L4 spec
        rc_ok = colab_runner_main(
            [
                "preflight",
                "--campaign-id",
                "C4",
                "--session-name",
                "exp-c4-cli-ok",
                "--sku",
                "a100",
                "--estimated-cu",
                "2.5",
                "--ttl-minutes",
                "45",
                "--treasury-cu",
                "5018.84",
                "--active-session",
                "rung2-pi-audit",
                "--requires-fp64",
                "--local-hour",
                "12",
            ]
        )
        self.assertEqual(rc_ok, 0)

        rc_bad = colab_runner_main(
            [
                "preflight",
                "--campaign-id",
                "C4",
                "--session-name",
                "exp-c4-cli-bad",
                "--sku",
                "l4",
                "--estimated-cu",
                "2.5",
                "--ttl-minutes",
                "45",
                "--treasury-cu",
                "5018.84",
                "--requires-fp64",
                "--local-hour",
                "12",
            ]
        )
        self.assertEqual(rc_bad, 1)

    def test_runtime_breaker_rejects_nan_inf_and_negative_inputs_fail_closed(self) -> None:
        # Exact GW0 repro: NaN treasury_start_cu or NaN local_gpu_load_pct MUST fail closed!
        for bad_treasury in (float("nan"), float("inf"), float("-inf"), -10.0):
            rb = check_runtime_budget(
                sku="h100",
                elapsed_s=10.0,
                ledger=SpendLedger(),
                treasury_start_cu=bad_treasury,
                local_hour=12,
            )
            self.assertFalse(rb.ok, f"treasury={bad_treasury!r} must fail closed")
            self.assertEqual(rb.action, "ABORT_AND_STOP_SESSION")
            self.assertTrue(
                any("invalid_treasury_start_cu" in x for x in rb.tripped_breakers),
                rb.tripped_breakers,
            )

        for bad_load in (float("nan"), float("inf"), -1.0):
            rb_gpu = check_runtime_budget(
                sku="h100",
                elapsed_s=10.0,
                ledger=SpendLedger(),
                treasury_start_cu=5018.60,
                local_hour=12,
                local_gpu_load_pct=bad_load,
            )
            self.assertFalse(rb_gpu.ok, f"local_gpu_load_pct={bad_load!r} must fail closed")
            self.assertEqual(rb_gpu.action, "ABORT_AND_STOP_SESSION")
            self.assertTrue(
                any("invalid_local_gpu_load_pct" in x for x in rb_gpu.tripped_breakers),
                rb_gpu.tripped_breakers,
            )

    def test_cli_colab_backend_matches_live_colab_cli_flags_and_parsers(self) -> None:
        sess_out = (
            "[physproof] m-hm-euw4b0-e7qoby73idl | Hardware: CPU | Shape: High-RAM | Variant: DEFAULT\n"
            "[rung2-pi-audit] m-hm-use1c0-30rkcn02ho40b | Hardware: CPU | Shape: High-RAM | Variant: DEFAULT\n"
        )
        self.assertEqual(parse_colab_sessions_output(sess_out), ("physproof", "rung2-pi-audit"))

        usage_out = (
            "Current balance: 5018.60 compute units\n"
            "Usage rate: 0.52/hr\n"
            "Active assignments: 2\n"
        )
        self.assertAlmostEqual(parse_colab_usage_output(usage_out), 5018.60)
        with self.assertRaises(LaneBError):
            parse_colab_usage_output("unexpected output without balance")

        # Exact SKU -> `colab start` flag mapping
        self.assertEqual(
            build_colab_start_args("exp-w0-cpu", "cpu-highram"),
            ["start", "-s", "exp-w0-cpu", "--high-mem"],
        )
        self.assertEqual(
            build_colab_start_args("exp-c1-l4", "l4"),
            ["start", "-s", "exp-c1-l4", "--gpu", "L4"],
        )
        self.assertEqual(
            build_colab_start_args("exp-c4-a100", "a100"),
            ["start", "-s", "exp-c4-a100", "--gpu", "A100", "--high-mem"],
        )
        self.assertEqual(
            build_colab_start_args("exp-c2-h100", "h100"),
            ["start", "-s", "exp-c2-h100", "--gpu", "H100", "--high-mem"],
        )
        self.assertEqual(
            build_colab_start_args("exp-w0-tpu", "tpu-v6e"),
            ["start", "-s", "exp-w0-tpu", "--tpu", "V6E1"],
        )

        # Bash script wrapped cleanly as valid Python code for `colab exec`
        py_wrapper = wrap_bash_for_colab_exec("#!/usr/bin/env bash\necho hello\n")
        compile(py_wrapper, "<colab_exec_wrapper>", "exec")
        self.assertIn("subprocess.run(['bash', '-s']", py_wrapper)
        self.assertIn("raise RuntimeError", py_wrapper)

        # End-to-end CliColabBackend subprocess command verification with fake runner_fn
        calls: list[tuple[list[str], str | None]] = []

        def fake_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            calls.append((list(cmd), kwargs.get("input")))
            subcmd = cmd[1] if len(cmd) > 1 else ""
            if subcmd == "sessions":
                return subprocess.CompletedProcess(cmd, 0, stdout=sess_out, stderr="")
            if subcmd == "usage":
                return subprocess.CompletedProcess(cmd, 0, stdout=usage_out, stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

        be = CliColabBackend(colab_bin="colab", timeout_s=90, runner_fn=fake_runner)
        snap = be.cloud_status()
        self.assertEqual(snap.active_sessions, ("physproof", "rung2-pi-audit"))
        self.assertAlmostEqual(snap.treasury_cu_balance, 5018.60)

        be.start_session("exp-c4-live-01", "a100")
        rc, out = be.exec_script("exp-c4-live-01", "#!/usr/bin/env bash\necho ok\n")
        self.assertEqual(rc, 0)
        self.assertIn("ok", out)
        be.stop_session("exp-c4-live-01")

        self.assertEqual(calls[0][0], ["colab", "sessions"])
        self.assertEqual(calls[1][0], ["colab", "usage"])
        self.assertEqual(calls[2][0], ["colab", "start", "-s", "exp-c4-live-01", "--gpu", "A100", "--high-mem"])
        self.assertEqual(calls[3][0], ["colab", "exec", "-s", "exp-c4-live-01", "--timeout", "90"])
        self.assertIn("base64.b64decode", calls[3][1] or "")
        self.assertEqual(calls[4][0], ["colab", "stop", "-s", "exp-c4-live-01"])

        # Defense-in-depth: CliColabBackend refuses to stop sibling session
        with self.assertRaises(SiblingSessionProtectionError):
            be.stop_session("rung2-pi-audit")


if __name__ == "__main__":
    unittest.main()
