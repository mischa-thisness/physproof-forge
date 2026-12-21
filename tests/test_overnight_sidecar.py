"""Unit tests for campaigns.overnight_sidecar (DeskPresence-gated Tri-Ultra sidecar)."""
from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
import unittest

from campaigns.fleet_arbiter import SlotPoolState
from campaigns.overnight_sidecar import (
    DeskPresenceSnapshot,
    LocalGpuSnapshot,
    MAX_SAFE_GPU_TEMP_C,
    build_sidecar_report,
    classify_desk_presence_payload,
    evaluate_sidecar_gate,
    is_within_overnight_window,
    validate_isolated_worktree_root,
    watch_child_with_preemption,
)


def _sample_slots() -> tuple[SlotPoolState, ...]:
    return (
        SlotPoolState(slot="u1", authenticated=True, balance_cu=4992.5, active_sessions=("physproof-gut-pci",)),
        SlotPoolState(slot="u2", authenticated=True, balance_cu=2499.7),
        SlotPoolState(slot="u3", authenticated=True, balance_cu=2499.9),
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


def _cool_gpu() -> LocalGpuSnapshot:
    return LocalGpuSnapshot(
        available=True,
        gpu_name="RTX 5090 Laptop GPU",
        used_vram_mib=2400.0,
        total_vram_mib=24463.0,
        temp_c=52.0,
        power_w=18.0,
        foreign_compute_vram_mib=0.0,
    )


class TestOvernightSidecar(unittest.TestCase):
    def test_sleep_mode_away_and_within_window_passes(self) -> None:
        desk = _away_desk()
        self.assertTrue(desk.reachable)
        self.assertEqual(desk.normalized_state, "AWAY")

        now_night = dt.datetime(2026, 12, 18, 2, 15, tzinfo=dt.timezone.utc)
        self.assertTrue(is_within_overnight_window(now_night))

        gate = evaluate_sidecar_gate(
            desk=desk,
            gpu=_cool_gpu(),
            worktree_root="V:/forge-nightly/worktrees",
            now_local=now_night,
        )
        self.assertTrue(gate.ok)
        self.assertTrue(gate.local_gpu_allowed)
        self.assertFalse(gate.preempt_required)
        self.assertTrue(gate.worktree_root_ok)
        self.assertTrue(gate.within_window)

    def test_unreachable_or_present_desk_fails_closed(self) -> None:
        unreachable = classify_desk_presence_payload(None)
        self.assertFalse(unreachable.reachable)
        self.assertEqual(unreachable.normalized_state, "PRESENT")

        present = classify_desk_presence_payload(
            {
                "ok": True,
                "proximity_state": "present",
                "sleep_mode": False,
                "displays_asleep": False,
                "screen_locked": False,
                "paused": False,
                "idle_sec": 2.0,
            }
        )
        self.assertEqual(present.normalized_state, "PRESENT")

        paused_sleep = classify_desk_presence_payload(
            {
                "ok": True,
                "proximity_state": "sleep_mode",
                "sleep_mode": True,
                "paused": True,
            }
        )
        self.assertEqual(paused_sleep.normalized_state, "PRESENT")

        now_night = dt.datetime(2026, 12, 18, 2, 15, tzinfo=dt.timezone.utc)
        gate = evaluate_sidecar_gate(
            desk=unreachable,
            gpu=_cool_gpu(),
            worktree_root="V:/forge-nightly/worktrees",
            now_local=now_night,
        )
        self.assertFalse(gate.local_gpu_allowed)
        self.assertTrue(gate.preempt_required)

    def test_phone_sleep_mode_and_bedside_wireless_dock_qualification(self) -> None:
        # Bedside wireless charger next to desk reports present_at_desk + wireless_docked,
        # yet phone sleep_mode_flag MUST override to AWAY and request mute+display-off sync if unquiet.
        bedside_sleep_unquiet = classify_desk_presence_payload(
            {
                "ok": True,
                "proximity_state": "present_at_desk",
                "sleep_mode": False,
                "sleep_mode_from_remote": False,
                "audio_muted": False,
                "displays_asleep": False,
                "screen_locked": False,
                "paused": False,
                "idle_sec": 120.0,
                "pixel": {
                    "wireless_docked": True,
                    "sleep_mode_flag": True,
                },
            }
        )
        self.assertEqual(bedside_sleep_unquiet.normalized_state, "AWAY")
        self.assertTrue(bedside_sleep_unquiet.sleep_mode)
        self.assertTrue(bedside_sleep_unquiet.pixel_sleep_mode_flag)
        self.assertTrue(bedside_sleep_unquiet.wireless_docked)
        self.assertEqual(bedside_sleep_unquiet.qualification, "phone_sleep_mode")
        self.assertTrue(bedside_sleep_unquiet.require_bedtime_quiet_sync)

        # Once muted + displays off in sleep_mode, quiet sync is already satisfied.
        bedside_sleep_quiet = classify_desk_presence_payload(
            {
                "ok": True,
                "proximity_state": "present_at_desk",
                "sleep_mode": True,
                "audio_muted": True,
                "displays_asleep": True,
                "screen_locked": False,
                "paused": False,
                "pixel": {"wireless_docked": True, "sleep_mode_flag": True},
            }
        )
        self.assertEqual(bedside_sleep_quiet.normalized_state, "AWAY")
        self.assertFalse(bedside_sleep_quiet.require_bedtime_quiet_sync)

        # Bedside charger with monitors already asleep overrides present_at_desk -> AWAY.
        bedside_screens_off = classify_desk_presence_payload(
            {
                "ok": True,
                "proximity_state": "present_at_desk",
                "sleep_mode": False,
                "displays_asleep": True,
                "screen_locked": False,
                "paused": False,
                "pixel": {"wireless_docked": True, "sleep_mode_flag": False},
            }
        )
        self.assertEqual(bedside_screens_off.normalized_state, "AWAY")
        self.assertEqual(bedside_screens_off.qualification, "displays_off_or_locked")

        # Phone on charger while desk monitors are awake/unlocked and sleep_mode=False stays fail-closed PRESENT.
        docked_active_desk = classify_desk_presence_payload(
            {
                "ok": True,
                "proximity_state": "present_at_desk",
                "sleep_mode": False,
                "displays_asleep": False,
                "screen_locked": False,
                "paused": False,
                "pixel": {"wireless_docked": True, "sleep_mode_flag": False},
            }
        )
        self.assertEqual(docked_active_desk.normalized_state, "PRESENT")
        self.assertEqual(docked_active_desk.qualification, "active_desk_screen_on_docked")

    def test_gpu_thermal_ceiling_and_foreign_vram_preempt(self) -> None:
        now_night = dt.datetime(2026, 12, 18, 3, 0, tzinfo=dt.timezone.utc)
        hot_gpu = LocalGpuSnapshot(
            available=True,
            gpu_name="RTX 5090 Laptop GPU",
            used_vram_mib=8000.0,
            total_vram_mib=24463.0,
            temp_c=MAX_SAFE_GPU_TEMP_C + 1.0,
            power_w=175.0,
            foreign_compute_vram_mib=0.0,
        )
        gate_hot = evaluate_sidecar_gate(
            desk=_away_desk(),
            gpu=hot_gpu,
            worktree_root="V:/forge-nightly/worktrees",
            now_local=now_night,
        )
        self.assertFalse(gate_hot.local_gpu_allowed)
        self.assertTrue(gate_hot.preempt_required)
        self.assertTrue(any("gpu_thermal_ceiling_exceeded" in r for r in gate_hot.reasons))

        busy_gpu = LocalGpuSnapshot(
            available=True,
            gpu_name="RTX 5090 Laptop GPU",
            used_vram_mib=6000.0,
            total_vram_mib=24463.0,
            temp_c=58.0,
            power_w=60.0,
            foreign_compute_vram_mib=2048.0,
        )
        gate_busy = evaluate_sidecar_gate(
            desk=_away_desk(),
            gpu=busy_gpu,
            worktree_root="V:/forge-nightly/worktrees",
            now_local=now_night,
        )
        self.assertFalse(gate_busy.local_gpu_allowed)
        self.assertTrue(gate_busy.preempt_required)

    def test_worktree_confinement_blocks_traversal_and_live_checkouts(self) -> None:
        ok, _ = validate_isolated_worktree_root("V:/forge-nightly/worktrees")
        self.assertTrue(ok)

        bad_traversal, reason_t = validate_isolated_worktree_root("V:/forge-nightly/../Projects/physproof-forge")
        self.assertFalse(bad_traversal)
        self.assertIn("traversal", reason_t)

        bad_live, reason_l = validate_isolated_worktree_root("D:/Projects/physproof-forge")
        self.assertFalse(bad_live)
        self.assertIn("live_checkout", reason_l)

        bad_generic, _ = validate_isolated_worktree_root("V:/random-dir")
        self.assertFalse(bad_generic)

    def test_daytime_outside_window_blocked_by_default(self) -> None:
        now_day = dt.datetime(2026, 12, 17, 14, 0, tzinfo=dt.timezone.utc)
        self.assertFalse(is_within_overnight_window(now_day))
        gate = evaluate_sidecar_gate(
            desk=_away_desk(),
            gpu=_cool_gpu(),
            worktree_root="V:/forge-nightly/worktrees",
            now_local=now_day,
            allow_outside_window=False,
        )
        self.assertFalse(gate.ok)
        self.assertFalse(gate.local_gpu_allowed)

    def test_sub_two_second_preemption_on_present_transition(self) -> None:
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"])
        calls = {"n": 0}

        def _poll() -> tuple[DeskPresenceSnapshot, LocalGpuSnapshot]:
            calls["n"] += 1
            if calls["n"] >= 2:
                return (
                    classify_desk_presence_payload({"ok": True, "proximity_state": "present"}),
                    _cool_gpu(),
                )
            return (_away_desk(), _cool_gpu())

        res = watch_child_with_preemption(proc, poll_fn=_poll, poll_interval_s=0.1, max_runtime_s=10.0)
        self.assertTrue(res["preempted"])
        self.assertIn("desk_presence_preempt", res["preempt_reason"])
        self.assertLess(res["elapsed_s"], 2.0)

    def test_sidecar_report_zero_pii_and_unarmed_default_fails_closed(self) -> None:
        now_night = dt.datetime(2026, 12, 18, 2, 30, tzinfo=dt.timezone.utc)
        unarmed = build_sidecar_report(
            desk=_away_desk(),
            gpu=_cool_gpu(),
            slots=_sample_slots(),
            worktree_root="V:/forge-nightly/worktrees",
            now_local=now_night,
            armed_by_human=False,
        )
        self.assertFalse(unarmed["ready_to_execute"])
        self.assertFalse(unarmed["autonomous_rsi_default_enabled"])
        self.assertEqual(unarmed["kernel_authority"], 0)

        armed = build_sidecar_report(
            desk=_away_desk(),
            gpu=_cool_gpu(),
            slots=_sample_slots(),
            worktree_root="V:/forge-nightly/worktrees",
            now_local=now_night,
            armed_by_human=True,
        )
        self.assertTrue(armed["ready_to_execute"])
        self.assertEqual(len(armed["tri_ultra_pools"]), 3)
        serialized = json.dumps(armed)
        self.assertNotIn("C:\\Users", serialized)

    def test_sim_ledger_cross_session_persistence_island_reset_and_receipt_sha(self) -> None:
        from pathlib import Path
        import tempfile
        from campaigns.overnight_sidecar import (
            ISLAND_RESET_EPISODE_INTERVAL,
            load_or_init_sidecar_sim_ledger,
            maybe_island_reset_sim_ledger,
        )
        from guards.model_policy import ModelPolicyViolationError
        from guards.pple_receipt import (
            build_wave2_class_c_receipt,
            validate_wave2_class_c_receipt,
        )

        now_night = dt.datetime(2026, 12, 18, 2, 30, tzinfo=dt.timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            sim_path = Path(td) / "sim_ledger.json"
            sim1, meta1 = load_or_init_sidecar_sim_ledger(sim_path, policy_model="Gemini Neon (High)")
            self.assertFalse(meta1["loaded_existing"])
            sha1 = sim1.save(sim_path)

            rep = build_sidecar_report(
                desk=_away_desk(),
                gpu=_cool_gpu(),
                slots=_sample_slots(),
                worktree_root="V:/forge-nightly/worktrees",
                now_local=now_night,
                armed_by_human=False,
                sim_ledger_path=sim_path,
                policy_model="Gemini Neon (XHigh)",
            )
            self.assertFalse(rep["autonomous_rsi_default_enabled"])
            self.assertEqual(rep["policy_model"], "Gemini Neon (XHigh)")
            self.assertTrue(rep["sim_memory"]["loaded_existing"])
            self.assertEqual(len(rep["sim_ledger_sha256"]), 64)

            # 25-episode island reset triggers carry_forward
            self.assertFalse(maybe_island_reset_sim_ledger(sim1, episode_count=10))
            self.assertTrue(maybe_island_reset_sim_ledger(sim1, episode_count=ISLAND_RESET_EPISODE_INTERVAL))
            self.assertIsNotNone(sim1.carried_from)

            # Banned model rejected fail-closed
            with self.assertRaises(ModelPolicyViolationError):
                build_sidecar_report(
                    desk=_away_desk(),
                    gpu=_cool_gpu(),
                    slots=_sample_slots(),
                    worktree_root="V:/forge-nightly/worktrees",
                    now_local=now_night,
                    policy_model="flash",
                )

            # Class-C JSON receipt accepts optional sim_ledger_sha256 cleanly and rejects bad hex
            rcpt = build_wave2_class_c_receipt(
                theory_id="sim_test_v1",
                lean_module="PhysProof.Targets.TheoryCerts.SimTest.Cert",
                lean_cert_sha256="a" * 64,
                nanoda_wasm_report={"ok": True},
                empirical_summary={"delta_chi2": 0.0},
                negative_controls={"mutants_killed": 2},
                pple_bin_sha256="b" * 64,
                pple_chain_tip_sha256="c" * 64,
                trial_count_cumulative=1,
                sim_ledger_sha256=sha1,
            )
            ok_r, errs_r = validate_wave2_class_c_receipt(rcpt)
            self.assertTrue(ok_r, errs_r)
            self.assertEqual(rcpt["sim_ledger_sha256"], sha1)
            with self.assertRaises(ValueError):
                build_wave2_class_c_receipt(
                    theory_id="sim_test_v1",
                    lean_module="PhysProof.Targets.TheoryCerts.SimTest.Cert",
                    lean_cert_sha256="a" * 64,
                    nanoda_wasm_report={"ok": True},
                    empirical_summary={"delta_chi2": 0.0},
                    negative_controls={"mutants_killed": 2},
                    pple_bin_sha256="b" * 64,
                    pple_chain_tip_sha256="c" * 64,
                    trial_count_cumulative=1,
                    sim_ledger_sha256="not-a-sha256",
                )


if __name__ == "__main__":
    unittest.main()
