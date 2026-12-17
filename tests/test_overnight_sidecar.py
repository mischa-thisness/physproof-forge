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


if __name__ == "__main__":
    unittest.main()
