"""Sample slots, desk states and GPU state shared by the tests of the overnight runners."""
from __future__ import annotations

from campaigns.fleet_arbiter import SlotPoolState
from campaigns.overnight_sidecar import (
    DeskPresenceSnapshot,
    LocalGpuSnapshot,
    classify_desk_presence_payload,
)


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
