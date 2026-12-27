"""An unknown GPU state must never let a local GPU job start or go on."""
from __future__ import annotations

import datetime as dt
import subprocess
import sys
import unittest
from unittest import mock

from campaigns import overnight_sidecar as sidecar
from tests.overnight_fixtures import _away_desk, _cool_gpu, _sample_slots

NIGHT = dt.datetime(2026, 12, 18, 2, 30, tzinfo=dt.timezone.utc)


def _probe(gpu_line: str, apps: str = "", *, apps_code: int = 0, ignore_pids=()):
    def run(cmd, **_kwargs):
        if "--query-compute-apps=pid,used_gpu_memory" in cmd:
            return subprocess.CompletedProcess(cmd, apps_code, apps, "")
        return subprocess.CompletedProcess(cmd, 0 if gpu_line else 9, gpu_line, "")

    with mock.patch.object(sidecar.shutil, "which", return_value="nvidia-smi"), mock.patch.object(
        sidecar.subprocess, "run", side_effect=run
    ):
        return sidecar.probe_local_gpu(ignore_pids=ignore_pids)


def _gate(gpu):
    return sidecar.evaluate_sidecar_gate(
        desk=_away_desk(), gpu=gpu, worktree_root="V:/forge-nightly/worktrees", now_local=NIGHT
    )


class TestUnknownGpuState(unittest.TestCase):
    def test_readable_idle_gpu_is_allowed(self) -> None:
        self.assertTrue(_gate(_probe("RTX, 300, 24463, 45, 20\n")).local_gpu_allowed)

    def test_failed_probe_blocks(self) -> None:
        for gpu in (
            _probe(""),
            _probe("RTX, 300, 24463, [N/A], 20\n"),
            _probe("RTX, [N/A], 24463, 45, 20\n"),
            _probe("RTX, 300, 24463, 45, 20\n", apps_code=9),
        ):
            with self.subTest(gpu=gpu):
                gate = _gate(gpu)
                self.assertFalse(gate.local_gpu_allowed)
                self.assertTrue(gate.preempt_required)
                self.assertIn("gpu_telemetry_unavailable", gate.reasons)

    def test_unreported_process_memory_counts_as_all_memory_in_use(self) -> None:
        gpu = _probe("RTX, 9216, 24463, 45, [N/A]\n", "4242, [N/A]\n")
        self.assertEqual(gpu.foreign_compute_vram_mib, 9216.0)
        self.assertFalse(_gate(gpu).local_gpu_allowed)

    def test_failed_probe_stops_a_running_job(self) -> None:
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"])
        res = sidecar.watch_child_with_preemption(proc, poll_fn=lambda: (_away_desk(), _probe("")), max_runtime_s=1.0)
        self.assertEqual(res["preempt_reason"], "gpu_telemetry_unavailable")

    def test_own_job_is_not_foreign(self) -> None:
        """The supervisor counted the memory of its own job as foreign and stopped it."""
        asked: list[tuple[int, ...]] = []

        def probe(*, ignore_pids=()):
            asked.append(tuple(ignore_pids))
            return _cool_gpu()

        started: list[int] = []
        real_popen = subprocess.Popen

        def popen(cmd, **kwargs):
            proc = real_popen(cmd, **kwargs)
            started.append(proc.pid)
            return proc

        with mock.patch.object(sidecar, "probe_local_gpu", side_effect=probe), mock.patch.object(
            sidecar, "probe_desk_presence", side_effect=_away_desk
        ), mock.patch.object(sidecar.subprocess, "Popen", side_effect=popen):
            sidecar.execute_bounded_night_shift(
                desk=_away_desk(),
                gpu=_cool_gpu(),
                slots=_sample_slots(),
                worktree_root="V:/forge-nightly/worktrees",
                now_local=NIGHT,
                armed_by_human=True,
                execute_requested=True,
                crypto_vectors=64,
                local_gpu_cmd=[sys.executable, "-c", "import time; time.sleep(0.3)"],
            )
        self.assertEqual(len(started), 1)
        self.assertEqual(set(asked), {(started[0],)})


if __name__ == "__main__":
    unittest.main()
