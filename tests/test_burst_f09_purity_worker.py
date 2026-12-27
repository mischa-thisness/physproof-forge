"""Purity graduation worker: who gets rejected, what is pushed, and what stops a run early."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from campaigns import purity_graduation_worker as worker
from campaigns.fleet_arbiter import SlotPoolState
from tests.test_purity_graduation_worker import _git, _make_mini_physproof

BAD = "PhysProof/Foundations/Complexity/LogspaceBridge.lean"
BAD_MODULE = "PhysProof.Foundations.Complexity.LogspaceBridge"
BRANCH = "nightly/purity-graduation"


class TestVerdicts(unittest.TestCase):
    def _run(self, root: Path, colab_fn, *, batch_size: int = 3):
        src_repo, cache = root / "src" / "PhysProof", root / "rejected.json"
        for name in ("check_lean_hygiene.py", "physproof-colab.py"):
            (root / name).write_text("# stub\n", encoding="utf-8")
        _make_mini_physproof(src_repo)
        calls: list[list[str]] = []

        def runner(cmd: list[str], **kw: object) -> subprocess.CompletedProcess[str]:
            if cmd[0] == "git":
                return subprocess.run(cmd, **kw)  # type: ignore[arg-type]
            if cmd[0] == "bitflux-colab":
                return subprocess.CompletedProcess(cmd, 0, stdout="[colab] No active sessions found on server.\n", stderr="")
            if "check_lean_hygiene.py" in " ".join(cmd):
                return subprocess.CompletedProcess(cmd, 0, stdout="0 violations\n", stderr="")
            calls.append(list(cmd))
            rc, out = colab_fn(cmd)
            return subprocess.CompletedProcess(cmd, rc, stdout="", stderr=out)

        report = worker.run_purity_graduation(
            source_repo=src_repo,
            worktree_dir=root / "worktrees" / "PhysProof",
            hygiene_script=root / "check_lean_hygiene.py",
            colab_script=root / "physproof-colab.py",
            rejected_cache_path=cache,
            batch_size=batch_size,
            allow_co_graduation=False,
            execute=True,
            runner_fn=runner,
            slots_probe_fn=lambda: [
                SlotPoolState(slot="u1", authenticated=True, balance_cu=4984.52),
                SlotPoolState(slot="u2", authenticated=True, balance_cu=2497.85),
                SlotPoolState(slot="u3", authenticated=True, balance_cu=2499.88),
            ],
            desk_probe_fn=lambda _u: None,
        )
        cached = json.loads(cache.read_text(encoding="utf-8"))["entries"] if cache.exists() else {}
        return report, cached, calls

    def test_error_in_another_file_rejects_no_edited_module(self) -> None:
        def colab(cmd: list[str]) -> tuple[int, str]:
            return (1, "error: PhysProof/Other/Broken.lean:4:2: unsolved goals\n") if "build" in cmd else (0, "ok")

        for batch_size in (1, 3):
            with self.subTest(batch_size=batch_size), tempfile.TemporaryDirectory() as td:
                report, cached, _ = self._run(Path(td), colab, batch_size=batch_size)
                self.assertEqual(report["status"], "COLAB_UNVERIFIED")
                self.assertEqual(report["rejected_modules"], [])
                self.assertEqual(len(report["unverified_modules"]), batch_size)
                self.assertEqual(cached, {})
                # Starting again would pay for the same failing build.
                self.assertEqual(worker.exit_code(report, execute=True), worker.EXIT_DO_NOT_RETRY)

    def test_final_build_rejects_only_the_file_with_the_error(self) -> None:
        def colab(cmd: list[str]) -> tuple[int, str]:
            return (1, f"error: {BAD}:9:0: nope\n") if "build" in cmd else (0, "ok")

        with tempfile.TemporaryDirectory() as td:
            report, cached, _ = self._run(Path(td), colab)
        self.assertEqual([r["module"] for r in report["rejected_modules"]], [BAD_MODULE])
        self.assertEqual(list(cached), [BAD])
        self.assertEqual(len(report["unverified_modules"]), 2)

    def test_module_whose_check_times_out_is_reported_as_not_checked(self) -> None:
        def colab(cmd: list[str]) -> tuple[int, str]:
            if "check" in cmd and cmd[-1] == BAD:
                raise subprocess.TimeoutExpired(cmd, 900)
            if "build" in cmd and BAD_MODULE in cmd:
                return 1, f"error: {BAD}:9:0: nope\n"
            return 0, "ok"

        with tempfile.TemporaryDirectory() as td:
            report, cached, _ = self._run(Path(td), colab)
        self.assertEqual(
            [(r["module"], r["reason"]) for r in report["unverified_modules"]],
            [(BAD_MODULE, "not_checked:check_timeout")],
        )
        self.assertEqual(cached, {})
        self.assertIn(BAD_MODULE, worker.render_morning_digest_markdown(report))

    def test_cone_over_the_vma_ceiling_stops_the_run_before_colab(self) -> None:
        real = worker.check_vma_preflight_ceiling
        with tempfile.TemporaryDirectory() as td, mock.patch.object(
            worker, "check_vma_preflight_ceiling", lambda modules, targets: real(modules, targets, ceiling=1)
        ):
            report, _, calls = self._run(Path(td), lambda _cmd: (0, "ok"))
        self.assertEqual(report["status"], "BLOCKED_BY_PREFLIGHT_GATE")
        self.assertTrue(report["preflight_gate"]["modules_over_vma_ceiling"])
        self.assertEqual(calls, [])
        self.assertEqual(worker.exit_code(report, execute=True), worker.EXIT_DO_NOT_RETRY)

    def test_newly_sealed_module_without_lint_stops_the_run_before_colab(self) -> None:
        real = worker.transform_lean_assert_no_sorry

        def sealing(text: str, **kwargs: object) -> worker.TransformResult:
            res = real(text, **kwargs)  # type: ignore[arg-type]
            return dataclasses.replace(res, new_text="module\n\n" + res.new_text)

        with tempfile.TemporaryDirectory() as td, mock.patch.object(worker, "transform_lean_assert_no_sorry", sealing):
            report, _, calls = self._run(Path(td), lambda _cmd: (0, "ok"))
        self.assertEqual(report["status"], "BLOCKED_BY_PREFLIGHT_GATE")
        self.assertTrue(report["preflight_gate"]["module_sealing"]["missing_infile_lint"])
        self.assertEqual(calls, [])


class TestDeduplication(unittest.TestCase):
    def _transform(self, body: str) -> worker.TransformResult:
        return worker.transform_lean_assert_no_sorry("import Mathlib.Util.AssertNoSorry\n\n" + body)

    def test_same_name_in_two_namespaces_keeps_both_guards(self) -> None:
        res = self._transform(
            "namespace A\nassert_no_sorry main\nend A\n\nnamespace B\nassert_no_sorry main\nend B\n"
        )
        self.assertEqual(res.upgraded_theorems, ("main", "main"))
        self.assertEqual(res.deduplicated_theorems, ())

    def test_sections_do_not_change_the_namespace(self) -> None:
        res = self._transform(
            "namespace A.B\nnoncomputable section\nassert_no_sorry main\nend\n"
            "section S\nassert_no_sorry main\nend S\nend A.B\nassert_no_sorry main\n"
        )
        self.assertEqual(res.upgraded_theorems, ("main", "main"))
        self.assertEqual(res.deduplicated_theorems, ("main",))


class TestNightlyPush(unittest.TestCase):
    def test_commit_of_somebody_else_is_not_overwritten(self) -> None:
        def git(repo: Path, *args: str) -> str:
            return subprocess.check_output(["git", "-C", str(repo), *args], text=True, stderr=subprocess.DEVNULL).strip()

        def commit(repo: Path, name: str) -> None:
            (repo / name).write_text(name, encoding="utf-8")
            git(repo, "add", name)
            git(repo, "-c", "user.name=T", "-c", "user.email=t@example.invalid", "commit", "-m", name)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bare, src, wt, other = root / "m.git", root / "src" / "PhysProof", root / "wt", root / "other"
            _make_mini_physproof(src)
            subprocess.run(["git", "init", "--bare", str(bare)], check=True, capture_output=True)
            _git(src, "remote", "add", "zima", str(bare))
            subprocess.run(["git", "clone", str(src), str(wt)], check=True, capture_output=True)
            git(wt, "checkout", "-b", BRANCH)

            def push() -> dict[str, object]:
                return worker.push_nightly_branch(worktree_dir=wt, source_repo=src, branch=BRANCH, remote="zima")

            commit(wt, "one")
            self.assertTrue(push()["ok"])
            # Rewriting our own nightly commit, as the nightly rebase does, still works.
            git(wt, "reset", "--hard", "HEAD~1")
            commit(wt, "two")
            self.assertTrue(push()["ok"])

            subprocess.run(["git", "clone", "-b", BRANCH, str(bare), str(other)], check=True, capture_output=True)
            commit(other, "theirs")
            git(other, "push", "origin", BRANCH)
            theirs = git(other, "rev-parse", "HEAD")
            commit(wt, "three")
            res = push()
            self.assertFalse(res["ok"])
            self.assertIn("stale info", str(res["detail"]))
            self.assertEqual(git(bare, "rev-parse", BRANCH), theirs)


if __name__ == "__main__":
    unittest.main()
