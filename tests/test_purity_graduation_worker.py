#!/usr/bin/env python3
"""Unit tests for campaigns/purity_graduation_worker.py (pure stdlib, zero PII)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from campaigns.fleet_arbiter import SlotPoolState
from campaigns.overnight_sidecar import DeskPresenceSnapshot
from campaigns.purity_graduation_worker import (
    GraduationCandidate,
    LINUX_VMA_PREFLIGHT_CEILING,
    ModuleInfo,
    PurityGraduationError,
    _collect_build_targets,
    _scrub_public_text,
    _validate_isolated_worktree,
    _validate_session_name,
    check_cu_floor,
    check_module_sealing_preflight,
    check_vma_preflight_ceiling,
    compute_frontier_metrics,
    render_morning_digest_markdown,
    run_hygiene_gate,
    run_purity_graduation,
    scan_physproof_graph,
    select_graduation_batch,
    transform_lean_assert_no_sorry,
)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _make_mini_physproof(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Mischa")
    _git(repo, "config", "user.email", "360525990+mischa-thisness@users.noreply.github.com")

    (repo / "PhysProof.lean").write_text("import PhysProof.All\n", encoding="utf-8")
    (repo / "PhysProof" / "Util").mkdir(parents=True, exist_ok=True)
    (repo / "PhysProof" / "Util" / "AssertPureKernel.lean").write_text(
        "import Lean.Elab.Command\n\n/-! Pure Kernel — Assertion helpers. -/\n",
        encoding="utf-8",
    )

    it_dir = repo / "PhysProof" / "Foundations" / "ItFromBit"
    it_dir.mkdir(parents=True, exist_ok=True)
    (it_dir / "Brainfuck.lean").write_text(
        "import Mathlib.Util.AssertNoSorry\n\n"
        "/-! BF — Small-step semantics. -/\n\n"
        "theorem bf_ok : True := trivial\n"
        "assert_no_sorry bf_ok\n",
        encoding="utf-8",
    )
    (it_dir / "Interpreter.lean").write_text(
        "import PhysProof.Foundations.ItFromBit.Brainfuck\n"
        "import PhysProof.Util.AssertPureKernel\n\n"
        "/-! Interpreter — Fuel-bounded runner. -/\n\n"
        "theorem interp_ok : True := trivial\n"
        "assert_pure_kernel interp_ok\n",
        encoding="utf-8",
    )
    (it_dir / "RegisterMachine.lean").write_text(
        "import PhysProof.Foundations.ItFromBit.Brainfuck\n"
        "import PhysProof.Foundations.ItFromBit.Interpreter\n"
        "import Mathlib.Util.AssertNoSorry\n\n"
        "/-! Register Machine — Minsky model. -/\n\n"
        "theorem rm_ok : True := trivial\n",
        encoding="utf-8",
    )

    # An OAI bridge (Tier 2: zero Mathlib once AssertNoSorry removed, but still imports OAI.*).
    cx_dir = repo / "PhysProof" / "Foundations" / "Complexity"
    cx_dir.mkdir(parents=True, exist_ok=True)
    (cx_dir / "LogspaceBridge.lean").write_text(
        "import Mathlib.Util.AssertNoSorry\n"
        "import OAI.Computability.Logspace.Equality\n"
        "import PhysProof.Util.AssertPureKernel\n\n"
        "/-! Logspace — Bridge. -/\n\n"
        "theorem log_ok : True := trivial\n"
        "assert_no_sorry log_ok\n"
        "assert_pure_kernel log_ok\n",
        encoding="utf-8",
    )

    # A module whose reverse dependent relies transitively on AssertNoSorry without importing it.
    bad_dir = repo / "PhysProof" / "Foundations" / "Unsafe"
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "Leaf.lean").write_text(
        "import Mathlib.Util.AssertNoSorry\n\n"
        "/-! Leaf — Unsafe to strip while Child relies transitively. -/\n\n"
        "theorem leaf_ok : True := trivial\n"
        "assert_no_sorry leaf_ok\n",
        encoding="utf-8",
    )
    (bad_dir / "Child.lean").write_text(
        "import PhysProof.Foundations.Unsafe.Leaf\n\n"
        "/-! Child — Calls assert_no_sorry without direct import. -/\n\n"
        "theorem child_ok : True := trivial\n"
        "assert_no_sorry child_ok\n",
        encoding="utf-8",
    )

    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init mini physproof")


class TestPurityGraduationWorker(unittest.TestCase):
    def test_transform_single_import_and_upgrade(self) -> None:
        src = (
            "import Mathlib.Util.AssertNoSorry\n\n"
            "/-! Demo — Test. -/\n\n"
            "theorem t : True := trivial\n"
            "assert_no_sorry t\n"
        )
        res = transform_lean_assert_no_sorry(src)
        self.assertTrue(res.changed)
        self.assertIsNone(res.error)
        self.assertEqual(res.upgraded_theorems, ("t",))
        self.assertTrue(res.added_pure_kernel_import)
        self.assertTrue(res.removed_assert_no_sorry_import)
        self.assertIn("import PhysProof.Util.AssertPureKernel\n", res.new_text)
        self.assertNotIn("Mathlib.Util.AssertNoSorry", res.new_text)
        self.assertIn("assert_pure_kernel t\n", res.new_text)

    def test_transform_deduplicates_existing_assert_pure_kernel(self) -> None:
        src = (
            "import Mathlib.Util.AssertNoSorry\n"
            "import PhysProof.Util.AssertPureKernel\n\n"
            "/-! Demo — Dedup. -/\n\n"
            "assert_no_sorry foo\n"
            "assert_pure_kernel foo\n"
            "assert_no_sorry bar\n"
        )
        res = transform_lean_assert_no_sorry(src)
        self.assertTrue(res.changed)
        self.assertEqual(res.deduplicated_theorems, ("foo",))
        self.assertEqual(res.upgraded_theorems, ("bar",))
        self.assertEqual(res.new_text.count("assert_pure_kernel foo"), 1)
        self.assertEqual(res.new_text.count("assert_pure_kernel bar"), 1)
        self.assertFalse(res.added_pure_kernel_import)

    def test_transform_unused_sole_import_inserts_init(self) -> None:
        src = "import Mathlib.Util.AssertNoSorry\n\n/-! Unused — Test. -/\n\ndef x := 1\n"
        res = transform_lean_assert_no_sorry(src)
        self.assertTrue(res.changed)
        self.assertTrue(res.new_text.startswith("import Init\n"))
        self.assertNotIn("AssertNoSorry", res.new_text)

    def test_transform_module_syntax_uses_public_meta_import(self) -> None:
        src = (
            "module\n\n"
            "public meta import Mathlib.Util.AssertNoSorry\n"
            "public import OAI.Demo\n\n"
            "/-! Mod — Test. -/\n\n"
            "assert_no_sorry thm1\n"
        )
        res = transform_lean_assert_no_sorry(src)
        self.assertTrue(res.changed)
        self.assertIn("public meta import PhysProof.Util.AssertPureKernel\n", res.new_text)
        self.assertIn("assert_pure_kernel thm1\n", res.new_text)

    def test_transform_unparsed_token_fails_closed(self) -> None:
        src = (
            "import Mathlib.Util.AssertNoSorry\n\n"
            "/-! Weird — Multi-arg syntax. -/\n\n"
            "assert_no_sorry foo bar\n"
        )
        res = transform_lean_assert_no_sorry(src)
        self.assertFalse(res.changed)
        self.assertIsNotNone(res.error)

    def test_safety_guards_worktree_session_cu_and_scrub(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "PhysProof"
            p.mkdir()
            with self.assertRaises(PurityGraduationError):
                _validate_isolated_worktree(p, p)
            with self.assertRaises(PurityGraduationError):
                _validate_isolated_worktree(p, p / "sub")

        with self.assertRaises(PurityGraduationError):
            _validate_session_name("physproof")
        with self.assertRaises(PurityGraduationError):
            _validate_session_name("rung2-pi-audit")
        self.assertEqual(_validate_session_name("exp-night-purity-u1"), "exp-night-purity-u1")

        low_slots = [
            SlotPoolState(slot="u1", authenticated=True, balance_cu=3000.0),
            SlotPoolState(slot="u2", authenticated=True, balance_cu=1500.0),
            SlotPoolState(slot="u3", authenticated=True, balance_cu=1500.0),
        ]
        self.assertFalse(check_cu_floor(low_slots)["ok"])

        scrubbed = _scrub_public_text("Bearer secretToken1234567890 user@gmail.com 100.124.145.43")
        self.assertNotIn("secretToken", scrubbed)
        self.assertNotIn("user@gmail.com", scrubbed)
        self.assertNotIn("100.124.145.43", scrubbed)

    def test_selection_prioritizes_tier1_and_skips_unsafe_rdeps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "PhysProof"
            _make_mini_physproof(repo)
            mods = scan_physproof_graph(repo)
            selected, meta = select_graduation_batch(mods, batch_size=5)
            names = [c.module_name for c in selected]
            # Brainfuck & RegisterMachine are Tier 1; LogspaceBridge is Tier 2; Unsafe.Leaf is skipped.
            self.assertEqual(names[:2], [
                "PhysProof.Foundations.ItFromBit.Brainfuck",
                "PhysProof.Foundations.ItFromBit.RegisterMachine",
            ])
            self.assertIn("PhysProof.Foundations.Complexity.LogspaceBridge", names)
            self.assertNotIn("PhysProof.Foundations.Unsafe.Leaf", names)
            self.assertIn("PhysProof.Foundations.ItFromBit.Interpreter", meta["projected_newly_zero_external"])

    def test_end_to_end_execute_with_bisection_and_teardown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_repo = root / "src" / "PhysProof"
            wt_dir = root / "worktrees" / "PhysProof"
            hyg = root / "check_lean_hygiene.py"
            colab = root / "physproof-colab.py"
            rej_cache = root / "rejected.json"
            _make_mini_physproof(src_repo)
            hyg.write_text("# stub\n", encoding="utf-8")
            colab.write_text("# stub\n", encoding="utf-8")

            calls: list[list[str]] = []

            def fake_runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                calls.append(list(cmd))
                if cmd[0] == "git":
                    return subprocess.run(cmd, **kwargs)  # type: ignore[arg-type]
                joined = " ".join(cmd)
                if "check_lean_hygiene.py" in joined:
                    return subprocess.CompletedProcess(cmd, 0, stdout="0 violations\n", stderr="")
                if "physproof-colab.py" in joined:
                    if " stop" in joined:
                        return subprocess.CompletedProcess(cmd, 0, stdout="stopped\n", stderr="")
                    if " check " in joined:
                        # Simulate LogspaceBridge rejected by assert_pure_kernel, others pass.
                        if "LogspaceBridge.lean" in joined:
                            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="assert_pure_kernel failed: custom axiom\n")
                        return subprocess.CompletedProcess(cmd, 0, stdout="check OK\n", stderr="")
                    if " build " in joined:
                        # First full batch build fails because LogspaceBridge is included; subset build passes.
                        if "PhysProof.Foundations.Complexity.LogspaceBridge" in cmd:
                            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="build failed on LogspaceBridge\n")
                        return subprocess.CompletedProcess(cmd, 0, stdout="Colab lake build SUCCEEDED\n", stderr="")
                raise AssertionError(f"Unexpected command: {cmd}")

            ok_slots = [
                SlotPoolState(slot="u1", authenticated=True, balance_cu=4984.52),
                SlotPoolState(slot="u2", authenticated=True, balance_cu=2497.85),
                SlotPoolState(slot="u3", authenticated=True, balance_cu=2499.88),
            ]
            ok_desk = DeskPresenceSnapshot(
                reachable=True,
                raw_proximity_state="sleep_mode",
                normalized_state="AWAY",
                screen_locked=False,
                displays_asleep=True,
                paused=False,
                idle_sec=3600.0,
                sleep_mode=True,
                pixel_sleep_mode_flag=False,
                wireless_docked=False,
                audio_muted=True,
                qualification="phone_sleep_mode",
                require_bedtime_quiet_sync=False,
            )

            report = run_purity_graduation(
                source_repo=src_repo,
                worktree_dir=wt_dir,
                hygiene_script=hyg,
                colab_script=colab,
                rejected_cache_path=rej_cache,
                batch_size=3,
                execute=True,
                emit_telemetry=False,
                runner_fn=fake_runner,
                slots_probe_fn=lambda: ok_slots,
                desk_probe_fn=lambda _u: ok_desk,
            )

            self.assertEqual(report["status"], "VERIFIED_AND_COMMITTED")
            self.assertTrue(report["kernel_verified"])
            self.assertFalse(report["pushed_to_main"])
            self.assertFalse(report["source_repo_mutated"])
            self.assertTrue(report["colab_verification"]["colab_stopped"])
            self.assertTrue(report["colab_verification"]["bisected"])
            self.assertIn("wake_lock_held", report["colab_verification"])
            self.assertEqual(
                report["verified_modules"],
                [
                    "PhysProof.Foundations.ItFromBit.Brainfuck",
                    "PhysProof.Foundations.ItFromBit.RegisterMachine",
                ],
            )
            self.assertEqual(len(report["rejected_modules"]), 1)
            self.assertEqual(
                report["rejected_modules"][0]["module"],
                "PhysProof.Foundations.Complexity.LogspaceBridge",
            )
            self.assertIn("PhysProof.Foundations.ItFromBit.Interpreter", report["newly_zero_external"])
            self.assertIsNotNone(report["commit_sha"])
            # Confirm rejected cache persisted and source_repo remained strictly clean.
            self.assertTrue(rej_cache.is_file())
            cache_doc = json.loads(rej_cache.read_text(encoding="utf-8"))
            self.assertIn("PhysProof/Foundations/Complexity/LogspaceBridge.lean", cache_doc["entries"])
            src_status = subprocess.check_output(["git", "-C", str(src_repo), "status", "--porcelain"], text=True)
            self.assertEqual(src_status.strip(), "")
            md = render_morning_digest_markdown(report)
            self.assertIn("VERIFIED_AND_COMMITTED", md)
            self.assertIn("PhysProof.Foundations.ItFromBit.Brainfuck", md)

    def test_vma_preflight_ceiling_and_module_sealing_gates(self) -> None:
        class _Mod:
            def __init__(self, deps: tuple[str, ...]) -> None:
                self.direct_imports = deps

        mods = {
            "PhysProof.A": _Mod(("PhysProof.B", "Mathlib.Tactic")),
            "PhysProof.B": _Mod(()),
        }
        ok_vma = check_vma_preflight_ceiling(mods, ["PhysProof.A"], external_baseline_modules=8_000)
        self.assertTrue(ok_vma["ok"], ok_vma)
        self.assertEqual(ok_vma["ceiling"], LINUX_VMA_PREFLIGHT_CEILING)
        self.assertLessEqual(ok_vma["estimated_vmas"], LINUX_VMA_PREFLIGHT_CEILING)

        bad_vma = check_vma_preflight_ceiling(mods, ["PhysProof.A"], external_baseline_modules=11_500)
        self.assertFalse(bad_vma["ok"], bad_vma)
        self.assertGreater(bad_vma["estimated_vmas"], LINUX_VMA_PREFLIGHT_CEILING)

        with tempfile.TemporaryDirectory() as td:
            wt = Path(td)
            (wt / "PhysProof").mkdir()
            sealed_no_lint = wt / "PhysProof" / "SealedNoLint.lean"
            sealed_no_lint.write_text("module\npublic import Init\n/-! T — S. -/\n", encoding="utf-8")
            sealed_ok = wt / "PhysProof" / "SealedOk.lean"
            sealed_ok.write_text("module\npublic import Init\n/-! T — S. -/\n#lint only vacuousDecl in PhysProof\n", encoding="utf-8")

            res_missing = check_module_sealing_preflight(wt, ["PhysProof/SealedNoLint.lean"], vendor_audit_passed=False)
            self.assertFalse(res_missing["ok"])
            self.assertTrue(any("tier4_module_sealing_requires_vendor_audit" in e for e in res_missing["errors"]))
            self.assertTrue(any("tier4_module_missing_infile_lint" in e for e in res_missing["errors"]))

            res_ok = check_module_sealing_preflight(wt, ["PhysProof/SealedOk.lean"], vendor_audit_passed=True)
            self.assertTrue(res_ok["ok"], res_ok)

            seen_cmds: list[list[str]] = []
            hyg = wt / "hyg.py"
            hyg.write_text("print('ok')\n", encoding="utf-8")
            def _cap(cmd, **_kw):
                seen_cmds.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 0, "ok", "")
            r_hyg = run_hygiene_gate(
                worktree_dir=wt,
                hygiene_script=hyg,
                changed_rel_paths=["PhysProof/SealedOk.lean"],
                vendor_audit=True,
                runner_fn=_cap,
            )
            self.assertTrue(r_hyg["ok"])
            self.assertIn("--vendor-audit", seen_cmds[0])

    def test_collect_build_targets_filters_umbrella_reverse_deps(self) -> None:
        def _mk_mod(name: str, imports: tuple[str, ...]) -> ModuleInfo:
            return ModuleInfo(
                module_name=name,
                rel_path=name.replace(".", "/") + ".lean",
                sha256="0" * 64,
                is_module_syntax=False,
                direct_imports=imports,
                direct_external=(),
                uses_assert_no_sorry=False,
                uses_assert_pure_kernel=True,
            )

        mods: dict[str, ModuleInfo] = {
            "PhysProof.Bridge": _mk_mod("PhysProof.Bridge", ()),
            "PhysProof.SmallConsumer": _mk_mod("PhysProof.SmallConsumer", ("PhysProof.Bridge",)),
            "PhysProof.Validation.HeadlineScopeLedger": _mk_mod(
                "PhysProof.Validation.HeadlineScopeLedger", ("PhysProof.Bridge",)
            ),
            "PhysProof.Validation.Shards.Wave1Gates": _mk_mod(
                "PhysProof.Validation.Shards.Wave1Gates", ("PhysProof.Bridge",)
            ),
            "PhysProof.WideConsumer": _mk_mod(
                "PhysProof.WideConsumer",
                tuple(f"PhysProof.Dep{i}" for i in range(18)),
            ),
        }
        # Deep cone consumer (> 45 project modules in transitive cone).
        chain_names = [f"PhysProof.Chain{i}" for i in range(50)]
        for idx, cname in enumerate(chain_names):
            nxt = (chain_names[idx + 1],) if idx + 1 < len(chain_names) else ("PhysProof.Bridge",)
            mods[cname] = _mk_mod(cname, nxt)
        mods["PhysProof.DeepConeConsumer"] = _mk_mod("PhysProof.DeepConeConsumer", (chain_names[0],))

        cand = GraduationCandidate(
            module_name="PhysProof.Bridge",
            rel_path="PhysProof/Bridge.lean",
            sha256="0" * 64,
            tier=2,
            tier_label="zero_mathlib_unlock",
            score=200.0,
            unlocked_zero_external=(),
            unlocked_zero_mathlib=("PhysProof.Bridge",),
            direct_reverse_deps=(
                "PhysProof.All",
                "PhysProof.SmallConsumer",
                "PhysProof.Validation.HeadlineScopeLedger",
                "PhysProof.Validation.Shards.Wave1Gates",
                "PhysProof.WideConsumer",
                "PhysProof.DeepConeConsumer",
            ),
            transitive_external_before=(),
            transitive_ml_tc_before=(),
        )

        targets = _collect_build_targets([cand], modules=mods)
        self.assertEqual(targets, ["PhysProof.Bridge", "PhysProof.SmallConsumer"])

    def test_colab_timeout_fails_closed_without_poisoning_rejected_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_repo = root / "src" / "PhysProof"
            wt_dir = root / "worktrees" / "PhysProof"
            hyg = root / "check_lean_hygiene.py"
            colab = root / "physproof-colab.py"
            rej_cache = root / "rejected.json"
            _make_mini_physproof(src_repo)
            hyg.write_text("# stub\n", encoding="utf-8")
            colab.write_text("# stub\n", encoding="utf-8")

            stopped = []

            def timeout_runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                if cmd[0] == "git":
                    return subprocess.run(cmd, **kwargs)  # type: ignore[arg-type]
                joined = " ".join(cmd)
                if "check_lean_hygiene.py" in joined:
                    return subprocess.CompletedProcess(cmd, 0, stdout="0 violations\n", stderr="")
                if "physproof-colab.py" in joined:
                    if " stop" in joined:
                        stopped.append(True)
                        return subprocess.CompletedProcess(cmd, 0, stdout="stopped\n", stderr="")
                    if " build " in joined:
                        raise subprocess.TimeoutExpired(cmd, timeout=2280, output="partial build log")
                raise AssertionError(f"Unexpected command: {cmd}")

            ok_slots = [
                SlotPoolState(slot="u1", authenticated=True, balance_cu=4984.52),
                SlotPoolState(slot="u2", authenticated=True, balance_cu=2497.85),
                SlotPoolState(slot="u3", authenticated=True, balance_cu=2499.88),
            ]
            ok_desk = DeskPresenceSnapshot(
                reachable=True,
                raw_proximity_state="sleep_mode",
                normalized_state="AWAY",
                screen_locked=False,
                displays_asleep=True,
                paused=False,
                idle_sec=3600.0,
                sleep_mode=True,
                pixel_sleep_mode_flag=False,
                wireless_docked=False,
                audio_muted=True,
                qualification="phone_sleep_mode",
                require_bedtime_quiet_sync=False,
            )

            report = run_purity_graduation(
                source_repo=src_repo,
                worktree_dir=wt_dir,
                hygiene_script=hyg,
                colab_script=colab,
                rejected_cache_path=rej_cache,
                batch_size=2,
                execute=True,
                emit_telemetry=False,
                runner_fn=timeout_runner,
                slots_probe_fn=lambda: ok_slots,
                desk_probe_fn=lambda _u: ok_desk,
            )

            self.assertEqual(report["status"], "COLAB_BUILD_TIMEOUT")
            self.assertTrue(report["colab_verification"]["timed_out"])
            self.assertTrue(report["colab_verification"]["colab_stopped"])
            self.assertTrue(stopped)
            self.assertEqual(report["rejected_modules"], [])
            self.assertFalse(rej_cache.exists())
            wt_status = subprocess.check_output(["git", "-C", str(wt_dir), "status", "--porcelain"], text=True)
            self.assertEqual(wt_status.strip(), "")


if __name__ == "__main__":
    unittest.main()
