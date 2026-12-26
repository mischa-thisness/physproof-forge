#!/usr/bin/env python3
"""Unit tests for campaigns/purity_graduation_worker.py (pure stdlib, zero PII)."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from campaigns.fleet_arbiter import SlotPoolState
from campaigns.overnight_sidecar import DeskPresenceSnapshot
from campaigns.purity_graduation_worker import (
    EXIT_DO_NOT_RETRY,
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
    evaluate_u1_expiry_drain,
    has_lean_verdict,
    main as worker_main,
    prepare_isolated_worktree,
    render_morning_digest_markdown,
    resolve_colab_slot,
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

    def test_folder_with_files_is_refused_and_left_alone(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src, folder = Path(td) / "PhysProof", Path(td) / "notes"
            _make_mini_physproof(src)
            folder.mkdir()
            (folder / "mine.txt").write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(PurityGraduationError, "already holds files"):
                prepare_isolated_worktree(source_repo=src, worktree_dir=folder)
            self.assertEqual((folder / "mine.txt").read_text(encoding="utf-8"), "keep")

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

    def test_selection_excludes_rsi_immutable_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "PhysProof"
            _make_mini_physproof(repo)
            it_dir = repo / "PhysProof" / "Foundations" / "ItFromBit"
            (it_dir / "GapCorrectness.lean").write_text(
                "import Mathlib.Util.AssertNoSorry\n\n"
                "/-! GapCorrectness — Quarantined under IMMUTABLE_PATHS. -/\n\n"
                "theorem gap_ok : True := trivial\n"
                "assert_no_sorry gap_ok\n",
                encoding="utf-8",
            )
            meta_dir = repo / "PhysProof" / "Foundations" / "Metatheory"
            meta_dir.mkdir(parents=True, exist_ok=True)
            (meta_dir / "TegmarkIPAM.lean").write_text(
                "import Mathlib.Util.AssertNoSorry\n\n"
                "/-! TegmarkIPAM — Quarantined exact immutable path. -/\n\n"
                "theorem ipam_ok : True := trivial\n"
                "assert_no_sorry ipam_ok\n",
                encoding="utf-8",
            )
            val_dir = repo / "PhysProof" / "Validation"
            val_dir.mkdir(parents=True, exist_ok=True)
            (val_dir / "DemoGate.lean").write_text(
                "import Mathlib.Util.AssertNoSorry\n\n"
                "/-! DemoGate — Quarantined prefix path. -/\n\n"
                "theorem gate_ok : True := trivial\n"
                "assert_no_sorry gate_ok\n",
                encoding="utf-8",
            )
            mods = scan_physproof_graph(repo)
            selected, meta = select_graduation_batch(mods, batch_size=10)
            selected_names = {c.module_name for c in selected}
            self.assertNotIn("PhysProof.Foundations.ItFromBit.GapCorrectness", selected_names)
            self.assertNotIn("PhysProof.Foundations.Metatheory.TegmarkIPAM", selected_names)
            self.assertNotIn("PhysProof.Validation.DemoGate", selected_names)
            self.assertIn("PhysProof.Foundations.ItFromBit.Brainfuck", selected_names)
            imm_skips = {
                s["module"] for s in meta["skipped_sample"] if s["reason"] == "immutable_path"
            }
            self.assertTrue(
                {
                    "PhysProof.Foundations.ItFromBit.GapCorrectness",
                    "PhysProof.Foundations.Metatheory.TegmarkIPAM",
                    "PhysProof.Validation.DemoGate",
                }.issubset(imm_skips)
            )

    def test_co_graduation_bundles_transitive_callers_and_respects_immutables(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "PhysProof"
            _make_mini_physproof(repo)
            # Also create a parent whose transitive caller is quarantined under IMMUTABLE_PATHS.
            val_dir = repo / "PhysProof" / "Validation"
            val_dir.mkdir(parents=True, exist_ok=True)
            it_dir = repo / "PhysProof" / "Foundations" / "ItFromBit"
            (it_dir / "BlockedParent.lean").write_text(
                "import Mathlib.Util.AssertNoSorry\n\n"
                "/-! BlockedParent — Caller lives in immutable Validation/. -/\n\n"
                "theorem bp_ok : True := trivial\n"
                "assert_no_sorry bp_ok\n",
                encoding="utf-8",
            )
            (val_dir / "ImmutableCaller.lean").write_text(
                "import PhysProof.Foundations.ItFromBit.BlockedParent\n\n"
                "/-! ImmutableCaller — Calls assert_no_sorry transitively. -/\n\n"
                "theorem ic_ok : True := trivial\n"
                "assert_no_sorry ic_ok\n",
                encoding="utf-8",
            )
            mods = scan_physproof_graph(repo)
            selected, meta = select_graduation_batch(mods, batch_size=6, allow_co_graduation=True)
            by_name = {c.module_name: c for c in selected}
            # Unsafe.Leaf + Unsafe.Child are atomically co-graduated together.
            self.assertIn("PhysProof.Foundations.Unsafe.Leaf", by_name)
            self.assertIn("PhysProof.Foundations.Unsafe.Child", by_name)
            self.assertEqual(by_name["PhysProof.Foundations.Unsafe.Leaf"].required_co_callers, ("PhysProof.Foundations.Unsafe.Child",))
            self.assertEqual(by_name["PhysProof.Foundations.Unsafe.Child"].role, "transitive_caller")
            self.assertEqual(by_name["PhysProof.Foundations.Unsafe.Child"].co_graduated_for, ("PhysProof.Foundations.Unsafe.Leaf",))
            # BlockedParent MUST stay skipped because ImmutableCaller is in IMMUTABLE_PATHS.
            self.assertNotIn("PhysProof.Foundations.ItFromBit.BlockedParent", by_name)
            self.assertNotIn("PhysProof.Validation.ImmutableCaller", by_name)
            self.assertTrue(meta["co_graduation_enabled"])
            self.assertGreaterEqual(meta["co_graduated_callers_selected"], 1)

            # Verify transitive-caller transform upgrades assert_no_sorry and inserts AssertPureKernel.
            child_src = (repo / "PhysProof" / "Foundations" / "Unsafe" / "Child.lean").read_text(encoding="utf-8")
            tr = transform_lean_assert_no_sorry(child_src, allow_transitive_caller=True)
            self.assertTrue(tr.changed)
            self.assertIsNone(tr.error)
            self.assertTrue(tr.added_pure_kernel_import)
            self.assertFalse(tr.removed_assert_no_sorry_import)
            self.assertIn("import PhysProof.Util.AssertPureKernel\n", tr.new_text)
            self.assertIn("assert_pure_kernel child_ok\n", tr.new_text)
            self.assertNotIn("assert_no_sorry child_ok", tr.new_text)

    def test_u1_expiry_drain_mode_activates_only_when_u1_idle_and_expiring(self) -> None:
        expiring_idle = [
            SlotPoolState(slot="u1", authenticated=True, balance_cu=4967.0, expiring_45d_cu=2467.0, days_until_next_expiry=31),
            SlotPoolState(slot="u2", authenticated=True, balance_cu=2486.0),
            SlotPoolState(slot="u3", authenticated=True, balance_cu=2494.0),
        ]
        res_on = evaluate_u1_expiry_drain(
            expiring_idle, requested_slot="auto", base_batch_size=5, cu_gate_ok=True, threshold_cu=500.0, drain_batch_size=12
        )
        self.assertTrue(res_on["active"])
        self.assertEqual(res_on["effective_slot"], "u1")
        self.assertEqual(res_on["effective_batch_size"], 12)

        expiring_busy = [
            SlotPoolState(slot="u1", authenticated=True, balance_cu=4967.0, active_sessions=("physproof-g4",), expiring_45d_cu=2467.0),
            SlotPoolState(slot="u2", authenticated=True, balance_cu=2486.0),
            SlotPoolState(slot="u3", authenticated=True, balance_cu=2494.0),
        ]
        res_busy = evaluate_u1_expiry_drain(
            expiring_busy, requested_slot="auto", base_batch_size=5, cu_gate_ok=True, threshold_cu=500.0, drain_batch_size=12
        )
        self.assertFalse(res_busy["active"])
        self.assertEqual(res_busy["effective_batch_size"], 5)

        low_exp = [
            SlotPoolState(slot="u1", authenticated=True, balance_cu=4967.0, expiring_45d_cu=120.0),
        ]
        res_low = evaluate_u1_expiry_drain(
            low_exp, requested_slot="auto", base_batch_size=5, cu_gate_ok=True, threshold_cu=500.0, drain_batch_size=12
        )
        self.assertFalse(res_low["active"])
        self.assertEqual(res_low["effective_batch_size"], 5)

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
                if cmd[0] == "bitflux-colab":
                    return subprocess.CompletedProcess(cmd, 0, stdout="[colab] No active sessions found on server.\n", stderr="")
                joined = " ".join(cmd)
                if "check_lean_hygiene.py" in joined:
                    return subprocess.CompletedProcess(cmd, 0, stdout="0 violations\n", stderr="")
                if "physproof-colab.py" in joined:
                    if " stop" in joined:
                        return subprocess.CompletedProcess(cmd, 0, stdout="stopped\n", stderr="")
                    if " check " in joined:
                        # Simulate LogspaceBridge rejected by assert_pure_kernel, others pass.
                        if "LogspaceBridge.lean" in joined:
                            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="PhysProof/Foundations/Complexity/LogspaceBridge.lean:9:0: error: assert_pure_kernel failed: custom axiom\n")
                        return subprocess.CompletedProcess(cmd, 0, stdout="check OK\n", stderr="")
                    if " build " in joined:
                        # First full batch build fails because LogspaceBridge is included; subset build passes.
                        if "PhysProof.Foundations.Complexity.LogspaceBridge" in cmd:
                            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="error: PhysProof/Foundations/Complexity/LogspaceBridge.lean:9:0: assert_pure_kernel failed\n")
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
                allow_co_graduation=False,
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
                if cmd[0] == "bitflux-colab":
                    return subprocess.CompletedProcess(cmd, 0, stdout="[colab] No active sessions found on server.\n", stderr="")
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

            # The nightly service must be able to tell this from other failures, because it repeats those.
            with (
                mock.patch("campaigns.purity_graduation_worker.run_purity_graduation", return_value=report),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(worker_main(["--execute"]), EXIT_DO_NOT_RETRY)

    def test_end_to_end_co_graduation_reverts_parent_if_caller_rejected(self) -> None:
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

            def fake_runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                if cmd[0] == "git":
                    return subprocess.run(cmd, **kwargs)  # type: ignore[arg-type]
                if cmd[0] == "bitflux-colab":
                    return subprocess.CompletedProcess(cmd, 0, stdout="[colab] No active sessions found on server.\n", stderr="")
                joined = " ".join(cmd)
                if "check_lean_hygiene.py" in joined:
                    return subprocess.CompletedProcess(cmd, 0, stdout="0 violations\n", stderr="")
                if "physproof-colab.py" in joined:
                    if " stop" in joined:
                        return subprocess.CompletedProcess(cmd, 0, stdout="stopped\n", stderr="")
                    if " check " in joined:
                        if "Unsafe/Child.lean" in joined:
                            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="PhysProof/Foundations/Unsafe/Child.lean:7:0: error: assert_pure_kernel failed\n")
                        return subprocess.CompletedProcess(cmd, 0, stdout="check OK\n", stderr="")
                    if " build " in joined:
                        if "PhysProof.Foundations.Unsafe.Child" in cmd:
                            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="error: PhysProof/Foundations/Unsafe/Child.lean:7:0: assert_pure_kernel failed\n")
                        return subprocess.CompletedProcess(cmd, 0, stdout="Colab lake build SUCCEEDED\n", stderr="")
                raise AssertionError(f"Unexpected command: {cmd}")

            ok_slots = [
                SlotPoolState(slot="u1", authenticated=True, balance_cu=4967.0, expiring_45d_cu=0.0),
                SlotPoolState(slot="u2", authenticated=True, balance_cu=2486.0),
                SlotPoolState(slot="u3", authenticated=True, balance_cu=2494.0),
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
                allow_co_graduation=True,
                execute=True,
                emit_telemetry=False,
                runner_fn=fake_runner,
                slots_probe_fn=lambda: ok_slots,
                desk_probe_fn=lambda _u: ok_desk,
            )

            # Unsafe.Child failed -> Unsafe.Leaf MUST be atomically reverted; Brainfuck commits cleanly.
            self.assertEqual(report["status"], "VERIFIED_AND_COMMITTED")
            self.assertEqual(report["verified_modules"], ["PhysProof.Foundations.ItFromBit.Brainfuck"])
            rej_mods = {r["module"]: r["reason"] for r in report["rejected_modules"]}
            self.assertIn("PhysProof.Foundations.Unsafe.Child", rej_mods)
            self.assertIn("PhysProof.Foundations.Unsafe.Leaf", rej_mods)
            self.assertIn("co_graduated_caller_rejected", rej_mods["PhysProof.Foundations.Unsafe.Leaf"])

    SIGN_IN_ERROR = "[physproof-colab] No authenticated `colab` transport found (neither local nor m-book Peer Mesh).\n"

    def _run_with_colab(self, root: Path, colab_fn, slots=None, **kwargs):
        """Run one execute pass where `colab_fn(cmd)` stands in for physproof-colab. Returns (report, cache, calls)."""
        src_repo = root / "src" / "PhysProof"
        rej_cache = root / "rejected.json"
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

        report = run_purity_graduation(
            source_repo=src_repo,
            worktree_dir=root / "worktrees" / "PhysProof",
            hygiene_script=root / "check_lean_hygiene.py",
            colab_script=root / "physproof-colab.py",
            rejected_cache_path=rej_cache,
            execute=True,
            runner_fn=runner,
            slots_probe_fn=lambda: slots or [
                SlotPoolState(slot="u1", authenticated=True, balance_cu=4984.52),
                SlotPoolState(slot="u2", authenticated=True, balance_cu=2497.85),
                SlotPoolState(slot="u3", authenticated=True, balance_cu=2499.88),
            ],
            desk_probe_fn=lambda _u: None,
            **kwargs,
        )
        wt_status = subprocess.check_output(
            ["git", "-C", str(root / "worktrees" / "PhysProof"), "status", "--porcelain"], text=True
        )
        self.assertEqual(wt_status.strip(), "")
        return report, rej_cache, calls

    def test_colab_outage_is_unverified_and_never_cached_as_rejected(self) -> None:
        for batch_size in (1, 3):
            with self.subTest(batch_size=batch_size), tempfile.TemporaryDirectory() as td:
                report, cache, calls = self._run_with_colab(
                    Path(td), lambda _cmd: (1, self.SIGN_IN_ERROR), batch_size=batch_size, allow_co_graduation=False
                )
                self.assertEqual(report["status"], "COLAB_UNVERIFIED")
                self.assertFalse(report["kernel_verified"])
                self.assertEqual(report["rejected_modules"], [])
                self.assertEqual(len(report["unverified_modules"]), batch_size)
                self.assertFalse(cache.exists())
                # One failed check proves Colab is down; the rest are not tried.
                self.assertLessEqual(sum("check" in c for c in calls), 1)
                self.assertEqual(calls[-1][-1], "stop")
                self.assertIn("Not Checked", render_morning_digest_markdown(report))

    def test_mid_run_outage_keeps_real_rejection_and_retries_the_rest(self) -> None:
        bad = "PhysProof/Foundations/Complexity/LogspaceBridge.lean"

        def colab(cmd: list[str]) -> tuple[int, str]:
            if cmd[-1] == "stop":
                return 0, "stopped"
            if "build" in cmd:
                return 1, f"error: {bad}:9:0: assert_pure_kernel failed\n"
            return (1, f"{bad}:9:0: error: assert_pure_kernel failed\n") if cmd[-1] == bad else (1, "connection reset\n")

        with tempfile.TemporaryDirectory() as td:
            report, cache, _ = self._run_with_colab(Path(td), colab, batch_size=3, allow_co_graduation=False)
            self.assertEqual(report["status"], "COLAB_UNVERIFIED")
            self.assertEqual(list(json.loads(cache.read_text(encoding="utf-8"))["entries"]), [bad])
            self.assertEqual(len(report["unverified_modules"]), 2)

    def test_parent_of_unverified_caller_is_not_cached(self) -> None:
        def colab(cmd: list[str]) -> tuple[int, str]:
            if "check" in cmd and "Unsafe/Child.lean" in cmd[-1]:
                return 1, "error: Lean exited with code 137\n"
            if "build" in cmd and "PhysProof.Foundations.Unsafe.Child" in cmd:
                return 1, "error: Lean exited with code 137\n"
            return 0, "ok"

        with tempfile.TemporaryDirectory() as td:
            report, cache, _ = self._run_with_colab(Path(td), colab, batch_size=3)
            self.assertEqual(report["status"], "VERIFIED_AND_COMMITTED")
            self.assertEqual(report["rejected_modules"], [])
            reasons = {r["module"]: r["reason"] for r in report["unverified_modules"]}
            self.assertIn("co_graduated_caller_unverified", reasons["PhysProof.Foundations.Unsafe.Leaf"])
            self.assertFalse(cache.exists())

    def test_subset_build_outage_is_not_cached(self) -> None:
        bad = "PhysProof/Foundations/Complexity/LogspaceBridge.lean"

        def colab(cmd: list[str]) -> tuple[int, str]:
            if "check" in cmd:
                return (1, f"{bad}:9:0: error: nope\n") if cmd[-1] == bad else (0, "ok")
            if "build" in cmd:
                broken = "PhysProof.Foundations.Complexity.LogspaceBridge" in cmd
                return 1, f"error: {bad}:9:0: nope\n" if broken else "poll error (6): connection reset\n"
            return 0, "stopped"

        with tempfile.TemporaryDirectory() as td:
            report, cache, _ = self._run_with_colab(Path(td), colab, batch_size=3, allow_co_graduation=False)
            self.assertEqual(report["verified_modules"], [])
            self.assertEqual(list(json.loads(cache.read_text(encoding="utf-8"))["entries"]), [bad])

    def test_lean_verdict_accepts_real_errors(self) -> None:
        f = "PhysProof/A/B.lean"
        for line in (
            f"{f}:3:2: error: unknown identifier",
            f"/content/PhysProof/{f}:3:2: error(lean.unknownIdentifier): unknown identifier",
            f"error: {f}:3:2: unsolved goals",
            f"error: ././{f}:3:2: unsolved goals",
        ):
            self.assertTrue(has_lean_verdict("noise\n" + line, f), line)
            self.assertFalse(has_lean_verdict(line, "PhysProof/Other.lean"), line)

    def test_lean_verdict_rejects_infrastructure_failures(self) -> None:
        f = "PhysProof/A/B.lean"
        for line in (
            "",
            self.SIGN_IN_ERROR,
            "error: Lean exited with code 137",
            f"{f}:3:100: warning: This line exceeds the 100 character limit",
            f"{f}:41:0: -- Found 0 errors in 263 declarations",
            f"{f}:1:0: error: object file '/x/PhysProof/A/C.olean' of module PhysProof.A.C does not exist",
        ):
            self.assertFalse(has_lean_verdict(line, f), line)

    def test_auto_slot_resolves_to_signed_in_idle_slot(self) -> None:
        def slot(name: str, cu: float, auth: bool = True, busy: int = 0) -> SlotPoolState:
            return SlotPoolState(slot=name, authenticated=auth, balance_cu=cu, active_sessions=("s",) * busy)

        self.assertEqual(resolve_colab_slot([slot("u1", 4965, busy=2), slot("u2", 2485), slot("u3", 2489)], "auto"), "u3")
        self.assertEqual(resolve_colab_slot([slot("u1", 4965, busy=2), slot("u2", 2485), slot("u3", 2489, auth=False)], "auto"), "u2")
        self.assertEqual(resolve_colab_slot([slot("u1", 4965, busy=1), slot("u2", 900), slot("u3", 999)], "auto"), "u1")
        self.assertEqual(resolve_colab_slot([slot("u1", 4965, auth=False)], "auto"), "u1")
        self.assertEqual(resolve_colab_slot([slot("u1", 4965, busy=2), slot("u3", 2489)], "u1"), "u1")

    def test_one_concrete_slot_is_used_for_build_and_stop(self) -> None:
        slots = [
            SlotPoolState(slot="u1", authenticated=True, balance_cu=4965.0, active_sessions=("a", "b"), expiring_45d_cu=2464.0),
            SlotPoolState(slot="u2", authenticated=True, balance_cu=2485.0),
            SlotPoolState(slot="u3", authenticated=True, balance_cu=2489.0),
        ]
        with tempfile.TemporaryDirectory() as td:
            report, _, calls = self._run_with_colab(Path(td), lambda _c: (0, "ok"), slots=slots, slot="auto", batch_size=2)
        self.assertEqual({c[c.index("--slot") + 1] for c in calls}, {"u3"})
        self.assertEqual(report["colab_verification"]["slot"], "U3")
        self.assertEqual(report["expiry_drain"]["effective_slot"], "u3")

    def test_transform_strips_newly_emptied_namespace_shell_only(self) -> None:
        src = (
            "import PhysProof.Foundations.ItFromBit.GapCorrectness\n"
            "import Mathlib.Util.AssertNoSorry\n"
            "import PhysProof.Util.AssertPureKernel\n\n"
            "/-! It from Bit — Summary. -/\n\n"
            "namespace UntouchedEmpty\n"
            "end UntouchedEmpty\n\n"
            "namespace PhysProof\n"
            "assert_no_sorry it_from_bit\n"
            "end PhysProof\n\n"
            "namespace PhysProof\n"
            "assert_pure_kernel it_from_bit\n"
            "end PhysProof\n"
        )
        res = transform_lean_assert_no_sorry(src)
        self.assertTrue(res.changed)
        self.assertIsNone(res.error)
        self.assertEqual(res.deduplicated_theorems, ("it_from_bit",))
        self.assertNotIn("Mathlib.Util.AssertNoSorry", res.new_text)
        # Newly emptied `namespace PhysProof / end PhysProof` shell is removed; untouched empty shell preserved.
        self.assertEqual(res.new_text.count("namespace PhysProof"), 1)
        self.assertIn("namespace UntouchedEmpty\nend UntouchedEmpty", res.new_text)
        self.assertIn("assert_pure_kernel it_from_bit", res.new_text)

    def test_push_nightly_branch_refuses_main_and_mirrors_nightly_branch(self) -> None:
        from campaigns.purity_graduation_worker import PurityGraduationError, push_nightly_branch

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bare = root / "zima.git"
            src_repo = root / "src" / "PhysProof"
            wt_dir = root / "wt" / "PhysProof"
            subprocess.run(["git", "init", "--bare", str(bare)], check=True, capture_output=True)
            _make_mini_physproof(src_repo)
            subprocess.run(["git", "-C", str(src_repo), "remote", "add", "zima", str(bare)], check=True)
            subprocess.run(["git", "-C", str(src_repo), "push", "zima", "main"], check=True, capture_output=True)
            subprocess.run(["git", "clone", str(src_repo), str(wt_dir)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(wt_dir), "config", "user.name", "Mischa"], check=True)
            subprocess.run(["git", "-C", str(wt_dir), "config", "user.email", "mischa@example.invalid"], check=True)
            subprocess.run(["git", "-C", str(wt_dir), "checkout", "-b", "nightly/purity-graduation"], check=True, capture_output=True)

            # Fail closed on main/master or any non-nightly branch.
            for bad_branch in ("main", "master", "feature/foo"):
                with self.assertRaises(PurityGraduationError):
                    push_nightly_branch(
                        worktree_dir=wt_dir,
                        source_repo=src_repo,
                        branch=bad_branch,
                        remote="zima",
                    )

            # Nightly branch mirrors cleanly to zima without touching main.
            res = push_nightly_branch(
                worktree_dir=wt_dir,
                source_repo=src_repo,
                branch="nightly/purity-graduation",
                remote="zima",
            )
            self.assertTrue(res["ok"], res)
            self.assertFalse(res["pushed_to_main"])
            refs = subprocess.check_output(["git", "-C", str(bare), "branch"], text=True)
            self.assertIn("nightly/purity-graduation", refs)


if __name__ == "__main__":
    unittest.main()
