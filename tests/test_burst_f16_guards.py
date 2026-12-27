"""Regression tests for gaps in the pin, receipt and certificate guards."""
from __future__ import annotations

import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path

from guards.guard_mutation import GuardMutant, main as mutation_main, run_guard_mutation_suite
from guards.landauer_erasure_guard import LandauerErasureGuardError, validate_landauer_cert_receipt
from guards.magic_farkas_guard import MagicFarkasGuardError, validate_magic_cert_receipt
from guards.ndjson_pin import parse_ndjson_lines
from guards.pple_receipt import (
    build_wave2_class_c_receipt,
    find_pii_or_local_paths,
    validate_wave2_class_c_receipt,
)
from guards.rsi_guard import compute_statement_and_defs_pin, main as rsi_main, verify_pin
from tests.test_landauer_erasure_cert import _valid_receipt as landauer_receipt
from tests.test_magic_polytope_cert import _valid_receipt as magic_receipt
from tests.test_ndjson_pin_zero_axiom import _build_cic0_ndjson

REL = "PhysProof/Core/Thm.lean"


class TestRsiPin(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / REL).parent.mkdir(parents=True)

    def _write(self, src: str) -> None:
        (self.root / REL).write_text(src, encoding="utf-8")

    def _drift_is_found(self, before: str, after: str, decl: str = "main") -> None:
        self._write(before)
        pin = compute_statement_and_defs_pin(self.root, REL, decl)
        self.assertEqual(verify_pin(self.root, pin), (True, []))
        self._write(after)
        self.assertFalse(verify_pin(self.root, pin)[0], after)

    def test_helper_with_any_modifier_is_in_the_cone(self) -> None:
        for head in (
            "public def",
            "nonrec def",
            "public nonrec def",
            "open Nat in def",
            "  open Nat in def",
            "set_option maxRecDepth 900 in def",
        ):
            with self.subTest(head=head):
                src = "theorem first : True := trivial\n%s h : Nat := %d\ntheorem main : h = h := rfl\n"
                self._drift_is_found(src % (head, 5), src % (head, 0))

    def test_public_or_one_line_open_theorem_can_be_pinned(self) -> None:
        for head in ("public theorem", "open Nat in theorem"):
            with self.subTest(head=head):
                self._drift_is_found(f"{head} main : 1 = 1 := rfl\n", f"{head} main : 2 = 2 := rfl\n")

    def test_claim_after_let_is_pinned_and_proof_is_not(self) -> None:
        src = "theorem main (n : Nat) : let k := n + 1; have j := k; %s := %s\n"
        self._drift_is_found(src % ("0 < j", "by simp"), src % ("True", "by simp"))
        self._write(src % ("0 < j", "by simp"))
        pin = compute_statement_and_defs_pin(self.root, REL, "main")
        self._write(src % ("0 < j", "Nat.succ_pos n"))
        self.assertEqual(verify_pin(self.root, pin), (True, []))
        # Names that only begin or end with `let` do not hide the end of the statement
        self._write("theorem main (outlet lets : Nat) : outlet = lets := by simp\n")
        pin = compute_statement_and_defs_pin(self.root, REL, "main")
        self._write("theorem main (outlet lets : Nat) : outlet = lets := by omega\n")
        self.assertEqual(verify_pin(self.root, pin), (True, []))

    def test_end_of_section_or_mutual_keeps_the_namespace(self) -> None:
        for opener in ("section", "noncomputable section", "public section", "@[expose] public section", "mutual"):
            with self.subTest(opener=opener):
                self._write(
                    f"namespace Foo\n{opener}\ndef a : Nat := 1\nend\ntheorem main : a = 1 := rfl\nend Foo\n"
                )
                self.assertEqual(compute_statement_and_defs_pin(self.root, REL, "Foo.main")["decl"], "Foo.main")

    def test_git_diff_sees_locked_files_with_unusual_names(self) -> None:
        def git(*args: str) -> None:
            subprocess.run(
                ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", *args],
                cwd=self.root,
                check=True,
                capture_output=True,
            )

        locked = self.root / "PhysProof" / "Axioms" / "Évil.lean"
        locked.parent.mkdir()
        locked.write_text("-- a\n", encoding="utf-8")
        git("init", "-q")
        git("add", ".")
        git("commit", "-q", "-m", "base")
        locked.write_text("-- b\n", encoding="utf-8")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            rc = rsi_main(["check-paths", "--repo", str(self.root), "--git-diff", "HEAD"])
        self.assertEqual(rc, 1)
        self.assertIn("vil.lean", err.getvalue())


class TestReceipts(unittest.TestCase):
    def _receipt(self, report: dict) -> dict:
        return build_wave2_class_c_receipt(
            theory_id="T",
            lean_module="PhysProof.T",
            lean_cert_sha256="a" * 64,
            nanoda_wasm_report=report,
            empirical_summary={},
            negative_controls={},
            pple_bin_sha256="b" * 64,
            pple_chain_tip_sha256="c" * 64,
            trial_count_cumulative=1,
        )

    def test_notice_follows_the_kernel_report(self) -> None:
        good = self._receipt({"ok": True, "axioms": []})
        self.assertIn("is machine-verified", good["epistemic_notice"])
        self.assertEqual(validate_wave2_class_c_receipt(good), (True, []))

        failed = self._receipt({"ok": False})
        self.assertNotIn("machine-verified", failed["epistemic_notice"])
        self.assertFalse(validate_wave2_class_c_receipt(failed)[0])

        # A receipt without a kernel run is valid, as long as it does not claim one
        none = self._receipt({"status": "class_c_only"})
        self.assertEqual(validate_wave2_class_c_receipt(none), (True, []))
        none["epistemic_notice"] = good["epistemic_notice"]
        self.assertFalse(validate_wave2_class_c_receipt(none)[0])

    def test_bare_home_folder_is_found(self) -> None:
        for path in ("/home/alice", "/Users/bob", "/home/alice/x"):
            self.assertTrue(find_pii_or_local_paths(path), path)
        self.assertEqual(find_pii_or_local_paths("/home/ and /Users/ alone name nobody"), [])

    def test_certificate_without_a_purity_field_is_refused(self) -> None:
        for make, validate, error in (
            (landauer_receipt, validate_landauer_cert_receipt, LandauerErasureGuardError),
            (magic_receipt, validate_magic_cert_receipt, MagicFarkasGuardError),
        ):
            validate(make())
            for key in ("axioms", "quots_used", "opaques_used", "kernel_changed_builtins"):
                with self.subTest(guard=error.__name__, key=key):
                    receipt = make()
                    del receipt["certificates"][0][key]
                    with self.assertRaisesRegex(error, key):
                        validate(receipt)


class TestMutationRunner(unittest.TestCase):
    def test_a_broken_replacement_is_not_a_kill(self) -> None:
        mutant = GuardMutant(
            mutant_id="meta_undefined_name",
            rel_path="guards/rsi_guard.py",
            anchor="    if pin.get(\"schema\") != PIN_SCHEMA_VERSION:",
            replacement="    if no_such_name:",
            positive_test="tests.test_rsi_guard.TestImmutablePathsAndAllowlist.test_mutable_target_paths_allowed",
            negative_test="tests.test_rsi_guard.TestTransitiveStatementAndDefsPin.test_statement_mutation_fails_closed",
            description="A replacement that crashes for every input",
        )
        report = run_guard_mutation_suite(Path(__file__).resolve().parent.parent, (mutant,), workers=1)
        self.assertEqual(report["results"][0]["status"], "error_negative_undefined_name", report)
        self.assertFalse(report["ok"])

    def test_unknown_mutant_id_is_refused_next_to_a_known_one(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()) as err:
            rc = mutation_main(["--only", "c5_shot_double_counting_disabled", "--only", "no_such"])
        self.assertEqual(rc, 2)
        self.assertIn("no_such", err.getvalue())


class TestSecondIds(unittest.TestCase):
    def test_second_id_for_a_name_is_refused(self) -> None:
        lines = _build_cic0_ndjson()
        parse_ndjson_lines(lines)
        with self.assertRaisesRegex(ValueError, "Second name id"):
            parse_ndjson_lines([*lines, '{"in": 900, "str": {"pre": 0, "str": "Nat"}}'])
        # The number 1 and the text "1" are two different names
        parse_ndjson_lines([*lines, '{"in": 900, "num": {"pre": 0, "i": 1}}', '{"in": 901, "str": {"pre": 0, "str": "1"}}'])


if __name__ == "__main__":
    unittest.main()
