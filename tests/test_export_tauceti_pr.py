"""Unit tests (positive & fail-closed negative controls) for tools/export_tauceti_pr.py."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tools import export_tauceti_pr as etp


def _make_fake_repo(root: Path, protected: list[str] | None = None) -> None:
    (root / "LICENSES").mkdir(parents=True, exist_ok=True)
    (root / "LICENSES" / "third-party-manifest.json").write_text(
        json.dumps({"protected_files": protected or []}),
        encoding="utf-8",
    )
    (root / "PhysProof" / "Mathlib").mkdir(parents=True, exist_ok=True)


class TestExportTauCetiPr(unittest.TestCase):
    def test_cleanroom_transpile_emits_module_docstrings_and_strips_meta(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_fake_repo(root)
            (root / "PhysProof" / "Mathlib" / "CleanMod.lean").write_text(
                "import Mathlib.Data.Nat.Basic\nimport PhysProof.Util.AssertPureKernel\n"
                "/-! Clean Mod — Proves `clean_add_zero`. -/\n"
                "set_option maxHeartbeats 400000\n"
                "theorem clean_add_zero (n : Nat) : n + 0 = n := Nat.add_zero n\n"
                "assert_pure_kernel clean_add_zero\n",
                encoding="utf-8",
            )
            out_d = root / "out"
            rep = etp.transpile_slice(
                slice_id="test-slice",
                target_repo="TauCetiProject/TauCeti",
                roadmap="OperatorTheory",
                target_prefix="TauCeti.Test",
                seed_mods=["PhysProof.Mathlib.CleanMod"],
                physproof_dir=root,
                out_dir=out_d,
                max_loc=750,
            )
            self.assertTrue(rep["ok"], rep)
            self.assertFalse(rep["external_pr_opened"])
            self.assertTrue(rep["spdx_cleanroom_verified"])
            self.assertTrue(rep["zero_axioms_verified"])
            self.assertTrue(rep["zero_pii_verified"])
            self.assertLessEqual(rep["max_file_loc"], 750)
            self.assertEqual(rep["files"][0]["relpath"], "TauCeti/Test/CleanMod.lean")
            emitted = (out_d / "test-slice" / rep["files"][0]["relpath"]).read_text(encoding="utf-8")
            self.assertIn("\nmodule\n", emitted)
            self.assertIn("public import Mathlib.Data.Nat.Basic", emitted)
            self.assertIn("@[expose] public section", emitted)
            self.assertNotIn("AssertPureKernel", emitted)
            self.assertNotIn("set_option", emitted)
            self.assertNotIn("assert_pure_kernel", emitted)
            self.assertIn("/-- Establishes `clean_add_zero`", emitted)

    def test_topological_split_enforces_750_loc_cap_with_balanced_namespaces(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_fake_repo(root)
            decls = [
                f"private theorem helper_{i} (n : Nat) : n + 0 = n := by\n"
                + "  have h0 : n + 0 = n := Nat.add_zero n\n" * 6
                + "  exact h0\n"
                for i in range(110)
            ]
            src = (
                "import Mathlib.Data.Nat.Basic\n"
                "/-! Large Clean Mod — Split test. -/\n"
                "namespace Demo\n"
                "open Nat\n\n"
                + "\n".join(decls)
                + "\nend Demo\n"
            )
            (root / "PhysProof" / "Mathlib" / "LargeMod.lean").write_text(src, encoding="utf-8")
            out_d = root / "out"
            rep = etp.transpile_slice(
                slice_id="split-slice",
                target_repo="TauCetiProject/TauCeti",
                roadmap="OperatorTheory",
                target_prefix="TauCeti.Split",
                seed_mods=["PhysProof.Mathlib.LargeMod"],
                physproof_dir=root,
                out_dir=out_d,
                max_loc=750,
            )
            self.assertTrue(rep["ok"], rep)
            self.assertGreaterEqual(rep["file_count"], 2)
            for fmeta in rep["files"]:
                self.assertLessEqual(fmeta["loc"], 750)
                content = (out_d / "split-slice" / fmeta["relpath"]).read_text(encoding="utf-8")
                self.assertIn("namespace Demo", content)
                self.assertIn("end Demo", content)
                self.assertNotIn("private theorem helper_", content)
            part2 = (out_d / "split-slice" / rep["files"][1]["relpath"]).read_text(encoding="utf-8")
            self.assertIn("public import TauCeti.Split.LargeModPart1", part2)

    def test_topological_split_preserves_multiline_variable_and_avoids_duplicate_global_notation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_fake_repo(root)
            decls = [
                f"theorem helper_{i} (x : a) : x = x := by\n"
                + "  have h0 : x = x := rfl\n" * 6
                + "  exact h0\n"
                for i in range(110)
            ]
            src = (
                "import Mathlib.Data.Nat.Basic\n"
                "import Mathlib.Analysis.InnerProductSpace.StarOrder\n"
                "/-! Multi-line Directives — Split & module-import test. -/\n"
                'notation "𝐔[" n "]" => n\n'
                'local notation "𝐋[" n "]" => n\n'
                "namespace Demo\n"
                "section MultiVar\n"
                "variable {d : Type*} [Fintype d]\n"
                "  {a : Type*} [DecidableEq a]\n\n"
                + "\n".join(decls)
                + "\nopen Nat in\n"
                "theorem tuple_sort_marker : 1 = 1 := by\n"
                "  -- Tuple.sort marker check\n"
                "  rfl\n"
                "end MultiVar\n"
                "end Demo\n"
            )
            (root / "PhysProof" / "Mathlib" / "MultiDir.lean").write_text(src, encoding="utf-8")
            out_d = root / "out"
            rep = etp.transpile_slice(
                slice_id="multidir-slice",
                target_repo="TauCetiProject/TauCeti",
                roadmap="OperatorTheory",
                target_prefix="TauCeti.MultiDir",
                seed_mods=["PhysProof.Mathlib.MultiDir"],
                physproof_dir=root,
                out_dir=out_d,
                max_loc=750,
            )
            self.assertTrue(rep["ok"], rep)
            self.assertGreaterEqual(rep["file_count"], 2)
            part1 = (out_d / "multidir-slice" / rep["files"][0]["relpath"]).read_text(encoding="utf-8")
            part2 = (out_d / "multidir-slice" / rep["files"][1]["relpath"]).read_text(encoding="utf-8")
            # Explicit module-mode Mathlib import synthesized for StarOrder -> CStarAlgebra.ContinuousLinearMap
            self.assertIn("public import Mathlib.Analysis.CStarAlgebra.ContinuousLinearMap", part1)
            # Multi-line variable continuation preserved in Part 2
            self.assertIn("variable {d : Type*} [Fintype d]\n  {a : Type*} [DecidableEq a]", part2)
            # Global notation emitted in Part 1 only (no ambiguous collision in Part 2)
            self.assertIn('notation "𝐔[" n "]" => n', part1)
            self.assertNotIn('\nnotation "𝐔[" n "]" => n', part2)
            # Local notation IS preserved in Part 2
            self.assertIn('local notation "𝐋[" n "]" => n', part2)

    def test_module_mode_adds_tuple_sort_import(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_fake_repo(root)
            (root / "PhysProof" / "Mathlib" / "SortUser.lean").write_text(
                "import Mathlib.Data.Fin.Basic\n"
                "/-! Sort User — Uses Tuple.sort. -/\n"
                "def useSort (f : Fin 2 → Nat) := Tuple.sort f\n",
                encoding="utf-8",
            )
            rep = etp.transpile_slice(
                slice_id="sort-slice",
                target_repo="TauCetiProject/TauCeti",
                roadmap="OperatorTheory",
                target_prefix="TauCeti.Sort",
                seed_mods=["PhysProof.Mathlib.SortUser"],
                physproof_dir=root,
                out_dir=root / "out",
                max_loc=750,
            )
            self.assertTrue(rep["ok"], rep)
            emitted = (root / "out" / "sort-slice" / rep["files"][0]["relpath"]).read_text(encoding="utf-8")
            self.assertIn("public import Mathlib.Data.Fin.Tuple.Sort", emitted)

    def test_spdx_firewall_rejects_protected_manifest_vendored_and_non_cc0_headers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_fake_repo(root, protected=["PhysProof/Mathlib/SchurHadamard.lean"])
            (root / "PhysProof" / "Mathlib" / "SchurHadamard.lean").write_text(
                "import Mathlib.Data.Matrix.Basic\n/-! Schur — Hadamard. -/\ntheorem t : 1 = 1 := rfl\n",
                encoding="utf-8",
            )
            ok, errs, _ = etp.verify_transitive_spdx_and_purity(["PhysProof.Mathlib.SchurHadamard"], root)
            self.assertFalse(ok)
            self.assertTrue(any("SPDX-FIREWALL" in e for e in errs))

            # Explicit non-CC0 license header inside an unlisted file
            (root / "PhysProof" / "Mathlib" / "ApacheHeader.lean").write_text(
                "/- SPDX-License-Identifier: Apache-2.0 -/\n"
                "import Mathlib.Data.Nat.Basic\ntheorem t : 1 = 1 := rfl\n",
                encoding="utf-8",
            )
            ok_ap, errs_ap, _ = etp.verify_transitive_spdx_and_purity(["PhysProof.Mathlib.ApacheHeader"], root)
            self.assertFalse(ok_ap)
            self.assertTrue(any("SPDX-FIREWALL" in e for e in errs_ap))

            # Transitive vendored import bleed
            (root / "PhysProof" / "Mathlib" / "VendoredBleed.lean").write_text(
                "import OAI.Analysis.Test\ntheorem t : 1 = 1 := rfl\n",
                encoding="utf-8",
            )
            ok_v, errs_v, _ = etp.verify_transitive_spdx_and_purity(["PhysProof.Mathlib.VendoredBleed"], root)
            self.assertFalse(ok_v)
            self.assertTrue(any("SPDX-FIREWALL" in e for e in errs_v))

            # Third-party copyright header
            (root / "PhysProof" / "Mathlib" / "ThirdPartyCopy.lean").write_text(
                "/- Copyright (c) 2025 External Author. All rights reserved. -/\n"
                "import Mathlib.Data.Nat.Basic\ntheorem t : 1 = 1 := rfl\n",
                encoding="utf-8",
            )
            ok_cp, errs_cp, _ = etp.verify_transitive_spdx_and_purity(["PhysProof.Mathlib.ThirdPartyCopy"], root)
            self.assertFalse(ok_cp)
            self.assertTrue(any("SPDX-FIREWALL" in e for e in errs_cp))

    def test_purity_firewall_rejects_sorry_axiom_opaque_and_escape_hatches(self) -> None:
        cases = [
            ("BadSorry", "theorem s : 1 = 1 := by sorry\n"),
            ("BadAdmit", "theorem s : 1 = 1 := by admit\n"),
            ("BadAxiom", "axiom cheat : False\n"),
            ("BadOpaque", "opaque secret : Nat := 0\n"),
            ("BadNative", "theorem b : 1 = 1 := by native_decide\n"),
            ("BadBv", "theorem b : 1 = 1 := by bv_decide\n"),
            ("BadImpl", "@[implemented_by foo] def bar : Nat := 0\n"),
            ("BadUnsafe", "unsafe def hack : Nat := 0\n"),
            ("BadExtern", '@[extern "c_fn"] def ext : Nat := 0\n'),
            ("BadSkip", "set_option debug.skipKernelTC true\ntheorem t : 1 = 1 := rfl\n"),
            ("BadPartial", "partial def loop (n : Nat) : Nat := loop n\n"),
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_fake_repo(root)
            for name, body in cases:
                with self.subTest(case=name):
                    (root / "PhysProof" / "Mathlib" / f"{name}.lean").write_text(
                        f"import Mathlib.Data.Nat.Basic\n/-! {name} — test. -/\n{body}",
                        encoding="utf-8",
                    )
                    ok, errs, _ = etp.verify_transitive_spdx_and_purity([f"PhysProof.Mathlib.{name}"], root)
                    self.assertFalse(ok, f"Expected {name} to be rejected")
                    self.assertTrue(any("PURITY-FIREWALL" in e for e in errs), errs)

    def test_pii_firewall_rejects_local_paths_emails_ips_and_hostnames(self) -> None:
        pii_samples = [
            ("HomePath", "/-! Note — loaded from /home/alice/project/foo.lean. -/\ntheorem t : 1 = 1 := rfl\n"),
            ("Email", "/-! Contact — alice.test@gmail.com. -/\ntheorem t : 1 = 1 := rfl\n"),
            ("TailscaleIp", "/-! Server — 100.79.76.125. -/\ntheorem t : 1 = 1 := rfl\n"),
            ("Host", "/-! Built on m-legion-om. -/\ntheorem t : 1 = 1 := rfl\n"),
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_fake_repo(root)
            for name, body in pii_samples:
                with self.subTest(case=name):
                    (root / "PhysProof" / "Mathlib" / f"{name}.lean").write_text(
                        f"import Mathlib.Data.Nat.Basic\n{body}",
                        encoding="utf-8",
                    )
                    ok, errs, _ = etp.verify_transitive_spdx_and_purity([f"PhysProof.Mathlib.{name}"], root)
                    self.assertFalse(ok, f"Expected PII sample {name} to be rejected")
                    self.assertTrue(any("PII-FIREWALL" in e for e in errs), errs)

    def test_loc_cap_rejects_oversized_unsplittable_declaration(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_fake_repo(root)
            huge_proof = (
                "import Mathlib.Data.Nat.Basic\n"
                "/-! Huge — Single indivisible proof. -/\n"
                "theorem huge_single (n : Nat) : n + 0 = n := by\n"
                + "  have h : n + 0 = n := Nat.add_zero n\n" * 760
                + "  exact h\n"
            )
            (root / "PhysProof" / "Mathlib" / "HugeSingle.lean").write_text(huge_proof, encoding="utf-8")
            rep = etp.transpile_slice(
                slice_id="oversize-slice",
                target_repo="TauCetiProject/TauCeti",
                roadmap="OperatorTheory",
                target_prefix="TauCeti.Oversize",
                seed_mods=["PhysProof.Mathlib.HugeSingle"],
                physproof_dir=root,
                out_dir=root / "out",
                max_loc=750,
            )
            self.assertFalse(rep["ok"])
            self.assertTrue(any("LOC-CAP" in e for e in rep["errors"]), rep)

    def test_unclosed_cone_and_scanner_classification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_fake_repo(root)
            (root / "PhysProof" / "Mathlib" / "Dep.lean").write_text(
                "import Mathlib.Data.Nat.Basic\n/-! Dep — helper. -/\ntheorem d : 1 = 1 := rfl\n",
                encoding="utf-8",
            )
            (root / "PhysProof" / "Mathlib" / "Leaf.lean").write_text(
                "import PhysProof.Mathlib.Dep\n/-! Leaf — uses Dep. -/\ntheorem l : 1 = 1 := d\n",
                encoding="utf-8",
            )
            (root / "PhysProof" / "Mathlib" / "Dirty.lean").write_text(
                "import Mathlib.Data.Nat.Basic\n/-! Dirty — sorry. -/\ntheorem s : 1 = 1 := by sorry\n",
                encoding="utf-8",
            )
            ok, errs, _ = etp.verify_transitive_spdx_and_purity(["PhysProof.Mathlib.Leaf"], root)
            self.assertFalse(ok)
            self.assertTrue(any("UNCLOSED-CONE" in e for e in errs))

            scan = etp.scan_cleanroom_candidates(root, prefixes=("PhysProof/Mathlib",))
            self.assertEqual(scan["eligible_count"], 2)
            self.assertEqual(scan["rejected_count"], 1)
            self.assertEqual(scan["rejected"][0]["module"], "PhysProof.Mathlib.Dirty")


if __name__ == "__main__":
    unittest.main()
