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
    (root / "PhysProof" / "Util").mkdir(parents=True, exist_ok=True)
    (root / "PhysProof" / "Util" / "ProjectScope.lean").write_text(
        "/-! ProjectScope — stub. -/\ndef scopeStub : Nat := 0\n",
        encoding="utf-8",
    )
    (root / "PhysProof" / "Util" / "AssertPureKernel.lean").write_text(
        "import PhysProof.Util.ProjectScope\n"
        "/-! AssertPureKernel — stub. -/\ndef pureStub : Nat := scopeStub\n",
        encoding="utf-8",
    )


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

    def test_exact_meta_exempt_and_t18_variational_mdl_positive(self) -> None:
        self.assertEqual(
            etp.EXACT_META_EXEMPT_MODULES,
            frozenset({"PhysProof.Linter", "PhysProof.Util.PhysTagAttribute"}),
        )
        self.assertIn("T1-8-variational-mdl", etp.PRESET_SLICES)
        cfg8 = etp.PRESET_SLICES["T1-8-variational-mdl"]
        self.assertEqual(cfg8["target_repo"], "TauCetiProject/TauCeti")
        self.assertEqual(cfg8["roadmap"], "InformationTheoryAndAlgorithmicMDL")
        self.assertEqual(cfg8["target_prefix"], "TauCeti.InformationTheory.MDL")
        for req_mod in (
            "PhysProof.Foundations.InformationTheory.VariationalMDLCode",
            "PhysProof.Analysis.ModularTheory.CrossedProductEntropyBridge",
            "PhysProof.Foundations.InformationTheory.VariationalGibbsMDL",
        ):
            self.assertIn(req_mod, cfg8["seed_mods"])
        self.assertNotIn("PhysProof.Analysis.ModularTheory.Model", cfg8["seed_mods"])
        self.assertNotIn("PhysProof.Analysis.ModularTheory.Model", cfg8["drop_imports"])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_fake_repo(
                root,
                protected=[
                    "PhysProof/Linter.lean",
                    "PhysProof/Util/PhysTagAttribute.lean",
                    "PhysProof/Analysis/ModularTheory/Model.lean",
                ],
            )
            # Exact-meta exempt modules may be Apache-2.0 / protected without tainting clean seeds
            (root / "PhysProof" / "Linter.lean").write_text(
                "/- SPDX-License-Identifier: Apache-2.0 -/\ntheorem linter_stub : 1 = 1 := rfl\n",
                encoding="utf-8",
            )
            (root / "PhysProof" / "Util" / "PhysTagAttribute.lean").write_text(
                "/- SPDX-License-Identifier: Apache-2.0 -/\ntheorem tag_stub : 1 = 1 := rfl\n",
                encoding="utf-8",
            )
            (root / "PhysProof" / "Analysis" / "ModularTheory").mkdir(parents=True, exist_ok=True)
            (root / "PhysProof" / "Analysis" / "ModularTheory" / "Model.lean").write_text(
                "/- SPDX-License-Identifier: Apache-2.0 -/\n"
                "import Mathlib.Data.Nat.Basic\n"
                "def standardModularModel : Nat := 1\n",
                encoding="utf-8",
            )

            # Populate clean CC0-1.0 files for every module referenced by every preset
            all_mods: set[str] = set()
            for pcfg in etp.PRESET_SLICES.values():
                all_mods.update(pcfg["seed_mods"])
                for imp in pcfg["drop_imports"]:
                    if imp.startswith("PhysProof."):
                        all_mods.add(imp)
            for mod in sorted(all_mods):
                fp = root / etp.mod_to_relpath(mod)
                fp.parent.mkdir(parents=True, exist_ok=True)
                if mod == "PhysProof.Analysis.UnboundedOperator.AnalyticVector":
                    # Multi-part module exercising part_ranges=(1,3) and (4,6)
                    decls = [
                        f"theorem av_thm_{i} (n : Nat) : n + 0 = n := by\n"
                        + "  have h : n + 0 = n := Nat.add_zero n\n" * 8
                        + "  exact h\n"
                        for i in range(360)
                    ]
                    src = (
                        "import Mathlib.Data.Nat.Basic\n"
                        "import PhysProof.Util.AssertPureKernel\n"
                        "/-! AnalyticVector — Multi-part stub. -/\n"
                        + "\n".join(decls)
                    )
                elif mod == "PhysProof.Foundations.InformationTheory.VariationalGibbsMDL":
                    src = (
                        "import PhysProof.Linter\n"
                        "import PhysProof.Util.PhysTagAttribute\n"
                        "import PhysProof.Util.AssertPureKernel\n"
                        "import PhysProof.Foundations.InformationTheory.ProbBridge\n"
                        "import PhysProof.Foundations.InformationTheory.VariationalMDLCode\n"
                        "import PhysProof.Analysis.ModularTheory.CrossedProductEntropyBridge\n"
                        "/-! VariationalGibbsMDL — Clean bridge. -/\n"
                        "theorem gibbs_mdl_ok (n : Nat) : n + 0 = n := Nat.add_zero n\n"
                    )
                else:
                    src = (
                        "import Mathlib.Data.Nat.Basic\n"
                        "import PhysProof.Util.AssertPureKernel\n"
                        f"/-! {mod.rsplit('.', 1)[-1]} — Clean stub. -/\n"
                        f"theorem ok_{mod.rsplit('.', 1)[-1]} (n : Nat) : n + 0 = n := Nat.add_zero n\n"
                    )
                fp.write_text(src, encoding="utf-8")

            out_d = root / "out"
            for pid, pcfg in sorted(etp.PRESET_SLICES.items()):
                rep = etp.transpile_slice(
                    slice_id=pid,
                    target_repo=pcfg["target_repo"],
                    roadmap=pcfg["roadmap"],
                    target_prefix=pcfg["target_prefix"],
                    seed_mods=pcfg["seed_mods"],
                    physproof_dir=root,
                    out_dir=out_d,
                    drop_imports=pcfg["drop_imports"],
                    part_ranges=pcfg.get("part_ranges"),
                    max_loc=2500,
                )
                self.assertTrue(rep["ok"], f"{pid} failed: {rep}")
                self.assertLessEqual(rep["total_loc"], 2500, f"{pid} exceeded 2500 total LOC")
                self.assertTrue(rep["within_2500_loc_pr_cap"], pid)
                self.assertTrue(rep["within_3000_loc_pr_cap"], pid)
                self.assertEqual(rep["max_loc_cap"], 750)
                self.assertEqual(rep["max_pr_loc_cap"], 2500)
                self.assertLessEqual(rep["max_file_loc"], 750, f"{pid} exceeded 750 per-file LOC")

            # Verify exact-meta and compiled-util imports were stripped in T1-8 output
            t18_manifest = json.loads((out_d / "T1-8-variational-mdl" / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(t18_manifest["within_2500_loc_pr_cap"])
            gibbs_meta = next(
                f for f in t18_manifest["files"]
                if f["source_module"] == "PhysProof.Foundations.InformationTheory.VariationalGibbsMDL"
            )
            gibbs_src = (out_d / "T1-8-variational-mdl" / gibbs_meta["relpath"]).read_text(encoding="utf-8")
            self.assertNotIn("PhysProof.Linter", gibbs_src)
            self.assertNotIn("PhysTagAttribute", gibbs_src)
            self.assertNotIn("AssertPureKernel", gibbs_src)

            # Negative control (c): injecting Apache-2.0 Model.lean into CrossedProductEntropyBridge
            # causes T1-8-variational-mdl to FAIL [SPDX-FIREWALL]
            cpe_p = root / "PhysProof" / "Analysis" / "ModularTheory" / "CrossedProductEntropyBridge.lean"
            cpe_p.write_text(
                "import PhysProof.Analysis.ModularTheory.Model\n"
                "import PhysProof.Util.AssertPureKernel\n"
                "/-! CrossedProductEntropyBridge — Tainted with Model.lean. -/\n"
                "theorem tainted_cpe : 1 = 1 := rfl\n",
                encoding="utf-8",
            )
            rep_tainted = etp.transpile_slice(
                slice_id="T1-8-variational-mdl",
                target_repo=cfg8["target_repo"],
                roadmap=cfg8["roadmap"],
                target_prefix=cfg8["target_prefix"],
                seed_mods=cfg8["seed_mods"],
                physproof_dir=root,
                out_dir=root / "out_tainted",
                drop_imports=cfg8["drop_imports"],
                max_loc=2500,
            )
            self.assertFalse(rep_tainted["ok"])
            self.assertTrue(
                any("SPDX-FIREWALL" in e and "Model" in e for e in rep_tainted["errors"]),
                rep_tainted["errors"],
            )

    def test_validation_and_util_prefix_bypass_rejected_by_spdx_firewall(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_fake_repo(root, protected=["PhysProof/ThirdParty/ProtectedLeaf.lean"])
            (root / "PhysProof" / "ThirdParty").mkdir(parents=True, exist_ok=True)
            (root / "PhysProof" / "ThirdParty" / "ProtectedLeaf.lean").write_text(
                "/- SPDX-License-Identifier: Apache-2.0 -/\ntheorem p : 1 = 1 := rfl\n",
                encoding="utf-8",
            )
            (root / "PhysProof" / "Validation").mkdir(parents=True, exist_ok=True)
            (root / "PhysProof" / "Validation" / "FakeTest.lean").write_text(
                "import PhysProof.ThirdParty.ProtectedLeaf\n"
                "/-! FakeTest — Leaks protected third-party import through Validation prefix. -/\n"
                "theorem ft : 1 = 1 := rfl\n",
                encoding="utf-8",
            )
            (root / "PhysProof" / "Mathlib" / "ViaValidation.lean").write_text(
                "import PhysProof.Validation.FakeTest\n"
                "/-! ViaValidation — Clean leaf importing Validation test. -/\n"
                "theorem vv : 1 = 1 := rfl\n",
                encoding="utf-8",
            )
            ok_val, errs_val, _ = etp.verify_transitive_spdx_and_purity(
                ["PhysProof.Mathlib.ViaValidation"],
                root,
                allow_external_physproof={"PhysProof.Validation.FakeTest"},
            )
            self.assertFalse(ok_val)
            self.assertTrue(any("SPDX-FIREWALL" in e for e in errs_val), errs_val)

            # Even a non-exempt PhysProof.Util.* helper importing an Apache-2.0 file must fail closed
            (root / "PhysProof" / "Util" / "LeakingHelper.lean").write_text(
                "/- SPDX-License-Identifier: Apache-2.0 -/\n"
                "/-! LeakingHelper — Non-CC0 util file. -/\n"
                "theorem lh : 1 = 1 := rfl\n",
                encoding="utf-8",
            )
            (root / "PhysProof" / "Mathlib" / "ViaUtil.lean").write_text(
                "import PhysProof.Util.LeakingHelper\n"
                "/-! ViaUtil — Imports non-exempt Util helper. -/\n"
                "theorem vu : 1 = 1 := rfl\n",
                encoding="utf-8",
            )
            ok_u, errs_u, _ = etp.verify_transitive_spdx_and_purity(
                ["PhysProof.Mathlib.ViaUtil"],
                root,
                allow_external_physproof={"PhysProof.Util.LeakingHelper"},
            )
            self.assertFalse(ok_u)
            self.assertTrue(any("SPDX-FIREWALL" in e for e in errs_u), errs_u)

            # PhysProof.Axioms.* is also traversed fail-closed
            (root / "PhysProof" / "Axioms").mkdir(parents=True, exist_ok=True)
            (root / "PhysProof" / "Axioms" / "BadAx.lean").write_text(
                "/- SPDX-License-Identifier: Apache-2.0 -/\ntheorem ba : 1 = 1 := rfl\n",
                encoding="utf-8",
            )
            (root / "PhysProof" / "Mathlib" / "ViaAxioms.lean").write_text(
                "import PhysProof.Axioms.BadAx\ntheorem va : 1 = 1 := rfl\n",
                encoding="utf-8",
            )
            ok_ax, errs_ax, _ = etp.verify_transitive_spdx_and_purity(
                ["PhysProof.Mathlib.ViaAxioms"],
                root,
                allow_external_physproof={"PhysProof.Axioms.BadAx"},
            )
            self.assertFalse(ok_ax)
            self.assertTrue(any("SPDX-FIREWALL" in e for e in errs_ax), errs_ax)

    def test_tauceti_vendored_import_rejected_by_spdx_firewall(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_fake_repo(root)
            (root / "PhysProof" / "Mathlib" / "UsesTauCeti.lean").write_text(
                "import TauCeti.SU2\n"
                "/-! UsesTauCeti — Direct vendored TauCeti import. -/\n"
                "theorem t : 1 = 1 := rfl\n",
                encoding="utf-8",
            )
            ok, errs, _ = etp.verify_transitive_spdx_and_purity(["PhysProof.Mathlib.UsesTauCeti"], root)
            self.assertFalse(ok)
            self.assertTrue(any("SPDX-FIREWALL" in e and "TauCeti.SU2" in e for e in errs), errs)

            scan = etp.scan_cleanroom_candidates(root, prefixes=("PhysProof/Mathlib",))
            self.assertEqual(scan["rejected_count"], 1)
            self.assertEqual(scan["rejected"][0]["module"], "PhysProof.Mathlib.UsesTauCeti")

    def test_pr_loc_cap_rejects_oversized_slice(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_fake_repo(root)
            seeds: list[str] = []
            for idx in range(4):
                mod = f"PhysProof.Mathlib.BigMod{idx}"
                seeds.append(mod)
                decls = [
                    f"theorem big_{idx}_{j} (n : Nat) : n + 0 = n := by\n"
                    + "  have h : n + 0 = n := Nat.add_zero n\n" * 5
                    + "  exact h\n"
                    for j in range(95)
                ]
                (root / "PhysProof" / "Mathlib" / f"BigMod{idx}.lean").write_text(
                    "import Mathlib.Data.Nat.Basic\n"
                    f"/-! BigMod{idx} — PR cap test. -/\n"
                    + "\n".join(decls),
                    encoding="utf-8",
                )
            rep = etp.transpile_slice(
                slice_id="too-big-pr",
                target_repo="TauCetiProject/TauCeti",
                roadmap="OperatorTheory",
                target_prefix="TauCeti.Big",
                seed_mods=seeds,
                physproof_dir=root,
                out_dir=root / "out",
                max_loc=2500,
            )
            self.assertFalse(rep["ok"])
            self.assertTrue(any("PR-LOC-CAP" in e for e in rep["errors"]), rep)

    def test_tauceti_source_guard_rejects_lean_import_eval_and_nonlocal_macro(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_fake_repo(root)
            (root / "PhysProof" / "Mathlib" / "BadLeanImport.lean").write_text(
                "import Lean.Elab.Command\n"
                "/-! BadLeanImport — Forbidden Lean import. -/\n"
                "theorem ok_thm : 1 = 1 := rfl\n",
                encoding="utf-8",
            )
            rep_imp = etp.transpile_slice(
                slice_id="bad-lean-imp",
                target_repo="TauCetiProject/TauCeti",
                roadmap="OperatorTheory",
                target_prefix="TauCeti.Bad",
                seed_mods=["PhysProof.Mathlib.BadLeanImport"],
                physproof_dir=root,
                out_dir=root / "out",
            )
            self.assertFalse(rep_imp["ok"])
            self.assertTrue(any("TAUCETI-SOURCE-GUARD" in e for e in rep_imp["errors"]), rep_imp)

            (root / "PhysProof" / "Mathlib" / "BadEval.lean").write_text(
                "import Mathlib.Data.Nat.Basic\n"
                "/-! BadEval — Forbidden #eval command. -/\n"
                "#eval 1 + 1\n"
                "theorem ok_thm : 1 = 1 := rfl\n",
                encoding="utf-8",
            )
            rep_eval = etp.transpile_slice(
                slice_id="bad-eval",
                target_repo="TauCetiProject/TauCeti",
                roadmap="OperatorTheory",
                target_prefix="TauCeti.Bad",
                seed_mods=["PhysProof.Mathlib.BadEval"],
                physproof_dir=root,
                out_dir=root / "out",
            )
            self.assertFalse(rep_eval["ok"])
            self.assertTrue(any("TAUCETI-SOURCE-GUARD" in e for e in rep_eval["errors"]), rep_eval)

            (root / "PhysProof" / "Mathlib" / "BadMacro.lean").write_text(
                "import Mathlib.Data.Nat.Basic\n"
                "/-! BadMacro — Nonlocal macro declaration. -/\n"
                "macro \"my_bad_tac\" : tactic => `(tactic| rfl)\n"
                "theorem ok_thm : 1 = 1 := rfl\n",
                encoding="utf-8",
            )
            rep_mac = etp.transpile_slice(
                slice_id="bad-macro",
                target_repo="TauCetiProject/TauCeti",
                roadmap="OperatorTheory",
                target_prefix="TauCeti.Bad",
                seed_mods=["PhysProof.Mathlib.BadMacro"],
                physproof_dir=root,
                out_dir=root / "out",
            )
            self.assertFalse(rep_mac["ok"])
            self.assertTrue(any("TAUCETI-SOURCE-GUARD" in e for e in rep_mac["errors"]), rep_mac)

            # Positive: local macro and whole-line set_option doc.verso true are permitted by TauCeti/AGENTS.md
            self.assertEqual(
                etp.check_tauceti_source_guard(
                    "TauCeti.Good",
                    "module\npublic import Mathlib.Data.Nat.Basic\nset_option doc.verso true\n"
                    "local macro \"ok_tac\" : tactic => `(tactic| rfl)\n",
                ),
                [],
            )

    def test_emitted_docstrings_and_headers_wrap_within_100_chars_and_audit_long_decls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_fake_repo(root)
            long_name = "canonical_symplectic_hamiltonian_euler_lagrange_equiv"
            long_proof = "\n".join(["  have h : n + 0 = n := Nat.add_zero n"] * 205)
            (root / "PhysProof" / "Mathlib" / "StyleCheck.lean").write_text(
                "import Mathlib.Data.Nat.Basic\n"
                "/-! Style Check — Very long module thesis sentence that would exceed one hundred characters "
                "when emitted unwrapped inside a TauCeti module header docstring block. -/\n"
                f"theorem {long_name} (n : Nat) : n + 0 = n := by\n"
                f"{long_proof}\n"
                "  exact Nat.add_zero n\n",
                encoding="utf-8",
            )
            out_d = root / "out"
            rep = etp.transpile_slice(
                slice_id="style-check",
                target_repo="TauCetiProject/TauCeti",
                roadmap="OneStepMethodsForODEs",
                target_prefix="TauCeti.Style",
                seed_mods=["PhysProof.Mathlib.StyleCheck"],
                physproof_dir=root,
                out_dir=out_d,
            )
            self.assertTrue(rep["ok"], rep)
            self.assertTrue(rep["tauceti_source_guard_verified"])
            self.assertEqual(rep["long_lines_gt_100_total"], 0)
            self.assertEqual(rep["long_declarations_gt_200_total"], 1)
            emitted = (out_d / "style-check" / rep["files"][0]["relpath"]).read_text(encoding="utf-8")
            self.assertTrue(all(len(ln) <= 100 for ln in emitted.splitlines()))
            pr_md = (out_d / "style-check" / "PR_DESCRIPTION.md").read_text(encoding="utf-8")
            self.assertIn("Quality pass:\n- Q1 Mathlib duplicates:", pr_md)
            self.assertIn("- Q5 Proofs of at most 50 lines: declined", pr_md)


if __name__ == "__main__":
    unittest.main()
