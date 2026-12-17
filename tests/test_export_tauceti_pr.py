import json
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS_DIR))
import export_tauceti_pr as etp


class TestExportTauCetiPr(unittest.TestCase):
    def test_spdx_firewall_blocks_protected_apache_and_sorries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "LICENSES").mkdir()
            (root / "LICENSES" / "third-party-manifest.json").write_text(
                json.dumps({"protected_files": ["PhysProof/Mathlib/SchurHadamard.lean"]}),
                encoding="utf-8",
            )
            (root / "PhysProof" / "Mathlib").mkdir(parents=True)
            (root / "PhysProof" / "Mathlib" / "SchurHadamard.lean").write_text(
                "import Mathlib.Data.Matrix.Basic\n/-! Schur — Hadamard. -/\ntheorem t : 1 = 1 := rfl\n",
                encoding="utf-8",
            )
            ok, errs, _ = etp.verify_transitive_spdx_and_purity(["PhysProof.Mathlib.SchurHadamard"], root)
            self.assertFalse(ok)
            self.assertTrue(any("SPDX-FIREWALL" in e for e in errs))

            (root / "PhysProof" / "Mathlib" / "BadSorry.lean").write_text(
                "import Mathlib.Data.Matrix.Basic\n/-! Bad — Sorry. -/\ntheorem s : 1 = 1 := by sorry\n",
                encoding="utf-8",
            )
            ok2, errs2, _ = etp.verify_transitive_spdx_and_purity(["PhysProof.Mathlib.BadSorry"], root)
            self.assertFalse(ok2)
            self.assertTrue(any("PURITY-FIREWALL" in e for e in errs2))

    def test_cleanroom_transpile_emits_module_and_docstrings_and_strips_set_option(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "LICENSES").mkdir()
            (root / "LICENSES" / "third-party-manifest.json").write_text(json.dumps({"protected_files": []}), encoding="utf-8")
            (root / "PhysProof" / "Mathlib").mkdir(parents=True)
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
            )
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["files"][0]["relpath"], "TauCeti/Test/CleanMod.lean")
            emitted = (out_d / "test-slice" / rep["files"][0]["relpath"]).read_text(encoding="utf-8")
            self.assertIn("\nmodule\n", emitted)
            self.assertIn("public import Mathlib.Data.Nat.Basic", emitted)
            self.assertNotIn("AssertPureKernel", emitted)
            self.assertNotIn("set_option", emitted)
            self.assertNotIn("assert_pure_kernel", emitted)
            self.assertIn("/-- Establishes `clean_add_zero`", emitted)


if __name__ == "__main__":
    unittest.main()
