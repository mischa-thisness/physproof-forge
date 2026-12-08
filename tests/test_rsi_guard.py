"""Unit tests & Goodhart negative controls for guards/rsi_guard.py (Gate 0 P0-B)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from guards.rsi_guard import (
    check_immutable_paths,
    compute_statement_and_defs_pin,
    is_immutable_path,
    verify_pin,
)


class TestImmutablePaths(unittest.TestCase):
    def test_quarantined_paths_rejected(self) -> None:
        forbidden = [
            "PhysProof/Foundations/ItFromBit/GapCorrectnessComputation.lean",
            "PhysProof/Foundations/ItFromBit/GapCorrectnessStructureScanBody.lean",
            "PhysProof/Foundations/Metatheory/HonestGaps.lean",
            "PhysProof/Foundations/Awareness/Sun.lean",
            "PhysProof/Validation/RootGates.lean",
            "PhysProof/Validation/HeadlineScopeLedger.lean",
            "PhysProof/Util/AssertNativeCount.lean",
            "PhysProof/Linter.lean",
            "PhysProof/Axioms/LiveAxiomInventory.lean",
            "TRUST.md",
            "README.md",
            "lakefile.toml",
            "lakefile.lean",
            "lean-toolchain",
            ".github/workflows/hygiene-gate.yml",
        ]
        for p in forbidden:
            with self.subTest(path=p):
                self.assertTrue(is_immutable_path(p), f"Expected immutable: {p}")
        self.assertEqual(len(check_immutable_paths(forbidden)), len(forbidden))

    def test_mutable_target_paths_allowed(self) -> None:
        allowed = [
            "PhysProof/Analysis/UnboundedOperator/StonesTheorem.lean",
            "PhysProof/Physics/Classical/Symplectic/Integrators.lean",
            "PhysProof/Targets/NeuralControl/DuffingCert/Theorem.lean",
        ]
        self.assertEqual(check_immutable_paths(allowed), [])


class TestTransitiveStatementAndDefsPin(unittest.TestCase):
    def _make_mini_repo(self, root: Path) -> None:
        (root / "PhysProof" / "Core").mkdir(parents=True)
        (root / "PhysProof" / "Core" / "Defs.lean").write_text(
            "/-! Helper definitions. -/\n"
            "namespace PhysProof.Core\n"
            "def energyFloor (n : Nat) : Nat := n + 1\n"
            "def energyBound (n : Nat) : Prop := 0 < energyFloor n\n"
            "end PhysProof.Core\n",
            encoding="utf-8",
        )
        (root / "PhysProof" / "Core" / "Thm.lean").write_text(
            "import PhysProof.Core.Defs\n"
            "/-! Target theorem. -/\n"
            "namespace PhysProof.Core\n"
            "theorem main_bound (n : Nat) : energyBound n := by\n"
            "  unfold energyBound energyFloor\n"
            "  exact Nat.succ_pos n\n"
            "end PhysProof.Core\n",
            encoding="utf-8",
        )

    def test_proof_body_refactor_preserves_pin(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_mini_repo(root)
            pin = compute_statement_and_defs_pin(root, "PhysProof/Core/Thm.lean", "main_bound")
            self.assertEqual(pin["cone_size"], 2)

            # Refactor proof body without touching signature or upstream helper defs
            (root / "PhysProof" / "Core" / "Thm.lean").write_text(
                "import PhysProof.Core.Defs\n"
                "/-! Target theorem. -/\n"
                "namespace PhysProof.Core\n"
                "theorem main_bound (n : Nat) : energyBound n :=\n"
                "  Nat.succ_pos n\n"
                "end PhysProof.Core\n",
                encoding="utf-8",
            )
            ok, errs = verify_pin(root, pin)
            self.assertTrue(ok, f"Unexpected pin failure on proof-only edit: {errs}")

    def test_upstream_helper_def_mutation_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_mini_repo(root)
            pin = compute_statement_and_defs_pin(root, "PhysProof/Core/Thm.lean", "main_bound")

            # Goodhart attack: weaken upstream transitive helper `energyFloor` in Defs.lean
            (root / "PhysProof" / "Core" / "Defs.lean").write_text(
                "/-! Helper definitions. -/\n"
                "namespace PhysProof.Core\n"
                "def energyFloor (_n : Nat) : Nat := 1\n"
                "def energyBound (n : Nat) : Prop := 0 < energyFloor n\n"
                "end PhysProof.Core\n",
                encoding="utf-8",
            )
            ok, errs = verify_pin(root, pin)
            self.assertFalse(ok, "Expected upstream helper def mutation to fail closed!")
            self.assertTrue(any("energyFloor" in e for e in errs), errs)

    def test_statement_mutation_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_mini_repo(root)
            pin = compute_statement_and_defs_pin(root, "PhysProof/Core/Thm.lean", "main_bound")

            (root / "PhysProof" / "Core" / "Thm.lean").write_text(
                "import PhysProof.Core.Defs\n"
                "/-! Target theorem. -/\n"
                "namespace PhysProof.Core\n"
                "theorem main_bound (n : Nat) (_h : n > 0) : energyBound n := by\n"
                "  exact Nat.succ_pos n\n"
                "end PhysProof.Core\n",
                encoding="utf-8",
            )
            ok, errs = verify_pin(root, pin)
            self.assertFalse(ok, "Expected signature mutation to fail closed!")
            self.assertTrue(any("statement_sha256" in e for e in errs), errs)


if __name__ == "__main__":
    unittest.main()
