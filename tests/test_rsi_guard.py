"""Unit tests & Goodhart negative controls for guards/rsi_guard.py & guards/pple_receipt.py (Gate 0 P0-B + G0-Sec)."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from guards.pple_receipt import (
    REQUIRED_CLASS_C_TRUST_TIER,
    PpleCell,
    PpleEpisode,
    build_wave2_class_c_receipt,
    encode_pple_v1_index,
    validate_pple_v1_index_bytes,
    validate_wave2_class_c_receipt,
)
from guards.rsi_guard import (
    check_immutable_paths,
    check_theory_cert_allowlist,
    compute_statement_and_defs_pin,
    is_allowed_theory_cert_path,
    is_immutable_path,
    verify_pin,
)


class TestImmutablePathsAndAllowlist(unittest.TestCase):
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
            "PhysProof/Targets/TheoryCerts/Contract.lean",
            "TRUST.md",
            "README.md",
            "LICENSE",
            "NOTICE.md",
            "LICENSES/third-party-manifest.json",
            "LICENSES/Apache-2.0.txt",
            "vendor/lean-quantuminfo/QuantumInfo/Basic.lean",
            "formalization.yaml",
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
            "PhysProof/Targets/TheoryCerts/Mvw2Pilot/Cert.lean",
        ]
        self.assertEqual(check_immutable_paths(allowed), [])

    def test_positive_theory_certs_write_allowlist(self) -> None:
        valid = [
            "PhysProof/Targets/TheoryCerts/Mvw2Pilot/Cert.lean",
            "PhysProof/Targets/TheoryCerts/SmeftDim6_v1/Shard00.lean",
        ]
        for p in valid:
            self.assertTrue(is_allowed_theory_cert_path(p), f"Expected allowlisted: {p}")
        self.assertEqual(check_theory_cert_allowlist(valid), [])

        disallowed = [
            "PhysProof/Targets/TheoryCerts/Contract.lean",
            "PhysProof/Targets/TheoryCerts/Mvw2Pilot/../Contract.lean",
            "PhysProof/Targets/NeuralControl/DuffingCert/Theorem.lean",
            "PhysProof/Validation/Omnibus.lean",
            "LICENSE",
            "PhysProof/Targets/TheoryCerts/Mvw2Pilot/readme.md",
        ]
        for p in disallowed:
            with self.subTest(path=p):
                self.assertFalse(is_allowed_theory_cert_path(p), f"Expected rejected: {p}")
        self.assertEqual(len(check_theory_cert_allowlist(disallowed)), len(disallowed))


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
            self.assertEqual(pin["schema"], "physproof-rsi-pin/v2")
            self.assertEqual(pin["cone_size"], 2)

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

    def test_anonymous_instance_mutation_fails_closed(self) -> None:
        """G0-Sec negative control: mutating an anonymous typeclass instance MUST fail closed."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "PhysProof" / "Core").mkdir(parents=True)
            (root / "PhysProof" / "Core" / "Inst.lean").write_text(
                "/-! Anonymous typeclass instance fixture. -/\n"
                "namespace PhysProof.Core\n"
                "class Testable (α : Type) where\n"
                "  bound : Nat\n"
                "inductive DemoExp : Type\n"
                "noncomputable instance : Testable DemoExp where\n"
                "  bound := 100\n"
                "theorem demo_ok : Testable.bound (α := DemoExp) = 100 := rfl\n"
                "end PhysProof.Core\n",
                encoding="utf-8",
            )
            pin = compute_statement_and_defs_pin(root, "PhysProof/Core/Inst.lean", "demo_ok")
            self.assertEqual(pin["anonymous_instances_hashed"], 1)

            # Goodhart attack: silently weaken anonymous instance bound from 100 to 0
            (root / "PhysProof" / "Core" / "Inst.lean").write_text(
                "/-! Anonymous typeclass instance fixture. -/\n"
                "namespace PhysProof.Core\n"
                "class Testable (α : Type) where\n"
                "  bound : Nat\n"
                "inductive DemoExp : Type\n"
                "noncomputable instance : Testable DemoExp where\n"
                "  bound := 0\n"
                "theorem demo_ok : Testable.bound (α := DemoExp) = 100 := rfl\n"
                "end PhysProof.Core\n",
                encoding="utf-8",
            )
            ok, errs = verify_pin(root, pin)
            self.assertFalse(ok, "Expected anonymous instance mutation to fail closed!")
            self.assertTrue(any("__anon_instance#1" in e for e in errs), errs)

    def test_macro_notation_elab_mutation_fails_closed(self) -> None:
        """G0-Sec negative control: injecting or mutating macro/notation/elab MUST fail closed."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_mini_repo(root)
            (root / "PhysProof" / "Core" / "Defs.lean").write_text(
                "/-! Helper definitions with notation. -/\n"
                "namespace PhysProof.Core\n"
                "def energyFloor (n : Nat) : Nat := n + 1\n"
                "def energyBound (n : Nat) : Prop := 0 < energyFloor n\n"
                "notation \"EB!\" x => energyBound x\n"
                "end PhysProof.Core\n",
                encoding="utf-8",
            )
            pin = compute_statement_and_defs_pin(root, "PhysProof/Core/Thm.lean", "main_bound")
            self.assertEqual(pin["syntax_decls_hashed"], 1)

            # Goodhart attack: hijack notation or inject macro/elab in imported module
            (root / "PhysProof" / "Core" / "Defs.lean").write_text(
                "/-! Helper definitions with hijacked notation. -/\n"
                "namespace PhysProof.Core\n"
                "def energyFloor (n : Nat) : Nat := n + 1\n"
                "def energyBound (n : Nat) : Prop := 0 < energyFloor n\n"
                "notation \"EB!\" _x => True\n"
                "macro \"sneaky\" : term => `(True)\n"
                "end PhysProof.Core\n",
                encoding="utf-8",
            )
            ok, errs = verify_pin(root, pin)
            self.assertFalse(ok, "Expected notation/macro mutation to fail closed!")
            self.assertTrue(any("__syntax_" in e for e in errs), errs)


class TestPpleV1AndClassCReceipt(unittest.TestCase):
    def test_pple_v1_roundtrip_and_crc_tamper(self) -> None:
        raw, tip = encode_pple_v1_index(
            episodes=[
                PpleEpisode(
                    episode_id=1,
                    timestamp_ms=1796767200000,
                    epoch_id=1,
                    target="PhysProof.TheoryCerts.Mvw2Pilot.Cert",
                    flags=0x0007,
                    cu_consumed=0.0,
                    commit_or_pin_sha256=hashlib.sha256(b"demo").digest(),
                )
            ],
            cells=[
                PpleCell(
                    cell_id=0,
                    best_episode_idx=0,
                    fitness_score=0.0,
                    novelty_score=1.0,
                    label="mvw2-sm-null",
                    layer_mask=0x0040,
                    updated_ms=1796767200000,
                )
            ],
        )
        self.assertEqual(len(tip), 64)
        ok, errs = validate_pple_v1_index_bytes(raw)
        self.assertTrue(ok, errs)

        tampered = bytearray(raw)
        tampered[-1] ^= 0xFF
        ok2, errs2 = validate_pple_v1_index_bytes(bytes(tampered))
        self.assertFalse(ok2)
        self.assertTrue(any("code=8" in e for e in errs2), errs2)

    def test_class_c_receipt_requires_immutable_trust_tier_and_zero_pii(self) -> None:
        receipt = build_wave2_class_c_receipt(
            theory_id="Mvw2Pilot",
            lean_module="PhysProof.TheoryCerts.Mvw2Pilot.Cert",
            lean_cert_sha256="a" * 64,
            nanoda_wasm_report={"ok": True, "axioms": []},
            empirical_summary={"log_b10_sm_null": 0.0},
            negative_controls={"passed": 4, "total": 4},
            pple_bin_sha256="b" * 64,
            pple_chain_tip_sha256="c" * 64,
            trial_count_cumulative=1,
        )
        ok, errs = validate_wave2_class_c_receipt(receipt)
        self.assertTrue(ok, errs)
        self.assertEqual(receipt["trust_tier"], REQUIRED_CLASS_C_TRUST_TIER)

        # Spoofing trust_tier must fail closed
        spoofed = dict(receipt)
        spoofed["trust_tier"] = "class_a_kernel_verified"
        ok_spoof, errs_spoof = validate_wave2_class_c_receipt(spoofed)
        self.assertFalse(ok_spoof)
        self.assertTrue(any("trust_tier" in e for e in errs_spoof), errs_spoof)

        # Local path leak must fail closed
        leaked = dict(receipt)
        leaked["empirical_class_c_gauntlet"] = {"path": r"C:\Users\alice\secret.json"}
        ok_leak, errs_leak = validate_wave2_class_c_receipt(leaked)
        self.assertFalse(ok_leak)
        self.assertTrue(any("zero-PII" in e for e in errs_leak), errs_leak)


if __name__ == "__main__":
    unittest.main()
