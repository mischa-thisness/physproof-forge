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

    def test_path_traversal_and_case_folded_quarantine(self) -> None:
        from guards.rsi_guard import main as rsi_main

        bypass_attempts = [
            "PhysProof/Targets/../Linter.lean",
            "PhysProof/./Linter.lean",
            "PhysProof//Validation//RootGates.lean",
            "physproof/linter.lean",
            "trust.md",
            ".GITHUB/workflows/ci.yml",
            "physproof/foundations/itfrombit/gapcorrectnesscomputation.lean",
        ]
        for p in bypass_attempts:
            with self.subTest(path=p):
                self.assertTrue(is_immutable_path(p), f"Expected traversal/case-folded path quarantined: {p}")
        # Zero-arg check-paths / check-allowlist CLI invocations must fail closed (rc=2)
        self.assertEqual(rsi_main(["check-paths"]), 2)
        self.assertEqual(rsi_main(["check-allowlist"]), 2)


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
        # energyBound leads to energyFloor, so a head that the guard passes over hides both
        for head in ("", "public ", "nonrec ", "@[reducible] public ", "open Nat in "):
            with self.subTest(head=head), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                self._make_mini_repo(root)
                defs = root / "PhysProof" / "Core" / "Defs.lean"
                original = defs.read_text(encoding="utf-8").replace("def energyBound", f"{head}def energyBound")
                defs.write_text(original, encoding="utf-8")
                pin = compute_statement_and_defs_pin(root, "PhysProof/Core/Thm.lean", "main_bound")
                self.assertEqual(pin["cone_size"], 2)

                defs.write_text(original.replace("(n : Nat) : Nat := n + 1", "(_n : Nat) : Nat := 1"), encoding="utf-8")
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

    def test_dot_projection_prefix_variable_section_and_char_lexer_hardening(self) -> None:
        """Audit regression: dot-projection prefix (`verifiedBundle.candidate`), `variable`, `section`, and `'\"'`."""
        from guards.rsi_guard import normalize_rel_path, strip_lean_comments

        # 1. Leading '-' filename injection rejected
        with self.assertRaises(ValueError):
            normalize_rel_path("--help")
        with self.assertRaises(ValueError):
            normalize_rel_path("-h")

        # 2. Char literal '"' + line comment '-- " /-' must NOT open a fake block comment
        tricky = "def q : Char := '\"' -- \" /-\ndef liveCode : Nat := 42\n-- -/\n"
        cleaned = strip_lean_comments(tricky)
        self.assertIn("def liveCode : Nat := 42", cleaned)

        # 3. Dot-projection prefix (`bundle.val`), unnamed `section ... end`, and `variable` injection
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "PhysProof" / "Core").mkdir(parents=True)
            (root / "PhysProof" / "Core" / "Bundle.lean").write_text(
                "/-! Bundle projection fixture. -/\n"
                "namespace PhysProof.Core\n"
                "structure Box where\n"
                "  val : Nat\n"
                "section LocalSec\n"
                "def innerSpec : Nat := 7\n"
                "end LocalSec\n"
                "def verifiedBundle : Box := { val := innerSpec }\n"
                "theorem bundle_ok : verifiedBundle.val = 7 := rfl\n"
                "end PhysProof.Core\n",
                encoding="utf-8",
            )
            pin = compute_statement_and_defs_pin(root, "PhysProof/Core/Bundle.lean", "bundle_ok")
            cone_names = {e["name"] for e in pin["cone"]}
            self.assertIn("PhysProof.Core.verifiedBundle", cone_names)
            self.assertIn("PhysProof.Core.innerSpec", cone_names)

            # Injecting `variable {h_cheat : 0 = 1}` must break statement_and_defs_sha256
            (root / "PhysProof" / "Core" / "Bundle.lean").write_text(
                "/-! Bundle projection fixture. -/\n"
                "namespace PhysProof.Core\n"
                "variable {h_cheat : (0 : Nat) = 1}\n"
                "structure Box where\n"
                "  val : Nat\n"
                "section LocalSec\n"
                "def innerSpec : Nat := 7\n"
                "end LocalSec\n"
                "def verifiedBundle : Box := { val := innerSpec }\n"
                "theorem bundle_ok : verifiedBundle.val = 7 := by cases h_cheat\n"
                "end PhysProof.Core\n",
                encoding="utf-8",
            )
            ok_v, errs_v = verify_pin(root, pin)
            self.assertFalse(ok_v, f"Expected variable injection to break pin: {errs_v}")

    def test_prelude_header_injection_fails_closed(self) -> None:
        """lean4#17202 negative control: injecting `prelude` or `module prelude` MUST fail closed."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_mini_repo(root)
            # Benign identifier named `prelude` after `import` must NOT trip pin
            (root / "PhysProof" / "Core" / "Defs.lean").write_text(
                "import Init\n"
                "/-! Helper definitions with benign prelude ident. -/\n"
                "namespace PhysProof.Core\n"
                "def prelude : Nat := 1\n"
                "def energyFloor (n : Nat) : Nat := n + prelude\n"
                "def energyBound (n : Nat) : Prop := 0 < energyFloor n\n"
                "end PhysProof.Core\n",
                encoding="utf-8",
            )
            pin = compute_statement_and_defs_pin(root, "PhysProof/Core/Thm.lean", "main_bound")
            ok_clean, errs_clean = verify_pin(root, pin)
            self.assertTrue(ok_clean, f"False positive on benign `def prelude`: {errs_clean}")

            # 1. Injecting bare `prelude`, `module prelude`, or BOM+`prelude` into target file MUST fail closed
            for header in (
                "prelude\n",
                "/-! Leading doc. -/\nprelude\n",
                "module prelude\n",
                "\ufeffprelude\n",
            ):
                with self.subTest(header=header):
                    (root / "PhysProof" / "Core" / "Thm.lean").write_text(
                        header
                        + "import PhysProof.Core.Defs\n"
                        "/-! Target theorem. -/\n"
                        "namespace PhysProof.Core\n"
                        "inductive Bool.true.{u} : Type (u + 1)\n"
                        "theorem main_bound (n : Nat) : energyBound n := Nat.succ_pos n\n"
                        "end PhysProof.Core\n",
                        encoding="utf-8",
                    )
                    ok_bad, errs_bad = verify_pin(root, pin)
                    self.assertFalse(ok_bad, f"Expected `{header.strip()}` injection to fail closed!")
                    self.assertTrue(any("forbidden_prelude_header" in e for e in errs_bad), errs_bad)

            # 2. Restoring target and injecting `prelude` into an imported transitive module MUST also fail closed
            (root / "PhysProof" / "Core" / "Thm.lean").write_text(
                "import PhysProof.Core.Defs\n"
                "/-! Target theorem. -/\n"
                "namespace PhysProof.Core\n"
                "theorem main_bound (n : Nat) : energyBound n := Nat.succ_pos n\n"
                "end PhysProof.Core\n",
                encoding="utf-8",
            )
            (root / "PhysProof" / "Core" / "Defs.lean").write_text(
                "prelude\n"
                "/-! Poisoned transitive import. -/\n"
                "namespace PhysProof.Core\n"
                "def energyFloor (n : Nat) : Nat := n + 1\n"
                "def energyBound (n : Nat) : Prop := 0 < energyFloor n\n"
                "end PhysProof.Core\n",
                encoding="utf-8",
            )
            ok_dep, errs_dep = verify_pin(root, pin)
            self.assertFalse(ok_dep, "Expected transitive `prelude` import injection to fail closed!")
            self.assertTrue(any("forbidden_prelude_header" in e for e in errs_dep), errs_dep)

    def test_pin_schema_mismatch_and_custom_project_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_mini_repo(root)
            pin = compute_statement_and_defs_pin(root, "PhysProof/Core/Thm.lean", "main_bound")
            bad_schema = dict(pin)
            bad_schema["schema"] = "physproof-rsi-pin/v1"
            ok_s, errs_s = verify_pin(root, bad_schema)
            self.assertFalse(ok_s)
            self.assertTrue(any("unsupported_pin_schema" in e for e in errs_s), errs_s)

            # Custom project prefix (e.g. PhysProofISA.*) followed transitively
            (root / "PhysProofISA").mkdir()
            (root / "PhysProofISA" / "Spec.lean").write_text(
                "namespace PhysProofISA\ndef wordBits : Nat := 64\nend PhysProofISA\n",
                encoding="utf-8",
            )
            (root / "PhysProofISA" / "Proof.lean").write_text(
                "import PhysProofISA.Spec\nnamespace PhysProofISA\ntheorem isa_ok : wordBits = 64 := rfl\nend PhysProofISA\n",
                encoding="utf-8",
            )
            isa_pin = compute_statement_and_defs_pin(
                root,
                "PhysProofISA/Proof.lean",
                "isa_ok",
                project_prefixes=("PhysProofISA",),
            )
            self.assertEqual(isa_pin["cone_size"], 1)
            (root / "PhysProofISA" / "Spec.lean").write_text(
                "namespace PhysProofISA\ndef wordBits : Nat := 32\nend PhysProofISA\n",
                encoding="utf-8",
            )
            ok_isa, _ = verify_pin(root, isa_pin, project_prefixes=("PhysProofISA",))
            self.assertFalse(ok_isa)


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

    def test_pple_v1_chain_tip_forgery_and_empty_episodes_rejected(self) -> None:
        import struct
        import zlib

        raw, _ = encode_pple_v1_index(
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
            cells=[],
        )
        # Forge header chain_tip AND recompute valid CRC32 -> must still fail closed with code=10!
        forged = bytearray(raw[:-4])
        forged[32:64] = b"\xaa" * 32
        new_crc = zlib.crc32(bytes(forged)) & 0xFFFFFFFF
        forged.extend(struct.pack("<I", new_crc))
        ok_f, errs_f = validate_pple_v1_index_bytes(bytes(forged))
        self.assertFalse(ok_f)
        self.assertTrue(any("code=10" in e for e in errs_f), errs_f)

        # Encoding a cell when episodes == [] must raise ValueError (matching edge.wasm code=7)
        with self.assertRaises(ValueError):
            encode_pple_v1_index(
                episodes=[],
                cells=[PpleCell(0, 0, 0.0, 1.0, "orphan-cell", 0x40, 1796767200000)],
            )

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
