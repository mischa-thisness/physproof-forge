"""Unit and end-to-end dual-Wasm tests for pure-Peano CIC_0 Landauer erasure certificates."""
from __future__ import annotations

import copy
from pathlib import Path
import shutil
import tempfile
import unittest

from campaigns.landauer_erasure_cert import (
    default_landauer_certificate_specs,
    generate_landauer_erasure_receipt,
)
from campaigns.magic_polytope_cert import locate_noetheron_wasm
from forge.nanoda_fastpath import locate_kernel, resolve_default_kernel_wasm
from guards.landauer_erasure_guard import (
    KERNEL_AUTHORITY,
    SCHEMA_LANDAUER_ERASURE_RECEIPT,
    LandauerErasureGuardError,
    validate_landauer_cert_receipt,
    validate_landauer_erasure_spec,
)


def _valid_spec_kwargs() -> dict:
    return {
        "table": (1, 1, 1, 0),
        "target_output": 1,
        "bath_in": 1,
        "bath_out": 2,
    }


def _valid_receipt() -> dict:
    return {
        "schema": SCHEMA_LANDAUER_ERASURE_RECEIPT,
        "kernel_authority": KERNEL_AUTHORITY,
        "certificates": [
            {
                "id": "landauer_2bit_nand_fiber",
                "decl": "LandauerErasure.cert_landauer_2bit_nand_fiber",
                "tier": "zero_axiom",
                "axioms": [],
                "quots_used": [],
                "opaques_used": [],
                "kernel_wasm_ok": True,
                "kernel_proves_target": True,
                "kernel_changed_builtins": [],
                "kernel_wasm_ms": 14.2,
                "noetheron_wasm_ok": True,
                "noetheron_flags": 0,
                "noetheron_wasm_ms": 0.9,
            }
        ],
        "tamper_mutants": [
            {"id": "mutant_reversible_not_gate", "rejected": True},
            {"id": "mutant_sufficient_bath_capacity", "rejected": True},
            {"id": "mutant_corrupted_bdag_crc", "rejected": True},
            {"id": "mutant_smuggled_axiom", "rejected": True},
        ],
    }


class TestLandauerErasureGuard(unittest.TestCase):
    def test_valid_landauer_spec_passes(self) -> None:
        out = validate_landauer_erasure_spec(**_valid_spec_kwargs())
        self.assertEqual(out["domain_size"], 4)
        self.assertEqual(out["distinct_outputs"], 2)
        self.assertEqual(out["fiber_size"], 3)
        self.assertEqual(out["required_bath_out"], 3)
        self.assertEqual(out["deficit"], 1)
        self.assertAlmostEqual(out["min_bath_entropy_bits"], 1.584963, places=5)

    def test_rejects_float_or_bool_or_negative_entries(self) -> None:
        bad = _valid_spec_kwargs()
        bad["table"] = (1.0, 1, 1, 0)
        with self.assertRaises(LandauerErasureGuardError):
            validate_landauer_erasure_spec(**bad)
        bad2 = _valid_spec_kwargs()
        bad2["bath_out"] = True
        with self.assertRaises(LandauerErasureGuardError):
            validate_landauer_erasure_spec(**bad2)
        bad3 = _valid_spec_kwargs()
        bad3["table"] = (-1, 1, 1, 0)
        with self.assertRaises(LandauerErasureGuardError):
            validate_landauer_erasure_spec(**bad3)

    def test_rejects_nonpositive_bath_sizes(self) -> None:
        bad = _valid_spec_kwargs()
        bad["bath_in"] = 0
        with self.assertRaises(LandauerErasureGuardError):
            validate_landauer_erasure_spec(**bad)
        bad2 = _valid_spec_kwargs()
        bad2["bath_out"] = 0
        with self.assertRaises(LandauerErasureGuardError):
            validate_landauer_erasure_spec(**bad2)

    def test_rejects_reversible_gate_without_collision(self) -> None:
        with self.assertRaises(LandauerErasureGuardError):
            validate_landauer_erasure_spec(table=(1, 0), target_output=0, bath_in=2, bath_out=1)

    def test_rejects_sufficient_bath_capacity(self) -> None:
        bad = _valid_spec_kwargs()
        bad["bath_out"] = 3
        with self.assertRaises(LandauerErasureGuardError):
            validate_landauer_erasure_spec(**bad)

    def test_valid_receipt_passes(self) -> None:
        validate_landauer_cert_receipt(_valid_receipt())

    def test_rejects_nonzero_kernel_authority(self) -> None:
        rec = copy.deepcopy(_valid_receipt())
        rec["kernel_authority"] = 1
        with self.assertRaises(LandauerErasureGuardError):
            validate_landauer_cert_receipt(rec)

    def test_rejects_non_zero_axiom_or_smuggled_axiom(self) -> None:
        rec = copy.deepcopy(_valid_receipt())
        rec["certificates"][0]["axioms"] = ["propext"]
        with self.assertRaises(LandauerErasureGuardError):
            validate_landauer_cert_receipt(rec)
        rec2 = copy.deepcopy(_valid_receipt())
        rec2["certificates"][0]["tier"] = "standard"
        with self.assertRaises(LandauerErasureGuardError):
            validate_landauer_cert_receipt(rec2)

    def test_rejects_changed_builtins_or_unproved_target(self) -> None:
        rec = copy.deepcopy(_valid_receipt())
        rec["certificates"][0]["kernel_changed_builtins"] = ["Nat.add"]
        with self.assertRaises(LandauerErasureGuardError):
            validate_landauer_cert_receipt(rec)
        rec2 = copy.deepcopy(_valid_receipt())
        rec2["certificates"][0]["kernel_proves_target"] = False
        with self.assertRaises(LandauerErasureGuardError):
            validate_landauer_cert_receipt(rec2)

    def test_rejects_nonzero_noetheron_flags(self) -> None:
        rec = copy.deepcopy(_valid_receipt())
        rec["certificates"][0]["noetheron_flags"] = 1
        with self.assertRaises(LandauerErasureGuardError):
            validate_landauer_cert_receipt(rec)

    def test_rejects_wasm_latency_over_200ms(self) -> None:
        rec = copy.deepcopy(_valid_receipt())
        rec["certificates"][0]["kernel_wasm_ms"] = 205.0
        with self.assertRaises(LandauerErasureGuardError):
            validate_landauer_cert_receipt(rec)
        rec2 = copy.deepcopy(_valid_receipt())
        rec2["certificates"][0]["noetheron_wasm_ms"] = 250.0
        with self.assertRaises(LandauerErasureGuardError):
            validate_landauer_cert_receipt(rec2)

    def test_rejects_survived_or_insufficient_tamper_mutants(self) -> None:
        rec = copy.deepcopy(_valid_receipt())
        rec["tamper_mutants"][0]["rejected"] = False
        with self.assertRaises(LandauerErasureGuardError):
            validate_landauer_cert_receipt(rec)
        rec2 = copy.deepcopy(_valid_receipt())
        rec2["tamper_mutants"] = rec2["tamper_mutants"][:2]
        with self.assertRaises(LandauerErasureGuardError):
            validate_landauer_cert_receipt(rec2)


class TestLandauerErasureCampaign(unittest.TestCase):
    def test_all_default_specs_validate(self) -> None:
        specs = default_landauer_certificate_specs()
        self.assertEqual(len(specs), 4)
        for spec in specs:
            res = validate_landauer_erasure_spec(
                table=spec.table,
                target_output=spec.target_output,
                bath_in=spec.bath_in,
                bath_out=spec.bath_out,
            )
            self.assertGreaterEqual(res["deficit"], 1, spec.cert_id)

    def test_end_to_end_dual_wasm_and_tamper_mutants(self) -> None:
        if shutil.which("node") is None or resolve_default_kernel_wasm() is None:
            self.skipTest("Node.js or a local kernel.wasm is not available")
        try:
            nwasm = locate_noetheron_wasm(None)
        except FileNotFoundError:
            self.skipTest("Local noetheron.wasm is not available")
        _, kwasm = locate_kernel(None)  # a kernel that is there but fails its self-test is an error, not a skip
        with tempfile.TemporaryDirectory(prefix="pp-landauer-e2e-") as td:
            receipt = generate_landauer_erasure_receipt(
                Path(td),
                kernel_wasm_path=kwasm,
                noetheron_wasm_path=nwasm,
            )
            validate_landauer_cert_receipt(receipt)
            self.assertEqual(len(receipt["certificates"]), 4)
            for cert in receipt["certificates"]:
                self.assertTrue(cert["kernel_proves_target"], cert["id"])
                self.assertEqual(cert["kernel_changed_builtins"], [], cert["id"])
                self.assertEqual(cert["noetheron_wasm_rc"], 0, cert["id"])
                self.assertEqual(cert["noetheron_flags"], 0, cert["id"])
                self.assertLess(cert["kernel_wasm_ms"], 200.0, cert["id"])
                self.assertLess(cert["noetheron_wasm_ms"], 200.0, cert["id"])
            self.assertEqual(len(receipt["tamper_mutants"]), 4)
            self.assertTrue(all(m["rejected"] for m in receipt["tamper_mutants"]))


if __name__ == "__main__":
    unittest.main()
