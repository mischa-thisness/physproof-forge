"""Unit tests & adversarial negative controls for `--tier zero_axiom` (`CIC_0`) in guards/ndjson_pin.py."""
from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from guards.ndjson_pin import (
    audit_closure,
    main as ndjson_pin_main,
    parse_ndjson_lines,
    verify_ndjson_kernel_pin,
)
from tests.test_ndjson_pin import _canonical_propext_records


def _build_cic0_ndjson(
    *,
    target_kind: str = "thm",
    include_propext: bool = False,
    include_quot: bool = False,
    include_string_append_opaque: bool = False,
) -> list[str]:
    """Build a minimal `lean4export 3.1.0` NDJSON closure configurable for CIC_0 controls."""
    recs: list[dict[str, Any]] = [
        {
            "meta": {
                "exporter": {"name": "lean4export", "version": "3.1.0"},
                "format": {"version": "3.1.0"},
                "lean": {"version": "4.36.0", "githash": "0" * 40},
            }
        },
        # Names
        {"in": 1, "str": {"pre": 0, "str": "Nat"}},
        {"in": 2, "str": {"pre": 1, "str": "zero"}},
        {"in": 3, "str": {"pre": 1, "str": "succ"}},
        {"in": 4, "str": {"pre": 1, "str": "rec"}},
        {"in": 5, "str": {"pre": 0, "str": "Eq"}},
        {"in": 6, "str": {"pre": 5, "str": "refl"}},
        {"in": 7, "str": {"pre": 0, "str": "PhysProof"}},
        {"in": 8, "str": {"pre": 7, "str": "ZeroAxiom"}},
        {"in": 9, "str": {"pre": 8, "str": "target_decl"}},
        {"in": 10, "str": {"pre": 0, "str": "x"}},
        {"in": 11, "str": {"pre": 0, "str": "propext"}},
        {"in": 12, "str": {"pre": 0, "str": "Quot"}},
        {"in": 13, "str": {"pre": 0, "str": "String"}},
        {"in": 14, "str": {"pre": 13, "str": "Internal"}},
        {"in": 15, "str": {"pre": 14, "str": "append"}},
        {"in": 16, "str": {"pre": 0, "str": "u"}},
        # Levels
        {"il": 1, "succ": 0},
        {"il": 2, "param": 16},
        # Expressions
        {"ie": 0, "sort": 0},  # Prop
        {"ie": 1, "sort": 1},  # Type 0
        {"ie": 2, "const": {"name": 1, "us": []}},  # Nat
        {"ie": 3, "const": {"name": 2, "us": []}},  # Nat.zero
        {"ie": 4, "forallE": {"name": 10, "binderInfo": "default", "type": 2, "body": 2}},  # Nat -> Nat
        {"ie": 5, "const": {"name": 5, "us": [1]}},  # Eq.{1}
        {"ie": 6, "app": {"fn": 5, "arg": 2}},  # Eq Nat
        {"ie": 7, "app": {"fn": 6, "arg": 3}},  # Eq Nat Nat.zero
        {"ie": 8, "app": {"fn": 7, "arg": 3}},  # Eq Nat Nat.zero Nat.zero
        {"ie": 9, "const": {"name": 6, "us": [1]}},  # Eq.refl.{1}
        {"ie": 10, "app": {"fn": 9, "arg": 2}},
        {"ie": 11, "app": {"fn": 10, "arg": 3}},  # Eq.refl Nat Nat.zero
        {"ie": 12, "const": {"name": 11, "us": []}},  # propext
        {"ie": 13, "const": {"name": 12, "us": []}},  # Quot
        {"ie": 14, "const": {"name": 15, "us": []}},  # String.Internal.append
        {"ie": 15, "app": {"fn": 11, "arg": 12}},  # proof referencing propext
        {"ie": 16, "app": {"fn": 11, "arg": 13}},  # proof referencing Quot
        {"ie": 17, "app": {"fn": 11, "arg": 14}},  # proof referencing String.Internal.append
        {"ie": 18, "sort": 2},  # Sort u
        {"ie": 19, "bvar": 0},
        {"ie": 20, "bvar": 1},
        {"ie": 21, "const": {"name": 5, "us": [2]}},  # Eq.{u}
        {"ie": 22, "forallE": {"name": 10, "binderInfo": "default", "type": 20, "body": 0}},
        {"ie": 23, "forallE": {"name": 10, "binderInfo": "default", "type": 19, "body": 22}},
        {"ie": 24, "forallE": {"name": 10, "binderInfo": "implicit", "type": 18, "body": 23}},  # Eq.{u} ty
        {"ie": 25, "app": {"fn": 21, "arg": 20}},
        {"ie": 26, "app": {"fn": 25, "arg": 19}},
        {"ie": 27, "app": {"fn": 26, "arg": 19}},
        {"ie": 28, "forallE": {"name": 10, "binderInfo": "default", "type": 19, "body": 27}},
        {"ie": 29, "forallE": {"name": 10, "binderInfo": "implicit", "type": 18, "body": 28}},  # Eq.refl.{u} ty
        # Inductives: Nat and Eq
        {
            "inductive": {
                "types": [
                    {
                        "name": 1,
                        "levelParams": [],
                        "type": 1,
                        "numParams": 0,
                        "numIndices": 0,
                        "all": [1],
                        "ctors": [2, 3],
                        "isRec": True,
                        "isUnsafe": False,
                        "isReflexive": False,
                        "numNested": 0,
                    }
                ],
                "ctors": [
                    {
                        "name": 2,
                        "induct": 1,
                        "cidx": 0,
                        "numParams": 0,
                        "numFields": 0,
                        "levelParams": [],
                        "type": 2,
                        "isUnsafe": False,
                    },
                    {
                        "name": 3,
                        "induct": 1,
                        "cidx": 1,
                        "numParams": 0,
                        "numFields": 1,
                        "levelParams": [],
                        "type": 4,
                        "isUnsafe": False,
                    },
                ],
                "recs": [
                    {
                        "name": 4,
                        "all": [1],
                        "levelParams": [],
                        "type": 4,
                        "numParams": 0,
                        "numIndices": 0,
                        "numMotives": 1,
                        "numMinors": 2,
                        "k": False,
                        "isUnsafe": False,
                        "rules": [{"ctor": 2, "nfields": 0, "rhs": 3}],
                    }
                ],
            }
        },
        {
            "inductive": {
                "types": [
                    {
                        "name": 5,
                        "levelParams": [16],
                        "type": 24,
                        "numParams": 2,
                        "numIndices": 1,
                        "all": [5],
                        "ctors": [6],
                        "isRec": False,
                        "isUnsafe": False,
                        "isReflexive": False,
                        "numNested": 0,
                    }
                ],
                "ctors": [
                    {
                        "name": 6,
                        "induct": 5,
                        "cidx": 0,
                        "numParams": 2,
                        "numFields": 0,
                        "levelParams": [16],
                        "type": 29,
                        "isUnsafe": False,
                    }
                ],
                "recs": [],
            }
        },
    ]

    val_ie = 11
    if include_propext:
        recs.extend(
            _canonical_propext_records(
                name_base=100,
                level_base=100,
                expr_base=100,
                propext_name_id=11,
                prop_expr_id=0,
                level_one_id=1,
                include_eq=False,
            )
        )
        val_ie = 15
    elif include_quot:
        recs.append({"quot": {"name": 12, "levelParams": [], "kind": "type", "type": 1}})
        val_ie = 16
    elif include_string_append_opaque:
        recs.append(
            {
                "opaque": {
                    "name": 15,
                    "all": [15],
                    "levelParams": [],
                    "type": 2,
                    "value": 3,
                    "isUnsafe": False,
                }
            }
        )
        val_ie = 17

    if target_kind == "thm":
        recs.append(
            {
                "thm": {
                    "name": 9,
                    "all": [9],
                    "levelParams": [],
                    "type": 8,
                    "value": val_ie,
                }
            }
        )
    elif target_kind == "def":
        recs.append(
            {
                "def": {
                    "name": 9,
                    "all": [9],
                    "levelParams": [],
                    "type": 2,
                    "value": 3,
                    "hints": "abbrev",
                    "safety": "safe",
                }
            }
        )
    else:
        raise ValueError(f"Unsupported test target_kind={target_kind!r}")

    return [json.dumps(r) for r in recs]


class TestNdjsonPinZeroAxiom(unittest.TestCase):
    TARGET = "PhysProof.ZeroAxiom.target_decl"

    def test_positive_cic0_pure_control(self) -> None:
        """Pure positive control for CIC_0 zero_axiom audit (no tamper assertions)."""
        lines = _build_cic0_ndjson()
        res = audit_closure(lines, self.TARGET, tier="zero_axiom")
        self.assertTrue(res["policy_ok"], res["policy_violations"])
        self.assertEqual(res["tier"], "zero_axiom")
        self.assertTrue(res["target_is_proof"])
        self.assertEqual(res["axioms_used"], [])
        self.assertEqual(res["quots_used"], [])
        self.assertEqual(res["opaques_used"], [])

    def test_positive_cic0_theorem_passes_zero_axiom_and_cli_roundtrip(self) -> None:
        lines = _build_cic0_ndjson()
        res = audit_closure(lines, self.TARGET, tier="zero_axiom")
        self.assertTrue(res["policy_ok"], res["policy_violations"])
        self.assertEqual(res["tier"], "zero_axiom")
        self.assertTrue(res["target_is_proof"])
        self.assertEqual(res["axioms_used"], [])
        self.assertEqual(res["quots_used"], [])
        self.assertEqual(res["opaques_used"], [])
        self.assertEqual(res["policy"]["allowed_axioms"], [])
        self.assertEqual(res["policy"]["allowed_opaques"], [])
        self.assertEqual(res["policy"]["max_quots"], 0)
        self.assertEqual(res["policy"]["max_opaques"], 0)
        self.assertTrue(res["policy"]["require_target_is_proof"])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gz_path = root / "cic0.ndjson.gz"
            pin_path = root / "cic0.pin.json"
            with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")

            self.assertEqual(
                ndjson_pin_main(
                    ["audit", "--ndjson", str(gz_path), "--decl", self.TARGET, "--tier", "zero_axiom"]
                ),
                0,
            )
            self.assertEqual(
                ndjson_pin_main(
                    [
                        "pin",
                        "--ndjson",
                        str(gz_path),
                        "--decl",
                        self.TARGET,
                        "--tier",
                        "zero_axiom",
                        "--out",
                        str(pin_path),
                    ]
                ),
                0,
            )
            self.assertEqual(
                ndjson_pin_main(["verify", "--ndjson", str(gz_path), "--pin", str(pin_path)]),
                0,
            )
            # Saved zero_axiom pin must reject a propext-polluted closure on verify!
            propext_closure = parse_ndjson_lines(_build_cic0_ndjson(include_propext=True))
            pin_doc = json.loads(pin_path.read_text(encoding="utf-8"))
            ok_v, errs_v = verify_ndjson_kernel_pin(propext_closure, pin_doc)
            self.assertFalse(ok_v)
            self.assertTrue(any("unauthorized_axioms" in e for e in errs_v), errs_v)

    def test_negative_1_corrupt_and_parse_error_rejected(self) -> None:
        with self.assertRaises(ValueError):
            audit_closure(['{"meta": {"format": {"version": "3.1.0"}}}', "{not-valid-json"], self.TARGET, tier="zero_axiom")

        with tempfile.TemporaryDirectory() as td:
            bad_path = Path(td) / "corrupt.ndjson.gz"
            bad_path.write_bytes(b"not-a-gzip-stream")
            rc = ndjson_pin_main(
                ["audit", "--ndjson", str(bad_path), "--decl", self.TARGET, "--tier", "zero_axiom"]
            )
            self.assertEqual(rc, 1)

    def test_negative_2_def_non_proof_target_rejected_in_zero_axiom(self) -> None:
        lines = _build_cic0_ndjson(target_kind="def")
        # kernel_pure allows pinning/auditing computational `def` targets
        kp = audit_closure(lines, self.TARGET, tier="kernel_pure")
        self.assertTrue(kp["policy_ok"], kp["policy_violations"])
        self.assertFalse(kp["target_is_proof"])

        # zero_axiom rejects Declar::Definition / non-thm targets
        za = audit_closure(lines, self.TARGET, tier="zero_axiom")
        self.assertFalse(za["policy_ok"])
        self.assertFalse(za["target_is_proof"])
        self.assertTrue(
            any("target_not_proof" in v for v in za["policy_violations"]),
            za["policy_violations"],
        )

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "def_target.ndjson"
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            self.assertEqual(
                ndjson_pin_main(["audit", "--ndjson", str(p), "--decl", self.TARGET, "--tier", "zero_axiom"]),
                1,
            )

    def test_negative_3_quot_only_closure_rejected_in_zero_axiom(self) -> None:
        lines = _build_cic0_ndjson(include_quot=True)
        kp = audit_closure(lines, self.TARGET, tier="kernel_pure")
        self.assertTrue(kp["policy_ok"], kp["policy_violations"])
        self.assertEqual(kp["quots_used"], ["Quot"])

        za = audit_closure(lines, self.TARGET, tier="zero_axiom")
        self.assertFalse(za["policy_ok"])
        self.assertEqual(za["axioms_used"], [])
        self.assertEqual(za["opaques_used"], [])
        self.assertEqual(za["quots_used"], ["Quot"])
        self.assertTrue(
            any("quot_declarations_reached" in v and "Quot" in v for v in za["policy_violations"]),
            za["policy_violations"],
        )

    def test_negative_4_string_internal_append_opaque_rejected_in_zero_axiom(self) -> None:
        lines = _build_cic0_ndjson(include_string_append_opaque=True)
        # String.Internal.append is allowlisted under kernel_pure
        kp = audit_closure(lines, self.TARGET, tier="kernel_pure")
        self.assertTrue(kp["policy_ok"], kp["policy_violations"])
        self.assertEqual(kp["opaques_used"], ["String.Internal.append"])

        # zero_axiom forbids ALL opaques including String.Internal.append
        za = audit_closure(lines, self.TARGET, tier="zero_axiom")
        self.assertFalse(za["policy_ok"])
        self.assertEqual(za["opaques_used"], ["String.Internal.append"])
        self.assertTrue(
            any("unauthorized_opaque_declarations" in v and "String.Internal.append" in v for v in za["policy_violations"]),
            za["policy_violations"],
        )
        self.assertTrue(
            any("opaque_count_exceeds_limit" in v for v in za["policy_violations"]),
            za["policy_violations"],
        )

    def test_negative_5_propext_closure_rejected_in_zero_axiom(self) -> None:
        lines = _build_cic0_ndjson(include_propext=True)
        kp = audit_closure(lines, self.TARGET, tier="kernel_pure")
        self.assertTrue(kp["policy_ok"], kp["policy_violations"])
        self.assertEqual(kp["axioms_used"], ["propext"])

        za = audit_closure(lines, self.TARGET, tier="zero_axiom")
        self.assertFalse(za["policy_ok"])
        self.assertEqual(za["axioms_used"], ["propext"])
        self.assertTrue(
            any("unauthorized_axioms" in v and "propext" in v for v in za["policy_violations"]),
            za["policy_violations"],
        )

    def test_zero_axiom_forbids_relaxing_overrides(self) -> None:
        lines = _build_cic0_ndjson()
        with self.assertRaises(ValueError):
            audit_closure(lines, self.TARGET, tier="zero_axiom", allowed_axioms=frozenset({"propext"}))
        with self.assertRaises(ValueError):
            audit_closure(lines, self.TARGET, tier="zero_axiom", allowed_opaques=frozenset({"String.Internal.append"}))
        with self.assertRaises(ValueError):
            audit_closure(lines, self.TARGET, tier="zero_axiom", max_quots=1)
        with self.assertRaises(ValueError):
            audit_closure(lines, self.TARGET, tier="zero_axiom", require_target_is_proof=False)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cic0.ndjson"
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            rc = ndjson_pin_main(
                [
                    "audit",
                    "--ndjson",
                    str(p),
                    "--decl",
                    self.TARGET,
                    "--tier",
                    "zero_axiom",
                    "--allow-axiom",
                    "propext",
                ]
            )
            self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
