"""Unit tests & adversarial negative controls for guards/ndjson_pin.py (kernel-level NDJSON pinning)."""
from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from guards.ndjson_pin import (
    SCHEMA_VERSION,
    compute_ndjson_kernel_pin,
    main as ndjson_pin_main,
    parse_ndjson_file,
    parse_ndjson_lines,
    verify_ndjson_kernel_pin,
)


def _build_synthetic_ndjson(
    *,
    id_shift: int = 0,
    binder_name: str = "x",
    alt_proof_body: bool = False,
    mutate_statement_type: bool = False,
    mutate_helper_body: bool = False,
    forge_rec_rule: bool = False,
    smuggle_axiom: str | None = None,
    helper_safety: str = "safe",
    add_unauthorized_opaque: bool = False,
    leak_untrusted_in_type: bool = False,
    use_untrusted_in_proof_only: bool = False,
) -> list[str]:
    """Build a minimal valid `lean4export 3.1.0` NDJSON closure with optional Goodhart perturbations."""
    ns = id_shift
    es = id_shift * 2

    def N(i: int) -> int:
        return i + ns

    def E(i: int) -> int:
        return i + es

    recs: list[dict[str, Any]] = [
        {
            "meta": {
                "exporter": {"name": "lean4export", "version": "3.1.0"},
                "format": {"version": "3.1.0"},
                "lean": {"version": "4.36.0", "githash": "0" * 40},
            }
        },
        # Names
        {"in": N(1), "str": {"pre": 0, "str": "Nat"}},
        {"in": N(2), "str": {"pre": N(1), "str": "zero"}},
        {"in": N(3), "str": {"pre": N(1), "str": "succ"}},
        {"in": N(4), "str": {"pre": N(1), "str": "rec"}},
        {"in": N(5), "str": {"pre": 0, "str": "PhysProof"}},
        {"in": N(6), "str": {"pre": N(5), "str": "Spec"}},
        {"in": N(7), "str": {"pre": N(6), "str": "floor"}},
        {"in": N(8), "str": {"pre": N(5), "str": "Proof"}},
        {"in": N(9), "str": {"pre": N(8), "str": "main_thm"}},
        {"in": N(10), "str": {"pre": 0, "str": binder_name}},
        {"in": N(11), "str": {"pre": 0, "str": "propext"}},
        {"in": N(12), "str": {"pre": N(8), "str": "scratchHelper"}},
        {"in": N(13), "str": {"pre": N(8), "str": "opaqueLeak"}},
        {"in": N(14), "str": {"pre": 0, "str": smuggle_axiom or "sorryAx"}},
        {"in": N(15), "str": {"pre": N(8), "str": "altLemma"}},
        # Levels: il=0 is zero, il=1+ns is succ(0)
        {"il": N(1), "succ": 0},
        # Expressions
        {"ie": E(0), "sort": 0},  # Prop
        {"ie": E(1), "sort": N(1)},  # Type 0
        {"ie": E(2), "const": {"name": N(1), "us": []}},  # Nat
        {"ie": E(3), "const": {"name": N(2), "us": []}},  # Nat.zero
        {"ie": E(4), "bvar": 0},
        {"ie": E(5), "forallE": {"name": N(10), "binderInfo": "default", "type": E(2), "body": E(2)}},  # Nat -> Nat
        {"ie": E(6), "natVal": "1" if not mutate_helper_body else "0"},
        {"ie": E(7), "lam": {"name": N(10), "binderInfo": "default", "type": E(2), "body": E(6)}},
        {"ie": E(8), "const": {"name": N(7), "us": []}},  # PhysProof.Spec.floor
        {"ie": E(9), "app": {"fn": E(8), "arg": E(3)}},  # PhysProof.Spec.floor Nat.zero
        {"ie": E(10), "const": {"name": N(11), "us": []}},  # propext
        {"ie": E(11), "const": {"name": N(12), "us": []}},  # PhysProof.Proof.scratchHelper
        {"ie": E(12), "const": {"name": N(13), "us": []}},  # PhysProof.Proof.opaqueLeak
        {"ie": E(13), "const": {"name": N(14), "us": []}},  # smuggle_axiom
        {"ie": E(14), "const": {"name": N(15), "us": []}},  # PhysProof.Proof.altLemma
        {"ie": E(15), "app": {"fn": E(14), "arg": E(3)}},  # altLemma Nat.zero
        {"ie": E(16), "app": {"fn": E(11), "arg": E(3)}},  # scratchHelper Nat.zero
        {"ie": E(17), "natVal": "999"},  # forged recursor rhs
        {"ie": E(18), "forallE": {"name": N(10), "binderInfo": "default", "type": E(2), "body": E(9)}},
        # Declarations
        {
            "inductive": {
                "types": [
                    {
                        "name": N(1),
                        "levelParams": [],
                        "type": E(1),
                        "numParams": 0,
                        "numIndices": 0,
                        "all": [N(1)],
                        "ctors": [N(2), N(3)],
                        "isRec": True,
                        "isUnsafe": False,
                        "isReflexive": False,
                        "numNested": 0,
                    }
                ],
                "ctors": [
                    {
                        "name": N(2),
                        "induct": N(1),
                        "cidx": 0,
                        "numParams": 0,
                        "numFields": 0,
                        "levelParams": [],
                        "type": E(2),
                        "isUnsafe": False,
                    },
                    {
                        "name": N(3),
                        "induct": N(1),
                        "cidx": 1,
                        "numParams": 0,
                        "numFields": 1,
                        "levelParams": [],
                        "type": E(5),
                        "isUnsafe": False,
                    },
                ],
                "recs": [
                    {
                        "name": N(4),
                        "all": [N(1)],
                        "levelParams": [],
                        "type": E(5),
                        "numParams": 0,
                        "numIndices": 0,
                        "numMotives": 1,
                        "numMinors": 2,
                        "k": False,
                        "isUnsafe": False,
                        "rules": [
                            {"ctor": N(2), "nfields": 0, "rhs": E(17) if forge_rec_rule else E(3)},
                        ],
                    }
                ],
            }
        },
        {"axiom": {"name": N(11), "levelParams": [], "type": E(0), "isUnsafe": False}},
        {
            "def": {
                "name": N(7),
                "all": [N(7)],
                "levelParams": [],
                "type": E(5),
                "value": E(7),
                "hints": "abbrev",
                "safety": helper_safety,
            }
        },
        {
            "def": {
                "name": N(12),
                "all": [N(12)],
                "levelParams": [],
                "type": E(5),
                "value": E(7),
                "hints": {"regular": 1},
                "safety": "safe",
            }
        },
        {
            "thm": {
                "name": N(15),
                "all": [N(15)],
                "levelParams": [],
                "type": E(5),
                "value": E(7),
            }
        },
    ]

    if smuggle_axiom is not None:
        recs.append(
            {"axiom": {"name": N(14), "levelParams": [], "type": E(0), "isUnsafe": False}}
        )

    if add_unauthorized_opaque:
        recs.append(
            {
                "opaque": {
                    "name": N(13),
                    "all": [N(13)],
                    "levelParams": [],
                    "type": E(2),
                    "value": E(3),
                    "isUnsafe": False,
                }
            }
        )

    if mutate_statement_type:
        thm_type = E(18)
    elif leak_untrusted_in_type:
        thm_type = E(16)
    else:
        thm_type = E(9)

    if smuggle_axiom is not None:
        thm_val = E(13)
    elif add_unauthorized_opaque:
        thm_val = E(12)
    elif use_untrusted_in_proof_only:
        thm_val = E(16)
    elif alt_proof_body:
        thm_val = E(15)
    else:
        thm_val = E(10)

    recs.append(
        {
            "thm": {
                "name": N(9),
                "all": [N(9)],
                "levelParams": [],
                "type": thm_type,
                "value": thm_val,
            }
        }
    )
    return [json.dumps(r) for r in recs]


class TestNdjsonKernelPin(unittest.TestCase):
    def test_proof_body_refactor_and_id_renumbering_preserves_pin(self) -> None:
        c1 = parse_ndjson_lines(_build_synthetic_ndjson())
        pin = compute_ndjson_kernel_pin(
            c1,
            "PhysProof.Proof.main_thm",
            origin_project_roots=("PhysProof.",),
            allowed_statement_prefixes=("PhysProof.Spec.",),
            forbidden_statement_prefixes=("PhysProof.Proof.",),
        )
        self.assertEqual(pin["schema"], SCHEMA_VERSION)
        self.assertTrue(pin["policy_ok"], pin["policy_violations"])

        # Shift all in/il/ie IDs, alpha-rename binder, and swap proof body to use Proof.scratchHelper
        c2 = parse_ndjson_lines(
            _build_synthetic_ndjson(
                id_shift=700,
                binder_name="renamed_var",
                alt_proof_body=True,
                use_untrusted_in_proof_only=True,
            )
        )
        ok, errs = verify_ndjson_kernel_pin(c2, pin)
        self.assertTrue(ok, f"Proof-only refactor + ID renumbering should preserve pin: {errs}")

    def test_statement_mutation_fails_closed(self) -> None:
        c1 = parse_ndjson_lines(_build_synthetic_ndjson())
        pin = compute_ndjson_kernel_pin(c1, "PhysProof.Proof.main_thm")

        c2 = parse_ndjson_lines(_build_synthetic_ndjson(mutate_statement_type=True))
        ok, errs = verify_ndjson_kernel_pin(c2, pin)
        self.assertFalse(ok)
        self.assertTrue(any("kernel_statement_sha256" in e for e in errs), errs)

    def test_upstream_helper_def_body_mutation_fails_closed(self) -> None:
        c1 = parse_ndjson_lines(_build_synthetic_ndjson())
        pin = compute_ndjson_kernel_pin(c1, "PhysProof.Proof.main_thm")

        c2 = parse_ndjson_lines(_build_synthetic_ndjson(mutate_helper_body=True))
        ok, errs = verify_ndjson_kernel_pin(c2, pin)
        self.assertFalse(ok)
        self.assertTrue(any("PhysProof.Spec.floor" in e for e in errs), errs)

    def test_forged_recursor_rule_fails_closed(self) -> None:
        c1 = parse_ndjson_lines(_build_synthetic_ndjson())
        pin = compute_ndjson_kernel_pin(c1, "PhysProof.Proof.main_thm")

        c2 = parse_ndjson_lines(_build_synthetic_ndjson(forge_rec_rule=True))
        ok, errs = verify_ndjson_kernel_pin(c2, pin)
        self.assertFalse(ok, "Forged inductive recursor rule MUST invalidate type-cone hash!")
        self.assertTrue(any("kernel_statement_and_type_cone_sha256" in e for e in errs), errs)

    def test_sorry_and_custom_axiom_rejected(self) -> None:
        for bad_ax in ("sorryAx", "Lean.ofReduceBool", "PhysProof.FakeAxiom"):
            with self.subTest(axiom=bad_ax):
                c = parse_ndjson_lines(_build_synthetic_ndjson(smuggle_axiom=bad_ax))
                pin = compute_ndjson_kernel_pin(c, "PhysProof.Proof.main_thm")
                self.assertFalse(pin["policy_ok"])
                self.assertTrue(
                    any("unauthorized_axioms" in v and bad_ax in v for v in pin["policy_violations"]),
                    pin["policy_violations"],
                )

    def test_unsafe_and_partial_defs_rejected(self) -> None:
        for safety, expected_tag in (
            ("unsafe", "unsafe_declarations_reached"),
            ("partial", "partial_definitions_reached"),
        ):
            with self.subTest(safety=safety):
                c = parse_ndjson_lines(_build_synthetic_ndjson(helper_safety=safety))
                pin = compute_ndjson_kernel_pin(c, "PhysProof.Proof.main_thm")
                self.assertFalse(pin["policy_ok"])
                self.assertTrue(
                    any(expected_tag in v for v in pin["policy_violations"]),
                    pin["policy_violations"],
                )

    def test_unauthorized_opaque_rejected(self) -> None:
        c = parse_ndjson_lines(_build_synthetic_ndjson(add_unauthorized_opaque=True))
        pin = compute_ndjson_kernel_pin(c, "PhysProof.Proof.main_thm")
        self.assertFalse(pin["policy_ok"])
        self.assertTrue(
            any("unauthorized_opaque_declarations" in v for v in pin["policy_violations"]),
            pin["policy_violations"],
        )

    def test_statement_origin_separation_fails_closed(self) -> None:
        c = parse_ndjson_lines(_build_synthetic_ndjson(leak_untrusted_in_type=True))

        # Project-scoped allowlist catches untrusted PhysProof.Proof.* leaking into type_cone
        pin_allow = compute_ndjson_kernel_pin(
            c,
            "PhysProof.Proof.main_thm",
            origin_project_roots=("PhysProof.",),
            allowed_statement_prefixes=("PhysProof.Spec.",),
        )
        self.assertFalse(pin_allow["policy_ok"])
        self.assertTrue(
            any("statement_origin_outside_allowlist" in v for v in pin_allow["policy_violations"]),
            pin_allow["policy_violations"],
        )

        # Negative forbidden-prefix rule also catches it
        pin_forb = compute_ndjson_kernel_pin(
            c,
            "PhysProof.Proof.main_thm",
            forbidden_statement_prefixes=("PhysProof.Proof.",),
        )
        self.assertFalse(pin_forb["policy_ok"])
        self.assertTrue(
            any("statement_origin_forbidden_prefix" in v for v in pin_forb["policy_violations"]),
            pin_forb["policy_violations"],
        )

    def test_malformed_and_cyclic_ndjson_rejected(self) -> None:
        # Missing meta
        with self.assertRaises(ValueError):
            parse_ndjson_lines(['{"in": 1, "str": {"pre": 0, "str": "Nat"}}'])

        # Duplicate expr id
        lines = _build_synthetic_ndjson()
        lines.append('{"ie": 0, "sort": 0}')
        with self.assertRaises(ValueError):
            parse_ndjson_lines(lines)

        # Cyclic expr DAG
        cyc = [
            json.dumps({"meta": {"format": {"version": "3.1.0"}}}),
            json.dumps({"in": 1, "str": {"pre": 0, "str": "T"}}),
            json.dumps({"ie": 1, "app": {"fn": 1, "arg": 1}}),
            json.dumps({"thm": {"name": 1, "all": [1], "levelParams": [], "type": 1, "value": 1}}),
        ]
        c_cyc = parse_ndjson_lines(cyc)
        with self.assertRaises(ValueError):
            compute_ndjson_kernel_pin(c_cyc, "T")

    def test_cli_pin_verify_audit_gzip_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gz_path = root / "closure.ndjson.gz"
            pin_path = root / "main.ndjson-pin.json"
            with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
                fh.write("\n".join(_build_synthetic_ndjson()) + "\n")

            rc_pin = ndjson_pin_main(
                [
                    "pin",
                    "--ndjson",
                    str(gz_path),
                    "--decl",
                    "PhysProof.Proof.main_thm",
                    "--project-root",
                    "PhysProof.",
                    "--allow-statement-prefix",
                    "PhysProof.Spec.",
                    "--out",
                    str(pin_path),
                ]
            )
            self.assertEqual(rc_pin, 0)
            self.assertTrue(pin_path.is_file())

            rc_ver = ndjson_pin_main(["verify", "--ndjson", str(gz_path), "--pin", str(pin_path)])
            self.assertEqual(rc_ver, 0)

            # Mutated gzip closure fails verify CLI
            bad_gz = root / "mutated.ndjson.gz"
            with gzip.open(bad_gz, "wt", encoding="utf-8") as fh:
                fh.write("\n".join(_build_synthetic_ndjson(mutate_helper_body=True)) + "\n")
            rc_bad = ndjson_pin_main(["verify", "--ndjson", str(bad_gz), "--pin", str(pin_path)])
            self.assertEqual(rc_bad, 1)

    def test_pinned_def_target_body_mutation_and_mdata_fails_closed(self) -> None:
        def make_def_stream(val_nat: str, wrap_mdata: bool = False) -> list[str]:
            recs: list[dict[str, Any]] = [
                {"meta": {"format": {"version": "3.1.0"}, "lean": {"version": "4.36.0"}}},
                {"in": 1, "str": {"pre": 0, "str": "Nat"}},
                {"in": 2, "str": {"pre": 0, "str": "checkSpec"}},
                {"il": 1, "succ": 0},
                {"ie": 0, "sort": 1},
                {"ie": 1, "const": {"name": 1, "us": []}},
                {"ie": 2, "natVal": val_nat},
                {"ie": 3, "mdata": {"data": [], "expr": 2}},
                {
                    "inductive": {
                        "types": [
                            {
                                "name": 1,
                                "levelParams": [],
                                "type": 0,
                                "numParams": 0,
                                "numIndices": 0,
                                "ctors": [],
                            }
                        ],
                        "ctors": [],
                        "recs": [],
                    }
                },
                {
                    "def": {
                        "name": 2,
                        "levelParams": [],
                        "type": 1,
                        "value": 3 if wrap_mdata else 2,
                        "hints": "abbrev",
                        "safety": "safe",
                    }
                },
            ]
            return [json.dumps(r) for r in recs]

        c_orig = parse_ndjson_lines(make_def_stream("42", wrap_mdata=False))
        pin_def = compute_ndjson_kernel_pin(c_orig, "checkSpec")

        # Cosmetic mdata wrapper preserves hash
        c_mdata = parse_ndjson_lines(make_def_stream("42", wrap_mdata=True))
        ok_m, errs_m = verify_ndjson_kernel_pin(c_mdata, pin_def)
        self.assertTrue(ok_m, errs_m)

        # Mutating a pinned `def` body (42 -> 0) MUST fail closed!
        c_mut = parse_ndjson_lines(make_def_stream("0", wrap_mdata=False))
        ok_bad, errs_bad = verify_ndjson_kernel_pin(c_mut, pin_def)
        self.assertFalse(ok_bad, "Mutating a pinned def body MUST fail kernel pin verification!")
        self.assertTrue(any("kernel_statement_sha256" in e for e in errs_bad), errs_bad)

        # Dangling declaration name ID raises ValueError cleanly
        with self.assertRaises(ValueError):
            parse_ndjson_lines(
                [
                    json.dumps({"meta": {"format": {"version": "3.1.0"}}}),
                    json.dumps({"ie": 0, "sort": 0}),
                    json.dumps({"axiom": {"name": 999, "levelParams": [], "type": 0}}),
                ]
            )


if __name__ == "__main__":
    unittest.main()
