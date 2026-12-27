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
    compare_challenge_closures,
    compute_ndjson_kernel_pin,
    main as ndjson_pin_main,
    parse_ndjson_lines,
    verify_ndjson_kernel_pin,
)


def _canonical_propext_records(
    *,
    name_base: int,
    level_base: int,
    expr_base: int,
    propext_name_id: int,
    prop_expr_id: int,
    level_one_id: int,
    include_eq: bool = True,
    shared_names: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Build genuine Lean 4 canonical `Eq` + `Iff` + `propext` NDJSON records.

    `shared_names` gives the ids of names that the caller's stream already holds."""
    shared = shared_names or {}
    n_eq = shared.get("Eq", name_base + 0)
    n_eq_refl = shared.get("Eq.refl", name_base + 1)
    n_iff = name_base + 2
    n_iff_intro = name_base + 3
    n_u = shared.get("u", name_base + 4)
    n_a = name_base + 5
    l_u = level_base + 0
    e_sort_u = expr_base + 0
    e_b0 = expr_base + 1
    e_b1 = expr_base + 2
    e_b2 = expr_base + 3
    e_b3 = expr_base + 4
    e_eq_u = expr_base + 5
    e_eq_1 = expr_base + 6
    e_iff = expr_base + 7
    # Eq.{u} : Sort u -> #0 -> #1 -> Prop
    e_eq_ty_2 = expr_base + 8
    e_eq_ty_1 = expr_base + 9
    e_eq_ty_0 = expr_base + 10
    # Eq.refl.{u} : Sort u -> #0 -> Eq.{u} #1 #0 #0
    e_eq_r_a1 = expr_base + 11
    e_eq_r_a2 = expr_base + 12
    e_eq_r_a3 = expr_base + 13
    e_eq_r_1 = expr_base + 14
    e_eq_r_0 = expr_base + 15
    # Iff : Prop -> Prop -> Prop
    e_iff_ty_1 = expr_base + 16
    e_iff_ty_0 = expr_base + 17
    # Iff.intro : Prop -> Prop -> (#1 -> #1) -> (#1 -> #3) -> Iff #3 #2
    e_iff_a1 = expr_base + 18
    e_iff_a2 = expr_base + 19
    e_mp = expr_base + 20
    e_mpr = expr_base + 21
    e_iff_c3 = expr_base + 22
    e_iff_c2 = expr_base + 23
    e_iff_c1 = expr_base + 24
    e_iff_c0 = expr_base + 25
    # propext : Prop -> Prop -> Iff #1 #0 -> Eq.{1} Prop #2 #1
    e_px_iff1 = expr_base + 26
    e_px_iff2 = expr_base + 27
    e_px_eq1 = expr_base + 28
    e_px_eq2 = expr_base + 29
    e_px_eq3 = expr_base + 30
    e_px_2 = expr_base + 31
    e_px_1 = expr_base + 32
    e_px_0 = expr_base + 33

    out: list[dict[str, Any]] = [
        {"in": n_eq, "str": {"pre": 0, "str": "Eq"}},
        {"in": n_eq_refl, "str": {"pre": n_eq, "str": "refl"}},
        {"in": n_iff, "str": {"pre": 0, "str": "Iff"}},
        {"in": n_iff_intro, "str": {"pre": n_iff, "str": "intro"}},
        {"in": n_u, "str": {"pre": 0, "str": "u"}},
        {"in": n_a, "str": {"pre": 0, "str": "a"}},
        {"il": l_u, "param": n_u},
        {"ie": e_sort_u, "sort": l_u},
        {"ie": e_b0, "bvar": 0},
        {"ie": e_b1, "bvar": 1},
        {"ie": e_b2, "bvar": 2},
        {"ie": e_b3, "bvar": 3},
        {"ie": e_eq_u, "const": {"name": n_eq, "us": [l_u]}},
        {"ie": e_eq_1, "const": {"name": n_eq, "us": [level_one_id]}},
        {"ie": e_iff, "const": {"name": n_iff, "us": []}},
        {"ie": e_eq_ty_2, "forallE": {"name": n_a, "binderInfo": "default", "type": e_b1, "body": prop_expr_id}},
        {"ie": e_eq_ty_1, "forallE": {"name": n_a, "binderInfo": "default", "type": e_b0, "body": e_eq_ty_2}},
        {"ie": e_eq_ty_0, "forallE": {"name": n_a, "binderInfo": "implicit", "type": e_sort_u, "body": e_eq_ty_1}},
        {"ie": e_eq_r_a1, "app": {"fn": e_eq_u, "arg": e_b1}},
        {"ie": e_eq_r_a2, "app": {"fn": e_eq_r_a1, "arg": e_b0}},
        {"ie": e_eq_r_a3, "app": {"fn": e_eq_r_a2, "arg": e_b0}},
        {"ie": e_eq_r_1, "forallE": {"name": n_a, "binderInfo": "default", "type": e_b0, "body": e_eq_r_a3}},
        {"ie": e_eq_r_0, "forallE": {"name": n_a, "binderInfo": "implicit", "type": e_sort_u, "body": e_eq_r_1}},
        {"ie": e_iff_ty_1, "forallE": {"name": n_a, "binderInfo": "default", "type": prop_expr_id, "body": prop_expr_id}},
        {"ie": e_iff_ty_0, "forallE": {"name": n_a, "binderInfo": "default", "type": prop_expr_id, "body": e_iff_ty_1}},
        {"ie": e_iff_a1, "app": {"fn": e_iff, "arg": e_b3}},
        {"ie": e_iff_a2, "app": {"fn": e_iff_a1, "arg": e_b2}},
        {"ie": e_mp, "forallE": {"name": n_a, "binderInfo": "default", "type": e_b1, "body": e_b1}},
        {"ie": e_mpr, "forallE": {"name": n_a, "binderInfo": "default", "type": e_b1, "body": e_b3}},
        {"ie": e_iff_c3, "forallE": {"name": n_a, "binderInfo": "default", "type": e_mpr, "body": e_iff_a2}},
        {"ie": e_iff_c2, "forallE": {"name": n_a, "binderInfo": "default", "type": e_mp, "body": e_iff_c3}},
        {"ie": e_iff_c1, "forallE": {"name": n_a, "binderInfo": "default", "type": prop_expr_id, "body": e_iff_c2}},
        {"ie": e_iff_c0, "forallE": {"name": n_a, "binderInfo": "default", "type": prop_expr_id, "body": e_iff_c1}},
        {"ie": e_px_iff1, "app": {"fn": e_iff, "arg": e_b1}},
        {"ie": e_px_iff2, "app": {"fn": e_px_iff1, "arg": e_b0}},
        {"ie": e_px_eq1, "app": {"fn": e_eq_1, "arg": prop_expr_id}},
        {"ie": e_px_eq2, "app": {"fn": e_px_eq1, "arg": e_b2}},
        {"ie": e_px_eq3, "app": {"fn": e_px_eq2, "arg": e_b1}},
        {"ie": e_px_2, "forallE": {"name": n_a, "binderInfo": "default", "type": e_px_iff2, "body": e_px_eq3}},
        {"ie": e_px_1, "forallE": {"name": n_a, "binderInfo": "implicit", "type": prop_expr_id, "body": e_px_2}},
        {"ie": e_px_0, "forallE": {"name": n_a, "binderInfo": "implicit", "type": prop_expr_id, "body": e_px_1}},
    ]
    if include_eq:
        out.append(
            {
                "inductive": {
                    "types": [
                        {
                            "name": n_eq,
                            "levelParams": [n_u],
                            "type": e_eq_ty_0,
                            "numParams": 2,
                            "numIndices": 1,
                            "all": [n_eq],
                            "ctors": [n_eq_refl],
                            "isRec": False,
                            "isUnsafe": False,
                            "isReflexive": False,
                            "numNested": 0,
                        }
                    ],
                    "ctors": [
                        {
                            "name": n_eq_refl,
                            "induct": n_eq,
                            "cidx": 0,
                            "numParams": 2,
                            "numFields": 0,
                            "levelParams": [n_u],
                            "type": e_eq_r_0,
                            "isUnsafe": False,
                        }
                    ],
                    "recs": [],
                }
            }
        )
    out.append(
        {
            "inductive": {
                "types": [
                    {
                        "name": n_iff,
                        "levelParams": [],
                        "type": e_iff_ty_0,
                        "numParams": 2,
                        "numIndices": 0,
                        "all": [n_iff],
                        "ctors": [n_iff_intro],
                        "isRec": False,
                        "isUnsafe": False,
                        "isReflexive": False,
                        "numNested": 0,
                    }
                ],
                "ctors": [
                    {
                        "name": n_iff_intro,
                        "induct": n_iff,
                        "cidx": 0,
                        "numParams": 2,
                        "numFields": 2,
                        "levelParams": [],
                        "type": e_iff_c0,
                        "isUnsafe": False,
                    }
                ],
                "recs": [],
            }
        }
    )
    out.append(
        {"axiom": {"name": propext_name_id, "levelParams": [], "type": e_px_0, "isUnsafe": False}}
    )
    return [r for r in out if r.get("in") not in shared.values()]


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
    forged_propext: bool = False,
    target_as_axiom: bool = False,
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
    ]
    if forged_propext:
        recs.append({"axiom": {"name": N(11), "levelParams": [], "type": E(0), "isUnsafe": False}})
    else:
        recs.extend(
            _canonical_propext_records(
                name_base=N(100),
                level_base=N(100),
                expr_base=E(100),
                propext_name_id=N(11),
                prop_expr_id=E(0),
                level_one_id=N(1),
                include_eq=True,
            )
        )
    recs.extend([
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
    ])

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

    if target_as_axiom:
        recs.append(
            {
                "axiom": {
                    "name": N(9),
                    "levelParams": [],
                    "type": thm_type,
                    "isUnsafe": False,
                }
            }
        )
    else:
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

    def test_forged_standard_axioms_and_dotted_spoofing_rejected(self) -> None:
        # 1. Forged `axiom propext : Prop` rejected as non_canonical_standard_axioms
        c_forged = parse_ndjson_lines(_build_synthetic_ndjson(forged_propext=True))
        pin_forged = compute_ndjson_kernel_pin(c_forged, "PhysProof.Proof.main_thm")
        self.assertFalse(pin_forged["policy_ok"])
        self.assertIn("propext", pin_forged["non_canonical_standard_axioms"])
        self.assertTrue(
            any("non_canonical_standard_axioms" in v for v in pin_forged["policy_violations"]),
            pin_forged["policy_violations"],
        )

        # 2. Single-component dotted `«Quot.sound»` formatted cleanly and rejected as unauthorized
        c_dotted = parse_ndjson_lines(_build_synthetic_ndjson(smuggle_axiom="Quot.sound"))
        pin_dotted = compute_ndjson_kernel_pin(c_dotted, "PhysProof.Proof.main_thm")
        self.assertFalse(pin_dotted["policy_ok"])
        self.assertIn("«Quot.sound»", pin_dotted["axioms_used"])
        self.assertTrue(
            any("unauthorized_axioms" in v for v in pin_dotted["policy_violations"]),
            pin_dotted["policy_violations"],
        )

        # 3. Genuine 2-component forged `axiom Quot.sound : Prop` rejected as non-canonical
        qs_lines = [
            json.dumps({"meta": {"format": {"version": "3.1.0"}}}),
            json.dumps({"in": 1, "str": {"pre": 0, "str": "Quot"}}),
            json.dumps({"in": 2, "str": {"pre": 1, "str": "sound"}}),
            json.dumps({"in": 3, "str": {"pre": 0, "str": "T"}}),
            json.dumps({"ie": 0, "sort": 0}),
            json.dumps({"ie": 1, "const": {"name": 2, "us": []}}),
            json.dumps({"axiom": {"name": 2, "levelParams": [], "type": 0, "isUnsafe": False}}),
            json.dumps({"thm": {"name": 3, "all": [3], "levelParams": [], "type": 0, "value": 1}}),
        ]
        pin_qs = compute_ndjson_kernel_pin(parse_ndjson_lines(qs_lines), "T")
        self.assertFalse(pin_qs["policy_ok"])
        self.assertEqual(pin_qs["non_canonical_standard_axioms"], ["Quot.sound"])

        # 4. Lean v4.38.0 format 3.2.0 fails closed pre-parse
        with self.assertRaises(ValueError):
            parse_ndjson_lines([json.dumps({"meta": {"format": {"version": "3.2.0"}}})])

    def test_compare_challenge_subcommand_passes_and_catches_tampering(self) -> None:
        chal = parse_ndjson_lines(_build_synthetic_ndjson(target_as_axiom=True))
        sol_ok = parse_ndjson_lines(
            _build_synthetic_ndjson(id_shift=500, binder_name="alpha_renamed", alt_proof_body=True)
        )
        ok, rep = compare_challenge_closures(chal, sol_ok, "PhysProof.Proof.main_thm")
        self.assertTrue(ok, rep)
        self.assertEqual(rep["challenge_kind"], "axiom")
        self.assertEqual(rep["solution_kind"], "thm")

        # Mutated statement fails compare-challenge
        sol_bad_stmt = parse_ndjson_lines(_build_synthetic_ndjson(mutate_statement_type=True))
        ok_s, rep_s = compare_challenge_closures(chal, sol_bad_stmt, "PhysProof.Proof.main_thm")
        self.assertFalse(ok_s)
        self.assertTrue(any("challenge_statement_mismatch" in e for e in rep_s["errors"]), rep_s)

        # Mutated upstream def in type cone fails compare-challenge
        sol_bad_cone = parse_ndjson_lines(_build_synthetic_ndjson(mutate_helper_body=True))
        ok_c, rep_c = compare_challenge_closures(chal, sol_bad_cone, "PhysProof.Proof.main_thm")
        self.assertFalse(ok_c)
        self.assertTrue(any("challenge_type_cone_mismatch" in e for e in rep_c["errors"]), rep_c)

        # Solution left as axiom fails compare-challenge
        ok_a, rep_a = compare_challenge_closures(chal, chal, "PhysProof.Proof.main_thm")
        self.assertFalse(ok_a)
        self.assertTrue(any("solution_audit_failed" in e for e in rep_a["errors"]), rep_a)

        # CLI compare-challenge roundtrip
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c_path = root / "chal.ndjson"
            s_path = root / "sol.ndjson"
            out_path = root / "cmp.json"
            c_path.write_text("\n".join(_build_synthetic_ndjson(target_as_axiom=True)) + "\n", encoding="utf-8")
            s_path.write_text("\n".join(_build_synthetic_ndjson(id_shift=42)) + "\n", encoding="utf-8")
            rc = ndjson_pin_main(
                [
                    "compare-challenge",
                    "--challenge-ndjson",
                    str(c_path),
                    "--solution-ndjson",
                    str(s_path),
                    "--decl",
                    "PhysProof.Proof.main_thm",
                    "--out",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(out_path.read_text(encoding="utf-8"))["ok"])

    def test_nanoda_96_multi_kind_and_extra_keys_rejected(self) -> None:
        # Dual-key {"def", "thm"} opposite-precedence exploit (nanoda_lib#96)
        base = [json.loads(line) for line in _build_synthetic_ndjson()]
        def_rec = next(r for r in base if "def" in r)
        thm_rec = next(r for r in base if "thm" in r)
        base.remove(thm_rec)
        def_rec["thm"] = dict(thm_rec["thm"])
        with self.assertRaisesRegex(ValueError, "nanoda_lib#96"):
            parse_ndjson_lines([json.dumps(r) for r in base])

        # Extra top-level key on declaration line
        base2 = [json.loads(line) for line in _build_synthetic_ndjson()]
        base2[0]["extra_spoof"] = 1
        with self.assertRaisesRegex(ValueError, "nanoda_lib#96"):
            parse_ndjson_lines([json.dumps(r) for r in base2])

    def test_lean4_17202_universe_polymorphic_bool_rejected(self) -> None:
        # lean4#17202 prelude-free universe-polymorphic Bool.true.{u} exploit
        lines = [
            json.dumps({"meta": {"format": {"version": "3.1.0"}}}),
            json.dumps({"in": 1, "str": {"pre": 0, "str": "u"}}),
            json.dumps({"in": 2, "str": {"pre": 0, "str": "Bool"}}),
            json.dumps({"in": 3, "str": {"pre": 2, "str": "true"}}),
            json.dumps({"il": 1, "param": 1}),
            json.dumps({"ie": 0, "sort": 1}),
            json.dumps(
                {
                    "inductive": {
                        "types": [
                            {
                                "name": 3,
                                "levelParams": [1],
                                "type": 0,
                                "numParams": 0,
                                "numIndices": 0,
                                "all": [3],
                                "ctors": [],
                                "isRec": False,
                                "isUnsafe": False,
                                "isReflexive": False,
                                "numNested": 0,
                            }
                        ],
                        "ctors": [],
                        "recs": [],
                    }
                }
            ),
        ]
        with self.assertRaisesRegex(ValueError, "lean4#17202"):
            parse_ndjson_lines(lines)

    def test_nanoda_95_imax_zero_u_ctor_return_rejected(self) -> None:
        # nanoda_lib#95: Foo.mk returns Foo.{imax 0 u} α instead of Foo.{u} α
        lines = [
            json.dumps({"meta": {"format": {"version": "3.1.0"}}}),
            json.dumps({"in": 1, "str": {"pre": 0, "str": "u"}}),
            json.dumps({"in": 2, "str": {"pre": 0, "str": "Foo"}}),
            json.dumps({"in": 3, "str": {"pre": 2, "str": "mk"}}),
            json.dumps({"in": 4, "str": {"pre": 0, "str": "α"}}),
            json.dumps({"il": 1, "param": 1}),
            json.dumps({"il": 2, "succ": 0}),
            json.dumps({"il": 3, "max": [2, 1]}),
            json.dumps({"il": 4, "imax": [0, 1]}),
            json.dumps({"ie": 0, "sort": 1}),
            json.dumps({"ie": 1, "sort": 3}),
            json.dumps({"ie": 2, "forallE": {"name": 4, "binderInfo": "default", "type": 0, "body": 1}}),
            json.dumps({"ie": 3, "bvar": 0}),
            json.dumps({"ie": 4, "bvar": 1}),
            json.dumps({"ie": 5, "const": {"name": 2, "us": [4]}}),  # Foo.{imax 0 u}
            json.dumps({"ie": 6, "app": {"fn": 5, "arg": 4}}),
            json.dumps({"ie": 7, "forallE": {"name": 4, "binderInfo": "default", "type": 3, "body": 6}}),
            json.dumps({"ie": 8, "forallE": {"name": 4, "binderInfo": "default", "type": 0, "body": 7}}),
            json.dumps(
                {
                    "inductive": {
                        "types": [
                            {
                                "name": 2,
                                "levelParams": [1],
                                "type": 2,
                                "numParams": 1,
                                "numIndices": 0,
                                "all": [2],
                                "ctors": [3],
                                "isRec": False,
                                "isUnsafe": False,
                                "isReflexive": False,
                                "numNested": 0,
                            }
                        ],
                        "ctors": [
                            {
                                "name": 3,
                                "induct": 2,
                                "cidx": 0,
                                "numParams": 1,
                                "numFields": 1,
                                "levelParams": [1],
                                "type": 8,
                                "isUnsafe": False,
                            }
                        ],
                        "recs": [],
                    }
                }
            ),
        ]
        with self.assertRaisesRegex(ValueError, "nanoda_lib#95"):
            parse_ndjson_lines(lines)

    def test_nanoda_100_inductive_inductive_mutual_rejected(self) -> None:
        # nanoda_lib#100: mutual inductive T : Type | mk : T; U : T -> Type | mk : U T.mk
        lines = [
            json.dumps({"meta": {"format": {"version": "3.1.0"}}}),
            json.dumps({"in": 1, "str": {"pre": 0, "str": "T"}}),
            json.dumps({"in": 2, "str": {"pre": 0, "str": "U"}}),
            json.dumps({"in": 3, "str": {"pre": 1, "str": "mk"}}),
            json.dumps({"in": 4, "str": {"pre": 2, "str": "mk"}}),
            json.dumps({"in": 5, "str": {"pre": 0, "str": "t"}}),
            json.dumps({"il": 1, "succ": 0}),
            json.dumps({"ie": 0, "sort": 1}),
            json.dumps({"ie": 1, "const": {"name": 1, "us": []}}),
            json.dumps({"ie": 2, "const": {"name": 2, "us": []}}),
            json.dumps({"ie": 3, "const": {"name": 3, "us": []}}),
            json.dumps({"ie": 4, "forallE": {"name": 5, "binderInfo": "default", "type": 1, "body": 0}}),
            json.dumps({"ie": 5, "app": {"fn": 2, "arg": 3}}),
            json.dumps(
                {
                    "inductive": {
                        "types": [
                            {
                                "name": 1, "levelParams": [], "type": 0, "numParams": 0, "numIndices": 0,
                                "all": [1, 2], "ctors": [3], "isRec": False, "isUnsafe": False, "isReflexive": False, "numNested": 0,
                            },
                            {
                                "name": 2, "levelParams": [], "type": 4, "numParams": 0, "numIndices": 1,
                                "all": [1, 2], "ctors": [4], "isRec": False, "isUnsafe": False, "isReflexive": False, "numNested": 0,
                            },
                        ],
                        "ctors": [
                            {"name": 3, "induct": 1, "cidx": 0, "numParams": 0, "numFields": 0, "levelParams": [], "type": 1, "isUnsafe": False},
                            {"name": 4, "induct": 2, "cidx": 0, "numParams": 0, "numFields": 0, "levelParams": [], "type": 5, "isUnsafe": False},
                        ],
                        "recs": [],
                    }
                }
            ),
        ]
        with self.assertRaisesRegex(ValueError, "nanoda_lib#100"):
            parse_ndjson_lines(lines)

    def test_nanoda_101_self_nested_inductive_rejected(self) -> None:
        # nanoda_lib#101: inductive Foo (α : Type) : Type | mk : Foo (Foo α) -> Foo α
        lines = [
            json.dumps({"meta": {"format": {"version": "3.1.0"}}}),
            json.dumps({"in": 1, "str": {"pre": 0, "str": "Foo"}}),
            json.dumps({"in": 2, "str": {"pre": 1, "str": "mk"}}),
            json.dumps({"in": 3, "str": {"pre": 0, "str": "α"}}),
            json.dumps({"il": 1, "succ": 0}),
            json.dumps({"ie": 0, "sort": 1}),
            json.dumps({"ie": 1, "const": {"name": 1, "us": []}}),
            json.dumps({"ie": 2, "forallE": {"name": 3, "binderInfo": "default", "type": 0, "body": 0}}),
            json.dumps({"ie": 3, "bvar": 0}),
            json.dumps({"ie": 4, "bvar": 1}),
            json.dumps({"ie": 5, "app": {"fn": 1, "arg": 3}}),  # Foo α
            json.dumps({"ie": 6, "app": {"fn": 1, "arg": 5}}),  # Foo (Foo α)
            json.dumps({"ie": 7, "app": {"fn": 1, "arg": 4}}),  # Foo α (shifted)
            json.dumps({"ie": 8, "forallE": {"name": 3, "binderInfo": "default", "type": 6, "body": 7}}),
            json.dumps({"ie": 9, "forallE": {"name": 3, "binderInfo": "default", "type": 0, "body": 8}}),
            json.dumps(
                {
                    "inductive": {
                        "types": [
                            {
                                "name": 1, "levelParams": [], "type": 2, "numParams": 1, "numIndices": 0,
                                "all": [1], "ctors": [2], "isRec": True, "isUnsafe": False, "isReflexive": False, "numNested": 1,
                            }
                        ],
                        "ctors": [
                            {"name": 2, "induct": 1, "cidx": 0, "numParams": 1, "numFields": 1, "levelParams": [], "type": 9, "isUnsafe": False}
                        ],
                        "recs": [],
                    }
                }
            ),
        ]
        with self.assertRaisesRegex(ValueError, "nanoda_lib#101"):
            parse_ndjson_lines(lines)

    def test_nanoda_102_indexed_single_ctor_proj_rejected(self) -> None:
        # nanoda_lib#102: inductive Idx : Nat -> Type | mk (v n : Nat) : Idx n; proj Idx 0 t
        lines = [
            json.dumps({"meta": {"format": {"version": "3.1.0"}}}),
            json.dumps({"in": 1, "str": {"pre": 0, "str": "Nat"}}),
            json.dumps({"in": 2, "str": {"pre": 1, "str": "zero"}}),
            json.dumps({"in": 3, "str": {"pre": 0, "str": "Idx"}}),
            json.dumps({"in": 4, "str": {"pre": 3, "str": "mk"}}),
            json.dumps({"in": 5, "str": {"pre": 0, "str": "x"}}),
            json.dumps({"il": 1, "succ": 0}),
            json.dumps({"ie": 0, "sort": 1}),
            json.dumps({"ie": 1, "const": {"name": 1, "us": []}}),
            json.dumps({"ie": 2, "const": {"name": 3, "us": []}}),
            json.dumps({"ie": 3, "bvar": 0}),
            json.dumps({"ie": 4, "forallE": {"name": 5, "binderInfo": "default", "type": 1, "body": 0}}),
            json.dumps({"ie": 5, "app": {"fn": 2, "arg": 3}}),
            json.dumps({"ie": 6, "forallE": {"name": 5, "binderInfo": "default", "type": 1, "body": 5}}),
            json.dumps({"ie": 7, "forallE": {"name": 5, "binderInfo": "default", "type": 1, "body": 6}}),
            json.dumps({"ie": 8, "proj": {"typeName": 3, "idx": 0, "struct": 3}}),
            json.dumps(
                {
                    "inductive": {
                        "types": [
                            {
                                "name": 1, "levelParams": [], "type": 0, "numParams": 0, "numIndices": 0,
                                "all": [1], "ctors": [2], "isRec": False, "isUnsafe": False, "isReflexive": False, "numNested": 0,
                            }
                        ],
                        "ctors": [
                            {"name": 2, "induct": 1, "cidx": 0, "numParams": 0, "numFields": 0, "levelParams": [], "type": 1, "isUnsafe": False}
                        ],
                        "recs": [],
                    }
                }
            ),
            json.dumps(
                {
                    "inductive": {
                        "types": [
                            {
                                "name": 3, "levelParams": [], "type": 4, "numParams": 0, "numIndices": 1,
                                "all": [3], "ctors": [4], "isRec": False, "isUnsafe": False, "isReflexive": False, "numNested": 0,
                            }
                        ],
                        "ctors": [
                            {"name": 4, "induct": 3, "cidx": 0, "numParams": 0, "numFields": 2, "levelParams": [], "type": 7, "isUnsafe": False}
                        ],
                        "recs": [],
                    }
                }
            ),
        ]
        with self.assertRaisesRegex(ValueError, "nanoda_lib#102"):
            parse_ndjson_lines(lines)


if __name__ == "__main__":
    unittest.main()
