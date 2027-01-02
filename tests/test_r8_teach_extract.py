#!/usr/bin/env python3
"""Pure-stdlib unit tests for Round 8 TEACH-1 extractor & fail-closed guards."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from campaigns import r8_teach_extract as te


def _make_sample_expr_graph() -> dict:
    """Build a valid typed-edge Expr graph covering all 9 core node kinds and 10 edge types."""
    return {
        "root": 0,
        "node_count": 12,
        "edge_count": 10,
        "truncated": False,
        "nodes": [
            {"id": 0, "kind": "forallE", "binder_info": "default", "binder_name": "secret_var"},
            {"id": 1, "kind": "const", "name": "Nat"},
            {"id": 2, "kind": "letE", "non_dep": True},
            {"id": 3, "kind": "sort", "level": "Prop"},
            {"id": 4, "kind": "lit", "lit_kind": "nat", "value": "3"},
            {"id": 5, "kind": "app"},
            {"id": 6, "kind": "lam", "binder_info": "default"},
            {"id": 7, "kind": "const", "name": "Prod"},
            {"id": 8, "kind": "proj", "type_name": "Prod", "idx": 0},
            {"id": 9, "kind": "bvar", "idx": 0},
            {"id": 10, "kind": "const", "name": "Nat"},
            {"id": 11, "kind": "bvar", "idx": 1},
        ],
        "edges": [
            [0, 1, "forall_dom"],
            [0, 2, "forall_body"],
            [2, 3, "let_type"],
            [2, 4, "let_val"],
            [2, 5, "let_body"],
            [5, 6, "app_fn"],
            [5, 11, "app_arg"],
            [6, 7, "lam_dom"],
            [6, 8, "lam_body"],
            [8, 9, "proj_struct"],
        ],
    }


def _make_simple_const_graph(name: str = "PhysProof.Demo.Target") -> dict:
    return {
        "root": 0,
        "node_count": 1,
        "edge_count": 0,
        "truncated": False,
        "nodes": [{"id": 0, "kind": "const", "name": name}],
        "edges": [],
    }


class TestAutoGenLookThrough(unittest.TestCase):
    def test_auto_generated_names_detected_and_real_theorems_preserved(self) -> None:
        autogen_cases = [
            "PhysProof.Foo._proof_1",
            "PhysProof.Foo.eq_1",
            "PhysProof.Foo.eq_def",
            "PhysProof.Foo.eq_unfold",
            "PhysProof.Foo.match_1",
            "Nat.recOn",
            "Bool.casesOn",
            "Nat.brecOn",
            "Option.noConfusion",
            "Nat.below",
            "_private.PhysProof.Foo.0.helper",
            "PhysProof._private.helper",
            "Prod.mk.injEq",
            "PhysProof.Foo.aux",
            "PhysProof.Foo._auxLemma.1",
            "PhysProof.Foo.aux_2",
            "PhysProof.Foo.splitter",
            "PhysProof.Foo.sizeOf_spec",
        ]
        for cname in autogen_cases:
            with self.subTest(autogen=cname):
                self.assertTrue(te.is_auto_generated_constant(cname))

        real_theorems = [
            "Nat.eq_zero_of_le_zero",
            "List.length_append",
            "Real.sq_sqrt",
            "PhysProof.Validation.casimirLamoreauxTest_consistent",
            "PhysProof.Foundations.BennettReversibility.runPermList_append",
            "Function.Bijective",
            "Equiv.symm_apply_apply",
        ]
        for cname in real_theorems:
            with self.subTest(real=cname):
                self.assertFalse(te.is_auto_generated_constant(cname))

    def test_recursive_lookthrough_expands_autogen_and_handles_cycles(self) -> None:
        aux_graph = {
            "Mod.foo._proof_1": ["Mod.foo.eq_1", "List.length_append", "Mod.foo._proof_2"],
            "Mod.foo.eq_1": ["Mod.foo._proof_1", "_private.Mod.0.secret"],
            "_private.Mod.0.secret": ["Real.sq_sqrt", "Prod.mk.injEq"],
            "Mod.foo._proof_2": ["Mod.self_thm", "Equiv.symm_apply_apply"],
            "Prod.mk.injEq": [],
        }
        answers, looked = te.resolve_premises_with_lookthrough(
            ["Mod.foo._proof_1", "Nat.add_comm"],
            aux_graph,
            self_name="Mod.self_thm",
        )
        self.assertEqual(
            answers,
            ["Equiv.symm_apply_apply", "List.length_append", "Nat.add_comm", "Real.sq_sqrt"],
        )
        self.assertIn("Mod.foo._proof_1", looked)
        self.assertIn("_private.Mod.0.secret", looked)
        self.assertIn("Prod.mk.injEq", looked)
        self.assertNotIn("Mod.self_thm", answers)

    def test_assert_no_autogen_leakage_positive_control(self) -> None:
        te.assert_no_autogen_leakage(
            ["List.length_append", "Nat.eq_zero_of_le_zero", "Real.sq_sqrt"]
        )

    def test_assert_no_autogen_leakage_rejects_leaked_autogen(self) -> None:
        with self.assertRaises(te.AutogenLeakageError):
            te.assert_no_autogen_leakage(["List.length_append", "PhysProof.Foo._proof_1"])
        with self.assertRaises(te.AutogenLeakageError):
            te.assert_no_autogen_leakage(["_private.PhysProof.Foo.0.bar"])
        with self.assertRaises(te.AutogenLeakageError):
            te.assert_no_autogen_leakage(["Prod.mk.injEq"])

    def test_sorry_ax_guard_positive_control(self) -> None:
        te.assert_no_sorry_ax(["List.length_append", "Real.sq_sqrt"], uses_sorry_ax=False)

    def test_sorry_ax_guard_rejects_direct_and_lookthrough_sorry_ax(self) -> None:
        with self.assertRaises(te.SorryAxLeakageError):
            te.assert_no_sorry_ax(["List.length_append", "sorryAx"])
        with self.assertRaises(te.SorryAxLeakageError):
            te.assert_no_sorry_ax(["List.length_append"], uses_sorry_ax=True)
        with self.assertRaises(te.SorryAxLeakageError):
            te.resolve_premises_with_lookthrough(
                ["Mod.foo._proof_1"],
                {"Mod.foo._proof_1": ["sorryAx", "List.length_append"]},
                self_name="Mod.foo",
            )


class TestUbiquitousFilterAndAllowlist(unittest.TestCase):
    def test_core_primitives_and_five_percent_cutoff(self) -> None:
        records = []
        for i in range(20):
            used = ["Eq.symm", "congrArg", "propext", f"Unique.thm_{i}"]
            if i < 2:
                used.append("TooCommon.lemma")  # 2/20 = 10% > 5% -> dropped
            if i == 0:
                used.append("BoundaryFivePct.lemma")  # 1/20 = 5.0% -> kept
            lib = "PhysProof" if i < 10 else ("TauCeti" if i < 15 else "Mathlib")
            records.append(
                {
                    "library": lib,
                    "module": f"{lib}.Demo",
                    "name": f"{lib}.Demo.t{i}",
                    "type_graph": _make_simple_const_graph(),
                    "used_theorems_raw": used,
                }
            )

        spec = te.compute_ubiquitous_filter(records, doc_freq_threshold=0.05, min_theorems_for_freq_filter=1)
        self.assertTrue(spec.freq_filter_applied)
        self.assertEqual(spec.libraries_included, ("Mathlib", "PhysProof", "TauCeti"))
        self.assertEqual(spec.freq_dropped, ("TooCommon.lemma",))
        self.assertIn("Eq.symm", spec.dropped_all)
        self.assertIn("propext", spec.dropped_all)
        self.assertNotIn("BoundaryFivePct.lemma", spec.dropped_all)

        with tempfile.TemporaryDirectory() as td:
            uf_path = Path(td) / "ubiquitous_filter.json"
            sha = te.save_ubiquitous_filter(spec, uf_path)
            loaded, loaded_sha = te.load_ubiquitous_filter(uf_path, expected_sha256=sha)
            self.assertEqual(loaded_sha, sha)
            self.assertEqual(loaded["freq_dropped"], ["TooCommon.lemma"])

        filtered0 = te.apply_ubiquitous_filter(records[0]["used_theorems_raw"], set(spec.dropped_all))
        self.assertEqual(filtered0, ["BoundaryFivePct.lemma", "Unique.thm_0"])

    def test_module_allowlist_excludes_validation_includes_thirdparty(self) -> None:
        self.assertTrue(te.is_module_allowed("PhysProof.Foundations.BennettReversibility"))
        self.assertTrue(te.is_module_allowed("PhysProof.ThirdParty.DeepMind.AQFTDHR.LatticeAlgebra"))
        self.assertTrue(te.is_module_allowed("TauCeti.Physics.Basic"))
        self.assertTrue(te.is_module_allowed("Mathlib.Data.Nat.Basic"))
        self.assertFalse(te.is_module_allowed("PhysProof.Validation"))
        self.assertFalse(te.is_module_allowed("PhysProof.Validation.RootGates"))
        self.assertFalse(te.is_module_allowed("OtherLib.Foo"))

        with self.assertRaises(te.ExcludedModuleError):
            te.assert_module_allowed("PhysProof.Validation.RootGates")

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            p_root = base / "build" / "lib" / "lean" / "PhysProof"
            (p_root / "Validation").mkdir(parents=True)
            (p_root / "ThirdParty" / "DeepMind").mkdir(parents=True)
            (p_root / "Foundations").mkdir(parents=True)
            (p_root / "Validation" / "RootGates.olean").write_bytes(b"")
            (p_root / "ThirdParty" / "DeepMind" / "LatticeAlgebra.olean").write_bytes(b"")
            (p_root / "Foundations" / "BennettReversibility.olean").write_bytes(b"")
            mods = te.discover_modules_in_cache(base, libraries=("PhysProof",))
            self.assertEqual(
                mods,
                [
                    "PhysProof.Foundations.BennettReversibility",
                    "PhysProof.ThirdParty.DeepMind.LatticeAlgebra",
                ],
            )

    def test_tactic_meta_exclusion_positive_control(self) -> None:
        self.assertTrue(te.is_module_allowed("Mathlib.Algebra.Ring.Basic"))
        self.assertTrue(te.is_module_allowed("PhysProof.Foundations.BennettReversibility"))
        self.assertFalse(te.is_tactic_meta_module("Mathlib.Algebra.Ring.Basic"))
        te.assert_no_tactic_meta_leakage(
            ["List.foldl_append", "Real.log_le_sub_one_of_pos"],
            tactic_meta_constants={"Ring.mul_pf_left"},
            const_to_module={"Nat.ring_helper": "Mathlib.Tactic.Ring.Common"},
            context="positive_control",
        )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Verify .olean discovery splits regular Mathlib vs Mathlib.Tactic*/Mathlib.Meta*
            m_root = td_p / "packages" / "mathlib" / ".lake" / "build" / "lib" / "lean" / "Mathlib"
            (m_root / "Algebra").mkdir(parents=True)
            (m_root / "Tactic" / "Ring").mkdir(parents=True)
            (m_root / "Meta").mkdir(parents=True)
            (m_root / "Algebra" / "Basic.olean").write_bytes(b"")
            (m_root / "Tactic.olean").write_bytes(b"")
            (m_root / "Tactic" / "Ring" / "Common.olean").write_bytes(b"")
            (m_root / "Meta" / "NormNum.olean").write_bytes(b"")

            allowed_math = te.discover_modules_in_cache(td_p, libraries=("Mathlib",))
            self.assertEqual(allowed_math, ["Mathlib.Algebra.Basic"])
            tm_mods = te.discover_tactic_meta_modules_in_cache(td_p)
            self.assertEqual(
                tm_mods,
                ["Mathlib.Meta.NormNum", "Mathlib.Tactic", "Mathlib.Tactic.Ring.Common"],
            )

            # Verify build_tactic_meta_constant_set merges JSON dump + defs/theorems + const_to_module
            dump_path = td_p / "tm_dump.jsonl"
            dump_path.write_text(
                json.dumps({"name": "Ring.mul_pf_left", "module": "Mathlib.Tactic.Ring.Common"}) + "\n"
                + json.dumps({"name": "Nat.norm_num_add", "module": "Mathlib.Meta.NormNum"}) + "\n",
                encoding="utf-8",
            )
            tm_consts, tm_sha = te.build_tactic_meta_constant_set(
                def_records=[{"name": "Linarith.aux_lem", "module": "Mathlib.Tactic.Linarith"}],
                const_to_module={"Positivity.core_lem": "Mathlib.Tactic.Positivity"},
                olean_dump_path=dump_path,
            )
            self.assertEqual(
                tm_consts,
                ("Linarith.aux_lem", "Nat.norm_num_add", "Positivity.core_lem", "Ring.mul_pf_left"),
            )
            self.assertEqual(len(tm_sha), 64)

            # Verify package_dataset drops tactic/meta from used_theorems & locks SHA-256 in ubiquitous_filter.json,
            # while preserving used_theorems_with_tactic_helpers for secondary legacy reporting!
            out_dir = td_p / "pkg"
            thms = [
                {
                    "module": "PhysProof.Foundations.Demo",
                    "name": "PhysProof.Foundations.Demo.real_thm",
                    "decl_index": 0,
                    "type_graph": _make_simple_const_graph("Nat"),
                    "used_theorems_raw": [
                        "List.foldl_append",
                        "Mathlib.Tactic.Ring.Common.mul_pf_left",
                        "Ring.mul_pf_left",
                        "Eq.refl",
                    ],
                }
            ]
            meta = te.package_dataset(
                thms,
                [],
                out_dir=out_dir,
                tactic_meta_constants_path=dump_path,
                min_theorems_for_freq_filter=100,
                allow_unverified_smoke=True,
            )
            self.assertEqual(meta["tactic_meta_module_prefixes"], ["Mathlib.Tactic", "Mathlib.Meta"])
            self.assertEqual(meta["total_used_theorems_filtered"], 1)
            self.assertEqual(meta["total_used_theorems_with_tactic_helpers"], 3)
            self.assertEqual(meta["total_tactic_meta_premises_dropped"], 2)

            emitted = json.loads((out_dir / "theorems.jsonl").read_text(encoding="utf-8").strip())
            self.assertEqual(emitted["used_theorems"], ["List.foldl_append"])
            self.assertEqual(
                emitted["used_theorems_with_tactic_helpers"],
                ["List.foldl_append", "Mathlib.Tactic.Ring.Common.mul_pf_left", "Ring.mul_pf_left"],
            )
            self.assertEqual(emitted["tactic_meta_dropped_count"], 2)

            uf_data, _ = te.load_ubiquitous_filter(out_dir / "ubiquitous_filter.json")
            self.assertIn("Ring.mul_pf_left", uf_data["tactic_meta_constants"])
            self.assertIn("Mathlib.Tactic.Ring.Common.mul_pf_left", uf_data["tactic_meta_constants"])
            self.assertEqual(len(uf_data["tactic_meta_constants_sha256"]), 64)

            # Verify Lean dump template + scoped dump command
            self.assertIn("dumpTacticMetaConstants", te.LEAN_EXTRACTOR_SOURCE)
            self.assertIn("--dump-tactic-meta-constants", te.LEAN_EXTRACTOR_SOURCE)
            self.assertIn("--modules-file", te.LEAN_EXTRACTOR_SOURCE)
            cmd = te.build_scoped_tactic_meta_dump_command(
                "/usr/bin/lean",
                td_p / "script.lean",
                out_jsonl=td_p / "out.jsonl",
                modules_file=td_p / "mods.txt",
            )
            self.assertIn("--dump-tactic-meta-constants", cmd)

    def test_tactic_meta_exclusion_rejects_modules_and_leaked_premises(self) -> None:
        for bad_mod in (
            "Mathlib.Tactic",
            "Mathlib.Tactic.Ring.Common",
            "Mathlib.Meta",
            "Mathlib.Meta.NormNum",
        ):
            self.assertTrue(te.is_tactic_meta_module(bad_mod))
            self.assertFalse(te.is_module_allowed(bad_mod))
            with self.assertRaises(te.ExcludedModuleError):
                te.assert_module_allowed(bad_mod)

        # Prefix-matched tactic/meta constant rejected fail-closed
        with self.assertRaises(te.TacticMetaLeakageError):
            te.assert_no_tactic_meta_leakage(
                ["List.foldl_append", "Mathlib.Tactic.Ring.Common.mul_pf_left"],
                context="prefix_leak",
            )
        with self.assertRaises(te.TacticMetaLeakageError):
            te.assert_no_tactic_meta_leakage(
                ["Mathlib.Meta.NormNum.evalAdd"],
                context="meta_prefix_leak",
            )

        # Non-prefix constant defined in Mathlib.Tactic.* rejected via tactic_meta_constants / const_to_module
        with self.assertRaises(te.TacticMetaLeakageError):
            te.assert_no_tactic_meta_leakage(
                ["Ring.mul_pf_left"],
                tactic_meta_constants={"Ring.mul_pf_left"},
                context="non_prefix_set_leak",
            )
        with self.assertRaises(te.TacticMetaLeakageError):
            te.assert_no_tactic_meta_leakage(
                ["Nat.ring_helper"],
                const_to_module={"Nat.ring_helper": "Mathlib.Tactic.Ring.Common"},
                context="non_prefix_map_leak",
            )

        # Tampered tactic_meta_constants_sha256 rejected by load_ubiquitous_filter
        with tempfile.TemporaryDirectory() as td:
            uf_path = Path(td) / "ubiquitous_filter.json"
            spec = te.compute_ubiquitous_filter(
                [
                    {
                        "library": "PhysProof",
                        "module": "PhysProof.Demo",
                        "name": "PhysProof.Demo.t0",
                        "type_graph": _make_simple_const_graph(),
                        "used_theorems_raw": ["Mathlib.Tactic.Ring.Common.mul_pf_left"],
                    }
                ]
            )
            te.save_ubiquitous_filter(spec, uf_path)
            raw = json.loads(uf_path.read_text(encoding="utf-8"))
            raw["tactic_meta_constants_sha256"] = "0" * 64
            uf_path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(te.TeachExtractError):
                te.load_ubiquitous_filter(uf_path)

            # Theorem from Mathlib.Tactic.* rejected by package_dataset
            with self.assertRaises(te.ExcludedModuleError):
                te.package_dataset(
                    [
                        {
                            "module": "Mathlib.Tactic.Ring.Common",
                            "name": "Mathlib.Tactic.Ring.Common.mul_pf_left",
                            "decl_index": 0,
                            "type_graph": _make_simple_const_graph(),
                            "used_theorems_raw": [],
                        }
                    ],
                    [],
                    out_dir=Path(td) / "bad_tm",
                    allow_unverified_smoke=True,
                )


class TestExprGraphAndHaveSteps(unittest.TestCase):
    def test_expr_graph_validates_and_anonymizes_all_names_hidden(self) -> None:
        g = _make_sample_expr_graph()
        te.validate_expr_graph(g)
        anon = te.anonymize_expr_graph(g)
        te.validate_expr_graph(anon)
        self.assertTrue(anon["names_hidden"])
        # Node 1 and Node 10 both had "Nat" -> same anonymous token
        self.assertEqual(anon["nodes"][1]["name"], anon["nodes"][10]["name"])
        # Node 7 ("Prod") and Node 8 proj type_name ("Prod") -> same anonymous token
        self.assertEqual(anon["nodes"][7]["name"], anon["nodes"][8]["type_name"])
        # Binder name stripped and literal value anonymized
        self.assertNotIn("binder_name", anon["nodes"][0])
        self.assertTrue(anon["nodes"][4]["value"].startswith("L_"))
        dumped = json.dumps(anon)
        self.assertNotIn('"Nat"', dumped)
        self.assertNotIn('"Prod"', dumped)
        self.assertNotIn("secret_var", dumped)
        self.assertNotIn('"3"', dumped)

    def test_global_bijective_anonymization_consistent_across_graphs(self) -> None:
        g1 = _make_sample_expr_graph()
        g2 = {
            "root": 0,
            "node_count": 4,
            "edge_count": 2,
            "truncated": False,
            "nodes": [
                {"id": 0, "kind": "app"},
                {"id": 1, "kind": "const", "name": "Eq"},
                {"id": 2, "kind": "const", "name": "Nat"},
                {"id": 3, "kind": "lit", "lit_kind": "str", "value": "hello"},
            ],
            "edges": [[0, 1, "app_fn"], [0, 2, "app_arg"]],
        }
        g3 = _make_simple_const_graph("Unseen.Const")
        cmap, lmap = te.build_global_anonymization_map([g1, g2], seed=20270101)
        # Pure logical connectives preserved verbatim; domain constants (Nat, Prod) anonymized 1-based.
        self.assertNotIn("Eq", cmap)
        self.assertIn("Nat", cmap)
        self.assertIn("Prod", cmap)
        self.assertTrue(all(v.startswith("C_") and v != "C_000000" for v in cmap.values()))
        self.assertEqual(sorted(cmap.values()), ["C_000001", "C_000002"])
        self.assertEqual(sorted(lmap.values()), ["L_000001", "L_000002"])

        a1 = te.anonymize_expr_graph(g1, const_map=cmap, lit_map=lmap, allow_extend=False)
        a2 = te.anonymize_expr_graph(g2, const_map=cmap, lit_map=lmap, allow_extend=False)
        a3 = te.anonymize_expr_graph(g3, const_map=cmap, lit_map=lmap, allow_extend=False)
        self.assertEqual(a2["nodes"][1]["name"], "Eq")  # logical primitive preserved
        self.assertEqual(a1["nodes"][1]["name"], a2["nodes"][2]["name"])  # Nat consistent
        self.assertEqual(a3["nodes"][0]["name"], "C_UNK")
        self.assertNotIn("hello", json.dumps(a2))

    def test_v2_m1_typeclass_instance_filter_preserves_instanton_and_finite_theorems(self) -> None:
        inst_names = frozenset({"Complex.instCompleteSpace", "fact_one_le_two_ennreal", "lp.completeSpace"})
        # Real physics theorems starting with `inst` + lowercase or concluding a Prop-class MUST be kept.
        self.assertFalse(te.is_camel_case_inst_name("PhysProof.Gauge.instanton_action_pos"))
        self.assertFalse(te.is_camel_case_inst_name("PhysProof.Plasma.instability_growth_rate"))
        self.assertTrue(te.is_camel_case_inst_name("PhysProof.Foo.instNonemptyFoo"))

        self.assertFalse(te.is_typeclass_instance_decl("PhysProof.Gauge.instanton_action_pos", "thm", inst_names))
        self.assertFalse(te.is_typeclass_instance_decl("PhysProof.Stats.finite_sample_space", "thm", inst_names))
        self.assertFalse(te.is_typeclass_instance_decl("PhysProof.Foo.instNonemptyFoo", "thm", inst_names))

        # Genuine registered instances and camelCase inst* defs MUST be dropped.
        self.assertTrue(te.is_typeclass_instance_decl("Complex.instCompleteSpace", "thm", inst_names))
        self.assertTrue(te.is_typeclass_instance_decl("fact_one_le_two_ennreal", "defn", inst_names))
        self.assertTrue(te.is_typeclass_instance_decl("PhysProof.Foo.instNonemptyFoo", "defn", inst_names))
        self.assertFalse(te.is_typeclass_instance_decl("PhysProof.Gauge.instanton_action", "defn", inst_names))

    def test_expr_graph_rejects_bad_edge_or_kind(self) -> None:
        bad_edge = _make_sample_expr_graph()
        bad_edge["edges"] = bad_edge["edges"] + [[0, 99, "app_fn"]]
        bad_edge["edge_count"] = len(bad_edge["edges"])
        with self.assertRaises(te.ExprGraphValidationError):
            te.validate_expr_graph(bad_edge)

        bad_kind = _make_simple_const_graph()
        bad_kind["nodes"][0]["kind"] = "bogus_kind"
        with self.assertRaises(te.ExprGraphValidationError):
            te.validate_expr_graph(bad_kind)

    def test_have_step_validation_and_filtering(self) -> None:
        step = {
            "module": "PhysProof.Foundations.BennettReversibility",
            "parent_theorem": "PhysProof.Foundations.BennettReversibility.runPermList_take_computeList",
            "step_index": 0,
            "have_kind": "letE",
            "local_ctx_binders_count": 4,
            "local_hyps_exprs": [
                {"pos": 2, "bvar_index": 1, "type_graph": _make_simple_const_graph("LE.le")}
            ],
            "have_goal_type_expr": _make_sample_expr_graph(),
            "used_theorems_in_have_proof": ["Eq.symm", "List.length_map", "List.length_finRange"],
        }
        cleaned = te.validate_have_step(step, dropped_ubiquitous=te.CORE_UBIQUITOUS_PRIMITIVES)
        self.assertEqual(cleaned["used_theorems_in_have_proof"], ["List.length_finRange", "List.length_map"])
        self.assertEqual(cleaned["constants"], ["Nat", "Prod"])

        bad_step = dict(step)
        bad_step["used_theorems_in_have_proof"] = ["List.length_map", "Foo._proof_3"]
        with self.assertRaises(te.AutogenLeakageError):
            te.validate_have_step(bad_step)

    def test_lean_extractor_source_has_binder_fuel_and_sorry_instance_filters(self) -> None:
        src = te.LEAN_EXTRACTOR_SOURCE
        self.assertIn("(unfoldFuel : Nat := 12) (binderFuel : Nat := 256)", src)
        self.assertIn("body unfoldFuel (binderFuel - 1)", src)
        self.assertIn("isCamelCaseInstName", src)
        self.assertIn("if instanceNames.contains name then", src)
        self.assertIn("Lean.declRangeExt", src)
        self.assertIn("collectDeclPositions", src)
        self.assertIn('"decl_index", toJson declIdx', src)
        self.assertIn("skipped_sorry_theorems", src)
        self.assertIn('record_type", Json.str "def"', src)


class TestDisjointnessAndProvenanceGuards(unittest.TestCase):
    def test_disjoint_modules_positive_control(self) -> None:
        train = [{"module": "PhysProof.A", "name": "PhysProof.A.t1"}]
        val = [{"module": "PhysProof.B", "name": "PhysProof.B.t2"}]
        te.assert_disjoint_modules(train, val)

    def test_disjoint_modules_rejects_shared_module_leakage(self) -> None:
        train = [{"module": "PhysProof.A", "name": "PhysProof.A.t1"}]
        val = [{"module": "PhysProof.A", "parent_theorem": "PhysProof.A.t1", "step_index": 0}]
        with self.assertRaises(te.SplitLeakageError):
            te.assert_disjoint_modules(train, val)

    def test_disjoint_from_t3_eval_positive_control(self) -> None:
        eval_manifest = {
            "goal_names": ["PhysProof.Exam.g1"],
            "modules": ["PhysProof.ExamMod"],
            "donating_lanes": ["order-5", "area-5"],
            "type_graph_hashes": [te.compute_normalized_type_graph_hash(_make_simple_const_graph("ExamTarget"))],
        }
        extras = [
            {
                "name": "PhysProof.Other.t1",
                "module": "PhysProof.Other",
                "source_lane": "teach-extra",
                "type_graph": _make_simple_const_graph("OtherTarget"),
            }
        ]
        te.assert_disjoint_from_t3_eval(extras, eval_manifest)

    def test_disjoint_from_t3_eval_rejects_all_overlap_vectors(self) -> None:
        eval_graph = _make_simple_const_graph("ExamTarget")
        eval_manifest = {
            "goal_names": ["PhysProof.Exam.g1"],
            "modules": ["PhysProof.ExamMod"],
            "donating_lanes": ["order-5"],
            "type_graph_hashes": [te.compute_normalized_type_graph_hash(eval_graph)],
        }
        # 1. goal name overlap
        with self.assertRaises(te.T3ContaminationError):
            te.assert_disjoint_from_t3_eval([{"name": "PhysProof.Exam.g1", "module": "PhysProof.Safe"}], eval_manifest)
        # 2. module overlap
        with self.assertRaises(te.T3ContaminationError):
            te.assert_disjoint_from_t3_eval([{"name": "PhysProof.ExamMod.sib", "module": "PhysProof.ExamMod"}], eval_manifest)
        # 3. donating lane overlap
        with self.assertRaises(te.T3ContaminationError):
            te.assert_disjoint_from_t3_eval(
                [{"name": "PhysProof.Safe.t", "module": "PhysProof.Safe", "source_lane": "ORDER-5"}],
                eval_manifest,
            )
        # 4. normalized type_graph hash overlap
        with self.assertRaises(te.T3ContaminationError):
            te.assert_disjoint_from_t3_eval(
                [{"name": "PhysProof.Safe.dup", "module": "PhysProof.Safe", "type_graph": eval_graph}],
                eval_manifest,
            )

    def test_verify_olean_provenance_positive_control(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "PhysProof"
            lake = root / "base-lake"
            repo.mkdir()
            (repo / "PhysProof").mkdir()
            src_lean = repo / "PhysProof" / "Demo.lean"
            src_lean.write_text("theorem demo : True := trivial\n", encoding="utf-8")
            manifest = repo / "lake-manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "packages": [
                            {"name": "TauCeti", "rev": te.SNAPSHOT_TAUCETI_REV},
                            {"name": "mathlib", "rev": te.SNAPSHOT_MATHLIB_REV},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            m_sha = te.sha256_file(manifest)

            git_env = dict(os.environ, GIT_AUTHOR_NAME="Test", GIT_AUTHOR_EMAIL="test@example.com",
                           GIT_COMMITTER_NAME="Test", GIT_COMMITTER_EMAIL="test@example.com")
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True, env=git_env)
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True, env=git_env)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "snap"], check=True, env=git_env)
            commit = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
            ).stdout.strip()

            ol = lake / "build" / "lib" / "lean" / "PhysProof" / "Demo.olean"
            ol.parent.mkdir(parents=True)
            ol.write_bytes(b"olean-placeholder")

            prov = te.verify_olean_provenance(
                repo,
                lake,
                expected_commit=commit,
                expected_lake_manifest_sha256=m_sha,
                sample_modules=["PhysProof.Demo"],
                require_olean_not_older_than_source=True,
            )
            self.assertEqual(prov["physproof_commit"], commit)
            self.assertEqual(prov["lake_manifest_sha256"], m_sha)
            self.assertEqual(prov["tauceti_rev"], te.SNAPSHOT_TAUCETI_REV)
            self.assertEqual(prov["orphan_olean_count"], 0)

    def test_verify_olean_provenance_rejects_orphan_olean_bad_manifest_and_bad_pkg_git(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "PhysProof"
            lake = root / "base-lake"
            repo.mkdir()
            (repo / "PhysProof").mkdir()
            (repo / "PhysProof" / "Demo.lean").write_text("theorem demo : True := trivial\n", encoding="utf-8")
            manifest = repo / "lake-manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "packages": [
                            {"name": "TauCeti", "rev": te.SNAPSHOT_TAUCETI_REV},
                            {"name": "mathlib", "rev": te.SNAPSHOT_MATHLIB_REV},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            m_sha = te.sha256_file(manifest)

            git_env = dict(os.environ, GIT_AUTHOR_NAME="Test", GIT_AUTHOR_EMAIL="test@example.com",
                           GIT_COMMITTER_NAME="Test", GIT_COMMITTER_EMAIL="test@example.com")
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True, env=git_env)
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True, env=git_env)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "snap"], check=True, env=git_env)
            commit = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
            ).stdout.strip()

            ol = lake / "build" / "lib" / "lean" / "PhysProof" / "Demo.olean"
            ol.parent.mkdir(parents=True)
            ol.write_bytes(b"olean-placeholder")

            # 1. Wrong manifest sha -> fail-closed
            with self.assertRaises(te.ProvenanceError):
                te.verify_olean_provenance(
                    repo, lake, expected_commit=commit, expected_lake_manifest_sha256="0" * 64
                )

            # 2. Orphan post-snapshot .olean with no matching .lean in repo -> fail-closed
            orphan = lake / "build" / "lib" / "lean" / "PhysProof" / "FuturePostSnapshot.olean"
            orphan.write_bytes(b"future-olean")
            with self.assertRaises(te.ProvenanceError) as ctx:
                te.verify_olean_provenance(
                    repo, lake, expected_commit=commit, expected_lake_manifest_sha256=m_sha
                )
            self.assertIn("orphan", str(ctx.exception).lower())
            orphan.unlink()

            # 3. Mismatched TauCeti package .git HEAD -> fail-closed
            tau_pkg = lake / "packages" / "TauCeti"
            tau_pkg.mkdir(parents=True)
            (tau_pkg / "README.md").write_text("tau\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(tau_pkg), "init", "-q"], check=True, env=git_env)
            subprocess.run(["git", "-C", str(tau_pkg), "add", "."], check=True, env=git_env)
            subprocess.run(["git", "-C", str(tau_pkg), "commit", "-q", "-m", "wrong-rev"], check=True, env=git_env)
            with self.assertRaises(te.ProvenanceError) as ctx2:
                te.verify_olean_provenance(
                    repo, lake, expected_commit=commit, expected_lake_manifest_sha256=m_sha
                )
            self.assertIn("TauCeti", str(ctx2.exception))

            # 4. Stale olean older than source -> fail-closed when required
            subprocess.run(["rm", "-rf", str(tau_pkg)], check=True)
            os.utime(ol, (1000, 1000))
            with self.assertRaises(te.ProvenanceError):
                te.verify_olean_provenance(
                    repo,
                    lake,
                    expected_commit=commit,
                    expected_lake_manifest_sha256=m_sha,
                    sample_modules=["PhysProof.Demo"],
                    require_olean_not_older_than_source=True,
                )


class TestSnapshotAndMemoryScopeGuards(unittest.TestCase):
    def test_snapshot_commit_positive_control(self) -> None:
        got = te.validate_snapshot_commit(
            te.SNAPSHOT_COMMIT,
            commit_unix_ts=te.SNAPSHOT_COMMIT_UNIX_TS,
        )
        self.assertEqual(got, te.SNAPSHOT_COMMIT)

    def test_snapshot_commit_rejects_mismatched_and_post_snapshot(self) -> None:
        with self.assertRaises(te.SnapshotLeakageError):
            te.validate_snapshot_commit("0" * 40)
        with self.assertRaises(te.SnapshotLeakageError):
            te.validate_snapshot_commit("not-a-commit")
        with self.assertRaises(te.SnapshotLeakageError):
            te.validate_snapshot_commit(
                te.SNAPSHOT_COMMIT,
                commit_unix_ts=te.SNAPSHOT_COMMIT_UNIX_TS + 1,
            )

    def test_memory_scoped_command_positive_control(self) -> None:
        argv = te.build_scoped_extract_command(
            "/usr/bin/lean",
            "TeachExtractModule.lean",
            out_jsonl="out.jsonl",
            modules=["PhysProof.Foundations.BennettReversibility"],
            memory_max="12G",
        )
        self.assertEqual(argv[0], "systemd-run")
        te.validate_memory_scoped_command(argv)

        with tempfile.TemporaryDirectory() as td:
            wrapper = Path(td) / "run-heavy.sh"
            wrapper.write_text(
                "#!/usr/bin/env bash\n# comment line\nexec systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -- \"$@\"\n",
                encoding="utf-8",
            )
            argv_w = te.build_scoped_extract_command(
                "/usr/bin/lean",
                "TeachExtractModule.lean",
                out_jsonl="out.jsonl",
                modules=["PhysProof.Foundations.BennettReversibility"],
                run_heavy_script=wrapper,
            )
            self.assertEqual(argv_w[0], str(wrapper))

    def test_memory_scoped_command_rejects_unscoped_or_excessive_memory(self) -> None:
        with self.assertRaises(te.MemoryScopeViolationError):
            te.validate_memory_scoped_command(["lean", "--run", "TeachExtractModule.lean", "PhysProof.All"])
        with self.assertRaises(te.MemoryScopeViolationError):
            te.validate_memory_scoped_command(
                [
                    "systemd-run",
                    "--user",
                    "--scope",
                    "-p",
                    "MemoryMax=24G",
                    "-p",
                    "MemorySwapMax=0",
                    "--",
                    "lean",
                ]
            )
        with self.assertRaises(te.MemoryScopeViolationError):
            te.validate_memory_scoped_command(
                [
                    "systemd-run",
                    "--user",
                    "--scope",
                    "-p",
                    "MemoryMax=12G",
                    "-p",
                    "MemorySwapMax=2G",
                    "--",
                    "lean",
                ]
            )
        with self.assertRaises(te.MemoryScopeViolationError):
            te.build_scoped_extract_command(
                "lean",
                "script.lean",
                out_jsonl="out.jsonl",
                modules=[f"PhysProof.M{i}" for i in range(9)],
            )

    def test_wrapper_script_commented_out_memory_max_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            spoof = Path(td) / "spoof.sh"
            spoof.write_text(
                "#!/usr/bin/env bash\n"
                "# systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -- \"$@\"\n"
                "exec \"$@\"\n",
                encoding="utf-8",
            )
            with self.assertRaises(te.MemoryScopeViolationError):
                te.validate_memory_scoped_command([str(spoof), "lean", "--run", "script.lean"])


class TestChunkingAndDatasetPackaging(unittest.TestCase):
    def test_chunk_positive_control(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "sample.jsonl"
            payload = (b'{"k":"v","n":12345}\n' * 600) + b"tail-bytes"
            src.write_bytes(payload)

            chunks_dir = root / "chunks"
            manifest = te.chunk_file(src, chunks_dir, max_chunk_bytes=2048)
            self.assertGreater(manifest["chunk_count"], 3)
            for entry in manifest["chunks"]:
                self.assertLessEqual(entry["size_bytes"], 2048)

            rebuilt = root / "rebuilt.jsonl"
            ver = te.verify_and_reassemble_chunks(chunks_dir, rebuilt)
            self.assertTrue(ver["ok"])
            self.assertEqual(rebuilt.read_bytes(), payload)

    def test_chunk_roundtrip_and_corruption_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "sample.jsonl"
            payload = (b'{"k":"v","n":12345}\n' * 600) + b"tail-bytes"
            src.write_bytes(payload)

            chunks_dir = root / "chunks"
            te.chunk_file(src, chunks_dir, max_chunk_bytes=2048)

            c1 = chunks_dir / "chunk_00001.part"
            corrupted = bytearray(c1.read_bytes())
            corrupted[0] ^= 0xFF
            c1.write_bytes(bytes(corrupted))
            bad_out = root / "should_not_exist.jsonl"
            with self.assertRaises(te.ChunkIntegrityError) as ctx:
                te.verify_and_reassemble_chunks(chunks_dir, bad_out)
            self.assertIn("chunk_00001.part SHA-256 mismatch", str(ctx.exception))
            self.assertFalse(bad_out.exists())

    def test_chunk_rejects_oversized_limit_and_missing_chunk(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "a.jsonl"
            src.write_bytes(b"hello world\n")
            with self.assertRaises(te.ChunkIntegrityError):
                te.chunk_file(src, root / "c_big", max_chunk_bytes=te.MAX_CHUNK_BYTES + 1)

            chunks_dir = root / "c_ok"
            te.chunk_file(src, chunks_dir, max_chunk_bytes=5)
            (chunks_dir / "chunk_00001.part").unlink()
            with self.assertRaises(te.ChunkIntegrityError):
                te.verify_and_reassemble_chunks(chunks_dir, root / "out.jsonl")

    def _make_valid_provenance(self) -> dict:
        return {
            "schema": te.PROVENANCE_SCHEMA,
            "physproof_commit": te.SNAPSHOT_COMMIT,
            "lake_manifest_sha256": te.SNAPSHOT_LAKE_MANIFEST_SHA256,
            "tauceti_rev": te.SNAPSHOT_TAUCETI_REV,
            "mathlib_rev": te.SNAPSHOT_MATHLIB_REV,
            "verified_package_git_revs": {},
            "physproof_olean_count": 1,
            "orphan_olean_count": 0,
            "oldest_olean_mtime_unix": 1798000000,
            "newest_olean_mtime_unix": 1798000001,
            "checked_sample_modules": 1,
            "stale_sample_modules_count": 0,
            "stale_sample_modules": [],
        }

    def test_package_dataset_requires_provenance_positive_control(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "packaged_prov"
            # Reverse-alphabetical names to verify decl_index preserves elaboration order even after sorting.
            thms = [
                {
                    "module": "PhysProof.Foundations.BennettReversibility",
                    "name": "PhysProof.Foundations.BennettReversibility.z_elaborated_first",
                    "decl_index": 0,
                    "decl_kind": "thm",
                    "statement": "True",
                    "module_imports": ["Mathlib.Data.List.FinRange"],
                    "type_graph": _make_sample_expr_graph(),
                    "used_theorems_raw": ["List.foldl_append"],
                },
                {
                    "module": "PhysProof.Foundations.BennettReversibility",
                    "name": "PhysProof.Foundations.BennettReversibility.a_elaborated_second",
                    "decl_index": 1,
                    "decl_kind": "thm",
                    "statement": "True",
                    "module_imports": ["Mathlib.Data.List.FinRange"],
                    "type_graph": _make_simple_const_graph("Nat"),
                    "used_theorems_raw": ["PhysProof.Foundations.BennettReversibility.z_elaborated_first"],
                },
            ]
            defs = [
                {
                    "module": "PhysProof.Foundations.BennettReversibility",
                    "name": "PhysProof.Foundations.BennettReversibility.runPermList",
                    "decl_index": 0,
                    "kind": "def",
                    "statement": "List (Equiv.Perm α) → α → α",
                    "constants": ["Equiv.Perm", "List"],
                    "rhs_constants": ["List.foldl"],
                    "module_imports": ["Mathlib.Data.List.FinRange"],
                }
            ]
            meta = te.package_dataset(
                thms,
                [],
                raw_def_records=defs,
                out_dir=out_dir,
                snapshot_commit=te.SNAPSHOT_COMMIT,
                provenance=self._make_valid_provenance(),
                min_theorems_for_freq_filter=100,
                max_chunk_bytes=4096,
            )
            te.validate_dataset_metadata(meta)
            rows = [json.loads(l) for l in (out_dir / "theorems.jsonl").read_text(encoding="utf-8").splitlines()]
            # Sorted alphabetically in JSONL: a_elaborated_second comes before z_elaborated_first,
            # while decl_index preserves exact elaboration order (z=0 < a=1)!
            by_name = {r["name"].split(".")[-1]: r["decl_index"] for r in rows}
            self.assertEqual(by_name, {"z_elaborated_first": 0, "a_elaborated_second": 1})

    def test_package_dataset_rejects_missing_provenance_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            thms = [
                {
                    "module": "PhysProof.Foundations.BennettReversibility",
                    "name": "PhysProof.Foundations.BennettReversibility.runPermList_append",
                    "decl_index": 0,
                    "type_graph": _make_simple_const_graph("Nat"),
                    "used_theorems_raw": ["List.foldl_append"],
                }
            ]
            with self.assertRaises(te.ProvenanceError):
                te.package_dataset(thms, [], out_dir=Path(td) / "no_prov")

            meta_no_prov = te.package_dataset(
                thms,
                [],
                out_dir=Path(td) / "smoke_ok",
                allow_unverified_smoke=True,
                min_theorems_for_freq_filter=100,
            )
            with self.assertRaises(te.ProvenanceError):
                te.validate_dataset_metadata(meta_no_prov, allow_unverified_smoke=False)

    def test_package_dataset_positive_and_negative_controls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "packaged"
            thms = [
                {
                    "module": "PhysProof.Foundations.BennettReversibility",
                    "name": "PhysProof.Foundations.BennettReversibility.runPermList_append",
                    "decl_index": 3,
                    "decl_kind": "thm",
                    "statement": "∀ {α : Type}, runPermList (L₁ ++ L₂) s = runPermList L₂ (runPermList L₁ s)",
                    "module_imports": ["Mathlib.Data.List.FinRange"],
                    "type_graph": _make_sample_expr_graph(),
                    "used_theorems_raw": ["List.foldl_append", "Eq.refl"],
                    "looked_through_autogen": ["PhysProof.Foo._proof_1"],
                }
            ]
            defs = [
                {
                    "module": "PhysProof.Foundations.BennettReversibility",
                    "name": "PhysProof.Foundations.BennettReversibility.runPermList",
                    "decl_index": 1,
                    "kind": "def",
                    "statement": "List (Equiv.Perm α) → α → α",
                    "constants": ["Equiv.Perm", "List"],
                    "rhs_constants": ["List.foldl"],
                    "module_imports": ["Mathlib.Data.List.FinRange"],
                }
            ]
            haves = [
                {
                    "module": "PhysProof.Foundations.BennettReversibility",
                    "parent_theorem": "PhysProof.Foundations.BennettReversibility.runPermList_append",
                    "step_index": 0,
                    "have_kind": "letE",
                    "local_ctx_binders_count": 2,
                    "local_hyps_exprs": [],
                    "have_goal_type_expr": _make_simple_const_graph("Eq"),
                    "used_theorems_in_have_proof": ["List.foldl_append", "propext"],
                }
            ]
            meta = te.package_dataset(
                thms,
                haves,
                raw_def_records=defs,
                out_dir=out_dir,
                snapshot_commit=te.SNAPSHOT_COMMIT,
                provenance=self._make_valid_provenance(),
                min_theorems_for_freq_filter=100,
                max_chunk_bytes=4096,
            )
            te.validate_dataset_metadata(meta)
            self.assertEqual(meta["total_theorems"], 1)
            self.assertEqual(meta["total_defs"], 1)
            self.assertEqual(meta["total_have_steps"], 1)
            self.assertEqual(meta["physproof_snapshot_commit"], te.SNAPSHOT_COMMIT)
            self.assertTrue((out_dir / "defs.jsonl").is_file())
            self.assertTrue((out_dir / "ubiquitous_filter.json").is_file())

            emitted = json.loads((out_dir / "theorems.jsonl").read_text(encoding="utf-8").strip())
            self.assertEqual(emitted["decl_index"], 3)
            self.assertEqual(emitted["constants"], ["Nat", "Prod"])
            self.assertEqual(emitted["module_imports"], ["Mathlib.Data.List.FinRange"])
            self.assertIn("runPermList", emitted["statement"])

            emitted_def = json.loads((out_dir / "defs.jsonl").read_text(encoding="utf-8").strip())
            self.assertEqual(emitted_def["decl_index"], 1)

            for kind in ("theorems", "defs", "have_steps"):
                rebuilt = Path(td) / f"rebuilt_{kind}.jsonl"
                res = te.verify_and_reassemble_chunks(out_dir / "chunks" / kind, rebuilt)
                self.assertEqual(res["reassembled_sha256"], meta[f"{kind}_jsonl_sha256"])

            # Negative control: reject post-snapshot record
            bad_thms = [dict(thms[0], source_commit="f" * 40)]
            with self.assertRaises(te.SnapshotLeakageError):
                te.package_dataset(
                    bad_thms, [], out_dir=Path(td) / "bad_snap", provenance=self._make_valid_provenance()
                )

            # Negative control: reject PhysProof.Validation.*
            bad_val = [dict(thms[0], module="PhysProof.Validation.RootGates")]
            with self.assertRaises(te.ExcludedModuleError):
                te.package_dataset(
                    bad_val, [], out_dir=Path(td) / "bad_val", provenance=self._make_valid_provenance()
                )

            # Negative control: reject sorryAx
            bad_sorry = [dict(thms[0], used_theorems_raw=["sorryAx"])]
            with self.assertRaises(te.SorryAxLeakageError):
                te.package_dataset(
                    bad_sorry, [], out_dir=Path(td) / "bad_sorry", provenance=self._make_valid_provenance()
                )

            # Negative control: reject metadata with nonzero kernel_authority or PII
            bad_meta_auth = dict(meta, kernel_authority=1)
            with self.assertRaises(te.TeachExtractError):
                te.validate_dataset_metadata(bad_meta_auth)

            bad_meta_pii = dict(meta, failed_modules=["/home/alice/secret.lean"])
            with self.assertRaises(ValueError):
                te.validate_dataset_metadata(bad_meta_pii)


if __name__ == "__main__":
    unittest.main()
