#!/usr/bin/env python3
"""Pure-stdlib unit tests for Round 8 TEACH-1 extractor & fail-closed guards."""
from __future__ import annotations

import json
from pathlib import Path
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
            {"id": 0, "kind": "forallE", "binder_info": "default"},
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


class TestUbiquitousFilter(unittest.TestCase):
    def test_core_primitives_and_five_percent_cutoff(self) -> None:
        # 20 theorems -> > 5% means doc_freq >= 2 (2/20 = 10% > 5%), while 1/20 = 5% is NOT strictly > 5%.
        records = []
        for i in range(20):
            used = ["Eq.symm", "congrArg", "propext", f"Unique.thm_{i}"]
            if i < 2:
                used.append("TooCommon.lemma")  # 2/20 = 10% > 5% -> dropped
            if i == 0:
                used.append("BoundaryFivePct.lemma")  # 1/20 = 5.0% -> kept (strictly > 5%)
            records.append(
                {
                    "module": "PhysProof.Demo",
                    "name": f"PhysProof.Demo.t{i}",
                    "type_graph": _make_simple_const_graph(),
                    "used_theorems_raw": used,
                }
            )

        spec = te.compute_ubiquitous_filter(records, doc_freq_threshold=0.05, min_theorems_for_freq_filter=1)
        self.assertTrue(spec.freq_filter_applied)
        self.assertEqual(spec.freq_dropped, ("TooCommon.lemma",))
        self.assertIn("Eq.symm", spec.dropped_all)
        self.assertIn("propext", spec.dropped_all)
        self.assertNotIn("BoundaryFivePct.lemma", spec.dropped_all)

        filtered0 = te.apply_ubiquitous_filter(records[0]["used_theorems_raw"], set(spec.dropped_all))
        self.assertEqual(filtered0, ["BoundaryFivePct.lemma", "Unique.thm_0"])


class TestExprGraphAndHaveSteps(unittest.TestCase):
    def test_expr_graph_validates_and_anonymizes_all_names_hidden(self) -> None:
        g = _make_sample_expr_graph()
        te.validate_expr_graph(g)
        anon = te.anonymize_expr_graph(g)
        te.validate_expr_graph(anon)
        self.assertTrue(anon["names_hidden"])
        # Node 1 and Node 10 both had "Nat" -> must receive the same anonymous token C0.
        self.assertEqual(anon["nodes"][1]["name"], "C0")
        self.assertEqual(anon["nodes"][10]["name"], "C0")
        # Node 7 ("Prod") and Node 8 proj type_name ("Prod") -> same token C1.
        self.assertEqual(anon["nodes"][7]["name"], "C1")
        self.assertEqual(anon["nodes"][8]["type_name"], "C1")
        # Original names must not appear anywhere in anonymized graph.
        dumped = json.dumps(anon)
        self.assertNotIn('"Nat"', dumped)
        self.assertNotIn('"Prod"', dumped)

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

        bad_step = dict(step)
        bad_step["used_theorems_in_have_proof"] = ["List.length_map", "Foo._proof_3"]
        with self.assertRaises(te.AutogenLeakageError):
            te.validate_have_step(bad_step)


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
                "#!/usr/bin/env bash\nexec systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -- \"$@\"\n",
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

            # Corrupt 1 byte in chunk 1 -> must fail on per-chunk SHA-256 and leave no partial output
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

    def test_package_dataset_positive_and_negative_controls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "packaged"
            thms = [
                {
                    "module": "PhysProof.Foundations.BennettReversibility",
                    "name": "PhysProof.Foundations.BennettReversibility.runPermList_append",
                    "decl_kind": "thm",
                    "type_graph": _make_sample_expr_graph(),
                    "used_theorems_raw": ["List.foldl_append", "Eq.refl"],
                    "looked_through_autogen": ["PhysProof.Foo._proof_1"],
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
                out_dir=out_dir,
                snapshot_commit=te.SNAPSHOT_COMMIT,
                min_theorems_for_freq_filter=100,
                max_chunk_bytes=4096,
            )
            te.validate_dataset_metadata(meta)
            self.assertEqual(meta["total_theorems"], 1)
            self.assertEqual(meta["total_have_steps"], 1)
            self.assertEqual(meta["physproof_snapshot_commit"], te.SNAPSHOT_COMMIT)

            # Verify reassembly of packaged theorem chunks
            rebuilt_thms = Path(td) / "rebuilt_theorems.jsonl"
            res = te.verify_and_reassemble_chunks(out_dir / "chunks" / "theorems", rebuilt_thms)
            self.assertEqual(res["reassembled_sha256"], meta["theorems_jsonl_sha256"])

            # Negative control: reject post-snapshot record
            bad_thms = [dict(thms[0], source_commit="f" * 40)]
            with self.assertRaises(te.SnapshotLeakageError):
                te.package_dataset(bad_thms, [], out_dir=Path(td) / "bad_snap")

            # Negative control: reject metadata with nonzero kernel_authority or PII
            bad_meta_auth = dict(meta, kernel_authority=1)
            with self.assertRaises(te.TeachExtractError):
                te.validate_dataset_metadata(bad_meta_auth)

            bad_meta_pii = dict(meta, failed_modules=["/home/alice/secret.lean"])
            with self.assertRaises(ValueError):
                te.validate_dataset_metadata(bad_meta_pii)


if __name__ == "__main__":
    unittest.main()
