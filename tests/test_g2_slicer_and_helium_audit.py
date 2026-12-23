import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))

import build_dossier_prepackets as bdp
import helium_static_audit as hsa
from guards.blind_review import (
    REQUIRED_STATIC_AUDIT_MODES,
    REQUIRED_WAVE2_AUDIT_MODES,
    validate_static_audit_gate,
)


class TestOrderConvexSlicer(unittest.TestCase):
    def test_diamond_forbids_length_ge_2_merge_and_stays_acyclic(self) -> None:
        # Diamond: A -> B -> D, A -> C -> D (so D imports B,C; B,C import A)
        mods = ["Pkg.A", "Pkg.B", "Pkg.C", "Pkg.D"]
        imps = {
            "Pkg.A": [],
            "Pkg.B": ["Pkg.A"],
            "Pkg.C": ["Pkg.A"],
            "Pkg.D": ["Pkg.B", "Pkg.C"],
        }
        # Force all 4 into band B0? No, test order-convexity directly with verify_quotient_dag_acyclic
        cyclic_cones = [
            {"cone_id": "c_ad", "modules": ["Pkg.A", "Pkg.D"]},
            {"cone_id": "c_b", "modules": ["Pkg.B"]},
            {"cone_id": "c_c", "modules": ["Pkg.C"]},
        ]
        acyclic, _, cyc = bdp.verify_quotient_dag_acyclic(cyclic_cones, imps)
        self.assertFalse(acyclic)
        self.assertTrue(len(cyc) >= 2)

        # Partitioner must ALWAYS yield 0 cycles
        cones, stats = bdp.partition_order_convex_quotient_dag(
            mods,
            set(),
            imps,
            {m: bdp.infer_canonical_pillar(m) for m in mods},
            target_authored_cones=2,
            target_tier_k_cones=0,
        )
        self.assertEqual(stats["cross_cone_cycles"], 0)
        acyclic2, _, _ = bdp.verify_quotient_dag_acyclic(cones, imps)
        self.assertTrue(acyclic2)

    def test_numeric_elision_and_non_degeneracy_check(self) -> None:
        # Full-rank 4x4 matrix
        good = "[[1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 3, 0], [0, 0, 0, 4]]"
        chk_good = bdp.check_numeric_non_degeneracy(good)
        self.assertTrue(chk_good["non_degenerate"])
        self.assertEqual(chk_good["matrix_rank"], 4)

        # Degenerate all-zero matrix
        zero = "[[0, 0, 0], [0, 0, 0], [0, 0, 0]]"
        chk_zero = bdp.check_numeric_non_degeneracy(zero)
        self.assertFalse(chk_zero["non_degenerate"])
        self.assertEqual(chk_zero["matrix_rank"], 0)

        # Degenerate rank-1 matrix
        r1 = "[[1, 2, 3], [2, 4, 6], [3, 6, 9]]"
        chk_r1 = bdp.check_numeric_non_degeneracy(r1)
        self.assertFalse(chk_r1["non_degenerate"])
        self.assertEqual(chk_r1["matrix_rank"], 1)

        # Elision triggers cleanly above 32 KB
        big_rows = ", ".join(f"[{i+1}, {(i*3)%7+1}, {(i*5)%11+1}, {(i*7)%13+1}]" for i in range(2500))
        big_src = f"def bigMatrix : List (List Int) := [{big_rows}]\ntheorem ok : True := trivial\n"
        elided, rec = bdp.elide_large_numeric_payloads(big_src)
        self.assertLess(len(elided), len(big_src) // 4)
        self.assertEqual(len(rec), 1)
        self.assertTrue(rec[0]["non_degeneracy"]["non_degenerate"])

    def test_transitive_2plus_hop_def_slicing_and_proof_stripping(self) -> None:
        srcs = {
            "P.Base": "structure CoreSpec where\n  scaleVal : Nat\n  hpos : 0 < scaleVal\n\ntheorem base_lem : True := by\n  trivial\n",
            "P.Mid": "import P.Base\ndef wrappedSpec (s : CoreSpec) : Nat := s.scaleVal + 1\n",
            "P.Top": "import P.Mid\ntheorem top_thm (s : CoreSpec) : 0 < wrappedSpec s := by\n  exact Nat.succ_pos _\n",
        }
        imps = {"P.Base": [], "P.Mid": ["P.Base"], "P.Top": ["P.Mid"]}
        decls = {m: bdp.parse_declarations(s) for m, s in srcs.items()}
        sliced = bdp.slice_transitive_defs(["P.Top"], imps, decls)
        self.assertEqual(sliced["truncated_defs"], 0)
        names = {d["name"] for d in sliced["transitive_data_defs"]}
        self.assertIn("wrappedSpec", names)
        self.assertIn("CoreSpec", names)
        self.assertNotIn("base_lem", names)
        self.assertGreaterEqual(sliced["hop_2plus_def_count"], 1)

    def test_import_re_captures_lean437_meta_and_private_imports(self) -> None:
        sample = (
            "module\n"
            "import Foo.Bar\n"
            "public import Foo.Pub\n"
            "meta import Foo.Meta\n"
            "public meta import Foo.PubMeta\n"
            "private import Foo.Priv\n"
            "import all Foo.All\n"
            "public meta import all Foo.PubMetaAll\n"
        )
        found = bdp.IMPORT_RE.findall(sample)
        self.assertEqual(
            found,
            ["Foo.Bar", "Foo.Pub", "Foo.Meta", "Foo.PubMeta", "Foo.Priv", "Foo.All", "Foo.PubMetaAll"],
        )
        from guards import rsi_guard
        self.assertEqual(
            rsi_guard.IMPORT_RE.findall(sample),
            ["Foo.Bar", "Foo.Pub", "Foo.Meta", "Foo.PubMeta", "Foo.Priv", "Foo.All", "Foo.PubMetaAll"],
        )


class TestStaticBlindAuditGate(unittest.TestCase):
    def test_wave2_modes_remain_frozen(self) -> None:
        self.assertEqual(
            REQUIRED_WAVE2_AUDIT_MODES,
            ("look_elsewhere_and_prior", "physics_approximation", "contract_vacuity"),
        )
        self.assertEqual(
            REQUIRED_STATIC_AUDIT_MODES,
            ("vacuity_hunter", "warrant_fidelity_auditor", "axiom_and_def_surface_auditor"),
        )

    def _valid_gate(self) -> dict:
        return {
            "claimant_id": "author-1",
            "require_reproducer_seat": True,
            "blind_audits": [
                {
                    "failure_mode": "vacuity_hunter",
                    "reviewer_id": "rev-1",
                    "narrative_stripped": True,
                    "blind_to_peer_reviewers": True,
                    "include_proof_body": True,
                },
                {
                    "failure_mode": "warrant_fidelity_auditor",
                    "reviewer_id": "rev-2",
                    "narrative_stripped": True,
                    "blind_to_peer_reviewers": True,
                    "include_proof_body": False,
                },
                {
                    "failure_mode": "axiom_and_def_surface_auditor",
                    "reviewer_id": "rev-3",
                    "narrative_stripped": True,
                    "blind_to_peer_reviewers": True,
                    "include_proof_body": True,
                },
            ],
            "reproducer_seat": {
                "reproducer_id": "repro-4",
                "narrative_stripped": True,
            },
        }

    def test_valid_static_blind_gate_passes(self) -> None:
        ok, errs = validate_static_audit_gate(self._valid_gate())
        self.assertTrue(ok, errs)

    def test_rejects_warrant_with_proof_body_and_collusion(self) -> None:
        g1 = self._valid_gate()
        g1["blind_audits"][1]["include_proof_body"] = True
        ok, errs = validate_static_audit_gate(g1)
        self.assertFalse(ok)
        self.assertTrue(any("include_proof_body=False" in e for e in errs))

        g2 = self._valid_gate()
        g2["reproducer_seat"]["reproducer_id"] = "rev-1"
        ok, errs = validate_static_audit_gate(g2)
        self.assertFalse(ok)
        self.assertTrue(any("overlaps" in e for e in errs))

        g3 = self._valid_gate()
        g3["blind_audits"][0]["reviewer_id"] = "author-1"
        ok, errs = validate_static_audit_gate(g3)
        self.assertFalse(ok)
        self.assertTrue(any("claimant_id" in e for e in errs))

    def test_atomic_checkpoint_and_triage_digest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sub" / "ckpt.json"
            hsa.atomic_write_json(p, {"ok": True, "val": 42})
            self.assertEqual(json.loads(p.read_text())["val"], 42)
            self.assertEqual(list(p.parent.glob("*.tmp")), [])

        items = [{"item_id": "T0-01", "module": "PhysProof.Foo"}]
        results = {
            "T0-01": {
                "vacuity_hunter": {"result": {"defect_detected": True, "severity": "tier0_critical", "defect_class": "scalar_fiat", "first_unjustified_step": "0 < wMin"}},
                "warrant_fidelity_auditor": {"result": {"defect_detected": True, "severity": "tier0_critical", "defect_class": "scalar_fiat", "first_unjustified_step": "0 < wMin"}},
                "axiom_and_def_surface_auditor": {"result": {"defect_detected": False, "severity": "none", "defect_class": "clean", "first_unjustified_step": "none"}},
            }
        }
        digest = hsa.format_triage_digest(items, results)
        self.assertIn("T0-01", digest)
        self.assertIn("2/3 scalar_fiat", digest)

    def test_prompts_zero_benchmark_identifier_contamination(self) -> None:
        all_prompt_text = "\n".join(cfg["instructions"] for cfg in hsa.MODE_INSTRUCTIONS.values())
        forbidden_tokens = [
            "wMin", "hwMin", "huniform", "HasDynkinType", "compact_simple_classification",
            "einsteinCausality", "Witten-CLPW", "Quantum Darwinism", "hplateau",
            "_hbij", "_hord", "_hdim", "borchers_wightman_hk", "wightman_forward_tube_analyticity_axiom",
            "transferMatrix_spectral_square_root_exists", "OSHamiltonian_axiom", "typeCheck_sound",
            "hbarSI", "1054571817", "299792458", "662607015", "1602176634", "1380649",
            "trivialLocCovQFTTheory", "placeholder", "mathlib_debt", "synTaut", "Fintype",
        ]
        import re
        leaked = [
            tok for tok in forbidden_tokens
            if (re.search(rf"\b{re.escape(tok)}\b", all_prompt_text, re.I) if tok == "placeholder" else tok.lower() in all_prompt_text.lower())
        ]
        self.assertEqual(leaked, [], f"Prompt contamination detected: {leaked}")

        # Also assert zero exact module-leaf or distinctive decl-name leakage from M0 & holdout JSONs
        import re
        generic_english_leaves = {"Soundness"}
        for bp in (
            REPO_ROOT / "benchmarks" / "vacuity_m0_36.json",
            REPO_ROOT / "benchmarks" / "vacuity_m0_holdout_12.json",
        ):
            if not bp.is_file():
                continue
            doc = json.loads(bp.read_text(encoding="utf-8"))
            for it in doc.get("items") or []:
                leaf = it["module"].rsplit(".", 1)[-1]
                if len(leaf) >= 6 and leaf not in generic_english_leaves:
                    self.assertNotIn(leaf.lower(), all_prompt_text.lower(), f"Leaked module leaf {leaf!r}")
                for m in re.finditer(r"^\s*(?:theorem|lemma|def|structure|axiom|opaque)\s+([A-Za-z_][A-Za-z0-9_']{8,})", it.get("code_with_proofs") or "", re.M):
                    dn = m.group(1)
                    self.assertNotIn(dn.lower(), all_prompt_text.lower(), f"Leaked decl {dn!r} from {it['item_id']}")



    def test_stream_json_envelope_and_g5_selection_and_digest(self) -> None:
        ndjson = (
            '{"event":"init","conversation_id":"c1"}\n'
            '{"event":"result","result":{"status":"SUCCESS","conversation_id":"c1","structured_output":{"defect_detected":false,"severity":"none","defect_class":"clean","target_decl":"none","first_unjustified_step":"none","evidence":"ok"}}}\n'
        )
        env = hsa._parse_agy_envelope(ndjson)
        self.assertEqual(env["status"], "SUCCESS")
        self.assertEqual(env["structured_output"]["defect_class"], "clean")

        items = [
            {"item_id": f"cone_{i:03d}", "module": f"PhysProof.M{i}", "modules": [f"PhysProof.M{i}"], "band": "B1", "primary_pillar": "qft", "risk_priority": i}
            for i in range(1, 21)
        ]
        p1_res = {
            "cone_003": {"pass1_solo": {"result": {"defect_detected": True, "severity": "tier0_critical"}}},
            "cone_007": {"pass1_solo": {"result": {"defect_detected": True, "severity": "tier1_semantic"}}},
        }
        p2, spot = hsa.select_pass2_and_spotcheck_cones(items, p1_res, pass2_count=10, spotcheck_fraction=0.10, sha="deadbeef")
        self.assertEqual(len(p2), 10)
        self.assertEqual(p2[0]["item_id"], "cone_003")
        self.assertEqual(p2[1]["item_id"], "cone_007")
        self.assertEqual(len(spot), 1)
        self.assertTrue({x["item_id"] for x in p2}.isdisjoint({x["item_id"] for x in spot}))

        sweep = {
            "sha": "deadbeef",
            "pass1_cones": 20,
            "pass2_cone_ids": [x["item_id"] for x in p2],
            "spotcheck_cone_ids": [x["item_id"] for x in spot],
            "reproducer_confirmed_ids": ["cone_003", "cone_007"],
            "spotcheck_p0_p1_escapes": [],
            "dissent_triggered": False,
            "escalated_cone_ids": [],
            "total_llm_runs": 55,
            "blind_gate_errors": {},
            "results_by_item": {
                "cone_003": {
                    "vacuity_hunter": {"result": {"defect_detected": True, "severity": "tier0_critical", "defect_class": "scalar_fiat", "target_decl": "PhysProof.M3.foo", "first_unjustified_step": "strict bound"}},
                    "warrant_fidelity_auditor": {"result": {"defect_detected": True, "severity": "tier0_critical", "defect_class": "scalar_fiat", "target_decl": "PhysProof.M3.foo", "first_unjustified_step": "strict bound"}},
                    "axiom_and_def_surface_auditor": {"result": {"defect_detected": False, "severity": "none", "defect_class": "clean", "target_decl": "", "first_unjustified_step": ""}},
                    "reproducer_seat": {"result": {"defect_detected": True, "severity": "tier0_critical", "defect_class": "scalar_fiat", "target_decl": "PhysProof.M3.foo", "first_unjustified_step": "confirmed strict bound"}},
                },
                "cone_007": {
                    "vacuity_hunter": {"result": {"defect_detected": True, "severity": "tier1_semantic", "defect_class": "scope_or_model_mismatch", "target_decl": "PhysProof.M7.bar", "first_unjustified_step": "fp"}},
                    "warrant_fidelity_auditor": {"result": {"defect_detected": True, "severity": "tier1_semantic", "defect_class": "scope_or_model_mismatch", "target_decl": "PhysProof.M7.bar", "first_unjustified_step": "fp"}},
                    "axiom_and_def_surface_auditor": {"result": {"defect_detected": False, "severity": "none", "defect_class": "clean", "target_decl": "", "first_unjustified_step": ""}},
                    "reproducer_seat": {"result": {"defect_detected": False, "severity": "none", "defect_class": "clean", "target_decl": "", "first_unjustified_step": ""}},
                },
            },
        }
        seed_doc = json.loads((REPO_ROOT / "benchmarks" / "g5_g8_triage_seed.json").read_text(encoding="utf-8"))
        digest = hsa.format_g5_triage_digest(sweep, items, seed_doc=seed_doc)
        self.assertIn("PhysProof.M3.foo", digest)
        self.assertIn("CONFIRMED (4th seat)", digest)
        self.assertNotIn("PhysProof.M7.bar", digest)
        self.assertIn("M0-C08", digest)
        self.assertIn("CLEAR", digest)


if __name__ == "__main__":
    unittest.main()
