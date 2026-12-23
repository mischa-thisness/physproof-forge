import json
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS_DIR))
import build_dossier_prepackets as bdp
import merge_dossier_delta as mdd


class TestDossierPrepackets(unittest.TestCase):
    def test_tier_k_classification_and_paths(self) -> None:
        pilots = {"PhysProof.Validation.RawData.BellBridge", "PhysProof.Physics.Quantum.BellTheorem"}
        self.assertTrue(bdp.is_tier_k_module("PhysProof.All", pilots))
        self.assertTrue(bdp.is_tier_k_module("PhysProof.Util.SorryCarriers", pilots))
        self.assertTrue(bdp.is_tier_k_module("PhysProof.Validation.BellTest", pilots))
        self.assertTrue(bdp.is_tier_k_module("EllipticPdes.H1Graph", pilots))
        self.assertFalse(bdp.is_tier_k_module("PhysProof.Validation.RawData.BellBridge", pilots))
        self.assertFalse(bdp.is_tier_k_module("PhysProof.Validation.RawData.NistBell2015Cert", pilots))
        self.assertFalse(bdp.is_tier_k_module("PhysProof.Physics.Quantum.BellTheorem", pilots))

        p1 = bdp.canonical_dossier_relpath("PhysProof.ThirdParty.DeepMind.Chaitin.Basic", {})
        p2 = bdp.canonical_dossier_relpath("PhysProof.ThirdParty.DeepMind.AQFTDHR.Basic", {})
        self.assertNotEqual(p1, p2)
        self.assertEqual(p1, "dossiers/ThirdParty/DeepMind/Chaitin/Basic.json")

    def test_trim_words_and_tier_k_synthesis(self) -> None:
        short = mdd._trim_words("Short sentence.", 20, min_words=12)
        self.assertGreaterEqual(len(short.split()), 12)
        long_txt = " ".join(f"word{i}" for i in range(40))
        trimmed = mdd._trim_words(long_txt, 15)
        self.assertLessEqual(len(trimmed.split()), 15)
        self.assertTrue(trimmed.endswith("."))

        skel = {
            "module": "PhysProof.Util.SorryCarriers",
            "decl_count": 11,
            "fingerprints": {
                "decl_sig_sha256": "a" * 64,
                "axiom_closure_sha256": "b" * 64,
                "empirical_links_sha256": "c" * 64,
            },
            "provenance": {"dossier_version": "research_v3", "code_license": "CC0-1.0", "upstream_code": None},
            "epistemic_audit": {
                "headline_scope_grade": "none",
                "permanent_sorry_protected": False,
                "permanent_e3_ceiling": False,
                "adversarial_guards": [],
            },
            "locked_empirical_tier": "E0",
            "e3_kernel_witnesses": [],
            "corpus_validation_links": [],
            "bridge": {"tier": "B0", "status": "none", "target_layer": "none", "target_symbol": None, "rationale": None, "lean_sketch": None},
            "default_unification_pci": {
                "physics_weight": 0.42,
                "computation_weight": 0.30,
                "information_weight": 0.28,
                "unification_role": "plumbing_or_gate",
                "primary_pillar": "empirical-epistemic",
                "cross_pillar_bridges": [],
            },
            "explorer_hooks": {"wasm_proof_keys": [], "lab_cockpit": None, "soc_block": None, "os_rom": None, "featured_decls": []},
            "default_bib_key": "PhysProof2026",
        }
        ast_info = {"header": "Sorry and Co-occurrence Carrier Gates — Enforces compile-time sorry confinement.", "tactics": ["exact", "simp"]}
        tk = bdp.synthesize_tier_k_dossier(skel, ast_info)
        self.assertEqual(tk["coverage_tier"], "kernel_only")
        self.assertEqual(tk["provenance"]["dossier_version"], "research_v3")
        self.assertIsNone(tk["metrology_si"])

    def test_corpus_swarm_helium_gate_and_m0_vacuity_split(self) -> None:
        from guards.model_policy import ModelPolicyViolationError

        # Full corpus (>= 50 modules) allows Gemini Helium (High/XHigh) and Gemini Neon
        spec_h = bdp.validate_corpus_swarm_model("Gemini Helium (High)", 1787)
        self.assertEqual(spec_h.canonical_id, "Gemini Helium (High)")
        self.assertTrue(spec_h.is_corpus_swarm_exception)

        spec_n = bdp.validate_corpus_swarm_model("Gemini Neon (XHigh)", 1787)
        self.assertEqual(spec_n.canonical_id, "Gemini Neon (XHigh)")

        # Too few modules (< 50) blocks Helium; Flash/Argon/Carbon always blocked even on 1,787 modules
        with self.assertRaises(ModelPolicyViolationError):
            bdp.validate_corpus_swarm_model("Gemini Helium (High)", 49)
        for bad in ("flash", "flash_lite", "Gemini 4 Argon", "Gemini Carbon (High)", "inherit"):
            with self.assertRaises(ModelPolicyViolationError):
                bdp.validate_corpus_swarm_model(bad, 1787)

        # M0 stratified 50/50 calibration vs blind held-out split
        mods = [f"PhysProof.PillarA.Mod{i:02d}" for i in range(10)] + [
            f"PhysProof.PillarB.Mod{i:02d}" for i in range(10)
        ]
        pillars = {m: ("P1" if "PillarA" in m else "P2") for m in mods}
        split = bdp.build_m0_vacuity_split(mods, pillars)
        self.assertEqual(len(split.evolve_ids), 10)
        self.assertEqual(len(split.held_out_ids), 10)
        self.assertTrue(set(split.evolve_ids).isdisjoint(split.held_out_ids))
        self.assertEqual(split.stratum_counts["P1"], {"evolve": 5, "held_out": 5, "total": 10})
        self.assertEqual(split.stratum_counts["P2"], {"evolve": 5, "held_out": 5, "total": 10})

    def test_canonical_9_pillars_eliminates_foundations_algebra_fallback(self) -> None:
        expected_pillars = (
            "operator-spectral",
            "quantum-info",
            "qft-gauge-geometry",
            "many-body-condensed",
            "classical-pde",
            "gravity-holography",
            "compute-info-silicon",
            "number-theory-zeta",
            "empirical-epistemic",
        )
        self.assertEqual(bdp.CANONICAL_PILLARS, expected_pillars)
        canonical_set = set(expected_pillars)
        self.assertNotIn("foundations-algebra", canonical_set)

        # Specific CNL-20261223-CA91 compute-info-silicon routing
        self.assertEqual(
            bdp.infer_canonical_pillar("PhysProof.Targets.SpectralGapTilingBridge"),
            "compute-info-silicon",
        )
        self.assertEqual(
            bdp.infer_canonical_pillar("PhysProof.Foundations.BennettReversibility"),
            "compute-info-silicon",
        )

        # Representative checks across all 9 pillars + unknown modules
        samples = {
            "PhysProof.Mathlib.HilbertTensorProduct": "operator-spectral",
            "PhysProof.QuantumInfo.LiebRobinson": "quantum-info",
            "PhysProof.Physics.GUT.SO10": "qft-gauge-geometry",
            "PhysProof.Physics.CondensedMatter.Ising": "many-body-condensed",
            "PhysProof.Physics.Classical.Hamiltonian": "classical-pde",
            "PhysProof.Physics.Gravity.Kerr": "gravity-holography",
            "PhysProof.Foundations.InformationTheory.VariationalMDLCode": "compute-info-silicon",
            "PhysProof.Targets.RiemannHypothesis": "number-theory-zeta",
            "PhysProof.Validation.RootGates": "empirical-epistemic",
            "PhysProof.Unclassified.CustomMod": "operator-spectral",
        }
        for mod, want in samples.items():
            got = bdp.infer_canonical_pillar(mod)
            self.assertEqual(got, want, mod)
            self.assertIn(got, canonical_set)
            self.assertNotEqual(got, "foundations-algebra")

        # Partitioner must never emit ghost pillar even when pillar_by_mod is empty or carries legacy ghost values
        mods = [
            "PhysProof.Targets.SpectralGapTilingBridge",
            "PhysProof.Foundations.BennettReversibility",
            "PhysProof.QuantumInfo.Prob",
            "PhysProof.Unknown.Leaf",
        ]
        imps = {m: [] for m in mods}
        for bad_map in ({}, {m: "foundations-algebra" for m in mods}):
            cones, _ = bdp.partition_order_convex_quotient_dag(
                mods,
                set(),
                imps,
                bad_map,
                target_authored_cones=2,
                target_tier_k_cones=0,
            )
            self.assertTrue(cones)
            for cone in cones:
                self.assertIn(cone["primary_pillar"], canonical_set)
                self.assertNotEqual(cone["primary_pillar"], "foundations-algebra")

        # Static source check: zero ghost pillar literals remain in tools/build_dossier_prepackets.py
        bdp_src = (TOOLS_DIR / "build_dossier_prepackets.py").read_text(encoding="utf-8")
        self.assertNotIn("foundations-algebra", bdp_src)


if __name__ == "__main__":
    unittest.main()
