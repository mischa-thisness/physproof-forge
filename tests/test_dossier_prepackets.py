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


if __name__ == "__main__":
    unittest.main()
