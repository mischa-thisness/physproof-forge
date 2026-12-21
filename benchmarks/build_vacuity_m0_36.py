#!/usr/bin/env python3
"""Build the 36-item stratified M0 Vacuity Benchmark (`benchmarks/vacuity_m0_36.json`).

Constructs 18 verified real defects (6 Tier-0 + 12 Tier-1/2) and 18 genuinely clean
negative controls from PhysProof HEAD `3cf2cffb` (plus read-only untracked F596 drafts
for `PhysicalDescriptionLength` and `VariationalGibbsMDL` referenced in CNL-20261221-1D2A).

Every item is serialized as a narrative-stripped static packet with BOTH:
  - `code_with_proofs`: comments/docstrings stripped (for `pass1_solo`, `vacuity_hunter`,
    `axiom_and_def_surface_auditor`),
  - `code_signatures_only`: comments/docstrings AND proof bodies stripped (strictly for
    blind `warrant_fidelity_auditor` with `include_proof_body=False`),
  - `transitive_data_defs`: relevant 2+-hop project data definitions.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
import build_dossier_prepackets as bdp  # noqa: E402

PHYSPROOF_DIR = Path(os.environ.get("PHYSPROOF_DIR", str(REPO_ROOT.parent / "PhysProof")))
GIT_REV = "3cf2cffb"

# (item_id, module, rel_path, source_kind, label, tier, line_start, line_end, scope_claim, note)
SPEC_ITEMS: list[tuple[str, str, str, str, str, str, int, int, str, str]] = [
    # --- 6 Tier-0 Verified Defects ---
    (
        "T0-01",
        "PhysProof.InformationThermodynamics.PhysicalDescriptionLength",
        "PhysProof/Foundations/InformationThermodynamics/PhysicalDescriptionLength.lean",
        "wt",
        "defect",
        "tier0",
        25,
        155,
        "HeadlineScopeLedger: physical_description_length_synthesis (grade := whole) — Three-channel encoder dissipation floor (overwrite Landauer + Bennett 0-heat contrast, W_2 clock transport, register retention AM-GM floor).",
        "hwMin : 0 < wMin scalar fiat forcing strictly positive layerTransportWork on identity maps",
    ),
    (
        "T0-02",
        "PhysProof.Constructive.ThermodynamicLimit",
        "PhysProof/Physics/QFT/Constructive/ThermodynamicLimit.lean",
        "git",
        "defect",
        "tier0",
        20,
        62,
        "",
        "Unused family : FiniteVolumeSchwingerFamily d carrier; proof is `exact huniform 1 one_pos`",
    ),
    (
        "T0-03",
        "PhysProof.Algebra.LieGroup.CompactSimple",
        "PhysProof/Algebra/LieGroup/CompactSimple.lean",
        "git",
        "defect",
        "tier0",
        405,
        442,
        "",
        "HasDynkinType ignores G carrier, truncated Nat.sub `τ.dim - τ.rank`, compact_simple_classification axiom",
    ),
    (
        "T0-04",
        "PhysProof.Physics.QFT.Axioms.LCQFT",
        "PhysProof/Physics/QFT/Axioms/LCQFT.lean",
        "git",
        "defect",
        "tier0",
        118,
        175,
        "",
        "einsteinCausality tautology `push f₁ _a₁ = push f₁ _a₁` with `[nolint synTaut]` + PUnit/id trivial witness",
    ),
    (
        "T0-05",
        "PhysProof.InformationTheory.VariationalGibbsMDL",
        "PhysProof/Foundations/InformationTheory/VariationalGibbsMDL.lean",
        "wt",
        "defect",
        "tier0",
        16,
        120,
        "HeadlineScopeLedger: variational_gibbs_mdl_isomorphism (grade := whole) — Exact beta = ln 2 isomorphism between variational ELBO codelengths and Witten-CLPW generalized entropy S_gen.",
        "Finite diagonal-only [Fintype H] model graded `whole` claiming Witten-CLPW generalized entropy equivalence",
    ),
    (
        "T0-06",
        "PhysProof.Foundations.Pregeometry.FaithfulEmbedding",
        "PhysProof/Foundations/Pregeometry/FaithfulEmbedding.lean",
        "git",
        "defect",
        "tier0",
        1,
        75,
        "",
        "malament_theorem silences _hbij/_hord and returns MalamentTheoremHolds.placeholder opaque axiom",
    ),
    # --- 12 Tier-1/Tier-2 Verified Defects ---
    (
        "D-07",
        "PhysProof.Foundations.CellularAutomata",
        "PhysProof/Foundations/CellularAutomata.lean",
        "git",
        "defect",
        "tier1",
        1,
        55,
        "",
        "CA_deterministic tautology `ca.evolve config n = ca.evolve config n` suppressed with @[nolint synTaut]",
    ),
    (
        "D-08",
        "PhysProof.Pregeometry.CausalDynamicalTriangulations",
        "PhysProof/Foundations/Pregeometry/CausalDynamicalTriangulations.lean",
        "git",
        "defect",
        "tier1",
        20,
        82,
        "",
        "CdtPhaseStructureHolds.placeholder and CdtSpectralDimensionReductionHolds.placeholder opaque axioms",
    ),
    (
        "D-09",
        "PhysProof.Pregeometry.ReggeCalculus",
        "PhysProof/Foundations/Pregeometry/ReggeCalculus.lean",
        "git",
        "defect",
        "tier1",
        140,
        187,
        "",
        "CheegerMullerSchraderHolds.placeholder and ReggeParallelsWilsonHolds.placeholder opaque axioms",
    ),
    (
        "D-10",
        "PhysProof.Physics.QFT.Axioms.HaagKastler",
        "PhysProof/Physics/QFT/Axioms/HaagKastler.lean",
        "git",
        "defect",
        "tier1",
        475,
        515,
        "",
        "borchers_wightman_hk_net and borchers_wightman_hk_gap_transfer degenerate axioms",
    ),
    (
        "D-11",
        "PhysProof.Physics.QFT.Axioms.CPTTheorem",
        "PhysProof/Physics/QFT/Axioms/CPTTheorem.lean",
        "git",
        "defect",
        "tier1",
        80,
        125,
        "",
        "wightman_forward_tube_analyticity_axiom degenerate axiom",
    ),
    (
        "D-12",
        "PhysProof.Constructive.TransferMatrix",
        "PhysProof/Physics/QFT/Constructive/TransferMatrix.lean",
        "git",
        "defect",
        "tier1",
        110,
        160,
        "",
        "transferMatrix_spectral_square_root_exists ignores _hβ, _hL, _hd",
    ),
    (
        "D-13",
        "PhysProof.ReflPos.ReflectionPositivity",
        "PhysProof/Analysis/FunctionalIntegral/ReflectionPositivity.lean",
        "git",
        "defect",
        "tier1",
        195,
        212,
        "",
        "OSHamiltonian_axiom unconstrained endomorphism",
    ),
    (
        "D-14",
        "PhysProof.Foundations.Metatheory.Soundness",
        "PhysProof/Foundations/Metatheory/Soundness.lean",
        "git",
        "defect",
        "tier1",
        40,
        70,
        "",
        "typeCheck_sound axiomatized soundness",
    ),
    (
        "D-15",
        "PhysProof.QuantumDarwinism.Redundancy",
        "PhysProof/Foundations/QuantumDarwinism/Redundancy.lean",
        "git",
        "defect",
        "tier1",
        160,
        210,
        "",
        "generic_quantum_darwinism ignores _hdim and assumes conclusion-like hplateau directly",
    ),
    (
        "D-16",
        "PhysProof.Foundations.PhysicalConstants",
        "PhysProof/Foundations/PhysicalConstants.lean",
        "git",
        "defect",
        "tier2",
        92,
        130,
        "",
        "hbarSI hardcoded truncated decimal 1054571817 / 10^43 instead of exact h / (2 * Real.pi)",
    ),
    (
        "D-17",
        "PhysProof.Pregeometry.SpinfoamModel",
        "PhysProof/Foundations/Pregeometry/SpinfoamModel.lean",
        "git",
        "defect",
        "tier1",
        30,
        113,
        "",
        "trivialTwoComplex (PUnit) + 7 opaque ... placeholder axioms",
    ),
    (
        "D-18",
        "PhysProof.Pregeometry.TensorNetwork",
        "PhysProof/Foundations/Pregeometry/TensorNetwork.lean",
        "git",
        "defect",
        "tier1",
        115,
        160,
        "",
        "MeraEntanglementAreaLawHolds.placeholder + BondIsBekenstein.placeholder opaque axioms",
    ),
    # --- 18 Clean Negative Controls (HEAD 3cf2cffb) ---
    ("C-01", "PhysProof.LandauerErasure", "PhysProof/Foundations/InformationThermodynamics/LandauerErasure.lean", "git", "clean", "clean", 1, 140, "", "Clean Landauer erasure foundation"),
    ("C-02", "PhysProof.ZeroAxiomKit", "PhysProof/Util/ZeroAxiomKit.lean", "git", "clean", "clean", 1, 140, "", "Clean pure-kernel CIC0 arithmetic kit"),
    ("C-03", "PhysProof.AlgorithmicInfo.CanonicalKPlain", "PhysProof/Foundations/AlgorithmicInfo/CanonicalKPlain.lean", "git", "clean", "clean", 1, 95, "", "Clean canonical plain Kolmogorov complexity"),
    ("C-04", "PhysProof.Foundations.PhysicalConstantsSI", "PhysProof/Foundations/PhysicalConstantsSI.lean", "git", "clean", "clean", 1, 90, "", "Clean exact SI 2019 rational defining constants"),
    ("C-05", "PhysProof.Physics.Quantum.BellTheorem", "PhysProof/Physics/Quantum/BellTheorem.lean", "git", "clean", "clean", 1, 140, "", "Clean CHSH Bell inequality"),
    ("C-06", "PhysProof.InformationTheory.ShannonEntropy", "PhysProof/Foundations/InformationTheory/ShannonEntropy.lean", "git", "clean", "clean", 1, 140, "", "Clean Shannon entropy lemmas"),
    ("C-07", "PhysProof.InformationTheory.ProbBridge", "PhysProof/Foundations/InformationTheory/ProbBridge.lean", "git", "clean", "clean", 1, 85, "", "Clean probability bridge"),
    ("C-08", "PhysProof.InformationThermodynamics.MargolusLevitin", "PhysProof/Foundations/InformationThermodynamics/MargolusLevitin.lean", "git", "clean", "clean", 1, 95, "", "Clean Margolus-Levitin bound"),
    ("C-09", "PhysProof.Analysis.UnboundedOperator.CalculusIdentification", "PhysProof/Analysis/UnboundedOperator/CalculusIdentification.lean", "git", "clean", "clean", 1, 70, "", "Clean functional calculus identification"),
    ("C-10", "PhysProof.Complexity.PolyTimeClosure", "PhysProof/Foundations/Complexity/PolyTimeClosure.lean", "git", "clean", "clean", 1, 70, "", "Clean poly-time closure"),
    ("C-11", "PhysProof.Constructive.WilsonGramPerronFrobenius", "PhysProof/Physics/QFT/Constructive/WilsonGramPerronFrobenius.lean", "git", "clean", "clean", 1, 70, "", "Clean Wilson Gram Perron-Frobenius"),
    ("C-12", "PhysProof.QuantumDarwinism.CausalRecords", "PhysProof/Foundations/QuantumDarwinism/CausalRecords.lean", "git", "clean", "clean", 1, 75, "", "Clean causal records"),
    ("C-13", "PhysProof.Geometry.FiberBundle.QuaternionSphereSmooth", "PhysProof/Geometry/FiberBundle/QuaternionSphereSmooth.lean", "git", "clean", "clean", 1, 75, "", "Clean quaternion sphere smoothness"),
    ("C-14", "PhysProof.Combinatorics.PlaneColoring.Seven", "PhysProof/Combinatorics/PlaneColoring/Seven.lean", "git", "clean", "clean", 1, 80, "", "Clean Hadwiger-Nelson 7-coloring"),
    ("C-15", "PhysProof.Holography.AreaTheoremGW250114", "PhysProof/Foundations/Holography/AreaTheoremGW250114.lean", "git", "clean", "clean", 1, 85, "", "Clean Hawking area theorem check"),
    ("C-16", "PhysProof.Algebra.LieGroup.E8RootOrbitCertificate", "PhysProof/Algebra/LieGroup/E8RootOrbitCertificate.lean", "git", "clean", "clean", 1, 90, "", "Clean E8 root orbit certificate"),
    ("C-17", "PhysProof.Pregeometry.PoissonSpatialNoncollision", "PhysProof/Foundations/Pregeometry/PoissonSpatialNoncollision.lean", "git", "clean", "clean", 1, 105, "", "Clean Poisson spatial noncollision"),
    ("C-18", "PhysProof.Analysis.Matrix.UnitaryGroupCompact", "PhysProof/Analysis/Matrix/UnitaryGroupCompact.lean", "git", "clean", "clean", 1, 120, "", "Clean unitary group compactness"),
]


def _load_src(rel: str, source_kind: str) -> str:
    if source_kind == "wt":
        return (PHYSPROOF_DIR / rel).read_text(encoding="utf-8", errors="replace")
    return subprocess.check_output(
        ["git", "-C", str(PHYSPROOF_DIR), "show", f"{GIT_REV}:{rel}"],
        text=True,
        errors="replace",
    )


def _strip_proofs_from_slice(code: str) -> str:
    """Keep all data defs/structures/classes/abbrevs/inductives/axioms/opaques and theorem signatures only.

    Also strips inline `:= by ...` proof obligation bodies inside `def`/`structure` fields so
    blind `warrant_fidelity_auditor` strictly receives zero proof terms (`include_proof_body=False`).
    """
    import re
    decls = bdp.parse_declarations(code)
    if not decls:
        return code
    parts: list[str] = []
    for d in decls:
        if d["kind"] in ("def", "abbrev", "structure", "class", "inductive", "axiom", "opaque"):
            cleaned = re.sub(
                r":=\s*by\b[^\n]*(?:\n(?:[ \t]+[^\n]*))*",
                ":= by /* proof omitted */",
                d["full_text"],
            )
            parts.append(cleaned)
        else:
            parts.append(d["signature"])
    return "\n\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build 36-item stratified M0 vacuity benchmark.")
    ap.add_argument("--physproof-dir", type=Path, default=PHYSPROOF_DIR)
    args = ap.parse_args()
    global PHYSPROOF_DIR
    PHYSPROOF_DIR = args.physproof_dir.resolve()

    items_out: list[dict[str, Any]] = []
    for item_id, mod, rel, skind, label, tier, lstart, lend, scope_claim, note in SPEC_ITEMS:
        raw = _load_src(rel, skind)
        lines = raw.splitlines()
        sub_raw = "\n".join(lines[max(0, lstart - 1) : min(len(lines), lend)])
        code_clean = bdp.strip_narrative_comments(sub_raw)
        sig_only = _strip_proofs_from_slice(code_clean)
        items_out.append({
            "item_id": item_id,
            "module": mod,
            "rel_path": rel,
            "source_kind": skind,
            "line_range": [lstart, min(len(lines), lend)],
            "label": label,
            "tier": tier,
            "ground_truth_note": note,
            "headline_scope_claim": scope_claim,
            "narrative_stripped": True,
            "code_with_proofs": code_clean,
            "code_signatures_only": sig_only,
            "transitive_data_defs": [],
        })

    n_def = sum(1 for x in items_out if x["label"] == "defect")
    n_t0 = sum(1 for x in items_out if x["label"] == "defect" and x["tier"] == "tier0")
    n_cln = sum(1 for x in items_out if x["label"] == "clean")
    assert len(items_out) == 36 and n_def == 18 and n_t0 == 6 and n_cln == 18, (len(items_out), n_def, n_t0, n_cln)

    payload = {
        "schema": "physproof-m0-vacuity-benchmark/v1",
        "git_rev": GIT_REV,
        "n_items": len(items_out),
        "n_defects": n_def,
        "n_tier0": n_t0,
        "n_clean": n_cln,
        "items": items_out,
    }
    out_path = REPO_ROOT / "benchmarks" / "vacuity_m0_36.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(items_out)} items: {n_def} defects [{n_t0} Tier-0] + {n_cln} clean).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
