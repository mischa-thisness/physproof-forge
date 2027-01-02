#!/usr/bin/env python3
"""Round 8 AREA-2: The 8 Area-Law Breakers + Mandatory Negative Controls Suite.

Zero-dependency stdlib top level (`pyproject.toml` `dependencies = []`);
`numpy`, `scipy`, and `mpmath` are imported lazily strictly inside numerical
functions so bare-stdlib CI, schema/receipt validators, exact combinatorics,
and hypothesis-mapping audits execute under pure Python >= 3.10 stdlib.

Epistemic contract (`KERNEL_AUTHORITY == 0`):
  Every number produced by this module is strictly `computed, not proved`
  (`epistemic_label == "computed_not_proved"`). Numerical lattice runs NEVER
  mint a Lean kernel theorem and NEVER serve as counterexamples to
  `PhysProof.Gravity.OneSurfaceFactor.entropy_has_factor` (which quantifies
  over continuous 3+1D Minkowski regions and all Lorentz boosts Gamma).
  Instead, each family maps which exact hypothesis of `entropy_has_factor`
  excludes that physical regime, calibrated against real lattice negative
  controls that MUST return `"no growth above area seen up to size L"`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from typing import Any, Callable, Mapping, Sequence

from campaigns import r8_area_instrument as r8
from guards.pple_receipt import assert_zero_pii

BREAKER_SCHEMA_VERSION = "physproof-r8-area-breakers/v1"
PLAN_COMMIT = "2e83d25f095e55ea5b42a48f3a5d450ba1ae9e11"
KERNEL_AUTHORITY = r8.KERNEL_AUTHORITY
EPISTEMIC_LABEL = r8.EPISTEMIC_LABEL

# Pre-registered Table 4 size grids (>= 5 points at L <= L_max / 2)
GRID_1D_FERMION_N1024 = (8, 12, 16, 20, 24, 32, 48, 64, 96, 128)
GRID_1D_RANDOM_N1024 = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
GRID_1D_QUENCH_EXCITED = (6, 8, 12, 16, 20, 24, 32, 40, 48, 64)
GRID_2D_FERMI_SURFACE = (4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80)
GRID_2D_BOX_16 = (3, 4, 5, 6, 7, 8, 10, 12, 14, 16)
GRID_2D_BOX_24 = (3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24)
GRID_2D_NC_24 = (4, 6, 8, 10, 12, 16, 20, 24)
GRID_2D_THERMAL_32 = (4, 6, 8, 10, 12, 16, 20, 24, 32)
GRID_3D_BOX_16 = (3, 4, 5, 6, 7, 8, 10, 12, 14, 16)
GRID_MOTZKIN_2048 = (16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048)

# Pre-registered deterministic seeds (Plan Section 7)
SEED_BASE_RANDOM_XX = 20270200
N_REALIZATIONS_RANDOM_XX = 100
SEED_BASE_EXCITED = 20270700
N_REALIZATIONS_EXCITED = 30

# Exact Lean hypothesis mapping for OneSurfaceFactor.entropy_has_factor
# NOTE: Every failing_hypotheses / preserved_hypotheses entry below is a pre-registered
# analytical / structural argument (written before runs), NOT a numerical output of the run.
LEAN_TARGET_THEOREM = "PhysProof.Gravity.OneSurfaceFactor.entropy_has_factor"
ASSUMPTION_MAPPING_STATUS = "analytical_structural_pre_run_argument_not_numerical_result"

# Explicit top-level receipt glossary explaining how to read frozen evaluator flags
RECEIPT_FIELD_GLOSSARY: dict[str, str] = {
    "breaks_area_rule": (
        "Raw boolean returned by the frozen evaluator `r8_area_instrument.evaluate_a2_area_break`. "
        "Read `breaks_area_rule: true` strictly as finite-size `'growth seen up to size L'` "
        "(computed, not proved) and `false` as `'no growth above area seen up to size L'`. "
        "Finite-size numerical runs NEVER prove asymptotic area-law violation (e.g., a gapped "
        "chain with tiny gap 1e-4 looks like growth on L=8..128 yet obeys the area law "
        "asymptotically); only a Lean kernel theorem proves asymptotic breaking."
    ),
    "verdict": (
        "Raw string returned by frozen `r8_area_instrument.evaluate_a2_area_break` kept verbatim "
        "for auditability; always prefer the paired `empirical_label` field (`growth seen up to "
        "size L` / `no growth above area seen up to size L`) in prose and tables."
    ),
    "hypothesis_mapping": (
        "Pre-registered analytical / structural argument mapping each lattice family to the "
        "hypotheses of `PhysProof.Gravity.OneSurfaceFactor.entropy_has_factor` that exclude it; "
        "NOT a numerical output of the runs."
    ),
}

# A1 Check 3 Run-2 vs Run-4 disclosure (from frozen plan 2e83d25 Sections 3.2-3.3)
A1_REFERENCE_DISCLOSURE: dict[str, Any] = {
    "plan_commit": PLAN_COMMIT,
    "a1_all_passed_final": True,
    "check3_2d_fermion_half_filling_disclosure": {
        "run2_2term_L_ge_24_rel_err": 0.03039,
        "run2_2term_L_ge_24_status": "FAILED_3pct_mark_omitting_corner_term",
        "run4_2term_L_ge_32_rel_err": 0.02603,
        "run4_2term_L_ge_32_status": "PASS_lt_3pct",
        "run4_3term_with_c0_over_L_rel_err": 0.01067,
        "run4_3term_status": "PASS_lt_3pct",
        "note": (
            "Both the Run-2 original-range 2-term half-filling error (3.039% at L>=24, "
            "which missed the 3% mark before extending to L<=72) and the final Run-4 "
            "L>=32 2-term error (2.603%, alongside 1.067% for the 3-term fit) are "
            "disclosed verbatim per plan Sections 3.2-3.3."
        ),
    },
}


def empirical_a2_label(a2_result: Mapping[str, Any]) -> str:
    """Honest finite-size empirical wording for A2 outcomes (never bare 'breaks').

    Because a gapped chain with tiny gap (e.g. 1e-4) obeys the area law asymptotically
    yet exhibits growth on finite sizes L = 8..128, finite-size numerics strictly
    report `"growth seen up to size L"` or `"no growth above area seen up to size L"`.
    Only a Lean kernel theorem proves asymptotic breaking.
    """
    max_l = float(a2_result["max_size"])
    lbl = str(int(max_l)) if abs(max_l - round(max_l)) < 1e-12 else f"{max_l:g}"
    if bool(a2_result.get("breaks_area_rule")):
        return f"growth seen up to size {lbl}"
    return f"no growth above area seen up to size {lbl}"


def _annotate_a2(a2_result: dict[str, Any]) -> dict[str, Any]:
    """Attach honest finite-size empirical_label alongside the frozen instrument output."""
    out = dict(a2_result)
    out["empirical_label"] = empirical_a2_label(a2_result)
    return out


def eval_a2(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Run frozen r8.evaluate_a2_area_break and attach honest finite-size empirical_label."""
    return _annotate_a2(r8.evaluate_a2_area_break(*args, **kwargs))

FAMILY_HYPOTHESIS_MAP: dict[str, dict[str, Any]] = {
    "family_1_fermi_surface": {
        "family_id": 1,
        "title": "2D & 3D Free Fermions with a Fermi Surface",
        "growth_law": "L^(d-1) ln L",
        "pre_registered_basis": "ln L",
        "lean_theorem": LEAN_TARGET_THEOREM,
        "failing_hypotheses": [
            "ShareFadesAcross",
            "∀ Γ, IsCellEntropyUpTo.cell_le",
        ],
        "preserved_hypotheses": [
            "IsBlockEntropy (incl. shift)",
            "SameInAllDirections (on cubic/square isotropic lattices)",
        ],
        "mechanism": (
            "Non-circular mechanism: each transverse momentum mode k_perp inside the "
            "(d-1)-dimensional Fermi sea acts as an independent 1D c=1 gapless CFT whose "
            "facing-slab mutual information grows as (1/3) ln(w/d) -> infinity as slab "
            "thickness w -> infinity at fixed separation d, violating ShareFadesAcross "
            "(uniform in u, v, u', v'). Additionally, a finite Fermi momentum k_F selects "
            "a preferred rest frame, so Lorentz boosts compress the Fermi sea and cause "
            "boosted cell entropy to diverge with Gamma."
        ),
        "three_d_embedding_note": (
            "3D tight-binding boxes directly inhabit 3D space (Fin 3 -> R) with a preferred "
            "lattice rest frame; 2D Fermi-surface lattices embed into 3D as decoupled stacked "
            "planes (which also break SameInAllDirections)."
        ),
        "references": [
            "quant-ph/0504151 (Gioev & Klich 2006, Eq. (1))",
            "PhysProof/Physics/Gravity/OneSurfaceFactor.lean",
        ],
    },
    "family_2_rainbow_chain": {
        "family_id": 2,
        "title": "1D & 2D Uneven-Coupling (Rainbow) Chains",
        "growth_law": "L^d (S / L^(d-1) ~ L)",
        "pre_registered_basis": "L",
        "lean_theorem": LEAN_TARGET_THEOREM,
        "failing_hypotheses": [
            "IsBlockEntropy.shift",
            "ShareFadesAcross",
            "∀ Γ, IsCellEntropyUpTo.cell_le",
            "SameInAllDirections (2D stripes / 3D parallel-chain stacks)",
        ],
        "preserved_hypotheses": [
            "IsBlockEntropy.{nonneg, strongSubadditive, triangle}",
        ],
        "mechanism": (
            "Exponentially decaying hopping t_j = h^|j - j_0| breaks spatial translation "
            "invariance (IsBlockEntropy.shift) and pairs mirror sites symmetrically across "
            "the center bond j_0 into concentric long-range singlets, keeping shared entropy "
            "O(L) at arbitrary separation (breaking ShareFadesAcross) and producing a volume-law "
            "half-chain entropy S(L) ~ c_h * L."
        ),
        "three_d_embedding_note": (
            "1D rainbow chains and 2D rainbow stripes embed into 3D (Fin 3 -> R) as parallel "
            "stacks/slabs along x_1, which additionally break SameInAllDirections."
        ),
        "references": [
            "arXiv:1003.1292 (Vitagliano, Riera, & Latorre 2010)",
            "arXiv:1407.3456 (Ramirez, Rodriguez-Laguna, & Sierra 2014)",
            "PhysProof/Physics/Gravity/BoxEntropy.lean",
            "PhysProof/Physics/Gravity/OneSurfaceFactor.lean",
        ],
    },
    "family_3_random_coupling": {
        "family_id": 3,
        "title": "1D Random-Coupling XX / Free Fermions (+ Disordered 1D Bosons Contrast)",
        "growth_law": "c_eff ln L (fermions); Anderson-localized area law (gapped bosons)",
        "pre_registered_basis": "ln L",
        "lean_theorem": LEAN_TARGET_THEOREM,
        "failing_hypotheses": [
            "IsBlockEntropy.shift (quenched realizations ONLY)",
            "∀ Γ, IsCellEntropyUpTo (disorder-averaged: infinite-randomness z=infinity breaks boost invariance)",
            "ShareFadesAcross (disorder-averaged: long-range random singlets across arbitrary distance)",
            "SameInAllDirections (3D parallel-chain stack embedding)",
        ],
        "preserved_hypotheses": [
            "IsBlockEntropy (incl. shift) for disorder-averaged entropy S_bar",
        ],
        "mechanism": (
            "Individual quenched disorder realizations explicitly break spatial translation "
            "invariance (IsBlockEntropy.shift). After disorder averaging, S_bar restores "
            "IsBlockEntropy (including shift), yet still breaks both ShareFadesAcross (via "
            "arbitrarily long-range random singlets) and ∀ Γ, IsCellEntropyUpTo (infinite-"
            "randomness dynamical exponent z = infinity breaks Lorentz boost invariance). "
            "By contrast, gapped disordered 1D harmonic bosons Anderson-localize and stay area-law."
        ),
        "three_d_embedding_note": (
            "Embedded into 3D (Fin 3 -> R) as decoupled parallel chains along x_1 (breaking "
            "SameInAllDirections unless isotropized)."
        ),
        "references": [
            "arXiv:cond-mat/0406737 (Refael & Moore 2004)",
            "PhysProof/Physics/Gravity/BoxEntropy.lean",
            "PhysProof/Physics/Gravity/CellEntropyLimitedFrames.lean",
            "PhysProof/Physics/Gravity/OneSurfaceFactor.lean",
        ],
    },
    "family_4_long_range": {
        "family_id": 4,
        "title": "1D & 2D Power-Law Long-Range Couplings r^(-alpha)",
        "growth_law": "ln L (exploratory gapped Kitaev alpha < 1 & gapless hopping); area law (Kitaev alpha >= 1 & pre-registered gapped bosons)",
        "pre_registered_basis": "ln L (fixed basis; Kitaev alpha=0.5, 0.8 are exploratory additions; in-sample gamma tuning forbidden)",
        "lean_theorem": LEAN_TARGET_THEOREM,
        "failing_hypotheses": [
            "IsCellEntropyUpTo.bending",
            "ShareFadesAcross",
        ],
        "preserved_hypotheses": [
            "IsBlockEntropy (incl. shift)",
            "SameInAllDirections (isotropic 2D/3D power-law lattices)",
        ],
        "mechanism": (
            "Slowly decaying non-local couplings r^(-alpha) eliminate any finite Lieb-Robinson "
            "light cone (breaking spacelike slice invariance IsCellEntropyUpTo.bending) and "
            "keep facing-slab mutual information from vanishing at small alpha (breaking "
            "ShareFadesAcross). In strictly gapped 1D long-range Kitaev pairing fermions "
            "(mu = 3.0), A2 cleanly resolves the sharp area-law transition at alpha_c = 1.0 "
            "(breaks for alpha < 1, area law for alpha >= 1) with zero Fermi surface. By "
            "contrast, strictly gapped harmonic bosons (m = 0.1) remain area-law across "
            "alpha in [1.2, 4.0], while gapless half-filled hopping fermions t(r)=|r|^(-alpha) "
            "already break the area law via their Fermi surface."
        ),
        "three_d_embedding_note": (
            "1D and 2D power-law lattices embed into 3D as stacks; the bending and "
            "ShareFadesAcross failures carry directly to 3D power-law couplings at alpha <= d."
        ),
        "references": [
            "arXiv:1405.5440 (Vodola, Lepori, Ercolessi, Gorshkov, & Pupillo 2014)",
            "PhysProof/Physics/Gravity/CellEntropyLimitedFrames.lean",
            "PhysProof/Physics/Gravity/OneSurfaceFactor.lean",
        ],
    },
    "family_5_thermal_states": {
        "family_id": 5,
        "title": "1D, 2D & 3D Thermal (Gibbs) States at Finite Temperature T > 0",
        "growth_law": "L^d (S / L^(d-1) ~ s_th(T) * L)",
        "pre_registered_basis": "L",
        "lean_theorem": LEAN_TARGET_THEOREM,
        "failing_hypotheses": [
            "∀ Γ, IsCellEntropyUpTo.cell_le (ISOLATED single-hypothesis failure in continuum KMS)",
        ],
        "preserved_hypotheses": [
            "IsBlockEntropy (incl. shift)",
            "SameInAllDirections",
            "ShareFadesAcross",
            "IsCellEntropyUpTo.subadditive",
            "IsCellEntropyUpTo.bending",
        ],
        "mechanism": (
            "Continuum relativistic Gibbs/KMS states satisfy IsBlockEntropy, SameInAllDirections, "
            "ShareFadesAcross, subadditive, and bending, isolating ∀ Γ, IsCellEntropyUpTo.cell_le "
            "alone: the thermal bath selects a rest frame, so Lorentz boosts with stretch factor "
            "Gamma compress a cell's thermal entropy density linearly in Gamma -> infinity "
            "(directly mirrored by CellEntropyLimitedFrames.isCellEntropyUpTo_cellVolume)."
        ),
        "three_d_embedding_note": (
            "3D thermal bosons (both gapped m=1.0 and exact infinite-volume massless m=0.0) and "
            "3D thermal fermions directly inhabit 3D (Fin 3 -> R) with cubic isotropy."
        ),
        "references": [
            "quant-ph/0504151 (Gioev & Klich 2006, Eq. (12))",
            "PhysProof/Physics/Gravity/CellEntropyLimitedFrames.lean",
        ],
    },
    "family_6_global_quench": {
        "family_id": 6,
        "title": "1D & 2D Post-Quench States at t > 0",
        "growth_law": "L^d (S / L^(d-1) ~ s_quench * L)",
        "pre_registered_basis": "L",
        "lean_theorem": LEAN_TARGET_THEOREM,
        "failing_hypotheses": [
            "∀ Γ, IsCellEntropyUpTo.cell_le (spacetime translates across quench + unbounded boosts Gamma)",
        ],
        "preserved_hypotheses": [
            "IsCellEntropyUpTo.bending (Cauchy-slice invariance holds inside causal diamonds under local unitary evolution)",
            "IsBlockEntropy (incl. spatial shift on equal-time t > 0 slice)",
            "SameInAllDirections (isotropic 2D/3D quench)",
        ],
        "mechanism": (
            "Ballistic quasiparticle pair production generates extensive volume-law entropy "
            "density s_quench > 0 on post-quench slices (at both horizon time t = L/(2 v_max) "
            "and saturated GGE time t = 2 L/v_max). Local unitary evolution preserves Cauchy-"
            "slice invariance (bending) inside any causal diamond, but spacetime translations "
            "across the quench and unbounded Lorentz boosts Gamma compress the finite quasiparticle "
            "entropy density, violating ∀ Γ, IsCellEntropyUpTo.cell_le."
        ),
        "three_d_embedding_note": (
            "1D and 2D quenches embed into 3D as parallel stacks; the same cell_le failure "
            "mechanism holds directly for 3D isotropic global quenches."
        ),
        "references": [
            "PhysProof/Physics/Gravity/CellEntropyLimitedFrames.lean",
            "PhysProof/Physics/Gravity/OneSurfaceFactor.lean",
        ],
    },
    "family_7_excited_eigenstates": {
        "family_id": 7,
        "title": "1D & 2D Highly Excited Free-Fermion Eigenstates",
        "growth_law": "L^d (S / L^(d-1) ~ s_exc * L)",
        "pre_registered_basis": "L",
        "lean_theorem": LEAN_TARGET_THEOREM,
        "failing_hypotheses": [
            "∀ Γ, IsCellEntropyUpTo.cell_le",
        ],
        "preserved_hypotheses": [
            "IsBlockEntropy (incl. spatial shift for momentum Fock eigenstates)",
            "IsCellEntropyUpTo.bending (stationary eigenstate under local Hamiltonian)",
        ],
        "mechanism": (
            "Finite energy-density momentum Fock eigenstates (both maximal-entropy checkerboard "
            "occupation S = L^d ln 2 and typical random half-filled mode selections) carry "
            "extensive bulk entropy density in the thermodynamic limit |A|/V -> 0, fixing a "
            "preferred rest frame so Lorentz boosts Gamma compress excited-mode density and "
            "violate ∀ Γ, IsCellEntropyUpTo.cell_le."
        ),
        "three_d_embedding_note": (
            "1D and 2D eigenstates embed into 3D as stacks; the same energy-density cell_le "
            "violation holds identically in 3D momentum Fock eigenstates."
        ),
        "references": [
            "PhysProof/Physics/Gravity/CellEntropyLimitedFrames.lean",
            "PhysProof/Physics/Gravity/OneSurfaceFactor.lean",
        ],
    },
    "family_8_motzkin_fredkin": {
        "family_id": 8,
        "title": "1D Colored Motzkin & Dyck (Fredkin) Spin Chains",
        "growth_law": "sqrt(n) for s >= 2; ln(n) for s = 1",
        "pre_registered_basis": "sqrt(n) for s >= 2; ln(n) for s = 1",
        "lean_theorem": LEAN_TARGET_THEOREM,
        "failing_hypotheses": [
            "IsBlockEntropy.shift",
            "∀ Γ, IsCellEntropyUpTo (non-relativistic z >= 2, polynomially closing gap O(n^-c))",
            "ShareFadesAcross (balanced height excursions correlate halves across distance Theta(n))",
            "SameInAllDirections (3D parallel-chain stack embedding)",
        ],
        "preserved_hypotheses": [
            "IsBlockEntropy.{nonneg, strongSubadditive, triangle}",
        ],
        "mechanism": (
            "Exact ground states of local frustration-free spin chains with open boundary "
            "projectors breaking translation invariance (IsBlockEntropy.shift). Matched color-"
            "balanced excursions of typical height Theta(sqrt(n)) link the left and right halves "
            "across arbitrary distance (breaking ShareFadesAcross), while the polynomially "
            "closing gap (z >= 2) breaks relativistic Lorentz boost invariance (IsCellEntropyUpTo)."
        ),
        "three_d_embedding_note": (
            "1D spin chains embed into 3D (Fin 3 -> R) as decoupled parallel chains, which "
            "additionally break SameInAllDirections."
        ),
        "references": [
            "arXiv:1408.1657 (Movassagh & Shor 2016, Eq. (1) & Eqs. (9)-(14))",
            "PhysProof/Physics/Gravity/BoxEntropy.lean",
            "PhysProof/Physics/Gravity/OneSurfaceFactor.lean",
        ],
    },
}

for _fam_entry in FAMILY_HYPOTHESIS_MAP.values():
    _fam_entry["mapping_status"] = ASSUMPTION_MAPPING_STATUS


# =============================================================================
# 1. PURE-STDLIB HELPERS, RECEIPT VALIDATION & EXACT COMBINATORICS
# =============================================================================


def motzkin_curve_exact(sizes: Sequence[int], s: int) -> list[dict[str, Any]]:
    """Compute exact colored Motzkin half-chain entropies for all `sizes` in one DP pass.

    Mathematically identical to calling `r8.motzkin_half_chain_entropy(n, s=s)` at
    each n in `sizes`, avoiding redundant quadratic DP passes up to n = 2048.
    """
    if s < 1:
        raise ValueError(f"s must be >= 1, got {s}")
    ordered = sorted({int(n) for n in sizes})
    if not ordered or ordered[0] < 1:
        raise ValueError("sizes must contain positive integers")
    max_n = ordered[-1]
    targets = set(ordered)
    out_map: dict[int, dict[str, Any]] = {}

    dp = [0] * (max_n + 2)
    dp[0] = 1
    sigma = math.sqrt(s) / (2.0 * math.sqrt(s) + 1.0)
    for step in range(1, max_n + 1):
        ndp = [0] * (max_n + 2)
        for h in range(step + 1):
            v = dp[h]
            if v:
                ndp[h] += v
                ndp[h + 1] += v
                if h > 0:
                    ndp[h - 1] += s * v
        dp = ndp
        if step in targets:
            m_counts = dp[: step + 1]
            n_tot = sum((s**m) * cnt * cnt for m, cnt in enumerate(m_counts))
            log_n = math.log(n_tot)
            s_nats = 0.0
            for m, cnt in enumerate(m_counts):
                if cnt == 0:
                    continue
                log_p = 2.0 * math.log(cnt) - log_n
                log_weight = m * math.log(s) + log_p
                if log_weight > -740.0:
                    s_nats -= math.exp(log_weight) * log_p
            asymp_nats = (
                2.0 * math.log(s) * math.sqrt(2.0 * sigma * step / math.pi)
                + 0.5 * math.log(2.0 * math.pi * sigma * step)
                + (0.5772156649015329 - 0.5)
            )
            out_map[step] = {
                "model": "colored_motzkin",
                "half_length_n": step,
                "total_length": 2 * step,
                "colors_s": s,
                "base": "nats",
                "entropy": s_nats,
                "asymptotic_leading": asymp_nats,
                "m_counts_for_mpmath": m_counts if step == max_n else None,
            }
    return [out_map[int(n)] for n in sizes]


def validate_breakers_receipt(receipt: Mapping[str, Any]) -> None:
    """Fail-closed receipt validator for AREA-2 outputs (pure stdlib)."""
    if receipt.get("schema") != BREAKER_SCHEMA_VERSION:
        raise ValueError(f"Unexpected schema: {receipt.get('schema')!r}")
    if receipt.get("kernel_authority") != KERNEL_AUTHORITY:
        raise ValueError(f"kernel_authority must be 0, got {receipt.get('kernel_authority')!r}")
    if receipt.get("epistemic_label") != EPISTEMIC_LABEL:
        raise ValueError(f"epistemic_label must be {EPISTEMIC_LABEL!r}")
    if receipt.get("plan_commit") != PLAN_COMMIT:
        raise ValueError(f"plan_commit mismatch: {receipt.get('plan_commit')!r} != {PLAN_COMMIT!r}")
    glossary = receipt.get("field_glossary")
    if not isinstance(glossary, Mapping) or "breaks_area_rule" not in glossary:
        raise ValueError("Missing top-level 'field_glossary' explaining 'breaks_area_rule'")

    fams = receipt.get("families")
    if not isinstance(fams, Mapping):
        raise ValueError("Missing 'families' mapping in receipt")
    missing_fams = [k for k in FAMILY_HYPOTHESIS_MAP if k not in fams]
    if missing_fams:
        raise ValueError(f"Missing required breaker families: {missing_fams}")
    for k in FAMILY_HYPOTHESIS_MAP:
        entry = fams[k]
        if not isinstance(entry, Mapping):
            raise ValueError(f"Family {k!r} entry is not a mapping")
        hmap = entry.get("hypothesis_mapping")
        if not isinstance(hmap, Mapping) or not hmap.get("failing_hypotheses"):
            raise ValueError(f"Family {k!r} missing Lean failing_hypotheses mapping")
        if hmap.get("mapping_status") != ASSUMPTION_MAPPING_STATUS:
            raise ValueError(
                f"Family {k!r} hypothesis_mapping must carry mapping_status={ASSUMPTION_MAPPING_STATUS!r}"
            )
        elbl = str(entry.get("primary_empirical_label", ""))
        if not (elbl.startswith("growth seen up to size ") or elbl.startswith("no growth above area seen up to size ")):
            raise ValueError(f"Family {k!r} missing honest empirical_label: {elbl!r}")

    nc = receipt.get("negative_controls")
    if not isinstance(nc, Mapping):
        raise ValueError("Missing 'negative_controls' mapping in receipt")
    for req_nc in (
        "nc1_3d_massless_boson_cubes",
        "nc2_2d_gapped_boson_m1p0",
        "nc3_1d_gapped_fermion_m0p5",
    ):
        sub = nc.get(req_nc)
        if not isinstance(sub, Mapping):
            raise ValueError(f"Missing mandatory negative control {req_nc!r}")
        for basis_key in ("a2_ln_L", "a2_linear_L"):
            ver = sub.get(basis_key)
            if not isinstance(ver, Mapping) or ver.get("breaks_area_rule") is not False:
                raise ValueError(
                    f"Mandatory negative control {req_nc!r} ({basis_key}) FALSE-POSITIVE break!"
                )
            verdict_str = str(ver.get("verdict", ""))
            if not (
                verdict_str.startswith("no growth above area seen up to size ")
                or verdict_str.startswith("no break seen up to size ")
            ):
                raise ValueError(
                    f"Unexpected negative control verdict on {req_nc!r}: {ver.get('verdict')!r}"
                )
            if not str(ver.get("empirical_label", "")).startswith("no growth above area seen up to size "):
                raise ValueError(
                    f"Negative control {req_nc!r} ({basis_key}) missing honest empirical_label"
                )

    spots = receipt.get("mpmath_spot_checks")
    if not isinstance(spots, Mapping) or len(spots) < 11:
        raise ValueError("Expected 50-digit mpmath spot checks covering all 8 families + 3 negative controls")

    serialized = json.dumps(receipt, sort_keys=True)
    assert_zero_pii(serialized, context="r8_area_breakers_receipt")


def _summarize_diag_list(diags: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compact summary of precision diagnostics across sizes/blocks."""
    if not diags:
        return {"all_safe": True, "max_est_rel_err": 0.0, "max_cond": 1.0, "max_boundary_viol": 0.0}
    all_safe = all(bool(d.get("safe", False)) for d in diags)
    max_rel = max(float(d.get("estimated_rel_err", 0.0)) for d in diags)
    max_cond = max(
        max(float(d.get("cond_primary", 1.0)), float(d.get("cond_secondary", 1.0))) for d in diags
    )
    max_viol = max(float(d.get("max_boundary_violation", 0.0)) for d in diags)
    return {
        "all_safe": all_safe,
        "max_est_rel_err": max_rel,
        "max_cond": max_cond,
        "max_boundary_viol": max_viol,
        "n_blocks_checked": len(diags),
    }


# =============================================================================
# 2. PRECISION & MPMATH HELPERS (LAZY NUMPY/SCIPY/MPMATH IMPORTS)
# =============================================================================


def _mp_tridiag_ql(diag_in: Sequence[Any], off_in: Sequence[Any], *, dps: int = 80) -> tuple[list[Any], list[list[Any]]]:
    """Exact implicit-shift QL algorithm (tql2) for symmetric tridiagonal matrices in mpmath."""
    import mpmath as mp

    with mp.workdps(dps):
        n = len(diag_in)
        d = [mp.mpf(x) for x in diag_in]
        e = [mp.mpf(x) for x in off_in] + [mp.mpf("0")]
        z = [[mp.mpf("1") if i == j else mp.mpf("0") for j in range(n)] for i in range(n)]
        eps = mp.mpf(10) ** (-(dps - 5))
        for l_idx in range(n):
            iters = 0
            while True:
                m = l_idx
                while m < n - 1:
                    dd = abs(d[m]) + abs(d[m + 1])
                    if abs(e[m]) <= eps * dd:
                        break
                    m += 1
                if m == l_idx:
                    break
                iters += 1
                if iters > 250:
                    raise RuntimeError(f"_mp_tridiag_ql failed to converge at l={l_idx}")
                g = (d[l_idx + 1] - d[l_idx]) / (2 * e[l_idx])
                r = mp.hypot(g, 1)
                g = d[m] - d[l_idx] + e[l_idx] / (g + (r if g >= 0 else -r))
                s = mp.mpf("1")
                c = mp.mpf("1")
                p = mp.mpf("0")
                broke = False
                for i in range(m - 1, l_idx - 1, -1):
                    f = s * e[i]
                    b = c * e[i]
                    r = mp.hypot(f, g)
                    e[i + 1] = r
                    if r == 0:
                        d[i + 1] -= p
                        e[m] = mp.mpf("0")
                        broke = True
                        break
                    s = f / r
                    c = g / r
                    g = d[i + 1] - p
                    r = (d[i] - g) * s + 2 * c * b
                    p = s * r
                    d[i + 1] = g + p
                    g = c * r - b
                    for k in range(n):
                        zk1 = z[k][i + 1]
                        zk0 = z[k][i]
                        z[k][i + 1] = s * zk0 + c * zk1
                        z[k][i] = c * zk0 - s * zk1
                if not broke:
                    d[l_idx] -= p
                    e[l_idx] = g
                    e[m] = mp.mpf("0")
        return d, z


def fermion_hermitian_entropy_mpmath(c_mat: Any, *, dps: int = 50) -> float:
    """50-digit mpmath free-fermion entropy supporting real symmetric or complex Hermitian C."""
    import mpmath as mp
    import numpy as np

    arr = np.asarray(c_mat)
    n = arr.shape[0]
    if n == 0:
        return 0.0
    is_cplx = np.iscomplexobj(arr) and float(np.max(np.abs(arr.imag))) > 0.0
    with mp.workdps(dps):
        if not is_cplx:
            C = mp.matrix([[mp.mpf(float(arr[i, j].real)) for j in range(n)] for i in range(n)])
            for i in range(n):
                for j in range(i + 1, n):
                    avg = (C[i, j] + C[j, i]) / 2
                    C[i, j] = avg
                    C[j, i] = avg
            eigs, _ = mp.eigh(C)
        else:
            C = mp.matrix(
                [
                    [mp.mpc(float(arr[i, j].real), float(arr[i, j].imag)) for j in range(n)]
                    for i in range(n)
                ]
            )
            for i in range(n):
                C[i, i] = mp.mpf(C[i, i].real)
                for j in range(i + 1, n):
                    avg = (C[i, j] + mp.conj(C[j, i])) / 2
                    C[i, j] = avg
                    C[j, i] = mp.conj(avg)
            eigs, _ = mp.eigh(C)
        total = mp.mpf("0")
        for lam in eigs:
            lr = lam.real
            if lr > 0 and lr < 1:
                total += -lr * mp.log(lr) - (1 - lr) * mp.log(1 - lr)
        return float(total)


def boson_general_cov_entropy_mpmath(gamma_mat: Any, *, dps: int = 50) -> float:
    """50-digit mpmath entropy for general 2n x 2n bosonic Gaussian covariance matrix."""
    import mpmath as mp
    import numpy as np

    arr = np.asarray(gamma_mat, dtype=np.float64)
    two_n = arr.shape[0]
    if two_n == 0:
        return 0.0
    n = two_n // 2
    with mp.workdps(dps):
        G = mp.matrix([[mp.mpf(float(arr[i, j])) for j in range(two_n)] for i in range(two_n)])
        for i in range(two_n):
            for j in range(i + 1, two_n):
                avg = (G[i, j] + G[j, i]) / 2
                G[i, j] = avg
                G[j, i] = avg
        vals, vecs = mp.eigh(G)
        G_half = mp.zeros(two_n, two_n)
        for k in range(two_n):
            sk = mp.sqrt(max(vals[k], mp.mpf("0")))
            for i in range(two_n):
                vi = sk * vecs[i, k]
                for j in range(two_n):
                    G_half[i, j] += vi * vecs[j, k]
        # Build H_symp = i * G_half * Omega * G_half
        Om = mp.zeros(two_n, two_n)
        for i in range(n):
            Om[i, n + i] = mp.mpf("1")
            Om[n + i, i] = mp.mpf("-1")
        M_real = G_half * Om * G_half
        H = mp.zeros(two_n, two_n)
        for i in range(two_n):
            for j in range(two_n):
                H[i, j] = mp.mpc(0, (M_real[i, j] - M_real[j, i]) / 2)
        eigs, _ = mp.eigh(H)
        half = mp.mpf("0.5")
        total = mp.mpf("0")
        for ev in eigs[n:]:
            nu = max(ev.real, half)
            delta = nu - half
            if delta > 0:
                total += (nu + half) * mp.log(nu + half) - delta * mp.log(delta)
        return float(total)


def _boson_box_mpmath_spot(
    x_tab: Any, p_tab: Any, shape: Sequence[int], *, dps: int = 50
) -> tuple[float, float, float]:
    """Compare FP64 parity-block boson box entropy vs 50-digit mpmath on same blocks."""
    dim = len(shape)
    dims = tuple(int(L) for L in shape)
    is_cube = all(L == dims[0] for L in dims)
    sectors = r8._cube_parity_classes(dim) if is_cube else [
        (par, 1) for par in __import__("itertools").product((1, -1), repeat=dim)
    ]
    s_fp = 0.0
    s_mp = 0.0
    for par, mult in sectors:
        xb = r8.assemble_box_parity_block(x_tab, dims, par)
        pb = r8.assemble_box_parity_block(p_tab, dims, par)
        sf, _ = r8.boson_entropy_from_xp(xb, pb, fail_closed=False)
        sm = float(r8.boson_entropy_from_xp_mpmath(xb.tolist(), pb.tolist(), dps=dps))
        s_fp += mult * sf
        s_mp += mult * sm
    rel = abs(s_fp - s_mp) / max(abs(s_mp), 1e-300)
    return s_fp, s_mp, rel


def _fermion_box_mpmath_spot(
    c_tab: Any, shape: Sequence[int], *, dps: int = 50
) -> tuple[float, float, float]:
    """Compare FP64 parity-block fermion box entropy vs 50-digit mpmath on same blocks."""
    dim = len(shape)
    dims = tuple(int(L) for L in shape)
    is_cube = all(L == dims[0] for L in dims)
    sectors = r8._cube_parity_classes(dim) if is_cube else [
        (par, 1) for par in __import__("itertools").product((1, -1), repeat=dim)
    ]
    s_fp = 0.0
    s_mp = 0.0
    for par, mult in sectors:
        cb = r8.assemble_box_parity_block(c_tab, dims, par)
        sf, _ = r8.fermion_entropy_from_corr(cb, fail_closed=False)
        sm = fermion_hermitian_entropy_mpmath(cb, dps=dps)
        s_fp += mult * sf
        s_mp += mult * sm
    rel = abs(s_fp - s_mp) / max(abs(s_mp), 1e-300)
    return s_fp, s_mp, rel


# =============================================================================
# 3. MANDATORY NEGATIVE CONTROLS (3 REAL LATTICE MODELS)
# =============================================================================


def fermion_1d_gapped_staggered_corr(max_L: int, delta: float, *, n_quad: int = 512) -> Any:
    """Exact infinite-chain 1D staggered-potential free-fermion correlator (gap = 2*delta)."""
    import numpy as np

    if delta <= 0.0:
        raise ValueError(f"delta must be > 0, got {delta}")
    xi, wi = np.polynomial.legendre.leggauss(n_quad)
    k = 0.5 * math.pi * (xi + 1.0)
    wk = 0.5 * wi
    re_t = -(1.0 + np.cos(k))
    im_t = np.sin(k)
    E = np.sqrt(delta * delta + re_t * re_t + im_t * im_t)
    p_aa = 0.5 * (1.0 - delta / E)
    p_bb = 0.5 * (1.0 + delta / E)
    p_ab_re = -re_t / (2.0 * E)
    p_ab_im = -im_t / (2.0 * E)

    n_cells = (max_L + 1) // 2
    dcs = np.arange(-(n_cells - 1), n_cells)
    cos_dc = np.cos(dcs[:, None] * k[None, :])
    sin_dc = np.sin(dcs[:, None] * k[None, :])
    caa = cos_dc @ (wk * p_aa)
    cbb = cos_dc @ (wk * p_bb)
    cab = (cos_dc @ (wk * p_ab_re)) - (sin_dc @ (wk * p_ab_im))
    cba = (cos_dc @ (wk * p_ab_re)) + (sin_dc @ (wk * p_ab_im))
    off = n_cells - 1
    C = np.zeros((max_L, max_L), dtype=np.float64)
    for i in range(max_L):
        ci, si = i // 2, i % 2
        for j in range(max_L):
            cj, sj = j // 2, j % 2
            idx = (ci - cj) + off
            if si == 0 and sj == 0:
                C[i, j] = caa[idx]
            elif si == 1 and sj == 1:
                C[i, j] = cbb[idx]
            elif si == 0 and sj == 1:
                C[i, j] = cab[idx]
            else:
                C[i, j] = cba[idx]
    return C


def run_negative_controls(*, smoke: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run all mandatory real-lattice negative controls + 50-digit mpmath spot checks."""
    t0 = time.perf_counter()
    results: dict[str, Any] = {}
    spots: dict[str, Any] = {}

    # NC-1: Real 3D massless free boson cubes
    grid_3d = [3, 4, 5, 6, 7, 8] if smoke else list(GRID_3D_BOX_16)
    x3, p3 = r8.boson_nd_infinite_correlators(3, max(grid_3d) - 1, mass=0.0)
    s3: list[float] = []
    d3: list[dict[str, Any]] = []
    for L in grid_3d:
        res = r8.boson_box_entropy(
            3, (L, L, L), mass=0.0, correlator_tables=(x3[:L, :L, :L], p3[:L, :L, :L]), fail_closed=True
        )
        s3.append(res["entropy"])
        d3.extend(res["diagnostics"])
    results["nc1_3d_massless_boson_cubes"] = {
        "model": "3D massless free boson cubes (infinite Z^3, Schwinger-Bessel)",
        "dimension": 3,
        "mass": 0.0,
        "sizes": grid_3d,
        "entropies": s3,
        "entropy_per_area": [s / (L * L) for s, L in zip(s3, grid_3d)],
        "a2_ln_L": eval_a2(grid_3d, s3, dimension=3, growth_fn=math.log),
        "a2_ln_L_sub": eval_a2(
            grid_3d, s3, dimension=3, growth_fn=math.log, include_subleading_inv_l=True
        ),
        "a2_linear_L": eval_a2(grid_3d, s3, dimension=3, growth_fn=lambda L: L),
        "precision_summary": _summarize_diag_list(d3),
    }
    spot_L3 = 6
    sf, sm, rel = _boson_box_mpmath_spot(x3[:spot_L3, :spot_L3, :spot_L3], p3[:spot_L3, :spot_L3, :spot_L3], (spot_L3, spot_L3, spot_L3))
    spots["nc1_3d_massless_boson_L6"] = {"L": spot_L3, "dps": 50, "S_fp64": sf, "S_mp50": sm, "rel_diff": rel}

    # NC-2: Real 2D gapped (m=1.0, m=0.5) & massless (m=0.0) free boson boxes
    grid_2d = [4, 6, 8, 10, 12, 16] if smoke else list(GRID_2D_NC_24)
    for m_val, key in (
        (1.0, "nc2_2d_gapped_boson_m1p0"),
        (0.5, "nc2b_2d_gapped_boson_m0p5"),
        (0.0, "nc2c_2d_massless_boson_m0p0"),
    ):
        x2, p2 = r8.boson_nd_infinite_correlators(2, max(grid_2d) - 1, mass=m_val)
        s2: list[float] = []
        d2: list[dict[str, Any]] = []
        for L in grid_2d:
            res = r8.boson_box_entropy(
                2, (L, L), mass=m_val, correlator_tables=(x2[:L, :L], p2[:L, :L]), fail_closed=True
            )
            s2.append(res["entropy"])
            d2.extend(res["diagnostics"])
        results[key] = {
            "model": f"2D free boson boxes (m={m_val}, infinite Z^2)",
            "dimension": 2,
            "mass": m_val,
            "sizes": grid_2d,
            "entropies": s2,
            "entropy_per_area": [s / L for s, L in zip(s2, grid_2d)],
            "a2_ln_L": eval_a2(grid_2d, s2, dimension=2, growth_fn=math.log),
            "a2_ln_L_sub": eval_a2(
                grid_2d, s2, dimension=2, growth_fn=math.log, include_subleading_inv_l=True
            ),
            "a2_linear_L": eval_a2(grid_2d, s2, dimension=2, growth_fn=lambda L: L),
            "precision_summary": _summarize_diag_list(d2),
        }
        if key == "nc2_2d_gapped_boson_m1p0":
            spot_L2 = 12
            sf, sm, rel = _boson_box_mpmath_spot(x2[:spot_L2, :spot_L2], p2[:spot_L2, :spot_L2], (spot_L2, spot_L2))
            spots["nc2_2d_gapped_boson_m1p0_L12"] = {"L": spot_L2, "dps": 50, "S_fp64": sf, "S_mp50": sm, "rel_diff": rel}

    # NC-3: Real 1D gapped free fermion intervals (m = 0.5)
    grid_1d = [8, 12, 16, 20, 24, 32] if smoke else list(GRID_1D_FERMION_N1024)
    c1 = fermion_1d_gapped_staggered_corr(max(grid_1d), delta=0.5)
    s1: list[float] = []
    d1: list[dict[str, Any]] = []
    for L in grid_1d:
        ent, diag = r8.fermion_entropy_from_corr(c1[:L, :L], fail_closed=True)
        s1.append(ent)
        d1.append(diag.to_dict())
    results["nc3_1d_gapped_fermion_m0p5"] = {
        "model": "1D gapped staggered free-fermion intervals (m=0.5, infinite Z)",
        "dimension": 1,
        "mass": 0.5,
        "sizes": grid_1d,
        "entropies": s1,
        "a2_ln_L": eval_a2(grid_1d, s1, dimension=1, growth_fn=math.log),
        "a2_linear_L": eval_a2(grid_1d, s1, dimension=1, growth_fn=lambda L: L),
        "precision_summary": _summarize_diag_list(d1),
    }
    spot_L1 = min(32, max(grid_1d))
    sf1, _ = r8.fermion_entropy_from_corr(c1[:spot_L1, :spot_L1], fail_closed=False)
    sm1 = fermion_hermitian_entropy_mpmath(c1[:spot_L1, :spot_L1], dps=50)
    spots["nc3_1d_gapped_fermion_m0p5_L32"] = {
        "L": spot_L1,
        "dps": 50,
        "S_fp64": sf1,
        "S_mp50": sm1,
        "rel_diff": abs(sf1 - sm1) / max(abs(sm1), 1e-300),
    }

    results["elapsed_s"] = round(time.perf_counter() - t0, 3)
    return results, spots


# =============================================================================
# 4. FAMILY #1: 2D & 3D FREE FERMIONS WITH A FERMI SURFACE
# =============================================================================


def fermion_3d_tight_binding_correlator(max_r: int, *, mu: float = 0.0, n_quad: int = 96) -> tuple[Any, float]:
    """Exact 3D infinite cubic tight-binding fermion correlator C(dx, dy, dz).

    Analytically integrates k_x and uses double-endpoint sin(pi/2 * xi) mapped
    cusp-split Gauss-Legendre quadrature in (k_y, k_z) to eliminate every
    square-root derivative singularity at |mu + 2 cos k_y + 2 cos k_z| = 2.
    """
    import numpy as np

    if not (-6.0 < mu < 6.0):
        raise ValueError(f"3D tight-binding mu must lie strictly inside (-6, 6), got {mu}")
    kz_cusps = [0.0, math.pi]
    for val in (-0.5 * mu, 2.0 - 0.5 * mu, -2.0 - 0.5 * mu):
        if -1.0 + 1e-12 < val < 1.0 - 1e-12:
            kz_cusps.append(math.acos(val))
    kz_edges = sorted({round(c, 12) for c in kz_cusps})
    xi, wi = np.polynomial.legendre.leggauss(n_quad)
    s_xi = np.sin(0.5 * math.pi * xi)
    ds_wi = (0.5 * math.pi * np.cos(0.5 * math.pi * xi)) * wi

    kz_list, wz_list = [], []
    for a, b in zip(kz_edges[:-1], kz_edges[1:]):
        kz_list.append(0.5 * (b - a) * s_xi + 0.5 * (b + a))
        wz_list.append((0.5 * (b - a) / math.pi) * ds_wi)
    kz_all = np.concatenate(kz_list)
    wz_all = np.concatenate(wz_list)

    r_vals = np.arange(max_r + 1, dtype=np.float64)
    I_xy_z = np.zeros((max_r + 1, max_r + 1, len(kz_all)), dtype=np.float64)
    for iz, kz in enumerate(kz_all):
        ckz = math.cos(float(kz))
        ky_cusps = [0.0, math.pi]
        for target in (1.0 - 0.5 * mu - ckz, -1.0 - 0.5 * mu - ckz):
            if -1.0 + 1e-12 < target < 1.0 - 1e-12:
                ky_cusps.append(math.acos(target))
        ky_edges = sorted({round(c, 12) for c in ky_cusps})
        ky_l, wy_l = [], []
        for a, b in zip(ky_edges[:-1], ky_edges[1:]):
            ky_l.append(0.5 * (b - a) * s_xi + 0.5 * (b + a))
            wy_l.append((0.5 * (b - a) / math.pi) * ds_wi)
        ky = np.concatenate(ky_l)
        wy = np.concatenate(wy_l)
        mu_eff = mu + 2.0 * np.cos(ky) + 2.0 * ckz
        kf = np.where(
            mu_eff >= 2.0,
            math.pi,
            np.where(mu_eff <= -2.0, 0.0, np.arccos(np.clip(-0.5 * mu_eff, -1.0, 1.0))),
        )
        a_mat = np.empty((max_r + 1, len(ky)), dtype=np.float64)
        a_mat[0, :] = kf / math.pi
        if max_r >= 1:
            dx_pos = r_vals[1:, None]
            a_mat[1:, :] = np.sin(dx_pos * kf[None, :]) / (math.pi * dx_pos)
        b_mat = np.cos(r_vals[:, None] * ky[None, :]) * wy[None, :]
        I_xy_z[:, :, iz] = a_mat @ b_mat.T

    cos_z = np.cos(r_vals[:, None] * kz_all[None, :]) * wz_all[None, :]
    C3 = np.tensordot(I_xy_z, cos_z, axes=([2], [1]))
    sym_err = max(
        float(np.max(np.abs(C3 - np.swapaxes(C3, 0, 1)))),
        float(np.max(np.abs(C3 - np.swapaxes(C3, 1, 2)))),
    )
    C3_sym = (
        C3
        + C3.transpose(0, 2, 1)
        + C3.transpose(1, 0, 2)
        + C3.transpose(1, 2, 0)
        + C3.transpose(2, 0, 1)
        + C3.transpose(2, 1, 0)
    ) / 6.0
    return C3_sym, sym_err


def gioev_klich_3d_cube_coeff(mu: float, *, n_quad: int = 256) -> float:
    """Exact 3D Gioev-Klich L^2 ln L coefficient for a cubic LxLxL box (quant-ph/0504151 Eq. (1)).

    c_log = (1 / pi^2) * Area_{[0, pi]^2}({|mu + 2 cos ky + 2 cos kz| < 2}).
    """
    import numpy as np

    xi, wi = np.polynomial.legendre.leggauss(n_quad)
    kz = 0.5 * math.pi * (xi + 1.0)
    wk = 0.5 * wi  # integrates (1/pi) int_0^pi dk_z
    area_frac = 0.0
    for kzv, wv in zip(kz, wk):
        ckz = math.cos(float(kzv))
        # -1 - mu/2 - ckz < cos(ky) < 1 - mu/2 - ckz
        lo_c = max(-1.0, -1.0 - 0.5 * mu - ckz)
        hi_c = min(1.0, 1.0 - 0.5 * mu - ckz)
        if hi_c > lo_c:
            ky_hi = math.acos(lo_c)
            ky_lo = math.acos(hi_c)
            area_frac += float(wv) * ((ky_hi - ky_lo) / math.pi)
    return area_frac


def fermion_3d_slab_mi_divergence(
    widths: Sequence[int] = (4, 8, 16, 32, 64),
    *,
    separation: int = 2,
    mu: float = 0.0,
    n_quad: int = 24,
) -> dict[str, Any]:
    """Direct 3D facing-slab MI vs slab thickness w at fixed separation d (ShareFadesAcross witness)."""
    import numpy as np

    xi, wi = np.polynomial.legendre.leggauss(n_quad)
    ks = 0.5 * math.pi * (xi + 1.0)
    ws = 0.5 * wi
    rows: list[dict[str, Any]] = []
    for w in widths:
        idx_a = np.arange(0, w)
        idx_ab = np.concatenate([idx_a, np.arange(w + separation, 2 * w + separation)])
        r_max = 2 * w + separation - 1
        r_vec = np.arange(r_max + 1, dtype=np.float64)
        da = np.abs(idx_a[:, None] - idx_a[None, :])
        dab = np.abs(idx_ab[:, None] - idx_ab[None, :])
        tot = 0.0
        for i in range(n_quad):
            ci = math.cos(float(ks[i]))
            for j in range(i, n_quad):
                mult = 1.0 if i == j else 2.0
                mu_eff = mu + 2.0 * (ci + math.cos(float(ks[j])))
                if -2.0 < mu_eff < 2.0:
                    kf = math.acos(-0.5 * mu_eff)
                    cv = np.empty(r_max + 1, dtype=np.float64)
                    cv[0] = kf / math.pi
                    cv[1:] = np.sin(kf * r_vec[1:]) / (math.pi * r_vec[1:])
                    sa, _ = r8.fermion_entropy_from_corr(cv[da], fail_closed=False)
                    sab, _ = r8.fermion_entropy_from_corr(cv[dab], fail_closed=False)
                    tot += mult * float(ws[i]) * float(ws[j]) * (2.0 * sa - sab)
        rows.append({"w": int(w), "d": int(separation), "mi_per_area": tot})
    doubling_increments = [rows[i + 1]["mi_per_area"] - rows[i]["mi_per_area"] for i in range(len(rows) - 1)]
    fs_frac = gioev_klich_3d_cube_coeff(mu)
    cft_expected_doubling = fs_frac * (math.log(2.0) / 3.0)
    return {
        "mu": mu,
        "separation_d": separation,
        "n_quad_per_axis": n_quad,
        "measurements": rows,
        "doubling_increments": doubling_increments,
        "expected_asymptotic_doubling_increment": cft_expected_doubling,
        "diverges_with_w": rows[-1]["mi_per_area"] > 3.0 * rows[0]["mi_per_area"],
    }


def run_family1_fermi_surface(*, smoke: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.perf_counter()
    g2 = [4, 6, 8, 10, 12, 16, 20, 24] if smoke else list(GRID_2D_FERMI_SURFACE)
    g3 = [3, 4, 5, 6, 7, 8, 10, 12] if smoke else list(GRID_3D_BOX_16)
    submodels: dict[str, Any] = {}

    # 2D tight-binding mu=0, mu=-1, and 2D circular FS kF=1.5
    specs_2d = [
        ("2d_tb_mu0", "tight_binding", 0.0, None),
        ("2d_tb_mu_neg1", "tight_binding", -1.0, None),
        ("2d_circular_kf1p5", "circular", 0.0, 1.5),
    ]
    for key, mode, mu_val, kf_val in specs_2d:
        if mode == "tight_binding":
            c_tab = r8.fermion_2d_tight_binding_correlator(max(g2) - 1, mu=mu_val, n_quad=1024)
            gk = r8.gioev_klich_2d_square_box_coeff("tight_binding", mu=mu_val)
        else:
            assert kf_val is not None
            c_tab = r8.fermion_2d_circular_fs_correlator(max(g2) - 1, kf_val)
            gk = r8.gioev_klich_2d_square_box_coeff("circular", k_f=kf_val)
        ents, diags = [], []
        for L in g2:
            res = r8.fermion_box_entropy(c_tab[:L, :L], (L, L), use_symmetry=True, use_axis_degeneracy=True, fail_closed=True)
            ents.append(res["entropy"])
            diags.extend(res["diagnostics"])
        submodels[key] = {
            "dimension": 2,
            "sizes": g2,
            "entropies": ents,
            "entropy_per_area": [s / L for s, L in zip(ents, g2)],
            "gioev_klich_exact_c_log": gk,
            "a2": eval_a2(g2, ents, dimension=2, growth_fn=math.log),
            "a2_sub": eval_a2(
                g2, ents, dimension=2, growth_fn=math.log, include_subleading_inv_l=True
            ),
            "precision_summary": _summarize_diag_list(diags),
        }

    # 3D tight-binding mu=0 and mu=-2
    c3_spot_ref = None
    for key, mu_val in (("3d_tb_mu0", 0.0), ("3d_tb_mu_neg2", -2.0)):
        c3, sym_err = fermion_3d_tight_binding_correlator(max(g3) - 1, mu=mu_val, n_quad=64 if smoke else 96)
        if key == "3d_tb_mu0":
            c3_spot_ref = c3
        gk3 = gioev_klich_3d_cube_coeff(mu_val)
        ents, diags = [], []
        for L in g3:
            res = r8.fermion_box_entropy(c3[:L, :L, :L], (L, L, L), use_symmetry=True, use_axis_degeneracy=True, fail_closed=True)
            ents.append(res["entropy"])
            diags.extend(res["diagnostics"])
        submodels[key] = {
            "dimension": 3,
            "mu": mu_val,
            "sizes": g3,
            "entropies": ents,
            "entropy_per_area": [s / (L * L) for s, L in zip(ents, g3)],
            "gioev_klich_exact_c_log": gk3,
            "correlator_cubic_sym_err": sym_err,
            "a2": eval_a2(g3, ents, dimension=3, growth_fn=math.log),
            "a2_sub": eval_a2(
                g3, ents, dimension=3, growth_fn=math.log, include_subleading_inv_l=True
            ),
            "precision_summary": _summarize_diag_list(diags),
        }

    slab_w = (4, 8, 16, 32) if smoke else (4, 8, 16, 32, 64)
    slab_witness = fermion_3d_slab_mi_divergence(widths=slab_w, separation=2, mu=0.0, n_quad=16 if smoke else 24)

    # 50-digit mpmath spot check on 3D mu=0 L=6 cube (27x27 parity blocks)
    assert c3_spot_ref is not None
    sf, sm, rel = _fermion_box_mpmath_spot(c3_spot_ref[:6, :6, :6], (6, 6, 6), dps=50)
    spot = {"family_1_3d_fermion_mu0_L6": {"L": 6, "dps": 50, "S_fp64": sf, "S_mp50": sm, "rel_diff": rel}}

    out = {
        "hypothesis_mapping": FAMILY_HYPOTHESIS_MAP["family_1_fermi_surface"],
        "submodels": submodels,
        "share_fades_slab_divergence_witness": slab_witness,
        "primary_verdict": submodels["3d_tb_mu0"]["a2_sub"]["verdict"],
        "primary_empirical_label": submodels["3d_tb_mu0"]["a2_sub"]["empirical_label"],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return out, spot


# =============================================================================
# 5. FAMILY #2: 1D & 2D UNEVEN-COUPLING ("RAINBOW") CHAINS
# =============================================================================


def rainbow_1d_half_chain_entropy(
    L: int,
    h: float,
    *,
    force_mpmath_dps: int | None = None,
) -> dict[str, Any]:
    """Exact half-chain entropy of 1D rainbow chain of length 2L (t_m = h^m, cut at center).

    Uses exact mirror-reflection + chiral symmetry reduction to a single L x L
    tridiagonal matrix H_+ (diag[L-1] = -1, off[j] = -h^(L-1-j)):
      C_A[i, j] = 0.5 * delta_{ij} (i+j even),  P_-[i, j] (i+j odd).
    Automatically escalates from FP64 to arbitrary-precision mpmath tridiagonal QL
    whenever min hopping h^(L-1) < 1e-10 (preventing the FP64 eigh saturation cliff).
    """
    import numpy as np

    min_hop = h ** (L - 1)
    need_mp = (force_mpmath_dps is not None) or (min_hop < 1e-6)
    if need_mp:
        req_dps = force_mpmath_dps if force_mpmath_dps is not None else max(
            70, int(math.ceil(1.25 * (L - 1) * abs(math.log10(h)))) + 35
        )
        import mpmath as mp

        with mp.workdps(req_dps):
            h_mp = mp.mpf(str(h))
            diag = [mp.mpf("0")] * L
            diag[L - 1] = mp.mpf("-1")
            off = [-(h_mp ** (L - 1 - j)) for j in range(L - 1)]
            ev, z = _mp_tridiag_ql(diag, off, dps=req_dps)
            neg_idx = [k for k in range(L) if ev[k] < 0]
            V_neg = np.array([[float(z[i][k]) for k in neg_idx] for i in range(L)], dtype=np.float64)
            min_abs_ev = float(min(abs(x) for x in ev))
        solver = f"mpmath_tridiag_ql_dps{req_dps}"
    else:
        H_plus = np.zeros((L, L), dtype=np.float64)
        H_plus[L - 1, L - 1] = -1.0
        for j in range(L - 1):
            t_val = -(h ** (L - 1 - j))
            H_plus[j, j + 1] = t_val
            H_plus[j + 1, j] = t_val
        ev, vec = np.linalg.eigh(H_plus)
        neg_idx = [k for k in range(L) if ev[k] < 0.0]
        V_neg = vec[:, neg_idx]
        min_abs_ev = float(np.min(np.abs(ev)))
        solver = "fp64_Hplus_eigh"

    P_neg = V_neg @ V_neg.T
    C_A = np.zeros((L, L), dtype=np.float64)
    np.fill_diagonal(C_A, 0.5)
    idx = np.arange(L)
    odd_mask = ((idx[:, None] + idx[None, :]) % 2) == 1
    C_A[odd_mask] = P_neg[odd_mask]
    ent, diag = r8.fermion_entropy_from_corr(C_A, fail_closed=True)
    return {
        "L": int(L),
        "h": float(h),
        "entropy": ent,
        "min_hopping": min_hop,
        "min_abs_Hplus_eig": min_abs_ev,
        "solver": solver,
        "diagnostic": diag.to_dict(),
        "C_A": C_A,
    }


def run_family2_rainbow(*, smoke: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np

    t0 = time.perf_counter()
    g1 = [8, 12, 16, 20, 24, 32] if smoke else list(GRID_1D_FERMION_N1024)
    g2 = [3, 4, 5, 6, 7, 8, 10, 12] if smoke else list(GRID_2D_BOX_16)
    submodels: dict[str, Any] = {}

    # 1D rainbow for h in {0.5, 0.7, 0.85}
    for h_val in (0.5, 0.7, 0.85):
        ents, diags, solvers, min_eigs = [], [], [], []
        for L in g1:
            r = rainbow_1d_half_chain_entropy(L, h_val)
            ents.append(r["entropy"])
            diags.append(r["diagnostic"])
            solvers.append(r["solver"])
            min_eigs.append(r["min_abs_Hplus_eig"])
        key = f"1d_rainbow_h{str(h_val).replace('.', 'p')}"
        submodels[key] = {
            "dimension": 1,
            "h": h_val,
            "sizes": g1,
            "entropies": ents,
            "cft_small_slope_ref": abs(math.log(h_val)) / 6.0,
            "solvers_used": solvers,
            "min_abs_Hplus_eigs": min_eigs,
            "a2": eval_a2(g1, ents, dimension=1, growth_fn=lambda L: L),
            "precision_summary": _summarize_diag_list(diags),
        }

    # Log FULL naive FP64 eigh(H) precision-cliff comparison across h in {0.5, 0.7, 0.85}
    # (disclosing the float64 saturation bug where naive FP64 falsely yields "no growth above area seen")
    naive_failure_record: dict[str, Any] = {}
    for h_val in (0.5, 0.7, 0.85):
        naive_ents: list[float] = []
        for L_chk in g1:
            N_chk = 2 * L_chk
            H_raw = np.zeros((N_chk, N_chk), dtype=np.float64)
            for j in range(N_chk - 1):
                tv = -(h_val ** abs(j - (L_chk - 1)))
                H_raw[j, j + 1] = tv
                H_raw[j + 1, j] = tv
            C_raw = r8.fermion_quadratic_hamiltonian_correlator(H_raw, mu=0.0)
            s_raw, _ = r8.fermion_entropy_from_corr(C_raw[:L_chk, :L_chk], fail_closed=False)
            naive_ents.append(s_raw)
        key_exact = f"1d_rainbow_h{str(h_val).replace('.', 'p')}"
        exact_ents = submodels[key_exact]["entropies"]
        a2_naive = eval_a2(g1, naive_ents, dimension=1, growth_fn=lambda L: L)
        naive_failure_record[key_exact] = {
            "h": h_val,
            "sizes": g1,
            "naive_fp64_eigh_entropies": naive_ents,
            "exact_mpmath_ql_entropies": exact_ents,
            "max_abs_error": max(abs(a - b) for a, b in zip(naive_ents, exact_ents)),
            "S_over_L_at_L64_naive": (naive_ents[g1.index(64)] / 64.0) if 64 in g1 else None,
            "S_over_L_at_L64_exact_mp": (exact_ents[g1.index(64)] / 64.0) if 64 in g1 else None,
            "naive_a2_empirical_label": a2_naive["empirical_label"],
            "naive_a2_raw_verdict": a2_naive["verdict"],
            "exact_a2_empirical_label": submodels[key_exact]["a2"]["empirical_label"],
            "note": (
                "Naive FP64 eigh(H) falsely saturates once h^(L-1) < eps_FP64, causing "
                "float64 to misreport no growth on L=8..128; >=70-digit mpmath tridiagonal QL "
                "recovers exact linear rainbow scaling."
            ),
        }

    # 2D layered rainbow stripes (Ny=64, t_perp=0.5)
    Ny = 64
    ky_vals = 2.0 * math.pi * np.fft.fftfreq(Ny)
    for h_val in (0.5, 0.7, 0.85):
        ents2, diags2 = [], []
        for L in g2:
            Nx = 2 * L
            t_perp = 0.5
            tx = np.array([h_val ** abs(x - (L - 1)) for x in range(Nx - 1)], dtype=np.float64)
            ty = np.array([t_perp * (h_val ** (abs(x - (L - 0.5)) - 0.5)) for x in range(Nx)], dtype=np.float64)
            C_k = np.zeros((Ny, L, L), dtype=np.float64)
            for ik, ky in enumerate(ky_vals):
                Hk = np.diag(-2.0 * ty * math.cos(float(ky)))
                ix = np.arange(Nx - 1)
                Hk[ix, ix + 1] = -tx
                Hk[ix + 1, ix] = -tx
                evk, veck = np.linalg.eigh(Hk)
                occ = (evk < 0.0).astype(np.float64)
                occ[np.abs(evk) < 1e-13] = 0.5
                C_k[ik] = (veck[:L, :] * occ[None, :]) @ veck[:L, :].T
            C_dy = np.fft.ifft(C_k, axis=0).real
            U_y = r8.reflection_parity_matrix_1d(L)
            n_even = (L + 1) // 2
            n_odd = L // 2
            y_idx = np.arange(L)
            C_4d = C_dy[(y_idx[:, None] - y_idx[None, :]) % Ny]
            C_ye = np.einsum("ai,ijxy,bj->axby", U_y[:, :n_even].T, C_4d, U_y[:, :n_even].T).reshape(n_even * L, n_even * L)
            C_yo = np.einsum("ai,ijxy,bj->axby", U_y[:, n_even:].T, C_4d, U_y[:, n_even:].T).reshape(n_odd * L, n_odd * L)
            se, de = r8.fermion_entropy_from_corr(C_ye, fail_closed=True)
            so, do = r8.fermion_entropy_from_corr(C_yo, fail_closed=True)
            ents2.append(se + so)
            diags2.extend([de.to_dict(), do.to_dict()])
        key2 = f"2d_rainbow_stripes_h{str(h_val).replace('.', 'p')}"
        submodels[key2] = {
            "dimension": 2,
            "h": h_val,
            "Ny": Ny,
            "t_perp": 0.5,
            "sizes": g2,
            "entropies": ents2,
            "entropy_per_area": [s / L for s, L in zip(ents2, g2)],
            "a2": eval_a2(g2, ents2, dimension=2, growth_fn=lambda L: L),
            "precision_summary": _summarize_diag_list(diags2),
        }

    # 50+ digit mpmath spot check on L=32 h=0.5 (FP64 H+ vs 80-digit mpmath QL + 50-digit C_A eigh)
    r_fp = rainbow_1d_half_chain_entropy(32, 0.5, force_mpmath_dps=None)
    r_mp = rainbow_1d_half_chain_entropy(32, 0.5, force_mpmath_dps=80)
    sm_c = fermion_hermitian_entropy_mpmath(r_mp["C_A"], dps=50)
    spot = {
        "family_2_1d_rainbow_h0p5_L32": {
            "L": 32,
            "h": 0.5,
            "dps": 80,
            "S_fp64_Hplus": r_fp["entropy"],
            "S_mp_ql_and_C": sm_c,
            "rel_diff": abs(r_fp["entropy"] - sm_c) / max(abs(sm_c), 1e-300),
        }
    }

    out = {
        "hypothesis_mapping": FAMILY_HYPOTHESIS_MAP["family_2_rainbow_chain"],
        "submodels": submodels,
        "naive_fp64_eigh_cliff_report": naive_failure_record,
        "primary_verdict": submodels["1d_rainbow_h0p5"]["a2"]["verdict"],
        "primary_empirical_label": submodels["1d_rainbow_h0p5"]["a2"]["empirical_label"],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return out, spot


# =============================================================================
# 6. FAMILY #3: 1D RANDOM-COUPLING XX / FREE FERMIONS + DISORDERED BOSONS
# =============================================================================


def run_family3_random_coupling(*, smoke: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    import mpmath as mp
    import numpy as np

    t0 = time.perf_counter()
    N = 256 if smoke else 1024
    g1 = [8, 12, 16, 24, 32, 48, 64] if smoke else list(GRID_1D_RANDOM_N1024)
    n_seeds = 10 if smoke else N_REALIZATIONS_RANDOM_XX
    submodels: dict[str, Any] = {}
    M = N // 2
    a_idx = np.arange(M)

    quenched_shift_audit: dict[str, Any] = {}

    n_shifts = 8 if smoke else 16
    shifts = [k * (M // n_shifts) for k in range(n_shifts)]
    chord_fn = lambda L_val: math.log((float(N) / math.pi) * math.sin(math.pi * float(L_val) / float(N)))

    for delta in (1, 2, 4):
        mat = np.zeros((n_seeds, len(g1)), dtype=np.float64)
        err_mat = np.zeros((n_seeds, len(g1)), dtype=np.float64)
        diags: list[dict[str, Any]] = []
        tiny_sv_counts: list[int] = []
        cliff_events: list[dict[str, Any]] = []
        for si in range(n_seeds):
            rng = np.random.default_rng(SEED_BASE_RANDOM_XX + si)
            t_bond = rng.random(N) ** delta
            B = np.zeros((M, M), dtype=np.float64)
            B[a_idx, a_idx] = -t_bond[2 * a_idx]
            B[a_idx, (a_idx - 1) % M] = -t_bond[(2 * a_idx - 1) % N]
            U, sig, Vt = np.linalg.svd(B)
            tiny_sv_counts.append(int(np.sum(sig < 1e-14)))
            W = U @ Vt
            for li, L in enumerate(g1):
                h_l = L // 2
                s_acc = 0.0
                e_acc = 0.0
                for sh in shifts:
                    idx_sh = (sh + np.arange(h_l)) % M
                    W_s = W[np.ix_(idx_sh, idx_sh)]
                    # Exact identity: eigs of C_sub = 0.5 I + 0.5 [[0, -W_s], [-W_s^T, 0]] are (1 +/- sv(W_s))/2
                    sv = np.linalg.svd(W_s, compute_uv=False)
                    raw_eigs = np.concatenate([0.5 * (1.0 - sv), 0.5 * (1.0 + sv)])
                    lam = 0.5 * (1.0 - np.clip(sv, 0.0, 1.0))
                    pos = lam > 0.0
                    s_blk = 2.0 * float(
                        np.sum(-lam[pos] * np.log(lam[pos]) - (1.0 - lam[pos]) * np.log1p(-lam[pos]))
                    )
                    d_blk = r8.check_fermion_fp64_guard(
                        matrix_dim=L,
                        entropy=s_blk,
                        raw_eigenvalues=raw_eigs.tolist(),
                        fail_closed=False,
                    )
                    if d_blk.max_boundary_violation > r8.DEFAULT_FERMION_MAX_BOUNDARY_VIOL:
                        raise r8.PrecisionCliffError(
                            f"Random XX hard spectrum violation delta={delta} seed={SEED_BASE_RANDOM_XX + si} L={L}"
                        )
                    if not d_blk.safe:
                        cliff_events.append(
                            {
                                "seed": SEED_BASE_RANDOM_XX + si,
                                "shift": int(2 * sh),
                                "L": int(L),
                                "S_fp64": s_blk,
                                "est_abs_err": d_blk.estimated_abs_err,
                                "est_rel_err": d_blk.estimated_rel_err,
                            }
                        )
                    s_acc += s_blk
                    e_acc += d_blk.estimated_abs_err
                    if si < 2 and sh == 0:
                        diags.append(d_blk.to_dict())
                mat[si, li] = s_acc / float(n_shifts)
                err_mat[si, li] = e_acc / float(n_shifts)
            # Record quenched shift-violation witness on seed 20270200, delta=2, L=32
            if delta == 2 and si == 0:
                L_sh = 32
                half_sh = L_sh // 2
                step_p = max(1, (M - half_sh) // 4)
                shift_vals = []
                for k_sh in range(5):
                    start_pair = k_sh * step_p
                    C_s = np.zeros((L_sh, L_sh), dtype=np.float64)
                    np.fill_diagonal(C_s, 0.5)
                    W_s = W[start_pair : start_pair + half_sh, start_pair : start_pair + half_sh]
                    C_s[:half_sh, half_sh:] = -0.5 * W_s
                    C_s[half_sh:, :half_sh] = -0.5 * W_s.T
                    sv_s, _ = r8.fermion_entropy_from_corr(C_s, fail_closed=False)
                    shift_vals.append({"start_site": 2 * start_pair, "L": L_sh, "S": sv_s})
                quenched_shift_audit = {
                    "seed": SEED_BASE_RANDOM_XX,
                    "delta": 2,
                    "shifted_blocks": shift_vals,
                    "max_shift_diff": max(x["S"] for x in shift_vals) - min(x["S"] for x in shift_vals),
                }

        # Fail-closed ensemble-aggregate precision guard at every block size L
        agg_rel_errs = [
            float(err_mat[:, li].sum()) / max(float(mat[:, li].sum()), 1e-15) for li in range(len(g1))
        ]
        max_agg_rel_err = max(agg_rel_errs)
        if max_agg_rel_err > r8.DEFAULT_MAX_REL_ERR:
            raise r8.PrecisionCliffError(
                f"Random XX ensemble-aggregate rel_err={max_agg_rel_err:.3e} exceeds 1e-8 (delta={delta})"
            )

        mean_s = mat.mean(axis=0).tolist()
        sem_s = (mat.std(axis=0, ddof=1) / math.sqrt(n_seeds)).tolist()
        mean_tiny_sv = float(np.mean(tiny_sv_counts))
        submodels[f"1d_random_xx_delta{delta}"] = {
            "dimension": 1,
            "chain_length_N": N,
            "delta": delta,
            "n_realizations": n_seeds,
            "n_spatial_shifts_per_ring": n_shifts,
            "seed_range": [SEED_BASE_RANDOM_XX, SEED_BASE_RANDOM_XX + n_seeds - 1],
            "sizes": g1,
            "entropies_mean": mean_s,
            "entropies_sem": sem_s,
            "random_singlet_theory_c_eff": math.log(2.0) / 3.0,
            "clean_cft_c_eff": 1.0 / 3.0,
            "mean_singular_values_below_1e14": mean_tiny_sv,
            "fp64_nullspace_mixing_warning": mean_tiny_sv > 2.0,
            "single_realization_tiny_S_cliff_count": len(cliff_events),
            "single_realization_cliff_samples": cliff_events[:5],
            "ensemble_max_agg_est_rel_err": max_agg_rel_err,
            "a2": eval_a2(g1, mean_s, dimension=1, growth_fn=math.log),
            "a2_chord": eval_a2(g1, mean_s, dimension=1, growth_fn=chord_fn),
            "precision_summary": _summarize_diag_list(diags),
        }

    # Disordered 1D gapped bosons contrast (Anderson localized -> area law!)
    Nb = 256 if smoke else 512
    gb = [8, 12, 16, 24, 32, 48, 64] if smoke else [8, 12, 16, 24, 32, 48, 64, 96, 128]
    nb_seeds = 8 if smoke else 30
    mat_b = np.zeros((nb_seeds, len(gb)), dtype=np.float64)
    err_b = np.zeros((nb_seeds, len(gb)), dtype=np.float64)
    diags_b: list[dict[str, Any]] = []
    boson_cliff_count = 0
    jb = np.arange(Nb)
    for si in range(nb_seeds):
        rng = np.random.default_rng(SEED_BASE_RANDOM_XX + si)
        J_b = rng.random(Nb) ** 2
        K = np.zeros((Nb, Nb), dtype=np.float64)
        K[jb, jb] = 0.1 * 0.1 + J_b + np.roll(J_b, 1)
        K[jb, (jb + 1) % Nb] = -J_b
        K[(jb + 1) % Nb, jb] = -J_b
        evk, veck = np.linalg.eigh(K)
        om = np.sqrt(evk)
        X = (veck * (0.5 / om)[None, :]) @ veck.T
        P = (veck * (0.5 * om)[None, :]) @ veck.T
        for li, L in enumerate(gb):
            sb, db = r8.boson_entropy_from_xp(X[:L, :L], P[:L, :L], fail_closed=False)
            if db.max_boundary_violation > r8.DEFAULT_BOSON_MAX_SYMPL_VIOL or max(db.cond_primary, db.cond_secondary) > r8.DEFAULT_BOSON_MAX_COND:
                raise r8.PrecisionCliffError(
                    f"Disordered boson hard precision violation seed={SEED_BASE_RANDOM_XX + si} L={L}"
                )
            if not db.safe:
                boson_cliff_count += 1
            mat_b[si, li] = sb
            err_b[si, li] = db.estimated_abs_err
            if si < 3:
                diags_b.append(db.to_dict())
    max_agg_b_err = max(
        float(err_b[:, li].sum()) / max(float(mat_b[:, li].sum()), 1e-15) for li in range(len(gb))
    )
    if max_agg_b_err > r8.DEFAULT_MAX_REL_ERR:
        raise r8.PrecisionCliffError(f"Disordered boson ensemble rel_err={max_agg_b_err:.3e} exceeds 1e-8")
    mean_b = mat_b.mean(axis=0).tolist()
    submodels["1d_disordered_boson_delta2_m0p1"] = {
        "dimension": 1,
        "chain_length_N": Nb,
        "delta": 2,
        "mass": 0.1,
        "n_realizations": nb_seeds,
        "sizes": gb,
        "entropies_mean": mean_b,
        "single_realization_tiny_S_cliff_count": boson_cliff_count,
        "ensemble_max_agg_est_rel_err": max_agg_b_err,
        "a2": eval_a2(gb, mean_b, dimension=1, growth_fn=math.log),
        "precision_summary": _summarize_diag_list(diags_b),
        "note": "Gapped disordered 1D harmonic bosons Anderson-localize and obey the area law.",
    }

    # 50-digit mpmath spot check on N=64, delta=4, L=16 (seed 20270205)
    N_sp, L_sp = 64, 16
    rng_sp = np.random.default_rng(SEED_BASE_RANDOM_XX + 5)
    t_sp = rng_sp.random(N_sp) ** 4
    M_sp = N_sp // 2
    B_sp = np.zeros((M_sp, M_sp), dtype=np.float64)
    a_sp = np.arange(M_sp)
    B_sp[a_sp, a_sp] = -t_sp[2 * a_sp]
    B_sp[a_sp, (a_sp - 1) % M_sp] = -t_sp[(2 * a_sp - 1) % N_sp]
    U_sp, _, Vt_sp = np.linalg.svd(B_sp)
    W_sp = U_sp @ Vt_sp
    C_sp = np.zeros((L_sp, L_sp), dtype=np.float64)
    np.fill_diagonal(C_sp, 0.5)
    C_sp[: L_sp // 2, L_sp // 2 :] = -0.5 * W_sp[: L_sp // 2, : L_sp // 2]
    C_sp[L_sp // 2 :, : L_sp // 2] = -0.5 * W_sp[: L_sp // 2, : L_sp // 2].T
    sf_sp, _ = r8.fermion_entropy_from_corr(C_sp, fail_closed=False)
    with mp.workdps(60):
        H_mp = mp.zeros(N_sp, N_sp)
        for idx in range(N_sp):
            nxt = (idx + 1) % N_sp
            val = -mp.mpf(float(t_sp[idx]))
            H_mp[idx, nxt] = val
            H_mp[nxt, idx] = val
        _, vec_m = mp.eigh(H_mp)
        C_mp = [[mp.mpf("0")] * L_sp for _ in range(L_sp)]
        for k in range(N_sp // 2):
            for r_i in range(L_sp):
                vr = vec_m[r_i, k]
                for c_i in range(L_sp):
                    C_mp[r_i][c_i] += vr * vec_m[c_i, k]
        sm_sp = float(r8.fermion_entropy_from_corr_mpmath(C_mp, dps=50))
    spot = {
        "family_3_random_xx_delta4_N64_L16": {
            "N": N_sp,
            "L": L_sp,
            "delta": 4,
            "seed": SEED_BASE_RANDOM_XX + 5,
            "dps": 50,
            "S_fp64_svd": sf_sp,
            "S_mp50": sm_sp,
            "rel_diff": abs(sf_sp - sm_sp) / max(abs(sm_sp), 1e-300),
        }
    }

    out = {
        "hypothesis_mapping": FAMILY_HYPOTHESIS_MAP["family_3_random_coupling"],
        "submodels": submodels,
        "quenched_shift_violation_witness": quenched_shift_audit,
        "primary_verdict": submodels["1d_random_xx_delta2"]["a2_chord"]["verdict"],
        "primary_empirical_label": submodels["1d_random_xx_delta2"]["a2_chord"]["empirical_label"],
        "plain_lnL_verdict": submodels["1d_random_xx_delta2"]["a2"]["verdict"],
        "plain_lnL_empirical_label": submodels["1d_random_xx_delta2"]["a2"]["empirical_label"],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return out, spot


# =============================================================================
# 7. FAMILY #4: 1D & 2D POWER-LAW LONG-RANGE COUPLINGS r^(-alpha)
# =============================================================================


def run_family4_long_range(*, smoke: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    import mpmath as mp
    import numpy as np

    t0 = time.perf_counter()
    N1 = 1024
    g1 = [8, 12, 16, 20, 24, 32, 48, 64] if smoke else list(GRID_1D_FERMION_N1024)
    N2 = 64 if smoke else 96
    g2 = [3, 4, 5, 6, 7, 8, 10, 12] if smoke else list(GRID_2D_BOX_24)
    alphas_table4 = (1.2, 1.5, 2.0, 2.5, 3.0, 4.0)
    submodels: dict[str, Any] = {}

    # 4a: 1D gapped long-range Kitaev pairing fermions (mu=3.0, N=4096) -> clean alpha_c = 1.0 crossover!
    Nk = 2048 if smoke else 4096
    kk = 2.0 * math.pi * np.fft.fftfreq(Nk)
    idx_pos_k = np.arange(1, Nk // 2)
    kitaev_sweep: dict[str, Any] = {}
    g_r_spot = None
    for alpha in (0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0):
        sin_tab = np.zeros(Nk, dtype=np.float64)
        sin_tab[idx_pos_k] = idx_pos_k ** (-alpha)
        sin_tab[Nk - idx_pos_k] = -(idx_pos_k ** (-alpha))
        hy = -np.fft.fft(sin_tab).imag
        hz = -2.0 * np.cos(kk) - 3.0
        E = np.hypot(hz, hy)
        g_r = np.fft.ifft((hz + 1j * hy) / E).real
        if abs(alpha - 0.5) < 1e-12:
            g_r_spot = g_r
        ents = []
        diags = []
        for L in g1:
            idx = np.arange(L)
            G = g_r[(idx[:, None] - idx[None, :]) % Nk]
            # Construct equivalent 2L x 2L Majorana -> L x L correlation matrix eigenvalues via SVD of G
            sv = np.linalg.svd(G, compute_uv=False)
            lam = 0.5 * (1.0 - np.clip(sv, 0.0, 1.0))
            pos = lam > 0.0
            s_val = float(np.sum(-lam[pos] * np.log(lam[pos]) - (1.0 - lam[pos]) * np.log1p(-lam[pos])))
            d_val = r8.check_fermion_fp64_guard(
                matrix_dim=L, entropy=s_val, raw_eigenvalues=(0.5 * (1.0 - sv)).tolist(), fail_closed=False
            )
            ents.append(s_val)
            diags.append(d_val.to_dict())
        a2_ln = eval_a2(
            g1, ents, dimension=1, growth_fn=math.log, growth_exponent_pre_registered=True
        )
        kitaev_sweep[f"alpha_{str(alpha).replace('.', 'p')}"] = {
            "alpha": alpha,
            "entropies": ents,
            "a2_ln_L": a2_ln,
            "precision_summary": _summarize_diag_list(diags),
        }
    submodels["1d_gapped_kitaev_mu3_N4096"] = {
        "dimension": 1,
        "N": Nk,
        "mu": 3.0,
        "sizes": g1,
        "crossover_alpha_c": 1.0,
        "alpha_sweep": kitaev_sweep,
    }

    # 4b: 1D power-law hopping free fermions t(r)=|r|^(-alpha) (exact Table 4 spec)
    idx_pos_1 = np.arange(1, N1 // 2)
    hop1_sweep: dict[str, Any] = {}
    for alpha in alphas_table4:
        t_arr = np.zeros(N1, dtype=np.float64)
        t_arr[idx_pos_1] = idx_pos_1 ** (-alpha)
        t_arr[N1 - idx_pos_1] = idx_pos_1 ** (-alpha)
        t_arr[N1 // 2] = (N1 // 2) ** (-alpha)
        eps = -np.fft.fft(t_arr).real
        order = np.argsort(eps)
        occ = np.zeros(N1, dtype=np.float64)
        occ[order[: N1 // 2]] = 1.0
        c_tab = np.fft.ifft(occ).real
        ents, diags = [], []
        for L in g1:
            res = r8.fermion_box_entropy(c_tab[:L], (L,), fail_closed=True)
            ents.append(res["entropy"])
            diags.extend(res["diagnostics"])
        hop1_sweep[f"alpha_{str(alpha).replace('.', 'p')}"] = {
            "alpha": alpha,
            "entropies": ents,
            "a2_ln_L": eval_a2(g1, ents, dimension=1, growth_fn=math.log),
            "precision_summary": _summarize_diag_list(diags),
        }
    submodels["1d_hopping_fermions_table4"] = {
        "dimension": 1,
        "N": N1,
        "sizes": g1,
        "alpha_sweep": hop1_sweep,
        "note": "Single-band monotone eps(k) at half-filling gives identical Fermi sea |k|<=pi/2 for all alpha > 0.",
    }

    # 4c: 1D gapped long-range harmonic bosons K(r)=-|r|^(-alpha), m=0.1 (exact Table 4 spec)
    bos1_sweep: dict[str, Any] = {}
    for alpha in alphas_table4:
        j_arr = np.zeros(N1, dtype=np.float64)
        j_arr[idx_pos_1] = idx_pos_1 ** (-alpha)
        j_arr[N1 - idx_pos_1] = idx_pos_1 ** (-alpha)
        j_arr[N1 // 2] = (N1 // 2) ** (-alpha)
        j_hat = np.fft.fft(j_arr).real
        w2 = 0.1 * 0.1 + (j_hat[0] - j_hat)
        omega = np.sqrt(w2)
        x_tab = np.fft.ifft(0.5 / omega).real
        p_tab = np.fft.ifft(0.5 * omega).real
        ents, diags = [], []
        for L in g1:
            res = r8.boson_box_entropy(1, (L,), mass=0.1, correlator_tables=(x_tab[:L], p_tab[:L]), fail_closed=True)
            ents.append(res["entropy"])
            diags.extend(res["diagnostics"])
        bos1_sweep[f"alpha_{str(alpha).replace('.', 'p')}"] = {
            "alpha": alpha,
            "entropies": ents,
            "a2_ln_L": eval_a2(g1, ents, dimension=1, growth_fn=math.log),
            "precision_summary": _summarize_diag_list(diags),
        }
    submodels["1d_gapped_bosons_m0p1_table4"] = {
        "dimension": 1,
        "N": N1,
        "mass": 0.1,
        "sizes": g1,
        "alpha_sweep": bos1_sweep,
        "note": "Gapped 1D bosons with m=0.1 and alpha > 1 obey the area law (no break seen).",
    }

    # 4d & 4e: 2D power-law hopping fermions & 2D gapped bosons (exact Table 4 specs)
    ax = np.minimum(np.arange(N2), N2 - np.arange(N2)).astype(np.float64)
    dist2 = np.hypot(ax[:, None], ax[None, :])
    nz = dist2 > 0.0
    hop2_sweep: dict[str, Any] = {}
    bos2_sweep: dict[str, Any] = {}
    for alpha in alphas_table4:
        # 2D hopping fermions
        t_arr = np.zeros((N2, N2), dtype=np.float64)
        t_arr[nz] = dist2[nz] ** (-alpha)
        eps2 = -np.fft.fft2(t_arr).real
        med = float(np.median(eps2))
        occ2 = np.where(eps2 < med - 1e-12, 1.0, np.where(eps2 > med + 1e-12, 0.0, 0.5))
        c2_tab = np.fft.ifft2(occ2).real
        ents_f, diags_f = [], []
        for L in g2:
            res = r8.fermion_box_entropy(c2_tab[:L, :L], (L, L), use_symmetry=True, use_axis_degeneracy=True, fail_closed=True)
            ents_f.append(res["entropy"])
            diags_f.extend(res["diagnostics"])
        hop2_sweep[f"alpha_{str(alpha).replace('.', 'p')}"] = {
            "alpha": alpha,
            "entropies": ents_f,
            "a2_ln_L": eval_a2(g2, ents_f, dimension=2, growth_fn=math.log),
            "a2_ln_L_sub": eval_a2(
                g2, ents_f, dimension=2, growth_fn=math.log, include_subleading_inv_l=True
            ),
            "precision_summary": _summarize_diag_list(diags_f),
        }

        # 2D gapped bosons m=0.1
        j_hat2 = np.fft.fft2(t_arr).real
        w2_2 = 0.1 * 0.1 + (j_hat2[0, 0] - j_hat2)
        om2 = np.sqrt(w2_2)
        x2_tab = np.fft.ifft2(0.5 / om2).real
        p2_tab = np.fft.ifft2(0.5 * om2).real
        ents_b, diags_b = [], []
        for L in g2:
            res = r8.boson_box_entropy(2, (L, L), mass=0.1, correlator_tables=(x2_tab[:L, :L], p2_tab[:L, :L]), fail_closed=True)
            ents_b.append(res["entropy"])
            diags_b.extend(res["diagnostics"])
        bos2_sweep[f"alpha_{str(alpha).replace('.', 'p')}"] = {
            "alpha": alpha,
            "entropies": ents_b,
            "a2_ln_L": eval_a2(g2, ents_b, dimension=2, growth_fn=math.log),
            "a2_linear_L": eval_a2(g2, ents_b, dimension=2, growth_fn=lambda L: L),
            "precision_summary": _summarize_diag_list(diags_b),
        }
    submodels["2d_hopping_fermions_table4"] = {"dimension": 2, "N": [N2, N2], "sizes": g2, "alpha_sweep": hop2_sweep}
    submodels["2d_gapped_bosons_m0p1_table4"] = {
        "dimension": 2,
        "N": [N2, N2],
        "mass": 0.1,
        "sizes": g2,
        "alpha_sweep": bos2_sweep,
        "note": "Unnormalized attractive springs at alpha<=2 stiffen k!=0 modes toward a low-entropy product state; gapped bosons stay area-law across alpha in [1.2, 4.0].",
    }

    # Anti-loophole verification: un-preregistered gamma fails closed
    sample_ents = kitaev_sweep["alpha_0p5"]["entropies"]
    unreg_check = eval_a2(
        g1, sample_ents, dimension=1, growth_fn=math.log, growth_exponent_pre_registered=False
    )

    # 50-digit mpmath spot check on Kitaev alpha=0.5, L=24 (via 24x24 G^T G in mpmath)
    assert g_r_spot is not None
    L_sp = 24
    idx_sp = np.arange(L_sp)
    G_sp = g_r_spot[(idx_sp[:, None] - idx_sp[None, :]) % Nk]
    sv_fp = np.linalg.svd(G_sp, compute_uv=False)
    lam_fp = 0.5 * (1.0 - np.clip(sv_fp, 0.0, 1.0))
    sf_sp = float(np.sum(-lam_fp[lam_fp > 0] * np.log(lam_fp[lam_fp > 0]) - (1.0 - lam_fp[lam_fp > 0]) * np.log1p(-lam_fp[lam_fp > 0])))
    with mp.workdps(50):
        # Singular values of G are sqrt(eigs(G^T G)) — use 2L x 2L skew-Hermitian [[0, iG], [-iG^T, 0]]
        # to avoid squaring condition loss near sigma = 1!
        H_m = mp.zeros(2 * L_sp, 2 * L_sp)
        for i in range(L_sp):
            for j in range(L_sp):
                v = mp.mpf(float(G_sp[i, j]))
                H_m[i, L_sp + j] = mp.mpc(0, v)
                H_m[L_sp + j, i] = mp.mpc(0, -v)
        ev_m, _ = mp.eigh(H_m)
        sm_sp = mp.mpf("0")
        for ev in ev_m[L_sp:]:
            sv_k = min(mp.mpf("1"), max(mp.mpf("0"), ev.real))
            lk = (1 - sv_k) / 2
            if lk > 0 and lk < 1:
                sm_sp += -lk * mp.log(lk) - (1 - lk) * mp.log(1 - lk)
        sm_sp_f = float(sm_sp)
    spot = {
        "family_4_kitaev_alpha0p5_L24": {
            "L": L_sp,
            "alpha": 0.5,
            "dps": 50,
            "S_fp64": sf_sp,
            "S_mp50": sm_sp_f,
            "rel_diff": abs(sf_sp - sm_sp_f) / max(abs(sm_sp_f), 1e-300),
        }
    }

    out = {
        "hypothesis_mapping": FAMILY_HYPOTHESIS_MAP["family_4_long_range"],
        "submodels": submodels,
        "anti_loophole_unregistered_gamma_rejected": not unreg_check["breaks_area_rule"],
        "primary_verdict": kitaev_sweep["alpha_0p5"]["a2_ln_L"]["verdict"],
        "primary_empirical_label": kitaev_sweep["alpha_0p5"]["a2_ln_L"]["empirical_label"],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return out, spot


# =============================================================================
# 8. FAMILY #5: THERMAL (GIBBS) STATES AT FINITE TEMPERATURE T > 0
# =============================================================================


def boson_3d_massless_thermal_correlators(
    max_r: int, temperature: float, *, n_quad: int = 24
) -> tuple[Any, Any, float]:
    """Exact infinite-volume 3D massless thermal boson correlators X_T(r), P_T(r).

    Splits coth(beta*w/2) = 1 + 2 / (exp(beta*w) - 1):
      - Vacuum part from exact Schwinger-Bessel `boson_nd_infinite_correlators(3, max_r, 0)`;
      - Thermal Bose-Einstein part via graded k_mu = pi * u_mu^3 on [0, 1]^3 whose
        Jacobian 27 u_1^2 u_2^2 u_3^2 analytically cancels the 1/k^2 IR singularity!
    Also returns exact thermodynamic entropy density s_th(T).
    """
    import itertools
    import numpy as np

    beta = 1.0 / float(temperature)
    x0, p0 = r8.boson_nd_infinite_correlators(3, max_r, mass=0.0)

    xi, wi = np.polynomial.legendre.leggauss(n_quad)
    u = 0.5 * (xi + 1.0)
    wu = 0.5 * wi
    k_nodes = math.pi * (u ** 3)
    k_weights = 3.0 * (u ** 2) * wu  # integrates (1/pi) int_0^pi dk
    sin2_nodes = 4.0 * (np.sin(0.5 * k_nodes) ** 2)

    r_vals = np.arange(max_r + 1, dtype=np.float64)
    cos_kr = np.cos(r_vals[:, None] * k_nodes[None, :])  # (max_r+1, n_quad)

    # Evaluate thermal weights on the 3D grid (n_quad^3 = 13824 points -> vectorizable!)
    s0 = sin2_nodes[:, None, None]
    s1 = sin2_nodes[None, :, None]
    s2 = sin2_nodes[None, None, :]
    om = np.sqrt(s0 + s1 + s2)
    bw = beta * om
    # Safe Bose-Einstein occupation n_B = 1 / (exp(bw) - 1)
    nb = np.where(bw < 500.0, 1.0 / np.expm1(np.minimum(bw, 500.0)), 0.0)
    w_grid = k_weights[:, None, None] * k_weights[None, :, None] * k_weights[None, None, :]
    # Thermal entropy density s_th = integral [(nb+1) ln(nb+1) - nb ln nb]
    pos = nb > 0.0
    s_dens_grid = np.zeros_like(nb)
    nbp = nb[pos]
    s_dens_grid[pos] = (nbp + 1.0) * np.log1p(nbp) - nbp * np.log(nbp)
    s_th_exact = float(np.sum(w_grid * s_dens_grid))

    dx_grid = w_grid * (nb / om)
    dp_grid = w_grid * (nb * om)
    # Separable tensor contraction with cos_kr along all 3 axes!
    dx_tab = np.einsum("ijk,ai,bj,ck->abc", dx_grid, cos_kr, cos_kr, cos_kr)
    dp_tab = np.einsum("ijk,ai,bj,ck->abc", dp_grid, cos_kr, cos_kr, cos_kr)
    return x0 + dx_tab, p0 + dp_tab, s_th_exact


def run_family5_thermal(*, smoke: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np

    t0 = time.perf_counter()
    g1 = [8, 12, 16, 20, 24, 32] if smoke else list(GRID_1D_FERMION_N1024)
    g2 = [4, 6, 8, 10, 12, 16] if smoke else list(GRID_2D_THERMAL_32)
    g3 = [3, 4, 5, 6, 7, 8] if smoke else list(GRID_3D_BOX_16)
    temps = (0.5, 1.0) if smoke else (0.2, 0.5, 1.0, 2.0)
    submodels: dict[str, Any] = {}

    # 3D gapped bosons (m=1.0), 3D massless bosons (m=0.0), 3D fermions (mu=0.0)
    N3 = 32 if smoke else 64
    k3 = 2.0 * math.pi * np.fft.fftfreq(N3)
    kx, ky, kz = np.meshgrid(k3, k3, k3, indexing="ij")
    eps3 = -2.0 * (np.cos(kx) + np.cos(ky) + np.cos(kz))
    om3_m1 = np.sqrt(1.0 + 4.0 * (np.sin(0.5 * kx) ** 2 + np.sin(0.5 * ky) ** 2 + np.sin(0.5 * kz) ** 2))

    x3_spot, p3_spot = None, None
    for T in temps:
        t_lbl = str(T).replace(".", "p")
        beta = 1.0 / T

        # 3D gapped boson m=1.0
        b3 = r8.boson_finite_periodic_correlators((N3, N3, N3), mass=1.0, beta=beta)
        bw = beta * om3_m1
        nb = np.where(bw < 500.0, 1.0 / np.expm1(np.minimum(bw, 500.0)), 0.0)
        s_th_b = float(np.mean(np.where(nb > 0, (nb + 1.0) * np.log1p(nb) - nb * np.log(np.maximum(nb, 1e-300)), 0.0)))
        ents, diags = [], []
        for L in g3:
            res = r8.boson_box_entropy(
                3, (L, L, L), mass=1.0, correlator_tables=(b3["X"][:L, :L, :L], b3["P"][:L, :L, :L]), fail_closed=True
            )
            ents.append(res["entropy"])
            diags.extend(res["diagnostics"])
        submodels[f"3d_boson_m1p0_T{t_lbl}"] = {
            "dimension": 3,
            "mass": 1.0,
            "temperature": T,
            "sizes": g3,
            "entropies": ents,
            "exact_s_th": s_th_b,
            "a2": eval_a2(g3, ents, dimension=3, growth_fn=lambda L: L),
            "precision_summary": _summarize_diag_list(diags),
        }

        # 3D massless boson m=0.0 (exact infinite-volume!)
        x3_0, p3_0, s_th_0 = boson_3d_massless_thermal_correlators(max(g3) - 1, T, n_quad=20 if smoke else 28)
        if abs(T - 1.0) < 1e-12:
            x3_spot, p3_spot = x3_0, p3_0
        ents0, diags0 = [], []
        for L in g3:
            res = r8.boson_box_entropy(
                3, (L, L, L), mass=0.0, correlator_tables=(x3_0[:L, :L, :L], p3_0[:L, :L, :L]), fail_closed=True
            )
            ents0.append(res["entropy"])
            diags0.extend(res["diagnostics"])
        submodels[f"3d_boson_m0p0_T{t_lbl}"] = {
            "dimension": 3,
            "mass": 0.0,
            "temperature": T,
            "sizes": g3,
            "entropies": ents0,
            "exact_s_th": s_th_0,
            "a2": eval_a2(g3, ents0, dimension=3, growth_fn=lambda L: L),
            "precision_summary": _summarize_diag_list(diags0),
        }

        # 3D thermal fermion mu=0.0
        nf3 = 1.0 / (1.0 + np.exp(np.clip(beta * eps3, -700.0, 700.0)))
        c3 = np.fft.ifftn(nf3).real
        s_th_f = float(np.mean(np.where((nf3 > 0) & (nf3 < 1), -nf3 * np.log(np.maximum(nf3, 1e-300)) - (1.0 - nf3) * np.log1p(-np.minimum(nf3, 1.0 - 1e-16)), 0.0)))
        entsf, diagsf = [], []
        for L in g3:
            res = r8.fermion_box_entropy(c3[:L, :L, :L], (L, L, L), fail_closed=True)
            entsf.append(res["entropy"])
            diagsf.extend(res["diagnostics"])
        submodels[f"3d_fermion_mu0_T{t_lbl}"] = {
            "dimension": 3,
            "mu": 0.0,
            "temperature": T,
            "sizes": g3,
            "entropies": entsf,
            "exact_s_th": s_th_f,
            "a2": eval_a2(g3, entsf, dimension=3, growth_fn=lambda L: L),
            "precision_summary": _summarize_diag_list(diagsf),
        }

    # 1D & 2D thermal representative runs (T = 0.5, 1.0)
    N2 = 64 if smoke else 128
    k2 = 2.0 * math.pi * np.fft.fftfreq(N2)
    kx2, ky2 = np.meshgrid(k2, k2, indexing="ij")
    eps2 = -2.0 * (np.cos(kx2) + np.cos(ky2))
    N1 = 512 if smoke else 1024
    k1 = 2.0 * math.pi * np.fft.fftfreq(N1)
    eps1 = -2.0 * np.cos(k1)
    for T in (0.5, 1.0):
        t_lbl = str(T).replace(".", "p")
        beta = 1.0 / T
        # 1D gapped boson m=1.0 (infinite chain)
        x1, p1 = r8.boson_1d_infinite_correlators(max(g1) - 1, 1.0, beta=beta)
        ents1b, diags1b = [], []
        for L in g1:
            res = r8.boson_box_entropy(1, (L,), mass=1.0, correlator_tables=(x1[:L], p1[:L]), fail_closed=True)
            ents1b.append(res["entropy"])
            diags1b.extend(res["diagnostics"])
        submodels[f"1d_boson_m1p0_T{t_lbl}"] = {
            "dimension": 1,
            "mass": 1.0,
            "temperature": T,
            "sizes": g1,
            "entropies": ents1b,
            "a2": eval_a2(g1, ents1b, dimension=1, growth_fn=lambda L: L),
            "precision_summary": _summarize_diag_list(diags1b),
        }
        # 1D fermion
        nf1 = 1.0 / (1.0 + np.exp(np.clip(beta * eps1, -700.0, 700.0)))
        c1 = np.fft.ifft(nf1).real
        ents1f, diags1f = [], []
        for L in g1:
            res = r8.fermion_box_entropy(c1[:L], (L,), fail_closed=True)
            ents1f.append(res["entropy"])
            diags1f.extend(res["diagnostics"])
        submodels[f"1d_fermion_mu0_T{t_lbl}"] = {
            "dimension": 1,
            "mu": 0.0,
            "temperature": T,
            "sizes": g1,
            "entropies": ents1f,
            "a2": eval_a2(g1, ents1f, dimension=1, growth_fn=lambda L: L),
            "precision_summary": _summarize_diag_list(diags1f),
        }
        # 2D gapped boson m=1.0 & 2D fermion
        b2 = r8.boson_finite_periodic_correlators((N2, N2), mass=1.0, beta=beta)
        ents2b, diags2b = [], []
        for L in g2:
            res = r8.boson_box_entropy(2, (L, L), mass=1.0, correlator_tables=(b2["X"][:L, :L], b2["P"][:L, :L]), fail_closed=True)
            ents2b.append(res["entropy"])
            diags2b.extend(res["diagnostics"])
        submodels[f"2d_boson_m1p0_T{t_lbl}"] = {
            "dimension": 2,
            "mass": 1.0,
            "temperature": T,
            "sizes": g2,
            "entropies": ents2b,
            "a2": eval_a2(g2, ents2b, dimension=2, growth_fn=lambda L: L),
            "precision_summary": _summarize_diag_list(diags2b),
        }
        nf2 = 1.0 / (1.0 + np.exp(np.clip(beta * eps2, -700.0, 700.0)))
        c2 = np.fft.ifft2(nf2).real
        ents2f, diags2f = [], []
        for L in g2:
            res = r8.fermion_box_entropy(c2[:L, :L], (L, L), fail_closed=True)
            ents2f.append(res["entropy"])
            diags2f.extend(res["diagnostics"])
        submodels[f"2d_fermion_mu0_T{t_lbl}"] = {
            "dimension": 2,
            "mu": 0.0,
            "temperature": T,
            "sizes": g2,
            "entropies": ents2f,
            "a2": eval_a2(g2, ents2f, dimension=2, growth_fn=lambda L: L),
            "precision_summary": _summarize_diag_list(diags2f),
        }

    # 50-digit mpmath spot check on 3D massless thermal boson T=1.0, L=6
    assert x3_spot is not None and p3_spot is not None
    sf, sm, rel = _boson_box_mpmath_spot(x3_spot[:6, :6, :6], p3_spot[:6, :6, :6], (6, 6, 6), dps=50)
    spot = {
        "family_5_3d_thermal_massless_boson_T1_L6": {
            "L": 6,
            "T": 1.0,
            "dps": 50,
            "S_fp64": sf,
            "S_mp50": sm,
            "rel_diff": rel,
        }
    }

    out = {
        "hypothesis_mapping": FAMILY_HYPOTHESIS_MAP["family_5_thermal_states"],
        "submodels": submodels,
        "primary_verdict": submodels["3d_boson_m0p0_T1p0"]["a2"]["verdict"],
        "primary_empirical_label": submodels["3d_boson_m0p0_T1p0"]["a2"]["empirical_label"],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return out, spot


# =============================================================================
# 9. FAMILY #6: 1D & 2D GLOBAL QUENCH AT t > 0
# =============================================================================


def fermion_staggered_quench_submatrix(
    lattice_shape: Sequence[int],
    box_shape: Sequence[int],
    delta0: float,
    delta1: float,
    quench_time: float,
) -> Any:
    """Exact post-quench free-fermion correlation matrix C_A(t) for a staggered-gap quench.

    Quenches H(delta0) -> H(delta1) where H(delta) = -sum_{<i,j>} c_i^dag c_j +
    delta * sum_x (-1)^(sum x_mu) c_x^dag c_x on an even-sided periodic torus.
    Uses exact O(N log N) Bloch precession in (k, k+Q) space (verified to ~1e-15
    against explicit real-space `fermion_quadratic_hamiltonian_correlator`).
    """
    import numpy as np

    dims = tuple(int(n) for n in lattice_shape)
    if any(n % 2 != 0 for n in dims):
        raise ValueError(f"Staggered-gap quench requires even lattice sides, got {dims}")
    k_axes = [2.0 * math.pi * np.fft.fftfreq(n) for n in dims]
    k_grids = np.meshgrid(*k_axes, indexing="ij")
    eps = np.zeros(dims, dtype=np.float64)
    for kg in k_grids:
        eps += -2.0 * np.cos(kg)
    E0 = np.hypot(eps, delta0)
    E1 = np.hypot(eps, delta1)
    dot = (delta0 * delta1 + eps * eps) / (E0 * E1)
    c2 = np.cos(2.0 * E1 * float(quench_time))
    s2 = np.sin(2.0 * E1 * float(quench_time))
    nx = dot * (delta1 / E1) + (delta0 / E0 - dot * (delta1 / E1)) * c2
    nz = dot * (eps / E1) + (eps / E0 - dot * (eps / E1)) * c2
    ny = -(eps * (delta0 - delta1) / (E0 * E1)) * s2

    f_diag = np.fft.ifftn(0.5 * (1.0 - nz))
    f_off = np.conj(np.fft.ifftn(-0.5 * (nx + 1j * ny)))

    sites = r8.box_sites(box_shape)
    coords = np.asarray(sites, dtype=np.int64)
    dim = len(dims)
    diffs = coords[:, None, :] - coords[None, :, :]
    idx = tuple(diffs[..., mu] % dims[mu] for mu in range(dim))
    par_y = np.where((np.sum(coords, axis=1) % 2) == 0, 1.0, -1.0)
    return f_diag[idx] + par_y[None, :] * f_off[idx]


def _boson_quench_box_entropy(
    cor: Mapping[str, Any],
    shape: Sequence[int],
    *,
    fail_closed: bool = True,
) -> tuple[float, list[dict[str, Any]]]:
    """Exact parity-block general-covariance entropy for a d-D isotropic bosonic quench box."""
    import numpy as np

    dims = tuple(int(L) for L in shape)
    dim = len(dims)
    is_cube = all(L == dims[0] for L in dims)
    sectors = r8._cube_parity_classes(dim) if is_cube else [
        (par, 1) for par in __import__("itertools").product((1, -1), repeat=dim)
    ]
    sl = tuple(slice(0, L) for L in dims)
    x_tab = cor["X"][sl]
    p_tab = cor["P"][sl]
    r_tab = cor["R"][sl]
    tot = 0.0
    diags: list[dict[str, Any]] = []
    for par, mult in sectors:
        xb = r8.assemble_box_parity_block(x_tab, dims, par)
        pb = r8.assemble_box_parity_block(p_tab, dims, par)
        rb = r8.assemble_box_parity_block(r_tab, dims, par)
        gam = np.block([[xb, rb], [rb, pb]])
        sb, db = r8.boson_entropy_from_general_cov(gam, fail_closed=fail_closed)
        tot += mult * sb
        d_dict = db.to_dict()
        d_dict["parity"] = list(par)
        d_dict["multiplicity"] = mult
        diags.append(d_dict)
    return tot, diags


def run_family6_quench(*, smoke: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np

    t0 = time.perf_counter()
    g1 = [6, 8, 12, 16, 20, 24, 32] if smoke else list(GRID_1D_QUENCH_EXCITED)
    g2 = [3, 4, 5, 6, 7, 8, 10, 12] if smoke else list(GRID_2D_BOX_16)
    N1 = 512
    N2 = 128  # eliminates wrap-around at t = 2 L_max / v_max
    submodels: dict[str, Any] = {}

    ks = np.linspace(0.0, math.pi, 10000)
    v_max_b = float(np.max(np.abs(np.sin(ks) / np.sqrt(0.5**2 + 4.0 * np.sin(0.5 * ks) ** 2))))
    # Staggered fermion dispersion E1(k) = sqrt(4 cos^2(k) + delta1^2), |dE1/dk| = |2 sin(2k)| / E1(k)
    v_max_f = float(np.max(np.abs(2.0 * np.sin(2.0 * ks) / np.hypot(2.0 * np.cos(ks), 0.2))))

    # 1D Boson Quench (m0=4.0 -> m1=0.5)
    gam_spot = None
    for t_label, t_fn in (
        ("t_L_over_2v", lambda L: L / (2.0 * v_max_b)),
        ("t_2L_over_v", lambda L: 2.0 * L / v_max_b),
    ):
        ents, diags = [], []
        for L in g1:
            cor = r8.boson_finite_periodic_correlators((N1,), mass=0.5, quench={"mass_0": 4.0, "time": t_fn(L)})
            s_val, d_list = _boson_quench_box_entropy(cor, (L,), fail_closed=True)
            ents.append(s_val)
            diags.extend(d_list)
            if t_label == "t_2L_over_v" and L == 16:
                xb = r8.assemble_box_parity_block(cor["X"][:16], (16,), (1,))
                pb = r8.assemble_box_parity_block(cor["P"][:16], (16,), (1,))
                rb = r8.assemble_box_parity_block(cor["R"][:16], (16,), (1,))
                gam_spot = np.block([[xb, rb], [rb, pb]])
        submodels[f"1d_boson_quench_{t_label}"] = {
            "dimension": 1,
            "N": N1,
            "m0": 4.0,
            "m1": 0.5,
            "v_max": v_max_b,
            "sizes": g1,
            "entropies": ents,
            "a2": eval_a2(g1, ents, dimension=1, growth_fn=lambda L: L),
            "precision_summary": _summarize_diag_list(diags),
        }

    # 2D Boson Quench (m0=4.0 -> m1=0.5)
    for t_label, t_fn in (
        ("t_L_over_2v", lambda L: L / (2.0 * v_max_b)),
        ("t_2L_over_v", lambda L: 2.0 * L / v_max_b),
    ):
        ents, diags = [], []
        for L in g2:
            cor = r8.boson_finite_periodic_correlators((N2, N2), mass=0.5, quench={"mass_0": 4.0, "time": t_fn(L)})
            s_val, d_list = _boson_quench_box_entropy(cor, (L, L), fail_closed=True)
            ents.append(s_val)
            diags.extend(d_list)
        submodels[f"2d_boson_quench_{t_label}"] = {
            "dimension": 2,
            "N": [N2, N2],
            "m0": 4.0,
            "m1": 0.5,
            "v_max": v_max_b,
            "sizes": g2,
            "entropies": ents,
            "entropy_per_area": [s / L for s, L in zip(ents, g2)],
            "a2": eval_a2(g2, ents, dimension=2, growth_fn=lambda L: L),
            "precision_summary": _summarize_diag_list(diags),
        }

    # 1D & 2D Fermion Staggered-Gap Quench (Delta0=4.0 -> Delta1=0.2)
    for dim_tag, lat_shape, grid in (
        ("1d", (N1,), g1),
        ("2d", (N2, N2), g2),
    ):
        dim_i = len(lat_shape)
        for t_label, t_fn in (
            ("t_L_over_2v", lambda L: L / (2.0 * v_max_f)),
            ("t_2L_over_v", lambda L: 2.0 * L / v_max_f),
        ):
            ents, diags = [], []
            for L in grid:
                C_q = fermion_staggered_quench_submatrix(lat_shape, (L,) * dim_i, 4.0, 0.2, t_fn(L))
                s_val, d_val = r8.fermion_entropy_from_corr(C_q, fail_closed=True)
                ents.append(s_val)
                diags.append(d_val.to_dict())
            submodels[f"{dim_tag}_fermion_quench_{t_label}"] = {
                "dimension": dim_i,
                "N": list(lat_shape),
                "delta0": 4.0,
                "delta1": 0.2,
                "v_max": v_max_f,
                "sizes": grid,
                "entropies": ents,
                "a2": eval_a2(grid, ents, dimension=dim_i, growth_fn=lambda L: L),
                "precision_summary": _summarize_diag_list(diags),
            }

    # 50-digit mpmath spot check on general 2n x 2n bosonic quench covariance block (L=16 even parity -> 16x16)
    assert gam_spot is not None
    sf_b, _ = r8.boson_entropy_from_general_cov(gam_spot, fail_closed=False)
    sm_b = boson_general_cov_entropy_mpmath(gam_spot, dps=50)
    spot = {
        "family_6_1d_boson_quench_L16_even_block": {
            "L": 16,
            "block_dim": int(gam_spot.shape[0]),
            "dps": 50,
            "S_fp64": sf_b,
            "S_mp50": sm_b,
            "rel_diff": abs(sf_b - sm_b) / max(abs(sm_b), 1e-300),
        }
    }

    out = {
        "hypothesis_mapping": FAMILY_HYPOTHESIS_MAP["family_6_global_quench"],
        "submodels": submodels,
        "primary_verdict": submodels["1d_boson_quench_t_2L_over_v"]["a2"]["verdict"],
        "primary_empirical_label": submodels["1d_boson_quench_t_2L_over_v"]["a2"]["empirical_label"],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return out, spot


# =============================================================================
# 10. FAMILY #7: 1D & 2D HIGHLY EXCITED EIGENSTATES
# =============================================================================


def run_family7_excited(*, smoke: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np

    t0 = time.perf_counter()
    g1 = [6, 8, 12, 16, 20, 24, 32] if smoke else list(GRID_1D_QUENCH_EXCITED)
    g2 = [3, 4, 5, 6, 7, 8, 10, 12] if smoke else list(GRID_2D_BOX_16)
    n_seeds = 8 if smoke else N_REALIZATIONS_EXCITED
    submodels: dict[str, Any] = {}

    # 1D Checkerboard (N=512)
    occ_cb1 = (np.arange(512) % 2).astype(np.float64)
    c_cb1 = np.fft.ifft(occ_cb1)
    ents_cb1, diags_cb1 = [], []
    for L in g1:
        C_sub = r8.assemble_full_matrix_from_signed_kernel(c_cb1, r8.box_sites((L,)), periodic_shape=(512,))
        s_val, d_val = r8.fermion_entropy_from_corr(C_sub, fail_closed=True)
        ents_cb1.append(s_val)
        diags_cb1.append(d_val.to_dict())
    submodels["1d_checkerboard_N512"] = {
        "dimension": 1,
        "N": 512,
        "sizes": g1,
        "entropies": ents_cb1,
        "exact_volume_slope": math.log(2.0),
        "a2": eval_a2(g1, ents_cb1, dimension=1, growth_fn=lambda L: L),
        "precision_summary": _summarize_diag_list(diags_cb1),
    }

    # 1D Random half-filled eigenstates: Table 4 N=512 AND thermodynamic-limit N=2048
    C_spot = None
    for N_e, tag in ((512, "1d_random_excited_N512_table4"), (2048, "1d_random_excited_N2048_thermo")):
        mat = np.zeros((n_seeds, len(g1)), dtype=np.float64)
        diags = []
        for si in range(n_seeds):
            rng = np.random.default_rng(SEED_BASE_EXCITED + si)
            occ = np.zeros(N_e, dtype=np.float64)
            occ[rng.choice(N_e, size=N_e // 2, replace=False)] = 1.0
            c_r = np.fft.ifft(occ)
            for li, L in enumerate(g1):
                C_sub = r8.assemble_full_matrix_from_signed_kernel(c_r, r8.box_sites((L,)), periodic_shape=(N_e,))
                s_val, d_val = r8.fermion_entropy_from_corr(C_sub, fail_closed=True)
                mat[si, li] = s_val
                if si == 0 and N_e == 2048 and L == 24:
                    C_spot = C_sub
                if si < 5:
                    diags.append(d_val.to_dict())
        mean_e = mat.mean(axis=0).tolist()
        sem_e = (mat.std(axis=0, ddof=1) / math.sqrt(n_seeds)).tolist()
        submodels[tag] = {
            "dimension": 1,
            "N": N_e,
            "max_subsystem_fraction": max(g1) / float(N_e),
            "n_realizations": n_seeds,
            "seed_range": [SEED_BASE_EXCITED, SEED_BASE_EXCITED + n_seeds - 1],
            "sizes": g1,
            "entropies_mean": mean_e,
            "entropies_sem": sem_e,
            "a2": eval_a2(g1, mean_e, dimension=1, growth_fn=lambda L: L),
            "precision_summary": _summarize_diag_list(diags),
        }

    # 2D Checkerboard (N=64x64)
    gx, gy = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    c_cb2 = np.fft.ifft2(((gx + gy) % 2).astype(np.float64))
    ents_cb2, diags_cb2 = [], []
    for L in g2:
        C_sub = r8.assemble_full_matrix_from_signed_kernel(c_cb2, r8.box_sites((L, L)), periodic_shape=(64, 64))
        s_val, d_val = r8.fermion_entropy_from_corr(C_sub, fail_closed=True)
        ents_cb2.append(s_val)
        diags_cb2.append(d_val.to_dict())
    submodels["2d_checkerboard_N64x64"] = {
        "dimension": 2,
        "N": [64, 64],
        "sizes": g2,
        "entropies": ents_cb2,
        "exact_volume_slope": math.log(2.0),
        "a2": eval_a2(g2, ents_cb2, dimension=2, growth_fn=lambda L: L),
        "precision_summary": _summarize_diag_list(diags_cb2),
    }

    # 2D Random half-filled eigenstates: Table 4 N=64x64 AND thermodynamic-limit N=256x256
    for N2_e, tag in ((64, "2d_random_excited_N64x64_table4"), (256, "2d_random_excited_N256x256_thermo")):
        mat = np.zeros((n_seeds, len(g2)), dtype=np.float64)
        diags = []
        for si in range(n_seeds):
            rng = np.random.default_rng(SEED_BASE_EXCITED + si)
            occ = np.zeros(N2_e * N2_e, dtype=np.float64)
            occ[rng.choice(N2_e * N2_e, size=(N2_e * N2_e) // 2, replace=False)] = 1.0
            c_r = np.fft.ifft2(occ.reshape(N2_e, N2_e))
            for li, L in enumerate(g2):
                C_sub = r8.assemble_full_matrix_from_signed_kernel(
                    c_r, r8.box_sites((L, L)), periodic_shape=(N2_e, N2_e)
                )
                s_val, d_val = r8.fermion_entropy_from_corr(C_sub, fail_closed=True)
                mat[si, li] = s_val
                if si < 3:
                    diags.append(d_val.to_dict())
        mean_e = mat.mean(axis=0).tolist()
        sem_e = (mat.std(axis=0, ddof=1) / math.sqrt(n_seeds)).tolist()
        submodels[tag] = {
            "dimension": 2,
            "N": [N2_e, N2_e],
            "max_subsystem_fraction": (max(g2) ** 2) / float(N2_e * N2_e),
            "n_realizations": n_seeds,
            "seed_range": [SEED_BASE_EXCITED, SEED_BASE_EXCITED + n_seeds - 1],
            "sizes": g2,
            "entropies_mean": mean_e,
            "entropies_sem": sem_e,
            "a2": eval_a2(g2, mean_e, dimension=2, growth_fn=lambda L: L),
            "precision_summary": _summarize_diag_list(diags),
        }

    # 50-digit complex Hermitian mpmath spot check on 1D random excited state L=24
    assert C_spot is not None
    sf_c, _ = r8.fermion_entropy_from_corr(C_spot, fail_closed=False)
    sm_c = fermion_hermitian_entropy_mpmath(C_spot, dps=50)
    spot = {
        "family_7_1d_random_excited_complex_L24": {
            "L": 24,
            "seed": SEED_BASE_EXCITED,
            "dps": 50,
            "S_fp64": sf_c,
            "S_mp50": sm_c,
            "rel_diff": abs(sf_c - sm_c) / max(abs(sm_c), 1e-300),
        }
    }

    out = {
        "hypothesis_mapping": FAMILY_HYPOTHESIS_MAP["family_7_excited_eigenstates"],
        "submodels": submodels,
        "primary_verdict": submodels["2d_checkerboard_N64x64"]["a2"]["verdict"],
        "primary_empirical_label": submodels["2d_checkerboard_N64x64"]["a2"]["empirical_label"],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return out, spot


# =============================================================================
# 11. FAMILY #8: 1D MOTZKIN & DYCK (FREDKIN) SPIN CHAINS
# =============================================================================


def run_family8_motzkin_fredkin(*, smoke: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    import mpmath as mp

    t0 = time.perf_counter()
    grid = list(GRID_MOTZKIN_2048[:9]) if smoke else list(GRID_MOTZKIN_2048)
    s_values = (1, 2, 3) if smoke else (1, 2, 3, 4)
    submodels: dict[str, Any] = {}
    spot_counts = None
    spot_n = grid[-1]

    for s_col in s_values:
        # Motzkin via exact single-pass big-int DP (verified against r8.motzkin_half_chain_entropy)
        m_rows = motzkin_curve_exact(grid, s=s_col)
        # Verify smallest & mid point match frozen instrument exactly
        chk_mid = r8.motzkin_half_chain_entropy(grid[len(grid) // 2], s=s_col)["entropy"]
        parity_diff = abs(chk_mid - m_rows[len(grid) // 2]["entropy"])
        if parity_diff > 1e-14:
            raise RuntimeError(f"Motzkin DP mismatch vs r8_area_instrument: {parity_diff}")
        ents_m = [r["entropy"] for r in m_rows]
        g_fn = math.log if s_col == 1 else math.sqrt
        g_lbl = "ln n" if s_col == 1 else "sqrt(n)"
        submodels[f"1d_motzkin_s{s_col}"] = {
            "dimension": 1,
            "colors_s": s_col,
            "sizes": grid,
            "entropies": ents_m,
            "asymptotic_leading": [r["asymptotic_leading"] for r in m_rows],
            "growth_basis": g_lbl,
            "instrument_parity_diff": parity_diff,
            "a2": eval_a2(grid, ents_m, dimension=1, growth_fn=g_fn),
            "precision_summary": {"all_safe": True, "exact_integer_combinatorics": True},
        }
        if s_col == 2:
            spot_counts = m_rows[-1]["m_counts_for_mpmath"]

        # Fredkin / Dyck directly via frozen instrument r8.fredkin_half_chain_entropy
        f_rows = [r8.fredkin_half_chain_entropy(n, s=s_col) for n in grid]
        ents_f = [r["entropy"] for r in f_rows]
        submodels[f"1d_fredkin_s{s_col}"] = {
            "dimension": 1,
            "colors_s": s_col,
            "sizes": grid,
            "entropies": ents_f,
            "growth_basis": g_lbl,
            "a2": eval_a2(grid, ents_f, dimension=1, growth_fn=g_fn),
            "precision_summary": {"all_safe": True, "exact_integer_combinatorics": True},
        }

    # 50-digit mpmath spot check on Motzkin s=2 at largest half-length n = max(grid)
    assert spot_counts is not None
    s_fp_max = submodels["1d_motzkin_s2"]["entropies"][-1]
    with mp.workdps(50):
        s_mp = mp.mpf("2")
        n_tot_mp = sum((2**m) * cnt * cnt for m, cnt in enumerate(spot_counts))
        log_n_mp = mp.log(mp.mpf(n_tot_mp))
        s_nats_mp = mp.mpf("0")
        for m, cnt in enumerate(spot_counts):
            if cnt == 0:
                continue
            log_p = 2 * mp.log(mp.mpf(cnt)) - log_n_mp
            p_w = (s_mp**m) * mp.exp(log_p)
            s_nats_mp -= p_w * log_p
        sm_max = float(s_nats_mp)
    spot = {
        f"family_8_motzkin_s2_n{spot_n}": {
            "half_length_n": spot_n,
            "colors_s": 2,
            "dps": 50,
            "S_fp64_log_eval": s_fp_max,
            "S_mp50": sm_max,
            "rel_diff": abs(s_fp_max - sm_max) / max(abs(sm_max), 1e-300),
        }
    }

    out = {
        "hypothesis_mapping": FAMILY_HYPOTHESIS_MAP["family_8_motzkin_fredkin"],
        "submodels": submodels,
        "primary_verdict": submodels["1d_motzkin_s2"]["a2"]["verdict"],
        "primary_empirical_label": submodels["1d_motzkin_s2"]["a2"]["empirical_label"],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return out, spot


# =============================================================================
# 12. TOP-LEVEL RUNNER & CLI
# =============================================================================


def run_all_area_breakers(*, smoke: bool = False) -> dict[str, Any]:
    """Execute all 8 area-law breaker families, 3+ negative controls, and 50-digit spot checks."""
    t0 = time.perf_counter()
    nc, spots_nc = run_negative_controls(smoke=smoke)
    f1, sp1 = run_family1_fermi_surface(smoke=smoke)
    f2, sp2 = run_family2_rainbow(smoke=smoke)
    f3, sp3 = run_family3_random_coupling(smoke=smoke)
    f4, sp4 = run_family4_long_range(smoke=smoke)
    f5, sp5 = run_family5_thermal(smoke=smoke)
    f6, sp6 = run_family6_quench(smoke=smoke)
    f7, sp7 = run_family7_excited(smoke=smoke)
    f8, sp8 = run_family8_motzkin_fredkin(smoke=smoke)

    all_spots: dict[str, Any] = {}
    for sp in (spots_nc, sp1, sp2, sp3, sp4, sp5, sp6, sp7, sp8):
        all_spots.update(sp)
    max_mpmath_rel_diff = max(float(v["rel_diff"]) for v in all_spots.values())

    families = {
        "family_1_fermi_surface": f1,
        "family_2_rainbow_chain": f2,
        "family_3_random_coupling": f3,
        "family_4_long_range": f4,
        "family_5_thermal_states": f5,
        "family_6_global_quench": f6,
        "family_7_excited_eigenstates": f7,
        "family_8_motzkin_fredkin": f8,
    }

    summary_table = [
        {
            "id": "F1",
            "family": "2D/3D Fermi surface (3D tb mu=0)",
            "plan_status": "pre_registered",
            "empirical_label": f1["primary_empirical_label"],
            "raw_a2_verdict": f1["primary_verdict"],
            "c_grow": f1["submodels"]["3d_tb_mu0"]["a2_sub"]["nested_ranges"][-1]["c_grow"],
            "assumption_mapping_status": ASSUMPTION_MAPPING_STATUS,
            "failing_hypotheses": f1["hypothesis_mapping"]["failing_hypotheses"],
        },
        {
            "id": "F2",
            "family": "1D/2D Rainbow chain (1D h=0.5, >=70-digit mpmath QL)",
            "plan_status": "pre_registered_grid_with_mpmath_ql_precision_fix",
            "empirical_label": f2["primary_empirical_label"],
            "raw_a2_verdict": f2["primary_verdict"],
            "c_grow": f2["submodels"]["1d_rainbow_h0p5"]["a2"]["nested_ranges"][-1]["c_grow"],
            "assumption_mapping_status": ASSUMPTION_MAPPING_STATUS,
            "failing_hypotheses": f2["hypothesis_mapping"]["failing_hypotheses"],
        },
        {
            "id": "F3",
            "family": "1D Random-coupling XX (delta=2, 100 seeds, ring chord)",
            "plan_status": "exploratory_followup_periodic_ring_chord (pre_registered plain ln L failed at delta=1,2,4)",
            "empirical_label": f3["primary_empirical_label"],
            "plain_lnL_empirical_label": f3["plain_lnL_empirical_label"],
            "raw_a2_verdict": f3["primary_verdict"],
            "plain_lnL_verdict": f3["plain_lnL_verdict"],
            "c_grow": f3["submodels"]["1d_random_xx_delta2"]["a2_chord"]["nested_ranges"][-1]["c_grow"],
            "c_grow_plain_lnL": f3["submodels"]["1d_random_xx_delta2"]["a2"]["nested_ranges"][-1]["c_grow"],
            "assumption_mapping_status": ASSUMPTION_MAPPING_STATUS,
            "failing_hypotheses": f3["hypothesis_mapping"]["failing_hypotheses"],
        },
        {
            "id": "F4",
            "family": "1D/2D Power-law long-range (Kitaev alpha=0.5 < 1)",
            "plan_status": "exploratory_addition_kitaev_alpha_0p5_0p8 (pre_registered gapped bosons returned no growth; gapless hopping passed via Fermi surface)",
            "empirical_label": f4["primary_empirical_label"],
            "raw_a2_verdict": f4["primary_verdict"],
            "c_grow": f4["submodels"]["1d_gapped_kitaev_mu3_N4096"]["alpha_sweep"]["alpha_0p5"]["a2_ln_L"]["nested_ranges"][-1]["c_grow"],
            "assumption_mapping_status": ASSUMPTION_MAPPING_STATUS,
            "failing_hypotheses": f4["hypothesis_mapping"]["failing_hypotheses"],
        },
        {
            "id": "F5",
            "family": "3D Thermal state (massless boson T=1.0)",
            "plan_status": "pre_registered",
            "empirical_label": f5["primary_empirical_label"],
            "raw_a2_verdict": f5["primary_verdict"],
            "c_grow": f5["submodels"]["3d_boson_m0p0_T1p0"]["a2"]["nested_ranges"][-1]["c_grow"],
            "assumption_mapping_status": ASSUMPTION_MAPPING_STATUS,
            "failing_hypotheses": f5["hypothesis_mapping"]["failing_hypotheses"],
        },
        {
            "id": "F6",
            "family": "1D/2D Global quench (1D boson t=2L/v)",
            "plan_status": "pre_registered",
            "empirical_label": f6["primary_empirical_label"],
            "raw_a2_verdict": f6["primary_verdict"],
            "c_grow": f6["submodels"]["1d_boson_quench_t_2L_over_v"]["a2"]["nested_ranges"][-1]["c_grow"],
            "assumption_mapping_status": ASSUMPTION_MAPPING_STATUS,
            "failing_hypotheses": f6["hypothesis_mapping"]["failing_hypotheses"],
        },
        {
            "id": "F7",
            "family": "1D/2D Excited eigenstate (2D checkerboard + thermo random)",
            "plan_status": "pre_registered_checkerboard_passes; random_excited_requires_exploratory_larger_bath_N2048_or_256sq",
            "empirical_label": f7["primary_empirical_label"],
            "raw_a2_verdict": f7["primary_verdict"],
            "c_grow": f7["submodels"]["2d_checkerboard_N64x64"]["a2"]["nested_ranges"][-1]["c_grow"],
            "assumption_mapping_status": ASSUMPTION_MAPPING_STATUS,
            "failing_hypotheses": f7["hypothesis_mapping"]["failing_hypotheses"],
        },
        {
            "id": "F8",
            "family": "1D Motzkin / Fredkin spin chain (Motzkin s=2)",
            "plan_status": "pre_registered",
            "empirical_label": f8["primary_empirical_label"],
            "raw_a2_verdict": f8["primary_verdict"],
            "c_grow": f8["submodels"]["1d_motzkin_s2"]["a2"]["nested_ranges"][-1]["c_grow"],
            "assumption_mapping_status": ASSUMPTION_MAPPING_STATUS,
            "failing_hypotheses": f8["hypothesis_mapping"]["failing_hypotheses"],
        },
        {
            "id": "NC1",
            "family": "Negative Control: 3D massless boson cubes",
            "plan_status": "pre_registered_negative_control",
            "empirical_label": nc["nc1_3d_massless_boson_cubes"]["a2_ln_L"]["empirical_label"],
            "raw_a2_verdict": nc["nc1_3d_massless_boson_cubes"]["a2_ln_L"]["verdict"],
            "c_grow": nc["nc1_3d_massless_boson_cubes"]["a2_ln_L"]["nested_ranges"][-1]["c_grow"],
            "assumption_mapping_status": ASSUMPTION_MAPPING_STATUS,
            "failing_hypotheses": [],
        },
        {
            "id": "NC2",
            "family": "Negative Control: 2D gapped boson boxes (m=1.0)",
            "plan_status": "pre_registered_negative_control",
            "empirical_label": nc["nc2_2d_gapped_boson_m1p0"]["a2_ln_L"]["empirical_label"],
            "raw_a2_verdict": nc["nc2_2d_gapped_boson_m1p0"]["a2_ln_L"]["verdict"],
            "c_grow": nc["nc2_2d_gapped_boson_m1p0"]["a2_ln_L"]["nested_ranges"][-1]["c_grow"],
            "assumption_mapping_status": ASSUMPTION_MAPPING_STATUS,
            "failing_hypotheses": [],
        },
        {
            "id": "NC3",
            "family": "Negative Control: 1D gapped fermion intervals (m=0.5)",
            "plan_status": "pre_registered_negative_control",
            "empirical_label": nc["nc3_1d_gapped_fermion_m0p5"]["a2_ln_L"]["empirical_label"],
            "raw_a2_verdict": nc["nc3_1d_gapped_fermion_m0p5"]["a2_ln_L"]["verdict"],
            "c_grow": nc["nc3_1d_gapped_fermion_m0p5"]["a2_ln_L"]["nested_ranges"][-1]["c_grow"],
            "assumption_mapping_status": ASSUMPTION_MAPPING_STATUS,
            "failing_hypotheses": [],
        },
    ]

    receipt = {
        "schema": BREAKER_SCHEMA_VERSION,
        "kernel_authority": KERNEL_AUTHORITY,
        "epistemic_label": EPISTEMIC_LABEL,
        "plan_commit": PLAN_COMMIT,
        "field_glossary": RECEIPT_FIELD_GLOSSARY,
        "assumption_mapping_status": ASSUMPTION_MAPPING_STATUS,
        "a1_reference_disclosure": A1_REFERENCE_DISCLOSURE,
        "mode": "smoke" if smoke else "full_table4",
        "negative_controls": nc,
        "families": families,
        "mpmath_spot_checks": all_spots,
        "max_mpmath_rel_diff": max_mpmath_rel_diff,
        "summary_table": summary_table,
        "total_elapsed_s": round(time.perf_counter() - t0, 3),
    }
    validate_breakers_receipt(receipt)
    return receipt


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    parser = argparse.ArgumentParser(
        description="Round 8 AREA-2: 8 Area-Law Breakers + Negative Controls Runner"
    )
    parser.add_argument("--smoke", action="store_true", help="Run Stage 1 small-size smoke check")
    parser.add_argument("--json-out", default=None, help="Output path for deterministic raw JSON receipt")
    args = parser.parse_args(argv)

    receipt = run_all_area_breakers(smoke=args.smoke)
    for row in receipt["summary_table"]:
        print(f"[{row['id']:>3}] {row['family']:<56} | {row['empirical_label']:<38} | c_grow={row['c_grow']:.6f}")
    print(
        f"MAX 50-DIGIT MPMATH REL DIFF: {receipt['max_mpmath_rel_diff']:.3e} "
        f"(elapsed={receipt['total_elapsed_s']}s, epistemic={EPISTEMIC_LABEL})"
    )

    if args.json_out:
        out_dir = os.path.dirname(os.path.abspath(args.json_out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        payload = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        assert_zero_pii(payload, context="r8_area_breakers_raw.json")
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(payload)
        sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        print(f"WROTE {args.json_out} (sha256={sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
