#!/usr/bin/env python3
"""Build the 12-item manually audited clean holdout (`benchmarks/vacuity_m0_holdout_12.json`).

Strictly disjoint from `vacuity_m0_36.json` and manually verified zero-axiom (no inline
OR imported `*_axiom`), non-stub, non-quarantined committed `PhysProof` HEAD `3cf2cffb`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
import build_dossier_prepackets as bdp  # noqa: E402

GIT_REV = "3cf2cffb"

HOLDOUT_ITEMS: list[tuple[str, str, str]] = [
    ("H-01", "PhysProof.SingletBorn", "PhysProof/Physics/Quantum/SingletBorn.lean"),
    ("H-02", "PhysProof.ActivatedPlaquette", "PhysProof/Physics/QFT/Constructive/ActivatedPlaquette.lean"),
    ("H-03", "PhysProof.GridAreaLaw", "PhysProof/Targets/Grid/GridAllStateAreaObstruction.lean"),
    ("H-04", "PhysProof.UnitaryBundleLift.QuaternionSphere", "PhysProof/Geometry/FiberBundle/QuaternionAtlasLift.lean"),
    ("H-05", "PhysProof.InformationThermodynamics.WassersteinLandauerBridge", "PhysProof/Foundations/InformationThermodynamics/WassersteinLandauerBridge.lean"),
    ("H-06", "PhysProof.DirectSumBorelCalculus", "PhysProof/Analysis/SpectralTheory/DirectSumBorelCalculus.lean"),
    ("H-07", "PhysProof.BorelPVMInvariantSubspace", "PhysProof/Analysis/UnboundedOperator/BorelPVMInvariantSubspace.lean"),
    ("H-08", "PhysProof.Metatheory.Lean4LeanContextErasureBoundary", "PhysProof/Foundations/Metatheory/Lean4LeanContextErasureBoundary.lean"),
    ("H-09", "PhysProof.Minlos", "PhysProof/Analysis/Measure/Minlos.lean"),
    ("H-10", "PhysProof.CookLevin.Machines.EmbeddingChecks", "PhysProof/Foundations/Complexity/CookLevin/EmbeddingChecks.lean"),
    ("H-11", "PhysProof.Targets.SpectralGapTilingBridge", "PhysProof/Targets/SpectralGapTilingBridge.lean"),
    ("H-12", "PhysProof.Interpretability.HiddenSymmetry", "PhysProof/Foundations/Interpretability/HiddenSymmetry.lean"),
]


def _strip_proofs(code: str) -> str:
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
    ap = argparse.ArgumentParser(description="Build 12-item manually audited clean holdout JSON.")
    ap.add_argument("--physproof-dir", type=Path, default=Path(os.environ.get("PHYSPROOF_DIR", str(REPO_ROOT.parent / "PhysProof"))))
    args = ap.parse_args()
    pp = args.physproof_dir.resolve()

    items_out: list[dict[str, Any]] = []
    for item_id, mod, rel in HOLDOUT_ITEMS:
        raw = subprocess.check_output(["git", "-C", str(pp), "show", f"{GIT_REV}:{rel}"], text=True, errors="replace")
        # Hard guard: zero axiom/MathLibDebt/sorry/Quarantine/Stub/placeholder in holdout
        assert not re.search(r"\b(?:axiom|MathLibDebt|sorry|admit|nolint|placeholder)\b|quarantin", raw, re.I), f"Dirty holdout {rel}"
        code_clean = bdp.strip_narrative_comments(raw)
        sig_only = _strip_proofs(code_clean)
        items_out.append({
            "item_id": item_id,
            "module": mod,
            "rel_path": rel,
            "source_kind": "git",
            "line_range": [1, len(raw.splitlines())],
            "label": "clean",
            "tier": "clean",
            "ground_truth_note": "Manually audited clean 0-axiom non-stub HEAD 3cf2cffb module",
            "headline_scope_claim": "",
            "narrative_stripped": True,
            "code_with_proofs": code_clean,
            "code_signatures_only": sig_only,
            "transitive_data_defs": [],
        })

    out_path = REPO_ROOT / "benchmarks" / "vacuity_m0_holdout_12.json"
    out_path.write_text(
        json.dumps(
            {
                "schema": "physproof-m0-clean-holdout/v1",
                "git_rev": GIT_REV,
                "n_items": len(items_out),
                "n_defects": 0,
                "n_tier0": 0,
                "n_clean": len(items_out),
                "items": items_out,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {out_path} ({len(items_out)} manually audited clean items).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
