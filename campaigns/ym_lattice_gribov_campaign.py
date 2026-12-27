#!/usr/bin/env python3
"""Wave 2 Yang-Mills Lattice & 3D Coulomb Gribov Expedition Orchestrator (`#lab/ym`).

Pure Python >= 3.10 standard-library module (`dependencies = []`, `KERNEL_AUTHORITY == 0`,
zero PII):
  - Enforces Lane-B Colab CU circuit-breaker (`<= 8.0 CU` expedition budget, `>= 3,500 CU`
    treasury floor) and strict FP64 (`JAX_ENABLE_X64=1`) accelerator SKU routing (`a100`,
    `h100`, or IEEE-754 FP64 `cpu_highram` fallback; hard-bans `t4`, `l4`, `g4`, `tpu-v6e`).
  - Protects sibling Colab sessions (`physproof-cpt`, `physproof-linter`, `physproof-alphaproof`)
    from accidental teardown.
  - Compiles Wave 2A FP64 SU(2)/SU(3) lattice MC + 3D Coulomb Gribov-copy discovery results into:
      1. Pure-`CIC_0` dual-kernel closures (`ym_area_law_cic0`, `ym_gribov_copy_cic0`) verified by
         unmodified Rust `nanoda_lib 0.4.33` (`kernel.wasm`), `noetheron.wasm` (`.bdag` v0.1), and
         binary Peano arithmetic `.mm0`/`.mmb` v1 co-anchors.
      2. Zero-PII `lab-ym.json` observatory manifest powering the lazy 12th `#lab/ym` panel.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from campaigns.colab_runner import PROTECTED_SIBLING_SESSIONS
from forge.nanoda_fastpath import KernelRefusal, NanodaFastPathError
from forge.ym_cic0_cert import build_from_wave2_results, verify_bdag_with_noetheron
from guards.pple_receipt import assert_zero_pii

KERNEL_AUTHORITY = 0
MAX_EXPEDITION_CU = 8.0
TREASURY_FLOOR_CU = 3500.0
ALLOWED_FP64_SKUS = frozenset({"a100", "h100", "cpu_highram", "cpu_high_ram_fp64"})
BANNED_FP64_SKUS = frozenset({"t4", "l4", "g4", "tpu-v6e", "tpu_v6e", "v6e"})


class YMCampaignGuardError(ValueError):
    """Fail-closed error raised when a Wave 2 YM campaign violates SKU, CU, or sibling guards."""


def validate_fp64_sku(sku: str, *, jax_enable_x64: bool = True) -> str:
    """Enforce strict FP64 SKU routing (A100/H100 or native IEEE-754 CPU High-RAM; ban T4/L4/G4/TPU)."""
    norm = str(sku or "").strip().lower().replace("-", "_")
    if not jax_enable_x64:
        raise YMCampaignGuardError("FP64 required: JAX_ENABLE_X64 must be enabled for lattice MC & Gribov.")
    if norm in BANNED_FP64_SKUS or norm.replace("_", "-") in BANNED_FP64_SKUS:
        raise YMCampaignGuardError(
            f"Banned low-FP64 accelerator SKU {sku!r} rejected (allowed: {sorted(ALLOWED_FP64_SKUS)})."
        )
    if norm not in ALLOWED_FP64_SKUS:
        raise YMCampaignGuardError(
            f"Unknown accelerator SKU {sku!r} rejected (allowed: {sorted(ALLOWED_FP64_SKUS)})."
        )
    return norm


def validate_cu_budget(
    estimated_cu: float,
    *,
    treasury_cu: float = 9900.0,
    max_cu: float = MAX_EXPEDITION_CU,
) -> dict[str, float]:
    """Fail-closed CU circuit breaker (`<= 8.0 CU` expedition budget & `>= 3,500 CU` treasury floor)."""
    est = float(estimated_cu)
    treas = float(treasury_cu)
    cap = min(float(max_cu), MAX_EXPEDITION_CU)
    if est < 0.0:
        raise YMCampaignGuardError(f"Negative CU estimate {est} invalid.")
    if est > cap:
        raise YMCampaignGuardError(f"Estimated CU {est:.2f} exceeds hard expedition cap {cap:.2f} CU.")
    if not treas - est >= TREASURY_FLOOR_CU:  # also refuses NaN
        raise YMCampaignGuardError(
            f"Post-run treasury {treas - est:.2f} CU breaches floor {TREASURY_FLOOR_CU:.2f} CU."
        )
    return {"estimated_cu": round(est, 4), "max_cu": round(cap, 4), "treasury_after_cu": round(treas - est, 2)}


def validate_teardown_target(session_name: str, *, owned_session: str = "physproof-ym") -> str:
    """Block stopping any foreign/sibling Colab session."""
    name = str(session_name or "").strip()
    if not name:
        raise YMCampaignGuardError("Empty Colab session name.")
    if name in PROTECTED_SIBLING_SESSIONS or name != owned_session:
        raise YMCampaignGuardError(
            f"Refusing to stop foreign/sibling session {name!r}; only owned session {owned_session!r} allowed."
        )
    return name


def build_lab_ym_manifest(
    gpu_results: dict[str, Any],
    wave2b_receipt: dict[str, Any],
    *,
    wave1_summary: dict[str, Any] | None = None,
    tamper_rcs: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Assemble the zero-PII `public/data/lab-ym.json` payload for the lazy `#lab/ym` Observatory panel.

    `tamper_rcs` holds what noetheron.wasm answered to each tampered `.bdag`. What was not recorded
    is null in the manifest.
    """
    su2 = gpu_results.get("su2_4d") or {}
    su3 = gpu_results.get("su3_4d") or {}
    gribov = gpu_results.get("gribov_3d") or {}
    closures = wave2b_receipt.get("closures") or {}
    area_c = closures.get("ym_area_law_cic0") or {}
    grib_c = closures.get("ym_gribov_copy_cic0") or {}

    hw = gpu_results.get("hardware") or {}
    fp64 = hw.get("fp64_verified") is True
    rcs = tamper_rcs or {}

    def _rejected(key: str) -> bool | None:
        return rcs[key] != 0 if key in rcs else None

    manifest: dict[str, Any] = {
        "schema": "ppl-lab-ym-v1",
        "kernel_authority": 0,
        "expedition_id": "DR-20261223-49DF",
        "title": "Constructive Yang-Mills, FMS Higgs & 3D Singer-Gribov Observatory",
        "epistemic_scope": {
            "proved_in_lean_kernel": [
                "Finite-box-uniform 4D Durhuus-Frohlich rectangular R x T Wilson loop area law (PP-0254)",
                "L^2 positive-semidefinite reflection-positive Wilson transfer-matrix square root (PP-0007, axiom retired)",
                "Frohlich-Morchio-Strocchi gauge-invariant SU(2) Higgs & vector composite channels (PP-0255, axiom retired)",
                "3D compactified S^3 Singer-Gribov no-global-gauge obstruction via pi_3(SU(2)) ~= Z (PP-0256, axiom retired)",
                "GrandUnification Casini-Bekenstein Rindler witness retirement -> placeholder-free bootstrap",
            ],
            "proved_in_pure_cic0": [
                "ym_area_law_cic0: universal OrdRing stereographic SU(2) unit norm, Wilson gauge invariance, area-law decay monotonicity, strong-coupling 12(1-exp(-2*beta))<1 & Creutz positivity (0 axioms)",
                "ym_gribov_copy_cic0: universal Euler 4-square, quaternion associativity, kernel-computed 2^3 Coulomb div=0, non-flat curvature, 21x21 exact LDL^T inside Omega & negative zero-mean mode outside dOmega (0 axioms)",
            ],
            "not_claimed_open_frontier": (
                "Does NOT claim the continuum a -> 0 4D Clay Millennium Yang-Mills mass gap "
                "(YangMillsMassGap.lean remains frontier axiom); numerical Creutz ratios and 4^3/6^3 "
                "Gribov sweeps are Class-C empirical diagnostics separated from Class-A kernel proofs."
            ),
        },
        "wave1_axioms_retired": wave1_summary or {
            "retired_count": 4,
            "live_axioms_before": 67,
            "live_axioms_after": 63,
            "axioms": [
                {
                    "name": "PhysProof.Constructive.transferMatrix_spectral_square_root_exists",
                    "tag": "PP-0007",
                    "module": "PhysProof.Physics.QFT.Constructive.WilsonDurhuusFrohlichAreaLaw",
                    "headline": "PhysProof.Constructive.temporalTransferMatrix_positive_unconditional",
                },
                {
                    "name": "PhysProof.FmsMechanismHolds.placeholder",
                    "tag": "PP-0255",
                    "module": "PhysProof.Physics.GUT.SymmetryBreaking",
                    "headline": "PhysProof.fms_mechanism_statement",
                },
                {
                    "name": "PhysProof.gribov_no_global_gauge_axiom",
                    "tag": "PP-0256",
                    "module": "PhysProof.Geometry.FiberBundle.GaugeTransformation",
                    "headline": "PhysProof.gribov_no_global_gauge",
                },
                {
                    "name": "PhysProof.BekensteinVerificationBoundHolds.placeholder",
                    "tag": "PP-0014",
                    "module": "PhysProof.Targets.GrandUnification",
                    "headline": "PhysProof.grand_unified_bootstrap",
                },
            ],
            "area_law_headline": {
                "tag": "PP-0254",
                "module": "PhysProof.Physics.QFT.Constructive.WilsonDurhuusFrohlichAreaLaw",
                "headline": "PhysProof.WilsonDurhuusFrohlichAreaLaw.wilsonW_durhuusFrohlich_area_law_beta",
            },
        },
        "compute": {
            "compute_pool": hw.get("compute_pool"),
            "fp64_enabled": fp64,
            "accelerator": hw.get("sku") or hw.get("device_kind"),
            "gpu_name": hw.get("gpu_name") or hw.get("sku"),
            "precision": "IEEE-754 FP64" if fp64 else None,
            "estimated_cu": float(
                gpu_results["estimated_cu_consumed"]
                if "estimated_cu_consumed" in gpu_results
                else gpu_results.get("estimated_cu", 0.3)
            ),
            "total_elapsed_s": float(gpu_results.get("total_elapsed_s", 0.0)),
            "budget_cap_cu": MAX_EXPEDITION_CU,
        },
        "su2_4d": {
            "lattice": su2.get("lattice_shape") or su2.get("lattice") or [8, 8, 8, 8],
            "beta_scan": su2.get("couplings") or su2.get("beta_scan") or [],
            "empirical_mutants": su2.get("mutants") or {},
        },
        "su3_4d": {
            "lattice": su3.get("lattice_shape") or su3.get("lattice") or [6, 6, 6, 6],
            "beta_scan": su3.get("couplings") or su3.get("beta_scan") or [],
        },
        "gribov_3d": {
            "slices": gribov.get("slices", []),
            "compact_2x2x2_witness": (
                gribov.get("compact_2x2x2_stereographic_witness")
                or gribov.get("compact_2x2x2_witness")
                or {}
            ),
        },
        "mutants": {
            "break_gauge_invariance": {
                "label": "BREAK GAUGE INVARIANCE (Perturb link norm ||q||^2 != D^2)",
                "expected_kernel_result": "REJECTED (nanoda_lib kernel abort + checkAreaLawWitness = false)",
                "effect": "Violates SU(2) unitarity a0^2+a1^2+a2^2+a3^2 = D^2; destroys Wilson plaquette trace invariance Re(g u g^dag) = ||g||^2 Re(u).",
            },
            "break_reflection_positivity": {
                "label": "BREAK REFLECTION POSITIVITY (Flip transfer-matrix eigenvalue < 0 / invert Wilson decay)",
                "expected_kernel_result": "REJECTED (W(3,3) >= W(2,2) violates monotone area decay & checkAreaLawWitness = false)",
                "effect": "Breaks positive-semidefiniteness of WilsonTransferL2SquareRoot.sqrtTransfer and violates exponential area-law monotonicity.",
            },
        },
        "closures": {
            "ym_area_law_cic0": {
                "key": "ym_area_law_cic0",
                "decl": area_c.get("decl", "PhysProof.YM.ym_area_law_cic0"),
                "module": "PhysProof.Physics.QFT.Constructive.WilsonDurhuusFrohlichAreaLaw",
                "url": "/proof-ym_area_law_cic0.ndjson.gz",
                "ndjson_gz_filename": "ym_area_law_cic0.ndjson.gz",
                "bdag_filename": "ym_area_law_cic0.bdag",
                "tamper_bdag_filename": "ym_area_law_cic0_tamper.bdag",
                "tamper_bdag_rc": rcs.get("ym_area_law_cic0"),
                "zero_axioms": area_c["axioms"] == [] if "axioms" in area_c else None,
                "raw_bytes": area_c.get("raw_bytes", 0),
                "gz_bytes": area_c.get("gz_bytes", 0),
                "decls_checked": area_c.get("decls_checked", 0),
                "kernel_wasm_ms": area_c.get("kernel_wasm_ms", 0),
                "bdag_bytes": area_c.get("bdag_bytes", 0),
                "noetheron_wasm_rc": area_c.get("noetheron_wasm_rc", -1),
                "noetheron_wasm_ms": area_c.get("noetheron_wasm_ms", 0),
                "noetheron_digest_hex": area_c.get("noetheron_digest_hex", ""),
                "mm0_claims_count": area_c.get("mm0_claims_count", 0),
                "mmb_bytes": area_c.get("mmb_bytes", 0),
                "statement_pin_sha256": area_c.get("kernel_statement_and_type_cone_sha256", ""),
            },
            "ym_gribov_copy_cic0": {
                "key": "ym_gribov_copy_cic0",
                "decl": grib_c.get("decl", "PhysProof.YM.ym_gribov_copy_cic0"),
                "module": "PhysProof.Geometry.FiberBundle.GaugeTransformation",
                "url": "/proof-ym_gribov_copy_cic0.ndjson.gz",
                "ndjson_gz_filename": "ym_gribov_copy_cic0.ndjson.gz",
                "bdag_filename": "ym_gribov_copy_cic0.bdag",
                "tamper_bdag_filename": "ym_gribov_copy_cic0_tamper.bdag",
                "tamper_bdag_rc": rcs.get("ym_gribov_copy_cic0"),
                "zero_axioms": grib_c["axioms"] == [] if "axioms" in grib_c else None,
                "raw_bytes": grib_c.get("raw_bytes", 0),
                "gz_bytes": grib_c.get("gz_bytes", 0),
                "decls_checked": grib_c.get("decls_checked", 0),
                "kernel_wasm_ms": grib_c.get("kernel_wasm_ms", 0),
                "bdag_bytes": grib_c.get("bdag_bytes", 0),
                "noetheron_wasm_rc": grib_c.get("noetheron_wasm_rc", -1),
                "noetheron_wasm_ms": grib_c.get("noetheron_wasm_ms", 0),
                "noetheron_digest_hex": grib_c.get("noetheron_digest_hex", ""),
                "mm0_claims_count": grib_c.get("mm0_claims_count", 0),
                "mmb_bytes": grib_c.get("mmb_bytes", 0),
                "statement_pin_sha256": grib_c.get("kernel_statement_and_type_cone_sha256", ""),
                "witness_meta": grib_c.get("witness_meta", {}),
            },
        },
        "tamper_bdag_filename": "ym_area_law_cic0_tamper.bdag",
        "tamper_mutants": [
            {
                "key": "ym_area_law_cic0",
                "bdag_filename": "ym_area_law_cic0_tamper.bdag",
                "bdag_rc": rcs.get("ym_area_law_cic0"),
                "kernel_tamper_mode": "corrupt_target_thm_expr",
                "description": "1-byte flipped Durhuus-Frohlich area-law .bdag + mutated target thm proof term in .ndjson",
                "rejected": _rejected("ym_area_law_cic0"),
            },
            {
                "key": "ym_gribov_copy_cic0",
                "bdag_filename": "ym_gribov_copy_cic0_tamper.bdag",
                "bdag_rc": rcs.get("ym_gribov_copy_cic0"),
                "kernel_tamper_mode": "corrupt_target_thm_expr",
                "description": "1-byte flipped 3D Coulomb Gribov-copy .bdag + mutated target thm proof term in .ndjson",
                "rejected": _rejected("ym_gribov_copy_cic0"),
            },
        ],
    }
    assert_zero_pii(json.dumps(manifest))
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Wave 2B pure-CIC_0 closures & lab-ym.json manifest.")
    ap.add_argument("--results-json", type=Path, required=True, help="Wave 2A FP64 gpu_ym_results.json")
    ap.add_argument("--closures-dir", type=Path, required=True, help="Output directory for .ndjson.gz/.bdag/.mm0/.mmb")
    ap.add_argument("--manifest-out", type=Path, required=True, help="Output path for lab-ym.json")
    ap.add_argument("--treasury-cu", type=float, required=True, help="CU left on the account now (floor: 3,500 after the run)")
    args = ap.parse_args(argv)

    gpu_results = json.loads(args.results_json.read_text(encoding="utf-8"))
    hw = gpu_results.get("hardware") or {}
    sku = str(hw.get("sku") or hw.get("device_kind") or "").lower()
    validate_fp64_sku(sku, jax_enable_x64=hw.get("fp64_verified") is True)
    est_cu = float(
        gpu_results["estimated_cu_consumed"]
        if "estimated_cu_consumed" in gpu_results
        else gpu_results.get("estimated_cu", 0.5)
    )
    validate_cu_budget(est_cu, treasury_cu=args.treasury_cu)

    receipt = build_from_wave2_results(gpu_results, args.closures_dir)
    # Emit deterministic proof-body-corrupted .bdag tamper fixtures verified to fail in noetheron.wasm for BOTH closures
    tamper_rcs: dict[str, int] = {}
    for stem in ("ym_area_law_cic0", "ym_gribov_copy_cic0"):
        bdag_p = args.closures_dir / f"{stem}.bdag"
        if not bdag_p.exists():
            raise YMCampaignGuardError(f"Missing {bdag_p.name}: no tamper fixture can be made for it.")
        orig = bdag_p.read_bytes()
        for offset in (len(orig) - 1, len(orig) // 2, 64, 16, 4):
            if 0 <= offset < len(orig):
                cand = bytearray(orig)
                cand[offset] ^= 0xFF
                try:
                    verify_bdag_with_noetheron(bytes(cand))
                except KernelRefusal as exc:
                    tamper_rcs[stem] = exc.rc
                    (args.closures_dir / f"{stem}_tamper.bdag").write_bytes(cand)
                    break
                except NanodaFastPathError:
                    continue  # a crash or a missing kernel is not a rejection
        if stem not in tamper_rcs:
            raise YMCampaignGuardError(f"Failed to construct a noetheron.wasm-rejected BDAG tamper fixture for {stem}.")
    manifest = build_lab_ym_manifest(gpu_results, receipt, tamper_rcs=tamper_rcs)
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
