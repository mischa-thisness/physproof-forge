#!/usr/bin/env python3
"""Deterministic Split PPLE v1 Fixture Generator (`engine.bin` + `engine-nodes-1.bin`).

Pure Python >= 3.10 standard library (zero third-party dependencies).
Implements Step 3 of `docs/research/engine_observatory_activation_plan.md`:
  - Reads the immutable `PhysProof` `main` `Mvw2Pilot/Cert.lean` and
    `UvZPrimeLeptoquark/Cert.lean` digests (plus optional `git rev-parse HEAD`);
  - Generates deterministic split `PPLE v1` binaries:
      1. `engine.bin` (`kind = 0`, 6 episodes, 6 MAP-Elites cells, SHA-256 chain tip,
         IEEE CRC32 trailer);
      2. `engine-nodes-1.bin` (`kind = 1`, `epoch_id = 1`, 10-node search-tree DAG
         covering the 4 anomaly-free UV templates, 4 planted negative controls, and
         Cert #2). A certificate is marked as kernel-verified only if the caller names its
         SHA-256 as one that `nanoda_lib` accepted; this script runs no kernel itself;
  - Self-validates both binaries with pure-Python `validate_pple_v1_index_bytes` /
    `validate_pple_v1_shard_bytes` AND (when `--edge-wasm` is supplied) directly
    against `physproof-live/src/edge.wasm::validate_pple == 0`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Collection
from pathlib import Path
from typing import Any

from guards.pple_receipt import (
    PpleCell,
    PpleEpisode,
    assert_zero_pii,
    encode_pple_v1_index,
    validate_pple_v1_index_bytes,
)
from wave2.emit_theory_cert import verify_pple_with_edge_wasm
from wave2.uv_models import (
    PpleShardNode,
    encode_pple_v1_shard,
    validate_pple_v1_shard_bytes,
)

# Verified Wave 2 Real UV/BSM Sweep telemetry from `docs/uv_sweep_verdict_card.md`
WAVE2_UV_BENCHMARK_ROWS: tuple[dict[str, Any], ...] = (
    {
        "model_id": "u1_lmu_ltau",
        "log_b10": 2.8016,
        "profile_dchi2": 13.401,
        "d_g": 5.234,
        "mdl_prefers": "U1_LMU_LTAU",
        "elapsed_ms": 1820,
        "novelty": 0.6,
    },
    {
        "model_id": "u1_b_minus_l",
        "log_b10": -0.0063,
        "profile_dchi2": 1.454,
        "d_g": 0.249,
        "mdl_prefers": "SM_NULL",
        "elapsed_ms": 1410,
        "novelty": 0.7,
    },
    {
        "model_id": "scalar_lq_s3",
        "log_b10": 0.4416,
        "profile_dchi2": 4.570,
        "d_g": 1.919,
        "mdl_prefers": "SM_NULL",
        "elapsed_ms": 1590,
        "novelty": 0.8,
    },
    {
        "model_id": "vector_lq_u1",
        "log_b10": 0.4168,
        "profile_dchi2": 4.541,
        "d_g": 1.892,
        "mdl_prefers": "SM_NULL",
        "elapsed_ms": 1560,
        "novelty": 0.9,
    },
)

WAVE2_NEGATIVE_CONTROL_ROWS: tuple[tuple[str, float], ...] = (
    ("neg:u1_bl_no_nur_anomalous", -648.0),
    ("neg:positivity_negative_coupling_cLL=-4", -4.0),
    ("neg:light_lmu_ltau_wp20_refuted_gt_3sigma", -3.306),
    ("neg:light_dirac_nur_nnu_refuted_gt_3sigma", -34.2838),
)

DEFAULT_ANCHOR_TIMESTAMP_MS = 1797216000000  # 2026-12-14T02:40:00Z (deterministic)
CERT1_REL_PATH = "PhysProof/Targets/TheoryCerts/Mvw2Pilot/Cert.lean"
CERT2_REL_PATH = "PhysProof/Targets/TheoryCerts/UvZPrimeLeptoquark/Cert.lean"
CONTRACT_REL_PATH = "PhysProof/Targets/TheoryCerts/Contract.lean"

CERT_FLAGS_KERNEL_VERIFIED = 0x0067  # verified_pass + nanoda_ok + hygiene_ok + layer 6
CERT_FLAGS_NOT_CHECKED = 0x0060  # layer 6 only


def _sha256_file_bytes(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Required PhysProof certificate file missing: {path.name}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _detect_git_head_sha(repo: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        sha = proc.stdout.strip().lower()
        if proc.returncode == 0 and len(sha) == 40 and all(c in "0123456789abcdef" for c in sha):
            return sha
    except Exception:
        pass
    return None


def generate_split_pple_v1_fixtures(
    *,
    cert1_sha256: str,
    cert2_sha256: str,
    contract_sha256: str = "",
    physproof_sha: str = "",
    anchor_timestamp_ms: int = DEFAULT_ANCHOR_TIMESTAMP_MS,
    epoch_id: int = 1,
    nanoda_verified_sha256: Collection[str] = (),
    cert2_decls_checked: int | None = None,
    cert2_verify_ms: int = 0,
) -> dict[str, Any]:
    """Deterministically build validated `engine.bin` (kind=0) and `engine-nodes-1.bin` (kind=1).

    `nanoda_verified_sha256` holds the digests of the certificate files that a real `nanoda_lib` run
    accepted. A certificate with any other digest is written as not checked.
    """
    for label, hex_val in (("cert1_sha256", cert1_sha256), ("cert2_sha256", cert2_sha256)):
        if len(hex_val) != 64 or not all(c in "0123456789abcdef" for c in hex_val.lower()):
            raise ValueError(f"{label} must be a 64-char hex SHA-256 digest")

    c1_bytes = bytes.fromhex(cert1_sha256)
    c2_bytes = bytes.fromhex(cert2_sha256)
    sha_tag = physproof_sha.lower()[:40]
    verified_digests = {d.strip().lower() for d in nanoda_verified_sha256}
    cert1_ok = cert1_sha256.lower() in verified_digests
    cert2_ok = cert2_sha256.lower() in verified_digests

    # 1. Rolling index (`engine.bin`, kind=0: 6 episodes, 6 MAP-Elites cells)
    episodes: list[PpleEpisode] = [
        PpleEpisode(
            episode_id=1,
            timestamp_ms=anchor_timestamp_ms - 5000,
            epoch_id=epoch_id,
            target="PhysProof.TheoryCerts.Mvw2Pilot.Cert",
            flags=CERT_FLAGS_KERNEL_VERIFIED if cert1_ok else CERT_FLAGS_NOT_CHECKED,
            cu_consumed=0.0,
            commit_or_pin_sha256=c1_bytes,
        )
    ]
    cells: list[PpleCell] = [
        PpleCell(
            cell_id=0,
            best_episode_idx=0,
            fitness_score=-0.1132,
            novelty_score=0.5,
            label="wave2-mvw2-pilot",
            layer_mask=0x0040,
            updated_ms=anchor_timestamp_ms - 5000,
        )
    ]

    for i, row in enumerate(WAVE2_UV_BENCHMARK_ROWS):
        ep_seed = (
            f"{sha_tag}:{contract_sha256}:{row['model_id']}:"
            f"{row['log_b10']:.4f}:{row['profile_dchi2']:.3f}"
        )
        ep_hash = hashlib.sha256(ep_seed.encode("utf-8")).digest()
        ep_idx = len(episodes)
        episodes.append(
            PpleEpisode(
                episode_id=ep_idx + 1,
                timestamp_ms=anchor_timestamp_ms - (4000 - i * 800),
                epoch_id=epoch_id,
                target=f"Wave2.UvSweep.{row['model_id']}",
                flags=0x0065,  # Class-C two-sampler pass + hygiene_ok (NOT nanoda_ok)
                cu_consumed=0.0,
                commit_or_pin_sha256=ep_hash,
            )
        )
        cells.append(
            PpleCell(
                cell_id=i + 1,
                best_episode_idx=ep_idx,
                fitness_score=float(row["log_b10"]),
                novelty_score=float(row["novelty"]),
                label=f"uv-{row['model_id']}",
                layer_mask=0x0040,
                updated_ms=anchor_timestamp_ms - (4000 - i * 800),
            )
        )

    cert2_ep_idx = len(episodes)
    episodes.append(
        PpleEpisode(
            episode_id=cert2_ep_idx + 1,
            timestamp_ms=anchor_timestamp_ms,
            epoch_id=epoch_id,
            target="PhysProof.TheoryCerts.UvZPrimeLeptoquark.Cert",
            flags=CERT_FLAGS_KERNEL_VERIFIED if cert2_ok else CERT_FLAGS_NOT_CHECKED,
            cu_consumed=0.0,
            commit_or_pin_sha256=c2_bytes,
        )
    )
    cells.append(
        PpleCell(
            cell_id=len(cells),
            best_episode_idx=cert2_ep_idx,
            fitness_score=float(WAVE2_UV_BENCHMARK_ROWS[0]["log_b10"]),
            novelty_score=1.0,
            label="wave2-uvzprimeleptoquark",
            layer_mask=0x0040,
            updated_ms=anchor_timestamp_ms,
        )
    )

    engine_bin_bytes, chain_tip_hex = encode_pple_v1_index(episodes=episodes, cells=cells)
    idx_ok, idx_errs = validate_pple_v1_index_bytes(engine_bin_bytes)
    if not idx_ok:
        raise RuntimeError(f"Generated engine.bin failed self-validation: {idx_errs}")

    # 2. Epoch-1 search-tree DAG shard (`engine-nodes-1.bin`, kind=1, 10 nodes)
    root_label = (
        f"root: wave2-uv-bsm-discovery-sweep sha={sha_tag[:12]}"
        if sha_tag
        else "root: wave2-uv-bsm-discovery-sweep"
    )
    shard_nodes: list[PpleShardNode] = [
        PpleShardNode(
            episode_id=1,
            node_id=0,
            parent_node_id=0xFFFFFFFF,
            summary=root_label,
            status_flags=0x0001,
            score=0.0,
            elapsed_ms=453,
            digest_prefix=c1_bytes[:16],
        )
    ]
    next_nid = 1
    for i, row in enumerate(WAVE2_UV_BENCHMARK_ROWS):
        d_pref = hashlib.sha256(f"node:{sha_tag}:{row['model_id']}".encode("utf-8")).digest()[:16]
        shard_nodes.append(
            PpleShardNode(
                episode_id=i + 2,
                node_id=next_nid,
                parent_node_id=0,
                summary=(
                    f"uv:{row['model_id']} logB10={row['log_b10']:+.3f} "
                    f"dG={row['d_g']:.2f} mdl={row['mdl_prefers']}"
                ),
                status_flags=0x0001,
                score=float(row["log_b10"]),
                elapsed_ms=int(row["elapsed_ms"]),
                digest_prefix=d_pref,
            )
        )
        next_nid += 1

    for neg_label, neg_score in WAVE2_NEGATIVE_CONTROL_ROWS:
        shard_nodes.append(
            PpleShardNode(
                episode_id=cert2_ep_idx + 1,
                node_id=next_nid,
                parent_node_id=0,
                summary=neg_label,
                status_flags=0x0005,
                score=float(neg_score),
                elapsed_ms=1,
                digest_prefix=hashlib.sha256(neg_label.encode("utf-8")).digest()[:16],
            )
        )
        next_nid += 1

    cert2_summary = f"cert2:UvZPrimeLeptoquark nanoda_ok={cert2_ok}"
    if cert2_ok and cert2_decls_checked is not None:
        cert2_summary += f" decls={cert2_decls_checked}"
    shard_nodes.append(
        PpleShardNode(
            episode_id=cert2_ep_idx + 1,
            node_id=next_nid,
            parent_node_id=1,
            summary=cert2_summary,
            status_flags=0x0003 if cert2_ok else 0x0000,
            score=float(WAVE2_UV_BENCHMARK_ROWS[0]["log_b10"]),
            elapsed_ms=int(cert2_verify_ms) if cert2_ok else 0,
            digest_prefix=c2_bytes[:16],
        )
    )

    shard_bin_bytes, shard_digest_hex = encode_pple_v1_shard(epoch_id=epoch_id, nodes=shard_nodes)
    sh_ok, sh_errs = validate_pple_v1_shard_bytes(shard_bin_bytes)
    if not sh_ok:
        raise RuntimeError(f"Generated engine-nodes-{epoch_id}.bin failed self-validation: {sh_errs}")

    return {
        "engine_bin": engine_bin_bytes,
        "engine_nodes_bin": shard_bin_bytes,
        "epoch_id": epoch_id,
        "manifest": {
            "schema": "physproof-pple-fixtures/v1",
            "physproof_sha": sha_tag,
            "contract_sha256": contract_sha256,
            "cert1_sha256": cert1_sha256,
            "cert2_sha256": cert2_sha256,
            "cert1_nanoda_ok": cert1_ok,
            "cert2_nanoda_ok": cert2_ok,
            "anchor_timestamp_ms": anchor_timestamp_ms,
            "engine_bin": {
                "filename": "engine.bin",
                "r2_target": "engine/engine.bin",
                "kind": 0,
                "episodes": len(episodes),
                "cells": len(cells),
                "bytes": len(engine_bin_bytes),
                "sha256": hashlib.sha256(engine_bin_bytes).hexdigest(),
                "chain_tip_sha256": chain_tip_hex,
            },
            "engine_nodes_bin": {
                "filename": f"engine-nodes-{epoch_id}.bin",
                "r2_target": f"engine/engine-nodes-{epoch_id}.bin",
                "kind": 1,
                "epoch_id": epoch_id,
                "nodes": len(shard_nodes),
                "bytes": len(shard_bin_bytes),
                "sha256": hashlib.sha256(shard_bin_bytes).hexdigest(),
                "shard_digest_sha256": shard_digest_hex,
            },
        },
    }


def emit_pple_fixtures_from_repo(
    *,
    physproof_repo: Path,
    out_dir: Path,
    edge_wasm_path: Path | None = None,
    physproof_sha: str | None = None,
    anchor_timestamp_ms: int = DEFAULT_ANCHOR_TIMESTAMP_MS,
    nanoda_verified_sha256: Collection[str] = (),
    cert2_decls_checked: int | None = None,
    cert2_verify_ms: int = 0,
) -> dict[str, Any]:
    """Generate split `PPLE v1` fixtures from a `PhysProof` checkout & verify with `edge.wasm`."""
    c1_sha = _sha256_file_bytes(physproof_repo / CERT1_REL_PATH)
    c2_sha = _sha256_file_bytes(physproof_repo / CERT2_REL_PATH)
    contract_p = physproof_repo / CONTRACT_REL_PATH
    contract_sha = _sha256_file_bytes(contract_p) if contract_p.is_file() else ""
    head_sha = (physproof_sha or _detect_git_head_sha(physproof_repo) or "").strip().lower()

    bundle = generate_split_pple_v1_fixtures(
        cert1_sha256=c1_sha,
        cert2_sha256=c2_sha,
        contract_sha256=contract_sha,
        physproof_sha=head_sha,
        anchor_timestamp_ms=anchor_timestamp_ms,
        nanoda_verified_sha256=nanoda_verified_sha256,
        cert2_decls_checked=cert2_decls_checked,
        cert2_verify_ms=cert2_verify_ms,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    idx_path = out_dir / "engine.bin"
    sh_name = f"engine-nodes-{bundle['epoch_id']}.bin"
    sh_path = out_dir / sh_name
    idx_path.write_bytes(bundle["engine_bin"])
    sh_path.write_bytes(bundle["engine_nodes_bin"])

    manifest = bundle["manifest"]
    if edge_wasm_path is not None:
        idx_edge = verify_pple_with_edge_wasm(bundle["engine_bin"], edge_wasm_path)
        sh_edge = verify_pple_with_edge_wasm(bundle["engine_nodes_bin"], edge_wasm_path)
        manifest["edge_wasm_validation"] = {
            "engine_bin_rc": idx_edge["validate_pple_rc"],
            "engine_nodes_rc": sh_edge["validate_pple_rc"],
            "all_ok": idx_edge["validate_pple_rc"] == 0 and sh_edge["validate_pple_rc"] == 0,
        }
        if not manifest["edge_wasm_validation"]["all_ok"]:
            raise RuntimeError(
                f"edge.wasm::validate_pple failed: {manifest['edge_wasm_validation']}"
            )

    manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    assert_zero_pii(manifest_text, context="pple_fixtures_manifest.json")
    (out_dir / "pple_fixtures_manifest.json").write_text(
        manifest_text, encoding="utf-8", newline="\n"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic split PPLE v1 fixture generator (engine.bin + engine-nodes-1.bin)"
    )
    parser.add_argument("--physproof-repo", required=True, help="Path to PhysProof repository")
    parser.add_argument("--out-dir", required=True, help="Output directory for generated PPLE v1 binaries")
    parser.add_argument(
        "--edge-wasm",
        default=None,
        help="Optional path to physproof-live/src/edge.wasm to run live validate_pple==0 check",
    )
    parser.add_argument("--physproof-sha", default=None, help="Explicit 40-char PhysProof main SHA")
    parser.add_argument("--timestamp-ms", type=int, default=DEFAULT_ANCHOR_TIMESTAMP_MS)
    parser.add_argument(
        "--nanoda-verified-sha256",
        action="append",
        default=[],
        help="SHA-256 of a Cert.lean that a nanoda_lib run accepted (repeatable); others are written as not checked",
    )
    parser.add_argument("--cert2-decls", type=int, default=None, help="Declarations checked in that run of Cert #2")
    parser.add_argument("--cert2-verify-ms", type=int, default=0, help="Duration of that run of Cert #2")
    args = parser.parse_args(argv)

    manifest = emit_pple_fixtures_from_repo(
        physproof_repo=Path(args.physproof_repo).resolve(),
        out_dir=Path(args.out_dir).resolve(),
        edge_wasm_path=Path(args.edge_wasm).resolve() if args.edge_wasm else None,
        physproof_sha=args.physproof_sha,
        anchor_timestamp_ms=args.timestamp_ms,
        nanoda_verified_sha256=args.nanoda_verified_sha256,
        cert2_decls_checked=args.cert2_decls,
        cert2_verify_ms=args.cert2_verify_ms,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
