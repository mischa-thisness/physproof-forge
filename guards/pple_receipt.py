#!/usr/bin/env python3
"""Pure-stdlib Split PPLE v1 Binary Encoder & Class-C Epistemic Receipt Validator.

Implements the exact wire contract from `physproof-live/docs/PPLE_V1_SPEC.md`
plus the `CNL-20261208-2E61` Gate G0-SPDX/G1-MVW2 epistemic integrity mandate:
  - Every off-kernel empirical Wave 2 receipt MUST carry the exact immutable tag:
      `"trust_tier": "class_c_empirical_unverified_by_kernel"`
  - Every serialized artifact MUST pass zero-PII / zero-local-path scrubbing.
  - Binary `engine.bin` (kind=0) matches `edge.wasm::validate_pple` byte-for-byte
    (64-byte header, 96-byte episode records, 32-byte MAP-Elites cells, UTF-8
    string pool, IEEE 802.3 CRC32 trailer).
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED_CLASS_C_TRUST_TIER = "class_c_empirical_unverified_by_kernel"

PII_AND_PATH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("windows_home_path", re.compile(r"[A-Za-z]:\\+Users\\+[^\\\s\"']+", re.IGNORECASE)),
    ("windows_posix_home_path", re.compile(r"[A-Za-z]:/+Users/+[^/\s\"']+", re.IGNORECASE)),
    ("macos_home_path", re.compile(r"/Users/[A-Za-z0-9._-]+/")),
    ("linux_home_path", re.compile(r"/home/[A-Za-z0-9._-]+/")),
    ("local_file_uri", re.compile(r"file:///(?:[A-Za-z]:/|Users/|home/)", re.IGNORECASE)),
    (
        "personal_email",
        re.compile(
            r"\b[A-Za-z0-9._%+-]+@(?:gmail|googlemail|icloud|proton|protonmail|fastmail|yahoo|outlook|hotmail)\.[A-Za-z]{2,}\b",
            re.IGNORECASE,
        ),
    ),
    ("tailscale_fqdn", re.compile(r"\b[A-Za-z0-9-]+\.[A-Za-z0-9-]+\.ts\.net\b", re.IGNORECASE)),
    (
        "private_ipv4",
        re.compile(
            r"\b(?:100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])|192\.168|172\.(?:1[6-9]|2\d|3[01])|10\.\d{1,3})\.\d{1,3}\.\d{1,3}\b"
        ),
    ),
    (
        "secret_token",
        re.compile(
            r"\b(?:ghp_|gho_|github_pat_|cfut_|op_service_account_?|crsr_|whsec_|sk-[A-Za-z0-9]|ya29\.|xox[bpoas]-|AIzaSy)[A-Za-z0-9_.-]{10,}"
            r"|\bAKIA[0-9A-Z]{16}\b"
        ),
    ),
    ("private_key", re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |ED25519 |PGP )?PRIVATE KEY-----")),
)


@dataclass(frozen=True)
class PpleEpisode:
    episode_id: int
    timestamp_ms: int
    epoch_id: int
    target: str
    flags: int  # bit0=verified_pass, bit1=nanoda_ok, bit2=hygiene_ok, bits4..7=layer
    cu_consumed: float
    commit_or_pin_sha256: bytes  # 32 bytes


@dataclass(frozen=True)
class PpleCell:
    cell_id: int
    best_episode_idx: int
    fitness_score: float
    novelty_score: float
    label: str
    layer_mask: int
    updated_ms: int


def find_pii_or_local_paths(text: str) -> list[str]:
    """Return list of privacy / local-path findings in `text` (empty list means clean)."""
    findings: list[str] = []
    for label, rx in PII_AND_PATH_PATTERNS:
        for m in rx.finditer(text):
            findings.append(f"[{label}] {m.group(0)[:48]}")
    return findings


def assert_zero_pii(text: str, context: str = "artifact") -> None:
    findings = find_pii_or_local_paths(text)
    if findings:
        raise ValueError(f"Zero-PII scrub FAILED for {context}: {findings[:5]}")


def encode_pple_v1_index(
    episodes: list[PpleEpisode],
    cells: list[PpleCell],
) -> tuple[bytes, str]:
    """Encode a spec-compliant split PPLE v1 rolling index (`engine.bin`, kind=0).

    Returns `(raw_bytes, chain_tip_hex)`.
    """
    if len(episodes) > 500_000:
        raise ValueError("episode_count exceeds PPLE v1 ceiling (500_000)")
    if len(cells) > 250_000:
        raise ValueError("cell_count exceeds PPLE v1 ceiling (250_000)")

    pool = bytearray()

    def intern(s: str) -> tuple[int, int]:
        assert_zero_pii(s, context="pple_string_pool")
        b = s.encode("utf-8")
        if len(b) > 0xFFFF:
            raise ValueError(f"PPLE string exceeds u16 length: {len(b)}")
        off = len(pool)
        pool.extend(b)
        return off, len(b)

    ep_strs = [intern(ep.target) for ep in episodes]
    cell_strs = [intern(c.label) for c in cells]

    ep_off = 64
    cells_off = ep_off + len(episodes) * 96
    str_off = cells_off + len(cells) * 32
    str_len = len(pool)

    ep_blob = bytearray()
    chain = b"\x00" * 32
    for ep, (t_off, t_len) in zip(episodes, ep_strs):
        if len(ep.commit_or_pin_sha256) != 32:
            raise ValueError("commit_or_pin_sha256 must be exactly 32 bytes")
        ep_blob.extend(
            struct.pack(
                "<QQIIHHf32s32s",
                ep.episode_id,
                ep.timestamp_ms,
                ep.epoch_id,
                t_off,
                t_len,
                ep.flags,
                float(ep.cu_consumed),
                ep.commit_or_pin_sha256,
                chain,
            )
        )
        chain = hashlib.sha256(chain + ep.commit_or_pin_sha256).digest()

    cell_blob = bytearray()
    for cell, (l_off, l_len) in zip(cells, cell_strs):
        if episodes and not (0 <= cell.best_episode_idx < len(episodes)):
            raise ValueError("cell.best_episode_idx out of range")
        cell_blob.extend(
            struct.pack(
                "<IIffIHHQ",
                cell.cell_id,
                cell.best_episode_idx,
                float(cell.fitness_score),
                float(cell.novelty_score),
                l_off,
                l_len,
                cell.layer_mask,
                cell.updated_ms,
            )
        )

    header = struct.pack(
        "<4sHHIIIIII32s",
        b"PPLE",
        1,  # version
        0,  # kind = rolling index
        len(episodes),
        len(cells),
        ep_off,
        cells_off,
        str_off,
        str_len,
        chain,
    )
    assert len(header) == 64

    body = bytes(header) + bytes(ep_blob) + bytes(cell_blob) + bytes(pool)
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("<I", crc), chain.hex()


def validate_pple_v1_index_bytes(raw: bytes) -> tuple[bool, list[str]]:
    """Pure-Python mirror of `edge.wasm::validate_pple` (kind=0) for zero-dep CI."""
    errs: list[str] = []
    if len(raw) < 68:
        return False, ["code=1: file too small (< 68 bytes)"]
    magic, ver, kind, ep_n, cell_n, ep_off, cells_off, str_off, str_len, _tip = struct.unpack_from(
        "<4sHHIIIIII32s", raw, 0
    )
    if magic != b"PPLE":
        errs.append("code=2: bad magic")
    if ver != 1 or kind != 0:
        errs.append(f"code=3: unsupported version={ver} kind={kind}")
    if ep_off < 64 or ep_off % 8 != 0 or ep_off + ep_n * 96 > len(raw) - 4:
        errs.append("code=4: episodes table misaligned/OOB")
    if cells_off < ep_off + ep_n * 96 or cells_off % 8 != 0 or cells_off + cell_n * 32 > len(raw) - 4:
        errs.append("code=5: cells table misaligned/OOB")
    if str_off < cells_off + cell_n * 32 or str_off + str_len + 4 != len(raw):
        errs.append("code=6: string pool / trailer length mismatch")
    expected_crc = zlib.crc32(raw[:-4]) & 0xFFFFFFFF
    actual_crc = struct.unpack_from("<I", raw, len(raw) - 4)[0]
    if expected_crc != actual_crc:
        errs.append(f"code=8: CRC32 mismatch (expected={expected_crc:#x}, actual={actual_crc:#x})")
    try:
        pool_text = raw[str_off : str_off + str_len].decode("utf-8")
        pii = find_pii_or_local_paths(pool_text)
        if pii:
            errs.append(f"pii_in_string_pool: {pii}")
    except UnicodeDecodeError:
        errs.append("code=9: invalid UTF-8 string pool")
    return len(errs) == 0, errs


def build_wave2_class_c_receipt(
    *,
    theory_id: str,
    lean_module: str,
    lean_cert_sha256: str,
    nanoda_wasm_report: dict[str, Any],
    empirical_summary: dict[str, Any],
    negative_controls: dict[str, Any],
    pple_bin_sha256: str,
    pple_chain_tip_sha256: str,
    trial_count_cumulative: int,
    cu_consumed: float = 0.0,
) -> dict[str, Any]:
    """Construct a zero-PII Wave 2 receipt with immutable Class-C trust boundary."""
    receipt: dict[str, Any] = {
        "schema": "physproof-wave2-receipt/v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "trust_tier": REQUIRED_CLASS_C_TRUST_TIER,
        "epistemic_notice": (
            "Empirical likelihood & nested sampling statistics are off-kernel Class C "
            "computations signed for execution provenance only; only the paired "
            "pure-Init Class A algebraic/disjointness certificate is machine-verified "
            "by Lean 4.36 and nanoda_lib 0.4.33 Wasm."
        ),
        "theory_id": theory_id,
        "lean_class_a_certificate": {
            "module": lean_module,
            "source_sha256": lean_cert_sha256,
            "nanoda_wasm": nanoda_wasm_report,
        },
        "empirical_class_c_gauntlet": empirical_summary,
        "planted_negative_controls": negative_controls,
        "trial_ledger": {
            "cumulative_trials": trial_count_cumulative,
        },
        "compute": {
            "cu_consumed": float(cu_consumed),
            "gcp_usd_spent": 0.0,
        },
        "pple_v1": {
            "engine_bin_sha256": pple_bin_sha256,
            "chain_tip_sha256": pple_chain_tip_sha256,
            "attestation_stage": "stage1_unsigned_awaiting_airgapped_engine_attest",
        },
    }
    serialized = json.dumps(receipt, indent=2, sort_keys=True)
    assert_zero_pii(serialized, context="wave2_class_c_receipt")
    return receipt


def validate_wave2_class_c_receipt(receipt: dict[str, Any]) -> tuple[bool, list[str]]:
    """Fail-closed validator for Wave 2 Class-C receipts (`CNL-20261208-2E61` Gate G0-SPDX)."""
    errs: list[str] = []
    if receipt.get("schema") != "physproof-wave2-receipt/v1":
        errs.append(f"unexpected schema: {receipt.get('schema')!r}")
    if receipt.get("trust_tier") != REQUIRED_CLASS_C_TRUST_TIER:
        errs.append(
            f"trust_tier violation: got {receipt.get('trust_tier')!r}, "
            f"required exact {REQUIRED_CLASS_C_TRUST_TIER!r}"
        )
    for req_key in (
        "theory_id",
        "lean_class_a_certificate",
        "empirical_class_c_gauntlet",
        "planted_negative_controls",
        "pple_v1",
    ):
        if req_key not in receipt:
            errs.append(f"missing required key: {req_key}")
    serialized = json.dumps(receipt, sort_keys=True)
    pii = find_pii_or_local_paths(serialized)
    if pii:
        errs.append(f"zero-PII violation: {pii}")
    return len(errs) == 0, errs


def write_receipt(path: Path, receipt: dict[str, Any]) -> None:
    ok, errs = validate_wave2_class_c_receipt(receipt)
    if not ok:
        raise ValueError(f"Refusing to write invalid Wave 2 receipt: {errs}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
