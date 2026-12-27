#!/usr/bin/env python3
"""Gate G0-SPDX Transitive Wheel, Binary, Bundled-Data & Source Firewall (`CNL-20261208-2E61`).

Pure Python >=3.10 standard library (zero third-party dependencies). Enforces:
  1. `pyproject.toml` hygiene:
       - root `[project].dependencies` MUST remain `[]` (zero-dep core invariant);
       - bans `candl` (requires `candl-like==2.2.0`), `autoeft`, `camb`, `cobaya`,
         `ultranest`, `hillipop`, `lollipop`, `matchmakereft`, `matchete`,
         `swyft`, `madjax`, `dsixtools`, `esr`, `polychord`, `pypolychord`.
  2. Source static firewall (`--check-source`):
       - bans forbidden imports (`autoeft`, `camb`, `cobaya`, `ultranest`,
         `hillipop`, `lollipop`, `jax.pure_callback` per CNL-20261208-2E61);
       - bans forbidden redistribution targets (`4tu.nl`, NIST SRD `allascii.txt`,
         `CobayaSampler/bao_data`, `spt_candl_data`, `planck_native_data`);
       - enforces zero PII / zero local workstation home paths across repo files.
  3. Live transitive wheel + dist-info + runtime binary + bundled-data audit (`--check-installed`):
       - inspects EVERY installed distribution in the active Python environment
         via `importlib.metadata` AND `.dist-info` license files;
       - fails closed on any banned package or copyleft/non-commercial package
         license (`GPL`, `AGPL`, `LGPL`, `NonCommercial`, `CC-BY-NC`, `InC-NC`,
         unlicensed/`spdx=null` unknown packages), while explicitly distinguishing
         and recording GCC Runtime Library Exception (`GCC-exception-3.1`) inside
         standard upstream scientific binary wheels (e.g., `scipy` MinGW `libgfortran`);
       - audits bundled data inside `pdg` (`pdg.sqlite` `pdginfo` license row ->
         verified `CC BY 4.0`, requires runtime-only attribution & blocks git
         redistribution into CC0 `PhysProof`) and `flavio` (`data/*.yml` ->
         MIT-licensed, zero copyleft/NC/4TU/NIST-SRD markers);
       - audits all installed native binaries (`.pyd`, `.dll`, `.so`, `.exe`) and
         verifies no forbidden GPL runtime binary (`form`, `tform`, `sage`, `class`)
         is bundled in the MVW2 venv.
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import io
import json
import re
import sqlite3
import sys
import tokenize
import tomllib
from pathlib import Path
from typing import Any

from guards.pple_receipt import find_pii_or_local_paths, validate_wave2_class_c_receipt

BANNED_PACKAGES: frozenset[str] = frozenset(
    {
        "autoeft",
        "candl",  # PyPI naming collision (0.0.7); must use candl-like==2.2.0
        "camb",
        "cobaya",
        "ultranest",
        "hillipop",
        "lollipop",
        "matchmakereft",
        "matchete",
        "swyft",
        "madjax",
        "dsixtools",
        "esr",
        "polychord",
        "pypolychord",
        "sagemath",
        "sage",
        "nocompiler",
        "nullg-nocompiler",
        "cosmopower",
        "cosmopower-jax",
    }
)

BANNED_RUNTIME_BINARIES: frozenset[str] = frozenset(
    {
        "form",
        "form.exe",
        "tform",
        "tform.exe",
        "sage",
        "sage.exe",
        "class",
        "class.exe",
        "libclass.a",
        "nocompiler",
        "nocompiler.exe",
        "nocompiler-rel",
        "nocompiler-rel.exe",
        "nocompiler-typed",
        "nocompiler-typed.exe",
    }
)

# Native binaries by name, including versioned Linux libraries such as `libx.so.5`
NATIVE_BINARY_RE = re.compile(r"\.(?:pyd|dll|exe|a|dylib|so(?:\.\d+)*)$", re.IGNORECASE)

CC_BY_4_CODE_HEADER_RE = re.compile(
    r"(?:SPDX-License-Identifier\s*:\s*CC[- ]BY[- ]4\.0|"
    r"Licensed\s+under\s+(?:the\s+)?(?:CC[- ]BY[- ]4\.0|Creative\s+Commons\s+Attribution\s+4\.0))",
    re.IGNORECASE,
)

ARXIV_ANC_CELL_PROBE_RE = re.compile(
    r"\bcell_probe_membership_cslib_frontier\b|\bCslibFrontier\.Computability\.CellProbe\b"
)

# Source-level forbidden patterns (checked on non-guard, non-test production Python files)
FORBIDDEN_CODE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("forbidden_import_autoeft", re.compile(r"^\s*(?:import|from)\s+autoeft\b", re.MULTILINE)),
    ("forbidden_import_camb", re.compile(r"^\s*(?:import|from)\s+camb\b", re.MULTILINE)),
    ("forbidden_import_cobaya", re.compile(r"^\s*(?:import|from)\s+cobaya\b", re.MULTILINE)),
    ("forbidden_import_ultranest", re.compile(r"^\s*(?:import|from)\s+ultranest\b", re.MULTILINE)),
    ("forbidden_import_hillipop", re.compile(r"^\s*(?:import|from)\s+hillipop\b", re.MULTILINE)),
    ("forbidden_import_lollipop", re.compile(r"^\s*(?:import|from)\s+lollipop\b", re.MULTILINE)),
    ("banned_jax_pure_callback", re.compile(r"\bjax\.pure_callback\b|\bpure_callback\s*\(")),
    ("banned_4tu_dataset", re.compile(r"4tu\.nl|InC-NC", re.IGNORECASE)),
    ("banned_nist_srd_bulk", re.compile(r"allascii\.txt", re.IGNORECASE)),
    ("banned_spdx_null_repo", re.compile(r"CobayaSampler/bao_data|spt_candl_data|planck_native_data|PantheonPlusSH0ES|DES-SN5YR|DR6-ACT-lite|act_dr6_mflike")),
    ("banned_zenodo_11399276_nc_nd", re.compile(r"\b11399276\b|CC-BY-NC-ND", re.IGNORECASE)),
    ("banned_cosmopower_gpl", re.compile(r"\bcosmopower(?:[-_]jax)?\b", re.IGNORECASE)),
    # CNL-20261209-F1FD fail-closed NoCompiler / copyleft / nightly rustc_private firewall
    ("banned_nocompiler_ref", re.compile(r"\b(?:nullg[-_])?nocompiler\b|h5i-dev/NoCompiler", re.IGNORECASE)),
    ("banned_specfloat_lgpl", re.compile(r"\bSpecFloat\.lean\b", re.IGNORECASE)),
    ("banned_rustc_private", re.compile(r"\brustc_private\b")),
    (
        "banned_copyleft_spdx_code",
        re.compile(r"\b(?:[AL]GPL(?:[-v][23](?:\.\d)?)?|GPL-[23](?:\.\d)?|GPLv[23])\b", re.IGNORECASE),
    ),
    # DR-20261215-97B8 hard CC-BY-4.0 / arXiv-anc clean-room provenance firewall
    ("banned_cc_by_4_code_header", CC_BY_4_CODE_HEADER_RE),
    ("banned_arxiv_2612_15100_anc_cell_probe", ARXIV_ANC_CELL_PROBE_RE),
)

FORBIDDEN_LEAN_CLEANROOM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "banned_cc_by_4_lean_header",
        re.compile(r"\bCC[- ]BY[- ]4\.0\b|Creative\s+Commons\s+Attribution\s+4\.0", re.IGNORECASE),
    ),
    ("banned_arxiv_2612_15100_anc_cell_probe", ARXIV_ANC_CELL_PROBE_RE),
    (
        "banned_copyleft_spdx_code",
        re.compile(r"\b(?:[AL]GPL(?:[-v][23](?:\.\d)?)?|GPL-[23](?:\.\d)?|GPLv[23])\b", re.IGNORECASE),
    ),
)

MANIFEST_DENYLIST_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("banned_nocompiler_manifest", re.compile(r"\b(?:nullg[-_])?nocompiler\b|h5i-dev/NoCompiler", re.IGNORECASE)),
    ("banned_specfloat_lgpl_manifest", re.compile(r"\bSpecFloat\.lean\b", re.IGNORECASE)),
    ("banned_rustc_private_manifest", re.compile(r"\brustc_private\b")),
    ("banned_lgpl_manifest", re.compile(r"\bLGPL(?:v[23])?\b", re.IGNORECASE)),
    ("banned_gpl_manifest", re.compile(r"\b(?:A?GPL(?:v[23]|-[23](?:\.\d)?)?)\b", re.IGNORECASE)),
    (
        "banned_cslib_frontier_cell_probe_manifest",
        re.compile(
            r"\bcell_probe_membership_cslib_frontier\b|cslib-community/cslib-frontier|\bCslibFrontier\.Computability\.CellProbe\b",
            re.IGNORECASE,
        ),
    ),
    (
        "banned_cc_by_4_code_header_manifest",
        re.compile(r"SPDX-License-Identifier\s*:\s*CC[- ]BY[- ]4\.0", re.IGNORECASE),
    ),
)

PERMISSIVE_TOKEN_RE = re.compile(
    r"(?:\b(?:mit|bsd|psf|isc|0bsd|cc0|zlib|mpl-2\.0|unlicense)\b"
    r"|apache[- ]2\.0|apache software license|apache license"
    r"|python software foundation|mozilla public license 2\.0|public domain"
    r"|permission is hereby granted,\s*free of charge"
    r"|redistribution and use in source and binary forms"
    r"|license agreement for matplotlib)",
    re.IGNORECASE,
)

COPYLEFT_OR_RESTRICTED_RE = re.compile(
    r"\b(?:AGPL(?:v[23])?|GNU\s+Affero|GPLv[23]|GPL-[23]|GNU\s+General\s+Public\s+License|"
    r"LGPL(?:v[23])?|GNU\s+Lesser\s+General\s+Public|NonCommercial|CC-BY-NC|InC-NC|"
    r"All\s+Rights\s+Reserved\s+-\s+Non-Commercial)\b",
    re.IGNORECASE,
)

GCC_RUNTIME_EXCEPTION_RE = re.compile(
    r"GCC\s+Runtime\s+Library\s+Exception|GCC-exception-3\.1|libgfortran|libgcc|libstdc\+\+|libquadmath|libgomp",
    re.IGNORECASE,
)

DUAL_LICENSE_PERMISSIVE_OR_GPL_RE = re.compile(
    r"\b(?:FTL|MIT|BSD-2-Clause|BSD-3-Clause|Apache-2\.0)\s+OR\s+GPL-[23]\.0",
    re.IGNORECASE,
)

# Historical CNRI Python 1.6.1 choice-of-law clause embedded in BSD/PSF packages (e.g., pandas manylinux)
CNRI_PYTHON_HISTORICAL_RE = re.compile(
    r"previously\s+distributed\s+under\s+the\s+GNU\s+General\s+Public\s+License\s*\(GPL\)",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Gate G0-SPDX Zero-Byte Non-CC0 Dataset & Surface Firewall (`CNL-20261214-15F6`)
# ---------------------------------------------------------------------------
SPDX_SURFACES: frozenset[str] = frozenset(
    {"physproof_cc0", "r2_public", "forge_runtime", "ephemeral_tmp"}
)

SPDX_TIER_CC0 = "CC0_PUBLIC_DOMAIN"
SPDX_TIER_PERMISSIVE = "PERMISSIVE_RUNTIME"
SPDX_TIER_CC_BY_4 = "CC_BY_4_RUNTIME_ONLY"
SPDX_TIER_SPDX_NULL = "SPDX_NULL_EPHEMERAL_TMP_ONLY"
SPDX_TIER_HARD_BLOCKED = "HARD_BLOCKED"

_CC0_TOKENS_NORM: frozenset[str] = frozenset(
    {"cc0-1.0", "cc0", "cc-zero", "17 u.s.c. § 105", "17 u.s.c. 105", "17-usc-105", "us-pd-17usc105"}
)
_PERMISSIVE_EXACT_NORM: frozenset[str] = frozenset(
    {"mit", "mit-license", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "0bsd", "unlicense"}
)
_CC_BY_4_NORM: frozenset[str] = frozenset({"cc-by-4.0", "cc by 4.0", "cc-by-4"})
_SPDX_NULL_NORM: frozenset[str] = frozenset({"", "null", "none", "spdx=null", "noassertion", "unlicensed"})

HARD_BLOCKED_DATASET_RE = re.compile(
    r"(?:4tu\.nl|InC-NC|CC-BY-NC-ND|CC-BY-NC|NonCommercial|allascii\.txt|NIST\s+SRD|"
    r"\b11399276\b|\b23298119\b|\bcosmopower(?:[-_]jax)?\b|"
    r"\b(?:A?GPL(?:v[23]|-[23](?:\.\d)?)?|LGPL(?:[-v][23](?:\.\d)?)?)\b)",
    re.IGNORECASE,
)

SPDX_NULL_REPO_RE = re.compile(
    r"(?:PantheonPlusSH0ES|DES-SN5YR|CobayaSampler/bao_data|bao_data|DR6-ACT-lite|"
    r"act_dr6_mflike|spt_candl_data|planck_native_data)",
    re.IGNORECASE,
)

CC_BY_4_SURFACE_RE = re.compile(r"\bCC[- ]BY[- ]4\.0\b", re.IGNORECASE)

RAW_ARCHIVE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".hdf5",
        ".h5",
        ".root",
        ".gwf",
        ".sqlite",
        ".sqlite3",
        ".parquet",
        ".npz",
        ".fits",
        ".tgz",
    }
)

DATASET_POLICY_REGISTRY: dict[str, dict[str, str]] = {
    # Public-domain / CC0-1.0 archives (still zeroBundledRawData=true in CC0 PhysProof git!)
    "nist-shalm-2015": {"spdx": "17 U.S.C. § 105", "tier": SPDX_TIER_CC0},
    "nist-bierhorst-2018": {"spdx": "17 U.S.C. § 105", "tier": SPDX_TIER_CC0},
    "cern-cms-30522": {"spdx": "CC0-1.0", "tier": SPDX_TIER_CC0},
    "cern-cms-30555": {"spdx": "CC0-1.0", "tier": SPDX_TIER_CC0},
    "cern-atlas-160011": {"spdx": "CC0-1.0", "tier": SPDX_TIER_CC0},
    "gwosc-strain-cc0": {"spdx": "CC0-1.0", "tier": SPDX_TIER_CC0},
    "lvk-bayeswave-glitches": {"spdx": "CC0-1.0", "tier": SPDX_TIER_CC0},
    # Permissive runtime libraries & datasets (MIT / Apache-2.0 / BSD-3-Clause)
    "candl-data": {"spdx": "MIT", "tier": SPDX_TIER_PERMISSIVE},
    "union3-v1.0.1": {"spdx": "MIT", "tier": SPDX_TIER_PERMISSIVE},
    "zenodo-17018009-gw250114-tgr": {"spdx": "MIT", "tier": SPDX_TIER_PERMISSIVE},
    "blackjax": {"spdx": "Apache-2.0", "tier": SPDX_TIER_PERMISSIVE},
    "desilike": {"spdx": "BSD-3-Clause", "tier": SPDX_TIER_PERMISSIVE},
    # Runtime-only CC-BY-4.0 archives (0 B in PhysProof & public R2; ATTRIBUTION.json + hash required)
    "zenodo-17602505-gwtc4-pe": {"spdx": "CC-BY-4.0", "tier": SPDX_TIER_CC_BY_4},
    "zenodo-16740117-o4a-sens": {"spdx": "CC-BY-4.0", "tier": SPDX_TIER_CC_BY_4},
    "zenodo-19771461-act-dr6": {"spdx": "CC-BY-4.0", "tier": SPDX_TIER_CC_BY_4},
    "desi-dr1-dr2-bao": {"spdx": "CC-BY-4.0", "tier": SPDX_TIER_CC_BY_4},
    "zenodo-20768087-ibm-qpu": {"spdx": "CC-BY-4.0", "tier": SPDX_TIER_CC_BY_4},
    "zenodo-17817109-ion-qpu": {"spdx": "CC-BY-4.0", "tier": SPDX_TIER_CC_BY_4},
    "zenodo-23683180-shadows": {"spdx": "CC-BY-4.0", "tier": SPDX_TIER_CC_BY_4},
    "zenodo-14641262-quera": {"spdx": "CC-BY-4.0", "tier": SPDX_TIER_CC_BY_4},
    "zenodo-23339851-geopump": {"spdx": "CC-BY-4.0", "tier": SPDX_TIER_CC_BY_4},
    "zenodo-24031814-osiris": {"spdx": "CC-BY-4.0", "tier": SPDX_TIER_CC_BY_4},
    "pdg-sqlite": {"spdx": "CC-BY-4.0", "tier": SPDX_TIER_CC_BY_4},
    # spdx=null repos strictly confined to ephemeral wiped /tmp
    "pantheonplus-shoes": {"spdx": "spdx=null", "tier": SPDX_TIER_SPDX_NULL},
    "des-sn5yr": {"spdx": "spdx=null", "tier": SPDX_TIER_SPDX_NULL},
    "cobaya-bao-data": {"spdx": "spdx=null", "tier": SPDX_TIER_SPDX_NULL},
    "dr6-act-lite": {"spdx": "spdx=null", "tier": SPDX_TIER_SPDX_NULL},
    "act-dr6-mflike": {"spdx": "spdx=null", "tier": SPDX_TIER_SPDX_NULL},
    # Hard-blocked everywhere (NC-ND / GPLv3 / 4TU / InC-NC / NIST SRD / PDF-only trap)
    "zenodo-11399276": {"spdx": "CC-BY-NC-ND-4.0", "tier": SPDX_TIER_HARD_BLOCKED},
    "zenodo-23298119": {"spdx": "PDF-ONLY-NO-SHOTS", "tier": SPDX_TIER_HARD_BLOCKED},
    "cosmopower-jax": {"spdx": "GPL-3.0", "tier": SPDX_TIER_HARD_BLOCKED},
    "4tu-bell": {"spdx": "InC-NC", "tier": SPDX_TIER_HARD_BLOCKED},
    "nist-srd-allascii": {"spdx": "NIST-SRD", "tier": SPDX_TIER_HARD_BLOCKED},
}

_SHA256_OR_MD5_RE = re.compile(r"^(?:[0-9a-f]{64}|[0-9a-f]{32})$", re.IGNORECASE)
# Not a hostname: `self.local`, `threading.local` and calls such as `ctx.local(...)`
_LOCAL_HOSTNAME_RE = re.compile(
    r"\b(?!(?:self|cls|this|threading)\.|[A-Za-z0-9]+\.\w+\()[A-Za-z0-9-]+\.(?:local|lan|home\.arpa|internal)\b",
    re.IGNORECASE,
)
_PY_TEXT_TOKENS: frozenset[str] = frozenset({"STRING", "COMMENT", "FSTRING_MIDDLE", "TSTRING_MIDDLE"})


def _has_local_hostname(file_name: str, txt: str) -> bool:
    """Search a file for local hostnames; `x.local` in program code is an attribute, not a hostname."""
    suffix = Path(file_name).suffix.lower()
    if suffix == ".py":
        try:
            tokens = list(tokenize.generate_tokens(io.StringIO(txt).readline))
        except (tokenize.TokenError, SyntaxError):
            pass  # not valid Python: search the whole text
        else:
            txt = "\n".join(t.string for t in tokens if tokenize.tok_name[t.type] in _PY_TEXT_TOKENS)
    elif suffix == ".lean":
        txt = re.sub(r"\.Internal\b", " ", txt)  # Lean namespace or structure field, always capitalized
    return bool(_LOCAL_HOSTNAME_RE.search(txt))


_SPDX_TIER_STRICTNESS: dict[str, int] = {
    SPDX_TIER_CC0: 0,
    SPDX_TIER_PERMISSIVE: 1,
    SPDX_TIER_CC_BY_4: 2,
    SPDX_TIER_SPDX_NULL: 3,
    SPDX_TIER_HARD_BLOCKED: 4,
}

CC_BY_4_KNOWN_ARCHIVE_RE = re.compile(
    r"(?:\b(?:17602505|16740117|19771461|20768087|17817109|23683180|14641262|23339851|24031814)\b|"
    r"data\.desi\.lbl\.gov|pdg\.sqlite)",
    re.IGNORECASE,
)

PERMISSIVE_KNOWN_ARCHIVE_RE = re.compile(
    r"(?:\b(?:15825522|17018009)\b|candl_data|union3_release)",
    re.IGNORECASE,
)


def _classify_declared_spdx(spdx: str | None) -> str:
    if spdx is None:
        return SPDX_TIER_SPDX_NULL
    if HARD_BLOCKED_DATASET_RE.search(spdx):
        return SPDX_TIER_HARD_BLOCKED
    norm = re.sub(r"\s+", " ", spdx.strip()).lower()
    if norm in _SPDX_NULL_NORM:
        return SPDX_TIER_SPDX_NULL
    if norm in _CC0_TOKENS_NORM:
        return SPDX_TIER_CC0
    if norm in _CC_BY_4_NORM:
        return SPDX_TIER_CC_BY_4
    if norm in _PERMISSIVE_EXACT_NORM:
        return SPDX_TIER_PERMISSIVE
    return SPDX_TIER_HARD_BLOCKED


def _lookup_known_dataset_tier(dataset_id: str, source_ref: str) -> str | None:
    did_norm = dataset_id.strip().lower()
    tiers: list[str] = []
    if did_norm in DATASET_POLICY_REGISTRY:
        tiers.append(DATASET_POLICY_REGISTRY[did_norm]["tier"])
    ref_text = f"{dataset_id} {source_ref}"
    if HARD_BLOCKED_DATASET_RE.search(ref_text):
        tiers.append(SPDX_TIER_HARD_BLOCKED)
    if SPDX_NULL_REPO_RE.search(ref_text):
        tiers.append(SPDX_TIER_SPDX_NULL)
    if CC_BY_4_KNOWN_ARCHIVE_RE.search(ref_text):
        tiers.append(SPDX_TIER_CC_BY_4)
    if PERMISSIVE_KNOWN_ARCHIVE_RE.search(ref_text):
        tiers.append(SPDX_TIER_PERMISSIVE)
    if not tiers:
        return None
    return max(tiers, key=lambda t: _SPDX_TIER_STRICTNESS[t])


def classify_spdx_policy(
    spdx: str | None,
    *,
    dataset_id: str = "",
    source_ref: str = "",
) -> str:
    """Fail-closed SPDX tier classifier (always enforces the stricter of registry vs declared)."""
    declared_tier = _classify_declared_spdx(spdx)
    known_tier = _lookup_known_dataset_tier(dataset_id, source_ref)
    if known_tier is not None and _SPDX_TIER_STRICTNESS[known_tier] > _SPDX_TIER_STRICTNESS[declared_tier]:
        return known_tier
    return declared_tier


def validate_dataset_provenance_entry(
    entry: dict[str, Any],
) -> tuple[bool, list[str], str]:
    """Enforce zero-byte non-CC0, `/tmp`-only `spdx=null`, and hard-block firewall rules."""
    errs: list[str] = []
    dataset_id = str(entry.get("dataset_id", "")).strip()
    source_ref = str(entry.get("source_ref", "")).strip()
    spdx_raw = entry.get("spdx")
    spdx_val = None if spdx_raw is None else str(spdx_raw)
    surface = str(entry.get("target_surface", "")).strip()
    raw_bytes = entry.get("raw_bytes_in_target", 0)
    zero_bundled = entry.get("zero_bundled_raw_data")
    storage_path = str(entry.get("storage_path", "")).strip()
    wiped_on_exit = entry.get("wiped_on_exit")
    attribution_present = bool(entry.get("attribution_json_present", False))
    checksum = str(entry.get("checksum", "")).strip()

    tier = classify_spdx_policy(spdx_val, dataset_id=dataset_id, source_ref=source_ref)
    declared_tier = _classify_declared_spdx(spdx_val)
    known_tier = _lookup_known_dataset_tier(dataset_id, source_ref)
    if known_tier is not None and _SPDX_TIER_STRICTNESS[declared_tier] < _SPDX_TIER_STRICTNESS[known_tier]:
        errs.append(
            f"spdx_tier_laundering_mismatch: dataset_id={dataset_id!r} declared {spdx_val!r} "
            f"({declared_tier}) weaker than known registry tier {known_tier}"
        )

    if not dataset_id:
        errs.append("missing dataset_id")
    if surface not in SPDX_SURFACES:
        errs.append(f"invalid target_surface: {surface!r} (expected one of {sorted(SPDX_SURFACES)})")
    if not isinstance(raw_bytes, int) or isinstance(raw_bytes, bool) or raw_bytes < 0:
        errs.append(f"raw_bytes_in_target must be non-negative int, got {raw_bytes!r}")
        raw_bytes = 0

    if tier == SPDX_TIER_HARD_BLOCKED:
        errs.append(
            f"hard_blocked_license_or_dataset: dataset_id={dataset_id!r} spdx={spdx_val!r} "
            f"source_ref={source_ref!r} is forbidden on ALL surfaces"
        )
    elif tier == SPDX_TIER_SPDX_NULL:
        if surface != "ephemeral_tmp":
            errs.append(
                f"spdx_null_surface_violation: dataset_id={dataset_id!r} (spdx=null) is strictly "
                f"confined to ephemeral wiped /tmp, forbidden on surface={surface!r}"
            )
        if not storage_path.startswith("/tmp/") or ".." in storage_path.split("/"):
            errs.append(
                f"spdx_null_path_violation: storage_path={storage_path!r} must reside strictly under /tmp/"
            )
        if wiped_on_exit is not True:
            errs.append(
                f"spdx_null_wipe_violation: dataset_id={dataset_id!r} must set wiped_on_exit=True"
            )
    elif tier == SPDX_TIER_CC_BY_4:
        if surface in ("physproof_cc0", "r2_public"):
            errs.append(
                f"non_cc0_zero_byte_violation: CC-BY-4.0 dataset {dataset_id!r} forbidden on {surface!r} "
                f"(0 B non-CC0 in PhysProof & public R2)"
            )
        if not attribution_present:
            errs.append(
                f"cc_by_4_missing_attribution: dataset_id={dataset_id!r} requires attribution_json_present=True"
            )
        if not _SHA256_OR_MD5_RE.match(checksum):
            errs.append(
                f"cc_by_4_missing_checksum: dataset_id={dataset_id!r} requires valid SHA-256 or MD5 pin"
            )
    elif tier == SPDX_TIER_PERMISSIVE:
        if surface in ("physproof_cc0", "r2_public") and raw_bytes > 0:
            errs.append(
                f"non_cc0_zero_byte_violation: permissive dataset {dataset_id!r} ({spdx_val!r}) "
                f"has {raw_bytes} B > 0 on {surface!r}"
            )
    elif tier == SPDX_TIER_CC0:
        if surface == "physproof_cc0":
            if zero_bundled is not True:
                errs.append(
                    f"cc0_zero_bundled_raw_violation: dataset_id={dataset_id!r} must enforce zero_bundled_raw_data=True"
                )
            if raw_bytes > 0:
                errs.append(
                    f"cc0_raw_bytes_in_git_violation: dataset_id={dataset_id!r} has {raw_bytes} B raw data in git"
                )

    serialized = json.dumps(entry, sort_keys=True)
    for hit in find_pii_or_local_paths(serialized):
        errs.append(f"zero_pii_violation: {hit}")
    if _LOCAL_HOSTNAME_RE.search(serialized):
        errs.append("zero_pii_violation: local_hostname_detected")

    return len(errs) == 0, errs, tier


def audit_zero_byte_surface(
    target_dir: Path,
    *,
    surface: str = "physproof_cc0",
    extra_pii_terms: list[str] | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Scan a directory tree (`physproof_cc0`, `r2_public`, or `forge_runtime`) for G0-SPDX & PII.

    Fails closed on:
      - bundled raw archive files (`.hdf5`, `.h5`, `.root`, `.gwf`, `.sqlite`, `.parquet`, `.npz`, `.tar.gz`);
      - hard-blocked licenses/datasets (`CC-BY-NC-ND`, `CC-BY-NC`, `InC-NC`, `4tu.nl`, `11399276`,
        `cosmopower-jax`, `GPL`/`AGPL`/`LGPL`, `allascii.txt`);
      - `spdx=null` repos (`PantheonPlusSH0ES`, `DES-SN5YR`, `CobayaSampler/bao_data`, `DR6-ACT-lite`);
      - `CC-BY-4.0` content on `physproof_cc0` or `r2_public`;
      - PII, local home paths, private IPs, Tailscale FQDNs, workstation hostnames, secrets,
        or caller-provided `extra_pii_terms`.
    """
    if surface not in ("physproof_cc0", "r2_public", "forge_runtime"):
        return False, [f"unsupported surface for directory audit: {surface!r}"], {}
    if not target_dir.is_dir():
        return False, [f"surface directory does not exist: {target_dir.name}"], {}

    skip_dirs = {".git", ".claude", ".lake", "__pycache__", "node_modules", ".venv", "venv", "target"}
    errors: list[str] = []
    files_scanned = 0

    for p in sorted(target_dir.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(target_dir).parts
        if any(part in skip_dirs for part in rel_parts):
            continue
        rel = p.relative_to(target_dir).as_posix()
        files_scanned += 1
        lower_name = p.name.lower()

        # 1. Raw archive extension block on CC0 & public R2 surfaces
        if surface in ("physproof_cc0", "r2_public"):
            if p.suffix.lower() in RAW_ARCHIVE_EXTENSIONS or lower_name.endswith(".tar.gz"):
                errors.append(f"{rel}: [bundled_raw_archive_forbidden] raw archive forbidden on {surface}")
                continue

        # 2. Text content license-firewall & zero-PII scan
        try:
            raw = p.read_bytes()
        except OSError as exc:
            errors.append(f"{rel}: unreadable file ({exc.__class__.__name__})")
            continue
        # Skip binary files for regex scanning after extension checks
        if b"\x00" in raw[:4096]:
            continue
        txt = raw.decode("utf-8", errors="replace")

        for hit in find_pii_or_local_paths(txt):
            errors.append(f"{rel}: [zero_pii] {hit}")
        if _has_local_hostname(p.name, txt):
            errors.append(f"{rel}: [zero_pii] local_hostname_detected")
        if extra_pii_terms:
            for term in extra_pii_terms:
                t = term.strip()
                if t and re.search(rf"\b{re.escape(t)}\b", txt, re.IGNORECASE):
                    errors.append(f"{rel}: [zero_pii] redacted_term_detected")

        m_hard = HARD_BLOCKED_DATASET_RE.search(txt)
        if m_hard:
            ln = txt.count("\n", 0, m_hard.start()) + 1
            errors.append(f"{rel}:{ln}: [hard_blocked_spdx] `{m_hard.group(0).strip()}`")

        m_null = SPDX_NULL_REPO_RE.search(txt)
        if m_null:
            ln = txt.count("\n", 0, m_null.start()) + 1
            errors.append(
                f"{rel}:{ln}: [spdx_null_outside_tmp] `{m_null.group(0).strip()}` forbidden on {surface}"
            )

        if surface in ("physproof_cc0", "r2_public"):
            m_ccby = CC_BY_4_SURFACE_RE.search(txt)
            if m_ccby:
                ln = txt.count("\n", 0, m_ccby.start()) + 1
                errors.append(
                    f"{rel}:{ln}: [non_cc0_cc_by_4_forbidden] `{m_ccby.group(0).strip()}` forbidden on {surface}"
                )
        elif surface == "forge_runtime":
            m_ccby_hdr = CC_BY_4_CODE_HEADER_RE.search(txt)
            if m_ccby_hdr:
                ln = txt.count("\n", 0, m_ccby_hdr.start()) + 1
                errors.append(
                    f"{rel}:{ln}: [banned_cc_by_4_code_header] `{m_ccby_hdr.group(0).strip()}` forbidden on {surface}"
                )

        m_anc = ARXIV_ANC_CELL_PROBE_RE.search(txt)
        if m_anc:
            ln = txt.count("\n", 0, m_anc.start()) + 1
            errors.append(
                f"{rel}:{ln}: [banned_arxiv_2612_15100_anc_cell_probe] `{m_anc.group(0).strip()}` forbidden on {surface}"
            )

    if files_scanned == 0:
        errors.append("no files to scan in the surface directory (refusing no-op pass)")

    return len(errors) == 0, errors, {"surface": surface, "files_scanned": files_scanned}


def _canonical_pkg_name(raw: str) -> str:
    base = re.split(r"[<>=!~;\[\s]", raw.strip(), maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", base).lower()


def audit_pyproject(repo: Path) -> tuple[bool, list[str], dict[str, Any]]:
    """Enforce root `dependencies = []`, candl-like pin, and zero banned packages."""
    pp = repo / "pyproject.toml"
    if not pp.is_file():
        return False, ["pyproject.toml missing"], {}

    data = tomllib.loads(pp.read_text(encoding="utf-8"))
    project = data.get("project", {})
    root_deps = project.get("dependencies", [])
    opt_deps = project.get("optional-dependencies", {})
    build_reqs = data.get("build-system", {}).get("requires", [])
    dep_groups = data.get("dependency-groups", {})
    errors: list[str] = []

    if root_deps != []:
        errors.append(
            f"root [project].dependencies MUST be [] (zero-dep core invariant), found: {root_deps!r}"
        )

    for spec in build_reqs:
        if isinstance(spec, str) and _canonical_pkg_name(spec) in BANNED_PACKAGES:
            errors.append(f"banned package in [build-system].requires: {spec!r}")

    all_opt_specs: list[tuple[str, str]] = []
    for extra, specs in opt_deps.items():
        for spec in specs:
            all_opt_specs.append((extra, spec))
            cname = _canonical_pkg_name(spec)
            if cname in BANNED_PACKAGES:
                errors.append(f"banned package in optional extra [{extra}]: {spec!r}")

    if isinstance(dep_groups, dict):
        for grp, specs in dep_groups.items():
            if not isinstance(specs, list):
                continue
            for spec in specs:
                if isinstance(spec, str) and _canonical_pkg_name(spec) in BANNED_PACKAGES:
                    errors.append(f"banned package in dependency-groups [{grp}]: {spec!r}")

    mvw2_specs = opt_deps.get("wave2-mvw2", [])
    if mvw2_specs and not any(s.strip() == "candl-like==2.2.0" for s in mvw2_specs):
        errors.append("optional extra [wave2-mvw2] must explicitly pin `candl-like==2.2.0`")

    summary = {
        "root_dependencies_empty": root_deps == [],
        "optional_extras": sorted(opt_deps.keys()),
        "wave2_mvw2_count": len(mvw2_specs),
    }
    return len(errors) == 0, errors, summary


def audit_source_tree(repo: Path) -> tuple[bool, list[str], dict[str, Any]]:
    """Static source firewall: banned imports/APIs/datasets + zero PII/local paths."""
    errors: list[str] = []
    scanned = 0
    excluded_self = {"guards/spdx_audit.py", "guards/pple_receipt.py"}
    skip_dirs = {
        ".git",
        ".claude",
        ".venv",
        "venv",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".lake",
        "__pycache__",
        "build",
        "dist",
        "out",
    }

    for p in sorted(repo.rglob("*.py")):
        rel = p.relative_to(repo).as_posix()
        if any(part in skip_dirs or part.endswith(".egg-info") for part in p.relative_to(repo).parts):
            continue
        scanned += 1
        txt = p.read_text(encoding="utf-8", errors="replace")

        # Zero PII / local paths across ALL python files (skip unit test negative-control literals)
        if not rel.startswith("tests/"):
            for hit in find_pii_or_local_paths(txt):
                errors.append(f"{rel}: zero-PII violation {hit}")

        if rel in excluded_self or rel.startswith("tests/"):
            continue

        for label, rx in FORBIDDEN_CODE_PATTERNS:
            for m in rx.finditer(txt):
                ln = txt.count("\n", 0, m.start()) + 1
                errors.append(f"{rel}:{ln}: [{label}] `{m.group(0).strip()}`")

    # Audit clean-room .lean source files (blocks CC-BY-4.0 code headers & arXiv:2612.15100 anc/ imports)
    lean_files_scanned = 0
    for p in sorted(repo.rglob("*.lean")):
        rel = p.relative_to(repo).as_posix()
        if any(part in skip_dirs or part.endswith(".egg-info") for part in p.relative_to(repo).parts):
            continue
        if rel.startswith("tests/"):
            continue
        lean_files_scanned += 1
        txt = p.read_text(encoding="utf-8", errors="replace")
        for hit in find_pii_or_local_paths(txt):
            errors.append(f"{rel}: zero-PII violation {hit}")
        for label, rx in FORBIDDEN_LEAN_CLEANROOM_PATTERNS:
            for m in rx.finditer(txt):
                ln = txt.count("\n", 0, m.start()) + 1
                errors.append(f"{rel}:{ln}: [{label}] `{m.group(0).strip()}`")

    # Also audit .github/ workflow YAML files for zero-PII / local paths / secret tokens
    gh_dir = repo / ".github"
    if gh_dir.is_dir():
        for p in sorted(list(gh_dir.rglob("*.yml")) + list(gh_dir.rglob("*.yaml"))):
            rel = p.relative_to(repo).as_posix()
            txt = p.read_text(encoding="utf-8", errors="replace")
            for hit in find_pii_or_local_paths(txt):
                errors.append(f"{rel}: zero-PII violation {hit}")

    # Manifest & submodule firewall (CNL-20261209-F1FD): zero NoCompiler / SpecFloat.lean / rustc_private / LGPL / GPL
    manifest_names = {
        ".gitmodules",
        "pyproject.toml",
        "Cargo.toml",
        "Cargo.lock",
        "lakefile.toml",
        "lakefile.lean",
        "lake-manifest.json",
        "rust-toolchain.toml",
    }
    manifests_scanned = 0
    manifest_skip_dirs = skip_dirs | {"target", "docs", "tests"}
    for p in sorted(repo.rglob("*")):
        if not p.is_file() or p.name not in manifest_names:
            continue
        if any(part in manifest_skip_dirs for part in p.relative_to(repo).parts):
            continue
        manifests_scanned += 1
        rel = p.relative_to(repo).as_posix()
        txt = p.read_text(encoding="utf-8", errors="replace")
        for label, rx in MANIFEST_DENYLIST_PATTERNS:
            for m in rx.finditer(txt):
                ln = txt.count("\n", 0, m.start()) + 1
                errors.append(f"{rel}:{ln}: [{label}] `{m.group(0).strip()}`")

    if scanned + lean_files_scanned + manifests_scanned == 0:
        errors.append("no Python, Lean or manifest files found under --repo (refusing no-op pass)")

    return len(errors) == 0, errors, {
        "python_files_scanned": scanned,
        "lean_files_scanned": lean_files_scanned,
        "manifests_scanned": manifests_scanned,
    }


def _classify_dist(dist: md.Distribution) -> dict[str, Any]:
    name = dist.metadata.get("Name") or "unknown"
    cname = _canonical_pkg_name(name)
    ver = dist.version
    lic_expr = (dist.metadata.get("License-Expression") or "").strip()
    lic_hdr = (dist.metadata.get("License") or "").strip()
    classifiers = [
        c for c in (dist.metadata.get_all("Classifier") or []) if c.startswith("License ::")
    ]

    # Collect dist-info license texts when metadata alone isn't an explicit SPDX expression
    dist_files = [str(f) for f in (dist.files or [])]
    lic_files = [
        f
        for f in dist_files
        if ".dist-info" in f and any(k in f.upper() for k in ("LICENSE", "LICENCE", "COPYING"))
    ]
    lic_file_texts: list[str] = []
    for lf in lic_files:
        try:
            lic_file_texts.append(Path(dist.locate_file(lf)).read_text(encoding="utf-8", errors="replace"))
        except OSError:
            pass

    combined_meta = "\n".join([lic_expr, lic_hdr, "\n".join(classifiers)])
    combined_all = combined_meta + "\n" + "\n".join(lic_file_texts)

    # Executables have no extension on Linux and macOS, so the banned names are looked up among all files
    bad_bins = [f for f in dist_files if Path(f).name.lower() in BANNED_RUNTIME_BINARIES]
    binaries = [f for f in dist_files if NATIVE_BINARY_RE.search(f) or f in bad_bins]

    status = "PASS"
    notes: list[str] = []
    spdx_label = lic_expr or ("; ".join(classifiers) if classifiers else lic_hdr.splitlines()[0][:64] if lic_hdr else "")

    if cname in BANNED_PACKAGES:
        status = "FAIL"
        notes.append("explicitly_banned_package")

    if bad_bins:
        status = "FAIL"
        notes.append(f"banned_runtime_binary:{bad_bins}")

    # Check copyleft / NC signals in package metadata AND dist-info license files
    # (ignoring only the historical CNRI Python 1.6.1 GPL-compatibility clause).
    meta_header_text = lic_expr + " " + " ".join(classifiers) + " " + lic_hdr[:600]
    meta_for_copyleft = CNRI_PYTHON_HISTORICAL_RE.sub("", combined_meta)
    combined_all = combined_meta + "\n" + "\n".join(lic_file_texts)
    corpus_for_copyleft = CNRI_PYTHON_HISTORICAL_RE.sub("", combined_all)

    primary_is_permissive = bool(PERMISSIVE_TOKEN_RE.search(meta_header_text)) and not bool(
        COPYLEFT_OR_RESTRICTED_RE.search(CNRI_PYTHON_HISTORICAL_RE.sub("", meta_header_text))
    )
    has_copyleft_meta = bool(COPYLEFT_OR_RESTRICTED_RE.search(meta_for_copyleft))
    has_copyleft_files = bool(COPYLEFT_OR_RESTRICTED_RE.search(corpus_for_copyleft))
    any_permissive_lic_file = any(PERMISSIVE_TOKEN_RE.search(t) for t in lic_file_texts)
    has_gcc_exc = bool(GCC_RUNTIME_EXCEPTION_RE.search(combined_all))
    has_dual_perm = bool(DUAL_LICENSE_PERMISSIVE_OR_GPL_RE.search(combined_all))

    if has_copyleft_meta:
        # Distinguish standard GCC Runtime Library Exception (`GCC-exception-3.1`) or
        # explicit permissive-OR-GPL dual licenses (e.g. FreeType `FTL OR GPL-2.0-or-later`
        # inside matplotlib) from true copyleft package licenses.
        if primary_is_permissive and has_gcc_exc:
            notes.append("permissive_pkg_with_gcc_runtime_exception_dll")
        elif primary_is_permissive and has_dual_perm:
            notes.append("permissive_pkg_with_dual_licensed_permissive_component")
        else:
            status = "FAIL"
            notes.append("copyleft_or_noncommercial_license_detected")
    elif has_copyleft_files:
        # Fail closed if metadata lacked a clean permissive primary license OR if the
        # dist-info license files themselves contain no permissive license grant at all
        # (catching blank-metadata GPL wheels and lying-metadata pure-GPL wheels, while
        # allowing verified MIT/BSD wheels like Pillow that append third-party FreeType FTL
        # or XZ 0BSD build-script notices).
        if not primary_is_permissive or (lic_file_texts and not any_permissive_lic_file):
            status = "FAIL"
            notes.append("copyleft_or_noncommercial_dist_info_license_detected")
        else:
            notes.append("permissive_pkg_with_third_party_or_dual_license_notice")

    # Verify permissive evidence exists via word-bounded SPDX/license tokens (never matching "mit" in "permitted")
    if status == "PASS":
        if not PERMISSIVE_TOKEN_RE.search(combined_all):
            status = "FAIL"
            notes.append("missing_verifiable_permissive_spdx_or_license_text")
        elif not spdx_label and lic_file_texts:
            first_line = lic_file_texts[0].strip().splitlines()[0][:64]
            spdx_label = f"dist-info-verified: {first_line}"

    return {
        "name": name,
        "canonical": cname,
        "version": ver,
        "status": status,
        "spdx_summary": spdx_label,
        "binary_count": len(binaries),
        "license_files_checked": len(lic_file_texts),
        "notes": notes,
    }


def audit_bundled_data() -> tuple[bool, list[str], dict[str, Any]]:
    """Inspect bundled data inside `pdg==2026.0` SQLite and `flavio` YAML tables."""
    errors: list[str] = []
    report: dict[str, Any] = {}

    # 1. PDG 2026 SQLite audit
    try:
        import pdg  # type: ignore

        pdg_dir = Path(pdg.__file__).resolve().parent
        db_path = pdg_dir / "pdg.sqlite"
        if not db_path.is_file():
            errors.append("pdg installed without expected pdg.sqlite database")
        else:
            con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            info = dict(con.execute("SELECT name, value FROM pdginfo").fetchall())
            con.close()
            db_license = info.get("license", "")
            report["pdg_sqlite"] = {
                "edition": info.get("edition"),
                "data_release_timestamp": info.get("data_release_timestamp"),
                "citation": info.get("citation"),
                "license": db_license,
                "size_bytes": db_path.stat().st_size,
                "policy": (
                    "Runtime-only in MIT physproof-forge with ATTRIBUTION.json; "
                    "NEVER copy/vendor pdg.sqlite into CC0-1.0 PhysProof (scalar facts + primary DOIs only)."
                ),
            }
            if db_license.upper().replace("-", " ") not in ("CC BY 4.0", "CC0 1.0", "CC0"):
                errors.append(f"unexpected pdg.sqlite license in pdginfo: {db_license!r}")
    except ImportError:
        report["pdg_sqlite"] = {"installed": False}

    # 2. Flavio YAML bundled data audit
    try:
        import flavio  # type: ignore

        flav_dir = Path(flavio.__file__).resolve().parent
        ymls = sorted(list(flav_dir.rglob("*.yml")) + list(flav_dir.rglob("*.yaml")))
        bad_markers: list[str] = []
        strict_rx = re.compile(
            r"\b(?:[AL]?GPL(?:v[23])?|NonCommercial|CC-BY-NC|InC-NC)\b|4tu\.nl|allascii\.txt|NIST\s+SRD",
            re.IGNORECASE,
        )
        for y in ymls:
            txt = y.read_text(encoding="utf-8", errors="replace")
            for m in strict_rx.finditer(txt):
                bad_markers.append(f"{y.relative_to(flav_dir).as_posix()}:{m.group(0)}")
        report["flavio_yaml"] = {
            "yaml_file_count": len(ymls),
            "package_license": "MIT",
            "forbidden_marker_hits": bad_markers,
        }
        if bad_markers:
            errors.append(f"flavio YAML bundled data hit forbidden license/data markers: {bad_markers[:5]}")
    except ImportError:
        report["flavio_yaml"] = {"installed": False}

    return len(errors) == 0, errors, report


def audit_installed_environment(check_bundled_data: bool = True) -> tuple[bool, list[str], dict[str, Any]]:
    """Audit EVERY installed wheel/distribution, runtime binary, and bundled data file."""
    entries = [
        _classify_dist(dist)
        for dist in sorted(md.distributions(), key=lambda d: (d.metadata.get("Name") or "").lower())
    ]
    errors: list[str] = []
    for e in entries:
        if e["status"] != "PASS":
            errors.append(f"{e['name']}=={e['version']}: {e['notes']} ({e['spdx_summary']})")

    bundled_report: dict[str, Any] = {}
    if check_bundled_data:
        b_ok, b_errs, bundled_report = audit_bundled_data()
        if not b_ok:
            errors.extend(b_errs)

    report = {
        "total_distributions": len(entries),
        "passed_distributions": sum(1 for e in entries if e["status"] == "PASS"),
        "failed_distributions": sum(1 for e in entries if e["status"] != "PASS"),
        "gcc_runtime_exception_notes": [
            f"{e['name']}=={e['version']}"
            for e in entries
            if "permissive_pkg_with_gcc_runtime_exception_dll" in e["notes"]
        ],
        "bundled_data": bundled_report,
        "distributions": entries,
    }
    return len(errors) == 0, errors, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate G0-SPDX transitive wheel, source & bundled-data auditor")
    parser.add_argument("--repo", default=".", help="Repository root path")
    parser.add_argument("--check-pyproject", action="store_true", help="Audit pyproject.toml invariants")
    parser.add_argument("--check-source", action="store_true", help="Audit Python source firewall & zero-PII")
    parser.add_argument("--check-installed", action="store_true", help="Audit all installed transitive wheels & binaries")
    parser.add_argument("--audit-bundled-data", action="store_true", help="Audit pdg.sqlite & flavio YAMLs")
    parser.add_argument("--check-receipt", nargs="*", default=[], help="Validate Wave 2 Class-C JSON receipt(s)")
    parser.add_argument(
        "--check-dataset-manifest",
        default=None,
        help="Validate a JSON dataset provenance manifest against G0-SPDX 4-tier rules",
    )
    parser.add_argument(
        "--check-surface",
        default=None,
        help="Audit a target directory for 0 B non-CC0 / spdx=null / blocked licenses & PII",
    )
    parser.add_argument(
        "--surface-kind",
        default="physproof_cc0",
        choices=("physproof_cc0", "r2_public", "forge_runtime"),
        help="Target surface policy for --check-surface (default: physproof_cc0)",
    )
    parser.add_argument("--json", dest="json_out", default=None, help="Optional JSON audit report path")
    args = parser.parse_args(argv)

    repo = Path(args.repo).resolve()
    all_errors: list[str] = []
    report: dict[str, Any] = {"schema": "physproof-forge-spdx-audit/v1"}

    if not (
        args.check_pyproject
        or args.check_source
        or args.check_installed
        or args.audit_bundled_data
        or args.check_receipt
        or args.check_dataset_manifest
        or args.check_surface
    ):
        print(
            "ERROR: spdx_audit.py requires at least one of --check-pyproject, --check-source, "
            "--check-installed, --audit-bundled-data, --check-receipt, --check-dataset-manifest, or --check-surface "
            "(refusing no-op pass).",
            file=sys.stderr,
        )
        return 2

    if args.check_pyproject:
        ok, errs, summ = audit_pyproject(repo)
        report["pyproject"] = {"ok": ok, **summ}
        all_errors.extend(f"[pyproject] {e}" for e in errs)

    if args.check_source:
        ok, errs, summ = audit_source_tree(repo)
        report["source"] = {"ok": ok, **summ}
        all_errors.extend(f"[source] {e}" for e in errs)

    if args.check_installed:
        ok, errs, summ = audit_installed_environment(check_bundled_data=args.audit_bundled_data)
        report["installed"] = {"ok": ok, **summ}
        all_errors.extend(f"[installed] {e}" for e in errs)
    elif args.audit_bundled_data:
        ok, errs, summ = audit_bundled_data()
        if all(part.get("installed") is False for part in summ.values()) and not errs:
            ok, errs = False, ["neither pdg nor flavio is installed, so there is no bundled data to audit"]
        report["bundled_data"] = {"ok": ok, **summ}
        all_errors.extend(f"[bundled_data] {e}" for e in errs)

    if args.check_receipt:
        rec_results = []
        for rp in args.check_receipt:
            doc = json.loads(Path(rp).read_text(encoding="utf-8"))
            ok, errs = validate_wave2_class_c_receipt(doc)
            rec_results.append({"file": Path(rp).name, "ok": ok, "errors": errs})
            all_errors.extend(f"[receipt:{Path(rp).name}] {e}" for e in errs)
        report["receipts"] = rec_results

    if args.check_dataset_manifest:
        m_doc = json.loads(Path(args.check_dataset_manifest).read_text(encoding="utf-8"))
        entries = m_doc if isinstance(m_doc, list) else m_doc.get("datasets", [])
        if not isinstance(entries, list) or not entries:
            all_errors.append("[dataset_manifest] manifest must contain a non-empty 'datasets' list")
            report["dataset_manifest"] = {"ok": False, "checked": 0}
        else:
            dm_results = []
            for idx, entry in enumerate(entries):
                if not isinstance(entry, dict):
                    all_errors.append(f"[dataset_manifest:{idx}] entry must be a JSON object")
                    continue
                ok, errs, tier = validate_dataset_provenance_entry(entry)
                dm_results.append(
                    {"dataset_id": entry.get("dataset_id"), "tier": tier, "ok": ok, "errors": errs}
                )
                all_errors.extend(f"[dataset:{entry.get('dataset_id', idx)}] {e}" for e in errs)
            report["dataset_manifest"] = {
                "ok": all(r["ok"] for r in dm_results) and len(dm_results) == len(entries),
                "checked": len(dm_results),
                "entries": dm_results,
            }

    if args.check_surface:
        ok, errs, summ = audit_zero_byte_surface(
            Path(args.check_surface).resolve(),
            surface=args.surface_kind,
        )
        report["surface"] = {"ok": ok, **summ}
        all_errors.extend(f"[surface:{args.surface_kind}] {e}" for e in errs)

    report["ok"] = len(all_errors) == 0
    report["error_count"] = len(all_errors)
    report["errors"] = all_errors

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if all_errors:
        print(f"G0-SPDX AUDIT FAILED ({len(all_errors)} violation(s)):", file=sys.stderr)
        for e in all_errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    parts = []
    if "pyproject" in report:
        parts.append("pyproject=OK(deps=[])")
    if "source" in report:
        parts.append(f"source={report['source']['python_files_scanned']}py")
    if "installed" in report:
        ins = report["installed"]
        parts.append(f"wheels={ins['passed_distributions']}/{ins['total_distributions']}")
    bundled = report.get("bundled_data") or report.get("installed", {}).get("bundled_data", {})
    if bundled.get("pdg_sqlite", {}).get("license"):
        parts.append(f"pdg.sqlite={bundled['pdg_sqlite']['license']}")
    if "yaml_file_count" in bundled.get("flavio_yaml", {}):
        parts.append(f"flavio_yml={bundled['flavio_yaml']['yaml_file_count']}(MIT)")
    print("G0-SPDX AUDIT PASSED (" + ", ".join(parts) + ").")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
