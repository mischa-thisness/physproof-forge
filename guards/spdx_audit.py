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
import json
import re
import sqlite3
import sys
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
        "libclass.a",
        "nocompiler",
        "nocompiler.exe",
        "nocompiler-rel",
        "nocompiler-rel.exe",
        "nocompiler-typed",
        "nocompiler-typed.exe",
    }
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
    ("banned_spdx_null_repo", re.compile(r"CobayaSampler/bao_data|spt_candl_data|planck_native_data")),
    # CNL-20261209-F1FD fail-closed NoCompiler / copyleft / nightly rustc_private firewall
    ("banned_nocompiler_ref", re.compile(r"\b(?:nullg[-_])?nocompiler\b|h5i-dev/NoCompiler", re.IGNORECASE)),
    ("banned_specfloat_lgpl", re.compile(r"\bSpecFloat\.lean\b", re.IGNORECASE)),
    ("banned_rustc_private", re.compile(r"\brustc_private\b")),
    (
        "banned_copyleft_spdx_code",
        re.compile(r"\b(?:LGPL(?:-[23](?:\.\d)?)?|GPL-[23](?:\.\d)?|GPLv[23]|AGPL(?:-[23](?:\.\d)?)?)\b", re.IGNORECASE),
    ),
)

MANIFEST_DENYLIST_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("banned_nocompiler_manifest", re.compile(r"\b(?:nullg[-_])?nocompiler\b|h5i-dev/NoCompiler", re.IGNORECASE)),
    ("banned_specfloat_lgpl_manifest", re.compile(r"\bSpecFloat\.lean\b", re.IGNORECASE)),
    ("banned_rustc_private_manifest", re.compile(r"\brustc_private\b")),
    ("banned_lgpl_manifest", re.compile(r"\bLGPL\b", re.IGNORECASE)),
    ("banned_gpl_manifest", re.compile(r"\b(?:A?GPL(?:v[23]|-[23](?:\.\d)?)?)\b", re.IGNORECASE)),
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
    r"\b(?:AGPL|GNU\s+Affero|GPLv[23]|GPL-[23]|GNU\s+General\s+Public\s+License|"
    r"LGPL|GNU\s+Lesser\s+General\s+Public|NonCommercial|CC-BY-NC|InC-NC|"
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
    for p in sorted(repo.rglob("*")):
        if not p.is_file() or p.name not in manifest_names:
            continue
        if any(part in (".git", "__pycache__", "build", "dist", "out", "target", ".lake", "docs", "tests") for part in p.parts):
            continue
        manifests_scanned += 1
        rel = p.relative_to(repo).as_posix()
        txt = p.read_text(encoding="utf-8", errors="replace")
        for label, rx in MANIFEST_DENYLIST_PATTERNS:
            for m in rx.finditer(txt):
                ln = txt.count("\n", 0, m.start()) + 1
                errors.append(f"{rel}:{ln}: [{label}] `{m.group(0).strip()}`")

    return len(errors) == 0, errors, {
        "python_files_scanned": scanned,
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

    binaries = [
        f for f in dist_files if f.lower().endswith((".pyd", ".dll", ".exe", ".so", ".a"))
    ]
    bad_bins = [b for b in binaries if Path(b).name.lower() in BANNED_RUNTIME_BINARIES]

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
    full_license_corpus = combined_meta + "\n" + "\n".join(lic_file_texts)
    corpus_for_copyleft = CNRI_PYTHON_HISTORICAL_RE.sub("", full_license_corpus)

    primary_is_permissive = bool(PERMISSIVE_TOKEN_RE.search(meta_header_text)) and not bool(
        COPYLEFT_OR_RESTRICTED_RE.search(CNRI_PYTHON_HISTORICAL_RE.sub("", meta_header_text))
    )
    has_copyleft_meta = bool(COPYLEFT_OR_RESTRICTED_RE.search(meta_for_copyleft))
    has_copyleft_files = bool(COPYLEFT_OR_RESTRICTED_RE.search(corpus_for_copyleft))
    any_permissive_lic_file = any(PERMISSIVE_TOKEN_RE.search(t) for t in lic_file_texts)
    has_gcc_exc = bool(GCC_RUNTIME_EXCEPTION_RE.search(full_license_corpus))
    has_dual_perm = bool(DUAL_LICENSE_PERMISSIVE_OR_GPL_RE.search(full_license_corpus))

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
            r"\b(?:GPL|AGPL|LGPL|NonCommercial|CC-BY-NC|InC-NC)\b|4tu\.nl|allascii\.txt|NIST\s+SRD",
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
    parser.add_argument("--json", dest="json_out", default=None, help="Optional JSON audit report path")
    args = parser.parse_args(argv)

    repo = Path(args.repo).resolve()
    all_errors: list[str] = []
    report: dict[str, Any] = {"schema": "physproof-forge-spdx-audit/v1"}

    if not (args.check_pyproject or args.check_source or args.check_installed or args.check_receipt):
        print(
            "ERROR: spdx_audit.py requires at least one of --check-pyproject, --check-source, "
            "--check-installed, or --check-receipt (refusing no-op pass).",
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

    if args.check_receipt:
        rec_results = []
        for rp in args.check_receipt:
            doc = json.loads(Path(rp).read_text(encoding="utf-8"))
            ok, errs = validate_wave2_class_c_receipt(doc)
            rec_results.append({"file": Path(rp).name, "ok": ok, "errors": errs})
            all_errors.extend(f"[receipt:{Path(rp).name}] {e}" for e in errs)
        report["receipts"] = rec_results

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
        if "pdg_sqlite" in ins.get("bundled_data", {}) and ins["bundled_data"]["pdg_sqlite"].get("license"):
            parts.append(f"pdg.sqlite={ins['bundled_data']['pdg_sqlite']['license']}")
        if "flavio_yaml" in ins.get("bundled_data", {}) and "yaml_file_count" in ins["bundled_data"]["flavio_yaml"]:
            parts.append(f"flavio_yml={ins['bundled_data']['flavio_yaml']['yaml_file_count']}(MIT)")
    print("G0-SPDX AUDIT PASSED (" + ", ".join(parts) + ").")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
